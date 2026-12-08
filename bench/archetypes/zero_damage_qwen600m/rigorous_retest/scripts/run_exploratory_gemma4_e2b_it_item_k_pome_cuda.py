#!/usr/bin/env python3
"""AUTHOR'S NOTE 2026-12-08 07:05 PT: Item K — POME Spectral Equalization Probe.

Read-only forward eval (0 training steps, TF32 disabled) on saved UNION6_BROAD (b458bca)
step-500 Q-row deltas (s101 ed64a240, s102 5f18ca2d, s103 9ff79b16).
Original checkpoints are NEVER overwritten (SHA-256 asserted identical before & after).
Q-row-only asserted on load (0 o_proj keys; 3,932,160 params).

Protocol:
  1. Parity first: unmodified s101 reproduces b458bca primary WEAK-8 (0.962500) and fp32 chat50 KL
     (4.778644e-5) — plus full s101..s103 UNMODIFIED verification.
  2. Per head's Q-row delta dW = U S V^T (exact fp64 thin SVD; 6 matrices per seed):
       - POME_POLAR: alpha * (U @ V^T),          alpha matches ||dW||_F exactly
       - POME_SQRT:  alpha * (U * S^0.5) @ V^T,  alpha matches ||dW||_F exactly
     Log effective rank (spectral entropy, squared-energy entropy, and stable rank) and
     top-singular share (s_1/sum(s) and s_1^2/sum(s^2)) before and after for every head x seed.
  3. Eval (all 4 prompt forms: primary, raw, free, q_near):
       WEAK-8, WEAK-6, table_rows_2, scope_V1:py_nocmt, fab:B (trained in BROAD_9600),
       held-out alias_chain:A and :B with 7-class errors, ALL cost bars per seed (and 3-seed),
       WT2 with/without BOS, dev KL, legacy bf16 chat50 (retired, schema parity only),
       and PRIMARY IEEE fp32 L15-tail chat50 KL + teacher-forced id48 (89851fa protocol).
  4. Labels (POME_POLAR vs UNION6_BROAD, paired per seed; POME_FREE_GAIN & POME_ACB_GAIN scored
     separately; POME_SQRT logged as identical companion):
       Shared conditions C:
         - primary WEAK-8 >= 0.94 on 3/3 seeds, AND
         - 0 missed cost bars on 3/3 seeds (per-seed cost bar audit), AND
         - fp32 chat50 KL <= 1.25x same seed's UNION6_BROAD value on 3/3 seeds.
       POME_FREE_GAIN if free WEAK-8 rises by >= 0.02 on 3/3 seeds AND C.
       POME_ACB_GAIN  if ac:B raw drop falls by >= 0.02 on 3/3 seeds (i.e. ac:B rises >= 0.02) AND C.
       Otherwise POME_NO_GAIN.
  5. Blind referee prediction (locked 07:00 PT, confirmed 07:05 PT):
       POME_NO_GAIN for POME_POLAR, with ac:B raw drop worse than UNION6_BROAD on >= 2/3 seeds.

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
import run_exploratory_gemma4_e2b_it_chat50_fp32_cuda as c50_mod  # noqa: E402
import run_exploratory_gemma4_e2b_it_g1_find_cuda as g1_mod  # noqa: E402
import run_exploratory_gemma4_e2b_it_g2_step1_stack_cuda as g2s1_mod  # noqa: E402
import run_exploratory_gemma4_e2b_it_g2_step2_train_cuda as old_s2  # noqa: E402
import run_exploratory_gemma4_e2b_it_g2_step2_v0935_cuda as v0935  # noqa: E402
import run_exploratory_gemma4_e2b_it_gradnorm_top3_chat50_fp32_cuda as gnfp_mod  # noqa: E402
import run_exploratory_gemma4_e2b_it_item_m_swap3_spec4_cuda as itm_mod  # noqa: E402
import run_exploratory_gemma4_e2b_it_step0b_and_m2b_qnear_cuda as s0b_mod  # noqa: E402
import run_exploratory_gemma4_e2b_it_step4_m4_testa_cuda as s4_mod  # noqa: E402
import run_exploratory_gemma4_e2b_repair_pilot_cuda as gp_mod  # noqa: E402

REV_E2B_IT = g1_mod.REV_E2B_IT
PAD_ID = int(g1_mod.PAD_ID)
BOS_ID = int(g1_mod.BOS_ID)
START_LAYER = 15
SEEDS_3: tuple[int, int, int] = (101, 102, 103)
UNION6_HEADS: tuple[tuple[int, int], ...] = ((15, 1), (24, 3), (24, 7), (27, 7), (29, 1), (29, 5))
UNION6_LAYERS: tuple[int, ...] = (15, 24, 27, 29)
EXPECTED_N_PARAMS = 3932160
TABLE_2_CELLS: tuple[str, str] = ("s3a:table_rows_not_recent", "s3a:table_rows_recent")
BOOT_SEED_K = 20262760  # reserved disjoint seed for Item K
N_BOOT = 10000

EXPECTED_U6B_REPORT_SHA = "0ad7ba2824814cd2f7ead46f66c2fa03ebb67687527959117f06d00b95527fba"
EXPECTED_U6B_DELTA_SHAS: dict[int, str] = {
    101: "ed64a240656e27cbe6263c73d8105cad037a202b476a9323f29c586f461084dd",
    102: "5f18ca2da55b63255b03e5d78ebb117b21e2cfbe0be290ac887bc48fa63d3d3a",
    103: "9ff79b161f6ac43277146bdc9bb41447ce85193cc30678c164496cd4a1776edc",
}
EXPECTED_TOP3_S101_SHA = "b9de102073cd1aa52837d6dd9dab7cf2981f6a63643fd2fcb13858b0cbc8fb41"
EXPECTED_TOP3_S101_FP32_KL = 7.41201968e-5
EXPECTED_CHAT50_FP32_SHA = "1e19f29f8bb208244218f0454eea84a9d0511b9b4326b2dd1ad7fe9ef34a64eb"

VERBATIM_REFEREE_K = (
    "POME_NO_GAIN for POME_POLAR, with ac:B raw drop worse than UNION6_BROAD on >= 2/3 seeds."
)


def default_v4_dir() -> Path:
    return SCRIPT_DIR.parent / "v4_reasoning_unlock"


def default_ck_root() -> Path:
    return Path.home() / "systemone/saved_livesync_ckpts"


def default_u6b_dir() -> Path:
    return default_ck_root() / "gemma4_e2b_it_union6_broad"


def default_out_dir() -> Path:
    return default_ck_root() / "gemma4_e2b_it_item_k_pome"


def default_report_path() -> Path:
    return default_v4_dir() / "exploratory_gemma4_e2b_it_item_k_pome_report.json"


def spectral_stats_f64(mat: np.ndarray) -> dict[str, Any]:
    """Exact fp64 singular-value spectrum stats (Roy-Vetterli eff rank, squared-entropy rank, stable rank, top share)."""
    arr = np.asarray(mat, dtype=np.float64)
    assert np.all(np.isfinite(arr)), "Non-finite matrix in spectral_stats_f64!"
    s = np.linalg.svd(arr, compute_uv=False)
    s_pos = s[s > 0.0]
    assert s_pos.size > 0
    fro = float(np.sqrt(np.sum(s * s)))
    s_sum = float(np.sum(s_pos))
    e_sum = float(np.sum(s_pos * s_pos))
    assert s_sum > 0.0 and e_sum > 0.0 and math.isfinite(fro)
    p1 = s_pos / s_sum
    p1 = p1[p1 > 0.0]
    p2 = (s_pos * s_pos) / e_sum
    p2 = p2[p2 > 0.0]
    erank_sv = float(math.exp(-float(np.sum(p1 * np.log(p1)))))
    erank_sq = float(math.exp(-float(np.sum(p2 * np.log(p2)))))
    srank = float(e_sum / (float(s_pos[0]) ** 2))
    cond_raw = (float(s[0]) / float(s[-1])) if s[-1] > 0.0 else float("inf")
    n_gt_1e12 = int((s > 1e-12 * float(s[0])).sum())
    n_gt_1e7 = int((s > 1e-7 * float(s[0])).sum())
    return {
        "shape": [int(mat.shape[0]), int(mat.shape[1])],
        "n_sv": int(s.size),
        "n_sv_gt_1e7": n_gt_1e7,
        "n_sv_gt_1e12": n_gt_1e12,
        "rank_deficient_1e12": bool(n_gt_1e12 < int(s.size)),
        "fro_norm": round(fro, 8),
        "s_max": float(f"{float(s[0]):.6e}"),
        "s_min": float(f"{float(s[-1]):.6e}"),
        "cond_smax_over_smin": float(f"{cond_raw:.4e}") if math.isfinite(cond_raw) else None,
        "eff_rank_roy_vetterli": round(erank_sv, 4),
        "eff_rank_energy_entropy": round(erank_sq, 4),
        "stable_rank": round(srank, 4),
        "top_singular_share_l1": round(float(s_pos[0] / s_sum), 6),
        "top_singular_energy_share_l2": round(float((s_pos[0] ** 2) / e_sum), 6),
    }


def pome_transform_f64(dW: np.ndarray, variant: str) -> tuple[np.ndarray, dict[str, Any]]:
    """Exact fp64 thin-SVD spectral equalization preserving ||dW||_F exactly.

    dW has shape (head_dim, 1536) with head_dim in {256, 512} < 1536.
      - POME_POLAR: alpha * (U @ V^T)
      - POME_SQRT:  alpha * (U * sqrt(S)) @ V^T
    where alpha = ||dW||_F / ||base||_F matches Frobenius norm to < 1e-12 relative.
    """
    assert variant in ("POME_POLAR", "POME_SQRT")
    W64 = np.asarray(dW, dtype=np.float64)
    assert W64.ndim == 2 and W64.shape[0] < W64.shape[1], W64.shape
    assert np.all(np.isfinite(W64)), "Non-finite dW in pome_transform_f64!"
    fro_in = float(np.linalg.norm(W64, ord="fro"))
    assert fro_in > 0.0 and math.isfinite(fro_in)
    U, S, Vt = np.linalg.svd(W64, full_matrices=False)
    is_full_rank = bool(S[-1] > 0.0)
    if variant == "POME_POLAR":
        # Guard against silent null-space amplification on strictly zero singular values
        assert is_full_rank, f"Rank-deficient dW for POME_POLAR: s_min={S[-1]} (s_max={S[0]})"
        base = U @ Vt
    else:
        base = (U * np.sqrt(np.maximum(S, 0.0))[None, :]) @ Vt
    fro_base = float(np.linalg.norm(base, ord="fro"))
    assert fro_base > 0.0 and math.isfinite(fro_base)
    alpha = fro_in / fro_base
    out = alpha * base
    assert np.all(np.isfinite(out))
    fro_out = float(np.linalg.norm(out, ord="fro"))
    rel_fro_err = abs(fro_out - fro_in) / fro_in
    assert rel_fro_err < 1e-12, (variant, fro_in, fro_out, rel_fro_err)
    cos_in_out = float(np.sum(W64 * out) / (fro_in * fro_out))
    meta = {
        "alpha": float(f"{alpha:.8e}"),
        "strictly_full_rank_smin_gt_0": is_full_rank,
        "rel_fro_err_f64": float(f"{rel_fro_err:.3e}"),
        "cos_vs_orig": round(cos_in_out, 6),
        "before": spectral_stats_f64(W64),
        "after_f64": spectral_stats_f64(out),
    }
    return out, meta


def classify_pome_labels(
    cand_by_seed: dict[int, dict[str, Any]],
    base_by_seed: dict[int, dict[str, Any]],
    n_missed_cost_bars_3seed: int | None = None,
) -> dict[str, Any]:
    """Exact 07:05 PT POME labels vs same-seed UNION6_BROAD (paired per seed; scored separately)."""
    tol = 1e-12
    for s in SEEDS_3:
        for k in ("pri_weak8", "free_weak8", "acB_raw_drop", "fp32_kl"):
            assert math.isfinite(float(cand_by_seed[s][k])), (s, k, cand_by_seed[s][k])
            assert math.isfinite(float(base_by_seed[s][k])), (s, k, base_by_seed[s][k])
        assert float(base_by_seed[s]["fp32_kl"]) > 0.0, (s, base_by_seed[s]["fp32_kl"])

    c_pri_w8 = [float(cand_by_seed[s]["pri_weak8"]) >= 0.94 - tol for s in SEEDS_3]
    c_cost0 = [int(cand_by_seed[s]["n_missed_cost_bars_seed"]) == 0 for s in SEEDS_3]
    c_cost3 = True if n_missed_cost_bars_3seed is None else (int(n_missed_cost_bars_3seed) == 0)
    c_kl = [
        float(cand_by_seed[s]["fp32_kl"]) <= 1.25 * float(base_by_seed[s]["fp32_kl"]) + 1e-18
        for s in SEEDS_3
    ]
    shared_c_seed_only = bool(all(c_pri_w8) and all(c_cost0) and all(c_kl))
    shared_c = bool(shared_c_seed_only and c_cost3)

    free_diffs = {f"s{s}": round(float(cand_by_seed[s]["free_weak8"] - base_by_seed[s]["free_weak8"]), 8) for s in SEEDS_3}
    free_ge = [float(cand_by_seed[s]["free_weak8"] - base_by_seed[s]["free_weak8"]) >= 0.02 - tol for s in SEEDS_3]
    # ac:B raw drop = unclamped (unt_pri - edit_pri); drop falls by >= 0.02 iff cand_acc - base_acc >= 0.02
    acb_drop_falls = {
        f"s{s}": round(float(base_by_seed[s]["acB_raw_drop"] - cand_by_seed[s]["acB_raw_drop"]), 8)
        for s in SEEDS_3
    }
    acb_ge = [float(base_by_seed[s]["acB_raw_drop"] - cand_by_seed[s]["acB_raw_drop"]) >= 0.02 - tol for s in SEEDS_3]
    acb_worse = [float(cand_by_seed[s]["acB_raw_drop"]) > float(base_by_seed[s]["acB_raw_drop"]) + tol for s in SEEDS_3]

    is_free_gain = bool(shared_c and all(free_ge))
    is_acb_gain = bool(shared_c and all(acb_ge))
    labels: list[str] = []
    if is_free_gain:
        labels.append("POME_FREE_GAIN")
    if is_acb_gain:
        labels.append("POME_ACB_GAIN")
    if not labels:
        labels.append("POME_NO_GAIN")

    return {
        "labels": labels,
        "POME_FREE_GAIN": is_free_gain,
        "POME_ACB_GAIN": is_acb_gain,
        "POME_NO_GAIN": bool(labels == ["POME_NO_GAIN"]),
        "shared_C_passed": shared_c,
        "shared_C_seed_only_agrees_with_3seed": bool(shared_c == shared_c_seed_only),
        "shared_C_checks": {
            "pri_weak8_ge_0p94_per_seed": {f"s{s}": c_pri_w8[i] for i, s in enumerate(SEEDS_3)},
            "pri_weak8_vals": {f"s{s}": round(float(cand_by_seed[s]["pri_weak8"]), 8) for s in SEEDS_3},
            "zero_missed_cost_bars_per_seed": {f"s{s}": c_cost0[i] for i, s in enumerate(SEEDS_3)},
            "n_missed_cost_bars_vals": {f"s{s}": int(cand_by_seed[s]["n_missed_cost_bars_seed"]) for s in SEEDS_3},
            "zero_missed_cost_bars_3seed": c_cost3,
            "n_missed_cost_bars_3seed": n_missed_cost_bars_3seed,
            "fp32_kl_le_1p25x_per_seed": {f"s{s}": c_kl[i] for i, s in enumerate(SEEDS_3)},
            "fp32_kl_ratio_to_u6b": {
                f"s{s}": round(float(cand_by_seed[s]["fp32_kl"]) / float(base_by_seed[s]["fp32_kl"]), 6)
                for s in SEEDS_3
            },
        },
        "free_weak8_diff_cand_minus_u6b": free_diffs,
        "free_weak8_ge_p0p02_n_of_3": sum(int(x) for x in free_ge),
        "acB_raw_drop_reduction_u6b_minus_cand": acb_drop_falls,
        "acB_drop_reduction_ge_0p02_n_of_3": sum(int(x) for x in acb_ge),
        "acB_raw_drop_worse_than_u6b_per_seed": {f"s{s}": acb_worse[i] for i, s in enumerate(SEEDS_3)},
        "acB_raw_drop_worse_n_of_3": sum(int(x) for x in acb_worse),
    }


def score_referee_item_k(polar_labels: dict[str, Any]) -> dict[str, Any]:
    """Blind 07:00 / 07:05 PT referee prediction on POME_POLAR."""
    c_no_gain = bool(polar_labels["POME_NO_GAIN"])
    n_worse = int(polar_labels["acB_raw_drop_worse_n_of_3"])
    c_worse = bool(n_worse >= 2)
    return {
        "status": "BLIND_BEFORE_PREREG_AND_RUN",
        "authority": "AUTHOR'S NOTE 2026-12-08 07:05 PT Item K (locked 07:00 PT)",
        "verbatim": VERBATIM_REFEREE_K,
        "n_matched": int(c_no_gain) + int(c_worse),
        "n_total": 2,
        "overall_match": bool(c_no_gain and c_worse),
        "checks": {
            "K_P1_polar_POME_NO_GAIN": {"match": c_no_gain, "observed_labels": polar_labels["labels"]},
            "K_P2_polar_acB_drop_worse_ge_2of3": {
                "match": c_worse,
                "n_seeds_worse_of_3": n_worse,
                "per_seed_worse": polar_labels["acB_raw_drop_worse_than_u6b_per_seed"],
            },
        },
    }


def paired_boot_diff_1d(a: np.ndarray, b: np.ndarray, rng: np.random.Generator, n_boot: int = N_BOOT) -> dict[str, Any]:
    va = np.asarray(a, dtype=np.float64)
    vb = np.asarray(b, dtype=np.float64)
    assert va.shape == vb.shape and va.ndim == 1 and va.size > 0
    assert np.all(np.isfinite(va)) and np.all(np.isfinite(vb))
    d = va - vb
    n = int(d.size)
    obs = float(d.mean())
    ix = rng.integers(0, n, size=(n_boot, n))
    bm = d[ix].mean(axis=1)
    lo = float(np.percentile(bm, 2.5))
    hi = float(np.percentile(bm, 97.5))
    return {
        "n": n,
        "cand_mean": round(float(va.mean()), 6),
        "u6b_mean": round(float(vb.mean()), 6),
        "diff": round(obs, 6),
        "ci95": [round(lo, 6), round(hi, 6)],
        "excludes_zero": bool(lo > 0.0 or hi < 0.0),
    }


def mode_self_test() -> None:
    import torch

    assert BOOT_SEED_K == 20262760
    v4 = default_v4_dir()
    u6b_rp = v4 / "exploratory_gemma4_e2b_it_union6_broad_report.json"
    c50_rp = v4 / "exploratory_gemma4_e2b_it_chat50_fp32_report.json"
    t3_p = default_ck_root() / "gemma4_e2b_it_shead_arm/delta_S_HEAD_TOP3_s101.pt"
    assert old_s2.sha256_file(u6b_rp) == EXPECTED_U6B_REPORT_SHA
    assert old_s2.sha256_file(c50_rp) == EXPECTED_CHAT50_FP32_SHA
    assert old_s2.sha256_file(t3_p) == EXPECTED_TOP3_S101_SHA

    # Verify all 3 UNION6_BROAD deltas exist, match pinned SHAs, and are Q-row-only!
    for s in SEEDS_3:
        dp = default_u6b_dir() / f"delta_UNION6_BROAD_s{s}.pt"
        assert old_s2.sha256_file(dp) == EXPECTED_U6B_DELTA_SHAS[s]
        itm_mod.assert_q_row_only(dp, UNION6_HEADS, EXPECTED_N_PARAMS)

    # Smoke-test exact fp64 POME_POLAR & POME_SQRT on ALL 6 real s101 heads (both 256- and 512-dim, read-only!)
    ck = torch.load(default_u6b_dir() / "delta_UNION6_BROAD_s101.pt", map_location="cpu", weights_only=True)
    mp_15 = ms_15 = None
    for li, hi in UNION6_HEADS:
        ks = f"{li}:{hi}"
        w_real = ck["dq"][ks].double().numpy()
        hd = int(w_real.shape[0])
        assert hd in (256, 512) and int(w_real.shape[1]) == 1536
        wp, mp = pome_transform_f64(w_real, "POME_POLAR")
        ws, ms = pome_transform_f64(w_real, "POME_SQRT")
        assert abs(mp["after_f64"]["eff_rank_roy_vetterli"] - float(hd)) < 1e-3, (ks, mp["after_f64"])
        assert abs(mp["after_f64"]["stable_rank"] - float(hd)) < 1e-3, (ks, mp["after_f64"])
        assert abs(mp["after_f64"]["cond_smax_over_smin"] - 1.0) < 1e-3, (ks, mp["after_f64"])
        assert abs(mp["after_f64"]["top_singular_share_l1"] - (1.0 / float(hd))) < 1e-5
        assert mp["before"]["eff_rank_roy_vetterli"] < ms["after_f64"]["eff_rank_roy_vetterli"] < float(hd)
        if ks == "15:1":
            mp_15, ms_15 = mp, ms
        del w_real, wp, ws
    assert mp_15 is not None and ms_15 is not None

    # Smoke-test v0935.evaluate_cost_bars on BOTH 1-element (single-seed) and 3-element lists!
    s2_dir = v0935.default_out_dir()
    chat_rec = json.loads((s2_dir / "eval_chat_alone.json").read_text(encoding="utf-8"))
    unt_pri = chat_rec["forms"]["primary"]
    u_wt2_bos = float(chat_rec["wt2_bos_nll"])
    cb1 = v0935.evaluate_cost_bars(unt_pri, [unt_pri], [0.0], u_wt2_bos)
    cb3_t = v0935.evaluate_cost_bars(unt_pri, [unt_pri, unt_pri, unt_pri], [0.0, 0.0, 0.0], u_wt2_bos)
    assert int(cb1["n_missed_cost_bars"]) == 0 and int(cb3_t["n_missed_cost_bars"]) == 0
    _ = float(cb1["stay_out_8"]["max_observed_drop_mean"])
    json.dumps({"cb1": cb1, "cb3": cb3_t})

    # Verify u6b report expected keys for s101..s103 parity before GPU run
    u6r = json.loads(u6b_rp.read_text(encoding="utf-8"))
    w8_seeds = [float(x) for x in u6r["step_500_group_summary"]["aggregates_by_form"]["primary"]["WEAK_8"]["seeds"]]
    kl_seeds = [float(x) for x in u6r["chat50_fp32_l15_tail_primary"]["step_500_kl_seeds"]]
    assert len(w8_seeds) == 3 and abs(w8_seeds[0] - 0.9625) < 1e-6, w8_seeds
    assert len(kl_seeds) == 3 and abs(kl_seeds[0] - 4.77864382e-5) < 1e-11, kl_seeds

    # Label & referee boundary unit checks (incl. single-gain, pri<0.94, cost bar fail, tie, 1/3 worse)
    base = {s: {"pri_weak8": 0.96, "free_weak8": 0.80, "acB_raw_drop": 0.075, "fp32_kl": 4.4e-5, "n_missed_cost_bars_seed": 0} for s in SEEDS_3}
    c_both = {s: {"pri_weak8": 0.94, "free_weak8": 0.82, "acB_raw_drop": 0.055, "fp32_kl": 5.5e-5, "n_missed_cost_bars_seed": 0} for s in SEEDS_3}
    assert classify_pome_labels(c_both, base, 0)["labels"] == ["POME_FREE_GAIN", "POME_ACB_GAIN"]
    c_free_only = {s: dict(c_both[s], acB_raw_drop=0.070) for s in SEEDS_3}
    assert classify_pome_labels(c_free_only, base, 0)["labels"] == ["POME_FREE_GAIN"]
    c_acb_only = {s: dict(c_both[s], free_weak8=0.81) for s in SEEDS_3}
    assert classify_pome_labels(c_acb_only, base, 0)["labels"] == ["POME_ACB_GAIN"]
    c_fail_pri = {s: dict(c_both[s], pri_weak8=(0.939 if s == 101 else 0.96)) for s in SEEDS_3}
    assert classify_pome_labels(c_fail_pri, base, 0)["POME_NO_GAIN"] is True
    c_fail_cb = {s: dict(c_both[s], n_missed_cost_bars_seed=(1 if s == 102 else 0)) for s in SEEDS_3}
    assert classify_pome_labels(c_fail_cb, base, 0)["POME_NO_GAIN"] is True
    assert classify_pome_labels(c_both, base, 1)["POME_NO_GAIN"] is True
    c_fail_kl = {s: dict(c_both[s], fp32_kl=(5.6e-5 if s == 103 else 4.0e-5)) for s in SEEDS_3}
    assert classify_pome_labels(c_fail_kl, base, 0)["POME_NO_GAIN"] is True
    c_worse = {s: {"pri_weak8": 0.95, "free_weak8": 0.80, "acB_raw_drop": (0.09 if s in (101, 102) else 0.075), "fp32_kl": 4.4e-5, "n_missed_cost_bars_seed": 0} for s in SEEDS_3}
    lb_w = classify_pome_labels(c_worse, base, 0)
    assert lb_w["acB_raw_drop_worse_than_u6b_per_seed"]["s103"] is False  # exact tie -> False
    assert score_referee_item_k(lb_w)["n_matched"] == 2
    c_one_w = {s: dict(c_worse[s], acB_raw_drop=(0.09 if s == 101 else 0.075)) for s in SEEDS_3}
    assert score_referee_item_k(classify_pome_labels(c_one_w, base, 0))["n_matched"] == 1

    with tempfile.TemporaryDirectory() as td:
        tp = Path(td) / "k.json"
        old_s2.atomic_write_json(tp, {"ok": True, "mp": mp_15, "ms": ms_15})
        assert json.loads(tp.read_text(encoding="utf-8"))["ok"] is True
        ptp = Path(td) / "k.pt"
        old_s2.atomic_torch_save(ptp, {
            "dq": {k: v.clone() for k, v in ck["dq"].items()},
            "heads": [list(h) for h in UNION6_HEADS],
            "q_heads": [list(h) for h in UNION6_HEADS],
            "meta_json": "{}",
        })
        itm_mod.assert_q_row_only(ptp, UNION6_HEADS, EXPECTED_N_PARAMS)
    del ck

    print(
        f"SELF_TEST_OK: Item K | 3/3 UNION6_BROAD Q-row deltas + all 6 s101 heads (256/512) SVD verified | "
        f"evaluate_cost_bars(1 & 3) + atomic_torch_save PASS | "
        f"s101 L15H1 eff_rank orig={mp_15['before']['eff_rank_roy_vetterli']:.2f} "
        f"sqrt={ms_15['after_f64']['eff_rank_roy_vetterli']:.2f} polar={mp_15['after_f64']['eff_rank_roy_vetterli']:.2f} | "
        f"boot_seed={BOOT_SEED_K}."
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

    v4 = default_v4_dir()
    out_dir = default_out_dir()
    out_dir.mkdir(parents=True, exist_ok=True)
    rep_path = Path(args.report_path) if args.report_path else default_report_path()

    u6b_rp = v4 / "exploratory_gemma4_e2b_it_union6_broad_report.json"
    c50_rp = v4 / "exploratory_gemma4_e2b_it_chat50_fp32_report.json"
    t3_p = default_ck_root() / "gemma4_e2b_it_shead_arm/delta_S_HEAD_TOP3_s101.pt"
    chat50_p = v0935.default_chat50_path()
    assert old_s2.sha256_file(u6b_rp) == EXPECTED_U6B_REPORT_SHA
    assert old_s2.sha256_file(c50_rp) == EXPECTED_CHAT50_FP32_SHA
    assert old_s2.sha256_file(t3_p) == EXPECTED_TOP3_S101_SHA
    assert old_s2.sha256_file(chat50_p) == v0935.EXPECTED_CHAT50_SHA

    u6b_rep = json.loads(u6b_rp.read_text(encoding="utf-8"))
    ref_w8_seeds = [float(x) for x in u6b_rep["step_500_group_summary"]["aggregates_by_form"]["primary"]["WEAK_8"]["seeds"]]
    ref_s101_w8 = ref_w8_seeds[0]
    ref_fp32_seeds = [float(x) for x in u6b_rep["chat50_fp32_l15_tail_primary"]["step_500_kl_seeds"]]

    # Verify original UNION6_BROAD checkpoints read-only BEFORE transform, build derived POME delta files in out_dir
    orig_paths: dict[int, Path] = {}
    variant_paths: dict[str, dict[int, Path]] = {"UNMODIFIED": {}, "POME_POLAR": {}, "POME_SQRT": {}}
    spectral_audit: dict[str, dict[str, Any]] = {"POME_POLAR": {}, "POME_SQRT": {}}
    derived_shas: dict[str, str] = {}
    q_row_audit: dict[str, Any] = {}

    for s in SEEDS_3:
        dp = default_u6b_dir() / f"delta_UNION6_BROAD_s{s}.pt"
        assert old_s2.sha256_file(dp) == EXPECTED_U6B_DELTA_SHAS[s]
        itm_mod.assert_q_row_only(dp, UNION6_HEADS, EXPECTED_N_PARAMS)
        orig_paths[s] = dp
        variant_paths["UNMODIFIED"][s] = dp

        ck = torch.load(dp, map_location="cpu", weights_only=True)
        o_keys = [str(k) for k in ck.keys() if "o_proj" in str(k).lower() or str(k).lower() in ("do", "delta_o", "o")]
        assert len(o_keys) == 0, (s, o_keys)
        q_row_audit[f"s{s}"] = {
            "top_level_keys": sorted(str(k) for k in ck.keys()),
            "n_o_proj_keys": 0,
            "n_params": sum(int(v.numel()) for v in ck["dq"].values()),
            "head_shapes_and_dtypes": {k: [list(v.shape), str(v.dtype)] for k, v in sorted(ck["dq"].items())},
        }
        assert q_row_audit[f"s{s}"]["n_params"] == EXPECTED_N_PARAMS
        for vname in ("POME_POLAR", "POME_SQRT"):
            new_dq: dict[str, Any] = {}
            head_aud: dict[str, Any] = {}
            for li, hi in UNION6_HEADS:
                ks = f"{li}:{hi}"
                orig_t = ck["dq"][ks]
                w_tr, m_tr = pome_transform_f64(orig_t.double().numpy(), vname)
                t_out = torch.from_numpy(w_tr).to(dtype=torch.float32)
                assert torch.isfinite(t_out).all(), (vname, s, ks)
                n_orig = float(torch.linalg.norm(orig_t.double(), ord="fro"))
                n_out = float(torch.linalg.norm(t_out.double(), ord="fro"))
                rel_f32 = abs(n_out - n_orig) / n_orig
                assert rel_f32 < 1e-5, (vname, s, ks, rel_f32)
                m_tr["orig_dtype"] = str(orig_t.dtype)
                m_tr["after_f32_rel_fro_err"] = float(f"{rel_f32:.3e}")
                new_dq[ks] = t_out
                head_aud[f"L{li}H{hi}"] = m_tr
            spectral_audit[vname][f"s{s}"] = head_aud
            vp = out_dir / f"delta_{vname}_s{s}.pt"
            assert vp.resolve() != dp.resolve(), f"Refusing to overwrite original checkpoint {dp}!"
            old_s2.atomic_torch_save(
                vp,
                {
                    "dq": new_dq,
                    "heads": [list(h) for h in UNION6_HEADS],
                    "q_heads": [list(h) for h in UNION6_HEADS],
                    "meta_json": json.dumps({
                        "variant": vname,
                        "seed": s,
                        "source_delta": dp.name,
                        "source_sha256": EXPECTED_U6B_DELTA_SHAS[s],
                    }),
                },
            )
            itm_mod.assert_q_row_only(vp, UNION6_HEADS, EXPECTED_N_PARAMS)
            variant_paths[vname][s] = vp
            derived_shas[f"{vname}_s{s}"] = old_s2.sha256_file(vp)
        del ck

    # Build deterministic eval inputs (exact same code path as Item P / UNION6_BROAD)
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
    d10_tids = [int(gtok.encode(str(d), add_special_tokens=False)[0]) for d in range(10)]
    d10_set = set(d10_tids)
    tid_to_digit = {int(tid): str(d) for d, tid in enumerate(d10_tids)}

    s2_dir = v0935.default_out_dir()
    chat_rec = json.loads((s2_dir / "eval_chat_alone.json").read_text(encoding="utf-8"))
    t1_p0 = np.load(s2_dir / "preds_chat_alone_pri.npy").astype(np.int64)
    unt_pri = chat_rec["forms"]["primary"]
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

    # Load SINGLE GPU model (TF32=False, 0 training)
    print(f"[MODEL] Loading google/gemma-4-E2B-it@{REV_E2B_IT[:12]} (TF32=False, eval-only)...", flush=True)
    model, lm, _layers, _norm, lm_head, softcap = gc_mod.load_base_model(snap_it, "gemma4")
    for p in model.parameters():
        p.requires_grad_(False)
    model.eval()
    gp_mod.set_gemma_attn_impl(model, "sdpa")
    dev = lm_head.weight.device
    W_lm = lm_head.weight.detach()
    sc_val = float(softcap)
    assert abs(sc_val - 30.0) < 1e-6
    orig_snap = old_s2.snapshot_q_weights_any_hd(lm, UNION6_LAYERS)

    cc_0, ref_chat_cache = g2s1_mod.eval_chat_cost_50(model, lm, W_lm, sc_val, gtok, chat50_ids, dev, None)
    assert cc_0["replies_sha256"] == chat_rec["chat_cost_50"]["replies_sha256"]
    dev_ref_raw = old_s2.build_local_dev_ref_cache(lm, W_lm, sc_val, kl_dv_raw, PAD_ID, dev, batch_size=4)
    dev_ref_tpl = old_s2.build_local_dev_ref_cache(lm, W_lm, sc_val, kl_dv_tpl, PAD_ID, dev, batch_size=4)

    # Precompute index masks for exact unrounded means (avoids double-rounding in classify_pome_labels)
    w8_ix = np.concatenate([np.asarray(slice_indices[c], dtype=np.int64) for c in v0935.WEAK_8_CELLS])
    t2_ix = np.concatenate([np.asarray(slice_indices[c], dtype=np.int64) for c in TABLE_2_CELLS])
    acb_ix = np.asarray(slice_indices["c2:alias_chain:B"], dtype=np.int64)
    unt_acb_exact = float((t1_p0[acb_ix] == ans_arr[acb_ix]).mean())
    unt_raw_form = chat_rec["forms"]["raw"]

    # Evaluate UNMODIFIED first and fail-fast on s101..s103 primary WEAK-8 parity vs b458bca BEFORE POME variants!
    eval_recs: dict[str, dict[int, dict[str, Any]]] = {v: {} for v in ("UNMODIFIED", "POME_POLAR", "POME_SQRT")}
    pri_preds: dict[str, dict[int, np.ndarray]] = {v: {} for v in ("UNMODIFIED", "POME_POLAR", "POME_SQRT")}
    free_ok_map: dict[str, dict[int, np.ndarray]] = {v: {} for v in ("UNMODIFIED", "POME_POLAR", "POME_SQRT")}
    w8_diffs_vs_b458: dict[str, float] = {}

    for vname in ("UNMODIFIED", "POME_POLAR", "POME_SQRT"):
        for idx_s, s in enumerate(SEEDS_3):
            te = time.time()
            dp = variant_paths[vname][s]
            old_s2.restore_q_weights_any_hd(lm, orig_snap)
            old_s2.apply_gemma_delta_any_hd(lm, orig_snap, dp)
            iv = old_s2.verify_untargeted_rows_exact_any_hd(lm, orig_snap, list(UNION6_HEADS))
            assert iv["untargeted_q_o_and_donor_k_exact_match"] is True

            t1_p, _ = gp_mod.eval_fp32_readout_batched(lm, W_lm, sc_val, pri_ids, PAD_ID, all_cls, batch_size=32)
            t1_p_i = t1_p.astype(np.int64)
            sc_p = _sum_st(t1_p)
            pri_w8_exact = float((t1_p_i[w8_ix] == ans_arr[w8_ix]).mean())
            if vname == "UNMODIFIED":
                dw8 = abs(pri_w8_exact - ref_w8_seeds[idx_s])
                assert dw8 <= 2e-5, f"UNMODIFIED s{s} primary WEAK-8 parity failed: {pri_w8_exact} vs {ref_w8_seeds[idx_s]}"
                w8_diffs_vs_b458[f"s{s}"] = float(f"{dw8:.3e}")

            t1_r, _ = gp_mod.eval_fp32_readout_batched(lm, W_lm, sc_val, raw_ids, PAD_ID, all_cls, batch_size=32)
            sc_r = _sum_st(t1_r)
            t1_q, _ = gp_mod.eval_fp32_readout_batched(lm, W_lm, sc_val, qn_ids, PAD_ID, all_cls, batch_size=32)
            sc_q = _sum_st(t1_q)
            rep_f = g1_mod.batch_greedy_generate_gemma(model, gtok, fre_ids, max_new_tokens=16, batch_size=64, device=dev)
            sc_f, fre_sha, f_ok = _sum_free(rep_f)
            free_w8_exact = float(f_ok[w8_ix].mean())
            del rep_f

            w_raw = float(gp_mod.eval_wt2_nll_gemma(lm, W_lm, sc_val, wt2_raw, 64))
            w_bos = float(gp_mod.eval_wt2_nll_gemma(lm, W_lm, sc_val, wt2_bos, 64))
            d_wbos_exact = w_bos - u_wt2_bos
            d_wraw_exact = w_raw - u_wt2_raw
            dk_r = float(old_s2.eval_dev_kl_gemma(lm, W_lm, sc_val, dev_ref_raw, dev))
            dk_t = float(old_s2.eval_dev_kl_gemma(lm, W_lm, sc_val, dev_ref_tpl, dev))
            # Note: legacy bf16 eval_chat_cost_50 is retired (89851fa); primary fp32 L15-tail chat50 KL runs below.
            old_s2.restore_q_weights_any_hd(lm, orig_snap)

            cb_seed = v0935.evaluate_cost_bars(unt_pri, [sc_p], [d_wbos_exact], u_wt2_bos)
            fdict = {"primary": sc_p, "raw": sc_r, "free": sc_f, "q_near": sc_q}
            aggs = {fm: v0935.compute_aggregates(sc) for fm, sc in fdict.items()}
            tbl2 = {fm: round(0.5 * (sc[TABLE_2_CELLS[0]]["acc"] + sc[TABLE_2_CELLS[1]]["acc"]), 6) for fm, sc in fdict.items()}
            sv1 = {fm: sc["scope_V1:py_nocmt"]["acc"] for fm, sc in fdict.items()}
            fab_b_4 = {fm: sc["c2:func_arg_binding:B"]["acc"] for fm, sc in fdict.items()}
            ac_a_4 = {fm: sc["c2:alias_chain:A"]["acc"] for fm, sc in fdict.items()}
            ac_b_4 = {fm: sc["c2:alias_chain:B"]["acc"] for fm, sc in fdict.items()}
            acb_exact = float((t1_p_i[acb_ix] == ans_arr[acb_ix]).mean())
            acb_drop_exact = unt_acb_exact - acb_exact

            rec = {
                "variant": vname,
                "seed": s,
                "forms": fdict,
                "aggregates": aggs,
                "pri_weak8_exact": pri_w8_exact,
                "free_weak8_exact": free_w8_exact,
                "table_rows_2": tbl2,
                "scope_V1_py_nocmt": sv1,
                "fab_B_4forms": fab_b_4,
                "ac_A_4forms": ac_a_4,
                "ac_B_4forms": ac_b_4,
                "fab_B_primary": fab_b_4["primary"],
                "ac_A_primary": ac_a_4["primary"],
                "ac_A_raw_drop_primary": round(float(unt_pri["c2:alias_chain:A"]["acc"]) - float(ac_a_4["primary"]), 6),
                "ac_B_primary": ac_b_4["primary"],
                "ac_B_raw_drop": round(acb_drop_exact, 6),
                "ac_B_raw_drop_exact": acb_drop_exact,
                "ac_B_drop_on_raw_prompt_form_companion": round(float(unt_raw_form["c2:alias_chain:B"]["acc"]) - float(ac_b_4["raw"]), 6),
                "wt2_bos_nll": round(w_bos, 6),
                "d_wt2_bos_nll": round(d_wbos_exact, 6),
                "d_wt2_bos_exact": d_wbos_exact,
                "wt2_raw_nll": round(w_raw, 6),
                "d_wt2_raw_nll": round(d_wraw_exact, 6),
                "dev_kl_raw_bos": round(dk_r, 6),
                "dev_kl_template": round(dk_t, 6),
                "free_replies_sha256": fre_sha,
                "cost_bars_seed_full": cb_seed,
                "cost_bars_seed": {
                    "n_missed": int(cb_seed["n_missed_cost_bars"]),
                    "missed_labels": list(cb_seed["distinct_missed_labels"]),
                    "max_stayout_drop": float(cb_seed["stay_out_8"]["max_observed_drop_mean"]),
                },
                "elapsed_sec": round(time.time() - te, 2),
            }
            eval_recs[vname][s] = rec
            pri_preds[vname][s] = t1_p_i
            free_ok_map[vname][s] = f_ok
            print(
                f"  [EVAL {vname:10s} s{s}] priW8={pri_w8_exact:.5f} freeW8={free_w8_exact:.5f} "
                f"tbl2={tbl2['primary']:.4f} sV1={sv1['primary']:.4f} fabB={rec['fab_B_primary']:.4f} "
                f"acA={rec['ac_A_primary']:.4f} acB={rec['ac_B_primary']:.4f} (drop={rec['ac_B_raw_drop']:+.4f}) "
                f"miss={rec['cost_bars_seed']['n_missed']} dWTb={rec['d_wt2_bos_nll']:+.5f} ({rec['elapsed_sec']:.1f}s)",
                flush=True,
            )
        if vname == "UNMODIFIED":
            print(f"  [PARITY PASS WEAK-8] UNMODIFIED s101..s103 abs_diffs vs b458bca: {w8_diffs_vs_b458}", flush=True)

    s101_w8_obs = float(eval_recs["UNMODIFIED"][101]["pri_weak8_exact"])

    # Drop dev KL caches BEFORE allocating fp32 tail for lower peak VRAM
    del dev_ref_raw, dev_ref_tpl
    gc.collect()
    torch.cuda.empty_cache()

    # Primary IEEE fp32 L15-tail chat50 KL + teacher-forced id48 (89851fa protocol, allow_tf32=False)
    print("\n[FP32 CHAT50] Building shared L15 IEEE fp32 tail (allow_tf32=False)...", flush=True)
    ctx = c50_mod.build_chat50_fp32_context(
        model, lm, W_lm, sc_val, gtok, chat50_ids, ref_chat_cache,
        UNION6_LAYERS, START_LAYER, dev, batch_size=10,
    )
    del ref_chat_cache
    z_c50 = c50_mod.eval_chat50_fp32_cached(ctx, lm, {}, dev, scale=0.0)
    assert float(z_c50["mean_kl_first32_full_vocab"]) == 0.0 and float(z_c50["frac_identical_tok_seq_48"]) == 1.0
    t3_ck = torch.load(t3_p, map_location="cpu", weights_only=True)
    t3_dq = {tuple(map(int, k.split(":"))): v for k, v in t3_ck["dq"].items()}
    r_t3 = c50_mod.eval_chat50_fp32_cached(ctx, lm, t3_dq, dev, scale=1.0)
    r_t3_kl = float(r_t3["mean_kl_first32_full_vocab"])
    t3_diff = abs(r_t3_kl - EXPECTED_TOP3_S101_FP32_KL)
    assert t3_diff < 1e-10, (r_t3_kl, t3_diff)
    del t3_ck, t3_dq, z_c50, r_t3

    fp32_res: dict[str, dict[str, Any]] = {}
    kl_diffs_vs_b458: dict[str, float] = {}
    for vname in ("UNMODIFIED", "POME_POLAR", "POME_SQRT"):
        per_s: dict[str, Any] = {}
        for idx_s, s in enumerate(SEEDS_3):
            ck = torch.load(variant_paths[vname][s], map_location="cpu", weights_only=True)
            dq = {tuple(map(int, k.split(":"))): v for k, v in ck["dq"].items()}
            res_s = c50_mod.eval_chat50_fp32_cached(ctx, lm, dq, dev, scale=1.0)
            per_s[f"s{s}"] = res_s
            del ck, dq
            if vname == "UNMODIFIED":
                obs_kl = float(res_s["mean_kl_first32_full_vocab"])
                dk = abs(obs_kl - ref_fp32_seeds[idx_s])
                assert dk < 1e-10, f"UNMODIFIED s{s} fp32 KL parity failed: {obs_kl} vs {ref_fp32_seeds[idx_s]}"
                kl_diffs_vs_b458[f"s{s}"] = float(f"{dk:.3e}")
        sum3 = gnfp_mod.summarize_3seed_fp32(per_s)
        fp32_res[vname] = {"summary_3seed": sum3, "per_seed": per_s}
        print(
            f"  [FP32 {vname:10s}] mean={sum3['mean_kl_first32_full_vocab_mean']:.6e} "
            f"seeds={[round(x, 10) for x in sum3['mean_kl_first32_full_vocab_seeds']]} "
            f"id48={sum3['frac_identical_tok_seq_48_mean']:.4f}",
            flush=True,
        )
        if vname == "UNMODIFIED":
            print(f"  [PARITY PASS FP32 KL] UNMODIFIED s101..s103 abs_diffs vs b458bca: {kl_diffs_vs_b458}", flush=True)

    c50_mod.release_chat50_fp32_context(ctx)
    del ctx, orig_snap, W_lm, lm_head, _norm, _layers, lm, model
    gc.collect()
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    resid_mb = round(torch.cuda.memory_allocated() / (1024.0 * 1024.0), 2)
    assert resid_mb < 128.0, f"Residual VRAM {resid_mb} MB >= 128 MB"

    # Assert original UNION6_BROAD delta SHAs strictly untouched!
    for s in SEEDS_3:
        assert old_s2.sha256_file(orig_paths[s]) == EXPECTED_U6B_DELTA_SHAS[s], f"Original delta modified: s{s}!"

    # Build 7-class alias_chain breakdowns (parse prompts once per cell!)
    ac_pm_cache: dict[str, tuple[np.ndarray, list[Any]]] = {}
    for cn in ("c2:alias_chain:A", "c2:alias_chain:B"):
        ix = np.asarray(slice_indices[cn], dtype=np.int64)
        fm = cn.split(":")[-1]
        pm = [s4_mod.parse_alias_chain(raw_prompts[i], fm, str(records[i]["ans_str"]), str(records[i]["comp_str"])) for i in ix]
        ac_pm_cache[cn] = (ix, pm)

    ac_7class: dict[str, dict[str, Any]] = {}
    for vname in ("UNMODIFIED", "POME_POLAR", "POME_SQRT"):
        ac_7class[vname] = {}
        for cn, (ix, pm) in ac_pm_cache.items():
            ps = [pri_preds[vname][s][ix] for s in SEEDS_3]
            ac_7class[vname][cn] = {
                "untouched": s4_mod.classify_alias_chain_7class(t1_p0[ix], pm, tid_to_digit)["frac_of_all"],
                "pooled": s4_mod.classify_alias_chain_7class(np.concatenate(ps), pm * 3, tid_to_digit),
                "per_seed_frac_all": {f"s{SEEDS_3[k]}": s4_mod.classify_alias_chain_7class(ps[k], pm, tid_to_digit)["frac_of_all"] for k in range(3)},
            }

    variant_summaries: dict[str, Any] = {}
    seed_inputs: dict[str, dict[int, dict[str, Any]]] = {}
    n_missed_3seed_map: dict[str, int] = {}
    for vname in ("UNMODIFIED", "POME_POLAR", "POME_SQRT"):
        recs = [eval_recs[vname][s] for s in SEEDS_3]
        cb3 = v0935.evaluate_cost_bars(
            unt_pri, [r["forms"]["primary"] for r in recs], [float(r["d_wt2_bos_exact"]) for r in recs], u_wt2_bos
        )
        n_missed_3seed_map[vname] = int(cb3["n_missed_cost_bars"])
        forms_sum = {}
        for fm in ("primary", "raw", "free", "q_near"):
            w8s = [float(r["aggregates"][fm]["WEAK_8"]) for r in recs]
            w6s = [float(r["aggregates"][fm]["WEAK_6"]) for r in recs]
            t2s = [float(r["table_rows_2"][fm]) for r in recs]
            svs = [float(r["scope_V1_py_nocmt"][fm]) for r in recs]
            fbs = [float(r["fab_B_4forms"][fm]) for r in recs]
            aas = [float(r["ac_A_4forms"][fm]) for r in recs]
            abs_ = [float(r["ac_B_4forms"][fm]) for r in recs]
            forms_sum[fm] = {
                "WEAK_8": {"mean": round(float(np.mean(w8s)), 6), "seeds": [round(x, 6) for x in w8s]},
                "WEAK_6": {"mean": round(float(np.mean(w6s)), 6), "seeds": [round(x, 6) for x in w6s]},
                "table_rows_2": {"mean": round(float(np.mean(t2s)), 6), "seeds": [round(x, 6) for x in t2s]},
                "scope_V1_py_nocmt": {"mean": round(float(np.mean(svs)), 6), "seeds": [round(x, 6) for x in svs]},
                "fab_B": {"mean": round(float(np.mean(fbs)), 6), "seeds": [round(x, 6) for x in fbs]},
                "ac_A": {"mean": round(float(np.mean(aas)), 6), "seeds": [round(x, 6) for x in aas]},
                "ac_B": {"mean": round(float(np.mean(abs_)), 6), "seeds": [round(x, 6) for x in abs_]},
            }
        seed_inputs[vname] = {
            s: {
                "pri_weak8": float(eval_recs[vname][s]["pri_weak8_exact"]),
                "free_weak8": float(eval_recs[vname][s]["free_weak8_exact"]),
                "acB_raw_drop": float(eval_recs[vname][s]["ac_B_raw_drop_exact"]),
                "fp32_kl": float(fp32_res[vname]["per_seed"][f"s{s}"]["mean_kl_first32_full_vocab"]),
                "n_missed_cost_bars_seed": int(eval_recs[vname][s]["cost_bars_seed"]["n_missed"]),
            }
            for s in SEEDS_3
        }
        variant_summaries[vname] = {
            "forms_4": forms_sum,
            "fab_B_primary": {"mean": round(float(np.mean([r["fab_B_primary"] for r in recs])), 6), "seeds": [r["fab_B_primary"] for r in recs]},
            "ac_A_primary": {"mean": round(float(np.mean([r["ac_A_primary"] for r in recs])), 6), "seeds": [r["ac_A_primary"] for r in recs]},
            "ac_A_raw_drop_primary": {"mean": round(float(np.mean([r["ac_A_raw_drop_primary"] for r in recs])), 6), "seeds": [r["ac_A_raw_drop_primary"] for r in recs]},
            "ac_B_primary": {"mean": round(float(np.mean([r["ac_B_primary"] for r in recs])), 6), "seeds": [r["ac_B_primary"] for r in recs]},
            "ac_B_raw_drop": {"mean": round(float(np.mean([r["ac_B_raw_drop"] for r in recs])), 6), "seeds": [r["ac_B_raw_drop"] for r in recs]},
            "ac_B_drop_on_raw_prompt_form_companion": {"mean": round(float(np.mean([r["ac_B_drop_on_raw_prompt_form_companion"] for r in recs])), 6), "seeds": [r["ac_B_drop_on_raw_prompt_form_companion"] for r in recs]},
            "wt2_bos_nll": {"mean": round(float(np.mean([r["wt2_bos_nll"] for r in recs])), 6), "seeds": [r["wt2_bos_nll"] for r in recs]},
            "wt2_raw_nll": {"mean": round(float(np.mean([r["wt2_raw_nll"] for r in recs])), 6), "seeds": [r["wt2_raw_nll"] for r in recs]},
            "dWT2_with_BOS": {"mean": round(float(np.mean([r["d_wt2_bos_nll"] for r in recs])), 6), "seeds": [r["d_wt2_bos_nll"] for r in recs]},
            "dWT2_without_BOS": {"mean": round(float(np.mean([r["d_wt2_raw_nll"] for r in recs])), 6), "seeds": [r["d_wt2_raw_nll"] for r in recs]},
            "dev_kl_raw_bos": {"mean": round(float(np.mean([r["dev_kl_raw_bos"] for r in recs])), 6), "seeds": [r["dev_kl_raw_bos"] for r in recs]},
            "dev_kl_template": {"mean": round(float(np.mean([r["dev_kl_template"] for r in recs])), 6), "seeds": [r["dev_kl_template"] for r in recs]},
            "free_replies_sha256": {f"s{s}": eval_recs[vname][s]["free_replies_sha256"] for s in SEEDS_3},
            "cost_bars_3seed_summary": {
                "n_missed": int(cb3["n_missed_cost_bars"]),
                "missed_labels": list(cb3["distinct_missed_labels"]),
                "max_stayout_drop_mean": float(cb3["stay_out_8"]["max_observed_drop_mean"]),
            },
            "cost_bars_3seed_full": cb3,
            "cost_bars_per_seed_summary": {f"s{s}": eval_recs[vname][s]["cost_bars_seed"] for s in SEEDS_3},
            "cost_bars_per_seed_full": {f"s{s}": eval_recs[vname][s]["cost_bars_seed_full"] for s in SEEDS_3},
            "chat50_fp32_primary": fp32_res[vname],
            "alias_chain_7class": ac_7class[vname],
        }

    # Paired item bootstraps (seeds pooled, boot_seed = 20262760)
    brng = np.random.default_rng(BOOT_SEED_K)
    paired_boots: dict[str, Any] = {}
    for vname in ("POME_POLAR", "POME_SQRT"):
        paired_boots[vname] = {
            "primary_WEAK_8_pooled_3840": paired_boot_diff_1d(
                np.concatenate([(pri_preds[vname][s][w8_ix] == ans_arr[w8_ix]).astype(np.float64) for s in SEEDS_3]),
                np.concatenate([(pri_preds["UNMODIFIED"][s][w8_ix] == ans_arr[w8_ix]).astype(np.float64) for s in SEEDS_3]),
                brng,
            ),
            "free_WEAK_8_pooled_3840": paired_boot_diff_1d(
                np.concatenate([free_ok_map[vname][s][w8_ix].astype(np.float64) for s in SEEDS_3]),
                np.concatenate([free_ok_map["UNMODIFIED"][s][w8_ix].astype(np.float64) for s in SEEDS_3]),
                brng,
            ),
            "primary_table_rows_2_pooled_960": paired_boot_diff_1d(
                np.concatenate([(pri_preds[vname][s][t2_ix] == ans_arr[t2_ix]).astype(np.float64) for s in SEEDS_3]),
                np.concatenate([(pri_preds["UNMODIFIED"][s][t2_ix] == ans_arr[t2_ix]).astype(np.float64) for s in SEEDS_3]),
                brng,
            ),
            "primary_ac_A_pooled_480": paired_boot_diff_1d(
                np.concatenate([(pri_preds[vname][s][slice_indices["c2:alias_chain:A"]] == ans_arr[slice_indices["c2:alias_chain:A"]]).astype(np.float64) for s in SEEDS_3]),
                np.concatenate([(pri_preds["UNMODIFIED"][s][slice_indices["c2:alias_chain:A"]] == ans_arr[slice_indices["c2:alias_chain:A"]]).astype(np.float64) for s in SEEDS_3]),
                brng,
            ),
            "primary_ac_B_pooled_480": paired_boot_diff_1d(
                np.concatenate([(pri_preds[vname][s][slice_indices["c2:alias_chain:B"]] == ans_arr[slice_indices["c2:alias_chain:B"]]).astype(np.float64) for s in SEEDS_3]),
                np.concatenate([(pri_preds["UNMODIFIED"][s][slice_indices["c2:alias_chain:B"]] == ans_arr[slice_indices["c2:alias_chain:B"]]).astype(np.float64) for s in SEEDS_3]),
                brng,
            ),
        }

    lbl_polar = classify_pome_labels(seed_inputs["POME_POLAR"], seed_inputs["UNMODIFIED"], n_missed_3seed_map["POME_POLAR"])
    lbl_sqrt = classify_pome_labels(seed_inputs["POME_SQRT"], seed_inputs["UNMODIFIED"], n_missed_3seed_map["POME_SQRT"])
    ref_sc = score_referee_item_k(lbl_polar)

    report = {
        "status": "OK",
        "experiment": "item_k_pome_spectral_equalization_probe",
        "authority_ref": "AUTHOR'S NOTE 2026-12-08 07:05 PT Item K",
        "model_chat": f"google/gemma-4-E2B-it@{REV_E2B_IT}",
        "disclaimer": (
            "Exploratory read-only post-hoc SVD probe on saved UNION6_BROAD Q-row deltas (0 training, "
            "0 paper/ diffs, zero raw text stored, original checkpoints verified untouched)."
        ),
        "zero_text_stored": True,
        "code_executed": False,
        "q_row_only_deltas_asserted": True,
        "q_row_only_audit": q_row_audit,
        "original_checkpoints_untouched_verified": True,
        "allow_tf32": False,
        "boot_seed": BOOT_SEED_K,
        "upstream_hashes": {
            "union6_broad_report_b458bca": EXPECTED_U6B_REPORT_SHA,
            "union6_broad_deltas": {f"s{s}": EXPECTED_U6B_DELTA_SHAS[s] for s in SEEDS_3},
            "derived_pome_deltas": derived_shas,
            "chat50_fp32_report": EXPECTED_CHAT50_FP32_SHA,
            "top3_s101_delta": EXPECTED_TOP3_S101_SHA,
        },
        "parity_checks": {
            "s101_primary_weak8_obs": round(s101_w8_obs, 6),
            "s101_primary_weak8_b458bca": round(ref_s101_w8, 6),
            "primary_weak8_abs_diff_vs_b458bca": w8_diffs_vs_b458,
            "fp32_kl_abs_diff_vs_b458bca": kl_diffs_vs_b458,
            "ZERO_CONTROL_fp32_kl": 0.0,
            "ZERO_CONTROL_fp32_id48": 1.0,
            "S_HEAD_TOP3_s101_fp32_kl": r_t3_kl,
            "S_HEAD_TOP3_s101_abs_diff_vs_89851fa": float(f"{t3_diff:.3e}"),
        },
        "untouched_reference": {
            "wt2_bos_nll": u_wt2_bos,
            "wt2_raw_nll": u_wt2_raw,
            "ac_A_primary": unt_pri["c2:alias_chain:A"]["acc"],
            "ac_B_primary": unt_pri["c2:alias_chain:B"]["acc"],
            "fab_B_primary": unt_pri["c2:func_arg_binding:B"]["acc"],
        },
        "labels_POME_POLAR_primary": lbl_polar,
        "labels_POME_SQRT_companion": lbl_sqrt,
        "referee_scorecard_0705pt": ref_sc,
        "paired_boot_vs_unmodified": paired_boots,
        "variant_summaries": variant_summaries,
        "spectral_audit_per_head": spectral_audit,
        "env": {"python": platform.python_version()},
        "post_unload_vram_mb": resid_mb,
        "elapsed_sec": round(time.time() - t0_all, 2),
        "script_sha256": old_s2.sha256_file(Path(__file__)),
    }
    rep_path.parent.mkdir(parents=True, exist_ok=True)
    old_s2.atomic_write_json(rep_path, report)
    rep_sha = old_s2.sha256_file(rep_path)
    print(
        f"\n[DONE ITEM K] {rep_path.name} ({rep_path.stat().st_size} B, SHA={rep_sha}) "
        f"in {report['elapsed_sec']:.1f}s | POLAR={lbl_polar['labels']} SQRT={lbl_sqrt['labels']} | "
        f"ref={ref_sc['n_matched']}/{ref_sc['n_total']} | post_vram={resid_mb:.2f} MB",
        flush=True,
    )


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Item K: POME spectral equalization probe (07:05 PT, 0 training).")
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
