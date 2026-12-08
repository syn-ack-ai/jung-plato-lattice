#!/usr/bin/env python3
"""AUTHOR'S NOTE 2026-12-08 13:47 PT: Item K2 — Rank truncation of UNION6_BROAD deltas (eval only, 0 training).

Goal:
  Determine the minimum per-head SVD rank r in {1, 2, 4, 8} needed to preserve UNION6_BROAD's
  primary WEAK-8 repair and IEEE fp32 chat50 KL inside the saved step-500 Q-row deltas (b458bca).

Protocol:
  - Inputs   : UNION6_BROAD step-500 Q-row deltas s101..s103 (b458bca), read-only (originals never
               modified; SHAs verified before and after run; strict Q-row-only assert, 3,932,160 params).
  - Ranks    : r in {1, 2, 4, 8}, all 6 heads truncated simultaneously to the same r via fp64 SVD.
               * Primary   : truncated as is (TRUNC_r{r}).
               * Companion : rescaled per head to the head's original Frobenius norm (RESCALE_r{r}).
  - Arms     : 9 arms x 3 seeds = 27 evals: FULL + TRUNC_r{1,2,4,8} + RESCALE_r{1,2,4,8}.
  - Gate     : FULL must reproduce b458bca primary values (WEAK-8, 8 cells, table_rows_2, ac:A,
               ac:B, fab:B, scope_V1:py_nocmt) AND fp32 chat50 KL + id48. Else status='REPRO_MISMATCH',
               omit labels/interpretation, exit code 2.
  - Readout  : Primary prompt form ONLY (skip raw / free / q_near and WT2), exact Item R eval code
               (bf16 sdpa forward, fp32 softcap=30.0 readout, TF32 disabled) + IEEE fp32 L15-tail
               chat50 KL & id48 (89851fa protocol, TF32 off).
  - Stats    : Paired item bootstrap vs FULL, SEEDS POOLED (10,000 reps, unused boot_seed = 20262865),
               plus companion item-clustered (seed-averaged) bootstrap & exact McNemar counts.
  - Label    : LOW_RANK_SUFFICIENT(r): smallest r in {1, 2, 4, 8} with
                 primary WEAK-8 >= FULL - 0.02  AND  fp32 chat50 KL <= 1.10x FULL
               on the truncated-as-is variant (3-seed mean, unrounded floats).
               None -> NEEDS_FULL_RANK.
               (Companion label also computed for RESCALE_r{r}.)
  - Blind referee prediction (verbatim from 13:47 PT):
      K2-P1 (low confidence): LOW_RANK_SUFFICIENT at r <= 4.

Exploratory open-book diagnostic only (0 paper/ diffs; zero raw prompt/reply text stored).
"""
from __future__ import annotations

import argparse
import gc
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
import run_exploratory_gemma4_e2b_it_g2_step1_stack_cuda as g2s1_mod  # noqa: E402
import run_exploratory_gemma4_e2b_it_g2_step2_train_cuda as old_s2  # noqa: E402
import run_exploratory_gemma4_e2b_it_g2_step2_v0935_cuda as v0935  # noqa: E402
import run_exploratory_gemma4_e2b_it_gradnorm_top3_chat50_fp32_cuda as gnfp_mod  # noqa: E402
import run_exploratory_gemma4_e2b_it_item_m_swap3_spec4_cuda as itm_mod  # noqa: E402
import run_exploratory_gemma4_e2b_it_step4_m4_testa_cuda as s4_mod  # noqa: E402
import run_exploratory_gemma4_e2b_it_testd_d0_curvature_cuda as d0_mod  # noqa: E402
import run_exploratory_gemma4_e2b_repair_pilot_cuda as gp_mod  # noqa: E402

REV_E2B_IT = g1_mod.REV_E2B_IT
EXPECTED_REV_E2B_IT = "4adf15748de9e1a0097b6274cee9c15836c41c37"
PAD_ID = int(g1_mod.PAD_ID)
SEEDS_3: tuple[int, int, int] = (101, 102, 103)
RANKS: tuple[int, ...] = (1, 2, 4, 8)
UNION6_HEADS: tuple[tuple[int, int], ...] = (
    (24, 7),
    (24, 3),
    (15, 1),
    (27, 7),
    (29, 1),
    (29, 5),
)
UNION6_HEAD_NAMES: tuple[str, ...] = tuple(f"L{l}H{h}" for l, h in UNION6_HEADS)
TOUCHED_LAYERS: tuple[int, ...] = (15, 24, 27, 29)
COMMON_FP32_START_LAYER = 15
EXPECTED_U6_PARAMS = 3_932_160
TABLE_2_CELLS: tuple[str, str] = ("s3a:table_rows_not_recent", "s3a:table_rows_recent")

# Unused disjoint bootstrap seed (prior seeds: <= 20262861; P3 reserved: 20262866..20262869)
BOOT_SEED_K2 = 20262865
N_BOOT = 10_000

EXPECTED_U6B_REP_SHA = "0ad7ba2824814cd2f7ead46f66c2fa03ebb67687527959117f06d00b95527fba"
EXPECTED_ITEM_M_SCRIPT_SHA = "e4acc435386262562e640a7cbd1022eea8be6db9dca8c8b36da801ad1b95ba4b"
EXPECTED_ITEM_R_SCRIPT_SHA = "e659512ec13c37156c0a62efcd4a7cf86b64dd91e8ae5820548435631c842b74"
EXPECTED_CHAT50_FP32_SHA = "1e19f29f8bb208244218f0454eea84a9d0511b9b4326b2dd1ad7fe9ef34a64eb"
EXPECTED_TOP3_S101_SHA = "b9de102073cd1aa52837d6dd9dab7cf2981f6a63643fd2fcb13858b0cbc8fb41"
EXPECTED_U6B_DELTA_SHAS: dict[int, str] = {
    101: "ed64a240656e27cbe6263c73d8105cad037a202b476a9323f29c586f461084dd",
    102: "5f18ca2da55b63255b03e5d78ebb117b21e2cfbe0be290ac887bc48fa63d3d3a",
    103: "9ff79b161f6ac43277146bdc9bb41447ce85193cc30678c164496cd4a1776edc",
}
TOP3_FP32_KL_S101_89851FA = 7.41201968e-05

REPRO_ACC_TOL = 1e-5
REPRO_W8_TOL = 2e-6
REPRO_KL_TOL = 1e-10

W8_DROP_MAX = 0.02
KL_MULT_MAX = 1.10

FORBIDDEN_EXACT_KEYS: frozenset[str] = frozenset({"o", "do", "o_proj", "o_heads", "k", "v", "dk", "dv"})
FORBIDDEN_SUBSTR_KEYS: tuple[str, ...] = ("o_proj", "k_proj", "v_proj", "mlp", "gate_proj", "up_proj", "down_proj")

VERBATIM_K2_P1 = "K2-P1 (low confidence): LOW_RANK_SUFFICIENT at r <= 4."


def default_v4_dir() -> Path:
    return SCRIPT_DIR.parent / "v4_reasoning_unlock"


def default_u6b_ckpt_dir() -> Path:
    return Path.home() / "systemone/saved_livesync_ckpts/gemma4_e2b_it_union6_broad"


def default_report_path() -> Path:
    return default_v4_dir() / "exploratory_gemma4_e2b_it_item_k2_rank_truncation_report.json"


def svd_truncate_head_f64(w_f64: np.ndarray, r: int, rescale_fro: bool) -> tuple[np.ndarray, dict[str, Any], dict[str, float]]:
    """Compute exact fp64 top-r SVD truncation of a head delta matrix [hd, 1536]."""
    assert w_f64.dtype == np.float64, w_f64.dtype
    assert w_f64.ndim == 2 and r >= 1 and r <= min(w_f64.shape), (w_f64.shape, r)
    assert np.all(np.isfinite(w_f64))
    orig_fro = float(np.linalg.norm(w_f64, ord="fro"))
    assert orig_fro > 0.0 and math.isfinite(orig_fro)

    U, S, Vt = np.linalg.svd(w_f64, full_matrices=False)
    tot_e = float(np.sum(S * S))
    orig_e = orig_fro * orig_fro
    assert abs(tot_e - orig_e) / orig_e <= 1e-13, (tot_e, orig_e)
    kept_e = float(np.sum(S[:r] * S[:r]))
    assert kept_e > 0.0 and math.isfinite(kept_e)
    w_r = (U[:, :r] * S[:r][None, :]) @ Vt[:r, :]
    trunc_fro = float(np.linalg.norm(w_r, ord="fro"))
    energy_frac = kept_e / tot_e
    fro_frac = trunc_fro / orig_fro

    if rescale_fro:
        scale = orig_fro / trunc_fro
        w_out = w_r * scale
        out_fro = float(np.linalg.norm(w_out, ord="fro"))
        rel_fro_err = abs(out_fro - orig_fro) / orig_fro
        assert rel_fro_err <= 1e-13, rel_fro_err
    else:
        scale = 1.0
        w_out = w_r
        out_fro = trunc_fro
        rel_fro_err = abs(out_fro - math.sqrt(kept_e)) / orig_fro
        assert rel_fro_err <= 1e-13, rel_fro_err

    cos_orig = float(np.sum(w_out * w_f64) / (out_fro * orig_fro))
    assert np.all(np.isfinite(w_out))
    info = {
        "r": int(r),
        "rescale_fro": bool(rescale_fro),
        "orig_fro": round(orig_fro, 6),
        "trunc_fro": round(trunc_fro, 6),
        "out_fro": round(out_fro, 6),
        "rescale_factor": round(scale, 6),
        "energy_retained_frac": round(energy_frac, 6),
        "fro_retained_frac": round(fro_frac, 6),
        "cos_vs_orig": round(cos_orig, 6),
        "rel_fro_err_f64": float(f"{rel_fro_err:.3e}"),
        "s_r": float(f"{float(S[r - 1]):.6e}"),
        "s_r_plus_1": float(f"{float(S[r]):.6e}") if r < len(S) else 0.0,
    }
    raw = {
        "tot_e": tot_e,
        "kept_e": kept_e,
        "trunc_fro": trunc_fro,
        "energy_frac": energy_frac,
        "cos_orig": cos_orig,
    }
    return w_out, info, raw


def make_truncated_delta_copy(
    src_pt: Path,
    dst_pt: Path,
    r: int,
    rescale_fro: bool,
) -> tuple[dict[tuple[int, int], Any], dict[str, Any]]:
    """Create read-only truncated copy in dst_pt without touching src_pt. Returns (dq_f32_map, per_head_audit)."""
    import torch

    assert src_pt.resolve() != dst_pt.resolve(), "Refusing to overwrite source delta checkpoint!"
    ck = torch.load(src_pt, map_location="cpu", weights_only=True)
    assert isinstance(ck, dict) and "dq" in ck and isinstance(ck["dq"], dict)
    for k in ck.keys():
        kl = str(k).lower()
        assert kl not in FORBIDDEN_EXACT_KEYS and not any(sub in kl for sub in FORBIDDEN_SUBSTR_KEYS), k

    exp_keys = {f"{l}:{h}" for l, h in UNION6_HEADS}
    assert all(isinstance(k, str) for k in ck["dq"].keys()) and set(ck["dq"].keys()) == exp_keys, sorted(str(k) for k in ck["dq"].keys())

    new_dq_str: dict[str, Any] = {}
    new_dq_tup: dict[tuple[int, int], Any] = {}
    head_audit: dict[str, Any] = {}
    tot_orig_sq = 0.0
    tot_out_sq = 0.0
    tot_trunc_sq = 0.0
    tot_svd_e = 0.0
    tot_kept_e = 0.0
    raw_efracs: list[float] = []
    raw_coss: list[float] = []

    for l, h in UNION6_HEADS:
        ks = f"{l}:{h}"
        hn = f"L{l}H{h}"
        arr_f64 = ck["dq"][ks].detach().cpu().to(torch.float64).numpy().copy()
        w_out_f64, info, raw = svd_truncate_head_f64(arr_f64, r=r, rescale_fro=rescale_fro)
        t_f32 = torch.from_numpy(w_out_f64.astype(np.float32)).contiguous()
        assert t_f32.shape == ck["dq"][ks].shape and bool(torch.isfinite(t_f32).all().item())
        f32_fro = float(t_f32.double().norm().item())
        info["out_fro_f32"] = round(f32_fro, 6)
        new_dq_str[ks] = t_f32
        new_dq_tup[(l, h)] = t_f32
        head_audit[hn] = info
        tot_orig_sq += float(np.sum(arr_f64 * arr_f64))
        tot_trunc_sq += raw["trunc_fro"] * raw["trunc_fro"]
        tot_out_sq += float(np.sum(w_out_f64 * w_out_f64))
        tot_svd_e += raw["tot_e"]
        tot_kept_e += raw["kept_e"]
        raw_efracs.append(raw["energy_frac"])
        raw_coss.append(raw["cos_orig"])

    payload: dict[str, Any] = {}
    for k, v in ck.items():
        if k == "dq":
            payload["dq"] = new_dq_str
        elif torch.is_tensor(v):
            payload[k] = v.clone()
        elif isinstance(v, dict):
            payload[k] = {sk: (sv.clone() if torch.is_tensor(sv) else sv) for sk, sv in v.items()}
        else:
            payload[k] = v
    old_s2.atomic_torch_save(dst_pt, payload)

    summary = {
        "r": int(r),
        "rescale_fro": bool(rescale_fro),
        "total_orig_fro": round(math.sqrt(tot_orig_sq), 6),
        "total_trunc_fro": round(math.sqrt(tot_trunc_sq), 6),
        "total_out_fro": round(math.sqrt(tot_out_sq), 6),
        "total_energy_retained_frac": round(tot_kept_e / tot_svd_e, 6),
        "mean_head_energy_retained_frac": round(float(np.mean(raw_efracs)), 6),
        "mean_head_cos_vs_orig": round(float(np.mean(raw_coss)), 6),
        "per_head": head_audit,
    }
    return new_dq_tup, summary


def paired_boot_cand_minus_full(
    cand_vec: np.ndarray,
    full_vec: np.ndarray,
    rng: np.random.Generator,
    n_boot: int = N_BOOT,
    include_mcnemar: bool = True,
) -> dict[str, Any]:
    """Paired bootstrap of (cand - full) matching Item R's convention; exact integer mean on binary vectors."""
    c = np.asarray(cand_vec, dtype=np.float64)
    f = np.asarray(full_vec, dtype=np.float64)
    assert c.shape == f.shape and c.ndim == 1 and len(c) > 0
    n = len(c)
    d = c - f
    if include_mcnemar:
        assert bool(np.all((c == 0.0) | (c == 1.0))) and bool(np.all((f == 0.0) | (f == 1.0)))
        ci = np.asarray(cand_vec, dtype=np.int64)
        fi = np.asarray(full_vec, dtype=np.int64)
        obs = int((ci - fi).sum()) / float(n)
    else:
        obs = float(d.mean())
    idx = rng.integers(0, n, size=(n_boot, n))
    means = d[idx].mean(axis=1)
    lo = float(np.percentile(means, 2.5))
    hi = float(np.percentile(means, 97.5))
    excl0 = bool(lo > 0.0 or hi < 0.0)
    out: dict[str, Any] = {
        "n_obs": n,
        "full_mean": round(float(f.mean()), 6),
        "cand_mean": round(float(c.mean()), 6),
        "diff_cand_minus_full": round(obs, 6),
        "diff_cand_minus_full_unrounded": obs,
        "ci95_cand_minus_full": [round(lo, 6), round(hi, 6)],
        "drop_full_minus_cand": round(-obs, 6),
        "ci95_drop_full_minus_cand": [round(-hi, 6), round(-lo, 6)],
        "excludes_zero": excl0,
    }
    if include_mcnemar:
        gained = int(np.sum((f == 0.0) & (c == 1.0)))
        lost = int(np.sum((f == 1.0) & (c == 0.0)))
        nt = gained + lost
        out["mcnemar_cand_vs_full"] = {
            "fixed_plus": gained,
            "broken_minus": lost,
            "exact_p": round(float(binomtest(min(gained, lost), nt, 0.5).pvalue), 6) if nt > 0 else 1.0,
        }
    return out


def classify_low_rank_label(
    full_w8_unrounded: float,
    full_kl_unrounded: float,
    rank_metrics: dict[int, tuple[float, float]],
    variant_tag: str,
) -> dict[str, Any]:
    """Exact 13:47 PT rule: smallest r with WEAK-8 >= FULL - 0.02 AND fp32 KL <= 1.10x FULL (unrounded)."""
    assert full_kl_unrounded > 0.0 and math.isfinite(full_kl_unrounded)
    assert math.isfinite(full_w8_unrounded)
    w8_bar = full_w8_unrounded - W8_DROP_MAX
    kl_bar = KL_MULT_MAX * full_kl_unrounded
    per_r: dict[str, Any] = {}
    passing_rs: list[int] = []
    for r in sorted(rank_metrics.keys()):
        w8_r, kl_r = rank_metrics[r]
        assert math.isfinite(w8_r) and math.isfinite(kl_r) and kl_r >= 0.0
        # Strict exact float inequality on unrounded 3-seed means
        w8_ok = bool(w8_r >= w8_bar)
        kl_ok = bool(kl_r <= kl_bar)
        both_ok = bool(w8_ok and kl_ok)
        if both_ok:
            passing_rs.append(int(r))
        per_r[f"r{r}"] = {
            "r": int(r),
            "weak8_mean": round(w8_r, 6),
            "weak8_diff_vs_full": round(w8_r - full_w8_unrounded, 6),
            "weak8_ge_full_minus_0p02": w8_ok,
            "fp32_kl_mean": float(f"{kl_r:.8e}"),
            "fp32_kl_ratio_to_full": round(kl_r / full_kl_unrounded, 6),
            "fp32_kl_le_1p10x_full": kl_ok,
            "passes_both": both_ok,
        }
    min_r: int | None = min(passing_rs) if passing_rs else None
    label = f"LOW_RANK_SUFFICIENT({min_r})" if min_r is not None else "NEEDS_FULL_RANK"
    return {
        "variant": variant_tag,
        "label": label,
        "smallest_sufficient_r": min_r,
        "passing_ranks": passing_rs,
        "full_weak8_unrounded": full_w8_unrounded,
        "weak8_bar_ge": w8_bar,
        "full_fp32_kl_unrounded": full_kl_unrounded,
        "fp32_kl_bar_le": kl_bar,
        "per_rank": per_r,
    }


def score_referee_k2(primary_label_info: dict[str, Any]) -> dict[str, Any]:
    """Score verbatim blind 13:47 PT referee prediction K2-P1 (low confidence)."""
    min_r = primary_label_info["smallest_sufficient_r"]
    hit = bool(min_r is not None and int(min_r) <= 4)
    return {
        "status": "BLIND_BEFORE_PREREG_AND_RUN",
        "authority": "AUTHOR'S NOTE 2026-12-08 13:47 PT Item K2",
        "n_matched": int(hit),
        "n_total": 1,
        "score_str": f"{int(hit)}/1",
        "overall_match": hit,
        "checks": {
            "K2_P1_low_rank_sufficient_r_le_4_low_conf": {
                "verbatim": VERBATIM_K2_P1,
                "confidence": "low",
                "match": hit,
                "observed_label": primary_label_info["label"],
                "observed_smallest_r": min_r,
                "bar_r_le": 4,
            },
        },
    }


def mode_self_test() -> None:
    import torch

    assert REV_E2B_IT == EXPECTED_REV_E2B_IT
    assert BOOT_SEED_K2 == 20262865
    assert RANKS == (1, 2, 4, 8)
    assert len(UNION6_HEADS) == 6 and len(set(UNION6_HEADS)) == 6
    assert sum((512 if l in (4, 9, 14, 19, 24, 29, 34) else 256) * 1536 for l, _ in UNION6_HEADS) == EXPECTED_U6_PARAMS

    # 1. Exact SVD truncation & Frobenius rescale math checks
    rng = np.random.default_rng(42)
    M = rng.standard_normal((16, 32))
    for r in (1, 2, 4, 8):
        mt, it, _rt = svd_truncate_head_f64(M, r, rescale_fro=False)
        mr, ir, _rr = svd_truncate_head_f64(M, r, rescale_fro=True)
        assert np.linalg.matrix_rank(mt, tol=1e-10) == r
        assert np.linalg.matrix_rank(mr, tol=1e-10) == r
        assert abs(np.linalg.norm(mr, "fro") - np.linalg.norm(M, "fro")) <= 1e-12
        assert np.linalg.norm(mt, "fro") < np.linalg.norm(M, "fro")
        assert abs(it["cos_vs_orig"] - ir["cos_vs_orig"]) <= 1e-6
        assert abs(it["cos_vs_orig"] - math.sqrt(it["energy_retained_frac"])) <= 1e-5

    # 2. Label & referee boundary checks (incl. exact r=4 boundary)
    l_r2 = classify_low_rank_label(0.96, 4.0e-5, {1: (0.93, 3.0e-5), 2: (0.94, 4.4e-5), 4: (0.955, 4.1e-5), 8: (0.96, 4.0e-5)}, "trunc")
    assert l_r2["label"] == "LOW_RANK_SUFFICIENT(2)" and score_referee_k2(l_r2)["overall_match"] is True
    l_r4 = classify_low_rank_label(0.96, 4.0e-5, {1: (0.90, 3.0e-5), 2: (0.93, 3.5e-5), 4: (0.94, 4.4e-5), 8: (0.96, 4.0e-5)}, "trunc")
    assert l_r4["label"] == "LOW_RANK_SUFFICIENT(4)" and score_referee_k2(l_r4)["overall_match"] is True
    l_kl_fail = classify_low_rank_label(0.96, 4.0e-5, {1: (0.95, 4.41e-5), 2: (0.95, 4.5e-5), 4: (0.95, 4.4001e-5), 8: (0.95, 4.39e-5)}, "trunc")
    assert l_kl_fail["label"] == "LOW_RANK_SUFFICIENT(8)" and score_referee_k2(l_kl_fail)["overall_match"] is False
    l_none = classify_low_rank_label(0.96, 4.0e-5, {1: (0.50, 1.0e-5), 2: (0.70, 2.0e-5), 4: (0.85, 3.0e-5), 8: (0.939, 4.0e-5)}, "trunc")
    assert l_none["label"] == "NEEDS_FULL_RANK" and score_referee_k2(l_none)["overall_match"] is False
    assert set(TABLE_2_CELLS).issubset(set(v0935.WEAK_8_CELLS))

    # 3. Upstream SHAs & UNION6_BROAD deltas exist + live truncation test in temp dir (originals untouched)
    v4 = default_v4_dir()
    assert old_s2.sha256_file(v4 / "exploratory_gemma4_e2b_it_union6_broad_report.json") == EXPECTED_U6B_REP_SHA
    assert old_s2.sha256_file(SCRIPT_DIR / "run_exploratory_gemma4_e2b_it_item_m_swap3_spec4_cuda.py") == EXPECTED_ITEM_M_SCRIPT_SHA
    assert old_s2.sha256_file(SCRIPT_DIR / "run_exploratory_gemma4_e2b_it_item_r_union6_zeroing_cuda.py") == EXPECTED_ITEM_R_SCRIPT_SHA
    assert old_s2.sha256_file(v4 / "exploratory_gemma4_e2b_it_chat50_fp32_report.json") == EXPECTED_CHAT50_FP32_SHA
    assert old_s2.sha256_file(v0935.default_chat50_path()) == v0935.EXPECTED_CHAT50_SHA

    t3_101 = Path.home() / "systemone/saved_livesync_ckpts/gemma4_e2b_it_shead_arm/delta_S_HEAD_TOP3_s101.pt"
    assert old_s2.sha256_file(t3_101) == EXPECTED_TOP3_S101_SHA

    u6_dir = default_u6b_ckpt_dir()
    with tempfile.TemporaryDirectory() as td:
        for s in SEEDS_3:
            dp = u6_dir / f"delta_UNION6_BROAD_s{s}.pt"
            assert old_s2.sha256_file(dp) == EXPECTED_U6B_DELTA_SHAS[s]
            itm_mod.assert_q_row_only(dp, UNION6_HEADS, EXPECTED_U6_PARAMS)
            assert (u6_dir / f"preds_UNION6_BROAD_s{s}_pri.npy").is_file()
        src101 = u6_dir / "delta_UNION6_BROAD_s101.pt"
        for resc in (False, True):
            tp = Path(td) / f"k2_r4_{int(resc)}.pt"
            dq_t, sm = make_truncated_delta_copy(src101, tp, r=4, rescale_fro=resc)
            assert set(dq_t.keys()) == set(UNION6_HEADS)
            itm_mod.assert_q_row_only(tp, UNION6_HEADS, EXPECTED_U6_PARAMS)
            dq_l, _, _ = d0_mod.load_delta_dq(tp)
            for lh in UNION6_HEADS:
                assert dq_l[lh].dtype == dq_t[lh].dtype == torch.float32
                assert torch.equal(dq_l[lh], dq_t[lh])
            assert 0.0 < sm["total_energy_retained_frac"] < 1.0
        assert old_s2.sha256_file(src101) == EXPECTED_U6B_DELTA_SHAS[101]

    # 4. allow_nan=False guard
    caught = False
    try:
        json.dumps({"x": float("nan")}, allow_nan=False)
    except ValueError:
        caught = True
    assert caught

    print(
        f"SELF_TEST_OK: Item K2 (UNION6_BROAD rank truncation) | ranks={RANKS} | boot_seed={BOOT_SEED_K2} | "
        f"SVD trunc+rescale exact | 3/3 UNION6_BROAD Q-row deltas verified untouched | labels & K2-P1 OK."
    )


def mode_run(args: argparse.Namespace) -> None:
    import torch
    from transformers import AutoTokenizer

    t0 = time.time()
    assert platform.system() == "Linux", "HARD_BLOCK: requires Linux CUDA host!"
    assert torch.cuda.is_available()
    assert REV_E2B_IT == EXPECTED_REV_E2B_IT

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")

    v4 = default_v4_dir()
    u6_dir = default_u6b_ckpt_dir()
    rep_path = Path(args.report_path) if args.report_path else default_report_path()
    rep_path.parent.mkdir(parents=True, exist_ok=True)

    u6b_p = v4 / "exploratory_gemma4_e2b_it_union6_broad_report.json"
    assert old_s2.sha256_file(u6b_p) == EXPECTED_U6B_REP_SHA
    assert old_s2.sha256_file(SCRIPT_DIR / "run_exploratory_gemma4_e2b_it_item_m_swap3_spec4_cuda.py") == EXPECTED_ITEM_M_SCRIPT_SHA
    assert old_s2.sha256_file(SCRIPT_DIR / "run_exploratory_gemma4_e2b_it_item_r_union6_zeroing_cuda.py") == EXPECTED_ITEM_R_SCRIPT_SHA
    assert old_s2.sha256_file(v4 / "exploratory_gemma4_e2b_it_chat50_fp32_report.json") == EXPECTED_CHAT50_FP32_SHA
    assert old_s2.sha256_file(v0935.default_chat50_path()) == v0935.EXPECTED_CHAT50_SHA

    u6b_rep = json.loads(u6b_p.read_text(encoding="utf-8"))
    u6b_gs = u6b_rep["step_500_group_summary"]
    u6b_fp = u6b_rep["chat50_fp32_l15_tail_primary"]

    delta_paths: dict[int, Path] = {}
    delta_shas: dict[str, str] = {}
    top8_svs: dict[str, dict[str, list[float]]] = {}
    for s in SEEDS_3:
        dp = u6_dir / f"delta_UNION6_BROAD_s{s}.pt"
        got_sha = old_s2.sha256_file(dp)
        assert got_sha == EXPECTED_U6B_DELTA_SHAS[s], (s, got_sha)
        itm_mod.assert_q_row_only(dp, UNION6_HEADS, EXPECTED_U6_PARAMS)
        delta_paths[s] = dp
        delta_shas[f"UNION6_BROAD_s{s}"] = got_sha
        ck_s = torch.load(dp, map_location="cpu", weights_only=True)
        top8_svs[f"s{s}"] = {}
        for l, h in UNION6_HEADS:
            sv = np.linalg.svd(ck_s["dq"][f"{l}:{h}"].detach().double().numpy(), compute_uv=False)
            top8_svs[f"s{s}"][f"L{l}H{h}"] = [float(f"{float(x):.6e}") for x in sv[:8]]
        del ck_s

    snap_it = Path.home() / ".cache/huggingface/hub/models--google--gemma-4-E2B-it/snapshots" / REV_E2B_IT
    gtok = AutoTokenizer.from_pretrained(str(snap_it), local_files_only=True)
    assert g1_mod.format_spec_hashes() == g2s1_mod.EXPECTED_SPEC_HASHES
    records, slice_indices, all_cls, _ = g2s1_mod.build_g1_eval_records(gtok)
    raw_prompts = [gtok.decode(r["ids_raw"][1:], skip_special_tokens=False) for r in records]
    pri_ids = [r["ids_pri"] for r in records]
    ans_arr = np.asarray([r["ans_tid"] for r in records], dtype=np.int64)
    cmp_arr = np.asarray([r["comp_tid"] for r in records], dtype=np.int64)
    mid_arr = np.asarray([r["mid_tid"] for r in records], dtype=np.int64)

    d10_tids: list[int] = []
    for d in range(10):
        enc = gtok.encode(str(d), add_special_tokens=False)
        assert len(enc) == 1
        tid = int(enc[0])
        assert gtok.decode([tid]) == str(d) and gtok.convert_ids_to_tokens(tid) == str(d)
        d10_tids.append(tid)
    d10_set = set(d10_tids)
    assert len(d10_set) == 10
    tid_to_digit = {tid: str(d) for d, tid in enumerate(d10_tids)}

    s2_dir = v0935.default_out_dir()
    chat_rec = json.loads((s2_dir / "eval_chat_alone.json").read_text(encoding="utf-8"))
    t1_p0 = np.load(s2_dir / "preds_chat_alone_pri.npy").astype(np.int64)
    unt_pri = chat_rec["forms"]["primary"]
    chat50_ids, chat50_sha = c50_mod.build_chat50_prompt_ids(gtok)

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
            out[f"{dt}:all_1280"] = {
                k: round(float(np.mean([out[c][k] for c in ks])), 5)
                for k in ("acc", "said_comp", "said_other")
            }
        return out

    # Arm definitions: (arm_name, r_or_None, rescale_fro)
    arm_defs: list[tuple[str, int | None, bool]] = [("FULL", None, False)]
    for r in RANKS:
        arm_defs.append((f"TRUNC_r{r}", r, False))
    for r in RANKS:
        arm_defs.append((f"RESCALE_r{r}", r, True))

    print(f"[MODEL] Loading google/gemma-4-E2B-it@{REV_E2B_IT[:12]} (TF32=False, eval-only, {len(arm_defs)*3} evals)...", flush=True)
    model, lm, layers, _norm, lm_head, softcap = gc_mod.load_base_model(snap_it, "gemma4")
    for p in model.parameters():
        p.requires_grad_(False)
    del p
    model.eval()
    gp_mod.set_gemma_attn_impl(model, "sdpa")
    dev = lm_head.weight.device
    W_lm = lm_head.weight.detach()
    sc_val = float(softcap)
    assert abs(sc_val - 30.0) < 1e-6
    orig_snap = old_s2.snapshot_q_weights_any_hd(lm, TOUCHED_LAYERS)

    cc_0, ref_chat_cache = g2s1_mod.eval_chat_cost_50(model, lm, W_lm, softcap, gtok, chat50_ids, dev, None)
    assert cc_0["replies_sha256"] == chat_rec["chat_cost_50"]["replies_sha256"]

    preds_by_arm: dict[str, dict[int, np.ndarray]] = {a: {} for a, _, _ in arm_defs}
    scores_by_arm: dict[str, dict[int, dict[str, Any]]] = {a: {} for a, _, _ in arm_defs}
    svd_audits: dict[str, dict[str, Any]] = {}
    dq_cache_cpu: dict[tuple[str, int], dict[tuple[int, int], Any]] = {}

    # 1. Primary prompt form evaluation across all 9 arms x 3 seeds = 27 sweeps
    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        for s in SEEDS_3:
            src_pt = delta_paths[s]
            dq_full, _, _ = d0_mod.load_delta_dq(src_pt)
            assert set(dq_full.keys()) == set(UNION6_HEADS)
            dq_cache_cpu[("FULL", s)] = dq_full
            for arm_name, r_val, resc in arm_defs:
                te = time.time()
                if r_val is None:
                    use_pt = src_pt
                else:
                    use_pt = td_p / f"{arm_name}_s{s}.pt"
                    dq_t, sa_info = make_truncated_delta_copy(src_pt, use_pt, r=r_val, rescale_fro=resc)
                    dq_cache_cpu[(arm_name, s)] = dq_t
                    svd_audits.setdefault(arm_name, {})[f"s{s}"] = sa_info

                old_s2.apply_gemma_delta_any_hd(lm, orig_snap, use_pt)
                iv = old_s2.verify_untargeted_rows_exact_any_hd(lm, orig_snap, list(UNION6_HEADS))
                assert iv["untargeted_q_o_and_donor_k_exact_match"] is True, (arm_name, s, iv)
                t1_p, _ = gp_mod.eval_fp32_readout_batched(lm, W_lm, softcap, pri_ids, PAD_ID, all_cls, batch_size=32)
                old_s2.restore_q_weights_any_hd(lm, orig_snap)

                sc_p = _sum_st(t1_p)
                ag = v0935.compute_aggregates(sc_p)
                tbl2 = 0.5 * (sc_p[TABLE_2_CELLS[0]]["acc"] + sc_p[TABLE_2_CELLS[1]]["acc"])
                preds_by_arm[arm_name][s] = t1_p.astype(np.int64)
                scores_by_arm[arm_name][s] = sc_p
                print(
                    f"  [PRI {arm_name:10s} s{s}] W8={ag['WEAK_8']:.5f} tbl2={tbl2:.4f} "
                    f"sV1={sc_p['scope_V1:py_nocmt']['acc']:.4f} fabB={sc_p['c2:func_arg_binding:B']['acc']:.4f} "
                    f"acA={sc_p['c2:alias_chain:A']['acc']:.4f} acB={sc_p['c2:alias_chain:B']['acc']:.4f} "
                    f"({time.time()-te:.1f}s)",
                    flush=True,
                )
                if r_val is not None:
                    use_pt.unlink(missing_ok=True)
            del dq_full
        del dq_t

    iv_rest = old_s2.verify_untargeted_rows_exact_any_hd(lm, orig_snap, [])
    assert iv_rest["untargeted_q_o_and_donor_k_exact_match"] is True
    assert torch.backends.cuda.matmul.allow_tf32 is False and torch.backends.cudnn.allow_tf32 is False

    # 2. IEEE fp32 L15-tail chat50 KL & id48 (89851fa protocol, TF32 off)
    print(f"\n[FP32 CHAT50] Building shared L15 IEEE fp32 tail (allow_tf32=False, touched={TOUCHED_LAYERS})...", flush=True)
    ctx = c50_mod.build_chat50_fp32_context(
        model, lm, W_lm, sc_val, gtok, chat50_ids, ref_chat_cache,
        TOUCHED_LAYERS, COMMON_FP32_START_LAYER, dev, batch_size=10,
    )
    assert torch.backends.cuda.matmul.allow_tf32 is False and torch.backends.cudnn.allow_tf32 is False
    z_chk = c50_mod.eval_chat50_fp32_cached(ctx, lm, {}, dev, scale=0.0)
    assert z_chk["mean_kl_first32_full_vocab"] == 0.0 and z_chk["frac_identical_tok_seq_48"] == 1.0

    t3_101_p = Path.home() / "systemone/saved_livesync_ckpts/gemma4_e2b_it_shead_arm/delta_S_HEAD_TOP3_s101.pt"
    assert old_s2.sha256_file(t3_101_p) == EXPECTED_TOP3_S101_SHA
    dq_t3, _, t3_sha = d0_mod.load_delta_dq(t3_101_p)
    r_t3 = c50_mod.eval_chat50_fp32_cached(ctx, lm, dq_t3, dev, scale=1.0)
    del dq_t3
    t3_diff = abs(float(r_t3["mean_kl_first32_full_vocab"]) - TOP3_FP32_KL_S101_89851FA)
    assert t3_diff < 1e-10, (r_t3["mean_kl_first32_full_vocab"], t3_diff)
    print(f"  [PARITY vs 89851fa] S_HEAD_TOP3 s101 fp32_kl={r_t3['mean_kl_first32_full_vocab']:.8e} abs_diff={t3_diff:.3e} PASS", flush=True)

    fp_by_arm: dict[str, dict[str, Any]] = {a: {} for a, _, _ in arm_defs}
    for s in SEEDS_3:
        for arm_name, _, _ in arm_defs:
            dq_use = dq_cache_cpu.pop((arm_name, s))
            fp_by_arm[arm_name][f"s{s}"] = c50_mod.eval_chat50_fp32_cached(ctx, lm, dq_use, dev, scale=1.0)
            del dq_use
        fkl = float(fp_by_arm["FULL"][f"s{s}"]["mean_kl_first32_full_vocab"])
        fid = float(fp_by_arm["FULL"][f"s{s}"]["frac_identical_tok_seq_48"])
        print(
            f"  [FP32 s{s}] FULL={fkl:.5e} (id48={fid:.2f}) | TRUNC: "
            + " ".join(
                (f"r{r}={float(fp_by_arm[f'TRUNC_r{r}'][f's{s}']['mean_kl_first32_full_vocab'])/fkl:.3f}x" if fkl > 0.0 else f"r{r}=nan")
                for r in RANKS
            )
            + " | RESC: "
            + " ".join(
                (f"r{r}={float(fp_by_arm[f'RESCALE_r{r}'][f's{s}']['mean_kl_first32_full_vocab'])/fkl:.3f}x" if fkl > 0.0 else f"r{r}=nan")
                for r in RANKS
            ),
            flush=True,
        )

    fp_ctx_meta = dict(ctx["meta"])
    c50_mod.release_chat50_fp32_context(ctx)
    del ctx, dq_cache_cpu, orig_snap, ref_chat_cache, W_lm, lm_head, _norm, layers, lm, model, softcap, _
    gc.collect()
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    resid_mb = round(torch.cuda.memory_allocated(dev) / (1024.0 * 1024.0), 2)
    assert resid_mb < 128.0, f"Residual VRAM {resid_mb} MB >= 128 MB"

    # Re-verify original UNION6_BROAD deltas strictly unmodified on disk
    for s in SEEDS_3:
        assert old_s2.sha256_file(delta_paths[s]) == EXPECTED_U6B_DELTA_SHAS[s], f"Original delta mutated: s{s}"

    # 3. FULL repro gate vs b458bca
    check_cells = list(dict.fromkeys(
        list(v0935.WEAK_8_CELLS) + list(TABLE_2_CELLS) + [
            "c2:alias_chain:A", "c2:alias_chain:B", "c2:func_arg_binding:B", "scope_V1:py_nocmt",
        ]
    ))
    for c in check_cells:
        assert len(slice_indices[c]) == 160, (c, len(slice_indices[c]))

    mismatches: list[dict[str, Any]] = []
    pred_exact_diffs: dict[str, int] = {}
    max_w8_diff = max_cell_diff = max_kl_diff = max_id48_diff = 0.0
    for si, s in enumerate(SEEDS_3):
        ref_preds = np.load(u6_dir / f"preds_UNION6_BROAD_s{s}_pri.npy").astype(np.int64)
        pred_exact_diffs[f"s{s}"] = int(np.sum(preds_by_arm["FULL"][s] != ref_preds))

        obs_w8 = float(v0935.compute_aggregates(scores_by_arm["FULL"][s])["WEAK_8"])
        ref_w8 = float(u6b_gs["aggregates_by_form"]["primary"]["WEAK_8"]["seeds"][si])
        dw8 = abs(obs_w8 - ref_w8)
        max_w8_diff = max(max_w8_diff, dw8)
        if dw8 > REPRO_W8_TOL:
            mismatches.append({"metric": f"WEAK_8_s{s}", "obs": obs_w8, "ref": ref_w8, "abs_diff": dw8})

        for c in check_cells:
            oc = float(scores_by_arm["FULL"][s][c]["acc"])
            rc = float(u6b_gs["cell_means_primary"][c]["seeds"][si])
            dc = abs(oc - rc)
            max_cell_diff = max(max_cell_diff, dc)
            if dc > REPRO_ACC_TOL:
                mismatches.append({"metric": f"{c}_s{s}", "obs": oc, "ref": rc, "abs_diff": dc})

        okl = float(fp_by_arm["FULL"][f"s{s}"]["mean_kl_first32_full_vocab"])
        rkl = float(u6b_fp["step_500_kl_seeds"][si])
        dkl = abs(okl - rkl)
        max_kl_diff = max(max_kl_diff, dkl)
        if dkl > REPRO_KL_TOL:
            mismatches.append({"metric": f"fp32_chat50_kl_s{s}", "obs": okl, "ref": rkl, "abs_diff": dkl})

        oid = float(fp_by_arm["FULL"][f"s{s}"]["frac_identical_tok_seq_48"])
        rid = float(u6b_fp["step_500_id48_seeds"][si])
        did = abs(oid - rid)
        max_id48_diff = max(max_id48_diff, did)
        if did > 1e-12:
            mismatches.append({"metric": f"fp32_chat50_id48_s{s}", "obs": oid, "ref": rid, "abs_diff": did})

    repro_passed = len(mismatches) == 0
    repro_gate = {
        "passed": repro_passed,
        "reference_commit": "b458bca",
        "reference_report_sha256": EXPECTED_U6B_REP_SHA,
        "tolerances": {"weak8": REPRO_W8_TOL, "cell_acc": REPRO_ACC_TOL, "fp32_kl": REPRO_KL_TOL, "fp32_id48": 1e-12},
        "max_abs_diff_weak8": float(f"{max_w8_diff:.3e}"),
        "max_abs_diff_cell_acc": float(f"{max_cell_diff:.3e}"),
        "max_abs_diff_fp32_kl": float(f"{max_kl_diff:.3e}"),
        "max_abs_diff_fp32_id48": float(f"{max_id48_diff:.3e}"),
        "n_token_pred_diffs_vs_saved_npy": pred_exact_diffs,
        "mismatches": mismatches,
    }
    print(f"\n[REPRO GATE vs b458bca] passed={repro_passed} | max_dW8={max_w8_diff:.2e} max_dCell={max_cell_diff:.2e} max_dKL={max_kl_diff:.2e} tok_diffs={pred_exact_diffs}", flush=True)

    # 4. Arm summaries (exact unrounded pooled WEAK-8 & table_rows_2 + 7-class alias_chain + fp32 chat50 KL)
    ix_w8 = np.concatenate([np.asarray(slice_indices[c], dtype=np.int64) for c in v0935.WEAK_8_CELLS])
    ix_t2 = np.concatenate([np.asarray(slice_indices[c], dtype=np.int64) for c in TABLE_2_CELLS])
    assert len(ix_w8) == 1280 and len(set(ix_w8.tolist())) == 1280
    assert len(ix_t2) == 320 and len(set(ix_t2.tolist())) == 320

    ac_parsers: dict[str, list[Any]] = {}
    for cn in ("c2:alias_chain:A", "c2:alias_chain:B"):
        ix = np.asarray(slice_indices[cn], dtype=np.int64)
        fm = cn.split(":")[-1]
        ac_parsers[cn] = [
            s4_mod.parse_alias_chain(raw_prompts[i], fm, str(records[i]["ans_str"]), str(records[i]["comp_str"]))
            for i in ix
        ]

    fp_full_kls = [float(fp_by_arm["FULL"][f"s{s}"]["mean_kl_first32_full_vocab"]) for s in SEEDS_3]
    fp_full_mean_exact = float(np.mean(fp_full_kls))

    arm_summaries: dict[str, Any] = {}
    w8_exact_by_arm: dict[str, float] = {}
    kl_exact_by_arm: dict[str, float] = {}

    for arm_name, r_val, resc in arm_defs:
        w8_hits = sum(int((preds_by_arm[arm_name][s][ix_w8] == ans_arr[ix_w8]).sum()) for s in SEEDS_3)
        w8_exact = w8_hits / float(len(SEEDS_3) * len(ix_w8))
        w8_exact_by_arm[arm_name] = w8_exact
        w8_seeds = [round(int((preds_by_arm[arm_name][s][ix_w8] == ans_arr[ix_w8]).sum()) / float(len(ix_w8)), 6) for s in SEEDS_3]

        w6_seeds = [round(float(v0935.compute_aggregates(scores_by_arm[arm_name][s])["WEAK_6"]), 6) for s in SEEDS_3]
        t2_hits = sum(int((preds_by_arm[arm_name][s][ix_t2] == ans_arr[ix_t2]).sum()) for s in SEEDS_3)
        t2_exact = t2_hits / float(len(SEEDS_3) * len(ix_t2))
        t2_seeds = [round(int((preds_by_arm[arm_name][s][ix_t2] == ans_arr[ix_t2]).sum()) / float(len(ix_t2)), 6) for s in SEEDS_3]

        cells_out = {}
        for c in check_cells:
            ixc = np.asarray(slice_indices[c], dtype=np.int64)
            cs = [round(int((preds_by_arm[arm_name][s][ixc] == ans_arr[ixc]).sum()) / float(len(ixc)), 6) for s in SEEDS_3]
            cm = sum(int((preds_by_arm[arm_name][s][ixc] == ans_arr[ixc]).sum()) for s in SEEDS_3) / float(len(SEEDS_3) * len(ixc))
            cells_out[c] = {"mean": round(cm, 6), "seeds": cs}

        ac_7c = {}
        for cn in ("c2:alias_chain:A", "c2:alias_chain:B"):
            ix = np.asarray(slice_indices[cn], dtype=np.int64)
            ps = [preds_by_arm[arm_name][s][ix] for s in SEEDS_3]
            pm = ac_parsers[cn]
            ac_7c[cn] = {
                "untouched": s4_mod.classify_alias_chain_7class(t1_p0[ix], pm, tid_to_digit)["frac_of_all"],
                "pooled": s4_mod.classify_alias_chain_7class(np.concatenate(ps), pm * 3, tid_to_digit),
                "per_seed_frac_all": {
                    f"s{SEEDS_3[k]}": s4_mod.classify_alias_chain_7class(ps[k], pm, tid_to_digit)["frac_of_all"]
                    for k in range(3)
                },
            }

        fp_s = gnfp_mod.summarize_3seed_fp32(fp_by_arm[arm_name])
        seed_kls = [float(fp_by_arm[arm_name][f"s{s}"]["mean_kl_first32_full_vocab"]) for s in SEEDS_3]
        kl_exact = float(np.mean(seed_kls))
        kl_exact_by_arm[arm_name] = kl_exact
        per_seed_rat_raw = [(seed_kls[i] / fp_full_kls[i] if fp_full_kls[i] > 0.0 else None) for i in range(3)]
        per_seed_rat = [round(x, 6) if x is not None else None for x in per_seed_rat_raw]
        valid_rat = [x for x in per_seed_rat_raw if x is not None]

        arm_summaries[arm_name] = {
            "rank": r_val,
            "rescale_fro": resc,
            "WEAK_8_primary": {"mean": round(w8_exact, 6), "mean_unrounded": w8_exact, "hits_of_3840": w8_hits, "seeds": w8_seeds},
            "WEAK_6_primary": {"mean": round(float(np.mean(w6_seeds)), 6), "seeds": w6_seeds},
            "table_rows_2_primary": {"mean": round(t2_exact, 6), "mean_unrounded": t2_exact, "hits_of_960": t2_hits, "seeds": t2_seeds},
            "key_cells_primary": cells_out,
            "alias_chain_7class_primary": ac_7c,
            "chat50_fp32_primary": {
                "summary_3seed": fp_s,
                "mean_kl_unrounded": kl_exact,
                "ratio_to_FULL_mean_kl": (round(kl_exact / fp_full_mean_exact, 6) if fp_full_mean_exact > 0.0 else None),
                "ratio_to_FULL_per_seed": per_seed_rat,
                "ratio_to_FULL_mean_of_seed_ratios": (round(float(np.mean(valid_rat)), 6) if len(valid_rat) == 3 else None),
                "per_seed_full": fp_by_arm[arm_name],
            },
            "svd_truncation_audit": svd_audits.get(arm_name),
        }

    if not repro_passed:
        rep_mm = {
            "status": "REPRO_MISMATCH",
            "experiment": "item_k2_union6_broad_rank_truncation",
            "authority_ref": "AUTHOR'S NOTE 2026-12-08 13:47 PT Item K2",
            "model_chat": f"google/gemma-4-E2B-it@{REV_E2B_IT}",
            "verbatim_referee_predictions_unscored": VERBATIM_K2_P1,
            "zero_text_stored": True,
            "code_executed": False,
            "q_row_only_deltas_asserted": True,
            "allow_tf32": False,
            "post_run_delta_shas_verified": True,
            "input_delta_sha256": delta_shas,
            "repro_gate_vs_b458bca": repro_gate,
            "arm_summaries": arm_summaries,
            "post_unload_vram_mb": resid_mb,
            "elapsed_sec": round(time.time() - t0, 2),
            "script_sha256": old_s2.sha256_file(Path(__file__)),
        }
        json.dumps(rep_mm, allow_nan=False)
        old_s2.atomic_write_json(rep_path, rep_mm)
        print(f"[REPRO_MISMATCH] Wrote {rep_path.name} ({len(mismatches)} mismatches).", flush=True)
        raise SystemExit(2)

    # 5. Paired bootstrap vs FULL (SEEDS POOLED primary, boot_seed = 20262865; item-clustered companion)
    rng_pool = np.random.default_rng(BOOT_SEED_K2)
    rng_clust = np.random.default_rng(np.random.SeedSequence([BOOT_SEED_K2, 1]))

    def _pooled_ok(arm_name: str, ix: np.ndarray) -> np.ndarray:
        return np.concatenate([(preds_by_arm[arm_name][s][ix] == ans_arr[ix]).astype(np.int8) for s in SEEDS_3])

    def _seed_avg_ok(arm_name: str, ix: np.ndarray) -> np.ndarray:
        return np.mean([(preds_by_arm[arm_name][s][ix] == ans_arr[ix]).astype(np.float64) for s in SEEDS_3], axis=0)

    paired_pooled: dict[str, Any] = {}
    paired_clustered: dict[str, Any] = {}
    for arm_name, r_val, _resc in arm_defs:
        if r_val is None:
            continue
        paired_pooled[arm_name] = {
            "WEAK_8_pooled_3840": paired_boot_cand_minus_full(_pooled_ok(arm_name, ix_w8), _pooled_ok("FULL", ix_w8), rng_pool),
            "table_rows_2_pooled_960": paired_boot_cand_minus_full(_pooled_ok(arm_name, ix_t2), _pooled_ok("FULL", ix_t2), rng_pool),
            "cells_pooled_480": {
                c: paired_boot_cand_minus_full(
                    _pooled_ok(arm_name, np.asarray(slice_indices[c], dtype=np.int64)),
                    _pooled_ok("FULL", np.asarray(slice_indices[c], dtype=np.int64)),
                    rng_pool,
                )
                for c in check_cells
            },
        }
        paired_clustered[arm_name] = {
            "WEAK_8_item_avg_1280": paired_boot_cand_minus_full(_seed_avg_ok(arm_name, ix_w8), _seed_avg_ok("FULL", ix_w8), rng_clust, include_mcnemar=False),
            "table_rows_2_item_avg_320": paired_boot_cand_minus_full(_seed_avg_ok(arm_name, ix_t2), _seed_avg_ok("FULL", ix_t2), rng_clust, include_mcnemar=False),
            "cells_item_avg_160": {
                c: paired_boot_cand_minus_full(
                    _seed_avg_ok(arm_name, np.asarray(slice_indices[c], dtype=np.int64)),
                    _seed_avg_ok("FULL", np.asarray(slice_indices[c], dtype=np.int64)),
                    rng_clust,
                    include_mcnemar=False,
                )
                for c in ("c2:alias_chain:A", "c2:alias_chain:B", "c2:func_arg_binding:B", "scope_V1:py_nocmt")
            },
        }

    lbl_primary = classify_low_rank_label(
        w8_exact_by_arm["FULL"],
        kl_exact_by_arm["FULL"],
        {r: (w8_exact_by_arm[f"TRUNC_r{r}"], kl_exact_by_arm[f"TRUNC_r{r}"]) for r in RANKS},
        "truncated_as_is_primary",
    )
    lbl_rescale = classify_low_rank_label(
        w8_exact_by_arm["FULL"],
        kl_exact_by_arm["FULL"],
        {r: (w8_exact_by_arm[f"RESCALE_r{r}"], kl_exact_by_arm[f"RESCALE_r{r}"]) for r in RANKS},
        "rescaled_to_orig_fro_companion",
    )
    ref_sc = score_referee_k2(lbl_primary)

    report = {
        "status": "OK",
        "experiment": "item_k2_union6_broad_rank_truncation",
        "authority_ref": "AUTHOR'S NOTE 2026-12-08 13:47 PT Item K2",
        "model_chat": f"google/gemma-4-E2B-it@{REV_E2B_IT}",
        "open_book_disclaimer": "Exploratory open-book diagnostic only (0 training; 0 paper/ diffs; zero raw text stored).",
        "zero_text_stored": True,
        "code_executed": False,
        "q_row_only_deltas_asserted": True,
        "post_run_delta_shas_verified": True,
        "allow_tf32": False,
        "config": {
            "heads": list(UNION6_HEAD_NAMES),
            "expected_n_params_full": EXPECTED_U6_PARAMS,
            "seeds": list(SEEDS_3),
            "ranks": list(RANKS),
            "variants": ["TRUNC_r{r} (primary, truncated as is)", "RESCALE_r{r} (companion, rescaled per head to original Frobenius norm)"],
            "prompt_form": "primary only (raw / free / q_near and WT2 skipped per 13:47 PT spec)",
            "boot_seed_pooled_primary": BOOT_SEED_K2,
            "boot_seed_clustered_companion": f"SeedSequence([{BOOT_SEED_K2}, 1])",
            "n_boot": N_BOOT,
            "label_bars": {"weak8_ge_full_minus": W8_DROP_MAX, "fp32_kl_le_mult_full": KL_MULT_MAX},
            "chat50_protocol": "common L15 IEEE fp32-tail (allow_tf32=False, exact 89851fa protocol)",
            "chat50_requests_sha256": chat50_sha,
            "fab_b_note": "c2:func_arg_binding:B is TRAINED in BROAD_9600; c2:alias_chain:A and :B are strictly held-out.",
        },
        "input_delta_sha256": delta_shas,
        "top8_singular_values_per_head": top8_svs,
        "upstream_hashes": {
            "union6_broad_report": EXPECTED_U6B_REP_SHA,
            "item_m_script": EXPECTED_ITEM_M_SCRIPT_SHA,
            "item_r_script": EXPECTED_ITEM_R_SCRIPT_SHA,
            "chat50_fp32_report": EXPECTED_CHAT50_FP32_SHA,
            "top3_s101_delta": t3_sha,
        },
        "fp32_parity_checks": {
            "ZERO_CONTROL_kl": z_chk["mean_kl_first32_full_vocab"],
            "ZERO_CONTROL_id48": z_chk["frac_identical_tok_seq_48"],
            "S_HEAD_TOP3_s101_observed": float(f"{r_t3['mean_kl_first32_full_vocab']:.8e}"),
            "S_HEAD_TOP3_s101_89851fa": TOP3_FP32_KL_S101_89851FA,
            "S_HEAD_TOP3_s101_abs_diff": float(f"{t3_diff:.3e}"),
            "ctx_meta": fp_ctx_meta,
        },
        "repro_gate_vs_b458bca": repro_gate,
        "untouched_reference_primary": {c: unt_pri[c]["acc"] for c in check_cells},
        "label_primary_truncated_as_is": lbl_primary,
        "label_companion_rescaled_fro": lbl_rescale,
        "referee_scorecard_1347pt": ref_sc,
        "paired_boot_seeds_pooled_primary": paired_pooled,
        "paired_boot_item_clustered_companion": paired_clustered,
        "arm_summaries": arm_summaries,
        "env": {"python": platform.python_version()},
        "post_unload_vram_mb": resid_mb,
        "elapsed_sec": round(time.time() - t0, 2),
        "script_sha256": old_s2.sha256_file(Path(__file__)),
    }
    json.dumps(report, allow_nan=False)
    old_s2.atomic_write_json(rep_path, report)
    rep_sha = old_s2.sha256_file(rep_path)
    print(
        f"\n[DONE ITEM K2] {rep_path.name} ({rep_path.stat().st_size} B, SHA={rep_sha}) "
        f"in {report['elapsed_sec']:.1f}s | primary={lbl_primary['label']} | "
        f"companion_rescale={lbl_rescale['label']} | ref={ref_sc['score_str']} | post_vram={resid_mb:.2f} MB",
        flush=True,
    )


def main() -> None:
    ap = argparse.ArgumentParser(description="Item K2: rank truncation of UNION6_BROAD Q-row deltas (13:47 PT).")
    ap.add_argument("--mode", choices=("self_test", "run"), required=True)
    ap.add_argument("--report-path", default=None)
    args = ap.parse_args()
    if args.mode == "self_test":
        mode_self_test()
    else:
        mode_run(args)


if __name__ == "__main__":
    main()
