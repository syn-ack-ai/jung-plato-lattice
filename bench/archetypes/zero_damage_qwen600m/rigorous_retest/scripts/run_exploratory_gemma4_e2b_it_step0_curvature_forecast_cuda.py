#!/usr/bin/env python3
"""AUTHOR'S NOTE 2026-12-07 20:56 PT: Step-0 Curvature & Direction Forecast (retrospective, no training).

Tests whether step-0 information alone can forecast:
  (a) which edited heads bend sharply during training (R4: Spearman rho of deterministic step-0
      output-bend score beta_h vs saved per-head D0 R_curv / R_floor across n = 12 >= 9 unique heads);
  (b) the direction an edited head's delta actually takes, better than "go straight"
      (R1, R2, R2 - R1, diagnostic oracle-alpha R2*, and R3 transverse alignment vs 200-draw null).

Strict pre-registered protocol (0 training steps, 0 held-out items read, 0 paper/ diffs):
  - 15 pairwise-disjoint edited heads across 5 saved c67f00ed-trained arms (3 seeds each: 101/102/103):
      * S_HEAD_TOP3     : L24H7, L24H3, L15H1 (D0 in 6ed6f02; step-100 saved)
      * S_HEAD_MED3     : L24H1, L29H3, L21H0 (D0 in 6ed6f02; step-100 saved)
      * LAYER_LOW3      : L24H5, L24H6, L15H0 (no D0;         step-100 saved)
      * TESTC_KFAC      : L29H1, L27H7, L29H5 (D0 in 56c95da; no step-100)
      * CTRL_TESTC_KFAC : L29H6, L24H0, L27H0 (D0 in 56c95da; no step-100)
    -> 12 unique audited heads with 3-seed mean D0 R_curv / R_floor (no repeated seeds in R4!).
  - Exact per-head saved training F_keep,h = (A_all, G_all) matching each arm's training penalty.
  - Exact step-0 deterministic CE gradient g0 on the full fixed 8,000-item c67f00ed pool (exact
    single-token replay via Gemma-4-E2B's shared donor KV at L13/L14, verified against full lm()).
  - Natural direction (exact B2(iv) factored damping, lam = 0.01; unfactored Kronecker companions logged):
      M_h(X) = (G_h + lam I) @ X @ (A_l + lam I),  u_nat = -M_h^{-1}(g0),  v_nat = u_nat / ||u_nat||_F
      v_raw  = -g0 / ||g0||_F
      v_adam = -sign(g0) / sqrt(d)  (normalised by ||sign(g0)||_F; exact zero count logged)
  - Fixed uniform probe radius r = 1.0 (NO post-training info in r!).
  - Finite-difference gradient probes at theta_0 + r * v (single head perturbed via fp32 delta hook):
      a_ce(v)  = (g_ce(theta_0 + r * v) - g0) / r
      a_tot(v) = a_ce(v) + mu * (G_h @ v @ A_l),   mu = 2000.0
      (verified: d/d(dW) [mu * 0.5 * Tr(dW^T G dW A)] = mu * G @ dW @ A for symmetric G, A).
  - Scale-matched arc-length 2nd-order endpoints (conditional on each seed's actual distance r_step!):
      e2_raw = r_s * v_raw - (r_s^2 / (2 ||g0||_F))    * P_perp_{v_raw}(a_tot(v_raw))
      e2_nat = r_s * v_nat - (r_s^2 / (2 ||u_nat||_F)) * P_perp_{v_nat}(M_h^{-1}(a_tot(v_nat)))
  - Streamed IEEE fp32-tail output-bend scores (allow_tf32 = False, common L15 start layer, exact
    bit-matched intermediate fp32 cache per layer, 3,168 protection-pool positions: 1,024 WT2 +
    1,024 chat_fisher + 1,120 X_struct, vocab streamed in 64-pos chunks so VRAM < 8 GB):
      beta_h  = ||f(r) - 2 f(r/2) + f(0)||_F / ||f(r) - f(0)||_F   (primary: softcapped fp32 logits)
      q_probe = KL(r) / (4 * KL(r/2))                              (companion, matching 6ed6f02)
      (+ log-prob & prob-space beta_h companions in the same streamed pass, zero extra GPU replays).
  - Labels:
      BEND_FORECAST_WORKS      : R4 Spearman rho >= 0.5 over >= 9 unique audited heads (v_nat beta_h)
      DIRECTION_FORECAST_WORKS : R2 - R1 >= +0.05 on >= 2/3 seeds for >= 2 of 3 TOP3 heads
                                 (on v_nat or v_raw, report both) AND R3 > 95th null pct on
                                 >= 2/3 seeds for those same heads.
  - Blind referee predictions (20:56 PT, C1-C3):
      C1: R1(v_nat) on TOP3 heads in [0.2, 0.6]
      C2: DIRECTION_FORECAST_WORKS == False
      C3: BEND_FORECAST_WORKS == True AND beta_h(v_nat) higher on BOTH L24H7 and L24H3 than L15H1.
"""
from __future__ import annotations

import argparse
import copy
import gc
import hashlib
import json
import math
import os
import sys
import time
from collections import UserDict
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import spearmanr

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import run_exploratory_gap_census_and_teacher_aim_cuda as gc_mod  # noqa: E402
import run_exploratory_gemma4_e2b_it_g1_find_cuda as g1_mod  # noqa: E402
import run_exploratory_gemma4_e2b_it_g2_step0_loop_cuda as s0_mod  # noqa: E402
import run_exploratory_gemma4_e2b_it_g2_step1_stack_cuda as g2s1_mod  # noqa: E402
import run_exploratory_gemma4_e2b_it_g2_step2_train_cuda as old_s2  # noqa: E402
import run_exploratory_gemma4_e2b_it_g2_step2_v0935_cuda as v0935  # noqa: E402
import run_exploratory_gemma4_e2b_it_shead_followups_cuda as fu_mod  # noqa: E402
import run_exploratory_gemma4_e2b_it_testb_replay_fisher_cuda as tb_mod  # noqa: E402
import run_exploratory_gemma4_e2b_it_testd_d0_curvature_cuda as d0_mod  # noqa: E402
import run_exploratory_gemma4_e2b_repair_pilot_cuda as gp_mod  # noqa: E402

REV_E2B_IT = g1_mod.REV_E2B_IT
SEEDS_3: tuple[int, int, int] = (101, 102, 103)
BASE_START_LAYER = 15
UNIQUE_LAYERS: tuple[int, ...] = (15, 21, 24, 27, 29)

# Frozen 20:56 PT hyperparameters (NO post-training norms in PROBE_R!)
PROBE_R = 1.0
PROBE_R_HALF = 0.5
FROZEN_MU = 2000.0
B2IV_LAM = 0.01
N_NULL_DIRS = 200
VOCAB_CHUNK = 16

# Disjoint seeds strictly above Item I (20262710..20262711) and disjoint from 20263600..09
SEED_CURV_NULL = 20262720
SEED_CURV_BOOT = 20262721

EXPECTED_D0_56C_SHA = "13fdb47763b45e2478431cf2e7a4b0696de15aa8d265f77497e2ff377df3535f"
EXPECTED_D0_6ED_SHA = "a50ebfe31bf9071b66b479412df029e4772df78e1ab604454b68fac8802b67c6"
EXPECTED_KFAC_SH_ALL_SHA = "a6c75a1d7312fe0ecdde421917d2fe5cb561a51662f55c752f81f0ed88536013"
EXPECTED_KFAC_SH_EXT_SHA = "93e324f126fcb9cb4b2b5a56b63c81f55176dd09aca75e54422af774d3910fab"
EXPECTED_KFAC_TESTB_SHA = "cb1a08bd473aaced8cf15694484a32a273e1fa6b5a3dedcc554917629b3ebd20"
EXPECTED_KFAC_CTRL_SHA = "73815776b7d8af6e775963aeb164f8157fd3c82d586dab411739b6753f1dc8b4"
EXPECTED_WT2_FISH_SHA = fu_mod.EXPECTED_WT2_FISH_SHA
EXPECTED_CHAT_FISH_SHA = fu_mod.EXPECTED_CHAT_FISH_SHA
EXPECTED_XSTRUCT_FULL_SHA = fu_mod.EXPECTED_XSTRUCT_FULL_SHA
EXPECTED_C67F_SHA = "c67f00ed"

ARM_SPECS: tuple[dict[str, Any], ...] = (
    {
        "arm": "S_HEAD_TOP3",
        "heads": ((24, 7), (24, 3), (15, 1)),
        "ckpt_subdir": "gemma4_e2b_it_shead_arm",
        "kfac_rel": "gemma4_e2b_it_shead_arm/shead_kfac_all.pt",
        "kfac_sha": EXPECTED_KFAC_SH_ALL_SHA,
        "has_step100": True,
        "d0_source": "6ed6f02",
    },
    {
        "arm": "S_HEAD_MED3",
        "heads": ((24, 1), (29, 3), (21, 0)),
        "ckpt_subdir": "gemma4_e2b_it_shead_arm",
        "kfac_rel": "gemma4_e2b_it_shead_arm/shead_kfac_all.pt",
        "kfac_sha": EXPECTED_KFAC_SH_ALL_SHA,
        "has_step100": True,
        "d0_source": "6ed6f02",
    },
    {
        "arm": "LAYER_LOW3",
        "heads": ((24, 5), (24, 6), (15, 0)),
        "ckpt_subdir": "gemma4_e2b_it_layer_low3",
        "kfac_rel": "gemma4_e2b_it_shead_arm/shead_kfac_ext_L15_18_20_21_24_27_29.pt",
        "kfac_sha": EXPECTED_KFAC_SH_EXT_SHA,
        "has_step100": True,
        "d0_source": None,
    },
    {
        "arm": "TESTC_KFAC",
        "heads": ((29, 1), (27, 7), (29, 5)),
        "ckpt_subdir": "gemma4_e2b_it_testc_kfac",
        "kfac_rel": "gemma4_e2b_it_testb_replay_fisher/frozen_testb_bundle.pt",
        "kfac_sha": EXPECTED_KFAC_TESTB_SHA,
        "has_step100": False,
        "d0_source": "56c95da",
    },
    {
        "arm": "CTRL_TESTC_KFAC",
        "heads": ((29, 6), (24, 0), (27, 0)),
        "ckpt_subdir": "gemma4_e2b_it_testc_kfac",
        "kfac_rel": "gemma4_e2b_it_testc_kfac/ctrl_kfac_all.pt",
        "kfac_sha": EXPECTED_KFAC_CTRL_SHA,
        "has_step100": False,
        "d0_source": "56c95da",
    },
)


def default_v4_dir() -> Path:
    return SCRIPT_DIR.parent / "v4_reasoning_unlock"


def default_ckpt_root() -> Path:
    return Path.home() / "systemone/saved_livesync_ckpts"


def default_report_path() -> Path:
    return default_v4_dir() / "exploratory_gemma4_e2b_it_step0_curvature_forecast_report.json"


def hname(lh: tuple[int, int]) -> str:
    return f"L{lh[0]}H{lh[1]}"


def mat_cos(a: np.ndarray, b: np.ndarray) -> float:
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na <= 0.0 or nb <= 0.0:
        return 0.0
    return float(np.sum(a * b) / (na * nb))


def proj_perp(x: np.ndarray, v_unit: np.ndarray) -> np.ndarray:
    """Orthogonal projection of x onto the subspace orthogonal to unit vector v_unit."""
    return x - float(np.sum(x * v_unit)) * v_unit


def apply_kfac_inv_eigh(
    X: np.ndarray,
    eg: np.ndarray,
    Qg: np.ndarray,
    ea: np.ndarray,
    Qa: np.ndarray,
    lam: float,
    mode: str = "b2iv_factored",
    mu: float = FROZEN_MU,
) -> np.ndarray:
    """Apply M^{-1}(X) in fp64 eigenspace of symmetric PSD K-FAC factors G, A."""
    egc = np.maximum(eg, 0.0)
    eac = np.maximum(ea, 0.0)
    M_mid = Qg.T @ X @ Qa
    if mode == "b2iv_factored":
        denom = (egc[:, None] + lam) * (eac[None, :] + lam)
    elif mode == "kron_lam":
        denom = egc[:, None] * eac[None, :] + lam
    elif mode == "mu_kron_tik1":
        denom = mu * (egc[:, None] * eac[None, :]) + 1.0
    elif mode == "b2iv_mu_scaled":
        sm = math.sqrt(mu)
        denom = (sm * egc[:, None] + lam) * (sm * eac[None, :] + lam)
    else:
        raise ValueError(f"Unknown mode: {mode}")
    return Qg @ (M_mid / denom) @ Qa.T


def oracle_alpha_r2_star(delta: np.ndarray, v_unit: np.ndarray, turn_perp: np.ndarray) -> dict[str, float]:
    """Diagnostic ONLY (never counts toward a label): best cos(delta, v + alpha * w_hat) with w_hat _|_ v."""
    nd = float(np.linalg.norm(delta))
    nt = float(np.linalg.norm(turn_perp))
    if nd <= 0.0 or nt <= 0.0:
        c1 = mat_cos(delta, v_unit)
        return {"r2_star_nonneg": c1, "alpha_star_nonneg": 0.0, "r2_star_signed": abs(c1), "alpha_star_signed": 0.0, "cos_delta_w": 0.0}
    w_hat = turn_perp / nt
    d_hat = delta / nd
    c1 = float(np.sum(d_hat * v_unit))
    c2 = float(np.sum(d_hat * w_hat))
    # Over alpha >= 0: cos(phi) v + sin(phi) w with phi in [0, pi/2]
    if c2 > 0.0 and c1 > 0.0:
        r2_nn = math.hypot(c1, c2)
        a_nn = c2 / c1
    elif c2 > 0.0 and c1 <= 0.0:
        r2_nn = c2
        a_nn = float("inf")
    else:
        r2_nn = c1
        a_nn = 0.0
    # Over signed alpha in R: max over phi in (-pi/2, pi/2)
    if c1 > 0.0:
        r2_sg = math.hypot(c1, c2)
        a_sg = c2 / c1
    else:
        r2_sg = abs(c2)
        a_sg = float("inf") if c2 >= 0.0 else float("-inf")
    return {
        "r2_star_nonneg": round(r2_nn, 6),
        "alpha_star_nonneg": round(a_nn, 6) if math.isfinite(a_nn) else None,
        "r2_star_signed": round(r2_sg, 6),
        "alpha_star_signed": round(a_sg, 6) if math.isfinite(a_sg) else None,
        "cos_delta_w": round(c2, 6),
    }


def transverse_null_percentile(
    delta_perp: np.ndarray,
    pred_perp: np.ndarray,
    v_unit: np.ndarray,
    rng: np.random.Generator,
    n_null: int = N_NULL_DIRS,
) -> dict[str, Any]:
    """Compute exact R3 cosine and empirical percentile against n_null random unit directions _|_ v_unit."""
    obs = mat_cos(delta_perp, pred_perp)
    ndp = float(np.linalg.norm(delta_perp))
    if ndp <= 0.0:
        return {"r3_cos": 0.0, "null_pct": 50.0, "null_rank_le": n_null // 2, "n_null": n_null, "above_p95": False, "null_mean": 0.0, "null_std": 0.0, "null_p95": 0.0, "null_p99": 0.0}
    dp_hat = (delta_perp / ndp).ravel()
    vu = v_unit.ravel()
    dim = dp_hat.size
    # Exact isotropic unit vector in {u : <u, vu> = 0}: sample z ~ N(0, I_d), project u = z - <z, vu> vu, normalise.
    # For speed/memory on d = 786,432, generate in chunks of 25 rows.
    null_c = np.empty(n_null, dtype=np.float64)
    pos = 0
    while pos < n_null:
        k = min(25, n_null - pos)
        z = rng.standard_normal((k, dim), dtype=np.float64)
        proj = z @ vu
        z -= proj[:, None] * vu[None, :]
        norms = np.linalg.norm(z, axis=1)
        null_c[pos : pos + k] = (z @ dp_hat) / norms
        pos += k
    rank_le = int(np.sum(null_c <= obs))
    p95 = float(np.percentile(null_c, 95.0))
    p99 = float(np.percentile(null_c, 99.0))
    pct = 100.0 * (rank_le / float(n_null))
    return {
        "r3_cos": round(obs, 6),
        "null_pct": round(pct, 2),
        "null_rank_le": rank_le,
        "n_null": n_null,
        "above_p95": bool(obs > p95),
        "null_mean": round(float(null_c.mean()), 6),
        "null_std": round(float(null_c.std(ddof=1)), 6),
        "null_p95": round(p95, 6),
        "null_p99": round(p99, 6),
        "theory_std_1_over_sqrt_dm1": round(1.0 / math.sqrt(dim - 1), 6),
    }


def load_d0_per_head_3seed_means(v4_dir: Path) -> tuple[dict[str, dict[str, Any]], dict[str, str]]:
    """Load exact saved per-head D0 R_curv / R_floor from 56c95da & 6ed6f02 (n = 12 unique heads)."""
    p56 = v4_dir / "exploratory_gemma4_e2b_it_testd_d0_curvature_report.json"
    p6e = v4_dir / "exploratory_gemma4_e2b_it_shead_d0_curvature_report.json"
    s56 = old_s2.sha256_file(p56)
    s6e = old_s2.sha256_file(p6e)
    assert s56 == EXPECTED_D0_56C_SHA, s56
    assert s6e == EXPECTED_D0_6ED_SHA, s6e
    d56 = json.loads(p56.read_text(encoding="utf-8"))
    d6e = json.loads(p6e.read_text(encoding="utf-8"))

    by_head: dict[str, dict[str, Any]] = {}
    for arm in ("TESTC_KFAC", "CTRL_TESTC_KFAC"):
        recs = d56["per_delta_results"][arm]
        assert len(recs) == 3
        per_s: dict[str, dict[str, float]] = {}
        for r in recs:
            sd = int(r["seed"])
            ph = r["kfac_curvature"]["per_head_r_curv_over_r_floor"]
            for hn, val in ph.items():
                per_s.setdefault(hn, {})[f"s{sd}"] = float(val)
        for hn, sm in sorted(per_s.items()):
            assert hn not in by_head, f"Duplicate D0 head {hn}"
            vals = [sm["s101"], sm["s102"], sm["s103"]]
            by_head[hn] = {"arm": arm, "source": "56c95da", "per_seed": sm, "mean_3seed": round(float(np.mean(vals)), 6), "std_3seed": round(float(np.std(vals, ddof=1)), 6)}

    per_s2: dict[str, tuple[str, dict[str, float]]] = {}
    for r in d6e["required_deltas_step500"]:
        arm = str(r["group_name"])
        sd = int(r["seed"])
        ph = r["kfac_curvature"]["per_head_r_curv_over_r_floor"]
        for hn, val in ph.items():
            per_s2.setdefault(hn, (arm, {}))[1][f"s{sd}"] = float(val)
    for hn, (arm, sm) in sorted(per_s2.items()):
        assert hn not in by_head, f"Duplicate D0 head {hn}"
        vals = [sm["s101"], sm["s102"], sm["s103"]]
        by_head[hn] = {"arm": arm, "source": "6ed6f02", "per_seed": sm, "mean_3seed": round(float(np.mean(vals)), 6), "std_3seed": round(float(np.std(vals, ddof=1)), 6)}

    assert len(by_head) == 12, f"Expected 12 unique audited D0 heads, got {len(by_head)}: {sorted(by_head)}"
    return by_head, {"d0_56c95da_sha256": s56, "d0_6ed6f02_sha256": s6e}


def score_labels_and_referee_c1_c3(
    r4_vnat_beta: dict[str, Any],
    top3_step500: dict[str, dict[str, Any]],
    beta_vnat_by_head: dict[str, float],
) -> dict[str, Any]:
    """Exact pre-registered 20:56 PT labels & blind referee predictions C1-C3."""
    top3_names = ("L24H7", "L24H3", "L15H1")
    n_u = int(r4_vnat_beta["n_unique_heads"])
    rho = float(r4_vnat_beta["spearman_rho"])
    bend_works = bool(n_u >= 9 and math.isfinite(rho) and rho >= 0.5)

    dir_detail: dict[str, Any] = {}
    for vkey in ("v_nat", "v_raw"):
        qual_heads = []
        per_h = {}
        for hn in top3_names:
            d_r21_hits = 0
            r3_hits = 0
            for s in SEEDS_3:
                sr = top3_step500[hn][f"s{s}"][vkey]
                if float(sr["r2_minus_r1"]) >= 0.05:
                    d_r21_hits += 1
                if bool(sr["r3_null"]["above_p95"]):
                    r3_hits += 1
            both_ok = bool(d_r21_hits >= 2 and r3_hits >= 2)
            if both_ok:
                qual_heads.append(hn)
            per_h[hn] = {"r2_minus_r1_ge_0p05_seeds": d_r21_hits, "r3_above_p95_seeds": r3_hits, "head_qualifies": both_ok}
        dir_detail[vkey] = {"n_qualifying_top3_heads": len(qual_heads), "qualifying_heads": qual_heads, "passes": bool(len(qual_heads) >= 2), "per_head": per_h}

    dir_works = bool(dir_detail["v_nat"]["passes"] or dir_detail["v_raw"]["passes"])

    # Blind referee C1-C3
    r1_vnat_means = {hn: round(float(np.mean([top3_step500[hn][f"s{s}"]["v_nat"]["r1_cos"] for s in SEEDS_3])), 6) for hn in top3_names}
    r1_vnat_all9 = {f"{hn}_s{s}": float(top3_step500[hn][f"s{s}"]["v_nat"]["r1_cos"]) for hn in top3_names for s in SEEDS_3}
    c1_means_ok = bool(all(0.2 <= v <= 0.6 for v in r1_vnat_means.values()))
    c1_all9_ok = bool(all(0.2 <= v <= 0.6 for v in r1_vnat_all9.values()))
    c2_ok = bool(not dir_works)
    b247 = float(beta_vnat_by_head["L24H7"])
    b243 = float(beta_vnat_by_head["L24H3"])
    b151 = float(beta_vnat_by_head["L15H1"])
    c3_ord_ok = bool(b247 > b151 and b243 > b151)
    c3_ok = bool(bend_works and c3_ord_ok)
    n_hit = int(c1_means_ok) + int(c2_ok) + int(c3_ok)

    return {
        "labels": {
            "BEND_FORECAST_WORKS": bend_works,
            "BEND_FORECAST_LABEL": "BEND_FORECAST_WORKS" if bend_works else "NOT_SHOWN",
            "DIRECTION_FORECAST_WORKS": dir_works,
            "DIRECTION_FORECAST_LABEL": "DIRECTION_FORECAST_WORKS" if dir_works else "NOT_SHOWN",
            "direction_breakdown": dir_detail,
        },
        "referee_scorecard_2056pt": {
            "status": "BLIND_BEFORE_PREREG_AND_RUN",
            "authority": "AUTHOR'S NOTE 2026-12-07 20:56 PT (C1-C3, locked before run)",
            "n_matched": n_hit,
            "n_total": 3,
            "overall_match": bool(n_hit == 3),
            "checks": {
                "C1_top3_r1_vnat_in_0p2_to_0p6": {
                    "match": c1_means_ok,
                    "companion_all_9_head_seeds_in_band": c1_all9_ok,
                    "per_head_3seed_mean": r1_vnat_means,
                    "per_head_seed_all9": r1_vnat_all9,
                },
                "C2_direction_forecast_works_false": {
                    "match": c2_ok,
                    "observed_direction_forecast_works": dir_works,
                },
                "C3_bend_works_and_L24H7_L24H3_gt_L15H1": {
                    "match": c3_ok,
                    "bend_forecast_works": bend_works,
                    "r4_vnat_beta_rho": round(rho, 6),
                    "ordering_both_L24_gt_L15H1": c3_ord_ok,
                    "beta_vnat_L24H7": round(b247, 6),
                    "beta_vnat_L24H3": round(b243, 6),
                    "beta_vnat_L15H1": round(b151, 6),
                },
            },
        },
    }


def compute_spearman_with_boot(
    xs: list[float],
    ys: list[float],
    head_order: list[str],
    rng: np.random.Generator,
    n_boot: int = 5000,
) -> dict[str, Any]:
    xa = np.asarray(xs, dtype=np.float64)
    ya = np.asarray(ys, dtype=np.float64)
    n = xa.size
    res = spearmanr(xa, ya)
    rho = float(res.statistic)
    pval = float(res.pvalue)
    # Pearon on raw values as descriptive companion
    pr = float(np.corrcoef(xa, ya)[0, 1]) if xa.std() > 0 and ya.std() > 0 else 0.0
    brhos = []
    for _ in range(n_boot):
        ix = rng.integers(0, n, size=n)
        bx, by = xa[ix], ya[ix]
        if np.unique(bx).size >= 2 and np.unique(by).size >= 2:
            brhos.append(float(spearmanr(bx, by).statistic))
    lo, hi = (float(np.percentile(brhos, 2.5)), float(np.percentile(brhos, 97.5))) if brhos else (rho, rho)
    return {
        "n_unique_heads": int(n),
        "head_order": list(head_order),
        "spearman_rho": round(rho, 6),
        "spearman_p_two_sided": round(pval, 6),
        "boot_ci95_lo": round(lo, 6),
        "boot_ci95_hi": round(hi, 6),
        "pearson_r_companion": round(pr, 6),
    }


def mode_self_test() -> None:
    import torch

    # 1. Seed disjointness & 15 unique heads
    used = set(range(20262641, 20262712)) | set(range(20263600, 20263610))
    assert {SEED_CURV_NULL, SEED_CURV_BOOT}.isdisjoint(used)
    all_h = [h for sp in ARM_SPECS for h in sp["heads"]]
    assert len(all_h) == 15 and len(set(all_h)) == 15
    assert tuple(sorted({l for l, _ in all_h})) == UNIQUE_LAYERS

    # 2. Exact penalty gradient: d/dW [mu * fisher_quad_penalty(W, G, A)] == mu * G @ W @ A
    rng = np.random.default_rng(7)
    A0 = rng.standard_normal((12, 12)); A_np = (A0 @ A0.T) / 12.0
    G0 = rng.standard_normal((8, 8)); G_np = (G0 @ G0.T) / 8.0
    W_t = torch.tensor(rng.standard_normal((8, 12)), dtype=torch.float64, requires_grad=True)
    A_t = torch.tensor(A_np, dtype=torch.float64)
    G_t = torch.tensor(G_np, dtype=torch.float64)
    loss_p = FROZEN_MU * tb_mod.fisher_quad_penalty(W_t, G_t, A_t)
    (g_auto,) = torch.autograd.grad(loss_p, W_t)
    g_ana = FROZEN_MU * (G_t @ W_t.detach() @ A_t)
    assert float((g_auto - g_ana).abs().max().item()) < 1e-10

    # 3. Exact B2(iv) inverse parity vs tb_mod.kfac_s_head_and_step_eigh
    ea, Qa = np.linalg.eigh(A_np)
    eg, Qg = np.linalg.eigh(G_np)
    g_np = rng.standard_normal((8, 12))
    u_inv = -apply_kfac_inv_eigh(g_np, eg, Qg, ea, Qa, B2IV_LAM, mode="b2iv_factored")
    # Forward apply (G + lam I) @ (-u_inv) @ (A + lam I) == g_np
    recon = (G_np + B2IV_LAM * np.eye(8)) @ (-u_inv) @ (A_np + B2IV_LAM * np.eye(12))
    assert float(np.max(np.abs(recon - g_np))) < 1e-11
    # Unfactored Kronecker check: (G x A + lam I) vec(-u_k) == vec(g_np)
    u_k = -apply_kfac_inv_eigh(g_np, eg, Qg, ea, Qa, B2IV_LAM, mode="kron_lam")
    recon_k = G_np @ (-u_k) @ A_np + B2IV_LAM * (-u_k)
    assert float(np.max(np.abs(recon_k - g_np))) < 1e-11

    # 4. Exact quadratic arc-length endpoint, R2*, and R3 null distribution
    v = np.zeros((4, 4)); v[0, 0] = 1.0
    w = np.zeros((4, 4)); w[0, 1] = 1.0
    delta = 0.8 * v + 0.6 * w
    o = oracle_alpha_r2_star(delta, v, 3.0 * w)
    assert abs(o["r2_star_nonneg"] - 1.0) < 1e-5 and abs(o["alpha_star_nonneg"] - 0.75) < 1e-5
    nr = transverse_null_percentile(proj_perp(delta, v), w, v, np.random.default_rng(99), n_null=200)
    assert abs(nr["r3_cos"] - 1.0) < 1e-6 and nr["above_p95"] is True and nr["null_pct"] == 100.0

    # 5. Streamed beta_h exactness: linear f(t) -> beta = 0; pure quadratic f(t) = f0 + t^2 c -> beta = 0.5
    f0 = rng.standard_normal((16, 32))
    c1 = rng.standard_normal((16, 32))
    c2 = rng.standard_normal((16, 32))
    b_lin = np.linalg.norm((f0 + c1) - 2.0 * (f0 + 0.5 * c1) + f0) / np.linalg.norm(c1)
    b_quad = np.linalg.norm((f0 + c2) - 2.0 * (f0 + 0.25 * c2) + f0) / np.linalg.norm(c2)
    assert b_lin < 1e-13 and abs(b_quad - 0.5) < 1e-13

    # 6. Label & C1-C3 scorer tests
    fake_t3 = {}
    for hn in ("L24H7", "L24H3", "L15H1"):
        fake_t3[hn] = {
            f"s{s}": {
                "v_nat": {"r1_cos": 0.4, "r2_minus_r1": 0.01, "r3_null": {"above_p95": True}},
                "v_raw": {"r1_cos": 0.3, "r2_minus_r1": 0.02, "r3_null": {"above_p95": False}},
            }
            for s in SEEDS_3
        }
    sc_hit = score_labels_and_referee_c1_c3({"n_unique_heads": 12, "spearman_rho": 0.72}, fake_t3, {"L24H7": 0.3, "L24H3": 0.25, "L15H1": 0.1})
    assert sc_hit["labels"]["BEND_FORECAST_WORKS"] is True
    assert sc_hit["labels"]["DIRECTION_FORECAST_WORKS"] is False
    assert sc_hit["referee_scorecard_2056pt"]["overall_match"] is True and sc_hit["referee_scorecard_2056pt"]["n_matched"] == 3
    fake_t3["L24H7"]["s101"]["v_nat"]["r2_minus_r1"] = 0.06
    fake_t3["L24H7"]["s102"]["v_nat"]["r2_minus_r1"] = 0.06
    fake_t3["L24H3"]["s101"]["v_nat"]["r2_minus_r1"] = 0.07
    fake_t3["L24H3"]["s103"]["v_nat"]["r2_minus_r1"] = 0.05
    sc_dir = score_labels_and_referee_c1_c3({"n_unique_heads": 12, "spearman_rho": 0.49}, fake_t3, {"L24H7": 0.1, "L24H3": 0.25, "L15H1": 0.2})
    assert sc_dir["labels"]["BEND_FORECAST_WORKS"] is False
    assert sc_dir["labels"]["DIRECTION_FORECAST_WORKS"] is True
    assert sc_dir["referee_scorecard_2056pt"]["n_matched"] == 1  # only C1

    # 7. Live upstream D0 reports, K-FAC SHAs, and all 15 step-500 + 9 step-100 saved delta files
    v4 = default_v4_dir()
    ck = default_ckpt_root()
    d0_map, _ = load_d0_per_head_3seed_means(v4)
    assert set(d0_map.keys()) == {
        "L24H7", "L24H3", "L15H1", "L24H1", "L29H3", "L21H0",
        "L29H1", "L27H7", "L29H5", "L29H6", "L24H0", "L27H0",
    }
    checked_kfac = set()
    n_500 = 0; n_100 = 0
    for sp in ARM_SPECS:
        kp = ck / sp["kfac_rel"]
        if str(kp) not in checked_kfac:
            assert old_s2.sha256_file(kp) == sp["kfac_sha"], (kp, sp["kfac_sha"])
            kd = torch.load(kp, map_location="cpu", weights_only=True)
            for l, h in sp["heads"]:
                assert str(l) in kd["A_all"] and f"{l}:{h}" in kd["G_all"], (kp.name, l, h)
            checked_kfac.add(str(kp))
        for s in SEEDS_3:
            p5 = ck / sp["ckpt_subdir"] / f"delta_{sp['arm']}_s{s}.pt"
            assert p5.is_file(), p5
            n_500 += 1
            if sp["has_step100"]:
                p1 = ck / sp["ckpt_subdir"] / f"delta_{sp['arm']}_s{s}_step100.pt"
                assert p1.is_file(), p1
                n_100 += 1
    assert n_500 == 15 and n_100 == 9
    print(f"SELF_TEST_OK: all 7 unit checks passed (15 unique heads, 12 D0 audited, 4 K-FAC caches, {n_500} step-500 & {n_100} step-100 deltas verified).")


def replay_single_tok_bf16_from_layer(
    lm: Any,
    cache_15: dict[str, Any],
    h_in_layer: Any,
    idxs: list[int],
    start_layer: int,
    dev: Any,
) -> Any:
    """Exact single-token bf16 replay starting at start_layer >= 15 using shared L13/L14 KV."""
    import torch

    B = len(idxs)
    off0 = start_layer - BASE_START_LAYER
    t_b = cache_15["t_pos"][idxs].to(dev)
    Lmax = int(t_b.max().item()) + 1
    h = h_in_layer[idxs].to(dev).unsqueeze(1)  # [B, 1, D] bf16
    ple = cache_15["ple"][idxs, off0:, :].to(dev)  # [B, 35 - start_layer, 256]

    ks = torch.zeros((B, 1, Lmax, 256), dtype=torch.bfloat16, device=dev)
    vs = torch.zeros((B, 1, Lmax, 256), dtype=torch.bfloat16, device=dev)
    kf = torch.zeros((B, 1, Lmax, 512), dtype=torch.bfloat16, device=dev)
    vf = torch.zeros((B, 1, Lmax, 512), dtype=torch.bfloat16, device=dev)
    for j, oi in enumerate(idxs):
        lj = int(cache_15["t_pos"][oi].item()) + 1
        ks[j, 0, :lj] = cache_15["ks"][oi].to(dev, non_blocking=True)
        vs[j, 0, :lj] = cache_15["vs"][oi].to(dev, non_blocking=True)
        kf[j, 0, :lj] = cache_15["kf"][oi].to(dev, non_blocking=True)
        vf[j, 0, :lj] = cache_15["vf"][oi].to(dev, non_blocking=True)
    k_i = torch.arange(Lmax, device=dev)[None, :]
    ok_full = (k_i <= t_b[:, None])[:, None, None, :]
    ok_slid = ok_full & (k_i > (t_b[:, None] - tb_mod.SLIDING_WINDOW))[:, None, None, :]
    neg = torch.finfo(torch.bfloat16).min
    z0 = torch.zeros((), dtype=torch.bfloat16, device=dev)
    mn = torch.full((), neg, dtype=torch.bfloat16, device=dev)
    masks = {"full_attention": torch.where(ok_full, z0, mn), "sliding_attention": torch.where(ok_slid, z0, mn)}
    pos_ids = t_b.unsqueeze(1)
    pe = {}
    for lt in lm.unique_layer_types:
        cs, sn = lm.rotary_emb(h, pos_ids, lt)
        pe[lt] = (cs.to(torch.bfloat16), sn.to(torch.bfloat16))
    skv = UserDict({"sliding_attention": (ks, vs), "full_attention": (kf, vf)})
    for step_off, li in enumerate(range(start_layer, int(lm.config.num_hidden_layers))):
        lt = lm.config.layer_types[li]
        h = lm.layers[li](
            h, ple[:, step_off : step_off + 1, :],
            shared_kv_states=skv, position_embeddings=pe[lt],
            attention_mask=masks[lt], position_ids=pos_ids,
        )
    return lm.norm(h)[:, 0, :]


def streamed_beta_and_kl_fp32(
    h0_all: Any,
    hh_all: Any,
    hr_all: Any,
    W_f32: Any,
    sc_val: float,
    dev: Any,
    chunk_size: int = VOCAB_CHUNK,
) -> dict[str, float]:
    """Streamed vocab-space fp32->fp64 output-bend scores & KL(p0 || pt) (VRAM ~200 MB extra)."""
    import torch
    import torch.nn.functional as F

    n = int(h0_all.shape[0])
    assert int(hh_all.shape[0]) == n and int(hr_all.shape[0]) == n
    num_l = 0.0; den_l = 0.0
    num_lp = 0.0; den_lp = 0.0
    num_p = 0.0; den_p = 0.0
    kl_h_sum = 0.0; kl_r_sum = 0.0
    with torch.no_grad():
        for st in range(0, n, chunk_size):
            en = min(n, st + chunk_size)
            l0 = gp_mod.apply_softcap(F.linear(h0_all[st:en].to(dev), W_f32), sc_val).double()
            lh = gp_mod.apply_softcap(F.linear(hh_all[st:en].to(dev), W_f32), sc_val).double()
            lr = gp_mod.apply_softcap(F.linear(hr_all[st:en].to(dev), W_f32), sc_val).double()
            d2_l = lr - 2.0 * lh + l0
            d1_l = lr - l0
            num_l += float((d2_l * d2_l).sum().item())
            den_l += float((d1_l * d1_l).sum().item())

            lp0 = F.log_softmax(l0, dim=-1)
            lph = F.log_softmax(lh, dim=-1)
            lpr = F.log_softmax(lr, dim=-1)
            d2_lp = lpr - 2.0 * lph + lp0
            d1_lp = lpr - lp0
            num_lp += float((d2_lp * d2_lp).sum().item())
            den_lp += float((d1_lp * d1_lp).sum().item())

            p0 = lp0.exp()
            ph = lph.exp()
            pr = lpr.exp()
            d2_p = pr - 2.0 * ph + p0
            d1_p = pr - p0
            num_p += float((d2_p * d2_p).sum().item())
            den_p += float((d1_p * d1_p).sum().item())

            kl_h_sum += float((p0 * (lp0 - lph)).sum().item())
            kl_r_sum += float((p0 * (lp0 - lpr)).sum().item())
            del l0, lh, lr, d2_l, d1_l, lp0, lph, lpr, d2_lp, d1_lp, p0, ph, pr, d2_p, d1_p

    kl_h = kl_h_sum / float(n)
    kl_r = kl_r_sum / float(n)
    beta_l = math.sqrt(num_l / den_l) if den_l > 0.0 else 0.0
    beta_lp = math.sqrt(num_lp / den_lp) if den_lp > 0.0 else 0.0
    beta_p = math.sqrt(num_p / den_p) if den_p > 0.0 else 0.0
    q_probe = (kl_r / (4.0 * kl_h)) if kl_h > 0.0 else 0.0
    return {
        "beta_h": round(beta_l, 6),
        "beta_h_logp": round(beta_lp, 6),
        "beta_h_prob": round(beta_p, 6),
        "logit_d2_norm": round(math.sqrt(num_l), 6),
        "logit_d1_norm": round(math.sqrt(den_l), 6),
        "kl_half": float(f"{kl_h:.8e}"),
        "kl_full": float(f"{kl_r:.8e}"),
        "q_probe": round(q_probe, 6),
    }


def mode_run(args: argparse.Namespace) -> None:
    import torch
    import torch.nn.functional as F
    from transformers import AutoTokenizer

    t_start = time.time()
    assert torch.cuda.is_available()
    v4 = default_v4_dir()
    ck = default_ckpt_root()
    rep_path = Path(args.report_path) if args.report_path else default_report_path()

    # 1. Load D0 3-seed per-head R_curv/R_floor (n = 12 unique heads) & exact K-FAC caches
    d0_map, d0_shas = load_d0_per_head_3seed_means(v4)
    kfac_cache: dict[str, dict[str, Any]] = {}
    head_meta: dict[tuple[int, int], dict[str, Any]] = {}
    for sp in ARM_SPECS:
        krel = sp["kfac_rel"]
        kp = ck / krel
        if krel not in kfac_cache:
            assert old_s2.sha256_file(kp) == sp["kfac_sha"], krel
            kfac_cache[krel] = torch.load(kp, map_location="cpu", weights_only=True)
        for lh in sp["heads"]:
            assert lh not in head_meta
            head_meta[lh] = {"arm": sp["arm"], "kfac_rel": krel, "ckpt_subdir": sp["ckpt_subdir"], "has_step100": sp["has_step100"], "d0_source": sp["d0_source"]}
    all_heads = [lh for sp in ARM_SPECS for lh in sp["heads"]]
    assert len(all_heads) == 15

    # Pre-load all 15 step-500 + 9 step-100 deltas in fp64 CPU & verify stored tr0 parity!
    deltas_500: dict[tuple[int, int], dict[int, np.ndarray]] = {lh: {} for lh in all_heads}
    deltas_100: dict[tuple[int, int], dict[int, np.ndarray]] = {lh: {} for lh in all_heads}
    delta_shas: dict[str, str] = {}
    stored_tr0_parity: dict[str, float] = {}
    for sp in ARM_SPECS:
        kd = kfac_cache[sp["kfac_rel"]]
        for s in SEEDS_3:
            p5 = ck / sp["ckpt_subdir"] / f"delta_{sp['arm']}_s{s}.pt"
            dq5, _, sha5 = d0_mod.load_delta_dq(p5)
            delta_shas[f"{sp['arm']}_s{s}"] = sha5
            tr0_sum = 0.0
            for lh in sp["heads"]:
                arr = dq5[lh].detach().to(torch.float64).cpu().numpy()
                deltas_500[lh][s] = arr
                A_t = kd["A_all"][str(lh[0])].double()
                G_t = kd["G_all"][f"{lh[0]}:{lh[1]}"].double()
                tr0_sum += d0_mod.quad_tr_f64(dq5[lh].double(), G_t, A_t)
            stored_tr0_parity[f"{sp['arm']}_s{s}"] = float(f"{tr0_sum:.8e}")
            if sp["has_step100"]:
                p1 = ck / sp["ckpt_subdir"] / f"delta_{sp['arm']}_s{s}_step100.pt"
                dq1, _, sha1 = d0_mod.load_delta_dq(p1)
                delta_shas[f"{sp['arm']}_s{s}_step100"] = sha1
                for lh in sp["heads"]:
                    deltas_100[lh][s] = dq1[lh].detach().to(torch.float64).cpu().numpy()

    # Verify stored_tr0 matches committed D0 reports to < 1e-6 rel diff!
    d56 = json.loads((v4 / "exploratory_gemma4_e2b_it_testd_d0_curvature_report.json").read_text(encoding="utf-8"))
    for arm in ("TESTC_KFAC", "CTRL_TESTC_KFAC"):
        for r in d56["per_delta_results"][arm]:
            k = f"{arm}_s{r['seed']}"
            ref_tr = float(r["stored_tr0"])
            assert abs(stored_tr0_parity[k] - ref_tr) / max(ref_tr, 1e-30) < 1e-5, (k, stored_tr0_parity[k], ref_tr)
    d6e = json.loads((v4 / "exploratory_gemma4_e2b_it_shead_d0_curvature_report.json").read_text(encoding="utf-8"))
    for r in d6e["required_deltas_step500"]:
        k = f"{r['group_name']}_s{r['seed']}"
        ref_tr = float(r["stored_kfac_tr0"])
        assert abs(stored_tr0_parity[k] - ref_tr) / max(ref_tr, 1e-30) < 1e-5, (k, stored_tr0_parity[k], ref_tr)
    print("[KFAC TR0 PARITY] All 12 D0-audited deltas match committed 56c95da/6ed6f02 stored_tr0 (< 1e-5 rel).", flush=True)

    # Pre-compute eigendecompositions of exact per-arm A_all & G_all in fp64 CPU
    eigh_A: dict[tuple[str, int], tuple[np.ndarray, np.ndarray]] = {}
    eigh_G: dict[tuple[int, int], tuple[np.ndarray, np.ndarray]] = {}
    G_np_map: dict[tuple[int, int], np.ndarray] = {}
    A_np_map: dict[tuple[int, int], np.ndarray] = {}
    for lh in all_heads:
        krel = head_meta[lh]["kfac_rel"]
        kd = kfac_cache[krel]
        ak = (krel, lh[0])
        if ak not in eigh_A:
            An = kd["A_all"][str(lh[0])].double().numpy()
            An = 0.5 * (An + An.T)
            ea, Qa = np.linalg.eigh(An)
            eigh_A[ak] = (ea, Qa)
        A_np_map[lh] = 0.5 * (kd["A_all"][str(lh[0])].double().numpy() + kd["A_all"][str(lh[0])].double().numpy().T)
        Gn = kd["G_all"][f"{lh[0]}:{lh[1]}"].double().numpy()
        Gn = 0.5 * (Gn + Gn.T)
        G_np_map[lh] = Gn
        eigh_G[lh] = np.linalg.eigh(Gn)

    # 2. Build deterministic c67f00ed (8,000 items) & 3,168-pos protection pool (ZERO held-out items read!)
    snap_it = Path.home() / ".cache/huggingface/hub/models--google--gemma-4-E2B-it/snapshots" / REV_E2B_IT
    gtok = AutoTokenizer.from_pretrained(str(snap_it), local_files_only=True)
    qtok = AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B-Base", local_files_only=True)

    chat50_p = v0935.default_chat50_path()
    assert old_s2.sha256_file(chat50_p) == v0935.EXPECTED_CHAT50_SHA
    chat50_reqs = list(json.loads(chat50_p.read_text(encoding="utf-8"))["requests"])
    wt_fish, _wt_hold, cf_prompts, _ch_prompts, pool_hashes = tb_mod.build_disjoint_wt2_and_chat_prompts(qtok, gtok, chat50_reqs)
    assert pool_hashes["wt2_fisher_sha256"] == EXPECTED_WT2_FISH_SHA
    assert pool_hashes["chat_fisher_prompts_sha256"] == EXPECTED_CHAT_FISH_SHA

    recs_cpu, _sidx, _acls, raw_prompts = g2s1_mod.build_g1_eval_records(gtok)
    excl_eval = {gtok.decode(r["ids_raw"][1:], skip_special_tokens=False) for r in recs_cpu}
    mix = v0935.build_training_mixes(qtok, gtok, raw_prompts)
    nc_ids = mix["nc_ids"]
    nc_ans = torch.tensor([int(x) for x in mix["nc_ans"]], dtype=torch.long)
    c67f_ids_sha = v0935.sha256_id_lists(nc_ids)
    c67f_sha = str(mix["hashes"]["c67f00ed_nc_sha256"])
    assert len(nc_ids) == 8000 and c67f_sha.startswith(EXPECTED_C67F_SHA), (len(nc_ids), c67f_sha)
    assert c67f_ids_sha == "b6e943cbe70aec145afc22d399188b9850850630a0738766b8524829251a2e95", c67f_ids_sha

    xs_ids, _xs_tags, _ = tb_mod.build_fresh_xstruct_nontest(gtok, excl_eval)
    assert len(xs_ids) == 1120 and v0935.sha256_id_lists(xs_ids) == EXPECTED_XSTRUCT_FULL_SHA
    del recs_cpu, _sidx, _acls, raw_prompts, excl_eval, mix, qtok, _wt_hold, _ch_prompts, _xs_tags
    stored_sa_meta = json.loads(kfac_cache["gemma4_e2b_it_shead_arm/shead_kfac_all.pt"]["meta_json"])
    print(f"[DATA OK] c67f00ed n={len(nc_ids)} sha={c67f_sha[:12]} | X_struct=1120 | WT2=1024 | chat_fisher_prompts={len(cf_prompts)}", flush=True)

    # 3. Load SINGLE bf16 GPU model
    print(f"[MODEL] Loading google/gemma-4-E2B-it@{REV_E2B_IT[:12]}...", flush=True)
    model, lm, layers, _norm, lm_head, softcap = gc_mod.load_base_model(snap_it, "gemma4")
    for p in model.parameters():
        p.requires_grad_(False)
    model.eval()
    dev = lm_head.weight.device
    W_lm = lm_head.weight.detach()
    sc_val = float(softcap)
    assert abs(sc_val - 30.0) < 1e-6
    D = int(lm.config.hidden_size)
    orig_snap = old_s2.snapshot_q_weights_any_hd(lm, list(UNIQUE_LAYERS))

    # Generate untouched greedy chat_fisher replies under sdpa (exact shead_arm parity!)
    gp_mod.set_gemma_attn_impl(model, "sdpa")
    cf_tks, _, cf_cuts = s0_mod.batch_greedy_with_cutoff(model, gtok, cf_prompts, tb_mod.CHAT_FISHER_MAX_NEW, 32, dev)
    assert list(cf_cuts) == list(stored_sa_meta["chat_cuts"]), "chat_fisher cutoff mismatch vs shead_kfac_all!"
    cf_full = [p + r for p, r in zip(cf_prompts, cf_tks)]
    cf_plens = [len(p) for p in cf_prompts]
    del cf_tks

    # Switch to eager for exact single-token & full-seq shared-KV prefix caching & replay
    gp_mod.set_gemma_attn_impl(model, "eager")

    # Cache 3,168-pos protection pool at start_layer = 15 (for Part B fp32 tail later)
    print("[CACHE POOL] Caching 3,168-pos protection pool prefix at L15...", flush=True)
    pool_c15 = {
        "wt_f": tb_mod.cache_full_seq_prefix(lm, wt_fish, BASE_START_LAYER, dev, batch_size=8),
        "ch_f": tb_mod.cache_full_seq_prefix(lm, cf_full, BASE_START_LAYER, dev, batch_size=8),
        "xs_full": tb_mod.cache_single_token_prefix(lm, xs_ids, BASE_START_LAYER, dev, batch_size=64),
    }
    pool_sels = {
        "wt_f": d0_mod.select_wt2_positions(pool_c15["wt_f"]),
        "ch_f": d0_mod.select_chat_positions(pool_c15["ch_f"], cf_plens),
    }
    n_wf = sum(len(b) for b, _ in pool_sels["wt_f"])
    n_cf = sum(len(b) for b, _ in pool_sels["ch_f"])
    assert n_wf == 1024 and n_cf == 1024 and int(pool_c15["xs_full"]["h_in"].shape[0]) == 1120, (n_wf, n_cf)

    # 4. PART A: Exact step-0 g0 & finite-difference CE gradient probes on full 8,000 c67f00ed pool
    t_a0 = time.time()
    print("[PART A] Caching c67f00ed (8,000 items) L15 single-token prefix once...", flush=True)
    c15_tr = tb_mod.cache_single_token_prefix(lm, nc_ids, BASE_START_LAYER, dev, batch_size=64)
    n_tr = len(nc_ids)
    n_inv = 1.0 / float(n_tr)

    # Compute g0 for ALL 15 heads + capture exact untouched pre-layer residual h_in[li] for li in UNIQUE_LAYERS!
    h_in_by_layer: dict[int, Any] = {li: torch.empty((n_tr, D), dtype=torch.bfloat16) for li in UNIQUE_LAYERS}
    g0_map: dict[tuple[int, int], Any] = {
        lh: torch.zeros((int(layers[lh[0]].self_attn.head_dim), D), dtype=torch.float64) for lh in all_heads
    }
    heads_by_layer: dict[int, list[int]] = {}
    for li, hi in all_heads:
        heads_by_layer.setdefault(li, []).append(hi)

    gl: dict[int, Any] = {}; xc: dict[int, Any] = {}; pre_h: dict[int, Any] = {}
    hks = []
    for li in UNIQUE_LAYERS:
        def _mk_pre(layer_i: int):
            def _pre(_m, args):
                pre_h[layer_i] = args[0][:, 0, :].detach().cpu()
            return _pre
        def _mk_post(layer_i: int):
            def _post(_m, args, out):
                xc[layer_i] = args[0][:, 0, :].detach().to(torch.float64)
                dl = torch.zeros_like(out, dtype=torch.float32, requires_grad=True)
                gl[layer_i] = dl
                return out + dl.to(out.dtype)
            return _post
        hks.append(layers[li].register_forward_pre_hook(_mk_pre(li)))
        hks.append(layers[li].self_attn.q_proj.register_forward_hook(_mk_post(li)))
    ce0_sum = 0.0
    try:
        for st in range(0, n_tr, 64):
            en = min(n_tr, st + 64)
            ix = list(range(st, en))
            gl.clear(); xc.clear(); pre_h.clear()
            hr = tb_mod.replay_single_token_batch(lm, c15_tr, ix, dev)
            lg = gp_mod.apply_softcap(F.linear(hr.to(W_lm.dtype), W_lm).float(), sc_val)
            loss_b = F.cross_entropy(lg, nc_ans[st:en].to(dev), reduction="sum")
            ce0_sum += float(loss_b.item())
            loss_b.backward()
            for li in UNIQUE_LAYERS:
                h_in_by_layer[li][st:en] = pre_h[li]
                hd = int(layers[li].self_attn.head_dim)
                gg = gl[li].grad.detach()[:, 0, :].view(en - st, tb_mod.N_Q_HEADS, hd).to(torch.float64)
                xli = xc[li]
                for hi in heads_by_layer[li]:
                    g0_map[(li, hi)] += (gg[:, hi, :].T @ xli).cpu()
            del hr, lg, loss_b
    finally:
        for hk in hks:
            hk.remove()
    ce0_mean = ce0_sum * n_inv
    g0_np: dict[tuple[int, int], np.ndarray] = {lh: (g0_map[lh].numpy() * n_inv) for lh in all_heads}
    del g0_map
    assert float((h_in_by_layer[15] - c15_tr["h_in"]).abs().max().item()) == 0.0
    print(f"  [g0 OK] mean_ce={ce0_mean:.6f} ({time.time() - t_a0:.1f}s) | TOP3 ||g0||: "
          + ", ".join(f"{hname(h)}={np.linalg.norm(g0_np[h]):.5f}" for h in ((24, 7), (24, 3), (15, 1))), flush=True)

    # Sanity check against e22679d numerator-alone report for TOP3 heads
    shuf_p = v4 / "exploratory_gemma4_e2b_it_shead_shuffle_ctrl_report.json"
    shuf_parity = {}
    if shuf_p.is_file():
        sr = json.loads(shuf_p.read_text(encoding="utf-8"))
        for r in sr.get("top15_real_numerator_alone", []):
            hn_r = r.get("head")
            for lh in all_heads:
                if hname(lh) == hn_r and "numer_real_fro2" in r:
                    obs_n = float(np.sum(g0_np[lh] ** 2))
                    ref_n = float(r["numer_real_fro2"])
                    rel = abs(obs_n - ref_n) / max(ref_n, 1e-30)
                    shuf_parity[hn_r] = {"obs_g0_sq": round(obs_n, 8), "ref_e22679d": round(ref_n, 8), "rel_diff": float(f"{rel:.3e}")}
                    assert rel < 1e-2, (hn_r, obs_n, ref_n, rel)  # 8k vs 1k length-bucket bf16 padding tol across 20 layers (L15H1=0.39%, L24H7=0.007%)
        print(f"  [g0 PARITY vs e22679d] {shuf_parity}", flush=True)

    # Build deterministic step-0 unit directions: v_nat (B2(iv) lam=0.01), v_raw, v_adam + side-check v_nat variants
    step0_dirs: dict[tuple[int, int], dict[str, Any]] = {}
    for lh in all_heads:
        g0 = g0_np[lh]
        krel = head_meta[lh]["kfac_rel"]
        ea, Qa = eigh_A[(krel, lh[0])]
        eg, Qg = eigh_G[lh]
        g0_norm = float(np.linalg.norm(g0))
        v_raw = -g0 / g0_norm
        u_nat = -apply_kfac_inv_eigh(g0, eg, Qg, ea, Qa, B2IV_LAM, mode="b2iv_factored")
        unat_norm = float(np.linalg.norm(u_nat))
        v_nat = u_nat / unat_norm
        sgn = np.sign(g0)
        n_zeros = int(np.sum(sgn == 0.0))
        v_adam = -sgn / float(np.linalg.norm(sgn))
        # Unfactored & scaled side checks (CPU fp64 only)
        u_kron_l = -apply_kfac_inv_eigh(g0, eg, Qg, ea, Qa, B2IV_LAM, mode="kron_lam")
        u_kron_l2 = -apply_kfac_inv_eigh(g0, eg, Qg, ea, Qa, B2IV_LAM ** 2, mode="kron_lam")
        u_muk = -apply_kfac_inv_eigh(g0, eg, Qg, ea, Qa, B2IV_LAM, mode="mu_kron_tik1", mu=FROZEN_MU)
        u_b2mu = -apply_kfac_inv_eigh(g0, eg, Qg, ea, Qa, B2IV_LAM, mode="b2iv_mu_scaled", mu=FROZEN_MU)
        step0_dirs[lh] = {
            "g0_norm": g0_norm,
            "unat_norm": unat_norm,
            "d_params": int(g0.size),
            "g0_exact_zeros": n_zeros,
            "v_nat": v_nat,
            "v_raw": v_raw,
            "v_adam": v_adam,
            "cos_vnat_vraw": round(mat_cos(v_nat, v_raw), 6),
            "cos_vnat_vadam": round(mat_cos(v_nat, v_adam), 6),
            "cos_vraw_vadam": round(mat_cos(v_raw, v_adam), 6),
            "side_v": {
                "kron_lam001": u_kron_l / float(np.linalg.norm(u_kron_l)),
                "kron_lam1e4": u_kron_l2 / float(np.linalg.norm(u_kron_l2)),
                "mu_kron_tik1": u_muk / float(np.linalg.norm(u_muk)),
                "b2iv_mu_scaled": u_b2mu / float(np.linalg.norm(u_b2mu)),
            },
        }

    # Explicit finite-perturbation gradient parity assertion: full lm(input_ids) vs single-token replay at theta_0 + 1.0 * v_nat!
    grad_replay_parity = {}
    sub4_ids = nc_ids[:4]
    sub4_ans = nc_ans[:4].to(dev)
    inp4, att4 = gp_mod.make_padded_batch(sub4_ids, g1_mod.PAD_ID, dev)
    lp4 = torch.tensor([len(s) - 1 for s in sub4_ids], dtype=torch.long, device=dev)
    for test_lh in ((15, 1), (24, 7)):
        li, hi = test_lh
        hd = int(layers[li].self_attn.head_dim)
        dq_t = torch.tensor(PROBE_R * step0_dirs[test_lh]["v_nat"], dtype=torch.float32, device=dev)
        # (i) Full lm() forward/backward with fp32 delta param hook (exact training style)
        dq_p = dq_t.clone().detach().requires_grad_(True)
        def _full_hk(_m, args, out):
            x = args[0]
            add = (x.float() @ dq_p.T).to(out.dtype)
            out2 = out.clone()
            out2[:, :, hi * hd : (hi + 1) * hd] = out2[:, :, hi * hd : (hi + 1) * hd] + add
            return out2
        h_f = layers[li].self_attn.q_proj.register_forward_hook(_full_hk)
        try:
            hs_f = lm(input_ids=inp4, attention_mask=att4, use_cache=False).last_hidden_state
            hr_f = hs_f[torch.arange(4, device=dev), lp4, :]
            lg_f = gp_mod.apply_softcap(F.linear(hr_f.to(W_lm.dtype), W_lm).float(), sc_val)
            F.cross_entropy(lg_f, sub4_ans, reduction="sum").backward()
            g_full = dq_p.grad.detach().double().cpu().numpy()
        finally:
            h_f.remove()
        # (ii) Single-token replay from h_in_by_layer[li]
        xc_s = {}; dl_s = {}
        def _rep_hk(_m, args, out):
            x = args[0]
            xc_s[0] = x[:, 0, :].detach().to(torch.float64)
            add = (x.float() @ dq_t.T).to(out.dtype)
            dl = torch.zeros_like(out[:, :, hi * hd : (hi + 1) * hd], dtype=torch.float32, requires_grad=True)
            dl_s[0] = dl
            out2 = out.clone()
            out2[:, :, hi * hd : (hi + 1) * hd] = out2[:, :, hi * hd : (hi + 1) * hd] + add + dl.to(out.dtype)
            return out2
        h_r = layers[li].self_attn.q_proj.register_forward_hook(_rep_hk)
        try:
            hr_r = replay_single_tok_bf16_from_layer(lm, c15_tr, h_in_by_layer[li], [0, 1, 2, 3], li, dev)
            lg_r = gp_mod.apply_softcap(F.linear(hr_r.to(W_lm.dtype), W_lm).float(), sc_val)
            F.cross_entropy(lg_r, sub4_ans, reduction="sum").backward()
            g_rep = (dl_s[0].grad.detach()[:, 0, :].to(torch.float64).T @ xc_s[0]).cpu().numpy()
        finally:
            h_r.remove()
        # (iii) Full lm() with perturbation ONLY on readout token (proves exact 0.0 shared-KV independence!)
        dq_last = dq_t.clone().detach().requires_grad_(True)
        def _last_hk(_m, args, out):
            out2 = out.clone()
            for bi_ in range(4):
                pi_ = int(lp4[bi_].item())
                add_ = (args[0][bi_ : bi_ + 1, pi_ : pi_ + 1, :].float() @ dq_last.T).to(out.dtype)
                out2[bi_ : bi_ + 1, pi_ : pi_ + 1, hi * hd : (hi + 1) * hd] = out2[bi_ : bi_ + 1, pi_ : pi_ + 1, hi * hd : (hi + 1) * hd] + add_
            return out2
        h_l = layers[li].self_attn.q_proj.register_forward_hook(_last_hk)
        try:
            hs_l = lm(input_ids=inp4, attention_mask=att4, use_cache=False).last_hidden_state
            hr_l = hs_l[torch.arange(4, device=dev), lp4, :]
            lg_l = gp_mod.apply_softcap(F.linear(hr_l.to(W_lm.dtype), W_lm).float(), sc_val)
            F.cross_entropy(lg_l, sub4_ans, reduction="sum").backward()
            g_last = dq_last.grad.detach().double().cpu().numpy()
        finally:
            h_l.remove()
        rel_all_vs_last = float(np.linalg.norm(g_full - g_last) / max(np.linalg.norm(g_full), 1e-30))
        assert rel_all_vs_last < 1e-6, (test_lh, rel_all_vs_last)
        # (iv) Single-token replay from L15 vs from h_in_by_layer[li] on EXACT bs=64 batch ix=[0..63]!
        ix64 = list(range(64))
        ans64 = nc_ans[:64].to(dev)
        xc_15 = {}; dl_15 = {}
        def _rep15_hk(_m, args, out):
            x = args[0]
            xc_15[0] = x[:, 0, :].detach().to(torch.float64)
            add = (x.float() @ dq_t.T).to(out.dtype)
            dl = torch.zeros_like(out[:, :, hi * hd : (hi + 1) * hd], dtype=torch.float32, requires_grad=True)
            dl_15[0] = dl
            out2 = out.clone()
            out2[:, :, hi * hd : (hi + 1) * hd] = out2[:, :, hi * hd : (hi + 1) * hd] + add + dl.to(out.dtype)
            return out2
        h_15 = layers[li].self_attn.q_proj.register_forward_hook(_rep15_hk)
        try:
            hr_15 = tb_mod.replay_single_token_batch(lm, c15_tr, ix64, dev)
            lg_15 = gp_mod.apply_softcap(F.linear(hr_15.to(W_lm.dtype), W_lm).float(), sc_val)
            F.cross_entropy(lg_15, ans64, reduction="sum").backward()
            g_rep15 = (dl_15[0].grad.detach()[:, 0, :].to(torch.float64).T @ xc_15[0]).cpu().numpy()
            xc_15.clear(); dl_15.clear()
            hr_li = replay_single_tok_bf16_from_layer(lm, c15_tr, h_in_by_layer[li], ix64, li, dev)
            lg_li = gp_mod.apply_softcap(F.linear(hr_li.to(W_lm.dtype), W_lm).float(), sc_val)
            F.cross_entropy(lg_li, ans64, reduction="sum").backward()
            g_repli = (dl_15[0].grad.detach()[:, 0, :].to(torch.float64).T @ xc_15[0]).cpu().numpy()
        finally:
            h_15.remove()
        del ans64
        rel_li_vs_15 = float(np.linalg.norm(g_repli - g_rep15) / max(np.linalg.norm(g_rep15), 1e-30))
        assert rel_li_vs_15 < 1e-4, (test_lh, rel_li_vs_15)
        rel_g = float(np.linalg.norm(g_full - g_rep) / max(np.linalg.norm(g_full), 1e-30))
        cos_g = mat_cos(g_full, g_rep)
        grad_replay_parity[hname(test_lh)] = {
            "rel_full_all_vs_last_token_exact": rel_all_vs_last,
            "rel_replay_li_vs_L15": float(f"{rel_li_vs_15:.3e}"),
            "bf16_gemm_M_L_vs_M_1_rel_frob": float(f"{rel_g:.3e}"),
            "bf16_gemm_M_L_vs_M_1_cos": round(cos_g, 7),
        }
        assert cos_g > 0.95, (test_lh, rel_g, cos_g)
    del inp4, att4, lp4, sub4_ans, hs_f, hr_f, lg_f, hs_l, hr_l, lg_l, hr_r, lg_r, hr_15, lg_15, hr_li, lg_li, dq_t, dq_p, dq_last, xc_s, dl_s, xc_15, dl_15
    print(f"  [FINITE-PERTURB GRAD PARITY (r=1.0)] {grad_replay_parity}", flush=True)

    # Run all 15 heads x 3 directions (v_nat, v_raw, v_adam) = 45 full-8,000-item finite-difference CE probes
    fd_probes: dict[tuple[int, int], dict[str, dict[str, Any]]] = {lh: {} for lh in all_heads}
    probe_bs = 64  # exact same batch size as g0 pass so g_ce(r) - g0 has zero bf16 batch-shape offset
    p_cnt = 0
    for li in UNIQUE_LAYERS:
        hd = int(layers[li].self_attn.head_dim)
        h_layer_in = h_in_by_layer[li]
        for hi in heads_by_layer[li]:
            lh = (li, hi)
            g0 = g0_np[lh]
            Gn = G_np_map[lh]
            An = A_np_map[lh]
            for vkey in ("v_nat", "v_raw", "v_adam"):
                tp0 = time.time()
                p_cnt += 1
                v_np = step0_dirs[lh][vkey]
                dq_t = torch.tensor(PROBE_R * v_np, dtype=torch.float32, device=dev)
                g_acc = torch.zeros((hd, D), dtype=torch.float64)
                xc_s = {}; dl_s = {}
                def _phk(_m, args, out):
                    x = args[0]
                    xc_s[0] = x[:, 0, :].detach().to(torch.float64)
                    add = (x.float() @ dq_t.T).to(out.dtype)
                    dl = torch.zeros((out.shape[0], out.shape[1], hd), dtype=torch.float32, device=out.device, requires_grad=True)
                    dl_s[0] = dl
                    out2 = out.clone()
                    out2[:, :, hi * hd : (hi + 1) * hd] = out2[:, :, hi * hd : (hi + 1) * hd] + add + dl.to(out.dtype)
                    return out2
                hk = layers[li].self_attn.q_proj.register_forward_hook(_phk)
                ce_r_sum = 0.0
                try:
                    for st in range(0, n_tr, probe_bs):
                        en = min(n_tr, st + probe_bs)
                        ix = list(range(st, en))
                        xc_s.clear(); dl_s.clear()
                        hr = replay_single_tok_bf16_from_layer(lm, c15_tr, h_layer_in, ix, li, dev)
                        lg = gp_mod.apply_softcap(F.linear(hr.to(W_lm.dtype), W_lm).float(), sc_val)
                        lb = F.cross_entropy(lg, nc_ans[st:en].to(dev), reduction="sum")
                        ce_r_sum += float(lb.item())
                        lb.backward()
                        g_acc += (dl_s[0].grad.detach()[:, 0, :].to(torch.float64).T @ xc_s[0]).cpu()
                        del hr, lg, lb
                finally:
                    hk.remove()
                del dq_t
                g_ce_r = g_acc.numpy() * n_inv
                a_ce = (g_ce_r - g0) / PROBE_R
                a_pen = FROZEN_MU * (Gn @ v_np @ An)
                a_tot = a_ce + a_pen
                fd_probes[lh][vkey] = {
                    "ce_at_r": round(ce_r_sum * n_inv, 6),
                    "delta_ce_at_r": round(ce_r_sum * n_inv - ce0_mean, 6),
                    "a_ce": a_ce,
                    "a_pen": a_pen,
                    "a_tot": a_tot,
                    "a_ce_norm": round(float(np.linalg.norm(a_ce)), 6),
                    "a_pen_norm": round(float(np.linalg.norm(a_pen)), 6),
                    "a_tot_norm": round(float(np.linalg.norm(a_tot)), 6),
                    "cos_ace_apen": round(mat_cos(a_ce, a_pen), 6),
                    "g_ce_r_norm": round(float(np.linalg.norm(g_ce_r)), 6),
                    "probe_sec": round(time.time() - tp0, 2),
                }
                if p_cnt % 9 == 0 or lh == (24, 7):
                    fp = fd_probes[lh][vkey]
                    print(f"  [FD {p_cnt:2d}/45] {hname(lh):5s} {vkey:6s} dCE={fp['delta_ce_at_r']:+.5f} ||a_ce||={fp['a_ce_norm']:.4f} ||a_pen||={fp['a_pen_norm']:.4f} ||a_tot||={fp['a_tot_norm']:.4f} ({fp['probe_sec']:.1f}s)", flush=True)
    del c15_tr, h_in_by_layer, nc_ids, nc_ans
    part_a_sec = round(time.time() - t_a0, 2)
    print(f"[PART A DONE] 45 full-8,000 FD probes finished in {part_a_sec:.1f}s.", flush=True)

    # Confirm exact zero mutation on bf16 model before offloading
    assert old_s2.verify_untargeted_rows_exact_any_hd(lm, orig_snap, [])["untargeted_q_o_and_donor_k_exact_match"] is True

    # 5. PART B: True IEEE fp32-tail output-bend scores beta_h & q_probe on 3,168-pos pool (allow_tf32=False!)
    t_b0 = time.time()
    print("[PART B] Offloading bf16 model -> building IEEE fp32 tail L15..L34 (allow_tf32=False)...", flush=True)
    prev_matmul_tf32 = bool(torch.backends.cuda.matmul.allow_tf32)
    prev_cudnn_tf32 = bool(torch.backends.cudnn.allow_tf32)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    try:
        W_f32_cpu = W_lm.detach().float().cpu().clone()
        del W_lm
        model.to("cpu")
        gc.collect(); torch.cuda.empty_cache()
        lm.rotary_emb.to(dev)

        layers_f32 = torch.nn.ModuleList([copy.deepcopy(lm.layers[li]).to(dtype=torch.float32, device=dev) for li in range(BASE_START_LAYER, 35)])
        norm_f32 = copy.deepcopy(lm.norm).to(dtype=torch.float32, device=dev)
        W_f32 = W_f32_cpu.to(dev)
        del W_f32_cpu
        for p in layers_f32.parameters():
            p.requires_grad_(False)
        for p in norm_f32.parameters():
            p.requires_grad_(False)
        orig_q_f32 = {li: layers_f32[li - BASE_START_LAYER].self_attn.q_proj.weight.detach().cpu().clone() for li in UNIQUE_LAYERS}
        vram_fp32_mb = round(torch.cuda.memory_allocated() / (1024.0 * 1024.0), 2)
        print(f"  [FP32 TAIL READY] VRAM={vram_fp32_mb:.1f} MB (target < 8192 MB)", flush=True)
        assert vram_fp32_mb < 8192.0, vram_fp32_mb

        # Pre-compute untouched fp32 h0 [3168, D] AND exact intermediate fp32 inputs at UNIQUE_LAYERS
        inter_full: dict[str, dict[int, list[Any]]] = {"wt_f": {l: [] for l in UNIQUE_LAYERS}, "ch_f": {l: [] for l in UNIQUE_LAYERS}}
        h0_parts: list[Any] = []
        with torch.no_grad():
            for pkey in ("wt_f", "ch_f"):
                for blk, (sb, sp_) in zip(pool_c15[pkey], pool_sels[pkey]):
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
                    pe = {lt: tuple(t.float() for t in lm.rotary_emb(h, pos_ids, lt)) for lt in lm.unique_layer_types}
                    skv = UserDict({
                        "sliding_attention": (blk["ks"].to(dev, dtype=torch.float32), blk["vs"].to(dev, dtype=torch.float32)),
                        "full_attention": (blk["kf"].to(dev, dtype=torch.float32), blk["vf"].to(dev, dtype=torch.float32)),
                    })
                    for off, li in enumerate(range(BASE_START_LAYER, 35)):
                        if li in inter_full[pkey]:
                            inter_full[pkey][li].append(h.detach().cpu().clone())
                        lt = lm.config.layer_types[li]
                        h = layers_f32[off](h, ple[:, :, off, :], shared_kv_states=skv, position_embeddings=pe[lt], attention_mask=masks[lt], position_ids=pos_ids)
                    hn_ = norm_f32(h)
                    if sb:
                        h0_parts.append(hn_[torch.tensor(sb, device=dev), torch.tensor(sp_, device=dev)].cpu())
                    del h, ple, att, masks, pe, skv, hn_

            xs_c = pool_c15["xs_full"]
            n_xs = int(xs_c["h_in"].shape[0])
            inter_xs: dict[int, Any] = {l: torch.empty((n_xs, D), dtype=torch.float32) for l in UNIQUE_LAYERS}
            for st in range(0, n_xs, 64):
                en = min(n_xs, st + 64)
                ix = list(range(st, en))
                t_b = xs_c["t_pos"][ix].to(dev)
                Lmax = int(t_b.max().item()) + 1
                h = xs_c["h_in"][ix].to(dev, dtype=torch.float32).unsqueeze(1)
                ple = xs_c["ple"][ix].to(dev, dtype=torch.float32)
                ks = torch.zeros((en - st, 1, Lmax, 256), dtype=torch.float32, device=dev)
                vs = torch.zeros((en - st, 1, Lmax, 256), dtype=torch.float32, device=dev)
                kf = torch.zeros((en - st, 1, Lmax, 512), dtype=torch.float32, device=dev)
                vf = torch.zeros((en - st, 1, Lmax, 512), dtype=torch.float32, device=dev)
                for j, oi in enumerate(ix):
                    lj = int(xs_c["t_pos"][oi].item()) + 1
                    ks[j, 0, :lj] = xs_c["ks"][oi].to(dev, dtype=torch.float32)
                    vs[j, 0, :lj] = xs_c["vs"][oi].to(dev, dtype=torch.float32)
                    kf[j, 0, :lj] = xs_c["kf"][oi].to(dev, dtype=torch.float32)
                    vf[j, 0, :lj] = xs_c["vf"][oi].to(dev, dtype=torch.float32)
                k_i = torch.arange(Lmax, device=dev)[None, :]
                ok_full = (k_i <= t_b[:, None])[:, None, None, :]
                ok_slid = ok_full & (k_i > (t_b[:, None] - tb_mod.SLIDING_WINDOW))[:, None, None, :]
                neg = torch.finfo(torch.float32).min
                z0 = torch.zeros((), dtype=torch.float32, device=dev)
                mn = torch.full((), neg, dtype=torch.float32, device=dev)
                masks = {"full_attention": torch.where(ok_full, z0, mn), "sliding_attention": torch.where(ok_slid, z0, mn)}
                pos_ids = t_b.unsqueeze(1)
                pe = {lt: tuple(t.float() for t in lm.rotary_emb(h, pos_ids, lt)) for lt in lm.unique_layer_types}
                skv = UserDict({"sliding_attention": (ks, vs), "full_attention": (kf, vf)})
                for off, li in enumerate(range(BASE_START_LAYER, 35)):
                    if li in inter_xs:
                        inter_xs[li][st:en] = h[:, 0, :].detach().cpu()
                    lt = lm.config.layer_types[li]
                    h = layers_f32[off](h, ple[:, off : off + 1, :], shared_kv_states=skv, position_embeddings=pe[lt], attention_mask=masks[lt], position_ids=pos_ids)
                h0_parts.append(norm_f32(h)[:, 0, :].cpu())
                del h, ple, ks, vs, kf, vf, masks, pe, skv
        h0_all = torch.cat(h0_parts, dim=0)
        assert tuple(h0_all.shape) == (3168, D), h0_all.shape

        def _collect_pool_from_layer(start_l: int) -> Any:
            off0 = start_l - BASE_START_LAYER
            parts: list[Any] = []
            with torch.no_grad():
                for pkey in ("wt_f", "ch_f"):
                    for bi, (blk, (sb, sp_)) in enumerate(zip(pool_c15[pkey], pool_sels[pkey])):
                        if not sb:
                            continue
                        h = inter_full[pkey][start_l][bi].to(dev)
                        ple = blk["ple"][:, :, off0:, :].to(dev, dtype=torch.float32)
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
                        pe = {lt: tuple(t.float() for t in lm.rotary_emb(h, pos_ids, lt)) for lt in lm.unique_layer_types}
                        skv = UserDict({
                            "sliding_attention": (blk["ks"].to(dev, dtype=torch.float32), blk["vs"].to(dev, dtype=torch.float32)),
                            "full_attention": (blk["kf"].to(dev, dtype=torch.float32), blk["vf"].to(dev, dtype=torch.float32)),
                        })
                        for so, li_ in enumerate(range(start_l, 35)):
                            lt = lm.config.layer_types[li_]
                            h = layers_f32[off0 + so](h, ple[:, :, so, :], shared_kv_states=skv, position_embeddings=pe[lt], attention_mask=masks[lt], position_ids=pos_ids)
                        hn_ = norm_f32(h)
                        parts.append(hn_[torch.tensor(sb, device=dev), torch.tensor(sp_, device=dev)].cpu())
                        del h, ple, att, masks, pe, skv, hn_
                for st in range(0, n_xs, 64):
                    en = min(n_xs, st + 64)
                    ix = list(range(st, en))
                    t_b = xs_c["t_pos"][ix].to(dev)
                    Lmax = int(t_b.max().item()) + 1
                    h = inter_xs[start_l][ix].to(dev).unsqueeze(1)
                    ple = xs_c["ple"][ix, off0:, :].to(dev, dtype=torch.float32)
                    ks = torch.zeros((en - st, 1, Lmax, 256), dtype=torch.float32, device=dev)
                    vs = torch.zeros((en - st, 1, Lmax, 256), dtype=torch.float32, device=dev)
                    kf = torch.zeros((en - st, 1, Lmax, 512), dtype=torch.float32, device=dev)
                    vf = torch.zeros((en - st, 1, Lmax, 512), dtype=torch.float32, device=dev)
                    for j, oi in enumerate(ix):
                        lj = int(xs_c["t_pos"][oi].item()) + 1
                        ks[j, 0, :lj] = xs_c["ks"][oi].to(dev, dtype=torch.float32)
                        vs[j, 0, :lj] = xs_c["vs"][oi].to(dev, dtype=torch.float32)
                        kf[j, 0, :lj] = xs_c["kf"][oi].to(dev, dtype=torch.float32)
                        vf[j, 0, :lj] = xs_c["vf"][oi].to(dev, dtype=torch.float32)
                    k_i = torch.arange(Lmax, device=dev)[None, :]
                    ok_full = (k_i <= t_b[:, None])[:, None, None, :]
                    ok_slid = ok_full & (k_i > (t_b[:, None] - tb_mod.SLIDING_WINDOW))[:, None, None, :]
                    neg = torch.finfo(torch.float32).min
                    z0 = torch.zeros((), dtype=torch.float32, device=dev)
                    mn = torch.full((), neg, dtype=torch.float32, device=dev)
                    masks = {"full_attention": torch.where(ok_full, z0, mn), "sliding_attention": torch.where(ok_slid, z0, mn)}
                    pos_ids = t_b.unsqueeze(1)
                    pe = {lt: tuple(t.float() for t in lm.rotary_emb(h, pos_ids, lt)) for lt in lm.unique_layer_types}
                    skv = UserDict({"sliding_attention": (ks, vs), "full_attention": (kf, vf)})
                    for so, li_ in enumerate(range(start_l, 35)):
                        lt = lm.config.layer_types[li_]
                        h = layers_f32[off0 + so](h, ple[:, so : so + 1, :], shared_kv_states=skv, position_embeddings=pe[lt], attention_mask=masks[lt], position_ids=pos_ids)
                    parts.append(norm_f32(h)[:, 0, :].cpu())
                    del h, ple, ks, vs, kf, vf, masks, pe, skv
            return torch.cat(parts, dim=0)

        def _set_head_f32(li_: int, hi_: int, scale_v: np.ndarray | None) -> None:
            w = layers_f32[li_ - BASE_START_LAYER].self_attn.q_proj.weight
            hd_ = int(layers_f32[li_ - BASE_START_LAYER].self_attn.head_dim)
            with torch.no_grad():
                w.copy_(orig_q_f32[li_].to(dev))
                if scale_v is not None:
                    w[hi_ * hd_ : (hi_ + 1) * hd_, :].add_(torch.tensor(scale_v, dtype=torch.float32, device=dev))

        # Bit-exactness assertion: L24 intermediate cache == full L15..L34 fp32 tail (both t=0 and t=1.0 on L24H7!)
        h_z24 = _collect_pool_from_layer(24)
        z24_diff = float((h_z24 - h0_all).abs().max().item())
        assert z24_diff < 1e-6, f"Zero control mismatch: {z24_diff}"
        z_stat = streamed_beta_and_kl_fp32(h0_all[:128], h_z24[:128], h_z24[:128], W_f32, sc_val, dev)
        assert abs(z_stat["kl_full"]) < 1e-12 and z_stat["logit_d2_norm"] < 1e-6, z_stat
        _set_head_f32(24, 7, PROBE_R * step0_dirs[(24, 7)]["v_nat"])
        h_p24_fast = _collect_pool_from_layer(24)
        h_p24_full = _collect_pool_from_layer(15)
        p24_diff = float((h_p24_fast - h_p24_full).abs().max().item())
        _set_head_f32(24, 7, None)
        assert p24_diff < 1e-6, f"L24H7 bit-exact check failed: {p24_diff}"
        del h_z24, h_p24_fast, h_p24_full
        print(f"  [FP32 BIT-EXACT CHECK] L24_vs_L15 t=0 max_diff={z24_diff} t=1.0 max_diff={p24_diff} ZERO_KL=0.0", flush=True)

        # Evaluate beta_h & q_probe for all 15 heads x 3 directions (90 fast fp32 tail replays)
        torch.cuda.reset_peak_memory_stats(dev)
        bend_scores: dict[tuple[int, int], dict[str, dict[str, float]]] = {lh: {} for lh in all_heads}
        b_cnt = 0
        for li in UNIQUE_LAYERS:
            for hi in heads_by_layer[li]:
                lh = (li, hi)
                for vkey in ("v_nat", "v_raw", "v_adam"):
                    tb1 = time.time()
                    b_cnt += 1
                    v_np = step0_dirs[lh][vkey]
                    _set_head_f32(li, hi, PROBE_R_HALF * v_np)
                    hh = _collect_pool_from_layer(li)
                    _set_head_f32(li, hi, PROBE_R * v_np)
                    hr = _collect_pool_from_layer(li)
                    _set_head_f32(li, hi, None)
                    st_b = streamed_beta_and_kl_fp32(h0_all, hh, hr, W_f32, sc_val, dev)
                    st_b["sec"] = round(time.time() - tb1, 2)
                    bend_scores[lh][vkey] = st_b
                    del hh, hr
                bn = bend_scores[lh]["v_nat"]
                br = bend_scores[lh]["v_raw"]
                ba = bend_scores[lh]["v_adam"]
                print(f"  [BEND {b_cnt:2d}/45] {hname(lh):5s} ({head_meta[lh]['arm']:15s}) | "
                      f"v_nat beta={bn['beta_h']:.5f} q={bn['q_probe']:.4f} kl1={bn['kl_full']:.2e} | "
                      f"v_raw beta={br['beta_h']:.5f} q={br['q_probe']:.4f} | "
                      f"v_adam beta={ba['beta_h']:.5f} q={ba['q_probe']:.4f}", flush=True)
        peak_fp32_vram_mb = round(torch.cuda.max_memory_allocated(dev) / (1024.0 * 1024.0), 2)
        part_b_sec = round(time.time() - t_b0, 2)
        print(f"[PART B DONE] 90 fp32 replays in {part_b_sec:.1f}s | peak VRAM={peak_fp32_vram_mb:.1f} MB", flush=True)

        del _collect_pool_from_layer, _set_head_f32, h0_parts, xs_c, gl, xc, pre_h, _phk, hk
        del layers_f32, norm_f32, W_f32, orig_q_f32, h0_all, inter_full, inter_xs, pool_c15
        del orig_snap, lm_head, _norm, layers, lm, model
        gc.collect(); torch.cuda.empty_cache(); torch.cuda.synchronize()
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev_matmul_tf32
        torch.backends.cudnn.allow_tf32 = prev_cudnn_tf32

    resid_mb = round(torch.cuda.memory_allocated() / (1024.0 * 1024.0), 2)
    assert resid_mb < 128.0, f"Residual VRAM {resid_mb} MB >= 128 MB"

    # 6. Compute R1, R2, R2*, R3 (vs 200-draw transverse null) on step-500 & step-100 snapshots
    print("[STATS] Computing R1, R2, R2*, R3 (200-draw null) & R4 (n=12 unique heads)...", flush=True)
    rng_null = np.random.default_rng(SEED_CURV_NULL)
    rng_boot = np.random.default_rng(SEED_CURV_BOOT)

    per_head_results: dict[str, Any] = {}
    top3_s500_for_score: dict[str, dict[str, Any]] = {}
    for sp in ARM_SPECS:
        for lh in sp["heads"]:
            hn = hname(lh)
            sd = step0_dirs[lh]
            krel = head_meta[lh]["kfac_rel"]
            ea, Qa = eigh_A[(krel, lh[0])]
            eg, Qg = eigh_G[lh]
            v_nat, v_raw, v_adam = sd["v_nat"], sd["v_raw"], sd["v_adam"]
            g0_norm, unat_norm = sd["g0_norm"], sd["unat_norm"]

            # Precompute exact step-0 turning vectors for tot and CE-only companions
            a_tot_raw = fd_probes[lh]["v_raw"]["a_tot"]
            a_ce_raw = fd_probes[lh]["v_raw"]["a_ce"]
            a_tot_nat = fd_probes[lh]["v_nat"]["a_tot"]
            a_ce_nat = fd_probes[lh]["v_nat"]["a_ce"]
            a_tot_adam = fd_probes[lh]["v_adam"]["a_tot"]
            a_ce_adam = fd_probes[lh]["v_adam"]["a_ce"]

            minv_atot_nat = apply_kfac_inv_eigh(a_tot_nat, eg, Qg, ea, Qa, B2IV_LAM, mode="b2iv_factored")
            minv_ace_nat = apply_kfac_inv_eigh(a_ce_nat, eg, Qg, ea, Qa, B2IV_LAM, mode="b2iv_factored")

            p_raw_tot = proj_perp(a_tot_raw, v_raw)
            p_raw_ce = proj_perp(a_ce_raw, v_raw)
            p_nat_tot = proj_perp(minv_atot_nat, v_nat)
            p_nat_ce = proj_perp(minv_ace_nat, v_nat)
            p_adam_tot = proj_perp(a_tot_adam, v_adam)
            p_adam_ce = proj_perp(a_ce_adam, v_adam)

            def _eval_snapshot_map(dmap: dict[int, np.ndarray]) -> dict[str, Any]:
                out_s: dict[str, Any] = {}
                for s in SEEDS_3:
                    d_act = dmap[s]
                    r_s = float(np.linalg.norm(d_act))
                    # Exact 20:56 PT arc-length second-order endpoints (conditional on actual distance r_s!)
                    c_raw_tot = -(r_s ** 2) / (2.0 * g0_norm)
                    e2_raw = r_s * v_raw + c_raw_tot * p_raw_tot
                    e2_raw_ce = r_s * v_raw + c_raw_tot * p_raw_ce

                    c_nat_tot = -(r_s ** 2) / (2.0 * unat_norm)
                    e2_nat = r_s * v_nat + c_nat_tot * p_nat_tot
                    e2_nat_ce = r_s * v_nat + c_nat_tot * p_nat_ce

                    r1_nat = mat_cos(d_act, v_nat)
                    r2_nat = mat_cos(d_act, e2_nat)
                    r2_nat_ce = mat_cos(d_act, e2_nat_ce)
                    r1_raw = mat_cos(d_act, v_raw)
                    r2_raw = mat_cos(d_act, e2_raw)
                    r2_raw_ce = mat_cos(d_act, e2_raw_ce)
                    r1_adam = mat_cos(d_act, v_adam)

                    dp_nat = proj_perp(d_act, v_nat)
                    dp_raw = proj_perp(d_act, v_raw)
                    dp_adam = proj_perp(d_act, v_adam)

                    out_s[f"s{s}"] = {
                        "actual_l2_r_s": round(r_s, 6),
                        "v_nat": {
                            "r1_cos": round(r1_nat, 6),
                            "r2_cos": round(r2_nat, 6),
                            "r2_minus_r1": round(r2_nat - r1_nat, 6),
                            "quad_over_lin_norm_ratio": round(float(abs(c_nat_tot) * np.linalg.norm(p_nat_tot) / max(r_s, 1e-30)), 6),
                            "r2_ce_only_companion": round(r2_nat_ce, 6),
                            "r2_ce_minus_r1": round(r2_nat_ce - r1_nat, 6),
                            "r2_star_diagnostic_only": oracle_alpha_r2_star(d_act, v_nat, -p_nat_tot),
                            "r3_null": transverse_null_percentile(dp_nat, -p_nat_tot, v_nat, rng_null, N_NULL_DIRS),
                            "r3_ce_only_cos": round(mat_cos(dp_nat, -p_nat_ce), 6),
                        },
                        "v_raw": {
                            "r1_cos": round(r1_raw, 6),
                            "r2_cos": round(r2_raw, 6),
                            "r2_minus_r1": round(r2_raw - r1_raw, 6),
                            "quad_over_lin_norm_ratio": round(float(abs(c_raw_tot) * np.linalg.norm(p_raw_tot) / max(r_s, 1e-30)), 6),
                            "r2_ce_only_companion": round(r2_raw_ce, 6),
                            "r2_ce_minus_r1": round(r2_raw_ce - r1_raw, 6),
                            "r2_star_diagnostic_only": oracle_alpha_r2_star(d_act, v_raw, -p_raw_tot),
                            "r3_null": transverse_null_percentile(dp_raw, -p_raw_tot, v_raw, rng_null, N_NULL_DIRS),
                            "r3_ce_only_cos": round(mat_cos(dp_raw, -p_raw_ce), 6),
                        },
                        "v_adam": {
                            "r1_cos": round(r1_adam, 6),
                            "r2_star_diagnostic_only": oracle_alpha_r2_star(d_act, v_adam, -p_adam_tot),
                            "r3_null": transverse_null_percentile(dp_adam, -p_adam_tot, v_adam, rng_null, N_NULL_DIRS),
                            "r3_ce_only_cos": round(mat_cos(dp_adam, -p_adam_ce), 6),
                        },
                        "r1_side_check_damping_variants": {
                            vk: round(mat_cos(d_act, vv), 6) for vk, vv in sd["side_v"].items()
                        },
                    }
                return out_s

            s500_eval = _eval_snapshot_map(deltas_500[lh])
            s100_eval = _eval_snapshot_map(deltas_100[lh]) if sp["has_step100"] else None
            if sp["arm"] == "S_HEAD_TOP3":
                top3_s500_for_score[hn] = s500_eval

            def _mean3(emap: dict[str, Any], vk: str, field: str) -> float:
                return round(float(np.mean([emap[f"s{s}"][vk][field] for s in SEEDS_3])), 6)

            per_head_results[hn] = {
                "arm": sp["arm"],
                "layer": lh[0],
                "head": lh[1],
                "d_params": sd["d_params"],
                "kfac_source": sp["kfac_rel"],
                "d0_r_curv_over_r_floor": d0_map.get(hn),
                "step0_norms_and_cosines": {
                    "g0_norm": round(g0_norm, 6),
                    "unat_norm": round(unat_norm, 6),
                    "g0_exact_zeros": sd["g0_exact_zeros"],
                    "cos_vnat_vraw": sd["cos_vnat_vraw"],
                    "cos_vnat_vadam": sd["cos_vnat_vadam"],
                    "cos_vraw_vadam": sd["cos_vraw_vadam"],
                    "cos_vnat_vs_damping_variants": {vk: round(mat_cos(v_nat, vv), 6) for vk, vv in sd["side_v"].items()},
                },
                "fd_probe_r1p0_summary": {
                    vk: {k: v for k, v in fd_probes[lh][vk].items() if not isinstance(v, np.ndarray)}
                    for vk in ("v_nat", "v_raw", "v_adam")
                },
                "perp_turn_norms": {
                    "p_nat_tot": round(float(np.linalg.norm(p_nat_tot)), 6),
                    "p_nat_ce": round(float(np.linalg.norm(p_nat_ce)), 6),
                    "p_raw_tot": round(float(np.linalg.norm(p_raw_tot)), 6),
                    "p_raw_ce": round(float(np.linalg.norm(p_raw_ce)), 6),
                    "p_adam_tot": round(float(np.linalg.norm(p_adam_tot)), 6),
                },
                "output_bend_fp32_pool3168": bend_scores[lh],
                "step500_3seed_mean_summary": {
                    "actual_l2_mean": round(float(np.mean([s500_eval[f"s{s}"]["actual_l2_r_s"] for s in SEEDS_3])), 6),
                    "r1_vnat": _mean3(s500_eval, "v_nat", "r1_cos"),
                    "r2_vnat": _mean3(s500_eval, "v_nat", "r2_cos"),
                    "r2m1_vnat": _mean3(s500_eval, "v_nat", "r2_minus_r1"),
                    "r3_vnat": round(float(np.mean([s500_eval[f"s{s}"]["v_nat"]["r3_null"]["r3_cos"] for s in SEEDS_3])), 6),
                    "r1_vraw": _mean3(s500_eval, "v_raw", "r1_cos"),
                    "r2_vraw": _mean3(s500_eval, "v_raw", "r2_cos"),
                    "r2m1_vraw": _mean3(s500_eval, "v_raw", "r2_minus_r1"),
                    "r3_vraw": round(float(np.mean([s500_eval[f"s{s}"]["v_raw"]["r3_null"]["r3_cos"] for s in SEEDS_3])), 6),
                    "r1_vadam": _mean3(s500_eval, "v_adam", "r1_cos"),
                    "r3_vadam": round(float(np.mean([s500_eval[f"s{s}"]["v_adam"]["r3_null"]["r3_cos"] for s in SEEDS_3])), 6),
                },
                "step500_per_seed": s500_eval,
                "step100_3seed_mean_summary": (
                    {
                        "actual_l2_mean": round(float(np.mean([s100_eval[f"s{s}"]["actual_l2_r_s"] for s in SEEDS_3])), 6),
                        "r1_vnat": _mean3(s100_eval, "v_nat", "r1_cos"),
                        "r2_vnat": _mean3(s100_eval, "v_nat", "r2_cos"),
                        "r2m1_vnat": _mean3(s100_eval, "v_nat", "r2_minus_r1"),
                        "r3_vnat": round(float(np.mean([s100_eval[f"s{s}"]["v_nat"]["r3_null"]["r3_cos"] for s in SEEDS_3])), 6),
                        "r1_vraw": _mean3(s100_eval, "v_raw", "r1_cos"),
                        "r2_vraw": _mean3(s100_eval, "v_raw", "r2_cos"),
                        "r2m1_vraw": _mean3(s100_eval, "v_raw", "r2_minus_r1"),
                        "r3_vraw": round(float(np.mean([s100_eval[f"s{s}"]["v_raw"]["r3_null"]["r3_cos"] for s in SEEDS_3])), 6),
                        "r1_vadam": _mean3(s100_eval, "v_adam", "r1_cos"),
                        "r3_vadam": round(float(np.mean([s100_eval[f"s{s}"]["v_adam"]["r3_null"]["r3_cos"] for s in SEEDS_3])), 6),
                    }
                    if s100_eval is not None else None
                ),
                "step100_per_seed": s100_eval,
            }

    # R4 over ALL 12 UNIQUE audited heads (no repeated seeds!)
    audited_heads = sorted(d0_map.keys())
    y_d0 = [float(d0_map[hn]["mean_3seed"]) for hn in audited_heads]
    r4_all: dict[str, Any] = {}
    for vk in ("v_nat", "v_raw", "v_adam"):
        for mk in ("beta_h", "q_probe", "beta_h_logp", "beta_h_prob", "kl_full"):
            xs = [float(per_head_results[hn]["output_bend_fp32_pool3168"][vk][mk]) for hn in audited_heads]
            r4_all[f"{vk}__{mk}"] = compute_spearman_with_boot(xs, y_d0, audited_heads, rng_boot)
    # Companion: separate 6ed6f02 (n=6) & 56c95da (n=6) and layer-depth correlation
    for src_tag in ("6ed6f02", "56c95da"):
        sub_h = [hn for hn in audited_heads if d0_map[hn]["source"] == src_tag]
        r4_all[f"subset_{src_tag}_v_nat__beta_h"] = compute_spearman_with_boot(
            [float(per_head_results[hn]["output_bend_fp32_pool3168"]["v_nat"]["beta_h"]) for hn in sub_h],
            [float(d0_map[hn]["mean_3seed"]) for hn in sub_h],
            sub_h, rng_boot,
        )
    r4_all["companion_layer_depth_vs_d0"] = compute_spearman_with_boot(
        [float(per_head_results[hn]["layer"]) for hn in audited_heads], y_d0, audited_heads, rng_boot
    )
    r4_all["companion_actual_l2_s500_vs_d0"] = compute_spearman_with_boot(
        [float(per_head_results[hn]["step500_3seed_mean_summary"]["actual_l2_mean"]) for hn in audited_heads], y_d0, audited_heads, rng_boot
    )
    r4_all["companion_g0_norm_vs_d0"] = compute_spearman_with_boot(
        [float(per_head_results[hn]["step0_norms_and_cosines"]["g0_norm"]) for hn in audited_heads], y_d0, audited_heads, rng_boot
    )

    beta_vnat_map = {hn: float(per_head_results[hn]["output_bend_fp32_pool3168"]["v_nat"]["beta_h"]) for hn in per_head_results}
    verdict = score_labels_and_referee_c1_c3(r4_all["v_nat__beta_h"], top3_s500_for_score, beta_vnat_map)

    r4_table = [
        {
            "head": hn,
            "arm": d0_map[hn]["arm"],
            "d0_source": d0_map[hn]["source"],
            "d0_r_curv_over_r_floor_3seed_mean": d0_map[hn]["mean_3seed"],
            "v_nat_beta_h": per_head_results[hn]["output_bend_fp32_pool3168"]["v_nat"]["beta_h"],
            "v_nat_q_probe": per_head_results[hn]["output_bend_fp32_pool3168"]["v_nat"]["q_probe"],
            "v_nat_beta_logp": per_head_results[hn]["output_bend_fp32_pool3168"]["v_nat"]["beta_h_logp"],
            "v_raw_beta_h": per_head_results[hn]["output_bend_fp32_pool3168"]["v_raw"]["beta_h"],
            "v_adam_beta_h": per_head_results[hn]["output_bend_fp32_pool3168"]["v_adam"]["beta_h"],
            "actual_l2_s500_mean": per_head_results[hn]["step500_3seed_mean_summary"]["actual_l2_mean"],
        }
        for hn in sorted(audited_heads, key=lambda h: -d0_map[h]["mean_3seed"])
    ]

    report = {
        "status": "OK",
        "experiment": "step0_curvature_forecast",
        "authority_ref": "AUTHOR'S NOTE 2026-12-07 20:56 PT (retrospective step-0 curvature forecast, no training)",
        "model_chat": f"google/gemma-4-E2B-it@{REV_E2B_IT}",
        "open_book_disclaimer": "Exploratory retrospective curvature/direction audit on saved deltas only (0 training steps, 0 held-out items read, 0 paper/ diffs).",
        "zero_text_stored": True,
        "heldout_items_read": 0,
        "training_steps_run": 0,
        "method_caveats": {
            "e2_conditional_on_r_s": "e2_raw and e2_nat use each seed's actual step-500 (or step-100) L2 norm r_s, so R2 tests direction conditional on the true distance travelled. The step-0 probe radius r = 1.0 uses NO post-training information.",
            "r2_star_diagnostic_only": "R2* fits oracle alpha to the actual outcome delta; it is purely diagnostic and never counts toward any label.",
            "r4_unique_heads_no_repeat_seeds": "R4 correlates deterministic step-0 beta_h against each unique head's 3-seed mean D0 R_curv/R_floor across n = 12 unique heads (seeds are NEVER repeated as separate observations).",
            "exact_formulas": {
                "M_h_primary": "B2(iv) factored K-FAC: (G_h + lam I) @ X @ (A_l + lam I), lam = 0.01, using each arm's exact saved training (A_all, G_all).",
                "u_nat": "-M_h^{-1}(g0), v_nat = u_nat / ||u_nat||_F",
                "v_raw": "-g0 / ||g0||_F",
                "v_adam": "-sign(g0) / ||sign(g0)||_F (= -sign(g0)/sqrt(d) when 0 exact zeros)",
                "a_ce": "(g_ce(theta_0 + r * v) - g0) / r, r = 1.0, full 8,000-item c67f00ed CE mean gradient",
                "a_tot": "a_ce + mu * (G_h @ v @ A_l), mu = 2000.0 (exact gradient of mu * 0.5 * Tr(dW^T G dW A))",
                "e2_raw": "r_s * v_raw - (r_s^2 / (2 * ||g0||_F)) * P_perp_{v_raw}(a_tot(v_raw))",
                "e2_nat": "r_s * v_nat - (r_s^2 / (2 * ||u_nat||_F)) * P_perp_{v_nat}(M_h^{-1}(a_tot(v_nat)))",
                "beta_h_primary": "||f(r) - 2 f(r/2) + f(0)||_F / ||f(r) - f(0)||_F on softcapped fp32 logits over 3,168 pool pos (L15 common fp32 tail, allow_tf32=False)",
                "q_probe": "KL(p_0 || p_r) / (4 * KL(p_0 || p_{r/2})) over same 3,168 pool pos",
            },
        },
        "config": {
            "probe_r": PROBE_R,
            "probe_r_half": PROBE_R_HALF,
            "mu": FROZEN_MU,
            "b2iv_lam": B2IV_LAM,
            "n_null_dirs": N_NULL_DIRS,
            "seed_null": SEED_CURV_NULL,
            "seed_boot": SEED_CURV_BOOT,
            "c67f00ed_n": 8000,
            "c67f00ed_sha256": c67f_sha,
            "c67f00ed_mean_ce_theta0": round(ce0_mean, 6),
            "pool_n_pos": {"wt2_fisher": 1024, "chat_fisher": 1024, "x_struct": 1120, "total": 3168},
            "fp32_common_start_layer": BASE_START_LAYER,
            "fp32_allow_tf32": False,
            "vocab_stream_chunk": VOCAB_CHUNK,
            "vram_fp32_tail_base_mb": vram_fp32_mb,
            "vram_fp32_tail_peak_mb": peak_fp32_vram_mb,
        },
        "upstream_hashes": {
            **d0_shas,
            "kfac_shead_all": EXPECTED_KFAC_SH_ALL_SHA,
            "kfac_shead_ext": EXPECTED_KFAC_SH_EXT_SHA,
            "kfac_testb_bundle": EXPECTED_KFAC_TESTB_SHA,
            "kfac_ctrl_all": EXPECTED_KFAC_CTRL_SHA,
            "wt2_fisher": EXPECTED_WT2_FISH_SHA,
            "chat_fisher_prompts": EXPECTED_CHAT_FISH_SHA,
            "xstruct_full": EXPECTED_XSTRUCT_FULL_SHA,
            "deltas": delta_shas,
        },
        "parity_audits": {
            "stored_tr0_all15": stored_tr0_parity,
            "g0_sq_vs_e22679d": shuf_parity,
            "finite_perturb_grad_full_lm_vs_replay_r1p0": grad_replay_parity,
            "fp32_L24_inter_vs_L15_full_t0_max_abs_diff": z24_diff,
            "fp32_L24H7_inter_vs_L15_full_t1p0_max_abs_diff": p24_diff,
        },
        "verdict": verdict,
        "r4_primary_and_companions": r4_all,
        "r4_audited_12heads_table": r4_table,
        "per_head_results": per_head_results,
        "timing_sec": {"part_a_fd_probes": part_a_sec, "part_b_fp32_bend": part_b_sec, "total": round(time.time() - t_start, 2)},
        "post_unload_vram_mb": resid_mb,
        "script_sha256": old_s2.sha256_file(Path(__file__)),
    }
    old_s2.atomic_write_json(rep_path, report)
    rep_sha = old_s2.sha256_file(rep_path)
    lb = verdict["labels"]
    rs = verdict["referee_scorecard_2056pt"]
    print(
        f"\n[DONE CURVATURE_FORECAST] {rep_path.name} ({rep_path.stat().st_size} B, SHA={rep_sha}) "
        f"in {report['timing_sec']['total']:.1f}s | "
        f"BEND={lb['BEND_FORECAST_LABEL']} (rho={r4_all['v_nat__beta_h']['spearman_rho']:.4f}, p={r4_all['v_nat__beta_h']['spearman_p_two_sided']:.4f}) | "
        f"DIR={lb['DIRECTION_FORECAST_LABEL']} | ref2056={rs['n_matched']}/3 | post_vram={resid_mb} MB",
        flush=True,
    )


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="20:56 PT retrospective step-0 curvature & direction forecast (no training).")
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
