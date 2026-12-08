#!/usr/bin/env python3
"""AUTHOR'S NOTE 2026-12-08 07:05 PT: Item J — Log-Det Shield Audit (Diagnostic Only, 0 Training).

Audits how each X_struct cell, family, and NOOV's 10 cells contribute to the log-determinant of
the K-FAC protection factor and measures pairwise family subspace overlap in A and G spaces.

Strict protocol invariants (0 paper/ diffs, zero raw text stored, 0 training steps):
  - NEVER computes Fisher on alias_chain, func_arg_binding, or any held-out item (asserted!).
  - Asserts saved UNION6_BROAD (b458bca) deltas are Q-row-only (3,932,160 = 2560 x 1536, zero o_proj).
  - Step 0 (CPU): inspects shead_kfac_ext_L15_18_20_21_24_27_29.pt (93e324f1) for per-cell (A_c, G_c).
    If absent, runs a 0-training-step forward-only GPU pass collecting per-cell (A_c, G_c) for all
    14 X_struct cells (80 items each = 1,120 total) + fluency (2,048 tokens) on the 6 UNION6 heads
    using the exact existing K-FAC M=2 MC protocol (full 1,120 cached once & sliced per cell for
    exact bf16 padding parity).
  - Weightings for kept set (all14 \\ S):
      (i)  PRIMARY, fixed weights: each kept cell keeps 1/14 weight (F_kept <= F_all, d_logdet >= 0).
      (ii) COMPANION, as trained: kept cells re-weighted by 14/(14-|S|) in BOTH A and G (signed).
  - Pools:
      * xstruct_only      (PRIMARY):   X_struct factor alone.
      * mixed_flu_xstruct (COMPANION): (1120/3168) X_struct + (2048/3168) fluency.
  - logdet in fp64 from symmetric eigenvalues (eG, eA >= 0):
      * factored_b2iv   (PRIMARY):   sum_ij log((eG_i + 0.01) * (eA_j + 0.01))
      * unfactored_kron (COMPANION): sum_ij log(eG_i * eA_j + 1e-4)
    d_logdet(S) = logdet(F_all) - logdet(F_{all\\S}), per head & summed for CHAT_OWN (PRIMARY)
    and UNION6 (COMPANION).
  - Sets: 14 single cells; 6 families by prefix (prose_ledger 2, python_assign 2, scope_V1 2,
    compute_inc 4, var_shadowing 2, pronoun_reference 2); NOOV's 10.
  - Size-matched nulls (NEVER compare raw d_logdet across set sizes!):
      * |S|=2: all C(14,2) = 91 subsets (exact census).
      * |S|=4: 50 distinct random subsets (SEED_J_NULL = 20262751).
      * |S|=10: 50 distinct random subsets (SEED_J_NULL = 20262751).
  - Pairwise family overlap (15 pairs; family factor = sum of its cells), separately in A space
    (mean over L27, L29 for CHAT_OWN; also per-layer & UNION6 4-layer mean) and G space (mean over
    heads): overlap(f, g) = ||U_f^T U_g||_F^2 / min(k_f, k_g), U = top-k at 90% energy (cap k<=64).
      (a) raw
      (b) after projecting out pooled all-14 top-r eigenvectors reaching 50% energy (cap r<=8).
  - Retrospective check (no label): compute_inc percentile vs python_assign percentile.
  - Blind 07:05 PT referee prediction (CHAT_OWN, xstruct_only, fixed, factored_b2iv, overlap (b) A):
      * python_assign x compute_inc has highest overlap of the 15 family pairs;
      * neither python_assign's nor compute_inc's d_logdet exceeds the 90th pct of its size-matched null.
  - Disjoint seeds (>= 20262750): SEED_J_MC = 20262750, SEED_J_NULL = 20262751.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import itertools
import json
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
import run_exploratory_gemma4_e2b_it_g1_find_cuda as g1_mod  # noqa: E402
import run_exploratory_gemma4_e2b_it_g2_step0_loop_cuda as s0_mod  # noqa: E402
import run_exploratory_gemma4_e2b_it_g2_step1_stack_cuda as g2s1_mod  # noqa: E402
import run_exploratory_gemma4_e2b_it_g2_step2_train_cuda as old_s2  # noqa: E402
import run_exploratory_gemma4_e2b_it_g2_step2_v0935_cuda as v0935  # noqa: E402
import run_exploratory_gemma4_e2b_it_pool_renorm_s101_cuda as pr_mod  # noqa: E402
import run_exploratory_gemma4_e2b_it_protected_broad_cuda as pb_mod  # noqa: E402
import run_exploratory_gemma4_e2b_it_shead_arm_cuda as sha_mod  # noqa: E402
import run_exploratory_gemma4_e2b_it_testb_replay_fisher_cuda as tb_mod  # noqa: E402
import run_exploratory_gemma4_e2b_repair_pilot_cuda as gp_mod  # noqa: E402

REV_E2B_IT = g1_mod.REV_E2B_IT
START_LAYER = 15
TARGET_LAYERS: tuple[int, ...] = (15, 24, 27, 29)
CHAT_OWN_LAYERS: tuple[int, ...] = (27, 29)
CHAT_OWN_HEADS: tuple[tuple[int, int], ...] = ((29, 1), (27, 7), (29, 5))
TOP3_HEADS: tuple[tuple[int, int], ...] = ((24, 7), (24, 3), (15, 1))
UNION6_HEADS: tuple[tuple[int, int], ...] = TOP3_HEADS + CHAT_OWN_HEADS
HEAD_DIMS: dict[tuple[int, int], int] = {
    (15, 1): 256, (24, 3): 512, (24, 7): 512,
    (27, 7): 256, (29, 1): 512, (29, 5): 512,
}
D_MODEL = 1536
EXPECTED_UNION6_PARAMS = 3932160  # (256+512+512+256+512+512) * 1536 = 2560 * 1536

# Exact K-FAC constants
MC_SAMPLES = 2
N_FLU_REF = 2048
N_XS_REF = 1120
N_CELLS = 14
N_PER_CELL = 80
N_TOT_REF = N_FLU_REF + N_XS_REF  # 3168
W_FLU = float(N_FLU_REF) / float(N_TOT_REF)  # 0.6464646464646465
W_XS = float(N_XS_REF) / float(N_TOT_REF)    # 0.35353535353535354
LAM_B2IV = 0.01
LAM_KRON = 1e-4

# Disjoint seeds (>= 20262750, locked for Item J)
SEED_J_MC = 20262750
SEED_J_NULL = 20262751
N_NULL_4 = 50
N_NULL_10 = 50

# Overlap parameters (07:05 PT)
OV_ENERGY = 0.90
OV_K_CAP = 64
POOL_PROJ_ENERGY = 0.50
POOL_PROJ_R_CAP = 8

ALL_14_CELLS: tuple[str, ...] = tuple(pb_mod.ALL_14_TESTC_XSTRUCT)
NOOV_10_CELLS: tuple[str, ...] = tuple(c for c, _, _ in pb_mod.TESTC_XSTRUCT_C67F_OVERLAP_10)

FAMILIES: dict[str, tuple[str, ...]] = {
    "prose_ledger": ("s3a:prose_ledger_not_recent", "s3a:prose_ledger_recent"),
    "python_assign": ("s3a:python_assign_not_recent", "s3a:python_assign_recent"),
    "scope_V1": ("scope_V1:prose", "scope_V1:py_cmt"),
    "compute_inc": ("c2:compute_inc:A", "c2:compute_inc:A2", "c2:compute_inc:A3", "c2:compute_inc:B"),
    "var_shadowing": ("c2:var_shadowing:A", "c2:var_shadowing:B"),
    "pronoun_reference": ("c2:pronoun_reference:A", "c2:pronoun_reference:B"),
}
FAMILY_ORDER: tuple[str, ...] = (
    "prose_ledger", "python_assign", "scope_V1", "compute_inc", "var_shadowing", "pronoun_reference"
)
FORBIDDEN_HELDOUT_SUBSTRS: tuple[str, ...] = ("alias_chain", "func_arg_binding")

EXPECTED_KFAC_EXT_SHA = "93e324f126fcb9cb4b2b5a56b63c81f55176dd09aca75e54422af774d3910fab"
EXPECTED_UNION6_DELTA_SHAS = {
    101: "ed64a240656e27cb",
    102: "5f18ca2da55b6325",
    103: "9ff79b161f6ac432",
}


def default_v4_dir() -> Path:
    return SCRIPT_DIR.parent / "v4_reasoning_unlock"


def default_report_path() -> Path:
    return default_v4_dir() / "exploratory_gemma4_e2b_it_item_j_logdet_audit_report.json"


def default_out_dir() -> Path:
    return Path.home() / "systemone/saved_livesync_ckpts/gemma4_e2b_it_item_j_logdet"


def default_kfac_ext_path() -> Path:
    return Path.home() / "systemone/saved_livesync_ckpts/gemma4_e2b_it_shead_arm/shead_kfac_ext_L15_18_20_21_24_27_29.pt"


def check_step0_kfac_ext_cpu() -> dict[str, Any]:
    """Step 0 (CPU): verify shead_kfac_ext (93e324f1) and check whether per-cell (A_c, G_c) exist."""
    import torch

    kp = default_kfac_ext_path()
    assert kp.is_file(), f"Missing {kp}"
    sha = old_s2.sha256_file(kp)
    assert sha == EXPECTED_KFAC_EXT_SHA, f"kfac_ext SHA mismatch: {sha}"
    d = torch.load(kp, map_location="cpu", weights_only=False)
    keys = sorted(str(k) for k in d.keys())
    has_per_cell = any("cell" in k.lower() or "a_c" in k.lower() or "per_cell" in k.lower() for k in keys)
    a_keys = sorted(str(k) for k in d["A_all"].keys()) if "A_all" in d else []
    g_keys_n = len(d["G_all"]) if "G_all" in d else 0
    del d
    return {
        "file": kp.name,
        "sha256": sha,
        "top_keys": keys,
        "A_all_keys": a_keys,
        "n_G_all_keys": g_keys_n,
        "stores_per_cell_xstruct": bool(has_per_cell),
        "action": "load_per_cell_from_file" if has_per_cell else "run_0step_forward_only_gpu_kfac_collection",
    }


def check_saved_deltas_q_row_only() -> dict[str, Any]:
    """07:05 PT Fact Check: assert saved UNION6_BROAD deltas hold Q-row deltas ONLY (zero o_proj)."""
    import torch

    ck_dir = Path.home() / "systemone/saved_livesync_ckpts/gemma4_e2b_it_union6_broad"
    res: dict[str, Any] = {"all_q_row_only": True, "any_o_proj_part": False, "seeds": {}}
    for s in (101, 102, 103):
        p = ck_dir / f"delta_UNION6_BROAD_s{s}.pt"
        assert p.is_file(), f"Missing {p}"
        sha = old_s2.sha256_file(p)
        assert sha.startswith(EXPECTED_UNION6_DELTA_SHAS[s]), f"s{s} sha mismatch: {sha}"
        ck = torch.load(p, map_location="cpu", weights_only=True)
        top_k = sorted(str(k) for k in ck.keys())
        o_keys = [k for k in top_k if "o_proj" in k.lower() or k.lower() in ("do", "delta_o", "o")]
        assert not o_keys, f"Unexpected o_proj key(s) {o_keys} in {p.name}"
        dq = ck["dq"]
        assert set(dq.keys()) == {f"{l}:{h}" for l, h in UNION6_HEADS}
        shapes = {k: list(dq[k].shape) for k in sorted(dq.keys())}
        tot = sum(int(dq[k].numel()) for k in dq)
        assert tot == EXPECTED_UNION6_PARAMS, f"Expected {EXPECTED_UNION6_PARAMS}, got {tot}"
        for l, h in UNION6_HEADS:
            assert tuple(dq[f"{l}:{h}"].shape) == (HEAD_DIMS[(l, h)], D_MODEL)
        res["seeds"][f"s{s}"] = {"sha256": sha, "top_keys": top_k, "total_params": tot, "dq_shapes": shapes, "o_part_found": False}
    return res


def assert_families_partition_14() -> None:
    assert len(ALL_14_CELLS) == N_CELLS and len(set(ALL_14_CELLS)) == N_CELLS
    seen: list[str] = []
    for fn in FAMILY_ORDER:
        seen.extend(FAMILIES[fn])
    assert len(seen) == N_CELLS and set(seen) == set(ALL_14_CELLS)
    assert set(NOOV_10_CELLS).issubset(set(ALL_14_CELLS)) and len(NOOV_10_CELLS) == 10
    for c in ALL_14_CELLS:
        cl = c.lower()
        for bad in FORBIDDEN_HELDOUT_SUBSTRS:
            assert bad not in cl, f"Forbidden held-out cell in X_struct: {c}"


def logdet_factored_b2iv_from_eigs(eG: np.ndarray, eA: np.ndarray, lam: float = LAM_B2IV) -> float:
    """fp64 sum_ij log((eG_i + lam) * (eA_j + lam)) = dA * sum log(eG + lam) + dG * sum log(eA + lam)."""
    dG = int(eG.size)
    dA = int(eA.size)
    return float(dA * np.log(eG + lam).sum(dtype=np.float64) + dG * np.log(eA + lam).sum(dtype=np.float64))


def logdet_unfactored_kron_from_eigs(eG: np.ndarray, eA: np.ndarray, lam2: float = LAM_KRON) -> float:
    """fp64 sum_ij log(eG_i * eA_j + lam2)."""
    return float(np.log(np.outer(eG, eA) + lam2).sum(dtype=np.float64))


def sample_null_subsets(seed: int) -> dict[int, list[tuple[int, ...]]]:
    """Exact census of all 91 size-2 subsets + 50 random size-4 and 50 random size-10 subsets."""
    rng = np.random.default_rng(seed)
    c2 = list(itertools.combinations(range(N_CELLS), 2))
    assert len(c2) == 91
    c4_all = list(itertools.combinations(range(N_CELLS), 4))
    assert len(c4_all) == 1001
    i4 = rng.choice(len(c4_all), size=N_NULL_4, replace=False)
    c4 = [c4_all[int(k)] for k in sorted(i4.tolist())]
    c10_all = list(itertools.combinations(range(N_CELLS), 10))
    assert len(c10_all) == 1001
    i10 = rng.choice(len(c10_all), size=N_NULL_10, replace=False)
    c10 = [c10_all[int(k)] for k in sorted(i10.tolist())]
    return {2: c2, 4: c4, 10: c10}


def percentile_in_null(val: float, null_vals: list[float] | np.ndarray) -> dict[str, Any]:
    arr = np.asarray(null_vals, dtype=np.float64)
    n = int(arr.size)
    n_lt = int((arr < val - 1e-12).sum())
    n_eq = int((np.abs(arr - val) <= 1e-12).sum())
    n_gt = int((arr > val + 1e-12).sum())
    p90 = float(np.percentile(arr, 90.0))
    p50 = float(np.percentile(arr, 50.0))
    return {
        "n_null": n,
        "rank_1_is_largest": n_gt + 1,
        "n_gt": n_gt,
        "n_eq": n_eq,
        "n_lt": n_lt,
        "pct_lt": round(100.0 * n_lt / float(n), 3),
        "pct_mid": round(100.0 * (n_lt + 0.5 * n_eq) / float(n), 3),
        "pct_le": round(100.0 * (n_lt + n_eq) / float(n), 3),
        "null_min": round(float(arr.min()), 6),
        "null_median": round(p50, 6),
        "null_mean": round(float(arr.mean()), 6),
        "null_p90": round(p90, 6),
        "null_max": round(float(arr.max()), 6),
        "exceeds_null_p90_linear": bool(val > p90 + 1e-12),
        "exceeds_pct90_mid": bool((100.0 * (n_lt + 0.5 * n_eq) / float(n)) > 90.0 + 1e-9),
    }


def top_k_eigvecs_energy(M: np.ndarray, energy: float = OV_ENERGY, k_cap: int = OV_K_CAP) -> tuple[np.ndarray, int, float, float]:
    """Extract top-k unit eigenvectors of symmetric PSD fp64 matrix M reaching >= energy, capped at k_cap."""
    Ms = 0.5 * (M + M.T)
    vals, vecs = np.linalg.eigh(Ms)
    vals = vals[::-1]
    vecs = vecs[:, ::-1]
    min_raw = float(vals[-1])
    vals_pos = np.maximum(vals, 0.0)
    tot = float(vals_pos.sum())
    assert tot > 0.0, "Zero-energy PSD matrix"
    cum = np.cumsum(vals_pos) / tot
    k_need = int(np.searchsorted(cum, energy - 1e-15, side="left")) + 1
    n_pos = int((vals_pos > 1e-14 * float(vals_pos[0])).sum())
    k = max(1, min(k_need, k_cap, n_pos))
    cov = float(cum[k - 1])
    return vecs[:, :k].copy(), k, cov, min_raw


def compute_pooled_proj_basis(M_pool: np.ndarray, energy: float = POOL_PROJ_ENERGY, r_cap: int = POOL_PROJ_R_CAP) -> tuple[np.ndarray, int, float]:
    Vr, r, cov, _ = top_k_eigvecs_energy(M_pool, energy=energy, k_cap=r_cap)
    return Vr, r, cov


def project_out_basis(M: np.ndarray, Vr: np.ndarray) -> np.ndarray:
    Mp = M - Vr @ (Vr.T @ M)
    Mp = Mp - (Mp @ Vr) @ Vr.T
    Mp = 0.5 * (Mp + Mp.T)
    leak = float(np.max(np.abs(Vr.T @ Mp)))
    nrm = float(np.linalg.norm(M, ord="fro"))
    assert leak <= 1e-8 * max(1.0, nrm), f"Projection leakage {leak:.3e} vs norm {nrm:.3e}"
    return Mp


def subspace_overlap(Uf: np.ndarray, Ug: np.ndarray) -> float:
    kf, kg = int(Uf.shape[1]), int(Ug.shape[1])
    C = Uf.T @ Ug
    ov = float(np.sum(C * C, dtype=np.float64) / float(min(kf, kg)))
    assert -1e-10 <= ov <= 1.0 + 1e-10, f"Overlap out of bounds: {ov}"
    return min(1.0, max(0.0, ov))


def compute_family_overlaps_for_matrix_dict(
    cell_mats: dict[str, dict[str, np.ndarray]],
    key_list: list[str],
) -> dict[str, Any]:
    """Compute 15 pairwise family overlaps (a) raw and (b) pooled-top-r projected, per key and mean."""
    pairs = list(itertools.combinations(FAMILY_ORDER, 2))
    assert len(pairs) == 15
    raw_per_key: dict[str, dict[str, float]] = {}
    proj_per_key: dict[str, dict[str, float]] = {}
    meta_per_key: dict[str, Any] = {}

    for key in key_list:
        fam_m = {fn: sum(cell_mats[c][key] for c in FAMILIES[fn]) for fn in FAMILY_ORDER}
        pool_m = sum(cell_mats[c][key] for c in ALL_14_CELLS)
        Vr, r, r_cov = compute_pooled_proj_basis(pool_m, energy=POOL_PROJ_ENERGY, r_cap=POOL_PROJ_R_CAP)

        U_raw: dict[str, np.ndarray] = {}
        U_proj: dict[str, np.ndarray] = {}
        k_raw_meta: dict[str, Any] = {}
        k_proj_meta: dict[str, Any] = {}
        for fn in FAMILY_ORDER:
            Ur, kr, cr, _ = top_k_eigvecs_energy(fam_m[fn], energy=OV_ENERGY, k_cap=OV_K_CAP)
            U_raw[fn] = Ur
            k_raw_meta[fn] = {"k": kr, "energy_covered": round(cr, 5)}
            Fp = project_out_basis(fam_m[fn], Vr)
            Up, kp, cp, _ = top_k_eigvecs_energy(Fp, energy=OV_ENERGY, k_cap=OV_K_CAP)
            U_proj[fn] = Up
            k_proj_meta[fn] = {"k": kp, "energy_covered": round(cp, 5)}

        raw_d: dict[str, float] = {}
        proj_d: dict[str, float] = {}
        for f, g in pairs:
            pk = f"{f}__x__{g}"
            raw_d[pk] = round(subspace_overlap(U_raw[f], U_raw[g]), 6)
            proj_d[pk] = round(subspace_overlap(U_proj[f], U_proj[g]), 6)
        raw_per_key[key] = raw_d
        proj_per_key[key] = proj_d
        meta_per_key[key] = {
            "pooled_proj_r": r,
            "pooled_proj_energy_covered": round(r_cov, 5),
            "k_raw": k_raw_meta,
            "k_proj": k_proj_meta,
        }

    def _agg(pk_map: dict[str, dict[str, float]], subset_keys: list[str]) -> dict[str, Any]:
        means = {f"{f}__x__{g}": float(np.mean([pk_map[k][f"{f}__x__{g}"] for k in subset_keys])) for f, g in pairs}
        ranked = sorted(means.items(), key=lambda kv: (-kv[1], kv[0]))
        return {
            "keys_averaged": list(subset_keys),
            "mean_overlaps_ranked": [{"rank": i + 1, "pair": pk, "overlap": round(v, 6)} for i, (pk, v) in enumerate(ranked)],
            "mean_overlaps": {pk: round(v, 6) for pk, v in ranked},
            "top_pair": ranked[0][0],
            "top_overlap": round(ranked[0][1], 6),
        }

    return {
        "raw_per_key": raw_per_key,
        "proj_per_key": proj_per_key,
        "meta_per_key": meta_per_key,
        "agg_fn_all": {
            "raw": _agg(raw_per_key, key_list),
            "proj": _agg(proj_per_key, key_list),
        },
        "_agg": _agg,
    }


def score_referee_0705pt_item_j(
    ov_b_A_chat_own_ranked: list[dict[str, Any]],
    py_assign_null_info: dict[str, Any],
    compute_inc_null_info: dict[str, Any],
) -> dict[str, Any]:
    """Exact blind 07:05 PT referee prediction for Item J."""
    target_pair = "python_assign__x__compute_inc"
    top_pair = ov_b_A_chat_own_ranked[0]["pair"]
    top_val = ov_b_A_chat_own_ranked[0]["overlap"]
    t_row = next(r for r in ov_b_A_chat_own_ranked if r["pair"] == target_pair)
    c1_highest_ov = bool(top_pair == target_pair and sum(1 for r in ov_b_A_chat_own_ranked if abs(r["overlap"] - top_val) <= 1e-12) == 1)
    c2_py_le_p90 = not bool(py_assign_null_info["exceeds_null_p90_linear"])
    c3_ci_le_p90 = not bool(compute_inc_null_info["exceeds_null_p90_linear"])
    c_neither = bool(c2_py_le_p90 and c3_ci_le_p90)
    return {
        "status": "BLIND_BEFORE_PREREG_AND_RUN",
        "authority": "AUTHOR'S NOTE 2026-12-08 07:05 PT Item J (replaces 06:55 & 07:00 drafts)",
        "scored_spec": "CHAT_OWN (L29H1, L27H7, L29H5), X_struct-only, fixed 1/14 weights, factored B2(iv); overlap (b) projected in A space (mean L27, L29)",
        "n_matched_of_2_clauses": int(c1_highest_ov) + int(c_neither),
        "n_total_clauses": 2,
        "n_matched_of_3_subchecks": int(c1_highest_ov) + int(c2_py_le_p90) + int(c3_ci_le_p90),
        "n_total_subchecks": 3,
        "overall_match": bool(c1_highest_ov and c_neither),
        "checks": {
            "python_assign_x_compute_inc_highest_overlap_A_proj": {
                "match": c1_highest_ov,
                "observed_rank": t_row["rank"],
                "observed_overlap": t_row["overlap"],
                "top_pair": top_pair,
                "top_overlap": top_val,
            },
            "python_assign_d_logdet_le_p90_size2_null": {
                "match": c2_py_le_p90,
                "rank_of_91": py_assign_null_info["rank_1_is_largest"],
                "pct_mid": py_assign_null_info["pct_mid"],
                "pct_le": py_assign_null_info["pct_le"],
                "exceeds_null_p90_linear": py_assign_null_info["exceeds_null_p90_linear"],
                "exceeds_pct90_mid": py_assign_null_info["exceeds_pct90_mid"],
            },
            "compute_inc_d_logdet_le_p90_size4_null": {
                "match": c3_ci_le_p90,
                "rank_of_50": compute_inc_null_info["rank_1_is_largest"],
                "pct_mid": compute_inc_null_info["pct_mid"],
                "pct_le": compute_inc_null_info["pct_le"],
                "exceeds_null_p90_linear": compute_inc_null_info["exceeds_null_p90_linear"],
                "exceeds_pct90_mid": compute_inc_null_info["exceeds_pct90_mid"],
            },
        },
    }


def mode_self_test() -> None:
    import torch

    # 1. Disjoint seeds >= 20262750
    used = set(range(20262641, 20262750))
    assert SEED_J_MC >= 20262750 and SEED_J_NULL >= 20262750 and SEED_J_MC != SEED_J_NULL
    assert {SEED_J_MC, SEED_J_NULL}.isdisjoint(used)

    # 2. Family partition & held-out exclusion
    assert_families_partition_14()
    assert len(list(itertools.combinations(FAMILY_ORDER, 2))) == 15

    # 3. Exact 2D vs 1D algebraic identity for factored_b2iv & monotonicity F_kept <= F_all
    rng = np.random.default_rng(42)
    X1 = rng.normal(size=(16, 12)); X2 = rng.normal(size=(16, 12))
    Y1 = rng.normal(size=(10, 8)); Y2 = rng.normal(size=(10, 8))
    A1 = X1.T @ X1 / 16.0; A2 = X2.T @ X2 / 16.0
    G1 = Y1.T @ Y1 / 10.0; G2 = Y2.T @ Y2 / 10.0
    eA_all = np.maximum(np.linalg.eigvalsh(0.5 * (A1 + A2)), 0.0)
    eG_all = np.maximum(np.linalg.eigvalsh(0.5 * (G1 + G2)), 0.0)
    eA_fix = np.maximum(np.linalg.eigvalsh(0.5 * A1), 0.0)
    eG_fix = np.maximum(np.linalg.eigvalsh(0.5 * G1), 0.0)
    # 2D brute-force factored_b2iv check
    brute_all = float(np.log(np.outer(eG_all + LAM_B2IV, eA_all + LAM_B2IV)).sum())
    fast_all = logdet_factored_b2iv_from_eigs(eG_all, eA_all)
    assert abs(brute_all - fast_all) < 1e-11, (brute_all, fast_all)
    # Monotonicity under fixed weights
    assert logdet_factored_b2iv_from_eigs(eG_all, eA_all) >= logdet_factored_b2iv_from_eigs(eG_fix, eA_fix)
    assert logdet_unfactored_kron_from_eigs(eG_all, eA_all) >= logdet_unfactored_kron_from_eigs(eG_fix, eA_fix)
    # Companion scaling equivalence: eigvalsh(alpha * M) == alpha * eigvalsh(M)
    eA_ren = np.maximum(np.linalg.eigvalsh(A1), 0.0)
    assert np.allclose(eA_ren, 2.0 * eA_fix, atol=1e-12, rtol=1e-12)
    # torch fp64 eigvalsh vs numpy fp64 eigvalsh
    te = torch.linalg.eigvalsh(torch.from_numpy(0.5 * (A1 + A2))).numpy()
    assert np.allclose(np.maximum(te, 0.0), eA_all, atol=1e-12, rtol=1e-12)

    # 4. Overlap & projection unit checks
    Q, _ = np.linalg.qr(rng.normal(size=(20, 20)))
    shared = 50.0 * np.outer(Q[:, 0], Q[:, 0])
    F_a = shared + 2.0 * np.outer(Q[:, 1], Q[:, 1]) + 1.0 * np.outer(Q[:, 2], Q[:, 2])
    F_b = shared + 2.0 * np.outer(Q[:, 1], Q[:, 1]) + 1.0 * np.outer(Q[:, 2], Q[:, 2])
    F_c = shared + 2.0 * np.outer(Q[:, 3], Q[:, 3]) + 1.0 * np.outer(Q[:, 4], Q[:, 4])
    pool = F_a + F_b + F_c
    Vr, r, _ = compute_pooled_proj_basis(pool, energy=0.50, r_cap=8)
    assert r == 1
    Ua_p, _, _, _ = top_k_eigvecs_energy(project_out_basis(F_a, Vr), 0.90, 64)
    Ub_p, _, _, _ = top_k_eigvecs_energy(project_out_basis(F_b, Vr), 0.90, 64)
    Uc_p, _, _, _ = top_k_eigvecs_energy(project_out_basis(F_c, Vr), 0.90, 64)
    assert abs(subspace_overlap(Ua_p, Ub_p) - 1.0) < 1e-12
    assert abs(subspace_overlap(Ua_p, Uc_p)) < 1e-12

    # 5. Null sampling counts & uniqueness
    ns = sample_null_subsets(SEED_J_NULL)
    assert len(ns[2]) == 91 and len(set(ns[2])) == 91
    assert len(ns[4]) == 50 and len(set(ns[4])) == 50
    assert len(ns[10]) == 50 and len(set(ns[10])) == 50

    # 6. Live Step 0 CPU check of shead_kfac_ext & Q-row-only delta fact check
    s0 = check_step0_kfac_ext_cpu()
    qd = check_saved_deltas_q_row_only()
    assert qd["all_q_row_only"] is True and qd["any_o_proj_part"] is False
    assert old_s2.sha256_file(tb_mod.default_out_dir() / "frozen_testb_bundle.pt") == pr_mod.EXPECTED_BUNDLE_SHA
    print(
        f"SELF_TEST_OK: all 6 checks passed | step0_per_cell={s0['stores_per_cell_xstruct']} ({s0['top_keys']}) | "
        f"UNION6_BROAD 3/3 Q-row-only (3,932,160 params, 0 o_proj)."
    )


def mode_run(args: argparse.Namespace) -> None:
    import torch
    from transformers import AutoTokenizer

    t0_all = time.time()
    assert platform.system() == "Linux"
    assert torch.cuda.is_available()
    assert_families_partition_14()

    rep_path = Path(args.report_path) if args.report_path else default_report_path()
    out_dir = default_out_dir()
    out_dir.mkdir(parents=True, exist_ok=True)

    # Step 0 (CPU): Q-row-only fact check + check shead_kfac_ext (93e324f1)
    qrow_check = check_saved_deltas_q_row_only()
    step0_info = check_step0_kfac_ext_cpu()
    print(f"[STEP 0 CPU] {json.dumps(step0_info)}", flush=True)
    print(f"[FACT CHECK] UNION6_BROAD 3/3 Q-row-only = {qrow_check['all_q_row_only']} (3,932,160 params, 0 o_proj)", flush=True)
    assert step0_info["stores_per_cell_xstruct"] is False, "Unexpected per-cell keys; inspect before proceeding."

    # Build exact X_struct (14 cells x 80 = 1,120) & fluency pools (wt_fish + cf_prompts = 2,048 tokens)
    snap_it = Path.home() / ".cache/huggingface/hub/models--google--gemma-4-E2B-it/snapshots" / REV_E2B_IT
    gtok = AutoTokenizer.from_pretrained(str(snap_it), local_files_only=True)
    qtok = AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B-Base", local_files_only=True)

    assert g1_mod.format_spec_hashes() == g2s1_mod.EXPECTED_SPEC_HASHES
    records, slice_indices, _all_cls, _ = g2s1_mod.build_g1_eval_records(gtok)
    raw_prompts = [gtok.decode(r["ids_raw"][1:], skip_special_tokens=False) for r in records]
    mix = v0935.build_training_mixes(qtok, gtok, raw_prompts)
    excl_xs = set(raw_prompts) | {str(x["prompt"]) for x in mix["broad_items"]}
    chat50_p = v0935.default_chat50_path()
    assert old_s2.sha256_file(chat50_p) == v0935.EXPECTED_CHAT50_SHA
    chat50_reqs = list(json.loads(chat50_p.read_text(encoding="utf-8"))["requests"])
    wt_fish, _, cf_prompts, _, pool_hashes = tb_mod.build_disjoint_wt2_and_chat_prompts(qtok, gtok, chat50_reqs)
    assert pool_hashes["wt2_fisher_sha256"] == pr_mod.EXPECTED_WT2_FISH_SHA
    assert pool_hashes["chat_fisher_prompts_sha256"] == pr_mod.EXPECTED_CHAT_FISH_SHA
    xs_ids, xs_tags, _ = tb_mod.build_fresh_xstruct_nontest(gtok, excl_xs)
    xs_full_sha = v0935.sha256_id_lists(xs_ids)
    assert xs_full_sha == pr_mod.EXPECTED_XSTRUCT_FULL_SHA, xs_full_sha
    assert len(xs_ids) == N_XS_REF and len(xs_tags) == N_XS_REF
    del qtok, records, slice_indices, raw_prompts, mix, excl_xs

    # Partition indices strictly by exact 14 X_struct cell names & assert ZERO held-out items
    cell_idxs: dict[str, list[int]] = {c: [] for c in ALL_14_CELLS}
    for i, tg in enumerate(xs_tags):
        assert tg in cell_idxs, f"Unexpected X_struct tag: {tg}"
        for bad in FORBIDDEN_HELDOUT_SUBSTRS:
            assert bad not in tg.lower(), f"FORBIDDEN held-out tag: {tg}"
        cell_idxs[tg].append(i)
    for c in ALL_14_CELLS:
        assert len(cell_idxs[c]) == N_PER_CELL, f"Cell {c} has {len(cell_idxs[c])} != {N_PER_CELL}"
    cell_shas = {c: v0935.sha256_id_lists([xs_ids[i] for i in cell_idxs[c]]) for c in ALL_14_CELLS}

    # Deterministic per-cell MC seeds derived strictly from SEED_J_MC = 20262750
    mc_rng = np.random.default_rng(SEED_J_MC)
    cell_mc_seeds = {c: int(mc_rng.integers(1, 2**31 - 1)) for c in ALL_14_CELLS}
    flu_seed = int(sha_mod.SEED_SH_KFAC_MC)  # matches shead_kfac_ext (93e324f1) for exact fluency parity!

    # 0-training-step forward-only GPU pass to collect fluency + 14 per-cell (A_c, G_c)
    t_gpu = time.time()
    print(f"[GPU PASS] Loading google/gemma-4-E2B-it@{REV_E2B_IT[:12]} (0 training steps)...", flush=True)
    model, lm, _layers, _norm, lm_head, softcap = gc_mod.load_base_model(snap_it, "gemma4")
    for p in model.parameters():
        p.requires_grad_(False)
    model.eval()
    gp_mod.set_gemma_attn_impl(model, "sdpa")
    dev = lm_head.weight.device
    W_lm = lm_head.weight.detach()
    sc_val = float(softcap)
    assert abs(sc_val - 30.0) < 1e-6

    cf_tks, _, cf_cuts = s0_mod.batch_greedy_with_cutoff(model, gtok, cf_prompts, tb_mod.CHAT_FISHER_MAX_NEW, 32, dev)
    cf_full = [p + r for p, r in zip(cf_prompts, cf_tks)]
    cf_plens = [len(p) for p in cf_prompts]
    del cf_tks

    gp_mod.set_gemma_attn_impl(model, "eager")
    bw = tb_mod.cache_full_seq_prefix(lm, wt_fish, START_LAYER, dev, batch_size=8)
    bc = tb_mod.cache_full_seq_prefix(lm, cf_full, START_LAYER, dev, batch_size=8)
    A_flu_t, G_flu_all, fm_flu = tb_mod.accumulate_true_fisher_kfac(
        lm, W_lm, sc_val, START_LAYER, list(TARGET_LAYERS), bw, bc, cf_plens, None,
        mc_samples=MC_SAMPLES, seed=flu_seed, dev=dev,
    )
    assert int(fm_flu["n_pos_A"]) == N_FLU_REF and int(fm_flu["n_draws_G"]) == 2 * N_FLU_REF, fm_flu
    A_flu = {li: A_flu_t[li].detach().to(torch.float64).cpu().numpy() for li in TARGET_LAYERS}
    G_flu = {lh: G_flu_all[lh].detach().to(torch.float64).cpu().numpy() for lh in UNION6_HEADS}
    del bw, bc, cf_full, A_flu_t, G_flu_all

    # Cache all 1,120 X_struct items ONCE to preserve exact L0..14 length-sorted bf16 padding buckets!
    cx_all = tb_mod.cache_single_token_prefix(lm, xs_ids, START_LAYER, dev, batch_size=64)
    A_xs_chk_t, G_xs_chk_t, fm_chk = tb_mod.accumulate_true_fisher_kfac(
        lm, W_lm, sc_val, START_LAYER, list(TARGET_LAYERS), [], [], [], cx_all,
        mc_samples=MC_SAMPLES, seed=SEED_J_MC, dev=dev,
    )
    assert int(fm_chk["n_pos_A"]) == N_XS_REF and int(fm_chk["n_draws_G"]) == 2 * N_XS_REF
    A_xs_chk = {li: A_xs_chk_t[li].detach().to(torch.float64).cpu().numpy() for li in TARGET_LAYERS}
    G_xs_chk = {lh: G_xs_chk_t[lh].detach().to(torch.float64).cpu().numpy() for lh in UNION6_HEADS}
    del A_xs_chk_t, G_xs_chk_t

    A_cells: dict[str, dict[int, np.ndarray]] = {}
    G_cells: dict[str, dict[tuple[int, int], np.ndarray]] = {}
    for ci, c in enumerate(ALL_14_CELLS):
        cx_c = pr_mod.slice_single_token_cache(cx_all, cell_idxs[c])
        Ac, Gc, fmc = tb_mod.accumulate_true_fisher_kfac(
            lm, W_lm, sc_val, START_LAYER, list(TARGET_LAYERS), [], [], [], cx_c,
            mc_samples=MC_SAMPLES, seed=cell_mc_seeds[c], dev=dev,
        )
        assert int(fmc["n_pos_A"]) == N_PER_CELL and int(fmc["n_draws_G"]) == 2 * N_PER_CELL, (c, fmc)
        A_cells[c] = {}
        G_cells[c] = {}
        for li in TARGET_LAYERS:
            m = Ac[li].detach().to(torch.float64).cpu().numpy()
            A_cells[c][li] = 0.5 * (m + m.T)
        for lh in UNION6_HEADS:
            m = Gc[lh].detach().to(torch.float64).cpu().numpy()
            G_cells[c][lh] = 0.5 * (m + m.T)
        del cx_c, Ac, Gc
        print(f"  [CELL {ci+1:2d}/14] {c:30s} n={N_PER_CELL} mc_seed={cell_mc_seeds[c]}", flush=True)

    del cx_all, W_lm, lm_head, _norm, _layers, lm, model
    gc.collect(); torch.cuda.empty_cache(); torch.cuda.synchronize()
    gpu_collect_sec = round(time.time() - t_gpu, 2)
    print(f"[GPU PASS DONE] Collected fluency + 14 per-cell (A_c, G_c) in {gpu_collect_sec:.1f}s", flush=True)

    # Save per-cell bundle (zero raw text; fp32 tensors + fp64 parity checked before save)
    bundle_p = out_dir / "per_cell_xstruct_kfac_L15_24_27_29.pt"
    old_s2.atomic_torch_save(
        {
            "A_flu": {str(li): torch.from_numpy(A_flu[li]) for li in TARGET_LAYERS},
            "G_flu": {f"{l}:{h}": torch.from_numpy(G_flu[(l, h)]) for l, h in UNION6_HEADS},
            "A_cells": {c: {str(li): torch.from_numpy(A_cells[c][li]) for li in TARGET_LAYERS} for c in ALL_14_CELLS},
            "G_cells": {c: {f"{l}:{h}": torch.from_numpy(G_cells[c][(l, h)]) for l, h in UNION6_HEADS} for c in ALL_14_CELLS},
            "meta_json": json.dumps({"cells": list(ALL_14_CELLS), "seed_j_mc": SEED_J_MC, "cell_mc_seeds": cell_mc_seeds, "flu_seed": flu_seed, "mc_samples": MC_SAMPLES}),
        },
        bundle_p,
    )
    bundle_sha = old_s2.sha256_file(bundle_p)

    # Exact algebraic additivity & upstream parity checks vs shead_kfac_ext (93e324f1) and frozen_testb_bundle (cb1a08bd)
    A_xs_mean = {li: sum(A_cells[c][li] for c in ALL_14_CELLS) / float(N_CELLS) for li in TARGET_LAYERS}
    G_xs_mean = {lh: sum(G_cells[c][lh] for c in ALL_14_CELLS) / float(N_CELLS) for lh in UNION6_HEADS}
    ext = torch.load(default_kfac_ext_path(), map_location="cpu", weights_only=False)
    bun = torch.load(tb_mod.default_out_dir() / "frozen_testb_bundle.pt", map_location="cpu", weights_only=True)
    parity: dict[str, Any] = {"A_additivity_rel": {}, "A_all_vs_kfac_ext_rel": {}, "G_xs_mean_vs_whole_mc_rel": {}, "A_flu_vs_testb_rel": {}, "G_all_vs_kfac_ext_rel": {}}
    for li in TARGET_LAYERS:
        ra_add = float(np.linalg.norm(A_xs_mean[li] - A_xs_chk[li]) / np.linalg.norm(A_xs_chk[li]))
        A_mix_rec = W_FLU * A_flu[li] + W_XS * A_xs_mean[li]
        A_ext = ext["A_all"][str(li)].detach().to(torch.float64).numpy()
        ra_ext = float(np.linalg.norm(A_mix_rec - A_ext) / np.linalg.norm(A_ext))
        parity["A_additivity_rel"][f"L{li}"] = float(f"{ra_add:.3e}")
        parity["A_all_vs_kfac_ext_rel"][f"L{li}"] = float(f"{ra_ext:.3e}")
        tol = 1e-4 if li == START_LAYER else 2e-3
        assert ra_add <= tol and ra_ext <= tol, f"A parity fail L{li}: add={ra_add:.3e} ext={ra_ext:.3e}"
        if li in CHAT_OWN_LAYERS:
            Af_tb = bun["A_flu"][str(li)].detach().to(torch.float64).numpy()
            parity["A_flu_vs_testb_rel"][f"L{li}"] = float(f"{np.linalg.norm(A_flu[li] - Af_tb) / np.linalg.norm(Af_tb):.3e}")
    for l, h in UNION6_HEADS:
        rg_mc = float(np.linalg.norm(G_xs_mean[(l, h)] - G_xs_chk[(l, h)]) / np.linalg.norm(G_xs_chk[(l, h)]))
        G_mix_rec = W_FLU * G_flu[(l, h)] + W_XS * G_xs_mean[(l, h)]
        G_ext = ext["G_all"][f"{l}:{h}"].detach().to(torch.float64).numpy()
        rg_ext = float(np.linalg.norm(G_mix_rec - G_ext) / np.linalg.norm(G_ext))
        parity["G_xs_mean_vs_whole_mc_rel"][f"L{l}H{h}"] = round(rg_mc, 5)
        parity["G_all_vs_kfac_ext_rel"][f"L{l}H{h}"] = round(rg_ext, 5)
    del ext, bun, A_xs_chk, G_xs_chk
    print(f"[PARITY PASS] {json.dumps(parity)}", flush=True)

    # Build ALL unique removed subsets S (as sorted tuple of cell indices in 0..13)
    cell_to_i = {c: i for i, c in enumerate(ALL_14_CELLS)}
    null_sets = sample_null_subsets(SEED_J_NULL)
    named_sets: dict[str, tuple[int, ...]] = {}
    for i, c in enumerate(ALL_14_CELLS):
        named_sets[f"cell::{c}"] = (i,)
    for fn in FAMILY_ORDER:
        named_sets[f"family::{fn}"] = tuple(sorted(cell_to_i[c] for c in FAMILIES[fn]))
    named_sets["noov_10"] = tuple(sorted(cell_to_i[c] for c in NOOV_10_CELLS))

    unique_S: set[tuple[int, ...]] = set(named_sets.values())
    for sz in (2, 4, 10):
        unique_S.update(null_sets[sz])
    all_S = sorted(unique_S)
    print(f"[EIGH] Evaluating {len(all_S)} unique removed subsets (+ empty all14) in fp64 on GPU...", flush=True)

    # Fast fp64 eigvalsh helper using CUDA (fallback-free; ~4 s total for all subsets!)
    t_eig = time.time()
    A_stack_gpu = {li: torch.stack([torch.from_numpy(A_cells[c][li]) for c in ALL_14_CELLS]).to(dev, dtype=torch.float64) for li in TARGET_LAYERS}
    G_stack_gpu = {lh: torch.stack([torch.from_numpy(G_cells[c][lh]) for c in ALL_14_CELLS]).to(dev, dtype=torch.float64) for lh in UNION6_HEADS}
    A_flu_gpu = {li: torch.from_numpy(A_flu[li]).to(dev, dtype=torch.float64) for li in TARGET_LAYERS}
    G_flu_gpu = {lh: torch.from_numpy(G_flu[lh]).to(dev, dtype=torch.float64) for lh in UNION6_HEADS}

    def _eigs_pos(M_t: torch.Tensor) -> np.ndarray:
        ev = torch.linalg.eigvalsh(0.5 * (M_t + M_t.t())).cpu().numpy()
        assert float(ev[0]) >= -1e-7 * max(1.0, float(ev[-1])), f"Non-PSD eigval {ev[0]:.3e} (max {ev[-1]:.3e})"
        return np.maximum(ev, 0.0)

    def _logdet_from_eigs_pack(eA_d: dict[int, np.ndarray], eG_d: dict[tuple[int, int], np.ndarray]) -> dict[str, dict[str, float]]:
        out_b2: dict[str, float] = {}
        out_kr: dict[str, float] = {}
        for l, h in UNION6_HEADS:
            hk = f"L{l}H{h}"
            out_b2[hk] = logdet_factored_b2iv_from_eigs(eG_d[(l, h)], eA_d[l], LAM_B2IV)
            out_kr[hk] = logdet_unfactored_kron_from_eigs(eG_d[(l, h)], eA_d[l], LAM_KRON)
        out_b2["CHAT_OWN_sum"] = float(sum(out_b2[f"L{l}H{h}"] for l, h in CHAT_OWN_HEADS))
        out_b2["TOP3_sum"] = float(sum(out_b2[f"L{l}H{h}"] for l, h in TOP3_HEADS))
        out_b2["UNION6_sum"] = float(sum(out_b2[f"L{l}H{h}"] for l, h in UNION6_HEADS))
        out_kr["CHAT_OWN_sum"] = float(sum(out_kr[f"L{l}H{h}"] for l, h in CHAT_OWN_HEADS))
        out_kr["TOP3_sum"] = float(sum(out_kr[f"L{l}H{h}"] for l, h in TOP3_HEADS))
        out_kr["UNION6_sum"] = float(sum(out_kr[f"L{l}H{h}"] for l, h in UNION6_HEADS))
        return {"factored_b2iv": out_b2, "unfactored_kron": out_kr}

    # Baseline F_all (all 14 cells, 1/14 weight each)
    eA_xs_all = {li: _eigs_pos(A_stack_gpu[li].sum(dim=0) / float(N_CELLS)) for li in TARGET_LAYERS}
    eG_xs_all = {lh: _eigs_pos(G_stack_gpu[lh].sum(dim=0) / float(N_CELLS)) for lh in UNION6_HEADS}
    ld_xs_all = _logdet_from_eigs_pack(eA_xs_all, eG_xs_all)

    eA_mx_all = {li: _eigs_pos(W_FLU * A_flu_gpu[li] + W_XS * (A_stack_gpu[li].sum(dim=0) / float(N_CELLS))) for li in TARGET_LAYERS}
    eG_mx_all = {lh: _eigs_pos(W_FLU * G_flu_gpu[lh] + W_XS * (G_stack_gpu[lh].sum(dim=0) / float(N_CELLS))) for lh in UNION6_HEADS}
    ld_mx_all = _logdet_from_eigs_pack(eA_mx_all, eG_mx_all)

    # Store d_logdet[pool][weighting][formula][S] -> dict(head/sum -> float)
    modes = [
        ("xstruct_only", "fixed_1_over_14"),
        ("xstruct_only", "renorm_as_trained"),
        ("mixed_flu_xstruct", "fixed_1_over_14"),
        ("mixed_flu_xstruct", "renorm_as_trained"),
    ]
    dld: dict[str, dict[str, dict[str, dict[tuple[int, ...], dict[str, float]]]]] = {
        p: {w: {"factored_b2iv": {}, "unfactored_kron": {}} for _, w in modes if _ == p}
        for p in ("xstruct_only", "mixed_flu_xstruct")
    }

    with torch.inference_mode():
        for si, S in enumerate(all_S):
            kept = [i for i in range(N_CELLS) if i not in S]
            K = len(kept)
            assert K == N_CELLS - len(S) and K >= 1
            ren_mult = float(N_CELLS) / float(K)
            k_idx = torch.tensor(kept, dtype=torch.long, device=dev)

            # xstruct_only: eigvalsh(ren_mult * M) == ren_mult * eigvalsh(M) -> 1 eigh per layer/head!
            A_sum_k = {li: A_stack_gpu[li].index_select(0, k_idx).sum(dim=0) for li in TARGET_LAYERS}
            G_sum_k = {lh: G_stack_gpu[lh].index_select(0, k_idx).sum(dim=0) for lh in UNION6_HEADS}
            eA_fix = {li: _eigs_pos(A_sum_k[li] / float(N_CELLS)) for li in TARGET_LAYERS}
            eG_fix = {lh: _eigs_pos(G_sum_k[lh] / float(N_CELLS)) for lh in UNION6_HEADS}
            ld_xf = _logdet_from_eigs_pack(eA_fix, eG_fix)
            eA_ren = {li: eA_fix[li] * ren_mult for li in TARGET_LAYERS}
            eG_ren = {lh: eG_fix[lh] * ren_mult for lh in UNION6_HEADS}
            ld_xr = _logdet_from_eigs_pack(eA_ren, eG_ren)

            # mixed_flu_xstruct: fluency added before eigh
            eA_mf = {li: _eigs_pos(W_FLU * A_flu_gpu[li] + W_XS * (A_sum_k[li] / float(N_CELLS))) for li in TARGET_LAYERS}
            eG_mf = {lh: _eigs_pos(W_FLU * G_flu_gpu[lh] + W_XS * (G_sum_k[lh] / float(N_CELLS))) for lh in UNION6_HEADS}
            ld_mf = _logdet_from_eigs_pack(eA_mf, eG_mf)
            eA_mr = {li: _eigs_pos(W_FLU * A_flu_gpu[li] + W_XS * (A_sum_k[li] / float(K))) for li in TARGET_LAYERS}
            eG_mr = {lh: _eigs_pos(W_FLU * G_flu_gpu[lh] + W_XS * (G_sum_k[lh] / float(K))) for lh in UNION6_HEADS}
            ld_mr = _logdet_from_eigs_pack(eA_mr, eG_mr)

            for fm in ("factored_b2iv", "unfactored_kron"):
                df_x = {k: ld_xs_all[fm][k] - ld_xf[fm][k] for k in ld_xs_all[fm]}
                dr_x = {k: ld_xs_all[fm][k] - ld_xr[fm][k] for k in ld_xs_all[fm]}
                df_m = {k: ld_mx_all[fm][k] - ld_mf[fm][k] for k in ld_mx_all[fm]}
                dr_m = {k: ld_mx_all[fm][k] - ld_mr[fm][k] for k in ld_mx_all[fm]}
                # Mathematical monotonicity invariant for fixed 1/14 weights: d_logdet >= 0!
                for k, v in df_x.items():
                    assert v >= -1e-6, f"Non-monotone xstruct fixed {fm} {k} S={S}: {v}"
                for k, v in df_m.items():
                    assert v >= -1e-6, f"Non-monotone mixed fixed {fm} {k} S={S}: {v}"
                dld["xstruct_only"]["fixed_1_over_14"][fm][S] = df_x
                dld["xstruct_only"]["renorm_as_trained"][fm][S] = dr_x
                dld["mixed_flu_xstruct"]["fixed_1_over_14"][fm][S] = df_m
                dld["mixed_flu_xstruct"]["renorm_as_trained"][fm][S] = dr_m

    del A_stack_gpu, G_stack_gpu, A_flu_gpu, G_flu_gpu
    gc.collect(); torch.cuda.empty_cache(); torch.cuda.synchronize()
    resid_mb = round(torch.cuda.memory_allocated() / (1024.0 * 1024.0), 2)
    assert resid_mb < 128.0, f"Residual VRAM {resid_mb} MB >= 128 MB"
    print(f"[EIGH DONE] {len(all_S)} subsets x 4 pool/weightings x 2 formulas in {time.time()-t_eig:.1f}s | resid_vram={resid_mb} MB", flush=True)

    # Assemble structured d_logdet tables & size-matched null percentiles
    def _summarize_grid(pool: str, wt: str, fm: str) -> dict[str, Any]:
        tab = dld[pool][wt][fm]
        single_cells: dict[str, Any] = {}
        sc_chat_vals = [tab[(i,)]["CHAT_OWN_sum"] for i in range(N_CELLS)]
        sc_u6_vals = [tab[(i,)]["UNION6_sum"] for i in range(N_CELLS)]
        for i, c in enumerate(ALL_14_CELLS):
            row = tab[(i,)]
            single_cells[c] = {
                "size": 1,
                "per_head_and_sums": {k: round(v, 6) for k, v in row.items()},
                "null_size1_all14_CHAT_OWN": percentile_in_null(row["CHAT_OWN_sum"], sc_chat_vals),
                "null_size1_all14_UNION6": percentile_in_null(row["UNION6_sum"], sc_u6_vals),
            }
        families_out: dict[str, Any] = {}
        for fn in FAMILY_ORDER:
            S = named_sets[f"family::{fn}"]
            sz = len(S)
            row = tab[S]
            nv_c = [tab[ns]["CHAT_OWN_sum"] for ns in null_sets[sz]]
            nv_u = [tab[ns]["UNION6_sum"] for ns in null_sets[sz]]
            families_out[fn] = {
                "cells": list(FAMILIES[fn]),
                "size": sz,
                "per_head_and_sums": {k: round(v, 6) for k, v in row.items()},
                "null_CHAT_OWN": percentile_in_null(row["CHAT_OWN_sum"], nv_c),
                "null_UNION6": percentile_in_null(row["UNION6_sum"], nv_u),
            }
        S_noov = named_sets["noov_10"]
        row_noov = tab[S_noov]
        noov_out = {
            "cells": list(NOOV_10_CELLS),
            "size": 10,
            "per_head_and_sums": {k: round(v, 6) for k, v in row_noov.items()},
            "null_CHAT_OWN": percentile_in_null(row_noov["CHAT_OWN_sum"], [tab[ns]["CHAT_OWN_sum"] for ns in null_sets[10]]),
            "null_UNION6": percentile_in_null(row_noov["UNION6_sum"], [tab[ns]["UNION6_sum"] for ns in null_sets[10]]),
        }
        # Retrospective check (logged, no label): compare percentiles ONLY (never raw d_logdet across sizes!)
        ci_pct_c = families_out["compute_inc"]["null_CHAT_OWN"]["pct_mid"]
        pa_pct_c = families_out["python_assign"]["null_CHAT_OWN"]["pct_mid"]
        ci_pct_u = families_out["compute_inc"]["null_UNION6"]["pct_mid"]
        pa_pct_u = families_out["python_assign"]["null_UNION6"]["pct_mid"]
        return {
            "single_cells_14": single_cells,
            "families_6": families_out,
            "noov_10": noov_out,
            "retrospective_compute_pct_gt_assign_pct": {
                "CHAT_OWN": {"compute_inc_pct_mid": ci_pct_c, "python_assign_pct_mid": pa_pct_c, "gt": bool(ci_pct_c > pa_pct_c)},
                "UNION6": {"compute_inc_pct_mid": ci_pct_u, "python_assign_pct_mid": pa_pct_u, "gt": bool(ci_pct_u > pa_pct_u)},
            },
        }

    logdet_results: dict[str, Any] = {}
    for pool in ("xstruct_only", "mixed_flu_xstruct"):
        logdet_results[pool] = {}
        for wt in ("fixed_1_over_14", "renorm_as_trained"):
            logdet_results[pool][wt] = {
                fm: _summarize_grid(pool, wt, fm) for fm in ("factored_b2iv", "unfactored_kron")
            }

    # Pairwise family subspace overlap (15 pairs): A space and G space, (a) raw and (b) pooled-top-r projected
    t_ov = time.time()
    A_str = {c: {f"L{li}": A_cells[c][li] for li in TARGET_LAYERS} for c in ALL_14_CELLS}
    G_str = {c: {f"L{l}H{h}": G_cells[c][(l, h)] for l, h in UNION6_HEADS} for c in ALL_14_CELLS}
    ov_A_raw = compute_family_overlaps_for_matrix_dict(A_str, [f"L{li}" for li in TARGET_LAYERS])
    ov_G_raw = compute_family_overlaps_for_matrix_dict(G_str, [f"L{l}H{h}" for l, h in UNION6_HEADS])

    agg_A = ov_A_raw.pop("_agg")
    agg_G = ov_G_raw.pop("_agg")
    ov_A_chat = {
        "raw": agg_A(ov_A_raw["raw_per_key"], [f"L{li}" for li in CHAT_OWN_LAYERS]),
        "proj": agg_A(ov_A_raw["proj_per_key"], [f"L{li}" for li in CHAT_OWN_LAYERS]),
    }
    ov_A_top3 = {
        "raw": agg_A(ov_A_raw["raw_per_key"], ["L15", "L24"]),
        "proj": agg_A(ov_A_raw["proj_per_key"], ["L15", "L24"]),
    }
    ov_A_u6 = ov_A_raw.pop("agg_fn_all")
    ov_G_chat = {
        "raw": agg_G(ov_G_raw["raw_per_key"], [f"L{l}H{h}" for l, h in CHAT_OWN_HEADS]),
        "proj": agg_G(ov_G_raw["proj_per_key"], [f"L{l}H{h}" for l, h in CHAT_OWN_HEADS]),
    }
    ov_G_top3 = {
        "raw": agg_G(ov_G_raw["raw_per_key"], [f"L{l}H{h}" for l, h in TOP3_HEADS]),
        "proj": agg_G(ov_G_raw["proj_per_key"], [f"L{l}H{h}" for l, h in TOP3_HEADS]),
    }
    ov_G_u6 = ov_G_raw.pop("agg_fn_all")
    print(f"[OVERLAP DONE] Computed A & G 15-pair raw+proj overlaps in {time.time()-t_ov:.1f}s", flush=True)

    # Blind 07:05 PT referee scorecard (PRIMARY: CHAT_OWN, xstruct_only, fixed, factored_b2iv, overlap (b) A L27/L29)
    pri_fams = logdet_results["xstruct_only"]["fixed_1_over_14"]["factored_b2iv"]["families_6"]
    ref_sc = score_referee_0705pt_item_j(
        ov_A_chat["proj"]["mean_overlaps_ranked"],
        pri_fams["python_assign"]["null_CHAT_OWN"],
        pri_fams["compute_inc"]["null_CHAT_OWN"],
    )

    report = {
        "status": "OK",
        "experiment": "item_j_logdet_shield_audit",
        "authority_ref": "AUTHOR'S NOTE 2026-12-08 07:05 PT Item J (diagnostic only, 0 training; replaces 06:55 & 07:00 drafts)",
        "model_chat": f"google/gemma-4-E2B-it@{REV_E2B_IT}",
        "disclaimer": "Exploratory diagnostic audit only (0 training steps, 0 paper/ diffs, zero held-out Fisher items, zero raw text stored). Never compare raw d_logdet across set sizes.",
        "zero_text_stored": True,
        "heldout_items_in_fisher": 0,
        "q_row_only_fact_check": qrow_check,
        "step0_kfac_ext_cpu_check": step0_info,
        "config": {
            "start_layer": START_LAYER,
            "target_layers": list(TARGET_LAYERS),
            "chat_own_heads": [f"L{l}H{h}" for l, h in CHAT_OWN_HEADS],
            "top3_heads": [f"L{l}H{h}" for l, h in TOP3_HEADS],
            "union6_heads": [f"L{l}H{h}" for l, h in UNION6_HEADS],
            "n_flu_tokens": N_FLU_REF,
            "n_xstruct_items": N_XS_REF,
            "n_cells": N_CELLS,
            "n_per_cell": N_PER_CELL,
            "w_flu": W_FLU,
            "w_xstruct": W_XS,
            "mc_samples": MC_SAMPLES,
            "flu_mc_seed": flu_seed,
            "seed_j_mc": SEED_J_MC,
            "derived_cell_mc_seeds": cell_mc_seeds,
            "seed_j_null": SEED_J_NULL,
            "null_counts": {"size_2_exact_all": 91, "size_4_random": N_NULL_4, "size_10_random": N_NULL_10},
            "lam_factored_b2iv": LAM_B2IV,
            "lam_unfactored_kron": LAM_KRON,
            "overlap_energy_threshold": OV_ENERGY,
            "overlap_k_cap": OV_K_CAP,
            "pooled_proj_energy_threshold": POOL_PROJ_ENERGY,
            "pooled_proj_r_cap": POOL_PROJ_R_CAP,
            "families": {fn: list(FAMILIES[fn]) for fn in FAMILY_ORDER},
            "noov_10_cells": list(NOOV_10_CELLS),
            "chat_fisher_cuts": cf_cuts,
        },
        "upstream_hashes": {
            "shead_kfac_ext": EXPECTED_KFAC_EXT_SHA,
            "frozen_testb_bundle": pr_mod.EXPECTED_BUNDLE_SHA,
            "wt2_fisher": pool_hashes["wt2_fisher_sha256"],
            "chat_fisher_prompts": pool_hashes["chat_fisher_prompts_sha256"],
            "xstruct_full_1120": xs_full_sha,
            "per_cell_xstruct_shas": cell_shas,
            "saved_per_cell_kfac_bundle": bundle_sha,
        },
        "kfac_parity_checks": parity,
        "baseline_logdet_all14": {
            "xstruct_only": {fm: {k: round(v, 6) for k, v in ld_xs_all[fm].items()} for fm in ("factored_b2iv", "unfactored_kron")},
            "mixed_flu_xstruct": {fm: {k: round(v, 6) for k, v in ld_mx_all[fm].items()} for fm in ("factored_b2iv", "unfactored_kron")},
        },
        "null_subset_indices_sampled": {
            "size_4_50": [list(x) for x in null_sets[4]],
            "size_10_50": [list(x) for x in null_sets[10]],
        },
        "referee_scorecard_0705pt": ref_sc,
        "d_logdet_audit": logdet_results,
        "pairwise_family_overlap": {
            "A_space": {
                "CHAT_OWN_primary_L27_L29": ov_A_chat,
                "TOP3_L15_L24": ov_A_top3,
                "UNION6_all4_layers": ov_A_u6,
                **ov_A_raw,
            },
            "G_space": {
                "CHAT_OWN_primary_3heads": ov_G_chat,
                "TOP3_3heads": ov_G_top3,
                "UNION6_6heads": ov_G_u6,
                **ov_G_raw,
            },
        },
        "gpu_collect_sec": gpu_collect_sec,
        "post_unload_vram_mb": resid_mb,
        "elapsed_sec": round(time.time() - t0_all, 2),
        "script_sha256": old_s2.sha256_file(Path(__file__)),
    }
    old_s2.atomic_write_json(rep_path, report)
    rep_sha = old_s2.sha256_file(rep_path)

    print("\n=== PRIMARY READOUT (CHAT_OWN, X_struct-only, fixed 1/14, factored B2(iv)) ===")
    for fn in FAMILY_ORDER:
        f = pri_fams[fn]
        nc = f["null_CHAT_OWN"]
        print(f"  {fn:18s} (k={f['size']}): d_logdet={f['per_head_and_sums']['CHAT_OWN_sum']:10.2f} | rank={nc['rank_1_is_largest']:2d}/{nc['n_null']} pct_mid={nc['pct_mid']:5.1f}% (>p90={nc['exceeds_null_p90_linear']})")
    no = logdet_results["xstruct_only"]["fixed_1_over_14"]["factored_b2iv"]["noov_10"]
    print(f"  {'noov_10':18s} (k=10): d_logdet={no['per_head_and_sums']['CHAT_OWN_sum']:10.2f} | rank={no['null_CHAT_OWN']['rank_1_is_largest']:2d}/50 pct_mid={no['null_CHAT_OWN']['pct_mid']:5.1f}%")
    print("  Top 5 A-space projected (b) overlaps (CHAT_OWN L27/L29 mean):")
    for row in ov_A_chat["proj"]["mean_overlaps_ranked"][:5]:
        print(f"    #{row['rank']:2d} {row['pair']:36s} {row['overlap']:.4f}")
    print(f"[DONE ITEM J] {rep_path.name} ({rep_path.stat().st_size} B, SHA={rep_sha}) in {report['elapsed_sec']:.1f}s | ref={ref_sc['n_matched_of_2_clauses']}/2 ({ref_sc['n_matched_of_3_subchecks']}/3 sub) | post_vram={resid_mb} MB", flush=True)


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Item J: log-det shield audit (07:05 PT, diagnostic only).")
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
