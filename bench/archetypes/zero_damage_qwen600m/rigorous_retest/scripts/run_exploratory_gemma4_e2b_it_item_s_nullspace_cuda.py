#!/usr/bin/env python3
"""AUTHOR'S NOTE 2026-12-08 11:18 PT: Item S — Chat-Fisher Nullspace & Task-Conflict Diagnostic.

0 training steps, forward/backward only, untouched google/gemma-4-E2B-it, Q rows only, TF32 off.

Goal: Does K-FAC chat curvature (per head: G_h (x) A_l, all 14 X_struct cells + fluency replay,
seed 20262641, M = 2) predict:
  (1) table signal per head,
  (2) task crowding on BROAD_9600, and
  (3) whether stepping in its low-curvature directions cuts REAL fp32 chat50 KL per unit of
      1-step task-loss drop?

Heads (11 total):
  - Fixed 9: L15H1, L18H7, L20H3, L22H3, L24H3, L24H7, L27H7, L29H1, L29H5.
  - 2 scouts: top 2 by label-free S_freq (6986d01) among SLIDING heads in L15..L17 excl. L15H1
    (dynamically verified against L15H3 [rank #5] and L15H2 [rank #6]).

Precision:
  - IEEE fp32 L15..34 tail (allow_tf32=False, float32 matmul precision='highest') for BOTH:
      * fp32 chat50 KL + id48 (89851fa protocol), AND
      * task gradients & 1-step validation loss drops (eliminating bf16 weight quantization noise
        at eps = 0.02 / 0.05 where per-entry step ~1.3e-5 < bf16 ULP ~1.5e-4).
  - Exact fp64 eigendecompositions of A_l (1536x1536) and G_h (hd x hd), lam_ij clamped >= 0.
  - Block-diagonal across heads (no cross-head curvature terms).

Caveat (printed verbatim in stdout & report):
  "Item S measures step-0 local geometry and single small steps. It points to heads and optimizer
   ideas; it does not show 500-step training behaviour."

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
from collections import Counter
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
import run_exploratory_gemma4_e2b_it_g2_step0_loop_cuda as s0_mod  # noqa: E402
import run_exploratory_gemma4_e2b_it_g2_step1_stack_cuda as g2s1_mod  # noqa: E402
import run_exploratory_gemma4_e2b_it_g2_step2_train_cuda as old_s2  # noqa: E402
import run_exploratory_gemma4_e2b_it_g2_step2_v0935_cuda as v0935  # noqa: E402
import run_exploratory_gemma4_e2b_it_shead_d0_curvature_cuda as sd0_mod  # noqa: E402
import run_exploratory_gemma4_e2b_it_testb_replay_fisher_cuda as tb_mod  # noqa: E402
import run_exploratory_gemma4_e2b_it_testd_d0_curvature_cuda as d0_mod  # noqa: E402
import run_exploratory_gemma4_e2b_repair_pilot_cuda as gp_mod  # noqa: E402

REV_E2B_IT = g1_mod.REV_E2B_IT
START_LAYER = 15
KFAC_MC_SEED = 20262641
KFAC_MC_SAMPLES = 2

# Disjoint seeds locked by AUTHOR'S NOTE 2026-12-08 11:18 PT
SEED_GRAD_SUB = 20262850
SEED_VAL_SUB = 20262851
SEED_RAND_DIR = 20262852
MAX_PER_GROUP = 512

GAMMA_PRIMARY = 1e-4
GAMMA_SENSITIVITY: tuple[float, ...] = (1e-5, 1e-4, 1e-3)
FACTORED_B2IV_LAM = 0.01
EPS_PRIMARY = 0.05
EPS_CHECK = 0.02
EXPECTED_QUAD_RATIO = (EPS_PRIMARY / EPS_CHECK) ** 2  # 6.25 exact
LOCAL_REGIME_REL_TOL = 0.25  # +/- 25% -> [4.6875, 7.8125]

FIXED_9_HEADS: tuple[tuple[int, int], ...] = (
    (15, 1),
    (18, 7),
    (20, 3),
    (22, 3),
    (24, 3),
    (24, 7),
    (27, 7),
    (29, 1),
    (29, 5),
)
EXPECTED_SCOUTS: tuple[tuple[int, int], ...] = ((15, 3), (15, 2))
EXPECTED_SCOUT_RANKS: dict[str, int] = {"L15H3": 5, "L15H2": 6}
ALL_11_HEADS: tuple[tuple[int, int], ...] = (
    (15, 1),
    (15, 2),
    (15, 3),
    (18, 7),
    (20, 3),
    (22, 3),
    (24, 3),
    (24, 7),
    (27, 7),
    (29, 1),
    (29, 5),
)
ALL_7_LAYERS: tuple[int, ...] = (15, 18, 20, 22, 24, 27, 29)
BBF_LAYERS: tuple[int, ...] = (15, 18, 20, 22, 24)
BBF_HEADS: tuple[tuple[int, int], ...] = ((15, 1), (18, 7), (20, 3), (22, 3), (24, 3), (24, 7))
EXT_ONLY_LAYERS: tuple[int, ...] = (27, 29)
EXT_ONLY_HEADS: tuple[tuple[int, int], ...] = ((27, 7), (29, 1), (29, 5))

HEAD_SETS_B: dict[str, tuple[tuple[int, int], ...]] = {
    "SPEC4": ((24, 7), (24, 3), (20, 3), (18, 7)),
    "UNION6": ((24, 7), (24, 3), (15, 1), (27, 7), (29, 1), (29, 5)),
    "P2_CTRL4": ((24, 7), (24, 3), (20, 3), (22, 3)),
    "SPEC4_PLUS_L15H1": ((24, 7), (24, 3), (20, 3), (18, 7), (15, 1)),
    "SPEC4_SCOUT_L15H3": ((24, 7), (24, 3), (20, 3), (15, 3)),
    "SPEC4_SCOUT_L15H2": ((24, 7), (24, 3), (20, 3), (15, 2)),
    # Added per AUTHOR'S NOTE 2026-12-08 11:44 PT ITEM S AMENDMENT (before prereg commit)
    "SPEC4_PLUS_L29H1": ((24, 7), (24, 3), (20, 3), (18, 7), (29, 1)),
    "SPEC4_PLUS_L27H7": ((24, 7), (24, 3), (20, 3), (18, 7), (27, 7)),
}
ONE_STEP_SETS: tuple[str, ...] = ("SPEC4", "P2_CTRL4")

# Expected excluded family_tags in BROAD_9600 (logged & asserted so no tag is silently dropped)
EXPECTED_EXCLUDED_BROAD_TAGS: frozenset[str] = frozenset({
    "scope_V1_B",  # scope_V1:prose (protected X_struct family, not in WEAK-6)
    "cinc_A3",
    "cinc_B",
    "lk2_prose_ledger_nr",
    "lk2_prose_ledger_r",
    "lk2_python_assign_nr",
    "lk2_python_assign_r",
    "lk3_prose_ledger_nr",
    "lk3_prose_ledger_r",
    "lk3_python_assign_nr",
    "lk3_python_assign_r",
    "added:dict_lookup:A",
    "added:dict_lookup:B",
    "added:list_indexing:A",
    "added:list_indexing:B",
})

# BROAD_9600 training pool family_tag definitions (zero eval / X_struct / held-out alias_chain)
TABLE_TAGS: frozenset[str] = frozenset({
    "lk2_table_rows_nr",
    "lk2_table_rows_r",
    "lk3_table_rows_nr",
    "lk3_table_rows_r",
})
# Note: scope_V1_B is scope_V1:prose (protected X_struct family, NOT in WEAK-6!).
# WEAK-6 eval cells are kv_log_{nr,r}, scope_V1:py_nocmt, scope_V2:{prose,py_cmt,py_nocmt}.
WEAK6_TAGS: frozenset[str] = frozenset({
    "lk2_kv_log_nr",
    "lk2_kv_log_r",
    "lk3_kv_log_nr",
    "lk3_kv_log_r",
    "scope_V1_A",
    "scope_V2_A",
    "scope_V2_B",
})
BROAD_TAGS: frozenset[str] = frozenset({
    "added:func_arg_binding:A",
    "added:func_arg_binding:B",
    "added:entity_in_box:A",
    "added:entity_in_box:B",
})

EXPECTED_LABELFREE_6986D01_SHA = "28cfb7a17099ad15059dd1221e978cd01ca8a19d2bf60df9714f9279a04f8b1d"
EXPECTED_KFAC_P2_SHA = "bbf05227125e180afe0f5286fae3966293438fe35c39f339494e073f942f6cbb"
EXPECTED_KFAC_EXT_SHA = "93e324f126fcb9cb4b2b5a56b63c81f55176dd09aca75e54422af774d3910fab"
EXPECTED_CHAT50_FP32_SHA = "1e19f29f8bb208244218f0454eea84a9d0511b9b4326b2dd1ad7fe9ef34a64eb"
EXPECTED_TOP3_S101_SHA = "b9de102073cd1aa52837d6dd9dab7cf2981f6a63643fd2fcb13858b0cbc8fb41"
EXPECTED_TOP3_S101_FP32_KL = 7.41201968e-5
EXPECTED_WT2_FISH_SHA = "15d6303f6eb5744d8099368f89a1b7a5439c3dded75c8002a9833f139b1de024"
EXPECTED_CHAT_FISH_SHA = "1912eb84f48a2641dc2fc6bfafe4c0d320cd56782b50ee7af93a0e253200ec60"

VERBATIM_CAVEAT = (
    "Item S measures step-0 local geometry and single small steps. "
    "It points to heads and optimizer ideas; it does not show 500-step training behaviour."
)
VERBATIM_REFEREE_PREDS: dict[str, str] = {
    "S-P1": "S-P1: FISHER_RANK_MATCH holds.",
    "S-P2": "S-P2: KFAC_NULLSPACE_VALID holds.",
    "S-P3": (
        "S-P3 (low confidence): NULLSPACE_EFFICIENCY_GAIN does NOT hold on SPEC4 "
        "(projecting the task gradient into the bottom half keeps less than half of its loss drop)."
    ),
    "S-P4": "S-P4 (low confidence): TABLE_CROWDING_SEEN holds.",
}


def hname(lh: tuple[int, int]) -> str:
    return f"L{lh[0]}H{lh[1]}"


def default_v4_dir() -> Path:
    return SCRIPT_DIR.parent / "v4_reasoning_unlock"


def default_ck_root() -> Path:
    return Path.home() / "systemone/saved_livesync_ckpts"


def default_kfac_p2_path() -> Path:
    return default_ck_root() / "gemma4_e2b_it_item_p2_ctrl4_post19/shead_kfac_item_p2_L15_18_20_22_24.pt"


def default_kfac_ext_path() -> Path:
    return default_ck_root() / "gemma4_e2b_it_shead_arm/shead_kfac_ext_L15_18_20_21_24_27_29.pt"


def default_out_dir() -> Path:
    return default_ck_root() / "gemma4_e2b_it_item_s_nullspace"


def default_scout_kfac_path() -> Path:
    return default_out_dir() / "shead_kfac_item_s_L15_27_29_verified.pt"


def default_report_path() -> Path:
    return default_v4_dir() / "exploratory_gemma4_e2b_it_item_s_nullspace_report.json"


def select_l15_17_sliding_scouts(lf_rep: dict[str, Any]) -> list[dict[str, Any]]:
    """Select top 2 heads by label-free S_freq (6986d01) among SLIDING heads in L15..L17 excl. L15H1."""
    cands = [
        r
        for r in lf_rep["all_160_heads"]
        if 15 <= int(r["layer"]) <= 17
        and "sliding" in str(r["type"]).lower()
        and str(r["head"]) != "L15H1"
    ]
    cands.sort(key=lambda r: (-float(r["S_freq"]), int(r["layer"]), int(r["h"])))
    top2 = cands[:2]
    assert len(top2) == 2
    sel_tuples = tuple((int(r["layer"]), int(r["h"])) for r in top2)
    assert sel_tuples == EXPECTED_SCOUTS, f"Scout mismatch: {sel_tuples} != {EXPECTED_SCOUTS}"
    for r in top2:
        assert int(r["rank_S_freq"]) == EXPECTED_SCOUT_RANKS[str(r["head"])], r
    return [
        {
            "head": str(r["head"]),
            "layer": int(r["layer"]),
            "h": int(r["h"]),
            "type": str(r["type"]),
            "head_dim": int(r["head_dim"]),
            "S_freq": round(float(r["S_freq"]), 4),
            "rank_S_freq": int(r["rank_S_freq"]),
            "S_unif": round(float(r["S_unif"]), 4),
            "rank_S_unif": int(r["rank_S_unif"]),
            "S_real": round(float(r["S_real"]), 4),
            "rank_S_real": int(r["rank_S_real"]),
        }
        for r in top2
    ]


def split_broad_groups(
    broad_items: list[dict[str, Any]],
    seed_grad: int = SEED_GRAD_SUB,
    seed_val: int = SEED_VAL_SUB,
    max_per_group: int = MAX_PER_GROUP,
) -> tuple[dict[str, list[int]], dict[str, list[int]], dict[str, Any]]:
    """Deterministic disjoint grad/val split using strictly seeds 20262850 & 20262851.

    If a group has >= 2 * max_per_group (1,024) items: draw max_per_group (512) grad items
    with seed_grad, then max_per_group (512) disjoint val items with seed_val.
    If a group has < 1,024 items: split 50/50 (n//2 grad, n - n//2 val) disjointly.
    """
    assert TABLE_TAGS.isdisjoint(WEAK6_TAGS) and TABLE_TAGS.isdisjoint(BROAD_TAGS) and WEAK6_TAGS.isdisjoint(BROAD_TAGS)
    pools: dict[str, list[int]] = {"table": [], "weak6": [], "broad": []}
    excluded_tag_counts: Counter[str] = Counter()
    for idx, it in enumerate(broad_items):
        ft = str(it["family_tag"])
        if ft in TABLE_TAGS:
            pools["table"].append(idx)
        elif ft in WEAK6_TAGS:
            pools["weak6"].append(idx)
        elif ft in BROAD_TAGS:
            pools["broad"].append(idx)
        else:
            assert ft in EXPECTED_EXCLUDED_BROAD_TAGS, f"Unexpected family_tag in BROAD_9600: {ft!r}"
            excluded_tag_counts[ft] += 1

    rng_g = np.random.default_rng(seed_grad)
    rng_v = np.random.default_rng(seed_val)
    grad_idx: dict[str, list[int]] = {}
    val_idx: dict[str, list[int]] = {}
    meta: dict[str, Any] = {}

    for gname in ("table", "weak6", "broad"):
        arr = np.asarray(pools[gname], dtype=np.int64)
        n_tot = int(arr.size)
        assert n_tot > 0, gname
        if n_tot < 2 * max_per_group:
            n_g = n_tot // 2
            n_v = n_tot - n_g
            rule = "split_50_50_lt_1024"
        else:
            n_g = max_per_group
            n_v = max_per_group
            rule = "subsample_512_512_ge_1024"
        chosen_g = sorted(int(x) for x in rng_g.choice(arr, size=n_g, replace=False))
        g_set = set(chosen_g)
        rem = np.asarray([int(x) for x in pools[gname] if int(x) not in g_set], dtype=np.int64)
        assert rem.size >= n_v
        chosen_v = sorted(int(x) for x in rng_v.choice(rem, size=n_v, replace=False))
        assert len(set(chosen_g) & set(chosen_v)) == 0
        # Prompt-level uniqueness & grad/val disjointness (no duplicate prompt leakage!)
        pg = {str(broad_items[i]["prompt"]) for i in chosen_g}
        pv = {str(broad_items[i]["prompt"]) for i in chosen_v}
        assert len(pg & pv) == 0, f"Prompt leakage between grad and val in group {gname}: {len(pg & pv)}"
        grad_idx[gname] = chosen_g
        val_idx[gname] = chosen_v
        meta[gname] = {
            "pool_total": n_tot,
            "n_grad": len(chosen_g),
            "n_val": len(chosen_v),
            "rule": rule,
            "family_tags_pool": dict(sorted(Counter(str(broad_items[i]["family_tag"]) for i in pools[gname]).items())),
            "family_tags_grad": dict(sorted(Counter(str(broad_items[i]["family_tag"]) for i in chosen_g).items())),
            "family_tags_val": dict(sorted(Counter(str(broad_items[i]["family_tag"]) for i in chosen_v).items())),
            "grad_idx_sha256": hashlib.sha256(json.dumps(chosen_g).encode("utf-8")).hexdigest(),
            "val_idx_sha256": hashlib.sha256(json.dumps(chosen_v).encode("utf-8")).hexdigest(),
        }

    all_g = set(grad_idx["table"]) | set(grad_idx["weak6"]) | set(grad_idx["broad"])
    all_v = set(val_idx["table"]) | set(val_idx["weak6"]) | set(val_idx["broad"])
    assert len(all_g) == sum(len(v) for v in grad_idx.values())
    assert len(all_v) == sum(len(v) for v in val_idx.values())
    assert len(all_g & all_v) == 0
    meta["pooled_n_grad"] = len(all_g)
    meta["pooled_n_val"] = len(all_v)
    meta["excluded_family_tag_counts"] = dict(sorted(excluded_tag_counts.items()))
    meta["total_excluded"] = int(sum(excluded_tag_counts.values()))
    return grad_idx, val_idx, meta


def eigh_sym_clamped_f64(mat: np.ndarray) -> tuple[np.ndarray, np.ndarray, float, np.ndarray]:
    """Exact fp64 symmetric eigendecomposition returning (evals_clamped_ge0, evecs_cols, min_raw_eval, raw_evals)."""
    arr = np.asarray(mat, dtype=np.float64)
    assert np.isfinite(arr).all(), "Non-finite matrix passed to eigh_sym_clamped_f64!"
    m64 = 0.5 * (arr + arr.T)
    ev, Q = np.linalg.eigh(m64)
    min_raw = float(ev.min())
    ev_c = np.maximum(ev, 0.0)
    return ev_c, Q, min_raw, ev


def denom_grid(eg: np.ndarray, ea: np.ndarray, damping_key: str) -> np.ndarray:
    """Return [hd, 1536] positive eigenvalues of damped Kronecker curvature block."""
    if damping_key.startswith("kron_"):
        gamma = float(damping_key.split("_", 1)[1])
        return np.outer(eg, ea) + gamma
    if damping_key == "factored_b2iv_0.01":
        return np.outer(eg + FACTORED_B2IV_LAM, ea + FACTORED_B2IV_LAM)
    raise ValueError(f"Unknown damping_key: {damping_key}")


def bottom_frac_mask_1d(vals: np.ndarray, frac: float) -> tuple[np.ndarray, float, int]:
    """Deterministic exact bottom-k boolean mask where k = floor(frac * len(vals)).

    Tie-safe via stable ordering on ties (when vals has repeated cutoff value, keeps exactly k entries
    and reports n_tied_at_cutoff so callers can inspect zero-eigenvalue degeneracy).
    """
    flat = np.asarray(vals, dtype=np.float64).reshape(-1)
    assert np.isfinite(flat).all(), "Non-finite eigenvalues in bottom_frac_mask_1d!"
    d = int(flat.size)
    k_keep = int(math.floor(frac * d))
    assert 0 < k_keep < d, (frac, d, k_keep)
    # Use argpartition for O(D) exact k_keep smallest
    part = np.argpartition(flat, k_keep - 1)
    cutoff = float(flat[part[k_keep - 1]])
    strict_lt = flat < cutoff
    n_lt = int(strict_lt.sum())
    eq_idx = np.flatnonzero(flat == cutoff)
    n_need = k_keep - n_lt
    assert 0 <= n_need <= len(eq_idx)
    mask = strict_lt.copy()
    if n_need > 0:
        mask[eq_idx[:n_need]] = True
    assert int(mask.sum()) == k_keep
    return mask, cutoff, int(len(eq_idx))


def build_headset_bottom_masks(
    heads: tuple[tuple[int, int], ...],
    eig_G: dict[tuple[int, int], tuple[np.ndarray, np.ndarray]],
    eig_A: dict[int, tuple[np.ndarray, np.ndarray]],
    frac: float,
    mode: str,
) -> tuple[dict[tuple[int, int], np.ndarray], dict[str, Any]]:
    """Build bottom-frac eigenvalue masks (global pooled over head set OR per-head)."""
    assert mode in ("global", "per_head")
    masks: dict[tuple[int, int], np.ndarray] = {}
    if mode == "global":
        lams_list = [np.outer(eig_G[lh][0], eig_A[lh[0]][0]).reshape(-1) for lh in heads]
        pooled = np.concatenate(lams_list, axis=0)
        pmask, cutoff, n_tied = bottom_frac_mask_1d(pooled, frac)
        off = 0
        per_head_kept_frac: dict[str, float] = {}
        for lh in heads:
            hd = int(eig_G[lh][0].size)
            hs = int(eig_A[lh[0]][0].size)
            sz = hd * hs
            mh = pmask[off : off + sz].reshape(hd, hs)
            masks[lh] = mh
            per_head_kept_frac[hname(lh)] = round(float(mh.mean()), 6)
            off += sz
        assert off == pooled.size
        info = {
            "mode": "global",
            "target_frac": frac,
            "total_params": int(pooled.size),
            "n_kept": int(pmask.sum()),
            "exact_frac_kept": round(float(pmask.mean()), 8),
            "cutoff_lam": float(f"{cutoff:.6e}"),
            "n_tied_at_cutoff": n_tied,
            "n_zero_eigs": int((pooled == 0.0).sum()),
            "per_head_kept_frac": per_head_kept_frac,
        }
        return masks, info

    # per_head
    cutoffs: dict[str, float] = {}
    tied_counts: dict[str, int] = {}
    tot_p = 0
    tot_k = 0
    for lh in heads:
        lam = np.outer(eig_G[lh][0], eig_A[lh[0]][0])
        mh_1d, cut, n_tied = bottom_frac_mask_1d(lam.reshape(-1), frac)
        mh = mh_1d.reshape(lam.shape)
        masks[lh] = mh
        cutoffs[hname(lh)] = float(f"{cut:.6e}")
        tied_counts[hname(lh)] = n_tied
        tot_p += int(lam.size)
        tot_k += int(mh.sum())
    return masks, {
        "mode": "per_head",
        "target_frac": frac,
        "total_params": tot_p,
        "n_kept": tot_k,
        "exact_frac_kept": round(tot_k / float(tot_p), 8),
        "per_head_cutoffs": cutoffs,
        "per_head_n_tied_at_cutoff": tied_counts,
    }


def compute_cos_and_innovation(
    u_t: np.ndarray, u_w: np.ndarray, u_b: np.ndarray
) -> dict[str, Any]:
    """Exact fp64 cosines and orthogonal innovation of u_t vs span(u_w, u_b) in Euclidean coords of input."""
    nt = float(np.linalg.norm(u_t))
    nw = float(np.linalg.norm(u_w))
    nb = float(np.linalg.norm(u_b))
    assert nt > 0.0 and nw > 0.0 and nb > 0.0
    cos_tw = float(np.dot(u_t, u_w) / (nt * nw))
    cos_tb = float(np.dot(u_t, u_b) / (nt * nb))
    cos_wb = float(np.dot(u_w, u_b) / (nw * nb))

    # Build orthonormal basis of span(u_w, u_b) via twice-orthogonalized Gram-Schmidt on unit vectors
    e1 = u_w / nw
    v2 = u_b / nb
    v2_perp = v2 - float(np.dot(v2, e1)) * e1
    v2_perp = v2_perp - float(np.dot(v2_perp, e1)) * e1
    n2 = float(np.linalg.norm(v2_perp))
    proj = float(np.dot(u_t, e1)) * e1
    rank = 1
    if n2 > 1e-12:
        e2 = v2_perp / n2
        proj = proj + float(np.dot(u_t, e2)) * e2
        rank = 2
    resid = u_t - proj
    nr = float(np.linalg.norm(resid))
    innov_norm = float(np.clip(nr / nt, 0.0, 1.0))
    innov_sq = float(np.clip((nr * nr) / (nt * nt), 0.0, 1.0))
    return {
        "norm_table": float(f"{nt:.6e}"),
        "norm_weak6": float(f"{nw:.6e}"),
        "norm_broad": float(f"{nb:.6e}"),
        "cos_table_weak6": round(cos_tw, 6),
        "cos_table_broad": round(cos_tb, 6),
        "cos_weak6_broad": round(cos_wb, 6),
        "span_rank": rank,
        "innovation_norm_ratio": round(innov_norm, 6),
        "innovation_norm_ratio_unrounded": innov_norm,
        "innovation_energy_ratio_sq": round(innov_sq, 6),
        "innovation_energy_ratio_sq_unrounded": innov_sq,
        "r2_explained_by_span": round(1.0 - innov_sq, 6),
    }


def scale_dict_to_l2(d_map: dict[tuple[int, int], np.ndarray], target_l2: float) -> tuple[dict[tuple[int, int], np.ndarray], float]:
    """Scale dict of per-head fp64 arrays so total Frobenius L2 across heads equals target_l2."""
    raw_sq = sum(float(np.sum(v * v)) for v in d_map.values())
    raw_norm = math.sqrt(raw_sq)
    assert raw_norm > 0.0, "Zero direction norm cannot be scaled!"
    fac = float(target_l2) / raw_norm
    scaled = {lh: (v * fac) for lh, v in d_map.items()}
    chk = math.sqrt(sum(float(np.sum(v * v)) for v in scaled.values()))
    assert abs(chk - abs(target_l2)) <= 1e-11 * max(1.0, abs(target_l2)), (chk, target_l2)
    return scaled, raw_norm


def classify_item_s_labels(
    whitened_table_1e4: dict[str, float],
    spec4_eps05: dict[str, dict[str, Any]],
    innov_spec4_1e4: float,
    innov_union6_1e4: float,
    innov_sq_spec4_1e4: float,
    innov_sq_union6_1e4: float,
) -> dict[str, Any]:
    """Exact 11:18 PT Item S labels (eps = 0.05, primary gamma = 1e-4, SPEC4)."""
    w_l18 = float(whitened_table_1e4["L18H7"])
    w_l15 = float(whitened_table_1e4["L15H1"])
    w_l22 = float(whitened_table_1e4["L22H3"])
    assert w_l22 > 0.0
    r_18_22 = w_l18 / w_l22
    r_15_22 = w_l15 / w_l22
    frm = bool(r_18_22 >= 2.0 and r_15_22 >= 2.0)

    kl_rand = float(spec4_eps05["RAND"]["fp32_chat50_kl_unrounded"])
    kl_n50r = float(spec4_eps05["NULL50_RAND"]["fp32_chat50_kl_unrounded"])
    assert kl_rand > 0.0
    knv_ratio = kl_n50r / kl_rand
    knv = bool(knv_ratio <= 0.5)

    kl_raw = float(spec4_eps05["RAW"]["fp32_chat50_kl_unrounded"])
    kl_n50 = float(spec4_eps05["NULL50"]["fp32_chat50_kl_unrounded"])
    ld_raw = float(spec4_eps05["RAW"]["val_loss_drop_pooled_unrounded"])
    ld_n50 = float(spec4_eps05["NULL50"]["val_loss_drop_pooled_unrounded"])
    assert kl_raw > 0.0
    kl_ratio_task = kl_n50 / kl_raw
    ld_ratio_task = (ld_n50 / ld_raw) if ld_raw > 0.0 else None
    neg = bool((kl_ratio_task <= 0.5) and (ld_raw > 0.0) and (ld_n50 >= 0.5 * ld_raw))

    crowd_gap = float(innov_union6_1e4 - innov_spec4_1e4)
    tcs = bool(crowd_gap >= 0.05)
    crowd_gap_sq = float(innov_sq_union6_1e4 - innov_sq_spec4_1e4)

    active: list[str] = []
    if frm:
        active.append("FISHER_RANK_MATCH")
    if knv:
        active.append("KFAC_NULLSPACE_VALID")
    if neg:
        active.append("NULLSPACE_EFFICIENCY_GAIN")
    if tcs:
        active.append("TABLE_CROWDING_SEEN")

    return {
        "active_labels": active,
        "FISHER_RANK_MATCH": {
            "triggered": frm,
            "note": "consistency check; 6986d01 already ranks L18H7 above L22H3",
            "L18H7_over_L22H3": round(r_18_22, 6),
            "L15H1_over_L22H3": round(r_15_22, 6),
            "bar_both_ge": 2.0,
        },
        "KFAC_NULLSPACE_VALID": {
            "triggered": knv,
            "NULL50_RAND_over_RAND_kl": round(knv_ratio, 6),
            "NULL50_RAND_kl": float(f"{kl_n50r:.8e}"),
            "RAND_kl": float(f"{kl_rand:.8e}"),
            "bar_le": 0.5,
        },
        "NULLSPACE_EFFICIENCY_GAIN": {
            "triggered": neg,
            "NULL50_over_RAW_kl": round(kl_ratio_task, 6),
            "NULL50_over_RAW_loss_drop": None if ld_ratio_task is None else round(ld_ratio_task, 6),
            "RAW_val_loss_drop_pooled": round(ld_raw, 6),
            "NULL50_val_loss_drop_pooled": round(ld_n50, 6),
            "kl_le_0p5_raw": bool(kl_ratio_task <= 0.5),
            "loss_drop_ge_0p5_raw": bool(ld_raw > 0.0 and ld_n50 >= 0.5 * ld_raw),
        },
        "TABLE_CROWDING_SEEN": {
            "triggered": tcs,
            "status_str": "TABLE_CROWDING_SEEN" if tcs else "DESCRIPTIVE_BELOW_0P05",
            "SPEC4_innov_norm_ratio": round(innov_spec4_1e4, 6),
            "UNION6_innov_norm_ratio": round(innov_union6_1e4, 6),
            "diff_UNION6_minus_SPEC4": round(crowd_gap, 6),
            "bar_ge": 0.05,
            "companion_energy_sq_SPEC4": round(innov_sq_spec4_1e4, 6),
            "companion_energy_sq_UNION6": round(innov_sq_union6_1e4, 6),
            "companion_energy_sq_diff": round(crowd_gap_sq, 6),
            "companion_energy_sq_ge_0p05": bool(crowd_gap_sq >= 0.05),
        },
    }


def score_referee_item_s(labels: dict[str, Any]) -> dict[str, Any]:
    """Score verbatim blind 11:18 PT referee predictions S-P1..S-P4."""
    p1 = bool(labels["FISHER_RANK_MATCH"]["triggered"])
    p2 = bool(labels["KFAC_NULLSPACE_VALID"]["triggered"])
    neg_info = labels["NULLSPACE_EFFICIENCY_GAIN"]
    p3 = bool(not neg_info["triggered"])
    p3_reason_lt_half_drop = bool(not neg_info["loss_drop_ge_0p5_raw"])
    p4 = bool(labels["TABLE_CROWDING_SEEN"]["triggered"])

    checks = {
        "S_P1_FISHER_RANK_MATCH": {
            "verbatim": VERBATIM_REFEREE_PREDS["S-P1"],
            "match": p1,
            "observed": p1,
            "ratios": {
                "L18H7_over_L22H3": labels["FISHER_RANK_MATCH"]["L18H7_over_L22H3"],
                "L15H1_over_L22H3": labels["FISHER_RANK_MATCH"]["L15H1_over_L22H3"],
            },
        },
        "S_P2_KFAC_NULLSPACE_VALID": {
            "verbatim": VERBATIM_REFEREE_PREDS["S-P2"],
            "match": p2,
            "observed": p2,
            "kl_ratio": labels["KFAC_NULLSPACE_VALID"]["NULL50_RAND_over_RAND_kl"],
        },
        "S_P3_no_NULLSPACE_EFFICIENCY_GAIN_low_conf": {
            "verbatim": VERBATIM_REFEREE_PREDS["S-P3"],
            "confidence": "low",
            "match": p3,
            "NULLSPACE_EFFICIENCY_GAIN_triggered": bool(neg_info["triggered"]),
            "parenthetical_loss_drop_lt_half_raw": p3_reason_lt_half_drop,
            "kl_ratio": neg_info["NULL50_over_RAW_kl"],
            "loss_drop_ratio": neg_info["NULL50_over_RAW_loss_drop"],
        },
        "S_P4_TABLE_CROWDING_SEEN_low_conf": {
            "verbatim": VERBATIM_REFEREE_PREDS["S-P4"],
            "confidence": "low",
            "match": p4,
            "observed": p4,
            "diff_UNION6_minus_SPEC4": labels["TABLE_CROWDING_SEEN"]["diff_UNION6_minus_SPEC4"],
        },
    }
    nm = sum(int(v["match"]) for v in checks.values())
    return {
        "status": "BLIND_BEFORE_PREREG_AND_RUN",
        "authority": "AUTHOR'S NOTE 2026-12-08 11:18 PT Item S",
        "n_matched": nm,
        "n_total": 4,
        "overall_match": nm == 4,
        "checks": checks,
    }


def mode_self_test() -> None:
    import torch
    from transformers import AutoTokenizer

    # 1. Seed disjointness (all <= 20262820 used/reserved elsewhere)
    assert SEED_GRAD_SUB == 20262850 and SEED_VAL_SUB == 20262851 and SEED_RAND_DIR == 20262852
    assert len({SEED_GRAD_SUB, SEED_VAL_SUB, SEED_RAND_DIR}) == 3

    # 2. Pinned upstream files & K-FAC parity check (bbf05227 vs 93e324f1 exact 0.0!)
    v4 = default_v4_dir()
    lf_p = v4 / "exploratory_gemma4_e2b_it_shead_labelfree_report.json"
    c50_p = v4 / "exploratory_gemma4_e2b_it_chat50_fp32_report.json"
    t3_p = default_ck_root() / "gemma4_e2b_it_shead_arm/delta_S_HEAD_TOP3_s101.pt"
    assert old_s2.sha256_file(lf_p) == EXPECTED_LABELFREE_6986D01_SHA
    assert old_s2.sha256_file(c50_p) == EXPECTED_CHAT50_FP32_SHA
    assert old_s2.sha256_file(t3_p) == EXPECTED_TOP3_S101_SHA
    assert old_s2.sha256_file(default_kfac_p2_path()) == EXPECTED_KFAC_P2_SHA
    assert old_s2.sha256_file(default_kfac_ext_path()) == EXPECTED_KFAC_EXT_SHA

    lf_rep = json.loads(lf_p.read_text(encoding="utf-8"))
    scouts = select_l15_17_sliding_scouts(lf_rep)
    assert [s["head"] for s in scouts] == ["L15H3", "L15H2"]

    dp = torch.load(default_kfac_p2_path(), map_location="cpu", weights_only=True)
    de = torch.load(default_kfac_ext_path(), map_location="cpu", weights_only=True)
    for k in sorted(set(dp["A_all"]) & set(de["A_all"])):
        rel = float((dp["A_all"][k].double() - de["A_all"][k].double()).norm() / dp["A_all"][k].double().norm())
        assert rel == 0.0, (k, rel)
    for k in sorted(set(dp["G_all"]) & set(de["G_all"])):
        rel = float((dp["G_all"][k].double() - de["G_all"][k].double()).norm() / dp["G_all"][k].double().norm())
        assert rel == 0.0, (k, rel)
    del dp, de

    # 3. Verify Kronecker eigendecomposition math, orthogonal innovation, bottom mask & label/referee checks
    rng_m = np.random.default_rng(777)
    Ag = rng_m.standard_normal((8, 6)); G_m = Ag.T @ Ag / 8.0
    Aa = rng_m.standard_normal((10, 7)); A_m = Aa.T @ Aa / 10.0
    eg, Qg, _, _ = eigh_sym_clamped_f64(G_m)
    ea, Qa, _, _ = eigh_sym_clamped_f64(A_m)
    X_m = rng_m.standard_normal((6, 7))
    M_m = Qg.T @ X_m @ Qa
    # Check 0.5 * Tr(X^T G X A) == 0.5 * sum(lam_ij * M_ij^2) == tb_mod.fisher_quad_penalty
    q_eig = 0.5 * float(np.sum(np.outer(eg, ea) * (M_m * M_m)))
    q_tb = float(tb_mod.fisher_quad_penalty(torch.from_numpy(X_m), torch.from_numpy(G_m), torch.from_numpy(A_m)).item())
    assert abs(q_eig - q_tb) / max(abs(q_tb), 1e-12) < 1e-12, (q_eig, q_tb)
    # Check unfactored damped inverse (kron_lam1e4) against explicit Kronecker matrix
    F_full = np.kron(G_m, A_m)
    nat_eig = Qg @ (M_m / (np.outer(eg, ea) + 1e-4)) @ Qa.T
    nat_ex = np.linalg.solve(F_full + 1e-4 * np.eye(42), X_m.reshape(-1)).reshape(6, 7)
    assert np.allclose(nat_eig, nat_ex, rtol=1e-10, atol=1e-12)
    # Check factored B2(iv) against explicit (G + 0.01 I) (x) (A + 0.01 I)
    b2_eig = Qg @ (M_m / denom_grid(eg, ea, "factored_b2iv_0.01")) @ Qa.T
    b2_ex = np.linalg.solve(np.kron(G_m + 0.01 * np.eye(6), A_m + 0.01 * np.eye(7)), X_m.reshape(-1)).reshape(6, 7)
    assert np.allclose(b2_eig, b2_ex, rtol=1e-10, atol=1e-12)
    # Check bottom_frac_mask_1d with ties
    m_tie, cut_t, nt = bottom_frac_mask_1d(np.array([0.0, 0.0, 0.0, 1.0, 2.0, 3.0]), 0.5)
    assert int(m_tie.sum()) == 3 and cut_t == 0.0 and nt == 3
    # Check orthogonal innovation geometry
    ci = compute_cos_and_innovation(np.array([3.0, 4.0, 0.0]), np.array([1.0, 0.0, 0.0]), np.array([2.0, 0.0, 0.0]))
    assert ci["span_rank"] == 1 and abs(ci["innovation_norm_ratio_unrounded"] - 0.8) < 1e-12
    # Check first-order NULL50 loss-drop ratio identity: <g, P g / ||P g||> / ||g|| == sqrt(||P g||^2 / ||g||^2)
    g_v = rng_m.standard_normal(100)
    pm = np.zeros(100, dtype=bool); pm[:50] = True
    gp = np.where(pm, g_v, 0.0)
    ratio_1st = (np.dot(g_v, gp) / np.linalg.norm(gp)) / np.linalg.norm(g_v)
    assert abs(ratio_1st - math.sqrt(np.sum(gp * gp) / np.sum(g_v * g_v))) < 1e-14

    # 4. Labels & referee unit checks
    mock_spec4 = {
        "RAND": {"fp32_chat50_kl_unrounded": 1.0e-5},
        "NULL50_RAND": {"fp32_chat50_kl_unrounded": 0.3e-5},
        "RAW": {"fp32_chat50_kl_unrounded": 2.0e-5, "val_loss_drop_pooled_unrounded": 0.10},
        "NULL50": {"fp32_chat50_kl_unrounded": 0.4e-5, "val_loss_drop_pooled_unrounded": 0.04},
    }
    lb = classify_item_s_labels({"L18H7": 4.0, "L15H1": 3.0, "L22H3": 1.0}, mock_spec4, 0.40, 0.50, 0.16, 0.25)
    assert score_referee_item_s(lb)["n_matched"] == 4
    mock_spec4_gain = dict(mock_spec4, NULL50={"fp32_chat50_kl_unrounded": 0.4e-5, "val_loss_drop_pooled_unrounded": 0.06})
    lb2 = classify_item_s_labels({"L18H7": 1.9, "L15H1": 3.0, "L22H3": 1.0}, mock_spec4_gain, 0.48, 0.50, 0.23, 0.25)
    assert score_referee_item_s(lb2)["n_matched"] == 1  # only S-P2 hits
    mock_spec4_neg_raw = dict(mock_spec4, RAW={"fp32_chat50_kl_unrounded": 2.0e-5, "val_loss_drop_pooled_unrounded": -0.05}, NULL50={"fp32_chat50_kl_unrounded": 0.4e-5, "val_loss_drop_pooled_unrounded": -0.01})
    assert classify_item_s_labels({"L18H7": 4.0, "L15H1": 3.0, "L22H3": 1.0}, mock_spec4_neg_raw, 0.40, 0.50, 0.16, 0.25)["NULLSPACE_EFFICIENCY_GAIN"]["triggered"] is False
    assert len(HEAD_SETS_B) == 8 and "SPEC4_PLUS_L29H1" in HEAD_SETS_B and "SPEC4_PLUS_L27H7" in HEAD_SETS_B

    # 5. Live BROAD_9600 split & zero-overlap audit (no eval / fab:B eval / X_struct / alias_chain!)
    snap_it = Path.home() / ".cache/huggingface/hub/models--google--gemma-4-E2B-it/snapshots" / REV_E2B_IT
    gtok = AutoTokenizer.from_pretrained(str(snap_it), local_files_only=True)
    qtok = AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B-Base", local_files_only=True)
    records, slice_indices, _, _ = g2s1_mod.build_g1_eval_records(gtok)
    assert "c2:func_arg_binding:B" in slice_indices and "c2:alias_chain:A" in slice_indices and "c2:alias_chain:B" in slice_indices
    raw_prompts = [gtok.decode(r["ids_raw"][1:], skip_special_tokens=False) for r in records]
    eval_tok_set = {tuple(r["ids_raw"]) for r in records} | {tuple(r["ids_pri"]) for r in records}
    mix = v0935.build_training_mixes(qtok, gtok, raw_prompts)
    bi = mix["broad_items"]
    g_ix, v_ix, smeta = split_broad_groups(bi)
    xs_ids, xs_tags, _ = tb_mod.build_fresh_xstruct_nontest(gtok, set(raw_prompts))
    assert len(set(xs_tags)) == 14 and len(xs_ids) == 1120
    eval_set = set(raw_prompts)
    xs_set = {tuple(x) for x in xs_ids}
    xs_str_set = {gtok.decode(x[1:] if (x and x[0] == gtok.bos_token_id) else x, skip_special_tokens=False) for x in xs_ids}
    for gn in ("table", "weak6", "broad"):
        for i in g_ix[gn] + v_ix[gn]:
            assert "alias_chain" not in str(bi[i]["family_tag"]).lower()
            pr = str(bi[i]["prompt"])
            tid_t = tuple(mix["broad_ids"][i])
            assert pr not in eval_set and pr not in xs_str_set
            assert tid_t not in eval_tok_set and tid_t not in xs_set

    with tempfile.TemporaryDirectory() as td:
        tp = Path(td) / "s.json"
        old_s2.atomic_write_json(tp, {"ok": True, "scouts": scouts, "smeta": smeta})
        assert json.loads(tp.read_text(encoding="utf-8"))["ok"] is True
        ptp = Path(td) / "s.pt"
        old_s2.atomic_torch_save(ptp, {"x": torch.zeros(2)})
        assert int(torch.load(ptp, map_location="cpu", weights_only=True)["x"].numel()) == 2

    print(
        f"SELF_TEST_OK: Item S | scouts={[s['head'] + '(#' + str(s['rank_S_freq']) + ')' for s in scouts]} | "
        f"bbf05227==93e324f1 max_rel=0.0 | Kronecker/B2iv/Taylor exact | "
        f"splits table={smeta['table']['n_grad']}/{smeta['table']['n_val']} "
        f"weak6={smeta['weak6']['n_grad']}/{smeta['weak6']['n_val']} "
        f"broad={smeta['broad']['n_grad']}/{smeta['broad']['n_val']} (0 eval/X_struct/alias_chain overlap)."
    )


def _eval_val_loss_fp32_tail(
    layers_f32: Any,
    norm_f32: Any,
    W_f32: Any,
    lm_ref: Any,
    softcap: float,
    val_cache: dict[str, Any],
    val_ans_t: Any,
    group_slices: dict[str, tuple[int, int]],
    dev: Any,
    batch_size: int = 32,
) -> dict[str, float]:
    """Exact fp32 single-token full-vocab CE loss on all validation items, split by group."""
    import torch
    import torch.nn.functional as F

    n = int(val_ans_t.numel())
    losses = np.empty(n, dtype=np.float64)
    with torch.inference_mode():
        for st in range(0, n, batch_size):
            ed = min(n, st + batch_size)
            idxs = list(range(st, ed))
            h = d0_mod.replay_single_tok_fp32_tail(layers_f32, norm_f32, lm_ref, val_cache, idxs, START_LAYER, dev)
            logits = h @ W_f32.t()
            if softcap > 0.0:
                logits = float(softcap) * torch.tanh(logits / float(softcap))
            lv = F.cross_entropy(logits, val_ans_t[st:ed], reduction="none")
            losses[st:ed] = lv.detach().cpu().to(torch.float64).numpy()
            del h, logits, lv
    assert np.isfinite(losses).all(), "Non-finite validation loss!"
    out = {gn: float(losses[s:e].mean()) for gn, (s, e) in group_slices.items()}
    out["pooled"] = float(losses.mean())
    out["equal_group_mean"] = float((out["table"] + out["weak6"] + out["broad"]) / 3.0)
    return out


def _clone_cache_for_autograd(cache: dict[str, Any]) -> dict[str, Any]:
    """Recursively & lazily clone any inference-mode tensors so autograd backward is safe without doubling RAM."""
    import torch

    def _clone_obj(v: Any) -> Any:
        if isinstance(v, torch.Tensor):
            return v.detach().clone() if v.is_inference() else v
        if isinstance(v, dict):
            return {k: _clone_obj(x) for k, x in v.items()}
        if isinstance(v, list):
            return [_clone_obj(x) for x in v]
        if isinstance(v, tuple):
            return tuple(_clone_obj(x) for x in v)
        return v

    return {k: _clone_obj(v) for k, v in cache.items()}


def _compute_group_grads_fp32_tail(
    layers_f32: Any,
    norm_f32: Any,
    W_f32: Any,
    lm_ref: Any,
    softcap: float,
    grad_cache: dict[str, Any],
    grad_ans_t: Any,
    slice_range: tuple[int, int],
    dev: Any,
    batch_size: int = 16,
    expected_head_dims: dict[tuple[int, int], int] | None = None,
) -> tuple[dict[tuple[int, int], np.ndarray], float]:
    """Exact IEEE fp32 step-0 mean CE gradient w.r.t. Q rows for all 11 heads (CPU fp64 accumulation).

    Note: replay_single_tok_fp32_tail runs T_q = 1 (final token only) against frozen cached L13/L14 KVs,
    so activation VRAM per layer is tiny (~tens of MB at batch_size=16).
    """
    import torch
    import torch.nn.functional as F

    s0, s1 = slice_range
    n_grp = s1 - s0
    assert n_grp > 0
    assert not W_f32.requires_grad, "W_f32 must be frozen!"
    for p in layers_f32.parameters():
        p.requires_grad_(False)
    for p in norm_f32.parameters():
        p.requires_grad_(False)
    q_params: dict[int, Any] = {}
    for li in ALL_7_LAYERS:
        qp = layers_f32[li - START_LAYER].self_attn.q_proj.weight
        assert not qp.is_inference(), f"Layer {li} q_proj weight is an inference tensor!"
        qp.requires_grad_(True)
        qp.grad = None
        q_params[li] = qp

    acc_grads: dict[tuple[int, int], np.ndarray] = {}
    for li, hi in ALL_11_HEADS:
        hd = int(layers_f32[li - START_LAYER].self_attn.head_dim)
        if expected_head_dims is not None:
            assert hd == expected_head_dims[(li, hi)], (li, hi, hd, expected_head_dims[(li, hi)])
        hs = int(q_params[li].shape[1])
        assert hs == 1536, (li, hs)
        acc_grads[(li, hi)] = np.zeros((hd, hs), dtype=np.float64)

    tot_loss = 0.0
    for st in range(s0, s1, batch_size):
        ed = min(s1, st + batch_size)
        idxs = list(range(st, ed))
        for qp in q_params.values():
            qp.grad = None
        with torch.enable_grad():
            h = d0_mod.replay_single_tok_fp32_tail(layers_f32, norm_f32, lm_ref, grad_cache, idxs, START_LAYER, dev)
            logits = h @ W_f32.t()
            if softcap > 0.0:
                logits = float(softcap) * torch.tanh(logits / float(softcap))
            loss_sum = F.cross_entropy(logits, grad_ans_t[st:ed], reduction="sum")
            tot_loss += float(loss_sum.detach().item())
            loss_sum.backward()
        for li, hi in ALL_11_HEADS:
            hd = int(layers_f32[li - START_LAYER].self_attn.head_dim)
            gf = q_params[li].grad
            assert gf is not None
            acc_grads[(li, hi)] += gf[hi * hd : (hi + 1) * hd, :].detach().cpu().to(torch.float64).numpy()
        del h, logits, loss_sum

    grads: dict[tuple[int, int], np.ndarray] = {}
    for lh in ALL_11_HEADS:
        gh = acc_grads[lh] / float(n_grp)
        assert np.isfinite(gh).all(), lh
        grads[lh] = gh

    for qp in q_params.values():
        qp.grad = None
        qp.requires_grad_(False)
    return grads, tot_loss / float(n_grp)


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

    # Verify frozen upstream artifacts
    lf_p = v4 / "exploratory_gemma4_e2b_it_shead_labelfree_report.json"
    c50_p = v4 / "exploratory_gemma4_e2b_it_chat50_fp32_report.json"
    t3_p = default_ck_root() / "gemma4_e2b_it_shead_arm/delta_S_HEAD_TOP3_s101.pt"
    p2_kp = default_kfac_p2_path()
    ext_kp = default_kfac_ext_path()
    chat50_p = v0935.default_chat50_path()
    assert old_s2.sha256_file(lf_p) == EXPECTED_LABELFREE_6986D01_SHA
    assert old_s2.sha256_file(c50_p) == EXPECTED_CHAT50_FP32_SHA
    assert old_s2.sha256_file(t3_p) == EXPECTED_TOP3_S101_SHA
    assert old_s2.sha256_file(p2_kp) == EXPECTED_KFAC_P2_SHA
    assert old_s2.sha256_file(ext_kp) == EXPECTED_KFAC_EXT_SHA
    assert old_s2.sha256_file(chat50_p) == v0935.EXPECTED_CHAT50_SHA

    lf_rep = json.loads(lf_p.read_text(encoding="utf-8"))
    scouts_info = select_l15_17_sliding_scouts(lf_rep)
    print(f"[SCOUTS] Top-2 L15..17 sliding by S_freq (6986d01, excl. L15H1): {[s['head'] for s in scouts_info]}", flush=True)

    # Load tokenizers & build deterministic BROAD_9600 split + 14-cell X_struct + chat50 + fisher pools
    snap_it = Path.home() / ".cache/huggingface/hub/models--google--gemma-4-E2B-it/snapshots" / REV_E2B_IT
    gtok = AutoTokenizer.from_pretrained(str(snap_it), local_files_only=True)
    qtok = AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B-Base", local_files_only=True)
    assert g1_mod.format_spec_hashes() == g2s1_mod.EXPECTED_SPEC_HASHES

    records, slice_indices, _, _ = g2s1_mod.build_g1_eval_records(gtok)
    assert "c2:func_arg_binding:B" in slice_indices and "c2:alias_chain:A" in slice_indices and "c2:alias_chain:B" in slice_indices
    raw_prompts = [gtok.decode(r["ids_raw"][1:], skip_special_tokens=False) for r in records]
    eval_tok_set = {tuple(r["ids_raw"]) for r in records} | {tuple(r["ids_pri"]) for r in records}
    mix = v0935.build_training_mixes(qtok, gtok, raw_prompts)
    broad_items = mix["broad_items"]
    broad_ids = mix["broad_ids"]
    broad_ans = [int(x) for x in mix["broad_ans"]]
    assert len(broad_items) == 9600 and len(broad_ids) == 9600 and len(broad_ans) == 9600
    broad_ids_sha = v0935.sha256_id_lists(broad_ids)

    grad_idx, val_idx, split_meta = split_broad_groups(broad_items)
    xs_ids, xs_tags, _ = tb_mod.build_fresh_xstruct_nontest(gtok, set(raw_prompts))
    assert len(set(xs_tags)) == 14 and len(xs_ids) == 1120
    eval_set = set(raw_prompts)
    xs_set = {tuple(x) for x in xs_ids}
    xs_str_set = {gtok.decode(x[1:] if (x and x[0] == gtok.bos_token_id) else x, skip_special_tokens=False) for x in xs_ids}
    for gn in ("table", "weak6", "broad"):
        for i in grad_idx[gn] + val_idx[gn]:
            assert "alias_chain" not in str(broad_items[i]["family_tag"]).lower()
            pr = str(broad_items[i]["prompt"])
            tid_t = tuple(broad_ids[i])
            assert pr not in eval_set and pr not in xs_str_set
            assert tid_t not in eval_tok_set and tid_t not in xs_set
    del eval_set, eval_tok_set, xs_set, xs_str_set, slice_indices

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
    del qtok, records, raw_prompts

    # Assemble flat grad & val token-ID lists ordered by (table, weak6, broad)
    grad_flat_ids: list[list[int]] = []
    grad_flat_ans: list[int] = []
    grad_slices: dict[str, tuple[int, int]] = {}
    val_flat_ids: list[list[int]] = []
    val_flat_ans: list[int] = []
    val_slices: dict[str, tuple[int, int]] = {}
    for gn in ("table", "weak6", "broad"):
        gs = len(grad_flat_ids)
        for i in grad_idx[gn]:
            grad_flat_ids.append(broad_ids[i])
            grad_flat_ans.append(broad_ans[i])
        grad_slices[gn] = (gs, len(grad_flat_ids))
        vs = len(val_flat_ids)
        for i in val_idx[gn]:
            val_flat_ids.append(broad_ids[i])
            val_flat_ans.append(broad_ans[i])
        val_slices[gn] = (vs, len(val_flat_ids))
    del mix, broad_items, broad_ids, broad_ans

    # Load SINGLE untouched GPU model
    print(f"[MODEL] Loading untouched google/gemma-4-E2B-it@{REV_E2B_IT[:12]} (TF32=False, 0 training)...", flush=True)
    model, lm, layers, _norm, lm_head, softcap = gc_mod.load_base_model(snap_it, "gemma4")
    for p in model.parameters():
        p.requires_grad_(False)
    model.eval()
    gp_mod.set_gemma_attn_impl(model, "sdpa")
    assert getattr(lm_head, "bias", None) is None
    dev = lm_head.weight.device
    W_lm = lm_head.weight.detach()
    sc_val = float(softcap)
    assert abs(sc_val - 30.0) < 1e-6

    # 1. Load bbf05227 (L15, 18, 20, 22, 24) + 93e324f1 (L27, 29), assert exact 0.0 overlap,
    #    and compute fresh L15, L27, L29 under exact seed 20262641 (M=2, all 14 X_struct) to get G[15:2], G[15:3]!
    ck_p2 = torch.load(p2_kp, map_location="cpu", weights_only=True)
    ck_ext = torch.load(ext_kp, map_location="cpu", weights_only=True)
    ext_meta = json.loads(str(ck_ext["meta_json"]))
    A_map: dict[int, np.ndarray] = {li: ck_p2["A_all"][str(li)].double().numpy() for li in BBF_LAYERS}
    G_map: dict[tuple[int, int], np.ndarray] = {lh: ck_p2["G_all"][f"{lh[0]}:{lh[1]}"].double().numpy() for lh in BBF_HEADS}
    rel_p2_vs_ext: dict[str, float] = {}
    for li in (15, 18, 20, 24):
        va = ck_ext["A_all"][str(li)].double().numpy()
        r = float(np.linalg.norm(A_map[li] - va) / np.linalg.norm(va))
        assert r == 0.0, (li, r)
        rel_p2_vs_ext[f"A_L{li}"] = r
    for lh in ((15, 1), (18, 7), (20, 3), (24, 3), (24, 7)):
        vg = ck_ext["G_all"][f"{lh[0]}:{lh[1]}"].double().numpy()
        r = float(np.linalg.norm(G_map[lh] - vg) / np.linalg.norm(vg))
        assert r == 0.0, (lh, r)
        rel_p2_vs_ext[f"G_{hname(lh)}"] = r

    scout_kp = default_scout_kfac_path()
    tf0 = time.time()
    print("[K-FAC] Collecting fresh L15, L27, L29 (seed=20262641, M=2, all 14 X_struct) for scouts L15H3, L15H2 + parity...", flush=True)
    cf_tks, _, cf_cuts = s0_mod.batch_greedy_with_cutoff(model, gtok, cf_prompts, tb_mod.CHAT_FISHER_MAX_NEW, 32, dev)
    assert list(cf_cuts) == list(ext_meta["chat_cuts"]), "chat_cuts diverged vs 93e324f1!"
    cf_full = [p + r for p, r in zip(cf_prompts, cf_tks)]
    cf_plens = [len(p) for p in cf_prompts]
    del cf_tks

    gp_mod.set_gemma_attn_impl(model, "eager")
    c15_x = tb_mod.cache_single_token_prefix(lm, xs_ids, START_LAYER, dev, batch_size=64)
    b15_w = tb_mod.cache_full_seq_prefix(lm, wt_fish, START_LAYER, dev, batch_size=8)
    b15_c = tb_mod.cache_full_seq_prefix(lm, cf_full, START_LAYER, dev, batch_size=8)
    A_new, G_new, fm_new = tb_mod.accumulate_true_fisher_kfac(
        lm, W_lm, sc_val, START_LAYER, [15, 27, 29], b15_w, b15_c, cf_plens, c15_x,
        mc_samples=KFAC_MC_SAMPLES, seed=KFAC_MC_SEED, dev=dev,
    )
    del c15_x, b15_w, b15_c, cf_full, wt_fish, cf_prompts, xs_ids
    assert int(fm_new["n_pos_A"]) == 3168 and int(fm_new["n_guard_used"]) == 1120, fm_new
    rel_fresh: dict[str, float] = {}
    for li in (15, 27, 29):
        ref_a = (A_map[15] if li == 15 else ck_ext["A_all"][str(li)].double().numpy())
        got_a = A_new[li].float().cpu().double().numpy()
        r = float(np.linalg.norm(got_a - ref_a) / np.linalg.norm(ref_a))
        assert r == 0.0, f"Fresh K-FAC A[L{li}] mismatch: rel={r}"
        rel_fresh[f"A_L{li}"] = r
    for lh in ((15, 1), (27, 7), (29, 1), (29, 5)):
        ref_g = (G_map[(15, 1)] if lh == (15, 1) else ck_ext["G_all"][f"{lh[0]}:{lh[1]}"].double().numpy())
        got_g = G_new[lh].float().cpu().double().numpy()
        r = float(np.linalg.norm(got_g - ref_g) / np.linalg.norm(ref_g))
        assert r == 0.0, f"Fresh K-FAC G[{hname(lh)}] mismatch: rel={r}"
        rel_fresh[f"G_{hname(lh)}"] = r

    # Populate L27, L29 and scouts L15H2, L15H3 (all verified max_rel_diff == 0.0!)
    for li in EXT_ONLY_LAYERS:
        A_map[li] = A_new[li].float().cpu().double().numpy()
    for lh in EXT_ONLY_HEADS + EXPECTED_SCOUTS:
        G_map[lh] = G_new[lh].float().cpu().double().numpy()
    for li in ALL_7_LAYERS:
        assert A_map[li].shape == (1536, 1536), (li, A_map[li].shape)
    expected_hds = {lh: int(G_map[lh].shape[0]) for lh in ALL_11_HEADS}
    for lh, hd in expected_hds.items():
        assert G_map[lh].shape == (hd, hd) and hd in (256, 512), (lh, G_map[lh].shape)

    old_s2.atomic_torch_save(
        scout_kp,
        {
            "A_all": {str(li): A_new[li].float().cpu().clone() for li in (15, 27, 29)},
            "G_all": {f"{l}:{h}": G_new[(l, h)].float().cpu().clone() for l, h in ((15, 1), (15, 2), (15, 3), (27, 7), (29, 1), (29, 5))},
            "meta_json": json.dumps({
                **fm_new,
                "seed": KFAC_MC_SEED,
                "mc_samples": KFAC_MC_SAMPLES,
                "rel_fresh_vs_bbf_and_ext": rel_fresh,
                "rel_bbf_vs_ext": rel_p2_vs_ext,
                "elapsed_sec": round(time.time() - tf0, 2),
            }),
        },
    )
    scout_kp_sha = old_s2.sha256_file(scout_kp)
    del A_new, G_new, ck_p2, ck_ext
    gc.collect()
    torch.cuda.empty_cache()
    print(f"  [K-FAC PASS] all 7 layers & 11 heads ready; max_rel_diff=0.0 exact ({time.time()-tf0:.1f}s); sha={scout_kp_sha[:12]}", flush=True)

    # 2. Cache L0..14 single-token prefixes for grad (1,412) & val (1,412) BEFORE offloading prefix to CPU!
    gp_mod.set_gemma_attn_impl(model, "sdpa")
    tc0 = time.time()
    print(f"[CACHE] Caching L0..14 prefixes for grad (n={len(grad_flat_ids)}) and val (n={len(val_flat_ids)})...", flush=True)
    grad_cache = tb_mod.cache_single_token_prefix(lm, grad_flat_ids, START_LAYER, dev, batch_size=64, store_kv_on_cpu=True)
    val_cache = tb_mod.cache_single_token_prefix(lm, val_flat_ids, START_LAYER, dev, batch_size=64, store_kv_on_cpu=True)
    print(f"  [CACHE OK] done in {time.time()-tc0:.1f}s", flush=True)

    # 3. Build shared IEEE fp32 L15..34 chat50 context (89851fa protocol; offloads bf16 L0..14 to CPU!)
    print("[FP32 TAIL] Building shared L15 IEEE fp32 tail (allow_tf32=False)...", flush=True)
    _, ref_bf16_cache = g2s1_mod.eval_chat_cost_50(model, lm, W_lm, sc_val, gtok, chat50_ids, dev, None)
    ctx = c50_mod.build_chat50_fp32_context(
        model, lm, W_lm, sc_val, gtok, chat50_ids, ref_bf16_cache,
        touched_layers=ALL_7_LAYERS, start_layer=START_LAYER, dev=dev, batch_size=10,
    )
    del ref_bf16_cache
    # Verify ZERO_CONTROL KL = 0.0 exact AND S_HEAD_TOP3 s101 parity vs 89851fa
    z_c50 = c50_mod.eval_chat50_fp32_cached(ctx, lm, {}, dev, scale=0.0)
    assert float(z_c50["mean_kl_first32_full_vocab"]) == 0.0 and float(z_c50["frac_identical_tok_seq_48"]) == 1.0, z_c50
    t3_ck = torch.load(t3_p, map_location="cpu", weights_only=True)
    for k in t3_ck.keys():
        assert "o_proj" not in str(k).lower(), k
    t3_dq = {tuple(map(int, k.split(":"))): v for k, v in t3_ck["dq"].items()}
    r_t3 = c50_mod.eval_chat50_fp32_cached(ctx, lm, t3_dq, dev, scale=1.0)
    r_t3_kl = float(r_t3["mean_kl_first32_full_vocab"])
    t3_diff = abs(r_t3_kl - EXPECTED_TOP3_S101_FP32_KL)
    assert t3_diff < 1e-10, (r_t3_kl, t3_diff)
    del t3_ck, t3_dq, z_c50, r_t3
    print(
        f"  [PARITY PASS] ZERO_CONTROL KL=0.0 (id48=1.0) | "
        f"S_HEAD_TOP3 s101={r_t3_kl:.8e} (diff={t3_diff:.2e})",
        flush=True,
    )

    layers_f32 = ctx["layers_f32"]
    norm_f32 = ctx["norm_f32"]
    W_f32 = ctx["W_f32"]
    orig_q_f32 = ctx["orig_q_f32"]

    # 4. Exact fp32 step-0 task gradients on the 3 training slices (and pooled g_all)
    tg0 = time.time()
    grad_cache = _clone_cache_for_autograd(grad_cache)
    grad_ans_t = torch.tensor(grad_flat_ans, dtype=torch.long, device=dev)
    val_ans_t = torch.tensor(val_flat_ans, dtype=torch.long, device=dev)
    g_bs = int(args.grad_batch_size)

    g_groups: dict[str, dict[tuple[int, int], np.ndarray]] = {}
    grad_losses_0: dict[str, float] = {}
    for gn in ("table", "weak6", "broad"):
        gg, gl = _compute_group_grads_fp32_tail(
            layers_f32, norm_f32, W_f32, lm, sc_val, grad_cache, grad_ans_t, grad_slices[gn], dev,
            batch_size=g_bs, expected_head_dims=expected_hds,
        )
        g_groups[gn] = gg
        grad_losses_0[gn] = gl
        print(f"  [GRAD {gn:6s}] n={grad_slices[gn][1]-grad_slices[gn][0]} mean_ce={gl:.5f}", flush=True)
    del grad_cache, grad_ans_t
    gc.collect()
    torch.cuda.empty_cache()

    n_t = split_meta["table"]["n_grad"]
    n_w = split_meta["weak6"]["n_grad"]
    n_b = split_meta["broad"]["n_grad"]
    n_all = n_t + n_w + n_b
    g_groups["all"] = {
        lh: (n_t * g_groups["table"][lh] + n_w * g_groups["weak6"][lh] + n_b * g_groups["broad"][lh]) / float(n_all)
        for lh in ALL_11_HEADS
    }
    grad_losses_0["pooled"] = (n_t * grad_losses_0["table"] + n_w * grad_losses_0["weak6"] + n_b * grad_losses_0["broad"]) / float(n_all)
    print(f"  [GRAD DONE] pooled n={n_all} mean_ce={grad_losses_0['pooled']:.5f} ({time.time()-tg0:.1f}s)", flush=True)

    # Baseline untouched fp32 validation loss (plus restore ZERO_CONTROL loss diff == 0.0!)
    val_loss_0 = _eval_val_loss_fp32_tail(layers_f32, norm_f32, W_f32, lm, sc_val, val_cache, val_ans_t, val_slices, dev)
    sd0_mod.apply_scaled_delta_fp32_tail(layers_f32, orig_q_f32, START_LAYER, {}, 0.0, dev)
    val_loss_z = _eval_val_loss_fp32_tail(layers_f32, norm_f32, W_f32, lm, sc_val, val_cache, val_ans_t, val_slices, dev)
    assert max(abs(val_loss_0[k] - val_loss_z[k]) for k in val_loss_0) == 0.0
    print(f"  [VAL0] pooled={val_loss_0['pooled']:.5f} table={val_loss_0['table']:.5f} weak6={val_loss_0['weak6']:.5f} broad={val_loss_0['broad']:.5f}", flush=True)

    # 5. Exact fp64 eigendecompositions of A_l (7 layers) and G_h (11 heads)
    te0 = time.time()
    eig_A: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    eig_G: dict[tuple[int, int], tuple[np.ndarray, np.ndarray]] = {}
    raw_ev_A: dict[int, np.ndarray] = {}
    raw_ev_G: dict[tuple[int, int], np.ndarray] = {}
    eig_diag: dict[str, Any] = {"A_min_raw_eval": {}, "G_min_raw_eval": {}, "A_n_clamped_neg": {}, "G_n_clamped_neg": {}, "A_trace": {}, "G_trace": {}}
    for li in ALL_7_LAYERS:
        ea, Qa, mr, er = eigh_sym_clamped_f64(A_map[li])
        eig_A[li] = (ea, Qa)
        raw_ev_A[li] = er
        eig_diag["A_min_raw_eval"][f"L{li}"] = float(f"{mr:.3e}")
        eig_diag["A_n_clamped_neg"][f"L{li}"] = int((er < 0.0).sum())
        eig_diag["A_trace"][f"L{li}"] = float(f"{float(ea.sum()):.6e}")
    for lh in ALL_11_HEADS:
        eg, Qg, mr, er = eigh_sym_clamped_f64(G_map[lh])
        eig_G[lh] = (eg, Qg)
        raw_ev_G[lh] = er
        eig_diag["G_min_raw_eval"][hname(lh)] = float(f"{mr:.3e}")
        eig_diag["G_n_clamped_neg"][hname(lh)] = int((er < 0.0).sum())
        eig_diag["G_trace"][hname(lh)] = float(f"{float(eg.sum()):.6e}")
    print(f"[EIGH] 7 A + 11 G exact fp64 done in {time.time()-te0:.2f}s", flush=True)

    # Transform all gradients into each head's eigenbasis M = Qg^T @ g @ Qa
    M_groups: dict[str, dict[tuple[int, int], np.ndarray]] = {gn: {} for gn in ("table", "weak6", "broad", "all")}
    for lh in ALL_11_HEADS:
        Qg = eig_G[lh][1]
        Qa = eig_A[lh[0]][1]
        for gn in ("table", "weak6", "broad", "all"):
            M_groups[gn][lh] = Qg.T @ g_groups[gn][lh] @ Qa

    DAMPINGS: tuple[str, ...] = ("kron_1e-05", "kron_0.0001", "kron_0.001", "factored_b2iv_0.01")

    # ---- Measurement (a): per-head raw norm, whitened norms, bottom 50/25/10% energy shares ----
    part_a: dict[str, Any] = {}
    whitened_table_unrounded: dict[str, dict[str, float]] = {dk: {} for dk in DAMPINGS}
    for lh in ALL_11_HEADS:
        hn = hname(lh)
        eg = eig_G[lh][0]
        ea = eig_A[lh[0]][0]
        lam = np.outer(eg, ea)
        m50, c50, nt50 = bottom_frac_mask_1d(lam.reshape(-1), 0.50)
        m25, c25, nt25 = bottom_frac_mask_1d(lam.reshape(-1), 0.25)
        m10, c10, nt10 = bottom_frac_mask_1d(lam.reshape(-1), 0.10)
        m50 = m50.reshape(lam.shape); m25 = m25.reshape(lam.shape); m10 = m10.reshape(lam.shape)
        rec_h: dict[str, Any] = {
            "layer": lh[0],
            "h": lh[1],
            "head_dim": int(eg.size),
            "n_params": int(lam.size),
            "lam_min": float(f"{float(lam.min()):.3e}"),
            "lam_q10": float(f"{c10:.3e}"),
            "lam_q25": float(f"{c25:.3e}"),
            "lam_q50": float(f"{c50:.3e}"),
            "lam_max": float(f"{float(lam.max()):.3e}"),
            "n_zero_eigs": int((lam == 0.0).sum()),
            "n_tied_at_cutoff": {"q50": nt50, "q25": nt25, "q10": nt10},
        }
        for gn in ("table", "weak6", "broad", "all"):
            M2 = M_groups[gn][lh] ** 2
            tot_e = float(M2.sum())
            assert tot_e > 0.0 and math.isfinite(tot_e), (hn, gn, tot_e)
            raw_n = math.sqrt(tot_e)
            wn = {}
            for dk in DAMPINGS:
                dg = denom_grid(eg, ea, dk)
                wv = math.sqrt(float((M2 / dg).sum()))
                wn[dk] = float(f"{wv:.6e}")
                if gn == "table":
                    whitened_table_unrounded[dk][hn] = wv
            rec_h[f"g_{gn}"] = {
                "raw_norm": float(f"{raw_n:.6e}"),
                "whitened_norm": wn,
                "bottom_50pct_energy_share": round(float(M2[m50].sum() / tot_e), 6),
                "bottom_25pct_energy_share": round(float(M2[m25].sum() / tot_e), 6),
                "bottom_10pct_energy_share": round(float(M2[m10].sum() / tot_e), 6),
                "pred_sqrt_bottom_50pct": round(math.sqrt(float(M2[m50].sum() / tot_e)), 6),
            }
        part_a[hn] = rec_h
    whitened_table_1e4 = whitened_table_unrounded["kron_0.0001"]

    print("\n=== (a) PER-HEAD g_table WHITENED NORM (kron_1e-4) & BOTTOM-50% SHARE ===", flush=True)
    for lh in sorted(ALL_11_HEADS, key=lambda x: -whitened_table_1e4[hname(x)]):
        hn = hname(lh)
        gt = part_a[hn]["g_table"]
        ga = part_a[hn]["g_all"]
        print(
            f"  {hn:6s} (hd={part_a[hn]['head_dim']}) | g_table: raw={gt['raw_norm']:.4f} "
            f"w1e4={whitened_table_1e4[hn]:.3f} bot50={gt['bottom_50pct_energy_share']:.4f} "
            f"bot25={gt['bottom_25pct_energy_share']:.4f} bot10={gt['bottom_10pct_energy_share']:.4f} | "
            f"g_all: bot50={ga['bottom_50pct_energy_share']:.4f}",
            flush=True,
        )

    # ---- Measurement (b): per-head-set cosines & orthogonal innovation ratio ----
    part_b: dict[str, Any] = {}
    for sname, htuple in HEAD_SETS_B.items():
        srec: dict[str, Any] = {
            "heads": [hname(lh) for lh in htuple],
            "n_params": sum(int(eig_G[lh][0].size * eig_A[lh[0]][0].size) for lh in htuple),
        }
        # Euclidean (invariant to orthogonal basis Qg, Qa!)
        ut_e = np.concatenate([M_groups["table"][lh].reshape(-1) for lh in htuple])
        uw_e = np.concatenate([M_groups["weak6"][lh].reshape(-1) for lh in htuple])
        ub_e = np.concatenate([M_groups["broad"][lh].reshape(-1) for lh in htuple])
        srec["euclidean"] = compute_cos_and_innovation(ut_e, uw_e, ub_e)
        srec["damped_inv_fisher"] = {}
        for dk in DAMPINGS:
            ut_w = np.concatenate([
                (M_groups["table"][lh] / np.sqrt(denom_grid(eig_G[lh][0], eig_A[lh[0]][0], dk))).reshape(-1)
                for lh in htuple
            ])
            uw_w = np.concatenate([
                (M_groups["weak6"][lh] / np.sqrt(denom_grid(eig_G[lh][0], eig_A[lh[0]][0], dk))).reshape(-1)
                for lh in htuple
            ])
            ub_w = np.concatenate([
                (M_groups["broad"][lh] / np.sqrt(denom_grid(eig_G[lh][0], eig_A[lh[0]][0], dk))).reshape(-1)
                for lh in htuple
            ])
            srec["damped_inv_fisher"][dk] = compute_cos_and_innovation(ut_w, uw_w, ub_w)
        part_b[sname] = srec
        d1 = srec["damped_inv_fisher"]["kron_0.0001"]
        eu = srec["euclidean"]
        print(
            f"  [(b) {sname:18s}] eu_cos(t,w)={eu['cos_table_weak6']:+.4f} eu_cos(t,b)={eu['cos_table_broad']:+.4f} "
            f"eu_innov={eu['innovation_norm_ratio']:.4f} | "
            f"F1e4_cos(t,w)={d1['cos_table_weak6']:+.4f} F1e4_cos(t,b)={d1['cos_table_broad']:+.4f} "
            f"F1e4_innov={d1['innovation_norm_ratio']:.4f} (sq={d1['innovation_energy_ratio_sq']:.4f})",
            flush=True,
        )

    # ---- Measurement (c): one-step test on SPEC4 and P2_CTRL4 ----
    rng_rand = np.random.default_rng(SEED_RAND_DIR)
    part_c: dict[str, Any] = {}

    for sname in ONE_STEP_SETS:
        htuple = HEAD_SETS_B[sname]
        mask50_g, info50_g = build_headset_bottom_masks(htuple, eig_G, eig_A, 0.50, "global")
        mask25_g, info25_g = build_headset_bottom_masks(htuple, eig_G, eig_A, 0.25, "global")
        mask50_p, info50_p = build_headset_bottom_masks(htuple, eig_G, eig_A, 0.50, "per_head")
        mask25_p, info25_p = build_headset_bottom_masks(htuple, eig_G, eig_A, 0.25, "per_head")

        # Draw Gaussian RAND direction in fixed htuple order (seed 20262852, deterministic independent draw per head set)
        rand_raw: dict[tuple[int, int], np.ndarray] = {}
        rand_M: dict[tuple[int, int], np.ndarray] = {}
        for lh in htuple:
            hd = int(eig_G[lh][0].size)
            hs = int(eig_A[lh[0]][0].size)
            rv = rng_rand.standard_normal((hd, hs))
            rand_raw[lh] = rv
            rand_M[lh] = eig_G[lh][1].T @ rv @ eig_A[lh[0]][1]

        def _back(M_map: dict[tuple[int, int], np.ndarray]) -> dict[tuple[int, int], np.ndarray]:
            return {lh: eig_G[lh][1] @ M_map[lh] @ eig_A[lh[0]][1].T for lh in htuple}

        dirs_unscaled: dict[str, dict[tuple[int, int], np.ndarray]] = {
            "RAW": {lh: g_groups["all"][lh].copy() for lh in htuple},
            "NAT": _back({lh: M_groups["all"][lh] / denom_grid(eig_G[lh][0], eig_A[lh[0]][0], "kron_0.0001") for lh in htuple}),
            "NULL50": _back({lh: np.where(mask50_g[lh], M_groups["all"][lh], 0.0) for lh in htuple}),
            "NULL25": _back({lh: np.where(mask25_g[lh], M_groups["all"][lh], 0.0) for lh in htuple}),
            "NULL50_per_head": _back({lh: np.where(mask50_p[lh], M_groups["all"][lh], 0.0) for lh in htuple}),
            "NULL25_per_head": _back({lh: np.where(mask25_p[lh], M_groups["all"][lh], 0.0) for lh in htuple}),
            "RAND": rand_raw,
            "NULL50_RAND": _back({lh: np.where(mask50_g[lh], rand_M[lh], 0.0) for lh in htuple}),
            "NULL50_RAND_per_head": _back({lh: np.where(mask50_p[lh], rand_M[lh], 0.0) for lh in htuple}),
        }
        # Damping sensitivity NAT directions (evaluated at primary eps=0.05)
        nat_sens_dirs: dict[str, dict[tuple[int, int], np.ndarray]] = {
            "NAT_kron_1e-05": _back({lh: M_groups["all"][lh] / denom_grid(eig_G[lh][0], eig_A[lh[0]][0], "kron_1e-05") for lh in htuple}),
            "NAT_kron_0.001": _back({lh: M_groups["all"][lh] / denom_grid(eig_G[lh][0], eig_A[lh[0]][0], "kron_0.001") for lh in htuple}),
            "NAT_factored_b2iv_0.01": _back({lh: M_groups["all"][lh] / denom_grid(eig_G[lh][0], eig_A[lh[0]][0], "factored_b2iv_0.01") for lh in htuple}),
        }

        tot_g_e = sum(float(np.sum(M_groups["all"][lh] ** 2)) for lh in htuple)
        assert tot_g_e > 0.0 and math.isfinite(tot_g_e)
        g_shares = {
            "NULL50_global_energy_share": sum(float(np.sum((M_groups["all"][lh] ** 2)[mask50_g[lh]])) for lh in htuple) / tot_g_e,
            "NULL25_global_energy_share": sum(float(np.sum((M_groups["all"][lh] ** 2)[mask25_g[lh]])) for lh in htuple) / tot_g_e,
            "NULL50_per_head_energy_share": sum(float(np.sum((M_groups["all"][lh] ** 2)[mask50_p[lh]])) for lh in htuple) / tot_g_e,
            "NULL25_per_head_energy_share": sum(float(np.sum((M_groups["all"][lh] ** 2)[mask25_p[lh]])) for lh in htuple) / tot_g_e,
        }

        def _eval_one_step(dname: str, raw_dir: dict[tuple[int, int], np.ndarray], eps: float) -> dict[str, Any]:
            # Step is d = -eps * (raw_dir / ||raw_dir||_2)
            unit_pos, raw_norm = scale_dict_to_l2(raw_dir, 1.0)
            step_f64 = {lh: (-float(eps)) * unit_pos[lh] for lh in htuple}
            # Undamped K-FAC predicted KL: 0.5 * sum_h d_h^T (G_h (x) A_l) d_h (using clamped >=0 eigs)
            pred_kl_undamped = 0.0
            pred_kl_damped_1e4 = 0.0
            first_order_drop_grad = 0.0
            for lh in htuple:
                Md = eig_G[lh][1].T @ step_f64[lh] @ eig_A[lh[0]][1]
                lam_h = np.outer(eig_G[lh][0], eig_A[lh[0]][0])
                pred_kl_undamped += 0.5 * float(np.sum(lam_h * (Md * Md)))
                pred_kl_damped_1e4 += 0.5 * float(np.sum((lam_h + GAMMA_PRIMARY) * (Md * Md)))
                first_order_drop_grad += -float(np.sum(g_groups["all"][lh] * step_f64[lh]))
            # Verify exact Kronecker identity vs direct trace product using UNCLAMPED symmetrized G, A
            # on both an hd=512 head (htuple[0]) and an hd=256 head (htuple[-1])!
            for hc in (htuple[0], htuple[-1]):
                Gs = 0.5 * (G_map[hc] + G_map[hc].T)
                As = 0.5 * (A_map[hc[0]] + A_map[hc[0]].T)
                q_dir = 0.5 * float(np.sum((Gs @ step_f64[hc]) * (step_f64[hc] @ As)))
                Mdc = eig_G[hc][1].T @ step_f64[hc] @ eig_A[hc[0]][1]
                q_raw_eig = 0.5 * float(np.sum(np.outer(raw_ev_G[hc], raw_ev_A[hc[0]]) * (Mdc * Mdc)))
                assert abs(q_dir - q_raw_eig) <= 1e-10 * max(1.0, abs(q_dir), abs(q_raw_eig)), (dname, hc, q_dir, q_raw_eig)

            dq_t = {lh: torch.from_numpy(step_f64[lh].astype(np.float32)) for lh in htuple}
            # 1) fp32 chat50 KL + id48 (89851fa protocol; restores W_0 internally)
            rc = c50_mod.eval_chat50_fp32_cached(ctx, lm, dq_t, dev, scale=1.0)
            meas_kl = float(rc["mean_kl_first32_full_vocab"])
            assert math.isfinite(meas_kl) and meas_kl >= 0.0, (dname, eps, meas_kl)
            # 2) fp32 validation loss drop (apply, assert untargeted exact, eval, restore!)
            sd0_mod.apply_scaled_delta_fp32_tail(layers_f32, orig_q_f32, START_LAYER, dq_t, 1.0, dev)
            assert sd0_mod.verify_fp32_untargeted_exact(layers_f32, orig_q_f32, START_LAYER, htuple) is True
            vl = _eval_val_loss_fp32_tail(layers_f32, norm_f32, W_f32, lm, sc_val, val_cache, val_ans_t, val_slices, dev)
            sd0_mod.apply_scaled_delta_fp32_tail(layers_f32, orig_q_f32, START_LAYER, {}, 0.0, dev)
            del dq_t

            drops = {k: float(val_loss_0[k] - vl[k]) for k in ("pooled", "equal_group_mean", "table", "weak6", "broad")}
            return {
                "direction": dname,
                "eps_l2": eps,
                "unscaled_dir_l2": float(f"{raw_norm:.6e}"),
                "fp32_chat50_kl": float(f"{meas_kl:.8e}"),
                "fp32_chat50_kl_unrounded": meas_kl,
                "fp32_chat50_kl_fp32ref32": float(rc["mean_kl_first32_fp32ref_full_vocab"]),
                "fp32_chat50_kl_fp32ref48": float(rc["mean_kl_full48_fp32ref_full_vocab"]),
                "fp32_chat50_id48": float(rc["frac_identical_tok_seq_48"]),
                "fp32_chat50_id32": float(rc["frac_identical_tok_seq_32"]),
                "pred_kfac_kl_undamped": float(f"{pred_kl_undamped:.8e}"),
                "pred_kfac_kl_damped_1e4_companion": float(f"{pred_kl_damped_1e4:.8e}"),
                "ratio_measured_over_pred_kfac_kl": (
                    float(f"{meas_kl / pred_kl_undamped:.6e}") if pred_kl_undamped > 0.0 else None
                ),
                "val_loss_after": {k: round(vl[k], 6) for k in ("pooled", "equal_group_mean", "table", "weak6", "broad")},
                "val_loss_drop": {k: round(drops[k], 6) for k in ("pooled", "equal_group_mean", "table", "weak6", "broad")},
                "val_loss_drop_pooled_unrounded": drops["pooled"],
                "first_order_taylor_drop_on_grad_slice": round(first_order_drop_grad, 6),
                "efficiency_pooled_drop_over_kl": (
                    float(f"{drops['pooled'] / meas_kl:.4e}") if meas_kl > 0.0 else None
                ),
                "efficiency_table_drop_over_kl": (
                    float(f"{drops['table'] / meas_kl:.4e}") if meas_kl > 0.0 else None
                ),
            }

        res_by_eps: dict[str, dict[str, Any]] = {"0.05": {}, "0.02": {}}
        print(f"\n=== (c) ONE-STEP TEST ON {sname} ===", flush=True)
        for eps in (EPS_PRIMARY, EPS_CHECK):
            ek = f"{eps:.2f}"
            for dname, rdir in dirs_unscaled.items():
                r_one = _eval_one_step(dname, rdir, eps)
                res_by_eps[ek][dname] = r_one
                print(
                    f"  [{sname:8s} eps={ek} {dname:20s}] KL={r_one['fp32_chat50_kl']:.3e} "
                    f"(pred={r_one['pred_kfac_kl_undamped']:.2e} m/p={r_one['ratio_measured_over_pred_kfac_kl']}) "
                    f"id48={r_one['fp32_chat50_id48']:.2f} | dL_pool={r_one['val_loss_drop']['pooled']:+.5f} "
                    f"(tbl={r_one['val_loss_drop']['table']:+.5f} w6={r_one['val_loss_drop']['weak6']:+.5f} "
                    f"br={r_one['val_loss_drop']['broad']:+.5f}) eff={r_one['efficiency_pooled_drop_over_kl']}",
                    flush=True,
                )
        # Damping sensitivity NAT at primary eps = 0.05
        nat_sens_res: dict[str, Any] = {}
        for dname, rdir in nat_sens_dirs.items():
            r_one = _eval_one_step(dname, rdir, EPS_PRIMARY)
            nat_sens_res[dname] = r_one
            print(
                f"  [{sname:8s} eps=0.05 {dname:22s}] KL={r_one['fp32_chat50_kl']:.3e} "
                f"dL_pool={r_one['val_loss_drop']['pooled']:+.5f} eff={r_one['efficiency_pooled_drop_over_kl']}",
                flush=True,
            )

        # Local-regime check: KL(0.05) / KL(0.02) within 6.25 +/- 25% = [4.6875, 7.8125]
        lo_q = EXPECTED_QUAD_RATIO * (1.0 - LOCAL_REGIME_REL_TOL)
        hi_q = EXPECTED_QUAD_RATIO * (1.0 + LOCAL_REGIME_REL_TOL)
        local_reg: dict[str, Any] = {}
        for dname in dirs_unscaled:
            k05 = float(res_by_eps["0.05"][dname]["fp32_chat50_kl_unrounded"])
            k02 = float(res_by_eps["0.02"][dname]["fp32_chat50_kl_unrounded"])
            rat = (k05 / k02) if k02 > 0.0 else None
            local_reg[dname] = {
                "kl_0p05": float(f"{k05:.8e}"),
                "kl_0p02": float(f"{k02:.8e}"),
                "ratio_0p05_over_0p02": None if rat is None else round(rat, 4),
                "expected_quadratic": EXPECTED_QUAD_RATIO,
                "band": [lo_q, hi_q],
                "within_25pct": bool(rat is not None and lo_q <= rat <= hi_q),
            }

        # First-order vs measured loss-drop ratios for NULL50 / NULL25 (global & per-head)
        raw_d05 = float(res_by_eps["0.05"]["RAW"]["val_loss_drop_pooled_unrounded"])
        raw_d02 = float(res_by_eps["0.02"]["RAW"]["val_loss_drop_pooled_unrounded"])
        raw_k05 = float(res_by_eps["0.05"]["RAW"]["fp32_chat50_kl_unrounded"])
        rand_k05 = float(res_by_eps["0.05"]["RAND"]["fp32_chat50_kl_unrounded"])
        null_ratios: dict[str, Any] = {}
        for dname, skey in (
            ("NULL50", "NULL50_global_energy_share"),
            ("NULL25", "NULL25_global_energy_share"),
            ("NULL50_per_head", "NULL50_per_head_energy_share"),
            ("NULL25_per_head", "NULL25_per_head_energy_share"),
        ):
            sh = float(g_shares[skey])
            d05 = float(res_by_eps["0.05"][dname]["val_loss_drop_pooled_unrounded"])
            d02 = float(res_by_eps["0.02"][dname]["val_loss_drop_pooled_unrounded"])
            k05 = float(res_by_eps["0.05"][dname]["fp32_chat50_kl_unrounded"])
            null_ratios[dname] = {
                "energy_share_of_g_all": round(sh, 6),
                "first_order_pred_sqrt_share": round(math.sqrt(sh), 6),
                "measured_loss_drop_ratio_eps05": round(d05 / raw_d05, 6) if raw_d05 > 0.0 else None,
                "measured_loss_drop_ratio_eps02": round(d02 / raw_d02, 6) if raw_d02 > 0.0 else None,
                "measured_kl_ratio_vs_raw_eps05": round(k05 / raw_k05, 6) if raw_k05 > 0.0 else None,
            }
        null_ratios["NULL50_RAND_over_RAND_kl_eps05"] = (
            round(float(res_by_eps["0.05"]["NULL50_RAND"]["fp32_chat50_kl_unrounded"]) / rand_k05, 6)
            if rand_k05 > 0.0 else None
        )
        null_ratios["NULL50_RAND_per_head_over_RAND_kl_eps05"] = (
            round(float(res_by_eps["0.05"]["NULL50_RAND_per_head"]["fp32_chat50_kl_unrounded"]) / rand_k05, 6)
            if rand_k05 > 0.0 else None
        )

        part_c[sname] = {
            "heads": [hname(lh) for lh in htuple],
            "mask_info": {
                "NULL50_global": info50_g,
                "NULL25_global": info25_g,
                "NULL50_per_head": info50_p,
                "NULL25_per_head": info25_p,
            },
            "eps_results": res_by_eps,
            "nat_damping_sensitivity_eps05": nat_sens_res,
            "local_regime_check_kl05_over_kl02": local_reg,
            "nullspace_first_order_vs_measured_ratios": null_ratios,
        }
        del _eval_one_step

    # Release fp32 context & drop ALL CUDA refs cleanly (< 128 MB residual VRAM)
    del layers_f32, norm_f32, W_f32, orig_q_f32
    c50_mod.release_chat50_fp32_context(ctx)
    del ctx, val_cache, val_ans_t, W_lm, lm_head, _norm, layers, lm, model
    gc.collect()
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    resid_mb = round(torch.cuda.memory_allocated() / (1024.0 * 1024.0), 2)
    assert resid_mb < 128.0, f"Residual VRAM {resid_mb} MB >= 128 MB"

    # Labels & blind referee scorecard (eps = 0.05, primary gamma = 1e-4, SPEC4)
    labels = classify_item_s_labels(
        whitened_table_1e4=whitened_table_1e4,
        spec4_eps05=part_c["SPEC4"]["eps_results"]["0.05"],
        innov_spec4_1e4=float(part_b["SPEC4"]["damped_inv_fisher"]["kron_0.0001"]["innovation_norm_ratio_unrounded"]),
        innov_union6_1e4=float(part_b["UNION6"]["damped_inv_fisher"]["kron_0.0001"]["innovation_norm_ratio_unrounded"]),
        innov_sq_spec4_1e4=float(part_b["SPEC4"]["damped_inv_fisher"]["kron_0.0001"]["innovation_energy_ratio_sq_unrounded"]),
        innov_sq_union6_1e4=float(part_b["UNION6"]["damped_inv_fisher"]["kron_0.0001"]["innovation_energy_ratio_sq_unrounded"]),
    )
    ref_sc = score_referee_item_s(labels)

    # Companion damping sensitivity table for FISHER_RANK_MATCH and TABLE_CROWDING_SEEN (unrounded fp64!)
    damping_label_sens: dict[str, Any] = {}
    for dk in DAMPINGS:
        w18 = float(whitened_table_unrounded[dk]["L18H7"])
        w15 = float(whitened_table_unrounded[dk]["L15H1"])
        w22 = float(whitened_table_unrounded[dk]["L22H3"])
        assert w22 > 0.0, dk
        is4 = float(part_b["SPEC4"]["damped_inv_fisher"][dk]["innovation_norm_ratio_unrounded"])
        iu6 = float(part_b["UNION6"]["damped_inv_fisher"][dk]["innovation_norm_ratio_unrounded"])
        damping_label_sens[dk] = {
            "L18H7_over_L22H3": round(w18 / w22, 6),
            "L15H1_over_L22H3": round(w15 / w22, 6),
            "FISHER_RANK_MATCH": bool(w18 / w22 >= 2.0 and w15 / w22 >= 2.0),
            "SPEC4_innov_norm": round(is4, 6),
            "UNION6_innov_norm": round(iu6, 6),
            "diff_UNION6_minus_SPEC4": round(iu6 - is4, 6),
            "TABLE_CROWDING_SEEN": bool(iu6 - is4 >= 0.05),
        }

    report = {
        "status": "OK",
        "experiment": "item_s_chat_fisher_nullspace_and_task_conflict",
        "authority_ref": "AUTHOR'S NOTE 2026-12-08 11:18 PT Item S + 11:44 PT Amendment (SPEC4+L29H1, SPEC4+L27H7)",
        "model_chat": f"google/gemma-4-E2B-it@{REV_E2B_IT}",
        "caveat": VERBATIM_CAVEAT,
        "disclaimer": (
            "Exploratory forward/backward diagnostic on untouched model (0 training steps, Q rows only, "
            "0 paper/ diffs, zero raw text stored). SPEC4 and UNION6 are two head sets sharing L24H7 and L24H3."
        ),
        "zero_text_stored": True,
        "code_executed": False,
        "q_row_only": True,
        "allow_tf32": False,
        "training_steps_run": 0,
        "config": {
            "all_11_heads": [hname(lh) for lh in ALL_11_HEADS],
            "fixed_9_heads": [hname(lh) for lh in FIXED_9_HEADS],
            "scouts_l15_17_sliding_top2_S_freq": scouts_info,
            "kfac_mc_seed": KFAC_MC_SEED,
            "kfac_mc_samples": KFAC_MC_SAMPLES,
            "all_14_xstruct_cells": True,
            "training_penalty_damping": "NONE (undamped 0.5 * Tr(dW^T G dW A))",
            "primary_damping": f"unfactored F + gamma*I, gamma={GAMMA_PRIMARY}",
            "sensitivity_dampings": list(GAMMA_SENSITIVITY),
            "side_check_damping": f"factored B2(iv), (G + {FACTORED_B2IV_LAM} I) (x) (A + {FACTORED_B2IV_LAM} I)",
            "seeds": {
                "seed_grad_sub": SEED_GRAD_SUB,
                "seed_val_sub": SEED_VAL_SUB,
                "seed_rand_dir": SEED_RAND_DIR,
            },
            "eps_primary": EPS_PRIMARY,
            "eps_check": EPS_CHECK,
            "broad_9600_ids_sha256": broad_ids_sha,
            "group_family_tags": {
                "table": sorted(TABLE_TAGS),
                "weak6": sorted(WEAK6_TAGS),
                "broad": sorted(BROAD_TAGS),
                "excluded_note": "scope_V1_B (scope_V1:prose) is a protected X_struct family, not in WEAK-6; zero eval, X_struct, alias_chain, or fab:B eval items used.",
            },
            "g_all_definition": "item-pooled exact mean gradient across (table, weak6, broad) gradient slices; matches pooled validation loss.",
            "precision_note": "IEEE fp32 L15..34 tail (allow_tf32=False) for BOTH chat50 KL and task gradients/1-step val loss drops.",
        },
        "upstream_hashes": {
            "labelfree_6986d01_report": EXPECTED_LABELFREE_6986D01_SHA,
            "kfac_p2_bbf05227": EXPECTED_KFAC_P2_SHA,
            "kfac_ext_93e324f1": EXPECTED_KFAC_EXT_SHA,
            "kfac_item_s_verified": scout_kp_sha,
            "chat50_fp32_report": EXPECTED_CHAT50_FP32_SHA,
            "top3_s101_delta": EXPECTED_TOP3_S101_SHA,
        },
        "parity_checks": {
            "kfac_bbf05227_vs_93e324f1_rel_diff": rel_p2_vs_ext,
            "kfac_fresh_vs_bbf_and_ext_rel_diff": rel_fresh,
            "ZERO_CONTROL_fp32_chat50_kl": 0.0,
            "ZERO_CONTROL_fp32_chat50_id48": 1.0,
            "ZERO_CONTROL_val_loss_max_diff": 0.0,
            "S_HEAD_TOP3_s101_fp32_kl": r_t3_kl,
            "S_HEAD_TOP3_s101_abs_diff_vs_89851fa": float(f"{t3_diff:.3e}"),
        },
        "data_splits_broad_9600": split_meta,
        "baseline_losses_untouched_fp32_tail": {
            "grad_slices": {k: round(v, 6) for k, v in grad_losses_0.items()},
            "val_slices": {k: round(v, 6) for k, v in val_loss_0.items()},
        },
        "eigen_diagnostics": eig_diag,
        "labels_1118pt": labels,
        "damping_label_sensitivity": damping_label_sens,
        "referee_scorecard_1118pt": ref_sc,
        "part_a_per_head_curvature_and_energy": part_a,
        "part_b_head_set_conflict_and_innovation": part_b,
        "part_c_one_step_test": part_c,
        "env": {"python": platform.python_version()},
        "post_unload_vram_mb": resid_mb,
        "elapsed_sec": round(time.time() - t0_all, 2),
        "script_sha256": old_s2.sha256_file(Path(__file__)),
    }
    old_s2.atomic_write_json(rep_path, report)
    rep_sha = old_s2.sha256_file(rep_path)
    print(f"\n[CAVEAT] {VERBATIM_CAVEAT}", flush=True)
    print(f"[LABELS] {labels['active_labels']} | ref={ref_sc['n_matched']}/{ref_sc['n_total']}", flush=True)
    print(
        f"[DONE ITEM S] {rep_path.name} ({rep_path.stat().st_size} B, SHA={rep_sha}) "
        f"in {report['elapsed_sec']:.1f}s | post_vram={resid_mb:.2f} MB",
        flush=True,
    )


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Item S: Chat-Fisher nullspace & task-conflict diagnostic (11:18 + 11:44 PT).")
    ap.add_argument("--mode", choices=("self_test", "run"), required=True)
    ap.add_argument("--grad-batch-size", type=int, default=16)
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
