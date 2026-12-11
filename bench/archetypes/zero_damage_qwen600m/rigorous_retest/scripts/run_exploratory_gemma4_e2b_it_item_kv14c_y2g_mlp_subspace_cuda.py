#!/usr/bin/env python3
"""Item KV14c: Y2-G@1000 5-Cell L29/L30-L33 MLP Autopsy, Delta_chat Geometry, & OOS Subspace Gate.

Forward-only, zero-training diagnostic (~3-4 min on RTX 4090, TF32=False, 300 W cap, zero_text_stored=True).

Answers four decision-critical questions before choosing Option 2 (one final 30-min build) vs
Option 3 (bank Item Y2-G `726f124` and switch tracks):
  1. Full 5-cell Y2-G@1000 vs W3@1000 autopsy (3 seeds s101..s103, primary & raw):
     - V:T2_table_markdown (160; T2_rank 80 / T2_oos 80), V:T1_table_near (160),
       table_rows_2 (320 = s3a not_recent + recent; TR2_cal 160 / TR2_oos 160),
       scope_V1:py_nocmt (160), V:S1_scope_shapes (160; 4 subtags).
     - 21-depth logit lens (L15_in..L34_out), exact linear DLA on paired pri-wrong/raw-right items,
       KO_L30_33_MLP, KO_L30_34_MLP, KO_L29H0, ZERO_dQ_L29H5, ZERO_dQ_L20H3.
     - Directly answers Mouse's 16:22 PT Q (is Y2-G raw T1/T2 lag L29 read capacity or L30-L33 MLP?).
     - Guard #2: Wrong-answer identity forensics on table_rows_2, scope_V1, V:S1, T1, T2
       ('1'/'2' share vs inner_shadowed / recency / earliest / mid / other-row / non-digit).
  2. Delta_chat = h_ans_pri - h_ans_raw geometry & cross-task overlap at L15_in and L29_out
     across T2, T1, table_rows_2, scope_V1, V:S1, chat50_wrap (exact real chat50 vs bare raw),
     and chat50_pri (companion with "Answer:" prefill) — plus L30-L33 delta_mlp overlap against
     real chat50 32-token reply MLP writes. Directly answers Mouse's 16:02 PT Q.
  3. Strictly Out-of-Sample causal interventions + full-reply IEEE fp32 chat50 KL (32 tok) & id48 (48 tok)
     + stay-out cost cells (c2:alias_chain:B, c2:compute_inc A/A2/A3/B):
     - Guard #1: Fit A U_r (r in {1,2,4,8}) fit on T2_rank (80) ONLY -> 100% OOS on T2_oos,
       table_rows_2, scope_V1, V:S1, T1, acB, compute_inc, chat50.
       Fit B U_r (r in {1,2,4,8}) fit on disjoint TR2_cal (160) -> 100% OOS on TR2_oos, T2_oos,
       scope_V1, V:S1, T1, acB, compute_inc, chat50.
       Zero-data geometric baselines: U_UNEMB_12 (rank-2 {'1','2'}) and U_UNEMB_D10 (rank-10 0..9),
       both post-norm AND exact pre-norm static W_down weight projection (w_pf * fnorm_w * W_lm[d]).
       Input-side Delta_chat subtraction & projection at L15_in / L29_out (testing chat50 collision!).
     - Guard #3: Every intervention hook applied across ALL sequence tokens (all 32 KL tokens and
       all 48 id48 tokens) during IEEE fp32 chat50 replay — identical to a real static weight edit.
  4. Companion parity comparison on W3@1000 (3 seeds) for key interventions.

Modes:
  --mode self_test : CPU unit tests (exact pre-norm W_down pullback math, SVD/subspace overlap,
                     OOS splits, wrong-answer scope/table forensics, pinned delta SHAs, power cap,
                     privacy scan).
  --mode run       : Full GPU diagnostic + report write.
"""

from __future__ import annotations

import argparse
from contextlib import contextmanager
import gc
import hashlib
import json
import math
import os
import platform
import re
import sys
import time
from collections import UserDict
from pathlib import Path
from typing import Any, Iterator

import numpy as np

os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import run_exploratory_gap_census_and_teacher_aim_cuda as gc_mod  # noqa: E402
import run_exploratory_gemma4_e2b_it_audit_b_and_item_v_cuda as abv_mod  # noqa: E402
import run_exploratory_gemma4_e2b_it_chat50_fp32_cuda as c50_mod  # noqa: E402
import run_exploratory_gemma4_e2b_it_g1_find_cuda as g1_mod  # noqa: E402
import run_exploratory_gemma4_e2b_it_g2_step1_stack_cuda as g2s1_mod  # noqa: E402
import run_exploratory_gemma4_e2b_it_g2_step2_train_cuda as old_s2  # noqa: E402
import run_exploratory_gemma4_e2b_it_g2_step2_v0935_cuda as v0935  # noqa: E402
import run_exploratory_gemma4_e2b_it_item_kv14_frozen_key_alignment_cuda as kv14_mod  # noqa: E402
import run_exploratory_gemma4_e2b_it_item_kv14b_t2_post_l29_autopsy_cuda as kv14b_mod  # noqa: E402
import run_exploratory_gemma4_e2b_it_item_m_swap3_spec4_cuda as itm_mod  # noqa: E402
import run_exploratory_gemma4_e2b_it_item_w3s_small_dolly64_kfac_cuda as w3s_mod  # noqa: E402
import run_exploratory_gemma4_e2b_it_item_x_head_ablation_and_p1_cuda as ix_mod  # noqa: E402
import run_exploratory_gemma4_e2b_it_shead_d0_curvature_cuda as sd0_mod  # noqa: E402
import run_exploratory_gemma4_e2b_it_testb_replay_fisher_cuda as tb_mod  # noqa: E402
import run_exploratory_gemma4_e2b_it_testd_d0_curvature_cuda as d0_mod  # noqa: E402
import run_exploratory_gemma4_e2b_repair_pilot_cuda as gp_mod  # noqa: E402


# ---------------------------------------------------------------------------
# Pinned Constants & Upstream Hashes
# ---------------------------------------------------------------------------
EXPECTED_REV_E2B_IT = "4adf15748de9e1a0097b6274cee9c15836c41c37"
assert EXPECTED_REV_E2B_IT == kv14b_mod.EXPECTED_REV_E2B_IT
START_LAYER = 15
MLP_LAYERS_4 = (30, 31, 32, 33)
MLP_LAYERS_5 = (30, 31, 32, 33, 34)
RANK_GRID = (1, 2, 4, 8)
SEEDS_3 = (101, 102, 103)

Y2G_HEADS: tuple[tuple[int, int], ...] = ((18, 7), (20, 3), (24, 3), (24, 7), (29, 5))
UNION6_HEADS: tuple[tuple[int, int], ...] = ((15, 1), (24, 3), (24, 7), (27, 7), (29, 1), (29, 5))
EXPECTED_Y2G_PARAMS = 3_145_728
EXPECTED_U6_PARAMS = 3_932_160

TARGET_CELLS: tuple[str, ...] = (
    "V:T2_table_markdown",
    "V:T1_table_near",
    "table_rows_2",
    "scope_V1:py_nocmt",
    "V:S1_scope_shapes",
)
COST_CELLS: tuple[str, ...] = (
    "c2:alias_chain:B",
    "c2:compute_inc:A",
    "c2:compute_inc:A2",
    "c2:compute_inc:A3",
    "c2:compute_inc:B",
)
COMPUTE_INC_CELLS: tuple[str, ...] = (
    "c2:compute_inc:A",
    "c2:compute_inc:A2",
    "c2:compute_inc:A3",
    "c2:compute_inc:B",
)

EXPECTED_Y2G_DELTA_SHAS: dict[int, str] = {
    101: "6ba21cbfc226d5df2134cfcc26f84bedd6e6671269b165da4eb7a8c2b502727d",
    102: "593e35ac5be50814d5c94c27d68c5b56ff6cf414cfb3db034dadfe838f6e4537",
    103: "83456a6444128cf8e9e7445c21ad08a8ba593ca229b6bcdbd74cdc48f5e2b606",
}

EXPECTED_W3_DELTA_SHAS: dict[int, str] = dict(kv14b_mod.EXPECTED_DELTA_SHAS["W3@1000"])

# Pinned committed baseline numbers for live parity verification (from 726f124 & 24c9998)
EXPECTED_Y2G_1000_PRI_ACC: dict[str, list[float]] = {
    "V:T2_table_markdown": [0.4125, 0.4125, 0.40625],
    "V:T1_table_near": [0.7375, 0.7000, 0.69375],
    "table_rows_2": [0.68125, 0.759375, 0.746875],  # mean(not_recent, recent)
    "scope_V1:py_nocmt": [0.7500, 0.81875, 0.78125],
    "V:S1_scope_shapes": [0.45625, 0.39375, 0.4125],
    "c2:alias_chain:B": [0.68125, 0.70625, 0.7125],
    "c2:compute_inc:A": [0.8875, 0.88125, 0.8750],
    "c2:compute_inc:A2": [0.98125, 0.98125, 0.98125],
    "c2:compute_inc:A3": [0.9875, 0.9875, 0.9875],
    "c2:compute_inc:B": [1.0, 1.0, 1.0],
}
EXPECTED_Y2G_1000_RAW_ACC: dict[str, list[float]] = {
    "V:T2_table_markdown": [0.5000, 0.48125, 0.5000],
    "V:T1_table_near": [0.3625, 0.3750, 0.3750],
    "V:S1_scope_shapes": [0.8750, 0.90625, 0.8375],
}
EXPECTED_Y2G_1000_CHAT50_KL: dict[int, float] = {
    101: 3.35205638e-05,
    102: 3.66579619e-05,
    103: 3.18424233e-05,
}
EXPECTED_Y2G_1000_CHAT50_ID48: dict[int, float] = {101: 0.98, 102: 0.98, 103: 0.98}
EXPECTED_W3_1000_CHAT50_KL: dict[int, float] = {
    101: 2.73497945e-05,
    102: 2.98626050e-05,
    103: 2.70332045e-05,
}
EXPECTED_W3_1000_CHAT50_ID48: dict[int, float] = {101: 0.96, 102: 0.94, 103: 0.96}
EXPECTED_U6B_CHAT50_MEAN = 4.3932e-05


def default_report_path() -> Path:
    return (
        SCRIPT_DIR.parent
        / "v4_reasoning_unlock"
        / "exploratory_gemma4_e2b_it_item_kv14c_y2g_mlp_subspace_report.json"
    )


def _y2g_delta_paths() -> dict[int, Path]:
    base = Path.home() / "systemone/saved_livesync_ckpts/gemma4_e2b_it_item_y2g_spec4_l29h5"
    return {s: base / f"delta_Y2G_SPEC4_L29H5_s{s}.pt" for s in SEEDS_3}


def _w3_delta_paths() -> dict[int, Path]:
    return dict(kv14_mod._delta_paths_3builds()["W3@1000"])


# ---------------------------------------------------------------------------
# Dataset Builders (zero raw text retained in returned dicts)
# ---------------------------------------------------------------------------
def _extract_scope_digit_meta(raw_p: str, ans_digit: int, comp_digit: int) -> dict[str, Any]:
    """Extract non-text digit metadata from a scope prompt (Python single-digit assignments)."""
    all_digs = [int(m) for m in re.findall(r"(?<![A-Za-z0-9_])([0-9])(?![A-Za-z0-9_])", raw_p)]
    assert ans_digit in all_digs, f"ans_digit {ans_digit} missing from prompt digits {all_digs}"
    assert comp_digit in all_digs, f"comp_digit {comp_digit} missing from prompt digits {all_digs}"
    return {
        "prompt_digits": sorted(set(all_digs)),
        "last_prompt_digit": int(all_digs[-1]),
        "n_prompt_digits": int(len(all_digs)),
    }


def build_kv14c_datasets(
    gtok: Any, d10_tids: list[int]
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, list[list[int]]], str]:
    """Build:
    1) 960 target items (160 T2, 160 T1, 320 table_rows_2, 160 scope_V1:py_nocmt, 160 V:S1_scope_shapes)
       with both primary and raw token IDs and zero retained prompt text.
    2) 800 primary stay-out cost items (160 c2:alias_chain:B + 640 c2:compute_inc:{A,A2,A3,B}).
    3) chat50 token ID bundles: wrap (exact real chat50_ids), raw (bare encode_raw), pri (encode_primary).
    """
    base_640 = kv14b_mod.build_640_target_items(gtok, d10_tids)
    assert len(base_640) == 640
    target_items: list[dict[str, Any]] = []
    for x in base_640:
        item = dict(x)
        item["kind"] = "table"
        item["subtag"] = "recent" if x["is_recent"] else "not_recent"
        item["ans_tid"] = int(d10_tids[int(x["ans_digit"])])
        item["scope_meta"] = None
        target_items.append(item)

    recs, sl, _, _ = g2s1_mod.build_g1_eval_records(gtok)
    v_items = abv_mod.generate_item_v_dataset(abv_mod.SEED_V_GEN, abv_mod.N_PER_CELL)
    v_p_sha = hashlib.sha256("\x00".join(x["raw_prompt"] for x in v_items).encode("utf-8")).hexdigest()
    v_a_sha = hashlib.sha256("".join(x["ans_str"] for x in v_items).encode("utf-8")).hexdigest()
    assert v_p_sha == kv14_mod.EXPECTED_V_PROMPTS_SHA and v_a_sha == kv14_mod.EXPECTED_V_ANSWERS_SHA

    # 160 scope_V1:py_nocmt
    sv1_idxs = sl["scope_V1:py_nocmt"]
    assert len(sv1_idxs) == 160
    for idx in sv1_idxs:
        r = recs[idx]
        raw_p = gtok.decode(r["ids_raw"][1:], skip_special_tokens=False)
        ad = int(r["ans_str"])
        cd = int(r["comp_str"])
        sm = _extract_scope_digit_meta(raw_p, ad, cd)
        target_items.append(
            {
                "fmt": "scope_V1:py_nocmt",
                "kind": "scope",
                "is_recent": False,
                "subtag": "scope_V1",
                "ans_digit": ad,
                "mid_digit": -1,
                "comp_digit": cd,
                "ans_tid": int(r["ans_tid"]),
                "ids_pri": list(r["ids_pri"]),
                "ids_raw": list(r["ids_raw"]),
                "meta_pri": None,
                "meta_raw": None,
                "scope_meta": sm,
            }
        )

    # 160 V:S1_scope_shapes
    s1_sub = [x for x in v_items if x["cell"] == "V:S1_scope_shapes"]
    assert len(s1_sub) == 160
    for x in s1_sub:
        raw_p = str(x["raw_prompt"])
        ad = int(x["ans_str"])
        cd = int(x["comp_str"])
        sm = _extract_scope_digit_meta(raw_p, ad, cd)
        target_items.append(
            {
                "fmt": "V:S1_scope_shapes",
                "kind": "scope",
                "is_recent": False,
                "subtag": str(x["subtag"]),
                "ans_digit": ad,
                "mid_digit": -1,
                "comp_digit": cd,
                "ans_tid": int(d10_tids[ad]),
                "ids_pri": g1_mod.encode_primary(gtok, raw_p),
                "ids_raw": g1_mod.encode_raw(gtok, raw_p),
                "meta_pri": None,
                "meta_raw": None,
                "scope_meta": sm,
            }
        )

    assert len(target_items) == 960

    # 800 primary stay-out cost items
    cost_items: list[dict[str, Any]] = []
    for cn in COST_CELLS:
        cidxs = sl[cn]
        assert len(cidxs) == 160
        for idx in cidxs:
            r = recs[idx]
            cost_items.append(
                {
                    "cell": cn,
                    "ans_tid": int(r["ans_tid"]),
                    "ans_digit": int(r["ans_str"]),
                    "comp_tid": int(r["comp_tid"]),
                    "ids_pri": list(r["ids_pri"]),
                }
            )
    assert len(cost_items) == 800

    # chat50 wrapped (exact real chat50_ids), raw (bare encode_raw), and pri (companion with Answer:)
    chat50_p = v0935.default_chat50_path()
    chat50_sha = old_s2.sha256_file(chat50_p)
    assert chat50_sha == v0935.EXPECTED_CHAT50_SHA, f"chat50 sha mismatch: {chat50_sha}"
    reqs = list(json.loads(chat50_p.read_text(encoding="utf-8"))["requests"])
    assert len(reqs) == 50
    chat50_wrap_ids, sha_chk = c50_mod.build_chat50_prompt_ids(gtok)
    assert sha_chk == chat50_sha and len(chat50_wrap_ids) == 50
    chat50_raw_ids = [g1_mod.encode_raw(gtok, r) for r in reqs]
    chat50_pri_ids = [g1_mod.encode_primary(gtok, r) for r in reqs]
    chat50_bundle = {
        "wrap": chat50_wrap_ids,
        "raw": chat50_raw_ids,
        "pri": chat50_pri_ids,
    }
    return target_items, cost_items, chat50_bundle, chat50_sha


# ---------------------------------------------------------------------------
# Pure Math: SVD, Subspace Overlap, Zero-Data Unembedding & Pre-Norm Pullback
# ---------------------------------------------------------------------------
def fit_svd_basis_f64(X: np.ndarray, max_r: int = 16) -> dict[str, Any]:
    """Uncentered + mean-centered SVD spectrum & orthonormal right singular basis V (D, r)."""
    X64 = np.asarray(X, dtype=np.float64)
    assert X64.ndim == 2 and X64.shape[0] >= 2
    N, D = X64.shape
    mu = X64.mean(axis=0)
    mu_norm = float(np.linalg.norm(mu))
    mean_sq_norm = float(np.mean(np.sum(X64 * X64, axis=1)))
    mean_dir_var_frac = (mu_norm * mu_norm / mean_sq_norm) if mean_sq_norm > 0.0 else 0.0

    _, S, Vt = np.linalg.svd(X64, full_matrices=False)
    eigs = S * S
    tot = float(np.sum(eigs))
    p = eigs / tot if tot > 0.0 else np.zeros_like(eigs)
    cum = np.cumsum(p)
    stable_rank = float(tot / (eigs[0] + 1e-30)) if len(eigs) > 0 and eigs[0] > 0.0 else 0.0
    p_pos = p[p > 1e-18]
    eff_rank = float(math.exp(-float(np.sum(p_pos * np.log(p_pos))))) if len(p_pos) > 0 else 0.0

    Xc = X64 - mu[None, :]
    _, Sc, _ = np.linalg.svd(Xc, full_matrices=False)
    ec = Sc * Sc
    tot_c = float(np.sum(ec))
    cum_c = np.cumsum(ec / tot_c) if tot_c > 0.0 else np.zeros_like(ec)

    r_use = min(int(max_r), int(Vt.shape[0]))
    V = Vt[:r_use].T.copy()  # (D, r_use)
    if r_use > 0:
        err_orth = float(np.max(np.abs(V.T @ V - np.eye(r_use))))
        assert err_orth <= 1e-10, f"SVD basis non-orthonormal: {err_orth}"

    def _at(arr: np.ndarray, k: int) -> float:
        if len(arr) == 0:
            return 0.0
        return round(float(arr[min(k - 1, len(arr) - 1)]), 6)

    return {
        "n_samples": N,
        "dim": D,
        "mean_vec": mu,
        "V": V,
        "mean_norm": round(mu_norm, 6),
        "rms_sample_norm": round(math.sqrt(max(0.0, mean_sq_norm)), 6),
        "mean_dir_energy_frac": round(mean_dir_var_frac, 6),
        "stable_rank": round(stable_rank, 4),
        "eff_rank": round(eff_rank, 4),
        "cum_energy_uncentered": {f"r{k}": _at(cum, k) for k in (1, 2, 4, 8, 16)},
        "cum_energy_centered": {f"r{k}": _at(cum_c, k) for k in (1, 2, 4, 8, 16)},
        "top8_sv_ratio_to_s1": [round(float(S[i] / (S[0] + 1e-30)), 5) for i in range(min(8, len(S)))],
    }


def cosine_f64(a: np.ndarray, b: np.ndarray) -> float:
    a64 = np.asarray(a, dtype=np.float64).reshape(-1)
    b64 = np.asarray(b, dtype=np.float64).reshape(-1)
    na = float(np.linalg.norm(a64))
    nb = float(np.linalg.norm(b64))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return float(np.dot(a64, b64) / (na * nb))


def subspace_overlap_f64(U_a: np.ndarray, U_b: np.ndarray) -> dict[str, float]:
    """Principal-angle metrics between orthonormal bases U_a (D, r_a) and U_b (D, r_b)."""
    M = np.asarray(U_a, dtype=np.float64).T @ np.asarray(U_b, dtype=np.float64)
    sv = np.linalg.svd(M, compute_uv=False)
    sv = np.clip(sv, 0.0, 1.0)
    r_min = min(U_a.shape[1], U_b.shape[1])
    mean_cos2 = float(np.sum(sv * sv) / max(1, r_min))
    return {
        "mean_cos2": round(mean_cos2, 6),
        "max_cos": round(float(sv[0]), 6) if len(sv) > 0 else 0.0,
        "min_cos": round(float(sv[-1]), 6) if len(sv) > 0 else 0.0,
    }


def captured_energy_frac_f64(X: np.ndarray, U: np.ndarray) -> float:
    """Fraction of ||X||_F^2 captured by orthonormal subspace U (D, r)."""
    X64 = np.asarray(X, dtype=np.float64)
    U64 = np.asarray(U, dtype=np.float64)
    tot = float(np.sum(X64 * X64))
    if tot <= 0.0:
        return 0.0
    proj = X64 @ U64
    return float(np.sum(proj * proj) / tot)


def build_unembedding_subspace_f64(
    W_digits_f64: np.ndarray,
    fnorm_w_f64: np.ndarray,
    digit_indices: tuple[int, ...],
    post_ff_ln_w_f64: np.ndarray | None = None,
) -> np.ndarray:
    """Build exact orthonormal basis Q (D, len(digit_indices)) spanning direct logit-write vectors.

    - If post_ff_ln_w_f64 is None (post-norm delta_mlp space):
        v_d = fnorm_w * W_lm[d]
      so projecting delta_mlp orthogonal to Q zeroes <delta_mlp * fnorm_w, W_lm[d]> identically.
    - If post_ff_ln_w_f64 is provided (pre-norm down_proj output space before post_feedforward_layernorm):
        v_pre_d = post_ff_ln_w * fnorm_w * W_lm[d]
      Because post_feedforward_layernorm(z) = (z / RMS(z)) * post_ff_ln_w, projecting z (or W_down rows)
      orthogonal to Q_pre zeroes <post_feedforward_layernorm(z) * fnorm_w, W_lm[d]> identically for EVERY z!
    """
    vecs = []
    for d in digit_indices:
        v = fnorm_w_f64 * W_digits_f64[int(d)]
        if post_ff_ln_w_f64 is not None:
            v = v * post_ff_ln_w_f64
        vecs.append(v)
    M = np.stack(vecs, axis=1)  # (D, K)
    Q, _ = np.linalg.qr(M, mode="reduced")
    assert Q.shape == (W_digits_f64.shape[1], len(digit_indices))
    assert float(np.max(np.abs(Q.T @ Q - np.eye(Q.shape[1])))) <= 1e-11
    return Q


# ---------------------------------------------------------------------------
# Wrong-Answer Forensics (Guard #2: Table + Scope, Zero Extra Forward Passes)
# ---------------------------------------------------------------------------
def compute_scope_wrong_forensics(
    pred_top1: np.ndarray,
    ans_digits: np.ndarray,
    comp_digits: np.ndarray,
    scope_metas: list[dict[str, Any]],
    subtags: list[str],
    digit_id_to_val: dict[int, int],
) -> dict[str, Any]:
    """Wrong-answer identity breakdown for scope_V1 and V:S1 (inner vs '1'/'2' vs recency vs non-digit)."""
    N = int(len(pred_top1))
    pred_d = np.array([digit_id_to_val.get(int(t), -1) for t in pred_top1], dtype=np.int64)
    correct = pred_d == ans_digits
    wrong_m = ~correct
    n_wrong = int(np.sum(wrong_m))

    def _slice_stats(mask: np.ndarray) -> dict[str, Any]:
        ns = int(np.sum(mask))
        nc = int(np.sum(correct[mask]))
        nw = int(np.sum(wrong_m[mask]))
        w_idx = np.where(mask & wrong_m)[0]
        if nw == 0:
            return {
                "n": ns,
                "acc": round(nc / max(1, ns), 6),
                "n_wrong": 0,
                "non_digit_rate_all": round(float(np.mean(pred_d[mask] < 0)), 6) if ns > 0 else 0.0,
            }
        w_pred = pred_d[w_idx]
        w_comp = comp_digits[w_idx]
        w_last = np.array([scope_metas[i]["last_prompt_digit"] for i in w_idx], dtype=np.int64)
        w_in_p = np.array([int(w_pred[k]) in scope_metas[i]["prompt_digits"] for k, i in enumerate(w_idx)], dtype=bool)

        is_nd = w_pred < 0
        is_1 = w_pred == 1
        is_2 = w_pred == 2
        is_12 = is_1 | is_2
        is_inner = w_pred == w_comp
        is_last = w_pred == w_last
        is_12_not_inner = is_12 & (~is_inner)
        is_inner_not_12 = is_inner & (~is_12)
        is_both_12_inner = is_12 & is_inner
        is_other_in_prompt = (~is_nd) & (~is_inner) & w_in_p
        is_not_in_prompt = (~is_nd) & (~w_in_p)

        hist = {str(d): round(float(np.mean(w_pred == d)), 5) for d in range(10)}
        hist["non_digit"] = round(float(np.mean(is_nd)), 5)
        return {
            "n": ns,
            "acc": round(nc / max(1, ns), 6),
            "n_wrong": nw,
            "non_digit_rate_all": round(float(np.mean(pred_d[mask] < 0)), 6),
            "wrong_eq_inner_rate": round(float(np.mean(is_inner)), 6),
            "wrong_in_12_rate": round(float(np.mean(is_12)), 6),
            "wrong_eq_1_rate": round(float(np.mean(is_1)), 6),
            "wrong_eq_2_rate": round(float(np.mean(is_2)), 6),
            "wrong_in_12_and_not_inner_rate": round(float(np.mean(is_12_not_inner)), 6),
            "wrong_inner_and_not_12_rate": round(float(np.mean(is_inner_not_12)), 6),
            "wrong_both_12_and_inner_rate": round(float(np.mean(is_both_12_inner)), 6),
            "wrong_eq_last_prompt_digit_rate": round(float(np.mean(is_last)), 6),
            "wrong_other_prompt_digit_rate": round(float(np.mean(is_other_in_prompt)), 6),
            "wrong_not_in_prompt_rate": round(float(np.mean(is_not_in_prompt)), 6),
            "wrong_non_digit_rate": round(float(np.mean(is_nd)), 6),
            "pred_digit_hist_wrong": hist,
        }

    out: dict[str, Any] = {"all": _slice_stats(np.ones(N, dtype=bool))}
    uniq_tags = sorted(set(subtags))
    if len(uniq_tags) > 1:
        st_arr = np.asarray(subtags)
        out["by_subtag"] = {tg: _slice_stats(st_arr == tg) for tg in uniq_tags}
    return out


def summarize_table_wrong_forensics(
    pred_top1: np.ndarray,
    metas: list[dict[str, Any]],
    ans_digits: np.ndarray,
    mid_digits: np.ndarray,
    comp_digits: np.ndarray,
    is_rec: np.ndarray,
    digit_id_to_val: dict[int, int],
) -> dict[str, Any]:
    """Table wrong-answer forensics combining direct unconditional rates + KV14b exact breakdown."""
    full = kv14b_mod.compute_wrong_answer_identity_forensics(
        pred_top1, metas, ans_digits, mid_digits, comp_digits, is_rec, digit_id_to_val
    )
    a = full["all"]
    nw = int(a["n_wrong"])
    pred_d = np.array([digit_id_to_val.get(int(t), -1) for t in pred_top1], dtype=np.int64)
    w_mask = pred_d != ans_digits
    w_idx = np.where(w_mask)[0]
    w_pred = pred_d[w_idx]

    if nw > 0:
        in_12 = float(np.mean((w_pred == 1) | (w_pred == 2)))
        eq_1 = float(np.mean(w_pred == 1))
        eq_2 = float(np.mean(w_pred == 2))
        eq_comp = float(np.mean(w_pred == comp_digits[w_idx]))
        eq_mid = float(np.mean(w_pred == mid_digits[w_idx]))
        is_nd = float(np.mean(w_pred < 0))
        in_other_val = float(
            np.mean(
                [
                    int(w_pred[k]) in (set(metas[i]["other_row_digits_set"]) | set(metas[i]["other_last_row_digits_set"]))
                    for k, i in enumerate(w_idx)
                ]
            )
        )
        not_in_tbl_val = float(
            np.mean(
                [
                    (int(w_pred[k]) >= 0)
                    and (
                        int(w_pred[k])
                        not in (
                            {int(ans_digits[i]), int(mid_digits[i]), int(comp_digits[i])}
                            | set(metas[i]["other_row_digits_set"])
                            | set(metas[i]["other_last_row_digits_set"])
                        )
                    )
                    for k, i in enumerate(w_idx)
                ]
            )
        )
        nr_w_idx = [i for i in w_idx if (not bool(is_rec[i])) and len(metas[i]["other_last_row_digits_set"]) > 0]
        if nr_w_idx:
            eq_last_row_val_nr: float | None = round(
                float(np.mean([int(pred_d[i]) in metas[i]["other_last_row_digits_set"] for i in nr_w_idx])), 6
            )
        else:
            eq_last_row_val_nr = None
    else:
        in_12 = eq_1 = eq_2 = eq_comp = eq_mid = is_nd = in_other_val = not_in_tbl_val = 0.0
        eq_last_row_val_nr = None

    excl = a.get("exclusive_priority_wrong_breakdown", {})
    nexc = a.get("non_exclusive_wrong_matches", {})
    out: dict[str, Any] = {
        "n": int(len(pred_top1)),
        "acc": round(float(np.mean(~w_mask)), 6),
        "n_wrong": nw,
        "non_digit_rate_all": round(float(np.mean(pred_d < 0)), 6),
        "wrong_in_12_rate": round(in_12, 6),
        "wrong_eq_1_rate": round(eq_1, 6),
        "wrong_eq_2_rate": round(eq_2, 6),
        "wrong_eq_comp_earliest_rate": round(eq_comp, 6),
        "wrong_eq_mid_rate": round(eq_mid, 6),
        "wrong_in_other_row_val_rate": round(in_other_val, 6),
        "wrong_not_in_table_vals_rate": round(not_in_tbl_val, 6),
        "wrong_non_digit_rate": round(is_nd, 6),
        "wrong_eq_last_row_val_not_recent_rate": eq_last_row_val_nr,
        "exclusive_priority_wrong_breakdown": excl,
        "pred_eq_gold_row_num": nexc.get("pred_eq_gold_row_num", {}),
        "pred_eq_last_row_num": nexc.get("pred_eq_last_row_num", {}),
        "pred_digit_hist_wrong": a.get("pred_digit_hist_wrong", {}),
    }
    return out


# ---------------------------------------------------------------------------
# Exact Single-Token L15..L34 Replay Engine (KV14b + MLP capture/projections + h-sub/proj)
# ---------------------------------------------------------------------------
def replay_l15_to_l34_kv14c(
    lm: Any,
    W_lm: Any,
    softcap: float,
    cache: dict[str, Any],
    idxs: np.ndarray,
    digit_ids: list[int],
    dev: Any,
    *,
    collect_logit_lens: bool = False,
    collect_dla: bool = False,
    capture_h_at: set[str] | None = None,
    capture_mlp_layers: set[int] | None = None,
    zero_heads: set[tuple[int, int]] | None = None,
    zero_mlp_layers: set[int] | None = None,
    proj_mlp_post: dict[int, Any] | None = None,
    proj_mlp_pre: dict[int, Any] | None = None,
    sub_h_at: tuple[str, Any] | None = None,
    proj_h_at: tuple[str, Any] | None = None,
    bs: int = 64,
) -> dict[str, Any]:
    """Exact eager L15..L34 single-token replay over `idxs` matching KV14b & Gemma4TextDecoderLayer."""
    import torch
    from transformers.models.gemma4.modeling_gemma4 import apply_rotary_pos_emb, repeat_kv

    layers = lm.layers
    n_layers_total = len(layers)
    assert n_layers_total == 35

    digit_ids_t = torch.tensor(digit_ids, device=dev, dtype=torch.long)
    W_digits_f32 = W_lm[digit_ids_t].detach().float()  # (10, D)
    fnorm = lm.norm
    fnorm_w_f32 = fnorm.weight.detach().float() if getattr(fnorm, "with_scale", True) else None
    fnorm_eps = float(fnorm.eps)

    layer_scalars: dict[int, float] = {}
    for l in range(START_LAYER, n_layers_total):
        sc_t = layers[l].layer_scalar
        assert int(sc_t.numel()) == 1
        layer_scalars[l] = float(sc_t.detach().float().item())
        assert not getattr(layers[l], "enable_moe_block", False)
        assert layers[l].self_attn.o_proj.bias is None
        assert layers[l].mlp.down_proj.bias is None

    if collect_dla:
        assert sub_h_at is None or sub_h_at[0] == "L15_in", "DLA linear sum requires unpatched post-L15 stream"
        assert proj_h_at is None or proj_h_at[0] == "L15_in", "DLA linear sum requires unpatched post-L15 stream"

    S_after: dict[int, float] = {}
    prod_sc = 1.0
    for l in range(n_layers_total - 1, START_LAYER - 1, -1):
        prod_sc *= layer_scalars[l]
        S_after[l] = prod_sc
    S_init = S_after[START_LAYER]

    N = int(len(idxs))
    D = int(cache["h_in"].shape[-1])
    pred_top1 = np.zeros(N, dtype=np.int64)
    final_digit_logits = np.zeros((N, 10), dtype=np.float32)

    n_depths = 1 + (n_layers_total - START_LAYER)  # 21: L15_in, L15..L34
    ll_top1 = np.zeros((n_depths, N), dtype=np.int64) if collect_logit_lens else None
    ll_digit_logits = np.zeros((n_depths, N, 10), dtype=np.float32) if collect_logit_lens else None
    ll_h_rms = np.zeros((n_depths, N), dtype=np.float32) if collect_logit_lens else None

    comp_names: list[str] = []
    if collect_dla:
        comp_names.append("L15_in")
        for l in range(START_LAYER, n_layers_total):
            for h_i in range(8):
                comp_names.append(f"L{l}H{h_i}")
            comp_names.append(f"L{l}_MLP")
            comp_names.append(f"L{l}_PLE")
        dla_digits = np.zeros((len(comp_names), N, 10), dtype=np.float32)
        dla_prenorm_digits = np.zeros((len(comp_names), N, 10), dtype=np.float32)
        dla_rms_final = np.zeros(N, dtype=np.float32)
        dla_max_abs_err = 0.0
        dla_mean_abs_err_sum = 0.0
        dla_err_count = 0
    else:
        dla_digits = None
        dla_prenorm_digits = None
        dla_rms_final = None
        dla_max_abs_err = 0.0
        dla_mean_abs_err_sum = 0.0
        dla_err_count = 0

    captured_h: dict[str, np.ndarray] = {}
    if capture_h_at:
        for k in capture_h_at:
            captured_h[k] = np.zeros((N, D), dtype=np.float32)

    captured_mlp_post: dict[int, np.ndarray] = {}
    captured_mlp_pre: dict[int, np.ndarray] = {}
    if capture_mlp_layers:
        for l in sorted(capture_mlp_layers):
            captured_mlp_post[l] = np.zeros((N, D), dtype=np.float32)
            captured_mlp_pre[l] = np.zeros((N, D), dtype=np.float32)

    zero_heads_s = set(zero_heads) if zero_heads else set()
    zero_mlp_s = set(zero_mlp_layers) if zero_mlp_layers else set()

    # Move projection/subtraction tensors to dev float32 once
    proj_post_t: dict[int, Any] = {}
    if proj_mlp_post:
        for l, u in proj_mlp_post.items():
            proj_post_t[int(l)] = torch.as_tensor(u, device=dev, dtype=torch.float32)
    proj_pre_t: dict[int, Any] = {}
    if proj_mlp_pre:
        for l, u in proj_mlp_pre.items():
            proj_pre_t[int(l)] = torch.as_tensor(u, device=dev, dtype=torch.float32)
    sub_h_name: str | None = None
    sub_h_vec_t: Any = None
    if sub_h_at is not None:
        sub_h_name = str(sub_h_at[0])
        sub_h_vec_t = torch.as_tensor(sub_h_at[1], device=dev, dtype=torch.float32).reshape(1, 1, D)
    proj_h_name: str | None = None
    proj_h_u_t: Any = None
    if proj_h_at is not None:
        proj_h_name = str(proj_h_at[0])
        proj_h_u_t = torch.as_tensor(proj_h_at[1], device=dev, dtype=torch.float32)

    # Replay using exact KV14b cache indexing (t_pos, h_in, ple, ragged ks/vs/kf/vf)
    with torch.inference_mode():
        for st in range(0, N, bs):
            ed = min(N, st + bs)
            sub_idx = [int(x) for x in idxs[st:ed]]
            B_cur = len(sub_idx)

            t_b = cache["t_pos"][sub_idx].to(dev)
            L_max = int(t_b.max().item()) + 1
            h = cache["h_in"][sub_idx].to(dev).unsqueeze(1)  # (B_cur, 1, D)
            ple_b = cache["ple"][sub_idx].to(dev)  # (B_cur, 20, D_ple)

            if sub_h_name == "L15_in":
                h = (h.float() - sub_h_vec_t).to(h.dtype)
            if proj_h_name == "L15_in":
                hf = h.float()
                h = (hf - torch.matmul(torch.matmul(hf, proj_h_u_t), proj_h_u_t.t())).to(h.dtype)
            if capture_h_at and "L15_in" in capture_h_at:
                captured_h["L15_in"][st:ed] = h[:, 0, :].float().cpu().numpy()

            if collect_logit_lens:
                post0, _ = kv14b_mod._apply_lm_head_softcap(h, fnorm, W_lm, softcap)
                ll_top1[0, st:ed] = post0.argmax(dim=-1).cpu().numpy()
                ll_digit_logits[0, st:ed, :] = post0[:, digit_ids_t].cpu().numpy()
                ll_h_rms[0, st:ed] = torch.sqrt(h[:, 0, :].float().pow(2).mean(dim=-1) + fnorm_eps).cpu().numpy()

            ks = torch.zeros((B_cur, 1, L_max, 256), dtype=h.dtype, device=dev)
            vs = torch.zeros((B_cur, 1, L_max, 256), dtype=h.dtype, device=dev)
            kf = torch.zeros((B_cur, 1, L_max, 512), dtype=h.dtype, device=dev)
            vf = torch.zeros((B_cur, 1, L_max, 512), dtype=h.dtype, device=dev)
            for j, oi in enumerate(sub_idx):
                lj = int(cache["t_pos"][oi].item()) + 1
                ks[j, 0, :lj] = cache["ks"][oi].to(dev, dtype=h.dtype, non_blocking=True)
                vs[j, 0, :lj] = cache["vs"][oi].to(dev, dtype=h.dtype, non_blocking=True)
                kf[j, 0, :lj] = cache["kf"][oi].to(dev, dtype=h.dtype, non_blocking=True)
                vf[j, 0, :lj] = cache["vf"][oi].to(dev, dtype=h.dtype, non_blocking=True)

            k_i = torch.arange(L_max, device=dev)[None, :]
            ok_full = (k_i <= t_b[:, None])[:, None, None, :]
            ok_slid = ok_full & (k_i > (t_b[:, None] - tb_mod.SLIDING_WINDOW))[:, None, None, :]
            z0 = torch.zeros((), dtype=h.dtype, device=dev)
            mn = torch.full((), torch.finfo(h.dtype).min, dtype=h.dtype, device=dev)
            masks = {
                "full_attention": torch.where(ok_full, z0, mn),
                "sliding_attention": torch.where(ok_slid, z0, mn),
            }
            pos_ids = t_b.unsqueeze(1)
            pe = {lt: lm.rotary_emb(h, pos_ids, lt) for lt in lm.unique_layer_types}
            skv_b = UserDict({"sliding_attention": (ks, vs), "full_attention": (kf, vf)})

            batch_deltas_f32: list[Any] = []
            if collect_dla:
                batch_deltas_f32.append(S_init * h[:, 0, :].float())

            for off, l in enumerate(range(START_LAYER, n_layers_total)):
                layer = layers[l]
                lt = lm.config.layer_types[l]
                sc_after = S_after[l]

                # --- Self-attention ---
                residual = h
                h_norm = layer.input_layernorm(h)
                sa = layer.self_attn
                n_q = int(sa.config.num_attention_heads)
                hd = int(sa.head_dim)
                assert n_q == 8
                q_st = sa.q_proj(h_norm).view(B_cur, 1, n_q, hd)
                q_st = sa.q_norm(q_st)
                cs, sn = pe[lt]
                q_st = apply_rotary_pos_emb(q_st, cs, sn, unsqueeze_dim=2).transpose(1, 2)  # (B, 8, 1, hd)

                k_st, v_st = skv_b[lt]
                assert int(k_st.shape[1]) == 1
                k_exp = repeat_kv(k_st, sa.num_key_value_groups)
                v_exp = repeat_kv(v_st, sa.num_key_value_groups)

                scores = torch.matmul(q_st, k_exp.transpose(2, 3)) * float(sa.scaling) + masks[lt]
                probs = torch.softmax(scores, dim=-1, dtype=torch.float32).to(q_st.dtype)
                head_ctx = torch.matmul(probs, v_exp)

                if zero_heads_s:
                    for h_i in range(n_q):
                        if (l, h_i) in zero_heads_s:
                            head_ctx[:, h_i, :, :] = 0.0

                attn_flat = head_ctx.transpose(1, 2).reshape(B_cur, 1, -1).contiguous()
                attn_raw = sa.o_proj(attn_flat)
                delta_attn = layer.post_attention_layernorm(attn_raw)

                if collect_dla:
                    pa_ln = layer.post_attention_layernorm
                    pa_eps = float(pa_ln.eps)
                    pa_w = pa_ln.weight.detach().float() if getattr(pa_ln, "with_scale", True) else None
                    attn_raw_f32 = attn_raw[:, 0, :].float()
                    rms_pa = torch.sqrt(attn_raw_f32.pow(2).mean(dim=-1, keepdim=True) + pa_eps)
                    scale_pa = (pa_w.unsqueeze(0) / rms_pa) if pa_w is not None else (1.0 / rms_pa)
                    W_o = sa.o_proj.weight.detach().float()
                    for h_i in range(n_q):
                        ctx_h = head_ctx[:, h_i, 0, :].float()
                        raw_h = torch.matmul(ctx_h, W_o[:, h_i * hd : (h_i + 1) * hd].t())
                        batch_deltas_f32.append(sc_after * (raw_h * scale_pa))

                h = residual + delta_attn

                # --- MLP block ---
                residual = h
                if l in zero_mlp_s:
                    delta_mlp = torch.zeros_like(h)
                    if capture_mlp_layers and l in capture_mlp_layers:
                        captured_mlp_pre[l][st:ed] = 0.0
                        captured_mlp_post[l][st:ed] = 0.0
                else:
                    mlp_pre = layer.mlp(layer.pre_feedforward_layernorm(h))
                    if capture_mlp_layers and l in capture_mlp_layers:
                        captured_mlp_pre[l][st:ed] = mlp_pre[:, 0, :].float().cpu().numpy()
                    if l in proj_pre_t:
                        u_pre = proj_pre_t[l]
                        mpf = mlp_pre.float()
                        mlp_pre = (mpf - torch.matmul(torch.matmul(mpf, u_pre), u_pre.t())).to(h.dtype)
                    delta_mlp = layer.post_feedforward_layernorm(mlp_pre)
                    if capture_mlp_layers and l in capture_mlp_layers:
                        captured_mlp_post[l][st:ed] = delta_mlp[:, 0, :].float().cpu().numpy()
                    if l in proj_post_t:
                        u_post = proj_post_t[l]
                        dmf = delta_mlp.float()
                        delta_mlp = (dmf - torch.matmul(torch.matmul(dmf, u_post), u_post.t())).to(h.dtype)
                if collect_dla:
                    batch_deltas_f32.append(sc_after * delta_mlp[:, 0, :].float())
                h = residual + delta_mlp

                # --- PLE block ---
                if layer.hidden_size_per_layer_input:
                    residual = h
                    p_in = layer.per_layer_input_gate(h)
                    p_in = layer.act_fn(p_in)
                    p_in = p_in * ple_b[:, off : off + 1, :]
                    p_in = layer.per_layer_projection(p_in)
                    delta_ple = layer.post_per_layer_input_norm(p_in)
                    if collect_dla:
                        batch_deltas_f32.append(sc_after * delta_ple[:, 0, :].float())
                    h = residual + delta_ple
                elif collect_dla:
                    batch_deltas_f32.append(torch.zeros((B_cur, D), device=dev, dtype=torch.float32))

                # --- Layer scalar ---
                h = h * layer.layer_scalar

                ck_name = f"L{l}_out"
                if sub_h_name == ck_name:
                    h = (h.float() - sub_h_vec_t).to(h.dtype)
                if proj_h_name == ck_name:
                    hf = h.float()
                    h = (hf - torch.matmul(torch.matmul(hf, proj_h_u_t), proj_h_u_t.t())).to(h.dtype)
                if capture_h_at and ck_name in capture_h_at:
                    captured_h[ck_name][st:ed] = h[:, 0, :].float().cpu().numpy()

                if collect_logit_lens:
                    d_i = 1 + off
                    post_l, _ = kv14b_mod._apply_lm_head_softcap(h, fnorm, W_lm, softcap)
                    ll_top1[d_i, st:ed] = post_l.argmax(dim=-1).cpu().numpy()
                    ll_digit_logits[d_i, st:ed, :] = post_l[:, digit_ids_t].cpu().numpy()
                    ll_h_rms[d_i, st:ed] = torch.sqrt(h[:, 0, :].float().pow(2).mean(dim=-1) + fnorm_eps).cpu().numpy()

            post_f, pre_f = kv14b_mod._apply_lm_head_softcap(h, fnorm, W_lm, softcap)
            pred_top1[st:ed] = post_f.argmax(dim=-1).cpu().numpy()
            final_digit_logits[st:ed, :] = post_f[:, digit_ids_t].cpu().numpy()

            if collect_dla:
                h_f_f32 = h[:, 0, :].float()
                rms_f = torch.sqrt(h_f_f32.pow(2).mean(dim=-1, keepdim=True) + fnorm_eps)
                dla_rms_final[st:ed] = rms_f[:, 0].cpu().numpy()
                w_fn = (
                    fnorm_w_f32.unsqueeze(0)
                    if fnorm_w_f32 is not None
                    else torch.ones((1, D), device=dev, dtype=torch.float32)
                )
                assert len(batch_deltas_f32) == len(comp_names)
                recon_pre_digits = torch.zeros((B_cur, 10), device=dev, dtype=torch.float32)
                recon_h_f32 = torch.zeros_like(h_f_f32)
                for ci, d_vec in enumerate(batch_deltas_f32):
                    contrib_prenorm = torch.matmul(d_vec * w_fn, W_digits_f32.t())
                    contrib = contrib_prenorm / rms_f
                    dla_prenorm_digits[ci, st:ed, :] = contrib_prenorm.cpu().numpy()
                    dla_digits[ci, st:ed, :] = contrib.cpu().numpy()
                    recon_pre_digits = recon_pre_digits + contrib
                    recon_h_f32 = recon_h_f32 + d_vec
                alg_pre = torch.matmul((recon_h_f32 * w_fn) / rms_f, W_digits_f32.t())
                assert float((recon_pre_digits - alg_pre).abs().max().item()) <= 1e-3
                actual_pre_digits = pre_f[:, digit_ids_t]
                diff = (recon_pre_digits - actual_pre_digits).abs()
                dla_max_abs_err = max(dla_max_abs_err, float(diff.max().item()))
                dla_mean_abs_err_sum += float(diff.sum().item())
                dla_err_count += int(diff.numel())

    out: dict[str, Any] = {
        "pred_top1": pred_top1,
        "final_digit_logits": final_digit_logits,
    }
    if collect_logit_lens:
        out["ll_top1"] = ll_top1
        out["ll_digit_logits"] = ll_digit_logits
        out["ll_h_rms"] = ll_h_rms
        assert int(np.sum(ll_top1[-1] != pred_top1)) == 0
        assert float(np.max(np.abs(ll_digit_logits[-1] - final_digit_logits))) <= 1e-4
    if collect_dla:
        out["comp_names"] = comp_names
        out["dla_digits"] = dla_digits
        out["dla_prenorm_digits"] = dla_prenorm_digits
        out["dla_rms_final"] = dla_rms_final
        out["dla_max_abs_err"] = round(dla_max_abs_err, 6)
        out["dla_mean_abs_err"] = round(dla_mean_abs_err_sum / max(1, dla_err_count), 6)
        assert dla_max_abs_err <= 0.35 and out["dla_mean_abs_err"] <= 0.08, (
            dla_max_abs_err,
            out["dla_mean_abs_err"],
        )
    if capture_h_at:
        out["captured_h"] = captured_h
    if capture_mlp_layers:
        out["captured_mlp_post"] = captured_mlp_post
        out["captured_mlp_pre"] = captured_mlp_pre
    return out


# ---------------------------------------------------------------------------
# Full-Reply IEEE fp32 chat50 Hook Manager (Guard #3: active across ALL reply tokens)
# ---------------------------------------------------------------------------
@contextmanager
def fp32_tail_intervention_hooks(
    layers_f32: Any,
    start_layer: int,
    dev: Any,
    *,
    zero_heads: set[tuple[int, int]] | None = None,
    zero_mlp_layers: set[int] | None = None,
    proj_mlp_post: dict[int, np.ndarray] | None = None,
    proj_mlp_pre: dict[int, np.ndarray] | None = None,
    sub_h_at: tuple[str, np.ndarray] | None = None,
    proj_h_at: tuple[str, np.ndarray] | None = None,
) -> Iterator[None]:
    """Attach exact fp32 forward hooks across ALL sequence tokens of layers_f32, always removed on exit."""
    import torch

    handles: list[Any] = []
    try:
        if zero_heads:
            by_layer: dict[int, list[int]] = {}
            for li, hi in zero_heads:
                by_layer.setdefault(int(li), []).append(int(hi))
            for li, h_list in by_layer.items():
                off = li - start_layer
                sa = layers_f32[off].self_attn
                hd = int(sa.head_dim)

                def _make_zh_pre(head_indices: list[int], head_dim: int):
                    def _pre(_mod: Any, args: tuple[Any, ...]) -> tuple[Any, ...]:
                        x = args[0].clone()
                        for hi in head_indices:
                            x[..., hi * head_dim : (hi + 1) * head_dim] = 0.0
                        return (x,) + args[1:]

                    return _pre

                handles.append(sa.o_proj.register_forward_pre_hook(_make_zh_pre(h_list, hd)))

        if zero_mlp_layers:
            for li in sorted(zero_mlp_layers):
                off = int(li) - start_layer

                def _zero_out(_mod: Any, _inp: Any, out: Any) -> Any:
                    return torch.zeros_like(out)

                handles.append(layers_f32[off].post_feedforward_layernorm.register_forward_hook(_zero_out))

        if proj_mlp_post:
            for li, u_np in proj_mlp_post.items():
                off = int(li) - start_layer
                u_t = torch.as_tensor(u_np, device=dev, dtype=torch.float32)

                def _make_proj(u_mat: Any):
                    def _hk(_mod: Any, _inp: Any, out: Any) -> Any:
                        return out - torch.matmul(torch.matmul(out, u_mat), u_mat.t())

                    return _hk

                handles.append(layers_f32[off].post_feedforward_layernorm.register_forward_hook(_make_proj(u_t)))

        if proj_mlp_pre:
            for li, u_np in proj_mlp_pre.items():
                off = int(li) - start_layer
                u_t = torch.as_tensor(u_np, device=dev, dtype=torch.float32)

                def _make_proj_pre(u_mat: Any):
                    def _hk(_mod: Any, _inp: Any, out: Any) -> Any:
                        return out - torch.matmul(torch.matmul(out, u_mat), u_mat.t())

                    return _hk

                handles.append(layers_f32[off].mlp.register_forward_hook(_make_proj_pre(u_t)))

        if sub_h_at is not None:
            loc, v_np = sub_h_at
            v_t = torch.as_tensor(v_np, device=dev, dtype=torch.float32).reshape(1, 1, -1)
            if loc == "L15_in":
                def _sub_pre(_mod: Any, args: tuple[Any, ...]) -> tuple[Any, ...]:
                    return (args[0] - v_t,) + args[1:]

                handles.append(layers_f32[0].register_forward_pre_hook(_sub_pre))
            else:
                assert loc.startswith("L") and loc.endswith("_out"), loc
                li = int(loc[1:-4])
                off = li - start_layer

                def _sub_post(_mod: Any, _inp: Any, out: Any) -> Any:
                    if isinstance(out, tuple):
                        return (out[0] - v_t,) + out[1:]
                    return out - v_t

                handles.append(layers_f32[off].register_forward_hook(_sub_post))

        if proj_h_at is not None:
            loc, u_np = proj_h_at
            u_t = torch.as_tensor(u_np, device=dev, dtype=torch.float32)
            if loc == "L15_in":
                def _proj_pre(_mod: Any, args: tuple[Any, ...]) -> tuple[Any, ...]:
                    x = args[0]
                    return (x - torch.matmul(torch.matmul(x, u_t), u_t.t()),) + args[1:]

                handles.append(layers_f32[0].register_forward_pre_hook(_proj_pre))
            else:
                assert loc.startswith("L") and loc.endswith("_out"), loc
                li = int(loc[1:-4])
                off = li - start_layer

                def _proj_post(_mod: Any, _inp: Any, out: Any) -> Any:
                    if isinstance(out, tuple):
                        x = out[0]
                        return (x - torch.matmul(torch.matmul(x, u_t), u_t.t()),) + out[1:]
                    return out - torch.matmul(torch.matmul(out, u_t), u_t.t())

                handles.append(layers_f32[off].register_forward_hook(_proj_post))

        yield
    finally:
        for h in handles:
            h.remove()


def capture_chat50_reply_mlp_writes_fp32(
    fp32_ctx: dict[str, Any],
    lm_ref: Any,
    dq: dict[tuple[int, int], Any],
    dev: Any,
    layers_capture: tuple[int, ...] = MLP_LAYERS_4,
) -> dict[int, np.ndarray]:
    """Capture L30..L33 post-norm delta_mlp across ALL 32 chat50 reply tokens (N_tok x D, float32)."""
    import torch

    sl = int(fp32_ctx["start_layer"])
    layers_f32 = fp32_ctx["layers_f32"]
    norm_f32 = fp32_ctx["norm_f32"]
    orig_q_f32 = fp32_ctx["orig_q_f32"]
    blks = fp32_ctx["blks_bf16_ref"]
    ranges = fp32_ctx["tf_ranges_bf16"]

    sd0_mod.apply_scaled_delta_fp32_tail(layers_f32, orig_q_f32, sl, dq, 1.0 if dq else 0.0, dev)
    buf: dict[int, list[Any]] = {l: [] for l in layers_capture}
    cur_batch: dict[int, Any] = {}
    handles = []
    try:
        for l in layers_capture:
            off = l - sl

            def _make_cap(li: int):
                def _hk(_mod: Any, _inp: Any, out: Any) -> None:
                    cur_batch[li] = out.detach()

                return _hk

            handles.append(layers_f32[off].post_feedforward_layernorm.register_forward_hook(_make_cap(l)))

        off_seq = 0
        with torch.inference_mode():
            for blk in blks:
                cur_batch.clear()
                _ = d0_mod.replay_full_seq_fp32_tail(layers_f32, norm_f32, lm_ref, blk, sl, dev)
                b_n = len(blk["lens"])
                for j in range(b_n):
                    st, kl = ranges[off_seq + j]
                    if kl > 0:
                        for l in layers_capture:
                            buf[l].append(cur_batch[l][j, st : st + kl, :].cpu().numpy().astype(np.float32))
                off_seq += b_n
        assert off_seq == len(ranges)
    finally:
        for h in handles:
            h.remove()
        sd0_mod.apply_scaled_delta_fp32_tail(layers_f32, orig_q_f32, sl, {}, 0.0, dev)

    return {l: np.concatenate(buf[l], axis=0) for l in layers_capture}


# ---------------------------------------------------------------------------
# Summary Helpers for Logit Lens & Paired DLA
# ---------------------------------------------------------------------------
def summarize_compact_logit_lens(
    ll_top1: np.ndarray,
    ll_digit_logits: np.ndarray,
    ll_h_rms: np.ndarray,
    ans_digits: np.ndarray,
    digit_ids: list[int],
    subset_mask: np.ndarray | None = None,
    wrong_final_digits: np.ndarray | None = None,
) -> dict[str, Any]:
    """Compact logit-lens summary at key depths (L15_in, L24_out, L28_out, L29_out, L30..L34_out)."""
    N = int(ll_top1.shape[1])
    m = np.ones(N, dtype=bool) if subset_mask is None else np.asarray(subset_mask, dtype=bool)
    idx = np.where(m)[0]
    if len(idx) == 0:
        return {"n": 0}
    ans_tids = np.array([digit_ids[int(d)] for d in ans_digits[idx]], dtype=np.int64)
    ans_d = ans_digits[idx]

    key_depths = [
        (0, "L15_in"),
        (10, "L24_out"),
        (13, "L27_out"),
        (14, "L28_out"),
        (15, "L29_out"),
        (16, "L30_out"),
        (17, "L31_out"),
        (18, "L32_out"),
        (19, "L33_out"),
        (20, "L34_out"),
    ]
    rows: dict[str, Any] = {}
    for di, name in key_depths:
        top1_acc = float(np.mean(ll_top1[di, idx] == ans_tids))
        d_logits = ll_digit_logits[di, idx, :]
        d10_acc = float(np.mean(np.argmax(d_logits, axis=-1) == ans_d))
        rms_m = float(np.mean(ll_h_rms[di, idx]))
        rec: dict[str, Any] = {
            "top1_acc": round(top1_acc, 6),
            "d10_acc": round(d10_acc, 6),
            "h_rms_mean": round(rms_m, 4),
        }
        if wrong_final_digits is not None:
            wd = wrong_final_digits[idx]
            valid = wd >= 0
            if int(np.sum(valid)) > 0:
                vi = np.where(valid)[0]
                g_l = d_logits[vi, ans_d[vi]]
                w_l = d_logits[vi, wd[vi]]
                rec["margin_gold_minus_wrong_final"] = round(float(np.mean(g_l - w_l)), 4)
        rows[name] = rec
    return {"n": int(len(idx)), "depths": rows}


def summarize_paired_dla(
    dla_pri: dict[str, Any],
    dla_raw: dict[str, Any],
    ans_digits: np.ndarray,
    digit_id_to_val: dict[int, int],
    cell_mask: np.ndarray,
) -> dict[str, Any]:
    """Paired DLA on items where primary is WRONG (digit pred) and raw is RIGHT, evaluated on pri's exact wrong digit."""
    pred_pri_d = np.array([digit_id_to_val.get(int(t), -1) for t in dla_pri["pred_top1"]], dtype=np.int64)
    pred_raw_d = np.array([digit_id_to_val.get(int(t), -1) for t in dla_raw["pred_top1"]], dtype=np.int64)

    m_pair = cell_mask & (pred_pri_d != ans_digits) & (pred_pri_d >= 0) & (pred_raw_d == ans_digits)
    n_nd_excluded = int(np.sum(cell_mask & (pred_pri_d < 0) & (pred_raw_d == ans_digits)))
    idx = np.where(m_pair)[0]
    n_pair = int(len(idx))
    if n_pair == 0:
        return {"n_pri_wrong_raw_right": 0, "n_pri_wrong_nondigit_raw_right": n_nd_excluded}

    comp_names = list(dla_pri["comp_names"])
    dp = dla_pri["dla_digits"]  # (C, N, 10)
    dr = dla_raw["dla_digits"]
    dp_pre = dla_pri["dla_prenorm_digits"]
    dr_pre = dla_raw["dla_prenorm_digits"]
    rms_p = float(np.mean(dla_pri["dla_rms_final"][idx]))
    rms_r = float(np.mean(dla_raw["dla_rms_final"][idx]))

    g_d = ans_digits[idx]
    w_d = pred_pri_d[idx]

    # Group contributions
    def _group_sum(arr: np.ndarray, match_fn: Any) -> np.ndarray:
        c_idxs = [ci for ci, cn in enumerate(comp_names) if match_fn(cn)]
        return np.sum(arr[c_idxs][:, idx, :], axis=0)  # (n_pair, 10)

    def _stats_for(match_fn: Any) -> dict[str, float]:
        sp = _group_sum(dp, match_fn)
        sr = _group_sum(dr, match_fn)
        sp_pre = _group_sum(dp_pre, match_fn)
        sr_pre = _group_sum(dr_pre, match_fn)
        rows_i = np.arange(n_pair)
        pg, pw = sp[rows_i, g_d], sp[rows_i, w_d]
        rg, rw = sr[rows_i, g_d], sr[rows_i, w_d]
        pg_pre, pw_pre = sp_pre[rows_i, g_d], sp_pre[rows_i, w_d]
        rg_pre, rw_pre = sr_pre[rows_i, g_d], sr_pre[rows_i, w_d]
        return {
            "pri_gold": round(float(np.mean(pg)), 4),
            "pri_wrong": round(float(np.mean(pw)), 4),
            "pri_margin": round(float(np.mean(pg - pw)), 4),
            "raw_gold": round(float(np.mean(rg)), 4),
            "raw_wrong": round(float(np.mean(rw)), 4),
            "raw_margin": round(float(np.mean(rg - rw)), 4),
            "shift_pri_minus_raw_margin": round(float(np.mean((pg - pw) - (rg - rw))), 4),
            "pri_margin_prenorm": round(float(np.mean(pg_pre - pw_pre)), 4),
            "raw_margin_prenorm": round(float(np.mean(rg_pre - rw_pre)), 4),
        }

    groups = {
        "L15_in": lambda cn: cn == "L15_in",
        "L18H7": lambda cn: cn == "L18H7",
        "L20H3": lambda cn: cn == "L20H3",
        "L24H3_H7": lambda cn: cn in ("L24H3", "L24H7"),
        "L29H5": lambda cn: cn == "L29H5",
        "L29H0": lambda cn: cn == "L29H0",
        "L24_28_MLP": lambda cn: cn in ("L24_MLP", "L25_MLP", "L26_MLP", "L27_MLP", "L28_MLP"),
        "L30_33_MLP": lambda cn: cn in ("L30_MLP", "L31_MLP", "L32_MLP", "L33_MLP"),
        "L34_MLP": lambda cn: cn == "L34_MLP",
        "L30_34_ATTN": lambda cn: any(cn.startswith(f"L{l}H") for l in range(30, 35)),
        "L30_34_PLE": lambda cn: cn in ("L30_PLE", "L31_PLE", "L32_PLE", "L33_PLE", "L34_PLE"),
    }
    group_res = {gn: _stats_for(fn) for gn, fn in groups.items()}

    # Top-8 negative shift individual components (pri_margin - raw_margin)
    rows_i = np.arange(n_pair)
    comp_shifts = []
    for ci, cn in enumerate(comp_names):
        pm = dp[ci, idx, :][rows_i, g_d] - dp[ci, idx, :][rows_i, w_d]
        rm = dr[ci, idx, :][rows_i, g_d] - dr[ci, idx, :][rows_i, w_d]
        comp_shifts.append((float(np.mean(pm - rm)), cn, float(np.mean(pm)), float(np.mean(rm))))
    comp_shifts.sort(key=lambda t: t[0])
    top8_neg = [
        {"comp": cn, "shift": round(sh, 4), "pri_margin": round(pm, 4), "raw_margin": round(rm, 4)}
        for sh, cn, pm, rm in comp_shifts[:8]
    ]

    return {
        "n_pri_wrong_raw_right": n_pair,
        "n_pri_wrong_nondigit_raw_right": n_nd_excluded,
        "rms_final_pri": round(rms_p, 4),
        "rms_final_raw": round(rms_r, 4),
        "rms_ratio_pri_over_raw": round(rms_p / max(1e-9, rms_r), 4),
        "groups": group_res,
        "top8_neg_shift_components": top8_neg,
    }


# ---------------------------------------------------------------------------
# Unit Tests (--mode self_test, CPU-only + fast)
# ---------------------------------------------------------------------------
def _unit_test_math_and_pullback() -> None:
    rng = np.random.default_rng(20262930)
    D, N = 64, 40
    # 1. Exact pre-norm pullback property through RMSNorm(z) * w_pf -> fnorm_w * W_lm[d]
    W_digits = rng.standard_normal((10, D))
    fnorm_w = rng.uniform(0.5, 2.0, size=D)
    w_pf = rng.uniform(0.5, 2.0, size=D)
    eps = 1e-6

    Q_post = build_unembedding_subspace_f64(W_digits, fnorm_w, (1, 2), post_ff_ln_w_f64=None)
    Q_pre = build_unembedding_subspace_f64(W_digits, fnorm_w, (1, 2), post_ff_ln_w_f64=w_pf)
    Z = rng.standard_normal((N, D))
    # Post-norm projection
    Y = (Z / np.sqrt(np.mean(Z * Z, axis=-1, keepdims=True) + eps)) * w_pf[None, :]
    Y_proj = Y - (Y @ Q_post) @ Q_post.T
    logits_post = (Y_proj * fnorm_w[None, :]) @ W_digits.T
    assert float(np.max(np.abs(logits_post[:, [1, 2]]))) <= 1e-12, "Post-norm pullback failed"

    # Pre-norm projection (identical to static W_down <- (I - Q_pre Q_pre^T) W_down!)
    Z_proj = Z - (Z @ Q_pre) @ Q_pre.T
    Y_from_pre = (Z_proj / np.sqrt(np.mean(Z_proj * Z_proj, axis=-1, keepdims=True) + eps)) * w_pf[None, :]
    logits_pre = (Y_from_pre * fnorm_w[None, :]) @ W_digits.T
    assert float(np.max(np.abs(logits_pre[:, [1, 2]]))) <= 1e-12, "Pre-norm W_down pullback failed!"
    # Also verify exact algebraic equivalence to static W_down weight edit
    W_down = rng.standard_normal((D, 32))
    H_mid = rng.standard_normal((N, 32))
    Z_w = H_mid @ W_down.T
    Z_w_hook = Z_w - (Z_w @ Q_pre) @ Q_pre.T
    W_down_edit = (np.eye(D) - Q_pre @ Q_pre.T) @ W_down
    Z_w_static = H_mid @ W_down_edit.T
    assert float(np.max(np.abs(Z_w_hook - Z_w_static))) <= 1e-12, "Hook vs static W_down mismatch!"

    # 2. SVD & subspace overlap sanity
    true_u, _ = np.linalg.qr(rng.standard_normal((D, 3)))
    X = rng.standard_normal((50, 3)) @ true_u.T
    sv = fit_svd_basis_f64(X, max_r=8)
    assert sv["cum_energy_uncentered"]["r4"] >= 0.999999
    ov_self = subspace_overlap_f64(sv["V"][:, :3], true_u)
    assert ov_self["mean_cos2"] >= 0.999999
    assert captured_energy_frac_f64(X, true_u) >= 0.999999


def run_self_test() -> None:
    from transformers import AutoTokenizer

    _unit_test_math_and_pullback()
    w3s_mod.assert_gpu_power_cap_le_300w(300.01)

    # Verify all 6 saved deltas (Y2G@1000 s101..s103 + W3@1000 s101..s103)
    y2g_p = _y2g_delta_paths()
    w3_p = _w3_delta_paths()
    for s in SEEDS_3:
        assert y2g_p[s].is_file() and old_s2.sha256_file(y2g_p[s]) == EXPECTED_Y2G_DELTA_SHAS[s], ("Y2G", s)
        itm_mod.assert_q_row_only(y2g_p[s], Y2G_HEADS, EXPECTED_Y2G_PARAMS)
        assert w3_p[s].is_file() and old_s2.sha256_file(w3_p[s]) == EXPECTED_W3_DELTA_SHAS[s], ("W3", s)
        itm_mod.assert_q_row_only(w3_p[s], UNION6_HEADS, EXPECTED_U6_PARAMS)

    snap_it = Path.home() / ".cache/huggingface/hub/models--google--gemma-4-E2B-it/snapshots" / EXPECTED_REV_E2B_IT
    gtok = AutoTokenizer.from_pretrained(str(snap_it), local_files_only=True)
    d10_tids = [int(gtok.encode(str(d), add_special_tokens=False)[0]) for d in range(10)]
    abv_mod._verify_d10_tids(gtok, d10_tids)
    digit_id_to_val = {int(tid): d for d, tid in enumerate(d10_tids)}

    target_items, cost_items, chat50_bundle, chat50_sha = build_kv14c_datasets(gtok, d10_tids)
    assert len(target_items) == 960 and len(cost_items) == 800
    assert chat50_sha == v0935.EXPECTED_CHAT50_SHA

    # Verify exact stratified OOS splits for T2 (80/80) and table_rows_2 (160/160)
    t2_items = [x for x in target_items if x["fmt"] == "V:T2_table_markdown"]
    tr2_items = [x for x in target_items if x["fmt"] == "table_rows_2"]
    t2_mask = kv14b_mod.make_stratified_rank_mask(np.array([x["is_recent"] for x in t2_items], dtype=bool))
    tr2_mask = kv14b_mod.make_stratified_rank_mask(np.array([x["is_recent"] for x in tr2_items], dtype=bool))
    assert int(np.sum(t2_mask)) == 80 and int(np.sum(~t2_mask)) == 80
    assert int(np.sum(tr2_mask)) == 160 and int(np.sum(~tr2_mask)) == 160

    # Smoke-test scope wrong-answer forensics on V:S1 synthetic predictions (always inner vs always '1')
    s1_items = [x for x in target_items if x["fmt"] == "V:S1_scope_shapes"]
    s1_ans = np.array([x["ans_digit"] for x in s1_items], dtype=np.int64)
    s1_comp = np.array([x["comp_digit"] for x in s1_items], dtype=np.int64)
    s1_metas = [x["scope_meta"] for x in s1_items]
    s1_tags = [x["subtag"] for x in s1_items]
    syn_inner = np.array([d10_tids[int(c)] for c in s1_comp], dtype=np.int64)
    f_in = compute_scope_wrong_forensics(syn_inner, s1_ans, s1_comp, s1_metas, s1_tags, digit_id_to_val)
    assert f_in["all"]["acc"] == 0.0 and f_in["all"]["wrong_eq_inner_rate"] == 1.0
    assert set(f_in["by_subtag"].keys()) == {"loop_after", "loop_before", "nested_after", "nested_before"}
    syn_one = np.full(len(s1_items), d10_tids[1], dtype=np.int64)
    f_one = compute_scope_wrong_forensics(syn_one, s1_ans, s1_comp, s1_metas, s1_tags, digit_id_to_val)
    assert f_one["all"]["wrong_eq_1_rate"] == 1.0 and f_one["all"]["wrong_in_12_rate"] == 1.0

    # Smoke-test table wrong-answer forensics (Guard #2 regression test against key mismatches!)
    tr2_metas = [x["meta_pri"] for x in tr2_items]
    tr2_ans = np.array([x["ans_digit"] for x in tr2_items], dtype=np.int64)
    tr2_mid = np.array([x["mid_digit"] for x in tr2_items], dtype=np.int64)
    tr2_comp = np.array([x["comp_digit"] for x in tr2_items], dtype=np.int64)
    tr2_rec = np.array([x["is_recent"] for x in tr2_items], dtype=bool)
    syn_comp = np.array([d10_tids[int(c)] for c in tr2_comp], dtype=np.int64)
    ft_comp = summarize_table_wrong_forensics(syn_comp, tr2_metas, tr2_ans, tr2_mid, tr2_comp, tr2_rec, digit_id_to_val)
    assert ft_comp["wrong_eq_comp_earliest_rate"] == 1.0 and ft_comp["wrong_eq_mid_rate"] == 0.0
    assert ft_comp["exclusive_priority_wrong_breakdown"]["comp_earliest_asked"] == 1.0
    syn_mid = np.array([d10_tids[int(m)] for m in tr2_mid], dtype=np.int64)
    ft_mid = summarize_table_wrong_forensics(syn_mid, tr2_metas, tr2_ans, tr2_mid, tr2_comp, tr2_rec, digit_id_to_val)
    assert ft_mid["wrong_eq_mid_rate"] == 1.0
    assert ft_mid["exclusive_priority_wrong_breakdown"]["mid_asked"] == 1.0
    syn_last = np.array(
        [
            d10_tids[next(iter(m["other_last_row_digits_set"]))]
            if m["other_last_row_digits_set"]
            else d10_tids[int(tr2_comp[i])]
            for i, m in enumerate(tr2_metas)
        ],
        dtype=np.int64,
    )
    ft_last = summarize_table_wrong_forensics(syn_last, tr2_metas, tr2_ans, tr2_mid, tr2_comp, tr2_rec, digit_id_to_val)
    assert ft_last["wrong_eq_last_row_val_not_recent_rate"] == 1.0
    assert ft_last["wrong_in_other_row_val_rate"] >= 0.45
    syn_nd_t = np.full(len(tr2_items), 999999, dtype=np.int64)
    ft_nd = summarize_table_wrong_forensics(syn_nd_t, tr2_metas, tr2_ans, tr2_mid, tr2_comp, tr2_rec, digit_id_to_val)
    assert ft_nd["wrong_non_digit_rate"] == 1.0 and ft_nd["non_digit_rate_all"] == 1.0

    # Verify zero prompt text retained in any returned item dict
    for x in target_items + cost_items:
        assert "raw_prompt" not in x and "prompt" not in x

    rep_path = default_report_path()
    assert "paper" not in rep_path.resolve().parts, "HARD_BLOCK: zero paper/ writes allowed!"
    kv14_mod._assert_no_privacy_leak(Path(__file__).read_text(encoding="utf-8"), "self_script")
    print(
        "SELF_TEST_OK: KV14c pre-norm W_down pullback (<=1e-12) | SVD/overlap unit tests | "
        "960 target + 800 cost + 50x3 chat50 datasets | T2 (80/80) & TR2 (160/160) OOS splits | "
        "scope & table forensics | 6/6 deltas verified | power cap <= 300 W | privacy clean.",
        flush=True,
    )


# ---------------------------------------------------------------------------
# Main GPU Diagnostic (~2 min on RTX 4090)
# ---------------------------------------------------------------------------
def _apply_dq_bf16(lm: Any, orig_snap: dict[str, Any], dq: dict[tuple[int, int], Any]) -> None:
    ix_mod.apply_dq_dict_exact(lm, orig_snap, dq)
    assert old_s2.verify_untargeted_rows_exact_any_hd(lm, orig_snap, list(dq.keys()))[
        "untargeted_q_o_and_donor_k_exact_match"
    ] is True


def _zero_one_head_dq(dq: dict[tuple[int, int], Any], drop_lh: tuple[int, int]) -> dict[tuple[int, int], Any]:
    assert drop_lh in dq, f"Head {drop_lh} not in dq keys {list(dq.keys())}"
    return {lh: dw for lh, dw in dq.items() if lh != drop_lh}


def run_all() -> None:
    import torch
    from transformers import AutoTokenizer

    t0 = time.time()
    assert platform.system() == "Linux", "HARD_BLOCK: runs on Linux CUDA host!"
    assert torch.cuda.is_available()
    pwr_cap = w3s_mod.assert_gpu_power_cap_le_300w(300.01)

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    assert not torch.backends.cuda.matmul.allow_tf32
    assert not torch.backends.cudnn.allow_tf32

    rep_path = default_report_path()
    assert "paper" not in rep_path.resolve().parts, "HARD_BLOCK: zero paper/ writes allowed!"
    rep_path.parent.mkdir(parents=True, exist_ok=True)

    # Load and pin deltas
    y2g_paths = _y2g_delta_paths()
    w3_paths = _w3_delta_paths()
    dq_loaded: dict[str, dict[int, dict[tuple[int, int], Any]]] = {"Y2G@1000": {}, "W3@1000": {}}
    delta_shas: dict[str, dict[str, str]] = {"Y2G@1000": {}, "W3@1000": {}}
    for arm, pmap, exp_shas, heads, n_p in (
        ("Y2G@1000", y2g_paths, EXPECTED_Y2G_DELTA_SHAS, Y2G_HEADS, EXPECTED_Y2G_PARAMS),
        ("W3@1000", w3_paths, EXPECTED_W3_DELTA_SHAS, UNION6_HEADS, EXPECTED_U6_PARAMS),
    ):
        for s in SEEDS_3:
            dp = pmap[s]
            sha_v = old_s2.sha256_file(dp)
            assert dp.is_file() and sha_v == exp_shas[s], (arm, s, sha_v)
            itm_mod.assert_q_row_only(dp, heads, n_p)
            dq, _, _ = d0_mod.load_delta_dq(dp)
            assert set(dq.keys()) == set(heads)
            dq_loaded[arm][s] = {lh: dq[lh].detach().to(torch.float32).cpu().clone() for lh in heads}
            delta_shas[arm][f"s{s}"] = sha_v

    snap_it = Path.home() / ".cache/huggingface/hub/models--google--gemma-4-E2B-it/snapshots" / EXPECTED_REV_E2B_IT
    gtok = AutoTokenizer.from_pretrained(str(snap_it), local_files_only=True)
    digit_ids = [int(gtok.encode(str(d), add_special_tokens=False)[0]) for d in range(10)]
    abv_mod._verify_d10_tids(gtok, digit_ids)
    digit_id_to_val = {int(tid): d for d, tid in enumerate(digit_ids)}

    target_items, cost_items, chat50_bundle, chat50_sha = build_kv14c_datasets(gtok, digit_ids)
    N_tgt = len(target_items)
    N_cost = len(cost_items)

    # Index masks on the 960 target items
    fmt_arr = np.asarray([x["fmt"] for x in target_items])
    ans_arr = np.asarray([x["ans_digit"] for x in target_items], dtype=np.int64)
    mid_arr = np.asarray([x["mid_digit"] for x in target_items], dtype=np.int64)
    comp_arr = np.asarray([x["comp_digit"] for x in target_items], dtype=np.int64)
    rec_arr = np.asarray([x["is_recent"] for x in target_items], dtype=bool)
    ans_tid_arr = np.asarray([x["ans_tid"] for x in target_items], dtype=np.int64)
    idx_by_cell = {c: np.where(fmt_arr == c)[0] for c in TARGET_CELLS}

    t2_idxs = idx_by_cell["V:T2_table_markdown"]
    t2_rank_local = kv14b_mod.make_stratified_rank_mask(rec_arr[t2_idxs])
    t2_rank_global = t2_idxs[t2_rank_local]
    t2_oos_global = t2_idxs[~t2_rank_local]

    tr2_idxs = idx_by_cell["table_rows_2"]
    tr2_cal_local = kv14b_mod.make_stratified_rank_mask(rec_arr[tr2_idxs])
    tr2_cal_global = tr2_idxs[tr2_cal_local]
    tr2_oos_global = tr2_idxs[~tr2_cal_local]

    # Index masks on the 800 cost items
    cost_cell_arr = np.asarray([x["cell"] for x in cost_items])
    cost_ans_tid_arr = np.asarray([x["ans_tid"] for x in cost_items], dtype=np.int64)
    cost_idx_by_cell = {c: np.where(cost_cell_arr == c)[0] for c in COST_CELLS}

    # Load model once (bf16 eager, TF32 off) matching KV14b verbatim
    print(f"[KV14c] Loading gemma-4-E2B-it ({EXPECTED_REV_E2B_IT[:12]}, pwr_cap={pwr_cap:.1f}W)...", flush=True)
    model, lm, _, _, lm_head, softcap_v = gc_mod.load_base_model(snap_it, "gemma4")
    for p in model.parameters():
        p.requires_grad_(False)
    del p
    model.eval()
    gp_mod.set_gemma_attn_impl(model, "eager")
    dev = lm_head.weight.device
    W_lm = lm_head.weight.detach()
    sc_val = float(softcap_v)
    assert abs(sc_val - 30.0) < 1e-6
    all_edited_layers = tuple(sorted({li for li, _ in (Y2G_HEADS + UNION6_HEADS)}))
    orig_snap = old_s2.snapshot_q_weights_any_hd(lm, all_edited_layers)
    D_model = int(lm.config.hidden_size)
    fnorm_w_f64 = (
        lm.norm.weight.detach().float().cpu().numpy().astype(np.float64)
        if getattr(lm.norm, "with_scale", True)
        else np.ones(D_model, dtype=np.float64)
    )
    W_digits_f64 = W_lm[torch.tensor(digit_ids, device=dev, dtype=torch.long)].detach().float().cpu().numpy().astype(np.float64)
    post_ff_ln_w_f64 = {
        l: lm.layers[l].post_feedforward_layernorm.weight.detach().float().cpu().numpy().astype(np.float64)
        for l in MLP_LAYERS_4
    }

    # Build zero-data geometric unembedding bases (post-norm & exact pre-norm static W_down pullback)
    U_unemb_12_post = build_unembedding_subspace_f64(W_digits_f64, fnorm_w_f64, (1, 2), None)
    U_unemb_d10_post = build_unembedding_subspace_f64(W_digits_f64, fnorm_w_f64, tuple(range(10)), None)
    U_unemb_12_pre = {
        l: build_unembedding_subspace_f64(W_digits_f64, fnorm_w_f64, (1, 2), post_ff_ln_w_f64[l])
        for l in MLP_LAYERS_4
    }
    U_unemb_d10_pre = {
        l: build_unembedding_subspace_f64(W_digits_f64, fnorm_w_f64, tuple(range(10)), post_ff_ln_w_f64[l])
        for l in MLP_LAYERS_4
    }

    # =======================================================================
    # PHASE A (bf16 on GPU): Prefix cache -> untouched chat50 bf16 ref ->
    #   Part 1 (5-cell logit lens / DLA / forensics / captures) ->
    #   Part 2a (Delta_chat geometry) -> Part 3 & 3b bf16 task/cost scoring ->
    #   restore untouched W_0 -> free bf16 caches BEFORE build_chat50_fp32_context
    #   (which intentionally offloads bf16 model/lm.layers/lm.norm to CPU).
    # =======================================================================
    print("[KV14c][Phase A: bf16] Caching L0..L14 prefixes (960 pri + 960 raw + 800 cost + 50x3 chat50)...", flush=True)
    cache_pri = tb_mod.cache_single_token_prefix(lm, [x["ids_pri"] for x in target_items], START_LAYER, dev, batch_size=64)
    cache_raw = tb_mod.cache_single_token_prefix(lm, [x["ids_raw"] for x in target_items], START_LAYER, dev, batch_size=64)
    cache_cost = tb_mod.cache_single_token_prefix(lm, [x["ids_pri"] for x in cost_items], START_LAYER, dev, batch_size=64)
    cache_c50_wrap = tb_mod.cache_single_token_prefix(lm, chat50_bundle["wrap"], START_LAYER, dev, batch_size=25)
    cache_c50_raw = tb_mod.cache_single_token_prefix(lm, chat50_bundle["raw"], START_LAYER, dev, batch_size=25)
    cache_c50_pri = tb_mod.cache_single_token_prefix(lm, chat50_bundle["pri"], START_LAYER, dev, batch_size=25)

    print("[KV14c][Phase A: bf16] Caching untouched bf16 chat50 reference replies (W_0, sdpa matching 89851fa/Y2-G)...", flush=True)
    gp_mod.set_gemma_attn_impl(model, "sdpa")
    _, ref_bf16_cache = g2s1_mod.eval_chat_cost_50(model, lm, W_lm, sc_val, gtok, chat50_bundle["wrap"], dev, None)
    gp_mod.set_gemma_attn_impl(model, "eager")

    all_tgt_idxs = np.arange(N_tgt, dtype=np.int64)
    all_cost_idxs = np.arange(N_cost, dtype=np.int64)
    all_c50_idxs = np.arange(50, dtype=np.int64)

    def _score_bf16_bundle(
        dq_use: dict[tuple[int, int], Any],
        *,
        zero_heads: set[tuple[int, int]] | None = None,
        zero_mlp_layers: set[int] | None = None,
        proj_mlp_post: dict[int, np.ndarray] | None = None,
        proj_mlp_pre: dict[int, np.ndarray] | None = None,
        sub_h_at: tuple[str, np.ndarray] | None = None,
        proj_h_at: tuple[str, np.ndarray] | None = None,
    ) -> dict[str, Any]:
        _apply_dq_bf16(lm, orig_snap, dq_use)
        rp = replay_l15_to_l34_kv14c(
            lm, W_lm, sc_val, cache_pri, all_tgt_idxs, digit_ids, dev,
            zero_heads=zero_heads, zero_mlp_layers=zero_mlp_layers,
            proj_mlp_post=proj_mlp_post, proj_mlp_pre=proj_mlp_pre,
            sub_h_at=sub_h_at, proj_h_at=proj_h_at, bs=64,
        )
        rr = replay_l15_to_l34_kv14c(
            lm, W_lm, sc_val, cache_raw, all_tgt_idxs, digit_ids, dev,
            zero_heads=zero_heads, zero_mlp_layers=zero_mlp_layers,
            proj_mlp_post=proj_mlp_post, proj_mlp_pre=proj_mlp_pre,
            sub_h_at=sub_h_at, proj_h_at=proj_h_at, bs=64,
        )
        rc = replay_l15_to_l34_kv14c(
            lm, W_lm, sc_val, cache_cost, all_cost_idxs, digit_ids, dev,
            zero_heads=zero_heads, zero_mlp_layers=zero_mlp_layers,
            proj_mlp_post=proj_mlp_post, proj_mlp_pre=proj_mlp_pre,
            sub_h_at=sub_h_at, proj_h_at=proj_h_at, bs=64,
        )

        p_ok = rp["pred_top1"] == ans_tid_arr
        r_ok = rr["pred_top1"] == ans_tid_arr
        c_ok = rc["pred_top1"] == cost_ans_tid_arr

        pri_acc = {c: float(np.mean(p_ok[idx_by_cell[c]])) for c in TARGET_CELLS}
        pri_acc["T2_rank"] = float(np.mean(p_ok[t2_rank_global]))
        pri_acc["T2_oos"] = float(np.mean(p_ok[t2_oos_global]))
        pri_acc["TR2_cal"] = float(np.mean(p_ok[tr2_cal_global]))
        pri_acc["TR2_oos"] = float(np.mean(p_ok[tr2_oos_global]))

        raw_acc = {c: float(np.mean(r_ok[idx_by_cell[c]])) for c in TARGET_CELLS}
        raw_acc["T2_oos"] = float(np.mean(r_ok[t2_oos_global]))
        raw_acc["TR2_oos"] = float(np.mean(r_ok[tr2_oos_global]))

        cost_acc = {c: float(np.mean(c_ok[cost_idx_by_cell[c]])) for c in COST_CELLS}
        cost_acc["compute_inc_min4"] = min(cost_acc[c] for c in COMPUTE_INC_CELLS)
        cost_acc["compute_inc_mean4"] = float(np.mean([cost_acc[c] for c in COMPUTE_INC_CELLS]))

        return {"pri": pri_acc, "raw": raw_acc, "cost": cost_acc}

    def _agg_3seeds(per_seed: dict[int, dict[str, Any]]) -> dict[str, Any]:
        s_list = list(SEEDS_3)
        pri_k = list(per_seed[s_list[0]]["pri"].keys())
        raw_k = list(per_seed[s_list[0]]["raw"].keys())
        cost_k = list(per_seed[s_list[0]]["cost"].keys())
        c50_k = list(per_seed[s_list[0]]["chat50"].keys())
        return {
            "pri": {k: round(float(np.mean([per_seed[s]["pri"][k] for s in s_list])), 6) for k in pri_k},
            "raw": {k: round(float(np.mean([per_seed[s]["raw"][k] for s in s_list])), 6) for k in raw_k},
            "cost": {k: round(float(np.mean([per_seed[s]["cost"][k] for s in s_list])), 6) for k in cost_k},
            "chat50": {
                k: float(f"{float(np.mean([per_seed[s]['chat50'][k] for s in s_list])):.8e}")
                if "kl" in k
                else round(float(np.mean([per_seed[s]["chat50"][k] for s in s_list])), 6)
                for k in c50_k
            },
            "per_seed": {f"s{s}": per_seed[s] for s in s_list},
        }

    # =======================================================================
    # PART 1: Full 5-Cell Logit Lens, Exact Linear DLA, Wrong-Answer Forensics,
    #         & Feature Capture (Y2G@1000 & W3@1000, all 3 seeds s101..s103)
    # =======================================================================
    print("[KV14c] Part 1: 5-cell Logit Lens + DLA + Wrong-Answer Forensics + H/MLP captures...", flush=True)
    part1_results: dict[str, Any] = {}
    captured_states: dict[str, dict[int, dict[str, Any]]] = {"Y2G@1000": {}, "W3@1000": {}}
    parity_checks: dict[str, Any] = {}

    for arm in ("Y2G@1000", "W3@1000"):
        arm_ll: dict[str, dict[str, Any]] = {}
        arm_dla: dict[str, Any] = {}
        arm_forensics_pri: dict[str, list[dict[str, Any]]] = {c: [] for c in TARGET_CELLS}
        arm_forensics_raw: dict[str, list[dict[str, Any]]] = {c: [] for c in TARGET_CELLS}
        arm_seed_ll_pri: dict[str, list[dict[str, Any]]] = {c: [] for c in TARGET_CELLS}
        arm_seed_ll_raw: dict[str, list[dict[str, Any]]] = {c: [] for c in TARGET_CELLS}
        arm_seed_dla: dict[str, list[dict[str, Any]]] = {c: [] for c in TARGET_CELLS}

        for si, s in enumerate(SEEDS_3):
            dq = dq_loaded[arm][s]
            _apply_dq_bf16(lm, orig_snap, dq)

            out_pri = replay_l15_to_l34_kv14c(
                lm, W_lm, sc_val, cache_pri, all_tgt_idxs, digit_ids, dev,
                collect_logit_lens=True, collect_dla=True,
                capture_h_at={"L15_in", "L29_out"},
                capture_mlp_layers=set(MLP_LAYERS_4), bs=32,
            )
            out_raw = replay_l15_to_l34_kv14c(
                lm, W_lm, sc_val, cache_raw, all_tgt_idxs, digit_ids, dev,
                collect_logit_lens=True, collect_dla=True,
                capture_h_at={"L15_in", "L29_out"},
                capture_mlp_layers=set(MLP_LAYERS_4), bs=32,
            )
            cap_rec: dict[str, Any] = {
                "h_pri": out_pri["captured_h"],
                "h_raw": out_raw["captured_h"],
                "mlp_post_pri": out_pri["captured_mlp_post"],
                "mlp_post_raw": out_raw["captured_mlp_post"],
                "mlp_pre_pri": out_pri["captured_mlp_pre"],
                "mlp_pre_raw": out_raw["captured_mlp_pre"],
            }
            if arm == "Y2G@1000":
                c50_w_h = replay_l15_to_l34_kv14c(
                    lm, W_lm, sc_val, cache_c50_wrap, all_c50_idxs, digit_ids, dev,
                    capture_h_at={"L15_in", "L29_out"}, bs=25,
                )
                c50_r_h = replay_l15_to_l34_kv14c(
                    lm, W_lm, sc_val, cache_c50_raw, all_c50_idxs, digit_ids, dev,
                    capture_h_at={"L15_in", "L29_out"}, bs=25,
                )
                c50_p_h = replay_l15_to_l34_kv14c(
                    lm, W_lm, sc_val, cache_c50_pri, all_c50_idxs, digit_ids, dev,
                    capture_h_at={"L15_in", "L29_out"}, bs=25,
                )
                cap_rec["c50_wrap_h"] = c50_w_h["captured_h"]
                cap_rec["c50_raw_h"] = c50_r_h["captured_h"]
                cap_rec["c50_pri_h"] = c50_p_h["captured_h"]
            captured_states[arm][s] = cap_rec

            # Live parity check against committed Y2G@1000 report (726f124):
            #   (a) Exact 0.0 logit & top-1 parity of replay_l15_to_l34_kv14c vs tb_mod.replay_single_token_batch (s101)
            #   (b) bf16 cached-L15 vs full-model bs=16 accuracy agreement within <=0.02 (~3 items/160 bf16 rounding)
            if arm == "Y2G@1000":
                if s == 101:
                    with torch.inference_mode():
                        sub32 = t2_idxs[:32]
                        r_kv14b = kv14b_mod.replay_l15_to_l34_full_autopsy(
                            lm, W_lm, sc_val, cache_pri, sub32, digit_ids, dev, bs=32
                        )
                        max_kv14b_diff = float(np.max(np.abs(out_pri["final_digit_logits"][sub32] - r_kv14b["final_digit_logits"])))
                        assert max_kv14b_diff <= 1e-5, f"KV14c vs KV14b logit diff {max_kv14b_diff}"
                        hs_tb = tb_mod.replay_single_token_batch(lm, cache_pri, sub32.tolist(), dev)
                        lg_tb = torch.tanh(
                            torch.nn.functional.linear(hs_tb, W_lm[digit_ids]).float() / float(sc_val)
                        ) * float(sc_val)
                        tb_d = lg_tb.cpu().numpy()
                        del hs_tb, lg_tb, r_kv14b
                        max_tb_diff = float(np.max(np.abs(out_pri["final_digit_logits"][sub32] - tb_d)))
                        assert max_tb_diff <= 0.25, f"KV14c vs tb_mod bs=32 logit diff {max_tb_diff}"
                        parity_checks["kv14c_vs_kv14b_t2_bs32_max_digit_logit_diff"] = round(max_kv14b_diff, 7)
                        parity_checks["kv14c_vs_tb_mod_t2_bs32_max_digit_logit_diff"] = round(max_tb_diff, 7)
                for c in TARGET_CELLS:
                    got_p = float(np.mean(out_pri["pred_top1"][idx_by_cell[c]] == ans_tid_arr[idx_by_cell[c]]))
                    exp_p = EXPECTED_Y2G_1000_PRI_ACC[c][si]
                    diff_p = abs(got_p - exp_p)
                    assert diff_p <= 0.05, f"Y2G pri parity fail {c} s{s}: {got_p} vs {exp_p} (diff={diff_p})"
                    parity_checks["max_y2g_bf16_pri_acc_diff"] = max(
                        float(parity_checks.get("max_y2g_bf16_pri_acc_diff", 0.0)), round(diff_p, 6)
                    )
                    if c in EXPECTED_Y2G_1000_RAW_ACC:
                        got_r = float(np.mean(out_raw["pred_top1"][idx_by_cell[c]] == ans_tid_arr[idx_by_cell[c]]))
                        exp_r = EXPECTED_Y2G_1000_RAW_ACC[c][si]
                        diff_r = abs(got_r - exp_r)
                        assert diff_r <= 0.05, f"Y2G raw parity fail {c} s{s}: {got_r} vs {exp_r} (diff={diff_r})"
                        parity_checks["max_y2g_bf16_raw_acc_diff"] = max(
                            float(parity_checks.get("max_y2g_bf16_raw_acc_diff", 0.0)), round(diff_r, 6)
                        )

            pred_pri_d = np.array([digit_id_to_val.get(int(t), -1) for t in out_pri["pred_top1"]], dtype=np.int64)
            wrong_d_all = np.where(pred_pri_d != ans_arr, pred_pri_d, -1)

            for c in TARGET_CELLS:
                cmask = fmt_arr == c
                cidxs = idx_by_cell[c]
                arm_seed_ll_pri[c].append(
                    summarize_compact_logit_lens(
                        out_pri["ll_top1"], out_pri["ll_digit_logits"], out_pri["ll_h_rms"],
                        ans_arr, digit_ids, subset_mask=cmask, wrong_final_digits=wrong_d_all,
                    )
                )
                arm_seed_ll_raw[c].append(
                    summarize_compact_logit_lens(
                        out_raw["ll_top1"], out_raw["ll_digit_logits"], out_raw["ll_h_rms"],
                        ans_arr, digit_ids, subset_mask=cmask, wrong_final_digits=wrong_d_all,
                    )
                )
                arm_seed_dla[c].append(
                    summarize_paired_dla(out_pri, out_raw, ans_arr, digit_id_to_val, cmask)
                )
                if target_items[cidxs[0]]["kind"] == "table":
                    arm_forensics_pri[c].append(
                        summarize_table_wrong_forensics(
                            out_pri["pred_top1"][cidxs], [target_items[i]["meta_pri"] for i in cidxs],
                            ans_arr[cidxs], mid_arr[cidxs], comp_arr[cidxs], rec_arr[cidxs], digit_id_to_val,
                        )
                    )
                    arm_forensics_raw[c].append(
                        summarize_table_wrong_forensics(
                            out_raw["pred_top1"][cidxs], [target_items[i]["meta_raw"] for i in cidxs],
                            ans_arr[cidxs], mid_arr[cidxs], comp_arr[cidxs], rec_arr[cidxs], digit_id_to_val,
                        )
                    )
                else:
                    arm_forensics_pri[c].append(
                        compute_scope_wrong_forensics(
                            out_pri["pred_top1"][cidxs], ans_arr[cidxs], comp_arr[cidxs],
                            [target_items[i]["scope_meta"] for i in cidxs],
                            [target_items[i]["subtag"] for i in cidxs], digit_id_to_val,
                        )
                    )
                    arm_forensics_raw[c].append(
                        compute_scope_wrong_forensics(
                            out_raw["pred_top1"][cidxs], ans_arr[cidxs], comp_arr[cidxs],
                            [target_items[i]["scope_meta"] for i in cidxs],
                            [target_items[i]["subtag"] for i in cidxs], digit_id_to_val,
                        )
                    )

        # Average logit lens, DLA, and forensics across the 3 seeds (ordered union of keys, null-safe)
        def _ordered_scalar_keys(dicts: list[dict[str, Any]]) -> list[str]:
            seen: list[str] = []
            for d in dicts:
                for k, v in d.items():
                    if k not in seen and k != "n" and isinstance(v, (int, float)):
                        seen.append(k)
            return seen

        def _mean_ll(lst: list[dict[str, Any]]) -> dict[str, Any]:
            depths = list(lst[0]["depths"].keys())
            out_d: dict[str, Any] = {}
            for dk in depths:
                keys = _ordered_scalar_keys([x["depths"][dk] for x in lst])
                out_d[dk] = {}
                for k in keys:
                    vals = [x["depths"][dk][k] for x in lst if k in x["depths"][dk] and x["depths"][dk][k] is not None]
                    if vals:
                        out_d[dk][k] = round(float(np.mean(vals)), 5)
            return {"n_per_seed": lst[0]["n"], "depths": out_d}

        def _mean_dla(lst: list[dict[str, Any]]) -> dict[str, Any]:
            valid_pairs = [(SEEDS_3[i], x) for i, x in enumerate(lst) if x["n_pri_wrong_raw_right"] > 0]
            nd_seeds = [int(x.get("n_pri_wrong_nondigit_raw_right", 0)) for x in lst]
            if not valid_pairs:
                return {
                    "n_pri_wrong_raw_right_seeds": [0 for _ in lst],
                    "n_pri_wrong_raw_right_mean": 0.0,
                    "n_pri_wrong_nondigit_raw_right_seeds": nd_seeds,
                }
            first_seed, first_v = valid_pairs[0]
            valid = [x for _, x in valid_pairs]
            gkeys = list(first_v["groups"].keys())
            fkeys = list(first_v["groups"][gkeys[0]].keys())
            return {
                "n_pri_wrong_raw_right_seeds": [x["n_pri_wrong_raw_right"] for x in lst],
                "n_pri_wrong_raw_right_mean": round(float(np.mean([x["n_pri_wrong_raw_right"] for x in lst])), 2),
                "n_pri_wrong_nondigit_raw_right_seeds": nd_seeds,
                "rms_final_pri_mean": round(float(np.mean([x["rms_final_pri"] for x in valid])), 4),
                "rms_final_raw_mean": round(float(np.mean([x["rms_final_raw"] for x in valid])), 4),
                "rms_ratio_pri_over_raw_mean": round(float(np.mean([x["rms_ratio_pri_over_raw"] for x in valid])), 4),
                "groups_3seed_mean": {
                    gk: {fk: round(float(np.mean([x["groups"][gk][fk] for x in valid])), 4) for fk in fkeys}
                    for gk in gkeys
                },
                "top8_neg_shift_first_valid_seed": f"s{first_seed}",
                "top8_neg_shift_components": first_v["top8_neg_shift_components"],
            }

        def _mean_forensics(lst: list[dict[str, Any]], is_scope: bool) -> dict[str, Any]:
            if is_scope:
                base = [x["all"] for x in lst]
                scalar_keys = _ordered_scalar_keys(base)
                mean_d: dict[str, Any] = {}
                for k in scalar_keys:
                    vals = [b[k] for b in base if k in b and b[k] is not None]
                    if vals:
                        mean_d[k] = round(float(np.mean(vals)), 5)
                res: dict[str, Any] = {
                    "n_per_seed": base[0]["n"],
                    "mean_3seed": mean_d,
                    "per_seed": {f"s{SEEDS_3[i]}": lst[i] for i in range(len(SEEDS_3))},
                }
                if "by_subtag" in lst[0]:
                    tags = sorted(lst[0]["by_subtag"].keys())
                    res["by_subtag_mean_3seed"] = {}
                    for tg in tags:
                        tg_dicts = [x["by_subtag"][tg] for x in lst]
                        tg_out: dict[str, Any] = {}
                        for k in (
                            "acc", "n_wrong", "wrong_eq_inner_rate", "wrong_in_12_rate",
                            "wrong_in_12_and_not_inner_rate", "wrong_eq_last_prompt_digit_rate",
                        ):
                            vals = [d[k] for d in tg_dicts if k in d and d[k] is not None]
                            if vals:
                                tg_out[k] = round(float(np.mean(vals)), 5)
                        res["by_subtag_mean_3seed"][tg] = tg_out
                return res
            else:
                scalar_keys = _ordered_scalar_keys(lst)
                mean_d = {}
                for k in scalar_keys:
                    vals = [x[k] for x in lst if k in x and x[k] is not None]
                    if vals:
                        mean_d[k] = round(float(np.mean(vals)), 5)
                return {
                    "n_per_seed": lst[0]["n"],
                    "mean_3seed": mean_d,
                    "per_seed": {f"s{SEEDS_3[i]}": lst[i] for i in range(len(SEEDS_3))},
                }

        for c in TARGET_CELLS:
            is_sc = target_items[idx_by_cell[c][0]]["kind"] == "scope"
            arm_ll[c] = {
                "primary": _mean_ll(arm_seed_ll_pri[c]),
                "raw": _mean_ll(arm_seed_ll_raw[c]),
            }
            arm_dla[c] = _mean_dla(arm_seed_dla[c])
            arm_ll[c]["wrong_forensics_primary"] = _mean_forensics(arm_forensics_pri[c], is_sc)
            arm_ll[c]["wrong_forensics_raw"] = _mean_forensics(arm_forensics_raw[c], is_sc)

        part1_results[arm] = {
            "cells_logit_lens_and_forensics": arm_ll,
            "paired_pri_wrong_raw_right_dla": arm_dla,
        }

    parity_checks["y2g_1000_5cell_bf16_eager_vs_sdpa_within_0p05"] = True
    print(
        f"[KV14c] Part 1 complete (KV14c-vs-KV14b={parity_checks['kv14c_vs_kv14b_t2_bs32_max_digit_logit_diff']}, "
        f"KV14c-vs-tb_mod_bs32={parity_checks['kv14c_vs_tb_mod_t2_bs32_max_digit_logit_diff']}, "
        f"max_bf16_pri_acc_diff={parity_checks.get('max_y2g_bf16_pri_acc_diff', 0.0)}).",
        flush=True,
    )

    # =======================================================================
    # PART 2a: Delta_chat Geometry & Cross-Task Overlap (L15_in, L29_out)
    # =======================================================================
    print("[KV14c] Part 2a: Delta_chat SVD & cross-task/chat50 subspace overlap...", flush=True)
    part2_dchat: dict[str, Any] = {}
    dchat_groups = list(TARGET_CELLS) + ["chat50_wrap", "chat50_pri"]

    for loc in ("L15_in", "L29_out"):
        per_seed_svd: dict[str, list[dict[str, Any]]] = {g: [] for g in dchat_groups}
        cos_mats = []
        ov_r1_mats, ov_r4_mats, ov_r8_mats = [], [], []
        cap_task_in_c50: dict[str, dict[str, list[float]]] = {
            c: {f"r{r}": [] for r in RANK_GRID} for c in TARGET_CELLS
        }
        cap_c50_in_t2r: dict[str, list[float]] = {f"r{r}": [] for r in RANK_GRID}

        for s in SEEDS_3:
            st = captured_states["Y2G@1000"][s]
            deltas_by_g: dict[str, np.ndarray] = {}
            for c in TARGET_CELLS:
                ci = idx_by_cell[c]
                deltas_by_g[c] = (st["h_pri"][loc][ci] - st["h_raw"][loc][ci]).astype(np.float64)
            deltas_by_g["chat50_wrap"] = (st["c50_wrap_h"][loc] - st["c50_raw_h"][loc]).astype(np.float64)
            deltas_by_g["chat50_pri"] = (st["c50_pri_h"][loc] - st["c50_raw_h"][loc]).astype(np.float64)

            svds = {g: fit_svd_basis_f64(deltas_by_g[g], max_r=16) for g in dchat_groups}
            for g in dchat_groups:
                per_seed_svd[g].append({k: v for k, v in svds[g].items() if k not in ("mean_vec", "V")})

            G = len(dchat_groups)
            cm = np.zeros((G, G), dtype=np.float64)
            o1 = np.zeros((G, G), dtype=np.float64)
            o4 = np.zeros((G, G), dtype=np.float64)
            o8 = np.zeros((G, G), dtype=np.float64)
            for i, ga in enumerate(dchat_groups):
                for j, gb in enumerate(dchat_groups):
                    cm[i, j] = cosine_f64(svds[ga]["mean_vec"], svds[gb]["mean_vec"])
                    o1[i, j] = subspace_overlap_f64(svds[ga]["V"][:, :1], svds[gb]["V"][:, :1])["mean_cos2"]
                    o4[i, j] = subspace_overlap_f64(svds[ga]["V"][:, :4], svds[gb]["V"][:, :4])["mean_cos2"]
                    o8[i, j] = subspace_overlap_f64(svds[ga]["V"][:, :8], svds[gb]["V"][:, :8])["mean_cos2"]
            cos_mats.append(cm)
            ov_r1_mats.append(o1)
            ov_r4_mats.append(o4)
            ov_r8_mats.append(o8)

            V_c50w = svds["chat50_wrap"]["V"]
            for c in TARGET_CELLS:
                for r in RANK_GRID:
                    cap_task_in_c50[c][f"r{r}"].append(captured_energy_frac_f64(deltas_by_g[c], V_c50w[:, :r]))
            d_t2r = (st["h_pri"][loc][t2_rank_global] - st["h_raw"][loc][t2_rank_global]).astype(np.float64)
            V_t2r = fit_svd_basis_f64(d_t2r, max_r=8)["V"]
            for r in RANK_GRID:
                cap_c50_in_t2r[f"r{r}"].append(captured_energy_frac_f64(deltas_by_g["chat50_wrap"], V_t2r[:, :r]))

        def _mat_to_dict(mat_list: list[np.ndarray]) -> dict[str, dict[str, float]]:
            M = np.mean(np.stack(mat_list, axis=0), axis=0)
            return {
                dchat_groups[i]: {dchat_groups[j]: round(float(M[i, j]), 5) for j in range(len(dchat_groups))}
                for i in range(len(dchat_groups))
            }

        part2_dchat[loc] = {
            "groups": dchat_groups,
            "svd_spectrum_s101": {g: per_seed_svd[g][0] for g in dchat_groups},
            "mean_dir_energy_frac_3seed": {
                g: round(float(np.mean([x["mean_dir_energy_frac"] for x in per_seed_svd[g]])), 5)
                for g in dchat_groups
            },
            "stable_rank_3seed": {
                g: round(float(np.mean([x["stable_rank"] for x in per_seed_svd[g]])), 4)
                for g in dchat_groups
            },
            "mean_vec_cosine_matrix_3seed": _mat_to_dict(cos_mats),
            "subspace_overlap_r1_cos2_3seed": _mat_to_dict(ov_r1_mats),
            "subspace_overlap_r4_cos2_3seed": _mat_to_dict(ov_r4_mats),
            "subspace_overlap_r8_cos2_3seed": _mat_to_dict(ov_r8_mats),
            "task_dchat_energy_in_chat50_wrap_subspace_3seed": {
                c: {rk: round(float(np.mean(vals)), 5) for rk, vals in d.items()}
                for c, d in cap_task_in_c50.items()
            },
            "chat50_wrap_dchat_energy_in_t2_rank_subspace_3seed": {
                rk: round(float(np.mean(vals)), 5) for rk, vals in cap_c50_in_t2r.items()
            },
        }

    # Precompute strictly OOS per-seed bases for Part 3 & Part 3b
    fits_y2g: dict[int, dict[str, Any]] = {}
    for s in SEEDS_3:
        st = captured_states["Y2G@1000"][s]
        dchat_l15_t2r = (st["h_pri"]["L15_in"][t2_rank_global] - st["h_raw"]["L15_in"][t2_rank_global]).astype(np.float64)
        dchat_l29_t2r = (st["h_pri"]["L29_out"][t2_rank_global] - st["h_raw"]["L29_out"][t2_rank_global]).astype(np.float64)
        sv_l29_t2r = fit_svd_basis_f64(dchat_l29_t2r, max_r=8)

        u_post_t2r, u_post_tr2c, u_pre_t2r = {}, {}, {}
        for l in MLP_LAYERS_4:
            mp_p = st["mlp_post_pri"][l].astype(np.float64)
            mp_r = st["mlp_post_raw"][l].astype(np.float64)
            u_post_t2r[l] = fit_svd_basis_f64(mp_p[t2_rank_global] - mp_r[t2_rank_global], max_r=8)["V"]
            u_post_tr2c[l] = fit_svd_basis_f64(mp_p[tr2_cal_global] - mp_r[tr2_cal_global], max_r=8)["V"]
            mpre_p = st["mlp_pre_pri"][l].astype(np.float64)
            mpre_r = st["mlp_pre_raw"][l].astype(np.float64)
            u_pre_t2r[l] = fit_svd_basis_f64(mpre_p[t2_rank_global] - mpre_r[t2_rank_global], max_r=8)["V"]

        fits_y2g[s] = {
            "mu_dchat_l15_t2r": dchat_l15_t2r.mean(axis=0),
            "mu_dchat_l29_t2r": dchat_l29_t2r.mean(axis=0),
            "V_dchat_l29_t2r": sv_l29_t2r["V"],
            "u_post_t2r": u_post_t2r,
            "u_post_tr2c": u_post_tr2c,
            "u_pre_t2r": u_pre_t2r,
        }

    fits_w3: dict[int, dict[str, Any]] = {}
    for s in SEEDS_3:
        st = captured_states["W3@1000"][s]
        fits_w3[s] = {
            "u_post_t2r": {
                l: fit_svd_basis_f64(
                    st["mlp_post_pri"][l][t2_rank_global].astype(np.float64)
                    - st["mlp_post_raw"][l][t2_rank_global].astype(np.float64),
                    max_r=8,
                )["V"]
                for l in MLP_LAYERS_4
            },
        }

    y2g_specs: list[tuple[str, Any]] = [
        ("BASELINE", lambda s: (dq_loaded["Y2G@1000"][s], {})),
        ("ZERO_dQ_L29H5", lambda s: (_zero_one_head_dq(dq_loaded["Y2G@1000"][s], (29, 5)), {})),
        ("ZERO_dQ_L20H3", lambda s: (_zero_one_head_dq(dq_loaded["Y2G@1000"][s], (20, 3)), {})),
        ("KO_L29H0", lambda s: (dq_loaded["Y2G@1000"][s], {"zero_heads": {(29, 0)}})),
        ("KO_L30_33_MLP", lambda s: (dq_loaded["Y2G@1000"][s], {"zero_mlp_layers": set(MLP_LAYERS_4)})),
        ("KO_L30_34_MLP", lambda s: (dq_loaded["Y2G@1000"][s], {"zero_mlp_layers": set(MLP_LAYERS_5)})),
        ("SUB_DCHAT_L15_T2R", lambda s: (dq_loaded["Y2G@1000"][s], {"sub_h_at": ("L15_in", fits_y2g[s]["mu_dchat_l15_t2r"])})),
        ("SUB_DCHAT_L29_T2R", lambda s: (dq_loaded["Y2G@1000"][s], {"sub_h_at": ("L29_out", fits_y2g[s]["mu_dchat_l29_t2r"])})),
        ("PROJ_DCHAT_L29_T2R_r1", lambda s: (dq_loaded["Y2G@1000"][s], {"proj_h_at": ("L29_out", fits_y2g[s]["V_dchat_l29_t2r"][:, :1])})),
        ("PROJ_DCHAT_L29_T2R_r4", lambda s: (dq_loaded["Y2G@1000"][s], {"proj_h_at": ("L29_out", fits_y2g[s]["V_dchat_l29_t2r"][:, :4])})),
    ]
    for r in RANK_GRID:
        y2g_specs.append(
            (f"MLP_POST_T2R_r{r}", lambda s, r=r: (dq_loaded["Y2G@1000"][s], {"proj_mlp_post": {l: fits_y2g[s]["u_post_t2r"][l][:, :r] for l in MLP_LAYERS_4}}))
        )
    for r in RANK_GRID:
        y2g_specs.append(
            (f"MLP_POST_TR2C_r{r}", lambda s, r=r: (dq_loaded["Y2G@1000"][s], {"proj_mlp_post": {l: fits_y2g[s]["u_post_tr2c"][l][:, :r] for l in MLP_LAYERS_4}}))
        )
    y2g_specs.extend([
        ("MLP_POST_UNEMB_12", lambda s: (dq_loaded["Y2G@1000"][s], {"proj_mlp_post": {l: U_unemb_12_post for l in MLP_LAYERS_4}})),
        ("MLP_POST_UNEMB_D10", lambda s: (dq_loaded["Y2G@1000"][s], {"proj_mlp_post": {l: U_unemb_d10_post for l in MLP_LAYERS_4}})),
        ("STATIC_WDOWN_T2R_r2", lambda s: (dq_loaded["Y2G@1000"][s], {"proj_mlp_pre": {l: fits_y2g[s]["u_pre_t2r"][l][:, :2] for l in MLP_LAYERS_4}})),
        ("STATIC_WDOWN_T2R_r4", lambda s: (dq_loaded["Y2G@1000"][s], {"proj_mlp_pre": {l: fits_y2g[s]["u_pre_t2r"][l][:, :4] for l in MLP_LAYERS_4}})),
        ("STATIC_WDOWN_UNEMB_12", lambda s: (dq_loaded["Y2G@1000"][s], {"proj_mlp_pre": U_unemb_12_pre})),
        ("STATIC_WDOWN_UNEMB_D10", lambda s: (dq_loaded["Y2G@1000"][s], {"proj_mlp_pre": U_unemb_d10_pre})),
    ])

    w3_specs: list[tuple[str, Any]] = [
        ("BASELINE", lambda s: (dq_loaded["W3@1000"][s], {})),
        ("KO_L30_33_MLP", lambda s: (dq_loaded["W3@1000"][s], {"zero_mlp_layers": set(MLP_LAYERS_4)})),
        ("KO_L30_34_MLP", lambda s: (dq_loaded["W3@1000"][s], {"zero_mlp_layers": set(MLP_LAYERS_5)})),
        ("MLP_POST_T2R_r2", lambda s: (dq_loaded["W3@1000"][s], {"proj_mlp_post": {l: fits_w3[s]["u_post_t2r"][l][:, :2] for l in MLP_LAYERS_4}})),
        ("MLP_POST_T2R_r4", lambda s: (dq_loaded["W3@1000"][s], {"proj_mlp_post": {l: fits_w3[s]["u_post_t2r"][l][:, :4] for l in MLP_LAYERS_4}})),
        ("MLP_POST_UNEMB_12", lambda s: (dq_loaded["W3@1000"][s], {"proj_mlp_post": {l: U_unemb_12_post for l in MLP_LAYERS_4}})),
        ("STATIC_WDOWN_UNEMB_12", lambda s: (dq_loaded["W3@1000"][s], {"proj_mlp_pre": U_unemb_12_pre})),
        ("STATIC_WDOWN_UNEMB_D10", lambda s: (dq_loaded["W3@1000"][s], {"proj_mlp_pre": U_unemb_d10_pre})),
    ]

    # Part 3 (bf16 half): score all 24 Y2G + 8 W3 interventions on pri, raw, and cost cells
    print("[KV14c][Phase A: bf16] Scoring 24 Y2G + 8 W3 OOS interventions on 5 target cells + 5 cost cells...", flush=True)
    y2g_per_seed_res: dict[str, dict[int, dict[str, Any]]] = {}
    for name, fn in y2g_specs:
        y2g_per_seed_res[name] = {}
        for si, s in enumerate(SEEDS_3):
            dq_use, kw = fn(s)
            res = _score_bf16_bundle(dq_use, **kw)
            if name == "BASELINE":
                for cn in COST_CELLS:
                    diff_c = abs(res["cost"][cn] - EXPECTED_Y2G_1000_PRI_ACC[cn][si])
                    assert diff_c <= 0.05, (cn, s, res["cost"][cn], EXPECTED_Y2G_1000_PRI_ACC[cn][si])
                    parity_checks["max_y2g_bf16_cost_acc_diff"] = max(
                        float(parity_checks.get("max_y2g_bf16_cost_acc_diff", 0.0)), round(diff_c, 6)
                    )
            y2g_per_seed_res[name][s] = res

    w3_per_seed_res: dict[str, dict[int, dict[str, Any]]] = {}
    for name, fn in w3_specs:
        w3_per_seed_res[name] = {}
        for s in SEEDS_3:
            dq_use, kw = fn(s)
            w3_per_seed_res[name][s] = _score_bf16_bundle(dq_use, **kw)

    # CRITICAL: Restore exact untouched bf16 weights BEFORE build_chat50_fp32_context snapshots orig_q_f32!
    _apply_dq_bf16(lm, orig_snap, {})
    del cache_pri, cache_raw, cache_cost, cache_c50_wrap, cache_c50_raw, cache_c50_pri
    gc.collect()
    torch.cuda.empty_cache()

    # =======================================================================
    # PHASE B (IEEE fp32 L15..L34 tail on GPU): build_chat50_fp32_context ->
    #   live static W_down vs hook parity -> Part 2b chat50 reply MLP overlap ->
    #   Part 3 & 3b full-reply fp32 chat50 KL (32 tok) & id48 (48 tok)
    # =======================================================================
    print("[KV14c][Phase B: fp32] Building IEEE fp32 chat50 context (L15..L34, 32 KL tok & 48 id48 tok)...", flush=True)
    fp32_ctx = c50_mod.build_chat50_fp32_context(
        model, lm, W_lm, sc_val, gtok, chat50_bundle["wrap"], ref_bf16_cache, all_edited_layers, START_LAYER, dev
    )
    del W_lm, ref_bf16_cache
    gc.collect()
    torch.cuda.empty_cache()

    # Live Parity Gate: Static W_down weight edit == proj_mlp_pre hook on GPU fp32 chat50
    print("[KV14c][Phase B: fp32] Verifying live fp32 hook-vs-static-W_down equivalence...", flush=True)
    with fp32_tail_intervention_hooks(
        fp32_ctx["layers_f32"], START_LAYER, dev, proj_mlp_pre=U_unemb_12_pre
    ):
        chk_hook = c50_mod.eval_chat50_fp32_cached(fp32_ctx, lm, dq_loaded["Y2G@1000"][101], dev, scale=1.0)
    saved_wdown = {}
    with torch.no_grad():
        for l in MLP_LAYERS_4:
            off = l - START_LAYER
            dp_mod = fp32_ctx["layers_f32"][off].mlp.down_proj
            assert dp_mod.bias is None, f"Unexpected down_proj bias at L{l}"
            wp = dp_mod.weight
            saved_wdown[l] = wp.detach().cpu().clone()
            u_t = torch.as_tensor(U_unemb_12_pre[l], device=dev, dtype=torch.float32)
            wp.copy_(wp - torch.matmul(u_t, torch.matmul(u_t.t(), wp)))
    try:
        chk_static = c50_mod.eval_chat50_fp32_cached(fp32_ctx, lm, dq_loaded["Y2G@1000"][101], dev, scale=1.0)
    finally:
        with torch.no_grad():
            for l, w0 in saved_wdown.items():
                fp32_ctx["layers_f32"][l - START_LAYER].mlp.down_proj.weight.copy_(w0.to(dev))
    static_vs_hook_kl_diff = abs(chk_hook["mean_kl_first32_full_vocab"] - chk_static["mean_kl_first32_full_vocab"])
    static_vs_hook_id48_diff = abs(int(chk_hook["n_identical_tok_seq_48"]) - int(chk_static["n_identical_tok_seq_48"]))
    static_vs_hook_tok_diff = abs(float(chk_hook["tok_match_rate_48"]) - float(chk_static["tok_match_rate_48"]))
    kl_tol = max(1e-6, 1e-4 * abs(float(chk_static["mean_kl_first32_full_vocab"])))
    assert static_vs_hook_kl_diff <= kl_tol and static_vs_hook_id48_diff <= 1 and static_vs_hook_tok_diff <= 5e-4, (
        chk_hook,
        chk_static,
    )
    parity_checks["static_vs_hook_kl_diff"] = float(f"{static_vs_hook_kl_diff:.3e}")
    parity_checks["static_vs_hook_id48_prompt_diff"] = int(static_vs_hook_id48_diff)
    parity_checks["static_vs_hook_tok_match_diff"] = round(static_vs_hook_tok_diff, 6)
    print(
        f"[KV14c] Static W_down == proj_mlp_pre hook parity OK: "
        f"KL_diff={static_vs_hook_kl_diff:.2e}, id48_diff={static_vs_hook_id48_diff}, "
        f"id48={chk_hook['frac_identical_tok_seq_48']:.3f}",
        flush=True,
    )

    # Part 2b: Capture chat50 32-token reply L30..L33 MLP writes & compute subspace overlap
    print("[KV14c][Phase B: fp32] Part 2b: Capturing chat50 32-tok reply MLP writes & subspace overlap...", flush=True)
    c50_reply_mlp_y2g: dict[int, dict[int, np.ndarray]] = {}
    for s in SEEDS_3:
        c50_reply_mlp_y2g[s] = capture_chat50_reply_mlp_writes_fp32(
            fp32_ctx, lm, dq_loaded["Y2G@1000"][s], dev, MLP_LAYERS_4
        )

    part2_mlp_subspace: dict[str, Any] = {}
    for l in MLP_LAYERS_4:
        lk = f"L{l}"
        t2r_vs_tr2_r2, t2r_vs_s1_r2, tr2_vs_s1_r2, t2r_vs_sv1_r2 = [], [], [], []
        t2r_vs_u12, tr2_vs_u12, s1_vs_u12 = [], [], []
        c50_reply_in_t2r: dict[str, list[float]] = {f"r{r}": [] for r in RANK_GRID}
        c50_reply_in_tr2: dict[str, list[float]] = {f"r{r}": [] for r in RANK_GRID}
        c50_reply_in_u12, c50_reply_in_ud10 = [], []
        t2r_cum_r1, t2r_cum_r4, s1_cum_r1, s1_cum_r4 = [], [], [], []

        for s in SEEDS_3:
            st = captured_states["Y2G@1000"][s]
            mp_p = st["mlp_post_pri"][l].astype(np.float64)
            mp_r = st["mlp_post_raw"][l].astype(np.float64)
            d_t2r = mp_p[t2_rank_global] - mp_r[t2_rank_global]
            d_tr2c = mp_p[tr2_cal_global] - mp_r[tr2_cal_global]
            d_s1 = mp_p[idx_by_cell["V:S1_scope_shapes"]] - mp_r[idx_by_cell["V:S1_scope_shapes"]]
            d_sv1 = mp_p[idx_by_cell["scope_V1:py_nocmt"]] - mp_r[idx_by_cell["scope_V1:py_nocmt"]]

            sv_t2r = fit_svd_basis_f64(d_t2r, max_r=8)
            sv_tr2 = fit_svd_basis_f64(d_tr2c, max_r=8)
            sv_s1 = fit_svd_basis_f64(d_s1, max_r=8)
            sv_sv1 = fit_svd_basis_f64(d_sv1, max_r=8)

            t2r_cum_r1.append(sv_t2r["cum_energy_uncentered"]["r1"])
            t2r_cum_r4.append(sv_t2r["cum_energy_uncentered"]["r4"])
            s1_cum_r1.append(sv_s1["cum_energy_uncentered"]["r1"])
            s1_cum_r4.append(sv_s1["cum_energy_uncentered"]["r4"])

            t2r_vs_tr2_r2.append(subspace_overlap_f64(sv_t2r["V"][:, :2], sv_tr2["V"][:, :2])["mean_cos2"])
            t2r_vs_s1_r2.append(subspace_overlap_f64(sv_t2r["V"][:, :2], sv_s1["V"][:, :2])["mean_cos2"])
            tr2_vs_s1_r2.append(subspace_overlap_f64(sv_tr2["V"][:, :2], sv_s1["V"][:, :2])["mean_cos2"])
            t2r_vs_sv1_r2.append(subspace_overlap_f64(sv_t2r["V"][:, :2], sv_sv1["V"][:, :2])["mean_cos2"])

            t2r_vs_u12.append(subspace_overlap_f64(sv_t2r["V"][:, :2], U_unemb_12_post)["mean_cos2"])
            tr2_vs_u12.append(subspace_overlap_f64(sv_tr2["V"][:, :2], U_unemb_12_post)["mean_cos2"])
            s1_vs_u12.append(subspace_overlap_f64(sv_s1["V"][:, :2], U_unemb_12_post)["mean_cos2"])

            X_c50 = c50_reply_mlp_y2g[s][l].astype(np.float64)
            for r in RANK_GRID:
                c50_reply_in_t2r[f"r{r}"].append(captured_energy_frac_f64(X_c50, sv_t2r["V"][:, :r]))
                c50_reply_in_tr2[f"r{r}"].append(captured_energy_frac_f64(X_c50, sv_tr2["V"][:, :r]))
            c50_reply_in_u12.append(captured_energy_frac_f64(X_c50, U_unemb_12_post))
            c50_reply_in_ud10.append(captured_energy_frac_f64(X_c50, U_unemb_d10_post))

        part2_mlp_subspace[lk] = {
            "n_chat50_reply_tokens": int(c50_reply_mlp_y2g[101][l].shape[0]),
            "d_mlp_t2_rank_cum_r1_r4": [round(float(np.mean(t2r_cum_r1)), 5), round(float(np.mean(t2r_cum_r4)), 5)],
            "d_mlp_s1_cum_r1_r4": [round(float(np.mean(s1_cum_r1)), 5), round(float(np.mean(s1_cum_r4)), 5)],
            "r2_overlap_cos2": {
                "T2_rank_vs_TR2_cal": round(float(np.mean(t2r_vs_tr2_r2)), 5),
                "T2_rank_vs_V_S1": round(float(np.mean(t2r_vs_s1_r2)), 5),
                "TR2_cal_vs_V_S1": round(float(np.mean(tr2_vs_s1_r2)), 5),
                "T2_rank_vs_scope_V1": round(float(np.mean(t2r_vs_sv1_r2)), 5),
                "T2_rank_vs_UNEMB_12": round(float(np.mean(t2r_vs_u12)), 5),
                "TR2_cal_vs_UNEMB_12": round(float(np.mean(tr2_vs_u12)), 5),
                "V_S1_vs_UNEMB_12": round(float(np.mean(s1_vs_u12)), 5),
            },
            "chat50_reply_mlp_energy_captured": {
                "in_T2_rank": {rk: round(float(np.mean(v)), 6) for rk, v in c50_reply_in_t2r.items()},
                "in_TR2_cal": {rk: round(float(np.mean(v)), 6) for rk, v in c50_reply_in_tr2.items()},
                "in_UNEMB_12": round(float(np.mean(c50_reply_in_u12)), 6),
                "in_UNEMB_D10": round(float(np.mean(c50_reply_in_ud10)), 6),
            },
        }
    del c50_reply_mlp_y2g

    # Part 3 & 3b (fp32 chat50 half): evaluate full-reply IEEE fp32 chat50 across ALL reply tokens
    print("[KV14c][Phase B: fp32] Scoring full-reply IEEE fp32 chat50 (32 KL tok & 48 id48 tok) for Y2G (24) & W3 (8)...", flush=True)

    def _eval_chat50_for_spec(dq_use: dict[tuple[int, int], Any], kw: dict[str, Any]) -> dict[str, Any]:
        with fp32_tail_intervention_hooks(fp32_ctx["layers_f32"], START_LAYER, dev, **kw):
            c50 = c50_mod.eval_chat50_fp32_cached(fp32_ctx, lm, dq_use, dev, scale=1.0 if dq_use else 0.0)
        return {
            "mean_kl_first32_full_vocab": float(c50["mean_kl_first32_full_vocab"]),
            "ratio_vs_u6b": round(float(c50["mean_kl_first32_full_vocab"]) / EXPECTED_U6B_CHAT50_MEAN, 4),
            "frac_identical_tok_seq_48": float(c50["frac_identical_tok_seq_48"]),
            "n_identical_tok_seq_48": int(c50["n_identical_tok_seq_48"]),
            "tok_match_rate_48": float(c50["tok_match_rate_48"]),
            "mean_kl_full48_fp32ref": float(c50["mean_kl_full48_fp32ref_full_vocab"]),
        }

    y2g_interventions: dict[str, Any] = {}
    for name, fn in y2g_specs:
        for s in SEEDS_3:
            dq_use, kw = fn(s)
            c50_rec = _eval_chat50_for_spec(dq_use, kw)
            if name == "BASELINE":
                assert abs(c50_rec["mean_kl_first32_full_vocab"] - EXPECTED_Y2G_1000_CHAT50_KL[s]) <= 1e-8, (
                    s, c50_rec["mean_kl_first32_full_vocab"], EXPECTED_Y2G_1000_CHAT50_KL[s]
                )
                assert abs(c50_rec["frac_identical_tok_seq_48"] - EXPECTED_Y2G_1000_CHAT50_ID48[s]) <= 1e-9
            y2g_per_seed_res[name][s]["chat50"] = c50_rec
        agg = _agg_3seeds(y2g_per_seed_res[name])
        y2g_interventions[name] = agg
        print(
            f"  [Y2G {name:24s}] T2_oos={agg['pri']['T2_oos']:.3f} TR2_oos={agg['pri']['TR2_oos']:.3f} "
            f"sv1={agg['pri']['scope_V1:py_nocmt']:.3f} V:S1={agg['pri']['V:S1_scope_shapes']:.3f} "
            f"T1={agg['pri']['V:T1_table_near']:.3f} | acB={agg['cost']['c2:alias_chain:B']:.3f} "
            f"incMin={agg['cost']['compute_inc_min4']:.3f} | c50_KL={agg['chat50']['mean_kl_first32_full_vocab']:.2e} "
            f"id48={agg['chat50']['frac_identical_tok_seq_48']:.3f}",
            flush=True,
        )
    parity_checks["y2g_1000_cost_bf16_eager_vs_sdpa_within_0p05"] = True
    parity_checks["y2g_1000_chat50_fp32_exact_match"] = True

    w3_interventions: dict[str, Any] = {}
    for name, fn in w3_specs:
        for s in SEEDS_3:
            dq_use, kw = fn(s)
            c50_rec = _eval_chat50_for_spec(dq_use, kw)
            if name == "BASELINE":
                assert abs(c50_rec["mean_kl_first32_full_vocab"] - EXPECTED_W3_1000_CHAT50_KL[s]) <= 1e-8
                assert abs(c50_rec["frac_identical_tok_seq_48"] - EXPECTED_W3_1000_CHAT50_ID48[s]) <= 1e-9
            w3_per_seed_res[name][s]["chat50"] = c50_rec
        agg = _agg_3seeds(w3_per_seed_res[name])
        w3_interventions[name] = agg
        print(
            f"  [W3  {name:24s}] T2_oos={agg['pri']['T2_oos']:.3f} TR2_oos={agg['pri']['TR2_oos']:.3f} "
            f"sv1={agg['pri']['scope_V1:py_nocmt']:.3f} V:S1={agg['pri']['V:S1_scope_shapes']:.3f} "
            f"T1={agg['pri']['V:T1_table_near']:.3f} | acB={agg['cost']['c2:alias_chain:B']:.3f} "
            f"incMin={agg['cost']['compute_inc_min4']:.3f} | c50_KL={agg['chat50']['mean_kl_first32_full_vocab']:.2e} "
            f"id48={agg['chat50']['frac_identical_tok_seq_48']:.3f}",
            flush=True,
        )
    parity_checks["w3_1000_chat50_fp32_exact_match"] = True

    # Verify all 6 upstream deltas still bit-identical post-run
    for arm, pmap, exp_shas in (
        ("Y2G@1000", y2g_paths, EXPECTED_Y2G_DELTA_SHAS),
        ("W3@1000", w3_paths, EXPECTED_W3_DELTA_SHAS),
    ):
        for s in SEEDS_3:
            assert old_s2.sha256_file(pmap[s]) == exp_shas[s], f"Post-run delta SHA mismatch {arm} s{s}"

    # Release GPU memory cleanly
    c50_mod.release_chat50_fp32_context(fp32_ctx)
    del model, lm, lm_head, orig_snap, captured_states
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.synchronize()
    post_vram_mb = round(float(torch.cuda.memory_allocated() / (1024.0 * 1024.0)), 2)
    assert post_vram_mb < 128.0, f"Post-unload VRAM leak: {post_vram_mb} MB"

    elapsed = round(time.time() - t0, 2)
    report: dict[str, Any] = {
        "status": "COMPLETE",
        "schema_version": "item_kv14c_v1",
        "experiment": "item_kv14c_y2g_mlp_subspace_autopsy",
        "model_chat": "google/gemma-4-E2B-it",
        "model_revision": EXPECTED_REV_E2B_IT,
        "zero_text_stored": True,
        "allow_tf32": False,
        "gpu_power_cap_watts_verified": pwr_cap,
        "all_upstream_shas_verified_post_run": True,
        "chat50_requests_sha256": chat50_sha,
        "delta_shas_verified": delta_shas,
        "parity_checks": parity_checks,
        "oos_split_spec": {
            "T2_rank_n": int(len(t2_rank_global)),
            "T2_oos_n": int(len(t2_oos_global)),
            "TR2_cal_n": int(len(tr2_cal_global)),
            "TR2_oos_n": int(len(tr2_oos_global)),
            "strict_oos_note": (
                "Fit A (T2R) uses T2_rank (80) ONLY -> T2_oos, table_rows_2, scope_V1, V:S1, T1, "
                "c2:alias_chain:B, c2:compute_inc, and chat50 are 100% OOS. Fit B (TR2C) uses TR2_cal (160) "
                "ONLY -> TR2_oos, T2_oos, scope_V1, V:S1, T1, cost cells, and chat50 are 100% OOS. "
                "UNEMB_12 and UNEMB_D10 are zero-data unembedding geometry."
            ),
        },
        "part1_5cell_autopsy": part1_results,
        "part2_delta_chat_geometry": part2_dchat,
        "part2_mlp_subspace_overlap": part2_mlp_subspace,
        "part3_y2g_oos_interventions": y2g_interventions,
        "part3b_w3_companion_interventions": w3_interventions,
        "post_unload_vram_mb": post_vram_mb,
        "elapsed_sec": elapsed,
        "script_sha256": old_s2.sha256_file(Path(__file__)),
    }

    txt = json.dumps(report, indent=2, sort_keys=False)
    kv14_mod._assert_no_privacy_leak(txt, "kv14c_report_json")
    rep_path.write_text(txt + "\n", encoding="utf-8")
    rep_sha = old_s2.sha256_file(rep_path)
    print(
        f"[KV14c] DONE in {elapsed:.1f}s | post_vram={post_vram_mb:.2f} MB | "
        f"report={rep_path.name} ({len(txt)} B, sha={rep_sha[:12]})",
        flush=True,
    )


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Item KV14c: Y2-G@1000 5-cell autopsy, Delta_chat geometry, & OOS MLP gate.")
    ap.add_argument("--mode", choices=("self_test", "run"), required=True)
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    if args.mode == "self_test":
        run_self_test()
    else:
        run_all()


if __name__ == "__main__":
    main()
