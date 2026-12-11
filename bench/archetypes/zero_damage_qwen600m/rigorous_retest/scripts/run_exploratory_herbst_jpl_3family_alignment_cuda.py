#!/usr/bin/env python3
"""Item Herbst-JPL: Calibrated 3-Family Layer x PCA-k Mutual k-NN Alignment (Before vs After Q-Row Repair).

Inspired by Herbst, Roschmann, Bouniot, & Akata (arXiv:2611.12869, Nov 2026: "Where Does Alignment
Emerge and What Does It Mean? A Closer Look at the Platonic Representation Hypothesis") and our
Guiding Principle ("the Form is already there; reaching it still costs work").

Zero-training forward-only experiment across THREE distinct pretrained model families ALREADY cached
offline locally (sequential single-model loading, inner text decoder forward skipping lm_head logits,
peak VRAM < 17.5 GB, post-unload < 128 MB, TF32=False, 300 W cap, zero_text_stored=True, 0 paper/ diffs):
  1. google/gemma-4-E2B-it          (35L, D=1536, sliding/global + PLE + shared KV + softcap)
     - UNTOUCHED + REPAIRED (Item Y2-G SPEC4+L29H5 s101@1000 delta)
  2. mistralai/Mistral-7B-Instruct-v0.3 (32L, D=4096, global GQA, SentencePiece, no softcap)
     - UNTOUCHED + REPAIRED (M7_WOV7 s101 LR=1.5e-4 step-1000 delta)
  3. Qwen/Qwen3-8B-Base             (36L, D=4096, GQA + QK-norm, BPE, base model, no BOS)
     - UNTOUCHED

Matched Datasets (zero text stored in JSON):
  - Set A (`struct_raw`, N = 480): 160 s3a:table_rows_not_recent + 160 V:T2_table_markdown +
    160 scope_V1:py_nocmt in lossless ground-truth raw prompt form (exact same raw strings across all 3 families).
  - Set B (`struct_pri`, N = 480): Same 480 items in each chat model's native primary form
    (Gemma `encode_primary`, Mistral `pri_space`), tested UNTOUCHED vs REPAIRED!
  - Set C (`dolly_raw` & `dolly_pri`, N = 256): First 256 curated Dolly prompts from W3's exact
    deterministic 1,024-prompt pool (raw across all 3 families; native chat on Gemma & Mistral
    UNTOUCHED vs REPAIRED).

Four Core Scientific Tests:
  1. Herbst Depth Law (all 3 family pairs on dolly_raw & struct_raw, across last_tok, mean_pool, AND
     BOS-stripped companion mean_pool_nobos to rule out BOS-sink length asymmetry):
     Does calibrated mutual k-NN peak strictly BEFORE the final layer and drop at the final layer?
  2. Herbst PCA-k Localization Law (p in {8, 16, 32, 64, 100, full} at peak layer pair):
     Does compact low-dim PCA compression preserve or IMPROVE cross-family alignment (with exact
     variance explained logged)?
  3. Guiding Principle — Before vs After Independent Q-Row Repair (Gemma Y2-G x Mistral M7_WOV7):
     - Exact 0.0 drift in pre-Choose Form layers (L0..L17 in both families on struct_pri & dolly_pri).
     - On `struct_pri`, does independent Q-row repair make late-layer `h_ans` representations MORE
       aligned across families (converging onto shared answer geometry), while leaving `dolly_pri`
       semantic alignment invariant?
  4. Within-Cell Pure Instance Alignment (N = 160 per cell, removing 100% of format clustering):
     Measures per-cell mKNN (table_rows_not_recent, V:T2, scope_V1 separately) + gold-answer-cluster
     purity before vs after Q-row repair!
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
import time
from pathlib import Path
from typing import Any

import numpy as np

os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("TOKENIZERS_OFFLINE", "1")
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
import run_exploratory_gemma4_e2b_it_item_w3_bigchat_kfac_cuda as w3_mod  # noqa: E402
import run_exploratory_gemma4_e2b_it_item_w3s_small_dolly64_kfac_cuda as w3s_mod  # noqa: E402
import run_exploratory_gemma4_e2b_it_item_y2g_spec4_l29h5_cuda as y2g_mod  # noqa: E402
import run_exploratory_gemma4_e2b_repair_pilot_cuda as gp_mod  # noqa: E402
import run_exploratory_mistral7b_it_item_m7_g1_gap_census_cuda as m7g1  # noqa: E402
import run_exploratory_mistral7b_it_item_m7_g2_3seed_option_a_cuda as m7opt  # noqa: E402
import run_exploratory_mistral7b_it_item_m7_g2_pilot_lr15_cuda as m7lr15  # noqa: E402
import run_exploratory_mistral7b_it_item_m7_g2_pilot_s101_wov7_cuda as m7p  # noqa: E402


# ---------------------------------------------------------------------------
# Pinned Constants & Snapshot Paths
# ---------------------------------------------------------------------------
MODEL_ID_GEMMA = "google/gemma-4-E2B-it"
MODEL_ID_QWEN3 = "Qwen/Qwen3-8B-Base"
EXPECTED_REV_QWEN3 = "49e3418fbbbca6ecbdf9608b4d22e5a407081db4"

STRUCT_CELLS_4: tuple[str, ...] = (
    "s3a:table_rows_not_recent",
    "V:T1_table_near",
    "V:T2_table_markdown",
    "scope_V1:py_nocmt",
)
N_DOLLY_PROSE = 256
KNN_K = 10
PCA_DIMS: tuple[int | None, ...] = (8, 16, 32, 64, 100, None)  # None == full
# Mouse 22:30 PT SEED=283 cross-track high-pass PCA bands (dropping loud surface-noise PC 0..32!)
PCA_HIGHPASS_BANDS: tuple[tuple[str, int, int], ...] = (
    ("band_8_100", 8, 100),
    ("band_16_100", 16, 100),
    ("band_32_100", 32, 100),
    ("band_32_256", 32, 256),
    ("band_100_256", 100, 256),
)
N_PERM_NULL = 200
SEED_PERM_NULL = 20262995


def default_report_path() -> Path:
    return (
        SCRIPT_DIR.parent
        / "v4_reasoning_unlock"
        / "exploratory_herbst_jpl_3family_alignment_report.json"
    )


def qwen3_snapshot_dir() -> Path:
    return (
        Path.home()
        / ".cache/huggingface/hub/models--Qwen--Qwen3-8B-Base/snapshots"
        / EXPECTED_REV_QWEN3
    )


def gemma_snapshot_dir() -> Path:
    return (
        Path.home()
        / ".cache/huggingface/hub/models--google--gemma-4-E2B-it/snapshots"
        / y2g_mod.EXPECTED_REV_E2B_IT
    )


def y2g_s101_delta_path() -> Path:
    return (
        Path.home()
        / "systemone/saved_livesync_ckpts/gemma4_e2b_it_item_y2g_spec4_l29h5"
        / "delta_Y2G_SPEC4_L29H5_s101.pt"
    )


def mistral_s101_delta_path() -> Path:
    return m7p.default_ckpt_dir() / "m7_wov7_s101_lr15_step1000.pt"


# ---------------------------------------------------------------------------
# Pure Alignment Math: Calibrated Mutual k-NN, PCA-k Compression, & Linear CKA
# ---------------------------------------------------------------------------
def center_and_pca_project(
    X: np.ndarray, pca_dim: int | tuple[int, int] | None
) -> tuple[np.ndarray, float]:
    """Center X (N, D) across items; optionally project onto top-`p` (`int`) OR bandpass `(lo, hi)`
    principal components (0-indexed half-open `[lo, min(hi, rank))`). Returns `(proj_f64, var_frac)`."""
    Xc = np.asarray(X, dtype=np.float64)
    assert np.isfinite(Xc).all(), "Non-finite input to center_and_pca_project"
    Xc = Xc - Xc.mean(axis=0, keepdims=True)
    if pca_dim is None:
        return Xc, 1.0
    U, S, _ = np.linalg.svd(Xc, full_matrices=False)
    s2 = S * S
    tot = float(s2.sum())
    if isinstance(pca_dim, tuple):
        lo, hi = int(pca_dim[0]), min(int(pca_dim[1]), int(S.size))
        assert 0 <= lo < hi, (lo, hi, int(S.size))
        proj = U[:, lo:hi] * S[lo:hi][None, :]
        var_frac = float(s2[lo:hi].sum() / max(1e-30, tot))
        return proj, var_frac
    p = min(int(pca_dim), int(S.size))
    proj = U[:, :p] * S[:p][None, :]
    var_frac = float(s2[:p].sum() / max(1e-30, tot))
    return proj, var_frac


def knn_indices_from_centered(X_proj: np.ndarray, k: int) -> np.ndarray:
    """Exact top-k cosine nearest-neighbor indices (excluding self) in fp64, deterministic tie-breaking."""
    N = int(X_proj.shape[0])
    assert 1 <= k < N, (k, N)
    norms = np.linalg.norm(X_proj, axis=1, keepdims=True)
    Xn = X_proj / np.maximum(1e-12, norms)
    sim = Xn @ Xn.T
    np.fill_diagonal(sim, -np.inf)
    idx = np.argsort(-sim, axis=1, kind="stable")[:, :k]
    return idx.astype(np.int32)


def mutual_knn_from_indices(idx_a: np.ndarray, idx_b: np.ndarray) -> float:
    """Exact Huh et al. (2024) / Herbst et al. (2026) mutual k-NN score in [0, 1]."""
    assert idx_a.shape == idx_b.shape
    N, k = idx_a.shape
    matches = (idx_a[:, :, None] == idx_b[:, None, :]).any(axis=-1).sum(axis=-1)
    return float(matches.mean() / float(k))


def permutation_null_mknn(
    idx_a: np.ndarray, idx_b: np.ndarray, n_perm: int = N_PERM_NULL, seed: int = SEED_PERM_NULL
) -> dict[str, float]:
    """Empirical random-pairing permutation null for mutual k-NN (perm_p99 + exact analytical expectation)."""
    N, k = idx_a.shape
    rng = np.random.default_rng(int(seed))
    vals = np.empty(n_perm, dtype=np.float64)
    for t in range(n_perm):
        perm = rng.permutation(N)
        inv_perm = np.empty(N, dtype=np.int32)
        inv_perm[perm] = np.arange(N, dtype=np.int32)
        idx_b_perm = inv_perm[idx_b[perm]]
        vals[t] = mutual_knn_from_indices(idx_a, idx_b_perm)
    return {
        "analytical_expected": round(float(k) / float(N - 1), 6),
        "perm_mean": round(float(vals.mean()), 6),
        "perm_p99": round(float(np.percentile(vals, 99)), 6),
    }


def calibrate_mknn(raw: float, analytical_null: float) -> float:
    """Exact excess mutual k-NN calibrated against analytical expectation k / (N - 1)."""
    return float((raw - analytical_null) / max(1e-12, 1.0 - analytical_null))


def linear_cka_centered(X: np.ndarray, Y: np.ndarray) -> float:
    """Standard Kornblith et al. (2019) Linear CKA (defensively centered in fp64)."""
    Xc = np.asarray(X, dtype=np.float64)
    Yc = np.asarray(Y, dtype=np.float64)
    Xc = Xc - Xc.mean(axis=0, keepdims=True)
    Yc = Yc - Yc.mean(axis=0, keepdims=True)
    Gx = Xc @ Xc.T
    Gy = Yc @ Yc.T
    num = float(np.sum(Gx * Gy))
    den = math.sqrt(max(1e-30, float(np.sum(Gx * Gx)) * float(np.sum(Gy * Gy))))
    return float(num / den)


def label_knn_purity(idx: np.ndarray, labels: np.ndarray) -> float:
    """Fraction of each item's top-k neighbors sharing the same discrete label (e.g., gold digit)."""
    lab = np.asarray(labels)
    same = (lab[idx] == lab[:, None])
    return float(same.mean())


def layer_matrix_mknn(
    reps_a: np.ndarray,  # (L_a, N, D_a)
    reps_b: np.ndarray,  # (L_b, N, D_b)
    k: int = KNN_K,
    pca_dim: int | None = None,
) -> dict[str, Any]:
    """Compute full (L_a, L_b) mutual k-NN matrix, peak vs final layer stats, and diagonal depth curve."""
    La, N, _ = reps_a.shape
    Lb, Nb, _ = reps_b.shape
    assert N == Nb, (N, Nb)

    idx_a = [knn_indices_from_centered(center_and_pca_project(reps_a[la], pca_dim)[0], k) for la in range(La)]
    idx_b = [knn_indices_from_centered(center_and_pca_project(reps_b[lb], pca_dim)[0], k) for lb in range(Lb)]

    mat = np.zeros((La, Lb), dtype=np.float64)
    for la in range(La):
        for lb in range(Lb):
            mat[la, lb] = mutual_knn_from_indices(idx_a[la], idx_b[lb])

    best_flat = int(np.argmax(mat))
    best_la, best_lb = divmod(best_flat, Lb)
    peak_val = float(mat[best_la, best_lb])
    final_val = float(mat[La - 1, Lb - 1])
    exact_null = float(k) / float(N - 1)
    null_info = permutation_null_mknn(idx_a[best_la], idx_b[best_lb], n_perm=N_PERM_NULL)

    deciles: dict[str, float] = {}
    for d_i in range(1, 11):
        frac = d_i / 10.0
        la_d = min(La - 1, max(0, int(round(frac * (La - 1)))))
        lb_d = min(Lb - 1, max(0, int(round(frac * (Lb - 1)))))
        deciles[f"{d_i * 10}pct"] = round(float(mat[la_d, lb_d]), 5)

    cka_peak = linear_cka_centered(
        center_and_pca_project(reps_a[best_la], pca_dim)[0],
        center_and_pca_project(reps_b[best_lb], pca_dim)[0],
    )
    cka_final = linear_cka_centered(
        center_and_pca_project(reps_a[La - 1], pca_dim)[0],
        center_and_pca_project(reps_b[Lb - 1], pca_dim)[0],
    )

    return {
        "L_a": La,
        "L_b": Lb,
        "N": N,
        "k_nn": k,
        "peak_layer_a": int(best_la),
        "peak_layer_b": int(best_lb),
        "peak_depth_frac_a": round(float(best_la + 1) / float(La), 4),
        "peak_depth_frac_b": round(float(best_lb + 1) / float(Lb), 4),
        "peak_mknn": round(peak_val, 5),
        "peak_cal_mknn": round(calibrate_mknn(peak_val, exact_null), 5),
        "final_mknn": round(final_val, 5),
        "final_cal_mknn": round(calibrate_mknn(final_val, exact_null), 5),
        "peak_minus_final_mknn": round(peak_val - final_val, 5),
        "peaks_strictly_before_final": bool(best_la < La - 1 and best_lb < Lb - 1 and peak_val > final_val),
        "cka_peak": round(cka_peak, 5),
        "cka_final": round(cka_final, 5),
        "perm_null": null_info,
        "matched_depth_deciles_mknn": deciles,
        "_mat": mat,  # popped before JSON write
    }


def pca_sweep_at_pair(
    X_a: np.ndarray,  # (N, D_a)
    X_b: np.ndarray,  # (N, D_b)
    k: int = KNN_K,
) -> dict[str, Any]:
    """Sweep BOTH Herbst low-pass PCA (`p in {8,16,32,64,100,full}`) AND Mouse 22:30 PT high-pass
    PCA bands (`band_8_100`, `band_16_100`, `band_32_100`, `band_32_256`, `band_100_256`) at a fixed
    layer pair (factoring SVD ONCE per matrix for speed & exactness!)."""
    Xa_c = np.asarray(X_a, dtype=np.float64)
    Xb_c = np.asarray(X_b, dtype=np.float64)
    assert np.isfinite(Xa_c).all() and np.isfinite(Xb_c).all()
    Xa_c = Xa_c - Xa_c.mean(axis=0, keepdims=True)
    Xb_c = Xb_c - Xb_c.mean(axis=0, keepdims=True)
    Ua, Sa, _ = np.linalg.svd(Xa_c, full_matrices=False)
    Ub, Sb, _ = np.linalg.svd(Xb_c, full_matrices=False)
    sa2, sb2 = Sa * Sa, Sb * Sb
    tot_a, tot_b = max(1e-30, float(sa2.sum())), max(1e-30, float(sb2.sum()))
    max_r = min(int(Sa.size), int(Sb.size))

    out: dict[str, Any] = {}
    raw_by_key: dict[str, float] = {}

    def _eval_slice(pk: str, lo: int, hi: int | None) -> None:
        if hi is None:
            pa, pb = Xa_c, Xb_c
            va, vb = 1.0, 1.0
        else:
            hi_a, hi_b = min(hi, int(Sa.size)), min(hi, int(Sb.size))
            if lo >= hi_a or lo >= hi_b:
                return
            pa = Ua[:, lo:hi_a] * Sa[lo:hi_a][None, :]
            pb = Ub[:, lo:hi_b] * Sb[lo:hi_b][None, :]
            va = float(sa2[lo:hi_a].sum() / tot_a)
            vb = float(sb2[lo:hi_b].sum() / tot_b)
        ia = knn_indices_from_centered(pa, k)
        ib = knn_indices_from_centered(pb, k)
        mv = mutual_knn_from_indices(ia, ib)
        cka = linear_cka_centered(pa, pb)
        raw_by_key[pk] = mv
        out[pk] = {
            "mknn": round(mv, 5),
            "cka": round(cka, 5),
            "var_frac_a": round(va, 4),
            "var_frac_b": round(vb, 4),
        }

    for p in PCA_DIMS:
        pk = "full" if p is None else f"pca_{p}"
        _eval_slice(pk, 0, p)
    for bname, lo, hi in PCA_HIGHPASS_BANDS:
        if lo < max_r - 1:
            _eval_slice(bname, lo, hi)

    full_mknn = raw_by_key["full"]
    best_p_key = max(raw_by_key.keys(), key=lambda key: raw_by_key[key])
    best_val = raw_by_key[best_p_key]
    max_le100 = max(raw_by_key[f"pca_{p}"] for p in (8, 16, 32, 64, 100) if f"pca_{p}" in raw_by_key)
    hp_keys = [bn for bn, _, _ in PCA_HIGHPASS_BANDS if bn in raw_by_key]
    best_hp_key = max(hp_keys, key=lambda key: raw_by_key[key]) if hp_keys else None
    best_hp_val = raw_by_key[best_hp_key] if best_hp_key is not None else None
    top100_val = raw_by_key.get("pca_100", full_mknn)
    return {
        "by_dim": out,
        "best_pca_key": best_p_key,
        "best_pca_mknn": round(best_val, 5),
        "best_minus_full_mknn": round(best_val - full_mknn, 5),
        "pca_le100_improves_or_matches_full": bool(max_le100 >= full_mknn - 0.005),
        "best_highpass_key": best_hp_key,
        "best_highpass_mknn": round(best_hp_val, 5) if best_hp_val is not None else None,
        "best_highpass_minus_top100": round(best_hp_val - top100_val, 5) if best_hp_val is not None else None,
    }


# ---------------------------------------------------------------------------
# Lossless Shared Dataset Builder (Zero Text Stored in JSON)
# ---------------------------------------------------------------------------
def build_shared_prompt_sets() -> dict[str, Any]:
    """Build exact deterministic ground-truth raw strings + metadata for:
      - struct_480 (160 s3a:table_rows_not_recent + 160 V:T2_table_markdown + 160 scope_V1:py_nocmt)
        directly from ground-truth Gemma eval records (with exact encode_raw round-trip assert) & Item V!
      - dolly_256  (first 256 user prompts from W3's exact deterministic 1,024-prompt curated Dolly pool,
        using the EXACT forbid sets from m7p/y2g_mod verified against EXPECTED_W3_DOLLY_PROMPT_IDS_SHA
        AND EXPECTED_W3_DOLLY_ROW_IDXS_SHA!).
    """
    import pyarrow.parquet as pq
    from transformers import AutoTokenizer

    gtok = AutoTokenizer.from_pretrained(str(gemma_snapshot_dir()), local_files_only=True)
    qtok = AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B-Base", local_files_only=True)

    # 1. Ground-truth lossless 480 structured variable-binding raw prompts + gold/comp digits
    v_items = abv_mod.generate_item_v_dataset(abv_mod.SEED_V_GEN, abv_mod.N_PER_CELL)
    g_recs, g_sl, _, _ = g2s1_mod.build_g1_eval_records(gtok)
    eval_raw = [gtok.decode(r["ids_raw"][1:], skip_special_tokens=False) for r in g_recs]

    struct_raw: list[str] = []
    struct_cells: list[str] = []
    struct_gold_digits: list[int] = []
    struct_comp_digits: list[int] = []

    for cname in STRUCT_CELLS_4:
        if cname.startswith("V:"):
            sub_v = [x for x in v_items if str(x["cell"]) == cname]
            assert len(sub_v) == 160, (cname, len(sub_v))
            for x in sub_v:
                rp = str(x["raw_prompt"])
                assert rp.endswith(" "), f"Expected trailing space on {cname} raw_prompt: {rp[-15:]!r}"
                struct_raw.append(rp)
                struct_cells.append(cname)
                struct_gold_digits.append(int(str(x["ans_str"])))
                struct_comp_digits.append(int(str(x["comp_str"])))
        else:
            g_idxs = g_sl[cname]
            assert len(g_idxs) == 160, (cname, len(g_idxs))
            for gi in g_idxs:
                gr = g_recs[gi]
                rp = gtok.decode(gr["ids_raw"][1:], skip_special_tokens=False)
                # Strict lossless round-trip assertion!
                assert g1_mod.encode_raw(gtok, rp) == gr["ids_raw"], f"Lossy decode on {cname} gi={gi}"
                struct_raw.append(rp)
                struct_cells.append(cname)
                struct_gold_digits.append(int(str(gr["ans_str"])))
                struct_comp_digits.append(int(str(gr["comp_str"])))

    assert len(struct_raw) == 640
    assert all(0 <= d <= 9 for d in struct_gold_digits), "Invalid gold digit"
    assert all(0 <= d <= 9 for d in struct_comp_digits), "Invalid comp digit"

    # 2. Exact W3 Dolly-1,024 selection (bit-for-bit matching m7p / y2g_mod forbid sets!)
    mix = v0935.build_training_mixes(qtok, gtok, eval_raw)
    assert v0935.sha256_id_lists(mix["broad_ids"]) == y2g_mod.iw_mod.EXPECTED_BROAD_MIX_SHA
    broad_raw = [gtok.decode(x[1:], skip_special_tokens=False) for x in mix["broad_ids"]]
    xs_raw_prompts, _, _ = m7p.build_xstruct_14_raw_prompts(set(eval_raw), n_per=80)
    xs_g_ids = [g1_mod.encode_primary(gtok, p) for p in xs_raw_prompts]
    assert v0935.sha256_id_lists(xs_g_ids) == y2g_mod.iw_mod.EXPECTED_XSTRUCT_FULL_SHA
    xs_g_dec = [gtok.decode(x[1:], skip_special_tokens=False) for x in xs_g_ids]
    w_ids, _, _, w_audit = y2g_mod.iw_mod.build_item_w_training_mix(
        mix["broad_items"], mix["broad_ids"], [int(x) for x in mix["broad_ans"]],
        [int(x) for x in mix["d10_tids"]], gtok, eval_raw, xs_g_dec, v_items, y2g_mod.w2_mod.SEED_W_GEN_REUSED,
    )
    assert w_audit["w_ids_sha256"] == y2g_mod.w2_mod.EXPECTED_W_MIX_IDS_SHA
    varied_w_raw = [gtok.decode(x[1:], skip_special_tokens=False) for x in w_ids]

    chat50_reqs = list(json.loads(v0935.default_chat50_path().read_text(encoding="utf-8"))["requests"])
    kd_fresh_p = y2g_mod.kd_mod.default_chat_held_prompts_path()
    kd_raw_txt = [str(json.loads(l)["user"]).strip() for l in kd_fresh_p.read_text(encoding="utf-8").splitlines() if l.strip()]

    tb = y2g_mod.tb_mod
    chat50_g_ids, _ = c50_mod.build_chat50_prompt_ids(gtok)
    wt_g_fish, _, cf_g_prompts, ch_g_prompts, _ = tb.build_disjoint_wt2_and_chat_prompts(qtok, gtok, chat50_reqs)
    kd_g_ids, kd_g_audit = y2g_mod.kd_mod.build_fresh_chat_prompts_and_audit(
        kd_fresh_p, gtok, chat50_reqs, cf_g_prompts + ch_g_prompts, wt_g_fish, xs_g_ids, eval_raw, v_items, broad_raw, varied_w_raw,
    )
    assert kd_g_audit["prompt_ids_sha256"] == w3_mod.EXPECTED_KD_FRESH_PROMPT_IDS_SHA

    forbid_for_dolly = {
        "chat50": chat50_reqs,
        "r0_chat_96": [gtok.decode(ids, skip_special_tokens=True) for ids in (cf_g_prompts + ch_g_prompts)],
        "kd_fresh_100": kd_raw_txt,
        "eval_raw": eval_raw,
        "item_v": [str(x["raw_prompt"]) for x in v_items],
        "xstruct_14": xs_g_dec,
        "broad_9600": broad_raw,
        "w_mix_9600": varied_w_raw,
    }
    forbid_g_ids = {"chat50": chat50_g_ids, "r0_chat_96": cf_g_prompts + ch_g_prompts, "kd_fresh_100": kd_g_ids}

    dolly_p = w3_mod.default_dolly_path()
    dolly_g_ids, dolly_audit = w3_mod.build_dolly_w3_chat_pool_and_audit(
        gtok, dolly_p, forbid_for_dolly, forbid_g_ids,
        n_per_cat=w3_mod.N_CHAT_PER_CAT, seed=w3_mod.SEED_W3_DOLLY_PICK,
    )
    assert dolly_audit["prompt_ids_sha256"] == w3s_mod.EXPECTED_W3_DOLLY_PROMPT_IDS_SHA
    assert dolly_audit["selected_row_indices_sha256"] == w3s_mod.EXPECTED_W3_DOLLY_ROW_IDXS_SHA

    tbl = pq.read_table(dolly_p)
    cols = tbl.to_pydict()
    forbid_norm = {w3_mod._norm_ws(t) for xs in forbid_for_dolly.values() for t in xs if str(t).strip()}
    forbid_g12: set[tuple[str, ...]] = set()
    for xs in forbid_for_dolly.values():
        for t in xs:
            forbid_g12 |= w3_mod._grams12(str(t))
    forbid_id_set = {tuple(int(t) for t in ids) for id_lists in forbid_g_ids.values() for ids in id_lists}

    by_cat: dict[str, list[tuple[int, str, list[int]]]] = {c: [] for c in w3_mod.DOLLY_CATEGORIES_8}
    seen_norm: set[str] = set()
    for idx in range(int(tbl.num_rows)):
        cat = str(cols["category"][idx] or "").strip()
        if cat not in by_cat:
            continue
        inst = w3_mod._extract_argilla_curated_text(cols["new-instruction"][idx], cols["original-instruction"][idx])
        ctx = w3_mod._extract_argilla_curated_text(cols["new-context"][idx], cols["original-context"][idx])
        user_txt = inst if not ctx else f"{inst}\n\n{ctx}"
        if not (15 <= len(user_txt) <= 600):
            continue
        nw = w3_mod._norm_ws(user_txt)
        if not nw or nw in seen_norm or nw in forbid_norm:
            continue
        if bool(w3_mod._grams12(user_txt) & forbid_g12):
            continue
        u_g = str(gtok.apply_chat_template([{"role": "user", "content": user_txt}], tokenize=False, add_generation_prompt=True, enable_thinking=False))
        g_ids = [int(t) for t in gtok.encode(u_g, add_special_tokens=False)]
        if not (12 <= len(g_ids) <= 160 and g_ids[0] == y2g_mod.BOS_ID and g_ids[1] != y2g_mod.BOS_ID):
            continue
        if tuple(g_ids) in forbid_id_set:
            continue
        seen_norm.add(nw)
        by_cat[cat].append((idx, user_txt, g_ids))

    rng = np.random.default_rng(int(w3_mod.SEED_W3_DOLLY_PICK))
    picked: list[tuple[int, str, list[int]]] = []
    for cat in w3_mod.DOLLY_CATEGORIES_8:
        pool = by_cat[cat]
        for pi in rng.permutation(len(pool))[: w3_mod.N_CHAT_PER_CAT].tolist():
            picked.append(pool[int(pi)])
    picked = [picked[i] for i in rng.permutation(len(picked)).tolist()]
    assert [x[2] for x in picked] == dolly_g_ids, "Dolly user extraction parity failed!"
    dolly_256 = [x[1] for x in picked[:N_DOLLY_PROSE]]
    assert len(dolly_256) == N_DOLLY_PROSE

    return {
        "struct_raw": struct_raw,
        "struct_cells": struct_cells,
        "struct_gold_digits": np.asarray(struct_gold_digits, dtype=np.int64),
        "struct_comp_digits": np.asarray(struct_comp_digits, dtype=np.int64),
        "dolly_raw": dolly_256,
        "struct_raw_sha256": hashlib.sha256("\x00".join(struct_raw).encode("utf-8")).hexdigest(),
        "dolly_256_sha256": hashlib.sha256("\x00".join(dolly_256).encode("utf-8")).hexdigest(),
        "dolly_w3_prompt_ids_sha256": dolly_audit["prompt_ids_sha256"],
    }


# ---------------------------------------------------------------------------
# Generic Inner-Decoder Streaming Layer-Output Extractor (fp32 Safe, No lm_head!)
# ---------------------------------------------------------------------------
def extract_all_layer_reps(
    text_model: Any,
    layers_module: Any,
    token_id_seqs: list[list[int]],
    pad_id: int,
    dev: Any,
    has_leading_bos: bool,
    want_mean_pools: bool = True,
    batch_size: int = 16,
) -> dict[str, np.ndarray]:
    """Capture every decoder block's post-layer pre-final-RMSNorm output (L, N, D) in np.float32
    by running ONLY the inner text decoder (`lm(input_ids=..., attention_mask=..., use_cache=False)`,
    completely skipping full-vocab lm_head logits to save 3-6 GB VRAM!).

    Returns dict with:
      - `last_tok`: final non-pad token position
      - `mean_pool` (if `want_mean_pools`): NaN-safe mean over all non-pad tokens
      - `mean_pool_nobos` (if `want_mean_pools`): NaN-safe mean over non-pad tokens excluding pos 0 when
        `has_leading_bos=True` (controls for Gemma/Mistral BOS-sink vs Qwen3 no-BOS asymmetry!).
    """
    import torch

    N = len(token_id_seqs)
    assert N > 0 and all(len(s) >= 2 for s in token_id_seqs), "All sequences must have len >= 2"
    n_layers = len(layers_module)
    D: int | None = None
    last_out: np.ndarray | None = None
    mean_out: np.ndarray | None = None
    mean_nobos_out: np.ndarray | None = None

    order = sorted(range(N), key=lambda i: (len(token_id_seqs[i]), i))
    cur_state: dict[str, Any] = {}

    def _make_hook(li: int):
        def _hook(_mod: Any, _inp: Any, out: Any) -> None:
            h = out[0] if isinstance(out, tuple) else out  # (B, L_max, D)
            nonlocal D, last_out, mean_out, mean_nobos_out
            if last_out is None:
                D = int(h.shape[-1])
                last_out = np.empty((n_layers, N, D), dtype=np.float32)
                if want_mean_pools:
                    mean_out = np.empty((n_layers, N, D), dtype=np.float32)
                    mean_nobos_out = np.empty((n_layers, N, D), dtype=np.float32)
            lp_t = cur_state["lp_t"]
            att_b = cur_state["att_b"]
            att_nb_b = cur_state["att_nb_b"]
            inv_len = cur_state["inv_len"]
            inv_len_nb = cur_state["inv_len_nb"]
            b_idx = cur_state["b_idx"]
            bar = cur_state["bar"]

            h_f32 = h.float()
            last_out[li, b_idx] = h_f32[bar, lp_t, :].cpu().numpy()
            if want_mean_pools:
                z0 = torch.zeros((), dtype=torch.float32, device=h.device)
                hm_all = torch.where(att_b, h_f32, z0).sum(dim=1) * inv_len
                hm_nb = torch.where(att_nb_b, h_f32, z0).sum(dim=1) * inv_len_nb
                mean_out[li, b_idx] = hm_all.cpu().numpy()
                mean_nobos_out[li, b_idx] = hm_nb.cpu().numpy()
        return _hook

    hooks = [layers_module[l].register_forward_hook(_make_hook(l)) for l in range(n_layers)]
    try:
        with torch.inference_mode():
            for st in range(0, N, batch_size):
                b_idx = order[st : st + batch_size]
                seqs = [token_id_seqs[i] for i in b_idx]
                B = len(seqs)
                L_max = max(len(s) for s in seqs)
                inp = torch.full((B, L_max), int(pad_id), dtype=torch.long, device=dev)
                att = torch.zeros((B, L_max), dtype=torch.long, device=dev)
                lp_list: list[int] = []
                for j, s in enumerate(seqs):
                    lj = len(s)
                    inp[j, :lj] = torch.tensor(s, dtype=torch.long)
                    att[j, :lj] = 1
                    lp_list.append(lj - 1)
                att_nb = att.clone()
                if has_leading_bos:
                    att_nb[:, 0] = 0
                cur_state["lp_t"] = torch.tensor(lp_list, dtype=torch.long, device=dev)
                cur_state["att_b"] = att.bool().unsqueeze(-1)
                cur_state["att_nb_b"] = att_nb.bool().unsqueeze(-1)
                cur_state["inv_len"] = 1.0 / att.float().sum(dim=1, keepdim=True).clamp_min(1.0)
                cur_state["inv_len_nb"] = 1.0 / att_nb.float().sum(dim=1, keepdim=True).clamp_min(1.0)
                cur_state["b_idx"] = np.asarray(b_idx, dtype=np.int64)
                cur_state["bar"] = torch.arange(B, device=dev)
                _ = text_model(input_ids=inp, attention_mask=att, use_cache=False)
                del inp, att, att_nb
    finally:
        for h in hooks:
            h.remove()
        cur_state.clear()

    assert last_out is not None and np.isfinite(last_out).all(), "Non-finite last_tok reps!"
    res: dict[str, np.ndarray] = {"last_tok": last_out}
    if want_mean_pools:
        assert mean_out is not None and np.isfinite(mean_out).all(), "Non-finite mean_pool reps!"
        assert mean_nobos_out is not None and np.isfinite(mean_nobos_out).all(), "Non-finite mean_pool_nobos reps!"
        res["mean_pool"] = mean_out
        res["mean_pool_nobos"] = mean_nobos_out
    return res


# ---------------------------------------------------------------------------
# CPU Self-Test (--mode self_test)
# ---------------------------------------------------------------------------
def run_self_test() -> None:
    import torch
    from transformers import AutoConfig

    w3s_mod.assert_gpu_power_cap_le_300w(300.01)
    assert "paper" not in default_report_path().resolve().parts
    kv14_mod._assert_no_privacy_leak(Path(__file__).read_text(encoding="utf-8"), "self_script")

    # 1. Exact math unit tests on synthetic data (orthogonal invariance + low-rank PCA denoising lift!)
    rng = np.random.default_rng(20262996)
    N, D_a, D_b = 120, 64, 96
    Z = rng.standard_normal((N, 12))
    Ua, _, _ = np.linalg.svd(rng.standard_normal((D_a, 12)), full_matrices=False)
    Ub, _, _ = np.linalg.svd(rng.standard_normal((D_b, 12)), full_matrices=False)
    Xa_clean = Z @ Ua.T
    Xb_clean = Z @ Ub.T
    ia = knn_indices_from_centered(center_and_pca_project(Xa_clean, None)[0], 10)
    ib = knn_indices_from_centered(center_and_pca_project(Xb_clean, None)[0], 10)
    assert abs(mutual_knn_from_indices(ia, ib) - 1.0) <= 1e-12
    assert abs(linear_cka_centered(Xa_clean, Xb_clean) - 1.0) <= 1e-10
    Xa_noisy = Xa_clean + 0.35 * rng.standard_normal((N, D_a))
    Xb_noisy = Xb_clean + 0.35 * rng.standard_normal((N, D_b))
    sw = pca_sweep_at_pair(Xa_noisy, Xb_noisy, k=10)
    assert sw["by_dim"]["pca_16"]["mknn"] > sw["by_dim"]["full"]["mknn"], sw
    pn = permutation_null_mknn(ia, ib, n_perm=50, seed=123)
    assert abs(pn["perm_mean"] - (10.0 / 119.0)) < 0.03, pn

    # 2. Verify all 3 model snapshots, configs, & both repair delta schemas
    assert gemma_snapshot_dir().is_dir() and m7g1.mistral_snapshot_dir().is_dir() and qwen3_snapshot_dir().is_dir()
    q_cfg = AutoConfig.from_pretrained(str(qwen3_snapshot_dir()), local_files_only=True)
    assert int(q_cfg.num_hidden_layers) == 36 and int(q_cfg.hidden_size) == 4096
    y2g_ck = torch.load(y2g_s101_delta_path(), map_location="cpu", weights_only=True)
    got_y2g = {tuple(int(z) for z in str(k).split(":")) for k in y2g_ck["dq"].keys()}
    assert got_y2g == set(y2g_mod.Y2G_HEADS), (got_y2g, y2g_mod.Y2G_HEADS)
    m7_sha = old_s2.sha256_file(mistral_s101_delta_path())
    assert m7_sha == m7opt.EXPECTED_WOV7_S101_1000_SHA

    # 3. Exercise full shared dataset builder (W3 Dolly exact SHA parity + lossless struct round-trip!)
    ds = build_shared_prompt_sets()
    assert len(ds["struct_raw"]) == 640 and len(ds["dolly_raw"]) == N_DOLLY_PROSE
    assert "band_32_100" in sw["by_dim"]
    assert json.dumps({"sw": sw, "pn": pn, "struct_sha": ds["struct_raw_sha256"]}, allow_nan=False)

    print(
        f"SELF_TEST_OK: Item Herbst-JPL | mKNN/CKA & PCA+highpass bands verified "
        f"(pca_16={sw['by_dim']['pca_16']['mknn']:.3f} > full={sw['by_dim']['full']['mknn']:.3f}) | "
        f"struct=640 (4x160 incl V:T1, sha={ds['struct_raw_sha256'][:12]}), dolly=256 (w3_sha={ds['dolly_w3_prompt_ids_sha256'][:12]}) | "
        f"3 snapshots + Y2-G & M7_WOV7 s101 verified | power<=300W | privacy clean.",
        flush=True,
    )


# ---------------------------------------------------------------------------
# Main Run (--mode run)
# ---------------------------------------------------------------------------
def run_all() -> None:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    t0 = time.time()
    assert platform.system() == "Linux" and torch.cuda.is_available()
    pwr_cap = w3s_mod.assert_gpu_power_cap_le_300w(300.01)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    assert not torch.backends.cuda.matmul.allow_tf32 and not torch.backends.cudnn.allow_tf32

    rep_path = default_report_path()
    assert "paper" not in rep_path.resolve().parts
    rep_path.parent.mkdir(parents=True, exist_ok=True)
    dev = torch.device("cuda")

    print("[Herbst-JPL] Building exact matched lossless datasets (struct 480 + curated Dolly 256)...", flush=True)
    ds = build_shared_prompt_sets()
    struct_raw = ds["struct_raw"]
    dolly_raw = ds["dolly_raw"]
    gold_digits = ds["struct_gold_digits"]

    reps: dict[str, dict[str, dict[str, np.ndarray]]] = {}

    # ---- MODEL 1: Gemma-4-E2B-it (UNTOUCHED + REPAIRED Y2-G s101@1000) ----
    print("[Herbst-JPL] 1/3 Loading google/gemma-4-E2B-it via gc_mod.load_base_model (bf16, sdpa)...", flush=True)
    gtok = AutoTokenizer.from_pretrained(str(gemma_snapshot_dir()), local_files_only=True)
    g_pad = int(gtok.pad_token_id if gtok.pad_token_id is not None else 0)
    g_struct_raw_ids = [g1_mod.encode_raw(gtok, p) for p in struct_raw]
    g_struct_pri_ids = [g1_mod.encode_primary(gtok, p) for p in struct_raw]
    g_dolly_raw_ids = [[y2g_mod.BOS_ID] + [int(x) for x in gtok.encode(p, add_special_tokens=False)] for p in dolly_raw]
    g_dolly_pri_ids = [
        [int(x) for x in gtok.encode(
            str(gtok.apply_chat_template([{"role": "user", "content": p}], tokenize=False, add_generation_prompt=True, enable_thinking=False)),
            add_special_tokens=False,
        )]
        for p in dolly_raw
    ]
    for seq_list in (g_struct_raw_ids, g_struct_pri_ids, g_dolly_raw_ids, g_dolly_pri_ids):
        assert all(s[0] == y2g_mod.BOS_ID and (len(s) < 2 or s[1] != y2g_mod.BOS_ID) for s in seq_list)

    g_model, g_lm, g_layers, g_norm, g_lm_head, _g_softcap = gc_mod.load_base_model(
        gemma_snapshot_dir(), "gemma4"
    )
    gp_mod.set_gemma_attn_impl(g_model, "sdpa")
    for p in g_model.parameters():
        p.requires_grad_(False)
    del p
    g_model.eval()
    assert len(g_layers) == 35, len(g_layers)

    reps["gemma_unt"] = {
        "struct_raw": extract_all_layer_reps(g_lm, g_layers, g_struct_raw_ids, g_pad, dev, has_leading_bos=True, want_mean_pools=True),
        "struct_pri": extract_all_layer_reps(g_lm, g_layers, g_struct_pri_ids, g_pad, dev, has_leading_bos=True, want_mean_pools=False),
        "dolly_raw": extract_all_layer_reps(g_lm, g_layers, g_dolly_raw_ids, g_pad, dev, has_leading_bos=True, want_mean_pools=True),
        "dolly_pri": extract_all_layer_reps(g_lm, g_layers, g_dolly_pri_ids, g_pad, dev, has_leading_bos=True, want_mean_pools=False),
    }

    # Apply verified Y2-G SPEC4+L29H5 s101@1000 Q-row delta on Gemma (with strict head & shape asserts!)
    y2g_p = y2g_s101_delta_path()
    y2g_sha = old_s2.sha256_file(y2g_p)
    y2g_ck = torch.load(y2g_p, map_location="cpu", weights_only=True)
    applied_g_heads: set[tuple[int, int]] = set()
    with torch.no_grad():
        for k_lh, d_cpu in y2g_ck["dq"].items():
            li, hi = (int(z) for z in str(k_lh).split(":"))
            sa = g_layers[li].self_attn
            hd = int(sa.head_dim)
            assert tuple(d_cpu.shape) == (hd, int(sa.q_proj.in_features)), (k_lh, d_cpu.shape, hd)
            r0, r1 = hi * hd, (hi + 1) * hd
            w = sa.q_proj.weight
            w[r0:r1].copy_((w[r0:r1].detach().float() + d_cpu.to(device=w.device, dtype=torch.float32)).to(w.dtype))
            applied_g_heads.add((li, hi))
    assert applied_g_heads == set(y2g_mod.Y2G_HEADS), (applied_g_heads, y2g_mod.Y2G_HEADS)

    reps["gemma_rep"] = {
        "struct_pri": extract_all_layer_reps(g_lm, g_layers, g_struct_pri_ids, g_pad, dev, has_leading_bos=True, want_mean_pools=False),
        "dolly_pri": extract_all_layer_reps(g_lm, g_layers, g_dolly_pri_ids, g_pad, dev, has_leading_bos=True, want_mean_pools=False),
    }
    g_pre_diff_s = float(np.abs(reps["gemma_rep"]["struct_pri"]["last_tok"][:18] - reps["gemma_unt"]["struct_pri"]["last_tok"][:18]).max())
    g_pre_diff_d = float(np.abs(reps["gemma_rep"]["dolly_pri"]["last_tok"][:18] - reps["gemma_unt"]["dolly_pri"]["last_tok"][:18]).max())
    assert g_pre_diff_s == 0.0 and g_pre_diff_d == 0.0, (g_pre_diff_s, g_pre_diff_d)

    del g_model, g_lm, g_layers, g_norm, g_lm_head, y2g_ck
    gc.collect()
    torch.cuda.empty_cache()

    # ---- MODEL 2: Mistral-7B-Instruct-v0.3 (UNTOUCHED + REPAIRED M7_WOV7 s101@1000) ----
    print("[Herbst-JPL] 2/3 Loading mistralai/Mistral-7B-Instruct-v0.3 (bf16, sdpa)...", flush=True)
    mtok = AutoTokenizer.from_pretrained(str(m7g1.mistral_snapshot_dir()), local_files_only=True)
    m7g1.verify_mistral_tokenizer_hygiene(mtok)
    m_struct_raw_ids = [m7g1.render_mistral_forms(mtok, p)["raw"][1] for p in struct_raw]
    m_struct_pri_ids = [m7g1.render_mistral_forms(mtok, p)["pri_space"][1] for p in struct_raw]
    m_dolly_raw_ids = [[m7g1.MISTRAL_BOS_ID] + [int(x) for x in mtok.encode(p, add_special_tokens=False)] for p in dolly_raw]
    m_dolly_pri_ids = [
        [int(x) for x in mtok.encode(
            str(mtok.apply_chat_template([{"role": "user", "content": p}], tokenize=False, add_generation_prompt=True)),
            add_special_tokens=False,
        )]
        for p in dolly_raw
    ]
    for seq_list in (m_struct_raw_ids, m_struct_pri_ids, m_dolly_raw_ids, m_dolly_pri_ids):
        assert all(s[0] == m7g1.MISTRAL_BOS_ID and (len(s) < 2 or s[1] != m7g1.MISTRAL_BOS_ID) for s in seq_list)

    m_model = AutoModelForCausalLM.from_pretrained(
        str(m7g1.mistral_snapshot_dir()), dtype=torch.bfloat16, local_files_only=True, attn_implementation="sdpa"
    ).to(dev)
    for p in m_model.parameters():
        p.requires_grad_(False)
    del p
    m_model.eval()
    m_lm = m_model.model
    m_layers = m_lm.layers
    assert len(m_layers) == 32, len(m_layers)
    hd_m = m7g1.MISTRAL_HEAD_DIM
    orig_q_m = {
        (li, hi): m_layers[li].self_attn.q_proj.weight.detach()[hi * hd_m : (hi + 1) * hd_m, :].cpu().clone()
        for (li, hi) in m7p.M7_WOV7_HEADS
    }

    reps["mistral_unt"] = {
        "struct_raw": extract_all_layer_reps(m_lm, m_layers, m_struct_raw_ids, m7g1.MISTRAL_PAD_ID, dev, has_leading_bos=True, want_mean_pools=True),
        "struct_pri": extract_all_layer_reps(m_lm, m_layers, m_struct_pri_ids, m7g1.MISTRAL_PAD_ID, dev, has_leading_bos=True, want_mean_pools=False),
        "dolly_raw": extract_all_layer_reps(m_lm, m_layers, m_dolly_raw_ids, m7g1.MISTRAL_PAD_ID, dev, has_leading_bos=True, want_mean_pools=True),
        "dolly_pri": extract_all_layer_reps(m_lm, m_layers, m_dolly_pri_ids, m7g1.MISTRAL_PAD_ID, dev, has_leading_bos=True, want_mean_pools=False),
    }

    m7_p = mistral_s101_delta_path()
    m7_sha = old_s2.sha256_file(m7_p)
    assert m7_sha == m7opt.EXPECTED_WOV7_S101_1000_SHA
    dq_m7 = m7lr15.load_saved_dq_ckpt(m7_p, m7p.M7_WOV7_HEADS)
    m7p.apply_or_restore_mistral_q_deltas(m_lm, orig_q_m, dq_m7)

    reps["mistral_rep"] = {
        "struct_pri": extract_all_layer_reps(m_lm, m_layers, m_struct_pri_ids, m7g1.MISTRAL_PAD_ID, dev, has_leading_bos=True, want_mean_pools=False),
        "dolly_pri": extract_all_layer_reps(m_lm, m_layers, m_dolly_pri_ids, m7g1.MISTRAL_PAD_ID, dev, has_leading_bos=True, want_mean_pools=False),
    }
    m_pre_diff_s = float(np.abs(reps["mistral_rep"]["struct_pri"]["last_tok"][:18] - reps["mistral_unt"]["struct_pri"]["last_tok"][:18]).max())
    m_pre_diff_d = float(np.abs(reps["mistral_rep"]["dolly_pri"]["last_tok"][:18] - reps["mistral_unt"]["dolly_pri"]["last_tok"][:18]).max())
    assert m_pre_diff_s == 0.0 and m_pre_diff_d == 0.0, (m_pre_diff_s, m_pre_diff_d)

    del m_model, m_lm, m_layers, orig_q_m, dq_m7
    gc.collect()
    torch.cuda.empty_cache()

    # ---- MODEL 3: Qwen3-8B-Base (UNTOUCHED, 36L, D=4096, no BOS) ----
    print("[Herbst-JPL] 3/3 Loading Qwen/Qwen3-8B-Base (bf16, sdpa)...", flush=True)
    qtok = AutoTokenizer.from_pretrained(str(qwen3_snapshot_dir()), local_files_only=True)
    q_pad = int(qtok.pad_token_id if qtok.pad_token_id is not None else qtok.eos_token_id)
    q_struct_raw_ids = [[int(x) for x in qtok.encode(p, add_special_tokens=False)] for p in struct_raw]
    q_dolly_raw_ids = [[int(x) for x in qtok.encode(p, add_special_tokens=False)] for p in dolly_raw]

    q_model = AutoModelForCausalLM.from_pretrained(
        str(qwen3_snapshot_dir()), dtype=torch.bfloat16, local_files_only=True, attn_implementation="sdpa"
    ).to(dev)
    for p in q_model.parameters():
        p.requires_grad_(False)
    del p
    q_model.eval()
    q_lm = q_model.model
    q_layers = q_lm.layers
    assert len(q_layers) == 36, len(q_layers)

    reps["qwen3_base"] = {
        "struct_raw": extract_all_layer_reps(q_lm, q_layers, q_struct_raw_ids, q_pad, dev, has_leading_bos=False, want_mean_pools=True),
        "dolly_raw": extract_all_layer_reps(q_lm, q_layers, q_dolly_raw_ids, q_pad, dev, has_leading_bos=False, want_mean_pools=True),
    }

    del q_model, q_lm, q_layers
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.synchronize()
    post_vram_mb = round(float(torch.cuda.memory_allocated(dev) / (1024.0 * 1024.0)), 2)
    assert post_vram_mb < 128.0

    # ---- TEST 1 & TEST 2: 3-Family Depth Law + PCA-k Localization Law (CPU fp64) ----
    print("[Herbst-JPL] Computing 3-family calibrated layer x PCA-k mutual k-NN matrices...", flush=True)
    raw_pairs = (
        ("gemma_unt__x__mistral_unt", "gemma_unt", "mistral_unt"),
        ("gemma_unt__x__qwen3_base", "gemma_unt", "qwen3_base"),
        ("mistral_unt__x__qwen3_base", "mistral_unt", "qwen3_base"),
    )
    test1_depth_and_test2_pca: dict[str, Any] = {}
    for dset_name in ("dolly_raw", "struct_raw"):
        test1_depth_and_test2_pca[dset_name] = {}
        for pool_name in ("last_tok", "mean_pool", "mean_pool_nobos"):
            test1_depth_and_test2_pca[dset_name][pool_name] = {}
            for pname, ma, mb in raw_pairs:
                Ra = reps[ma][dset_name][pool_name]
                Rb = reps[mb][dset_name][pool_name]
                lm_res = layer_matrix_mknn(Ra, Rb, k=KNN_K, pca_dim=None)
                lm_res.pop("_mat")
                pca_res = pca_sweep_at_pair(Ra[lm_res["peak_layer_a"]], Rb[lm_res["peak_layer_b"]], k=KNN_K)
                test1_depth_and_test2_pca[dset_name][pool_name][pname] = {
                    "depth_law": lm_res,
                    "pca_sweep_at_peak": pca_res,
                }
                print(
                    f"  [{dset_name:10s} {pool_name:15s} {pname:26s}] "
                    f"peak=L{lm_res['peak_layer_a']}/L{lm_res['peak_layer_b']} ({lm_res['peak_mknn']:.4f}) "
                    f"final={lm_res['final_mknn']:.4f} drop={lm_res['peak_minus_final_mknn']:+.4f} | "
                    f"best_pca={pca_res['best_pca_key']} ({pca_res['best_pca_mknn']:.4f}, d={pca_res['best_minus_full_mknn']:+.4f})",
                    flush=True,
                )

    # ---- TEST 3: Before vs After Independent Q-Row Repair (Gemma Y2-G x Mistral M7_WOV7) ----
    print("[Herbst-JPL] Test 3: Before vs After independent Q-row repair (struct_pri & dolly_pri)...", flush=True)
    test3_repair_convergence: dict[str, Any] = {}
    for dset_name in ("struct_pri", "dolly_pri"):
        Ra_u = reps["gemma_unt"][dset_name]["last_tok"]
        Rb_u = reps["mistral_unt"][dset_name]["last_tok"]
        Ra_r = reps["gemma_rep"][dset_name]["last_tok"]
        Rb_r = reps["mistral_rep"][dset_name]["last_tok"]
        res_u = layer_matrix_mknn(Ra_u, Rb_u, k=KNN_K, pca_dim=None)
        res_r = layer_matrix_mknn(Ra_r, Rb_r, k=KNN_K, pca_dim=None)
        mat_u = res_u.pop("_mat")
        mat_r = res_r.pop("_mat")
        pre_max_diff = float(np.abs(mat_r[:18, :18] - mat_u[:18, :18]).max())
        assert pre_max_diff <= 1e-12, pre_max_diff
        late_diff = mat_r[18:, 18:] - mat_u[18:, 18:]
        final_delta = float(mat_r[-1, -1] - mat_u[-1, -1])
        l29_l30_u = float(mat_u[29, 30])
        l29_l30_r = float(mat_r[29, 30])
        test3_repair_convergence[dset_name] = {
            "untouched_depth_law": res_u,
            "repaired_depth_law": res_r,
            "pre_choose_L0_17_max_abs_diff": pre_max_diff,
            "late_band_L18_end_mean_delta_mknn": round(float(late_diff.mean()), 5),
            "late_band_L18_end_max_delta_mknn": round(float(late_diff.max()), 5),
            "post_choose_G_L29_x_M_L30_untouched": round(l29_l30_u, 5),
            "post_choose_G_L29_x_M_L30_repaired": round(l29_l30_r, 5),
            "post_choose_G_L29_x_M_L30_delta": round(l29_l30_r - l29_l30_u, 5),
            "final_layer_delta_mknn": round(final_delta, 5),
            "pca_sweep_G_L29_x_M_L30_untouched": pca_sweep_at_pair(Ra_u[29], Rb_u[30], k=KNN_K),
            "pca_sweep_G_L29_x_M_L30_repaired": pca_sweep_at_pair(Ra_r[29], Rb_r[30], k=KNN_K),
        }
        print(
            f"  [Test3 {dset_name:10s}] pre_L0..17_diff={pre_max_diff:.1e} | "
            f"G29xM30: {l29_l30_u:.4f} -> {l29_l30_r:.4f} ({l29_l30_r - l29_l30_u:+.4f}) | "
            f"final: {res_u['final_mknn']:.4f} -> {res_r['final_mknn']:.4f} ({final_delta:+.4f}) | "
            f"late_mean_d={late_diff.mean():+.4f}",
            flush=True,
        )

    # ---- TEST 4: Within-Cell Pure Instance Alignment (N=160/cell, 0 format clustering, incl V:T1 + highpass bands!) ----
    print("[Herbst-JPL] Test 4: Within-cell pure instance alignment (N=160 x 4 cells incl V:T1, UNTOUCHED vs REPAIRED)...", flush=True)
    test4_within_cell: dict[str, Any] = {}
    for c_idx, cname in enumerate(STRUCT_CELLS_4):
        sl = slice(c_idx * 160, (c_idx + 1) * 160)
        g_labs = gold_digits[sl]
        Ga_u = reps["gemma_unt"]["struct_pri"]["last_tok"][:, sl, :]
        Ma_u = reps["mistral_unt"]["struct_pri"]["last_tok"][:, sl, :]
        Ga_r = reps["gemma_rep"]["struct_pri"]["last_tok"][:, sl, :]
        Ma_r = reps["mistral_rep"]["struct_pri"]["last_tok"][:, sl, :]

        lm_u = layer_matrix_mknn(Ga_u, Ma_u, k=KNN_K, pca_dim=None)
        lm_r = layer_matrix_mknn(Ga_r, Ma_r, k=KNN_K, pca_dim=None)
        mu = lm_u.pop("_mat")
        mr = lm_r.pop("_mat")

        # Also run 3-family raw highpass PCA band sweep on V:T1 (answering Mouse 22:30 PT question directly!)
        raw_3fam_hp: dict[str, Any] = {}
        if cname == "V:T1_table_near":
            for pname, ma, mb in raw_pairs:
                Ra_c = reps[ma]["struct_raw"]["last_tok"][:, sl, :]
                Rb_c = reps[mb]["struct_raw"]["last_tok"][:, sl, :]
                lm_c = layer_matrix_mknn(Ra_c, Rb_c, k=KNN_K, pca_dim=None)
                lm_c.pop("_mat")
                raw_3fam_hp[pname] = {
                    "depth_law": lm_c,
                    "pca_and_highpass_at_peak": pca_sweep_at_pair(Ra_c[lm_c["peak_layer_a"]], Rb_c[lm_c["peak_layer_b"]], k=KNN_K),
                }

        def _gold_pur(R_layer: np.ndarray) -> float:
            ix = knn_indices_from_centered(center_and_pca_project(R_layer, None)[0], KNN_K)
            return round(label_knn_purity(ix, g_labs), 5)

        test4_within_cell[cname] = {
            "untouched_depth_law": lm_u,
            "repaired_depth_law": lm_r,
            "G_L29_x_M_L30_untouched": round(float(mu[29, 30]), 5),
            "G_L29_x_M_L30_repaired": round(float(mr[29, 30]), 5),
            "G_L29_x_M_L30_delta": round(float(mr[29, 30] - mu[29, 30]), 5),
            "final_layer_delta": round(float(mr[-1, -1] - mu[-1, -1]), 5),
            "late_band_mean_delta": round(float((mr[18:, 18:] - mu[18:, 18:]).mean()), 5),
            "pca_and_highpass_G29_x_M30_unt": pca_sweep_at_pair(Ga_u[29], Ma_u[30], k=KNN_K),
            "pca_and_highpass_G29_x_M30_rep": pca_sweep_at_pair(Ga_r[29], Ma_r[30], k=KNN_K),
            "gold_digit_knn_purity": {
                "gemma_L29_unt": _gold_pur(Ga_u[29]),
                "gemma_L29_rep": _gold_pur(Ga_r[29]),
                "gemma_L34_unt": _gold_pur(Ga_u[34]),
                "gemma_L34_rep": _gold_pur(Ga_r[34]),
                "mistral_L30_unt": _gold_pur(Ma_u[30]),
                "mistral_L30_rep": _gold_pur(Ma_r[30]),
                "mistral_L31_unt": _gold_pur(Ma_u[31]),
                "mistral_L31_rep": _gold_pur(Ma_r[31]),
            },
            **({"raw_3family_vt1_highpass_test": raw_3fam_hp} if raw_3fam_hp else {}),
        }
        gp = test4_within_cell[cname]["gold_digit_knn_purity"]
        print(
            f"  [Test4 {cname:25s}] G29xM30: {mu[29,30]:.4f}->{mr[29,30]:.4f} ({mr[29,30]-mu[29,30]:+.4f}) | "
            f"final_d={mr[-1,-1]-mu[-1,-1]:+.4f} | gold_purity G29 {gp['gemma_L29_unt']:.3f}->{gp['gemma_L29_rep']:.3f}, "
            f"M30 {gp['mistral_L30_unt']:.3f}->{gp['mistral_L30_rep']:.3f}",
            flush=True,
        )

    elapsed = round(time.time() - t0, 2)
    report: dict[str, Any] = {
        "status": "COMPLETE",
        "schema_version": "item_herbst_jpl_3family_alignment_v1",
        "experiment": "herbst_2026_calibrated_3family_layer_pca_mknn_before_after_qrow_repair",
        "reference_paper": "arXiv:2611.12869 (Herbst, Roschmann, Bouniot, Akata, Nov 2026)",
        "hook_point": "post_decoder_layer_pre_final_norm",
        "models": {
            "gemma": {"id": MODEL_ID_GEMMA, "rev": y2g_mod.EXPECTED_REV_E2B_IT, "layers": 35, "y2g_s101_sha256": y2g_sha},
            "mistral": {"id": m7g1.MODEL_ID_MISTRAL, "rev": m7g1.EXPECTED_REV_MISTRAL, "layers": 32, "m7_wov7_s101_sha256": m7_sha},
            "qwen3": {"id": MODEL_ID_QWEN3, "rev": EXPECTED_REV_QWEN3, "layers": 36},
        },
        "datasets": {
            "struct_cells": list(STRUCT_CELLS_4),
            "struct_n": 640,
            "struct_raw_sha256": ds["struct_raw_sha256"],
            "dolly_n": N_DOLLY_PROSE,
            "dolly_256_sha256": ds["dolly_256_sha256"],
            "dolly_w3_prompt_ids_sha256": ds["dolly_w3_prompt_ids_sha256"],
            "k_nn": KNN_K,
            "n_perm_null": N_PERM_NULL,
        },
        "zero_text_stored": True,
        "allow_tf32": False,
        "gpu_power_cap_watts_verified": pwr_cap,
        "pre_choose_L0_17_exact_zero_drift": {
            "gemma_struct_pri": g_pre_diff_s,
            "gemma_dolly_pri": g_pre_diff_d,
            "mistral_struct_pri": m_pre_diff_s,
            "mistral_dolly_pri": m_pre_diff_d,
        },
        "test1_depth_law_and_test2_pca_localization": test1_depth_and_test2_pca,
        "test3_before_vs_after_qrow_repair": test3_repair_convergence,
        "test4_within_cell_pure_instance_alignment": test4_within_cell,
        "post_unload_vram_mb": post_vram_mb,
        "elapsed_sec": elapsed,
        "script_sha256": old_s2.sha256_file(Path(__file__)),
    }

    txt = json.dumps(report, indent=2, sort_keys=False, allow_nan=False)
    kv14_mod._assert_no_privacy_leak(txt, "herbst_jpl_report_json")
    tmp_p = rep_path.with_suffix(rep_path.suffix + ".tmp")
    tmp_p.write_text(txt + "\n", encoding="utf-8")
    os.replace(tmp_p, rep_path)
    rep_sha = old_s2.sha256_file(rep_path)
    print(
        f"[Herbst-JPL DONE in {elapsed:.1f}s] post_vram={post_vram_mb:.2f} MB | "
        f"report={rep_path.name} ({len(txt)} B, sha={rep_sha[:12]})",
        flush=True,
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("self_test", "run"), required=True)
    args = ap.parse_args()
    if args.mode == "self_test":
        run_self_test()
    else:
        run_all()


if __name__ == "__main__":
    main()
