#!/usr/bin/env python3
"""
Pre-Committed Exploratory — Author's Reply (2026-12-04 ~19:25 PT real time), Point 3:
  `T2` Qwen3 Size-Ladder "Sharpening" Follow-Up (dreamer RTX 4090, $0.00, bf16, TF32 OFF)

Question:
  In T2 (`516922b` / `f1ac5f34`), translating the `14B` `chain_allpos` `+1` edit into
  `Qwen3-0.6B-Base L23 (d85%)` gave `+1 = 0.145 [0.100, 0.195]` at `alpha* = 8.0` vs `0.6B`'s
  native `+1 = 0.095 [0.055, 0.135]` ("worth chasing, not shown"). Does the `+1` direction
  sharpen monotonically across ladder source sizes `{0.6B native, 1.7B, 4B, 8B, 14B}`?

Protocol (STRICTLY PRE-COMMITTED BEFORE RUN; ZERO `paper/` EDITS; NO BAR):
  - Reuses all 5 cached `/tmp/qwen3_ladder_states/qwen3_*_base_states.npz` states from T2
    (`4bae4f6a`), asserting exact manifest/chain/tokenizer SHA parity across all 5 files.
  - Translates each source size `m in {1.7B, 4B, 8B, 14B}` at its `d85%` layer
    (`L23 / L30 / L30 / L33`) into `Qwen3-0.6B-Base L23 (d85%)` using the exact same
    5-fold chain-grouped CV Ridge (`chain_allpos`, `16,889` aligned target-chain tokens).
  - Split-half stability (`N_SPLITS = 200` random balanced `100/100` splits of the `N_fit = 200`
    training chains, shared split indices across all 5 sizes for paired comparisons):
      (a) Native `d85%` split-half cosine for each of `{0.6B, 1.7B, 4B, 8B, 14B}` + Spearman-Brown.
      (b) Translated-in-`0.6B-L23` split-half cosine (fixed `W_{m->0.6}`) AND strict disjoint
          end-to-end 10-split stability (refitting BOTH `mu` and `W` on disjoint chain halves).
      (c) Native & translated `diff_snr`, 5-fold CV running-value `R^2`, `asked_vs_distractor_cos`,
          and full 5x5 cosine matrix among all 5 unit directions inside `0.6B L23`.
  - Causal edit sweep in `Qwen3-0.6B-Base L23 (d85%)` (`bf16`, TF32 OFF, exact same alpha grid
    `0.25..8.0 * r_nat`, `N_val = 100` -> `N_test = 200`, `K=20` isotropic random, `K=20`
    covariance-matched random, source-specific translated distractor control, `-alpha*` sign flip,
    `KL <= 0.05` neutral-text dose on `N = 64` held-out passages, `move_plus1_rate`,
    `other_move_rate`, 10k paired bootstrap 95% CIs vs controls & vs `native_0p6b`).
  - Asserts exact parity with committed `T2` (`f1ac5f34`) on `native_0p6b` and `from_14b_d85`.

Privacy Firewall: ZERO passage/chain text or absolute paths stored in output JSON.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import run_exploratory_qwen3_size_ladder_cuda as SL

D_TARGET_PCT = 85
D_TARGET_IDX = SL.DEPTH_PCTS.index(D_TARGET_PCT)  # 4
N_SPLIT_HALVES = 200
N_STRICT_E2E_SPLITS = 10
SEED_SPLIT_HALVES = 202612049
SEED_BOOT_SHARP = 202612055
SOURCES_ORDER = (
    "qwen3_0p6b_base",
    "qwen3_1p7b_base",
    "qwen3_4b_base",
    "qwen3_8b_base",
    "qwen3_14b_base",
)
PARAM_BILLIONS = {
    "qwen3_0p6b_base": 0.6,
    "qwen3_1p7b_base": 1.7,
    "qwen3_4b_base": 4.0,
    "qwen3_8b_base": 8.0,
    "qwen3_14b_base": 14.0,
}
METHOD_KEY_FOR_SRC = {
    "qwen3_0p6b_base": "native_0p6b",
    "qwen3_1p7b_base": "from_1p7b_d85",
    "qwen3_4b_base": "from_4b_d85",
    "qwen3_8b_base": "from_8b_d85",
    "qwen3_14b_base": "from_14b_d85",
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def unit(v: np.ndarray) -> np.ndarray:
    v = np.asarray(v, dtype=np.float64)
    return v / max(1e-12, float(np.linalg.norm(v)))


def cos_vec(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.dot(a, b) / max(1e-12, float(np.linalg.norm(a) * np.linalg.norm(b))))


def _rank_avg_ties(x: np.ndarray) -> np.ndarray:
    order = np.argsort(x, kind="mergesort")
    ranks = np.empty_like(order, dtype=np.float64)
    sx = x[order]
    n = len(sx)
    i = 0
    while i < n:
        j = i + 1
        while j < n and sx[j] == sx[i]:
            j += 1
        avg_rank = 0.5 * (i + j - 1) + 1.0
        ranks[order[i:j]] = avg_rank
        i = j
    return ranks


def spearman_rho(x: list[float], y: list[float]) -> float:
    xa = _rank_avg_ties(np.asarray(x, dtype=np.float64))
    ya = _rank_avg_ties(np.asarray(y, dtype=np.float64))
    xa = xa - xa.mean()
    ya = ya - ya.mean()
    denom = float(np.linalg.norm(xa) * np.linalg.norm(ya))
    return 0.0 if denom <= 1e-12 else float(np.dot(xa, ya) / denom)


def generate_balanced_split_halves(n_items: int, n_splits: int, seed: int) -> list[tuple[np.ndarray, np.ndarray]]:
    assert n_items % 2 == 0
    half = n_items // 2
    rng = np.random.default_rng(seed)
    splits: list[tuple[np.ndarray, np.ndarray]] = []
    for _ in range(n_splits):
        perm = rng.permutation(n_items)
        splits.append((perm[:half], perm[half:]))
    return splits


def summarize_split_half_cosines(
    diffs: np.ndarray, splits: list[tuple[np.ndarray, np.ndarray]], W: np.ndarray | None = None
) -> dict[str, Any]:
    """Compute split-half cosine across `splits` for row-differences `diffs [N, d]` (or `diffs @ W`)."""
    D = diffs.astype(np.float64) if W is None else (diffs.astype(np.float64) @ W.astype(np.float64))
    coses = np.empty(len(splits), dtype=np.float64)
    for si, (ia, ib) in enumerate(splits):
        ma = D[ia].mean(axis=0)
        mb = D[ib].mean(axis=0)
        coses[si] = cos_vec(ma, mb)
    mean_c = float(np.mean(coses))
    med_c = float(np.median(coses))
    sb = float((2.0 * mean_c) / max(1e-12, 1.0 + mean_c)) if mean_c > -0.99 else float("nan")
    return {
        "n_splits": int(len(splits)),
        "mean_cos": round(mean_c, 6),
        "median_cos": round(med_c, 6),
        "sd_cos": round(float(np.std(coses, ddof=1)), 6),
        "p025_cos": round(float(np.quantile(coses, 0.025)), 6),
        "p975_cos": round(float(np.quantile(coses, 0.975)), 6),
        "spearman_brown_reliability": round(sb, 6),
        "_raw_coses": coses,
    }


def _fit_ridge_fixed_alpha(X: np.ndarray, Y: np.ndarray, alpha_mult: float) -> np.ndarray:
    """Fast exact Ridge solve matching `SL.fit_ridge_cv`'s trace-scaled regularization."""
    Xc = X - X.mean(axis=0, keepdims=True)
    Yc = Y - Y.mean(axis=0, keepdims=True)
    d_in = Xc.shape[1]
    XtX = Xc.T @ Xc
    XtY = Xc.T @ Yc
    lam = float(alpha_mult) * (float(np.trace(XtX)) / max(1, d_in))
    A = XtX + lam * np.eye(d_in, dtype=np.float64)
    return np.linalg.solve(A, XtY)


def summarize_strict_e2e_split_half(
    diffs_src: np.ndarray,
    allpos_src: np.ndarray,
    allpos_tgt: np.ndarray,
    allpos_groups: np.ndarray,
    best_alpha_mult: float,
    splits: list[tuple[np.ndarray, np.ndarray]],
) -> dict[str, Any]:
    """Strict disjoint end-to-end split-half: for each split (A, B) of the 200 chains, fit BOTH
    `mu_A` and `W_A` strictly on chains in A, and `mu_B` and `W_B` strictly on chains in B."""
    coses = np.empty(len(splits), dtype=np.float64)
    for si, (ia, ib) in enumerate(splits):
        mask_a = np.isin(allpos_groups, ia)
        mask_b = np.isin(allpos_groups, ib)
        W_a = _fit_ridge_fixed_alpha(allpos_src[mask_a], allpos_tgt[mask_a], best_alpha_mult)
        W_b = _fit_ridge_fixed_alpha(allpos_src[mask_b], allpos_tgt[mask_b], best_alpha_mult)
        va = diffs_src[ia].mean(axis=0) @ W_a
        vb = diffs_src[ib].mean(axis=0) @ W_b
        coses[si] = cos_vec(va, vb)
    mean_c = float(np.mean(coses))
    sb = float((2.0 * mean_c) / max(1e-12, 1.0 + mean_c)) if mean_c > -0.99 else float("nan")
    return {
        "n_splits": int(len(splits)),
        "mean_cos": round(mean_c, 6),
        "median_cos": round(float(np.median(coses)), 6),
        "sd_cos": round(float(np.std(coses, ddof=1)), 6),
        "min_cos": round(float(np.min(coses)), 6),
        "max_cos": round(float(np.max(coses)), 6),
        "spearman_brown_reliability": round(sb, 6),
    }


def _get_d85_fit_arrays(st: dict[str, np.ndarray], mk: str) -> tuple[int, np.ndarray, np.ndarray, np.ndarray]:
    li_85 = int(SL.MODEL_SPECS[mk]["depth_layers"][D_TARGET_PCT])
    fit_layers = st["fit_layers"].tolist()
    assert li_85 in fit_layers, f"Layer {li_85} missing from {mk} fit_layers={fit_layers}"
    lpos = fit_layers.index(li_85)
    x0 = st["fit_x0"][:, lpos, :].astype(np.float64)
    x1 = st["fit_x1"][:, lpos, :].astype(np.float64)
    y0 = st["fit_y0"].astype(np.float64)
    assert np.isfinite(x0).all() and np.isfinite(x1).all(), f"Non-finite fit states in {mk}"
    return li_85, x0, x1, y0


def run_self_test() -> None:
    print("=== Running T2 Qwen3 Size-Ladder Sharpening --mode self_test (CPU only) ===", flush=True)
    rng = np.random.default_rng(777)
    n_chains, d_tgt, d_src = 200, 32, 64
    true_u = unit(rng.standard_normal(d_tgt))
    # True target chain states + noisy small-model delta vs sharp large-model delta
    Q_emb, _ = np.linalg.qr(rng.standard_normal((d_src, d_tgt)))
    allpos_tgt = rng.standard_normal((1000, d_tgt))
    allpos_src = allpos_tgt @ Q_emb.T + 0.05 * rng.standard_normal((1000, d_src))
    groups = np.repeat(np.arange(n_chains, dtype=np.int64), 5)

    # Small model has higher per-chain noise (sigma=3.5) than large model (sigma=0.6)
    diffs_small = true_u[None, :] + 3.5 * rng.standard_normal((n_chains, d_tgt))
    diffs_large = (true_u @ Q_emb.T)[None, :] + 0.6 * rng.standard_normal((n_chains, d_src))

    splits = generate_balanced_split_halves(n_chains, 50, SEED_SPLIT_HALVES)
    st_small = summarize_split_half_cosines(diffs_small, splits)
    st_large = summarize_split_half_cosines(diffs_large, splits)
    fit_w = SL.fit_ridge_cv(allpos_src, allpos_tgt, groups=groups)
    st_trans = summarize_split_half_cosines(diffs_large, splits, W=fit_w["W"])
    st_e2e = summarize_strict_e2e_split_half(
        diffs_large, allpos_src, allpos_tgt, groups, float(fit_w["best_alpha_mult"]), splits[:5]
    )
    assert st_large["mean_cos"] > st_small["mean_cos"] + 0.30, (st_small, st_large)
    assert st_trans["mean_cos"] > st_small["mean_cos"] + 0.30, (st_small, st_trans)
    assert st_e2e["mean_cos"] > 0.85, st_e2e
    v_trans = unit(diffs_large.mean(axis=0) @ fit_w["W"])
    v_small = unit(diffs_small.mean(axis=0))
    assert cos_vec(v_trans, true_u) > cos_vec(v_small, true_u) + 0.05
    assert abs(spearman_rho([0.6, 1.7, 4.0, 8.0, 14.0], [0.1, 0.2, 0.3, 0.4, 0.5]) - 1.0) < 1e-12
    print(
        f"  [PASS] Synthetic sharpening test: small_sh={st_small['mean_cos']:.3f} < "
        f"large_sh={st_large['mean_cos']:.3f}, trans_sh={st_trans['mean_cos']:.3f}, "
        f"e2e_sh={st_e2e['mean_cos']:.3f}, cos(trans,true)={cos_vec(v_trans, true_u):.3f} > "
        f"cos(small,true)={cos_vec(v_small, true_u):.3f}",
        flush=True,
    )
    print("SELF_TEST_ALL_PASSED_OK", flush=True)


def run_sharpening(
    states_dir: Path,
    passages_path: Path,
    out_json: Path,
    local_only: bool = True,
) -> None:
    t0 = time.time()
    import torch
    import torch.nn.functional as F

    script_sha = sha256_file(Path(__file__).resolve())
    passages_bundle = SL.load_locked_passages(passages_path)
    chain_suite = SL.build_locked_chain_suite()
    te_idx = passages_bundle["test_idx"]

    print(f"=== Loading all 5 cached Qwen3 ladder states from {states_dir} ===", flush=True)
    states: dict[str, dict[str, np.ndarray]] = {}
    provs: dict[str, dict[str, Any]] = {}
    for mk in SOURCES_ORDER:
        npz_path = states_dir / f"{mk}_states.npz"
        prov_path = states_dir / f"{mk}_provenance.json"
        assert npz_path.exists() and prov_path.exists(), f"Missing {npz_path} or {prov_path}"
        provs[mk] = json.loads(prov_path.read_text(encoding="utf-8"))
        with np.load(npz_path) as z:
            states[mk] = {k: z[k] for k in z.files}
        assert provs[mk]["passage_manifest_sha256"] == passages_bundle["manifest_sha256"], f"Manifest mismatch on {mk}"
        assert provs[mk]["chain_suite_sha256"] == chain_suite["suite_sha256"], f"Chain suite mismatch on {mk}"

    ref_tok_sha = provs["qwen3_14b_base"]["fit_chain_allpos_tok_sha256"]
    for mk in SOURCES_ORDER:
        assert provs[mk]["fit_chain_allpos_tok_sha256"] == ref_tok_sha, f"chain_allpos tok mismatch on {mk}"

    # -----------------------------------------------------------------------
    # PART 1: Geometry, Ridge Translation (`chain_allpos`), & 200-Split Stability
    # -----------------------------------------------------------------------
    print(f"\n=== Part 1: d85% Translators & {N_SPLIT_HALVES}-Split Stability Across All 5 Sizes ===", flush=True)
    splits_200 = generate_balanced_split_halves(SL.N_FIT_PAIRS, N_SPLIT_HALVES, SEED_SPLIT_HALVES)
    splits_e2e = splits_200[:N_STRICT_E2E_SPLITS]

    s06 = states["qwen3_0p6b_base"]
    layer_06_85, fit_x0_06, fit_x1_06, y0_fit = _get_d85_fit_arrays(s06, "qwen3_0p6b_base")
    assert layer_06_85 == 23, f"Expected 0.6B d85=L23, got L{layer_06_85}"
    diffs_06 = fit_x1_06 - fit_x0_06
    delta_06_native = diffs_06.mean(axis=0)
    r_nat = float(np.linalg.norm(delta_06_native))
    delta_06_dist = (
        s06["ctrl_xd1"][:, D_TARGET_IDX, :].astype(np.float64)
        - s06["ctrl_x0"][:, D_TARGET_IDX, :].astype(np.float64)
    ).mean(axis=0)

    X06_allpos = s06["fit_chain_allpos"][:, D_TARGET_IDX, :].astype(np.float64)
    grps_allpos = s06["fit_chain_allpos_groups"].astype(np.int64)
    X06_te_t4 = s06["passage_tok4"].astype(np.float64)[te_idx, :, D_TARGET_IDX, :].reshape(-1, 1024)

    source_geometry: dict[str, Any] = {}
    raw_sh_native: dict[str, np.ndarray] = {}
    raw_sh_trans: dict[str, np.ndarray] = {}
    method_units: dict[str, np.ndarray] = {}
    distractor_units: dict[str, np.ndarray] = {}

    for mk in SOURCES_ORDER:
        mkey = METHOD_KEY_FOR_SRC[mk]
        st = states[mk]
        li_m, x0_m, x1_m, y0_m = _get_d85_fit_arrays(st, mk)
        assert np.array_equal(y0_m, y0_fit)
        diffs_m = x1_m - x0_m
        mu_m = diffs_m.mean(axis=0)
        u_m = unit(mu_m)
        proj_m = diffs_m @ u_m
        snr_m = float(proj_m.mean() / max(1e-12, float(proj_m.std(ddof=1) / math.sqrt(len(proj_m)))))

        # Native 5-fold CV running-value R^2
        rf_val = SL.fit_ridge_cv(x0_m, y0_m)
        cv_r2_val = float(SL.r2_frob(y0_m[:, None], rf_val["oof_pred"]))

        # Native distractor control vector at d85%
        dist_m = (
            st["ctrl_xd1"][:, D_TARGET_IDX, :].astype(np.float64)
            - st["ctrl_x0"][:, D_TARGET_IDX, :].astype(np.float64)
        ).mean(axis=0)
        native_asked_dist_cos = cos_vec(mu_m, dist_m)

        # Native 200-split stability
        sh_nat = summarize_split_half_cosines(diffs_m, splits_200, W=None)
        raw_sh_native[mkey] = sh_nat.pop("_raw_coses")

        if mk == "qwen3_0p6b_base":
            v_in_06 = delta_06_native
            v_dist_in_06 = delta_06_dist
            sh_tr_info = dict(sh_nat)
            raw_sh_trans[mkey] = raw_sh_native[mkey].copy()
            e2e_info = None
            trans_diag = {
                "translator": "identity_native_0p6b",
                "n_train_tokens": int(X06_allpos.shape[0]),
                "best_alpha_mult": None,
                "cv_oof_r2_frob": 1.0,
                "step1_test_tok4_r2_frob": 1.0,
                "raw_l2_in_0p6b": round(float(np.linalg.norm(v_in_06)), 6),
                "cos_to_0p6b_native": 1.0,
                "translated_asked_vs_distractor_cos": round(native_asked_dist_cos, 6),
                "translated_diff_snr": round(snr_m, 4),
            }
        else:
            Xm_allpos = st["fit_chain_allpos"][:, D_TARGET_IDX, :].astype(np.float64)
            grps_m = st["fit_chain_allpos_groups"].astype(np.int64)
            assert np.array_equal(grps_m, grps_allpos), f"Group alignment mismatch on {mk}"
            Xm_te_t4 = st["passage_tok4"].astype(np.float64)[te_idx, :, D_TARGET_IDX, :].reshape(-1, Xm_allpos.shape[1])

            fit_w = SL.fit_ridge_cv(Xm_allpos, X06_allpos, groups=grps_allpos)
            W_m = fit_w["W"]
            v_in_06 = mu_m @ W_m
            v_dist_in_06 = dist_m @ W_m
            r2_oof = float(SL.r2_frob(X06_allpos, fit_w["oof_pred"]))
            r2_te = float(SL.r2_frob(X06_te_t4, SL.predict_ridge(Xm_te_t4, fit_w)))

            diffs_tr = diffs_m @ W_m
            u_tr = unit(v_in_06)
            proj_tr = diffs_tr @ u_tr
            snr_tr = float(proj_tr.mean() / max(1e-12, float(proj_tr.std(ddof=1) / math.sqrt(len(proj_tr)))))

            sh_tr_info = summarize_split_half_cosines(diffs_m, splits_200, W=W_m)
            raw_sh_trans[mkey] = sh_tr_info.pop("_raw_coses")
            e2e_info = summarize_strict_e2e_split_half(
                diffs_m, Xm_allpos, X06_allpos, grps_allpos, float(fit_w["best_alpha_mult"]), splits_e2e
            )
            trans_diag = {
                "translator": "direct_chain_allpos_5fold_cv_ridge",
                "n_train_tokens": int(Xm_allpos.shape[0]),
                "best_alpha_mult": float(fit_w["best_alpha_mult"]),
                "cv_oof_r2_frob": round(r2_oof, 6),
                "step1_test_tok4_r2_frob": round(r2_te, 6),
                "raw_l2_in_0p6b": round(float(np.linalg.norm(v_in_06)), 6),
                "cos_to_0p6b_native": round(cos_vec(v_in_06, delta_06_native), 6),
                "translated_asked_vs_distractor_cos": round(cos_vec(v_in_06, v_dist_in_06), 6),
                "translated_diff_snr": round(snr_tr, 4),
            }

        method_units[mkey] = unit(v_in_06)
        distractor_units[mkey] = unit(v_dist_in_06)

        source_geometry[mkey] = {
            "source_model": mk,
            "params_B": PARAM_BILLIONS[mk],
            "source_layer_d85": int(li_m),
            "source_hidden_size": int(x0_m.shape[1]),
            "native_cv_r2_running_val": round(cv_r2_val, 6),
            "native_diff_l2_norm": round(float(np.linalg.norm(mu_m)), 6),
            "native_diff_snr": round(snr_m, 4),
            "native_asked_vs_distractor_cos": round(native_asked_dist_cos, 6),
            "split_half_200_native_space": sh_nat,
            "split_half_200_translated_0p6b_space": sh_tr_info,
            "split_half_10_strict_disjoint_e2e": e2e_info,
            "translation_into_0p6b_L23": trans_diag,
        }
        print(
            f"  [Geom {mkey:14s}] L{li_m:2d} valR2={cv_r2_val:.4f} SNR={snr_m:5.2f} "
            f"sh200_nat={sh_nat['mean_cos']:.4f} sh200_tr={sh_tr_info['mean_cos']:.4f} "
            f"e2e={e2e_info['mean_cos'] if e2e_info else sh_nat['mean_cos']:.4f} "
            f"cos_to_06={trans_diag['cos_to_0p6b_native']:.4f} "
            f"cos_dist_tr={trans_diag['translated_asked_vs_distractor_cos']:.4f}",
            flush=True,
        )

    # Paired split-half differences vs native 0.6B (exact same 200 splits!)
    split_half_paired_vs_0p6b: dict[str, Any] = {}
    base_sh = raw_sh_native["native_0p6b"]
    for mk in SOURCES_ORDER[1:]:
        mkey = METHOD_KEY_FOR_SRC[mk]
        d_nat = raw_sh_native[mkey] - base_sh
        d_tr = raw_sh_trans[mkey] - base_sh
        split_half_paired_vs_0p6b[mkey] = {
            "native_space_minus_0p6b_mean": round(float(d_nat.mean()), 6),
            "native_space_minus_0p6b_emp95": [round(float(np.quantile(d_nat, 0.025)), 6), round(float(np.quantile(d_nat, 0.975)), 6)],
            "native_space_frac_splits_gt_0p6b": round(float((d_nat > 0).mean()), 4),
            "translated_space_minus_0p6b_mean": round(float(d_tr.mean()), 6),
            "translated_space_minus_0p6b_emp95": [round(float(np.quantile(d_tr, 0.025)), 6), round(float(np.quantile(d_tr, 0.975)), 6)],
            "translated_space_frac_splits_gt_0p6b": round(float((d_tr > 0).mean()), 4),
        }

    # 5x5 cosine matrix of the 5 unit directions inside 0.6B L23
    mkeys = [METHOD_KEY_FOR_SRC[mk] for mk in SOURCES_ORDER]
    cos_matrix_0p6b = {
        a: {b: round(cos_vec(method_units[a], method_units[b]), 6) for b in mkeys}
        for a in mkeys
    }

    # -----------------------------------------------------------------------
    # PART 2: Causal Edit Sweep Inside Qwen3-0.6B-Base L23 (d85%)
    # -----------------------------------------------------------------------
    print(f"\n=== Part 2: Causal Intervention Sweep in Qwen3-0.6B-Base L{layer_06_85} (d85%) ===", flush=True)
    SL._configure_cuda_strict()
    torch.cuda.reset_peak_memory_stats()
    tok, model_06 = SL._load_qwen3_bf16(SL.MODEL_SPECS["qwen3_0p6b_base"]["hf_id"], local_only=local_only)
    wrap = chain_suite["wrap"]
    val_ids = [tok.encode(wrap(r["base"]["body_prefix"]), add_special_tokens=True) for r in chain_suite["val_chains"]]
    val_gold = [int(r["base"]["answer"]) for r in chain_suite["val_chains"]]
    test_ids = [tok.encode(wrap(r["base"]["body_prefix"]), add_special_tokens=True) for r in chain_suite["test_chains"]]
    test_gold = [int(r["base"]["answer"]) for r in chain_suite["test_chains"]]

    base_val = SL._run_0p6b_greedy_batch_edit(model_06, tok, val_ids, layer_06_85, None)
    base_test = SL._run_0p6b_greedy_batch_edit(model_06, tok, test_ids, layer_06_85, None)
    val_acc = float(np.mean([p == g for p, g in zip(base_val["preds"], val_gold)]))
    test_acc = float(np.mean([p == g for p, g in zip(base_test["preds"], test_gold)]))
    print(f"  [0.6B Baseline] val_acc={val_acc:.3f}, test_acc={test_acc:.3f}", flush=True)

    # Exact same K=20 isotropic & K=20 cov-matched unit banks as T2 (`4bae4f6a`)
    rng_rand = np.random.default_rng(SL.SEED_RANDOM_DIRS)
    iso_units = rng_rand.standard_normal((SL.N_RANDOM_DIRS, 1024))
    iso_units = iso_units / np.linalg.norm(iso_units, axis=1, keepdims=True)
    cov_units = SL.sample_cov_matched_units(fit_x0_06, SL.N_RANDOM_DIRS, SL.SEED_COV_RAND_DIRS)

    # Neutral KL baseline logprobs on exact same N=64 held-out Step-1 neutral passages
    neut_pass_ids = [
        tok.encode(passages_bundle["passages"][int(idx)]["text"], add_special_tokens=True)[:SL.MAX_PASSAGE_TOKENS]
        for idx in te_idx[:SL.NEUTRAL_KL_N_PASSAGES]
    ]
    neut_base_logprobs = []
    with torch.inference_mode():
        for ids in neut_pass_ids:
            inp = torch.tensor([ids], dtype=torch.long, device="cuda:0")
            out_n = model_06(input_ids=inp, use_cache=False)
            neut_base_logprobs.append(F.log_softmax(out_n.logits[0, -1].float(), dim=-1))

    def _run_sweep(u_vec: np.ndarray, prompt_ids, base_preds, gold_vals, target_delta: int = 1):
        sw = {}
        for alpha in SL.STRENGTH_SWEEP_ALPHAS:
            vec = torch.tensor(u_vec * (float(alpha) * r_nat), dtype=torch.bfloat16, device="cuda:0")
            res = SL._run_0p6b_greedy_batch_edit(model_06, tok, prompt_ids, layer_06_85, vec)
            sw[str(alpha)] = SL._score_edit_outcomes(base_preds, res["preds"], gold_vals, target_delta=target_delta)
        return sw

    def _eval_k20(unit_bank: np.ndarray, alpha: float, seed_off: int) -> dict[str, Any]:
        p1_list, om_list, rates, opp_l, unch_l, inv_l = [], [], [], [], [], []
        for k_idx in range(unit_bank.shape[0]):
            vec = torch.tensor(unit_bank[k_idx] * (float(alpha) * r_nat), dtype=torch.bfloat16, device="cuda:0")
            res = SL._run_0p6b_greedy_batch_edit(model_06, tok, test_ids, layer_06_85, vec)
            sc = SL._score_edit_outcomes(base_test["preds"], res["preds"], test_gold, target_delta=1)
            p1_list.append(sc["move_target_arr"])
            om_list.append(sc["other_move_arr"])
            rates.append(sc["move_target_rate"])
            opp_l.append(sc["move_opp_rate"])
            unch_l.append(sc["unchanged_rate"])
            inv_l.append(sc["invalid_rate"])
        mean_p1 = np.mean(np.stack(p1_list, axis=0), axis=0)
        mean_om = np.mean(np.stack(om_list, axis=0), axis=0)
        return {
            "per_item_plus1": mean_p1,
            "per_item_other": mean_om,
            "summary": {
                "move_plus1_rate_mean": float(mean_p1.mean()),
                "move_plus1_rate_ci95_items": SL.bootstrap_ci_1d(mean_p1, SL.N_BOOT_STEP2, SL.SEED_BOOT_STEP2 + seed_off),
                "move_plus1_rate_sd_across_20dirs": float(np.std(rates, ddof=1)),
                "other_move_rate_mean": float(mean_om.mean()),
                "move_minus1_rate_mean": float(np.mean(opp_l)),
                "unchanged_rate_mean": float(np.mean(unch_l)),
                "invalid_rate_mean": float(np.mean(inv_l)),
            },
        }

    # Evaluate K=20 isotropic across all 9 alphas; cache K=20 cov-matched per used alpha
    print("  Evaluating K=20 isotropic random equal-norm directions across alpha grid...", flush=True)
    iso_by_alpha: dict[str, dict[str, Any]] = {}
    for alpha in SL.STRENGTH_SWEEP_ALPHAS:
        iso_by_alpha[str(alpha)] = _eval_k20(iso_units, float(alpha), int(alpha * 100))

    cov_cache: dict[str, dict[str, Any]] = {}
    def _get_cov(alpha: float) -> dict[str, Any]:
        ak = str(alpha)
        if ak not in cov_cache:
            print(f"  Evaluating K=20 cov-matched random directions at alpha={alpha}...", flush=True)
            cov_cache[ak] = _eval_k20(cov_units, float(alpha), 50000 + int(alpha * 100))
        return cov_cache[ak]

    causal_results: dict[str, Any] = {}
    test_sweeps_raw: dict[str, dict[str, dict[str, Any]]] = {}
    test_arr_star: dict[str, np.ndarray] = {}
    other_arr_star: dict[str, np.ndarray] = {}

    for m_idx, mkey in enumerate(mkeys):
        u_vec = method_units[mkey]
        dist_u = distractor_units[mkey]

        val_sw = _run_sweep(u_vec, val_ids, base_val["preds"], val_gold, target_delta=1)
        best_alpha = max(
            SL.STRENGTH_SWEEP_ALPHAS,
            key=lambda a: (round(val_sw[str(a)]["move_target_rate"], 6), -float(a)),
        )
        test_sw = _run_sweep(u_vec, test_ids, base_test["preds"], test_gold, target_delta=1)
        test_sweeps_raw[mkey] = test_sw

        a_key = str(best_alpha)
        arr_star = test_sw[a_key]["move_target_arr"]
        om_star = test_sw[a_key]["other_move_arr"]
        test_arr_star[mkey] = arr_star
        other_arr_star[mkey] = om_star

        # Sign-flip (-alpha*) check
        neg_vec = torch.tensor((-u_vec) * (float(best_alpha) * r_nat), dtype=torch.bfloat16, device="cuda:0")
        neg_res = SL._run_0p6b_greedy_batch_edit(model_06, tok, test_ids, layer_06_85, neg_vec)
        neg_sc = SL._score_edit_outcomes(base_test["preds"], neg_res["preds"], test_gold, target_delta=-1)

        # Controls at best_alpha
        iso_ev = iso_by_alpha[a_key]
        cov_ev = _get_cov(float(best_alpha))
        dist_vec = torch.tensor(dist_u * (float(best_alpha) * r_nat), dtype=torch.bfloat16, device="cuda:0")
        dist_res = SL._run_0p6b_greedy_batch_edit(model_06, tok, test_ids, layer_06_85, dist_vec)
        dist_sc = SL._score_edit_outcomes(base_test["preds"], dist_res["preds"], test_gold, target_delta=1)
        dist_arr = dist_sc["move_target_arr"]

        # Neutral-KL <= 0.05 dose
        nb_info = SL._measure_neutral_kl_budget_dose(
            model_06, neut_pass_ids, neut_base_logprobs, layer_06_85, u_vec, r_nat, SL.STRENGTH_SWEEP_ALPHAS
        )
        nb_ak = str(nb_info["chosen_alpha"])
        nb_arr = test_sw[nb_ak]["move_target_arr"]
        nb_iso = iso_by_alpha[nb_ak]["per_item_plus1"]
        nb_cov = _get_cov(float(nb_info["chosen_alpha"]))
        nb_dist_vec = torch.tensor(dist_u * (float(nb_info["chosen_alpha"]) * r_nat), dtype=torch.bfloat16, device="cuda:0")
        nb_dist_res = SL._run_0p6b_greedy_batch_edit(model_06, tok, test_ids, layer_06_85, nb_dist_vec)
        nb_dist_sc = SL._score_edit_outcomes(base_test["preds"], nb_dist_res["preds"], test_gold, target_delta=1)

        rate_m = float(arr_star.mean())
        rate_iso = float(iso_ev["per_item_plus1"].mean())
        ci_m = SL.bootstrap_ci_1d(arr_star, SL.N_BOOT_STEP2, SEED_BOOT_SHARP + 1000 + m_idx)
        ci_iso = SL.bootstrap_ci_1d(arr_star - iso_ev["per_item_plus1"], SL.N_BOOT_STEP2, SEED_BOOT_SHARP + 2000 + m_idx)
        ci_cov = SL.bootstrap_ci_1d(arr_star - cov_ev["per_item_plus1"], SL.N_BOOT_STEP2, SEED_BOOT_SHARP + 3000 + m_idx)
        ci_dist = SL.bootstrap_ci_1d(arr_star - dist_arr, SL.N_BOOT_STEP2, SEED_BOOT_SHARP + 4000 + m_idx)

        nb_rate = float(nb_arr.mean())
        nb_ci_iso = SL.bootstrap_ci_1d(nb_arr - nb_iso, SL.N_BOOT_STEP2, SEED_BOOT_SHARP + 5000 + m_idx)
        nb_ci_cov = SL.bootstrap_ci_1d(nb_arr - nb_cov["per_item_plus1"], SL.N_BOOT_STEP2, SEED_BOOT_SHARP + 6000 + m_idx)
        nb_ci_dist = SL.bootstrap_ci_1d(nb_arr - nb_dist_sc["move_target_arr"], SL.N_BOOT_STEP2, SEED_BOOT_SHARP + 7000 + m_idx)

        causal_results[mkey] = {
            "val_selected_alpha": float(best_alpha),
            "val_selected_rate": float(val_sw[a_key]["move_target_rate"]),
            "test_at_selected_alpha": {
                "move_plus1_rate": rate_m,
                "move_plus1_ci95": ci_m,
                "other_move_rate": float(test_sw[a_key]["other_move_rate"]),
                "move_minus1_rate": float(test_sw[a_key]["move_opp_rate"]),
                "unchanged_rate": float(test_sw[a_key]["unchanged_rate"]),
                "invalid_rate": float(test_sw[a_key]["invalid_rate"]),
                "move_plus1_rate_on_base_correct": float(test_sw[a_key]["move_target_rate_on_base_correct"]),
                "iso_rand_rate": rate_iso,
                "diff_minus_iso_ci95": ci_iso,
                "cov_rand_rate": float(cov_ev["summary"]["move_plus1_rate_mean"]),
                "diff_minus_cov_ci95": ci_cov,
                "distractor_rate": float(dist_sc["move_target_rate"]),
                "distractor_other_move_rate": float(dist_sc["other_move_rate"]),
                "diff_minus_distractor_ci95": ci_dist,
                "survives_vs_iso": bool((rate_m >= 2.0 * rate_iso) and (ci_iso[0] > 0.0)),
                "specific_vs_cov_and_dist": bool((ci_cov[0] > 0.0) and (ci_dist[0] > 0.0)),
            },
            "neutral_kl_budget_dose": {
                **nb_info,
                "test_move_plus1_rate": nb_rate,
                "test_move_plus1_ci95": SL.bootstrap_ci_1d(nb_arr, SL.N_BOOT_STEP2, SEED_BOOT_SHARP + 8000 + m_idx),
                "test_other_move_rate": float(test_sw[nb_ak]["other_move_rate"]),
                "iso_rand_rate": float(nb_iso.mean()),
                "diff_minus_iso_ci95": nb_ci_iso,
                "cov_rand_rate": float(nb_cov["summary"]["move_plus1_rate_mean"]),
                "diff_minus_cov_ci95": nb_ci_cov,
                "distractor_rate": float(nb_dist_sc["move_target_rate"]),
                "diff_minus_distractor_ci95": nb_ci_dist,
            },
            "sign_flip_neg_alpha_check": {
                "neg_alpha": float(-best_alpha),
                "move_minus1_rate": float(neg_sc["move_target_rate"]),
                "move_plus1_rate": float(neg_sc["move_opp_rate"]),
                "other_move_rate": float(neg_sc["other_move_rate"]),
                "unchanged_rate": float(neg_sc["unchanged_rate"]),
                "invalid_rate": float(neg_sc["invalid_rate"]),
            },
            "val_sweep_rates": {str(a): float(val_sw[str(a)]["move_target_rate"]) for a in SL.STRENGTH_SWEEP_ALPHAS},
            "test_sweep": {
                str(a): {
                    "move_plus1_rate": float(test_sw[str(a)]["move_target_rate"]),
                    "other_move_rate": float(test_sw[str(a)]["other_move_rate"]),
                    "move_minus1_rate": float(test_sw[str(a)]["move_opp_rate"]),
                    "unchanged_rate": float(test_sw[str(a)]["unchanged_rate"]),
                    "invalid_rate": float(test_sw[str(a)]["invalid_rate"]),
                }
                for a in SL.STRENGTH_SWEEP_ALPHAS
            },
        }
        print(
            f"  [Test {mkey:14s}] a*={best_alpha:4.2f} +1={rate_m:.3f} {ci_m} om={test_sw[a_key]['other_move_rate']:.3f} | "
            f"iso={rate_iso:.3f} cov={cov_ev['summary']['move_plus1_rate_mean']:.3f} dist={dist_sc['move_target_rate']:.3f} | "
            f"KL<=0.05 a={nb_info['chosen_alpha']} +1={nb_rate:.3f} (cov={nb_cov['summary']['move_plus1_rate_mean']:.3f})",
            flush=True,
        )

    # Exact parity check vs T2 (`f1ac5f34`): native_0p6b=+1=0.095 at a*=8.0, from_14b_d85=+1=0.145 at a*=8.0
    t2_parity = {
        "native_0p6b_val_alpha": causal_results["native_0p6b"]["val_selected_alpha"],
        "native_0p6b_test_plus1": causal_results["native_0p6b"]["test_at_selected_alpha"]["move_plus1_rate"],
        "from_14b_d85_val_alpha": causal_results["from_14b_d85"]["val_selected_alpha"],
        "from_14b_d85_test_plus1": causal_results["from_14b_d85"]["test_at_selected_alpha"]["move_plus1_rate"],
        "matches_committed_T2_exact": bool(
            abs(causal_results["native_0p6b"]["test_at_selected_alpha"]["move_plus1_rate"] - 0.095) < 1e-6
            and abs(causal_results["from_14b_d85"]["test_at_selected_alpha"]["move_plus1_rate"] - 0.145) < 1e-6
        ),
    }
    print(f"  [T2 Parity Check] {t2_parity}", flush=True)

    # Paired comparisons vs native_0p6b (at each method's val-selected alpha* AND matched at every alpha in sweep)
    nat_star = test_arr_star["native_0p6b"]
    nat_om_star = other_arr_star["native_0p6b"]
    paired_vs_native: dict[str, Any] = {}
    for m_idx, mkey in enumerate(mkeys[1:]):
        diff_p1_star = test_arr_star[mkey] - nat_star
        diff_om_star = other_arr_star[mkey] - nat_om_star
        by_alpha_vs_nat = {}
        for a_idx, alpha in enumerate(SL.STRENGTH_SWEEP_ALPHAS):
            ak = str(alpha)
            dp1 = test_sweeps_raw[mkey][ak]["move_target_arr"] - test_sweeps_raw["native_0p6b"][ak]["move_target_arr"]
            dom = test_sweeps_raw[mkey][ak]["other_move_arr"] - test_sweeps_raw["native_0p6b"][ak]["other_move_arr"]
            by_alpha_vs_nat[ak] = {
                "diff_plus1": round(float(dp1.mean()), 6),
                "diff_plus1_ci95": SL.bootstrap_ci_1d(dp1, SL.N_BOOT_STEP2, SEED_BOOT_SHARP + 20000 + m_idx * 50 + a_idx),
                "diff_other_move": round(float(dom.mean()), 6),
                "diff_other_move_ci95": SL.bootstrap_ci_1d(dom, SL.N_BOOT_STEP2, SEED_BOOT_SHARP + 30000 + m_idx * 50 + a_idx),
            }
        paired_vs_native[mkey] = {
            "at_val_selected_alpha": {
                "diff_plus1": round(float(diff_p1_star.mean()), 6),
                "diff_plus1_ci95": SL.bootstrap_ci_1d(diff_p1_star, SL.N_BOOT_STEP2, SEED_BOOT_SHARP + 15000 + m_idx),
                "diff_other_move": round(float(diff_om_star.mean()), 6),
                "diff_other_move_ci95": SL.bootstrap_ci_1d(diff_om_star, SL.N_BOOT_STEP2, SEED_BOOT_SHARP + 16000 + m_idx),
            },
            "matched_by_alpha": by_alpha_vs_nat,
        }

    # Monotonicity summary across ladder sizes {0.6, 1.7, 4, 8, 14}
    sizes_b = [PARAM_BILLIONS[mk] for mk in SOURCES_ORDER]
    sh_nat_curve = [source_geometry[m]["split_half_200_native_space"]["mean_cos"] for m in mkeys]
    sh_tr_curve = [source_geometry[m]["split_half_200_translated_0p6b_space"]["mean_cos"] for m in mkeys]
    p1_star_curve = [causal_results[m]["test_at_selected_alpha"]["move_plus1_rate"] for m in mkeys]
    p1_a8_curve = [causal_results[m]["test_sweep"]["8.0"]["move_plus1_rate"] for m in mkeys]
    p1_a6_curve = [causal_results[m]["test_sweep"]["6.0"]["move_plus1_rate"] for m in mkeys]
    p1_kl_curve = [causal_results[m]["neutral_kl_budget_dose"]["test_move_plus1_rate"] for m in mkeys]
    monotonicity_summary = {
        "sizes_B": sizes_b,
        "methods": mkeys,
        "split_half_200_native_mean_cos": sh_nat_curve,
        "spearman_size_vs_split_half_native": round(spearman_rho(sizes_b, sh_nat_curve), 4),
        "split_half_200_translated_mean_cos": sh_tr_curve,
        "spearman_size_vs_split_half_translated": round(spearman_rho(sizes_b, sh_tr_curve), 4),
        "test_plus1_at_val_alpha_star": p1_star_curve,
        "spearman_size_vs_plus1_star": round(spearman_rho(sizes_b, p1_star_curve), 4),
        "test_plus1_at_alpha_8p0": p1_a8_curve,
        "spearman_size_vs_plus1_alpha8": round(spearman_rho(sizes_b, p1_a8_curve), 4),
        "test_plus1_at_alpha_6p0": p1_a6_curve,
        "spearman_size_vs_plus1_alpha6": round(spearman_rho(sizes_b, p1_a6_curve), 4),
        "test_plus1_at_kl_le_0p05": p1_kl_curve,
        "spearman_size_vs_plus1_kl005": round(spearman_rho(sizes_b, p1_kl_curve), 4),
        "spearman_split_half_translated_vs_plus1_alpha8": round(spearman_rho(sh_tr_curve, p1_a8_curve), 4),
    }

    report = {
        "schema": "exploratory_qwen3_ladder_sharpening_v1",
        "status": "EXPLORATORY_NO_BAR",
        "authority": "AUTHOR'S REPLY (2026-12-04 ~19:25 PT real time), Point 3",
        "script_sha256": script_sha,
        "parent_t2_script_sha256": sha256_file(SCRIPT_DIR / "run_exploratory_qwen3_size_ladder_cuda.py"),
        "manifest_sha256": passages_bundle["manifest_sha256"],
        "chain_suite_sha256": chain_suite["suite_sha256"],
        "fit_chain_allpos_tok_sha256": ref_tok_sha,
        "precision": "bf16_weights_fp32_logits_tf32_off_b1_unpadded",
        "target_model": "qwen3_0p6b_base",
        "target_depth_pct": D_TARGET_PCT,
        "target_layer": int(layer_06_85),
        "r_nat_0p6b_L23": round(r_nat, 6),
        "baseline_0p6b": {"val_acc": val_acc, "test_acc": test_acc},
        "t2_parity_check": t2_parity,
        "source_geometry_and_split_half": source_geometry,
        "split_half_200_paired_vs_native_0p6b": split_half_paired_vs_0p6b,
        "direction_cosine_matrix_in_0p6b_L23": cos_matrix_0p6b,
        "iso_rand_20_by_alpha": {ak: v["summary"] for ak, v in iso_by_alpha.items()},
        "cov_rand_20_by_used_alpha": {ak: v["summary"] for ak, v in cov_cache.items()},
        "causal_results_in_0p6b_L23": causal_results,
        "paired_vs_native_0p6b": paired_vs_native,
        "monotonicity_summary": monotonicity_summary,
        "gpu_name": torch.cuda.get_device_name(0),
        "peak_cuda_mem_allocated_gib": round(float(torch.cuda.max_memory_allocated() / (1024 ** 3)), 4),
        "peak_cuda_mem_reserved_gib": round(float(torch.cuda.max_memory_reserved() / (1024 ** 3)), 4),
        "elapsed_seconds": round(time.time() - t0, 2),
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(
        f"\n[DONE] Wrote {out_json} in {report['elapsed_seconds']}s | "
        f"peak_alloc={report['peak_cuda_mem_allocated_gib']:.3f} GiB, "
        f"peak_res={report['peak_cuda_mem_reserved_gib']:.3f} GiB",
        flush=True,
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("self_test", "run"), required=True)
    ap.add_argument("--states-dir", type=Path, default=Path("/tmp/qwen3_ladder_states"))
    ap.add_argument(
        "--passages-path",
        type=Path,
        default=Path("bench/archetypes/fluent/plato/passages.jsonl"),
    )
    ap.add_argument(
        "--out-json",
        type=Path,
        default=Path(
            "bench/archetypes/zero_damage_qwen600m/rigorous_retest/v4_reasoning_unlock/"
            "exploratory_qwen3_ladder_sharpening_report.json"
        ),
    )
    ap.add_argument("--allow-hf-download", action="store_true")
    args = ap.parse_args()
    if args.mode == "self_test":
        run_self_test()
        return
    run_sharpening(
        states_dir=args.states_dir,
        passages_path=args.passages_path,
        out_json=args.out_json,
        local_only=not args.allow_hf_download,
    )


if __name__ == "__main__":
    main()
