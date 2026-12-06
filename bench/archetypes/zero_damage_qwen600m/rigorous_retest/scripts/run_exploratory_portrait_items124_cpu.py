#!/usr/bin/env python3
"""
Exploratory CPU Analysis — AUTHOR'S REPLY (2026-12-06 ~08:05 PT), Items 1e, 2, and 4:
  - Item 1e open PORTRAIT checks:
      * Exact variance share in top-32, top-k (k=ceil(PR)), and beyond-k for Frames i/ii/iii & teachers.
      * Strict HELD-OUT 1b PC1 cosines & top-{1,5,10,32} Grassmann subspace overlaps (GPA fitted on
        train_local 43,807 passages, evaluated on held-out eval_local 1,000 passages = 7,640 pts),
        contrasted with in-sample sub_tr (40,000 pts) from 51d6b82.
      * Full reconciliation of pca_eigenvalue_spectra_30_50.json (~34, exact 33.94) vs PORTRAIT (14.7)
        for Gemma-4-31B at 30% depth: corpus/passages, read positions, layer, base vs instruct, and
        top-10-coordinate muting.
  - Item 2: MATCHED SIZE FRAME REFIT (CPU, 20 random draws each):
      * Refit sec41 prose (tr_story) frame on 20 random draws of 147 and 93 passages (plus 294 and
        186 passages matching swesmith240 pos+neg row counts!) at k=64 and k=128 (noting rank<=92<128
        for N=93 single rows, reporting k_eff=92 alongside).
      * Reading: ASYMMETRY_HOLDS iff (M->C / M->M) > (C->M / C->C) in >= 19/20 draws at BOTH sizes.
        Also reports target-normalized (M->C / C->C) > (C->M / M->M) secondary check.
  - Item 4: TEACHER COUNT CHECK follow-up (by band + two-teacher-half k_shared):
      * Consensus PCA-ordered bands 1-5, 6-20, 21-64, 65-256 (V_cons fitted on train passages only):
        a, b, a-b, ceiling with 2,000-draw passage bootstrap on code (d=30,50,70; 4fam & 3fam no-Gemma)
        and sec41 prose pts (d=30,50,70; 4fam, 3fam no-Gemma, and held-out qwen3_06b_base).
        Additive band decomposition verified exact: sum_B D_ij^(B) == D_ij (<1e-10).
      * Held-out per-direction two-teacher-half agreement (all 3 balanced 2-vs-2 splits, j=1..256)
        against shuffled-row null (200 draws, 99th pct) and passage-block shuffled null (200 draws),
        yielding k_shared (leading contiguous directions above null 99th percentile) for b_prime_mid.

Zero prompt/completion text stored. Zero mouse/biology references.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
from scipy.linalg import eigh as sp_eigh

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

import run_exploratory_code_shape_portrait_cpu as port_mod  # noqa: E402
import run_exploratory_teacher_count_check_cpu as tcc_mod  # noqa: E402
import run_exploratory_qwen06b_cool_uncool as cu_mod  # noqa: E402

SEED_BASE = 20261243
DEPTHS = (30, 50, 70)
BANDS = (
    ("1_5", 0, 5),
    ("6_20", 5, 20),
    ("21_64", 20, 64),
    ("65_256", 64, 256),
)
N_BOOT = 2000
N_NULL_PERMS = 200
N_DRAWS_1D = 20
MATCHED4 = ("llama31_8b_base", "mistral7b_base", "olmo3_7b_base", "gemma4_e4b_base")
SUBSPACE_KS = (1, 5, 10, 32)
TWO_VS_TWO_SPLITS = (
    ((0, 1), (2, 3)),
    ((0, 2), (1, 3)),
    ((0, 3), (1, 2)),
)


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def cov_top_eigbasis(X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Exact sorted descending eigenvalues and orthonormal eigenvectors of d x d covariance (d<=256)."""
    Xf = X.astype(np.float64, copy=False)
    Xc = Xf - Xf.mean(axis=0, keepdims=True)
    C = (Xc.T @ Xc) / float(max(1, Xc.shape[0] - 1))
    C = 0.5 * (C + C.T)
    ev, V = np.linalg.eigh(C)
    ev = np.maximum(ev[::-1], 0.0)
    V = V[:, ::-1]
    return ev, V


def col_pearson(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """Vectorized column-wise Pearson correlation between [n, d] matrices A and B."""
    Ac = A - A.mean(axis=0, keepdims=True)
    Bc = B - B.mean(axis=0, keepdims=True)
    num = np.sum(Ac * Bc, axis=0)
    den = np.sqrt(np.sum(Ac * Ac, axis=0) * np.sum(Bc * Bc, axis=0))
    return np.where(den > 1e-30, num / den, 0.0)


def contiguous_prefix_len(mask: np.ndarray) -> int:
    for i, ok in enumerate(mask.tolist()):
        if not ok:
            return i
    return int(len(mask))


def compute_two_half_agreement(
    Y_ev_pca: dict[str, np.ndarray],
    teachers4: list[str],
    passage_offsets: np.ndarray,
    n_perms: int = N_NULL_PERMS,
    seed: int = SEED_BASE,
) -> dict[str, Any]:
    """Per-direction (j=1..256) held-out agreement between 2-teacher halves across all 3 splits."""
    assert len(teachers4) == 4
    arrs = [Y_ev_pca[t] for t in teachers4]
    n_rows, d = arrs[0].shape
    n_pass = len(passage_offsets) - 1

    # Pre-center & unit-column-norm each half for ultra-fast dot-product correlations!
    h1_list, h2_list, split_names = [], [], []
    obs_r = np.zeros((3, d), dtype=np.float64)
    obs_sym_r2 = np.zeros((3, d), dtype=np.float64)
    for si, ((a, b), (c, e)) in enumerate(TWO_VS_TWO_SPLITS):
        sname = f"{teachers4[a]}+{teachers4[b]}_vs_{teachers4[c]}+{teachers4[e]}"
        split_names.append(sname)
        H1 = 0.5 * (arrs[a] + arrs[b])
        H2 = 0.5 * (arrs[c] + arrs[e])
        H1c = H1 - H1.mean(axis=0, keepdims=True)
        H2c = H2 - H2.mean(axis=0, keepdims=True)
        n1 = np.sqrt(np.sum(H1c * H1c, axis=0, keepdims=True))
        n2 = np.sqrt(np.sum(H2c * H2c, axis=0, keepdims=True))
        obs_r[si] = np.where((n1 * n2)[0] > 1e-30, np.sum(H1c * H2c, axis=0) / (n1 * n2)[0], 0.0)
        denom_s = np.sum(H1c * H1c, axis=0) + np.sum(H2c * H2c, axis=0)
        obs_sym_r2[si] = np.where(denom_s > 1e-30, 1.0 - np.sum((H1c - H2c) ** 2, axis=0) / denom_s, 0.0)
        h1_list.append(np.where(n1 > 1e-30, H1c / n1, 0.0))
        h2_list.append(np.where(n2 > 1e-30, H2c / n2, 0.0))

    r_bar = obs_r.mean(axis=0)
    r_min = obs_r.min(axis=0)
    sym_r2_bar = obs_sym_r2.mean(axis=0)

    # Shuffled-row null (n_perms independent row permutations of half 2)
    rng = np.random.default_rng(seed)
    null_row = np.zeros((n_perms, 3, d), dtype=np.float64)
    for pi in range(n_perms):
        perm = rng.permutation(n_rows)
        for si in range(3):
            null_row[pi, si] = np.sum(h1_list[si] * h2_list[si][perm], axis=0)
    null_row_bar = null_row.mean(axis=1)  # [n_perms, d]
    p99_row_bar = np.percentile(null_row_bar, 99.0, axis=0)
    p99_row_split = np.percentile(null_row, 99.0, axis=0)  # [3, d]
    p99_row_fwer = float(np.percentile(null_row_bar.max(axis=1), 99.0))
    p99_row_pooled = float(np.percentile(null_row_bar, 99.0))

    # Passage-block shuffled null (circular/random permutation of whole passages, truncated/reindexed cleanly)
    pass_ranges = [np.arange(passage_offsets[p], passage_offsets[p + 1], dtype=np.int64) for p in range(n_pass)]
    null_pass = np.zeros((n_perms, 3, d), dtype=np.float64)
    for pi in range(n_perms):
        porder = rng.permutation(n_pass)
        idx_p = np.concatenate([pass_ranges[k] for k in porder.tolist()])
        for si in range(3):
            null_pass[pi, si] = np.sum(h1_list[si] * h2_list[si][idx_p], axis=0)
    null_pass_bar = null_pass.mean(axis=1)
    p99_pass_bar = np.percentile(null_pass_bar, 99.0, axis=0)
    p99_pass_fwer = float(np.percentile(null_pass_bar.max(axis=1), 99.0))

    above_row_p99 = r_bar > p99_row_bar
    above_all3_row_p99 = np.all(obs_r > p99_row_split, axis=0)
    above_row_fwer = r_bar > p99_row_fwer
    above_pass_p99 = r_bar > p99_pass_bar
    above_pass_fwer = r_bar > p99_pass_fwer

    band_mean_r = {}
    for bname, s, e in BANDS:
        band_mean_r[bname] = {
            "mean_r_bar": round(float(r_bar[s:e].mean()), 5),
            "min_r_bar": round(float(r_bar[s:e].min()), 5),
            "max_r_bar": round(float(r_bar[s:e].max()), 5),
            "mean_sym_r2": round(float(sym_r2_bar[s:e].mean()), 5),
            "frac_above_row_p99": round(float(above_row_p99[s:e].mean()), 4),
            "frac_above_pass_p99": round(float(above_pass_p99[s:e].mean()), 4),
            "frac_above_row_fwer": round(float(above_row_fwer[s:e].mean()), 4),
            "mean_null_row_p99": round(float(p99_row_bar[s:e].mean()), 5),
            "mean_null_pass_p99": round(float(p99_pass_bar[s:e].mean()), 5),
        }

    return {
        "split_names": split_names,
        "n_test_rows": int(n_rows),
        "n_test_passages": int(n_pass),
        "n_null_perms": int(n_perms),
        "k_shared_contiguous_row_p99": contiguous_prefix_len(above_row_p99),
        "k_shared_contiguous_all3_splits_row_p99": contiguous_prefix_len(above_all3_row_p99),
        "k_shared_contiguous_row_fwer_p99": contiguous_prefix_len(above_row_fwer),
        "k_shared_contiguous_passage_p99": contiguous_prefix_len(above_pass_p99),
        "k_shared_contiguous_passage_fwer_p99": contiguous_prefix_len(above_pass_fwer),
        "total_dirs_above_row_p99": int(above_row_p99.sum()),
        "total_dirs_above_all3_row_p99": int(above_all3_row_p99.sum()),
        "total_dirs_above_row_fwer_p99": int(above_row_fwer.sum()),
        "total_dirs_above_passage_p99": int(above_pass_p99.sum()),
        "total_dirs_above_passage_fwer_p99": int(above_pass_fwer.sum()),
        "leading_k_rbar_ge_050": contiguous_prefix_len(r_bar >= 0.50),
        "leading_k_rbar_ge_030": contiguous_prefix_len(r_bar >= 0.30),
        "leading_k_rbar_ge_020": contiguous_prefix_len(r_bar >= 0.20),
        "total_rbar_ge_050": int((r_bar >= 0.50).sum()),
        "total_rbar_ge_030": int((r_bar >= 0.30).sum()),
        "total_rbar_ge_020": int((r_bar >= 0.20).sum()),
        "null_row_p99_pooled": round(p99_row_pooled, 5),
        "null_row_p99_fwer_max256": round(p99_row_fwer, 5),
        "null_passage_p99_fwer_max256": round(p99_pass_fwer, 5),
        "band_summary": band_mean_r,
        "per_dir_r_bar": [round(float(x), 5) for x in r_bar.tolist()],
        "per_dir_r_min": [round(float(x), 5) for x in r_min.tolist()],
        "per_dir_sym_r2_bar": [round(float(x), 5) for x in sym_r2_bar.tolist()],
        "per_dir_splits_r": [[round(float(x), 5) for x in obs_r[si].tolist()] for si in range(3)],
        "per_dir_null_row_p99": [round(float(x), 5) for x in p99_row_bar.tolist()],
        "per_dir_null_passage_p99": [round(float(x), 5) for x in p99_pass_bar.tolist()],
    }


def eval_bands_for_lineup(
    teacher_pool: list[str],
    extra_heldouts: list[str],
    X_tr_norm: dict[str, np.ndarray],
    grams_tr: dict[tuple[str, str], np.ndarray],
    X_ev_norm: dict[str, np.ndarray],
    ev_offsets: np.ndarray,
    seed_base: int,
) -> tuple[dict[str, Any], dict[str, np.ndarray], np.ndarray]:
    """Compute band-wise (1-5, 6-20, 21-64, 65-256) a, b, a-b, ceiling in train-fitted consensus PCA basis."""
    # Joint teacher consensus PCA basis V_cons fitted strictly on train split
    R_joint, _ = tcc_mod.fit_gpa_from_grams(teacher_pool, grams_tr)
    # Exact train consensus covariance: C_tr = (1/M) sum_i X_i R_i -> C_tr^T C_tr = (1/M^2) sum_{i,j} R_i^T G_{ij} R_j
    M = len(teacher_pool)
    d = grams_tr[(teacher_pool[0], teacher_pool[0])].shape[0]
    cov_cons = np.zeros((d, d), dtype=np.float64)
    for ti in teacher_pool:
        for tj in teacher_pool:
            cov_cons += R_joint[ti].T @ grams_tr[(ti, tj)] @ R_joint[tj]
    cov_cons /= float(M * M)
    cov_cons = 0.5 * (cov_cons + cov_cons.T)
    ev_c, V_cons = np.linalg.eigh(cov_cons)
    ev_c = np.maximum(ev_c[::-1], 0.0)
    V_cons = V_cons[:, ::-1]

    Y_joint_pca = {t: (X_ev_norm[t] @ R_joint[t]) @ V_cons for t in teacher_pool}
    cons_ev_shares = ev_c / max(1e-30, float(ev_c.sum()))

    res_out: dict[str, Any] = {
        "teacher_pool": list(teacher_pool),
        "train_consensus_band_var_shares": {
            bname: round(float(cons_ev_shares[s:e].sum()), 5) for bname, s, e in BANDS
        },
        "leave_one_teacher_out": {},
        "extra_heldout": {},
    }

    def _run_holdout(ts: list[str], h: str, s_off: int) -> dict[str, Any]:
        R_t, _ = tcc_mod.fit_gpa_from_grams(ts, grams_tr)
        R_h = tcc_mod.fit_heldout_rotation_from_grams(h, ts, R_t, grams_tr)
        # Rotate ts consensus to its OWN train-fitted PCA basis V_ts (zero leakage from held-out h!)
        mt = len(ts)
        cc_ts = np.zeros((d, d), dtype=np.float64)
        for ti in ts:
            for tj in ts:
                cc_ts += R_t[ti].T @ grams_tr[(ti, tj)] @ R_t[tj]
        cc_ts /= float(mt * mt)
        cc_ts = 0.5 * (cc_ts + cc_ts.T)
        ev_ts, V_ts = np.linalg.eigh(cc_ts)
        V_ts = V_ts[:, ::-1]
        ev_ts = np.maximum(ev_ts[::-1], 0.0)
        Y_full = {t: (X_ev_norm[t] @ R_t[t]) @ V_ts for t in ts}
        Y_full[h] = (X_ev_norm[h] @ R_h) @ V_ts

        # Verify additive band decomposition equals full-256 D_ij!
        full_dec = tcc_mod.eval_decomposition_and_bootstrap(
            ts, h, Y_full, ev_offsets, n_boot=N_BOOT, seed=s_off, verify_subset_identity=False
        )
        band_recs = {}
        sum_a, sum_b = 0.0, 0.0
        for bi, (bname, s, e) in enumerate(BANDS):
            Yb = {m: Y_full[m][:, s:e] for m in list(ts) + [h]}
            bd = tcc_mod.eval_decomposition_and_bootstrap(
                ts, h, Yb, ev_offsets, n_boot=N_BOOT, seed=s_off + (bi + 1) * 31, verify_subset_identity=True
            )
            # Strip giant D_ij? No, K<=5 so D_ij is tiny (5x5), keep full transparency!
            sum_a += bd["a"]
            sum_b += bd["b"]
            # Also per-model unit-Frobenius within band sensitivity
            Yb_u = {m: Yb[m] / max(1e-30, float(np.linalg.norm(Yb[m], ord="fro"))) for m in list(ts) + [h]}
            ti_i, tj_i = np.triu_indices(len(ts), k=1)
            ms = list(ts) + [h]
            Du = np.zeros((len(ms), len(ms)), dtype=np.float64)
            for i in range(len(ms)):
                for j in range(i + 1, len(ms)):
                    v = float(np.sum((Yb_u[ms[i]] - Yb_u[ms[j]]) ** 2))
                    Du[i, j] = Du[j, i] = v
            bu = float(0.5 * np.mean(Du[ti_i, tj_i]))
            au = float(np.mean(Du[len(ts), : len(ts)]) - bu)
            bd["per_model_band_unit_frob_sensitivity"] = {
                "a": round(au, 6),
                "b": round(bu, 6),
                "a_minus_b": round(au - bu, 6),
                "ceiling": round(1.0 + bu / au, 5) if au > 0 else None,
                "reading": tcc_mod.decide_ceiling_reading((1.0 + bu / au) if au > 0 else None, au),
            }
            bd["train_ts_consensus_var_share"] = round(float(ev_ts[s:e].sum() / max(1e-30, float(ev_ts.sum()))), 5)
            # Mean test Frobenius^2 held by each model inside this band
            bd["test_mean_teacher_frob2_share"] = round(float(np.mean([np.sum(Yb[t] ** 2) for t in ts])), 5)
            bd["test_heldout_frob2_share"] = round(float(np.sum(Yb[h] ** 2)), 5)
            band_recs[bname] = bd
        assert abs(sum_a - full_dec["a"]) < 1e-4 and abs(sum_b - full_dec["b"]) < 1e-4, (
            f"Band additivity fail: sum_a={sum_a} vs {full_dec['a']}, sum_b={sum_b} vs {full_dec['b']}"
        )
        return {
            "full_256_check": {"a": full_dec["a"], "b": full_dec["b"], "ceiling": full_dec["ceiling"], "reading": full_dec["reading"]},
            "additive_err_a": round(abs(sum_a - full_dec["a"]), 8),
            "additive_err_b": round(abs(sum_b - full_dec["b"]), 8),
            "bands": band_recs,
        }

    if len(teacher_pool) >= 3:
        for idx, h in enumerate(teacher_pool):
            ts = [t for t in teacher_pool if t != h]
            res_out["leave_one_teacher_out"][h] = _run_holdout(ts, h, seed_base + idx * 200)
    for eidx, h in enumerate(extra_heldouts):
        res_out["extra_heldout"][h] = _run_holdout(teacher_pool, h, seed_base + 5000 + eidx * 200)

    return res_out, Y_joint_pca, cons_ev_shares


def fit_and_score_xdom_frame(
    tr_dict: dict[str, np.ndarray],
    ev_m_dict: dict[str, np.ndarray],
    ev_c_dict: dict[str, np.ndarray],
    k_req: int,
    n_rounds: int = 10,
) -> dict[str, Any]:
    """Fit PCA(k_eff) + orthogonal GPA on tr_dict (4 teachers), score on held-out myth & code."""
    names = list(MATCHED4)
    n_tr = tr_dict[names[0]].shape[0]
    k_eff = min(k_req, n_tr - 1)
    pcas = {}
    X_tr_n = {}
    for mt in names:
        X = tr_dict[mt]
        mu = X.mean(axis=0, keepdims=True)
        Xc = X - mu
        # Dual Gram (n_tr is small: 93..294 -> < 1 ms!)
        G = Xc @ Xc.T
        G = 0.5 * (G + G.T)
        ev, U = sp_eigh(G, subset_by_index=[n_tr - k_eff, n_tr - 1], driver="evr", check_finite=False)
        ev = np.maximum(ev[::-1], 0.0)
        U = U[:, ::-1]
        V = Xc.T @ U
        vn = np.linalg.norm(V, axis=0, keepdims=True)
        V = V / np.where(vn > 1e-12, vn, 1.0)
        Z = Xc @ V
        rms = max(1e-12, float(np.sqrt(np.mean(Z ** 2))))
        pcas[mt] = (mu, V, rms)
        X_tr_n[mt] = Z / (rms * math.sqrt(Z.size))
    grams = tcc_mod.precompute_gram_blocks(X_tr_n)
    R_map, _ = tcc_mod.fit_gpa_from_grams(names, grams, n_rounds=n_rounds)

    def _score(ev_d: dict[str, np.ndarray]) -> dict[str, float]:
        al = []
        for mt in names:
            mu, V, rms = pcas[mt]
            Z = ((ev_d[mt] - mu) @ V) / rms
            al.append(Z @ R_map[mt])
        coss, ckas = [], []
        for i in range(4):
            ai = al[i] - al[i].mean(axis=0, keepdims=True)
            ni = np.linalg.norm(ai, axis=1) + 1e-12
            for j in range(i + 1, 4):
                aj = al[j] - al[j].mean(axis=0, keepdims=True)
                nj = np.linalg.norm(aj, axis=1) + 1e-12
                coss.append(float(np.mean(np.sum(ai * aj, axis=1) / (ni * nj))))
                ckas.append(port_mod.linear_cka_centered(ai, aj))
        return {"row_cos": float(np.mean(coss)), "cka": float(np.mean(ckas))}

    return {
        "k_req": int(k_req),
        "k_eff": int(k_eff),
        "rank_capped": bool(k_eff < k_req),
        "on_myth_ev": _score(ev_m_dict),
        "on_code_ev": _score(ev_c_dict),
    }


def mode_self_test() -> None:
    t0 = time.time()
    rng = np.random.default_rng(777)
    n_tr, n_ev, d = 300, 120, 256
    # Shared signal in first 12 dirs only, pure noise in dirs 12..255!
    sig = rng.normal(size=(n_ev, 12)) * np.linspace(3.0, 1.0, 12)[None, :]
    ts = ["t0", "t1", "t2", "t3"]
    Y = {}
    for t in ts:
        arr = 0.5 * rng.normal(size=(n_ev, d))
        arr[:, :12] = sig + 0.2 * rng.normal(size=(n_ev, 12))
        Y[t] = arr
    offs = np.arange(0, n_ev + 1, 12, dtype=np.int64)
    th = compute_two_half_agreement(Y, ts, offs, n_perms=100, seed=42)
    assert th["k_shared_contiguous_row_p99"] in (12, 13), f"Expected k_shared ~12, got {th['k_shared_contiguous_row_p99']}"
    assert th["band_summary"]["1_5"]["mean_r_bar"] > 0.90
    assert abs(th["band_summary"]["65_256"]["mean_r_bar"]) < 0.05

    # Verify band additivity
    Xtr = {t: tcc_mod.center_and_unit_frob(rng.normal(size=(n_tr, d)))[0] for t in ts}
    Xev = {t: tcc_mod.center_and_unit_frob(Y[t])[0] for t in ts}
    g = tcc_mod.precompute_gram_blocks(Xtr)
    b_res, _, _ = eval_bands_for_lineup(ts, [], Xtr, g, Xev, offs, seed_base=99)
    assert b_res["leave_one_teacher_out"]["t0"]["additive_err_a"] < 1e-5
    print(json.dumps({
        "status": "SELF_TEST_PASS",
        "synthetic_k_shared_target12": th["k_shared_contiguous_row_p99"],
        "band_1_5_r": th["band_summary"]["1_5"]["mean_r_bar"],
        "band_65_256_r": th["band_summary"]["65_256"]["mean_r_bar"],
        "script_sha256": sha256_file(Path(__file__)),
        "elapsed_sec": round(time.time() - t0, 3),
    }))


def mode_run(args: argparse.Namespace) -> None:
    t0 = time.time()
    pack_p = Path(args.frames_pack)
    cdir = Path(args.cache_dir)
    sdir = Path(args.scaleup_dir)
    sec41_dir = Path(args.sec41_dir)
    pca_rob_p = Path(args.pca_robustness_json)
    out_p = Path(args.out_json)

    # =========================================================================
    # SECTION 1: ITEM 1e OPEN CHECKS + ITEM 4 CODE (fast ~25s!)
    # =========================================================================
    print("[1/3] CODE: Item 1e (tail var shares + HELD-OUT 1b) & Item 4 (bands + k_shared) ...", flush=True)
    pack = np.load(pack_p, allow_pickle=False)
    kept_rows = pack["kept_orig_rows"].astype(np.int64)
    train_local = pack["train_local"].astype(np.int64)
    eval_local = pack["eval_local"].astype(np.int64)
    pts_off = pack["pts_off"].astype(np.int64)
    n_pts = int(pack["pts_flat"].shape[0])

    tr_idx = np.concatenate([np.arange(pts_off[r], pts_off[r + 1], dtype=np.int64) for r in train_local.tolist()])
    ev_chunks = [np.arange(pts_off[r], pts_off[r + 1], dtype=np.int64) for r in eval_local.tolist()]
    ev_idx = np.concatenate(ev_chunks)
    ev_offs_code = np.concatenate([[0], np.cumsum([len(c) for c in ev_chunks], dtype=np.int64)])

    t_paths_code = {
        "gemma4_31b": sdir / "out_big_bf16" / "pca256_gemma4_31b_bf16.npz",
        "olmo3_32b": cdir / "pca256_olmo3_32b_bf16.npz",
        "llama31_8b": sdir / "cache_bf16_2fam" / "pca256_llama31_8b_bf16.npz",
        "mistral7b": sdir / "cache_bf16_2fam" / "pca256_mistral7b_bf16.npz",
    }
    t_npzs_code = {k: np.load(p, allow_pickle=False) for k, p in t_paths_code.items()}
    code_4 = ["gemma4_31b", "olmo3_32b", "llama31_8b", "mistral7b"]
    code_3 = ["olmo3_32b", "llama31_8b", "mistral7b"]

    tail_var_table: dict[str, Any] = {}
    heldout_1b: dict[str, Any] = {
        "portrait_51d6b82_1b_row_split_audit": (
            "In 51d6b82 (exploratory_code_shape_portrait_report.json), section 1b PC1 cosines and "
            "subspace overlaps were computed on sub_tr (40,000 sampled train points) — the SAME rows "
            "used to fit the 10-round GPA rotations (in-sample). Below we re-evaluate 1b strictly on "
            "held-out eval_local (1,000 passages = 7,640 read points) using rotations fitted on train_local "
            "(43,807 passages = 333,435 read points)."
        ),
        "by_depth": {},
    }
    item4_code: dict[str, Any] = {"by_depth": {}}
    rng_sh = np.random.default_rng(SEED_BASE + 11)

    for d in DEPTHS:
        td0 = time.time()
        X_tr_n, X_ev_n = {}, {}
        tail_d = {}

        def _tail_rec(ev: np.ndarray) -> dict[str, Any]:
            tot = float(ev.sum())
            pr = (tot ** 2) / max(1e-30, float(np.sum(ev ** 2)))
            k_pr = int(math.ceil(pr))
            s_k = float(ev[:k_pr].sum() / max(1e-30, tot))
            s_32 = float(ev[:32].sum() / max(1e-30, tot))
            s_5 = float(ev[:5].sum() / max(1e-30, tot))
            s_20 = float(ev[:20].sum() / max(1e-30, tot))
            s_64 = float(ev[:64].sum() / max(1e-30, tot))
            return {
                "pr": round(pr, 4),
                "k_ceil_pr": k_pr,
                "ev1_over_ev256": round(float(ev[0] / max(1e-30, ev[-1])), 2),
                "share_top5": round(s_5, 5),
                "share_top20": round(s_20, 5),
                "share_top32": round(s_32, 5),
                "share_top64": round(s_64, 5),
                "share_top_k_ceil_pr": round(s_k, 5),
                "share_beyond_k_ceil_pr": round(1.0 - s_k, 5),
                "loss_weight_beyond_k_frac": round((256 - k_pr) / 256.0, 5),
                "loss_weight_top32_frac": 0.125,
                "plain_statement": (
                    f"under per-direction z-scoring, {256 - k_pr}/256 ({100*(256-k_pr)/256:.1f}%) of the loss weight "
                    f"goes to directions holding {100*(1.0-s_k):.1f}% of the variance "
                    f"(top 32/256 hold {100*s_32:.1f}% for 12.5% of the loss weight)"
                ),
            }

        for tn in code_4:
            Z_all = port_mod.slice_teacher_z_compact(t_npzs_code[tn], d, kept_rows, pts_off, n_pts)
            Ztr = Z_all[tr_idx]
            Zev = Z_all[ev_idx]
            ev_t, _ = cov_top_eigbasis(Ztr)
            tail_d[f"teacher_{tn}"] = _tail_rec(ev_t)
            X_tr_n[tn], _, _ = tcc_mod.center_and_unit_frob(Ztr)
            X_ev_n[tn], _, _ = tcc_mod.center_and_unit_frob(Zev)
            del Z_all, Ztr, Zev
        ev_f1, _ = cov_top_eigbasis(pack[f"frame1_rms_{d}"][tr_idx])
        ev_f2, _ = cov_top_eigbasis(pack[f"frame2_rms_{d}"][tr_idx])
        tail_d["frame_i_gemma4_31b_pack"] = _tail_rec(ev_f1)
        tail_d["frame_ii_4fam_consensus_pack"] = _tail_rec(ev_f2)
        tail_d["frame_iii_olmo3_32b"] = tail_d["teacher_olmo3_32b"]
        tail_var_table[str(d)] = tail_d
        print(f"  [1a/1e d{d}] Frame(ii): {tail_d['frame_ii_4fam_consensus_pack']['plain_statement']}", flush=True)

        # Held-out 1b: GPA on ALL 333,435 train_local rows -> eigenvectors of aligned eval_local (7,640 pts)!
        grams = tcc_mod.precompute_gram_blocks(X_tr_n)
        R_tr, _ = tcc_mod.fit_gpa_from_grams(code_4, grams)
        al_Vs = {}
        for tn in code_4:
            _, Vt = cov_top_eigbasis(X_ev_n[tn] @ R_tr[tn])
            al_Vs[tn] = Vt
        # Shuffled-row null: permute non-anchor teachers' train rows (40k sub for speed), fit GPA, apply to eval_local
        sub_n = 40000
        sub_i = np.sort(rng_sh.choice(len(tr_idx), size=sub_n, replace=False))
        X_sh = {code_4[0]: X_tr_n[code_4[0]][sub_i]}
        for tn in code_4[1:]:
            X_sh[tn] = X_tr_n[tn][sub_i][rng_sh.permutation(sub_n)]
        g_sh = tcc_mod.precompute_gram_blocks(X_sh)
        R_sh, _ = tcc_mod.fit_gpa_from_grams(code_4, g_sh, n_rounds=10)
        sh_Vs = {tn: cov_top_eigbasis(X_ev_n[tn] @ R_sh[tn])[1] for tn in code_4}
        del X_sh, g_sh

        pairs_ho = {}
        c_reals, c_nulls = [], []
        ov_r = {k: [] for k in SUBSPACE_KS}
        ov_n = {k: [] for k in SUBSPACE_KS}
        for i in range(4):
            for j in range(i + 1, 4):
                ta, tb = code_4[i], code_4[j]
                cr = float(abs(np.dot(al_Vs[ta][:, 0], al_Vs[tb][:, 0])))
                cn = float(abs(np.dot(sh_Vs[ta][:, 0], sh_Vs[tb][:, 0])))
                c_reals.append(cr)
                c_nulls.append(cn)
                pk = {}
                for k in SUBSPACE_KS:
                    orr = port_mod.subspace_overlap(al_Vs[ta], al_Vs[tb], k)["mean_cos2"]
                    onn = port_mod.subspace_overlap(sh_Vs[ta], sh_Vs[tb], k)["mean_cos2"]
                    ov_r[k].append(orr)
                    ov_n[k].append(onn)
                    pk[f"k{k}"] = {"real_cos2": orr, "shuf_null_cos2": onn}
                pairs_ho[f"{ta}_vs_{tb}"] = {"pc1_abs_cos": round(cr, 5), "pc1_shuf_null_abs_cos": round(cn, 5), "subspace_overlap": pk}
        heldout_1b["by_depth"][str(d)] = {
            "mean_pair_pc1_abs_cos": round(float(np.mean(c_reals)), 5),
            "mean_pair_pc1_shuf_null": round(float(np.mean(c_nulls)), 5),
            "mean_subspace_cos2": {f"k{k}": {"real": round(float(np.mean(ov_r[k])), 5), "null": round(float(np.mean(ov_n[k])), 5)} for k in SUBSPACE_KS},
            "pairs": pairs_ho,
        }
        print(
            f"  [1b-HELDOUT d{d}] mean |cos(PC1)|={np.mean(c_reals):.4f} (null={np.mean(c_nulls):.4f}) | "
            f"top5={np.mean(ov_r[5]):.3f} (null={np.mean(ov_n[5]):.3f}) | "
            f"gemma_vs_mistral={pairs_ho['gemma4_31b_vs_mistral7b']['pc1_abs_cos']:.3f} | "
            f"olmo_vs_llama={pairs_ho['olmo3_32b_vs_llama31_8b']['pc1_abs_cos']:.3f}",
            flush=True,
        )

        # Item 4 CODE: by-band TCC (4fam + 3fam no-Gemma) + two-teacher-half k_shared!
        b4, Y_j4_pca, _ = eval_bands_for_lineup(code_4, [], X_tr_n, grams, X_ev_n, ev_offs_code, SEED_BASE + d * 1000)
        b3, _, _ = eval_bands_for_lineup(code_3, [], X_tr_n, grams, X_ev_n, ev_offs_code, SEED_BASE + d * 1000 + 3000)
        th4 = compute_two_half_agreement(Y_j4_pca, code_4, ev_offs_code, n_perms=N_NULL_PERMS, seed=SEED_BASE + d * 77)
        item4_code["by_depth"][str(d)] = {
            "all_4_teachers_bands": b4,
            "no_gemma_3_teachers_bands": b3,
            "two_teacher_half_agreement_4fam": th4,
        }
        print(
            f"  [4-CODE d{d}] k_shared: row_p99={th4['k_shared_contiguous_row_p99']} (tot={th4['total_dirs_above_row_p99']}), "
            f"all3_p99={th4['k_shared_contiguous_all3_splits_row_p99']}, fwer_p99={th4['k_shared_contiguous_row_fwer_p99']}, "
            f"pass_p99={th4['k_shared_contiguous_passage_p99']} (fwer={th4['k_shared_contiguous_passage_fwer_p99']}) | "
            f"band r_bar: 1-5={th4['band_summary']['1_5']['mean_r_bar']:.3f}, 6-20={th4['band_summary']['6_20']['mean_r_bar']:.3f}, "
            f"21-64={th4['band_summary']['21_64']['mean_r_bar']:.3f}, 65-256={th4['band_summary']['65_256']['mean_r_bar']:.3f} ({time.time()-td0:.1f}s)",
            flush=True,
        )
        del X_tr_n, X_ev_n, grams

    for z in t_npzs_code.values():
        z.close()
    pack.close()

    # =========================================================================
    # SECTION 2: ITEM 1c RECONCILIATION (33.94 vs 14.7) + ITEM 2 MATCHED-SIZE REFIT
    # =========================================================================
    print("\n[2/3] Item 1c reconciliation & Item 2 MATCHED SIZE FRAME REFIT (147, 93, 294, 186; 20 draws) ...", flush=True)
    recon_1c: dict[str, Any] = {}
    if pca_rob_p.exists():
        pr_json = json.loads(pca_rob_p.read_text())["item1_variance_table"]
        recon_1c["pca_robustness_world_myth_5fam_d30_gemma4_31b"] = pr_json["world_myth_5fam_6depth"]["depth_30"]["gemma4_31b"]
        recon_1c["pca_robustness_world_myth_5fam_d50_gemma4_31b"] = pr_json["world_myth_5fam_6depth"]["depth_50"]["gemma4_31b"]
        recon_1c["pca_robustness_code_5fam_d30_gemma4_31b"] = pr_json["code_5fam_6depth"]["depth_30"]["gemma4_31b"]
    for tag, fname in [("sec41_gemma4_31b_base", "sec41_states_gemma4_31b_base.npz"), ("sec41_gemma4_31b_instruct", "sec41_states_gemma4_31b.npz")]:
        fp = sec41_dir / fname
        if fp.exists():
            zg = np.load(fp, allow_pickle=False)
            H30 = zg["tr_pts_30"].astype(np.float64)
            Hc = H30 - H30.mean(axis=0, keepdims=True)
            # Exact full-d PR via tr(C)^2/tr(C^2)
            C = (Hc.T @ Hc) / float(Hc.shape[0] - 1)
            C = 0.5 * (C + C.T)
            t1, t2 = float(np.trace(C)), float(np.sum(C * C))
            top1_ev = float(sp_eigh(C, eigvals_only=True, subset_by_index=[C.shape[0] - 1, C.shape[0] - 1], driver="evr", check_finite=False)[0])
            # Also mute top-10 highest-variance native coordinates!
            coord_var = np.diag(C)
            top10_coords = np.argsort(coord_var)[-10:]
            Cm = C.copy()
            Cm[top10_coords, :] = 0.0
            Cm[:, top10_coords] = 0.0
            t1m, t2m = float(np.trace(Cm)), float(np.sum(Cm * Cm))
            top1_evm = float(sp_eigh(Cm, eigvals_only=True, subset_by_index=[Cm.shape[0] - 1, Cm.shape[0] - 1], driver="evr", check_finite=False)[0])
            recon_1c[tag] = {
                "filename": fname,
                "corpus": "Sec 4.1 narrative/prose corpus (3,598 train stories, 20,411 interior read points — NOT exp264 world_myth_train.jsonl 18,317 pts)",
                "layer": "L18 / 60 (30% depth)",
                "n_train_pts": int(H30.shape[0]),
                "native_dim": int(H30.shape[1]),
                "raw_pr_full": round((t1 ** 2) / max(1e-30, t2), 4),
                "raw_top1_share": round(top1_ev / max(1e-30, t1), 5),
                "muted10_coords_pr_full": round((t1m ** 2) / max(1e-30, t2m), 4),
                "muted10_coords_top1_share": round(top1_evm / max(1e-30, t1m), 5),
                "top10_coord_var_frac": round(float(coord_var[top10_coords].sum() / max(1e-30, t1)), 5),
            }
            print(f"  [1c] {tag}: raw PR={recon_1c[tag]['raw_pr_full']:.2f} (top1={recon_1c[tag]['raw_top1_share']:.4f}) | muted10 PR={recon_1c[tag]['muted10_coords_pr_full']:.2f} (top10_coord_frac={recon_1c[tag]['top10_coord_var_frac']:.4f})", flush=True)
            zg.close()
            del H30, Hc, C, Cm

    # Item 2: MATCHED SIZE FRAME REFIT
    swe_npzs = {mt: np.load(cdir / f"swesmith240_states_{mt}.npz", allow_pickle=False) for mt in MATCHED4}
    sec_m4 = {mt: np.load(sec41_dir / f"sec41_states_{mt}.npz", allow_pickle=False) for mt in MATCHED4}
    half_arr = np.char.lower(swe_npzs[MATCHED4[0]]["half"].astype(str))
    idx_a = np.where(half_arr == "a")[0]  # 147 items
    idx_b = np.where(half_arr == "b")[0]  # 93 items
    assert len(idx_a) == 147 and len(idx_b) == 93

    item2_refit: dict[str, Any] = {
        "note": (
            "swesmith240 half 'a' has 147 items (294 pos+neg vectors) and half 'b' has 93 items "
            "(186 pos+neg vectors). Refits sec41 tr_story myth frame on 20 random draws of each size: "
            "147 & 93 passages (1 story row/passage; compared against both pos+neg code halves AND "
            "pos-only 1-row/item code halves) PLUS 294 & 186 passages (matching exact pos+neg vector counts). "
            "Note: for N=93 single rows, centered matrix rank <= 92 < 128, so k=128 is automatically capped at k_eff=92."
        ),
        "n_draws": N_DRAWS_1D,
        "by_depth": {},
    }
    rng_2 = np.random.default_rng(SEED_BASE + 202)
    draw_specs = [
        ("n147_vs_codeA_posneg294", 147, "a", True),
        ("n93_vs_codeB_posneg186", 93, "b", True),
        ("n147_vs_codeA_posonly147", 147, "a", False),
        ("n93_vs_codeB_posonly93", 93, "b", False),
        ("n294_vs_codeA_posneg294", 294, "a", True),
        ("n186_vs_codeB_posneg186", 186, "b", True),
    ]
    # Store per-draw ratios for pooled-depth check too
    pooled_draw_ratios: dict[tuple[str, int], list[tuple[float, float]]] = {}
    for d in DEPTHS:
        td0 = time.time()
        M_tr_all = {mt: sec_m4[mt][f"tr_story_{d}"].astype(np.float64) for mt in MATCHED4}
        M_ev_all = {mt: sec_m4[mt][f"ev_story_{d}"].astype(np.float64) for mt in MATCHED4}
        n_m_tr = M_tr_all[MATCHED4[0]].shape[0]
        C_pos = {mt: swe_npzs[mt][f"pos_last_d{d}"].astype(np.float64) for mt in MATCHED4}
        C_neg = {mt: swe_npzs[mt][f"neg_last_d{d}"].astype(np.float64) for mt in MATCHED4}
        depth_res = {}
        for sname, m_sz, code_half, use_posneg in draw_specs:
            tr_h = idx_a if code_half == "a" else idx_b
            ev_h = idx_b if code_half == "a" else idx_a
            if use_posneg:
                C_tr = {mt: np.concatenate([C_pos[mt][tr_h], C_neg[mt][tr_h]], axis=0) for mt in MATCHED4}
                C_ev = {mt: np.concatenate([C_pos[mt][ev_h], C_neg[mt][ev_h]], axis=0) for mt in MATCHED4}
            else:
                C_tr = {mt: C_pos[mt][tr_h] for mt in MATCHED4}
                C_ev = {mt: C_pos[mt][ev_h] for mt in MATCHED4}
            s_out = {"myth_draw_rows": m_sz, "code_fit_rows": C_tr[MATCHED4[0]].shape[0], "code_eval_rows": C_ev[MATCHED4[0]].shape[0], "by_k": {}}
            # Pre-sample 20 myth draws deterministically per (d, sname)
            draws_idx = [rng_2.choice(n_m_tr, size=m_sz, replace=False) for _ in range(N_DRAWS_1D)]
            for k_req in (64, 128):
                c_res = fit_and_score_xdom_frame(C_tr, M_ev_all, C_ev, k_req=k_req)
                cc = c_res["on_code_ev"]["row_cos"]
                cm = c_res["on_myth_ev"]["row_cos"]
                cc_cka = c_res["on_code_ev"]["cka"]
                cm_cka = c_res["on_myth_ev"]["cka"]
                ratio_c_src = cm / max(1e-9, cc)  # C->M / C->C (author ~08:05 PT!)

                mms, mcs, mms_cka, mcs_cka = [], [], [], []
                r_m_src_list, r_m_tgt_list, r_c_tgt_list = [], [], []
                wins_src, wins_tgt, wins_cka_src = 0, 0, 0
                k_eff_m = None
                for di, didx in enumerate(draws_idx):
                    M_sub = {mt: M_tr_all[mt][didx] for mt in MATCHED4}
                    m_res = fit_and_score_xdom_frame(M_sub, M_ev_all, C_ev, k_req=k_req)
                    k_eff_m = m_res["k_eff"]
                    mm = m_res["on_myth_ev"]["row_cos"]
                    mc = m_res["on_code_ev"]["row_cos"]
                    mms.append(mm)
                    mcs.append(mc)
                    mms_cka.append(m_res["on_myth_ev"]["cka"])
                    mcs_cka.append(m_res["on_code_ev"]["cka"])
                    rms_ = mc / max(1e-9, mm)     # M->C / M->M (author ~08:05 PT!)
                    r_m_src_list.append(rms_)
                    if rms_ > ratio_c_src:
                        wins_src += 1
                    rmt_ = mc / max(1e-9, cc)     # M->C / C->C (target-norm check)
                    rct_ = cm / max(1e-9, mm)     # C->M / M->M (target-norm check)
                    r_m_tgt_list.append(rmt_)
                    r_c_tgt_list.append(rct_)
                    if rmt_ > rct_:
                        wins_tgt += 1
                    if (m_res["on_code_ev"]["cka"] / max(1e-9, m_res["on_myth_ev"]["cka"])) > (cm_cka / max(1e-9, cc_cka)):
                        wins_cka_src += 1
                def _st(xs):
                    a = np.array(xs, dtype=np.float64)
                    return {"mean": round(float(a.mean()), 5), "sd": round(float(a.std(ddof=1)), 5), "min": round(float(a.min()), 5), "max": round(float(a.max()), 5)}
                s_out["by_k"][f"k{k_req}"] = {
                    "k_req": k_req,
                    "k_eff_myth": k_eff_m,
                    "k_eff_code": c_res["k_eff"],
                    "C_to_C_cos": round(cc, 5),
                    "C_to_M_cos": round(cm, 5),
                    "C_to_M_over_C_to_C": round(ratio_c_src, 5),
                    "M_to_M_cos": _st(mms),
                    "M_to_C_cos": _st(mcs),
                    "M_to_C_over_M_to_M": _st(r_m_src_list),
                    "wins_primary_MC_over_MM_gt_CM_over_CC": f"{wins_src}/{N_DRAWS_1D}",
                    "wins_primary_count": wins_src,
                    "M_to_C_over_C_to_C_target_norm": _st(r_m_tgt_list),
                    "C_to_M_over_M_to_M_target_norm": _st(r_c_tgt_list),
                    "wins_secondary_target_norm_count": wins_tgt,
                    "C_to_C_cka": round(cc_cka, 5),
                    "C_to_M_cka": round(cm_cka, 5),
                    "M_to_M_cka": _st(mms_cka),
                    "M_to_C_cka": _st(mcs_cka),
                    "wins_cka_primary_count": wins_cka_src,
                }
                pooled_draw_ratios.setdefault((sname, k_req), []).append((r_m_src_list, ratio_c_src))
            depth_res[sname] = s_out
            b64 = s_out["by_k"]["k64"]
            b128 = s_out["by_k"]["k128"]
            print(
                f"  [2 d{d} {sname:26s}] k64: M->M={b64['M_to_M_cos']['mean']:.3f} M->C={b64['M_to_C_cos']['mean']:.3f} ({b64['M_to_C_over_M_to_M']['mean']:.3f}) "
                f"vs C->C={b64['C_to_C_cos']:.3f} C->M={b64['C_to_M_cos']:.3f} ({b64['C_to_M_over_C_to_C']:.3f}) wins={b64['wins_primary_count']}/20 (tgt={b64['wins_secondary_target_norm_count']}/20) | "
                f"k128(eff {b128['k_eff_myth']}): wins={b128['wins_primary_count']}/20",
                flush=True,
            )
        item2_refit["by_depth"][str(d)] = depth_res
        print(f"    (d{d} refit elapsed {time.time()-td0:.1f}s)", flush=True)

    # Overall Item 2 ASYMMETRY_HOLDS verdicts (require >= 19/20 at BOTH sizes across 3-depth-averaged ratios & per depth!)
    verdicts_2 = {}
    for pair_lbl, sa, sb in [
        ("147_and_93_vs_code_posneg", "n147_vs_codeA_posneg294", "n93_vs_codeB_posneg186"),
        ("147_and_93_vs_code_posonly", "n147_vs_codeA_posonly147", "n93_vs_codeB_posonly93"),
        ("294_and_186_vs_code_posneg", "n294_vs_codeA_posneg294", "n186_vs_codeB_posneg186"),
    ]:
        vk = {}
        for k_req in (64, 128):
            ca_by_d = [item2_refit["by_depth"][str(d)][sa]["by_k"][f"k{k_req}"]["wins_primary_count"] for d in DEPTHS]
            cb_by_d = [item2_refit["by_depth"][str(d)][sb]["by_k"][f"k{k_req}"]["wins_primary_count"] for d in DEPTHS]
            # 3-depth mean per draw i
            pa = pooled_draw_ratios[(sa, k_req)]
            pb = pooled_draw_ratios[(sb, k_req)]
            wa_pool = sum(1 for i in range(N_DRAWS_1D) if np.mean([x[0][i] for x in pa]) > np.mean([x[1] for x in pa]))
            wb_pool = sum(1 for i in range(N_DRAWS_1D) if np.mean([x[0][i] for x in pb]) > np.mean([x[1] for x in pb]))
            holds_all_d = all(c >= 19 for c in ca_by_d) and all(c >= 19 for c in cb_by_d)
            holds_pool = (wa_pool >= 19) and (wb_pool >= 19)
            vk[f"k{k_req}"] = {
                "size_a_wins_by_d30_50_70": ca_by_d,
                "size_b_wins_by_d30_50_70": cb_by_d,
                "size_a_3depth_mean_wins": f"{wa_pool}/{N_DRAWS_1D}",
                "size_b_3depth_mean_wins": f"{wb_pool}/{N_DRAWS_1D}",
                "reading_all_depths": "ASYMMETRY_HOLDS" if holds_all_d else "ASYMMETRY_DOES_NOT_HOLD",
                "reading_3depth_pooled": "ASYMMETRY_HOLDS" if holds_pool else "ASYMMETRY_DOES_NOT_HOLD",
            }
        verdicts_2[pair_lbl] = vk
    item2_refit["verdicts"] = verdicts_2
    for z in swe_npzs.values():
        z.close()
    for z in sec_m4.values():
        z.close()

    # =========================================================================
    # SECTION 3: ITEM 4 PROSE (sec41 pts, d=30,50,70) — by band + k_shared + qwen3_06b_base
    # =========================================================================
    print("\n[3/3] PROSE: Item 4 by-band TCC (incl. qwen3_06b_base) & two-teacher-half k_shared (d=30,50,70) ...", flush=True)
    p_names = ["gemma4_31b_base", "olmo3_7b_base", "llama31_8b_base", "mistral7b_base", "qwen3_06b_base"]
    p_4 = ["gemma4_31b_base", "olmo3_7b_base", "llama31_8b_base", "mistral7b_base"]
    p_3 = ["olmo3_7b_base", "llama31_8b_base", "mistral7b_base"]
    p_npzs = {pm: np.load(sec41_dir / f"sec41_states_{pm}.npz", allow_pickle=False) for pm in p_names}
    ev_cnt_p = p_npzs[p_names[0]]["ev_cnt"].astype(np.int64)
    ev_offs_p = np.concatenate([[0], np.cumsum(ev_cnt_p)])

    item4_prose: dict[str, Any] = {"corpus": "sec41_states interior read points (3,598 train / 1,000 eval stories; 20,411 / 3,192 pts)", "by_depth": {}}
    for d in DEPTHS:
        td0 = time.time()
        X_tr_n, X_ev_n = {}, {}
        for pm in p_names:
            Htr = p_npzs[pm][f"tr_pts_{d}"].astype(np.float64)
            Hev = p_npzs[pm][f"ev_pts_{d}"].astype(np.float64)
            mu_p, _, V_p, _ = port_mod.svd_eig_full(Htr, top_k=256)
            X_tr_n[pm], _, _ = tcc_mod.center_and_unit_frob((Htr - mu_p) @ V_p[:, :256])
            X_ev_n[pm], _, _ = tcc_mod.center_and_unit_frob((Hev - mu_p) @ V_p[:, :256])
            del Htr, Hev
        gp = tcc_mod.precompute_gram_blocks(X_tr_n)
        b4, Y_j4_pca, _ = eval_bands_for_lineup(p_4, ["qwen3_06b_base"], X_tr_n, gp, X_ev_n, ev_offs_p, SEED_BASE + 50000 + d * 100)
        b3, _, _ = eval_bands_for_lineup(p_3, ["qwen3_06b_base"], X_tr_n, gp, X_ev_n, ev_offs_p, SEED_BASE + 60000 + d * 100)
        th4 = compute_two_half_agreement(Y_j4_pca, p_4, ev_offs_p, n_perms=N_NULL_PERMS, seed=SEED_BASE + 70000 + d * 77)
        item4_prose["by_depth"][str(d)] = {
            "matched_4_teachers_bands": b4,
            "matched_no_gemma_3_teachers_bands": b3,
            "two_teacher_half_agreement_4fam": th4,
        }
        qb = b4["extra_heldout"]["qwen3_06b_base"]["bands"]
        q3b = b3["extra_heldout"]["qwen3_06b_base"]["bands"]
        print(
            f"  [4-PROSE d{d}] k_shared: row_p99={th4['k_shared_contiguous_row_p99']} (tot={th4['total_dirs_above_row_p99']}), "
            f"pass_p99={th4['k_shared_contiguous_passage_p99']}, fwer={th4['k_shared_contiguous_row_fwer_p99']} | "
            f"q0.6B->4fam band ceil: 1-5={qb['1_5']['ceiling']} 6-20={qb['6_20']['ceiling']} 21-64={qb['21_64']['ceiling']} 65-256={qb['65_256']['ceiling']} | "
            f"q0.6B->noG3: 1-5={q3b['1_5']['ceiling']} 6-20={q3b['6_20']['ceiling']} 21-64={q3b['21_64']['ceiling']} 65-256={q3b['65_256']['ceiling']} ({time.time()-td0:.1f}s)",
            flush=True,
        )
        del X_tr_n, X_ev_n, gp
    for z in p_npzs.values():
        z.close()

    # Summary recommended k_shared for Item 5b (b_prime_mid: 6..k_shared)
    k_sh_code = {
        str(d): {
            "contiguous_row_p99": item4_code["by_depth"][str(d)]["two_teacher_half_agreement_4fam"]["k_shared_contiguous_row_p99"],
            "contiguous_all3_row_p99": item4_code["by_depth"][str(d)]["two_teacher_half_agreement_4fam"]["k_shared_contiguous_all3_splits_row_p99"],
            "contiguous_row_fwer_p99": item4_code["by_depth"][str(d)]["two_teacher_half_agreement_4fam"]["k_shared_contiguous_row_fwer_p99"],
            "contiguous_passage_p99": item4_code["by_depth"][str(d)]["two_teacher_half_agreement_4fam"]["k_shared_contiguous_passage_p99"],
            "leading_rbar_ge_050": item4_code["by_depth"][str(d)]["two_teacher_half_agreement_4fam"]["leading_k_rbar_ge_050"],
            "leading_rbar_ge_030": item4_code["by_depth"][str(d)]["two_teacher_half_agreement_4fam"]["leading_k_rbar_ge_030"],
        }
        for d in DEPTHS
    }

    rep = {
        "status": "OK",
        "authority_ref": "Author Reply 2026-12-06 ~08:05 PT, Items 1e (PORTRAIT open checks), 2 (matched-size frame refit), and 4 (by-band TEACHER COUNT CHECK + k_shared)",
        "zero_text_stored": True,
        "script_sha256": sha256_file(Path(__file__)),
        "mandatory_method_caveats": {
            "exact_identity_curve": tcc_mod.IDENTITY_STATEMENT,
            "shared_residue_cancellation": tcc_mod.SHARED_RESIDUE_STATEMENT,
            "loto_symmetry_note": (
                "Averaging a and b across all leave-one-teacher-out rotations over exchangeable teachers forces "
                "mean(a) ~= mean(b) and therefore 1 + mean(b)/mean(a) ~= 2.00; only individual held-out teacher "
                "deviations (outlier vs centroid) and external held-out models (qwen3_06b_base on sec41 prose "
                "and in Item 3b on code) avoid LOTO symmetry."
            ),
        },
        "item_1e_tail_variance_table": tail_var_table,
        "item_1e_heldout_1b": heldout_1b,
        "item_1e_reconcile_gemma31b_d30_pr": recon_1c,
        "item_2_matched_size_frame_refit": item2_refit,
        "item_4_code_bands_and_k_shared": item4_code,
        "item_4_prose_bands_and_k_shared": item4_prose,
        "k_shared_summary_for_item5b_b_prime_mid": k_sh_code,
        "elapsed_sec": round(time.time() - t0, 2),
    }
    sha = cu_mod.check_privacy_and_write(rep, out_p)
    print(f"\n[ITEMS_1E_2_4 DONE] elapsed={rep['elapsed_sec']:.1f}s | sha={sha[:12]} | k_shared_code={k_sh_code}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description="PORTRAIT Items 1e, 2 (matched-size refit), and 4 (bands + k_shared)")
    ap.add_argument("--mode", choices=("self_test", "run"), required=True)
    ap.add_argument("--frames-pack", default="/tmp/livesync_dreamer/data/live_sync_frames_pack.npz")
    ap.add_argument("--cache-dir", default="")
    ap.add_argument("--scaleup-dir", default="")
    ap.add_argument("--sec41-dir", default="")
    ap.add_argument("--pca-robustness-json", default="")
    ap.add_argument("--out-json", default="")
    args = ap.parse_args()
    if args.mode == "self_test":
        mode_self_test()
    else:
        mode_run(args)


if __name__ == "__main__":
    main()
