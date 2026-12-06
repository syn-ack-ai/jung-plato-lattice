#!/usr/bin/env python3
"""
Exploratory CPU Analysis — AUTHOR'S NOTE (2026-12-06 ~07:40 PT):
  1. TEACHER COUNT CHECK (CPU, existing arrays only, no downloads, no new forward passes)
     - PCA-256 space (code: Frame ii 4 base teachers; prose: sec41_states base models)
     - Center rows & scale to unit Frobenius norm
     - Fit orthogonal rotations ONCE on train passages (teachers by GPA; held-out model by
       orthogonal Procrustes to the all-teacher consensus)
     - On test passages compute D_ij = ||Y_i - Y_j||_F^2
         b = 0.5 * mean_{i<j in T} D_ij
         a = (mean_{i in T} D_{h,i}) - b
         ceiling = 1 + b / a
     - Passage-bootstrap intervals (2,000 draws; reports both 95% and 97.5% intervals),
       full D_ij matrices, and Gemma-4-31B-removed ablations.
     - Holds out each teacher in turn AND Qwen3-0.6B-Base where states on the same rows
       are already saved (sec41 prose; explicitly records absence on Frame ii code rows).
     - Readings (descriptive): MORE_TEACHERS_CAN_HELP (>=1.5), ONE_TEACHER_ENOUGH (<=1.15),
       else IN_BETWEEN (or UNDEFINED_NONPOS_A if a <= 0).
     - Explicitly states & asserts:
         (i) The error-against-teacher-count curve E_K = a + b/K is an exact algebraic identity
             and is NOT independent evidence.
         (ii) Any residue shared by every model cancels identically out of D_ij, D_{h,i}, and a - b.
  2. PORTRAIT 1d MATCHED-SIZE COMPANION (20 random 480-row draws, mean & [min, max] range)
     - Compares swesmith240 code (N=480, last-pooled & mean-pooled) with 20 random 480-row draws
       of sec41 prose (tr_story, tr_pts, tr_word_mean) and live_sync code z256 (train_pts).
  3. EXISTING STEP B LOG RE-READ (per-step loss & wall-clock audit ahead of CODE-AWARE SHAPE).

Zero prompt/completion text is stored in any output JSON.
"""
from __future__ import annotations

import argparse
import hashlib
import itertools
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
import run_exploratory_qwen06b_cool_uncool as cu_mod  # noqa: E402

SEED_BOOT = 20261242
N_BOOT = 2000
N_DRAWS_480 = 20
DRAW_SIZE = 480
GPA_ROUNDS = 40
CODE_DEPTHS = (30, 50, 70)
PROSE_DEPTHS_PTS = (15, 30, 50, 70, 85, 90)
PROSE_DEPTHS_STORY = (30, 50, 70)
MATCHED4 = ("llama31_8b_base", "mistral7b_base", "olmo3_7b_base", "gemma4_e4b_base")

IDENTITY_STATEMENT = (
    "The error-against-teacher-count curve (mean squared distance from the held-out model to the "
    "average of K teachers = a + b / K over all C(M, K) teacher subsets) is an exact algebraic "
    "identity implied by the pairwise squared distances D_ij and is NOT independent evidence."
)
SHARED_RESIDUE_STATEMENT = (
    "Any common residue/bias shared by every model (Y_m -> Y_m + r for all m in T U {h}) cancels "
    "identically out of every pairwise distance D_ij, D_{h,i}, b, a, and a - b."
)


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def decide_ceiling_reading(ceiling: float | None, a_val: float) -> str:
    if a_val <= 0.0 or ceiling is None or not math.isfinite(ceiling):
        return "UNDEFINED_NONPOS_A"
    if ceiling >= 1.5:
        return "MORE_TEACHERS_CAN_HELP"
    if ceiling <= 1.15:
        return "ONE_TEACHER_ENOUGH"
    return "IN_BETWEEN"


def ortho_procrustes(cross_cov: np.ndarray) -> np.ndarray:
    """Return R in O(d) maximizing tr(R^T cross_cov), i.e., min_R ||X R - C||_F^2 where cross_cov = X^T C."""
    U, _, Vt = np.linalg.svd(cross_cov, full_matrices=False)
    return U @ Vt


def center_and_unit_frob(X: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    Xf = X.astype(np.float64, copy=False)
    mu = Xf.mean(axis=0, keepdims=True)
    Xc = Xf - mu
    frob = float(np.linalg.norm(Xc, ord="fro"))
    if frob < 1e-30:
        raise ValueError("Degenerate zero-Frobenius matrix")
    return Xc / frob, mu, frob


def precompute_gram_blocks(X_tr_norm: dict[str, np.ndarray]) -> dict[tuple[str, str], np.ndarray]:
    names = list(X_tr_norm.keys())
    G: dict[tuple[str, str], np.ndarray] = {}
    for i, ni in enumerate(names):
        Xi = X_tr_norm[ni]
        G[(ni, ni)] = Xi.T @ Xi
        for j in range(i + 1, len(names)):
            nj = names[j]
            gij = Xi.T @ X_tr_norm[nj]
            G[(ni, nj)] = gij
            G[(nj, ni)] = gij.T
    return G


def fit_gpa_from_grams(
    teachers: list[str],
    grams: dict[tuple[str, str], np.ndarray],
    n_rounds: int = GPA_ROUNDS,
    tol: float = 1e-11,
) -> tuple[dict[str, np.ndarray], float]:
    """Exact orthogonal GPA using precomputed d x d cross-Gram blocks G[(i,j)] = X_i^T X_j."""
    d = grams[(teachers[0], teachers[0])].shape[0]
    M = len(teachers)
    R = {t: np.eye(d, dtype=np.float64) for t in teachers}
    # Initialize round 1 against teachers[0] (matches standard reference init)
    for t in teachers[1:]:
        R[t] = ortho_procrustes(grams[(t, teachers[0])])
    max_delta = 0.0
    for _ in range(n_rounds):
        R_new: dict[str, np.ndarray] = {}
        max_delta = 0.0
        # Consensus cross-cov X_t^T C = (1/M) sum_j G[(t, j)] @ R[j]
        for t in teachers:
            cc = np.zeros((d, d), dtype=np.float64)
            for j in teachers:
                cc += grams[(t, j)] @ R[j]
            cc /= float(M)
            rn = ortho_procrustes(cc)
            diff = float(np.linalg.norm(rn - R[t], ord="fro"))
            if diff > max_delta:
                max_delta = diff
            R_new[t] = rn
        R = R_new
        if max_delta < tol:
            break
    # Verify orthogonality
    eye_d = np.eye(d, dtype=np.float64)
    for t in teachers:
        err = float(np.linalg.norm(R[t].T @ R[t] - eye_d, ord="fro"))
        assert err < 1e-9, f"Non-orthogonal GPA rotation for {t}: {err}"
    return R, max_delta


def fit_heldout_rotation_from_grams(
    heldout: str,
    teachers: list[str],
    R_t: dict[str, np.ndarray],
    grams: dict[tuple[str, str], np.ndarray],
) -> np.ndarray:
    d = grams[(heldout, heldout)].shape[0]
    cc = np.zeros((d, d), dtype=np.float64)
    for t in teachers:
        cc += grams[(heldout, t)] @ R_t[t]
    cc /= float(len(teachers))
    Rh = ortho_procrustes(cc)
    err = float(np.linalg.norm(Rh.T @ Rh - np.eye(d, dtype=np.float64), ord="fro"))
    assert err < 1e-9, f"Non-orthogonal held-out Procrustes rotation for {heldout}: {err}"
    return Rh


def _ci_summary(vals: np.ndarray) -> dict[str, Any]:
    finite = vals[np.isfinite(vals)]
    if len(finite) == 0:
        return {"n_finite": 0, "ci95": [None, None], "ci975": [None, None], "boot_sd": None}
    q = np.percentile(finite, [1.25, 2.5, 97.5, 98.75])
    return {
        "n_finite": int(len(finite)),
        "ci95": [round(float(q[1]), 6), round(float(q[2]), 6)],
        "ci975": [round(float(q[0]), 6), round(float(q[3]), 6)],
        "boot_sd": round(float(finite.std(ddof=1)), 6),
    }


def eval_decomposition_and_bootstrap(
    teachers: list[str],
    heldout: str,
    Y_ev: dict[str, np.ndarray],
    passage_offsets: np.ndarray,
    n_boot: int = N_BOOT,
    seed: int = SEED_BOOT,
    verify_subset_identity: bool = True,
) -> dict[str, Any]:
    """Compute full D_ij, a, b, a-b, ceiling, algebraic identity audit, and passage bootstrap."""
    models = list(teachers) + [heldout]
    K = len(models)
    M = len(teachers)
    assert M >= 2
    n_pass = len(passage_offsets) - 1
    assert passage_offsets[0] == 0 and passage_offsets[-1] == Y_ev[models[0]].shape[0]

    # Precompute per-passage pairwise squared distances P[p, i, j]
    # Note: for n_pts rows, use np.add.reduceat over passage_offsets[:-1] (super fast!)
    nonempty = np.diff(passage_offsets) > 0
    assert bool(np.all(nonempty)), "Passage offsets contain empty passage"
    starts = passage_offsets[:-1]

    P = np.zeros((n_pass, K, K), dtype=np.float64)
    for i in range(K):
        Yi = Y_ev[models[i]]
        for j in range(i + 1, K):
            diff_sq = np.sum((Yi - Y_ev[models[j]]) ** 2, axis=1)
            ps = np.add.reduceat(diff_sq, starts)
            P[:, i, j] = ps
            P[:, j, i] = ps

    D = P.sum(axis=0)
    # Pair indices among teachers (0..M-1)
    ti_idx, tj_idx = np.triu_indices(M, k=1)
    h_idx = M

    b_val = float(0.5 * np.mean(D[ti_idx, tj_idx]))
    d_h_mean = float(np.mean(D[h_idx, :M]))
    a_val = float(d_h_mean - b_val)
    amb_val = float(a_val - b_val)
    ceil_val = float(1.0 + b_val / a_val) if a_val > 0.0 else None

    # Verify exact algebraic identity E_k = a + b/k over all C(M, k) subsets!
    max_id_err = 0.0
    subset_curve = {}
    if verify_subset_identity:
        Yh = Y_ev[heldout]
        Yt = [Y_ev[t] for t in teachers]
        for k_sub in range(1, M + 1):
            errs = []
            for comb in itertools.combinations(range(M), k_sub):
                avg_y = sum(Yt[c] for c in comb) / float(k_sub)
                errs.append(float(np.sum((Yh - avg_y) ** 2)))
            obs_ek = float(np.mean(errs))
            id_ek = a_val + b_val / float(k_sub)
            max_id_err = max(max_id_err, abs(obs_ek - id_ek))
            subset_curve[str(k_sub)] = {
                "mean_err_sq": round(obs_ek, 6),
                "identity_a_plus_b_over_k": round(id_ek, 6),
            }
        assert max_id_err < 1e-10, f"Algebraic identity check failed: max_err={max_id_err}"

    # Vectorized passage-level bootstrap (n_boot draws of n_pass passages with replacement)
    # Extract the two linear per-passage vectors: p_b[p] and p_dh[p]
    p_b = 0.5 * np.mean(P[:, ti_idx, tj_idx], axis=1)  # sum = b_val
    p_dh = np.mean(P[:, h_idx, :M], axis=1)            # sum = d_h_mean
    p_a = p_dh - p_b                                   # sum = a_val

    rng = np.random.default_rng(seed)
    b_boot = np.empty(n_boot, dtype=np.float64)
    a_boot = np.empty(n_boot, dtype=np.float64)
    chunk = 500
    for s0 in range(0, n_boot, chunk):
        s1 = min(n_boot, s0 + chunk)
        w = rng.multinomial(n_pass, np.full(n_pass, 1.0 / n_pass), size=(s1 - s0)).astype(np.float64)
        b_boot[s0:s1] = w @ p_b
        a_boot[s0:s1] = w @ p_a

    amb_boot = a_boot - b_boot
    pos_mask = a_boot > 0.0
    ceil_boot = np.where(pos_mask, 1.0 + b_boot / np.where(pos_mask, a_boot, 1.0), np.nan)
    n_nonpos_a = int(np.sum(~pos_mask))

    d_table = {
        models[i]: {models[j]: round(float(D[i, j]), 6) for j in range(K)}
        for i in range(K)
    }

    return {
        "heldout": heldout,
        "teachers": list(teachers),
        "n_teachers": M,
        "n_test_passages": int(n_pass),
        "n_test_rows": int(Y_ev[heldout].shape[0]),
        "b": round(b_val, 6),
        "b_boot": _ci_summary(b_boot),
        "mean_D_heldout_to_teachers": round(d_h_mean, 6),
        "a": round(a_val, 6),
        "a_boot": _ci_summary(a_boot),
        "a_minus_b": round(amb_val, 6),
        "a_minus_b_boot": _ci_summary(amb_boot),
        "ceiling": round(ceil_val, 5) if ceil_val is not None else None,
        "ceiling_boot": _ci_summary(ceil_boot),
        "boot_n_nonpos_a": n_nonpos_a,
        "reading": decide_ceiling_reading(ceil_val, a_val),
        "exact_identity_max_abs_err": float(f"{max_id_err:.3e}"),
        "exact_identity_subset_curve_NOT_evidence": subset_curve,
        "D_ij": d_table,
    }


def eval_lineup_block(
    teacher_pool: list[str],
    extra_heldouts: list[str],
    X_tr_norm: dict[str, np.ndarray],
    grams_tr: dict[tuple[str, str], np.ndarray],
    tr_stats: dict[str, tuple[np.ndarray, float, int]],
    Z_ev_raw: dict[str, np.ndarray],
    X_ev_norm: dict[str, np.ndarray],
    ev_offsets: np.ndarray,
    boot_seed_base: int,
) -> dict[str, Any]:
    """Run all leave-one-teacher-out rotations + extra held-out models (e.g., qwen3_06b_base) + joint teacher D_ij."""
    out: dict[str, Any] = {
        "teacher_pool": list(teacher_pool),
        "leave_one_teacher_out": {},
        "extra_heldout": {},
    }
    # Joint GPA across the full teacher pool (for clean single D_ij reference table)
    if len(teacher_pool) >= 2:
        R_all, gpa_delta = fit_gpa_from_grams(teacher_pool, grams_tr)
        Y_all = {t: X_ev_norm[t] @ R_all[t] for t in teacher_pool}
        joint_D = {
            ti: {tj: round(float(np.sum((Y_all[ti] - Y_all[tj]) ** 2)), 6) for tj in teacher_pool}
            for ti in teacher_pool
        }
        out["joint_teacher_pool_gpa_delta"] = float(f"{gpa_delta:.3e}")
        out["joint_teacher_pool_D_ij"] = joint_D

    # LOTO over teacher_pool (requires len(teacher_pool) >= 3 so remaining |T| >= 2)
    loto_ceils, loto_a, loto_b = [], [], []
    if len(teacher_pool) >= 3:
        for idx, h in enumerate(teacher_pool):
            ts = [t for t in teacher_pool if t != h]
            R_t, gpa_d = fit_gpa_from_grams(ts, grams_tr)
            R_h = fit_heldout_rotation_from_grams(h, ts, R_t, grams_tr)
            Y_ev = {t: X_ev_norm[t] @ R_t[t] for t in ts}
            Y_ev[h] = X_ev_norm[h] @ R_h
            res = eval_decomposition_and_bootstrap(
                ts, h, Y_ev, ev_offsets, n_boot=N_BOOT, seed=boot_seed_base + idx * 17
            )
            # Sensitivity: center & scale test rows strictly with train stats (mu_tr, frob_tr * sqrt(N_ev/N_tr))
            Y_ev_trs = {}
            for m, Rm in list(R_t.items()) + [(h, R_h)]:
                mu_tr, frob_tr, n_tr = tr_stats[m]
                scale = frob_tr * math.sqrt(Z_ev_raw[m].shape[0] / float(n_tr))
                Y_ev_trs[m] = ((Z_ev_raw[m].astype(np.float64) - mu_tr) / scale) @ Rm
            ti_i, tj_i = np.triu_indices(len(ts), k=1)
            D_s = np.zeros((len(ts) + 1, len(ts) + 1), dtype=np.float64)
            ms = ts + [h]
            for i in range(len(ms)):
                for j in range(i + 1, len(ms)):
                    v = float(np.sum((Y_ev_trs[ms[i]] - Y_ev_trs[ms[j]]) ** 2))
                    D_s[i, j] = D_s[j, i] = v
            bs = float(0.5 * np.mean(D_s[ti_i, tj_i]))
            as_ = float(np.mean(D_s[len(ts), : len(ts)]) - bs)
            res["train_scaled_sensitivity"] = {
                "a": round(as_, 6),
                "b": round(bs, 6),
                "a_minus_b": round(as_ - bs, 6),
                "ceiling": round(1.0 + bs / as_, 5) if as_ > 0 else None,
                "reading": decide_ceiling_reading((1.0 + bs / as_) if as_ > 0 else None, as_),
            }
            res["gpa_last_delta"] = float(f"{gpa_d:.3e}")
            out["leave_one_teacher_out"][h] = res
            loto_a.append(res["a"])
            loto_b.append(res["b"])
            if res["ceiling"] is not None:
                loto_ceils.append(res["ceiling"])

    if loto_a:
        ma = float(np.mean(loto_a))
        mb = float(np.mean(loto_b))
        c_ratio = float(1.0 + mb / ma) if ma > 0 else None
        out["loto_summary"] = {
            "mean_a": round(ma, 6),
            "mean_b": round(mb, 6),
            "mean_a_minus_b": round(ma - mb, 6),
            "mean_of_ceilings": round(float(np.mean(loto_ceils)), 5) if len(loto_ceils) == len(loto_a) else None,
            "ceiling_from_mean_a_b": round(c_ratio, 5) if c_ratio is not None else None,
            "reading_from_mean_a_b": decide_ceiling_reading(c_ratio, ma),
        }

    # Extra held-out models (e.g., qwen3_06b_base against ALL teachers in teacher_pool)
    if extra_heldouts and len(teacher_pool) >= 2:
        R_t, gpa_d = fit_gpa_from_grams(teacher_pool, grams_tr)
        for eidx, h in enumerate(extra_heldouts):
            R_h = fit_heldout_rotation_from_grams(h, teacher_pool, R_t, grams_tr)
            Y_ev = {t: X_ev_norm[t] @ R_t[t] for t in teacher_pool}
            Y_ev[h] = X_ev_norm[h] @ R_h
            res = eval_decomposition_and_bootstrap(
                teacher_pool, h, Y_ev, ev_offsets, n_boot=N_BOOT, seed=boot_seed_base + 500 + eidx * 17
            )
            Y_ev_trs = {}
            for m, Rm in list(R_t.items()) + [(h, R_h)]:
                mu_tr, frob_tr, n_tr = tr_stats[m]
                scale = frob_tr * math.sqrt(Z_ev_raw[m].shape[0] / float(n_tr))
                Y_ev_trs[m] = ((Z_ev_raw[m].astype(np.float64) - mu_tr) / scale) @ Rm
            ti_i, tj_i = np.triu_indices(len(teacher_pool), k=1)
            ms = list(teacher_pool) + [h]
            D_s = np.zeros((len(ms), len(ms)), dtype=np.float64)
            for i in range(len(ms)):
                for j in range(i + 1, len(ms)):
                    v = float(np.sum((Y_ev_trs[ms[i]] - Y_ev_trs[ms[j]]) ** 2))
                    D_s[i, j] = D_s[j, i] = v
            bs = float(0.5 * np.mean(D_s[ti_i, tj_i]))
            as_ = float(np.mean(D_s[len(teacher_pool), : len(teacher_pool)]) - bs)
            res["train_scaled_sensitivity"] = {
                "a": round(as_, 6),
                "b": round(bs, 6),
                "a_minus_b": round(as_ - bs, 6),
                "ceiling": round(1.0 + bs / as_, 5) if as_ > 0 else None,
                "reading": decide_ceiling_reading((1.0 + bs / as_) if as_ > 0 else None, as_),
            }
            res["gpa_last_delta"] = float(f"{gpa_d:.3e}")
            out["extra_heldout"][h] = res
    return out


def pr_stats_exact_from_rows(X: np.ndarray, top_k: int = 256) -> dict[str, float]:
    """Exact PR_full, PR_top_k, PC1/top5/top10 shares for matrix X [n, d] (fast dual when n <= d)."""
    Xf = X.astype(np.float64, copy=False)
    n, d = Xf.shape
    Xc = Xf - Xf.mean(axis=0, keepdims=True)
    if n <= d:
        M = Xc @ Xc.T
    else:
        M = Xc.T @ Xc
    M = 0.5 * (M + M.T)
    tr1 = float(np.trace(M))
    tr2 = float(np.sum(M * M))
    pr_full = (tr1 ** 2) / max(1e-30, tr2)
    m_sz = M.shape[0]
    k = min(top_k, m_sz)
    ev = sp_eigh(M, eigvals_only=True, subset_by_index=[m_sz - k, m_sz - 1], driver="evr", check_finite=False)
    ev = np.maximum(ev[::-1], 0.0)
    s_k = float(ev.sum())
    pr_k = (s_k ** 2) / max(1e-30, float(np.sum(ev ** 2)))
    return {
        "pr_full": float(pr_full),
        "pr_256": float(pr_k),
        "pc1_full": float(ev[0] / max(1e-30, tr1)),
        "top5_full": float(ev[:5].sum() / max(1e-30, tr1)),
        "top10_full": float(ev[:10].sum() / max(1e-30, tr1)),
        "pc1_256": float(ev[0] / max(1e-30, s_k)),
        "top5_256": float(ev[:5].sum() / max(1e-30, s_k)),
        "top10_256": float(ev[:10].sum() / max(1e-30, s_k)),
        "top256_frac_of_full": float(s_k / max(1e-30, tr1)),
    }


def summarize_480_draws(
    X: np.ndarray, n_draws: int = N_DRAWS_480, draw_size: int = DRAW_SIZE, seed: int = SEED_BOOT
) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    n = X.shape[0]
    assert n >= draw_size, f"Need at least {draw_size} rows, got {n}"
    recs = []
    for _ in range(n_draws):
        idx = rng.choice(n, size=draw_size, replace=False)
        recs.append(pr_stats_exact_from_rows(X[idx], top_k=256))
    keys = ("pr_full", "pr_256", "pc1_full", "top5_full", "top10_full", "pc1_256", "top5_256", "top10_256", "top256_frac_of_full")
    summ: dict[str, Any] = {"n_pool_rows": int(n), "draw_size": int(draw_size), "n_draws": int(n_draws)}
    for k in keys:
        arr = np.array([r[k] for r in recs], dtype=np.float64)
        summ[k] = {
            "mean": round(float(arr.mean()), 4),
            "min": round(float(arr.min()), 4),
            "max": round(float(arr.max()), 4),
            "std": round(float(arr.std(ddof=1)), 4),
        }
    return summ


def reread_step_b_logs(report_json: Path, placebo_logs: list[Path]) -> dict[str, Any]:
    out: dict[str, Any] = {
        "has_per_100_step_heldout_loss": False,
        "note": (
            "Existing Step B report JSONs record single-minibatch training loss_history at steps "
            "{1, 400, 800, 1200, 1600, 2000} (no per-step held-out vault loss) plus total "
            "train_elapsed_sec and step-2000 fresh_code_vault_nll. Per-100-step held-out code loss "
            "with wall-clock (including shape loss time) will be logged live in CODE-AWARE SHAPE."
        ),
        "arms": {},
        "placebo_log_wall_sec": [],
    }
    if report_json.exists():
        d = json.loads(report_json.read_text())
        pr = d.get("per_run_records", {})
        a_times = []
        if "a" in pr:
            a_times = [float(r.get("train_elapsed_sec", 0.0)) for r in pr["a"] if r.get("train_elapsed_sec")]
        a_mean_t = float(np.mean(a_times)) if a_times else None
        for arm, runs in pr.items():
            t_list = [float(r["train_elapsed_sec"]) for r in runs if "train_elapsed_sec" in r]
            v_list = [float(r["fresh_code_vault_nll"]) for r in runs if "fresh_code_vault_nll" in r]
            he_list = [float(r["code_exec"]["humaneval"]["pass_at_1"]) for r in runs if "code_exec" in r and "humaneval" in r["code_exec"]]
            mb_list = [float(r["code_exec"]["mbpp_sanitized"]["pass_at_1"]) for r in runs if "code_exec" in r and "mbpp_sanitized" in r["code_exec"]]
            by_step: dict[int, list[float]] = {}
            by_step_sh: dict[int, list[float]] = {}
            for r in runs:
                for pt in r.get("loss_history", []):
                    st = int(pt["step"])
                    by_step.setdefault(st, []).append(float(pt["ce"]))
                    by_step_sh.setdefault(st, []).append(float(pt.get("shape", 0.0)))
            mt = float(np.mean(t_list)) if t_list else None
            out["arms"][arm] = {
                "n_seeds": len(runs),
                "mean_train_elapsed_sec": round(mt, 1) if mt is not None else None,
                "train_time_ratio_vs_a": round(mt / a_mean_t, 4) if (mt is not None and a_mean_t) else None,
                "mean_final_vault_nll": round(float(np.mean(v_list)), 5) if v_list else None,
                "mean_humaneval": round(float(np.mean(he_list)), 4) if he_list else None,
                "mean_mbpp": round(float(np.mean(mb_list)), 4) if mb_list else None,
                "mean_train_batch_ce_by_step": {str(st): round(float(np.mean(vs)), 4) for st, vs in sorted(by_step.items())},
                "mean_train_batch_shape_by_step": {str(st): round(float(np.mean(vs)), 4) for st, vs in sorted(by_step_sh.items())},
            }
    for lp in placebo_logs:
        if lp.exists():
            for line in lp.read_text().splitlines():
                if "[DONE " in line and "wall=" in line:
                    # Extract purely numeric arm/seed/vault/wall summary (zero text)
                    toks = line.strip()
                    head = toks.split("]")[0].replace("[DONE ", "").strip()
                    wall_s = toks.split("wall=")[1].split("s")[0]
                    vault_s = toks.split("vault=")[1].split(" ")[0]
                    out["placebo_log_wall_sec"].append({
                        "log_file": lp.name,
                        "arm_seed": head,
                        "vault_nll": float(vault_s),
                        "wall_sec": float(wall_s),
                    })
    return out


def mode_self_test() -> None:
    t0 = time.time()
    rng = np.random.default_rng(12345)
    n_tr, n_ev, d = 600, 200, 16
    # 1. Verify Gram GPA matches naive full-matrix GPA identically (<1e-12)
    U_base = rng.normal(size=(n_tr, d))
    X_tr = {}
    for m in ("t0", "t1", "t2", "t3", "h"):
        Q, _ = np.linalg.qr(rng.normal(size=(d, d)))
        noise = 0.25 * rng.normal(size=(n_tr, d))
        Xm, _, _ = center_and_unit_frob((U_base + noise) @ Q)
        X_tr[m] = Xm
    ts = ["t0", "t1", "t2", "t3"]
    G = precompute_gram_blocks(X_tr)
    R_gram, _ = fit_gpa_from_grams(ts, G, n_rounds=25, tol=0.0)
    # Naive GPA
    R_naive = {t: np.eye(d) for t in ts}
    for t in ts[1:]:
        R_naive[t] = ortho_procrustes(X_tr[t].T @ X_tr[ts[0]])
    for _ in range(25):
        C = sum(X_tr[t] @ R_naive[t] for t in ts) / len(ts)
        R_naive = {t: ortho_procrustes(X_tr[t].T @ C) for t in ts}
    max_gpa_diff = max(float(np.linalg.norm(R_gram[t] - R_naive[t], ord="fro")) for t in ts)
    assert max_gpa_diff < 1e-12, f"Gram GPA mismatch: {max_gpa_diff}"

    # 2. Verify exact algebraic identity E_k = a + b/k and shared-residue cancellation!
    U_ev = rng.normal(size=(n_ev, d))
    sig_t, sig_h = 0.4, 0.6
    Y_ev = {}
    for m in ts:
        Y_ev[m] = U_ev + sig_t * rng.normal(size=(n_ev, d))
    Y_ev["h"] = U_ev + sig_h * rng.normal(size=(n_ev, d))
    offs = np.arange(0, n_ev + 1, 10, dtype=np.int64)
    r1 = eval_decomposition_and_bootstrap(ts, "h", Y_ev, offs, n_boot=200, seed=7)
    assert r1["exact_identity_max_abs_err"] < 1e-11
    # Add arbitrary common residue r to every model -> D_ij, a, b, a-b, ceiling must be identical!
    shared_r = 5.0 * rng.normal(size=(n_ev, d))
    Y_shift = {k: v + shared_r for k, v in Y_ev.items()}
    r2 = eval_decomposition_and_bootstrap(ts, "h", Y_shift, offs, n_boot=200, seed=7)
    for fld in ("a", "b", "a_minus_b", "ceiling"):
        assert abs(r1[fld] - r2[fld]) < 1e-9, f"Shared residue did not cancel for {fld}: {r1[fld]} vs {r2[fld]}"

    # 3. Verify synthetic recovery of theoretical ceiling = 1 + sig_t^2 / sig_h^2 (large N)
    n_big = 20000
    Ub = rng.normal(size=(n_big, 8))
    Yb = {t: Ub + 0.5 * rng.normal(size=(n_big, 8)) for t in ts}
    Yb["h"] = Ub + 0.5 * rng.normal(size=(n_big, 8))  # sig_t == sig_h -> theoretical ceiling = 2.0
    rb = eval_decomposition_and_bootstrap(ts, "h", Yb, np.arange(0, n_big + 1, 100, dtype=np.int64), n_boot=100, seed=9)
    assert abs(rb["ceiling"] - 2.0) < 0.05, f"Synthetic ceiling recovery off: {rb['ceiling']}"

    # 4. Verify reading thresholds
    assert decide_ceiling_reading(1.50, 0.2) == "MORE_TEACHERS_CAN_HELP"
    assert decide_ceiling_reading(1.49, 0.2) == "IN_BETWEEN"
    assert decide_ceiling_reading(1.16, 0.2) == "IN_BETWEEN"
    assert decide_ceiling_reading(1.15, 0.2) == "ONE_TEACHER_ENOUGH"
    assert decide_ceiling_reading(None, -0.01) == "UNDEFINED_NONPOS_A"

    # 5. Verify dual vs primal pr_stats_exact_from_rows
    X_tall = rng.normal(size=(60, 120))
    s_dual = pr_stats_exact_from_rows(X_tall, top_k=32)
    Xc = X_tall - X_tall.mean(axis=0, keepdims=True)
    ev_svd = np.linalg.svd(Xc, compute_uv=False) ** 2
    pr_ref = (ev_svd.sum() ** 2) / np.sum(ev_svd ** 2)
    assert abs(s_dual["pr_full"] - pr_ref) < 1e-10

    print(json.dumps({
        "status": "SELF_TEST_PASS",
        "max_gpa_diff": float(f"{max_gpa_diff:.3e}"),
        "max_identity_err": r1["exact_identity_max_abs_err"],
        "shared_residue_diff": abs(r1["ceiling"] - r2["ceiling"]),
        "synthetic_ceil_target2": rb["ceiling"],
        "script_sha256": sha256_file(Path(__file__)),
        "elapsed_sec": round(time.time() - t0, 3),
    }))


def mode_run(args: argparse.Namespace) -> None:
    t0 = time.time()
    pack_p = Path(args.frames_pack)
    cdir = Path(args.cache_dir)
    sdir = Path(args.scaleup_dir)
    sec41_dir = Path(args.sec41_dir)
    out_p = Path(args.out_json)

    file_inv: dict[str, dict[str, Any]] = {}

    def _inv(tag: str, p: Path) -> None:
        assert p.exists(), f"Missing required file: {p}"
        file_inv[tag] = {"filename": p.name, "bytes": int(p.stat().st_size)}

    _inv("live_sync_frames_pack", pack_p)
    t_paths_code = {
        "gemma4_31b": sdir / "out_big_bf16" / "pca256_gemma4_31b_bf16.npz",
        "olmo3_32b": cdir / "pca256_olmo3_32b_bf16.npz",
        "llama31_8b": sdir / "cache_bf16_2fam" / "pca256_llama31_8b_bf16.npz",
        "mistral7b": sdir / "cache_bf16_2fam" / "pca256_mistral7b_bf16.npz",
    }
    for k, p in t_paths_code.items():
        _inv(f"code_pca256_{k}", p)

    # =========================================================================
    # PART 1A: TEACHER COUNT CHECK — CODE (Frame ii rows, PCA-256, d=30,50,70)
    # =========================================================================
    print("[1/3] TEACHER COUNT CHECK — CODE (live_sync Frame ii rows, PCA-256) ...", flush=True)
    pack = np.load(pack_p, allow_pickle=False)
    kept_rows = pack["kept_orig_rows"].astype(np.int64)
    train_local = pack["train_local"].astype(np.int64)
    eval_local = pack["eval_local"].astype(np.int64)
    pts_off = pack["pts_off"].astype(np.int64)
    n_pts = int(pack["pts_flat"].shape[0])

    # Build contiguous index arrays for train passages and eval passages (preserving passage order!)
    tr_chunks = [np.arange(pts_off[r], pts_off[r + 1], dtype=np.int64) for r in train_local.tolist()]
    tr_idx = np.concatenate(tr_chunks)
    ev_chunks = [np.arange(pts_off[r], pts_off[r + 1], dtype=np.int64) for r in eval_local.tolist()]
    ev_idx = np.concatenate(ev_chunks)
    ev_cnts = np.array([len(c) for c in ev_chunks], dtype=np.int64)
    ev_offs_code = np.concatenate([[0], np.cumsum(ev_cnts)])
    print(f"  code passages: train={len(train_local)} ({len(tr_idx)} pts), eval={len(eval_local)} ({len(ev_idx)} pts)", flush=True)

    code_teachers_4 = ["gemma4_31b", "olmo3_32b", "llama31_8b", "mistral7b"]
    code_teachers_3 = ["olmo3_32b", "llama31_8b", "mistral7b"]
    t_npzs_code = {k: np.load(p, allow_pickle=False) for k, p in t_paths_code.items()}

    code_tcc: dict[str, Any] = {
        "n_train_passages": int(len(train_local)),
        "n_train_rows": int(len(tr_idx)),
        "n_test_passages": int(len(eval_local)),
        "n_test_rows": int(len(ev_idx)),
        "qwen3_06b_base_available_on_same_rows": False,
        "qwen3_06b_base_note": (
            "No saved Qwen3-0.6B-Base hidden-state array exists on the 45,807 live_sync Frame (ii) "
            "code rows (only the step-0 bridge projection matrices exist). Per ~07:40 PT "
            "('if its states on the same rows are already saved; no new forward passes'), "
            "Qwen3-0.6B-Base is evaluated on sec41 prose below where its states ARE saved."
        ),
        "by_depth": {},
    }
    code_480_draws: dict[str, Any] = {}

    for d in CODE_DEPTHS:
        td0 = time.time()
        X_tr_norm, Z_ev_raw, X_ev_norm, tr_stats = {}, {}, {}, {}
        code_480_draws[str(d)] = {}
        for tn in code_teachers_4:
            Z_all = port_mod.slice_teacher_z_compact(t_npzs_code[tn], d, kept_rows, pts_off, n_pts)
            Ztr = Z_all[tr_idx]
            Zev = Z_all[ev_idx]
            Xtr_n, mu_tr, frob_tr = center_and_unit_frob(Ztr)
            Xev_n, _, _ = center_and_unit_frob(Zev)
            X_tr_norm[tn] = Xtr_n
            Z_ev_raw[tn] = Zev.astype(np.float64)
            X_ev_norm[tn] = Xev_n
            tr_stats[tn] = (mu_tr, frob_tr, int(Ztr.shape[0]))
            # Matched 480-row draw companion on live_sync z256 train_pts
            code_480_draws[str(d)][tn] = summarize_480_draws(
                Ztr, n_draws=N_DRAWS_480, draw_size=DRAW_SIZE, seed=SEED_BOOT + d * 100 + code_teachers_4.index(tn)
            )
            del Z_all, Ztr, Zev
        # Also Frame (ii) consensus 480-row draws
        F2_tr = pack[f"frame2_rms_{d}"][tr_idx]
        code_480_draws[str(d)]["frame_ii_4fam_consensus"] = summarize_480_draws(
            F2_tr, n_draws=N_DRAWS_480, draw_size=DRAW_SIZE, seed=SEED_BOOT + d * 100 + 99
        )
        del F2_tr

        grams = precompute_gram_blocks(X_tr_norm)
        b4 = eval_lineup_block(code_teachers_4, [], X_tr_norm, grams, tr_stats, Z_ev_raw, X_ev_norm, ev_offs_code, SEED_BOOT + d * 1000)
        b3 = eval_lineup_block(code_teachers_3, [], X_tr_norm, grams, tr_stats, Z_ev_raw, X_ev_norm, ev_offs_code, SEED_BOOT + d * 1000 + 200)
        code_tcc["by_depth"][str(d)] = {
            "all_4_teachers": b4,
            "no_gemma_3_teachers": b3,
        }
        s4 = b4["loto_summary"]
        s3 = b3["loto_summary"]
        print(
            f"  [CODE d{d}] 4fam LOTO mean a={s4['mean_a']:.4f} b={s4['mean_b']:.4f} a-b={s4['mean_a_minus_b']:+.4f} "
            f"ceil={s4['ceiling_from_mean_a_b']:.3f} ({s4['reading_from_mean_a_b']}) | "
            f"noGemma(3) a={s3['mean_a']:.4f} b={s3['mean_b']:.4f} ceil={s3['ceiling_from_mean_a_b']:.3f} ({s3['reading_from_mean_a_b']}) "
            f"({time.time()-td0:.1f}s)",
            flush=True,
        )
        for h in code_teachers_4:
            rh = b4["leave_one_teacher_out"][h]
            print(f"    4fam holdout={h:12s}: a={rh['a']:.4f} b={rh['b']:.4f} a-b={rh['a_minus_b']:+.4f} ceil={rh['ceiling']} ci95={rh['ceiling_boot']['ci95']} [{rh['reading']}]", flush=True)
        for h in code_teachers_3:
            rh = b3["leave_one_teacher_out"][h]
            print(f"    3fam holdout={h:12s}: a={rh['a']:.4f} b={rh['b']:.4f} a-b={rh['a_minus_b']:+.4f} ceil={rh['ceiling']} ci95={rh['ceiling_boot']['ci95']} [{rh['reading']}]", flush=True)
        del X_tr_norm, Z_ev_raw, X_ev_norm, tr_stats, grams

    for z in t_npzs_code.values():
        z.close()
    pack.close()

    # =========================================================================
    # PART 1B: TEACHER COUNT CHECK — PROSE (sec41_states, PCA-256 fitted on train)
    # =========================================================================
    print("\n[2/3] TEACHER COUNT CHECK — PROSE (sec41_states world myth, PCA-256 on train) ...", flush=True)
    prose_models = [
        "gemma4_31b_base",
        "olmo3_7b_base",
        "llama31_8b_base",
        "mistral7b_base",
        "qwen35_9b_base",
        "gemma4_e4b_base",
        "qwen3_06b_base",
    ]
    p_npzs = {}
    for pm in prose_models:
        pp = sec41_dir / f"sec41_states_{pm}.npz"
        _inv(f"sec41_{pm}", pp)
        p_npzs[pm] = np.load(pp, allow_pickle=False)

    ev_cnt_p = p_npzs[prose_models[0]]["ev_cnt"].astype(np.int64)
    for pm in prose_models[1:]:
        assert np.array_equal(ev_cnt_p, p_npzs[pm]["ev_cnt"].astype(np.int64)), f"ev_cnt mismatch on {pm}"
    ev_offs_prose_pts = np.concatenate([[0], np.cumsum(ev_cnt_p)])
    ev_offs_prose_story = np.arange(0, len(ev_cnt_p) + 1, dtype=np.int64)

    prose_4 = ["gemma4_31b_base", "olmo3_7b_base", "llama31_8b_base", "mistral7b_base"]
    prose_3_ng = ["olmo3_7b_base", "llama31_8b_base", "mistral7b_base"]
    prose_5 = ["gemma4_31b_base", "olmo3_7b_base", "llama31_8b_base", "mistral7b_base", "qwen35_9b_base"]
    prose_4_ng = ["olmo3_7b_base", "llama31_8b_base", "mistral7b_base", "qwen35_9b_base"]

    prose_tcc_pts: dict[str, Any] = {
        "n_train_passages": int(len(p_npzs[prose_models[0]]["tr_cnt"])),
        "n_train_rows": int(p_npzs[prose_models[0]]["tr_cnt"].sum()),
        "n_test_passages": int(len(ev_cnt_p)),
        "n_test_rows": int(ev_cnt_p.sum()),
        "qwen3_06b_base_available_on_same_rows": True,
        "by_depth": {},
    }
    prose_tcc_story: dict[str, Any] = {
        "n_train_passages": int(len(p_npzs[prose_models[0]]["tr_cnt"])),
        "n_test_passages": int(len(ev_cnt_p)),
        "qwen3_06b_base_available_on_same_rows": True,
        "by_depth": {},
    }
    prose_480_draws: dict[str, Any] = {}

    tcc_prose_set = ["gemma4_31b_base", "olmo3_7b_base", "llama31_8b_base", "mistral7b_base", "qwen35_9b_base", "qwen3_06b_base"]
    for d in PROSE_DEPTHS_PTS:
        td0 = time.time()
        X_tr_n, Z_ev_r, X_ev_n, tr_st = {}, {}, {}, {}
        for pm in tcc_prose_set:
            Htr = p_npzs[pm][f"tr_pts_{d}"].astype(np.float64)
            Hev = p_npzs[pm][f"ev_pts_{d}"].astype(np.float64)
            mu_p, _, V_p, _ = port_mod.svd_eig_full(Htr, top_k=256)
            Ztr = (Htr - mu_p) @ V_p[:, :256]
            Zev = (Hev - mu_p) @ V_p[:, :256]
            xtn, m_z, f_z = center_and_unit_frob(Ztr)
            xen, _, _ = center_and_unit_frob(Zev)
            X_tr_n[pm] = xtn
            Z_ev_r[pm] = Zev
            X_ev_n[pm] = xen
            tr_st[pm] = (m_z, f_z, int(Ztr.shape[0]))
            if d in (30, 50, 70, 85):
                prose_480_draws.setdefault(str(d), {}).setdefault(pm, {})["tr_pts"] = summarize_480_draws(
                    Htr, n_draws=N_DRAWS_480, draw_size=DRAW_SIZE, seed=SEED_BOOT + 5000 + d * 10 + tcc_prose_set.index(pm)
                )
            del Htr, Hev, Ztr, Zev
        # Also matched4 gemma4_e4b_base tr_pts 480-row draws at 30/50/70/85
        if d in (30, 50, 70, 85):
            He4 = p_npzs["gemma4_e4b_base"][f"tr_pts_{d}"].astype(np.float64)
            prose_480_draws.setdefault(str(d), {}).setdefault("gemma4_e4b_base", {})["tr_pts"] = summarize_480_draws(
                He4, n_draws=N_DRAWS_480, draw_size=DRAW_SIZE, seed=SEED_BOOT + 5000 + d * 10 + 77
            )
            del He4

        g_p = precompute_gram_blocks(X_tr_n)
        b4 = eval_lineup_block(prose_4, ["qwen3_06b_base"], X_tr_n, g_p, tr_st, Z_ev_r, X_ev_n, ev_offs_prose_pts, SEED_BOOT + 10000 + d * 100)
        b3 = eval_lineup_block(prose_3_ng, ["qwen3_06b_base"], X_tr_n, g_p, tr_st, Z_ev_r, X_ev_n, ev_offs_prose_pts, SEED_BOOT + 20000 + d * 100)
        b5 = eval_lineup_block(prose_5, ["qwen3_06b_base"], X_tr_n, g_p, tr_st, Z_ev_r, X_ev_n, ev_offs_prose_pts, SEED_BOOT + 30000 + d * 100)
        b4_ng = eval_lineup_block(prose_4_ng, ["qwen3_06b_base"], X_tr_n, g_p, tr_st, Z_ev_r, X_ev_n, ev_offs_prose_pts, SEED_BOOT + 40000 + d * 100)
        prose_tcc_pts["by_depth"][str(d)] = {
            "matched_4_teachers": b4,
            "matched_no_gemma_3_teachers": b3,
            "all_5_teachers": b5,
            "all_5_no_gemma_4_teachers": b4_ng,
        }
        q4 = b4["extra_heldout"]["qwen3_06b_base"]
        q3 = b3["extra_heldout"]["qwen3_06b_base"]
        q5 = b5["extra_heldout"]["qwen3_06b_base"]
        print(
            f"  [PROSE pts d{d:2d}] 4fam LOTO ceil={b4['loto_summary']['ceiling_from_mean_a_b']:.3f} ({b4['loto_summary']['reading_from_mean_a_b']}) "
            f"| noG3 ceil={b3['loto_summary']['ceiling_from_mean_a_b']:.3f} "
            f"| 5fam ceil={b5['loto_summary']['ceiling_from_mean_a_b']:.3f} "
            f"| q0.6B->4fam ceil={q4['ceiling']} (a={q4['a']:.4f} b={q4['b']:.4f} [{q4['reading']}]) "
            f"| q0.6B->noG3={q3['ceiling']} | q0.6B->5fam={q5['ceiling']} ({time.time()-td0:.1f}s)",
            flush=True,
        )
        del X_tr_n, Z_ev_r, X_ev_n, tr_st, g_p

    # Secondary prose TCC on story-end vectors at d=30,50,70
    for d in PROSE_DEPTHS_STORY:
        td0 = time.time()
        X_tr_n, Z_ev_r, X_ev_n, tr_st = {}, {}, {}, {}
        for pm in tcc_prose_set:
            Htr = p_npzs[pm][f"tr_story_{d}"].astype(np.float64)
            Hev = p_npzs[pm][f"ev_story_{d}"].astype(np.float64)
            mu_p, _, V_p, _ = port_mod.svd_eig_full(Htr, top_k=256)
            Ztr = (Htr - mu_p) @ V_p[:, :256]
            Zev = (Hev - mu_p) @ V_p[:, :256]
            xtn, m_z, f_z = center_and_unit_frob(Ztr)
            xen, _, _ = center_and_unit_frob(Zev)
            X_tr_n[pm], Z_ev_r[pm], X_ev_n[pm] = xtn, Zev, xen
            tr_st[pm] = (m_z, f_z, int(Ztr.shape[0]))
            del Htr, Hev, Ztr, Zev
        g_p = precompute_gram_blocks(X_tr_n)
        b4 = eval_lineup_block(prose_4, ["qwen3_06b_base"], X_tr_n, g_p, tr_st, Z_ev_r, X_ev_n, ev_offs_prose_story, SEED_BOOT + 50000 + d * 100)
        b3 = eval_lineup_block(prose_3_ng, ["qwen3_06b_base"], X_tr_n, g_p, tr_st, Z_ev_r, X_ev_n, ev_offs_prose_story, SEED_BOOT + 60000 + d * 100)
        prose_tcc_story["by_depth"][str(d)] = {"matched_4_teachers": b4, "matched_no_gemma_3_teachers": b3}
        q4 = b4["extra_heldout"]["qwen3_06b_base"]
        print(
            f"  [PROSE story d{d:2d}] 4fam LOTO ceil={b4['loto_summary']['ceiling_from_mean_a_b']:.3f} "
            f"| noG3={b3['loto_summary']['ceiling_from_mean_a_b']:.3f} | q0.6B->4fam={q4['ceiling']} ({time.time()-td0:.1f}s)",
            flush=True,
        )
        del X_tr_n, Z_ev_r, X_ev_n, tr_st, g_p

    # =========================================================================
    # PART 2: PORTRAIT 1d MATCHED-SIZE COMPANION (20 random 480-row draws)
    # =========================================================================
    print("\n[3/3] PORTRAIT 1d MATCHED-SIZE COMPANION (20 random 480-row draws) ...", flush=True)
    swe_npzs = {}
    for mt in MATCHED4:
        sp = cdir / f"swesmith240_states_{mt}.npz"
        _inv(f"swesmith240_{mt}", sp)
        swe_npzs[mt] = np.load(sp, allow_pickle=False)

    swesmith_480_exact: dict[str, Any] = {}
    for d in (30, 50, 70, 85):
        swesmith_480_exact[str(d)] = {}
        for pm in prose_models:
            Hst = p_npzs[pm][f"tr_story_{d}"].astype(np.float64)
            Hwm = p_npzs[pm][f"tr_word_mean_{d}"].astype(np.float64)
            prose_480_draws.setdefault(str(d), {}).setdefault(pm, {})["tr_story"] = summarize_480_draws(
                Hst, n_draws=N_DRAWS_480, draw_size=DRAW_SIZE, seed=SEED_BOOT + 70000 + d * 10 + prose_models.index(pm)
            )
            prose_480_draws[str(d)][pm]["tr_word_mean"] = summarize_480_draws(
                Hwm, n_draws=N_DRAWS_480, draw_size=DRAW_SIZE, seed=SEED_BOOT + 80000 + d * 10 + prose_models.index(pm)
            )
        for mt in MATCHED4:
            Cl = np.concatenate([swe_npzs[mt][f"pos_last_d{d}"], swe_npzs[mt][f"neg_last_d{d}"]], axis=0)
            Cm = np.concatenate([swe_npzs[mt][f"pos_mean_d{d}"], swe_npzs[mt][f"neg_mean_d{d}"]], axis=0)
            swesmith_480_exact[str(d)][mt] = {
                "last_480": {k: round(v, 4) for k, v in pr_stats_exact_from_rows(Cl, top_k=256).items()},
                "mean_480": {k: round(v, 4) for k, v in pr_stats_exact_from_rows(Cm, top_k=256).items()},
            }
            ps = prose_480_draws[str(d)][mt]["tr_story"]["pr_256"]
            pp_ = prose_480_draws[str(d)][mt]["tr_pts"]["pr_256"]
            pwm = prose_480_draws[str(d)][mt]["tr_word_mean"]["pr_256"]
            if d in (30, 50, 70):
                print(
                    f"  [1d-480 d{d}] {mt:16s} | code_last={swesmith_480_exact[str(d)][mt]['last_480']['pr_256']:5.1f} "
                    f"vs myth_story={ps['mean']:5.1f} [{ps['min']:.1f},{ps['max']:.1f}] "
                    f"| myth_pts={pp_['mean']:5.1f} [{pp_['min']:.1f},{pp_['max']:.1f}] "
                    f"| code_mean={swesmith_480_exact[str(d)][mt]['mean_480']['pr_256']:5.1f} "
                    f"vs myth_wmean={pwm['mean']:5.1f} [{pwm['min']:.1f},{pwm['max']:.1f}]",
                    flush=True,
                )

    for z in p_npzs.values():
        z.close()
    for z in swe_npzs.values():
        z.close()

    # =========================================================================
    # PART 3: RE-READ EXISTING STEP B LOGS
    # =========================================================================
    stepb_reread = reread_step_b_logs(
        Path(args.stepb_distill_json),
        [Path(x) for x in args.placebo_logs if x],
    )

    rep = {
        "status": "OK",
        "authority_ref": "Author Note 2026-12-06 ~07:40 PT, Items 1 (TEACHER COUNT CHECK), 2 (PORTRAIT 1d matched 480-row companion), 3 (Step B log re-read)",
        "zero_text_stored": True,
        "script_sha256": sha256_file(Path(__file__)),
        "mandatory_method_caveats": {
            "exact_identity_curve": IDENTITY_STATEMENT,
            "shared_residue_cancellation": SHARED_RESIDUE_STATEMENT,
        },
        "protocol": {
            "space": "PCA-256 (code: Frame ii stored z256; prose: train-fitted PCA-256 on sec41_states)",
            "normalization_primary": "Center rows and scale to unit Frobenius norm per split (||X||_F = 1); sensitivity with train-fitted mean/scale reported on every held-out row.",
            "rotations": f"Orthogonal GPA ({GPA_ROUNDS} rounds max, tol=1e-11) on teacher train passages; held-out model via orthogonal Procrustes to train teacher consensus.",
            "bootstrap": f"Passage-clustered multinomial bootstrap, {N_BOOT} draws, seed={SEED_BOOT}; both 95% [2.5,97.5] and 97.5% [1.25,98.75] percentile intervals reported.",
            "reading_thresholds": {
                "MORE_TEACHERS_CAN_HELP": "ceiling >= 1.5",
                "ONE_TEACHER_ENOUGH": "ceiling <= 1.15",
                "IN_BETWEEN": "1.15 < ceiling < 1.5",
                "UNDEFINED_NONPOS_A": "a <= 0",
            },
            "matched_480_draws": f"{N_DRAWS_480} random draws without replacement of N={DRAW_SIZE} rows.",
        },
        "file_inventory": file_inv,
        "item1_teacher_count_check": {
            "code_frame_ii": code_tcc,
            "prose_sec41_pts": prose_tcc_pts,
            "prose_sec41_story": prose_tcc_story,
        },
        "item2_portrait_1d_matched_480_companion": {
            "swesmith240_code_exact_480": swesmith_480_exact,
            "sec41_prose_20x480_draws": prose_480_draws,
            "live_sync_code_z256_20x480_draws": code_480_draws,
        },
        "item3_existing_step_b_log_reread": stepb_reread,
        "elapsed_sec": round(time.time() - t0, 2),
    }
    sha = cu_mod.check_privacy_and_write(rep, out_p)
    print(f"\n[TEACHER_COUNT_CHECK DONE] elapsed={rep['elapsed_sec']:.1f}s | sha={sha[:12]} | out={out_p.name}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description="TEACHER COUNT CHECK + 1d 480-row companion + Step B log re-read (CPU)")
    ap.add_argument("--mode", choices=("self_test", "run"), required=True)
    ap.add_argument("--frames-pack", default="/tmp/livesync_dreamer/data/live_sync_frames_pack.npz")
    ap.add_argument("--cache-dir", default="")
    ap.add_argument("--scaleup-dir", default="")
    ap.add_argument("--sec41-dir", default="")
    ap.add_argument("--stepb-distill-json", default="")
    ap.add_argument("--placebo-logs", nargs="*", default=[])
    ap.add_argument("--out-json", default="")
    args = ap.parse_args()
    if args.mode == "self_test":
        mode_self_test()
    else:
        mode_run(args)


if __name__ == "__main__":
    main()
