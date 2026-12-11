#!/usr/bin/env python3
"""
Pre-Registered CODE SHAPE PORTRAIT (CPU only, no training, no new teacher passes, zero text stored).
Authority: Author's Note (2026-12-06 ~07:00 PT) (paper agent), Item 1 (replaces ~06:40 note).

Analyzes existing arrays only:
  - Live-sync 48k Python code frames (live_sync_frames_pack.npz, N=348,704 pts across 45,807 rows, depths 30/50/70%):
      * Frame (i) = google/gemma-4-31B (ebf49790...)
      * Frame (ii) = 4-family equal-weight GPA consensus (Gemma-4-31B, OLMo-3-32B, Llama-3.1-8B, Mistral-7B-v0.3)
      * Frame (iii) = allenai/Olmo-3-1125-32B (ecf9d74c..., pulled from private bucket SkyPanther/jpl-g4-dec04-priv)
      * All 4 base teachers individually + 3-family consensus without Gemma-4-31B (no_gemma, for Item 2c)
  - World-myth 5-family base states (sec41_states/, full d_model, tr_pts=20,411 / ev_pts=3,192, depths 30/50/70/85%):
      * gemma4_31b_base, llama31_8b_base, mistral7b_base, olmo3_7b_base, qwen35_9b_base (+ gemma4_e4b_base)
  - Full d_model code states for 1d cross-domain comparison (swesmith240_states_*_base.npz, pulled from private bucket):
      * llama31_8b_base (4096-d), mistral7b_base (4096-d), olmo3_7b_base (4096-d), gemma4_e4b_base (2560-d)
      * Note: exp267_code_5fam_6depth is not present on dreamer or in SkyPanther/jpl-g4-dec04-priv;
        pca256_*_bf16.npz store projected z256 coordinates without d_model PCA basis V.

Sub-analyses:
  1a. FORM: before any per-direction z-scoring, variance share of dir 1, top-5, top-10, participation ratio
      (PR = (sum lam)^2 / sum lam^2), on both projected k=256 AND full d_model eigenvalues where available.
      Also checks Gemma-4-31B & OLMo-3-32B muted-top-10-outlier-coordinate spectra.
  1b. SHARED OR PRIVATE AXIS: after 10-round train-fit GPA alignment of the 4 base teachers (256-d),
      pairwise cosines between teachers' PC1 directions + top-k subspace overlap (k = 1, 5, 10, 32:
      mean cos^2 of principal angles = ||U_a^T U_b||_F^2 / k) vs shuffled-row null.
      Reading: AXIS_SHARED or AXIS_PRIVATE.
  1c. WHAT THE AXIS IS: regress first 5 Frame (ii) consensus PCA directions (and Frame (i)/(iii) PC1)
      on AST features of each code read point (relative position in function, line index, indent depth,
      nesting depth, statement type [def, return, assignment, loop, if, other], token class at read pos,
      function length). 5-fold function-grouped CV R^2 per feature & jointly + shuffled-label control.
  1d. CODE AGAINST PROSE (4 matched base teachers in native d_model: swesmith240 code vs sec41 world myth):
      variance of code captured by myth top-256 (and top-64/128) subspace & reverse, principal-angle overlap
      vs random isotropic subspace null, AND cross-domain GPA consensus frame test (code-fit frame scored on
      held-out myth, myth-fit frame scored on held-out code, beside own-domain frames).
      Reading: CODE_IS_A_DIFFERENT_SHAPE or SAME_SHAPE_NARROWER.
  1e. THE TRAINING TARGET: exact Step B shape-loss scaling of the 256 directions (per-direction z-scoring,
      implicit weight ratio var[0]/var[255]) beside each synced arm's HumanEval
      (a 35.4%, lam01 33.7%, b' 29.5%, b'' 26.8%, b 22.4%).
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import keyword
import math
import re
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

import run_exploratory_live_shape_sync_qwen06b_cuda as sync_mod  # noqa: E402
import run_exploratory_qwen06b_cool_uncool as cu_mod  # noqa: E402

DEPTHS_3 = (30, 50, 70)
DEPTHS_4 = (30, 50, 70, 85)
SUBSPACE_KS = (1, 5, 10, 32)
SEED_PORTRAIT = 20261242

STMT_TYPES = ("def", "return", "assignment", "loop", "if", "other")
TOK_CLASSES = ("punct_delim", "ident", "keyword", "literal_num", "literal_str", "operator", "whitespace_nl", "other")

# Paper/Step-B committed HumanEval pass@1 references (Author's Note ~07:00 PT Item 1e)
SYNCED_ARM_HE_REFS = [
    {"arm": "a (CE only, no shape)", "frame": "none", "lambda_shape": 0.0, "humaneval_pct": 35.4},
    {"arm": "b_prime_lam01", "frame": "frame_ii_4fam_consensus", "lambda_shape": 0.1, "humaneval_pct": 33.7},
    {"arm": "b_prime", "frame": "frame_ii_4fam_consensus", "lambda_shape": 0.5, "humaneval_pct": 29.5},
    {"arm": "b_dprime", "frame": "frame_iii_olmo3_32b", "lambda_shape": 0.5, "humaneval_pct": 26.8},
    {"arm": "b", "frame": "frame_i_gemma4_31b", "lambda_shape": 0.5, "humaneval_pct": 22.4},
]


def sha256_file_fast(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for ch in iter(lambda: f.read(1 << 22), b""):
            h.update(ch)
    return h.hexdigest()


def spectrum_metrics_from_evals(evals: np.ndarray) -> dict[str, Any]:
    """Exact pre-z-score variance concentration metrics from non-negative eigenvalues (sorted desc)."""
    ev = np.asarray(evals, dtype=np.float64)
    ev = np.sort(np.maximum(ev, 0.0))[::-1]
    tot = float(ev.sum())
    if tot <= 0.0:
        return {"n_dims": int(len(ev)), "total_var": 0.0, "share_pc1": 0.0, "share_top5": 0.0, "share_top10": 0.0, "pr": 0.0, "pr_ceil": 0}
    sh = ev / tot
    pr = float((tot ** 2) / max(1e-30, float(np.sum(ev ** 2))))
    # Also report how many PCs reach 50%, 80%, 90% variance
    cs = np.cumsum(sh)
    k50 = int(np.searchsorted(cs, 0.50) + 1)
    k80 = int(np.searchsorted(cs, 0.80) + 1)
    k90 = int(np.searchsorted(cs, 0.90) + 1)
    ratio_1_last = float(ev[0] / max(1e-30, ev[-1])) if len(ev) > 1 else 1.0
    return {
        "n_dims": int(len(ev)),
        "total_var": round(tot, 6),
        "share_pc1": round(float(sh[0]), 6),
        "share_top5": round(float(sh[:5].sum()), 6),
        "share_top10": round(float(sh[:10].sum()), 6),
        "share_top32": round(float(sh[:32].sum()), 6),
        "pr": round(pr, 4),
        "pr_ceil": int(math.ceil(pr)),
        "k_for_50pct": k50,
        "k_for_80pct": k80,
        "k_for_90pct": k90,
        "ev1_over_ev_last": round(ratio_1_last, 2),
        "top10_shares": [round(float(x), 6) for x in sh[:10]],
    }


def cov_eig_top(X: np.ndarray, max_rows: int = 100000, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Exact covariance eigenvalues (desc) and eigenvectors [D, D] in fp64 (optional row subsample for huge N)."""
    n = X.shape[0]
    if n > max_rows:
        rng = np.random.default_rng(seed)
        idx = np.sort(rng.choice(n, size=max_rows, replace=False))
        Xs = X[idx].astype(np.float64)
    else:
        Xs = X.astype(np.float64)
    Xc = Xs - Xs.mean(axis=0, keepdims=True)
    cov = (Xc.T @ Xc) / max(1, Xc.shape[0] - 1)
    cov = 0.5 * (cov + cov.T)
    ev, V = np.linalg.eigh(cov)
    ev = ev[::-1]
    V = V[:, ::-1]
    return np.maximum(ev, 0.0), V


def svd_eig_full(X: np.ndarray, top_k: int = 256) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
    """Exact algebraic top-k eigenvectors & exact full-d spectrum summary via Gram/cov + LAPACK syevr (fp64).
    Note: trace(C) == sum(lambda) and ||C||_F^2 == sum(lambda^2) give exact full-d participation ratio."""
    from scipy.linalg import eigh as sp_eigh
    Xf = X.astype(np.float64)
    n, d = Xf.shape
    mu = Xf.mean(axis=0, keepdims=True)
    Xc = Xf - mu
    denom = float(max(1, n - 1))
    k = min(top_k, n, d)
    if n < d:
        # Dual Gram matrix G = Xc Xc^T / (n-1) [n x n]: exact same nonzero eigenvalues as cov!
        G = (Xc @ Xc.T) / denom
        G = 0.5 * (G + G.T)
        tr1 = float(np.trace(G))
        tr2 = float(np.sum(G * G))
        ev_k, U_k = sp_eigh(G, subset_by_index=[n - k, n - 1], driver="evr", check_finite=False)
        ev_k = np.maximum(ev_k[::-1], 0.0)
        U_k = U_k[:, ::-1]
        # Map left singular vectors U_k -> right orthonormal basis V_k = Xc^T U_k / sqrt((n-1) * ev_k)
        V_k = Xc.T @ U_k
        norms = np.linalg.norm(V_k, axis=0, keepdims=True)
        norms = np.where(norms < 1e-12, 1.0, norms)
        V_k = V_k / norms
    else:
        C = (Xc.T @ Xc) / denom
        C = 0.5 * (C + C.T)
        tr1 = float(np.trace(C))
        tr2 = float(np.sum(C * C))
        ev_k, V_k = sp_eigh(C, subset_by_index=[d - k, d - 1], driver="evr", check_finite=False)
        ev_k = np.maximum(ev_k[::-1], 0.0)
        V_k = V_k[:, ::-1]
    pr_full = float((tr1 ** 2) / max(1e-30, tr2))
    full_meta = {
        "n_dims": int(d),
        "total_var": round(tr1, 6),
        "share_pc1": round(float(ev_k[0] / max(1e-30, tr1)), 6),
        "share_top5": round(float(ev_k[:5].sum() / max(1e-30, tr1)), 6),
        "share_top10": round(float(ev_k[:10].sum() / max(1e-30, tr1)), 6),
        "share_top32": round(float(ev_k[:32].sum() / max(1e-30, tr1)), 6),
        "pr": round(pr_full, 4),
        "pr_ceil": int(math.ceil(pr_full)),
        "top256_frac_of_full_d": round(float(ev_k[: min(256, k)].sum() / max(1e-30, tr1)), 5),
        "top10_shares": [round(float(x / max(1e-30, tr1)), 6) for x in ev_k[:10]],
    }
    return mu, ev_k, V_k, full_meta


def subspace_overlap(Ua: np.ndarray, Ub: np.ndarray, k: int) -> dict[str, float]:
    """Grassmann principal-angle overlap between top-k orthonormal column bases Ua[:,:k], Ub[:,:k]."""
    A = Ua[:, :k]
    B = Ub[:, :k]
    s = np.linalg.svd(A.T @ B, compute_uv=False)
    s = np.clip(s, 0.0, 1.0)
    return {
        "mean_cos": round(float(s.mean()), 5),
        "mean_cos2": round(float(np.mean(s ** 2)), 5),
        "max_cos": round(float(s[0]), 5),
        "min_cos": round(float(s[-1]), 5),
    }


def linear_cka_centered(A: np.ndarray, B: np.ndarray) -> float:
    Ac = A.astype(np.float64) - A.mean(axis=0, keepdims=True)
    Bc = B.astype(np.float64) - B.mean(axis=0, keepdims=True)
    num = float(np.sum((Ac.T @ Bc) ** 2))
    da = float(np.sqrt(np.sum((Ac.T @ Ac) ** 2)))
    db = float(np.sqrt(np.sum((Bc.T @ Bc) ** 2)))
    return num / max(1e-30, da * db)


def classify_token_str(tok_s: str) -> str:
    s = tok_s.strip()
    if not s:
        return "whitespace_nl"
    if s in keyword.kwlist:
        return "keyword"
    if re.fullmatch(r"[0-9]+(\.[0-9]+)?", s):
        return "literal_num"
    if s[0] in ('"', "'") or s[-1] in ('"', "'"):
        return "literal_str"
    if re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", s):
        return "ident"
    if all(ch in "()[]{}:.,;" for ch in s):
        return "punct_delim"
    if all(ch in "+-*/%=<>!&|^~@:" for ch in s):
        return "operator"
    return "other"


def extract_ast_line_map(code: str) -> dict[int, tuple[int, str]]:
    """Map 1-based line number -> (max AST control/def nesting depth, innermost statement type)."""
    res: dict[int, tuple[int, str]] = {}
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return res

    def _stmt_cat(node: ast.AST) -> str:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            return "def"
        if isinstance(node, (ast.Return, ast.Yield, ast.YieldFrom)):
            return "return"
        if isinstance(node, (ast.Assign, ast.AugAssign, ast.AnnAssign)):
            return "assignment"
        if isinstance(node, (ast.For, ast.AsyncFor, ast.While)):
            return "loop"
        if isinstance(node, (ast.If, ast.Match)):
            return "if"
        return "other"

    def _visit(node: ast.AST, depth: int) -> None:
        is_block = isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.For, ast.AsyncFor, ast.While, ast.If, ast.With, ast.AsyncWith, ast.Try))
        if isinstance(node, ast.stmt) and hasattr(node, "lineno"):
            cat = _stmt_cat(node)
            ln0 = int(node.lineno)
            ln1 = int(getattr(node, "end_lineno", ln0) or ln0)
            for ln in range(ln0, ln1 + 1):
                prev = res.get(ln)
                if prev is None or depth >= prev[0]:
                    res[ln] = (depth, cat)
        nd = depth + (1 if is_block else 0)
        for ch in ast.iter_child_nodes(node):
            _visit(ch, nd)

    _visit(tree, 0)
    return res


def cv_ridge_r2(X: np.ndarray, Y: np.ndarray, groups: np.ndarray, alpha: float = 10.0, n_splits: int = 5) -> list[float]:
    """Function-grouped k-fold CV R^2 for each column of Y (standardizing X inside each fold)."""
    gkf = GroupKFold(n_splits=n_splits)
    preds = np.zeros_like(Y, dtype=np.float64)
    for tr, te in gkf.split(X, Y, groups):
        mu = X[tr].mean(axis=0, keepdims=True)
        sd = X[tr].std(axis=0, keepdims=True)
        sd = np.where(sd < 1e-8, 1.0, sd)
        Xtr = (X[tr] - mu) / sd
        Xte = (X[te] - mu) / sd
        reg = Ridge(alpha=alpha)
        reg.fit(Xtr, Y[tr])
        preds[te] = reg.predict(Xte)
    r2s = []
    for j in range(Y.shape[1]):
        yj = Y[:, j]
        ss_res = float(np.sum((yj - preds[:, j]) ** 2))
        ss_tot = float(np.sum((yj - yj.mean()) ** 2))
        r2s.append(round(1.0 - ss_res / max(1e-30, ss_tot), 5))
    return r2s


def slice_teacher_z_compact(t_npz: Any, d: int, kept_rows: np.ndarray, pts_off: np.ndarray, n_pts: int) -> np.ndarray:
    ok = t_npz["row_ok"]
    cnt = t_npz["row_cnt"]
    z_full = t_npz[f"z256_{d}"]
    t_off = np.zeros(len(ok) + 1, dtype=np.int64)
    t_off[1:] = np.cumsum(np.where(ok, cnt, 0))
    out = np.empty((n_pts, 256), dtype=np.float32)
    for loc_i, orig_r in enumerate(kept_rows.tolist()):
        s0, s1 = int(t_off[orig_r]), int(t_off[orig_r + 1])
        d0, d1 = int(pts_off[loc_i]), int(pts_off[loc_i + 1])
        assert (s1 - s0) == (d1 - d0), f"Mismatch at row {orig_r}: {s1-s0} vs {d1-d0}"
        out[d0:d1] = z_full[s0:s1].astype(np.float32)
    return out


def mode_self_test() -> None:
    t0 = time.time()
    # Synthetic spectrum check: isotropic d=10 -> PR=10, share_pc1=0.1; spiked [10,0,0] -> PR=1
    m_iso = spectrum_metrics_from_evals(np.ones(10))
    assert abs(m_iso["pr"] - 10.0) < 1e-6 and abs(m_iso["share_pc1"] - 0.1) < 1e-6
    m_sp = spectrum_metrics_from_evals(np.array([10.0, 0.0, 0.0]))
    assert abs(m_sp["pr"] - 1.0) < 1e-6 and abs(m_sp["share_pc1"] - 1.0) < 1e-6

    # Synthetic subspace overlap check
    I = np.eye(20)
    assert abs(subspace_overlap(I, I, 5)["mean_cos2"] - 1.0) < 1e-6
    assert abs(subspace_overlap(I[:, :5], I[:, 5:10], 5)["mean_cos2"]) < 1e-6

    # Synthetic AST feature check
    code = "def f(x):\n    y = x + 1\n    for i in range(y):\n        if i > 0:\n            return i\n    return 0\n"
    lm = extract_ast_line_map(code)
    assert lm[1][1] == "def" and lm[2][1] == "assignment" and lm[3][1] == "loop" and lm[4][1] == "if" and lm[5][1] == "return"
    assert lm[5][0] > lm[2][0]

    _rg = np.random.default_rng(7)
    _X1 = _rg.standard_normal((120, 60))
    _mu1, _e1, _V1, _fm1 = svd_eig_full(_X1, top_k=16)
    _C1 = ((_X1 - _X1.mean(0)).T @ (_X1 - _X1.mean(0))) / 119.0
    _ef1 = np.linalg.eigvalsh(_C1)[::-1]
    assert np.max(np.abs(_e1 - _ef1[:16])) < 1e-10
    assert abs(_fm1["pr"] - round(float(_ef1.sum()**2 / np.sum(_ef1**2)), 4)) <= 1e-4
    _X2 = _rg.standard_normal((40, 90))
    _mu2, _e2, _V2, _fm2 = svd_eig_full(_X2, top_k=16)
    _C2 = ((_X2 - _X2.mean(0)).T @ (_X2 - _X2.mean(0))) / 39.0
    _ef2 = np.linalg.eigvalsh(_C2)[::-1]
    assert np.max(np.abs(_e2 - _ef2[:16])) < 1e-10
    assert abs(_fm2["pr"] - round(float(_ef2.sum()**2 / np.sum(_ef2**2)), 4)) <= 1e-4

    print(json.dumps({
        "status": "SELF_TEST_PASS",
        "script_sha256": sha256_file_fast(Path(__file__)),
        "elapsed_sec": round(time.time() - t0, 3),
    }), flush=True)


def mode_run(args: argparse.Namespace) -> None:
    from transformers import AutoTokenizer

    t0 = time.time()
    rng = np.random.default_rng(SEED_PORTRAIT)
    pack_p = Path(args.frames_pack)
    cdir = Path(args.cache_dir)
    s268 = Path(args.scaleup_dir)
    sec41_dir = Path(args.sec41_dir)
    out_p = Path(args.out_json)

    t_paths = {
        "gemma4_31b": s268 / "out_big_bf16/pca256_gemma4_31b_bf16.npz",
        "olmo3_32b": cdir / "pca256_olmo3_32b_bf16.npz",
        "llama31_8b": s268 / "cache_bf16_2fam/pca256_llama31_8b_bf16.npz",
        "mistral7b": s268 / "cache_bf16_2fam/pca256_mistral7b_bf16.npz",
    }
    for k, p in t_paths.items():
        assert p.exists(), f"Missing teacher NPZ {k}: {p}"

    file_inventory = {}
    for k, p in [("live_sync_frames_pack", pack_p)] + [(f"teacher_{k}", v) for k, v in t_paths.items()]:
        file_inventory[k] = {"filename": p.name, "bytes": int(p.stat().st_size), "sha256_12": sha256_file_fast(p)[:12]}

    print("[1/5] Loading live_sync_frames_pack.npz ...", flush=True)
    pack = np.load(pack_p, allow_pickle=True)
    kept_rows = pack["kept_orig_rows"].astype(np.int64)
    train_local = pack["train_local"].astype(np.int64)
    eval_local = pack["eval_local"].astype(np.int64)
    pts_off = pack["pts_off"].astype(np.int64)
    pts_flat = pack["pts_flat"].astype(np.int64)
    ids_flat = pack["ids_flat"].astype(np.int32)
    ids_off = pack["ids_off"].astype(np.int64)
    n_pts = len(pts_flat)

    train_pt_mask = np.zeros(n_pts, dtype=bool)
    for r in train_local.tolist():
        train_pt_mask[pts_off[r] : pts_off[r + 1]] = True
    eval_pt_mask = np.zeros(n_pts, dtype=bool)
    for r in eval_local.tolist():
        eval_pt_mask[pts_off[r] : pts_off[r + 1]] = True
    print(f"  n_rows={len(kept_rows)} train_pts={int(train_pt_mask.sum())} eval_pts={int(eval_pt_mask.sum())}", flush=True)

    t_npzs = {k: np.load(p, allow_pickle=True) for k, p in t_paths.items()}
    teacher_names = ["gemma4_31b", "olmo3_32b", "llama31_8b", "mistral7b"]

    # Subsample 32,000 train points deterministically for fast exact 256x256 GPA & shuffled null
    tr_idx_all = np.where(train_pt_mask)[0]
    ev_idx_all = np.where(eval_pt_mask)[0]
    sub_tr = np.sort(rng.choice(tr_idx_all, size=min(40000, len(tr_idx_all)), replace=False))
    sub_mask_local = np.ones(len(sub_tr), dtype=bool)

    # =========================================================================
    # 1a. FORM (code) + 1b. SHARED OR PRIVATE AXIS
    # =========================================================================
    form_code: dict[str, Any] = {}
    full_d_spectra: dict[str, Any] = {}
    axis_1b: dict[str, Any] = {}
    frame2_pca_basis: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    frame1_pca_basis: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    frame3_pca_basis: dict[int, tuple[np.ndarray, np.ndarray]] = {}

    for d in DEPTHS_3:
        print(f"\n[1a/1b] Depth {d}% ...", flush=True)
        Z_raw_tr: dict[str, np.ndarray] = {}
        Z_rms_sub: dict[str, np.ndarray] = {}
        d_form: dict[str, Any] = {}

        for tn in teacher_names:
            Z_all = slice_teacher_z_compact(t_npzs[tn], d, kept_rows, pts_off, n_pts)
            Z_rms, _, _ = sync_mod.rms_normalize(Z_all, ref_mask=train_pt_mask)
            # Pre-z-score eigenvalues of 256-d projected coordinates on train points
            ev_raw, V_raw = cov_eig_top(Z_rms[train_pt_mask], max_rows=100000, seed=SEED_PORTRAIT + d)
            d_form[f"teacher_{tn}_z256"] = spectrum_metrics_from_evals(ev_raw)
            # Also save column-variance directly (PC order stored in NPZ)
            col_var = Z_rms[train_pt_mask].astype(np.float64).var(axis=0)
            d_form[f"teacher_{tn}_z256"]["col_var_pc1_share"] = round(float(col_var[0] / col_var.sum()), 6)
            Z_rms_sub[tn] = Z_rms[sub_tr].astype(np.float64)
            if tn == "olmo3_32b":
                frame3_pca_basis[d] = (Z_rms[train_pt_mask].astype(np.float64).mean(axis=0), V_raw)
            del Z_all, Z_rms

        # Full d_model spectra where stored in NPZ (Gemma-4-31B 5376-d, OLMo-3-32B 5120-d)
        full_d_spectra[str(d)] = {}
        for tn in ("gemma4_31b", "olmo3_32b"):
            ev_f = t_npzs[tn][f"evals_desc_{d}"].astype(np.float64)
            ev_m = t_npzs[tn][f"evals_desc_muted10_{d}"].astype(np.float64)
            full_d_spectra[str(d)][f"{tn}_full_d"] = spectrum_metrics_from_evals(ev_f)
            full_d_spectra[str(d)][f"{tn}_full_d_muted10"] = spectrum_metrics_from_evals(ev_m)
            full_d_spectra[str(d)][f"{tn}_top256_frac_of_full_d"] = round(float(ev_f[:256].sum() / ev_f.sum()), 5)

        # Packed Frame (i) & Frame (ii) pre-z-score spectra directly from live_sync_frames_pack!
        F1 = pack[f"frame1_rms_{d}"].astype(np.float32)
        F2 = pack[f"frame2_rms_{d}"].astype(np.float32)
        ev1, V1 = cov_eig_top(F1[train_pt_mask], max_rows=100000, seed=SEED_PORTRAIT + 100 + d)
        ev2, V2 = cov_eig_top(F2[train_pt_mask], max_rows=100000, seed=SEED_PORTRAIT + 200 + d)
        frame1_pca_basis[d] = (F1[train_pt_mask].astype(np.float64).mean(axis=0), V1)
        frame2_pca_basis[d] = (F2[train_pt_mask].astype(np.float64).mean(axis=0), V2)
        d_form["frame_i_gemma4_31b_pack"] = spectrum_metrics_from_evals(ev1)
        d_form["frame_ii_4fam_consensus_pack"] = spectrum_metrics_from_evals(ev2)
        # Stored frame_std^2 spectrum (exact per-coordinate variance BEFORE z-scoring in Step B!)
        f1_v = (pack[f"frame1_std_{d}"].astype(np.float64)) ** 2
        f2_v = (pack[f"frame2_std_{d}"].astype(np.float64)) ** 2
        d_form["frame_i_stored_coord_var"] = spectrum_metrics_from_evals(f1_v)
        d_form["frame_ii_stored_coord_var"] = spectrum_metrics_from_evals(f2_v)
        d_form["frame_iii_olmo3_32b"] = d_form["teacher_olmo3_32b_z256"]

        # 3-family consensus without Gemma-4-31B (Item 2c preview)
        C3_nogem, _ = sync_mod.fit_gpa_consensus_train_apply_all(
            [Z_rms_sub["olmo3_32b"], Z_rms_sub["llama31_8b"], Z_rms_sub["mistral7b"]],
            sub_mask_local, n_rounds=10,
        )
        ev_c3, _ = cov_eig_top(C3_nogem, max_rows=40000, seed=SEED_PORTRAIT + 300 + d)
        d_form["consensus_3fam_no_gemma"] = spectrum_metrics_from_evals(ev_c3)
        form_code[str(d)] = d_form

        for lbl in ("frame_i_gemma4_31b_pack", "frame_iii_olmo3_32b", "teacher_llama31_8b_z256", "teacher_mistral7b_z256", "frame_ii_4fam_consensus_pack", "consensus_3fam_no_gemma"):
            m = d_form[lbl]
            print(f"  d{d} {lbl:<30} pc1={m['share_pc1']:.4f} top5={m['share_top5']:.4f} top10={m['share_top10']:.4f} PR={m['pr']:6.2f} (ceil={m['pr_ceil']:2d}) ev1/ev256={m['ev1_over_ev_last']:.1f}", flush=True)

        # 1b. SHARED OR PRIVATE AXIS: 10-round GPA alignment of 4 base teachers on sub_tr,
        #     fit Procrustes R_i -> C, inspect teacher i's aligned eigenvectors V_i_al = R_i @ V_i
        Z_list_sub = [Z_rms_sub[tn] for tn in teacher_names]
        C4_sub, maps4 = sync_mod.fit_gpa_consensus_train_apply_all(Z_list_sub, sub_mask_local, n_rounds=10)
        al_Vs: dict[str, np.ndarray] = {}
        for tn, Zs, mp in zip(teacher_names, Z_list_sub, maps4):
            Zal = sync_mod.apply_procrustes(Zs, mp)
            _, Val = cov_eig_top(Zal, max_rows=40000, seed=SEED_PORTRAIT + 400 + d)
            al_Vs[tn] = Val
        _, Vc4 = cov_eig_top(C4_sub, max_rows=40000, seed=SEED_PORTRAIT + 450 + d)

        # Shuffled-row null: independently permute rows of each non-anchor teacher, refit Procrustes
        Z_shuf = [Z_list_sub[0].copy()]
        for ti in range(1, 4):
            perm = rng.permutation(len(sub_tr))
            Z_shuf.append(Z_list_sub[ti][perm])
        _, maps_sh = sync_mod.fit_gpa_consensus_train_apply_all(Z_shuf, sub_mask_local, n_rounds=5)
        sh_Vs: dict[str, np.ndarray] = {}
        for tn, Zs, mp in zip(teacher_names, Z_shuf, maps_sh):
            Zal = sync_mod.apply_procrustes(Zs, mp)
            _, Val = cov_eig_top(Zal, max_rows=40000, seed=SEED_PORTRAIT + 500 + d)
            sh_Vs[tn] = Val

        pairs_real = {}
        pc1_cos_real, pc1_cos_null = [], []
        ov_agg_real = {k: [] for k in SUBSPACE_KS}
        ov_agg_null = {k: [] for k in SUBSPACE_KS}
        for i in range(4):
            for j in range(i + 1, 4):
                ta, tb = teacher_names[i], teacher_names[j]
                c_r = float(abs(np.dot(al_Vs[ta][:, 0], al_Vs[tb][:, 0])))
                c_n = float(abs(np.dot(sh_Vs[ta][:, 0], sh_Vs[tb][:, 0])))
                pc1_cos_real.append(c_r)
                pc1_cos_null.append(c_n)
                pk = {}
                for k in SUBSPACE_KS:
                    or_ = subspace_overlap(al_Vs[ta], al_Vs[tb], k)["mean_cos2"]
                    on_ = subspace_overlap(sh_Vs[ta], sh_Vs[tb], k)["mean_cos2"]
                    ov_agg_real[k].append(or_)
                    ov_agg_null[k].append(on_)
                    pk[f"k{k}"] = {"real_cos2": or_, "shuf_null_cos2": on_}
                pairs_real[f"{ta}_vs_{tb}"] = {"pc1_abs_cos": round(c_r, 5), "pc1_shuf_null_abs_cos": round(c_n, 5), "subspace_overlap": pk}

        to_cons = {tn: round(float(abs(np.dot(al_Vs[tn][:, 0], Vc4[:, 0]))), 5) for tn in teacher_names}
        axis_1b[str(d)] = {
            "mean_pair_pc1_abs_cos": round(float(np.mean(pc1_cos_real)), 5),
            "min_pair_pc1_abs_cos": round(float(np.min(pc1_cos_real)), 5),
            "mean_pair_pc1_shuf_null_abs_cos": round(float(np.mean(pc1_cos_null)), 5),
            "teacher_pc1_abs_cos_to_consensus_pc1": to_cons,
            "mean_pair_subspace_cos2": {
                f"k{k}": {"real": round(float(np.mean(ov_agg_real[k])), 5), "shuf_null": round(float(np.mean(ov_agg_null[k])), 5)}
                for k in SUBSPACE_KS
            },
            "pairs": pairs_real,
        }
        print(
            f"  [1b d{d}] mean |cos(PC1)|={axis_1b[str(d)]['mean_pair_pc1_abs_cos']:.4f} "
            f"(null={axis_1b[str(d)]['mean_pair_pc1_shuf_null_abs_cos']:.4f}) | "
            f"k5={axis_1b[str(d)]['mean_pair_subspace_cos2']['k5']['real']:.3f} "
            f"k10={axis_1b[str(d)]['mean_pair_subspace_cos2']['k10']['real']:.3f} "
            f"k32={axis_1b[str(d)]['mean_pair_subspace_cos2']['k32']['real']:.3f} | to_cons={to_cons}",
            flush=True,
        )
        del F1, F2, Z_rms_sub, Z_list_sub, C4_sub, C3_nogem

    # Reading for 1b
    mean_pc1_all = float(np.mean([axis_1b[str(d)]["mean_pair_pc1_abs_cos"] for d in DEPTHS_3]))
    mean_pc1_null = float(np.mean([axis_1b[str(d)]["mean_pair_pc1_shuf_null_abs_cos"] for d in DEPTHS_3]))
    axis_verdict = "AXIS_SHARED" if mean_pc1_all >= 0.50 and mean_pc1_all > mean_pc1_null + 0.20 else "AXIS_PRIVATE"

    # =========================================================================
    # 1a (Myth): World-myth 5-family base states (sec41_states/, full d_model + k=256 + 5-fam GPA)
    # =========================================================================
    print("\n[1a-MYTH] World-myth 5-family base states (sec41_states/) ...", flush=True)
    myth_teachers = ["gemma4_31b_base", "llama31_8b_base", "mistral7b_base", "olmo3_7b_base", "qwen35_9b_base", "gemma4_e4b_base"]
    myth_npzs = {}
    for mt in myth_teachers:
        mp = sec41_dir / f"sec41_states_{mt}.npz"
        assert mp.exists(), f"Missing {mp}"
        file_inventory[f"sec41_{mt}"] = {"filename": mp.name, "bytes": int(mp.stat().st_size)}
        myth_npzs[mt] = np.load(mp, allow_pickle=True)

    form_myth: dict[str, Any] = {}
    myth_pts_v256_cache: dict[tuple[str, int], np.ndarray] = {}
    for d in DEPTHS_4:
        dm: dict[str, Any] = {}
        z5_tr = []
        for mt in myth_teachers:
            X = myth_npzs[mt][f"tr_pts_{d}"].astype(np.float32)
            mu_m, ev_m, V_m, fmeta = svd_eig_full(X, top_k=256)
            dm[f"{mt}_full_d"] = fmeta
            dm[f"{mt}_top256"] = spectrum_metrics_from_evals(ev_m[:256])
            dm[f"{mt}_top256_frac_of_full_d"] = fmeta["top256_frac_of_full_d"]
            if d in DEPTHS_3 and mt in ("llama31_8b_base", "mistral7b_base", "olmo3_7b_base", "gemma4_e4b_base"):
                myth_pts_v256_cache[(mt, d)] = V_m[:, :256].copy()
            if mt != "gemma4_e4b_base":
                Z = ((X.astype(np.float64) - mu_m) @ V_m[:, :256])
                Z = Z / max(1e-12, float(np.sqrt(np.mean(Z ** 2))))
                z5_tr.append(Z)
            print(f"    loaded myth d{d} {mt:<18} PR_256={dm[f'{mt}_top256']['pr']:5.1f} PR_full={fmeta['pr']:5.1f}", flush=True)
        C5_m, _ = sync_mod.fit_gpa_consensus_train_apply_all(z5_tr, np.ones(z5_tr[0].shape[0], dtype=bool), n_rounds=10)
        ev_c5, _ = cov_eig_top(C5_m, max_rows=25000, seed=SEED_PORTRAIT + 600 + d)
        dm["consensus_5fam_myth_z256"] = spectrum_metrics_from_evals(ev_c5)
        form_myth[str(d)] = dm
        print(
            f"  myth d{d} | gemma31b_256 pc1={dm['gemma4_31b_base_top256']['share_pc1']:.4f} PR={dm['gemma4_31b_base_top256']['pr']:5.1f} | "
            f"llama_256 pc1={dm['llama31_8b_base_top256']['share_pc1']:.4f} PR={dm['llama31_8b_base_top256']['pr']:5.1f} | "
            f"5fam_cons pc1={dm['consensus_5fam_myth_z256']['share_pc1']:.4f} PR={dm['consensus_5fam_myth_z256']['pr']:5.1f}",
            flush=True,
        )

    # =========================================================================
    # 1c. WHAT THE AXIS IS: AST feature regression on Frame (ii) first 5 PCs
    # =========================================================================
    print("\n[1c] AST feature regression on first 5 Frame (ii) consensus PCs ...", flush=True)
    tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B-Base", local_files_only=True)
    sample_local_rows = sorted(rng.choice(np.concatenate([eval_local, train_local[:5000]]), size=2500, replace=False).tolist())
    wanted_orig = {int(kept_rows[lr]): lr for lr in sample_local_rows}

    feat_rows = []
    pt_global_idxs = []
    pt_groups = []
    n_parsed_ok = 0
    n_parsed_fail = 0

    jsonl_p = s268 / "data/scaleup_train_48000.jsonl"
    file_inventory["scaleup_train_jsonl"] = {"filename": jsonl_p.name, "bytes": int(jsonl_p.stat().st_size)}
    with jsonl_p.open("r", encoding="utf-8") as f:
        for orig_idx, line in enumerate(f):
            lr = wanted_orig.get(orig_idx)
            if lr is None:
                continue
            rec = json.loads(line)
            code = str(rec.get("code", ""))
            text = str(rec.get("text", ""))
            c_start = text.find(code) if code else -1
            if c_start < 0 or not code:
                n_parsed_fail += 1
                continue
            lm = extract_ast_line_map(code)
            if not lm:
                n_parsed_fail += 1
                continue
            lines_c = code.splitlines(keepends=True)
            n_lines_c = max(1, len(lines_c))
            line_starts = [0]
            for lc in lines_c[:-1]:
                line_starts.append(line_starts[-1] + len(lc))
            code_len_chars = max(1, len(code))

            seq_ids = ids_flat[ids_off[lr] : ids_off[lr + 1]].tolist()
            # Reconstruct exact cumulative char offsets from Qwen3 token strings
            tok_strs = [tok.decode([tid]) for tid in seq_ids]
            cum_end = []
            cc = 0
            for ts in tok_strs:
                cc += len(ts)
                cum_end.append(cc)
            text_rec_len = max(1, cc)
            # Align code start inside decoded sequence (if truncated or exact)
            rec_str = "".join(tok_strs)
            cs_rec = rec_str.find(code[: min(40, len(code))])
            if cs_rec < 0:
                n_parsed_fail += 1
                continue

            p0, p1 = int(pts_off[lr]), int(pts_off[lr + 1])
            pts_r = pts_flat[p0:p1].tolist()
            n_parsed_ok += 1
            for off_j, pt_tok in enumerate(pts_r):
                if pt_tok < 0 or pt_tok >= len(seq_ids):
                    continue
                ch_pos = cum_end[pt_tok] - 1
                rel_in_seq = float(pt_tok) / max(1, len(seq_ids) - 1)
                in_code_pos = ch_pos - cs_rec
                if in_code_pos < 0:
                    # point lies in instruction prefix before code body
                    rel_fn = 0.0
                    ln_idx = 0
                    indent = 0
                    nest = 0
                    scat = "other"
                    in_code_flag = 0.0
                else:
                    rel_fn = float(min(code_len_chars, in_code_pos)) / code_len_chars
                    ln_0 = int(np.searchsorted(line_starts, in_code_pos, side="right") - 1)
                    ln_0 = max(0, min(n_lines_c - 1, ln_0))
                    ln_idx = ln_0 + 1
                    raw_ln = lines_c[ln_0]
                    indent = len(raw_ln) - len(raw_ln.lstrip(" \t"))
                    nest, scat = lm.get(ln_idx, (0, "other"))
                    in_code_flag = 1.0
                tcat = classify_token_str(tok_strs[pt_tok])
                # Feature vector
                fv = [
                    rel_fn,
                    rel_in_seq,
                    float(ln_idx),
                    float(indent),
                    float(nest),
                    float(n_lines_c),
                    math.log1p(code_len_chars),
                    in_code_flag,
                ]
                fv.extend(1.0 if scat == s else 0.0 for s in STMT_TYPES)
                fv.extend(1.0 if tcat == t else 0.0 for t in TOK_CLASSES)
                feat_rows.append(fv)
                pt_global_idxs.append(p0 + off_j)
                pt_groups.append(lr)

    X_ast = np.asarray(feat_rows, dtype=np.float64)
    g_idxs = np.asarray(pt_global_idxs, dtype=np.int64)
    groups_arr = np.asarray(pt_groups, dtype=np.int64)
    in_code_share = float(X_ast[:, 7].mean())
    print(f"  AST parsed ok={n_parsed_ok}, fail={n_parsed_fail}, total_pts={len(g_idxs)}, in_code_share={in_code_share:.3f}", flush=True)

    feat_slices = {
        "rel_pos_in_fn": [0],
        "rel_pos_in_seq": [1],
        "line_index": [2],
        "indent_depth": [3],
        "nesting_depth": [4],
        "fn_length_lines_and_logchars": [5, 6],
        "in_code_flag": [7],
        "stmt_type_onehot6": list(range(8, 14)),
        "token_class_onehot8": list(range(14, 22)),
        "joint_all_ast": list(range(0, 22)),
    }

    reg_1c: dict[str, Any] = {
        "n_functions_parsed": n_parsed_ok,
        "n_functions_skipped": n_parsed_fail,
        "n_points": int(len(g_idxs)),
        "in_code_point_share": round(in_code_share, 4),
        "by_depth": {},
    }
    perm_shuf = rng.permutation(len(g_idxs))
    for d in DEPTHS_3:
        F2_sub = pack[f"frame2_rms_{d}"][g_idxs].astype(np.float64)
        mu2, V2 = frame2_pca_basis[d]
        Y5 = (F2_sub - mu2[None, :]) @ V2[:, :5]
        Y5_sh = Y5[perm_shuf]
        # Also test Frame (i) Gemma-4-31B PC1..PC5
        F1_sub = pack[f"frame1_rms_{d}"][g_idxs].astype(np.float64)
        mu1, V1 = frame1_pca_basis[d]
        Y1_5 = (F1_sub - mu1[None, :]) @ V1[:, :5]

        d_res = {"frame_ii_pc1_to_pc5_cv_r2": {}, "frame_i_pc1_to_pc5_joint_r2": cv_ridge_r2(X_ast, Y1_5, groups_arr)}
        for fnm, cols in feat_slices.items():
            d_res["frame_ii_pc1_to_pc5_cv_r2"][fnm] = cv_ridge_r2(X_ast[:, cols], Y5, groups_arr)
        d_res["frame_ii_pc1_to_pc5_shuffled_joint_r2"] = cv_ridge_r2(X_ast, Y5_sh, groups_arr)
        reg_1c["by_depth"][str(d)] = d_res
        jr = d_res["frame_ii_pc1_to_pc5_cv_r2"]["joint_all_ast"]
        sr = d_res["frame_ii_pc1_to_pc5_shuffled_joint_r2"]
        print(
            f"  [1c d{d}] Frame(ii) joint CV R2 PC1..5={jr} (shuf={sr}) | "
            f"PC1 top: rel_fn={d_res['frame_ii_pc1_to_pc5_cv_r2']['rel_pos_in_fn'][0]:.3f} "
            f"rel_seq={d_res['frame_ii_pc1_to_pc5_cv_r2']['rel_pos_in_seq'][0]:.3f} "
            f"line={d_res['frame_ii_pc1_to_pc5_cv_r2']['line_index'][0]:.3f} "
            f"indent={d_res['frame_ii_pc1_to_pc5_cv_r2']['indent_depth'][0]:.3f} "
            f"nest={d_res['frame_ii_pc1_to_pc5_cv_r2']['nesting_depth'][0]:.3f} "
            f"stmt={d_res['frame_ii_pc1_to_pc5_cv_r2']['stmt_type_onehot6'][0]:.3f} "
            f"tok={d_res['frame_ii_pc1_to_pc5_cv_r2']['token_class_onehot8'][0]:.3f} "
            f"fnlen={d_res['frame_ii_pc1_to_pc5_cv_r2']['fn_length_lines_and_logchars'][0]:.3f}",
            flush=True,
        )

    # =========================================================================
    # 1d. CODE AGAINST PROSE (4 matched base teachers in native d_model: swesmith240 vs sec41)
    # =========================================================================
    print("\n[1d] CODE AGAINST PROSE (native d_model: swesmith240 code vs sec41 world myth, 4 base families) ...", flush=True)
    matched4 = ["llama31_8b_base", "mistral7b_base", "olmo3_7b_base", "gemma4_e4b_base"]
    swe_npzs = {}
    for mt in matched4:
        sp = cdir / f"swesmith240_states_{mt}.npz"
        assert sp.exists(), f"Missing {sp}"
        file_inventory[f"swesmith240_{mt}"] = {"filename": sp.name, "bytes": int(sp.stat().st_size)}
        swe_npzs[mt] = np.load(sp, allow_pickle=True)

    half_arr = np.char.lower(swe_npzs[matched4[0]]["half"].astype(str))
    swe_a = np.where(half_arr == "a")[0]
    swe_b = np.where(half_arr == "b")[0]
    assert len(swe_a) > 0 and len(swe_b) > 0, f"Empty swesmith240 halves: {np.unique(half_arr, return_counts=True)}"
    print(f"  swesmith240 halves: A={len(swe_a)}, B={len(swe_b)} (pos+neg -> {2*len(swe_a)} / {2*len(swe_b)} code vectors)", flush=True)

    cross_1d: dict[str, Any] = {
        "note_corpus": (
            "exp267_code_5fam_6depth is absent from dreamer and SkyPanther/jpl-g4-dec04-priv, "
            "and pca256_*_bf16.npz store projected z256 without native d_model basis V. "
            "Native d_model code-vs-prose uses the 4 matched base teachers present in BOTH "
            "swesmith240_states (480 SWE-smith Python functions: 240 pos + 240 neg, last-token pooled; mean-pooled cross-check) "
            "and sec41_states (world myth: 3,598 train / 1,000 eval story-end & 20,411 train / 3,192 eval pts)."
        ),
        "matched_teachers": matched4,
        "by_depth": {},
    }

    own_m_list, cross_c2m_list, own_c_list, cross_m2c_list = [], [], [], []
    var_c_in_m256_all = []
    for d in DEPTHS_3:
        per_t = {}
        # Build matched last-token pooled representations (pos+neg = 480 code vs tr_story=3598 / ev_story=1000 myth)
        M_tr_d, M_ev_d, C_tr_d, C_ev_d = {}, {}, {}, {}
        for mt in matched4:
            M_tr = myth_npzs[mt][f"tr_story_{d}"].astype(np.float64)
            M_ev = myth_npzs[mt][f"ev_story_{d}"].astype(np.float64)
            C_pos = swe_npzs[mt][f"pos_last_d{d}"].astype(np.float64)
            C_neg = swe_npzs[mt][f"neg_last_d{d}"].astype(np.float64)
            C_all = np.concatenate([C_pos, C_neg], axis=0)
            C_tr = np.concatenate([C_pos[swe_a], C_neg[swe_a]], axis=0)
            C_ev = np.concatenate([C_pos[swe_b], C_neg[swe_b]], axis=0)
            M_tr_d[mt], M_ev_d[mt], C_tr_d[mt], C_ev_d[mt] = M_tr, M_ev, C_tr, C_ev

            D = M_tr.shape[1]
            V_m = myth_pts_v256_cache[(mt, d)]  # exact cached 20,411-pt myth top-256 basis
            mu_ms, ev_ms, V_ms, _ = svd_eig_full(M_tr, top_k=256)
            mu_c, ev_c, V_c, _ = svd_eig_full(C_all, top_k=256)

            Cc = C_all - mu_c
            tot_c = float(np.sum(Cc ** 2))
            Mp = M_ev - M_ev.mean(axis=0, keepdims=True)
            tot_m = float(np.sum(Mp ** 2))

            def _var_frac(Xc: np.ndarray, tot: float, U: np.ndarray) -> float:
                return round(float(np.sum((Xc @ U) ** 2) / max(1e-30, tot)), 5)

            # Random isotropic baseline expected fraction for rank-k in D: k / D
            vc_in_m256_pts = _var_frac(Cc, tot_c, V_m[:, :256])
            vc_in_m256_story = _var_frac(Cc, tot_c, V_ms[:, :256])
            vm_in_c256 = _var_frac(Mp, tot_m, V_c[:, :256])
            vc_in_c256_own = _var_frac(Cc, tot_c, V_c[:, :256])
            vm_in_m256_own = _var_frac(Mp, tot_m, V_ms[:, :256])
            # Also matched k=128 on held-out half B / ev_story
            mu_c_tr, _, V_c_tr, _ = svd_eig_full(C_tr, top_k=128)
            Cev_c = C_ev - C_ev.mean(axis=0, keepdims=True)
            tot_cev = float(np.sum(Cev_c ** 2))
            vc_ev_in_own128 = _var_frac(Cev_c, tot_cev, V_c_tr[:, :128])
            vc_ev_in_m128 = _var_frac(Cev_c, tot_cev, V_ms[:, :128])
            vm_ev_in_own128 = _var_frac(Mp, tot_m, V_ms[:, :128])
            vm_ev_in_c128 = _var_frac(Mp, tot_m, V_c_tr[:, :128])
            var_c_in_m256_all.append(vc_in_m256_pts)

            per_t[mt] = {
                "d_model": int(D),
                "code_form_swesmith480": spectrum_metrics_from_evals(ev_c[:256]),
                "myth_form_story_tr3598": spectrum_metrics_from_evals(ev_ms[:256]),
                "code_var_in_myth_top256_pts": vc_in_m256_pts,
                "code_var_in_myth_top256_story": vc_in_m256_story,
                "myth_ev_var_in_code_top256": vm_in_c256,
                "myth_ev_var_in_myth_top256_own": vm_in_m256_own,
                "code_var_in_code_top256_in_sample": vc_in_c256_own,
                "random_isotropic_256_over_D": round(256.0 / D, 5),
                "heldout_k128": {
                    "code_ev_in_code_tr128": vc_ev_in_own128,
                    "code_ev_in_myth_tr128": vc_ev_in_m128,
                    "myth_ev_in_myth_tr128": vm_ev_in_own128,
                    "myth_ev_in_code_tr128": vm_ev_in_c128,
                    "random_128_over_D": round(128.0 / D, 5),
                },
                "principal_angle_overlap_story_vs_code": {
                    f"k{k}": subspace_overlap(V_ms, V_c, k) for k in (1, 10, 32, 64, 128, 256)
                },
                "principal_angle_null_k_over_D": {f"k{k}": round(k / D, 5) for k in (1, 10, 32, 64, 128, 256)},
            }

        # Cross-domain GPA consensus frame test (k=64 & k=128, fitting PCA + GPA strictly on domain's train split!)
        # Score by mean leave-one-teacher-out held-out linear CKA & cosine between each teacher's aligned state and the 3-other-teacher consensus!
        # (Exact protocol: project both held-out myth AND held-out code through the myth-fitted (mu, V, rms, R) frame vs code-fitted frame!)
        _pca_cache_xd: dict[tuple[str, str], tuple[np.ndarray, np.ndarray]] = {}
        for _tag, _td in [("M", M_tr_d), ("C", C_tr_d)]:
            for mt in matched4:
                _mu, _ev, _V, _ = svd_eig_full(_td[mt], top_k=128)
                _pca_cache_xd[(_tag, mt)] = (_mu, _V)
        M_tr_sh = {mt: M_tr_d[mt][rng.permutation(len(M_tr_d[mt]))] if ti > 0 else M_tr_d[mt] for ti, mt in enumerate(matched4)}
        for mt in matched4:
            _pca_cache_xd[("S", mt)] = _pca_cache_xd[("M", mt)]  # row permutation preserves covariance/PCA identically!

        xdom_scores = {}
        for k_dim in (64, 128):
            def _fit_domain_frame(tr_dict: dict[str, np.ndarray], tag: str):
                pcas, z_list = {}, []
                for mt in matched4:
                    mu, V = _pca_cache_xd[(tag, mt)]
                    Vk = V[:, :k_dim]
                    Z = (tr_dict[mt] - mu) @ Vk
                    rms = max(1e-12, float(np.sqrt(np.mean(Z ** 2))))
                    pcas[mt] = (mu, Vk, rms)
                    z_list.append(Z / rms)
                _, maps = sync_mod.fit_gpa_consensus_train_apply_all(z_list, np.ones(z_list[0].shape[0], dtype=bool), n_rounds=10)
                return {mt: (pcas[mt], mp) for mt, mp in zip(matched4, maps)}

            def _score_frame_on(frame_map, ev_dict: dict[str, np.ndarray]) -> dict[str, float]:
                al = []
                for mt in matched4:
                    (mu, Vk, rms), mp = frame_map[mt]
                    Z = ((ev_dict[mt] - mu) @ Vk) / rms
                    al.append(sync_mod.apply_procrustes(Z, mp))
                # Mean pairwise linear CKA & mean pairwise row cosine across the 4 aligned teachers!
                ckas, coss = [], []
                for i in range(4):
                    for j in range(i + 1, 4):
                        ckas.append(linear_cka_centered(al[i], al[j]))
                        ai = al[i] - al[i].mean(axis=0, keepdims=True)
                        aj = al[j] - al[j].mean(axis=0, keepdims=True)
                        ni = np.linalg.norm(ai, axis=1) + 1e-12
                        nj = np.linalg.norm(aj, axis=1) + 1e-12
                        coss.append(float(np.mean(np.sum(ai * aj, axis=1) / (ni * nj))))
                # LOTO R^2: predict teacher i's aligned coordinates directly from mean of other 3 teachers (zero re-fitting!)
                loto_r2s = []
                for i in range(4):
                    oth = np.mean([al[j] for j in range(4) if j != i], axis=0)
                    yi = al[i] - al[i].mean(axis=0, keepdims=True)
                    oh = oth - oth.mean(axis=0, keepdims=True)
                    ss_res = float(np.sum((yi - oh) ** 2))
                    ss_tot = float(np.sum(yi ** 2))
                    loto_r2s.append(1.0 - ss_res / max(1e-30, ss_tot))
                return {
                    "mean_pair_cka": round(float(np.mean(ckas)), 5),
                    "mean_pair_row_cos": round(float(np.mean(coss)), 5),
                    "zero_refit_loto_r2": round(float(np.mean(loto_r2s)), 5),
                }

            fm_myth = _fit_domain_frame(M_tr_d, "M")
            fm_code = _fit_domain_frame(C_tr_d, "C")
            fm_shuf = _fit_domain_frame(M_tr_sh, "S")

            m_on_m = _score_frame_on(fm_myth, M_ev_d)
            c_on_m = _score_frame_on(fm_code, M_ev_d)
            c_on_c = _score_frame_on(fm_code, C_ev_d)
            m_on_c = _score_frame_on(fm_myth, C_ev_d)
            sh_on_c = _score_frame_on(fm_shuf, C_ev_d)
            sh_on_m = _score_frame_on(fm_shuf, M_ev_d)
            xdom_scores[f"k{k_dim}"] = {
                "myth_frame_on_myth_ev": m_on_m,
                "code_frame_on_myth_ev": c_on_m,
                "shuf_frame_on_myth_ev": sh_on_m,
                "code_frame_on_code_ev": c_on_c,
                "myth_frame_on_code_ev": m_on_c,
                "shuf_frame_on_code_ev": sh_on_c,
                "retention_c2m_cos": round(c_on_m["mean_pair_row_cos"] / max(1e-9, m_on_m["mean_pair_row_cos"]), 4),
                "retention_m2c_cos": round(m_on_c["mean_pair_row_cos"] / max(1e-9, c_on_c["mean_pair_row_cos"]), 4),
            }
            if k_dim == 64:
                own_m_list.append(m_on_m["mean_pair_row_cos"])
                cross_c2m_list.append(c_on_m["mean_pair_row_cos"])
                own_c_list.append(c_on_c["mean_pair_row_cos"])
                cross_m2c_list.append(m_on_c["mean_pair_row_cos"])

        cross_1d["by_depth"][str(d)] = {"per_teacher": per_t, "cross_domain_frame_test": xdom_scores}
        x64 = xdom_scores["k64"]
        print(
            f"  [1d d{d}] code_in_myth256={np.mean([per_t[m]['code_var_in_myth_top256_pts'] for m in matched4]):.3f} "
            f"myth_in_code256={np.mean([per_t[m]['myth_ev_var_in_code_top256'] for m in matched4]):.3f} | "
            f"k64 row_cos: M->M={x64['myth_frame_on_myth_ev']['mean_pair_row_cos']:.3f} "
            f"C->M={x64['code_frame_on_myth_ev']['mean_pair_row_cos']:.3f} ({x64['retention_c2m_cos']:.2f}x) | "
            f"C->C={x64['code_frame_on_code_ev']['mean_pair_row_cos']:.3f} "
            f"M->C={x64['myth_frame_on_code_ev']['mean_pair_row_cos']:.3f} ({x64['retention_m2c_cos']:.2f}x)",
            flush=True,
        )

    ret_c2m = float(np.mean(cross_c2m_list) / max(1e-9, np.mean(own_m_list)))
    ret_m2c = float(np.mean(cross_m2c_list) / max(1e-9, np.mean(own_c_list)))
    mean_c_in_m = float(np.mean(var_c_in_m256_all))
    if ret_c2m < 0.70 and ret_m2c < 0.70:
        xdom_verdict = "CODE_IS_A_DIFFERENT_SHAPE"
    elif mean_c_in_m >= 0.70 and ret_m2c >= 0.70:
        xdom_verdict = "SAME_SHAPE_NARROWER"
    else:
        xdom_verdict = "MIXED_PARTIAL_OVERLAP"

    # =========================================================================
    # 1e. THE TRAINING TARGET: exact Step B scaling + HumanEval table
    # =========================================================================
    def _mean3(key_name: str, field: str) -> float:
        return round(float(np.mean([form_code[str(d)][key_name][field] for d in DEPTHS_3])), 4)

    f2_pr_by_d = {str(d): form_code[str(d)]["frame_ii_4fam_consensus_pack"]["pr"] for d in DEPTHS_3}
    f2_pr_mean = float(np.mean(list(f2_pr_by_d.values())))
    f2_pr_ceil_by_d = {str(d): form_code[str(d)]["frame_ii_4fam_consensus_pack"]["pr_ceil"] for d in DEPTHS_3}
    f2_pr_ceil_mean = int(math.ceil(f2_pr_mean))

    target_vs_he = []
    key_map = {
        "none": None,
        "frame_ii_4fam_consensus": "frame_ii_4fam_consensus_pack",
        "frame_iii_olmo3_32b": "frame_iii_olmo3_32b",
        "frame_i_gemma4_31b": "frame_i_gemma4_31b_pack",
    }
    for row in SYNCED_ARM_HE_REFS:
        kn = key_map[row["frame"]]
        entry = dict(row)
        if kn is not None:
            entry["mean_3depth_share_pc1"] = _mean3(kn, "share_pc1")
            entry["mean_3depth_share_top5"] = _mean3(kn, "share_top5")
            entry["mean_3depth_share_top10"] = _mean3(kn, "share_top10")
            entry["mean_3depth_pr"] = _mean3(kn, "pr")
            entry["mean_3depth_ev1_over_ev256"] = _mean3(kn, "ev1_over_ev_last")
            entry["by_depth_pr"] = {str(d): form_code[str(d)][kn]["pr"] for d in DEPTHS_3}
            entry["by_depth_pc1"] = {str(d): form_code[str(d)][kn]["share_pc1"] for d in DEPTHS_3}
        target_vs_he.append(entry)

    sec_1e = {
        "step_b_shape_loss_scaling": (
            "YES — PER-DIRECTION Z-SCORED BEFORE MSE. "
            "Exact pipeline in run_exploratory_live_shape_sync_qwen06b_cuda.py: "
            "(1) Each teacher's 256-d PCA coords Z are globally RMS-normalized on train_pt_mask (preserves relative variance across the 256 directions). "
            "(2) Frame (i) = Gemma-4-31B Z_rms; Frame (ii) = 10-round equal-weight GPA consensus of 4 base teachers' Z_rms, re-centered and globally RMS-normalized; Frame (iii) = OLMo-3-32B Z_rms. "
            "(3) Lines 1380-1392: T_z[:, j] = (F_rms[:, j] - mu[j]) / (std[j] + 1e-6) for EVERY direction j = 0..255 independently. "
            "(4) Lines 197-214 (compose_bridge_affine): multiplies student affine projection column j by the SAME 1/(std[j] + 1e-6). "
            "(5) Lines 1630-1642: loss_sh = mean_{d in {30,50,70}} mean_{pts, j=0..255} (y_hat[:, j] - y_tgt[:, j])^2, added as lambda_shape * loss_sh (lambda_shape = 0.5 for b, b', b''; 0.1 for lam01). "
            "Consequently every tail direction j is implicitly up-weighted by var[0]/var[j] relative to Euclidean variance!"
        ),
        "stored_coord_var_max_over_min": {
            f"frame_i_d{d}": round(float((pack[f"frame1_std_{d}"].astype(np.float64)**2).max() / max(1e-30, (pack[f"frame1_std_{d}"].astype(np.float64)**2).min())), 2)
            for d in DEPTHS_3
        } | {
            f"frame_ii_d{d}": round(float((pack[f"frame2_std_{d}"].astype(np.float64)**2).max() / max(1e-30, (pack[f"frame2_std_{d}"].astype(np.float64)**2).min())), 2)
            for d in DEPTHS_3
        },
        "recommended_k_for_item2b_b_prime_topk": {
            "frame_ii_pr_by_depth": f2_pr_by_d,
            "frame_ii_pr_ceil_by_depth": f2_pr_ceil_by_d,
            "frame_ii_pr_mean_3depth": round(f2_pr_mean, 4),
            "frame_ii_pr_ceil_mean": f2_pr_ceil_mean,
        },
        "synced_arms_humaneval_vs_target_form": target_vs_he,
    }

    # Check if prose frames exist locally for Item 2d (b_prime_prose_only)
    prose_2d_check = {
        "all_4_stepb_teachers_have_local_prose_frames": False,
        "detail": (
            "sec41_states has base teacher states on world myth for Gemma-4-31B, Llama-3.1-8B, Mistral-7B-v0.3, and OLMo-3-7B, "
            "NOT OLMo-3-32B (and stores raw hidden arrays without interleaved Step-B token-ID packs). "
            "Per ~07:00 PT Item 2d ('Run d only if prose frames for these teachers already exist; no cloud, no new downloads'), check raw myth JSONL separately before deciding on 2d."
        ),
    }

    rep = {
        "status": "OK",
        "authority_ref": "Author Note 2026-12-06 ~07:00 PT, Item 1 (CODE SHAPE PORTRAIT, CPU only, replaces ~06:40 note)",
        "zero_text_stored": True,
        "script_sha256": sha256_file_fast(Path(__file__)),
        "file_inventory": file_inventory,
        "descriptive_readings": {
            "1b_axis_reading": axis_verdict,
            "1b_mean_3depth_pair_pc1_abs_cos": round(mean_pc1_all, 5),
            "1b_mean_3depth_pair_pc1_shuf_null": round(mean_pc1_null, 5),
            "1d_cross_domain_reading": xdom_verdict,
            "1d_k64_mean_retention_code_to_myth": round(ret_c2m, 4),
            "1d_k64_mean_retention_myth_to_code": round(ret_m2c, 4),
            "1d_mean_code_var_in_myth_top256_pts": round(mean_c_in_m, 4),
        },
        "sec_1a_form_code": form_code,
        "sec_1a_full_d_spectra_code": full_d_spectra,
        "sec_1a_form_myth": form_myth,
        "sec_1b_shared_or_private_axis": axis_1b,
        "sec_1c_ast_regression": reg_1c,
        "sec_1d_code_against_prose": cross_1d,
        "sec_1e_training_target": sec_1e,
        "item2d_prose_frames_check": prose_2d_check,
        "elapsed_sec": round(time.time() - t0, 2),
    }
    sha = cu_mod.check_privacy_and_write(rep, out_p)
    print(f"\n[CODE_SHAPE_PORTRAIT DONE] 1b={axis_verdict} ({mean_pc1_all:.3f} vs {mean_pc1_null:.3f}) | 1d={xdom_verdict} (c2m={ret_c2m:.2f}x m2c={ret_m2c:.2f}x c_in_m256={mean_c_in_m:.3f}) | f2_PR_ceil={f2_pr_ceil_by_d} (mean={f2_pr_ceil_mean}) | elapsed={rep['elapsed_sec']:.1f}s | sha={sha[:12]}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description="CODE SHAPE PORTRAIT (CPU only)")
    ap.add_argument("--mode", choices=("self_test", "run"), required=True)
    ap.add_argument("--frames-pack", default="/tmp/livesync_dreamer/data/live_sync_frames_pack.npz")
    ap.add_argument("--cache-dir", default="")
    ap.add_argument("--scaleup-dir", default="")
    ap.add_argument("--sec41-dir", default="")
    ap.add_argument("--out-json", default="")
    args = ap.parse_args()
    if args.mode == "self_test":
        mode_self_test()
    else:
        mode_run(args)


if __name__ == "__main__":
    main()
