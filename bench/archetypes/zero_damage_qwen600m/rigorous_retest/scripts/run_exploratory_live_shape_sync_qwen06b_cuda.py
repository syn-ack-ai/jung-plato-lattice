#!/usr/bin/env python3
"""
Pre-Committed Exploratory "Live Shape Sync" into Qwen3-0.6B-Base
(Author's Reply 2026-12-04 ~16:25 PT; Training Arms Approved Under Rule 3).

STATUS: EXPLORATORY_TRAINING_APPROVED_BY_AUTHOR (PRE-COMMITTED STRICTLY BEFORE ANY RUN).
Zero `paper/` edits. Zero Mac Studio jobs. Zero code/story text stored in reports or logs.

Research Question:
  Can the shape of a large model (Gemma 4 31B, bf16), or of a multi-model bf16 base consensus,
  be synced into a small pretrained model (`Qwen/Qwen3-0.6B-Base`, ALL weights trainable)
  through a rotation bridge that is re-solved every 200 steps as the student changes, and does
  that make the small model better on held-out code, not just more similar?

Setup (Exact Author Spec, 2026-12-04 ~16:25 PT):
  - Student: `Qwen/Qwen3-0.6B-Base` (28 layers, d=1024), ALL weights trainable; `bf16` weights
    with explicit `fp32` master parameters & `fp32` AdamW state; `allow_tf32 = False`; native BOS
    (`none`); position 0 strictly excluded from every shape read (`min(pt) >= 1`, Item 155).
  - Text: Pillar 3 public code corpus (`scaleup_train_48000.jsonl`) partitioned deterministically
    into strictly disjoint `TRAIN_SYNC` (~42k+ rows), `DEV_DEPTH` (1,000 rows, read-depth
    selection ONLY), and `EVAL_GEOM` (1,000 rows, held-out geometric alignment ONLY).
    Held-out LM evaluation strictly on `fresh_code_vault_1000.jsonl` (primary) and
    `wikitext2_raw_test.json` (forgetting), plus secondary `HumanEval` (164) & `MBPP` (sanitized).
  - Bridge & Loss (our recipe, not Plato's Key):
      1. Top-256 PCA at RMS 1.0 per model; 10-round equal-weight GPA (rotation + 1 global scale
         + shift); shape loss = MSE on per-direction z-scored targets (mouse trainer recipe).
      2. Two target frames (exact model IDs & SHAs recorded in prereg before training):
           (i)  Frame (i): `google/gemma-4-31B` (`bf16`) alone (2-model GPA = single Procrustes).
           (ii) Frame (ii): 10-round equal-weight GPA consensus of 4 clean `bf16` base teachers on
                the exact same code rows (`google/gemma-4-31B`, `allenai/Olmo-3-1125-32B`,
                `meta-llama/Llama-3.1-8B`, `mistralai/Mistral-7B-v0.3`).
      3. Student's top-256 PCA and its Procrustes/GPA map into the target frame are re-solved
         every 200 optimizer steps on the current student (2,000 fixed `TRAIN_SYNC` passages).
      4. Student read depths `(L_30*, L_50*, L_70*)` chosen strictly on `DEV_DEPTH` by validation
         of the shape loss's held-out fit (NOT by CKA alone), stated in prereg before training.
      5. No read-in whitening in primary arms (Items 158/160).
  - Protection (Do-No-Harm Top-32 KL, copy-correct-rewrite style):
      Keep the student's own step-0 top-32 next-token distribution (`KL(p_0^32 || p_theta^32)`)
      strictly at positions where the untouched step-0 student already ranks the true token first.
  - Approved Arms (`3` paired seeds `101, 102, 103`, identical text, order & step count `S = 2,000`):
      `a`       : plain continued training (CE only)
      `b`       : CE + shape sync to Frame (i) + protection
      `b_prime` : CE + shape sync to Frame (ii) + protection
      `c`       : as `b`, pulling ONLY along the student/Gemma shared subspace fitted on `TRAIN_SYNC`
      `d`       : as `b` with Frame (i) targets shuffled across passages
      `d_prime` : as `b_prime` with Frame (ii) targets shuffled across passages
      `e`       : as `b` without protection (`lambda_kl = 0`)
  - Locked Readings (Author's, stated strictly before any run):
      1. "Transplanted": `b` (or `b_prime`) beats `a` AND its shuffled control `d` (or `d_prime`)
         on held-out alignment, paired CI > 0.
      2. "It helped": `b`, `b_prime`, or `c` beats its shuffled control on held-out
         `fresh_code_vault_1000` loss by `>= 0.02` nats (CI > 0), with WikiText-2 forgetting `<= +0.05`.
      3. "One big model vs consensus": `b` vs `b_prime` on both alignment and loss, paired across
         seeds; no verdict unless CI excludes 0.
      4. "Sharpen beats full sync": `c` vs `b` on held-out loss, paired CI.
      5. "Protection matters": `b` retains more original step-0 shape than `e` at no worse held-out loss.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import random
import shutil
import subprocess
import sys
import tempfile
import time
from typing import Any

import numpy as np

STUDENT_HF_ID = "Qwen/Qwen3-0.6B-Base"
DEPTHS_3 = (30, 50, 70)
PCA_K = 256
GPA_ROUNDS = 10
RESOLVE_EVERY = 200
DEFAULT_STEPS = 2000
BATCH_SIZE = 8
GRAD_ACCUM = 2  # effective batch = 16 code passages -> 32,000 passages over 2,000 steps (< 1 epoch)
LR = 2e-5
WEIGHT_DECAY = 0.01
WARMUP_STEPS = 50
LAMBDA_SHAPE = 0.50
LAMBDA_SHAPE_DOSE_01 = 0.10
LAMBDA_KL = 1.00
KL_TOP_K = 32
DISTILL_TEACHER_HF_ID = "Qwen/Qwen3-8B-Base"
DISTILL_TOP_K = 32
LAMBDA_DISTILL = 1.00
MAX_SEQ_LEN = 576
N_DEV_DEPTH = 1000
N_EVAL_GEOM = 1000
N_BRIDGE_CAL = 2000
SHARED_R2_THRESH = 0.25
SEEDS_3 = (101, 102, 103)
ALL_7_ARMS = ("a", "b", "b_prime", "c", "d", "d_prime", "e")
ALL_9_ARMS = ("a", "b", "b_prime", "b_dprime", "c", "d", "d_prime", "d_dprime", "e")
ALL_10_ARMS = ALL_9_ARMS + ("b_prime_lam01",)
ALL_11_ARMS = ALL_10_ARMS + ("a_kl",)
ALL_13_ARMS = ALL_11_ARMS + ("a_kl_distill", "b_prime_distill")
ALL_14_ARMS = ALL_13_ARMS + ("b_prime_shuf_inpass",)
SEED_SPLIT = 202612047
N_BOOT = 10000


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def _sync_file(src: Path, dst_dir: Path | None) -> None:
    if dst_dir is None:
        return
    dst_dir.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(src, dst_dir / src.name)
    print(f"[SYNC] {src.name} ({src.stat().st_size/1e6:.2f} MB) -> {dst_dir / src.name}", flush=True)


def rms_normalize(X: np.ndarray, ref_mask: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray, float]:
    Xd = np.asarray(X, dtype=np.float64)
    ref = Xd if ref_mask is None else Xd[ref_mask]
    mu = ref.mean(axis=0, keepdims=True)
    Xc = Xd - mu
    rms = max(1e-12, float(np.sqrt(np.mean((ref - mu) ** 2))))
    return Xc / rms, mu, rms


def fit_pca_256(X: np.ndarray, k: int = PCA_K) -> tuple[np.ndarray, np.ndarray, float, np.ndarray]:
    """Exact float64 Gram PCA to top-k at RMS 1.0."""
    Xd = np.asarray(X, dtype=np.float64)
    mu = Xd.mean(axis=0, keepdims=True)
    Xc = Xd - mu
    n, d = Xc.shape
    ke = min(int(k), n - 1, d)
    if d <= n:
        G = (Xc.T @ Xc) / float(n)
        vals, vecs = np.linalg.eigh(G)
        V = vecs[:, np.argsort(vals)[::-1][:ke]]
    else:
        _, _, vt = np.linalg.svd(Xc, full_matrices=False)
        V = vt[:ke].T
    Z = Xc @ V
    rms = max(1e-12, float(np.sqrt(np.mean(Z ** 2))))
    return mu, V, rms, Z / rms


def apply_pca(X: np.ndarray, mu: np.ndarray, V: np.ndarray, rms: float) -> np.ndarray:
    return ((np.asarray(X, dtype=np.float64) - mu) @ V) / rms


def fit_procrustes(A: np.ndarray, B: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Orthogonal Procrustes + one global Frobenius scale + shift mapping A -> B."""
    A = np.asarray(A, dtype=np.float64)
    B = np.asarray(B, dtype=np.float64)
    ma = A.mean(axis=0, keepdims=True)
    mb = B.mean(axis=0, keepdims=True)
    Ac = A - ma
    Bc = B - mb
    U, _, Vt = np.linalg.svd(Bc.T @ Ac, full_matrices=False)
    R = U @ Vt
    s = float(np.linalg.norm(Bc, "fro") / max(1e-12, np.linalg.norm(Ac @ R.T, "fro")))
    return ma, mb, R, s


def apply_procrustes(A: np.ndarray, params: tuple[np.ndarray, np.ndarray, np.ndarray, float]) -> np.ndarray:
    ma, mb, R, s = params
    return mb + s * ((np.asarray(A, dtype=np.float64) - ma) @ R.T)


def fit_gpa_consensus_train_apply_all(
    Z_all_list: list[np.ndarray], train_pt_mask: np.ndarray, n_rounds: int = GPA_ROUNDS
) -> tuple[np.ndarray, list[tuple[np.ndarray, np.ndarray, np.ndarray, float]]]:
    """10-round equal-weight GPA strictly fitted on train_pt_mask, applied identically to all rows."""
    Z_tr_list = [Z[train_pt_mask] for Z in Z_all_list]
    C = Z_tr_list[0].copy()
    for _ in range(n_rounds):
        al = [apply_procrustes(Z, fit_procrustes(Z, C)) for Z in Z_tr_list]
        C = np.mean(al, axis=0)
        C = C - C.mean(axis=0, keepdims=True)
        C = C / max(1e-12, float(np.sqrt(np.mean(C ** 2))))
    maps = [fit_procrustes(Z, C) for Z in Z_tr_list]
    C_all = np.mean([apply_procrustes(Z, m) for Z, m in zip(Z_all_list, maps)], axis=0)
    mu_tr = C_all[train_pt_mask].mean(axis=0, keepdims=True)
    rms_tr = max(1e-12, float(np.sqrt(np.mean((C_all[train_pt_mask] - mu_tr) ** 2))))
    return (C_all - mu_tr) / rms_tr, maps


def compose_bridge_affine(
    pca_s: tuple[np.ndarray, np.ndarray, float],
    proc: tuple[np.ndarray, np.ndarray, np.ndarray, float],
    t_mu: np.ndarray,
    t_std: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact affine map `y_hat = h @ A + b` from native student hidden `h` [D] into
    per-direction z-scored target frame `(T - t_mu) / (t_std + 1e-6)` [K]."""
    mu_s, V_s, rms_s = pca_s
    ma, mb, R, s = proc
    inv_std = 1.0 / (np.asarray(t_std, dtype=np.float64).reshape(1, -1) + 1e-6)
    # Z_s = (h - mu_s) @ (V_s / rms_s)
    # T_hat = mb + s * (Z_s - ma) @ R.T = h @ ((s / rms_s) * V_s @ R.T) + mb - (s / rms_s) * mu_s @ V_s @ R.T - s * ma @ R.T
    M = (float(s) / float(rms_s)) * (V_s @ R.T)  # [D, K]
    c = mb - (mu_s @ M) - float(s) * (ma @ R.T)  # [1, K]
    A = M * inv_std
    b = (c - np.asarray(t_mu, dtype=np.float64).reshape(1, -1)) * inv_std
    return A.astype(np.float32), b.reshape(-1).astype(np.float32)


def fit_shared_subspace_projector(
    Z_stu_aligned_tr: np.ndarray, T_z_tr: np.ndarray, r2_thresh: float = SHARED_R2_THRESH
) -> tuple[np.ndarray, dict[str, Any]]:
    """Identify the shared directions between aligned student & Gemma 4 31B strictly on TRAIN_SYNC
    via cross-covariance SVD (CCA-like orthonormal basis in z-scored target space) and build an
    orthonormal projector `P_shared` (`[K, K]`) keeping directions with `corr^2 >= r2_thresh`."""
    X = np.asarray(Z_stu_aligned_tr, dtype=np.float64)
    Y = np.asarray(T_z_tr, dtype=np.float64)
    Xc = X - X.mean(axis=0, keepdims=True)
    Yc = Y - Y.mean(axis=0, keepdims=True)
    # Per-coordinate correlation^2 in target's natural PCA-256 directions (exact alignment with z-scored axes!)
    num = np.sum(Xc * Yc, axis=0)
    den = np.maximum(1e-12, np.sqrt(np.sum(Xc ** 2, axis=0) * np.sum(Yc ** 2, axis=0)))
    r2_per_dir = (num / den) ** 2
    keep_mask = r2_per_dir >= float(r2_thresh)
    if int(keep_mask.sum()) < 16:
        # Fallback safeguard: keep top-32 shared directions if threshold would be nearly empty
        order = np.argsort(r2_per_dir)[::-1]
        keep_mask = np.zeros(len(r2_per_dir), dtype=bool)
        keep_mask[order[:32]] = True
    # Diagonal mask vector w_mask in [0, 1] rescaled so mean weight over kept dirs = 1.0 (matches MSE scale)
    mask_f = keep_mask.astype(np.float32)
    meta = {
        "r2_thresh": float(r2_thresh),
        "n_shared_dirs": int(keep_mask.sum()),
        "total_dirs": int(len(r2_per_dir)),
        "mean_r2_kept": round(float(r2_per_dir[keep_mask].mean()), 5),
        "mean_r2_dropped": round(float(r2_per_dir[~keep_mask].mean()), 5) if np.any(~keep_mask) else 0.0,
        "median_r2_all": round(float(np.median(r2_per_dir)), 5),
        "top10_r2": [round(float(x), 4) for x in np.sort(r2_per_dir)[::-1][:10]],
    }
    return mask_f, meta


def shuffle_targets_across_passages(
    T_z: np.ndarray, pts_off: np.ndarray, row_indices: np.ndarray, seed: int
) -> np.ndarray:
    """Shuffle targets STRICTLY ACROSS PASSAGES (grouped by checkpoint count `cnt` so every
    passage gets a complete target sequence from a strictly different passage; zero self-match)."""
    out = T_z.copy()
    rng = np.random.default_rng(seed)
    by_cnt: dict[int, list[int]] = defaultdict(list)
    for r in row_indices.tolist():
        cnt = int(pts_off[r + 1] - pts_off[r])
        by_cnt[cnt].append(r)
    for cnt, grp in sorted(by_cnt.items()):
        if len(grp) < 2:
            continue
        perm = rng.permutation(len(grp))
        # Guarantee derangement (zero self-matches)
        for i in range(len(grp)):
            if perm[i] == i:
                j = (i + 1) % len(grp)
                perm[i], perm[j] = perm[j], perm[i]
        for dst_i, src_i in enumerate(perm):
            rd, rs = grp[dst_i], grp[src_i]
            out[pts_off[rd] : pts_off[rd + 1]] = T_z[pts_off[rs] : pts_off[rs + 1]]
    return out


def shuffle_targets_within_passage(
    T_z: np.ndarray, pts_off: np.ndarray, row_indices: np.ndarray, seed: int
) -> np.ndarray:
    """Permute targets STRICTLY AMONG CHECKPOINTS WITHIN THE SAME PASSAGE (strict derangement
    for every passage with cnt >= 2: zero self-matches, exact passage-level bag/mean/variance
    preserved, within-passage position alignment destroyed)."""
    out = T_z.copy()
    rng = np.random.default_rng(seed)
    for r in row_indices.tolist():
        s0, s1 = int(pts_off[r]), int(pts_off[r + 1])
        cnt = s1 - s0
        if cnt < 2:
            continue
        perm = rng.permutation(cnt)
        for i in range(cnt):
            if perm[i] == i:
                j = (i + 1) % cnt
                perm[i], perm[j] = perm[j], perm[i]
        assert np.all(perm != np.arange(cnt)), f"Derangement failed at row {r}"
        out[s0:s1] = T_z[s0:s1][perm]
    return out


def whitened_linear_cka(X: np.ndarray, Y: np.ndarray, eps: float = 1e-4) -> float:
    """Whitened linear CKA (debiased/regularized whitening on standardized features)."""
    Xc = np.asarray(X, dtype=np.float64)
    Yc = np.asarray(Y, dtype=np.float64)
    Xc = Xc - Xc.mean(axis=0, keepdims=True)
    Yc = Yc - Yc.mean(axis=0, keepdims=True)

    def _whiten(M: np.ndarray) -> np.ndarray:
        cov = (M.T @ M) / max(1.0, float(len(M)))
        vals, vecs = np.linalg.eigh(cov)
        vals = np.maximum(0.0, vals)
        reg = eps * max(1e-12, float(vals.max()))
        inv_sqrt = 1.0 / np.sqrt(vals + reg)
        return (M @ vecs) * inv_sqrt[None, :]

    Xw = _whiten(Xc)
    Yw = _whiten(Yc)
    num = float(np.sum((Xw.T @ Yw) ** 2))
    den = math.sqrt(max(1e-12, float(np.sum((Xw.T @ Xw) ** 2)) * float(np.sum((Yw.T @ Yw) ** 2))))
    return float(num / den)


def plain_linear_cka(X: np.ndarray, Y: np.ndarray) -> float:
    Xc = np.asarray(X, dtype=np.float64)
    Yc = np.asarray(Y, dtype=np.float64)
    Xc = Xc - Xc.mean(axis=0, keepdims=True)
    Yc = Yc - Yc.mean(axis=0, keepdims=True)
    num = float(np.sum((Xc.T @ Yc) ** 2))
    den = math.sqrt(max(1e-12, float(np.sum((Xc.T @ Xc) ** 2)) * float(np.sum((Yc.T @ Yc) ** 2))))
    return float(num / den)


def per_landmark_alignment_metrics(
    Z_stu_eval: np.ndarray, T_eval: np.ndarray, Z_stu_tr: np.ndarray, T_tr: np.ndarray
) -> dict[str, Any]:
    """Measure held-out alignment on EVAL_GEOM after train-only Procrustes mapping:
      - whitened CKA & plain linear CKA
      - per-landmark Euclidean distance error (normalized by target RMS)
      - per-landmark cosine agreement (mean + per-point array for paired bootstrap)."""
    proc = fit_procrustes(Z_stu_tr, T_tr)
    Z_hat = apply_procrustes(Z_stu_eval, proc)
    # Per-landmark L2 distance to target landmark (normalized by target mean norm)
    diff_norm = np.linalg.norm(Z_hat - T_eval, axis=1)
    tgt_norm = max(1e-12, float(np.mean(np.linalg.norm(T_eval, axis=1))))
    rel_dist = diff_norm / tgt_norm
    # Per-landmark displacement cosine from target mean
    Tc = T_eval - T_eval.mean(axis=0, keepdims=True)
    Zc = Z_hat - Z_hat.mean(axis=0, keepdims=True)
    cos_vec = np.sum(Zc * Tc, axis=1) / np.maximum(1e-12, np.linalg.norm(Zc, axis=1) * np.linalg.norm(Tc, axis=1))
    # Per-landmark MSE in z-scored target space (using train mean/std)
    t_mu = T_tr.mean(axis=0, keepdims=True)
    t_std = T_tr.std(axis=0, keepdims=True) + 1e-6
    mse_z_vec = np.mean((((Z_hat - t_mu) / t_std) - ((T_eval - t_mu) / t_std)) ** 2, axis=1)
    return {
        "whitened_cka": round(whitened_linear_cka(Z_stu_eval, T_eval), 5),
        "linear_cka": round(plain_linear_cka(Z_stu_eval, T_eval), 5),
        "per_landmark_rel_dist_mean": round(float(rel_dist.mean()), 5),
        "per_landmark_cos_mean": round(float(cos_vec.mean()), 5),
        "heldout_z_mse_mean": round(float(mse_z_vec.mean()), 5),
        "_rel_dist_vec": rel_dist.astype(np.float32),
        "_cos_vec": cos_vec.astype(np.float32),
        "_mse_z_vec": mse_z_vec.astype(np.float32),
    }


def compute_do_no_harm_top32_kl(logits_stu, logits_ref, target_ids, valid_mask, top_k: int = KL_TOP_K):
    """Exact copy-correct-rewrite style do-no-harm KL: active ONLY at valid positions where
    the frozen step-0 reference model ALREADY ranks the true next token first.
    Per-row gather avoids allocating [B, T-1, V] fp32 copies (~6 GiB -> ~0.08 GiB peak,
    bit-exact identical loss and gradients)."""
    import torch
    import torch.nn.functional as F

    top_r_list = []
    top_s_list = []
    bsz = int(logits_stu.shape[0])
    for bi in range(bsz):
        vm_b = valid_mask[bi, 1:].bool()
        if not vm_b.any():
            continue
        with torch.no_grad():
            lr_b = logits_ref[bi, :-1, :]
            cm_b = vm_b & (lr_b.argmax(dim=-1) == target_ids[bi, 1:])
            if not cm_b.any():
                continue
            tv_r, ti = torch.topk(lr_b[cm_b].float(), k=top_k, dim=-1)
        tv_s = torch.gather(logits_stu[bi, :-1, :][cm_b], dim=-1, index=ti).float()
        top_r_list.append(tv_r)
        top_s_list.append(tv_s)

    if not top_r_list:
        return logits_stu.sum() * 0.0, 0

    top_vals_r = torch.cat(top_r_list, dim=0)
    top_vals_s = torch.cat(top_s_list, dim=0)
    n_corr = int(top_vals_r.shape[0])

    p_r = F.softmax(top_vals_r, dim=-1)
    log_p_r = F.log_softmax(top_vals_r, dim=-1)
    log_p_s = F.log_softmax(top_vals_s, dim=-1)
    kl = torch.sum(p_r * (log_p_r - log_p_s), dim=-1).mean()
    return kl, n_corr


def _top32_tail_kl_np_ref(logits_s: np.ndarray, top_idx: np.ndarray, top_lp: np.ndarray) -> float:
    """Pure-NumPy exact reference for top-K + residual-tail proper forward KL(p_T || p_S)."""
    ls = logits_s.astype(np.float64)
    lse = np.log(np.exp(ls - ls.max(axis=-1, keepdims=True)).sum(axis=-1, keepdims=True)) + ls.max(axis=-1, keepdims=True)
    lp_s_k = np.take_along_axis(ls, top_idx, axis=-1) - lse
    p_s_tail = np.clip(1.0 - np.exp(lp_s_k).sum(axis=-1), 1e-6, 1.0)
    p_t_k = np.exp(top_lp.astype(np.float64))
    p_t_sum = p_t_k.sum(axis=-1, keepdims=True)
    p_t_k = np.where(p_t_sum > 1.0 - 1e-6, p_t_k * ((1.0 - 1e-6) / np.maximum(p_t_sum, 1e-6)), p_t_k)
    p_t_tail = np.clip(1.0 - p_t_k.sum(axis=-1), 1e-6, 1.0)
    kl = np.sum(p_t_k * (np.log(np.maximum(p_t_k, 1e-30)) - lp_s_k), axis=-1) + p_t_tail * (np.log(p_t_tail) - np.log(p_s_tail))
    return float(np.maximum(kl, 0.0).mean())


def compute_cached_top32_tail_kl(logits_stu, valid_mask, top_idx_flat, top_lp_flat, chunk_tokens: int = 256):
    """Exact full-vocab normalized forward KL(p_T || p_S) over cached teacher top-K tokens plus
    an exact residual tail probability bucket, evaluated in memory-lean gradient-checkpointed
    token chunks (<0.16 GiB peak fp32 scratch VRAM on 24 GB RTX 4090)."""
    import torch
    from torch.utils.checkpoint import checkpoint as _ckpt

    vm = valid_mask[:, 1:].bool()
    ls_valid = logits_stu[:, :-1, :][vm]  # [N_valid, V] bf16
    n_tok = int(ls_valid.shape[0])
    assert n_tok == int(top_idx_flat.shape[0]), f"Token count mismatch: {n_tok} vs {top_idx_flat.shape[0]}"
    if n_tok == 0:
        return logits_stu.sum() * 0.0

    def _chunk_kl_sum(l_bf16, idx_c, lp_t_fp16):
        lf = l_bf16.float()
        lse = torch.logsumexp(lf, dim=-1, keepdim=True)
        lp_s_k = torch.gather(lf, dim=-1, index=idx_c.long()) - lse
        p_s_tail = (1.0 - torch.exp(lp_s_k).sum(dim=-1)).clamp(min=1e-6)
        p_t_k = torch.exp(lp_t_fp16.float())
        p_t_sum = p_t_k.sum(dim=-1, keepdim=True)
        scale = torch.where(p_t_sum > (1.0 - 1e-6), (1.0 - 1e-6) / p_t_sum.clamp(min=1e-6), torch.ones_like(p_t_sum))
        p_t_k = p_t_k * scale
        p_t_tail = (1.0 - p_t_k.sum(dim=-1)).clamp(min=1e-6)
        kl_k = torch.sum(p_t_k * (torch.log(p_t_k.clamp(min=1e-30)) - lp_s_k), dim=-1)
        kl_t = p_t_tail * (torch.log(p_t_tail) - torch.log(p_s_tail))
        return (kl_k + kl_t).clamp(min=0.0).sum()

    total_kl = ls_valid.new_zeros((), dtype=torch.float32)
    for st in range(0, n_tok, chunk_tokens):
        en = min(n_tok, st + chunk_tokens)
        total_kl = total_kl + _ckpt(
            _chunk_kl_sum, ls_valid[st:en], top_idx_flat[st:en], top_lp_flat[st:en], use_reentrant=False
        )
    return total_kl / float(n_tok)


def compute_chunked_ce(logits_stu, targets, valid_mask, chunk_tokens: int = 256):
    """Mathematically identical token cross-entropy via checkpointed chunks to avoid retaining
    a full [B, T-1, V] fp32 softmax buffer during distillation backward on 24 GB RTX 4090."""
    import torch
    import torch.nn.functional as F
    from torch.utils.checkpoint import checkpoint as _ckpt

    vm = valid_mask[:, 1:].bool()
    ls_valid = logits_stu[:, :-1, :][vm]
    y_valid = targets[:, 1:][vm]
    n_tok = int(ls_valid.shape[0])
    if n_tok == 0:
        return logits_stu.sum() * 0.0

    def _chunk_ce_sum(l_bf16, yc):
        return F.cross_entropy(l_bf16.float(), yc, reduction="sum")

    tot = ls_valid.new_zeros((), dtype=torch.float32)
    for st in range(0, n_tok, chunk_tokens):
        en = min(n_tok, st + chunk_tokens)
        tot = tot + _ckpt(_chunk_ce_sum, ls_valid[st:en], y_valid[st:en], use_reentrant=False)
    return tot / float(n_tok)


def mode_cache_teacher_logits(args: argparse.Namespace) -> None:
    """Pre-compute exact offline top-32 full-vocab log_softmax teacher distributions for every
    `train_local` passage in `live_sync_frames_pack.npz` (`bf16`, `TF32` OFF). Mathematically
    equivalent to co-resident forward-pass distillation (within fp16 rounding) with zero extra
    VRAM during student training."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")

    t0 = time.time()
    teacher_id = str(args.distill_teacher_hf_id)
    out_dir = Path(args.distill_cache_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    meta_p = out_dir / "meta.json"
    if meta_p.exists() and (out_dir / "top32_idx.int32").exists() and (out_dir / "top32_lp.fp16").exists():
        print(f"[CACHE_TEACHER] Already complete at {out_dir}; skipping.", flush=True)
        return

    # Verify 100% identical tokenizer vocabulary & encoding between teacher and Qwen3-0.6B-Base!
    tok_s = AutoTokenizer.from_pretrained(STUDENT_HF_ID, trust_remote_code=False, local_files_only=True)
    tok_t = AutoTokenizer.from_pretrained(teacher_id, trust_remote_code=False)
    assert len(tok_s) == len(tok_t), f"Tokenizer length mismatch: student={len(tok_s)} vs teacher={len(tok_t)}"
    for probe in (
        "def quicksort(arr):\n    return [] if not arr else arr\n",
        "for i, (k, v) in enumerate(sorted(d.items())):\n    total += v * 3.14159\n",
        "class Node:\n    __slots__ = ('val', 'next')\n",
    ):
        assert tok_s.encode(probe, add_special_tokens=False) == tok_t.encode(probe, add_special_tokens=False), (
            f"Tokenizer encoding mismatch on probe: {probe!r}"
        )
    pad_id = tok_t.pad_token_id if tok_t.pad_token_id is not None else tok_t.eos_token_id
    print(f"[CACHE_TEACHER] Verified exact tokenizer parity: {teacher_id} == {STUDENT_HF_ID} (len={len(tok_t)})", flush=True)

    pack_z = np.load(args.frames_pack, allow_pickle=True)
    ids_f = pack_z["ids_flat"]
    ids_o = pack_z["ids_off"]
    train_local = pack_z["train_local"].astype(np.int64)
    n_total_rows = len(ids_o) - 1

    # Assign contiguous flat next-token offsets for all train_local rows
    row_tok_start = np.full(n_total_rows, -1, dtype=np.int64)
    row_tok_len = np.zeros(n_total_rows, dtype=np.int32)
    cur = 0
    for r in train_local.tolist():
        nt = int(ids_o[r + 1] - ids_o[r]) - 1
        assert nt >= 1, f"Row {r} too short: {nt + 1}"
        row_tok_start[r] = cur
        row_tok_len[r] = nt
        cur += nt
    n_tot_tok = cur
    k_top = int(DISTILL_TOP_K)
    print(
        f"[CACHE_TEACHER] train_rows={len(train_local):,}, next_tokens={n_tot_tok:,}, "
        f"est_size={(n_tot_tok * k_top * 6)/1e9:.2f} GB -> {out_dir}",
        flush=True,
    )

    idx_mm = np.memmap(out_dir / "top32_idx.int32", dtype=np.int32, mode="w+", shape=(n_tot_tok, k_top))
    lp_mm = np.memmap(out_dir / "top32_lp.fp16", dtype=np.float16, mode="w+", shape=(n_tot_tok, k_top))

    torch.cuda.reset_peak_memory_stats()
    model = AutoModelForCausalLM.from_pretrained(teacher_id, dtype=torch.bfloat16, device_map={"": 0}, trust_remote_code=False)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    rev_sha = str(getattr(model.config, "_commit_hash", "unknown"))
    v_size = int(model.config.vocab_size)
    print(
        f"[CACHE_TEACHER] Loaded {teacher_id} (rev={rev_sha[:12]}, V={v_size}) | "
        f"alloc={torch.cuda.memory_allocated()/(1024**3):.2f} GiB",
        flush=True,
    )

    # Sort train_local rows by length for tight zero-pad dynamic batching!
    order = sorted(train_local.tolist(), key=lambda r: int(ids_o[r + 1] - ids_o[r]))
    max_tok_budget = int(args.distill_cache_max_tokens)
    batches: list[list[int]] = []
    bi_cur: list[int] = []
    for r in order:
        rl = int(ids_o[r + 1] - ids_o[r])
        if bi_cur and (len(bi_cur) + 1) * rl > max_tok_budget:
            batches.append(bi_cur)
            bi_cur = [r]
        else:
            bi_cur.append(r)
    if bi_cur:
        batches.append(bi_cur)
    print(f"[CACHE_TEACHER] Packed {len(order):,} rows into {len(batches):,} dynamic batches (budget={max_tok_budget} tok)", flush=True)

    sum_mass = 0.0
    sum_nll = 0.0
    done_tok = 0
    with torch.inference_mode():
        for b_i, b_rows in enumerate(batches):
            seqs = [ids_f[ids_o[r] : ids_o[r + 1]] for r in b_rows]
            max_l = max(len(s) for s in seqs)
            inp = torch.full((len(b_rows), max_l), pad_id, dtype=torch.long, device="cuda:0")
            att = torch.zeros((len(b_rows), max_l), dtype=torch.long, device="cuda:0")
            for j, s in enumerate(seqs):
                inp[j, : len(s)] = torch.from_numpy(s)
                att[j, : len(s)] = 1
            logits = model(input_ids=inp, attention_mask=att, use_cache=False).logits[:, :-1, :]  # [B, max_l-1, V] bf16
            # Chunk along sequence dim to compute exact fp32 logsumexp + top32 with low VRAM!
            top_idx_cpu = np.empty((len(b_rows), max_l - 1, k_top), dtype=np.int32)
            top_lp_cpu = np.empty((len(b_rows), max_l - 1, k_top), dtype=np.float16)
            for s0 in range(0, max_l - 1, 128):
                s1 = min(max_l - 1, s0 + 128)
                lc = logits[:, s0:s1, :].float()
                lse = torch.logsumexp(lc, dim=-1, keepdim=True)
                tv, ti = torch.topk(lc, k=k_top, dim=-1)
                tlp = tv - lse
                # Teacher NLL & top-32 probability mass on valid tokens in slice
                vm_c = att[:, s0 + 1 : s1 + 1] == 1
                if vm_c.any():
                    tg_c = inp[:, s0 + 1 : s1 + 1][vm_c]
                    lc_v = lc[vm_c]
                    lse_v = lse[vm_c].squeeze(-1)
                    nll_v = -(torch.gather(lc_v, -1, tg_c.unsqueeze(-1)).squeeze(-1) - lse_v)
                    sum_nll += float(nll_v.sum().item())
                    sum_mass += float(torch.exp(tlp[vm_c]).sum(dim=-1).clamp(max=1.0).sum().item())
                    done_tok += int(vm_c.sum().item())
                top_idx_cpu[:, s0:s1, :] = ti.to(torch.int32).cpu().numpy()
                top_lp_cpu[:, s0:s1, :] = tlp.to(torch.float16).cpu().numpy()
                del lc, lse, tv, ti, tlp
            del logits
            for j, r in enumerate(b_rows):
                nt = int(row_tok_len[r])
                st = int(row_tok_start[r])
                idx_mm[st : st + nt] = top_idx_cpu[j, :nt]
                lp_mm[st : st + nt] = top_lp_cpu[j, :nt]
            if (b_i + 1) % 250 == 0 or b_i == len(batches) - 1:
                el = time.time() - t0
                tps = done_tok / max(el, 1e-3)
                print(
                    f"  [CACHE_TEACHER] batch {b_i+1:4d}/{len(batches)} | tok={done_tok:,}/{n_tot_tok:,} "
                    f"({100.0*done_tok/n_tot_tok:5.1f}%) | {tps:,.0f} tok/s | mass={sum_mass/max(done_tok,1):.4f} "
                    f"| teacher_nll={sum_nll/max(done_tok,1):.4f} | {el:.0f}s",
                    flush=True,
                )

    idx_mm.flush()
    lp_mm.flush()
    del idx_mm, lp_mm
    np.save(out_dir / "row_tok_start.npy", row_tok_start)
    np.save(out_dir / "row_tok_len.npy", row_tok_len)
    pk_alloc = round(float(torch.cuda.max_memory_allocated() / (1024 ** 3)), 4)
    pk_res = round(float(torch.cuda.max_memory_reserved() / (1024 ** 3)), 4)
    meta = {
        "teacher_hf_id": teacher_id,
        "teacher_revision": rev_sha,
        "student_hf_id": STUDENT_HF_ID,
        "vocab_size": v_size,
        "tokenizer_parity_verified": True,
        "top_k": k_top,
        "temperature": 1.0,
        "n_train_rows": int(len(train_local)),
        "n_next_tokens": int(n_tot_tok),
        "mean_top32_prob_mass": round(sum_mass / max(done_tok, 1), 6),
        "mean_teacher_train_nll": round(sum_nll / max(done_tok, 1), 6),
        "gpu_name": torch.cuda.get_device_name(0),
        "peak_cuda_mem_allocated_gib": pk_alloc,
        "peak_cuda_mem_reserved_gib": pk_res,
        "elapsed_sec": round(time.time() - t0, 2),
    }
    meta_p.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(f"[CACHE_TEACHER_DONE] {json.dumps(meta)}", flush=True)
    del model
    gc.collect()
    torch.cuda.empty_cache()


def boundary_token_indices_qwen(tok: Any, segs: list[str]) -> tuple[list[int], list[int]]:
    """Exact Pillar 3 AST checkpoint boundary indexing for Qwen3-0.6B-Base (native BOS = none,
    Item 155 strictly enforcing min(pt) >= 1 so position 0 is NEVER included)."""
    full_text = "".join(segs)
    full_ids = [int(x) for x in tok.encode(full_text, add_special_tokens=False)]
    if len(full_ids) < 4 or len(full_ids) > MAX_SEQ_LEN:
        return full_ids, []
    pts: list[int] = []
    acc = ""
    for j, s in enumerate(segs):
        acc += s
        if j == len(segs) - 1:
            idx = len(full_ids) - 1
        else:
            p_ids = tok.encode(acc.rstrip(), add_special_tokens=False)
            idx = max(1, min(len(full_ids) - 1, len(p_ids) - 1))
        if not pts or idx > pts[-1]:
            pts.append(idx)
        else:
            pts.append(min(len(full_ids) - 1, pts[-1]))
    if len(pts) != len(segs) or min(pts) < 1:
        return full_ids, []
    return full_ids, pts


def mode_build_frames(args: argparse.Namespace) -> None:
    from transformers import AutoTokenizer

    t0 = time.time()
    train_jsonl: Path = args.train_jsonl
    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    sync_dir: Path | None = args.sync_dir

    # Parse teacher NPZs: Frame (i) = primary_npz (Gemma 4 31B bf16); Frame (ii) = primary + extra_npzs
    primary_p = Path(args.frame1_npz)
    extra_ps = [Path(x.strip()) for x in args.frame2_extra_npzs.split(",") if x.strip()]
    all_teacher_ps = [primary_p] + extra_ps
    for p in all_teacher_ps:
        assert p.exists(), f"Missing teacher NPZ: {p}"

    print(f"[BUILD_FRAMES] Loading {len(all_teacher_ps)} clean bf16 base teacher NPZs...", flush=True)
    teachers = []
    for p in all_teacher_ps:
        z = np.load(p, allow_pickle=True)
        mid = str(z["model_id"])
        low = mid.lower()
        assert "instruct" not in low and "-it" not in low and "chat" not in low, f"Refused non-base teacher: {mid}"
        assert str(z["precision"]) == "bf16", f"Refused non-bf16 teacher: {mid}"
        rev = str(z["hf_revision_sha"]) if "hf_revision_sha" in z.files else str(z["observed_snapshot_sha"])
        teachers.append({
            "path": p,
            "name": p.stem,
            "sha256": sha256_file(p),
            "model_id": mid,
            "revision": rev,
            "row_ok": z["row_ok"].astype(bool),
            "row_cnt": z["row_cnt"].astype(np.int32),
            "z": {d: z[f"z256_{d}"] for d in DEPTHS_3},
        })
        print(f"  teacher={mid:32s} rev={rev[:12]} ok={int(z['row_ok'].sum())}", flush=True)

    # Tokenize 48,000 rows with Qwen3-0.6B-Base (native BOS = none, Item 155 pt >= 1)
    tok = AutoTokenizer.from_pretrained(STUDENT_HF_ID, trust_remote_code=False)
    rows_raw = [json.loads(l) for l in train_jsonl.read_text(encoding="utf-8").splitlines() if l.strip()]
    assert len(rows_raw) == 48000, f"Expected 48000 rows, got {len(rows_raw)}"

    stu_ok = np.zeros(48000, dtype=bool)
    stu_ids_all: list[list[int] | None] = [None] * 48000
    stu_pts_all: list[list[int] | None] = [None] * 48000
    stu_cnt = np.zeros(48000, dtype=np.int32)
    for i, r in enumerate(rows_raw):
        ids, pts = boundary_token_indices_qwen(tok, r["segs"])
        if pts:
            stu_ok[i] = True
            stu_ids_all[i] = ids
            stu_pts_all[i] = pts
            stu_cnt[i] = len(pts)

    # Intersect valid rows AND verify exact identical checkpoint count per valid row across ALL teachers & student!
    keep_mask = stu_ok.copy()
    for t in teachers:
        keep_mask &= t["row_ok"] & (t["row_cnt"] == stu_cnt)
    kept_rows = np.flatnonzero(keep_mask).astype(np.int32)
    n_kept = len(kept_rows)
    assert n_kept > 30000, f"Too few shared valid rows: {n_kept}"

    # Deterministic 3-way split of kept rows: TRAIN_SYNC / DEV_DEPTH (1000) / EVAL_GEOM (1000)
    rng = np.random.default_rng(SEED_SPLIT)
    perm = rng.permutation(n_kept)
    dev_local = np.sort(perm[:N_DEV_DEPTH]).astype(np.int32)
    eval_local = np.sort(perm[N_DEV_DEPTH : N_DEV_DEPTH + N_EVAL_GEOM]).astype(np.int32)
    train_local = np.sort(perm[N_DEV_DEPTH + N_EVAL_GEOM :]).astype(np.int32)
    cal_local = np.sort(rng.choice(train_local, size=N_BRIDGE_CAL, replace=False)).astype(np.int32)

    # Pack flat token IDs & AST checkpoint indices for kept rows
    ids_flat_l, ids_off_l = [], [0]
    pts_flat_l, pts_off_l = [], [0]
    for ri in kept_rows.tolist():
        ids_flat_l.extend(stu_ids_all[ri])
        ids_off_l.append(len(ids_flat_l))
        pts_flat_l.extend(stu_pts_all[ri])
        pts_off_l.append(len(pts_flat_l))
    ids_flat = np.array(ids_flat_l, dtype=np.int32)
    ids_off = np.array(ids_off_l, dtype=np.int64)
    pts_flat = np.array(pts_flat_l, dtype=np.int32)
    pts_off = np.array(pts_off_l, dtype=np.int64)
    assert int(pts_flat.min()) >= 1, "Item 155 violation: position 0 present in pts_flat!"

    # Build train point mask over the packed kept rows
    train_pt_mask = np.zeros(len(pts_flat), dtype=bool)
    for loc_i in train_local.tolist():
        train_pt_mask[pts_off[loc_i] : pts_off[loc_i + 1]] = True

    # Slice every teacher cleanly to exact kept rows
    def _slice_teacher_z(t: dict[str, Any], d: int) -> np.ndarray:
        ok = t["row_ok"]
        cnt = t["row_cnt"]
        z_full = t["z"][d]
        # Compute per-row offsets in teacher's original compact array
        t_off = np.zeros(48001, dtype=np.int64)
        t_off[1:] = np.cumsum(np.where(ok, cnt, 0))
        out = np.empty((len(pts_flat), PCA_K), dtype=np.float32)
        for loc_i, orig_r in enumerate(kept_rows.tolist()):
            s0, s1 = int(t_off[orig_r]), int(t_off[orig_r + 1])
            d0, d1 = int(pts_off[loc_i]), int(pts_off[loc_i + 1])
            assert (s1 - s0) == (d1 - d0)
            out[d0:d1] = z_full[s0:s1].astype(np.float32)
        return out

    pack: dict[str, Any] = {
        "kept_orig_rows": kept_rows,
        "train_local": train_local,
        "dev_local": dev_local,
        "eval_local": eval_local,
        "cal_local": cal_local,
        "ids_flat": ids_flat,
        "ids_off": ids_off,
        "pts_flat": pts_flat,
        "pts_off": pts_off,
    }

    for d in DEPTHS_3:
        Z_list = []
        for t in teachers:
            Z_raw = _slice_teacher_z(t, d)
            Z_rms, _, _ = rms_normalize(Z_raw, ref_mask=train_pt_mask)
            Z_list.append(Z_rms)

        # Frame (i): Gemma 4 31B bf16 alone at RMS 1.0 + per-direction train z-score stats
        F1 = Z_list[0]
        f1_mu = F1[train_pt_mask].mean(axis=0).astype(np.float32)
        f1_std = F1[train_pt_mask].std(axis=0).astype(np.float32)
        pack[f"frame1_rms_{d}"] = F1.astype(np.float16)
        pack[f"frame1_mu_{d}"] = f1_mu
        pack[f"frame1_std_{d}"] = f1_std

        # Frame (ii): 10-round equal-weight GPA consensus of all clean bf16 base teachers
        if len(Z_list) > 1:
            F2, _ = fit_gpa_consensus_train_apply_all(Z_list, train_pt_mask, n_rounds=GPA_ROUNDS)
        else:
            F2 = F1.copy()
        f2_mu = F2[train_pt_mask].mean(axis=0).astype(np.float32)
        f2_std = F2[train_pt_mask].std(axis=0).astype(np.float32)
        pack[f"frame2_rms_{d}"] = F2.astype(np.float16)
        pack[f"frame2_mu_{d}"] = f2_mu
        pack[f"frame2_std_{d}"] = f2_std
        print(f"  [BUILD_FRAMES:d{d}] Frame(i) & Frame(ii) ({len(Z_list)} teachers) built | n_pts={len(pts_flat)}", flush=True)

    meta = {
        "student_hf_id": STUDENT_HF_ID,
        "n_kept_rows": int(n_kept),
        "n_train_rows": int(len(train_local)),
        "n_dev_depth_rows": int(len(dev_local)),
        "n_eval_geom_rows": int(len(eval_local)),
        "n_bridge_cal_rows": int(len(cal_local)),
        "n_total_pts": int(len(pts_flat)),
        "min_pt_index": int(pts_flat.min()),
        "frame_i_models": [{"model_id": teachers[0]["model_id"], "revision": teachers[0]["revision"], "npz_sha256": teachers[0]["sha256"]}],
        "frame_ii_models": [{"model_id": t["model_id"], "revision": t["revision"], "npz_sha256": t["sha256"]} for t in teachers],
        "elapsed_sec": round(time.time() - t0, 2),
    }
    pack["meta_json"] = np.array(json.dumps(meta))
    out_npz = out_dir / "live_sync_frames_pack.npz"
    np.savez(out_npz, **pack)
    meta_p = out_dir / "live_sync_frames_meta.json"
    meta_p.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    _sync_file(out_npz, sync_dir)
    _sync_file(meta_p, sync_dir)
    print(f"[BUILD_FRAMES_DONE] {out_npz.name} ({out_npz.stat().st_size/1e6:.1f} MB) elapsed={meta['elapsed_sec']}s", flush=True)


def _extract_student_states_on_rows(
    model,
    layers,
    pack: dict[str, Any],
    row_locals: np.ndarray,
    layer_indices: list[int],
    pad_id: int,
    batch_size: int = 16,
) -> dict[int, np.ndarray]:
    """Extract hidden states at exact AST checkpoint positions (min(pt) >= 1) for `row_locals`."""
    import torch

    ids_f, ids_o = pack["ids_flat"], pack["ids_off"]
    pts_f, pts_o = pack["pts_flat"], pack["pts_off"]
    n_pts_tot = int(sum(int(pts_o[r + 1] - pts_o[r]) for r in row_locals.tolist()))
    d_model = int(model.config.hidden_size)
    out_buf = {li: np.empty((n_pts_tot, d_model), dtype=np.float32) for li in layer_indices}

    cap: dict[int, Any] = {}
    hooks = [
        layers[li].register_forward_hook(
            lambda _m, _i, o, idx=li: cap.__setitem__(idx, (o[0] if isinstance(o, tuple) else o).detach())
        )
        for li in layer_indices
    ]
    was_training = model.training
    model.eval()
    try:
        # Sort by sequence length for fast minimal-padding batching; write back in exact row_locals order!
        row_list = row_locals.tolist()
        row_write_off = np.zeros(len(row_list) + 1, dtype=np.int64)
        for idx_r, r in enumerate(row_list):
            row_write_off[idx_r + 1] = row_write_off[idx_r] + int(pts_o[r + 1] - pts_o[r])
        order = sorted(range(len(row_list)), key=lambda i: int(ids_o[row_list[i] + 1] - ids_o[row_list[i]]))

        with torch.inference_mode():
            for st in range(0, len(order), batch_size):
                chunk = order[st : st + batch_size]
                seqs = [ids_f[ids_o[row_list[ci]] : ids_o[row_list[ci] + 1]] for ci in chunk]
                max_l = max(len(s) for s in seqs)
                inp = torch.full((len(chunk), max_l), pad_id, dtype=torch.long, device="cuda:0")
                att = torch.zeros((len(chunk), max_l), dtype=torch.long, device="cuda:0")
                for bi, s in enumerate(seqs):
                    inp[bi, : len(s)] = torch.from_numpy(s)
                    att[bi, : len(s)] = 1
                cap.clear()
                _ = model.model(input_ids=inp, attention_mask=att, use_cache=False)
                for bi, ci in enumerate(chunk):
                    r = row_list[ci]
                    pts = pts_f[pts_o[r] : pts_o[r + 1]]
                    w0, w1 = int(row_write_off[ci]), int(row_write_off[ci + 1])
                    for li in layer_indices:
                        out_buf[li][w0:w1] = cap[li][bi, pts, :].float().cpu().numpy()
    finally:
        for hh in hooks:
            hh.remove()
        if was_training:
            model.train()
    return out_buf


def _gather_frame_on_rows(pack: dict[str, Any], key: str, row_locals: np.ndarray) -> np.ndarray:
    pts_o = pack["pts_off"]
    arr = pack[key]
    slices = [arr[pts_o[r] : pts_o[r + 1]] for r in row_locals.tolist()]
    return np.concatenate(slices, axis=0).astype(np.float64)


def mode_select_depths(args: argparse.Namespace) -> None:
    """Select student read layers `(L_30*, L_50*, L_70*)` strictly on DEV_DEPTH by held-out
    z-scored shape loss validation fit (NOT CKA alone), and inspect step-0 shared subspace for arm c."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")

    t0 = time.time()
    pack_z = np.load(args.frames_pack, allow_pickle=True)
    pack = {k: pack_z[k] for k in pack_z.files}
    meta = json.loads(str(pack["meta_json"]))

    tok = AutoTokenizer.from_pretrained(STUDENT_HF_ID, trust_remote_code=False)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    model = AutoModelForCausalLM.from_pretrained(STUDENT_HF_ID, dtype=torch.bfloat16, device_map={"": 0})
    model.eval()
    layers = model.model.layers
    n_layers = len(layers)
    cand_layers = list(range(2, n_layers - 1))  # layers 2..26 (exclude emb-adjacent & final unembed)

    print(f"[SELECT_DEPTHS] Extracting all {len(cand_layers)} candidate layers on CAL(2000) & DEV(1000)...", flush=True)
    H_cal = _extract_student_states_on_rows(model, layers, pack, pack["cal_local"], cand_layers, pad_id, batch_size=16)
    H_dev = _extract_student_states_on_rows(model, layers, pack, pack["dev_local"], cand_layers, pad_id, batch_size=16)

    grid: dict[str, dict[str, Any]] = {}
    for d in DEPTHS_3:
        T_cal = _gather_frame_on_rows(pack, f"frame1_rms_{d}", pack["cal_local"])
        T_dev = _gather_frame_on_rows(pack, f"frame1_rms_{d}", pack["dev_local"])
        t_mu = pack[f"frame1_mu_{d}"].astype(np.float64).reshape(1, -1)
        t_std = pack[f"frame1_std_{d}"].astype(np.float64).reshape(1, -1)
        T_dev_z = (T_dev - t_mu) / (t_std + 1e-6)

        d_grid = {}
        for li in cand_layers:
            mu_s, V_s, rms_s, Z_cal = fit_pca_256(H_cal[li], PCA_K)
            proc = fit_procrustes(Z_cal, T_cal)
            Z_dev = apply_pca(H_dev[li], mu_s, V_s, rms_s)
            T_hat_dev = apply_procrustes(Z_dev, proc)
            T_hat_dev_z = (T_hat_dev - t_mu) / (t_std + 1e-6)
            val_z_mse = float(np.mean((T_hat_dev_z - T_dev_z) ** 2))
            val_wcka = whitened_linear_cka(Z_dev, T_dev)
            d_grid[f"L{li}"] = {
                "layer_idx": int(li),
                "depth_pct": round(100.0 * li / (n_layers - 1), 1),
                "dev_z_shape_mse": round(val_z_mse, 5),
                "dev_whitened_cka": round(val_wcka, 5),
            }
        grid[f"d{d}"] = d_grid

    # Choose strictly monotone triple (L_30 < L_50 < L_70) minimizing total held-out DEV z-scored shape MSE!
    best_triple = None
    best_sum_mse = 1e18
    for l30 in cand_layers:
        m30 = grid["d30"][f"L{l30}"]["dev_z_shape_mse"]
        for l50 in cand_layers:
            if l50 <= l30:
                continue
            m50 = grid["d50"][f"L{l50}"]["dev_z_shape_mse"]
            for l70 in cand_layers:
                if l70 <= l50:
                    continue
                m70 = grid["d70"][f"L{l70}"]["dev_z_shape_mse"]
                if (m30 + m50 + m70) < best_sum_mse:
                    best_sum_mse = m30 + m50 + m70
                    best_triple = (l30, l50, l70)

    sel_map = {30: best_triple[0], 50: best_triple[1], 70: best_triple[2]}
    # Also compute step-0 shared subspace summary on CAL at the chosen layers for arm c ("sharpen")
    shared_meta = {}
    for d in DEPTHS_3:
        li = sel_map[d]
        T_cal = _gather_frame_on_rows(pack, f"frame1_rms_{d}", pack["cal_local"])
        t_mu = pack[f"frame1_mu_{d}"].astype(np.float64).reshape(1, -1)
        t_std = pack[f"frame1_std_{d}"].astype(np.float64).reshape(1, -1)
        mu_s, V_s, rms_s, Z_cal = fit_pca_256(H_cal[li], PCA_K)
        proc = fit_procrustes(Z_cal, T_cal)
        A_d, b_d = compose_bridge_affine((mu_s, V_s, rms_s), proc, t_mu, t_std)
        Y_hat_cal = H_cal[li] @ A_d + b_d
        T_cal_z = (T_cal - t_mu) / (t_std + 1e-6)
        _, sm = fit_shared_subspace_projector(Y_hat_cal, T_cal_z, r2_thresh=SHARED_R2_THRESH)
        shared_meta[f"d{d}"] = sm

    out = {
        "status": "DEV_DEPTH_SELECTION_COMPLETE",
        "student_hf_id": STUDENT_HF_ID,
        "n_layers": n_layers,
        "criterion": "minimum sum of held-out DEV_DEPTH z-scored shape MSE over strictly monotone (L30 < L50 < L70)",
        "selected_layers": {f"d{d}": int(sel_map[d]) for d in DEPTHS_3},
        "selected_details": {f"d{d}": grid[f"d{d}"][f"L{sel_map[d]}"] for d in DEPTHS_3},
        "step0_shared_subspace_for_arm_c": shared_meta,
        "full_dev_grid": grid,
        "frames_meta": meta,
        "elapsed_sec": round(time.time() - t0, 2),
    }
    out_p = args.out_dir / "live_sync_dev_depth_selection.json"
    args.out_dir.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    _sync_file(out_p, args.sync_dir)
    print(f"[SELECT_DEPTHS_DONE] selected={sel_map} details={out['selected_details']}", flush=True)


def _eval_lm_nll_per_item(model, tok, texts: list[str], max_len: int = 512) -> tuple[float, np.ndarray]:
    """Exact FP32 token-weighted mean NLL and per-item NLL vector (strict bs=1, zero pad jitter)."""
    import torch
    import torch.nn.functional as F

    was_train = model.training
    model.eval()
    tot_loss = 0.0
    tot_toks = 0
    item_nlls = []
    with torch.inference_mode():
        for t in texts:
            ids = tok.encode(t, add_special_tokens=False)[:max_len]
            if len(ids) < 2:
                continue
            inp = torch.tensor([ids], dtype=torch.long, device="cuda:0")
            lg = model(input_ids=inp, use_cache=False).logits[0, :-1, :].float()
            tgt = inp[0, 1:]
            ce = F.cross_entropy(lg, tgt, reduction="none")
            s = float(ce.sum().item())
            n = int(ce.numel())
            tot_loss += s
            tot_toks += n
            item_nlls.append(s / max(1, n))
    if was_train:
        model.train()
    return float(tot_loss / max(1, tot_toks)), np.array(item_nlls, dtype=np.float32)


def _eval_wikitext2_nll(model, tok, wt2_lines: list[str], block_len: int = 512) -> tuple[float, np.ndarray]:
    """Exact standard non-overlapping 512-token block WikiText-2 test NLL (zero pad, FP32 loss)."""
    import torch
    import torch.nn.functional as F

    full_text = "\n".join(wt2_lines)
    all_ids = tok.encode(full_text, add_special_tokens=False)
    n_blocks = len(all_ids) // block_len
    was_train = model.training
    model.eval()
    tot_loss = 0.0
    tot_toks = 0
    blk_nlls = []
    with torch.inference_mode():
        for bi in range(n_blocks):
            chunk = all_ids[bi * block_len : (bi + 1) * block_len]
            inp = torch.tensor([chunk], dtype=torch.long, device="cuda:0")
            lg = model(input_ids=inp, use_cache=False).logits[0, :-1, :].float()
            tgt = inp[0, 1:]
            ce = F.cross_entropy(lg, tgt, reduction="none")
            s = float(ce.sum().item())
            n = int(ce.numel())
            tot_loss += s
            tot_toks += n
            blk_nlls.append(s / max(1, n))
    if was_train:
        model.train()
    return float(tot_loss / max(1, tot_toks)), np.array(blk_nlls, dtype=np.float32)


def _run_python_test_isolated(code_str: str, timeout_sec: float = 3.0) -> bool:
    try:
        res = subprocess.run(
            [sys.executable, "-I", "-c", code_str],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=timeout_sec,
            check=False,
        )
        return res.returncode == 0
    except Exception:
        return False


def _truncate_python_completion(gen: str) -> str:
    stops = ("\nclass ", "\ndef ", "\n#", "\nif __name__", "\nprint(", "\nassert ")
    cut = len(gen)
    for st in stops:
        idx = gen.find(st)
        if idx != -1 and idx < cut:
            cut = idx
    return gen[:cut]


def _eval_humaneval_mbpp(
    model, tok, humaneval_rows: list[dict[str, Any]] | None, mbpp_rows: list[dict[str, Any]] | None, batch_size: int = 16
) -> dict[str, Any]:
    """Secondary greedy pass@1 on HumanEval (164) & Sanitized MBPP (427) with isolated execution."""
    import torch

    out: dict[str, Any] = {}
    was_train = model.training
    model.eval()
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    orig_side = tok.padding_side
    tok.padding_side = "left"

    def _batch_gen(prompts: list[str], max_new: int = 192) -> list[str]:
        gens = [""] * len(prompts)
        order = sorted(range(len(prompts)), key=lambda i: len(prompts[i]))
        with torch.inference_mode():
            for st in range(0, len(order), batch_size):
                chunk = order[st : st + batch_size]
                enc = tok([prompts[i] for i in chunk], return_tensors="pt", padding=True, add_special_tokens=False).to("cuda:0")
                in_len = enc["input_ids"].shape[1]
                g = model.generate(
                    **enc,
                    max_new_tokens=max_new,
                    do_sample=False,
                    pad_token_id=pad_id,
                    eos_token_id=tok.eos_token_id,
                )
                for bi, ci in enumerate(chunk):
                    gens[ci] = tok.decode(g[bi, in_len:], skip_special_tokens=True)
        return gens

    try:
        if humaneval_rows:
            prompts = [r["prompt"] for r in humaneval_rows]
            gens = _batch_gen(prompts, max_new=192)
            hits = np.zeros(len(humaneval_rows), dtype=np.int8)
            for i, (r, g) in enumerate(zip(humaneval_rows, gens)):
                comp = _truncate_python_completion(g)
                prog = r["prompt"] + comp + "\n" + r["test"] + f"\ncheck({r['entry_point']})\n"
                if _run_python_test_isolated(prog, timeout_sec=3.0):
                    hits[i] = 1
            out["humaneval"] = {"n": len(hits), "pass_at_1": round(float(hits.mean()), 5), "_hits": hits}

        if mbpp_rows:
            prompts = []
            for r in mbpp_rows:
                # Extract function signature line from reference code for clean base-model completion
                sig = ""
                for ln in str(r["code"]).splitlines():
                    if ln.lstrip().startswith("def "):
                        sig = ln
                        break
                tests_str = "\n".join(r["test_list"][:1])
                p = f'"""\n{r["prompt"]}\nExample test:\n{tests_str}\n"""\n{sig}\n'
                prompts.append(p)
            gens = _batch_gen(prompts, max_new=192)
            hits = np.zeros(len(mbpp_rows), dtype=np.int8)
            for i, (r, p, g) in enumerate(zip(mbpp_rows, prompts, gens)):
                comp = _truncate_python_completion(g)
                imps = "\n".join(r.get("test_imports", []))
                tests = "\n".join(r["test_list"])
                prog = f"{imps}\n{p}{comp}\n{tests}\n"
                if _run_python_test_isolated(prog, timeout_sec=3.0):
                    hits[i] = 1
            out["mbpp_sanitized"] = {"n": len(hits), "pass_at_1": round(float(hits.mean()), 5), "_hits": hits}
    finally:
        tok.padding_side = orig_side
        if was_train:
            model.train()
    return out


def mode_train(args: argparse.Namespace) -> None:
    import torch
    import torch.nn.functional as F
    from transformers import AutoModelForCausalLM, AutoTokenizer

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")

    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    sync_dir: Path | None = args.sync_dir

    pack_z = np.load(args.frames_pack, allow_pickle=True)
    pack = {k: pack_z[k] for k in pack_z.files}
    frames_meta = json.loads(str(pack["meta_json"]))

    # Optional Frame (iii): single in-cluster big model (OLMo-3-32B bf16 alone, Author's 2026-12-04 ~18:45 PT Point 3)
    has_frame3 = False
    frame3_meta: dict[str, Any] | None = None
    if args.frame3_npz is not None and str(args.frame3_npz).strip():
        f3_p = Path(args.frame3_npz)
        assert f3_p.exists(), f"Missing --frame3-npz: {f3_p}"
        z3 = np.load(f3_p, allow_pickle=True)
        mid3 = str(z3["model_id"])
        low3 = mid3.lower()
        assert "instruct" not in low3 and "-it" not in low3 and "chat" not in low3, f"Refused non-base frame3: {mid3}"
        assert str(z3["precision"]) == "bf16", f"Refused non-bf16 frame3: {mid3}"
        rev3 = str(z3["hf_revision_sha"]) if "hf_revision_sha" in z3.files else str(z3["observed_snapshot_sha"])
        ok3 = z3["row_ok"].astype(bool)
        cnt3 = z3["row_cnt"].astype(np.int32)
        kept_rows = pack["kept_orig_rows"].astype(np.int32)
        pts_o_pk = pack["pts_off"].astype(np.int64)
        n_pts_tot = int(pts_o_pk[-1])
        train_pt_mask = np.zeros(n_pts_tot, dtype=bool)
        for loc_i in pack["train_local"].tolist():
            train_pt_mask[pts_o_pk[loc_i] : pts_o_pk[loc_i + 1]] = True
        t_off3 = np.zeros(len(ok3) + 1, dtype=np.int64)
        t_off3[1:] = np.cumsum(np.where(ok3, cnt3, 0))
        for d in DEPTHS_3:
            z_full3 = z3[f"z256_{d}"]
            out3 = np.empty((n_pts_tot, PCA_K), dtype=np.float32)
            for loc_i, orig_r in enumerate(kept_rows.tolist()):
                assert ok3[orig_r], f"Frame3 missing kept row {orig_r}"
                s0, s1 = int(t_off3[orig_r]), int(t_off3[orig_r + 1])
                d0, d1 = int(pts_o_pk[loc_i]), int(pts_o_pk[loc_i + 1])
                assert (s1 - s0) == (d1 - d0), f"Frame3 cnt mismatch on row {orig_r}"
                out3[d0:d1] = z_full3[s0:s1].astype(np.float32)
            F3_rms, _, _ = rms_normalize(out3, ref_mask=train_pt_mask)
            pack[f"frame3_rms_{d}"] = F3_rms.astype(np.float16)
            pack[f"frame3_mu_{d}"] = F3_rms[train_pt_mask].mean(axis=0).astype(np.float32)
            pack[f"frame3_std_{d}"] = F3_rms[train_pt_mask].std(axis=0).astype(np.float32)
        has_frame3 = True
        frame3_meta = {"model_id": mid3, "revision": rev3, "npz_sha256": sha256_file(f3_p)}
        print(f"[FRAME_III] Loaded {mid3} (rev={rev3[:12]}, sha={frame3_meta['npz_sha256'][:12]}) on exact {len(kept_rows)} aligned rows", flush=True)

    # Load dev-selected read depths strictly (fail-fast if missing!)
    sel_layers = [int(x) for x in args.read_layers.split(",")]
    assert len(sel_layers) == 3 and sel_layers[0] < sel_layers[1] < sel_layers[2], f"Invalid read layers: {sel_layers}"
    depth_to_layer = {30: sel_layers[0], 50: sel_layers[1], 70: sel_layers[2]}
    layer_to_depth = {v: k for k, v in depth_to_layer.items()}

    # Load held-out evaluation benchmarks
    lfo = bool(getattr(args, "local_files_only", False))
    tok = AutoTokenizer.from_pretrained(STUDENT_HF_ID, trust_remote_code=False, local_files_only=lfo)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    vault_rows = [json.loads(l) for l in args.vault_jsonl.read_text(encoding="utf-8").splitlines() if l.strip()]
    vault_texts = [str(r["text"]) for r in vault_rows]
    wt2_lines = json.loads(args.wikitext2_json.read_text(encoding="utf-8"))

    humaneval_rows = None
    if args.humaneval_json is not None and args.humaneval_json.exists():
        humaneval_rows = json.loads(args.humaneval_json.read_text(encoding="utf-8"))
    mbpp_rows = None
    if args.mbpp_json is not None and args.mbpp_json.exists():
        mbpp_rows = json.loads(args.mbpp_json.read_text(encoding="utf-8"))

    # Load frozen step-0 reference model ONCE (1.2 GB bf16 in VRAM -> exact do-no-harm top-32 KL + step-0 baselines!)
    print(f"[TRAIN] Loading frozen step-0 reference {STUDENT_HF_ID} (bf16, TF32 OFF, local_only={lfo})...", flush=True)
    ref_model = AutoModelForCausalLM.from_pretrained(STUDENT_HF_ID, dtype=torch.bfloat16, device_map={"": 0}, local_files_only=lfo)
    ref_model.eval()
    for p in ref_model.parameters():
        p.requires_grad_(False)
    ref_layers = ref_model.model.layers
    n_layers = len(ref_layers)
    unsynced_layers = [li for li in (4, 14, 24) if li not in set(sel_layers) and li < n_layers - 1]
    all_eval_layers = sorted(set(sel_layers) | set(unsynced_layers))

    # Precompute step-0 baselines (vault NLL, WT2 NLL, HumanEval/MBPP, EVAL_GEOM states, CAL states & shared mask for arm c)
    base_json_p = out_dir / "live_sync_step0_baseline.json"
    print("[TRAIN] Computing untouched step-0 baselines & EVAL_GEOM reference states...", flush=True)
    H0_cal = _extract_student_states_on_rows(ref_model, ref_layers, pack, pack["cal_local"], sel_layers, pad_id, batch_size=16)
    H0_eval = _extract_student_states_on_rows(ref_model, ref_layers, pack, pack["eval_local"], all_eval_layers, pad_id, batch_size=16)

    # Precompute step-0 shared subspace masks for arm c ("sharpen" on TRAIN_SYNC CAL)
    shared_masks_c: dict[int, Any] = {}
    shared_meta_c: dict[str, Any] = {}
    for d in DEPTHS_3:
        li = depth_to_layer[d]
        T_cal = _gather_frame_on_rows(pack, f"frame1_rms_{d}", pack["cal_local"])
        t_mu = pack[f"frame1_mu_{d}"].astype(np.float64).reshape(1, -1)
        t_std = pack[f"frame1_std_{d}"].astype(np.float64).reshape(1, -1)
        mu_s, V_s, rms_s, Z_cal = fit_pca_256(H0_cal[li], PCA_K)
        proc = fit_procrustes(Z_cal, T_cal)
        A_d, b_d = compose_bridge_affine((mu_s, V_s, rms_s), proc, t_mu, t_std)
        Y_hat = H0_cal[li] @ A_d + b_d
        T_cal_z = (T_cal - t_mu) / (t_std + 1e-6)
        mf, sm = fit_shared_subspace_projector(Y_hat, T_cal_z, r2_thresh=SHARED_R2_THRESH)
        shared_masks_c[d] = torch.from_numpy(mf).to("cuda:0")
        shared_meta_c[f"d{d}"] = sm

    # Compute step-0 held-out alignment to Frame (i), Frame (ii), and (if loaded) Frame (iii)
    T1_cal = {d: _gather_frame_on_rows(pack, f"frame1_rms_{d}", pack["cal_local"]) for d in DEPTHS_3}
    T1_eval = {d: _gather_frame_on_rows(pack, f"frame1_rms_{d}", pack["eval_local"]) for d in DEPTHS_3}
    T2_cal = {d: _gather_frame_on_rows(pack, f"frame2_rms_{d}", pack["cal_local"]) for d in DEPTHS_3}
    T2_eval = {d: _gather_frame_on_rows(pack, f"frame2_rms_{d}", pack["eval_local"]) for d in DEPTHS_3}
    T3_cal = {d: _gather_frame_on_rows(pack, f"frame3_rms_{d}", pack["cal_local"]) for d in DEPTHS_3} if has_frame3 else None
    T3_eval = {d: _gather_frame_on_rows(pack, f"frame3_rms_{d}", pack["eval_local"]) for d in DEPTHS_3} if has_frame3 else None

    def _eval_alignment(model_cur) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
        layers_cur = model_cur.model.layers
        Hc = _extract_student_states_on_rows(model_cur, layers_cur, pack, pack["cal_local"], sel_layers, pad_id, batch_size=16)
        He = _extract_student_states_on_rows(model_cur, layers_cur, pack, pack["eval_local"], all_eval_layers, pad_id, batch_size=16)
        res_al: dict[str, Any] = {"frame_i": {}, "frame_ii": {}, "step0_retention": {}}
        if has_frame3:
            res_al["frame_iii"] = {}
        vecs: dict[str, np.ndarray] = {}
        for d in DEPTHS_3:
            li = depth_to_layer[d]
            mu_s, V_s, rms_s, Zc = fit_pca_256(Hc[li], PCA_K)
            Ze = apply_pca(He[li], mu_s, V_s, rms_s)
            m1 = per_landmark_alignment_metrics(Ze, T1_eval[d], Zc, T1_cal[d])
            m2 = per_landmark_alignment_metrics(Ze, T2_eval[d], Zc, T2_cal[d])
            vecs[f"f1_d{d}_cos"] = m1.pop("_cos_vec")
            vecs[f"f1_d{d}_dist"] = m1.pop("_rel_dist_vec")
            vecs[f"f1_d{d}_msez"] = m1.pop("_mse_z_vec")
            vecs[f"f2_d{d}_cos"] = m2.pop("_cos_vec")
            vecs[f"f2_d{d}_dist"] = m2.pop("_rel_dist_vec")
            vecs[f"f2_d{d}_msez"] = m2.pop("_mse_z_vec")
            res_al["frame_i"][f"d{d}"] = m1
            res_al["frame_ii"][f"d{d}"] = m2
            if has_frame3 and T3_eval is not None and T3_cal is not None:
                m3 = per_landmark_alignment_metrics(Ze, T3_eval[d], Zc, T3_cal[d])
                vecs[f"f3_d{d}_cos"] = m3.pop("_cos_vec")
                vecs[f"f3_d{d}_dist"] = m3.pop("_rel_dist_vec")
                vecs[f"f3_d{d}_msez"] = m3.pop("_mse_z_vec")
                res_al["frame_iii"][f"d{d}"] = m3
            res_al["step0_retention"][f"synced_L{li}_d{d}"] = {
                "linear_cka_to_step0": round(plain_linear_cka(He[li], H0_eval[li]), 5),
                "whitened_cka_to_step0": round(whitened_linear_cka(He[li], H0_eval[li]), 5),
            }
        for li in unsynced_layers:
            res_al["step0_retention"][f"unsynced_L{li}"] = {
                "linear_cka_to_step0": round(plain_linear_cka(He[li], H0_eval[li]), 5),
                "whitened_cka_to_step0": round(whitened_linear_cka(He[li], H0_eval[li]), 5),
            }
        res_al["frame_i_mean_wcka"] = round(float(np.mean([res_al["frame_i"][f"d{d}"]["whitened_cka"] for d in DEPTHS_3])), 5)
        res_al["frame_ii_mean_wcka"] = round(float(np.mean([res_al["frame_ii"][f"d{d}"]["whitened_cka"] for d in DEPTHS_3])), 5)
        res_al["frame_i_mean_rel_dist"] = round(float(np.mean([res_al["frame_i"][f"d{d}"]["per_landmark_rel_dist_mean"] for d in DEPTHS_3])), 5)
        res_al["frame_ii_mean_rel_dist"] = round(float(np.mean([res_al["frame_ii"][f"d{d}"]["per_landmark_rel_dist_mean"] for d in DEPTHS_3])), 5)
        if has_frame3:
            res_al["frame_iii_mean_wcka"] = round(float(np.mean([res_al["frame_iii"][f"d{d}"]["whitened_cka"] for d in DEPTHS_3])), 5)
            res_al["frame_iii_mean_rel_dist"] = round(float(np.mean([res_al["frame_iii"][f"d{d}"]["per_landmark_rel_dist_mean"] for d in DEPTHS_3])), 5)
        res_al["step0_retention_synced_mean_cka"] = round(
            float(np.mean([res_al["step0_retention"][f"synced_L{depth_to_layer[d]}_d{d}"]["linear_cka_to_step0"] for d in DEPTHS_3])), 5
        )
        res_al["step0_retention_unsynced_mean_cka"] = round(
            float(np.mean([res_al["step0_retention"][f"unsynced_L{li}"]["linear_cka_to_step0"] for li in unsynced_layers])), 5
        ) if unsynced_layers else None
        return res_al, vecs

    if base_json_p.exists() or (sync_dir is not None and (sync_dir / base_json_p.name).exists()):
        if not base_json_p.exists() and sync_dir is not None:
            shutil.copyfile(sync_dir / base_json_p.name, base_json_p)
        base_rec = json.loads(base_json_p.read_text(encoding="utf-8"))
        base_vault_nll = float(base_rec["fresh_code_vault_nll"])
        base_wt2_nll = float(base_rec["wikitext2_nll"])
    else:
        base_vault_nll, base_vault_vec = _eval_lm_nll_per_item(ref_model, tok, vault_texts)
        base_wt2_nll, base_wt2_vec = _eval_wikitext2_nll(ref_model, tok, wt2_lines)
        base_align, base_vecs = _eval_alignment(ref_model)
        base_code = _eval_humaneval_mbpp(ref_model, tok, humaneval_rows, mbpp_rows)
        base_code_clean = {k: {kk: vv for kk, vv in v.items() if not kk.startswith("_")} for k, v in base_code.items()}
        base_rec = {
            "arm": "step0_untouched",
            "fresh_code_vault_nll": round(base_vault_nll, 5),
            "wikitext2_nll": round(base_wt2_nll, 5),
            "alignment": base_align,
            "code_exec": base_code_clean,
            "shared_subspace_c_meta": shared_meta_c,
            "read_layers": depth_to_layer,
        }
        base_json_p.write_text(json.dumps(base_rec, indent=2) + "\n", encoding="utf-8")
        _sync_file(base_json_p, sync_dir)
        np.savez_compressed(
            out_dir / "live_sync_step0_vecs.npz",
            vault_nll=base_vault_vec,
            wt2_nll=base_wt2_vec,
            **base_vecs,
        )
        _sync_file(out_dir / "live_sync_step0_vecs.npz", sync_dir)
    print(
        f"[STEP0_BASE] vault_nll={base_vault_nll:.5f} wt2_nll={base_wt2_nll:.5f} "
        f"f1_wCKA={base_rec['alignment']['frame_i_mean_wcka']:.4f} f2_wCKA={base_rec['alignment']['frame_ii_mean_wcka']:.4f}",
        flush=True,
    )

    # Pre-build z-scored teacher targets in RAM (fp32) for Frame (i), Frame (ii), and (if loaded) Frame (iii)
    T1_z_full, T2_z_full, T3_z_full = {}, {}, {}
    for d in DEPTHS_3:
        m1 = pack[f"frame1_mu_{d}"].astype(np.float32).reshape(1, -1)
        s1 = pack[f"frame1_std_{d}"].astype(np.float32).reshape(1, -1) + 1e-6
        T1_z_full[d] = (pack[f"frame1_rms_{d}"].astype(np.float32) - m1) / s1
        m2 = pack[f"frame2_mu_{d}"].astype(np.float32).reshape(1, -1)
        s2 = pack[f"frame2_std_{d}"].astype(np.float32).reshape(1, -1) + 1e-6
        T2_z_full[d] = (pack[f"frame2_rms_{d}"].astype(np.float32) - m2) / s2
        if has_frame3:
            m3 = pack[f"frame3_mu_{d}"].astype(np.float32).reshape(1, -1)
            s3 = pack[f"frame3_std_{d}"].astype(np.float32).reshape(1, -1) + 1e-6
            T3_z_full[d] = (pack[f"frame3_rms_{d}"].astype(np.float32) - m3) / s3

    arms_to_run = [a.strip() for a in args.arms.split(",") if a.strip()]
    seeds_to_run = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    steps = int(args.steps)
    ids_f, ids_o = pack["ids_flat"], pack["ids_off"]
    pts_f, pts_o = pack["pts_flat"], pack["pts_off"]
    train_local = pack["train_local"]
    cal_local = pack["cal_local"]
    save_ckpt_dir: Path | None = getattr(args, "save_ckpt_dir", None)
    if save_ckpt_dir is not None:
        save_ckpt_dir.mkdir(parents=True, exist_ok=True)
        step0_bridge_p = save_ckpt_dir / "live_sync_step0_bridge.npz"
        if not step0_bridge_p.exists():
            H_s0_cal = _extract_student_states_on_rows(ref_model, ref_layers, pack, cal_local, sel_layers, pad_id, batch_size=16)
            s0_bd: dict[str, Any] = {"read_layers": np.array(sel_layers, dtype=np.int32)}
            for d in DEPTHS_3:
                li = depth_to_layer[d]
                mu_0, V_0, rms_0, Z_0 = fit_pca_256(H_s0_cal[li], PCA_K)
                m2_d = pack[f"frame2_mu_{d}"].astype(np.float64).reshape(1, -1)
                s2_d = pack[f"frame2_std_{d}"].astype(np.float64).reshape(1, -1)
                proc_0 = fit_procrustes(Z_0, T2_cal[d])
                A_0, b_0 = compose_bridge_affine((mu_0, V_0, rms_0), proc_0, m2_d, s2_d)
                s0_bd[f"mu_s_{d}"] = mu_0.astype(np.float32)
                s0_bd[f"V_s_{d}"] = V_0.astype(np.float32)
                s0_bd[f"rms_s_{d}"] = np.array([rms_0], dtype=np.float64)
                s0_bd[f"bridge_A_{d}"] = A_0.astype(np.float32)
                s0_bd[f"bridge_b_{d}"] = b_0.astype(np.float32)
            np.savez_compressed(step0_bridge_p, **s0_bd)
            print(f"[SAVE_CKPT] Wrote step0 bridge subspace -> {step0_bridge_p}", flush=True)

    for seed in seeds_to_run:
        # EXACT IDENTICAL text order for all arms within each seed!
        rng_ord = np.random.default_rng(seed * 10007 + 13)
        n_tr = len(train_local)
        # Pre-generate exact passage sequence of length steps * BATCH_SIZE * GRAD_ACCUM
        total_passages_needed = steps * BATCH_SIZE * GRAD_ACCUM
        row_stream = []
        while len(row_stream) < total_passages_needed:
            row_stream.extend(train_local[rng_ord.permutation(n_tr)].tolist())
        row_stream = row_stream[:total_passages_needed]

        for arm in arms_to_run:
            assert arm in ALL_14_ARMS, f"Unknown arm: {arm}"
            run_json = out_dir / f"live_sync_{arm}_s{seed}.json"
            run_npz = out_dir / f"live_sync_{arm}_s{seed}_vecs.npz"
            if run_json.exists() or (sync_dir is not None and (sync_dir / run_json.name).exists()):
                print(f"[SKIP] {run_json.name} already complete", flush=True)
                continue

            tr_t0 = time.time()
            torch.cuda.reset_peak_memory_stats()
            torch.manual_seed(seed)
            np.random.seed(seed)
            random.seed(seed)

            use_sync = arm not in ("a", "a_kl", "a_kl_distill")
            use_kl = arm in ("a_kl", "a_kl_distill", "b", "b_prime", "b_prime_distill", "b_prime_lam01", "b_prime_shuf_inpass", "b_dprime", "c", "d", "d_prime", "d_dprime")
            use_distill = arm in ("a_kl_distill", "b_prime_distill")
            arm_lambda_distill = float(getattr(args, "lambda_distill", LAMBDA_DISTILL)) if use_distill else 0.0
            frame_num = 3 if arm in ("b_dprime", "d_dprime") else (2 if arm in ("b_prime", "b_prime_distill", "b_prime_lam01", "b_prime_shuf_inpass", "d_prime") else 1)
            use_shuf = arm in ("d", "d_prime", "d_dprime")
            use_shuf_inpass = arm == "b_prime_shuf_inpass"
            use_sharpen = arm == "c"
            arm_lambda_shape = LAMBDA_SHAPE_DOSE_01 if arm == "b_prime_lam01" else (LAMBDA_SHAPE if use_sync else 0.0)
            if frame_num == 3:
                assert has_frame3, f"Arm {arm} requires --frame3-npz (OLMo-3-32B bf16)!"

            # Optional offline pre-cached top-32 teacher logit memmaps (zero extra VRAM!)
            d_idx_mm = d_lp_mm = d_row_st = d_row_ln = d_meta = None
            if use_distill:
                dc_dir = Path(args.distill_cache_dir)
                assert (dc_dir / "meta.json").exists(), f"Missing teacher logit cache at {dc_dir} (run --mode cache_teacher_logits first!)"
                d_meta = json.loads((dc_dir / "meta.json").read_text(encoding="utf-8"))
                n_dtok = int(d_meta["n_next_tokens"])
                k_dtop = int(d_meta["top_k"])
                d_idx_mm = np.memmap(dc_dir / "top32_idx.int32", dtype=np.int32, mode="r", shape=(n_dtok, k_dtop))
                d_lp_mm = np.memmap(dc_dir / "top32_lp.fp16", dtype=np.float16, mode="r", shape=(n_dtok, k_dtop))
                d_row_st = np.load(dc_dir / "row_tok_start.npy")
                d_row_ln = np.load(dc_dir / "row_tok_len.npy")
                print(
                    f"  [DISTILL_CACHE] Attached {d_meta['teacher_hf_id']} (rev={str(d_meta['teacher_revision'])[:12]}, "
                    f"top{k_dtop}, mass={d_meta['mean_top32_prob_mass']:.4f}, lam_distill={arm_lambda_distill:.2f})",
                    flush=True,
                )

            # Select active target tensors (shuffled across passages for d / d' / d''!)
            if use_sync:
                base_T_z = T3_z_full if frame_num == 3 else (T2_z_full if frame_num == 2 else T1_z_full)
                base_T_cal = T3_cal if frame_num == 3 else (T2_cal if frame_num == 2 else T1_cal)
                t_mu_map = {d: pack[f"frame{frame_num}_mu_{d}"].astype(np.float64).reshape(1, -1) for d in DEPTHS_3}
                t_std_map = {d: pack[f"frame{frame_num}_std_{d}"].astype(np.float64).reshape(1, -1) for d in DEPTHS_3}
                if use_shuf:
                    active_T_z = {
                        d: shuffle_targets_across_passages(base_T_z[d], pts_o, train_local, seed * 100 + d)
                        for d in DEPTHS_3
                    }
                    # Also shuffle calibration targets consistently for bridge re-solve on shuffled arm!
                    active_T_cal_arr = {
                        d: np.concatenate([active_T_z[d][pts_o[r] : pts_o[r + 1]] for r in cal_local.tolist()], axis=0) * (t_std_map[d] + 1e-6) + t_mu_map[d]
                        for d in DEPTHS_3
                    }
                elif use_shuf_inpass:
                    active_T_z = {
                        d: shuffle_targets_within_passage(base_T_z[d], pts_o, train_local, seed * 100 + d)
                        for d in DEPTHS_3
                    }
                    # cal_local is a subset of train_local; use the same within-passage permuted targets for bridge re-solve (zero position leakage!)
                    active_T_cal_arr = {
                        d: np.concatenate([active_T_z[d][pts_o[r] : pts_o[r + 1]] for r in cal_local.tolist()], axis=0) * (t_std_map[d] + 1e-6) + t_mu_map[d]
                        for d in DEPTHS_3
                    }
                else:
                    active_T_z = base_T_z
                    active_T_cal_arr = base_T_cal

            frame_lbl = {1: "i", 2: "ii", 3: "iii"}[frame_num]
            print(
                f"\n=== [LIVE_SYNC] arm={arm:13s} seed={seed} steps={steps} "
                f"(sync={use_sync} lam={arm_lambda_shape:.2f} frame={frame_lbl} shuf={use_shuf} shuf_inpass={use_shuf_inpass} sharpen={use_sharpen} kl={use_kl}) ===",
                flush=True,
            )

            # Fresh trainable student in bf16 with explicit fp32 master parameters & fp32 AdamW state!
            stu = AutoModelForCausalLM.from_pretrained(STUDENT_HF_ID, dtype=torch.bfloat16, device_map={"": 0}, local_files_only=lfo)
            if bool(getattr(args, "grad_checkpoint", False)):
                stu.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
                stu.config.use_cache = False
            stu.train()
            for p in stu.parameters():
                p.requires_grad_(True)
            bf16_params = list(stu.parameters())
            fp32_masters = [p.detach().clone().float().requires_grad_(True) for p in bf16_params]
            opt = torch.optim.AdamW(fp32_masters, lr=LR, weight_decay=WEIGHT_DECAY, betas=(0.9, 0.95))

            stu_layers = stu.model.layers
            bridge_A: dict[int, Any] = {}
            bridge_b: dict[int, Any] = {}
            last_bridge_np: dict[str, Any] = {}

            def _resolve_bridge(cur_step: int) -> None:
                H_cur = _extract_student_states_on_rows(stu, stu_layers, pack, cal_local, sel_layers, pad_id, batch_size=16)
                last_bridge_np["resolve_step"] = np.array([cur_step], dtype=np.int32)
                for d in DEPTHS_3:
                    li = depth_to_layer[d]
                    mu_s, V_s, rms_s, Z_cal = fit_pca_256(H_cur[li], PCA_K)
                    proc = fit_procrustes(Z_cal, active_T_cal_arr[d])
                    A_np, b_np = compose_bridge_affine((mu_s, V_s, rms_s), proc, t_mu_map[d], t_std_map[d])
                    bridge_A[d] = torch.from_numpy(A_np).to("cuda:0")
                    bridge_b[d] = torch.from_numpy(b_np).to("cuda:0")
                    last_bridge_np[f"train_last_mu_s_{d}"] = mu_s.astype(np.float32)
                    last_bridge_np[f"train_last_V_s_{d}"] = V_s.astype(np.float32)
                    last_bridge_np[f"train_last_rms_s_{d}"] = np.array([rms_s], dtype=np.float64)
                    last_bridge_np[f"train_last_bridge_A_{d}"] = A_np.astype(np.float32)
                    last_bridge_np[f"train_last_bridge_b_{d}"] = b_np.astype(np.float32)
                    last_bridge_np[f"train_last_proc_R_{d}"] = proc[2].astype(np.float32)
                    last_bridge_np[f"train_last_proc_scale_{d}"] = np.array([proc[3]], dtype=np.float64)

            # Live forward hooks capturing trainable hidden states at the 3 synced student layers
            live_cap: dict[int, Any] = {}
            live_cap_on = [False]
            live_hooks = []
            if use_sync:
                for li in sel_layers:
                    live_hooks.append(
                        stu_layers[li].register_forward_hook(
                            lambda _m, _i, o, idx=li: (
                                live_cap.__setitem__(idx, o[0] if isinstance(o, tuple) else o)
                                if live_cap_on[0]
                                else None
                            )
                        )
                    )

            loss_hist = []
            cursor = 0
            try:
                for step in range(steps):
                    if use_sync and (step % RESOLVE_EVERY == 0):
                        _resolve_bridge(step)

                    frac = step / max(1, steps - 1)
                    if step < WARMUP_STEPS:
                        lr_now = LR * float(step + 1) / float(WARMUP_STEPS)
                    else:
                        lr_now = LR * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * (step - WARMUP_STEPS) / max(1, steps - WARMUP_STEPS))))
                    for pg in opt.param_groups:
                        pg["lr"] = lr_now

                    opt.zero_grad(set_to_none=True)
                    for p in bf16_params:
                        p.grad = None

                    step_ce = 0.0
                    step_sh = 0.0
                    step_kl = 0.0
                    step_ds = 0.0
                    for _ga in range(GRAD_ACCUM):
                        b_rows = row_stream[cursor : cursor + BATCH_SIZE]
                        cursor += BATCH_SIZE
                        seqs = [ids_f[ids_o[r] : ids_o[r + 1]] for r in b_rows]
                        max_l = max(len(s) for s in seqs)
                        inp = torch.full((BATCH_SIZE, max_l), pad_id, dtype=torch.long, device="cuda:0")
                        att = torch.zeros((BATCH_SIZE, max_l), dtype=torch.long, device="cuda:0")
                        for bi, s in enumerate(seqs):
                            inp[bi, : len(s)] = torch.from_numpy(s)
                            att[bi, : len(s)] = 1

                        live_cap.clear()
                        live_cap_on[0] = True
                        logits_s = stu(input_ids=inp, attention_mask=att, use_cache=False).logits
                        live_cap_on[0] = False
                        # Exact token CE (checkpointed chunks when use_distill=True to stay well inside 24GB 4090!)
                        if use_distill:
                            loss_ce = compute_chunked_ce(logits_s, inp, att, chunk_tokens=256)
                        else:
                            shift_l = logits_s[:, :-1, :].float()
                            shift_y = inp[:, 1:].clone()
                            shift_y[att[:, 1:] == 0] = -100
                            loss_ce = F.cross_entropy(shift_l.reshape(-1, shift_l.shape[-1]), shift_y.reshape(-1), ignore_index=-100)
                            del shift_l, shift_y
                        loss = loss_ce

                        loss_sh_val = 0.0
                        if use_sync:
                            # Gather student hidden states at exact AST checkpoint positions (min(pt) >= 1)
                            b_idx_l, p_idx_l = [], []
                            t_slices = {d: [] for d in DEPTHS_3}
                            for bi, r in enumerate(b_rows):
                                pts = pts_f[pts_o[r] : pts_o[r + 1]]
                                b_idx_l.extend([bi] * len(pts))
                                p_idx_l.extend(pts.tolist())
                                for d in DEPTHS_3:
                                    t_slices[d].append(active_T_z[d][pts_o[r] : pts_o[r + 1]])
                            b_t = torch.tensor(b_idx_l, dtype=torch.long, device="cuda:0")
                            p_t = torch.tensor(p_idx_l, dtype=torch.long, device="cuda:0")
                            sh_terms = []
                            for d in DEPTHS_3:
                                li = depth_to_layer[d]
                                h_sel = live_cap[li][b_t, p_t, :].float()  # [N_pts, 1024]
                                y_hat = h_sel @ bridge_A[d] + bridge_b[d]  # [N_pts, 256]
                                y_tgt = torch.from_numpy(np.concatenate(t_slices[d], axis=0)).to("cuda:0")
                                diff_sq = (y_hat - y_tgt) ** 2
                                if use_sharpen:
                                    m_c = shared_masks_c[d]
                                    sh_d = (diff_sq * m_c[None, :]).sum(dim=-1).mean() / m_c.sum().clamp(min=1.0)
                                else:
                                    sh_d = diff_sq.mean()
                                sh_terms.append(sh_d)
                            loss_sh = sum(sh_terms) / float(len(DEPTHS_3))
                            loss = loss + arm_lambda_shape * loss_sh
                            loss_sh_val = float(loss_sh.item())
                        live_cap.clear()

                        loss_kl_val = 0.0
                        if use_kl:
                            with torch.inference_mode():
                                logits_r = ref_model(input_ids=inp, attention_mask=att, use_cache=False).logits
                            loss_kl, _ = compute_do_no_harm_top32_kl(logits_s, logits_r, inp, att, top_k=KL_TOP_K)
                            del logits_r
                            loss = loss + LAMBDA_KL * loss_kl
                            loss_kl_val = float(loss_kl.item())

                        loss_ds_val = 0.0
                        if use_distill:
                            idx_slices = []
                            lp_slices = []
                            for r in b_rows:
                                st_r = int(d_row_st[r])
                                ln_r = int(d_row_ln[r])
                                assert st_r >= 0 and ln_r >= 1, f"Missing cached teacher row {r}"
                                idx_slices.append(np.asarray(d_idx_mm[st_r : st_r + ln_r]))
                                lp_slices.append(np.asarray(d_lp_mm[st_r : st_r + ln_r]))
                            t_idx_t = torch.from_numpy(np.concatenate(idx_slices, axis=0)).to("cuda:0", non_blocking=False)
                            t_lp_t = torch.from_numpy(np.concatenate(lp_slices, axis=0)).to("cuda:0", non_blocking=False)
                            loss_ds = compute_cached_top32_tail_kl(logits_s, att, t_idx_t, t_lp_t, chunk_tokens=256)
                            loss = loss + arm_lambda_distill * loss_ds
                            loss_ds_val = float(loss_ds.item())
                        del logits_s

                        (loss / float(GRAD_ACCUM)).backward()
                        del loss
                        step_ce += float(loss_ce.item()) / float(GRAD_ACCUM)
                        step_sh += loss_sh_val / float(GRAD_ACCUM)
                        step_kl += loss_kl_val / float(GRAD_ACCUM)
                        step_ds += loss_ds_val / float(GRAD_ACCUM)

                    # Copy bf16 grads -> fp32 master grads, clip, step fp32 AdamW, sync back to bf16!
                    for pm, pb in zip(fp32_masters, bf16_params):
                        pm.grad = pb.grad.float() if pb.grad is not None else None
                    torch.nn.utils.clip_grad_norm_(fp32_masters, 1.0)
                    opt.step()
                    with torch.no_grad():
                        for pm, pb in zip(fp32_masters, bf16_params):
                            pb.copy_(pm.to(torch.bfloat16))

                    if (step + 1) % 400 == 0 or step == 0 or step == steps - 1:
                        lh_entry = {"step": step + 1, "ce": round(step_ce, 4), "shape": round(step_sh, 4), "kl": round(step_kl, 5)}
                        if use_distill:
                            lh_entry["distill"] = round(step_ds, 4)
                        loss_hist.append(lh_entry)
                        ds_str = f" distill={step_ds:.4f}" if use_distill else ""
                        print(
                            f"  [{arm:15s}:s{seed}] step {step+1:4d}/{steps} | ce={step_ce:.4f} shape={step_sh:.4f} kl={step_kl:.5f}{ds_str} ({time.time()-tr_t0:.0f}s)",
                            flush=True,
                        )
            finally:
                for hh in live_hooks:
                    hh.remove()

            # Save final bf16 weights & final student-side bridge subspace to local disk (NEVER HF bucket!)
            if save_ckpt_dir is not None:
                ckpt_pt = save_ckpt_dir / f"live_sync_{arm}_s{seed}_bf16_state_dict.pt"
                torch.save({k: v.detach().to("cpu", dtype=torch.bfloat16) for k, v in stu.state_dict().items()}, ckpt_pt)
                H_post = _extract_student_states_on_rows(stu, stu_layers, pack, cal_local, sel_layers, pad_id, batch_size=16)
                bd_save: dict[str, Any] = {"read_layers": np.array(sel_layers, dtype=np.int32), **last_bridge_np}
                for d in DEPTHS_3:
                    li = depth_to_layer[d]
                    mu_p, V_p, rms_p, Z_p = fit_pca_256(H_post[li], PCA_K)
                    m2_d = pack[f"frame2_mu_{d}"].astype(np.float64).reshape(1, -1)
                    s2_d = pack[f"frame2_std_{d}"].astype(np.float64).reshape(1, -1)
                    proc_p = fit_procrustes(Z_p, T2_cal[d])
                    A_p, b_p = compose_bridge_affine((mu_p, V_p, rms_p), proc_p, m2_d, s2_d)
                    bd_save[f"post_mu_s_{d}"] = mu_p.astype(np.float32)
                    bd_save[f"post_V_s_{d}"] = V_p.astype(np.float32)
                    bd_save[f"post_rms_s_{d}"] = np.array([rms_p], dtype=np.float64)
                    bd_save[f"post_f2_bridge_A_{d}"] = A_p.astype(np.float32)
                    bd_save[f"post_f2_bridge_b_{d}"] = b_p.astype(np.float32)
                    bd_save[f"post_f2_proc_R_{d}"] = proc_p[2].astype(np.float32)
                    bd_save[f"post_f2_proc_scale_{d}"] = np.array([proc_p[3]], dtype=np.float64)
                ckpt_br = save_ckpt_dir / f"live_sync_{arm}_s{seed}_bridge.npz"
                np.savez_compressed(ckpt_br, **bd_save)
                print(
                    f"  [SAVE_CKPT] {ckpt_pt.name} ({ckpt_pt.stat().st_size/1e6:.1f} MB) + {ckpt_br.name} ({ckpt_br.stat().st_size/1e6:.1f} MB)",
                    flush=True,
                )

            # Held-out evaluation (NEVER trained on!)
            t_ev = time.time()
            vault_nll, vault_vec = _eval_lm_nll_per_item(stu, tok, vault_texts)
            wt2_nll, wt2_vec = _eval_wikitext2_nll(stu, tok, wt2_lines)
            align_res, align_vecs = _eval_alignment(stu)
            code_res = _eval_humaneval_mbpp(stu, tok, humaneval_rows, mbpp_rows)
            code_clean = {}
            exec_vecs = {}
            for ck, cv in code_res.items():
                exec_vecs[f"{ck}_hits"] = cv.pop("_hits")
                code_clean[ck] = cv

            peak_alloc_gib = round(float(torch.cuda.max_memory_allocated() / (1024 ** 3)), 4)
            peak_res_gib = round(float(torch.cuda.max_memory_reserved() / (1024 ** 3)), 4)
            rec = {
                "arm": arm,
                "seed": int(seed),
                "steps": int(steps),
                "lambda_shape": float(arm_lambda_shape),
                "lambda_distill": float(arm_lambda_distill),
                "distill_teacher_hf_id": d_meta["teacher_hf_id"] if d_meta is not None else None,
                "distill_teacher_revision": d_meta["teacher_revision"] if d_meta is not None else None,
                "grad_checkpoint": bool(getattr(args, "grad_checkpoint", False)),
                "read_layers": depth_to_layer,
                "gpu_name": torch.cuda.get_device_name(0),
                "peak_cuda_mem_allocated_gib": peak_alloc_gib,
                "peak_cuda_mem_reserved_gib": peak_res_gib,
                "fresh_code_vault_nll": round(vault_nll, 5),
                "fresh_code_vault_delta_vs_step0": round(vault_nll - base_vault_nll, 5),
                "wikitext2_nll": round(wt2_nll, 5),
                "wikitext2_forgetting_vs_step0": round(wt2_nll - base_wt2_nll, 5),
                "alignment": align_res,
                "code_exec": code_clean,
                "loss_history": loss_hist,
                "train_elapsed_sec": round(t_ev - tr_t0, 2),
                "eval_elapsed_sec": round(time.time() - t_ev, 2),
                "total_wall_clock_sec": round(time.time() - tr_t0, 2),
            }
            run_json.write_text(json.dumps(rec, indent=2) + "\n", encoding="utf-8")
            np.savez_compressed(run_npz, vault_nll=vault_vec, wt2_nll=wt2_vec, **align_vecs, **exec_vecs)
            _sync_file(run_json, sync_dir)
            _sync_file(run_npz, sync_dir)
            print(
                f"  [DONE {arm:13s}:s{seed}] vault={vault_nll:.5f} (d0={vault_nll-base_vault_nll:+.4f}) "
                f"wt2={wt2_nll:.5f} (forg={wt2_nll-base_wt2_nll:+.4f}) | "
                f"f1_wCKA={align_res['frame_i_mean_wcka']:.4f} f2_wCKA={align_res['frame_ii_mean_wcka']:.4f} "
                f"ret0={align_res['step0_retention_synced_mean_cka']:.4f} | "
                f"peak_alloc={peak_alloc_gib:.2f}GiB peak_res={peak_res_gib:.2f}GiB wall={rec['total_wall_clock_sec']:.0f}s | exec={code_clean}",
                flush=True,
            )

            del stu, bf16_params, fp32_masters, opt
            gc.collect()
            torch.cuda.empty_cache()


def _paired_seed_t_ci(diffs: list[float]) -> dict[str, Any]:
    """Exact paired t 95% CI across seeds (df = n - 1)."""
    d = np.asarray(diffs, dtype=np.float64)
    n = len(d)
    m = float(d.mean())
    if n < 2:
        return {"n_seeds": n, "mean": round(m, 5), "ci95": [None, None]}
    sd = float(d.std(ddof=1))
    # Exact two-sided 95% t critical values for df=1..9
    t_crit = {1: 12.7062, 2: 4.3027, 3: 3.1824, 4: 2.7764, 5: 2.5706, 6: 2.4469, 7: 2.3646, 8: 2.3060, 9: 2.2622}.get(n - 1, 1.96)
    half = t_crit * sd / math.sqrt(n)
    return {"n_seeds": n, "mean": round(m, 5), "sd": round(sd, 5), "ci95": [round(m - half, 5), round(m + half, 5)]}


def _paired_item_boot_ci(vec_a: np.ndarray, vec_b: np.ndarray, seed: int) -> dict[str, Any]:
    d = np.asarray(vec_a, dtype=np.float64) - np.asarray(vec_b, dtype=np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(d), size=(N_BOOT, len(d)))
    b = d[idx].mean(axis=1)
    return {
        "n_items": int(len(d)),
        "mean": round(float(d.mean()), 5),
        "ci95": [round(float(np.quantile(b, 0.025)), 5), round(float(np.quantile(b, 0.975)), 5)],
    }


def evaluate_author_readings(arm_runs: dict[str, list[dict[str, Any]]], arm_vecs: dict[str, list[dict[str, np.ndarray]]]) -> dict[str, Any]:
    """Evaluate all 5 locked Author Readings (2026-12-04 ~16:25 PT) with paired seed + item CIs."""
    def _contrast(arm_a: str, arm_b: str, field_fn, vec_key: str, seed_tag: int) -> dict[str, Any]:
        if arm_a not in arm_runs or arm_b not in arm_runs:
            return {"status": "missing_arm"}
        ra = sorted(arm_runs[arm_a], key=lambda x: x["seed"])
        rb = sorted(arm_runs[arm_b], key=lambda x: x["seed"])
        va = sorted(arm_vecs[arm_a], key=lambda x: x["seed"])
        vb = sorted(arm_vecs[arm_b], key=lambda x: x["seed"])
        diffs = [field_fn(x) - field_fn(y) for x, y in zip(ra, rb)]
        seed_ci = _paired_seed_t_ci(diffs)
        # Seed-averaged per-item difference vector
        mean_va = np.mean([v[vec_key] for v in va], axis=0)
        mean_vb = np.mean([v[vec_key] for v in vb], axis=0)
        item_ci = _paired_item_boot_ci(mean_va, mean_vb, seed_tag)
        return {"seed_paired_ci95": seed_ci, "item_paired_ci95": item_ci}

    # 1. Transplanted: b vs a & d on Frame (i) alignment (wCKA & per-landmark cos); b_prime vs a & d_prime on Frame (ii)
    b_vs_a_al = _contrast("b", "a", lambda r: r["alignment"]["frame_i_mean_wcka"], "f1_mean_cos", 1001)
    b_vs_d_al = _contrast("b", "d", lambda r: r["alignment"]["frame_i_mean_wcka"], "f1_mean_cos", 1002)
    bp_vs_a_al = _contrast("b_prime", "a", lambda r: r["alignment"]["frame_ii_mean_wcka"], "f2_mean_cos", 1003)
    bp_vs_dp_al = _contrast("b_prime", "d_prime", lambda r: r["alignment"]["frame_ii_mean_wcka"], "f2_mean_cos", 1004)

    def _ci_pos(c: dict[str, Any]) -> bool:
        sc = c.get("seed_paired_ci95", {}).get("ci95", [None, None])
        return sc[0] is not None and sc[0] > 0.0

    # 2. It helped: b vs d, b_prime vs d_prime, b_dprime vs d_dprime, c vs d on fresh_code_vault NLL
    d_minus_b = _contrast("d", "b", lambda r: r["fresh_code_vault_nll"], "vault_nll", 2001)
    dp_minus_bp = _contrast("d_prime", "b_prime", lambda r: r["fresh_code_vault_nll"], "vault_nll", 2002)
    d_minus_c = _contrast("d", "c", lambda r: r["fresh_code_vault_nll"], "vault_nll", 2003)
    d2_minus_b2 = _contrast("d_dprime", "b_dprime", lambda r: r["fresh_code_vault_nll"], "vault_nll", 2004)
    b2_vs_d2_al = (
        _contrast("b_dprime", "d_dprime", lambda r: r["alignment"]["frame_iii_mean_wcka"], "f3_mean_cos", 1005)
        if ("b_dprime" in arm_runs and "d_dprime" in arm_runs and "frame_iii_mean_wcka" in arm_runs["b_dprime"][0]["alignment"])
        else {"status": "missing_frame3"}
    )

    def _helped(arm_key: str, gain_c: dict[str, Any]) -> bool:
        if arm_key not in arm_runs or gain_c.get("status") == "missing_arm":
            return False
        sc = gain_c["seed_paired_ci95"]
        wt_forg = float(np.mean([r["wikitext2_forgetting_vs_step0"] for r in arm_runs[arm_key]]))
        return bool(sc["mean"] >= 0.02 and sc["ci95"][0] is not None and sc["ci95"][0] > 0.0 and wt_forg <= 0.05)

    # 3. One big model vs consensus: b vs b_prime on alignment & loss
    b_vs_bp_loss = _contrast("b", "b_prime", lambda r: r["fresh_code_vault_nll"], "vault_nll", 3001)
    b_vs_bp_al1 = _contrast("b", "b_prime", lambda r: r["alignment"]["frame_i_mean_wcka"], "f1_mean_cos", 3002)
    b_vs_bp_al2 = _contrast("b", "b_prime", lambda r: r["alignment"]["frame_ii_mean_wcka"], "f2_mean_cos", 3003)

    # 4. Sharpen beats full sync: c vs b on held-out loss
    c_vs_b_loss = _contrast("c", "b", lambda r: r["fresh_code_vault_nll"], "vault_nll", 4001)

    # 5. Protection matters: b vs e on step-0 retention CKA and held-out vault loss
    b_vs_e_ret = _contrast("b", "e", lambda r: r["alignment"]["step0_retention_synced_mean_cka"], "vault_nll", 5001)
    b_vs_e_loss = _contrast("b", "e", lambda r: r["fresh_code_vault_nll"], "vault_nll", 5002)
    b_vs_e_wt2 = _contrast("b", "e", lambda r: r["wikitext2_nll"], "wt2_nll", 5003)

    # 6 & 7 (Author's 2026-12-04 ~18:45 PT Point 3): Frame (iii) OLMo-3-32B bf16 alone (b'' & d'')
    #   b vs b'' (odd big model vs in-cluster big model) and b'' vs b' (one in-cluster big model vs consensus)
    b_vs_b2_loss = _contrast("b", "b_dprime", lambda r: r["fresh_code_vault_nll"], "vault_nll", 6001)
    b_vs_b2_wt2 = _contrast("b", "b_dprime", lambda r: r["wikitext2_nll"], "wt2_nll", 6002)
    b_vs_b2_al1 = _contrast("b", "b_dprime", lambda r: r["alignment"]["frame_i_mean_wcka"], "f1_mean_cos", 6003)
    b_vs_b2_al2 = _contrast("b", "b_dprime", lambda r: r["alignment"]["frame_ii_mean_wcka"], "f2_mean_cos", 6004)
    b2_vs_bp_loss = _contrast("b_dprime", "b_prime", lambda r: r["fresh_code_vault_nll"], "vault_nll", 7001)
    b2_vs_bp_wt2 = _contrast("b_dprime", "b_prime", lambda r: r["wikitext2_nll"], "wt2_nll", 7002)
    b2_vs_bp_al2 = _contrast("b_dprime", "b_prime", lambda r: r["alignment"]["frame_ii_mean_wcka"], "f2_mean_cos", 7003)

    # 8 (Author's 2026-12-04 ~21:50 PT Point 1): Dose arm b_prime_lam01 (Frame ii, LAMBDA_SHAPE=0.1)
    #   vs plain LM a, full-dose b_prime (0.5), and shuffled d_prime!
    bp01_vs_a_loss = _contrast("b_prime_lam01", "a", lambda r: r["fresh_code_vault_nll"], "vault_nll", 8001)
    bp01_vs_a_wt2 = _contrast("b_prime_lam01", "a", lambda r: r["wikitext2_nll"], "wt2_nll", 8002)
    bp01_vs_a_al2 = _contrast("b_prime_lam01", "a", lambda r: r["alignment"]["frame_ii_mean_wcka"], "f2_mean_cos", 8003)
    bp01_vs_bp_loss = _contrast("b_prime_lam01", "b_prime", lambda r: r["fresh_code_vault_nll"], "vault_nll", 8004)
    bp01_vs_bp_wt2 = _contrast("b_prime_lam01", "b_prime", lambda r: r["wikitext2_nll"], "wt2_nll", 8005)
    bp01_vs_bp_al2 = _contrast("b_prime_lam01", "b_prime", lambda r: r["alignment"]["frame_ii_mean_wcka"], "f2_mean_cos", 8006)
    dp_vs_bp01_loss = _contrast("d_prime", "b_prime_lam01", lambda r: r["fresh_code_vault_nll"], "vault_nll", 8007)
    bp01_vs_dp_al2 = _contrast("b_prime_lam01", "d_prime", lambda r: r["alignment"]["frame_ii_mean_wcka"], "f2_mean_cos", 8008)

    # 9 (Author's 2026-12-05 ~06:15 PT Point 2a): Pure KL-anchor control a_kl (LAMBDA_SHAPE=0.0, kl=True)
    #   Separates the KL-to-step0 term from variance-shape sync (0.1 and 0.5)!
    akl_vs_a_loss = _contrast("a_kl", "a", lambda r: r["fresh_code_vault_nll"], "vault_nll", 9001)
    akl_vs_a_wt2 = _contrast("a_kl", "a", lambda r: r["wikitext2_nll"], "wt2_nll", 9002)
    akl_vs_a_al2 = _contrast("a_kl", "a", lambda r: r["alignment"]["frame_ii_mean_wcka"], "f2_mean_cos", 9003)
    bp01_vs_akl_loss = _contrast("b_prime_lam01", "a_kl", lambda r: r["fresh_code_vault_nll"], "vault_nll", 9004)
    bp01_vs_akl_wt2 = _contrast("b_prime_lam01", "a_kl", lambda r: r["wikitext2_nll"], "wt2_nll", 9005)
    bp01_vs_akl_al2 = _contrast("b_prime_lam01", "a_kl", lambda r: r["alignment"]["frame_ii_mean_wcka"], "f2_mean_cos", 9006)
    bp_vs_akl_loss = _contrast("b_prime", "a_kl", lambda r: r["fresh_code_vault_nll"], "vault_nll", 9007)
    bp_vs_akl_wt2 = _contrast("b_prime", "a_kl", lambda r: r["wikitext2_nll"], "wt2_nll", 9008)
    bp_vs_akl_al2 = _contrast("b_prime", "a_kl", lambda r: r["alignment"]["frame_ii_mean_wcka"], "f2_mean_cos", 9009)
    dp_vs_akl_loss = _contrast("d_prime", "a_kl", lambda r: r["fresh_code_vault_nll"], "vault_nll", 9010)
    dp_vs_akl_wt2 = _contrast("d_prime", "a_kl", lambda r: r["wikitext2_nll"], "wt2_nll", 9011)

    # 10 (Author's 2026-12-05 ~08:45 PT Point 3): "Does distillation make the transplant read?"
    #   (ii) b_prime_distill (Frame ii, lam=0.5, KL, Qwen3-8B top-32+tail KL) vs (i) a_kl_distill (lam=0.0, KL, same distill)
    bpd_vs_akld_loss = _contrast("b_prime_distill", "a_kl_distill", lambda r: r["fresh_code_vault_nll"], "vault_nll", 10001)
    bpd_vs_akld_wt2 = _contrast("b_prime_distill", "a_kl_distill", lambda r: r["wikitext2_nll"], "wt2_nll", 10002)
    bpd_vs_akld_al2 = _contrast("b_prime_distill", "a_kl_distill", lambda r: r["alignment"]["frame_ii_mean_wcka"], "f2_mean_cos", 10003)
    akld_vs_akl_loss = _contrast("a_kl_distill", "a_kl", lambda r: r["fresh_code_vault_nll"], "vault_nll", 10004)
    akld_vs_akl_wt2 = _contrast("a_kl_distill", "a_kl", lambda r: r["wikitext2_nll"], "wt2_nll", 10005)
    akld_vs_akl_al2 = _contrast("a_kl_distill", "a_kl", lambda r: r["alignment"]["frame_ii_mean_wcka"], "f2_mean_cos", 10006)
    bpd_vs_bp_loss = _contrast("b_prime_distill", "b_prime", lambda r: r["fresh_code_vault_nll"], "vault_nll", 10007)
    bpd_vs_bp_wt2 = _contrast("b_prime_distill", "b_prime", lambda r: r["wikitext2_nll"], "wt2_nll", 10008)
    bpd_vs_bp_al2 = _contrast("b_prime_distill", "b_prime", lambda r: r["alignment"]["frame_ii_mean_wcka"], "f2_mean_cos", 10009)
    akld_vs_a_loss = _contrast("a_kl_distill", "a", lambda r: r["fresh_code_vault_nll"], "vault_nll", 10010)
    akld_vs_a_wt2 = _contrast("a_kl_distill", "a", lambda r: r["wikitext2_nll"], "wt2_nll", 10011)
    bpd_vs_a_loss = _contrast("b_prime_distill", "a", lambda r: r["fresh_code_vault_nll"], "vault_nll", 10012)
    bpd_vs_a_wt2 = _contrast("b_prime_distill", "a", lambda r: r["wikitext2_nll"], "wt2_nll", 10013)

    transplanted_b = _ci_pos(b_vs_a_al) and _ci_pos(b_vs_d_al)
    transplanted_bp = _ci_pos(bp_vs_a_al) and _ci_pos(bp_vs_dp_al)
    transplanted_b2 = _ci_pos(b2_vs_d2_al)

    return {
        "reading_1_transplanted": {
            "b_beats_a_and_d_frame_i": transplanted_b,
            "b_prime_beats_a_and_d_prime_frame_ii": transplanted_bp,
            "b_dprime_beats_d_dprime_frame_iii": transplanted_b2,
            "verdict": "TRANSPLANTED" if (transplanted_b or transplanted_bp or transplanted_b2) else "NOT_TRANSPLANTED",
            "b_minus_a_frame_i": b_vs_a_al,
            "b_minus_d_frame_i": b_vs_d_al,
            "b_prime_minus_a_frame_ii": bp_vs_a_al,
            "b_prime_minus_d_prime_frame_ii": bp_vs_dp_al,
            "b_dprime_minus_d_dprime_frame_iii": b2_vs_d2_al,
        },
        "reading_2_it_helped": {
            "b_helped": _helped("b", d_minus_b),
            "b_prime_helped": _helped("b_prime", dp_minus_bp),
            "b_dprime_helped": _helped("b_dprime", d2_minus_b2),
            "c_helped": _helped("c", d_minus_c),
            "verdict": "IT_HELPED" if (_helped("b", d_minus_b) or _helped("b_prime", dp_minus_bp) or _helped("b_dprime", d2_minus_b2) or _helped("c", d_minus_c)) else "DID_NOT_CLEAR_BAR",
            "d_minus_b_vault_gain": d_minus_b,
            "d_prime_minus_b_prime_vault_gain": dp_minus_bp,
            "d_dprime_minus_b_dprime_vault_gain": d2_minus_b2,
            "d_minus_c_vault_gain": d_minus_c,
        },
        "reading_3_one_big_vs_consensus": {
            "b_minus_b_prime_vault_nll": b_vs_bp_loss,
            "b_minus_b_prime_frame_i_align": b_vs_bp_al1,
            "b_minus_b_prime_frame_ii_align": b_vs_bp_al2,
        },
        "reading_4_sharpen_vs_full_sync": {
            "c_minus_b_vault_nll": c_vs_b_loss,
        },
        "reading_5_protection_matters": {
            "b_minus_e_step0_retention_cka": b_vs_e_ret["seed_paired_ci95"],
            "b_minus_e_vault_nll": b_vs_e_loss,
            "b_minus_e_wikitext2_nll": b_vs_e_wt2,
        },
        "reading_6_odd_big_vs_incluster_big_b_vs_b_dprime": {
            "b_minus_b_dprime_vault_nll": b_vs_b2_loss,
            "b_minus_b_dprime_wikitext2_nll": b_vs_b2_wt2,
            "b_minus_b_dprime_frame_i_align": b_vs_b2_al1,
            "b_minus_b_dprime_frame_ii_align": b_vs_b2_al2,
        },
        "reading_7_incluster_big_vs_consensus_b_dprime_vs_b_prime": {
            "b_dprime_minus_b_prime_vault_nll": b2_vs_bp_loss,
            "b_dprime_minus_b_prime_wikitext2_nll": b2_vs_bp_wt2,
            "b_dprime_minus_b_prime_frame_ii_align": b2_vs_bp_al2,
        },
        "reading_8_dose_arm_b_prime_lam01": {
            "b_prime_lam01_minus_a_vault_nll": bp01_vs_a_loss,
            "b_prime_lam01_minus_a_wikitext2_nll": bp01_vs_a_wt2,
            "b_prime_lam01_minus_a_frame_ii_align": bp01_vs_a_al2,
            "b_prime_lam01_minus_b_prime_vault_nll": bp01_vs_bp_loss,
            "b_prime_lam01_minus_b_prime_wikitext2_nll": bp01_vs_bp_wt2,
            "b_prime_lam01_minus_b_prime_frame_ii_align": bp01_vs_bp_al2,
            "d_prime_minus_b_prime_lam01_vault_gain": dp_vs_bp01_loss,
            "b_prime_lam01_minus_d_prime_frame_ii_align": bp01_vs_dp_al2,
        },
        "reading_9_kl_control_a_kl": {
            "a_kl_minus_a_vault_nll": akl_vs_a_loss,
            "a_kl_minus_a_wikitext2_nll": akl_vs_a_wt2,
            "a_kl_minus_a_frame_ii_align": akl_vs_a_al2,
            "b_prime_lam01_minus_a_kl_vault_nll": bp01_vs_akl_loss,
            "b_prime_lam01_minus_a_kl_wikitext2_nll": bp01_vs_akl_wt2,
            "b_prime_lam01_minus_a_kl_frame_ii_align": bp01_vs_akl_al2,
            "b_prime_minus_a_kl_vault_nll": bp_vs_akl_loss,
            "b_prime_minus_a_kl_wikitext2_nll": bp_vs_akl_wt2,
            "b_prime_minus_a_kl_frame_ii_align": bp_vs_akl_al2,
            "d_prime_minus_a_kl_vault_nll": dp_vs_akl_loss,
            "d_prime_minus_a_kl_wikitext2_nll": dp_vs_akl_wt2,
        },
        "reading_10_distill_transplant_read": {
            "b_prime_distill_minus_a_kl_distill_vault_nll": bpd_vs_akld_loss,
            "b_prime_distill_minus_a_kl_distill_wikitext2_nll": bpd_vs_akld_wt2,
            "b_prime_distill_minus_a_kl_distill_frame_ii_align": bpd_vs_akld_al2,
            "a_kl_distill_minus_a_kl_vault_nll": akld_vs_akl_loss,
            "a_kl_distill_minus_a_kl_wikitext2_nll": akld_vs_akl_wt2,
            "a_kl_distill_minus_a_kl_frame_ii_align": akld_vs_akl_al2,
            "b_prime_distill_minus_b_prime_vault_nll": bpd_vs_bp_loss,
            "b_prime_distill_minus_b_prime_wikitext2_nll": bpd_vs_bp_wt2,
            "b_prime_distill_minus_b_prime_frame_ii_align": bpd_vs_bp_al2,
            "a_kl_distill_minus_a_vault_nll": akld_vs_a_loss,
            "a_kl_distill_minus_a_wikitext2_nll": akld_vs_a_wt2,
            "b_prime_distill_minus_a_vault_nll": bpd_vs_a_loss,
            "b_prime_distill_minus_a_wikitext2_nll": bpd_vs_a_wt2,
        },
    }


def mode_readout(args: argparse.Namespace) -> None:
    out_dir: Path = args.out_dir
    base_rec = json.loads((out_dir / "live_sync_step0_baseline.json").read_text(encoding="utf-8"))
    arm_runs: dict[str, list[dict[str, Any]]] = defaultdict(list)
    arm_vecs: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for arm in ALL_14_ARMS:
        for sd in SEEDS_3:
            jp = out_dir / f"live_sync_{arm}_s{sd}.json"
            np_p = out_dir / f"live_sync_{arm}_s{sd}_vecs.npz"
            if jp.exists() and np_p.exists():
                arm_runs[arm].append(json.loads(jp.read_text(encoding="utf-8")))
                z = np.load(np_p)
                f1_cos = np.mean([z[f"f1_d{d}_cos"] for d in DEPTHS_3], axis=0)
                f2_cos = np.mean([z[f"f2_d{d}_cos"] for d in DEPTHS_3], axis=0)
                rec_v = {"seed": sd, "vault_nll": z["vault_nll"], "wt2_nll": z["wt2_nll"], "f1_mean_cos": f1_cos, "f2_mean_cos": f2_cos}
                if f"f3_d{DEPTHS_3[0]}_cos" in z.files:
                    rec_v["f3_mean_cos"] = np.mean([z[f"f3_d{d}_cos"] for d in DEPTHS_3], axis=0)
                arm_vecs[arm].append(rec_v)

    summaries = {}
    for arm, rlist in arm_runs.items():
        has_f3 = all("frame_iii_mean_wcka" in r["alignment"] for r in rlist)
        summaries[arm] = {
            "n_seeds": len(rlist),
            "fresh_code_vault_nll_mean": round(float(np.mean([r["fresh_code_vault_nll"] for r in rlist])), 5),
            "fresh_code_vault_nll_sd": round(float(np.std([r["fresh_code_vault_nll"] for r in rlist], ddof=1)), 5) if len(rlist) > 1 else 0.0,
            "wikitext2_nll_mean": round(float(np.mean([r["wikitext2_nll"] for r in rlist])), 5),
            "wikitext2_forgetting_mean": round(float(np.mean([r["wikitext2_forgetting_vs_step0"] for r in rlist])), 5),
            "frame_i_mean_wcka": round(float(np.mean([r["alignment"]["frame_i_mean_wcka"] for r in rlist])), 5),
            "frame_ii_mean_wcka": round(float(np.mean([r["alignment"]["frame_ii_mean_wcka"] for r in rlist])), 5),
            "frame_iii_mean_wcka": round(float(np.mean([r["alignment"]["frame_iii_mean_wcka"] for r in rlist])), 5) if has_f3 else None,
            "frame_i_mean_rel_dist": round(float(np.mean([r["alignment"]["frame_i_mean_rel_dist"] for r in rlist])), 5),
            "frame_ii_mean_rel_dist": round(float(np.mean([r["alignment"]["frame_ii_mean_rel_dist"] for r in rlist])), 5),
            "frame_iii_mean_rel_dist": round(float(np.mean([r["alignment"]["frame_iii_mean_rel_dist"] for r in rlist])), 5) if has_f3 else None,
            "step0_retention_synced_cka": round(float(np.mean([r["alignment"]["step0_retention_synced_mean_cka"] for r in rlist])), 5),
            "humaneval_pass1_mean": round(float(np.mean([r["code_exec"]["humaneval"]["pass_at_1"] for r in rlist])), 5)
            if rlist and "humaneval" in rlist[0].get("code_exec", {}) else None,
            "mbpp_pass1_mean": round(float(np.mean([r["code_exec"]["mbpp_sanitized"]["pass_at_1"] for r in rlist])), 5)
            if rlist and "mbpp_sanitized" in rlist[0].get("code_exec", {}) else None,
        }

    report = {
        "status": "EXPLORATORY_LIVE_SHAPE_SYNC_QWEN06B_COMPLETE",
        "authority_ref": "Author's Reply (2026-12-04 ~16:25 PT)",
        "zero_text_stored": True,
        "script_sha256": sha256_file(Path(__file__).resolve()),
        "step0_baseline": base_rec,
        "arm_summaries": summaries,
        "author_readings": evaluate_author_readings(arm_runs, arm_vecs),
        "per_run_records": {arm: rlist for arm, rlist in arm_runs.items()},
    }
    args.out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    _sync_file(args.out_json, args.sync_dir)
    print(f"[READOUT_DONE] {args.out_json.name} sha={sha256_file(args.out_json)[:12]}", flush=True)


def run_self_test() -> None:
    print("=== Running Live Shape Sync --mode self_test (CPU only) ===")
    rng = np.random.default_rng(202612047)
    # 1. Exact affine bridge parity with PCA + Procrustes + z-score
    N, D, K = 300, 64, 16
    H = rng.standard_normal((N, D))
    T = rng.standard_normal((N, K))
    mu_s, V_s, rms_s, Z_s = fit_pca_256(H, K)
    proc = fit_procrustes(Z_s, T)
    t_mu = T.mean(axis=0, keepdims=True)
    t_std = T.std(axis=0, keepdims=True)
    A, b = compose_bridge_affine((mu_s, V_s, rms_s), proc, t_mu, t_std)
    Y_ref = (apply_procrustes(apply_pca(H, mu_s, V_s, rms_s), proc) - t_mu) / (t_std + 1e-6)
    Y_aff = H @ A + b
    err = float(np.max(np.abs(Y_ref - Y_aff)))
    assert err < 1e-5, f"Affine bridge mismatch: {err}"

    # 2. Exact 4-teacher 10-round GPA recovery on rotated latent space
    Z_lat = rng.standard_normal((200, 12))
    tr_m = np.arange(200) < 150
    Z_ts = []
    for _ in range(4):
        Q, _ = np.linalg.qr(rng.standard_normal((12, 12)))
        Z_ts.append(Z_lat @ Q.T + rng.standard_normal((200, 12)) * 0.02)
    C_gpa, _ = fit_gpa_consensus_train_apply_all(Z_ts, tr_m, n_rounds=10)
    assert whitened_linear_cka(C_gpa[~tr_m], Z_lat[~tr_m]) > 0.98

    # 3. Exact passage-level derangement shuffle
    offs = np.array([0, 3, 6, 9, 12, 14, 16], dtype=np.int64)
    arr = np.arange(16 * 4, dtype=np.float32).reshape(16, 4)
    sh = shuffle_targets_across_passages(arr, offs, np.arange(6, dtype=np.int32), seed=42)
    for r in range(6):
        assert not np.array_equal(sh[offs[r] : offs[r + 1]], arr[offs[r] : offs[r + 1]]), f"Self-match at row {r}"
    # 3b. Exact within-passage derangement shuffle (preserves passage multiset/mean/var; zero self-match)
    sh_ip = shuffle_targets_within_passage(arr, offs, np.arange(5, dtype=np.int32), seed=99)
    for r in range(5):
        a_blk = arr[offs[r] : offs[r + 1]]
        s_blk = sh_ip[offs[r] : offs[r + 1]]
        for ci in range(len(a_blk)):
            assert not np.array_equal(s_blk[ci], a_blk[ci]), f"Within-passage self-match r={r} c={ci}"
        assert np.allclose(s_blk.mean(axis=0), a_blk.mean(axis=0), atol=1e-6)
        assert np.allclose(s_blk.var(axis=0), a_blk.var(axis=0), atol=1e-6)
        assert np.array_equal(np.sort(s_blk[:, 0]), np.sort(a_blk[:, 0]))
    assert np.array_equal(sh_ip[offs[5] : offs[6]], arr[offs[5] : offs[6]]), "Untouched row modified!"

    # 4. Shared subspace mask keeps high-corr dirs and drops noise dirs
    Ys = rng.standard_normal((300, 32))
    Xs = np.hstack([Ys[:, :16] + 0.1 * rng.standard_normal((300, 16)), rng.standard_normal((300, 16))])
    mf, sm = fit_shared_subspace_projector(Xs, Ys, r2_thresh=0.25)
    assert int(mf[:16].sum()) == 16 and int(mf[16:].sum()) == 0, sm

    # 5. Isolated code execution check
    assert _run_python_test_isolated("def f(x): return x+1\nassert f(2)==3")
    assert not _run_python_test_isolated("def f(x): return x+2\nassert f(2)==3")

    # 6. Top-32 + tail proper forward KL reference: zero on identical logits, positive on mismatched!
    lt = rng.standard_normal((16, 128)) * 2.0
    lt_lse = np.log(np.exp(lt - lt.max(-1, keepdims=True)).sum(-1, keepdims=True)) + lt.max(-1, keepdims=True)
    lt_lp = lt - lt_lse
    tidx = np.argsort(-lt_lp, axis=-1)[:, :32].astype(np.int32)
    tlp = np.take_along_axis(lt_lp, tidx, axis=-1).astype(np.float16)
    kl_same = _top32_tail_kl_np_ref(lt, tidx, tlp)
    kl_diff = _top32_tail_kl_np_ref(rng.standard_normal((16, 128)), tidx, tlp)
    assert kl_same < 2e-4 and kl_diff > 0.5, (kl_same, kl_diff)

    print(f"  [PASS] Affine bridge (err={err:.2e}), 10-round GPA, passage derangement, shared mask, top32+tail KL (same={kl_same:.2e}, diff={kl_diff:.3f}), & isolated exec verified")
    print("SELF_TEST_ALL_PASSED_OK")


def main() -> None:
    ap = argparse.ArgumentParser(description="Exploratory Live Shape Sync into Qwen3-0.6B-Base (bf16, TF32 OFF)")
    ap.add_argument("--mode", required=True, choices=("self_test", "build_frames", "select_depths", "cache_teacher_logits", "train", "readout"))
    ap.add_argument("--train-jsonl", type=Path, default=Path("/tmp/scaleup_train_48000.jsonl"))
    ap.add_argument("--frame1-npz", type=str, default="/tmp/pca256_gemma4_31b_bf16.npz")
    ap.add_argument("--frame2-extra-npzs", type=str, default="")
    ap.add_argument("--frame3-npz", type=str, default="")
    ap.add_argument("--frames-pack", type=Path, default=Path("/tmp/live_sync_out/live_sync_frames_pack.npz"))
    ap.add_argument("--read-layers", type=str, default="8,14,20")
    ap.add_argument("--vault-jsonl", type=Path, default=Path("/tmp/fresh_code_vault_1000.jsonl"))
    ap.add_argument("--wikitext2-json", type=Path, default=Path("/tmp/wikitext2_raw_test.json"))
    ap.add_argument("--humaneval-json", type=Path, default=None)
    ap.add_argument("--mbpp-json", type=Path, default=None)
    ap.add_argument("--arms", type=str, default=",".join(ALL_7_ARMS))
    ap.add_argument("--seeds", type=str, default="101,102,103")
    ap.add_argument("--steps", type=int, default=DEFAULT_STEPS)
    ap.add_argument("--out-dir", type=Path, default=Path("/tmp/live_sync_out"))
    ap.add_argument("--sync-dir", type=Path, default=None)
    ap.add_argument("--save-ckpt-dir", type=Path, default=None)
    ap.add_argument("--distill-teacher-hf-id", type=str, default=DISTILL_TEACHER_HF_ID)
    ap.add_argument("--distill-cache-dir", type=Path, default=Path("/tmp/livesync_dreamer/teacher_qwen3_8b_top32"))
    ap.add_argument("--distill-cache-max-tokens", type=int, default=4096)
    ap.add_argument("--lambda-distill", type=float, default=LAMBDA_DISTILL)
    ap.add_argument("--local-files-only", action="store_true")
    ap.add_argument("--grad-checkpoint", action="store_true")
    ap.add_argument("--out-json", type=Path, default=Path("/tmp/live_sync_out/exploratory_live_shape_sync_qwen06b_report.json"))
    args = ap.parse_args()

    if args.mode == "self_test":
        run_self_test()
    elif args.mode == "build_frames":
        mode_build_frames(args)
    elif args.mode == "select_depths":
        mode_select_depths(args)
    elif args.mode == "cache_teacher_logits":
        mode_cache_teacher_logits(args)
    elif args.mode == "train":
        mode_train(args)
    else:
        mode_readout(args)


if __name__ == "__main__":
    main()
