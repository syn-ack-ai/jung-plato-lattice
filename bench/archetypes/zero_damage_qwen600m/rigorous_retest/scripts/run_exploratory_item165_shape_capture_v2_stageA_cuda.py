#!/usr/bin/env python3
"""Exploratory Item 165: Shape Capture v2 — Stage A (Capture Quality, No Student Trained)
(Referee Notes 2026-12-01 18:00 PT Point 1 & 18:15 PT Point 2 — Base Models Only, bf16 CUDA,
Not on Mac; Pre-Committed Strictly Before Running).

Note on precision vs. mouse project (`18:15 PT Point 2.4`):
  The author's mouse project used 4-bit MLX teachers; Item 165 captures ALL teachers in
  `bfloat16` CUDA (`dreamer` RTX 4090 for First Pass; `partb1` Blackwell G4 96GB for Second Pass).

ALIGNMENT (exact mouse-project rule: `msa/teacher_dense.py` & `kjv/consensus_full.py`):
  - Grid = student's tokens (`Qwen/Qwen3-8B-Base` tokenizer in First Pass; `google/gemma-4-31B`
    tokenizer in Second Pass) with character end offsets on raw passage `"".join(segs)`.
  - Each teacher reads the raw passage with its OWN fast tokenizer, with a lead-in token in front
    (`[bos_token_id]` if defined, else tokenizer's encoding of `"\\n"`) that is NEVER a read point.
  - For each student token ending at `e`, teacher row = last teacher token ending at or before `e`;
    if none has ended yet, use the teacher's first text token (never a later token, never lead-in).
    Reports exact-end share and lag share per teacher.
  - Oversized state cap (`CAP_TIMES_MEDIAN = 5.0`): per teacher, cap = `5 * median(||h||_2)` on
    fit-passage rows only; oversized fit rows are LEFT OUT of all fits; all rows are scaled down
    to `cap` before projection/evaluation.
  - Combination: 10 rounds of GPA (rotation, scalar scale, shift) fitted strictly on non-oversized
    fit-passage rows, applied unchanged to held-out rows:
      * First Pass (3 x 4,096-D base teachers: Llama-3.1-8B, Mistral-7B-v0.3, Qwen3-8B-Base):
        equal-weight average in shared frame, then mapped to Qwen3-8B-Base's 4,096-D frame.
      * Second Pass (4 base teachers: Gemma-31B 5,376-D + Llama-3.1-8B, Mistral-7B-v0.3, Qwen3-8B-Base):
        - Row 3a: plain equal-weight average using rectangular Procrustes `R_k` (5376 x 4096).
        - Row 3b: coverage-normalized average `inv(sum_k P_k) @ sum_k (mapped dev_k)` with
          `P_k = R_k R_k^T` (projector onto teacher k's 4,096-D image in 5,376-D space; `I` for Gemma),
          applied BOTH inside the 10 GPA rounds AND at final combination (`18:15 PT Point 2.2`).
        - Row 1p: Gemma's own held-out rows with deviation shrunk to 1/4 orthogonal to first narrow
          teacher's image (nothing fitted).

ROWS (all scored as exact full-vocab held-out next-token cross-entropy through reading teacher's
output table, nothing fitted on next word unless stated):
  1. Reading teacher whole (capped at 5x median; uncapped sanity check alongside).
  1p. (Second Pass only) Gemma shrunk to 1/4 outside first narrow teacher's image.
  2. Reading teacher squeezed to 256 directions by variance (PCA on fit rows only).
  3 (3a/3b). Teachers combined at full width, carried into reading teacher's frame (+ per-passage
     win counts vs Row 1).
  4. Row 3 (or lower-fit-loss of 3a/3b in Second Pass) squeezed by variance to k in {384, 1024, 2560}.
  5. Row 3 in k numbers by fitted linear code & put-back (exact `code_combined.py` recipe: fitted
     strictly to reproduce Row 3's next-token predictions via KL, code noise 0.5 during training,
     k in {384, 1024, 2560}; evaluated at noise 0.0, 0.25, 0.5; saves k=384 codec outside git).
  6. Existing Item 153 targets (256-D, clause ends, 30/50/70/85%): linear output table fitted on
     fit-passage clause ends, beside the exact same table fitted on Row 5 at the exact same positions
     and on untrained-state floors (random-init Qwen3-0.6B final-norm state + unigram floor).
  7. Plain ensemble: averaged next-piece probabilities on shared pieces at exact-boundary positions,
     beside Rows 1 and 3 on the exact same positions (both full-vocab and shared-vocab renormalized).

LOCKED READINGS (`18:00 PT Point 1` + `18:15 PT Point 2.2`):
  - Reading 1: `"the combined shape is at least as good as one teacher"` if Row 3 (3b in Second Pass)
    <= Row 1.
  - Reading 2: `"the fitted code beats the squeeze"` if Row 5 < Row 4 - 0.10 at the same k AND
    (heldout_loss - fit_loss) < 0.30.
  - Reading 3: `"the old capture loses the next word"` if Row 6 on Item 153 targets is closer to
    the untrained-state floor than to Row 6 on Row 5.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

CAP_TIMES_MEDIAN = 5.0
SPLIT_SEED = 1652026
HELD_FRAC = 0.10
GPA_ROUNDS = 10
CODEC_KS = (384, 1024, 2560)
CODEC_TRAIN_NOISE = 0.5
CODEC_EVAL_NOISES = (0.0, 0.25, 0.5)
CODEC_STEPS = 1200
CODEC_BATCH = 512
CODEC_LR = 3e-4

FIRST_PASS_TEACHERS = (
    ("llama31_8b_base", "meta-llama/Llama-3.1-8B"),
    ("mistral7b_base", "mistralai/Mistral-7B-v0.3"),
    ("qwen3_8b_base", "Qwen/Qwen3-8B-Base"),
)
SECOND_PASS_TEACHERS = (
    ("gemma4_31b_base", "google/gemma-4-31B"),
    ("llama31_8b_base", "meta-llama/Llama-3.1-8B"),
    ("mistral7b_base", "mistralai/Mistral-7B-v0.3"),
    ("qwen3_8b_base", "Qwen/Qwen3-8B-Base"),
)


def _sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _det_seed(tag: str) -> int:
    return int(hashlib.sha256(tag.encode("utf-8")).hexdigest()[:8], 16)


def lead_in_tokens(tok) -> list[int]:
    """Exact `teacher_dense.py` lead-in rule: BOS if defined, else tokenizer's encoding of '\\n'."""
    if tok.bos_token_id is not None:
        return [int(tok.bos_token_id)]
    ids = tok("\n", add_special_tokens=False)["input_ids"]
    assert len(ids) >= 1, "Failed to encode newline lead-in token"
    return [int(x) for x in ids]


def align_teacher_to_student_grid(
    teacher_tok,
    student_ends: list[int],
    text: str,
    lead: list[int],
) -> tuple[list[int], list[int], int, int]:
    """Exact `teacher_dense.py` `token_points` rule + exact/lag counters."""
    enc = teacher_tok(text, add_special_tokens=False, return_offsets_mapping=True)
    t_ids = [int(x) for x in enc["input_ids"]]
    t_offs = enc["offset_mapping"]
    assert len(t_ids) >= 1, "Empty teacher tokenization"
    pts: list[int] = []
    exact_mask: list[bool] = []
    j = -1
    n_exact = 0
    n_lag = 0
    for e in student_ends:
        while j + 1 < len(t_offs) and t_offs[j + 1][1] <= e:
            j += 1
        if j >= 0 and t_offs[j][1] == e:
            n_exact += 1
            exact_mask.append(True)
        else:
            n_lag += 1
            exact_mask.append(False)
        pts.append(max(j, 0) + len(lead))
    assert min(pts) >= len(lead), "Lead-in token was selected as a read point!"
    return lead + t_ids, pts, n_exact, n_lag, exact_mask


def build_passage_split(n_passages: int, held_frac: float = HELD_FRAC, seed: int = SPLIT_SEED) -> tuple[np.ndarray, np.ndarray, str]:
    rng = np.random.default_rng(seed)
    perm = rng.permutation(n_passages)
    n_held = int(round(n_passages * held_frac))
    held_idx = np.sort(perm[:n_held]).astype(np.int32)
    fit_idx = np.sort(perm[n_held:]).astype(np.int32)
    assert len(set(fit_idx.tolist()) & set(held_idx.tolist())) == 0
    sha = hashlib.sha256((",".join(map(str, fit_idx)) + "|" + ",".join(map(str, held_idx))).encode()).hexdigest()
    return fit_idx, held_idx, sha


def build_shared_piece_vocab(read_tok, teacher_toks: dict[str, object]) -> dict[str, np.ndarray]:
    """Find pieces shared as single round-trip tokens across the reading tokenizer and every teacher tokenizer."""
    v_read = len(read_tok)
    # Build single-token text -> id map per teacher by decoding each token id once
    t_maps: dict[str, dict[str, int]] = {}
    for tname, ttok in teacher_toks.items():
        mp: dict[str, int] = {}
        specials = set(getattr(ttok, "all_special_ids", []) or [])
        for tid in range(len(ttok)):
            if tid in specials:
                continue
            s = ttok.decode([tid], clean_up_tokenization_spaces=False)
            if not s or "\ufffd" in s:
                continue
            if s not in mp:
                mp[s] = tid
        t_maps[tname] = mp

    read_specials = set(getattr(read_tok, "all_special_ids", []) or [])
    shared_lists: dict[str, list[int]] = {"_read": []}
    for tname in teacher_toks:
        shared_lists[tname] = []

    seen_str: set[str] = set()
    for rid in range(v_read):
        if rid in read_specials:
            continue
        s = read_tok.decode([rid], clean_up_tokenization_spaces=False)
        if not s or "\ufffd" in s or s in seen_str:
            continue
        if all(s in t_maps[tn] for tn in teacher_toks):
            seen_str.add(s)
            shared_lists["_read"].append(rid)
            for tn in teacher_toks:
                shared_lists[tn].append(t_maps[tn][s])

    return {k: np.array(v, dtype=np.int32) for k, v in shared_lists.items()}


def _find_final_norm_and_head(model):
    """Locate final RMSNorm module and lm_head weight across Llama, Mistral, Qwen3, and Gemma-4."""
    if hasattr(model, "model") and hasattr(model.model, "language_model") and hasattr(model.model.language_model, "norm"):
        norm_mod = model.model.language_model.norm
    elif hasattr(model, "model") and hasattr(model.model, "norm"):
        norm_mod = model.model.norm
    else:
        raise AttributeError(f"Cannot locate final norm on {type(model).__name__}")
    head = model.get_output_embeddings()
    assert head is not None and hasattr(head, "weight"), "Cannot locate lm_head weight"
    w = head.weight.detach().float().cpu().numpy()
    b = head.bias.detach().float().cpu().numpy() if getattr(head, "bias", None) is not None else None
    return norm_mod, w, b


# ---------------------- Chunked GPU Linear Algebra for GPA ----------------------

def _chunked_mean_and_rms(arr: np.ndarray, idx: np.ndarray, cap: float, chunk: int = 32768) -> tuple[np.ndarray, float]:
    d = arr.shape[1]
    s = np.zeros(d, dtype=np.float64)
    sq = 0.0
    n = len(idx)
    for a in range(0, n, chunk):
        X = arr[idx[a : a + chunk]].astype(np.float32)
        nrm = np.linalg.norm(X, axis=1, keepdims=True)
        X = X * np.minimum(1.0, cap / np.maximum(nrm, 1e-6))
        s += X.astype(np.float64).sum(axis=0)
        sq += float(np.sum(X.astype(np.float64) ** 2))
    mu = (s / float(n)).reshape(1, d)
    rms = math.sqrt(sq / float(n * d))
    return mu, rms


def _fit_procrustes_map_chunked(
    get_A,
    get_B,
    n_rows: int,
    d_a: int,
    d_b: int,
    dev: torch.device,
    chunk: int = 32768,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Exact centered orthogonal Procrustes (handles square d_a == d_b AND rectangular d_a <= d_b):
       A_mapped = mu_b + s * ((A - mu_a) @ R.T), where R has shape [d_b, d_a] and R.T @ R = I_{d_a}."""
    sum_a = np.zeros(d_a, dtype=np.float64)
    sum_b = np.zeros(d_b, dtype=np.float64)
    for a in range(0, n_rows, chunk):
        b = min(n_rows, a + chunk)
        sum_a += get_A(a, b).astype(np.float64).sum(axis=0)
        sum_b += get_B(a, b).astype(np.float64).sum(axis=0)
    mu_a = (sum_a / float(n_rows)).astype(np.float64).reshape(1, d_a)
    mu_b = (sum_b / float(n_rows)).astype(np.float64).reshape(1, d_b)

    mu_a_t = torch.from_numpy(mu_a.astype(np.float32)).to(dev)
    mu_b_t = torch.from_numpy(mu_b.astype(np.float32)).to(dev)
    M_acc = torch.zeros((d_b, d_a), dtype=torch.float64, device=dev)
    norm_b_sq = 0.0
    for a in range(0, n_rows, chunk):
        b = min(n_rows, a + chunk)
        At = torch.from_numpy(get_A(a, b).astype(np.float32)).to(dev) - mu_a_t
        Bt = torch.from_numpy(get_B(a, b).astype(np.float32)).to(dev) - mu_b_t
        M_acc += (Bt.T @ At).double()
        norm_b_sq += float((Bt.double() ** 2).sum().item())
        del At, Bt
    M_np = M_acc.cpu().numpy()
    del M_acc, mu_a_t, mu_b_t
    U, _S, Vt = np.linalg.svd(M_np, full_matrices=False)  # U: [d_b, d_a], Vt: [d_a, d_a]
    R = (U @ Vt).astype(np.float64)  # [d_b, d_a], orthonormal columns (R.T @ R = I_{d_a})

    R_t = torch.from_numpy(R.astype(np.float32)).to(dev)
    mu_a_t = torch.from_numpy(mu_a.astype(np.float32)).to(dev)
    norm_ar_sq = 0.0
    for a in range(0, n_rows, chunk):
        b = min(n_rows, a + chunk)
        At = torch.from_numpy(get_A(a, b).astype(np.float32)).to(dev) - mu_a_t
        AR = At @ R_t.T
        norm_ar_sq += float((AR.double() ** 2).sum().item())
        del At, AR
    del R_t, mu_a_t
    s = float(math.sqrt(norm_b_sq) / max(1e-12, math.sqrt(norm_ar_sq)))
    return mu_a.astype(np.float32), mu_b.astype(np.float32), R.astype(np.float32), s


def _apply_map_np(A: np.ndarray, mp: tuple[np.ndarray, np.ndarray, np.ndarray, float]) -> np.ndarray:
    mu_a, mu_b, R, s = mp
    return mu_b + s * ((A.astype(np.float32) - mu_a) @ R.T)


def _compute_cov_inv_sum_projectors(maps: list[tuple], d_ref: int) -> np.ndarray:
    """For Second Pass Row 3b (`18:15 PT Point 2.2`):
       P_k = R_k @ R_k^T (d_ref x d_ref orthogonal projector onto teacher k's image; I for square Gemma).
       Returns exact symmetric inverse of sum_k P_k via eigendecomposition (eigs in [1, K])."""
    P_sum = np.zeros((d_ref, d_ref), dtype=np.float64)
    for (_mu_a, _mu_b, R, _s) in maps:
        if R.shape[0] == R.shape[1]:
            P_sum += np.eye(d_ref, dtype=np.float64)
        else:
            R64 = R.astype(np.float64)
            P_sum += R64 @ R64.T
    evals, evecs = np.linalg.eigh(P_sum)
    assert float(evals.min()) >= 0.99, f"Unexpected min eigenvalue of sum(P_k): {evals.min()}"
    inv_P = (evecs * (1.0 / evals)[None, :]) @ evecs.T
    return inv_P.astype(np.float32)


def run_gpa_fit(
    get_views_fn,
    n_rows: int,
    dims: list[int],
    d_ref: int,
    dev: torch.device,
    coverage_normalized: bool = False,
    n_rounds: int = GPA_ROUNDS,
    chunk: int = 32768,
) -> tuple[list[tuple], np.ndarray | None, np.ndarray]:
    """Run exact 10-round GPA on clean fit rows (`coverage_normalized=False` for Row 3 / 3a;
       `coverage_normalized=True` for Second Pass Row 3b per 18:15 PT Point 2.2).
       Returns (maps, inv_P_or_None, final_avg_fit_fp16)."""
    K = len(dims)
    # Initialize C from view 0 (the reading teacher in Second Pass, or Llama in First Pass)
    C = np.empty((n_rows, d_ref), dtype=np.float16)
    for a in range(0, n_rows, chunk):
        b = min(n_rows, a + chunk)
        C[a:b] = get_views_fn(0, a, b).astype(np.float16)

    inv_P = None
    for rnd in range(n_rounds):
        maps = [
            _fit_procrustes_map_chunked(
                lambda a, b, k_=k: get_views_fn(k_, a, b),
                lambda a, b: C[a:b].astype(np.float32),
                n_rows, dims[k], d_ref, dev, chunk=chunk,
            )
            for k in range(K)
        ]
        if coverage_normalized:
            inv_P = _compute_cov_inv_sum_projectors(maps, d_ref)
            inv_P_t = torch.from_numpy(inv_P).to(dev)
        else:
            inv_P_t = None

        C_next = np.empty((n_rows, d_ref), dtype=np.float16)
        mean_acc = np.zeros(d_ref, dtype=np.float64)
        for a in range(0, n_rows, chunk):
            b = min(n_rows, a + chunk)
            if coverage_normalized:
                dev_sum = torch.zeros((b - a, d_ref), dtype=torch.float32, device=dev)
                mu_sum = np.zeros((1, d_ref), dtype=np.float64)
                for k in range(K):
                    mu_a, mu_b, R, s = maps[k]
                    At = torch.from_numpy(get_views_fn(k, a, b).astype(np.float32) - mu_a).to(dev)
                    Rt = torch.from_numpy(R).to(dev)
                    dev_sum += s * (At @ Rt.T)
                    mu_sum += mu_b.astype(np.float64)
                    del At, Rt
                comb = (dev_sum @ inv_P_t).cpu().numpy() + (mu_sum / float(K)).astype(np.float32)
                del dev_sum
            else:
                comb = np.zeros((b - a, d_ref), dtype=np.float32)
                for k in range(K):
                    comb += _apply_map_np(get_views_fn(k, a, b), maps[k]) / float(K)
            C_next[a:b] = comb.astype(np.float16)
            mean_acc += comb.astype(np.float64).sum(axis=0)
        if inv_P_t is not None:
            del inv_P_t

        mu_c = (mean_acc / float(n_rows)).astype(np.float32).reshape(1, d_ref)
        sq_c = 0.0
        for a in range(0, n_rows, chunk):
            b = min(n_rows, a + chunk)
            Xc = C_next[a:b].astype(np.float32) - mu_c
            sq_c += float(np.sum(Xc.astype(np.float64) ** 2))
        rms_c = math.sqrt(sq_c / float(n_rows * d_ref))
        for a in range(0, n_rows, chunk):
            b = min(n_rows, a + chunk)
            C[a:b] = ((C_next[a:b].astype(np.float32) - mu_c) / rms_c).astype(np.float16)
        del C_next
        print(f"    [GPA rnd={rnd+1:2d}/{n_rounds}] cov_norm={coverage_normalized} rms_pre={rms_c:.5f}", flush=True)

    # Final maps and combined fit matrix
    maps = [
        _fit_procrustes_map_chunked(
            lambda a, b, k_=k: get_views_fn(k_, a, b),
            lambda a, b: C[a:b].astype(np.float32),
            n_rows, dims[k], d_ref, dev, chunk=chunk,
        )
        for k in range(K)
    ]
    if coverage_normalized:
        inv_P = _compute_cov_inv_sum_projectors(maps, d_ref)
        inv_P_t = torch.from_numpy(inv_P).to(dev)
    else:
        inv_P_t = None

    avg_fit = np.empty((n_rows, d_ref), dtype=np.float16)
    for a in range(0, n_rows, chunk):
        b = min(n_rows, a + chunk)
        if coverage_normalized:
            dev_sum = torch.zeros((b - a, d_ref), dtype=torch.float32, device=dev)
            mu_sum = np.zeros((1, d_ref), dtype=np.float64)
            for k in range(K):
                mu_a, mu_b, R, s = maps[k]
                At = torch.from_numpy(get_views_fn(k, a, b).astype(np.float32) - mu_a).to(dev)
                Rt = torch.from_numpy(R).to(dev)
                dev_sum += s * (At @ Rt.T)
                mu_sum += mu_b.astype(np.float64)
                del At, Rt
            comb = (dev_sum @ inv_P_t).cpu().numpy() + (mu_sum / float(K)).astype(np.float32)
            del dev_sum
        else:
            comb = np.zeros((b - a, d_ref), dtype=np.float32)
            for k in range(K):
                comb += _apply_map_np(get_views_fn(k, a, b), maps[k]) / float(K)
        avg_fit[a:b] = comb.astype(np.float16)
    if inv_P_t is not None:
        del inv_P_t
    del C
    return maps, inv_P, avg_fit


def _apply_combined_chunk(
    raw_views: list[np.ndarray],
    rms_list: list[float],
    maps: list[tuple],
    inv_P: np.ndarray | None,
    m_to_read: tuple,
) -> np.ndarray:
    K = len(raw_views)
    if inv_P is not None:
        d_ref = inv_P.shape[0]
        dev_sum = np.zeros((len(raw_views[0]), d_ref), dtype=np.float32)
        mu_sum = np.zeros((1, d_ref), dtype=np.float32)
        for k in range(K):
            mu_a, mu_b, R, s = maps[k]
            v = raw_views[k].astype(np.float32) / float(rms_list[k])
            dev_sum += s * ((v - mu_a) @ R.T)
            mu_sum += mu_b
        comb = dev_sum @ inv_P + (mu_sum / float(K))
    else:
        comb = np.zeros((len(raw_views[0]), maps[0][1].shape[1]), dtype=np.float32)
        for k in range(K):
            v = raw_views[k].astype(np.float32) / float(rms_list[k])
            comb += _apply_map_np(v, maps[k]) / float(K)
    return _apply_map_np(comb, m_to_read)


def _chunked_pca(arr_fp16: np.ndarray, dev: torch.device, chunk: int = 32768) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact covariance eigendecomposition of [N, D] array -> (mu [1,D], evals desc [D], V desc [D,D])."""
    n, d = arr_fp16.shape
    s = np.zeros(d, dtype=np.float64)
    for a in range(0, n, chunk):
        s += arr_fp16[a : a + chunk].astype(np.float64).sum(axis=0)
    mu = (s / float(n)).astype(np.float32).reshape(1, d)
    mu_t = torch.from_numpy(mu).to(dev)
    cov = torch.zeros((d, d), dtype=torch.float64, device=dev)
    for a in range(0, n, chunk):
        X = torch.from_numpy(arr_fp16[a : a + chunk].astype(np.float32)).to(dev) - mu_t
        cov += (X.T @ X).double()
        del X
    cov_np = (cov / float(n)).cpu().numpy()
    del cov, mu_t
    evals, evecs = np.linalg.eigh(cov_np)
    order = np.argsort(evals)[::-1]
    return mu, np.maximum(evals[order], 0.0).astype(np.float64), evecs[:, order].astype(np.float32)


def _eval_nll_through_head(
    states: np.ndarray,
    targets: np.ndarray,
    W_t: torch.Tensor,
    b_t: torch.Tensor | None,
    dev: torch.device,
    batch_size: int = 512,
    return_per_row: bool = False,
) -> tuple[float, np.ndarray | None]:
    """Exact full-vocab next-token cross-entropy of [N, D] states through reading teacher's lm_head."""
    n = len(targets)
    tot = 0.0
    per_row = np.empty(n, dtype=np.float32) if return_per_row else None
    with torch.no_grad():
        for a in range(0, n, batch_size):
            b = min(n, a + batch_size)
            h = torch.from_numpy(states[a:b].astype(np.float32)).to(dev)
            lg = h @ W_t
            if b_t is not None:
                lg = lg + b_t
            y = torch.from_numpy(targets[a:b].astype(np.int64)).to(dev)
            losses = F.cross_entropy(lg, y, reduction="none")
            tot += float(losses.sum().item())
            if return_per_row:
                per_row[a:b] = losses.cpu().numpy()
            del h, lg, y, losses
    return float(tot / float(n)), per_row


def _fit_and_eval_linear_codec(
    C_tr_pca: np.ndarray,
    C_sm_pca: np.ndarray,
    y_sm: np.ndarray,
    C_he_pca: np.ndarray,
    y_he: np.ndarray,
    evals: np.ndarray,
    V: np.ndarray,
    mu_s: np.ndarray,
    W_head: np.ndarray,
    b_head: np.ndarray | None,
    k: int,
    dev: torch.device,
    steps: int = CODEC_STEPS,
    batch: int = CODEC_BATCH,
    train_noise: float = CODEC_TRAIN_NOISE,
) -> tuple[dict, np.ndarray, np.ndarray]:
    """Exact `code_combined.py` fitted linear code (`z = c @ E + eps`, `c_hat = z @ Dm`),
       trained strictly to minimize KL(p_row3 || p_codec) — NEVER using the true next token!"""
    t0 = time.time()
    d = C_tr_pca.shape[1]
    # Rotate reading head into Row 3's PCA basis: logits = b_pca + c @ M_pca
    M_pca = (V.T @ W_head.T).astype(np.float32)  # [D, V_vocab]
    b_pca = (mu_s.reshape(-1) @ W_head.T).astype(np.float32)
    if b_head is not None:
        b_pca = b_pca + b_head.astype(np.float32)
    M_t = torch.from_numpy(M_pca).to(dev)
    b_t = torch.from_numpy(b_pca).to(dev)
    std_k = torch.from_numpy(np.sqrt(np.maximum(evals[:k], 1e-12)).astype(np.float32).reshape(1, k)).to(dev)

    eye = np.zeros((d, k), dtype=np.float32)
    eye[np.arange(k), np.arange(k)] = 1.0
    E = nn.Parameter(torch.from_numpy(eye.copy()).to(dev))
    Dm = nn.Parameter(torch.from_numpy(eye.T.copy()).to(dev))
    opt = torch.optim.AdamW([E, Dm], lr=CODEC_LR, weight_decay=0.01)

    def _score_set(C_set: np.ndarray, y_set: np.ndarray, noise_lv: float) -> tuple[float, float]:
        n_s = len(y_set)
        nll_sum, kl_sum = 0.0, 0.0
        rng_ev = np.random.default_rng(165000 + k + int(round(noise_lv * 100)))
        with torch.no_grad():
            for a in range(0, n_s, 512):
                b = min(n_s, a + 512)
                cc = torch.from_numpy(C_set[a:b].astype(np.float32)).to(dev)
                lg_t = b_t + cc @ M_t
                lp_t = F.log_softmax(lg_t, dim=-1)
                z = cc @ E
                if noise_lv > 0.0:
                    eps = torch.from_numpy((rng_ev.normal(size=(b - a, k)) * noise_lv).astype(np.float32)).to(dev) * std_k
                    z = z + eps
                lg_s = b_t + (z @ Dm) @ M_t
                lp_s = F.log_softmax(lg_s, dim=-1)
                yt = torch.from_numpy(y_set[a:b].astype(np.int64)).to(dev)
                nll_sum += float(F.nll_loss(lp_s, yt, reduction="sum").item())
                kl_sum += float((lp_t.exp() * (lp_t - lp_s)).sum().item())
                del cc, lg_t, lp_t, z, lg_s, lp_s, yt
        return round(nll_sum / float(n_s), 5), round(kl_sum / float(n_s), 5)

    start_he = _score_set(C_he_pca, y_he, 0.0)
    rng = np.random.default_rng(101 + k)
    n_tr = len(C_tr_pca)
    for step in range(steps):
        lr_cur = CODEC_LR * min(1.0, (step + 1) / 50.0) * (0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * step / float(steps))))
        opt.param_groups[0]["lr"] = lr_cur
        idx = np.sort(rng.choice(n_tr, size=batch, replace=False))
        cc = torch.from_numpy(C_tr_pca[idx].astype(np.float32)).to(dev)
        with torch.no_grad():
            lg_t = b_t + cc @ M_t
            lp_t = F.log_softmax(lg_t, dim=-1)
            p_t = lp_t.exp()
        opt.zero_grad(set_to_none=True)
        z = cc @ E
        if train_noise > 0.0:
            eps = torch.randn_like(z) * (train_noise * std_k)
            z = z + eps
        lg_s = b_t + (z @ Dm) @ M_t
        lp_s = F.log_softmax(lg_s, dim=-1)
        loss = (p_t * (lp_t - lp_s)).sum(dim=-1).mean()
        loss.backward()
        torch.nn.utils.clip_grad_norm_([E, Dm], 1.0)
        opt.step()
        del cc, lg_t, lp_t, p_t, z, lg_s, lp_s, loss

    he_clean, he_kl = _score_set(C_he_pca, y_he, 0.0)
    sm_clean, sm_kl = _score_set(C_sm_pca, y_sm, 0.0)
    noisy_he = {str(lv): _score_set(C_he_pca, y_he, lv)[0] for lv in CODEC_EVAL_NOISES}
    res = {
        "k": k,
        "train_code_noise": train_noise,
        "steps": steps,
        "batch_size": batch,
        "heldout_loss_at_start": start_he[0],
        "heldout_loss": he_clean,
        "heldout_kl_from_row3": he_kl,
        "fit_sample_loss": sm_clean,
        "fit_sample_kl_from_row3": sm_kl,
        "fit_vs_heldout_gap": round(he_clean - sm_clean, 5),
        "heldout_loss_by_eval_noise": noisy_he,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    E_np = E.detach().cpu().numpy()
    Dm_np = Dm.detach().cpu().numpy()
    del M_t, b_t, std_k, E, Dm, opt
    torch.cuda.empty_cache()
    return res, E_np, Dm_np


def _fit_linear_output_table_row6(
    X_fit: np.ndarray,
    y_fit: np.ndarray,
    X_held: np.ndarray,
    y_held: np.ndarray,
    vocab_size: int,
    dev: torch.device,
    steps: int = 800,
    batch_size: int = 512,
    lr: float = 3e-3,
    weight_decay: float = 1e-4,
    seed: int = 101,
) -> dict:
    """Fit a linear output table `W x + b` minimizing cross-entropy on fit clause-end read points,
       then score fit and held-out clause-end read points (Row 6)."""
    t0 = time.time()
    torch.manual_seed(seed)
    np.random.seed(seed)
    n_fit, d_in = X_fit.shape
    # Standardize input features using fit stats only for fair conditioning across d_in & scales
    if d_in > 0:
        mu = X_fit.mean(axis=0, keepdims=True).astype(np.float32)
        sd = np.maximum(X_fit.std(axis=0, keepdims=True).astype(np.float32), 1e-5)
        Xf = torch.from_numpy(((X_fit.astype(np.float32) - mu) / sd)).to(dev)
        Xh = torch.from_numpy(((X_held.astype(np.float32) - mu) / sd)).to(dev)
        head = nn.Linear(d_in, vocab_size, bias=True).to(dev)
        nn.init.zeros_(head.weight)
        nn.init.zeros_(head.bias)
    else:
        Xf = None
        Xh = None
        head = nn.Parameter(torch.zeros(vocab_size, device=dev))

    yf = torch.from_numpy(y_fit.astype(np.int64)).to(dev)
    yh = torch.from_numpy(y_held.astype(np.int64)).to(dev)
    params = list(head.parameters()) if d_in > 0 else [head]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay)

    rng = np.random.default_rng(seed)
    for step in range(steps):
        lr_cur = lr * min(1.0, (step + 1) / 40.0) * (0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * step / float(steps))))
        opt.param_groups[0]["lr"] = lr_cur
        idx = rng.integers(0, n_fit, size=min(batch_size, n_fit))
        idx_t = torch.from_numpy(idx).to(dev)
        opt.zero_grad(set_to_none=True)
        lg = head(Xf[idx_t]) if d_in > 0 else head.unsqueeze(0).expand(len(idx), -1)
        loss = F.cross_entropy(lg, yf[idx_t])
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()

    def _eval_split(X_t, y_t) -> float:
        n_s = len(y_t)
        tot = 0.0
        with torch.no_grad():
            for a in range(0, n_s, 512):
                b = min(n_s, a + 512)
                lg = head(X_t[a:b]) if d_in > 0 else head.unsqueeze(0).expand(b - a, -1)
                tot += float(F.cross_entropy(lg, y_t[a:b], reduction="sum").item())
        return round(tot / float(n_s), 5)

    fit_loss = _eval_split(Xf, yf)
    held_loss = _eval_split(Xh, yh)
    del Xf, Xh, yf, yh, head, opt
    torch.cuda.empty_cache()
    return {
        "d_in": int(d_in),
        "n_fit_pts": int(n_fit),
        "n_held_pts": int(len(y_held)),
        "fit_loss": fit_loss,
        "heldout_loss": held_loss,
        "fit_vs_heldout_gap": round(held_loss - fit_loss, 5),
        "elapsed_sec": round(time.time() - t0, 1),
    }


def classify_stageA_readings(
    pass_kind: str,
    row1_loss: float,
    row3_primary_loss: float,
    row4_by_k: dict[int, float],
    row5_by_k: dict[int, dict],
    row6_153_loss: float,
    row6_row5_loss: float,
    row6_floor_loss: float,
) -> dict:
    """Exact verbatim locked readings from Referee Notes 18:00 PT Pt 1 & 18:15 PT Pt 2.2."""
    r1_holds = bool(row3_primary_loss <= row1_loss)
    r1_label = (
        "the combined shape is at least as good as one teacher"
        if r1_holds
        else "combined shape above reading teacher"
    )
    r2_per_k = {}
    for k in CODEC_KS:
        r4 = float(row4_by_k[k])
        r5 = float(row5_by_k[k]["heldout_loss"])
        gap = float(row5_by_k[k]["fit_vs_heldout_gap"])
        holds_k = bool((r5 < r4 - 0.10) and (gap < 0.30))
        r2_per_k[str(k)] = {
            "row4_loss": r4,
            "row5_loss": r5,
            "row5_minus_row4": round(r5 - r4, 5),
            "fit_vs_heldout_gap": gap,
            "holds": holds_k,
        }
    r2_holds_k384 = bool(r2_per_k["384"]["holds"])
    r2_holds_any = any(v["holds"] for v in r2_per_k.values())
    r2_label = (
        "the fitted code beats the squeeze"
        if r2_holds_k384
        else ("beats squeeze at some k, not k=384" if r2_holds_any else "fitted code did not beat squeeze by >0.10")
    )
    dist_to_floor = abs(row6_153_loss - row6_floor_loss)
    dist_to_row5 = abs(row6_153_loss - row6_row5_loss)
    r3_holds = bool(dist_to_floor < dist_to_row5)
    r3_label = (
        "the old capture loses the next word"
        if r3_holds
        else "old capture closer to row 5 than to floor"
    )
    return {
        "pass_kind": pass_kind,
        "reading1_combined_vs_one_teacher": {
            "row1_loss": row1_loss,
            "row3_primary_loss": row3_primary_loss,
            "diff_row3_minus_row1": round(row3_primary_loss - row1_loss, 5),
            "holds": r1_holds,
            "locked_reading": r1_label,
        },
        "reading2_fitted_code_vs_squeeze": {
            "per_k": r2_per_k,
            "holds_k384": r2_holds_k384,
            "holds_all_k": all(v["holds"] for v in r2_per_k.values()),
            "locked_reading": r2_label,
        },
        "reading3_old_capture_vs_floor_and_row5": {
            "row6_item153_loss": row6_153_loss,
            "row6_row5_loss": row6_row5_loss,
            "row6_floor_loss": row6_floor_loss,
            "dist_to_floor": round(dist_to_floor, 5),
            "dist_to_row5": round(dist_to_row5, 5),
            "holds": r3_holds,
            "locked_reading": r3_label,
        },
        "stageB_gate_first_two_readings_hold": bool(r1_holds and r2_holds_k384),
    }


def _self_test_cpu() -> None:
    # 1. Alignment check: synthetic student ends vs teacher offsets
    class _DummyTok:
        bos_token_id = 1
        def __call__(self, text, add_special_tokens=False, return_offsets_mapping=True):
            # 3-char chunks
            offs = [(i, min(len(text), i + 3)) for i in range(0, len(text), 3)]
            return {"input_ids": list(range(10, 10 + len(offs))), "offset_mapping": offs}

    dt = _DummyTok()
    t_ids, pts, n_ex, n_lg, ex_m = align_teacher_to_student_grid(dt, [2, 3, 5, 6], "abcdef", [1])
    # ends: 2 -> none ended -> fallback first text token (idx 0 + lead 1 = 1), lag
    # ends: 3 -> tok 0 (0,3) exact -> idx 1, exact
    # ends: 5 -> tok 0 (0,3) lag -> idx 1, lag
    # ends: 6 -> tok 1 (3,6) exact -> idx 2, exact
    assert pts == [1, 1, 1, 2] and n_ex == 2 and n_lg == 2 and ex_m == [False, True, False, True]

    # 2. Coverage-normalized projector inverse (Row 3b algebra check)
    rng = np.random.default_rng(7)
    d_big, d_sm = 12, 8
    U, _ = np.linalg.qr(rng.normal(size=(d_big, d_sm)))
    maps = [
        (np.zeros((1, d_big)), np.zeros((1, d_big)), np.eye(d_big, dtype=np.float32), 1.0),
        (np.zeros((1, d_sm)), np.zeros((1, d_big)), U.astype(np.float32), 1.0),
    ]
    inv_P = _compute_cov_inv_sum_projectors(maps, d_big)
    # In subspace U: sum_k P_k has eig 2 -> inv_P has eig 0.5; orthogonal to U: eig 1 -> inv_P has eig 1.0
    v_in = U[:, 0]
    v_out = rng.normal(size=d_big)
    v_out = v_out - U @ (U.T @ v_out)
    v_out /= np.linalg.norm(v_out)
    assert np.allclose(inv_P @ v_in, 0.5 * v_in, atol=1e-5)
    assert np.allclose(inv_P @ v_out, 1.0 * v_out, atol=1e-5)

    # 3. Locked readings check
    rd = classify_stageA_readings(
        "first", row1_loss=1.50, row3_primary_loss=1.48,
        row4_by_k={384: 2.40, 1024: 1.90, 2560: 1.65},
        row5_by_k={
            384: {"heldout_loss": 1.62, "fit_vs_heldout_gap": 0.08},
            1024: {"heldout_loss": 1.54, "fit_vs_heldout_gap": 0.05},
            2560: {"heldout_loss": 1.50, "fit_vs_heldout_gap": 0.03},
        },
        row6_153_loss=5.20, row6_row5_loss=3.10, row6_floor_loss=6.00,
    )
    assert rd["reading1_combined_vs_one_teacher"]["holds"] is True
    assert rd["reading2_fitted_code_vs_squeeze"]["holds_k384"] is True
    assert rd["reading3_old_capture_vs_floor_and_row5"]["holds"] is True
    assert rd["stageB_gate_first_two_readings_hold"] is True
    print("ITEM165_STAGEA_SELF_TEST_OK")


def main() -> None:
    ap = argparse.ArgumentParser(description="Item 165 Shape Capture v2 Stage A (Capture Quality, No Student Trained)")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--pass-kind", choices=["first", "second"], default="first")
    ap.add_argument("--segs-json", type=Path, default=None)
    ap.add_argument("--item153-targets-npz", type=Path, default=None)
    ap.add_argument("--work-dir", type=Path, default=None)
    ap.add_argument("--out-json", type=Path, default=None)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--codec-steps", type=int, default=CODEC_STEPS)
    args = ap.parse_args()

    if args.self_test:
        _self_test_cpu()
        return

    t_all = time.time()
    dev = torch.device("cuda")
    gpu_name = torch.cuda.get_device_name(0)
    gpu_mem_gb = round(torch.cuda.get_device_properties(0).total_memory / (1024 ** 3), 2)
    print(f"[ITEM165_A] pass={args.pass_kind} gpu='{gpu_name}' ({gpu_mem_gb} GB)", flush=True)

    teachers = FIRST_PASS_TEACHERS if args.pass_kind == "first" else SECOND_PASS_TEACHERS
    read_key, read_hf = ("qwen3_8b_base", "Qwen/Qwen3-8B-Base") if args.pass_kind == "first" else ("gemma4_31b_base", "google/gemma-4-31B")
    read_idx = [k for k, _ in teachers].index(read_key)

    args.work_dir.mkdir(parents=True, exist_ok=True)
    seg_obj = json.loads(args.segs_json.read_text(encoding="utf-8"))
    segs_list = seg_obj["segs"]
    texts = ["".join(s) for s in segs_list]
    n_pass = len(texts)
    assert n_pass == 4907, f"Expected 4907 passages, got {n_pass}"
    fit_pass_idx, held_pass_idx, split_sha = build_passage_split(n_pass)
    held_pass_set = set(held_pass_idx.tolist())

    # 1) Build student token grid & shared piece vocabulary across all teachers
    read_tok = AutoTokenizer.from_pretrained(read_hf, use_fast=True)
    assert read_tok.is_fast, f"Reading tokenizer must be fast for offset_mapping: {read_hf}"
    s_ids_list, s_ends_list = [], []
    for txt in texts:
        enc = read_tok(txt, add_special_tokens=False, return_offsets_mapping=True)
        s_ids_list.append([int(x) for x in enc["input_ids"]])
        s_ends_list.append([int(b) for _, b in enc["offset_mapping"]])
    p_off = np.concatenate([[0], np.cumsum([len(x) for x in s_ids_list])]).astype(np.int64)
    n_tot_rows = int(p_off[-1])
    s_ids_flat = np.concatenate([np.array(x, dtype=np.int32) for x in s_ids_list])
    print(f"[ITEM165_A] Grid ({read_hf}): passages={n_pass} (fit={len(fit_pass_idx)}, held={len(held_pass_idx)}), total_tokens={n_tot_rows:,}", flush=True)

    teacher_toks = {}
    for tkey, thf in teachers:
        tok_t = AutoTokenizer.from_pretrained(thf, use_fast=True)
        assert tok_t.is_fast, f"Teacher tokenizer must be fast: {thf}"
        teacher_toks[tkey] = tok_t

    shared_vocab = build_shared_piece_vocab(read_tok, {k: teacher_toks[k] for k, _ in teachers})
    n_shared_pieces = int(len(shared_vocab["_read"]))
    read_id_to_shared = np.full(len(read_tok) + 1024, -1, dtype=np.int32)
    read_id_to_shared[shared_vocab["_read"]] = np.arange(n_shared_pieces, dtype=np.int32)
    print(f"[ITEM165_A] Shared single-token pieces across all {len(teachers)} tokenizers: {n_shared_pieces:,}", flush=True)

    # Precompute alignments & exact-end masks for all teachers
    align_data = {}
    all_exact_mask = np.ones(n_tot_rows, dtype=bool)
    align_stats = {}
    for tkey, thf in teachers:
        tok_t = teacher_toks[tkey]
        lead = lead_in_tokens(tok_t)
        items_t = []
        tot_ex, tot_lg = 0, 0
        ex_flat = np.zeros(n_tot_rows, dtype=bool)
        for pi in range(n_pass):
            t_ids, pts, nex, nlg, em = align_teacher_to_student_grid(tok_t, s_ends_list[pi], texts[pi], lead)
            items_t.append((t_ids, pts))
            tot_ex += nex
            tot_lg += nlg
            ex_flat[p_off[pi] : p_off[pi + 1]] = em
        all_exact_mask &= ex_flat
        align_data[tkey] = (items_t, lead)
        align_stats[tkey] = {
            "hf_id": thf,
            "has_bos": bool(tok_t.bos_token_id is not None),
            "lead_in_len": len(lead),
            "min_read_pos": int(min(min(pts) for _, pts in items_t)),
            "exact_end_count": int(tot_ex),
            "lag_count": int(tot_lg),
            "exact_end_share": round(tot_ex / float(n_tot_rows), 5),
            "lag_share": round(tot_lg / float(n_tot_rows), 5),
        }
        print(f"  [ALIGN:{tkey}] exact={align_stats[tkey]['exact_end_share']:.4f} lag={align_stats[tkey]['lag_share']:.4f} min_pos={align_stats[tkey]['min_read_pos']}", flush=True)

    # Build held-out next-token index arrays (every token t except last token of each held-out passage)
    held_rows_list, held_y_list, held_pass_row_off = [], [], [0]
    for pi in held_pass_idx.tolist():
        a, b = int(p_off[pi]), int(p_off[pi + 1])
        if b - a >= 2:
            held_rows_list.append(np.arange(a, b - 1, dtype=np.int64))
            held_y_list.append(s_ids_flat[a + 1 : b].astype(np.int32))
            held_pass_row_off.append(held_pass_row_off[-1] + (b - a - 1))
        else:
            held_pass_row_off.append(held_pass_row_off[-1])
    held_rows = np.concatenate(held_rows_list)
    held_y = np.concatenate(held_y_list)
    held_pass_row_off = np.array(held_pass_row_off, dtype=np.int64)

    # Fit-sample next-token arrays (500 deterministic fit passages for fit-vs-heldout gap)
    sm_pass_idx = np.sort(np.random.default_rng(SPLIT_SEED + 7).choice(fit_pass_idx, size=500, replace=False)).astype(np.int32)
    sm_rows_list, sm_y_list = [], []
    for pi in sm_pass_idx.tolist():
        a, b = int(p_off[pi]), int(p_off[pi + 1])
        if b - a >= 2:
            sm_rows_list.append(np.arange(a, b - 1, dtype=np.int64))
            sm_y_list.append(s_ids_flat[a + 1 : b].astype(np.int32))
    sm_rows = np.concatenate(sm_rows_list)
    sm_y = np.concatenate(sm_y_list)

    # Fit row indices (all rows in fit passages)
    fit_rows = np.concatenate([np.arange(int(p_off[pi]), int(p_off[pi + 1]), dtype=np.int64) for pi in fit_pass_idx.tolist()])

    # Row 7 exact positions: held-out next-token positions where ALL teachers end exactly at student token end AND next token is in shared_vocab
    r7_valid_mask = np.array(
        [bool(all_exact_mask[int(r)] and read_id_to_shared[int(y)] >= 0) for r, y in zip(held_rows.tolist(), held_y.tolist())],
        dtype=bool,
    )
    r7_held_pos_idx = np.flatnonzero(r7_valid_mask).astype(np.int64)  # index into held_rows / held_y
    r7_global_rows = held_rows[r7_held_pos_idx]
    r7_y_shared = read_id_to_shared[held_y[r7_held_pos_idx]].astype(np.int32)
    r7_row_to_slot = {int(r): int(s) for s, r in enumerate(r7_global_rows.tolist())}
    print(f"[ITEM165_A] Held-out next-token pairs={len(held_rows):,} | Row 7 exact-boundary shared-piece pairs={len(r7_held_pos_idx):,} ({100.0*len(r7_held_pos_idx)/len(held_rows):.1f}%)", flush=True)

    # 2) Extract final-norm hidden states (bf16 CUDA -> fp16 .npy memmap) + Row 7 probabilities per teacher
    extract_meta = {}
    dims = []
    for tkey, thf in teachers:
        state_npy = args.work_dir / f"states_{args.pass_kind}_{tkey}.npy"
        r7_npz = args.work_dir / f"row7_{args.pass_kind}_{tkey}.npz"
        meta_json = args.work_dir / f"meta_{args.pass_kind}_{tkey}.json"
        head_npz = args.work_dir / f"head_{args.pass_kind}_{read_key}.npz"

        if state_npy.exists() and r7_npz.exists() and meta_json.exists() and (tkey != read_key or head_npz.exists()):
            m_old = json.loads(meta_json.read_text(encoding="utf-8"))
            extract_meta[tkey] = m_old
            dims.append(int(m_old["d_model"]))
            print(f"[EXTRACT:{tkey}] RESUMED {state_npy.name} d={m_old['d_model']} bytes={m_old['storage_bytes']:,}", flush=True)
            continue

        t0 = time.time()
        print(f"[EXTRACT:{tkey}] Loading {thf} in bfloat16...", flush=True)
        model = AutoModelForCausalLM.from_pretrained(thf, torch_dtype=torch.bfloat16, device_map=None).to(dev)
        model.eval()
        for p in model.parameters():
            p.requires_grad_(False)
        rev_sha = str(getattr(model.config, "_commit_hash", "unknown"))
        norm_mod, W_head, b_head = _find_final_norm_and_head(model)
        d_model = int(W_head.shape[1])
        dims.append(d_model)
        if tkey == read_key:
            np.savez(head_npz, W=W_head.astype(np.float16), has_bias=np.array(b_head is not None), b=(b_head.astype(np.float32) if b_head is not None else np.zeros(1, dtype=np.float32)))

        tok_t = teacher_toks[tkey]
        pad_id = int(tok_t.pad_token_id) if tok_t.pad_token_id is not None else int(tok_t.eos_token_id or 0)
        items_t, _lead = align_data[tkey]

        # Disk-backed memmap for [n_tot_rows, d_model] float16
        mm = np.lib.format.open_memmap(str(state_npy), mode="w+", dtype=np.float16, shape=(n_tot_rows, d_model))
        r7_p_full = np.zeros(len(r7_held_pos_idx), dtype=np.float32)
        r7_p_shared = np.zeros(len(r7_held_pos_idx), dtype=np.float32)
        shared_ids_t = torch.from_numpy(shared_vocab[tkey].astype(np.int64)).to(dev)
        W_t_dev = torch.from_numpy(W_head.T.astype(np.float32)).to(dev)  # [D, V]
        b_t_dev = torch.from_numpy(b_head.astype(np.float32)).to(dev) if b_head is not None else None

        cap_h = {}
        hk = norm_mod.register_forward_hook(lambda _m, _i, o: cap_h.__setitem__("h", (o[0] if isinstance(o, tuple) else o).detach()))

        order = np.argsort([len(x[0]) for x in items_t], kind="stable").tolist()
        bs_cur = int(args.batch_size)
        n_tok_proc = 0
        pos_i = 0
        try:
            with torch.inference_mode():
                while pos_i < len(order):
                    batch_pis = order[pos_i : pos_i + bs_cur]
                    ml = max(len(items_t[pi][0]) for pi in batch_pis)
                    inp = torch.full((len(batch_pis), ml), pad_id, dtype=torch.long, device=dev)
                    attn = torch.zeros((len(batch_pis), ml), dtype=torch.long, device=dev)
                    for bi, pi in enumerate(batch_pis):
                        ids = items_t[pi][0]
                        inp[bi, : len(ids)] = torch.tensor(ids, dtype=torch.long, device=dev)
                        attn[bi, : len(ids)] = 1
                    try:
                        cap_h.clear()
                        with torch.autocast("cuda", dtype=torch.bfloat16):
                            # Run backbone only (avoids materializing full [B, L, V] logits!)
                            if hasattr(model, "model") and hasattr(model.model, "language_model"):
                                model.model.language_model(input_ids=inp, attention_mask=attn, use_cache=False)
                            else:
                                model.model(input_ids=inp, attention_mask=attn, use_cache=False)
                    except torch.OutOfMemoryError:
                        del inp, attn
                        torch.cuda.empty_cache()
                        if bs_cur == 1:
                            raise
                        bs_cur = max(1, bs_cur // 2)
                        print(f"  [EXTRACT:{tkey}] OOM shrink batch_size -> {bs_cur}", flush=True)
                        continue

                    h_all = cap_h["h"]  # [B, ml, D] bf16
                    for bi, pi in enumerate(batch_pis):
                        pts = items_t[pi][1]
                        pts_t = torch.tensor(pts, dtype=torch.long, device=dev)
                        h_p = h_all[bi, pts_t, :]  # [n_s, D]
                        a0, a1 = int(p_off[pi]), int(p_off[pi + 1])
                        mm[a0:a1] = h_p.to(torch.float16).cpu().numpy()

                        # Row 7 exact-boundary shared-piece probabilities on held-out passages
                        if pi in held_pass_set:
                            slots_local, slots_global, slots_ys = [], [], []
                            for loc_j in range(a1 - a0 - 1):
                                gr = a0 + loc_j
                                sl = r7_row_to_slot.get(gr)
                                if sl is not None:
                                    slots_local.append(loc_j)
                                    slots_global.append(sl)
                                    slots_ys.append(int(r7_y_shared[sl]))
                            if slots_local:
                                hs = h_p[torch.tensor(slots_local, dtype=torch.long, device=dev)].float()
                                lg = hs @ W_t_dev
                                if b_t_dev is not None:
                                    lg = lg + b_t_dev
                                lse_full = torch.logsumexp(lg, dim=-1)
                                lg_sh = lg[:, shared_ids_t]
                                lse_sh = torch.logsumexp(lg_sh, dim=-1)
                                ys_t = torch.tensor(slots_ys, dtype=torch.long, device=dev)
                                tgt_lg = lg_sh[torch.arange(len(slots_ys), device=dev), ys_t]
                                r7_p_full[slots_global] = torch.exp(tgt_lg - lse_full).cpu().numpy()
                                r7_p_shared[slots_global] = torch.exp(tgt_lg - lse_sh).cpu().numpy()
                                del hs, lg, lse_full, lg_sh, lse_sh, ys_t, tgt_lg
                        del pts_t, h_p

                    n_tok_proc += sum(len(items_t[pi][0]) for pi in batch_pis)
                    pos_i += len(batch_pis)
                    del inp, attn, h_all
                    if pos_i % 800 < bs_cur or pos_i == len(order):
                        el = time.time() - t0
                        print(f"  [EXTRACT:{tkey}] {pos_i}/{n_pass} ({100.0*pos_i/n_pass:.1f}%) | {n_tok_proc/max(el,1e-3):.0f} tok/s | {el:.1f}s", flush=True)
        finally:
            hk.remove()
            mm.flush()
            del mm, model, W_t_dev, b_t_dev, shared_ids_t
            gc.collect()
            torch.cuda.empty_cache()

        np.savez_compressed(r7_npz, p_full=r7_p_full, p_shared=r7_p_shared)
        st_bytes = int(state_npy.stat().st_size)
        el_tot = round(time.time() - t0, 1)
        m_info = {
            "teacher_key": tkey,
            "hf_id": thf,
            "hf_revision_sha": rev_sha,
            "precision": "bfloat16_cuda",
            "machine_gpu": gpu_name,
            "d_model": d_model,
            "storage_bytes": st_bytes,
            "storage_gib": round(st_bytes / (1024 ** 3), 3),
            "extract_sec": el_tot,
            "teacher_tokens": int(n_tok_proc),
            "alignment": align_stats[tkey],
        }
        meta_json.write_text(json.dumps(m_info, indent=2) + "\n", encoding="utf-8")
        extract_meta[tkey] = m_info
        print(f"[EXTRACT:{tkey}] DONE in {el_tot}s | {m_info['storage_gib']} GiB", flush=True)

    # 3) Load memmaps & compute 5x-median oversized-state caps strictly on fit-passage rows
    mmaps = [np.load(args.work_dir / f"states_{args.pass_kind}_{k}.npy", mmap_mode="r") for k, _ in teachers]
    head_d = np.load(args.work_dir / f"head_{args.pass_kind}_{read_key}.npz")
    W_head = head_d["W"].astype(np.float32)  # [V, d_read]
    b_head = head_d["b"].astype(np.float32) if bool(head_d["has_bias"].item()) else None
    d_read = int(W_head.shape[1])
    W_t = torch.from_numpy(W_head.T.copy()).to(dev)
    b_t = torch.from_numpy(b_head.copy()).to(dev) if b_head is not None else None

    caps = []
    oversized_stats = {}
    clean_fit_mask = np.ones(len(fit_rows), dtype=bool)
    for ti, (tkey, _thf) in enumerate(teachers):
        fit_nrms = np.empty(len(fit_rows), dtype=np.float32)
        for a in range(0, len(fit_rows), 65536):
            X = mmaps[ti][fit_rows[a : a + 65536]].astype(np.float32)
            fit_nrms[a : a + 65536] = np.linalg.norm(X, axis=1)
        med = float(np.median(fit_nrms))
        cap = CAP_TIMES_MEDIAN * med
        over_fit = fit_nrms > cap
        clean_fit_mask &= (~over_fit)

        held_nrms = np.empty(len(held_rows), dtype=np.float32)
        for a in range(0, len(held_rows), 65536):
            X = mmaps[ti][held_rows[a : a + 65536]].astype(np.float32)
            held_nrms[a : a + 65536] = np.linalg.norm(X, axis=1)
        over_held = held_nrms > cap

        caps.append(cap)
        oversized_stats[tkey] = {
            "fit_median_norm": round(med, 4),
            "cap_5x_median": round(cap, 4),
            "fit_oversized_count": int(over_fit.sum()),
            "fit_oversized_share": round(float(over_fit.mean()), 6),
            "held_oversized_count": int(over_held.sum()),
            "held_oversized_share": round(float(over_held.mean()), 6),
        }
        print(
            f"  [CAP:{tkey}] med={med:.2f} cap5x={cap:.2f} | over_fit={over_fit.sum()} ({100*over_fit.mean():.4f}%) | over_held={over_held.sum()} ({100*over_held.mean():.4f}%)",
            flush=True,
        )

    clean_fit_rows = fit_rows[clean_fit_mask]
    print(f"[ITEM165_A] Clean fit rows (all teachers <= 5x median): {len(clean_fit_rows):,}/{len(fit_rows):,} ({100.0*len(clean_fit_rows)/len(fit_rows):.3f}%)", flush=True)

    def _get_capped(ti: int, row_idx: np.ndarray) -> np.ndarray:
        X = mmaps[ti][row_idx].astype(np.float32)
        nrm = np.linalg.norm(X, axis=1, keepdims=True)
        return X * np.minimum(1.0, caps[ti] / np.maximum(nrm, 1e-6))

    # Precompute RMS on clean fit rows per teacher
    rms_list = []
    for ti in range(len(teachers)):
        _mu_t, rms_t = _chunked_mean_and_rms(mmaps[ti], clean_fit_rows, caps[ti])
        rms_list.append(rms_t)

    # 4) ROW 1: Reading teacher whole (capped at 5x median + uncapped check)
    print("[ITEM165_A] Scoring Row 1 (reading teacher whole)...", flush=True)
    r1_held_states = _get_capped(read_idx, held_rows)
    row1_loss, row1_per_row = _eval_nll_through_head(r1_held_states, held_y, W_t, b_t, dev, return_per_row=True)
    row1_uncapped_loss, _ = _eval_nll_through_head(mmaps[read_idx][held_rows].astype(np.float32), held_y, W_t, b_t, dev)
    r1_sm_states = _get_capped(read_idx, sm_rows)
    row1_fit_loss, _ = _eval_nll_through_head(r1_sm_states, sm_y, W_t, b_t, dev)
    print(f"  [ROW 1] held={row1_loss:.5f} (uncapped={row1_uncapped_loss:.5f}) fit_sample={row1_fit_loss:.5f}", flush=True)

    # 5) ROW 2: Reading teacher squeezed to 256 directions by variance (PCA on clean fit rows only)
    print("[ITEM165_A] Computing Row 2 (reading teacher PCA-256)...", flush=True)
    read_clean_fp16 = np.empty((len(clean_fit_rows), d_read), dtype=np.float16)
    for a in range(0, len(clean_fit_rows), 32768):
        b = min(len(clean_fit_rows), a + 32768)
        read_clean_fp16[a:b] = _get_capped(read_idx, clean_fit_rows[a:b]).astype(np.float16)
    mu_r, ev_r, V_r = _chunked_pca(read_clean_fp16, dev)
    V_r256 = V_r[:, :256]
    r2_held = mu_r + ((r1_held_states - mu_r) @ V_r256) @ V_r256.T
    row2_loss, _ = _eval_nll_through_head(r2_held, held_y, W_t, b_t, dev)
    r2_sm = mu_r + ((r1_sm_states - mu_r) @ V_r256) @ V_r256.T
    row2_fit_loss, _ = _eval_nll_through_head(r2_sm, sm_y, W_t, b_t, dev)
    del r2_held, r2_sm, V_r
    print(f"  [ROW 2] PCA-256 held={row2_loss:.5f} fit_sample={row2_fit_loss:.5f} gap={row2_loss - row2_fit_loss:+.5f}", flush=True)

    # 6) ROW 3 (and 3a / 3b / 1p for Second Pass): 10-round GPA on clean fit rows only
    def _get_norm_clean_view(ti: int, a: int, b: int) -> np.ndarray:
        return _get_capped(ti, clean_fit_rows[a:b]) / float(rms_list[ti])

    print("[ITEM165_A] Running 10-round GPA (Row 3 / 3a)...", flush=True)
    maps_3a, invP_3a, avg_fit_3a = run_gpa_fit(_get_norm_clean_view, len(clean_fit_rows), dims, d_read, dev, coverage_normalized=False)
    m_to_read_3a = _fit_procrustes_map_chunked(
        lambda a, b: avg_fit_3a[a:b].astype(np.float32),
        lambda a, b: read_clean_fp16[a:b].astype(np.float32),
        len(clean_fit_rows), d_read, d_read, dev,
    )

    def _build_combined_for_rows(row_idx: np.ndarray, maps_u, invP_u, m_read_u) -> np.ndarray:
        out = np.empty((len(row_idx), d_read), dtype=np.float32)
        for a in range(0, len(row_idx), 16384):
            b = min(len(row_idx), a + 16384)
            rviews = [_get_capped(ti, row_idx[a:b]) for ti in range(len(teachers))]
            out[a:b] = _apply_combined_chunk(rviews, rms_list, maps_u, invP_u, m_read_u)
        return out

    r3a_held = _build_combined_for_rows(held_rows, maps_3a, invP_3a, m_to_read_3a)
    row3a_loss, row3a_per_row = _eval_nll_through_head(r3a_held, held_y, W_t, b_t, dev, return_per_row=True)
    r3a_sm = _build_combined_for_rows(sm_rows, maps_3a, invP_3a, m_to_read_3a)
    row3a_fit_loss, _ = _eval_nll_through_head(r3a_sm, sm_y, W_t, b_t, dev)
    print(f"  [ROW 3a] held={row3a_loss:.5f} fit_sample={row3a_fit_loss:.5f} gap={row3a_loss - row3a_fit_loss:+.5f}", flush=True)

    row1p_res = None
    row3b_res = None
    if args.pass_kind == "second":
        # Row 1p: Gemma's own held-out rows with deviation shrunk to 1/4 orthogonal to first narrow teacher's image
        narrow_k = next(k for k in range(len(teachers)) if dims[k] < d_read)
        R_n = maps_3a[narrow_k][2].astype(np.float32)  # [d_read, d_narrow]
        P_n = R_n @ R_n.T
        dev_g = r1_held_states - mu_r
        dev_in = dev_g @ P_n
        r1p_held = mu_r + dev_in + 0.25 * (dev_g - dev_in)
        row1p_loss, _ = _eval_nll_through_head(r1p_held, held_y, W_t, b_t, dev)
        row1p_res = {"heldout_loss": round(row1p_loss, 5), "minus_row1": round(row1p_loss - row1_loss, 5), "narrow_teacher_ref": teachers[narrow_k][0]}
        print(f"  [ROW 1p] held={row1p_loss:.5f} (vs Row 1: {row1p_loss - row1_loss:+.5f})", flush=True)
        del dev_g, dev_in, r1p_held, P_n

        # Row 3b: coverage-normalized 10-round GPA (18:15 PT Point 2.2)
        print("[ITEM165_A] Running 10-round coverage-normalized GPA (Row 3b)...", flush=True)
        maps_3b, invP_3b, avg_fit_3b = run_gpa_fit(_get_norm_clean_view, len(clean_fit_rows), dims, d_read, dev, coverage_normalized=True)
        m_to_read_3b = _fit_procrustes_map_chunked(
            lambda a, b: avg_fit_3b[a:b].astype(np.float32),
            lambda a, b: read_clean_fp16[a:b].astype(np.float32),
            len(clean_fit_rows), d_read, d_read, dev,
        )
        r3b_held = _build_combined_for_rows(held_rows, maps_3b, invP_3b, m_to_read_3b)
        row3b_loss, row3b_per_row = _eval_nll_through_head(r3b_held, held_y, W_t, b_t, dev, return_per_row=True)
        r3b_sm = _build_combined_for_rows(sm_rows, maps_3b, invP_3b, m_to_read_3b)
        row3b_fit_loss, _ = _eval_nll_through_head(r3b_sm, sm_y, W_t, b_t, dev)
        row3b_res = {"heldout_loss": round(row3b_loss, 5), "fit_sample_loss": round(row3b_fit_loss, 5), "fit_vs_heldout_gap": round(row3b_loss - row3b_fit_loss, 5)}
        print(f"  [ROW 3b] held={row3b_loss:.5f} fit_sample={row3b_fit_loss:.5f} gap={row3b_loss - row3b_fit_loss:+.5f}", flush=True)

        # Referee 18:15 PT Pt 2.2: Reading 1 on 3b; Rows 4 & 5 on whichever of 3a/3b is lower on FIT passages
        primary_r3_loss = row3b_loss
        primary_r3_per_row = row3b_per_row
        use_3b_for_45 = bool(row3b_fit_loss <= row3a_fit_loss)
        if use_3b_for_45:
            maps_45, invP_45, m_read_45, avg_fit_45, r3_held_45, r3_sm_45, r45_src = maps_3b, invP_3b, m_to_read_3b, avg_fit_3b, r3b_held, r3b_sm, "row3b"
            del avg_fit_3a, r3a_held, r3a_sm
        else:
            maps_45, invP_45, m_read_45, avg_fit_45, r3_held_45, r3_sm_45, r45_src = maps_3a, invP_3a, m_to_read_3a, avg_fit_3a, r3a_held, r3a_sm, "row3a"
            del avg_fit_3b, r3b_held, r3b_sm
    else:
        primary_r3_loss = row3a_loss
        primary_r3_per_row = row3a_per_row
        maps_45, invP_45, m_read_45, avg_fit_45, r3_held_45, r3_sm_45, r45_src = maps_3a, invP_3a, m_to_read_3a, avg_fit_3a, r3a_held, r3a_sm, "row3"

    del read_clean_fp16
    gc.collect()

    # Per-passage win counts (Row 3 primary vs Row 1 across the 491 held-out passages)
    p_r1 = np.array([row1_per_row[held_pass_row_off[j] : held_pass_row_off[j + 1]].mean() for j in range(len(held_pass_idx))], dtype=np.float64)
    p_r3 = np.array([primary_r3_per_row[held_pass_row_off[j] : held_pass_row_off[j + 1]].mean() for j in range(len(held_pass_idx))], dtype=np.float64)
    p_diff = p_r3 - p_r1
    rng_pb = np.random.default_rng(_det_seed(f"165|{args.pass_kind}|r3_vs_r1"))
    b_idx = rng_pb.integers(0, len(p_diff), size=(10000, len(p_diff)))
    b_m = p_diff[b_idx].mean(axis=1)
    r3_vs_r1_passages = {
        "n_held_passages": int(len(p_diff)),
        "row3_wins_lower_loss": int((p_r3 < p_r1).sum()),
        "row1_wins_lower_loss": int((p_r1 < p_r3).sum()),
        "ties": int((p_r3 == p_r1).sum()),
        "row3_win_share": round(float((p_r3 < p_r1).mean()), 5),
        "passage_mean_diff_r3_minus_r1": round(float(p_diff.mean()), 5),
        "passage_diff_ci95": [round(float(np.quantile(b_m, 0.025)), 5), round(float(np.quantile(b_m, 0.975)), 5)],
    }
    print(f"  [ROW 3 vs ROW 1 PASSAGES] Row3 wins={r3_vs_r1_passages['row3_wins_lower_loss']}/{len(p_diff)} ({100*r3_vs_r1_passages['row3_win_share']:.1f}%) diff={r3_vs_r1_passages['passage_mean_diff_r3_minus_r1']:+.5f} {r3_vs_r1_passages['passage_diff_ci95']}", flush=True)

    # Carry avg_fit_45 into reading teacher's frame -> compute PCA of Row 3 on clean fit rows
    print(f"[ITEM165_A] Computing PCA of {r45_src} on clean fit rows for Rows 4 & 5...", flush=True)
    r3_fit_in_read = np.empty_like(avg_fit_45)
    for a in range(0, len(avg_fit_45), 32768):
        b = min(len(avg_fit_45), a + 32768)
        r3_fit_in_read[a:b] = _apply_map_np(avg_fit_45[a:b], m_read_45).astype(np.float16)
    del avg_fit_45
    mu_3, ev_3, V_3 = _chunked_pca(r3_fit_in_read, dev)

    # Rotate clean fit, fit-sample, and held-out Row 3 into Row 3's PCA basis
    C_tr_pca = np.empty_like(r3_fit_in_read)
    for a in range(0, len(r3_fit_in_read), 32768):
        b = min(len(r3_fit_in_read), a + 32768)
        C_tr_pca[a:b] = ((r3_fit_in_read[a:b].astype(np.float32) - mu_3) @ V_3).astype(np.float16)
    del r3_fit_in_read
    C_sm_pca = ((r3_sm_45 - mu_3) @ V_3).astype(np.float32)
    C_he_pca = ((r3_held_45 - mu_3) @ V_3).astype(np.float32)

    # 7) ROW 4 (squeeze by variance to k) & ROW 5 (fitted linear code + put-back with code noise 0.5)
    row4_results = {}
    row5_results = {}
    codecs_E = {}
    for k in CODEC_KS:
        V_k = V_3[:, :k]
        r4_he = mu_3 + C_he_pca[:, :k] @ V_k.T
        r4_sm = mu_3 + C_sm_pca[:, :k] @ V_k.T
        r4_he_loss, _ = _eval_nll_through_head(r4_he, held_y, W_t, b_t, dev)
        r4_sm_loss, _ = _eval_nll_through_head(r4_sm, sm_y, W_t, b_t, dev)
        row4_results[k] = {
            "k": k,
            "variance_kept": round(float(ev_3[:k].sum() / max(1e-12, ev_3.sum())), 5),
            "heldout_loss": round(r4_he_loss, 5),
            "fit_sample_loss": round(r4_sm_loss, 5),
            "fit_vs_heldout_gap": round(r4_he_loss - r4_sm_loss, 5),
        }
        print(f"  [ROW 4 k={k:4d}] held={r4_he_loss:.5f} fit={r4_sm_loss:.5f} var={row4_results[k]['variance_kept']:.4f}", flush=True)

        r5_res, E_k, Dm_k = _fit_and_eval_linear_codec(
            C_tr_pca, C_sm_pca, sm_y, C_he_pca, held_y, ev_3, V_3, mu_3, W_head, b_head,
            k=k, dev=dev, steps=args.codec_steps,
        )
        row5_results[k] = r5_res
        codecs_E[k] = E_k
        print(f"  [ROW 5 k={k:4d}] held={r5_res['heldout_loss']:.5f} fit={r5_res['fit_sample_loss']:.5f} gap={r5_res['fit_vs_heldout_gap']:+.5f} (vs R4: {r5_res['heldout_loss'] - r4_he_loss:+.5f}) noisy={r5_res['heldout_loss_by_eval_noise']}", flush=True)
        if k == 384:
            codec_p = args.work_dir / f"codec_{args.pass_kind}_k384.npz"
            np.savez(codec_p, E=E_k, Dm=Dm_k, V=V_3, mu_s=mu_3, evals=ev_3)

    del C_tr_pca
    gc.collect()

    # 8) ROW 6: Existing Item 153 targets (clause ends, 30/50/70/85%) vs Row 5 at exact same read points vs untrained floor
    row6_results = {}
    if args.item153_targets_npz and args.item153_targets_npz.exists() and args.pass_kind == "first":
        print("[ITEM165_A] Running Row 6 (Item 153 targets vs Row 5 vs untrained floor at exact clause ends)...", flush=True)
        t153 = np.load(args.item153_targets_npz, allow_pickle=True)
        pts_flat = t153["tr_pts_flat"].astype(np.int64)
        pts_off = t153["tr_pts_off"].astype(np.int64)
        assert len(pts_off) == n_pass + 1

        # Build exact (global_row, next_token_y, item153_pt_idx, is_held) for all clause ends with pt < L - 1
        fit_grows, fit_ys, fit_pidxs = [], [], []
        held_grows, held_ys, held_pidxs = [], [], []
        for pi in range(n_pass):
            a0, a1 = int(p_off[pi]), int(p_off[pi + 1])
            plen = a1 - a0
            p0, p1 = int(pts_off[pi]), int(pts_off[pi + 1])
            is_h = pi in held_pass_set
            for k_pt in range(p0, p1):
                loc_pt = int(pts_flat[k_pt])
                if loc_pt < 0 or loc_pt >= plen - 1:
                    continue
                gr = a0 + loc_pt
                yt = int(s_ids_flat[gr + 1])
                if is_h:
                    held_grows.append(gr); held_ys.append(yt); held_pidxs.append(k_pt)
                else:
                    fit_grows.append(gr); fit_ys.append(yt); fit_pidxs.append(k_pt)
        fit_grows_a = np.array(fit_grows, dtype=np.int64)
        held_grows_a = np.array(held_grows, dtype=np.int64)
        fit_ys_a = np.array(fit_ys, dtype=np.int32)
        held_ys_a = np.array(held_ys, dtype=np.int32)
        fit_pidxs_a = np.array(fit_pidxs, dtype=np.int64)
        held_pidxs_a = np.array(held_pidxs, dtype=np.int64)
        V_read = int(W_head.shape[0])

        # (a) Existing Item 153 targets: each depth + concatenated 4x256
        for d_tag in ("T1b_85_tr", "T1b_70_tr", "T1b_50_tr", "T1b_30_tr"):
            arr153 = t153[d_tag].astype(np.float32)
            row6_results[f"item153_{d_tag}"] = _fit_linear_output_table_row6(
                arr153[fit_pidxs_a], fit_ys_a, arr153[held_pidxs_a], held_ys_a, V_read, dev
            )
            print(f"  [ROW 6 {d_tag}] held={row6_results[f'item153_{d_tag}']['heldout_loss']:.5f} fit={row6_results[f'item153_{d_tag}']['fit_loss']:.5f}", flush=True)
        cat153_f = np.concatenate([t153[k][fit_pidxs_a].astype(np.float32) for k in ("T1b_30_tr", "T1b_50_tr", "T1b_70_tr", "T1b_85_tr")], axis=1)
        cat153_h = np.concatenate([t153[k][held_pidxs_a].astype(np.float32) for k in ("T1b_30_tr", "T1b_50_tr", "T1b_70_tr", "T1b_85_tr")], axis=1)
        row6_results["item153_T1b_all4_1024d"] = _fit_linear_output_table_row6(cat153_f, fit_ys_a, cat153_h, held_ys_a, V_read, dev)
        print(f"  [ROW 6 item153_all4] held={row6_results['item153_T1b_all4_1024d']['heldout_loss']:.5f} fit={row6_results['item153_T1b_all4_1024d']['fit_loss']:.5f}", flush=True)

        # (b) Row 5 codes at the exact same clause-end positions
        r3_fit_ce = _build_combined_for_rows(fit_grows_a, maps_45, invP_45, m_read_45)
        r3_held_ce = _build_combined_for_rows(held_grows_a, maps_45, invP_45, m_read_45)
        c_fit_ce = (r3_fit_ce - mu_3) @ V_3
        c_held_ce = (r3_held_ce - mu_3) @ V_3
        for k in CODEC_KS:
            z_f = c_fit_ce @ codecs_E[k]
            z_h = c_held_ce @ codecs_E[k]
            row6_results[f"row5_code_k{k}"] = _fit_linear_output_table_row6(z_f, fit_ys_a, z_h, held_ys_a, V_read, dev)
            print(f"  [ROW 6 row5_k{k}] held={row6_results[f'row5_code_k{k}']['heldout_loss']:.5f} fit={row6_results[f'row5_code_k{k}']['fit_loss']:.5f}", flush=True)

        # (c) Untrained-state floor: random-init Qwen3-0.6B final-norm state at the exact same clause-end positions + unigram floor
        print("  [ROW 6] Extracting untrained random-init Qwen3-0.6B states at exact clause ends...", flush=True)
        torch.manual_seed(SPLIT_SEED)
        cfg_u = AutoConfig.from_pretrained("Qwen/Qwen3-0.6B-Base")
        untrained_m = AutoModelForCausalLM.from_config(cfg_u).to(device=dev, dtype=torch.bfloat16)
        untrained_m.eval()
        u_cap = {}
        uhk = untrained_m.model.norm.register_forward_hook(lambda _m, _i, o: u_cap.__setitem__("h", (o[0] if isinstance(o, tuple) else o).detach()))
        d_u = int(cfg_u.hidden_size)
        u_fit = np.empty((len(fit_grows_a), d_u), dtype=np.float32)
        u_held = np.empty((len(held_grows_a), d_u), dtype=np.float32)
        f_ptr, h_ptr = 0, 0
        try:
            with torch.inference_mode():
                for pi in range(n_pass):
                    p0, p1 = int(pts_off[pi]), int(pts_off[pi + 1])
                    a0, a1 = int(p_off[pi]), int(p_off[pi + 1])
                    plen = a1 - a0
                    loc_pts = [int(pts_flat[k_pt]) for k_pt in range(p0, p1) if 0 <= int(pts_flat[k_pt]) < plen - 1]
                    if not loc_pts:
                        continue
                    inp = torch.tensor([s_ids_list[pi]], dtype=torch.long, device=dev)
                    u_cap.clear()
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        untrained_m.model(input_ids=inp, use_cache=False)
                    hs = u_cap["h"][0, torch.tensor(loc_pts, dtype=torch.long, device=dev), :].float().cpu().numpy()
                    if pi in held_pass_set:
                        u_held[h_ptr : h_ptr + len(loc_pts)] = hs
                        h_ptr += len(loc_pts)
                    else:
                        u_fit[f_ptr : f_ptr + len(loc_pts)] = hs
                        f_ptr += len(loc_pts)
                    del inp
        finally:
            uhk.remove()
            del untrained_m
            torch.cuda.empty_cache()
        assert f_ptr == len(fit_grows_a) and h_ptr == len(held_grows_a)
        row6_results["floor_untrained_qwen06b_state"] = _fit_linear_output_table_row6(u_fit, fit_ys_a, u_held, held_ys_a, V_read, dev)
        row6_results["floor_unigram_intercept_only"] = _fit_linear_output_table_row6(
            np.zeros((len(fit_ys_a), 0), dtype=np.float32), fit_ys_a,
            np.zeros((len(held_ys_a), 0), dtype=np.float32), held_ys_a, V_read, dev,
        )
        print(f"  [ROW 6 floors] untrained_state={row6_results['floor_untrained_qwen06b_state']['heldout_loss']:.5f} unigram={row6_results['floor_unigram_intercept_only']['heldout_loss']:.5f}", flush=True)

    # 9) ROW 7: Plain ensemble on exact-boundary shared-piece held-out positions, beside Row 1 and Row 3
    print("[ITEM165_A] Computing Row 7 (plain ensemble on shared pieces vs Row 1 & Row 3 on same positions)...", flush=True)
    p_full_list, p_shared_list = [], []
    per_teacher_r7 = {}
    for tkey, _thf in teachers:
        d7 = np.load(args.work_dir / f"row7_{args.pass_kind}_{tkey}.npz")
        pf = np.clip(d7["p_full"].astype(np.float64), 1e-12, 1.0)
        ps = np.clip(d7["p_shared"].astype(np.float64), 1e-12, 1.0)
        p_full_list.append(pf)
        p_shared_list.append(ps)
        per_teacher_r7[tkey] = {
            "full_vocab_nll_on_r7_positions": round(float(-np.log(pf).mean()), 5),
            "shared_vocab_renorm_nll_on_r7_positions": round(float(-np.log(ps).mean()), 5),
        }
    ens_full_nll = float(-np.log(np.mean(p_full_list, axis=0)).mean())
    ens_shared_nll = float(-np.log(np.mean(p_shared_list, axis=0)).mean())

    # Score Row 1 and Row 3 (primary) on the EXACT SAME r7_held_pos_idx positions (both full-vocab AND shared-vocab renormalized!)
    shared_read_t = torch.from_numpy(shared_vocab["_read"].astype(np.int64)).to(dev)
    def _eval_r7_same_pos(states_h: np.ndarray) -> tuple[float, float]:
        sub_s = states_h[r7_held_pos_idx]
        sub_y_full = held_y[r7_held_pos_idx]
        f_sum, s_sum = 0.0, 0.0
        with torch.no_grad():
            for a in range(0, len(sub_s), 512):
                b = min(len(sub_s), a + 512)
                h = torch.from_numpy(sub_s[a:b].astype(np.float32)).to(dev)
                lg = h @ W_t
                if b_t is not None:
                    lg = lg + b_t
                yf = torch.from_numpy(sub_y_full[a:b].astype(np.int64)).to(dev)
                f_sum += float(F.cross_entropy(lg, yf, reduction="sum").item())
                lg_sh = lg[:, shared_read_t]
                ys = torch.from_numpy(r7_y_shared[a:b].astype(np.int64)).to(dev)
                s_sum += float(F.cross_entropy(lg_sh, ys, reduction="sum").item())
                del h, lg, yf, lg_sh, ys
        return round(f_sum / float(len(sub_s)), 5), round(s_sum / float(len(sub_s)), 5)

    r1_r7_full, r1_r7_shared = _eval_r7_same_pos(r1_held_states)
    r3_r7_full, r3_r7_shared = _eval_r7_same_pos(r3_held_45)
    row7_res = {
        "n_shared_vocab_pieces": n_shared_pieces,
        "n_exact_boundary_shared_positions": int(len(r7_held_pos_idx)),
        "share_of_heldout_positions": round(len(r7_held_pos_idx) / float(len(held_rows)), 5),
        "plain_ensemble_full_vocab_nll": round(ens_full_nll, 5),
        "row1_same_positions_full_vocab_nll": r1_r7_full,
        "row3_same_positions_full_vocab_nll": r3_r7_full,
        "plain_ensemble_shared_renorm_nll": round(ens_shared_nll, 5),
        "row1_same_positions_shared_renorm_nll": r1_r7_shared,
        "row3_same_positions_shared_renorm_nll": r3_r7_shared,
        "per_teacher_same_positions": per_teacher_r7,
    }
    print(f"  [ROW 7] full_vocab: ens={ens_full_nll:.5f} vs R1={r1_r7_full:.5f} vs R3={r3_r7_full:.5f} | shared_renorm: ens={ens_shared_nll:.5f} vs R1={r1_r7_shared:.5f} vs R3={r3_r7_shared:.5f}", flush=True)

    # 10) Locked readings
    r6_153_ref = row6_results["item153_T1b_85_tr"]["heldout_loss"] if "item153_T1b_85_tr" in row6_results else 0.0
    r6_r5_ref = row6_results["row5_code_k384"]["heldout_loss"] if "row5_code_k384" in row6_results else 0.0
    r6_fl_ref = row6_results["floor_untrained_qwen06b_state"]["heldout_loss"] if "floor_untrained_qwen06b_state" in row6_results else 0.0
    readings = classify_stageA_readings(
        args.pass_kind,
        row1_loss=round(row1_loss, 5),
        row3_primary_loss=round(primary_r3_loss, 5),
        row4_by_k={k: row4_results[k]["heldout_loss"] for k in CODEC_KS},
        row5_by_k=row5_results,
        row6_153_loss=r6_153_ref,
        row6_row5_loss=r6_r5_ref,
        row6_floor_loss=r6_fl_ref,
    )

    rep = {
        "status": "COMPLETE",
        "exploratory_only": True,
        "item": f"Item 165: Shape Capture v2 — Stage A ({args.pass_kind} pass, base models only, bf16 CUDA)",
        "pass_kind": args.pass_kind,
        "precision_comparison_note": "All teachers in Item 165 ran in bfloat16 CUDA; the author's mouse project used 4-bit MLX teachers.",
        "machine_gpu": gpu_name,
        "machine_gpu_vram_gb": gpu_mem_gb,
        "corpus": {
            "segs_json_name": args.segs_json.name,
            "segs_json_sha256": _sha256_file(args.segs_json),
            "n_passages": n_pass,
            "n_fit_passages": int(len(fit_pass_idx)),
            "n_held_passages": int(len(held_pass_idx)),
            "split_seed": SPLIT_SEED,
            "split_sha256": split_sha,
            "total_student_tokens": n_tot_rows,
            "n_held_next_token_pairs": int(len(held_rows)),
            "n_clean_fit_rows": int(len(clean_fit_rows)),
        },
        "reading_teacher": {"key": read_key, "hf_id": read_hf, "d_model": d_read, "vocab_size": int(W_head.shape[0])},
        "teachers_extract_alignment_and_storage": extract_meta,
        "oversized_state_caps_5x_median": oversized_stats,
        "rows": {
            "row1_reading_teacher_whole": {
                "heldout_loss": round(row1_loss, 5),
                "heldout_loss_uncapped_check": round(row1_uncapped_loss, 5),
                "fit_sample_loss": round(row1_fit_loss, 5),
            },
            "row1p_gemma_orth_quarter_shrink": row1p_res,
            "row2_reading_teacher_pca256": {
                "heldout_loss": round(row2_loss, 5),
                "fit_sample_loss": round(row2_fit_loss, 5),
                "fit_vs_heldout_gap": round(row2_loss - row2_fit_loss, 5),
            },
            "row3_combined_plain_equal_weight": {
                "heldout_loss": round(row3a_loss, 5),
                "fit_sample_loss": round(row3a_fit_loss, 5),
                "fit_vs_heldout_gap": round(row3a_loss - row3a_fit_loss, 5),
            },
            "row3b_combined_coverage_normalized": row3b_res,
            "row3_vs_row1_per_passage_wins": r3_vs_r1_passages,
            "rows_4_and_5_source": r45_src,
            "row4_combined_squeeze_by_variance": {str(k): row4_results[k] for k in CODEC_KS},
            "row5_combined_fitted_linear_code_noise0p5": {str(k): row5_results[k] for k in CODEC_KS},
            "row6_item153_vs_row5_vs_floor_clause_ends": row6_results,
            "row7_plain_ensemble_shared_pieces": row7_res,
        },
        "locked_readings": readings,
        "script_sha256": _sha256_file(Path(__file__).resolve()),
        "elapsed_sec": round(time.time() - t_all, 1),
    }

    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
        print(f"[ITEM165_A] WROTE {args.out_json} sha256={_sha256_file(args.out_json)[:12]}", flush=True)
    print(f"[ITEM165_A] ALL_DONE_OK elapsed={rep['elapsed_sec']}s | R1='{readings['reading1_combined_vs_one_teacher']['locked_reading']}' | R2='{readings['reading2_fitted_code_vs_squeeze']['locked_reading']}' | R3='{readings['reading3_old_capture_vs_floor_and_row5']['locked_reading']}'", flush=True)


if __name__ == "__main__":
    main()
