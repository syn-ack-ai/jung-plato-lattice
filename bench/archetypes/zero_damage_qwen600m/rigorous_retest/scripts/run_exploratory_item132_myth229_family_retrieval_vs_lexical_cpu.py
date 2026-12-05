#!/usr/bin/env python3
"""Item 132 (EXPLORATORY; CPU first; no training; no paper/ edits):
Disguised retellings (myth229, 975 verified stories, 199 families: 100 myth / 99 mech):
Leave-one-retelling-out (LORO) family retrieval against a declared lexical baseline family
(Item 130e rule), separately inside myths, inside mechanisms, and pooled.

Sub-items implemented:
  132a: Pre-registered BEFORE scoring; records SHA-256 of script, myth229_raw.jsonl,
        myth229_verified.jsonl, myth229_meta.json, targets_myth229.npz, all 7 model state
        files, neutral-PCA reference files, and all 7 models' embed_tokens tensors.
  132b: Parity gate: reproduces committed pooled C5 centered top-1 over 199 families
        (beats 1-3: 0.4062 / 0.3672 / 0.3149 in myth229_meta.json); HALTS if any differs > 0.001.
  132c: LORO family retrieval inside myth half (100 fams, 484 stories), mechanism half
        (99 fams, 491 stories), and pooled (199 fams, 975 stories).
        Primary story vector = mean of 4 beats; per-beat (beats 0..3) is secondary.
  132d: Spaces at 30% depth: C5, each of 5 teachers alone (gemma4_e4b, qwen35_9b,
        llama31_8b, mistral7b, inkling2_mini), and 2 blind targets (phi4_mini, olmo3_7b),
        evaluated in native hidden space (primary for single models), neutral-256 PCA
        (secondary), whole-story token mean (secondary), and C5 in-domain PCA sweep (secondary).
  132e: Declared lexical baseline family (Item 130e rule; 16 members):
        - word_tfidf_full (word TF-IDF full vocabulary, centered)
        - word_tfidf_pca_w{8,16,32,64,128,256} (in-domain PCA on evaluated corpus)
        - char_3_5_tfidf_full (character 3-5-gram TF-IDF, centered)
        - char_wb_3_5_tfidf_full (word-boundary character 3-5-gram TF-IDF, centered)
        - mean_static_input_emb_<model> for all 7 models (pure-CPU safetensors lookup,
          exact offline tokenizers, add_special_tokens=False)
        Same LORO retrieval pipeline for every space. Verdict taken against strongest lexical member.
  132f: Top-1 and Top-5 with family-level cluster bootstrap (1,000 resamples, paired by family),
        paired difference model minus strongest lexical, winner's-curse sup-lexical sensitivity,
        and 1,000-permutation shuffled-family null.
  132g: Pre-registered verdicts (beyond words per half; privileged myth vs mech with sign or
        "no difference shown"; ceiling-limited if strongest lexical top-1 > 0.95).
  132h: Difficulty match: if |strongest_lex_myth - strongest_lex_mech| > 0.10, run blind seeded
        family matching (equal family counts, lexical-only, zero peeking at neural models) until
        the two halves agree within 0.02, and report full 132g on the matched subset.
  132i: Depth extension protocol (15 / 50 / 70 / 85 / 90%) registered here; refuses to score
        any depth whose state files do not exist.
  132j: Writes exploratory_item132_myth229_family_retrieval_vs_lexical_report.json with
        dynamically generated plain-language findings reporting both passes and failures.

Privacy firewall: ZERO story text is written to JSON, stdout, or logs.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import struct
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy import sparse

REPO_ROOT = Path(__file__).resolve().parents[5]
PLATO_LOCAL = REPO_ROOT.parent / "bench/archetypes/fluent/plato"
PLATO_REPO = REPO_ROOT / "bench/archetypes/fluent/plato"
OUT_DIR = REPO_ROOT / "bench/archetypes/zero_damage_qwen600m/rigorous_retest/v4_reasoning_unlock"
DEFAULT_OUT_JSON = OUT_DIR / "exploratory_item132_myth229_family_retrieval_vs_lexical_report.json"

CONSENSUS_MODELS = ("gemma4_e4b", "qwen35_9b", "llama31_8b", "mistral7b", "inkling2_mini")
BLIND_MODELS = ("phi4_mini", "olmo3_7b")
ALL_MODELS = CONSENSUS_MODELS + BLIND_MODELS

PCA_WIDTHS = (8, 16, 32, 64, 128, 256)
N_BOOT = 1000
N_PERM = 1000
SEED_BOOT = 13201
SEED_PERM = 13202
SEED_MATCH = 13208
PARITY_TOL = 0.001
CEILING_THRESH = 0.95
DIFF_MATCH_TRIGGER = 0.10
DIFF_MATCH_TARGET = 0.02
REGISTERED_DEPTHS = (15, 30, 50, 70, 85, 90)

WORD_RE = re.compile(r"(?u)\b\w\w+\b")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# ---------------------------------------------------------------------------
# Pure-CPU safetensors embed_tokens loader (zero GPU allocation, zero full load)
# ---------------------------------------------------------------------------

def _resolve_model_embed_specs() -> Dict[str, Dict[str, Any]]:
    home = Path.home()
    hub = home / ".cache/huggingface/hub"

    def latest_snap(repo_dir: str) -> Path:
        snaps = sorted((hub / repo_dir / "snapshots").glob("*"))
        if not snaps:
            raise FileNotFoundError(f"No snapshot found under {hub / repo_dir}")
        return snaps[-1]

    return {
        "gemma4_e4b": {
            "dir": latest_snap("models--mlx-community--gemma-4-E4B-it-bf16"),
            "sf": "model-00001-of-00004.safetensors",
            "weight": "language_model.model.embed_tokens.weight",
            "scales": None,
            "biases": None,
            "bits": None,
            "group_size": None,
        },
        "qwen35_9b": {
            "dir": home / ".lmstudio/models/lmstudio-community/Qwen3.5-9B-MLX-8bit",
            "sf": "model-00001-of-00002.safetensors",
            "weight": "language_model.model.embed_tokens.weight",
            "scales": "language_model.model.embed_tokens.scales",
            "biases": "language_model.model.embed_tokens.biases",
            "bits": 8,
            "group_size": 64,
        },
        "llama31_8b": {
            "dir": latest_snap("models--mlx-community--Meta-Llama-3.1-8B-Instruct-4bit"),
            "sf": "model.safetensors",
            "weight": "model.embed_tokens.weight",
            "scales": "model.embed_tokens.scales",
            "biases": "model.embed_tokens.biases",
            "bits": 4,
            "group_size": 64,
        },
        "mistral7b": {
            "dir": latest_snap("models--mlx-community--Mistral-7B-Instruct-v0.3-4bit"),
            "sf": "model.safetensors",
            "weight": "model.embed_tokens.weight",
            "scales": "model.embed_tokens.scales",
            "biases": "model.embed_tokens.biases",
            "bits": 4,
            "group_size": 64,
        },
        "inkling2_mini": {
            "dir": latest_snap("models--mlx-community--Inkling-2-Mini-4bit"),
            "sf": "model-00001-of-00004.safetensors",
            "weight": "model.language_model.embed_tokens.weight",
            "scales": "model.language_model.embed_tokens.scales",
            "biases": "model.language_model.embed_tokens.biases",
            "bits": 4,
            "group_size": 64,
        },
        "phi4_mini": {
            "dir": latest_snap("models--mlx-community--Phi-4-mini-instruct-4bit"),
            "sf": "model.safetensors",
            "weight": "model.embed_tokens.weight",
            "scales": "model.embed_tokens.scales",
            "biases": "model.embed_tokens.biases",
            "bits": 4,
            "group_size": 64,
        },
        "olmo3_7b": {
            "dir": latest_snap("models--mlx-community--Olmo-3-7B-Instruct-4bit"),
            "sf": "model.safetensors",
            "weight": "model.embed_tokens.weight",
            "scales": "model.embed_tokens.scales",
            "biases": "model.embed_tokens.biases",
            "bits": 4,
            "group_size": 64,
        },
    }


def sha256_embed_tokens_tensor(spec: Dict[str, Any]) -> str:
    sf = spec["dir"] / spec["sf"]
    keys = [spec["weight"]]
    if spec["scales"] is not None:
        keys.extend([spec["scales"], spec["biases"]])
    h = hashlib.sha256()
    with open(sf, "rb") as f:
        hdr_len = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(hdr_len))
        base = 8 + hdr_len
        for k in keys:
            o0, o1 = hdr[k]["data_offsets"]
            h.update(f"{k}:{hdr[k]['dtype']}:{hdr[k]['shape']}:".encode("utf-8"))
            f.seek(base + o0)
            rem = o1 - o0
            while rem > 0:
                chunk = f.read(min(1 << 22, rem))
                h.update(chunk)
                rem -= len(chunk)
    return h.hexdigest()


def _read_safetensor_rows(sf_path: Path, key: str, row_indices: Sequence[int]) -> np.ndarray:
    with open(sf_path, "rb") as f:
        hdr_len = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(hdr_len))
        meta = hdr[key]
        dtype = meta["dtype"]
        shape = meta["shape"]
        off0 = meta["data_offsets"][0]
        base = 8 + hdr_len + off0
        assert len(shape) == 2, f"expected 2D tensor for {key}, got {shape}"
        cols = int(shape[1])
        itemsize = {"F32": 4, "F16": 2, "BF16": 2, "U32": 4}[dtype]
        row_bytes = cols * itemsize
        out = np.empty((len(row_indices), cols), dtype=np.uint32 if dtype == "U32" else np.float32)
        for out_i, r in enumerate(row_indices):
            f.seek(base + int(r) * row_bytes)
            buf = f.read(row_bytes)
            if dtype == "F32":
                out[out_i] = np.frombuffer(buf, dtype=np.float32)
            elif dtype == "F16":
                out[out_i] = np.frombuffer(buf, dtype=np.float16).astype(np.float32)
            elif dtype == "BF16":
                u16 = np.frombuffer(buf, dtype=np.uint16).astype(np.uint32) << 16
                out[out_i] = u16.view(np.float32)
            elif dtype == "U32":
                out[out_i] = np.frombuffer(buf, dtype=np.uint32)
        return out


def _dequant_mlx_affine(
    w_u32: np.ndarray, scales_f32: np.ndarray, biases_f32: np.ndarray, bits: int, group_size: int
) -> np.ndarray:
    mask = (1 << bits) - 1
    shifts = np.arange(0, 32, bits, dtype=np.uint32)
    q = ((w_u32[:, :, None] >> shifts[None, None, :]) & mask).reshape(w_u32.shape[0], -1).astype(np.float32)
    D = q.shape[1]
    G = D // group_size
    assert scales_f32.shape == (w_u32.shape[0], G)
    return (q.reshape(w_u32.shape[0], G, group_size) * scales_f32[:, :, None] + biases_f32[:, :, None]).reshape(
        w_u32.shape[0], D
    )


def compute_mean_static_input_embeddings(
    model_key: str,
    spec: Dict[str, Any],
    texts: Sequence[str],
    segs_list: Optional[Sequence[Sequence[str]]] = None,
) -> Tuple[np.ndarray, Optional[np.ndarray], Dict[str, Any]]:
    """Compute mean static input embeddings over content tokens (add_special_tokens=False)
    for full stories (N, D) and optionally cumulative beat prefixes (N, 4, D)."""
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(str(spec["dir"]), local_files_only=True)
    story_tok_ids: List[List[int]] = []
    prefix_tok_ids: List[List[List[int]]] = []
    uniq_set = set()

    for i, txt in enumerate(texts):
        ids = tok.encode(txt, add_special_tokens=False)
        if not ids:
            ids = tok.encode(txt, add_special_tokens=True)
        story_tok_ids.append(ids)
        uniq_set.update(ids)
        if segs_list is not None:
            per_b = []
            for j in range(4):
                pref = "".join(segs_list[i][: j + 1])
                pids = tok.encode(pref, add_special_tokens=False)
                if not pids:
                    pids = ids
                per_b.append(pids)
                uniq_set.update(pids)
            prefix_tok_ids.append(per_b)

    uniq_ids = sorted(uniq_set)
    id_to_row = {tid: idx for idx, tid in enumerate(uniq_ids)}
    sf_path = spec["dir"] / spec["sf"]
    w_raw = _read_safetensor_rows(sf_path, spec["weight"], uniq_ids)
    if spec["scales"] is not None:
        sc = _read_safetensor_rows(sf_path, spec["scales"], uniq_ids)
        bi = _read_safetensor_rows(sf_path, spec["biases"], uniq_ids)
        emb_table = _dequant_mlx_affine(w_raw, sc, bi, int(spec["bits"]), int(spec["group_size"])).astype(np.float64)
    else:
        emb_table = w_raw.astype(np.float64)

    N = len(texts)
    D = emb_table.shape[1]
    X_story = np.empty((N, D), dtype=np.float64)
    for i, ids in enumerate(story_tok_ids):
        rows = [id_to_row[t] for t in ids]
        X_story[i] = emb_table[rows].mean(axis=0)

    X_beats = None
    if segs_list is not None:
        X_beats = np.empty((N, 4, D), dtype=np.float64)
        for i in range(N):
            for j in range(4):
                rows = [id_to_row[t] for t in prefix_tok_ids[i][j]]
                X_beats[i, j] = emb_table[rows].mean(axis=0)

    meta = {
        "model_key": model_key,
        "embed_dim": int(D),
        "n_unique_tokens_used": int(len(uniq_ids)),
        "mean_story_tokens": round(float(np.mean([len(x) for x in story_tok_ids])), 2),
        "tokenizer_class": type(tok).__name__,
    }
    return X_story, X_beats, meta


# ---------------------------------------------------------------------------
# Pure Python + scipy.sparse TF-IDF (exact sklearn TfidfVectorizer defaults)
# ---------------------------------------------------------------------------

def _iter_word_tokens(text: str) -> List[str]:
    return WORD_RE.findall(text.lower())


def _iter_char_ngrams(text: str, n_min: int = 3, n_max: int = 5) -> List[str]:
    s = text.lower()
    L = len(s)
    out: List[str] = []
    for n in range(n_min, n_max + 1):
        if L >= n:
            for i in range(L - n + 1):
                out.append(s[i : i + n])
    return out


def _iter_char_wb_ngrams(text: str, n_min: int = 3, n_max: int = 5) -> List[str]:
    # Exact match to sklearn's analyzer='char_wb' whitespace-bounded token padding
    out: List[str] = []
    for w in text.lower().split():
        s = " " + w + " "
        L = len(s)
        for n in range(n_min, n_max + 1):
            if L >= n:
                for i in range(L - n + 1):
                    out.append(s[i : i + n])
    return out


def build_tfidf_csr(texts: Sequence[str], analyzer: str) -> Tuple[sparse.csr_matrix, int]:
    """Exact sklearn TfidfVectorizer(smooth_idf=True, norm='l2', sublinear_tf=False) on texts."""
    N = len(texts)
    vocab: Dict[str, int] = {}
    df = Counter()
    row_counters: List[Counter] = []

    if analyzer == "word":
        tok_fn = _iter_word_tokens
    elif analyzer == "char_3_5":
        tok_fn = lambda t: _iter_char_ngrams(t, 3, 5)
    elif analyzer == "char_wb_3_5":
        tok_fn = lambda t: _iter_char_wb_ngrams(t, 3, 5)
    else:
        raise ValueError(f"Unknown analyzer: {analyzer}")

    for txt in texts:
        c = Counter(tok_fn(txt))
        row_counters.append(c)
        for term in c:
            if term not in vocab:
                vocab[term] = len(vocab)
            df[term] += 1

    V = len(vocab)
    idf = np.empty(V, dtype=np.float64)
    for term, col in vocab.items():
        idf[col] = math.log((1.0 + N) / (1.0 + df[term])) + 1.0

    indptr = [0]
    indices: List[int] = []
    data: List[float] = []
    for c in row_counters:
        cols = []
        vals = []
        sq_sum = 0.0
        for term, tf in c.items():
            col = vocab[term]
            val = float(tf) * idf[col]
            cols.append(col)
            vals.append(val)
            sq_sum += val * val
        inv_norm = 1.0 / math.sqrt(sq_sum) if sq_sum > 1e-24 else 0.0
        for col, val in zip(cols, vals):
            indices.append(col)
            data.append(val * inv_norm)
        indptr.append(len(indices))

    mat = sparse.csr_matrix(
        (np.asarray(data, dtype=np.float64), np.asarray(indices, dtype=np.int32), np.asarray(indptr, dtype=np.int32)),
        shape=(N, V),
        dtype=np.float64,
    )
    return mat, V


# ---------------------------------------------------------------------------
# Exact Gram-matrix centered LORO family retrieval + in-domain PCA
# ---------------------------------------------------------------------------

def centered_gram_from_matrix(X: Any, center: bool = True) -> np.ndarray:
    """Compute exact (N, N) Gram matrix G = X_c @ X_c.T for dense or sparse CSR X."""
    if sparse.issparse(X):
        G = (X @ X.T).toarray().astype(np.float64)
    else:
        Xd = np.asarray(X, dtype=np.float64)
        G = Xd @ Xd.T
    if center:
        row_mean = G.mean(axis=1, keepdims=True)
        col_mean = G.mean(axis=0, keepdims=True)
        tot_mean = float(G.mean())
        G = G - row_mean - col_mean + tot_mean
    # Symmetrize against tiny float drift
    return 0.5 * (G + G.T)


def gram_pca_projections(G_centered: np.ndarray, widths: Sequence[int]) -> Dict[int, np.ndarray]:
    """Exact in-domain PCA coordinates Z_w (N, w) from centered Gram matrix G = X_c @ X_c.T.
    Satisfies Z_w @ Z_w.T == X_c @ V_w @ V_w.T @ X_c.T exactly."""
    N = G_centered.shape[0]
    evals, evecs = np.linalg.eigh(G_centered)
    order = np.argsort(evals)[::-1]
    evals = np.maximum(0.0, evals[order])
    evecs = evecs[:, order]
    sqrt_ev = np.sqrt(evals)
    out: Dict[int, np.ndarray] = {}
    for w in widths:
        w_eff = min(int(w), N - 1)
        out[int(w)] = evecs[:, :w_eff] * sqrt_ev[:w_eff][None, :]
    return out


def eval_loro_from_gram(G: np.ndarray, fam_codes: np.ndarray, F: int) -> Dict[str, Any]:
    """Exact tie-safe LORO family retrieval from a (centered or raw) Gram matrix G (N, N).
    Algebraically identical to myth_proto229._eval_cross_setting_retrieval.
    fam_codes: int array of shape (N,) with values in 0..F-1, every family size >= 2.
    """
    N = G.shape[0]
    counts = np.bincount(fam_codes, minlength=F).astype(np.float64)
    assert np.all(counts >= 2.0), "Every family must have >= 2 stories for LORO retrieval"

    # Indicator matrix M: (N, F), M[i, c] = 1 iff fam_codes[i] == c
    # S_sum[i, c] = sum_{m in c} G[i, m]
    S_sum = np.zeros((N, F), dtype=np.float64)
    for c in range(F):
        idx = np.flatnonzero(fam_codes == c)
        S_sum[:, c] = G[:, idx].sum(axis=1)

    # Family prototype squared norms: ||p_full[c]||^2 = (1/n_c^2) * sum_{m,m' in c} G[m, m']
    fam_sum_sq = np.zeros(F, dtype=np.float64)
    for c in range(F):
        idx = np.flatnonzero(fam_codes == c)
        fam_sum_sq[c] = float(S_sum[idx, c].sum())
    proto_norm = np.sqrt(np.maximum(0.0, fam_sum_sq)) / counts  # (F,)

    # Story norms: ||x_i|| = sqrt(max(0, G[i, i]))
    diag_g = np.diag(G)
    x_norm = np.sqrt(np.maximum(0.0, diag_g))  # (N,)

    # Cosine sims to full prototypes: sims[i, c] = (S_sum[i, c] / counts[c]) / (x_norm[i] * proto_norm[c])
    denom = x_norm[:, None] * proto_norm[None, :]
    mean_dot = S_sum / counts[None, :]
    sims = np.where(denom > 1e-12, mean_dot / np.maximum(1e-12, denom), 0.0)

    # Exact LORO own-family cosine similarity:
    # sum_{m in c_i, m != i} G[i, m] = S_sum[i, c_i] - G[i, i]
    own_sum_dot = S_sum[np.arange(N), fam_codes]
    own_n = counts[fam_codes]
    lo_dot = (own_sum_dot - diag_g) / (own_n - 1.0)
    # ||sum_{m != i} x_m||^2 = fam_sum_sq[c_i] - 2 * own_sum_dot[i] + G[i, i]
    lo_sq = fam_sum_sq[fam_codes] - 2.0 * own_sum_dot + diag_g
    lo_norm = np.sqrt(np.maximum(0.0, lo_sq)) / (own_n - 1.0)
    lo_denom = x_norm * lo_norm
    same_cos = np.where(lo_denom > 1e-12, lo_dot / np.maximum(1e-12, lo_denom), 0.0)

    # Replace own-family column with exact LORO same_cos
    sims[np.arange(N), fam_codes] = same_cos

    # Exact tie-safe fractional Top-1 and Top-5 credit (matching myth_proto229.py tolerance 1e-12)
    diff_mat = sims - same_cos[:, None]
    strictly_better = np.sum(diff_mat > 1e-12, axis=1)
    ties = np.sum(np.abs(diff_mat) <= 1e-12, axis=1)  # >= 1 (includes own family)

    top1_vec = np.where(strictly_better == 0, 1.0 / ties, 0.0)
    top5_vec = np.where(strictly_better < 5, np.minimum(1.0, (5.0 - strictly_better) / ties), 0.0)
    diff_cos_vec = (sims.sum(axis=1) - same_cos) / max(1, F - 1)

    return {
        "top1": float(top1_vec.mean()),
        "top5": float(top5_vec.mean()),
        "same_fam_cos": float(same_cos.mean()),
        "diff_fam_cos": float(diff_cos_vec.mean()),
        "gap": float(same_cos.mean() - diff_cos_vec.mean()),
        "top1_vec": top1_vec,
        "top5_vec": top5_vec,
        "n_stories": int(N),
        "n_fams": int(F),
    }


def eval_loro_explicit_reference(X: np.ndarray, fam_ids: Sequence[str], center: bool = True) -> Dict[str, float]:
    """Direct literal reference copy of myth_proto229._eval_cross_setting_retrieval for unit-test parity."""
    a = np.asarray(X, dtype=np.float64)
    if center:
        a = a - a.mean(axis=0, keepdims=True)
    N, D = a.shape
    fam_arr = np.asarray(fam_ids)
    uniq_fams = sorted(set(fam_ids))
    fam_to_col = {f: c for c, f in enumerate(uniq_fams)}
    F = len(uniq_fams)
    b_loro = np.zeros_like(a)
    full_protos = np.zeros((F, D), dtype=np.float64)
    for c, f in enumerate(uniq_fams):
        idxs = np.flatnonzero(fam_arr == f)
        sub = a[idxs]
        tot = sub.sum(axis=0)
        p_full = tot / float(len(idxs))
        nrm = np.linalg.norm(p_full)
        full_protos[c] = p_full / nrm if nrm > 1e-12 else 0.0
        for lp, gi in enumerate(idxs):
            b_loro[gi] = (tot - sub[lp]) / float(max(1, len(idxs) - 1))
    an_n = np.linalg.norm(a, axis=1, keepdims=True)
    bn_n = np.linalg.norm(b_loro, axis=1, keepdims=True)
    an = np.where(an_n > 1e-12, a / np.maximum(1e-12, an_n), 0.0)
    bn = np.where(bn_n > 1e-12, b_loro / np.maximum(1e-12, bn_n), 0.0)
    sims = an @ full_protos.T
    same_cos = np.sum(an * bn, axis=1)
    top1_c, top5_c = [], []
    for i in range(N):
        c_own = fam_to_col[fam_ids[i]]
        row = sims[i].copy()
        row[c_own] = same_cos[i]
        sb = int(np.sum(row > same_cos[i] + 1e-12))
        ti = int(np.sum(np.abs(row - same_cos[i]) <= 1e-12))
        top1_c.append(1.0 / ti if sb == 0 else 0.0)
        top5_c.append(min(1.0, (5 - sb) / float(ti)) if sb < 5 else 0.0)
    return {
        "top1": float(np.mean(top1_c)),
        "top5": float(np.mean(top5_c)),
        "same_fam_cos": float(same_cos.mean()),
    }


# ---------------------------------------------------------------------------
# Family-level cluster bootstrap & shuffled-family null (132f)
# ---------------------------------------------------------------------------

def make_family_bootstrap_draws(F: int, n_boot: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.integers(0, F, size=(n_boot, F), dtype=np.int32)


def cluster_bootstrap_scores(
    credit_vec: np.ndarray, fam_codes: np.ndarray, F: int, boot_draws: np.ndarray
) -> np.ndarray:
    """Exact story-weighted family-level cluster bootstrap across pre-drawn (n_boot, F) family indices."""
    fam_sums = np.bincount(fam_codes, weights=credit_vec, minlength=F).astype(np.float64)
    fam_cnts = np.bincount(fam_codes, minlength=F).astype(np.float64)
    num = fam_sums[boot_draws].sum(axis=1)
    den = fam_cnts[boot_draws].sum(axis=1)
    return num / den


def shuffled_family_null(
    G: np.ndarray, fam_codes: np.ndarray, F: int, obs_top1: float, obs_top5: float, n_perm: int, seed: int
) -> Dict[str, Any]:
    """Exact shuffled-family permutation null preserving exact family sizes n_f."""
    rng = np.random.default_rng(seed)
    N = len(fam_codes)
    counts = np.bincount(fam_codes, minlength=F).astype(np.float64)
    diag_g = np.diag(G)
    x_norm = np.sqrt(np.maximum(0.0, diag_g))
    t1_null = np.empty(n_perm, dtype=np.float64)
    t5_null = np.empty(n_perm, dtype=np.float64)

    for p in range(n_perm):
        perm_codes = rng.permutation(fam_codes)
        # Fast matrix-multiply indicator M_perm (N, F)
        M = np.zeros((N, F), dtype=np.float64)
        M[np.arange(N), perm_codes] = 1.0
        S_sum = G @ M  # (N, F)
        fam_sum_sq = np.einsum("ij,ij->j", M, S_sum)  # (F,)
        proto_norm = np.sqrt(np.maximum(0.0, fam_sum_sq)) / counts
        denom = x_norm[:, None] * proto_norm[None, :]
        sims = np.where(denom > 1e-12, (S_sum / counts[None, :]) / np.maximum(1e-12, denom), 0.0)

        own_sum_dot = S_sum[np.arange(N), perm_codes]
        own_n = counts[perm_codes]
        lo_dot = (own_sum_dot - diag_g) / (own_n - 1.0)
        lo_sq = fam_sum_sq[perm_codes] - 2.0 * own_sum_dot + diag_g
        lo_norm = np.sqrt(np.maximum(0.0, lo_sq)) / (own_n - 1.0)
        lo_denom = x_norm * lo_norm
        same_cos = np.where(lo_denom > 1e-12, lo_dot / np.maximum(1e-12, lo_denom), 0.0)
        sims[np.arange(N), perm_codes] = same_cos

        diff_mat = sims - same_cos[:, None]
        sb = np.sum(diff_mat > 1e-12, axis=1)
        ti = np.sum(np.abs(diff_mat) <= 1e-12, axis=1)
        t1_null[p] = float(np.mean(np.where(sb == 0, 1.0 / ti, 0.0)))
        t5_null[p] = float(np.mean(np.where(sb < 5, np.minimum(1.0, (5.0 - sb) / ti), 0.0)))

    return {
        "n_perm": int(n_perm),
        "top1_null_mean": round(float(t1_null.mean()), 6),
        "top1_null_sd": round(float(t1_null.std(ddof=1)), 6),
        "top1_null_q95": round(float(np.percentile(t1_null, 95.0)), 6),
        "top1_emp_p": round(float((1 + np.sum(t1_null >= obs_top1 - 1e-12)) / (n_perm + 1)), 6),
        "top5_null_mean": round(float(t5_null.mean()), 6),
        "top5_null_sd": round(float(t5_null.std(ddof=1)), 6),
        "top5_null_q95": round(float(np.percentile(t5_null, 95.0)), 6),
        "top5_emp_p": round(float((1 + np.sum(t5_null >= obs_top5 - 1e-12)) / (n_perm + 1)), 6),
    }


def ci95(arr: np.ndarray) -> List[float]:
    return [round(float(np.percentile(arr, 2.5)), 6), round(float(np.percentile(arr, 97.5)), 6)]


# ---------------------------------------------------------------------------
# Neutral-frame 256-d PCA loader (matches myth_proto229._fit_frozen_c5_frame)
# ---------------------------------------------------------------------------

def fit_neutral_pca_256(plato_dir: Path) -> Dict[str, Tuple[np.ndarray, np.ndarray, float]]:
    """Refit exact neutral-passage 256-d PCA per model from passages.jsonl + raw_<model>.npz."""
    sys.path.insert(0, str(REPO_ROOT / "bench/archetypes"))
    from fluent import plato_data

    tk = plato_data.load_bpe8k()
    bpe_enc = lambda s: tk.encode(s).ids
    with open(plato_dir / "passages.jsonl") as f:
        train_rows = [json.loads(l) for l in f]

    raw = {}
    for k in ALL_MODELS:
        with np.load(plato_dir / f"raw_{k}.npz", allow_pickle=False) as d:
            raw[k] = {"tr_pts": d["tr_pts"], "tr_ok": d["tr_ok"], "tr_cnt": d["tr_cnt"]}

    tr_keep_masks = {k: [] for k in ALL_MODELS}
    for r_i, r in enumerate(train_rows):
        n_seg = len(r["segs"])
        b_ids, b_pts = plato_data.boundary_token_indices(bpe_enc, r["segs"])
        ok = (
            2 <= len(b_ids) <= 512
            and len(b_pts) == n_seg
            and all(bool(raw[k]["tr_ok"][r_i]) and int(raw[k]["tr_cnt"][r_i]) == n_seg for k in ALL_MODELS)
        )
        for k in ALL_MODELS:
            tr_keep_masks[k].extend([ok] * int(raw[k]["tr_cnt"][r_i]))

    pca_params: Dict[str, Tuple[np.ndarray, np.ndarray, float]] = {}
    for k in ALL_MODELS:
        m_tr = np.asarray(tr_keep_masks[k], dtype=bool)
        X_tr = raw[k]["tr_pts"][m_tr].astype(np.float64)
        mu = X_tr.mean(axis=0, keepdims=True)
        Xc = X_tr - mu
        vals, vecs = np.linalg.eigh((Xc.T @ Xc) / float(len(Xc)))
        idx = np.argsort(vals)[::-1][:256]
        V = vecs[:, idx]
        Z_tr = Xc @ V
        rms = max(1e-12, float(np.sqrt(np.mean(Z_tr ** 2))))
        pca_params[k] = (mu, V, rms)
    return pca_params


# ---------------------------------------------------------------------------
# Subset evaluator (runs identical pipeline on any subset: myth, mech, pooled, matched)
# ---------------------------------------------------------------------------

def build_lexical_grams_for_subset(
    sub_texts: Sequence[str],
    static_emb_full: Dict[str, np.ndarray],
    sub_indices: np.ndarray,
) -> Tuple[Dict[str, np.ndarray], Dict[str, int]]:
    """Build exact centered Gram matrices for all 16 declared lexical baseline members
    strictly in-domain on sub_texts."""
    grams: Dict[str, np.ndarray] = {}
    dims: Dict[str, int] = {}

    # 1. Word TF-IDF full vocabulary centered + in-domain PCA at widths 8..256
    X_w, V_w = build_tfidf_csr(sub_texts, "word")
    G_w = centered_gram_from_matrix(X_w, center=True)
    grams["word_tfidf_full"] = G_w
    dims["word_tfidf_full"] = int(V_w)

    pca_w = gram_pca_projections(G_w, PCA_WIDTHS)
    for w, Z_w in pca_w.items():
        name = f"word_tfidf_pca_w{w}"
        grams[name] = centered_gram_from_matrix(Z_w, center=True)
        dims[name] = int(Z_w.shape[1])

    # 2. Character 3-5-gram TF-IDF (char and char_wb)
    X_c, V_c = build_tfidf_csr(sub_texts, "char_3_5")
    grams["char_3_5_tfidf_full"] = centered_gram_from_matrix(X_c, center=True)
    dims["char_3_5_tfidf_full"] = int(V_c)

    X_cwb, V_cwb = build_tfidf_csr(sub_texts, "char_wb_3_5")
    grams["char_wb_3_5_tfidf_full"] = centered_gram_from_matrix(X_cwb, center=True)
    dims["char_wb_3_5_tfidf_full"] = int(V_cwb)

    # 3. Mean static input embeddings for all 7 models
    for m in ALL_MODELS:
        name = f"mean_static_input_emb_{m}"
        X_e = static_emb_full[m][sub_indices]
        grams[name] = centered_gram_from_matrix(X_e, center=True)
        dims[name] = int(X_e.shape[1])

    return grams, dims


def evaluate_subset(
    subset_name: str,
    sub_indices: np.ndarray,
    all_texts: Sequence[str],
    all_fam_ids: np.ndarray,
    model_matrices_primary: Dict[str, np.ndarray],
    model_matrices_secondary: Dict[str, np.ndarray],
    static_emb_full: Dict[str, np.ndarray],
    seed_offset: int,
    run_nulls: bool = True,
) -> Dict[str, Any]:
    """Evaluate all 16 lexical baselines + all neural spaces on sub_indices with paired
    1,000-resample family cluster bootstrap and 1,000-permutation shuffled-family nulls."""
    sub_texts = [all_texts[int(i)] for i in sub_indices]
    sub_fids = all_fam_ids[sub_indices]
    uniq_fams = sorted(set(sub_fids.tolist()))
    fam_to_code = {f: c for c, f in enumerate(uniq_fams)}
    fam_codes = np.array([fam_to_code[f] for f in sub_fids.tolist()], dtype=np.int32)
    F = len(uniq_fams)
    N = len(sub_indices)

    boot_draws = make_family_bootstrap_draws(F, N_BOOT, SEED_BOOT + seed_offset)

    # --- 1. Lexical baseline family (16 members) ---
    lex_grams, lex_dims = build_lexical_grams_for_subset(sub_texts, static_emb_full, sub_indices)
    lex_results: Dict[str, Any] = {}
    lex_boot_t1: Dict[str, np.ndarray] = {}
    lex_boot_t5: Dict[str, np.ndarray] = {}
    lex_top1_vecs: Dict[str, np.ndarray] = {}

    for idx_l, (lname, G_l) in enumerate(lex_grams.items()):
        ev = eval_loro_from_gram(G_l, fam_codes, F)
        b1 = cluster_bootstrap_scores(ev["top1_vec"], fam_codes, F, boot_draws)
        b5 = cluster_bootstrap_scores(ev["top5_vec"], fam_codes, F, boot_draws)
        lex_boot_t1[lname] = b1
        lex_boot_t5[lname] = b5
        lex_top1_vecs[lname] = ev["top1_vec"]
        entry = {
            "dim": lex_dims[lname],
            "top1": round(ev["top1"], 6),
            "top1_ci95": ci95(b1),
            "top5": round(ev["top5"], 6),
            "top5_ci95": ci95(b5),
            "same_fam_cos": round(ev["same_fam_cos"], 6),
            "diff_fam_cos": round(ev["diff_fam_cos"], 6),
            "cos_gap": round(ev["gap"], 6),
        }
        if run_nulls:
            entry["shuffled_null"] = shuffled_family_null(
                G_l, fam_codes, F, ev["top1"], ev["top5"], N_PERM, SEED_PERM + seed_offset * 100 + idx_l
            )
        lex_results[lname] = entry

    strongest_lex_name = max(lex_results.keys(), key=lambda k: (lex_results[k]["top1"], lex_results[k]["top5"]))
    strongest_lex_t1 = lex_results[strongest_lex_name]["top1"]
    strongest_lex_t5 = lex_results[strongest_lex_name]["top5"]
    strongest_lex_b1 = lex_boot_t1[strongest_lex_name]
    strongest_lex_b5 = lex_boot_t5[strongest_lex_name]
    sup_lex_b1 = np.max(np.stack(list(lex_boot_t1.values()), axis=0), axis=0)
    sup_lex_b5 = np.max(np.stack(list(lex_boot_t5.values()), axis=0), axis=0)
    ceiling_limited = bool(strongest_lex_t1 > CEILING_THRESH)

    # --- 2. Primary neural spaces (C5 + 5 teachers native + 2 blind native) ---
    def score_neural_dict(mat_dict: Dict[str, np.ndarray], null_seed_base: int, do_nulls: bool) -> Tuple[Dict[str, Any], Dict[str, np.ndarray], Dict[str, np.ndarray]]:
        res_out: Dict[str, Any] = {}
        b1_map: Dict[str, np.ndarray] = {}
        b5_map: Dict[str, np.ndarray] = {}
        for idx_m, (mname, X_full) in enumerate(mat_dict.items()):
            X_sub = X_full[sub_indices]
            G_m = centered_gram_from_matrix(X_sub, center=True)
            ev = eval_loro_from_gram(G_m, fam_codes, F)
            b1 = cluster_bootstrap_scores(ev["top1_vec"], fam_codes, F, boot_draws)
            b5 = cluster_bootstrap_scores(ev["top5_vec"], fam_codes, F, boot_draws)
            b1_map[mname] = b1
            b5_map[mname] = b5

            d1_pt = ev["top1"] - strongest_lex_t1
            d1_boot = b1 - strongest_lex_b1
            d1_ci = ci95(d1_boot)
            d1_sup_ci = ci95(b1 - sup_lex_b1)

            d5_pt = ev["top5"] - strongest_lex_t5
            d5_boot = b5 - strongest_lex_b5
            d5_ci = ci95(d5_boot)
            d5_sup_ci = ci95(b5 - sup_lex_b5)

            beyond_words = bool(d1_ci[0] > 0.0)
            entry = {
                "dim": int(X_sub.shape[1]),
                "top1": round(ev["top1"], 6),
                "top1_ci95": ci95(b1),
                "top5": round(ev["top5"], 6),
                "top5_ci95": ci95(b5),
                "same_fam_cos": round(ev["same_fam_cos"], 6),
                "diff_fam_cos": round(ev["diff_fam_cos"], 6),
                "cos_gap": round(ev["gap"], 6),
                "minus_strongest_lex_top1": round(float(d1_pt), 6),
                "minus_strongest_lex_top1_ci95": d1_ci,
                "minus_sup_lex_top1_ci95": d1_sup_ci,
                "minus_strongest_lex_top5": round(float(d5_pt), 6),
                "minus_strongest_lex_top5_ci95": d5_ci,
                "minus_sup_lex_top5_ci95": d5_sup_ci,
                "beyond_words_verdict": "beyond words" if beyond_words else "not beyond words",
                "beyond_words_pass": beyond_words,
            }
            if do_nulls:
                entry["shuffled_null"] = shuffled_family_null(
                    G_m, fam_codes, F, ev["top1"], ev["top5"], N_PERM, null_seed_base + idx_m
                )
            res_out[mname] = entry
        return res_out, b1_map, b5_map

    prim_res, prim_b1, prim_b5 = score_neural_dict(
        model_matrices_primary, SEED_PERM + seed_offset * 100 + 50, do_nulls=run_nulls
    )

    # Also evaluate C5 in-domain PCA sweep (Item 130e symmetry diagnostic)
    G_c5 = centered_gram_from_matrix(model_matrices_primary["c5"][sub_indices], center=True)
    c5_pca_projs = gram_pca_projections(G_c5, PCA_WIDTHS)
    c5_pca_mats = {f"c5_in_domain_pca_w{w}": Z for w, Z in c5_pca_projs.items()}
    # Build index-aligned helper for secondary spaces (including C5 in-domain PCA)
    sec_res, _, _ = score_neural_dict(
        model_matrices_secondary, SEED_PERM + seed_offset * 100 + 80, do_nulls=False
    )
    c5_pca_res: Dict[str, Any] = {}
    for w, Z_w in c5_pca_projs.items():
        G_cw = centered_gram_from_matrix(Z_w, center=True)
        ev = eval_loro_from_gram(G_cw, fam_codes, F)
        b1 = cluster_bootstrap_scores(ev["top1_vec"], fam_codes, F, boot_draws)
        b5 = cluster_bootstrap_scores(ev["top5_vec"], fam_codes, F, boot_draws)
        d1_ci = ci95(b1 - strongest_lex_b1)
        c5_pca_res[f"c5_in_domain_pca_w{w}"] = {
            "dim": int(Z_w.shape[1]),
            "top1": round(ev["top1"], 6),
            "top1_ci95": ci95(b1),
            "top5": round(ev["top5"], 6),
            "top5_ci95": ci95(b5),
            "minus_strongest_lex_top1": round(float(ev["top1"] - strongest_lex_t1), 6),
            "minus_strongest_lex_top1_ci95": d1_ci,
            "beyond_words_pass": bool(d1_ci[0] > 0.0),
        }

    # Per-family scores of strongest lexical baseline (for 132h blind difficulty matching)
    strongest_t1_vec = lex_top1_vecs[strongest_lex_name]
    fam_lex_top1 = {}
    for c, fid in enumerate(uniq_fams):
        fam_lex_top1[fid] = float(strongest_t1_vec[fam_codes == c].mean())

    return {
        "subset": subset_name,
        "n_stories": int(N),
        "n_fams": int(F),
        "chance_top1": round(1.0 / F, 6),
        "chance_top5": round(min(1.0, 5.0 / F), 6),
        "strongest_lexical_name": strongest_lex_name,
        "strongest_lexical_top1": strongest_lex_t1,
        "strongest_lexical_top1_ci95": lex_results[strongest_lex_name]["top1_ci95"],
        "strongest_lexical_top5": strongest_lex_t5,
        "strongest_lexical_top5_ci95": lex_results[strongest_lex_name]["top5_ci95"],
        "ceiling_limited": ceiling_limited,
        "lexical_baselines": lex_results,
        "models_primary": prim_res,
        "models_secondary": sec_res,
        "c5_in_domain_pca_symmetry": c5_pca_res,
        "_internal": {
            "prim_b1": prim_b1,
            "prim_b5": prim_b5,
            "strongest_lex_b1": strongest_lex_b1,
            "strongest_lex_b5": strongest_lex_b5,
            "sup_lex_b1": sup_lex_b1,
            "lex_boot_t1": lex_boot_t1,
            "fam_lex_top1": fam_lex_top1,
        },
    }


def compute_privilege_verdicts(
    myth_eval: Dict[str, Any],
    mech_eval: Dict[str, Any],
    pooled_strongest_lex: str,
) -> Dict[str, Any]:
    """Compute 132g verdicts comparing myth half vs mechanism half across C5 and all 7 models."""
    out: Dict[str, Any] = {}
    m_int = myth_eval["_internal"]
    k_int = mech_eval["_internal"]

    for mname in myth_eval["models_primary"]:
        my_pt = myth_eval["models_primary"][mname]["minus_strongest_lex_top1"]
        me_pt = mech_eval["models_primary"][mname]["minus_strongest_lex_top1"]
        priv_pt = my_pt - me_pt
        priv_boot = (m_int["prim_b1"][mname] - m_int["strongest_lex_b1"]) - (
            k_int["prim_b1"][mname] - k_int["strongest_lex_b1"]
        )
        priv_ci = ci95(priv_boot)
        if priv_ci[0] > 0.0:
            verdict = "privileged_for_myths"
            sign = "+"
        elif priv_ci[1] < 0.0:
            verdict = "privileged_for_mechanisms"
            sign = "-"
        else:
            verdict = "no difference shown"
            sign = "0"

        # Sensitivity 1: same lexical member (pooled strongest) in both halves
        my_same_pt = myth_eval["models_primary"][mname]["top1"] - myth_eval["lexical_baselines"][pooled_strongest_lex]["top1"]
        me_same_pt = mech_eval["models_primary"][mname]["top1"] - mech_eval["lexical_baselines"][pooled_strongest_lex]["top1"]
        priv_same_boot = (m_int["prim_b1"][mname] - m_int["lex_boot_t1"][pooled_strongest_lex]) - (
            k_int["prim_b1"][mname] - k_int["lex_boot_t1"][pooled_strongest_lex]
        )

        # Sensitivity 2: raw model difference (myth - mech) without subtracting lexical
        raw_diff_pt = myth_eval["models_primary"][mname]["top1"] - mech_eval["models_primary"][mname]["top1"]
        raw_diff_ci = ci95(m_int["prim_b1"][mname] - k_int["prim_b1"][mname])

        # Sensitivity 3: Top-5 privilege
        priv_t5_pt = (
            myth_eval["models_primary"][mname]["minus_strongest_lex_top5"]
            - mech_eval["models_primary"][mname]["minus_strongest_lex_top5"]
        )
        priv_t5_ci = ci95(
            (m_int["prim_b5"][mname] - m_int["strongest_lex_b5"])
            - (k_int["prim_b5"][mname] - k_int["strongest_lex_b5"])
        )

        out[mname] = {
            "myth_minus_lex_top1": round(float(my_pt), 6),
            "myth_minus_lex_top1_ci95": myth_eval["models_primary"][mname]["minus_strongest_lex_top1_ci95"],
            "myth_beyond_words": myth_eval["models_primary"][mname]["beyond_words_verdict"],
            "mech_minus_lex_top1": round(float(me_pt), 6),
            "mech_minus_lex_top1_ci95": mech_eval["models_primary"][mname]["minus_strongest_lex_top1_ci95"],
            "mech_beyond_words": mech_eval["models_primary"][mname]["beyond_words_verdict"],
            "privilege_top1": round(float(priv_pt), 6),
            "privilege_top1_ci95": priv_ci,
            "privilege_sign": sign,
            "privilege_verdict": verdict,
            "sensitivity_same_pooled_lex_name": pooled_strongest_lex,
            "sensitivity_same_pooled_lex_privilege_top1": round(float(my_same_pt - me_same_pt), 6),
            "sensitivity_same_pooled_lex_privilege_ci95": ci95(priv_same_boot),
            "raw_model_myth_minus_mech_top1": round(float(raw_diff_pt), 6),
            "raw_model_myth_minus_mech_ci95": raw_diff_ci,
            "privilege_top5": round(float(priv_t5_pt), 6),
            "privilege_top5_ci95": priv_t5_ci,
        }
    return out


# ---------------------------------------------------------------------------
# 132h Blind Seeded Difficulty Matching (lexical-only, equal family counts)
# ---------------------------------------------------------------------------

def _strongest_lex_on_indices(
    sub_indices: np.ndarray,
    all_texts: Sequence[str],
    all_fam_ids: np.ndarray,
    static_emb_full: Dict[str, np.ndarray],
) -> Tuple[str, float, Dict[str, float]]:
    """Evaluate all 16 declared lexical baselines on sub_indices; return
    (strongest_name, strongest_top1, per_family_top1_of_strongest). 100% blind to neural models."""
    sub_texts = [all_texts[int(i)] for i in sub_indices]
    sub_fids = all_fam_ids[sub_indices]
    uniq_fams = sorted(set(sub_fids.tolist()))
    fam_to_code = {f: c for c, f in enumerate(uniq_fams)}
    fam_codes = np.array([fam_to_code[f] for f in sub_fids.tolist()], dtype=np.int32)
    F = len(uniq_fams)

    lex_grams, _ = build_lexical_grams_for_subset(sub_texts, static_emb_full, sub_indices)
    best_name = ""
    best_t1 = -1.0
    best_t5 = -1.0
    best_vec = None
    for lname, G_l in lex_grams.items():
        ev = eval_loro_from_gram(G_l, fam_codes, F)
        if (ev["top1"], ev["top5"]) > (best_t1, best_t5):
            best_t1 = ev["top1"]
            best_t5 = ev["top5"]
            best_name = lname
            best_vec = ev["top1_vec"]
    fam_scores = {fid: float(best_vec[fam_codes == c].mean()) for c, fid in enumerate(uniq_fams)}
    return best_name, float(best_t1), fam_scores


def run_blind_difficulty_match(
    myth_indices: np.ndarray,
    mech_indices: np.ndarray,
    all_texts: Sequence[str],
    all_fam_ids: np.ndarray,
    static_emb_full: Dict[str, np.ndarray],
    seed: int = SEED_MATCH,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    """Drop families blindly using ONLY the strongest lexical baseline's per-family Top-1 scores
    (preserving equal family counts F_myth == F_mech so chance 1/F stays identical) until
    |strongest_lex_myth - strongest_lex_mech| <= 0.02."""
    rng = np.random.default_rng(seed)
    myth_fams = sorted(set(all_fam_ids[myth_indices].tolist()))
    mech_fams = sorted(set(all_fam_ids[mech_indices].tolist()))

    def subset_idx(orig_idx: np.ndarray, keep_fams: Sequence[str]) -> np.ndarray:
        ks = set(keep_fams)
        return np.array([i for i in orig_idx if all_fam_ids[int(i)] in ks], dtype=np.int64)

    def pick_extreme(fam_scores: Dict[str, float], pick_high: bool) -> str:
        vals = list(fam_scores.values())
        target = max(vals) if pick_high else min(vals)
        cands = sorted([f for f, v in fam_scores.items() if abs(v - target) <= 1e-12])
        return str(cands[int(rng.integers(0, len(cands)))])

    dropped_myth: List[str] = []
    dropped_mech: List[str] = []
    trace: List[Dict[str, Any]] = []

    my_idx = subset_idx(myth_indices, myth_fams)
    me_idx = subset_idx(mech_indices, mech_fams)
    my_name, my_t1, my_fs = _strongest_lex_on_indices(my_idx, all_texts, all_fam_ids, static_emb_full)
    me_name, me_t1, me_fs = _strongest_lex_on_indices(me_idx, all_texts, all_fam_ids, static_emb_full)

    # Step 0: equalize family counts (100 vs 99 -> 99 vs 99) before symmetric pair drops
    while len(myth_fams) > len(mech_fams):
        f_drop = pick_extreme(my_fs, pick_high=(my_t1 >= me_t1))
        myth_fams.remove(f_drop)
        dropped_myth.append(f_drop)
        my_idx = subset_idx(myth_indices, myth_fams)
        my_name, my_t1, my_fs = _strongest_lex_on_indices(my_idx, all_texts, all_fam_ids, static_emb_full)

    step = 0
    while abs(my_t1 - me_t1) > DIFF_MATCH_TARGET and len(myth_fams) > 20 and len(mech_fams) > 20:
        step += 1
        myth_higher = my_t1 > me_t1
        f_my = pick_extreme(my_fs, pick_high=myth_higher)
        f_me = pick_extreme(me_fs, pick_high=(not myth_higher))

        cand_my_fams = [f for f in myth_fams if f != f_my]
        cand_me_fams = [f for f in mech_fams if f != f_me]
        cand_my_idx = subset_idx(myth_indices, cand_my_fams)
        cand_me_idx = subset_idx(mech_indices, cand_me_fams)
        c_my_name, c_my_t1, c_my_fs = _strongest_lex_on_indices(cand_my_idx, all_texts, all_fam_ids, static_emb_full)
        c_me_name, c_me_t1, c_me_fs = _strongest_lex_on_indices(cand_me_idx, all_texts, all_fam_ids, static_emb_full)

        # Guard against overshooting past +-0.02 in a single pair step:
        # if pair drop flips sign and leaves |gap| > 0.02, drop only from the higher half
        # plus a median family from the lower half (keeping F_myth == F_mech!).
        if (my_t1 - me_t1) * (c_my_t1 - c_me_t1) < 0 and abs(c_my_t1 - c_me_t1) > DIFF_MATCH_TARGET:
            if myth_higher:
                # keep f_my (high drop from myth), pick median family from mech
                me_sorted = sorted(me_fs.items(), key=lambda kv: (kv[1], kv[0]))
                f_me = me_sorted[len(me_sorted) // 2][0]
            else:
                my_sorted = sorted(my_fs.items(), key=lambda kv: (kv[1], kv[0]))
                f_my = my_sorted[len(my_sorted) // 2][0]
            cand_my_fams = [f for f in myth_fams if f != f_my]
            cand_me_fams = [f for f in mech_fams if f != f_me]
            cand_my_idx = subset_idx(myth_indices, cand_my_fams)
            cand_me_idx = subset_idx(mech_indices, cand_me_fams)
            c_my_name, c_my_t1, c_my_fs = _strongest_lex_on_indices(cand_my_idx, all_texts, all_fam_ids, static_emb_full)
            c_me_name, c_me_t1, c_me_fs = _strongest_lex_on_indices(cand_me_idx, all_texts, all_fam_ids, static_emb_full)

        myth_fams, mech_fams = cand_my_fams, cand_me_fams
        my_idx, me_idx = cand_my_idx, cand_me_idx
        my_name, my_t1, my_fs = c_my_name, c_my_t1, c_my_fs
        me_name, me_t1, me_fs = c_me_name, c_me_t1, c_me_fs
        dropped_myth.append(f_my)
        dropped_mech.append(f_me)
        trace.append({
            "step": step,
            "n_fams_each": len(myth_fams),
            "myth_lex": my_name,
            "myth_top1": round(my_t1, 6),
            "mech_lex": me_name,
            "mech_top1": round(me_t1, 6),
            "abs_gap": round(abs(my_t1 - me_t1), 6),
        })

    info = {
        "seed": int(seed),
        "n_fams_myth_matched": len(myth_fams),
        "n_fams_mech_matched": len(mech_fams),
        "n_stories_myth_matched": int(len(my_idx)),
        "n_stories_mech_matched": int(len(me_idx)),
        "n_dropped_myth_fams": len(dropped_myth),
        "n_dropped_mech_fams": len(dropped_mech),
        "dropped_myth_fam_ids": dropped_myth,
        "dropped_mech_fam_ids": dropped_mech,
        "final_myth_lex": my_name,
        "final_myth_lex_top1": round(my_t1, 6),
        "final_mech_lex": me_name,
        "final_mech_lex_top1": round(me_t1, 6),
        "final_abs_gap": round(abs(my_t1 - me_t1), 6),
        "converged_within_0_02": bool(abs(my_t1 - me_t1) <= DIFF_MATCH_TARGET),
        "n_steps": len(trace),
        "trace_tail": trace[-5:],
    }
    return my_idx, me_idx, info


# ---------------------------------------------------------------------------
# Secondary per-beat evaluation (beats 0..3)
# ---------------------------------------------------------------------------

def evaluate_per_beat_secondary(
    sub_indices: np.ndarray,
    all_segs: Sequence[Sequence[str]],
    all_fam_ids: np.ndarray,
    c5_beats: np.ndarray,
    raw_beats: Dict[str, np.ndarray],
    neutral256_beats: Dict[str, np.ndarray],
    static_emb_beats: Dict[str, np.ndarray],
) -> Dict[str, Any]:
    """Secondary per-beat LORO retrieval (beats 0..3) for C5, all 7 models, and lexical baselines
    (cumulative prefix ''.join(segs[:j+1]) matching the causal LLM's visible context at beat j)."""
    sub_fids = all_fam_ids[sub_indices]
    uniq_fams = sorted(set(sub_fids.tolist()))
    fam_to_code = {f: c for c, f in enumerate(uniq_fams)}
    fam_codes = np.array([fam_to_code[f] for f in sub_fids.tolist()], dtype=np.int32)
    F = len(uniq_fams)

    out: Dict[str, Any] = {}
    for b in range(4):
        pref_texts = ["".join(all_segs[int(i)][: b + 1]) for i in sub_indices]
        emb_b = {m: static_emb_beats[m][:, b, :] for m in ALL_MODELS}
        lex_grams, _ = build_lexical_grams_for_subset(pref_texts, emb_b, sub_indices)
        lex_scores = {}
        for lname, G_l in lex_grams.items():
            ev = eval_loro_from_gram(G_l, fam_codes, F)
            lex_scores[lname] = {"top1": round(ev["top1"], 6), "top5": round(ev["top5"], 6)}
        best_lex = max(lex_scores.keys(), key=lambda k: (lex_scores[k]["top1"], lex_scores[k]["top5"]))

        models_b: Dict[str, Any] = {}
        # C5
        ev_c5 = eval_loro_from_gram(centered_gram_from_matrix(c5_beats[sub_indices, b, :], center=True), fam_codes, F)
        models_b["c5"] = {
            "top1": round(ev_c5["top1"], 6),
            "top5": round(ev_c5["top5"], 6),
            "minus_strongest_lex_top1": round(ev_c5["top1"] - lex_scores[best_lex]["top1"], 6),
        }
        for m in ALL_MODELS:
            ev_nat = eval_loro_from_gram(centered_gram_from_matrix(raw_beats[m][sub_indices, b, :], center=True), fam_codes, F)
            ev_n256 = eval_loro_from_gram(centered_gram_from_matrix(neutral256_beats[m][sub_indices, b, :], center=True), fam_codes, F)
            models_b[m] = {
                "native_top1": round(ev_nat["top1"], 6),
                "native_top5": round(ev_nat["top5"], 6),
                "native_minus_strongest_lex_top1": round(ev_nat["top1"] - lex_scores[best_lex]["top1"], 6),
                "neutral256_top1": round(ev_n256["top1"], 6),
                "neutral256_top5": round(ev_n256["top5"], 6),
            }
        out[f"beat_{b}"] = {
            "strongest_lexical_name": best_lex,
            "strongest_lexical_top1": lex_scores[best_lex]["top1"],
            "strongest_lexical_top5": lex_scores[best_lex]["top5"],
            "lexical_baselines": lex_scores,
            "models": models_b,
        }
    return out


# ---------------------------------------------------------------------------
# Pure synthetic unit self-test (runs BEFORE scoring, touches zero real data)
# ---------------------------------------------------------------------------

def run_self_test() -> None:
    rng = np.random.default_rng(13299)
    n_f, k_r, D = 30, 5, 64
    N = n_f * k_r
    proto = rng.normal(0.0, 1.0, (n_f, D))
    X = np.vstack([proto[f] + rng.normal(0.0, 1.1, (k_r, D)) for f in range(n_f)])
    X += rng.normal(0.0, 2.0, (1, D))  # nonzero mean offset
    fam_ids = [f"fam_{f:02d}" for f in range(n_f) for _ in range(k_r)]
    uniq = sorted(set(fam_ids))
    fc = np.array([uniq.index(f) for f in fam_ids], dtype=np.int32)

    # 1. Exact parity between Gram LORO and literal myth_proto229 reference
    G = centered_gram_from_matrix(X, center=True)
    ev_g = eval_loro_from_gram(G, fc, n_f)
    ev_r = eval_loro_explicit_reference(X, fam_ids, center=True)
    assert abs(ev_g["top1"] - ev_r["top1"]) < 1e-12, (ev_g["top1"], ev_r["top1"])
    assert abs(ev_g["top5"] - ev_r["top5"]) < 1e-12, (ev_g["top5"], ev_r["top5"])
    assert abs(ev_g["same_fam_cos"] - ev_r["same_fam_cos"]) < 1e-12

    # 2. Exact parity between Gram PCA and direct SVD PCA
    Xc = X - X.mean(axis=0, keepdims=True)
    _, _, Vt = np.linalg.svd(Xc, full_matrices=False)
    Z_svd = Xc @ Vt[:16].T
    Z_gram = gram_pca_projections(G, [16])[16]
    ev_svd = eval_loro_explicit_reference(Z_svd, fam_ids, center=True)
    ev_gpca = eval_loro_from_gram(centered_gram_from_matrix(Z_gram, center=True), fc, n_f)
    assert abs(ev_svd["top1"] - ev_gpca["top1"]) < 1e-12, (ev_svd["top1"], ev_gpca["top1"])
    assert abs(ev_svd["same_fam_cos"] - ev_gpca["same_fam_cos"]) < 1e-11

    # 3. Constant collapsed matrix gives exact 1/F and 5/F
    X_const = np.ones((N, D), dtype=np.float64) * 3.14
    ev_c = eval_loro_from_gram(centered_gram_from_matrix(X_const, center=True), fc, n_f)
    assert abs(ev_c["top1"] - 1.0 / n_f) < 1e-12
    assert abs(ev_c["top5"] - 5.0 / n_f) < 1e-12

    # 4. Sparse TF-IDF Gram matches densified matrix to < 1e-12
    synth_texts = [f"alpha{f} beta{f} gamma{r} common word story" for f in range(n_f) for r in range(k_r)]
    X_sp, _ = build_tfidf_csr(synth_texts, "word")
    G_sp = centered_gram_from_matrix(X_sp, center=True)
    G_dn = centered_gram_from_matrix(X_sp.toarray(), center=True)
    assert float(np.max(np.abs(G_sp - G_dn))) < 1e-12

    # 5. Shuffled null calibrated near 1/F
    null_res = shuffled_family_null(G, fc, n_f, ev_g["top1"], ev_g["top5"], n_perm=100, seed=132)
    assert abs(null_res["top1_null_mean"] - 1.0 / n_f) < 0.02, null_res
    assert null_res["top1_emp_p"] <= 0.02, null_res

    print(
        f"ITEM132_SELF_TEST_OK gram_diff=0.0 pca_diff={abs(ev_svd['same_fam_cos'] - ev_gpca['same_fam_cos']):.2e} "
        f"collapse_t1={ev_c['top1']:.4f} null_t1={null_res['top1_null_mean']:.4f} (chance={1.0/n_f:.4f})",
        flush=True,
    )


# ---------------------------------------------------------------------------
# Dynamic plain-language findings generator (Item 99 + 132j rule)
# ---------------------------------------------------------------------------

def build_findings(report: Dict[str, Any]) -> List[str]:
    findings: List[str] = []
    pg = report["parity_gate_132b"]
    findings.append(
        f"Parity gate 132b {'PASSED' if pg['passed'] else 'FAILED'}: pooled C5 centered top-1 over 199 families "
        f"matched myth229_meta.json on beats 1-3 ({pg['observed_beats']['beat_1']:.4f} / "
        f"{pg['observed_beats']['beat_2']:.4f} / {pg['observed_beats']['beat_3']:.4f} vs "
        f"{pg['expected_beats']['beat_1']:.4f} / {pg['expected_beats']['beat_2']:.4f} / "
        f"{pg['expected_beats']['beat_3']:.4f}; max abs diff = {pg['max_abs_diff_beats_1_3']:.6f}, tol = {PARITY_TOL})."
    )

    ev_my = report["depth_30"]["myth"]
    ev_me = report["depth_30"]["mech"]
    ev_po = report["depth_30"]["pooled"]
    priv = report["depth_30"]["privilege_132g"]["c5"]

    findings.append(
        f"Strongest lexical baseline (Item 130e declared family of 16 baselines, 4-beat/full-story primary): "
        f"myth half = {ev_my['strongest_lexical_name']} (top-1 {ev_my['strongest_lexical_top1']:.4f}, "
        f"95% CI [{ev_my['strongest_lexical_top1_ci95'][0]:.4f}, {ev_my['strongest_lexical_top1_ci95'][1]:.4f}]); "
        f"mechanism half = {ev_me['strongest_lexical_name']} (top-1 {ev_me['strongest_lexical_top1']:.4f}, "
        f"95% CI [{ev_me['strongest_lexical_top1_ci95'][0]:.4f}, {ev_me['strongest_lexical_top1_ci95'][1]:.4f}]); "
        f"pooled = {ev_po['strongest_lexical_name']} (top-1 {ev_po['strongest_lexical_top1']:.4f})."
    )

    c5_my = ev_my["models_primary"]["c5"]
    c5_me = ev_me["models_primary"]["c5"]
    c5_po = ev_po["models_primary"]["c5"]
    findings.append(
        f"C5 at 30% (4-beat mean) vs strongest lexical baseline (132g beyond-words verdicts): "
        f"myths {c5_my['top1']:.4f} vs {ev_my['strongest_lexical_top1']:.4f} "
        f"(diff {c5_my['minus_strongest_lex_top1']:+.4f}, 95% CI [{c5_my['minus_strongest_lex_top1_ci95'][0]:+.4f}, "
        f"{c5_my['minus_strongest_lex_top1_ci95'][1]:+.4f}] -> {c5_my['beyond_words_verdict']}"
        f"{', CEILING-LIMITED' if ev_my['ceiling_limited'] else ''}); "
        f"mechanisms {c5_me['top1']:.4f} vs {ev_me['strongest_lexical_top1']:.4f} "
        f"(diff {c5_me['minus_strongest_lex_top1']:+.4f}, 95% CI [{c5_me['minus_strongest_lex_top1_ci95'][0]:+.4f}, "
        f"{c5_me['minus_strongest_lex_top1_ci95'][1]:+.4f}] -> {c5_me['beyond_words_verdict']}"
        f"{', CEILING-LIMITED' if ev_me['ceiling_limited'] else ''}); "
        f"pooled {c5_po['top1']:.4f} vs {ev_po['strongest_lexical_top1']:.4f} "
        f"(diff {c5_po['minus_strongest_lex_top1']:+.4f}, 95% CI [{c5_po['minus_strongest_lex_top1_ci95'][0]:+.4f}, "
        f"{c5_po['minus_strongest_lex_top1_ci95'][1]:+.4f}] -> {c5_po['beyond_words_verdict']})."
    )

    findings.append(
        f"Privilege contrast [C5 - lexical in myths] minus [C5 - lexical in mechanisms] (132g): "
        f"{priv['privilege_top1']:+.4f}, 95% CI [{priv['privilege_top1_ci95'][0]:+.4f}, {priv['privilege_top1_ci95'][1]:+.4f}] "
        f"-> verdict: {priv['privilege_verdict']} (sign={priv['privilege_sign']})."
    )

    # Single-model summary (passes & failures)
    pass_my = [m for m in ALL_MODELS if ev_my["models_primary"][m]["beyond_words_pass"]]
    fail_my = [m for m in ALL_MODELS if not ev_my["models_primary"][m]["beyond_words_pass"]]
    pass_me = [m for m in ALL_MODELS if ev_me["models_primary"][m]["beyond_words_pass"]]
    fail_me = [m for m in ALL_MODELS if not ev_me["models_primary"][m]["beyond_words_pass"]]
    best_single_my = max(ALL_MODELS, key=lambda m: ev_my["models_primary"][m]["top1"])
    best_single_me = max(ALL_MODELS, key=lambda m: ev_me["models_primary"][m]["top1"])
    findings.append(
        f"Single models at 30% (native 4-beat mean) vs strongest lexical: "
        f"in myths {len(pass_my)}/7 pass ({pass_my or 'none'}; fail: {fail_my or 'none'}; "
        f"top single = {best_single_my} {ev_my['models_primary'][best_single_my]['top1']:.4f}); "
        f"in mechanisms {len(pass_me)}/7 pass ({pass_me or 'none'}; fail: {fail_me or 'none'}; "
        f"top single = {best_single_me} {ev_me['models_primary'][best_single_me]['top1']:.4f})."
    )

    # Difficulty match 132h
    dm = report["depth_30"]["difficulty_match_132h"]
    if dm["triggered"]:
        mc5 = dm["matched_privilege_132g"]["c5"]
        findings.append(
            f"Difficulty match 132h TRIGGERED (initial lexical half gap {dm['initial_abs_gap']:.4f} > 0.10): "
            f"blind lexical-only matching retained {dm['matching_info']['n_fams_myth_matched']} families per half "
            f"(matched lexical top-1: myth {dm['matching_info']['final_myth_lex_top1']:.4f} [{dm['matching_info']['final_myth_lex']}] "
            f"vs mech {dm['matching_info']['final_mech_lex_top1']:.4f} [{dm['matching_info']['final_mech_lex']}], "
            f"gap {dm['matching_info']['final_abs_gap']:.4f}). On matched subset, C5 myth-lex = "
            f"{mc5['myth_minus_lex_top1']:+.4f} ({mc5['myth_beyond_words']}), mech-lex = "
            f"{mc5['mech_minus_lex_top1']:+.4f} ({mc5['mech_beyond_words']}), privilege = "
            f"{mc5['privilege_top1']:+.4f} [{mc5['privilege_top1_ci95'][0]:+.4f}, {mc5['privilege_top1_ci95'][1]:+.4f}] "
            f"-> {mc5['privilege_verdict']}."
        )
    else:
        findings.append(
            f"Difficulty match 132h NOT triggered: strongest lexical top-1 halves differed by "
            f"{dm['initial_abs_gap']:.4f} <= 0.10 (myth {ev_my['strongest_lexical_top1']:.4f} vs "
            f"mech {ev_me['strongest_lexical_top1']:.4f})."
        )

    findings.append(
        "Depth extension 132i (15 / 50 / 70 / 85 / 90%): pre-registered; no non-30% depth was scored "
        "because depth state files do not yet exist (status: PENDING_STATES)."
    )
    return findings


# ---------------------------------------------------------------------------
# Main 30% CPU pipeline
# ---------------------------------------------------------------------------

def strip_internal(d: Dict[str, Any]) -> Dict[str, Any]:
    return {k: v for k, v in d.items() if k != "_internal"}


def run_depth30(plato_dir: Path, out_json: Path) -> None:
    t0 = time.time()
    print("ITEM 132 (CPU 30%): loading myth229 files & verifying SHA-256 manifest ...", flush=True)

    meta_path = plato_dir / "myth229_meta.json"
    raw_jsonl_path = plato_dir / "myth229_raw.jsonl"
    ver_jsonl_path = plato_dir / "myth229_verified.jsonl"
    targets_path = plato_dir / "targets_myth229.npz"
    passages_path = plato_dir / "passages.jsonl"
    targets_train_path = plato_dir / "targets_train.npz"

    meta = json.loads(meta_path.read_text())
    file_hashes: Dict[str, str] = {
        "script": sha256_file(Path(__file__).resolve()),
        "myth229_raw.jsonl": sha256_file(raw_jsonl_path),
        "myth229_verified.jsonl": sha256_file(ver_jsonl_path),
        "myth229_meta.json": sha256_file(meta_path),
        "targets_myth229.npz": sha256_file(targets_path),
        "passages.jsonl": sha256_file(passages_path),
        "targets_train.npz": sha256_file(targets_train_path),
    }
    for m in ALL_MODELS:
        file_hashes[f"myth229_raw_{m}.npz"] = sha256_file(plato_dir / f"myth229_raw_{m}.npz")
        file_hashes[f"raw_{m}.npz"] = sha256_file(plato_dir / f"raw_{m}.npz")

    embed_specs = _resolve_model_embed_specs()
    embed_hashes = {m: sha256_embed_tokens_tensor(embed_specs[m]) for m in ALL_MODELS}

    # Load targets_myth229.npz
    with np.load(targets_path, allow_pickle=False) as d:
        story_ids = d["story_id"].astype(str)
        fam_ids = d["fam_id"].astype(str)
        kinds = d["kinds"].astype(str)
        c5_inst = d["c5_instance_256"].astype(np.float64).reshape(len(story_ids), 4, 256)

    N = len(story_ids)
    assert N == 975, f"Expected 975 stories, got {N}"

    # --- 132b PARITY GATE (MUST PASS BEFORE ANY OTHER SCORING!) ---
    uniq_all = sorted(set(fam_ids.tolist()))
    F_all = len(uniq_all)
    assert F_all == 199, f"Expected 199 families, got {F_all}"
    fc_all = np.array([uniq_all.index(f) for f in fam_ids.tolist()], dtype=np.int32)

    expected_beats = {f"beat_{b}": float(meta["cross_setting_loro_c5_centered"][f"beat_{b}"]["top1_over_fams"]) for b in range(4)}
    observed_beats: Dict[str, float] = {}
    observed_top5: Dict[str, float] = {}
    diffs_beats: Dict[str, float] = {}
    for b in range(4):
        G_b = centered_gram_from_matrix(c5_inst[:, b, :], center=True)
        ev_b = eval_loro_from_gram(G_b, fc_all, F_all)
        observed_beats[f"beat_{b}"] = round(ev_b["top1"], 6)
        observed_top5[f"beat_{b}"] = round(ev_b["top5"], 6)
        diffs_beats[f"beat_{b}"] = round(abs(ev_b["top1"] - expected_beats[f"beat_{b}"]), 6)

    max_diff_1_3 = max(diffs_beats[f"beat_{b}"] for b in (1, 2, 3))
    max_diff_0_3 = max(diffs_beats[f"beat_{b}"] for b in (0, 1, 2, 3))
    parity_ok = bool(max_diff_1_3 <= PARITY_TOL)
    print(
        f"PARITY GATE 132b: beats 0-3 obs={[observed_beats[f'beat_{b}'] for b in range(4)]} "
        f"exp={[expected_beats[f'beat_{b}'] for b in range(4)]} "
        f"max_diff_1_3={max_diff_1_3:.6f} -> {'PASS' if parity_ok else 'HALT'}",
        flush=True,
    )
    if not parity_ok:
        raise SystemExit(f"PARITY GATE 132b HALTED: max_diff_beats_1_3={max_diff_1_3:.6f} > {PARITY_TOL}")

    # Load story texts (strictly in-memory only; NEVER printed or saved!)
    raw_by_id: Dict[str, Dict[str, Any]] = {}
    with open(raw_jsonl_path) as f:
        for line in f:
            row = json.loads(line)
            raw_by_id[str(row["id"])] = row
    all_texts = [str(raw_by_id[sid]["text"]) for sid in story_ids.tolist()]
    all_segs = [list(raw_by_id[sid]["segs"]) for sid in story_ids.tolist()]
    assert all(len(s) == 4 for s in all_segs)

    # Load all 7 models' 30% states & project neutral-256 PCA
    print("Loading 7 models' 30% states & refitting neutral-passage 256-d PCA ...", flush=True)
    neutral_pca = fit_neutral_pca_256(plato_dir)
    raw_beats: Dict[str, np.ndarray] = {}
    raw_story: Dict[str, np.ndarray] = {}
    neutral256_beats: Dict[str, np.ndarray] = {}

    blind_parity: Dict[str, Dict[str, float]] = {}
    for m in ALL_MODELS:
        with np.load(plato_dir / f"myth229_raw_{m}.npz", allow_pickle=False) as d:
            assert np.array_equal(d["ids"].astype(str), story_ids), f"{m} ids mismatch!"
            assert bool(np.all(d["ok"])) and bool(np.all(d["cnt"] == 4)), f"{m} ok/cnt mismatch!"
            pts = d["pts"].astype(np.float64)
            st = d["story"].astype(np.float64)
        D = pts.shape[1]
        raw_beats[m] = pts.reshape(N, 4, D)
        raw_story[m] = st
        mu, V, rms = neutral_pca[m]
        neutral256_beats[m] = (((pts - mu) @ V) / rms).reshape(N, 4, 256)
        if m in BLIND_MODELS and m in meta.get("cross_setting_loro_blind_centered", {}):
            bp = {}
            for b in range(4):
                ev_b = eval_loro_from_gram(centered_gram_from_matrix(neutral256_beats[m][:, b, :], center=True), fc_all, F_all)
                exp_b = float(meta["cross_setting_loro_blind_centered"][m][f"beat_{b}"]["top1_over_fams"])
                bp[f"beat_{b}_abs_diff"] = round(abs(ev_b["top1"] - exp_b), 6)
            blind_parity[m] = bp

    # Compute mean static input embeddings for all 7 models on pure CPU
    print("Computing mean static input embeddings for all 7 models (pure CPU) ...", flush=True)
    static_emb_full: Dict[str, np.ndarray] = {}
    static_emb_beats: Dict[str, np.ndarray] = {}
    static_emb_meta: Dict[str, Any] = {}
    for m in ALL_MODELS:
        Xs, Xb, em = compute_mean_static_input_embeddings(m, embed_specs[m], all_texts, all_segs)
        static_emb_full[m] = Xs
        static_emb_beats[m] = Xb
        static_emb_meta[m] = em
        print(f"  static embed {m:14s}: dim={em['embed_dim']} uniq_toks={em['n_unique_tokens_used']} mean_toks={em['mean_story_tokens']}", flush=True)

    # Assemble primary (4-beat mean) and secondary (neutral-256 4-beat mean, whole-story token mean) neural matrices
    model_matrices_primary: Dict[str, np.ndarray] = {"c5": c5_inst.mean(axis=1)}
    model_matrices_secondary: Dict[str, np.ndarray] = {}
    for m in ALL_MODELS:
        model_matrices_primary[m] = raw_beats[m].mean(axis=1)
        model_matrices_secondary[f"{m}_neutral256_4beat_mean"] = neutral256_beats[m].mean(axis=1)
        model_matrices_secondary[f"{m}_whole_story_mean"] = raw_story[m]

    myth_idx = np.flatnonzero(kinds == "myth")
    mech_idx = np.flatnonzero(kinds == "mech")
    pooled_idx = np.arange(N, dtype=np.int64)

    # --- 132c-132f Evaluations: myth half, mech half, pooled ---
    print("Evaluating myth half (100 fams, 484 stories) ...", flush=True)
    ev_myth = evaluate_subset("myth", myth_idx, all_texts, fam_ids, model_matrices_primary, model_matrices_secondary, static_emb_full, seed_offset=1, run_nulls=True)
    print("Evaluating mechanism half (99 fams, 491 stories) ...", flush=True)
    ev_mech = evaluate_subset("mech", mech_idx, all_texts, fam_ids, model_matrices_primary, model_matrices_secondary, static_emb_full, seed_offset=2, run_nulls=True)
    print("Evaluating pooled (199 fams, 975 stories) ...", flush=True)
    ev_pooled = evaluate_subset("pooled", pooled_idx, all_texts, fam_ids, model_matrices_primary, model_matrices_secondary, static_emb_full, seed_offset=3, run_nulls=True)

    # --- 132g Privilege verdicts ---
    priv_132g = compute_privilege_verdicts(ev_myth, ev_mech, ev_pooled["strongest_lexical_name"])

    # --- Secondary per-beat evaluations (beats 0..3) ---
    print("Evaluating secondary per-beat LORO retrieval (beats 0..3) ...", flush=True)
    per_beat_sec = {
        "myth": evaluate_per_beat_secondary(myth_idx, all_segs, fam_ids, c5_inst, raw_beats, neutral256_beats, static_emb_beats),
        "mech": evaluate_per_beat_secondary(mech_idx, all_segs, fam_ids, c5_inst, raw_beats, neutral256_beats, static_emb_beats),
        "pooled": evaluate_per_beat_secondary(pooled_idx, all_segs, fam_ids, c5_inst, raw_beats, neutral256_beats, static_emb_beats),
    }

    # --- 132h Difficulty match ---
    init_gap = abs(ev_myth["strongest_lexical_top1"] - ev_mech["strongest_lexical_top1"])
    dm_report: Dict[str, Any] = {
        "myth_strongest_lexical": ev_myth["strongest_lexical_name"],
        "myth_strongest_lexical_top1": ev_myth["strongest_lexical_top1"],
        "mech_strongest_lexical": ev_mech["strongest_lexical_name"],
        "mech_strongest_lexical_top1": ev_mech["strongest_lexical_top1"],
        "initial_abs_gap": round(float(init_gap), 6),
        "trigger_threshold": DIFF_MATCH_TRIGGER,
        "target_threshold": DIFF_MATCH_TARGET,
        "triggered": bool(init_gap > DIFF_MATCH_TRIGGER),
    }
    if init_gap > DIFF_MATCH_TRIGGER:
        print(f"Difficulty match 132h triggered (gap={init_gap:.4f} > 0.10): running blind seeded family match ...", flush=True)
        m_my_idx, m_me_idx, match_info = run_blind_difficulty_match(
            myth_idx, mech_idx, all_texts, fam_ids, static_emb_full, seed=SEED_MATCH
        )
        m_po_idx = np.sort(np.concatenate([m_my_idx, m_me_idx]))
        ev_m_my = evaluate_subset("myth_matched", m_my_idx, all_texts, fam_ids, model_matrices_primary, model_matrices_secondary, static_emb_full, seed_offset=11, run_nulls=True)
        ev_m_me = evaluate_subset("mech_matched", m_me_idx, all_texts, fam_ids, model_matrices_primary, model_matrices_secondary, static_emb_full, seed_offset=12, run_nulls=True)
        ev_m_po = evaluate_subset("pooled_matched", m_po_idx, all_texts, fam_ids, model_matrices_primary, model_matrices_secondary, static_emb_full, seed_offset=13, run_nulls=False)
        dm_report["matching_info"] = match_info
        dm_report["matched_myth"] = strip_internal(ev_m_my)
        dm_report["matched_mech"] = strip_internal(ev_m_me)
        dm_report["matched_pooled"] = strip_internal(ev_m_po)
        dm_report["matched_privilege_132g"] = compute_privilege_verdicts(
            ev_m_my, ev_m_me, ev_m_po["strongest_lexical_name"]
        )

    # --- Assemble full JSON report (132j) ---
    report: Dict[str, Any] = {
        "item": "132",
        "status": "EXPLORATORY",
        "description": "Disguised retellings (myth229, 975 verified stories, 199 families): LORO family retrieval against declared lexical baseline family (Item 130e rule), myths vs mechanisms.",
        "protocol": {
            "n_boot": N_BOOT,
            "n_perm": N_PERM,
            "seed_boot": SEED_BOOT,
            "seed_perm": SEED_PERM,
            "seed_match": SEED_MATCH,
            "parity_tol": PARITY_TOL,
            "ceiling_thresh": CEILING_THRESH,
            "difficulty_match_trigger": DIFF_MATCH_TRIGGER,
            "difficulty_match_target": DIFF_MATCH_TARGET,
            "primary_story_vector": "mean of 4 narrative beats (full-story text for lexical baselines; prefix beats 0..3 for secondary per-beat lexical baselines)",
            "declared_lexical_family": (
                ["word_tfidf_full"]
                + [f"word_tfidf_pca_w{w}" for w in PCA_WIDTHS]
                + ["char_3_5_tfidf_full", "char_wb_3_5_tfidf_full"]
                + [f"mean_static_input_emb_{m}" for m in ALL_MODELS]
            ),
            "registered_depths_132i": list(REGISTERED_DEPTHS),
        },
        "sha256_manifest_132a": {
            "files": file_hashes,
            "embed_tokens_tensors": embed_hashes,
            "static_embedding_meta": static_emb_meta,
        },
        "parity_gate_132b": {
            "passed": parity_ok,
            "tolerance": PARITY_TOL,
            "expected_beats": expected_beats,
            "observed_beats": observed_beats,
            "observed_top5": observed_top5,
            "abs_diffs": diffs_beats,
            "max_abs_diff_beats_1_3": max_diff_1_3,
            "max_abs_diff_beats_0_3": max_diff_0_3,
            "blind_neutral256_parity_abs_diffs": blind_parity,
        },
        "depth_30": {
            "myth": strip_internal(ev_myth),
            "mech": strip_internal(ev_mech),
            "pooled": strip_internal(ev_pooled),
            "privilege_132g": priv_132g,
            "difficulty_match_132h": dm_report,
            "per_beat_secondary": per_beat_sec,
        },
        "depth_extension_132i": {
            "author_hypothesis_preregistered": "narrative/pattern shapes sit deeper than 30% depth",
            "status_by_depth": {
                "15": "PENDING_STATES",
                "30": "SCORED",
                "50": "PENDING_STATES",
                "70": "PENDING_STATES",
                "85": "PENDING_STATES",
                "90": "PENDING_STATES",
            },
            "note": "No non-30% depth is scored until its forward-pass state files exist for the same 975 stories.",
        },
        "elapsed_s": round(time.time() - t0, 2),
    }
    report["findings"] = build_findings(report)

    out_json.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_json.with_suffix(".tmp.json")
    tmp.write_text(json.dumps(report, indent=2) + "\n")
    os.replace(tmp, out_json)
    print(f"ITEM132_DONE saved={out_json} elapsed={report['elapsed_s']}s", flush=True)
    for line in report["findings"]:
        print("  FINDING:", line, flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description="Item 132: myth229 LORO family retrieval vs declared lexical baseline family.")
    ap.add_argument("--self-test", action="store_true", help="Run pure synthetic math self-test only (touches zero real data).")
    ap.add_argument("--plato-dir", type=Path, default=PLATO_LOCAL)
    ap.add_argument("--out-json", type=Path, default=DEFAULT_OUT_JSON)
    ap.add_argument("--depth", type=int, default=30, choices=list(REGISTERED_DEPTHS))
    args = ap.parse_args()

    if args.self_test:
        run_self_test()
        return

    if args.depth != 30:
        raise SystemExit(
            f"Item 132i refusal: depth {args.depth}% states do not exist yet (PENDING_STATES). "
            "Do not score a depth until its state files exist."
        )

    run_depth30(args.plato_dir, args.out_json)


if __name__ == "__main__":
    main()
