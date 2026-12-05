#!/usr/bin/env python3
"""Archetype Probe v1.0 (Item 133 core reusable engine; 133a-133y).

Pure-NumPy + scipy.sparse reusable probe library implementing:
  - 133d: Declared 16-member lexical baseline family (word TF-IDF full, word TF-IDF
          in-domain PCA at widths 8/16/32/64/128/256, char 3-5-gram TF-IDF, char_wb
          3-5-gram TF-IDF, and mean static input embedding) with identical pipelines.
  - 133e: Cross-fitted dual kernel ridge lexical residualizer fitted strictly on text
          outside the test half (balancing word TF-IDF, char 3-5-gram TF-IDF, and
          mean static input embedding blocks with equal RMS variance), plus secondary
          head-to-head strongest-lexical comparison.
  - 133f: Fixed verdict words at 98.75% CI (Bonferroni-4, alpha = 0.05/4) and registered
          margin m = 0.10 (with 98.75% CI half-width target 0.05):
          SHOWN | CONTROL AHEAD | SHOWN ABSENT AT THE MARGIN | UNDETERMINED.
  - 133g: Cluster-level bootstrap strictly over families / tale types / chapters / works
          (NEVER resampling passages).
  - 133h: Per-model PCA-256 projection fitted strictly on the neutral corpus.
  - 133j: Memorisation loss-matched stratification helper.
  - 133l: Negative controls (shuffled labels, random labels with true group sizes,
          1,000 random orthogonal subspaces).
  - 133m: Cross-script parallel retrieval (bidirectional EN <-> TGT, within-language
          centering, zero lexical overlap, raw & lexical-residualized states).
  - 133n: Planted synthetic group signal orthogonal to the top-256 lexical subspace
          with Monte Carlo detection curve and MDE_90 calculation.
  - 133x: Unified model scorecard builder (enforcing hard Part A gate: a model that
          fails Part A receives NO Part B verdict).

Privacy firewall: ZERO corpus text is emitted to JSON, stdout, or logs.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import struct
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy import optimize, sparse

PROBE_VERSION = "v1.0"
REPO_ROOT = Path(__file__).resolve().parents[5]
PLATO_LOCAL = REPO_ROOT.parent / "bench/archetypes/fluent/plato"
SPEC8_CACHE = REPO_ROOT.parent / "exp_spec8_sec41_word_positions_cache"

CONSENSUS_MODELS = ("gemma4_e4b", "qwen35_9b", "llama31_8b", "mistral7b", "inkling2_mini")
BLIND_MODELS = ("phi4_mini", "olmo3_7b")
ALL_MODELS = CONSENSUS_MODELS + BLIND_MODELS

PCA_WIDTHS = (8, 16, 32, 64, 128, 256)
RIDGE_ALPHAS = (0.01, 0.1, 1.0, 3.0, 10.0, 30.0, 100.0, 300.0, 1000.0)

ALPHA_BONF4 = 0.05 / 4.0  # 0.0125 -> 98.75% CI (Bonferroni-4 per Item 133ac frozen design)
CI_LO_PCT = 100.0 * (ALPHA_BONF4 / 2.0)         # 0.625
CI_HI_PCT = 100.0 * (1.0 - ALPHA_BONF4 / 2.0)   # 99.375
Z_9875 = 2.497705474412374  # exact Phi^{-1}(1 - 0.05/8)

# Backward-compatible aliases for exploratory Item 132 add-ons
ALPHA_BONF3 = 0.05 / 3.0
CI_LO_PCT_9833 = 100.0 * (ALPHA_BONF3 / 2.0)
CI_HI_PCT_9833 = 100.0 * (1.0 - ALPHA_BONF3 / 2.0)
Z_9833 = 2.393979799818588
DEFAULT_MARGIN = 0.10  # Registered Item 133 margin (top-1); 98.75% CI half-width target is 0.05
DEFAULT_HALF_WIDTH_TARGET = 0.05

WORD_RE = re.compile(r"(?u)\b\w\w+\b")

CONTENT_STOPWORDS = frozenset({
    "a", "about", "above", "after", "again", "against", "all", "am", "an", "and", "any", "are", "as", "at",
    "be", "because", "been", "before", "being", "below", "between", "both", "but", "by", "can", "could",
    "did", "do", "does", "doing", "down", "during", "each", "few", "for", "from", "further", "had", "has",
    "have", "having", "he", "her", "here", "hers", "herself", "him", "himself", "his", "how", "i", "if",
    "in", "into", "is", "it", "its", "itself", "just", "me", "more", "most", "my", "myself", "no", "nor",
    "not", "now", "of", "off", "on", "once", "only", "or", "other", "our", "ours", "ourselves", "out",
    "over", "own", "same", "she", "should", "so", "some", "such", "than", "that", "the", "their", "theirs",
    "them", "themselves", "then", "there", "these", "they", "this", "those", "through", "to", "too",
    "under", "until", "up", "very", "was", "we", "were", "what", "when", "where", "which", "while", "who",
    "whom", "why", "will", "with", "would", "you", "your", "yours", "yourself", "yourselves",
})


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# ---------------------------------------------------------------------------
# 133f Verdict Words & 98.75% CI Helper (Bonferroni-4 per Amendment 3 / 133ac)
# ---------------------------------------------------------------------------

def ci_9875(arr: np.ndarray) -> List[float]:
    return [
        round(float(np.percentile(arr, CI_LO_PCT)), 6),
        round(float(np.percentile(arr, CI_HI_PCT)), 6),
    ]


def ci_9833(arr: np.ndarray) -> List[float]:
    return [
        round(float(np.percentile(arr, CI_LO_PCT_9833)), 6),
        round(float(np.percentile(arr, CI_HI_PCT_9833)), 6),
    ]


def ci_95(arr: np.ndarray) -> List[float]:
    return [
        round(float(np.percentile(arr, 2.5)), 6),
        round(float(np.percentile(arr, 97.5)), 6),
    ]


def classify_verdict_133f(
    ci: Sequence[float],
    margin: float = DEFAULT_MARGIN,
    is_privileged: bool = False,
) -> str:
    """Exact 133f verdict rules at 98.75% CI (Bonferroni-4 per 133ac):
      - SHOWN: CI entirely above 0 (ci_lo > 0)
      - CONTROL AHEAD: privileged contrast with CI entirely below 0 (ci_hi < 0)
      - SHOWN ABSENT AT THE MARGIN: otherwise, CI entirely inside [-margin, +margin]
      - UNDETERMINED: anything else
    """
    lo, hi = float(ci[0]), float(ci[1])
    if lo > 0.0:
        return "SHOWN"
    if is_privileged and hi < 0.0:
        return "CONTROL AHEAD"
    if lo >= -float(margin) and hi <= float(margin):
        return "SHOWN ABSENT AT THE MARGIN"
    return "UNDETERMINED"


# ---------------------------------------------------------------------------
# Pure-CPU safetensors static input embedding loader (zero GPU allocation)
# ---------------------------------------------------------------------------

def resolve_model_embed_specs() -> Dict[str, Dict[str, Any]]:
    home = Path.home()
    hub = home / ".cache/huggingface/hub"

    def latest_snap(repo_dir: str) -> Path:
        snaps = sorted((hub / repo_dir / "snapshots").glob("*"))
        if not snaps:
            raise FileNotFoundError(f"No snapshot under {hub / repo_dir}")
        return snaps[-1]

    return {
        "gemma4_e4b": {
            "dir": latest_snap("models--mlx-community--gemma-4-E4B-it-bf16"),
            "sf": "model-00001-of-00004.safetensors",
            "weight": "language_model.model.embed_tokens.weight",
            "scales": None, "biases": None, "bits": None, "group_size": None,
            "checkpoint_flag": "chat-tuned",
            "authorship_role": "independent",
        },
        "qwen35_9b": {
            "dir": home / ".lmstudio/models/lmstudio-community/Qwen3.5-9B-MLX-8bit",
            "sf": "model-00001-of-00002.safetensors",
            "weight": "language_model.model.embed_tokens.weight",
            "scales": "language_model.model.embed_tokens.scales",
            "biases": "language_model.model.embed_tokens.biases",
            "bits": 8, "group_size": 64,
            "checkpoint_flag": "chat-tuned",
            "authorship_role": "independent_same_family_as_verifier_qwen38_27b",
        },
        "llama31_8b": {
            "dir": latest_snap("models--mlx-community--Meta-Llama-3.1-8B-Instruct-4bit"),
            "sf": "model.safetensors",
            "weight": "model.embed_tokens.weight",
            "scales": "model.embed_tokens.scales",
            "biases": "model.embed_tokens.biases",
            "bits": 4, "group_size": 64,
            "checkpoint_flag": "chat-tuned",
            "authorship_role": "independent",
        },
        "mistral7b": {
            "dir": latest_snap("models--mlx-community--Mistral-7B-Instruct-v0.3-4bit"),
            "sf": "model.safetensors",
            "weight": "model.embed_tokens.weight",
            "scales": "model.embed_tokens.scales",
            "biases": "model.embed_tokens.biases",
            "bits": 4, "group_size": 64,
            "checkpoint_flag": "chat-tuned",
            "authorship_role": "independent",
        },
        "inkling2_mini": {
            "dir": latest_snap("models--mlx-community--Inkling-2-Mini-4bit"),
            "sf": "model-00001-of-00004.safetensors",
            "weight": "model.language_model.embed_tokens.weight",
            "scales": "model.language_model.embed_tokens.scales",
            "biases": "model.language_model.embed_tokens.biases",
            "bits": 4, "group_size": 64,
            "checkpoint_flag": "chat-tuned",
            "authorship_role": "independent",  # Deviation 4: DeepSeek V4.1 Flash is writer; Inkling 2 Mini is an ordinary scored model
        },
        "phi4_mini": {
            "dir": latest_snap("models--mlx-community--Phi-4-mini-instruct-4bit"),
            "sf": "model.safetensors",
            "weight": "model.embed_tokens.weight",
            "scales": "model.embed_tokens.scales",
            "biases": "model.embed_tokens.biases",
            "bits": 4, "group_size": 64,
            "checkpoint_flag": "chat-tuned",
            "authorship_role": "independent",
        },
        "olmo3_7b": {
            "dir": latest_snap("models--mlx-community--Olmo-3-7B-Instruct-4bit"),
            "sf": "model.safetensors",
            "weight": "model.embed_tokens.weight",
            "scales": "model.embed_tokens.scales",
            "biases": "model.embed_tokens.biases",
            "bits": 4, "group_size": 64,
            "checkpoint_flag": "chat-tuned",
            "authorship_role": "independent",
        },
    }


def _read_safetensor_rows(sf_path: Path, key: str, row_indices: Sequence[int]) -> np.ndarray:
    with open(sf_path, "rb") as f:
        hdr_len = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(hdr_len))
        meta = hdr[key]
        dtype = meta["dtype"]
        cols = int(meta["shape"][1])
        base = 8 + hdr_len + meta["data_offsets"][0]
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
    return (q.reshape(w_u32.shape[0], G, group_size) * scales_f32[:, :, None] + biases_f32[:, :, None]).reshape(
        w_u32.shape[0], D
    )


def compute_mean_static_input_embeddings(
    model_key: str,
    spec: Dict[str, Any],
    texts: Sequence[str],
) -> np.ndarray:
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(str(spec["dir"]), local_files_only=True)
    tok_ids_list: List[List[int]] = []
    uniq_set = set()
    for txt in texts:
        ids = tok.encode(txt, add_special_tokens=False)
        if not ids:
            ids = tok.encode(txt, add_special_tokens=True)
        tok_ids_list.append(ids)
        uniq_set.update(ids)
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
    X = np.empty((len(texts), emb_table.shape[1]), dtype=np.float64)
    for i, ids in enumerate(tok_ids_list):
        X[i] = emb_table[[id_to_row[t] for t in ids]].mean(axis=0)
    return X


# ---------------------------------------------------------------------------
# TF-IDF (fit strictly on train / transform on test, zero leakage!)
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
    out: List[str] = []
    for w in text.lower().split():
        s = " " + w + " "
        L = len(s)
        for n in range(n_min, n_max + 1):
            if L >= n:
                for i in range(L - n + 1):
                    out.append(s[i : i + n])
    return out


def _analyzer_fn(analyzer: str):
    if analyzer == "word":
        return _iter_word_tokens
    if analyzer == "char_3_5":
        return lambda t: _iter_char_ngrams(t, 3, 5)
    if analyzer == "char_wb_3_5":
        return lambda t: _iter_char_wb_ngrams(t, 3, 5)
    raise ValueError(f"Unknown analyzer {analyzer}")


class TfidfModel:
    """Exact sklearn-equivalent TF-IDF supporting fit(train) -> transform(test) with zero leakage."""

    def __init__(self, analyzer: str = "word"):
        self.analyzer = analyzer
        self.vocab: Dict[str, int] = {}
        self.idf: Optional[np.ndarray] = None

    def fit_transform(self, texts: Sequence[str]) -> sparse.csr_matrix:
        tok_fn = _analyzer_fn(self.analyzer)
        N = len(texts)
        vocab: Dict[str, int] = {}
        df = Counter()
        row_counters: List[Counter] = []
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
        self.vocab = vocab
        self.idf = idf
        return self._counters_to_csr(row_counters)

    def transform(self, texts: Sequence[str]) -> sparse.csr_matrix:
        assert self.idf is not None
        tok_fn = _analyzer_fn(self.analyzer)
        row_counters = [Counter(tok_fn(txt)) for txt in texts]
        return self._counters_to_csr(row_counters)

    def _counters_to_csr(self, row_counters: Sequence[Counter]) -> sparse.csr_matrix:
        assert self.idf is not None
        V = len(self.vocab)
        indptr = [0]
        indices: List[int] = []
        data: List[float] = []
        for c in row_counters:
            cols, vals = [], []
            sq = 0.0
            for term, tf in c.items():
                col = self.vocab.get(term)
                if col is None:
                    continue
                val = float(tf) * self.idf[col]
                cols.append(col)
                vals.append(val)
                sq += val * val
            inv_n = 1.0 / math.sqrt(sq) if sq > 1e-24 else 0.0
            for col, val in zip(cols, vals):
                indices.append(col)
                data.append(val * inv_n)
            indptr.append(len(indices))
        return sparse.csr_matrix(
            (np.asarray(data, dtype=np.float64), np.asarray(indices, dtype=np.int32), np.asarray(indptr, dtype=np.int32)),
            shape=(len(row_counters), V),
            dtype=np.float64,
        )


# ---------------------------------------------------------------------------
# 133h Per-Model Neutral-Corpus PCA-256 Projection
# ---------------------------------------------------------------------------

def fit_neutral_pca_256(
    plato_dir: Path = PLATO_LOCAL,
    mode: str = "story",
    d_out: int = 256,
) -> Dict[str, Tuple[np.ndarray, np.ndarray, float]]:
    """Fit each model's neutral-corpus PCA-256 strictly on Sec. 4.1 passages.jsonl.
    mode='story': uses raw_<m>.npz['tr_story'] (whole-passage token mean excl tok 0).
    mode='pts':   uses raw_<m>.npz['tr_pts'] (legacy clause-end read positions).
    """
    params: Dict[str, Tuple[np.ndarray, np.ndarray, float]] = {}
    for m in ALL_MODELS:
        with np.load(plato_dir / f"raw_{m}.npz", allow_pickle=False) as d:
            ok = d["tr_ok"].astype(bool)
            if mode == "story":
                X = d["tr_story"][ok].astype(np.float64)
            elif mode == "pts":
                # Keep points belonging to tr_ok passages
                cnts = d["tr_cnt"].astype(np.int64)
                mask_pts = np.repeat(ok, cnts)
                X = d["tr_pts"][mask_pts].astype(np.float64)
            else:
                raise ValueError(f"Unknown neutral PCA mode {mode}")
        mu = X.mean(axis=0, keepdims=True)
        Xc = X - mu
        cov = (Xc.T @ Xc) / float(len(Xc))
        vals, vecs = np.linalg.eigh(cov)
        idx = np.argsort(vals)[::-1][:d_out]
        V = vecs[:, idx]
        Z = Xc @ V
        rms = max(1e-12, float(np.sqrt(np.mean(Z ** 2))))
        params[m] = (mu, V, rms)
    return params


def project_neutral_pca(X: np.ndarray, pca_tuple: Tuple[np.ndarray, np.ndarray, float]) -> np.ndarray:
    mu, V, rms = pca_tuple
    return ((np.asarray(X, dtype=np.float64) - mu) @ V) / rms


# ---------------------------------------------------------------------------
# 133e Cross-Fitted Dual Kernel Ridge Lexical Residualizer (ZERO test leakage!)
# ---------------------------------------------------------------------------

def _center_kernel_train_test(
    K_tr: np.ndarray, K_te: np.ndarray
) -> Tuple[np.ndarray, np.ndarray, float]:
    """Exact centering of kernel blocks corresponding to X_tr - mu_tr and X_te - mu_tr,
    then scaling by 1 / mean(diag(K_tr_c)) so each lexical block has unit mean squared norm."""
    row_mean_tr = K_tr.mean(axis=1, keepdims=True)
    col_mean_tr = K_tr.mean(axis=0, keepdims=True)
    tot_mean_tr = float(K_tr.mean())
    K_tr_c = K_tr - row_mean_tr - col_mean_tr + tot_mean_tr
    K_tr_c = 0.5 * (K_tr_c + K_tr_c.T)

    # K_te_c[i, j] = (x_te_i - mu_tr)^T (x_tr_j - mu_tr)
    te_row_mean = K_te.mean(axis=1, keepdims=True)
    K_te_c = K_te - te_row_mean - col_mean_tr + tot_mean_tr

    scale = max(1e-12, float(np.mean(np.maximum(0.0, np.diag(K_tr_c)))))
    return K_tr_c / scale, K_te_c / scale, scale


def fit_and_residualize_lexical_ridge(
    texts_fit: Sequence[str],
    emb_fit: np.ndarray,
    Y_fit: np.ndarray,
    groups_fit: Sequence[Any],
    texts_eval: Sequence[str],
    emb_eval: np.ndarray,
    Y_eval: np.ndarray,
    alphas: Sequence[float] = RIDGE_ALPHAS,
    n_cv_folds: int = 5,
    seed: int = 13305,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    """Regress model states Y on the full 133d lexical family
    (word TF-IDF + char 3-5-gram TF-IDF + mean static input embedding),
    strictly fitted on (texts_fit, emb_fit, Y_fit) outside the test half.

    Returns (Y_eval_resid, Y_eval_hat, diagnostics).
    """
    # 1. Fit TF-IDF strictly on texts_fit
    tf_w = TfidfModel("word")
    Xw_fit = tf_w.fit_transform(texts_fit)
    Xw_eval = tf_w.transform(texts_eval)

    tf_c = TfidfModel("char_3_5")
    Xc_fit = tf_c.fit_transform(texts_fit)
    Xc_eval = tf_c.transform(texts_eval)

    Xe_fit = np.asarray(emb_fit, dtype=np.float64)
    Xe_eval = np.asarray(emb_eval, dtype=np.float64)

    # 2. Compute centered, equal-RMS-scaled Gram blocks (train x train and eval x train)
    Kw_tr, Kw_te, _ = _center_kernel_train_test(
        (Xw_fit @ Xw_fit.T).toarray(), (Xw_eval @ Xw_fit.T).toarray()
    )
    Kc_tr, Kc_te, _ = _center_kernel_train_test(
        (Xc_fit @ Xc_fit.T).toarray(), (Xc_eval @ Xc_fit.T).toarray()
    )
    Ke_tr, Ke_te, _ = _center_kernel_train_test(
        Xe_fit @ Xe_fit.T, Xe_eval @ Xe_fit.T
    )

    K_tr = (Kw_tr + Kc_tr + Ke_tr) / 3.0
    K_te = (Kw_te + Kc_te + Ke_te) / 3.0

    Y_tr = np.asarray(Y_fit, dtype=np.float64)
    Y_te = np.asarray(Y_eval, dtype=np.float64)
    y_mu = Y_tr.mean(axis=0, keepdims=True)
    Y_tr_c = Y_tr - y_mu
    Y_te_c = Y_te - y_mu

    # 3. Family/group-aware K-fold CV strictly inside texts_fit to pick ridge alpha
    uniq_g = sorted(set(groups_fit))
    rng = np.random.default_rng(seed)
    perm_g = list(uniq_g)
    rng.shuffle(perm_g)
    g_to_fold = {g: i % n_cv_folds for i, g in enumerate(perm_g)}
    fold_ids = np.array([g_to_fold[g] for g in groups_fit], dtype=np.int32)

    # Fast algebraically exact eigendecomposition inner CV across all alphas simultaneously
    oof_preds = {float(a): np.zeros_like(Y_tr_c) for a in alphas}
    N_tr = len(Y_tr_c)
    for fd in range(n_cv_folds):
        va = np.flatnonzero(fold_ids == fd)
        tr = np.flatnonzero(fold_ids != fd)
        if len(va) == 0 or len(tr) == 0:
            continue
        K_tt = K_tr[np.ix_(tr, tr)]
        K_vt = K_tr[np.ix_(va, tr)]
        evals, evecs = np.linalg.eigh(K_tt)
        evals = np.maximum(0.0, evals)
        UtY = evecs.T @ Y_tr_c[tr]  # (n_tr, D)
        KvtU = K_vt @ evecs         # (n_va, n_tr)
        for alpha in alphas:
            a = float(alpha)
            oof_preds[a][va] = KvtU @ (UtY / (evals + a)[:, None])

    den = max(1e-12, float(np.sum(Y_tr_c ** 2)))
    cv_r2_by_alpha = {
        a: 1.0 - float(np.sum((Y_tr_c - oof_preds[a]) ** 2)) / den
        for a in oof_preds
    }
    best_alpha = max(cv_r2_by_alpha.keys(), key=lambda a: cv_r2_by_alpha[a])

    # 4. Refit on full texts_fit and predict Y_eval
    A_full = K_tr + best_alpha * np.eye(N_tr, dtype=np.float64)
    W_full = np.linalg.solve(A_full, Y_tr_c)
    Y_eval_hat = y_mu + (K_te @ W_full)
    Y_eval_resid = Y_te - Y_eval_hat

    # Compute out-of-sample lexical R2_frob on Y_eval (centered on eval mean for true eval variance share)
    Y_te_ec = Y_te - Y_te.mean(axis=0, keepdims=True)
    R_te_ec = Y_eval_resid - Y_eval_resid.mean(axis=0, keepdims=True)
    eval_r2 = 1.0 - float(np.sum(R_te_ec ** 2)) / max(1e-12, float(np.sum(Y_te_ec ** 2)))

    diag = {
        "n_fit": int(N_tr),
        "n_eval": int(len(Y_te)),
        "word_vocab_fit": int(len(tf_w.vocab)),
        "char_vocab_fit": int(len(tf_c.vocab)),
        "best_alpha": float(best_alpha),
        "cv_r2_frob_fit": round(float(cv_r2_by_alpha[best_alpha]), 6),
        "eval_lexical_r2_frob": round(float(eval_r2), 6),
        "eval_residual_var_share": round(float(1.0 - eval_r2), 6),
    }
    return Y_eval_resid, Y_eval_hat, diag


# ---------------------------------------------------------------------------
# Gram-Matrix LORO Retrieval, Cross-Script Retrieval, & Cluster Bootstrap
# ---------------------------------------------------------------------------

def centered_gram(X: Any, center: bool = True) -> np.ndarray:
    if sparse.issparse(X):
        G = (X @ X.T).toarray().astype(np.float64)
    else:
        Xd = np.asarray(X, dtype=np.float64)
        G = Xd @ Xd.T
    if center:
        G = G - G.mean(axis=1, keepdims=True) - G.mean(axis=0, keepdims=True) + float(G.mean())
    return 0.5 * (G + G.T)


def gram_pca_coords(G_centered: np.ndarray, widths: Sequence[int]) -> Dict[int, np.ndarray]:
    N = G_centered.shape[0]
    evals, evecs = np.linalg.eigh(G_centered)
    order = np.argsort(evals)[::-1]
    evals = np.maximum(0.0, evals[order])
    evecs = evecs[:, order]
    s = np.sqrt(evals)
    return {int(w): evecs[:, : min(int(w), N - 1)] * s[: min(int(w), N - 1)][None, :] for w in widths}


def eval_loro_from_gram(G: np.ndarray, fam_codes: np.ndarray, F: int) -> Dict[str, Any]:
    N = G.shape[0]
    counts = np.bincount(fam_codes, minlength=F).astype(np.float64)
    assert np.all(counts >= 2.0), "Every family must have >= 2 items"
    M = np.zeros((N, F), dtype=np.float64)
    M[np.arange(N), fam_codes] = 1.0
    S_sum = G @ M
    fam_sum_sq = np.einsum("ij,ij->j", M, S_sum)
    proto_norm = np.sqrt(np.maximum(0.0, fam_sum_sq)) / counts
    diag_g = np.diag(G)
    x_norm = np.sqrt(np.maximum(0.0, diag_g))
    denom = x_norm[:, None] * proto_norm[None, :]
    sims = np.where(denom > 1e-12, (S_sum / counts[None, :]) / np.maximum(1e-12, denom), 0.0)

    own_sum = S_sum[np.arange(N), fam_codes]
    own_n = counts[fam_codes]
    lo_dot = (own_sum - diag_g) / (own_n - 1.0)
    lo_sq = fam_sum_sq[fam_codes] - 2.0 * own_sum + diag_g
    lo_norm = np.sqrt(np.maximum(0.0, lo_sq)) / (own_n - 1.0)
    lo_denom = x_norm * lo_norm
    same_cos = np.where(lo_denom > 1e-12, lo_dot / np.maximum(1e-12, lo_denom), 0.0)
    sims[np.arange(N), fam_codes] = same_cos

    diff_mat = sims - same_cos[:, None]
    sb = np.sum(diff_mat > 1e-12, axis=1)
    ti = np.sum(np.abs(diff_mat) <= 1e-12, axis=1)
    t1 = np.where(sb == 0, 1.0 / ti, 0.0)
    t5 = np.where(sb < 5, np.minimum(1.0, (5.0 - sb) / ti), 0.0)
    return {"top1": float(t1.mean()), "top5": float(t5.mean()), "top1_vec": t1, "top5_vec": t5, "sims": sims}


def score_loro_sim_matrix(sims: np.ndarray, fam_codes: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Compute tie-safe Top-1 and Top-5 credit vectors from any (N, F) query-to-family score matrix."""
    own = sims[np.arange(len(fam_codes)), fam_codes]
    dm = sims - own[:, None]
    sb = np.sum(dm > 1e-12, axis=1)
    ti = np.sum(np.abs(dm) <= 1e-12, axis=1)
    t1 = np.where(sb == 0, 1.0 / ti, 0.0)
    t5 = np.where(sb < 5, np.minimum(1.0, (5.0 - sb) / ti), 0.0)
    return t1, t5


def eval_nested_cv_fusion_132l(
    sims_lex: np.ndarray,
    sims_mod: np.ndarray,
    fam_codes: np.ndarray,
    F: int,
    boot_draws: np.ndarray,
    n_folds: int = 5,
    seed: int = 13212,
    weight_grid: Sequence[float] = tuple(round(0.05 * i, 2) for i in range(21)),
) -> Dict[str, Any]:
    """132l / 133p-3: Summed row-z-scored similarities (1 - w)*Z_lex + w*Z_mod with weight w
    selected by family-grouped nested cross-validation so NO test family informs w."""
    def row_z(S: np.ndarray) -> np.ndarray:
        mu = S.mean(axis=1, keepdims=True)
        sd = S.std(axis=1, keepdims=True)
        return np.where(sd > 1e-12, (S - mu) / np.maximum(1e-12, sd), 0.0)

    Zl = row_z(sims_lex)
    Zm = row_z(sims_mod)

    rng = np.random.default_rng(seed)
    perm_f = rng.permutation(F)
    f_to_fold = np.empty(F, dtype=np.int32)
    for idx, f in enumerate(perm_f):
        f_to_fold[f] = idx % n_folds
    row_folds = f_to_fold[fam_codes]

    N = len(fam_codes)
    fus_t1 = np.zeros(N, dtype=np.float64)
    fus_t5 = np.zeros(N, dtype=np.float64)
    chosen_ws: List[float] = []

    for fd in range(n_folds):
        va = np.flatnonzero(row_folds == fd)
        tr = np.flatnonzero(row_folds != fd)
        best_w = 0.0
        best_score = -1.0
        for w in weight_grid:
            S_tr = (1.0 - w) * Zl[tr] + w * Zm[tr]
            t1_tr, t5_tr = score_loro_sim_matrix(S_tr, fam_codes[tr])
            sc = float(t1_tr.mean()) + 1e-6 * float(t5_tr.mean())
            if sc > best_score + 1e-12:
                best_score = sc
                best_w = float(w)
        chosen_ws.append(best_w)
        S_va = (1.0 - best_w) * Zl[va] + best_w * Zm[va]
        t1_va, t5_va = score_loro_sim_matrix(S_va, fam_codes[va])
        fus_t1[va] = t1_va
        fus_t5[va] = t5_va

    lex_t1, lex_t5 = score_loro_sim_matrix(sims_lex, fam_codes)
    b_fus = cluster_bootstrap_mean(fus_t1, fam_codes, F, boot_draws)
    b_lex = cluster_bootstrap_mean(lex_t1, fam_codes, F, boot_draws)
    b_diff = b_fus - b_lex
    b_fus5 = cluster_bootstrap_mean(fus_t5, fam_codes, F, boot_draws)
    b_lex5 = cluster_bootstrap_mean(lex_t5, fam_codes, F, boot_draws)

    return {
        "fusion_top1": round(float(fus_t1.mean()), 6),
        "fusion_top1_ci95": ci_95(b_fus),
        "fusion_top1_ci9833": ci_9833(b_fus),
        "lexical_top1": round(float(lex_t1.mean()), 6),
        "fusion_minus_lex_top1": round(float(fus_t1.mean() - lex_t1.mean()), 6),
        "fusion_minus_lex_top1_ci95": ci_95(b_diff),
        "fusion_minus_lex_top1_ci9833": ci_9833(b_diff),
        "fusion_top5": round(float(fus_t5.mean()), 6),
        "fusion_minus_lex_top5": round(float(fus_t5.mean() - lex_t5.mean()), 6),
        "fusion_minus_lex_top5_ci95": ci_95(b_fus5 - b_lex5),
        "chosen_weights_by_fold": chosen_ws,
        "mean_chosen_weight": round(float(np.mean(chosen_ws)), 4),
    }


# ---------------------------------------------------------------------------
# Item 133 Deviation 1: D1-a Words-Only Pseudo-Models & D1-d Lexical-Family Fusion
# ---------------------------------------------------------------------------

def _term_hashed_rp_matrix(vocab: Dict[str, int], d_out: int, seed_tag: str) -> np.ndarray:
    """Build a deterministic term-hashed Gaussian random projection matrix R (V, d_out)
    where each row depends ONLY on the term string and seed_tag (zero vocab-order dependence,
    zero cross-split leakage)."""
    V = len(vocab)
    R = np.empty((V, d_out), dtype=np.float64)
    scale = 1.0 / math.sqrt(float(d_out))
    for term, col in vocab.items():
        digest = hashlib.blake2b(f"{seed_tag}:{term}".encode("utf-8"), digest_size=8).digest()
        term_seed = int.from_bytes(digest, "little")
        R[col] = np.random.default_rng(term_seed).normal(0.0, scale, size=d_out)
    return R


def build_words_only_pseudo_models_d1a(
    texts: Sequence[str],
    static_embs: Dict[str, np.ndarray],
    d_out: int = 256,
    seed_word: str = "item133_d1a_word_rp256_v1",
    seed_char: str = "item133_d1a_char_rp256_v1",
    seed_tanh: int = 13353,
) -> Dict[str, np.ndarray]:
    """D1-a declared words-only pseudo-models (each 256-dim, passed through the identical
    133e residual pipeline as real neural models):
      (i)   pseudo_word_tfidf_rp256: full-vocab word TF-IDF under one fixed random projection to 256
      (ii)  pseudo_char_3_5_tfidf_rp256: char 3-5-gram TF-IDF under one fixed random projection to 256
      (iii) pseudo_static_emb_tanh256_<m>: mean static input embedding through one fixed random
            2-layer tanh network (D -> 512 -> tanh -> 512 -> tanh -> 256)
    """
    out: Dict[str, np.ndarray] = {}

    # (i) Word TF-IDF fixed random projection to 256
    tf_w = TfidfModel("word")
    Xw = tf_w.fit_transform(texts)
    Rw = _term_hashed_rp_matrix(tf_w.vocab, d_out, seed_word)
    out["pseudo_word_tfidf_rp256"] = np.asarray(Xw @ Rw, dtype=np.float64)

    # (ii) Char 3-5-gram TF-IDF fixed random projection to 256
    tf_c = TfidfModel("char_3_5")
    Xc = tf_c.fit_transform(texts)
    Rc = _term_hashed_rp_matrix(tf_c.vocab, d_out, seed_char)
    out["pseudo_char_3_5_tfidf_rp256"] = np.asarray(Xc @ Rc, dtype=np.float64)

    # (iii) Fixed random 2-layer tanh MLP on mean static input embeddings (one per model)
    for m_idx, (mname, Xe) in enumerate(sorted(static_embs.items())):
        X = np.asarray(Xe, dtype=np.float64)
        Xc_e = X - X.mean(axis=0, keepdims=True)
        rms = max(1e-12, float(np.sqrt(np.mean(Xc_e ** 2))))
        Xn = Xc_e / rms
        D = Xn.shape[1]
        rng = np.random.default_rng(seed_tanh + m_idx)
        W1 = rng.normal(0.0, 1.0 / math.sqrt(D), size=(D, 512))
        b1 = rng.normal(0.0, 0.1, size=(1, 512))
        W2 = rng.normal(0.0, 1.0 / math.sqrt(512.0), size=(512, 512))
        b2 = rng.normal(0.0, 0.1, size=(1, 512))
        W3 = rng.normal(0.0, 1.0 / math.sqrt(512.0), size=(512, d_out))
        b3 = rng.normal(0.0, 0.1, size=(1, d_out))
        h1 = np.tanh(Xn @ W1 + b1)
        h2 = np.tanh(h1 @ W2 + b2)
        out[f"pseudo_static_emb_tanh256_{mname}"] = h2 @ W3 + b3

    return out


def _fit_convex_sim_fusion_weights(
    Z_stack_tr: np.ndarray,
    fam_codes_tr: np.ndarray,
    l2_reg: float = 1.0,
) -> np.ndarray:
    """Fit non-negative weights w (M,) minimizing L2-regularized multi-class cross-entropy
    over combined row-z-scored similarity matrices sum_k w_k Z_k[i, c]. Strictly convex."""
    from scipy.optimize import minimize

    M, N, F = Z_stack_tr.shape
    rows_idx = np.arange(N)

    def loss_and_grad(w: np.ndarray) -> Tuple[float, np.ndarray]:
        logits = np.tensordot(w, Z_stack_tr, axes=(0, 0))  # (N, F)
        logits_max = logits.max(axis=1, keepdims=True)
        exp_l = np.exp(logits - logits_max)
        sum_exp = exp_l.sum(axis=1, keepdims=True)
        probs = exp_l / sum_exp
        # CE loss
        own_logp = (logits[rows_idx, fam_codes_tr] - logits_max[:, 0]) - np.log(sum_exp[:, 0])
        loss = -float(own_logp.mean()) + 0.5 * l2_reg * float(np.sum(w * w))
        # Gradient wrt logits: (probs - Y_onehot) / N
        dlogits = probs
        dlogits[rows_idx, fam_codes_tr] -= 1.0
        dlogits /= float(N)
        grad = np.tensordot(Z_stack_tr, dlogits, axes=([1, 2], [0, 1])) + l2_reg * w
        return loss, grad

    w0 = np.full(M, 1.0 / float(M), dtype=np.float64)
    res = minimize(
        loss_and_grad,
        w0,
        jac=True,
        method="L-BFGS-B",
        bounds=[(0.0, None)] * M,
        options={"maxiter": 150, "ftol": 1e-9},
    )
    return np.maximum(0.0, res.x)


def eval_multi_sim_nested_cv_fusion_d1d(
    sims_dict: Dict[str, np.ndarray],
    fam_codes: np.ndarray,
    F: int,
    boot_draws: np.ndarray,
    n_folds: int = 5,
    seed: int = 13354,
    reg_grid: Sequence[float] = (0.05, 0.25, 1.0, 5.0, 20.0),
) -> Dict[str, Any]:
    """D1-d: Nested family-grouped CV fusion over an arbitrary dictionary of (N, F) similarity
    matrices (e.g. the whole 16-member lexical family alone, OR lexical family + model).
    Every outer fold selects l2_reg and non-negative weights STRICTLY on the other 4 family folds."""
    names = list(sims_dict.keys())
    M = len(names)
    N = len(fam_codes)

    def row_z(S: np.ndarray) -> np.ndarray:
        mu = S.mean(axis=1, keepdims=True)
        sd = S.std(axis=1, keepdims=True)
        return np.where(sd > 1e-12, (S - mu) / np.maximum(1e-12, sd), 0.0)

    Z_stack = np.stack([row_z(sims_dict[k]) for k in names], axis=0)  # (M, N, F)

    rng = np.random.default_rng(seed)
    perm_f = rng.permutation(F)
    f_to_fold = np.empty(F, dtype=np.int32)
    for idx, f in enumerate(perm_f):
        f_to_fold[f] = idx % n_folds
    row_folds = f_to_fold[fam_codes]

    oof_t1 = np.zeros(N, dtype=np.float64)
    oof_t5 = np.zeros(N, dtype=np.float64)
    fold_weights: List[np.ndarray] = []
    chosen_regs: List[float] = []

    for fd in range(n_folds):
        va = np.flatnonzero(row_folds == fd)
        tr = np.flatnonzero(row_folds != fd)
        tr_folds = row_folds[tr]
        inner_fold_vals = sorted(set(tr_folds.tolist()))

        # Inner CV strictly inside tr to select l2_reg
        best_reg = float(reg_grid[0])
        best_inner_t1 = -1.0
        for reg in reg_grid:
            in_t1 = np.zeros(len(tr), dtype=np.float64)
            for ifd in inner_fold_vals:
                iva = np.flatnonzero(tr_folds == ifd)
                itr = np.flatnonzero(tr_folds != ifd)
                w_in = _fit_convex_sim_fusion_weights(Z_stack[:, tr[itr], :], fam_codes[tr[itr]], l2_reg=float(reg))
                S_iva = np.tensordot(w_in, Z_stack[:, tr[iva], :], axes=(0, 0))
                t1_iva, _ = score_loro_sim_matrix(S_iva, fam_codes[tr[iva]])
                in_t1[iva] = t1_iva
            sc = float(in_t1.mean())
            if sc > best_inner_t1 + 1e-12:
                best_inner_t1 = sc
                best_reg = float(reg)

        w_fd = _fit_convex_sim_fusion_weights(Z_stack[:, tr, :], fam_codes[tr], l2_reg=best_reg)
        chosen_regs.append(best_reg)
        w_norm = w_fd / max(1e-12, float(w_fd.sum()))
        fold_weights.append(w_norm)
        S_va = np.tensordot(w_fd, Z_stack[:, va, :], axes=(0, 0))
        t1_va, t5_va = score_loro_sim_matrix(S_va, fam_codes[va])
        oof_t1[va] = t1_va
        oof_t5[va] = t5_va

    b1 = cluster_bootstrap_mean(oof_t1, fam_codes, F, boot_draws)
    b5 = cluster_bootstrap_mean(oof_t5, fam_codes, F, boot_draws)
    mean_w = np.mean(np.stack(fold_weights, axis=0), axis=0)
    return {
        "member_names": names,
        "top1": round(float(oof_t1.mean()), 6),
        "top1_ci95": ci_95(b1),
        "top1_ci9875": ci_9875(b1),
        "top5": round(float(oof_t5.mean()), 6),
        "top5_ci95": ci_95(b5),
        "chosen_regs_by_fold": chosen_regs,
        "mean_normalized_weights": {k: round(float(w), 4) for k, w in zip(names, mean_w)},
        "_boot_t1": b1,
        "_boot_t5": b5,
        "_oof_t1": oof_t1,
    }


def fit_and_apply_selection_to_test_fusion_d2a(
    sel_sims_dict: Dict[str, np.ndarray],
    sel_fam_codes: np.ndarray,
    sel_F: int,
    test_sims_dict: Dict[str, np.ndarray],
    test_fam_codes: np.ndarray,
    test_F: int,
    test_boot_draws: np.ndarray,
    n_cv_folds: int = 5,
    seed: int = 13355,
    reg_grid: Sequence[float] = (0.05, 0.25, 1.0, 5.0, 20.0),
) -> Dict[str, Any]:
    """D2-a confirmatory protocol: choose L2 regularization via family-grouped CV strictly on the
    selection half, fit convex non-negative weights strictly on the selection half, and apply ONCE
    to the held-out test half (zero test-half information in weight selection)."""
    names = list(sel_sims_dict.keys())
    assert list(test_sims_dict.keys()) == names

    def row_z(S: np.ndarray) -> np.ndarray:
        mu = S.mean(axis=1, keepdims=True)
        sd = S.std(axis=1, keepdims=True)
        return np.where(sd > 1e-12, (S - mu) / np.maximum(1e-12, sd), 0.0)

    Z_sel = np.stack([row_z(sel_sims_dict[k]) for k in names], axis=0)
    Z_test = np.stack([row_z(test_sims_dict[k]) for k in names], axis=0)

    rng = np.random.default_rng(seed)
    perm_f = rng.permutation(sel_F)
    f_to_fold = np.empty(sel_F, dtype=np.int32)
    for idx, f in enumerate(perm_f):
        f_to_fold[f] = idx % n_cv_folds
    sel_row_folds = f_to_fold[sel_fam_codes]

    best_reg = float(reg_grid[0])
    best_cv_t1 = -1.0
    for reg in reg_grid:
        cv_t1 = np.zeros(len(sel_fam_codes), dtype=np.float64)
        for fd in range(n_cv_folds):
            va = np.flatnonzero(sel_row_folds == fd)
            tr = np.flatnonzero(sel_row_folds != fd)
            w_in = _fit_convex_sim_fusion_weights(Z_sel[:, tr, :], sel_fam_codes[tr], l2_reg=float(reg))
            S_va = np.tensordot(w_in, Z_sel[:, va, :], axes=(0, 0))
            t1_va, _ = score_loro_sim_matrix(S_va, sel_fam_codes[va])
            cv_t1[va] = t1_va
        sc = float(cv_t1.mean())
        if sc > best_cv_t1 + 1e-12:
            best_cv_t1 = sc
            best_reg = float(reg)

    w_sel = _fit_convex_sim_fusion_weights(Z_sel, sel_fam_codes, l2_reg=best_reg)
    w_norm = w_sel / max(1e-12, float(w_sel.sum()))
    S_test = np.tensordot(w_sel, Z_test, axes=(0, 0))
    t1_test, t5_test = score_loro_sim_matrix(S_test, test_fam_codes)
    b1 = cluster_bootstrap_mean(t1_test, test_fam_codes, test_F, test_boot_draws)
    b5 = cluster_bootstrap_mean(t5_test, test_fam_codes, test_F, test_boot_draws)
    return {
        "member_names": names,
        "selected_l2_reg": best_reg,
        "selection_cv_top1": round(best_cv_t1, 6),
        "test_top1": round(float(t1_test.mean()), 6),
        "test_top1_ci95": ci_95(b1),
        "test_top1_ci9875": ci_9875(b1),
        "test_top5": round(float(t5_test.mean()), 6),
        "test_top5_ci95": ci_95(b5),
        "normalized_weights": {k: round(float(w), 4) for k, w in zip(names, w_norm)},
        "_boot_t1": b1,
        "_boot_t5": b5,
        "_test_t1_vec": t1_test,
    }


def eval_cross_script_retrieval(
    X_a: Any, X_b: Any, center_within_lang: bool = True
) -> Dict[str, Any]:
    """Exact tie-safe bidirectional 1-of-M cross-script retrieval (A -> B and B -> A).
    Works identically on dense float64 arrays and sparse CSR TF-IDF matrices.
    """
    if sparse.issparse(X_a):
        S = (X_a @ X_b.T).toarray().astype(np.float64)
        na = np.asarray(X_a.multiply(X_a).sum(axis=1)).ravel()
        nb = np.asarray(X_b.multiply(X_b).sum(axis=1)).ravel()
        if center_within_lang:
            # Exact centered cross-dot: (A - mu_A)(B - mu_B)^T = A B^T - rowmean - colmean + totmean
            # Exact centered norms: ||a_i - mu_A||^2 = diag(A A^T - rowmean - colmean + totmean)
            Ga = centered_gram(X_a, center=True)
            Gb = centered_gram(X_b, center=True)
            na = np.maximum(0.0, np.diag(Ga))
            nb = np.maximum(0.0, np.diag(Gb))
            S = S - S.mean(axis=1, keepdims=True) - S.mean(axis=0, keepdims=True) + float(S.mean())
    else:
        A = np.asarray(X_a, dtype=np.float64)
        B = np.asarray(X_b, dtype=np.float64)
        if center_within_lang:
            A = A - A.mean(axis=0, keepdims=True)
            B = B - B.mean(axis=0, keepdims=True)
        S = A @ B.T
        na = np.sum(A * A, axis=1)
        nb = np.sum(B * B, axis=1)

    denom = np.sqrt(np.maximum(0.0, na))[:, None] * np.sqrt(np.maximum(0.0, nb))[None, :]
    cos = np.where(denom > 1e-12, S / np.maximum(1e-12, denom), 0.0)

    def score_dir(C: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        own = np.diag(C)
        dm = C - own[:, None]
        sb = np.sum(dm > 1e-12, axis=1)
        ti = np.sum(np.abs(dm) <= 1e-12, axis=1)
        t1 = np.where(sb == 0, 1.0 / ti, 0.0)
        t5 = np.where(sb < 5, np.minimum(1.0, (5.0 - sb) / ti), 0.0)
        return t1, t5

    t1_ab, t5_ab = score_dir(cos)
    t1_ba, t5_ba = score_dir(cos.T)
    t1_bi = 0.5 * (t1_ab + t1_ba)
    t5_bi = 0.5 * (t5_ab + t5_ba)
    return {
        "top1_ab": float(t1_ab.mean()),
        "top1_ba": float(t1_ba.mean()),
        "top1_mean": float(t1_bi.mean()),
        "top5_mean": float(t5_bi.mean()),
        "top1_pair_vec": t1_bi,
        "top5_pair_vec": t5_bi,
        "cos_matrix": cos,
        "n_pairs": int(cos.shape[0]),
        "chance_top1": round(1.0 / cos.shape[0], 6),
    }


def _fit_convex_cross_script_fusion_weights(
    Z_ab: np.ndarray,
    Z_ba: np.ndarray,
    l2_reg: float = 1.0,
) -> np.ndarray:
    """Fit non-negative convex fusion weights on bidirectional (M, M) cross-script similarity matrices
    where the unique true match for row i is column i (diagonal). Uses smooth cross-entropy + L2."""
    K, M, _ = Z_ab.shape
    Z_all = np.concatenate([Z_ab, Z_ba], axis=1)  # (K, 2*M, M)
    targets = np.concatenate([np.arange(M), np.arange(M)], axis=0)
    N_rows = 2 * M

    def loss_and_grad(w: np.ndarray) -> Tuple[float, np.ndarray]:
        S = np.tensordot(w, Z_all, axes=(0, 0))  # (2M, M)
        S_shift = S - S.max(axis=1, keepdims=True)
        E = np.exp(S_shift)
        P = E / np.maximum(1e-30, E.sum(axis=1, keepdims=True))
        nll = -float(np.mean(np.log(np.maximum(1e-30, P[np.arange(N_rows), targets]))))
        P_diff = P.copy()
        P_diff[np.arange(N_rows), targets] -= 1.0
        P_diff /= float(N_rows)
        grad = np.einsum("kij,ij->k", Z_all, P_diff)
        loss = nll + 0.5 * l2_reg * float(np.sum(w * w))
        grad = grad + l2_reg * w
        return loss, grad

    w0 = np.full(K, 1.0 / max(1, K), dtype=np.float64)
    res = optimize.minimize(
        loss_and_grad, w0, jac=True, method="L-BFGS-B", bounds=[(0.0, 10.0)] * K, options={"maxiter": 120}
    )
    w = np.maximum(0.0, res.x)
    if float(w.sum()) <= 1e-12:
        w = np.full(K, 1.0 / max(1, K), dtype=np.float64)
    return w


def fit_and_apply_cross_script_fusion_d2a(
    sel_cos_dict: Dict[str, np.ndarray],
    sel_ch_codes: np.ndarray,
    sel_n_ch: int,
    test_cos_dict: Dict[str, np.ndarray],
    test_ch_codes: np.ndarray,
    test_n_ch: int,
    test_boot_draws: np.ndarray,
    n_cv_folds: int = 5,
    seed: int = 13359,
    reg_grid: Sequence[float] = (0.05, 0.25, 1.0, 5.0, 20.0),
) -> Dict[str, Any]:
    """D2-a confirmatory protocol on cross-script retrieval (133m): choose L2 reg via chapter-grouped
    CV strictly on the selection half, fit convex weights strictly on the selection half, and apply
    ONCE to the held-out test half (zero test-half leakage)."""
    names = list(sel_cos_dict.keys())
    assert list(test_cos_dict.keys()) == names

    def row_z(S: np.ndarray) -> np.ndarray:
        mu = S.mean(axis=1, keepdims=True)
        sd = S.std(axis=1, keepdims=True)
        return np.where(sd > 1e-12, (S - mu) / np.maximum(1e-12, sd), 0.0)

    def _dir(A: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        own = np.diag(A)
        dm = A - own[:, None]
        sb = np.sum(dm > 1e-12, axis=1)
        ti = np.sum(np.abs(dm) <= 1e-12, axis=1)
        return np.where(sb == 0, 1.0 / ti, 0.0), np.where(sb < 5, np.minimum(1.0, (5.0 - sb) / ti), 0.0)

    Z_sel_ab = np.stack([row_z(sel_cos_dict[k]) for k in names], axis=0)
    Z_sel_ba = np.stack([row_z(sel_cos_dict[k].T) for k in names], axis=0)
    Z_te_ab = np.stack([row_z(test_cos_dict[k]) for k in names], axis=0)
    Z_te_ba = np.stack([row_z(test_cos_dict[k].T) for k in names], axis=0)

    rng = np.random.default_rng(seed)
    n_f = min(n_cv_folds, max(2, sel_n_ch))
    perm_c = rng.permutation(sel_n_ch)
    c_to_fold = np.empty(sel_n_ch, dtype=np.int32)
    for idx, c in enumerate(perm_c):
        c_to_fold[c] = idx % n_f
    row_folds = c_to_fold[sel_ch_codes]

    best_reg = float(reg_grid[0])
    best_cv_t1 = -1.0
    for reg in reg_grid:
        cv_scores = []
        for fd in range(n_f):
            tr = np.flatnonzero(row_folds != fd)
            va = np.flatnonzero(row_folds == fd)
            if len(tr) < 4 or len(va) < 2:
                continue
            # Fit on train submatrix, score on validation rows against full selection pool
            w_in = _fit_convex_cross_script_fusion_weights(
                Z_sel_ab[:, np.ix_(tr, tr)[0], np.ix_(tr, tr)[1]],
                Z_sel_ba[:, np.ix_(tr, tr)[0], np.ix_(tr, tr)[1]],
                l2_reg=float(reg),
            )
            S_ab = np.tensordot(w_in, Z_sel_ab, axes=(0, 0))
            S_ba = np.tensordot(w_in, Z_sel_ba, axes=(0, 0))
            t1_a, _ = _dir(S_ab)
            t1_b, _ = _dir(S_ba)
            t1_bi = 0.5 * (t1_a + t1_b)
            cv_scores.extend(t1_bi[va].tolist())
        sc = float(np.mean(cv_scores)) if cv_scores else 0.0
        if sc > best_cv_t1 + 1e-12:
            best_cv_t1 = sc
            best_reg = float(reg)

    w_sel = _fit_convex_cross_script_fusion_weights(Z_sel_ab, Z_sel_ba, l2_reg=best_reg)
    w_norm = w_sel / max(1e-12, float(w_sel.sum()))
    S_te_ab = np.tensordot(w_sel, Z_te_ab, axes=(0, 0))
    S_te_ba = np.tensordot(w_sel, Z_te_ba, axes=(0, 0))
    t1a, t5a = _dir(S_te_ab)
    t1b, t5b = _dir(S_te_ba)
    t1_te = 0.5 * (t1a + t1b)
    t5_te = 0.5 * (t5a + t5b)
    b1 = cluster_bootstrap_mean(t1_te, test_ch_codes, test_n_ch, test_boot_draws)
    return {
        "member_names": names,
        "selected_l2_reg": best_reg,
        "selection_cv_top1": round(best_cv_t1, 6),
        "test_top1": round(float(t1_te.mean()), 6),
        "test_top1_ci95": ci_95(b1),
        "test_top1_ci9875": ci_9875(b1),
        "test_top5": round(float(t5_te.mean()), 6),
        "normalized_weights": {k: round(float(w), 4) for k, w in zip(names, w_norm)},
        "_boot_t1": b1,
        "_test_t1_vec": t1_te,
    }


def make_cluster_bootstrap_draws(n_clusters: int, n_boot: int, seed: int) -> np.ndarray:
    return np.random.default_rng(seed).integers(0, n_clusters, size=(n_boot, n_clusters), dtype=np.int32)


def cluster_bootstrap_mean(
    item_scores: np.ndarray, cluster_codes: np.ndarray, n_clusters: int, draws: np.ndarray
) -> np.ndarray:
    c_sums = np.bincount(cluster_codes, weights=item_scores, minlength=n_clusters).astype(np.float64)
    c_cnts = np.bincount(cluster_codes, minlength=n_clusters).astype(np.float64)
    return c_sums[draws].sum(axis=1) / np.maximum(1.0, c_cnts[draws].sum(axis=1))


# ---------------------------------------------------------------------------
# 133j Memorisation Loss-Matched Stratification Helper
# ---------------------------------------------------------------------------

def loss_matched_privileged_diff(
    scores_a: np.ndarray,
    nll_a: np.ndarray,
    clusters_a: np.ndarray,
    scores_b: np.ndarray,
    nll_b: np.ndarray,
    clusters_b: np.ndarray,
    n_strata: int = 4,
    n_boot: int = 2000,
    seed: int = 13310,
) -> Dict[str, Any]:
    """Compute privileged difference (A - B) stratified within equal-frequency NLL bins
    shared across A and B, resampling strictly at the cluster level (133g, 133j)."""
    all_nll = np.concatenate([nll_a, nll_b])
    edges = np.quantile(all_nll, np.linspace(0.0, 1.0, n_strata + 1))
    edges[0] -= 1e-9
    edges[-1] += 1e-9

    uniq_a = sorted(set(clusters_a.tolist()))
    uniq_b = sorted(set(clusters_b.tolist()))
    ca = np.array([uniq_a.index(c) for c in clusters_a.tolist()], dtype=np.int32)
    cb = np.array([uniq_b.index(c) for c in clusters_b.tolist()], dtype=np.int32)
    da = make_cluster_bootstrap_draws(len(uniq_a), n_boot, seed)
    db = make_cluster_bootstrap_draws(len(uniq_b), n_boot, seed + 1)

    strata_out = []
    boot_weighted = np.zeros(n_boot, dtype=np.float64)
    tot_w = 0.0
    for s in range(n_strata):
        ma = (nll_a > edges[s]) & (nll_a <= edges[s + 1])
        mb = (nll_b > edges[s]) & (nll_b <= edges[s + 1])
        if ma.sum() < 5 or mb.sum() < 5:
            continue
        w = float(min(ma.sum(), mb.sum()))
        # Cluster-bootstrap inside stratum using indicator weights
        sa_sum = np.bincount(ca[ma], weights=scores_a[ma], minlength=len(uniq_a))
        sa_cnt = np.bincount(ca[ma], minlength=len(uniq_a)).astype(np.float64)
        sb_sum = np.bincount(cb[mb], weights=scores_b[mb], minlength=len(uniq_b))
        sb_cnt = np.bincount(cb[mb], minlength=len(uniq_b)).astype(np.float64)
        ba = sa_sum[da].sum(axis=1) / np.maximum(1.0, sa_cnt[da].sum(axis=1))
        bb = sb_sum[db].sum(axis=1) / np.maximum(1.0, sb_cnt[db].sum(axis=1))
        diff_s = float(scores_a[ma].mean() - scores_b[mb].mean())
        strata_out.append({
            "stratum": s,
            "nll_range": [round(float(edges[s]), 4), round(float(edges[s + 1]), 4)],
            "n_a": int(ma.sum()), "n_b": int(mb.sum()),
            "diff": round(diff_s, 6),
            "ci9875": ci_9875(ba - bb),
        })
        boot_weighted += w * (ba - bb)
        tot_w += w

    pt = sum(st["diff"] * min(st["n_a"], st["n_b"]) for st in strata_out) / max(1.0, tot_w)
    boot_avg = boot_weighted / max(1.0, tot_w)
    return {
        "n_strata_used": len(strata_out),
        "weighted_diff": round(float(pt), 6),
        "weighted_ci9875": ci_9875(boot_avg),
        "strata": strata_out,
    }


# ---------------------------------------------------------------------------
# 133l Negative Controls (shuffled, random true-size groups, 1,000 rand subspaces)
# ---------------------------------------------------------------------------

def run_negative_controls_133l(
    Y_eval: np.ndarray,
    fam_codes_myth: np.ndarray,
    F_myth: int,
    fam_codes_mech: np.ndarray,
    F_mech: int,
    n_shuf: int = 1000,
    n_rand_grp: int = 100,
    n_rand_sub: int = 1000,
    subspace_dim: int = 32,
    seed: int = 13320,
) -> Dict[str, Any]:
    """Run all three 133l negative controls on held-out 256-d states:
      (1) 1,000 shuffled family labels preserving exact group sizes.
      (2) n_rand_grp random labelings with exact true myth/mech group sizes, scoring
          each full LORO myth, mech, and privileged (myth - mech) difference with 98.75% CIs.
      (3) 1,000 pairs of random equal-dimension orthogonal subspaces in R^d for Part C (133u)
          variance-share difference null.
    """
    rng = np.random.default_rng(seed)
    N_my = len(fam_codes_myth)
    N_me = len(fam_codes_mech)
    assert len(Y_eval) == N_my + N_me
    Y_my = Y_eval[:N_my]
    Y_me = Y_eval[N_my:]
    G_my = centered_gram(Y_my, center=True)
    G_me = centered_gram(Y_me, center=True)

    # (1) 1,000 shuffled labels on myth half
    shuf_t1 = np.empty(n_shuf, dtype=np.float64)
    for i in range(n_shuf):
        pc = rng.permutation(fam_codes_myth)
        shuf_t1[i] = eval_loro_from_gram(G_my, pc, F_myth)["top1"]
    chance_my = 1.0 / F_myth
    chance_me = 1.0 / F_mech

    # (2) Random labels with exact true myth & mech group sizes (+ 98.75% CI calibration)
    d_my = make_cluster_bootstrap_draws(F_myth, 500, seed + 10)
    d_me = make_cluster_bootstrap_draws(F_mech, 500, seed + 11)
    rg_my = np.empty(n_rand_grp, dtype=np.float64)
    rg_me = np.empty(n_rand_grp, dtype=np.float64)
    rg_priv = np.empty(n_rand_grp, dtype=np.float64)
    fp_priv = 0
    for r in range(n_rand_grp):
        pc_my = rng.permutation(fam_codes_myth)
        pc_me = rng.permutation(fam_codes_mech)
        ev1 = eval_loro_from_gram(G_my, pc_my, F_myth)
        ev2 = eval_loro_from_gram(G_me, pc_me, F_mech)
        rg_my[r] = ev1["top1"]
        rg_me[r] = ev2["top1"]
        rg_priv[r] = ev1["top1"] - ev2["top1"]
        b1 = cluster_bootstrap_mean(ev1["top1_vec"], pc_my, F_myth, d_my)
        b2 = cluster_bootstrap_mean(ev2["top1_vec"], pc_me, F_mech, d_me)
        ci = ci_9875(b1 - b2)
        if ci[0] > 0.0 or ci[1] < 0.0:
            fp_priv += 1

    # (3) 1,000 random orthogonal subspaces (Part C 133u variance-share null)
    Yc = Y_eval - Y_eval.mean(axis=0, keepdims=True)
    D = Yc.shape[1]
    k_sub = min(subspace_dim, D // 2)
    cov = Yc.T @ Yc
    tot_tr = max(1e-12, float(np.trace(cov)))
    sub_a = np.empty(n_rand_sub, dtype=np.float64)
    sub_b = np.empty(n_rand_sub, dtype=np.float64)
    for s in range(n_rand_sub):
        Q1, _ = np.linalg.qr(rng.normal(0.0, 1.0, (D, k_sub)))
        Q2, _ = np.linalg.qr(rng.normal(0.0, 1.0, (D, k_sub)))
        sub_a[s] = float(np.sum(Q1 * (cov @ Q1))) / tot_tr
        sub_b[s] = float(np.sum(Q2 * (cov @ Q2))) / tot_tr
    sub_diff = sub_a - sub_b
    exp_share = float(k_sub) / float(D)

    pass_shuf = bool(abs(float(shuf_t1.mean()) - chance_my) <= 0.01)
    pass_rand_grp = bool(
        abs(float(rg_my.mean()) - chance_my) <= 0.01
        and abs(float(rg_me.mean()) - chance_me) <= 0.01
        and abs(float(rg_priv.mean())) <= 0.01
        and (fp_priv / n_rand_grp) <= 0.06
    )
    pass_rand_sub = bool(
        abs(float(sub_a.mean()) - exp_share) <= 0.01
        and abs(float(sub_diff.mean())) <= 0.005
    )

    return {
        "passed": bool(pass_shuf and pass_rand_grp and pass_rand_sub),
        "shuffled_labels": {
            "n_perm": int(n_shuf),
            "chance_top1": round(chance_my, 6),
            "mean_top1": round(float(shuf_t1.mean()), 6),
            "sd_top1": round(float(shuf_t1.std(ddof=1)), 6),
            "q9938_top1": round(float(np.percentile(shuf_t1, CI_HI_PCT)), 6),
            "passed": pass_shuf,
        },
        "random_true_size_groups": {
            "n_trials": int(n_rand_grp),
            "myth_mean_top1": round(float(rg_my.mean()), 6),
            "myth_chance": round(chance_my, 6),
            "mech_mean_top1": round(float(rg_me.mean()), 6),
            "mech_chance": round(chance_me, 6),
            "priv_mean": round(float(rg_priv.mean()), 6),
            "priv_sd": round(float(rg_priv.std(ddof=1)), 6),
            "false_positive_rate_9875": round(float(fp_priv / n_rand_grp), 4),
            "passed": pass_rand_grp,
        },
        "random_subspaces_1000": {
            "n_draws": int(n_rand_sub),
            "dim_total": int(D),
            "subspace_dim": int(k_sub),
            "expected_share": round(exp_share, 6),
            "observed_mean_share": round(float(sub_a.mean()), 6),
            "diff_mean": round(float(sub_diff.mean()), 6),
            "diff_sd": round(float(sub_diff.std(ddof=1)), 6),
            "diff_ci9875": ci_9875(sub_diff),
            "passed": pass_rand_sub,
        },
    }


# ---------------------------------------------------------------------------
# 133n Planted Orthogonal Signal Detector
# ---------------------------------------------------------------------------

def run_planted_signal_133n(
    texts_fit: Sequence[str],
    emb_fit: np.ndarray,
    Y_fit: np.ndarray,
    groups_fit: Sequence[Any],
    texts_eval: Sequence[str],
    emb_eval: np.ndarray,
    Y_eval: np.ndarray,
    group_sizes_eval: Sequence[int],
    strengths: Sequence[float] = (0.0, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50, 0.70),
    n_runs: int = 40,
    seed: int = 13330,
) -> Dict[str, Any]:
    """133n: Add synthetic group structure of known strength, orthogonal to the lexical
    family, to held-out states. Run the exact 133e cross-fitted ridge residualizer +
    133f 98.75% CI SHOWN detector across n_runs Monte Carlo draws per strength.
    """
    rng = np.random.default_rng(seed)
    N_ev, D = Y_eval.shape
    F_ev = len(group_sizes_eval)
    assert sum(group_sizes_eval) == N_ev

    # Pre-fit the cross-fitted lexical ridge map ONCE on texts_fit (outside eval!)
    # Because ridge map is a fixed linear operator W_full fitted on texts_fit,
    # residualizing Y_eval + S_orth equals (Y_eval - Y_hat) + S_orth (exact linear invariance
    # when S_orth is added ONLY to Y_eval)! Still verify lexical retrieval on planted labels == chance!
    Y_ev_resid_base, Y_ev_hat, ridge_diag = fit_and_residualize_lexical_ridge(
        texts_fit, emb_fit, Y_fit, groups_fit, texts_eval, emb_eval, Y_eval, seed=seed
    )
    resid_rms = max(1e-12, float(np.sqrt(np.mean((Y_ev_resid_base - Y_ev_resid_base.mean(axis=0, keepdims=True)) ** 2))))

    # Build orthonormal basis Q_lex_col of top-64 lexical row-space on eval so planted
    # signal S_orth is ALSO explicitly orthogonalized against eval's lexical principal axes!
    tf_w = TfidfModel("word")
    Gw_ev = centered_gram(tf_w.fit_transform(texts_eval), center=True)
    tf_c = TfidfModel("char_3_5")
    Gc_ev = centered_gram(tf_c.fit_transform(texts_eval), center=True)
    Ge_ev = centered_gram(emb_eval, center=True)
    G_lex_comb = (
        Gw_ev / max(1e-12, float(np.mean(np.diag(Gw_ev))))
        + Gc_ev / max(1e-12, float(np.mean(np.diag(Gc_ev))))
        + Ge_ev / max(1e-12, float(np.mean(np.diag(Ge_ev))))
    ) / 3.0
    evals_l, evecs_l = np.linalg.eigh(G_lex_comb)
    k_orth = min(64, N_ev // 3)
    Q_lex = evecs_l[:, np.argsort(evals_l)[::-1][:k_orth]]  # (N_ev, k_orth)

    # Also build column-space orthonormal basis of Y_ev_hat (the exact ridge lexical prediction)
    U_hat, sv_hat, _ = np.linalg.svd(Y_ev_hat - Y_ev_hat.mean(axis=0, keepdims=True), full_matrices=False)
    k_hat = int(np.sum(sv_hat > 1e-8))
    Q_orth_all, _ = np.linalg.qr(np.hstack([Q_lex, U_hat[:, : min(k_hat, N_ev // 4)]]))

    # Canonical group code template with exact group_sizes_eval
    base_codes = np.concatenate([np.full(sz, f, dtype=np.int32) for f, sz in enumerate(group_sizes_eval)])
    chance = 1.0 / F_ev
    boot_draws = make_cluster_bootstrap_draws(F_ev, 500, seed + 5)

    # Verify lexical retrieval on synthetic labels stays at chance
    lex_check_t1 = []
    for _ in range(20):
        pc = rng.permutation(base_codes)
        lex_check_t1.append(eval_loro_from_gram(Gw_ev, pc, F_ev)["top1"])

    curve: List[Dict[str, Any]] = []
    for strength in strengths:
        det_shown = 0
        t1_obs = np.empty(n_runs, dtype=np.float64)
        lift_obs = np.empty(n_runs, dtype=np.float64)
        ci_hw = np.empty(n_runs, dtype=np.float64)
        for r in range(n_runs):
            syn_codes = rng.permutation(base_codes)
            if strength > 0.0:
                protos = rng.normal(0.0, 1.0, (F_ev, D))
                S0 = protos[syn_codes]
                S0 = S0 - S0.mean(axis=0, keepdims=True)
                # Project out Q_orth_all so S_orth^T Q_orth_all == 0 (strictly orthogonal to lexical!)
                S_orth = S0 - Q_orth_all @ (Q_orth_all.T @ S0)
                s_rms = max(1e-12, float(np.sqrt(np.mean(S_orth ** 2))))
                S_orth = S_orth * (float(strength) * resid_rms / s_rms)
                Y_planted_resid = Y_ev_resid_base + S_orth
            else:
                Y_planted_resid = Y_ev_resid_base

            G_p = centered_gram(Y_planted_resid, center=True)
            ev = eval_loro_from_gram(G_p, syn_codes, F_ev)
            t1_obs[r] = ev["top1"]
            lift_obs[r] = ev["top1"] - chance
            b1 = cluster_bootstrap_mean(ev["top1_vec"], syn_codes, F_ev, boot_draws) - chance
            ci = ci_9875(b1)
            ci_hw[r] = 0.5 * (ci[1] - ci[0])
            if ci[0] > 0.0:
                det_shown += 1

        curve.append({
            "strength_rms_ratio": float(strength),
            "n_runs": int(n_runs),
            "detection_rate_shown_9875": round(float(det_shown / n_runs), 4),
            "mean_top1": round(float(t1_obs.mean()), 6),
            "mean_top1_lift_above_chance": round(float(lift_obs.mean()), 6),
            "sd_top1": round(float(t1_obs.std(ddof=1)), 6),
            "mean_ci9875_half_width": round(float(ci_hw.mean()), 6),
        })

    # Find smallest strength & realized top-1 lift achieving >= 90% detection rate
    mde90_row = next((row for row in curve if row["detection_rate_shown_9875"] >= 0.90), None)
    return {
        "n_eval_stories": int(N_ev),
        "n_eval_families": int(F_ev),
        "chance_top1": round(chance, 6),
        "ridge_diagnostics": ridge_diag,
        "lexical_on_synthetic_labels_mean_top1": round(float(np.mean(lex_check_t1)), 6),
        "curve": curve,
        "mde_90_strength_rms_ratio": mde90_row["strength_rms_ratio"] if mde90_row else None,
        "mde_90_top1_lift": mde90_row["mean_top1_lift_above_chance"] if mde90_row else None,
        "resolves_registered_0_10_margin_at_pilot_n": bool(mde90_row is not None and mde90_row["mean_top1_lift_above_chance"] <= DEFAULT_MARGIN),
        "resolves_0_05_half_width_target_at_pilot_n": bool(mde90_row is not None and mde90_row["mean_top1_lift_above_chance"] <= DEFAULT_HALF_WIDTH_TARGET),
    }


# ---------------------------------------------------------------------------
# Deviation 3 (D3-a, D3-b, D3-c, D3-d) Final Confirmatory Scoring Primitives
# ---------------------------------------------------------------------------

def _row_zscore_2d(S: np.ndarray) -> np.ndarray:
    A = np.asarray(S, dtype=np.float64)
    mu = A.mean(axis=1, keepdims=True)
    sd = A.std(axis=1, keepdims=True)
    return np.where(sd > 1e-12, (A - mu) / np.maximum(1e-12, sd), 0.0)


def _fit_pooled_convex_fusion_weights(
    class_blocks: Sequence[Tuple[np.ndarray, np.ndarray]],
    l2_reg: float = 1.0,
) -> np.ndarray:
    """D3-a: Fit ONE shared non-negative weight vector w (M,) across pooled selection-half
    classes simultaneously. Each block is `(Z_cls (M, N_cls, F_cls), fam_codes_cls (N_cls,))`."""
    M = int(class_blocks[0][0].shape[0])
    total_N = float(sum(int(b[0].shape[1]) for b in class_blocks))
    assert total_N > 0

    def loss_and_grad(w: np.ndarray) -> Tuple[float, np.ndarray]:
        ce_sum = 0.0
        grad_ce = np.zeros(M, dtype=np.float64)
        for Z_c, fc_c in class_blocks:
            N_c = len(fc_c)
            rows_c = np.arange(N_c)
            logits = np.tensordot(w, Z_c, axes=(0, 0))  # (N_c, F_c)
            lmax = logits.max(axis=1, keepdims=True)
            ex = np.exp(logits - lmax)
            se = ex.sum(axis=1, keepdims=True)
            probs = ex / se
            own_lp = (logits[rows_c, fc_c] - lmax[:, 0]) - np.log(se[:, 0])
            ce_sum += -float(own_lp.sum())
            dlog = probs
            dlog[rows_c, fc_c] -= 1.0
            grad_ce += np.tensordot(Z_c, dlog, axes=([1, 2], [0, 1]))
        loss = ce_sum / total_N + 0.5 * l2_reg * float(np.sum(w * w))
        grad = grad_ce / total_N + l2_reg * w
        return loss, grad

    w0 = np.full(M, 1.0 / float(M), dtype=np.float64)
    res = optimize.minimize(
        loss_and_grad,
        w0,
        jac=True,
        method="L-BFGS-B",
        bounds=[(0.0, None)] * M,
        options={"maxiter": 150, "ftol": 1e-9},
    )
    w = np.maximum(0.0, res.x)
    if float(w.sum()) <= 1e-12:
        w = np.full(M, 1.0 / float(M), dtype=np.float64)
    return w


def fit_pooled_fusion_weights_d3a(
    sel_sims_by_class: Dict[str, Dict[str, np.ndarray]],
    sel_cluster_codes_by_class: Dict[str, np.ndarray],
    sel_n_clusters_by_class: Dict[str, int],
    n_cv_folds: int = 5,
    seed: int = 13361,
    reg_grid: Sequence[float] = (0.05, 0.25, 1.0, 5.0, 20.0),
) -> Dict[str, Any]:
    """D3-a: Choose L2 reg via cluster-grouped CV strictly on the pooled selection half
    (all classes together) and fit ONE shared fusion weight vector across all classes."""
    classes = sorted(sel_sims_by_class.keys())
    names = list(sel_sims_by_class[classes[0]].keys())
    for c in classes:
        assert list(sel_sims_by_class[c].keys()) == names

    Z_by_cls = {c: np.stack([_row_zscore_2d(sel_sims_by_class[c][k]) for k in names], axis=0) for c in classes}
    rng = np.random.default_rng(seed)
    folds_by_cls: Dict[str, np.ndarray] = {}
    for c in classes:
        Fc = int(sel_n_clusters_by_class[c])
        nf = min(n_cv_folds, max(2, Fc))
        perm = rng.permutation(Fc)
        c2f = np.empty(Fc, dtype=np.int32)
        for idx, cl_id in enumerate(perm):
            c2f[cl_id] = idx % nf
        folds_by_cls[c] = c2f[sel_cluster_codes_by_class[c]]

    best_reg = float(reg_grid[0])
    best_cv_t1 = -1.0
    for reg in reg_grid:
        cv_hits: List[float] = []
        for fd in range(n_cv_folds):
            tr_blocks = []
            va_blocks = []
            for c in classes:
                tr_i = np.flatnonzero(folds_by_cls[c] != fd)
                va_i = np.flatnonzero(folds_by_cls[c] == fd)
                if len(tr_i) > 0:
                    tr_blocks.append((Z_by_cls[c][:, tr_i, :], sel_cluster_codes_by_class[c][tr_i]))
                if len(va_i) > 0:
                    va_blocks.append((Z_by_cls[c][:, va_i, :], sel_cluster_codes_by_class[c][va_i]))
            if not tr_blocks or not va_blocks:
                continue
            w_in = _fit_pooled_convex_fusion_weights(tr_blocks, l2_reg=float(reg))
            for Z_va, fc_va in va_blocks:
                S_va = np.tensordot(w_in, Z_va, axes=(0, 0))
                t1_va, _ = score_loro_sim_matrix(S_va, fc_va)
                cv_hits.extend(t1_va.tolist())
        sc = float(np.mean(cv_hits)) if cv_hits else 0.0
        if sc > best_cv_t1 + 1e-12:
            best_cv_t1 = sc
            best_reg = float(reg)

    full_blocks = [(Z_by_cls[c], sel_cluster_codes_by_class[c]) for c in classes]
    w_fit = _fit_pooled_convex_fusion_weights(full_blocks, l2_reg=best_reg)
    w_norm = w_fit / max(1e-12, float(w_fit.sum()))
    return {
        "member_names": names,
        "classes_pooled": classes,
        "selected_l2_reg": best_reg,
        "pooled_selection_cv_top1": round(best_cv_t1, 6),
        "weights": w_fit,
        "normalized_weights": {k: round(float(v), 5) for k, v in zip(names, w_norm)},
    }


def apply_fusion_weights_to_test_d3a(
    weights: np.ndarray,
    member_names: Sequence[str],
    test_sims_dict: Dict[str, np.ndarray],
    test_target_codes: np.ndarray,
    test_cluster_codes: np.ndarray,
    test_n_clusters: int,
    test_boot_draws: np.ndarray,
) -> Dict[str, Any]:
    """Apply frozen D3-a selection weights ONCE to a test class (supports both family-clustered
    B1 where target_codes == cluster_codes and setting-clustered B3 where target_codes == role_codes
    and cluster_codes == setting_codes)."""
    Z_te = np.stack([_row_zscore_2d(test_sims_dict[k]) for k in member_names], axis=0)
    S_te = np.tensordot(np.asarray(weights, dtype=np.float64), Z_te, axes=(0, 0))
    t1_vec, t5_vec = score_loro_sim_matrix(S_te, test_target_codes)
    b1 = cluster_bootstrap_mean(t1_vec, test_cluster_codes, test_n_clusters, test_boot_draws)
    b5 = cluster_bootstrap_mean(t5_vec, test_cluster_codes, test_n_clusters, test_boot_draws)
    return {
        "test_top1": round(float(t1_vec.mean()), 6),
        "test_top1_ci95": ci_95(b1),
        "test_top1_ci9875": ci_9875(b1),
        "test_top5": round(float(t5_vec.mean()), 6),
        "_t1_vec": t1_vec,
        "_boot_t1": b1,
        "_boot_t5": b5,
    }


def eval_d3a_pooled_fusion_gain_contrast(
    sel_word_sims_by_class: Dict[str, Dict[str, np.ndarray]],
    sel_model_sims_by_class: Dict[str, np.ndarray],
    sel_target_codes_by_class: Dict[str, np.ndarray],
    sel_n_clusters_by_class: Dict[str, int],
    test_word_sims_by_class: Dict[str, Dict[str, np.ndarray]],
    test_model_sims_by_class: Dict[str, np.ndarray],
    test_target_codes_by_class: Dict[str, np.ndarray],
    test_cluster_codes_by_class: Dict[str, np.ndarray],
    test_n_clusters_by_class: Dict[str, int],
    test_boot_draws_by_class: Dict[str, np.ndarray],
    arch_class: str = "myth",
    ctrl_class: str = "control",
    model_key: str = "model",
    seed: int = 13361,
    pre_fitted_word_fit: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """D3-a + D3-c: Fit word-only fusion weights and word+model fusion weights ONCE on the
    pooled selection half (all classes together), apply ONCE to each test class, and compute
    fusion gain per class, privileged contrast (arch_gain - ctrl_gain), and D3-c headroom share."""
    w_fit = pre_fitted_word_fit or fit_pooled_fusion_weights_d3a(
        sel_word_sims_by_class, sel_target_codes_by_class, sel_n_clusters_by_class, seed=seed
    )
    sel_plus = {
        c: dict(sel_word_sims_by_class[c], **{f"model_{model_key}": sel_model_sims_by_class[c]})
        for c in sel_word_sims_by_class
    }
    p_fit = fit_pooled_fusion_weights_d3a(
        sel_plus, sel_target_codes_by_class, sel_n_clusters_by_class, seed=seed + 1
    )

    per_cls: Dict[str, Any] = {}
    for c in (arch_class, ctrl_class):
        w_te = apply_fusion_weights_to_test_d3a(
            w_fit["weights"], w_fit["member_names"], test_word_sims_by_class[c],
            test_target_codes_by_class[c], test_cluster_codes_by_class[c],
            test_n_clusters_by_class[c], test_boot_draws_by_class[c],
        )
        te_plus = dict(test_word_sims_by_class[c], **{f"model_{model_key}": test_model_sims_by_class[c]})
        p_te = apply_fusion_weights_to_test_d3a(
            p_fit["weights"], p_fit["member_names"], te_plus,
            test_target_codes_by_class[c], test_cluster_codes_by_class[c],
            test_n_clusters_by_class[c], test_boot_draws_by_class[c],
        )
        g_pt = float(p_te["test_top1"] - w_te["test_top1"])
        g_boot = p_te["_boot_t1"] - w_te["_boot_t1"]
        hr_pt = g_pt / max(1e-6, 1.0 - float(w_te["test_top1"]))
        hr_boot = g_boot / np.maximum(1e-6, 1.0 - w_te["_boot_t1"])
        per_cls[c] = {
            "word_only_top1": w_te["test_top1"],
            "word_only_ci9875": w_te["test_top1_ci9875"],
            "with_model_top1": p_te["test_top1"],
            "with_model_ci9875": p_te["test_top1_ci9875"],
            "fusion_gain": round(g_pt, 6),
            "fusion_gain_ci95": ci_95(g_boot),
            "fusion_gain_ci9875": ci_9875(g_boot),
            "headroom_share": round(float(hr_pt), 6),
            "headroom_share_ci9875": ci_9875(hr_boot),
            "_boot_word": w_te["_boot_t1"],
            "_boot_gain": g_boot,
            "_boot_hr": hr_boot,
        }

    diff_pt = float(per_cls[arch_class]["fusion_gain"] - per_cls[ctrl_class]["fusion_gain"])
    diff_boot = per_cls[arch_class]["_boot_gain"] - per_cls[ctrl_class]["_boot_gain"]
    hr_diff_pt = float(per_cls[arch_class]["headroom_share"] - per_cls[ctrl_class]["headroom_share"])
    hr_diff_boot = per_cls[arch_class]["_boot_hr"] - per_cls[ctrl_class]["_boot_hr"]
    abs_base_gap = abs(float(per_cls[arch_class]["word_only_top1"] - per_cls[ctrl_class]["word_only_top1"]))

    return {
        "model_key": model_key,
        "pooled_word_only_selected_reg": w_fit["selected_l2_reg"],
        "pooled_with_model_selected_reg": p_fit["selected_l2_reg"],
        "model_weight_share": p_fit["normalized_weights"].get(f"model_{model_key}", 0.0),
        "by_class": {
            c: {k: v for k, v in per_cls[c].items() if not k.startswith("_")}
            for c in (arch_class, ctrl_class)
        },
        "contrast_arch_minus_ctrl": {
            "diff_fusion_gain": round(diff_pt, 6),
            "diff_ci95": ci_95(diff_boot),
            "diff_ci9875": ci_9875(diff_boot),
            "half_width_9875": round(0.5 * (ci_9875(diff_boot)[1] - ci_9875(diff_boot)[0]), 6),
        },
        "headroom_d3c": {
            "word_only_abs_class_gap": round(abs_base_gap, 6),
            "headroom_reporting_triggered_gt_002": bool(abs_base_gap > 0.02),
            "diff_headroom_share": round(hr_diff_pt, 6),
            "diff_headroom_share_ci9875": ci_9875(hr_diff_boot),
        },
        "_boot_diff_gain": diff_boot,
        "_boot_diff_hr": hr_diff_boot,
    }


# ---------------------------------------------------------------------------
# Deviation 6 (2026-11-30, Point 4): B3 One-Shot Cross-Setting Role Matching
# Replaces centroid role retrieval (0.94-0.98 text-only ceiling) for EVERY B3
# primary and for the 25-member word-only family. Chance = 1/8 = 0.125.
# ---------------------------------------------------------------------------

B3_SCORING_MODE = "oneshot_cross_setting_matching"
B3_PARITY_GATE_MAX_DIFF = 0.05


def build_b3_oneshot_pairs(
    setting_codes: np.ndarray,
    role_codes: np.ndarray,
    n_roles: int = 8,
) -> Dict[str, Any]:
    """Build exact one-shot cross-setting evaluation index tables for one B3 family.
    For every query story i (setting s_i, role r_i) and every other complete `n_roles`-role
    setting s' != s_i, extracts the `n_roles` story indices of setting s' (chance = 1/n_roles)."""
    s_arr = np.asarray(setting_codes, dtype=np.int32)
    r_arr = np.asarray(role_codes, dtype=np.int32)
    N = len(s_arr)
    by_s: Dict[int, Dict[int, int]] = defaultdict(dict)
    for idx, (s, r) in enumerate(zip(s_arr.tolist(), r_arr.tolist())):
        by_s[s][r] = idx
    all_s = sorted(by_s.keys())
    comp_s = [s for s in all_s if len(by_s[s]) == n_roles]
    tgt_idx = np.array([[by_s[s][r] for r in range(n_roles)] for s in comp_s], dtype=np.int32)
    sid_to_code = {s: i for i, s in enumerate(all_s)}
    s_dense = np.array([sid_to_code[s] for s in s_arr.tolist()], dtype=np.int32)
    pair_q, pair_tj = [], []
    for i in range(N):
        si = s_arr[i]
        for j, sj in enumerate(comp_s):
            if sj != si:
                pair_q.append(i)
                pair_tj.append(j)
    pair_q_arr = np.array(pair_q, dtype=np.int32)
    pair_tj_arr = np.array(pair_tj, dtype=np.int32)
    return {
        "n_stories": N,
        "n_settings": len(all_s),
        "n_complete_target_settings": len(comp_s),
        "n_roles": n_roles,
        "setting_dense_codes": s_dense,
        "role_codes": r_arr,
        "tgt_idx": tgt_idx,
        "pair_q": pair_q_arr,
        "pair_tj": pair_tj_arr,
        "pair_r": r_arr[pair_q_arr],
        "pair_qs": s_dense[pair_q_arr],
        "pair_ts": np.array([sid_to_code[comp_s[j]] for j in pair_tj_arr], dtype=np.int32),
    }


def compute_b3_oneshot_pair_scores(G: np.ndarray, pair_meta: Dict[str, Any]) -> np.ndarray:
    """From a centered Gram matrix G (N, N), return (P, n_roles) cosine scores for every
    (query story i, other complete setting s') pair."""
    d = np.sqrt(np.maximum(1e-12, np.diag(G)))
    C = G / np.outer(d, d)
    return C[pair_meta["pair_q"][:, None], pair_meta["tgt_idx"][pair_meta["pair_tj"]]]


def score_b3_oneshot_pair_scores(
    pair_scores: np.ndarray,
    pair_meta: Dict[str, Any],
    boot_draws: np.ndarray,
) -> Dict[str, Any]:
    """Score one-shot top-1 averaged over other settings per story, with setting-clustered bootstrap."""
    hits_p = (np.argmax(pair_scores, axis=1) == pair_meta["pair_r"]).astype(np.float64)
    N = pair_meta["n_stories"]
    pq = pair_meta["pair_q"]
    story_acc = np.bincount(pq, weights=hits_p, minlength=N) / np.maximum(1, np.bincount(pq, minlength=N))
    b = cluster_bootstrap_mean(story_acc, pair_meta["setting_dense_codes"], pair_meta["n_settings"], boot_draws)
    return {
        "oneshot_top1": round(float(story_acc.mean()), 6),
        "ci95": ci_95(b),
        "ci9875": ci_9875(b),
        "_story_acc": story_acc,
        "_boot_t1": b,
    }


def eval_b3_oneshot_fusion_d3a(
    sel_pair_scores_by_fam: Dict[str, Dict[str, np.ndarray]],
    sel_meta_by_fam: Dict[str, Dict[str, Any]],
    test_pair_scores_by_fam: Dict[str, Dict[str, np.ndarray]],
    test_meta_by_fam: Dict[str, Dict[str, Any]],
    test_boot_draws_by_fam: Dict[str, np.ndarray],
    model_key: str,
    sel_model_pair_scores_by_fam: Dict[str, np.ndarray],
    test_model_pair_scores_by_fam: Dict[str, np.ndarray],
    headline_ctrl_fams: Sequence[str] = ("belbin_team", "benne_sheats_group"),
    arch_fam: str = "jung_figures",
    seed: int = 13381,
    reg_grid: Sequence[float] = (0.05, 0.25, 1.0, 5.0, 20.0),
) -> Dict[str, Any]:
    """Deviation 6 Point 4 + D3-a: One-shot cross-setting fusion gain per B3 family and
    jung_figures minus pooled headline controls, fitting non-negative weights ONCE on pooled
    selection settings (using strictly within-selection pairs) and applying ONCE to test settings."""
    fams_for_fit = [arch_fam] + list(headline_ctrl_fams)
    word_names = list(sel_pair_scores_by_fam[arch_fam].keys())

    def _fit_pooled_os(scores_by_fam: Dict[str, Dict[str, np.ndarray]], names: Sequence[str], s_seed: int) -> Tuple[np.ndarray, float]:
        Z_by_f = {f: np.stack([_row_zscore_2d(scores_by_fam[f][k]) for k in names], axis=0) for f in fams_for_fit}
        n_cv = 5
        fold_by_f: Dict[str, np.ndarray] = {}
        for fi_idx, f in enumerate(fams_for_fit):
            S_f = sel_meta_by_fam[f]["n_settings"]
            pf = np.random.default_rng(s_seed + fi_idx).permutation(S_f)
            s2f = np.empty(S_f, dtype=np.int32)
            for ii, ss in enumerate(pf):
                s2f[ss] = ii % min(n_cv, S_f)
            fold_by_f[f] = s2f
        best_reg, best_cv = float(reg_grid[0]), -1.0
        for reg in reg_grid:
            all_va = []
            for fd in range(n_cv):
                tr_Z, tr_y = [], []
                va_pairs = []
                for f in fams_for_fit:
                    meta = sel_meta_by_fam[f]
                    s2f = fold_by_f[f]
                    tr_m = (s2f[meta["pair_qs"]] != fd) & (s2f[meta["pair_ts"]] != fd)
                    va_m = (s2f[meta["pair_qs"]] == fd) & (s2f[meta["pair_ts"]] != fd)
                    if np.any(tr_m):
                        tr_Z.append(Z_by_f[f][:, tr_m, :])
                        tr_y.append(meta["pair_r"][tr_m])
                    if np.any(va_m):
                        va_pairs.append((Z_by_f[f][:, va_m, :], meta["pair_r"][va_m]))
                if not tr_Z or not va_pairs:
                    continue
                w_in = _fit_pooled_convex_fusion_weights(list(zip(tr_Z, tr_y)), l2_reg=float(reg))
                for Zv, yv in va_pairs:
                    Sv = np.tensordot(w_in, Zv, axes=(0, 0))
                    all_va.append((np.argmax(Sv, axis=1) == yv).astype(np.float64))
            sc = float(np.concatenate(all_va).mean()) if all_va else -1.0
            if sc > best_cv + 1e-12:
                best_cv, best_reg = sc, float(reg)
        w_full = _fit_pooled_convex_fusion_weights(
            [(Z_by_f[f], sel_meta_by_fam[f]["pair_r"]) for f in fams_for_fit],
            l2_reg=best_reg,
        )
        return w_full, best_reg

    w_word, reg_w = _fit_pooled_os(sel_pair_scores_by_fam, word_names, seed)
    plus_names = list(word_names) + [f"model_{model_key}"]
    sel_plus = {f: dict(sel_pair_scores_by_fam[f], **{f"model_{model_key}": sel_model_pair_scores_by_fam[f]}) for f in fams_for_fit}
    w_plus, reg_p = _fit_pooled_os(sel_plus, plus_names, seed + 10)

    per_fam: Dict[str, Any] = {}
    for f in list(test_pair_scores_by_fam.keys()):
        meta = test_meta_by_fam[f]
        dr = test_boot_draws_by_fam[f]
        Zw = np.stack([_row_zscore_2d(test_pair_scores_by_fam[f][k]) for k in word_names], axis=0)
        Sw = np.tensordot(w_word, Zw, axes=(0, 0))
        rw = score_b3_oneshot_pair_scores(Sw, meta, dr)

        te_p_dict = dict(test_pair_scores_by_fam[f], **{f"model_{model_key}": test_model_pair_scores_by_fam[f]})
        Zp = np.stack([_row_zscore_2d(te_p_dict[k]) for k in plus_names], axis=0)
        Sp = np.tensordot(w_plus, Zp, axes=(0, 0))
        rp = score_b3_oneshot_pair_scores(Sp, meta, dr)

        g_pt = float(rp["oneshot_top1"] - rw["oneshot_top1"])
        g_boot = rp["_boot_t1"] - rw["_boot_t1"]
        hr_pt = g_pt / max(1e-6, 1.0 - float(rw["oneshot_top1"]))
        hr_boot = g_boot / np.maximum(1e-6, 1.0 - rw["_boot_t1"])
        per_fam[f] = {
            "word_only_oneshot_top1": rw["oneshot_top1"],
            "word_only_ci9875": rw["ci9875"],
            "with_model_oneshot_top1": rp["oneshot_top1"],
            "with_model_ci9875": rp["ci9875"],
            "fusion_gain": round(g_pt, 6),
            "fusion_gain_ci95": ci_95(g_boot),
            "fusion_gain_ci9875": ci_9875(g_boot),
            "headroom_share": round(float(hr_pt), 6),
            "headroom_share_ci9875": ci_9875(hr_boot),
            "_boot_word": rw["_boot_t1"],
            "_boot_gain": g_boot,
            "_boot_hr": hr_boot,
        }

    ctrl_gain_pt = float(np.mean([per_fam[c]["fusion_gain"] for c in headline_ctrl_fams]))
    ctrl_gain_boot = np.mean([per_fam[c]["_boot_gain"] for c in headline_ctrl_fams], axis=0)
    ctrl_word_pt = float(np.mean([per_fam[c]["word_only_oneshot_top1"] for c in headline_ctrl_fams]))
    ctrl_hr_pt = float(np.mean([per_fam[c]["headroom_share"] for c in headline_ctrl_fams]))
    ctrl_hr_boot = np.mean([per_fam[c]["_boot_hr"] for c in headline_ctrl_fams], axis=0)

    diff_pt = float(per_fam[arch_fam]["fusion_gain"] - ctrl_gain_pt)
    diff_boot = per_fam[arch_fam]["_boot_gain"] - ctrl_gain_boot
    hr_diff_pt = float(per_fam[arch_fam]["headroom_share"] - ctrl_hr_pt)
    hr_diff_boot = per_fam[arch_fam]["_boot_hr"] - ctrl_hr_boot
    abs_gap = abs(float(per_fam[arch_fam]["word_only_oneshot_top1"] - ctrl_word_pt))

    return {
        "scoring_mode": B3_SCORING_MODE,
        "model_key": model_key,
        "headline_ctrl_fams": list(headline_ctrl_fams),
        "pooled_word_reg": reg_w,
        "pooled_with_model_reg": reg_p,
        "by_family": {f: {k: v for k, v in per_fam[f].items() if not k.startswith("_")} for f in per_fam},
        "contrast_jung_minus_pooled_controls": {
            "diff_fusion_gain": round(diff_pt, 6),
            "diff_ci95": ci_95(diff_boot),
            "diff_ci9875": ci_9875(diff_boot),
            "half_width_9875": round(0.5 * (ci_9875(diff_boot)[1] - ci_9875(diff_boot)[0]), 6),
        },
        "headroom_d3c": {
            "word_only_abs_gap_vs_pooled_controls": round(abs_gap, 6),
            "headroom_reporting_triggered_gt_002": bool(abs_gap > 0.02),
            "diff_headroom_share": round(hr_diff_pt, 6),
            "diff_headroom_share_ci9875": ci_9875(hr_diff_boot),
        },
        "_boot_diff_gain": diff_boot,
        "_boot_diff_hr": hr_diff_boot,
    }


def eval_b3_oneshot_within_family_d7(
    sel_pair_scores_by_fam: Dict[str, Dict[str, np.ndarray]],
    sel_meta_by_fam: Dict[str, Dict[str, Any]],
    test_pair_scores_by_fam: Dict[str, Dict[str, np.ndarray]],
    test_meta_by_fam: Dict[str, Dict[str, Any]],
    test_boot_draws_by_fam: Dict[str, np.ndarray],
    role_names_by_fam: Dict[str, Sequence[str]],
    model_key: str,
    sel_model_pair_scores_by_fam: Dict[str, np.ndarray],
    test_model_pair_scores_by_fam: Dict[str, np.ndarray],
    seed: int = 13385,
    reg_grid: Sequence[float] = (0.05, 0.25, 1.0, 5.0, 20.0),
) -> Dict[str, Any]:
    """Deviation 7 (2026-11-30, Author's Note on B3 Parity Gate — fixed pre-data reporting rule):
    Because the B3 parity gate failed (|diff| = 0.0966 > 0.05 at d7f74d0), there is NO
    Jung-versus-control verdict for figures in v1 (no single-family substitution, no redesign).
    Reports, per family, whether models add beyond words under one-shot matching (fusion gain
    with 98.75% CI; weights fitted on that family's 107 selection settings and applied once to
    its 107 test settings), plus a DESCRIPTIVE-ONLY 32-role table (word-only top-1, fused top-1,
    and gain, with family marked; NO verdict words and NO privilege claim)."""
    fams = list(test_pair_scores_by_fam.keys())
    word_names = list(sel_pair_scores_by_fam[fams[0]].keys())
    plus_names = list(word_names) + [f"model_{model_key}"]

    def _fit_one_fam(scores_d: Dict[str, np.ndarray], meta: Dict[str, Any], names: Sequence[str], s_seed: int) -> Tuple[np.ndarray, float]:
        Z = np.stack([_row_zscore_2d(scores_d[k]) for k in names], axis=0)
        S_f = meta["n_settings"]
        n_cv = min(5, S_f)
        pf = np.random.default_rng(s_seed).permutation(S_f)
        s2f = np.empty(S_f, dtype=np.int32)
        for ii, ss in enumerate(pf):
            s2f[ss] = ii % n_cv
        best_reg, best_cv = float(reg_grid[0]), -1.0
        for reg in reg_grid:
            va_hits = []
            for fd in range(n_cv):
                tr_m = (s2f[meta["pair_qs"]] != fd) & (s2f[meta["pair_ts"]] != fd)
                va_m = (s2f[meta["pair_qs"]] == fd) & (s2f[meta["pair_ts"]] != fd)
                if not np.any(tr_m) or not np.any(va_m):
                    continue
                w_in = _fit_convex_sim_fusion_weights(Z[:, tr_m, :], meta["pair_r"][tr_m], l2_reg=float(reg))
                Sv = np.tensordot(w_in, Z[:, va_m, :], axes=(0, 0))
                va_hits.append((np.argmax(Sv, axis=1) == meta["pair_r"][va_m]).astype(np.float64))
            sc = float(np.concatenate(va_hits).mean()) if va_hits else -1.0
            if sc > best_cv + 1e-12:
                best_cv, best_reg = sc, float(reg)
        w_full = _fit_convex_sim_fusion_weights(Z, meta["pair_r"], l2_reg=best_reg)
        return w_full, best_reg

    by_family: Dict[str, Any] = {}
    role_table_32: List[Dict[str, Any]] = []
    boot_gains_by_fam: Dict[str, np.ndarray] = {}

    for f_i, f in enumerate(fams):
        s_meta = sel_meta_by_fam[f]
        t_meta = test_meta_by_fam[f]
        dr = test_boot_draws_by_fam[f]

        w_word, reg_w = _fit_one_fam(sel_pair_scores_by_fam[f], s_meta, word_names, seed + f_i * 20)
        sel_p = dict(sel_pair_scores_by_fam[f], **{f"model_{model_key}": sel_model_pair_scores_by_fam[f]})
        w_plus, reg_p = _fit_one_fam(sel_p, s_meta, plus_names, seed + f_i * 20 + 1)

        Zw = np.stack([_row_zscore_2d(test_pair_scores_by_fam[f][k]) for k in word_names], axis=0)
        Sw = np.tensordot(w_word, Zw, axes=(0, 0))
        rw = score_b3_oneshot_pair_scores(Sw, t_meta, dr)

        te_p = dict(test_pair_scores_by_fam[f], **{f"model_{model_key}": test_model_pair_scores_by_fam[f]})
        Zp = np.stack([_row_zscore_2d(te_p[k]) for k in plus_names], axis=0)
        Sp = np.tensordot(w_plus, Zp, axes=(0, 0))
        rp = score_b3_oneshot_pair_scores(Sp, t_meta, dr)

        g_pt = float(rp["oneshot_top1"] - rw["oneshot_top1"])
        g_boot = rp["_boot_t1"] - rw["_boot_t1"]
        boot_gains_by_fam[f] = g_boot
        by_family[f] = {
            "word_only_oneshot_top1": rw["oneshot_top1"],
            "word_only_ci9875": rw["ci9875"],
            "fused_with_model_oneshot_top1": rp["oneshot_top1"],
            "fused_with_model_ci9875": rp["ci9875"],
            "fusion_gain": round(g_pt, 6),
            "fusion_gain_ci95": ci_95(g_boot),
            "fusion_gain_ci9875": ci_9875(g_boot),
            "adds_beyond_words_9875": bool(ci_9875(g_boot)[0] > 0.0),
            "selected_word_reg": reg_w,
            "selected_plus_reg": reg_p,
        }

        # Descriptive-only per-role table (NO verdict words, NO privilege claim)
        w_acc_i = rw["_story_acc"]
        p_acc_i = rp["_story_acc"]
        rids = t_meta["role_codes"]
        for r_idx, rname in enumerate(role_names_by_fam[f]):
            rm = (rids == r_idx)
            wt = float(w_acc_i[rm].mean()) if np.any(rm) else float("nan")
            pt = float(p_acc_i[rm].mean()) if np.any(rm) else float("nan")
            role_table_32.append({
                "family": f,
                "role": str(rname),
                "n_test_stories": int(rm.sum()),
                "word_only_oneshot_top1": round(wt, 6),
                "fused_oneshot_top1": round(pt, 6),
                "gain": round(pt - wt, 6),
            })

    return {
        "scoring_mode": B3_SCORING_MODE,
        "reporting_rule": "deviation7_within_family_only_parity_gate_failed",
        "jung_vs_control_verdict": "NOT_SCORED_PARITY_GATE_FAILED",
        "model_key": model_key,
        "by_family": by_family,
        "role_level_table_32": {
            "descriptive_only": True,
            "no_verdict_words": True,
            "no_privilege_claim": True,
            "rows": role_table_32,
        },
        "_boot_gains_by_fam": boot_gains_by_fam,
    }


def aggregate_single_verdict_d3b(
    per_model_pts: Dict[str, float],
    per_model_boots: Dict[str, np.ndarray],
    excluded_models: Sequence[str] = ("qwen38_27b",),
    margin: float = DEFAULT_MARGIN,
    is_privileged: bool = True,
    target_hw: float = DEFAULT_HALF_WIDTH_TARGET,
) -> Dict[str, Any]:
    """D3-b: Compute ONE confirmatory verdict per primary on the mean over all scored models
    that neither wrote nor verified the stories, using joint family/setting bootstrap draws.
    Prints achieved 98.75% half-width and, if > 0.05, smallest margin at which absence could be shown."""
    excl_set = set(excluded_models)
    included = [m for m in per_model_pts if m not in excl_set]
    assert included, "No non-excluded models available for D3-b verdict!"

    pt_mean = float(np.mean([per_model_pts[m] for m in included]))
    boot_mean = np.mean(np.stack([per_model_boots[m] for m in included], axis=0), axis=0)
    ci9875 = ci_9875(boot_mean)
    ci95 = ci_95(boot_mean)
    hw9875 = 0.5 * (ci9875[1] - ci9875[0])
    verdict = classify_verdict_133f(ci9875, margin=margin, is_privileged=is_privileged)
    smallest_abs_margin = round(max(abs(ci9875[0]), abs(ci9875[1])), 6) if hw9875 > target_hw else None

    per_model_table = {}
    for m in per_model_pts:
        m_ci = ci_9875(per_model_boots[m])
        per_model_table[m] = {
            "point": round(float(per_model_pts[m]), 6),
            "ci9875": m_ci,
            "included_in_primary_verdict": m not in excl_set,
        }
    return {
        "included_models": included,
        "excluded_models": sorted(excl_set & set(per_model_pts.keys())),
        "mean_point": round(pt_mean, 6),
        "mean_ci95": ci95,
        "mean_ci9875": ci9875,
        "achieved_half_width_9875": round(hw9875, 6),
        "margin": float(margin),
        "smallest_absence_margin_if_hw_gt_005": smallest_abs_margin,
        "verdict": verdict,
        "per_model": per_model_table,
    }


def summarize_length_distribution_d3d(word_counts_by_class: Dict[str, Sequence[int]]) -> Dict[str, Any]:
    """D3-d: Pre-extraction word-count distribution audit by class."""
    out: Dict[str, Any] = {}
    for c, wcs in word_counts_by_class.items():
        a = np.asarray(wcs, dtype=np.float64)
        out[c] = {
            "n": int(len(a)),
            "mean": round(float(a.mean()), 3),
            "sd": round(float(a.std(ddof=0)), 3),
            "min": int(a.min()),
            "p10": round(float(np.percentile(a, 10)), 2),
            "median": round(float(np.median(a)), 2),
            "p90": round(float(np.percentile(a, 90)), 2),
            "max": int(a.max()),
        }
    classes = list(word_counts_by_class.keys())
    if len(classes) >= 2:
        means = [out[c]["mean"] for c in classes]
        out["max_class_mean_gap_words"] = round(float(max(means) - min(means)), 3)
    return out


def match_length_strata_d3d(
    wcs_a: Sequence[int],
    wcs_b: Sequence[int],
    bin_width: int = 10,
    seed: int = 13364,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    """D3-d: Seeded equal-count length-bin matching across two classes (10-word bins).
    Returns sorted matched integer index arrays `(idx_a, idx_b, diagnostics)`."""
    rng = np.random.default_rng(seed)
    wa = np.asarray(wcs_a, dtype=np.int32)
    wb = np.asarray(wcs_b, dtype=np.int32)
    bins_a: Dict[int, List[int]] = {}
    bins_b: Dict[int, List[int]] = {}
    for i, w in enumerate(wa.tolist()):
        b = int((w // bin_width) * bin_width)
        bins_a.setdefault(b, []).append(i)
    for i, w in enumerate(wb.tolist()):
        b = int((w // bin_width) * bin_width)
        bins_b.setdefault(b, []).append(i)

    sel_a: List[int] = []
    sel_b: List[int] = []
    bin_diag: Dict[str, Any] = {}
    for b in sorted(set(bins_a.keys()) | set(bins_b.keys())):
        la = list(bins_a.get(b, []))
        lb = list(bins_b.get(b, []))
        m = min(len(la), len(lb))
        if m > 0:
            rng.shuffle(la)
            rng.shuffle(lb)
            sel_a.extend(la[:m])
            sel_b.extend(lb[:m])
        bin_diag[f"{b}_{b + bin_width - 1}"] = {"raw_a": len(la), "raw_b": len(lb), "matched_each": m}
    idx_a = np.array(sorted(sel_a), dtype=np.int32)
    idx_b = np.array(sorted(sel_b), dtype=np.int32)
    diag = {
        "bin_width": int(bin_width),
        "seed": int(seed),
        "n_matched_each": int(len(idx_a)),
        "mean_a_matched": round(float(wa[idx_a].mean()), 3) if len(idx_a) else None,
        "mean_b_matched": round(float(wb[idx_b].mean()), 3) if len(idx_b) else None,
        "bins": bin_diag,
    }
    return idx_a, idx_b, diag


def apply_d3d_length_verdict_rule(verdict_unmatched: str, verdict_matched: str) -> Dict[str, Any]:
    """D3-d: If matched and unmatched length-strata analyses carry different verdict words,
    read the primary as UNDETERMINED."""
    agree = (verdict_unmatched == verdict_matched)
    return {
        "verdict_unmatched": verdict_unmatched,
        "verdict_length_matched": verdict_matched,
        "length_strata_agree": bool(agree),
        "final_primary_verdict": verdict_unmatched if agree else "UNDETERMINED",
    }


# ---------------------------------------------------------------------------
# 133x / 133af Unified Model Scorecard Schema Builder (probe version v1.0)
# ---------------------------------------------------------------------------

def build_model_scorecard_v1(
    model_id: str,
    checkpoint_flag: str,
    authorship_role: str,
    part_a_checks: Dict[str, Any],
    part_b_primaries: Optional[Dict[str, Any]],
    part_c_ladder: Optional[Dict[str, Any]],
    depth_grid: Optional[Dict[str, Any]],
    read_positions: Sequence[str],
    hashes: Dict[str, Any],
    stack: str = "unspecified",
    margin: float = DEFAULT_MARGIN,
    depths_tested: Sequence[int] = (15, 30, 50, 70, 85, 90),
    nonlinear_133ad: Optional[Dict[str, Any]] = None,
    continuation_133ae: Optional[Dict[str, Any]] = None,
    verifier_model_id: str = "Qwen3.8-27B",
) -> Dict[str, Any]:
    """133x + 133af + 133z-2 + Point F Qwen verifier disclosure: One entry point -> scorecard JSON.
    HARD GATE: A model that fails Part A receives NO Part B verdict!
    Mandatory 133af limits block is always printed on every scorecard.
    """
    part_a_passed = bool(part_a_checks.get("overall_passed", False))
    if not part_a_passed:
        gated_part_b = {
            "status": "NO_VERDICT_PART_A_FAILED_OR_INCOMPLETE",
            "primaries_bonferroni_4": None,
        }
    else:
        gated_part_b = part_b_primaries if part_b_primaries is not None else {
            "status": "PENDING_AUTHOR_GO_133o",
            "primaries_bonferroni_4": None,
        }
    is_qwen = "qwen" in model_id.lower()
    verifier_note = (
        f"A Qwen model ({verifier_model_id}) was the verifier for Parts B1 and B3."
        if is_qwen
        else None
    )
    return {
        "probe_version": PROBE_VERSION,
        "bonferroni_family_size": 4,
        "ci_level_pct": 98.75,
        "model_id": model_id,
        "checkpoint_flag": checkpoint_flag,
        "authorship_role": authorship_role,
        "verifier_model_id": verifier_model_id,
        "verifier_same_family_disclosure": verifier_note,
        "stack": stack,
        "part_a_passed": part_a_passed,
        "part_a": part_a_checks,
        "part_a_133m_static_embedding_deviation_record": {
            "date": "2026-11-30",
            "lexical_at_chance_gate_scope": "9 word and character count members only",
            "static_embedding_cross_script_top1_kjv_ru_range": [0.165, 0.805],
            "static_embedding_cross_script_top1_kjv_he_range": [0.03125, 0.35625],
        },
        "part_b": gated_part_b,
        "part_b_nonlinear_sensitivity_133ad": nonlinear_133ad,
        "part_b_continuation_choice_133ae": continuation_133ae,
        "part_c": part_c_ladder if part_c_ladder is not None else {"status": "PENDING_AUTHOR_GO_133o"},
        "depth_grid": depth_grid,
        "read_positions": list(read_positions),
        "limits_133af": {
            "model_tested": model_id,
            "checkpoint_flag": checkpoint_flag,
            "stack": stack,
            "depths": list(depths_tested),
            "read_positions": list(read_positions),
            "readout_scope": "linear readouts unless 133ad is cited",
            "modality": "text only",
            "margin_top1": float(margin),
            "scope_rule": "No claim is wider than these limits.",
        },
        "hashes": hashes,
    }


# ---------------------------------------------------------------------------
# Pure Synthetic Self-Test (touches ZERO real data)
# ---------------------------------------------------------------------------

def run_self_test() -> None:
    rng = np.random.default_rng(13399)
    # 1. Verdict classifier 133f + single registered margin constant (DEFAULT_MARGIN == 0.10)
    assert DEFAULT_MARGIN == 0.10 and DEFAULT_HALF_WIDTH_TARGET == 0.05
    assert classify_verdict_133f([0.01, 0.08], is_privileged=True) == "SHOWN"
    assert classify_verdict_133f([-0.09, -0.02], is_privileged=True) == "CONTROL AHEAD"
    assert classify_verdict_133f([-0.08, 0.08], is_privileged=True) == "SHOWN ABSENT AT THE MARGIN"
    assert classify_verdict_133f([-0.02, 0.11], is_privileged=True) == "UNDETERMINED"
    assert classify_verdict_133f([-0.09, -0.02], is_privileged=False) == "SHOWN ABSENT AT THE MARGIN"
    assert classify_verdict_133f([-0.12, -0.02], is_privileged=False) == "UNDETERMINED"

    # 2. Cross-fitted ridge residualizer removes pure lexical signal and preserves orthogonal signal
    N_tr, N_te, D = 120, 80, 32
    vocab_words = [f"w{i}" for i in range(40)]
    def mk_txt(n):
        return [" ".join(rng.choice(vocab_words, size=12)) for _ in range(n)]
    tx_tr, tx_te = mk_txt(N_tr), mk_txt(N_te)
    emb_tr = rng.normal(0, 1, (N_tr, 16))
    emb_te = rng.normal(0, 1, (N_te, 16))
    W_true = rng.normal(0, 1, (16, D))
    Y_tr = emb_tr @ W_true + rng.normal(0, 0.05, (N_tr, D))
    Y_te = emb_te @ W_true + rng.normal(0, 0.05, (N_te, D))
    grps = [f"g{i // 4}" for i in range(N_tr)]
    R_te, _, diag = fit_and_residualize_lexical_ridge(tx_tr, emb_tr, Y_tr, grps, tx_te, emb_te, Y_te)
    assert diag["eval_lexical_r2_frob"] > 0.70, diag

    # 3. Cross-script retrieval: exact match when B == A + noise; chance when orthogonal sparse
    A = rng.normal(0, 1, (50, 32)) + 3.0
    B = A + rng.normal(0, 0.2, (50, 32)) - 5.0
    cs = eval_cross_script_retrieval(A, B, center_within_lang=True)
    assert cs["top1_mean"] > 0.95, cs
    tf = TfidfModel("word")
    X_en = tf.fit_transform([f"alpha{i} beta{i}" for i in range(30)])
    X_ru = tf.transform([f"кириллица{i} слово{i}" for i in range(30)])
    cs_zero = eval_cross_script_retrieval(X_en, X_ru, center_within_lang=True)
    assert abs(cs_zero["top1_mean"] - 1.0 / 30.0) < 1e-12, cs_zero

    # 3b. Cross-script D2-a fusion gain test (noise word baseline + informative model -> strong positive gain)
    M_f = 30
    ch_f = np.repeat(np.arange(10), 3).astype(np.int32)
    draws_f = make_cluster_bootstrap_draws(10, 200, 13398)
    sel_w = {"w0": rng.normal(0, 1, (M_f, M_f)), "w1": rng.normal(0, 1, (M_f, M_f))}
    te_w = {"w0": rng.normal(0, 1, (M_f, M_f)), "w1": rng.normal(0, 1, (M_f, M_f))}
    sel_m = dict(sel_w, model=np.eye(M_f) * 3.0 + rng.normal(0, 0.2, (M_f, M_f)))
    te_m = dict(te_w, model=np.eye(M_f) * 3.0 + rng.normal(0, 0.2, (M_f, M_f)))
    f0 = fit_and_apply_cross_script_fusion_d2a(sel_w, ch_f, 10, te_w, ch_f, 10, draws_f, seed=1)
    f1 = fit_and_apply_cross_script_fusion_d2a(sel_m, ch_f, 10, te_m, ch_f, 10, draws_f, seed=2)
    assert f1["test_top1"] - f0["test_top1"] > 0.70, (f0["test_top1"], f1["test_top1"])

    # 3c. Deviation 3 (D3-a pooled weights, D3-b single verdict, D3-c headroom, D3-d length matching)
    F_d3 = 16
    N_d3 = F_d3 * 4
    fc_d3 = np.repeat(np.arange(F_d3), 4).astype(np.int32)
    onehot_d3 = np.eye(F_d3, dtype=np.float64)[fc_d3]
    draws_a = make_cluster_bootstrap_draws(F_d3, 300, 13395)
    draws_c = make_cluster_bootstrap_draws(F_d3, 300, 13396)
    sel_word_d3 = {
        "myth": {"w0": onehot_d3 * 0.4 + rng.normal(0, 1.0, (N_d3, F_d3)), "w1": rng.normal(0, 1.0, (N_d3, F_d3))},
        "control": {"w0": onehot_d3 * 1.4 + rng.normal(0, 1.0, (N_d3, F_d3)), "w1": rng.normal(0, 1.0, (N_d3, F_d3))},
    }
    te_word_d3 = {
        "myth": {"w0": onehot_d3 * 0.4 + rng.normal(0, 1.0, (N_d3, F_d3)), "w1": rng.normal(0, 1.0, (N_d3, F_d3))},
        "control": {"w0": onehot_d3 * 1.4 + rng.normal(0, 1.0, (N_d3, F_d3)), "w1": rng.normal(0, 1.0, (N_d3, F_d3))},
    }
    sel_mod_d3 = {
        "myth": onehot_d3 * 3.5 + rng.normal(0, 0.5, (N_d3, F_d3)),
        "control": rng.normal(0, 1.0, (N_d3, F_d3)),
    }
    te_mod_d3 = {
        "myth": onehot_d3 * 3.5 + rng.normal(0, 0.5, (N_d3, F_d3)),
        "control": rng.normal(0, 1.0, (N_d3, F_d3)),
    }
    d3_res = eval_d3a_pooled_fusion_gain_contrast(
        sel_word_d3, sel_mod_d3, {"myth": fc_d3, "control": fc_d3}, {"myth": F_d3, "control": F_d3},
        te_word_d3, te_mod_d3, {"myth": fc_d3, "control": fc_d3}, {"myth": fc_d3, "control": fc_d3},
        {"myth": F_d3, "control": F_d3}, {"myth": draws_a, "control": draws_c},
        model_key="m1", seed=13397,
    )
    assert d3_res["contrast_arch_minus_ctrl"]["diff_fusion_gain"] > 0.30, d3_res["contrast_arch_minus_ctrl"]
    assert d3_res["contrast_arch_minus_ctrl"]["diff_ci9875"][0] > 0.0, d3_res["contrast_arch_minus_ctrl"]
    assert d3_res["headroom_d3c"]["headroom_reporting_triggered_gt_002"] is True, d3_res["headroom_d3c"]

    d3b = aggregate_single_verdict_d3b(
        {"m1": d3_res["contrast_arch_minus_ctrl"]["diff_fusion_gain"], "qwen38_27b": -0.50},
        {"m1": d3_res["_boot_diff_gain"], "qwen38_27b": np.full(300, -0.50)},
        excluded_models=("qwen38_27b",),
        is_privileged=True,
    )
    assert d3b["verdict"] == "SHOWN" and d3b["margin"] == DEFAULT_MARGIN == 0.10, d3b
    assert d3b["included_models"] == ["m1"] and d3b["excluded_models"] == ["qwen38_27b"], d3b
    d3b_abs = aggregate_single_verdict_d3b(
        {"m1": 0.01},
        {"m1": np.linspace(-0.075, 0.075, 300)},
        excluded_models=("qwen38_27b",),
        is_privileged=True,
    )
    assert d3b_abs["margin"] == DEFAULT_MARGIN == 0.10 and d3b_abs["verdict"] == "SHOWN ABSENT AT THE MARGIN", d3b_abs

    ld_sum = summarize_length_distribution_d3d({"myth": [105, 115, 125, 135], "control": [104, 114, 124, 134]})
    assert ld_sum["max_class_mean_gap_words"] == 1.0, ld_sum
    ia, ib, ldiag = match_length_strata_d3d([102, 108, 125, 135], [105, 115, 122, 132], bin_width=10, seed=13364)
    assert len(ia) == len(ib) == 3 and ldiag["n_matched_each"] == 3, ldiag
    assert apply_d3d_length_verdict_rule("SHOWN", "UNDETERMINED")["final_primary_verdict"] == "UNDETERMINED"
    assert apply_d3d_length_verdict_rule("SHOWN", "SHOWN")["final_primary_verdict"] == "SHOWN"

    # 3d. Deviation 6 Point 4: B3 one-shot cross-setting role matching (chance 0.125) + D3-a fusion contrast
    assert B3_SCORING_MODE == "oneshot_cross_setting_matching" and B3_PARITY_GATE_MAX_DIFF == 0.05
    S_b3, R_b3 = 10, 8
    s_b3 = np.repeat(np.arange(S_b3), R_b3).astype(np.int32)
    r_b3 = np.tile(np.arange(R_b3), S_b3).astype(np.int32)
    pm_b3 = build_b3_oneshot_pairs(s_b3, r_b3, n_roles=R_b3)
    dr_b3 = make_cluster_bootstrap_draws(S_b3, 200, 13389)
    # Random noise Gram -> near 0.125; pure role-aligned Gram -> 1.0
    X_noise = rng.normal(0, 1, (S_b3 * R_b3, 32))
    G_noise = centered_gram(X_noise, center=True)
    res_n = score_b3_oneshot_pair_scores(compute_b3_oneshot_pair_scores(G_noise, pm_b3), pm_b3, dr_b3)
    assert 0.0 <= res_n["oneshot_top1"] <= 0.35, res_n
    role_proto = rng.normal(0, 1, (R_b3, 32))
    X_sig = role_proto[r_b3] + rng.normal(0, 0.1, (S_b3 * R_b3, 32))
    G_sig = centered_gram(X_sig, center=True)
    res_s = score_b3_oneshot_pair_scores(compute_b3_oneshot_pair_scores(G_sig, pm_b3), pm_b3, dr_b3)
    assert res_s["oneshot_top1"] > 0.98, res_s
    os_fams = ("jung_figures", "belbin_team", "benne_sheats_group")
    sel_w_os = {f: {"w0": compute_b3_oneshot_pair_scores(G_noise, pm_b3)} for f in os_fams}
    te_w_os = {f: {"w0": compute_b3_oneshot_pair_scores(G_noise, pm_b3)} for f in os_fams}
    sel_m_os = {
        "jung_figures": compute_b3_oneshot_pair_scores(G_sig, pm_b3),
        "belbin_team": compute_b3_oneshot_pair_scores(G_noise, pm_b3),
        "benne_sheats_group": compute_b3_oneshot_pair_scores(G_noise, pm_b3),
    }
    te_m_os = dict(sel_m_os)
    os_d3 = eval_b3_oneshot_fusion_d3a(
        sel_w_os, {f: pm_b3 for f in os_fams}, te_w_os, {f: pm_b3 for f in os_fams},
        {f: dr_b3 for f in os_fams}, "m1", sel_m_os, te_m_os, seed=13390,
    )
    assert os_d3["scoring_mode"] == B3_SCORING_MODE
    assert os_d3["contrast_jung_minus_pooled_controls"]["diff_fusion_gain"] > 0.50, os_d3["contrast_jung_minus_pooled_controls"]
    rnames_os = {f: [f"role_{i}" for i in range(R_b3)] for f in os_fams}
    d7_res = eval_b3_oneshot_within_family_d7(
        sel_w_os, {f: pm_b3 for f in os_fams}, te_w_os, {f: pm_b3 for f in os_fams},
        {f: dr_b3 for f in os_fams}, rnames_os, "m1", sel_m_os, te_m_os, seed=13391,
    )
    assert d7_res["jung_vs_control_verdict"] == "NOT_SCORED_PARITY_GATE_FAILED"
    assert d7_res["by_family"]["jung_figures"]["adds_beyond_words_9875"] is True
    assert d7_res["role_level_table_32"]["descriptive_only"] is True
    assert d7_res["role_level_table_32"]["no_verdict_words"] is True
    assert d7_res["role_level_table_32"]["no_privilege_claim"] is True
    assert len(d7_res["role_level_table_32"]["rows"]) == len(os_fams) * R_b3

    # 4. Scorecard Part A hard gate + 133af limits block (margin_top1 == 0.10) + Point F Qwen verifier disclosure
    sc = build_model_scorecard_v1("test_m", "chat-tuned", "independent", {"overall_passed": False}, {"p1": "SHOWN"}, None, None, ["word_mean"], {}, stack="mlx_4bit")
    assert sc["part_b"]["primaries_bonferroni_4"] is None and not sc["part_a_passed"]
    assert sc["limits_133af"]["modality"] == "text only" and sc["ci_level_pct"] == 98.75
    assert sc["limits_133af"]["margin_top1"] == DEFAULT_MARGIN == 0.10
    assert sc["verifier_same_family_disclosure"] is None
    sc_q = build_model_scorecard_v1("qwen35_9b", "chat-tuned", "independent", {"overall_passed": True}, {"p1": "SHOWN"}, None, None, ["word_mean"], {}, stack="mlx_8bit")
    assert sc_q["limits_133af"]["margin_top1"] == DEFAULT_MARGIN == 0.10
    assert sc_q["verifier_same_family_disclosure"] is not None and "Qwen" in sc_q["verifier_same_family_disclosure"]

    print(
        f"ARCHETYPE_PROBE_V1_SELF_TEST_OK ridge_r2={diag['eval_lexical_r2_frob']:.4f} "
        f"xscript_sig={cs['top1_mean']:.4f} xscript_zero={cs_zero['top1_mean']:.4f} "
        f"d3a_diff={d3_res['contrast_arch_minus_ctrl']['diff_fusion_gain']:.4f}",
        flush=True,
    )


if __name__ == "__main__":
    run_self_test()
