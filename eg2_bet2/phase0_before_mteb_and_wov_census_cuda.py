"""Bet 2 Phase 0: Official Before HF MTEB (768d & mrl256) + 24L / 96-Head W_OV Census.

Runs on pinned google/embeddinggemma-2 (270M text-only backbone, strict fp32, TF32=False):
  Part A:
    - Official HF MTEB 2.28.4 Before baseline across 10 core tasks spanning Retrieval (4),
      STS (3), PairClassification (2), and Reranking (1) at BOTH 768-d and mrl256.
    - Exact Mouse SEED=303 sealed-test parity check on NevIR (1,383), PAWS-Wiki (8,000),
      and BEIR SciFact (300 Q / 5,183 docs) at max_length=512.
  Part B (strictly on disjoint validation / train dev splits — ZERO test leakage!):
    - B1: 24-layer (L00..L23) Held>Said trajectory (native 512d, projected 768d, strict
          5-fold OOF linear probes, token-level Chamfer order asymmetry vs mean-pool
          washout on PAWS, and L23 spectral band_k decomposition).
    - B2: Full 96-head (24L x 4H) exact causal Zero-Knockout (KO) sweep on NevIR_ret,
          NevIR_sts, PAWS_val, and SciFact_dev.
    - B3: Full 96-head bidirectional attention routing (prefix sink, diff-token/negation
          lift, self-attention), exact linearized per-head DLA into 768-d cosine margins,
          and pure frozen W_OV negation-write polarity (analogous to Paper 1 M7-G1b).
    - B4: Ranked mechanistic head blueprint separating Lens 1 (Always-On Order + Negation
          Guard) vs Lens 2 (Toggleable Anti-Surface ARN Far) and Stay-Out SciFact Pillars.

Modes:
  --mode prefetch   CPU-only download of the 10 MTEB datasets into HF cache.
  --mode self_test  Fast GPU parity, hook exactness, DLA, adapter, & leak verification.
  --mode run        Full Phase 0 execution (HF_HUB_OFFLINE=1 recommended after prefetch).
"""

from __future__ import annotations

import argparse
import difflib
import gc
import math
import os
import re
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Sequence

import mteb
import numpy as np
import pyarrow.parquet as pq
import torch
import torch.nn.functional as F
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

from eg2_model_utils import (
    EG2_DEFAULT_LOCAL_DIR,
    EG2_DEFAULT_PARQUET_DIR,
    EG2_OUT_DIM,
    MRL_DIM,
    PROMPT_DOCUMENT_NONE,
    PROMPT_FACT_QUERY,
    PROMPT_SEARCH_QUERY,
    PROMPT_STS,
    EG2LocalFP32MTEBAdapter,
    assert_no_raw_text_or_path_leaks,
    build_length_sorted_batches,
    check_gpu_power_cap,
    clear_cuda_cache_and_assert_vram,
    encode_texts_fp32,
    enforce_tf32_off,
    load_eg2_text_fp32,
    save_json_atomic,
    truncate_mrl_l2,
)

SEED_CENSUS = 20261210

OFFICIAL_MTEB_TASKS: tuple[tuple[str, str], ...] = (
    # (task_name, category)
    ("SciFact", "Retrieval"),
    ("ArguAna", "Retrieval"),
    ("NFCorpus", "Retrieval"),
    ("SCIDOCS", "Retrieval"),
    ("STSBenchmark", "STS"),
    ("SICK-R", "STS"),
    ("STS15", "STS"),
    ("SprintDuplicateQuestions", "PairClassification"),
    ("TwitterSemEval2015", "PairClassification"),
    ("AskUbuntuDupQuestions", "Reranking"),
)

# Exact Mouse SEED=303 (Mac MPS fp32, native_or_chunk512) anchors for parity reporting
MOUSE_SEED303_ANCHORS: dict[str, float] = {
    "nevir_ret_768": 0.13738,
    "nevir_ret_mrl256": 0.13087,
    "nevir_sts_768": 0.26970,
    "paws_sts_768": 0.64829,
    "paws_sts_mrl256": 0.65040,
    "scifact_fact_768": 0.86446,
    "scifact_fact_mrl256": 0.83066,
}

NEGATION_CUE_WORDS: frozenset[str] = frozenset(
    {
        "no", "not", "never", "none", "neither", "nor", "nothing", "nobody",
        "nowhere", "without", "cannot", "cant", "dont", "doesnt", "didnt",
        "isnt", "arent", "wasnt", "werent", "wont", "wouldnt", "shouldnt",
        "couldnt", "havent", "hasnt", "hadnt", "n't", "hardly", "barely",
        "scarcely", "seldom", "rarely", "except", "unless", "unlike",
        "false", "incorrect", "unable", "unlikely", "lack", "lacks", "lacking",
        "fail", "fails", "failed", "absence", "absent", "exclude", "excludes",
        "excluding", "refuse", "refused", "deny", "denies", "denied",
    }
)
_WORD_RE = re.compile(r"[a-z0-9']+")


# ============================================================================
# 1. Metric & Statistical Helpers
# ============================================================================
def word_count(text: str) -> int:
    return max(1, len(_WORD_RE.findall(text.lower())))


def safe_spearman(x: np.ndarray, y: np.ndarray) -> float:
    if len(x) < 3 or np.std(x) < 1e-12 or np.std(y) < 1e-12:
        return 0.0
    val = spearmanr(x, y).statistic
    return 0.0 if (val is None or math.isnan(float(val))) else float(val)


def score_nevir_embeddings(
    e_q1: np.ndarray,
    e_q2: np.ndarray,
    e_d1: np.ndarray,
    e_d2: np.ndarray,
    log_words: np.ndarray | None = None,
) -> dict[str, float]:
    c11 = np.sum(e_q1 * e_d1, axis=-1)
    c12 = np.sum(e_q1 * e_d2, axis=-1)
    c22 = np.sum(e_q2 * e_d2, axis=-1)
    c21 = np.sum(e_q2 * e_d1, axis=-1)
    hit1 = (c11 > c12).astype(np.float64)
    hit2 = (c22 > c21).astype(np.float64)
    pair_hit = hit1 * hit2
    margin = 0.5 * ((c11 - c12) + (c22 - c21))
    cos_q12 = np.sum(e_q1 * e_q2, axis=-1)
    cos_d12 = np.sum(e_d1 * e_d2, axis=-1)
    out = {
        "pair_acc": float(np.mean(pair_hit)),
        "q1_acc": float(np.mean(hit1)),
        "q2_acc": float(np.mean(hit2)),
        "quad_margin": float(np.mean(margin)),
        "cos_q1_q2": float(np.mean(cos_q12)),
        "cos_d1_d2": float(np.mean(cos_d12)),
    }
    if log_words is not None:
        out["corr_margin_log_words"] = safe_spearman(margin, log_words)
    return out


def score_paws_embeddings(
    e_s1: np.ndarray,
    e_s2: np.ndarray,
    labels: np.ndarray,
    log_words: np.ndarray | None = None,
) -> dict[str, float]:
    cos = np.sum(e_s1 * e_s2, axis=-1)
    para_mask = labels == 1
    swap_mask = labels == 0
    auroc = float(roc_auc_score(labels, cos)) if (para_mask.any() and swap_mask.any()) else 0.5
    mean_para = float(np.mean(cos[para_mask])) if para_mask.any() else 0.0
    mean_swap = float(np.mean(cos[swap_mask])) if swap_mask.any() else 0.0
    out = {
        "auroc": auroc,
        "mean_para_cos": mean_para,
        "mean_swap_cos": mean_swap,
        "cos_gap": float(mean_para - mean_swap),
    }
    if log_words is not None:
        out["corr_cos_log_words"] = safe_spearman(cos, log_words)
    return out


def compute_ndcg_at_k(
    q_embs: np.ndarray,
    d_embs: np.ndarray,
    q_ids: Sequence[str],
    d_ids: Sequence[str],
    qrels: dict[str, dict[str, int]],
    k: int = 10,
    doc_log_words: np.ndarray | None = None,
) -> dict[str, float]:
    scores = q_embs @ d_embs.T  # (n_q, n_d)
    ndcgs: list[float] = []
    top1_len_corrs: list[float] = []
    for qi, qid in enumerate(q_ids):
        rels = qrels.get(qid, {})
        if not rels:
            continue
        row = scores[qi]
        top_idx = np.argpartition(-row, min(k, len(row) - 1))[:k]
        top_idx = top_idx[np.argsort(-row[top_idx])]
        dcg = 0.0
        for rank, di in enumerate(top_idx):
            rel = rels.get(d_ids[di], 0)
            if rel > 0:
                dcg += (2.0**rel - 1.0) / math.log2(rank + 2.0)
        ideal_rels = sorted((r for r in rels.values() if r > 0), reverse=True)[:k]
        idcg = sum((2.0**r - 1.0) / math.log2(rank + 2.0) for rank, r in enumerate(ideal_rels))
        ndcgs.append(dcg / idcg if idcg > 0 else 0.0)
        if doc_log_words is not None:
            top1_len_corrs.append(safe_spearman(row, doc_log_words))
    out = {
        "ndcg_at_10": float(np.mean(ndcgs)) if ndcgs else 0.0,
        "n_eval_queries": int(len(ndcgs)),
    }
    if top1_len_corrs:
        out["mean_corr_score_log_words"] = float(np.mean(top1_len_corrs))
    return out


def score_scifact_triples(
    e_q: np.ndarray,
    e_pos: np.ndarray,
    e_neg: np.ndarray,
) -> dict[str, float]:
    cp = np.sum(e_q * e_pos, axis=-1)
    cn = np.sum(e_q * e_neg, axis=-1)
    diff = cp - cn
    return {
        "pair_acc": float(np.mean(diff > 0.0)),
        "margin": float(np.mean(diff)),
        "mean_pos_cos": float(np.mean(cp)),
        "mean_neg_cos": float(np.mean(cn)),
    }


def strict_5fold_oof_linear_probe(
    X: np.ndarray,
    y: np.ndarray,
    seed: int = SEED_CENSUS,
    c_val: float = 0.1,
) -> dict[str, float]:
    """Strict 5-fold stratified OOF linear probe with scaling fitted INSIDE each fold."""
    y_int = np.asarray(y, dtype=np.int64)
    n_classes = len(np.unique(y_int))
    min_class = min(int(np.sum(y_int == c)) for c in np.unique(y_int))
    n_splits = min(5, min_class)
    if n_classes < 2 or n_splits < 2:
        return {"oof_acc": 0.5, "oof_auroc": 0.5}
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    oof_probs = np.zeros(len(y_int), dtype=np.float64)
    for tr, va in skf.split(X, y_int):
        scaler = StandardScaler()
        X_tr = scaler.fit_transform(X[tr])
        X_va = scaler.transform(X[va])
        clf = LogisticRegression(C=c_val, max_iter=500, solver="lbfgs", random_state=seed)
        clf.fit(X_tr, y_int[tr])
        oof_probs[va] = clf.predict_proba(X_va)[:, 1]
    return {
        "oof_acc": float(np.mean((oof_probs >= 0.5).astype(np.int64) == y_int)),
        "oof_auroc": float(roc_auc_score(y_int, oof_probs)),
    }


# ============================================================================
# 2. Data Loaders (Sealed Test Splits vs Disjoint Census Dev Splits)
# ============================================================================
def load_nevir_split(parquet_dir: Path, split: str) -> dict[str, Any]:
    tbl = pq.read_table(parquet_dir / "nevir" / f"{split}.parquet").to_pydict()
    return {
        "q1": [str(x) for x in tbl["q1"]],
        "q2": [str(x) for x in tbl["q2"]],
        "doc1": [str(x) for x in tbl["doc1"]],
        "doc2": [str(x) for x in tbl["doc2"]],
        "n": len(tbl["q1"]),
    }


def load_paws_split(parquet_dir: Path, split: str) -> dict[str, Any]:
    tbl = pq.read_table(parquet_dir / "labeled_final" / f"{split}.parquet").to_pydict()
    return {
        "s1": [str(x) for x in tbl["sentence1"]],
        "s2": [str(x) for x in tbl["sentence2"]],
        "labels": np.asarray(tbl["label"], dtype=np.int64),
        "n": len(tbl["sentence1"]),
    }


def load_scifact_split(parquet_dir: Path, qrels_split: str) -> dict[str, Any]:
    bdir = parquet_dir / "beir_scifact"
    c = pq.read_table(bdir / "corpus.parquet").to_pydict()
    q = pq.read_table(bdir / "queries.parquet").to_pydict()
    r = pq.read_table(bdir / f"qrels_{qrels_split}.parquet").to_pydict()

    doc_ids = [str(x) for x in c["_id"]]
    doc_titles = [str(x or "").strip() for x in c["title"]]
    doc_bodies = [str(x or "").strip() for x in c["text"]]
    # Mouse SEED=303 exact concatenation: title + " " + text
    doc_texts_mouse = [f"{ti} {tx}".strip() for ti, tx in zip(doc_titles, doc_bodies)]

    q_id_to_text = {str(qid): str(tx or "") for qid, tx in zip(q["_id"], q["text"])}
    qrels: dict[str, dict[str, int]] = defaultdict(dict)
    for qid, cid, sc in zip(r["query-id"], r["corpus-id"], r["score"]):
        if int(sc) > 0:
            qrels[str(qid)][str(cid)] = int(sc)

    eval_qids = sorted(qid for qid in qrels.keys() if qid in q_id_to_text)
    eval_qtexts = [q_id_to_text[qid] for qid in eval_qids]
    return {
        "doc_ids": doc_ids,
        "doc_titles": doc_titles,
        "doc_bodies": doc_bodies,
        "doc_texts_mouse": doc_texts_mouse,
        "q_ids": eval_qids,
        "q_texts": eval_qtexts,
        "qrels": dict(qrels),
    }


def build_disjoint_census_slices(
    parquet_dir: Path,
    model: Any,
    tokenizer: Any,
    device: str | torch.device,
    *,
    n_nevir_b1: int = 225,
    n_nevir_ko: int = 128,
    n_paws_b1: int = 400,
    n_paws_ko: int = 256,
    n_sf_b1: int = 200,
    n_sf_ko: int = 128,
    seed: int = SEED_CENSUS,
) -> dict[str, Any]:
    """Construct 100% test-disjoint validation/train census slices + hard negatives."""
    rng = np.random.default_rng(seed)

    # 1. NevIR validation (225 rows total, disjoint from test 1,383)
    nv = load_nevir_split(parquet_dir, "validation")
    idx_nv = rng.permutation(nv["n"])[: min(n_nevir_b1, nv["n"])]
    nevir_b1 = {
        "q1": [nv["q1"][i] for i in idx_nv],
        "q2": [nv["q2"][i] for i in idx_nv],
        "doc1": [nv["doc1"][i] for i in idx_nv],
        "doc2": [nv["doc2"][i] for i in idx_nv],
        "n": int(len(idx_nv)),
        "n_ko": int(min(n_nevir_ko, len(idx_nv))),
    }

    # 2. PAWS-Wiki validation (8,000 rows, balanced para/swap, disjoint from test 8,000)
    pw = load_paws_split(parquet_dir, "validation")
    pos_i = np.where(pw["labels"] == 1)[0]
    neg_i = np.where(pw["labels"] == 0)[0]
    half_b1 = min(n_paws_b1 // 2, len(pos_i), len(neg_i))
    sel_pos = rng.choice(pos_i, size=half_b1, replace=False)
    sel_neg = rng.choice(neg_i, size=half_b1, replace=False)
    # Interleave pos/neg so prefix [:n_paws_ko] is ALSO strictly 50/50 balanced!
    interleaved = np.empty(2 * half_b1, dtype=np.int64)
    interleaved[0::2] = sel_pos
    interleaved[1::2] = sel_neg
    paws_b1 = {
        "s1": [pw["s1"][i] for i in interleaved],
        "s2": [pw["s2"][i] for i in interleaved],
        "labels": pw["labels"][interleaved],
        "n": int(len(interleaved)),
        "n_ko": int(min(n_paws_ko, len(interleaved))),
    }

    # 3. SciFact train qrels (disjoint from qrels_test) with base-EG2 top-1 hard negatives
    sf = load_scifact_split(parquet_dir, "train")
    doc_id_to_idx = {did: idx for idx, did in enumerate(sf["doc_ids"])}
    doc_formatted = [f"{PROMPT_DOCUMENT_NONE}{t}" for t in sf["doc_texts_mouse"]]
    q_formatted = [f"{PROMPT_FACT_QUERY}{t}" for t in sf["q_texts"]]
    e_docs = encode_texts_fp32(model, tokenizer, doc_formatted, device=device, max_length=512)
    e_qs = encode_texts_fp32(model, tokenizer, q_formatted, device=device, max_length=512)
    sim_mat = e_qs @ e_docs.T  # (n_q_train, 5183)

    q_order = rng.permutation(len(sf["q_ids"]))
    sf_q: list[str] = []
    sf_pos: list[str] = []
    sf_neg: list[str] = []
    for qi in q_order:
        qid = sf["q_ids"][qi]
        pos_ids = [cid for cid in sf["qrels"][qid].keys() if cid in doc_id_to_idx]
        if not pos_ids:
            continue
        pos_idx = doc_id_to_idx[pos_ids[0]]
        pos_set = {doc_id_to_idx[cid] for cid in pos_ids}
        # Hardest non-relevant corpus doc under untouched EG2
        row = sim_mat[qi].copy()
        for pi in pos_set:
            row[pi] = -1e9
        neg_idx = int(np.argmax(row))
        sf_q.append(sf["q_texts"][qi])
        sf_pos.append(sf["doc_texts_mouse"][pos_idx])
        sf_neg.append(sf["doc_texts_mouse"][neg_idx])
        if len(sf_q) >= n_sf_b1:
            break

    # Also sample 1,000 neutral corpus docs for L23 spectral band PCA fit
    n_pca = min(1000, len(sf["doc_texts_mouse"]))
    pca_doc_idx = rng.choice(len(sf["doc_texts_mouse"]), size=n_pca, replace=False)
    pca_doc_embs = e_docs[pca_doc_idx].copy()

    scifact_b1 = {
        "q": sf_q,
        "pos": sf_pos,
        "neg": sf_neg,
        "n": int(len(sf_q)),
        "n_ko": int(min(n_sf_ko, len(sf_q))),
        "pca_doc_embs": pca_doc_embs,
    }
    return {"nevir": nevir_b1, "paws": paws_b1, "scifact": scifact_b1}


# ============================================================================
# 3. Part A: Official HF MTEB (768d & mrl256) + Mouse SEED=303 Parity
# ============================================================================
def prefetch_mteb_tasks() -> dict[str, Any]:
    task_names = [name for name, _ in OFFICIAL_MTEB_TASKS]
    tasks = mteb.get_tasks(tasks=task_names)
    summary = {}
    for t in tasks:
        t0 = time.time()
        t.load_data()
        summary[t.metadata.name] = {
            "type": str(t.metadata.type),
            "splits": list(t.metadata.eval_splits),
            "load_sec": round(time.time() - t0, 2),
        }
    return summary


def run_official_mteb_suite(
    model: Any,
    tokenizer: Any,
    device: str | torch.device,
    embed_dim: int,
    *,
    max_length: int = 4096,
) -> dict[str, Any]:
    task_names = [name for name, _ in OFFICIAL_MTEB_TASKS]
    cat_map = dict(OFFICIAL_MTEB_TASKS)
    tasks = mteb.get_tasks(tasks=task_names)
    adapter = EG2LocalFP32MTEBAdapter(
        model,
        tokenizer,
        device=device,
        embed_dim=embed_dim,
        max_length=max_length,
        run_tag="eg2_phase0_before",
    )
    t0 = time.time()
    res = mteb.evaluate(
        adapter,
        tasks,
        cache=None,
        show_progress_bar=False,
        raise_error=True,
    )
    elapsed = time.time() - t0

    per_task: dict[str, Any] = {}
    by_cat: dict[str, list[float]] = defaultdict(list)
    for tr in res.task_results:
        tname = str(tr.task_name)
        cat = cat_map.get(tname, "Other")
        split_scores = tr.scores.get("test") or next(iter(tr.scores.values()))
        main_vals = [float(s["main_score"]) for s in split_scores]
        main_score = float(np.mean(main_vals))
        per_task[tname] = {
            "category": cat,
            "main_score": main_score,
            "n_subsets": int(len(split_scores)),
        }
        by_cat[cat].append(main_score)

    cat_means = {cat: float(np.mean(vals)) for cat, vals in sorted(by_cat.items())}
    all_vals = [per_task[name]["main_score"] for name, _ in OFFICIAL_MTEB_TASKS if name in per_task]
    return {
        "embed_dim": int(embed_dim),
        "elapsed_sec": round(elapsed, 2),
        "macro_10_mean": float(np.mean(all_vals)) if all_vals else 0.0,
        "category_means": cat_means,
        "per_task": per_task,
        "prompt_audit": adapter.prompt_audit,
    }


def run_mouse_seed303_parity(
    model: Any,
    tokenizer: Any,
    parquet_dir: Path,
    device: str | torch.device,
) -> dict[str, Any]:
    """Exact sealed-test parity check against Mouse SEED=303 (max_length=512)."""
    out: dict[str, Any] = {}

    # 1. NevIR test (1,383 quads) under eg2_retrieval and eg2_sts
    nv = load_nevir_split(parquet_dir, "test")
    lw_nv = np.log(
        np.array(
            [
                0.25 * (word_count(a) + word_count(b) + word_count(c) + word_count(d))
                for a, b, c, d in zip(nv["q1"], nv["q2"], nv["doc1"], nv["doc2"])
            ],
            dtype=np.float64,
        )
    )
    for mode_name, qp, dp in [
        ("eg2_retrieval", PROMPT_SEARCH_QUERY, PROMPT_DOCUMENT_NONE),
        ("eg2_sts", PROMPT_STS, PROMPT_STS),
    ]:
        all_txt = (
            [f"{qp}{x}" for x in nv["q1"]]
            + [f"{qp}{x}" for x in nv["q2"]]
            + [f"{dp}{x}" for x in nv["doc1"]]
            + [f"{dp}{x}" for x in nv["doc2"]]
        )
        n = nv["n"]
        e768 = encode_texts_fp32(model, tokenizer, all_txt, device=device, max_length=512, embed_dim=768)
        e256 = truncate_mrl_l2(e768, MRL_DIM)
        out[f"nevir_{mode_name}_768"] = score_nevir_embeddings(
            e768[:n], e768[n : 2 * n], e768[2 * n : 3 * n], e768[3 * n :], lw_nv
        )
        out[f"nevir_{mode_name}_mrl256"] = score_nevir_embeddings(
            e256[:n], e256[n : 2 * n], e256[2 * n : 3 * n], e256[3 * n :], lw_nv
        )

    # 2. PAWS-Wiki test (8,000 pairs) under eg2_sts and eg2_raw
    pw = load_paws_split(parquet_dir, "test")
    lw_pw = np.log(
        np.array(
            [0.5 * (word_count(a) + word_count(b)) for a, b in zip(pw["s1"], pw["s2"])],
            dtype=np.float64,
        )
    )
    n_pw = pw["n"]
    for mode_name, pref in [("eg2_sts", PROMPT_STS), ("eg2_raw", "")]:
        all_txt = [f"{pref}{x}" for x in pw["s1"]] + [f"{pref}{x}" for x in pw["s2"]]
        e768 = encode_texts_fp32(model, tokenizer, all_txt, device=device, max_length=512, embed_dim=768)
        e256 = truncate_mrl_l2(e768, MRL_DIM)
        out[f"paws_{mode_name}_768"] = score_paws_embeddings(e768[:n_pw], e768[n_pw:], pw["labels"], lw_pw)
        out[f"paws_{mode_name}_mrl256"] = score_paws_embeddings(e256[:n_pw], e256[n_pw:], pw["labels"], lw_pw)

    # 3. BEIR SciFact test (300 queries / 5,183 corpus, Mouse exact formatting)
    sf = load_scifact_split(parquet_dir, "test")
    doc_lw = np.log(np.array([word_count(x) for x in sf["doc_texts_mouse"]], dtype=np.float64))
    e_docs_768 = encode_texts_fp32(
        model,
        tokenizer,
        [f"{PROMPT_DOCUMENT_NONE}{x}" for x in sf["doc_texts_mouse"]],
        device=device,
        max_length=512,
        embed_dim=768,
    )
    e_qs_768 = encode_texts_fp32(
        model,
        tokenizer,
        [f"{PROMPT_FACT_QUERY}{x}" for x in sf["q_texts"]],
        device=device,
        max_length=512,
        embed_dim=768,
    )
    e_docs_256 = truncate_mrl_l2(e_docs_768, MRL_DIM)
    e_qs_256 = truncate_mrl_l2(e_qs_768, MRL_DIM)
    out["scifact_mouse_fact_768"] = compute_ndcg_at_k(
        e_qs_768, e_docs_768, sf["q_ids"], sf["doc_ids"], sf["qrels"], k=10, doc_log_words=doc_lw
    )
    out["scifact_mouse_fact_mrl256"] = compute_ndcg_at_k(
        e_qs_256, e_docs_256, sf["q_ids"], sf["doc_ids"], sf["qrels"], k=10, doc_log_words=doc_lw
    )

    parity_deltas = {
        "nevir_ret_768": out["nevir_eg2_retrieval_768"]["pair_acc"] - MOUSE_SEED303_ANCHORS["nevir_ret_768"],
        "nevir_ret_mrl256": out["nevir_eg2_retrieval_mrl256"]["pair_acc"] - MOUSE_SEED303_ANCHORS["nevir_ret_mrl256"],
        "nevir_sts_768": out["nevir_eg2_sts_768"]["pair_acc"] - MOUSE_SEED303_ANCHORS["nevir_sts_768"],
        "paws_sts_768": out["paws_eg2_sts_768"]["auroc"] - MOUSE_SEED303_ANCHORS["paws_sts_768"],
        "paws_sts_mrl256": out["paws_eg2_sts_mrl256"]["auroc"] - MOUSE_SEED303_ANCHORS["paws_sts_mrl256"],
        "scifact_fact_768": out["scifact_mouse_fact_768"]["ndcg_at_10"] - MOUSE_SEED303_ANCHORS["scifact_fact_768"],
        "scifact_fact_mrl256": out["scifact_mouse_fact_mrl256"]["ndcg_at_10"] - MOUSE_SEED303_ANCHORS["scifact_fact_mrl256"],
    }
    out["mouse_seed303_anchors"] = MOUSE_SEED303_ANCHORS
    out["parity_deltas_cuda_minus_mps"] = parity_deltas
    out["max_abs_parity_delta"] = float(max(abs(v) for v in parity_deltas.values()))
    return out


# ============================================================================
# 4. Part B1: 24-Layer Trajectory + Token Chamfer Order Audit + Spectral Band
# ============================================================================
def detect_prefix_token_len(tokenizer: Any, formatted_texts: Sequence[str], prefix: str) -> int:
    """Find exact tokenized prefix length by matching against tokenized prefix (without trailing <eos>)."""
    if not prefix or not formatted_texts:
        return 1  # BOS only
    sample = formatted_texts[: min(32, len(formatted_texts))]
    enc = tokenizer(list(sample), add_special_tokens=True, padding=False, truncation=True, max_length=64)["input_ids"]
    pref_ids = list(tokenizer(prefix, add_special_tokens=True, padding=False)["input_ids"])
    eos_id = tokenizer.eos_token_id
    if eos_id is not None and pref_ids and pref_ids[-1] == eos_id:
        pref_ids = pref_ids[:-1]
    lcp = min(len(pref_ids), min(len(x) for x in enc))
    for pos in range(lcp):
        tok_p = pref_ids[pos]
        if any(x[pos] != tok_p for x in enc):
            return pos
    return lcp


@torch.no_grad()
def extract_24layer_pooled_and_tokens(
    model: Any,
    tokenizer: Any,
    texts: Sequence[str],
    *,
    device: str | torch.device,
    max_length: int = 256,
    max_tokens_per_batch: int = 8192,
    max_batch_size: int = 64,
    keep_token_states_for_pairs: tuple[int, int] | None = None,
    prefix_len: int = 0,
) -> dict[str, Any]:
    """Capture all 24 layers' native 512d & projected 768d mean-pooled embeddings.

    Optionally computes bidirectional token-level max-sim (Chamfer) similarity between
    first-half and second-half texts (`keep_token_states_for_pairs = (n_pairs, ...)`)
    strictly on content tokens [prefix_len : seq_len] at EVERY layer L00..L23!
    """
    lm = model.language_model
    n_layers = len(lm.layers)
    n = len(texts)

    enc_all = tokenizer(
        list(texts),
        add_special_tokens=True,
        padding=False,
        truncation=True,
        max_length=max_length,
        return_attention_mask=False,
    )["input_ids"]
    lengths = [max(1, len(ids)) for ids in enc_all]
    pad_id = int(tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0)

    pooled_512 = np.empty((n_layers, n, 512), dtype=np.float32)
    pooled_768 = np.empty((n_layers, n, 768), dtype=np.float32)

    # For paired token-level Chamfer order audit (e.g., PAWS s1 vs s2), process pair-aligned batches!
    compute_chamfer = keep_token_states_for_pairs is not None
    chamfer_sims = np.empty((n_layers, keep_token_states_for_pairs[0]), dtype=np.float32) if compute_chamfer else None

    if compute_chamfer:
        n_pairs = keep_token_states_for_pairs[0]
        assert n == 2 * n_pairs
        pair_batches = []
        bs_p = min(32, max_batch_size // 2)
        for st in range(0, n_pairs, bs_p):
            ed = min(n_pairs, st + bs_p)
            pair_batches.append(list(range(st, ed)))
        batch_plan = [[i for i in pb] + [n_pairs + i for i in pb] for pb in pair_batches]
    else:
        batch_plan = build_length_sorted_batches(
            lengths, max_tokens_per_batch=max_tokens_per_batch, max_batch_size=max_batch_size
        )

    layer_buf: list[torch.Tensor | None] = [None] * n_layers
    hooks = []
    for li, lay in enumerate(lm.layers):
        def _make_hook(idx: int):
            def _hook(_mod, _inp, out):
                layer_buf[idx] = out.detach()
            return _hook
        hooks.append(lay.register_forward_hook(_make_hook(li)))

    try:
        for b_idx in batch_plan:
            bs = len(b_idx)
            max_l = max(len(enc_all[i]) for i in b_idx)
            input_ids = torch.full((bs, max_l), pad_id, dtype=torch.long)
            attn_mask = torch.zeros((bs, max_l), dtype=torch.long)
            for r_i, orig_i in enumerate(b_idx):
                seq = enc_all[orig_i]
                input_ids[r_i, : len(seq)] = torch.tensor(seq, dtype=torch.long)
                attn_mask[r_i, : len(seq)] = 1
            input_ids = input_ids.to(device, non_blocking=True)
            attn_mask = attn_mask.to(device, non_blocking=True)
            mask_f = attn_mask.to(torch.float32).unsqueeze(-1)
            denom = mask_f.sum(dim=1).clamp(min=1e-9)

            _ = model(input_ids=input_ids, attention_mask=attn_mask)

            for li in range(n_layers):
                h_raw = layer_buf[li]
                assert h_raw is not None
                h_norm = lm.norm(h_raw).to(torch.float32)  # (bs, L, 512)
                p512 = F.normalize((h_norm * mask_f).sum(dim=1) / denom, p=2, dim=-1)
                h_proj = lm.embedding_projection(h_norm)   # (bs, L, 768)
                p768 = F.normalize((h_proj * mask_f).sum(dim=1) / denom, p=2, dim=-1)
                pooled_512[li, b_idx] = p512.cpu().numpy()
                pooled_768[li, b_idx] = p768.cpu().numpy()

                if compute_chamfer and chamfer_sims is not None:
                    m_p = bs // 2
                    h_tok = F.normalize(h_norm, p=2, dim=-1)
                    eos_id = tokenizer.eos_token_id
                    for k_i in range(m_p):
                        p_orig = b_idx[k_i]
                        s1_ids = enc_all[p_orig]
                        s2_ids = enc_all[b_idx[m_p + k_i]]
                        l1 = len(s1_ids)
                        l2 = len(s2_ids)
                        st1 = min(prefix_len, max(0, l1 - 1))
                        st2 = min(prefix_len, max(0, l2 - 1))
                        ed1 = l1 - 1 if (eos_id is not None and l1 - 1 > st1 and s1_ids[l1 - 1] == eos_id) else l1
                        ed2 = l2 - 1 if (eos_id is not None and l2 - 1 > st2 and s2_ids[l2 - 1] == eos_id) else l2
                        t1 = h_tok[k_i, st1:ed1]          # (c1, 512)
                        t2 = h_tok[m_p + k_i, st2:ed2]    # (c2, 512)
                        cmat = t1 @ t2.T                 # (c1, c2)
                        s12 = float(cmat.max(dim=1).values.mean().item())
                        s21 = float(cmat.max(dim=0).values.mean().item())
                        chamfer_sims[li, p_orig] = 0.5 * (s12 + s21)
                layer_buf[li] = None
    finally:
        for h in hooks:
            h.remove()

    return {
        "pooled_512": pooled_512,
        "pooled_768": pooled_768,
        "chamfer_sims": chamfer_sims,
    }


def run_part_b1_24layer_and_spectral(
    model: Any,
    tokenizer: Any,
    slices: dict[str, Any],
    device: str | torch.device,
) -> dict[str, Any]:
    nv = slices["nevir"]
    pw = slices["paws"]
    sf = slices["scifact"]
    n_nv, n_pw, n_sf = nv["n"], pw["n"], sf["n"]

    # Balanced random flip signs for strict OOF NevIR probe (deterministic, zero leakage)
    rng = np.random.default_rng(SEED_CENSUS + 17)
    flips = np.ones(n_nv, dtype=np.float32)
    flips[n_nv // 2 :] = -1.0
    rng.shuffle(flips)
    y_flip = (flips > 0).astype(np.int64)

    # Extract 24 layers on NevIR_ret, NevIR_sts, PAWS_val, SciFact_dev
    nv_ret_txt = (
        [f"{PROMPT_SEARCH_QUERY}{x}" for x in nv["q1"]]
        + [f"{PROMPT_SEARCH_QUERY}{x}" for x in nv["q2"]]
        + [f"{PROMPT_DOCUMENT_NONE}{x}" for x in nv["doc1"]]
        + [f"{PROMPT_DOCUMENT_NONE}{x}" for x in nv["doc2"]]
    )
    nv_sts_txt = (
        [f"{PROMPT_STS}{x}" for x in nv["q1"]]
        + [f"{PROMPT_STS}{x}" for x in nv["q2"]]
        + [f"{PROMPT_STS}{x}" for x in nv["doc1"]]
        + [f"{PROMPT_STS}{x}" for x in nv["doc2"]]
    )
    pw_txt = [f"{PROMPT_STS}{x}" for x in pw["s1"]] + [f"{PROMPT_STS}{x}" for x in pw["s2"]]
    sf_txt = (
        [f"{PROMPT_FACT_QUERY}{x}" for x in sf["q"]]
        + [f"{PROMPT_DOCUMENT_NONE}{x}" for x in sf["pos"]]
        + [f"{PROMPT_DOCUMENT_NONE}{x}" for x in sf["neg"]]
    )

    pref_len_sts = detect_prefix_token_len(tokenizer, pw_txt, PROMPT_STS)
    cap_nv_ret = extract_24layer_pooled_and_tokens(model, tokenizer, nv_ret_txt, device=device, max_length=512)
    cap_nv_sts = extract_24layer_pooled_and_tokens(model, tokenizer, nv_sts_txt, device=device, max_length=512)
    cap_pw = extract_24layer_pooled_and_tokens(
        model,
        tokenizer,
        pw_txt,
        device=device,
        max_length=512,
        keep_token_states_for_pairs=(n_pw, 2),
        prefix_len=pref_len_sts,
    )
    cap_sf = extract_24layer_pooled_and_tokens(model, tokenizer, sf_txt, device=device, max_length=512)

    n_layers = cap_nv_ret["pooled_512"].shape[0]
    layer_rows: list[dict[str, Any]] = []
    for li in range(n_layers):
        # 512-d native and 768-d projected
        r5 = cap_nv_ret["pooled_512"][li]
        r7 = cap_nv_ret["pooled_768"][li]
        s5 = cap_nv_sts["pooled_512"][li]
        s7 = cap_nv_sts["pooled_768"][li]
        p5 = cap_pw["pooled_512"][li]
        p7 = cap_pw["pooled_768"][li]
        f5 = cap_sf["pooled_512"][li]
        f7 = cap_sf["pooled_768"][li]

        nv_ret_512 = score_nevir_embeddings(r5[:n_nv], r5[n_nv:2*n_nv], r5[2*n_nv:3*n_nv], r5[3*n_nv:])
        nv_ret_768 = score_nevir_embeddings(r7[:n_nv], r7[n_nv:2*n_nv], r7[2*n_nv:3*n_nv], r7[3*n_nv:])
        nv_sts_512 = score_nevir_embeddings(s5[:n_nv], s5[n_nv:2*n_nv], s5[2*n_nv:3*n_nv], s5[3*n_nv:])
        nv_sts_768 = score_nevir_embeddings(s7[:n_nv], s7[n_nv:2*n_nv], s7[2*n_nv:3*n_nv], s7[3*n_nv:])
        pw_512 = score_paws_embeddings(p5[:n_pw], p5[n_pw:], pw["labels"])
        pw_768 = score_paws_embeddings(p7[:n_pw], p7[n_pw:], pw["labels"])
        sf_512 = score_scifact_triples(f5[:n_sf], f5[n_sf:2*n_sf], f5[2*n_sf:])
        sf_768 = score_scifact_triples(f7[:n_sf], f7[n_sf:2*n_sf], f7[2*n_sf:])

        # Strict 5-fold OOF linear probes on native 512d
        X_nv_ret = flips[:, None] * (r5[:n_nv] - r5[n_nv:2*n_nv]) * (r5[2*n_nv:3*n_nv] - r5[3*n_nv:])
        X_nv_sts = flips[:, None] * (s5[:n_nv] - s5[n_nv:2*n_nv]) * (s5[2*n_nv:3*n_nv] - s5[3*n_nv:])
        X_pw_abs = np.abs(p5[:n_pw] - p5[n_pw:])
        pr_nv_ret = strict_5fold_oof_linear_probe(X_nv_ret, y_flip, seed=SEED_CENSUS + li)
        pr_nv_sts = strict_5fold_oof_linear_probe(X_nv_sts, y_flip, seed=SEED_CENSUS + 100 + li)
        pr_pw = strict_5fold_oof_linear_probe(X_pw_abs, pw["labels"], seed=SEED_CENSUS + 200 + li)

        # Token-level Chamfer order asymmetry on PAWS
        ch = cap_pw["chamfer_sims"][li]
        para_m = pw["labels"] == 1
        swap_m = pw["labels"] == 0
        ch_auroc = float(roc_auc_score(pw["labels"], ch))
        ch_para = float(np.mean(ch[para_m]))
        ch_swap = float(np.mean(ch[swap_m]))

        row = {
            "layer": li,
            "nevir_ret_512_acc": nv_ret_512["pair_acc"],
            "nevir_ret_512_margin": nv_ret_512["quad_margin"],
            "nevir_ret_768_acc": nv_ret_768["pair_acc"],
            "nevir_ret_768_margin": nv_ret_768["quad_margin"],
            "nevir_ret_512_oof_acc": pr_nv_ret["oof_acc"],
            "nevir_ret_512_oof_auroc": pr_nv_ret["oof_auroc"],
            "nevir_sts_512_acc": nv_sts_512["pair_acc"],
            "nevir_sts_512_margin": nv_sts_512["quad_margin"],
            "nevir_sts_768_acc": nv_sts_768["pair_acc"],
            "nevir_sts_768_margin": nv_sts_768["quad_margin"],
            "nevir_sts_512_oof_acc": pr_nv_sts["oof_acc"],
            "nevir_sts_512_oof_auroc": pr_nv_sts["oof_auroc"],
            "paws_512_auroc": pw_512["auroc"],
            "paws_512_swap_cos": pw_512["mean_swap_cos"],
            "paws_512_gap": pw_512["cos_gap"],
            "paws_768_auroc": pw_768["auroc"],
            "paws_768_swap_cos": pw_768["mean_swap_cos"],
            "paws_768_gap": pw_768["cos_gap"],
            "paws_512_oof_auroc": pr_pw["oof_auroc"],
            "paws_tok_chamfer_auroc": ch_auroc,
            "paws_tok_chamfer_para": ch_para,
            "paws_tok_chamfer_swap": ch_swap,
            "paws_tok_chamfer_gap": float(ch_para - ch_swap),
            "scifact_512_acc": sf_512["pair_acc"],
            "scifact_512_margin": sf_512["margin"],
            "scifact_768_acc": sf_768["pair_acc"],
            "scifact_768_margin": sf_768["margin"],
        }
        if li == n_layers - 1:
            # Final 768-d OOF probes & mrl256 comparison
            X_nv_ret_768 = flips[:, None] * (r7[:n_nv] - r7[n_nv:2*n_nv]) * (r7[2*n_nv:3*n_nv] - r7[3*n_nv:])
            X_nv_sts_768 = flips[:, None] * (s7[:n_nv] - s7[n_nv:2*n_nv]) * (s7[2*n_nv:3*n_nv] - s7[3*n_nv:])
            X_pw_768 = np.abs(p7[:n_pw] - p7[n_pw:])
            row["nevir_ret_768_oof_auroc"] = strict_5fold_oof_linear_probe(X_nv_ret_768, y_flip)["oof_auroc"]
            row["nevir_sts_768_oof_auroc"] = strict_5fold_oof_linear_probe(X_nv_sts_768, y_flip)["oof_auroc"]
            row["paws_768_oof_auroc"] = strict_5fold_oof_linear_probe(X_pw_768, pw["labels"])["oof_auroc"]
            r256 = truncate_mrl_l2(r7, MRL_DIM)
            p256 = truncate_mrl_l2(p7, MRL_DIM)
            f256 = truncate_mrl_l2(f7, MRL_DIM)
            row["nevir_ret_mrl256_acc"] = score_nevir_embeddings(
                r256[:n_nv], r256[n_nv:2*n_nv], r256[2*n_nv:3*n_nv], r256[3*n_nv:]
            )["pair_acc"]
            row["paws_mrl256_auroc"] = score_paws_embeddings(p256[:n_pw], p256[n_pw:], pw["labels"])["auroc"]
            row["scifact_mrl256_acc"] = score_scifact_triples(f256[:n_sf], f256[n_sf:2*n_sf], f256[2*n_sf:])["pair_acc"]
        layer_rows.append(row)

    # Spectral Band Decomposition on L23 768-d using neutral SciFact corpus PCA
    pca_docs = sf["pca_doc_embs"].astype(np.float64)
    mu_pca = pca_docs.mean(axis=0, keepdims=True)
    _, svals, vt = np.linalg.svd(pca_docs - mu_pca, full_matrices=False)
    eig_energy = (svals**2) / np.sum(svals**2)

    r_fin = cap_nv_ret["pooled_768"][-1].astype(np.float64)
    s_fin = cap_nv_sts["pooled_768"][-1].astype(np.float64)
    p_fin = cap_pw["pooled_768"][-1].astype(np.float64)
    f_fin = cap_sf["pooled_768"][-1].astype(np.float64)

    def _proj_band(X: np.ndarray, lo: int, hi: int) -> np.ndarray:
        V = vt[lo:hi]  # (k, 768)
        Z = (X - mu_pca) @ V.T
        norms = np.linalg.norm(Z, axis=-1, keepdims=True)
        return (Z / np.maximum(norms, 1e-12)).astype(np.float32)

    bands = [
        ("full_1_768", 0, 768),
        ("pc_1_8", 0, 8),
        ("pc_9_32", 8, 32),
        ("pc_33_128", 32, 128),
        ("pc_129_256", 128, 256),
        ("pc_257_768", 256, 768),
        ("drop_top8_9_768", 8, 768),
        ("band_9_256", 8, 256),
    ]
    spectral_bands: dict[str, Any] = {}
    for bname, lo, hi in bands:
        hi_c = min(hi, vt.shape[0])
        if hi_c <= lo:
            continue
        rb = _proj_band(r_fin, lo, hi_c)
        sb = _proj_band(s_fin, lo, hi_c)
        pb = _proj_band(p_fin, lo, hi_c)
        fb = _proj_band(f_fin, lo, hi_c)
        spectral_bands[bname] = {
            "pc_range": [lo + 1, hi_c],
            "var_explained": float(np.sum(eig_energy[lo:hi_c])),
            "nevir_ret": score_nevir_embeddings(rb[:n_nv], rb[n_nv:2*n_nv], rb[2*n_nv:3*n_nv], rb[3*n_nv:]),
            "nevir_sts": score_nevir_embeddings(sb[:n_nv], sb[n_nv:2*n_nv], sb[2*n_nv:3*n_nv], sb[3*n_nv:]),
            "paws": score_paws_embeddings(pb[:n_pw], pb[n_pw:], pw["labels"]),
            "scifact": score_scifact_triples(fb[:n_sf], fb[n_sf:2*n_sf], fb[2*n_sf:]),
        }

    # Projection effect summary: L23 512d vs L23 768d
    last = layer_rows[-1]
    projection_delta = {
        "nevir_ret_acc_768_minus_512": last["nevir_ret_768_acc"] - last["nevir_ret_512_acc"],
        "nevir_ret_margin_768_minus_512": last["nevir_ret_768_margin"] - last["nevir_ret_512_margin"],
        "nevir_sts_acc_768_minus_512": last["nevir_sts_768_acc"] - last["nevir_sts_512_acc"],
        "paws_auroc_768_minus_512": last["paws_768_auroc"] - last["paws_512_auroc"],
        "paws_swap_cos_768_minus_512": last["paws_768_swap_cos"] - last["paws_512_swap_cos"],
        "scifact_acc_768_minus_512": last["scifact_768_acc"] - last["scifact_512_acc"],
        "scifact_margin_768_minus_512": last["scifact_768_margin"] - last["scifact_512_margin"],
    }

    return {
        "n_nevir_val": n_nv,
        "n_paws_val": n_pw,
        "n_scifact_dev": n_sf,
        "paws_prefix_tok_len": int(pref_len_sts),
        "layer_trajectory": layer_rows,
        "l23_projection_delta": projection_delta,
        "spectral_bands_l23": spectral_bands,
        "pca_top8_var_share": float(np.sum(eig_energy[:8])),
        "pca_participation_ratio": float((np.sum(eig_energy) ** 2) / np.sum(eig_energy**2)),
    }


# ============================================================================
# 5. Part B2: Full 96-Head Causal Zero-Knockout (KO) Census
# ============================================================================
def run_part_b2_96head_ko(
    model: Any,
    tokenizer: Any,
    slices: dict[str, Any],
    device: str | torch.device,
    *,
    head_subset: list[tuple[int, int]] | None = None,
) -> dict[str, Any]:
    lm = model.language_model
    nv = slices["nevir"]
    pw = slices["paws"]
    sf = slices["scifact"]
    n_nv = nv["n_ko"]
    n_pw = pw["n_ko"]
    n_sf = sf["n_ko"]

    # Deduplicate all texts once so each KO forward pass encodes only unique strings!
    all_raw: list[str] = []
    text_to_uid: dict[str, int] = {}

    def _reg(seq: Sequence[str]) -> np.ndarray:
        out_ids = np.empty(len(seq), dtype=np.int64)
        for i, s in enumerate(seq):
            uid = text_to_uid.get(s)
            if uid is None:
                uid = len(all_raw)
                text_to_uid[s] = uid
                all_raw.append(s)
            out_ids[i] = uid
        return out_ids

    idx_nv_ret_q1 = _reg([f"{PROMPT_SEARCH_QUERY}{x}" for x in nv["q1"][:n_nv]])
    idx_nv_ret_q2 = _reg([f"{PROMPT_SEARCH_QUERY}{x}" for x in nv["q2"][:n_nv]])
    idx_nv_ret_d1 = _reg([f"{PROMPT_DOCUMENT_NONE}{x}" for x in nv["doc1"][:n_nv]])
    idx_nv_ret_d2 = _reg([f"{PROMPT_DOCUMENT_NONE}{x}" for x in nv["doc2"][:n_nv]])

    idx_nv_sts_q1 = _reg([f"{PROMPT_STS}{x}" for x in nv["q1"][:n_nv]])
    idx_nv_sts_q2 = _reg([f"{PROMPT_STS}{x}" for x in nv["q2"][:n_nv]])
    idx_nv_sts_d1 = _reg([f"{PROMPT_STS}{x}" for x in nv["doc1"][:n_nv]])
    idx_nv_sts_d2 = _reg([f"{PROMPT_STS}{x}" for x in nv["doc2"][:n_nv]])

    idx_pw_s1 = _reg([f"{PROMPT_STS}{x}" for x in pw["s1"][:n_pw]])
    idx_pw_s2 = _reg([f"{PROMPT_STS}{x}" for x in pw["s2"][:n_pw]])
    pw_labels = pw["labels"][:n_pw]

    idx_sf_q = _reg([f"{PROMPT_FACT_QUERY}{x}" for x in sf["q"][:n_sf]])
    idx_sf_pos = _reg([f"{PROMPT_DOCUMENT_NONE}{x}" for x in sf["pos"][:n_sf]])
    idx_sf_neg = _reg([f"{PROMPT_DOCUMENT_NONE}{x}" for x in sf["neg"][:n_sf]])
    sf_unique = np.unique(np.concatenate([idx_sf_q, idx_sf_pos, idx_sf_neg]))

    # Pre-tokenize and pre-build sorted batches ONCE (huge speedup across 96 heads!)
    enc_all = tokenizer(
        all_raw,
        add_special_tokens=True,
        padding=False,
        truncation=True,
        max_length=512,
        return_attention_mask=False,
    )["input_ids"]
    pad_id = int(tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0)
    lengths = [max(1, len(x)) for x in enc_all]
    batch_indices = build_length_sorted_batches(lengths, max_tokens_per_batch=16384, max_batch_size=128)
    cached_batches: list[tuple[list[int], torch.Tensor, torch.Tensor]] = []
    for b_idx in batch_indices:
        bs = len(b_idx)
        max_l = max(len(enc_all[i]) for i in b_idx)
        ids_t = torch.full((bs, max_l), pad_id, dtype=torch.long)
        msk_t = torch.zeros((bs, max_l), dtype=torch.long)
        for r_i, orig_i in enumerate(b_idx):
            seq = enc_all[orig_i]
            ids_t[r_i, : len(seq)] = torch.tensor(seq, dtype=torch.long)
            msk_t[r_i, : len(seq)] = 1
        cached_batches.append((b_idx, ids_t, msk_t))

    @torch.no_grad()
    def _encode_cached() -> np.ndarray:
        out = np.empty((len(all_raw), EG2_OUT_DIM), dtype=np.float32)
        for b_idx, ids_t, msk_t in cached_batches:
            ids_d = ids_t.to(device, non_blocking=True)
            msk_d = msk_t.to(device, non_blocking=True)
            res = model(input_ids=ids_d, attention_mask=msk_d)
            h = res.last_hidden_state.to(torch.float32)
            mf = msk_d.to(torch.float32).unsqueeze(-1)
            emb = F.normalize((h * mf).sum(dim=1) / mf.sum(dim=1).clamp(min=1e-9), p=2, dim=-1)
            out[b_idx] = emb.cpu().numpy()
        return out

    def _score_all(E: np.ndarray) -> dict[str, dict[str, float]]:
        return {
            "nevir_ret": score_nevir_embeddings(
                E[idx_nv_ret_q1], E[idx_nv_ret_q2], E[idx_nv_ret_d1], E[idx_nv_ret_d2]
            ),
            "nevir_sts": score_nevir_embeddings(
                E[idx_nv_sts_q1], E[idx_nv_sts_q2], E[idx_nv_sts_d1], E[idx_nv_sts_d2]
            ),
            "paws": score_paws_embeddings(E[idx_pw_s1], E[idx_pw_s2], pw_labels),
            "scifact": score_scifact_triples(E[idx_sf_q], E[idx_sf_pos], E[idx_sf_neg]),
        }

    t0 = time.time()
    E_base = _encode_cached()
    base_scores = _score_all(E_base)
    E_sf_base = E_base[sf_unique]

    if head_subset is None:
        targets = [
            (li, hi)
            for li, lay in enumerate(lm.layers)
            for hi in range(int(model.config.text_config.per_layer_config[li].num_attention_heads))
        ]
    else:
        targets = list(head_subset)

    per_head: list[dict[str, Any]] = []
    for li, hi in targets:
        sa = lm.layers[li].self_attn
        d_h = int(sa.head_dim)
        sl = slice(hi * d_h, (hi + 1) * d_h)
        ltype = str(model.config.text_config.layer_types[li])

        def _ko_pre_hook(_mod, inp, _sl=sl):
            x = inp[0].clone()
            x[..., _sl] = 0.0
            return (x,) + inp[1:]

        hk = sa.o_proj.register_forward_pre_hook(_ko_pre_hook)
        try:
            E_ko = _encode_cached()
        finally:
            hk.remove()

        sc = _score_all(E_ko)
        sf_drift = float(1.0 - np.mean(np.sum(E_ko[sf_unique] * E_sf_base, axis=-1)))
        d_nv_ret_m = sc["nevir_ret"]["quad_margin"] - base_scores["nevir_ret"]["quad_margin"]
        d_nv_sts_m = sc["nevir_sts"]["quad_margin"] - base_scores["nevir_sts"]["quad_margin"]

        per_head.append(
            {
                "head": f"L{li:02d}H{hi}",
                "layer": li,
                "head_idx": hi,
                "layer_type": ltype,
                "head_dim": d_h,
                "ko_d_nevir_ret_acc": sc["nevir_ret"]["pair_acc"] - base_scores["nevir_ret"]["pair_acc"],
                "ko_d_nevir_ret_margin": d_nv_ret_m,
                "ko_d_nevir_sts_acc": sc["nevir_sts"]["pair_acc"] - base_scores["nevir_sts"]["pair_acc"],
                "ko_d_nevir_sts_margin": d_nv_sts_m,
                "ko_prompt_suppression_delta": d_nv_ret_m - d_nv_sts_m,
                "ko_d_paws_auroc": sc["paws"]["auroc"] - base_scores["paws"]["auroc"],
                "ko_d_paws_gap": sc["paws"]["cos_gap"] - base_scores["paws"]["cos_gap"],
                "ko_d_paws_swap_cos": sc["paws"]["mean_swap_cos"] - base_scores["paws"]["mean_swap_cos"],
                "ko_d_scifact_acc": sc["scifact"]["pair_acc"] - base_scores["scifact"]["pair_acc"],
                "ko_d_scifact_margin": sc["scifact"]["margin"] - base_scores["scifact"]["margin"],
                "ko_scifact_emb_drift": sf_drift,
            }
        )

    return {
        "n_unique_texts": int(len(all_raw)),
        "n_heads_swept": int(len(per_head)),
        "elapsed_sec": round(time.time() - t0, 2),
        "base_scores": base_scores,
        "per_head": per_head,
    }


# ============================================================================
# 6. Part B3: Full 96-Head Eager Attention + Exact Linearized DLA + Frozen W_OV
# ============================================================================
def compute_diff_token_mask_for_pair(
    ids_a: Sequence[int],
    ids_b: Sequence[int],
    prefix_len: int,
    eos_id: int | None = None,
) -> tuple[list[int], list[int]]:
    """Return token indices strictly inside content [prefix_len:c_ed] that differ in (a, b)."""
    ea = len(ids_a) - 1 if (eos_id is not None and len(ids_a) - 1 > prefix_len and ids_a[-1] == eos_id) else len(ids_a)
    eb = len(ids_b) - 1 if (eos_id is not None and len(ids_b) - 1 > prefix_len and ids_b[-1] == eos_id) else len(ids_b)
    ca = list(ids_a[prefix_len:ea])
    cb = list(ids_b[prefix_len:eb])
    sm = difflib.SequenceMatcher(None, ca, cb, autojunk=False)
    diff_a: list[int] = []
    diff_b: list[int] = []
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag != "equal":
            diff_a.extend(range(prefix_len + i1, prefix_len + i2))
            diff_b.extend(range(prefix_len + j1, prefix_len + j2))
    return diff_a, diff_b


def compute_neglex_token_indices(
    tokenizer: Any,
    ids: Sequence[int],
    prefix_len: int,
) -> list[int]:
    """Identify content token indices (excluding trailing <eos>) whose decoded surface is a negation cue."""
    eos_id = tokenizer.eos_token_id
    ed = len(ids) - 1 if (eos_id is not None and len(ids) - 1 > prefix_len and ids[-1] == eos_id) else len(ids)
    hits: list[int] = []
    for pos in range(prefix_len, ed):
        piece = tokenizer.decode([ids[pos]], skip_special_tokens=True).strip().lower()
        clean = re.sub(r"[^a-z']", "", piece)
        if clean in NEGATION_CUE_WORDS or piece in ("n't", "'t"):
            hits.append(pos)
    return hits


@torch.no_grad()
def extract_per_head_dla_wov_and_attn(
    model: Any,
    tokenizer: Any,
    texts: Sequence[str],
    *,
    device: str | torch.device,
    prefix_len: int,
    diff_indices: Sequence[Sequence[int]] | None = None,
    neglex_indices: Sequence[Sequence[int]] | None = None,
    max_length: int = 512,
    max_batch_size: int = 32,
) -> dict[str, Any]:
    """Single-pass eager extraction of ALL 96 heads' exact linearized DLA, pure W_OV, and attention stats.

    Streams per-layer attention tensors inside forward hooks and immediately reduces them,
    avoiding holding 24 layers of (B, 4, L, L) in VRAM simultaneously.
    """
    lm = model.language_model
    n_layers = len(lm.layers)
    n_heads_per_layer = [
        int(model.config.text_config.per_layer_config[li].num_attention_heads)
        for li in range(n_layers)
    ]
    n_kv_per_layer = [
        int(model.config.text_config.per_layer_config[li].num_key_value_heads)
        for li in range(n_layers)
    ]
    n_total_heads = sum(n_heads_per_layer)
    head_offset = []
    off = 0
    for nh in n_heads_per_layer:
        head_offset.append(off)
        off += nh

    # Precompute cumulative downstream residual product: prod_{j=i..23} layer_scalar_j
    ls_vals = [float(lay.layer_scalar.detach().cpu().item()) for lay in lm.layers]
    prod_ls = [1.0] * n_layers
    running = 1.0
    for li in range(n_layers - 1, -1, -1):
        running *= ls_vals[li]
        prod_ls[li] = running

    W_proj = lm.embedding_projection.weight.detach().to(torch.float32)  # (768, 512)
    final_norm_w = lm.norm.weight.detach().to(torch.float32)            # (512,)
    final_norm_eps = float(getattr(lm.norm, "variance_epsilon", getattr(lm.norm, "eps", 1e-6)))
    eos_id = tokenizer.eos_token_id

    n = len(texts)
    enc_all = tokenizer(
        list(texts),
        add_special_tokens=True,
        padding=False,
        truncation=True,
        max_length=max_length,
        return_attention_mask=False,
    )["input_ids"]
    pad_id = int(tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0)

    # Outputs on CPU fp32
    e_unit = np.empty((n, EG2_OUT_DIM), dtype=np.float32)
    e_raw_norm = np.empty((n,), dtype=np.float32)
    delta_e_clean = np.empty((n_total_heads, n, EG2_OUT_DIM), dtype=np.float32)
    compute_wov = diff_indices is not None
    delta_e_wov = (
        np.empty((n_total_heads, n, EG2_OUT_DIM), dtype=np.float32) if compute_wov else None
    )
    has_diff_mask = np.zeros((n,), dtype=bool)
    if diff_indices is not None:
        for idx_i, d_pos in enumerate(diff_indices):
            if any(p < len(enc_all[idx_i]) for p in d_pos):
                has_diff_mask[idx_i] = True

    # Streaming attention accumulators (sums & valid counts per head)
    attn_prefix_sum = np.zeros(n_total_heads, dtype=np.float64)
    attn_prefix_cnt = np.zeros(n_total_heads, dtype=np.float64)
    attn_self_sum = np.zeros(n_total_heads, dtype=np.float64)
    attn_ent_sum = np.zeros(n_total_heads, dtype=np.float64)
    attn_diff_sum = np.zeros(n_total_heads, dtype=np.float64)
    attn_diff_lift_sum = np.zeros(n_total_heads, dtype=np.float64)
    attn_diff_cnt = np.zeros(n_total_heads, dtype=np.float64)
    attn_neglex_sum = np.zeros(n_total_heads, dtype=np.float64)
    attn_neglex_cnt = np.zeros(n_total_heads, dtype=np.float64)

    prev_impl = lm.config._attn_implementation
    lm.config._attn_implementation = "eager"

    # Per-batch buffers captured by hooks
    cur_b_idx: list[int] = []
    cur_lens: list[int] = []
    per_layer_z_paln: list[torch.Tensor | None] = [None] * n_layers  # (bs, H, L, 512)
    per_layer_wov_paln: list[torch.Tensor | None] = [None] * n_layers  # (bs, H, L, 512)
    l23_raw_holder: list[torch.Tensor | None] = [None]

    # Temporary per-layer inputs captured during the layer's forward
    cur_v_normed: list[torch.Tensor | None] = [None] * n_layers
    cur_o_in: list[torch.Tensor | None] = [None] * n_layers

    hooks = []
    for li, lay in enumerate(lm.layers):
        sa = lay.self_attn
        n_h = n_heads_per_layer[li]
        n_kv = n_kv_per_layer[li]
        d_h = int(sa.head_dim)
        W_o = sa.o_proj.weight.detach().to(torch.float32)  # (512, n_h * d_h)
        paln_w = lay.post_attention_layernorm.weight.detach().to(torch.float32)
        paln_eps = float(
            getattr(
                lay.post_attention_layernorm,
                "variance_epsilon",
                getattr(lay.post_attention_layernorm, "eps", 1e-6),
            )
        )

        def _make_vnorm_hook(idx: int):
            def _hk(_mod, _inp, out):
                if compute_wov:
                    # out: (bs, n_kv, L, d_h)
                    cur_v_normed[idx] = out.detach().to(torch.float32)
            return _hk

        def _make_oproj_pre_hook(idx: int):
            def _hk(_mod, inp):
                cur_o_in[idx] = inp[0].detach().to(torch.float32)
            return _hk

        def _make_attn_hook(idx: int, _nh: int = n_h, _nkv: int = n_kv, _dh: int = d_h,
                            _Wo: torch.Tensor = W_o, _pw: torch.Tensor = paln_w,
                            _peps: float = paln_eps):
            def _hk(_mod, _inp, out):
                attn_total, attn_w = out  # attn_total: (bs, L, 512), attn_w: (bs, H, L, L)
                o_in = cur_o_in[idx]
                assert o_in is not None
                bs_b, L_b, _ = attn_total.shape
                att_f = attn_total.detach().to(torch.float32)
                g_paln = torch.rsqrt(att_f.pow(2).mean(dim=-1, keepdim=True) + _peps) * _pw  # (bs, L, 512)

                # Per-head additive write before paln: o_in_h @ W_o_h.T -> (bs, H, L, 512)
                o_reshaped = o_in.view(bs_b, L_b, _nh, _dh)
                Wo_h = _Wo.view(512, _nh, _dh)
                z_h = torch.einsum("blhd,khd->bhlk", o_reshaped, Wo_h)
                per_layer_z_paln[idx] = (z_h * g_paln.unsqueeze(1)) * prod_ls[idx]

                # Pure frozen W_OV on differing/negation tokens T_diff (broadcast to content tokens)
                if compute_wov and diff_indices is not None:
                    vn = cur_v_normed[idx]
                    assert vn is not None  # (bs, n_kv, L, d_h)
                    group_sz = _nh // _nkv
                    wov_buf = per_layer_z_paln[idx].clone()
                    for r_i, orig_i in enumerate(cur_b_idx):
                        seq_l = cur_lens[r_i]
                        d_pos = [p for p in diff_indices[orig_i] if p < seq_l]
                        if not d_pos:
                            continue
                        # Average v_norm across T_diff for each KV head -> (n_kv, d_h)
                        v_diff = vn[r_i, :, d_pos, :].mean(dim=1)  # (n_kv, d_h)
                        v_rep = v_diff.repeat_interleave(group_sz, dim=0)  # (_nh, d_h)
                        z_wov_h = torch.einsum("hd,khd->hk", v_rep, Wo_h)  # (_nh, 512)
                        c_st = min(prefix_len, max(0, seq_l - 1))
                        c_ed = seq_l - 1 if (eos_id is not None and seq_l - 1 > c_st and enc_all[orig_i][seq_l - 1] == eos_id) else seq_l
                        # Replace head's write on content tokens [c_st : c_ed] using frozen clean g_paln
                        wov_buf[r_i, :, c_st:c_ed, :] = (
                            z_wov_h.unsqueeze(1) * g_paln[r_i, c_st:c_ed, :].unsqueeze(0)
                        ) * prod_ls[idx]
                    per_layer_wov_paln[idx] = wov_buf
                    cur_v_normed[idx] = None

                # Stream attention summary statistics immediately & discard attn_w
                if attn_w is not None:
                    aw = attn_w.detach().to(torch.float32)  # (bs, H, L, L)
                    base_h = head_offset[idx]
                    for r_i, orig_i in enumerate(cur_b_idx):
                        seq_l = cur_lens[r_i]
                        c_st = min(prefix_len, max(0, seq_l - 1))
                        c_ed = seq_l - 1 if (eos_id is not None and seq_l - 1 > c_st and enc_all[orig_i][seq_l - 1] == eos_id) else seq_l
                        if c_ed <= c_st:
                            continue
                        # Query rows strictly over content tokens [c_st : c_ed], keys over valid [0 : seq_l]
                        sub = aw[r_i, :, c_st:c_ed, :seq_l]  # (H, C, seq_l)
                        n_c = c_ed - c_st
                        p_pref = sub[:, :, :c_st].sum(dim=-1).mean(dim=-1)  # (H,)
                        # Self attention on content tokens
                        c_idx = torch.arange(n_c, device=sub.device)
                        p_self = sub[:, c_idx, c_st + c_idx].mean(dim=-1)   # (H,)
                        # Entropy over valid keys
                        ent = -(sub * sub.clamp(min=1e-12).log()).sum(dim=-1).mean(dim=-1)
                        attn_prefix_sum[base_h : base_h + _nh] += p_pref.cpu().numpy()
                        attn_self_sum[base_h : base_h + _nh] += p_self.cpu().numpy()
                        attn_ent_sum[base_h : base_h + _nh] += ent.cpu().numpy()
                        attn_prefix_cnt[base_h : base_h + _nh] += 1.0

                        if diff_indices is not None:
                            d_pos = [p for p in diff_indices[orig_i] if p < seq_l]
                            if d_pos:
                                p_df = sub[:, :, d_pos].sum(dim=-1).mean(dim=-1).cpu().numpy()
                                base_rate = len(d_pos) / float(seq_l)
                                attn_diff_sum[base_h : base_h + _nh] += p_df
                                attn_diff_lift_sum[base_h : base_h + _nh] += p_df / max(base_rate, 1e-6)
                                attn_diff_cnt[base_h : base_h + _nh] += 1.0
                        if neglex_indices is not None:
                            n_pos = [p for p in neglex_indices[orig_i] if p < seq_l]
                            if n_pos:
                                p_nl = sub[:, :, n_pos].sum(dim=-1).mean(dim=-1).cpu().numpy()
                                attn_neglex_sum[base_h : base_h + _nh] += p_nl
                                attn_neglex_cnt[base_h : base_h + _nh] += 1.0
                cur_o_in[idx] = None
            return _hk

        hooks.append(sa.v_norm.register_forward_hook(_make_vnorm_hook(li)))
        hooks.append(sa.o_proj.register_forward_pre_hook(_make_oproj_pre_hook(li)))
        hooks.append(sa.register_forward_hook(_make_attn_hook(li)))

    def _l23_hook(_mod, _inp, out):
        l23_raw_holder[0] = out.detach().to(torch.float32)

    hooks.append(lm.layers[n_layers - 1].register_forward_hook(_l23_hook))

    try:
        batches = build_length_sorted_batches(
            [max(1, len(x)) for x in enc_all],
            max_tokens_per_batch=4096,
            max_batch_size=max_batch_size,
        )
        for b_idx in batches:
            bs = len(b_idx)
            cur_b_idx = b_idx
            cur_lens = [len(enc_all[i]) for i in b_idx]
            max_l = max(cur_lens)
            input_ids = torch.full((bs, max_l), pad_id, dtype=torch.long)
            attn_mask = torch.zeros((bs, max_l), dtype=torch.long)
            for r_i, orig_i in enumerate(b_idx):
                seq = enc_all[orig_i]
                input_ids[r_i, : len(seq)] = torch.tensor(seq, dtype=torch.long)
                attn_mask[r_i, : len(seq)] = 1
            input_ids = input_ids.to(device, non_blocking=True)
            attn_mask = attn_mask.to(device, non_blocking=True)
            mask_f = attn_mask.to(torch.float32).unsqueeze(-1)  # (bs, L, 1)
            denom = mask_f.sum(dim=1).clamp(min=1e-9)           # (bs, 1)

            out = model(input_ids=input_ids, attention_mask=attn_mask)
            e_raw = (out.last_hidden_state.to(torch.float32) * mask_f).sum(dim=1) / denom  # (bs, 768)
            enorm = e_raw.norm(dim=-1, keepdim=True).clamp(min=1e-9)
            eu = e_raw / enorm
            e_unit[b_idx] = eu.cpu().numpy()
            e_raw_norm[b_idx] = enorm.squeeze(-1).cpu().numpy()

            h23 = l23_raw_holder[0]
            assert h23 is not None
            g_final = torch.rsqrt(h23.pow(2).mean(dim=-1, keepdim=True) + final_norm_eps) * final_norm_w  # (bs, L, 512)
            g_final_m = g_final * mask_f  # zero padded positions cleanly

            for li in range(n_layers):
                z_paln = per_layer_z_paln[li]
                assert z_paln is not None  # (bs, H, L, 512)
                # Weighted mean pool over valid tokens then project (512 -> 768)
                pooled_512 = (z_paln * g_final_m.unsqueeze(1)).sum(dim=2) / denom.unsqueeze(1)  # (bs, H, 512)
                de_raw = torch.matmul(pooled_512, W_proj.T)  # (bs, H, 768)
                # Exact tangent-space projection onto unit sphere at eu: (de_raw - <de_raw, eu> eu) / ||e_raw||
                dot_u = (de_raw * eu.unsqueeze(1)).sum(dim=-1, keepdim=True)
                de_tan = (de_raw - dot_u * eu.unsqueeze(1)) / enorm.unsqueeze(1)  # (bs, H, 768)
                base_h = head_offset[li]
                nh = n_heads_per_layer[li]
                delta_e_clean[base_h : base_h + nh, b_idx, :] = de_tan.transpose(0, 1).cpu().numpy()
                per_layer_z_paln[li] = None

                if compute_wov and delta_e_wov is not None:
                    w_paln = per_layer_wov_paln[li]
                    assert w_paln is not None
                    wp_512 = (w_paln * g_final_m.unsqueeze(1)).sum(dim=2) / denom.unsqueeze(1)
                    we_raw = torch.matmul(wp_512, W_proj.T)
                    wdot = (we_raw * eu.unsqueeze(1)).sum(dim=-1, keepdim=True)
                    we_tan = (we_raw - wdot * eu.unsqueeze(1)) / enorm.unsqueeze(1)
                    delta_e_wov[base_h : base_h + nh, b_idx, :] = we_tan.transpose(0, 1).cpu().numpy()
                    per_layer_wov_paln[li] = None
            l23_raw_holder[0] = None
    finally:
        for h in hooks:
            h.remove()
        lm.config._attn_implementation = prev_impl

    def _safe_div(a: np.ndarray, b: np.ndarray) -> np.ndarray:
        return np.where(b > 0, a / np.maximum(b, 1.0), 0.0)

    return {
        "e_unit": e_unit,
        "e_raw_norm": e_raw_norm,
        "delta_e_clean": delta_e_clean,
        "delta_e_wov": delta_e_wov,
        "has_diff_mask": has_diff_mask,
        "p_prefix": _safe_div(attn_prefix_sum, attn_prefix_cnt),
        "p_self": _safe_div(attn_self_sum, attn_prefix_cnt),
        "attn_entropy": _safe_div(attn_ent_sum, attn_prefix_cnt),
        "p_diff": _safe_div(attn_diff_sum, attn_diff_cnt),
        "lift_diff": _safe_div(attn_diff_lift_sum, attn_diff_cnt),
        "p_neglex": _safe_div(attn_neglex_sum, attn_neglex_cnt),
        "frac_with_diff": float(np.mean(has_diff_mask)) if compute_wov else 0.0,
        "n_with_neglex": int(np.max(attn_neglex_cnt)) if neglex_indices is not None else 0,
    }


def _dla_cos(e_a: np.ndarray, e_b: np.ndarray, de_a: np.ndarray, de_b: np.ndarray) -> np.ndarray:
    """First-order DLA of cos(e_a, e_b) for every head H: shape (H, N)."""
    # e_a, e_b: (N, D); de_a, de_b: (H, N, D)
    return np.einsum("hnd,nd->hn", de_a, e_b) + np.einsum("nd,hnd->hn", e_a, de_b)


def run_part_b3_attention_dla_wov(
    model: Any,
    tokenizer: Any,
    slices: dict[str, Any],
    device: str | torch.device,
) -> dict[str, Any]:
    t0 = time.time()
    nv = slices["nevir"]
    pw = slices["paws"]
    sf = slices["scifact"]
    n_nv, n_pw, n_sf = nv["n"], pw["n"], sf["n"]

    # Build NevIR texts + exact differing-token indices for both eg2_retrieval and eg2_sts
    def _build_nevir_bundle(qp: str, dp: str):
        q1_t = [f"{qp}{x}" for x in nv["q1"]]
        q2_t = [f"{qp}{x}" for x in nv["q2"]]
        d1_t = [f"{dp}{x}" for x in nv["doc1"]]
        d2_t = [f"{dp}{x}" for x in nv["doc2"]]
        pq_len = detect_prefix_token_len(tokenizer, q1_t + q2_t, qp)
        pd_len = detect_prefix_token_len(tokenizer, d1_t + d2_t, dp)
        enc_q1 = tokenizer(q1_t, add_special_tokens=True, truncation=True, max_length=512)["input_ids"]
        enc_q2 = tokenizer(q2_t, add_special_tokens=True, truncation=True, max_length=512)["input_ids"]
        enc_d1 = tokenizer(d1_t, add_special_tokens=True, truncation=True, max_length=512)["input_ids"]
        enc_d2 = tokenizer(d2_t, add_special_tokens=True, truncation=True, max_length=512)["input_ids"]
        diff_q1, diff_q2, diff_d1, diff_d2 = [], [], [], []
        neg_q1, neg_q2, neg_d1, neg_d2 = [], [], [], []
        eos_id = tokenizer.eos_token_id
        for i in range(n_nv):
            dq1, dq2 = compute_diff_token_mask_for_pair(enc_q1[i], enc_q2[i], pq_len, eos_id=eos_id)
            dd1, dd2 = compute_diff_token_mask_for_pair(enc_d1[i], enc_d2[i], pd_len, eos_id=eos_id)
            diff_q1.append(dq1); diff_q2.append(dq2); diff_d1.append(dd1); diff_d2.append(dd2)
            neg_q1.append(compute_neglex_token_indices(tokenizer, enc_q1[i], pq_len))
            neg_q2.append(compute_neglex_token_indices(tokenizer, enc_q2[i], pq_len))
            neg_d1.append(compute_neglex_token_indices(tokenizer, enc_d1[i], pd_len))
            neg_d2.append(compute_neglex_token_indices(tokenizer, enc_d2[i], pd_len))

        # Run query side & document side separately so each uses its exact prefix_len!
        res_q = extract_per_head_dla_wov_and_attn(
            model, tokenizer, q1_t + q2_t, device=device, prefix_len=pq_len,
            diff_indices=diff_q1 + diff_q2, neglex_indices=neg_q1 + neg_q2,
        )
        res_d = extract_per_head_dla_wov_and_attn(
            model, tokenizer, d1_t + d2_t, device=device, prefix_len=pd_len,
            diff_indices=diff_d1 + diff_d2, neglex_indices=neg_d1 + neg_d2,
        )
        eq1, eq2 = res_q["e_unit"][:n_nv], res_q["e_unit"][n_nv:]
        ed1, ed2 = res_d["e_unit"][:n_nv], res_d["e_unit"][n_nv:]
        dq1_c, dq2_c = res_q["delta_e_clean"][:, :n_nv], res_q["delta_e_clean"][:, n_nv:]
        dd1_c, dd2_c = res_d["delta_e_clean"][:, :n_nv], res_d["delta_e_clean"][:, n_nv:]
        dq1_w, dq2_w = res_q["delta_e_wov"][:, :n_nv], res_q["delta_e_wov"][:, n_nv:]
        dd1_w, dd2_w = res_d["delta_e_wov"][:, :n_nv], res_d["delta_e_wov"][:, n_nv:]

        dla_clean = 0.5 * (
            _dla_cos(eq1, ed1, dq1_c, dd1_c)
            - _dla_cos(eq1, ed2, dq1_c, dd2_c)
            + _dla_cos(eq2, ed2, dq2_c, dd2_c)
            - _dla_cos(eq2, ed1, dq2_c, dd1_c)
        ).mean(axis=-1)
        dla_wov = 0.5 * (
            _dla_cos(eq1, ed1, dq1_w, dd1_w)
            - _dla_cos(eq1, ed2, dq1_w, dd2_w)
            + _dla_cos(eq2, ed2, dq2_w, dd2_w)
            - _dla_cos(eq2, ed1, dq2_w, dd1_w)
        ).mean(axis=-1)
        # Pure W_OV change when re-aiming head onto T_diff (leaving W_V, v_norm, W_O frozen!)
        wov_delta_margin = dla_wov - dla_clean
        # Cross-side bilinear W_OV coherence: 0.5 * <(dq1_w-dq1_c)-(dq2_w-dq2_c), (dd1_w-dd1_c)-(dd2_w-dd2_c)>
        # Catches heads whose frozen W_OV writes a coherent negation axis on BOTH query & doc sides
        # even when orthogonal to the collapsed base embedding difference.
        dq_delta = (dq1_w - dq1_c) - (dq2_w - dq2_c)  # (H, n_nv, 768)
        dd_delta = (dd1_w - dd1_c) - (dd2_w - dd2_c)  # (H, n_nv, 768)
        wov_bilinear = (0.5 * np.einsum("hnd,hnd->hn", dq_delta, dd_delta)).mean(axis=-1)
        # Pure W_OV negation-shift norm (prefix writes cancel identically!): ||de_wov - de_clean|| on diff texts
        q_hm = res_q["has_diff_mask"]
        d_hm = res_d["has_diff_mask"]
        wov_q_norm = np.linalg.norm(res_q["delta_e_wov"][:, q_hm, :], axis=-1).mean(axis=-1) if q_hm.any() else np.zeros(len(dla_clean))
        wov_d_norm = np.linalg.norm(res_d["delta_e_wov"][:, d_hm, :], axis=-1).mean(axis=-1) if d_hm.any() else np.zeros(len(dla_clean))
        wov_norm = 0.5 * (wov_q_norm + wov_d_norm)
        wov_shift_q = np.linalg.norm((res_q["delta_e_wov"] - res_q["delta_e_clean"])[:, q_hm, :], axis=-1).mean(axis=-1) if q_hm.any() else np.zeros(len(dla_clean))
        wov_shift_d = np.linalg.norm((res_d["delta_e_wov"] - res_d["delta_e_clean"])[:, d_hm, :], axis=-1).mean(axis=-1) if d_hm.any() else np.zeros(len(dla_clean))

        return {
            "dla_margin": dla_clean,
            "wov_delta_margin": wov_delta_margin,
            "wov_bilinear": wov_bilinear,
            "wov_norm": wov_norm,
            "wov_shift_norm": 0.5 * (wov_shift_q + wov_shift_d),
            "p_prefix_q": res_q["p_prefix"],
            "p_prefix_d": res_d["p_prefix"],
            "p_diff": 0.5 * (res_q["p_diff"] + res_d["p_diff"]),
            "lift_diff": 0.5 * (res_q["lift_diff"] + res_d["lift_diff"]),
            "p_neglex": 0.5 * (res_q["p_neglex"] + res_d["p_neglex"]),
            "frac_q_diff": res_q["frac_with_diff"],
            "frac_d_diff": res_d["frac_with_diff"],
        }

    b_ret = _build_nevir_bundle(PROMPT_SEARCH_QUERY, PROMPT_DOCUMENT_NONE)
    b_sts = _build_nevir_bundle(PROMPT_STS, PROMPT_STS)

    # PAWS_val DLA + order differential norm + self-attention/entropy
    pw_txt = [f"{PROMPT_STS}{x}" for x in pw["s1"]] + [f"{PROMPT_STS}{x}" for x in pw["s2"]]
    pw_pref = detect_prefix_token_len(tokenizer, pw_txt, PROMPT_STS)
    res_pw = extract_per_head_dla_wov_and_attn(
        model, tokenizer, pw_txt, device=device, prefix_len=pw_pref
    )
    es1, es2 = res_pw["e_unit"][:n_pw], res_pw["e_unit"][n_pw:]
    ds1, ds2 = res_pw["delta_e_clean"][:, :n_pw], res_pw["delta_e_clean"][:, n_pw:]
    dla_pw_cos = _dla_cos(es1, es2, ds1, ds2)  # (H, n_pw)
    para_m = pw["labels"] == 1
    swap_m = pw["labels"] == 0
    dla_pw_gap = dla_pw_cos[:, para_m].mean(axis=-1) - dla_pw_cos[:, swap_m].mean(axis=-1)
    dla_pw_swap = dla_pw_cos[:, swap_m].mean(axis=-1)
    diff_l2 = np.linalg.norm(ds1 - ds2, axis=-1)  # (H, n_pw)
    wov_pw_swap_l2 = diff_l2[:, swap_m].mean(axis=-1)
    wov_pw_para_l2 = diff_l2[:, para_m].mean(axis=-1)
    wov_pw_ratio = wov_pw_swap_l2 / np.maximum(wov_pw_para_l2, 1e-8)

    # SciFact_dev DLA
    sf_q_t = [f"{PROMPT_FACT_QUERY}{x}" for x in sf["q"]]
    sf_d_t = [f"{PROMPT_DOCUMENT_NONE}{x}" for x in sf["pos"]] + [f"{PROMPT_DOCUMENT_NONE}{x}" for x in sf["neg"]]
    res_sf_q = extract_per_head_dla_wov_and_attn(
        model, tokenizer, sf_q_t, device=device,
        prefix_len=detect_prefix_token_len(tokenizer, sf_q_t, PROMPT_FACT_QUERY),
    )
    res_sf_d = extract_per_head_dla_wov_and_attn(
        model, tokenizer, sf_d_t, device=device,
        prefix_len=detect_prefix_token_len(tokenizer, sf_d_t, PROMPT_DOCUMENT_NONE),
    )
    eq_sf = res_sf_q["e_unit"]
    ep_sf, en_sf = res_sf_d["e_unit"][:n_sf], res_sf_d["e_unit"][n_sf:]
    dq_sf = res_sf_q["delta_e_clean"]
    dp_sf, dn_sf = res_sf_d["delta_e_clean"][:, :n_sf], res_sf_d["delta_e_clean"][:, n_sf:]
    dla_sf = (_dla_cos(eq_sf, ep_sf, dq_sf, dp_sf) - _dla_cos(eq_sf, en_sf, dq_sf, dn_sf)).mean(axis=-1)
    dla_clean_norm = np.linalg.norm(dq_sf, axis=-1).mean(axis=-1)

    lm = model.language_model
    per_head: list[dict[str, Any]] = []
    idx_h = 0
    for li in range(len(lm.layers)):
        nh = int(model.config.text_config.per_layer_config[li].num_attention_heads)
        ltype = str(model.config.text_config.layer_types[li])
        for hi in range(nh):
            per_head.append(
                {
                    "head": f"L{li:02d}H{hi}",
                    "layer": li,
                    "head_idx": hi,
                    "layer_type": ltype,
                    "dla_nevir_ret": float(b_ret["dla_margin"][idx_h]),
                    "dla_nevir_sts": float(b_sts["dla_margin"][idx_h]),
                    "wov_neg_ret_delta_margin": float(b_ret["wov_delta_margin"][idx_h]),
                    "wov_neg_ret_bilinear": float(b_ret["wov_bilinear"][idx_h]),
                    "wov_neg_sts_delta_margin": float(b_sts["wov_delta_margin"][idx_h]),
                    "wov_neg_sts_bilinear": float(b_sts["wov_bilinear"][idx_h]),
                    "wov_neg_ret_norm": float(b_ret["wov_norm"][idx_h]),
                    "wov_neg_ret_shift_norm": float(b_ret["wov_shift_norm"][idx_h]),
                    "p_prefix_ret_q": float(b_ret["p_prefix_q"][idx_h]),
                    "p_prefix_ret_d": float(b_ret["p_prefix_d"][idx_h]),
                    "p_prefix_sts_q": float(b_sts["p_prefix_q"][idx_h]),
                    "p_prefix_q_shift": float(b_ret["p_prefix_q"][idx_h] - b_sts["p_prefix_q"][idx_h]),
                    "p_diff_ret": float(b_ret["p_diff"][idx_h]),
                    "lift_diff_ret": float(b_ret["lift_diff"][idx_h]),
                    "p_diff_sts": float(b_sts["p_diff"][idx_h]),
                    "lift_diff_sts": float(b_sts["lift_diff"][idx_h]),
                    "p_neglex_ret": float(b_ret["p_neglex"][idx_h]),
                    "p_neglex_sts": float(b_sts["p_neglex"][idx_h]),
                    "dla_paws_gap": float(dla_pw_gap[idx_h]),
                    "dla_paws_swap_cos": float(dla_pw_swap[idx_h]),
                    "wov_paws_swap_l2": float(wov_pw_swap_l2[idx_h]),
                    "wov_paws_para_l2": float(wov_pw_para_l2[idx_h]),
                    "wov_paws_swap_to_para_ratio": float(wov_pw_ratio[idx_h]),
                    "p_self_paws": float(res_pw["p_self"][idx_h]),
                    "attn_entropy_paws": float(res_pw["attn_entropy"][idx_h]),
                    "dla_scifact": float(dla_sf[idx_h]),
                    "dla_clean_norm_sf": float(dla_clean_norm[idx_h]),
                }
            )
            idx_h += 1

    return {
        "elapsed_sec": round(time.time() - t0, 2),
        "nevir_ret_frac_q_diff": float(b_ret["frac_q_diff"]),
        "nevir_ret_frac_d_diff": float(b_ret["frac_d_diff"]),
        "nevir_sts_frac_q_diff": float(b_sts["frac_q_diff"]),
        "nevir_sts_frac_d_diff": float(b_sts["frac_d_diff"]),
        "per_head": per_head,
    }


def build_part_b4_blueprint(
    b2: dict[str, Any],
    b3: dict[str, Any],
) -> dict[str, Any]:
    """Merge B2 (KO) and B3 (DLA / W_OV / Attn) across all 96 heads into ranked tables."""
    ko_by_head = {row["head"]: row for row in b2["per_head"]}
    merged: list[dict[str, Any]] = []
    for row in b3["per_head"]:
        hname = row["head"]
        comb = {**row, **(ko_by_head.get(hname, {}))}
        merged.append(comb)

    # 1. Top positive W_OV negation copiers (filtered using prefix-cancelled wov_neg_ret_shift_norm)
    wov_shift_norms = np.array([m["wov_neg_ret_shift_norm"] for m in merged])
    norm_floor = float(np.percentile(wov_shift_norms, 25))
    top_wov_neg = sorted(
        merged,
        key=lambda m: m["wov_neg_ret_delta_margin"] + m["wov_neg_ret_bilinear"],
        reverse=True,
    )[:12]
    top_wov_bilinear = sorted(
        merged,
        key=lambda m: m["wov_neg_ret_bilinear"],
        reverse=True,
    )[:10]
    # 2. Top Retrieval-Prompt Negation Dampers (KO increases NevIR_ret margin!)
    top_ret_dampers = sorted(
        merged,
        key=lambda m: m.get("ko_d_nevir_ret_margin", 0.0),
        reverse=True,
    )[:10]
    # 3. Top Prompt-Suppression Differential Heads (KO helps ret MUCH more than sts)
    top_prompt_suppressors = sorted(
        merged,
        key=lambda m: m.get("ko_prompt_suppression_delta", 0.0),
        reverse=True,
    )[:10]
    # 4. Top PAWS Swap-Collapsing / Order-Damping Heads (KO raises PAWS AUROC or lowers swap_cos)
    top_paws_dampers = sorted(
        merged,
        key=lambda m: m.get("ko_d_paws_auroc", 0.0),
        reverse=True,
    )[:10]
    # 5. Top PAWS Order Carriers (KO hurts PAWS AUROC most OR highest swap-to-para W_OV differential)
    top_paws_carriers = sorted(
        merged,
        key=lambda m: m.get("ko_d_paws_auroc", 0.0),
    )[:10]
    # 6. Top SciFact Stay-Out Pillars (KO hurts SciFact margin most or causes largest emb drift)
    top_scifact_pillars = sorted(
        merged,
        key=lambda m: m.get("ko_d_scifact_margin", 0.0),
    )[:12]
    # 7. Anti-Copier & Silent Decoy Trap List (negative wov_neg_ret_delta_margin or bottom-quartile norm)
    top_anticopiers = sorted(
        merged,
        key=lambda m: m["wov_neg_ret_delta_margin"],
    )[:10]
    silent_decoys = sorted(merged, key=lambda m: m["wov_neg_ret_shift_norm"])[:10]

    # Candidate Lens 1 surgical Q-row roster (non-binding Phase 0 nomination for review!):
    # Prefer heads with audible prefix-cancelled W_OV shift norm, positive W_OV negation polarity
    # (linear or bilinear) OR strong PAWS order signal, AND modest SciFact KO impact (>= -0.015).
    safe_candidates = [
        m for m in merged
        if m["wov_neg_ret_shift_norm"] >= norm_floor
        and m.get("ko_d_scifact_margin", 0.0) >= -0.015
        and (
            (m["wov_neg_ret_delta_margin"] + m["wov_neg_ret_bilinear"]) > 0.0
            or m.get("ko_d_nevir_ret_margin", 0.0) > 0.002
            or m.get("ko_d_paws_auroc", 0.0) > 0.002
        )
    ]
    # Rank by combined positive W_OV negation gain (linear + bilinear) + PAWS order signal
    lens1_nominated = sorted(
        safe_candidates,
        key=lambda m: (
            m["wov_neg_ret_delta_margin"]
            + m["wov_neg_ret_bilinear"]
            + 0.5 * max(0.0, m.get("ko_d_nevir_ret_margin", 0.0))
            + 0.5 * max(0.0, m.get("ko_d_paws_gap", 0.0))
        ),
        reverse=True,
    )[:12]

    def _compact(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
        keys = [
            "head", "layer_type",
            "wov_neg_ret_delta_margin", "wov_neg_ret_bilinear",
            "wov_neg_ret_shift_norm", "wov_neg_ret_norm",
            "dla_nevir_ret", "dla_nevir_sts", "dla_paws_gap", "dla_scifact",
            "ko_d_nevir_ret_margin", "ko_d_nevir_ret_acc",
            "ko_d_nevir_sts_margin", "ko_prompt_suppression_delta",
            "ko_d_paws_auroc", "ko_d_paws_gap", "ko_d_paws_swap_cos",
            "ko_d_scifact_margin", "ko_scifact_emb_drift",
            "p_prefix_ret_q", "p_prefix_q_shift", "lift_diff_ret", "p_self_paws",
            "wov_paws_swap_to_para_ratio",
        ]
        return [{k: r[k] for k in keys if k in r} for r in rows]

    # Global vs Sliding summary statistics
    by_ltype: dict[str, dict[str, float]] = {}
    for lt in ("sliding_attention", "full_attention"):
        sub = [m for m in merged if m["layer_type"] == lt]
        if sub:
            by_ltype[lt] = {
                "n_heads": len(sub),
                "mean_abs_ko_scifact_margin": float(np.mean([abs(m.get("ko_d_scifact_margin", 0.0)) for m in sub])),
                "mean_ko_scifact_drift": float(np.mean([m.get("ko_scifact_emb_drift", 0.0) for m in sub])),
                "mean_p_prefix_ret_q": float(np.mean([m["p_prefix_ret_q"] for m in sub])),
                "mean_p_prefix_sts_q": float(np.mean([m["p_prefix_sts_q"] for m in sub])),
                "mean_lift_diff_ret": float(np.mean([m["lift_diff_ret"] for m in sub])),
                "mean_wov_neg_ret_delta_margin": float(np.mean([m["wov_neg_ret_delta_margin"] for m in sub])),
                "mean_wov_neg_ret_norm": float(np.mean([m["wov_neg_ret_norm"] for m in sub])),
                "mean_p_self_paws": float(np.mean([m["p_self_paws"] for m in sub])),
            }

    return {
        "n_merged_heads": len(merged),
        "dla_method_note": "frozen_gain_linearized_paln_and_final_norm_dla_paired_with_exact_nonlinear_ko",
        "global_vs_sliding_summary": by_ltype,
        "top_wov_neg_copiers": _compact(top_wov_neg),
        "top_wov_neg_bilinear_coherence": _compact(top_wov_bilinear),
        "top_ret_prompt_dampers": _compact(top_ret_dampers),
        "top_prompt_suppression_heads": _compact(top_prompt_suppressors),
        "top_paws_swap_dampers": _compact(top_paws_dampers),
        "top_paws_order_carriers": _compact(top_paws_carriers),
        "top_scifact_stayout_pillars": _compact(top_scifact_pillars),
        "top_wov_anticopiers_trap_list": _compact(top_anticopiers),
        "top_wov_silent_decoys": _compact(silent_decoys),
        "lens1_candidate_roster_phase0": _compact(lens1_nominated),
        "all_96_heads_merged": _compact(merged),
    }


# ============================================================================
# 7. Self-Test (Strict Parity, Hook Exactness, DLA Linearity, Adapter, Leaks)
# ============================================================================
def run_self_test(model_dir: Path, parquet_dir: Path, device: str) -> dict[str, Any]:
    t0 = time.time()
    gpu_info = check_gpu_power_cap(300.0)
    model, tokenizer, cfg, meta = load_eg2_text_fp32(model_dir, device=device, verify_sha=True)
    lm = model.language_model

    # 1. Verify bias-free o_proj & embedding_projection (required for exact additive DLA)
    for li, lay in enumerate(lm.layers):
        if lay.self_attn.o_proj.bias is not None:
            raise AssertionError(f"Layer {li} o_proj has bias!")
    if lm.embedding_projection.bias is not None:
        raise AssertionError("embedding_projection has bias!")

    # 2. Verify AutoModel vs SentenceTransformer parity (< 1e-5) on BOTH normal & truncated texts!
    from sentence_transformers import SentenceTransformer

    st = SentenceTransformer(
        str(model_dir),
        device=device,
        local_files_only=True,
        model_kwargs={"dtype": torch.float32},
        config_kwargs={"vision_config": None, "audio_config": None},
    )
    st.eval()
    probe_texts = [
        f"{PROMPT_SEARCH_QUERY}Does caffeine prevent sleep?",
        f"{PROMPT_DOCUMENT_NONE}Caffeine does not improve deep sleep quality.",
        f"{PROMPT_STS}The dog chased the cat across the yard.",
        f"{PROMPT_STS}The cat chased the dog across the yard.",
    ]
    e_auto = encode_texts_fp32(model, tokenizer, probe_texts, device=device, max_length=256, embed_dim=768)
    with torch.no_grad():
        e_st = np.asarray(
            st.encode(probe_texts, normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=False),
            dtype=np.float32,
        )
    st_vs_auto = float(np.max(np.abs(e_auto - e_st)))
    # Also test forced truncation (max_length=16) so trailing <eos> preservation matches ST bit-for-bit
    st.max_seq_length = 16
    e_auto_tr = encode_texts_fp32(model, tokenizer, probe_texts, device=device, max_length=16, embed_dim=768)
    with torch.no_grad():
        e_st_tr = np.asarray(
            st.encode(probe_texts, normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=False),
            dtype=np.float32,
        )
    st_vs_auto_trunc = float(np.max(np.abs(e_auto_tr - e_st_tr)))
    del st
    gc.collect()
    torch.cuda.empty_cache()
    if st_vs_auto >= 1e-5:
        raise AssertionError(f"ST vs AutoModel parity failed: max_diff={st_vs_auto:.3e}")
    if st_vs_auto_trunc >= 1e-5:
        raise AssertionError(f"Truncated ST vs AutoModel parity failed: max_diff={st_vs_auto_trunc:.3e}")

    # 3. Verify bs=1 vs batched parity (< 1e-5)
    e_bs1 = np.vstack(
        [encode_texts_fp32(model, tokenizer, [s], device=device, max_length=256, embed_dim=768) for s in probe_texts]
    )
    bs1_vs_batch = float(np.max(np.abs(e_auto - e_bs1)))
    if bs1_vs_batch >= 1e-5:
        raise AssertionError(f"bs=1 vs batched parity failed: max_diff={bs1_vs_batch:.3e}")

    # 4. Verify sdpa vs eager L2-normalized embedding parity (< 1e-4)
    prev_impl = lm.config._attn_implementation
    lm.config._attn_implementation = "eager"
    try:
        e_eager = encode_texts_fp32(model, tokenizer, probe_texts, device=device, max_length=256, embed_dim=768)
    finally:
        lm.config._attn_implementation = prev_impl
    sdpa_vs_eager = float(np.max(np.abs(e_auto - e_eager)))
    if sdpa_vs_eager >= 1e-4:
        raise AssertionError(f"sdpa vs eager parity failed: max_diff={sdpa_vs_eager:.3e}")

    # 5. Verify L23 hook exactness: proj(norm(l23_out)) == last_hidden_state
    cap_probe = extract_24layer_pooled_and_tokens(model, tokenizer, probe_texts, device=device, max_length=256)
    l23_hook_diff = float(np.max(np.abs(cap_probe["pooled_768"][-1] - e_auto)))
    if l23_hook_diff >= 1e-5:
        raise AssertionError(f"L23 hook exactness failed: max_diff={l23_hook_diff:.3e}")

    # 6a. Verify prefix-len detector does NOT swallow shared first word ("The")
    paws_probe = probe_texts[2:]
    sts_pref_len = detect_prefix_token_len(tokenizer, paws_probe, PROMPT_STS)
    raw_pref_ids = list(tokenizer(PROMPT_STS, add_special_tokens=True, padding=False)["input_ids"])
    if tokenizer.eos_token_id is not None and raw_pref_ids[-1] == tokenizer.eos_token_id:
        raw_pref_ids = raw_pref_ids[:-1]
    if sts_pref_len > len(raw_pref_ids):
        raise AssertionError(f"Prefix len {sts_pref_len} swallowed content beyond {len(raw_pref_ids)}")

    # 6b. Verify exact L23 additive head-sum identity + exact unit-sphere finite-difference cosine derivative!
    b3_probe = extract_per_head_dla_wov_and_attn(
        model, tokenizer, paws_probe, device=device, prefix_len=sts_pref_len
    )
    h_last_start = 23 * 4
    de_l23_sum = b3_probe["delta_e_clean"][h_last_start : h_last_start + 4].sum(axis=0)  # (2, 768)
    # Independent direct reference for L23 total paln(attn_total) projected to tangent space
    inp_p = tokenizer(paws_probe, padding=True, truncation=True, max_length=256, return_tensors="pt").to(device)
    ref_paln_out: list[torch.Tensor] = []
    ref_h23: list[torch.Tensor] = []
    hk_paln = lm.layers[23].post_attention_layernorm.register_forward_hook(
        lambda _m, _i, o: ref_paln_out.append(o.detach().to(torch.float32))
    )
    hk_h23 = lm.layers[23].register_forward_hook(
        lambda _m, _i, o: ref_h23.append(o.detach().to(torch.float32))
    )
    prev_impl_ref = lm.config._attn_implementation
    lm.config._attn_implementation = "eager"
    try:
        with torch.no_grad():
            out_ref = model(**inp_p)
    finally:
        lm.config._attn_implementation = prev_impl_ref
        hk_paln.remove()
        hk_h23.remove()
    mf_p = inp_p["attention_mask"].to(torch.float32).unsqueeze(-1)
    den_p = mf_p.sum(dim=1).clamp(min=1e-9)
    e_raw_p = (out_ref.last_hidden_state.to(torch.float32) * mf_p).sum(dim=1) / den_p
    enorm_p = e_raw_p.norm(dim=-1, keepdim=True)
    eu_p = e_raw_p / enorm_p
    fn_eps = float(getattr(lm.norm, "variance_epsilon", getattr(lm.norm, "eps", 1e-6)))
    g_fin_p = torch.rsqrt(ref_h23[0].pow(2).mean(dim=-1, keepdim=True) + fn_eps) * lm.norm.weight.detach().to(torch.float32)
    ls23 = float(lm.layers[23].layer_scalar.detach().cpu().item())
    pooled_ref_512 = ((ref_paln_out[0] * ls23) * g_fin_p * mf_p).sum(dim=1) / den_p
    de_raw_ref = torch.matmul(pooled_ref_512, lm.embedding_projection.weight.detach().to(torch.float32).T)
    de_tan_ref = ((de_raw_ref - (de_raw_ref * eu_p).sum(dim=-1, keepdim=True) * eu_p) / enorm_p).cpu().numpy()
    l23_head_sum_err = float(np.max(np.abs(de_l23_sum - de_tan_ref)))
    if l23_head_sum_err >= 1e-5:
        raise AssertionError(f"L23 additive head-sum DLA identity failed: max_err={l23_head_sum_err:.3e}")

    # Centered finite-difference check of _dla_cos in float64 (avoids NumPy 2.x fp32 cancellation!)
    eps_fd = 1e-4
    e_raw_np = e_raw_p.cpu().numpy().astype(np.float64)
    de_raw_np = de_raw_ref.cpu().numpy().astype(np.float64)
    def _unit_cos(a: np.ndarray, b: np.ndarray) -> float:
        ua = a / np.linalg.norm(a)
        ub = b / np.linalg.norm(b)
        return float(np.dot(ua, ub))
    fd_cos_deriv = (
        _unit_cos(e_raw_np[0] + eps_fd * de_raw_np[0], e_raw_np[1] + eps_fd * de_raw_np[1])
        - _unit_cos(e_raw_np[0] - eps_fd * de_raw_np[0], e_raw_np[1] - eps_fd * de_raw_np[1])
    ) / (2.0 * eps_fd)
    dla_l23_cos = float(
        _dla_cos(
            b3_probe["e_unit"][:1],
            b3_probe["e_unit"][1:2],
            de_l23_sum[None, :1],
            de_l23_sum[None, 1:2],
        )[0, 0]
    )
    fd_vs_dla_err = abs(fd_cos_deriv - dla_l23_cos)
    if fd_vs_dla_err >= 1e-4:
        raise AssertionError(f"Finite-diff vs _dla_cos mismatch: fd={fd_cos_deriv:.6f}, dla={dla_l23_cos:.6f}")

    # 6c. Verify KO pre-hook zeroes all 4 heads cleanly on BOTH sliding (L00) & full (L05), and restores base 0.0
    ko_zero_errs: dict[str, float] = {}
    for check_li, tag in [(0, "sliding_L00"), (5, "full_L05")]:
        sa_c = lm.layers[check_li].self_attn
        attn_out_cap: list[torch.Tensor] = []
        hk_pre = sa_c.o_proj.register_forward_pre_hook(lambda _m, inp: (torch.zeros_like(inp[0]),) + inp[1:])
        hk_post = sa_c.o_proj.register_forward_hook(lambda _m, _i, o: attn_out_cap.append(o.detach()))
        try:
            with torch.no_grad():
                _ = model(**inp_p)
        finally:
            hk_pre.remove()
            hk_post.remove()
        ko_zero_errs[tag] = float(attn_out_cap[0].abs().max().item())
        if ko_zero_errs[tag] >= 1e-6:
            raise AssertionError(f"KO zero check failed on {tag}: {ko_zero_errs[tag]:.3e}")
    e_after_ko = encode_texts_fp32(model, tokenizer, probe_texts, device=device, max_length=256, embed_dim=768)
    ko_restore_diff = float(np.max(np.abs(e_after_ko - e_auto)))
    if ko_restore_diff != 0.0:
        raise AssertionError(f"Base embedding not restored identically after KO hook removal: {ko_restore_diff:.3e}")

    # 7. Verify EG2LocalFP32MTEBAdapter on Retrieval, STS, Reranking + similarity / similarity_pairwise + multi-call audit
    from mteb.types import PromptType
    adapter768 = EG2LocalFP32MTEBAdapter(model, tokenizer, device=device, embed_dim=768)
    adapter256 = EG2LocalFP32MTEBAdapter(model, tokenizer, device=device, embed_dim=256)
    scifact_md = mteb.get_tasks(tasks=["SciFact"])[0].metadata
    sts_md = mteb.get_tasks(tasks=["STSBenchmark"])[0].metadata
    rerank_md = mteb.get_tasks(tasks=["AskUbuntuDupQuestions"])[0].metadata
    mock_doc_dl = [{"title": ["Study A", ""], "body": ["Cats sleep often.", "Dogs bark."], "text": ["Study A Cats sleep often.", "Dogs bark."]}]
    mock_q_dl = [{"text": ["Do cats sleep?", "Do dogs bark?"]}]
    d768 = adapter768.encode(mock_doc_dl, task_metadata=scifact_md, hf_split="test", hf_subset="default", prompt_type=PromptType.document)
    q768 = adapter768.encode(mock_q_dl, task_metadata=scifact_md, hf_split="test", hf_subset="default", prompt_type=PromptType.query)
    # Test MTEB's real ScoringFunction.COSINE similarity & pairwise similarity (guards Blocker 2!)
    sim_mat = adapter768.similarity(q768, d768)
    sim_pw = adapter768.similarity_pairwise(q768, d768)
    assert tuple(sim_mat.shape) == (2, 2) and tuple(sim_pw.shape) == (2,)
    # Test STS multi-call prompt_audit aggregation
    s256_a = adapter256.encode(mock_q_dl, task_metadata=sts_md, hf_split="test", hf_subset="default", prompt_type=None)
    s256_b = adapter256.encode(mock_q_dl, task_metadata=sts_md, hf_split="test", hf_subset="default", prompt_type=None)
    assert s256_a.shape == (2, 256) and s256_b.shape == (2, 256)
    assert adapter256.prompt_audit["STSBenchmark::default::none"]["n_calls"] == 2
    assert adapter256.prompt_audit["STSBenchmark::default::none"]["n_texts"] == 4
    # Test symmetric Reranking (AskUbuntuDupQuestions with PromptType.document must use query template, NOT title/text!)
    rr_doc = adapter768.encode(mock_q_dl, task_metadata=rerank_md, hf_split="test", hf_subset="default", prompt_type=PromptType.document)
    rr_q = adapter768.encode(mock_q_dl, task_metadata=rerank_md, hf_split="test", hf_subset="default", prompt_type=PromptType.query)
    rerank_sym_diff = float(np.max(np.abs(rr_doc - rr_q)))
    if rerank_sym_diff != 0.0:
        raise AssertionError(f"AskUbuntuDupQuestions Reranking not symmetric: diff={rerank_sym_diff:.3e}")
    # Exact parity check against manual encode_texts_fp32 with Google's title formatting
    manual_d = encode_texts_fp32(
        model, tokenizer,
        ["title: Study A | text: Cats sleep often.", "title: none | text: Dogs bark."],
        device=device, max_length=4096, embed_dim=768,
    )
    adapter_doc_diff = float(np.max(np.abs(d768 - manual_d)))
    if adapter_doc_diff >= 1e-6:
        raise AssertionError(f"Adapter doc parity failed: {adapter_doc_diff:.3e}")

    # 8. Mini end-to-end smoke of B1, B2 (BOTH sliding & full heads!), B3, B4 on tiny validation slices
    mini_slices = build_disjoint_census_slices(
        parquet_dir, model, tokenizer, device,
        n_nevir_b1=12, n_nevir_ko=8, n_paws_b1=16, n_paws_ko=12, n_sf_b1=12, n_sf_ko=8,
    )
    b1_mini = run_part_b1_24layer_and_spectral(model, tokenizer, mini_slices, device)
    b2_mini = run_part_b2_96head_ko(
        model, tokenizer, mini_slices, device, head_subset=[(0, 0), (5, 0), (12, 1), (23, 3)]
    )
    b3_mini = run_part_b3_attention_dla_wov(model, tokenizer, mini_slices, device)
    b4_mini = build_part_b4_blueprint(b2_mini, b3_mini)

    payload = {
        "mode": "self_test",
        "gpu_info": gpu_info,
        "model_meta": {k: v for k, v in meta.items() if k != "layers"},
        "parity": {
            "st_vs_automodel_max_diff": st_vs_auto,
            "st_vs_automodel_trunc16_max_diff": st_vs_auto_trunc,
            "bs1_vs_batch_max_diff": bs1_vs_batch,
            "sdpa_vs_eager_max_diff": sdpa_vs_eager,
            "l23_hook_vs_last_hidden_max_diff": l23_hook_diff,
            "l23_head_sum_dla_max_err": l23_head_sum_err,
            "fd_vs_dla_cos_err": fd_vs_dla_err,
            "ko_zero_errs": ko_zero_errs,
            "ko_restore_diff": ko_restore_diff,
            "adapter_doc_parity_max_diff": adapter_doc_diff,
            "rerank_symmetric_diff": rerank_sym_diff,
            "sts_pref_len": int(sts_pref_len),
        },
        "adapter_prompt_audit_keys": sorted(adapter768.prompt_audit.keys()),
        "mini_b1_layers": len(b1_mini["layer_trajectory"]),
        "mini_b2_heads": b2_mini["n_heads_swept"],
        "mini_b3_heads": len(b3_mini["per_head"]),
        "mini_b4_merged": b4_mini["n_merged_heads"],
        "elapsed_sec": round(time.time() - t0, 2),
    }
    leak_check = assert_no_raw_text_or_path_leaks(payload)
    payload["leak_check"] = leak_check

    # Release ALL references holding CUDA tensors (including lm, lay, sa_c, attn_out_cap, out_ref, inp_p, ref_h23, ref_paln_out!)
    del lm, lay, sa_c, attn_out_cap, inp_p, out_ref, ref_paln_out, ref_h23, mf_p, den_p, e_raw_p, enorm_p, eu_p, g_fin_p, pooled_ref_512, de_raw_ref, sim_mat, sim_pw, model, tokenizer, adapter768, adapter256
    post_mb = clear_cuda_cache_and_assert_vram(32.0)
    payload["post_vram_mb"] = post_mb
    payload["self_test_passed"] = True
    return payload


# ============================================================================
# 8. Full Phase 0 Execution
# ============================================================================
def run_full_phase0(
    model_dir: Path,
    parquet_dir: Path,
    out_path: Path,
    device: str,
) -> dict[str, Any]:
    t0 = time.time()
    gpu_info = check_gpu_power_cap(300.0)
    print(f"[Phase0] GPU verified: {gpu_info}", flush=True)
    model, tokenizer, _cfg, meta = load_eg2_text_fp32(model_dir, device=device, verify_sha=True)
    print(f"[Phase0] Loaded {meta['model_id']} ({meta['n_params_text_only']:,} params, {meta['n_total_heads']} heads)", flush=True)

    # Part A1: Official HF MTEB 768-d and mrl256
    print("[Phase0] Part A1: Running official HF MTEB 10-task suite (768-d)...", flush=True)
    mteb_768 = run_official_mteb_suite(model, tokenizer, device, embed_dim=768, max_length=4096)
    print(f"[Phase0] MTEB 768-d done in {mteb_768['elapsed_sec']}s: macro10={mteb_768['macro_10_mean']:.4f}", flush=True)

    print("[Phase0] Part A1: Running official HF MTEB 10-task suite (mrl256)...", flush=True)
    mteb_256 = run_official_mteb_suite(model, tokenizer, device, embed_dim=MRL_DIM, max_length=4096)
    print(f"[Phase0] MTEB mrl256 done in {mteb_256['elapsed_sec']}s: macro10={mteb_256['macro_10_mean']:.4f}", flush=True)

    mteb_mrl_delta = {
        "macro_10_delta_256_minus_768": mteb_256["macro_10_mean"] - mteb_768["macro_10_mean"],
        "per_task_delta_256_minus_768": {
            tname: mteb_256["per_task"][tname]["main_score"] - mteb_768["per_task"][tname]["main_score"]
            for tname, _ in OFFICIAL_MTEB_TASKS
            if tname in mteb_768["per_task"] and tname in mteb_256["per_task"]
        },
    }

    # Part A2: Mouse SEED=303 exact sealed-test parity check
    print("[Phase0] Part A2: Running Mouse SEED=303 sealed-test parity (NevIR 1,383 / PAWS 8,000 / SciFact 300)...", flush=True)
    mouse_parity = run_mouse_seed303_parity(model, tokenizer, parquet_dir, device)
    print(f"[Phase0] Mouse parity max_abs_delta={mouse_parity['max_abs_parity_delta']:.5f}", flush=True)

    # Part B: Strictly test-disjoint validation/train census slices
    print("[Phase0] Building strictly test-disjoint census slices (val/train)...", flush=True)
    slices = build_disjoint_census_slices(
        parquet_dir, model, tokenizer, device,
        n_nevir_b1=225, n_nevir_ko=128,
        n_paws_b1=400, n_paws_ko=256,
        n_sf_b1=200, n_sf_ko=128,
    )

    print("[Phase0] Part B1: Running 24-layer Held>Said trajectory + PAWS token Chamfer + spectral band...", flush=True)
    part_b1 = run_part_b1_24layer_and_spectral(model, tokenizer, slices, device)
    print(f"[Phase0] Part B1 done (L23 nevir_ret={part_b1['layer_trajectory'][-1]['nevir_ret_768_acc']:.4f}, paws_chamfer={part_b1['layer_trajectory'][-1]['paws_tok_chamfer_auroc']:.4f})", flush=True)

    print("[Phase0] Part B2: Running full 96-head exact causal Zero-Knockout (KO) sweep...", flush=True)
    part_b2 = run_part_b2_96head_ko(model, tokenizer, slices, device)
    print(f"[Phase0] Part B2 done in {part_b2['elapsed_sec']}s ({part_b2['n_heads_swept']} heads)", flush=True)

    print("[Phase0] Part B3: Running full 96-head eager attention + linearized DLA + pure frozen W_OV polarity...", flush=True)
    part_b3 = run_part_b3_attention_dla_wov(model, tokenizer, slices, device)
    print(f"[Phase0] Part B3 done in {part_b3['elapsed_sec']}s", flush=True)

    part_b4 = build_part_b4_blueprint(part_b2, part_b3)

    del model, tokenizer
    post_mb = clear_cuda_cache_and_assert_vram(32.0)

    report = {
        "experiment": "bet2_eg2_phase0_before_mteb_and_wov_census",
        "zero_text_stored": True,
        "census_strictly_test_disjoint": True,
        "seed_census": SEED_CENSUS,
        "gpu_info": gpu_info,
        "post_vram_mb": post_mb,
        "elapsed_total_sec": round(time.time() - t0, 2),
        "model_meta": meta,
        "part_a_official_mteb_before": {
            "dim_768": mteb_768,
            "dim_mrl256": mteb_256,
            "mrl256_minus_768": mteb_mrl_delta,
        },
        "part_a_mouse_seed303_parity": mouse_parity,
        "part_b1_24layer_and_spectral": part_b1,
        "part_b2_96head_ko": part_b2,
        "part_b3_96head_attn_dla_wov": part_b3,
        "part_b4_head_blueprint": part_b4,
        "compounding_2x2_plan": {
            "base": "google/embeddinggemma-2 untouched fp32 (SHA 197a3296...)",
            "lens_1_always_on": {
                "target": "Always-On Order + Negation Guard (PAWS-Wiki + NevIR + BRIGHT length/negation)",
                "method": "Surgical r=16 Q-row adapters on W_OV-verified heads + Additive Curvature-Only K-FAC (neutral retrieval + STS + SciFact-disjoint corpus)",
                "zero_regression_lock": "<= 0.5 pp drop on official MTEB Macro-10 (768d & mrl256), SciFact, ArguAna, and LongMemEval-S",
            },
            "lens_2_toggleable": {
                "target": "Toggleable Anti-Surface Structural Lens (ARN Far / cross-surface analogy)",
                "method": "Separate hot-swappable r=16 adapter (isolated from Lens 1 so entity-preservation and entity-stripping never collide in one vector)",
                "eval_lock": "ARN strictly eval-only (zero training on ARN)",
            },
        },
    }
    save_json_atomic(out_path, report)
    print(f"[Phase0] Saved verified leak-free report to {out_path.name} (post_vram={post_mb:.2f} MB, total={report['elapsed_total_sec']}s)", flush=True)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Bet 2 Phase 0: Before MTEB + 96-Head W_OV Census")
    parser.add_argument("--mode", choices=("prefetch", "self_test", "run"), required=True)
    parser.add_argument("--model_dir", type=Path, default=EG2_DEFAULT_LOCAL_DIR)
    parser.add_argument("--parquet_dir", type=Path, default=EG2_DEFAULT_PARQUET_DIR)
    parser.add_argument(
        "--out_json",
        type=Path,
        default=Path("reports/bet2_eg2_phase0_before_mteb_and_wov_census.json"),
    )
    parser.add_argument("--device", type=str, default="cuda")
    args = parser.parse_args()

    enforce_tf32_off()
    if args.mode == "prefetch":
        res = prefetch_mteb_tasks()
        print("PREFETCH_OK", len(res), sorted(res.keys()))
        for k, v in res.items():
            print(f"  {k:26s} {v}")
        return

    if args.mode == "self_test":
        res = run_self_test(args.model_dir, args.parquet_dir, args.device)
        print("SELF_TEST_PASSED:", res["self_test_passed"])
        print("PARITY:", res["parity"])
        print("POST_VRAM_MB:", res["post_vram_mb"], "ELAPSED_SEC:", res["elapsed_sec"])
        return

    run_full_phase0(args.model_dir, args.parquet_dir, args.out_json, args.device)


if __name__ == "__main__":
    main()
