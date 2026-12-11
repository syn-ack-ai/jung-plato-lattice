#!/usr/bin/env python3
"""
Exploratory Referee Addition C.2 (2026-12-01 11:35 PT) — Word-Overlap Baselines
(Word TF-IDF & Bag-of-Words, No Model) on the 596 Strict Test ARN Items, Per Partition.

STATUS: EXPLORATORY_UNREGISTERED (NO MODEL, NO TRAINING; CPU-only; zero ARN text stored in JSON/stdout).

Question:
  Several small base models score below 0.50 on `far_vs_far` when they answer by content.
  Does surface word overlap (word TF-IDF cosine, bag-of-words count cosine, and binary word
  Jaccard / overlap) also point to the wrong option (< 0.50) on `far_vs_far`?

Exact Specification:
  - Uses the exact same 596 strict 3-story-disjoint test items as Items 156/157/159/162
    (`I156.build_strict_3story_disjoint_arn_split`, verified split SHA-256).
  - Baselines (no model, tokenization = lowercase regex `[a-z]+`, evaluated both with all
    words and with standard English stop-words removed as a sensitivity check):
      1. `word_tfidf_cosine` (IDF fitted across all unique stories in the 596 test items;
         also reports `word_tfidf_fit_idf` with IDF fitted strictly on the 268 fit items only)
      2. `bow_count_cosine` (L2-normalized raw word-count cosine)
      3. `bow_binary_jaccard` (|Q cap C| / |Q cup C|)
  - For each item i: hit = 1.0 if sim(query, analogy) > sim(query, distractor),
    0.5 if exact tie, 0.0 otherwise. Reports exact tie count, accuracy per partition & total,
    surface slope (near_vs_far - far_vs_near), and 10k item-bootstrap 95% CIs (including
    exact test against 0.50 chance).
"""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import sys
import time
import zlib

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import run_exploratory_item150_anchor_swap_comparison_stage_cuda as I150
import run_exploratory_item156_working_out_relay_cuda as I156

PARTITIONS = ("far_vs_near", "near_vs_far", "far_vs_far", "near_vs_near")

STOPWORDS = frozenset(
    {
        "a", "an", "and", "are", "as", "at", "be", "been", "being", "but", "by",
        "can", "could", "did", "do", "does", "for", "from", "had", "has", "have",
        "he", "her", "hers", "him", "his", "i", "if", "in", "into", "is", "it",
        "its", "me", "my", "no", "not", "of", "on", "or", "our", "out", "she",
        "so", "some", "that", "the", "their", "them", "then", "there", "these",
        "they", "this", "to", "too", "up", "us", "very", "was", "we", "were",
        "what", "when", "where", "which", "who", "will", "with", "would", "you", "your",
    }
)


def _det_seed(tag: str) -> int:
    return int(zlib.crc32(tag.encode("utf-8")) & 0x7FFFFFFF)


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _tokenize(text: str, drop_stop: bool = False) -> list[str]:
    toks = re.findall(r"[a-z]+", text.lower())
    if drop_stop:
        toks = [t for t in toks if t not in STOPWORDS]
    return toks


def _boot_mean_ci(vals: np.ndarray, seed: int, n_boot: int = 10000) -> dict:
    v = np.asarray(vals, dtype=np.float64)
    n = len(v)
    mean_v = float(v.mean())
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    bm = v[idx].mean(axis=1)
    lo, hi = float(np.quantile(bm, 0.025)), float(np.quantile(bm, 0.975))
    return {
        "n": int(n),
        "mean": round(mean_v, 5),
        "ci95": [round(lo, 5), round(hi, 5)],
        "sig_gt_0p50": bool(lo > 0.50),
        "sig_lt_0p50": bool(hi < 0.50),
    }


def _cos_sparse(c1: dict[str, float], c2: dict[str, float]) -> float:
    if not c1 or not c2:
        return 0.0
    n1 = float(np.sqrt(sum(v * v for v in c1.values())))
    n2 = float(np.sqrt(sum(v * v for v in c2.values())))
    if n1 <= 0.0 or n2 <= 0.0:
        return 0.0
    if len(c1) > len(c2):
        c1, c2 = c2, c1
    dot = sum(v * c2.get(k, 0.0) for k, v in c1.items())
    return float(dot / (n1 * n2))


def _jaccard_sets(s1: set[str], s2: set[str]) -> float:
    u = len(s1 | s2)
    return float(len(s1 & s2) / u) if u > 0 else 0.0


def _build_idf(stories: list[str], drop_stop: bool) -> tuple[dict[str, float], int]:
    uniq = sorted(set(stories))
    df = Counter()
    for st in uniq:
        df.update(set(_tokenize(st, drop_stop=drop_stop)))
    n_doc = len(uniq)
    idf = {w: float(np.log((1.0 + n_doc) / (1.0 + c)) + 1.0) for w, c in df.items()}
    return idf, n_doc


def _eval_method(test_rows: list[dict], sim_fn, tag: str) -> dict:
    cats = np.array([r["category"] for r in test_rows])
    hits = np.empty(len(test_rows), dtype=np.float64)
    diffs = np.empty(len(test_rows), dtype=np.float64)
    ties = np.zeros(len(test_rows), dtype=bool)
    for i, r in enumerate(test_rows):
        sa = sim_fn(r["query"], r["analogy"])
        sd = sim_fn(r["query"], r["distractor"])
        diffs[i] = sa - sd
        if sa > sd + 1e-12:
            hits[i] = 1.0
        elif sd > sa + 1e-12:
            hits[i] = 0.0
        else:
            hits[i] = 0.5
            ties[i] = True

    by_p = {}
    for p in PARTITIONS:
        m = cats == p
        rec = _boot_mean_ci(hits[m], _det_seed(f"c2|{tag}|{p}"))
        rec["n_ties"] = int(ties[m].sum())
        rec["n_wins"] = int((hits[m] == 1.0).sum())
        rec["n_losses"] = int((hits[m] == 0.0).sum())
        rec["mean_sim_diff"] = round(float(diffs[m].mean()), 6)
        by_p[p] = rec

    tot = _boot_mean_ci(hits, _det_seed(f"c2|{tag}|tot"))
    tot["n_ties"] = int(ties.sum())
    tot["n_wins"] = int((hits == 1.0).sum())
    tot["n_losses"] = int((hits == 0.0).sum())
    tot["mean_sim_diff"] = round(float(diffs.mean()), 6)
    slope = round(float(by_p["near_vs_far"]["mean"] - by_p["far_vs_near"]["mean"]), 5)
    return {
        "by_partition": by_p,
        "total": tot,
        "surface_slope": slope,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arn-csv", type=Path, required=True)
    ap.add_argument("--out-json", type=Path, required=True)
    args = ap.parse_args()

    t0 = time.time()
    import csv
    rows = I150._load_arn_rows(args.arn_csv)
    with args.arn_csv.open("r", encoding="utf-8-sig", newline="") as f:
        for row, r_csv in zip(rows, csv.DictReader(f)):
            row["proverb"] = r_csv["proverb"].strip()
    fit_idx, test_idx, split_meta = I156.build_strict_3story_disjoint_arn_split(rows)
    fit_rows = [rows[int(i)] for i in fit_idx.tolist()]
    test_rows = [rows[int(i)] for i in test_idx.tolist()]
    assert len(test_rows) == 596, f"Expected 596 strict test rows, got {len(test_rows)}"

    fit_stories = [r[k] for r in fit_rows for k in ("query", "analogy", "distractor")]
    test_stories = [r[k] for r in test_rows for k in ("query", "analogy", "distractor")]

    results = {}
    for variant_tag, drop_stop in (("all_words", False), ("no_stopwords", True)):
        idf_test, n_doc_test = _build_idf(test_stories, drop_stop=drop_stop)
        idf_fit, n_doc_fit = _build_idf(fit_stories, drop_stop=drop_stop)
        default_idf_fit = float(np.log((1.0 + n_doc_fit) / 1.0) + 1.0)

        def _tfidf_vec(txt: str, idf_map: dict[str, float], def_idf: float) -> dict[str, float]:
            c = Counter(_tokenize(txt, drop_stop=drop_stop))
            return {w: float(cnt) * idf_map.get(w, def_idf) for w, cnt in c.items()}

        def _bow_vec(txt: str) -> dict[str, float]:
            return {w: float(cnt) for w, cnt in Counter(_tokenize(txt, drop_stop=drop_stop)).items()}

        v_res = {
            "n_unique_test_stories": int(n_doc_test),
            "n_unique_fit_stories": int(n_doc_fit),
            "word_tfidf_cosine_test_idf": _eval_method(
                test_rows,
                lambda q, c: _cos_sparse(_tfidf_vec(q, idf_test, 1.0), _tfidf_vec(c, idf_test, 1.0)),
                f"{variant_tag}|tfidf_test",
            ),
            "word_tfidf_cosine_fit_idf": _eval_method(
                test_rows,
                lambda q, c: _cos_sparse(_tfidf_vec(q, idf_fit, default_idf_fit), _tfidf_vec(c, idf_fit, default_idf_fit)),
                f"{variant_tag}|tfidf_fit",
            ),
            "bow_count_cosine": _eval_method(
                test_rows,
                lambda q, c: _cos_sparse(_bow_vec(q), _bow_vec(c)),
                f"{variant_tag}|bow_cos",
            ),
            "bow_binary_jaccard": _eval_method(
                test_rows,
                lambda q, c: _jaccard_sets(set(_tokenize(q, drop_stop=drop_stop)), set(_tokenize(c, drop_stop=drop_stop))),
                f"{variant_tag}|bow_jac",
            ),
        }
        results[variant_tag] = v_res

    rep = {
        "status": "COMPLETE",
        "exploratory_only": True,
        "item": "Referee Addition C.2 (2026-12-01 11:35 PT) — Word-Overlap Baselines on 596 Strict Test ARN Items",
        "no_model": True,
        "zero_arn_text_stored": True,
        "script_sha256": _sha256_file(Path(__file__)),
        "split_meta": split_meta,
        "n_test_items": len(test_rows),
        "partition_counts": {p: int(sum(1 for r in test_rows if r["category"] == p)) for p in PARTITIONS},
        "results": results,
        "elapsed_sec": round(time.time() - t0, 3),
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")

    for vtag, vres in results.items():
        print(f"=== {vtag} ===", flush=True)
        for mkey in ("word_tfidf_cosine_test_idf", "word_tfidf_cosine_fit_idf", "bow_count_cosine", "bow_binary_jaccard"):
            mr = vres[mkey]
            bp = mr["by_partition"]
            print(
                f"  {mkey:27s} | tot={mr['total']['mean']:.4f} | "
                f"fvn={bp['far_vs_near']['mean']:.4f} {bp['far_vs_near']['ci95']} | "
                f"nvf={bp['near_vs_far']['mean']:.4f} {bp['near_vs_far']['ci95']} | "
                f"fvf={bp['far_vs_far']['mean']:.4f} {bp['far_vs_far']['ci95']} (lt05={bp['far_vs_far']['sig_lt_0p50']}) | "
                f"nvn={bp['near_vs_near']['mean']:.4f} {bp['near_vs_near']['ci95']} | slp={mr['surface_slope']:+.4f}",
                flush=True,
            )


if __name__ == "__main__":
    main()
