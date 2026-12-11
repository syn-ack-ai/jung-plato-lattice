#!/usr/bin/env python3
"""Exploratory Item 162 Query-Swap Paired Analysis & Candidate-Only Cue Audit
(Referee Note 2026-12-01 18:50 PT Points 1a & 2 — CPU-ONLY, ZERO TRAINING, ZERO ARN TEXT STORED).

Outputs:
  - Point 1a: For `gold`, `teacher_fewshot`, and `untouched` (from saved `item162` & `item162c`
    per-item both-orders NPZs), exact `right_query`, `wrong_query`, and `right - wrong` paired
    10k item-bootstrap 95% CIs on `total` and all 4 partitions (`far_vs_far`, `far_vs_near`,
    `near_vs_far`, `near_vs_near`), labelling trained-arm near partitions
    `"solvable from the candidates alone"`.
  - Point 2: Candidate-only predictability on the 596 test items (query completely hidden;
    fit strictly on the 268 fit items of canonical split `1af9f98a1d34...`), per partition and total:
      1. Character length (fit-chosen direction globally + per-partition, plus raw longer/shorter/tie)
      2. Token count (`Qwen/Qwen3-0.6B-Base` tokenizer + whitespace word count companion)
      3. Sentence count
      4. Bag-of-words classifier on candidate pair with query hidden (trained strictly on 268 fit
         items; L2 LogisticRegression on symmetric pairwise TF-IDF diff `(1,1)` & `(1,2)`, plus
         raw count `(1,1)` & single-candidate binary classifier sensitivity)
    Accuracy and counts ONLY — ZERO vocabulary words, ZERO feature strings, ZERO ARN text.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import time
from pathlib import Path

import numpy as np

PARTITIONS = ("far_vs_far", "far_vs_near", "near_vs_far", "near_vs_near")
NEAR_PARTITIONS = ("near_vs_far", "near_vs_near")
EXPECTED_SPLIT_SHA256 = "1af9f98a1d349a3231b2d13aff613662d9d80310f2edaba8c36bd8e93397c153"


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _det_seed(tag: str) -> int:
    return int(hashlib.sha256(tag.encode("utf-8")).hexdigest()[:8], 16)


def _load_arn_rows_csv(arn_csv: Path) -> list[dict]:
    rows = []
    with arn_csv.open("r", encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            q = (r["query_narrative"] or "").strip()
            c1 = (r["first_choice"] or "").strip()
            c2 = (r["second_choice"] or "").strip()
            ca = str(r["correct_answer"]).strip()
            assert ca in ("1", "2"), f"Unexpected correct_answer: {ca!r}"
            ana, dis = (c1, c2) if ca == "1" else (c2, c1)
            al = (r["analogy_level"] or "").strip().lower()
            ds = (r["distractor_similarity"] or "").strip().lower()
            assert al in ("far", "near") and ds in ("high", "low")
            cat = f"{al}_vs_{'near' if ds == 'high' else 'far'}"
            rows.append({
                "proverb": (r["proverb"] or "").strip(),
                "query": q,
                "analogy": ana,
                "distractor": dis,
                "category": cat,
            })
    return rows


def build_strict_3story_disjoint_arn_split(rows: list[dict], target_fit_frac: float = 0.25):
    N = len(rows)
    assert N == 1095
    by_prov: dict[str, list[int]] = {}
    for i, r in enumerate(rows):
        by_prov.setdefault(r["proverb"].strip().lower(), []).append(i)
    provs = sorted(by_prov.keys(), key=lambda p: hashlib.sha256(f"strict3story|{p}".encode()).hexdigest())
    k_fit = max(1, int(round(len(provs) * target_fit_frac)))
    fit_idx = sorted(i for p in provs[:k_fit] for i in by_prov[p])
    fit_stories = {rows[i][c].strip().lower() for i in fit_idx for c in ("query", "analogy", "distractor")}
    test_idx = sorted(
        i for p in provs[k_fit:] for i in by_prov[p]
        if all(rows[i][c].strip().lower() not in fit_stories for c in ("query", "analogy", "distractor"))
    )
    split_sha = hashlib.sha256(
        (",".join(map(str, fit_idx)) + "|" + ",".join(map(str, test_idx))).encode()
    ).hexdigest()
    assert split_sha == EXPECTED_SPLIT_SHA256, f"Split SHA mismatch: {split_sha}"
    return np.array(fit_idx, dtype=np.int32), np.array(test_idx, dtype=np.int32), split_sha


def _boot_mean_ci(vals: np.ndarray, seed: int, n_boot: int = 10000) -> dict:
    v = np.asarray(vals, dtype=np.float64)
    n = int(len(v))
    obs = float(v.mean())
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    boots = v[idx].mean(axis=1)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return {
        "n_items": n,
        "acc": round(obs, 5),
        "se_boot": round(float(boots.std(ddof=1)), 5),
        "ci95": [round(float(lo), 5), round(float(hi), 5)],
        "gt_0p50": bool(lo > 0.5),
        "lt_0p50": bool(hi < 0.5),
    }


def _paired_boot_diff_ci(a: np.ndarray, b: np.ndarray, seed: int, n_boot: int = 10000) -> dict:
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    assert a.shape == b.shape
    diff = a - b
    n = int(len(diff))
    obs = float(diff.mean())
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    boots = diff[idx].mean(axis=1)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return {
        "n_items": n,
        "obs": round(obs, 5),
        "se_boot": round(float(boots.std(ddof=1)), 5),
        "ci95": [round(float(lo), 5), round(float(hi), 5)],
        "sig_gt_0": bool(lo > 0.0),
        "sig_lt_0": bool(hi < 0.0),
        "excludes_zero": bool(lo > 0.0 or hi < 0.0),
    }


def _arm_item_metrics(diff_ab: np.ndarray, diff_ba: np.ndarray) -> dict[str, np.ndarray]:
    ab = np.asarray(diff_ab, dtype=np.float64)
    ba = np.asarray(diff_ba, dtype=np.float64)
    if ab.ndim == 1:
        ab = ab[None, :]
        ba = ba[None, :]
    oa_margin = 0.5 * (ab - ba)
    oa_hit = (oa_margin > 0.0).astype(np.float64)
    same_story = ((ab > 0.0) != (ba > 0.0)).astype(np.float64)
    pp_hit = 0.5 * ((ab > 0.0).astype(np.float64) + (ba < 0.0).astype(np.float64))
    pA = 0.5 * ((ab > 0.0).astype(np.float64) + (ba > 0.0).astype(np.float64))
    return {"oa_hit": oa_hit, "pp_hit": pp_hit, "pA": pA, "same_story": same_story}


def score_point1a_right_minus_wrong(
    npz_162_path: Path,
    npz_162c_path: Path,
    n_boot: int = 10000,
) -> dict:
    d162 = np.load(npz_162_path, allow_pickle=True)
    d162c = np.load(npz_162c_path, allow_pickle=True)
    assert np.array_equal(d162["test_idx"], d162c["test_idx"]), "test_idx mismatch between 162 and 162c NPZs"
    test_cats = np.array([str(x) for x in d162["test_cats"]])
    assert np.array_equal(test_cats, np.array([str(x) for x in d162c["test_cats"]])), "test_cats mismatch"

    arms = ("untouched", "gold", "teacher_fewshot")
    out = {
        "source_162_npz_name": npz_162_path.name,
        "source_162_npz_sha256": _sha256_file(npz_162_path),
        "source_162c_npz_name": npz_162c_path.name,
        "source_162c_npz_sha256": _sha256_file(npz_162c_path),
        "seeds": [int(s) for s in d162["seeds"]],
        "near_partition_policy_label": "solvable from the candidates alone",
        "arms": {},
    }
    for arm in arms:
        rm = _arm_item_metrics(d162[f"{arm}__arn_diff_ab"], d162[f"{arm}__arn_diff_ba"])
        wm = _arm_item_metrics(d162c[f"anchor_swap__{arm}_diff_ab"], d162c[f"anchor_swap__{arm}_diff_ba"])
        r_oa = rm["oa_hit"].mean(axis=0)
        w_oa = wm["oa_hit"].mean(axis=0)
        r_pp = rm["pp_hit"].mean(axis=0)
        w_pp = wm["pp_hit"].mean(axis=0)
        arm_out = {}
        for part in ("total",) + PARTITIONS:
            mask = np.ones(len(test_cats), dtype=bool) if part == "total" else (test_cats == part)
            rec = {
                "n": int(mask.sum()),
                "right_query_order_avg": round(float(r_oa[mask].mean()), 5),
                "wrong_query_order_avg": round(float(w_oa[mask].mean()), 5),
                "right_minus_wrong_order_avg": _paired_boot_diff_ci(
                    r_oa[mask], w_oa[mask], _det_seed(f"1850_1a|{arm}|{part}|oa"), n_boot=n_boot
                ),
                "right_query_per_prompt": round(float(r_pp[mask].mean()), 5),
                "wrong_query_per_prompt": round(float(w_pp[mask].mean()), 5),
                "right_minus_wrong_per_prompt": _paired_boot_diff_ci(
                    r_pp[mask], w_pp[mask], _det_seed(f"1850_1a|{arm}|{part}|pp"), n_boot=n_boot
                ),
                "right_query_pA": round(float(rm["pA"][:, mask].mean()), 5),
                "right_query_cd": round(float(rm["same_story"][:, mask].mean()), 5),
                "wrong_query_pA": round(float(wm["pA"][:, mask].mean()), 5),
                "wrong_query_cd": round(float(wm["same_story"][:, mask].mean()), 5),
            }
            if arm != "untouched" and part in NEAR_PARTITIONS:
                rec["partition_label"] = "solvable from the candidates alone"
            arm_out[part] = rec
        out["arms"][arm] = arm_out
    return out


def _count_sentences(text: str) -> int:
    segs = [s for s in re.split(r"[.!?]+", text.strip()) if re.search(r"[A-Za-z0-9]", s)]
    return max(1, len(segs))


def _eval_scalar_cue(
    fit_ana: np.ndarray,
    fit_dis: np.ndarray,
    fit_cats: np.ndarray,
    test_ana: np.ndarray,
    test_dis: np.ndarray,
    test_cats: np.ndarray,
    cue_name: str,
    n_boot: int = 10000,
) -> dict:
    # Fit direction strictly on the 268 fit items (global AND per-partition)
    fit_diff = fit_ana - fit_dis
    global_dir = "longer" if float((fit_diff > 0).mean() - (fit_diff < 0).mean()) >= 0.0 else "shorter"

    test_diff = test_ana - test_dis
    out = {
        "cue": cue_name,
        "fit_global_direction": global_dir,
        "fit_global_mean_diff_ana_minus_dis": round(float(fit_diff.mean()), 4),
        "fit_global_longer_share": round(float((fit_diff > 0).mean()), 5),
        "fit_global_shorter_share": round(float((fit_diff < 0).mean()), 5),
        "fit_global_tie_share": round(float((fit_diff == 0).mean()), 5),
        "by_partition_global_fit_dir": {},
        "by_partition_per_part_fit_dir": {},
    }

    for part in ("total",) + PARTITIONS:
        fm = np.ones(len(fit_cats), dtype=bool) if part == "total" else (fit_cats == part)
        tm = np.ones(len(test_cats), dtype=bool) if part == "total" else (test_cats == part)
        td = test_diff[tm]
        fd = fit_diff[fm]
        part_dir = "longer" if float((fd > 0).mean() - (fd < 0).mean()) >= 0.0 else "shorter"

        def _hits(arr: np.ndarray, direction: str) -> np.ndarray:
            if direction == "longer":
                return np.where(arr > 0, 1.0, np.where(arr < 0, 0.0, 0.5))
            return np.where(arr < 0, 1.0, np.where(arr > 0, 0.0, 0.5))

        h_glob = _hits(td, global_dir)
        h_part = _hits(td, part_dir)
        rec_g = _boot_mean_ci(h_glob, _det_seed(f"1850_2|{cue_name}|glob|{part}"), n_boot=n_boot)
        rec_g.update({
            "direction_used": global_dir,
            "analogy_longer_share": round(float((td > 0).mean()), 5),
            "analogy_shorter_share": round(float((td < 0).mean()), 5),
            "tie_share": round(float((td == 0).mean()), 5),
            "mean_diff_ana_minus_dis": round(float(td.mean()), 4),
        })
        out["by_partition_global_fit_dir"][part] = rec_g

        rec_p = _boot_mean_ci(h_part, _det_seed(f"1850_2|{cue_name}|part|{part}"), n_boot=n_boot)
        rec_p.update({
            "direction_used": part_dir,
            "fit_part_longer_share": round(float((fd > 0).mean()), 5),
            "fit_part_shorter_share": round(float((fd < 0).mean()), 5),
        })
        out["by_partition_per_part_fit_dir"][part] = rec_p
    return out


def _extract_ngrams(text: str, ngram_max: int) -> list[str]:
    toks = re.findall(r"[a-z0-9]+", text.lower())
    out = list(toks)
    if ngram_max >= 2:
        out.extend(f"{toks[i]} {toks[i+1]}" for i in range(len(toks) - 1))
    return out


def _fit_bow_vectorizer(corpus: list[str], ngram_max: int, min_df: int, use_tfidf: bool) -> dict:
    df: dict[str, int] = {}
    for doc in corpus:
        for ng in set(_extract_ngrams(doc, ngram_max)):
            df[ng] = df.get(ng, 0) + 1
    vocab = {ng: idx for idx, ng in enumerate(sorted(k for k, v in df.items() if v >= min_df))}
    n_docs = len(corpus)
    if use_tfidf:
        idf = np.array([np.log((1.0 + n_docs) / (1.0 + df[ng])) + 1.0 for ng in sorted(vocab, key=vocab.get)], dtype=np.float64)
    else:
        idf = np.ones(len(vocab), dtype=np.float64)
    return {"vocab": vocab, "idf": idf, "ngram_max": ngram_max, "use_tfidf": use_tfidf}


def _transform_bow(docs: list[str], vec: dict) -> np.ndarray:
    vocab = vec["vocab"]
    X = np.zeros((len(docs), len(vocab)), dtype=np.float64)
    for i, doc in enumerate(docs):
        for ng in _extract_ngrams(doc, vec["ngram_max"]):
            j = vocab.get(ng)
            if j is not None:
                X[i, j] += 1.0
    if vec["use_tfidf"]:
        X *= vec["idf"][None, :]
        norms = np.linalg.norm(X, axis=1, keepdims=True)
        X = np.divide(X, np.where(norms > 0.0, norms, 1.0))
    return X


def _fit_exact_l2_logreg_pairwise(D_pos: np.ndarray, C: float) -> np.ndarray:
    """Exact global optimum of symmetric pairwise L2 logistic regression:
      min_w  2 * sum_i log(1 + exp(-D_pos[i] . w)) + (1 / (2*C)) ||w||_2^2
    Solved in the N-dimensional dual via Representer Theorem w = D_pos.T @ alpha
    (exact optimality condition: alpha = 2*C * (1 - sigmoid(G @ alpha)), G = D_pos @ D_pos.T)."""
    n = D_pos.shape[0]
    G = D_pos @ D_pos.T  # [n, n]
    alpha = np.zeros(n, dtype=np.float64)
    I_n = np.eye(n, dtype=np.float64)
    for _ in range(50):
        f = G @ alpha
        # numerically stable sigmoid
        p = np.where(f >= 0.0, 1.0 / (1.0 + np.exp(-f)), np.exp(f) / (1.0 + np.exp(f)))
        r = alpha - 2.0 * C * (1.0 - p)
        if float(np.max(np.abs(r))) < 1e-11:
            break
        J = I_n + (2.0 * C * p * (1.0 - p))[:, None] * G
        step = np.linalg.solve(J, r)
        # Backtracking line search on ||r||^2 for guaranteed global convergence
        r_norm2 = float(np.dot(r, r))
        lam = 1.0
        while lam > 1e-6:
            a_new = alpha - lam * step
            f_new = G @ a_new
            p_new = np.where(f_new >= 0.0, 1.0 / (1.0 + np.exp(-f_new)), np.exp(f_new) / (1.0 + np.exp(f_new)))
            r_new = a_new - 2.0 * C * (1.0 - p_new)
            if float(np.dot(r_new, r_new)) < r_norm2:
                alpha = a_new
                break
            lam *= 0.5
        else:
            alpha = alpha - lam * step
    w = D_pos.T @ alpha
    # Verify exact primal first-order optimality: grad_w = -2 * D_pos.T @ (1 - sigmoid(D_pos @ w)) + w / C == 0
    f_chk = D_pos @ w
    p_chk = np.where(f_chk >= 0.0, 1.0 / (1.0 + np.exp(-f_chk)), np.exp(f_chk) / (1.0 + np.exp(f_chk)))
    grad_w = -2.0 * (D_pos.T @ (1.0 - p_chk)) + (w / C)
    assert float(np.max(np.abs(grad_w))) < 1e-7, f"Pairwise L2 logreg did not converge: max|grad|={np.max(np.abs(grad_w))}"
    return w


def _fit_exact_l2_logreg_binary(X: np.ndarray, y: np.ndarray, C: float) -> tuple[np.ndarray, float]:
    """Exact L2 logistic regression with unpenalized intercept (y in {0, 1}) solved via Representer
    Theorem w = X.T @ alpha (alpha_i = C * (y_i - p_i)) + scalar intercept b."""
    n = X.shape[0]
    y_f = y.astype(np.float64)
    G = X @ X.T
    z = np.zeros(n + 1, dtype=np.float64)  # [alpha (n), b (1)]
    I_n = np.eye(n, dtype=np.float64)
    for _ in range(60):
        alpha, b = z[:n], z[n]
        f = G @ alpha + b
        p = np.where(f >= 0.0, 1.0 / (1.0 + np.exp(-f)), np.exp(f) / (1.0 + np.exp(f)))
        r_a = alpha - C * (y_f - p)
        r_b = float(np.sum(p - y_f))
        r = np.concatenate([r_a, [r_b]])
        if float(np.max(np.abs(r))) < 1e-10:
            break
        w_diag = p * (1.0 - p)
        J = np.zeros((n + 1, n + 1), dtype=np.float64)
        J[:n, :n] = I_n + (C * w_diag)[:, None] * G
        J[:n, n] = C * w_diag
        J[n, :n] = w_diag @ G
        J[n, n] = float(np.sum(w_diag)) + 1e-12
        step = np.linalg.solve(J, r)
        r_norm2 = float(np.dot(r, r))
        lam = 1.0
        while lam > 1e-6:
            z_new = z - lam * step
            f_n = G @ z_new[:n] + z_new[n]
            p_n = np.where(f_n >= 0.0, 1.0 / (1.0 + np.exp(-f_n)), np.exp(f_n) / (1.0 + np.exp(f_n)))
            r_n = np.concatenate([z_new[:n] - C * (y_f - p_n), [float(np.sum(p_n - y_f))]])
            if float(np.dot(r_n, r_n)) < r_norm2:
                z = z_new
                break
            lam *= 0.5
        else:
            z = z - lam * step
    w = X.T @ z[:n]
    b = float(z[n])
    return w, b


def _eval_bow_classifiers(
    fit_rows: list[dict],
    test_rows: list[dict],
    test_cats: np.ndarray,
    n_boot: int = 10000,
) -> dict:
    fit_ana = [r["analogy"] for r in fit_rows]
    fit_dis = [r["distractor"] for r in fit_rows]
    test_ana = [r["analogy"] for r in test_rows]
    test_dis = [r["distractor"] for r in test_rows]
    fit_corpus = fit_ana + fit_dis

    results = {}
    specs = [
        ("tfidf_word_1_2_pairwise_C1", 2, True, 1.0, "pairwise"),
        ("tfidf_word_1_1_pairwise_C1", 1, True, 1.0, "pairwise"),
        ("count_word_1_1_pairwise_C1", 1, False, 1.0, "pairwise"),
        ("tfidf_word_1_2_pairwise_cvC", 2, True, None, "pairwise"),
        ("tfidf_word_1_2_single_cand_C1", 2, True, 1.0, "single"),
    ]

    for name, ng_max, use_tfidf, c_val, mode in specs:
        vec = _fit_bow_vectorizer(fit_corpus, ngram_max=ng_max, min_df=2, use_tfidf=use_tfidf)
        X_fa = _transform_bow(fit_ana, vec)
        X_fd = _transform_bow(fit_dis, vec)
        X_ta = _transform_bow(test_ana, vec)
        X_td = _transform_bow(test_dis, vec)

        if mode == "pairwise":
            D_pos = X_fa - X_fd
            if c_val is None:
                # Deterministic 5-fold stratified-by-partition CV strictly inside the 268 fit items
                rng = np.random.default_rng(162026)
                fit_cats_arr = np.array([r["category"] for r in fit_rows])
                folds = [[] for _ in range(5)]
                for p in PARTITIONS:
                    idxs = np.where(fit_cats_arr == p)[0]
                    rng.shuffle(idxs)
                    for k, ix in enumerate(idxs):
                        folds[k % 5].append(int(ix))
                best_c, best_cv = 1.0, -1.0
                for cand_c in (0.1, 0.3, 1.0, 3.0, 10.0):
                    fold_accs = []
                    for f_idx in range(5):
                        va_i = np.array(folds[f_idx], dtype=np.int32)
                        tr_i = np.array([x for j in range(5) if j != f_idx for x in folds[j]], dtype=np.int32)
                        w_cv = _fit_exact_l2_logreg_pairwise(D_pos[tr_i], C=cand_c)
                        sc = D_pos[va_i] @ w_cv
                        fold_accs.append(float(np.where(sc > 0, 1.0, np.where(sc < 0, 0.0, 0.5)).mean()))
                    m_cv = float(np.mean(fold_accs))
                    if m_cv > best_cv:
                        best_cv, best_c = m_cv, cand_c
                chosen_c = best_c
                cv_acc = round(best_cv, 5)
            else:
                chosen_c = float(c_val)
                cv_acc = None
            w = _fit_exact_l2_logreg_pairwise(D_pos, C=chosen_c)
            test_scores = (X_ta - X_td) @ w
            fit_scores = D_pos @ w
        else:
            X_tr = np.vstack([X_fa, X_fd])
            y_tr = np.concatenate([np.ones(len(fit_rows), dtype=np.int32), np.zeros(len(fit_rows), dtype=np.int32)])
            chosen_c = float(c_val)
            cv_acc = None
            w, _b = _fit_exact_l2_logreg_binary(X_tr, y_tr, C=chosen_c)
            test_scores = (X_ta - X_td) @ w
            fit_scores = (X_fa - X_fd) @ w

        test_hits = np.where(test_scores > 0, 1.0, np.where(test_scores < 0, 0.0, 0.5))
        fit_hits = np.where(fit_scores > 0, 1.0, np.where(fit_scores < 0, 0.0, 0.5))
        by_part = {}
        for part in ("total",) + PARTITIONS:
            tm = np.ones(len(test_cats), dtype=bool) if part == "total" else (test_cats == part)
            rec = _boot_mean_ci(test_hits[tm], _det_seed(f"1850_2|{name}|{part}"), n_boot=n_boot)
            rec["tie_share"] = round(float((test_scores[tm] == 0).mean()), 5)
            by_part[part] = rec
        results[name] = {
            "mode": mode,
            "C_used": chosen_c,
            "fit_cv5_acc": cv_acc,
            "vocab_size": int(len(vec["vocab"])),
            "fit_268_train_acc": round(float(fit_hits.mean()), 5),
            "by_partition": by_part,
        }
    return results


def score_point2_candidate_cues(
    arn_csv: Path,
    tokenizer_id: str | None = "Qwen/Qwen3-0.6B-Base",
    n_boot: int = 10000,
) -> dict:
    rows = _load_arn_rows_csv(arn_csv)
    fit_idx, test_idx, split_sha = build_strict_3story_disjoint_arn_split(rows)
    fit_rows = [rows[int(i)] for i in fit_idx]
    test_rows = [rows[int(i)] for i in test_idx]
    fit_cats = np.array([r["category"] for r in fit_rows])
    test_cats = np.array([r["category"] for r in test_rows])

    # 1. Character length
    f_ch_a = np.array([len(r["analogy"]) for r in fit_rows], dtype=np.float64)
    f_ch_d = np.array([len(r["distractor"]) for r in fit_rows], dtype=np.float64)
    t_ch_a = np.array([len(r["analogy"]) for r in test_rows], dtype=np.float64)
    t_ch_d = np.array([len(r["distractor"]) for r in test_rows], dtype=np.float64)
    cue_char = _eval_scalar_cue(f_ch_a, f_ch_d, fit_cats, t_ch_a, t_ch_d, test_cats, "char_length", n_boot=n_boot)

    # 2. Token count (exact Qwen3 tokenizer if available, plus whitespace word count)
    f_wd_a = np.array([len(r["analogy"].split()) for r in fit_rows], dtype=np.float64)
    f_wd_d = np.array([len(r["distractor"].split()) for r in fit_rows], dtype=np.float64)
    t_wd_a = np.array([len(r["analogy"].split()) for r in test_rows], dtype=np.float64)
    t_wd_d = np.array([len(r["distractor"].split()) for r in test_rows], dtype=np.float64)
    cue_word = _eval_scalar_cue(f_wd_a, f_wd_d, fit_cats, t_wd_a, t_wd_d, test_cats, "whitespace_word_count", n_boot=n_boot)

    cue_tok = None
    tok_used = None
    if tokenizer_id:
        try:
            from transformers import AutoTokenizer
            tok = AutoTokenizer.from_pretrained(tokenizer_id, local_files_only=True)
            f_tk_a = np.array([len(tok.encode(r["analogy"], add_special_tokens=False)) for r in fit_rows], dtype=np.float64)
            f_tk_d = np.array([len(tok.encode(r["distractor"], add_special_tokens=False)) for r in fit_rows], dtype=np.float64)
            t_tk_a = np.array([len(tok.encode(r["analogy"], add_special_tokens=False)) for r in test_rows], dtype=np.float64)
            t_tk_d = np.array([len(tok.encode(r["distractor"], add_special_tokens=False)) for r in test_rows], dtype=np.float64)
            cue_tok = _eval_scalar_cue(f_tk_a, f_tk_d, fit_cats, t_tk_a, t_tk_d, test_cats, f"token_count_{tokenizer_id}", n_boot=n_boot)
            tok_used = tokenizer_id
        except Exception as e:
            cue_tok = {"error_class": type(e).__name__, "note": "local tokenizer unavailable; see whitespace_word_count"}

    # 3. Sentence count
    f_sn_a = np.array([_count_sentences(r["analogy"]) for r in fit_rows], dtype=np.float64)
    f_sn_d = np.array([_count_sentences(r["distractor"]) for r in fit_rows], dtype=np.float64)
    t_sn_a = np.array([_count_sentences(r["analogy"]) for r in test_rows], dtype=np.float64)
    t_sn_d = np.array([_count_sentences(r["distractor"]) for r in test_rows], dtype=np.float64)
    cue_sent = _eval_scalar_cue(f_sn_a, f_sn_d, fit_cats, t_sn_a, t_sn_d, test_cats, "sentence_count", n_boot=n_boot)

    # 4. Bag-of-words candidate-pair classifier (query hidden)
    bow_res = _eval_bow_classifiers(fit_rows, test_rows, test_cats, n_boot=n_boot)

    return {
        "split_sha256": split_sha,
        "n_fit": int(len(fit_rows)),
        "n_test": int(len(test_rows)),
        "tokenizer_used_for_token_count": tok_used,
        "zero_arn_text_or_vocab_stored": True,
        "char_length": cue_char,
        "token_count": cue_tok,
        "whitespace_word_count": cue_word,
        "sentence_count": cue_sent,
        "bag_of_words_query_hidden": bow_res,
    }


def _run_self_test() -> None:
    # 1. Verify paired right-minus-wrong bootstrap
    r = np.array([1.0] * 30 + [0.0] * 10)
    w = np.array([1.0] * 20 + [0.0] * 20)
    d = _paired_boot_diff_ci(r, w, seed=1, n_boot=500)
    assert abs(d["obs"] - 0.25) < 1e-5 and d["sig_gt_0"] is True

    # 2. Verify scalar cue fit direction + tie=0.5
    fa = np.array([10.0, 12.0, 14.0, 8.0])
    fd = np.array([5.0, 6.0, 7.0, 8.0])
    fc = np.array(["far_vs_far", "far_vs_near", "near_vs_far", "near_vs_near"])
    ta = np.array([10.0, 5.0, 8.0, 9.0])
    td = np.array([5.0, 10.0, 8.0, 4.0])
    sc = _eval_scalar_cue(fa, fd, fc, ta, td, fc, "test_cue", n_boot=300)
    assert sc["fit_global_direction"] == "longer"
    # hits on test: [1.0, 0.0, 0.5, 1.0] -> mean 0.625
    assert abs(sc["by_partition_global_fit_dir"]["total"]["acc"] - 0.625) < 1e-5

    # 3. Verify sentence counter & exact pairwise L2 logreg solver
    assert _count_sentences("One. Two! Three?") == 3
    assert _count_sentences("No punctuation") == 1
    rng = np.random.default_rng(77)
    D_syn = rng.normal(size=(20, 15))
    w_syn = _fit_exact_l2_logreg_pairwise(D_syn, C=1.0)
    assert w_syn.shape == (15,)
    print("ITEM162_QUERYSWAP_AND_CANDIDATE_CUES_CPU_SELF_TEST_OK")


def main() -> None:
    ap = argparse.ArgumentParser(description="Item 162 Point 1a (right-minus-wrong) & Point 2 (candidate-only cues)")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--arn-csv", type=Path, default=None)
    ap.add_argument("--npz-162", type=Path, default=None)
    ap.add_argument("--npz-162c", type=Path, default=None)
    ap.add_argument("--tokenizer-id", type=str, default="Qwen/Qwen3-0.6B-Base")
    ap.add_argument("--out-json", type=Path, default=None)
    ap.add_argument("--n-boot", type=int, default=10000)
    args = ap.parse_args()

    if args.self_test:
        _run_self_test()
        return

    t0 = time.time()
    assert args.arn_csv and args.arn_csv.exists(), f"Missing --arn-csv: {args.arn_csv}"
    assert args.npz_162 and args.npz_162.exists(), f"Missing --npz-162: {args.npz_162}"
    assert args.npz_162c and args.npz_162c.exists(), f"Missing --npz-162c: {args.npz_162c}"

    p1a = score_point1a_right_minus_wrong(args.npz_162, args.npz_162c, n_boot=args.n_boot)
    p2 = score_point2_candidate_cues(args.arn_csv, tokenizer_id=args.tokenizer_id, n_boot=args.n_boot)

    rep = {
        "status": "COMPLETE",
        "exploratory_only": True,
        "item": (
            "Item 162 Query-Swap Right-Minus-Wrong & Candidate-Only Cue Audit "
            "(Referee Note 2026-12-01 18:50 PT Points 1a & 2 — CPU-only, NO training)"
        ),
        "zero_arn_text_stored": True,
        "arn_csv_sha256": _sha256_file(args.arn_csv),
        "point1a_right_minus_wrong_qwen06b": p1a,
        "point2_candidate_only_cues_596": p2,
        "script_sha256": _sha256_file(Path(__file__).resolve()),
        "elapsed_sec": round(time.time() - t0, 3),
    }

    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
        print(f"[ITEM162_1850_CPU] WROTE {args.out_json} sha256={_sha256_file(args.out_json)[:12]}")

    print("\n=== POINT 1a: right_query - wrong_query (order_avg, 95% CI) ===")
    for arm in ("untouched", "gold", "teacher_fewshot"):
        print(f"  [{arm}]")
        for part in ("total",) + PARTITIONS:
            r = p1a["arms"][arm][part]
            d = r["right_minus_wrong_order_avg"]
            lbl = f" ({r['partition_label']})" if "partition_label" in r else ""
            print(
                f"    {part:12s}: right={r['right_query_order_avg']:.5f} wrong={r['wrong_query_order_avg']:.5f} "
                f"diff={d['obs']:+.5f} {d['ci95']} sig>0={d['sig_gt_0']}{lbl}"
            )

    print("\n=== POINT 2: CANDIDATE-ONLY CUES ON 596 TEST ITEMS (QUERY HIDDEN) ===")
    for cname in ("char_length", "token_count", "whitespace_word_count", "sentence_count"):
        c = p2[cname]
        if not isinstance(c, dict) or "by_partition_global_fit_dir" not in c:
            print(f"  [{cname}]: {c}")
            continue
        print(f"  [{cname}] fit_dir={c['fit_global_direction']}")
        for part in ("total",) + PARTITIONS:
            g = c["by_partition_global_fit_dir"][part]
            print(
                f"    {part:12s}: acc={g['acc']:.5f} {g['ci95']} (longer={g['analogy_longer_share']:.3f} "
                f"shorter={g['analogy_shorter_share']:.3f} tie={g['tie_share']:.3f} d_mean={g['mean_diff_ana_minus_dis']:+.2f})"
            )
    for bname, b in p2["bag_of_words_query_hidden"].items():
        print(f"  [BoW:{bname}] C={b['C_used']} vocab={b['vocab_size']} fit_acc={b['fit_268_train_acc']:.4f}")
        for part in ("total",) + PARTITIONS:
            g = b["by_partition"][part]
            print(f"    {part:12s}: acc={g['acc']:.5f} {g['ci95']}")


if __name__ == "__main__":
    main()
