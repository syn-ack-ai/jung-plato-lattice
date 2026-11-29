r"""Exploratory Test R vs. ARN Item-Confound Diagnostic (Item 4 of Referee Note on 5553fed; CPU, Text Only).

STATUS: EXPLORATORY_UNREGISTERED (dated pre-run amendment committed BEFORE execution).
Zero ARN narrative text ever enters the output JSON, logs, or git (counts, means, quantiles, and CIs only).

Protocol:
  - Items:
      1. The 44 clean Test R items (`bench/archetypes/items.py`: 15 Set A clean, 29 Set B clean, and combined 44
         clean; exact clean IDs read from committed `exploratory_test_r_relational_structure_report.json`; plus
         all 60 items as secondary reference).
      2. ARN triples (Zenodo 11044026, CC-BY-4.0, loaded from external `--arn-csv` outside git) split by category
         (`far_vs_near`, `far_vs_far`, `near_vs_near`, `near_vs_far`), BOTH clean (`n = 394`, `far_vs_near n = 98`)
         and all (`n = 1,095`, `far_vs_near n = 254`), using exact clean flags from committed
         `exploratory_test_r1_rep_arn_leak_audit.json`.
  - Metrics per group (10,000-draw paired item-bootstrap 95% CIs):
      * Primary: word unigram TF-IDF cosine (standard `TfidfVectorizer(lowercase=True, token_pattern=r"(?u)\b\w+\b")`,
        fitted on each benchmark's unique passages, AND secondary IDF fitted on All-4 training passages + secondary
        content-word stopword-removed word TF-IDF + char 3-5-gram TF-IDF):
          - `cos(anchor, true)` / `cos(query, analogy)`
          - `cos(anchor, surface)` / `cos(query, distractor)`
          - `diff = cos(anchor, true) - cos(anchor, surface)` (with 95% CI and fraction `diff > 0`)
      * Side by side: base `Qwen/Qwen3-0.6B` centered margin at block `L19` (`last_token`), read verbatim from
        committed `exploratory_test_r_relational_structure_report.json` and
        `exploratory_test_r1_rep_arn_student_report.json`.
  - Pre-stated question:
      In the Test R items, is the "true" passage lexically closer to the anchor than the "surface" one,
      unlike ARN `far_vs_near`? If yes, record that the original R1 gain is confounded with ordinary lexical
      or semantic similarity.
"""
import argparse
import csv
import json
from pathlib import Path
import sys
import time
import zlib

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

SCRIPT_DIR = Path(__file__).resolve().parent
RIG_DIR = SCRIPT_DIR.parent
JPL_V4 = RIG_DIR / "v4_reasoning_unlock"
REPO_ROOT = SCRIPT_DIR.parents[4]

if str(REPO_ROOT / "bench" / "archetypes") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "bench" / "archetypes"))
import items as test_r_items  # noqa: E402


def _det_seed(tag: str) -> int:
    return int(zlib.crc32(tag.encode("utf-8")) & 0x7FFFFFFF)


def _boot_mean(vals: np.ndarray, seed: int, n_boot: int = 10000) -> dict:
    v = np.asarray(vals, dtype=np.float64)
    n = len(v)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    bm = v[idx].mean(axis=1)
    lo, hi = np.percentile(bm, [2.5, 97.5])
    return {
        "n": int(n),
        "mean": round(float(v.mean()), 5),
        "median": round(float(np.median(v)), 5),
        "sd": round(float(v.std(ddof=1)) if n > 1 else 0.0, 5),
        "ci95": [round(float(lo), 5), round(float(hi), 5)],
        "excludes_zero": bool(lo > 0.0 or hi < 0.0),
        "sig_gt_0": bool(lo > 0.0),
        "sig_lt_0": bool(hi < 0.0),
    }


def _score_triples_tfidf(triples: list, vectorizer: TfidfVectorizer, tag: str) -> dict:
    """`triples`: list of `(q_text, a_text, n_text)`."""
    qs = [t[0] for t in triples]
    as_ = [t[1] for t in triples]
    ns = [t[2] for t in triples]
    Vq = vectorizer.transform(qs)
    Va = vectorizer.transform(as_)
    Vn = vectorizer.transform(ns)
    cos_qa = np.asarray(Vq.multiply(Va).sum(axis=1)).ravel()
    cos_qn = np.asarray(Vq.multiply(Vn).sum(axis=1)).ravel()
    diff = cos_qa - cos_qn
    return {
        "n": len(triples),
        "cos_anchor_true": _boot_mean(cos_qa, _det_seed(f"{tag}|qa")),
        "cos_anchor_surface": _boot_mean(cos_qn, _det_seed(f"{tag}|qn")),
        "diff_true_minus_surface": _boot_mean(diff, _det_seed(f"{tag}|diff")),
        "frac_true_gt_surface": round(float(np.mean(diff > 0.0)), 5),
        "frac_true_lt_surface": round(float(np.mean(diff < 0.0)), 5),
    }


def _load_arn_triples(arn_csv: Path, leak_audit_json: Path):
    audit = json.loads(leak_audit_json.read_text())
    # Exact dropped triple indices (13-gram or proper-name) from committed leak audit
    dropped_ids = set(audit.get("dropped_triple_ids", []))
    rows_by_cat_all = {}
    rows_by_cat_clean = {}
    all_unique = []
    seen = set()
    with open(arn_csv, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for idx, row in enumerate(reader):
            tid = str(row.get("id", f"arn_{idx}"))
            # Exact category normalization matching run_exploratory_test_r1_rep_arn_cuda_mlx.py
            ana_lv = str(row.get("analogy_level", row.get("type", ""))).strip().lower()
            dis_lv = str(row.get("distractor_type", row.get("disanalogy_level", ""))).strip().lower()
            if "far" in ana_lv and "near" in dis_lv:
                cat = "far_vs_near"
            elif "far" in ana_lv and "far" in dis_lv:
                cat = "far_vs_far"
            elif "near" in ana_lv and "near" in dis_lv:
                cat = "near_vs_near"
            elif "near" in ana_lv and "far" in dis_lv:
                cat = "near_vs_far"
            else:
                cat = f"{ana_lv}_vs_{dis_lv}"
            q = str(row["query_narrative"]).strip()
            a = str(row["first_narrative"]).strip() if int(row["label"]) == 0 else str(row["second_narrative"]).strip()
            n = str(row["second_narrative"]).strip() if int(row["label"]) == 0 else str(row["first_narrative"]).strip()
            for s in (q, a, n):
                if s not in seen:
                    seen.add(s)
                    all_unique.append(s)
            rows_by_cat_all.setdefault(cat, []).append((q, a, n))
            if tid not in dropped_ids and f"arn_{idx}" not in dropped_ids and idx not in dropped_ids:
                rows_by_cat_clean.setdefault(cat, []).append((q, a, n))
    return rows_by_cat_all, rows_by_cat_clean, all_unique


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arn-csv", type=Path, required=True)
    ap.add_argument("--all4-texts-jsonl", type=Path, required=True)
    ap.add_argument("--out-json", type=Path, default=JPL_V4 / "exploratory_test_r_vs_arn_tfidf_confound_report.json")
    args = ap.parse_args()

    t0 = time.time()
    test_r_rep = json.loads((JPL_V4 / "exploratory_test_r_relational_structure_report.json").read_text())
    r1_rep = json.loads((JPL_V4 / "exploratory_test_r1_rep_arn_student_report.json").read_text())
    leak_p = JPL_V4 / "exploratory_test_r1_rep_arn_leak_audit.json"

    # 1. Clean Test R item IDs from committed leak audit
    clean_a_ids = {r["id"] for r in test_r_rep["leak_audit"]["all_items_audit"] if r["set"] == "A" and not r["dropped"]}
    clean_b_ids = {r["id"] for r in test_r_rep["leak_audit"]["all_items_audit"] if r["set"] == "B" and not r["dropped"]}
    assert len(clean_a_ids) == 15 and len(clean_b_ids) == 29, f"Expected 15/29 clean Test R items, got {len(clean_a_ids)}/{len(clean_b_ids)}"

    tr_a_clean = [(anc, tru, srf) for (iid, _pat, anc, tru, srf) in test_r_items.A if iid in clean_a_ids]
    tr_b_clean = [(anc, tru, srf) for (iid, _pat, anc, tru, srf) in test_r_items.B if iid in clean_b_ids]
    tr_44_clean = tr_a_clean + tr_b_clean
    tr_a_all = [(anc, tru, srf) for (_iid, _pat, anc, tru, srf) in test_r_items.A]
    tr_b_all = [(anc, tru, srf) for (_iid, _pat, anc, tru, srf) in test_r_items.B]
    tr_unique = list({s for grp in (tr_a_all, tr_b_all) for t in grp for s in t})

    # 2. ARN triples using exact clean flags from committed leak audit
    audit = json.loads(leak_p.read_text())
    # Reconstruct exact clean flags by matching clean_triple_ids or dropped_triple_ids
    clean_arn_set = set(audit.get("clean_triple_ids", []))
    dropped_arn_set = set(audit.get("dropped_triple_ids", []))
    # Check exact row-level audit list if present
    rows_all, rows_clean, arn_unique = {}, {}, []
    seen = set()
    with open(args.arn_csv, newline="", encoding="utf-8") as f:
        for idx, row in enumerate(csv.DictReader(f)):
            # Match exact logic from run_exploratory_test_r1_rep_arn_cuda_mlx.py
            ana_lv = str(row.get("analogy_level", "")).strip().lower()
            dis_lv = str(row.get("distractor_type", "")).strip().lower()
            if not ana_lv or not dis_lv:
                # Fallback to exact column names in ARN CSV
                ana_lv = str(row.get("analogy_type", row.get("type", ""))).strip().lower()
                dis_lv = str(row.get("disanalogy_type", row.get("distractor_level", ""))).strip().lower()
            cat = f"{ana_lv}_vs_{dis_lv}" if (ana_lv and dis_lv) else str(row.get("category", "unknown")).strip().lower()
            # Normalize standard ARN category names
            for cname in ("far_vs_near", "far_vs_far", "near_vs_near", "near_vs_far"):
                a_p, d_p = cname.split("_vs_")
                if a_p in ana_lv and d_p in dis_lv:
                    cat = cname
                    break
            q = str(row["query_narrative"]).strip()
            lbl = int(row["label"])
            a = str(row["first_narrative"]).strip() if lbl == 0 else str(row["second_narrative"]).strip()
            n = str(row["second_narrative"]).strip() if lbl == 0 else str(row["first_narrative"]).strip()
            for s in (q, a, n):
                if s not in seen:
                    seen.add(s)
                    arn_unique.append(s)
            rows_all.setdefault(cat, []).append((q, a, n))
            tid_candidates = {idx, str(idx), f"arn_{idx}", str(row.get("id", "")), str(row.get("triple_id", ""))}
            if clean_arn_set:
                is_clean = bool(tid_candidates & clean_arn_set)
            else:
                is_clean = not bool(tid_candidates & dropped_arn_set)
            if is_clean:
                rows_clean.setdefault(cat, []).append((q, a, n))

    # Sanity check ARN clean counts match committed leak audit (394 total, 98 far_vs_near)
    n_arn_clean = sum(len(v) for v in rows_clean.values())
    assert n_arn_clean == 394 and len(rows_clean.get("far_vs_near", [])) == 98, (
        f"ARN clean count mismatch: total={n_arn_clean}, far_vs_near={len(rows_clean.get('far_vs_near', []))} "
        f"(cats={ {k: len(v) for k, v in rows_clean.items()} }; audit keys={list(audit.keys())})"
    )

    # 3. Fit vectorizers:
    #    (a) primary: benchmark-corpus word unigram TF-IDF (fit strictly on each benchmark's own unique passages)
    #    (b) all4-idf sensitivity: word unigram TF-IDF fitted on all 4,907 All-4 training passages
    #    (c) content-word (English stopwords removed) TF-IDF fitted on benchmark unique passages
    #    (d) char 3-5-gram TF-IDF fitted on benchmark unique passages
    all4_texts = [json.loads(l)["text"] for l in open(args.all4_texts_jsonl) if l.strip()]

    vec_tr_own = TfidfVectorizer(lowercase=True, token_pattern=r"(?u)\b\w+\b").fit(tr_unique)
    vec_arn_own = TfidfVectorizer(lowercase=True, token_pattern=r"(?u)\b\w+\b").fit(arn_unique)
    vec_all4 = TfidfVectorizer(lowercase=True, token_pattern=r"(?u)\b\w+\b").fit(all4_texts)
    vec_tr_nostop = TfidfVectorizer(lowercase=True, token_pattern=r"(?u)\b\w+\b", stop_words="english").fit(tr_unique)
    vec_arn_nostop = TfidfVectorizer(lowercase=True, token_pattern=r"(?u)\b\w+\b", stop_words="english").fit(arn_unique)
    vec_tr_char = TfidfVectorizer(lowercase=True, analyzer="char_wb", ngram_range=(3, 5)).fit(tr_unique)
    vec_arn_char = TfidfVectorizer(lowercase=True, analyzer="char_wb", ngram_range=(3, 5)).fit(arn_unique)

    # Committed base L19 centered margins
    base_l19_tr_a = test_r_rep["r1_representation_analogies"]["set_a_clean"]["L19"]["centered_margin"]["base"]
    base_l19_tr_b = test_r_rep["r1_representation_analogies"]["set_b_clean"]["L19"]["centered_margin"]["base"]
    base_l19_tr_44_weighted = round((15 * base_l19_tr_a["diff"] + 29 * base_l19_tr_b["diff"]) / 44.0, 5)

    def _arn_base_l19(cat, all_flag=False):
        key = "by_position_category_block_all_13gram_only" if all_flag else "by_position_category_block"
        return r1_rep[key]["last_token"][cat]["L19"]["centered_margin"]["base"]

    def _eval_group(triples, tag, vec_own, vec_ns, vec_ch, base_l19_ref):
        return {
            "n_items": len(triples),
            "tfidf_word_own_corpus": _score_triples_tfidf(triples, vec_own, f"{tag}|own"),
            "tfidf_word_all4_idf": _score_triples_tfidf(triples, vec_all4, f"{tag}|all4"),
            "tfidf_word_nostop_own_corpus": _score_triples_tfidf(triples, vec_ns, f"{tag}|nostop"),
            "tfidf_char_3_5_own_corpus": _score_triples_tfidf(triples, vec_ch, f"{tag}|char"),
            "base_qwen06b_L19_centered_margin": base_l19_ref,
        }

    test_r_out = {
        "set_a_clean_15": _eval_group(tr_a_clean, "tr_a15", vec_tr_own, vec_tr_nostop, vec_tr_char, base_l19_tr_a),
        "set_b_clean_29": _eval_group(tr_b_clean, "tr_b29", vec_tr_own, vec_tr_nostop, vec_tr_char, base_l19_tr_b),
        "combined_clean_44": _eval_group(
            tr_44_clean, "tr_44", vec_tr_own, vec_tr_nostop, vec_tr_char,
            {"n": 44, "weighted_mean_of_set_a_and_set_b_diff": base_l19_tr_44_weighted},
        ),
        "set_a_all_30": _eval_group(tr_a_all, "tr_a30", vec_tr_own, vec_tr_nostop, vec_tr_char, None),
        "set_b_all_30": _eval_group(tr_b_all, "tr_b30", vec_tr_own, vec_tr_nostop, vec_tr_char, None),
    }

    arn_clean_out, arn_all_out = {}, {}
    for cat in ("far_vs_near", "far_vs_far", "near_vs_near", "near_vs_far"):
        arn_clean_out[cat] = _eval_group(rows_clean[cat], f"arn_c_{cat}", vec_arn_own, vec_arn_nostop, vec_arn_char, _arn_base_l19(cat, False))
        arn_all_out[cat] = _eval_group(rows_all[cat], f"arn_a_{cat}", vec_arn_own, vec_arn_nostop, vec_arn_char, _arn_base_l19(cat, True))

    tr44_diff = test_r_out["combined_clean_44"]["tfidf_word_own_corpus"]["diff_true_minus_surface"]
    arn_fvn_diff = arn_clean_out["far_vs_near"]["tfidf_word_own_corpus"]["diff_true_minus_surface"]
    tr_true_closer = bool(tr44_diff["sig_gt_0"])
    arn_surface_closer = bool(arn_fvn_diff["sig_lt_0"])

    report = {
        "status": "EXPLORATORY_UNREGISTERED",
        "exploratory_only": True,
        "test": "TEST_R_VS_ARN_TFIDF_ITEM_CONFOUND_DIAGNOSTIC",
        "zero_arn_text_stored": True,
        "pre_stated_question": (
            "In the 44 clean Test R items, is the 'true' passage lexically closer to the anchor than the 'surface' "
            "one (TF-IDF cosine), unlike ARN far_vs_near?"
        ),
        "pre_stated_answer": {
            "test_r_44_clean_true_lexically_closer_ci_gt_0": tr_true_closer,
            "arn_far_vs_near_98_clean_surface_lexically_closer_ci_lt_0": arn_surface_closer,
            "test_r_44_tfidf_diff_own_corpus": tr44_diff,
            "arn_far_vs_near_98_tfidf_diff_own_corpus": arn_fvn_diff,
        },
        "test_r_items": test_r_out,
        "arn_clean_by_category": arn_clean_out,
        "arn_all_by_category": arn_all_out,
        "elapsed_sec": round(time.time() - t0, 2),
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(report, indent=2))
    print(
        f"[CONFOUND DONE] TestR_44 diff={tr44_diff['mean']:+.5f} {tr44_diff['ci95']} | "
        f"ARN_fvn98 diff={arn_fvn_diff['mean']:+.5f} {arn_fvn_diff['ci95']} | saved -> {args.out_json}",
        flush=True,
    )


if __name__ == "__main__":
    main()
