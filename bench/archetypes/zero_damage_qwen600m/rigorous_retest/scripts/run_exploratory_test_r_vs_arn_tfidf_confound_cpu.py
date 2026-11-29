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
from collections import Counter
import json
import math
from pathlib import Path
import re
import sys
import time
import zlib

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
RIG_DIR = SCRIPT_DIR.parent
JPL_V4 = RIG_DIR / "v4_reasoning_unlock"
REPO_ROOT = SCRIPT_DIR.parents[4]

if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))
if str(REPO_ROOT / "bench" / "archetypes") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "bench" / "archetypes"))
import items as test_r_items  # noqa: E402
from run_exploratory_test_r1_rep_arn_cuda_mlx import load_arn_csv  # noqa: E402

WORD_RE = re.compile(r"(?u)\b\w+\b")

# Standard English stopword list (exact scikit-learn / Glasgow ENGLISH_STOP_WORDS subset of common function words)
ENGLISH_STOPWORDS = frozenset({
    "a", "about", "above", "across", "after", "afterwards", "again", "against", "all", "almost", "alone",
    "along", "already", "also", "although", "always", "am", "among", "amongst", "amoungst", "amount", "an",
    "and", "another", "any", "anyhow", "anyone", "anything", "anyway", "anywhere", "are", "around", "as",
    "at", "back", "be", "became", "because", "become", "becomes", "becoming", "been", "before", "beforehand",
    "behind", "being", "below", "beside", "besides", "between", "beyond", "both", "bottom", "but", "by",
    "call", "can", "cannot", "cant", "co", "con", "could", "couldnt", "de", "describe", "detail", "do",
    "done", "down", "due", "during", "each", "eg", "eight", "either", "eleven", "else", "elsewhere", "empty",
    "enough", "etc", "even", "ever", "every", "everyone", "everything", "everywhere", "except", "few",
    "fifteen", "fifty", "fill", "find", "fire", "first", "five", "for", "former", "formerly", "forty",
    "found", "four", "from", "front", "full", "further", "get", "give", "go", "had", "has", "hasnt", "have",
    "he", "hence", "her", "here", "hereafter", "hereby", "herein", "hereupon", "hers", "herself", "him",
    "himself", "his", "how", "however", "hundred", "i", "ie", "if", "in", "inc", "indeed", "interest",
    "into", "is", "it", "its", "itself", "keep", "last", "latter", "latterly", "least", "less", "ltd",
    "made", "many", "may", "me", "meanwhile", "might", "mill", "mine", "more", "moreover", "most", "mostly",
    "move", "much", "must", "my", "myself", "name", "namely", "neither", "never", "nevertheless", "next",
    "nine", "no", "nobody", "none", "noone", "nor", "not", "nothing", "now", "nowhere", "of", "off", "often",
    "on", "once", "one", "only", "onto", "or", "other", "others", "otherwise", "our", "ours", "ourselves",
    "out", "over", "own", "part", "per", "perhaps", "please", "put", "rather", "re", "same", "see", "seem",
    "seemed", "seeming", "seems", "serious", "several", "she", "should", "show", "side", "since", "sincere",
    "six", "sixty", "so", "some", "somehow", "someone", "something", "sometime", "sometimes", "somewhere",
    "still", "such", "system", "take", "ten", "than", "that", "the", "their", "them", "themselves", "then",
    "thence", "there", "thereafter", "thereby", "therefore", "therein", "thereupon", "these", "they",
    "thick", "thin", "third", "this", "those", "though", "three", "through", "throughout", "thru", "thus",
    "to", "together", "too", "top", "toward", "towards", "twelve", "twenty", "two", "un", "under", "until",
    "up", "upon", "us", "very", "via", "was", "we", "well", "were", "what", "whatever", "when", "whence",
    "whenever", "where", "whereafter", "whereas", "whereby", "wherein", "whereupon", "wherever", "whether",
    "which", "while", "whither", "who", "whoever", "whole", "whom", "whose", "why", "will", "with", "within",
    "without", "would", "yet", "you", "your", "yours", "yourself", "yourselves",
})


class SimpleTfidfVectorizer:
    """Exact pure-Python/NumPy match to sklearn.feature_extraction.text.TfidfVectorizer
    (lowercase=True, smooth_idf=True: idf(t) = log((1 + N) / (1 + df(t))) + 1, norm='l2')."""

    def __init__(self, analyzer: str = "word", ngram_range=(1, 1), stop_words=None):
        self.analyzer = analyzer
        self.ngram_range = ngram_range
        self.stop_words = stop_words
        self.idf_: dict = {}

    def _tokenize(self, text: str) -> list:
        s = text.lower()
        if self.analyzer == "word":
            toks = WORD_RE.findall(s)
            if self.stop_words is not None:
                toks = [t for t in toks if t not in self.stop_words]
            return toks
        elif self.analyzer == "char_wb":
            lo, hi = self.ngram_range
            out = []
            for w in WORD_RE.findall(s):
                padded = f" {w} "
                L = len(padded)
                for n in range(lo, hi + 1):
                    if L >= n:
                        for i in range(L - n + 1):
                            out.append(padded[i : i + n])
            return out
        raise ValueError(f"Unsupported analyzer: {self.analyzer}")

    def fit(self, docs: list):
        n_docs = len(docs)
        df = Counter()
        for doc in docs:
            for tok in set(self._tokenize(doc)):
                df[tok] += 1
        self.idf_ = {tok: math.log((1.0 + n_docs) / (1.0 + c)) + 1.0 for tok, c in df.items()}
        return self

    def transform_one(self, doc: str) -> dict:
        tf = Counter(self._tokenize(doc))
        vec = {}
        norm2 = 0.0
        for tok, cnt in tf.items():
            idf = self.idf_.get(tok)
            if idf is not None:
                w = float(cnt) * idf
                vec[tok] = w
                norm2 += w * w
        if norm2 > 0.0:
            inv = 1.0 / math.sqrt(norm2)
            for tok in vec:
                vec[tok] *= inv
        return vec


def _sparse_dot(a: dict, b: dict) -> float:
    if len(a) > len(b):
        a, b = b, a
    return float(sum(v * b[k] for k, v in a.items() if k in b))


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


def _score_triples_tfidf(triples: list, vectorizer: SimpleTfidfVectorizer, tag: str) -> dict:
    """`triples`: list of `(q_text, a_text, n_text)`."""
    cos_qa = np.empty(len(triples), dtype=np.float64)
    cos_qn = np.empty(len(triples), dtype=np.float64)
    for i, (q, a, n) in enumerate(triples):
        vq = vectorizer.transform_one(q)
        va = vectorizer.transform_one(a)
        vn = vectorizer.transform_one(n)
        cos_qa[i] = _sparse_dot(vq, va)
        cos_qn[i] = _sparse_dot(vq, vn)
    diff = cos_qa - cos_qn
    return {
        "n": len(triples),
        "cos_anchor_true": _boot_mean(cos_qa, _det_seed(f"{tag}|qa")),
        "cos_anchor_surface": _boot_mean(cos_qn, _det_seed(f"{tag}|qn")),
        "diff_true_minus_surface": _boot_mean(diff, _det_seed(f"{tag}|diff")),
        "frac_true_gt_surface": round(float(np.mean(diff > 0.0)), 5),
        "frac_true_lt_surface": round(float(np.mean(diff < 0.0)), 5),
    }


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

    # 2. ARN triples using exact loader & exact dropped IDs from committed leak audit
    audit = json.loads(leak_p.read_text())
    dropped_ids = {str(r["id"]) for r in audit["dropped_triples"]}
    arn_triples, _arn_meta = load_arn_csv(args.arn_csv)
    rows_all, rows_clean, arn_unique = {}, {}, []
    seen = set()
    for item in arn_triples:
        cat = item["category"]
        q, a, n = item["query"], item["analogy"], item["distractor"]
        for s in (q, a, n):
            if s not in seen:
                seen.add(s)
                arn_unique.append(s)
        rows_all.setdefault(cat, []).append((q, a, n))
        if item["id"] not in dropped_ids:
            rows_clean.setdefault(cat, []).append((q, a, n))

    # Sanity check ARN clean counts match committed leak audit (394 total, 98 far_vs_near)
    n_arn_clean = sum(len(v) for v in rows_clean.values())
    assert n_arn_clean == 394 and len(rows_clean.get("far_vs_near", [])) == 98, (
        f"ARN clean count mismatch: total={n_arn_clean}, far_vs_near={len(rows_clean.get('far_vs_near', []))} "
        f"(cats={ {k: len(v) for k, v in rows_clean.items()} })"
    )

    # 3. Fit vectorizers:
    #    (a) primary: benchmark-corpus word unigram TF-IDF (fit strictly on each benchmark's own unique passages)
    #    (b) all4-idf sensitivity: word unigram TF-IDF fitted on all 4,907 All-4 training passages
    #    (c) content-word (English stopwords removed) TF-IDF fitted on benchmark unique passages
    #    (d) char 3-5-gram TF-IDF fitted on benchmark unique passages
    all4_texts = [json.loads(l)["text"] for l in open(args.all4_texts_jsonl) if l.strip()]

    vec_tr_own = SimpleTfidfVectorizer(analyzer="word").fit(tr_unique)
    vec_arn_own = SimpleTfidfVectorizer(analyzer="word").fit(arn_unique)
    vec_all4 = SimpleTfidfVectorizer(analyzer="word").fit(all4_texts)
    vec_tr_nostop = SimpleTfidfVectorizer(analyzer="word", stop_words=ENGLISH_STOPWORDS).fit(tr_unique)
    vec_arn_nostop = SimpleTfidfVectorizer(analyzer="word", stop_words=ENGLISH_STOPWORDS).fit(arn_unique)
    vec_tr_char = SimpleTfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5)).fit(tr_unique)
    vec_arn_char = SimpleTfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5)).fit(arn_unique)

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
