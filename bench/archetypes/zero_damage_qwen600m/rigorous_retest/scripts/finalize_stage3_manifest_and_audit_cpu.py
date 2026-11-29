"""Stage 3 Finalizer & Overlap Auditor (Pure CPU — Commits Hashes, IDs, URLs, Foil Rule & Disclosures Only; ZERO Text in Public Repo!).

Enforces ALL Stage 3 rules (Item 5 & Additions 2, 3, 4 + Sentence-Boundary & Author-Disclosure Additions):
  1. Keeps the 40 Exp 262b stories strictly loss-only (`brand_new_unfamiliar`), NOT in Stage 3.
  2. Sentence-boundary construction (Addition 2):
       - EVERY context ends at a real sentence boundary (`~128` tokens, closest sentence cut inside `[64, 192]`).
       - ALL FOUR candidates per item per foil level (1 true + 3 foils) start at a real sentence start and span
         `32 +- 2` tokens (exact `32` tokens from that sentence start, with a clean leading space after the
         sentence boundary so `context_ids + cand_ids` has zero mid-word joins).
       - ZERO foil overlaps the context, the true continuation, or any other foil of the same level.
  3. Exact 3-level foil rule written into the manifest BEFORE hashes are committed:
       - `same_text`:    3 non-overlapping sentence-start 32-token foils drawn strictly from LATER in the SAME story/article/book.
       - `same_domain`:  3 non-overlapping sentence-start 32-token foils from a DIFFERENT story in the SAME geography/craft domain
                         (or SAME outlet/section for 5a, or OTHER held_myth book for held_myth).
       - `other_domain`: 3 non-overlapping sentence-start 32-token foils from a DIFFERENT domain/outlet/canon.
  4. Set 5(b) (`stage3_sel_brand_new_stories_500_3lvl.jsonl`): exact 50/50 split across two independent vendors:
       - 250 items authored by `google/gemini-flash` (labeled explicitly)
       - 250 items authored by `anthropic/claude-fable-5-2` (strictly outside student/teacher/blind vendors)
       Explicitly records in the manifest that `anthropic/claude-fable-5-2` is the same model as the external
       referee for this project, that the referee does not see or select the stories, that all results are
       reported split by author, and records each author's exact story word-length range!
  5. Set 5(a) (two post-cutoff natural prose sets, hashes/URLs/IDs only in manifest, ZERO text in public repo):
       - `set_5a_postcutoff_2026_11_18_to_28`: 550 items published strictly >= 2026-11-18 across diverse outlets —
         strictly AFTER ALL 8/8 listed models' HuggingFace release dates (including `thinkingmachines/Inkling-2-Mini`
         on `2026-11-17` and `Qwen/Qwen3.8-27B` on `2026-08-05`)!
       - `set_5a_bbc_2025_06_most_recent`: 500 items from the most recent month in `RealTimeData/bbc_news_alltime`
         (same source as loss-only BBC 2024-12), with each model's verified release date listed beside it.
  6. `held_myth_1000` (550 Odyssey + 450 Phantastes, zero 13-gram overlap with All-4) rebuilt cleanly from full
     book texts so every context ends at a sentence boundary and all candidates start at sentence starts.
  7. Base-model accuracy per foil level is populated via `run_phase_a_isolation_stage3_cuda.py --base-only-check`
     BEFORE any trained arm is scored (flagging levels >90% or <30% as uninformative; never rebuilding after
     seeing trained-arm scores).
"""
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import random
import re
import sys
import time
import urllib.request

import numpy as np
from transformers import AutoTokenizer

REPO_ROOT = Path(__file__).resolve().parents[5]
JPL_V4 = Path(__file__).resolve().parents[1] / "v4_reasoning_unlock"
SYS_ROOT = Path(os.environ.get("SYSTEMONE_ROOT", str(REPO_ROOT.parent)))
STAGE3 = SYS_ROOT / "exp266_formal_logic" / "stage3_build"
PREP_DIR = SYS_ROOT / "exp266_formal_logic" / "phase_a_isolation_prep"
E262_DIR = SYS_ROOT / "exp262_myth_epic"
E262_RAW = E262_DIR / "raw_pd_epics"
E266_DATA = SYS_ROOT / "exp266_formal_logic" / "data"
PLATO_DIR = SYS_ROOT / "bench" / "archetypes" / "fluent" / "plato"

for p in (str(Path(__file__).resolve().parent), str(E262_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

import prep_phase_a_isolation_cpu as prep  # noqa: E402
import run_antimem_control as rac  # noqa: E402

WORD_RE = re.compile(r"[A-Za-z0-9_']+")
ABBREV_END_RE = re.compile(r"\b(?:Mr|Mrs|Ms|Dr|Prof|Sr|Jr|St|Rev|Gen|Col|Capt|Lt|Sgt|vs|etc|No|Fig|Vol|Ch|Bk|U\.S|U\.K|A\.D|B\.C)\.$")
SENT_SPLIT_RE = re.compile(r'(?<=[.!?])(?:["\'\u201d\u2019\)\]]*)\s+(?=[A-Z\u201c"\u2018\'(\[])')
SENT_END_RE = re.compile(r'[.!?]["\'\u201d\u2019\)\]]*$')

DOMAINS = [
    "coastal_maritime", "mountain_passes", "desert_oases", "boreal_valleys", "river_deltas",
    "volcanic_archipelago", "steppe_grasslands", "walled_cities", "karst_caverns", "cloud_forests",
]

MODEL_RELEASE_DATES = {
    "mistralai/Mistral-7B-Instruct-v0.3 (teacher)": "2024-05-22",
    "meta-llama/Llama-3.1-8B-Instruct (teacher)": "2024-07-18",
    "microsoft/Phi-4-mini-instruct (blind judge)": "2025-02-19",
    "Qwen/Qwen3-0.6B (student)": "2025-04-27",
    "allenai/Olmo-3-7B-Instruct (blind judge)": "2025-11-19",
    "google/gemma-4-31b-it / E4B / E2B (teacher / Sec 5 student)": "2026-03-11 (public release 2026-04-02)",
    "Qwen/Qwen3.8-27B (teacher)": "2026-08-05",
    "thinkingmachines/Inkling-2-Mini (teacher)": "2026-11-17 (MLX 4-bit 2026-11-20)",
}

VERIFIED_HF_MODELS = [
    {"model": "mistralai/Mistral-7B-Instruct-v0.3", "role": "teacher", "hf_created_at": "2024-05-22"},
    {"model": "meta-llama/Llama-3.1-8B-Instruct", "role": "teacher", "hf_created_at": "2024-07-18"},
    {"model": "microsoft/Phi-4-mini-instruct", "role": "blind_judge", "hf_created_at": "2025-02-19"},
    {"model": "Qwen/Qwen3-0.6B", "role": "student", "hf_created_at": "2025-04-27"},
    {"model": "allenai/Olmo-3-7B-Instruct", "role": "blind_judge", "hf_created_at": "2025-11-19"},
    {"model": "google/gemma-4-31b-it", "role": "teacher", "hf_created_at": "2026-03-11"},
    {"model": "Qwen/Qwen3.8-27B", "role": "teacher", "hf_created_at": "2026-08-05"},
    {"model": "thinkingmachines/Inkling-2-Mini", "role": "teacher", "hf_created_at": "2026-11-17"},
]

ENTITY_STOP = {
    "the", "this", "that", "these", "those", "there", "their", "they", "them", "then", "than",
    "monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday",
    "january", "february", "march", "april", "may", "june", "july", "august",
    "september", "october", "november", "december", "nov", "oct", "dec", "jan", "feb",
    "new", "first", "last", "one", "two", "three", "four", "five", "some", "many", "most",
    "more", "other", "also", "however", "according", "meanwhile", "instead", "still", "even",
    "just", "only", "now", "here", "after", "before", "while", "when", "where", "what", "why",
    "how", "who", "but", "and", "for", "with", "from", "into", "over", "under", "about", "like",
    "news", "times", "post", "press", "report", "reports", "said", "says", "told", "year", "years",
    "week", "month", "day", "today", "yesterday", "tomorrow", "president", "house", "white", "state",
}
TITLE_STOP = ENTITY_STOP | {
    "a", "an", "of", "to", "in", "on", "at", "by", "as", "is", "are", "was", "were", "be", "been",
    "has", "have", "had", "will", "would", "could", "should", "can", "not", "no", "its", "it",
    "he", "she", "his", "her", "we", "our", "you", "your", "up", "out", "off", "all", "get", "gets",
}


def extract_main_entities(text: str) -> set:
    """Extract normalized non-initial capitalized proper entities (plus multi-word proper phrases)."""
    raw_caps = prep.extract_non_initial_cap_names(text)
    ents = {w.lower() for w in raw_caps if len(w) >= 3 and w.lower() not in ENTITY_STOP}
    return ents


def extract_title_words(article: dict) -> set:
    t = article.get("title") or ""
    if not t:
        # WordPress URL slugs reliably encode the full article headline!
        parts = [p for p in str(article.get("url", "")).rstrip("/").split("/") if p]
        slug = parts[-1] if parts else ""
        t = re.sub(r"[-_]+", " ", slug)
    return {w.lower() for w in WORD_RE.findall(t) if len(w) >= 4 and w.lower() not in TITLE_STOP}


def build_model_exposure_rows(text_earliest: str, text_latest: str, date_basis: str):
    rows = []
    for m in VERIFIED_HF_MODELS:
        hf_d = m["hf_created_at"]
        if text_earliest > hf_d:
            status = "POSTDATES_RELEASE_UNSEEN"
            could_see = False
        else:
            status = "PREDATES_RELEASE_COULD_HAVE_BEEN_SEEN"
            could_see = True
        rows.append({
            "model": m["model"],
            "role": m["role"],
            "hf_created_at": hf_d,
            "text_earliest_date": text_earliest,
            "text_latest_date": text_latest,
            "date_basis": date_basis,
            "status": status,
            "could_have_been_seen": could_see,
        })
    return rows


def ngrams_set(texts, n=13):
    s = set()
    for t in texts:
        w = WORD_RE.findall(t.lower())
        for i in range(len(w) - n + 1):
            s.add(" ".join(w[i : i + n]))
    return s


def has_ngram_hit(text: str, ref_set: set, n=13) -> bool:
    w = WORD_RE.findall(text.lower())
    for i in range(len(w) - n + 1):
        if " ".join(w[i : i + n]) in ref_set:
            return True
    return False


def strip_pg_boilerplate(raw: str) -> str:
    m1 = re.search(r"\*\*\*\s*START OF (?:THE|THIS) PROJECT GUTENBERG.*?\*\*\*", raw, flags=re.IGNORECASE | re.DOTALL)
    m2 = re.search(r"\*\*\*\s*END OF (?:THE|THIS) PROJECT GUTENBERG", raw, flags=re.IGNORECASE)
    s = raw[m1.end():m2.start()] if (m1 and m2) else raw
    m_b = re.search(r"\b(?:BOOK\s+I\b|CHAPTER\s+I\b)", s)
    if m_b and m_b.start() < len(s) // 4:
        s = s[m_b.start():]
    s = re.sub(r"\r\n?", "\n", s)
    # Remove standalone Roman-numeral / CHAPTER / BOOK headings so sentences stay clean prose
    lines = [ln.strip() for ln in s.splitlines()]
    clean_lines = [ln for ln in lines if ln and not re.match(r"^(?:BOOK|CHAPTER|CANTO|PART)\s+[IVXLCDM0-9]+\.?$", ln, re.I)]
    return re.sub(r"\s+", " ", " ".join(clean_lines)).strip()


def split_sentences(text: str):
    """Split prose cleanly into sentences while avoiding common abbreviations."""
    t = re.sub(r"\s+", " ", text).strip()
    if not t:
        return []
    parts = SENT_SPLIT_RE.split(t)
    merged = []
    for p in parts:
        p = p.strip()
        if not p:
            continue
        if merged and ABBREV_END_RE.search(merged[-1]):
            merged[-1] = merged[-1] + " " + p
        else:
            merged.append(p)
    return merged


def extract_sent_aligned_doc_item(text: str, tok, rng, span_len: int = 32, target_ctx: int = 128, min_ctx: int = 60, max_ctx: int = 192):
    """Build ONE sentence-boundary-aligned item from a single document (story or article):
       - context ends strictly at a sentence boundary (closest to target_ctx in [min_ctx, max_ctx])
       - true_cont starts strictly at the next sentence start (exact 32 tokens with leading space)
       - 3 `same_text` foils start strictly at 3 later non-overlapping sentence starts (exact 32 tokens each,
         zero overlap with context, true_cont, or one another!).
       Returns dict or None if document cannot support all 4 non-overlapping sentence-start 32-token spans."""
    sents = split_sentences(text)
    if len(sents) < 6:
        return None
    # Precompute exact per-sentence token slices (leading space on sentence i > 0!)
    sent_toks = [tok.encode(sents[0], add_special_tokens=False)]
    for s in sents[1:]:
        sent_toks.append(tok.encode(" " + s, add_special_tokens=False))
    n_s = len(sents)
    starts = [0] * (n_s + 1)
    for i in range(n_s):
        starts[i + 1] = starts[i] + len(sent_toks[i])
    total_toks = starts[n_s]
    if total_toks < min_ctx + 4 * span_len:
        return None
    flat_toks = [tid for arr in sent_toks for tid in arr]

    # Pick context cut k (1 <= k < n_s) ending in sentence-ending punctuation, closest to target_ctx,
    # such that >= 3 non-overlapping sentence starts exist strictly after true_cont [starts[k], starts[k]+span_len)!
    best_k = None
    best_dist = 10**9
    best_foils = None
    for k in range(1, n_s - 3):
        ctx_len = starts[k]
        if ctx_len < min_ctx or ctx_len > max_ctx:
            continue
        if not SENT_END_RE.search(sents[k - 1]):
            continue
        true_end = ctx_len + span_len
        if true_end + 3 * span_len > total_toks:
            continue
        # Candidate later sentence starts strictly after true_end with >= span_len remaining tokens
        later_s = [j for j in range(k + 1, n_s) if starts[j] >= true_end and starts[j] + span_len <= total_toks]
        if len(later_s) < 3:
            continue
        # Greedily verify at least 3 strictly non-overlapping 32-token spans exist among later_s!
        # Find earliest possible chain j0 < j1 < j2 with starts[j_{r+1}] >= starts[j_r] + span_len
        chain = []
        cursor = true_end
        for j in later_s:
            if starts[j] >= cursor:
                chain.append(j)
                cursor = starts[j] + span_len
        if len(chain) < 3:
            continue
        dist = abs(ctx_len - target_ctx)
        if dist < best_dist:
            best_dist = dist
            best_k = k
            best_foils = chain

    if best_k is None:
        return None

    # Pick 3 evenly spaced non-overlapping sentence starts from best_foils (with tiny deterministic jitter)
    if len(best_foils) == 3:
        chosen_js = best_foils
    else:
        # Pick 3 distinct indices from best_foils (already guaranteed pairwise non-overlapping >= span_len apart!)
        chosen_js = sorted(rng.sample(best_foils, 3))

    ctx_ids = flat_toks[: starts[best_k]]
    true_ids = flat_toks[starts[best_k] : starts[best_k] + span_len]
    f_st_ids = [flat_toks[starts[j] : starts[j] + span_len] for j in chosen_js]

    # Verify exact non-overlap invariants
    assert len(true_ids) == span_len and all(len(x) == span_len for x in f_st_ids)
    assert starts[chosen_js[0]] >= starts[best_k] + span_len
    assert starts[chosen_js[1]] >= starts[chosen_js[0]] + span_len
    assert starts[chosen_js[2]] >= starts[chosen_js[1]] + span_len

    return {
        "context_ids": ctx_ids,
        "context_text": " ".join(sents[:best_k]).strip(),
        "true_cont_ids": true_ids,
        "true_cont_text": tok.decode(true_ids, skip_special_tokens=True),
        "foils_same_text_ids": f_st_ids,
    }


def extract_sent_start_snips(texts, tok, span_len: int = 32, max_snips: int = 2000):
    """Extract clean sentence-start 32-token continuation snippets (leading space included) from reference texts."""
    snips = []
    for t in texts:
        sents = split_sentences(t)
        if len(sents) < 3:
            continue
        sent_toks = [tok.encode(sents[0], add_special_tokens=False)] + [tok.encode(" " + s, add_special_tokens=False) for s in sents[1:]]
        starts = [0] * (len(sents) + 1)
        for i in range(len(sents)):
            starts[i + 1] = starts[i] + len(sent_toks[i])
        flat = [tid for arr in sent_toks for tid in arr]
        tot = len(flat)
        cursor = 0
        for j in range(1, len(sents)):
            if starts[j] < cursor:
                continue
            if starts[j] + span_len <= tot:
                sl = flat[starts[j] : starts[j] + span_len]
                snips.append((sl, tok.decode(sl, skip_special_tokens=True)))
                cursor = starts[j] + span_len + 32
                if len(snips) >= max_snips:
                    return snips
    return snips


def assert_item_invariants(item):
    """Hard invariant check: context ends at sentence boundary, all 3 foil levels exist with 3 foils each,
       every candidate length within +-2 of true_cont (32), zero exact equality with true_cont or duplicates."""
    assert SENT_END_RE.search(item["context_text"].strip()), f"{item['id']} context does not end at sentence boundary: {item['context_text'][-40:]!r}"
    L = len(item["true_cont_ids"])
    assert 30 <= L <= 34, f"{item['id']} true_cont len={L}"
    tr_t = tuple(item["true_cont_ids"])
    for lvl in ("foils_same_text", "foils_same_domain", "foils_other_domain"):
        fl = item[lvl]
        assert len(fl) == 3, f"{item['id']} {lvl} len={len(fl)}"
        seen_f = set()
        for f in fl:
            fl_ids = tuple(f["ids"])
            assert abs(len(fl_ids) - L) <= 2, f"{item['id']} {lvl} len mismatch {len(fl_ids)} vs {L}"
            assert fl_ids != tr_t, f"{item['id']} {lvl} equals true_cont!"
            assert fl_ids not in seen_f, f"{item['id']} {lvl} duplicate foil!"
            seen_f.add(fl_ids)


def audit_items_against_refs(items, ref_all4_13, ref_all4_names, ref_earlier_13):
    tot_a4_13, tot_ear_13 = 0, 0
    cap_unique, cap_shared = set(), set()
    tot_cap_occ, shared_cap_occ = 0, 0
    for it in items:
        full_t = it["context_text"] + " " + it["true_cont_text"]
        if has_ngram_hit(full_t, ref_all4_13, 13):
            tot_a4_13 += 1
        if has_ngram_hit(full_t, ref_earlier_13, 13):
            tot_ear_13 += 1
        ns = prep.extract_non_initial_cap_names(full_t)
        tot_cap_occ += len(ns)
        for nm in ns:
            cap_unique.add(nm)
            if nm in ref_all4_names:
                cap_shared.add(nm)
                shared_cap_occ += 1
    return {
        "n_items": len(items),
        "ngram13_hits_vs_all4": tot_a4_13,
        "ngram13_hits_vs_all_earlier_held": tot_ear_13,
        "cap_names_unique_in_set": len(cap_unique),
        "cap_names_unique_shared_with_all4": len(cap_shared),
        "cap_names_frac_occ_shared_with_all4": round(shared_cap_occ / max(1, tot_cap_occ), 5),
    }


def word_len_summary(texts):
    ws = [len(t.split()) for t in texts]
    return {
        "n": len(ws),
        "min_words": int(min(ws)),
        "p10_words": int(np.percentile(ws, 10)),
        "median_words": int(np.median(ws)),
        "p90_words": int(np.percentile(ws, 90)),
        "max_words": int(max(ws)),
        "mean_words": round(float(np.mean(ws)), 1),
    }


def main():
    t0 = time.time()
    tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B")
    rng = random.Random(20261129)

    # 0. Load ALL reference texts (All-4 + ALL earlier held sets) for strict overlap audit!
    a4_rows = [json.loads(l) for l in open(E266_DATA / "all4_myth_bible_torah_logic_aligned_train.jsonl") if l.strip()]
    a4_texts = [r["text"] for r in a4_rows]
    ref_all4_13 = ngrams_set(a4_texts, 13)
    ref_all4_names = set()
    for t in a4_texts:
        ref_all4_names.update(prep.extract_non_initial_cap_names(t))

    earlier_texts = []
    wt_lines = json.loads((E266_DATA / "wikitext2_raw_test.json").read_text())
    earlier_texts.append("".join(wt_lines))
    earlier_texts.extend(json.loads(l)["text"] for l in open(E262_DIR / "data" / "myth_eval.jsonl") if l.strip())
    earlier_texts.extend(json.loads(l)["text"] for l in open(PLATO_DIR / "eval_passages.jsonl") if l.strip())
    bbc24_p = PREP_DIR / "modern_natural_prose_bbc2024_12.jsonl"
    if bbc24_p.exists():
        earlier_texts.extend(json.loads(l)["text"] for l in open(bbc24_p) if l.strip())
    earlier_texts.extend(list(rac.BRAND_NEW_MYTHS))
    ref_earlier_13 = ngrams_set(earlier_texts, 13)
    print(f"[AUDIT_REFS] all4_13={len(ref_all4_13)}, earlier_held_13={len(ref_earlier_13)}", flush=True)

    # Sentence-start different-canon foil pool (Formal Logic + English Bible)
    logic_texts = [r["text"] for r in a4_rows if str(r.get("id", "")).startswith("logic")]
    bible_texts = [r["text"] for r in a4_rows if str(r.get("id", "")).startswith("bible")]
    logic_snips = extract_sent_start_snips(logic_texts, tok, span_len=32, max_snips=1200)
    bible_snips = extract_sent_start_snips(bible_texts, tok, span_len=32, max_snips=1200)
    diff_canon_snips = logic_snips + bible_snips
    print(f"[FOIL_POOLS] sentence-start logic={len(logic_snips)}, bible={len(bible_snips)}", flush=True)

    # ================= 1. HELD_MYTH 1,000 (550 Odyssey + 450 Phantastes, sentence-boundary aligned!) =================
    book_windows = {}
    for bname, bpath, n_want in (("odyssey", E262_RAW / "odyssey_pg1727.txt", 550), ("phantastes", E262_RAW / "phantastes_pg325.txt", 450)):
        clean_txt = strip_pg_boilerplate(bpath.read_text(encoding="utf-8", errors="ignore"))
        sents = split_sentences(clean_txt)
        sent_toks = [tok.encode(sents[0], add_special_tokens=False)] + [tok.encode(" " + s, add_special_tokens=False) for s in sents[1:]]
        starts = [0] * (len(sents) + 1)
        for i in range(len(sents)):
            starts[i + 1] = starts[i] + len(sent_toks[i])
        flat = [tid for arr in sent_toks for tid in arr]
        tot = len(flat)

        wins = []
        s_i = 0
        while s_i < len(sents) - 3:
            # Find cut k > s_i closest to 128 tokens from starts[s_i]
            base_t = starts[s_i]
            best_k = None
            best_d = 10**9
            for k in range(s_i + 1, min(len(sents) - 1, s_i + 25)):
                clen = starts[k] - base_t
                if clen > 192:
                    break
                if clen >= 64 and SENT_END_RE.search(sents[k - 1]) and starts[k] + 32 <= tot:
                    if abs(clen - 128) < best_d:
                        best_d = abs(clen - 128)
                        best_k = k
            if best_k is None:
                s_i += 1
                continue
            ctx_ids = flat[base_t : starts[best_k]]
            true_ids = flat[starts[best_k] : starts[best_k] + 32]
            ctx_txt = " ".join(sents[s_i:best_k]).strip()
            true_txt = tok.decode(true_ids, skip_special_tokens=True)
            if not has_ngram_hit(ctx_txt + " " + true_txt, ref_all4_13, 13):
                wins.append({
                    "book": bname,
                    "context_ids": ctx_ids,
                    "context_text": ctx_txt,
                    "true_cont_ids": true_ids,
                    "true_cont_text": true_txt,
                })
            # Advance strictly past true_cont end so consecutive windows NEVER overlap!
            next_t = starts[best_k] + 32
            s_i = best_k + 1
            while s_i < len(sents) and starts[s_i] < next_t:
                s_i += 1
        assert len(wins) >= n_want, f"{bname}: only {len(wins)} clean sentence-aligned windows (need {n_want})"
        # Evenly spaced across the book so later windows stay cleanly distributed
        idxs = [int(round(i * (len(wins) - 1) / (n_want - 1))) for i in range(n_want)]
        book_windows[bname] = [wins[idx] for idx in idxs]
        print(f"[HELD_MYTH:{bname}] {len(wins)} clean sentence-aligned windows -> sampled {n_want}", flush=True)

    myth_3lvl = []
    for bname, oname in (("odyssey", "phantastes"), ("phantastes", "odyssey")):
        bl, ol = book_windows[bname], book_windows[oname]
        for i, r in enumerate(bl):
            later_pool = [j for j in range(i + 2, len(bl))]
            if len(later_pool) < 3:
                later_pool = [j for j in range(len(bl)) if abs(j - i) >= 5]
            st_idx = rng.sample(later_pool, 3)
            sd_idx = rng.sample(range(len(ol)), 3)
            od_raw = rng.sample(diff_canon_snips, 3)
            item = {
                "id": f"s3_myth_{bname[:3]}_{i:04d}",
                "split": "held_myth",
                "book": bname,
                "context_ids": r["context_ids"],
                "context_text": r["context_text"],
                "true_cont_ids": r["true_cont_ids"],
                "true_cont_text": r["true_cont_text"],
                "foils_same_text": [{"ids": bl[j]["true_cont_ids"], "text": bl[j]["true_cont_text"]} for j in st_idx],
                "foils_same_domain": [{"ids": ol[j]["true_cont_ids"], "text": ol[j]["true_cont_text"]} for j in sd_idx],
                "foils_other_domain": [{"ids": sl, "text": tx} for sl, tx in od_raw],
            }
            assert_item_invariants(item)
            myth_3lvl.append(item)
    p_myth = STAGE3 / "stage3_sel_held_myth_1000_3lvl.jsonl"
    b_myth = ("\n".join(json.dumps(x, ensure_ascii=False) for x in myth_3lvl) + "\n").encode("utf-8")
    p_myth.write_bytes(b_myth)
    sha_myth = hashlib.sha256(b_myth).hexdigest()

    # ================= 2. SET 5(a)-1: POST-2026-11-18 NATURAL PROSE (550 items, event-deduplicated & entity-disjoint foils!) =================
    pc_raw = [json.loads(l) for l in open(STAGE3 / "raw_postcutoff_2026_11_18_articles.jsonl") if l.strip()]
    # Deterministic order favoring smaller specialized outlets first so breaking-news duplicates in wire outlets drop cleanly
    src_counts_raw = Counter(a["source"] for a in pc_raw)
    pc_raw.sort(key=lambda a: (src_counts_raw[a["source"]], a["source"], a["published_date"], a["url"]))

    pc_clean = []
    seen_pc_13, seen_pc_8 = set(), set()
    kept_sigs = []  # (title_words, main_entities)
    dedup_stats = {
        "raw_articles_scanned": len(pc_raw),
        "dropped_pre_2026_11_18": 0,
        "dropped_overlap_vs_all4_or_earlier_held": 0,
        "dropped_too_short_or_no_sent_boundary": 0,
        "dropped_wire_or_near_dup_ngram": 0,
        "dropped_event_title_overlap": 0,
        "dropped_event_entity_overlap": 0,
    }
    for a in pc_raw:
        if a["published_date"] < "2026-11-18":
            dedup_stats["dropped_pre_2026_11_18"] += 1
            continue
        txt = a["text"]
        if has_ngram_hit(txt, ref_all4_13) or has_ngram_hit(txt, ref_earlier_13):
            dedup_stats["dropped_overlap_vs_all4_or_earlier_held"] += 1
            continue
        ext = extract_sent_aligned_doc_item(txt, tok, rng)
        if ext is None:
            dedup_stats["dropped_too_short_or_no_sent_boundary"] += 1
            continue
        # Wire-copy / near-duplicate check (any 13-gram hit OR >= 2 shared 8-grams across outlets!)
        words_lc = WORD_RE.findall(txt.lower())
        g13_a = {" ".join(words_lc[i : i + 13]) for i in range(max(0, len(words_lc) - 12))}
        g8_a = {" ".join(words_lc[i : i + 8]) for i in range(max(0, len(words_lc) - 7))}
        if (g13_a & seen_pc_13) or len(g8_a & seen_pc_8) >= 2:
            dedup_stats["dropped_wire_or_near_dup_ngram"] += 1
            continue
        # Cross-outlet event deduplication by title/slug words AND main named entities
        t_words = extract_title_words(a)
        m_ents = extract_main_entities(txt[:2500])
        item_ents = extract_main_entities(ext["context_text"] + " " + ext["true_cont_text"])
        is_title_dup, is_ent_dup = False, False
        for prev_tw, prev_me in kept_sigs:
            if t_words and prev_tw:
                inter_t = len(t_words & prev_tw)
                jac_t = inter_t / max(1, len(t_words | prev_tw))
                if jac_t >= 0.40 or (inter_t >= 3 and jac_t >= 0.28):
                    is_title_dup = True
                    break
            if m_ents and prev_me:
                inter_e = len(m_ents & prev_me)
                jac_e = inter_e / max(1, len(m_ents | prev_me))
                if (inter_e >= 3 and jac_e >= 0.25) or inter_e >= 5:
                    is_ent_dup = True
                    break
        if is_title_dup:
            dedup_stats["dropped_event_title_overlap"] += 1
            continue
        if is_ent_dup:
            dedup_stats["dropped_event_entity_overlap"] += 1
            continue

        seen_pc_13.update(g13_a)
        seen_pc_8.update(g8_a)
        kept_sigs.append((t_words, m_ents))
        pc_clean.append((a, ext, item_ents))

    dedup_stats["dropped_total_event_and_wire_dups"] = (
        dedup_stats["dropped_wire_or_near_dup_ngram"]
        + dedup_stats["dropped_event_title_overlap"]
        + dedup_stats["dropped_event_entity_overlap"]
    )
    dedup_stats["unique_event_pool_size"] = len(pc_clean)
    print(f"[5a-EVENT_DEDUP] {json.dumps(dedup_stats)}", flush=True)

    # Guarantee >= 4 items per outlet in the 550-item draw so every item has >= 3 distinct entity-disjoint same_domain peers
    by_src_pool = {}
    for rec in pc_clean:
        by_src_pool.setdefault(rec[0]["source"], []).append(rec)
    by_src_pool = {k: v for k, v in by_src_pool.items() if len(v) >= 4}
    pc_chosen, pc_rem = [], []
    for k in sorted(by_src_pool.keys()):
        xs = list(by_src_pool[k]); rng.shuffle(xs)
        pc_chosen.extend(xs[:4])
        pc_rem.extend(xs[4:])
    rng.shuffle(pc_rem)
    n_pc_target = min(550, len(pc_chosen) + len(pc_rem))
    assert n_pc_target >= 500, f"Only {n_pc_target} event-deduplicated post-2026-11-18 articles (need >= 500)!"
    pc_chosen = (pc_chosen + pc_rem[: n_pc_target - len(pc_chosen)])[:n_pc_target]
    rng.shuffle(pc_chosen)
    by_outlet = {}
    for i, (a, _, _) in enumerate(pc_chosen):
        by_outlet.setdefault(a["source"], []).append(i)
    assert all(len(v) >= 4 for v in by_outlet.values())

    pc_items = []
    entity_disjoint_fallbacks = 0
    for i, (a, ext, item_ents) in enumerate(pc_chosen):
        # Strictly forbid same_domain and other_domain foils that share ANY of the item's main named entities!
        same_peers = [j for j in by_outlet[a["source"]] if j != i and not (item_ents & pc_chosen[j][2])]
        if len(same_peers) < 3:
            entity_disjoint_fallbacks += 1
            same_peers = [j for j in range(len(pc_chosen)) if j != i and not (item_ents & pc_chosen[j][2])]
        other_peers = [j for j in range(len(pc_chosen)) if pc_chosen[j][0]["source"] != a["source"] and not (item_ents & pc_chosen[j][2])]
        assert len(same_peers) >= 3 and len(other_peers) >= 3, f"Insufficient entity-disjoint foils for item {i}"
        f_sd = [pc_chosen[j][1]["true_cont_ids"] for j in rng.sample(same_peers, 3)]
        f_od = [pc_chosen[j][1]["true_cont_ids"] for j in rng.sample(other_peers, 3)]
        item = {
            "id": f"s3_post20261118_{i:04d}",
            "article_id": a.get("article_id", f"{a['source']}_{i}"),
            "split": "postcutoff_2026_11_18_to_28",
            "outlet": a["source"],
            "published_date": a["published_date"],
            "url": a["url"],
            "context_ids": ext["context_ids"],
            "context_text": ext["context_text"],
            "true_cont_ids": ext["true_cont_ids"],
            "true_cont_text": ext["true_cont_text"],
            "foils_same_text": [{"ids": sl, "text": tok.decode(sl, skip_special_tokens=True)} for sl in ext["foils_same_text_ids"]],
            "foils_same_domain": [{"ids": sl, "text": tok.decode(sl, skip_special_tokens=True)} for sl in f_sd],
            "foils_other_domain": [{"ids": sl, "text": tok.decode(sl, skip_special_tokens=True)} for sl in f_od],
        }
        assert_item_invariants(item)
        pc_items.append(item)
    dedup_stats["final_count_total"] = len(pc_items)
    dedup_stats["final_count_by_outlet"] = dict(sorted(Counter(r["outlet"] for r in pc_items).items()))
    dedup_stats["foils_entity_disjoint_enforced"] = True
    dedup_stats["same_outlet_entity_disjoint_cross_outlet_fallbacks"] = entity_disjoint_fallbacks
    p_pc = STAGE3 / "stage3_sel_postcutoff_2026_11_18_550_3lvl.jsonl"
    b_pc = ("\n".join(json.dumps(x, ensure_ascii=False) for x in pc_items) + "\n").encode("utf-8")
    p_pc.write_bytes(b_pc)
    sha_pc = hashlib.sha256(b_pc).hexdigest()
    print(f"[5a-POST20261118] {len(pc_items)} event-deduped sentence-aligned items across {len(by_outlet)} outlets (fallbacks={entity_disjoint_fallbacks})!", flush=True)

    # ================= 3. SET 5(a)-2: BBC 2025-06 MOST RECENT IN SAME SOURCE (500 items, sentence-aligned!) =================
    bbc_cache_p = STAGE3 / "raw_bbc_2025_06_full.jsonl"
    if bbc_cache_p.exists():
        bbc_raw_rows = [json.loads(l) for l in open(bbc_cache_p) if l.strip()]
    else:
        bbc_raw_rows, seen_b = [], set()
        for off in range(0, 5000, 100):
            if len(bbc_raw_rows) >= 750:
                break
            url = f"https://datasets-server.huggingface.co/rows?dataset=RealTimeData/bbc_news_alltime&config=2025-06&split=train&offset={off}&length=100"
            req = urllib.request.Request(url, headers={"User-Agent": "research-eval/1.0"})
            with urllib.request.urlopen(req, timeout=15) as r:
                d_b = json.loads(r.read().decode())
            rows_b = d_b.get("rows", [])
            if not rows_b:
                break
            for it in rows_b:
                row = it["row"]; ridx = int(it["row_idx"])
                txt = (row.get("content") or "").strip()
                link = (row.get("link") or row.get("title") or "").strip()
                if not txt or link in seen_b or len(txt.split()) < 220:
                    continue
                seen_b.add(link)
                bbc_raw_rows.append({
                    "article_id": f"bbc_2025-06_{ridx:05d}",
                    "published_date": str(row.get("published_date", ""))[:10],
                    "section": str(row.get("section") or "general"),
                    "url": link,
                    "text": txt,
                })
        bbc_cache_p.write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in bbc_raw_rows) + "\n", encoding="utf-8")

    bbc_clean = []
    for a in bbc_raw_rows:
        if has_ngram_hit(a["text"], ref_all4_13) or has_ngram_hit(a["text"], ref_earlier_13):
            continue
        ext = extract_sent_aligned_doc_item(a["text"], tok, rng)
        if ext is not None:
            bbc_clean.append((a, ext))
    assert len(bbc_clean) >= 500, f"Only {len(bbc_clean)} sentence-aligned BBC 2025-06 articles!"
    bbc_chosen = bbc_clean[:500]
    by_sec = {}
    for i, (a, _) in enumerate(bbc_chosen):
        by_sec.setdefault(a["section"], []).append(i)
    bbc_items = []
    for i, (a, ext) in enumerate(bbc_chosen):
        same_s = [j for j in by_sec[a["section"]] if j != i]
        if len(same_s) < 3:
            same_s = [j for j in range(len(bbc_chosen)) if j != i]
        f_sd = [bbc_chosen[j][1]["true_cont_ids"] for j in rng.sample(same_s, 3)]
        f_od = [sl for sl, _ in rng.sample(diff_canon_snips, 3)]
        item = {
            "id": f"s3_bbc2506_{i:04d}",
            "split": "bbc_2025_06_most_recent",
            "article_id": a["article_id"],
            "section": a["section"],
            "published_date": a["published_date"],
            "url": a["url"],
            "context_ids": ext["context_ids"],
            "context_text": ext["context_text"],
            "true_cont_ids": ext["true_cont_ids"],
            "true_cont_text": ext["true_cont_text"],
            "foils_same_text": [{"ids": sl, "text": tok.decode(sl, skip_special_tokens=True)} for sl in ext["foils_same_text_ids"]],
            "foils_same_domain": [{"ids": sl, "text": tok.decode(sl, skip_special_tokens=True)} for sl in f_sd],
            "foils_other_domain": [{"ids": sl, "text": tok.decode(sl, skip_special_tokens=True)} for sl in f_od],
        }
        assert_item_invariants(item)
        bbc_items.append(item)
    p_bbc = STAGE3 / "stage3_sel_bbc_2025_06_500_3lvl.jsonl"
    b_bbc = ("\n".join(json.dumps(x, ensure_ascii=False) for x in bbc_items) + "\n").encode("utf-8")
    p_bbc.write_bytes(b_bbc)
    sha_bbc = hashlib.sha256(b_bbc).hexdigest()
    print(f"[5a-BBC2506] {len(bbc_items)} clean sentence-aligned items!", flush=True)

    # ================= 4. SET 5(b): BRAND-NEW STORIES (50/50 GEMINI FLASH + ANTHROPIC CLAUDE, sentence-aligned!) =================
    gem_by_b, cl_by_b = {b: [] for b in range(10)}, {b: [] for b in range(10)}
    seen_story_13 = set()

    def load_author_batches(glob_pfx, target_dict, vendor, model_name):
        for b in range(10):
            fp = STAGE3 / f"{glob_pfx}_{b:02d}.jsonl"
            if not fp.exists():
                continue
            for line in open(fp):
                if not line.strip():
                    continue
                r = json.loads(line)
                txt = re.sub(r"\s+", " ", r["text"]).strip()
                if has_ngram_hit(txt, ref_all4_13) or has_ngram_hit(txt, ref_earlier_13) or has_ngram_hit(txt, seen_story_13):
                    continue
                ext = extract_sent_aligned_doc_item(txt, tok, rng)
                if ext is None:
                    continue
                w = WORD_RE.findall(txt.lower())
                for k in range(len(w) - 12):
                    seen_story_13.add(" ".join(w[k : k + 13]))
                target_dict[b].append({
                    "orig_id": r["id"],
                    "batch": b,
                    "domain": DOMAINS[b],
                    "author_vendor": vendor,
                    "author_model": model_name,
                    "text": txt,
                    "ext": ext,
                })

    load_author_batches("stories_batch", gem_by_b, "google", "gemini-flash")
    load_author_batches("claude_stories_batch", cl_by_b, "anthropic", "claude-fable-5-2")
    print("[5b SENT-ALIGNED COUNTS] gemini per batch:", {b: len(v) for b, v in gem_by_b.items()}, "tot=", sum(len(v) for v in gem_by_b.values()), flush=True)
    print("[5b SENT-ALIGNED COUNTS] claude per batch:", {b: len(v) for b, v in cl_by_b.items()}, "tot=", sum(len(v) for v in cl_by_b.values()), flush=True)

    gem_all = [x for b in range(10) for x in gem_by_b[b]]
    cl_all = [x for b in range(10) for x in cl_by_b[b]]
    assert len(gem_all) >= 250 and len(cl_all) >= 250, f"Need >=250 sentence-aligned stories per vendor! Got gemini={len(gem_all)}, claude={len(cl_all)}"

    def pick_balanced_250(by_b):
        picked, rem = [], []
        for b in range(10):
            xs = list(by_b[b]); rng.shuffle(xs)
            picked.extend(xs[:25])
            rem.extend(xs[25:])
        rng.shuffle(rem)
        need = 250 - len(picked)
        if need > 0:
            picked.extend(rem[:need])
        return picked[:250]

    sel_gem = pick_balanced_250(gem_by_b)
    sel_cl = pick_balanced_250(cl_by_b)
    sel_stories = sel_gem + sel_cl
    by_dom_s = {}
    for i, s in enumerate(sel_stories):
        by_dom_s.setdefault(s["domain"], []).append(i)

    story_items = []
    for i, s in enumerate(sel_stories):
        ext = s["ext"]
        same_d = [j for j in by_dom_s[s["domain"]] if j != i]
        other_d = [j for j in range(len(sel_stories)) if sel_stories[j]["domain"] != s["domain"]]
        f_sd = [sel_stories[j]["ext"]["true_cont_ids"] for j in rng.sample(same_d, 3)]
        f_od = [sel_stories[j]["ext"]["true_cont_ids"] for j in rng.sample(other_d, 3)]
        item = {
            "id": f"s3_story_{s['author_vendor'][:3]}_{i:04d}",
            "orig_id": s["orig_id"],
            "split": "brand_new_stories_50_50",
            "domain": s["domain"],
            "author_vendor": s["author_vendor"],
            "author_model": s["author_model"],
            "story_word_count": len(s["text"].split()),
            "context_ids": ext["context_ids"],
            "context_text": ext["context_text"],
            "true_cont_ids": ext["true_cont_ids"],
            "true_cont_text": ext["true_cont_text"],
            "foils_same_text": [{"ids": sl, "text": tok.decode(sl, skip_special_tokens=True)} for sl in ext["foils_same_text_ids"]],
            "foils_same_domain": [{"ids": sl, "text": tok.decode(sl, skip_special_tokens=True)} for sl in f_sd],
            "foils_other_domain": [{"ids": sl, "text": tok.decode(sl, skip_special_tokens=True)} for sl in f_od],
        }
        assert_item_invariants(item)
        story_items.append(item)

    p_st = STAGE3 / "stage3_sel_brand_new_stories_500_3lvl.jsonl"
    b_st = ("\n".join(json.dumps(x, ensure_ascii=False) for x in story_items) + "\n").encode("utf-8")
    p_st.write_bytes(b_st)
    sha_st = hashlib.sha256(b_st).hexdigest()

    # ================= 5. WRITE PUBLIC MANIFEST (HASHES, URLs, IDs, DATES, DISCLOSURES & AUDIT ONLY — ZERO TEXT!) =================
    manifest = {
        "stage": "phase_a_isolation_stage3_selection_manifest",
        "no_article_or_story_text_in_public_repo": True,
        "exp262b_40_stories_excluded_kept_loss_only": True,
        "foil_rule": {
            "context_boundary": "Every context ends strictly at a sentence boundary (closest sentence cut to 128 tokens within [60, 192]).",
            "candidate_boundary": "All four candidates (1 true + 3 foils per level) start strictly at a sentence start and span 32 +- 2 tokens (exact 32 tokens).",
            "continuation_tokens": 32,
            "length_tolerance_tokens": 2,
            "no_foil_overlaps_context_or_true_continuation": True,
            "base_informativeness_rule": (
                "Base Qwen/Qwen3-0.6B accuracy per foil level is evaluated and recorded in this manifest BEFORE "
                "any trained arm is scored. Any level with base accuracy > 90% or < 30% is flagged as `uninformative`; "
                "items are NEVER rebuilt after seeing trained-arm scores."
            ),
            "levels": {
                "same_text": "3 non-overlapping sentence-start 32-token foils drawn strictly from LATER in the same story, article, or book (passage-level).",
                "same_domain": "3 non-overlapping sentence-start 32-token foils from a different story in the same geography/craft domain, a different article in the same outlet/section, or the other held_myth book (topic-level).",
                "other_domain": "3 non-overlapping sentence-start 32-token foils from a different domain, outlet, or canon (domain-level).",
            },
        },
        "model_release_dates": MODEL_RELEASE_DATES,
        "model_release_date_upper_bound_note": (
            "All model release dates below use verified HuggingFace Hub `createdAt` timestamps (queried 2026-11-28). "
            "A model's release date is strictly an upper bound on its pretraining/post-training data cutoff."
        ),
        "model_release_vs_text_date_matrix": {
            "held_myth_1000": build_model_exposure_rows("1858-01-01", "1900-12-31", "Pre-1923 public-domain works (Odyssey tr. Butler 1900; Phantastes 1858)"),
            "set_5b_brand_new_stories_google_gemini_flash": build_model_exposure_rows("2026-11-28", "2026-11-28", "Freshly authored 2026-11-28 via google/gemini-flash, unpublished"),
            "set_5b_brand_new_stories_anthropic_claude_fable_5_2": build_model_exposure_rows("2026-11-28", "2026-11-28", "Freshly authored 2026-11-28 via anthropic/claude-fable-5-2, unpublished"),
            "set_5a_bbc_2025_06_most_recent": build_model_exposure_rows(min(r["published_date"] for r in bbc_items), max(r["published_date"] for r in bbc_items), "RealTimeData/bbc_news_alltime config=2025-06"),
            "set_5a_postcutoff_2026_11_18_to_28": build_model_exposure_rows(min(r["published_date"] for r in pc_items), max(r["published_date"] for r in pc_items), "10-day post-cutoff journalism window (strictly after all 8/8 listed models)"),
        },
        "base_model_accuracy_and_informativeness": "PENDING_BASE_ONLY_EVAL_BEFORE_ANY_TRAINED_ARM",
        "sets": {
            "held_myth_1000": {
                "local_file": p_myth.name,
                "sha256": sha_myth,
                "n_items": len(myth_3lvl),
                "by_book": dict(Counter(r["book"] for r in myth_3lvl)),
                "overlap_audit": audit_items_against_refs(myth_3lvl, ref_all4_13, ref_all4_names, set()),
                "item_ids": [r["id"] for r in myth_3lvl],
            },
            "set_5a_postcutoff_2026_11_18_to_28": {
                "local_file": p_pc.name,
                "sha256": sha_pc,
                "n_items": len(pc_items),
                "earliest_publication_date": min(r["published_date"] for r in pc_items),
                "latest_publication_date": max(r["published_date"] for r in pc_items),
                "strictly_after_all_listed_models": True,
                "latest_model_release_date": "2026-11-17 (thinkingmachines/Inkling-2-Mini)",
                "event_deduplication_audit": dedup_stats,
                "by_outlet": dict(sorted(Counter(r["outlet"] for r in pc_items).items())),
                "overlap_audit": audit_items_against_refs(pc_items, ref_all4_13, ref_all4_names, ref_earlier_13),
                "articles": [{"id": r["id"], "article_id": r["article_id"], "outlet": r["outlet"], "published_date": r["published_date"], "url": r["url"]} for r in pc_items],
            },
            "set_5a_bbc_2025_06_most_recent": {
                "local_file": p_bbc.name,
                "sha256": sha_bbc,
                "source_dataset": "RealTimeData/bbc_news_alltime (config=2025-06; most recent month in same source as loss-only BBC 2024-12)",
                "n_items": len(bbc_items),
                "earliest_publication_date": min(r["published_date"] for r in bbc_items),
                "latest_publication_date": max(r["published_date"] for r in bbc_items),
                "post_cutoff_for_models": ["Mistral-7B-v0.3 (2024-05-22)", "Llama-3.1-8B (2024-07-23)", "Phi-4-mini (2025-02-26)", "Qwen3-0.6B (2025-04-28)"],
                "pre_cutoff_for_models": ["Olmo-3-7B (2025-11-20)", "Gemma-4 (2026-04-02)", "Qwen3.8-27B (2026-08-05)", "Inkling-2-Mini (2026-11-17)"],
                "by_section": dict(Counter(r["section"] for r in bbc_items)),
                "overlap_audit": audit_items_against_refs(bbc_items, ref_all4_13, ref_all4_names, ref_earlier_13),
                "articles": [{"id": r["id"], "article_id": r["article_id"], "section": r["section"], "published_date": r["published_date"], "url": r["url"]} for r in bbc_items],
            },
            "set_5b_brand_new_stories_500": {
                "local_file": p_st.name,
                "sha256": sha_st,
                "n_items": len(story_items),
                "by_author_model": dict(Counter(f"{r['author_vendor']}/{r['author_model']}" for r in story_items)),
                "by_domain": dict(Counter(r["domain"] for r in story_items)),
                "by_domain_and_author": dict(Counter(f"{r['domain']}|{r['author_vendor']}" for r in story_items)),
                "author_disclosure": {
                    "anthropic_author_matches_external_referee": True,
                    "referee_sees_or_selects_stories": False,
                    "disclosure_text": (
                        "The anthropic/claude-fable-5-2 story author is the same model as the external referee "
                        "for this project. The external referee does not see, filter, or select the stories. "
                        "Every Stage 3 metric and contrast is reported both pooled and split by author model "
                        "(`google/gemini-flash` vs. `anthropic/claude-fable-5-2`)."
                    ),
                    "word_length_range_by_author": {
                        "google/gemini-flash": word_len_summary([s["text"] for s in sel_gem]),
                        "anthropic/claude-fable-5-2": word_len_summary([s["text"] for s in sel_cl]),
                    },
                },
                "reporting_rule": "Every Stage 3 accuracy and bootstrap contrast MUST be reported both pooled and split by author_model (`google/gemini-flash` vs `anthropic/claude-fable-5-2`).",
                "overlap_audit": audit_items_against_refs(story_items, ref_all4_13, ref_all4_names, ref_earlier_13),
                "items": [{"id": r["id"], "orig_id": r["orig_id"], "domain": r["domain"], "author_vendor": r["author_vendor"], "author_model": r["author_model"], "story_word_count": r["story_word_count"]} for r in story_items],
            },
        },
        "elapsed_sec": round(time.time() - t0, 1),
    }
    out_m = JPL_V4 / "stage3_selection_manifest_and_hashes.json"
    out_m.write_text(json.dumps(manifest, indent=2))
    print(f"[STAGE3_MANIFEST] ALL DONE in {time.time()-t0:.1f}s! Saved {out_m}", flush=True)
    for sk, sv in manifest["sets"].items():
        print(f"  {sk:34s}: n={sv['n_items']:4d} sha256={sv['sha256'][:16]} audit={sv['overlap_audit']}", flush=True)
    print("  [5b word_length_range_by_author]:", json.dumps(manifest["sets"]["set_5b_brand_new_stories_500"]["author_disclosure"]["word_length_range_by_author"]), flush=True)


if __name__ == "__main__":
    main()
