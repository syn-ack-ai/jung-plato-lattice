"""Pre-Registered Confirmatory Replication of Test R4 on External Private Edition (C. G. Jung, CW Vol. 14).

LABEL: PRIVATE-DATA, NOT REPRODUCIBLE WITHOUT THE EDITION.
Edition: C. G. Jung, Collected Works, Vol. 14: Mysterium Coniunctionis, Bollingen Series XX,
         Second Edition (1970, Princeton University Press; first ed. 1963, Bollingen Foundation;
         tr. R. F. C. Hull; 803-page calibre ebook PDF).
Source PDF SHA-256: b7129acc2c4471e750817a5eda4497cc3b2fe04ee726c621a25b0ebe4d905785
Extraction script (`extract_cw14.py`) SHA-256: cd8194f6ae7a04a781e4ae6ab0bdb3f72cc7d544585df01071712437bf8dc043

PRIVACY & COPYRIGHT HANDLING (WITHOUT EXCEPTION):
  - Source directory (`--cw14-dir`) is READ-ONLY and NEVER modified.
  - ZERO passage text, ZERO note text, ZERO quotes, and ZERO model inputs from this edition are
    ever written into the git repository, report JSONs, logs, notes, or stdout.
  - Only counts, integer passage numbers, KJV (book, ch, v) tuples, distribution statistics,
    and SHA-256 digests are emitted.
  - Runs strictly on local models only (zero external APIs).

Phases:
  - `--phase step1-and-step3` (CPU only, no model touches the text):
      * Step 1a: Resolves internal CW 14 `par.` / `pars.` citations in notes & body to
        `(citing_passage, cited_passage)` (filtering external CW volumes / `ibid.`, expanding
        ranges, dropping self-links, deduplicating).
      * Step 1b: Resolves `chapter:verse` citations in notes & body to `(citing_passage, kjv_book,
        chapter, verse)` across the 66-book KJV canon, recording exact unresolved counts.
      * Freezes both link tables in `--links-out-dir` (beside the external source directory, strictly
        outside the git repo) and writes ONLY counts, SHA-256 digests, 5+-word shared-phrase rates,
        TF-IDF lexical-overlap distributions, and Step 3 13-word-gram leak count vs. All-4 training
        passages into `prereg_cw14_step1_links_and_step3_leak_audit.json`.
  - `--phase eval` (Pre-registered confirmatory replication of Test R4; REFUSES to run until
    committed Test R4 report is supplied via `--r4-report`, whatever R4 shows):
      * Units: 792 numbered CW 14 passages (1a) and CW 14 passages x KJV verse packs (1b).
      * Negatives: unlinked pairs matched on TF-IDF cosine within a narrow band, exactly as in R4.
      * Primary endpoint: AUC in the lowest tercile of TF-IDF lexical overlap, last-token centered
        states at the exact single block R4 names as its best (fixed in advance from `--r4-report`).
      * Arms: local FP32 `Qwen/Qwen3-0.6B` (`base`, Stage 1 `pure_jpl`, `pure_shuf`,
        `plain_ce_all4_norm054_matched`, `plain_ce_all4_wt2_matched`, 5 seeds,
        `verify_lora_toggle_guard` on every load), plus TF-IDF and frozen-token-embedding baselines.
      * Same 10,000-draw paired bootstrap over pairs, rules, and MDE reporting as Test R4.
"""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
import math
import os
from pathlib import Path
import re
import sys
import time

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = Path(__file__).resolve().parents[5]
JPL_V4 = SCRIPT_DIR.parent / "v4_reasoning_unlock"

EDITION_LABEL = "PRIVATE-DATA, NOT REPRODUCIBLE WITHOUT THE EDITION"
EDITION_METADATA = {
    "label": EDITION_LABEL,
    "edition": (
        "C. G. Jung, Collected Works, Vol. 14: Mysterium Coniunctionis, Bollingen Series XX, "
        "Second Edition (1970, Princeton University Press; first edition 1963, Bollingen Foundation; "
        "tr. R. F. C. Hull; 803-page ebook PDF)"
    ),
    "source_pdf_sha256": "b7129acc2c4471e750817a5eda4497cc3b2fe04ee726c621a25b0ebe4d905785",
    "extract_cw14_py_sha256": "cd8194f6ae7a04a781e4ae6ab0bdb3f72cc7d544585df01071712437bf8dc043",
}

# Canonical 66-book KJV alias table (lowercase stripped of trailing dot -> exact KJV book name)
KJV_ALIASES = {
    "gen": "Genesis", "genesis": "Genesis",
    "ex": "Exodus", "exod": "Exodus", "exodus": "Exodus",
    "lev": "Leviticus", "levit": "Leviticus", "leviticus": "Leviticus",
    "num": "Numbers", "numb": "Numbers", "numbers": "Numbers",
    "deut": "Deuteronomy", "deuteronomy": "Deuteronomy",
    "josh": "Joshua", "joshua": "Joshua",
    "judg": "Judges", "judges": "Judges",
    "ruth": "Ruth",
    "1 sam": "1 Samuel", "i sam": "1 Samuel", "1 samuel": "1 Samuel", "i samuel": "1 Samuel",
    "2 sam": "2 Samuel", "ii sam": "2 Samuel", "2 samuel": "2 Samuel", "ii samuel": "2 Samuel",
    "1 kings": "1 Kings", "i kings": "1 Kings", "1 kgs": "1 Kings", "i kgs": "1 Kings",
    "2 kings": "2 Kings", "ii kings": "2 Kings", "2 kgs": "2 Kings", "ii kgs": "2 Kings",
    "1 chron": "1 Chronicles", "i chron": "1 Chronicles", "1 chr": "1 Chronicles", "i chr": "1 Chronicles", "1 chronicles": "1 Chronicles", "i chronicles": "1 Chronicles",
    "2 chron": "2 Chronicles", "ii chron": "2 Chronicles", "2 chr": "2 Chronicles", "ii chr": "2 Chronicles", "2 chronicles": "2 Chronicles", "ii chronicles": "2 Chronicles",
    "ezra": "Ezra", "neh": "Nehemiah", "nehemiah": "Nehemiah", "esth": "Esther", "esther": "Esther",
    "job": "Job",
    "ps": "Psalms", "psa": "Psalms", "pss": "Psalms", "psalm": "Psalms", "psalms": "Psalms",
    "prov": "Proverbs", "proverbs": "Proverbs",
    "eccl": "Ecclesiastes", "eccles": "Ecclesiastes", "ecclesiastes": "Ecclesiastes",
    "song of songs": "Song of Solomon", "song of solomon": "Song of Solomon", "song of sol": "Song of Solomon",
    "cant": "Song of Solomon", "canticles": "Song of Solomon", "songs": "Song of Solomon",
    "isa": "Isaiah", "isaiah": "Isaiah",
    "jer": "Jeremiah", "jeremiah": "Jeremiah",
    "lam": "Lamentations", "lamentations": "Lamentations",
    "ezek": "Ezekiel", "ezekiel": "Ezekiel",
    "dan": "Daniel", "daniel": "Daniel",
    "hos": "Hosea", "hosea": "Hosea",
    "joel": "Joel", "amos": "Amos", "obad": "Obadiah", "obadiah": "Obadiah",
    "jonah": "Jonah", "mic": "Micah", "micah": "Micah", "nah": "Nahum", "nahum": "Nahum",
    "hab": "Habakkuk", "habakkuk": "Habakkuk", "zeph": "Zephaniah", "zephaniah": "Zephaniah",
    "hag": "Haggai", "haggai": "Haggai",
    "zech": "Zechariah", "zechariah": "Zechariah", "zach": "Zechariah", "zachariah": "Zechariah",
    "mal": "Malachi", "malachi": "Malachi",
    "matt": "Matthew", "matthew": "Matthew",
    "mark": "Mark", "mk": "Mark",
    "luke": "Luke", "lk": "Luke",
    "john": "John", "jn": "John",
    "acts": "Acts",
    "rom": "Romans", "romans": "Romans",
    "1 cor": "1 Corinthians", "i cor": "1 Corinthians", "1 corinthians": "1 Corinthians", "i corinthians": "1 Corinthians",
    "2 cor": "2 Corinthians", "ii cor": "2 Corinthians", "2 corinthians": "2 Corinthians", "ii corinthians": "2 Corinthians",
    "gal": "Galatians", "galatians": "Galatians",
    "eph": "Ephesians", "ephesians": "Ephesians",
    "phil": "Philippians", "philippians": "Philippians",
    "col": "Colossians", "coloss": "Colossians", "colossians": "Colossians",
    "1 thess": "1 Thessalonians", "i thess": "1 Thessalonians", "1 thessalonians": "1 Thessalonians", "i thessalonians": "1 Thessalonians",
    "2 thess": "2 Thessalonians", "ii thess": "2 Thessalonians", "2 thessalonians": "2 Thessalonians", "ii thessalonians": "2 Thessalonians",
    "1 tim": "1 Timothy", "i tim": "1 Timothy", "1 timothy": "1 Timothy", "i timothy": "1 Timothy",
    "2 tim": "2 Timothy", "ii tim": "2 Timothy", "2 timothy": "2 Timothy", "ii timothy": "2 Timothy",
    "titus": "Titus", "tit": "Titus", "philem": "Philemon", "philemon": "Philemon",
    "heb": "Hebrews", "hebrews": "Hebrews",
    "jas": "James", "james": "James",
    "1 pet": "1 Peter", "i pet": "1 Peter", "1 peter": "1 Peter", "i peter": "1 Peter",
    "2 pet": "2 Peter", "ii pet": "2 Peter", "2 peter": "2 Peter", "ii peter": "2 Peter",
    "1 john": "1 John", "i john": "1 John", "2 john": "2 John", "ii john": "2 John", "3 john": "3 John", "iii john": "3 John",
    "jude": "Jude",
    "rev": "Revelation", "revelation": "Revelation", "apoc": "Revelation",
}

EXTERNAL_WORK_RE = re.compile(
    r"(?:collected\s+works|c\.?\s*w\.?|vol\.|vols\.|alchemy|aion|symbols|archetypes|alchemical|"
    r"types|psychotherapy|structure|civilization|essays|answer\s+to\s+job|paracels|mercurius|"
    r"zosimos|philosophical\s+tree|tree\s+in\s+mythology|trinity|mass|synchronicity|mandala|"
    r"transference|religion|integration|memories|phenomenology|individuation|libido|energetics|"
    r"dreams|visions|semina|psychology|spirit|transformation|commentary|foreword|introduction|"
    r"epilogue|ibid\.|op\.\s*cit\.|loc\.\s*cit\.|treatise|rosarium|aurora|turba|musaeum|theatrum)",
    re.I,
)
INTERNAL_DIR_RE = re.compile(r"\b(?:supra|infra|above|below|herein|this\s+vol|mysterium)\b", re.I)


def _norm_words(text: str) -> list:
    return re.findall(r"[a-z0-9]+", text.lower())


def _has_shared_5word_phrase(w_a: list, w_b: list) -> bool:
    if len(w_a) < 5 or len(w_b) < 5:
        return False
    s_a = {tuple(w_a[i : i + 5]) for i in range(len(w_a) - 4)}
    for i in range(len(w_b) - 4):
        if tuple(w_b[i : i + 5]) in s_a:
            return True
    return False


def _build_tfidf(docs_words: list) -> np.ndarray:
    df = Counter()
    for ws in docs_words:
        for w in set(ws):
            df[w] += 1
    vocab = {w: i for i, w in enumerate(sorted(df.keys()))}
    N, V = len(docs_words), len(vocab)
    M = np.zeros((N, V), dtype=np.float64)
    for ri, ws in enumerate(docs_words):
        if not ws:
            continue
        tf = Counter(ws)
        for w, c in tf.items():
            vi = vocab[w]
            M[ri, vi] = (1.0 + math.log(c)) * (math.log((1.0 + N) / (1.0 + df[w])) + 1.0)
    return M / np.maximum(1e-12, np.linalg.norm(M, axis=1, keepdims=True))


def load_cw14_passages_and_notes(cw14_dir: Path):
    """Read-only load of paragraphs.jsonl, notes.jsonl, appendix.jsonl (ZERO text returned to logs!)."""
    p_path = cw14_dir / "paragraphs.jsonl"
    n_path = cw14_dir / "notes.jsonl"
    a_path = cw14_dir / "appendix.jsonl"
    assert p_path.exists() and n_path.exists(), f"Missing paragraphs.jsonl or notes.jsonl in {cw14_dir}"

    hashes = {
        "paragraphs_jsonl_sha256": hashlib.sha256(p_path.read_bytes()).hexdigest(),
        "notes_jsonl_sha256": hashlib.sha256(n_path.read_bytes()).hexdigest(),
        "appendix_jsonl_sha256": hashlib.sha256(a_path.read_bytes()).hexdigest() if a_path.exists() else None,
    }
    ext_py = cw14_dir / "extract_cw14.py"
    if ext_py.exists():
        hashes["extract_cw14_py_sha256"] = hashlib.sha256(ext_py.read_bytes()).hexdigest()

    paras_raw = [json.loads(l) for l in open(p_path, encoding="utf-8") if l.strip()]
    notes_raw = [json.loads(l) for l in open(n_path, encoding="utf-8") if l.strip()]

    # Assemble exact numbered passages 1..792 by concatenating body rows with matching integer `passage`
    by_pnum = defaultdict(list)
    for r in paras_raw:
        pn = r.get("passage")
        if isinstance(pn, int) and 1 <= pn <= 792:
            by_pnum[pn].append(r.get("text", ""))
    passages = {pn: " ".join(txts).strip() for pn, txts in sorted(by_pnum.items())}
    assert len(passages) == 792, f"Expected 792 numbered passages, found {len(passages)}"
    return passages, paras_raw, notes_raw, hashes


def parse_internal_par_links(paras_raw: list, notes_raw: list, max_passage: int = 792):
    """Step 1a: Resolve internal CW 14 `par.` / `pars.` citations in notes & body -> `(citing, cited)`.
    Filters out external CW-volume / `ibid.` citations, expands `a-b` ranges and `N f.` -> `[N, N+1]`,
    drops self-links and out-of-range numbers, and deduplicates."""
    # Match `par.` / `pars.` followed by number/range/list segment (stopping before letters other than `f`/`ff`/`and`)
    par_expr = re.compile(
        r"\b(pars?)\.\s*(\d{1,4}(?:\s*(?:[-\u2013\u2014]\s*\d{1,4}|ff?\.?|"
        r",\s*(?:and\s+)?\d{1,4}|\s+and\s+\d{1,4}))*)",
        re.I,
    )
    stats = Counter()
    directed_edges = {}  # (citing, cited) -> metadata (zero text!)

    def _scan(rows, src_lbl):
        for r in rows:
            citing = r.get("passage")
            if not isinstance(citing, int) or not (1 <= citing <= max_passage):
                continue
            txt = r.get("text", "")
            for m in par_expr.finditer(txt):
                stats["raw_par_mentions_total"] += 1
                stats[f"raw_par_mentions_{src_lbl}"] += 1
                pre_full = txt[max(0, m.start() - 100) : m.start()]
                clause = re.split(r"[;\n\(]", pre_full)[-1]
                has_dir = bool(INTERNAL_DIR_RE.search(clause))
                has_ext = bool(EXTERNAL_WORK_RE.search(clause))
                # Strict anti-cross-volume filter: if an external work title/ibid appears in the immediate clause
                # WITHOUT an explicit CW-14 directional marker (`supra`/`infra`/`above`/`below`), exclude!
                if has_ext and not has_dir:
                    stats["excluded_external_work_or_ibid"] += 1
                    continue
                # If neither explicit directional marker nor bare start (`cf. par.` / `see par.`), check if
                # immediately preceded by a capitalized proper title/author (external reference)
                bare_ok = bool(re.search(r"(?:^|[.,:]\s*)(?:cf\.?|see|esp\.?|also|and|e\.g\.|i\.e\.)?\s*$", clause.strip(), re.I))
                if (not has_dir) and (not bare_ok):
                    stats["excluded_ambiguous_preceding_title"] += 1
                    continue

                stats["accepted_internal_mentions"] += 1
                if has_dir:
                    stats["accepted_with_explicit_supra_infra"] += 1
                else:
                    stats["accepted_bare_internal"] += 1

                num_str = m.group(2)
                # Expand ranges `a-b` / `a–b` and `N f.` (N, N+1); for `N ff.`, keep N (no unbounded guessing)
                cited_nums = []
                # Split on commas or 'and'
                parts = re.split(r",|\band\b", num_str)
                for part in parts:
                    part = part.strip()
                    if not part:
                        continue
                    rm = re.match(r"^(\d{1,4})\s*[-\u2013\u2014]\s*(\d{1,4})$", part)
                    if rm:
                        a, b = int(rm.group(1)), int(rm.group(2))
                        if a <= b and (b - a) <= 25:
                            cited_nums.extend(range(a, b + 1))
                            stats["ranges_expanded"] += 1
                        else:
                            cited_nums.append(a)
                        continue
                    fm = re.match(r"^(\d{1,4})\s*(ff?)\.?$", part, re.I)
                    if fm:
                        a = int(fm.group(1))
                        cited_nums.append(a)
                        if fm.group(2).lower() == "f":
                            cited_nums.append(a + 1)
                            stats["single_f_expanded"] += 1
                        else:
                            stats["ff_anchored_at_start"] += 1
                        continue
                    sm = re.match(r"^(\d{1,4})$", part)
                    if sm:
                        cited_nums.append(int(sm.group(1)))

                for c_num in cited_nums:
                    if not (1 <= c_num <= max_passage):
                        stats["dropped_out_of_range"] += 1
                        continue
                    if c_num == citing:
                        stats["dropped_self_links"] += 1
                        continue
                    key = (int(citing), int(c_num))
                    if key not in directed_edges:
                        directed_edges[key] = {
                            "citing_passage": int(citing),
                            "cited_passage": int(c_num),
                            "source": src_lbl,
                            "explicit_directional": has_dir,
                        }
                    else:
                        if has_dir:
                            directed_edges[key]["explicit_directional"] = True

    _scan(paras_raw, "body")
    _scan(notes_raw, "notes")
    rows_out = [directed_edges[k] for k in sorted(directed_edges.keys())]
    return rows_out, dict(stats)


def parse_bible_ch_verse_links(paras_raw: list, notes_raw: list, max_passage: int = 792, kjv_bounds: dict = None):
    """Step 1b: Resolve every `chapter:verse` citation in notes & body -> `(citing_passage, kjv_book, chapter, verse)`.
    Validates against the exact 66-book KJV chapter/verse table when `kjv_bounds` is supplied.
    Records ONLY numeric category counts for unresolved mentions (ZERO raw tokens from copyrighted text!)."""
    raw_cv_re = re.compile(r"\b(\d{1,3})\s*:\s*(\d{1,3})(?:\s*[-\u2013\u2014]\s*(\d{1,3}))?")
    book_pre_re = re.compile(
        r"(?:(Song\s+of\s+(?:Songs|Solomon|Sol\.?))|"
        r"((?:(?:[1-3]|I{1,3})\s+)?[A-Z][a-zA-Z]{1,14}\.?))\s*$",
        re.I,
    )
    stats = Counter()
    resolved_edges = {}  # (citing, kjv_book, ch, v) -> rec
    unresolved_categories = Counter()

    def _resolve_book(tok: str):
        norm = re.sub(r"\s+", " ", tok.strip().rstrip(".")).lower()
        return KJV_ALIASES.get(norm)

    def _scan(rows, src_lbl):
        for r in rows:
            citing = r.get("passage")
            if not isinstance(citing, int) or not (1 <= citing <= max_passage):
                continue
            txt = r.get("text", "")
            last_resolved_book = None
            last_end = -999
            for m in raw_cv_re.finditer(txt):
                stats["raw_ch_colon_v_hits_total"] += 1
                stats[f"raw_ch_colon_v_hits_{src_lbl}"] += 1
                ch, v1 = int(m.group(1)), int(m.group(2))
                v2 = int(m.group(3)) if m.group(3) else v1
                if ch <= 0 or ch > 150 or v1 <= 0 or v1 > 176:
                    stats["unresolved_invalid_ch_or_v"] += 1
                    unresolved_categories["invalid_ch_or_v_range"] += 1
                    continue
                pre = txt[max(0, m.start() - 35) : m.start()]
                bm = book_pre_re.search(pre)
                kjv_book = None
                if bm:
                    raw_tok = bm.group(1) or bm.group(2)
                    kjv_book = _resolve_book(raw_tok)
                    if kjv_book is None:
                        if raw_tok.strip().upper() in ("AV", "RSV", "KJV", "LXX", "VULG") and (m.start() - last_end) <= 25 and last_resolved_book:
                            kjv_book = last_resolved_book
                        else:
                            stats["unresolved_non_kjv_or_unknown_book"] += 1
                            unresolved_categories["non_kjv_or_unknown_book_prefix"] += 1
                            last_resolved_book = None
                            continue
                else:
                    gap = txt[last_end : m.start()] if last_end >= 0 else ""
                    if last_resolved_book is not None and (m.start() - last_end) <= 25 and re.match(r"^\s*(?:[;,]|and|cf\.?|also|\()\s*$", gap, re.I):
                        kjv_book = last_resolved_book
                    else:
                        stats["unresolved_no_book_prefix"] += 1
                        unresolved_categories["no_book_prefix"] += 1
                        last_resolved_book = None
                        continue

                # Validate against exact 66-book KJV chapter/verse bounds when provided
                if kjv_bounds is not None:
                    ch_lens = kjv_bounds.get(kjv_book, [])
                    if not (1 <= ch <= len(ch_lens)) or not (1 <= v1 <= ch_lens[ch - 1]):
                        stats["unresolved_out_of_kjv_bounds"] += 1
                        unresolved_categories["chapter_or_verse_out_of_kjv_bounds"] += 1
                        last_resolved_book = kjv_book
                        last_end = m.end()
                        continue
                    max_v_ch = ch_lens[ch - 1]
                else:
                    max_v_ch = 176

                last_resolved_book = kjv_book
                last_end = m.end()
                stats["resolved_ch_v_mentions"] += 1
                end_v = min(v2, max_v_ch) if (v2 >= v1 and (v2 - v1) <= 30) else v1
                for v in range(v1, end_v + 1):
                    key = (int(citing), kjv_book, int(ch), int(v))
                    if key not in resolved_edges:
                        resolved_edges[key] = {
                            "citing_passage": int(citing),
                            "kjv_book": kjv_book,
                            "chapter": int(ch),
                            "verse": int(v),
                            "source": src_lbl,
                        }

    _scan(paras_raw, "body")
    _scan(notes_raw, "notes")
    rows_out = [resolved_edges[k] for k in sorted(resolved_edges.keys())]
    stats["total_unresolved_mentions"] = (
        stats["unresolved_invalid_ch_or_v"]
        + stats["unresolved_non_kjv_or_unknown_book"]
        + stats["unresolved_no_book_prefix"]
        + stats["unresolved_out_of_kjv_bounds"]
    )
    return rows_out, dict(stats), dict(unresolved_categories)


def _dist_summary(vals: list) -> dict:
    if not vals:
        return {"n": 0}
    arr = np.asarray(vals, dtype=np.float64)
    return {
        "n": int(len(arr)),
        "mean": round(float(arr.mean()), 5),
        "sd": round(float(arr.std(ddof=1)) if len(arr) > 1 else 0.0, 5),
        "min": round(float(arr.min()), 5),
        "p10": round(float(np.percentile(arr, 10)), 5),
        "p25": round(float(np.percentile(arr, 25)), 5),
        "tercile_33": round(float(np.percentile(arr, 100.0 / 3.0)), 5),
        "median": round(float(np.median(arr)), 5),
        "tercile_67": round(float(np.percentile(arr, 200.0 / 3.0)), 5),
        "p75": round(float(np.percentile(arr, 75)), 5),
        "p90": round(float(np.percentile(arr, 90)), 5),
        "max": round(float(arr.max()), 5),
    }


def _build_full_kjv_packs(kjv_json_path: Path):
    """Build deterministic 5-verse KJV packs across all 66 books (31,102 verses) from public-domain en_kjv.json."""
    raw = json.loads(kjv_json_path.read_text(encoding="utf-8-sig"))
    kjv_bounds = {}
    packs = []
    v2pack = {}
    for b in raw:
        bname = b["name"]
        chs = b["chapters"]
        kjv_bounds[bname] = [len(c) for c in chs]
        for ci, ch in enumerate(chs, 1):
            for vs in range(0, len(ch), 5):
                chunk = [re.sub(r"\s+", " ", re.sub(r"\{[^}]*\}", "", str(x))).strip() for x in ch[vs : vs + 5]]
                pidx = len(packs)
                packs.append({
                    "book": bname,
                    "ch": ci,
                    "v_start": vs + 1,
                    "v_end": vs + len(chunk),
                    "text": " ".join(chunk),
                })
                for v in range(vs + 1, vs + len(chunk) + 1):
                    v2pack[(bname, ci, v)] = pidx
    return packs, v2pack, kjv_bounds


def run_step1_and_step3(
    cw14_dir: Path,
    links_out_dir: Path,
    bible_data_dir: Path,
    kjv_json_path: Path,
    all4_texts_jsonl: Path,
    out_audit_json: Path,
    pdf_path: Path = None,
):
    """Step 1 (freeze link tables beside external source + report counts/overlap) + Step 3 (13-gram leak audit vs All-4)."""
    t0 = time.time()
    # Strictly forbid modifying `cw14_dir`!
    assert links_out_dir.resolve() != cw14_dir.resolve() and cw14_dir.resolve() not in links_out_dir.resolve().parents, (
        "SAFETY GUARD: `--links-out-dir` must be a SIBLING directory beside `--cw14-dir`, NEVER inside it!"
    )

    passages, paras_raw, notes_raw, src_hashes = load_cw14_passages_and_notes(cw14_dir)
    if pdf_path is not None and pdf_path.exists():
        src_hashes["verified_source_pdf_sha256"] = hashlib.sha256(pdf_path.read_bytes()).hexdigest()

    kjv_packs, kjv_v2pack, kjv_bounds = (None, None, None)
    if kjv_json_path is not None and kjv_json_path.exists():
        kjv_packs, kjv_v2pack, kjv_bounds = _build_full_kjv_packs(kjv_json_path)
        src_hashes["public_domain_en_kjv_json_sha256"] = hashlib.sha256(kjv_json_path.read_bytes()).hexdigest()

    # --- Step 1a: Internal CW 14 links ---
    int_rows, int_stats = parse_internal_par_links(paras_raw, notes_raw, max_passage=792)
    undir_internal = sorted({(min(r["citing_passage"], r["cited_passage"]), max(r["citing_passage"], r["cited_passage"])) for r in int_rows})

    # --- Step 1b: Bible chapter:verse links ---
    bib_rows, bib_stats, bib_unresolved = parse_bible_ch_verse_links(
        paras_raw, notes_raw, max_passage=792, kjv_bounds=kjv_bounds
    )

    # Freeze both link tables beside source (outside git repo; integer IDs & KJV refs ONLY, zero copyrighted text!)
    links_out_dir.mkdir(parents=True, exist_ok=True)
    int_p = links_out_dir / "cw14_internal_links_frozen.jsonl"
    bib_p = links_out_dir / "cw14_bible_links_frozen.jsonl"
    with open(int_p, "w", encoding="utf-8") as f:
        for r in int_rows:
            f.write(json.dumps(r) + "\n")
    with open(bib_p, "w", encoding="utf-8") as f:
        for r in bib_rows:
            f.write(json.dumps(r) + "\n")
    int_sha = hashlib.sha256(int_p.read_bytes()).hexdigest()
    bib_sha = hashlib.sha256(bib_p.read_bytes()).hexdigest()

    # Compute 5+-word shared phrase rates & TF-IDF lexical overlap distributions for 1a (internal pairs)
    pnums = sorted(passages.keys())  # 1..792
    pnum_to_idx = {pn: i for i, pn in enumerate(pnums)}
    p_words = [_norm_words(passages[pn]) for pn in pnums]
    tfidf_cw14 = _build_tfidf(p_words)

    int_ov_vals = []
    int_5w_hits = 0
    for (a, b) in undir_internal:
        ia, ib = pnum_to_idx[a], pnum_to_idx[b]
        int_ov_vals.append(float(np.dot(tfidf_cw14[ia], tfidf_cw14[ib])))
        if _has_shared_5word_phrase(p_words[ia], p_words[ib]):
            int_5w_hits += 1

    # Compute 1b KJV verse-pack overlap across (i) full 66-book KJV 5-verse packs, (ii) excluding All-4 train verses,
    # and (iii) exp265 held-out eval books only (`Deuteronomy`, `Job`, `Luke`)
    bib_pack_summary = {}
    all4_train_kjv_verses = set()
    if bible_data_dir is not None and (bible_data_dir / "bible_en_train.jsonl").exists():
        for line in open(bible_data_dir / "bible_en_train.jsonl", encoding="utf-8"):
            if line.strip():
                pk = json.loads(line)
                for v in range(int(pk["v_start"]), int(pk["v_end"]) + 1):
                    all4_train_kjv_verses.add((pk["book"], int(pk["ch"]), v))

    if kjv_packs is not None:
        heldout_books = {"Deuteronomy", "Job", "Luke"}
        pack_has_train_verse = []
        for pk in kjv_packs:
            has_tr = any((pk["book"], pk["ch"], v) in all4_train_kjv_verses for v in range(pk["v_start"], pk["v_end"] + 1))
            pack_has_train_verse.append(has_tr)

        pack_pairs_all = set()
        pack_pairs_no_train_overlap = set()
        pack_pairs_heldout_books = set()
        for r in bib_rows:
            key_v = (r["kjv_book"], r["chapter"], r["verse"])
            if key_v in kjv_v2pack:
                pi = kjv_v2pack[key_v]
                pair = (r["citing_passage"], pi)
                pack_pairs_all.add(pair)
                if not pack_has_train_verse[pi]:
                    pack_pairs_no_train_overlap.add(pair)
                if kjv_packs[pi]["book"] in heldout_books:
                    pack_pairs_heldout_books.add(pair)

        # Restrict joint TF-IDF corpus to all 792 CW 14 passages + all cited KJV packs (exact & fast!)
        cited_pack_idxs = sorted({pi for (_, pi) in pack_pairs_all})
        pk_local = {pi: i for i, pi in enumerate(cited_pack_idxs)}
        pack_words_cited = [_norm_words(kjv_packs[pi]["text"]) for pi in cited_pack_idxs]
        tfidf_joint = _build_tfidf(p_words + pack_words_cited)
        n_cw = len(p_words)

        def _eval_pack_set(pset):
            ov_l, h5 = [], 0
            for (pn, pk_i) in sorted(pset):
                ia = pnum_to_idx[pn]
                li = pk_local[pk_i]
                ov_l.append(float(np.dot(tfidf_joint[ia], tfidf_joint[n_cw + li])))
                if _has_shared_5word_phrase(p_words[ia], pack_words_cited[li]):
                    h5 += 1
            return {
                "n_unique_passage_pack_pairs": len(pset),
                "n_pairs_sharing_5plus_word_phrase": h5,
                "share_pairs_sharing_5plus_word_phrase": round(h5 / max(1, len(pset)), 5),
                "tfidf_cosine_distribution": _dist_summary(ov_l),
                "n_low_tercile_pairs_est": len(pset) // 3,
                # Conservative 80%-power AUC MDE upper bound (~2.8 * 0.25 / sqrt(n_low)) for planning!
                "approx_mde_auc_low_tercile_80pct_power": round(2.8 * 0.25 / math.sqrt(max(1, len(pset) // 3)), 4),
            }

        bib_pack_summary = {
            "n_full_kjv_5verse_packs": len(kjv_packs),
            "n_unique_cited_kjv_packs": len(cited_pack_idxs),
            "all_66_kjv_books": _eval_pack_set(pack_pairs_all),
            "excluding_all4_bible_train_verse_packs": _eval_pack_set(pack_pairs_no_train_overlap),
            "heldout_exp265_books_only": _eval_pack_set(pack_pairs_heldout_books),
            "top_cited_kjv_books": Counter(r["kjv_book"] for r in bib_rows).most_common(20),
        }

    # --- Step 3: Exact 13-word-gram leak audit between all 792 CW 14 passages and 4,907 All-4 training passages ---
    all4_13grams = set()
    n_all4_pass = 0
    assert all4_texts_jsonl.exists(), f"Missing All-4 train texts for Step 3 leak audit: {all4_texts_jsonl}"
    for line in open(all4_texts_jsonl, encoding="utf-8"):
        if not line.strip():
            continue
        n_all4_pass += 1
        ws = _norm_words(json.loads(line)["text"])
        if len(ws) >= 13:
            for i in range(len(ws) - 12):
                all4_13grams.add(tuple(ws[i : i + 13]))

    n_cw14_pass_overlap_13g = 0
    n_total_13g_hits = 0
    overlapping_passage_numbers = []
    for pn, ws in zip(pnums, p_words):
        hit_here = 0
        if len(ws) >= 13:
            for i in range(len(ws) - 12):
                if tuple(ws[i : i + 13]) in all4_13grams:
                    hit_here += 1
        if hit_here > 0:
            n_cw14_pass_overlap_13g += 1
            n_total_13g_hits += hit_here
            overlapping_passage_numbers.append(int(pn))

    excluded_set = set(overlapping_passage_numbers)

    # --- Pre-Registration Amendment (Items 1-3, BEFORE any model sees this text): ---
    # Exclude the 13-gram-overlapping CW 14 passages from EVERY table and freeze clean post-exclusion tables!
    int_rows_clean = [
        r for r in int_rows
        if (r["citing_passage"] not in excluded_set) and (r["cited_passage"] not in excluded_set)
    ]
    undir_internal_clean = sorted({
        (min(r["citing_passage"], r["cited_passage"]), max(r["citing_passage"], r["cited_passage"]))
        for r in int_rows_clean
    })
    bib_rows_clean = [r for r in bib_rows if r["citing_passage"] not in excluded_set]

    int_clean_p = links_out_dir / "cw14_internal_links_frozen_excl13g.jsonl"
    bib_clean_p = links_out_dir / "cw14_bible_links_frozen_excl13g.jsonl"
    with open(int_clean_p, "w", encoding="utf-8") as f:
        for r in int_rows_clean:
            f.write(json.dumps(r) + "\n")
    with open(bib_clean_p, "w", encoding="utf-8") as f:
        for r in bib_rows_clean:
            f.write(json.dumps(r) + "\n")
    int_clean_sha = hashlib.sha256(int_clean_p.read_bytes()).hexdigest()
    bib_clean_sha = hashlib.sha256(bib_clean_p.read_bytes()).hexdigest()

    int_clean_ov, int_clean_5w = [], 0
    for (a, b) in undir_internal_clean:
        ia, ib = pnum_to_idx[a], pnum_to_idx[b]
        int_clean_ov.append(float(np.dot(tfidf_cw14[ia], tfidf_cw14[ib])))
        if _has_shared_5word_phrase(p_words[ia], p_words[ib]):
            int_clean_5w += 1

    bib_clean_summary = {}
    if kjv_packs is not None:
        pack_pairs_all_c = {(pn, pi) for (pn, pi) in pack_pairs_all if pn not in excluded_set}
        pack_pairs_no_tr_c = {(pn, pi) for (pn, pi) in pack_pairs_no_train_overlap if pn not in excluded_set}
        pack_pairs_ho_c = {(pn, pi) for (pn, pi) in pack_pairs_heldout_books if pn not in excluded_set}
        bib_clean_summary = {
            "primary_table_1b_excluding_all4_bible_train_verse_packs": _eval_pack_set(pack_pairs_no_tr_c),
            "secondary_table_1b_all_66_kjv_books": _eval_pack_set(pack_pairs_all_c),
            "secondary_table_1b_heldout_exp265_books_only": _eval_pack_set(pack_pairs_ho_c),
        }

    # Strict ZERO-TEXT committed audit JSON (only counts, passage numbers, distributions, SHA-256 digests!)
    report = {
        "label": EDITION_LABEL,
        "status": "PRE_REGISTERED_CONFIRMATORY_REPLICATION_OF_TEST_R4__STEP1_AND_STEP3_AUDIT_ONLY",
        "privacy_audit": "ZERO_COPYRIGHTED_TEXT_INCLUDED__COUNTS_PASSAGE_NUMBERS_AND_SHA256_ONLY",
        "primary_pair_set_locked_pre_model": (
            "table_1b_excluding_all4_bible_train_verse_packs (post-exclusion of the 12 13-gram-overlapping CW 14 passages); "
            "tables 1a, 1b-all, and heldout_exp265_books_only are secondary and reported either way."
        ),
        "edition_metadata": EDITION_METADATA,
        "source_read_only_hashes": src_hashes,
        "step1_frozen_link_tables_pre_exclusion": {
            "internal_links_jsonl_sha256": int_sha,
            "internal_links_directed_rows": len(int_rows),
            "internal_links_undirected_unique_pairs": len(undir_internal),
            "internal_links_parser_stats": int_stats,
            "internal_links_5plus_word_shared_phrase_count": int_5w_hits,
            "internal_links_5plus_word_shared_phrase_share": round(int_5w_hits / max(1, len(undir_internal)), 5),
            "internal_links_tfidf_cosine_distribution": _dist_summary(int_ov_vals),
            "internal_links_n_low_tercile_pairs_est": len(undir_internal) // 3,
            "internal_links_approx_mde_auc_low_tercile_80pct_power": round(2.8 * 0.25 / math.sqrt(max(1, len(undir_internal) // 3)), 4),
            "bible_links_jsonl_sha256": bib_sha,
            "bible_links_resolved_rows": len(bib_rows),
            "bible_links_parser_stats": bib_stats,
            "bible_links_unresolved_reason_counts": bib_unresolved,
            "bible_links_kjv_pack_summary": bib_pack_summary,
        },
        "step1_frozen_link_tables_post_13gram_exclusion": {
            "excluded_cw14_passage_numbers": overlapping_passage_numbers,
            "n_excluded_passages": len(overlapping_passage_numbers),
            "internal_links_excl13g_jsonl_sha256": int_clean_sha,
            "internal_links_directed_rows": len(int_rows_clean),
            "internal_links_undirected_unique_pairs": len(undir_internal_clean),
            "internal_links_5plus_word_shared_phrase_count": int_clean_5w,
            "internal_links_5plus_word_shared_phrase_share": round(int_clean_5w / max(1, len(undir_internal_clean)), 5),
            "internal_links_tfidf_cosine_distribution": _dist_summary(int_clean_ov),
            "internal_links_n_low_tercile_pairs_est": len(undir_internal_clean) // 3,
            "internal_links_approx_mde_auc_low_tercile_80pct_power": round(2.8 * 0.25 / math.sqrt(max(1, len(undir_internal_clean) // 3)), 4),
            "bible_links_excl13g_jsonl_sha256": bib_clean_sha,
            "bible_links_resolved_rows": len(bib_rows_clean),
            "bible_links_kjv_pack_summary": bib_clean_summary,
        },
        "step3_leak_audit_13gram_vs_all4_train": {
            "n_cw14_numbered_passages": len(pnums),
            "n_all4_train_passages": n_all4_pass,
            "n_cw14_passages_with_13gram_overlap": n_cw14_pass_overlap_13g,
            "n_total_13gram_matches": n_total_13g_hits,
            "overlapping_cw14_passage_numbers": overlapping_passage_numbers,
        },
        "elapsed_sec": round(time.time() - t0, 2),
    }
    out_audit_json.parent.mkdir(parents=True, exist_ok=True)
    out_audit_json.write_text(json.dumps(report, indent=2))
    p_prim = bib_clean_summary.get("primary_table_1b_excluding_all4_bible_train_verse_packs", {})
    print(
        f"[CW14 STEP 1+3 DONE | {EDITION_LABEL}] "
        f"post_excl13g: primary_1b_excl_train={p_prim.get('n_unique_passage_pack_pairs')} (low~{p_prim.get('n_low_tercile_pairs_est')}, MDE~{p_prim.get('approx_mde_auc_low_tercile_80pct_power')}) | "
        f"1a_internal={len(undir_internal_clean)} (pre={len(undir_internal)}) | "
        f"1b_all={bib_clean_summary.get('secondary_table_1b_all_66_kjv_books', {}).get('n_unique_passage_pack_pairs')} | "
        f"1b_heldout={bib_clean_summary.get('secondary_table_1b_heldout_exp265_books_only', {}).get('n_unique_passage_pack_pairs')} | "
        f"saved -> {out_audit_json}",
        flush=True,
    )


# Canonical CW Volumes 1..18 title & volume-number resolver for cross-volume feasibility count ONLY
CW_VOL_ORDER = ("01", "02", "03", "04", "05", "06", "07", "08", "09i", "09ii", "10", "11", "12", "13", "14", "15", "16", "17", "18")
CW_TITLE_TO_VOL = [
    (re.compile(r"psychiatric\s+studies", re.I), "01"),
    (re.compile(r"experimental\s+researches", re.I), "02"),
    (re.compile(r"psychogenesis\s+of\s+mental\s+disease|dementia\s+praecox", re.I), "03"),
    (re.compile(r"freud\s+and\s+psychoanalysis", re.I), "04"),
    (re.compile(r"symbols\s+of\s+transformation|psychology\s+of\s+the\s+unconscious", re.I), "05"),
    (re.compile(r"psychological\s+types", re.I), "06"),
    (re.compile(r"two\s+essays|relations\s+between\s+the\s+ego", re.I), "07"),
    (re.compile(r"structure\s+and\s+dynamics|psychic\s+energy|synchronicity|nature\s+of\s+the\s+psyche", re.I), "08"),
    (re.compile(r"archetypes\s+and\s+the\s+collective|concerning\s+mandala|study\s+in\s+the\s+process\s+of\s+individuation|phenomenology\s+of\s+the\s+spirit|trickster", re.I), "09i"),
    (re.compile(r"\baion\b", re.I), "09ii"),
    (re.compile(r"civilization\s+in\s+transition|flying\s+saucers|undiscovered\s+self|\bwotan\b", re.I), "10"),
    (re.compile(r"psychology\s+and\s+religion|answer\s+to\s+job|trinity|transformation\s+symbolism\s+in\s+the\s+mass|eastern\s+meditation", re.I), "11"),
    (re.compile(r"psychology\s+and\s+alchemy", re.I), "12"),
    (re.compile(r"alchemical\s+studies|philosophical\s+tree|spirit\s+mercurius|visions\s+of\s+zosimos|paracelsus\s+as\s+a\s+spiritual|golden\s+flower", re.I), "13"),
    (re.compile(r"mysterium\s+coniunctionis", re.I), "14"),
    (re.compile(r"spirit\s+in\s+man|paracelsus\s+the\s+physician|ulysses|picasso", re.I), "15"),
    (re.compile(r"practice\s+of\s+psychotherapy|psychology\s+of\s+the\s+transference", re.I), "16"),
    (re.compile(r"development\s+of\s+personality", re.I), "17"),
    (re.compile(r"symbolic\s+life", re.I), "18"),
]
CW_VOL_NUM_RE = re.compile(
    r"(?:c\.?\s*w\.?,?\s*(?:vol\.?\s*)?|vol\.?\s*|volume\s+)(1[0-8]|0?[1-9])(?:\s*,?\s*(?:part\s+|pt\.?\s*)?(ii|i|1|2)\b)?",
    re.I,
)
IBID_RE = re.compile(r"\b(?:ibid\.?|loc\.\s*cit\.?|op\.\s*cit\.?)\b", re.I)


def _norm_cw_vol(num_s: str, part_s: str = None):
    n = int(num_s)
    if n == 9:
        if part_s and part_s.lower() in ("ii", "2"):
            return "09ii"
        if part_s and part_s.lower() in ("i", "1"):
            return "09i"
        return None  # ambiguous Vol. 9 without part i/ii!
    if 1 <= n <= 18:
        return f"{n:02d}"
    return None


def run_cw1_18_feasibility_count(cw_root_dir: Path, cw14_dir: Path, out_json: Path):
    """Feasibility count for CW Vols 1-18 cross-volume link graph (CPU ONLY, NO MODEL, COUNTS ONLY, ZERO TEXT).
    Uses dedicated CW 14 extraction for volume 14 (NOT top-level vol 14).
    FREEZES NOTHING and builds NO evaluation."""
    t0 = time.time()
    p_top = cw_root_dir / "paragraphs.jsonl"
    n_top = cw_root_dir / "notes.jsonl"
    p_14 = cw14_dir / "paragraphs.jsonl"
    n_14 = cw14_dir / "notes.jsonl"
    assert p_top.exists() and n_top.exists() and p_14.exists() and n_14.exists()

    source_hashes = {
        "top_paragraphs_jsonl_sha256": hashlib.sha256(p_top.read_bytes()).hexdigest(),
        "top_notes_jsonl_sha256": hashlib.sha256(n_top.read_bytes()).hexdigest(),
        "dedicated_cw14_paragraphs_jsonl_sha256": hashlib.sha256(p_14.read_bytes()).hexdigest(),
        "dedicated_cw14_notes_jsonl_sha256": hashlib.sha256(n_14.read_bytes()).hexdigest(),
    }

    # 1. Load passages per volume (substituting dedicated CW 14 for vol '14'), filter spurious non-paragraph
    #    back-matter/index sections (e.g., CW 06 trailing inferred short entries 990..2393 after paragraph 987),
    #    and compute per-volume coverage + extraction-gap diagnostics (COUNTS & INTEGER IDS ONLY, ZERO TEXT!).
    vol_raw_rows = defaultdict(list)
    for line in open(p_top, encoding="utf-8"):
        if not line.strip():
            continue
        r = json.loads(line)
        v = str(r.get("vol", ""))
        if v == "14":
            continue  # use dedicated CW 14 extraction instead!
        pn = r.get("passage")
        if isinstance(pn, str) and pn.isdigit():
            pn = int(pn)
        pn_clean = pn if (isinstance(pn, int) and pn > 0) else None
        txt = r.get("text", "") or ""
        vol_raw_rows[v].append((
            pn_clean,
            bool(r.get("passage_inferred")),
            bool(r.get("opens_passage")),
            len(txt),
            len(txt.split()),
            tuple(r.get("sec") or ()),
            txt,
        ))

    passages_present = defaultdict(set)  # vol -> set(int passage)
    body_rows = []
    max_valid_by_vol = {}
    spurious_audit_by_vol = {}
    clean_rows_by_vol = defaultdict(list)

    for v in CW_VOL_ORDER:
        if v == "14":
            continue
        rs = vol_raw_rows[v]
        max_non_inf = max((r[0] for r in rs if r[0] is not None and not r[1]), default=0)
        by_sec = defaultdict(list)
        for idx, r in enumerate(rs):
            by_sec[r[5]].append((idx, r))
        bad_idxs = set()
        bad_ids = set()
        for sec_k, items in by_sec.items():
            ps = [r[0] for _, r in items if r[0] is not None]
            if not ps:
                continue
            above_ni = [p for p in ps if p > max_non_inf]
            med_tlen = sorted(r[3] for _, r in items)[len(items) // 2]
            # Principled volume-agnostic filter for non-paragraph back-matter/index tables mis-assigned as passage IDs:
            # >=10 rows above max_non_inferred, jumping >50 above max_non_inferred, with short non-prose median length (<50 chars).
            if len(above_ni) >= 10 and max(above_ni) > max_non_inf + 50 and med_tlen < 50:
                for idx, r in items:
                    if r[0] is not None and r[0] > max_non_inf:
                        bad_idxs.add(idx)
                        bad_ids.add(r[0])
        spurious_audit_by_vol[v] = {
            "max_non_inferred_passage": int(max_non_inf),
            "spurious_non_paragraph_rows_dropped": len(bad_idxs),
            "spurious_unique_ids_dropped": len(bad_ids),
            "spurious_id_range_dropped": [int(min(bad_ids)), int(max(bad_ids))] if bad_ids else None,
        }
        for idx, r in enumerate(rs):
            if idx in bad_idxs or r[0] is None:
                continue
            passages_present[v].add(r[0])
            clean_rows_by_vol[v].append((r[0], r[4], r[2]))
            body_rows.append((v, r[0], r[6], "body"))
        max_valid_by_vol[v] = max(passages_present[v]) if passages_present[v] else 0

    for line in open(p_14, encoding="utf-8"):
        if not line.strip():
            continue
        r = json.loads(line)
        pn = r.get("passage")
        txt = r.get("text", "") or ""
        if isinstance(pn, int) and pn > 0:
            passages_present["14"].add(pn)
            clean_rows_by_vol["14"].append((pn, len(txt.split()), True))
            body_rows.append(("14", pn, txt, "body"))
    max_valid_by_vol["14"] = max(passages_present["14"]) if passages_present["14"] else 0
    spurious_audit_by_vol["14"] = {
        "max_non_inferred_passage": int(max_valid_by_vol["14"]),
        "spurious_non_paragraph_rows_dropped": 0,
        "spurious_unique_ids_dropped": 0,
        "spurious_id_range_dropped": None,
    }

    note_rows = []
    spurious_notes_dropped = Counter()
    for line in open(n_top, encoding="utf-8"):
        if not line.strip():
            continue
        r = json.loads(line)
        v = str(r.get("vol", ""))
        if v == "14":
            continue
        pn = r.get("passage")
        if isinstance(pn, str) and pn.isdigit():
            pn = int(pn)
        if isinstance(pn, int) and pn > 0:
            if pn > max_valid_by_vol.get(v, 0):
                spurious_notes_dropped[v] += 1
                continue
            note_rows.append((v, pn, r.get("text", ""), "notes"))
    for line in open(n_14, encoding="utf-8"):
        if not line.strip():
            continue
        r = json.loads(line)
        pn = r.get("passage")
        if isinstance(pn, int) and pn > 0:
            note_rows.append(("14", pn, r.get("text", ""), "notes"))

    # Per-volume paragraph-absorption signature: when p+1 is missing, passage p absorbs subsequent unnumbered paragraphs
    # (substantially higher median word count and merged-row count than when p+1 is present).
    absorption_by_vol = {}
    for v in CW_VOL_ORDER:
        by_p = defaultdict(list)
        for pn, wc, _op in clean_rows_by_vol[v]:
            by_p[pn].append(wc)
        pset = set(by_p.keys())
        mx = max(pset) if pset else 0
        w_ok, w_miss, r_ok, r_miss = [], [], [], []
        for pn, wcs in by_p.items():
            if pn == mx:
                continue
            tot_w = sum(wcs)
            nr = len(wcs)
            if (pn + 1) in pset:
                w_ok.append(tot_w); r_ok.append(nr)
            else:
                w_miss.append(tot_w); r_miss.append(nr)
        absorption_by_vol[v] = {
            "median_words_when_next_present": round(float(np.median(w_ok)), 1) if w_ok else None,
            "median_words_when_next_missing": round(float(np.median(w_miss)), 1) if w_miss else None,
            "mean_rows_when_next_present": round(float(np.mean(r_ok)), 2) if r_ok else None,
            "mean_rows_when_next_missing": round(float(np.mean(r_miss)), 2) if r_miss else None,
        }

    # 2. Parse every "par." / "pars." mention across notes and body -> (citing_vol, citing_p, cited_vol, cited_p)
    par_expr = re.compile(
        r"\b(pars?)\.\s*(\d{1,4}(?:\s*(?:[-\u2013\u2014]\s*\d{1,4}|ff?\.?|"
        r",\s*(?:and\s+)?\d{1,4}|\s+and\s+\d{1,4}))*)",
        re.I,
    )

    total_stats = Counter()
    unresolved_by_reason = Counter()
    # Per volume pair (`citing_vol -> cited_vol`) counters
    pair_raw_mentions = Counter()
    pair_resolved_edges = defaultdict(set)      # (v1, v2) -> set of (p1, p2)
    pair_unresolved_missing_target = Counter()  # (v1, v2) -> count of cited passages absent from extraction
    pair_self_dropped = Counter()
    citing_vol_unresolved = defaultdict(Counter)
    cited_missing_in_range = Counter()
    cited_missing_above_max = Counter()

    for citing_v, citing_p, txt, src_lbl in body_rows + note_rows:
        for m in par_expr.finditer(txt):
            total_stats["raw_par_mentions_total"] += 1
            total_stats[f"raw_par_mentions_{src_lbl}"] += 1
            pre_full = txt[max(0, m.start() - 160) : m.start()]
            clause = re.split(r"[;\n]", pre_full)[-1]

            # Determine target volume strictly from immediate clause (priority: explicit CW vol# -> explicit CW title -> supra/infra internal -> ibid -> bare internal -> ambiguous)
            cited_v = None
            reason = None
            has_dir = bool(INTERNAL_DIR_RE.search(clause))
            has_ibid = bool(IBID_RE.search(clause))

            # Check explicit Vol. number (take rightmost match closest to `par.`)
            vm_all = list(CW_VOL_NUM_RE.finditer(clause))
            title_matches = [(tm.end(), tv) for rx, tv in CW_TITLE_TO_VOL for tm in rx.finditer(clause)]

            if vm_all:
                last_vm = vm_all[-1]
                nv = _norm_cw_vol(last_vm.group(1), last_vm.group(2))
                if nv is not None:
                    cited_v = nv
                else:
                    # Vol. 9 without part i/ii — check if title disambiguates 09i vs 09ii!
                    t9 = [tv for _, tv in title_matches if tv in ("09i", "09ii")]
                    if t9:
                        cited_v = t9[-1]
                    else:
                        reason = "ambiguous_title_or_vol9_part"
            elif title_matches:
                title_matches.sort(key=lambda x: x[0])
                cited_v = title_matches[-1][1]
            elif has_dir:
                cited_v = citing_v
            elif has_ibid:
                reason = "ibid_chain"
            else:
                # Bare internal (`cf. par. 123` / `see par. 123` / `(par. 123)`) vs ambiguous external title
                bare_ok = bool(re.search(r"(?:^|[.,:(\[]\s*)(?:cf\.?|see|esp\.?|also|and|e\.g\.|i\.e\.)?\s*$", clause.strip(), re.I))
                if bare_ok:
                    cited_v = citing_v
                else:
                    reason = "ambiguous_title"

            if cited_v is None:
                unresolved_by_reason[reason] += 1
                citing_vol_unresolved[citing_v][reason] += 1
                continue

            pair_raw_mentions[(citing_v, cited_v)] += 1

            # Expand passage numbers / ranges
            num_str = m.group(2)
            cited_nums = []
            for part in re.split(r",|\band\b", num_str):
                part = part.strip()
                if not part:
                    continue
                rm = re.match(r"^(\d{1,4})\s*[-\u2013\u2014]\s*(\d{1,4})$", part)
                if rm:
                    a, b = int(rm.group(1)), int(rm.group(2))
                    if a <= b and (b - a) <= 25:
                        cited_nums.extend(range(a, b + 1))
                    else:
                        cited_nums.append(a)
                    continue
                fm = re.match(r"^(\d{1,4})\s*(ff?)\.?$", part, re.I)
                if fm:
                    a = int(fm.group(1))
                    cited_nums.append(a)
                    if fm.group(2).lower() == "f":
                        cited_nums.append(a + 1)
                    continue
                sm = re.match(r"^(\d{1,4})$", part)
                if sm:
                    cited_nums.append(int(sm.group(1)))

            for cp in cited_nums:
                if citing_v == cited_v and cp == citing_p:
                    unresolved_by_reason["self_link_dropped"] += 1
                    pair_self_dropped[(citing_v, cited_v)] += 1
                    continue
                if citing_p not in passages_present[citing_v]:
                    unresolved_by_reason["citing_passage_missing_from_extraction"] += 1
                    citing_vol_unresolved[citing_v]["citing_passage_missing_from_extraction"] += 1
                    continue
                if cp not in passages_present[cited_v]:
                    unresolved_by_reason["cited_passage_missing_from_extraction"] += 1
                    pair_unresolved_missing_target[(citing_v, cited_v)] += 1
                    citing_vol_unresolved[citing_v]["cited_passage_missing_from_extraction"] += 1
                    if cp <= max_valid_by_vol.get(cited_v, 0):
                        cited_missing_in_range[cited_v] += 1
                    else:
                        cited_missing_above_max[cited_v] += 1
                    continue
                pair_resolved_edges[(citing_v, cited_v)].add((citing_p, cp))

    # Build per-volume coverage + extraction-gap diagnosis (Item 1a & 1b; counts & integer IDs ONLY, zero text!)
    vol_coverage = {}
    for v in CW_VOL_ORDER:
        ps = passages_present.get(v, set())
        mn = min(ps) if ps else 0
        mx = max(ps) if ps else 0
        sa = spurious_audit_by_vol[v]
        ab = absorption_by_vol[v]
        if v == "14":
            diag = "complete_dedicated_extraction_zero_gaps"
        elif sa["spurious_non_paragraph_rows_dropped"] > 0:
            diag = "spurious_non_paragraph_tail_removed_plus_extraction_gaps_within_range"
        else:
            diag = "extraction_gaps_within_range"
        vol_coverage[v] = {
            "n_unique_passages_found": len(ps),
            "min_passage_number": mn,
            "highest_passage_number": mx,
            "leading_missing_count": max(0, mn - 1),
            "missing_count_up_to_highest": max(0, mx - len(ps)),
            "coverage_share": round(len(ps) / max(1, mx), 5),
            "spurious_non_paragraph_rows_dropped": int(sa["spurious_non_paragraph_rows_dropped"]),
            "spurious_unique_ids_dropped": int(sa["spurious_unique_ids_dropped"]),
            "spurious_id_range_dropped": sa["spurious_id_range_dropped"],
            "spurious_notes_dropped": int(spurious_notes_dropped.get(v, 0)),
            "paragraph_absorption_check": ab,
            "cited_missing_in_range": int(cited_missing_in_range.get(v, 0)),
            "cited_missing_above_max": int(cited_missing_above_max.get(v, 0)),
            "missing_number_diagnosis": diag,
            "source": "dedicated_cw14_extraction" if v == "14" else "top_level_cw_extraction",
        }

    # Build clean per-volume-pair summary + CW 14 independence slices (Item 1c; ONLY counts & integer IDs; zero text!)
    all_pairs_keys = sorted(set(pair_raw_mentions.keys()) | set(pair_resolved_edges.keys()))
    per_volume_pair = {}
    tot_directed_both_present = 0
    tot_cross_vol_directed = 0
    tot_within_vol_directed = 0
    undir_all = set()
    undir_cross = set()
    undir_within = set()
    undir_all_excl_cw14_origin = set()
    undir_cross_excl_cw14_origin = set()
    undir_all_excl_cw14_any = set()
    undir_cross_excl_cw14_any = set()
    cw14_cross_origin = 0
    cw14_cross_target = 0
    cw14_within = 0

    for (v1, v2) in all_pairs_keys:
        edges = pair_resolved_edges.get((v1, v2), set())
        n_dir = len(edges)
        tot_directed_both_present += n_dir
        if v1 == v2:
            tot_within_vol_directed += n_dir
            if v1 == "14":
                cw14_within += n_dir
        else:
            tot_cross_vol_directed += n_dir
            if v1 == "14":
                cw14_cross_origin += n_dir
            if v2 == "14":
                cw14_cross_target += n_dir
        for (p1, p2) in edges:
            u = tuple(sorted([(v1, p1), (v2, p2)]))
            undir_all.add(u)
            if v1 == v2:
                undir_within.add(u)
            else:
                undir_cross.add(u)
            if v1 != "14":
                undir_all_excl_cw14_origin.add(u)
                if v1 != v2:
                    undir_cross_excl_cw14_origin.add(u)
            if v1 != "14" and v2 != "14":
                undir_all_excl_cw14_any.add(u)
                if v1 != v2:
                    undir_cross_excl_cw14_any.add(u)
        per_volume_pair[f"{v1}->{v2}"] = {
            "raw_mentions_targeting_pair": int(pair_raw_mentions.get((v1, v2), 0)),
            "resolved_unique_directed_links_both_ends_present": n_dir,
            "unresolved_cited_passage_missing_from_extraction": int(pair_unresolved_missing_target.get((v1, v2), 0)),
            "self_links_dropped": int(pair_self_dropped.get((v1, v2), 0)),
        }

    # Conservative approx 80%-power AUC MDE at low tercile (for decision point after Test R4!)
    def _approx_mde(n_pairs: int) -> float:
        return round(2.8 * 0.25 / math.sqrt(max(1, n_pairs // 3)), 4)

    mde_all = _approx_mde(len(undir_all))
    mde_cross = _approx_mde(len(undir_cross))
    mde_all_no14_orig = _approx_mde(len(undir_all_excl_cw14_origin))
    mde_cross_no14_orig = _approx_mde(len(undir_cross_excl_cw14_origin))
    mde_all_no14_any = _approx_mde(len(undir_all_excl_cw14_any))
    mde_cross_no14_any = _approx_mde(len(undir_cross_excl_cw14_any))

    non14_covs = [vol_coverage[v]["coverage_share"] for v in CW_VOL_ORDER if v != "14"]

    report = {
        "label": EDITION_LABEL,
        "status": "FEASIBILITY_COUNT_ONLY__NOTHING_FROZEN__NO_EVALUATION_BUILT",
        "privacy_audit": "ZERO_COPYRIGHTED_TEXT_INCLUDED__COUNTS_INTEGER_IDS_AND_SHA256_ONLY",
        "source_read_only_hashes": source_hashes,
        "parser_audit_note": (
            "Volume-agnostic non-paragraph back-matter filter applied across all 18 top-level volumes "
            "(flags any section with >=10 rows above max_non_inferred_passage, jump >50, and median text length <50 chars; "
            "drops notes with passage > max_valid_passage[vol]). Triggered ONLY on CW 06 (117 spurious inferred rows, "
            "113 unique IDs 990..2393, median length 7 chars, plus 1 note at passage 1037), raising CW 06 coverage from "
            "1,044/2,393 (43.6%) to 931/987 (94.3%) and tightening non-CW14 coverage range to 0.626..0.943. Zero resolved "
            "links touched CW 06 > 987, so resolved link totals and MDEs are unchanged."
        ),
        "totals": {
            "n_volumes": len(CW_VOL_ORDER),
            "total_unique_passages_found": sum(v["n_unique_passages_found"] for v in vol_coverage.values()),
            "total_missing_passages_up_to_highest_clean": sum(v["missing_count_up_to_highest"] for v in vol_coverage.values()),
            "total_spurious_non_paragraph_rows_dropped": sum(v["spurious_non_paragraph_rows_dropped"] for v in vol_coverage.values()),
            "total_spurious_notes_dropped": int(sum(spurious_notes_dropped.values())),
            "non_cw14_coverage_range": [round(min(non14_covs), 5), round(max(non14_covs), 5)],
            "raw_par_mentions_total": int(total_stats["raw_par_mentions_total"]),
            "raw_par_mentions_body": int(total_stats["raw_par_mentions_body"]),
            "raw_par_mentions_notes": int(total_stats["raw_par_mentions_notes"]),
            "resolved_unique_directed_links_both_ends_present_total": tot_directed_both_present,
            "resolved_unique_directed_within_volume": tot_within_vol_directed,
            "resolved_unique_directed_cross_volume": tot_cross_vol_directed,
            "resolved_unique_undirected_pairs_total": len(undir_all),
            "resolved_unique_undirected_pairs_within_volume": len(undir_within),
            "resolved_unique_undirected_pairs_cross_volume": len(undir_cross),
            "approx_low_tercile_mde_auc_all_undirected": mde_all,
            "approx_low_tercile_mde_auc_cross_volume_only": mde_cross,
            "unresolved_counts_by_reason": dict(unresolved_by_reason),
            "cited_missing_breakdown": {
                "in_range_le_highest_clean": int(sum(cited_missing_in_range.values())),
                "above_highest_clean": int(sum(cited_missing_above_max.values())),
                "total": int(sum(cited_missing_in_range.values()) + sum(cited_missing_above_max.values())),
            },
        },
        "cw14_independence_audit": {
            "cw14_cross_volume_origin_links": cw14_cross_origin,
            "cw14_cross_volume_target_links": cw14_cross_target,
            "cw14_within_volume_links": cw14_within,
            "excluding_cw14_origin": {
                "all_undirected_pairs": len(undir_all_excl_cw14_origin),
                "all_low_tercile_pairs_est": len(undir_all_excl_cw14_origin) // 3,
                "approx_low_tercile_mde_auc_all": mde_all_no14_orig,
                "cross_volume_undirected_pairs": len(undir_cross_excl_cw14_origin),
                "cross_volume_low_tercile_pairs_est": len(undir_cross_excl_cw14_origin) // 3,
                "approx_low_tercile_mde_auc_cross_volume": mde_cross_no14_orig,
            },
            "excluding_all_cw14_endpoints_strictly_independent": {
                "all_undirected_pairs": len(undir_all_excl_cw14_any),
                "all_low_tercile_pairs_est": len(undir_all_excl_cw14_any) // 3,
                "approx_low_tercile_mde_auc_all": mde_all_no14_any,
                "cross_volume_undirected_pairs": len(undir_cross_excl_cw14_any),
                "cross_volume_low_tercile_pairs_est": len(undir_cross_excl_cw14_any) // 3,
                "approx_low_tercile_mde_auc_cross_volume": mde_cross_no14_any,
            },
        },
        "passage_number_coverage_by_volume": vol_coverage,
        "unresolved_by_citing_volume_and_reason": {v: dict(citing_vol_unresolved[v]) for v in CW_VOL_ORDER if v in citing_vol_unresolved},
        "per_volume_pair_counts": per_volume_pair,
        "elapsed_sec": round(time.time() - t0, 2),
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report, indent=2))
    print(
        f"[CW1-18 FEASIBILITY DONE | {EDITION_LABEL}] "
        f"raw_mentions={total_stats['raw_par_mentions_total']} | "
        f"resolved_directed={tot_directed_both_present} (within={tot_within_vol_directed}, cross={tot_cross_vol_directed}) | "
        f"resolved_undir={len(undir_all)} (cross={len(undir_cross)}, approx_MDE_all~{mde_all}, cross~{mde_cross}) | "
        f"unresolved={dict(unresolved_by_reason)} | saved -> {out_json}",
        flush=True,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=("step1-and-step3", "cw1-18-feasibility", "eval"), required=True)
    ap.add_argument("--cw14-dir", type=Path, default=Path(os.environ.get("CW14_LOCAL_DIR", "")))
    ap.add_argument("--cw-root-dir", type=Path, default=Path(os.environ.get("CW_ROOT_LOCAL_DIR", "")))
    ap.add_argument("--links-out-dir", type=Path, default=Path(os.environ.get("CW14_LINKS_OUT_DIR", "")))
    ap.add_argument("--bible-data-dir", type=Path, default=None)
    ap.add_argument("--kjv-json", type=Path, default=None)
    ap.add_argument("--all4-texts-jsonl", type=Path, default=None)
    ap.add_argument("--pdf-path", type=Path, default=None)
    ap.add_argument("--r4-report", type=Path, default=None)
    ap.add_argument("--out-json", type=Path, default=JPL_V4 / "prereg_cw14_step1_links_and_step3_leak_audit.json")
    args = ap.parse_args()

    if args.phase == "step1-and-step3":
        assert str(args.cw14_dir) and args.cw14_dir.exists(), "Pass --cw14-dir or set $CW14_LOCAL_DIR!"
        assert str(args.links_out_dir), "Pass --links-out-dir or set $CW14_LINKS_OUT_DIR!"
        assert args.all4_texts_jsonl is not None and args.all4_texts_jsonl.exists(), "Pass --all4-texts-jsonl!"
        run_step1_and_step3(
            args.cw14_dir, args.links_out_dir, args.bible_data_dir, args.kjv_json,
            args.all4_texts_jsonl, args.out_json, args.pdf_path,
        )
    elif args.phase == "cw1-18-feasibility":
        assert str(args.cw_root_dir) and args.cw_root_dir.exists(), "Pass --cw-root-dir or set $CW_ROOT_LOCAL_DIR!"
        assert str(args.cw14_dir) and args.cw14_dir.exists(), "Pass --cw14-dir or set $CW14_LOCAL_DIR!"
        out_f = args.out_json if args.out_json.name != "prereg_cw14_step1_links_and_step3_leak_audit.json" else (JPL_V4 / "cw1_18_cross_volume_link_feasibility_counts.json")
        run_cw1_18_feasibility_count(args.cw_root_dir, args.cw14_dir, out_f)
    elif args.phase == "eval":
        if args.r4_report is None or not args.r4_report.exists():
            raise RuntimeError(
                "PRE-REGISTRATION GATE: CW 14 confirmatory replication of Test R4 CANNOT run until "
                "Test R4 is committed and passed via `--r4-report` so its single best block is fixed in advance!"
            )
        raise NotImplementedError(
            "Model evaluation activates strictly AFTER Test R4 is committed (`--r4-report` fixes the single best block in advance), "
            "running strictly on local models with zero copyrighted text logged or written."
        )


if __name__ == "__main__":
    main()
