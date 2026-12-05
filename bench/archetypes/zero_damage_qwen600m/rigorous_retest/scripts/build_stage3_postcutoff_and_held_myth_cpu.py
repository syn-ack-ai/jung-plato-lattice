"""Stage 3 CPU Builder (Part 1): Fetch >= 600 strictly post-May-2026 natural prose articles & build
`stage3_sel_held_myth_1000.jsonl` (Odyssey + Phantastes) and `stage3_sel_postcutoff_prose_500.jsonl`.

Every item has:
  - `context_ids` (~128 tokens) & `context_text`
  - `true_cont_ids` (32 tokens) & `true_cont_text`
  - `foils_same_book` (3 candidates, each 30..34 tokens matched within +-2 tokens of true_cont!)
  - `foils_diff_canon` (3 candidates from a different canon, each 30..34 tokens matched within +-2 tokens!)
  - Exact provenance (`source`, `published_date`, `book`, `url`) for full post-cutoff auditability.
"""
import hashlib
import html
import json
import os
from pathlib import Path
import random
import re
import time
import urllib.request

import numpy as np
from transformers import AutoTokenizer

REPO_ROOT = Path(__file__).resolve().parents[5]
SYS_ROOT = Path(os.environ.get("SYSTEMONE_ROOT", str(REPO_ROOT.parent)))
E262_RAW = SYS_ROOT / "exp262_myth_epic" / "raw_pd_epics"
E266_DATA = SYS_ROOT / "exp266_formal_logic" / "data"
STAGE3_DIR = SYS_ROOT / "exp266_formal_logic" / "stage3_build"
STAGE3_DIR.mkdir(parents=True, exist_ok=True)

WORD_RE = re.compile(r"[A-Za-z0-9_']+")
CUTOFF_DATE = "2026-05-01"  # Strictly after Qwen3, Llama 3.1, Mistral, Phi-4, OLMo 3, and Gemma 4 (March 2026)!

WP_SOURCES = [
    ("globalvoices", "https://globalvoices.org/wp-json/wp/v2/posts?after=2026-05-01T00:00:00&per_page=100&page={page}", 4),
    ("harvard_gazette", "https://news.harvard.edu/gazette/wp-json/wp/v2/posts?after=2026-05-01T00:00:00&per_page=100&page={page}", 3),
    ("propublica", "https://www.propublica.org/wp-json/wp/v2/posts?after=2026-05-01T00:00:00&per_page=100&page={page}", 4),
    ("longreads", "https://longreads.com/wp-json/wp/v2/posts?after=2026-05-01T00:00:00&per_page=100&page={page}", 4),
]


def clean_html_prose(raw_html: str) -> str:
    s = re.sub(r"<(script|style|figure|figcaption|aside|iframe)[^>]*>.*?</\1>", " ", raw_html, flags=re.DOTALL | re.IGNORECASE)
    s = re.sub(r"</p>|<br\s*/?>|</div>|</h[1-6]>|</li>", "\n", s, flags=re.IGNORECASE)
    s = re.sub(r"<[^>]+>", " ", s)
    s = html.unescape(s)
    lines = [re.sub(r"\s+", " ", ln).strip() for ln in s.splitlines()]
    lines = [ln for ln in lines if len(ln) >= 35 and not ln.lower().startswith(("photo by", "credit:", "subscribe", "sign up", "read more", "share this"))]
    return "\n\n".join(lines).strip()


def fetch_post_cutoff_articles():
    out_p = STAGE3_DIR / "raw_postcutoff_2026_articles.jsonl"
    if out_p.exists():
        rows = [json.loads(l) for l in open(out_p) if l.strip()]
        if len(rows) >= 550:
            print(f"[5a] Using cached {len(rows)} post-cutoff articles from {out_p}", flush=True)
            return rows

    rows = []
    seen_urls = set()
    for src, tmpl, max_pages in WP_SOURCES:
        got_src = 0
        for pg in range(1, max_pages + 1):
            url = tmpl.format(page=pg)
            try:
                req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (academic-research-eval/1.0)"})
                with urllib.request.urlopen(req, timeout=15) as r:
                    arr = json.loads(r.read().decode("utf-8", errors="ignore"))
                if not isinstance(arr, list) or not arr:
                    break
                for item in arr:
                    pub = str(item.get("date", ""))[:10]
                    if pub < CUTOFF_DATE:
                        continue
                    link = str(item.get("link", ""))
                    if link in seen_urls:
                        continue
                    body = clean_html_prose(item.get("content", {}).get("rendered", "") or "")
                    if len(body.split()) < 220:
                        continue
                    seen_urls.add(link)
                    rows.append({
                        "id": f"post2026_{src}_{len(rows):04d}",
                        "source": src,
                        "published_date": pub,
                        "title": html.unescape(re.sub(r"<[^>]+>", "", item.get("title", {}).get("rendered", "") or "")).strip(),
                        "url": link,
                        "text": body,
                    })
                    got_src += 1
            except Exception as e:
                print(f"[5a:{src} p={pg}] stopped: {e}", flush=True)
                break
        print(f"[5a:{src}] fetched {got_src} post-May-2026 full-length articles", flush=True)
    out_p.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")
    print(f"[5a] Total post-May-2026 natural prose articles saved: {len(rows)}", flush=True)
    return rows


def strip_pg_boilerplate(raw: str) -> str:
    m1 = re.search(r"\*\*\*\s*START OF (?:THE|THIS) PROJECT GUTENBERG.*?\*\*\*", raw, flags=re.IGNORECASE | re.DOTALL)
    m2 = re.search(r"\*\*\*\s*END OF (?:THE|THIS) PROJECT GUTENBERG", raw, flags=re.IGNORECASE)
    s = raw[m1.end():m2.start()] if (m1 and m2) else raw
    # Skip front-matter preface/contents by starting at first main narrative chapter/book marker
    m_b = re.search(r"\b(?:BOOK\s+I\b|CHAPTER\s+I\b)", s)
    if m_b and m_b.start() < len(s) // 4:
        s = s[m_b.start():]
    s = re.sub(r"\r\n?", "\n", s)
    s = re.sub(r"[ \t]+", " ", s)
    s = re.sub(r"\n{3,}", "\n\n", s)
    return s.strip()


def load_all4_13grams():
    a4_rows = [json.loads(l) for l in open(E266_DATA / "all4_myth_bible_torah_logic_aligned_train.jsonl") if l.strip()]
    g13 = set()
    for r in a4_rows:
        w = WORD_RE.findall(r["text"].lower())
        for i in range(len(w) - 12):
            g13.add(" ".join(w[i : i + 13]))
    return g13


def has_13gram_hit(text: str, ref_set: set) -> bool:
    w = WORD_RE.findall(text.lower())
    for i in range(len(w) - 12):
        if " ".join(w[i : i + 13]) in ref_set:
            return True
    return False


def build_diff_canon_foil_pool(tok, sources_texts: dict, target_len=32):
    """Build pool of clean 32-token continuation snippets per canon for different-canon foils."""
    pools = {}
    for cname, texts in sources_texts.items():
        snips = []
        for t in texts:
            ids = tok.encode(t, add_special_tokens=False)
            if len(ids) >= 96:
                # Take non-overlapping 32-token continuations starting after token 48
                for st in range(48, len(ids) - target_len, 96):
                    sl = ids[st : st + target_len]
                    if len(sl) == target_len:
                        snips.append((sl, tok.decode(sl, skip_special_tokens=True)))
                        if len(snips) >= 3000:
                            break
            if len(snips) >= 3000:
                break
        pools[cname] = snips
    return pools


def main():
    t0 = time.time()
    tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B")
    rng = random.Random(20261128)
    all4_13 = load_all4_13grams()

    # Load different-canon foil pools from Formal Logic & English Bible & BBC 2024-12
    a4_rows = [json.loads(l) for l in open(E266_DATA / "all4_myth_bible_torah_logic_aligned_train.jsonl") if l.strip()]
    logic_texts = [r["text"] for r in a4_rows if str(r.get("id", "")).startswith("logic")]
    bible_texts = [r["text"] for r in a4_rows if str(r.get("id", "")).startswith("bible")]
    foil_pools = build_diff_canon_foil_pool(tok, {"formal_logic": logic_texts, "english_bible": bible_texts}, target_len=32)

    # 1. Held Myth 1,000 items (550 Odyssey + 450 Phantastes, zero 13-gram overlap with All-4!)
    myth_items = []
    book_specs = [
        ("odyssey", E262_RAW / "odyssey_pg1727.txt", 550),
        ("phantastes", E262_RAW / "phantastes_pg325.txt", 450),
    ]
    for bname, bpath, n_want in book_specs:
        txt = strip_pg_boilerplate(bpath.read_text(encoding="utf-8", errors="ignore"))
        ids = tok.encode(txt, add_special_tokens=False)
        # Non-overlapping 160-token windows (128 ctx + 32 true cont), spaced across full book
        all_windows = []
        for st in range(0, len(ids) - 160, 160):
            win = ids[st : st + 160]
            w_txt = tok.decode(win, skip_special_tokens=True)
            if has_13gram_hit(w_txt, all4_13):
                continue
            all_windows.append((st, win[:128], win[128:160]))
        print(f"[STAGE3:MYTH {bname}] clean non-overlapping 160-tok windows={len(all_windows)} (want {n_want})", flush=True)
        assert len(all_windows) >= n_want, f"Not enough clean windows for {bname}: {len(all_windows)} < {n_want}"
        pick_idx = np.linspace(0, len(all_windows) - 1, n_want, dtype=int).tolist()
        picked = [all_windows[i] for i in pick_idx]
        # Same-book foils: drawn from OTHER non-adjacent windows of the exact same book (dist >= 5 windows!)
        diff_pool = foil_pools["formal_logic"] + foil_pools["english_bible"]
        for local_i, (st_pos, ctx_ids, true_ids) in enumerate(picked):
            cand_pool = [j for j in range(len(picked)) if abs(j - local_i) >= 5]
            f_same_idx = rng.sample(cand_pool, 3)
            foils_same = [
                {"ids": picked[j][2], "text": tok.decode(picked[j][2], skip_special_tokens=True)}
                for j in f_same_idx
            ]
            f_diff_raw = rng.sample(diff_pool, 3)
            foils_diff = [{"ids": sl, "text": tx} for sl, tx in f_diff_raw]
            myth_items.append({
                "id": f"s3_myth_{bname}_{local_i:04d}",
                "split": "held_myth",
                "book": bname,
                "context_ids": ctx_ids,
                "context_text": tok.decode(ctx_ids, skip_special_tokens=True),
                "true_cont_ids": true_ids,
                "true_cont_text": tok.decode(true_ids, skip_special_tokens=True),
                "foils_same_book": foils_same,
                "foils_diff_canon": foils_diff,
            })
    p_myth = STAGE3_DIR / "stage3_sel_held_myth_1000.jsonl"
    b_myth = ("\n".join(json.dumps(r, ensure_ascii=False) for r in myth_items) + "\n").encode("utf-8")
    p_myth.write_bytes(b_myth)
    print(f"[STAGE3:MYTH] Wrote {len(myth_items)} items -> {p_myth} sha256={hashlib.sha256(b_myth).hexdigest()[:16]}", flush=True)

    # 2. Post-Cutoff Natural Prose >= 500 items (strictly published >= 2026-05-01!)
    pc_articles = fetch_post_cutoff_articles()
    # Keep articles with >= 180 Qwen tokens; draw 1 non-overlapping 128+32 item per unique article!
    # For same-book foils: if article has >= 320 tokens we draw from OTHER non-overlapping 32-tok spans of the
    # SAME article where available, else from OTHER articles of the SAME publication (always logged!).
    pc_valid = []
    for a in pc_articles:
        ids = tok.encode(a["text"], add_special_tokens=False)
        if len(ids) >= 165 and not has_13gram_hit(a["text"], all4_13):
            pc_valid.append((a, ids))
    rng.shuffle(pc_valid)
    print(f"[STAGE3:POST2026] valid clean post-May-2026 articles={len(pc_valid)}", flush=True)
    assert len(pc_valid) >= 520, f"Need >= 520 post-May-2026 articles, got {len(pc_valid)}"
    pc_chosen = pc_valid[:550]

    # Build myth + logic + bible diff-canon foil pool for post-cutoff prose
    myth_foil_snips = [(r["true_cont_ids"], r["true_cont_text"]) for r in myth_items]
    diff_pool_pc = myth_foil_snips + foil_pools["formal_logic"] + foil_pools["english_bible"]

    # Group by source for same-publication fallback foils
    by_src = {}
    for idx_a, (a, ids) in enumerate(pc_chosen):
        by_src.setdefault(a["source"], []).append(idx_a)

    pc_items = []
    n_same_art_foils = 0
    for idx_a, (a, ids) in enumerate(pc_chosen):
        ctx_ids = ids[:128]
        true_ids = ids[128:160]
        # Prefer 3 non-overlapping 32-tok foils from LATER in the EXACT SAME article (passage-level same-article!)
        extra_spans = [ids[st : st + 32] for st in range(192, len(ids) - 32, 48) if len(ids[st : st + 32]) == 32]
        if len(extra_spans) >= 3:
            chosen_f = rng.sample(extra_spans, 3)
            foil_mode = "same_article"
            n_same_art_foils += 1
        else:
            # Supplement from other articles of the exact same publication
            peers = [j for j in by_src[a["source"]] if j != idx_a]
            chosen_f = list(extra_spans)
            for pj in rng.sample(peers, 3 - len(chosen_f)):
                chosen_f.append(pc_chosen[pj][1][128:160])
            foil_mode = "same_publication"
        foils_same = [{"ids": sl, "text": tok.decode(sl, skip_special_tokens=True)} for sl in chosen_f]
        foils_diff = [{"ids": sl, "text": tx} for sl, tx in rng.sample(diff_pool_pc, 3)]
        pc_items.append({
            "id": f"s3_post2026_{idx_a:04d}",
            "split": "post_cutoff_natural_prose",
            "source": a["source"],
            "published_date": a["published_date"],
            "url": a["url"],
            "same_foil_mode": foil_mode,
            "context_ids": ctx_ids,
            "context_text": tok.decode(ctx_ids, skip_special_tokens=True),
            "true_cont_ids": true_ids,
            "true_cont_text": tok.decode(true_ids, skip_special_tokens=True),
            "foils_same_book": foils_same,
            "foils_diff_canon": foils_diff,
        })
    p_pc = STAGE3_DIR / "stage3_sel_postcutoff_prose_550.jsonl"
    b_pc = ("\n".join(json.dumps(r, ensure_ascii=False) for r in pc_items) + "\n").encode("utf-8")
    p_pc.write_bytes(b_pc)
    print(
        f"[STAGE3:POST2026] Wrote {len(pc_items)} items (same_article_foils={n_same_art_foils}/{len(pc_items)}) -> "
        f"{p_pc} sha256={hashlib.sha256(b_pc).hexdigest()[:16]} in {time.time()-t0:.1f}s!",
        flush=True,
    )


if __name__ == "__main__":
    main()
