"""Build a Clean Public-Domain Mythic Epics Corpus (or Ingest Any Local --corpus-dir).

Default mode downloads 8 strictly U.S. public-domain mythic epics from Project Gutenberg
(all pre-1923: Beowulf, Volsunga Saga, Kalevala, Le Morte d'Arthur, Odyssey, Iliad,
William Morris's The Well at the World's End, and George MacDonald's Phantastes) —
splitting strictly BY WORK for zero-leakage cross-myth OOF evaluation.

Generic local mode (`--corpus-dir /path/to/dir`) ingests any local `.txt` or `.pdf` files
strictly for local geometric analysis (never prints verbatim text, never copies into git).
"""
import argparse
import hashlib
import json
from pathlib import Path
import random
import re
import urllib.request

ROOT = Path(__file__).resolve().parent
RAW_DIR = ROOT / "raw_pd_epics"
DATA_DIR = ROOT / "data"

# Strictly pre-1923 U.S. public-domain mythic epics (Tolkien's direct mythic sources)
PUBLIC_DOMAIN_EPICS = [
    ("beowulf", "Beowulf (Gummere)", 16328, "norse_germanic"),
    ("volsunga_saga", "Volsunga Saga (Morris & Magnusson)", 1152, "norse_germanic"),
    ("kalevala", "The Kalevala (Crawford)", 5186, "finnic"),
    ("morte_darthur", "Le Morte d'Arthur Vol. 1 (Malory)", 1251, "arthurian"),
    ("odyssey", "The Odyssey (Butler)", 1727, "greek"),
    ("iliad", "The Iliad (Butler)", 2199, "greek"),
    ("well_worlds_end", "The Well at the World's End (William Morris)", 169, "fantasy_myth"),
    ("phantastes", "Phantastes (George MacDonald)", 325, "fantasy_myth"),
]


def strip_gutenberg_boilerplate(text: str) -> str:
    st = re.search(r"\*\*\*\s*START OF (?:THE|THIS) PROJECT GUTENBERG EBOOK.*?\*\*\*", text, flags=re.IGNORECASE | re.DOTALL)
    if st:
        text = text[st.end():]
    en = re.search(r"\*\*\*\s*END OF (?:THE|THIS) PROJECT GUTENBERG EBOOK.*", text, flags=re.IGNORECASE | re.DOTALL)
    if en:
        text = text[:en.start()]
    return text.strip()


def fetch_gutenberg_text(gid: int, out_path: Path) -> str:
    if out_path.exists() and out_path.stat().st_size > 10000:
        return out_path.read_text(encoding="utf-8", errors="replace")
    s = str(gid)
    dtree = "/".join(list(s[:-1])) if len(s) > 1 else "0"
    urls = [
        f"https://gutenberg.pglaf.org/cache/epub/{gid}/pg{gid}.txt",
        f"https://gutenberg.pglaf.org/{dtree}/{gid}/{gid}-0.txt",
        f"https://gutenberg.pglaf.org/{dtree}/{gid}/{gid}.txt",
        f"https://gutenberg.pglaf.org/{dtree}/{gid}/{gid}-8.txt",
        f"https://www.gutenberg.org/cache/epub/{gid}/pg{gid}.txt",
    ]
    last_err = None
    for url in urls:
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7)"})
            with urllib.request.urlopen(req, timeout=20) as resp:
                raw = resp.read().decode("utf-8", errors="replace")
            if len(raw) > 10000:
                out_path.write_text(raw, encoding="utf-8")
                return raw
        except Exception as e:
            last_err = e
    raise RuntimeError(f"Failed to download Gutenberg ID {gid}: {last_err}")


def read_local_file(p: Path) -> str:
    if p.suffix.lower() == ".pdf":
        try:
            import pypdf
            reader = pypdf.PdfReader(str(p))
            return "\n\n".join((pg.extract_text() or "") for pg in reader.pages)
        except ImportError:
            import fitz  # PyMuPDF fallback
            doc = fitz.open(str(p))
            return "\n\n".join(pg.get_text("text") for pg in doc)
    return p.read_text(encoding="utf-8", errors="replace")


def chunk_into_passages(work_id: str, tradition: str, raw_text: str, max_passages: int = 240, seed: int = 262):
    """Split work into ~150-240 word narrative passages with sentence-boundary segments (6-10 segs)."""
    text = re.sub(r"\r\n?", "\n", raw_text)
    paras = [re.sub(r"\s+", " ", p).strip() for p in re.split(r"\n\s*\n", text)]
    paras = [p for p in paras if len(p) >= 60 and not re.match(r"^(CHAPTER|BOOK|CANTO|PART|RUNE|[IVXLCDM]+\.?)\b", p.strip())]

    # Group consecutive paragraphs into ~160-240 word passages (tracking normalized arc position 0..1!)
    passages = []
    buf, wcnt, start_pi = [], 0, 0
    for pi, p in enumerate(paras):
        ws = p.split()
        if not buf:
            start_pi = pi
        buf.append(p)
        wcnt += len(ws)
        if wcnt >= 165:
            full = "\n\n".join(buf)
            if 120 <= len(full.split()) <= 310:
                arc_pos = round(start_pi / max(1, len(paras) - 1), 4)
                passages.append((arc_pos, full))
            buf, wcnt = [], 0

    # Evenly sample across the full narrative arc (beginning -> middle -> climax -> return)
    if len(passages) > max_passages:
        idxs = [int(round(i * (len(passages) - 1) / (max_passages - 1))) for i in range(max_passages)]
        passages = [passages[i] for i in sorted(set(idxs))]

    rows = []
    for idx, (arc_pos, full) in enumerate(passages):
        # Split on sentence boundaries for clean cross-tokenizer alignment
        sents = re.split(r"(?<=[.!?;:])\s+", full)
        segs, cur = [], ""
        for s in sents:
            if not s:
                continue
            piece = (s if not cur else " " + s)
            if cur and len((cur + piece).split()) > 34 and len(segs) < 9:
                segs.append(cur + " ")
                cur = s
            else:
                cur = (cur + " " + s).strip() if cur else s
        if cur:
            segs.append(cur)
        # Re-normalize `text` to exact concatenation of segs
        joined = "".join(segs)
        if len(segs) >= 4 and len(joined) >= 350:
            rows.append({
                "id": f"{work_id}_{idx:04d}",
                "work": work_id,
                "tradition": tradition,
                "arc_pos": arc_pos,
                "text": joined,
                "segs": segs,
            })
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus-dir", type=str, default="", help="Optional local folder of .txt/.pdf files (stays strictly local).")
    ap.add_argument("--out-dir", type=str, default=str(DATA_DIR))
    ap.add_argument("--max-per-work", type=int, default=220)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    RAW_DIR.mkdir(parents=True, exist_ok=True)

    all_rows = []
    work_stats = {}

    if args.corpus_dir:
        cdir = Path(args.corpus_dir)
        files = sorted([p for p in cdir.iterdir() if p.suffix.lower() in (".txt", ".pdf") and p.is_file()])
        assert files, f"No .txt or .pdf files found in {cdir}"
        for fp in files:
            wid = re.sub(r"[^a-z0-9_]+", "_", fp.stem.lower()).strip("_")[:40]
            txt = read_local_file(fp)
            rows = chunk_into_passages(wid, "local_myth", txt, max_passages=args.max_per_work)
            all_rows.extend(rows)
            work_stats[wid] = len(rows)
            print(f"[MYTH] Local work '{wid}': {len(rows)} passages (text kept strictly local)", flush=True)
    else:
        for wid, title, gid, trad in PUBLIC_DOMAIN_EPICS:
            raw_p = RAW_DIR / f"{wid}_pg{gid}.txt"
            raw = fetch_gutenberg_text(gid, raw_p)
            clean = strip_gutenberg_boilerplate(raw)
            rows = chunk_into_passages(wid, trad, clean, max_passages=args.max_per_work)
            all_rows.extend(rows)
            work_stats[wid] = {"title": title, "gutenberg_id": gid, "tradition": trad, "passages": len(rows)}
            print(f"[MYTH] PD epic '{wid}' (PG#{gid}, {trad}): {len(rows)} passages", flush=True)

    # Split strictly BY WORK when >= 4 works (e.g., hold out 2 complete works: odyssey + phantastes),
    # or by contiguous book-sections when < 4 works (e.g., a single multi-part local book -> 80/20 contiguous split!).
    works = sorted(set(r["work"] for r in all_rows))
    if not args.corpus_dir and "odyssey" in works and "phantastes" in works:
        eval_works = {"odyssey", "phantastes"}
        tr_rows = [r for r in all_rows if r["work"] not in eval_works]
        ev_rows = [r for r in all_rows if r["work"] in eval_works]
        split_mode = "work_disjoint (eval=odyssey+phantastes)"
    elif len(works) >= 4:
        rng = random.Random(262)
        ws = list(works); rng.shuffle(ws)
        eval_works = set(ws[: max(1, len(ws) // 4)])
        tr_rows = [r for r in all_rows if r["work"] not in eval_works]
        ev_rows = [r for r in all_rows if r["work"] in eval_works]
        split_mode = f"work_disjoint (eval={sorted(eval_works)})"
    else:
        # Single/few works: contiguous 80/20 chapter-block split (zero passage overlap)
        tr_rows, ev_rows = [], []
        for w in works:
            wr = [r for r in all_rows if r["work"] == w]
            cut = int(0.80 * len(wr))
            tr_rows.extend(wr[:cut])
            ev_rows.extend(wr[cut:])
        split_mode = "contiguous_80_20_section_split"

    (out_dir / "myth_train.jsonl").write_text("\n".join(json.dumps(r) for r in tr_rows) + "\n")
    (out_dir / "myth_eval.jsonl").write_text("\n".join(json.dumps(r) for r in ev_rows) + "\n")
    meta = {
        "source": "local_corpus_dir" if args.corpus_dir else "project_gutenberg_public_domain",
        "split_mode": split_mode,
        "n_train": len(tr_rows),
        "n_eval": len(ev_rows),
        "works": work_stats,
    }
    (out_dir / "myth_corpus_meta.json").write_text(json.dumps(meta, indent=2))
    print(f"[MYTH] SAVED train={len(tr_rows)} eval={len(ev_rows)} ({split_mode})", flush=True)


if __name__ == "__main__":
    main()
