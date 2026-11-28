"""Build Public-Domain Formal & Symbolic Logic Corpus (`Exp 266`).

Strictly pre-1923 public-domain foundational classics of formal, Boolean, deductive, causal, and axiomatic
logic — ZERO Python syntax, pure reasoning structure!
  - Train works:
      * William Stanley Jevons — Elementary Lessons in Logic (1870, PG#52281) [Boolean equivalence, truth cases]
      * John Stuart Mill — A System of Logic (1843, PG#27942) [causal elimination, root-cause debugging methods]
      * Lewis Carroll — The Game of Logic (1887, PG#4763) [syllogistic diagrams, quantifier elimination]
      * Bertrand Russell — Mysticism and Logic (1918, PG#25447) & The Problems of Philosophy (1912, PG#5827)
      * Aristotle — Categories (PG#2412) [formal predicates & classification]
      * Rene Descartes — Discourse on the Method (1637, PG#59) [problem decomposition & verification]
      * George Boole — An Investigation of the Laws of Thought (1854, Internet Archive / PG fallback)
  - Locked Zero-Shot Holdout works (NEVER in train!):
      * Lewis Carroll — Symbolic Logic (1896, PG#28696) [multi-premise deduction & negation traps]
      * Baruch Spinoza — Ethics (1677, PG#3800) [strict Euclidean Axioms -> Propositions -> Proofs -> Q.E.D.]
"""
import json
from pathlib import Path
import re
import urllib.request

ROOT = Path(__file__).resolve().parent
RAW_DIR = ROOT / "raw_pd_logic"
DATA_DIR = ROOT / "data"

LOGIC_WORKS = [
    ("jevons_logic", "Elementary Lessons in Logic (Jevons, 1870)", 52281, "boolean_deductive", "train"),
    ("mill_system_of_logic", "A System of Logic (J.S. Mill, 1843)", 27942, "causal_inductive", "train"),
    ("carroll_game_of_logic", "The Game of Logic (Lewis Carroll, 1887)", 4763, "symbolic_syllogism", "train"),
    ("russell_mysticism_logic", "Mysticism and Logic (Bertrand Russell, 1918)", 25447, "mathematical_logic", "train"),
    ("russell_problems_phil", "The Problems of Philosophy (Russell, 1912)", 5827, "epistemic_logic", "train"),
    ("aristotle_categories", "Categories (Aristotle)", 2412, "classical_predicate", "train"),
    ("descartes_method", "Discourse on the Method (Descartes, 1637)", 59, "analytic_method", "train"),
    # STRICT ZERO-SHOT LOCKED HOLDOUTS (NEVER IN TRAIN!)
    ("carroll_symbolic_logic", "Symbolic Logic (Lewis Carroll, 1896)", 28696, "symbolic_syllogism", "eval"),
    ("spinoza_ethics", "Ethics (Spinoza, 1677 — Euclidean Proof Form)", 3800, "axiomatic_proof", "eval"),
]


def strip_gutenberg(text: str) -> str:
    st = re.search(r"\*\*\*\s*START OF (?:THE|THIS) PROJECT GUTENBERG EBOOK.*?\*\*\*", text, flags=re.IGNORECASE | re.DOTALL)
    if st:
        text = text[st.end():]
    en = re.search(r"\*\*\*\s*END OF (?:THE|THIS) PROJECT GUTENBERG EBOOK.*", text, flags=re.IGNORECASE | re.DOTALL)
    if en:
        text = text[:en.start()]
    return text.strip()


def fetch_text(wid: str, gid: int, out_p: Path) -> str:
    if out_p.exists() and out_p.stat().st_size > 10000:
        return out_p.read_text(encoding="utf-8", errors="replace")
    s = str(gid)
    dtree = "/".join(list(s[:-1])) if len(s) > 1 else "0"
    urls = [
        f"https://gutenberg.pglaf.org/cache/epub/{gid}/pg{gid}.txt",
        f"https://gutenberg.pglaf.org/{dtree}/{gid}/{gid}-0.txt",
        f"https://gutenberg.pglaf.org/{dtree}/{gid}/{gid}.txt",
        f"https://www.gutenberg.org/cache/epub/{gid}/pg{gid}.txt",
    ]
    last_err = None
    for url in urls:
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7)"})
            with urllib.request.urlopen(req, timeout=20) as r:
                raw = r.read().decode("utf-8", errors="replace")
            if len(raw) > 10000:
                out_p.write_text(raw, encoding="utf-8")
                return raw
        except Exception as e:
            last_err = e
    raise RuntimeError(f"Failed {wid} PG#{gid}: {last_err}")


def fetch_boole_archive(out_p: Path):
    """Fetch George Boole's public-domain *An Investigation of the Laws of Thought* (1854) from Internet Archive DjVuTXT."""
    if out_p.exists() and out_p.stat().st_size > 50000:
        return out_p.read_text(encoding="utf-8", errors="replace")
    urls = [
        "https://archive.org/download/investigationofl00booluoft/investigationofl00booluoft_djvu.txt",
        "https://archive.org/download/aninvestigationo15114gut/15114-8.txt",
        "https://archive.org/download/laws_of_thought_boole/laws_of_thought_djvu.txt",
    ]
    for url in urls:
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=25) as r:
                raw = r.read().decode("utf-8", errors="replace")
            if len(raw) > 50000:
                out_p.write_text(raw, encoding="utf-8")
                return raw
        except Exception:
            continue
    return None


def chunk_passages(work_id: str, tradition: str, raw_text: str, max_passages: int = 180):
    text = re.sub(r"\r\n?", "\n", raw_text)
    paras = [re.sub(r"\s+", " ", p).strip() for p in re.split(r"\n\s*\n", text)]
    # Keep substantive prose/proof paragraphs (filter OCR junk/tables/headers)
    paras = [
        p for p in paras
        if len(p) >= 65
        and sum(c.isalpha() for c in p) / max(1, len(p)) > 0.65
        and not re.match(r"^(CHAPTER|BOOK|PART|SECTION|LESSON|PROPOSITION|FOOTNOTE|INDEX|CONTENTS|[IVXLCDM]+\.?)\s*$", p.strip())
    ]

    passages, buf, wcnt, start_pi = [], [], 0, 0
    for pi, p in enumerate(paras):
        ws = p.split()
        if not buf:
            start_pi = pi
        buf.append(p); wcnt += len(ws)
        if wcnt >= 155:
            full = "\n\n".join(buf)
            if 110 <= len(full.split()) <= 290:
                passages.append((round(start_pi / max(1, len(paras) - 1), 4), full))
            buf, wcnt = [], 0

    if len(passages) > max_passages:
        idxs = [int(round(i * (len(passages) - 1) / (max_passages - 1))) for i in range(max_passages)]
        passages = [passages[i] for i in sorted(set(idxs))]

    rows = []
    for idx, (arc_pos, full) in enumerate(passages):
        sents = re.split(r"(?<=[.!?;:])\s+", full)
        segs, cur = [], ""
        for s in sents:
            if not s:
                continue
            piece = (s if not cur else " " + s)
            if cur and len((cur + piece).split()) > 34 and len(segs) < 9:
                segs.append(cur + " "); cur = s
            else:
                cur = (cur + " " + s).strip() if cur else s
        if cur:
            segs.append(cur)
        joined = "".join(segs)
        if len(segs) >= 4 and len(joined) >= 320:
            rows.append({
                "id": f"logic_{work_id}_{idx:04d}", "work": f"logic_{work_id}",
                "tradition": tradition, "arc_pos": arc_pos, "text": joined, "segs": segs,
            })
    return rows


def main():
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    tr_rows, ev_rows, stats = [], [], {}

    # Try Boole first!
    boole_raw = fetch_boole_archive(RAW_DIR / "boole_laws_of_thought_1854.txt")
    if boole_raw:
        # Strip front/back matter crudely (middle 82% of book)
        n = len(boole_raw)
        rows = chunk_passages("boole_laws_of_thought", "boolean_algebra", boole_raw[int(0.06 * n):int(0.94 * n)], max_passages=180)
        tr_rows.extend(rows)
        stats["boole_laws_of_thought"] = {"title": "Laws of Thought (Boole, 1854)", "split": "train", "passages": len(rows)}
        print(f"[LOGIC] train | boole_laws_of_thought   (boolean_algebra    ): {len(rows):3d} passages", flush=True)

    for wid, title, gid, trad, split in LOGIC_WORKS:
        try:
            raw = fetch_text(wid, gid, RAW_DIR / f"{wid}_pg{gid}.txt")
        except Exception as e:
            print(f"[LOGIC] WARNING skipping {wid}: {e}", flush=True)
            continue
        clean = strip_gutenberg(raw)
        cap = 150 if split == "eval" else (240 if wid == "mill_system_of_logic" else 160)
        rows = chunk_passages(wid, trad, clean, max_passages=cap)
        (ev_rows if split == "eval" else tr_rows).extend(rows)
        stats[wid] = {"title": title, "gutenberg_id": gid, "tradition": trad, "split": split, "passages": len(rows)}
        print(f"[LOGIC] {split:5s} | {wid:23s} ({trad:19s}): {len(rows):3d} passages", flush=True)

    (DATA_DIR / "logic_train.jsonl").write_text("\n".join(json.dumps(r) for r in tr_rows) + "\n")
    (DATA_DIR / "logic_eval.jsonl").write_text("\n".join(json.dumps(r) for r in ev_rows) + "\n")
    meta = {"n_train": len(tr_rows), "n_eval": len(ev_rows), "works": stats}
    (DATA_DIR / "logic_meta.json").write_text(json.dumps(meta, indent=2))
    print(f"\n[LOGIC] DONE! train={len(tr_rows)} passages | locked zero-shot eval={len(ev_rows)} passages (Carroll Symbolic Logic + Spinoza Ethics)", flush=True)


if __name__ == "__main__":
    main()
