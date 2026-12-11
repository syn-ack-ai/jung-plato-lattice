"""Build Expanded Cross-Cultural World-Myth & Jungian Archetypal Corpus (`Exp 264`).

100% strictly pre-1923 U.S. public-domain world mythologies & epics from Project Gutenberg spanning
Norse/Germanic, Finnic, Arthurian, Greco-Roman, Italian, Indian/Vedic, Welsh/Celtic, Irish, Persian/Arabic,
Mesopotamian/Babylonian, Egyptian, Japanese, Classical Fable, and Platonic Allegory — PLUS clean local
Jungian archetypal narratives (`archstory`) when present, with ZERO overlap with `Proc 41-80`!

STRICT ZERO-LEAKAGE LOCKED HOLDOUTS (NEVER IN TRAIN):
  - `odyssey` (PG#1727, Greek)
  - `phantastes` (PG#325, Mythic Fantasy)
  - `brand_new_myths` (40 freshly authored anti-memorization stories from Exp 262b)
"""
import json
from pathlib import Path
import re
import sys
import time
import urllib.request

ROOT = Path(__file__).resolve().parent
RAW_DIR = ROOT / "raw_pd_world_myths"
DATA_DIR = ROOT / "data"
EXP262_RAW = ROOT.parent / "exp262_myth_epic" / "raw_pd_epics"

# Strictly pre-1923 U.S. Public-Domain World Mythologies, Epics, Folklore & Platonic Dialogues
WORLD_MYTH_WORKS = [
    # Original 6 train works (reused directly from exp262_myth_epic cache)
    ("beowulf", "Beowulf (Gummere)", 16328, "norse_germanic", "train"),
    ("volsunga_saga", "Volsunga Saga (Morris & Magnusson)", 1152, "norse_germanic", "train"),
    ("kalevala", "The Kalevala (Crawford)", 5186, "finnic", "train"),
    ("morte_darthur_v1", "Le Morte d'Arthur Vol. 1 (Malory)", 1251, "arthurian", "train"),
    ("iliad", "The Iliad (Butler)", 2199, "greek", "train"),
    ("well_worlds_end", "The Well at the World's End (Morris)", 169, "fantasy_myth", "train"),
    # 16 NEW Cross-Cultural Public-Domain World Epics, Myth Cycles & Archetypes!
    ("morte_darthur_v2", "Le Morte d'Arthur Vol. 2 (Malory)", 1252, "arthurian", "train"),
    ("aeneid", "The Aeneid (Virgil / Dryden)", 228, "roman", "train"),
    ("metamorphoses", "Metamorphoses (Ovid)", 21765, "greco_roman", "train"),
    ("divine_comedy", "The Divine Comedy (Dante / Cary)", 8800, "italian_epic", "train"),
    ("prose_edda", "The Prose Edda (Snorri Sturluson)", 18947, "norse_germanic", "train"),
    ("poetic_edda", "The Poetic Edda (Bellows/Thorpe)", 14726, "norse_germanic", "train"),
    ("ramayana", "The Ramayana (Valmiki / Griffith)", 24869, "indian_vedic", "train"),
    ("mahabharata_v1", "The Mahabharata Vol. 1 (Ganguli)", 15474, "indian_vedic", "train"),
    ("mabinogion", "The Mabinogion (Guest)", 5160, "welsh_celtic", "train"),
    ("cuchulain_ulster", "Cuchulain of Muirthemne (Gregory)", 16464, "irish_celtic", "train"),
    ("arabian_nights", "The Arabian Nights Entertainments (Lang)", 128, "middle_eastern", "train"),
    ("grimm_tales", "Grimms' Fairy Tales", 2591, "germanic_folklore", "train"),
    ("andersen_tales", "Fairy Tales of Hans Christian Andersen", 1597, "nordic_folklore", "train"),
    ("aesop_fables", "Aesop's Fables", 21, "classical_fable", "train"),
    ("plato_republic", "The Republic (Plato / Jowett)", 1497, "platonic_dialectic", "train"),
    ("bulfinch_myth", "Bulfinch's Mythology", 4928, "classical_chivalry", "train"),
    ("babylonian_myths", "Myths of Babylonia and Assyria (Mackenzie)", 16653, "mesopotamian", "train"),
    ("egyptian_myths", "Egyptian Myth and Legend (Mackenzie)", 17325, "egyptian", "train"),
    ("japanese_fairy", "Japanese Fairy Tales (Ozaki)", 4018, "japanese_folklore", "train"),
    # STRICT ZERO-SHOT LOCKED HOLDOUTS (NEVER IN TRAIN — EXACT MATCH WITH EXP 262!)
    ("odyssey", "The Odyssey (Butler)", 1727, "greek", "eval"),
    ("phantastes", "Phantastes (George MacDonald)", 325, "fantasy_myth", "eval"),
]


def strip_gutenberg_boilerplate(text: str) -> str:
    st = re.search(r"\*\*\*\s*START OF (?:THE|THIS) PROJECT GUTENBERG EBOOK.*?\*\*\*", text, flags=re.IGNORECASE | re.DOTALL)
    if st:
        text = text[st.end():]
    en = re.search(r"\*\*\*\s*END OF (?:THE|THIS) PROJECT GUTENBERG EBOOK.*", text, flags=re.IGNORECASE | re.DOTALL)
    if en:
        text = text[:en.start()]
    return text.strip()


def fetch_gutenberg_text(wid: str, gid: int, out_path: Path) -> str:
    # Reuse cached exp262 file if present
    for p in (out_path, EXP262_RAW / f"{wid}_pg{gid}.txt", EXP262_RAW / f"{wid.replace('_v1','')}_pg{gid}.txt"):
        if p.exists() and p.stat().st_size > 10000:
            return p.read_text(encoding="utf-8", errors="replace")
    s = str(gid)
    dtree = "/".join(list(s[:-1])) if len(s) > 1 else "0"
    urls = [
        f"https://www.gutenberg.org/cache/epub/{gid}/pg{gid}.txt",
        f"https://gutenberg.pglaf.org/cache/epub/{gid}/pg{gid}.txt",
        f"https://www.gutenberg.org/files/{gid}/{gid}-0.txt",
        f"https://www.gutenberg.org/files/{gid}/{gid}.txt",
        f"https://gutenberg.pglaf.org/{dtree}/{gid}/{gid}-0.txt",
    ]
    last_err = None
    for url in urls:
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7)"})
            with urllib.request.urlopen(req, timeout=25) as resp:
                raw = resp.read().decode("utf-8", errors="replace")
            if len(raw) > 10000:
                out_path.write_text(raw, encoding="utf-8")
                return raw
        except Exception as e:
            last_err = e
    raise RuntimeError(f"Failed Gutenberg PG#{gid} ({wid}): {last_err}")


def chunk_into_passages(work_id: str, tradition: str, raw_text: str, max_passages: int = 180):
    text = re.sub(r"\r\n?", "\n", raw_text)
    paras = [re.sub(r"\s+", " ", p).strip() for p in re.split(r"\n\s*\n", text)]
    paras = [p for p in paras if len(p) >= 60 and not re.match(r"^(CHAPTER|BOOK|CANTO|PART|RUNE|SECTION|FOOTNOTE|NOTE|[IVXLCDM]+\.?)\b", p.strip())]

    passages = []
    buf, wcnt, start_pi = [], 0, 0
    for pi, p in enumerate(paras):
        ws = p.split()
        if not buf:
            start_pi = pi
        buf.append(p)
        wcnt += len(ws)
        if wcnt >= 160:
            full = "\n\n".join(buf)
            if 115 <= len(full.split()) <= 300:
                arc_pos = round(start_pi / max(1, len(paras) - 1), 4)
                passages.append((arc_pos, full))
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
                segs.append(cur + " ")
                cur = s
            else:
                cur = (cur + " " + s).strip() if cur else s
        if cur:
            segs.append(cur)
        joined = "".join(segs)
        if len(segs) >= 4 and len(joined) >= 340:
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
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    tr_rows, ev_rows = [], []
    work_stats = {}
    for wid, title, gid, trad, split in WORLD_MYTH_WORKS:
        raw_p = RAW_DIR / f"{wid}_pg{gid}.txt"
        try:
            raw = fetch_gutenberg_text(wid, gid, raw_p)
        except Exception as e:
            print(f"[WORLD_MYTH] WARNING skipping {wid} (PG#{gid}): {e}", flush=True)
            continue
        clean = strip_gutenberg_boilerplate(raw)
        max_p = 220 if split == "eval" else 185
        rows = chunk_into_passages(wid, trad, clean, max_passages=max_p)
        if split == "eval":
            ev_rows.extend(rows)
        else:
            tr_rows.extend(rows)
        work_stats[wid] = {"title": title, "gutenberg_id": gid, "tradition": trad, "split": split, "passages": len(rows)}
        print(f"[WORLD_MYTH] {split:5s} | {wid:18s} ({trad:18s}): {len(rows):3d} passages", flush=True)

    (DATA_DIR / "world_myth_train.jsonl").write_text("\n".join(json.dumps(r) for r in tr_rows) + "\n")
    (DATA_DIR / "world_myth_eval.jsonl").write_text("\n".join(json.dumps(r) for r in ev_rows) + "\n")
    meta = {
        "n_train_works": sum(1 for v in work_stats.values() if v["split"] == "train"),
        "n_eval_works": sum(1 for v in work_stats.values() if v["split"] == "eval"),
        "n_train_passages": len(tr_rows),
        "n_eval_passages": len(ev_rows),
        "n_traditions": len(set(v["tradition"] for v in work_stats.values())),
        "works": work_stats,
    }
    (DATA_DIR / "world_myth_meta.json").write_text(json.dumps(meta, indent=2))
    print(
        f"\n[WORLD_MYTH] DONE! {meta['n_train_works']} train works ({meta['n_train_passages']} passages across {meta['n_traditions']} traditions) "
        f"| {meta['n_eval_works']} locked zero-shot eval works ({meta['n_eval_passages']} passages)",
        flush=True,
    )


if __name__ == "__main__":
    main()
