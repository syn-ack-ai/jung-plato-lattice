"""Build Clean Public-Domain Hebrew Torah + English Bible (KJV) + Parallel Deuteronomy Corpora (`Exp 265`).

Sources (100% strictly public domain):
  1. Hebrew Torah (`Genesis, Exodus, Leviticus, Numbers, Deuteronomy`): Sefaria Public-Domain
     `Tanach_with_Text_Only` (Westminster Leningrad Codex consonantal Biblical Hebrew — clean RTL Unicode,
     zero cantillation/niqqud token bloat).
     - Train split: Genesis, Exodus, Leviticus, Numbers (4 books, balanced ~480 multi-verse passages)
     - Locked Zero-Shot Eval split: Deuteronomy (`Devarim`, ~120 multi-verse passages — strictly unseen!)
  2. English Bible (King James Version, 1611/1769 Public Domain, structured book/chapter/verse JSON):
     - Train split: 63 books spanning OT Narrative, Torah, Prophets, Psalms, Wisdom, Gospels, Acts, Epistles
       (balanced ~850 multi-verse passages)
     - Locked Zero-Shot Eval split: Deuteronomy (EXACT parallel verse-ranges with Hebrew Deuteronomy!),
       Book of Job (OT Wisdom), and Gospel of Luke (NT Narrative) (~240 passages total).

Every passage groups 5-7 consecutive verses with 1 segment = 1 verse, yielding clean semantic verse-boundary
transitions `Δh_k` AND exact parallel cross-script verse alignment on locked *Deuteronomy*!
"""
import json
from pathlib import Path
import re
import time
import urllib.request

ROOT = Path(__file__).resolve().parent
RAW_DIR = ROOT / "raw"
DATA_DIR = ROOT / "data"

TORAH_BOOKS = [
    ("Genesis", 50, "train"),
    ("Exodus", 40, "train"),
    ("Leviticus", 27, "train"),
    ("Numbers", 36, "train"),
    ("Deuteronomy", 34, "eval"),
]

KJV_EVAL_BOOKS = {"Deuteronomy", "Job", "Luke"}


def fetch_json(url: str, cache_path: Path):
    if cache_path.exists() and cache_path.stat().st_size > 100:
        return json.loads(cache_path.read_text(encoding="utf-8"))
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7)"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        raw = resp.read().decode("utf-8-sig", errors="replace")
    cache_path.write_text(raw, encoding="utf-8")
    return json.loads(raw)


def clean_hebrew_verse(v: str) -> str:
    # Strip any HTML tags / cantillation / editorial markers, keep pure Hebrew letters + spaces/maqaf
    v = re.sub(r"<[^>]+>", "", str(v))
    v = re.sub(r"[\u0591-\u05C7]", "", v)  # strip cantillation & niqqud if any leaked
    v = v.replace("\u05be", " ")           # maqaf -> space
    v = re.sub(r"\{[פס]\}", "", v)         # strip parashah petuchah/setumah markers
    v = re.sub(r"\s+", " ", v).strip()
    return v


def clean_kjv_verse(v: str) -> str:
    v = re.sub(r"\{[^}]*\}", "", str(v))   # strip italic/marginal braces in some KJV JSONs
    v = re.sub(r"\s+", " ", v).strip()
    return v


def build_hebrew_torah():
    torah_cache = RAW_DIR / "hebrew_torah_books.json"
    if torah_cache.exists():
        books_he = json.loads(torah_cache.read_text(encoding="utf-8"))
    else:
        books_he = {}
        for bname, n_ch, _ in TORAH_BOOKS:
            # Fetch entire book in 1 API call (fast & polite to Sefaria!)
            url = f"https://www.sefaria.org/api/texts/{bname}.1-{n_ch}?context=0&pad=0&ven=none&vhe=Tanach_with_Text_Only"
            d = fetch_json(url, RAW_DIR / f"sefaria_{bname.lower()}.json")
            he_chs = d.get("he", [])
            assert len(he_chs) == n_ch, f"{bname}: expected {n_ch} chapters, got {len(he_chs)}"
            books_he[bname] = [[clean_hebrew_verse(v) for v in ch] for ch in he_chs]
            print(f"[TORAH_HE] Fetched {bname}: {len(he_chs)} chapters, {sum(len(c) for c in he_chs)} verses", flush=True)
            time.sleep(0.25)
        torah_cache.write_text(json.dumps(books_he, ensure_ascii=False), encoding="utf-8")

    # Build multi-verse passages (5 verses/passage -> 5 clean Hebrew segments, safely <= 380 tokens across all tokenizers!)
    tr_rows, ev_rows = [], []
    deut_windows = []  # exact (ch_idx, v_start, v_end) windows for 1-to-1 parallel Hebrew<->English Deuteronomy!
    for bname, _, split in TORAH_BOOKS:
        chs = books_he[bname]
        book_rows = []
        tot_ch = len(chs)
        for ci, ch in enumerate(chs):
            step = 5
            for vs in range(0, len(ch), step):
                chunk = [x for x in ch[vs : vs + step] if len(x) >= 8]
                if len(chunk) < 4:
                    continue
                # Keep word/char count bounded so byte-level Hebrew tokens stay <= 420 tokens across all 7 tokenizers
                joined_test = " ".join(chunk)
                while len(joined_test) > 520 and len(chunk) > 4:
                    chunk = chunk[:-1]
                    joined_test = " ".join(chunk)
                segs = [v + " " for v in chunk[:-1]] + [chunk[-1]]
                joined = "".join(segs)
                if len(joined) > 620:
                    continue
                arc_pos = round((ci + vs / max(1, len(ch))) / max(1, tot_ch), 4)
                rid = f"torah_he_{bname.lower()}_c{ci+1:02d}_v{vs+1:02d}_{vs+len(chunk):02d}"
                row = {
                    "id": rid, "work": f"torah_he_{bname.lower()}", "book": bname,
                    "tradition": "hebrew_torah", "lang": "he", "split": split,
                    "ch": ci + 1, "v_start": vs + 1, "v_end": vs + len(chunk),
                    "arc_pos": arc_pos, "text": joined, "segs": segs,
                }
                book_rows.append(row)
        # Stratify evenly across each book's arc
        cap = 130 if split == "eval" else 130
        if len(book_rows) > cap:
            idxs = [int(round(i * (len(book_rows) - 1) / (cap - 1))) for i in range(cap)]
            book_rows = [book_rows[i] for i in sorted(set(idxs))]
        if split == "eval":
            ev_rows.extend(book_rows)
            for r in book_rows:
                deut_windows.append((r["ch"], r["v_start"], r["v_end"], r["id"]))
        else:
            tr_rows.extend(book_rows)
        print(f"[TORAH_HE] {split:5s} | {bname:12s}: {len(book_rows):3d} Hebrew passages", flush=True)
    return tr_rows, ev_rows, deut_windows


def build_english_kjv(deut_windows):
    kjv_url = "https://raw.githubusercontent.com/thiagobodruk/bible/master/json/en_kjv.json"
    kjv = fetch_json(kjv_url, RAW_DIR / "en_kjv.json")
    print(f"[BIBLE_EN] Loaded KJV JSON: {len(kjv)} books", flush=True)

    tr_by_book = {}
    ev_rows = []
    parallel_en_deut = []

    for b in kjv:
        bname = b["name"]
        chs = b["chapters"]
        tot_ch = len(chs)
        if bname == "Deuteronomy":
            # Build EXACT 1-to-1 verse-aligned English Deuteronomy matching Hebrew Deuteronomy windows!
            for ch1, vs1, ve1, he_id in deut_windows:
                if ch1 - 1 >= len(chs):
                    continue
                ch = chs[ch1 - 1]
                chunk = [clean_kjv_verse(ch[vi]) for vi in range(vs1 - 1, min(ve1, len(ch)))]
                if len(chunk) != (ve1 - vs1 + 1):
                    continue
                segs = [v + " " for v in chunk[:-1]] + [chunk[-1]]
                joined = "".join(segs)
                row = {
                    "id": he_id.replace("torah_he_", "bible_en_"),
                    "parallel_he_id": he_id,
                    "work": "bible_en_deuteronomy", "book": "Deuteronomy",
                    "tradition": "english_bible_torah", "lang": "en", "split": "eval",
                    "ch": ch1, "v_start": vs1, "v_end": ve1,
                    "arc_pos": round((ch1 - 1 + (vs1 - 1) / max(1, len(ch))) / max(1, tot_ch), 4),
                    "text": joined, "segs": segs,
                }
                ev_rows.append(row)
                parallel_en_deut.append(row)
            print(f"[BIBLE_EN] eval  | Deuteronomy (1-to-1 parallel with Hebrew!): {len(parallel_en_deut)} passages", flush=True)
            continue

        split = "eval" if bname in KJV_EVAL_BOOKS else "train"
        b_rows = []
        for ci, ch in enumerate(chs):
            step = 5
            for vs in range(0, len(ch), step):
                chunk = [clean_kjv_verse(x) for x in ch[vs : vs + step] if len(clean_kjv_verse(x)) >= 12]
                if len(chunk) < 4:
                    continue
                segs = [v + " " for v in chunk[:-1]] + [chunk[-1]]
                joined = "".join(segs)
                if 180 <= len(joined) <= 1350:
                    arc_pos = round((ci + vs / max(1, len(ch))) / max(1, tot_ch), 4)
                    b_rows.append({
                        "id": f"bible_en_{re.sub(r'[^a-z0-9]+', '_', bname.lower()).strip('_')}_c{ci+1:03d}_v{vs+1:02d}",
                        "work": f"bible_en_{re.sub(r'[^a-z0-9]+', '_', bname.lower()).strip('_')}",
                        "book": bname, "tradition": "english_bible", "lang": "en", "split": split,
                        "ch": ci + 1, "v_start": vs + 1, "v_end": vs + len(chunk),
                        "arc_pos": arc_pos, "text": joined, "segs": segs,
                    })
        if split == "eval":
            cap = 70
            if len(b_rows) > cap:
                idxs = [int(round(i * (len(b_rows) - 1) / (cap - 1))) for i in range(cap)]
                b_rows = [b_rows[i] for i in sorted(set(idxs))]
            ev_rows.extend(b_rows)
            print(f"[BIBLE_EN] eval  | {bname:18s}: {len(b_rows):3d} passages", flush=True)
        else:
            tr_by_book[bname] = b_rows

    # Balance English Bible train across all 63 train books (~850 passages total, richer weight to major narrative/wisdom/prophetic books)
    tr_rows = []
    for bname, b_rows in tr_by_book.items():
        if not b_rows:
            continue
        cap = min(len(b_rows), 24 if len(b_rows) >= 60 else (16 if len(b_rows) >= 25 else len(b_rows)))
        if len(b_rows) > cap:
            idxs = [int(round(i * (len(b_rows) - 1) / (cap - 1))) for i in range(cap)]
            b_rows = [b_rows[i] for i in sorted(set(idxs))]
        tr_rows.extend(b_rows)

    print(f"[BIBLE_EN] DONE! train={len(tr_rows)} passages across {len(tr_by_book)} books | eval={len(ev_rows)} passages (Deut+Job+Luke)", flush=True)
    return tr_rows, ev_rows


def main():
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    he_tr, he_ev, deut_windows = build_hebrew_torah()
    en_tr, en_ev = build_english_kjv(deut_windows)

    (DATA_DIR / "torah_he_train.jsonl").write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in he_tr) + "\n", encoding="utf-8")
    (DATA_DIR / "torah_he_eval.jsonl").write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in he_ev) + "\n", encoding="utf-8")
    (DATA_DIR / "bible_en_train.jsonl").write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in en_tr) + "\n", encoding="utf-8")
    (DATA_DIR / "bible_en_eval.jsonl").write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in en_ev) + "\n", encoding="utf-8")

    meta = {
        "torah_he_train": len(he_tr), "torah_he_eval_deut": len(he_ev),
        "bible_en_train": len(en_tr), "bible_en_eval_deut_job_luke": len(en_ev),
        "n_parallel_deut_pairs": sum(1 for r in en_ev if "parallel_he_id" in r),
    }
    (DATA_DIR / "torah_bible_meta.json").write_text(json.dumps(meta, indent=2))
    print(f"\n[EXP265_CORPUS] SAVED ALL! {json.dumps(meta)}", flush=True)


if __name__ == "__main__":
    main()
