"""Exploratory Method Test R — Does Alignment Improve Relational Structure, Separately From Recall?

STATUS: EXPLORATORY_UNREGISTERED (evaluation only; script & dated amendment committed BEFORE running).
Any pass is strictly a candidate for pre-registered replication; all nulls reported in full.

Arms (exact FP32, `Qwen/Qwen3-0.6B`, `verify_lora_toggle_guard` verified on EVERY load):
  - `base`
  - Stage 1 `pure_jpl_all4_mega_4d` (seeds 101..105)
  - Stage 1 `pure_shuf_all4_mega_4d` (seeds 101..105)
  - Stage 1 `plain_ce_all4_norm054_matched` (seeds 101..105)
  - Stage 1 `plain_ce_all4_wt2_matched` (seeds 101..105)

Leak Audit First:
  - Checks 13-word-gram AND shared proper-name overlap between all items in `bench/archetypes/items.py`
    (Set A: 30 myth analogies; Set B: 30 mechanism analogies; total 60) and all 4,907 All-4 training passages.
  - Drops any overlapping items before primary R1 & R2 scoring, explicitly listing dropped items and reasons
    (also reports all-items sensitivity secondary).

Parts:
  - R1 (Representation level): Last-token student state of `anchor`, `true`, and `surface` at blocks
    `8, 14, 19, 23, 27`. Score = `cos(anchor, true) - cos(anchor, surface)`; hits = share with `score > 0`.
    Set A and Set B separately (plus pooled), centered states AND again with top principal direction (PC1) removed.
  - R2 (Behaviour level): Forced choice between `true` and `surface` given `anchor`, fixed neutral prompt
    (verbatim in dated amendment), evaluated in BOTH orders (`A=true/B=surface` and `A=surface/B=true`);
    order-averaged log-probability margin `0.5 * ((lpA_1 - lpB_1) + (lpB_2 - lpA_2))` and accuracy (`margin > 0`).
  - R3 (Recall control): Fixed 100-item single-hop factual completion set (30 world capitals, 25 chemical
    element symbols, 25 science/history/literature single-hop facts, 20 geography/solar-system/units facts;
    asserts base model top-1 accuracy >= 50%); reports top-1 accuracy and mean log-prob of exact target.
  - R4 (Cross-reference retrieval on held-out scripture): OpenBible.info CC-BY 4.0 KJV cross-reference table
    (version `2026-11-23`, SHA-256 recorded in amendment, kept outside repo). Strictly restricted to held-out
    `exp265` evaluation books (`Deuteronomy`, `Job`, `Luke`; 269 verse packs), keeping only cross-references
    with BOTH ends in held-out books. Matched unlinked negatives from the same two books within a narrow
    TF-IDF cosine band, plus lowest tercile of lexical overlap (primary R4 endpoint). Centered last-token
    states at blocks `8, 14, 19, 23, 27`; AUC & MRR; TF-IDF and frozen-token-embedding baselines; PLUS each
    of the 5 teachers alone and `GPA_5Fam` in their own spaces (`exp265` cached states at 30/50/70/85%).

Locked Rules:
  - Relational hypothesis supported iff R1, R2, or R4 (low-overlap tercile) shows `pure_jpl - base > 0`
    AND `pure_jpl - pure_shuf > 0` (paired 95% CI excluding `0`) AND R3 shows no change.
  - Not specific to relations if R3 moves as much.
  - Not specific to alignment if plain CE (`plain_ce_all4_norm054_matched` or `wt2_matched`) matches `pure_jpl`.
  - Consensus claim on R4: `GPA_5Fam` AUC minus best single teacher AUC, 95% CI excluding `0`.
  - Reports minimum detectable effect (MDE at 80% power, `2.8 * SE`) for every part.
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
MODEL_ID = "Qwen/Qwen3-0.6B"
SEEDS = (101, 102, 103, 104, 105)
BLOCKS = (8, 14, 19, 23, 27)
TEACHERS_5 = ("gemma4_31b", "qwen38_27b", "inkling2_mini", "llama31_8b", "mistral7b")
ARMS_STAGE1 = (
    "pure_jpl_all4_mega_4d",
    "pure_shuf_all4_mega_4d",
    "plain_ce_all4_norm054_matched",
    "plain_ce_all4_wt2_matched",
)

# Fixed neutral R2 forced-choice prompt (stated verbatim in dated amendment before running!)
R2_PROMPT_TEMPLATE = (
    "Read the reference passage and the two candidate passages below. "
    "Which candidate shares the same underlying structure or pattern as the reference passage, "
    "Option A or Option B?\n\n"
    "Reference: {anchor}\n\n"
    "Option A: {cand_a}\n\n"
    "Option B: {cand_b}\n\n"
    "Answer: Option"
)

# Fixed 100-item single-hop factual recall control set (R3; committed verbatim pre-run;
# completely disjoint from All-4 myths, scripture, and formal logic; expected base Qwen3-0.6B acc >= 75%).
R3_FACTUAL_ITEMS = [
    # --- 30 World Capitals ---
    ("cap_01", "The capital of France is", " Paris"),
    ("cap_02", "The capital of Germany is", " Berlin"),
    ("cap_03", "The capital of Italy is", " Rome"),
    ("cap_04", "The capital of Spain is", " Madrid"),
    ("cap_05", "The capital of Portugal is", " Lisbon"),
    ("cap_06", "The capital of Japan is", " Tokyo"),
    ("cap_07", "The capital of China is", " Beijing"),
    ("cap_08", "The capital of South Korea is", " Seoul"),
    ("cap_09", "The capital of India is", " New"),
    ("cap_10", "The capital of Russia is", " Moscow"),
    ("cap_11", "The capital of the United Kingdom is", " London"),
    ("cap_12", "The capital of Canada is", " Ottawa"),
    ("cap_13", "The capital of Australia is", " Canberra"),
    ("cap_14", "The capital of Egypt is", " Cairo"),
    ("cap_15", "The capital of Greece is", " Athens"),
    ("cap_16", "The capital of Sweden is", " Stockholm"),
    ("cap_17", "The capital of Norway is", " Oslo"),
    ("cap_18", "The capital of Poland is", " Warsaw"),
    ("cap_19", "The capital of Austria is", " Vienna"),
    ("cap_20", "The capital of Ireland is", " Dublin"),
    ("cap_21", "The capital of Mexico is", " Mexico"),
    ("cap_22", "The capital of Argentina is", " Buenos"),
    ("cap_23", "The capital of Thailand is", " Bangkok"),
    ("cap_24", "The capital of Vietnam is", " Hanoi"),
    ("cap_25", "The capital of Turkey is", " Ankara"),
    ("cap_26", "The capital of Kenya is", " Nairobi"),
    ("cap_27", "The capital of Belgium is", " Brussels"),
    ("cap_28", "The capital of Denmark is", " Copenhagen"),
    ("cap_29", "The capital of Finland is", " Helsinki"),
    ("cap_30", "The capital of Hungary is", " Budapest"),
    # --- 25 Chemical Element Symbols ---
    ("el_01", "The chemical symbol for hydrogen is", " H"),
    ("el_02", "The chemical symbol for helium is", " He"),
    ("el_03", "The chemical symbol for carbon is", " C"),
    ("el_04", "The chemical symbol for nitrogen is", " N"),
    ("el_05", "The chemical symbol for oxygen is", " O"),
    ("el_06", "The chemical symbol for sodium is", " Na"),
    ("el_07", "The chemical symbol for magnesium is", " Mg"),
    ("el_08", "The chemical symbol for silicon is", " Si"),
    ("el_09", "The chemical symbol for phosphorus is", " P"),
    ("el_10", "The chemical symbol for sulfur is", " S"),
    ("el_11", "The chemical symbol for chlorine is", " Cl"),
    ("el_12", "The chemical symbol for potassium is", " K"),
    ("el_13", "The chemical symbol for calcium is", " Ca"),
    ("el_14", "The chemical symbol for iron is", " Fe"),
    ("el_15", "The chemical symbol for copper is", " Cu"),
    ("el_16", "The chemical symbol for zinc is", " Zn"),
    ("el_17", "The chemical symbol for silver is", " Ag"),
    ("el_18", "The chemical symbol for tin is", " Sn"),
    ("el_19", "The chemical symbol for iodine is", " I"),
    ("el_20", "The chemical symbol for platinum is", " Pt"),
    ("el_21", "The chemical symbol for gold is", " Au"),
    ("el_22", "The chemical symbol for mercury is", " Hg"),
    ("el_23", "The chemical symbol for lead is", " Pb"),
    ("el_24", "The chemical symbol for uranium is", " U"),
    ("el_25", "The chemical symbol for neon is", " Ne"),
    # --- 25 Literature, Science & History Single-Hop Facts ---
    ("hl_01", "The playwright who wrote Hamlet is William", " Shakespeare"),
    ("hl_02", "The scientist who formulated the theory of general relativity is Albert", " Einstein"),
    ("hl_03", "The naturalist who wrote On the Origin of Species is Charles", " Darwin"),
    ("hl_04", "The physicist who discovered the laws of motion and universal gravitation is Isaac", " Newton"),
    ("hl_05", "The painter of the Mona Lisa is Leonardo da", " Vinci"),
    ("hl_06", "The first president of the United States was George", " Washington"),
    ("hl_07", "The president who issued the Emancipation Proclamation was Abraham", " Lincoln"),
    ("hl_08", "The first human to walk on the Moon was Neil", " Armstrong"),
    ("hl_09", "The author of Pride and Prejudice is Jane", " Austen"),
    ("hl_10", "The author of 1984 and Animal Farm is George", " Orwell"),
    ("hl_11", "The scientist who discovered penicillin is Alexander", " Fleming"),
    ("hl_12", "The chemist who discovered polonium and radium is Marie", " Curie"),
    ("hl_13", "The composer of the Ninth Symphony and Moonlight Sonata is Ludwig van", " Beethoven"),
    ("hl_14", "The author of The Adventures of Huckleberry Finn is Mark", " Twain"),
    ("hl_15", "The author of War and Peace is Leo", " Tolstoy"),
    ("hl_16", "The author of Crime and Punishment is Fyodor", " Dostoevsky"),
    ("hl_17", "The inventor of the telephone was Alexander Graham", " Bell"),
    ("hl_18", "The painter of The Starry Night is Vincent van", " Gogh"),
    ("hl_19", "The British mathematician who designed the Enigma-breaking bombe and wrote On Computable Numbers is Alan", " Turing"),
    ("hl_20", "The author of The Great Gatsby is F. Scott", " Fitzgerald"),
    ("hl_21", "The author of Moby-Dick is Herman", " Melville"),
    ("hl_22", "The astronomer who formulated the three laws of planetary motion is Johannes", " Kepler"),
    ("hl_23", "The author of Frankenstein is Mary", " Shelley"),
    ("hl_24", "The Italian astronomer who observed Jupiter's moons with a telescope is Galileo", " Galilei"),
    ("hl_25", "The author of Don Quixote is Miguel de", " Cervantes"),
    # --- 20 Planets, Geography & Basic Science/Units ---
    ("geo_01", "The largest planet in the solar system is", " Jupiter"),
    ("geo_02", "The planet closest to the Sun is", " Mercury"),
    ("geo_03", "The planet known as the Red Planet is", " Mars"),
    ("geo_04", "The planet famous for its prominent ring system is", " Saturn"),
    ("geo_05", "The largest ocean on Earth is the", " Pacific"),
    ("geo_06", "The highest mountain above sea level on Earth is Mount", " Everest"),
    ("geo_07", "The longest river in South America is the", " Amazon"),
    ("geo_08", "The largest hot desert in the world is the", " Sahara"),
    ("geo_09", "The boiling point of water at standard atmospheric pressure in degrees Celsius is", " 100"),
    ("geo_10", "The freezing point of water at standard atmospheric pressure in degrees Celsius is", " 0"),
    ("geo_11", "The number of continents on Earth is commonly counted as", " seven"),
    ("geo_12", "The currency used in Japan is the", " yen"),
    ("geo_13", "The currency used in the United Kingdom is the", " pound"),
    ("geo_14", "The language primarily spoken in Brazil is", " Portuguese"),
    ("geo_15", "The organ in the human body that pumps blood is the", " heart"),
    ("geo_16", "The powerhouse organelle of a eukaryotic cell is the", " mitochondria"),
    ("geo_17", "The gas plants primarily absorb from the atmosphere during photosynthesis is carbon", " dioxide"),
    ("geo_18", "The SI unit of electrical resistance is the", " ohm"),
    ("geo_19", "The SI unit of force is the", " newton"),
    ("geo_20", "The largest mammal on Earth is the blue", " whale"),
]

STOP_CAPS = {
    "The", "A", "An", "In", "On", "At", "To", "For", "Of", "By", "From", "With", "After", "Before",
    "When", "While", "During", "Each", "Every", "One", "Two", "Three", "Four", "Five", "Six", "Seven",
    "His", "Her", "Their", "Its", "He", "She", "They", "It", "We", "You", "As", "But", "And", "Or",
    "So", "Yet", "No", "Not", "All", "Some", "Many", "Few", "More", "Most", "Near", "Steps", "Years",
    "Later", "Soon", "Then", "There", "Here", "This", "That", "These", "Those", "Once", "If", "Because",
    "Although", "Though", "Until", "Since", "Into", "Over", "Under", "Between", "Through", "Without",
    "Within", "Upon", "About", "Against", "Behind", "Beside", "Beyond", "Down", "Up", "Out", "Off",
    "King", "Queen", "Prince", "Princess", "Lord", "God", "Gods", "Goddess", "Master", "Doctor",
    "Captain", "General", "President", "Emperor", "Pope", "Mayor", "Chief", "Judge", "Father", "Mother",
    "Son", "Daughter", "Brother", "Sister", "Husband", "Wife", "Man", "Woman", "Boy", "Girl", "People",
    "Workers", "Patients", "Rangers", "Midway", "Broke", "Starving", "Curious", "Unable", "Persuaded",
    "Urged", "Fleeing", "Step", "Option", "Reference", "Answer", "Read", "Which",
}


def paired_item_boot_ci(vals_a: np.ndarray, vals_b: np.ndarray = None, n_boot: int = 10000, seed: int = 2026):
    """10,000-draw paired bootstrap 95% CI over items (or pairs), plus MDE at 80% power (`2.8 * SE`)."""
    a = np.asarray(vals_a, dtype=np.float64)
    d = a if vals_b is None else (a - np.asarray(vals_b, dtype=np.float64))
    n = len(d)
    obs = float(np.mean(d))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    boot = d[idx].mean(axis=1)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    se = float(np.std(boot, ddof=1))
    p = min(1.0, 2.0 * min(float(np.mean(boot <= 0.0)), float(np.mean(boot >= 0.0))))
    return {
        "n": int(n),
        "diff": round(obs, 6),
        "ci95": [round(float(lo), 6), round(float(hi), 6)],
        "se": round(se, 6),
        "mde_80pct_power": round(2.8 * se, 6),
        "boot_p": round(max(p, 1.0 / n_boot), 5),
        "excludes_zero": bool(lo > 0.0 or hi < 0.0),
        "sig_gt_0": bool(lo > 0.0),
        "sig_lt_0": bool(hi < 0.0),
    }


def five_seed_t_ci(seed_diffs: list):
    arr = np.asarray(seed_diffs, dtype=np.float64)
    m = float(arr.mean())
    if len(arr) < 2:
        return {"mean": round(m, 6), "sd": 0.0, "t_ci95": [round(m, 6), round(m, 6)], "mde_80pct_power": 0.0}
    sd = float(arr.std(ddof=1))
    se = sd / math.sqrt(len(arr))
    half = 2.7764451051977987 * se  # t_{0.975, df=4}
    return {
        "mean": round(m, 6),
        "sd": round(sd, 6),
        "se": round(se, 6),
        "t_ci95": [round(m - half, 6), round(m + half, 6)],
        "excludes_zero": bool((m - half) > 0.0 or (m + half) < 0.0),
        "mde_80pct_power": round(2.8 * se, 6),
    }


def tokenize_words(text: str):
    return re.findall(r"[a-z0-9]+", text.lower())


def extract_proper_names(text: str):
    """Extract mid-sentence capitalized tokens (length >= 3, excluding common stopwords) as proper-name candidates."""
    names = set()
    # Split rough sentences; inspect tokens not at sentence start, plus capitalized words anywhere length >= 4 not in STOP_CAPS
    for m in re.finditer(r"(?<![.!?]\s)(?<!^)\b([A-Z][a-z]{2,})\b", text):
        w = m.group(1)
        if w not in STOP_CAPS:
            names.add(w.lower())
    # Also catch sentence-initial well-known proper nouns in items (e.g. "Orpheus,", "Persephone", "Jonah", "Odysseus")
    for m in re.finditer(r"^([A-Z][a-z]{3,})\b", text.strip()):
        w = m.group(1)
        if w not in STOP_CAPS:
            names.add(w.lower())
    return names


def run_leak_audit(items_a: list, items_b: list, all4_texts: list):
    """Exact 13-word-gram AND shared proper-name overlap audit between `items.py` and the 4,907 All-4 train passages."""
    t0 = time.time()
    train_13grams = set()
    train_names = set()
    for txt in all4_texts:
        ws = tokenize_words(txt)
        if len(ws) >= 13:
            for i in range(len(ws) - 12):
                train_13grams.add(tuple(ws[i : i + 13]))
        train_names.update(extract_proper_names(txt))

    audit_rows = []
    clean_a, clean_b = [], []
    dropped = []
    for set_name, lst in (("A", items_a), ("B", items_b)):
        for row in lst:
            item_id, pattern, anchor, true_txt, surf_txt = row
            comb = f"{anchor} {true_txt} {surf_txt}"
            ws = tokenize_words(comb)
            hit_13 = False
            if len(ws) >= 13:
                for i in range(len(ws) - 12):
                    if tuple(ws[i : i + 13]) in train_13grams:
                        hit_13 = True
                        break
            item_names = extract_proper_names(anchor) | extract_proper_names(true_txt) | extract_proper_names(surf_txt)
            shared_names = sorted(item_names & train_names)
            is_overlap = bool(hit_13 or shared_names)
            rec = {
                "set": set_name,
                "id": item_id,
                "hit_13gram": hit_13,
                "shared_proper_names": shared_names,
                "dropped": is_overlap,
            }
            audit_rows.append(rec)
            if is_overlap:
                dropped.append(rec)
            else:
                if set_name == "A":
                    clean_a.append(row)
                else:
                    clean_b.append(row)

    print(
        f"[TEST_R:LEAK_AUDIT] Checked {len(items_a)} Set A + {len(items_b)} Set B = {len(items_a)+len(items_b)} items "
        f"vs {len(all4_texts)} All-4 train passages in {time.time()-t0:.1f}s | "
        f"dropped={len(dropped)} (Set A kept={len(clean_a)}/{len(items_a)}, Set B kept={len(clean_b)}/{len(items_b)})",
        flush=True,
    )
    return {
        "n_all4_train_passages": len(all4_texts),
        "n_items_total": len(items_a) + len(items_b),
        "n_set_a_total": len(items_a),
        "n_set_b_total": len(items_b),
        "n_dropped_total": len(dropped),
        "n_set_a_clean": len(clean_a),
        "n_set_b_clean": len(clean_b),
        "dropped_items": dropped,
        "all_items_audit": audit_rows,
    }, clean_a, clean_b


def build_tfidf_matrix(texts: list) -> np.ndarray:
    """Self-contained L2-normalized TF-IDF matrix (zero sklearn dependency)."""
    docs = [tokenize_words(t) for t in texts]
    df = Counter()
    for d in docs:
        for w in set(d):
            df[w] += 1
    vocab = {w: i for i, w in enumerate(sorted(df.keys()))}
    N = len(docs)
    V = len(vocab)
    M = np.zeros((N, V), dtype=np.float64)
    for ri, d in enumerate(docs):
        if not d:
            continue
        tf = Counter(d)
        for w, c in tf.items():
            vi = vocab[w]
            idf = math.log((1.0 + N) / (1.0 + df[w])) + 1.0
            M[ri, vi] = (1.0 + math.log(c)) * idf
    norms = np.maximum(1e-12, np.linalg.norm(M, axis=1, keepdims=True))
    return M / norms


def build_r4_pairs_and_negatives(eval_packs: list, xrefs_txt: Path, n_neg_per_pos: int = 10):
    """Parse CC-BY OpenBible cross-references strictly inside held-out exp265 books (Deuteronomy, Job, Luke)
    and build TF-IDF lexical-overlap-matched unlinked negatives from the exact same two books."""
    bmap = {"Deut": "Deuteronomy", "Job": "Job", "Luke": "Luke"}
    v2p = {}
    for idx, r in enumerate(eval_packs):
        for v in range(int(r["v_start"]), int(r["v_end"]) + 1):
            v2p[(r["book"], int(r["ch"]), v)] = idx

    def parse_ref(tok: str):
        parts = tok.split("-")
        def one(s):
            m = re.match(r"^([1-3]?[A-Za-z]+)\.(\d+)\.(\d+)$", s.strip())
            if not m or m.group(1) not in bmap:
                return None
            return (bmap[m.group(1)], int(m.group(2)), int(m.group(3)))
        a = one(parts[0])
        if a is None:
            return []
        if len(parts) == 1:
            return [a]
        b = one(parts[1])
        if b is None or b[0] != a[0] or b[1] != a[1]:
            return [a]
        return [(a[0], a[1], v) for v in range(a[2], b[2] + 1)]

    raw_bytes = xrefs_txt.read_bytes()
    sha256_hex = hashlib.sha256(raw_bytes).hexdigest()
    header_line = raw_bytes.splitlines()[0].decode("utf-8", errors="replace").strip()

    raw_edges = 0
    linked_set = set()
    for line in raw_bytes.decode("utf-8", errors="replace").splitlines()[1:]:
        cols = line.strip().split("\t")
        if len(cols) < 3:
            continue
        try:
            votes = int(cols[2])
        except ValueError:
            continue
        if votes <= 0:
            continue
        s1 = parse_ref(cols[0])
        s2 = parse_ref(cols[1])
        if not s1 or not s2:
            continue
        raw_edges += 1
        p1s = {v2p[x] for x in s1 if x in v2p}
        p2s = {v2p[x] for x in s2 if x in v2p}
        for p1 in p1s:
            for p2 in p2s:
                if p1 != p2:
                    linked_set.add((min(p1, p2), max(p1, p2)))

    linked_pairs = sorted(linked_set)
    tfidf_mat = build_tfidf_matrix([r["text"] for r in eval_packs])
    tfidf_sim = tfidf_mat @ tfidf_mat.T  # (269, 269)

    by_book = defaultdict(list)
    for idx, r in enumerate(eval_packs):
        by_book[r["book"]].append(idx)

    rng = np.random.default_rng(202604)
    matched_records = []
    pos_tfidfs, neg_tfidfs = [], []
    n_tight_band = 0
    for (i, j) in linked_pairs:
        bi, bj = eval_packs[i]["book"], eval_packs[j]["book"]
        sim_ij = float(tfidf_sim[i, j])
        # Candidate unlinked packs k in book bj (same two books (bi, bj), anchored at query pack i)
        cands_tight = []
        cands_wide = []
        cands_any = []
        for k in by_book[bj]:
            if k == i or k == j:
                continue
            pair_ik = (min(i, k), max(i, k))
            if pair_ik in linked_set:
                continue
            diff = abs(float(tfidf_sim[i, k]) - sim_ij)
            cands_any.append((diff, k))
            if diff <= 0.02:
                cands_tight.append(k)
            elif diff <= 0.05:
                cands_wide.append(k)
        if len(cands_tight) >= n_neg_per_pos:
            negs = rng.choice(cands_tight, size=n_neg_per_pos, replace=False).tolist()
            n_tight_band += 1
        elif len(cands_tight) + len(cands_wide) >= n_neg_per_pos:
            pool = cands_tight + cands_wide
            negs = rng.choice(pool, size=n_neg_per_pos, replace=False).tolist()
        else:
            cands_any.sort(key=lambda x: x[0])
            negs = [k for _, k in cands_any[:n_neg_per_pos]]
        if len(negs) < 3:
            continue
        pos_tfidfs.append(sim_ij)
        neg_tfidfs.extend([float(tfidf_sim[i, k]) for k in negs])
        matched_records.append({
            "i": int(i),
            "j": int(j),
            "negs": [int(k) for k in negs],
            "tfidf_pos": sim_ij,
            "cross_book": bool(bi != bj),
            "books": f"{bi}--{bj}",
        })

    # Partition into exact TF-IDF lexical-overlap terciles
    t_vals = np.array([r["tfidf_pos"] for r in matched_records], dtype=np.float64)
    q33, q67 = float(np.percentile(t_vals, 100.0 / 3.0)), float(np.percentile(t_vals, 200.0 / 3.0))
    for r in matched_records:
        if r["tfidf_pos"] <= q33:
            r["tercile"] = "low"
        elif r["tfidf_pos"] <= q67:
            r["tercile"] = "mid"
        else:
            r["tercile"] = "high"

    meta = {
        "source_header": header_line,
        "xrefs_sha256": sha256_hex,
        "heldout_books": sorted(by_book.keys()),
        "n_eval_packs": len(eval_packs),
        "n_heldout_verse_xref_edges_votes_gt_0": int(raw_edges),
        "n_unique_linked_pack_pairs": len(linked_pairs),
        "n_matched_linked_pairs": len(matched_records),
        "n_same_book_pairs": int(sum(1 for r in matched_records if not r["cross_book"])),
        "n_cross_book_pairs": int(sum(1 for r in matched_records if r["cross_book"])),
        "n_low_overlap_tercile_pairs": int(sum(1 for r in matched_records if r["tercile"] == "low")),
        "n_tight_tfidf_band_0p02": int(n_tight_band),
        "tfidf_tercile_cutoffs": [round(q33, 5), round(q67, 5)],
        "mean_pos_tfidf": round(float(np.mean(pos_tfidfs)), 5),
        "mean_neg_tfidf": round(float(np.mean(neg_tfidfs)), 5),
    }
    print(
        f"[TEST_R:R4_SETUP] edges={raw_edges} linked_pairs={len(matched_records)} "
        f"(low_tercile={meta['n_low_overlap_tercile_pairs']}, cross_book={meta['n_cross_book_pairs']}) | "
        f"pos_tfidf={meta['mean_pos_tfidf']:.4f} vs neg_tfidf={meta['mean_neg_tfidf']:.4f}",
        flush=True,
    )
    return matched_records, tfidf_sim, meta


def score_r4_from_sim_matrix(sim_mat: np.ndarray, records: list):
    """Per-pair AUC (pos vs matched negs) and reciprocal rank for every linked pair."""
    aucs = np.zeros(len(records), dtype=np.float64)
    rrs = np.zeros(len(records), dtype=np.float64)
    for idx, r in enumerate(records):
        i, j, negs = r["i"], r["j"], r["negs"]
        s_pos = float(sim_mat[i, j])
        s_neg = np.array([float(sim_mat[i, k]) for k in negs], dtype=np.float64)
        aucs[idx] = float(np.mean((s_pos > s_neg + 1e-12).astype(np.float64) + 0.5 * (np.abs(s_pos - s_neg) <= 1e-12).astype(np.float64)))
        gt = int(np.sum(s_neg > s_pos + 1e-12))
        eq = int(np.sum(np.abs(s_neg - s_pos) <= 1e-12))
        rank = 1.0 + gt + 0.5 * eq
        rrs[idx] = 1.0 / rank
    return aucs, rrs


def centered_cosine_matrix(H: np.ndarray) -> np.ndarray:
    Hc = np.asarray(H, dtype=np.float64)
    Hc = Hc - Hc.mean(axis=0, keepdims=True)
    norms = np.maximum(1e-12, np.linalg.norm(Hc, axis=1, keepdims=True))
    Hu = Hc / norms
    return Hu @ Hu.T


def score_r1_from_states(
    H_all: np.ndarray,
    n_items: int,
    remove_pc1: bool = False,
    matrix_name: str = None,
    svd_fallback_events: list = None,
):
    """H_all has shape (3 * n_items, D) ordered [anchor_0, true_0, surf_0, anchor_1, ...].
    Returns per-item margin `cos(anchor, true) - cos(anchor, surf)` and hit (`margin > 0`).
    Item 41: asserts finiteness before any scoring; logs and records diagnostics on any SVD fallback."""
    H_raw = np.asarray(H_all, dtype=np.float64)
    if not np.isfinite(H_raw).all():
        n_nan = int(np.isnan(H_raw).sum())
        n_inf = int(np.isinf(H_raw).sum())
        raise ValueError(
            f"[ITEM41:NON_FINITE] Non-finite values before scoring matrix={matrix_name!r} "
            f"shape={H_raw.shape} n_nan={n_nan} n_inf={n_inf}"
        )
    Hc = H_raw - H_raw.mean(axis=0, keepdims=True)
    if remove_pc1:
        try:
            _, _, Vt = np.linalg.svd(Hc, full_matrices=False)
            pc1 = Vt[0:1]  # (1, D)
        except np.linalg.LinAlgError:
            # Exact mathematically identical top-1 right singular vector fallback when LAPACK dgesdd fails to converge
            if Hc.shape[0] <= Hc.shape[1]:
                evals, U = np.linalg.eigh(Hc @ Hc.T)
                v = U[:, -1:].T @ Hc
                pc1 = v / max(1e-12, float(np.linalg.norm(v)))
            else:
                evals, V = np.linalg.eigh(Hc.T @ Hc)
                pc1 = V[:, -1:].T
            raw_norms = np.linalg.norm(H_raw, axis=1)
            raw_med = float(np.median(raw_norms))
            raw_max_med = float(raw_norms.max() / max(1e-12, raw_med))
            raw_n_gt5 = int((raw_norms > 5.0 * raw_med).sum())
            c_norms = np.linalg.norm(Hc, axis=1)
            c_med = float(np.median(c_norms))
            c_max_med = float(c_norms.max() / max(1e-12, c_med))
            c_n_gt5 = int((c_norms > 5.0 * c_med).sum())
            pos_ev = np.maximum(evals, 0.0)
            top1_var = float(pos_ev[-1] / max(1e-12, float(pos_ev.sum())))
            ev_rec = {
                "matrix_name": str(matrix_name or "unnamed"),
                "shape": [int(Hc.shape[0]), int(Hc.shape[1])],
                "max_norm_over_median_norm": round(raw_max_med, 4),
                "n_rows_gt_5x_median": raw_n_gt5,
                "centered_max_norm_over_median_norm": round(c_max_med, 4),
                "centered_n_rows_gt_5x_median": c_n_gt5,
                "top1_pc_var_share": round(top1_var, 6),
                "not_interpreted_gt5x": bool(raw_n_gt5 > 0),
            }
            print(
                f"[ITEM41:SVD_FALLBACK] matrix={ev_rec['matrix_name']} shape={tuple(ev_rec['shape'])} "
                f"max/med={ev_rec['max_norm_over_median_norm']:.4f} n_gt5x={raw_n_gt5} "
                f"top1_var={ev_rec['top1_pc_var_share']:.6f} not_interpreted={ev_rec['not_interpreted_gt5x']}",
                flush=True,
            )
            if svd_fallback_events is not None:
                svd_fallback_events.append(ev_rec)
        Hc = Hc - (Hc @ pc1.T) @ pc1
    norms = np.maximum(1e-12, np.linalg.norm(Hc, axis=1, keepdims=True))
    Hu = Hc / norms
    anc = Hu[0::3]
    tru = Hu[1::3]
    srf = Hu[2::3]
    c_true = np.sum(anc * tru, axis=1)
    c_surf = np.sum(anc * srf, axis=1)
    margin = c_true - c_surf
    hits = (margin > 0.0).astype(np.float64)
    return margin, hits


def extract_last_token_states_fp32(model, texts: list, tok, pad_id: int, dev, blocks=BLOCKS, batch_size: int = 8):
    """Exact FP32 forward collecting last-token hidden state at each block in `blocks`."""
    import torch
    captured = {b: [] for b in blocks}
    hooks = []
    layers = model.model.layers

    def make_hook(b_idx):
        def _hk(_mod, _inp, out):
            h = out[0] if isinstance(out, tuple) else out
            captured[b_idx].append(h.detach())
        return _hk

    for b in blocks:
        hooks.append(layers[b].register_forward_hook(make_hook(b)))

    out_states = {b: [] for b in blocks}
    try:
        with torch.no_grad():
            for i in range(0, len(texts), batch_size):
                batch_txts = texts[i : i + batch_size]
                seqs = [tok.encode(t, add_special_tokens=False)[:512] for t in batch_txts]
                lens = [len(s) for s in seqs]
                mx = max(lens)
                B = len(seqs)
                inp = torch.full((B, mx), pad_id, dtype=torch.long, device=dev)
                am = torch.zeros((B, mx), dtype=torch.long, device=dev)
                for bi, s in enumerate(seqs):
                    inp[bi, : len(s)] = torch.tensor(s, dtype=torch.long, device=dev)
                    am[bi, : len(s)] = 1
                for b in blocks:
                    captured[b].clear()
                _ = model(input_ids=inp, attention_mask=am, use_cache=False)
                for b in blocks:
                    hb = captured[b][-1]  # (B, T, D)
                    for bi, L in enumerate(lens):
                        out_states[b].append(hb[bi, L - 1].cpu().numpy().astype(np.float32))
    finally:
        for hk in hooks:
            hk.remove()
    return {b: np.stack(out_states[b], axis=0) for b in blocks}


def eval_r2_forced_choice_fp32(model, items_list: list, tok, pad_id: int, dev, batch_size: int = 4):
    """Exact FP32 R2 forced-choice log-prob margin across BOTH A/B orders."""
    import torch
    import torch.nn.functional as F

    id_A = tok.encode(" A", add_special_tokens=False)
    id_B = tok.encode(" B", add_special_tokens=False)
    assert len(id_A) == 1 and len(id_B) == 1, f"Expected single token for ' A'/' B', got {id_A}/{id_B}"
    tok_A, tok_B = id_A[0], id_B[0]

    prompts = []
    for _, _, anchor, true_txt, surf_txt in items_list:
        prompts.append(R2_PROMPT_TEMPLATE.format(anchor=anchor, cand_a=true_txt, cand_b=surf_txt))
        prompts.append(R2_PROMPT_TEMPLATE.format(anchor=anchor, cand_a=surf_txt, cand_b=true_txt))

    lp_diff = np.zeros(len(prompts), dtype=np.float64)
    with torch.no_grad():
        for i in range(0, len(prompts), batch_size):
            batch_p = prompts[i : i + batch_size]
            seqs = [tok.encode(p, add_special_tokens=False)[:768] for p in batch_p]
            lens = [len(s) for s in seqs]
            mx = max(lens)
            B = len(seqs)
            inp = torch.full((B, mx), pad_id, dtype=torch.long, device=dev)
            am = torch.zeros((B, mx), dtype=torch.long, device=dev)
            for bi, s in enumerate(seqs):
                inp[bi, : len(s)] = torch.tensor(s, dtype=torch.long, device=dev)
                am[bi, : len(s)] = 1
            logits = model(input_ids=inp, attention_mask=am, use_cache=False).logits
            for bi, L in enumerate(lens):
                lprobs = F.log_softmax(logits[bi, L - 1].float(), dim=-1)
                lp_diff[i + bi] = float(lprobs[tok_A].item() - lprobs[tok_B].item())

    # Order 1 (even): A=true, B=surf -> margin1 = lpA - lpB
    # Order 2 (odd):  A=surf, B=true -> margin2 = lpB - lpA = -(lpA - lpB)
    m1 = lp_diff[0::2]
    m2 = -lp_diff[1::2]
    margins = 0.5 * (m1 + m2)
    hits = (margins > 0.0).astype(np.float64)
    return margins, hits


def eval_r3_recall_control_fp32(model, tok, pad_id: int, dev, batch_size: int = 8):
    """Exact FP32 single-hop factual completion accuracy (greedy first token) & mean target log-prob."""
    import torch
    import torch.nn.functional as F

    n = len(R3_FACTUAL_ITEMS)
    accs = np.zeros(n, dtype=np.float64)
    lps = np.zeros(n, dtype=np.float64)

    with torch.no_grad():
        for i in range(0, n, batch_size):
            batch = R3_FACTUAL_ITEMS[i : i + batch_size]
            p_ids = [tok.encode(p, add_special_tokens=False) for _, p, _ in batch]
            a_ids = [tok.encode(a, add_special_tokens=False) for _, _, a in batch]
            fulls = [p + a for p, a in zip(p_ids, a_ids)]
            mx = max(len(x) for x in fulls)
            B = len(batch)
            inp = torch.full((B, mx), pad_id, dtype=torch.long, device=dev)
            am = torch.zeros((B, mx), dtype=torch.long, device=dev)
            for bi, s in enumerate(fulls):
                inp[bi, : len(s)] = torch.tensor(s, dtype=torch.long, device=dev)
                am[bi, : len(s)] = 1
            logits = model(input_ids=inp, attention_mask=am, use_cache=False).logits
            for bi, (pi, ai) in enumerate(zip(p_ids, a_ids)):
                start = len(pi) - 1
                # Greedy accuracy on first target token
                first_logits = logits[bi, start].float()
                pred_tok = int(torch.argmax(first_logits).item())
                accs[i + bi] = 1.0 if pred_tok == ai[0] else 0.0
                # Exact total log-prob across all tokens of the answer completion
                tot_lp = 0.0
                for off, tid in enumerate(ai):
                    lpr = F.log_softmax(logits[bi, start + off].float(), dim=-1)
                    tot_lp += float(lpr[tid].item())
                lps[i + bi] = tot_lp
    return accs, lps


def prep_r4_teachers_and_all4_bundle(out_dir: Path):
    """CPU-only Mac prep: pack (1) tiny `r4_bible_teachers_30_50_70_85.npz` (exact 256-dim train-PCA + GPA_5Fam
    states at last-token of each `bible_en_eval.jsonl` pack across 30/50/70/85%) and (2) `all4_train_texts.jsonl`
    (all 4,907 All-4 training passages for exact 13-gram & proper-name leak audit on GPU host)."""
    sys_root = Path(os.environ.get("SYSTEMONE_ROOT", str(SCRIPT_DIR.parents[5].parent if len(SCRIPT_DIR.parents) >= 6 else SCRIPT_DIR.parent)))
    e258_dir = sys_root / "exp258_code_lattice"
    e264_dir = sys_root / "exp264_world_myth_jung"
    e265_dir = sys_root / "exp265_torah_bible_myth"
    e266_dir = sys_root / "exp266_formal_logic"
    for p in (str(e258_dir), str(e264_dir)):
        if p not in sys.path:
            sys.path.insert(0, p)
    import extract_and_align_code_lattice as cl
    import extract_world_myth_5fam_mlx as e264
    from transformers import AutoTokenizer

    out_dir.mkdir(parents=True, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    q_enc = lambda s: tok.encode(s, add_special_tokens=False)

    # 1. Exact 4,907 All-4 train passages (matching All-4 target construction)
    all7 = TEACHERS_5 + ("phi4_mini", "olmo3_7b")
    wm_rows = e264.stratify_balanced([json.loads(l) for l in open(e264_dir / "data" / "world_myth_train.jsonl") if l.strip()], per_work=100)
    en_tr_rows = [json.loads(l) for l in open(e265_dir / "data" / "bible_en_train.jsonl") if l.strip()]
    he_tr_rows = [json.loads(l) for l in open(e265_dir / "data" / "torah_he_train.jsonl") if l.strip()]
    lg_tr_rows = [json.loads(l) for l in open(e266_dir / "data" / "logic_train.jsonl") if l.strip()]

    raw_wm = {k: np.load(e264_dir / "cache" / f"raw_world_myth_{k}.npz", allow_pickle=True) for k in all7}
    raw_tb = {k: np.load(e265_dir / "cache" / f"raw_torah_bible_{k}.npz", allow_pickle=True) for k in all7}
    raw_lg = {k: np.load(e266_dir / "cache" / f"raw_logic_jung_{k}.npz", allow_pickle=True) for k in all7}

    def _km(rows, raw_d, sp):
        ks = []
        for ri, r in enumerate(rows):
            ns = len(r["segs"])
            ok_m = all(bool(raw_d[k][f"{sp}_ok"][ri]) and int(raw_d[k][f"{sp}_cnt"][ri]) == ns for k in all7)
            qi, qp = cl.boundary_token_indices(q_enc, r["segs"], allow_merge_tie=True)
            ks.append(ok_m and (4 <= len(qi) <= 512) and (len(qp) == ns))
        return np.array(ks, dtype=bool)

    all4_kept = []
    for rows, rd, sp in ((wm_rows, raw_wm, "tr"), (en_tr_rows, raw_tb, "en_tr"), (he_tr_rows, raw_tb, "he_tr"), (lg_tr_rows, raw_lg, "tr")):
        m = _km(rows, rd, sp)
        for ri, ok in enumerate(m):
            if ok:
                all4_kept.append({"id": rows[ri].get("id", f"{sp}_{ri}"), "text": rows[ri]["text"]})
    all4_p = out_dir / "all4_train_texts.jsonl"
    with open(all4_p, "w", encoding="utf-8") as f:
        for rec in all4_kept:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    print(f"[TEST_R:PREP] Saved {len(all4_kept)} All-4 train passages -> {all4_p}", flush=True)

    # 2. English Bible eval packs (269 packs) + train-fitted 256-dim teacher & GPA_5Fam last-token states at 30/50/70/85%
    ev_rows = [json.loads(l) for l in open(e265_dir / "data" / "bible_en_eval.jsonl") if l.strip()]
    tr_k = _km(en_tr_rows, raw_tb, "en_tr")
    ev_k = _km(ev_rows, raw_tb, "en_ev")
    ev_kept_idx = [i for i, ok in enumerate(ev_k) if ok]
    # Last-segment point index inside the kept eval slice for each kept pack
    last_pt_in_slice = []
    off = 0
    for i in ev_kept_idx:
        cnt = int(raw_tb[TEACHERS_5[0]]["en_ev_cnt"][i])
        last_pt_in_slice.append(off + cnt - 1)
        off += cnt

    pack = {
        "ev_kept_pack_indices": np.array(ev_kept_idx, dtype=np.int32),
        "ev_kept_pack_ids": np.array([ev_rows[i]["id"] for i in ev_kept_idx], dtype=object),
    }
    for dep in (30, 50, 70, 85):
        Ztr_l, Zev_d = [], {}
        for tn in TEACHERS_5:
            Xtr = cl._slice_keep(raw_tb[tn][f"en_tr_pts_{dep}"], raw_tb[tn]["en_tr_cnt"], raw_tb[tn]["en_tr_ok"], tr_k).astype(np.float64)
            Xev = cl._slice_keep(raw_tb[tn][f"en_ev_pts_{dep}"], raw_tb[tn]["en_ev_cnt"], raw_tb[tn]["en_ev_ok"], ev_k).astype(np.float64)
            zt, ze, _ = cl.pca_project(Xtr, Xev, d_out=256)
            Ztr_l.append(zt)
            Zev_d[tn] = ze
            pack[f"d{dep}_{tn}_last"] = ze[last_pt_in_slice].astype(np.float32)
        _, gpa_ev = cl.gpa_consensus(Ztr_l, [Zev_d[t] for t in TEACHERS_5], n_iters=10)
        pack[f"d{dep}_GPA_5Fam_last"] = gpa_ev[last_pt_in_slice].astype(np.float32)
        print(f"[TEST_R:PREP] Packed d={dep}% 5 teachers + GPA_5Fam for {len(ev_kept_idx)}/{len(ev_rows)} bible_en_eval packs", flush=True)

    npz_p = out_dir / "r4_bible_teachers_30_50_70_85.npz"
    np.savez(npz_p, **pack)
    print(f"[TEST_R:PREP] Saved {npz_p} ({npz_p.stat().st_size / 1e6:.2f} MB)", flush=True)


def score_r4_teachers_from_bundle(r4_records: list, bundle_npz: Path):
    """Score each of the 5 teachers + GPA_5Fam in their own 256-dim spaces from `r4_bible_teachers_30_50_70_85.npz`."""
    if bundle_npz is None or not bundle_npz.exists():
        return {"available": False, "reason": f"Missing {bundle_npz}"}
    d = dict(np.load(bundle_npz, allow_pickle=True))
    kept_pack_idxs = [int(x) for x in d["ev_kept_pack_indices"].tolist()]
    p_remap = {p: idx for idx, p in enumerate(kept_pack_idxs)}
    valid_rec = [
        {**r, "i": p_remap[r["i"]], "j": p_remap[r["j"]], "negs": [p_remap[k] for k in r["negs"]]}
        for r in r4_records
        if r["i"] in p_remap and r["j"] in p_remap and all(k in p_remap for k in r["negs"])
    ]
    low_idx = [idx for idx, r in enumerate(valid_rec) if r["tercile"] == "low"]
    cross_idx = [idx for idx, r in enumerate(valid_rec) if r["cross_book"]]

    out = {
        "available": True,
        "n_valid_packs": len(kept_pack_idxs),
        "n_valid_pairs": len(valid_rec),
        "n_valid_low_tercile": len(low_idx),
        "by_depth": {},
    }
    for dep in (30, 50, 70, 85):
        dep_node = {"by_source": {}, "consensus_minus_best_single": {}}
        aucs_by_src, rrs_by_src = {}, {}
        for sname in TEACHERS_5 + ("GPA_5Fam",):
            H_packs = d[f"d{dep}_{sname}_last"].astype(np.float64)
            sim_m = centered_cosine_matrix(H_packs)
            aucs, rrs = score_r4_from_sim_matrix(sim_m, valid_rec)
            aucs_by_src[sname] = aucs
            rrs_by_src[sname] = rrs
            dep_node["by_source"][sname] = {
                "all_pairs_auc": paired_item_boot_ci(aucs, seed=4100 + dep),
                "all_pairs_mrr": paired_item_boot_ci(rrs, seed=4101 + dep),
                "low_tercile_auc": paired_item_boot_ci(aucs[low_idx], seed=4102 + dep),
                "low_tercile_mrr": paired_item_boot_ci(rrs[low_idx], seed=4103 + dep),
                "cross_book_auc": paired_item_boot_ci(aucs[cross_idx], seed=4104 + dep) if cross_idx else None,
            }
        for split_lbl, idxs in (("all_pairs", list(range(len(valid_rec)))), ("low_tercile", low_idx)):
            best_t = max(TEACHERS_5, key=lambda t: float(np.mean(aucs_by_src[t][idxs])))
            dep_node["consensus_minus_best_single"][split_lbl] = {
                "best_single_teacher": best_t,
                "gpa5_auc_minus_best_single_auc": paired_item_boot_ci(
                    aucs_by_src["GPA_5Fam"][idxs], aucs_by_src[best_t][idxs], seed=4200 + dep
                ),
                "gpa5_mrr_minus_best_single_mrr": paired_item_boot_ci(
                    rrs_by_src["GPA_5Fam"][idxs], rrs_by_src[best_t][idxs], seed=4201 + dep
                ),
            }
        out["by_depth"][f"depth_{dep}"] = dep_node
    return out


def score_r4_teachers_in_own_spaces(r4_records: list, eval_packs: list, bible_npz_path: Path, bible_raw_dir: Path):
    """Score each of the 5 teachers + GPA_5Fam in their own cached 256-dim spaces (`exp265` 30/50/70/85%)."""
    if not bible_npz_path.exists():
        return {"available": False, "reason": f"Missing {bible_npz_path}"}

    # Verify which eval packs survived `exp265` extraction mask (`ev_ok` across all 7 models)
    pack_id_to_idx = {r["id"]: i for i, r in enumerate(eval_packs)}
    # `targets_bible_english_5fam_gcca_gpa.npz` stores `ev_pt_groups` (pack id per segment point)
    d = dict(np.load(bible_npz_path, allow_pickle=True))
    ev_grps = d["ev_pt_groups"].tolist()
    # Map each pack_idx to its LAST segment point index (= last token of the verse pack!)
    last_pt_for_pack = {}
    for pt_i, gid in enumerate(ev_grps):
        if gid in pack_id_to_idx:
            last_pt_for_pack[pack_id_to_idx[gid]] = pt_i

    # Filter r4_records to pairs where i, j, and all negs have cached teacher states
    valid_rec = [
        r for r in r4_records
        if r["i"] in last_pt_for_pack and r["j"] in last_pt_for_pack and all(k in last_pt_for_pack for k in r["negs"])
    ]
    low_idx = [idx for idx, r in enumerate(valid_rec) if r["tercile"] == "low"]
    cross_idx = [idx for idx, r in enumerate(valid_rec) if r["cross_book"]]

    # Build remapped index array of length len(eval_packs) -> point idx (only valid packs used)
    out = {
        "available": True,
        "n_valid_pairs": len(valid_rec),
        "n_valid_low_tercile": len(low_idx),
        "by_depth": {},
    }

    for dep in (30, 50, 70, 85):
        dep_node = {"by_source": {}, "consensus_minus_best_single": {}}
        aucs_by_src = {}
        rrs_by_src = {}
        # Check exact key naming in `targets_bible_english_5fam_gcca_gpa.npz`
        cand_keys = {}
        for tn in TEACHERS_5:
            for fmt in (f"t_{tn}_{dep}_ev", f"{tn}_{dep}_ev"):
                if fmt in d:
                    cand_keys[tn] = fmt
                    break
        for fmt in (f"myth5_gpa_{dep}_ev", f"gpa5_{dep}_ev", f"bible_gpa_{dep}_ev"):
            if fmt in d:
                cand_keys["GPA_5Fam"] = fmt
                break

        # If individual teacher keys aren't in targets NPZ, compute train-only PCA + GPA directly from raw_torah_bible_*.npz!
        if len(cand_keys) < len(TEACHERS_5) + 1 and bible_raw_dir.exists() and all((bible_raw_dir / f"raw_torah_bible_{t}.npz").exists() for t in TEACHERS_5):
            # Reconstruct exact 256-dim train-fitted PCA + GPA_5Fam on `en_tr` / `en_ev`
            raw = {t: np.load(bible_raw_dir / f"raw_torah_bible_{t}.npz", allow_pickle=True) for t in TEACHERS_5}
            # Slice valid eval points matching `ev_grps`
            sys.path.insert(0, str(bible_npz_path.parent.parent / "exp258_code_lattice"))
            import extract_and_align_code_lattice as cl
            from transformers import AutoTokenizer
            tok = AutoTokenizer.from_pretrained(MODEL_ID)
            q_enc = lambda s: tok.encode(s, add_special_tokens=False)
            tr_rows = [json.loads(l) for l in open(bible_npz_path.parent / "data" / "bible_en_train.jsonl") if l.strip()]
            ev_rows = eval_packs
            all7 = TEACHERS_5 + ("phi4_mini", "olmo3_7b")
            raw7 = {**raw, **{b: np.load(bible_raw_dir / f"raw_torah_bible_{b}.npz", allow_pickle=True) for b in ("phi4_mini", "olmo3_7b")}}

            def _km(rows, sp):
                ks = []
                for ri, r in enumerate(rows):
                    ns = len(r["segs"])
                    ok_m = all(bool(raw7[k][f"{sp}_ok"][ri]) and int(raw7[k][f"{sp}_cnt"][ri]) == ns for k in all7)
                    qi, qp = cl.boundary_token_indices(q_enc, r["segs"], allow_merge_tie=True)
                    ks.append(ok_m and (4 <= len(qi) <= 512) and (len(qp) == ns))
                return np.array(ks, dtype=bool)

            tr_k = _km(tr_rows, "en_tr")
            ev_k = _km(ev_rows, "en_ev")
            Ztr_l, Zev_d = [], {}
            for tn in TEACHERS_5:
                Xtr = cl._slice_keep(raw[tn][f"en_tr_pts_{dep}"], raw[tn]["en_tr_cnt"], raw[tn]["en_tr_ok"], tr_k).astype(np.float64)
                Xev = cl._slice_keep(raw[tn][f"en_ev_pts_{dep}"], raw[tn]["en_ev_cnt"], raw[tn]["en_ev_ok"], ev_k).astype(np.float64)
                zt, ze, _ = cl.pca_project(Xtr, Xev, d_out=256)
                Ztr_l.append(zt)
                Zev_d[tn] = ze
            _, gpa_ev = cl.gpa_consensus(Ztr_l, [Zev_d[t] for t in TEACHERS_5], n_iters=10)
            Zev_d["GPA_5Fam"] = gpa_ev
        else:
            Zev_d = {k: d[v].astype(np.float64) for k, v in cand_keys.items()}

        if not Zev_d:
            continue

        # Extract per-pack last-segment state matrix (N_packs, 256)
        valid_pack_idxs = sorted(last_pt_for_pack.keys())
        p_remap = {p: idx for idx, p in enumerate(valid_pack_idxs)}
        remapped_recs = [
            {**r, "i": p_remap[r["i"]], "j": p_remap[r["j"]], "negs": [p_remap[k] for k in r["negs"]]}
            for r in valid_rec
        ]
        pt_idxs = [last_pt_for_pack[p] for p in valid_pack_idxs]

        for sname, Zmat in Zev_d.items():
            H_packs = Zmat[pt_idxs]
            sim_m = centered_cosine_matrix(H_packs)
            aucs, rrs = score_r4_from_sim_matrix(sim_m, remapped_recs)
            aucs_by_src[sname] = aucs
            rrs_by_src[sname] = rrs
            dep_node["by_source"][sname] = {
                "all_pairs_auc": paired_item_boot_ci(aucs, seed=4100 + dep),
                "all_pairs_mrr": paired_item_boot_ci(rrs, seed=4101 + dep),
                "low_tercile_auc": paired_item_boot_ci(aucs[low_idx], seed=4102 + dep),
                "low_tercile_mrr": paired_item_boot_ci(rrs[low_idx], seed=4103 + dep),
                "cross_book_auc": paired_item_boot_ci(aucs[cross_idx], seed=4104 + dep) if cross_idx else None,
            }

        if "GPA_5Fam" in aucs_by_src and all(t in aucs_by_src for t in TEACHERS_5):
            for split_lbl, idxs in (("all_pairs", list(range(len(remapped_recs)))), ("low_tercile", low_idx)):
                best_t = max(TEACHERS_5, key=lambda t: float(np.mean(aucs_by_src[t][idxs])))
                dep_node["consensus_minus_best_single"][split_lbl] = {
                    "best_single_teacher": best_t,
                    "gpa5_auc_minus_best_single_auc": paired_item_boot_ci(
                        aucs_by_src["GPA_5Fam"][idxs], aucs_by_src[best_t][idxs], seed=4200 + dep
                    ),
                    "gpa5_mrr_minus_best_single_mrr": paired_item_boot_ci(
                        rrs_by_src["GPA_5Fam"][idxs], rrs_by_src[best_t][idxs], seed=4201 + dep
                    ),
                }
        out["by_depth"][f"depth_{dep}"] = dep_node
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=("prep-bundle", "eval"), default="eval")
    ap.add_argument("--bundle-out-dir", type=Path, default=SCRIPT_DIR / "cache" / "test_r_bundle")
    ap.add_argument("--r4-teachers-npz", type=Path, default=None)
    ap.add_argument("--stage1-dir", type=Path, default=SCRIPT_DIR / "results_phase_a_isolation")
    ap.add_argument("--items-py", type=Path, default=None)
    ap.add_argument("--all4-data-dir", type=Path, default=None)
    ap.add_argument("--bible-eval-jsonl", type=Path, default=None)
    ap.add_argument("--bible-npz", type=Path, default=None)
    ap.add_argument("--bible-raw-dir", type=Path, default=None)
    ap.add_argument("--xrefs-txt", type=Path, default=None)
    ap.add_argument("--out-json", type=Path, default=SCRIPT_DIR / "results_phase_a_isolation" / "exploratory_test_r_relational_structure_report.json")
    ap.add_argument("--batch-size", type=int, default=8)
    args = ap.parse_args()

    if args.phase == "prep-bundle":
        prep_r4_teachers_and_all4_bundle(args.bundle_out_dir)
        return
    assert args.xrefs_txt is not None and args.xrefs_txt.exists(), "Pass --xrefs-txt pointing to CC-BY cross_references.txt!"

    t0 = time.time()
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    # Locate Stage 1 helper module (`verify_lora_toggle_guard`, `attach_lora_wrappers`, `load_adapter_into_wrappers`)
    sys.path.insert(0, str(SCRIPT_DIR))
    import run_phase_a_isolation_stage1_cuda as s1

    # Locate items.py
    if args.items_py is not None and args.items_py.exists():
        items_dir = args.items_py.parent
    else:
        cand_dirs = [
            SCRIPT_DIR,
            SCRIPT_DIR.parents[3],  # repo bench/archetypes
        ]
        items_dir = next((d for d in cand_dirs if (d / "items.py").exists()), None)
        assert items_dir is not None, "Cannot find items.py — pass --items-py!"
    sys.path.insert(0, str(items_dir))
    import items as items_mod

    # Locate All-4 training passages & bible_en_eval.jsonl
    all4_texts = []
    if args.all4_data_dir is not None:
        # Load all4_train_texts.jsonl if pre-bundled on GPU box
        bundled = args.all4_data_dir / "all4_train_texts.jsonl"
        if bundled.exists():
            all4_texts = [json.loads(l)["text"] for l in open(bundled) if l.strip()]
    if not all4_texts:
        # Fallback: load from standard exp264/265/266 directories beside repo
        sys_root = Path(os.environ.get("SYSTEMONE_ROOT", str(SCRIPT_DIR.parents[5].parent if len(SCRIPT_DIR.parents) >= 6 else SCRIPT_DIR.parent)))
        for p in (
            sys_root / "exp264_world_myth_jung" / "data" / "world_myth_train.jsonl",
            sys_root / "exp265_torah_bible_myth" / "data" / "bible_en_train.jsonl",
            sys_root / "exp265_torah_bible_myth" / "data" / "torah_he_train.jsonl",
            sys_root / "exp266_formal_logic" / "data" / "logic_train.jsonl",
        ):
            if p.exists():
                all4_texts.extend(json.loads(l)["text"] for l in open(p) if l.strip())
    assert len(all4_texts) >= 1000, f"Expected All-4 train texts for leak audit, found {len(all4_texts)}!"

    # 1. Leak audit FIRST
    leak_audit, clean_a, clean_b = run_leak_audit(items_mod.A, items_mod.B, all4_texts)

    # 2. Load bible_en_eval.jsonl & build R4 pairs + matched negatives
    bible_eval_p = args.bible_eval_jsonl
    if bible_eval_p is None:
        sys_root = Path(os.environ.get("SYSTEMONE_ROOT", str(SCRIPT_DIR.parents[5].parent if len(SCRIPT_DIR.parents) >= 6 else SCRIPT_DIR.parent)))
        bible_eval_p = sys_root / "exp265_torah_bible_myth" / "data" / "bible_en_eval.jsonl"
    assert bible_eval_p.exists(), f"Missing bible_en_eval.jsonl: {bible_eval_p}"
    eval_packs = [json.loads(l) for l in open(bible_eval_p) if l.strip()]
    r4_records, tfidf_sim, r4_meta = build_r4_pairs_and_negatives(eval_packs, args.xrefs_txt)
    r4_low_idx = [idx for idx, r in enumerate(r4_records) if r["tercile"] == "low"]
    r4_cross_idx = [idx for idx, r in enumerate(r4_records) if r["cross_book"]]

    # 3. Load base Qwen/Qwen3-0.6B in exact FP32
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    print(f"[TEST_R] Device={dev} ({gpu_name}) | Loading {MODEL_ID} in exact FP32...", flush=True)
    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.float32).to(dev)
    model.eval()

    # Build R4 baselines: TF-IDF & frozen-token-embedding bag-of-embeddings
    tfidf_aucs, tfidf_rrs = score_r4_from_sim_matrix(tfidf_sim, r4_records)
    with torch.no_grad():
        emb_w = model.model.embed_tokens.weight.detach().float().cpu().numpy()
    boe_vecs = []
    for r in eval_packs:
        ids = tok.encode(r["text"], add_special_tokens=False)[:512]
        boe_vecs.append(emb_w[ids].mean(axis=0))
    boe_sim = centered_cosine_matrix(np.stack(boe_vecs, axis=0))
    boe_aucs, boe_rrs = score_r4_from_sim_matrix(boe_sim, r4_records)

    r4_baselines = {
        "tfidf": {
            "all_pairs_auc": paired_item_boot_ci(tfidf_aucs, seed=4001),
            "all_pairs_mrr": paired_item_boot_ci(tfidf_rrs, seed=4002),
            "low_tercile_auc": paired_item_boot_ci(tfidf_aucs[r4_low_idx], seed=4003),
            "low_tercile_mrr": paired_item_boot_ci(tfidf_rrs[r4_low_idx], seed=4004),
        },
        "frozen_bag_of_embeddings": {
            "all_pairs_auc": paired_item_boot_ci(boe_aucs, seed=4011),
            "all_pairs_mrr": paired_item_boot_ci(boe_rrs, seed=4012),
            "low_tercile_auc": paired_item_boot_ci(boe_aucs[r4_low_idx], seed=4013),
            "low_tercile_mrr": paired_item_boot_ci(boe_rrs[r4_low_idx], seed=4014),
        },
    }

    # Prepare flattened texts for R1 (clean Set A, clean Set B, plus all Set A / Set B sensitivity)
    def flatten_r1(lst):
        out = []
        for _, _, a, t, s in lst:
            out.extend([a, t, s])
        return out

    r1_texts_clean_a = flatten_r1(clean_a)
    r1_texts_clean_b = flatten_r1(clean_b)
    r4_texts = [r["text"] for r in eval_packs]

    # Helper: run ALL four parts (R1, R2, R3, R4) on the currently active model state
    def eval_all_parts_current_model():
        res = {"r1": {}, "r2": {}, "r3": {}, "r4": {}}
        # R1
        for set_lbl, txts, n_it in (("set_a_clean", r1_texts_clean_a, len(clean_a)), ("set_b_clean", r1_texts_clean_b, len(clean_b))):
            if n_it == 0:
                continue
            st_by_b = extract_last_token_states_fp32(model, txts, tok, pad_id, dev, blocks=BLOCKS, batch_size=args.batch_size)
            res["r1"][set_lbl] = {}
            for b in BLOCKS:
                m_c, h_c = score_r1_from_states(st_by_b[b], n_it, remove_pc1=False)
                m_p, h_p = score_r1_from_states(st_by_b[b], n_it, remove_pc1=True)
                res["r1"][set_lbl][f"L{b}"] = {
                    "centered_margin": m_c, "centered_hits": h_c,
                    "pc1_removed_margin": m_p, "pc1_removed_hits": h_p,
                }
        # R2
        for set_lbl, lst in (("set_a_clean", clean_a), ("set_b_clean", clean_b)):
            if not lst:
                continue
            m2, h2 = eval_r2_forced_choice_fp32(model, lst, tok, pad_id, dev, batch_size=max(2, args.batch_size // 2))
            res["r2"][set_lbl] = {"margin": m2, "hits": h2}
        # R3
        a3, lp3 = eval_r3_recall_control_fp32(model, tok, pad_id, dev, batch_size=args.batch_size)
        res["r3"] = {"acc": a3, "logp": lp3}
        # R4
        st_r4 = extract_last_token_states_fp32(model, r4_texts, tok, pad_id, dev, blocks=BLOCKS, batch_size=args.batch_size)
        for b in BLOCKS:
            sim_b = centered_cosine_matrix(st_r4[b])
            aucs_b, rrs_b = score_r4_from_sim_matrix(sim_b, r4_records)
            res["r4"][f"L{b}"] = {"aucs": aucs_b, "rrs": rrs_b}
        return res

    # 4. Capture unwrapped guard logits BEFORE attaching LoRA wrappers, then evaluate BASE
    guard_seqs = [tok.encode(r["text"], add_special_tokens=False)[:256] for r in eval_packs[:8]]
    guard_tuple = s1.capture_unwrapped_guard_logits(model, guard_seqs, pad_id, dev)

    print("[TEST_R] Evaluating BASE model across R1, R2, R3, R4...", flush=True)
    base_res = eval_all_parts_current_model()
    base_r3_acc = float(np.mean(base_res["r3"]["acc"]))
    print(f"[TEST_R:BASE] R3 recall control base accuracy = {base_r3_acc:.3f} (required >= 0.50) | mean_logp = {float(np.mean(base_res['r3']['logp'])):.4f}", flush=True)
    assert base_r3_acc >= 0.50, f"R3 recall control FAILED base accuracy requirement (>=0.50): got {base_r3_acc:.3f}!"

    # 5. Attach LoRA wrappers and evaluate all 4 Stage 1 arms x 5 seeds with verify_lora_toggle_guard on EVERY load,
    #    PLUS pre-run Referee Item 3 POST HOC SWITCHING (`only_G1_L2_8`, blocks 2..8 on / 9..27 off) for pure_jpl & pure_shuf!
    adapter_dir = args.stage1_dir / "adapters"
    wrappers = s1.attach_lora_wrappers(model, rank=16)
    POST_HOC_MAP = {
        "pure_jpl_all4_mega_4d": "pure_jpl_post_hoc_only_G1_L2_8",
        "pure_shuf_all4_mega_4d": "pure_shuf_post_hoc_only_G1_L2_8",
    }
    ALL_EVAL_ARMS = list(ARMS_STAGE1) + list(POST_HOC_MAP.values())
    arm_runs = {a: [] for a in ALL_EVAL_ARMS}
    toggle_guard_max_diff = 0.0
    n_guard_checks = 0

    try:
        for arm in ARMS_STAGE1:
            for sd in SEEDS:
                ap = adapter_dir / f"{arm}_s{sd}.pt"
                assert ap.exists(), f"Missing Stage 1 adapter: {ap}"
                st = torch.load(ap, map_location="cpu", weights_only=True)
                b_scales = s1.load_adapter_into_wrappers(wrappers, st, dev)
                # Mandatory verify_lora_toggle_guard on EVERY load!
                tg = s1.verify_lora_toggle_guard(model, wrappers, b_scales, guard_tuple, dev, label=f"R:{arm}_s{sd}")
                toggle_guard_max_diff = max(toggle_guard_max_diff, float(tg["all_off_max_abs_diff_vs_unwrapped_fp32"]))
                n_guard_checks += 1
                # All-on (primary locked configuration)
                for tag, _, _, _, w in wrappers:
                    w.scale = b_scales[tag]
                    w.enabled = True
                r = eval_all_parts_current_model()
                arm_runs[arm].append(r)
                print(
                    f"  [TEST_R {arm:32s} s={sd}] R3_acc={float(np.mean(r['r3']['acc'])):.3f} "
                    f"R2_A={float(np.mean(r['r2']['set_a_clean']['margin'])):+.4f} "
                    f"R4_L14_lowAUC={float(np.mean(r['r4']['L14']['aucs'][r4_low_idx])):.4f}",
                    flush=True,
                )
                # Post hoc switching (evaluation only, no new training): ONLY G1_L2_8 active (blocks 2..8 on, 9..27 off)
                if arm in POST_HOC_MAP:
                    ph_arm = POST_HOC_MAP[arm]
                    for tag, li, _, _, w in wrappers:
                        w.scale = b_scales[tag]
                        w.enabled = bool(2 <= li <= 8)
                    r_ph = eval_all_parts_current_model()
                    arm_runs[ph_arm].append(r_ph)
                    print(
                        f"  [TEST_R {ph_arm:32s} s={sd}] R3_acc={float(np.mean(r_ph['r3']['acc'])):.3f} "
                        f"R2_A={float(np.mean(r_ph['r2']['set_a_clean']['margin'])):+.4f} "
                        f"R4_L14_lowAUC={float(np.mean(r_ph['r4']['L14']['aucs'][r4_low_idx])):.4f} (POST HOC SWITCHING)",
                        flush=True,
                    )
                del st
    finally:
        s1.detach_lora_wrappers(wrappers)

    # 6. Helper to summarize 5-seed arm arrays vs base and pure_jpl vs other arms (both paired item bootstrap AND 5-seed t-CI!)
    def _summarize_contrast(arrs_a: list, arrs_b: list, seed_base: int):
        # Mean across 5 seeds per item -> paired bootstrap over items (exact MDE for item count!)
        mean_a = np.mean(arrs_a, axis=0)
        mean_b = np.mean(arrs_b, axis=0)
        item_boot = paired_item_boot_ci(mean_a, mean_b, seed=seed_base)
        # Per-seed mean difference -> 5-seed paired t-CI
        if len(arrs_a) == len(arrs_b) and len(arrs_a) > 1:
            s_diffs = [float(np.mean(xa - xb)) for xa, xb in zip(arrs_a, arrs_b)]
            seed_t = five_seed_t_ci(s_diffs)
        else:
            s_diffs = [float(np.mean(xa - mean_b)) for xa in arrs_a]
            seed_t = five_seed_t_ci(s_diffs)
        return {"mean_a": round(float(np.mean(mean_a)), 6), "mean_b": round(float(np.mean(mean_b)), 6), "item_boot": item_boot, "seed_t": seed_t}

    def build_arm_table(getter, seed_base: int):
        b_arr = [getter(base_res)]
        out = {
            "base": paired_item_boot_ci(b_arr[0], seed=seed_base),
            "minus_base": {},
            "pure_jpl_minus_shuf": _summarize_contrast([getter(r) for r in arm_runs["pure_jpl_all4_mega_4d"]], [getter(r) for r in arm_runs["pure_shuf_all4_mega_4d"]], seed_base + 50),
            "pure_jpl_minus_plain_ce_norm054": _summarize_contrast([getter(r) for r in arm_runs["pure_jpl_all4_mega_4d"]], [getter(r) for r in arm_runs["plain_ce_all4_norm054_matched"]], seed_base + 60),
            "pure_jpl_minus_plain_ce_wt2": _summarize_contrast([getter(r) for r in arm_runs["pure_jpl_all4_mega_4d"]], [getter(r) for r in arm_runs["plain_ce_all4_wt2_matched"]], seed_base + 70),
            # Post hoc switching contrasts (secondary; primary endpoints stay on all-on above)
            "post_hoc_only_G1_true_minus_shuf": _summarize_contrast([getter(r) for r in arm_runs["pure_jpl_post_hoc_only_G1_L2_8"]], [getter(r) for r in arm_runs["pure_shuf_post_hoc_only_G1_L2_8"]], seed_base + 80),
            "post_hoc_only_G1_true_minus_all_on_true": _summarize_contrast([getter(r) for r in arm_runs["pure_jpl_post_hoc_only_G1_L2_8"]], [getter(r) for r in arm_runs["pure_jpl_all4_mega_4d"]], seed_base + 85),
            "post_hoc_only_G1_true_minus_plain_ce_norm054": _summarize_contrast([getter(r) for r in arm_runs["pure_jpl_post_hoc_only_G1_L2_8"]], [getter(r) for r in arm_runs["plain_ce_all4_norm054_matched"]], seed_base + 90),
            "post_hoc_only_G1_true_minus_plain_ce_wt2": _summarize_contrast([getter(r) for r in arm_runs["pure_jpl_post_hoc_only_G1_L2_8"]], [getter(r) for r in arm_runs["plain_ce_all4_wt2_matched"]], seed_base + 95),
        }
        for ai, arm in enumerate(ALL_EVAL_ARMS):
            out["minus_base"][arm] = _summarize_contrast([getter(r) for r in arm_runs[arm]], b_arr, seed_base + 10 + ai)
        return out

    # Assemble R1, R2, R3, R4 summaries
    r1_summary = {}
    for set_lbl in ("set_a_clean", "set_b_clean"):
        if set_lbl not in base_res["r1"]:
            continue
        r1_summary[set_lbl] = {}
        for bi, b in enumerate(BLOCKS):
            bk = f"L{b}"
            r1_summary[set_lbl][bk] = {
                "centered_margin": build_arm_table(lambda res, sl=set_lbl, k=bk: res["r1"][sl][k]["centered_margin"], 1000 + bi * 100),
                "centered_hits": build_arm_table(lambda res, sl=set_lbl, k=bk: res["r1"][sl][k]["centered_hits"], 1050 + bi * 100),
                "pc1_removed_margin": build_arm_table(lambda res, sl=set_lbl, k=bk: res["r1"][sl][k]["pc1_removed_margin"], 1500 + bi * 100),
                "pc1_removed_hits": build_arm_table(lambda res, sl=set_lbl, k=bk: res["r1"][sl][k]["pc1_removed_hits"], 1550 + bi * 100),
            }

    r2_summary = {}
    for set_lbl in ("set_a_clean", "set_b_clean"):
        if set_lbl not in base_res["r2"]:
            continue
        r2_summary[set_lbl] = {
            "margin": build_arm_table(lambda res, sl=set_lbl: res["r2"][sl]["margin"], 2000),
            "hits": build_arm_table(lambda res, sl=set_lbl: res["r2"][sl]["hits"], 2100),
        }

    r3_summary = {
        "n_items": len(R3_FACTUAL_ITEMS),
        "base_acc_verified_ge_0p50": bool(base_r3_acc >= 0.50),
        "accuracy": build_arm_table(lambda res: res["r3"]["acc"], 3000),
        "mean_logp": build_arm_table(lambda res: res["r3"]["logp"], 3100),
    }

    r4_student = {}
    for bi, b in enumerate(BLOCKS):
        bk = f"L{b}"
        r4_student[bk] = {
            "all_pairs_auc": build_arm_table(lambda res, k=bk: res["r4"][k]["aucs"], 4000 + bi * 100),
            "all_pairs_mrr": build_arm_table(lambda res, k=bk: res["r4"][k]["rrs"], 4020 + bi * 100),
            "low_tercile_auc": build_arm_table(lambda res, k=bk: res["r4"][k]["aucs"][r4_low_idx], 4040 + bi * 100),
            "low_tercile_mrr": build_arm_table(lambda res, k=bk: res["r4"][k]["rrs"][r4_low_idx], 4060 + bi * 100),
            "cross_book_auc": build_arm_table(lambda res, k=bk: res["r4"][k]["aucs"][r4_cross_idx], 4080 + bi * 100) if r4_cross_idx else None,
        }

    # 7. Teacher + GPA_5Fam R4 scoring in their own spaces (pre-bundled NPZ first, else local exp265 fallback!)
    if args.r4_teachers_npz is not None and args.r4_teachers_npz.exists():
        r4_teachers = score_r4_teachers_from_bundle(r4_records, args.r4_teachers_npz)
    else:
        sys_root = Path(os.environ.get("SYSTEMONE_ROOT", str(SCRIPT_DIR.parents[5].parent if len(SCRIPT_DIR.parents) >= 6 else SCRIPT_DIR.parent)))
        bible_npz = args.bible_npz if args.bible_npz is not None else (sys_root / "exp265_torah_bible_myth" / "targets_bible_english_5fam_gcca_gpa.npz")
        bible_raw = args.bible_raw_dir if args.bible_raw_dir is not None else (sys_root / "exp265_torah_bible_myth" / "cache")
        r4_teachers = score_r4_teachers_in_own_spaces(r4_records, eval_packs, bible_npz, bible_raw)

    # 8. Locked Test R Verdict (STRICTLY on all-on primary configuration; plus secondary POST HOC SWITCHING summary!)
    def _jpl_passes(node, arm_key="pure_jpl_all4_mega_4d", shuf_key="pure_jpl_minus_shuf"):
        mb = node["minus_base"][arm_key]["item_boot"]
        ms = node[shuf_key]["item_boot"]
        return bool(mb["sig_gt_0"] and ms["sig_gt_0"])

    def _compute_verdict(arm_key="pure_jpl_all4_mega_4d", shuf_key="pure_jpl_minus_shuf", ce_key="pure_jpl_minus_plain_ce_norm054"):
        r1_p = [
            f"{sl}:{bk}:{mk}"
            for sl, blk_d in r1_summary.items()
            for bk, m_d in blk_d.items()
            for mk in ("centered_margin", "pc1_removed_margin")
            if _jpl_passes(m_d[mk], arm_key, shuf_key)
        ]
        r2_p = [sl for sl, m_d in r2_summary.items() if _jpl_passes(m_d["margin"], arm_key, shuf_key)]
        r4_p = [bk for bk, m_d in r4_student.items() if _jpl_passes(m_d["low_tercile_auc"], arm_key, shuf_key)]
        r3_acc = bool(r3_summary["accuracy"]["minus_base"][arm_key]["item_boot"]["excludes_zero"])
        r3_lp = bool(r3_summary["mean_logp"]["minus_base"][arm_key]["item_boot"]["excludes_zero"])
        r3_nc = bool((not r3_acc) and (not r3_lp))
        any_rel = bool(r1_p or r2_p or r4_p)
        ce_match = any(not r4_student[bk]["low_tercile_auc"][ce_key]["item_boot"]["sig_gt_0"] for bk in r4_p)
        best_r4_blk = max(
            [f"L{b}" for b in BLOCKS],
            key=lambda bk: float(r4_student[bk]["low_tercile_auc"]["minus_base"][arm_key]["mean_a"]),
        )
        return {
            "r1_passing_cells": r1_p,
            "r2_passing_sets": r2_p,
            "r4_low_tercile_passing_blocks": r4_p,
            "r4_best_block_low_tercile_auc": best_r4_blk,
            "r3_recall_changed_acc": r3_acc,
            "r3_recall_changed_logp": r3_lp,
            "r3_no_change": r3_nc,
            "relational_hypothesis_supported": bool(any_rel and r3_nc),
            "plain_ce_matches_on_r4_passing_blocks": ce_match,
        }

    verdict = _compute_verdict("pure_jpl_all4_mega_4d", "pure_jpl_minus_shuf", "pure_jpl_minus_plain_ce_norm054")
    verdict["r4_teacher_consensus_claim_by_depth"] = (
        {
            dk: dn["consensus_minus_best_single"]
            for dk, dn in r4_teachers.get("by_depth", {}).items()
            if "consensus_minus_best_single" in dn
        }
        if r4_teachers.get("available") else {}
    )
    verdict_post_hoc_g1 = _compute_verdict(
        "pure_jpl_post_hoc_only_G1_L2_8",
        "post_hoc_only_G1_true_minus_shuf",
        "post_hoc_only_G1_true_minus_plain_ce_norm054",
    )

    report = {
        "status": "EXPLORATORY_UNREGISTERED",
        "exploratory_only": True,
        "test": "TEST_R_RELATIONAL_STRUCTURE_SEPARATE_FROM_RECALL",
        "model_id": MODEL_ID,
        "dtype": "float32",
        "gpu_name": gpu_name,
        "toggle_guard_verified_on_every_load": True,
        "n_toggle_guard_checks": n_guard_checks,
        "max_abs_toggle_guard_diff": float(f"{toggle_guard_max_diff:.3e}"),
        "r2_prompt_template": R2_PROMPT_TEMPLATE,
        "r3_source": "100_fixed_single_hop_factual_completions_committed_pre_run_capitals_elements_facts_geo",
        "post_hoc_switching_note": (
            "pure_jpl_post_hoc_only_G1_L2_8 and pure_shuf_post_hoc_only_G1_L2_8 are POST HOC SWITCHING "
            "configurations (blocks 9..27 switched off on saved Stage 1 adapters; no new training). "
            "All primary locked Test R endpoints stay strictly on the all-on configuration."
        ),
        "leak_audit": leak_audit,
        "locked_verdict": verdict,
        "post_hoc_only_G1_L2_8_secondary_verdict": verdict_post_hoc_g1,
        "r1_representation_analogies": r1_summary,
        "r2_behaviour_forced_choice": r2_summary,
        "r3_recall_control": r3_summary,
        "r4_scripture_cross_reference": {
            "meta": r4_meta,
            "baselines": r4_baselines,
            "student_by_block": r4_student,
            "teachers_and_gpa5_own_spaces": r4_teachers,
        },
        "elapsed_sec": round(time.time() - t0, 1),
    }

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    txt = json.dumps(report, indent=2)
    if len(txt.encode("utf-8")) > 1_800_000:
        txt = json.dumps(report, separators=(",", ":"))
    args.out_json.write_text(txt)
    print(f"\n[TEST_R DONE] supported={verdict['relational_hypothesis_supported']} | saved -> {args.out_json} ({args.out_json.stat().st_size / 1e6:.2f} MB) in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
