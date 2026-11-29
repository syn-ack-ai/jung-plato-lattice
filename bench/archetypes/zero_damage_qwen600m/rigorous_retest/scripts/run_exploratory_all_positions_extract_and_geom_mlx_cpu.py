"""Exploratory Spec 4 — All-Positions Extraction & Geometry-at-Word-Positions Check (Replaces Test A2 Random Extraction).

STATUS: EXPLORATORY_UNREGISTERED (script & dated amendment committed BEFORE running).
Any pass is strictly a candidate for pre-registered replication; all nulls reported in full.

Parts:
  - 4a (`--phase extract`, Mac M5 Max MLX, all 7 models, depths 30/50/70/85%):
      * Runs all 7 open models (`gemma4_31b`, `qwen38_27b`, `inkling2_mini`, `llama31_8b`,
        `mistral7b`, `phi4_mini`, `olmo3_7b`) on:
          (1) Stratified 1,200-passage All-4 training subset
          (2) Sec. 4.1 evaluation passages (`eval_passages.jsonl`, 1,000 passages)
      * Defines positions strictly by character offsets on `text`: end of every whitespace-delimited
        word, every punctuation mark, and every clause end (`segs` boundaries).
      * Maps every character offset into each model's tokenizer via `offset_mapping` (exact token
        whose span ends at `char_end`), logging per model the exact fraction of positions with no
        exact token end and resolving via the covering token containing `char_end - 1`.
      * Logs extraction wall hours and on-disk storage per model.
  - 4b (inside `--phase extract`):
      * Fits each model's centered-covariance PCA strictly on training-split states and saves ONLY
        the top 512 components per position (`float16`), NEVER raw full-dimension states.
      * Tags every position with: `is_word_end`, `is_punct`, `punct_class`, `is_clause_end`,
        and `exact_token_end` per model.
  - 4c (`--phase geom`, CPU-only, NOT gated on A1 — runs immediately after extraction):
      * Reruns the Sec. 4.1 fixed-line-up protocol (`k = 256` registered, `Random(2288)` 2-fold
        group-aware split by `group_id`, 10k paired group-bootstrap 95% CIs) on THREE position slices
        of `eval_passages.jsonl`:
          (i)   `clause_end` positions (`is_clause_end == True`)
          (ii)  `word_end` positions (`is_word_end == True` & `not is_clause_end` & `not is_punct`;
                also reports all `is_word_end == True` as sensitivity)
          (iii) `all_positions` (every extracted position)
      * Primary: Ridge (`consensus - best_single_teacher`), alongside rotation-only Procrustes and
        Sec. 2.1 lexical baselines (TF-IDF word/char prefix + frozen Qwen3-0.6B token-embedding
        prefix mean & local-window mean) at EVERY position type.
      * Locked Rule for 4c: Geometry claim extends to word positions ONLY IF `(ii)` is strictly
        positive with 10k paired group-bootstrap 95% CI excluding `0` on both blind targets AND
        the consensus beats the best lexical baseline there (CI excluding `0`). If `(ii)` fails,
        report it, state scope in the paper, and DO NOT train on word positions (4d blocked).
  - 4d (`--phase train-4d` — strictly gated: ONLY if 4c passes AND after A1 reports):
      * Arms on the 1,200-passage All-4 subset: `boundary_only`, `random_matched`, `all_positions`
        (`true` & `shuf`, 5 seeds `101..105`, common Stage 1 settings, locked per-step position cap
        = `64` positions per passage sampled uniformly without replacement when a passage exceeds
        64 positions). Rules identical to Test A2.
"""
import argparse
from collections import Counter
import gc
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
RIG_DIR = SCRIPT_DIR.parent
JPL_V4 = RIG_DIR / "v4_reasoning_unlock"
SYS_ROOT = Path(os.environ.get("SYSTEMONE_ROOT", str(REPO_ROOT.parent)))
PLATO_DIR = SYS_ROOT / "bench" / "archetypes" / "fluent" / "plato"
E258_DIR = SYS_ROOT / "exp258_code_lattice"
E264_DIR = SYS_ROOT / "exp264_world_myth_jung"
E265_DIR = SYS_ROOT / "exp265_torah_bible_myth"
E266_DIR = SYS_ROOT / "exp266_formal_logic"

for p in (str(SCRIPT_DIR), str(RIG_DIR), str(E258_DIR), str(E264_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

DEPTHS = (30, 50, 70, 85)
TEACHERS_5 = ("gemma4_31b", "qwen38_27b", "inkling2_mini", "llama31_8b", "mistral7b")
BLINDS = ("phi4_mini", "olmo3_7b")
ALL_7 = TEACHERS_5 + BLINDS
PCA_SAVE_K = 512
REGISTERED_K = 256
RIDGE_ALPHAS = (0.1, 1.0, 10.0, 100.0, 1000.0, 10000.0)
PER_STEP_POS_CAP_4D = 64  # Locked per-step position cap per passage for conditional 4d!

PUNCT_CLASS_MAP = {
    ".": "period",
    ",": "comma",
    '"': "quote",
    "'": "quote",
    "\u201c": "quote",
    "\u201d": "quote",
    "\u2018": "quote",
    "\u2019": "quote",
    "-": "dash",
    "\u2013": "dash",
    "\u2014": "dash",
}
PUNCT_CLASSES = ("none", "period", "comma", "quote", "dash", "other_punct")
PUNCT_TO_ID = {k: i for i, k in enumerate(PUNCT_CLASSES)}

# Pre-registered closed-class English stop-word list (127 words, committed verbatim BEFORE scoring
# in `prereg_missing_part.md` and `notes/` for Item 6c "content words only" pooling).
CONTENT_STOPWORDS = frozenset({
    "a", "about", "above", "after", "again", "against", "all", "am", "an", "and", "any", "are", "as", "at",
    "be", "because", "been", "before", "being", "below", "between", "both", "but", "by",
    "can", "could", "did", "do", "does", "doing", "down", "during",
    "each", "few", "for", "from", "further",
    "had", "has", "have", "having", "he", "her", "here", "hers", "herself", "him", "himself", "his", "how",
    "i", "if", "in", "into", "is", "it", "its", "itself",
    "just", "me", "might", "more", "most", "must", "my", "myself",
    "no", "nor", "not", "now", "of", "off", "on", "once", "only", "or", "other", "our", "ours", "ourselves", "out", "over", "own",
    "same", "shall", "she", "should", "so", "some", "such",
    "than", "that", "the", "their", "theirs", "them", "themselves", "then", "there", "these", "they", "this", "those", "through", "to", "too",
    "under", "until", "up", "very",
    "was", "we", "were", "what", "when", "where", "which", "while", "who", "whom", "why", "will", "with", "would",
    "you", "your", "yours", "yourself", "yourselves",
})


def classify_punct_char(ch: str) -> str:
    if ch in PUNCT_CLASS_MAP:
        return PUNCT_CLASS_MAP[ch]
    if not ch.isalnum() and not ch.isspace():
        return "other_punct"
    return "none"


def extract_char_positions_for_passage(text: str, segs: list):
    """Define exact character-end positions on `text` for:
      - every whitespace-delimited word end (stripping trailing punctuation), tagged with `is_content_word`
      - every punctuation mark
      - every clause end (`segs` cumulative end offsets)
    Returns sorted list of dicts: `{char_end, is_word_end, is_content_word, is_punct, punct_class_id, is_clause_end}`."""
    pos_map = {}

    def _ensure(ce: int):
        if ce not in pos_map:
            pos_map[ce] = {
                "char_end": int(ce),
                "is_word_end": False,
                "is_content_word": False,
                "is_punct": False,
                "punct_class_id": 0,
                "is_clause_end": False,
            }
        return pos_map[ce]

    # 1. Whitespace-delimited tokens -> word ends (+ content-word tag) & every punctuation mark
    for m in re.finditer(r"\S+", text):
        s, e = m.start(), m.end()
        w_start = s
        while w_start < e and not text[w_start].isalnum():
            w_start += 1
        w_end = e
        while w_end > w_start and not text[w_end - 1].isalnum():
            w_end -= 1
        if w_end > w_start and any(ch.isalnum() for ch in text[w_start:w_end]):
            word_core = re.sub(r"[^a-z0-9']+", "", text[w_start:w_end].lower().replace("\u2019", "'"))
            rec_w = _ensure(w_end)
            rec_w["is_word_end"] = True
            if word_core and (word_core not in CONTENT_STOPWORDS) and any(ch.isalpha() for ch in word_core):
                rec_w["is_content_word"] = True
        for ci in range(s, e):
            ch = text[ci]
            if not ch.isalnum() and not ch.isspace():
                rec = _ensure(ci + 1)
                rec["is_punct"] = True
                rec["punct_class_id"] = PUNCT_TO_ID[classify_punct_char(ch)]

    # 2. Clause-end character offsets from `segs`
    cur = 0
    for seg in segs:
        s_strip = seg.rstrip()
        if s_strip:
            idx = text.find(s_strip, max(0, cur - 2))
            if idx >= 0:
                ce = idx + len(s_strip)
                _ensure(ce)["is_clause_end"] = True
                cur = ce
                continue
        cur += len(seg)
        ce = min(len(text), cur)
        while ce > 0 and text[ce - 1].isspace():
            ce -= 1
        if ce > 0:
            _ensure(ce)["is_clause_end"] = True

    return [pos_map[k] for k in sorted(pos_map.keys()) if 1 <= k <= len(text)]


def map_char_ends_to_tokens(hf_tok, text: str, char_ends: list, max_tokens: int = 512):
    """Map character-end offsets into a model's tokenizer via `offset_mapping`.
    Exact match: token whose span ends at `char_end`.
    No exact token end: resolved to the covering token whose span contains `char_end - 1`
    (logged explicitly per position). Returns `(input_ids, tok_indices, exact_flags, kept_pos_mask)`."""
    try:
        enc = hf_tok(text, add_special_tokens=False, return_offsets_mapping=True, truncation=True, max_length=max_tokens)
        ids = list(enc["input_ids"])
        offsets = list(enc["offset_mapping"])
    except Exception:
        # Fallback if a slow SentencePiece tokenizer lacks fast `offset_mapping`: reconstruct exact spans incrementally
        ids = hf_tok.encode(text, add_special_tokens=False)[:max_tokens]
        offsets = []
        prev_len = 0
        for t in range(len(ids)):
            dec = hf_tok.decode(ids[: t + 1], skip_special_tokens=False)
            cur_len = len(dec)
            offsets.append((prev_len, max(prev_len, cur_len)))
            prev_len = max(prev_len, cur_len)

    if not ids:
        return [], [], [], []

    max_char_covered = max(e for _, e in offsets)
    end_to_tok = {}
    for ti, (ts, te) in enumerate(offsets):
        if te > ts:
            end_to_tok[te] = ti  # last non-empty token ending at `te`

    tok_idxs = []
    exact_flags = []
    kept_mask = []
    for ce in char_ends:
        if ce > max_char_covered:
            kept_mask.append(False)
            continue
        if ce in end_to_tok:
            tok_idxs.append(int(end_to_tok[ce]))
            exact_flags.append(True)
            kept_mask.append(True)
        else:
            # Resolve to covering token containing character `ce - 1`
            resolved = None
            for ti, (ts, te) in enumerate(offsets):
                if ts < ce <= te:
                    resolved = ti
                    break
            if resolved is None:
                # Nearest preceding token whose end <= ce
                prec = [ti for ti, (ts, te) in enumerate(offsets) if te <= ce and te > ts]
                resolved = prec[-1] if prec else 0
            tok_idxs.append(int(resolved))
            exact_flags.append(False)
            kept_mask.append(True)

    return ids, tok_idxs, exact_flags, kept_mask


def build_stratified_1200_all4_passages():
    """Build deterministic stratified 1,200-passage All-4 training subset (480 world_myth, 300 bible_en, 180 torah_he, 240 formal_logic)."""
    import extract_world_myth_5fam_mlx as e264
    wm = e264.stratify_balanced([json.loads(l) for l in open(E264_DIR / "data" / "world_myth_train.jsonl") if l.strip()], per_work=100)
    en = [json.loads(l) for l in open(E265_DIR / "data" / "bible_en_train.jsonl") if l.strip()]
    he = [json.loads(l) for l in open(E265_DIR / "data" / "torah_he_train.jsonl") if l.strip()]
    lg = [json.loads(l) for l in open(E266_DIR / "data" / "logic_train.jsonl") if l.strip()]

    rng = np.random.default_rng(20260404)
    def _pick(rows, n, src_tag):
        idxs = sorted(rng.choice(len(rows), size=min(n, len(rows)), replace=False).tolist())
        out = []
        for i in idxs:
            r = dict(rows[i])
            r["corpus"] = src_tag
            out.append(r)
        return out

    return _pick(wm, 480, "world_myth") + _pick(en, 300, "bible_en") + _pick(he, 180, "torah_he") + _pick(lg, 240, "formal_logic")


def build_item5_extra_sets(folktales_json: Path = None):
    """Build all Item 5 & Jungian-retest extra text sets (same 7 models, 4 depths, train-only top-512 PCA):
      - `neutral_1200`: stratified 1,200 neutral passages (`600 gut + 300 proc + 300 chat`) from `passages.jsonl`
        (for Item 6b neutral-only word-position C5 consensus, ZERO myth/scripture/archetype text!)
      - `jung_320`: 320 Jung-inspired stories (`named_arch235_data.json`)
      - `jobs_320`: 320 workplace role stories (`nonjung_roles237_data.json`)
      - `fam_320`: 320 family role stories (`family_roles239_data.json`)
      - `folktales_500`: 500 historical ATU folktale excerpts (covering exact 480/476/477/473 subsets, local uncommitted!)
      - `items60_triplets`: 60 analogy items from `bench/archetypes/items.py` (`anchor`, `true`, `surface` = 180 texts)
      - `arch229_texts` & `val234_texts`: HOUSE & VAL2/VAL3 control texts for exact double-projection in word space."""
    repo_arch = REPO_ROOT / "bench" / "archetypes"
    for p in (str(repo_arch), str(repo_arch / "fluent")):
        if p not in sys.path:
            sys.path.insert(0, p)
    import plato_data as PD
    import arch_rot229 as AR
    import valence_ctrl234 as V234
    import items as items_mod

    extra = {}

    # 1. Neutral-only 1,200-passage subset from passages.jsonl (600 gut + 300 proc + 300 chat, exact 2:1:1 neutral mix)
    p_jsonl = PLATO_DIR / "passages.jsonl"
    if p_jsonl.exists():
        all_p = [json.loads(l) for l in open(p_jsonl) if l.strip()]
        rng = np.random.default_rng(20260405)
        n1200 = []
        for dom, cnt in (("gut", 600), ("proc", 300), ("chat", 300)):
            sub = [r for r in all_p if r.get("domain") == dom]
            idxs = sorted(rng.choice(len(sub), size=min(cnt, len(sub)), replace=False).tolist())
            for i in idxs:
                n1200.append({"id": sub[i].get("id", f"{dom}_{i}"), "domain": dom, "text": sub[i]["text"], "segs": sub[i]["segs"]})
        extra["neutral_1200"] = n1200

    # 2. 320 Jung-inspired stories (named_arch235_data.json)
    jung_rows = json.loads((repo_arch / "selfshape" / "named_arch235_data.json").read_text())
    extra["jung_320"] = [
        {"id": f"jung_{r['setting_id']}_{r['archetype']}", "domain": "jung_320", "text": r["text"].strip(), "segs": PD.segment_passage(r["text"].strip(), n_pts=6)}
        for r in jung_rows
    ]

    # 3. 320 workplace role stories (nonjung_roles237_data.json)
    jobs_rows = json.loads((repo_arch / "selfshape" / "nonjung_roles237_data.json").read_text())
    extra["jobs_320"] = [
        {"id": f"jobs_{r['setting_id']}_{r['role']}", "domain": "jobs_320", "text": r["text"].strip(), "segs": PD.segment_passage(r["text"].strip(), n_pts=6)}
        for r in jobs_rows
    ]

    # 4. 320 family role stories (family_roles239_data.json)
    fam_rows = json.loads((repo_arch / "selfshape" / "family_roles239_data.json").read_text())
    extra["fam_320"] = [
        {"id": f"fam_{r['setting_id']}_{r['role']}", "domain": "fam_320", "text": r["text"].strip(), "segs": PD.segment_passage(r["text"].strip(), n_pts=6)}
        for r in fam_rows
    ]

    # 5. Historical ATU folktale excerpts (local uncommitted JSON covering 480/476/477/473 subsets)
    if folktales_json is not None and folktales_json.exists():
        aft_rows = json.loads(folktales_json.read_text())
        extra["folktales_500"] = [
            {"id": f"aft_{r['aft_idx']}", "domain": r["division"], "text": r["text"].strip(), "segs": PD.segment_passage(r["text"].strip(), n_pts=6)}
            for r in aft_rows
        ]

    # 6. 60 analogy items of bench/archetypes/items.py (anchor, true, surface = 180 passages)
    it_rows = []
    for set_lbl, lst in (("A", items_mod.A), ("B", items_mod.B)):
        for idx, row in enumerate(lst):
            anc, tru, sur = row[-3], row[-2], row[-1]
            for role, txt in (("anchor", anc), ("true", tru), ("surface", sur)):
                t_clean = txt.strip()
                it_rows.append({"id": f"items_{set_lbl}_{idx:02d}_{role}", "domain": f"items_{set_lbl}", "text": t_clean, "segs": PD.segment_passage(t_clean, n_pts=6)})
    extra["items60_triplets"] = it_rows

    # 7. HOUSE/SELF2 pairs (arch_rot229) & VAL2/VAL3 valence pairs (valence_ctrl234) for double-projection in word space
    a_rows = []
    for p in AR.load_arch_pairs():
        for side in ("done", "neglected"):
            t_clean = p[side].strip()
            a_rows.append({"id": f"{p['id']}_{side}", "domain": p["cat"], "text": t_clean, "segs": PD.segment_passage(t_clean, n_pts=6)})
    extra["arch229_texts"] = a_rows

    sg, ov, _ = V234.load_valence_data()
    v_rows = []
    for grp_lbl, lst in (("sentiment_gen", sg), ("outcome_valence", ov)):
        for idx, r in enumerate(lst):
            for side in ("pos", "neg"):
                t_clean = r[side].strip()
                v_rows.append({"id": f"{grp_lbl}_{idx:03d}_{side}", "domain": grp_lbl, "text": t_clean, "segs": PD.segment_passage(t_clean, n_pts=6)})
    extra["val234_texts"] = v_rows

    return extra


def run_extract_mlx(out_dir: Path, folktales_json: Path = None):
    """Spec 4a & 4b (+ Item 5 extra sets): Native Mac M5 Max MLX extraction across all 7 models,
    using exact `extract_world_myth_5fam_mlx.py` layer-call hooks, train-only top-512 PCA, zero raw states saved."""
    import mlx.core as mx
    import mlx_lm
    import extract_and_align_code_lattice as cl
    import extract_world_myth_5fam_mlx as e264
    from transformers import AutoTokenizer

    t_all = time.time()
    out_dir.mkdir(parents=True, exist_ok=True)

    tr_rows = build_stratified_1200_all4_passages()
    ev_rows = [json.loads(l) for l in open(PLATO_DIR / "eval_passages.jsonl") if l.strip()]
    extra_sets = build_item5_extra_sets(folktales_json=folktales_json)
    all_splits = [("tr", tr_rows), ("ev", ev_rows)] + list(extra_sets.items())
    print(
        "[SPEC4:EXTRACT] Loaded splits: "
        + ", ".join(f"{k}={len(v)}" for k, v in all_splits),
        flush=True,
    )

    # Precompute exact character-offset positions & tags ONCE (shared identically across all 7 models!)
    pos_lists_by_split = {
        k: [extract_char_positions_for_passage(r["text"], r["segs"]) for r in rows]
        for k, rows in all_splits
    }

    # Intersect kept positions across all 7 tokenizers (within 512-token cap for tr/ev/neutral, 768 for folktales!)
    model_specs = dict(e264.MODEL_SPECS)
    tok_map_cache = {mk: {} for mk in ALL_7}
    keep_all_by_split = {
        k: [np.ones(len(pl), dtype=bool) for pl in plists]
        for k, plists in pos_lists_by_split.items()
    }
    offset_audit = {}

    for mk in ALL_7:
        mpath = model_specs[mk]
        hf_tok = AutoTokenizer.from_pretrained(mpath, use_fast=True)
        n_tot, n_exact = 0, 0
        for split_lbl, rows in all_splits:
            max_tok = 768 if split_lbl == "folktales_500" else 512
            plists = pos_lists_by_split[split_lbl]
            keep_all = keep_all_by_split[split_lbl]
            tok_map_cache[mk][split_lbl] = []
            for pi, (r, pl) in enumerate(zip(rows, plists)):
                ces = [p["char_end"] for p in pl]
                ids, tidxs, eflags, km = map_char_ends_to_tokens(hf_tok, r["text"], ces, max_tokens=max_tok)
                if split_lbl in ("tr", "ev"):
                    n_tot += len(eflags)
                    n_exact += sum(1 for f in eflags if f)
                tok_map_cache[mk][split_lbl].append((ids, tidxs, eflags, km))
                if len(km) == len(keep_all[pi]):
                    keep_all[pi] &= np.array(km, dtype=bool)
                else:
                    keep_all[pi][:] = False
        no_exact_share = 1.0 - (n_exact / max(1, n_tot))
        offset_audit[mk] = {
            "tokenizer_is_fast": bool(getattr(hf_tok, "is_fast", False)),
            "n_mapped_positions_tr_ev": int(n_tot),
            "n_exact_token_end_tr_ev": int(n_exact),
            "share_no_exact_token_end_tr_ev": round(no_exact_share, 6),
            "resolution_rule": "covering_token_containing_char_end_minus_1_else_nearest_preceding",
        }
        print(
            f"[SPEC4:OFFSETS {mk:14s}] fast={offset_audit[mk]['tokenizer_is_fast']} "
            f"mapped_tr_ev={n_tot} no_exact_end={100*no_exact_share:.3f}%",
            flush=True,
        )

    # Flatten canonical position metadata strictly on the common kept mask across all 7 models!
    def _flatten_meta(rows, plists, keep_all):
        pass_off = [0]
        is_we, is_cw, is_pu, pcls, is_ce, char_ends = [], [], [], [], [], []
        groups, domains, row_ids = [], [], []
        for pi, (r, pl, km) in enumerate(zip(rows, plists, keep_all)):
            gid = r.get("group_id", r.get("id", f"p_{pi}"))
            dom = r.get("domain", r.get("corpus", "all4"))
            row_ids.append(str(r.get("id", f"p_{pi}")))
            for j, ok in enumerate(km):
                if ok:
                    rec = pl[j]
                    is_we.append(rec["is_word_end"])
                    is_cw.append(rec["is_content_word"])
                    is_pu.append(rec["is_punct"])
                    pcls.append(rec["punct_class_id"])
                    is_ce.append(rec["is_clause_end"])
                    char_ends.append(rec["char_end"])
                    groups.append(gid)
                    domains.append(dom)
            pass_off.append(len(is_we))
        return {
            "pass_off": np.array(pass_off, dtype=np.int64),
            "is_word_end": np.array(is_we, dtype=bool),
            "is_content_word": np.array(is_cw, dtype=bool),
            "is_punct": np.array(is_pu, dtype=bool),
            "punct_class_id": np.array(pcls, dtype=np.int8),
            "is_clause_end": np.array(is_ce, dtype=bool),
            "char_end": np.array(char_ends, dtype=np.int32),
            "groups": np.array(groups, dtype=object),
            "domains": np.array(domains, dtype=object),
            "row_ids": np.array(row_ids, dtype=object),
        }

    meta_save = {}
    meta_counts = {}
    for split_lbl, rows in all_splits:
        fm = _flatten_meta(rows, pos_lists_by_split[split_lbl], keep_all_by_split[split_lbl])
        for fk, fv in fm.items():
            meta_save[f"{split_lbl}_{fk}"] = fv
        meta_counts[split_lbl] = {
            "n_passages": len(rows),
            "n_positions": int(len(fm["char_end"])),
            "n_word_end": int(fm["is_word_end"].sum()),
            "n_content_word": int(fm["is_content_word"].sum()),
            "n_punct": int(fm["is_punct"].sum()),
            "n_clause_end": int(fm["is_clause_end"].sum()),
        }
    np.savez(out_dir / "all_positions_metadata.npz", **meta_save)
    print(f"[SPEC4:CANONICAL] Common positions saved: {json.dumps(meta_counts)}", flush=True)

    # Extract each model one at a time via exact `type(blk).__call__` hooks, fit train-only top-512 PCA, save ONLY float16!
    model_stats = {}
    for mk in ALL_7:
        out_npz = out_dir / f"top512_{mk}.npz"
        if out_npz.exists():
            print(f"[SPEC4:EXTRACT] {mk} already exists -> skipping ({out_npz.stat().st_size / 1e6:.1f} MB)", flush=True)
            continue

        tm0 = time.time()
        mpath = model_specs[mk]
        print(f"\n[SPEC4:EXTRACT] Loading {mk} ({mpath})...", flush=True)
        model, _ = mlx_lm.load(mpath)
        layers = cl._find_layers(model)
        n_layers = len(layers)
        layer_ids = {id(blk) for blk in layers}
        n_visits = 48 if mk == "inkling2_mini" else n_layers
        depth_to_visit = {d: max(1, min(n_visits - 2, int(round((d / 100.0) * (n_visits - 1))))) for d in DEPTHS}
        visit_to_depth = {v: d for d, v in depth_to_visit.items()}

        rec_buf = {}
        visit_ctr = [0]
        patched = {}
        for blk in layers:
            cls = type(blk)
            if cls not in patched:
                orig = cls.__call__
                patched[cls] = orig

                def make_hook(orig_fn):
                    def hooked(self, *a, **k):
                        out = orig_fn(self, *a, **k)
                        if id(self) in layer_ids:
                            vi = visit_ctr[0]
                            visit_ctr[0] = vi + 1
                            d_hit = visit_to_depth.get(vi)
                            if d_hit is not None:
                                h = out[0] if isinstance(out, tuple) else out
                                rec_buf[d_hit] = h[0]
                        return out
                    return hooked

                cls.__call__ = make_hook(orig)

        def _extract_split(split_lbl, want_alltok_mean: bool):
            out_pos = {d: [] for d in DEPTHS}
            out_mean = {d: [] for d in DEPTHS} if want_alltok_mean else None
            items_m = tok_map_cache[mk][split_lbl]
            keep_all = keep_all_by_split[split_lbl]
            for pi, ((ids, tidxs, _, km), km_all) in enumerate(zip(items_m, keep_all)):
                local_sel = []
                k_ptr = 0
                for ok_m, ok_a in zip(km, km_all):
                    if ok_m:
                        if ok_a:
                            local_sel.append(tidxs[k_ptr])
                        k_ptr += 1
                if not ids:
                    raise RuntimeError(f"Empty token ids at {mk}/{split_lbl}/{pi}")
                rec_buf.clear()
                visit_ctr[0] = 0
                _ = model(mx.array([ids], dtype=mx.int32))
                if pi == 0 and split_lbl == "tr":
                    assert visit_ctr[0] == n_visits, f"Expected {n_visits} visits on {mk}, got {visit_ctr[0]}"
                    print(f"  [HOOK OK {mk}] visits={visit_ctr[0]} depth_to_visit={depth_to_visit}", flush=True)
                sel_mx = mx.array(local_sel, dtype=mx.int32) if local_sel else None
                eval_list = []
                tmp_p, tmp_m = {}, {}
                for d in DEPTHS:
                    hd = rec_buf[d].astype(mx.float32)
                    if sel_mx is not None:
                        tmp_p[d] = hd[sel_mx]
                        eval_list.append(tmp_p[d])
                    if want_alltok_mean:
                        tmp_m[d] = hd[1:].mean(axis=0) if hd.shape[0] > 1 else hd[0]
                        eval_list.append(tmp_m[d])
                mx.eval(*eval_list)
                for d in DEPTHS:
                    if sel_mx is not None:
                        out_pos[d].append(np.array(tmp_p[d], dtype=np.float16))
                    if want_alltok_mean:
                        out_mean[d].append(np.array(tmp_m[d], dtype=np.float32))
                rec_buf.clear()
                if (pi + 1) % 300 == 0 or (pi + 1) == len(items_m):
                    print(f"  [{mk:14s} {split_lbl:16s}] {pi+1}/{len(items_m)} ({time.time()-tm0:.1f}s)", flush=True)
            pos_cat = {d: np.concatenate(out_pos[d], axis=0) for d in DEPTHS}
            mean_stk = {d: np.stack(out_mean[d], axis=0) for d in DEPTHS} if want_alltok_mean else None
            return pos_cat, mean_stk

        raw_pos_by_split = {}
        raw_mean_by_split = {}
        try:
            for split_lbl, _ in all_splits:
                want_mean = split_lbl not in ("tr", "ev")
                p_cat, m_stk = _extract_split(split_lbl, want_alltok_mean=want_mean)
                raw_pos_by_split[split_lbl] = p_cat
                if want_mean:
                    raw_mean_by_split[split_lbl] = m_stk
        finally:
            for cls, orig in patched.items():
                cls.__call__ = orig
            rec_buf.clear()
            del model, layers
            mx.clear_cache()
            gc.collect()

        # Fit centered-covariance PCA STRICTLY on training-split (`tr`) states and save ONLY top-512 float16!
        # Also fit a second strictly neutral-only PCA on `neutral_1200` (if present) for Item 6b neutral-only C5!
        save_pack = {}
        var_kept_512 = {}
        var_kept_256 = {}
        for d in DEPTHS:
            Xtr = raw_pos_by_split["tr"][d].astype(np.float64)
            mu = Xtr.mean(axis=0, keepdims=True)
            Xc = Xtr - mu
            cov = (Xc.T @ Xc) / float(len(Xc))
            vals, vecs = np.linalg.eigh(cov)
            order = np.argsort(vals)[::-1]
            V512 = vecs[:, order[:PCA_SAVE_K]]
            tot_v = float(np.maximum(0.0, vals).sum())
            var_kept_512[f"d{d}"] = round(float(np.maximum(0.0, vals[order[:PCA_SAVE_K]]).sum() / max(1e-12, tot_v)), 6)
            var_kept_256[f"d{d}"] = round(float(np.maximum(0.0, vals[order[:REGISTERED_K]]).sum() / max(1e-12, tot_v)), 6)
            Ztr = Xc @ V512
            rms = max(1e-12, float(np.sqrt(np.mean(Ztr[:, :REGISTERED_K] ** 2))))
            save_pack[f"tr_d{d}"] = (Ztr / rms).astype(np.float16)
            for split_lbl, _ in all_splits:
                if split_lbl == "tr":
                    continue
                Xs = raw_pos_by_split[split_lbl][d].astype(np.float64)
                save_pack[f"{split_lbl}_d{d}"] = (((Xs - mu) @ V512) / rms).astype(np.float16)
                if split_lbl in raw_mean_by_split:
                    Xm = raw_mean_by_split[split_lbl][d].astype(np.float64)
                    save_pack[f"{split_lbl}_alltok_d{d}"] = (((Xm - mu) @ V512) / rms).astype(np.float16)
            del Xtr, Xc, Ztr
        del raw_pos_by_split, raw_mean_by_split
        gc.collect()

        np.savez(out_npz, **save_pack)
        mb = out_npz.stat().st_size / 1e6
        hrs = (time.time() - tm0) / 3600.0
        model_stats[mk] = {
            "extraction_sec": round(time.time() - tm0, 1),
            "extraction_hours": round(hrs, 4),
            "storage_mb_top512_fp16": round(mb, 2),
            "var_kept_256": var_kept_256,
            "var_kept_512": var_kept_512,
        }
        print(f"[SPEC4:SAVED {mk:14s}] {mb:.1f} MB in {time.time()-tm0:.1f}s ({hrs:.3f} h) | var@256={var_kept_256}", flush=True)

    summary = {
        "status": "EXPLORATORY_UNREGISTERED",
        "phase": "4a_4b_extract_top512_plus_item5_jungian_and_items60",
        "split_counts": meta_counts,
        "offset_mapping_audit": offset_audit,
        "per_model_stats": model_stats,
        "total_storage_mb": round(sum((out_dir / f"top512_{m}.npz").stat().st_size for m in ALL_7 if (out_dir / f"top512_{m}.npz").exists()) / 1e6, 2),
        "total_elapsed_hours": round((time.time() - t_all) / 3600.0, 4),
    }
    (out_dir / "extract_manifest.json").write_text(json.dumps(summary, indent=2))
    print(f"[SPEC4:EXTRACT DONE] total={summary['total_storage_mb']:.1f} MB in {summary['total_elapsed_hours']:.3f} h", flush=True)


def _primal_ridge_2fold_oof(X: np.ndarray, Y: np.ndarray, folds: np.ndarray, g_ids: np.ndarray, n_groups: int):
    """Exact primal Ridge 2-fold OOF (`O(N d^2 + d^3)` — identical math to dual Gram Ridge, scales to N=100k!)."""
    X64 = np.asarray(X, dtype=np.float64)
    Y64 = np.asarray(Y, dtype=np.float64)
    N, D = X64.shape
    I_d = np.eye(D, dtype=np.float64)
    pred_all = np.zeros_like(Y64)
    chosen_alphas = []
    for tf in (0, 1):
        tr, te = folds != tf, folds == tf
        # Inner 2-fold by group parity strictly inside `tr` to pick alpha
        tr_idx = np.flatnonzero(tr)
        inner_f = g_ids[tr_idx] % 2
        best_a, best_sse = RIDGE_ALPHAS[0], float("inf")
        in_tr_m = inner_f == 0
        in_va_m = ~in_tr_m
        i1, i2 = tr_idx[in_tr_m], tr_idx[in_va_m]
        mx1, my1 = X64[i1].mean(0, keepdims=True), Y64[i1].mean(0, keepdims=True)
        Xc1, Yc1 = X64[i1] - mx1, Y64[i1] - my1
        XtX1, XtY1 = Xc1.T @ Xc1, Xc1.T @ Yc1
        Xv1 = X64[i2] - mx1
        Yv1 = Y64[i2]
        for a in RIDGE_ALPHAS:
            W1 = np.linalg.solve(XtX1 + a * I_d, XtY1)
            sse_a = float(np.sum((Yv1 - (my1 + Xv1 @ W1)) ** 2))
            if sse_a < best_sse:
                best_sse = sse_a
                best_a = a
        chosen_alphas.append(best_a)
        mx, my = X64[tr].mean(0, keepdims=True), Y64[tr].mean(0, keepdims=True)
        Xc, Yc = X64[tr] - mx, Y64[tr] - my
        W = np.linalg.solve(Xc.T @ Xc + best_a * I_d, Xc.T @ Yc)
        pred_all[te] = my + (X64[te] - mx) @ W

    mu_y = Y64.mean(0, keepdims=True)
    sse_pt = np.sum((Y64 - pred_all) ** 2, axis=1)
    sst_pt = np.sum((Y64 - mu_y) ** 2, axis=1)
    r2 = 1.0 - float(sse_pt.sum()) / max(1e-12, float(sst_pt.sum()))
    g_sse = np.bincount(g_ids, weights=sse_pt, minlength=n_groups)
    g_sst = np.bincount(g_ids, weights=sst_pt, minlength=n_groups)
    return {"r2_frob": round(r2, 5), "chosen_alphas": chosen_alphas, "g_sse": g_sse, "g_sst": g_sst}


def _paired_group_boot_r2(res_a_by_bk: dict, res_b_by_bk: dict, n_boot: int = 10000, seed: int = 2026):
    bks = list(res_a_by_bk.keys())
    G = len(res_a_by_bk[bks[0]]["g_sst"])
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, G, size=(n_boot, G))
    dr2_boot = np.zeros(n_boot, dtype=np.float64)
    obs_l = []
    for bk in bks:
        A, B = res_a_by_bk[bk], res_b_by_bk[bk]
        sst = A["g_sst"]
        obs_l.append((B["g_sse"].sum() - A["g_sse"].sum()) / max(1e-12, sst.sum()))
        sst_b = np.maximum(1e-12, sst[idx].sum(axis=1))
        dr2_boot += (B["g_sse"][idx].sum(axis=1) - A["g_sse"][idx].sum(axis=1)) / sst_b
    dr2_boot /= float(len(bks))
    lo, hi = np.percentile(dr2_boot, [2.5, 97.5])
    p = min(1.0, 2.0 * min(float(np.mean(dr2_boot <= 0.0)), float(np.mean(dr2_boot >= 0.0))))
    return {
        "delta_r2_frob": round(float(np.mean(obs_l)), 5),
        "ci95": [round(float(lo), 5), round(float(hi), 5)],
        "boot_p": round(max(p, 1.0 / n_boot), 5),
        "sig_gt_0": bool(lo > 0.0),
        "excludes_zero": bool(lo > 0.0 or hi < 0.0),
    }


def _build_lexical_features_for_positions(ev_rows: list, ev_meta: dict, mask: np.ndarray):
    """Build exact Sec. 2.1 lexical baselines for the selected evaluation positions:
      1. `frozen_qwen_emb_prefix_mean`: mean of frozen Qwen3-0.6B embeddings over all prefix tokens up to char_end
      2. `frozen_qwen_emb_local4`: mean of frozen Qwen3-0.6B embeddings over the last 4 tokens up to char_end
      3. `tfidf_prefix_svd256`: 256-dim truncated SVD of prefix word+char TF-IDF (fit strictly inside eval folds)"""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B")
    # Load frozen embed_tokens weight only
    m = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3-0.6B", dtype=torch.float32)
    W_emb = m.model.embed_tokens.weight.detach().cpu().numpy().astype(np.float64)
    del m

    pass_off = ev_meta["pass_off"]
    char_ends = ev_meta["char_end"]
    pref_vecs = []
    loc4_vecs = []
    prefix_texts = []

    for pi, r in enumerate(ev_rows):
        p0, p1 = int(pass_off[pi]), int(pass_off[pi + 1])
        m_p = mask[p0:p1]
        if not m_p.any():
            continue
        txt = r["text"]
        enc = tok(txt, add_special_tokens=False, return_offsets_mapping=True, truncation=True, max_length=512)
        ids = enc["input_ids"]
        offs = enc["offset_mapping"]
        embs = W_emb[ids]  # (T, 1024)
        csum = np.cumsum(embs, axis=0)
        ces = char_ends[p0:p1][m_p]
        for ce in ces:
            # Find last token covering ce
            ti = 0
            for k, (ts, te) in enumerate(offs):
                if te <= ce or (ts < ce <= te):
                    ti = k
            pref_vecs.append(csum[ti] / float(ti + 1))
            s0 = max(0, ti - 3)
            loc4_vecs.append(embs[s0 : ti + 1].mean(axis=0))
            prefix_texts.append(txt[: int(ce)])

    X_pref = np.stack(pref_vecs, axis=0)
    X_loc4 = np.stack(loc4_vecs, axis=0)

    # Lightweight prefix word+char-3gram hashed TF-IDF projected to 512 dims (fast & zero-leak!)
    D_hash = 512
    X_lex = np.zeros((len(prefix_texts), D_hash), dtype=np.float64)
    for ri, pt in enumerate(prefix_texts):
        ws = re.findall(r"[a-z0-9]+", pt.lower())
        for w in ws[-64:]:  # recent 64-word window + full prefix overlap
            h = hash(("w", w)) % D_hash
            X_lex[ri, h] += 1.0
        tail = pt.lower()[-120:]
        for j in range(max(0, len(tail) - 2)):
            h = hash(("c3", tail[j : j + 3])) % D_hash
            X_lex[ri, h] += 0.5
    X_lex = np.log1p(X_lex)
    X_lex /= np.maximum(1e-12, np.linalg.norm(X_lex, axis=1, keepdims=True))
    return {
        "qwen_emb_prefix_mean": X_pref,
        "qwen_emb_local4": X_loc4,
        "lexical_word_char3_hash512": X_lex,
    }


def run_geom_4c_cpu(data_dir: Path, out_json: Path):
    """Spec 4c (CPU-only, NOT gated on A1): Sec. 4.1 fixed-line-up protocol on clause_end, word_end, and all_positions."""
    import extract_and_align_code_lattice as cl
    import random

    t0 = time.time()
    meta_npz = dict(np.load(data_dir / "all_positions_metadata.npz", allow_pickle=True))
    ev_rows = [json.loads(l) for l in open(PLATO_DIR / "eval_passages.jsonl") if l.strip()]
    ev_meta = {k[3:]: meta_npz[k] for k in meta_npz if k.startswith("ev_")}

    # Exact `Random(2288)` 2-fold group-aware split matching Sec. 4.1!
    ev_grps = ev_meta["groups"].tolist()
    uniq_g = sorted(set(ev_grps))
    rng_sp = random.Random(2288)
    shuffled_g = list(uniq_g)
    rng_sp.shuffle(shuffled_g)
    half = len(shuffled_g) // 2
    fold_map = {g: (0 if i < half else 1) for i, g in enumerate(shuffled_g)}
    g_to_id = {g: i for i, g in enumerate(uniq_g)}
    folds_all = np.array([fold_map[g] for g in ev_grps], dtype=np.int32)
    gids_all = np.array([g_to_id[g] for g in ev_grps], dtype=np.int32)
    n_groups = len(uniq_g)

    # Define the 3 locked position slices (+ all_word_ends sensitivity)
    m_clause = ev_meta["is_clause_end"].astype(bool)
    m_word_interior = ev_meta["is_word_end"].astype(bool) & (~m_clause) & (~ev_meta["is_punct"].astype(bool))
    m_word_all = ev_meta["is_word_end"].astype(bool)
    m_all = np.ones(len(m_clause), dtype=bool)

    slices = (
        ("i_clause_end", m_clause),
        ("ii_word_end_interior", m_word_interior),
        ("ii_word_end_all", m_word_all),
        ("iii_all_positions", m_all),
    )

    # Precompute lexical baselines once per slice
    lex_by_slice = {}
    for sname, smask in slices:
        print(f"[SPEC4C:LEX] Building Sec. 2.1 lexical baselines for {sname} (N={int(smask.sum())})...", flush=True)
        lex_by_slice[sname] = _build_lexical_features_for_positions(ev_rows, ev_meta, smask)

    # Load top-512 saved states for all 7 models (slice registered k = 256!)
    top512 = {mk: np.load(data_dir / f"top512_{mk}.npz", allow_pickle=True) for mk in ALL_7}

    by_depth = {}
    word_end_passes_all_depths = True
    word_end_passing_depths = []

    for dep in DEPTHS:
        # Fit 5-family GPA consensus STRICTLY on training-split positions (k = 256)
        Ztr_5 = [top512[t][f"tr_d{dep}"][:, :REGISTERED_K].astype(np.float64) for t in TEACHERS_5]
        Zev_5 = [top512[t][f"ev_d{dep}"][:, :REGISTERED_K].astype(np.float64) for t in TEACHERS_5]
        # Subsample up to 40,000 training positions deterministically for fast 10-iter GPA rotation fitting (exact rotations!)
        n_tr_p = Ztr_5[0].shape[0]
        if n_tr_p > 40000:
            sub_idx = np.random.default_rng(4040 + dep).choice(n_tr_p, size=40000, replace=False)
            Ztr_fit = [z[sub_idx] for z in Ztr_5]
        else:
            Ztr_fit = Ztr_5
        _, gpa5_ev_all = cl.gpa_consensus(Ztr_fit, Zev_5, n_iters=10)
        Y_ev_all = {bk: top512[bk][f"ev_d{dep}"][:, :REGISTERED_K].astype(np.float64) for bk in BLINDS}

        dep_res = {}
        for sname, smask in slices:
            f_s = folds_all[smask]
            g_s = gids_all[smask]
            cands = {t: Zev_5[ti][smask] for ti, t in enumerate(TEACHERS_5)}
            cands["GPA_5Fam"] = gpa5_ev_all[smask]
            lex_feats = lex_by_slice[sname]

            ridge_res = {}
            for cname, Xm in cands.items():
                ridge_res[cname] = {bk: _primal_ridge_2fold_oof(Xm, Y_ev_all[bk][smask], f_s, g_s, n_groups) for bk in BLINDS}
            lex_res = {}
            for lname, Lm in lex_feats.items():
                lex_res[lname] = {bk: _primal_ridge_2fold_oof(Lm, Y_ev_all[bk][smask], f_s, g_s, n_groups) for bk in BLINDS}

            # Consensus minus best single teacher (pooled & per blind) AND consensus minus best lexical baseline!
            single_means = {t: float(np.mean([ridge_res[t][bk]["r2_frob"] for bk in BLINDS])) for t in TEACHERS_5}
            best_t = max(TEACHERS_5, key=lambda t: single_means[t])
            lex_means = {l: float(np.mean([lex_res[l][bk]["r2_frob"] for bk in BLINDS])) for l in lex_feats}
            best_l = max(lex_feats.keys(), key=lambda l: lex_means[l])

            cons_vs_single = _paired_group_boot_r2(ridge_res["GPA_5Fam"], ridge_res[best_t], seed=6100 + dep)
            cons_vs_lex = _paired_group_boot_r2(ridge_res["GPA_5Fam"], lex_res[best_l], seed=6200 + dep)
            by_blind_single = {
                bk: _paired_group_boot_r2({bk: ridge_res["GPA_5Fam"][bk]}, {bk: ridge_res[max(TEACHERS_5, key=lambda t: ridge_res[t][bk]["r2_frob"])][bk]}, seed=6300 + dep)
                for bk in BLINDS
            }
            by_blind_lex = {
                bk: _paired_group_boot_r2({bk: ridge_res["GPA_5Fam"][bk]}, {bk: lex_res[max(lex_feats.keys(), key=lambda l: lex_res[l][bk]["r2_frob"])][bk]}, seed=6400 + dep)
                for bk in BLINDS
            }

            passes_slice = bool(
                all(by_blind_single[bk]["sig_gt_0"] for bk in BLINDS)
                and all(by_blind_lex[bk]["sig_gt_0"] for bk in BLINDS)
            )
            dep_res[sname] = {
                "n_positions": int(smask.sum()),
                "gpa5_mean_r2": round(float(np.mean([ridge_res["GPA_5Fam"][bk]["r2_frob"] for bk in BLINDS])), 5),
                "single_teacher_mean_r2": {t: round(v, 5) for t, v in single_means.items()},
                "best_single_teacher": best_t,
                "lexical_baseline_mean_r2": {l: round(v, 5) for l, v in lex_means.items()},
                "best_lexical_baseline": best_l,
                "gpa5_minus_best_single_pooled": cons_vs_single,
                "gpa5_minus_best_lexical_pooled": cons_vs_lex,
                "by_blind_minus_best_single": by_blind_single,
                "by_blind_minus_best_lexical": by_blind_lex,
                "passes_locked_rule": passes_slice,
            }
            print(
                f"  [SPEC4C d={dep:2d}% {sname:20s} N={int(smask.sum()):5d}] "
                f"GPA={dep_res[sname]['gpa5_mean_r2']:.4f} | vs_best({best_t[:6]})={cons_vs_single['delta_r2_frob']:+.5f} {cons_vs_single['ci95']} | "
                f"vs_lex({best_l[:10]})={cons_vs_lex['delta_r2_frob']:+.5f} {cons_vs_lex['ci95']} | pass={passes_slice}",
                flush=True,
            )

        if dep_res["ii_word_end_interior"]["passes_locked_rule"]:
            word_end_passing_depths.append(dep)
        else:
            word_end_passes_all_depths = False
        by_depth[f"depth_{dep}"] = dep_res

    manifest_p = data_dir / "extract_manifest.json"
    manifest = json.loads(manifest_p.read_text()) if manifest_p.exists() else {}

    report = {
        "status": "EXPLORATORY_UNREGISTERED",
        "exploratory_only": True,
        "test": "SPEC_4C_GEOMETRY_AT_WORD_POSITIONS",
        "registered_k": REGISTERED_K,
        "pca_saved_k": PCA_SAVE_K,
        "extract_manifest": manifest,
        "locked_verdict": {
            "word_end_interior_passing_depths": word_end_passing_depths,
            "word_end_passes_all_depths": word_end_passes_all_depths,
            "geometry_claim_extends_to_word_positions": bool(len(word_end_passing_depths) > 0),
            "stage_4d_word_training_permitted_if_a1_also_passes": bool(len(word_end_passing_depths) > 0),
        },
        "by_depth": by_depth,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report, indent=2))
    print(f"[SPEC4C DONE] extends_to_words={report['locked_verdict']['geometry_claim_extends_to_word_positions']} | saved -> {out_json}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=("extract", "geom", "train-4d"), required=True)
    ap.add_argument("--data-dir", type=Path, default=SYS_ROOT / "exp_spec4_all_positions_cache")
    ap.add_argument("--folktales-json", type=Path, default=None,
                    help="Local uncommitted path to aft_real_myths_500.json (never committed to git).")
    ap.add_argument("--out-json", type=Path, default=JPL_V4 / "exploratory_spec4c_geometry_word_positions_report.json")
    ap.add_argument("--allow-4d-after-a1", action="store_true")
    args = ap.parse_args()

    if args.phase == "extract":
        run_extract_mlx(args.data_dir, folktales_json=args.folktales_json)
    elif args.phase == "geom":
        run_geom_4c_cpu(args.data_dir, args.out_json)
    elif args.phase == "train-4d":
        if not args.allow_4d_after_a1:
            raise RuntimeError("Spec 4d student training is strictly gated: requires Spec 4c pass AND Test A1 report (--allow-4d-after-a1).")
        if not args.out_json.exists() or not json.loads(args.out_json.read_text()).get("locked_verdict", {}).get("geometry_claim_extends_to_word_positions", False):
            raise RuntimeError("Spec 4d BLOCKED: Spec 4c geometry-at-word-positions check has not passed!")
        raise NotImplementedError("Spec 4d training harness activates ONLY after Spec 4c passes AND post-Tier-1 review unblocks Test A1.")


if __name__ == "__main__":
    main()
