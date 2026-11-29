"""Exploratory Test A, Step A0 (CPU): Token Census at Read Positions (`tr_pts`) for All-4 and Exp 257.

STATUS: EXPLORATORY_UNREGISTERED. Committed prior to execution.
Allowed to run before Tier 1 because it is a deterministic count on the training inputs (not a model outcome).

Computes exact punctuation-class and token-class shares at the alignment read positions (`tr_pts`)
beside the exact same shares over ALL tokens in the passages for:
  1. All-4 training set (`targets_all4_myth_bible_torah_logic_5fam_gcca_gpa.npz`, overall + broken down
     by each of the 4 sub-corpora from `all4_phase_a_isolation_aux.npz`), and
  2. Exp 257 training set (`targets_qwen600m_rival30_50.npz`, both exact 1,200-passage stratified
     `fit_idx` [seed=2026] AND full training pool, overall + broken down by domain `myth/gut/proc/chat`).

Token classes at read positions vs. all tokens (mutually exclusive & exhaustive):
  - Punctuation subclasses (union = `any_punctuation`):
      * `period`      (contains `.` or Hebrew sof-pasuk `׃`, and no alphanumeric chars)
      * `comma`       (contains `,` and no period/alnum)
      * `quote`       (contains `"`, `'`, `“`, `”`, `‘`, `’` and no period/comma/alnum)
      * `dash`        (contains `—`, `–`, `-` and no period/comma/quote/alnum)
      * `newline`     (contains `\n` or `\r`, pure whitespace/control)
      * `other_punct` (any remaining non-alnum punctuation token such as `;`, `:`, `?`, `!`, `)`, `]`)
  - Non-punctuation classes:
      * `whitespace_only` (pure spaces/tabs without newline)
      * `alnum_word`      (contains alphanumeric characters; also reports `alnum_with_trailing_punct`
                           separately as a diagnostic sub-flag in case a BPE token bundles word+punct!)
Also reports `contains_any_punct_char` (even if bundled with letters) and top-25 read tokens vs. all tokens.
"""
from collections import Counter
import json
from pathlib import Path
import sys
import time
import unicodedata

import numpy as np
from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parent
EXP263_DIR = ROOT if (ROOT / "cache").exists() else ROOT.parent / "exp263_reasoning_unlock"
EXP257_DIR = ROOT.parent / "exp257_rigorous"
for p in (str(ROOT), str(EXP257_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

import eval_rigorous as ev  # noqa: E402
import recipe_rigorous as rec  # noqa: E402

MODEL_ID = "Qwen/Qwen3-0.6B"
PUNCT_SUBCLASSES = ("period", "comma", "quote", "dash", "newline", "other_punct")
ALL_CLASSES = PUNCT_SUBCLASSES + ("whitespace_only", "alnum_word")


def classify_token_string(s: str):
    """Classify a decoded Qwen3 token string into exact mutually-exclusive A0 classes + sub-flags."""
    if not s:
        return "other_punct", False, False
    has_nl = ("\n" in s) or ("\r" in s)
    has_alnum = any(c.isalnum() for c in s)
    has_punct_char = any(unicodedata.category(c)[0] == "P" or c in ("׃",) for c in s)

    if has_alnum:
        return "alnum_word", bool(has_punct_char), bool(has_nl)

    # Pure non-alphanumeric token
    if has_nl and all(c.isspace() for c in s):
        return "newline", False, True
    if all(c.isspace() for c in s):
        return "whitespace_only", False, False

    st = s.strip()
    if any(ch in st for ch in (".", "\u05c3")):  # period or Hebrew sof-pasuk
        return "period", True, has_nl
    if "," in st:
        return "comma", True, has_nl
    if any(ch in st for ch in ('"', "'", "\u201c", "\u201d", "\u2018", "\u2019")):
        return "quote", True, has_nl
    if any(ch in st for ch in ("\u2014", "\u2013", "-")):
        return "dash", True, has_nl
    if has_nl:
        return "newline", has_punct_char, True
    return "other_punct", True, False


def build_vocab_census_lookup(tok, max_id: int):
    cls_id = np.zeros(max_id + 1, dtype=np.int8)
    has_p = np.zeros(max_id + 1, dtype=np.bool_)
    has_nl = np.zeros(max_id + 1, dtype=np.bool_)
    dec_str = [""] * (max_id + 1)
    c_to_i = {c: i for i, c in enumerate(ALL_CLASSES)}
    for tid in range(max_id + 1):
        s = tok.decode([tid], clean_up_tokenization_spaces=False)
        dec_str[tid] = s
        cname, hp, hnl = classify_token_string(s)
        cls_id[tid] = c_to_i[cname]
        has_p[tid] = hp
        has_nl[tid] = hnl
    return {"cls_id": cls_id, "has_p": has_p, "has_nl": has_nl, "dec_str": dec_str}


def summarize_token_ids(tids: np.ndarray, lut: dict):
    n = int(len(tids))
    if n == 0:
        return {"n_tokens": 0}
    cids = lut["cls_id"][tids]
    cnts = np.bincount(cids, minlength=len(ALL_CLASSES))
    shares = {c: round(float(cnts[i]) / n, 6) for i, c in enumerate(ALL_CLASSES)}
    counts = {c: int(cnts[i]) for i, c in enumerate(ALL_CLASSES)}
    punct_total_share = round(sum(shares[c] for c in PUNCT_SUBCLASSES), 6)
    punct_excl_nl_share = round(sum(shares[c] for c in PUNCT_SUBCLASSES if c != "newline"), 6)
    any_punct_char_share = round(float(lut["has_p"][tids].mean()), 6)
    alnum_with_punct = round(float(((cids == ALL_CLASSES.index("alnum_word")) & lut["has_p"][tids]).mean()), 6)

    top25 = [
        {"token_id": int(tid), "token_repr": repr(lut["dec_str"][int(tid)]), "count": int(cnt), "share": round(cnt / n, 6)}
        for tid, cnt in Counter(tids.tolist()).most_common(25)
    ]
    return {
        "n_tokens": n,
        "punctuation_total_incl_newline_share": punct_total_share,
        "punctuation_excl_newline_share": punct_excl_nl_share,
        "any_token_containing_punct_char_share": any_punct_char_share,
        "alnum_bundled_with_punct_share": alnum_with_punct,
        "class_shares": shares,
        "class_counts": counts,
        "top25_tokens": top25,
    }


def census_dataset(ids_flat, ids_off, pts_flat, pts_off, passage_indices, lut, group_labels=None):
    all_tids = []
    read_tids = []
    read_prev_tids = []
    read_next_tids = []
    read_is_last_tok = 0
    by_grp_all = {}
    by_grp_read = {}

    for pi in passage_indices:
        a, b = int(ids_off[pi]), int(ids_off[pi + 1])
        ids = ids_flat[a:b].astype(np.int64)[:512]
        pa, pb = int(pts_off[pi]), int(pts_off[pi + 1])
        pts = np.clip(pts_flat[pa:pb].astype(np.int64), 0, len(ids) - 1)
        if len(ids) < 2 or len(pts) == 0:
            continue
        r_t = ids[pts]
        all_tids.append(ids)
        read_tids.append(r_t)
        read_prev_tids.append(ids[np.maximum(0, pts - 1)])
        read_next_tids.append(ids[np.minimum(len(ids) - 1, pts + 1)])
        read_is_last_tok += int(np.sum(pts == len(ids) - 1))
        if group_labels is not None:
            g = str(group_labels[pi])
            by_grp_all.setdefault(g, []).append(ids)
            by_grp_read.setdefault(g, []).append(r_t)

    all_arr = np.concatenate(all_tids, axis=0)
    read_arr = np.concatenate(read_tids, axis=0)
    prev_arr = np.concatenate(read_prev_tids, axis=0)
    next_arr = np.concatenate(read_next_tids, axis=0)

    out = {
        "n_passages": int(len(passage_indices)),
        "mean_read_positions_per_passage": round(len(read_arr) / max(1, len(passage_indices)), 4),
        "frac_read_positions_at_passage_end": round(read_is_last_tok / max(1, len(read_arr)), 6),
        "read_positions": summarize_token_ids(read_arr, lut),
        "all_tokens": summarize_token_ids(all_arr, lut),
        "token_immediately_before_read_pos": summarize_token_ids(prev_arr, lut),
        "token_immediately_after_read_pos": summarize_token_ids(next_arr, lut),
    }
    if group_labels is not None:
        out["by_subcorpus"] = {
            g: {
                "read_positions": summarize_token_ids(np.concatenate(by_grp_read[g], axis=0), lut),
                "all_tokens": summarize_token_ids(np.concatenate(by_grp_all[g], axis=0), lut),
            }
            for g in sorted(by_grp_read)
        }
    return out


def main():
    t0 = time.time()
    paths = ev.default_paths()
    tok = AutoTokenizer.from_pretrained(MODEL_ID)

    d_all4 = dict(np.load(EXP263_DIR / "cache" / "targets_all4_myth_bible_torah_logic_5fam_gcca_gpa.npz", allow_pickle=True))
    aux = dict(np.load(EXP263_DIR / "cache" / "all4_phase_a_isolation_aux.npz", allow_pickle=True))
    d_257 = dict(np.load(paths["targets_npz"], allow_pickle=True))

    max_id = int(max(int(d_all4["tr_ids_flat"].max()), int(d_257["tr_ids_flat"].max()), tok.vocab_size - 1))
    print(f"[A0] Building vocab lookup up to token id {max_id}...", flush=True)
    lut = build_vocab_census_lookup(tok, max_id)

    # 1. All-4 training set (with exact sub-corpus labels from aux)
    n_all4 = len(d_all4["tr_ids_off"]) - 1
    canon_names = [str(x) for x in aux["canon_names"].tolist()]
    all4_labels = [canon_names[int(cid)] for cid in aux["passage_canon_id"].tolist()]
    res_all4 = census_dataset(
        d_all4["tr_ids_flat"], d_all4["tr_ids_off"], d_all4["tr_pts_flat"], d_all4["tr_pts_off"],
        list(range(n_all4)), lut, group_labels=all4_labels,
    )

    # 2. Exp 257 training set (exact 1,200-passage stratified fit_idx AND full pool)
    n_257 = len(d_257["tr_ids_off"]) - 1
    fit_idx_257, _ = rec.select_stratified_indices(d_257["tr_domains"], n_fit=1200, seed=2026)
    dom_257 = [str(x) for x in d_257["tr_domains"].tolist()]
    res_257_fit = census_dataset(
        d_257["tr_ids_flat"], d_257["tr_ids_off"], d_257["tr_pts_flat"], d_257["tr_pts_off"],
        [int(i) for i in fit_idx_257], lut, group_labels=dom_257,
    )
    res_257_full = census_dataset(
        d_257["tr_ids_flat"], d_257["tr_ids_off"], d_257["tr_pts_flat"], d_257["tr_pts_off"],
        list(range(n_257)), lut, group_labels=dom_257,
    )

    for tag, r in (("All-4 (train)", res_all4), ("Exp 257 (fit_1200)", res_257_fit), ("Exp 257 (full_pool)", res_257_full)):
        rp, at = r["read_positions"], r["all_tokens"]
        print(
            f"\n[A0:{tag}] passages={r['n_passages']} read_pts={rp['n_tokens']} (mean/pass={r['mean_read_positions_per_passage']}) | "
            f"all_tok={at['n_tokens']}"
        )
        print(
            f"  punct_total(incl nl): read={rp['punctuation_total_incl_newline_share']*100:.2f}% vs all={at['punctuation_total_incl_newline_share']*100:.2f}% | "
            f"punct(excl nl): read={rp['punctuation_excl_newline_share']*100:.2f}% vs all={at['punctuation_excl_newline_share']*100:.2f}% | "
            f"any_punct_char: read={rp['any_token_containing_punct_char_share']*100:.2f}% vs all={at['any_token_containing_punct_char_share']*100:.2f}%"
        )
        print("  by class (read% / all%): " + " | ".join(
            f"{c}={rp['class_shares'][c]*100:.2f}%/{at['class_shares'][c]*100:.2f}%" for c in ALL_CLASSES
        ))
        print("  top-8 read tokens:", [(x["token_repr"], f"{x['share']*100:.2f}%") for x in rp["top25_tokens"][:8]])

    report = {
        "status": "EXPLORATORY_UNREGISTERED",
        "exploratory_only": True,
        "step": "Test_A_Step_A0_read_position_token_census",
        "model_tokenizer": MODEL_ID,
        "segmenter_rules": {
            "exp257_plato_data_segment_passage": (
                "bench/archetypes/fluent/plato_data.py:segment_passage(text, n_pts=6): finds candidate split offsets "
                "at regex `(?:[.!?;:]|\\n)\\s+` (match end); if < n_pts adds `,\\s+`; if none falls back to `\\s+`; "
                "selects up to n_pts-1 internal boundaries closest to L*k/n_pts with >= 15-char spacing plus passage end L; "
                "boundary_token_indices maps each cumulative segment end to its exact last token."
            ),
            "all4_world_myth_and_formal_logic": (
                "build_world_myth_jung_corpus.py & build_formal_logic_corpus.py: splits text via `re.split(r'(?<=[.!?;:])\\s+', full)`, "
                "greedily packs sentences into segments until > 34 words (4..9 segments), appending trailing `' '` to every non-final segment; "
                "boundary_token_indices(allow_merge_tie=True) maps each cumulative segment end to its last Qwen3 token."
            ),
            "all4_hebrew_torah_and_english_bible": (
                "build_torah_bible_corpus.py: groups 4..5 consecutive verses per passage (`segs = [v + ' ' for v in chunk[:-1]] + [chunk[-1]]`), "
                "mapped to exact last Qwen3 token via boundary_token_indices(allow_merge_tie=True)."
            ),
        },
        "datasets": {
            "all4_train": res_all4,
            "exp257_train_fit_1200": res_257_fit,
            "exp257_train_full_pool": res_257_full,
        },
        "elapsed_sec": round(time.time() - t0, 2),
    }
    out_dir = EXP263_DIR / "results_phase_a_isolation"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_p = out_dir / "exploratory_test_a0_read_position_census_report.json"
    out_p.write_text(json.dumps(report, indent=2))
    print(f"\n[DONE] Saved {out_p} in {report['elapsed_sec']}s", flush=True)


if __name__ == "__main__":
    main()
