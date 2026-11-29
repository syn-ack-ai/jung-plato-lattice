"""Exploratory Test A, Step A0-Expanded (CPU): Read-Position Token Census Across Paper Corpora & Script Traces.

STATUS: EXPLORATORY_UNREGISTERED (Referee Note on da730e0, Items 1 & 2a–2c).
Deterministic input-data count (no model inference, zero GPU use, zero Spec 4 displacement).

Covers every corpus named in Paper Sec. 3.1 & Limitation 9 that was not in the initial A0 census
(`exploratory_test_a0_read_position_census_report.json`):
  1. Sec. 4.1 training manifest (`bench/archetypes/fluent/plato/passages.jsonl`, 3,598 passages across
     `gut` [1,199], `proc` [600], `chat` [599], `myth` [1,200]; plus the neutral-only 2,398 subset
     `gut+proc+chat` used by Sec. 4.8.3 Exp 251 8B C3_50 and 5M d50) AND Sec. 4.1 eval manifest
     (`eval_passages.jsonl`, 1,000 passages across `held_gut`, `proc_held`, `items3_myth`, `items3_mech`).
  2. Training corpora of the 5M and 8B students:
       - Sec. 4.5 (5M P0–P3): `passages.jsonl` (3,598 passages) tokenized with `bpe8k` (`plato_data.py:815`).
       - Sec. 4.6.2 (5M M0–M3): neutral `gut+proc+chat` (2,398) + 975 verified modernized stories
         (`myth229_raw.jsonl` filtered by `myth229_verified.jsonl`) tokenized with `bpe8k` (`exp229.py:126-173`).
       - Sec. 4.7.1 (8B Stage-A `google/gemma-4-E4B-it`): neutral `gut+proc+chat` (2,398) + 975 verified
         modernized stories tokenized with Gemma 4's native 262K SentencePiece tokenizer (`e4b_living.py:744-755`).
       - Sec. 4.8.3 (8B Exp 251 `C3_50` & 5M `d50`): neutral `gut+proc+chat` (2,398) tokenized with Gemma 4
         262K (`scripts/v6/e4b_transplant50.py:139`) and `bpe8k` (`scripts/v6/distill50_5m.py:174`).
  3. Code ladder corpus (`exp267`: `code_5fam_aligned_train.jsonl` [2,000 functions] &
     `code_5fam_aligned_eval.jsonl` [399 functions]), segmented by `segment_code_example` into Python
     line/block checkpoints (problem header end, first `def ...:` line end, evenly spaced interior line
     endings, final code character — NOT prose clause endings!).
  4. World Myth ladder corpus (`exp264`: `world_myth_train.jsonl` [stratified balanced] & `world_myth_eval.jsonl`)
     cross-checked directly alongside the initial A0 All-4 & Exp 257 figures.

Uses the EXACT token classifier (`classify_token_string`, `PUNCT_SUBCLASSES`, `ALL_CLASSES`) from
`run_exploratory_test_a0_read_position_census_cpu.py`.
"""
from collections import Counter
import json
import os
from pathlib import Path
import sys
import time
import unicodedata

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
RIG_DIR = SCRIPT_DIR.parent
JPL_V4 = RIG_DIR / "v4_reasoning_unlock"
REPO_ROOT = SCRIPT_DIR.parents[4]
SYS_ROOT = Path(os.environ.get("SYSTEMONE_ROOT", str(REPO_ROOT.parent)))
PLATO_DIR = REPO_ROOT / "bench" / "archetypes" / "fluent" / "plato"
FLUENT_DIR = REPO_ROOT / "bench" / "archetypes" / "fluent"
E258_DIR = SYS_ROOT / "exp258_code_lattice"
E264_DIR = SYS_ROOT / "exp264_world_myth_jung"
E267_DIR = SYS_ROOT / "exp267_code_5fam_6depth"

for p in (str(SCRIPT_DIR), str(RIG_DIR), str(FLUENT_DIR), str(E258_DIR), str(E264_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

PUNCT_SUBCLASSES = ("period", "comma", "quote", "dash", "newline", "other_punct")
ALL_CLASSES = PUNCT_SUBCLASSES + ("whitespace_only", "alnum_word")


def classify_token_string(s: str):
    """Exact copy of `classify_token_string` from `run_exploratory_test_a0_read_position_census_cpu.py`."""
    if not s:
        return "other_punct", False, False
    has_nl = ("\n" in s) or ("\r" in s)
    has_alnum = any(c.isalnum() for c in s)
    has_punct_char = any(unicodedata.category(c)[0] == "P" or c in ("\u05c3",) for c in s)
    if has_alnum:
        return "alnum_word", bool(has_punct_char), bool(has_nl)
    if has_nl and all(c.isspace() for c in s):
        return "newline", False, True
    if all(c.isspace() for c in s):
        return "whitespace_only", False, False
    st = s.strip()
    if any(ch in st for ch in (".", "\u05c3")):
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


def _boundary_indices_with_tie(enc_fn, segs, allow_merge_tie: bool = False):
    full_text = "".join(segs)
    full_ids = enc_fn(full_text)
    if len(full_ids) < 2:
        return full_ids, []
    pts = []
    acc = ""
    for j, s in enumerate(segs):
        acc += s
        if j == len(segs) - 1:
            idx = len(full_ids) - 1
        else:
            p_ids = enc_fn(acc.rstrip())
            idx = max(1, min(len(full_ids) - 1, len(p_ids) - 1))
        if not pts or idx > pts[-1]:
            pts.append(idx)
        elif allow_merge_tie:
            pts.append(min(len(full_ids) - 1, pts[-1]))
    return full_ids, pts


def _summarize_strings(tok_strs: list) -> dict:
    n = len(tok_strs)
    if n == 0:
        return {"n_tokens": 0}
    c_cls = Counter()
    c_tok = Counter()
    n_any_punct = 0
    n_alnum_with_punct = 0
    for s in tok_strs:
        cls, hp, _hnl = classify_token_string(s)
        c_cls[cls] += 1
        c_tok[s] += 1
        if hp:
            n_any_punct += 1
        if cls == "alnum_word" and hp:
            n_alnum_with_punct += 1
    punct_incl_nl = sum(c_cls[c] for c in PUNCT_SUBCLASSES)
    punct_excl_nl = sum(c_cls[c] for c in PUNCT_SUBCLASSES if c != "newline")
    return {
        "n_tokens": n,
        "punctuation_total_incl_newline_share": round(punct_incl_nl / n, 6),
        "punctuation_excl_newline_share": round(punct_excl_nl / n, 6),
        "any_token_containing_punct_char_share": round(n_any_punct / n, 6),
        "alnum_bundled_with_punct_share": round(n_alnum_with_punct / n, 6),
        "class_shares": {c: round(c_cls[c] / n, 6) for c in ALL_CLASSES},
        "class_counts": {c: int(c_cls[c]) for c in ALL_CLASSES},
        "top15_tokens": [
            {"token_repr": repr(s), "count": int(cnt), "share": round(cnt / n, 6)}
            for s, cnt in c_tok.most_common(15)
        ],
    }


def _census_rows(rows: list, enc_fn, dec_one_fn, domain_key: str = "domain", allow_merge_tie: bool = False, max_len: int = 512, track_slots: bool = False):
    read_strs = []
    all_strs = []
    by_dom_read = {}
    by_dom_npass = Counter()
    by_slot_read = {}
    n_pass_ok = 0
    n_pass_skip = 0
    n_at_end = 0

    for r in rows:
        segs = r.get("segs")
        if not segs:
            n_pass_skip += 1
            continue
        ids, pts = _boundary_indices_with_tie(enc_fn, segs, allow_merge_tie=allow_merge_tie)
        if not (2 <= len(ids) <= max_len and len(pts) == len(segs)):
            n_pass_skip += 1
            continue
        n_pass_ok += 1
        dom = str(r.get(domain_key, "all"))
        by_dom_npass[dom] += 1
        if dom not in by_dom_read:
            by_dom_read[dom] = []
        dec_all = [dec_one_fn(int(tid)) for tid in ids]
        all_strs.extend(dec_all)
        for j, pt in enumerate(pts):
            s = dec_all[pt]
            read_strs.append(s)
            by_dom_read[dom].append(s)
            if pt == len(ids) - 1:
                n_at_end += 1
            if track_slots:
                if j == 0:
                    slot = "slot_0_header_end"
                elif j == 1 and len(pts) >= 3:
                    slot = "slot_1_def_line_end"
                elif j == len(pts) - 1:
                    slot = "slot_last_code_end"
                else:
                    slot = "slot_interior_body_line_end"
                by_slot_read.setdefault(slot, []).append(s)

    out = {
        "n_passages_total": len(rows),
        "n_passages_aligned": n_pass_ok,
        "n_passages_skipped": n_pass_skip,
        "mean_read_positions_per_passage": round(len(read_strs) / max(1, n_pass_ok), 4),
        "frac_read_positions_at_passage_end": round(n_at_end / max(1, len(read_strs)), 6),
        "read_positions": _summarize_strings(read_strs),
        "all_tokens": _summarize_strings(all_strs),
        "by_subcorpus": {
            dom: {
                "n_passages": int(by_dom_npass[dom]),
                "read_positions": _summarize_strings(strs),
            }
            for dom, strs in sorted(by_dom_read.items())
        },
    }
    if track_slots:
        out["by_checkpoint_slot"] = {
            slot: _summarize_strings(strs)
            for slot, strs in sorted(by_slot_read.items())
        }
    return out


def _load_tokenizers():
    from tokenizers import Tokenizer
    from transformers import AutoTokenizer

    toks = {}

    # 1. bpe8k (exact 5M student tokenizer: Sec. 4.5, 4.6.2, 4.8.3 d50)
    bpe8k = Tokenizer.from_file(str(REPO_ROOT / "bench" / "archetypes" / "transfer" / "tok" / "bpe8k.json"))
    toks["bpe8k"] = (
        lambda s: bpe8k.encode(s).ids,
        lambda tid: bpe8k.decode([tid], skip_special_tokens=False),
        "bench/archetypes/transfer/tok/bpe8k.json (vocab=8192)",
    )

    # 2. Qwen3-0.6B (exact 0.6B & ladder tokenizer: All-4, Exp 257, exp264, exp267)
    qtok = AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B")
    toks["qwen3_06b"] = (
        lambda s: qtok.encode(s, add_special_tokens=False),
        lambda tid: qtok.decode([tid], clean_up_tokenization_spaces=False),
        "Qwen/Qwen3-0.6B",
    )

    # 3. Gemma 4 262K tokenizer (exact 8B student tokenizer: Sec. 4.7.1, 4.8.3)
    # Try local HF cache snapshot for gemma-4-31b-it-4bit (identical Gemma 4 262,144 vocab!)
    g_snaps = list(Path.home().glob(".cache/huggingface/hub/models--mlx-community--gemma-4-*/snapshots/*"))
    if g_snaps:
        gtok = AutoTokenizer.from_pretrained(str(g_snaps[0]), local_files_only=True)
        bos_id = gtok.bos_token_id
        def _g_enc(s):
            ids = gtok.encode(s, add_special_tokens=False)
            return ([bos_id] + ids) if (bos_id is not None and (not ids or ids[0] != bos_id)) else ids
        toks["gemma4_262k"] = (
            _g_enc,
            lambda tid: gtok.decode([tid], clean_up_tokenization_spaces=False),
            f"Gemma 4 262K SentencePiece ({g_snaps[0].parent.parent.name})",
        )

    # 4. Llama 3.1 8B tokenizer (teacher cross-check on Sec. 4.1 & exp267 code)
    l_snaps = list(Path.home().glob(".cache/huggingface/hub/models--mlx-community--Meta-Llama-3.1-8B-Instruct-4bit/snapshots/*"))
    if l_snaps:
        ltok = AutoTokenizer.from_pretrained(str(l_snaps[0]), local_files_only=True)
        bos_l = ltok.bos_token_id
        def _l_enc(s):
            ids = ltok.encode(s, add_special_tokens=False)
            return ([bos_l] + ids) if (bos_l is not None and (not ids or ids[0] != bos_l)) else ids
        toks["llama31_8b"] = (
            _l_enc,
            lambda tid: ltok.decode([tid], clean_up_tokenization_spaces=False),
            "Meta-Llama-3.1-8B-Instruct (128K BPE)",
        )

    return toks


def main():
    t0 = time.time()
    toks = _load_tokenizers()
    print(f"[A0-EXPANDED] Loaded tokenizers: {list(toks.keys())}", flush=True)

    # Load paper manifests
    passages_3598 = [json.loads(l) for l in open(PLATO_DIR / "passages.jsonl") if l.strip()]
    neutral_2398 = [r for r in passages_3598 if r.get("domain") in ("gut", "proc", "chat")]
    eval_1000 = [json.loads(l) for l in open(PLATO_DIR / "eval_passages.jsonl") if l.strip()]

    ver_map = {}
    for l in open(PLATO_DIR / "myth229_verified.jsonl"):
        if l.strip():
            r = json.loads(l)
            ver_map[r["fam_idx"]] = r["ok"]
    myth229_all = [json.loads(l) for l in open(PLATO_DIR / "myth229_raw.jsonl") if l.strip()]
    myth229_975 = [r for r in myth229_all if ver_map.get(r["fam_idx"], [0] * 5)[r["retelling"]] == 1]
    for r in myth229_975:
        r = dict(r)  # keep domain clean below
    myth229_975_tagged = [dict(r, domain=f"myth229_{r.get('kind', 'story')}") for r in myth229_975]
    sec462_471_combined = neutral_2398 + myth229_975_tagged

    # Load exp267 code ladder corpus
    code_tr = [json.loads(l) for l in open(E267_DIR / "code_5fam_aligned_train.jsonl") if l.strip()]
    code_ev = [json.loads(l) for l in open(E267_DIR / "code_5fam_aligned_eval.jsonl") if l.strip()]
    for r in code_tr:
        r["domain"] = "python_code_train"
    for r in code_ev:
        r["domain"] = "python_code_eval"

    # Load exp264 world myth ladder corpus
    import extract_world_myth_5fam_mlx as e264
    wm_tr_raw = [json.loads(l) for l in open(E264_DIR / "data" / "world_myth_train.jsonl") if l.strip()]
    wm_tr = e264.stratify_balanced(wm_tr_raw, per_work=100)
    wm_ev = [json.loads(l) for l in open(E264_DIR / "data" / "world_myth_eval.jsonl") if l.strip()]
    for r in wm_tr:
        r["domain"] = "world_myth_train"
    for r in wm_ev:
        r["domain"] = "world_myth_eval"

    script_traces = {
        "sec_4_1_cross_family_alignment": {
            "manifest": "bench/archetypes/fluent/plato/passages.jsonl (3,598 train: gut 1,199, proc 600, chat 599, myth 1,200; eval_passages.jsonl: 1,000)",
            "segmenter": "bench/archetypes/fluent/plato_data.py:88-114 (`segment_passage`, n_pts=6, prefers `[.!?;:]|\\n` + whitespace, falls back to `,` then whitespace)",
            "read_position_selection": "bench/archetypes/fluent/plato_data.py:117-134 (`boundary_token_indices`, exact last token of `acc.rstrip()` per segment) called at `plato_data.py:465` (llamacpp), `plato_data.py:579` (MLX teachers), `plato_data.py:815,835` (`bpe8k` alignment -> `targets_train.npz`/`targets_eval.npz`)",
            "what_it_reads": "Clause/sentence-end boundary tokens (`r['segs']` ends after `rstrip()`).",
        },
        "sec_4_4_4_and_sec_4_8_2_jungian_and_folktales": {
            "read_position_selection": "bench/archetypes/fluent/plato_data.py:468,582 (`tr_story = h[1:].mean(axis=0)`), bench/archetypes/fluent/arch_rot229.py:291,331 (`fit_neutral_or_full_rotations(pool='story', neutral_only=True)`), bench/archetypes/fluent/named_arch235.py:674, scripts/v6/round7_claim_c_seal.py",
            "what_it_reads": "Whole-story mean over ALL tokens excluding token 0 (`h[1:].mean(axis=0)`), in a neutral-text frame fitted on story means (`pool='story'`). NOT clause-end tokens.",
        },
        "sec_4_5_5m_students_P0_P3": {
            "corpus": "passages.jsonl (3,598 manifest; 3,586 aligned in `targets_train.npz`)",
            "read_position_selection": "bench/archetypes/fluent/exp228.py:212-245 (`pts = pool['pts_flat'][pa:pb]` from `targets_train.npz` built by `plato_data.py:815` with `bpe8k` tokenizer)",
            "what_it_reads": "Clause/sentence-end boundary tokens (`bpe8k` tokenizer).",
        },
        "sec_4_6_2_5m_students_M0_M3": {
            "corpus": "Neutral `gut+proc+chat` from `targets_train.npz` (2,394 aligned) + 975 verified modernized stories (`targets_myth229.npz` / `myth229_raw.jsonl`)",
            "segmenter_myth229": "bench/archetypes/fluent/myth_proto229.py:320-353 (`segment_4beats`: prefers `[.!?]` sentence endings, falls back to `plato_data.segment_passage(text, n_pts=4)`)",
            "read_position_selection": "bench/archetypes/fluent/exp229.py:126-173 (`b_pts_f` from `targets_train.npz` and `m_pts_f` from `targets_myth229.npz`, `bpe8k` tokenizer)",
            "what_it_reads": "Clause/sentence-end boundary tokens (`bpe8k` tokenizer).",
        },
        "sec_4_7_1_8b_stage_a_gemma4_e4b": {
            "corpus": "Neutral `gut+proc+chat` from `passages.jsonl` + 975 verified modernized stories from `myth229_raw.jsonl`",
            "read_position_selection": "bench/archetypes/aion_8b/e4b_living.py:682-756 (`plato_data.boundary_token_indices(g_enc, r['segs'])` at lines 744 & 752 with Gemma 4 native 262K tokenizer)",
            "what_it_reads": "Clause/sentence-end boundary tokens (Gemma 4 262K tokenizer).",
        },
        "sec_4_8_3_exp251_8b_c3_50_and_5m_d50": {
            "corpus": "Neutral `gut+proc+chat` from `passages.jsonl` (2,395 aligned at 50% depth)",
            "read_position_selection": "scripts/v6/e4b_transplant50.py:139 (`PD.boundary_token_indices(g_enc, r['segs'])`, Gemma 4 262K tokenizer) and scripts/v6/distill50_5m.py:174 (`PD.boundary_token_indices(bpe_enc, r['segs'])`, `bpe8k` tokenizer)",
            "what_it_reads": "Clause/sentence-end boundary tokens.",
        },
        "ladders_world_myth_and_formal_logic": {
            "corpus": "exp264 `world_myth_train/eval.jsonl` and exp266 `logic_train/eval.jsonl`",
            "read_position_selection": "exp264_world_myth_jung/extract_world_myth_5fam_mlx.py:136,224 and exp266_formal_logic/extract_formal_logic_5fam_mlx.py (`cl.boundary_token_indices(enc_fn, r['segs'], allow_merge_tie=True)`)",
            "what_it_reads": "Clause/sentence-end boundary tokens.",
        },
        "ladder_code_exp267": {
            "corpus": "exp267 `code_5fam_aligned_train.jsonl` (2,000 Python functions) & `code_5fam_aligned_eval.jsonl` (399 functions)",
            "segmenter": "exp258_code_lattice/build_code_lattice_corpus.py:61-106 (`segment_code_example`: 1. end of `# Problem: ...` header; 2. end of first `def ...:` line; 3..k. evenly spaced interior line endings; last. final character of code)",
            "read_position_selection": "exp267_code_5fam_6depth/extract_code_5fam_6depth_mlx.py:158 (`cl.boundary_token_indices(enc_fn, r['segs'], allow_merge_tie=True)` taking last token of `acc.rstrip()` — stripping trailing newlines so the read token is the last non-whitespace token of each Python line/block!)",
            "what_it_reads": "Python line/block-end tokens (last non-whitespace token of header, `def ...:` signature, evenly spaced body lines, and final code line) — NOT prose clause endings.",
        },
    }

    corpora_results = {}

    def _run_corpus(name: str, rows: list, tok_keys: list, allow_merge_tie: bool = False, track_slots: bool = False):
        node = {}
        for tk in tok_keys:
            if tk not in toks:
                continue
            enc_fn, dec_fn, desc = toks[tk]
            res = _census_rows(rows, enc_fn, dec_fn, allow_merge_tie=allow_merge_tie, track_slots=track_slots)
            res["tokenizer_desc"] = desc
            node[tk] = res
            rp = res["read_positions"]
            print(
                f"  [{name:34s} | {tk:11s}] n={res['n_passages_aligned']:4d}/{res['n_passages_total']:4d} "
                f"pts={rp['n_tokens']:5d} punct={100*rp['punctuation_total_incl_newline_share']:5.2f}% "
                f"(any_p={100*rp['any_token_containing_punct_char_share']:5.2f}% "
                f"alnum={100*rp['class_shares']['alnum_word']:5.2f}% "
                f"alnum+p={100*rp['alnum_bundled_with_punct_share']:5.2f}%)",
                flush=True,
            )
            for dk, dv in res["by_subcorpus"].items():
                drp = dv["read_positions"]
                print(
                    f"      sub={dk:22s} n={dv['n_passages']:4d} pts={drp['n_tokens']:5d} "
                    f"punct={100*drp['punctuation_total_incl_newline_share']:5.2f}% "
                    f"alnum={100*drp['class_shares']['alnum_word']:5.2f}%",
                    flush=True,
                )
        corpora_results[name] = node

    print("\n=== 1. Sec. 4.1 Manifest (3,598 passages) & Sec. 4.5 5M P0-P3 ===", flush=True)
    _run_corpus("sec41_manifest_3598_and_5m_p0_p3", passages_3598, ["bpe8k", "gemma4_262k", "llama31_8b", "qwen3_06b"])

    print("\n=== 2. Sec. 4.1 Eval Manifest (1,000 passages) ===", flush=True)
    _run_corpus("sec41_eval_1000", eval_1000, ["bpe8k", "gemma4_262k", "qwen3_06b"])

    print("\n=== 3. Neutral-Only 2,398 (Sec. 4.8.3 Exp 251 8B C3_50 & 5M d50) ===", flush=True)
    _run_corpus("sec483_neutral_2398_8b_c3_50_and_5m_d50", neutral_2398, ["gemma4_262k", "bpe8k", "qwen3_06b"])

    print("\n=== 4. Modernized Myth229 Verified (975 stories) ===", flush=True)
    _run_corpus("myth229_verified_975", myth229_975_tagged, ["bpe8k", "gemma4_262k", "qwen3_06b"])

    print("\n=== 5. Combined Sec. 4.6.2 (5M M0-M3) & Sec. 4.7.1 (8B Stage-A) ===", flush=True)
    _run_corpus("sec462_5m_m0_m3_and_sec471_8b_stage_a", sec462_471_combined, ["bpe8k", "gemma4_262k"])

    print("\n=== 6. Code Ladder Corpus (exp267: 2,000 train + 399 eval Python functions) ===", flush=True)
    _run_corpus("exp267_code_ladder_train_2000", code_tr, ["qwen3_06b", "gemma4_262k", "llama31_8b"], allow_merge_tie=True, track_slots=True)
    _run_corpus("exp267_code_ladder_eval_399", code_ev, ["qwen3_06b", "gemma4_262k", "llama31_8b"], allow_merge_tie=True, track_slots=True)

    print("\n=== 7. World Myth Ladder Corpus (exp264 train + eval) ===", flush=True)
    _run_corpus("exp264_world_myth_ladder_train", wm_tr, ["qwen3_06b", "gemma4_262k"], allow_merge_tie=True)
    _run_corpus("exp264_world_myth_ladder_eval", wm_ev, ["qwen3_06b", "gemma4_262k"], allow_merge_tie=True)

    report = {
        "status": "EXPLORATORY_UNREGISTERED",
        "exploratory_only": True,
        "step": "Test_A_Step_A0_expanded_paper_corpora_read_position_census",
        "note": "Exact same token classifier as exploratory_test_a0_read_position_census_report.json applied to Sec. 4.1 manifest, 5M/8B student training corpora, exp267 code ladder, and exp264 world myth ladder.",
        "script_traces": script_traces,
        "corpora": corpora_results,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    out_p = JPL_V4 / "exploratory_test_a0_expanded_paper_corpora_census_report.json"
    out_p.write_text(json.dumps(report, indent=2))
    print(f"\n[A0-EXPANDED DONE] Saved {out_p} ({out_p.stat().st_size / 1e3:.1f} KB) in {report['elapsed_sec']}s", flush=True)


if __name__ == "__main__":
    main()
