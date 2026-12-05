#!/usr/bin/env python3
"""
Exploratory Spec 8b — Clean Section 4.1 Re-Analysis at Word Positions (Items 26a-26g)
======================================================================================
REGISTRATION LABEL (Item 26, dated pre-run amendment 2026-11-29T16:09-08:00):
  "registered after Spec 8 as-run numbers were seen; the exclusion rule is mechanical, not outcome-based"

Re-runs Spec 8 (exact Sec. 4.1 7-family line-up on passages.jsonl [3,598] & eval_passages.jsonl [1,000],
Random(2288) 2-fold group-aware CV, k=256, full-train word-type-mean removal, separate Verdicts A & B,
and 4-way reading a/d/b/c) across TWO frames in one clean pass per model:

  1. PRIMARY FRAME (`as_run_excl_tok0`, Item 26a):
     - Exact as-run tokenisation (the frame that passes Table 1 parity 12/12).
     - Excludes EVERY word whose first token index is 0 in any of the 7 models (including the 2 merged-quote
       cases), replacing it deterministically with the next eligible word in that passage's sampling order
       so all 7 models share the exact same aligned word manifest, AND excluding those words from the
       full-train word-type-mean accumulator (applied to ALL 7 models, spike or not).
     - Verdicts (A) & (B), 4-way reading, and Paper Rule C3 are evaluated on this primary frame.

  2. ROBUSTNESS FRAME (`bos_prepended`, Item 26c):
     - Explicitly prepends each model's `bos_token_id` wherever the tokenizer defines one
       (gemma4_e4b: 2, llama31_8b: 128000, mistral7b: 1 [already prepended], phi4_mini: 199999,
        olmo3_7b: 100257; qwen35_9b & inkling2_mini define `bos_token_id = None`), logs `first_token_id`
       per model, and re-extracts PUNCT and all word variants.
     - Reports PUNCT against published Table 1 as a SENSITIVITY (not a gate): how far each cell moves with BOS.
     - Reported beside the primary frame; if primary and BOS frames disagree on Verdict (A) or (B) at
       W_last 30% (>= 20, type-mean removed), Paper Rule C3 stays HELD and goes to the HARD STOP agenda.

  3. MANDATORY SANITY GATE BEFORE ANY SCORING (Item 26b, BOTH frames):
     - Per model x variant (W_last, W_mean, CONTENT, PUNCT) x depth (30/50/70/85%) on BOTH train & eval:
         `max_norm / median_norm <= 10.0` AND `top1_pc_var_share <= 0.30`.
     - Any model failing the gate in a cell is marked `"not_valid"`, and C5 / C4 are ALSO reported without it.

  4. PER-TARGET REPORTING & INKLING HEADER (Items 26e, 26g):
     - Reports phi4_mini and olmo3_7b separately as well as their mean, under both Ridge and Procrustes.
     - Header records exact Inkling 2 Mini visit per depth: 30% -> v14, 50% -> v24, 70% -> v33, 85% -> v40,
       and PUNCT_30_Table1_C5 -> final visit v47 (layer_idx = -1).

Usage:
  --phase extract --cache-dir <dir> [--models ...]
  --phase score   --cache-dir <dir> [--out-json <path>]
"""
import argparse
from collections import Counter
import gc
import hashlib
import json
import os
from pathlib import Path
import random
import sys
import time

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
RIG_DIR = SCRIPT_DIR.parent
JPL_V4 = RIG_DIR / "v4_reasoning_unlock"
REPO_ROOT = SCRIPT_DIR.parents[4]
SYS_ROOT = Path(os.environ.get("SYSTEMONE_ROOT", str(REPO_ROOT.parent)))

if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import run_exploratory_spec8_sec41_word_positions_mlx_cpu as s8  # noqa: E402

SANITY_MAX_OVER_MED = 10.0
SANITY_MAX_TOP1_VAR = 0.30
# Item 36a: Mechanical row-level 5x-median exclusion rule ("set from the norm audit only; no agreement score informed it")
ROW_EXCL_MAX_OVER_MED = 5.0
TABLE1_RULE36A_MAX_SHIFT = 0.005
# Item 33b / 36f calibration on committed exploratory_spec8_as_run_tok0_norm_audit.json (8d55862):
# qwen35_9b PUNCT depth_85 has top1_pc_var_share = 0.47272 (tr) / 0.39541 (ev) > 0.30 with normal max/med = 2.94/2.58,
# so per Item 33b/36f pre-stated rule, top1_pc_var_share is REPORTED and NOT gating at PUNCT (still gates word variants).
PUNCT_TOP1_GATING = False

INKLING_RULE_BY_DEPTH = {30: 17, 50: 29, 70: 41, 85: 47}

INKLING_VISIT_HEADER = {
    "as_registered_linear": {
        "depth_30": 14,
        "depth_50": 24,
        "depth_70": 33,
        "depth_85": 40,
        "PUNCT_30_Table1_C5": "final_visit_v47 (layer_idx=-1)",
    },
    "labelled_sensitivity_rule_loop_exit_item34": {
        "depth_30": 17,
        "depth_50": 29,
        "depth_70": 41,
        "depth_85": 47,
        "PUNCT_30_Table1_C5_beside_v47": 17,
    },
    "note": (
        "Table 1 parity, Verdicts A/B, and Paper Rule C3 stay on the as-registered linear mapping "
        "(50% v24 & 70% v33 are mid-loop trough visits). Rule loop-exit visits v17/v29/v41/v47 are reported "
        "beside as-registered cells as a labelled sensitivity (Item 34) and never replace them."
    ),
}


def _build_clean_excl_tok0_manifests(tr_rows: list, ev_rows: list, max_words: int = s8.MAX_WORDS_PER_PASSAGE, seed: int = 202608):
    """Item 26a: Load all 7 HF tokenizers once and identify EVERY word span whose first token index is 0
    under ANY of the 7 models' as-run tokenisation (including merged-quote cases). Build:
      - deterministic 16-word subsample per passage excluding all tok0 words (replacing excluded words with
        the next eligible word in that passage's deterministic sampling order),
      - per-passage clean full-word spans (excluding tok0 words) for the full-train type-mean accumulator,
      - exact full-train type vocab counts strictly over clean non-tok0 words.
    """
    from transformers import AutoTokenizer

    t0 = time.time()
    hf_toks = {m: AutoTokenizer.from_pretrained(s8.MODEL_SPECS_SEC41[m]) for m in s8.ALL_7}
    tok_meta = {}
    for m, tok in hf_toks.items():
        bos_id = getattr(tok, "bos_token_id", None)
        bos_str = getattr(tok, "bos_token", None)
        probe_ids = tok.encode("The quick brown fox.", add_special_tokens=True)
        tok_meta[m] = {
            "tokenizer_bos_token_id": int(bos_id) if bos_id is not None else None,
            "tokenizer_bos_token": str(bos_str) if bos_str is not None else None,
            "as_run_first_token_id_probe": int(probe_ids[0]),
            "as_run_began_with_bos": bool(bos_id is not None and int(probe_ids[0]) == int(bos_id)),
            "bos_frame_prepends_bos": bool(bos_id is not None and int(probe_ids[0]) != int(bos_id)),
            "bos_frame_identical_to_primary": bool(bos_id is None or int(probe_ids[0]) == int(bos_id)),
        }

    def _process_split(rows: list, split_name: str):
        rng = random.Random(seed + (0 if split_name == "train" else 1))
        manifest = []
        sha_lines = []
        n_total_words_raw = 0
        n_excluded_tok0_words = 0
        n_excluded_non_char0_merged = 0
        n_passages_replaced_in_sample = 0
        clean_counts = Counter()

        for i, r in enumerate(rows):
            txt = "".join(r["segs"])
            all_spans = [(m.start(), m.end(), m.group(0).lower()) for m in s8.WORD_RE.finditer(txt)]
            n_w = len(all_spans)
            n_total_words_raw += n_w

            # Identify every span whose first token index is 0 under ANY of the 7 tokenizers
            is_tok0 = [False] * n_w
            for mkey, tok in hf_toks.items():
                enc = tok(txt, add_special_tokens=True, return_offsets_mapping=True, truncation=True, max_length=512)
                offs = enc["offset_mapping"]
                _wl, ws_toks, w_oks = s8._map_spans_with_offs(offs, all_spans)
                for j in range(n_w):
                    if w_oks[j] and ws_toks[j] and ws_toks[j][0] == 0:
                        is_tok0[j] = True

            for j in range(n_w):
                if is_tok0[j]:
                    n_excluded_tok0_words += 1
                    if all_spans[j][0] > 0:
                        n_excluded_non_char0_merged += 1
                elif split_name == "train":
                    clean_counts[all_spans[j][2]] += 1

            # Deterministic sampling order for this passage; skip any tok0 word and take next eligible word
            order = list(range(n_w))
            rng.shuffle(order)
            raw_top = order[:max_words]
            if any(is_tok0[j] for j in raw_top):
                n_passages_replaced_in_sample += 1
            chosen_clean = sorted([j for j in order if not is_tok0[j]][:max_words])
            spans_sample = [all_spans[j] for j in chosen_clean]
            clean_all_spans = [all_spans[j] for j in range(n_w) if not is_tok0[j]]

            pid = str(r.get("id", f"{split_name}_{i}"))
            is_content = [w not in s8.CONTENT_STOPWORDS for _, _, w in spans_sample]
            manifest.append({
                "idx": i,
                "id": pid,
                "domain": str(r.get("domain", "")),
                "group_id": str(r.get("group_id", pid)),
                "role": str(r.get("role", "")),
                "text": txt,
                "segs": r["segs"],
                "word_spans": spans_sample,
                "word_is_content": is_content,
                "clean_all_spans": clean_all_spans if split_name == "train" else None,
            })
            sha_lines.append(f"{pid}:" + ",".join(f"{a}-{b}" for a, b, _ in spans_sample))

        man_sha = hashlib.sha256("\n".join(sha_lines).encode("utf-8")).hexdigest()
        stats = {
            "n_passages": len(rows),
            "n_total_words_raw": int(n_total_words_raw),
            "n_excluded_tok0_words": int(n_excluded_tok0_words),
            "n_excluded_non_char0_merged": int(n_excluded_non_char0_merged),
            "n_passages_replaced_in_16word_sample": int(n_passages_replaced_in_sample),
            "n_sample_words_total": int(sum(len(m["word_spans"]) for m in manifest)),
            "manifest_sha256": man_sha,
        }
        return manifest, stats, clean_counts

    tr_man, tr_stats, tr_counts = _process_split(tr_rows, "train")
    ev_man, ev_stats, _ = _process_split(ev_rows, "eval")

    freq_vocab = sorted([w for w, c in tr_counts.items() if c >= s8.RARE_MIN_COUNT])
    word_to_tid = {w: i for i, w in enumerate(freq_vocab)}
    vocab_sha = hashlib.sha256("\n".join(f"{w}:{tr_counts[w]}" for w in freq_vocab).encode("utf-8")).hexdigest()
    vocab_meta = {
        "n_train_passages": len(tr_rows),
        "total_clean_non_tok0_train_words": int(sum(tr_counts.values())),
        "n_unique_types": int(len(tr_counts)),
        "rare_min_count": int(s8.RARE_MIN_COUNT),
        "identity_controlled_min_count": int(s8.IDENTITY_CONTROLLED_MIN_COUNT),
        "n_types_ge5": int(len(freq_vocab)),
        "n_types_ge20": int(sum(1 for c in tr_counts.values() if c >= s8.IDENTITY_CONTROLLED_MIN_COUNT)),
        "n_types_5_to_19": int(sum(1 for c in tr_counts.values() if s8.RARE_MIN_COUNT <= c < s8.IDENTITY_CONTROLLED_MIN_COUNT)),
        "freq_vocab_sha256": vocab_sha,
    }
    print(
        f"[SPEC8B:MANIFEST] Built clean excl-tok0 manifests in {time.time()-t0:.1f}s | "
        f"tr_excl={tr_stats['n_excluded_tok0_words']} (merged_non0={tr_stats['n_excluded_non_char0_merged']}) "
        f"ev_excl={ev_stats['n_excluded_tok0_words']} (merged_non0={ev_stats['n_excluded_non_char0_merged']})",
        flush=True,
    )
    return tr_man, ev_man, tr_counts, freq_vocab, word_to_tid, {
        "tokenizer_bos_meta": tok_meta,
        "train_manifest_stats": tr_stats,
        "eval_manifest_stats": ev_stats,
        "full_train_type_vocab": vocab_meta,
    }


def _map_word_spans_with_optional_bos(tok, text: str, spans: list, prepend_bos: bool, max_len: int = 512):
    """Map character spans to tokens under either as-run tokenisation or explicit-BOS tokenisation."""
    bos_id = getattr(tok, "bos_token_id", None)
    need_manual_bos = bool(prepend_bos and bos_id is not None)
    if need_manual_bos:
        enc = tok(text, add_special_tokens=True, return_offsets_mapping=True, truncation=True, max_length=max_len - 1)
        ids = list(enc["input_ids"])
        offs = list(enc["offset_mapping"])
        if not ids or int(ids[0]) != int(bos_id):
            ids = [int(bos_id)] + ids
            offs = [(0, 0)] + offs
    else:
        enc = tok(text, add_special_tokens=True, return_offsets_mapping=True, truncation=True, max_length=max_len)
        ids = list(enc["input_ids"])
        offs = list(enc["offset_mapping"])
    wl, ws, wok = s8._map_spans_with_offs(offs, spans)
    return ids, offs, wl, ws, wok


def extract_spec8b_mlx(cache_dir: Path, models_subset: list = None):
    """Extract BOTH Primary (`as_run_excl_tok0`) and Robustness (`bos_prepended`) frames in ONE model load per model."""
    import mlx.core as mx
    from mlx_lm import load as mlx_load
    from transformers import AutoTokenizer
    import extract_and_align_code_lattice as cl
    import plato_data as PD

    t0 = time.time()
    cache_dir.mkdir(parents=True, exist_ok=True)
    tr_rows = [json.loads(l) for l in open(s8.PLATO_DIR / "passages.jsonl") if l.strip()]
    ev_rows = [json.loads(l) for l in open(s8.PLATO_DIR / "eval_passages.jsonl") if l.strip()]
    tr_man, ev_man, _tr_counts, freq_vocab, word_to_tid, meta_all = _build_clean_excl_tok0_manifests(tr_rows, ev_rows)
    n_freq = len(freq_vocab)
    (cache_dir / "spec8b_manifest_meta.json").write_text(json.dumps(meta_all, indent=2))

    targets = models_subset if models_subset else list(s8.ALL_7)
    for mkey in targets:
        out_prim = cache_dir / f"spec8b_primary_{mkey}.npz"
        out_bos = cache_dir / f"spec8b_bos_{mkey}.npz"
        tinfo = meta_all["tokenizer_bos_meta"][mkey]
        bos_same = bool(tinfo["bos_frame_identical_to_primary"])
        if out_prim.exists() and (bos_same or out_bos.exists()):
            print(f"[SPEC8B:EXTRACT SKIP] {mkey} already cached", flush=True)
            continue

        mpath = s8.MODEL_SPECS_SEC41[mkey]
        print(f"\n[SPEC8B:EXTRACT] Loading {mkey} ({mpath}) | bos_same_as_primary={bos_same}...", flush=True)
        model, mlx_tok = mlx_load(mpath)
        hf_tok = AutoTokenizer.from_pretrained(mpath)
        bos_id = getattr(hf_tok, "bos_token_id", None)
        emb_layer = s8._find_embed_tokens(model)
        assert emb_layer is not None, f"Could not locate embed_tokens on {mkey}"

        layers = cl._find_layers(model)
        layer_ids = {id(blk) for blk in layers}
        n_visits = 48 if mkey == "inkling2_mini" else len(layers)
        d_to_v = {d: max(1, min(n_visits - 2, int(round(s8.DEPTH_FRACS[d] * (n_visits - 1))))) for d in s8.DEPTHS}
        want_final_punct = (mkey == "inkling2_mini")
        want_ink_rule = (mkey == "inkling2_mini")
        v_to_tags = {}
        for d, vi in d_to_v.items():
            v_to_tags.setdefault(vi, []).append(d)
        if want_final_punct:
            v_to_tags.setdefault(n_visits - 1, []).append("final")
        if want_ink_rule:
            for d, rv in INKLING_RULE_BY_DEPTH.items():
                v_to_tags.setdefault(rv, []).append(f"rule_{d}")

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
                            tags_hit = v_to_tags.get(vi)
                            if tags_hit:
                                h = out[0] if isinstance(out, tuple) else out
                                for tg in tags_hit:
                                    rec_buf[tg] = h[0]
                        return out
                    return hooked

                cls.__call__ = make_hook(orig)

        def _fwd_capture(tok_ids: list, check_visits: bool = False):
            rec_buf.clear()
            visit_ctr[0] = 0
            _ = model(mx.array([tok_ids], dtype=mx.int32))
            if check_visits:
                assert visit_ctr[0] == n_visits, f"Expected {n_visits} visits on {mkey}, got {visit_ctr[0]}"
            eval_keys = list(rec_buf.keys())
            arrs = [rec_buf[k].astype(mx.float32) for k in eval_keys]
            mx.eval(*arrs)
            out_np = {k: np.asarray(a, dtype=np.float32) for k, a in zip(eval_keys, arrs)}
            rec_buf.clear()
            return out_np

        def _enc_for_punct(s):
            return PD._text_ids_mlx(mlx_tok, s)

        def _extract_one_frame(prepend_bos: bool, frame_tag: str):
            def _extract_split(man, tag):
                cap_keys = list(s8.DEPTHS) + ([f"rule_{d}" for d in s8.DEPTHS] if want_ink_rule else [])
                w_last_vecs = {k: [] for k in cap_keys}
                w_mean_vecs = {k: [] for k in cap_keys}
                punct_vecs = {k: [] for k in cap_keys}
                punct_final_vecs = [] if want_final_punct else None
                emb_w_last = []
                emb_punct = [] if mkey in s8.BLINDS else None
                w_ok_all, p_ok_all, p_cnt_all = [], [], []
                first_tok_ids = []

                accum_full = (tag == "tr")
                type_sums_last, type_sums_mean = None, None
                type_counts = np.zeros(n_freq, dtype=np.int64) if accum_full else None
                rare_sum_last, rare_sum_mean = None, None
                rare_count = 0

                ts = time.time()
                for idx_r, r in enumerate(man):
                    ids, offs, wl_idxs, ws_toks, w_oks = _map_word_spans_with_optional_bos(
                        hf_tok, r["text"], r["word_spans"], prepend_bos=prepend_bos
                    )
                    first_tok_ids.append(int(ids[0]))
                    # Mechanical assertion: NEVER read token index 0 in Primary frame!
                    if not prepend_bos:
                        for w_ok_f, ws_l in zip(w_oks, ws_toks):
                            if w_ok_f:
                                assert ws_l and ws_l[0] > 0, f"tok0 leaked on {mkey} {tag} idx={idx_r}"

                    p_ids, p_pts = PD.boundary_token_indices(_enc_for_punct, r["segs"])
                    if prepend_bos and bos_id is not None and (not p_ids or int(p_ids[0]) != int(bos_id)):
                        p_ids = [int(bos_id)] + list(p_ids)
                        p_pts = [pt + 1 for pt in p_pts]
                    p_ok = (2 <= len(p_ids) <= 512 and len(p_pts) == len(r["segs"]))
                    p_ok_all.append(p_ok)
                    p_cnt_all.append(len(p_pts) if p_ok else 0)
                    w_ok_all.extend(w_oks)

                    hs = _fwd_capture(ids, check_visits=(idx_r == 0 and tag == "tr"))
                    if accum_full and type_sums_last is None:
                        D_hid = int(hs[s8.DEPTHS[0]].shape[1])
                        type_sums_last = {k: np.zeros((n_freq, D_hid), dtype=np.float64) for k in cap_keys}
                        type_sums_mean = {k: np.zeros((n_freq, D_hid), dtype=np.float64) for k in cap_keys}
                        rare_sum_last = {k: np.zeros(D_hid, dtype=np.float64) for k in cap_keys}
                        rare_sum_mean = {k: np.zeros(D_hid, dtype=np.float64) for k in cap_keys}

                    for ck in cap_keys:
                        arr = hs[ck]
                        for wi, ok_flag in enumerate(w_oks):
                            if ok_flag:
                                w_last_vecs[ck].append(arr[wl_idxs[wi]])
                                w_mean_vecs[ck].append(arr[ws_toks[wi]].mean(axis=0))
                            else:
                                w_last_vecs[ck].append(np.zeros(arr.shape[1], dtype=np.float32))
                                w_mean_vecs[ck].append(np.zeros(arr.shape[1], dtype=np.float32))

                    if accum_full:
                        all_clean = r["clean_all_spans"]
                        all_wl, all_ws, all_ok = s8._map_spans_with_offs(offs, all_clean)
                        freq_tids, freq_wl, freq_ws = [], [], []
                        rare_wl, rare_ws = [], []
                        for (_a, _b, w_str), wli, wsi, ok_f in zip(all_clean, all_wl, all_ws, all_ok):
                            if not ok_f:
                                continue
                            if (not prepend_bos) and (not wsi or wsi[0] == 0):
                                continue
                            tid = word_to_tid.get(w_str)
                            if tid is not None:
                                type_counts[tid] += 1
                                freq_tids.append(tid)
                                freq_wl.append(wli)
                                freq_ws.append(wsi)
                            else:
                                rare_count += 1
                                rare_wl.append(wli)
                                rare_ws.append(wsi)
                        for ck in cap_keys:
                            arr64 = hs[ck].astype(np.float64)
                            if freq_tids:
                                np.add.at(type_sums_last[ck], freq_tids, arr64[freq_wl])
                                w_means_f = np.stack([arr64[ws].mean(axis=0) for ws in freq_ws], axis=0)
                                np.add.at(type_sums_mean[ck], freq_tids, w_means_f)
                            if rare_wl:
                                rare_sum_last[ck] += arr64[rare_wl].sum(axis=0)
                                rare_sum_mean[ck] += sum(arr64[ws].mean(axis=0) for ws in rare_ws)

                    emb_seq = emb_layer(mx.array([ids], dtype=mx.int32))[0].astype(mx.float32)
                    mx.eval(emb_seq)
                    emb_np = np.asarray(emb_seq, dtype=np.float16)
                    for wi, ok_flag in enumerate(w_oks):
                        emb_w_last.append(emb_np[wl_idxs[wi]] if ok_flag else np.zeros(emb_np.shape[1], dtype=np.float16))

                    if p_ok:
                        hsp = hs if (p_ids == ids) else _fwd_capture(p_ids, check_visits=False)
                        for ck in cap_keys:
                            punct_vecs[ck].append(hsp[ck][p_pts])
                        if want_final_punct:
                            punct_final_vecs.append(hsp["final"][p_pts])
                        if emb_punct is not None:
                            ep_seq = emb_np if (p_ids == ids) else np.asarray(
                                emb_layer(mx.array([p_ids], dtype=mx.int32))[0].astype(mx.float32), dtype=np.float16
                            )
                            emb_punct.append(ep_seq[p_pts])

                    if (idx_r + 1) % 600 == 0 or (idx_r + 1) == len(man):
                        print(
                            f"  [{mkey:13s} {frame_tag:4s} {tag:2s}] {idx_r+1}/{len(man)} "
                            f"first_tok={first_tok_ids[0]} ({time.time()-ts:.1f}s)",
                            flush=True,
                        )

                ft_arr = np.array(first_tok_ids, dtype=np.int32)
                n_began_bos = int(np.sum(ft_arr == int(bos_id))) if bos_id is not None else 0
                n_texts_split = int(len(ft_arr))
                print(
                    f"  [84f BOS {mkey} {frame_tag} {tag}] tokenizer_bos_token_id={bos_id} | "
                    f"n_texts_began_with_bos={n_began_bos} | n_texts={n_texts_split}",
                    flush=True,
                )
                if prepend_bos and bos_id is not None and n_began_bos < n_texts_split:
                    raise RuntimeError(
                        f"Item 84f BOS gate FAILED on {mkey} {frame_tag} {tag}: "
                        f"bos_id={bos_id}, n_texts_began_with_bos={n_began_bos}/{n_texts_split}"
                    )

                pack = {
                    f"{tag}_w_ok": np.array(w_ok_all, dtype=bool),
                    f"{tag}_p_ok": np.array(p_ok_all, dtype=bool),
                    f"{tag}_p_cnt": np.array(p_cnt_all, dtype=np.int32),
                    f"{tag}_first_tok_ids": ft_arr,
                    f"{tag}_emb_w_last": np.stack(emb_w_last, axis=0),
                }
                if emb_punct is not None:
                    pack[f"{tag}_emb_punct"] = np.concatenate(emb_punct, axis=0)
                for ck in cap_keys:
                    pack[f"{tag}_w_last_{ck}"] = np.stack(w_last_vecs[ck], axis=0).astype(np.float16)
                    pack[f"{tag}_w_mean_{ck}"] = np.stack(w_mean_vecs[ck], axis=0).astype(np.float16)
                    pack[f"{tag}_punct_{ck}"] = np.concatenate(punct_vecs[ck], axis=0).astype(np.float16)
                if want_final_punct:
                    pack[f"{tag}_punct_final"] = np.concatenate(punct_final_vecs, axis=0).astype(np.float16)
                if accum_full:
                    pack["tr_type_counts"] = type_counts.astype(np.int32)
                    pack["tr_rare_count"] = np.array([rare_count], dtype=np.int64)
                    for ck in cap_keys:
                        pack[f"tr_type_sums_w_last_{ck}"] = type_sums_last[ck].astype(np.float32)
                        pack[f"tr_type_sums_w_mean_{ck}"] = type_sums_mean[ck].astype(np.float32)
                        pack[f"tr_rare_sum_w_last_{ck}"] = rare_sum_last[ck].astype(np.float64)
                        pack[f"tr_rare_sum_w_mean_{ck}"] = rare_sum_mean[ck].astype(np.float64)
                return pack

            p_tr = _extract_split(tr_man, "tr")
            p_ev = _extract_split(ev_man, "ev")
            return {**p_tr, **p_ev}

        try:
            if not out_prim.exists():
                pack_p = _extract_one_frame(prepend_bos=False, frame_tag="prim")
                tmp = out_prim.with_suffix(".tmp.npz")
                np.savez(tmp, **pack_p)
                tmp.replace(out_prim)
                print(f"[SPEC8B:EXTRACT DONE {mkey} PRIMARY] {out_prim} ({out_prim.stat().st_size / 1e6:.1f} MB)", flush=True)
                del pack_p
                gc.collect()
            if (not bos_same) and (not out_bos.exists()):
                pack_b = _extract_one_frame(prepend_bos=True, frame_tag="bos")
                tmp = out_bos.with_suffix(".tmp.npz")
                np.savez(tmp, **pack_b)
                tmp.replace(out_bos)
                print(f"[SPEC8B:EXTRACT DONE {mkey} BOS] {out_bos} ({out_bos.stat().st_size / 1e6:.1f} MB)", flush=True)
                del pack_b
                gc.collect()
        finally:
            for cls, orig in patched.items():
                cls.__call__ = orig

        del model, mlx_tok, hf_tok
        mx.clear_cache()
        gc.collect()
    print(f"[SPEC8B:ALL EXTRACT DONE] in {time.time()-t0:.1f}s", flush=True)


def _sanity_check_matrix(X: np.ndarray, gate_top1: bool = True) -> dict:
    """Items 26b & 33b: `max_norm / median_norm <= 10.0` gates every variant; `top1_pc_var_share <= 0.30`
    gates word variants (`W_last`, `W_mean`, `CONTENT`) and is reported (not gating) at `PUNCT`."""
    X64 = np.asarray(X, dtype=np.float64)
    norms = np.linalg.norm(X64, axis=1)
    med = float(np.median(norms))
    p99 = float(np.percentile(norms, 99))
    mx = float(np.max(norms))
    ratio = mx / max(1e-12, med)
    Xc = X64 - X64.mean(axis=0, keepdims=True)
    cov = (Xc.T @ Xc) / float(len(Xc))
    eigs = np.linalg.eigvalsh(cov)
    tot = float(np.maximum(eigs, 0.0).sum())
    top1 = float(eigs[-1] / max(1e-12, tot))
    passed = bool(ratio <= SANITY_MAX_OVER_MED and ((not gate_top1) or (top1 <= SANITY_MAX_TOP1_VAR)))
    return {
        "n_rows": int(X64.shape[0]),
        "median_norm": round(med, 4),
        "p99_norm": round(p99, 4),
        "max_norm": round(mx, 4),
        "max_over_median": round(ratio, 4),
        "top1_pc_var_share": round(top1, 5),
        "top1_gating_applied": bool(gate_top1),
        "passes_sanity_gate": passed,
    }


def _score_one_frame(
    frame_name: str,
    cache_dir: Path,
    tr_man: list,
    ev_man: list,
    full_tr_counts: Counter,
    word_to_tid: dict,
    meta_all: dict,
    assert_table1_parity: bool,
):
    """Score one complete Spec 8b frame (either Primary `as_run_excl_tok0` or Robustness `bos_prepended`)."""
    import extract_and_align_code_lattice as cl
    import run_unified_ridge_procrustes_ladder_cpu as ul

    t0 = time.time()
    tmeta = meta_all["tokenizer_bos_meta"]
    raw = {}
    first_tok_logged = {}
    for m in s8.ALL_7:
        if frame_name == "bos_prepended" and not tmeta[m]["bos_frame_identical_to_primary"]:
            p = cache_dir / f"spec8b_bos_{m}.npz"
        else:
            p = cache_dir / f"spec8b_primary_{m}.npz"
        z = np.load(p)
        raw[m] = z
        ft_tr = z["tr_first_tok_ids"]
        ft_ev = z["ev_first_tok_ids"]
        bos_id = tmeta[m]["tokenizer_bos_token_id"]
        n_tr_bos = int(np.sum(ft_tr == int(bos_id))) if bos_id is not None else 0
        n_ev_bos = int(np.sum(ft_ev == int(bos_id))) if bos_id is not None else 0
        first_tok_logged[m] = {
            "source_npz": p.name,
            "tokenizer_bos_token_id": bos_id,
            "n_texts_began_with_bos": int(n_tr_bos + n_ev_bos),
            "n_texts": int(len(ft_tr) + len(ft_ev)),
            "tr_n_texts_began_with_bos": int(n_tr_bos),
            "tr_n_texts": int(len(ft_tr)),
            "ev_n_texts_began_with_bos": int(n_ev_bos),
            "ev_n_texts": int(len(ft_ev)),
            "tr_first_tok_id_sample": int(ft_tr[0]),
            "ev_first_tok_id_sample": int(ft_ev[0]),
            "tr_frac_began_with_bos": round(float(np.mean(ft_tr == bos_id)), 5) if bos_id is not None else 0.0,
            "ev_frac_began_with_bos": round(float(np.mean(ft_ev == bos_id)), 5) if bos_id is not None else 0.0,
            "bos_84f_explicit_override": (
                "as_run_excl_tok0_table1_parity_frame_intentionally_matches_spec8_as_run"
                if (frame_name == "as_run_excl_tok0" and bos_id is not None and (n_tr_bos + n_ev_bos) < (len(ft_tr) + len(ft_ev)))
                else None
            ),
        }
        if frame_name == "bos_prepended" and bos_id is not None and (n_tr_bos + n_ev_bos) < (len(ft_tr) + len(ft_ev)):
            raise RuntimeError(
                f"Item 84f BOS gate FAILED in bos_prepended scoring on {m}: "
                f"{n_tr_bos + n_ev_bos}/{len(ft_tr) + len(ft_ev)}"
            )

    w_ok_tr = np.logical_and.reduce([raw[k]["tr_w_ok"] for k in s8.ALL_7])
    w_ok_ev = np.logical_and.reduce([raw[k]["ev_w_ok"] for k in s8.ALL_7])
    p_ok_tr = np.logical_and.reduce([raw[k]["tr_p_ok"] for k in s8.ALL_7])
    p_ok_ev = np.logical_and.reduce([raw[k]["ev_p_ok"] for k in s8.ALL_7])

    tr_words_all = [w for r in tr_man for _, _, w in r["word_spans"]]
    ev_words_all = [w for r in ev_man for _, _, w in r["word_spans"]]
    tr_is_cont_all = np.array([c for r in tr_man for c in r["word_is_content"]], dtype=bool)
    ev_is_cont_all = np.array([c for r in ev_man for c in r["word_is_content"]], dtype=bool)
    ev_w_grps_all = [r["group_id"] for r in ev_man for _ in r["word_spans"]]
    ev_w_doms_all = [r["domain"] for r in ev_man for _ in r["word_spans"]]

    def _slice_p(arr, cnt, ok_m, keep_m):
        offs = np.concatenate([[0], np.cumsum(cnt)])
        return np.concatenate([arr[offs[i] : offs[i + 1]] for i in range(len(keep_m)) if keep_m[i]], axis=0).astype(np.float64)

    def _score_static_and_own_type(Zev_t, pca_p, own_mu, stat_emb, folds, grps, gids, n_grp, s_masks, is_rem):
        own_res = {sk: {} for sk in s_masks}
        stat_res = {sk: {"procrustes": {}, "procrustes_per_axis_scale": {}, "ridge": {}} for sk in s_masks}
        for bk in s8.BLINDS:
            mu_b, Vb, rms_b = pca_p[bk]
            Y_b = Zev_t[bk]
            if is_rem:
                P_type = ((np.zeros((Y_b.shape[0], mu_b.shape[1]), dtype=np.float64) - mu_b) @ Vb) / rms_b
            else:
                P_type = ((own_mu[bk] - mu_b) @ Vb) / rms_b
            s_type = s8._score_predictions_by_strata(Y_b, P_type, gids, n_grp, s_masks)
            for sk in s_masks:
                own_res[sk][bk] = s_type[sk]
            E_tr, E_ev = stat_emb[bk]
            _, Ze_ev, _, _, _, _ = s8._pca_project_with_params(E_tr, E_ev, d_out=min(s8.K_DIM, E_tr.shape[1]), min_eig=1e-10)
            p_ep = s8._oof_preds_procrustes(Ze_ev, Y_b, folds, per_axis_scale=False, cl=cl, ul=ul)
            p_epa = s8._oof_preds_procrustes(Ze_ev, Y_b, folds, per_axis_scale=True, cl=cl, ul=ul)
            p_er, _ = s8._oof_preds_ridge_primal(Ze_ev, Y_b, folds, grps)
            sp = s8._score_predictions_by_strata(Y_b, p_ep, gids, n_grp, s_masks)
            spa = s8._score_predictions_by_strata(Y_b, p_epa, gids, n_grp, s_masks)
            sr = s8._score_predictions_by_strata(Y_b, p_er, gids, n_grp, s_masks)
            for sk in s_masks:
                stat_res[sk]["procrustes"][bk] = sp[sk]
                stat_res[sk]["procrustes_per_axis_scale"][bk] = spa[sk]
                stat_res[sk]["ridge"][bk] = sr[sk]
        return own_res, stat_res

    def _eval_block(
        Xtr_d, Xev_d, tag, var_name, dep, folds, grps, gids, n_grp, s_masks, s_counts, s_order,
        own_mu, stat_emb, is_rem, invalid_models: set, override_ink_pair=None, rule_ink_pair=None,
        rule_ink_label: str = "C5_inkling_rule",
    ):
        Ztr, Zev, pca_p = {}, {}, {}
        for k in s8.ALL_7:
            z_tr, z_ev, mu_k, V_k, rms_k, _ = s8._pca_project_with_params(Xtr_d[k], Xev_d[k], d_out=s8.K_DIM)
            Ztr[k], Zev[k] = z_tr, z_ev
            pca_p[k] = (mu_k, V_k, rms_k)
        ink_tr, ink_ev = override_ink_pair if override_ink_pair is not None else (Ztr["inkling2_mini"], Zev["inkling2_mini"])
        _, c4_ev = cl.gpa_consensus([Ztr[k] for k in s8.TEACHERS_4], [Zev[k] for k in s8.TEACHERS_4], n_iters=10)
        _, c5_ev = cl.gpa_consensus([Ztr[k] for k in s8.TEACHERS_4] + [ink_tr], [Zev[k] for k in s8.TEACHERS_4] + [ink_ev], n_iters=10)

        # Item 34: Labelled sensitivity — Inkling at structural rule loop-exit visit (v17/v29/v41/v47) beside as-registered
        extra_sens_sources = []
        if rule_ink_pair is not None:
            r_tr, r_ev = rule_ink_pair
            _, c5_rule_ev = cl.gpa_consensus(
                [Ztr[k] for k in s8.TEACHERS_4] + [r_tr],
                [Zev[k] for k in s8.TEACHERS_4] + [r_ev],
                n_iters=10,
            )
            extra_sens_sources.append(("inkling2_mini_rule_sensitivity", r_ev))
            extra_sens_sources.append((rule_ink_label, c5_rule_ev))

        # Item 26b: if any teacher fails the sanity gate, ALSO report C5 / C4 without invalid teacher(s)
        extra_valid_sources = []
        invalid_teachers = [t for t in s8.TEACHERS_5 if t in invalid_models]
        if invalid_teachers:
            vt4 = [t for t in s8.TEACHERS_4 if t not in invalid_models]
            vt5 = [t for t in s8.TEACHERS_5 if t not in invalid_models]
            if len(vt4) >= 2:
                _, c4v_ev = cl.gpa_consensus([Ztr[k] for k in vt4], [Zev[k] for k in vt4], n_iters=10)
                extra_valid_sources.append(("C4_excluding_invalid", c4v_ev))
            if len(vt5) >= 2:
                tr5v = [ink_tr if k == "inkling2_mini" else Ztr[k] for k in vt5]
                ev5v = [ink_ev if k == "inkling2_mini" else Zev[k] for k in vt5]
                _, c5v_ev = cl.gpa_consensus(tr5v, ev5v, n_iters=10)
                extra_valid_sources.append(("C5_excluding_invalid", c5v_ev))

        rng_n = np.random.default_rng(s8._det_seed(f"8b|{frame_name}|{var_name}|d{dep}|{tag}") % (2**31 - 1))
        t5_tr = [Ztr[k] for k in s8.TEACHERS_4] + [ink_tr]
        t5_ev = [Zev[k] for k in s8.TEACHERS_4] + [ink_ev]
        _, c5_null_ev = cl.gpa_consensus(
            [m[rng_n.permutation(len(m))] for m in t5_tr],
            [m[rng_n.permutation(len(m))] for m in t5_ev],
            n_iters=10,
        )
        Ys = {bk: Zev[bk] for bk in s8.BLINDS}
        sources = (
            [(t, Zev[t]) for t in s8.TEACHERS_4]
            + [("inkling2_mini", ink_ev), ("C4", c4_ev), ("C5", c5_ev), ("C5_all_shuffled_null", c5_null_ev)]
            + extra_valid_sources
            + extra_sens_sources
        )
        scored_by_src = {
            sn: s8._eval_256_all_maps_by_strata(Zm, Ys, folds, grps, gids, n_grp, s_masks, cl, ul)
            for sn, Zm in sources
        }
        own_res, stat_res = _score_static_and_own_type(Zev, pca_p, own_mu, stat_emb, folds, grps, gids, n_grp, s_masks, is_rem)

        valid_teachers_for_best = [t for t in s8.TEACHERS_5 if t not in invalid_models] or list(s8.TEACHERS_5)
        out_by_stratum = {}
        for sk in s_order:
            st_out = {
                "n_tokens": s_counts[sk]["n_tokens"],
                "n_types": s_counts[sk]["n_types"],
                "invalid_models_in_cell": sorted(invalid_models),
            }
            if sk == "rare_lt5_no_identity_control":
                st_out["identity_control_applies"] = False
                st_out["no_survival_claim_may_rest_on_rare_stratum"] = True
            for mp in ("procrustes", "procrustes_per_axis_scale", "ridge"):
                scored_mp = {sn: scored_by_src[sn][sk][mp] for sn, _ in sources}
                best_single_t = max(
                    valid_teachers_for_best,
                    key=lambda t: 0.5 * (scored_mp[t]["phi4_mini"]["r2_frob"] + scored_mp[t]["olmo3_7b"]["r2_frob"]),
                )
                verdicts = s8._compute_verdicts_A_and_B(
                    scored_mp, best_single_t, stat_res[sk][mp], own_res[sk],
                    seed_prefix=f"s8b|{frame_name}|{var_name}|d{dep}|{tag}|{sk}|{mp}",
                )
                by_src_pub = {}
                for sn, _ in sources:
                    rec = s8._pub_r2_per_bk(scored_mp[sn])
                    if sn in invalid_models:
                        rec["sanity_gate_status"] = "not_valid"
                    by_src_pub[sn] = rec
                c5_minus_c4_asreg = s8._paired_group_boot_r2_with_targets(
                    scored_mp["C5"], scored_mp["C4"], seed=s8._det_seed(f"s8b|c5c4|{frame_name}|{var_name}|d{dep}|{tag}|{sk}|{mp}")
                )
                sens_item34 = None
                if rule_ink_pair is not None:
                    c5r_minus_c4 = s8._paired_group_boot_r2_with_targets(
                        scored_mp[rule_ink_label], scored_mp["C4"],
                        seed=s8._det_seed(f"s8b|c5rc4|{frame_name}|{var_name}|d{dep}|{tag}|{sk}|{mp}"),
                    )
                    bt = c5r_minus_c4["by_target"]
                    adds_both = bool(
                        bt["phi4_mini"]["r2_excludes_zero"] and bt["phi4_mini"]["delta_r2_frob"] > 0.0
                        and bt["olmo3_7b"]["r2_excludes_zero"] and bt["olmo3_7b"]["delta_r2_frob"] > 0.0
                    )
                    sens_item34 = {
                        "label": "LABELLED_SENSITIVITY_INKLING_RULE_VISIT (Item 34; never replaces as-registered C5)",
                        "rule_visit": int(INKLING_RULE_BY_DEPTH[dep]),
                        "C5_rule_source_name": rule_ink_label,
                        "C5_rule_r2": by_src_pub[rule_ink_label],
                        "C4_r2": by_src_pub["C4"],
                        "C5_rule_minus_C4": c5r_minus_c4,
                        "C5_as_registered_minus_C4": c5_minus_c4_asreg,
                        "adds_to_consensus_both_targets_gt0_ci_excl0": adds_both,
                    }
                st_out[mp] = {
                    "by_source": by_src_pub,
                    "best_single_teacher": best_single_t,
                    "C5_minus_best_single": verdicts["verdict_B_blend_advantage"]["C5_minus_best_single"],
                    "C5_minus_all_shuffled_null": verdicts["verdict_A_agreement"]["C5_minus_all_shuffled_null"],
                    "C5_minus_C4": c5_minus_c4_asreg,
                    "verdicts": verdicts,
                    "item34_inkling_rule_visit_sensitivity": sens_item34,
                }
            out_by_stratum[sk] = st_out
        return out_by_stratum, own_res, stat_res

    def _target_only_verdicts(verdicts_obj: dict, target_key: str = "olmo3_7b") -> dict:
        """Item 36d: Evaluate whether Verdict (A) and Verdict (B) hold on `olmo3_7b` alone."""
        va = verdicts_obj["verdict_A_agreement"]
        vb = verdicts_obj["verdict_B_blend_advantage"]
        def _t_pos(diff_obj):
            bt = diff_obj["by_target"][target_key]
            return bool(bt["r2_excludes_zero"] and bt["delta_r2_frob"] > 0.0)
        c5_ok = all(_t_pos(va[k]) for k in ("C5_minus_all_shuffled_null", "C5_minus_static_embedding", "C5_minus_own_type_mean"))
        bs_ok = all(_t_pos(va[k]) for k in ("best_single_minus_all_shuffled_null", "best_single_minus_static_embedding", "best_single_minus_own_type_mean"))
        b_ok = _t_pos(vb["C5_minus_best_single"])
        return {
            "target": target_key,
            "verdict_A_holds_on_target_alone": bool(c5_ok and bs_ok),
            "C5_beats_all_3_baselines": c5_ok,
            "best_single_beats_all_3_baselines": bs_ok,
            "verdict_B_holds_on_target_alone": b_ok,
            "C5_minus_best_single_on_target": vb["C5_minus_best_single"]["by_target"][target_key],
        }

    def _compute_5x_union_mask(get_mat_fn, n_rows: int) -> tuple:
        """Item 36a: Union across all 7 models x 4 depths of rows whose norm > 5x that matrix's median."""
        excl = np.zeros(n_rows, dtype=bool)
        n_gt5_by_md = {k: {} for k in s8.ALL_7}
        max_ratio_before = {k: {} for k in s8.ALL_7}
        for dep in s8.DEPTHS:
            for k in s8.ALL_7:
                X = get_mat_fn(k, dep)
                ns = np.linalg.norm(X, axis=1)
                med = float(np.median(ns))
                bad = ns > (ROW_EXCL_MAX_OVER_MED * med)
                excl |= bad
                n_gt5_by_md[k][f"depth_{dep}"] = int(bad.sum())
                max_ratio_before[k][f"depth_{dep}"] = round(float(ns.max() / max(1e-12, med)), 4)
        keep = ~excl
        meta_36a = {
            "threshold_x_median": ROW_EXCL_MAX_OVER_MED,
            "n_rows_before": int(n_rows),
            "n_rows_excluded_union": int(excl.sum()),
            "frac_rows_excluded": round(float(excl.mean()), 6) if n_rows else 0.0,
            "n_rows_remaining": int(keep.sum()),
            "n_gt5x_by_model_depth": n_gt5_by_md,
            "max_over_median_before_excl": max_ratio_before,
        }
        return keep, meta_36a

    sanity_audit = {"PUNCT_as_published": {}, "PUNCT_rule36a": {}, "W_last": {}, "W_mean": {}, "CONTENT": {}}
    row_excl_audit = {}

    # 1. PUNCT — reported TWO ways (Item 36c): (i) as published (no row exclusion) for Table 1 parity; (ii) with rule 36a
    p_grps_ev, p_doms_ev, p_toks_tr, p_toks_ev = [], [], [], []
    for i, r in enumerate(tr_man):
        if p_ok_tr[i]:
            p_toks_tr.extend([s8._extract_punct_tail_token(seg) for seg in r["segs"]])
    for i, r in enumerate(ev_man):
        if p_ok_ev[i]:
            ns = int(raw["gemma4_e4b"]["ev_p_cnt"][i])
            p_grps_ev.extend([r["group_id"]] * ns)
            p_doms_ev.extend([r["domain"]] * ns)
            p_toks_ev.extend([s8._extract_punct_tail_token(seg) for seg in r["segs"]])
    p_folds, p_uniq, p_gids = s8._make_sec41_2fold_groups(p_grps_ev, p_doms_ev)
    p_n_grp = len(p_uniq)
    p_s_masks = {"all_punct_tokens": np.ones(len(p_toks_ev), dtype=bool)}
    p_s_counts = {"all_punct_tokens": {"n_tokens": len(p_toks_ev), "n_types": len(set(p_toks_ev)), "n_groups_present": p_n_grp}}
    punct_stat_emb = {
        bk: (
            _slice_p(raw[bk]["tr_emb_punct"], raw[bk]["tr_p_cnt"], raw[bk]["tr_p_ok"], p_ok_tr),
            _slice_p(raw[bk]["ev_emb_punct"], raw[bk]["ev_p_cnt"], raw[bk]["ev_p_ok"], p_ok_ev),
        )
        for bk in s8.BLINDS
    }

    # Compute Item 36a 5x-median union mask for PUNCT (tr and ev) across ALL_7 x DEPTHS
    p_keep_tr, p_excl_tr_meta = _compute_5x_union_mask(
        lambda k, d: _slice_p(raw[k][f"tr_punct_{d}"], raw[k]["tr_p_cnt"], raw[k]["tr_p_ok"], p_ok_tr),
        len(p_toks_tr),
    )
    p_keep_ev, p_excl_ev_meta = _compute_5x_union_mask(
        lambda k, d: _slice_p(raw[k][f"ev_punct_{d}"], raw[k]["ev_p_cnt"], raw[k]["ev_p_ok"], p_ok_ev),
        len(p_toks_ev),
    )
    row_excl_audit["PUNCT"] = {"tr": p_excl_tr_meta, "ev": p_excl_ev_meta}

    # Filtered PUNCT metadata under rule 36a
    p_toks_tr_36a = [t for t, f in zip(p_toks_tr, p_keep_tr) if f]
    p_toks_ev_36a = [t for t, f in zip(p_toks_ev, p_keep_ev) if f]
    p_grps_ev_36a = [g for g, f in zip(p_grps_ev, p_keep_ev) if f]
    p_doms_ev_36a = [d for d, f in zip(p_doms_ev, p_keep_ev) if f]
    p_folds_36a, p_uniq_36a, p_gids_36a = s8._make_sec41_2fold_groups(p_grps_ev_36a, p_doms_ev_36a)
    p_n_grp_36a = len(p_uniq_36a)
    p_s_masks_36a = {"all_punct_tokens": np.ones(len(p_toks_ev_36a), dtype=bool)}
    p_s_counts_36a = {"all_punct_tokens": {"n_tokens": len(p_toks_ev_36a), "n_types": len(set(p_toks_ev_36a)), "n_groups_present": p_n_grp_36a}}
    punct_stat_emb_36a = {bk: (punct_stat_emb[bk][0][p_keep_tr], punct_stat_emb[bk][1][p_keep_ev]) for bk in s8.BLINDS}

    # (i) PUNCT 30% AS PUBLISHED (no row exclusion) — Table 1 parity gate on Primary, sensitivity on BOS
    Xtr_p30 = {k: _slice_p(raw[k]["tr_punct_30"], raw[k]["tr_p_cnt"], raw[k]["tr_p_ok"], p_ok_tr) for k in s8.ALL_7}
    Xev_p30 = {k: _slice_p(raw[k]["ev_punct_30"], raw[k]["ev_p_cnt"], raw[k]["ev_p_ok"], p_ok_ev) for k in s8.ALL_7}
    p30_san_pub = {
        k: {
            "tr": _sanity_check_matrix(Xtr_p30[k], gate_top1=PUNCT_TOP1_GATING),
            "ev": _sanity_check_matrix(Xev_p30[k], gate_top1=PUNCT_TOP1_GATING),
        }
        for k in s8.ALL_7
    }
    sanity_audit["PUNCT_as_published"]["depth_30"] = p30_san_pub
    inv_p30_pub = {k for k in s8.ALL_7 if not (p30_san_pub[k]["tr"]["passes_sanity_gate"] and p30_san_pub[k]["ev"]["passes_sanity_gate"])}

    Xtr_p30_rem, Xev_p30_rem, p30_own = {}, {}, {}
    for k in s8.ALL_7:
        xr_t, xr_e, mu_e = s8._remove_train_type_means_direct(Xtr_p30[k], p_toks_tr, Xev_p30[k], p_toks_ev)
        Xtr_p30_rem[k], Xev_p30_rem[k] = xr_t, xr_e
        if k in s8.BLINDS:
            p30_own[k] = mu_e

    Xtr_if = _slice_p(raw["inkling2_mini"]["tr_punct_final"], raw["inkling2_mini"]["tr_p_cnt"], raw["inkling2_mini"]["tr_p_ok"], p_ok_tr)
    Xev_if = _slice_p(raw["inkling2_mini"]["ev_punct_final"], raw["inkling2_mini"]["ev_p_cnt"], raw["inkling2_mini"]["ev_p_ok"], p_ok_ev)
    ztr_if, zev_if, _, _, _, _ = s8._pca_project_with_params(Xtr_if, Xev_if, d_out=s8.K_DIM)
    Xtr_if_r, Xev_if_r, _ = s8._remove_train_type_means_direct(Xtr_if, p_toks_tr, Xev_if, p_toks_ev)
    ztr_ifr, zev_ifr, _, _, _, _ = s8._pca_project_with_params(Xtr_if_r, Xev_if_r, d_out=s8.K_DIM)

    Xtr_i17 = _slice_p(raw["inkling2_mini"]["tr_punct_rule_30"], raw["inkling2_mini"]["tr_p_cnt"], raw["inkling2_mini"]["tr_p_ok"], p_ok_tr)
    Xev_i17 = _slice_p(raw["inkling2_mini"]["ev_punct_rule_30"], raw["inkling2_mini"]["ev_p_cnt"], raw["inkling2_mini"]["ev_p_ok"], p_ok_ev)
    ztr_i17, zev_i17, _, _, _, _ = s8._pca_project_with_params(Xtr_i17, Xev_i17, d_out=s8.K_DIM)
    Xtr_i17_r, Xev_i17_r, _ = s8._remove_train_type_means_direct(Xtr_i17, p_toks_tr, Xev_i17, p_toks_ev)
    ztr_i17r, zev_i17r, _, _, _, _ = s8._pca_project_with_params(Xtr_i17_r, Xev_i17_r, d_out=s8.K_DIM)

    pt1_pub_raw, _, _ = _eval_block(
        Xtr_p30, Xev_p30, "raw_table1_aspub", "PUNCT_Table1_aspub", 30,
        p_folds, p_grps_ev, p_gids, p_n_grp, p_s_masks, p_s_counts, ("all_punct_tokens",),
        p30_own, punct_stat_emb, False, inv_p30_pub, override_ink_pair=(ztr_if, zev_if),
        rule_ink_pair=(ztr_i17, zev_i17), rule_ink_label="C5_inkling_v17",
    )
    pt1_pub_rem, _, _ = _eval_block(
        Xtr_p30_rem, Xev_p30_rem, "rem_table1_aspub", "PUNCT_Table1_aspub", 30,
        p_folds, p_grps_ev, p_gids, p_n_grp, p_s_masks, p_s_counts, ("all_punct_tokens",),
        p30_own, punct_stat_emb, True, inv_p30_pub, override_ink_pair=(ztr_ifr, zev_ifr),
        rule_ink_pair=(ztr_i17r, zev_i17r), rule_ink_label="C5_inkling_v17",
    )

    # (ii) PUNCT 30% WITH RULE 36a (5x-median union row exclusion)
    Xtr_p30_36a = {k: Xtr_p30[k][p_keep_tr] for k in s8.ALL_7}
    Xev_p30_36a = {k: Xev_p30[k][p_keep_ev] for k in s8.ALL_7}
    p30_san_36a = {
        k: {
            "tr": _sanity_check_matrix(Xtr_p30_36a[k], gate_top1=PUNCT_TOP1_GATING),
            "ev": _sanity_check_matrix(Xev_p30_36a[k], gate_top1=PUNCT_TOP1_GATING),
        }
        for k in s8.ALL_7
    }
    sanity_audit["PUNCT_rule36a"]["depth_30"] = p30_san_36a
    inv_p30_36a = {k for k in s8.ALL_7 if not (p30_san_36a[k]["tr"]["passes_sanity_gate"] and p30_san_36a[k]["ev"]["passes_sanity_gate"])}

    Xtr_p30_36a_rem, Xev_p30_36a_rem, p30_own_36a = {}, {}, {}
    for k in s8.ALL_7:
        xr_t, xr_e, mu_e = s8._remove_train_type_means_direct(Xtr_p30_36a[k], p_toks_tr_36a, Xev_p30_36a[k], p_toks_ev_36a)
        Xtr_p30_36a_rem[k], Xev_p30_36a_rem[k] = xr_t, xr_e
        if k in s8.BLINDS:
            p30_own_36a[k] = mu_e

    ztr_if_36a, zev_if_36a, _, _, _, _ = s8._pca_project_with_params(Xtr_if[p_keep_tr], Xev_if[p_keep_ev], d_out=s8.K_DIM)
    Xtr_if_36a_r, Xev_if_36a_r, _ = s8._remove_train_type_means_direct(Xtr_if[p_keep_tr], p_toks_tr_36a, Xev_if[p_keep_ev], p_toks_ev_36a)
    ztr_ifr_36a, zev_ifr_36a, _, _, _, _ = s8._pca_project_with_params(Xtr_if_36a_r, Xev_if_36a_r, d_out=s8.K_DIM)

    ztr_i17_36a, zev_i17_36a, _, _, _, _ = s8._pca_project_with_params(Xtr_i17[p_keep_tr], Xev_i17[p_keep_ev], d_out=s8.K_DIM)
    Xtr_i17_36a_r, Xev_i17_36a_r, _ = s8._remove_train_type_means_direct(Xtr_i17[p_keep_tr], p_toks_tr_36a, Xev_i17[p_keep_ev], p_toks_ev_36a)
    ztr_i17r_36a, zev_i17r_36a, _, _, _, _ = s8._pca_project_with_params(Xtr_i17_36a_r, Xev_i17_36a_r, d_out=s8.K_DIM)

    pt1_36a_raw, _, _ = _eval_block(
        Xtr_p30_36a, Xev_p30_36a, "raw_table1_rule36a", "PUNCT_Table1_rule36a", 30,
        p_folds_36a, p_grps_ev_36a, p_gids_36a, p_n_grp_36a, p_s_masks_36a, p_s_counts_36a, ("all_punct_tokens",),
        p30_own_36a, punct_stat_emb_36a, False, inv_p30_36a, override_ink_pair=(ztr_if_36a, zev_if_36a),
        rule_ink_pair=(ztr_i17_36a, zev_i17_36a), rule_ink_label="C5_inkling_v17",
    )
    pt1_36a_rem, _, _ = _eval_block(
        Xtr_p30_36a_rem, Xev_p30_36a_rem, "rem_table1_rule36a", "PUNCT_Table1_rule36a", 30,
        p_folds_36a, p_grps_ev_36a, p_gids_36a, p_n_grp_36a, p_s_masks_36a, p_s_counts_36a, ("all_punct_tokens",),
        p30_own_36a, punct_stat_emb_36a, True, inv_p30_36a, override_ink_pair=(ztr_ifr_36a, zev_ifr_36a),
        rule_ink_pair=(ztr_i17r_36a, zev_i17r_36a), rule_ink_label="C5_inkling_v17",
    )

    table1_cmp = {}
    table1_rule36a_shift = {}
    p_src_pub = pt1_pub_raw["all_punct_tokens"]["procrustes"]["by_source"]
    p_src_36a = pt1_36a_raw["all_punct_tokens"]["procrustes"]["by_source"]
    max_abs_36a_shift = 0.0
    for name in ("C5", "C4", "mistral7b", "qwen35_9b", "llama31_8b", "gemma4_e4b"):
        table1_cmp[name] = {}
        table1_rule36a_shift[name] = {}
        for bk in s8.BLINDS:
            obs_pub = p_src_pub[name][bk]["r2_frob"]
            obs_36a = p_src_36a[name][bk]["r2_frob"]
            ref = s8.TABLE1_REF_R2_FROB_30[name][bk]
            diff = round(obs_pub - ref, 5)
            shift_36a = round(obs_36a - obs_pub, 5)
            max_abs_36a_shift = max(max_abs_36a_shift, abs(shift_36a))
            tol = 0.015 if name == "C5" else 0.008
            ok_p = bool(abs(diff) <= tol)
            table1_cmp[name][bk] = {"obs_as_published": obs_pub, "table1_ref": ref, "diff": diff, "tol": tol, "within_tol": ok_p}
            table1_rule36a_shift[name][bk] = {
                "obs_as_published": obs_pub,
                "obs_rule36a": obs_36a,
                "diff_rule36a_minus_as_published": shift_36a,
                "within_0005": bool(abs(shift_36a) <= TABLE1_RULE36A_MAX_SHIFT),
            }
            if assert_table1_parity:
                assert ok_p, f"PARITY GATE FAILED on {frame_name} PUNCT 30% {name}->{bk}: obs={obs_pub} vs ref={ref}"
    table1_all_shifts_le_0005 = bool(max_abs_36a_shift <= TABLE1_RULE36A_MAX_SHIFT)
    print(
        f"[SPEC8B:{frame_name}] PUNCT 30% vs Table 1 (gate={assert_table1_parity}): "
        f"max|diff_t1|={max(abs(v['diff']) for r in table1_cmp.values() for v in r.values()):.5f} | "
        f"rule36a excl tr={p_excl_tr_meta['n_rows_excluded_union']} ev={p_excl_ev_meta['n_rows_excluded_union']} "
        f"max|shift_36a|={max_abs_36a_shift:.5f} (<=0.005? {table1_all_shifts_le_0005})",
        flush=True,
    )
    del Xtr_p30, Xev_p30, Xtr_p30_rem, Xev_p30_rem, Xtr_p30_36a, Xev_p30_36a, Xtr_p30_36a_rem, Xev_p30_36a_rem
    gc.collect()

    # Depth-matched PUNCT (30/50/70/85%) under rule 36a (ii)
    punct_by_depth = {}
    for dep in s8.DEPTHS:
        Xtr_pd_all = {k: _slice_p(raw[k][f"tr_punct_{dep}"], raw[k]["tr_p_cnt"], raw[k]["tr_p_ok"], p_ok_tr) for k in s8.ALL_7}
        Xev_pd_all = {k: _slice_p(raw[k][f"ev_punct_{dep}"], raw[k]["ev_p_cnt"], raw[k]["ev_p_ok"], p_ok_ev) for k in s8.ALL_7}
        Xtr_pd = {k: Xtr_pd_all[k][p_keep_tr] for k in s8.ALL_7}
        Xev_pd = {k: Xev_pd_all[k][p_keep_ev] for k in s8.ALL_7}
        del Xtr_pd_all, Xev_pd_all
        if f"depth_{dep}" not in sanity_audit["PUNCT_rule36a"]:
            sanity_audit["PUNCT_rule36a"][f"depth_{dep}"] = {
                k: {
                    "tr": _sanity_check_matrix(Xtr_pd[k], gate_top1=PUNCT_TOP1_GATING),
                    "ev": _sanity_check_matrix(Xev_pd[k], gate_top1=PUNCT_TOP1_GATING),
                }
                for k in s8.ALL_7
            }
        inv_pd = {
            k for k in s8.ALL_7
            if not (sanity_audit["PUNCT_rule36a"][f"depth_{dep}"][k]["tr"]["passes_sanity_gate"]
                    and sanity_audit["PUNCT_rule36a"][f"depth_{dep}"][k]["ev"]["passes_sanity_gate"])
        }
        Xtr_pr, Xev_pr, pd_own = {}, {}, {}
        for k in s8.ALL_7:
            xr_t, xr_e, mu_e = s8._remove_train_type_means_direct(Xtr_pd[k], p_toks_tr_36a, Xev_pd[k], p_toks_ev_36a)
            Xtr_pr[k], Xev_pr[k] = xr_t, xr_e
            if k in s8.BLINDS:
                pd_own[k] = mu_e
        Xtr_ir = _slice_p(raw["inkling2_mini"][f"tr_punct_rule_{dep}"], raw["inkling2_mini"]["tr_p_cnt"], raw["inkling2_mini"]["tr_p_ok"], p_ok_tr)[p_keep_tr]
        Xev_ir = _slice_p(raw["inkling2_mini"][f"ev_punct_rule_{dep}"], raw["inkling2_mini"]["ev_p_cnt"], raw["inkling2_mini"]["ev_p_ok"], p_ok_ev)[p_keep_ev]
        ztr_ir, zev_ir, _, _, _, _ = s8._pca_project_with_params(Xtr_ir, Xev_ir, d_out=s8.K_DIM)
        Xtr_ir_r, Xev_ir_r, _ = s8._remove_train_type_means_direct(Xtr_ir, p_toks_tr_36a, Xev_ir, p_toks_ev_36a)
        ztr_irr, zev_irr, _, _, _, _ = s8._pca_project_with_params(Xtr_ir_r, Xev_ir_r, d_out=s8.K_DIM)
        pr_raw, _, _ = _eval_block(
            Xtr_pd, Xev_pd, "raw_rule36a", "PUNCT", dep,
            p_folds_36a, p_grps_ev_36a, p_gids_36a, p_n_grp_36a, p_s_masks_36a, p_s_counts_36a, ("all_punct_tokens",),
            pd_own, punct_stat_emb_36a, False, inv_pd,
            rule_ink_pair=(ztr_ir, zev_ir), rule_ink_label=f"C5_inkling_rule_v{INKLING_RULE_BY_DEPTH[dep]}",
        )
        pr_rem, _, _ = _eval_block(
            Xtr_pr, Xev_pr, "rem_rule36a", "PUNCT", dep,
            p_folds_36a, p_grps_ev_36a, p_gids_36a, p_n_grp_36a, p_s_masks_36a, p_s_counts_36a, ("all_punct_tokens",),
            pd_own, punct_stat_emb_36a, True, inv_pd,
            rule_ink_pair=(ztr_irr, zev_irr), rule_ink_label=f"C5_inkling_rule_v{INKLING_RULE_BY_DEPTH[dep]}",
        )
        punct_by_depth[f"depth_{dep}"] = {
            "i_raw": pr_raw["all_punct_tokens"],
            "ii_punct_type_mean_removed": pr_rem["all_punct_tokens"],
            "reading_4way_ridge": s8._classify_reading_4way(
                pr_rem["all_punct_tokens"]["ridge"]["verdicts"], pr_raw["all_punct_tokens"]["ridge"]["verdicts"]
            ),
            "reading_4way_procrustes": s8._classify_reading_4way(
                pr_rem["all_punct_tokens"]["procrustes"]["verdicts"], pr_raw["all_punct_tokens"]["procrustes"]["verdicts"]
            ),
        }
        del Xtr_pd, Xev_pd, Xtr_pr, Xev_pr
        gc.collect()

    # 2. Word-position variants (W_last, W_mean, CONTENT) across all 4 depths WITH Item 36a 5x-median row exclusion
    STRATA_ORDER = ("ge20_identity_controlled", "freq_5_to_19", "rare_lt5_no_identity_control", "all_eval_tokens")
    by_variant = {}
    for var_name, raw_pfx, content_only in (("W_last", "w_last", False), ("W_mean", "w_mean", False), ("CONTENT", "w_last", True)):
        mtr0 = w_ok_tr & tr_is_cont_all if content_only else w_ok_tr
        mev0 = w_ok_ev & ev_is_cont_all if content_only else w_ok_ev
        # Item 36a: union over ALL_7 models x 4 depths of norm > 5x matrix median
        v_keep_tr, v_excl_tr_meta = _compute_5x_union_mask(
            lambda k, d: raw[k][f"tr_{raw_pfx}_{d}"][mtr0].astype(np.float64), int(mtr0.sum())
        )
        v_keep_ev, v_excl_ev_meta = _compute_5x_union_mask(
            lambda k, d: raw[k][f"ev_{raw_pfx}_{d}"][mev0].astype(np.float64), int(mev0.sum())
        )
        row_excl_audit[var_name] = {"tr": v_excl_tr_meta, "ev": v_excl_ev_meta}
        # Map kept subset back to full-array boolean masks mtr, mev
        mtr = np.zeros_like(mtr0, dtype=bool)
        mtr[np.flatnonzero(mtr0)[v_keep_tr]] = True
        mev = np.zeros_like(mev0, dtype=bool)
        mev[np.flatnonzero(mev0)[v_keep_ev]] = True
        print(
            f"  [SPEC8B:{frame_name:14s} {var_name:7s}] rule36a 5x-excl: "
            f"tr={v_excl_tr_meta['n_rows_excluded_union']}/{v_excl_tr_meta['n_rows_before']} "
            f"ev={v_excl_ev_meta['n_rows_excluded_union']}/{v_excl_ev_meta['n_rows_before']}",
            flush=True,
        )

        w_tr = [w for w, ok in zip(tr_words_all, mtr) if ok]
        w_ev = [w for w, ok in zip(ev_words_all, mev) if ok]
        grps_v = [g for g, ok in zip(ev_w_grps_all, mev) if ok]
        doms_v = [d for d, ok in zip(ev_w_doms_all, mev) if ok]
        folds_v, uniq_v, gids_v = s8._make_sec41_2fold_groups(grps_v, doms_v)
        n_grp_v = len(uniq_v)
        w_stat_emb = {
            bk: (raw[bk]["tr_emb_w_last"][mtr].astype(np.float64), raw[bk]["ev_emb_w_last"][mev].astype(np.float64))
            for bk in s8.BLINDS
        }
        ev_cnts = np.array([full_tr_counts.get(w, 0) for w in w_ev], dtype=np.int64)
        s_masks = {
            "ge20_identity_controlled": ev_cnts >= s8.IDENTITY_CONTROLLED_MIN_COUNT,
            "freq_5_to_19": (ev_cnts >= s8.RARE_MIN_COUNT) & (ev_cnts < s8.IDENTITY_CONTROLLED_MIN_COUNT),
            "rare_lt5_no_identity_control": ev_cnts < s8.RARE_MIN_COUNT,
            "all_eval_tokens": np.ones(len(w_ev), dtype=bool),
        }
        s_counts = {
            sk: {
                "n_tokens": int(sm.sum()),
                "n_types": int(len(set(w for w, f in zip(w_ev, sm) if f))),
                "frac_of_variant_eval": round(float(sm.mean()), 5),
                "n_groups_present": int(len(set(gids_v[sm].tolist()))),
            }
            for sk, sm in s_masks.items()
        }
        v_node = {
            "n_train_words_subsample": int(mtr.sum()),
            "n_eval_words_subsample": int(mev.sum()),
            "n_groups": n_grp_v,
            "rule36a_row_exclusion": row_excl_audit[var_name],
            "by_stratum_counts": s_counts,
            "by_depth": {},
        }
        for dep in s8.DEPTHS:
            td = time.time()
            Xtr_raw = {k: raw[k][f"tr_{raw_pfx}_{dep}"][mtr].astype(np.float64) for k in s8.ALL_7}
            Xev_raw = {k: raw[k][f"ev_{raw_pfx}_{dep}"][mev].astype(np.float64) for k in s8.ALL_7}

            # Item 36b: Model-level sanity gate (26b) applies to what remains AFTER 36a!
            cell_san = {k: {"tr": _sanity_check_matrix(Xtr_raw[k], gate_top1=True), "ev": _sanity_check_matrix(Xev_raw[k], gate_top1=True)} for k in s8.ALL_7}
            sanity_audit[var_name][f"depth_{dep}"] = cell_san
            inv_m = {k for k in s8.ALL_7 if not (cell_san[k]["tr"]["passes_sanity_gate"] and cell_san[k]["ev"]["passes_sanity_gate"])}

            Xtr_rem, Xev_rem, own_mu = {}, {}, {}
            for k in s8.ALL_7:
                xr_t, xr_e, mu_e = s8._remove_full_train_word_type_means(
                    Xtr_raw[k], w_tr, Xev_raw[k], w_ev,
                    raw[k][f"tr_type_sums_{raw_pfx}_{dep}"], raw[k]["tr_type_counts"],
                    raw[k][f"tr_rare_sum_{raw_pfx}_{dep}"], int(raw[k]["tr_rare_count"][0]),
                    word_to_tid,
                )
                Xtr_rem[k], Xev_rem[k] = xr_t, xr_e
                if k in s8.BLINDS:
                    own_mu[k] = mu_e

            # Item 34: Inkling rule loop-exit visit (v17/v29/v41/v47) on this word variant & depth
            Xtr_ink_r_raw = raw["inkling2_mini"][f"tr_{raw_pfx}_rule_{dep}"][mtr].astype(np.float64)
            Xev_ink_r_raw = raw["inkling2_mini"][f"ev_{raw_pfx}_rule_{dep}"][mev].astype(np.float64)
            ztr_ir_raw, zev_ir_raw, _, _, _, _ = s8._pca_project_with_params(Xtr_ink_r_raw, Xev_ink_r_raw, d_out=s8.K_DIM)
            Xtr_ink_r_rem, Xev_ink_r_rem, _ = s8._remove_full_train_word_type_means(
                Xtr_ink_r_raw, w_tr, Xev_ink_r_raw, w_ev,
                raw["inkling2_mini"][f"tr_type_sums_{raw_pfx}_rule_{dep}"], raw["inkling2_mini"]["tr_type_counts"],
                raw["inkling2_mini"][f"tr_rare_sum_{raw_pfx}_rule_{dep}"], int(raw["inkling2_mini"]["tr_rare_count"][0]),
                word_to_tid,
            )
            ztr_ir_rem, zev_ir_rem, _, _, _, _ = s8._pca_project_with_params(Xtr_ink_r_rem, Xev_ink_r_rem, d_out=s8.K_DIM)
            del Xtr_ink_r_raw, Xev_ink_r_raw, Xtr_ink_r_rem, Xev_ink_r_rem

            rlbl = f"C5_inkling_rule_v{INKLING_RULE_BY_DEPTH[dep]}"
            raw_bs, own_raw, stat_raw = _eval_block(
                Xtr_raw, Xev_raw, "raw", var_name, dep,
                folds_v, grps_v, gids_v, n_grp_v, s_masks, s_counts, STRATA_ORDER,
                own_mu, w_stat_emb, False, inv_m,
                rule_ink_pair=(ztr_ir_raw, zev_ir_raw), rule_ink_label=rlbl,
            )
            del Xtr_raw, Xev_raw, ztr_ir_raw, zev_ir_raw
            gc.collect()
            rem_bs, own_rem, stat_rem = _eval_block(
                Xtr_rem, Xev_rem, "rem", var_name, dep,
                folds_v, grps_v, gids_v, n_grp_v, s_masks, s_counts, STRATA_ORDER,
                own_mu, w_stat_emb, True, inv_m,
                rule_ink_pair=(ztr_ir_rem, zev_ir_rem), rule_ink_label=rlbl,
            )
            del Xtr_rem, Xev_rem, own_mu, ztr_ir_rem, zev_ir_rem
            gc.collect()

            g_rr = s8._classify_reading_4way(
                rem_bs["ge20_identity_controlled"]["ridge"]["verdicts"],
                raw_bs["ge20_identity_controlled"]["ridge"]["verdicts"],
            )
            g_rp = s8._classify_reading_4way(
                rem_bs["ge20_identity_controlled"]["procrustes"]["verdicts"],
                raw_bs["ge20_identity_controlled"]["procrustes"]["verdicts"],
            )
            v_node["by_depth"][f"depth_{dep}"] = {
                "sanity_gate_invalid_models": sorted(inv_m),
                "i_raw_by_stratum": raw_bs,
                "ii_word_type_mean_removed_by_stratum": rem_bs,
                "ge20_reading_4way_ridge": g_rr,
                "ge20_reading_4way_procrustes": g_rp,
            }
            c5_r = rem_bs["ge20_identity_controlled"]["ridge"]["by_source"]["C5"]
            c5_p = rem_bs["ge20_identity_controlled"]["procrustes"]["by_source"]["C5"]
            d_r = rem_bs["ge20_identity_controlled"]["ridge"]["C5_minus_best_single"]
            print(
                f"  [SPEC8B:{frame_name:14s} {var_name:7s} d={dep:2d}%] ({time.time()-td:.1f}s) inv={sorted(inv_m)} "
                f"Rd(phi4={c5_r['phi4_mini']['r2_frob']:.4f} olmo={c5_r['olmo3_7b']['r2_frob']:.4f} dB={d_r['delta_r2_frob']:+.4f}) "
                f"Pr(phi4={c5_p['phi4_mini']['r2_frob']:.4f} olmo={c5_p['olmo3_7b']['r2_frob']:.4f}) "
                f"A={g_rr['verdict_A_agreement_holds']} B={g_rr['verdict_B_blend_advantage_holds']} ({g_rr['reading']})",
                flush=True,
            )
            gc.collect()
        by_variant[var_name] = v_node

    # Headline summary with per-target (phi4_mini, olmo3_7b) + mean, Ridge & Procrustes (Item 26e)
    w30 = by_variant["W_last"]["by_depth"]["depth_30"]
    rem_ge20 = w30["ii_word_type_mean_removed_by_stratum"]["ge20_identity_controlled"]
    raw_ge20 = w30["i_raw_by_stratum"]["ge20_identity_controlled"]

    def _per_target_block(ge20_node, mp):
        v = ge20_node[mp]["verdicts"]
        return {
            "best_single_teacher": v["best_single_teacher"],
            "C5_by_target": v["models_r2_frob"]["C5"],
            "best_single_by_target": v["models_r2_frob"]["best_single"],
            "static_embedding_by_target": v["baselines_r2_frob"]["static_embedding"],
            "own_type_mean_by_target": v["baselines_r2_frob"]["own_type_mean"],
            "all_shuffled_null_by_target": v["baselines_r2_frob"]["C5_all_shuffled_null"],
            "verdict_A_holds": v["verdict_A_agreement"]["holds"],
            "verdict_B_holds": v["verdict_B_blend_advantage"]["holds"],
            "C5_minus_best_single": v["verdict_B_blend_advantage"]["C5_minus_best_single"],
            "olmo3_7b_alone_verdicts": _target_only_verdicts(v, "olmo3_7b"),
        }

    return {
        "frame_name": frame_name,
        "first_token_logged_by_model": first_tok_logged,
        "item36_label": "set from the norm audit only; no agreement score informed it",
        "rule36a_row_exclusion_audit": row_excl_audit,
        "sanity_gate_thresholds": {
            "max_over_median_le": SANITY_MAX_OVER_MED,
            "top1_pc_var_share_le_word_variants": SANITY_MAX_TOP1_VAR,
            "punct_top1_gating": PUNCT_TOP1_GATING,
        },
        "sanity_gate_all_passed_after_rule36a": all(
            c["tr"]["passes_sanity_gate"] and c["ev"]["passes_sanity_gate"]
            for vkey in ("PUNCT_rule36a", "W_last", "W_mean", "CONTENT")
            for dep_d in sanity_audit[vkey].values()
            for c in dep_d.values()
        ),
        "sanity_audit": sanity_audit,
        "PUNCT_30_vs_Table1_as_published": table1_cmp,
        "PUNCT_30_Table1_rule36a_shift": {
            "max_abs_shift": round(max_abs_36a_shift, 5),
            "all_cells_within_0005": table1_all_shifts_le_0005,
            "by_cell": table1_rule36a_shift,
        },
        "PUNCT_30_Table1_C5_as_published_no_row_excl": {
            "i_raw": pt1_pub_raw["all_punct_tokens"],
            "ii_punct_type_mean_removed": pt1_pub_rem["all_punct_tokens"],
            "reading_4way_ridge": s8._classify_reading_4way(
                pt1_pub_rem["all_punct_tokens"]["ridge"]["verdicts"], pt1_pub_raw["all_punct_tokens"]["ridge"]["verdicts"]
            ),
            "reading_4way_procrustes": s8._classify_reading_4way(
                pt1_pub_rem["all_punct_tokens"]["procrustes"]["verdicts"], pt1_pub_raw["all_punct_tokens"]["procrustes"]["verdicts"]
            ),
        },
        "PUNCT_30_Table1_C5_with_rule36a": {
            "i_raw": pt1_36a_raw["all_punct_tokens"],
            "ii_punct_type_mean_removed": pt1_36a_rem["all_punct_tokens"],
            "reading_4way_ridge": s8._classify_reading_4way(
                pt1_36a_rem["all_punct_tokens"]["ridge"]["verdicts"], pt1_36a_raw["all_punct_tokens"]["ridge"]["verdicts"]
            ),
            "reading_4way_procrustes": s8._classify_reading_4way(
                pt1_36a_rem["all_punct_tokens"]["procrustes"]["verdicts"], pt1_36a_raw["all_punct_tokens"]["procrustes"]["verdicts"]
            ),
            "olmo3_7b_alone_ridge_rem": _target_only_verdicts(pt1_36a_rem["all_punct_tokens"]["ridge"]["verdicts"], "olmo3_7b"),
            "olmo3_7b_alone_procrustes_rem": _target_only_verdicts(pt1_36a_rem["all_punct_tokens"]["procrustes"]["verdicts"], "olmo3_7b"),
        },
        "PUNCT_depth_matched_by_depth_rule36a": punct_by_depth,
        "W_last_30_ge20_headline_per_target": {
            "n_tokens": rem_ge20["n_tokens"],
            "n_types": rem_ge20["n_types"],
            "ridge_rem": _per_target_block(rem_ge20, "ridge"),
            "ridge_raw": _per_target_block(raw_ge20, "ridge"),
            "procrustes_rem": _per_target_block(rem_ge20, "procrustes"),
            "procrustes_raw": _per_target_block(raw_ge20, "procrustes"),
            "reading_4way_ridge": w30["ge20_reading_4way_ridge"],
            "reading_4way_procrustes": w30["ge20_reading_4way_procrustes"],
        },
        "by_variant": by_variant,
        "elapsed_sec": round(time.time() - t0, 1),
    }


def score_spec8b_cpu(cache_dir: Path, out_json: Path):
    t0 = time.time()
    meta_all = json.loads((cache_dir / "spec8b_manifest_meta.json").read_text())
    tr_rows = [json.loads(l) for l in open(s8.PLATO_DIR / "passages.jsonl") if l.strip()]
    ev_rows = [json.loads(l) for l in open(s8.PLATO_DIR / "eval_passages.jsonl") if l.strip()]
    tr_man, ev_man, full_tr_counts, _fv, word_to_tid, _ = _build_clean_excl_tok0_manifests(tr_rows, ev_rows)

    prim = _score_one_frame("as_run_excl_tok0", cache_dir, tr_man, ev_man, full_tr_counts, word_to_tid, meta_all, assert_table1_parity=True)
    bos = _score_one_frame("bos_prepended", cache_dir, tr_man, ev_man, full_tr_counts, word_to_tid, meta_all, assert_table1_parity=False)

    # Items 26d & 36c: Check BOTH (1) Primary vs BOS agreement on Verdict A & B at W_last 30% (>=20 rem)
    # AND (2) every Table 1 PUNCT cell shifts by <= 0.005 under rule 36a!
    p_rd = prim["W_last_30_ge20_headline_per_target"]["reading_4way_ridge"]
    b_rd = bos["W_last_30_ge20_headline_per_target"]["reading_4way_ridge"]
    p_pr = prim["W_last_30_ge20_headline_per_target"]["reading_4way_procrustes"]
    b_pr = bos["W_last_30_ge20_headline_per_target"]["reading_4way_procrustes"]

    agree_ridge_A = (p_rd["verdict_A_agreement_holds"] == b_rd["verdict_A_agreement_holds"])
    agree_ridge_B = (p_rd["verdict_B_blend_advantage_holds"] == b_rd["verdict_B_blend_advantage_holds"])
    agree_proc_A = (p_pr["verdict_A_agreement_holds"] == b_pr["verdict_A_agreement_holds"])
    agree_proc_B = (p_pr["verdict_B_blend_advantage_holds"] == b_pr["verdict_B_blend_advantage_holds"])
    t1_shift_ok = bool(prim["PUNCT_30_Table1_rule36a_shift"]["all_cells_within_0005"])
    c3_allowed = bool(agree_ridge_A and agree_ridge_B and t1_shift_ok)
    if not t1_shift_ok:
        c3_action = "HOLD_C3_PUNCT_RULE36A_SHIFT_GT_0005_TO_HARD_STOP_AGENDA"
    elif not (agree_ridge_A and agree_ridge_B):
        c3_action = "HOLD_C3_FRAME_DISAGREEMENT_TO_HARD_STOP_AGENDA"
    else:
        c3_action = "READY_TO_APPLY_C3_ON_PRIMARY_FRAME_WITH_RULE36A"

    # Item 36e: Report whether phi4_mini PUNCT high-norm (>5x) rows persist in bos_prepended frame
    phi_p_prim_tr = prim["rule36a_row_exclusion_audit"]["PUNCT"]["tr"]["n_gt5x_by_model_depth"]["phi4_mini"]
    phi_p_prim_ev = prim["rule36a_row_exclusion_audit"]["PUNCT"]["ev"]["n_gt5x_by_model_depth"]["phi4_mini"]
    phi_p_bos_tr = bos["rule36a_row_exclusion_audit"]["PUNCT"]["tr"]["n_gt5x_by_model_depth"]["phi4_mini"]
    phi_p_bos_ev = bos["rule36a_row_exclusion_audit"]["PUNCT"]["ev"]["n_gt5x_by_model_depth"]["phi4_mini"]
    bos_persists = any(v > 0 for v in phi_p_bos_tr.values()) or any(v > 0 for v in phi_p_bos_ev.values())

    report = {
        "status": "EXPLORATORY_UNREGISTERED",
        "exploratory_only": True,
        "test": "SPEC8B_CLEAN_SEC41_WORD_POSITIONS_REANALYSIS",
        "registration_label": "registered after Spec 8 as-run numbers were seen; the exclusion rule is mechanical, not outcome-based",
        "item36_rule_label": "set from the norm audit only; no agreement score informed it",
        "item40_bos_configurations_side_by_side": {
            "item40a_methods_note_26f_verbatim": (
                "The published Sec. 4.1 extraction ran gemma4_e4b, llama31_8b, and mistral7b with BOS, "
                "phi4_mini and olmo3_7b (both held-out targets) without it, and qwen35_9b and inkling2_mini define none."
            ),
            "item40b_clause_end_bos_sensitivity": (
                "Spec 8 as-run differs from the published Sec. 4.1 extraction for gemma4_e4b and llama31_8b "
                "(BOS not prepended), yet Table 1 parity passed 12/12 within 0.00002-0.00139: BOS on or off for "
                "those two teachers moves no Table 1 cell by more than 0.0014 at clause-end (PUNCT) positions."
            ),
            "configurations": {
                "published_sec41": {
                    "n_with_bos": 3,
                    "models_with_bos": ["gemma4_e4b", "llama31_8b", "mistral7b"],
                    "models_bos_defined_not_prepended": ["phi4_mini", "olmo3_7b"],
                    "models_no_bos_defined": ["qwen35_9b", "inkling2_mini"],
                    "targets_have_bos": False,
                    "cells_present": [
                        "Published Table 1 (PUNCT 30%, 12 cells: {C5, C4, mistral7b, qwen35_9b, llama31_8b, gemma4_e4b} x {phi4_mini, olmo3_7b}; Inkling at final visit / GGUF)",
                        "Published Sec. 4.1 depth sweeps (PUNCT only; no word-position cells)",
                    ],
                },
                "spec8b_as_run_primary": {
                    "n_with_bos": 1,
                    "models_with_bos": ["mistral7b"],
                    "models_bos_defined_not_prepended": ["gemma4_e4b", "llama31_8b", "phi4_mini", "olmo3_7b"],
                    "models_no_bos_defined": ["qwen35_9b", "inkling2_mini"],
                    "targets_have_bos": False,
                    "cells_present": [
                        "PUNCT 30% Table 1 as-published (no row exclusion, 12-cell parity check vs. published)",
                        "PUNCT 30% Table 1 + depth-matched 30/50/70/85% with rule 36a (5x-median union exclusion)",
                        "W_last, W_mean, CONTENT at 30/50/70/85% x 4 frequency strata (excl. tok0 + rule 36a), Ridge & Procrustes, both targets + mean + olmo3_7b alone + Inkling rule-visit sensitivity",
                    ],
                },
                "spec8b_bos_prepended": {
                    "n_with_bos": 5,
                    "models_with_bos": ["gemma4_e4b", "llama31_8b", "mistral7b", "phi4_mini", "olmo3_7b"],
                    "models_bos_defined_not_prepended": [],
                    "models_no_bos_defined": ["qwen35_9b", "inkling2_mini"],
                    "targets_have_bos": True,
                    "first_config_with_bos_on_both_targets": True,
                    "cells_present": [
                        "PUNCT 30% Table 1 sensitivity (as-published & rule 36a) + depth-matched 30/50/70/85% with rule 36a (incl. Item 36e phi4_mini >5x persistence check)",
                        "W_last, W_mean, CONTENT at 30/50/70/85% x 4 frequency strata (excl. tok0 + rule 36a), Ridge & Procrustes, both targets + mean + olmo3_7b alone + Inkling rule-visit sensitivity",
                    ],
                },
            },
        },
        "inkling_visit_by_depth": INKLING_VISIT_HEADER,
        "manifest_meta": meta_all,
        "item36e_phi4_punct_high_norm_persistence_with_bos": {
            "primary_as_run_phi4_punct_gt5x_tr": phi_p_prim_tr,
            "primary_as_run_phi4_punct_gt5x_ev": phi_p_prim_ev,
            "bos_prepended_phi4_punct_gt5x_tr": phi_p_bos_tr,
            "bos_prepended_phi4_punct_gt5x_ev": phi_p_bos_ev,
            "phi4_punct_high_norm_rows_persist_with_bos": bool(bos_persists),
        },
        "item36d_olmo3_7b_alone_summary": {
            "primary_W_last_30_ge20_ridge_rem": prim["W_last_30_ge20_headline_per_target"]["ridge_rem"]["olmo3_7b_alone_verdicts"],
            "primary_W_last_30_ge20_procrustes_rem": prim["W_last_30_ge20_headline_per_target"]["procrustes_rem"]["olmo3_7b_alone_verdicts"],
            "bos_W_last_30_ge20_ridge_rem": bos["W_last_30_ge20_headline_per_target"]["ridge_rem"]["olmo3_7b_alone_verdicts"],
            "bos_W_last_30_ge20_procrustes_rem": bos["W_last_30_ge20_headline_per_target"]["procrustes_rem"]["olmo3_7b_alone_verdicts"],
            "primary_PUNCT_30_Table1_rule36a_ridge_rem": prim["PUNCT_30_Table1_C5_with_rule36a"]["olmo3_7b_alone_ridge_rem"],
            "primary_PUNCT_30_Table1_rule36a_procrustes_rem": prim["PUNCT_30_Table1_C5_with_rule36a"]["olmo3_7b_alone_procrustes_rem"],
        },
        "paper_rule_C3_gate": {
            "primary_ridge_verdict_A": p_rd["verdict_A_agreement_holds"],
            "primary_ridge_verdict_B": p_rd["verdict_B_blend_advantage_holds"],
            "primary_ridge_reading": p_rd["reading"],
            "bos_ridge_verdict_A": b_rd["verdict_A_agreement_holds"],
            "bos_ridge_verdict_B": b_rd["verdict_B_blend_advantage_holds"],
            "bos_ridge_reading": b_rd["reading"],
            "primary_procrustes_verdict_A": p_pr["verdict_A_agreement_holds"],
            "primary_procrustes_verdict_B": p_pr["verdict_B_blend_advantage_holds"],
            "bos_procrustes_verdict_A": b_pr["verdict_A_agreement_holds"],
            "bos_procrustes_verdict_B": b_pr["verdict_B_blend_advantage_holds"],
            "frames_agree_on_ridge_A_and_B": bool(agree_ridge_A and agree_ridge_B),
            "frames_agree_on_procrustes_A_and_B": bool(agree_proc_A and agree_proc_B),
            "punct_table1_rule36a_max_abs_shift": prim["PUNCT_30_Table1_rule36a_shift"]["max_abs_shift"],
            "punct_table1_all_shifts_le_0005": t1_shift_ok,
            "c3_allowed": c3_allowed,
            "c3_action": c3_action,
        },
        "primary_frame_as_run_excl_tok0": prim,
        "robustness_frame_bos_prepended": bos,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report, indent=2))
    print(
        f"\n[SPEC8B DONE] primary={p_rd['reading']} (A={p_rd['verdict_A_agreement_holds']}, B={p_rd['verdict_B_blend_advantage_holds']}) "
        f"| bos={b_rd['reading']} (A={b_rd['verdict_A_agreement_holds']}, B={b_rd['verdict_B_blend_advantage_holds']}) "
        f"| C3={report['paper_rule_C3_gate']['c3_action']} | saved -> {out_json} in {report['elapsed_sec']}s",
        flush=True,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=("extract", "score"), required=True)
    ap.add_argument("--cache-dir", type=Path, default=SYS_ROOT / "exp_spec8b_clean_word_positions_cache")
    ap.add_argument("--models", nargs="*", default=None)
    ap.add_argument("--out-json", type=Path, default=JPL_V4 / "exploratory_spec8b_clean_word_positions_report.json")
    args = ap.parse_args()
    if args.phase == "extract":
        extract_spec8b_mlx(args.cache_dir, models_subset=args.models)
    else:
        score_spec8b_cpu(args.cache_dir, args.out_json)


if __name__ == "__main__":
    main()
