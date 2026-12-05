"""Exploratory Spec 8 — Section 4.1 Re-Analysis at Word Positions (MLX Extract + CPU Scoring).

STATUS: EXPLORATORY_UNREGISTERED (Part C2 dated pre-run registration committed BEFORE Spec 4c or ANY
word-position agreement number has been produced or inspected!).

Protocol (Part C2):
  - Data: exact Sec. 4.1 manifest (`bench/archetypes/fluent/plato/passages.jsonl`, 3,598 passages) and its
    1,000 evaluation passages (`eval_passages.jsonl`).
  - Line-up: exact Sec. 4.1 seven-family line-up — 5 consensus (`gemma4_e4b`, `qwen35_9b`, `llama31_8b`,
    `mistral7b`, `inkling2_mini`) and 2 held-out target families (`phi4_mini`, `olmo3_7b`) — at `30%` depth
    (PRIMARY) and `50 / 70 / 85%` (secondary; MLX `Inkling-2-Mini-4bit` layer-call hooks expose all 4 depths).
  - Exact same `Random(2288)` domain-stratified, group-aware 2-fold CV split, `k = 256` train-only PCA,
    10-iter GPA (`C4` & `C5`), Procrustes (rotation-only + per-axis-scale) & Ridge maps, all-shuffled nulls,
    and paired group-bootstrap CIs as Table 1 (`audit233_mac.json`).
  - Four read-position variants (identical seeded word-position character-span subsample across all 7 models,
    `seed = 202608`, up to 16 word positions/passage, manifest SHA-256 committed):
      1. `W_last`  (PRIMARY): last sub-token of every word (exact Spec 4 word-end definition: regex
         `[A-Za-z0-9]+(?:['’\\-][A-Za-z0-9]+)*` mapped via `offset_mapping` to the last token whose character
         span overlaps the word's last character).
      2. `W_mean`: mean hidden state over all sub-tokens overlapping a word's character span.
      3. `CONTENT`: `W_last` restricted to content words only (excluding locked 127-word `CONTENT_STOPWORDS`).
      4. `PUNCT`: exact original clause-end read positions (`r["segs"]` ends via `boundary_token_indices`, reference).
  - PARITY-FIRST GATE (MANDATORY): `PUNCT` at 30% depth MUST reproduce published Table 1 values within stated
    tolerance (`|diff| <= 0.015` for `C5` [4-bit MLX vs GGUF `inkling2_mini`]; `<= 0.008` for `C4` & single MLX
    teachers) BEFORE any word-position variant is scored!
  - LEXICAL-IDENTITY CONTROL (REQUIRED at every word-position variant `W_last`, `W_mean`, `CONTENT`):
      (i)   Raw states;
      (ii)  States with per-model word-type mean removed (lowercased word string; means fitted STRICTLY on
            training passages only; rare types occurring `< 5` times in training pooled into `<RARE_WORD_TYPE>`);
      (iii) Two baselines predicting each held-out target model:
              (a) the held-out model's own train-fitted word-type means (`<RARE_WORD_TYPE>` fallback), and
              (b) a frozen static-embedding map (the model's input token-embedding lookup for each word, mapped
                  via identical 2-fold Ridge & Procrustes).
      Reports all three AND the exact share of raw agreement surviving (ii).
  - ONE LOCKED PRIMARY ENDPOINT (amended pre-run 2026-11-29T13:17-08:00 to full-train word-type means & ge20):
      `C5` consensus -> held-out families (`phi4_mini`, `olmo3_7b`), `R2_frob` at `30%` depth, `W_last` AFTER
      full-train word-type-mean removal, restricted strictly to identity-controlled eval tokens (`>= 20` full-train
      occurrences), against the all-shuffled null AND against the best single teacher, with paired
      group-bootstrap 95% CIs. Everything else secondary.
  - DATED AMENDMENT BEFORE `--phase score` (2026-11-29T13:58-08:00 — written AFTER Spec 4c results were seen;
    ZERO Spec 8 numbers exist; locked primary endpoint UNCHANGED):
      Two verdicts reported separately on `ge20_identity_controlled` tokens AND on `PUNCT` (clause ends):
        (A) agreement: `C5` consensus, and the best single teacher, EACH against the all-shuffled null AND
            against the frozen static-embedding baseline AND against the own-type-mean baseline (10k paired
            group-bootstrap 95% CIs, reported in both raw and type-mean-removed spaces);
        (B) blend advantage: `C5` consensus minus best single teacher (10k paired group-bootstrap 95% CI).
      Four pre-stated readings:
        (a) A holds and B holds: consensus claim holds at word positions (agreement + blend advantage).
        (d) A holds and B does not: "models agree at word positions; blending adds nothing over the best single model there".
        (b) Raw agreement present, A fails after type-mean removal: word-position agreement is lexical identity and reported as such.
        (c) Neither: claim is limited to clause-end punctuation.
      Paper rule (C3) applies (A) and (B) separately once Spec 8 commits.
  - Queue (Part C5):
      * `--phase extract` on Mac MLX directly AFTER Spec 4 finishes.
      * `--phase score` on CPU after Spec 5a -> Spec 7 -> Spec 8 (once states exist) -> Spec 6.
"""
import argparse
from collections import Counter, defaultdict
import gc
import hashlib
import json
import os
from pathlib import Path
import random
import re
import sys
import time
import zlib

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

for p in (str(SCRIPT_DIR), str(FLUENT_DIR), str(E258_DIR), str(E264_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

DEPTHS = (30, 50, 70, 85)
DEPTH_FRACS = {30: 0.30, 50: 0.50, 70: 0.70, 85: 0.85}
TEACHERS_4 = ("gemma4_e4b", "qwen35_9b", "llama31_8b", "mistral7b")
TEACHERS_5 = TEACHERS_4 + ("inkling2_mini",)
BLINDS = ("phi4_mini", "olmo3_7b")
ALL_7 = TEACHERS_5 + BLINDS
K_DIM = 256
MAX_WORDS_PER_PASSAGE = 16
RARE_MIN_COUNT = 5
IDENTITY_CONTROLLED_MIN_COUNT = 20
WORD_RE = re.compile(r"[A-Za-z0-9]+(?:['\u2019\-][A-Za-z0-9]+)*")
ALPHAS = [0.1, 1.0, 10.0, 100.0, 1000.0, 10000.0]

# Exact locked 127-word stopword list matching Spec 4 / prereg_missing_part.md
CONTENT_STOPWORDS = frozenset({
    "a", "about", "above", "after", "again", "against", "all", "am", "an", "and", "any", "are", "as", "at",
    "be", "because", "been", "before", "being", "below", "between", "both", "but", "by", "can", "could",
    "did", "do", "does", "doing", "down", "during", "each", "few", "for", "from", "further", "had", "has",
    "have", "having", "he", "her", "here", "hers", "herself", "him", "himself", "his", "how", "i", "if",
    "in", "into", "is", "it", "its", "itself", "just", "me", "more", "most", "my", "myself", "no", "nor",
    "not", "now", "of", "off", "on", "once", "only", "or", "other", "our", "ours", "ourselves", "out",
    "over", "own", "same", "she", "should", "so", "some", "such", "than", "that", "the", "their", "theirs",
    "them", "themselves", "then", "there", "these", "they", "this", "those", "through", "to", "too",
    "under", "until", "up", "very", "was", "we", "were", "what", "when", "where", "which", "while", "who",
    "whom", "why", "will", "with", "would", "you", "your", "yours", "yourself", "yourselves",
})

MODEL_SPECS_SEC41 = {
    "gemma4_e4b": os.environ.get("GEMMA4_E4B_MLX", "mlx-community/gemma-4-E4B-it-bf16"),
    "qwen35_9b": os.environ.get(
        "QWEN35_9B_MLX",
        str(Path.home() / ".lmstudio/models/lmstudio-community/Qwen3.5-9B-MLX-8bit")
        if (Path.home() / ".lmstudio/models/lmstudio-community/Qwen3.5-9B-MLX-8bit").exists()
        else "lmstudio-community/Qwen3.5-9B-MLX-8bit",
    ),
    "llama31_8b": os.environ.get("LLAMA31_MLX", "mlx-community/Meta-Llama-3.1-8B-Instruct-4bit"),
    "mistral7b": os.environ.get("MISTRAL7B_MLX", "mlx-community/Mistral-7B-Instruct-v0.3-4bit"),
    "inkling2_mini": os.environ.get("INKLING2_MLX", "mlx-community/Inkling-2-Mini-4bit"),
    "phi4_mini": os.environ.get("PHI4_MLX", "mlx-community/Phi-4-mini-instruct-4bit"),
    "olmo3_7b": os.environ.get("OLMO3_MLX", "mlx-community/Olmo-3-7B-Instruct-4bit"),
}

# Published Table 1 (`bench/archetypes/fluent/plato/audit233_mac.json`) exact R2_frob (rotation-only Procrustes) at 30% PUNCT
TABLE1_REF_R2_FROB_30 = {
    "C5": {"phi4_mini": 0.4913, "olmo3_7b": 0.5061},
    "C4": {"phi4_mini": 0.4777, "olmo3_7b": 0.5086},
    "mistral7b": {"phi4_mini": 0.3786, "olmo3_7b": 0.4025},
    "qwen35_9b": {"phi4_mini": 0.3677, "olmo3_7b": 0.3832},
    "llama31_8b": {"phi4_mini": 0.3474, "olmo3_7b": 0.3681},
    "gemma4_e4b": {"phi4_mini": 0.1796, "olmo3_7b": 0.2248},
}


def build_deterministic_word_manifest(rows: list, split_name: str, max_words: int = MAX_WORDS_PER_PASSAGE, seed: int = 202608):
    """Build identical deterministic seeded subsample of word character spans across all 7 models."""
    rng = random.Random(seed + (0 if split_name == "train" else 1))
    manifest = []
    sha_lines = []
    for i, r in enumerate(rows):
        txt = "".join(r["segs"])
        spans = [(m.start(), m.end(), m.group(0).lower()) for m in WORD_RE.finditer(txt)]
        if len(spans) > max_words:
            # Uniformly stratified deterministic sample preserving order across passage
            chosen_idx = sorted(rng.sample(range(len(spans)), max_words))
            spans = [spans[j] for j in chosen_idx]
        pid = str(r.get("id", f"{split_name}_{i}"))
        is_content = [w not in CONTENT_STOPWORDS for _, _, w in spans]
        manifest.append({
            "idx": i,
            "id": pid,
            "domain": str(r.get("domain", "")),
            "group_id": str(r.get("group_id", pid)),
            "role": str(r.get("role", "")),
            "text": txt,
            "segs": r["segs"],
            "word_spans": spans,
            "word_is_content": is_content,
        })
        sha_lines.append(f"{pid}:" + ",".join(f"{a}-{b}" for a, b, _ in spans))
    manifest_sha = hashlib.sha256("\n".join(sha_lines).encode("utf-8")).hexdigest()
    return manifest, manifest_sha


def build_full_train_type_vocab(tr_rows: list, min_count: int = RARE_MIN_COUNT):
    """Item 1b (pre-run amendment): Pre-count ALL word positions across ALL 3,598 training passages from text."""
    counts = Counter()
    total_words = 0
    for r in tr_rows:
        txt = "".join(r["segs"])
        for m in WORD_RE.finditer(txt):
            counts[m.group(0).lower()] += 1
            total_words += 1
    freq_vocab = sorted(w for w, c in counts.items() if c >= min_count)
    word_to_tid = {w: i for i, w in enumerate(freq_vocab)}
    vocab_sha = hashlib.sha256("\n".join(f"{w}:{counts[w]}" for w in freq_vocab).encode("utf-8")).hexdigest()
    meta = {
        "n_full_train_words": int(total_words),
        "n_distinct_full_train_types": int(len(counts)),
        "min_count_for_type_table": int(min_count),
        "identity_controlled_min_count": int(IDENTITY_CONTROLLED_MIN_COUNT),
        "n_types_ge5": int(len(freq_vocab)),
        "n_types_ge20": int(sum(1 for c in counts.values() if c >= IDENTITY_CONTROLLED_MIN_COUNT)),
        "n_types_5_to_19": int(sum(1 for c in counts.values() if min_count <= c < IDENTITY_CONTROLLED_MIN_COUNT)),
        "freq_vocab_sha256": vocab_sha,
    }
    return counts, freq_vocab, word_to_tid, meta


def _map_spans_with_offs(offs: list, spans: list):
    """Fast O(N+M) mapping of sorted character spans `(a, b, word)` to token indices using HF `offset_mapping`."""
    n_tok = len(offs)
    w_last_idxs, w_span_toks, w_ok = [], [], []
    ptr = 0
    for a, b, _w in spans:
        while ptr < n_tok and (offs[ptr][1] <= offs[ptr][0] or offs[ptr][1] <= a):
            ptr += 1
        j = ptr
        matched = []
        while j < n_tok:
            ta, tb = offs[j]
            if tb > ta:
                if ta >= b:
                    break
                if tb > a:
                    matched.append(j)
            j += 1
        if matched:
            w_last_idxs.append(matched[-1])
            w_span_toks.append(matched)
            w_ok.append(True)
        else:
            w_last_idxs.append(-1)
            w_span_toks.append([])
            w_ok.append(False)
    return w_last_idxs, w_span_toks, w_ok


def _map_word_spans_to_tokens(tok, text: str, spans: list, max_len: int = 512):
    """Map character spans `(a, b, word)` to `(last_tok_idx, tok_idx_list)` using HF `offset_mapping`."""
    enc = tok(text, add_special_tokens=True, return_offsets_mapping=True, truncation=True, max_length=max_len)
    ids = list(enc["input_ids"])
    offs = enc["offset_mapping"]
    w_last_idxs, w_span_toks, w_ok = _map_spans_with_offs(offs, spans)
    return ids, offs, w_last_idxs, w_span_toks, w_ok


def _find_embed_tokens(model):
    """Locate the input token-embedding module on standard & multimodal MLX models (supports QuantizedEmbedding)."""
    candidates = [
        getattr(getattr(getattr(model, "model", None), "language_model", None), "embed_tokens", None),
        getattr(getattr(getattr(getattr(model, "model", None), "language_model", None), "model", None), "embed_tokens", None),
        getattr(getattr(model, "language_model", None), "embed_tokens", None),
        getattr(getattr(getattr(model, "language_model", None), "model", None), "embed_tokens", None),
        getattr(getattr(model, "model", None), "embed_tokens", None),
        getattr(model, "embed_tokens", None),
    ]
    for c in candidates:
        if c is not None and callable(c):
            return c
    if hasattr(model, "named_modules"):
        for name, mod in model.named_modules():
            if name.endswith("embed_tokens") and callable(mod):
                return mod
    return None


def extract_all_models_mlx(cache_dir: Path, models_subset: list = None):
    """Mac MLX extraction for Spec 8 (runs directly AFTER Spec 4 finishes)."""
    import mlx.core as mx
    from mlx_lm import load as mlx_load
    from transformers import AutoTokenizer
    import extract_and_align_code_lattice as cl
    import plato_data as PD

    t0 = time.time()
    cache_dir.mkdir(parents=True, exist_ok=True)
    tr_rows = [json.loads(l) for l in open(PLATO_DIR / "passages.jsonl") if l.strip()]
    ev_rows = [json.loads(l) for l in open(PLATO_DIR / "eval_passages.jsonl") if l.strip()]
    tr_man, tr_sha = build_deterministic_word_manifest(tr_rows, "train")
    ev_man, ev_sha = build_deterministic_word_manifest(ev_rows, "eval")
    _full_tr_counts, freq_vocab, word_to_tid, vocab_meta = build_full_train_type_vocab(tr_rows, min_count=RARE_MIN_COUNT)
    n_freq = len(freq_vocab)
    (cache_dir / "spec8_manifest_meta.json").write_text(json.dumps({
        "n_train_passages": len(tr_man),
        "n_eval_passages": len(ev_man),
        "max_words_per_passage": MAX_WORDS_PER_PASSAGE,
        "seed": 202608,
        "train_manifest_sha256": tr_sha,
        "eval_manifest_sha256": ev_sha,
        "full_train_type_vocab": vocab_meta,
    }, indent=2))
    print(
        f"[SPEC8:EXTRACT] Manifest SHA-256 tr={tr_sha[:16]} ev={ev_sha[:16]} | "
        f"full-train words={vocab_meta['n_full_train_words']} types>=5={n_freq} types>=20={vocab_meta['n_types_ge20']}",
        flush=True,
    )

    run_models = models_subset if models_subset else list(ALL_7)
    for mkey in run_models:
        out_p = cache_dir / f"spec8_raw_{mkey}.npz"
        if out_p.exists():
            print(f"[SPEC8:EXTRACT] Skipping {mkey} (cached: {out_p})", flush=True)
            continue
        mpath = MODEL_SPECS_SEC41[mkey]
        print(f"\n[SPEC8:EXTRACT] Loading {mkey} ({mpath})...", flush=True)
        model, mlx_tok = mlx_load(mpath)
        hf_tok = AutoTokenizer.from_pretrained(mpath)
        layers = cl._find_layers(model)
        n_layers = len(layers)
        layer_ids = {id(blk) for blk in layers}
        n_visits = 48 if mkey == "inkling2_mini" else n_layers
        d_to_v = {d: max(1, min(n_visits - 2, int(round(DEPTH_FRACS[d] * (n_visits - 1))))) for d in DEPTHS}
        # Capture final logical visit on inkling2_mini too for exact Table 1 C5 PUNCT parity check!
        want_final_punct = (mkey == "inkling2_mini")
        v_to_keys = defaultdict(list)
        for d, v in d_to_v.items():
            v_to_keys[v].append(d)
        if want_final_punct:
            v_to_keys[n_visits - 1].append("final")

        emb_layer = _find_embed_tokens(model)
        assert emb_layer is not None, f"Could not locate embed_tokens on {mkey}"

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
                            hits = v_to_keys.get(vi)
                            if hits:
                                h = out[0] if isinstance(out, tuple) else out
                                for hk in hits:
                                    rec_buf[hk] = h[0]
                        return out
                    return hooked

                cls.__call__ = make_hook(orig)

        def _fwd_capture(tok_ids: list, check_visits: bool = False):
            rec_buf.clear()
            visit_ctr[0] = 0
            _ = model(mx.array([tok_ids], dtype=mx.int32))
            if check_visits:
                assert visit_ctr[0] == n_visits, f"Expected {n_visits} visits on {mkey}, got {visit_ctr[0]}"
                print(f"  [HOOK OK {mkey}] visits={visit_ctr[0]} d_to_v={d_to_v}", flush=True)
            out_np = {}
            eval_keys = list(rec_buf.keys())
            arrs = [rec_buf[k].astype(mx.float32) for k in eval_keys]
            mx.eval(*arrs)
            for k, a in zip(eval_keys, arrs):
                out_np[k] = np.asarray(a, dtype=np.float32)
            rec_buf.clear()
            return out_np

        def _enc_for_punct(s):
            return PD._text_ids_mlx(mlx_tok, s)

        def _extract_split(man, tag):
            w_last_vecs = {d: [] for d in DEPTHS}
            w_mean_vecs = {d: [] for d in DEPTHS}
            punct_vecs = {d: [] for d in DEPTHS}
            punct_final_vecs = [] if want_final_punct else None
            emb_w_last = []
            w_ok_all, p_ok_all, p_cnt_all = [], [], []

            # Item 1b: Running full-train per-type sums & counts for ALL word positions in all 3,598 training passages!
            accum_full = (tag == "tr")
            type_sums_last = None
            type_sums_mean = None
            type_counts = np.zeros(n_freq, dtype=np.int64) if accum_full else None
            rare_sum_last = None
            rare_sum_mean = None
            rare_count = 0

            ts = time.time()
            for idx_r, r in enumerate(man):
                ids, offs, wl_idxs, ws_toks, w_oks = _map_word_spans_to_tokens(hf_tok, r["text"], r["word_spans"])
                p_ids, p_pts = PD.boundary_token_indices(_enc_for_punct, r["segs"])
                p_ok = (2 <= len(p_ids) <= 512 and len(p_pts) == len(r["segs"]))
                p_ok_all.append(p_ok)
                p_cnt_all.append(len(p_pts) if p_ok else 0)
                w_ok_all.extend(w_oks)

                hs = _fwd_capture(ids, check_visits=(idx_r == 0 and tag == "tr"))
                if accum_full and type_sums_last is None:
                    D_hid = int(hs[DEPTHS[0]].shape[1])
                    type_sums_last = {d: np.zeros((n_freq, D_hid), dtype=np.float64) for d in DEPTHS}
                    type_sums_mean = {d: np.zeros((n_freq, D_hid), dtype=np.float64) for d in DEPTHS}
                    rare_sum_last = {d: np.zeros(D_hid, dtype=np.float64) for d in DEPTHS}
                    rare_sum_mean = {d: np.zeros(D_hid, dtype=np.float64) for d in DEPTHS}

                for d in DEPTHS:
                    arr = hs[d]  # (T, D)
                    for wi, ok_flag in enumerate(w_oks):
                        if ok_flag:
                            w_last_vecs[d].append(arr[wl_idxs[wi]])
                            w_mean_vecs[d].append(arr[ws_toks[wi]].mean(axis=0))
                        else:
                            w_last_vecs[d].append(np.zeros(arr.shape[1], dtype=np.float32))
                            w_mean_vecs[d].append(np.zeros(arr.shape[1], dtype=np.float32))

                if accum_full:
                    all_spans = [(m.start(), m.end(), m.group(0).lower()) for m in WORD_RE.finditer(r["text"])]
                    all_wl, all_ws, all_ok = _map_spans_with_offs(offs, all_spans)
                    freq_tids, freq_wl, freq_ws = [], [], []
                    rare_wl, rare_ws = [], []
                    for (_a, _b, w_str), wli, wsi, ok_f in zip(all_spans, all_wl, all_ws, all_ok):
                        if not ok_f:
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
                    for d in DEPTHS:
                        arr64 = hs[d].astype(np.float64)
                        if freq_tids:
                            np.add.at(type_sums_last[d], freq_tids, arr64[freq_wl])
                            w_means_f = np.stack([arr64[ws].mean(axis=0) for ws in freq_ws], axis=0)
                            np.add.at(type_sums_mean[d], freq_tids, w_means_f)
                        if rare_wl:
                            rare_sum_last[d] += arr64[rare_wl].sum(axis=0)
                            rare_sum_mean[d] += sum(arr64[ws].mean(axis=0) for ws in rare_ws)

                # Dequantize static token embeddings properly via emb_layer.__call__ (handles QuantizedEmbedding!)
                emb_seq = emb_layer(mx.array([ids], dtype=mx.int32))[0].astype(mx.float32)
                mx.eval(emb_seq)
                emb_np = np.asarray(emb_seq, dtype=np.float16)
                for wi, ok_flag in enumerate(w_oks):
                    if ok_flag:
                        emb_w_last.append(emb_np[wl_idxs[wi]])
                    else:
                        emb_w_last.append(np.zeros(emb_np.shape[1], dtype=np.float16))

                if p_ok:
                    hsp = hs if (p_ids == ids) else _fwd_capture(p_ids, check_visits=False)
                    for d in DEPTHS:
                        punct_vecs[d].append(hsp[d][p_pts])
                    if want_final_punct:
                        punct_final_vecs.append(hsp["final"][p_pts])

                if (idx_r + 1) % 300 == 0 or (idx_r + 1) == len(man):
                    print(f"  [{mkey:13s} {tag:5s}] {idx_r+1}/{len(man)} ({time.time()-ts:.1f}s)", flush=True)

            pack = {
                f"{tag}_w_ok": np.array(w_ok_all, dtype=bool),
                f"{tag}_p_ok": np.array(p_ok_all, dtype=bool),
                f"{tag}_p_cnt": np.array(p_cnt_all, dtype=np.int32),
                f"{tag}_emb_w_last": np.stack(emb_w_last, axis=0),
            }
            for d in DEPTHS:
                pack[f"{tag}_w_last_{d}"] = np.stack(w_last_vecs[d], axis=0).astype(np.float16)
                pack[f"{tag}_w_mean_{d}"] = np.stack(w_mean_vecs[d], axis=0).astype(np.float16)
                pack[f"{tag}_punct_{d}"] = np.concatenate(punct_vecs[d], axis=0).astype(np.float16)
            if want_final_punct:
                pack[f"{tag}_punct_final"] = np.concatenate(punct_final_vecs, axis=0).astype(np.float16)
            if accum_full:
                pack["tr_type_counts"] = type_counts.astype(np.int32)
                pack["tr_rare_count"] = np.array([rare_count], dtype=np.int64)
                for d in DEPTHS:
                    pack[f"tr_type_sums_w_last_{d}"] = type_sums_last[d].astype(np.float32)
                    pack[f"tr_type_sums_w_mean_{d}"] = type_sums_mean[d].astype(np.float32)
                    pack[f"tr_rare_sum_w_last_{d}"] = rare_sum_last[d].astype(np.float64)
                    pack[f"tr_rare_sum_w_mean_{d}"] = rare_sum_mean[d].astype(np.float64)
            return pack

        try:
            pack_tr = _extract_split(tr_man, "tr")
            pack_ev = _extract_split(ev_man, "ev")
        finally:
            for cls, orig in patched.items():
                cls.__call__ = orig

        tmp_p = out_p.with_suffix(".tmp.npz")
        np.savez(tmp_p, **pack_tr, **pack_ev)
        tmp_p.replace(out_p)
        print(f"[SPEC8:EXTRACT DONE {mkey}] {out_p} ({out_p.stat().st_size / 1e6:.1f} MB)", flush=True)
        del model, mlx_tok, hf_tok, pack_tr, pack_ev
        mx.clear_cache()
        gc.collect()
    print(f"[SPEC8:ALL EXTRACT DONE] in {time.time()-t0:.1f}s", flush=True)


def _remove_full_train_word_type_means(
    Xtr: np.ndarray,
    w_tr: list,
    Xev: np.ndarray,
    w_ev: list,
    type_sums: np.ndarray,
    type_counts: np.ndarray,
    rare_sum: np.ndarray,
    rare_count: int,
    word_to_tid: dict,
):
    """Item 1b: Remove per-model word-type means fitted on ALL word positions of all 3,598 training passages
    (NOT the 16-per-passage subsample). Rare types (< 5 full-train occurrences) get the pooled rare mean."""
    safe_cnt = np.maximum(1, type_counts.astype(np.float64))[:, None]
    type_mu_table = type_sums.astype(np.float64) / safe_cnt
    global_mu = Xtr.mean(axis=0)
    rare_mu = (rare_sum.astype(np.float64) / float(rare_count)) if rare_count > 0 else global_mu

    def _lookup(words: list):
        out = np.empty((len(words), Xtr.shape[1]), dtype=np.float64)
        for i, w in enumerate(words):
            tid = word_to_tid.get(w)
            if tid is not None and type_counts[tid] > 0:
                out[i] = type_mu_table[tid]
            else:
                out[i] = rare_mu
        return out

    mu_tr = _lookup(w_tr)
    mu_ev = _lookup(w_ev)
    return (Xtr - mu_tr), (Xev - mu_ev), mu_ev


def _det_seed(tag: str) -> int:
    return int(zlib.crc32(tag.encode("utf-8")) & 0x7FFFFFFF)


def _pca_project_with_params(X_tr: np.ndarray, X_ev: np.ndarray, d_out: int = K_DIM, min_eig: float = 0.0):
    """Exact covariance PCA matching `cl.pca_project`, returning `(Z_tr, Z_ev, mu, V, rms, var_exp)`."""
    X_tr = np.asarray(X_tr, dtype=np.float64)
    X_ev = np.asarray(X_ev, dtype=np.float64)
    mu = X_tr.mean(axis=0, keepdims=True)
    Xc = X_tr - mu
    cov = (Xc.T @ Xc) / float(len(Xc))
    vals, vecs = np.linalg.eigh(cov)
    idx = np.argsort(vals)[::-1][:d_out]
    top_vals = vals[idx]
    V = vecs[:, idx].copy()
    if min_eig > 0.0:
        dead = top_vals <= min_eig
        if np.any(dead):
            V[:, dead] = 0.0
    Z_tr = Xc @ V
    Z_ev = (X_ev - mu) @ V
    rms = max(1e-12, float(np.sqrt(np.mean(Z_tr ** 2))))
    var_exp = float(np.maximum(top_vals, 0.0).sum() / max(1e-12, float(np.maximum(vals, 0.0).sum())))
    return Z_tr / rms, Z_ev / rms, mu, V, rms, var_exp


def _score_predictions_by_strata(Y: np.ndarray, pred_all: np.ndarray, g_ids: np.ndarray, n_groups: int, strata_masks: dict):
    """Compute exact stratum-centered `R2_frob` and per-group `g_sse`/`g_sst` strictly within each stratum mask."""
    out = {}
    for sk, m in strata_masks.items():
        Ym = Y[m]
        Pm = pred_all[m]
        mu_m = Ym.mean(axis=0, keepdims=True)
        sse_pt = np.sum((Ym - Pm) ** 2, axis=1)
        sst_pt = np.sum((Ym - mu_m) ** 2, axis=1)
        r2 = 1.0 - float(sse_pt.sum()) / max(1e-12, float(sst_pt.sum()))
        gm = g_ids[m]
        g_sse = np.bincount(gm, weights=sse_pt, minlength=n_groups)
        g_sst = np.bincount(gm, weights=sst_pt, minlength=n_groups)
        out[sk] = {"r2_frob": round(r2, 5), "g_sse": g_sse, "g_sst": g_sst}
    return out


def _paired_group_boot_r2_with_targets(res_a_by_bk: dict, res_b_by_bk: dict, n_boot: int = 10000, seed: int = 2026):
    """Exact 10k paired group-bootstrap 95% CI for `R2_frob(A) - R2_frob(B)`, averaged across blind targets AND per target."""
    bks = list(res_a_by_bk.keys())
    G = len(res_a_by_bk[bks[0]]["g_sst"])
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, G, size=(n_boot, G))

    dr2_mean_boot = np.zeros(n_boot, dtype=np.float64)
    obs_dr2_l = []
    by_target = {}
    for bk in bks:
        A, B = res_a_by_bk[bk], res_b_by_bk[bk]
        sst = A["g_sst"]
        obs_r2 = (1.0 - A["g_sse"].sum() / max(1e-12, sst.sum())) - (1.0 - B["g_sse"].sum() / max(1e-12, sst.sum()))
        obs_dr2_l.append(obs_r2)
        sst_b = np.maximum(1e-12, sst[idx].sum(axis=1))
        dr2_b = (B["g_sse"][idx].sum(axis=1) - A["g_sse"][idx].sum(axis=1)) / sst_b
        dr2_mean_boot += dr2_b
        lo_t, hi_t = np.percentile(dr2_b, [2.5, 97.5])
        p_t = min(1.0, 2.0 * min(float(np.mean(dr2_b <= 0.0)), float(np.mean(dr2_b >= 0.0))))
        by_target[bk] = {
            "delta_r2_frob": round(float(obs_r2), 5),
            "r2_boot_ci95": [round(float(lo_t), 5), round(float(hi_t), 5)],
            "r2_boot_p": round(max(p_t, 1.0 / n_boot), 5),
            "r2_excludes_zero": bool(lo_t > 0.0 or hi_t < 0.0),
        }
    dr2_mean_boot /= float(len(bks))
    lo, hi = np.percentile(dr2_mean_boot, [2.5, 97.5])
    p = min(1.0, 2.0 * min(float(np.mean(dr2_mean_boot <= 0.0)), float(np.mean(dr2_mean_boot >= 0.0))))
    return {
        "bootstrap_seed": int(seed),
        "n_boot": int(n_boot),
        "n_groups": int(G),
        "delta_r2_frob": round(float(np.mean(obs_dr2_l)), 5),
        "r2_boot_ci95": [round(float(lo), 5), round(float(hi), 5)],
        "r2_boot_p": round(max(p, 1.0 / n_boot), 5),
        "r2_excludes_zero": bool(lo > 0.0 or hi < 0.0),
        "by_target": by_target,
    }


def _pub_r2_per_bk(per_bk: dict):
    return {
        **{bk: {"r2_frob": per_bk[bk]["r2_frob"]} for bk in BLINDS},
        "mean_r2_frob": round(float(np.mean([per_bk[bk]["r2_frob"] for bk in BLINDS])), 5),
    }


def _pos_sig(diff_obj: dict) -> bool:
    return bool(diff_obj["r2_excludes_zero"] and diff_obj["delta_r2_frob"] > 0.0)


def _compute_verdicts_A_and_B(
    scored_by_src_mp: dict,
    best_single_t: str,
    static_emb_by_bk: dict,
    own_type_by_bk: dict,
    seed_prefix: str,
):
    """Compute Verdict (A) [Agreement: C5 & best_single EACH vs all_shuffled_null, static_emb, own_type_mean]
    and Verdict (B) [Blend advantage: C5 minus best_single] with 10k paired group-bootstrap 95% CIs."""
    c5 = scored_by_src_mp["C5"]
    best = scored_by_src_mp[best_single_t]
    null = scored_by_src_mp["C5_all_shuffled_null"]

    c5_vs_best = _paired_group_boot_r2_with_targets(c5, best, seed=_det_seed(f"{seed_prefix}|c5-best"))
    c5_vs_null = _paired_group_boot_r2_with_targets(c5, null, seed=_det_seed(f"{seed_prefix}|c5-null"))
    c5_vs_stat = _paired_group_boot_r2_with_targets(c5, static_emb_by_bk, seed=_det_seed(f"{seed_prefix}|c5-stat"))
    c5_vs_type = _paired_group_boot_r2_with_targets(c5, own_type_by_bk, seed=_det_seed(f"{seed_prefix}|c5-type"))

    best_vs_null = _paired_group_boot_r2_with_targets(best, null, seed=_det_seed(f"{seed_prefix}|best-null"))
    best_vs_stat = _paired_group_boot_r2_with_targets(best, static_emb_by_bk, seed=_det_seed(f"{seed_prefix}|best-stat"))
    best_vs_type = _paired_group_boot_r2_with_targets(best, own_type_by_bk, seed=_det_seed(f"{seed_prefix}|best-type"))

    vA_c5 = bool(_pos_sig(c5_vs_null) and _pos_sig(c5_vs_stat) and _pos_sig(c5_vs_type))
    vA_best = bool(_pos_sig(best_vs_null) and _pos_sig(best_vs_stat) and _pos_sig(best_vs_type))
    vA = bool(vA_c5 and vA_best)
    vB = bool(_pos_sig(c5_vs_best))

    return {
        "best_single_teacher": best_single_t,
        "models_r2_frob": {
            "C5": _pub_r2_per_bk(c5),
            "best_single": _pub_r2_per_bk(best),
        },
        "baselines_r2_frob": {
            "C5_all_shuffled_null": _pub_r2_per_bk(null),
            "static_embedding": _pub_r2_per_bk(static_emb_by_bk),
            "own_type_mean": _pub_r2_per_bk(own_type_by_bk),
        },
        "verdict_A_agreement": {
            "holds": vA,
            "C5_beats_all_three_baselines": vA_c5,
            "best_single_beats_all_three_baselines": vA_best,
            "C5_minus_all_shuffled_null": c5_vs_null,
            "C5_minus_static_embedding": c5_vs_stat,
            "C5_minus_own_type_mean": c5_vs_type,
            "best_single_minus_all_shuffled_null": best_vs_null,
            "best_single_minus_static_embedding": best_vs_stat,
            "best_single_minus_own_type_mean": best_vs_type,
        },
        "verdict_B_blend_advantage": {
            "holds": vB,
            "C5_minus_best_single": c5_vs_best,
        },
    }


def _classify_reading_4way(verdicts_rem: dict, verdicts_raw: dict):
    """Four-way pre-stated reading (2026-11-29T13:58-08:00 amendment before --phase score):
      (a) A holds (after type-mean removal AND on raw) AND B holds -> A_HOLDS_AT_WORD_POSITIONS
      (d) A holds AND B does NOT hold -> D_AGREEMENT_WITHOUT_BLEND_ADVANTAGE
      (b) A fails, raw agreement above all-shuffled null exists -> B_LEXICAL_IDENTITY_ONLY
      (c) Neither -> C_LIMITED_TO_CLAUSE_END_PUNCTUATION
    """
    A_rem = bool(verdicts_rem["verdict_A_agreement"]["holds"])
    A_raw = bool(verdicts_raw["verdict_A_agreement"]["holds"])
    A_holds = bool(A_rem and A_raw)
    B_rem = bool(verdicts_rem["verdict_B_blend_advantage"]["holds"])
    B_raw = bool(verdicts_raw["verdict_B_blend_advantage"]["holds"])
    raw_above_null = bool(
        _pos_sig(verdicts_raw["verdict_A_agreement"]["C5_minus_all_shuffled_null"])
        or _pos_sig(verdicts_raw["verdict_A_agreement"]["best_single_minus_all_shuffled_null"])
    )
    if A_holds and B_rem:
        code = "A_HOLDS_AT_WORD_POSITIONS"
        text = "Models agree beyond lexical identity at word positions and consensus beats the best single teacher."
    elif A_holds and (not B_rem):
        code = "D_AGREEMENT_WITHOUT_BLEND_ADVANTAGE"
        text = "Models agree at word positions; blending adds nothing over the best single model there."
    elif raw_above_null:
        code = "B_LEXICAL_IDENTITY_ONLY"
        text = "Raw agreement is present at word positions but fails lexical-identity control."
    else:
        code = "C_LIMITED_TO_CLAUSE_END_PUNCTUATION"
        text = "Neither agreement nor blend advantage holds at word positions; claim is limited to clause-end punctuation."
    return {
        "reading": code,
        "reading_text": text,
        "verdict_A_agreement_holds": A_holds,
        "verdict_A_rem_holds": A_rem,
        "verdict_A_raw_holds": A_raw,
        "verdict_B_blend_advantage_holds": B_rem,
        "verdict_B_raw_holds": B_raw,
    }


def _oof_preds_procrustes(X: np.ndarray, Y: np.ndarray, folds: np.ndarray, per_axis_scale: bool = False, cl=None, ul=None):
    """Return 2-fold OOF Procrustes predictions matching Table 1 (`cl.fit_procrustes_map`) & unified ladder (`ul`)."""
    X64 = np.asarray(X, dtype=np.float64)
    Y64 = np.asarray(Y, dtype=np.float64)
    pred_all = np.zeros_like(Y64)
    for tf in (0, 1):
        tr, te = folds != tf, folds == tf
        if per_axis_scale:
            params = ul.fit_procrustes_per_axis_scale(X64[tr], Y64[tr])
            pred_all[te] = ul.apply_procrustes_per_axis_scale(X64[te], params)
        else:
            params = cl.fit_procrustes_map(X64[tr], Y64[tr])
            pred_all[te] = cl.apply_procrustes_map(X64[te], params)
    return pred_all


def _oof_preds_ridge_primal(X: np.ndarray, Y: np.ndarray, folds: np.ndarray, grps: list):
    """Return 2-fold OOF primal Ridge predictions (3-fold group-aware inner CV) on the unchanged eval subsample."""
    X64 = np.asarray(X, dtype=np.float64)
    Y64 = np.asarray(Y, dtype=np.float64)
    _, D = X64.shape
    I_d = np.eye(D, dtype=np.float64)
    pred_all = np.zeros_like(Y64)
    chosen_alphas = []
    for tf in (0, 1):
        tr, te = folds != tf, folds == tf
        tr_idx = np.flatnonzero(tr)
        uniq_tr_g = sorted({grps[i] for i in tr_idx})
        g_in_f = {g: (ii % 3) for ii, g in enumerate(uniq_tr_g)}
        in_f = np.array([g_in_f[grps[i]] for i in tr_idx], dtype=np.int32)
        sse_by_a = np.zeros(len(ALPHAS), dtype=np.float64)
        for kf in (0, 1, 2):
            i1 = tr_idx[in_f != kf]
            i2 = tr_idx[in_f == kf]
            if len(i1) == 0 or len(i2) == 0:
                continue
            mx1, my1 = X64[i1].mean(0, keepdims=True), Y64[i1].mean(0, keepdims=True)
            Xc1, Yc1 = X64[i1] - mx1, Y64[i1] - my1
            XtX1, XtY1 = Xc1.T @ Xc1, Xc1.T @ Yc1
            Xv1, Yv1 = X64[i2] - mx1, Y64[i2]
            for ai, a in enumerate(ALPHAS):
                W1 = np.linalg.solve(XtX1 + a * I_d, XtY1)
                sse_by_a[ai] += float(np.sum((Yv1 - (my1 + Xv1 @ W1)) ** 2))
        best_a = ALPHAS[int(np.argmin(sse_by_a))]
        chosen_alphas.append(best_a)
        mx, my = X64[tr].mean(0, keepdims=True), Y64[tr].mean(0, keepdims=True)
        Xc, Yc = X64[tr] - mx, Y64[tr] - my
        W = np.linalg.solve(Xc.T @ Xc + best_a * I_d, Xc.T @ Yc)
        pred_all[te] = my + (X64[te] - mx) @ W
    return pred_all, chosen_alphas


def _eval_256_all_maps_by_strata(
    Z_ev: np.ndarray,
    Ys: dict,
    folds: np.ndarray,
    grps: list,
    g_ids: np.ndarray,
    n_groups: int,
    strata_masks: dict,
    cl,
    ul,
):
    """Fit 2-fold OOF Procrustes / per-axis-scale / Ridge ONCE on the unchanged eval subsample, then score every stratum."""
    out = {sk: {"procrustes": {}, "procrustes_per_axis_scale": {}, "ridge": {}} for sk in strata_masks}
    for bk in BLINDS:
        Y = Ys[bk]
        p_proc = _oof_preds_procrustes(Z_ev, Y, folds, per_axis_scale=False, cl=cl, ul=ul)
        p_pas = _oof_preds_procrustes(Z_ev, Y, folds, per_axis_scale=True, cl=cl, ul=ul)
        p_rid, _ = _oof_preds_ridge_primal(Z_ev, Y, folds, grps)
        s_proc = _score_predictions_by_strata(Y, p_proc, g_ids, n_groups, strata_masks)
        s_pas = _score_predictions_by_strata(Y, p_pas, g_ids, n_groups, strata_masks)
        s_rid = _score_predictions_by_strata(Y, p_rid, g_ids, n_groups, strata_masks)
        for sk in strata_masks:
            out[sk]["procrustes"][bk] = s_proc[sk]
            out[sk]["procrustes_per_axis_scale"][bk] = s_pas[sk]
            out[sk]["ridge"][bk] = s_rid[sk]
    return out


def _make_sec41_2fold_groups(grps: list, doms: list):
    """Exact domain-stratified, group-aware 2-fold split `Random(2288)` matching `audit233_mac.py` lines 180-196."""
    by_dom = defaultdict(list)
    seen = set()
    for d, g in zip(doms, grps):
        if g not in seen:
            seen.add(g)
            by_dom[d].append(g)
    rng = random.Random(2288)
    gf = {}
    for d in sorted(by_dom.keys()):
        gs = list(by_dom[d])
        rng.shuffle(gs)
        half = len(gs) // 2
        for ii, g in enumerate(gs):
            gf[g] = 0 if ii < half else 1
    uniq = sorted(seen)
    g_to_i = {g: i for i, g in enumerate(uniq)}
    folds = np.array([gf[g] for g in grps], dtype=np.int32)
    g_ids = np.array([g_to_i[g] for g in grps], dtype=np.int32)
    return folds, uniq, g_ids


def _extract_punct_tail_token(seg: str) -> str:
    s = seg.rstrip()
    if not s:
        return "<EMPTY>"
    m = re.search(r"([^\w\s]+|\w+)$", s)
    return m.group(0).lower() if m else s[-1].lower()


def _remove_train_type_means_direct(Xtr: np.ndarray, t_tr: list, Xev: np.ndarray, t_ev: list, min_count: int = RARE_MIN_COUNT):
    """Fit per-type means strictly on `Xtr` (pooling types with `< min_count` train occurrences into `<RARE_TYPE>`),
    and return `(Xtr_rem, Xev_rem, mu_ev)` for `PUNCT` clause-end type-mean removal & own-type-mean baseline."""
    cnts = Counter(t_tr)
    by_t = defaultdict(list)
    rare_idx = []
    for i, tok in enumerate(t_tr):
        if cnts[tok] >= min_count:
            by_t[tok].append(i)
        else:
            rare_idx.append(i)
    type_mu = {tok: Xtr[idxs].mean(axis=0) for tok, idxs in by_t.items()}
    global_mu = Xtr.mean(axis=0)
    rare_mu = Xtr[rare_idx].mean(axis=0) if rare_idx else global_mu

    def _lookup(toks):
        out = np.empty((len(toks), Xtr.shape[1]), dtype=np.float64)
        for i, tok in enumerate(toks):
            out[i] = type_mu.get(tok, rare_mu)
        return out

    mu_tr = _lookup(t_tr)
    mu_ev = _lookup(t_ev)
    return (Xtr - mu_tr), (Xev - mu_ev), mu_ev


def _load_or_extract_blind_punct_static_embeddings(cache_dir: Path, tr_man: list, ev_man: list, p_ok_tr: np.ndarray, p_ok_ev: np.ndarray):
    """Extract frozen static token embeddings at `PUNCT` boundary positions for the two held-out blind targets
    (`phi4_mini`, `olmo3_7b`), caching to `spec8_punct_static_emb_blinds.npz` (~5s once on MLX)."""
    cache_p = cache_dir / "spec8_punct_static_emb_blinds.npz"
    if cache_p.exists():
        data = np.load(cache_p)
        if all(f"{sp}_{bk}" in data for sp in ("tr", "ev") for bk in BLINDS):
            return {bk: (data[f"tr_{bk}"].astype(np.float64), data[f"ev_{bk}"].astype(np.float64)) for bk in BLINDS}

    import mlx.core as mx
    from mlx_lm import load as mlx_load
    import plato_data as PD

    pack = {}
    out = {}
    for bk in BLINDS:
        mpath = MODEL_SPECS_SEC41[bk]
        print(f"  [SPEC8:PUNCT-EMB] Loading {bk} embed_tokens ({mpath})...", flush=True)
        model, mlx_tok = mlx_load(mpath)
        emb_layer = _find_embed_tokens(model)
        assert emb_layer is not None, f"Could not locate embed_tokens on {bk}"
        enc_fn = lambda s: PD._text_ids_mlx(mlx_tok, s)

        def _collect(man, ok_m):
            tok_ids = []
            for i, r in enumerate(man):
                if not ok_m[i]:
                    continue
                p_ids, p_pts = PD.boundary_token_indices(enc_fn, r["segs"])
                for pt in p_pts:
                    tok_ids.append(int(p_ids[pt]))
            uniq_ids = sorted(set(tok_ids))
            id_to_u = {tid: ui for ui, tid in enumerate(uniq_ids)}
            emb_u = emb_layer(mx.array([uniq_ids], dtype=mx.int32))[0].astype(mx.float32)
            mx.eval(emb_u)
            emb_u_np = np.asarray(emb_u, dtype=np.float16)
            gather_idx = np.array([id_to_u[tid] for tid in tok_ids], dtype=np.int32)
            return emb_u_np[gather_idx]

        tr_e = _collect(tr_man, p_ok_tr)
        ev_e = _collect(ev_man, p_ok_ev)
        pack[f"tr_{bk}"] = tr_e
        pack[f"ev_{bk}"] = ev_e
        out[bk] = (tr_e.astype(np.float64), ev_e.astype(np.float64))
        del model, mlx_tok, emb_layer
        mx.clear_cache()
        gc.collect()

    tmp_p = cache_p.with_suffix(".tmp.npz")
    np.savez(tmp_p, **pack)
    tmp_p.replace(cache_p)
    print(f"  [SPEC8:PUNCT-EMB] Cached -> {cache_p}", flush=True)
    return out


def score_spec8_cpu(cache_dir: Path, out_json: Path):
    """CPU-only Spec 8 scoring:
      1. Mandatory Table 1 PARITY-FIRST GATE on PUNCT 30%, PLUS Verdicts (A) & (B) on PUNCT (Table-1 C5 & all 4 depths).
      2. Word-position variants (W_last PRIMARY, W_mean, CONTENT) across depths (30% primary, 50/70/85% secondary)
         with full-train word-type-mean removal, frequency strata, AND separate Verdicts (A) & (B) + 4-way reading (a/d/b/c).
    """
    import extract_and_align_code_lattice as cl
    import run_unified_ridge_procrustes_ladder_cpu as ul

    t0 = time.time()
    meta = json.loads((cache_dir / "spec8_manifest_meta.json").read_text())
    tr_rows = [json.loads(l) for l in open(PLATO_DIR / "passages.jsonl") if l.strip()]
    ev_rows = [json.loads(l) for l in open(PLATO_DIR / "eval_passages.jsonl") if l.strip()]
    tr_man, _ = build_deterministic_word_manifest(tr_rows, "train")
    ev_man, _ = build_deterministic_word_manifest(ev_rows, "eval")
    full_tr_counts, freq_vocab, word_to_tid, vocab_meta = build_full_train_type_vocab(tr_rows, min_count=RARE_MIN_COUNT)

    raw = {k: np.load(cache_dir / f"spec8_raw_{k}.npz") for k in ALL_7}

    # Build aligned word & punct masks across ALL 7 models
    w_ok_tr = np.logical_and.reduce([raw[k]["tr_w_ok"] for k in ALL_7])
    w_ok_ev = np.logical_and.reduce([raw[k]["ev_w_ok"] for k in ALL_7])
    p_ok_tr = np.logical_and.reduce([raw[k]["tr_p_ok"] for k in ALL_7])
    p_ok_ev = np.logical_and.reduce([raw[k]["ev_p_ok"] for k in ALL_7])

    tr_words_all = [w for r in tr_man for _, _, w in r["word_spans"]]
    ev_words_all = [w for r in ev_man for _, _, w in r["word_spans"]]
    tr_is_cont_all = np.array([c for r in tr_man for c in r["word_is_content"]], dtype=bool)
    ev_is_cont_all = np.array([c for r in ev_man for c in r["word_is_content"]], dtype=bool)
    ev_w_grps_all = [r["group_id"] for r in ev_man for _ in r["word_spans"]]
    ev_w_doms_all = [r["domain"] for r in ev_man for _ in r["word_spans"]]

    def _slice_p(arr, cnt, ok_m, keep_m):
        offs = np.concatenate([[0], np.cumsum(cnt)])
        return np.concatenate([arr[offs[i] : offs[i + 1]] for i in range(len(keep_m)) if keep_m[i]], axis=0).astype(np.float64)

    def _score_static_and_own_type_baselines(
        Zev_target: dict,
        pca_params: dict,
        own_type_pred_raw_space: dict,
        static_emb_by_bk: dict,
        folds: np.ndarray,
        grps: list,
        g_ids: np.ndarray,
        n_groups: int,
        strata_masks: dict,
        is_rem_space: bool,
    ):
        """Compute exact paired `(r2_frob, g_sse, g_sst)` per stratum & map for BOTH `own_type_mean` and `static_emb`."""
        own_res = {sk: {} for sk in strata_masks}
        stat_res = {sk: {"procrustes": {}, "procrustes_per_axis_scale": {}, "ridge": {}} for sk in strata_masks}
        for bk in BLINDS:
            mu_b, Vb, rms_b = pca_params[bk]
            Y_b = Zev_target[bk]
            if is_rem_space:
                # After subtracting train-fitted word/punct type means, the own-type-mean baseline predicts 0 residual.
                zero_raw = np.zeros((Y_b.shape[0], mu_b.shape[1]), dtype=np.float64)
                P_type_256 = ((zero_raw - mu_b) @ Vb) / rms_b
            else:
                P_type_256 = ((own_type_pred_raw_space[bk] - mu_b) @ Vb) / rms_b
            s_type = _score_predictions_by_strata(Y_b, P_type_256, g_ids, n_groups, strata_masks)
            for sk in strata_masks:
                own_res[sk][bk] = s_type[sk]

            E_tr, E_ev = static_emb_by_bk[bk]
            _, Ze_ev, _, _, _, _ = _pca_project_with_params(E_tr, E_ev, d_out=min(K_DIM, E_tr.shape[1]), min_eig=1e-10)
            p_ep = _oof_preds_procrustes(Ze_ev, Y_b, folds, per_axis_scale=False, cl=cl, ul=ul)
            p_epa = _oof_preds_procrustes(Ze_ev, Y_b, folds, per_axis_scale=True, cl=cl, ul=ul)
            p_er, _ = _oof_preds_ridge_primal(Ze_ev, Y_b, folds, grps)
            sp = _score_predictions_by_strata(Y_b, p_ep, g_ids, n_groups, strata_masks)
            spa = _score_predictions_by_strata(Y_b, p_epa, g_ids, n_groups, strata_masks)
            sr = _score_predictions_by_strata(Y_b, p_er, g_ids, n_groups, strata_masks)
            for sk in strata_masks:
                stat_res[sk]["procrustes"][bk] = sp[sk]
                stat_res[sk]["procrustes_per_axis_scale"][bk] = spa[sk]
                stat_res[sk]["ridge"][bk] = sr[sk]
        return own_res, stat_res

    def _eval_block_with_verdicts(
        Xtr_d: dict,
        Xev_d: dict,
        tag: str,
        var_name: str,
        dep: int,
        folds: np.ndarray,
        grps: list,
        g_ids: np.ndarray,
        n_groups: int,
        strata_masks: dict,
        strata_counts: dict,
        strata_order: tuple,
        own_type_pred_raw_space: dict,
        static_emb_by_bk: dict,
        is_rem_space: bool,
        override_ink_pair=None,
    ):
        Ztr, Zev, pca_params = {}, {}, {}
        for k in ALL_7:
            z_tr, z_ev, mu_k, V_k, rms_k, _ = _pca_project_with_params(Xtr_d[k], Xev_d[k], d_out=K_DIM)
            Ztr[k], Zev[k] = z_tr, z_ev
            pca_params[k] = (mu_k, V_k, rms_k)
        ink_tr, ink_ev = override_ink_pair if override_ink_pair is not None else (Ztr["inkling2_mini"], Zev["inkling2_mini"])
        _, c4_ev = cl.gpa_consensus([Ztr[k] for k in TEACHERS_4], [Zev[k] for k in TEACHERS_4], n_iters=10)
        _, c5_ev = cl.gpa_consensus(
            [Ztr[k] for k in TEACHERS_4] + [ink_tr],
            [Zev[k] for k in TEACHERS_4] + [ink_ev],
            n_iters=10,
        )
        rng_n = np.random.default_rng(_det_seed(f"null|{var_name}|d{dep}|{tag}") % (2**31 - 1))
        t5_tr = [Ztr[k] for k in TEACHERS_4] + [ink_tr]
        t5_ev = [Zev[k] for k in TEACHERS_4] + [ink_ev]
        _, c5_null_ev = cl.gpa_consensus(
            [m[rng_n.permutation(len(m))] for m in t5_tr],
            [m[rng_n.permutation(len(m))] for m in t5_ev],
            n_iters=10,
        )
        Ys = {bk: Zev[bk] for bk in BLINDS}
        sources = (
            [(t, Zev[t]) for t in TEACHERS_4]
            + [("inkling2_mini", ink_ev), ("C4", c4_ev), ("C5", c5_ev), ("C5_all_shuffled_null", c5_null_ev)]
        )
        scored_by_src = {
            sname: _eval_256_all_maps_by_strata(Zm, Ys, folds, grps, g_ids, n_groups, strata_masks, cl, ul)
            for sname, Zm in sources
        }
        own_res, stat_res = _score_static_and_own_type_baselines(
            Zev, pca_params, own_type_pred_raw_space, static_emb_by_bk,
            folds, grps, g_ids, n_groups, strata_masks, is_rem_space=is_rem_space,
        )

        out_by_stratum = {}
        for sk in strata_order:
            st_out = {"n_tokens": strata_counts[sk]["n_tokens"], "n_types": strata_counts[sk]["n_types"]}
            if sk == "rare_lt5_no_identity_control":
                st_out["identity_control_applies"] = False
                st_out["no_survival_claim_may_rest_on_rare_stratum"] = True
            for mp in ("procrustes", "procrustes_per_axis_scale", "ridge"):
                scored_mp = {sn: scored_by_src[sn][sk][mp] for sn, _ in sources}
                best_single_t = max(
                    TEACHERS_5,
                    key=lambda t: 0.5 * (
                        scored_mp[t]["phi4_mini"]["r2_frob"] + scored_mp[t]["olmo3_7b"]["r2_frob"]
                    ),
                )
                verdicts = _compute_verdicts_A_and_B(
                    scored_mp,
                    best_single_t,
                    stat_res[sk][mp],
                    own_res[sk],
                    seed_prefix=f"s8|{var_name}|d{dep}|{tag}|{sk}|{mp}",
                )
                st_out[mp] = {
                    "by_source": {sn: _pub_r2_per_bk(scored_mp[sn]) for sn, _ in sources},
                    "best_single_teacher": best_single_t,
                    "C5_minus_best_single": verdicts["verdict_B_blend_advantage"]["C5_minus_best_single"],
                    "C5_minus_all_shuffled_null": verdicts["verdict_A_agreement"]["C5_minus_all_shuffled_null"],
                    "verdicts": verdicts,
                }
            out_by_stratum[sk] = st_out
        return out_by_stratum, own_res, stat_res

    # 1. MANDATORY PARITY-FIRST GATE + VERDICTS (A) & (B) ON PUNCT (clause ends)!
    p_grps_ev, p_doms_ev, p_toks_tr, p_toks_ev = [], [], [], []
    for i, r in enumerate(tr_man):
        if p_ok_tr[i]:
            p_toks_tr.extend([_extract_punct_tail_token(seg) for seg in r["segs"]])
    for i, r in enumerate(ev_man):
        if p_ok_ev[i]:
            ns = int(raw["gemma4_e4b"]["ev_p_cnt"][i])
            p_grps_ev.extend([r["group_id"]] * ns)
            p_doms_ev.extend([r["domain"]] * ns)
            p_toks_ev.extend([_extract_punct_tail_token(seg) for seg in r["segs"]])
    p_folds, p_uniq, p_gids = _make_sec41_2fold_groups(p_grps_ev, p_doms_ev)
    p_n_grp = len(p_uniq)
    p_strata_masks = {"all_punct_tokens": np.ones(len(p_toks_ev), dtype=bool)}
    p_strata_counts = {
        "all_punct_tokens": {
            "n_tokens": int(len(p_toks_ev)),
            "n_types": int(len(set(p_toks_ev))),
            "n_groups_present": int(p_n_grp),
        }
    }
    punct_static_emb_blinds = _load_or_extract_blind_punct_static_embeddings(cache_dir, tr_man, ev_man, p_ok_tr, p_ok_ev)

    # 1a. PUNCT 30% exact Table 1 parity gate & Table-1-protocol Verdicts (A) & (B)
    Xtr_p30 = {k: _slice_p(raw[k]["tr_punct_30"], raw[k]["tr_p_cnt"], raw[k]["tr_p_ok"], p_ok_tr) for k in ALL_7}
    Xev_p30 = {k: _slice_p(raw[k]["ev_punct_30"], raw[k]["ev_p_cnt"], raw[k]["ev_p_ok"], p_ok_ev) for k in ALL_7}
    Xtr_p30_rem, Xev_p30_rem, p30_own_mu = {}, {}, {}
    for k in ALL_7:
        xr_t, xr_e, mu_e = _remove_train_type_means_direct(Xtr_p30[k], p_toks_tr, Xev_p30[k], p_toks_ev)
        Xtr_p30_rem[k], Xev_p30_rem[k] = xr_t, xr_e
        if k in BLINDS:
            p30_own_mu[k] = mu_e

    override_ink_t1_raw, override_ink_t1_rem = None, None
    if "tr_punct_final" in raw["inkling2_mini"]:
        Xtr_if = _slice_p(raw["inkling2_mini"]["tr_punct_final"], raw["inkling2_mini"]["tr_p_cnt"], raw["inkling2_mini"]["tr_p_ok"], p_ok_tr)
        Xev_if = _slice_p(raw["inkling2_mini"]["ev_punct_final"], raw["inkling2_mini"]["ev_p_cnt"], raw["inkling2_mini"]["ev_p_ok"], p_ok_ev)
        ztr_if, zev_if, _, _, _, _ = _pca_project_with_params(Xtr_if, Xev_if, d_out=K_DIM)
        override_ink_t1_raw = (ztr_if, zev_if)
        Xtr_if_r, Xev_if_r, _ = _remove_train_type_means_direct(Xtr_if, p_toks_tr, Xev_if, p_toks_ev)
        ztr_ifr, zev_ifr, _, _, _, _ = _pca_project_with_params(Xtr_if_r, Xev_if_r, d_out=K_DIM)
        override_ink_t1_rem = (ztr_ifr, zev_ifr)

    punct_t1_raw, _, _ = _eval_block_with_verdicts(
        Xtr_p30, Xev_p30, "raw_table1", "PUNCT_Table1", 30,
        p_folds, p_grps_ev, p_gids, p_n_grp, p_strata_masks, p_strata_counts, ("all_punct_tokens",),
        p30_own_mu, punct_static_emb_blinds, is_rem_space=False, override_ink_pair=override_ink_t1_raw,
    )
    punct_t1_rem, _, _ = _eval_block_with_verdicts(
        Xtr_p30_rem, Xev_p30_rem, "type_mean_removed_table1", "PUNCT_Table1", 30,
        p_folds, p_grps_ev, p_gids, p_n_grp, p_strata_masks, p_strata_counts, ("all_punct_tokens",),
        p30_own_mu, punct_static_emb_blinds, is_rem_space=True, override_ink_pair=override_ink_t1_rem,
    )

    parity_checks = {}
    p_t1_proc_src = punct_t1_raw["all_punct_tokens"]["procrustes"]["by_source"]
    for name in ("C5", "C4", "mistral7b", "qwen35_9b", "llama31_8b", "gemma4_e4b"):
        parity_checks[name] = {}
        for bk in BLINDS:
            obs = p_t1_proc_src[name][bk]["r2_frob"]
            ref = TABLE1_REF_R2_FROB_30[name][bk]
            diff = round(obs - ref, 5)
            tol = 0.015 if name == "C5" else 0.008
            parity_checks[name][bk] = {"obs": obs, "table1_ref": ref, "diff": diff, "tol": tol, "pass": bool(abs(diff) <= tol)}
            assert abs(diff) <= tol, f"PARITY GATE FAILED on PUNCT 30% {name}->{bk}: obs={obs} vs ref={ref} (tol={tol})"
    print(f"[SPEC8:PARITY PASS] PUNCT 30% matches Table 1 within tolerance: {parity_checks}", flush=True)

    # 1b. PUNCT depth-matched across all 4 depths (30/50/70/85%) with identical Verdicts (A) & (B)!
    punct_by_depth = {}
    for dep in DEPTHS:
        Xtr_pd = {k: _slice_p(raw[k][f"tr_punct_{dep}"], raw[k]["tr_p_cnt"], raw[k]["tr_p_ok"], p_ok_tr) for k in ALL_7}
        Xev_pd = {k: _slice_p(raw[k][f"ev_punct_{dep}"], raw[k]["ev_p_cnt"], raw[k]["ev_p_ok"], p_ok_ev) for k in ALL_7}
        Xtr_pd_rem, Xev_pd_rem, pd_own_mu = {}, {}, {}
        for k in ALL_7:
            xr_t, xr_e, mu_e = _remove_train_type_means_direct(Xtr_pd[k], p_toks_tr, Xev_pd[k], p_toks_ev)
            Xtr_pd_rem[k], Xev_pd_rem[k] = xr_t, xr_e
            if k in BLINDS:
                pd_own_mu[k] = mu_e
        pr_raw, _, _ = _eval_block_with_verdicts(
            Xtr_pd, Xev_pd, "raw", "PUNCT", dep,
            p_folds, p_grps_ev, p_gids, p_n_grp, p_strata_masks, p_strata_counts, ("all_punct_tokens",),
            pd_own_mu, punct_static_emb_blinds, is_rem_space=False,
        )
        pr_rem, _, _ = _eval_block_with_verdicts(
            Xtr_pd_rem, Xev_pd_rem, "type_mean_removed", "PUNCT", dep,
            p_folds, p_grps_ev, p_gids, p_n_grp, p_strata_masks, p_strata_counts, ("all_punct_tokens",),
            pd_own_mu, punct_static_emb_blinds, is_rem_space=True,
        )
        punct_by_depth[f"depth_{dep}"] = {
            "i_raw": pr_raw["all_punct_tokens"],
            "ii_punct_type_mean_removed": pr_rem["all_punct_tokens"],
            "reading_4way_ridge": _classify_reading_4way(
                pr_rem["all_punct_tokens"]["ridge"]["verdicts"],
                pr_raw["all_punct_tokens"]["ridge"]["verdicts"],
            ),
            "reading_4way_procrustes": _classify_reading_4way(
                pr_rem["all_punct_tokens"]["procrustes"]["verdicts"],
                pr_raw["all_punct_tokens"]["procrustes"]["verdicts"],
            ),
        }
        v_r = punct_by_depth[f"depth_{dep}"]["reading_4way_ridge"]
        print(
            f"  [SPEC8 PUNCT   d={dep:2d}%] Ridge raw_C5={pr_raw['all_punct_tokens']['ridge']['by_source']['C5']['mean_r2_frob']:.4f} "
            f"rem_C5={pr_rem['all_punct_tokens']['ridge']['by_source']['C5']['mean_r2_frob']:.4f} "
            f"verdictA={v_r['verdict_A_agreement_holds']} verdictB={v_r['verdict_B_blend_advantage_holds']} ({v_r['reading']})",
            flush=True,
        )

    # 2. Score word-position variants (W_last PRIMARY, W_mean, CONTENT) across depths (30% primary, 50/70/85% secondary)
    results = {
        "PUNCT_reference_30_parity_gate": parity_checks,
        "PUNCT_30_Table1_C5": {
            "n_tokens": len(p_toks_ev),
            "n_types": len(set(p_toks_ev)),
            "i_raw": punct_t1_raw["all_punct_tokens"],
            "ii_punct_type_mean_removed": punct_t1_rem["all_punct_tokens"],
            "reading_4way_ridge": _classify_reading_4way(
                punct_t1_rem["all_punct_tokens"]["ridge"]["verdicts"],
                punct_t1_raw["all_punct_tokens"]["ridge"]["verdicts"],
            ),
            "reading_4way_procrustes": _classify_reading_4way(
                punct_t1_rem["all_punct_tokens"]["procrustes"]["verdicts"],
                punct_t1_raw["all_punct_tokens"]["procrustes"]["verdicts"],
            ),
        },
        "PUNCT_depth_matched_by_depth": punct_by_depth,
        "full_train_type_vocab": vocab_meta,
        "by_variant": {},
    }
    STRATA_ORDER = ("ge20_identity_controlled", "freq_5_to_19", "rare_lt5_no_identity_control", "all_eval_tokens")
    for var_name, raw_key_pfx, content_only in (
        ("W_last", "w_last", False),
        ("W_mean", "w_mean", False),
        ("CONTENT", "w_last", True),
    ):
        mtr = w_ok_tr & tr_is_cont_all if content_only else w_ok_tr
        mev = w_ok_ev & ev_is_cont_all if content_only else w_ok_ev
        w_tr = [w for w, ok in zip(tr_words_all, mtr) if ok]
        w_ev = [w for w, ok in zip(ev_words_all, mev) if ok]
        grps_v = [g for g, ok in zip(ev_w_grps_all, mev) if ok]
        doms_v = [d for d, ok in zip(ev_w_doms_all, mev) if ok]
        folds_v, uniq_v, gids_v = _make_sec41_2fold_groups(grps_v, doms_v)
        n_grp_v = len(uniq_v)

        word_static_emb_blinds = {
            bk: (raw[bk]["tr_emb_w_last"][mtr].astype(np.float64), raw[bk]["ev_emb_w_last"][mev].astype(np.float64))
            for bk in BLINDS
        }

        ev_tr_cnts = np.array([full_tr_counts.get(w, 0) for w in w_ev], dtype=np.int64)
        strata_masks = {
            "ge20_identity_controlled": ev_tr_cnts >= IDENTITY_CONTROLLED_MIN_COUNT,
            "freq_5_to_19": (ev_tr_cnts >= RARE_MIN_COUNT) & (ev_tr_cnts < IDENTITY_CONTROLLED_MIN_COUNT),
            "rare_lt5_no_identity_control": ev_tr_cnts < RARE_MIN_COUNT,
            "all_eval_tokens": np.ones(len(w_ev), dtype=bool),
        }
        strata_counts = {}
        for sk, sm in strata_masks.items():
            ws_s = [w for w, flag in zip(w_ev, sm) if flag]
            strata_counts[sk] = {
                "n_tokens": int(sm.sum()),
                "n_types": int(len(set(ws_s))),
                "frac_of_variant_eval": round(float(sm.mean()), 5),
                "n_groups_present": int(len(set(gids_v[sm].tolist()))),
            }
        frac_ge5 = round(float(np.mean(ev_tr_cnts >= RARE_MIN_COUNT)), 5)
        frac_ge20 = round(float(np.mean(ev_tr_cnts >= IDENTITY_CONTROLLED_MIN_COUNT)), 5)
        lex_strata_meta = {
            "frac_eval_in_frequent_types": frac_ge5,
            "frac_eval_in_frequent_types_ge5": frac_ge5,
            "frac_eval_in_identity_controlled_ge20": frac_ge20,
            "frac_eval_in_5_to_19": round(float(strata_masks["freq_5_to_19"].mean()), 5),
            "frac_eval_in_rare_lt5": round(float(strata_masks["rare_lt5_no_identity_control"].mean()), 5),
            "by_stratum_counts": strata_counts,
        }
        if content_only:
            lex_strata_meta["share_of_content_tokens_identity_controlled_ge20"] = frac_ge20

        var_node = {
            "n_train_words_subsample": int(mtr.sum()),
            "n_eval_words_subsample": int(mev.sum()),
            "n_groups": n_grp_v,
            "lexical_strata_meta": lex_strata_meta,
            "by_depth": {},
        }
        for dep in DEPTHS:
            td = time.time()
            Xtr_raw = {k: raw[k][f"tr_{raw_key_pfx}_{dep}"][mtr].astype(np.float64) for k in ALL_7}
            Xev_raw = {k: raw[k][f"ev_{raw_key_pfx}_{dep}"][mev].astype(np.float64) for k in ALL_7}

            Xtr_rem, Xev_rem, target_own_type_mu = {}, {}, {}
            for k in ALL_7:
                xr_t, xr_e, mu_ev_k = _remove_full_train_word_type_means(
                    Xtr_raw[k], w_tr, Xev_raw[k], w_ev,
                    raw[k][f"tr_type_sums_{raw_key_pfx}_{dep}"],
                    raw[k]["tr_type_counts"],
                    raw[k][f"tr_rare_sum_{raw_key_pfx}_{dep}"],
                    int(raw[k]["tr_rare_count"][0]),
                    word_to_tid,
                )
                Xtr_rem[k], Xev_rem[k] = xr_t, xr_e
                if k in BLINDS:
                    target_own_type_mu[k] = mu_ev_k

            raw_by_stratum, own_raw, stat_raw = _eval_block_with_verdicts(
                Xtr_raw, Xev_raw, "raw", var_name, dep,
                folds_v, grps_v, gids_v, n_grp_v, strata_masks, strata_counts, STRATA_ORDER,
                target_own_type_mu, word_static_emb_blinds, is_rem_space=False,
            )
            del Xtr_raw, Xev_raw
            gc.collect()
            rem_by_stratum, own_rem, stat_rem = _eval_block_with_verdicts(
                Xtr_rem, Xev_rem, "type_mean_removed", var_name, dep,
                folds_v, grps_v, gids_v, n_grp_v, strata_masks, strata_counts, STRATA_ORDER,
                target_own_type_mu, word_static_emb_blinds, is_rem_space=True,
            )
            del Xtr_rem, Xev_rem, target_own_type_mu
            gc.collect()

            own_type_pub = {sk: {bk: own_raw[sk][bk]["r2_frob"] for bk in BLINDS} for sk in STRATA_ORDER}
            static_emb_pub = {
                sk: {
                    bk: {
                        "ridge_r2_frob": stat_raw[sk]["ridge"][bk]["r2_frob"],
                        "procrustes_r2_frob": stat_raw[sk]["procrustes"][bk]["r2_frob"],
                        "rem_ridge_r2_frob": stat_rem[sk]["ridge"][bk]["r2_frob"],
                        "rem_procrustes_r2_frob": stat_rem[sk]["procrustes"][bk]["r2_frob"],
                    }
                    for bk in BLINDS
                }
                for sk in STRATA_ORDER
            }

            surv_by_stratum = {}
            for sk in STRATA_ORDER:
                if sk == "rare_lt5_no_identity_control":
                    surv_by_stratum[sk] = {"note": "not_applicable_no_identity_control_on_rare_lt5"}
                    continue
                surv_by_stratum[sk] = {}
                for mp in ("procrustes", "procrustes_per_axis_scale", "ridge"):
                    r_raw = raw_by_stratum[sk][mp]["by_source"]["C5"]["mean_r2_frob"]
                    r_rem = rem_by_stratum[sk][mp]["by_source"]["C5"]["mean_r2_frob"]
                    surv_by_stratum[sk][mp] = round(r_rem / r_raw, 5) if abs(r_raw) > 1e-6 else None

            ge20_read_r = _classify_reading_4way(
                rem_by_stratum["ge20_identity_controlled"]["ridge"]["verdicts"],
                raw_by_stratum["ge20_identity_controlled"]["ridge"]["verdicts"],
            )
            ge20_read_p = _classify_reading_4way(
                rem_by_stratum["ge20_identity_controlled"]["procrustes"]["verdicts"],
                raw_by_stratum["ge20_identity_controlled"]["procrustes"]["verdicts"],
            )

            var_node["by_depth"][f"depth_{dep}"] = {
                "i_raw_by_stratum": raw_by_stratum,
                "ii_word_type_mean_removed_by_stratum": rem_by_stratum,
                "iii_a_heldout_own_word_type_mean_r2_frob_by_stratum": own_type_pub,
                "iii_b_frozen_static_embedding_map_by_stratum": static_emb_pub,
                "share_of_raw_C5_r2_surviving_type_mean_removal_by_stratum": surv_by_stratum,
                "ge20_reading_4way_ridge": ge20_read_r,
                "ge20_reading_4way_procrustes": ge20_read_p,
            }
            ge20_raw_r = raw_by_stratum["ge20_identity_controlled"]["ridge"]["by_source"]["C5"]["mean_r2_frob"]
            ge20_rem_r = rem_by_stratum["ge20_identity_controlled"]["ridge"]["by_source"]["C5"]["mean_r2_frob"]
            ge20_diff = rem_by_stratum["ge20_identity_controlled"]["ridge"]["C5_minus_best_single"]
            print(
                f"  [SPEC8 {var_name:7s} d={dep:2d}%] ({time.time()-td:.1f}s) "
                f"ge20(n={strata_counts['ge20_identity_controlled']['n_tokens']}) Ridge C5 raw={ge20_raw_r:.4f} rem={ge20_rem_r:.4f} "
                f"(C5-best={ge20_diff['delta_r2_frob']:+.4f} CI={ge20_diff['r2_boot_ci95']}) "
                f"verdictA={ge20_read_r['verdict_A_agreement_holds']} verdictB={ge20_read_r['verdict_B_blend_advantage_holds']} ({ge20_read_r['reading']})",
                flush=True,
            )
            gc.collect()
        results["by_variant"][var_name] = var_node

    # LOCKED PRIMARY ENDPOINT (UNCHANGED) + SEPARATE VERDICTS (A) & (B) + 4-WAY READING (a/d/b/c) + PUNCT (A) & (B)
    wlast_node = results["by_variant"]["W_last"]
    p30 = wlast_node["by_depth"]["depth_30"]
    rem_ge20 = p30["ii_word_type_mean_removed_by_stratum"]["ge20_identity_controlled"]
    raw_ge20 = p30["i_raw_by_stratum"]["ge20_identity_controlled"]
    rem_proc = rem_ge20["procrustes"]
    rem_ridge = rem_ge20["ridge"]

    read_ridge = p30["ge20_reading_4way_ridge"]
    read_proc = p30["ge20_reading_4way_procrustes"]

    report = {
        "status": "EXPLORATORY_UNREGISTERED",
        "exploratory_only": True,
        "registered_before_any_word_position_agreement_seen": True,
        "lexical_control_amended_pre_run_full_train_type_means": True,
        "verdicts_A_and_B_amended_before_phase_score_after_spec4c": True,
        "zero_spec8_numbers_existed_at_verdicts_amendment": True,
        "test": "SPEC8_SEC41_WORD_POSITIONS_REANALYSIS",
        "manifest_meta": meta,
        "primary_endpoint_locked": {
            "endpoint": (
                "C5 -> held-out families (Phi-4-mini, OLMo 3 7B), R2_frob at 30% depth, W_last AFTER full-train "
                "word-type-mean removal, restricted strictly to identity-controlled eval tokens (types with >= 20 "
                "occurrences across all 3,598 training passages)"
            ),
            "stratum": "ge20_identity_controlled",
            "n_tokens": rem_ge20["n_tokens"],
            "n_types": rem_ge20["n_types"],
            "frac_eval_in_frequent_types_ge5": wlast_node["lexical_strata_meta"]["frac_eval_in_frequent_types_ge5"],
            "frac_eval_in_identity_controlled_ge20": wlast_node["lexical_strata_meta"]["frac_eval_in_identity_controlled_ge20"],
            "procrustes_C5_minus_best_single": rem_proc["C5_minus_best_single"],
            "procrustes_C5_minus_all_shuffled_null": rem_proc["C5_minus_all_shuffled_null"],
            "ridge_C5_minus_best_single": rem_ridge["C5_minus_best_single"],
            "ridge_C5_minus_all_shuffled_null": rem_ridge["C5_minus_all_shuffled_null"],
            "share_surviving_type_mean_removal_ge20": p30["share_of_raw_C5_r2_surviving_type_mean_removal_by_stratum"]["ge20_identity_controlled"],
            "verdicts_A_and_B_ridge_rem": rem_ridge["verdicts"],
            "verdicts_A_and_B_ridge_raw": raw_ge20["ridge"]["verdicts"],
            "verdicts_A_and_B_procrustes_rem": rem_proc["verdicts"],
            "verdicts_A_and_B_procrustes_raw": raw_ge20["procrustes"]["verdicts"],
            "pre_stated_reading": read_ridge["reading"],
            "pre_stated_reading_ridge": read_ridge,
            "pre_stated_reading_procrustes": read_proc,
            "PUNCT_30_Table1_C5_verdicts_ridge": {
                "raw": results["PUNCT_30_Table1_C5"]["i_raw"]["ridge"]["verdicts"],
                "type_mean_removed": results["PUNCT_30_Table1_C5"]["ii_punct_type_mean_removed"]["ridge"]["verdicts"],
                "reading_4way": results["PUNCT_30_Table1_C5"]["reading_4way_ridge"],
            },
            "PUNCT_30_Table1_C5_verdicts_procrustes": {
                "raw": results["PUNCT_30_Table1_C5"]["i_raw"]["procrustes"]["verdicts"],
                "type_mean_removed": results["PUNCT_30_Table1_C5"]["ii_punct_type_mean_removed"]["procrustes"]["verdicts"],
                "reading_4way": results["PUNCT_30_Table1_C5"]["reading_4way_procrustes"],
            },
            "PUNCT_30_depth_matched_verdicts_ridge": {
                "raw": punct_by_depth["depth_30"]["i_raw"]["ridge"]["verdicts"],
                "type_mean_removed": punct_by_depth["depth_30"]["ii_punct_type_mean_removed"]["ridge"]["verdicts"],
                "reading_4way": punct_by_depth["depth_30"]["reading_4way_ridge"],
            },
            "PUNCT_30_depth_matched_verdicts_procrustes": {
                "raw": punct_by_depth["depth_30"]["i_raw"]["procrustes"]["verdicts"],
                "type_mean_removed": punct_by_depth["depth_30"]["ii_punct_type_mean_removed"]["procrustes"]["verdicts"],
                "reading_4way": punct_by_depth["depth_30"]["reading_4way_procrustes"],
            },
        },
        "secondary_strata_W_last_30_summary": {
            "freq_5_to_19": p30["ii_word_type_mean_removed_by_stratum"]["freq_5_to_19"],
            "rare_lt5_no_identity_control": {
                "raw": p30["i_raw_by_stratum"]["rare_lt5_no_identity_control"],
                "rare_pooled_mean_removed_no_identity_control": p30["ii_word_type_mean_removed_by_stratum"]["rare_lt5_no_identity_control"],
                "iii_a_heldout_own_word_type_mean_r2_frob": p30["iii_a_heldout_own_word_type_mean_r2_frob_by_stratum"]["rare_lt5_no_identity_control"],
                "iii_b_frozen_static_embedding_map": p30["iii_b_frozen_static_embedding_map_by_stratum"]["rare_lt5_no_identity_control"],
                "note": "No identity control applies on rare (< 5) tokens; no claim that agreement survives may rest on this stratum.",
            },
        },
        "results": results,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report, indent=2))
    print(
        f"\n[SPEC8 DONE] reading={read_ridge['reading']} (A={read_ridge['verdict_A_agreement_holds']} B={read_ridge['verdict_B_blend_advantage_holds']}) "
        f"| saved -> {out_json} in {report['elapsed_sec']}s",
        flush=True,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=("extract", "score"), required=True)
    ap.add_argument("--cache-dir", type=Path, default=SYS_ROOT / "exp_spec8_sec41_word_positions_cache")
    ap.add_argument("--models", nargs="*", default=None)
    ap.add_argument("--out-json", type=Path, default=JPL_V4 / "exploratory_spec8_sec41_word_positions_report.json")
    args = ap.parse_args()
    if args.phase == "extract":
        extract_all_models_mlx(args.cache_dir, models_subset=args.models)
    else:
        score_spec8_cpu(args.cache_dir, args.out_json)


if __name__ == "__main__":
    main()
