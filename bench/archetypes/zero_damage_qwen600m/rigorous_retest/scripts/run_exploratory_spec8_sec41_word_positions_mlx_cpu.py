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
  - ONE LOCKED PRIMARY ENDPOINT:
      `C5` consensus -> held-out families (`phi4_mini`, `olmo3_7b`), `R2_frob` at `30%` depth, `W_last` AFTER
      word-type-mean removal, against the all-shuffled null AND against the best single teacher, with paired
      group-bootstrap 95% CIs. Everything else secondary.
  - Pre-stated readings:
      (a) Agreement survives type-mean removal (beats all-shuffled null AND best single teacher, CIs excl. 0):
          consensus claim holds at word positions.
      (b) Present raw, not after type-mean removal: word-position agreement is lexical identity and reported as such.
      (c) Neither: claim is limited to clause-end punctuation.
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


def _map_word_spans_to_tokens(tok, text: str, spans: list, max_len: int = 512):
    """Map character spans `(a, b, word)` to `(last_tok_idx, tok_idx_list)` using HF `offset_mapping`."""
    enc = tok(text, add_special_tokens=True, return_offsets_mapping=True, truncation=True, max_length=max_len)
    ids = list(enc["input_ids"])
    offs = enc["offset_mapping"]
    w_last_idxs, w_span_toks, w_ok = [], [], []
    for a, b, _w in spans:
        matched = [ti for ti, (ta, tb) in enumerate(offs) if tb > ta and not (tb <= a or ta >= b)]
        if matched:
            w_last_idxs.append(matched[-1])
            w_span_toks.append(matched)
            w_ok.append(True)
        else:
            w_last_idxs.append(-1)
            w_span_toks.append([])
            w_ok.append(False)
    return ids, w_last_idxs, w_span_toks, w_ok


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
    (cache_dir / "spec8_manifest_meta.json").write_text(json.dumps({
        "n_train_passages": len(tr_man),
        "n_eval_passages": len(ev_man),
        "max_words_per_passage": MAX_WORDS_PER_PASSAGE,
        "seed": 202608,
        "train_manifest_sha256": tr_sha,
        "eval_manifest_sha256": ev_sha,
    }, indent=2))
    print(f"[SPEC8:EXTRACT] Manifest SHA-256 tr={tr_sha[:16]} ev={ev_sha[:16]}", flush=True)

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
            ts = time.time()
            for idx_r, r in enumerate(man):
                ids, wl_idxs, ws_toks, w_oks = _map_word_spans_to_tokens(hf_tok, r["text"], r["word_spans"])
                p_ids, p_pts = PD.boundary_token_indices(_enc_for_punct, r["segs"])
                p_ok = (2 <= len(p_ids) <= 512 and len(p_pts) == len(r["segs"]))
                p_ok_all.append(p_ok)
                p_cnt_all.append(len(p_pts) if p_ok else 0)
                w_ok_all.extend(w_oks)

                hs = _fwd_capture(ids, check_visits=(idx_r == 0 and tag == "tr"))
                for d in DEPTHS:
                    arr = hs[d]  # (T, D)
                    for wi, ok_flag in enumerate(w_oks):
                        if ok_flag:
                            w_last_vecs[d].append(arr[wl_idxs[wi]])
                            w_mean_vecs[d].append(arr[ws_toks[wi]].mean(axis=0))
                        else:
                            w_last_vecs[d].append(np.zeros(arr.shape[1], dtype=np.float32))
                            w_mean_vecs[d].append(np.zeros(arr.shape[1], dtype=np.float32))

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


def _remove_word_type_means_train_only(Xtr: np.ndarray, w_tr: list, Xev: np.ndarray, w_ev: list, min_count: int = RARE_MIN_COUNT):
    """Lexical-identity control (ii): fit per-word-type means strictly on training passages (pooling rare types
    occurring `< min_count` times into `<RARE_WORD_TYPE>`), subtract from train & eval, and return residualized
    states plus the train-fitted target word-type-mean prediction on eval (baseline (iii)(a))."""
    counts = Counter(w_tr)
    by_type = defaultdict(list)
    for i, w in enumerate(w_tr):
        key = w if counts[w] >= min_count else "<RARE_WORD_TYPE>"
        by_type[key].append(i)
    global_mu = Xtr.mean(axis=0)
    type_mu = {k: Xtr[idxs].mean(axis=0) for k, idxs in by_type.items()}
    rare_mu = type_mu.get("<RARE_WORD_TYPE>", global_mu)

    mu_tr = np.stack([type_mu.get(w if counts[w] >= min_count else "<RARE_WORD_TYPE>", rare_mu) for w in w_tr], axis=0)
    mu_ev = np.stack([type_mu.get(w if counts[w] >= min_count else "<RARE_WORD_TYPE>", rare_mu) for w in w_ev], axis=0)
    return (Xtr - mu_tr), (Xev - mu_ev), mu_ev, {
        "n_distinct_train_types_ge_min": sum(1 for k in type_mu if k != "<RARE_WORD_TYPE>"),
        "rare_min_count": min_count,
        "frac_eval_in_frequent_types": round(float(np.mean([counts[w] >= min_count for w in w_ev])), 5),
    }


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


def _score_oof_ridge_primal(X: np.ndarray, Y: np.ndarray, folds: np.ndarray, grps: list, g_ids: np.ndarray, n_groups: int):
    """Exact primal Ridge 2-fold OOF with 3-fold group-aware inner CV (`O(N d^2 + d^3)` — mathematically identical to
    dual Gram Ridge to 1e-12, scaling cleanly to N=16,000 eval words!)."""
    X64 = np.asarray(X, dtype=np.float64)
    Y64 = np.asarray(Y, dtype=np.float64)
    N, D = X64.shape
    I_d = np.eye(D, dtype=np.float64)
    pred_all = np.zeros_like(Y64)
    chosen_alphas = []
    for tf in (0, 1):
        tr, te = folds != tf, folds == tf
        tr_idx = np.flatnonzero(tr)
        # Exact deterministic 3-fold inner CV over sorted unique groups in tr (matching s21.select_alpha_inner_cv)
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

    mu_y = Y64.mean(0, keepdims=True)
    sse_pt = np.sum((Y64 - pred_all) ** 2, axis=1)
    sst_pt = np.sum((Y64 - mu_y) ** 2, axis=1)
    r2 = 1.0 - float(sse_pt.sum()) / max(1e-12, float(sst_pt.sum()))
    g_sse = np.bincount(g_ids, weights=sse_pt, minlength=n_groups)
    g_sst = np.bincount(g_ids, weights=sst_pt, minlength=n_groups)
    return {"r2_frob": round(r2, 5), "chosen_alphas": chosen_alphas, "g_sse": g_sse, "g_sst": g_sst}


def _eval_256_all_maps_primal(Z_ev: np.ndarray, Ys: dict, folds: np.ndarray, grps: list, g_ids: np.ndarray, n_groups: int, ul):
    """Exact same Procrustes + per-axis-scale + Primal Ridge 2-fold OOF evaluation as Table 1 / loto.eval_256_all_maps."""
    return {
        "procrustes": {bk: ul.score_oof_procrustes(Z_ev, Ys[bk], folds, g_ids, n_groups) for bk in BLINDS},
        "procrustes_per_axis_scale": {bk: ul.score_oof_procrustes_per_axis_scale(Z_ev, Ys[bk], folds, g_ids, n_groups) for bk in BLINDS},
        "ridge": {bk: _score_oof_ridge_primal(Z_ev, Ys[bk], folds, grps, g_ids, n_groups) for bk in BLINDS},
    }


def score_spec8_cpu(cache_dir: Path, out_json: Path):
    """CPU-only Spec 8 scoring: PUNCT parity gate FIRST, then W_last (primary), W_mean, CONTENT with
    lexical-identity controls (i) raw, (ii) word-type-mean removed, (iii) own word-type-mean & static-embedding baselines."""
    import extract_and_align_code_lattice as cl
    import run_section2_1_lexical_lattice_baselines as s21
    import run_unified_ridge_procrustes_ladder_cpu as ul
    import run_ladder_fairness_and_loto_cpu as loto

    t0 = time.time()
    meta = json.loads((cache_dir / "spec8_manifest_meta.json").read_text())
    tr_rows = [json.loads(l) for l in open(PLATO_DIR / "passages.jsonl") if l.strip()]
    ev_rows = [json.loads(l) for l in open(PLATO_DIR / "eval_passages.jsonl") if l.strip()]
    tr_man, _ = build_deterministic_word_manifest(tr_rows, "train")
    ev_man, _ = build_deterministic_word_manifest(ev_rows, "eval")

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

    # 1. MANDATORY PARITY-FIRST GATE: PUNCT at 30% depth vs published Table 1!
    p_grps_ev, p_doms_ev = [], []
    for i, r in enumerate(ev_man):
        if p_ok_ev[i]:
            ns = int(raw["gemma4_e4b"]["ev_p_cnt"][i])
            p_grps_ev.extend([r["group_id"]] * ns)
            p_doms_ev.extend([r["domain"]] * ns)
    p_folds, p_uniq, p_gids = _make_sec41_2fold_groups(p_grps_ev, p_doms_ev)

    def _slice_p(arr, cnt, ok_m, keep_m):
        offs = np.concatenate([[0], np.cumsum(cnt)])
        return np.concatenate([arr[offs[i] : offs[i + 1]] for i in range(len(keep_m)) if keep_m[i]], axis=0).astype(np.float64)

    Ztr_p30, Zev_p30 = {}, {}
    for k in ALL_7:
        Xtr = _slice_p(raw[k]["tr_punct_30"], raw[k]["tr_p_cnt"], raw[k]["tr_p_ok"], p_ok_tr)
        Xev = _slice_p(raw[k]["ev_punct_30"], raw[k]["ev_p_cnt"], raw[k]["ev_p_ok"], p_ok_ev)
        Ztr_p30[k], Zev_p30[k], _ = cl.pca_project(Xtr, Xev, d_out=K_DIM)
    # Match exact Table 1 C5 (inkling2_mini final layer) when `tr_punct_final` is present; also score 30%-depth C5!
    Ztr_ink_t1, Zev_ink_t1 = Ztr_p30["inkling2_mini"], Zev_p30["inkling2_mini"]
    if "tr_punct_final" in raw["inkling2_mini"]:
        Xtr_if = _slice_p(raw["inkling2_mini"]["tr_punct_final"], raw["inkling2_mini"]["tr_p_cnt"], raw["inkling2_mini"]["tr_p_ok"], p_ok_tr)
        Xev_if = _slice_p(raw["inkling2_mini"]["ev_punct_final"], raw["inkling2_mini"]["ev_p_cnt"], raw["inkling2_mini"]["ev_p_ok"], p_ok_ev)
        Ztr_ink_t1, Zev_ink_t1, _ = cl.pca_project(Xtr_if, Xev_if, d_out=K_DIM)
    _, c4_p30_ev = cl.gpa_consensus([Ztr_p30[k] for k in TEACHERS_4], [Zev_p30[k] for k in TEACHERS_4], n_iters=10)
    _, c5_t1_ev = cl.gpa_consensus(
        [Ztr_p30[k] for k in TEACHERS_4] + [Ztr_ink_t1],
        [Zev_p30[k] for k in TEACHERS_4] + [Zev_ink_t1],
        n_iters=10,
    )
    Ys_p30 = {bk: Zev_p30[bk] for bk in BLINDS}
    parity_checks = {}
    for name, Z_mat in (
        ("C5", c5_t1_ev),
        ("C4", c4_p30_ev),
        ("mistral7b", Zev_p30["mistral7b"]),
        ("qwen35_9b", Zev_p30["qwen35_9b"]),
        ("llama31_8b", Zev_p30["llama31_8b"]),
        ("gemma4_e4b", Zev_p30["gemma4_e4b"]),
    ):
        ev_res = _eval_256_all_maps_primal(Z_mat, Ys_p30, p_folds, p_grps_ev, p_gids, len(p_uniq), ul)
        parity_checks[name] = {}
        for bk in BLINDS:
            obs = ev_res["procrustes"][bk]["r2_frob"]
            ref = TABLE1_REF_R2_FROB_30[name][bk]
            diff = round(obs - ref, 5)
            tol = 0.015 if name == "C5" else 0.008
            parity_checks[name][bk] = {"obs": obs, "table1_ref": ref, "diff": diff, "tol": tol, "pass": bool(abs(diff) <= tol)}
            assert abs(diff) <= tol, f"PARITY GATE FAILED on PUNCT 30% {name}->{bk}: obs={obs} vs ref={ref} (tol={tol})"
    print(f"[SPEC8:PARITY PASS] PUNCT 30% matches Table 1 within tolerance: {parity_checks}", flush=True)

    # 2. Score word-position variants (W_last PRIMARY, W_mean, CONTENT) across depths (30% primary, 50/70/85% secondary)
    results = {"PUNCT_reference_30": parity_checks, "by_variant": {}}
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

        var_node = {"n_train_words": int(mtr.sum()), "n_eval_words": int(mev.sum()), "n_groups": n_grp_v, "by_depth": {}}
        for dep in DEPTHS:
            td = time.time()
            Xtr_raw = {k: raw[k][f"tr_{raw_key_pfx}_{dep}"][mtr].astype(np.float64) for k in ALL_7}
            Xev_raw = {k: raw[k][f"ev_{raw_key_pfx}_{dep}"][mev].astype(np.float64) for k in ALL_7}

            # Lexical-identity control (ii): train-only per-model word-type mean removal
            Xtr_rem, Xev_rem, target_own_type_mu = {}, {}, {}
            lex_meta = None
            for k in ALL_7:
                xr_t, xr_e, mu_ev_k, lm = _remove_word_type_means_train_only(Xtr_raw[k], w_tr, Xev_raw[k], w_ev)
                Xtr_rem[k], Xev_rem[k] = xr_t, xr_e
                if k in BLINDS:
                    target_own_type_mu[k] = mu_ev_k
                lex_meta = lm

            def _eval_block(Xtr_d, Xev_d, tag):
                Ztr, Zev = {}, {}
                for k in ALL_7:
                    Ztr[k], Zev[k], _ = cl.pca_project(Xtr_d[k], Xev_d[k], d_out=K_DIM)
                _, c4_ev = cl.gpa_consensus([Ztr[k] for k in TEACHERS_4], [Zev[k] for k in TEACHERS_4], n_iters=10)
                _, c5_ev = cl.gpa_consensus([Ztr[k] for k in TEACHERS_5], [Zev[k] for k in TEACHERS_5], n_iters=10)
                # All-shuffled null (independent row permutation of each teacher on train & eval)
                rng_n = np.random.default_rng(88000 + dep)
                _, c5_null_ev = cl.gpa_consensus(
                    [Ztr[k][rng_n.permutation(len(Ztr[k]))] for k in TEACHERS_5],
                    [Zev[k][rng_n.permutation(len(Zev[k]))] for k in TEACHERS_5],
                    n_iters=10,
                )
                Ys = {bk: Zev[bk] for bk in BLINDS}
                scored = {}
                for sname, Zm in list((t, Zev[t]) for t in TEACHERS_5) + [("C4", c4_ev), ("C5", c5_ev), ("C5_all_shuffled_null", c5_null_ev)]:
                    scored[sname] = _eval_256_all_maps_primal(Zm, Ys, folds_v, grps_v, gids_v, n_grp_v, ul)

                out_b = {}
                for mp in ("procrustes", "procrustes_per_axis_scale", "ridge"):
                    best_single_t = max(
                        TEACHERS_5,
                        key=lambda t: 0.5 * (scored[t][mp]["phi4_mini"]["r2_frob"] + scored[t][mp]["olmo3_7b"]["r2_frob"]),
                    )
                    out_b[mp] = {
                        "by_source": {sn: loto.pub_per_bk(scored[sn][mp]) for sn in scored},
                        "best_single_teacher": best_single_t,
                        "C5_minus_best_single": loto.paired_group_boot_diff_with_targets(
                            scored["C5"][mp], scored[best_single_t][mp], seed=loto.det_seed(f"s8|{var_name}|d{dep}|{tag}|{mp}|c5-best")
                        ),
                        "C5_minus_all_shuffled_null": loto.paired_group_boot_diff_with_targets(
                            scored["C5"][mp], scored["C5_all_shuffled_null"][mp], seed=loto.det_seed(f"s8|{var_name}|d{dep}|{tag}|{mp}|c5-null")
                        ),
                    }
                return out_b, Zev

            raw_block, Zev_raw = _eval_block(Xtr_raw, Xev_raw, "raw")
            rem_block, _ = _eval_block(Xtr_rem, Xev_rem, "type_mean_removed")

            # Baselines (iii)(a) held-out model's OWN train-fitted word-type means & (iii)(b) frozen static-embedding map
            own_type_r2 = {}
            static_emb_res = {}
            for bk in BLINDS:
                # Project raw Xtr_raw[bk] PCA basis onto target_own_type_mu[bk] to score exact R2_frob in same 256-dim space!
                mu_b = Xtr_raw[bk].mean(axis=0, keepdims=True)
                Xc = Xtr_raw[bk] - mu_b
                vals, vecs = np.linalg.eigh((Xc.T @ Xc) / float(len(Xc)))
                Vb = vecs[:, np.argsort(vals)[::-1][:K_DIM]]
                rms_b = max(1e-12, float(np.sqrt(np.mean((Xc @ Vb) ** 2))))
                Y_true_256 = ((Xev_raw[bk] - mu_b) @ Vb) / rms_b
                Y_pred_type_256 = ((target_own_type_mu[bk] - mu_b) @ Vb) / rms_b
                sst = float(np.sum((Y_true_256 - Y_true_256.mean(axis=0, keepdims=True)) ** 2))
                sse = float(np.sum((Y_true_256 - Y_pred_type_256) ** 2))
                own_type_r2[bk] = round(1.0 - sse / max(1e-12, sst), 5)

                if "ev_emb_w_last" in raw[bk]:
                    E_tr = raw[bk]["tr_emb_w_last"][mtr].astype(np.float64)
                    E_ev = raw[bk]["ev_emb_w_last"][mev].astype(np.float64)
                    _, Ze_ev, _ = cl.pca_project(E_tr, E_ev, d_out=min(K_DIM, E_tr.shape[1]))
                    static_emb_res[bk] = {
                        "ridge_r2_frob": _score_oof_ridge_primal(Ze_ev, Zev_raw[bk], folds_v, grps_v, gids_v, n_grp_v)["r2_frob"],
                        "procrustes_r2_frob": ul.score_oof_procrustes(Ze_ev, Zev_raw[bk], folds_v, gids_v, n_grp_v)["r2_frob"],
                    }

            # Share of raw C5 agreement surviving word-type-mean removal
            surv_share = {}
            for mp in ("procrustes", "procrustes_per_axis_scale", "ridge"):
                r_raw = raw_block[mp]["by_source"]["C5"]["mean_r2_frob"]
                r_rem = rem_block[mp]["by_source"]["C5"]["mean_r2_frob"]
                surv_share[mp] = round(r_rem / r_raw, 5) if abs(r_raw) > 1e-6 else None

            var_node["by_depth"][f"depth_{dep}"] = {
                "lexical_control_meta": lex_meta,
                "i_raw": raw_block,
                "ii_word_type_mean_removed": rem_block,
                "iii_a_heldout_own_word_type_mean_r2_frob": own_type_r2,
                "iii_b_frozen_static_embedding_map": static_emb_res,
                "share_of_raw_C5_r2_surviving_type_mean_removal": surv_share,
            }
            print(
                f"  [SPEC8 {var_name:7s} d={dep:2d}%] ({time.time()-td:.1f}s) "
                f"Ridge C5 raw={raw_block['ridge']['by_source']['C5']['mean_r2_frob']:.4f} "
                f"rem={rem_block['ridge']['by_source']['C5']['mean_r2_frob']:.4f} "
                f"(C5-best={rem_block['ridge']['C5_minus_best_single']['delta_r2_frob']:+.4f} CI={rem_block['ridge']['C5_minus_best_single']['r2_boot_ci95']})",
                flush=True,
            )
            gc.collect()
        results["by_variant"][var_name] = var_node

    # Pre-stated primary endpoint reading: C5 -> heldout, R2_frob at 30% depth, W_last after word-type-mean removal
    p30 = results["by_variant"]["W_last"]["by_depth"]["depth_30"]
    rem_proc = p30["ii_word_type_mean_removed"]["procrustes"]
    raw_proc = p30["i_raw"]["procrustes"]
    rem_ridge = p30["ii_word_type_mean_removed"]["ridge"]
    raw_ridge = p30["i_raw"]["ridge"]

    def _classify_reading(rem_m, raw_m):
        surv = bool(
            rem_m["C5_minus_all_shuffled_null"]["r2_excludes_zero"]
            and rem_m["C5_minus_all_shuffled_null"]["delta_r2_frob"] > 0
            and rem_m["C5_minus_best_single"]["r2_excludes_zero"]
            and rem_m["C5_minus_best_single"]["delta_r2_frob"] > 0
        )
        pres = bool(
            raw_m["C5_minus_all_shuffled_null"]["r2_excludes_zero"]
            and raw_m["C5_minus_all_shuffled_null"]["delta_r2_frob"] > 0
            and raw_m["C5_minus_best_single"]["r2_excludes_zero"]
            and raw_m["C5_minus_best_single"]["delta_r2_frob"] > 0
        )
        if surv:
            return "A_HOLDS_AT_WORD_POSITIONS"
        if pres:
            return "B_LEXICAL_IDENTITY_ONLY"
        return "C_LIMITED_TO_CLAUSE_END_PUNCTUATION"

    reading_ridge = _classify_reading(rem_ridge, raw_ridge)
    reading_procrustes = _classify_reading(rem_proc, raw_proc)
    reading = reading_ridge

    report = {
        "status": "EXPLORATORY_UNREGISTERED",
        "exploratory_only": True,
        "registered_before_any_word_position_agreement_seen": True,
        "test": "SPEC8_SEC41_WORD_POSITIONS_REANALYSIS",
        "manifest_meta": meta,
        "primary_endpoint_locked": {
            "endpoint": "C5 -> held-out families (Phi-4-mini, OLMo 3 7B), R2_frob at 30% depth, W_last AFTER word-type-mean removal",
            "procrustes_C5_minus_best_single": rem_proc["C5_minus_best_single"],
            "procrustes_C5_minus_all_shuffled_null": rem_proc["C5_minus_all_shuffled_null"],
            "ridge_C5_minus_best_single": rem_ridge["C5_minus_best_single"],
            "ridge_C5_minus_all_shuffled_null": rem_ridge["C5_minus_all_shuffled_null"],
            "share_surviving_type_mean_removal": p30["share_of_raw_C5_r2_surviving_type_mean_removal"],
            "pre_stated_reading": reading,
            "pre_stated_reading_ridge": reading_ridge,
            "pre_stated_reading_procrustes": reading_procrustes,
        },
        "results": results,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report, indent=2))
    print(f"\n[SPEC8 DONE] reading={reading} | saved -> {out_json} in {report['elapsed_sec']}s", flush=True)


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
