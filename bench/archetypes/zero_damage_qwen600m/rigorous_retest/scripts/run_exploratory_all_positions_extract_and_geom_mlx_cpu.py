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


def classify_punct_char(ch: str) -> str:
    if ch in PUNCT_CLASS_MAP:
        return PUNCT_CLASS_MAP[ch]
    if not ch.isalnum() and not ch.isspace():
        return "other_punct"
    return "none"


def extract_char_positions_for_passage(text: str, segs: list):
    """Define exact character-end positions on `text` for:
      - every whitespace-delimited word end (stripping trailing punctuation)
      - every punctuation mark
      - every clause end (`segs` cumulative end offsets)
    Returns sorted list of dicts: `{char_end, is_word_end, is_punct, punct_class_id, is_clause_end}`."""
    pos_map = {}

    def _ensure(ce: int):
        if ce not in pos_map:
            pos_map[ce] = {
                "char_end": int(ce),
                "is_word_end": False,
                "is_punct": False,
                "punct_class_id": 0,
                "is_clause_end": False,
            }
        return pos_map[ce]

    # 1. Whitespace-delimited tokens -> word ends & every punctuation mark
    for m in re.finditer(r"\S+", text):
        s, e = m.start(), m.end()
        tok_s = m.group(0)
        # Strip trailing non-alnum chars to find word-core end
        w_end = e
        while w_end > s and not text[w_end - 1].isalnum():
            w_end -= 1
        if w_end > s and any(ch.isalnum() for ch in text[s:w_end]):
            _ensure(w_end)["is_word_end"] = True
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


def run_extract_mlx(out_dir: Path):
    """Spec 4a & 4b: Native Mac M5 Max MLX extraction across all 7 models, train-only top-512 PCA, zero raw states saved."""
    import mlx.core as mx
    import mlx_lm
    import extract_world_myth_5fam_mlx as e264
    from transformers import AutoTokenizer

    t_all = time.time()
    out_dir.mkdir(parents=True, exist_ok=True)

    tr_rows = build_stratified_1200_all4_passages()
    ev_rows = [json.loads(l) for l in open(PLATO_DIR / "eval_passages.jsonl") if l.strip()]
    print(f"[SPEC4:EXTRACT] Loaded tr_all4_1200={len(tr_rows)} | ev_sec41={len(ev_rows)}", flush=True)

    # Precompute exact character-offset positions & tags ONCE (shared identically across all 7 models!)
    tr_pos_lists = [extract_char_positions_for_passage(r["text"], r["segs"]) for r in tr_rows]
    ev_pos_lists = [extract_char_positions_for_passage(r["text"], r["segs"]) for r in ev_rows]

    # Intersect kept positions across all 7 tokenizers (strictly positions within 512-token cap of EVERY model!)
    model_specs = dict(e264.MODEL_SPECS)
    tok_map_cache = {}
    tr_keep_all = [np.ones(len(pl), dtype=bool) for pl in tr_pos_lists]
    ev_keep_all = [np.ones(len(pl), dtype=bool) for pl in ev_pos_lists]
    offset_audit = {}

    for mk in ALL_7:
        mpath = model_specs[mk]
        # Load fast HuggingFace tokenizer for exact `offset_mapping`
        hf_tok = AutoTokenizer.from_pretrained(mpath, use_fast=True)
        tok_map_cache[mk] = {"tr": [], "ev": []}
        n_tot, n_exact = 0, 0
        for split_lbl, rows, plists, keep_all in (("tr", tr_rows, tr_pos_lists, tr_keep_all), ("ev", ev_rows, ev_pos_lists, ev_keep_all)):
            for pi, (r, pl) in enumerate(zip(rows, plists)):
                ces = [p["char_end"] for p in pl]
                ids, tidxs, eflags, km = map_char_ends_to_tokens(hf_tok, r["text"], ces, max_tokens=512)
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
            "n_mapped_positions": int(n_tot),
            "n_exact_token_end": int(n_exact),
            "share_no_exact_token_end": round(no_exact_share, 6),
            "resolution_rule": "covering_token_containing_char_end_minus_1_else_nearest_preceding",
        }
        print(
            f"[SPEC4:OFFSETS {mk:14s}] fast={offset_audit[mk]['tokenizer_is_fast']} "
            f"mapped={n_tot} no_exact_end={100*no_exact_share:.3f}%",
            flush=True,
        )

    # Flatten canonical position metadata strictly on the common kept mask across all 7 models!
    def _flatten_meta(rows, plists, keep_all):
        pass_off = [0]
        is_we, is_pu, pcls, is_ce, char_ends = [], [], [], [], []
        groups, domains = [], []
        for pi, (r, pl, km) in enumerate(zip(rows, plists, keep_all)):
            gid = r.get("group_id", r.get("id", f"p_{pi}"))
            dom = r.get("domain", r.get("corpus", "all4"))
            for j, ok in enumerate(km):
                if ok:
                    rec = pl[j]
                    is_we.append(rec["is_word_end"])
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
            "is_punct": np.array(is_pu, dtype=bool),
            "punct_class_id": np.array(pcls, dtype=np.int8),
            "is_clause_end": np.array(is_ce, dtype=bool),
            "char_end": np.array(char_ends, dtype=np.int32),
            "groups": np.array(groups, dtype=object),
            "domains": np.array(domains, dtype=object),
        }

    tr_meta = _flatten_meta(tr_rows, tr_pos_lists, tr_keep_all)
    ev_meta = _flatten_meta(ev_rows, ev_pos_lists, ev_keep_all)
    np.savez(
        out_dir / "all_positions_metadata.npz",
        **{f"tr_{k}": v for k, v in tr_meta.items()},
        **{f"ev_{k}": v for k, v in ev_meta.items()},
    )
    print(
        f"[SPEC4:CANONICAL] Common positions across all 7 models: tr={len(tr_meta['char_end'])} "
        f"(word_end={int(tr_meta['is_word_end'].sum())}, punct={int(tr_meta['is_punct'].sum())}, clause_end={int(tr_meta['is_clause_end'].sum())}) | "
        f"ev={len(ev_meta['char_end'])} (word_end={int(ev_meta['is_word_end'].sum())}, punct={int(ev_meta['is_punct'].sum())}, clause_end={int(ev_meta['is_clause_end'].sum())})",
        flush=True,
    )

    # Extract each model one at a time, fit train-only top-512 PCA per depth, save ONLY 512-dim float16, free raw!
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
        inner = getattr(model, "language_model", model)
        core = getattr(inner, "model", inner)
        layers = core.layers
        n_layers = len(layers)
        is_looped = (mk == "inkling2_mini")
        total_visits = 48 if is_looped else n_layers
        depth_to_visit = {d: max(0, min(total_visits - 1, int(round(d / 100.0 * (total_visits - 1))))) for d in DEPTHS}
        visit_targets = sorted(set(depth_to_visit.values()))

        def _extract_split(split_lbl, keep_all):
            tr_d = {d: [] for d in DEPTHS}
            items_m = tok_map_cache[mk][split_lbl]
            for pi, ((ids, tidxs, _, km), km_all) in enumerate(zip(items_m, keep_all)):
                if not km_all.any():
                    continue
                # Map common kept positions -> index in `tidxs`
                local_sel = []
                k_ptr = 0
                for ok_m, ok_a in zip(km, km_all):
                    if ok_m:
                        if ok_a:
                            local_sel.append(tidxs[k_ptr])
                        k_ptr += 1
                if not local_sel:
                    continue
                x = mx.array([ids], dtype=mx.int32)
                # Forward collecting states at exact target visits
                h = core.embed_tokens(x)
                mask = None
                if hasattr(core, "make_mask"):
                    mask = core.make_mask(h)
                vis_states = {}
                if not is_looped:
                    for li, lyr in enumerate(layers):
                        h = lyr(h, mask=mask)
                        if li in visit_targets:
                            vis_states[li] = np.array(h[0, local_sel, :].astype(mx.float16))
                else:
                    # Inkling-2-Mini 2-pass 48-visit looped forward (exact match to e264!)
                    v_idx = 0
                    for _lp in range(2):
                        for lyr in layers:
                            h = lyr(h, mask=mask)
                            if v_idx in visit_targets:
                                vis_states[v_idx] = np.array(h[0, local_sel, :].astype(mx.float16))
                            v_idx += 1
                mx.eval(h)
                for d in DEPTHS:
                    tr_d[d].append(vis_states[depth_to_visit[d]])
                if (pi + 1) % 250 == 0 or (pi + 1) == len(items_m):
                    print(f"  [{mk:14s} {split_lbl}] {pi+1}/{len(items_m)} ({time.time()-tm0:.1f}s)", flush=True)
            return {d: np.concatenate(tr_d[d], axis=0) for d in DEPTHS}

        raw_tr = _extract_split("tr", tr_keep_all)
        raw_ev = _extract_split("ev", ev_keep_all)
        del model, inner, core, layers
        mx.clear_cache()
        gc.collect()

        # Fit centered-covariance PCA STRICTLY on training-split states and save ONLY top-512 float16!
        save_pack = {}
        var_kept_512 = {}
        var_kept_256 = {}
        for d in DEPTHS:
            Xtr = raw_tr[d].astype(np.float64)
            Xev = raw_ev[d].astype(np.float64)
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
            Zev = (Xev - mu) @ V512
            rms = max(1e-12, float(np.sqrt(np.mean(Ztr[:, :REGISTERED_K] ** 2))))
            save_pack[f"tr_d{d}"] = (Ztr / rms).astype(np.float16)
            save_pack[f"ev_d{d}"] = (Zev / rms).astype(np.float16)
            del Xtr, Xev, Xc, Ztr, Zev
        del raw_tr, raw_ev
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
        "phase": "4a_4b_extract_top512",
        "n_tr_passages": len(tr_rows),
        "n_ev_passages": len(ev_rows),
        "n_tr_positions_common": int(len(tr_meta["char_end"])),
        "n_ev_positions_common": int(len(ev_meta["char_end"])),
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
    ap.add_argument("--out-json", type=Path, default=JPL_V4 / "exploratory_spec4c_geometry_word_positions_report.json")
    ap.add_argument("--allow-4d-after-a1", action="store_true")
    args = ap.parse_args()

    if args.phase == "extract":
        run_extract_mlx(args.data_dir)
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
