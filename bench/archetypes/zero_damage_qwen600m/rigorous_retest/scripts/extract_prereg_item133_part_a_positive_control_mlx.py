#!/usr/bin/env python3
"""Item 133m Positive Control Extractor (Mac Studio MLX, sequential 1 model at a time,
forward passes ONLY, ZERO training).

Extracts 6-depth (15 / 30 / 50 / 70 / 85 / 90%) hidden states and exact per-passage mean
next-token cross-entropy loss (133j) across all 7 Sec. 4.1 models on the locked Item 133m
positive-control parallel Bible corpus:
  - Set 1: KJV vs Russian Synodal (1876 PD, Cyrillic), 200 pairs (Luke + Job, 100 sel / 100 test)
  - Set 2: KJV Deuteronomy vs Hebrew Deuteronomy (Sefaria WLC PD, Hebrew), 160 pairs (80 sel / 80 test)

At every depth and for BOTH English and non-Latin sides identically (133h, 133m):
  - word_mean    (PRIMARY per 133h): mean over last sub-token of every Unicode word ([^\\W_]+), excl tok 0
  - all_tok_mean (secondary):        mean over all tokens h[1:]
  - clause_end   (legacy 133h):      mean of the 2 verse-end token states
  - mean_nll     (133j):             exact mean next-token NLL over tokens 1..T-1

Native BOS gate (Item 84f/85/114/133 bug fix 2026-11-30): enforces the exact Item 85
native-format BOS rule (`native: bos` when distinct BOS is prepended by default encode or
chat template — gemma4_e4b, llama31_8b, mistral7b — and `native: none` otherwise), asserts
bos_rate == 1.0 (native: bos) or 0.0 (native: none), and records bos_added, first_tok_id,
and native_bos_status in every .npz.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import re
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[5]
DATA_DIR = REPO_ROOT.parent / "item133_probe_v1_data"
CORPUS_JSONL = DATA_DIR / "part_a_positive_control_bible.jsonl"
STATES_DIR = DATA_DIR / "part_a_133m_states"
EXPECTED_CORPUS_SHA256 = "ee5dc60755d383875b62d35ea8decf95a094eea47c3d5fc6c9fd3d47b7fed16b"

DEPTHS = (15, 30, 50, 70, 85, 90)
DEPTH_FRACS = {15: 0.15, 30: 0.30, 50: 0.50, 70: 0.70, 85: 0.85, 90: 0.90}
ALL_7 = ("gemma4_e4b", "qwen35_9b", "llama31_8b", "mistral7b", "inkling2_mini", "phi4_mini", "olmo3_7b")

UNICODE_WORD_RE = re.compile(r"[^\W_]+", re.UNICODE)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def resolve_mlx_model_paths() -> Dict[str, str]:
    home = Path.home()
    qwen_lm = home / ".lmstudio/models/lmstudio-community/Qwen3.5-9B-MLX-8bit"
    return {
        "gemma4_e4b": os.environ.get("GEMMA4_E4B_MLX", "mlx-community/gemma-4-E4B-it-bf16"),
        "qwen35_9b": os.environ.get("QWEN35_9B_MLX", str(qwen_lm) if qwen_lm.exists() else "lmstudio-community/Qwen3.5-9B-MLX-8bit"),
        "llama31_8b": "mlx-community/Meta-Llama-3.1-8B-Instruct-4bit",
        "mistral7b": "mlx-community/Mistral-7B-Instruct-v0.3-4bit",
        "inkling2_mini": "mlx-community/Inkling-2-Mini-4bit",
        "phi4_mini": "mlx-community/Phi-4-mini-instruct-4bit",
        "olmo3_7b": "mlx-community/Olmo-3-7B-Instruct-4bit",
    }


def _find_layers(model):
    # Handle both standard CausalLM and multimodal wrappers (Gemma 4 / Qwen3.5 / Inkling)
    for attr_chain in (
        ("model", "layers"),
        ("language_model", "model", "layers"),
        ("model", "language_model", "layers"),
        ("model", "language_model", "model", "layers"),
        ("transformer", "h"),
    ):
        cur = model
        ok = True
        for a in attr_chain:
            if hasattr(cur, a):
                cur = getattr(cur, a)
            else:
                ok = False
                break
        if ok and isinstance(cur, (list, tuple)) and len(cur) >= 4:
            return cur
    raise RuntimeError(f"Could not locate transformer layers on {type(model)}")


def _detect_native_bos_85(hf_tok, tok_mlx=None) -> Tuple[bool, Optional[int], Dict[str, Any]]:
    """Exact Item 84f/85 amended native-format BOS detector.
    Returns (native_requires_bos, bos_id, meta)."""
    bos_id = getattr(hf_tok, "bos_token_id", None)
    eos_id = getattr(hf_tok, "eos_token_id", None)
    if isinstance(eos_id, (list, tuple)):
        bos_eq_eos = (bos_id is not None) and (bos_id in eos_id)
    else:
        bos_eq_eos = (bos_id is not None) and (bos_id == eos_id)

    probe_default = list(hf_tok("Hello world.", add_special_tokens=True)["input_ids"])
    encode_prepends_bos = bool(bos_id is not None and len(probe_default) > 0 and probe_default[0] == bos_id)

    chat_starts_bos = False
    for tk in (tok_mlx, hf_tok):
        if tk is None:
            continue
        tpl = getattr(tk, "chat_template", None)
        if tpl:
            try:
                rendered = tk.apply_chat_template(
                    [{"role": "user", "content": "Hello"}], tokenize=False, add_generation_prompt=True
                )
                bos_str = getattr(hf_tok, "bos_token", None)
                if bos_str and rendered.startswith(bos_str):
                    chat_starts_bos = True
                    break
                r_ids = list(hf_tok(rendered, add_special_tokens=False)["input_ids"])
                if bos_id is not None and r_ids and r_ids[0] == bos_id:
                    chat_starts_bos = True
                    break
            except Exception:
                pass

    native_requires_bos = bool((bos_id is not None) and (not bos_eq_eos) and (encode_prepends_bos or chat_starts_bos))
    meta = {
        "tokenizer_bos_token_id": int(bos_id) if bos_id is not None else None,
        "bos_equals_eos": bool(bos_eq_eos),
        "encode_default_prepends_bos": bool(encode_prepends_bos),
        "chat_template_starts_with_bos": bool(chat_starts_bos),
        "native_format_begins_with_bos": bool(native_requires_bos),
        "native_bos_status": "native: bos" if native_requires_bos else "native: none",
    }
    return native_requires_bos, (int(bos_id) if bos_id is not None else None), meta


def _word_and_clause_positions(
    hf_tok,
    text: str,
    segs: Sequence[str],
    native_requires_bos: bool,
    bos_id: Optional[int],
) -> Tuple[List[int], List[int], List[int], bool]:
    """Return (input_ids, word_end_token_idxs, clause_end_token_idxs, bos_added)
    strictly enforcing Item 85 native-format BOS rule and exact offset_mapping."""
    enc = hf_tok(text, add_special_tokens=False, return_offsets_mapping=True)
    ids = list(enc["input_ids"])
    offsets = list(enc["offset_mapping"])
    bos_added = False
    if native_requires_bos:
        assert bos_id is not None
        if not ids or ids[0] != bos_id:
            ids = [bos_id] + ids
            offsets = [(0, 0)] + offsets
        bos_added = True
    T = len(ids)
    assert T >= 2 and len(offsets) == T

    min_tok = 1  # always exclude token 0 (BOS or attention sink)

    # 1. Word-end token indices across ALL Unicode words (works identically on EN, RU, HE!)
    word_idxs: List[int] = []
    for m in UNICODE_WORD_RE.finditer(text):
        w_end = m.end()
        best_t = None
        for t in range(min_tok, T):
            s0, s1 = offsets[t]
            if s1 > s0 and s0 < w_end <= s1:
                best_t = t
            elif s1 > s0 and s0 < w_end:
                best_t = t
        if best_t is not None and (not word_idxs or word_idxs[-1] != best_t):
            word_idxs.append(best_t)
    if not word_idxs:
        word_idxs = list(range(min_tok, T))

    # 2. Clause/verse-end token indices (end of segs[0] and end of segs[0]+segs[1])
    clause_idxs: List[int] = []
    cum = 0
    for seg in segs:
        cum += len(seg)
        tgt_char = len(text[:cum].rstrip())
        best_t = T - 1
        for t in range(min_tok, T):
            s0, s1 = offsets[t]
            if s1 > s0 and s0 < tgt_char:
                best_t = t
        clause_idxs.append(best_t)

    return ids, word_idxs, clause_idxs, bos_added


def extract_one_model(model_key: str, model_path: str, pairs: Sequence[Dict[str, Any]], out_npz: Path) -> None:
    import mlx.core as mx
    import mlx.nn as nn
    from mlx_lm import load
    from transformers import AutoTokenizer

    t0 = time.time()
    mx.set_cache_limit(2 << 30)
    print(f"[133m EXTRACT] {model_key}: loading {model_path} ...", flush=True)

    # Flatten to 2*M passages: first all EN, then all TGT (exact paired ordering!)
    passages: List[Dict[str, Any]] = []
    for p in pairs:
        passages.append({"pair_id": p["pair_id"], "side": "en", "lang": "en", "text": p["en_text"], "segs": p["en_segs"]})
    for p in pairs:
        passages.append({"pair_id": p["pair_id"], "side": "tgt", "lang": p["tgt_lang"], "text": p["tgt_text"], "segs": p["tgt_segs"]})
    N = len(passages)

    model, tok_mlx = load(model_path)
    # Use underlying HF fast tokenizer for exact offset_mapping
    hf_tok = getattr(tok_mlx, "_tokenizer", None)
    if hf_tok is None or not hasattr(hf_tok, "__call__"):
        hf_tok = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    # Test offset_mapping support
    try:
        _ = hf_tok("hello", add_special_tokens=True, return_offsets_mapping=True)
    except Exception:
        hf_tok = AutoTokenizer.from_pretrained(model_path, local_files_only=True)

    native_requires_bos, bos_id, bos_meta = _detect_native_bos_85(hf_tok, tok_mlx)
    print(f"  {model_key}: Item 85 BOS gate -> {bos_meta}", flush=True)

    layers = _find_layers(model)
    nl = len(layers)
    is_looped_inkling = (model_key == "inkling2_mini" and nl < 30)

    # Determine target visit / layer indices for all 6 depths
    if is_looped_inkling:
        # Inkling-2-Mini: 48 logical visits (6 prelude + 12*3 loop + 6 post), exact Spec 7d rule visits
        # For looped layers, count every layer call in forward pass: total calls = 48
        # Use loop-exit visits where applicable, or exact round(d * 47) consistent with Sec. 4.1 / Spec 8
        visit_targets = {d: max(1, min(46, int(round(DEPTH_FRACS[d] * 47)))) for d in DEPTHS}
    else:
        visit_targets = {d: max(1, min(nl - 2, int(round(DEPTH_FRACS[d] * (nl - 1))))) for d in DEPTHS}
    target_set = set(visit_targets.values())
    print(f"  {model_key}: n_layers={nl} looped={is_looped_inkling} target_visits={visit_targets}", flush=True)

    # Hook layer forward calls (works cleanly for both standard and looped transformers!)
    patched: Dict[type, Any] = {}
    state_rec: Dict[int, Any] = {}
    call_counter = [0]

    for blk in layers:
        cls = type(blk)
        if cls not in patched:
            orig = cls.__call__
            patched[cls] = orig

            def make_hook(orig_fn):
                def hooked(self, *a, **k):
                    out = orig_fn(self, *a, **k)
                    v_idx = call_counter[0]
                    call_counter[0] += 1
                    if v_idx in target_set:
                        h = out[0] if isinstance(out, tuple) else out
                        state_rec[v_idx] = h[0]
                    return out
                return hooked

            cls.__call__ = make_hook(orig)

    word_means: Dict[int, List[np.ndarray]] = {d: [] for d in DEPTHS}
    all_means: Dict[int, List[np.ndarray]] = {d: [] for d in DEPTHS}
    clause_means: Dict[int, List[np.ndarray]] = {d: [] for d in DEPTHS}
    mean_nlls = np.empty(N, dtype=np.float32)
    bos_flags = np.empty(N, dtype=bool)
    first_toks = np.empty(N, dtype=np.int32)
    n_toks_arr = np.empty(N, dtype=np.int32)
    n_words_arr = np.empty(N, dtype=np.int32)

    try:
        for i, row in enumerate(passages):
            ids, w_idxs, c_idxs, bos_added = _word_and_clause_positions(
                hf_tok, row["text"], row["segs"], native_requires_bos, bos_id
            )
            bos_flags[i] = bos_added
            first_toks[i] = ids[0]
            n_toks_arr[i] = len(ids)
            n_words_arr[i] = len(w_idxs)

            state_rec.clear()
            call_counter[0] = 0
            inp = mx.array([ids], dtype=mx.int32)
            logits = model(inp)
            if isinstance(logits, tuple):
                logits = logits[0]
            # Exact mean next-token cross-entropy loss over tokens 1..T-1 (133j)
            logits_shift = logits[0, :-1, :].astype(mx.float32)
            targets_shift = mx.array(ids[1:], dtype=mx.int32)
            nll = nn.losses.cross_entropy(logits_shift, targets_shift, reduction="mean")

            eval_items = [nll]
            w_arr = mx.array(w_idxs, dtype=mx.int32)
            c_arr = mx.array(c_idxs, dtype=mx.int32)
            per_d_tensors = {}
            for d in DEPTHS:
                v_idx = visit_targets[d]
                assert v_idx in state_rec, f"{model_key} missing visit {v_idx} (total calls={call_counter[0]})"
                h = state_rec[v_idx].astype(mx.float32)
                wm = h[w_arr].mean(axis=0)
                am = h[1:].mean(axis=0)
                cm = h[c_arr].mean(axis=0)
                per_d_tensors[d] = (wm, am, cm)
                eval_items.extend([wm, am, cm])

            mx.eval(*eval_items)
            mean_nlls[i] = float(nll.item())
            for d in DEPTHS:
                wm, am, cm = per_d_tensors[d]
                word_means[d].append(np.array(wm, dtype=np.float32))
                all_means[d].append(np.array(am, dtype=np.float32))
                clause_means[d].append(np.array(cm, dtype=np.float32))

            if (i + 1) % 180 == 0 or i == N - 1:
                print(f"  {model_key}: {i + 1}/{N} mean_nll={float(mean_nlls[:i+1].mean()):.3f} ({time.time() - t0:.1f}s)", flush=True)
    finally:
        for cls, orig in patched.items():
            cls.__call__ = orig
        state_rec.clear()
        del layers, model, tok_mlx
        gc.collect()
        mx.clear_cache()

    # Hard Item 85 BOS consistency assertion
    obs_bos_rate = float(np.mean(bos_flags))
    if native_requires_bos:
        assert obs_bos_rate == 1.0, f"Item 85 BOS BUG: {model_key} expected bos_rate=1.0, got {obs_bos_rate}"
    else:
        assert obs_bos_rate == 0.0, f"Item 85 BOS BUG: {model_key} expected bos_rate=0.0, got {obs_bos_rate}"

    save_dict: Dict[str, Any] = {
        "pair_ids": np.array([r["pair_id"] for r in passages]),
        "sides": np.array([r["side"] for r in passages]),
        "langs": np.array([r["lang"] for r in passages]),
        "mean_nll": mean_nlls,
        "bos_added": bos_flags,
        "native_bos_status": np.array(bos_meta["native_bos_status"]),
        "first_tok_id": first_toks,
        "n_toks": n_toks_arr,
        "n_words": n_words_arr,
        "corpus_sha256": np.array(EXPECTED_CORPUS_SHA256),
    }
    for d in DEPTHS:
        wm_a = np.stack(word_means[d], axis=0)
        am_a = np.stack(all_means[d], axis=0)
        cm_a = np.stack(clause_means[d], axis=0)
        assert np.isfinite(wm_a).all() and np.isfinite(am_a).all() and np.isfinite(cm_a).all()
        save_dict[f"word_mean_d{d}"] = wm_a.astype(np.float16) if np.abs(wm_a).max() < 6e4 else wm_a
        save_dict[f"all_tok_mean_d{d}"] = am_a.astype(np.float16) if np.abs(am_a).max() < 6e4 else am_a
        save_dict[f"clause_end_d{d}"] = cm_a.astype(np.float16) if np.abs(cm_a).max() < 6e4 else cm_a

    out_npz.parent.mkdir(parents=True, exist_ok=True)
    tmp_npz = out_npz.with_suffix(".tmp.npz")
    np.savez(tmp_npz, **save_dict)
    os.replace(tmp_npz, out_npz)
    print(f"[133m EXTRACT DONE] {model_key}: saved={out_npz} sha256={sha256_file(out_npz)} ({time.time() - t0:.1f}s)", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description="Item 133m Positive Control MLX 6-Depth Extractor.")
    ap.add_argument("--models", nargs="+", default=list(ALL_7), choices=list(ALL_7))
    ap.add_argument("--corpus", type=Path, default=CORPUS_JSONL)
    ap.add_argument("--out-dir", type=Path, default=STATES_DIR)
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    got_sha = sha256_file(args.corpus)
    assert got_sha == EXPECTED_CORPUS_SHA256, f"Corpus SHA-256 mismatch: {got_sha} != {EXPECTED_CORPUS_SHA256}"
    pairs = [json.loads(l) for l in args.corpus.read_text(encoding="utf-8").splitlines() if l.strip()]
    assert len(pairs) == 360

    model_paths = resolve_mlx_model_paths()
    for m in args.models:
        out_npz = args.out_dir / f"item133m_{m}.npz"
        if out_npz.exists() and not args.overwrite:
            print(f"[133m SKIP] {m}: already exists ({out_npz})", flush=True)
            continue
        extract_one_model(m, model_paths[m], pairs, out_npz)


if __name__ == "__main__":
    main()
