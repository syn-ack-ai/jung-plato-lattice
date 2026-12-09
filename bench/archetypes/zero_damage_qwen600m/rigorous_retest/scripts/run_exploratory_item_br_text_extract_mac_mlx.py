#!/usr/bin/env python3
"""AUTHOR'S NOTE 2026-12-09 06:11 PT + 07:04 PT — Item BR (Text Extraction Companion, Apple Silicon MLX):
Extracts word-level last-token hidden states at 30% (primary) and 50% (companion) depth
for the three Mac-extracted Sec 4.1 consensus models under the 07:04 PT disk cascade:
  1. qwen35_9b      : lmstudio-community/Qwen3.5-9B-MLX-8bit (L=32, D=4096, 30%=L9, 50%=L16)
  2. llama31_8b     : meta-llama/Llama-3.1-8B-Instruct@0e9e39f249a1 (bf16 original safetensors,
                      L=32, D=4096, 30%=L9, 50%=L16 + 5 adjacent depths [L7..L11] & [L14..L18]
                      for smoothing control; labeled 'stand-in' for 403 Llama-3.2-3B)
  3. inkling2_mini  : mlx-community/Inkling-2-Mini-4bit@9c0e2960609b (L=24 looped 48 visits,
                      D=2304, 30%=v14, 50%=v24)

Zero stimulus text is stored in git, logs, or committed reports. Reads a transient
chunks_and_spans.json (outside git, SHA-256 verified), saves float32 hidden states to an
out-of-repo .npz + metadata JSON (counts/hashes only), and verifies 100% word alignment
and 100% finite activations.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import platform
import time
from pathlib import Path
from typing import Any

import numpy as np

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")

EXPECTED_LLAMA_REV = "0e9e39f249a16976918f6564b8830bc894c89659"
EXPECTED_INKLING_REV = "9c0e2960609ba7cb40daf92c6f7bf8ed56e1dd62"
EXPECTED_N_CHUNKS = 30
EXPECTED_N_WORDS = 8561

# Exact 0-indexed depth layers matching Sec 4.1: round((d/100) * (n_visits - 1))
MAC_MODEL_SPECS: dict[str, dict[str, Any]] = {
    "qwen35_9b": {
        "repo_id": "lmstudio-community/Qwen3.5-9B-MLX-8bit",
        "quant_note": "MLX 8-bit (cached Mac fallback for 19.31 GB bf16 Qwen/Qwen3.5-9B per 07:04 PT disk cascade)",
        "is_inkling": False,
        "expected_visits": 32,
        "expected_dim": 4096,
        "capture_visits": {"d30": 9, "d50": 16},
    },
    "llama31_8b": {
        "repo_id": f"meta-llama/Llama-3.1-8B-Instruct@{EXPECTED_LLAMA_REV}",
        "quant_note": "bf16 original safetensors via mlx_lm (Mac fallback for 16.06 GB per 07:04 PT disk cascade; stand-in for 403 Llama-3.2-3B)",
        "is_inkling": False,
        "expected_visits": 32,
        "expected_dim": 4096,
        "capture_visits": {
            "d30": 9,
            "d50": 16,
            "s30_0": 7,
            "s30_1": 8,
            "s30_2": 9,
            "s30_3": 10,
            "s30_4": 11,
            "s50_0": 14,
            "s50_1": 15,
            "s50_2": 16,
            "s50_3": 17,
            "s50_4": 18,
        },
    },
    "inkling2_mini": {
        "repo_id": f"mlx-community/Inkling-2-Mini-4bit@{EXPECTED_INKLING_REV}",
        "quant_note": "MLX 4-bit looped 48 visits (Sec 4.1 exact looped-visit extraction at 30%=v14, 50%=v24)",
        "is_inkling": True,
        "expected_visits": 48,
        "expected_dim": 2304,
        "capture_visits": {"d30": 14, "d50": 24},
    },
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def dir_resolved_size_bytes(path: Path) -> int:
    """Total disk size in bytes of files inside a model snapshot directory (following HF symlinks)."""
    tot = 0
    for f in path.rglob("*"):
        if f.is_file():
            tot += int(f.stat().st_size)
    return tot


def atomic_write_json(path: Path, obj: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def _resolve_model_dir(key: str) -> Path:
    hub = Path.home() / ".cache" / "huggingface" / "hub"
    if key == "qwen35_9b":
        p = Path.home() / ".lmstudio" / "models" / "lmstudio-community" / "Qwen3.5-9B-MLX-8bit"
    elif key == "llama31_8b":
        p = hub / "models--meta-llama--Llama-3.1-8B-Instruct" / "snapshots" / EXPECTED_LLAMA_REV
    elif key == "inkling2_mini":
        p = hub / "models--mlx-community--Inkling-2-Mini-4bit" / "snapshots" / EXPECTED_INKLING_REV
    else:
        raise ValueError(f"Unknown Mac model key: {key}")
    assert p.is_dir() and (p / "config.json").is_file(), f"Missing model dir for {key}"
    return p


def _find_mlx_layers(model: Any) -> list[Any]:
    """Locate the transformer decoder layer list across Llama, Qwen3.5 (MM/VLM), and Inkling-2-Mini."""
    candidates = [
        ("layers",),
        ("model", "layers"),
        ("language_model", "model", "layers"),
        ("language_model", "layers"),
        ("model", "language_model", "layers"),
        ("transformer", "h"),
    ]
    for path in candidates:
        cur = model
        ok = True
        for attr in path:
            if hasattr(cur, attr):
                cur = getattr(cur, attr)
            else:
                ok = False
                break
        if ok and isinstance(cur, (list, tuple)) and len(cur) >= 16:
            return list(cur)
    raise RuntimeError(f"Could not locate decoder layers on MLX model {type(model).__name__}")


def map_word_spans_to_last_tokens(
    text: str,
    word_spans: list[list[int]],
    hf_tok: Any,
) -> tuple[list[int], list[int]]:
    """Map each word's [char_start, char_end) span to its exact last subword token index (never BOS/special)."""
    assert getattr(hf_tok, "is_fast", False), "Expected fast HuggingFace tokenizer with offset_mapping"
    enc = hf_tok(text, return_offsets_mapping=True, add_special_tokens=True)
    input_ids = [int(t) for t in enc["input_ids"]]
    offsets = [(int(a), int(b)) for a, b in enc["offset_mapping"]]
    assert len(input_ids) == len(offsets) and len(input_ids) >= 2

    last_toks: list[int] = []
    for cs, ce in word_spans:
        assert 0 <= cs < ce <= len(text), (cs, ce, len(text))
        hit = -1
        for ti, (ts, te) in enumerate(offsets):
            if te <= ts:
                continue  # special token (e.g., BOS (0, 0))
            if ts < ce and te > cs:
                hit = ti
        assert 0 <= hit < len(input_ids), f"Word span ({cs}, {ce}) failed to match any non-special token"
        assert offsets[hit][1] > offsets[hit][0]
        last_toks.append(hit)
    for i in range(len(last_toks) - 1):
        assert last_toks[i] <= last_toks[i + 1], (i, last_toks[i], last_toks[i + 1])
    return input_ids, last_toks


def _extract_one_mlx_model(
    key: str,
    chunks: list[dict[str, Any]],
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    import mlx.core as mx
    from mlx_lm import load as mlx_load
    from transformers import AutoTokenizer

    spec = MAC_MODEL_SPECS[key]
    mdir = _resolve_model_dir(key)
    t0 = time.time()
    print(f"[MAC-MLX] Loading {key} ({spec['repo_id']})...", flush=True)
    model, _ = mlx_load(str(mdir))
    hf_tok = AutoTokenizer.from_pretrained(str(mdir), local_files_only=True)
    layers = _find_mlx_layers(model)
    layer_ids = {id(blk) for blk in layers}
    n_visits_expected = int(spec["expected_visits"])
    dim_expected = int(spec["expected_dim"])

    v_to_tags: dict[int, list[str]] = {}
    for tg, vi in spec["capture_visits"].items():
        v_to_tags.setdefault(int(vi), []).append(tg)

    rec_buf: dict[str, Any] = {}
    visit_ctr = [0]
    patched: dict[type, Any] = {}
    for blk in layers:
        cls = type(blk)
        if cls not in patched:
            orig = cls.__call__
            patched[cls] = orig

            def _make_hook(orig_fn: Any) -> Any:
                def _hooked(self: Any, *a: Any, **k: Any) -> Any:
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

                return _hooked

            cls.__call__ = _make_hook(orig)
    del blk

    out_lists: dict[str, list[np.ndarray]] = {tg: [] for tg in spec["capture_visits"]}
    tok_lens: list[int] = []
    n_bos_chunks = 0
    try:
        for ch in chunks:
            txt = str(ch["text"])
            spans = ch["word_spans"]
            input_ids, last_toks = map_word_spans_to_last_tokens(txt, spans, hf_tok)
            tok_lens.append(len(input_ids))
            if hf_tok.bos_token_id is not None and input_ids[0] == int(hf_tok.bos_token_id):
                n_bos_chunks += 1

            rec_buf.clear()
            visit_ctr[0] = 0
            x = mx.array([input_ids], dtype=mx.int32)
            _ = model(x)
            mx.eval(*rec_buf.values())
            assert visit_ctr[0] == n_visits_expected, (
                f"{key}: observed {visit_ctr[0]} layer visits != expected {n_visits_expected}"
            )
            idx_np = np.asarray(last_toks, dtype=np.int64)
            for tg in spec["capture_visits"]:
                h_arr = np.asarray(rec_buf[tg].astype(mx.float32))
                assert h_arr.ndim == 2 and h_arr.shape == (len(input_ids), dim_expected), (
                    key, tg, h_arr.shape, len(input_ids), dim_expected
                )
                sel = h_arr[idx_np]
                assert np.isfinite(sel).all(), f"Non-finite hidden state in {key}/{tg}"
                out_lists[tg].append(sel)
            rec_buf.clear()
            mx.clear_cache()
    finally:
        for cls, orig in patched.items():
            cls.__call__ = orig
        del model, layers, hf_tok
        gc.collect()
        mx.clear_cache()

    arrays = {f"{key}__{tg}": np.concatenate(out_lists[tg], axis=0).astype(np.float32) for tg in spec["capture_visits"]}
    n_tot = int(arrays[f"{key}__d30"].shape[0])
    sz_b = dir_resolved_size_bytes(mdir)
    rev_str = EXPECTED_LLAMA_REV if key == "llama31_8b" else (EXPECTED_INKLING_REV if key == "inkling2_mini" else "local_lmstudio_snapshot")
    meta = {
        "repo_id": spec["repo_id"],
        "revision": rev_str,
        "config_sha256": sha256_file(mdir / "config.json"),
        "size_bytes": sz_b,
        "size_gb": round(sz_b / 1e9, 3),
        "is_standin_for_llama32_3b": bool(key == "llama31_8b"),
        "quant_note": spec["quant_note"],
        "n_visits": n_visits_expected,
        "hidden_dim": dim_expected,
        "capture_visits": spec["capture_visits"],
        "n_chunks": len(chunks),
        "n_words": n_tot,
        "chunk_tok_len_min": int(min(tok_lens)),
        "chunk_tok_len_median": int(sorted(tok_lens)[len(tok_lens) // 2]),
        "chunk_tok_len_max": int(max(tok_lens)),
        "n_chunks_with_bos": int(n_bos_chunks),
        "elapsed_sec": round(time.time() - t0, 2),
    }
    print(
        f"  [DONE {key}] words={n_tot} D={dim_expected} visits={n_visits_expected} size={meta['size_gb']}GB "
        f"tok_len=[{meta['chunk_tok_len_min']}..{meta['chunk_tok_len_max']}] in {meta['elapsed_sec']}s",
        flush=True,
    )
    return arrays, meta


def mode_self_test() -> None:
    import mlx.core as _mx  # noqa: F401
    from mlx_lm.utils import _get_classes
    from transformers import AutoTokenizer

    # Verify all 3 Mac models exist locally, mlx_lm supports all 3 architectures (incl. inkling2!), & offsets work
    sample = "Alpha beta-gamma, delta's epsilon! Zeta."
    spans = [[0, 5], [6, 16], [18, 25], [26, 33], [35, 39]]
    for key in ("qwen35_9b", "llama31_8b", "inkling2_mini"):
        mdir = _resolve_model_dir(key)
        cfg = json.loads((mdir / "config.json").read_text(encoding="utf-8"))
        m_cls, a_cls = _get_classes(cfg)
        assert m_cls is not None and a_cls is not None, (key, cfg.get("model_type"))
        assert dir_resolved_size_bytes(mdir) > 1e9, f"Unexpectedly small model dir for {key}"
        tok = AutoTokenizer.from_pretrained(str(mdir), local_files_only=True)
        ids, ltoks = map_word_spans_to_last_tokens(sample, spans, tok)
        assert len(ltoks) == len(spans) and all(ltoks[i] < ltoks[i + 1] for i in range(len(ltoks) - 1)), (key, ids, ltoks)
        offs = tok(sample, return_offsets_mapping=True, add_special_tokens=True)["offset_mapping"]
        for (cs, ce), ti in zip(spans, ltoks):
            ts, te = offs[ti]
            assert ts < ce and te > cs, (key, (cs, ce), (ts, te))
    print("SELF_TEST_OK: Item BR Mac MLX extractor (3/3 models & mlx_lm arch classes present, fast offset_mapping verified).")


def mode_run(args: argparse.Namespace) -> None:
    assert platform.system() == "Darwin", "This MLX companion script runs on Apple Silicon macOS."
    t_all = time.time()
    chunks_path = Path(args.chunks_json)
    out_npz = Path(args.out_npz)
    out_meta = Path(args.out_meta)
    assert chunks_path.is_file(), f"Missing chunks manifest: {chunks_path}"
    chunks_sha = sha256_file(chunks_path)
    if args.expected_chunks_sha:
        assert chunks_sha == args.expected_chunks_sha, (chunks_sha, args.expected_chunks_sha)

    payload = json.loads(chunks_path.read_text(encoding="utf-8"))
    chunks = payload["chunks"]
    assert len(chunks) == EXPECTED_N_CHUNKS, len(chunks)
    n_words_manifest = sum(len(c["word_spans"]) for c in chunks)
    assert n_words_manifest == EXPECTED_N_WORDS, n_words_manifest

    all_arrays: dict[str, np.ndarray] = {}
    models_meta: dict[str, Any] = {}
    for key in ("qwen35_9b", "llama31_8b", "inkling2_mini"):
        arrs, meta = _extract_one_mlx_model(key, chunks)
        assert meta["n_words"] == EXPECTED_N_WORDS
        all_arrays.update(arrs)
        models_meta[key] = meta

    out_npz.parent.mkdir(parents=True, exist_ok=True)
    tmp_npz = out_npz.with_suffix(".tmp.npz")
    np.savez(tmp_npz, **all_arrays)
    os.replace(tmp_npz, out_npz)
    npz_sha = sha256_file(out_npz)

    meta_obj = {
        "status": "OK",
        "chunks_sha256": chunks_sha,
        "n_chunks": EXPECTED_N_CHUNKS,
        "n_words": EXPECTED_N_WORDS,
        "npz_sha256": npz_sha,
        "npz_bytes": int(out_npz.stat().st_size),
        "array_shapes": {k: list(v.shape) for k, v in all_arrays.items()},
        "models": models_meta,
        "zero_text_stored": True,
        "elapsed_sec": round(time.time() - t_all, 2),
        "script_sha256": sha256_file(Path(__file__)),
    }
    atomic_write_json(out_meta, meta_obj)
    print(f"[DONE MAC-MLX] {out_npz.name} ({meta_obj['npz_bytes']} B, SHA={npz_sha[:12]}) in {meta_obj['elapsed_sec']}s", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description="Item BR Mac MLX text hidden-state extractor (zero stimulus text stored).")
    ap.add_argument("--mode", choices=("self_test", "run"), required=True)
    ap.add_argument("--chunks-json", default="/tmp/item_br_transient_chunks.json")
    ap.add_argument("--expected-chunks-sha", default="")
    ap.add_argument("--out-npz", default="/tmp/item_br_text_mac.npz")
    ap.add_argument("--out-meta", default="/tmp/item_br_text_mac_meta.json")
    args = ap.parse_args()
    if args.mode == "self_test":
        mode_self_test()
    else:
        mode_run(args)


if __name__ == "__main__":
    main()
