#!/usr/bin/env python3
"""AUTHOR'S NOTE 2026-12-09 06:11 PT + 07:04 PT — Item BR:
Does the Universal Brain encoder carry the JPL shape?
(exploratory, forward-only, zero training, zero paper/ diffs, zero stimulus text stored,
subjects aggregated with zero subject-identifying fields).

Model:
  - facebook/universal-brain-base@dacd78fe5461a94a094c3fbba84858eff74de3a7 (CC-BY-NC-4.0, research only)
    TitanTransformer (depth=12, heads=12, encoder_dim=768), MEG tokenizer 200 Hz, 0.5 s time patches
    (patch_size=100), MNI MegChannelPositions (xyz + direction + coil class).

Dataset & Pretraining Contamination Audit (07:04 PT):
  - Gwilliams 2023 MEG-MASC (osf.io/ag3kj + h2tzn, BIDS 1.6.0, 27 subjects total, 4 stories).
  - Read-only inspection of universal_brain/configs/meg.yaml and NeuralBench split files confirmed:
      * Gwilliams2022Neural WAS included in universal-brain-base pretraining
        (datasets.base.studies.gwilliams, 95/5 timeline split; only sub-20 excluded for rotated digitization).
      * neuralbench_test_steps("meg", "Gwilliams2022Neural") == {} (0 strictly held-out subjects < 10).
  - Per 07:04 PT branching rule: fetch deterministic sorted first 12 subjects (ses-0, all 4 stories),
    compute all labels on the 12 with a CONTAMINATION flag on EVERY label, report the 0-subject
    strictly held-out subset explicitly, and note that contamination favours Llama in
    BR_SHARED_BEYOND_TARGET and inflates BR_SIGNAL and BR_ENCODER_ADDS.

Text Side (Sec 4.1 five consensus families, identical 30-chunk audio-segment context chunking,
each word's last-token state at 30% [primary] and 50% [companion] depth):
  - gemma4_e4b    : google/gemma-4-E4B@11b8250ef59e (bf16 base on CUDA; L=42, 30%=L12, 50%=L20;
                    gemma-4-E4B-it not approved / not downloaded)
  - mistral7b     : mistralai/Mistral-7B-Instruct-v0.3@c170c708c41d (bf16 on CUDA; L=32, 30%=L9, 50%=L16)
  - qwen35_9b     : lmstudio-community/Qwen3.5-9B-MLX-8bit (Mac MLX fallback per 07:04 PT disk cascade; L=32, 30%=L9, 50%=L16)
  - llama31_8b    : meta-llama/Llama-3.1-8B-Instruct@0e9e39f249a1 (bf16 via Mac mlx_lm per disk cascade;
                    L=32, 30%=L9, 50%=L16 + 5 adjacent depths [L7..L11] & [L14..L18] smoothing control;
                    LABELED 'stand-in' everywhere because meta-llama/Llama-3.2-3B returned 403 Forbidden)
  - inkling2_mini : mlx-community/Inkling-2-Mini-4bit@9c0e2960609b (Mac MLX 48 looped visits; 30%=v14, 50%=v24)

Official Labels (30% primary, 50% reported; 95% paired bootstrap CI over 12 subjects excluding 0 past 1e-12;
ALL labels carry CONTAMINATION = True):
  - BR_SIGNAL              : encoder C5 R^2 - 20-shift circular null R^2 > 0
  - BR_SHARED_BEYOND_TARGET: encoder C4 (without Llama) R^2 - encoder Llama (stand-in) R^2 > 0
  - BR_ENCODER_ADDS        : encoder C5 R^2 - raw-signal PCA-768 baseline C5 R^2 > 0

Blind Referee Predictions (verbatim from AUTHOR'S NOTE 2026-12-09 06:11 PT):
  - BR-P1: BR_SIGNAL.
  - BR-P2 (low confidence): BR_SHARED_BEYOND_TARGET.
  - BR-P3 (low confidence): BR_ENCODER_ADDS.
"""
from __future__ import annotations

import argparse
import ast
import csv
import difflib
import gc
import hashlib
import importlib.metadata
import json
import math
import os
import platform
import re
import shutil
import time
from pathlib import Path
from typing import Any

import numpy as np

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")

SCRIPT_DIR = Path(__file__).resolve().parent
EVAL_SCHEMA_VERSION = "item_br_universal_brain_jpl_shape_v1_0611_0704pt"

EXPECTED_UBRAIN_REV = "dacd78fe5461a94a094c3fbba84858eff74de3a7"
EXPECTED_GEMMA4_E4B_REV = "11b8250ef59eb3ebc5dae7b21144d7b84f2c06dd"
EXPECTED_MISTRAL_REV = "c170c708c41dac9275d15a8fff4eca08d52bab71"
EXPECTED_LLAMA_REV = "0e9e39f249a16976918f6564b8830bc894c89659"
EXPECTED_INKLING_REV = "9c0e2960609ba7cb40daf92c6f7bf8ed56e1dd62"

STORY_SPECS: tuple[tuple[int, str], ...] = (
    (0, "lw1"),
    (1, "cable_spool_fort"),
    (2, "easy_money"),
    (3, "the_black_willow"),
)
N_STORIES = 4
N_SUBJECTS = 12
EXPECTED_N_CHUNKS = 30
EXPECTED_N_WORDS = 8561
EXPECTED_STORY_WORD_COUNTS: tuple[int, ...] = (668, 1503, 2637, 3753)

FAMILIES_5: tuple[str, ...] = ("gemma4_e4b", "qwen35_9b", "llama31_8b_standin", "mistral7b", "inkling2_mini")
FAMILIES_4_NO_LLAMA: tuple[str, ...] = ("gemma4_e4b", "qwen35_9b", "mistral7b", "inkling2_mini")
DEPTHS: tuple[str, ...] = ("d30", "d50")

PCA_TEXT_K = 256
GPA_ROUNDS = 10
PCA_RAW_K = 768
TOP_PC_COMPANION_K = 32
WINDOW_SEC = 8.0
PATCH_SEC = 0.5
HALF_PATCH_SHIFT_SEC = 0.25
WORD_WIN_LO_SEC = 0.20
WORD_WIN_HI_SEC = 0.60
RAW_WIN_DUR_SEC = 0.40
N_CIRC_SHIFTS = 20
MIN_CIRC_SHIFT_SEC = 30.0
MNE_CPUS_SAFE = 4
UBRAIN_MAX_BATCH_WINDOWS = 8

RIDGE_ALPHAS: np.ndarray = np.logspace(0.0, 9.0, 19, dtype=np.float64)
BOOT_REPS = 10_000
CI_ZERO_TOL = 1e-12

# Fresh unused seeds from Disjoint Seed Registry (Y=20262891..93, BR reserved 20262894..99, KD=20262900..01)
SEED_BR_BOOT = 20262894
SEED_BR_UNIT = 20262895

# Verbatim blind referee predictions (AUTHOR'S NOTE 2026-12-09 06:11 PT)
REFEREE_PREDICTIONS_VERBATIM: dict[str, dict[str, str]] = {
    "BR-P1": {"verbatim": "BR-P1: BR_SIGNAL.", "confidence": "standard"},
    "BR-P2": {"verbatim": "BR-P2 (low confidence): BR_SHARED_BEYOND_TARGET.", "confidence": "low"},
    "BR-P3": {"verbatim": "BR-P3 (low confidence): BR_ENCODER_ADDS.", "confidence": "low"},
}

CONTAMINATION_NOTE = (
    "CONTAMINATION=True: Gwilliams2022Neural (Gwilliams 2023 MEG-MASC) was included in "
    "facebook/universal-brain-base pretraining (configs/meg.yaml datasets.base.studies.gwilliams, "
    "95/5 timeline split, only one subject excluded for rotated head digitization), and NeuralBench holds "
    "out 0 MEG-MASC subjects (neuralbench_test_steps == {}). Per 07:04 PT, all labels are computed on "
    "the deterministic first 12 subjects with a CONTAMINATION flag on every label and the 0-subject "
    "strictly held-out subset reported separately. Contamination favours Llama in BR_SHARED_BEYOND_TARGET "
    "and inflates BR_SIGNAL and BR_ENCODER_ADDS."
)


def default_data_root() -> Path:
    return Path.home() / "systemone" / "saved_livesync_ckpts" / "item_br_data"


def default_report_path() -> Path:
    return SCRIPT_DIR.parent / "v4_reasoning_unlock" / "exploratory_item_br_universal_brain_jpl_report.json"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def dir_resolved_size_bytes(path: Path) -> int:
    """Total disk size in bytes of files inside a directory (following HF symlinks)."""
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


def _assert_br_report_clean(payload_str: str, tag: str = "item_br_report") -> None:
    """Enforce privacy firewall, zero subject-identifying fields, and zero leaked local paths."""
    home_s = str(Path.home())
    forbidden_lits = [
        "/".join(("", "home", "")),
        "/".join(("", "Users", "")),
        home_s,
        ".".join(("192", "168", "")),
        "participant_id",
    ]
    for lit in forbidden_lits:
        if lit and lit in payload_str:
            raise AssertionError(f"PRIVACY_LEAK ({tag}): forbidden token detected")
    # Forbid ANY BIDS subject ID (sub-<digits>) anywhere in committed JSON report
    m_sub = re.search(r"\bsub-\d+\b", payload_str)
    if m_sub:
        raise AssertionError(f"SUBJECT_ID_LEAK ({tag}): found {m_sub.group(0)!r}")


def _subject_ids_12() -> list[str]:
    return [f"sub-{i:02d}" for i in range(1, N_SUBJECTS + 1)]


def _normalize_word(w: str) -> str:
    return re.sub(r"[^a-z0-9]", "", w.lower())


def build_transient_chunks_manifest(meg_root: Path, out_json: Path) -> dict[str, Any]:
    """Build deterministic 30-chunk text+span manifest from MEG-MASC produced transcripts + events.tsv.
    Written strictly OUTSIDE git; returns counts/SHA summary only (zero stimulus text in summary).
    """
    assert "jpl_stepb" not in str(out_json.resolve()), "HARD_BLOCK: transient stimulus manifest must live outside git!"
    subjs = _subject_ids_12()
    chunks: list[dict[str, Any]] = []
    story_ids_all: list[int] = []
    cond_counts: dict[str, int] = {}
    story_word_counts: list[int] = []
    story_seq_hashes: list[str] = []
    chunk_char_lens: list[int] = []
    chunk_word_counts: list[int] = []

    for task_idx, stem in STORY_SPECS:
        # Verify 12/12 subjects share the exact identical ordered word sequence
        ref_ev_by_sid: dict[int, list[tuple[int, int, str, str]]] = {}
        ref_seq: list[tuple[int, int, int, str, str]] = []
        for s_i, sub in enumerate(subjs):
            ev_p = meg_root / sub / "ses-0" / "meg" / f"{sub}_ses-0_task-{task_idx}_events.tsv"
            assert ev_p.is_file(), f"Missing events TSV: {ev_p}"
            seq_i: list[tuple[int, int, int, str, str]] = []
            by_sid_i: dict[int, list[tuple[int, int, str, str]]] = {}
            with open(ev_p, newline="", encoding="utf-8-sig") as f:
                for row in csv.DictReader(f, delimiter="\t"):
                    d = ast.literal_eval(row["trial_type"])
                    if d.get("kind") == "word":
                        sid = int(d["sound_id"])
                        sq = int(d["sequence_id"])
                        wi = int(d["word_index"])
                        cond = str(d.get("condition", ""))
                        word = str(d["word"])
                        seq_i.append((sid, sq, wi, cond, word))
                        by_sid_i.setdefault(sid, []).append((sq, wi, cond, word))
            if s_i == 0:
                ref_seq = seq_i
                ref_ev_by_sid = by_sid_i
            else:
                assert seq_i == ref_seq, f"Word sequence mismatch on task-{task_idx} subject index {s_i}"

        # Assert raw events.tsv row order == sorted(sound_id) flattened order (zero permutation vs onsets!)
        flat_sorted = [(sid, sq, wi, cond, w) for sid in sorted(ref_ev_by_sid) for (sq, wi, cond, w) in ref_ev_by_sid[sid]]
        assert flat_sorted == ref_seq, f"task-{task_idx}: events.tsv is not ordered by sorted(sound_id)!"
        seq_hash = hashlib.sha256(json.dumps([(sid, sq, wi) for sid, sq, wi, _, _ in ref_seq]).encode("utf-8")).hexdigest()
        story_seq_hashes.append(seq_hash)

        story_n = 0
        for sid in sorted(ref_ev_by_sid):
            txt_p = meg_root / "stimuli" / "text_with_wordlists" / f"{stem}_produced_{sid}.txt"
            assert txt_p.is_file(), f"Missing produced transcript: {txt_p}"
            txt = txt_p.read_text(encoding="utf-8-sig")
            p_spans: list[tuple[int, int, str]] = []
            for m in re.finditer(r"[A-Za-z0-9'\-]+", txt):
                cs, ce = m.start(), m.end()
                raw_tok = txt[cs:ce]
                # Trim leading/trailing non-alphanumeric chars (e.g. quotes/hyphens) while keeping internal ones
                while cs < ce and not txt[cs].isalnum():
                    cs += 1
                while ce > cs and not txt[ce - 1].isalnum():
                    ce -= 1
                if cs >= ce:
                    cs, ce = m.start(), m.end()
                p_spans.append((cs, ce, _normalize_word(raw_tok)))
            p_norm = [x[2] for x in p_spans]
            ev_list = ref_ev_by_sid[sid]
            e_norm = [_normalize_word(x[3]) for x in ev_list]

            sm = difflib.SequenceMatcher(None, e_norm, p_norm, autojunk=False)
            dp_map: dict[int, int] = {}
            for a, b, sz in sm.get_matching_blocks():
                for k in range(sz):
                    dp_map[a + k] = b + k
            assert len(dp_map) == len(e_norm), (
                f"Alignment failed on {stem} sid={sid}: {len(dp_map)}/{len(e_norm)}"
            )

            word_spans = [[int(p_spans[dp_map[i]][0]), int(p_spans[dp_map[i]][1])] for i in range(len(e_norm))]
            for i in range(len(word_spans) - 1):
                assert word_spans[i][1] <= word_spans[i + 1][0], (stem, sid, i)
            for _, _, cond, _ in ev_list:
                cond_counts[cond] = cond_counts.get(cond, 0) + 1
            chunks.append({
                "task_idx": task_idx,
                "story_stem": stem,
                "sound_id": sid,
                "text": txt,
                "word_spans": word_spans,
            })
            story_ids_all.extend([task_idx] * len(word_spans))
            story_n += len(word_spans)
            chunk_char_lens.append(len(txt))
            chunk_word_counts.append(len(word_spans))
        story_word_counts.append(story_n)

    assert len(chunks) == EXPECTED_N_CHUNKS, len(chunks)
    assert tuple(story_word_counts) == EXPECTED_STORY_WORD_COUNTS, story_word_counts
    assert len(story_ids_all) == EXPECTED_N_WORDS

    payload = {
        "n_chunks": len(chunks),
        "n_words": len(story_ids_all),
        "story_word_counts": story_word_counts,
        "story_seq_hashes": story_seq_hashes,
        "story_ids": story_ids_all,
        "condition_counts": cond_counts,
        "chunks": chunks,
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_json.with_suffix(".tmp.json")
    tmp.write_text(json.dumps(payload), encoding="utf-8")
    os.replace(tmp, out_json)
    csha = sha256_file(out_json)
    return {
        "chunks_sha256": csha,
        "n_chunks": len(chunks),
        "n_words": len(story_ids_all),
        "story_word_counts": story_word_counts,
        "condition_counts": cond_counts,
        "chunk_char_len_min": int(min(chunk_char_lens)),
        "chunk_char_len_max": int(max(chunk_char_lens)),
        "chunk_words_min": int(min(chunk_word_counts)),
        "chunk_words_max": int(max(chunk_word_counts)),
        "all_12_subjects_identical_word_sequence": True,
        "global_dp_alignment_rate": 1.0,
    }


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
                continue
            if ts < ce and te > cs:
                hit = ti
        assert 0 <= hit < len(input_ids), f"Word span ({cs}, {ce}) unmatched"
        assert offsets[hit][1] > offsets[hit][0]
        last_toks.append(hit)
    for i in range(len(last_toks) - 1):
        assert last_toks[i] <= last_toks[i + 1], (i, last_toks[i], last_toks[i + 1])
    return input_ids, last_toks


def _extract_hf_cuda_model(
    key: str,
    snap_dir: Path,
    repo_id: str,
    capture_layers: dict[str, int],
    expected_layers: int,
    expected_dim: int,
    chunks: list[dict[str, Any]],
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Extract word-level last-token hidden states on CUDA (bf16, TF32=False), unloading cleanly afterwards."""
    import torch
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

    t0 = time.time()
    print(f"[CUDA-TEXT] Loading {key} ({repo_id})...", flush=True)
    assert torch.backends.cuda.matmul.allow_tf32 is False and torch.backends.cudnn.allow_tf32 is False
    cfg = AutoConfig.from_pretrained(str(snap_dir), local_files_only=True)
    tok = AutoTokenizer.from_pretrained(str(snap_dir), local_files_only=True)
    arch_list = list(getattr(cfg, "architectures", []) or [])
    if any("ConditionalGeneration" in a for a in arch_list):
        from transformers import AutoModelForImageTextToText

        model = AutoModelForImageTextToText.from_pretrained(
            str(snap_dir), dtype=torch.bfloat16, local_files_only=True,
        ).to("cuda")
    else:
        model = AutoModelForCausalLM.from_pretrained(
            str(snap_dir), dtype=torch.bfloat16, local_files_only=True,
        ).to("cuda")
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    del p

    # Locate text decoder layers cleanly across Gemma4ForConditionalGeneration and MistralForCausalLM
    lm = None
    for path in (("model", "language_model"), ("language_model", "model"), ("language_model",), ("model",)):
        cur = model
        ok = True
        for attr in path:
            if hasattr(cur, attr):
                cur = getattr(cur, attr)
            else:
                ok = False
                break
        if ok and hasattr(cur, "layers"):
            lm = cur
            break
    del cur
    assert lm is not None and len(lm.layers) == expected_layers, (key, len(lm.layers) if lm is not None else None, expected_layers)

    captured: dict[str, Any] = {}
    hooks = []
    for tg, li in capture_layers.items():
        def _make_hk(tag_name: str):
            def _hk(_mod: Any, _inp: Any, out: Any) -> None:
                h = out[0] if isinstance(out, tuple) else out
                captured[tag_name] = h[0].detach().to(torch.float32).cpu().numpy()

            return _hk

        hooks.append(lm.layers[int(li)].register_forward_hook(_make_hk(tg)))

    out_lists: dict[str, list[np.ndarray]] = {tg: [] for tg in capture_layers}
    tok_lens: list[int] = []
    n_bos = 0
    dev = next(model.parameters()).device
    try:
        with torch.inference_mode():
            for ch in chunks:
                txt = str(ch["text"])
                spans = ch["word_spans"]
                input_ids, last_toks = map_word_spans_to_last_tokens(txt, spans, tok)
                tok_lens.append(len(input_ids))
                if tok.bos_token_id is not None and input_ids[0] == int(tok.bos_token_id):
                    n_bos += 1
                captured.clear()
                inp_t = torch.tensor([input_ids], dtype=torch.long, device=dev)
                out_lm = lm(input_ids=inp_t, use_cache=False)
                del out_lm, inp_t
                idx_np = np.asarray(last_toks, dtype=np.int64)
                for tg in capture_layers:
                    h_arr = captured[tg]
                    assert h_arr.shape == (len(input_ids), expected_dim), (key, tg, h_arr.shape, len(input_ids), expected_dim)
                    sel = h_arr[idx_np]
                    assert np.isfinite(sel).all(), f"Non-finite hidden state in {key}/{tg}"
                    out_lists[tg].append(sel)
                captured.clear()
    finally:
        for hk in hooks:
            hk.remove()
        if hooks:
            del hk
        del hooks, lm, model, tok, cfg
        gc.collect()
        torch.cuda.synchronize()
        torch.cuda.empty_cache()

    resid_mb = round(torch.cuda.memory_allocated(dev) / (1024.0 * 1024.0), 2)
    assert resid_mb < 128.0, f"Post-unload VRAM leak after {key}: {resid_mb} MB"
    arrays = {tg: np.concatenate(out_lists[tg], axis=0).astype(np.float32) for tg in capture_layers}
    n_tot = int(arrays["d30"].shape[0])
    sz_b = dir_resolved_size_bytes(snap_dir)
    meta = {
        "repo_id": repo_id,
        "revision": snap_dir.name,
        "size_bytes": sz_b,
        "size_gb": round(sz_b / 1e9, 3),
        "n_layers": expected_layers,
        "hidden_dim": expected_dim,
        "capture_layers": capture_layers,
        "n_chunks": len(chunks),
        "n_words": n_tot,
        "chunk_tok_len_min": int(min(tok_lens)),
        "chunk_tok_len_median": int(sorted(tok_lens)[len(tok_lens) // 2]),
        "chunk_tok_len_max": int(max(tok_lens)),
        "n_chunks_with_bos": int(n_bos),
        "post_unload_vram_mb": resid_mb,
        "elapsed_sec": round(time.time() - t0, 2),
    }
    print(
        f"  [DONE {key}] words={n_tot} D={expected_dim} tok_len=[{meta['chunk_tok_len_min']}..{meta['chunk_tok_len_max']}] "
        f"vram_after={resid_mb:.2f}MB in {meta['elapsed_sec']}s",
        flush=True,
    )
    return arrays, meta


# ==== Exact Fold-Isolated PCA-256, 10-Round GPA, Effective Rank & Similarity ====

def fit_pca_k_train_apply_all(
    X: np.ndarray,
    train_mask: np.ndarray,
    k: int = PCA_TEXT_K,
) -> tuple[np.ndarray, dict[str, float]]:
    """Exact centered covariance PCA-k fit strictly on train_mask, unit-RMS standardized on train_mask."""
    X64 = np.asarray(X, dtype=np.float64)
    X_tr = X64[train_mask]
    n_tr, d = X_tr.shape
    assert k <= min(n_tr, d), (k, n_tr, d)
    mu = X_tr.mean(axis=0, keepdims=True)
    Xc_tr = X_tr - mu
    cov = (Xc_tr.T @ Xc_tr) / float(n_tr)
    cov = 0.5 * (cov + cov.T)
    evals, evecs = np.linalg.eigh(cov)
    idx = np.argsort(evals)[::-1]
    evals = np.maximum(evals[idx], 0.0)
    V = evecs[:, idx[:k]]
    Z_all = (X64 - mu) @ V
    rms = max(1e-12, float(np.sqrt(np.mean(Z_all[train_mask] ** 2))))
    Z_all = Z_all / rms
    var_kept = float(evals[:k].sum() / max(evals.sum(), 1e-12))
    return Z_all, {"var_kept_k": var_kept, "rms_tr": rms}


def fit_procrustes(A: np.ndarray, B: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Orthogonal Procrustes + global Frobenius scale + shift mapping A -> B (matches Sec 4.1)."""
    A = np.asarray(A, dtype=np.float64)
    B = np.asarray(B, dtype=np.float64)
    ma = A.mean(axis=0, keepdims=True)
    mb = B.mean(axis=0, keepdims=True)
    Ac = A - ma
    Bc = B - mb
    U, _, Vt = np.linalg.svd(Bc.T @ Ac, full_matrices=False)
    R = U @ Vt
    s = float(np.linalg.norm(Bc, "fro") / max(1e-12, np.linalg.norm(Ac @ R.T, "fro")))
    return ma, mb, R, s


def apply_procrustes(A: np.ndarray, params: tuple[np.ndarray, np.ndarray, np.ndarray, float]) -> np.ndarray:
    ma, mb, R, s = params
    return mb + s * ((np.asarray(A, dtype=np.float64) - ma) @ R.T)


def fit_gpa_consensus_train_apply_all(
    Z_all_list: list[np.ndarray],
    train_mask: np.ndarray,
    n_rounds: int = GPA_ROUNDS,
) -> tuple[np.ndarray, list[np.ndarray]]:
    """10-round equal-weight GPA strictly fitted on train_mask, orthogonally PC-canonicalized on train_mask,
    and applied identically to all rows.

    Orthogonal PC-canonicalization (`C_std @ V_c`, where `V_c` diagonalizes train covariance in descending
    variance order) preserves unit-RMS, variance-weighted R^2, top-32-PC R^2, effective rank (PR), and
    5-component similarity identically while eliminating family-order dependence and non-diagonal
    coordinate-rotation inflation of unweighted dim_mean_r2 vs PC-diagonalized single families.
    """
    Z_tr_list = [Z[train_mask] for Z in Z_all_list]
    C = Z_tr_list[0].copy()
    for _ in range(n_rounds):
        al = [apply_procrustes(Z, fit_procrustes(Z, C)) for Z in Z_tr_list]
        C = np.mean(al, axis=0)
        C = C - C.mean(axis=0, keepdims=True)
        C = C / max(1e-12, float(np.sqrt(np.mean(C ** 2))))
    maps = [fit_procrustes(Z, C) for Z in Z_tr_list]
    aligned_all = [apply_procrustes(Z, m) for Z, m in zip(Z_all_list, maps)]
    C_all = np.mean(aligned_all, axis=0)
    mu_tr = C_all[train_mask].mean(axis=0, keepdims=True)
    rms_tr = max(1e-12, float(np.sqrt(np.mean((C_all[train_mask] - mu_tr) ** 2))))
    C_std = (C_all - mu_tr) / rms_tr
    # Orthogonal PC-canonicalization strictly on train_mask
    C_tr = C_std[train_mask]
    cov_tr = (C_tr.T @ C_tr) / float(len(C_tr))
    cov_tr = 0.5 * (cov_tr + cov_tr.T)
    ev_c, V_c = np.linalg.eigh(cov_tr)
    V_c = V_c[:, np.argsort(ev_c)[::-1]]
    C_canon = C_std @ V_c
    return C_canon, aligned_all


def effective_rank_participation_ratio(Z: np.ndarray) -> float:
    """Participation ratio (sum(lambda_i))^2 / sum(lambda_i^2) of centered sample covariance eigenvalues."""
    Z64 = np.asarray(Z, dtype=np.float64)
    Zc = Z64 - Z64.mean(axis=0, keepdims=True)
    cov = (Zc.T @ Zc) / float(max(len(Zc), 1))
    cov = 0.5 * (cov + cov.T)
    ev = np.maximum(np.linalg.eigvalsh(cov), 0.0)
    s1 = float(ev.sum())
    s2 = float((ev ** 2).sum())
    return (s1 * s1) / max(s2, 1e-30)


def mean_pairwise_similarity_components(
    aligned_views: list[np.ndarray],
    mask: np.ndarray,
) -> dict[str, float]:
    """Mean off-diagonal pairwise similarity across the averaged GPA-aligned components on mask."""
    M = len(aligned_views)
    assert M >= 2
    sub = [np.asarray(v[mask], dtype=np.float64) for v in aligned_views]
    # Center each view on mask for Frobenius / Pearson similarity
    sub_c = [x - x.mean(axis=0, keepdims=True) for x in sub]
    row_cos_pairs: list[float] = []
    frob_cos_pairs: list[float] = []
    for i in range(M):
        ni = np.linalg.norm(sub[i], axis=1).clip(min=1e-12)
        fi = max(float(np.linalg.norm(sub_c[i], "fro")), 1e-12)
        for j in range(i + 1, M):
            nj = np.linalg.norm(sub[j], axis=1).clip(min=1e-12)
            rc = float(np.mean(np.sum(sub[i] * sub[j], axis=1) / (ni * nj)))
            fj = max(float(np.linalg.norm(sub_c[j], "fro")), 1e-12)
            fc = float(np.sum(sub_c[i] * sub_c[j]) / (fi * fj))
            row_cos_pairs.append(rc)
            frob_cos_pairs.append(fc)
    return {
        "n_pairs": len(row_cos_pairs),
        "mean_sample_cosine": float(np.mean(row_cos_pairs)),
        "mean_frob_pearson_cosine": float(np.mean(frob_cos_pairs)),
    }


def top_k_basis_from_train(Y_tr: np.ndarray, k: int = TOP_PC_COMPANION_K) -> np.ndarray:
    """Top-k right singular vectors of centered Y_tr (strictly from training stories)."""
    Yc = np.asarray(Y_tr, dtype=np.float64) - np.asarray(Y_tr, dtype=np.float64).mean(axis=0, keepdims=True)
    cov = (Yc.T @ Yc) / float(len(Yc))
    cov = 0.5 * (cov + cov.T)
    ev, V = np.linalg.eigh(cov)
    idx = np.argsort(ev)[::-1][:k]
    return V[:, idx]


def compute_r2_bundle(Y_true: np.ndarray, Y_pred: np.ndarray, V_top32: np.ndarray) -> dict[str, float]:
    """Compute primary dim-averaged R^2 plus variance-weighted R^2 and top-32-PC R^2."""
    yt = np.asarray(Y_true, dtype=np.float64)
    yp = np.asarray(Y_pred, dtype=np.float64)
    ybar = yt.mean(axis=0, keepdims=True)
    sse = np.sum((yt - yp) ** 2, axis=0)
    sst = np.sum((yt - ybar) ** 2, axis=0)
    valid = sst > 1e-12
    assert np.all(valid), "Zero-variance target dimension in held-out story!"
    dim_r2 = float(np.mean(1.0 - sse / sst))
    vw_r2 = float(1.0 - np.sum(sse) / np.sum(sst))

    yt32 = yt @ V_top32
    yp32 = yp @ V_top32
    ybar32 = yt32.mean(axis=0, keepdims=True)
    sse32 = np.sum((yt32 - yp32) ** 2, axis=0)
    sst32 = np.sum((yt32 - ybar32) ** 2, axis=0)
    top32_r2 = float(np.mean(1.0 - sse32 / np.maximum(sst32, 1e-12)))
    return {
        "dim_mean_r2": dim_r2,
        "var_weighted_r2": vw_r2,
        "top32_pc_r2": top32_r2,
    }


def _fit_eigh_ridge_multi_alpha_eval(
    X_tr: np.ndarray,
    Y_tr_dict: dict[str, np.ndarray],
    X_val: np.ndarray,
    Y_val_dict: dict[str, np.ndarray],
    alphas: np.ndarray,
) -> dict[str, np.ndarray]:
    """Exact D x D eigendecomposition multi-alpha Ridge (with intercept) scoring dim-mean R^2.
    For N_tr >> D (e.g. 6500 x 768), eigh(Xs_tr.T @ Xs_tr) is ~50x faster than full SVD and exact to <1e-11.
    """
    mu_x = X_tr.mean(axis=0, keepdims=True)
    Xc_tr = X_tr - mu_x
    rms_x = max(1e-12, float(np.sqrt(np.mean(Xc_tr ** 2))))
    Xs_tr = Xc_tr / rms_x
    Xs_val = (X_val - mu_x) / rms_x

    xtx = Xs_tr.T @ Xs_tr
    xtx = 0.5 * (xtx + xtx.T)
    evals, V = np.linalg.eigh(xtx)
    evals = np.maximum(evals, 0.0)
    Xv_V = Xs_val @ V  # (N_val, D)
    inv_filt = 1.0 / (evals[None, :] + alphas[:, None])  # (A, D)

    scores: dict[str, np.ndarray] = {}
    for tk, Y_tr in Y_tr_dict.items():
        Y_val = Y_val_dict[tk]
        mu_y = Y_tr.mean(axis=0, keepdims=True)
        Vt_XtY = V.T @ (Xs_tr.T @ (Y_tr - mu_y))  # (D, K)
        ybar_val = Y_val.mean(axis=0, keepdims=True)
        sst = np.sum((Y_val - ybar_val) ** 2, axis=0)
        sc = np.empty(len(alphas), dtype=np.float64)
        for ai in range(len(alphas)):
            Y_hat = (Xv_V * inv_filt[ai][None, :]) @ Vt_XtY + mu_y
            sse = np.sum((Y_val - Y_hat) ** 2, axis=0)
            sc[ai] = float(np.mean(1.0 - sse / np.maximum(sst, 1e-12)))
        scores[tk] = sc
    return scores


def fit_and_eval_ridge_outer_fold(
    X_all: np.ndarray,
    story_ids: np.ndarray,
    held_story: int,
    Y_fold_dict: dict[str, np.ndarray],
    V32_fold_dict: dict[str, np.ndarray],
    alphas: np.ndarray = RIDGE_ALPHAS,
) -> tuple[dict[str, dict[str, float]], dict[str, float]]:
    """Nested inner leave-one-story-out CV on the 3 training stories -> refit -> score held_story.
    Accepts targets across multiple depths jointly so design-matrix decompositions run only once.
    """
    tr_stories = [s for s in range(N_STORIES) if s != held_story]
    tkeys = list(Y_fold_dict.keys())
    inner_sum = {tk: np.zeros(len(alphas), dtype=np.float64) for tk in tkeys}
    inner_w = 0.0

    # 3-fold inner leave-one-story-out CV on training stories (word-weighted across inner validation stories)
    for val_s in tr_stories:
        in_tr_mask = (story_ids != held_story) & (story_ids != val_s)
        in_val_mask = story_ids == val_s
        w_val = float(np.sum(in_val_mask))
        Y_in_tr = {tk: Y_fold_dict[tk][in_tr_mask] for tk in tkeys}
        Y_in_val = {tk: Y_fold_dict[tk][in_val_mask] for tk in tkeys}
        sc_map = _fit_eigh_ridge_multi_alpha_eval(X_all[in_tr_mask], Y_in_tr, X_all[in_val_mask], Y_in_val, alphas)
        for tk in tkeys:
            inner_sum[tk] += w_val * sc_map[tk]
        inner_w += w_val

    best_alpha: dict[str, float] = {}
    for tk in tkeys:
        best_idx = int(np.argmax(inner_sum[tk] / max(inner_w, 1.0)))
        best_alpha[tk] = float(alphas[best_idx])

    # Refit on all 3 training stories with ONE D x D eigendecomposition, evaluate on held_story
    tr_mask = story_ids != held_story
    te_mask = story_ids == held_story
    X_tr = X_all[tr_mask]
    X_te = X_all[te_mask]
    mu_x = X_tr.mean(axis=0, keepdims=True)
    Xc_tr = X_tr - mu_x
    rms_x = max(1e-12, float(np.sqrt(np.mean(Xc_tr ** 2))))
    Xs_tr = Xc_tr / rms_x
    Xs_te = (X_te - mu_x) / rms_x

    xtx = Xs_tr.T @ Xs_tr
    xtx = 0.5 * (xtx + xtx.T)
    evals, V = np.linalg.eigh(xtx)
    evals = np.maximum(evals, 0.0)
    Xt_V = Xs_te @ V

    out_metrics: dict[str, dict[str, float]] = {}
    for tk in tkeys:
        a_opt = best_alpha[tk]
        Y_tr = Y_fold_dict[tk][tr_mask]
        Y_te = Y_fold_dict[tk][te_mask]
        mu_y = Y_tr.mean(axis=0, keepdims=True)
        Vt_XtY = V.T @ (Xs_tr.T @ (Y_tr - mu_y))
        inv_filt = 1.0 / (evals + a_opt)
        Y_hat = (Xt_V * inv_filt[None, :]) @ Vt_XtY + mu_y
        out_metrics[tk] = compute_r2_bundle(Y_te, Y_hat, V32_fold_dict[tk])
    return out_metrics, best_alpha


def fit_raw_pca_gram_train_apply_all(
    X_raw_f32: np.ndarray,
    train_mask: np.ndarray,
    k: int = PCA_RAW_K,
    dev: Any | None = None,
) -> tuple[np.ndarray, float]:
    """Exact PCA-k on high-D raw MEG windows (N x 16640) via centered Gram matrix K = Xc_tr @ Xc_tr.T.
    Strictly fitted on train_mask, with both train and held-out projected through identical V (TF32=False on CUDA).
    """
    import torch

    use_dev = dev if dev is not None else torch.device("cpu")
    X_t = torch.from_numpy(np.asarray(X_raw_f32, dtype=np.float32))
    tr_idx = np.flatnonzero(train_mask)
    te_idx = np.flatnonzero(~train_mask)
    X_tr = X_t[tr_idx].to(use_dev)
    mu = X_tr.mean(dim=0, keepdim=True)
    Xc_tr = X_tr - mu
    del X_tr
    # Exact Gram matrix (N_tr x N_tr) in fp32 (TF32 disabled -> exact IEEE fp32)
    K = Xc_tr @ Xc_tr.t()
    K = 0.5 * (K + K.t())
    evals, evecs = torch.linalg.eigh(K.to(torch.float64))
    top_ev = evals[-k:].flip(0).clamp_min(0.0)
    top_U = evecs[:, -k:].flip(1)  # (N_tr, k), fp64
    var_kept = float(top_ev.sum().item() / max(evals.clamp_min(0.0).sum().item(), 1e-12))

    ev_floor = max(float(top_ev[0].item()) * 1e-10, 1e-12)
    valid_ev = top_ev > ev_floor
    inv_s = torch.where(valid_ev, 1.0 / torch.sqrt(top_ev.clamp_min(ev_floor)), torch.zeros_like(top_ev)).to(torch.float32)
    U_f32 = top_U.to(torch.float32)

    # Exact right singular vectors V = Xc_tr.T @ (U / s) -> project BOTH Xc_tr and Xc_te identically through V
    V = Xc_tr.t() @ (U_f32 * inv_s[None, :])  # (D_raw, k)
    Z_tr = (Xc_tr @ V).cpu().numpy()
    X_te = X_t[te_idx].to(use_dev) - mu
    Z_te = (X_te @ V).cpu().numpy()

    Z_all = np.empty((X_raw_f32.shape[0], k), dtype=np.float64)
    Z_all[tr_idx] = Z_tr.astype(np.float64)
    Z_all[te_idx] = Z_te.astype(np.float64)
    del mu, Xc_tr, K, evals, evecs, top_ev, top_U, valid_ev, inv_s, U_f32, V, X_te
    if use_dev.type == "cuda":
        torch.cuda.empty_cache()
    return Z_all, var_kept


def paired_subject_bootstrap(
    a_vals: list[float] | np.ndarray,
    b_vals: list[float] | np.ndarray,
    seed: int = SEED_BR_BOOT,
    n_boot: int = BOOT_REPS,
) -> dict[str, Any]:
    """Paired bootstrap over subjects (n=12); excludes 0 strictly past 1e-12."""
    a = np.asarray(a_vals, dtype=np.float64)
    b = np.asarray(b_vals, dtype=np.float64)
    assert a.shape == b.shape and a.ndim == 1 and len(a) >= 2
    d = a - b
    n = len(d)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    boot_means = d[idx].mean(axis=1)
    lo, hi = np.percentile(boot_means, [2.5, 97.5])
    lo_f, hi_f = float(lo), float(hi)
    diff_f = float(d.mean())
    excl_pos = bool(lo_f > CI_ZERO_TOL)
    excl_neg = bool(hi_f < -CI_ZERO_TOL)
    return {
        "n_subjects": int(n),
        "a_mean": float(a.mean()),
        "b_mean": float(b.mean()),
        "diff": diff_f,
        "diff_sd_across_subjects": float(d.std(ddof=1)) if n > 1 else 0.0,
        "diff_median": float(np.median(d)),
        "diff_min": float(d.min()),
        "diff_max": float(d.max()),
        "n_positive_subjects": int(np.sum(d > 0.0)),
        "ci95": [lo_f, hi_f],
        "excludes_0_past_1e12": bool(excl_pos or excl_neg),
        "strictly_positive_ci": excl_pos,
        "boot_reps": int(n_boot),
        "boot_seed": int(seed),
    }


def summarize_subject_aggregate(vals: list[float] | np.ndarray) -> dict[str, float]:
    """Aggregate subject metric summary (zero subject-identifying fields)."""
    v = np.asarray(vals, dtype=np.float64)
    return {
        "n_subjects": int(len(v)),
        "mean": float(v.mean()),
        "sd": float(v.std(ddof=1)) if len(v) > 1 else 0.0,
        "median": float(np.median(v)),
        "min": float(v.min()),
        "max": float(v.max()),
        "n_positive": int(np.sum(v > 0.0)),
    }


def classify_item_br_and_score_referee(
    sig_boot_d30: dict[str, Any],
    shared_boot_d30: dict[str, Any],
    enc_adds_boot_d30: dict[str, Any],
    contaminated: bool = True,
    d50_boots: dict[str, dict[str, Any]] | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Compute official 06:11/07:04 PT Item BR labels (30% primary, 50% companion) + verbatim blind referee scorecard."""
    l_sig = bool(sig_boot_d30["strictly_positive_ci"])
    l_shd = bool(shared_boot_d30["strictly_positive_ci"])
    l_enc = bool(enc_adds_boot_d30["strictly_positive_ci"])

    labels: dict[str, Any] = {
        "primary_depth": "30pct",
        "ci_exclusion_rule": "95% paired subject bootstrap CI lower bound > 1e-12",
        "CONTAMINATION_FLAG": bool(contaminated),
        "contamination_note": CONTAMINATION_NOTE,
        "held_out_subset": {
            "n_subjects": 0,
            "status": "NO_STRICTLY_HELD_OUT_MEG_MASC_SUBJECTS",
            "note": "neuralbench_test_steps('meg', 'Gwilliams2022Neural') == {}; all usable subjects were in pretraining.",
        },
        "BR_SIGNAL": {
            "value": l_sig,
            "CONTAMINATION": bool(contaminated),
            "contrast": "encoder_C5_R2 - circular_shift_null_C5_R2",
            "diff": sig_boot_d30["diff"],
            "ci95": sig_boot_d30["ci95"],
        },
        "BR_SHARED_BEYOND_TARGET": {
            "value": l_shd,
            "CONTAMINATION": bool(contaminated),
            "llama_standin_note": "Llama comparison uses Llama-3.1-8B-Instruct as stand-in for 403 Llama-3.2-3B.",
            "contrast": "encoder_C4_no_llama_R2 - encoder_llama31_8b_standin_R2",
            "diff": shared_boot_d30["diff"],
            "ci95": shared_boot_d30["ci95"],
        },
        "BR_ENCODER_ADDS": {
            "value": l_enc,
            "CONTAMINATION": bool(contaminated),
            "contrast": "encoder_C5_R2 - raw_signal_pca768_C5_R2",
            "diff": enc_adds_boot_d30["diff"],
            "ci95": enc_adds_boot_d30["ci95"],
        },
    }
    if d50_boots is not None:
        labels["companion_50pct_report_only"] = {
            "CONTAMINATION_FLAG": bool(contaminated),
            "BR_SIGNAL": {
                "value": bool(d50_boots["sig"]["strictly_positive_ci"]),
                "CONTAMINATION": bool(contaminated),
                "diff": d50_boots["sig"]["diff"],
                "ci95": d50_boots["sig"]["ci95"],
            },
            "BR_SHARED_BEYOND_TARGET": {
                "value": bool(d50_boots["shared"]["strictly_positive_ci"]),
                "CONTAMINATION": bool(contaminated),
                "diff": d50_boots["shared"]["diff"],
                "ci95": d50_boots["shared"]["ci95"],
            },
            "BR_ENCODER_ADDS": {
                "value": bool(d50_boots["enc_adds"]["strictly_positive_ci"]),
                "CONTAMINATION": bool(contaminated),
                "diff": d50_boots["enc_adds"]["diff"],
                "ci95": d50_boots["enc_adds"]["ci95"],
            },
        }

    checks = {
        "BR-P1": {
            **REFEREE_PREDICTIONS_VERBATIM["BR-P1"],
            "observed": l_sig,
            "CONTAMINATION": bool(contaminated),
            "match": bool(l_sig),
            "status": "HIT" if l_sig else "MISS",
        },
        "BR-P2": {
            **REFEREE_PREDICTIONS_VERBATIM["BR-P2"],
            "observed": l_shd,
            "CONTAMINATION": bool(contaminated),
            "match": bool(l_shd),
            "status": "HIT" if l_shd else "MISS",
        },
        "BR-P3": {
            **REFEREE_PREDICTIONS_VERBATIM["BR-P3"],
            "observed": l_enc,
            "CONTAMINATION": bool(contaminated),
            "match": bool(l_enc),
            "status": "HIT" if l_enc else "MISS",
        },
    }
    hits = sum(1 for c in checks.values() if c["match"])
    referee = {
        "status": "BLIND_BEFORE_PREREG_AND_RUN",
        "authority": "AUTHOR'S NOTE 2026-12-09 06:11 PT + 07:04 PT Item BR",
        "CONTAMINATION_FLAG": bool(contaminated),
        "hits": hits,
        "scored": 3,
        "score_str": f"{hits}/3",
        "checks": checks,
    }
    return labels, referee


def build_twin_window_starts(max_word_onset: float, rec_duration: float) -> list[float]:
    """Twin half-patch-shifted 8.0 s window grids (offsets 0.00 s and 0.25 s, step 8.0 s)
    giving 0.5 s patches with midpoints every 0.25 s through the entire recording (including tail)
    so 100% of words have >=1 patch in [200, 600] ms with zero duplicate starts.
    """
    t_need = max_word_onset + WORD_WIN_HI_SEC
    max_start_0 = math.floor((rec_duration - WINDOW_SEC) * 200.0) / 200.0
    max_start_1 = max(0.0, math.floor((max_start_0 - HALF_PATCH_SHIFT_SEC) * 200.0) / 200.0)
    assert max_start_0 >= 0.0 and t_need <= rec_duration, (max_word_onset, rec_duration)
    starts: list[float] = []
    for off, cap in ((0.0, max_start_0), (HALF_PATCH_SHIFT_SEC, max_start_1)):
        s = off
        while s + WINDOW_SEC < t_need + 1e-6 and s <= cap + 1e-6:
            sv = math.floor(s * 200.0 + 1e-9) / 200.0
            if all(abs(x - sv) > 1e-3 for x in starts):
                starts.append(sv)
            s += WINDOW_SEC
        # Cover final window containing t_need while preserving exact 0.25 s inter-grid shift
        s_last = min(math.floor(s * 200.0 + 1e-9) / 200.0, cap)
        if s_last + WINDOW_SEC >= t_need - 0.5 and all(abs(x - s_last) > 1e-3 for x in starts):
            starts.append(s_last)
    return starts


def pool_patches_for_onsets(
    patch_vecs: np.ndarray,
    patch_mids: np.ndarray,
    onsets: np.ndarray,
) -> tuple[np.ndarray, int]:
    """Average all encoder time patches whose midpoint falls in [t_w + 0.20, t_w + 0.60] s."""
    order = np.argsort(patch_mids)
    mids_s = patch_mids[order]
    vecs_s = patch_vecs[order]
    lo = np.searchsorted(mids_s, onsets + WORD_WIN_LO_SEC - 1e-6, side="left")
    hi = np.searchsorted(mids_s, onsets + WORD_WIN_HI_SEC + 1e-6, side="right")
    counts = hi - lo
    min_cnt = int(counts.min())
    assert min_cnt >= 1, f"Found word with 0 patches in [200, 600] ms! min_cnt={min_cnt}"
    out = np.empty((len(onsets), vecs_s.shape[1]), dtype=np.float32)
    for i in range(len(onsets)):
        out[i] = vecs_s[lo[i] : hi[i]].mean(axis=0)
    return out, min_cnt


def compute_circular_shifted_onsets(onsets: np.ndarray, n_shifts: int = N_CIRC_SHIFTS) -> list[np.ndarray]:
    """Generate 20 deterministic circular shifts >= 30 s within a story's active speech span."""
    t_min = float(onsets.min())
    t_max = float(onsets.max())
    span = t_max - t_min
    assert span >= 2.0 * MIN_CIRC_SHIFT_SEC + 10.0, f"Story span too short for >=30 s circular shift: {span}"
    deltas = np.linspace(MIN_CIRC_SHIFT_SEC, span - MIN_CIRC_SHIFT_SEC, n_shifts, dtype=np.float64)
    out: list[np.ndarray] = []
    for d in deltas:
        circ_dist = min(float(d), float(span - d))
        assert circ_dist >= MIN_CIRC_SHIFT_SEC - 1e-9, (d, span)
        sh = t_min + np.mod(onsets - t_min + d, span)
        out.append(sh)
    return out


def _unit_test_item_br() -> None:
    import torch
    from sklearn.linear_model import Ridge as SkRidge
    from sklearn.metrics import r2_score as sk_r2

    rng = np.random.default_rng(SEED_BR_UNIT)

    # 1. Exact PCA-k + 10-round GPA + effective rank + pairwise similarity (diverse vs identical copies)
    N_tot = 240
    story_ids = np.repeat(np.arange(4), 60)
    tr = story_ids != 0
    te = story_ids == 0
    shared = rng.standard_normal((N_tot, 12))
    views_diverse = []
    for _ in range(5):
        Q, _ = np.linalg.qr(rng.standard_normal((24, 24)))
        raw = shared @ Q[:12, :] + 0.4 * rng.standard_normal((N_tot, 24))
        Z, _ = fit_pca_k_train_apply_all(raw, tr, k=16)
        assert abs(float(Z[tr].mean())) < 1e-10 and abs(float(np.sqrt(np.mean(Z[tr] ** 2))) - 1.0) < 1e-10
        views_diverse.append(Z)
    C_div, al_div = fit_gpa_consensus_train_apply_all(views_diverse, tr, n_rounds=GPA_ROUNDS)
    assert abs(float(np.sqrt(np.mean(C_div[tr] ** 2))) - 1.0) < 1e-10
    # Verify train covariance of PC-canonicalized GPA consensus is diagonal & descending
    cov_c = (C_div[tr].T @ C_div[tr]) / float(np.sum(tr))
    off_diag_max = float(np.max(np.abs(cov_c - np.diag(np.diag(cov_c)))))
    assert off_diag_max < 1e-10, f"GPA consensus train covariance not diagonal: {off_diag_max}"
    assert np.all(np.diff(np.diag(cov_c)) <= 1e-10)
    # Verify exact orthogonal-basis rotation invariance (<1e-10) & view-order stability of dim_mean_r2
    Q_rot, _ = np.linalg.qr(rng.standard_normal((16, 16)))
    C_rot, _ = fit_gpa_consensus_train_apply_all([views_diverse[0] @ Q_rot, *views_diverse[1:]], tr, n_rounds=GPA_ROUNDS)
    C_rev, _ = fit_gpa_consensus_train_apply_all(list(reversed(views_diverse)), tr, n_rounds=GPA_ROUNDS)
    X_perm = shared @ rng.standard_normal((12, 10)) + 0.5 * rng.standard_normal((N_tot, 10))
    sc_ord = _fit_eigh_ridge_multi_alpha_eval(
        X_perm[tr], {"a": C_div[tr], "rot": C_rot[tr], "rev": C_rev[tr]},
        X_perm[te], {"a": C_div[te], "rot": C_rot[te], "rev": C_rev[te]},
        np.array([10.0]),
    )
    assert abs(float(sc_ord["a"][0]) - float(sc_ord["rot"][0])) < 1e-10, (sc_ord["a"][0], sc_ord["rot"][0])
    assert abs(float(sc_ord["a"][0]) - float(sc_ord["rev"][0])) < 1e-2, (sc_ord["a"][0], sc_ord["rev"][0])
    sim_div = mean_pairwise_similarity_components(al_div, te)
    sim_same = mean_pairwise_similarity_components([views_diverse[0]] * 5, te)
    assert sim_same["mean_sample_cosine"] > 0.999999 and sim_div["mean_sample_cosine"] < sim_same["mean_sample_cosine"]
    pr_c = effective_rank_participation_ratio(C_div[tr])
    assert 1.0 < pr_c <= 16.0

    # 2. Exact eigh multi-alpha Ridge vs sklearn Ridge + compute_r2_bundle vs sklearn r2_score
    X_syn = rng.standard_normal((N_tot, 32))
    B_true = rng.standard_normal((32, 16))
    Y_syn = X_syn @ B_true + 0.5 * rng.standard_normal((N_tot, 16))
    alphas_t = np.array([1.0, 10.0, 100.0, 1e6, 1e9])
    sc_eigh = _fit_eigh_ridge_multi_alpha_eval(X_syn[tr], {"t": Y_syn[tr]}, X_syn[te], {"t": Y_syn[te]}, alphas_t)["t"]
    mu_x = X_syn[tr].mean(0, keepdims=True)
    rms_x = float(np.sqrt(np.mean((X_syn[tr] - mu_x) ** 2)))
    for ai, a in enumerate(alphas_t):
        sk = SkRidge(alpha=float(a), fit_intercept=True).fit((X_syn[tr] - mu_x) / rms_x, Y_syn[tr])
        pred_sk = sk.predict((X_syn[te] - mu_x) / rms_x)
        r2_sk = float(sk_r2(Y_syn[te], pred_sk, multioutput="uniform_average"))
        assert abs(sc_eigh[ai] - r2_sk) < 1e-10, (a, sc_eigh[ai], r2_sk)
        V8 = top_k_basis_from_train(Y_syn[tr], k=8)
        bnd = compute_r2_bundle(Y_syn[te], pred_sk, V8)
        assert abs(bnd["dim_mean_r2"] - r2_sk) < 1e-12
        assert abs(bnd["var_weighted_r2"] - float(sk_r2(Y_syn[te], pred_sk, multioutput="variance_weighted"))) < 1e-12

    # 3. Exact Gram PCA vs direct SVD on CPU (both train & test projected through V)
    X_big = rng.standard_normal((80, 300)).astype(np.float32)
    m_tr = np.arange(80) < 60
    Z_g, vk_g = fit_raw_pca_gram_train_apply_all(X_big, m_tr, k=16, dev=torch.device("cpu"))
    Xc = X_big[m_tr].astype(np.float64) - X_big[m_tr].astype(np.float64).mean(0, keepdims=True)
    _, sv, Vt = np.linalg.svd(Xc, full_matrices=False)
    Z_te_ref = (X_big[~m_tr].astype(np.float64) - X_big[m_tr].astype(np.float64).mean(0, keepdims=True)) @ Vt[:16].T
    for c in range(16):
        err_pos = np.max(np.abs(Z_g[~m_tr, c] - Z_te_ref[:, c]))
        err_neg = np.max(np.abs(Z_g[~m_tr, c] + Z_te_ref[:, c]))
        assert min(err_pos, err_neg) < 1e-3, (c, err_pos, err_neg)
    assert 0.0 < vk_g <= 1.0001

    # 4. Twin 0.25 s window grid (including tail-edge max_word_onset=379.35 on 380.0 s) & circular shifts >= 30 s
    onsets_t = np.linspace(15.0, 360.0, 500)
    starts_t = build_twin_window_starts(float(onsets_t.max()), 380.0)
    assert len(starts_t) == len(set(round(s, 3) for s in starts_t)), "Duplicate window starts!"
    mids = np.array([s + (ti + 0.5) * PATCH_SEC for s in starts_t for ti in range(16)], dtype=np.float64)
    vecs = rng.standard_normal((len(mids), 8)).astype(np.float32)
    pooled, min_c = pool_patches_for_onsets(vecs, mids, onsets_t)
    assert pooled.shape == (500, 8) and min_c >= 1
    # Tail-edge test: dense words right up to 379.35 s inside a 380.0 s recording
    onsets_tail = np.linspace(370.0, 379.35, 200)
    starts_tail = build_twin_window_starts(float(onsets_tail.max()), 380.0)
    assert len(starts_tail) == len(set(round(s, 3) for s in starts_tail)), "Duplicate tail starts!"
    assert all(s + WINDOW_SEC <= 380.0 + 1e-9 for s in starts_tail)
    mids_tail = np.array([s + (ti + 0.5) * PATCH_SEC for s in starts_tail for ti in range(16)], dtype=np.float64)
    vecs_tail = rng.standard_normal((len(mids_tail), 8)).astype(np.float32)
    _, mc_tail = pool_patches_for_onsets(vecs_tail, mids_tail, onsets_tail)
    assert mc_tail >= 1, f"Tail-edge word missed patches: {mc_tail}"
    shifts = compute_circular_shifted_onsets(onsets_t, N_CIRC_SHIFTS)
    assert len(shifts) == N_CIRC_SHIFTS
    for sh in shifts:
        p_sh, mc_sh = pool_patches_for_onsets(vecs, mids, sh)
        assert p_sh.shape == (500, 8) and mc_sh >= 1

    # 5. Paired bootstrap > 1e-12 rule, labels with CONTAMINATION=True, & referee scorecard
    b_pos = paired_subject_bootstrap(np.full(12, 0.05), np.zeros(12), seed=SEED_BR_BOOT, n_boot=1000)
    b_zero = paired_subject_bootstrap(np.zeros(12), np.zeros(12), seed=SEED_BR_BOOT, n_boot=1000)
    b_tiny = paired_subject_bootstrap(np.full(12, 1e-15), np.zeros(12), seed=SEED_BR_BOOT, n_boot=1000)
    assert b_pos["strictly_positive_ci"] is True
    assert b_zero["strictly_positive_ci"] is False and b_tiny["strictly_positive_ci"] is False
    lbs, ref = classify_item_br_and_score_referee(b_pos, b_zero, b_pos, contaminated=True)
    assert lbs["CONTAMINATION_FLAG"] is True and lbs["BR_SIGNAL"]["CONTAMINATION"] is True
    assert lbs["BR_SIGNAL"]["value"] is True and lbs["BR_SHARED_BEYOND_TARGET"]["value"] is False
    assert lbs["BR_ENCODER_ADDS"]["value"] is True and ref["score_str"] == "2/3"

    # 6. Privacy & subject-ID leak scanner (positive + negative)
    _assert_br_report_clean(json.dumps({"ok": True, "n_subjects": 12}), "unit_clean")
    for bad in ("/".join(("", "home", "x")), "/".join(("", "Users", "x")), "sub-01", "participant_id"):
        caught = False
        try:
            _assert_br_report_clean(json.dumps({"k": bad}), "unit_bad")
        except AssertionError:
            caught = True
        assert caught, f"Scanner missed {bad!r}"


def _audit_ubrain_config_and_contamination(ubrain_snap: Path, meg_root: Path | None = None) -> dict[str, Any]:
    """Read-only Step 0 audit of universal-brain-base config, meg.yaml, NeuralBench splits, & dataset provenance."""
    import universal_brain
    from universal_brain.neuralbench_holdout import neuralbench_test_steps

    cfg = json.loads((ubrain_snap / "config.json").read_text(encoding="utf-8"))
    bmc = cfg["brain_model_config"]
    meg_tok = bmc["tokenizers"]["meg"]
    ext = meg_tok["extractor"]
    pos_ext = meg_tok["patchifiers"]["space"]["position_extractor"]
    ub_dir = Path(universal_brain.__file__).parent
    meg_yaml_txt = (ub_dir / "configs" / "meg.yaml").read_text(encoding="utf-8")
    gwill_in_meg_yaml = "Gwilliams2022Neural" in meg_yaml_txt
    nb_steps = neuralbench_test_steps("meg", "Gwilliams2022Neural")
    assert gwill_in_meg_yaml is True and nb_steps == {}, (gwill_in_meg_yaml, nb_steps)

    ub_sz_b = dir_resolved_size_bytes(ubrain_snap)
    ds_sz_b = dir_resolved_size_bytes(meg_root) if (meg_root is not None and meg_root.is_dir()) else 0
    ds_license = "CC0 1.0 Public Domain (OSF ag3kj; Gwilliams et al. 2023 Scientific Data)"
    if meg_root is not None and (meg_root / "dataset_description.json").is_file():
        dd = json.loads((meg_root / "dataset_description.json").read_text(encoding="utf-8"))
        if dd.get("License"):
            ds_license = str(dd["License"])

    pkgs = (
        "universal-brain", "neuralset", "neuraltrain", "neuralbench", "neuralfetch",
        "mne", "nibabel", "nilearn", "torch", "transformers", "numpy", "scipy", "scikit-learn",
    )
    vers = {}
    for p in pkgs:
        try:
            vers[p] = importlib.metadata.version(p)
        except importlib.metadata.PackageNotFoundError:
            vers[p] = "missing"

    return {
        "model_repo": f"facebook/universal-brain-base@{EXPECTED_UBRAIN_REV}",
        "model_revision": EXPECTED_UBRAIN_REV,
        "model_size_bytes": ub_sz_b,
        "model_size_gb": round(ub_sz_b / 1e9, 3),
        "license": "CC-BY-NC-4.0 (research only)",
        "backbone": {
            "name": bmc["encoder"]["name"],
            "depth": int(bmc["encoder"]["depth"]),
            "heads": int(bmc["encoder"]["heads"]),
            "encoder_dim": int(bmc["encoder_dim"]),
            "causal": bool(bmc["encoder"]["causal"]),
            "n_register_tokens": int(bmc["n_register_tokens"]),
        },
        "meg_tokenizer": {
            "modality": "meg",
            "sampling_rate_hz": float(ext["frequency"]),
            "picks": list(ext["picks"]),
            "filter_hz": list(ext["filter"]),
            "notch_filter_hz": list(ext["notch_filter"]),
            "scaler": str(ext["scaler"]),
            "clamp": float(ext["clamp"]),
            "time_patch_samples": int(meg_tok["patchifiers"]["time"]["patch_size"]),
            "time_patch_sec": float(meg_tok["patchifiers"]["time"]["patch_size"]) / float(ext["frequency"]),
            "pretrain_window_sec": WINDOW_SEC,
            "sensor_coordinates": {
                "extractor": str(pos_ext["name"]),
                "coord_frame": str(pos_ext["coord_frame"]),
                "n_spatial_dims": int(pos_ext["n_spatial_dims"]),
                "unknown_recordings_fallback": bool(pos_ext["unknown_recordings"]),
                "pos_embed": str(meg_tok["patchifiers"]["space"]["pos_embed"]["name"]),
            },
        },
        "contamination_audit": {
            "dataset": "Gwilliams 2023 MEG-MASC (osf.io/ag3kj + h2tzn, BIDS 1.6.0, 27 subjects total, 4 stories)",
            "dataset_license": ds_license,
            "fetched_subjects_count": N_SUBJECTS,
            "fetched_session": "ses-0 (all 4 stories)",
            "fetched_size_bytes": ds_sz_b,
            "fetched_size_gb": round(ds_sz_b / 1e9, 3),
            "gwilliams_in_pretraining_meg_yaml": gwill_in_meg_yaml,
            "pretraining_split_rule": "95/5 random timeline split; only one subject excluded for rotated digitization",
            "neuralbench_meg_gwilliams_holdout_steps": nb_steps,
            "n_strictly_held_out_subjects": 0,
            "branch_taken_0704pt": "fewer_than_10_held_out -> 12 subjects (deterministic sorted order), CONTAMINATION flag on every label",
        },
        "ubrain_venv_versions": vers,
    }


def _verify_ubrain_token_layout_cpu(ubrain_snap: Path) -> None:
    """Verify PretrainedEncoder MEG token output flattens (B, C, T, 768) in (space, time) row-major order."""
    import torch
    from neuralset.extractors import MegChannelPositions
    from universal_brain import load_encoder

    enc = load_encoder(ubrain_snap, device="meg").eval()
    # Small synthetic probe: B=1, C=4 channels, 200 samples = 2 time patches of 100
    x = torch.zeros((1, 4, 200), dtype=torch.float32)
    x[0, 0, :100] = 1.0
    pos = torch.zeros((1, 4, MegChannelPositions.N_FEATURES), dtype=torch.float32)
    pos[0, :, 6] = 1.0  # valid magnetometer coil class
    pos[0, 3, :] = MegChannelPositions.INVALID_VALUE  # 4th channel padded/invalid
    with torch.inference_mode():
        toks = enc(x, channel_positions=pos)
    assert tuple(toks.shape) == (1, 4 * 2, 768), tuple(toks.shape)
    toks_4d = toks.reshape(1, 4, 2, 768)
    # Channel 3 (invalid) MUST be exact zero across BOTH time patches (confirms (B, C, T, D) layout!)
    assert float(toks_4d[0, 3, :, :].abs().max().item()) == 0.0
    assert float(toks_4d[0, 0, :, :].abs().max().item()) > 0.0
    del enc, x, pos, toks, toks_4d
    gc.collect()


def mode_self_test() -> None:
    from transformers import AutoConfig, AutoModelForCausalLM, AutoModelForImageTextToText, AutoTokenizer

    assert AutoModelForImageTextToText is not None and AutoModelForCausalLM is not None
    hub = Path.home() / ".cache" / "huggingface" / "hub"
    ub_snap = hub / "models--facebook--universal-brain-base" / "snapshots" / EXPECTED_UBRAIN_REV
    g4_snap = hub / "models--google--gemma-4-E4B" / "snapshots" / EXPECTED_GEMMA4_E4B_REV
    mi_snap = hub / "models--mistralai--Mistral-7B-Instruct-v0.3" / "snapshots" / EXPECTED_MISTRAL_REV
    for sp in (ub_snap, g4_snap, mi_snap):
        assert sp.is_dir() and (sp / "config.json").is_file(), f"Missing snapshot: {sp}"

    sample = "Alpha beta-gamma, delta's epsilon! Zeta."
    spans = [[0, 5], [6, 16], [18, 25], [26, 33], [35, 39]]
    for nm, sp, exp_l, exp_d in (("gemma4_e4b", g4_snap, 42, 2560), ("mistral7b", mi_snap, 32, 4096)):
        cfg = AutoConfig.from_pretrained(str(sp), local_files_only=True)
        tc = getattr(cfg, "text_config", cfg)
        assert int(tc.num_hidden_layers) == exp_l and int(tc.hidden_size) == exp_d, (nm, tc.num_hidden_layers, tc.hidden_size)
        tok = AutoTokenizer.from_pretrained(str(sp), local_files_only=True)
        assert getattr(tok, "is_fast", False), f"{nm} tokenizer is not fast"
        _, ltoks = map_word_spans_to_last_tokens(sample, spans, tok)
        assert len(ltoks) == len(spans) and all(ltoks[i] < ltoks[i + 1] for i in range(len(ltoks) - 1))

    _unit_test_item_br()
    meg_root = default_data_root() / "meg_masc"
    step0 = _audit_ubrain_config_and_contamination(ub_snap, meg_root)
    _verify_ubrain_token_layout_cpu(ub_snap)
    assert (meg_root / "dataset_description.json").is_file()
    for sub in _subject_ids_12():
        for t_idx in range(N_STORIES):
            assert (meg_root / sub / "ses-0" / "meg" / f"{sub}_ses-0_task-{t_idx}_meg.con").is_file()
            assert (meg_root / sub / "ses-0" / "meg" / f"{sub}_ses-0_task-{t_idx}_events.tsv").is_file()
    free_gb = shutil.disk_usage("/").free / (1024 ** 3)
    assert free_gb >= 50.0, f"Disk free below 50 GB floor: {free_gb:.2f}"
    print(
        f"SELF_TEST_OK: Item BR (06:11/07:04 PT) | ubrain={step0['backbone']['name']} d={step0['backbone']['encoder_dim']} "
        f"(B,C,T,768) layout verified | g4+mistral configs/fast-toks OK | Gwilliams in pretrain={step0['contamination_audit']['gwilliams_in_pretraining_meg_yaml']} "
        f"(0 held-out, {step0['contamination_audit']['fetched_size_gb']} GB) | disk_free={free_gb:.2f} GB (>=50 GB) | "
        f"PC-canonical GPA/eigh-Ridge/Gram-PCA/tail-grid/circ-shift/bootstrap/labels/privacy unit tests OK."
    )


def mode_build_chunks(args: argparse.Namespace) -> None:
    meg_root = Path(args.meg_root) if args.meg_root else (default_data_root() / "meg_masc")
    out_json = Path(args.chunks_json) if args.chunks_json else (default_data_root() / "transient_manifest" / "chunks_and_spans.json")
    summary = build_transient_chunks_manifest(meg_root, out_json)
    print(f"CHUNKS_BUILT_OK: {json.dumps(summary)}")


def mode_run(args: argparse.Namespace) -> None:
    import neuralset as ns
    import torch
    from neuralset.extractors import MegChannelPositions
    from universal_brain import load_encoder, load_processor

    t0 = time.time()
    assert platform.system() == "Linux" and torch.cuda.is_available()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")

    rep_path = Path(args.report_path) if args.report_path else default_report_path()
    assert "paper" not in rep_path.resolve().parts, "HARD_BLOCK: zero paper/ writes allowed!"
    rep_path.parent.mkdir(parents=True, exist_ok=True)

    _unit_test_item_br()

    hub = Path.home() / ".cache" / "huggingface" / "hub"
    ub_snap = hub / "models--facebook--universal-brain-base" / "snapshots" / EXPECTED_UBRAIN_REV
    g4_snap = hub / "models--google--gemma-4-E4B" / "snapshots" / EXPECTED_GEMMA4_E4B_REV
    mi_snap = hub / "models--mistralai--Mistral-7B-Instruct-v0.3" / "snapshots" / EXPECTED_MISTRAL_REV
    for sp in (ub_snap, g4_snap, mi_snap):
        assert sp.is_dir() and (sp / "config.json").is_file(), f"Missing snapshot dir: {sp}"

    meg_root = Path(args.meg_root) if args.meg_root else (default_data_root() / "meg_masc")
    step0_audit = _audit_ubrain_config_and_contamination(ub_snap, meg_root)
    _verify_ubrain_token_layout_cpu(ub_snap)

    chunks_json = Path(args.chunks_json) if args.chunks_json else (default_data_root() / "transient_manifest" / "chunks_and_spans.json")
    mac_npz = Path(args.mac_npz) if args.mac_npz else (default_data_root() / "states" / "text_states_mac.npz")
    mac_meta_p = Path(args.mac_meta) if args.mac_meta else (default_data_root() / "states" / "text_states_mac_meta.json")
    assert chunks_json.is_file() and mac_npz.is_file() and mac_meta_p.is_file(), (chunks_json, mac_npz, mac_meta_p)

    # Rebuild / verify deterministic chunks manifest SHA
    chunks_sha = sha256_file(chunks_json)
    mac_meta = json.loads(mac_meta_p.read_text(encoding="utf-8"))
    assert mac_meta["chunks_sha256"] == chunks_sha, (mac_meta["chunks_sha256"], chunks_sha)
    assert sha256_file(mac_npz) == mac_meta["npz_sha256"]

    ch_payload = json.loads(chunks_json.read_text(encoding="utf-8"))
    chunks = ch_payload["chunks"]
    story_ids = np.asarray(ch_payload["story_ids"], dtype=np.int64)
    expected_story_seq_hashes = list(ch_payload["story_seq_hashes"])
    assert len(chunks) == EXPECTED_N_CHUNKS and len(story_ids) == EXPECTED_N_WORDS and len(expected_story_seq_hashes) == N_STORIES
    story_word_counts = [int(np.sum(story_ids == s)) for s in range(N_STORIES)]
    assert tuple(story_word_counts) == EXPECTED_STORY_WORD_COUNTS

    # ==== PHASE 1: Extract CUDA text states (gemma4_e4b, mistral7b) + load Mac states ====
    print("[PHASE 1] Extracting CUDA bf16 text states (gemma4_e4b, mistral7b) + loading Mac MLX states...", flush=True)
    g4_arrs, g4_meta = _extract_hf_cuda_model(
        "gemma4_e4b", g4_snap, f"google/gemma-4-E4B@{EXPECTED_GEMMA4_E4B_REV}",
        {"d30": 12, "d50": 20}, 42, 2560, chunks,
    )
    mi_arrs, mi_meta = _extract_hf_cuda_model(
        "mistral7b", mi_snap, f"mistralai/Mistral-7B-Instruct-v0.3@{EXPECTED_MISTRAL_REV}",
        {"d30": 9, "d50": 16}, 32, 4096, chunks,
    )
    del chunks, ch_payload

    mac_data = np.load(mac_npz)
    raw_text_states: dict[str, dict[str, np.ndarray]] = {"d30": {}, "d50": {}}
    llama_adj_states: dict[str, list[np.ndarray]] = {"d30": [], "d50": []}
    for dp in DEPTHS:
        raw_text_states[dp]["gemma4_e4b"] = g4_arrs[dp]
        raw_text_states[dp]["mistral7b"] = mi_arrs[dp]
        raw_text_states[dp]["qwen35_9b"] = np.asarray(mac_data[f"qwen35_9b__{dp}"], dtype=np.float32)
        raw_text_states[dp]["llama31_8b_standin"] = np.asarray(mac_data[f"llama31_8b__{dp}"], dtype=np.float32)
        raw_text_states[dp]["inkling2_mini"] = np.asarray(mac_data[f"inkling2_mini__{dp}"], dtype=np.float32)
        pref = "s30" if dp == "d30" else "s50"
        for k_i in range(5):
            arr = np.asarray(mac_data[f"llama31_8b__{pref}_{k_i}"], dtype=np.float32)
            assert arr.shape == (EXPECTED_N_WORDS, 4096) and np.isfinite(arr).all()
            llama_adj_states[dp].append(arr)
        for fk in FAMILIES_5:
            assert raw_text_states[dp][fk].shape[0] == EXPECTED_N_WORDS and np.isfinite(raw_text_states[dp][fk]).all()
    mac_data.close()
    del g4_arrs, mi_arrs, mac_data

    # ==== PHASE 2: Precompute strictly fold-isolated text targets (PCA-256 + 10-round GPA) ====
    print("[PHASE 2] Building fold-isolated PCA-256 + 10-round GPA targets & geometry diagnostics (4 folds x 2 depths)...", flush=True)
    ALL_TARGET_KEYS = (
        "C5",
        "C4_no_llama",
        *FAMILIES_5,
        "smoothing_control_llama_standin_gpa5",
        "smoothing_control_llama_standin_native5",
    )
    RAW_AND_NULL_TARGET_KEYS = ("C5", "C4_no_llama", "llama31_8b_standin")

    targets_by_fold: dict[str, list[dict[str, np.ndarray]]] = {dp: [] for dp in DEPTHS}
    V32_by_fold: dict[str, list[dict[str, np.ndarray]]] = {dp: [] for dp in DEPTHS}
    geom_diag: dict[str, Any] = {dp: {"effective_rank_pr": {}, "var_kept_pca256": {}, "five_component_similarity": {}} for dp in DEPTHS}

    for dp in DEPTHS:
        pr_tr_acc: dict[str, list[float]] = {tk: [] for tk in ALL_TARGET_KEYS}
        pr_te_acc: dict[str, list[float]] = {tk: [] for tk in ALL_TARGET_KEYS}
        vk_acc: dict[str, list[float]] = {fk: [] for fk in FAMILIES_5}
        sim_c5_tr, sim_c5_te = [], []
        sim_sm_tr, sim_sm_te = [], []

        for f in range(N_STORIES):
            tr_mask = story_ids != f
            te_mask = story_ids == f
            fold_t: dict[str, np.ndarray] = {}
            fold_v32: dict[str, np.ndarray] = {}

            # Single-family PCA-256 (unit-RMS on train)
            for fk in FAMILIES_5:
                Z_fk, info_fk = fit_pca_k_train_apply_all(raw_text_states[dp][fk], tr_mask, k=PCA_TEXT_K)
                fold_t[fk] = Z_fk
                vk_acc[fk].append(info_fk["var_kept_k"])

            # C5 (5-family GPA) and C4_no_llama (4-family GPA excluding Llama) — PC-canonicalized on train_mask
            C5_all, al_c5 = fit_gpa_consensus_train_apply_all([fold_t[fk] for fk in FAMILIES_5], tr_mask, GPA_ROUNDS)
            C4_all, _ = fit_gpa_consensus_train_apply_all([fold_t[fk] for fk in FAMILIES_4_NO_LLAMA], tr_mask, GPA_ROUNDS)
            fold_t["C5"] = C5_all
            fold_t["C4_no_llama"] = C4_all
            sim_c5_tr.append(mean_pairwise_similarity_components(al_c5, tr_mask))
            sim_c5_te.append(mean_pairwise_similarity_components(al_c5, te_mask))

            # Smoothing control: Llama (stand-in) averaged over 5 adjacent depths (exact GPA-5 twin + native-5 companion)
            adj_p256 = [fit_pca_k_train_apply_all(arr, tr_mask, k=PCA_TEXT_K)[0] for arr in llama_adj_states[dp]]
            sm_gpa, al_sm = fit_gpa_consensus_train_apply_all(adj_p256, tr_mask, GPA_ROUNDS)
            fold_t["smoothing_control_llama_standin_gpa5"] = sm_gpa
            sim_sm_tr.append(mean_pairwise_similarity_components(al_sm, tr_mask))
            sim_sm_te.append(mean_pairwise_similarity_components(al_sm, te_mask))

            # Native-space unit-RMS mean of the 5 adjacent depths -> PCA-256 on train
            nat_parts = []
            for arr in llama_adj_states[dp]:
                a64 = arr.astype(np.float64)
                mu_a = a64[tr_mask].mean(axis=0, keepdims=True)
                rms_a = max(1e-12, float(np.sqrt(np.mean((a64[tr_mask] - mu_a) ** 2))))
                nat_parts.append((a64 - mu_a) / rms_a)
            nat_mean = np.mean(nat_parts, axis=0)
            fold_t["smoothing_control_llama_standin_native5"], _ = fit_pca_k_train_apply_all(nat_mean, tr_mask, k=PCA_TEXT_K)

            for tk in ALL_TARGET_KEYS:
                fold_v32[tk] = top_k_basis_from_train(fold_t[tk][tr_mask], k=TOP_PC_COMPANION_K)
                pr_tr_acc[tk].append(effective_rank_participation_ratio(fold_t[tk][tr_mask]))
                pr_te_acc[tk].append(effective_rank_participation_ratio(fold_t[tk][te_mask]))

            targets_by_fold[dp].append(fold_t)
            V32_by_fold[dp].append(fold_v32)

        for tk in ALL_TARGET_KEYS:
            geom_diag[dp]["effective_rank_pr"][tk] = {
                "train_4fold_mean": round(float(np.mean(pr_tr_acc[tk])), 4),
                "held_out_4fold_mean": round(float(np.mean(pr_te_acc[tk])), 4),
            }
        for fk in FAMILIES_5:
            geom_diag[dp]["var_kept_pca256"][fk] = round(float(np.mean(vk_acc[fk])), 5)
        geom_diag[dp]["five_component_similarity"] = {
            "C5_5family_consensus": {
                "train_mean_sample_cosine": round(float(np.mean([x["mean_sample_cosine"] for x in sim_c5_tr])), 6),
                "train_mean_frob_pearson": round(float(np.mean([x["mean_frob_pearson_cosine"] for x in sim_c5_tr])), 6),
                "held_out_mean_sample_cosine": round(float(np.mean([x["mean_sample_cosine"] for x in sim_c5_te])), 6),
                "held_out_mean_frob_pearson": round(float(np.mean([x["mean_frob_pearson_cosine"] for x in sim_c5_te])), 6),
            },
            "smoothing_control_5adj_depths_llama_standin": {
                "train_mean_sample_cosine": round(float(np.mean([x["mean_sample_cosine"] for x in sim_sm_tr])), 6),
                "train_mean_frob_pearson": round(float(np.mean([x["mean_frob_pearson_cosine"] for x in sim_sm_tr])), 6),
                "held_out_mean_sample_cosine": round(float(np.mean([x["mean_sample_cosine"] for x in sim_sm_te])), 6),
                "held_out_mean_frob_pearson": round(float(np.mean([x["mean_frob_pearson_cosine"] for x in sim_sm_te])), 6),
            },
        }
        print(
            f"  [GEOM {dp}] PR(C5)={geom_diag[dp]['effective_rank_pr']['C5']['held_out_4fold_mean']:.2f} "
            f"PR(Llama_standin)={geom_diag[dp]['effective_rank_pr']['llama31_8b_standin']['held_out_4fold_mean']:.2f} "
            f"PR(Smooth_standin)={geom_diag[dp]['effective_rank_pr']['smoothing_control_llama_standin_gpa5']['held_out_4fold_mean']:.2f} | "
            f"5comp_cos(C5)={geom_diag[dp]['five_component_similarity']['C5_5family_consensus']['held_out_mean_sample_cosine']:.4f} "
            f"vs Smooth_standin={geom_diag[dp]['five_component_similarity']['smoothing_control_5adj_depths_llama_standin']['held_out_mean_sample_cosine']:.4f}",
            flush=True,
        )
    del raw_text_states, llama_adj_states
    gc.collect()

    # ==== PHASE 3: Universal Brain MEG encoding + Raw-Signal PCA-768 + Per-Subject Ridge & 20-Shift Null ====
    print(f"[PHASE 3] Loading facebook/universal-brain-base@{EXPECTED_UBRAIN_REV[:12]} (TF32=False) & streaming {N_SUBJECTS} subjects...", flush=True)
    dev = torch.device("cuda")
    enc = load_encoder(ub_snap, device="meg").to(dev).eval()
    enc.max_batch_size = UBRAIN_MAX_BATCH_WINDOWS
    for p in enc.parameters():
        p.requires_grad_(False)
    del p
    assert torch.backends.cuda.matmul.allow_tf32 is False and torch.backends.cudnn.allow_tf32 is False

    # Per-subject score accumulators (indexed 0..11 anonymously; never keyed by BIDS ID!)
    METRICS_3 = ("dim_mean_r2", "var_weighted_r2", "top32_pc_r2")
    enc_scores_w: dict[str, dict[str, dict[str, list[float]]]] = {
        dp: {tk: {m: [] for m in METRICS_3} for tk in ALL_TARGET_KEYS} for dp in DEPTHS
    }
    enc_scores_unw: dict[str, dict[str, list[float]]] = {dp: {tk: [] for tk in ALL_TARGET_KEYS} for dp in DEPTHS}
    raw_scores_w: dict[str, dict[str, dict[str, list[float]]]] = {
        dp: {tk: {m: [] for m in METRICS_3} for tk in RAW_AND_NULL_TARGET_KEYS} for dp in DEPTHS
    }
    null_scores_w: dict[str, dict[str, dict[str, list[float]]]] = {
        dp: {tk: {m: [] for m in METRICS_3} for tk in RAW_AND_NULL_TARGET_KEYS} for dp in DEPTHS
    }
    alpha_selected_enc: dict[str, dict[str, list[float]]] = {dp: {tk: [] for tk in ALL_TARGET_KEYS} for dp in DEPTHS}
    alpha_selected_raw: dict[str, dict[str, list[float]]] = {dp: {tk: [] for tk in RAW_AND_NULL_TARGET_KEYS} for dp in DEPTHS}
    raw_pca_var_kept_all: list[float] = []
    min_patches_per_word_global = 999
    n_valid_ch_observed: set[int] = set()

    meg_event_cls = getattr(ns.events.etypes, "Meg")
    subjs = _subject_ids_12()
    story_w_arr = np.asarray(story_word_counts, dtype=np.float64)
    story_w_norm = story_w_arr / story_w_arr.sum()

    for s_idx, sub in enumerate(subjs):
        ts = time.time()
        proc = load_processor(ub_snap, device="meg")
        proc.neuro.mne_cpus = MNE_CPUS_SAFE
        enc_story_list: list[np.ndarray] = []
        raw_story_list: list[np.ndarray] = []
        null_story_lists: list[list[np.ndarray]] = [[] for _ in range(N_CIRC_SHIFTS)]

        for task_idx, _stem in STORY_SPECS:
            con_p = meg_root / sub / "ses-0" / "meg" / f"{sub}_ses-0_task-{task_idx}_meg.con"
            ev_p = meg_root / sub / "ses-0" / "meg" / f"{sub}_ses-0_task-{task_idx}_events.tsv"
            onsets_list: list[float] = []
            seq_ids_chk: list[tuple[int, int, int]] = []
            with open(ev_p, newline="", encoding="utf-8-sig") as f:
                for r in csv.DictReader(f, delimiter="\t"):
                    d = ast.literal_eval(r["trial_type"])
                    if d.get("kind") == "word":
                        onsets_list.append(float(r["onset"]))
                        seq_ids_chk.append((int(d["sound_id"]), int(d["sequence_id"]), int(d["word_index"])))
            onsets = np.asarray(onsets_list, dtype=np.float64)
            assert len(onsets) == EXPECTED_STORY_WORD_COUNTS[task_idx]
            assert np.isfinite(onsets).all() and float(onsets.min()) >= 0.0
            seq_h = hashlib.sha256(json.dumps(seq_ids_chk).encode("utf-8")).hexdigest()
            assert seq_h == expected_story_seq_hashes[task_idx], f"Word order hash mismatch task-{task_idx}"

            ev = meg_event_cls(
                filepath=str(con_p), timeline=str(con_p), subject="0",
                extra={"study": "universal_brain.processor"}, start="auto",
            )
            assert abs(float(ev.start)) < 1e-6, ev.start
            proc.neuro.prepare([ev])
            starts = build_twin_window_starts(float(onsets.max()), float(ev.duration))
            x_wins = torch.stack([proc.neuro(ev, float(ev.start) + s, WINDOW_SEC) for s in starts]).float()
            pos_1 = proc.positions(ev, float(ev.start), WINDOW_SEC)
            n_win, n_ch, n_samp = x_wins.shape
            assert pos_1.ndim == 2 and pos_1.shape[0] == n_ch, (tuple(pos_1.shape), n_ch)
            pos_wins = pos_1.expand(len(x_wins), -1, -1)
            n_tpatch = n_samp // 100
            assert n_samp == 1600 and n_tpatch == 16 and n_ch == 208

            # Valid channel mask (exclude MegChannelPositions.INVALID_VALUE if any)
            valid_ch = (pos_1 != MegChannelPositions.INVALID_VALUE).all(dim=-1)
            n_vch = int(valid_ch.sum().item())
            assert n_vch > 0
            n_valid_ch_observed.add(n_vch)

            # Encode in safe sub-batches on GPU (TF32=False), reshape (W, C, T, 768) -> channel mean -> (W, T, 768)
            with torch.inference_mode():
                toks_flat = enc(x_wins, channel_positions=pos_wins)  # returned on CPU matching x_wins
            assert tuple(toks_flat.shape) == (n_win, n_ch * n_tpatch, 768), tuple(toks_flat.shape)
            toks_4d = toks_flat.reshape(n_win, n_ch, n_tpatch, 768)
            ch_mean = toks_4d[:, valid_ch, :, :].mean(dim=1).cpu().numpy().astype(np.float32)  # (W, 16, 768)
            patch_vecs = ch_mean.reshape(n_win * n_tpatch, 768)
            patch_mids = np.asarray(
                [s + (ti + 0.5) * PATCH_SEC for s in starts for ti in range(n_tpatch)], dtype=np.float64
            )
            del x_wins, pos_wins, toks_flat, toks_4d, ch_mean

            w_enc, mc = pool_patches_for_onsets(patch_vecs, patch_mids, onsets)
            min_patches_per_word_global = min(min_patches_per_word_global, mc)
            enc_story_list.append(w_enc)

            # 20 circular shifts >= 30 s within this story
            sh_onsets_list = compute_circular_shifted_onsets(onsets, N_CIRC_SHIFTS)
            for k_sh, sh_on in enumerate(sh_onsets_list):
                w_sh, mc_sh = pool_patches_for_onsets(patch_vecs, patch_mids, sh_on)
                min_patches_per_word_global = min(min_patches_per_word_global, mc_sh)
                null_story_lists[k_sh].append(w_sh)

            # Raw preprocessed signal in exact same [t_w + 0.20, t_w + 0.60] windows (208 x 80 = 16,640)
            raw_w = torch.stack([proc.neuro(ev, float(ev.start) + float(tw) + WORD_WIN_LO_SEC, RAW_WIN_DUR_SEC) for tw in onsets])
            assert tuple(raw_w.shape) == (len(onsets), 208, 80) and raw_w.isfinite().all().item()
            raw_story_list.append(raw_w.reshape(len(onsets), -1).cpu().numpy().astype(np.float32))
            del raw_w, patch_vecs, patch_mids

        del proc
        gc.collect()

        B_enc_s = np.concatenate(enc_story_list, axis=0).astype(np.float64)  # (8561, 768)
        X_raw_s = np.concatenate(raw_story_list, axis=0)  # (8561, 16640) float32
        B_null_s = [np.concatenate(nl, axis=0).astype(np.float64) for nl in null_story_lists]
        del enc_story_list, raw_story_list, null_story_lists

        # Evaluate across all 4 leave-one-story-out outer folds (d30 + d50 merged per design matrix!)
        fold_enc_res: dict[str, dict[str, dict[str, list[float]]]] = {
            dp: {tk: {m: [] for m in METRICS_3} for tk in ALL_TARGET_KEYS} for dp in DEPTHS
        }
        fold_raw_res: dict[str, dict[str, dict[str, list[float]]]] = {
            dp: {tk: {m: [] for m in METRICS_3} for tk in RAW_AND_NULL_TARGET_KEYS} for dp in DEPTHS
        }
        fold_null_res: dict[str, dict[str, dict[str, list[float]]]] = {
            dp: {tk: {m: [] for m in METRICS_3} for tk in RAW_AND_NULL_TARGET_KEYS} for dp in DEPTHS
        }

        for f in range(N_STORIES):
            tr_mask = story_ids != f
            Z_raw_f, vk_raw = fit_raw_pca_gram_train_apply_all(X_raw_s, tr_mask, k=PCA_RAW_K, dev=dev)
            raw_pca_var_kept_all.append(vk_raw)

            # Merge d30 & d50 targets into one dict per design matrix so each eigh runs ONLY ONCE
            Y_all_joint = {f"{dp}__{tk}": targets_by_fold[dp][f][tk] for dp in DEPTHS for tk in ALL_TARGET_KEYS}
            V_all_joint = {f"{dp}__{tk}": V32_by_fold[dp][f][tk] for dp in DEPTHS for tk in ALL_TARGET_KEYS}
            em_f, ea_f = fit_and_eval_ridge_outer_fold(B_enc_s, story_ids, f, Y_all_joint, V_all_joint, RIDGE_ALPHAS)
            for dp in DEPTHS:
                for tk in ALL_TARGET_KEYS:
                    jk = f"{dp}__{tk}"
                    alpha_selected_enc[dp][tk].append(ea_f[jk])
                    for m in METRICS_3:
                        fold_enc_res[dp][tk][m].append(em_f[jk][m])

            Y_sub_joint = {f"{dp}__{tk}": targets_by_fold[dp][f][tk] for dp in DEPTHS for tk in RAW_AND_NULL_TARGET_KEYS}
            V_sub_joint = {f"{dp}__{tk}": V32_by_fold[dp][f][tk] for dp in DEPTHS for tk in RAW_AND_NULL_TARGET_KEYS}
            rm_f, ra_f = fit_and_eval_ridge_outer_fold(Z_raw_f, story_ids, f, Y_sub_joint, V_sub_joint, RIDGE_ALPHAS)
            for dp in DEPTHS:
                for tk in RAW_AND_NULL_TARGET_KEYS:
                    jk = f"{dp}__{tk}"
                    alpha_selected_raw[dp][tk].append(ra_f[jk])
                    for m in METRICS_3:
                        fold_raw_res[dp][tk][m].append(rm_f[jk][m])

            sh_acc = {dp: {tk: {m: 0.0 for m in METRICS_3} for tk in RAW_AND_NULL_TARGET_KEYS} for dp in DEPTHS}
            for k_sh in range(N_CIRC_SHIFTS):
                nm_f, _ = fit_and_eval_ridge_outer_fold(B_null_s[k_sh], story_ids, f, Y_sub_joint, V_sub_joint, RIDGE_ALPHAS)
                for dp in DEPTHS:
                    for tk in RAW_AND_NULL_TARGET_KEYS:
                        jk = f"{dp}__{tk}"
                        for m in METRICS_3:
                            sh_acc[dp][tk][m] += nm_f[jk][m] / float(N_CIRC_SHIFTS)
            for dp in DEPTHS:
                for tk in RAW_AND_NULL_TARGET_KEYS:
                    for m in METRICS_3:
                        fold_null_res[dp][tk][m].append(sh_acc[dp][tk][m])
            del Z_raw_f

        # Word-count-weighted (primary) & unweighted 4-story mean per subject
        for dp in DEPTHS:
            for tk in ALL_TARGET_KEYS:
                for m in METRICS_3:
                    enc_scores_w[dp][tk][m].append(float(np.dot(story_w_norm, fold_enc_res[dp][tk][m])))
                enc_scores_unw[dp][tk].append(float(np.mean(fold_enc_res[dp][tk]["dim_mean_r2"])))
            for tk in RAW_AND_NULL_TARGET_KEYS:
                for m in METRICS_3:
                    raw_scores_w[dp][tk][m].append(float(np.dot(story_w_norm, fold_raw_res[dp][tk][m])))
                    null_scores_w[dp][tk][m].append(float(np.dot(story_w_norm, fold_null_res[dp][tk][m])))

        del B_enc_s, X_raw_s, B_null_s
        gc.collect()
        print(
            f"  [SUBJ {s_idx + 1:2d}/{N_SUBJECTS}] ({time.time() - ts:.1f}s) d30 dim_R2: "
            f"enc_C5={enc_scores_w['d30']['C5']['dim_mean_r2'][-1]:.5f} "
            f"null_C5={null_scores_w['d30']['C5']['dim_mean_r2'][-1]:.5f} "
            f"raw_C5={raw_scores_w['d30']['C5']['dim_mean_r2'][-1]:.5f} "
            f"C4={enc_scores_w['d30']['C4_no_llama']['dim_mean_r2'][-1]:.5f} "
            f"Llama_standin={enc_scores_w['d30']['llama31_8b_standin']['dim_mean_r2'][-1]:.5f}",
            flush=True,
        )

    # Clean GPU unload of universal-brain-base
    del enc
    gc.collect()
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    resid_mb = round(torch.cuda.memory_allocated(dev) / (1024.0 * 1024.0), 2)
    assert resid_mb < 128.0, f"Post-unload VRAM leak after universal-brain-base: {resid_mb} MB"

    # ==== PHASE 4: Paired Subject Bootstrap, Labels (CONTAMINATION=True), Blind Referee & Report ====
    results_by_depth: dict[str, Any] = {}
    for dp in DEPTHS:
        enc_agg = {
            tk: {
                **{m: summarize_subject_aggregate(enc_scores_w[dp][tk][m]) for m in METRICS_3},
                "unweighted_4story_dim_mean_r2": summarize_subject_aggregate(enc_scores_unw[dp][tk]),
                "ridge_alpha_median": float(np.median(alpha_selected_enc[dp][tk])),
                "ridge_alpha_min": float(np.min(alpha_selected_enc[dp][tk])),
                "ridge_alpha_max": float(np.max(alpha_selected_enc[dp][tk])),
            }
            for tk in ALL_TARGET_KEYS
        }
        raw_agg = {
            tk: {
                **{m: summarize_subject_aggregate(raw_scores_w[dp][tk][m]) for m in METRICS_3},
                "ridge_alpha_median": float(np.median(alpha_selected_raw[dp][tk])),
                "ridge_alpha_min": float(np.min(alpha_selected_raw[dp][tk])),
                "ridge_alpha_max": float(np.max(alpha_selected_raw[dp][tk])),
            }
            for tk in RAW_AND_NULL_TARGET_KEYS
        }
        null_agg = {
            tk: {m: summarize_subject_aggregate(null_scores_w[dp][tk][m]) for m in METRICS_3}
            for tk in RAW_AND_NULL_TARGET_KEYS
        }

        # Paired bootstraps across all 3 R^2 metrics
        contrasts_by_metric: dict[str, Any] = {}
        for m in METRICS_3:
            # Find best single family by mean R^2 on this metric
            best_fam = max(FAMILIES_5, key=lambda fk: float(np.mean(enc_scores_w[dp][fk][m])))
            contrasts_by_metric[m] = {
                "BR_SIGNAL_enc_C5_minus_null_C5": paired_subject_bootstrap(
                    enc_scores_w[dp]["C5"][m], null_scores_w[dp]["C5"][m], SEED_BR_BOOT, BOOT_REPS,
                ),
                "BR_SHARED_BEYOND_TARGET_enc_C4_no_llama_minus_llama_standin": paired_subject_bootstrap(
                    enc_scores_w[dp]["C4_no_llama"][m], enc_scores_w[dp]["llama31_8b_standin"][m], SEED_BR_BOOT, BOOT_REPS,
                ),
                "BR_ENCODER_ADDS_enc_C5_minus_raw_pca768_C5": paired_subject_bootstrap(
                    enc_scores_w[dp]["C5"][m], raw_scores_w[dp]["C5"][m], SEED_BR_BOOT, BOOT_REPS,
                ),
                "report_only_enc_C5_minus_llama_standin": paired_subject_bootstrap(
                    enc_scores_w[dp]["C5"][m], enc_scores_w[dp]["llama31_8b_standin"][m], SEED_BR_BOOT, BOOT_REPS,
                ),
                "report_only_enc_C5_minus_best_single_family": {
                    "best_single_family": best_fam,
                    **paired_subject_bootstrap(enc_scores_w[dp]["C5"][m], enc_scores_w[dp][best_fam][m], SEED_BR_BOOT, BOOT_REPS),
                },
                "report_only_enc_C5_minus_smoothing_control_llama_standin_gpa5": paired_subject_bootstrap(
                    enc_scores_w[dp]["C5"][m], enc_scores_w[dp]["smoothing_control_llama_standin_gpa5"][m], SEED_BR_BOOT, BOOT_REPS,
                ),
                "report_only_enc_C5_minus_smoothing_control_llama_standin_native5": paired_subject_bootstrap(
                    enc_scores_w[dp]["C5"][m], enc_scores_w[dp]["smoothing_control_llama_standin_native5"][m], SEED_BR_BOOT, BOOT_REPS,
                ),
                "report_only_enc_llama_standin_minus_null_llama_standin": paired_subject_bootstrap(
                    enc_scores_w[dp]["llama31_8b_standin"][m], null_scores_w[dp]["llama31_8b_standin"][m], SEED_BR_BOOT, BOOT_REPS,
                ),
                "report_only_enc_C4_no_llama_minus_null_C4": paired_subject_bootstrap(
                    enc_scores_w[dp]["C4_no_llama"][m], null_scores_w[dp]["C4_no_llama"][m], SEED_BR_BOOT, BOOT_REPS,
                ),
                "report_only_enc_llama_standin_minus_raw_llama_standin": paired_subject_bootstrap(
                    enc_scores_w[dp]["llama31_8b_standin"][m], raw_scores_w[dp]["llama31_8b_standin"][m], SEED_BR_BOOT, BOOT_REPS,
                ),
            }

        results_by_depth[dp] = {
            "geometry_and_similarity": geom_diag[dp],
            "encoder_targets": enc_agg,
            "raw_signal_pca768_baseline": raw_agg,
            "circular_shift_null_20x": null_agg,
            "paired_contrasts_12subj": contrasts_by_metric,
        }

    c30 = results_by_depth["d30"]["paired_contrasts_12subj"]["dim_mean_r2"]
    c50 = results_by_depth["d50"]["paired_contrasts_12subj"]["dim_mean_r2"]
    labels, referee = classify_item_br_and_score_referee(
        c30["BR_SIGNAL_enc_C5_minus_null_C5"],
        c30["BR_SHARED_BEYOND_TARGET_enc_C4_no_llama_minus_llama_standin"],
        c30["BR_ENCODER_ADDS_enc_C5_minus_raw_pca768_C5"],
        contaminated=True,
        d50_boots={
            "sig": c50["BR_SIGNAL_enc_C5_minus_null_C5"],
            "shared": c50["BR_SHARED_BEYOND_TARGET_enc_C4_no_llama_minus_llama_standin"],
            "enc_adds": c50["BR_ENCODER_ADDS_enc_C5_minus_raw_pca768_C5"],
        },
    )

    free_gb_end = round(shutil.disk_usage("/").free / (1024 ** 3), 2)
    report = {
        "status": "OK",
        "schema_version": EVAL_SCHEMA_VERSION,
        "experiment": "item_br_universal_brain_jpl_shape",
        "authority_ref": "AUTHOR'S NOTE 2026-12-09 06:11 PT + 07:04 PT Item BR",
        "open_book_disclaimer": (
            "Exploratory forward-only brain-encoder representation study (0 training, 0 paper/ diffs, "
            "zero stimulus text stored, subjects aggregated with zero subject-identifying fields). "
            "Brain-model results stay exploratory."
        ),
        "zero_text_stored": True,
        "zero_subject_identifying_fields": True,
        "allow_tf32": False,
        "step0_model_and_contamination_audit": step0_audit,
        "text_models_provenance": {
            "precision_note_0704pt": (
                "CUDA host runs bf16 original PyTorch/safetensors weights (gemma-4-E4B base, Mistral-7B-Instruct-v0.3); "
                "Mac disk-cascade fallback runs bf16 original safetensors (Llama-3.1-8B-Instruct via mlx_lm) and MLX quantized "
                "variants (Qwen3.5-9B-MLX-8bit, Inkling-2-Mini-4bit), whereas Sec 4.1 ran MLX quantized variants + gemma-4-E4B-it. "
                "gemma-4-E4B-it was NOT downloaded (not approved). meta-llama/Llama-3.2-3B returned 403 Forbidden (no existing access, "
                "gated access never requested), so EVERY Llama comparison uses Llama-3.1-8B-Instruct as a labeled 'stand-in'."
            ),
            "chunks_manifest_sha256": chunks_sha,
            "n_chunks": EXPECTED_N_CHUNKS,
            "n_words": EXPECTED_N_WORDS,
            "story_word_counts": list(EXPECTED_STORY_WORD_COUNTS),
            "cuda_models": {"gemma4_e4b": g4_meta, "mistral7b": mi_meta},
            "mac_mlx_companion": {
                "npz_sha256": mac_meta["npz_sha256"],
                "script_sha256": mac_meta["script_sha256"],
                "models": mac_meta["models"],
            },
        },
        "brain_extraction_audit": {
            "n_subjects_aggregated": N_SUBJECTS,
            "n_stories": N_STORIES,
            "window_sec": WINDOW_SEC,
            "time_patch_sec": PATCH_SEC,
            "twin_half_patch_shift_sec": HALF_PATCH_SHIFT_SEC,
            "word_averaging_window_ms": [200, 600],
            "min_patches_per_word_observed": int(min_patches_per_word_global),
            "valid_channels_observed": sorted(n_valid_ch_observed),
            "raw_pca_k": PCA_RAW_K,
            "raw_pca_var_kept_mean_48folds": round(float(np.mean(raw_pca_var_kept_all)), 5),
            "raw_pca_var_kept_min_48folds": round(float(np.min(raw_pca_var_kept_all)), 5),
            "n_circular_shifts": N_CIRC_SHIFTS,
            "min_circular_shift_sec": MIN_CIRC_SHIFT_SEC,
            "ridge_alpha_grid": [float(a) for a in RIDGE_ALPHAS],
            "outer_cv": "4-fold leave-one-story-out (all PCA-256, 10-round GPA, unit-RMS, raw PCA-768, and Ridge fit strictly on training stories)",
            "inner_cv": "3-fold leave-one-story-out on training stories",
        },
        "seeds": {
            "paired_subject_bootstrap_seed": SEED_BR_BOOT,
            "paired_subject_bootstrap_reps": BOOT_REPS,
            "unit_test_seed": SEED_BR_UNIT,
        },
        "labels_0611_0704pt": labels,
        "referee_scorecard_0611_0704pt": referee,
        "results_by_depth": results_by_depth,
        "disk_free_gb_post_run": free_gb_end,
        "post_unload_vram_mb": resid_mb,
        "env": {"python": platform.python_version()},
        "elapsed_sec": round(time.time() - t0, 2),
        "script_sha256": sha256_file(Path(__file__)),
    }

    rep_str = json.dumps(report, allow_nan=False)
    _assert_br_report_clean(rep_str, "item_br_report")
    atomic_write_json(rep_path, report)
    rsha = sha256_file(rep_path)
    print(
        f"\n[DONE ITEM BR] {rep_path.name} ({rep_path.stat().st_size} B, SHA={rsha}) in {report['elapsed_sec']:.1f}s | "
        f"CONTAMINATION=True | d30 dim_R2: C5={results_by_depth['d30']['encoder_targets']['C5']['dim_mean_r2']['mean']:.5f} "
        f"null={results_by_depth['d30']['circular_shift_null_20x']['C5']['dim_mean_r2']['mean']:.5f} "
        f"raw={results_by_depth['d30']['raw_signal_pca768_baseline']['C5']['dim_mean_r2']['mean']:.5f} "
        f"C4_no_llama={results_by_depth['d30']['encoder_targets']['C4_no_llama']['dim_mean_r2']['mean']:.5f} "
        f"Llama_standin={results_by_depth['d30']['encoder_targets']['llama31_8b_standin']['dim_mean_r2']['mean']:.5f} | "
        f"BR_SIGNAL={labels['BR_SIGNAL']['value']} BR_SHARED={labels['BR_SHARED_BEYOND_TARGET']['value']} "
        f"BR_ENC_ADDS={labels['BR_ENCODER_ADDS']['value']} | ref={referee['score_str']} | post_vram={resid_mb:.2f} MB",
        flush=True,
    )


def main() -> None:
    ap = argparse.ArgumentParser(description="Item BR: Universal Brain encoder vs JPL 5-family consensus (exploratory, forward-only).")
    ap.add_argument("--mode", choices=("self_test", "build_chunks", "run"), required=True)
    ap.add_argument("--meg-root", default=None)
    ap.add_argument("--chunks-json", default=None)
    ap.add_argument("--mac-npz", default=None)
    ap.add_argument("--mac-meta", default=None)
    ap.add_argument("--report-path", default=None)
    args = ap.parse_args()
    if args.mode == "self_test":
        mode_self_test()
    elif args.mode == "build_chunks":
        mode_build_chunks(args)
    else:
        mode_run(args)


if __name__ == "__main__":
    main()
