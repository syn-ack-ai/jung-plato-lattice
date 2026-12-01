#!/usr/bin/env python3
"""
Exploratory Part B GPU Extractor — Items 108, 109b, 110, 111, & 113b (Public Data & Public Weights ONLY, BF16 PyTorch CUDA).

STATUS: EXPLORATORY_UNREGISTERED (Referee Note Part B; pre-registered BEFORE running;
forward passes ONLY, zero training, zero paper edits, zero ARN, zero StoryAnalogy, zero Jung CW edition).

Strict Privacy Firewall:
  - Runs on Colab `g4` (or `dreamer`) strictly on PUBLIC datasets & PUBLIC weights ONLY:
      * `aft_real_myths_500.json` (480 included public ATU folktale excerpts)
      * `named_arch235_data.json` (320 public Jung-inspired stories)
      * `nonjung_roles237_data.json` (320 public workplace stories)
      * `family_roles239_data.json` (320 public family stories)
      * `arch229` & `val234` public short pairs (for exact published Sec. 4.8.2 `Q3` projection in Item 109b)
      * `item108d_600_triplets_manifest.json` (600 integer triplet indices, zero tale text)
      * `wm600_ev380_segs.json` (public-domain World Myth 600 train / 380 eval segments ONLY for Item 113b)
  - NEVER accepts, loads, or touches ARN, StoryAnalogy, or Jung CW edition!

Protocol Guarantees:
  - Enforces Item 84f/85 amended native-format BOS gate on EVERY model & task; logs `native_bos_status`,
    `hf_revision_sha`, `dtype`, `n_layers`, `depth_to_layer_idx`, and exact token-count stats.
  - All Item 111 base-vs-chat comparisons use identical stack (`torch + transformers` BF16), raw text input
    (no chat template), and native BOS format for both members of every pair.
  - Item 108d behavioural A/B scoring uses the exact census A/B log-prob format in BOTH option orders
    (`AB` and `BA`) and BOTH input formats (`raw` and `chat`, where chat template exists), storing ONLY
    numerical margins/hits and zero excerpt text.
"""
import argparse
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import re
import time

import numpy as np
import torch
import torch.nn.functional as F
from huggingface_hub import HfApi
from transformers import AutoModelForCausalLM, AutoTokenizer

DEPTHS_6 = (15, 30, 50, 70, 85, 90)
DEPTHS_109B = DEPTHS_6  # Point 3 (2026-11-30): save both word_mean and clause_end at all 6 registered depths

# Concrete public HuggingFace checkpoints (Llama 3.1 is gated & skipped unless already approved; NEVER requests access!)
MODEL_REGISTRY = {
    # Frontier models (Items 108, 109b, 110, 111, 113b)
    "gemma4_31b":       "google/gemma-4-31B-it",
    "gemma4_31b_base":  "google/gemma-4-31B",
    "qwen38_27b":       "Qwen/Qwen3.8-27B",
    # Sec. 4.1 public models + Item 111 concrete base/chat pairs
    "gemma4_e4b":       "google/gemma-4-E4B-it",
    "gemma4_e4b_base":  "google/gemma-4-E4B",
    "qwen35_9b":        "Qwen/Qwen3.5-9B",
    "qwen35_9b_base":   "Qwen/Qwen3.5-9B-Base",
    "qwen3_06b":        "Qwen/Qwen3-0.6B",
    "qwen3_06b_base":   "Qwen/Qwen3-0.6B-Base",
    "mistral7b":        "mistralai/Mistral-7B-Instruct-v0.3",
    "mistral7b_base":   "mistralai/Mistral-7B-v0.3",
    "phi4_mini":        "microsoft/Phi-4-mini-instruct",
    "olmo3_7b":         "allenai/Olmo-3-7B-Instruct",
    "olmo3_7b_base":    "allenai/Olmo-3-1025-7B",
    "olmo3_7b_sft":     "allenai/Olmo-3-7B-Instruct-SFT",
    "olmo3_7b_dpo":     "allenai/Olmo-3-7B-Instruct-DPO",
    # Gated — strictly read-only check; skipped automatically if not already approved
    "llama31_8b":       "meta-llama/Llama-3.1-8B-Instruct",
    "llama31_8b_base":  "meta-llama/Llama-3.1-8B",
    # Item 116h secondary size ladders (Gemma 4 & Qwen3.5, all public ungated HF repos)
    "gemma4_e2b":       "google/gemma-4-E2B-it",
    "gemma4_e2b_base":  "google/gemma-4-E2B",
    "gemma4_12b":       "google/gemma-4-12B-it",
    "gemma4_12b_base":  "google/gemma-4-12B",
    "gemma4_26b_a4b":       "google/gemma-4-26B-A4B-it",
    "gemma4_26b_a4b_base":  "google/gemma-4-26B-A4B",
    "qwen35_08b":       "Qwen/Qwen3.5-0.8B",
    "qwen35_08b_base":  "Qwen/Qwen3.5-0.8B-Base",
    "qwen35_2b":        "Qwen/Qwen3.5-2B",
    "qwen35_2b_base":   "Qwen/Qwen3.5-2B-Base",
    "qwen35_4b":        "Qwen/Qwen3.5-4B",
    "qwen35_4b_base":   "Qwen/Qwen3.5-4B-Base",
    "qwen35_35b_a3b":       "Qwen/Qwen3.5-35B-A3B",
    "qwen35_35b_a3b_base":  "Qwen/Qwen3.5-35B-A3B-Base",
}


_BOS_DETECT_CACHE = {}


def _detect_native_bos_85(tok) -> tuple:
    """Exact Item 84f/85 amended native-format BOS detector (synced 2026-11-30 bug fix).
    Returns (native_requires_bos, bos_id, bos_eq_eos, encode_prepends_bos, chat_starts_bos)."""
    key = (id(tok), str(getattr(tok, "name_or_path", "")))
    if key in _BOS_DETECT_CACHE:
        return _BOS_DETECT_CACHE[key]
    bos_id = getattr(tok, "bos_token_id", None)
    eos_id = getattr(tok, "eos_token_id", None)
    if isinstance(eos_id, (list, tuple)):
        bos_eq_eos = (bos_id is not None) and (bos_id in eos_id)
    else:
        bos_eq_eos = (bos_id is not None) and (bos_id == eos_id)

    probe_default = tok.encode("Hello world.", add_special_tokens=True)
    encode_prepends_bos = bool(bos_id is not None and len(probe_default) > 0 and probe_default[0] == bos_id)

    chat_starts_bos = False
    if getattr(tok, "chat_template", None):
        try:
            cs = tok.apply_chat_template([{"role": "user", "content": "Hello."}], tokenize=False, add_generation_prompt=True)
            bos_tok_str = getattr(tok, "bos_token", None)
            if bos_tok_str and cs.startswith(bos_tok_str):
                chat_starts_bos = True
            else:
                r_ids = tok.encode(cs, add_special_tokens=False)
                if bos_id is not None and r_ids and r_ids[0] == bos_id:
                    chat_starts_bos = True
        except Exception:
            chat_starts_bos = False

    repo_l = str(getattr(tok, "name_or_path", "")).lower()
    family_native_bos = any(k in repo_l for k in ("gemma", "llama", "mistral"))
    native_requires_bos = bool(
        (bos_id is not None)
        and (not bos_eq_eos)
        and (encode_prepends_bos or chat_starts_bos or bool(getattr(tok, "add_bos_token", False)) or family_native_bos)
    )
    res = (native_requires_bos, (int(bos_id) if bos_id is not None else None), bos_eq_eos, encode_prepends_bos, chat_starts_bos)
    _BOS_DETECT_CACHE[key] = res
    return res


def _check_native_bos_84f_85(model_key: str, tok, all_id_seqs: list) -> dict:
    """Exact Item 84f/85 amended native-format BOS gate."""
    native_requires_bos, bos_id, bos_eq_eos, encode_prepends_bos, chat_starts_bos = _detect_native_bos_85(tok)
    n_texts = len(all_id_seqs)
    n_began = sum(1 for ids in all_id_seqs if bos_id is not None and len(ids) > 0 and ids[0] == bos_id)
    passed = True
    if native_requires_bos and n_began != n_texts:
        passed = False
    if (not native_requires_bos) and n_began != 0:
        passed = False
    status = "native: bos" if native_requires_bos else "native: none"
    rec = {
        "model_key": model_key,
        "tokenizer_bos_token_id": int(bos_id) if bos_id is not None else None,
        "bos_equals_eos": bool(bos_eq_eos),
        "encode_default_prepends_bos": bool(encode_prepends_bos),
        "chat_template_starts_with_bos": bool(chat_starts_bos),
        "native_format_begins_with_bos": bool(native_requires_bos),
        "native_bos_status": status,
        "n_texts": int(n_texts),
        "n_texts_began_with_bos": int(n_began),
        "bos_84f_gate_passed": bool(passed),
    }
    assert passed, f"Item 84f/85 BOS GATE FAILED for {model_key}: {rec}"
    return rec


def _encode_native_raw(tok, text: str, max_len: int = 1024) -> list:
    """Encode raw text strictly enforcing the Item 85 native-format BOS rule."""
    native_requires_bos, bos_id, _, _, _ = _detect_native_bos_85(tok)
    ids = tok.encode(text.strip(), add_special_tokens=False)
    if native_requires_bos:
        assert bos_id is not None
        if not ids or ids[0] != bos_id:
            ids = [bos_id] + list(ids)
    if len(ids) > max_len:
        ids = ids[:max_len]
    return [int(x) for x in ids]


def _split_passage_clauses(text: str, n_pts: int = 8) -> list:
    """Exact published clause-end segmentation from `plato_data.py`."""
    text = text.strip()
    if not text:
        return []
    cands = [m.end() for m in re.finditer(r"(?:[.!?;:]|\n)\s+", text)]
    if len(cands) < n_pts:
        cands = sorted(set(cands) | {m.end() for m in re.finditer(r",\s+", text)})
    L = len(text)
    if not cands:
        cands = [m.end() for m in re.finditer(r"\s+", text)]
    chosen = []
    for k in range(1, n_pts):
        tgt = int(round(L * k / n_pts))
        best = min(cands, key=lambda c: abs(c - tgt)) if cands else tgt
        if 15 <= best <= L - 15 and (not chosen or best - chosen[-1] >= 15):
            chosen.append(best)
    chosen.append(L)
    segs = []
    prev = 0
    for pos in chosen:
        if pos > prev:
            segs.append(text[prev:pos])
            prev = pos
    assert "".join(segs) == text
    return segs


def _boundary_token_indices(tok, segs: list, max_len: int = 1024):
    """Exact published `plato_data.boundary_token_indices` under native encoding."""
    full_text = "".join(segs)
    full_ids = _encode_native_raw(tok, full_text, max_len=max_len)
    if len(full_ids) < 2:
        return full_ids, [0] if full_ids else []
    pts = []
    acc = ""
    for j, s in enumerate(segs):
        acc += s
        if j == len(segs) - 1:
            idx = len(full_ids) - 1
        else:
            p_ids = _encode_native_raw(tok, acc.rstrip(), max_len=max_len)
            idx = max(1, min(len(full_ids) - 1, len(p_ids) - 1))
        if not pts or idx > pts[-1]:
            pts.append(idx)
    return full_ids, pts


UNICODE_WORD_RE = re.compile(r"[^\W_]+", re.UNICODE)


def _word_end_token_indices(tok, text: str, ids: list) -> list:
    """Exact registered `word_mean` read positions: last sub-token of every Unicode word
    `[^\\W_]+` (excluding token 0), aligned to the exact native-BOS `ids` sequence."""
    T = len(ids)
    if T <= 1:
        return [0] if T == 1 else []
    min_tok = 1
    txt = text.strip()
    if getattr(tok, "is_fast", False):
        try:
            enc = tok(txt, add_special_tokens=False, return_offsets_mapping=True)
            raw_ids = list(enc["input_ids"])
            offsets = list(enc["offset_mapping"])
            native_req, bos_id, _, _, _ = _detect_native_bos_85(tok)
            if native_req and bos_id is not None and ids[0] == bos_id and (not raw_ids or raw_ids[0] != bos_id):
                offsets = [(0, 0)] + offsets
            elif len(ids) == len(raw_ids) + 1:
                offsets = [(0, 0)] + offsets
            offsets = offsets[:T]
            if len(offsets) == T:
                word_ends = []
                ti = min_tok
                for m in UNICODE_WORD_RE.finditer(txt):
                    ws, we = m.span()
                    while ti < T and offsets[ti][1] <= ws:
                        ti += 1
                    last_t = -1
                    tj = ti
                    while tj < T and offsets[tj][0] < we:
                        if offsets[tj][1] > ws:
                            last_t = tj
                        tj += 1
                    if last_t >= min_tok:
                        word_ends.append(last_t)
                if word_ends:
                    return word_ends
        except Exception:
            pass
    # Slow-tokenizer fallback: non-tok0 alnum tokens whose successor starts with whitespace/punct
    pieces = [tok.decode([ids[i]], skip_special_tokens=True) for i in range(T)]
    word_ends = []
    for i in range(min_tok, T):
        if any(ch.isalnum() for ch in pieces[i]):
            if i == T - 1 or (pieces[i + 1] and not pieces[i + 1][0].isalnum()):
                word_ends.append(i)
    return word_ends if word_ends else list(range(min_tok, T))


def _content_token_mask(tok, ids: list) -> np.ndarray:
    """Boolean mask of length len(ids): True for non-token-0 tokens containing at least one alphanumeric char."""
    n = len(ids)
    mask = np.zeros(n, dtype=bool)
    if n <= 1:
        mask[:] = True
        return mask
    for i in range(1, n):
        s = tok.decode([ids[i]], skip_special_tokens=True)
        if any(ch.isalnum() for ch in s):
            mask[i] = True
    if not mask.any():
        mask[1:] = True
    return mask


def _find_decoder_layers_and_embed(model):
    """Locate transformer decoder layers & input embedding table across Gemma 4 / Qwen 3.5/3.8 / Mistral / Phi / OLMo."""
    emb = model.get_input_embeddings()
    if hasattr(model, "model"):
        m = model.model
        if hasattr(m, "language_model") and hasattr(m.language_model, "layers"):
            return m.language_model.layers, emb
        if hasattr(m, "layers"):
            return m.layers, emb
    if hasattr(model, "language_model") and hasattr(model.language_model, "model") and hasattr(model.language_model.model, "layers"):
        return model.language_model.model.layers, emb
    if hasattr(model, "layers"):
        return model.layers, emb
    raise RuntimeError(f"Could not locate decoder layers on {type(model)}")


def _depth_to_layer_idx(n_layers: int, depth_pct: int) -> int:
    return max(0, min(n_layers - 1, int(round((depth_pct / 100.0) * (n_layers - 1)))))


def _load_model_bf16(repo_id: str, hf_token: str = None):
    api = HfApi(token=hf_token)
    try:
        info = api.model_info(repo_id)
        api.get_paths_info(repo_id, paths=["config.json"])
        rev_sha = str(info.sha)
    except Exception as e:
        raise PermissionError(f"Model {repo_id} not accessible (gated or missing): {type(e).__name__}: {e}")

    tok = AutoTokenizer.from_pretrained(repo_id, token=hf_token, trust_remote_code=False)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id if isinstance(tok.eos_token_id, int) else (tok.eos_token_id[0] if tok.eos_token_id else 0)
    try:
        model = AutoModelForCausalLM.from_pretrained(
            repo_id,
            dtype=torch.bfloat16,
            device_map={"": 0},
            token=hf_token,
            trust_remote_code=False,
        )
    except Exception:
        from transformers import AutoModelForImageTextToText
        model = AutoModelForImageTextToText.from_pretrained(
            repo_id,
            dtype=torch.bfloat16,
            device_map={"": 0},
            token=hf_token,
            trust_remote_code=False,
        )
    model.eval()
    return model, tok, rev_sha


def _forward_hidden_only(model, inp, att):
    """Run forward pass through transformer backbone without materializing full-sequence vocab logits."""
    if hasattr(model, "model"):
        m = model.model
        if hasattr(m, "language_model"):
            return m.language_model(input_ids=inp, attention_mask=att, use_cache=False)
        return m(input_ids=inp, attention_mask=att, use_cache=False)
    return model(input_ids=inp, attention_mask=att, use_cache=False)


@torch.no_grad()
def _extract_corpus_6depth(model, tok, layers, emb_layer, texts: list, depths: tuple, batch_size: int = 8, max_len: int = 2048):
    """Extract `emb_mean` (excl tok0), and at each depth `mean_excl_tok0`, `last_token`,
    `word_mean` (registered whole-story word-end mean), and `clause_end` (registered clause-end mean)."""
    dev = next(model.parameters()).device
    pad_id = int(tok.pad_token_id)
    n_layers = len(layers)
    d2li = {d: _depth_to_layer_idx(n_layers, d) for d in depths}
    uniq_lis = sorted(set(d2li.values()))

    seqs, wends_list, cends_list = [], [], []
    for t in texts:
        segs = _split_passage_clauses(t, n_pts=8)
        ids, cpts = _boundary_token_indices(tok, segs, max_len=max_len)
        seqs.append(ids)
        cends_list.append(cpts if cpts else [len(ids) - 1])
        wends_list.append(_word_end_token_indices(tok, "".join(segs), ids))
    N = len(seqs)
    d_model = int(emb_layer.weight.shape[1])

    emb_out = np.zeros((N, d_model), dtype=np.float32)
    mean_out = {d: np.zeros((N, d_model), dtype=np.float32) for d in depths}
    last_out = {d: np.zeros((N, d_model), dtype=np.float32) for d in depths}
    word_out = {d: np.zeros((N, d_model), dtype=np.float32) for d in depths}
    clause_out = {d: np.zeros((N, d_model), dtype=np.float32) for d in depths}
    tok_lens = np.array([len(s) for s in seqs], dtype=np.int32)

    cap = {}
    hooks = [
        layers[li].register_forward_hook(
            lambda _m, _i, out, idx=li: cap.__setitem__(idx, (out[0] if isinstance(out, tuple) else out).detach())
        )
        for li in uniq_lis
    ]
    try:
        # Automatic 1-pair padded-batch vs B=1 parity check (falls back to B=1 if architecture sensitive to right-pad)
        eff_bs = int(batch_size)
        if eff_bs > 1 and N >= 2:
            s0_t, s1_t = seqs[0], seqs[1]
            if len(s0_t) == len(s1_t):
                for kk in range(2, min(N, 20)):
                    if len(seqs[kk]) != len(s0_t):
                        s1_t = seqs[kk]
                        break
            if len(s0_t) != len(s1_t):
                short_s, long_s = (s0_t, s1_t) if len(s0_t) < len(s1_t) else (s1_t, s0_t)
                cap.clear()
                inp1 = torch.tensor([short_s], dtype=torch.long, device=dev)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    _forward_hidden_only(model, inp1, torch.ones_like(inp1))
                h_single = cap[d2li[depths[-1]]][0, len(short_s) - 1].float().cpu().numpy()
                cap.clear()
                ml_t = len(long_s)
                inp2 = torch.full((2, ml_t), pad_id, dtype=torch.long, device=dev)
                att2 = torch.zeros((2, ml_t), dtype=torch.long, device=dev)
                inp2[0, : len(short_s)] = torch.tensor(short_s, dtype=torch.long, device=dev); att2[0, : len(short_s)] = 1
                inp2[1, : len(long_s)] = torch.tensor(long_s, dtype=torch.long, device=dev); att2[1, : len(long_s)] = 1
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    _forward_hidden_only(model, inp2, att2)
                h_pad = cap[d2li[depths[-1]]][0, len(short_s) - 1].float().cpu().numpy()
                cap.clear()
                rel_diff = float(np.linalg.norm(h_single - h_pad) / max(1e-8, np.linalg.norm(h_single)))
                if rel_diff > 0.01:
                    print(f"  [PARTB:PAD_GUARD] padded rel_diff={rel_diff:.4f} > 0.01 -> falling back to batch_size=1", flush=True)
                    eff_bs = 1

        # Sort by length for minimal padding overhead, restore original order
        order = sorted(range(N), key=lambda i: len(seqs[i]))
        for s0 in range(0, N, eff_bs):
            b_idx = order[s0 : s0 + eff_bs]
            ml = max(len(seqs[i]) for i in b_idx)
            inp = torch.full((len(b_idx), ml), pad_id, dtype=torch.long, device=dev)
            att = torch.zeros((len(b_idx), ml), dtype=torch.long, device=dev)
            for bi, orig_i in enumerate(b_idx):
                s = seqs[orig_i]
                inp[bi, : len(s)] = torch.tensor(s, dtype=torch.long, device=dev)
                att[bi, : len(s)] = 1

            # Input embedding mean (excl token 0)
            e_h = emb_layer(inp).float()
            for bi, orig_i in enumerate(b_idx):
                L = len(seqs[orig_i])
                emb_out[orig_i] = (e_h[bi, 1:L].mean(dim=0) if L > 1 else e_h[bi, 0]).cpu().numpy()
            del e_h

            cap.clear()
            with torch.autocast("cuda", dtype=torch.bfloat16):
                _forward_hidden_only(model, inp, att)

            for d in depths:
                h_d = cap[d2li[d]].float()
                for bi, orig_i in enumerate(b_idx):
                    L = len(seqs[orig_i])
                    h_seq = h_d[bi, :L].cpu().numpy()
                    last_out[d][orig_i] = h_seq[L - 1]
                    mean_out[d][orig_i] = h_seq[1:].mean(axis=0) if L > 1 else h_seq[0]
                    word_out[d][orig_i] = h_seq[wends_list[orig_i]].mean(axis=0)
                    clause_out[d][orig_i] = h_seq[cends_list[orig_i]].mean(axis=0)
            cap.clear()
            del inp, att
    finally:
        for hk in hooks:
            hk.remove()
    return seqs, tok_lens, emb_out, mean_out, last_out, word_out, clause_out, d2li


@torch.no_grad()
def _extract_corpus_109b_pools(model, tok, layers, texts: list, depths: tuple = DEPTHS_6, batch_size: int = 8, max_len: int = 2048):
    """Extract `clause_end`, `word_mean`, `content_mean`, and `mean_excl_tok0` at ALL 6 depths (15..90%) for Item 109b + Wave B1/B2."""
    dev = next(model.parameters()).device
    pad_id = int(tok.pad_token_id)
    n_layers = len(layers)
    d2li = {d: _depth_to_layer_idx(n_layers, d) for d in depths}
    uniq_lis = sorted(set(d2li.values()))

    seqs, pts_list, wends_list, content_masks = [], [], [], []
    for t in texts:
        segs = _split_passage_clauses(t, n_pts=8)
        ids, pts = _boundary_token_indices(tok, segs, max_len=max_len)
        seqs.append(ids)
        pts_list.append(pts if pts else [len(ids) - 1])
        wends_list.append(_word_end_token_indices(tok, "".join(segs), ids))
        content_masks.append(_content_token_mask(tok, ids))

    N = len(seqs)
    d_model = int(model.get_input_embeddings().weight.shape[1])
    out_ce = {d: np.zeros((N, d_model), dtype=np.float32) for d in depths}
    out_wm = {d: np.zeros((N, d_model), dtype=np.float32) for d in depths}
    out_cm = {d: np.zeros((N, d_model), dtype=np.float32) for d in depths}
    out_me = {d: np.zeros((N, d_model), dtype=np.float32) for d in depths}

    cap = {}
    hooks = [
        layers[li].register_forward_hook(
            lambda _m, _i, out, idx=li: cap.__setitem__(idx, (out[0] if isinstance(out, tuple) else out).detach())
        )
        for li in uniq_lis
    ]
    try:
        eff_bs = int(batch_size)
        if eff_bs > 1 and N >= 2:
            s0_t, s1_t = seqs[0], seqs[1]
            if len(s0_t) == len(s1_t):
                for kk in range(2, min(N, 20)):
                    if len(seqs[kk]) != len(s0_t):
                        s1_t = seqs[kk]
                        break
            if len(s0_t) != len(s1_t):
                short_s, long_s = (s0_t, s1_t) if len(s0_t) < len(s1_t) else (s1_t, s0_t)
                cap.clear()
                inp1 = torch.tensor([short_s], dtype=torch.long, device=dev)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    _forward_hidden_only(model, inp1, torch.ones_like(inp1))
                h_single = cap[d2li[depths[-1]]][0, len(short_s) - 1].float().cpu().numpy()
                cap.clear()
                inp2 = torch.full((2, len(long_s)), pad_id, dtype=torch.long, device=dev)
                att2 = torch.zeros((2, len(long_s)), dtype=torch.long, device=dev)
                inp2[0, : len(short_s)] = torch.tensor(short_s, dtype=torch.long, device=dev); att2[0, : len(short_s)] = 1
                inp2[1, : len(long_s)] = torch.tensor(long_s, dtype=torch.long, device=dev); att2[1, : len(long_s)] = 1
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    _forward_hidden_only(model, inp2, att2)
                h_pad = cap[d2li[depths[-1]]][0, len(short_s) - 1].float().cpu().numpy()
                cap.clear()
                rel_diff = float(np.linalg.norm(h_single - h_pad) / max(1e-8, np.linalg.norm(h_single)))
                if rel_diff > 0.01:
                    print(f"  [109B:PAD_GUARD] padded rel_diff={rel_diff:.4f} > 0.01 -> falling back to batch_size=1", flush=True)
                    eff_bs = 1

        order = sorted(range(N), key=lambda i: len(seqs[i]))
        for s0 in range(0, N, eff_bs):
            b_idx = order[s0 : s0 + eff_bs]
            ml = max(len(seqs[i]) for i in b_idx)
            inp = torch.full((len(b_idx), ml), pad_id, dtype=torch.long, device=dev)
            att = torch.zeros((len(b_idx), ml), dtype=torch.long, device=dev)
            for bi, orig_i in enumerate(b_idx):
                s = seqs[orig_i]
                inp[bi, : len(s)] = torch.tensor(s, dtype=torch.long, device=dev)
                att[bi, : len(s)] = 1
            cap.clear()
            with torch.autocast("cuda", dtype=torch.bfloat16):
                _forward_hidden_only(model, inp, att)
            for d in depths:
                h_d = cap[d2li[d]].float()
                for bi, orig_i in enumerate(b_idx):
                    L = len(seqs[orig_i])
                    h_seq = h_d[bi, :L].cpu().numpy()
                    out_ce[d][orig_i] = h_seq[pts_list[orig_i]].mean(axis=0)
                    out_wm[d][orig_i] = h_seq[wends_list[orig_i]].mean(axis=0)
                    out_cm[d][orig_i] = h_seq[content_masks[orig_i]].mean(axis=0)
                    out_me[d][orig_i] = h_seq[1:].mean(axis=0) if L > 1 else h_seq[0]
            cap.clear()
            del inp, att
    finally:
        for hk in hooks:
            hk.remove()
    return seqs, out_ce, out_wm, out_cm, out_me, d2li


@torch.no_grad()
def _extract_segs_corpus_6depth(model, tok, layers, segs_list: list, depths: tuple = DEPTHS_6, batch_size: int = 8, max_len: int = 2048, allow_skip_mismatch: bool = True):
    """Extract exact PUNCT boundary_token_indices states on a segmented corpus (Sec. 4.1 for Items 114/116, or WM 600/380 for Item 113b)."""
    dev = next(model.parameters()).device
    pad_id = int(tok.pad_token_id)
    n_layers = len(layers)
    d2li = {d: _depth_to_layer_idx(n_layers, d) for d in depths}
    uniq_lis = sorted(set(d2li.values()))

    N = len(segs_list)
    seqs, pts_list, wends_list = [], [], []
    ok_flags = np.zeros(N, dtype=bool)
    cnts = np.zeros(N, dtype=np.int32)
    valid_indices = []
    for i, segs in enumerate(segs_list):
        ids, pts = _boundary_token_indices(tok, segs, max_len=max_len)
        if len(pts) == len(segs) and len(ids) >= 2:
            ok_flags[i] = True
            cnts[i] = len(pts)
            valid_indices.append(i)
            seqs.append(ids)
            pts_list.append(pts)
            wends_list.append(_word_end_token_indices(tok, "".join(segs), ids))
        elif not allow_skip_mismatch:
            raise AssertionError(f"Segment count mismatch at row {i}: {len(pts)} vs {len(segs)}")

    offs = np.zeros(len(valid_indices) + 1, dtype=np.int32)
    offs[1:] = np.cumsum([len(p) for p in pts_list])
    tot_pts = int(offs[-1])
    emb_layer = model.get_input_embeddings()
    d_model = int(emb_layer.weight.shape[1])
    pts_out = {d: np.zeros((tot_pts, d_model), dtype=np.float16) for d in depths}
    story_out = {d: np.zeros((len(seqs), d_model), dtype=np.float16) for d in depths}
    word_mean_out = {d: np.zeros((len(seqs), d_model), dtype=np.float16) for d in depths}
    clause_mean_out = {d: np.zeros((len(seqs), d_model), dtype=np.float16) for d in depths}
    emb_out = np.zeros((len(seqs), d_model), dtype=np.float16)

    cap = {}
    hooks = [
        layers[li].register_forward_hook(
            lambda _m, _i, out, idx=li: cap.__setitem__(idx, (out[0] if isinstance(out, tuple) else out).detach())
        )
        for li in uniq_lis
    ]
    try:
        # Automatic padded-vs-B=1 parity check
        eff_bs = int(batch_size)
        if eff_bs > 1 and len(seqs) >= 2:
            s0_t, s1_t = seqs[0], seqs[1]
            for kk in range(1, min(len(seqs), 20)):
                if len(seqs[kk]) != len(s0_t):
                    s1_t = seqs[kk]
                    break
            if len(s0_t) != len(s1_t):
                short_s, long_s = (s0_t, s1_t) if len(s0_t) < len(s1_t) else (s1_t, s0_t)
                cap.clear()
                inp1 = torch.tensor([short_s], dtype=torch.long, device=dev)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    _forward_hidden_only(model, inp1, torch.ones_like(inp1))
                h_single = cap[d2li[depths[-1]]][0, len(short_s) - 1].float().cpu().numpy()
                cap.clear()
                inp2 = torch.full((2, len(long_s)), pad_id, dtype=torch.long, device=dev)
                att2 = torch.zeros((2, len(long_s)), dtype=torch.long, device=dev)
                inp2[0, : len(short_s)] = torch.tensor(short_s, dtype=torch.long, device=dev); att2[0, : len(short_s)] = 1
                inp2[1, : len(long_s)] = torch.tensor(long_s, dtype=torch.long, device=dev); att2[1, : len(long_s)] = 1
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    _forward_hidden_only(model, inp2, att2)
                h_pad = cap[d2li[depths[-1]]][0, len(short_s) - 1].float().cpu().numpy()
                cap.clear()
                rel_diff = float(np.linalg.norm(h_single - h_pad) / max(1e-8, np.linalg.norm(h_single)))
                if rel_diff > 0.01:
                    print(f"  [SEGS:PAD_GUARD] padded rel_diff={rel_diff:.4f} > 0.01 -> falling back to batch_size=1", flush=True)
                    eff_bs = 1

        order = sorted(range(len(seqs)), key=lambda i: len(seqs[i]))
        for s0 in range(0, len(seqs), eff_bs):
            b_idx = order[s0 : s0 + eff_bs]
            ml = max(len(seqs[i]) for i in b_idx)
            inp = torch.full((len(b_idx), ml), pad_id, dtype=torch.long, device=dev)
            att = torch.zeros((len(b_idx), ml), dtype=torch.long, device=dev)
            for bi, vi in enumerate(b_idx):
                s = seqs[vi]
                inp[bi, : len(s)] = torch.tensor(s, dtype=torch.long, device=dev)
                att[bi, : len(s)] = 1
            cap.clear()
            with torch.autocast("cuda", dtype=torch.bfloat16):
                e_in = emb_layer(inp).float()
                _forward_hidden_only(model, inp, att)
            for bi, vi in enumerate(b_idx):
                L = len(seqs[vi])
                e_slice = e_in[bi, 1:L] if L > 1 else e_in[bi, :L]
                emb_out[vi] = e_slice.mean(dim=0).cpu().numpy().astype(np.float16)
            del e_in
            for d in depths:
                h_d = cap[d2li[d]].float()
                for bi, vi in enumerate(b_idx):
                    L = len(seqs[vi])
                    pts = pts_list[vi]
                    a, b = int(offs[vi]), int(offs[vi + 1])
                    h_vi = h_d[bi, :L].cpu().numpy()
                    pts_out[d][a:b] = h_vi[pts].astype(np.float16)
                    clause_mean_out[d][vi] = h_vi[pts].mean(axis=0).astype(np.float16)
                    word_mean_out[d][vi] = h_vi[wends_list[vi]].mean(axis=0).astype(np.float16)
                    h_slice = h_vi[1:L] if L > 1 else h_vi[:L]
                    story_out[d][vi] = h_slice.mean(axis=0).astype(np.float16)
            cap.clear()
            del inp, att
    finally:
        for hk in hooks:
            hk.remove()
    return seqs, ok_flags, cnts, pts_out, story_out, word_mean_out, clause_mean_out, emb_out, d2li


def _extract_world_myth_113b(model, tok, layers, wm_segs_list: list, depths: tuple = DEPTHS_6, batch_size: int = 8, max_len: int = 2048):
    seqs, _ok, cnts, pts_out, _story_out, word_mean_out, clause_mean_out, _emb_out, d2li = _extract_segs_corpus_6depth(
        model, tok, layers, wm_segs_list, depths=depths, batch_size=batch_size, max_len=max_len, allow_skip_mismatch=False
    )
    return seqs, cnts, pts_out, word_mean_out, clause_mean_out, d2li


def _resolve_ab_token_ids(tok):
    """Resolve single-token IDs for 'A' and 'B' (checking both bare and space-prefixed)."""
    cand_a = tok.encode("A", add_special_tokens=False)
    cand_b = tok.encode("B", add_special_tokens=False)
    assert len(cand_a) >= 1 and len(cand_b) >= 1
    return int(cand_a[-1]), int(cand_b[-1])


@torch.no_grad()
def _score_108d_behavioural_ab(model, tok, aft_480_texts: list, manifest_600: dict, model_key: str, batch_size: int = 4):
    """Score Item 108d behavioural census A/B log-prob on the locked 600 triplets, both orders (AB/BA), raw & chat."""
    dev = next(model.parameters()).device
    pad_id = int(tok.pad_token_id)
    id_A, id_B = _resolve_ab_token_ids(tok)
    triplets = manifest_600["triplets"]

    def _raw_prompt(q_txt: str, optA: str, optB: str) -> str:
        return (
            "Which of the two folktales below belongs to the same underlying tale type "
            "(shared plot structure and narrative pattern, regardless of surface wording or setting) as the Target Folktale?\n\n"
            f"Target Folktale:\n{q_txt.strip()}\n\n"
            f"Option A:\n{optA.strip()}\n\n"
            f"Option B:\n{optB.strip()}\n\n"
            "Answer with a single letter (A or B).\nAnswer: "
        )

    def _chat_prompt_ids(q_txt: str, optA: str, optB: str):
        user_msg = (
            "Which of the two folktales below belongs to the same underlying tale type "
            "(shared plot structure and narrative pattern, regardless of surface wording or setting) as the Target Folktale? "
            "Respond with only the single letter A or B.\n\n"
            f"Target Folktale:\n{q_txt.strip()}\n\n"
            f"Option A:\n{optA.strip()}\n\n"
            f"Option B:\n{optB.strip()}"
        )
        kwargs = dict(tokenize=True, add_generation_prompt=True)
        try:
            ids = tok.apply_chat_template([{"role": "user", "content": user_msg}], enable_thinking=False, **kwargs)
        except TypeError:
            ids = tok.apply_chat_template([{"role": "user", "content": user_msg}], **kwargs)
        if hasattr(ids, "input_ids"):
            ids = ids.input_ids
        if isinstance(ids, list) and ids and isinstance(ids[0], list):
            ids = ids[0]
        return [int(x) for x in ids]

    has_chat = bool(getattr(tok, "chat_template", None))
    formats = ("raw", "chat") if has_chat else ("raw",)
    out_by_fmt = {}

    for fmt in formats:
        seqs_ab, seqs_ba = [], []
        for tr in triplets:
            qt = aft_480_texts[tr["q_row480"]]
            mt = aft_480_texts[tr["m_row480"]]
            dt = aft_480_texts[tr["d_row480"]]
            if fmt == "raw":
                seqs_ab.append(_encode_native_raw(tok, _raw_prompt(qt, mt, dt), max_len=2048))
                seqs_ba.append(_encode_native_raw(tok, _raw_prompt(qt, dt, mt), max_len=2048))
            else:
                seqs_ab.append(_chat_prompt_ids(qt, mt, dt)[:2048])
                seqs_ba.append(_chat_prompt_ids(qt, dt, mt)[:2048])

        bos_audit = _check_native_bos_84f_85(f"{model_key}_108d_{fmt}", tok, seqs_ab + seqs_ba) if fmt == "raw" else {"format": "chat", "n_prompts": len(seqs_ab) * 2}

        def _eval_batch_margins(seqs_list):
            # Returns logP(A) - logP(B) at final position for every prompt
            N = len(seqs_list)
            vals = np.zeros(N, dtype=np.float64)
            order = sorted(range(N), key=lambda i: len(seqs_list[i]))
            for s0 in range(0, N, batch_size):
                b_idx = order[s0 : s0 + batch_size]
                ml = max(len(seqs_list[i]) for i in b_idx)
                inp = torch.full((len(b_idx), ml), pad_id, dtype=torch.long, device=dev)
                att = torch.zeros((len(b_idx), ml), dtype=torch.long, device=dev)
                for bi, orig_i in enumerate(b_idx):
                    s = seqs_list[orig_i]
                    inp[bi, : len(s)] = torch.tensor(s, dtype=torch.long, device=dev)
                    att[bi, : len(s)] = 1
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    if len(b_idx) == 1:
                        try:
                            logits = model(input_ids=inp, attention_mask=att, use_cache=False, logits_to_keep=1).logits
                            last_pos_idx = [0]
                        except TypeError:
                            logits = model(input_ids=inp, attention_mask=att, use_cache=False).logits
                            last_pos_idx = [len(seqs_list[b_idx[0]]) - 1]
                    else:
                        logits = model(input_ids=inp, attention_mask=att, use_cache=False).logits
                        last_pos_idx = [len(seqs_list[oi]) - 1 for oi in b_idx]
                for bi, orig_i in enumerate(b_idx):
                    lp = F.log_softmax(logits[bi, last_pos_idx[bi]].float(), dim=-1)
                    vals[orig_i] = float(lp[id_A].item() - lp[id_B].item())
                del inp, att, logits
            return vals

        m_ab = _eval_batch_margins(seqs_ab)  # positive => prefers match (A)
        m_ba = _eval_batch_margins(seqs_ba)  # negative => prefers match (B)
        # Order-averaged margin for match over distractor
        avg_margin = 0.5 * (m_ab - m_ba)
        hits_avg = (avg_margin > 0.0).astype(np.float64) + 0.5 * (avg_margin == 0.0).astype(np.float64)
        hits_ab = (m_ab > 0.0).astype(np.float64)
        hits_ba = (m_ba < 0.0).astype(np.float64)
        pos_bias_A = float(0.5 * ((m_ab > 0.0).mean() + (m_ba > 0.0).mean()))

        # Type-cluster bootstrap across strata
        atu_types = np.array([tr["atu_type"] for tr in triplets])
        uniq_t = sorted(set(atu_types.tolist()))
        t2i = {t: i for i, t in enumerate(uniq_t)}
        t_idx = np.array([t2i[t] for t in atu_types], dtype=np.int32)

        strata_masks = {
            "all_600": np.ones(len(triplets), dtype=bool),
            "lexically_adversarial": np.array([tr["lexically_adversarial"] for tr in triplets], dtype=bool),
            "lexically_aligned": np.array([not tr["lexically_adversarial"] for tr in triplets], dtype=bool),
            "match_diff_prov_group": np.array([tr["match_diff_prov_group"] for tr in triplets], dtype=bool),
            "match_same_prov_group": np.array([not tr["match_diff_prov_group"] for tr in triplets], dtype=bool),
            "dist_same_division": np.array([tr["dist_same_division"] for tr in triplets], dtype=bool),
            "dist_diff_division": np.array([not tr["dist_same_division"] for tr in triplets], dtype=bool),
        }
        strata_res = {}
        for sn, mk in strata_masks.items():
            h_by_t = np.bincount(t_idx[mk], weights=hits_avg[mk], minlength=len(uniq_t))
            c_by_t = np.bincount(t_idx[mk], minlength=len(uniq_t)).astype(np.float64)
            keep = c_by_t > 0
            h_k, c_k = h_by_t[keep], c_by_t[keep]
            obs = float(h_k.sum() / max(1.0, c_k.sum()))
            rng = np.random.default_rng(108000 + len(sn))
            bi = rng.integers(0, len(h_k), size=(10000, len(h_k)))
            boots = h_k[bi].sum(1) / np.maximum(1.0, c_k[bi].sum(1))
            lo, hi = np.percentile(boots, [2.5, 97.5])
            strata_res[sn] = {
                "n_triplets": int(mk.sum()),
                "n_types": int(len(h_k)),
                "order_avg_acc": round(obs, 5),
                "ci95": [round(float(lo), 5), round(float(hi), 5)],
                "ci95_gt_050": bool(lo > 0.50),
                "mean_order_avg_margin": round(float(avg_margin[mk].mean()), 5),
                "acc_AB_order": round(float(hits_ab[mk].mean()), 5),
                "acc_BA_order": round(float(hits_ba[mk].mean()), 5),
            }
        out_by_fmt[fmt] = {
            "bos_audit": bos_audit,
            "tok_id_A": id_A,
            "tok_id_B": id_B,
            "position_bias_P_A": round(pos_bias_A, 5),
            "strata": strata_res,
            "per_triplet_avg_margin": [round(float(x), 5) for x in avg_margin.tolist()],
            "per_triplet_hit": [float(x) for x in hits_avg.tolist()],
        }
        print(
            f"  [108d {model_key:12s} {fmt:4s}] all={strata_res['all_600']['order_avg_acc']:.4f} {strata_res['all_600']['ci95']} | "
            f"lex_adv={strata_res['lexically_adversarial']['order_avg_acc']:.4f} {strata_res['lexically_adversarial']['ci95']} "
            f"(>0.50? {strata_res['lexically_adversarial']['ci95_gt_050']}) | P(A)={pos_bias_A:.3f}",
            flush=True,
        )
    return out_by_fmt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path, required=True, help="Directory with public JSON inputs ONLY")
    ap.add_argument("--out-dir", type=Path, required=True, help="Output directory for NPZs and metadata JSON")
    ap.add_argument("--models", required=True, help="Comma-separated model keys from MODEL_REGISTRY")
    ap.add_argument("--tasks", required=True, help="Comma-separated tasks from: 108_110,109b,108d,113b,sec41")
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--batch-size-ab", type=int, default=1)
    args = ap.parse_args()

    t_global = time.time()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    hf_token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    if not hf_token and (Path("/root/.cache/huggingface/token")).exists():
        hf_token = Path("/root/.cache/huggingface/token").read_text().strip()

    tasks = [x.strip() for x in args.tasks.split(",") if x.strip()]
    models = [x.strip() for x in args.models.split(",") if x.strip()]

    # Load public datasets (strictly public; zero ARN, zero StoryAnalogy, zero Jung CW)
    aft_all = json.loads((args.data_dir / "aft_real_myths_500.json").read_text(encoding="utf-8"))
    aft_man = json.loads((args.data_dir / "aft_clean248_manifest.json").read_text(encoding="utf-8"))
    aft_480_texts = [str(r["text"]) for r, m in zip(aft_all, aft_man) if bool(m["included"])]
    assert len(aft_480_texts) == 480

    jung_texts = [str(r["text"]) for r in json.loads((args.data_dir / "named_arch235_data.json").read_text(encoding="utf-8"))]
    jobs_texts = [str(r["text"]) for r in json.loads((args.data_dir / "nonjung_roles237_data.json").read_text(encoding="utf-8"))]
    fam_texts = [str(r["text"]) for r in json.loads((args.data_dir / "family_roles239_data.json").read_text(encoding="utf-8"))]
    assert len(jung_texts) == 320 and len(jobs_texts) == 320 and len(fam_texts) == 320

    arch229_pairs, val234_pos, val234_neg = None, None, None
    if "109b" in tasks:
        arch229_pairs = json.loads((args.data_dir / "arch229_pairs.json").read_text(encoding="utf-8"))
        val234_pairs = json.loads((args.data_dir / "val234_pairs.json").read_text(encoding="utf-8"))
        val234_pos = [str(r["pos"]) for r in val234_pairs]
        val234_neg = [str(r["neg"]) for r in val234_pairs]

    man_600 = None
    if "108d" in tasks:
        man_600 = json.loads((args.data_dir / "item108d_600_triplets_manifest.json").read_text(encoding="utf-8"))
        assert len(man_600["triplets"]) == 600

    wm_data = None
    if "113b" in tasks:
        wm_data = json.loads((args.data_dir / "wm600_ev380_segs.json").read_text(encoding="utf-8"))
        assert len(wm_data["train_segs"]) == 600 and len(wm_data["eval_segs"]) == 380

    sec41_data = None
    if "sec41" in tasks:
        sec41_data = json.loads((args.data_dir / "sec41_passages_segs.json").read_text(encoding="utf-8"))
        assert len(sec41_data["train_segs"]) == 3598 and len(sec41_data["eval_segs"]) == 1000

    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    run_meta = {
        "gpu_name": gpu_name,
        "torch_version": torch.__version__,
        "dtype": "bfloat16",
        "privacy_firewall": "PUBLIC_DATA_AND_WEIGHTS_ONLY_ZERO_ARN_ZERO_STORYANALOGY_ZERO_JUNG_CW",
        "models_completed": {},
        "models_skipped": {},
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    }

    for mkey in models:
        assert mkey in MODEL_REGISTRY, f"Unknown model key: {mkey}"
        repo_id = MODEL_REGISTRY[mkey]
        tm0 = time.time()
        print(f"\n[PARTB:MODEL] Loading {mkey} ({repo_id}) in BF16 on {gpu_name}...", flush=True)
        try:
            model, tok, rev_sha = _load_model_bf16(repo_id, hf_token=hf_token)
        except PermissionError as pe:
            print(f"[PARTB:SKIP] {mkey} ({repo_id}): {pe}", flush=True)
            run_meta["models_skipped"][mkey] = {"repo_id": repo_id, "reason": str(pe)}
            continue

        layers, emb_layer = _find_decoder_layers_and_embed(model)
        n_layers = len(layers)
        m_rec = {
            "repo_id": repo_id,
            "hf_revision_sha": rev_sha,
            "n_layers": int(n_layers),
            "d_model": int(emb_layer.weight.shape[1]),
            "tasks": {},
        }
        bs_eff = max(2, args.batch_size // 2) if n_layers >= 48 else args.batch_size

        try:
            if "108_110" in tasks:
                out_npz = args.out_dir / f"partb_states_{mkey}.npz"
                save_dict = {}
                all_seqs = []
                for cname, ctexts in (("aft480", aft_480_texts), ("jung", jung_texts), ("jobs", jobs_texts)):
                    seqs, tlens, emb_m, mean_d, last_d, word_d, clause_d, d2li = _extract_corpus_6depth(
                        model, tok, layers, emb_layer, ctexts, DEPTHS_6, batch_size=bs_eff
                    )
                    all_seqs.extend(seqs)
                    save_dict[f"{cname}__tok_len"] = tlens
                    save_dict[f"{cname}__emb_mean"] = emb_m.astype(np.float16)
                    for d in DEPTHS_6:
                        save_dict[f"{cname}__d{d}__mean_excl_tok0"] = mean_d[d].astype(np.float16)
                        save_dict[f"{cname}__d{d}__last_token"] = last_d[d].astype(np.float16)
                        save_dict[f"{cname}__d{d}__word_mean"] = word_d[d].astype(np.float16)
                        save_dict[f"{cname}__d{d}__clause_end"] = clause_d[d].astype(np.float16)
                bos_rec = _check_native_bos_84f_85(f"{mkey}_108_110", tok, all_seqs)
                np.savez(out_npz, **save_dict)
                m_rec["tasks"]["108_110"] = {
                    "out_file": out_npz.name,
                    "depths_pct": list(DEPTHS_6),
                    "depth_to_layer_idx": d2li,
                    "registered_reads_saved": ["word_mean", "clause_end"],
                    "bos_audit": bos_rec,
                }
                print(f"  [PARTB:108_110] Saved {out_npz.name} | BOS={bos_rec['native_bos_status']}", flush=True)

            if "109b" in tasks:
                out_npz = args.out_dir / f"item109b_states_{mkey}.npz"
                save_dict = {}
                all_seqs = []
                corpora_109b = [
                    ("jung", jung_texts),
                    ("jobs", jobs_texts),
                    ("fam", fam_texts),
                    ("aft480", aft_480_texts),
                    ("arch229_done", [str(r["done"]) for r in arch229_pairs]),
                    ("arch229_neg", [str(r["neglected"]) for r in arch229_pairs]),
                    ("val234_pos", val234_pos),
                    ("val234_neg", val234_neg),
                ]
                d2li_109b = None
                for cname, ctexts in corpora_109b:
                    seqs, ce_d, wm_d, cm_d, me_d, d2li_109b = _extract_corpus_109b_pools(
                        model, tok, layers, ctexts, DEPTHS_109B, batch_size=bs_eff
                    )
                    all_seqs.extend(seqs)
                    # Also save mean input embeddings (excl. tok0) for Item 124b 256-d PCA word-level control (zero extra transformer passes)
                    em_mat = np.zeros((len(seqs), int(emb_layer.weight.shape[1])), dtype=np.float16)
                    dev_e = emb_layer.weight.device
                    with torch.no_grad():
                        for si_e, sq_e in enumerate(seqs):
                            ids_t = torch.tensor(sq_e[1:] if len(sq_e) > 1 else sq_e, dtype=torch.long, device=dev_e)
                            em_mat[si_e] = emb_layer(ids_t).float().mean(dim=0).cpu().numpy().astype(np.float16)
                    save_dict[f"{cname}__emb_mean"] = em_mat
                    for d in DEPTHS_109B:
                        save_dict[f"{cname}__d{d}__clause_end"] = ce_d[d].astype(np.float16)
                        save_dict[f"{cname}__d{d}__word_mean"] = wm_d[d].astype(np.float16)
                        save_dict[f"{cname}__d{d}__content_mean"] = cm_d[d].astype(np.float16)
                        save_dict[f"{cname}__d{d}__mean_excl_tok0"] = me_d[d].astype(np.float16)
                bos_rec = _check_native_bos_84f_85(f"{mkey}_109b", tok, all_seqs)
                np.savez(out_npz, **save_dict)
                m_rec["tasks"]["109b"] = {
                    "out_file": out_npz.name,
                    "depths_pct": list(DEPTHS_109B),
                    "depth_to_layer_idx": d2li_109b,
                    "registered_reads_saved": ["word_mean", "clause_end"],
                    "bos_audit": bos_rec,
                }
                print(f"  [PARTB:109b] Saved {out_npz.name} | BOS={bos_rec['native_bos_status']}", flush=True)

            if "108d" in tasks:
                res_108d = _score_108d_behavioural_ab(model, tok, aft_480_texts, man_600, mkey, batch_size=args.batch_size_ab)
                out_108d = args.out_dir / f"item108d_behav_{mkey}.json"
                out_108d.write_text(
                    json.dumps(
                        {
                            "model_key": mkey,
                            "repo_id": repo_id,
                            "hf_revision_sha": rev_sha,
                            "dtype": "bfloat16",
                            "zero_folktale_text_stored": True,
                            "manifest_n_triplets": 600,
                            "results_by_format": res_108d,
                        },
                        indent=2,
                    ) + "\n",
                    encoding="utf-8",
                )
                m_rec["tasks"]["108d"] = {"out_file": out_108d.name}

            if "113b" in tasks:
                out_npz = args.out_dir / f"item113b_wm600_ev380_{mkey}.npz"
                tr_seqs, tr_cnt, tr_pts, tr_wm, tr_cm, d2li = _extract_world_myth_113b(model, tok, layers, wm_data["train_segs"], DEPTHS_6, batch_size=bs_eff)
                ev_seqs, ev_cnt, ev_pts, ev_wm, ev_cm, _ = _extract_world_myth_113b(model, tok, layers, wm_data["eval_segs"], DEPTHS_6, batch_size=bs_eff)
                bos_rec = _check_native_bos_84f_85(f"{mkey}_113b", tok, tr_seqs + ev_seqs)
                save_dict = {"tr_cnt": tr_cnt, "ev_cnt": ev_cnt}
                for d in DEPTHS_6:
                    save_dict[f"tr_pts_{d}"] = tr_pts[d]
                    save_dict[f"ev_pts_{d}"] = ev_pts[d]
                    save_dict[f"tr_word_mean_{d}"] = tr_wm[d]
                    save_dict[f"ev_word_mean_{d}"] = ev_wm[d]
                    save_dict[f"tr_clause_end_{d}"] = tr_cm[d]
                    save_dict[f"ev_clause_end_{d}"] = ev_cm[d]
                np.savez(out_npz, **save_dict)
                m_rec["tasks"]["113b"] = {
                    "out_file": out_npz.name,
                    "depths_pct": list(DEPTHS_6),
                    "depth_to_layer_idx": d2li,
                    "registered_reads_saved": ["word_mean", "clause_end"],
                    "bos_audit": bos_rec,
                }
                print(f"  [PARTB:113b] Saved {out_npz.name} | BOS={bos_rec['native_bos_status']}", flush=True)

            if "sec41" in tasks:
                out_npz = args.out_dir / f"sec41_states_{mkey}.npz"
                tr_seqs, tr_ok, tr_cnt, tr_pts, tr_story, tr_wm, tr_cm, tr_emb, d2li = _extract_segs_corpus_6depth(
                    model, tok, layers, sec41_data["train_segs"], DEPTHS_6, batch_size=bs_eff, allow_skip_mismatch=True
                )
                ev_seqs, ev_ok, ev_cnt, ev_pts, ev_story, ev_wm, ev_cm, ev_emb, _ = _extract_segs_corpus_6depth(
                    model, tok, layers, sec41_data["eval_segs"], DEPTHS_6, batch_size=bs_eff, allow_skip_mismatch=True
                )
                bos_rec = _check_native_bos_84f_85(f"{mkey}_sec41", tok, tr_seqs + ev_seqs)
                save_dict = {
                    "tr_ok": tr_ok, "ev_ok": ev_ok, "tr_cnt": tr_cnt, "ev_cnt": ev_cnt,
                    "tr_emb_mean": tr_emb, "ev_emb_mean": ev_emb,
                }
                for d in DEPTHS_6:
                    save_dict[f"tr_pts_{d}"] = tr_pts[d]
                    save_dict[f"ev_pts_{d}"] = ev_pts[d]
                    save_dict[f"tr_story_{d}"] = tr_story[d]
                    save_dict[f"ev_story_{d}"] = ev_story[d]
                    save_dict[f"tr_word_mean_{d}"] = tr_wm[d]
                    save_dict[f"ev_word_mean_{d}"] = ev_wm[d]
                    save_dict[f"tr_clause_end_{d}"] = tr_cm[d]
                    save_dict[f"ev_clause_end_{d}"] = ev_cm[d]
                np.savez(out_npz, **save_dict)
                m_rec["tasks"]["sec41"] = {
                    "out_file": out_npz.name,
                    "n_tr_ok": int(tr_ok.sum()),
                    "n_ev_ok": int(ev_ok.sum()),
                    "depths_pct": list(DEPTHS_6),
                    "depth_to_layer_idx": d2li,
                    "registered_reads_saved": ["word_mean", "clause_end"],
                    "bos_audit": bos_rec,
                }
                print(f"  [PARTB:sec41] Saved {out_npz.name} | tr_ok={int(tr_ok.sum())}/3598 ev_ok={int(ev_ok.sum())}/1000 | BOS={bos_rec['native_bos_status']}", flush=True)

            m_rec["elapsed_sec"] = round(time.time() - tm0, 1)
            run_meta["models_completed"][mkey] = m_rec
        finally:
            _BOS_DETECT_CACHE.clear()
            del model, tok
            gc.collect()
            torch.cuda.empty_cache()

    run_meta["total_elapsed_sec"] = round(time.time() - t_global, 1)
    meta_path = args.out_dir / "partb_extraction_meta.json"
    meta_path.write_text(json.dumps(run_meta, indent=2) + "\n", encoding="utf-8")
    print(f"\n[PARTB:DONE] Saved metadata -> {meta_path} in {run_meta['total_elapsed_sec']}s", flush=True)


if __name__ == "__main__":
    main()
