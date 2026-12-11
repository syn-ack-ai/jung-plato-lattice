r"""Exploratory Item 71 — Plato's Key Replication on Our Models (PyTorch + Transformers, bfloat16, Sequential Single-Model Loading, Forward Passes Only).

STATUS: EXPLORATORY_UNREGISTERED (Referee Note Items 71a–71g & 77a–77b; forward passes only, ZERO training, public data & public weights only, ZERO fact text stored in repo/JSON/logs).

Protocol (Referee Note Items 71a–71g & 77a–77b):
  - Dataset (71a): `evandez/relations` (Hernandez et al. 2024, arXiv:2308.09124; MIT License,
    `data/factual/` 26 factual relations, 9,696 facts, kept outside git; counts & digests only).
  - Stack & precision (71b, 77a): ONE stack (`PyTorch + Transformers`) and ONE precision (`bfloat16`)
    across ALL three pairs, loaded strictly ONE model at a time on `g4` (`96 GB` VRAM):
      1. `gemma4_31b -> qwen38_27b`
      2. `gemma4_31b -> qwen3_06b`
      3. `qwen38_27b -> qwen3_06b`
  - Recorded deviation from blog post (77b): Cheng, Liu, Yau & Re (Hazy Research blog, 2026-11-25)
    used base models and listed post-trained models as untested; our line-up uses instruction-tuned
    checkpoints (`google/gemma-4-31B-it`, `Qwen/Qwen3.8-27B`, `Qwen/Qwen3-0.6B`). Exact HF model IDs
    and commit revision hashes are recorded in the report.
  - Recipe (71c–71e):
      * Keep facts each model answers correctly under greedy decoding (word-boundary prefix match).
      * Key = hidden state at the last token of the subject span across every decoder layer.
      * Exclude any fact whose last subject token is token 0 in either model; state BOS handling.
      * Split shared known facts stratified by relation into train (70%, strictly capped at < 5,000,
        here <= 4,500 facts), validation (15%), and held-out test (15%).
      * Centre each model's train keys; fit orthogonal Procrustes by thin SVD on train keys; apply
        ONE global scalar scale matched to the recipient's train spread.
      * Causal swap: recipient reads prompt for subject B with its key at `last_subj_tok` replaced
        by the rotated donor key for subject A (same relation, `object_A != object_B`); success iff
        recipient outputs A's answer under greedy decoding.
      * Controls (71d): `self_swap`, `random_rotation`, `shuffled_pairs_rotation`, `recipient_mean_key`.
      * Reporting (71e): per pair, transfer / self-swap / all controls by depth (`15..85%`), rank sweep
        `16 / 64 / 256 / 512 / full` at validation-selected layers, and transfer at MNN-chosen layers
        beside transfer-chosen layers.
  - Pre-stated test-split bar (71f), per pair:
      "recipe reproduces" iff `rotation_transfer >= 0.50 * self_swap` AND every control
      (`random_rotation`, `shuffled_pairs_rotation`, `recipient_mean_key`) `<= 0.10` absolute.
"""
import argparse
from collections import defaultdict
import gc
import hashlib
import json
from pathlib import Path
import re
import time
import zlib

import numpy as np

MODEL_SPECS = {
    "gemma4_31b": {
        "hf_id": "google/gemma-4-31B-it",
        "loader": "image_text_to_text",
        "is_instruction_tuned": True,
    },
    "qwen38_27b": {
        "hf_id": "Qwen/Qwen3.8-27B",
        "loader": "image_text_to_text",
        "is_instruction_tuned": True,
    },
    "qwen3_06b": {
        "hf_id": "Qwen/Qwen3-0.6B",
        "loader": "causal_lm",
        "is_instruction_tuned": True,
    },
}

PAIRS = (
    ("gemma4_31b", "qwen38_27b"),
    ("gemma4_31b", "qwen3_06b"),
    ("qwen38_27b", "qwen3_06b"),
)

DEPTH_PROFILE_PCTS = (15, 22, 30, 38, 50, 60, 70, 85)
VAL_GRID_PCTS = (15, 20, 25, 30, 35, 40, 45, 50, 55, 60, 70, 80)
RANK_SWEEP = (16, 64, 256, 512, None)  # None = full non-zero rank
MAX_TRAIN_FACTS = 4500  # Strictly < 5,000 per Item 71c
MAX_NEW_TOKENS = 12


def _det_seed(tag: str) -> int:
    return int(zlib.crc32(tag.encode("utf-8")) & 0x7FFFFFFF)


def _boot_rate_ci(hits: np.ndarray, seed: int, n_boot: int = 10000) -> dict:
    h = np.asarray(hits, dtype=np.float64)
    n = len(h)
    if n == 0:
        return {"n": 0, "rate": None, "ci95": [None, None]}
    obs = float(h.mean())
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    b = h[idx].mean(axis=1)
    lo, hi = np.percentile(b, [2.5, 97.5])
    return {"n": int(n), "rate": round(obs, 5), "ci95": [round(float(lo), 5), round(float(hi), 5)]}


def _boot_ratio_ci(num_hits: np.ndarray, den_hits: np.ndarray, seed: int, n_boot: int = 10000) -> dict:
    a = np.asarray(num_hits, dtype=np.float64)
    b = np.asarray(den_hits, dtype=np.float64)
    n = len(a)
    den_m = float(b.mean()) if n else 0.0
    if n == 0 or den_m <= 1e-9:
        return {"ratio": None, "ci95": [None, None]}
    obs = float(a.mean()) / den_m
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    am = a[idx].mean(axis=1)
    bm = b[idx].mean(axis=1)
    valid = bm > 1e-9
    if not np.any(valid):
        return {"ratio": round(obs, 5), "ci95": [None, None]}
    lo, hi = np.percentile(am[valid] / bm[valid], [2.5, 97.5])
    return {"ratio": round(obs, 5), "ci95": [round(float(lo), 5), round(float(hi), 5)]}


def _norm_answer_text(s: str) -> str:
    return re.sub(r"\s+", " ", s.strip().lower())


def _greedy_matches_object(gen_text: str, target_obj: str) -> bool:
    """Strict word-boundary prefix match of greedy completion against normalized target object."""
    g = _norm_answer_text(gen_text)
    t = _norm_answer_text(target_obj)
    if not g or not t:
        return False
    # Strip optional leading quote/colon/dash punctuation only
    g = g.lstrip("\"'`:- ")
    if g == t:
        return True
    if g.startswith(t):
        nxt = g[len(t)]
        if not nxt.isalnum():
            return True
    return False


def load_mit_factual_relations(data_dir: Path) -> tuple:
    """Load all factual relation JSONs from MIT `evandez/relations/data/factual/` outside git.
    Zero fact text is ever written to repo reports or logs; returns digests & counts in meta."""
    fact_dir = data_dir / "factual"
    assert fact_dir.exists(), f"Missing MIT factual relations dir: {fact_dir}"
    lic_path = data_dir.parent / "LICENSE"
    lic_sha = hashlib.sha256(lic_path.read_bytes()).hexdigest() if lic_path.exists() else None

    files = sorted(fact_dir.glob("*.json"))
    assert len(files) > 0, f"No JSON files found in {fact_dir}"
    h_all = hashlib.sha256()
    records = []
    rel_counts = {}
    for fp in files:
        raw = fp.read_bytes()
        h_all.update(fp.name.encode("utf-8"))
        h_all.update(raw)
        d = json.loads(raw.decode("utf-8"))
        rname = fp.stem
        pts = list(d.get("prompt_templates_zs", [])) + list(d.get("prompt_templates", []))
        non_start = [t for t in pts if "{}" in t and not t.lstrip().startswith("{}")]
        tmpl = non_start[0] if non_start else pts[0]
        assert "{}" in tmpl, f"Template missing placeholder in {rname}"
        b_idx = tmpl.index("{}")
        prefix = tmpl[:b_idx]
        suffix = tmpl[b_idx + 2 :]
        samples = d.get("samples", [])
        rel_counts[rname] = int(len(samples))
        for si, s in enumerate(samples):
            subj = str(s["subject"]).strip()
            obj = str(s["object"]).strip()
            if not subj or not obj:
                continue
            prompt = prefix + subj + suffix
            subj_start = len(prefix)
            subj_end = subj_start + len(subj)
            records.append({
                "idx": len(records),
                "relation": rname,
                "sample_idx": si,
                "prompt": prompt,
                "subj_start": subj_start,
                "subj_end": subj_end,
                "object": obj,
                "obj_norm": _norm_answer_text(obj),
            })
    meta = {
        "source": "github.com/evandez/relations (Hernandez et al. 2024, arXiv:2308.09124, MIT License)",
        "license_sha256": lic_sha,
        "factual_files_count": len(files),
        "total_facts_loaded": len(records),
        "factual_corpus_sha256": h_all.hexdigest(),
        "counts_by_relation": rel_counts,
        "zero_fact_text_stored": True,
    }
    return records, meta


def _get_decoder_layers(model):
    """Return the text transformer decoder nn.ModuleList across Gemma4, Qwen3.5, and Qwen3."""
    if hasattr(model, "model") and hasattr(model.model, "language_model") and hasattr(model.model.language_model, "layers"):
        return model.model.language_model.layers
    if hasattr(model, "model") and hasattr(model.model, "layers"):
        return model.model.layers
    raise RuntimeError(f"Could not locate decoder layers on {type(model)}")


def _load_model_and_tok_bf16(model_key: str):
    import torch
    from huggingface_hub import HfApi
    from transformers import AutoModelForCausalLM, AutoModelForImageTextToText, AutoTokenizer

    spec = MODEL_SPECS[model_key]
    hf_id = spec["hf_id"]
    rev_sha = None
    try:
        rev_sha = str(HfApi().model_info(hf_id).sha)
    except Exception:
        rev_sha = "unknown"

    tok = AutoTokenizer.from_pretrained(hf_id, use_fast=True)
    assert getattr(tok, "is_fast", False), f"Fast tokenizer required for char offsets on {hf_id}"
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id if tok.eos_token_id is not None else 0
    tok.padding_side = "left"

    loader_cls = AutoModelForImageTextToText if spec["loader"] == "image_text_to_text" else AutoModelForCausalLM
    t0 = time.time()
    print(f"[ITEM71:LOAD] {model_key} ({hf_id}, rev={rev_sha[:12]}) in bfloat16...", flush=True)
    model = loader_cls.from_pretrained(hf_id, dtype=torch.bfloat16, device_map="cuda")
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    layers = _get_decoder_layers(model)
    cfg = model.config
    tcfg = getattr(cfg, "text_config", cfg)
    d_model = int(getattr(tcfg, "hidden_size"))
    n_layers = int(len(layers))
    vram_gb = round(float(torch.cuda.memory_allocated() / 1e9), 2)
    print(f"[ITEM71:LOADED] {model_key}: layers={n_layers}, d={d_model}, VRAM={vram_gb} GB ({time.time()-t0:.1f}s)", flush=True)
    info = {
        "model_key": model_key,
        "hf_id": hf_id,
        "hf_revision_sha": rev_sha,
        "precision": "bfloat16",
        "stack": "PyTorch + Transformers",
        "is_instruction_tuned": spec["is_instruction_tuned"],
        "n_layers": n_layers,
        "hidden_size": d_model,
        "bos_token_id": tok.bos_token_id,
        "pad_token_id": tok.pad_token_id,
        "eos_token_id": tok.eos_token_id,
        "vram_allocated_gb": vram_gb,
    }
    return model, tok, layers, info


def _tokenize_and_locate_subject(records: list, tok, allow_missing_bos: bool = False) -> tuple:
    """Tokenize all prompts with `add_special_tokens=True`, explicitly prepend `tok.bos_token_id`
    when defined and not already at index 0 (required for Gemma 4 fast tokenizer where
    `add_bos_token=False` in transformers 5.x), enforce Item 84f 100% BOS gate, and locate exact
    last-subject-token index via char offsets."""
    ids_list = []
    subj_pos = np.full(len(records), -1, dtype=np.int32)
    bos_id = tok.bos_token_id
    n_bos = 0
    n_bos_prepended = 0
    n_tok0 = 0
    for i, rec in enumerate(records):
        enc = tok(rec["prompt"], add_special_tokens=True, return_offsets_mapping=True)
        ids = list(enc["input_ids"])
        offs = list(enc["offset_mapping"])
        if bos_id is not None and (not ids or int(ids[0]) != int(bos_id)):
            ids = [int(bos_id)] + ids
            offs = [(0, 0)] + offs
            n_bos_prepended += 1
        if bos_id is not None and ids and int(ids[0]) == int(bos_id):
            n_bos += 1
        s0, s1 = rec["subj_start"], rec["subj_end"]
        pos = -1
        for ti, (a, b) in enumerate(offs):
            if int(b) > s0 and int(a) < s1:
                pos = ti
        ids_list.append(ids)
        subj_pos[i] = pos
        if pos == 0:
            n_tok0 += 1
    if bos_id is not None and not allow_missing_bos and n_bos < len(records):
        raise RuntimeError(
            f"Item 84f BOS gate failed: tokenizer defines bos_token_id={bos_id} but only "
            f"{n_bos}/{len(records)} texts began with BOS (pass --allow-missing-bos to override)."
        )
    tok_meta = {
        "add_special_tokens": True,
        "tokenizer_bos_token_id": int(bos_id) if bos_id is not None else None,
        "bos_token_id": int(bos_id) if bos_id is not None else None,
        "n_texts": int(len(records)),
        "n_texts_began_with_bos": int(n_bos),
        "n_prompts_began_with_bos": int(n_bos),
        "explicit_bos_prepended_count": int(n_bos_prepended),
        "allow_missing_bos_override": bool(allow_missing_bos),
        "n_prompts_last_subj_is_tok0": int(n_tok0),
        "n_prompts_missing_subj_span": int(np.sum(subj_pos < 0)),
    }
    return ids_list, subj_pos, tok_meta


def _iter_exact_length_batches(indices: list, seq_lens: list, batch_size: int):
    """Group items strictly by identical sequence length so EVERY batch has ZERO padding tokens
    (eliminating BF16 mixed-length left-padding SDPA jitter while staying fully batched)."""
    by_len = defaultdict(list)
    for k, sl in zip(indices, seq_lens):
        by_len[int(sl)].append(k)
    for sl in sorted(by_len.keys()):
        grp = by_len[sl]
        for st in range(0, len(grp), batch_size):
            yield sl, grp[st : st + batch_size]


def _batch_greedy_decode(model, tok, ids_list: list, idxs: list, batch_size: int = 64, max_new_tokens: int = MAX_NEW_TOKENS) -> list:
    """Zero-padding exact-length batched greedy decoding without changing prompt tokenization."""
    import torch

    pad_id = int(tok.pad_token_id)
    out_texts = [None] * len(idxs)
    lens = [len(ids_list[idxs[k]]) for k in range(len(idxs))]
    for sl, chunk in _iter_exact_length_batches(list(range(len(idxs))), lens, batch_size):
        seqs = [ids_list[idxs[k]] for k in chunk]
        inp = torch.tensor(seqs, dtype=torch.long, device="cuda")
        am = torch.ones_like(inp)
        with torch.no_grad():
            gen = model.generate(
                input_ids=inp,
                attention_mask=am,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=pad_id,
            )
        new_toks = gen[:, sl:].cpu().tolist()
        for bi, k in enumerate(chunk):
            out_texts[k] = tok.decode(new_toks[bi], skip_special_tokens=True)
    return out_texts


def _extract_all_layer_keys(model, layers, tok, ids_list: list, subj_pos: np.ndarray, keep_idxs: np.ndarray, batch_size: int = 64) -> np.ndarray:
    """Extract hidden state at exact `last_subj_tok` across ALL decoder layers `(N_keep, n_layers, D)` in lossless float32
    using exact-length zero-padding batches (preserving every bfloat16 bit with zero padding jitter)."""
    import torch

    n_keep = len(keep_idxs)
    n_layers = len(layers)
    cfg = model.config
    d_model = int(getattr(getattr(cfg, "text_config", cfg), "hidden_size"))
    keys = np.empty((n_keep, n_layers, d_model), dtype=np.float32)

    cur_pos = [None]
    cur_slot = [None]
    hooks = []

    def _mk_hook(li: int):
        def _hk(_mod, _inp, out):
            h = out[0] if isinstance(out, tuple) else out  # (B, T, D)
            b_idx = torch.arange(h.shape[0], device=h.device)
            p_idx = cur_pos[0]
            sel = h[b_idx, p_idx, :].detach().to(torch.float32).cpu().numpy()
            keys[cur_slot[0], li, :] = sel
        return _hk

    for li, blk in enumerate(layers):
        hooks.append(blk.register_forward_hook(_mk_hook(li)))

    try:
        lens = [len(ids_list[int(keep_idxs[k])]) for k in range(n_keep)]
        for _sl, chunk in _iter_exact_length_batches(list(range(n_keep)), lens, batch_size):
            seqs = [ids_list[int(keep_idxs[k])] for k in chunk]
            inp = torch.tensor(seqs, dtype=torch.long, device="cuda")
            am = torch.ones_like(inp)
            pos_exact = [int(subj_pos[int(keep_idxs[k])]) for k in chunk]
            cur_pos[0] = torch.tensor(pos_exact, dtype=torch.long, device="cuda")
            cur_slot[0] = np.array(chunk, dtype=np.int64)
            with torch.no_grad():
                _ = model(input_ids=inp, attention_mask=am, use_cache=False)
    finally:
        for h in hooks:
            h.remove()
    return keys


def _batch_swapped_greedy_eval(
    model,
    layers,
    tok,
    ids_list: list,
    subj_pos: np.ndarray,
    records: list,
    b_fact_idxs: np.ndarray,
    a_fact_idxs: np.ndarray,
    layer_idx: int,
    patch_vecs_f32: np.ndarray,
    batch_size: int = 64,
) -> np.ndarray:
    """Run recipient on prompt B (exact-length zero-padding batches) with its key at `last_subj_tok`
    in `layer_idx` replaced by `patch_vecs_f32`.
    Returns binary hit array `(N,)` = 1 iff greedy output matches subject A's target object."""
    import torch

    n = len(b_fact_idxs)
    pad_id = int(tok.pad_token_id)
    hits = np.zeros(n, dtype=np.float64)

    patch_state = {"pos": None, "vecs": None, "fired": 0}

    def _swap_hook(_mod, _inp, out):
        h = out[0] if isinstance(out, tuple) else out
        if h.shape[1] > 1 and patch_state["vecs"] is not None:
            h_new = h.clone()
            b_idx = torch.arange(h_new.shape[0], device=h_new.device)
            h_new[b_idx, patch_state["pos"], :] = patch_state["vecs"].to(dtype=h_new.dtype)
            patch_state["fired"] += 1
            return (h_new,) + out[1:] if isinstance(out, tuple) else h_new
        return out

    hk = layers[layer_idx].register_forward_hook(_swap_hook)
    try:
        lens = [len(ids_list[int(b_fact_idxs[k])]) for k in range(n)]
        for sl, chunk in _iter_exact_length_batches(list(range(n)), lens, batch_size):
            seqs = [ids_list[int(b_fact_idxs[k])] for k in chunk]
            inp = torch.tensor(seqs, dtype=torch.long, device="cuda")
            am = torch.ones_like(inp)
            pos_exact = [int(subj_pos[int(b_fact_idxs[k])]) for k in chunk]
            patch_state["pos"] = torch.tensor(pos_exact, dtype=torch.long, device="cuda")
            patch_state["vecs"] = torch.from_numpy(patch_vecs_f32[chunk]).to(device="cuda", dtype=torch.float32)
            patch_state["fired"] = 0
            with torch.no_grad():
                gen = model.generate(
                    input_ids=inp,
                    attention_mask=am,
                    max_new_tokens=MAX_NEW_TOKENS,
                    do_sample=False,
                    pad_token_id=pad_id,
                )
            assert patch_state["fired"] == 1, f"Swap hook fired {patch_state['fired']} times on prefill (expected 1)"
            new_toks = gen[:, sl:].cpu().tolist()
            for bi, k in enumerate(chunk):
                gtxt = tok.decode(new_toks[bi], skip_special_tokens=True)
                target_obj = records[int(a_fact_idxs[k])]["object"]
                hits[k] = 1.0 if _greedy_matches_object(gtxt, target_obj) else 0.0
    finally:
        hk.remove()
    return hits


def _compute_centered_svd(X_np: np.ndarray) -> tuple:
    """Centered thin SVD accelerated in exact float64 on CUDA when available (cached per layer)."""
    import torch

    X = np.asarray(X_np, dtype=np.float64)
    mu = X.mean(axis=0, keepdims=True)
    Xc = X - mu
    try:
        Xt = torch.from_numpy(Xc).to(device="cuda", dtype=torch.float64)
        _, S_t, Vt_t = torch.linalg.svd(Xt, full_matrices=False)
        S = S_t.cpu().numpy()
        Vt = Vt_t.cpu().numpy()
        del Xt, S_t, Vt_t
    except Exception:
        _, S, Vt = np.linalg.svd(Xc, full_matrices=False)
    return mu, Xc, S, Vt


def _fit_platos_key_map(X_tr: np.ndarray, Y_tr: np.ndarray, rank_cap: int = None, svd_x=None, svd_y=None) -> dict:
    """Plato's Key exact recipe (Cheng, Liu, Yau & Re 2026-11-25):
    Centre donor X_tr & recipient Y_tr, take top-r PCs (full non-zero span if rank_cap is None),
    fit orthogonal Procrustes R in O(r) by thin SVD, apply ONE global scale matched to recipient spread."""
    mx, Xc, Sx, Vtx = svd_x if svd_x is not None else _compute_centered_svd(X_tr)
    my, Yc, Sy, Vty = svd_y if svd_y is not None else _compute_centered_svd(Y_tr)

    r_max = min(int(np.sum(Sx > 1e-10)), int(np.sum(Sy > 1e-10)), len(Xc) - 1, Xc.shape[1], Yc.shape[1])
    r = r_max if rank_cap is None else min(int(rank_cap), r_max)
    Qx = Vtx[:r].T
    Qy = Vty[:r].T
    Zx = Xc @ Qx
    Zy = Yc @ Qy
    U, _, Vt = np.linalg.svd(Zx.T @ Zy, full_matrices=False)
    R = U @ Vt
    Zx_rot = Zx @ R
    rms_src = max(1e-12, float(np.sqrt(np.mean(Zx_rot ** 2))))
    rms_tgt = max(1e-12, float(np.sqrt(np.mean(Zy ** 2))))
    scale = rms_tgt / rms_src
    W = scale * ((Qx @ R) @ Qy.T)
    return {"mx": mx, "my": my, "W": W, "rank_r": int(r), "scale": round(float(scale), 6)}


def _fit_random_rotation_map(X_tr: np.ndarray, Y_tr: np.ndarray, seed: int, svd_x=None, svd_y=None) -> dict:
    """Control: Haar-random orthogonal rotation in the full non-zero fit span + same global scale."""
    mx, Xc, Sx, Vtx = svd_x if svd_x is not None else _compute_centered_svd(X_tr)
    my, Yc, Sy, Vty = svd_y if svd_y is not None else _compute_centered_svd(Y_tr)
    r = min(int(np.sum(Sx > 1e-10)), int(np.sum(Sy > 1e-10)), len(Xc) - 1, Xc.shape[1], Yc.shape[1])
    Qx, Qy = Vtx[:r].T, Vty[:r].T
    rng = np.random.default_rng(seed)
    G = rng.normal(size=(r, r))
    Q, R_qr = np.linalg.qr(G)
    Q = Q * np.sign(np.diag(R_qr))[None, :]
    Zx_rot = (Xc @ Qx) @ Q
    Zy = Yc @ Qy
    scale = max(1e-12, float(np.sqrt(np.mean(Zy ** 2)))) / max(1e-12, float(np.sqrt(np.mean(Zx_rot ** 2))))
    W = scale * ((Qx @ Q) @ Qy.T)
    return {"mx": mx, "my": my, "W": W, "rank_r": int(r), "scale": round(float(scale), 6)}


def _apply_map(X: np.ndarray, fmap: dict) -> np.ndarray:
    return ((np.asarray(X, dtype=np.float64) - fmap["mx"]) @ fmap["W"] + fmap["my"]).astype(np.float32)


def _compute_mnn_matrix(Kd_val: np.ndarray, Kr_val: np.ndarray, k_nn: int = 10) -> np.ndarray:
    """Fast GPU/CPU mutual k-nearest-neighbor overlap across all (L_d, L_r) pairs on validation keys."""
    import torch

    Ld = Kd_val.shape[1]
    Lr = Kr_val.shape[1]
    N = Kd_val.shape[0]
    k_eff = min(k_nn, max(1, N - 1))

    def _knn_sets(K_nld):
        L = K_nld.shape[1]
        sets = []
        for li in range(L):
            X = torch.from_numpy(K_nld[:, li, :].astype(np.float32)).to("cuda")
            X = X - X.mean(dim=0, keepdim=True)
            X = X / torch.clamp(X.norm(dim=1, keepdim=True), min=1e-8)
            sim = X @ X.T
            sim.fill_diagonal_(-1e9)
            topi = torch.topk(sim, k=k_eff, dim=1).indices.cpu().numpy()
            sets.append(topi)
        return sets

    sd = _knn_sets(Kd_val)
    sr = _knn_sets(Kr_val)
    mnn = np.zeros((Ld, Lr), dtype=np.float32)
    for li in range(Ld):
        A = sd[li]  # (N, k)
        for lj in range(Lr):
            B = sr[lj]  # (N, k)
            # Vectorized overlap fraction per row
            matches = (A[:, :, None] == B[:, None, :]).any(axis=2).sum(axis=1)
            mnn[li, lj] = float(matches.mean()) / float(k_eff)
    return mnn


def _build_stratified_splits_and_swap_pairs(records: list, shared_fact_idxs: np.ndarray, pair_tag: str) -> dict:
    """Stratify shared known facts by relation into Train (70%, capped < 5,000), Val (15%), Test (15%).
    Build same-relation swap pairs (A, B) with strictly distinct answers (`obj_norm[A] != obj_norm[B]`)."""
    by_rel = defaultdict(list)
    for fi in shared_fact_idxs.tolist():
        by_rel[records[fi]["relation"]].append(fi)

    tr_all, va_all, te_all = [], [], []
    rng = np.random.default_rng(_det_seed(f"item71_split|{pair_tag}"))
    usable_rels = []
    for rel in sorted(by_rel.keys()):
        items = list(by_rel[rel])
        objs = {records[fi]["obj_norm"] for fi in items}
        if len(items) < 6 or len(objs) < 2:
            continue
        usable_rels.append(rel)
        rng.shuffle(items)
        n = len(items)
        n_te = max(2, int(round(0.15 * n)))
        n_va = max(2, int(round(0.15 * n)))
        n_tr = n - n_va - n_te
        if n_tr < 2:
            continue
        te_all.extend(items[:n_te])
        va_all.extend(items[n_te : n_te + n_va])
        tr_all.extend(items[n_te + n_va :])

    # Enforce strictly < 5,000 train facts (Item 71c)
    if len(tr_all) > MAX_TRAIN_FACTS:
        rng_cap = np.random.default_rng(_det_seed(f"item71_cap|{pair_tag}"))
        tr_all = rng_cap.choice(tr_all, size=MAX_TRAIN_FACTS, replace=False).tolist()

    def _make_pairs(split_idxs: list, seed_s: str, max_pairs: int = 500):
        by_r = defaultdict(list)
        for fi in split_idxs:
            by_r[records[fi]["relation"]].append(fi)
        rng_p = np.random.default_rng(_det_seed(seed_s))
        pairs_a, pairs_b = [], []
        for rel in sorted(by_r.keys()):
            its = list(by_r[rel])
            rng_p.shuffle(its)
            for b_fi in its:
                b_obj = records[b_fi]["obj_norm"]
                cands = [a_fi for a_fi in its if a_fi != b_fi and records[a_fi]["obj_norm"] != b_obj]
                if not cands:
                    continue
                a_fi = int(cands[int(rng_p.integers(0, len(cands)))])
                pairs_a.append(a_fi)
                pairs_b.append(b_fi)
        if len(pairs_a) > max_pairs:
            sel = rng_p.choice(len(pairs_a), size=max_pairs, replace=False)
            pairs_a = [pairs_a[i] for i in sorted(sel.tolist())]
            pairs_b = [pairs_b[i] for i in sorted(sel.tolist())]
        return np.array(pairs_a, dtype=np.int32), np.array(pairs_b, dtype=np.int32)

    va_a, va_b = _make_pairs(va_all, f"item71_va_pairs|{pair_tag}", max_pairs=350)
    te_a, te_b = _make_pairs(te_all, f"item71_te_pairs|{pair_tag}", max_pairs=500)
    return {
        "usable_relations": usable_rels,
        "train_facts": np.array(sorted(tr_all), dtype=np.int32),
        "val_facts": np.array(sorted(va_all), dtype=np.int32),
        "test_facts": np.array(sorted(te_all), dtype=np.int32),
        "val_pairs_a": va_a,
        "val_pairs_b": va_b,
        "test_pairs_a": te_a,
        "test_pairs_b": te_b,
    }


def _pct_to_layer(pct: int, n_layers: int) -> int:
    return max(0, min(n_layers - 1, int(round((pct / 100.0) * (n_layers - 1)))))


def _evaluate_pair_on_recipient(
    donor_key: str,
    recip_key: str,
    donor_cache: dict,
    recip_cache: dict,
    recip_model,
    recip_layers,
    recip_tok,
    recip_ids_list: list,
    recip_subj_pos: np.ndarray,
    records: list,
    out_dir: Path,
    batch_size: int = 64,
) -> dict:
    """Full Item 71c–71f evaluation for one (donor -> recipient) pair while recipient is resident in VRAM."""
    t0 = time.time()
    pair_tag = f"{donor_key}_to_{recip_key}"
    print(f"\n================ [ITEM71 PAIR: {pair_tag}] ================", flush=True)

    d_keep = donor_cache["keep_idxs"]
    r_keep = recip_cache["keep_idxs"]
    d_pos_map = {int(fi): pos for pos, fi in enumerate(d_keep.tolist())}
    r_pos_map = {int(fi): pos for pos, fi in enumerate(r_keep.tolist())}
    shared_idxs = np.array(sorted(set(d_pos_map.keys()) & set(r_pos_map.keys())), dtype=np.int32)
    print(f"[{pair_tag}] donor_known={len(d_keep)} | recip_known={len(r_keep)} | shared_known_excl_tok0={len(shared_idxs)}", flush=True)

    sp = _build_stratified_splits_and_swap_pairs(records, shared_idxs, pair_tag)
    tr_f, va_f, te_f = sp["train_facts"], sp["val_facts"], sp["test_facts"]
    va_a, va_b = sp["val_pairs_a"], sp["val_pairs_b"]
    te_a, te_b = sp["test_pairs_a"], sp["test_pairs_b"]
    assert len(set(tr_f.tolist()) & set(te_f.tolist())) == 0, "Train/Test leakage!"
    assert len(set(va_f.tolist()) & set(te_f.tolist())) == 0, "Val/Test leakage!"
    assert len(tr_f) < 5000, f"Item 71c requires < 5000 train facts, got {len(tr_f)}"

    d_keys_all = donor_cache["keys"]  # (N_d, L_d, D_d) float16
    r_keys_all = recip_cache["keys"]  # (N_r, L_r, D_r) float16
    L_d, L_r = int(d_keys_all.shape[1]), int(r_keys_all.shape[1])

    def _d_sl(fidxs):
        return np.array([d_pos_map[int(fi)] for fi in fidxs.tolist()], dtype=np.int64)

    def _r_sl(fidxs):
        return np.array([r_pos_map[int(fi)] for fi in fidxs.tolist()], dtype=np.int64)

    # Built-in 16-item self-patch identity guard at mid-layer (replace B with B's own key -> must preserve 100% accuracy on B!)
    l_mid = _pct_to_layer(30, L_r)
    guard_n = min(16, len(te_b))
    guard_b = te_b[:guard_n]
    guard_vecs = r_keys_all[_r_sl(guard_b), l_mid, :].astype(np.float32)
    guard_hits = _batch_swapped_greedy_eval(
        recip_model, recip_layers, recip_tok, recip_ids_list, recip_subj_pos,
        records, guard_b, guard_b, l_mid, guard_vecs, batch_size=batch_size,
    )
    self_identity_acc = float(guard_hits.mean())
    print(f"[{pair_tag}] Identity self-patch guard (L={l_mid}, n={guard_n}): acc={self_identity_acc:.4f}", flush=True)
    assert self_identity_acc >= 0.90, f"Self-patch identity guard failed ({self_identity_acc}) on {pair_tag}!"

    # 1. Full L_d x L_r MNN matrix on validation keys (71e)
    va_d_keys = d_keys_all[_d_sl(va_f)]
    va_r_keys = r_keys_all[_r_sl(va_f)]
    mnn_mat = _compute_mnn_matrix(va_d_keys, va_r_keys, k_nn=10)
    mnn_best_flat = int(np.argmax(mnn_mat))
    l_d_mnn, l_r_mnn = divmod(mnn_best_flat, L_r)
    mnn_best_val = round(float(mnn_mat[l_d_mnn, l_r_mnn]), 5)
    print(f"[{pair_tag}] MNN-best layers on val: donor L={l_d_mnn} ({100*l_d_mnn/max(1,L_d-1):.1f}%), recip L={l_r_mnn} ({100*l_r_mnn/max(1,L_r-1):.1f}%), MNN={mnn_best_val:.4f}", flush=True)

    # 2. Validation search for transfer-best (l_d_val, l_r_val)
    val_r_layers = sorted(set([_pct_to_layer(p, L_r) for p in VAL_GRID_PCTS] + [l_r_mnn]))
    cand_pairs = set()
    for lr in val_r_layers:
        pct_r = 100.0 * lr / max(1, L_r - 1)
        # Matched depth +/- 6% plus top-2 MNN donor layers for this recipient layer
        for dp_off in (-6.0, 0.0, 6.0):
            ld_c = max(0, min(L_d - 1, int(round(((pct_r + dp_off) / 100.0) * (L_d - 1)))))
            cand_pairs.add((ld_c, lr))
        top_mnn_d = np.argsort(mnn_mat[:, lr])[::-1][:2].tolist()
        for ld_c in top_mnn_d:
            cand_pairs.add((int(ld_c), lr))
    cand_pairs.add((l_d_mnn, l_r_mnn))

    tr_d_idx, tr_r_idx = _d_sl(tr_f), _r_sl(tr_f)
    va_a_d_idx = _d_sl(va_a)

    # Cache centered thin SVDs per (side, layer) on CUDA float64 for instant Procrustes fits across all pairs
    svd_cache = {}
    def _get_svd(side: str, lidx: int):
        k = (side, int(lidx))
        if k not in svd_cache:
            arr = d_keys_all[tr_d_idx, lidx, :] if side == "d" else r_keys_all[tr_r_idx, lidx, :]
            svd_cache[k] = _compute_centered_svd(arr)
        return svd_cache[k]

    val_search = []
    best_val_rate = -1.0
    l_d_val, l_r_val = l_d_mnn, l_r_mnn
    for ld, lr in sorted(cand_pairs):
        fmap = _fit_platos_key_map(None, None, rank_cap=None, svd_x=_get_svd("d", ld), svd_y=_get_svd("r", lr))
        p_vecs = _apply_map(d_keys_all[va_a_d_idx, ld, :], fmap)
        hits = _batch_swapped_greedy_eval(
            recip_model, recip_layers, recip_tok, recip_ids_list, recip_subj_pos,
            records, va_b, va_a, lr, p_vecs, batch_size=batch_size,
        )
        rate = float(hits.mean())
        val_search.append({
            "donor_layer": int(ld), "recip_layer": int(lr),
            "donor_pct": round(100.0 * ld / max(1, L_d - 1), 1),
            "recip_pct": round(100.0 * lr / max(1, L_r - 1), 1),
            "val_transfer_rate": round(rate, 5),
            "val_mnn": round(float(mnn_mat[ld, lr]), 5),
        })
        if rate > best_val_rate:
            best_val_rate = rate
            l_d_val, l_r_val = int(ld), int(lr)
    print(
        f"[{pair_tag}] Val transfer-best: donor L={l_d_val} ({100*l_d_val/max(1,L_d-1):.1f}%), "
        f"recip L={l_r_val} ({100*l_r_val/max(1,L_r-1):.1f}%), val_transfer={best_val_rate:.4f} (searched {len(cand_pairs)} pairs)",
        flush=True,
    )

    te_a_d_idx = _d_sl(te_a)
    te_a_r_idx = _r_sl(te_a)

    def _eval_full_controls_at(ld: int, lr: int, tag: str) -> tuple:
        X_tr = d_keys_all[tr_d_idx, ld, :]
        Y_tr = r_keys_all[tr_r_idx, lr, :]
        X_te_a = d_keys_all[te_a_d_idx, ld, :]
        Y_te_a = r_keys_all[te_a_r_idx, lr, :].astype(np.float32)
        sx, sy = _get_svd("d", ld), _get_svd("r", lr)

        fmap = _fit_platos_key_map(None, None, rank_cap=None, svd_x=sx, svd_y=sy)
        rot_hits = _batch_swapped_greedy_eval(
            recip_model, recip_layers, recip_tok, recip_ids_list, recip_subj_pos,
            records, te_b, te_a, lr, _apply_map(X_te_a, fmap), batch_size=batch_size,
        )
        self_hits = _batch_swapped_greedy_eval(
            recip_model, recip_layers, recip_tok, recip_ids_list, recip_subj_pos,
            records, te_b, te_a, lr, Y_te_a, batch_size=batch_size,
        )
        # Control 1: random orthogonal rotation
        rand_map = _fit_random_rotation_map(None, None, seed=_det_seed(f"rand_rot|{pair_tag}|{tag}|{ld}|{lr}"), svd_x=sx, svd_y=sy)
        rand_hits = _batch_swapped_greedy_eval(
            recip_model, recip_layers, recip_tok, recip_ids_list, recip_subj_pos,
            records, te_b, te_a, lr, _apply_map(X_te_a, rand_map), batch_size=batch_size,
        )
        # Control 2: rotation fitted on shuffled pairs
        rng_sh = np.random.default_rng(_det_seed(f"shuf_pair|{pair_tag}|{tag}|{ld}|{lr}"))
        perm = rng_sh.permutation(len(X_tr))
        # Permuted X_tr has identical mean & singular spectrum; permute only the row ordering of Xc!
        sx_perm = (sx[0], sx[1][perm], sx[2], sx[3])
        shuf_map = _fit_platos_key_map(None, None, rank_cap=None, svd_x=sx_perm, svd_y=sy)
        shuf_hits = _batch_swapped_greedy_eval(
            recip_model, recip_layers, recip_tok, recip_ids_list, recip_subj_pos,
            records, te_b, te_a, lr, _apply_map(X_te_a, shuf_map), batch_size=batch_size,
        )
        # Control 3: recipient mean key
        mean_vec = np.repeat(Y_tr.astype(np.float64).mean(axis=0, keepdims=True).astype(np.float32), len(te_b), axis=0)
        mean_hits = _batch_swapped_greedy_eval(
            recip_model, recip_layers, recip_tok, recip_ids_list, recip_subj_pos,
            records, te_b, te_a, lr, mean_vec, batch_size=batch_size,
        )

        res = {
            "donor_layer": int(ld), "recip_layer": int(lr),
            "donor_pct": round(100.0 * ld / max(1, L_d - 1), 1),
            "recip_pct": round(100.0 * lr / max(1, L_r - 1), 1),
            "val_mnn": round(float(mnn_mat[ld, lr]), 5),
            "map_rank_r": fmap["rank_r"],
            "map_global_scale": fmap["scale"],
            "rotation_transfer": _boot_rate_ci(rot_hits, _det_seed(f"b|{pair_tag}|{tag}|rot")),
            "self_swap": _boot_rate_ci(self_hits, _det_seed(f"b|{pair_tag}|{tag}|self")),
            "rotation_over_self_swap": _boot_ratio_ci(rot_hits, self_hits, _det_seed(f"b|{pair_tag}|{tag}|rat")),
            "controls": {
                "random_rotation": _boot_rate_ci(rand_hits, _det_seed(f"b|{pair_tag}|{tag}|rand")),
                "shuffled_pairs_rotation": _boot_rate_ci(shuf_hits, _det_seed(f"b|{pair_tag}|{tag}|shuf")),
                "recipient_mean_key": _boot_rate_ci(mean_hits, _det_seed(f"b|{pair_tag}|{tag}|mean")),
            },
        }
        return res, fmap, rot_hits, self_hits

    # 3. Held-out test evaluation at transfer-selected layers (PRIMARY 71f) and MNN-selected layers (71e)
    test_at_val_sel, fmap_primary, rot_hits_p, self_hits_p = _eval_full_controls_at(l_d_val, l_r_val, "val_selected")
    if (l_d_mnn, l_r_mnn) == (l_d_val, l_r_val):
        test_at_mnn_sel = dict(test_at_val_sel)
        test_at_mnn_sel["same_as_val_selected"] = True
    else:
        test_at_mnn_sel, _, _, _ = _eval_full_controls_at(l_d_mnn, l_r_mnn, "mnn_selected")
        test_at_mnn_sel["same_as_val_selected"] = False

    # 4. Rank sweep 16 / 64 / 256 / 512 / full at transfer-selected layers (71e)
    rank_sweep_out = {}
    X_tr_p = d_keys_all[tr_d_idx, l_d_val, :]
    Y_tr_p = r_keys_all[tr_r_idx, l_r_val, :]
    X_te_a_p = d_keys_all[te_a_d_idx, l_d_val, :]
    for rc in RANK_SWEEP:
        rtag = "full" if rc is None else f"r{rc}"
        if rc is None:
            rh = rot_hits_p
            rmap = fmap_primary
        else:
            rmap = _fit_platos_key_map(None, None, rank_cap=rc, svd_x=_get_svd("d", l_d_val), svd_y=_get_svd("r", l_r_val))
            rh = _batch_swapped_greedy_eval(
                recip_model, recip_layers, recip_tok, recip_ids_list, recip_subj_pos,
                records, te_b, te_a, l_r_val, _apply_map(X_te_a_p, rmap), batch_size=batch_size,
            )
        rank_sweep_out[rtag] = {
            "rank_r": rmap["rank_r"],
            "global_scale": rmap["scale"],
            "rotation_transfer": _boot_rate_ci(rh, _det_seed(f"b|{pair_tag}|rk|{rtag}")),
            "share_of_full_rotation": _boot_ratio_ci(rh, rot_hits_p, _det_seed(f"b|{pair_tag}|rk_f|{rtag}")),
            "share_of_self_swap": _boot_ratio_ci(rh, self_hits_p, _det_seed(f"b|{pair_tag}|rk_s|{rtag}")),
        }

    # 5. Depth profile across 15 / 22 / 30 / 38 / 50 / 60 / 70 / 85% (71e)
    by_depth_profile = {}
    saved_facts_maps = {}
    for pct in DEPTH_PROFILE_PCTS:
        ld_p = _pct_to_layer(pct, L_d)
        lr_p = _pct_to_layer(pct, L_r)
        res_d, fmap_d, _, _ = _eval_full_controls_at(ld_p, lr_p, f"depth_{pct}")
        by_depth_profile[f"{pct}pct"] = res_d
        if pair_tag == "gemma4_31b_to_qwen38_27b" and pct in (30, 50, 70, 85):
            saved_facts_maps[f"d{pct}__mx"] = fmap_d["mx"].astype(np.float32)
            saved_facts_maps[f"d{pct}__my"] = fmap_d["my"].astype(np.float32)
            saved_facts_maps[f"d{pct}__W"] = fmap_d["W"].astype(np.float32)

    if pair_tag == "gemma4_31b_to_qwen38_27b":
        saved_facts_maps["val_sel__mx"] = fmap_primary["mx"].astype(np.float32)
        saved_facts_maps["val_sel__my"] = fmap_primary["my"].astype(np.float32)
        saved_facts_maps["val_sel__W"] = fmap_primary["W"].astype(np.float32)
        saved_facts_maps["meta_json"] = np.array(json.dumps({
            "pair": pair_tag, "stack": "PyTorch + Transformers", "precision": "bfloat16",
            "val_selected_layers": {"donor": l_d_val, "recip": l_r_val},
            "note_item78a": "Fitted in PyTorch BF16; cross-stack if applied to quantized MLX states.",
        }))
        np.savez(out_dir / "facts_rotation_gemma_to_qwen_bf16.npz", **saved_facts_maps)

    # Pre-stated Item 71f verdict on held-out test split at transfer-selected layers
    rot_r = test_at_val_sel["rotation_transfer"]["rate"]
    self_r = test_at_val_sel["self_swap"]["rate"]
    ctrl_rates = {k: v["rate"] for k, v in test_at_val_sel["controls"].items()}
    max_ctrl = max(ctrl_rates.values())
    cond_transfer = bool(self_r > 0.0 and rot_r >= 0.50 * self_r)
    cond_controls = bool(max_ctrl <= 0.10)
    reproduces = bool(cond_transfer and cond_controls)

    verdict_71f = {
        "rule": "recipe_reproduces iff test rotation_transfer >= 0.50 * self_swap AND every control <= 0.10 absolute",
        "rotation_transfer": rot_r,
        "self_swap": self_r,
        "ratio_rotation_over_self_swap": test_at_val_sel["rotation_over_self_swap"]["ratio"],
        "max_control_rate": round(float(max_ctrl), 5),
        "control_rates": ctrl_rates,
        "cond_ge_50pct_of_self_swap": cond_transfer,
        "cond_all_controls_le_10pct": cond_controls,
        "recipe_reproduces": reproduces,
        "recorded_verdict": "recipe reproduces" if reproduces else "does not reproduce",
    }

    print(
        f"[{pair_tag} TEST RESULT] rot={rot_r:.4f} vs self={self_r:.4f} (ratio={verdict_71f['ratio_rotation_over_self_swap']}) | "
        f"ctrls(rand/shuf/mean)={ctrl_rates['random_rotation']:.4f}/{ctrl_rates['shuffled_pairs_rotation']:.4f}/{ctrl_rates['recipient_mean_key']:.4f} | "
        f"r256={rank_sweep_out['r256']['rotation_transfer']['rate']:.4f} | MNN_sel={test_at_mnn_sel['rotation_transfer']['rate']:.4f} | "
        f"VERDICT={verdict_71f['recorded_verdict']} ({time.time()-t0:.1f}s)",
        flush=True,
    )

    return {
        "pair": pair_tag,
        "donor": donor_key,
        "recipient": recip_key,
        "counts": {
            "donor_known_excl_tok0": int(len(d_keep)),
            "recip_known_excl_tok0": int(len(r_keep)),
            "shared_known_excl_tok0": int(len(shared_idxs)),
            "n_usable_relations": len(sp["usable_relations"]),
            "usable_relations": sp["usable_relations"],
            "n_train_facts": int(len(tr_f)),
            "n_val_facts": int(len(va_f)),
            "n_test_facts": int(len(te_f)),
            "n_val_swap_pairs": int(len(va_b)),
            "n_test_swap_pairs": int(len(te_b)),
        },
        "identity_self_patch_guard": {"layer": int(l_mid), "n_items": int(guard_n), "acc": round(self_identity_acc, 5)},
        "verdict_71f": verdict_71f,
        "test_at_val_selected_layers": test_at_val_sel,
        "test_at_mnn_selected_layers": test_at_mnn_sel,
        "rank_sweep_at_val_selected": rank_sweep_out,
        "depth_profile_test": by_depth_profile,
        "val_layer_search_top10": sorted(val_search, key=lambda x: x["val_transfer_rate"], reverse=True)[:10],
        "elapsed_sec": round(time.time() - t0, 2),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--relations-data-dir", type=Path, required=True, help="Path to MIT evandez/relations/data outside git")
    ap.add_argument("--cache-dir", type=Path, required=True)
    ap.add_argument("--out-json", type=Path, required=True)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--allow-missing-bos", action="store_true", help="Item 84f explicit override if BOS < 100%")
    args = ap.parse_args()

    import torch

    t0 = time.time()
    args.cache_dir.mkdir(parents=True, exist_ok=True)
    args.out_json.parent.mkdir(parents=True, exist_ok=True)

    records, data_meta = load_mit_factual_relations(args.relations_data_dir)
    print(f"[ITEM71] Loaded {len(records)} MIT factual samples across {data_meta['factual_files_count']} relations (sha={data_meta['factual_corpus_sha256'][:16]})", flush=True)

    model_infos = {}
    caches = {}
    pair_results = {}

    def _run_model_extract(mkey: str, model, tok, layers, info: dict) -> tuple:
        tm = time.time()
        ids_list, subj_pos, tok_meta = _tokenize_and_locate_subject(records, tok, allow_missing_bos=args.allow_missing_bos)
        valid_idxs = [i for i in range(len(records)) if subj_pos[i] > 0]
        print(f"[ITEM71:{mkey}] Greedy decoding {len(valid_idxs)} valid facts (excl tok0={tok_meta['n_prompts_last_subj_is_tok0']}, missing={tok_meta['n_prompts_missing_subj_span']})...", flush=True)
        gens = _batch_greedy_decode(model, tok, ids_list, valid_idxs, batch_size=args.batch_size)
        known_idxs = np.array(
            [valid_idxs[k] for k, g in enumerate(gens) if _greedy_matches_object(g, records[valid_idxs[k]]["object"])],
            dtype=np.int32,
        )
        print(f"[ITEM71:{mkey}] Known facts: {len(known_idxs)}/{len(valid_idxs)} ({100.0*len(known_idxs)/max(1,len(valid_idxs)):.1f}%) [bos_began={tok_meta['n_prompts_began_with_bos']}, explicit_bos={tok_meta['explicit_bos_prepended_count']}] | Extracting ALL {len(layers)} layers...", flush=True)
        assert len(known_idxs) >= 50, f"Too few known facts ({len(known_idxs)}) for {mkey}!"
        keys = _extract_all_layer_keys(model, layers, tok, ids_list, subj_pos, known_idxs, batch_size=args.batch_size)
        info["tokenization_and_bos"] = tok_meta
        info["n_valid_excl_tok0"] = int(len(valid_idxs))
        info["n_known_facts"] = int(len(known_idxs))
        info["known_rate"] = round(float(len(known_idxs)) / max(1, len(valid_idxs)), 5)
        info["extract_sec"] = round(time.time() - tm, 2)
        print(f"[ITEM71:{mkey}] Extracted keys {keys.shape} ({keys.nbytes/1e9:.2f} GB) in {info['extract_sec']}s", flush=True)
        return {"keep_idxs": known_idxs, "keys": keys}, ids_list, subj_pos

    # 1. Load gemma4_31b ONCE (donor only) -> extract keys -> unload
    m_g, tok_g, lay_g, info_g = _load_model_and_tok_bf16("gemma4_31b")
    caches["gemma4_31b"], _, _ = _run_model_extract("gemma4_31b", m_g, tok_g, lay_g, info_g)
    model_infos["gemma4_31b"] = info_g
    del m_g, tok_g, lay_g
    gc.collect()
    torch.cuda.empty_cache()

    # 2. Load qwen38_27b ONCE -> extract keys -> run pair (gemma4_31b -> qwen38_27b) -> unload
    m_q, tok_q, lay_q, info_q = _load_model_and_tok_bf16("qwen38_27b")
    caches["qwen38_27b"], ids_q, sp_q = _run_model_extract("qwen38_27b", m_q, tok_q, lay_q, info_q)
    model_infos["qwen38_27b"] = info_q
    pair_results["gemma4_31b_to_qwen38_27b"] = _evaluate_pair_on_recipient(
        "gemma4_31b", "qwen38_27b", caches["gemma4_31b"], caches["qwen38_27b"],
        m_q, lay_q, tok_q, ids_q, sp_q, records, args.out_json.parent, batch_size=args.batch_size,
    )
    del m_q, tok_q, lay_q
    gc.collect()
    torch.cuda.empty_cache()

    # 3. Load qwen3_06b ONCE -> extract keys -> run BOTH (gemma4_31b -> qwen3_06b) and (qwen38_27b -> qwen3_06b) -> unload
    m_s, tok_s, lay_s, info_s = _load_model_and_tok_bf16("qwen3_06b")
    caches["qwen3_06b"], ids_s, sp_s = _run_model_extract("qwen3_06b", m_s, tok_s, lay_s, info_s)
    model_infos["qwen3_06b"] = info_s
    for d_key in ("gemma4_31b", "qwen38_27b"):
        pair_results[f"{d_key}_to_qwen3_06b"] = _evaluate_pair_on_recipient(
            d_key, "qwen3_06b", caches[d_key], caches["qwen3_06b"],
            m_s, lay_s, tok_s, ids_s, sp_s, records, args.out_json.parent, batch_size=args.batch_size,
        )
    del m_s, tok_s, lay_s
    gc.collect()
    torch.cuda.empty_cache()

    report = {
        "status": "COMPLETE",
        "exploratory_only": True,
        "item": "Item 71 & Item 77 (Plato's Key Replication on Our Models — PyTorch + Transformers, bfloat16, Sequential Single-Model Loading, Forward Passes Only)",
        "source_post": "Cheng, Liu, Yau, and Re, Hazy Research blog (2026-11-25): Plato's Key",
        "deviation_note_item77b": (
            "The Plato's Key blog post used base models and lists post-trained models as untested; "
            "our line-up uses instruction-tuned checkpoints (google/gemma-4-31B-it, Qwen/Qwen3.8-27B, Qwen/Qwen3-0.6B). "
            "Exact Hugging Face model IDs and commit revision hashes are recorded in `models`."
        ),
        "prior_attempts_record_item83": {
            "attempt_1_failed": {
                "gemma4_31b_known_facts": "0/9696 (0.0%)",
                "qwen38_27b_known_facts": "2938/9696 (30.3%)",
                "root_cause": (
                    "google/gemma-4-31B-it fast tokenizer in transformers 5.x sets add_bos_token=False, so "
                    "add_special_tokens=True omitted BOS (id=2), causing Gemma 4 to collapse into repetition."
                ),
                "fix": "Explicitly prepend tokenizer.bos_token_id when defined and absent at index 0, plus fail-fast >=50 known-facts guard.",
                "fix_commit": "544f8b7",
            },
            "attempt_2_exited_on_guard": {
                "gemma4_31b_known_facts": "3095/9696 (31.9%, bos_began=9696, explicit_bos=9696)",
                "qwen38_27b_known_facts": "2938/9696 (30.3%, no BOS defined)",
                "qwen3_06b_known_facts": "691/9696 (7.1%, no BOS defined)",
                "gemma4_31b_to_qwen38_27b_preview": "rot=0.6098 vs self=0.5902 (ratio=1.03333), ctrls=0.0557/0.0492/0.0525, r256=0.5410, MNN_sel=0.3115 (recipe reproduces)",
                "root_cause": (
                    "Left-padding mixed-length prompts in bfloat16 SDPA perturbed Qwen3-0.6B borderline greedy decisions "
                    "(unpatched mixed-pad=0.857 vs unpatched bs=1=1.000), dropping the 16-item identity self-patch guard to 0.8125."
                ),
                "fix": "Group all decode, extraction, and swap batches strictly by exact sequence length (zero padding tokens) and store keys in lossless float32; added Item 84f 100% BOS gate.",
            },
        },
        "bos_summary_per_model_item83_84f": {
            mk: {
                "tokenizer_bos_token_id": mv["tokenization_and_bos"]["tokenizer_bos_token_id"],
                "bos_present_on_all_prompts": bool(
                    mv["tokenization_and_bos"]["tokenizer_bos_token_id"] is not None
                    and mv["tokenization_and_bos"]["n_texts_began_with_bos"] == mv["tokenization_and_bos"]["n_texts"]
                ),
                "n_texts_began_with_bos": mv["tokenization_and_bos"]["n_texts_began_with_bos"],
                "n_texts": mv["tokenization_and_bos"]["n_texts"],
                "explicit_bos_prepended_count": mv["tokenization_and_bos"]["explicit_bos_prepended_count"],
                "allow_missing_bos_override": mv["tokenization_and_bos"]["allow_missing_bos_override"],
            }
            for mk, mv in model_infos.items()
        },
        "stack": "PyTorch + Transformers",
        "precision": "bfloat16",
        "gpu_name": torch.cuda.get_device_name(0),
        "torch_version": torch.__version__,
        "dataset_meta": data_meta,
        "models": model_infos,
        "pairs": pair_results,
        "summary_verdicts_71f": {k: v["verdict_71f"]["recorded_verdict"] for k, v in pair_results.items()},
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "elapsed_sec": round(time.time() - t0, 2),
    }
    args.out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"\n[ITEM71 ALL DONE] Saved {args.out_json} in {report['elapsed_sec']}s | Verdicts={report['summary_verdicts_71f']}", flush=True)


if __name__ == "__main__":
    main()
