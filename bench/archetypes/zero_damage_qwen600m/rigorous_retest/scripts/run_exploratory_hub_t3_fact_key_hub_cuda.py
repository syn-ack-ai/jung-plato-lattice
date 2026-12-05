#!/usr/bin/env python3
"""
Pre-Registered Exploratory Universal Edit Hub — T3: Fact-Key Hub Test (Log §12.3, Item 71 Setup).

Authority: Author's Reply (2026-12-04 ~15:50 PT) Section D (T3) & Section F,
and Author's Reply (2026-12-04 ~15:55 PT) GO.
Pre-committed STRICTLY BEFORE launching. Base checkpoints only (bf16, TF32 OFF,
Item 84f/85 native BOS, strictly ONE model loaded at a time on 96 GB GPU so donor keys
are cached first before recipient causal evaluation). Zero training. Zero paper/ edits.
Zero fact text ever stored in reports, caches, or logs.

Protocol (5 Independent Base Families, MIT `evandez/relations` 26 Factual Relations):
  - Models (`bf16`, TF32 OFF, strictly one model in VRAM at a time):
      1. `gemma4_31b_base` (`google/gemma-4-31B`, 31B)
      2. `qwen25_32b_base` (`Qwen/Qwen2.5-32B`, 32B)
      3. `llama31_8b_base` (`meta-llama/Llama-3.1-8B`, 8B)
      4. `mistral7b_base`  (`mistralai/Mistral-7B-v0.3`, 7B)
      5. `olmo3_7b_base`   (`allenai/Olmo-3-1025-7B`, 7B)
  - Whole-Relation Holdout Split (primary, per Section D T3):
      * All 26 MIT factual relations sorted deterministically and partitioned into:
        - `18` TRAIN relations (used ONLY to fit the `pairwise_facts` positive-control map,
          capped at <= 4,500 facts matching Item 71c),
        - `4` VALIDATION relations (used ONLY to select donor/recipient depth pair `(d_s*, d_t*)`),
        - `4` STRICTLY HELD-OUT TEST relations (NEVER seen during map fitting or depth selection!).
      * Neutral calibration `tok4` passages (`1,000` non-myth `gut+proc+chat`, NEVER pos0):
        strictly split `600` (frozen 4-family GPA hub build) / `400` (disjoint 5th-family onboarding).
  - Pre-Registered Arms at BOTH `k = 256` AND `k = 512` (plus full-rank `pairwise_facts` ceiling):
      1. `self_swap` (native recipient key A swapped into prompt B — Item 71 native ceiling)
      2. `pairwise_facts` (known positive: direct Procrustes fitted on 18 train relations' fact keys)
      3. `pairwise_neutral` (direct Procrustes fitted strictly on 600 neutral `tok4` passages)
      4. `hub_in_core` (both donor & recipient inside the frozen 4-family neutral GPA hub)
      5. `hub_heldout_donor` (unseen donor family onboarded to frozen 4-family hub on 400 disjoint passages)
      6. `hub_heldout_recipient` (unseen recipient family onboarded to frozen 4-family hub on 400 disjoint passages)
      7. Negative Controls (`<= 0.10` absolute bar): `random_rotation`, `shuffled_pairs_rotation`,
         `recipient_mean_key`.
  - Pre-Registered Causal Pairs Evaluated (loading ONLY `qwen25_32b_base` & `mistral7b_base` in Stage 3):
      * Pair 1: `gemma4_31b_base -> qwen25_32b_base` (flagship ~30B -> ~30B pair: tests `pairwise_facts`,
        `pairwise_neutral`, `hub_in_core`, `hub_heldout_donor` [gemma4 held out], AND `hub_heldout_recipient`
        [qwen25 held out]!)
      * Pair 2: `mistral7b_base -> qwen25_32b_base` (held-out smaller donor -> ~30B core recipient)
      * Pair 3: `gemma4_31b_base -> mistral7b_base` (~30B core donor -> held-out smaller recipient)
  - Locked T3 Reading (stated strictly before any run):
      Per arm & rank `k in (256, 512)`:
        1. Item 71 native bar: `transfer_rate >= 0.50 * self_swap_rate`
        2. Item 71 negative-controls bar: `max(random_rotation, shuffled_pairs_rotation, recipient_mean_key) <= 0.10`
        3. Hub retention bar: hub loss `<= 20%` relative to direct map (`hub / direct >= 0.80`),
           evaluated transparently against BOTH `pairwise_neutral` (apples-to-apples label-free)
           and `pairwise_facts` (oracle fact-key direct map), with 10,000-draw paired bootstrap 95% CIs!
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import gc
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import sys
import time
from typing import Any
import zlib

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

EXPECTED_PASSAGES_SHA256 = "bddc080b0e4c9084f34924135c3af6877584f178f1e6c2c4d33af74a6d160c60"
NEUTRAL_DOMAINS = ("gut", "proc", "chat")
DEPTHS_8 = (15, 22, 30, 38, 50, 60, 70, 85)
TOK4_FRACS = (0.25, 0.50, 0.75, 1.00)
WIDTHS_K = (256, 512)
N_NEUT_HUB = 600
N_NEUT_ONBOARD = 400
N_NEUT_TOTAL = N_NEUT_HUB + N_NEUT_ONBOARD
MAX_TRAIN_FACTS = 4500
MAX_EVAL_SWAPS = 400
MAX_VAL_SWAPS = 200
MAX_NEW_TOKENS = 10
MAX_PASSAGE_LEN = 384
N_BOOT = 10000
SEED_T3 = 202612043

MODEL_SPECS: dict[str, dict[str, Any]] = {
    "gemma4_31b_base": {"hf_id": "google/gemma-4-31B", "batch_size": 32},
    "qwen25_32b_base": {"hf_id": "Qwen/Qwen2.5-32B", "batch_size": 32},
    "llama31_8b_base": {"hf_id": "meta-llama/Llama-3.1-8B", "batch_size": 64},
    "mistral7b_base": {"hf_id": "mistralai/Mistral-7B-v0.3", "batch_size": 64},
    "olmo3_7b_base": {"hf_id": "allenai/Olmo-3-1025-7B", "batch_size": 64},
}
ALL_5_MODELS = tuple(MODEL_SPECS.keys())


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def det_seed(tag: str) -> int:
    return int(zlib.crc32(tag.encode("utf-8")) & 0x7FFFFFFF)


def norm_ans(s: str) -> str:
    return re.sub(r"\s+", " ", s.strip().lower())


def greedy_matches(gen_text: str, target_obj: str) -> bool:
    g = norm_ans(gen_text).lstrip("\"'`:- ")
    t = norm_ans(target_obj)
    if not g or not t:
        return False
    if g == t:
        return True
    if g.startswith(t):
        nxt = g[len(t)]
        if not nxt.isalnum():
            return True
    return False


def tok4_positions(seq_len: int) -> list[int]:
    assert seq_len >= 2
    pts = [max(1, int(round(q * (seq_len - 1)))) for q in TOK4_FRACS]
    assert min(pts) >= 1
    return pts


def fit_pca(X: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray, float, np.ndarray]:
    Xd = np.asarray(X, dtype=np.float64)
    mu = Xd.mean(axis=0, keepdims=True)
    Xc = Xd - mu
    n, d = Xc.shape
    ke = min(int(k), n - 1, d)
    if d <= n:
        vals, vecs = np.linalg.eigh((Xc.T @ Xc) / float(n))
        V = vecs[:, np.argsort(vals)[::-1][:ke]]
    else:
        _, _, vt = np.linalg.svd(Xc, full_matrices=False)
        V = vt[:ke].T
    Z = Xc @ V
    rms = max(1e-12, float(np.sqrt(np.mean(Z ** 2))))
    return mu, V, rms, Z / rms


def apply_pca(X: np.ndarray, mu: np.ndarray, V: np.ndarray, rms: float) -> np.ndarray:
    return ((np.asarray(X, dtype=np.float64) - mu) @ V) / rms


def unproject_pca(Z: np.ndarray, mu: np.ndarray, V: np.ndarray, rms: float) -> np.ndarray:
    return mu + (np.asarray(Z, dtype=np.float64) * rms) @ V.T


def fit_procrustes(A: np.ndarray, B: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    A = np.asarray(A, dtype=np.float64)
    B = np.asarray(B, dtype=np.float64)
    ma, mb = A.mean(0, keepdims=True), B.mean(0, keepdims=True)
    Ac, Bc = A - ma, B - mb
    U, _, Vt = np.linalg.svd(Bc.T @ Ac, full_matrices=False)
    R = U @ Vt
    s = float(np.linalg.norm(Bc, "fro") / max(1e-12, np.linalg.norm(Ac @ R.T, "fro")))
    return ma, mb, R, s


def apply_procrustes(A: np.ndarray, params: tuple[np.ndarray, np.ndarray, np.ndarray, float]) -> np.ndarray:
    ma, mb, R, s = params
    return mb + s * ((np.asarray(A, dtype=np.float64) - ma) @ R.T)


def fit_direct_native_procrustes(A_tr: np.ndarray, B_tr: np.ndarray, rank_k: int | None = None) -> dict[str, Any]:
    """Exact Item 71 direct native Procrustes (full rank or top-k PCA subspace)."""
    A = np.asarray(A_tr, dtype=np.float64)
    B = np.asarray(B_tr, dtype=np.float64)
    if rank_k is None:
        ma, mb = A.mean(0, keepdims=True), B.mean(0, keepdims=True)
        Ac, Bc = A - ma, B - mb
        U, _, Vt = np.linalg.svd(Bc.T @ Ac, full_matrices=False)
        R = U @ Vt
        s = float(np.linalg.norm(Bc, "fro") / max(1e-12, np.linalg.norm(Ac @ R.T, "fro")))
        return {"kind": "full", "ma": ma, "mb": mb, "W": s * R.T}
    mu_a, V_a, rms_a, Za = fit_pca(A, rank_k)
    mu_b, V_b, rms_b, Zb = fit_pca(B, rank_k)
    proc = fit_procrustes(Za, Zb)
    return {"kind": "pca", "pca_a": (mu_a, V_a, rms_a), "pca_b": (mu_b, V_b, rms_b), "proc": proc}


def apply_direct_map(X_a: np.ndarray, m: dict[str, Any]) -> np.ndarray:
    X = np.asarray(X_a, dtype=np.float64)
    if m["kind"] == "full":
        return m["mb"] + (X - m["ma"]) @ m["W"]
    Za = apply_pca(X, *m["pca_a"])
    Zb_hat = apply_procrustes(Za, m["proc"])
    return unproject_pca(Zb_hat, *m["pca_b"])


def fit_gpa_hub(Z_dict: dict[str, np.ndarray], n_iters: int = 8) -> tuple[np.ndarray, dict[str, Any]]:
    keys = sorted(Z_dict.keys())
    C = Z_dict[keys[0]].copy()
    for _ in range(n_iters):
        al = [apply_procrustes(Z_dict[k], fit_procrustes(Z_dict[k], C)) for k in keys]
        C = np.mean(al, axis=0)
        C = C - C.mean(0, keepdims=True)
        C = C / max(1e-12, float(np.sqrt(np.mean(C ** 2))))
    maps = {k: fit_procrustes(Z_dict[k], C) for k in keys}
    return C, maps


def map_states_via_hub(
    X_src: np.ndarray,
    pca_src: tuple[np.ndarray, np.ndarray, float],
    pca_tgt: tuple[np.ndarray, np.ndarray, float],
    proc_src_to_hub: tuple[np.ndarray, np.ndarray, np.ndarray, float],
    proc_tgt_to_hub: tuple[np.ndarray, np.ndarray, np.ndarray, float],
) -> np.ndarray:
    """Map donor states src -> PCA_src -> hub -> inverse(tgt_to_hub) -> PCA_tgt -> tgt native."""
    Z_s = apply_pca(X_src, *pca_src)
    Z_h = apply_procrustes(Z_s, proc_src_to_hub)
    ma_t, mb_t, R_t, s_t = proc_tgt_to_hub
    # Invert mb_t + s_t * (Z_t - ma_t) @ R_t.T = Z_h -> Z_t = ma_t + ((Z_h - mb_t) / s_t) @ R_t
    Z_t = ma_t + ((Z_h - mb_t) / max(1e-12, float(s_t))) @ R_t
    return unproject_pca(Z_t, *pca_tgt)


def load_mit_factual_relations(data_dir: Path) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    fact_dir = data_dir / "factual"
    assert fact_dir.exists(), f"Missing MIT factual relations dir: {fact_dir}"
    files = sorted(fact_dir.glob("*.json"))
    assert len(files) > 0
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
        b_idx = tmpl.index("{}")
        prefix, suffix = tmpl[:b_idx], tmpl[b_idx + 2 :]
        samples = d.get("samples", [])
        rel_counts[rname] = int(len(samples))
        for si, s in enumerate(samples):
            subj = str(s["subject"]).strip()
            obj = str(s["object"]).strip()
            if not subj or not obj:
                continue
            prompt = prefix + subj + suffix
            records.append({
                "idx": len(records),
                "relation": rname,
                "sample_idx": si,
                "prompt": prompt,
                "subj_start": len(prefix),
                "subj_end": len(prefix) + len(subj),
                "object": obj,
                "obj_norm": norm_ans(obj),
            })
    meta = {
        "source": "github.com/evandez/relations (Hernandez et al. 2024, MIT License)",
        "factual_files_count": len(files),
        "total_facts_loaded": len(records),
        "factual_corpus_sha256": h_all.hexdigest(),
        "counts_by_relation": rel_counts,
        "zero_fact_text_stored": True,
    }
    return records, meta


def load_neutral_passages(passages_jsonl: Path) -> tuple[list[str], str]:
    sha = sha256_file(passages_jsonl)
    assert sha == EXPECTED_PASSAGES_SHA256, f"passages.jsonl SHA mismatch: {sha}"
    rows = [json.loads(l) for l in passages_jsonl.read_text(encoding="utf-8").splitlines() if l.strip()]
    neut = [str(r["text"]).strip() for r in rows if str(r.get("domain", "")) in NEUTRAL_DOMAINS]
    rng = np.random.default_rng(SEED_T3)
    perm = rng.permutation(len(neut))
    return [neut[int(i)] for i in perm[:N_NEUT_TOTAL]], sha


def _iter_exact_length_batches(indices: list[int], seq_lens: list[int], batch_size: int):
    by_len = defaultdict(list)
    for k, sl in zip(indices, seq_lens):
        by_len[int(sl)].append(k)
    for sl in sorted(by_len.keys()):
        grp = by_len[sl]
        for st in range(0, len(grp), batch_size):
            yield sl, grp[st : st + batch_size]


def _tokenize_facts_with_bos(records: list[dict[str, Any]], tok: Any) -> tuple[list[list[int]], np.ndarray, dict[str, Any]]:
    ids_list = []
    subj_pos = np.full(len(records), -1, dtype=np.int32)
    bos_id = tok.bos_token_id
    n_bos = 0
    n_prep = 0
    n_tok0 = 0
    for i, rec in enumerate(records):
        enc = tok(rec["prompt"], add_special_tokens=True, return_offsets_mapping=True)
        ids = list(enc["input_ids"])
        offs = list(enc["offset_mapping"])
        if bos_id is not None and (not ids or int(ids[0]) != int(bos_id)):
            ids = [int(bos_id)] + ids
            offs = [(0, 0)] + offs
            n_prep += 1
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
    if bos_id is not None:
        assert n_bos == len(records), f"Item 84f BOS gate failed: {n_bos}/{len(records)}"
    return ids_list, subj_pos, {
        "bos_token_id": int(bos_id) if bos_id is not None else None,
        "n_bos": int(n_bos),
        "n_prepended": int(n_prep),
        "n_tok0": int(n_tok0),
        "n_missing": int(np.sum(subj_pos < 0)),
    }


def _sync_file(src: Path, dst_dir: Path | None) -> None:
    if dst_dir is None:
        return
    dst_dir.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(src, dst_dir / src.name)
    print(f"[SYNC] {src.name} ({src.stat().st_size/1e6:.1f} MB) -> {dst_dir / src.name}", flush=True)


def _clear_hf_cache_repo(repo_id: str) -> None:
    hf_home = Path(os.environ.get("HF_HOME", str(Path.home() / ".cache" / "huggingface")))
    repo_dir = hf_home / "hub" / f"models--{repo_id.replace('/', '--')}"
    if repo_dir.exists():
        shutil.rmtree(repo_dir, ignore_errors=True)
        print(f"[CACHE] Cleared {repo_dir.name}", flush=True)


def _load_one_model_bf16(PB: Any, repo_id: str, hf_token: str | None):
    import torch
    model, tok, rev_sha = PB._load_model_bf16(repo_id, hf_token=hf_token)
    for p in model.parameters():
        p.requires_grad_(False)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id if tok.eos_token_id is not None else 0
    layers, emb_layer = PB._find_decoder_layers_and_embed(model)
    n_layers = len(layers)
    d_model = int(emb_layer.weight.shape[1])
    return model, tok, layers, n_layers, d_model, rev_sha


def _batch_greedy_decode(model, tok, ids_list: list[list[int]], idxs: list[int], batch_size: int) -> list[str]:
    import torch
    pad_id = int(tok.pad_token_id)
    out = [""] * len(idxs)
    lens = [len(ids_list[idxs[k]]) for k in range(len(idxs))]
    for sl, chunk in _iter_exact_length_batches(list(range(len(idxs))), lens, batch_size):
        seqs = [ids_list[idxs[k]] for k in chunk]
        inp = torch.tensor(seqs, dtype=torch.long, device="cuda:0")
        am = torch.ones_like(inp)
        with torch.inference_mode():
            gen = model.generate(
                input_ids=inp,
                attention_mask=am,
                max_new_tokens=MAX_NEW_TOKENS,
                do_sample=False,
                pad_token_id=pad_id,
            )
        new_toks = gen[:, sl:].cpu().tolist()
        for bi, k in enumerate(chunk):
            out[k] = tok.decode(new_toks[bi], skip_special_tokens=True)
    return out


def _eval_swap_pairs_batched(
    model,
    layers,
    tok,
    ids_list: list[list[int]],
    subj_pos: np.ndarray,
    records: list[dict[str, Any]],
    swap_pairs: list[tuple[int, int]],
    layer_idx: int,
    injected_keys: np.ndarray,
    batch_size: int,
) -> np.ndarray:
    """Causal key swap: recipient reads prompt B with `last_subj_tok` replaced at `layer_idx`
    by `injected_keys[k]` (mapped from donor subject A); hit iff greedy output matches object_A."""
    import torch

    n_sw = len(swap_pairs)
    pad_id = int(tok.pad_token_id)
    hits = np.zeros(n_sw, dtype=np.int8)
    b_idxs = [p[1] for p in swap_pairs]
    lens = [len(ids_list[bi]) for bi in b_idxs]

    cur_pos = [None]
    cur_vec = [None]
    step_box = [0]

    def _swap_hook(_mod, _inp, out):
        # Replace ONLY on the prefill pass (seq_len > 1)!
        is_t = isinstance(out, tuple)
        h = out[0] if is_t else out
        if h.shape[1] > 1 and step_box[0] == 0:
            step_box[0] = 1
            h2 = h.clone()
            b_ar = torch.arange(h2.shape[0], device=h2.device)
            h2[b_ar, cur_pos[0], :] = cur_vec[0].to(h2.dtype)
            return (h2,) + out[1:] if is_t else h2
        return out

    hh = layers[layer_idx].register_forward_hook(_swap_hook)
    try:
        for sl, chunk in _iter_exact_length_batches(list(range(n_sw)), lens, batch_size):
            seqs = [ids_list[b_idxs[k]] for k in chunk]
            pos = [int(subj_pos[b_idxs[k]]) for k in chunk]
            inp = torch.tensor(seqs, dtype=torch.long, device="cuda:0")
            am = torch.ones_like(inp)
            cur_pos[0] = torch.tensor(pos, dtype=torch.long, device="cuda:0")
            cur_vec[0] = torch.tensor(injected_keys[chunk], dtype=torch.float32, device="cuda:0")
            step_box[0] = 0
            with torch.inference_mode():
                gen = model.generate(
                    input_ids=inp,
                    attention_mask=am,
                    max_new_tokens=MAX_NEW_TOKENS,
                    do_sample=False,
                    pad_token_id=pad_id,
                )
            new_toks = gen[:, sl:].cpu().tolist()
            for bi, k in enumerate(chunk):
                txt = tok.decode(new_toks[bi], skip_special_tokens=True)
                a_idx = swap_pairs[k][0]
                if greedy_matches(txt, records[a_idx]["object"]):
                    hits[k] = 1
    finally:
        hh.remove()
    return hits


def boot_rate_ci(hits: np.ndarray, seed: int) -> dict[str, Any]:
    h = np.asarray(hits, dtype=np.float64)
    n = len(h)
    if n == 0:
        return {"n": 0, "rate": None, "ci95": [None, None]}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(N_BOOT, n))
    b = h[idx].mean(axis=1)
    return {
        "n": int(n),
        "rate": round(float(h.mean()), 5),
        "ci95": [round(float(np.quantile(b, 0.025)), 5), round(float(np.quantile(b, 0.975)), 5)],
    }


def boot_ratio_ci(num: np.ndarray, den: np.ndarray, seed: int) -> dict[str, Any]:
    a = np.asarray(num, dtype=np.float64)
    b = np.asarray(den, dtype=np.float64)
    n = len(a)
    dm = float(b.mean()) if n else 0.0
    if n == 0 or dm <= 1e-9:
        return {"ratio": None, "ci95": [None, None]}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(N_BOOT, n))
    am = a[idx].mean(axis=1)
    bm = b[idx].mean(axis=1)
    ok = bm > 1e-9
    if np.mean(ok) < 0.95:
        return {"ratio": round(float(a.mean() / dm), 5), "ci95": [None, None]}
    rb = am[ok] / bm[ok]
    return {
        "ratio": round(float(a.mean() / dm), 5),
        "ci95": [round(float(np.quantile(rb, 0.025)), 5), round(float(np.quantile(rb, 0.975)), 5)],
    }


def stage1_extract_caches(args: argparse.Namespace) -> None:
    import torch
    import extract_partb_108_109_110_111_113b_cuda as PB

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")

    records, fmeta = load_mit_factual_relations(args.relations_dir)
    neut_texts, pass_sha = load_neutral_passages(args.passages_jsonl)
    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    sync_dir: Path | None = args.sync_dir
    hf_token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")

    model_keys = [m.strip() for m in args.models.split(",") if m.strip()]
    for mk in model_keys:
        assert mk in MODEL_SPECS
        cache_p = out_dir / f"t3_cache_{mk}.npz"
        if cache_p.exists() or (sync_dir is not None and (sync_dir / cache_p.name).exists()):
            if not cache_p.exists() and sync_dir is not None:
                shutil.copyfile(sync_dir / cache_p.name, cache_p)
            print(f"[SKIP] {cache_p.name} already cached", flush=True)
            continue

        repo_id = MODEL_SPECS[mk]["hf_id"]
        bs = int(MODEL_SPECS[mk]["batch_size"])
        tm0 = time.time()
        print(f"\n=== [T3_CACHE:{mk}] Loading {repo_id} (bf16, TF32 OFF, ONE model at a time) ===", flush=True)
        model = tok = layers = None
        try:
            model, tok, layers, n_layers, d_model, rev_sha = _load_one_model_bf16(PB, repo_id, hf_token)
            d2li = {d: PB._depth_to_layer_idx(n_layers, d) for d in DEPTHS_8}
            uniq_lis = sorted(set(d2li.values()))
            print(f"  [{mk}] L={n_layers} d={d_model} d2li={d2li} rev={rev_sha[:16]}", flush=True)

            # 1. Screen all 9,696 facts via zero-padding exact-length batched greedy decode
            t_sc = time.time()
            ids_list, subj_pos, tok_meta = _tokenize_facts_with_bos(records, tok)
            valid_idxs = [i for i in range(len(records)) if subj_pos[i] >= 1]
            gens = _batch_greedy_decode(model, tok, ids_list, valid_idxs, batch_size=bs)
            known_mask = np.zeros(len(records), dtype=bool)
            for k_i, ri in enumerate(valid_idxs):
                if greedy_matches(gens[k_i], records[ri]["object"]):
                    known_mask[ri] = True
            print(
                f"  [{mk}] Fact screen DONE: {int(known_mask.sum())}/{len(records)} known "
                f"({100.0*known_mask.mean():.1f}%) ({time.time()-t_sc:.1f}s)",
                flush=True,
            )

            # 2. Extract last_subj_tok keys at 8 depths for ALL valid facts (stored in float16)
            t_ex = time.time()
            fact_keys = np.zeros((len(records), len(DEPTHS_8), d_model), dtype=np.float16)
            cap: dict[int, Any] = {}
            hooks = [
                layers[li].register_forward_hook(
                    lambda _m, _i, out, idx=li: cap.__setitem__(idx, (out[0] if isinstance(out, tuple) else out).detach())
                )
                for li in uniq_lis
            ]
            try:
                lens_v = [len(ids_list[i]) for i in valid_idxs]
                for sl, chunk in _iter_exact_length_batches(list(range(len(valid_idxs))), lens_v, bs):
                    r_idxs = [valid_idxs[k] for k in chunk]
                    seqs = [ids_list[i] for i in r_idxs]
                    pos = [int(subj_pos[i]) for i in r_idxs]
                    inp = torch.tensor(seqs, dtype=torch.long, device="cuda:0")
                    am = torch.ones_like(inp)
                    b_ar = torch.arange(len(r_idxs), device="cuda:0")
                    p_t = torch.tensor(pos, dtype=torch.long, device="cuda:0")
                    cap.clear()
                    with torch.inference_mode():
                        _ = PB._forward_hidden_only(model, inp, am)
                    for di, d in enumerate(DEPTHS_8):
                        arr = cap[d2li[d]][b_ar, p_t, :].float().cpu().numpy().astype(np.float16)
                        fact_keys[r_idxs, di, :] = arr
            finally:
                for hh in hooks:
                    hh.remove()
            assert np.all(np.isfinite(fact_keys)), f"Non-finite fact_keys in {mk}"
            print(f"  [{mk}] Fact keys extracted ({time.time()-t_ex:.1f}s)", flush=True)

            # 3. Extract neutral tok4 calibration states (1,000 passages x 4 tokens x 8 depths, NEVER pos0!)
            t_nt = time.time()
            neut_seqs = [PB._encode_native_raw(tok, t, max_len=MAX_PASSAGE_LEN) for t in neut_texts]
            bos_audit = PB._check_native_bos_84f_85(mk, tok, neut_seqs)
            neut_tok4 = np.empty((N_NEUT_TOTAL, 4, len(DEPTHS_8), d_model), dtype=np.float16)
            hooks = [
                layers[li].register_forward_hook(
                    lambda _m, _i, out, idx=li: cap.__setitem__(idx, (out[0] if isinstance(out, tuple) else out).detach())
                )
                for li in uniq_lis
            ]
            try:
                with torch.inference_mode():
                    for pi, ids in enumerate(neut_seqs):
                        pos4 = tok4_positions(len(ids))
                        inp = torch.tensor([ids], dtype=torch.long, device="cuda:0")
                        cap.clear()
                        _ = PB._forward_hidden_only(model, inp, torch.ones_like(inp))
                        for di, d in enumerate(DEPTHS_8):
                            neut_tok4[pi, :, di, :] = cap[d2li[d]][0, pos4].float().cpu().numpy().astype(np.float16)
            finally:
                for hh in hooks:
                    hh.remove()
            assert np.all(np.isfinite(neut_tok4)), f"Non-finite neut_tok4 in {mk}"
            print(f"  [{mk}] Neutral tok4 extracted ({time.time()-t_nt:.1f}s)", flush=True)

            meta = {
                "model_key": mk,
                "hf_id": repo_id,
                "hf_revision_sha": rev_sha,
                "n_layers": n_layers,
                "d_model": d_model,
                "d2li": d2li,
                "n_known_facts": int(known_mask.sum()),
                "fact_tok_meta": tok_meta,
                "neut_bos_audit": bos_audit,
                "passages_sha256": pass_sha,
                "factual_corpus_sha256": fmeta["factual_corpus_sha256"],
                "elapsed_sec": round(time.time() - tm0, 2),
            }
            np.savez(
                cache_p,
                known_mask=known_mask,
                subj_pos=subj_pos,
                fact_keys=fact_keys,
                neut_tok4=neut_tok4,
                meta_json=np.array(json.dumps(meta)),
            )
            _sync_file(cache_p, sync_dir)
            print(f"  [T3_CACHE:{mk}] SAVED & SYNCED ({time.time()-tm0:.1f}s)", flush=True)
        finally:
            model = tok = layers = None
            gc.collect()
            torch.cuda.empty_cache()
            if args.clear_cache:
                _clear_hf_cache_repo(repo_id)


def build_whole_relation_splits(records: list[dict[str, Any]], shared_known_all5: np.ndarray) -> dict[str, Any]:
    """Deterministically split the 26 MIT relations into 18 train / 4 val / 4 held-out test relations
    stratified by shared-known count so val & test relations have rich factual swap coverage."""
    rel_known_counts = defaultdict(int)
    for i, r in enumerate(records):
        if shared_known_all5[i]:
            rel_known_counts[r["relation"]] += 1
    rels_sorted = sorted(rel_known_counts.keys(), key=lambda x: (-rel_known_counts[x], x))
    # Pick every 6th relation from top-24 (indices 2, 8, 14, 20 -> test; 4, 10, 16, 22 -> val; rest -> train)
    test_rels = sorted([rels_sorted[i] for i in (2, 8, 14, 20) if i < len(rels_sorted)])
    val_rels = sorted([rels_sorted[i] for i in (4, 10, 16, 22) if i < len(rels_sorted)])
    train_rels = sorted([r for r in rels_sorted if r not in test_rels and r not in val_rels])
    assert set(train_rels).isdisjoint(val_rels) and set(train_rels).isdisjoint(test_rels) and set(val_rels).isdisjoint(test_rels)
    return {
        "train_relations": train_rels,
        "val_relations": val_rels,
        "test_relations": test_rels,
        "shared_known_counts_by_relation": {r: int(rel_known_counts[r]) for r in rels_sorted},
    }


def make_swap_pairs(
    records: list[dict[str, Any]], allowed_idxs: list[int], max_pairs: int, seed: int
) -> list[tuple[int, int]]:
    """Build counterfactual `(A, B)` pairs within the same relation where `obj_norm(A) != obj_norm(B)`."""
    by_rel = defaultdict(list)
    for idx in allowed_idxs:
        by_rel[records[idx]["relation"]].append(idx)
    rng = np.random.default_rng(seed)
    cands = []
    for rel in sorted(by_rel.keys()):
        pool = list(by_rel[rel])
        if len(pool) < 2:
            continue
        rng.shuffle(pool)
        # Pair each item with a cyclic partner having a distinct normalized object
        for i, a in enumerate(pool):
            for off in range(1, len(pool)):
                b = pool[(i + off) % len(pool)]
                if records[a]["obj_norm"] != records[b]["obj_norm"]:
                    cands.append((a, b))
                    break
    rng.shuffle(cands)
    return cands[:max_pairs]


def stage23_fit_and_eval_causal(args: argparse.Namespace) -> None:
    import torch
    import extract_partb_108_109_110_111_113b_cuda as PB

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")

    records, fmeta = load_mit_factual_relations(args.relations_dir)
    _, pass_sha = load_neutral_passages(args.passages_jsonl)
    out_dir: Path = args.out_dir
    sync_dir: Path | None = args.sync_dir
    hf_token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")

    # Load all 5 compact cached NPZ files into host RAM (~4.5 GB total)
    caches = {}
    metas = {}
    for mk in ALL_5_MODELS:
        cp = out_dir / f"t3_cache_{mk}.npz"
        if not cp.exists() and sync_dir is not None and (sync_dir / cp.name).exists():
            shutil.copyfile(sync_dir / cp.name, cp)
        z = np.load(cp, allow_pickle=True)
        caches[mk] = {
            "known_mask": z["known_mask"].astype(bool),
            "subj_pos": z["subj_pos"].astype(np.int32),
            "fact_keys": z["fact_keys"],
            "neut_tok4": z["neut_tok4"],
        }
        metas[mk] = json.loads(str(z["meta_json"]))

    shared_all5 = np.ones(len(records), dtype=bool)
    for mk in ALL_5_MODELS:
        shared_all5 &= caches[mk]["known_mask"] & (caches[mk]["subj_pos"] >= 1)
    rel_splits = build_whole_relation_splits(records, shared_all5)
    print(
        f"[T3_SPLITS] shared_all5={int(shared_all5.sum())} | "
        f"train_rels={len(rel_splits['train_relations'])} val_rels={len(rel_splits['val_relations'])} "
        f"test_rels={len(rel_splits['test_relations'])}",
        flush=True,
    )

    # Pre-fit neutral tok4 PCA-k on split A (600 hub passages) + split B (400 onboarding passages)
    # Index 0..599 = hub_build (2400 tok4 rows); Index 600..999 = onboard (1600 tok4 rows)
    def _get_neut_split(mk: str, di: int, part: str) -> np.ndarray:
        arr = caches[mk]["neut_tok4"]
        if part == "hub":
            return arr[:N_NEUT_HUB, :, di, :].astype(np.float64).reshape(-1, metas[mk]["d_model"])
        return arr[N_NEUT_HUB:, :, di, :].astype(np.float64).reshape(-1, metas[mk]["d_model"])

    # Pre-register the 3 causal pair evaluations grouped by recipient (ONLY 2 recipient GPU loads!)
    pair_specs = [
        {
            "pair_id": "gemma4_31b_base__to__qwen25_32b_base",
            "donor": "gemma4_31b_base",
            "recip": "qwen25_32b_base",
            "core4_in_core": ("gemma4_31b_base", "qwen25_32b_base", "llama31_8b_base", "olmo3_7b_base"),
            "core4_heldout_donor": ("qwen25_32b_base", "llama31_8b_base", "mistral7b_base", "olmo3_7b_base"),
            "core4_heldout_recip": ("gemma4_31b_base", "llama31_8b_base", "mistral7b_base", "olmo3_7b_base"),
        },
        {
            "pair_id": "mistral7b_base__to__qwen25_32b_base",
            "donor": "mistral7b_base",
            "recip": "qwen25_32b_base",
            "core4_in_core": None,
            "core4_heldout_donor": ("gemma4_31b_base", "qwen25_32b_base", "llama31_8b_base", "olmo3_7b_base"),
            "core4_heldout_recip": None,
        },
        {
            "pair_id": "gemma4_31b_base__to__mistral7b_base",
            "donor": "gemma4_31b_base",
            "recip": "mistral7b_base",
            "core4_in_core": None,
            "core4_heldout_donor": None,
            "core4_heldout_recip": ("gemma4_31b_base", "qwen25_32b_base", "llama31_8b_base", "olmo3_7b_base"),
        },
    ]

    report: dict[str, Any] = {
        "status": "EXPLORATORY_HUB_T3_FACT_KEY_HUB_IN_PROGRESS",
        "authority_ref": "Author's Reply (2026-12-04 ~15:50 PT) Section D (T3) & Section F",
        "zero_fact_text_stored": True,
        "script_sha256": sha256_file(Path(__file__).resolve()),
        "gpu_name": torch.cuda.get_device_name(0),
        "torch_version": torch.__version__,
        "tf32_matmul": False,
        "tf32_cudnn": False,
        "passages_sha256": pass_sha,
        "factual_meta": fmeta,
        "models_meta": metas,
        "whole_relation_splits": rel_splits,
        "locked_t3_bars": {
            "item71_native_bar": "transfer_rate >= 0.50 * self_swap_rate",
            "item71_controls_bar": "max(random_rotation, shuffled_pairs_rotation, recipient_mean_key) <= 0.10",
            "hub_loss_bar": "hub_rate / direct_rate >= 0.80 (hub loss <= 20% relative to direct map)",
        },
        "pairs": {},
    }

    by_recip: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for ps in pair_specs:
        by_recip[ps["recip"]].append(ps)

    out_json = out_dir / "exploratory_hub_t3_fact_key_hub_report.json"
    t0_eval = time.time()

    for recip, p_list in by_recip.items():
        repo_id = MODEL_SPECS[recip]["hf_id"]
        bs = int(MODEL_SPECS[recip]["batch_size"])
        print(f"\n=== [T3_CAUSAL:{recip}] Loading recipient {repo_id} (bf16, TF32 OFF) ===", flush=True)
        model = tok = layers = None
        try:
            model, tok, layers, n_layers, d_recip, _ = _load_one_model_bf16(PB, repo_id, hf_token)
            ids_list, subj_pos, _ = _tokenize_facts_with_bos(records, tok)
            d2li_r = {d: PB._depth_to_layer_idx(n_layers, d) for d in DEPTHS_8}

            for ps in p_list:
                pid = ps["pair_id"]
                donor = ps["donor"]
                shared_pair = (
                    caches[donor]["known_mask"] & caches[recip]["known_mask"]
                    & (caches[donor]["subj_pos"] >= 1) & (caches[recip]["subj_pos"] >= 1)
                )
                tr_rel_set = set(rel_splits["train_relations"])
                va_rel_set = set(rel_splits["val_relations"])
                te_rel_set = set(rel_splits["test_relations"])

                tr_idxs = [i for i in range(len(records)) if shared_pair[i] and records[i]["relation"] in tr_rel_set]
                va_idxs = [i for i in range(len(records)) if shared_pair[i] and records[i]["relation"] in va_rel_set]
                te_idxs = [i for i in range(len(records)) if shared_pair[i] and records[i]["relation"] in te_rel_set]
                rng_tr = np.random.default_rng(det_seed(f"tr_{pid}"))
                if len(tr_idxs) > MAX_TRAIN_FACTS:
                    tr_idxs = sorted(rng_tr.choice(tr_idxs, size=MAX_TRAIN_FACTS, replace=False).tolist())

                val_swaps = make_swap_pairs(records, va_idxs, MAX_VAL_SWAPS, det_seed(f"val_{pid}"))
                test_swaps = make_swap_pairs(records, te_idxs, MAX_EVAL_SWAPS, det_seed(f"test_{pid}"))
                print(
                    f"\n--- [T3:{pid}] shared_known={int(shared_pair.sum())} | "
                    f"train_facts={len(tr_idxs)} val_swaps={len(val_swaps)} test_swaps={len(test_swaps)} ---",
                    flush=True,
                )

                # Step 1: Select best matched depth d* STRICTLY on the 4 VALIDATION relations
                # using self_swap & pairwise_neutral_k512 on val_swaps!
                val_depth_scan = {}
                best_di = 4  # default d50
                best_val_rate = -1.0
                for di, d in enumerate(DEPTHS_8):
                    li_r = d2li_r[d]
                    # Self-swap on val
                    X_r_val_a = caches[recip]["fact_keys"][[p[0] for p in val_swaps], di, :].astype(np.float64)
                    h_self = _eval_swap_pairs_batched(model, layers, tok, ids_list, subj_pos, records, val_swaps, li_r, X_r_val_a, bs)
                    # Pairwise-neutral k=512 on val
                    Xn_d = _get_neut_split(donor, di, "hub")
                    Xn_r = _get_neut_split(recip, di, "hub")
                    m_pn = fit_direct_native_procrustes(Xn_d, Xn_r, rank_k=512)
                    X_d_val_a = caches[donor]["fact_keys"][[p[0] for p in val_swaps], di, :].astype(np.float64)
                    K_pn_val = apply_direct_map(X_d_val_a, m_pn)
                    h_pn = _eval_swap_pairs_batched(model, layers, tok, ids_list, subj_pos, records, val_swaps, li_r, K_pn_val, bs)
                    # Pairwise-facts full on val
                    Xf_d_tr = caches[donor]["fact_keys"][tr_idxs, di, :].astype(np.float64)
                    Xf_r_tr = caches[recip]["fact_keys"][tr_idxs, di, :].astype(np.float64)
                    m_pf = fit_direct_native_procrustes(Xf_d_tr, Xf_r_tr, rank_k=None)
                    h_pf = _eval_swap_pairs_batched(model, layers, tok, ids_list, subj_pos, records, val_swaps, li_r, apply_direct_map(X_d_val_a, m_pf), bs)

                    val_depth_scan[f"d{d}"] = {
                        "layer_idx": int(li_r),
                        "val_self_swap": round(float(h_self.mean()), 5),
                        "val_pairwise_facts_full": round(float(h_pf.mean()), 5),
                        "val_pairwise_neutral_k512": round(float(h_pn.mean()), 5),
                    }
                    # Select depth maximizing pairwise_neutral_k512 (tie-break: pairwise_facts_full, self_swap)
                    score_tuple = (float(h_pn.mean()), float(h_pf.mean()), float(h_self.mean()))
                    if score_tuple > (best_val_rate, -1.0, -1.0):
                        best_val_rate = float(h_pn.mean())
                        best_di = di
                    print(
                        f"  [T3_VAL:{pid}:d{d:2d}] self={h_self.mean():.3f} pf_full={h_pf.mean():.3f} pn_k512={h_pn.mean():.3f}",
                        flush=True,
                    )

                d_star = DEPTHS_8[best_di]
                li_star = d2li_r[d_star]
                print(f"  [T3_SELECTED:{pid}] d*={d_star}% (L{li_star}) via 4 validation relations", flush=True)

                # Step 2: Evaluate ALL pre-registered arms & controls on the 4 HELD-OUT TEST relations at d*!
                a_test_idxs = [p[0] for p in test_swaps]
                X_d_te = caches[donor]["fact_keys"][a_test_idxs, best_di, :].astype(np.float64)
                X_r_te = caches[recip]["fact_keys"][a_test_idxs, best_di, :].astype(np.float64)
                Xf_d_tr = caches[donor]["fact_keys"][tr_idxs, best_di, :].astype(np.float64)
                Xf_r_tr = caches[recip]["fact_keys"][tr_idxs, best_di, :].astype(np.float64)

                # Self-swap ceiling & recipient_mean_key negative control
                hits_map: dict[str, np.ndarray] = {}
                hits_map["self_swap"] = _eval_swap_pairs_batched(model, layers, tok, ids_list, subj_pos, records, test_swaps, li_star, X_r_te, bs)
                mean_key = np.repeat(Xf_r_tr.mean(axis=0, keepdims=True), len(test_swaps), axis=0)
                hits_map["recipient_mean_key"] = _eval_swap_pairs_batched(model, layers, tok, ids_list, subj_pos, records, test_swaps, li_star, mean_key, bs)

                # Full-rank pairwise_facts oracle reference
                m_pf_full = fit_direct_native_procrustes(Xf_d_tr, Xf_r_tr, rank_k=None)
                hits_map["pairwise_facts_full"] = _eval_swap_pairs_batched(
                    model, layers, tok, ids_list, subj_pos, records, test_swaps, li_star, apply_direct_map(X_d_te, m_pf_full), bs
                )

                # Rank-matched evaluation at k = 256 and k = 512!
                by_k_out: dict[str, Any] = {}
                for k in WIDTHS_K:
                    # Fit neutral PCA-k strictly on the 600 hub passages for all 5 models
                    pca_hub = {}
                    Z_hub_all = {}
                    for mk in ALL_5_MODELS:
                        Xh = _get_neut_split(mk, best_di, "hub")
                        mu, V, rms, Z = fit_pca(Xh, k)
                        pca_hub[mk] = (mu, V, rms)
                        Z_hub_all[mk] = Z

                    # 1. pairwise_facts at rank k (train facts only)
                    m_pf_k = fit_direct_native_procrustes(Xf_d_tr, Xf_r_tr, rank_k=k)
                    h_pf_k = _eval_swap_pairs_batched(model, layers, tok, ids_list, subj_pos, records, test_swaps, li_star, apply_direct_map(X_d_te, m_pf_k), bs)
                    hits_map[f"pairwise_facts_k{k}"] = h_pf_k

                    # 2. pairwise_neutral at rank k (600 hub neutral passages only)
                    proc_dn = fit_procrustes(Z_hub_all[donor], Z_hub_all[recip])
                    K_pn_k = unproject_pca(apply_procrustes(apply_pca(X_d_te, *pca_hub[donor]), proc_dn), *pca_hub[recip])
                    h_pn_k = _eval_swap_pairs_batched(model, layers, tok, ids_list, subj_pos, records, test_swaps, li_star, K_pn_k, bs)
                    hits_map[f"pairwise_neutral_k{k}"] = h_pn_k

                    # Negative controls at rank k: random_rotation & shuffled_pairs_rotation
                    rng_c = np.random.default_rng(det_seed(f"ctrl_{pid}_k{k}"))
                    Q_rand, _ = np.linalg.qr(rng_c.standard_normal((k, k)))
                    ma_d, mb_r, _, s_dn = proc_dn
                    K_rand = unproject_pca(apply_procrustes(apply_pca(X_d_te, *pca_hub[donor]), (ma_d, mb_r, Q_rand, s_dn)), *pca_hub[recip])
                    h_rand_k = _eval_swap_pairs_batched(model, layers, tok, ids_list, subj_pos, records, test_swaps, li_star, K_rand, bs)
                    hits_map[f"random_rotation_k{k}"] = h_rand_k

                    sh_perm = rng_c.permutation(len(Z_hub_all[donor]))
                    proc_shuf = fit_procrustes(Z_hub_all[donor][sh_perm], Z_hub_all[recip])
                    K_shuf = unproject_pca(apply_procrustes(apply_pca(X_d_te, *pca_hub[donor]), proc_shuf), *pca_hub[recip])
                    h_shuf_k = _eval_swap_pairs_batched(model, layers, tok, ids_list, subj_pos, records, test_swaps, li_star, K_shuf, bs)
                    hits_map[f"shuffled_pairs_rotation_k{k}"] = h_shuf_k

                    # Helper to build frozen 4-family hub on 600 hub passages and onboard a held-out 5th model on 400 disjoint passages!
                    def _eval_hub_arm(core4: tuple[str, ...], heldout_mk: str | None) -> np.ndarray:
                        C_hub, hmaps = fit_gpa_hub({m: Z_hub_all[m] for m in core4})
                        # If a model is held out, project core4's 400 disjoint onboarding passages into frozen C_hub
                        # and fit ONLY the held-out joiner's PCA + Procrustes map on those 400 disjoint passages!
                        pca_use = dict(pca_hub)
                        map_use = dict(hmaps)
                        if heldout_mk is not None:
                            C_onb = np.mean([
                                apply_procrustes(apply_pca(_get_neut_split(m, best_di, "onboard"), *pca_hub[m]), hmaps[m])
                                for m in core4
                            ], axis=0)
                            X_ho_onb = _get_neut_split(heldout_mk, best_di, "onboard")
                            mu_ho, V_ho, rms_ho, Z_ho_onb = fit_pca(X_ho_onb, k)
                            pca_use[heldout_mk] = (mu_ho, V_ho, rms_ho)
                            map_use[heldout_mk] = fit_procrustes(Z_ho_onb, C_onb)
                        K_hub = map_states_via_hub(X_d_te, pca_use[donor], pca_use[recip], map_use[donor], map_use[recip])
                        return _eval_swap_pairs_batched(model, layers, tok, ids_list, subj_pos, records, test_swaps, li_star, K_hub, bs)

                    k_arms: dict[str, Any] = {}
                    arm_hits_for_k: dict[str, np.ndarray] = {
                        "self_swap": hits_map["self_swap"],
                        "pairwise_facts": h_pf_k,
                        "pairwise_neutral": h_pn_k,
                        "random_rotation": h_rand_k,
                        "shuffled_pairs_rotation": h_shuf_k,
                        "recipient_mean_key": hits_map["recipient_mean_key"],
                    }
                    if ps["core4_in_core"] is not None:
                        h_ic = _eval_hub_arm(ps["core4_in_core"], None)
                        hits_map[f"hub_in_core_k{k}"] = h_ic
                        arm_hits_for_k["hub_in_core"] = h_ic
                    if ps["core4_heldout_donor"] is not None:
                        h_hd = _eval_hub_arm(ps["core4_heldout_donor"], donor)
                        hits_map[f"hub_heldout_donor_k{k}"] = h_hd
                        arm_hits_for_k["hub_heldout_donor"] = h_hd
                    if ps["core4_heldout_recip"] is not None:
                        h_hr = _eval_hub_arm(ps["core4_heldout_recip"], recip)
                        hits_map[f"hub_heldout_recipient_k{k}"] = h_hr
                        arm_hits_for_k["hub_heldout_recipient"] = h_hr

                    max_ctrl = max(
                        float(h_rand_k.mean()),
                        float(h_shuf_k.mean()),
                        float(hits_map["recipient_mean_key"].mean()),
                    )
                    ctrls_pass = bool(max_ctrl <= 0.10)
                    for aname, hvec in arm_hits_for_k.items():
                        rc = boot_rate_ci(hvec, det_seed(f"{pid}_{k}_{aname}"))
                        entry: dict[str, Any] = dict(rc)
                        if aname not in ("self_swap", "random_rotation", "shuffled_pairs_rotation", "recipient_mean_key"):
                            r_self = boot_ratio_ci(hvec, hits_map["self_swap"], det_seed(f"rs_{pid}_{k}_{aname}"))
                            entry["ratio_vs_self_swap"] = r_self
                            entry["passes_item71_bars"] = bool(
                                r_self["ratio"] is not None and r_self["ratio"] >= 0.50 and ctrls_pass
                            )
                        if aname.startswith("hub_"):
                            r_pn = boot_ratio_ci(hvec, h_pn_k, det_seed(f"rpn_{pid}_{k}_{aname}"))
                            r_pf = boot_ratio_ci(hvec, h_pf_k, det_seed(f"rpf_{pid}_{k}_{aname}"))
                            entry["retention_vs_pairwise_neutral"] = r_pn
                            entry["retention_vs_pairwise_facts"] = r_pf
                            entry["passes_hub_loss_le_20pct_vs_neutral"] = bool(
                                r_pn["ratio"] is not None and r_pn["ratio"] >= 0.80
                            )
                            entry["passes_hub_loss_le_20pct_vs_facts"] = bool(
                                r_pf["ratio"] is not None and r_pf["ratio"] >= 0.80
                            )
                        k_arms[aname] = entry
                    by_k_out[f"k{k}"] = {"controls_max_rate": round(max_ctrl, 5), "controls_pass_le_010": ctrls_pass, "arms": k_arms}
                    hub_summary = " ".join(
                        f"{a}={k_arms[a]['rate']:.3f}(ret_n={k_arms[a]['retention_vs_pairwise_neutral']['ratio']})"
                        for a in ("hub_in_core", "hub_heldout_donor", "hub_heldout_recipient") if a in k_arms
                    )
                    print(
                        f"  [T3_TEST:{pid}:d{d_star}:k{k}] self={k_arms['self_swap']['rate']:.3f} "
                        f"pf={k_arms['pairwise_facts']['rate']:.3f} pn={k_arms['pairwise_neutral']['rate']:.3f} | "
                        f"{hub_summary} | maxCtrl={max_ctrl:.3f}",
                        flush=True,
                    )

                cache_p = out_dir / f"t3_{pid}_per_item_hits.npz"
                np.savez_compressed(cache_p, **hits_map)
                _sync_file(cache_p, sync_dir)

                report["pairs"][pid] = {
                    "donor": donor,
                    "recip": recip,
                    "n_shared_known": int(shared_pair.sum()),
                    "n_train_facts": int(len(tr_idxs)),
                    "n_val_swaps": int(len(val_swaps)),
                    "n_test_swaps": int(len(test_swaps)),
                    "val_depth_scan": val_depth_scan,
                    "selected_d_star_pct": int(d_star),
                    "selected_recip_layer_idx": int(li_star),
                    "self_swap_test": boot_rate_ci(hits_map["self_swap"], det_seed(f"ss_{pid}")),
                    "pairwise_facts_full_test": boot_rate_ci(hits_map["pairwise_facts_full"], det_seed(f"pff_{pid}")),
                    "by_k": by_k_out,
                }
                report["eval_elapsed_sec"] = round(time.time() - t0_eval, 2)
                out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
                _sync_file(out_json, sync_dir)
        finally:
            model = tok = layers = None
            gc.collect()
            torch.cuda.empty_cache()
            if args.clear_cache:
                _clear_hf_cache_repo(repo_id)

    report["status"] = "EXPLORATORY_HUB_T3_FACT_KEY_HUB_COMPLETE"
    report["eval_elapsed_sec"] = round(time.time() - t0_eval, 2)
    out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    _sync_file(out_json, sync_dir)
    flag_p = out_dir / "HUB_T3_COMPLETE.flag"
    flag_p.write_text("OK\n", encoding="utf-8")
    _sync_file(flag_p, sync_dir)
    print(f"\n[T3_DONE] eval_elapsed_sec={report['eval_elapsed_sec']}", flush=True)


def run_self_test(args: argparse.Namespace) -> None:
    print("=== Running T3 --mode self_test (CPU only) ===")
    rng = np.random.default_rng(SEED_T3)
    # 1. Verify exact state mapping through frozen 4-family hub + disjoint 5th-family onboarding!
    n_hub, n_onb, n_te, d, k = 300, 200, 100, 48, 24
    Z_all = rng.standard_normal((n_hub + n_onb + n_te, k))
    Xs = {}
    for mk in ALL_5_MODELS:
        Q, _ = np.linalg.qr(rng.standard_normal((d, d)))
        Xs[mk] = Z_all @ Q[:, :k].T + rng.standard_normal((len(Z_all), d)) * 0.01
    core4 = ALL_5_MODELS[:4]
    ho = ALL_5_MODELS[4]
    pcas = {}
    Z_h = {}
    for m in core4:
        mu, V, rms, Z = fit_pca(Xs[m][:n_hub], k)
        pcas[m] = (mu, V, rms)
        Z_h[m] = Z
    _, hmaps = fit_gpa_hub(Z_h)
    # Onboard held-out 5th family strictly on disjoint n_onb rows!
    C_onb = np.mean([apply_procrustes(apply_pca(Xs[m][n_hub : n_hub + n_onb], *pcas[m]), hmaps[m]) for m in core4], axis=0)
    mu_ho, V_ho, rms_ho, Z_ho_onb = fit_pca(Xs[ho][n_hub : n_hub + n_onb], k)
    pcas[ho] = (mu_ho, V_ho, rms_ho)
    hmaps[ho] = fit_procrustes(Z_ho_onb, C_onb)
    # Map held-out donor `ho` -> core recipient `core4[1]` on unseen test rows!
    X_hat = map_states_via_hub(Xs[ho][n_hub + n_onb :], pcas[ho], pcas[core4[1]], hmaps[ho], hmaps[core4[1]])
    X_true = Xs[core4[1]][n_hub + n_onb :]
    rel_err = float(np.linalg.norm(X_true - X_hat) / np.linalg.norm(X_true))
    assert rel_err < 0.05, f"Held-out hub state mapping rel_err too high: {rel_err}"

    # 2. Verify strict greedy match helper
    assert greedy_matches(" Paris, France", "Paris")
    assert not greedy_matches("Parisian", "Paris")
    assert greedy_matches('"Tokyo".', "tokyo")
    print(f"  [PASS] Frozen 4-fam hub + disjoint 5th-fam onboarding state recovery verified (rel_err={rel_err:.4f})")
    if (args.relations_dir / "factual").exists():
        recs, fm = load_mit_factual_relations(args.relations_dir)
        sp = build_whole_relation_splits(recs, np.ones(len(recs), dtype=bool))
        assert len(recs) > 5000 and len(sp["test_relations"]) == 4 and len(sp["val_relations"]) == 4
        sw = make_swap_pairs(recs, [i for i, r in enumerate(recs) if r["relation"] in set(sp["test_relations"])], 400, 1)
        assert len(sw) >= 200
        print(f"  [PASS] Real MIT factual loader verified (n={len(recs)}, rels={fm['factual_files_count']}, test_swaps={len(sw)})")
    print("SELF_TEST_ALL_PASSED_OK")


def main() -> None:
    ap = argparse.ArgumentParser(description="Universal Edit Hub T3: Fact-Key Hub Test (Item 71 Setup, Base bf16)")
    ap.add_argument("--mode", required=True, choices=("self_test", "extract", "eval", "all"))
    ap.add_argument("--models", type=str, default=",".join(ALL_5_MODELS))
    ap.add_argument("--relations-dir", type=Path, default=Path("/tmp/relations_data"))
    ap.add_argument("--passages-jsonl", type=Path, default=Path("/tmp/passages.jsonl"))
    ap.add_argument("--out-dir", type=Path, default=Path("/tmp/hub_t3_out"))
    ap.add_argument("--sync-dir", type=Path, default=None)
    ap.add_argument("--clear-cache", action="store_true")
    args = ap.parse_args()
    if args.mode == "self_test":
        run_self_test(args)
    elif args.mode == "extract":
        stage1_extract_caches(args)
    elif args.mode == "eval":
        stage23_fit_and_eval_causal(args)
    else:
        stage1_extract_caches(args)
        stage23_fit_and_eval_causal(args)


if __name__ == "__main__":
    main()
