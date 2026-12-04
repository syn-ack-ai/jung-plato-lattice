#!/usr/bin/env python3
"""
Pre-Committed Exploratory Two-Family bf16 Pillar 3 Arm (`true_consensus_2fam_bf16` vs. `llama_only_bf16`)
(Author's Reply 2026-12-04 ~06:50 PT, Item 2; Deviation 5).

STATUS: EXPLORATORY_TRAINING_APPROVED (PRE-COMMITTED STRICTLY BEFORE RUNNING).
Runs strictly on `dreamer` RTX 4090 (ZERO Mac Studio, ZERO G4/Colab).
Zero edits to frozen `run_scaleup_pillar3_cuda.py` or `score_scaleup_vault.py`, and zero
overwrites of registered `scaleup_*.json` or `targets_scaleup_48k_base_gpa_and_llama.npz`.

Extraction (`--mode extract`):
  - Two clean base teachers strictly in `bf16` from local Hugging Face cache (`local_files_only=True`):
      1. `llama31_8b_bf16`: `meta-llama/Llama-3.1-8B`   (pinned local snapshot `d04e592bb4f6aa9cfee91e2e20afa771667e1d4b`)
      2. `mistral7b_bf16`:  `mistralai/Mistral-7B-v0.3` (pinned local snapshot `caa1feb0e54d415e2df31207e5f4e273e33509b1`)
  - Hard base-teacher allow-list & observed HF snapshot check; refuses any instruct/chat repo or snapshot mismatch.
  - Exact same corpus (`scaleup_train_48000.jsonl`, `fresh_code_val_500.jsonl`, `fresh_code_vault_1000.jsonl`,
    verified via `scaleup_split_hashes.json`), exact same AST checkpoint boundary logic (`allow_merge_tie=True`),
    exact same 30/50/70% depths (`{30: 9, 50: 16, 70: 22}` on 32 layers), exact same float64 Gram-matrix PCA
    (`d_out = 256`), and exact same 10-iteration Generalized Procrustes Analysis (`GPA_2F`) as registered Pillar 3.
  - Automatic parity checks before full extraction:
      (a) `model.model` vs. full `model` parity on row 0 (`max_abs_diff < 1e-4`),
      (b) right-padded batched (`bs=16`) vs. `bs=1` parity on first 8 valid rows (`min_cos >= 0.999`, else fallback to `bs=1`).
  - Packs `targets_scaleup_48k_bf16_2fam_and_llama.npz` and provenance `extract_timing_cuda_bf16_2fam.json`.

Training (`--mode train`):
  - Trains BOTH `true_consensus_2fam_bf16` (2-family bf16 GPA of Llama + Mistral) and `llama_only_bf16`
    from the new bf16 target pack using frozen `P3.train_single_run` verbatim (exact same per-direction
    z-scoring at line 347, FreshTinyLM 30.53M student, AdamW schedule, and FP32 vault/code399/WT2 evaluators).
  - Registered `lr = 0.0015`, `S in {5000, 10000}`, `5` paired seeds `101..105` (20 runs total).
  - Writes strictly to `exploratory_bf16_{arm}_S{S}_s{sd}.json`.

Locked Reading (`--mode readout`; referee's, author can strike):
  - Verdict = `"a second family adds to a single teacher"` ONLY IF at `S = 10,000` (`best_val_ckpt`):
      1. `true_consensus_2fam_bf16 - llama_only_bf16 <= -0.02` nats on `fresh_code_vault_1000`, AND
      2. 5-seed paired 95% `t`-CI strictly below `0` (`seed_ci95[1] < 0`) on `fresh_code_vault_1000`, AND
      3. Replicated in sign (`diff_mean < 0`) on cross-source `code_eval_399`.
  - Reports registered 4-bit-MLX `true_consensus_3fam` and `llama_only_teacher` alongside explicitly
    marked as context only (they differ in target precision).
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
from pathlib import Path
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import score_scaleup_vault as sv

DEPTHS = (30, 50, 70)
DEPTH_FRACS = {30: 0.30, 50: 0.50, 70: 0.70}
TARGET_LR = 0.0015
TARGET_STEPS = [5000, 10000]
SEEDS = [101, 102, 103, 104, 105]
LOCKED_MARGIN_NATS = -0.02

ALLOWED_BF16_BASE_TEACHERS = {
    "meta-llama/Llama-3.1-8B": "d04e592bb4f6aa9cfee91e2e20afa771667e1d4b",
    "mistralai/Mistral-7B-v0.3": "caa1feb0e54d415e2df31207e5f4e273e33509b1",
}

TEACHERS = [
    ("llama31_8b_bf16", "meta-llama/Llama-3.1-8B", "d04e592bb4f6aa9cfee91e2e20afa771667e1d4b", 16),
    ("mistral7b_bf16", "mistralai/Mistral-7B-v0.3", "caa1feb0e54d415e2df31207e5f4e273e33509b1", 16),
]

PACK_FILENAME = "targets_scaleup_48k_bf16_2fam_and_llama.npz"
TIMING_FILENAME = "extract_timing_cuda_bf16_2fam.json"
CACHE_DIRNAME = "cache_bf16_2fam"

CONTEXT_LOG_NOTE = (
    "On the other setup, 4-bit (and 8-bit) MLX Gemma 31B carried no running-value state at mid depth "
    "and halved the quiet-band reasoning signal in a three-teacher consensus; the bf16 31B (R1c) "
    "carried it from ~50%. This arm tests whether the consensus beats a single teacher once every "
    "teacher is clean."
)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _atomic_savez(path: Path, **arrays: Any) -> None:
    tmp = path.with_suffix(".tmp.npz")
    np.savez(tmp, **arrays)
    os.replace(tmp, path)


def _assert_allowed_bf16_base_teacher(model_id: str, revision: str) -> None:
    low = model_id.lower()
    if "instruct" in low or "-it" in low or "chat" in low:
        raise ValueError(f"BASE-TEACHER VIOLATION: instruct/chat model refused: {model_id!r}")
    if model_id not in ALLOWED_BF16_BASE_TEACHERS:
        raise ValueError(f"ALLOW-LIST VIOLATION: repo not in bf16 base allow-list: {model_id!r}")
    pinned = ALLOWED_BF16_BASE_TEACHERS[model_id]
    if revision != pinned:
        raise ValueError(f"ALLOW-LIST VIOLATION: {model_id} requires pinned revision {pinned}, got {revision!r}")


def _verify_observed_hf_cache_snapshot(model_id: str, pinned_revision: str, hf_hub_cache: Optional[Path] = None) -> Dict[str, Any]:
    _assert_allowed_bf16_base_teacher(model_id, pinned_revision)
    if hf_hub_cache is None:
        hf_home = Path(os.environ.get("HF_HOME", str(Path.home() / ".cache" / "huggingface")))
        hf_hub_cache = Path(os.environ.get("HUGGINGFACE_HUB_CACHE", str(hf_home / "hub")))
    repo_dir = hf_hub_cache / f"models--{model_id.replace('/', '--')}"
    snap_dir = repo_dir / "snapshots"
    if not snap_dir.is_dir():
        raise FileNotFoundError(f"Local HF cache missing snapshots dir for {model_id}: {snap_dir}")
    observed_snaps = sorted([p.name for p in snap_dir.iterdir() if p.is_dir()])
    refs_main_p = repo_dir / "refs" / "main"
    refs_main = refs_main_p.read_text(encoding="utf-8").strip() if refs_main_p.exists() else None
    if pinned_revision not in observed_snaps:
        raise AssertionError(
            f"OBSERVED HF SNAPSHOT MISMATCH for {model_id}: pinned={pinned_revision} not in {observed_snaps}"
        )
    if len(observed_snaps) != 1:
        raise AssertionError(
            f"AMBIGUOUS LOCAL HF SNAPSHOTS for {model_id}: expected [{pinned_revision}], found {observed_snaps}"
        )
    if refs_main is not None and refs_main != pinned_revision:
        raise AssertionError(
            f"HF CACHE refs/main MISMATCH for {model_id}: refs/main={refs_main} != pinned={pinned_revision}"
        )
    return {
        "model_id": model_id,
        "observed_snapshot_sha": observed_snaps[0],
        "observed_refs_main_sha": refs_main,
        "pinned_revision": pinned_revision,
        "verified_equal_to_pinned": True,
        "precision": "bf16",
    }


# ---------------------------------------------------------------------------
# Exact Boundary Indexing, Float64 Gram PCA, and 10-Iter GPA (Verbatim Math)
# ---------------------------------------------------------------------------

def _text_ids_hf(tok: Any, text: str) -> List[int]:
    ids = tok.encode(text, add_special_tokens=False)
    if getattr(tok, "_starts_bos", None) is None:
        b = tok.bos_token
        try:
            tmpl = tok.apply_chat_template([{"role": "user", "content": "x"}], tokenize=False, add_generation_prompt=True)
            tok._starts_bos = bool(b) and tmpl.startswith(b)
        except Exception:
            tok._starts_bos = bool(b)
    if tok._starts_bos and (not ids or ids[0] != tok.bos_token_id):
        return [int(tok.bos_token_id)] + [int(x) for x in ids]
    return [int(x) for x in ids]


def boundary_token_indices(encode_fn, segs: Sequence[str], allow_merge_tie: bool = True) -> Tuple[List[int], List[int]]:
    full_text = "".join(segs)
    full_ids = encode_fn(full_text)
    if len(full_ids) < 2:
        return full_ids, []
    pts: List[int] = []
    acc = ""
    for j, s in enumerate(segs):
        acc += s
        if j == len(segs) - 1:
            idx = len(full_ids) - 1
        else:
            p_ids = encode_fn(acc.rstrip())
            idx = max(1, min(len(full_ids) - 1, len(p_ids) - 1))
        if not pts or idx > pts[-1]:
            pts.append(idx)
        elif allow_merge_tie:
            pts.append(min(len(full_ids) - 1, pts[-1]))
        else:
            return full_ids, []
    return full_ids, pts


def exact_gram_pca_256(X_in: np.ndarray, d_out: int = 256, chunk: int = 16384) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact PCA via chunked float64 Gram matrix (identical to extract_scaleup_teachers_mlx.py)."""
    N, D = X_in.shape
    d_eff = min(d_out, D)
    mu = np.zeros(D, dtype=np.float64)
    for i in range(0, N, chunk):
        mu += X_in[i : i + chunk].astype(np.float64).sum(axis=0)
    mu /= float(N)

    G = np.zeros((D, D), dtype=np.float64)
    for i in range(0, N, chunk):
        xc = X_in[i : i + chunk].astype(np.float64) - mu
        G += xc.T @ xc
    G /= float(N)

    evals, evecs = np.linalg.eigh(G)
    order = np.argsort(evals)[::-1][:d_eff]
    W = evecs[:, order].astype(np.float32)
    mu32 = mu.astype(np.float32)

    Z32 = np.empty((N, d_eff), dtype=np.float32)
    for i in range(0, N, chunk):
        xc = X_in[i : i + chunk].astype(np.float32) - mu32
        Z32[i : i + chunk] = xc @ W
    assert np.isfinite(Z32).all(), "Non-finite value detected in PCA output!"
    Z_out = Z32.astype(np.float16) if float(np.abs(Z32).max()) < 6e4 else Z32
    return Z_out, mu32, W


def fit_procrustes_map(A: np.ndarray, B: np.ndarray):
    A = np.asarray(A, dtype=np.float64)
    B = np.asarray(B, dtype=np.float64)
    mu_a = A.mean(axis=0, keepdims=True)
    mu_b = B.mean(axis=0, keepdims=True)
    Ac, Bc = A - mu_a, B - mu_b
    U, _, Vt = np.linalg.svd(Bc.T @ Ac, full_matrices=False)
    R = U @ Vt
    s = float(np.linalg.norm(Bc, "fro") / max(1e-12, np.linalg.norm(Ac @ R.T, "fro")))
    return mu_a, mu_b, R, s


def apply_procrustes_map(A: np.ndarray, params):
    mu_a, mu_b, R, s = params
    return mu_b + s * ((np.asarray(A, dtype=np.float64) - mu_a) @ R.T)


def gpa_consensus(Y_tr_list: Sequence[np.ndarray], Y_ev_list: Sequence[np.ndarray], n_iters: int = 10):
    """Exact 10-iteration Generalized Procrustes Analysis (identical to extract_and_align_code_lattice.py)."""
    K = len(Y_tr_list)
    C = np.asarray(Y_tr_list[0], dtype=np.float64).copy()
    for _ in range(n_iters):
        aligned = []
        for k in range(K):
            params = fit_procrustes_map(Y_tr_list[k], C)
            aligned.append(apply_procrustes_map(Y_tr_list[k], params))
        C = np.mean(aligned, axis=0)
        C = C - C.mean(axis=0, keepdims=True)
        C = C / max(1e-12, float(np.sqrt(np.mean(C ** 2))))
    tr_aligned, ev_aligned = [], []
    for k in range(K):
        params = fit_procrustes_map(Y_tr_list[k], C)
        tr_aligned.append(apply_procrustes_map(Y_tr_list[k], params))
        ev_aligned.append(apply_procrustes_map(Y_ev_list[k], params))
    tr_raw = np.mean(tr_aligned, axis=0)
    ev_raw = np.mean(ev_aligned, axis=0)
    tr_mu = tr_raw.mean(axis=0, keepdims=True)
    tr_rms = max(1e-12, float(np.sqrt(np.mean((tr_raw - tr_mu) ** 2))))
    return (tr_raw - tr_mu) / tr_rms, (ev_raw - tr_mu) / tr_rms


def _slice_keep(pts: np.ndarray, cnt: np.ndarray, ok: np.ndarray, keep_mask: np.ndarray) -> np.ndarray:
    pos = 0
    out = []
    for i in range(len(cnt)):
        c = int(cnt[i])
        if ok[i]:
            if keep_mask[i]:
                out.append(pts[pos : pos + c])
            pos += c
    assert pos == len(pts), f"pos={pos} != len={len(pts)}"
    return np.concatenate(out, axis=0).astype(np.float64)


# ---------------------------------------------------------------------------
# CUDA bf16 Extraction & Packing (Strictly on dreamer RTX 4090)
# ---------------------------------------------------------------------------

def extract_one_teacher_cuda_bf16(p3_dir: Path, key: str, model_id: str, revision: str, batch_size: int) -> Dict[str, Any]:
    import torch
    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer

    obs = _verify_observed_hf_cache_snapshot(model_id, revision)
    data_dir = p3_dir / "data"
    cache_dir = p3_dir / CACHE_DIRNAME
    cache_dir.mkdir(parents=True, exist_ok=True)
    out_npz = cache_dir / f"pca256_{key}.npz"
    timing_path = cache_dir / f"timing_{key}.json"
    if out_npz.exists() and timing_path.exists():
        t_cached = json.loads(timing_path.read_text(encoding="utf-8"))
        if t_cached.get("model_id") == model_id and t_cached.get("observed_snapshot_sha") == revision and t_cached.get("precision") == "bf16":
            print(f"[2FAM_BF16_EXTRACT] Cached verified {out_npz.name}, skipping.", flush=True)
            return t_cached

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    dev = torch.device("cuda")

    train_rows = [json.loads(l) for l in (data_dir / "scaleup_train_48000.jsonl").open(encoding="utf-8") if l.strip()]
    t_total0 = time.time()

    print(f"\n[2FAM_BF16_EXTRACT] Loading {key} ({model_id}@{revision[:12]}, dtype=bfloat16, bs={batch_size})...", flush=True)
    t_load0 = time.time()
    tok = AutoTokenizer.from_pretrained(model_id, revision=revision, local_files_only=True)
    assert tok.chat_template is None, f"Expected base tokenizer with chat_template=None for {model_id}"
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        revision=revision,
        dtype=torch.bfloat16,
        local_files_only=True,
    )
    model.eval()
    model.to(dev)
    load_sec = time.time() - t_load0

    param_dtypes = sorted({str(p.dtype) for p in model.parameters()})
    assert param_dtypes == ["torch.bfloat16"], f"Expected strictly bfloat16 weights, got {param_dtypes}"

    layers = model.model.layers
    nl = len(layers)
    tgt_idx = {d: max(1, min(nl - 2, int(round(DEPTH_FRACS[d] * (nl - 1))))) for d in DEPTHS}
    pad_id = int(tok.pad_token_id) if tok.pad_token_id is not None else int(tok.eos_token_id or 0)
    print(
        f"[2FAM_BF16_EXTRACT] {key}: L={nl}, layers={tgt_idx}, d_model={model.config.hidden_size}, "
        f"dtypes={param_dtypes}, pad_id={pad_id}, loaded in {load_sec:.1f}s",
        flush=True,
    )

    rec_buf: Dict[int, Any] = {}
    handles = []
    for d, li in tgt_idx.items():
        def _make_hook(dep_key: int):
            def _hook(_mod, _inp, out):
                h = out[0] if isinstance(out, tuple) else out
                rec_buf[dep_key] = h
            return _hook
        handles.append(layers[li].register_forward_hook(_make_hook(d)))

    enc_fn = lambda s: _text_ids_hf(tok, s)

    # 1. Pre-tokenize all 48,000 rows & verify valid AST boundaries
    t_tok0 = time.time()
    tok_items: List[Tuple[int, List[int], List[int]]] = []
    row_ok = np.zeros(len(train_rows), dtype=bool)
    row_cnt = np.zeros(len(train_rows), dtype=np.int32)
    total_tokens = 0
    for idx, r in enumerate(train_rows):
        full_ids, pt_idxs = boundary_token_indices(enc_fn, r["segs"], allow_merge_tie=True)
        good = (4 <= len(full_ids) <= 576 and len(pt_idxs) == len(r["segs"]))
        if good:
            row_ok[idx] = True
            row_cnt[idx] = len(pt_idxs)
            tok_items.append((idx, full_ids, pt_idxs))
            total_tokens += len(full_ids)
    tok_sec = time.time() - t_tok0
    n_valid = len(tok_items)
    n_pts_total = int(row_cnt.sum())
    print(
        f"[2FAM_BF16_EXTRACT] {key}: tokenized {n_valid}/{len(train_rows)} valid rows "
        f"({n_pts_total:,} pts, {total_tokens:,} tok) in {tok_sec:.1f}s",
        flush=True,
    )

    # 2a. Verify model.model(...) == full model(...) on row 0 (so skipping lm_head is exact!)
    sample8 = tok_items[:8]
    with torch.inference_mode():
        ids0 = torch.tensor([sample8[0][1]], dtype=torch.long, device=dev)
        rec_buf.clear()
        _ = model(input_ids=ids0, use_cache=False)
        full_out0 = {d: rec_buf[d][0].float().cpu().numpy() for d in DEPTHS}
        rec_buf.clear()
        _ = model.model(input_ids=ids0, use_cache=False)
        trunk_out0 = {d: rec_buf[d][0].float().cpu().numpy() for d in DEPTHS}
    trunk_max_diff = max(float(np.max(np.abs(full_out0[d] - trunk_out0[d]))) for d in DEPTHS)
    print(f"[2FAM_BF16_EXTRACT] {key}: model.model vs model max_abs_diff={trunk_max_diff:.6e}", flush=True)
    assert trunk_max_diff < 1e-4, f"Trunk vs full model mismatch: {trunk_max_diff}"

    # 2b. Automatic Batched-vs-bs=1 Parity Check on first 8 valid rows!
    ref_h: Dict[int, List[np.ndarray]] = {d: [] for d in DEPTHS}
    with torch.inference_mode():
        for _, ids, pts in sample8:
            rec_buf.clear()
            inp1 = torch.tensor([ids], dtype=torch.long, device=dev)
            _ = model.model(input_ids=inp1, use_cache=False)
            pt_t = torch.tensor(pts, dtype=torch.long, device=dev)
            for d in DEPTHS:
                ref_h[d].append(rec_buf[d][0, pt_t].float().cpu().numpy())

        max_len8 = max(len(x[1]) for x in sample8)
        mat8 = np.full((len(sample8), max_len8), pad_id, dtype=np.int64)
        msk8 = np.zeros((len(sample8), max_len8), dtype=np.int64)
        for bi, (_, ids, _) in enumerate(sample8):
            mat8[bi, : len(ids)] = ids
            msk8[bi, : len(ids)] = 1
        rec_buf.clear()
        _ = model.model(
            input_ids=torch.from_numpy(mat8).to(dev),
            attention_mask=torch.from_numpy(msk8).to(dev),
            use_cache=False,
        )
        min_cos = 1.0
        max_abs_diff = 0.0
        for d in DEPTHS:
            hb_np = rec_buf[d].float().cpu().numpy()
            for bi, (_, _, pts) in enumerate(sample8):
                a = ref_h[d][bi]
                b = hb_np[bi, pts]
                cos = float(np.mean(np.sum(a * b, axis=-1) / (np.linalg.norm(a, axis=-1) * np.linalg.norm(b, axis=-1) + 1e-12)))
                min_cos = min(min_cos, cos)
                max_abs_diff = max(max_abs_diff, float(np.max(np.abs(a - b))))
    print(
        f"[2FAM_BF16_EXTRACT] {key}: Batched vs bs=1 parity check min_cos={min_cos:.6f} max_abs_diff={max_abs_diff:.6f}",
        flush=True,
    )
    use_bs = batch_size if min_cos >= 0.999 else 1
    if use_bs == 1:
        print(f"[WARN] {key}: batched parity cos={min_cos:.6f} < 0.999, falling back to bs=1!", flush=True)

    # 3. Sort by length, extract into pre-allocated float32 buffers (~18 GB RAM out of 55 GB available)
    pt_offsets = np.zeros(len(train_rows) + 1, dtype=np.int64)
    np.cumsum(row_cnt, out=pt_offsets[1:])
    D_model = int(ref_h[DEPTHS[0]][0].shape[1])
    X_raw = {d: np.empty((n_pts_total, D_model), dtype=np.float32) for d in DEPTHS}

    sorted_items = sorted(tok_items, key=lambda x: len(x[1]))
    t_fwd0 = time.time()
    done_rows = 0
    idx_pos = 0
    with torch.inference_mode():
        while idx_pos < len(sorted_items):
            # Cap batch size to 8 on long sequences (>384 tokens) for guaranteed 24 GB RTX 4090 headroom
            peek_len = len(sorted_items[min(len(sorted_items) - 1, idx_pos + use_bs - 1)][1])
            cur_bs = 1 if use_bs == 1 else (min(use_bs, 8) if peek_len > 384 else use_bs)
            chunk = sorted_items[idx_pos : idx_pos + cur_bs]
            idx_pos += len(chunk)
            B = len(chunk)
            ml = max(len(x[1]) for x in chunk)
            inp = np.full((B, ml), pad_id, dtype=np.int64)
            msk = np.zeros((B, ml), dtype=np.int64)
            for bi, (_, ids, _) in enumerate(chunk):
                inp[bi, : len(ids)] = ids
                msk[bi, : len(ids)] = 1

            rec_buf.clear()
            _ = model.model(
                input_ids=torch.from_numpy(inp).to(dev),
                attention_mask=torch.from_numpy(msk).to(dev),
                use_cache=False,
            )

            b_idx_list: List[int] = []
            t_idx_list: List[int] = []
            slices_meta: List[Tuple[int, int, int]] = []
            cur_p = 0
            for bi, (orig_idx, _, pts) in enumerate(chunk):
                for p in pts:
                    b_idx_list.append(bi)
                    t_idx_list.append(p)
                slices_meta.append((orig_idx, cur_p, cur_p + len(pts)))
                cur_p += len(pts)

            b_t = torch.tensor(b_idx_list, dtype=torch.long, device=dev)
            t_t = torch.tensor(t_idx_list, dtype=torch.long, device=dev)
            for d in DEPTHS:
                arr = rec_buf[d][b_t, t_t].float().cpu().numpy()
                buf = X_raw[d]
                for orig_idx, s0, s1 in slices_meta:
                    p0, p1 = int(pt_offsets[orig_idx]), int(pt_offsets[orig_idx + 1])
                    buf[p0:p1] = arr[s0:s1]
            rec_buf.clear()

            done_rows += B
            if done_rows % 1600 < B or done_rows == len(sorted_items):
                el = time.time() - t_fwd0
                rps = done_rows / max(1e-3, el)
                eta = (len(sorted_items) - done_rows) / max(1e-3, rps)
                print(
                    f"[2FAM_BF16_EXTRACT:{key}] {done_rows:5d}/{len(sorted_items)} "
                    f"({100.0 * done_rows / len(sorted_items):5.1f}%) | {rps:5.1f} fn/s | "
                    f"elapsed={el / 60:4.1f}m ETA={eta / 60:4.1f}m",
                    flush=True,
                )

    fwd_sec = time.time() - t_fwd0

    for h in handles:
        h.remove()
    del model, tok, rec_buf
    gc.collect()
    torch.cuda.empty_cache()

    # 4. Exact float64 Gram-matrix PCA -> 256D fp16
    t_pca0 = time.time()
    save_d: Dict[str, Any] = {
        "row_ok": row_ok,
        "row_cnt": row_cnt,
        "model_id": np.array(model_id),
        "observed_snapshot_sha": np.array(revision),
        "precision": np.array("bf16"),
        "d_model": np.array(D_model, dtype=np.int32),
    }
    for d in DEPTHS:
        Z, _, _ = exact_gram_pca_256(X_raw[d], d_out=256)
        save_d[f"z256_{d}"] = Z
        del X_raw[d]
        gc.collect()
    pca_sec = time.time() - t_pca0
    _atomic_savez(out_npz, **save_d)
    total_sec = time.time() - t_total0

    timing = {
        "teacher": key,
        "model_id": model_id,
        "observed_snapshot_sha": obs["observed_snapshot_sha"],
        "observed_refs_main_sha": obs["observed_refs_main_sha"],
        "pinned_revision": revision,
        "precision": "bf16",
        "weight_dtypes_observed": param_dtypes,
        "allow_tf32": False,
        "torch_version": torch.__version__,
        "transformers_version": transformers.__version__,
        "gpu_name": torch.cuda.get_device_name(0),
        "num_layers": int(nl),
        "hooked_layers": {str(d): int(li) for d, li in tgt_idx.items()},
        "batch_size_used": int(use_bs),
        "trunk_vs_full_max_abs_diff": round(trunk_max_diff, 8),
        "parity_min_cos": round(min_cos, 6),
        "parity_max_abs_diff": round(max_abs_diff, 6),
        "n_valid_rows": int(n_valid),
        "n_ast_pts": int(n_pts_total),
        "n_teacher_tokens": int(total_tokens),
        "d_model": int(D_model),
        "load_sec": round(load_sec, 2),
        "tokenize_sec": round(tok_sec, 2),
        "forward_sec": round(fwd_sec, 2),
        "pca_sec": round(pca_sec, 2),
        "total_sec": round(total_sec, 2),
        "tokens_per_sec": round(total_tokens / max(1e-3, fwd_sec), 1),
        "out_size_mb": round(out_npz.stat().st_size / 1e6, 2),
        "out_sha256": _sha256_file(out_npz),
    }
    timing_path.write_text(json.dumps(timing, indent=2) + "\n", encoding="utf-8")
    print(
        f"[2FAM_BF16_EXTRACT:{key}] SAVED {out_npz.name} ({timing['out_size_mb']} MB, sha={timing['out_sha256'][:12]}) "
        f"in {total_sec / 60:.1f}m ({timing['tokens_per_sec']} tok/s)",
        flush=True,
    )
    return timing


def extract_and_pack_bf16(p3_dir: Path) -> Dict[str, Any]:
    from transformers import AutoTokenizer

    data_dir = p3_dir / "data"
    cache_dir = p3_dir / CACHE_DIRNAME
    sv.verify_split_hashes(data_dir, data_dir / "scaleup_split_hashes.json")

    timings: Dict[str, Any] = {}
    for key, mid, rev, bs in TEACHERS:
        timings[key] = extract_one_teacher_cuda_bf16(p3_dir, key, mid, rev, bs)

    out_npz = p3_dir / PACK_FILENAME
    timing_out = p3_dir / TIMING_FILENAME
    if out_npz.exists() and timing_out.exists():
        t_pack = json.loads(timing_out.read_text(encoding="utf-8"))
        if t_pack.get("pack_sha256") == _sha256_file(out_npz) and t_pack.get("precision") == "bf16":
            print(f"[2FAM_BF16_PACK] Cached verified {out_npz.name} (sha={t_pack['pack_sha256'][:12]}), skipping.", flush=True)
            return t_pack

    t0 = time.time()
    qtok = AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B", local_files_only=True)
    q_enc = lambda s: qtok.encode(s, add_special_tokens=False)

    train_rows = [json.loads(l) for l in (data_dir / "scaleup_train_48000.jsonl").open(encoding="utf-8") if l.strip()]
    val_rows = [json.loads(l) for l in (data_dir / "fresh_code_val_500.jsonl").open(encoding="utf-8") if l.strip()]
    vault_rows = [json.loads(l) for l in (data_dir / "fresh_code_vault_1000.jsonl").open(encoding="utf-8") if l.strip()]

    tkeys = [k for k, _, _, _ in TEACHERS]
    raw = {k: dict(np.load(cache_dir / f"pca256_{k}.npz", allow_pickle=True)) for k in tkeys}
    observed_hf_snapshots: Dict[str, Any] = {}
    for k, mid, rev, _ in TEACHERS:
        obs = _verify_observed_hf_cache_snapshot(mid, rev)
        assert str(raw[k]["model_id"].item()) == mid
        assert str(raw[k]["observed_snapshot_sha"].item()) == rev
        assert str(raw[k]["precision"].item()) == "bf16"
        observed_hf_snapshots[k] = obs

    keep = np.zeros(len(train_rows), dtype=bool)
    tr_ids_l: List[int] = []
    tr_pts_l: List[int] = []
    tr_ids_o: List[int] = [0]
    tr_pts_o: List[int] = [0]
    for i, r in enumerate(train_rows):
        ns = len(r["segs"])
        ok_m = all(bool(raw[k]["row_ok"][i]) and int(raw[k]["row_cnt"][i]) == ns for k in tkeys)
        if not ok_m:
            continue
        q_ids, q_pts = boundary_token_indices(q_enc, r["segs"], allow_merge_tie=True)
        if 8 <= len(q_ids) <= 512 and len(q_pts) == ns:
            keep[i] = True
            tr_ids_l.extend(q_ids)
            tr_pts_l.extend(q_pts)
            tr_ids_o.append(len(tr_ids_l))
            tr_pts_o.append(len(tr_pts_l))

    # Check alignment overlap with existing 3-family MLX base pack for transparency
    existing_3fam_overlap: Dict[str, Any] = {}
    old_pack_p = p3_dir / "targets_scaleup_48k_base_gpa_and_llama.npz"
    if old_pack_p.exists():
        with np.load(old_pack_p, allow_pickle=True) as old_d:
            old_keep = np.asarray(old_d["tr_keep_mask"], dtype=bool)
            if len(old_keep) == len(keep):
                existing_3fam_overlap = {
                    "old_3fam_n_aligned": int(old_keep.sum()),
                    "new_2fam_n_aligned": int(keep.sum()),
                    "intersection_n": int((old_keep & keep).sum()),
                    "exact_mask_equal": bool(np.array_equal(old_keep, keep)),
                }

    def pack_eval_split(rows: List[Dict[str, Any]]):
        il: List[int] = []
        pl: List[int] = []
        io: List[int] = [0]
        po: List[int] = [0]
        for r in rows:
            q_ids, q_pts = boundary_token_indices(q_enc, r["segs"], allow_merge_tie=True)
            il.extend(q_ids)
            pl.extend(q_pts)
            io.append(len(il))
            po.append(len(pl))
        return (
            np.array(il, dtype=np.int32),
            np.array(io, dtype=np.int64),
            np.array(pl, dtype=np.int32),
            np.array(po, dtype=np.int64),
        )

    val_if, val_io, val_pf, val_po = pack_eval_split(val_rows)
    vlt_if, vlt_io, vlt_pf, vlt_po = pack_eval_split(vault_rows)
    print(
        f"[2FAM_BF16_PACK] Aligned train={int(keep.sum())}/{len(train_rows)} ({len(tr_pts_l):,} pts), "
        f"val={len(val_rows)}, vault={len(vault_rows)} | overlap_vs_3fam={existing_3fam_overlap}",
        flush=True,
    )

    pack: Dict[str, Any] = dict(
        base_teachers_only=np.array(True),
        precision=np.array("bf16"),
        n_gpa_families=np.int32(2),
        gpa_alias_note=np.array(
            "gpa3_{dep}_tr holds the 2-family bf16 GPA of meta-llama/Llama-3.1-8B + mistralai/Mistral-7B-v0.3 "
            "so frozen run_scaleup_pillar3_cuda.train_single_run reads it unmodified."
        ),
        scaleup_deviation_id=np.array("deviation_5_2026-12-04_2fam_bf16_cuda"),
        teacher_models_json=np.array(json.dumps({k: m for k, m, _, _ in TEACHERS})),
        teacher_revisions_json=np.array(json.dumps({k: observed_hf_snapshots[k]["observed_snapshot_sha"] for k in tkeys})),
        observed_hf_cache_snapshots_json=np.array(json.dumps(observed_hf_snapshots)),
        tr_keep_mask=keep,
        tr_ids_flat=np.array(tr_ids_l, dtype=np.int32),
        tr_ids_off=np.array(tr_ids_o, dtype=np.int64),
        tr_pts_flat=np.array(tr_pts_l, dtype=np.int32),
        tr_pts_off=np.array(tr_pts_o, dtype=np.int64),
        val_ids_flat=val_if,
        val_ids_off=val_io,
        val_pts_flat=val_pf,
        val_pts_off=val_po,
        vault_ids_flat=vlt_if,
        vault_ids_off=vlt_io,
        vault_pts_flat=vlt_pf,
        vault_pts_off=vlt_po,
    )

    t_gpa0 = time.time()
    pairwise_cos_post_gpa: Dict[str, float] = {}
    for dep in DEPTHS:
        views = [
            _slice_keep(raw[k][f"z256_{dep}"], raw[k]["row_cnt"], raw[k]["row_ok"], keep).astype(np.float32)
            for k in tkeys
        ]
        # Exact Llama-3.1-8B bf16 256D PCA target (index 0 = llama31_8b_bf16)
        pack[f"llama_{dep}_tr"] = views[0].astype(np.float16)
        # 10-iteration exact GPA across [Llama-3.1-8B bf16, Mistral-7B-v0.3 bf16]
        gpa_tr, _ = gpa_consensus(views, [v[:4] for v in views], n_iters=10)
        pack[f"gpa3_{dep}_tr"] = gpa_tr.astype(np.float16)

        # Diagnostic: post-GPA cosine between Llama-bf16 and Mistral-bf16 on 4,096 strided points
        p_l = fit_procrustes_map(views[0], gpa_tr)
        p_m = fit_procrustes_map(views[1], gpa_tr)
        al_l = apply_procrustes_map(views[0][::85], p_l)
        al_m = apply_procrustes_map(views[1][::85], p_m)
        cos_lm = float(np.mean(np.sum(al_l * al_m, axis=1) / (np.linalg.norm(al_l, axis=1) * np.linalg.norm(al_m, axis=1) + 1e-12)))
        pairwise_cos_post_gpa[f"d{dep}"] = round(cos_lm, 6)
        print(
            f"[2FAM_BF16_PACK] Depth {dep}%: fitted bf16 GPA_2F + llama_bf16 ({gpa_tr.shape}), "
            f"post_gpa_llama_mistral_cos={cos_lm:.4f}",
            flush=True,
        )
        del views, gpa_tr
        gc.collect()
    gpa_sec = time.time() - t_gpa0

    _atomic_savez(out_npz, **pack)
    pack_sha = _sha256_file(out_npz)
    summary = {
        "deviation_id": "deviation_5_2026-12-04_2fam_bf16_cuda",
        "source_directive": "AUTHOR'S REPLY (2026-12-04 ~06:50 PT) Item 2",
        "base_teachers_only": True,
        "precision": "bf16",
        "n_gpa_families": 2,
        "extraction_host": "dreamer_rtx4090_cuda",
        "zero_mac_zero_g4": True,
        "observed_hf_cache_snapshots": observed_hf_snapshots,
        "pack_filename": out_npz.name,
        "pack_sha256": pack_sha,
        "n_aligned_train_fns": int(keep.sum()),
        "n_aligned_train_pts": int(len(tr_pts_l)),
        "n_val_fns": len(val_rows),
        "n_vault_fns": len(vault_rows),
        "overlap_vs_existing_3fam_pack": existing_3fam_overlap,
        "post_gpa_llama_mistral_cos": pairwise_cos_post_gpa,
        "gpa_fit_sec": round(gpa_sec, 2),
        "total_pack_sec": round(time.time() - t0, 2),
        "pack_size_mb": round(out_npz.stat().st_size / 1e6, 2),
        "teachers": timings,
        "sum_2teacher_extract_sec": round(sum(float(t["total_sec"]) for t in timings.values()) + gpa_sec, 2),
        "llama_only_extract_sec": round(float(timings["llama31_8b_bf16"]["total_sec"]), 2),
    }
    timing_out.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(
        f"[2FAM_BF16_PACK] ALL DONE! Saved {out_npz.name} (sha={pack_sha[:12]}, {summary['pack_size_mb']} MB), "
        f"total={summary['sum_2teacher_extract_sec'] / 60:.1f}m",
        flush=True,
    )
    return summary


# ---------------------------------------------------------------------------
# Training & Locked Readout
# ---------------------------------------------------------------------------

def _load_runs(results_dir: Path, prefix: str, arm: str, steps: int, seeds: Sequence[int]) -> Optional[List[Dict[str, Any]]]:
    runs = []
    for sd in seeds:
        p = results_dir / f"{prefix}_{arm}_S{steps}_s{sd}.json"
        if not p.exists():
            return None
        runs.append(json.loads(p.read_text(encoding="utf-8")))
    return runs


def _summarize(runs: List[Dict[str, Any]]) -> Dict[str, Any]:
    out: Dict[str, Any] = {"n_seeds": len(runs)}
    for ckpt in ("best_val_ckpt", "final_ckpt"):
        if ckpt not in runs[0]:
            continue
        out[ckpt] = {}
        for split in ("fresh_code_vault_1000", "code_eval_399", "wikitext2_canonical"):
            if split in runs[0][ckpt] and runs[0][ckpt][split] is not None:
                vals = np.array([float(r[ckpt][split]["nll"]) for r in runs], dtype=np.float64)
                out[ckpt][split] = {
                    "mean": round(float(vals.mean()), 6),
                    "sd": round(float(vals.std(ddof=1)), 6) if len(vals) > 1 else 0.0,
                    "per_seed": [round(float(x), 6) for x in vals.tolist()],
                }
    if "train_gpu_sec" in runs[0]:
        out["mean_train_gpu_sec"] = round(float(np.mean([float(r["train_gpu_sec"]) for r in runs])), 2)
    return out


def _contrast(ra: List[Dict[str, Any]], rb: List[Dict[str, Any]], ckpt: str, split: str, label: str, bseed: int) -> Dict[str, Any]:
    sa = [r[ckpt][split] for r in ra]
    sb = [r[ckpt][split] for r in rb]
    c = sv.paired_contrast_dual_ci(sa, sb, n_boot=10000, boot_seed=bseed)
    c["contrast"] = label
    c["per_seed_diffs"] = [round(float(x["nll"] - y["nll"]), 6) for x, y in zip(sa, sb)]
    return c


def evaluate_locked_reading(c_vault_10k: Dict[str, Any], c_code399_10k: Dict[str, Any]) -> Dict[str, Any]:
    """Locked reading (referee's; Benjamin can strike) from 2026-12-04 ~06:50 PT Item 2:
    'a second family adds to a single teacher' ONLY IF true_consensus_2fam_bf16 beats
    llama_only_bf16 by <= -0.02 nats with the 5-seed 95% t-CI below 0 at S = 10,000,
    on fresh_code_vault_1000, replicated in sign on code_eval_399.
    """
    vault_diff = float(c_vault_10k["diff_mean"])
    vault_t_hi = float(c_vault_10k["seed_ci95"][1])
    code399_diff = float(c_code399_10k["diff_mean"])

    vault_margin_ok = vault_diff <= LOCKED_MARGIN_NATS
    vault_t_ci_below_0 = vault_t_hi < 0.0
    code399_sign_ok = code399_diff < 0.0
    passed = bool(vault_margin_ok and vault_t_ci_below_0 and code399_sign_ok)

    return {
        "rule_description": (
            "'a second family adds to a single teacher' ONLY IF true_consensus_2fam_bf16 beats "
            "llama_only_bf16 by <= -0.02 nats with 5-seed 95% t-CI strictly below 0 at S=10,000 "
            "on fresh_code_vault_1000, replicated in sign (diff_mean < 0) on code_eval_399."
        ),
        "margin_threshold_nats": LOCKED_MARGIN_NATS,
        "vault_10k_diff_mean": round(vault_diff, 6),
        "vault_10k_seed_ci95": c_vault_10k["seed_ci95"],
        "vault_10k_margin_le_neg002": vault_margin_ok,
        "vault_10k_t_ci_below_0": vault_t_ci_below_0,
        "code399_10k_diff_mean": round(code399_diff, 6),
        "code399_10k_sign_replicated_lt_0": code399_sign_ok,
        "locked_reading_passed": passed,
        "verdict": (
            "a second family adds to a single teacher"
            if passed
            else "NOT_MET: a second family does not clear the locked bar over llama_only_bf16"
        ),
    }


def run_train_gpu(p3_dir: Path, steps_list: Sequence[int], seeds: Sequence[int], out_json: Optional[Path]) -> None:
    import torch
    from transformers import AutoTokenizer

    if str(p3_dir) not in sys.path:
        sys.path.insert(0, str(p3_dir))
    import run_scaleup_pillar3_cuda as P3

    data_dir = p3_dir / "data"
    results_dir = p3_dir / "results_scaleup_base"
    sv.verify_split_hashes(data_dir, data_dir / "scaleup_split_hashes.json")

    tuning = json.loads((results_dir / "scaleup_val500_tuning.json").read_text(encoding="utf-8"))
    reg_lr_tc = float(tuning["arms"]["true_consensus_3fam"]["lr"])
    reg_lr_ll = float(tuning["arms"]["llama_only_teacher"]["lr"])
    assert abs(reg_lr_tc - TARGET_LR) < 1e-9 and abs(reg_lr_ll - TARGET_LR) < 1e-9, (
        f"Expected registered lr={TARGET_LR}, got tc={reg_lr_tc}, llama={reg_lr_ll}"
    )

    pack_path = p3_dir / PACK_FILENAME
    assert pack_path.exists(), f"Missing bf16 target pack: {pack_path} (run --mode extract first)"
    pack = dict(np.load(pack_path, allow_pickle=True))
    P3._assert_base_teacher_pack(pack)
    assert str(pack["precision"].item()) == "bf16"
    assert int(pack["n_gpa_families"].item()) == 2

    tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B", local_files_only=True)
    dev = torch.device("cuda")
    val_seqs = P3.unpack_ragged(pack["val_ids_flat"], pack["val_ids_off"])
    vault_seqs = P3.unpack_ragged(pack["vault_ids_flat"], pack["vault_ids_off"])
    d_c = dict(np.load(P3.EXP258_DIR / "targets_qwen600m_code_lattice_30_50_70.npz", allow_pickle=True))
    code399_seqs = P3.unpack_ragged(d_c["ev_ids_flat"], d_c["ev_ids_off"])

    arm_specs = [
        ("true_consensus_2fam_bf16", "true_consensus_3fam"),
        ("llama_only_bf16", "llama_only_teacher"),
    ]
    print(
        f"[2FAM_BF16_TRAIN] START arms={[a for a, _ in arm_specs]} steps={list(steps_list)} "
        f"seeds={list(seeds)} lr={TARGET_LR} pack={pack_path.name}",
        flush=True,
    )
    for steps in steps_list:
        for rep_arm, p3_arm in arm_specs:
            for sd in seeds:
                out_f = results_dir / f"exploratory_bf16_{rep_arm}_S{steps}_s{sd}.json"
                if out_f.exists():
                    print(f"[2FAM_BF16_TRAIN] SKIP existing {out_f.name}", flush=True)
                    continue
                r = P3.train_single_run(
                    p3_arm,
                    int(sd),
                    int(steps),
                    TARGET_LR,
                    pack,
                    val_seqs,
                    tok,
                    dev,
                    kd_store=None,
                    eval_vault_seqs=vault_seqs,
                    eval_code399_seqs=code399_seqs,
                    eval_wt2=True,
                    save_ckpt_prefix=None,
                )
                r["reported_arm"] = rep_arm
                r["p3_internal_arm"] = p3_arm
                r["target_pack"] = PACK_FILENAME
                r["target_precision"] = "bf16"
                r["n_gpa_families"] = 2 if rep_arm == "true_consensus_2fam_bf16" else 1
                r["source_directive"] = "AUTHOR'S REPLY (2026-12-04 ~06:50 PT) Item 2; Deviation 5"
                out_f.write_text(json.dumps(r))
                print(
                    f"[2FAM_BF16_TRAIN:{rep_arm}] S={steps} s={sd} lr={TARGET_LR} | "
                    f"vault1000={r['best_val_ckpt']['fresh_code_vault_1000']['nll']:.5f} "
                    f"code399={r['best_val_ckpt']['code_eval_399']['nll']:.5f} "
                    f"wt2={r['best_val_ckpt']['wikitext2_canonical']['nll']:.5f} | t={r['train_gpu_sec']:.1f}s",
                    flush=True,
                )

    if out_json is not None and list(steps_list) == TARGET_STEPS and list(seeds) == SEEDS:
        run_readout(p3_dir, results_dir, out_json, steps_list=TARGET_STEPS, seeds=SEEDS)
    print("[2FAM_BF16_TRAIN] ALL_DONE", flush=True)


def run_readout(
    p3_dir: Path,
    results_dir: Path,
    out_json: Path,
    steps_list: Sequence[int] = TARGET_STEPS,
    seeds: Sequence[int] = SEEDS,
) -> Dict[str, Any]:
    t0 = time.time()
    timing_p = p3_dir / TIMING_FILENAME
    extraction_provenance = json.loads(timing_p.read_text(encoding="utf-8")) if timing_p.exists() else None

    by_steps: Dict[str, Any] = {}
    for s_idx, steps in enumerate(steps_list):
        tc2 = _load_runs(results_dir, "exploratory_bf16", "true_consensus_2fam_bf16", steps, seeds)
        ll2 = _load_runs(results_dir, "exploratory_bf16", "llama_only_bf16", steps, seeds)
        assert tc2 is not None and ll2 is not None, f"Missing bf16 2fam/llama runs at S={steps}"

        # Context-only registered 4-bit-MLX arms at the same S (explicitly different target precision!)
        tc3_mlx = _load_runs(results_dir, "scaleup", "true_consensus_3fam", steps, seeds)
        ll_mlx = _load_runs(results_dir, "scaleup", "llama_only_teacher", steps, seeds)
        ce_reg = _load_runs(results_dir, "scaleup", "ce_only", steps, seeds)
        sh_reg = _load_runs(results_dir, "scaleup", "matched_shuf_within_position", steps, seeds)

        contrasts: Dict[str, Any] = {}
        context_contrasts: Dict[str, Any] = {}
        for ci, ckpt in enumerate(("best_val_ckpt", "final_ckpt")):
            contrasts[ckpt] = {}
            context_contrasts[ckpt] = {}
            for si, split in enumerate(("fresh_code_vault_1000", "code_eval_399")):
                bs = 7200 + s_idx * 200 + ci * 50 + si * 10
                contrasts[ckpt][split] = {
                    "true_consensus_2fam_bf16_minus_llama_only_bf16": _contrast(
                        tc2, ll2, ckpt, split, f"true_consensus_2fam_bf16 - llama_only_bf16 (S={steps})", bs + 1
                    ),
                }
                ctx_d: Dict[str, Any] = {}
                if tc3_mlx is not None and ll_mlx is not None:
                    ctx_d["context_only_3fam_4bit_mlx_minus_llama_4bit_mlx"] = _contrast(
                        tc3_mlx, ll_mlx, ckpt, split, f"[CONTEXT ONLY 4-bit MLX] true_consensus_3fam - llama_only_teacher (S={steps})", bs + 2
                    )
                if ll_mlx is not None:
                    ctx_d["context_only_llama_bf16_minus_llama_4bit_mlx"] = _contrast(
                        ll2, ll_mlx, ckpt, split, f"[CONTEXT ONLY precision diff] llama_only_bf16 - llama_only_teacher_4bit_mlx (S={steps})", bs + 3
                    )
                if tc3_mlx is not None:
                    ctx_d["context_only_2fam_bf16_minus_3fam_4bit_mlx"] = _contrast(
                        tc2, tc3_mlx, ckpt, split, f"[CONTEXT ONLY precision+fam diff] true_consensus_2fam_bf16 - true_consensus_3fam_4bit_mlx (S={steps})", bs + 4
                    )
                if ce_reg is not None:
                    ctx_d["context_only_2fam_bf16_minus_ce_only"] = _contrast(
                        tc2, ce_reg, ckpt, split, f"[CONTEXT ONLY] true_consensus_2fam_bf16 - ce_only (S={steps})", bs + 5
                    )
                    ctx_d["context_only_llama_bf16_minus_ce_only"] = _contrast(
                        ll2, ce_reg, ckpt, split, f"[CONTEXT ONLY] llama_only_bf16 - ce_only (S={steps})", bs + 6
                    )
                context_contrasts[ckpt][split] = ctx_d

        by_steps[str(steps)] = {
            "steps": int(steps),
            "bf16_arms": {
                "true_consensus_2fam_bf16": _summarize(tc2),
                "llama_only_bf16": _summarize(ll2),
            },
            "context_only_different_precision_4bit_mlx_and_controls": {
                "note": "Reported for context only: registered true_consensus_3fam and llama_only_teacher used 4-bit MLX targets (different precision).",
                "true_consensus_3fam_4bit_mlx": _summarize(tc3_mlx) if tc3_mlx is not None else None,
                "llama_only_teacher_4bit_mlx": _summarize(ll_mlx) if ll_mlx is not None else None,
                "ce_only_registered": _summarize(ce_reg) if ce_reg is not None else None,
                "matched_shuf_within_position_4bit_mlx": _summarize(sh_reg) if sh_reg is not None else None,
            },
            "primary_bf16_contrasts": contrasts,
            "context_only_contrasts": context_contrasts,
        }

    locked_best = evaluate_locked_reading(
        by_steps["10000"]["primary_bf16_contrasts"]["best_val_ckpt"]["fresh_code_vault_1000"]["true_consensus_2fam_bf16_minus_llama_only_bf16"],
        by_steps["10000"]["primary_bf16_contrasts"]["best_val_ckpt"]["code_eval_399"]["true_consensus_2fam_bf16_minus_llama_only_bf16"],
    )
    locked_final = evaluate_locked_reading(
        by_steps["10000"]["primary_bf16_contrasts"]["final_ckpt"]["fresh_code_vault_1000"]["true_consensus_2fam_bf16_minus_llama_only_bf16"],
        by_steps["10000"]["primary_bf16_contrasts"]["final_ckpt"]["code_eval_399"]["true_consensus_2fam_bf16_minus_llama_only_bf16"],
    )

    rep = {
        "status": "COMPLETE",
        "item": "Exploratory Pillar 3 Two-Family bf16 Arm (true_consensus_2fam_bf16 vs. llama_only_bf16)",
        "source_directive": "AUTHOR'S REPLY (2026-12-04 ~06:50 PT) Item 2; Deviation 5",
        "context_note": CONTEXT_LOG_NOTE,
        "zero_code_text_stored": True,
        "lr": TARGET_LR,
        "steps_list": list(steps_list),
        "seeds": list(seeds),
        "script_sha256": _sha256_file(Path(__file__).resolve()),
        "score_scaleup_vault_sha256": _sha256_file(Path(sv.__file__).resolve()),
        "extraction_provenance": extraction_provenance,
        "locked_reading_S10000_best_val_ckpt": locked_best,
        "locked_reading_S10000_final_ckpt": locked_final,
        "by_steps": by_steps,
        "elapsed_sec": round(time.time() - t0, 2),
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
    print(
        f"[2FAM_BF16_READOUT] DONE S=10k diff_vault={locked_best['vault_10k_diff_mean']:+.5f} "
        f"tCI={locked_best['vault_10k_seed_ci95']} diff_c399={locked_best['code399_10k_diff_mean']:+.5f} "
        f"verdict='{locked_best['verdict']}' saved={out_json.name} sha={_sha256_file(out_json)[:12]}",
        flush=True,
    )
    return rep


# ---------------------------------------------------------------------------
# CPU Self-Test (PCA + 2-Family GPA + All Locked-Reading Branches + Allow-List)
# ---------------------------------------------------------------------------

def _self_test() -> None:
    # 1. Verify allow-list refuses instruct/chat and wrong revisions
    _assert_allowed_bf16_base_teacher("meta-llama/Llama-3.1-8B", ALLOWED_BF16_BASE_TEACHERS["meta-llama/Llama-3.1-8B"])
    _assert_allowed_bf16_base_teacher("mistralai/Mistral-7B-v0.3", ALLOWED_BF16_BASE_TEACHERS["mistralai/Mistral-7B-v0.3"])
    for bad_m, bad_r in [
        ("meta-llama/Llama-3.1-8B-Instruct", "d04e592bb4f6aa9cfee91e2e20afa771667e1d4b"),
        ("google/gemma-4-31B-it", "abc"),
        ("meta-llama/Llama-3.1-8B", "0000000000000000000000000000000000000000"),
    ]:
        try:
            _assert_allowed_bf16_base_teacher(bad_m, bad_r)
            raise AssertionError(f"Expected refusal for {bad_m}@{bad_r}")
        except ValueError:
            pass

    # 2. Verify exact Gram PCA + 2-teacher GPA on synthetic rotated views
    rng = np.random.default_rng(20261204)
    N, D, d_out = 512, 64, 16
    latent = rng.normal(0.0, 1.0, (N, d_out))
    Q1, _ = np.linalg.qr(rng.normal(0.0, 1.0, (D, d_out)))
    Q2, _ = np.linalg.qr(rng.normal(0.0, 1.0, (D, d_out)))
    X1 = (latent @ Q1.T + 0.05 * rng.normal(0.0, 1.0, (N, D))).astype(np.float32)
    X2 = (latent @ Q2.T + 0.05 * rng.normal(0.0, 1.0, (N, D))).astype(np.float32)
    Z1, _, _ = exact_gram_pca_256(X1, d_out=d_out, chunk=128)
    Z2, _, _ = exact_gram_pca_256(X2, d_out=d_out, chunk=128)
    G_tr, G_ev = gpa_consensus([Z1.astype(np.float32), Z2.astype(np.float32)], [Z1[:8].astype(np.float32), Z2[:8].astype(np.float32)], n_iters=10)
    assert G_tr.shape == (N, d_out) and G_ev.shape == (8, d_out)
    assert abs(float(np.sqrt(np.mean(G_tr ** 2))) - 1.0) < 1e-6
    # Aligned consensus should reconstruct latent up to orthogonal transform with R^2 > 0.98
    p_g = fit_procrustes_map(G_tr, latent)
    pred = apply_procrustes_map(G_tr, p_g)
    r2_rec = 1.0 - float(np.sum((latent - pred) ** 2)) / float(np.sum((latent - latent.mean(0)) ** 2))
    assert r2_rec > 0.98, f"Synthetic 2-fam GPA recovery too low: {r2_rec}"

    # 3. Verify all 4 locked-reading branches (PASS, margin fail, t-CI fail, code399 sign fail)
    r_pass = evaluate_locked_reading(
        {"diff_mean": -0.025, "seed_ci95": [-0.040, -0.010]},
        {"diff_mean": -0.005, "seed_ci95": [-0.030, +0.020]},
    )
    assert r_pass["locked_reading_passed"] is True
    assert r_pass["verdict"] == "a second family adds to a single teacher"

    r_margin_fail = evaluate_locked_reading(
        {"diff_mean": -0.019, "seed_ci95": [-0.030, -0.008]},
        {"diff_mean": -0.015, "seed_ci95": [-0.025, -0.005]},
    )
    assert r_margin_fail["locked_reading_passed"] is False and r_margin_fail["vault_10k_margin_le_neg002"] is False

    r_ci_fail = evaluate_locked_reading(
        {"diff_mean": -0.025, "seed_ci95": [-0.055, +0.005]},
        {"diff_mean": -0.015, "seed_ci95": [-0.030, -0.001]},
    )
    assert r_ci_fail["locked_reading_passed"] is False and r_ci_fail["vault_10k_t_ci_below_0"] is False

    r_sign_fail = evaluate_locked_reading(
        {"diff_mean": -0.030, "seed_ci95": [-0.045, -0.015]},
        {"diff_mean": +0.002, "seed_ci95": [-0.010, +0.014]},
    )
    assert r_sign_fail["locked_reading_passed"] is False and r_sign_fail["code399_10k_sign_replicated_lt_0"] is False

    # 4. Verify boundary_token_indices tie/normal behavior
    ids, pts = boundary_token_indices(lambda s: [ord(c) for c in s], ["def f():\n", "    return 1\n"], allow_merge_tie=True)
    assert len(pts) == 2 and pts[-1] == len(ids) - 1

    print(
        f"PILLAR3_2FAM_BF16_SELF_TEST_OK r2_rec={r2_rec:.4f} "
        f"pass={r_pass['locked_reading_passed']} margin_fail={r_margin_fail['locked_reading_passed']} "
        f"ci_fail={r_ci_fail['locked_reading_passed']} sign_fail={r_sign_fail['locked_reading_passed']}",
        flush=True,
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--mode", choices=("extract", "train", "readout", "all"), default="all")
    ap.add_argument("--p3-dir", type=Path, default=Path.home() / "systemone" / "bench" / "archetypes" / "exp268_pillar3_scaleup")
    ap.add_argument("--results-dir", type=Path, default=None)
    ap.add_argument("--steps-list", type=str, default=",".join(str(x) for x in TARGET_STEPS))
    ap.add_argument("--seeds", type=str, default=",".join(str(x) for x in SEEDS))
    ap.add_argument(
        "--out-json",
        type=Path,
        default=SCRIPT_DIR.parent / "v4_reasoning_unlock" / "exploratory_pillar3_2fam_bf16_report.json",
    )
    args = ap.parse_args()

    if args.self_test:
        _self_test()
        return

    steps_list = [int(x) for x in args.steps_list.split(",") if x.strip()]
    seeds = [int(x) for x in args.seeds.split(",") if x.strip()]
    res_dir = args.results_dir or (args.p3_dir / "results_scaleup_base")

    if args.mode in ("extract", "all"):
        extract_and_pack_bf16(args.p3_dir)
    if args.mode in ("train", "all"):
        run_train_gpu(args.p3_dir, steps_list, seeds, out_json=(args.out_json if args.mode == "train" else None))
    if args.mode in ("readout", "all"):
        run_readout(args.p3_dir, res_dir, args.out_json, steps_list=steps_list, seeds=seeds)


if __name__ == "__main__":
    main()
