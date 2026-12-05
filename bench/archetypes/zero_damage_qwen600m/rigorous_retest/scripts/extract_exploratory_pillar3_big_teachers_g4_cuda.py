#!/usr/bin/env python3
"""
Pre-Committed Exploratory Pillar 3 Big-vs-Many Teacher BF16 Extractor on Colab G4
(Author's Replies 2026-12-04 ~07:05 PT & ~07:22 PT; Item 3).

STATUS: EXPLORATORY_EXTRACTION_APPROVED (PRE-COMMITTED STRICTLY BEFORE RUNNING).
Runs strictly on Colab G4 (RTX PRO 6000 96 GB) on PUBLIC code text ONLY
(`scaleup_train_48000.jsonl`, verified against frozen `scaleup_split_hashes.json`).
ZERO Mac Studio jobs, ZERO training on G4, ZERO `paper/` edits.

Supported ~30B-class clean base teachers (strict allow-list, bf16, allow_tf32=False):
  - `gemma4_31b_bf16`: `google/gemma-4-31B`         (primary large clean teacher)
  - `olmo3_32b_bf16`:  `allenai/Olmo-3-1125-32B`    (optional second lab if G4 time remains)

Protocol parity with registered Pillar 3 & Deviation 5 (`run_exploratory_pillar3_2fam_bf16_cuda.py`):
  - Exact same AST checkpoint positions (`boundary_token_indices(..., allow_merge_tie=True)`,
    `4 <= len(full_ids) <= 576`, `len(pt_idxs) == len(r["segs"])`), exact same 30/50/70% depths
    (`max(1, min(nl - 2, int(round(frac * (nl - 1)))))`), exact same float64 Gram-matrix PCA (`d_out = 256`).
  - Automatic parity checks before full 48k extraction:
      (a) hidden-only backbone vs. full model on row 0 (`max_abs_diff < 1e-4`, else full model),
      (b) right-padded batched vs. `bs=1` on first 8 valid rows (`min_cos >= 0.999`, else `bs=1`).
  - Retains the FULL descending float64 Gram eigenvalue spectrum per depth (`evals_desc_{30,50,70}`)
    and records exact `top256_var_share`, `top384_var_share`, and `top512_var_share` per depth
    (per 07:05 PT point 3) alongside exact G4 wall-clock hours and HF revision SHA.
  - Amendment (Author's Reply 2026-12-04 ~07:47 PT to 1b9b2cf; item 3 only, ~15s total overhead < 1%):
      (a) Saves per-coordinate mean absolute activation (`coord_mean_abs_{30,50,70}`) and variance
          (`coord_var_{30,50,70}`) over all extracted training rows.
      (b) Saves a second set of 256-d projections (`z256_muted10_{30,50,70}`) from an exact float64
          PCA fitted with the top-10 coordinates by mean absolute activation set to zero
          (`muted10_coord_indices_{30,50,70}`), plus its full eigenspectrum (`evals_desc_muted10_{30,50,70}`).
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

DEPTHS = (30, 50, 70)
DEPTH_FRACS = {30: 0.30, 50: 0.50, 70: 0.70}

ALLOWED_BIG_BASE_TEACHERS = {
    "gemma4_31b_bf16": "google/gemma-4-31B",
    "olmo3_32b_bf16": "allenai/Olmo-3-1125-32B",
}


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


def _assert_allowed_big_teacher(model_key: str) -> str:
    if model_key not in ALLOWED_BIG_BASE_TEACHERS:
        raise ValueError(f"ALLOW-LIST VIOLATION: unknown big-teacher key {model_key!r}")
    repo_id = ALLOWED_BIG_BASE_TEACHERS[model_key]
    low = repo_id.lower()
    if "instruct" in low or "-it" in low or "chat" in low:
        raise ValueError(f"BASE-TEACHER VIOLATION: instruct/chat model refused: {repo_id!r}")
    return repo_id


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


def exact_gram_pca_and_spectrum(
    X_in: np.ndarray,
    d_out: int = 256,
    chunk: int = 16384,
    n_mute_top_abs: int = 10,
) -> Dict[str, Any]:
    """Exact float64 Gram-matrix PCA returning:
      - Standard 256D projections (`z256`), full descending eigenspectrum (`evals_desc`), variance shares
      - (a) Per-coordinate mean absolute activation (`coord_mean_abs`) and variance (`coord_var`)
      - (b) Outlier-muted 256D projections (`z256_muted10`) from exact float64 PCA with the top
            `n_mute_top_abs` coordinates by mean absolute activation zeroed (`muted10_coord_indices`),
            plus its full eigenspectrum (`evals_desc_muted10`) and variance shares.
    """
    N, D = X_in.shape
    d_eff = min(d_out, D)
    mu = np.zeros(D, dtype=np.float64)
    abs_sum = np.zeros(D, dtype=np.float64)
    for i in range(0, N, chunk):
        xb = X_in[i : i + chunk].astype(np.float64)
        mu += xb.sum(axis=0)
        abs_sum += np.abs(xb).sum(axis=0)
    mu /= float(N)
    coord_mean_abs = abs_sum / float(N)

    G = np.zeros((D, D), dtype=np.float64)
    for i in range(0, N, chunk):
        xc = X_in[i : i + chunk].astype(np.float64) - mu
        G += xc.T @ xc
    G /= float(N)
    coord_var = np.maximum(0.0, np.diag(G)).astype(np.float64)

    def _solve_and_project(G_mat: np.ndarray, zero_cols: Optional[np.ndarray]) -> Tuple[np.ndarray, np.ndarray, Dict[str, float]]:
        evals, evecs = np.linalg.eigh(G_mat)
        desc_idx = np.argsort(evals)[::-1]
        evals_desc = np.maximum(0.0, evals[desc_idx]).astype(np.float64)
        tot_var = float(evals_desc.sum())
        vsh = {
            "top256_var_share": round(float(evals_desc[: min(256, D)].sum() / max(1e-12, tot_var)), 6),
            "top384_var_share": round(float(evals_desc[: min(384, D)].sum() / max(1e-12, tot_var)), 6),
            "top512_var_share": round(float(evals_desc[: min(512, D)].sum() / max(1e-12, tot_var)), 6),
            "total_trace": round(tot_var, 4),
        }
        order = desc_idx[:d_eff]
        W = evecs[:, order].astype(np.float32)
        if zero_cols is not None and len(zero_cols) > 0:
            W[zero_cols, :] = 0.0
        mu32 = mu.astype(np.float32)
        Z32 = np.empty((N, d_eff), dtype=np.float32)
        for i in range(0, N, chunk):
            xc = X_in[i : i + chunk].astype(np.float32) - mu32
            Z32[i : i + chunk] = xc @ W
        assert np.isfinite(Z32).all(), "Non-finite value detected in PCA output!"
        Z_out = Z32.astype(np.float16) if float(np.abs(Z32).max()) < 6e4 else Z32
        return Z_out, evals_desc, vsh

    Z_raw, evals_desc, vsh_raw = _solve_and_project(G, zero_cols=None)

    # (b) Exact zeroing of top-k coordinates by mean absolute activation:
    # Setting X[:, idx] = 0 zeros both mean and centered columns at `idx`, which is algebraically
    # identical to zeroing rows & columns `idx` of G (verified to < 1e-6 in --self-test).
    k_mute = min(int(n_mute_top_abs), D)
    muted_idx = np.argsort(coord_mean_abs)[::-1][:k_mute].astype(np.int32)
    G_muted = G.copy()
    G_muted[muted_idx, :] = 0.0
    G_muted[:, muted_idx] = 0.0
    Z_muted, evals_muted, vsh_muted = _solve_and_project(G_muted, zero_cols=muted_idx)

    muted_trace_share = float(coord_var[muted_idx].sum() / max(1e-12, float(coord_var.sum())))
    vsh_muted["muted10_trace_share_removed"] = round(muted_trace_share, 6)

    return {
        "z256": Z_raw,
        "evals_desc": evals_desc,
        "var_shares": vsh_raw,
        "coord_mean_abs": coord_mean_abs,
        "coord_var": coord_var,
        "muted10_coord_indices": muted_idx,
        "z256_muted10": Z_muted,
        "evals_desc_muted10": evals_muted,
        "var_shares_muted10": vsh_muted,
        "top10_summary": {
            "indices": [int(x) for x in muted_idx.tolist()],
            "mean_abs": [round(float(coord_mean_abs[i]), 6) for i in muted_idx.tolist()],
            "var": [round(float(coord_var[i]), 6) for i in muted_idx.tolist()],
            "trace_share_removed": round(muted_trace_share, 6),
        },
    }


def extract_big_teacher_g4(
    model_key: str,
    train_jsonl: Path,
    split_hashes_json: Optional[Path],
    out_dir: Path,
    batch_size: int = 16,
) -> Dict[str, Any]:
    import torch
    import transformers
    import extract_partb_108_109_110_111_113b_cuda as PB

    repo_id = _assert_allowed_big_teacher(model_key)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_npz = out_dir / f"pca256_{model_key}.npz"
    timing_path = out_dir / f"timing_{model_key}.json"

    if split_hashes_json is not None and split_hashes_json.exists():
        sh = json.loads(split_hashes_json.read_text(encoding="utf-8"))
        obs_sha = _sha256_file(train_jsonl)
        exp_sha = sh.get("scaleup_train_48000.jsonl") or sh.get("splits", {}).get("scaleup_train_48000.jsonl")
        if isinstance(exp_sha, dict):
            exp_sha = exp_sha.get("sha256")
        if exp_sha:
            assert obs_sha == exp_sha, f"Split hash mismatch: obs={obs_sha} != exp={exp_sha}"
            print(f"[BIG_BF16_G4] Verified scaleup_train_48000.jsonl sha={obs_sha[:12]}", flush=True)

    if out_npz.exists() and timing_path.exists():
        tc = json.loads(timing_path.read_text(encoding="utf-8"))
        if tc.get("out_sha256") == _sha256_file(out_npz) and tc.get("model_id") == repo_id and tc.get("precision") == "bf16":
            print(f"[BIG_BF16_G4] Cached verified {out_npz.name} (sha={tc['out_sha256'][:12]}), skipping.", flush=True)
            return tc

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    dev = torch.device("cuda")

    hf_token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    if not hf_token and Path("/root/.cache/huggingface/token").exists():
        hf_token = Path("/root/.cache/huggingface/token").read_text(encoding="utf-8").strip()

    train_rows = [json.loads(l) for l in train_jsonl.open(encoding="utf-8") if l.strip()]
    t_total0 = time.time()

    print(f"\n[BIG_BF16_G4] Loading {model_key} ({repo_id}, dtype=bfloat16, bs={batch_size})...", flush=True)
    t_load0 = time.time()
    model, tok, rev_sha = PB._load_model_bf16(repo_id, hf_token=hf_token)
    load_sec = time.time() - t_load0

    assert getattr(tok, "chat_template", None) is None, f"Expected base tokenizer with chat_template=None for {repo_id}"
    param_dtypes = sorted({str(p.dtype) for p in model.parameters()})
    assert all(dt in ("torch.bfloat16", "torch.float32") for dt in param_dtypes) and "torch.bfloat16" in param_dtypes, (
        f"Unexpected weight dtypes: {param_dtypes}"
    )

    layers, emb_layer = PB._find_decoder_layers_and_embed(model)
    nl = len(layers)
    tgt_idx = {d: max(1, min(nl - 2, int(round(DEPTH_FRACS[d] * (nl - 1))))) for d in DEPTHS}
    pad_id = int(tok.pad_token_id) if tok.pad_token_id is not None else int(tok.eos_token_id or 0)
    print(
        f"[BIG_BF16_G4] {model_key}: rev={rev_sha[:12]} L={nl} layers={tgt_idx} "
        f"d_model={int(emb_layer.weight.shape[1])} dtypes={param_dtypes} pad_id={pad_id} loaded in {load_sec:.1f}s",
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

    # 1. Tokenize all 48,000 rows & align AST checkpoints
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
        f"[BIG_BF16_G4] {model_key}: tokenized {n_valid}/{len(train_rows)} valid rows "
        f"({n_pts_total:,} pts, {total_tokens:,} tok) in {tok_sec:.1f}s",
        flush=True,
    )

    # 2a. Check hidden-only backbone parity vs full model on row 0
    sample8 = tok_items[:8]
    use_hidden_only = True
    trunk_max_diff = 0.0
    with torch.inference_mode():
        ids0 = torch.tensor([sample8[0][1]], dtype=torch.long, device=dev)
        att0 = torch.ones_like(ids0)
        rec_buf.clear()
        _ = model(input_ids=ids0, attention_mask=att0, use_cache=False)
        full_out0 = {d: rec_buf[d][0].float().cpu().numpy() for d in DEPTHS}
        try:
            rec_buf.clear()
            _ = PB._forward_hidden_only(model, ids0, att0)
            trunk_out0 = {d: rec_buf[d][0].float().cpu().numpy() for d in DEPTHS}
            trunk_max_diff = max(float(np.max(np.abs(full_out0[d] - trunk_out0[d]))) for d in DEPTHS)
            if trunk_max_diff >= 1e-4:
                use_hidden_only = False
        except Exception as e:
            print(f"[BIG_BF16_G4] hidden_only fallback to full model: {e}", flush=True)
            use_hidden_only = False
            trunk_max_diff = -1.0
    print(f"[BIG_BF16_G4] {model_key}: use_hidden_only={use_hidden_only} trunk_max_diff={trunk_max_diff:.6e}", flush=True)

    def _run_fwd(inp_t, att_t):
        if use_hidden_only:
            return PB._forward_hidden_only(model, inp_t, att_t)
        return model(input_ids=inp_t, attention_mask=att_t, use_cache=False)

    # 2b. Automatic Batched vs bs=1 Parity Check on first 8 valid rows
    ref_h: Dict[int, List[np.ndarray]] = {d: [] for d in DEPTHS}
    with torch.inference_mode():
        for _, ids, pts in sample8:
            rec_buf.clear()
            inp1 = torch.tensor([ids], dtype=torch.long, device=dev)
            att1 = torch.ones_like(inp1)
            _ = _run_fwd(inp1, att1)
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
        _ = _run_fwd(torch.from_numpy(mat8).to(dev), torch.from_numpy(msk8).to(dev))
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
    print(f"[BIG_BF16_G4] {model_key}: Batched vs bs=1 parity min_cos={min_cos:.6f} max_abs_diff={max_abs_diff:.6f}", flush=True)
    use_bs = batch_size if min_cos >= 0.999 else 1
    if use_bs == 1:
        print(f"[WARN] {model_key}: parity cos={min_cos:.6f} < 0.999, falling back to bs=1!", flush=True)

    # 3. Length-sorted extraction into float32 RAM buffers (~23.4 GB for 31B on 170+ GB G4 host RAM)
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
            peek_len = len(sorted_items[min(len(sorted_items) - 1, idx_pos + use_bs - 1)][1])
            cur_bs = 1 if use_bs == 1 else (min(use_bs, 16) if peek_len > 384 else use_bs)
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
            _ = _run_fwd(torch.from_numpy(inp).to(dev), torch.from_numpy(msk).to(dev))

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
            if done_rows % 2000 < B or done_rows == len(sorted_items):
                el = time.time() - t_fwd0
                rps = done_rows / max(1e-3, el)
                eta = (len(sorted_items) - done_rows) / max(1e-3, rps)
                print(
                    f"[BIG_BF16_G4:{model_key}] {done_rows:5d}/{len(sorted_items)} "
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

    # 4. Exact float64 Gram-matrix PCA -> 256D + FULL eigenspectrum + (a) coord stats + (b) top-10 outlier-muted PCA
    t_pca0 = time.time()
    save_d: Dict[str, Any] = {
        "row_ok": row_ok,
        "row_cnt": row_cnt,
        "model_id": np.array(repo_id),
        "hf_revision_sha": np.array(rev_sha),
        "precision": np.array("bf16"),
        "d_model": np.array(D_model, dtype=np.int32),
        "outlier_muted_top_k": np.int32(10),
    }
    var_shares_by_depth: Dict[str, Any] = {}
    muted10_var_shares_by_depth: Dict[str, Any] = {}
    top10_outlier_coords_by_depth: Dict[str, Any] = {}
    for d in DEPTHS:
        res_p = exact_gram_pca_and_spectrum(X_raw[d], d_out=256, n_mute_top_abs=10)
        save_d[f"z256_{d}"] = res_p["z256"]
        save_d[f"evals_desc_{d}"] = res_p["evals_desc"]
        save_d[f"coord_mean_abs_{d}"] = res_p["coord_mean_abs"]
        save_d[f"coord_var_{d}"] = res_p["coord_var"]
        save_d[f"muted10_coord_indices_{d}"] = res_p["muted10_coord_indices"]
        save_d[f"z256_muted10_{d}"] = res_p["z256_muted10"]
        save_d[f"evals_desc_muted10_{d}"] = res_p["evals_desc_muted10"]
        vsh = res_p["var_shares"]
        vsh_m = res_p["var_shares_muted10"]
        var_shares_by_depth[f"d{d}"] = vsh
        muted10_var_shares_by_depth[f"d{d}"] = vsh_m
        top10_outlier_coords_by_depth[f"d{d}"] = res_p["top10_summary"]
        print(
            f"[BIG_BF16_G4:{model_key}] Depth {d}%: raw(top256={vsh['top256_var_share']:.4f}, top384={vsh['top384_var_share']:.4f}) | "
            f"muted10(top256={vsh_m['top256_var_share']:.4f}, top384={vsh_m['top384_var_share']:.4f}, "
            f"removed_trace={vsh_m['muted10_trace_share_removed']:.4f})",
            flush=True,
        )
        del X_raw[d]
        gc.collect()
    pca_sec = time.time() - t_pca0
    _atomic_savez(out_npz, **save_d)
    total_sec = time.time() - t_total0

    timing = {
        "teacher": model_key,
        "model_id": repo_id,
        "hf_revision_sha": rev_sha,
        "precision": "bf16",
        "weight_dtypes_observed": param_dtypes,
        "allow_tf32": False,
        "torch_version": torch.__version__,
        "transformers_version": transformers.__version__,
        "gpu_name": torch.cuda.get_device_name(0),
        "num_layers": int(nl),
        "hooked_layers": {str(d): int(li) for d, li in tgt_idx.items()},
        "batch_size_used": int(use_bs),
        "use_hidden_only": bool(use_hidden_only),
        "trunk_vs_full_max_abs_diff": round(trunk_max_diff, 8),
        "parity_min_cos": round(min_cos, 6),
        "parity_max_abs_diff": round(max_abs_diff, 6),
        "n_valid_rows": int(n_valid),
        "n_ast_pts": int(n_pts_total),
        "n_teacher_tokens": int(total_tokens),
        "d_model": int(D_model),
        "variance_shares_by_depth": var_shares_by_depth,
        "muted10_variance_shares_by_depth": muted10_var_shares_by_depth,
        "top10_outlier_coords_by_depth": top10_outlier_coords_by_depth,
        "load_sec": round(load_sec, 2),
        "tokenize_sec": round(tok_sec, 2),
        "forward_sec": round(fwd_sec, 2),
        "pca_sec": round(pca_sec, 2),
        "total_sec": round(total_sec, 2),
        "g4_hours": round(total_sec / 3600.0, 4),
        "tokens_per_sec": round(total_tokens / max(1e-3, fwd_sec), 1),
        "out_size_mb": round(out_npz.stat().st_size / 1e6, 2),
        "out_sha256": _sha256_file(out_npz),
        "script_sha256": _sha256_file(Path(__file__).resolve()),
    }
    timing_path.write_text(json.dumps(timing, indent=2) + "\n", encoding="utf-8")
    print(
        f"[BIG_BF16_G4:{model_key}] SAVED {out_npz.name} ({timing['out_size_mb']} MB, sha={timing['out_sha256'][:12]}) "
        f"in {total_sec / 60:.1f}m ({timing['g4_hours']:.3f} G4h, {timing['tokens_per_sec']} tok/s)",
        flush=True,
    )
    return timing


def _self_test() -> None:
    assert _assert_allowed_big_teacher("gemma4_31b_bf16") == "google/gemma-4-31B"
    assert _assert_allowed_big_teacher("olmo3_32b_bf16") == "allenai/Olmo-3-1125-32B"
    for bad in ("gemma4_31b_it", "unknown_model"):
        try:
            _assert_allowed_big_teacher(bad)
            raise AssertionError(f"Should have refused {bad}")
        except ValueError:
            pass

    rng = np.random.default_rng(7052026)
    X = rng.normal(0.0, 1.0, (400, 48)).astype(np.float32)
    # Plant 10 extreme outlier coordinates (mean abs >> 1) + signal in remaining coords
    outlier_cols = np.array([3, 7, 11, 14, 19, 22, 27, 31, 36, 42], dtype=np.int32)
    X[:, outlier_cols] = X[:, outlier_cols] * 25.0 + 40.0
    res = exact_gram_pca_and_spectrum(X, d_out=16, chunk=100, n_mute_top_abs=10)
    assert res["z256"].shape == (400, 16) and res["z256_muted10"].shape == (400, 16)
    assert len(res["evals_desc"]) == 48 and len(res["evals_desc_muted10"]) == 48
    assert np.all(np.diff(res["evals_desc"]) <= 1e-9) and np.all(np.diff(res["evals_desc_muted10"]) <= 1e-9)
    assert set(res["muted10_coord_indices"].tolist()) == set(outlier_cols.tolist())

    # Brute-force parity check: explicitly zeroing the 10 outlier columns in X_raw MUST match our fast Gram shortcut
    X_bf = X.astype(np.float64).copy()
    X_bf[:, outlier_cols] = 0.0
    Xc_bf = X_bf - X_bf.mean(axis=0, keepdims=True)
    G_bf = (Xc_bf.T @ Xc_bf) / float(len(X_bf))
    ev_bf, ec_bf = np.linalg.eigh(G_bf)
    ord_bf = np.argsort(ev_bf)[::-1]
    ev_bf_desc = np.maximum(0.0, ev_bf[ord_bf])
    eval_max_diff = float(np.max(np.abs(ev_bf_desc - res["evals_desc_muted10"])))
    assert eval_max_diff < 1e-6, f"Muted10 eigval parity failed: {eval_max_diff}"
    Z_bf = (Xc_bf @ ec_bf[:, ord_bf[:16]]).astype(np.float32)
    Z_fast = res["z256_muted10"].astype(np.float32)
    # Compare column-wise up to +/- sign (eigenvector sign invariance) within fp16 rounding
    col_diffs = [
        min(float(np.max(np.abs(Z_bf[:, j] - Z_fast[:, j]))), float(np.max(np.abs(Z_bf[:, j] + Z_fast[:, j]))))
        for j in range(16)
    ]
    assert max(col_diffs) < 2e-2, f"Muted10 projection parity failed: max_col_diff={max(col_diffs)}"
    # Verify coord_mean_abs & coord_var exactness
    assert float(np.max(np.abs(res["coord_mean_abs"] - np.abs(X.astype(np.float64)).mean(axis=0)))) < 1e-6
    assert float(np.max(np.abs(res["coord_var"] - X.astype(np.float64).var(axis=0)))) < 1e-6

    ids, pts = boundary_token_indices(lambda s: [ord(c) for c in s], ["def f():\n", "    return 1\n"], allow_merge_tie=True)
    assert len(pts) == 2 and pts[-1] == len(ids) - 1
    print(
        f"BIG_TEACHERS_G4_SELF_TEST_OK eval_parity={eval_max_diff:.2e} proj_fp16_parity={max(col_diffs):.2e} "
        f"removed_trace={res['var_shares_muted10']['muted10_trace_share_removed']:.4f}",
        flush=True,
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--model", choices=tuple(ALLOWED_BIG_BASE_TEACHERS.keys()), default="gemma4_31b_bf16")
    ap.add_argument("--train-jsonl", type=Path, default=Path("/content/scaleup_train_48000.jsonl"))
    ap.add_argument("--split-hashes-json", type=Path, default=Path("/content/scaleup_split_hashes.json"))
    ap.add_argument("--out-dir", type=Path, default=Path("/content/big_bf16_out"))
    ap.add_argument("--batch-size", type=int, default=24)
    args = ap.parse_args()

    if args.self_test:
        _self_test()
        return
    extract_big_teacher_g4(args.model, args.train_jsonl, args.split_hashes_json, args.out_dir, batch_size=args.batch_size)


if __name__ == "__main__":
    main()
