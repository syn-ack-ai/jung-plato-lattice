"""Batched 3-Family BASE-Teacher Extraction + Exact 256D PCA & GPA/Llama Target Builder
for the Pre-Registered Pillar 3 From-Scratch Scale-Up (`prereg_pillar3_scaleup.md`, Deviation 1).

Per Deviation 1 (2026-12-01 07:20 PT, base-teacher rule), runs strictly ONE 4-bit MLX BASE model
at a time on Apple Silicon (`128 GB` RAM, `< 2 GB` disk!):
  1. `llama31_8b_base`:  `mlx-community/Meta-Llama-3.1-8B-4bit`  (`bs=16`, base `meta-llama/Llama-3.1-8B`)
  2. `mistral7b_base`:   `mlx-community/Mistral-7B-v0.3-4bit`    (`bs=16`, base `mistralai/Mistral-7B-v0.3`)
  3. `gemma4_31b_base`:  `mlx-community/gemma-4-31b-4bit`        (`bs=8`,  base `google/gemma-4-31B`)

Key engineering guarantees:
  - Hard base-teacher refusal assert: refuses any model path containing `instruct` or `-it`.
  - Length-sorted right-padded dynamic batching: in causal attention with RoPE, right-padding
    cannot affect any valid position `t < seq_len`. Verified automatically on the first 8 rows
    of EVERY model (`batched vs bs=1` cosine similarity > 0.999) before full extraction!
  - Exact Gram-matrix PCA (`(X - mu)^T (X - mu)` is only `d_model x d_model <= 5376 x 5376`,
    solved in <2s in float64!) projects `~360k` checkpoints straight to `d_out = 256` (`fp16`,
    only ~550 MB per teacher on disk — zero disk bloat!).
  - Records exact wall-clock extraction & PCA/GPA seconds in `extract_timing_mlx_base.json` for
    Pre-Registration Item 5 compute accounting!
  - After all 3 teachers finish, fits 10-iteration Generalized Procrustes Analysis (`GPA_3F`)
    on the exact shared-valid rows and packs `targets_scaleup_48k_base_gpa_and_llama.npz` containing:
      * Qwen3 token IDs & AST checkpoint offsets for `scaleup_train_48000`, `fresh_code_val_500`,
        and `fresh_code_vault_1000`
      * `gpa3_{30,50,70}_tr`  (3-family base GPA consensus targets, float16)
      * `llama_{30,50,70}_tr` (Llama 3.1 8B base single-teacher targets, float16 — exact same 256D!)
      * `base_teachers_only=True` and `teacher_models_json` metadata for downstream refusal checks.
"""
import argparse
import gc
import hashlib
import json
import os
from pathlib import Path
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
CACHE = ROOT / "cache_base"
CACHE.mkdir(parents=True, exist_ok=True)
EXP258 = ROOT.parent / "exp258_code_lattice"
if str(EXP258) not in sys.path:
    sys.path.insert(0, str(EXP258))

import extract_and_align_code_lattice as cl  # noqa: E402

DEPTHS = (30, 50, 70)
DEPTH_FRACS = {30: 0.30, 50: 0.50, 70: 0.70}

ALLOWED_BASE_TEACHER_REPOS = {
    "google/gemma-4-31B": None,
    "meta-llama/Llama-3.1-8B": None,
    "mistralai/Mistral-7B-v0.3": None,
    "Qwen/Qwen3-8B-Base": None,
    "mlx-community/gemma-4-31b-4bit": "e236b3eb2f9567ded5875cfa89f1666afa1acbf1",
    "mlx-community/Meta-Llama-3.1-8B-4bit": "c95a5b8ed0cf27f85f2a25021eeedc5d2266ec8a",
    "mlx-community/Mistral-7B-v0.3-4bit": "5e8b40756eaa1cb5131715937c77107b4421c3a5",
}

TEACHERS = [
    ("llama31_8b_base", "mlx-community/Meta-Llama-3.1-8B-4bit", "c95a5b8ed0cf27f85f2a25021eeedc5d2266ec8a", 16),
    ("mistral7b_base",  "mlx-community/Mistral-7B-v0.3-4bit",   "5e8b40756eaa1cb5131715937c77107b4421c3a5", 16),
    ("gemma4_31b_base", "mlx-community/gemma-4-31b-4bit",       "e236b3eb2f9567ded5875cfa89f1666afa1acbf1",  8),
]


def _assert_allowed_base_teacher(model_path: str, revision: str | None = None) -> None:
    if model_path not in ALLOWED_BASE_TEACHER_REPOS:
        raise ValueError(f"ALLOW-LIST VIOLATION: teacher repo not in base allow-list: {model_path!r}")
    pinned = ALLOWED_BASE_TEACHER_REPOS[model_path]
    if pinned is not None and revision != pinned:
        raise ValueError(f"ALLOW-LIST VIOLATION: {model_path} requires pinned revision {pinned}, got {revision!r}")


def _verify_observed_hf_cache_snapshot(model_path: str, pinned_revision: str, hf_hub_cache: Path | None = None) -> dict:
    """Read the actual snapshot commit hash(es) on disk in the local Hugging Face hub cache,
    assert that the observed snapshot actually used matches `pinned_revision`, and return the observed metadata."""
    _assert_allowed_base_teacher(model_path, pinned_revision)
    if hf_hub_cache is None:
        hf_home = Path(os.environ.get("HF_HOME", str(Path.home() / ".cache" / "huggingface")))
        hf_hub_cache = Path(os.environ.get("HUGGINGFACE_HUB_CACHE", str(hf_home / "hub")))
    repo_dir = hf_hub_cache / f"models--{model_path.replace('/', '--')}"
    snap_dir = repo_dir / "snapshots"
    if not snap_dir.is_dir():
        raise FileNotFoundError(f"Local HF cache missing snapshots dir for {model_path}: {snap_dir}")
    observed_snaps = sorted([p.name for p in snap_dir.iterdir() if p.is_dir()])
    refs_main_p = repo_dir / "refs" / "main"
    refs_main = refs_main_p.read_text(encoding="utf-8").strip() if refs_main_p.exists() else None
    if pinned_revision not in observed_snaps:
        raise AssertionError(
            f"OBSERVED HF SNAPSHOT MISMATCH for {model_path}: pinned={pinned_revision} not in local snapshots={observed_snaps}"
        )
    if len(observed_snaps) != 1:
        raise AssertionError(
            f"AMBIGUOUS LOCAL HF SNAPSHOTS for {model_path}: expected single snapshot [{pinned_revision}], found {observed_snaps}"
        )
    if refs_main is not None and refs_main != pinned_revision:
        raise AssertionError(
            f"HF CACHE refs/main MISMATCH for {model_path}: refs/main={refs_main} != pinned={pinned_revision}"
        )
    return {
        "model_path": model_path,
        "observed_snapshot_sha": observed_snaps[0],
        "observed_refs_main_sha": refs_main,
        "pinned_revision": pinned_revision,
        "verified_equal_to_pinned": True,
    }


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


for _k, _m, _rev, _ in TEACHERS:
    _assert_allowed_base_teacher(_m, _rev)


def exact_gram_pca_256(X_in: np.ndarray, d_out: int = 256, chunk: int = 16384):
    """Exact PCA via chunked float64 Gram matrix (immune to fp16 overflow in Gemma 4 31B!)."""
    N, D = X_in.shape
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
    order = np.argsort(evals)[::-1][:d_out]
    W = evecs[:, order].astype(np.float32)  # (D, 256)
    mu32 = mu.astype(np.float32)

    Z32 = np.empty((N, d_out), dtype=np.float32)
    for i in range(0, N, chunk):
        xc = X_in[i : i + chunk].astype(np.float32) - mu32
        Z32[i : i + chunk] = xc @ W
    assert np.isfinite(Z32).all(), "Non-finite value detected in PCA output!"
    # Standardize per-dim unit scale safely before fp16 pack? No — keep exact variance for GPA,
    # only fall back to float32 if abs max >= 6e4 (or divide by constant scalar if needed).
    Z_out = Z32.astype(np.float16) if float(np.abs(Z32).max()) < 6e4 else Z32
    return Z_out, mu32, W


def extract_one_teacher(key: str, model_path: str, revision: str, batch_size: int):
    _assert_allowed_base_teacher(model_path, revision)
    out_npz = CACHE / f"pca256_{key}.npz"
    timing_path = CACHE / f"timing_{key}.json"
    if out_npz.exists() and timing_path.exists():
        print(f"[SCALEUP_MLX] Cached {out_npz.name}, skipping.", flush=True)
        return json.loads(timing_path.read_text())

    train_rows = [json.loads(l) for l in open(DATA / "scaleup_train_48000.jsonl") if l.strip()]
    t_total0 = time.time()

    import mlx.core as mx
    from mlx_lm import load

    mx.set_cache_limit(4 << 30)
    print(f"\n[SCALEUP_MLX] Loading {key} ({model_path}@{revision[:12]}, bs={batch_size})...", flush=True)
    t_load0 = time.time()
    model, tok = load(model_path, revision=revision)
    load_sec = time.time() - t_load0

    layers = cl._find_layers(model)
    nl = len(layers)
    tgt_idx = {d: max(1, min(nl - 2, int(round(DEPTH_FRACS[d] * (nl - 1))))) for d in DEPTHS}
    blk_to_depth = {id(layers[li]): d for d, li in tgt_idx.items()}
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else (tok.eos_token_id or 0)
    print(f"[SCALEUP_MLX] {key}: L={nl}, layers={tgt_idx}, pad_id={pad_id}, loaded in {load_sec:.1f}s", flush=True)

    rec_buf = {}
    patched = {}
    for blk in layers:
        cls = type(blk)
        if cls not in patched:
            orig = cls.__call__
            patched[cls] = orig

            def make_hook(orig_fn):
                def hooked(self, *a, **k):
                    out = orig_fn(self, *a, **k)
                    d_hit = blk_to_depth.get(id(self))
                    if d_hit is not None:
                        h = out[0] if isinstance(out, tuple) else out
                        rec_buf[d_hit] = h  # keep full (B, T, D)!
                    return out
                return hooked

            cls.__call__ = make_hook(orig)

    enc_fn = lambda s: cl._text_ids_mlx(tok, s)

    # 1. Pre-tokenize all 48,000 rows & verify valid AST boundaries
    t_tok0 = time.time()
    tok_items = []  # (orig_idx, full_ids, pt_idxs)
    row_ok = np.zeros(len(train_rows), dtype=bool)
    row_cnt = np.zeros(len(train_rows), dtype=np.int32)
    total_tokens = 0
    for idx, r in enumerate(train_rows):
        full_ids, pt_idxs = cl.boundary_token_indices(enc_fn, r["segs"], allow_merge_tie=True)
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
        f"[SCALEUP_MLX] {key}: tokenized {n_valid}/{len(train_rows)} valid rows "
        f"({n_pts_total:,} pts, {total_tokens:,} tok) in {tok_sec:.1f}s",
        flush=True,
    )

    # 2. Automatic Batched-vs-Single Parity Unit Test on first 8 valid rows!
    sample8 = tok_items[:8]
    ref_h = {d: [] for d in DEPTHS}
    for _, ids, pts in sample8:
        rec_buf.clear()
        _ = model(mx.array([ids]))
        for d in DEPTHS:
            v = rec_buf[d][0, mx.array(pts)].astype(mx.float32)
            mx.eval(v)
            ref_h[d].append(np.array(v))
    max_len8 = max(len(x[1]) for x in sample8)
    mat8 = np.full((len(sample8), max_len8), pad_id, dtype=np.int32)
    for bi, (_, ids, _) in enumerate(sample8):
        mat8[bi, : len(ids)] = ids
    rec_buf.clear()
    _ = model(mx.array(mat8))
    min_cos = 1.0
    for d in DEPTHS:
        hb = rec_buf[d].astype(mx.float32)
        mx.eval(hb)
        hb_np = np.array(hb)
        for bi, (_, _, pts) in enumerate(sample8):
            a = ref_h[d][bi]
            b = hb_np[bi, pts]
            cos = float(np.mean(np.sum(a * b, axis=-1) / (np.linalg.norm(a, axis=-1) * np.linalg.norm(b, axis=-1) + 1e-12)))
            min_cos = min(min_cos, cos)
    print(f"[SCALEUP_MLX] {key}: Batched vs bs=1 parity check min_cos={min_cos:.6f}", flush=True)
    use_bs = batch_size if min_cos >= 0.999 else 1
    if use_bs == 1:
        print(f"[WARN] {key}: batched parity cos={min_cos:.6f} < 0.999 (likely non-causal/sliding mask), falling back to bs=1!", flush=True)

    # 3. Sort by token length for minimal padding waste, extract into pre-allocated float32 buffers
    #    (avoids fp16 overflow > 65504 in Gemma 4 31B outlier channels; ~18-23 GB out of 128 GB RAM)!
    pt_offsets = np.zeros(len(train_rows) + 1, dtype=np.int64)
    np.cumsum(row_cnt, out=pt_offsets[1:])
    D_model = ref_h[DEPTHS[0]][0].shape[1]
    X_raw = {d: np.empty((n_pts_total, D_model), dtype=np.float32) for d in DEPTHS}

    sorted_items = sorted(tok_items, key=lambda x: len(x[1]))
    t_fwd0 = time.time()
    done_rows = 0
    for b_start in range(0, len(sorted_items), use_bs):
        chunk = sorted_items[b_start : b_start + use_bs]
        B = len(chunk)
        ml = max(len(x[1]) for x in chunk)
        inp = np.full((B, ml), pad_id, dtype=np.int32)
        for bi, (_, ids, _) in enumerate(chunk):
            inp[bi, : len(ids)] = ids
        rec_buf.clear()
        _ = model(mx.array(inp))

        # Gather ONLY the exact AST checkpoint positions in MLX before moving to numpy!
        b_idx_list, t_idx_list, slices_meta = [], [], []
        cur_p = 0
        for bi, (orig_idx, _, pts) in enumerate(chunk):
            for p in pts:
                b_idx_list.append(bi)
                t_idx_list.append(p)
            slices_meta.append((orig_idx, cur_p, cur_p + len(pts)))
            cur_p += len(pts)
        b_mx = mx.array(b_idx_list, dtype=mx.int32)
        t_mx = mx.array(t_idx_list, dtype=mx.int32)

        gathered = {}
        eval_list = []
        for d in DEPTHS:
            gd = rec_buf[d][b_mx, t_mx].astype(mx.float32)
            gathered[d] = gd
            eval_list.append(gd)
        mx.eval(*eval_list)
        rec_buf.clear()

        for d in DEPTHS:
            arr = np.array(gathered[d], dtype=np.float32)
            buf = X_raw[d]
            for orig_idx, s0, s1 in slices_meta:
                p0, p1 = int(pt_offsets[orig_idx]), int(pt_offsets[orig_idx + 1])
                buf[p0:p1] = arr[s0:s1]

        done_rows += B
        if done_rows % (use_bs * 100) < use_bs or done_rows == len(sorted_items):
            el = time.time() - t_fwd0
            rps = done_rows / max(1e-3, el)
            eta = (len(sorted_items) - done_rows) / max(1e-3, rps)
            print(
                f"[SCALEUP_MLX:{key}] {done_rows:5d}/{len(sorted_items)} "
                f"({100*done_rows/len(sorted_items):5.1f}%) | {rps:5.1f} fn/s | elapsed={el/60:4.1f}m ETA={eta/60:4.1f}m",
                flush=True,
            )
            mx.clear_cache()

    fwd_sec = time.time() - t_fwd0

    # Restore hooks and free MLX model BEFORE PCA!
    for cls, orig in patched.items():
        cls.__call__ = orig
    del model, tok, rec_buf
    gc.collect()
    mx.clear_cache()

    # 4. Exact Gram-matrix PCA -> 256D fp16 (~550 MB total on disk!)
    t_pca0 = time.time()
    save_d = {"row_ok": row_ok, "row_cnt": row_cnt, "model_path": np.array(model_path), "d_model": np.array(D_model)}
    for d in DEPTHS:
        Z, _, _ = exact_gram_pca_256(X_raw[d], d_out=256)
        save_d[f"z256_{d}"] = Z
        del X_raw[d]
        gc.collect()
    pca_sec = time.time() - t_pca0
    cl._atomic_savez(out_npz, **save_d)
    total_sec = time.time() - t_total0

    timing = {
        "teacher": key,
        "model_path": model_path,
        "pinned_revision": revision,
        "batch_size_used": use_bs,
        "parity_min_cos": round(min_cos, 6),
        "n_valid_rows": n_valid,
        "n_ast_pts": n_pts_total,
        "n_teacher_tokens": total_tokens,
        "d_model": int(D_model),
        "load_sec": round(load_sec, 2),
        "tokenize_sec": round(tok_sec, 2),
        "forward_sec": round(fwd_sec, 2),
        "pca_sec": round(pca_sec, 2),
        "total_sec": round(total_sec, 2),
        "tokens_per_sec": round(total_tokens / max(1e-3, fwd_sec), 1),
        "out_size_mb": round(out_npz.stat().st_size / 1e6, 2),
    }
    timing_path.write_text(json.dumps(timing, indent=2))
    print(f"[SCALEUP_MLX:{key}] SAVED {out_npz.name} ({timing['out_size_mb']} MB) in {total_sec/60:.1f}m ({timing['tokens_per_sec']} tok/s)!", flush=True)
    return timing


def fit_and_pack_targets():
    """Fit 10-iteration GPA_3F consensus + pack Llama-only + Qwen3 tokenized train/val/vault!"""
    t0 = time.time()
    from transformers import AutoTokenizer

    qtok = AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B")
    q_enc = lambda s: qtok.encode(s, add_special_tokens=False)

    train_rows = [json.loads(l) for l in open(DATA / "scaleup_train_48000.jsonl") if l.strip()]
    val_rows = [json.loads(l) for l in open(DATA / "fresh_code_val_500.jsonl") if l.strip()]
    vault_rows = [json.loads(l) for l in open(DATA / "fresh_code_vault_1000.jsonl") if l.strip()]

    tkeys = [k for k, _, _, _ in TEACHERS]
    raw = {k: dict(np.load(CACHE / f"pca256_{k}.npz", allow_pickle=True)) for k in tkeys}
    observed_hf_snapshots = {}
    for k, mpath, rev, _ in TEACHERS:
        _assert_allowed_base_teacher(mpath, rev)
        stored_m = str(raw[k]["model_path"].item())
        assert stored_m == mpath, f"Cached {k} model mismatch: expected {mpath}, got {stored_m}"
        obs = _verify_observed_hf_cache_snapshot(mpath, rev)
        observed_hf_snapshots[k] = obs
        print(f"[PACK] Verified observed local HF cache snapshot for {k}: {obs['observed_snapshot_sha']} == pinned {rev}", flush=True)

    # Build shared-valid keep mask across all 3 teachers + Qwen3 tokenizer
    keep = np.zeros(len(train_rows), dtype=bool)
    tr_ids_l, tr_pts_l, tr_ids_o, tr_pts_o = [], [], [0], [0]
    for i, r in enumerate(train_rows):
        ns = len(r["segs"])
        ok_m = all(bool(raw[k]["row_ok"][i]) and int(raw[k]["row_cnt"][i]) == ns for k in tkeys)
        if not ok_m:
            continue
        q_ids, q_pts = cl.boundary_token_indices(q_enc, r["segs"], allow_merge_tie=True)
        if 8 <= len(q_ids) <= 512 and len(q_pts) == ns:
            keep[i] = True
            tr_ids_l.extend(q_ids)
            tr_pts_l.extend(q_pts)
            tr_ids_o.append(len(tr_ids_l))
            tr_pts_o.append(len(tr_pts_l))

    def pack_eval_split(rows):
        il, pl, io, po = [], [], [0], [0]
        for r in rows:
            q_ids, q_pts = cl.boundary_token_indices(q_enc, r["segs"], allow_merge_tie=True)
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
        f"[PACK] Aligned train={int(keep.sum())}/{len(train_rows)} ({len(tr_pts_l):,} pts), "
        f"val={len(val_rows)}, vault={len(vault_rows)}",
        flush=True,
    )

    pack = dict(
        base_teachers_only=np.array(True),
        scaleup_deviation_id=np.array("deviation_1_2_2026-12-01_base_teachers_allowlist"),
        teacher_models_json=np.array(json.dumps({k: m for k, m, _, _ in TEACHERS})),
        teacher_revisions_json=np.array(json.dumps({k: observed_hf_snapshots[k]["observed_snapshot_sha"] for k in tkeys})),
        observed_hf_cache_snapshots_json=np.array(json.dumps(observed_hf_snapshots)),
        tr_keep_mask=keep,
        tr_ids_flat=np.array(tr_ids_l, dtype=np.int32),
        tr_ids_off=np.array(tr_ids_o, dtype=np.int64),
        tr_pts_flat=np.array(tr_pts_l, dtype=np.int32),
        tr_pts_off=np.array(tr_pts_o, dtype=np.int64),
        val_ids_flat=val_if, val_ids_off=val_io, val_pts_flat=val_pf, val_pts_off=val_po,
        vault_ids_flat=vlt_if, vault_ids_off=vlt_io, vault_pts_flat=vlt_pf, vault_pts_off=vlt_po,
    )

    t_gpa0 = time.time()
    for dep in DEPTHS:
        views = []
        for k in tkeys:
            z = cl._slice_keep(raw[k][f"z256_{dep}"], raw[k]["row_cnt"], raw[k]["row_ok"], keep).astype(np.float32)
            views.append(z)
        # Save exact Llama-only 256D targets (index 0 = llama31_8b_base)
        pack[f"llama_{dep}_tr"] = views[0].astype(np.float16)
        # 10-iteration exact GPA consensus across [Llama 3.1 8B Base, Mistral 7B v0.3 Base, Gemma 4 31B Base]
        gpa_tr, _ = cl.gpa_consensus(views, [v[:4] for v in views], n_iters=10)
        pack[f"gpa3_{dep}_tr"] = gpa_tr.astype(np.float16)
        print(f"[PACK] Depth {dep}%: fitted BASE GPA_3F + Llama-base-only ({gpa_tr.shape})", flush=True)
        del views, gpa_tr
        gc.collect()
    gpa_sec = time.time() - t_gpa0

    out_npz = ROOT / "targets_scaleup_48k_base_gpa_and_llama.npz"
    cl._atomic_savez(out_npz, **pack)
    pack_sha = _file_sha256(out_npz)
    timings = {k: json.loads((CACHE / f"timing_{k}.json").read_text()) for k in tkeys}
    summary = {
        "deviation_id": "deviation_1_2_2026-12-01_base_teachers_allowlist",
        "base_teachers_only": True,
        "observed_hf_cache_snapshots": observed_hf_snapshots,
        "pack_filename": out_npz.name,
        "pack_sha256": pack_sha,
        "n_aligned_train_fns": int(keep.sum()),
        "n_aligned_train_pts": int(len(tr_pts_l)),
        "n_val_fns": len(val_rows),
        "n_vault_fns": len(vault_rows),
        "gpa_fit_sec": round(gpa_sec, 2),
        "total_pack_sec": round(time.time() - t0, 2),
        "pack_size_mb": round(out_npz.stat().st_size / 1e6, 2),
        "teachers": timings,
        "sum_3teacher_extract_sec": round(sum(t["total_sec"] for t in timings.values()) + gpa_sec, 2),
        "llama_only_extract_sec": round(timings["llama31_8b_base"]["total_sec"], 2),
    }
    (ROOT / "extract_timing_mlx_base.json").write_text(json.dumps(summary, indent=2))
    print(f"[PACK] ALL DONE! Saved {out_npz.name} (sha={pack_sha[:12]}, {summary['pack_size_mb']} MB), 3-base-teacher total={summary['sum_3teacher_extract_sec']/60:.1f}m!", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="", help="Optional comma-separated teacher keys or 'pack'")
    args = ap.parse_args()
    only = [x.strip() for x in args.only.split(",") if x.strip()] if args.only else None

    for key, mpath, rev, bs in TEACHERS:
        if only is None or key in only:
            extract_one_teacher(key, mpath, rev, bs)
    if only is None or "pack" in only:
        fit_and_pack_targets()


if __name__ == "__main__":
    main()
