"""Extract 5-Family All-4 Depth-22% (Block 6 of 28) Targets via Exact Same MLX Pipeline as `targets_all4_myth_bible_torah_logic_5fam_gcca_gpa.npz`.

Extracts exact logical visit `int(round(0.22 * (n_visits - 1)))` across the 5 consensus teachers:
  gemma4_31b, qwen38_27b, inkling2_mini, llama31_8b, mistral7b
on the EXACT 4,907 aligned All-4 passages (`all4_myth_bible_torah_logic_aligned_train.jsonl`, 32,107 checkpoints),
projects each teacher to 256D PCA, fits identical whitened 5-family GCCA (`reg=0.05, d_out=256`), and saves
`all4_depth22_targets.npz` (`myth5_gcca_22_tr`, `single_mistral7b_22_tr`, `single_llama31_8b_22_tr`).
"""
import gc
import json
import os
from pathlib import Path
import sys
import time

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[5]
SYS_ROOT = Path(os.environ.get("SYSTEMONE_ROOT", str(REPO_ROOT.parent)))
E258_DIR = SYS_ROOT / "exp258_code_lattice"
E264_DIR = SYS_ROOT / "exp264_world_myth_jung"
E266_DIR = SYS_ROOT / "exp266_formal_logic"
CACHE_DIR = E266_DIR / "cache_depth22"
CACHE_DIR.mkdir(parents=True, exist_ok=True)

for p in (str(E258_DIR), str(E264_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

import extract_and_align_code_lattice as cl  # noqa: E402
import extract_world_myth_5fam_mlx as e264  # noqa: E402

TEACHERS_5 = ("inkling2_mini", "llama31_8b", "mistral7b", "gemma4_31b", "qwen38_27b")
DEPTH_FRAC = 0.22


def extract_teacher_depth22(key: str, rows: list):
    out_npz = CACHE_DIR / f"raw_all4_d22_{key}.npz"
    if out_npz.exists():
        d = np.load(out_npz)
        if int(d["n_rows"]) == len(rows) and int(d["pts"].shape[0]) == sum(len(r["segs"]) for r in rows):
            print(f"[ALL4_D22] Verified cache for {key} ({d['pts'].shape}), skipping.", flush=True)
            return d["pts"].astype(np.float32)

    import mlx.core as mx
    from mlx_lm import load as mlx_load

    model_path = e264.MODEL_SPECS[key]
    print(f"[ALL4_D22] Loading {key} ({model_path})...", flush=True)
    t0 = time.time()
    model, tok = mlx_load(model_path)
    layers, n_visits = e264.find_layers_and_visits(model)
    tgt_visit = max(1, min(n_visits - 2, int(round(DEPTH_FRAC * (n_visits - 1)))))
    print(f"[ALL4_D22] {key}: physical_L={len(layers)}, logical_visits={n_visits}, hooked_visit_22pct={tgt_visit}", flush=True)

    enc = lambda s: cl._text_ids_mlx(tok, s)
    visit_ctr = [0]
    rec_buf = {}
    orig_calls = []

    for lyr in layers:
        orig_fn = lyr.__class__.__call__
        orig_calls.append((lyr.__class__, orig_fn))

    # Avoid double-wrapping identical layer classes (identical to extract_world_myth_5fam_mlx.py)
    patched_cls = {}
    for lyr in layers:
        cls = lyr.__class__
        if cls in patched_cls:
            continue
        orig_fn = cls.__call__
        patched_cls[cls] = orig_fn

        def make_hook(orig):
            def hooked(self, *a, **kw):
                out = orig(self, *a, **kw)
                v = visit_ctr[0]
                visit_ctr[0] = v + 1
                if v == tgt_visit:
                    h = out[0] if isinstance(out, tuple) else out
                    rec_buf[22] = h
                return out
            return hooked
        cls.__call__ = make_hook(orig_fn)

    all_pts = []
    try:
        for idx, r in enumerate(rows):
            ids, pts = cl.boundary_token_indices(enc, r["segs"], allow_merge_tie=True)
            assert len(pts) == len(r["segs"]), f"{key} row {idx} pt mismatch {len(pts)} vs {len(r['segs'])}"
            visit_ctr[0] = 0
            rec_buf.clear()
            x = mx.array([ids], dtype=mx.int32)
            _ = model(x)
            h22 = rec_buf[22][0]  # (T, D)
            idx_mx = mx.array(pts, dtype=mx.int32)
            v = h22[idx_mx].astype(mx.float32)
            mx.eval(v)
            all_pts.append(np.asarray(v, dtype=np.float32))
            if (idx + 1) % 500 == 0 or (idx + 1) == len(rows):
                el = time.time() - t0
                rate = (idx + 1) / max(1e-6, el)
                eta = (len(rows) - idx - 1) / max(1e-6, rate) / 60.0
                print(f"[ALL4_D22:{key:14s}] {idx+1:4d}/{len(rows)} ({100*(idx+1)/len(rows):5.1f}%) | {rate:5.1f} row/s | ETA={eta:.1f}m", flush=True)
    finally:
        for cls, orig_fn in patched_cls.items():
            cls.__call__ = orig_fn
        del model, tok
        gc.collect()
        mx.clear_cache()

    mat = np.concatenate(all_pts, axis=0).astype(np.float32)
    cl._atomic_savez(out_npz, pts=mat, n_rows=np.array(len(rows)), tgt_visit=np.array(tgt_visit), n_visits=np.array(n_visits))
    print(f"[ALL4_D22] SAVED {out_npz} ({mat.shape}) in {(time.time()-t0)/60.0:.1f}m", flush=True)
    return mat


def main():
    t0 = time.time()
    rows = [json.loads(l) for l in open(E266_DIR / "data" / "all4_myth_bible_torah_logic_aligned_train.jsonl") if l.strip()]
    ref = np.load(E266_DIR / "targets_all4_myth_bible_torah_logic_5fam_gcca_gpa.npz", allow_pickle=True)
    n_pts_ref = int(ref["myth5_gcca_30_tr"].shape[0])
    n_pts_rows = sum(len(r["segs"]) for r in rows)
    assert len(rows) == len(ref["tr_ids_off"]) - 1 and n_pts_rows == n_pts_ref, (
        f"Row/pt mismatch vs canonical All-4 pack: rows={len(rows)} vs {len(ref['tr_ids_off'])-1}, pts={n_pts_rows} vs {n_pts_ref}"
    )
    print(f"[ALL4_D22] Verified exact 1-to-1 All-4 alignment: {len(rows)} passages, {n_pts_ref} checkpoints.", flush=True)

    Z256 = {}
    for k in TEACHERS_5:
        raw_mat = extract_teacher_depth22(k, rows)
        # Project to 256D PCA on the exact same All-4 train points (matching extract_logic_and_jung_5fam_mlx.py)
        z_tr, _, vexp = cl.pca_project(raw_mat, raw_mat[:4], d_out=256)
        Z256[k] = z_tr.astype(np.float64)
        print(f"  [PCA256 {k:14s}] shape={Z256[k].shape} var_exp={vexp:.4f}", flush=True)
        del raw_mat; gc.collect()

    # Exact same 5-family whitened GCCA (`reg=0.05, d_out=256`)!
    t5_order = ["gemma4_31b", "qwen38_27b", "inkling2_mini", "llama31_8b", "mistral7b"]
    gcca_tr, _ = e264.fit_whitened_gcca([Z256[k] for k in t5_order], [Z256[k][:4] for k in t5_order], d_out=256)
    out_p = E266_DIR / "all4_depth22_targets.npz"
    cl._atomic_savez(
        out_p,
        myth5_gcca_22_tr=gcca_tr.astype(np.float32),
        single_mistral7b_22_tr=Z256["mistral7b"].astype(np.float32),
        single_llama31_8b_22_tr=Z256["llama31_8b"].astype(np.float32),
        source_label=np.array("all4_5fam_gcca_depth22_block6"),
        teachers=np.array(t5_order),
        depth_frac=np.array(DEPTH_FRAC),
    )
    print(f"[ALL4_D22] ALL DONE in {(time.time()-t0)/60.0:.1f}m! Saved {out_p} ({out_p.stat().st_size/1e6:.1f} MB)", flush=True)


if __name__ == "__main__":
    main()
