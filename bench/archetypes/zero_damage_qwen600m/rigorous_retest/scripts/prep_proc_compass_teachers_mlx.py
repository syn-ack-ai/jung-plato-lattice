"""Extract 4-depth (30/50/70/85%) rival teacher representations (`Gemma 4 31B`, `Llama 3.1 8B`, `Mistral 7B`)
on `proc_held.jsonl` items `0..39` (train) + `40..79` (strictly unseen test!) on local Mac Studio MLX.
Used to test the exact same Pillar 1 Test-Time Platonic Trajectory Compass on NARRATIVE/RELATIONAL
REASONING GENERALIZATION (`Proc 41-80`, where Base Qwen3-0.6B = 40.0% and Exp 257b weight transfer failed!).
"""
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
CACHE = ROOT / "cache"
EXP258 = ROOT.parent / "exp258_code_lattice"
sys.path.insert(0, str(EXP258))
import extract_and_align_code_lattice as cl  # noqa: E402

DEPTHS = (30, 50, 70, 85)
DEPTH_FRACS = {30: 0.30, 50: 0.50, 70: 0.70, 85: 0.85}
TEACHER_SPECS = {
    "gemma4_31b": os.environ.get("GEMMA4_31B_MLX", "mlx-community/gemma-4-31b-it-4bit"),
    "llama31_8b": os.environ.get("LLAMA31_MLX", "mlx-community/Meta-Llama-3.1-8B-Instruct-4bit"),
    "mistral7b":  os.environ.get("MISTRAL7B_MLX", "mlx-community/Mistral-7B-Instruct-v0.3-4bit"),
}
AUDIT_PROC = "\nDoes this answer logically follow from the passage? Verdict:"


def build_proc_rows():
    out_p = DATA / "proc_compass_rows.jsonl"
    if out_p.exists():
        return [json.loads(l) for l in open(out_p) if l.strip()]

    proc_all = [json.loads(l) for l in open(DATA / "proc_held.jsonl") if l.strip()]
    by_k = {}
    for r in proc_all:
        by_k.setdefault(r["kind"], []).append(r)

    rows = []
    q_id = 0
    for split, lo, hi in (("train_0_39", 0, 40), ("test_40_79", 40, 80)):
        for k in sorted(by_k.keys()):
            for r in by_k[k][lo:hi]:
                opts = [(r["answer"], 1)] + [(w, 0) for w in r["wrong"]]
                for oi, (opt_txt, is_ans) in enumerate(opts):
                    s0 = f"{r['passage'].strip()}\n"
                    s1 = f"Question: {r['question'].strip()}\n"
                    s2 = f"Answer: {opt_txt.strip()}"
                    s3 = AUDIT_PROC
                    rows.append({
                        "q_id": q_id, "opt_idx": oi, "split": split,
                        "kind": r["kind"], "label": is_ans,
                        "segs": [s0, s1, s2, s3],
                    })
                q_id += 1
    out_p.write_text("\n".join(json.dumps(x) for x in rows) + "\n")
    print(f"[PROC_COMPASS] Built {len(rows)} option trajectories ({q_id} questions: 200 train + 200 strictly unseen test).", flush=True)
    return rows


def extract_teacher_proc(key: str, model_path: str, rows: list, sig: str):
    out_npz = CACHE / f"p1_proc_teacher_{key}.npz"
    if out_npz.exists():
        try:
            with np.load(out_npz) as d:
                if str(d["sig"].item()) == sig:
                    print(f"[PROC_COMPASS] Verified cache for {key}, skipping.", flush=True)
                    return
        except Exception:
            pass

    import mlx.core as mx
    from mlx_lm import load

    mx.set_cache_limit(2 << 30)
    t0 = time.time()
    print(f"[PROC_COMPASS] Loading {key}...", flush=True)
    model, tok = load(model_path)
    layers = cl._find_layers(model)
    nl = len(layers)
    tgt_idx = {d: max(1, min(nl - 2, int(round(DEPTH_FRACS[d] * (nl - 1))))) for d in DEPTHS}
    blk_to_depth = {id(layers[li]): d for d, li in tgt_idx.items()}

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
                        rec_buf[d_hit] = h[0]
                    return out
                return hooked
            cls.__call__ = make_hook(orig)

    enc_fn = lambda s: cl._text_ids_mlx(tok, s)
    pts_vecs = {d: [] for d in DEPTHS}
    try:
        # Note: strictly extract teachers ONLY on train_0_39 (800 trajectories)! Never need teacher states on test_40_79!
        tr_rows = [r for r in rows if r["split"] == "train_0_39"]
        for idx, r in enumerate(tr_rows):
            full_ids, pt_idxs = cl.boundary_token_indices(enc_fn, r["segs"], allow_merge_tie=True)
            rec_buf.clear()
            _ = model(mx.array([full_ids]))
            arr_idx = mx.array(pt_idxs)
            tmp_h = {d: rec_buf[d].astype(mx.float32)[arr_idx] for d in DEPTHS}
            mx.eval(*tmp_h.values())
            for d in DEPTHS:
                pts_vecs[d].append(np.array(tmp_h[d], dtype=np.float32))
            if (idx + 1) % 200 == 0 or idx == len(tr_rows) - 1:
                print(f"[PROC_COMPASS] {key} {idx + 1}/{len(tr_rows)} ({time.time() - t0:.1f}s)", flush=True)
    finally:
        for cls, orig in patched.items():
            cls.__call__ = orig
        del model, tok
        gc.collect()
        mx.clear_cache()

    save_d = {"sig": np.array(sig), "model_path": np.array(model_path)}
    for d in DEPTHS:
        arr = np.stack(pts_vecs[d], axis=0)  # (800, 4, D)
        save_d[f"h_{d}"] = arr.astype(np.float16) if np.abs(arr).max() < 6e4 else arr.astype(np.float32)
    cl._atomic_savez(out_npz, **save_d)
    print(f"[PROC_COMPASS] SAVED {out_npz.name}: {arr.shape} in {time.time() - t0:.1f}s", flush=True)


def main():
    rows = build_proc_rows()
    sig = hashlib.sha256((DATA / "proc_compass_rows.jsonl").read_bytes()).hexdigest()
    for key, mpath in TEACHER_SPECS.items():
        extract_teacher_proc(key, mpath, rows, sig)
    print("[PROC_COMPASS] DONE all 3 rival teachers on Proc 0..39!", flush=True)


if __name__ == "__main__":
    main()
