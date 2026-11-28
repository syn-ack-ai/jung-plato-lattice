"""Fast ~4-minute MLX extraction of 85%-depth (`L23`-aligned) 256D PCA teacher states
on the first 4,000 aligned `scaleup_train_48000` functions for Missing-Part Gates A & B
(28-layer `Qwen3-0.6B` has a distinct 85% layer `L23`, unlike 6-layer `FreshTinyLM`).
Run AFTER `task-9554` (`targets_scaleup_48k_gpa_and_llama.npz`) completes!
"""
import gc
import json
from pathlib import Path
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
CACHE = ROOT / "cache"
EXP258 = ROOT.parent / "exp258_code_lattice"
for p in (str(ROOT), str(EXP258)):
    if p not in sys.path:
        sys.path.insert(0, p)

import extract_and_align_code_lattice as cl  # noqa: E402
import extract_scaleup_teachers_mlx as sm  # noqa: E402

N_GATE = 4000
DEPTH_85 = 85


def extract_85_one(key: str, model_path: str, bs: int, gate_rows: list):
    out_p = CACHE / f"gate4k_pca256_d85_{key}.npz"
    if out_p.exists():
        print(f"[GATE85] Cached {out_p.name}, skipping.", flush=True)
        return
    import mlx.core as mx
    from mlx_lm import load

    t0 = time.time()
    mx.set_cache_limit(4 << 30)
    model, tok = load(model_path)
    layers = cl._find_layers(model)
    nl = len(layers)
    li85 = max(1, min(nl - 2, int(round(0.85 * (nl - 1)))))
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else (tok.eos_token_id or 0)
    print(f"[GATE85] {key}: L={nl}, L85={li85}, bs={bs}", flush=True)

    rec = {}
    blk = layers[li85]
    cls = type(blk)
    orig = cls.__call__

    def hooked(self, *a, **k):
        out = orig(self, *a, **k)
        if id(self) == id(blk):
            rec["h"] = out[0] if isinstance(out, tuple) else out
        return out

    cls.__call__ = hooked
    enc_fn = lambda s: cl._text_ids_mlx(tok, s)
    items = []
    cnts = np.zeros(len(gate_rows), dtype=np.int32)
    for i, r in enumerate(gate_rows):
        ids, pts = cl.boundary_token_indices(enc_fn, r["segs"], allow_merge_tie=True)
        cnts[i] = len(pts)
        items.append((i, ids, pts))
    offs = np.zeros(len(gate_rows) + 1, dtype=np.int64)
    np.cumsum(cnts, out=offs[1:])

    # Get D_model via 1st row
    rec.clear(); _ = model(mx.array([items[0][1]]))
    D = int(rec["h"].shape[-1])
    X = np.empty((int(offs[-1]), D), dtype=np.float32)

    sorted_items = sorted(items, key=lambda x: len(x[1]))
    for b0 in range(0, len(sorted_items), bs):
        ch = sorted_items[b0 : b0 + bs]
        ml = max(len(x[1]) for x in ch)
        inp = np.full((len(ch), ml), pad_id, dtype=np.int32)
        for bi, (_, ids, _) in enumerate(ch):
            inp[bi, :len(ids)] = ids
        rec.clear(); _ = model(mx.array(inp))
        bi_l, ti_l, meta = [], [], []
        cp = 0
        for bi, (oi, _, pts) in enumerate(ch):
            for p in pts:
                bi_l.append(bi); ti_l.append(p)
            meta.append((oi, cp, cp + len(pts))); cp += len(pts)
        g = rec["h"][mx.array(bi_l, dtype=mx.int32), mx.array(ti_l, dtype=mx.int32)].astype(mx.float32)
        mx.eval(g); rec.clear()
        arr = np.array(g, dtype=np.float32)
        for oi, s0, s1 in meta:
            X[int(offs[oi]):int(offs[oi + 1])] = arr[s0:s1]
    cls.__call__ = orig
    del model, tok, rec; gc.collect(); mx.clear_cache()

    Z, _, _ = sm.exact_gram_pca_256(X, d_out=256)
    cl._atomic_savez(out_p, z256_85=Z, row_cnt=cnts)
    print(f"[GATE85] SAVED {out_p.name} ({Z.shape}) in {time.time()-t0:.1f}s!", flush=True)


def main():
    pack = np.load(ROOT / "targets_scaleup_48k_gpa_and_llama.npz", allow_pickle=True)
    keep = pack["tr_keep_mask"]
    all_tr = [json.loads(l) for l in open(DATA / "scaleup_train_48000.jsonl") if l.strip()]
    aligned = [r for r, k in zip(all_tr, keep) if bool(k)][:N_GATE]
    print(f"[GATE85] Extracting 85% depth on first {len(aligned)} aligned train rows...", flush=True)
    for key, mpath, bs in sm.TEACHERS:
        extract_85_one(key, mpath, bs, aligned)


if __name__ == "__main__":
    main()
