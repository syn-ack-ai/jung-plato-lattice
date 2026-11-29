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


def extract_15_and_85_one(key: str, model_path: str, bs: int, gate_rows: list):
    out_p85 = CACHE / f"gate4k_pca256_d85_{key}.npz"
    out_p15 = CACHE / f"gate4k_pca256_d15_{key}.npz"
    if out_p85.exists() and out_p15.exists():
        print(f"[GATE15/85] Cached {out_p15.name} & {out_p85.name}, skipping.", flush=True)
        return
    import mlx.core as mx
    from mlx_lm import load

    t0 = time.time()
    mx.set_cache_limit(4 << 30)
    model, tok = load(model_path)
    layers = cl._find_layers(model)
    nl = len(layers)
    li15 = max(1, min(nl - 2, int(round(0.15 * (nl - 1)))))
    li85 = max(1, min(nl - 2, int(round(0.85 * (nl - 1)))))
    id_to_d = {id(layers[li15]): 15, id(layers[li85]): 85}
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else (tok.eos_token_id or 0)
    print(f"[GATE15/85] {key}: L={nl}, L15={li15}, L85={li85}, bs={bs}", flush=True)

    rec = {}
    cls = type(layers[li85])
    orig = cls.__call__

    def hooked(self, *a, **k):
        out = orig(self, *a, **k)
        dh = id_to_d.get(id(self))
        if dh is not None:
            rec[dh] = out[0] if isinstance(out, tuple) else out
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

    rec.clear(); _ = model(mx.array([items[0][1]]))
    D = int(rec[85].shape[-1])
    X15 = np.empty((int(offs[-1]), D), dtype=np.float32)
    X85 = np.empty((int(offs[-1]), D), dtype=np.float32)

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
        bi_mx, ti_mx = mx.array(bi_l, dtype=mx.int32), mx.array(ti_l, dtype=mx.int32)
        for dep, Xbuf in ((15, X15), (85, X85)):
            g = rec[dep][bi_mx, ti_mx].astype(mx.float32)
            mx.eval(g)
            arr = np.array(g, dtype=np.float32)
            for oi, s0, s1 in meta:
                Xbuf[int(offs[oi]):int(offs[oi + 1])] = arr[s0:s1]
        rec.clear()
    cls.__call__ = orig
    del model, tok, rec; gc.collect(); mx.clear_cache()

    Z15, _, _ = sm.exact_gram_pca_256(X15, d_out=256)
    Z85, _, _ = sm.exact_gram_pca_256(X85, d_out=256)
    cl._atomic_savez(out_p15, z256_15=Z15, row_cnt=cnts)
    cl._atomic_savez(out_p85, z256_85=Z85, row_cnt=cnts)
    print(f"[GATE15/85] SAVED {out_p15.name} & {out_p85.name} ({Z85.shape}) in {time.time()-t0:.1f}s!", flush=True)


def extract_blinds_gate1k(gate_eval_rows: list):
    """Extract blind judges (Phi-4-mini & OLMo 3 7B) at depths 30/50/70/85% on gate eval rows (3000..3999)
       for Gate A report-only per-teacher blind r2 (Item 6, ~2 min total on M5 Max)."""
    import mlx.core as mx
    from mlx_lm import load

    blind_specs = [
        ("phi4_mini", "mlx-community/Phi-4-mini-instruct-4bit", 16),
        ("olmo3_7b", "mlx-community/Olmo-3-7B-Instruct-4bit", 12),
    ]
    depths = (15, 30, 50, 70, 85)
    for key, mpath, bs in blind_specs:
        out_p = CACHE / f"gate1k_blind_pca256_{key}.npz"
        if out_p.exists():
            print(f"[GATE_BLIND] Cached {out_p.name}, skipping.", flush=True)
            continue
        t0 = time.time()
        mx.set_cache_limit(4 << 30)
        model, tok = load(mpath)
        layers = cl._find_layers(model)
        nl = len(layers)
        li_map = {d: max(1, min(nl - 2, int(round((d / 100.0) * (nl - 1))))) for d in depths}
        id_to_d = {id(layers[li]): d for d, li in li_map.items()}
        pad_id = tok.pad_token_id if tok.pad_token_id is not None else (tok.eos_token_id or 0)
        print(f"[GATE_BLIND] {key}: L={nl}, map={li_map}, bs={bs}", flush=True)

        rec = {}
        cls = type(layers[li_map[30]])
        orig = cls.__call__

        def hooked(self, *a, **k):
            out = orig(self, *a, **k)
            d_hit = id_to_d.get(id(self))
            if d_hit is not None:
                rec[d_hit] = out[0] if isinstance(out, tuple) else out
            return out

        cls.__call__ = hooked
        enc_fn = lambda s: cl._text_ids_mlx(tok, s)
        items = []
        cnts = np.zeros(len(gate_eval_rows), dtype=np.int32)
        for i, r in enumerate(gate_eval_rows):
            ids, pts = cl.boundary_token_indices(enc_fn, r["segs"], allow_merge_tie=True)
            cnts[i] = len(pts)
            items.append((i, ids, pts))
        offs = np.zeros(len(gate_eval_rows) + 1, dtype=np.int64)
        np.cumsum(cnts, out=offs[1:])

        rec.clear(); _ = model(mx.array([items[0][1]]))
        D = int(rec[30].shape[-1])
        X_by_d = {d: np.empty((int(offs[-1]), D), dtype=np.float32) for d in depths}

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
            bi_mx, ti_mx = mx.array(bi_l, dtype=mx.int32), mx.array(ti_l, dtype=mx.int32)
            for d in depths:
                g = rec[d][bi_mx, ti_mx].astype(mx.float32)
                mx.eval(g)
                arr = np.array(g, dtype=np.float32)
                for oi, s0, s1 in meta:
                    X_by_d[d][int(offs[oi]):int(offs[oi + 1])] = arr[s0:s1]
            rec.clear()
        cls.__call__ = orig
        del model, tok, rec; gc.collect(); mx.clear_cache()

        pack_b = {"row_cnt": cnts}
        for d in depths:
            Z, _, _ = sm.exact_gram_pca_256(X_by_d[d], d_out=256)
            pack_b[f"z256_{d}"] = Z
        cl._atomic_savez(out_p, **pack_b)
        print(f"[GATE_BLIND] SAVED {out_p.name} ({int(offs[-1])} pts x 4 depths) in {time.time()-t0:.1f}s!", flush=True)


def main():
    pack = np.load(ROOT / "targets_scaleup_48k_gpa_and_llama.npz", allow_pickle=True)
    keep = pack["tr_keep_mask"]
    all_tr = [json.loads(l) for l in open(DATA / "scaleup_train_48000.jsonl") if l.strip()]
    aligned = [r for r, k in zip(all_tr, keep) if bool(k)][:N_GATE]
    print(f"[GATE85] Extracting 85% depth on first {len(aligned)} aligned train rows...", flush=True)
    for key, mpath, bs in sm.TEACHERS:
        # Exact bs=1 guard for gemma4_31b (sliding-window padding sensitivity!)
        eff_bs = 1 if "gemma" in key else bs
        extract_15_and_85_one(key, mpath, eff_bs, aligned)
    print(f"[GATE_BLIND] Extracting blind judges on gate eval slice 3000..4000 ({len(aligned[3000:4000])} rows)...", flush=True)
    extract_blinds_gate1k(aligned[3000:4000])


if __name__ == "__main__":
    main()
