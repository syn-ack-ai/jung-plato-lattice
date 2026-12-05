"""Experiment 264: 5-Family Frontier Crystallized World-Myth & Jungian Platonic Lattice (Native Mac MLX).

Extracts 6 whole-model depths (`15, 30, 50, 70, 85, 90%`) across 25 strictly pre-1923 public-domain
world mythologies & epics (15+ world traditions, balanced ~2,500 train passages; ~420 strictly zero-shot
locked holdout passages from *The Odyssey* + *Phantastes*) on native Apple Silicon MLX across:

  5-Family Frontier Consensus Teachers:
    1. `gemma4_31b`     — Gemma 4 31B Dense (Google)
    2. `qwen38_27b`     — Qwen 3.8 27B Dense (Alibaba)
    3. `inkling2_mini`  — Inkling 2 Mini 26.4B / 3.4B-active 48-logical-layer Looped MoE (Thinking Machines)
    4. `llama31_8b`     — Llama 3.1 8B Dense (Meta)
    5. `mistral7b`      — Mistral 7B v0.3 Dense (Mistral)

  2 Strictly Blind Unseen Auditors (NEVER enter consensus fit!):
    6. `phi4_mini`      — Phi-4 Mini (Microsoft)
    7. `olmo3_7b`       — OLMo 3 7B (AllenAI)

Hooks EXACT logical layer visits (essential for `Inkling-2-Mini`'s 3x looped core: 6 prelude + 12x3 loop + 6 post = 48 visits!).
Packs `targets_world_myth_5fam_gcca_gpa.npz` (with both 5-family `myth5_gcca_{d}_tr` / `myth5_gpa_{d}_tr` and 3-family frontier
`myth3f_gcca_{d}_tr` across all 6 depths, plus `myth_gcca_{30,50,70}_tr` drop-in aliases and raw texts/segs for multi-tokenizer reuse!).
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
DATA_DIR = ROOT / "data"
CACHE_DIR = ROOT / "cache"
EXP258 = ROOT.parent / "exp258_code_lattice"
sys.path.insert(0, str(EXP258))
import extract_and_align_code_lattice as cl  # noqa: E402

DEPTHS = (15, 30, 50, 70, 85, 90)
DEPTH_FRACS = {15: 0.15, 30: 0.30, 50: 0.50, 70: 0.70, 85: 0.85, 90: 0.90}

MODEL_SPECS = {
    "inkling2_mini": os.environ.get("INKLING2_MLX", "mlx-community/Inkling-2-Mini-4bit"),
    "llama31_8b": os.environ.get("LLAMA31_MLX", "mlx-community/Meta-Llama-3.1-8B-Instruct-4bit"),
    "mistral7b": os.environ.get("MISTRAL7B_MLX", "mlx-community/Mistral-7B-Instruct-v0.3-4bit"),
    "phi4_mini": os.environ.get("PHI4_MLX", "mlx-community/Phi-4-mini-instruct-4bit"),
    "olmo3_7b": os.environ.get("OLMO3_MLX", "mlx-community/Olmo-3-7B-Instruct-4bit"),
    "gemma4_31b": os.environ.get("GEMMA4_31B_MLX", "mlx-community/gemma-4-31b-it-4bit"),
    "qwen38_27b": os.environ.get(
        "QWEN38_27B_MLX",
        str(Path.home() / ".lmstudio/models/lmstudio-community/Qwen3.8-27B-MLX-8bit"),
    ),
}


def find_layers_and_visits(model):
    """Return `(physical_layers, n_logical_visits)` supporting BOTH standard and looped (Inkling-2) MLX models."""
    lm = getattr(getattr(model, "model", None), "language_model", None)
    if lm is not None and hasattr(lm, "layer_visits"):
        layers = list(lm.layers)
        n_visits = len(lm.layer_visits)
        return layers, n_visits
    layers = cl._find_layers(model)
    return list(layers), len(layers)


def stratify_balanced(rows, per_work: int = 100):
    by_w = {}
    for r in rows:
        by_w.setdefault(r["work"], []).append(r)
    out = []
    for w in sorted(by_w):
        wr = by_w[w]
        if len(wr) <= per_work:
            out.extend(wr)
        else:
            idxs = [int(round(i * (len(wr) - 1) / (per_work - 1))) for i in range(per_work)]
            out.extend(wr[i] for i in sorted(set(idxs)))
    return out


def extract_model_mlx(key: str, model_path: str, tr_rows, ev_rows, cache_dir: Path, sig: str):
    out_npz = cache_dir / f"raw_world_myth_{key}.npz"
    if out_npz.exists():
        try:
            with np.load(out_npz) as d:
                if str(d["sig"].item()) == sig and str(d["model_path"].item()) == model_path:
                    print(f"[EXP264] Verified cache for {key}, skipping.", flush=True)
                    return
        except Exception:
            pass

    import mlx.core as mx
    from mlx_lm import load

    mx.set_cache_limit(2 << 30)
    t0 = time.time()
    print(f"[EXP264] Loading {key} ({model_path})...", flush=True)
    model, tok = load(model_path)
    layers, n_visits = find_layers_and_visits(model)
    tgt_visit = {d: max(1, min(n_visits - 2, int(round(DEPTH_FRACS[d] * (n_visits - 1))))) for d in DEPTHS}
    visit_to_depth = {v: d for d, v in tgt_visit.items()}
    print(f"[EXP264] {key}: physical_L={len(layers)}, logical_visits={n_visits}, hooked_visits={tgt_visit}", flush=True)

    rec_buf, patched = {}, {}
    visit_ctr = [0]
    layer_ids = {id(blk) for blk in layers}
    for blk in layers:
        cls = type(blk)
        if cls not in patched:
            orig = cls.__call__
            patched[cls] = orig

            def make_hook(orig_fn):
                def hooked(self, *a, **k):
                    out = orig_fn(self, *a, **k)
                    if id(self) in layer_ids:
                        vi = visit_ctr[0]
                        visit_ctr[0] = vi + 1
                        d_hit = visit_to_depth.get(vi)
                        if d_hit is not None:
                            h = out[0] if isinstance(out, tuple) else out
                            rec_buf[d_hit] = h[0]
                    return out
                return hooked

            cls.__call__ = make_hook(orig)

    enc_fn = lambda s: cl._text_ids_mlx(tok, s)

    def run_pool(rows, tag):
        pts_vecs = {d: [] for d in DEPTHS}
        pt_cnts, row_ok = [], []
        for idx, r in enumerate(rows):
            full_ids, pt_idxs = cl.boundary_token_indices(enc_fn, r["segs"], allow_merge_tie=True)
            good = (4 <= len(full_ids) <= 512 and len(pt_idxs) == len(r["segs"]))
            if not good:
                pt_cnts.append(0); row_ok.append(False)
                continue
            rec_buf.clear()
            visit_ctr[0] = 0
            _ = model(mx.array([full_ids]))
            if idx == 0 and tag == "train":
                assert visit_ctr[0] == n_visits, f"Expected {n_visits} visits on {key}, got {visit_ctr[0]}"
                print(f"[EXP264] {key} smoke check OK! visits={visit_ctr[0]}, shapes={{d: rec_buf[d].shape for d in DEPTHS}} -> "
                      f"{ {d: tuple(rec_buf[d].shape) for d in DEPTHS} }", flush=True)
            arr_idx = mx.array(pt_idxs)
            tmp_h = {d: rec_buf[d].astype(mx.float32)[arr_idx] for d in DEPTHS}
            mx.eval(*tmp_h.values())
            finite = True
            np_h = {}
            for d in DEPTHS:
                arr = np.array(tmp_h[d], dtype=np.float32)
                if not np.isfinite(arr).all():
                    finite = False; break
                np_h[d] = arr
            if not finite:
                pt_cnts.append(0); row_ok.append(False)
                continue
            for d in DEPTHS:
                pts_vecs[d].append(np_h[d])
            pt_cnts.append(len(pt_idxs)); row_ok.append(True)
            if (idx + 1) % 300 == 0 or idx == len(rows) - 1:
                print(f"[EXP264] {key} [{tag}] {idx+1}/{len(rows)} ok={sum(row_ok)} ({time.time()-t0:.1f}s)", flush=True)
        return {d: np.concatenate(pts_vecs[d], axis=0) for d in DEPTHS}, np.array(pt_cnts, dtype=np.int32), np.array(row_ok, dtype=bool)

    try:
        tr_pts, tr_cnt, tr_ok = run_pool(tr_rows, "train")
        ev_pts, ev_cnt, ev_ok = run_pool(ev_rows, "eval")
    finally:
        for cls, orig in patched.items():
            cls.__call__ = orig
        del model, tok
        gc.collect()
        mx.clear_cache()

    save_d = {"tr_cnt": tr_cnt, "tr_ok": tr_ok, "ev_cnt": ev_cnt, "ev_ok": ev_ok,
              "num_layers": np.int32(len(layers)), "num_visits": np.int32(n_visits),
              "sig": np.array(sig), "model_path": np.array(model_path)}
    for d in DEPTHS:
        pack = lambda a: a.astype(np.float16) if np.abs(a).max() < 6e4 else a.astype(np.float32)
        save_d[f"tr_pts_{d}"] = pack(tr_pts[d])
        save_d[f"ev_pts_{d}"] = pack(ev_pts[d])
        save_d[f"visit_{d}"] = np.int32(tgt_visit[d])
    cl._atomic_savez(out_npz, **save_d)
    print(f"[EXP264] SAVED {out_npz.name} in {time.time()-t0:.1f}s", flush=True)


def fit_whitened_gcca(views_tr, views_ev, d_out=256, reg=0.05):
    proj_tr, proj_ev = [], []
    for Xtr, Xev in zip(views_tr, views_ev):
        mu = Xtr.mean(0, keepdims=True)
        Ac, Ec = Xtr - mu, Xev - mu
        ev, eu = np.linalg.eigh((Ac.T @ Ac) / len(Ac))
        inv_s = eu @ np.diag(1.0 / np.sqrt(np.maximum(ev, 1e-8) + reg * np.mean(ev))) @ eu.T
        proj_tr.append(Ac @ inv_s); proj_ev.append(Ec @ inv_s)
    H_tr, H_ev = np.concatenate(proj_tr, axis=1), np.concatenate(proj_ev, axis=1)
    # Fast exact covariance eigendecomposition for (N, K*256) with K*256 <= 1280
    cov = H_tr.T @ H_tr
    vals, vecs = np.linalg.eigh(cov)
    idx = np.argsort(vals)[::-1][:d_out]
    Vt_top = vecs[:, idx]  # (K*256, d_out)
    G_tr = H_tr @ Vt_top
    G_ev = H_ev @ Vt_top
    rms = max(1e-12, float(np.sqrt(np.mean(G_tr ** 2))))
    return G_tr / rms, G_ev / rms


def analyze_and_pack(tr_rows, ev_rows, cache_dir: Path, out_dir: Path):
    from transformers import AutoTokenizer

    all_keys = [k for k in MODEL_SPECS if (cache_dir / f"raw_world_myth_{k}.npz").exists()]
    raw = {k: dict(np.load(cache_dir / f"raw_world_myth_{k}.npz", allow_pickle=True)) for k in all_keys}
    qtok = AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B")
    q_enc = lambda s: qtok.encode(s, add_special_tokens=False)

    def build_keep(rows, pfx):
        keep, ids_l, pts_l, ids_o, pts_o, grps, works, trads = [], [], [], [0], [0], [], [], []
        kept_rows = []
        for i, r in enumerate(rows):
            ns = len(r["segs"])
            ok_m = all(bool(raw[k][f"{pfx}_ok"][i]) and int(raw[k][f"{pfx}_cnt"][i]) == ns for k in all_keys)
            q_ids, q_pts = cl.boundary_token_indices(q_enc, r["segs"], allow_merge_tie=True)
            ok = ok_m and (4 <= len(q_ids) <= 512) and (len(q_pts) == ns)
            keep.append(ok)
            if ok:
                ids_l.extend(q_ids); pts_l.extend(q_pts)
                ids_o.append(len(ids_l)); pts_o.append(len(pts_l))
                grps.extend([r["id"]] * ns); works.extend([r["work"]] * ns); trads.extend([r["tradition"]] * ns)
                kept_rows.append(r)
        return (np.array(keep, dtype=bool), np.array(ids_l, dtype=np.int32), np.array(ids_o, dtype=np.int64),
                np.array(pts_l, dtype=np.int32), np.array(pts_o, dtype=np.int64),
                np.array(grps), np.array(works), np.array(trads), kept_rows)

    tr_k, tr_if, tr_io, tr_pf, tr_po, _, tr_w, tr_t, tr_kept = build_keep(tr_rows, "tr")
    ev_k, ev_if, ev_io, ev_pf, ev_po, ev_g, ev_w, ev_t, ev_kept = build_keep(ev_rows, "ev")
    grps_list = ev_g.tolist()

    teachers_5 = [k for k in ("gemma4_31b", "qwen38_27b", "inkling2_mini", "llama31_8b", "mistral7b") if k in all_keys]
    teachers_3f = [k for k in ("gemma4_31b", "qwen38_27b", "inkling2_mini") if k in all_keys]
    teachers_3orig = [k for k in ("gemma4_31b", "llama31_8b", "mistral7b") if k in all_keys]
    blinds = [k for k in ("phi4_mini", "olmo3_7b") if k in all_keys]
    print(f"[EXP264] Aligned World-Myth Lattice across {len(all_keys)} models ({teachers_5} -> blind {blinds}): "
          f"train={int(tr_k.sum())} ({len(tr_pf)} pts), eval={int(ev_k.sum())} ({len(ev_pf)} pts)", flush=True)

    # Save exact aligned segments JSONL for multi-tokenizer reuse (e.g., Gemma 4 E4B!)
    (out_dir / "data" / "world_myth_aligned_train.jsonl").write_text("\n".join(json.dumps(r) for r in tr_kept) + "\n")
    (out_dir / "data" / "world_myth_aligned_eval.jsonl").write_text("\n".join(json.dumps(r) for r in ev_kept) + "\n")

    pack = dict(tr_ids_flat=tr_if, tr_ids_off=tr_io, tr_pts_flat=tr_pf, tr_pts_off=tr_po,
                ev_ids_flat=ev_if, ev_ids_off=ev_io, ev_pts_flat=ev_pf, ev_pts_off=ev_po,
                ev_pt_groups=ev_g, ev_pt_works=ev_w, tr_pt_works=tr_w, tr_pt_trads=tr_t)
    report = {
        "all_models": all_keys, "teachers_5fam": teachers_5, "teachers_3frontier": teachers_3f,
        "blind_judges": blinds, "n_train_passages": int(tr_k.sum()), "n_train_pts": int(len(tr_pf)),
        "n_eval_passages": int(ev_k.sum()), "n_eval_pts": int(len(ev_pf)), "by_depth": {},
    }

    for dep in DEPTHS:
        Ztr, Zev = {}, {}
        for k in all_keys:
            Ztr[k], Zev[k], _ = cl.pca_project(
                cl._slice_keep(raw[k][f"tr_pts_{dep}"], raw[k]["tr_cnt"], raw[k]["tr_ok"], tr_k),
                cl._slice_keep(raw[k][f"ev_pts_{dep}"], raw[k]["ev_cnt"], raw[k]["ev_ok"], ev_k), d_out=256)

        gpa5_tr, gpa5_ev = cl.gpa_consensus([Ztr[k] for k in teachers_5], [Zev[k] for k in teachers_5], n_iters=10)
        gcca5_tr, gcca5_ev = fit_whitened_gcca([Ztr[k] for k in teachers_5], [Zev[k] for k in teachers_5], d_out=256)
        gpa3f_tr, gpa3f_ev = cl.gpa_consensus([Ztr[k] for k in teachers_3f], [Zev[k] for k in teachers_3f], n_iters=10)
        gcca3f_tr, gcca3f_ev = fit_whitened_gcca([Ztr[k] for k in teachers_3f], [Zev[k] for k in teachers_3f], d_out=256)
        gpa3o_tr, gpa3o_ev = cl.gpa_consensus([Ztr[k] for k in teachers_3orig], [Zev[k] for k in teachers_3orig], n_iters=10)
        gcca3o_tr, gcca3o_ev = fit_whitened_gcca([Ztr[k] for k in teachers_3orig], [Zev[k] for k in teachers_3orig], d_out=256)

        pack[f"myth5_gpa_{dep}_tr"] = gpa5_tr.astype(np.float32)
        pack[f"myth5_gcca_{dep}_tr"] = gcca5_tr.astype(np.float32)
        pack[f"myth3f_gpa_{dep}_tr"] = gpa3f_tr.astype(np.float32)
        pack[f"myth3f_gcca_{dep}_tr"] = gcca3f_tr.astype(np.float32)
        # Drop-in alias for Qwen3-0.6B scripts (`myth_gcca_{30,50,70}_tr`)
        if dep in (30, 50, 70):
            pack[f"myth_gcca_{dep}_tr"] = gcca5_tr.astype(np.float32)
            pack[f"myth_gpa_{dep}_tr"] = gpa5_tr.astype(np.float32)
        for bk in blinds:
            pack[f"{bk}_{dep}_ev"] = Zev[bk].astype(np.float32)

        res_dep = {}
        cands = [(k, Zev[k]) for k in teachers_5] + [
            ("GPA_3Orig", gpa3o_ev), ("GCCA_3Orig", gcca3o_ev),
            ("GPA_3Frontier", gpa3f_ev), ("GCCA_3Frontier", gcca3f_ev),
            ("GPA_5Fam", gpa5_ev), ("GCCA_5Fam", gcca5_ev),
        ]
        for name, arr in cands:
            sc = {bk: cl.eval_oof_2fold(arr, Zev[bk], grps_list) for bk in blinds}
            sc["mean_r2_frob"] = round(float(np.mean([sc[b]["r2_frob"] for b in blinds])), 5)
            sc["mean_top1"] = round(float(np.mean([sc[b]["top1"] for b in blinds])), 5)
            res_dep[name] = sc
        report["by_depth"][f"depth_{dep}"] = res_dep
        print(
            f"[EXP264] DEPTH {dep:2d}% | "
            f"Inkling2 r2={res_dep.get('inkling2_mini',{}).get('mean_r2_frob',0):.4f} top1={res_dep.get('inkling2_mini',{}).get('mean_top1',0):.3f} | "
            f"GPA_3O={res_dep['GPA_3Orig']['mean_r2_frob']:.4f} GPA_3F={res_dep['GPA_3Frontier']['mean_r2_frob']:.4f} GPA_5F={res_dep['GPA_5Fam']['mean_r2_frob']:.4f} | "
            f"GCCA_5F top1={res_dep['GCCA_5Fam']['mean_top1']:.4f} (3O={res_dep['GCCA_3Orig']['mean_top1']:.4f})",
            flush=True,
        )

    out_npz = out_dir / "targets_world_myth_5fam_gcca_gpa.npz"
    cl._atomic_savez(out_npz, **pack)
    (out_dir / "world_myth_5fam_blind_oof_report.json").write_text(json.dumps(report, indent=2))
    print(f"[EXP264] ALL DONE! Saved {out_npz} ({out_npz.stat().st_size/1e6:.1f} MB)", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-work", type=int, default=100)
    ap.add_argument("--only-models", type=str, default="")
    args = ap.parse_args()
    CACHE_DIR.mkdir(parents=True, exist_ok=True)

    tr_all = [json.loads(l) for l in open(DATA_DIR / "world_myth_train.jsonl") if l.strip()]
    ev_rows = [json.loads(l) for l in open(DATA_DIR / "world_myth_eval.jsonl") if l.strip()]
    tr_rows = stratify_balanced(tr_all, per_work=args.per_work)
    h = hashlib.sha256()
    for r in tr_rows + ev_rows:
        h.update(r["id"].encode())
    sig = h.hexdigest()[:16]
    print(f"[EXP264] Balanced World-Myth pool: train={len(tr_rows)} passages, locked zero-shot eval={len(ev_rows)} passages (sig={sig})", flush=True)

    wanted = [x.strip() for x in args.only_models.split(",") if x.strip()] or list(MODEL_SPECS.keys())
    for k in wanted:
        mpath = MODEL_SPECS[k]
        if k == "qwen38_27b" and not Path(mpath).exists():
            print(f"[EXP264] Skipping {k} (not found at {mpath})", flush=True)
            continue
        extract_model_mlx(k, mpath, tr_rows, ev_rows, CACHE_DIR, sig)
    if not args.only_models:
        analyze_and_pack(tr_rows, ev_rows, CACHE_DIR, ROOT)


if __name__ == "__main__":
    main()
