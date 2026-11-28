"""Experiment 267: 5-Family, 6-Depth (`15, 30, 50, 70, 85, 90%`) AST-Dense `JPL-Code` (Native Mac MLX).

Matches the exact 6 depths (`15, 30, 50, 70, 85, 90%`) and exact 5-family frontier consensus
(`Gemma 4 31B`, `Qwen3.8-27B`, `Inkling-2-Mini` 48-visit Looped MoE, `Llama 3.1 8B`, `Mistral 7B` ->
strictly blind `Phi-4` + `OLMo 3`) used in `Exp 264–266` (`World Myth`, `Torah HE`, `Bible EN`, `Logic`),
enabling TRUE SYMMETRIC 4-Depth (`30/50/70/85%` -> `L8, L14, L19, L23`) balanced `JPL-Code + JPL-All4-Mega`
training and full `5x5` cross-canon transfer (`Myth / Bible / Torah / Logic / Python Code`)!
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
CACHE_DIR = ROOT / "cache"
EXP258 = ROOT.parent / "exp258_code_lattice"
EXP261 = ROOT.parent / "exp261_whole_model"
EXP264 = ROOT.parent / "exp264_world_myth_jung"

for p in (str(EXP258), str(EXP264)):
    if p not in sys.path:
        sys.path.insert(0, p)

import extract_and_align_code_lattice as cl  # noqa: E402
import extract_world_myth_5fam_mlx as e264  # noqa: E402

DEPTHS = (15, 30, 50, 70, 85, 90)
DEPTH_FRACS = {15: 0.15, 30: 0.30, 50: 0.50, 70: 0.70, 85: 0.85, 90: 0.90}
MODEL_SPECS = e264.MODEL_SPECS


def extract_code_model_mlx(key: str, model_path: str, tr_rows, ev_rows, sig: str):
    out_npz = CACHE_DIR / f"raw_code5f_{key}.npz"
    if out_npz.exists():
        try:
            with np.load(out_npz) as d:
                if str(d["sig"].item()) == sig and str(d["model_path"].item()) == model_path:
                    print(f"[EXP267] Verified cache for {key}, skipping.", flush=True)
                    return
        except Exception:
            pass

    import mlx.core as mx
    from mlx_lm import load

    mx.set_cache_limit(2 << 30)
    t0 = time.time()
    print(f"[EXP267] Loading {key} ({model_path})...", flush=True)
    model, tok = load(model_path)
    layers, n_visits = e264.find_layers_and_visits(model)
    tgt_visit = {d: max(1, min(n_visits - 2, int(round(DEPTH_FRACS[d] * (n_visits - 1))))) for d in DEPTHS}
    visit_to_depth = {v: d for d, v in tgt_visit.items()}
    print(f"[EXP267] {key}: physical_L={len(layers)}, logical_visits={n_visits}, hooked_visits={tgt_visit}", flush=True)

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
                print(f"[EXP267] {key} smoke check OK! visits={visit_ctr[0]}, shapes={ {d: tuple(rec_buf[d].shape) for d in DEPTHS} }", flush=True)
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
            if (idx + 1) % 400 == 0 or idx == len(rows) - 1:
                print(f"[EXP267] {key} [{tag}] {idx+1}/{len(rows)} ok={sum(row_ok)} ({time.time()-t0:.1f}s)", flush=True)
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
    print(f"[EXP267] SAVED {out_npz.name} in {time.time()-t0:.1f}s", flush=True)


def analyze_and_pack(tr_rows, ev_rows):
    from transformers import AutoTokenizer

    all_keys = [k for k in MODEL_SPECS if (CACHE_DIR / f"raw_code5f_{k}.npz").exists()]
    raw = {k: dict(np.load(CACHE_DIR / f"raw_code5f_{k}.npz", allow_pickle=True)) for k in all_keys}
    qtok = AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B")
    q_enc = lambda s: qtok.encode(s, add_special_tokens=False)

    def build_keep(rows, pfx):
        keep, ids_l, pts_l, ids_o, pts_o, grps = [], [], [], [0], [0], []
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
                grps.extend([str(r.get("id", i))] * ns)
                kept_rows.append(r)
        return (np.array(keep, dtype=bool), np.array(ids_l, dtype=np.int32), np.array(ids_o, dtype=np.int64),
                np.array(pts_l, dtype=np.int32), np.array(pts_o, dtype=np.int64), np.array(grps), kept_rows)

    tr_k, tr_if, tr_io, tr_pf, tr_po, _, tr_kept = build_keep(tr_rows, "tr")
    ev_k, ev_if, ev_io, ev_pf, ev_po, ev_g, ev_kept = build_keep(ev_rows, "ev")
    grps_list = ev_g.tolist()

    teachers_5 = [k for k in ("gemma4_31b", "qwen38_27b", "inkling2_mini", "llama31_8b", "mistral7b") if k in all_keys]
    teachers_3orig = [k for k in ("gemma4_31b", "llama31_8b", "mistral7b") if k in all_keys]
    blinds = [k for k in ("phi4_mini", "olmo3_7b") if k in all_keys]
    print(f"[EXP267] Aligned 5-Fam 6-Depth Code Lattice ({teachers_5} -> blind {blinds}): "
          f"train={int(tr_k.sum())} ({len(tr_pf)} pts), eval={int(ev_k.sum())} ({len(ev_pf)} pts)", flush=True)

    (ROOT / "code_5fam_aligned_train.jsonl").write_text("\n".join(json.dumps(r) for r in tr_kept) + "\n")
    (ROOT / "code_5fam_aligned_eval.jsonl").write_text("\n".join(json.dumps(r) for r in ev_kept) + "\n")

    pack = dict(tr_ids_flat=tr_if, tr_ids_off=tr_io, tr_pts_flat=tr_pf, tr_pts_off=tr_po,
                ev_ids_flat=ev_if, ev_ids_off=ev_io, ev_pts_flat=ev_pf, ev_pts_off=ev_po,
                ev_pt_groups=ev_g)
    report = {
        "all_models": all_keys, "teachers_5fam": teachers_5, "blind_judges": blinds,
        "n_train_fns": int(tr_k.sum()), "n_train_pts": int(len(tr_pf)),
        "n_eval_fns": int(ev_k.sum()), "n_eval_pts": int(len(ev_pf)), "by_depth": {},
    }

    for dep in DEPTHS:
        Ztr, Zev = {}, {}
        for k in all_keys:
            Ztr[k], Zev[k], _ = cl.pca_project(
                cl._slice_keep(raw[k][f"tr_pts_{dep}"], raw[k]["tr_cnt"], raw[k]["tr_ok"], tr_k),
                cl._slice_keep(raw[k][f"ev_pts_{dep}"], raw[k]["ev_cnt"], raw[k]["ev_ok"], ev_k), d_out=256)

        gpa5_tr, gpa5_ev = cl.gpa_consensus([Ztr[k] for k in teachers_5], [Zev[k] for k in teachers_5], n_iters=10)
        gcca5_tr, gcca5_ev = e264.fit_whitened_gcca([Ztr[k] for k in teachers_5], [Zev[k] for k in teachers_5], d_out=256)
        gpa3o_tr, gpa3o_ev = cl.gpa_consensus([Ztr[k] for k in teachers_3orig], [Zev[k] for k in teachers_3orig], n_iters=10)
        gcca3o_tr, gcca3o_ev = e264.fit_whitened_gcca([Ztr[k] for k in teachers_3orig], [Zev[k] for k in teachers_3orig], d_out=256)

        pack[f"code5_gpa_{dep}_tr"] = gpa5_tr.astype(np.float32)
        pack[f"code5_gcca_{dep}_tr"] = gcca5_tr.astype(np.float32)
        pack[f"myth5_gcca_{dep}_tr"] = gcca5_tr.astype(np.float32)  # uniform drop-in key alias
        pack[f"myth5_gpa_{dep}_tr"] = gpa5_tr.astype(np.float32)
        for bk in blinds:
            pack[f"{bk}_{dep}_ev"] = Zev[bk].astype(np.float32)

        res_dep = {}
        cands = [(k, Zev[k]) for k in teachers_5] + [
            ("GPA_3Orig", gpa3o_ev), ("GCCA_3Orig", gcca3o_ev),
            ("GPA_5Fam", gpa5_ev), ("GCCA_5Fam", gcca5_ev),
        ]
        for name, arr in cands:
            sc = {bk: cl.eval_oof_2fold(arr, Zev[bk], grps_list) for bk in blinds}
            sc["mean_r2_frob"] = round(float(np.mean([sc[b]["r2_frob"] for b in blinds])), 5)
            sc["mean_top1"] = round(float(np.mean([sc[b]["top1"] for b in blinds])), 5)
            res_dep[name] = sc
        report["by_depth"][f"depth_{dep}"] = res_dep
        print(
            f"[EXP267] CODE DEPTH {dep:2d}% | "
            f"31B={res_dep['gemma4_31b']['mean_r2_frob']:.4f}/{res_dep['gemma4_31b']['mean_top1']:.3f} | "
            f"Inkling2={res_dep['inkling2_mini']['mean_r2_frob']:.4f}/{res_dep['inkling2_mini']['mean_top1']:.3f} | "
            f"GPA_3O={res_dep['GPA_3Orig']['mean_r2_frob']:.4f} -> GPA_5F={res_dep['GPA_5Fam']['mean_r2_frob']:.4f} | "
            f"GCCA_5F top1={res_dep['GCCA_5Fam']['mean_top1']:.4f} (3O={res_dep['GCCA_3Orig']['mean_top1']:.4f})",
            flush=True,
        )

    out_npz = ROOT / "targets_code_5fam_6depth_gcca_gpa.npz"
    cl._atomic_savez(out_npz, **pack)
    (ROOT / "code_5fam_6depth_report.json").write_text(json.dumps(report, indent=2))
    print(f"[EXP267] ALL DONE! Saved {out_npz} ({out_npz.stat().st_size/1e6:.1f} MB)", flush=True)


def main():
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    tr_rows = [json.loads(l) for l in open(EXP261 / "code_train_ast_dense.jsonl") if l.strip()]
    ev_rows = [json.loads(l) for l in open(EXP261 / "code_eval_ast_dense.jsonl") if l.strip()]
    h = hashlib.sha256()
    for r in tr_rows + ev_rows:
        h.update(str(r.get("id", "")).encode())
    sig = h.hexdigest()[:16]
    print(f"[EXP267] AST-Dense Python Code: train={len(tr_rows)}, eval={len(ev_rows)} (sig={sig})", flush=True)
    for k, mpath in MODEL_SPECS.items():
        extract_code_model_mlx(k, mpath, tr_rows, ev_rows, sig)
    analyze_and_pack(tr_rows, ev_rows)


if __name__ == "__main__":
    main()
