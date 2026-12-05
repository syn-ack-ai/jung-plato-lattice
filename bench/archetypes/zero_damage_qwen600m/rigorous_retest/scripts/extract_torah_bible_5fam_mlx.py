"""Experiment 265: 5-Family Platonic & Jungian Shape Extraction for Hebrew Torah, English Bible & Combined World-Myth Mega-Crystal (Native Mac MLX).

Extracts 6 whole-model depths (`15, 30, 50, 70, 85, 90%`) across ALL 7 models (5 Frontier Consensus Teachers:
`Gemma 4 31B`, `Qwen3.8-27B`, `Inkling-2-Mini` 48-visit Looped MoE, `Llama 3.1 8B`, `Mistral 7B` + 2 Strictly Blind
Auditors: `Phi-4-mini`, `OLMo 3 7B`) on BOTH:
  - Hebrew Torah (train: Genesis-Numbers; locked zero-shot eval: Hebrew Deuteronomy)
  - English Bible KJV (train: 63 books; locked zero-shot eval: parallel English Deuteronomy + Job + Luke)

Then reuses ALREADY-EXTRACTED `exp264_world_myth_jung/cache/raw_world_myth_*.npz` (ZERO redundant compute!) to build:
  1. `targets_torah_hebrew_5fam_gcca_gpa.npz`             (Pure Hebrew Torah 5-Family Platonic Lattice)
  2. `targets_bible_english_5fam_gcca_gpa.npz`            (Pure English Bible 5-Family Platonic Lattice)
  3. `targets_combined_myth_bible_torah_5fam_gcca_gpa.npz` (Combined World-Myth + Bible + Hebrew Torah Mega-Crystal!)
  4. `torah_bible_myth_platonic_shape_report.json`:
       - Blind `Phi-4 + OLMo 3` zero-shot cross-book `r2_frob` & `Top-1` for Hebrew Torah, English Bible,
         World Myth, and Combined Mega-Crystal (including individual `Inkling-2-Mini`, `31B`, `Qwen27B` vs 5-Fam!)
       - Cross-Script Zero-Shot Translation Retrieval: Biblical Hebrew *Deuteronomy* <-> English *Deuteronomy*!
       - Cross-Canon Platonic Shape Transfer Matrix: Train on {Hebrew Torah, English Bible, World Myth} -> Eval zero-shot on ALL 3!
       - Jungian / Platonic Shared Subspace Geometry (principal subspace cosines & narrative arc transfer across canons)!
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
DATA_DIR = ROOT / "data"
CACHE_DIR = ROOT / "cache"
EXP258 = ROOT.parent / "exp258_code_lattice"
EXP264 = ROOT.parent / "exp264_world_myth_jung"
for p in (str(EXP258), str(EXP264)):
    if p not in sys.path:
        sys.path.insert(0, p)

import extract_and_align_code_lattice as cl  # noqa: E402
import extract_world_myth_5fam_mlx as e264  # noqa: E402

DEPTHS = e264.DEPTHS
DEPTH_FRACS = e264.DEPTH_FRACS
MODEL_SPECS = e264.MODEL_SPECS


def extract_both_corpora_mlx(key: str, model_path: str, he_tr, he_ev, en_tr, en_ev, sig: str):
    out_npz = CACHE_DIR / f"raw_torah_bible_{key}.npz"
    if out_npz.exists():
        try:
            with np.load(out_npz) as d:
                if str(d["sig"].item()) == sig and str(d["model_path"].item()) == model_path:
                    print(f"[EXP265] Verified cache for {key}, skipping.", flush=True)
                    return
        except Exception:
            pass

    import mlx.core as mx
    from mlx_lm import load

    mx.set_cache_limit(2 << 30)
    t0 = time.time()
    print(f"[EXP265] Loading {key} ({model_path})...", flush=True)
    model, tok = load(model_path)
    layers, n_visits = e264.find_layers_and_visits(model)
    tgt_visit = {d: max(1, min(n_visits - 2, int(round(DEPTH_FRACS[d] * (n_visits - 1))))) for d in DEPTHS}
    visit_to_depth = {v: d for d, v in tgt_visit.items()}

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
            if idx == 0 and tag == "he_tr":
                assert visit_ctr[0] == n_visits, f"Expected {n_visits} visits on {key}, got {visit_ctr[0]}"
            arr_idx = mx.array(pt_idxs)
            tmp_h = {d: rec_buf[d].astype(mx.float32)[arr_idx] for d in DEPTHS}
            mx.eval(*tmp_h.values())
            finite, np_h = True, {}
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
            if (idx + 1) % 250 == 0 or idx == len(rows) - 1:
                print(f"[EXP265] {key} [{tag}] {idx+1}/{len(rows)} ok={sum(row_ok)} ({time.time()-t0:.1f}s)", flush=True)
        return {d: np.concatenate(pts_vecs[d], axis=0) for d in DEPTHS}, np.array(pt_cnts, dtype=np.int32), np.array(row_ok, dtype=bool)

    pools = {}
    try:
        for tag, rows in [("he_tr", he_tr), ("he_ev", he_ev), ("en_tr", en_tr), ("en_ev", en_ev)]:
            pools[tag] = run_pool(rows, tag)
    finally:
        for cls, orig in patched.items():
            cls.__call__ = orig
        del model, tok
        gc.collect()
        mx.clear_cache()

    save_d = {"num_layers": np.int32(len(layers)), "num_visits": np.int32(n_visits),
              "sig": np.array(sig), "model_path": np.array(model_path)}
    pack = lambda a: a.astype(np.float16) if np.abs(a).max() < 6e4 else a.astype(np.float32)
    for tag, (pts_d, cnt, ok) in pools.items():
        save_d[f"{tag}_cnt"] = cnt
        save_d[f"{tag}_ok"] = ok
        for d in DEPTHS:
            save_d[f"{tag}_pts_{d}"] = pack(pts_d[d])
    cl._atomic_savez(out_npz, **save_d)
    print(f"[EXP265] SAVED {out_npz.name} in {time.time()-t0:.1f}s", flush=True)


def build_single_lattice(name, tr_rows, ev_rows, raw_by_k, pfx_tr, pfx_ev, q_enc, teachers_5, blinds, out_npz):
    all_keys = list(raw_by_k.keys())

    def build_keep(rows, pfx):
        keep, ids_l, pts_l, ids_o, pts_o, grps, rids, arcs = [], [], [], [0], [0], [], [], []
        kept_rows = []
        for i, r in enumerate(rows):
            ns = len(r["segs"])
            ok_m = all(bool(raw_by_k[k][f"{pfx}_ok"][i]) and int(raw_by_k[k][f"{pfx}_cnt"][i]) == ns for k in all_keys)
            q_ids, q_pts = cl.boundary_token_indices(q_enc, r["segs"], allow_merge_tie=True)
            ok = ok_m and (4 <= len(q_ids) <= 512) and (len(q_pts) == ns)
            keep.append(ok)
            if ok:
                ids_l.extend(q_ids); pts_l.extend(q_pts)
                ids_o.append(len(ids_l)); pts_o.append(len(pts_l))
                grps.extend([r["id"]] * ns); rids.append(r["id"])
                arcs.extend([float(r.get("arc_pos", 0.5))] * ns)
                kept_rows.append(r)
        return (np.array(keep, dtype=bool), np.array(ids_l, dtype=np.int32), np.array(ids_o, dtype=np.int64),
                np.array(pts_l, dtype=np.int32), np.array(pts_o, dtype=np.int64),
                np.array(grps), rids, np.array(arcs, dtype=np.float32), kept_rows)

    tr_k, tr_if, tr_io, tr_pf, tr_po, tr_g, tr_rids, tr_arc, tr_kept = build_keep(tr_rows, pfx_tr)
    ev_k, ev_if, ev_io, ev_pf, ev_po, ev_g, ev_rids, ev_arc, ev_kept = build_keep(ev_rows, pfx_ev)
    grps_list = ev_g.tolist()
    print(f"[EXP265:{name}] Aligned across {len(all_keys)} models: train={int(tr_k.sum())} ({len(tr_pf)} pts), eval={int(ev_k.sum())} ({len(ev_pf)} pts)", flush=True)

    pack = dict(tr_ids_flat=tr_if, tr_ids_off=tr_io, tr_pts_flat=tr_pf, tr_pts_off=tr_po,
                ev_ids_flat=ev_if, ev_ids_off=ev_io, ev_pts_flat=ev_pf, ev_pts_off=ev_po,
                ev_pt_groups=ev_g, tr_arcs=tr_arc, ev_arcs=ev_arc)
    rep = {"name": name, "n_train_passages": int(tr_k.sum()), "n_train_pts": int(len(tr_pf)),
           "n_eval_passages": int(ev_k.sum()), "n_eval_pts": int(len(ev_pf)), "by_depth": {}}
    ev_states = {}  # dep -> {"gcca5": ..., "gpa5": ..., "blinds": ..., "raw_t": ...}

    for dep in DEPTHS:
        Ztr, Zev = {}, {}
        for k in all_keys:
            Ztr[k], Zev[k], _ = cl.pca_project(
                cl._slice_keep(raw_by_k[k][f"{pfx_tr}_pts_{dep}"], raw_by_k[k][f"{pfx_tr}_cnt"], raw_by_k[k][f"{pfx_tr}_ok"], tr_k),
                cl._slice_keep(raw_by_k[k][f"{pfx_ev}_pts_{dep}"], raw_by_k[k][f"{pfx_ev}_cnt"], raw_by_k[k][f"{pfx_ev}_ok"], ev_k), d_out=256)
        gpa5_tr, gpa5_ev = cl.gpa_consensus([Ztr[k] for k in teachers_5], [Zev[k] for k in teachers_5], n_iters=10)
        gcca5_tr, gcca5_ev = e264.fit_whitened_gcca([Ztr[k] for k in teachers_5], [Zev[k] for k in teachers_5], d_out=256)

        pack[f"myth5_gpa_{dep}_tr"] = gpa5_tr.astype(np.float32)
        pack[f"myth5_gcca_{dep}_tr"] = gcca5_tr.astype(np.float32)
        if dep in (30, 50, 70):
            pack[f"myth_gcca_{dep}_tr"] = gcca5_tr.astype(np.float32)
            pack[f"myth_gpa_{dep}_tr"] = gpa5_tr.astype(np.float32)
        for bk in blinds:
            pack[f"{bk}_{dep}_ev"] = Zev[bk].astype(np.float32)

        ev_states[dep] = {"gcca5_ev": gcca5_ev, "gpa5_ev": gpa5_ev, "ev_g": ev_g, "ev_kept": ev_kept,
                          "tr_kept": tr_kept, "tr_k": tr_k, "ev_k": ev_k}
        res_dep = {}
        for tag, arr in [(k, Zev[k]) for k in teachers_5] + [("GPA_5Fam", gpa5_ev), ("GCCA_5Fam", gcca5_ev)]:
            sc = {bk: cl.eval_oof_2fold(arr, Zev[bk], grps_list) for bk in blinds}
            sc["mean_r2_frob"] = round(float(np.mean([sc[b]["r2_frob"] for b in blinds])), 5)
            sc["mean_top1"] = round(float(np.mean([sc[b]["top1"] for b in blinds])), 5)
            res_dep[tag] = sc
        rep["by_depth"][f"depth_{dep}"] = res_dep
        print(
            f"[EXP265:{name}] D={dep:2d}% | Inkling2 r2={res_dep.get('inkling2_mini',{}).get('mean_r2_frob',0):.4f} "
            f"31B={res_dep['gemma4_31b']['mean_r2_frob']:.4f} | "
            f"GPA_5F={res_dep['GPA_5Fam']['mean_r2_frob']:.4f} | GCCA_5F top1={res_dep['GCCA_5Fam']['mean_top1']:.4f}",
            flush=True,
        )

    cl._atomic_savez(out_npz, **pack)
    return rep, (tr_k, ev_k, tr_if, tr_io, tr_pf, tr_po, ev_if, ev_io, ev_pf, ev_po, ev_g, ev_kept)


def cross_script_and_combined_analysis(he_tr, he_ev, en_tr, en_ev, raw_tb, q_enc, teachers_5, blinds):
    """Build Combined Mega-Crystal (World-Myth + English Bible + Hebrew Torah) AND run:
       1. Cross-Script Zero-Shot Parallel Retrieval (Biblical Hebrew Deuteronomy <-> English Deuteronomy!)
       2. Cross-Canon Platonic Shape Transfer Matrix (World Myth <-> English Bible <-> Hebrew Torah!)
       3. Shared Platonic/Jungian Subspace Principal Angles across all 3 canons!
    """
    # Load already-extracted Exp 264 World-Myth raw activations!
    w_tr = e264.stratify_balanced([json.loads(l) for l in open(EXP264 / "data" / "world_myth_train.jsonl") if l.strip()], per_work=100)
    w_ev = [json.loads(l) for l in open(EXP264 / "data" / "world_myth_eval.jsonl") if l.strip()]
    all_keys = list(raw_tb.keys())
    raw_wm = {k: dict(np.load(EXP264 / "cache" / f"raw_world_myth_{k}.npz", allow_pickle=True)) for k in all_keys}

    def get_keep_and_tokens(rows, raw_d, pfx):
        keep, ids_l, pts_l, ids_o, pts_o, grps, kept_r = [], [], [], [0], [0], [], []
        for i, r in enumerate(rows):
            ns = len(r["segs"])
            ok_m = all(bool(raw_d[k][f"{pfx}_ok"][i]) and int(raw_d[k][f"{pfx}_cnt"][i]) == ns for k in all_keys)
            q_ids, q_pts = cl.boundary_token_indices(q_enc, r["segs"], allow_merge_tie=True)
            ok = ok_m and (4 <= len(q_ids) <= 512) and (len(q_pts) == ns)
            keep.append(ok)
            if ok:
                ids_l.extend(q_ids); pts_l.extend(q_pts)
                ids_o.append(len(ids_l)); pts_o.append(len(pts_l))
                grps.extend([r["id"]] * ns); kept_r.append(r)
        return np.array(keep, dtype=bool), np.array(ids_l, dtype=np.int32), np.array(ids_o, dtype=np.int64), np.array(pts_l, dtype=np.int32), np.array(pts_o, dtype=np.int64), np.array(grps), kept_r

    k_wm_tr, if_wm, io_wm, pf_wm, po_wm, _, kr_wm_tr = get_keep_and_tokens(w_tr, raw_wm, "tr")
    k_wm_ev, _, _, _, _, g_wm_ev, _ = get_keep_and_tokens(w_ev, raw_wm, "ev")
    k_en_tr, if_en, io_en, pf_en, po_en, _, kr_en_tr = get_keep_and_tokens(en_tr, raw_tb, "en_tr")
    k_en_ev, _, _, _, _, g_en_ev, kr_en_ev = get_keep_and_tokens(en_ev, raw_tb, "en_ev")
    k_he_tr, if_he, io_he, pf_he, po_he, _, kr_he_tr = get_keep_and_tokens(he_tr, raw_tb, "he_tr")
    k_he_ev, _, _, _, _, g_he_ev, kr_he_ev = get_keep_and_tokens(he_ev, raw_tb, "he_ev")

    # Concatenate Qwen3-0.6B token arrays cleanly for Combined Mega-Crystal!
    def cat_ragged(flats, offs):
        out_f = np.concatenate(flats, axis=0)
        out_o = [0]
        base = 0
        for off in offs:
            for x in off[1:]:
                out_o.append(base + int(x))
            base = out_o[-1]
        return out_f, np.array(out_o, dtype=np.int64)

    comb_if, comb_io = cat_ragged([if_wm, if_en, if_he], [io_wm, io_en, io_he])
    comb_pf, comb_po = cat_ragged([pf_wm, pf_en, pf_he], [po_wm, po_en, po_he])
    comb_ev_g = np.concatenate([g_wm_ev, g_en_ev, g_he_ev], axis=0)
    print(f"[EXP265:COMBINED] Mega-Crystal train={len(comb_io)-1} passages ({len(comb_pf)} pts: WM={len(pf_wm)}, EN={len(pf_en)}, HE={len(pf_he)})", flush=True)

    # Save aligned segments JSONL for Gemma 4 E4B retokenization!
    (DATA_DIR / "combined_myth_bible_torah_aligned_train.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in (kr_wm_tr + kr_en_tr + kr_he_tr)) + "\n", encoding="utf-8"
    )

    pack = dict(tr_ids_flat=comb_if, tr_ids_off=comb_io, tr_pts_flat=comb_pf, tr_pts_off=comb_po,
                ev_pt_groups=comb_ev_g)
    comb_report = {"n_train_passages": int(len(comb_io) - 1), "n_train_pts": int(len(comb_pf)),
                   "by_depth": {}, "cross_script_he_en_deuteronomy": {}, "cross_canon_transfer": {}, "subspace_overlap": {}}

    # Match exact 1-to-1 parallel verses between kept Hebrew Deuteronomy & kept English Deuteronomy!
    he_id_to_pts = {}
    cur = 0
    for r in kr_he_ev:
        ns = len(r["segs"])
        he_id_to_pts[r["id"]] = (cur, cur + ns)
        cur += ns
    en_par_idx, he_par_idx = [], []
    cur = 0
    for r in kr_en_ev:
        ns = len(r["segs"])
        hid = r.get("parallel_he_id")
        if hid and hid in he_id_to_pts and (he_id_to_pts[hid][1] - he_id_to_pts[hid][0]) == ns:
            hs, he = he_id_to_pts[hid]
            he_par_idx.extend(range(hs, he))
            en_par_idx.extend(range(cur, cur + ns))
        cur += ns
    he_par_idx, en_par_idx = np.array(he_par_idx, dtype=np.int64), np.array(en_par_idx, dtype=np.int64)
    print(f"[EXP265:CROSS_SCRIPT] Exact 1-to-1 parallel Hebrew<->English Deuteronomy verse checkpoints: N={len(he_par_idx)}", flush=True)

    for dep in DEPTHS:
        # Slice raw activations per canon for every model
        X_wm_tr, X_wm_ev, X_en_tr, X_en_ev, X_he_tr, X_he_ev = {}, {}, {}, {}, {}, {}
        for k in all_keys:
            X_wm_tr[k] = cl._slice_keep(raw_wm[k][f"tr_pts_{dep}"], raw_wm[k]["tr_cnt"], raw_wm[k]["tr_ok"], k_wm_tr)
            X_wm_ev[k] = cl._slice_keep(raw_wm[k][f"ev_pts_{dep}"], raw_wm[k]["ev_cnt"], raw_wm[k]["ev_ok"], k_wm_ev)
            X_en_tr[k] = cl._slice_keep(raw_tb[k][f"en_tr_pts_{dep}"], raw_tb[k]["en_tr_cnt"], raw_tb[k]["en_tr_ok"], k_en_tr)
            X_en_ev[k] = cl._slice_keep(raw_tb[k][f"en_ev_pts_{dep}"], raw_tb[k]["en_ev_cnt"], raw_tb[k]["en_ev_ok"], k_en_ev)
            X_he_tr[k] = cl._slice_keep(raw_tb[k][f"he_tr_pts_{dep}"], raw_tb[k]["he_tr_cnt"], raw_tb[k]["he_tr_ok"], k_he_tr)
            X_he_ev[k] = cl._slice_keep(raw_tb[k][f"he_ev_pts_{dep}"], raw_tb[k]["he_ev_cnt"], raw_tb[k]["he_ev_ok"], k_he_ev)

        # Joint PCA fit on Combined Train (WM + EN + HE) so all 3 canons live in ONE exact shared coordinate space!
        Z_tr_comb, Z_wm_ev, Z_en_ev, Z_he_ev = {}, {}, {}, {}
        Z_wm_tr_j, Z_en_tr_j, Z_he_tr_j = {}, {}, {}
        n_wm, n_en = len(pf_wm), len(pf_en)
        for k in all_keys:
            X_tr_all = np.concatenate([X_wm_tr[k], X_en_tr[k], X_he_tr[k]], axis=0)
            X_ev_all = np.concatenate([X_wm_ev[k], X_en_ev[k], X_he_ev[k]], axis=0)
            Ztr, Zev, _ = cl.pca_project(X_tr_all, X_ev_all, d_out=256)
            Z_tr_comb[k] = Ztr
            Z_wm_tr_j[k] = Ztr[:n_wm]
            Z_en_tr_j[k] = Ztr[n_wm : n_wm + n_en]
            Z_he_tr_j[k] = Ztr[n_wm + n_en :]
            ne1, ne2 = len(g_wm_ev), len(g_en_ev)
            Z_wm_ev[k] = Zev[:ne1]
            Z_en_ev[k] = Zev[ne1 : ne1 + ne2]
            Z_he_ev[k] = Zev[ne1 + ne2 :]

        # Combined 5-Family GPA & Whitened GCCA
        Z_ev_all_by_k = {k: np.concatenate([Z_wm_ev[k], Z_en_ev[k], Z_he_ev[k]], axis=0) for k in all_keys}
        gpa_tr, gpa_ev = cl.gpa_consensus([Z_tr_comb[k] for k in teachers_5], [Z_ev_all_by_k[k] for k in teachers_5], n_iters=10)
        gcca_tr, gcca_ev = e264.fit_whitened_gcca([Z_tr_comb[k] for k in teachers_5], [Z_ev_all_by_k[k] for k in teachers_5], d_out=256)

        pack[f"myth5_gpa_{dep}_tr"] = gpa_tr.astype(np.float32)
        pack[f"myth5_gcca_{dep}_tr"] = gcca_tr.astype(np.float32)
        if dep in (30, 50, 70):
            pack[f"myth_gcca_{dep}_tr"] = gcca_tr.astype(np.float32)
            pack[f"myth_gpa_{dep}_tr"] = gpa_tr.astype(np.float32)

        # Evaluate Combined Mega-Crystal separately on EVERY locked holdout (WM, EN, HE)!
        ne1, ne2 = len(g_wm_ev), len(g_en_ev)
        dep_res = {}
        for cname, sl, gl in [("world_myth_eval", slice(0, ne1), g_wm_ev.tolist()),
                              ("bible_en_eval", slice(ne1, ne1 + ne2), g_en_ev.tolist()),
                              ("torah_he_eval", slice(ne1 + ne2, None), g_he_ev.tolist())]:
            sc_gpa = {bk: cl.eval_oof_2fold(gpa_ev[sl], Z_ev_all_by_k[bk][sl], gl) for bk in blinds}
            sc_gcca = {bk: cl.eval_oof_2fold(gcca_ev[sl], Z_ev_all_by_k[bk][sl], gl) for bk in blinds}
            dep_res[cname] = {
                "GPA_5F_r2": round(float(np.mean([sc_gpa[b]["r2_frob"] for b in blinds])), 5),
                "GCCA_5F_top1": round(float(np.mean([sc_gcca[b]["top1"] for b in blinds])), 5),
            }
        comb_report["by_depth"][f"depth_{dep}"] = dep_res

        # CROSS-SCRIPT ZERO-SHOT PARALLEL RETRIEVAL (Hebrew Deuteronomy <-> English Deuteronomy in 5-Fam Platonic Space!)
        if len(he_par_idx) >= 50:
            V_he = gcca_ev[ne1 + ne2 :][he_par_idx]
            V_en = gcca_ev[ne1 : ne1 + ne2][en_par_idx]
            V_he_n = V_he / (np.linalg.norm(V_he, axis=1, keepdims=True) + 1e-12)
            V_en_n = V_en / (np.linalg.norm(V_en, axis=1, keepdims=True) + 1e-12)
            sim = V_he_n @ V_en_n.T
            # Zero-shot direct cosine retrieval (NO translation supervision!) + Procrustes-aligned cross-script retrieval (2-fold OOF)
            direct_top1 = float(np.mean(np.argmax(sim, axis=1) == np.arange(len(sim))))
            direct_top5 = float(np.mean([i in np.argsort(sim[i])[-5:] for i in range(len(sim))]))
            direct_cos = float(np.mean(np.sum(V_he_n * V_en_n, axis=1)))
            # Procrustes-aligned OOF retrieval across Hebrew->English in Platonic space (2-fold by passage!)
            mid = len(V_he) // 2
            top1_oof, top5_oof = [], []
            for tr_s, te_s in [(slice(0, mid), slice(mid, None)), (slice(mid, None), slice(0, mid))]:
                # Exact orthogonal Procrustes from Hebrew Platonic coords -> English Platonic coords
                A, B = V_he[tr_s], V_en[tr_s]
                ma, mb = A.mean(0, keepdims=True), B.mean(0, keepdims=True)
                U, _, Vt = np.linalg.svd((B - mb).T @ (A - ma), full_matrices=False)
                R = U @ Vt
                pred = mb + (V_he[te_s] - ma) @ R.T
                pn = pred / (np.linalg.norm(pred, axis=1, keepdims=True) + 1e-12)
                tn = V_en[te_s] / (np.linalg.norm(V_en[te_s], axis=1, keepdims=True) + 1e-12)
                s_mat = pn @ tn.T
                top1_oof.append(float(np.mean(np.argmax(s_mat, axis=1) == np.arange(len(s_mat)))))
                top5_oof.append(float(np.mean([i in np.argsort(s_mat[i])[-5:] for i in range(len(s_mat))])))
            comb_report["cross_script_he_en_deuteronomy"][f"depth_{dep}"] = {
                "n_parallel_verses": int(len(he_par_idx)),
                "zero_shot_direct_cos": round(direct_cos, 4),
                "zero_shot_direct_top1": round(direct_top1, 4),
                "zero_shot_direct_top5": round(direct_top5, 4),
                "procrustes_oof_top1": round(float(np.mean(top1_oof)), 4),
                "procrustes_oof_top5": round(float(np.mean(top5_oof)), 4),
            }

        # SHARED PLATONIC/JUNGIAN SUBSPACE OVERLAP (Principal Angles / CKA between World-Myth, English Bible & Hebrew Torah in 5-Fam Space!)
        def top_basis(M, k=32):
            Mc = M - M.mean(0, keepdims=True)
            _, _, Vt = np.linalg.svd(Mc, full_matrices=False)
            return Vt[:k].T  # (256, k)
        B_wm = top_basis(gpa_tr[:n_wm], 32)
        B_en = top_basis(gpa_tr[n_wm : n_wm + n_en], 32)
        B_he = top_basis(gpa_tr[n_wm + n_en :], 32)
        sub_ov = {}
        for ptag, Ba, Bb in [("myth_vs_bible_en", B_wm, B_en), ("myth_vs_torah_he", B_wm, B_he), ("bible_en_vs_torah_he", B_en, B_he)]:
            svals = np.linalg.svd(Ba.T @ Bb, compute_uv=False)
            sub_ov[ptag] = {
                "top1_principal_cos": round(float(svals[0]), 4),
                "top8_mean_cos": round(float(np.mean(svals[:8])), 4),
                "top32_mean_cos": round(float(np.mean(svals)), 4),
            }
        comb_report["subspace_overlap"][f"depth_{dep}"] = sub_ov

        # CROSS-CANON ZERO-SHOT SHAPE TRANSFER MATRIX (Fit 5-Fam GPA strictly on Canon A -> Predict Blind Phi-4+OLMo3 on Canon B!)
        if dep in (30, 50, 70):
            cc = {}
            train_canons = [("world_myth", Z_wm_tr_j), ("bible_en", Z_en_tr_j), ("torah_he", Z_he_tr_j)]
            eval_canons = [("world_myth", Z_wm_ev, g_wm_ev.tolist()), ("bible_en", Z_en_ev, g_en_ev.tolist()), ("torah_he", Z_he_ev, g_he_ev.tolist())]
            for tname, Zt_d in train_canons:
                cc[tname] = {}
                # Fit GPA strictly on Canon A train, apply to all 3 eval canons!
                for ename, Ze_d, e_gl in eval_canons:
                    _, g_ev_ab = cl.gpa_consensus([Zt_d[k] for k in teachers_5], [Ze_d[k] for k in teachers_5], n_iters=10)
                    sc = {bk: cl.eval_oof_2fold(g_ev_ab, Ze_d[bk], e_gl) for bk in blinds}
                    cc[tname][ename] = round(float(np.mean([sc[b]["r2_frob"] for b in blinds])), 5)
            comb_report["cross_canon_transfer"][f"depth_{dep}"] = cc

        print(
            f"[EXP265:COMBINED] D={dep:2d}% | WM_r2={dep_res['world_myth_eval']['GPA_5F_r2']:.4f} "
            f"EN_r2={dep_res['bible_en_eval']['GPA_5F_r2']:.4f} HE_r2={dep_res['torah_he_eval']['GPA_5F_r2']:.4f} | "
            f"HE<->EN Deut DirectTop1={comb_report['cross_script_he_en_deuteronomy'].get(f'depth_{dep}',{}).get('zero_shot_direct_top1',0):.3f} "
            f"ProcTop1={comb_report['cross_script_he_en_deuteronomy'].get(f'depth_{dep}',{}).get('procrustes_oof_top1',0):.3f} | "
            f"SubspaceCos(Myth,HE)={sub_ov['myth_vs_torah_he']['top8_mean_cos']:.3f}",
            flush=True,
        )

    out_comb = ROOT / "targets_combined_myth_bible_torah_5fam_gcca_gpa.npz"
    cl._atomic_savez(out_comb, **pack)
    print(f"[EXP265:COMBINED] SAVED {out_comb.name} ({out_comb.stat().st_size/1e6:.1f} MB)", flush=True)
    return comb_report


def main():
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    he_tr = [json.loads(l) for l in open(DATA_DIR / "torah_he_train.jsonl") if l.strip()]
    he_ev = [json.loads(l) for l in open(DATA_DIR / "torah_he_eval.jsonl") if l.strip()]
    en_tr = [json.loads(l) for l in open(DATA_DIR / "bible_en_train.jsonl") if l.strip()]
    en_ev = [json.loads(l) for l in open(DATA_DIR / "bible_en_eval.jsonl") if l.strip()]

    h = hashlib.sha256()
    for r in he_tr + he_ev + en_tr + en_ev:
        h.update(r["id"].encode())
    sig = h.hexdigest()[:16]

    for k, mpath in MODEL_SPECS.items():
        if k == "qwen38_27b" and not Path(mpath).exists():
            continue
        extract_both_corpora_mlx(k, mpath, he_tr, he_ev, en_tr, en_ev, sig)

    from transformers import AutoTokenizer
    qtok = AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B")
    q_enc = lambda s: qtok.encode(s, add_special_tokens=False)

    all_keys = [k for k in MODEL_SPECS if (CACHE_DIR / f"raw_torah_bible_{k}.npz").exists()]
    raw_tb = {k: dict(np.load(CACHE_DIR / f"raw_torah_bible_{k}.npz", allow_pickle=True)) for k in all_keys}
    teachers_5 = [k for k in ("gemma4_31b", "qwen38_27b", "inkling2_mini", "llama31_8b", "mistral7b") if k in all_keys]
    blinds = [k for k in ("phi4_mini", "olmo3_7b") if k in all_keys]

    rep_he, _ = build_single_lattice("torah_hebrew", he_tr, he_ev, raw_tb, "he_tr", "he_ev", q_enc, teachers_5, blinds,
                                     ROOT / "targets_torah_hebrew_5fam_gcca_gpa.npz")
    rep_en, _ = build_single_lattice("bible_english", en_tr, en_ev, raw_tb, "en_tr", "en_ev", q_enc, teachers_5, blinds,
                                     ROOT / "targets_bible_english_5fam_gcca_gpa.npz")
    rep_comb = cross_script_and_combined_analysis(he_tr, he_ev, en_tr, en_ev, raw_tb, q_enc, teachers_5, blinds)

    full_report = {
        "teachers_5fam": teachers_5, "blind_judges": blinds,
        "torah_hebrew_separate": rep_he,
        "bible_english_separate": rep_en,
        "combined_myth_bible_torah": rep_comb,
    }
    (ROOT / "torah_bible_myth_platonic_shape_report.json").write_text(json.dumps(full_report, indent=2))
    print(f"\n[EXP265] ALL COMPLETE! Full Platonic/Jungian report saved to {ROOT / 'torah_bible_myth_platonic_shape_report.json'}", flush=True)


if __name__ == "__main__":
    main()
