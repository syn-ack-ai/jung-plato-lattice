"""Experiment 266: Plato's 5-Family Lattice + Jung's Archetypal Lattice for Formal Logic & All-4 Canons (Native Mac MLX).

Extracts 6 whole-model depths (`15, 30, 50, 70, 85, 90%`) across ALL 7 models (`Gemma 4 31B`, `Qwen3.8-27B`,
`Inkling-2-Mini` 48-visit Looped MoE, `Llama 3.1 8B`, `Mistral 7B` -> strictly blind `Phi-4` + `OLMo 3`) on:
  1. Formal & Symbolic Logic (`813` train: Jevons, Mill, Carroll Game of Logic, Russell, Aristotle, Descartes;
     `295` strictly locked zero-shot eval: Lewis Carroll *Symbolic Logic* + Spinoza *Ethics*).
  2. Jung's Archetypal Benchmark (`jung-plato-lattice/bench/archetypes/items.py`: Set A = 30 Mythic Archetypes
     + Set B = 25 Structural Systems/Causal Laws, each with `anchor`, `true` modern analog, `surface` distractor!).

Reuses ALREADY-EXTRACTED activations from `Exp 264` (World Myth) and `Exp 265` (Hebrew Torah + English Bible)
with ZERO recompute to produce:
  - `targets_formal_logic_5fam_gcca_gpa.npz`                     (Pure Formal Logic 5-Family Lattice)
  - `targets_all4_myth_bible_torah_logic_5fam_gcca_gpa.npz`      (All-4 Combined Hyper-Crystal!)
  - `formal_logic_and_jung_5fam_report.json`:
      * Plato's Lattice: Blind `Phi-4 + OLMo 3` zero-shot `r2_frob` & `Top-1` for Formal Logic + All-4 Combined
      * Full 4x4 Cross-Canon Zero-Shot Platonic Transfer Matrix (`World Myth`, `English Bible`, `Hebrew Torah`, `Formal Logic`)
      * Jung's Lattice: Zero-shot Set-A (30 Mythic Archetypes) & Set-B (25 Causal/Systems Archetypes) pattern vs.
        surface discrimination inside the 5-Family Platonic space, plus Jungian Set-A / Set-B subspace energy
        across all 4 canons!
"""
import gc
import hashlib
import json
from pathlib import Path
import re
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
CACHE_DIR = ROOT / "cache"
EXP258 = ROOT.parent / "exp258_code_lattice"
EXP264 = ROOT.parent / "exp264_world_myth_jung"
EXP265 = ROOT.parent / "exp265_torah_bible_myth"
JUNG_DIR = ROOT.parent / "jung-plato-lattice" / "bench" / "archetypes"
for p in (str(EXP258), str(EXP264), str(JUNG_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

import extract_and_align_code_lattice as cl  # noqa: E402
import extract_world_myth_5fam_mlx as e264  # noqa: E402
import items as jung_items  # noqa: E402

DEPTHS = e264.DEPTHS
DEPTH_FRACS = e264.DEPTH_FRACS
MODEL_SPECS = e264.MODEL_SPECS


def build_jung_rows():
    """Convert Set A (30 Mythic Jungian Archetypes) & Set B (25 Structural Systems Archetypes) into segment rows."""
    rows = []
    for set_name, seq in (("A_myth_archetype", jung_items.A), ("B_systems_causal", jung_items.B)):
        for item_id, pattern, anchor, true_txt, surf_txt in seq:
            for role, txt in (("anchor", anchor), ("true", true_txt), ("surface", surf_txt)):
                sents = [s.strip() for s in re.split(r"(?<=[.!?;])\s+", txt.strip()) if s.strip()]
                segs = [s + " " for s in sents[:-1]] + [sents[-1]] if len(sents) > 1 else [txt.strip()]
                rows.append({
                    "id": f"jung_{set_name}_{item_id}_{role}",
                    "set": set_name, "item_id": item_id, "role": role,
                    "pattern": pattern, "text": "".join(segs), "segs": segs,
                })
    return rows


def extract_logic_and_jung_mlx(key: str, model_path: str, tr_rows, ev_rows, j_rows, sig: str):
    out_npz = CACHE_DIR / f"raw_logic_jung_{key}.npz"
    if out_npz.exists():
        try:
            with np.load(out_npz) as d:
                if str(d["sig"].item()) == sig and str(d["model_path"].item()) == model_path:
                    print(f"[EXP266] Verified cache for {key}, skipping.", flush=True)
                    return
        except Exception:
            pass

    import mlx.core as mx
    from mlx_lm import load

    mx.set_cache_limit(2 << 30)
    t0 = time.time()
    print(f"[EXP266] Loading {key} ({model_path})...", flush=True)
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

    def run_pool(rows, tag, last_tok_only=False):
        pts_vecs = {d: [] for d in DEPTHS}
        pt_cnts, row_ok = [], []
        for idx, r in enumerate(rows):
            if last_tok_only:
                full_ids = enc_fn(r["text"])
                pt_idxs = [len(full_ids) - 1] if len(full_ids) >= 4 else []
                good = (4 <= len(full_ids) <= 512 and len(pt_idxs) == 1)
            else:
                full_ids, pt_idxs = cl.boundary_token_indices(enc_fn, r["segs"], allow_merge_tie=True)
                good = (4 <= len(full_ids) <= 512 and len(pt_idxs) == len(r["segs"]))
            if not good:
                pt_cnts.append(0); row_ok.append(False); continue
            rec_buf.clear(); visit_ctr[0] = 0
            _ = model(mx.array([full_ids]))
            if idx == 0 and tag == "tr":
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
                pt_cnts.append(0); row_ok.append(False); continue
            for d in DEPTHS:
                pts_vecs[d].append(np_h[d])
            pt_cnts.append(len(pt_idxs)); row_ok.append(True)
            if (idx + 1) % 250 == 0 or idx == len(rows) - 1:
                print(f"[EXP266] {key} [{tag}] {idx+1}/{len(rows)} ok={sum(row_ok)} ({time.time()-t0:.1f}s)", flush=True)
        return {d: np.concatenate(pts_vecs[d], axis=0) for d in DEPTHS}, np.array(pt_cnts, dtype=np.int32), np.array(row_ok, dtype=bool)

    pools = {}
    try:
        pools["tr"] = run_pool(tr_rows, "tr", last_tok_only=False)
        pools["ev"] = run_pool(ev_rows, "ev", last_tok_only=False)
        pools["jung"] = run_pool(j_rows, "jung", last_tok_only=True)  # 1 story-end representation per Jungian item!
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
        save_d[f"{tag}_cnt"] = cnt; save_d[f"{tag}_ok"] = ok
        for d in DEPTHS:
            save_d[f"{tag}_pts_{d}"] = pack(pts_d[d])
    cl._atomic_savez(out_npz, **save_d)
    print(f"[EXP266] SAVED {out_npz.name} in {time.time()-t0:.1f}s", flush=True)


def eval_jung_discrimination(V_jung, j_rows):
    """Test whether `cos(anchor, true_modern_analog) > cos(anchor, surface_distractor)` inside 5-Fam Platonic space!"""
    id_to_vec = {r["id"]: V_jung[i] for i, r in enumerate(j_rows)}
    out = {}
    for set_name in ("A_myth_archetype", "B_systems_causal"):
        item_ids = sorted(set(r["item_id"] for r in j_rows if r["set"] == set_name))
        hits, margins = 0, []
        diff_vecs = []
        for iid in item_ids:
            va = id_to_vec[f"jung_{set_name}_{iid}_anchor"]
            vt = id_to_vec[f"jung_{set_name}_{iid}_true"]
            vs = id_to_vec[f"jung_{set_name}_{iid}_surface"]
            cos_t = float(np.dot(va, vt) / (np.linalg.norm(va) * np.linalg.norm(vt) + 1e-12))
            cos_s = float(np.dot(va, vs) / (np.linalg.norm(va) * np.linalg.norm(vs) + 1e-12))
            m = cos_t - cos_s
            margins.append(m)
            if m > 0:
                hits += 1
            diff_vecs.append(vt - vs)
        out[set_name] = {
            "hits": hits, "total": len(item_ids),
            "acc": round(hits / max(1, len(item_ids)), 4),
            "mean_margin": round(float(np.mean(margins)), 4),
            "archetype_basis": np.stack(diff_vecs, axis=0),
        }
    return out


def analyze_all4_and_jung(tr_rows, ev_rows, j_rows):
    from transformers import AutoTokenizer
    qtok = AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B")
    q_enc = lambda s: qtok.encode(s, add_special_tokens=False)

    all_keys = [k for k in MODEL_SPECS if (CACHE_DIR / f"raw_logic_jung_{k}.npz").exists()]
    raw_lg = {k: dict(np.load(CACHE_DIR / f"raw_logic_jung_{k}.npz", allow_pickle=True)) for k in all_keys}
    raw_wm = {k: dict(np.load(EXP264 / "cache" / f"raw_world_myth_{k}.npz", allow_pickle=True)) for k in all_keys}
    raw_tb = {k: dict(np.load(EXP265 / "cache" / f"raw_torah_bible_{k}.npz", allow_pickle=True)) for k in all_keys}
    teachers_5 = [k for k in ("gemma4_31b", "qwen38_27b", "inkling2_mini", "llama31_8b", "mistral7b") if k in all_keys]
    blinds = [k for k in ("phi4_mini", "olmo3_7b") if k in all_keys]

    w_tr = e264.stratify_balanced([json.loads(l) for l in open(EXP264 / "data" / "world_myth_train.jsonl") if l.strip()], per_work=100)
    w_ev = [json.loads(l) for l in open(EXP264 / "data" / "world_myth_eval.jsonl") if l.strip()]
    he_tr = [json.loads(l) for l in open(EXP265 / "data" / "torah_he_train.jsonl") if l.strip()]
    he_ev = [json.loads(l) for l in open(EXP265 / "data" / "torah_he_eval.jsonl") if l.strip()]
    en_tr = [json.loads(l) for l in open(EXP265 / "data" / "bible_en_train.jsonl") if l.strip()]
    en_ev = [json.loads(l) for l in open(EXP265 / "data" / "bible_en_eval.jsonl") if l.strip()]

    def keep_pack(rows, raw_d, pfx):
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

    k_lg_tr, if_lg, io_lg, pf_lg, po_lg, _, kr_lg_tr = keep_pack(tr_rows, raw_lg, "tr")
    k_lg_ev, if_lg_e, io_lg_e, pf_lg_e, po_lg_e, g_lg_ev, _ = keep_pack(ev_rows, raw_lg, "ev")
    k_wm_tr, if_wm, io_wm, pf_wm, po_wm, _, kr_wm_tr = keep_pack(w_tr, raw_wm, "tr")
    k_wm_ev, _, _, _, _, g_wm_ev, _ = keep_pack(w_ev, raw_wm, "ev")
    k_en_tr, if_en, io_en, pf_en, po_en, _, kr_en_tr = keep_pack(en_tr, raw_tb, "en_tr")
    k_en_ev, _, _, _, _, g_en_ev, _ = keep_pack(en_ev, raw_tb, "en_ev")
    k_he_tr, if_he, io_he, pf_he, po_he, _, kr_he_tr = keep_pack(he_tr, raw_tb, "he_tr")
    k_he_ev, _, _, _, _, g_he_ev, _ = keep_pack(he_ev, raw_tb, "he_ev")
    k_j = np.ones(len(j_rows), dtype=bool)
    for k in all_keys:
        k_j &= raw_lg[k]["jung_ok"].astype(bool)
    assert k_j.all(), f"Some Jungian items dropped: {(~k_j).sum()}"

    # 1. Pack Separate Formal Logic 5-Family Lattice
    pack_lg = dict(tr_ids_flat=if_lg, tr_ids_off=io_lg, tr_pts_flat=pf_lg, tr_pts_off=po_lg,
                   ev_ids_flat=if_lg_e, ev_ids_off=io_lg_e, ev_pts_flat=pf_lg_e, ev_pts_off=po_lg_e, ev_pt_groups=g_lg_ev)
    # 2. Pack All-4 Combined Hyper-Crystal (World Myth + English Bible + Hebrew Torah + Formal Logic!)
    def cat_ragged(flats, offs):
        out_f = np.concatenate(flats, axis=0)
        out_o, base = [0], 0
        for off in offs:
            for x in off[1:]:
                out_o.append(base + int(x))
            base = out_o[-1]
        return out_f, np.array(out_o, dtype=np.int64)

    all4_if, all4_io = cat_ragged([if_wm, if_en, if_he, if_lg], [io_wm, io_en, io_he, io_lg])
    all4_pf, all4_po = cat_ragged([pf_wm, pf_en, pf_he, pf_lg], [po_wm, po_en, po_he, po_lg])
    pack_all4 = dict(tr_ids_flat=all4_if, tr_ids_off=all4_io, tr_pts_flat=all4_pf, tr_pts_off=all4_po)

    (DATA_DIR / "all4_myth_bible_torah_logic_aligned_train.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in (kr_wm_tr + kr_en_tr + kr_he_tr + kr_lg_tr)) + "\n", encoding="utf-8"
    )

    report = {
        "n_logic_train": int(k_lg_tr.sum()), "n_logic_eval": int(k_lg_ev.sum()),
        "n_all4_train_passages": int(len(all4_io) - 1), "n_all4_train_pts": int(len(all4_pf)),
        "formal_logic_separate": {}, "jung_archetype_5fam": {}, "cross_canon_4x4": {}, "canon_jung_energy": {},
    }

    n1, n2, n3, n4 = len(pf_wm), len(pf_en), len(pf_he), len(pf_lg)
    e1, e2, e3, e4 = len(g_wm_ev), len(g_en_ev), len(g_he_ev), len(g_lg_ev)

    for dep in DEPTHS:
        # Separate Formal Logic lattice
        Ztr_lg, Zev_lg = {}, {}
        for k in all_keys:
            Ztr_lg[k], Zev_lg[k], _ = cl.pca_project(
                cl._slice_keep(raw_lg[k][f"tr_pts_{dep}"], raw_lg[k]["tr_cnt"], raw_lg[k]["tr_ok"], k_lg_tr),
                cl._slice_keep(raw_lg[k][f"ev_pts_{dep}"], raw_lg[k]["ev_cnt"], raw_lg[k]["ev_ok"], k_lg_ev), d_out=256)
        gpa_lg_tr, gpa_lg_ev = cl.gpa_consensus([Ztr_lg[k] for k in teachers_5], [Zev_lg[k] for k in teachers_5], n_iters=10)
        gcca_lg_tr, gcca_lg_ev = e264.fit_whitened_gcca([Ztr_lg[k] for k in teachers_5], [Zev_lg[k] for k in teachers_5], d_out=256)
        pack_lg[f"myth5_gpa_{dep}_tr"] = gpa_lg_tr.astype(np.float32)
        pack_lg[f"myth5_gcca_{dep}_tr"] = gcca_lg_tr.astype(np.float32)
        if dep in (30, 50, 70):
            pack_lg[f"myth_gcca_{dep}_tr"] = gcca_lg_tr.astype(np.float32)
            pack_lg[f"myth_gpa_{dep}_tr"] = gpa_lg_tr.astype(np.float32)

        lg_dep = {}
        for tag, arr in [(k, Zev_lg[k]) for k in teachers_5] + [("GPA_5Fam", gpa_lg_ev), ("GCCA_5Fam", gcca_lg_ev)]:
            sc = {bk: cl.eval_oof_2fold(arr, Zev_lg[bk], g_lg_ev.tolist()) for bk in blinds}
            sc["mean_r2_frob"] = round(float(np.mean([sc[b]["r2_frob"] for b in blinds])), 5)
            sc["mean_top1"] = round(float(np.mean([sc[b]["top1"] for b in blinds])), 5)
            lg_dep[tag] = sc
        report["formal_logic_separate"][f"depth_{dep}"] = lg_dep

        # Joint All-4 + Jungian Space!
        Z_tr_j, Z_ev_j, Z_jung = {}, {}, {}
        for k in all_keys:
            Xtr = np.concatenate([
                cl._slice_keep(raw_wm[k][f"tr_pts_{dep}"], raw_wm[k]["tr_cnt"], raw_wm[k]["tr_ok"], k_wm_tr),
                cl._slice_keep(raw_tb[k][f"en_tr_pts_{dep}"], raw_tb[k]["en_tr_cnt"], raw_tb[k]["en_tr_ok"], k_en_tr),
                cl._slice_keep(raw_tb[k][f"he_tr_pts_{dep}"], raw_tb[k]["he_tr_cnt"], raw_tb[k]["he_tr_ok"], k_he_tr),
                cl._slice_keep(raw_lg[k][f"tr_pts_{dep}"], raw_lg[k]["tr_cnt"], raw_lg[k]["tr_ok"], k_lg_tr),
            ], axis=0)
            Xev = np.concatenate([
                cl._slice_keep(raw_wm[k][f"ev_pts_{dep}"], raw_wm[k]["ev_cnt"], raw_wm[k]["ev_ok"], k_wm_ev),
                cl._slice_keep(raw_tb[k][f"en_ev_pts_{dep}"], raw_tb[k]["en_ev_cnt"], raw_tb[k]["en_ev_ok"], k_en_ev),
                cl._slice_keep(raw_tb[k][f"he_ev_pts_{dep}"], raw_tb[k]["he_ev_cnt"], raw_tb[k]["he_ev_ok"], k_he_ev),
                cl._slice_keep(raw_lg[k][f"ev_pts_{dep}"], raw_lg[k]["ev_cnt"], raw_lg[k]["ev_ok"], k_lg_ev),
                raw_lg[k][f"jung_pts_{dep}"].astype(np.float32),
            ], axis=0)
            Ztr, Zev_plus, _ = cl.pca_project(Xtr, Xev, d_out=256)
            Z_tr_j[k] = Ztr
            Z_ev_j[k] = Zev_plus[:-len(j_rows)]
            Z_jung[k] = Zev_plus[-len(j_rows):]

        gpa4_tr, gpa4_ev_plus = cl.gpa_consensus(
            [Z_tr_j[k] for k in teachers_5],
            [np.concatenate([Z_ev_j[k], Z_jung[k]], axis=0) for k in teachers_5], n_iters=10)
        gcca4_tr, gcca4_ev_plus = e264.fit_whitened_gcca(
            [Z_tr_j[k] for k in teachers_5],
            [np.concatenate([Z_ev_j[k], Z_jung[k]], axis=0) for k in teachers_5], d_out=256)

        pack_all4[f"myth5_gpa_{dep}_tr"] = gpa4_tr.astype(np.float32)
        pack_all4[f"myth5_gcca_{dep}_tr"] = gcca4_tr.astype(np.float32)
        if dep in (30, 50, 70):
            pack_all4[f"myth_gcca_{dep}_tr"] = gcca4_tr.astype(np.float32)
            pack_all4[f"myth_gpa_{dep}_tr"] = gpa4_tr.astype(np.float32)

        # Evaluate Jung's Archetypal Lattice (Set A Mythic & Set B Systems/Causal) in BOTH GPA_5F & GCCA_5F!
        j_gpa = eval_jung_discrimination(gpa4_ev_plus[-len(j_rows):], j_rows)
        j_gcca = eval_jung_discrimination(gcca4_ev_plus[-len(j_rows):], j_rows)
        report["jung_archetype_5fam"][f"depth_{dep}"] = {
            "GPA_5F_SetA_Myth": {k: v for k, v in j_gpa["A_myth_archetype"].items() if k != "archetype_basis"},
            "GPA_5F_SetB_Causal": {k: v for k, v in j_gpa["B_systems_causal"].items() if k != "archetype_basis"},
            "GCCA_5F_SetA_Myth": {k: v for k, v in j_gcca["A_myth_archetype"].items() if k != "archetype_basis"},
            "GCCA_5F_SetB_Causal": {k: v for k, v in j_gcca["B_systems_causal"].items() if k != "archetype_basis"},
        }

        # Measure how much variance of EACH canon (`World Myth`, `English Bible`, `Hebrew Torah`, `Formal Logic`)
        # projects onto the Set-A Jungian Mythic subspace vs Set-B Systems/Causal Logic subspace!
        def orth_basis(M):
            U, _, Vt = np.linalg.svd(M - M.mean(0, keepdims=True), full_matrices=False)
            return Vt[:16].T  # (256, 16)
        B_setA = orth_basis(j_gpa["A_myth_archetype"]["archetype_basis"])
        B_setB = orth_basis(j_gpa["B_systems_causal"]["archetype_basis"])
        canons_tr_sl = {
            "world_myth": gpa4_tr[:n1],
            "bible_en": gpa4_tr[n1 : n1 + n2],
            "torah_he": gpa4_tr[n1 + n2 : n1 + n2 + n3],
            "formal_logic": gpa4_tr[n1 + n2 + n3 :],
        }
        ce_dep = {}
        for cn, M in canons_tr_sl.items():
            Mc = M - M.mean(0, keepdims=True)
            tot = float(np.sum(Mc ** 2)) + 1e-12
            eA = float(np.sum((Mc @ B_setA) ** 2)) / tot
            eB = float(np.sum((Mc @ B_setB) ** 2)) / tot
            ce_dep[cn] = {"jung_setA_myth_energy": round(eA, 4), "jung_setB_causal_energy": round(eB, 4),
                          "ratio_causal_to_myth": round(eB / max(1e-8, eA), 3)}
        report["canon_jung_energy"][f"depth_{dep}"] = ce_dep

        # Full 4x4 Cross-Canon Zero-Shot Platonic Transfer Matrix at 30/50/70/85%!
        if dep in (30, 50, 70, 85):
            cc4 = {}
            tr_slices = {"world_myth": slice(0, n1), "bible_en": slice(n1, n1 + n2),
                         "torah_he": slice(n1 + n2, n1 + n2 + n3), "formal_logic": slice(n1 + n2 + n3, None)}
            ev_slices = {"world_myth": (slice(0, e1), g_wm_ev.tolist()),
                         "bible_en": (slice(e1, e1 + e2), g_en_ev.tolist()),
                         "torah_he": (slice(e1 + e2, e1 + e2 + e3), g_he_ev.tolist()),
                         "formal_logic": (slice(e1 + e2 + e3, None), g_lg_ev.tolist())}
            for tname, tsl in tr_slices.items():
                cc4[tname] = {}
                for ename, (esl, egl) in ev_slices.items():
                    _, gev = cl.gpa_consensus([Z_tr_j[k][tsl] for k in teachers_5], [Z_ev_j[k][esl] for k in teachers_5], n_iters=10)
                    sc = {bk: cl.eval_oof_2fold(gev, Z_ev_j[bk][esl], egl) for bk in blinds}
                    cc4[tname][ename] = round(float(np.mean([sc[b]["r2_frob"] for b in blinds])), 5)
            report["cross_canon_4x4"][f"depth_{dep}"] = cc4

        print(
            f"[EXP266] D={dep:2d}% | Logic GPA_5F={lg_dep['GPA_5Fam']['mean_r2_frob']:.4f} GCCA_5F_Top1={lg_dep['GCCA_5Fam']['mean_top1']:.4f} | "
            f"Jung SetA={j_gpa['A_myth_archetype']['hits']}/30 ({j_gcca['A_myth_archetype']['hits']}/30 GCCA) "
            f"SetB={j_gpa['B_systems_causal']['hits']}/25 ({j_gcca['B_systems_causal']['hits']}/25 GCCA)",
            flush=True,
        )

    cl._atomic_savez(ROOT / "targets_formal_logic_5fam_gcca_gpa.npz", **pack_lg)
    cl._atomic_savez(ROOT / "targets_all4_myth_bible_torah_logic_5fam_gcca_gpa.npz", **pack_all4)
    (ROOT / "formal_logic_and_jung_5fam_report.json").write_text(json.dumps(report, indent=2))
    print(f"\n[EXP266] ALL COMPLETE! Saved Formal Logic + All-4 Hyper-Crystal + Jung Archetype report!", flush=True)


def main():
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    tr_rows = [json.loads(l) for l in open(DATA_DIR / "logic_train.jsonl") if l.strip()]
    ev_rows = [json.loads(l) for l in open(DATA_DIR / "logic_eval.jsonl") if l.strip()]
    j_rows = build_jung_rows()
    print(f"[EXP266] Formal Logic train={len(tr_rows)} eval={len(ev_rows)} | Jung Archetypes={len(j_rows)} stories (30 Set-A + 25 Set-B x 3)", flush=True)

    h = hashlib.sha256()
    for r in tr_rows + ev_rows + j_rows:
        h.update(r["id"].encode())
    sig = h.hexdigest()[:16]

    for k, mpath in MODEL_SPECS.items():
        if k == "qwen38_27b" and not Path(mpath).exists():
            continue
        extract_logic_and_jung_mlx(k, mpath, tr_rows, ev_rows, j_rows, sig)
    analyze_all4_and_jung(tr_rows, ev_rows, j_rows)


if __name__ == "__main__":
    main()
