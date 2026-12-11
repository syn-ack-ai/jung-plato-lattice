"""Referee Remaining Items 4 & 5:
- Item 4: Single-model (no consensus) Set-A Mythic & Set-B Causal Archetype scores for ALL 7 models at ALL 6 depths.
- Item 5: Exact 635-verse Hebrew<->English Deuteronomy baselines (length/word/pos) + single-model direct HE<->EN retrieval for ALL 7 models at ALL 6 depths.
"""
import json
from pathlib import Path
import sys

import numpy as np

SYS1 = Path(__file__).resolve().parent.parent
EXP258 = SYS1 / "exp258_code_lattice"
EXP264 = SYS1 / "exp264_world_myth_jung"
EXP265 = SYS1 / "exp265_torah_bible_myth"
EXP266 = SYS1 / "exp266_formal_logic"
JPL_V4 = SYS1 / "jung-plato-lattice/bench/archetypes/zero_damage_qwen600m/rigorous_retest/v4_reasoning_unlock"

for p in (str(EXP258), str(EXP264), str(EXP266)):
    if p not in sys.path:
        sys.path.insert(0, p)

import extract_and_align_code_lattice as cl  # noqa: E402
import extract_logic_and_jung_5fam_mlx as e266  # noqa: E402
import extract_world_myth_5fam_mlx as e264  # noqa: E402

DEPTHS = (15, 30, 50, 70, 85, 90)
MODELS = ("gemma4_31b", "qwen38_27b", "inkling2_mini", "llama31_8b", "mistral7b", "phi4_mini", "olmo3_7b")


def direct_cosine_retrieval(A, B):
    An = A / (np.linalg.norm(A, axis=1, keepdims=True) + 1e-12)
    Bn = B / (np.linalg.norm(B, axis=1, keepdims=True) + 1e-12)
    sim = An @ Bn.T  # (N, N)
    N = len(A)
    idx = np.arange(N)
    # Symmetrize HE->EN and EN->HE (exact same convention as Exp 265)
    o1 = np.argsort(-sim, axis=1)
    o2 = np.argsort(-sim.T, axis=1)
    t1 = 0.5 * (float(np.mean(o1[:, 0] == idx)) + float(np.mean(o2[:, 0] == idx)))
    t5 = 0.5 * (
        float(np.mean([idx[i] in o1[i, :5] for i in range(N)]))
        + float(np.mean([idx[i] in o2[i, :5] for i in range(N)]))
    )
    return {"top1": round(t1, 4), "top5": round(t5, 4)}


def main():
    from transformers import AutoTokenizer
    qtok = AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B")
    q_enc = lambda s: qtok.encode(s, add_special_tokens=False)

    raw_wm = {k: dict(np.load(EXP264 / "cache" / f"raw_world_myth_{k}.npz", allow_pickle=True)) for k in MODELS}
    raw_tb = {k: dict(np.load(EXP265 / "cache" / f"raw_torah_bible_{k}.npz", allow_pickle=True)) for k in MODELS}
    raw_lg = {k: dict(np.load(EXP266 / "cache" / f"raw_logic_jung_{k}.npz", allow_pickle=True)) for k in MODELS}

    w_tr = e264.stratify_balanced([json.loads(l) for l in open(EXP264 / "data" / "world_myth_train.jsonl") if l.strip()], per_work=100)
    he_tr = [json.loads(l) for l in open(EXP265 / "data" / "torah_he_train.jsonl") if l.strip()]
    he_ev = [json.loads(l) for l in open(EXP265 / "data" / "torah_he_eval.jsonl") if l.strip()]
    en_tr = [json.loads(l) for l in open(EXP265 / "data" / "bible_en_train.jsonl") if l.strip()]
    en_ev = [json.loads(l) for l in open(EXP265 / "data" / "bible_en_eval.jsonl") if l.strip()]
    lg_tr = [json.loads(l) for l in open(EXP266 / "data" / "logic_train.jsonl") if l.strip()]
    j_rows = e266.build_jung_rows()

    def get_keep(rows, raw_d, pfx):
        keep, kept_r = [], []
        for i, r in enumerate(rows):
            ns = len(r["segs"])
            ok_m = all(bool(raw_d[k][f"{pfx}_ok"][i]) and int(raw_d[k][f"{pfx}_cnt"][i]) == ns for k in MODELS)
            q_ids, q_pts = cl.boundary_token_indices(q_enc, r["segs"], allow_merge_tie=True)
            ok = ok_m and (4 <= len(q_ids) <= 512) and (len(q_pts) == ns)
            keep.append(ok)
            if ok:
                kept_r.append(r)
        return np.array(keep, dtype=bool), kept_r

    k_wm_tr, _ = get_keep(w_tr, raw_wm, "tr")
    k_en_tr, _ = get_keep(en_tr, raw_tb, "en_tr")
    k_en_ev, kr_en_ev = get_keep(en_ev, raw_tb, "en_ev")
    k_he_tr, _ = get_keep(he_tr, raw_tb, "he_tr")
    k_he_ev, kr_he_ev = get_keep(he_ev, raw_tb, "he_ev")
    k_lg_tr, _ = get_keep(lg_tr, raw_lg, "tr")

    # Exact 635 parallel Deuteronomy verses (identical to Exp 265!)
    he_id_to_pts = {}
    cur = 0
    he_all_segs = []
    for r in kr_he_ev:
        ns = len(r["segs"])
        he_id_to_pts[r["id"]] = (cur, cur + ns)
        he_all_segs.extend(r["segs"])
        cur += ns
    en_par_idx, he_par_idx, he_segs_635, en_segs_635, pos_635 = [], [], [], [], []
    cur = 0
    for r in kr_en_ev:
        ns = len(r["segs"])
        hid = r.get("parallel_he_id")
        if hid and hid in he_id_to_pts and (he_id_to_pts[hid][1] - he_id_to_pts[hid][0]) == ns:
            hs, he = he_id_to_pts[hid]
            he_par_idx.extend(range(hs, he))
            en_par_idx.extend(range(cur, cur + ns))
            for si, (hseg, eseg) in enumerate(zip(he_all_segs[hs:he], r["segs"])):
                he_segs_635.append(hseg); en_segs_635.append(eseg); pos_635.append(si)
        cur += ns
    he_par_idx = np.array(he_par_idx, dtype=np.int64)
    en_par_idx = np.array(en_par_idx, dtype=np.int64)
    N = len(he_par_idx)
    print(f"[ITEMS 4&5] Exact Exp 265 parallel verses: N={N}", flush=True)

    # Item 5a: Recompute length / word-count / position baselines on EXACT 635 verses!
    hl = np.array([len(s) for s in he_segs_635], float)
    el = np.array([len(s) for s in en_segs_635], float)
    hw = np.array([len(s.split()) for s in he_segs_635], float)
    ew = np.array([len(s.split()) for s in en_segs_635], float)
    pi = np.array(pos_635, float)
    z = lambda x: ((x - x.mean()) / (x.std() + 1e-8))[:, None]

    def nn_sym(A, B):
        d = np.linalg.norm(A[:, None, :] - B[None, :, :], axis=-1)
        idx = np.arange(len(A))
        o1, o2 = np.argsort(d, axis=1), np.argsort(d.T, axis=1)
        t1 = 0.5 * (float(np.mean(o1[:, 0] == idx)) + float(np.mean(o2[:, 0] == idx)))
        t5 = 0.5 * (float(np.mean([idx[i] in o1[i, :5] for i in range(len(A))]))
                    + float(np.mean([idx[i] in o2[i, :5] for i in range(len(A))])))
        return {"top1": round(t1, 4), "top5": round(t5, 4)}

    he_en_baselines_635 = {
        "n_parallel_verses": N,
        "random_chance_top1": round(1.0 / N, 5),
        "char_len_nn": nn_sym(z(hl), z(el)),
        "char_len_pearson_r": round(float(np.corrcoef(hl, el)[0, 1]), 4),
        "word_count_nn": nn_sym(z(hw), z(ew)),
        "word_count_pearson_r": round(float(np.corrcoef(hw, ew)[0, 1]), 4),
        "char_and_word_2d_nn": nn_sym(np.hstack([z(hl), z(hw)]), np.hstack([z(el), z(ew)])),
        "char_word_and_within_passage_pos_3d_nn": nn_sym(
            np.hstack([z(hl), z(hw), z(pi) * 5.0]), np.hstack([z(el), z(ew), z(pi) * 5.0])
        ),
        "shared_nonspace_chars": sorted(c for c in (set("".join(he_segs_635)) & set("".join(en_segs_635))) if not c.isspace()),
    }

    # Item 4 & Item 5b: Single-model Archetypes AND Single-model direct HE<->EN across all 7 models x 6 depths!
    arch_single = {}
    he_en_single = {}
    for dep in DEPTHS:
        arch_d, heen_d = {}, {}
        for k in MODELS:
            # Combined 3-canon train PCA (matches Exp 265 exact projection) for HE<->EN
            Xtr_3 = np.concatenate([
                cl._slice_keep(raw_wm[k][f"tr_pts_{dep}"], raw_wm[k]["tr_cnt"], raw_wm[k]["tr_ok"], k_wm_tr),
                cl._slice_keep(raw_tb[k][f"en_tr_pts_{dep}"], raw_tb[k]["en_tr_cnt"], raw_tb[k]["en_tr_ok"], k_en_tr),
                cl._slice_keep(raw_tb[k][f"he_tr_pts_{dep}"], raw_tb[k]["he_tr_cnt"], raw_tb[k]["he_tr_ok"], k_he_tr),
            ], axis=0)
            X_he_ev = cl._slice_keep(raw_tb[k][f"he_ev_pts_{dep}"], raw_tb[k]["he_ev_cnt"], raw_tb[k]["he_ev_ok"], k_he_ev)
            X_en_ev = cl._slice_keep(raw_tb[k][f"en_ev_pts_{dep}"], raw_tb[k]["en_ev_cnt"], raw_tb[k]["en_ev_ok"], k_en_ev)
            X_par = np.concatenate([X_he_ev[he_par_idx], X_en_ev[en_par_idx]], axis=0)
            _, Z_par, _ = cl.pca_project(Xtr_3, X_par, d_out=256)
            # Both PCA-256D cosine and native full-dim mean-centered cosine!
            Z_he, Z_en = Z_par[:N], Z_par[N:]
            mu_raw = Xtr_3.mean(0, keepdims=True)
            R_he, R_en = X_he_ev[he_par_idx] - mu_raw, X_en_ev[en_par_idx] - mu_raw
            heen_d[k] = {
                "pca256_direct": direct_cosine_retrieval(Z_he, Z_en),
                "native_centered_direct": direct_cosine_retrieval(R_he, R_en),
            }

            # All-4 train PCA (matches Exp 266 exact projection) for Set A & Set B Archetypes
            Xtr_4 = np.concatenate([
                Xtr_3,
                cl._slice_keep(raw_lg[k][f"tr_pts_{dep}"], raw_lg[k]["tr_cnt"], raw_lg[k]["tr_ok"], k_lg_tr),
            ], axis=0)
            X_j = raw_lg[k][f"jung_pts_{dep}"].astype(np.float32)
            _, Z_j, _ = cl.pca_project(Xtr_4, X_j, d_out=256)
            jg = e266.eval_jung_discrimination(Z_j, j_rows)
            arch_d[k] = {
                "SetA_Myth": {m: v for m, v in jg["A_myth_archetype"].items() if m != "archetype_basis"},
                "SetB_Causal": {m: v for m, v in jg["B_systems_causal"].items() if m != "archetype_basis"},
            }
        arch_single[f"depth_{dep}"] = arch_d
        he_en_single[f"depth_{dep}"] = heen_d
        print(f"[ITEMS 4&5] D={dep:2d}% DONE | Best single HE<->EN (pca256): "
              + ", ".join(f"{k}={heen_d[k]['pca256_direct']['top1']*100:.1f}%" for k in MODELS[:5]), flush=True)

    # Merge cleanly into referee_f7_baselines_report.json!
    rep_p = JPL_V4 / "referee_f7_baselines_report.json"
    rep = json.loads(rep_p.read_text())
    rep["f7_hebrew_english_exact635_baselines"] = he_en_baselines_635
    rep["f7_hebrew_english_exact635_single_models"] = he_en_single
    rep["f7_archetypes_single_models_all_6depths"] = arch_single
    rep_p.write_text(json.dumps(rep, indent=2))
    (EXP266 / "referee_f7_baselines_report.json").write_text(json.dumps(rep, indent=2))
    print("\n=== SUMMARY: ARCHETYPES SINGLE MODELS vs CONSENSUS (mean across 6 depths, out of 30) ===")
    for k in MODELS:
        a_h = [arch_single[f"depth_{d}"][k]["SetA_Myth"]["hits"] for d in DEPTHS]
        b_h = [arch_single[f"depth_{d}"][k]["SetB_Causal"]["hits"] for d in DEPTHS]
        print(f"  {k:14s}: SetA={a_h} (mean={np.mean(a_h):.1f}) | SetB={b_h} (mean={np.mean(b_h):.1f})")
    print("\n=== SUMMARY: HE<->EN EXACT 635 VERSES SINGLE MODELS (PCA-256D Top-1 %) ===")
    for k in MODELS:
        t1s = [round(100 * he_en_single[f"depth_{d}"][k]["pca256_direct"]["top1"], 1) for d in DEPTHS]
        print(f"  {k:14s}: 15/30/50/70/85/90% = {t1s}")
    print("  EXACT 635 length/pos baselines:", json.dumps(he_en_baselines_635))


if __name__ == "__main__":
    main()
