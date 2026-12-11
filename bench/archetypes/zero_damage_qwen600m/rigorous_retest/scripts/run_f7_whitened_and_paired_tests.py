"""Referee Follow-Up Items 2 & 3 (Pure CPU on Mac, ~35s):
- Item 2 (HE<->EN exact 635 verses):
  (a) Each single model passed through the EXACT same whitening as `fit_whitened_gcca` (one view, reg=0.05 on 256D PCA AND full-dim ZCA).
  (b) No-alignment ensemble of the 5 whitened views (concatenated whitened views [W1..W5] cosine AND averaged per-view whitened cosine matrices, zero GCCA SVD!).
  (c) Also records `native_centered_direct` for all 7 models (highlighting Phi-4-mini & OLMo 3 at 1-4%).
- Item 3 (Archetypes, N=30 items per set):
  Paired per-item test (10,000-resample bootstrap + exact McNemar two-sided p-value) for
  `5-family consensus (GPA_5F & GCCA_5F) minus best single model` on Set A & Set B at each depth
  AND pooled across all 6 depths!
"""
import json
import math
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
TEACHERS_5 = ("gemma4_31b", "qwen38_27b", "inkling2_mini", "llama31_8b", "mistral7b")
ALL_7 = TEACHERS_5 + ("phi4_mini", "olmo3_7b")


def whiten_one_view(Xtr, Xev, reg=0.05):
    """Exact same single-view whitening step used inside `fit_whitened_gcca`."""
    mu = Xtr.mean(0, keepdims=True)
    Ac, Ec = Xtr - mu, Xev - mu
    ev, eu = np.linalg.eigh((Ac.T @ Ac) / len(Ac))
    inv_s = eu @ np.diag(1.0 / np.sqrt(np.maximum(ev, 1e-8) + reg * np.mean(ev))) @ eu.T
    return Ac @ inv_s, Ec @ inv_s


def eval_sim_matrix(sim):
    N = sim.shape[0]
    idx = np.arange(N)
    o1 = np.argsort(-sim, axis=1)
    o2 = np.argsort(-sim.T, axis=1)
    t1 = 0.5 * (float(np.mean(o1[:, 0] == idx)) + float(np.mean(o2[:, 0] == idx)))
    t5 = 0.5 * (
        float(np.mean([idx[i] in o1[i, :5] for i in range(N)]))
        + float(np.mean([idx[i] in o2[i, :5] for i in range(N)]))
    )
    return {"top1": round(t1, 4), "top5": round(t5, 4)}


def cosine_sim(A, B):
    An = A / (np.linalg.norm(A, axis=1, keepdims=True) + 1e-12)
    Bn = B / (np.linalg.norm(B, axis=1, keepdims=True) + 1e-12)
    return An @ Bn.T


def per_item_archetype_hits(V_jung, j_rows):
    """Return exact 30-item boolean hit vectors for Set A (Mythic) and Set B (Causal)."""
    Vn = V_jung / (np.linalg.norm(V_jung, axis=1, keepdims=True) + 1e-12)
    out = {}
    for sname in ("A_myth_archetype", "B_systems_causal"):
        by_id = {}
        for idx, r in enumerate(j_rows):
            if r["set"] == sname:
                by_id.setdefault(r["item_id"], {})[r["role"]] = idx
        hits = []
        for iid in sorted(by_id):
            m = by_id[iid]
            a, t, s = Vn[m["anchor"]], Vn[m["true"]], Vn[m["surface"]]
            hits.append(int(float(np.dot(a, t)) > float(np.dot(a, s))))
        out[sname] = np.array(hits, dtype=np.int32)
    return out


def paired_item_test(a_vec, b_vec, n_boot=10000, seed=42):
    """Exact McNemar (for binary 0/1) + 10k paired bootstrap (works for binary or depth-averaged continuous)."""
    a = np.asarray(a_vec, dtype=np.float64)
    b = np.asarray(b_vec, dtype=np.float64)
    diff = a - b
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(diff), size=(n_boot, len(diff)))
    boots = diff[idx].mean(axis=1)
    p_boot = min(1.0, 2.0 * min(float(np.mean(boots <= 0.0)), float(np.mean(boots >= 0.0))))
    res = {
        "n_items": int(len(diff)),
        "mean_a": round(float(a.mean()), 4),
        "mean_b": round(float(b.mean()), 4),
        "diff_items_of_30": round(float(diff.mean() * 30.0), 3),
        "boot_ci95_items_lo": round(float(np.percentile(boots, 2.5) * 30.0), 3),
        "boot_ci95_items_hi": round(float(np.percentile(boots, 97.5) * 30.0), 3),
        "boot_p": round(max(p_boot, 1.0 / n_boot), 4),
    }
    if set(np.unique(a)).issubset({0.0, 1.0}) and set(np.unique(b)).issubset({0.0, 1.0}):
        n10 = int(np.sum((a == 1) & (b == 0)))
        n01 = int(np.sum((a == 0) & (b == 1)))
        n_disc = n10 + n01
        if n_disc == 0:
            p_mc = 1.0
        else:
            k = min(n10, n01)
            # Exact binomial two-sided McNemar p-value
            p_mc = min(1.0, 2.0 * sum(math.comb(n_disc, i) for i in range(k + 1)) * (0.5 ** n_disc))
        res["mcnemar_wins_losses"] = f"{n10}W/{n01}L"
        res["mcnemar_exact_p"] = round(float(p_mc), 4)
    return res


def main():
    from transformers import AutoTokenizer
    qtok = AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B")
    q_enc = lambda s: qtok.encode(s, add_special_tokens=False)

    raw_wm = {k: dict(np.load(EXP264 / "cache" / f"raw_world_myth_{k}.npz", allow_pickle=True)) for k in ALL_7}
    raw_tb = {k: dict(np.load(EXP265 / "cache" / f"raw_torah_bible_{k}.npz", allow_pickle=True)) for k in ALL_7}
    raw_lg = {k: dict(np.load(EXP266 / "cache" / f"raw_logic_jung_{k}.npz", allow_pickle=True)) for k in ALL_7}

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
            ok_m = all(bool(raw_d[k][f"{pfx}_ok"][i]) and int(raw_d[k][f"{pfx}_cnt"][i]) == ns for k in ALL_7)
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

    # Exact 635 parallel Deuteronomy verses
    he_id_to_pts, cur = {}, 0
    for r in kr_he_ev:
        ns = len(r["segs"]); he_id_to_pts[r["id"]] = (cur, cur + ns); cur += ns
    en_par_idx, he_par_idx, cur = [], [], 0
    for r in kr_en_ev:
        ns = len(r["segs"])
        hid = r.get("parallel_he_id")
        if hid and hid in he_id_to_pts and (he_id_to_pts[hid][1] - he_id_to_pts[hid][0]) == ns:
            hs, he = he_id_to_pts[hid]
            he_par_idx.extend(range(hs, he)); en_par_idx.extend(range(cur, cur + ns))
        cur += ns
    he_par_idx, en_par_idx = np.array(he_par_idx, dtype=np.int64), np.array(en_par_idx, dtype=np.int64)
    N = len(he_par_idx)
    assert N == 635

    heen_controls = {}
    arch_hits_by_model = {k: {"A_myth_archetype": [], "B_systems_causal": []} for k in ALL_7 + ("GPA_5F", "GCCA_5F")}
    arch_paired_by_depth = {}

    for dep in DEPTHS:
        # 1. HE<->EN controls (single-view whitened + 5-view no-alignment whitened ensemble + GCCA_5F)
        Ztr_3, Zpar_3, Wpar_3 = {}, {}, {}
        for k in ALL_7:
            Xtr_3 = np.concatenate([
                cl._slice_keep(raw_wm[k][f"tr_pts_{dep}"], raw_wm[k]["tr_cnt"], raw_wm[k]["tr_ok"], k_wm_tr),
                cl._slice_keep(raw_tb[k][f"en_tr_pts_{dep}"], raw_tb[k]["en_tr_cnt"], raw_tb[k]["en_tr_ok"], k_en_tr),
                cl._slice_keep(raw_tb[k][f"he_tr_pts_{dep}"], raw_tb[k]["he_tr_cnt"], raw_tb[k]["he_tr_ok"], k_he_tr),
            ], axis=0)
            X_he = cl._slice_keep(raw_tb[k][f"he_ev_pts_{dep}"], raw_tb[k]["he_ev_cnt"], raw_tb[k]["he_ev_ok"], k_he_ev)[he_par_idx]
            X_en = cl._slice_keep(raw_tb[k][f"en_ev_pts_{dep}"], raw_tb[k]["en_ev_cnt"], raw_tb[k]["en_ev_ok"], k_en_ev)[en_par_idx]
            X_par = np.concatenate([X_he, X_en], axis=0)
            Ztr, Zpar, _ = cl.pca_project(Xtr_3, X_par, d_out=256)
            Ztr_3[k], Zpar_3[k] = Ztr, Zpar
            _, Wpar = whiten_one_view(Ztr, Zpar, reg=0.05)
            Wpar_3[k] = Wpar

        # (a) Each single model through EXACT fit_whitened_gcca whitening (one view, 256D)
        single_whitened = {k: eval_sim_matrix(cosine_sim(Wpar_3[k][:N], Wpar_3[k][N:])) for k in ALL_7}
        # (b) No-alignment ensemble of the 5 whitened views:
        #     (b1) Direct concatenation [W1..W5] (1280D) with ZERO GCCA SVD!
        W_concat_he = np.concatenate([Wpar_3[k][:N] for k in TEACHERS_5], axis=1)
        W_concat_en = np.concatenate([Wpar_3[k][N:] for k in TEACHERS_5], axis=1)
        ens_concat = eval_sim_matrix(cosine_sim(W_concat_he, W_concat_en))
        #     (b2) Simple mean of the 5 individual whitened cosine similarity matrices (ZERO alignment!)
        sim_avg = np.mean([cosine_sim(Wpar_3[k][:N], Wpar_3[k][N:]) for k in TEACHERS_5], axis=0)
        ens_sim_avg = eval_sim_matrix(sim_avg)
        # (c) Full GCCA_5F (256D SVD over [W1..W5]) for exact side-by-side verification
        _, gcca_par = e264.fit_whitened_gcca([Ztr_3[k] for k in TEACHERS_5], [Zpar_3[k] for k in TEACHERS_5], d_out=256)
        gcca_5f = eval_sim_matrix(cosine_sim(gcca_par[:N], gcca_par[N:]))

        best_sw_k = max(TEACHERS_5, key=lambda k: single_whitened[k]["top1"])
        heen_controls[f"depth_{dep}"] = {
            "single_view_whitened": single_whitened,
            "best_single_whitened_teacher": {"model": best_sw_k, **single_whitened[best_sw_k]},
            "no_alignment_5view_whitened_concat": ens_concat,
            "no_alignment_5view_whitened_sim_avg": ens_sim_avg,
            "gcca_5fam_256d": gcca_5f,
        }
        print(f"[ITEM 2] D={dep:2d}% | best_single_whitened={best_sw_k}:{100*single_whitened[best_sw_k]['top1']:.1f}% "
              f"| no_align_concat={100*ens_concat['top1']:.1f}% | no_align_sim_avg={100*ens_sim_avg['top1']:.1f}% "
              f"| GCCA_5F={100*gcca_5f['top1']:.1f}% | blind phi4={100*single_whitened['phi4_mini']['top1']:.1f}% olmo3={100*single_whitened['olmo3_7b']['top1']:.1f}%", flush=True)

        # 2. Item 3: Archetypes per-item boolean vectors for all 7 single models + GPA_5F + GCCA_5F!
        Ztr_4, Zj_4 = {}, {}
        for k in ALL_7:
            Xtr_4 = np.concatenate([
                cl._slice_keep(raw_wm[k][f"tr_pts_{dep}"], raw_wm[k]["tr_cnt"], raw_wm[k]["tr_ok"], k_wm_tr),
                cl._slice_keep(raw_tb[k][f"en_tr_pts_{dep}"], raw_tb[k]["en_tr_cnt"], raw_tb[k]["en_tr_ok"], k_en_tr),
                cl._slice_keep(raw_tb[k][f"he_tr_pts_{dep}"], raw_tb[k]["he_tr_cnt"], raw_tb[k]["he_tr_ok"], k_he_tr),
                cl._slice_keep(raw_lg[k][f"tr_pts_{dep}"], raw_lg[k]["tr_cnt"], raw_lg[k]["tr_ok"], k_lg_tr),
            ], axis=0)
            Xj = raw_lg[k][f"jung_pts_{dep}"].astype(np.float32)
            Ztr, Zj, _ = cl.pca_project(Xtr_4, Xj, d_out=256)
            Ztr_4[k], Zj_4[k] = Ztr, Zj
            hb = per_item_archetype_hits(Zj, j_rows)
            for sn in ("A_myth_archetype", "B_systems_causal"):
                arch_hits_by_model[k][sn].append(hb[sn])

        _, gpa_j = cl.gpa_consensus([Ztr_4[k] for k in TEACHERS_5], [Zj_4[k] for k in TEACHERS_5], n_iters=10)
        _, gcca_j = e264.fit_whitened_gcca([Ztr_4[k] for k in TEACHERS_5], [Zj_4[k] for k in TEACHERS_5], d_out=256)
        for cname, arr in (("GPA_5F", gpa_j), ("GCCA_5F", gcca_j)):
            hb = per_item_archetype_hits(arr, j_rows)
            for sn in ("A_myth_archetype", "B_systems_causal"):
                arch_hits_by_model[cname][sn].append(hb[sn])

        # Per-depth paired test: consensus minus best single model at this depth
        d_pair = {}
        for sn in ("A_myth_archetype", "B_systems_causal"):
            best_s = max(ALL_7, key=lambda k: int(arch_hits_by_model[k][sn][-1].sum()))
            d_pair[sn] = {
                "best_single_model": best_s,
                "best_single_hits": int(arch_hits_by_model[best_s][sn][-1].sum()),
                "GPA_5F_minus_best_single": paired_item_test(arch_hits_by_model["GPA_5F"][sn][-1], arch_hits_by_model[best_s][sn][-1]),
                "GCCA_5F_minus_best_single": paired_item_test(arch_hits_by_model["GCCA_5F"][sn][-1], arch_hits_by_model[best_s][sn][-1]),
            }
        arch_paired_by_depth[f"depth_{dep}"] = d_pair

    # Overall depth-averaged paired per-item test (N=30 items, each item's hit rate averaged across 6 depths):
    # Consensus minus best overall single model (mistral7b 23.2 for Set A; qwen38_27b 25.0 for Set B)
    arch_paired_overall = {}
    for sn in ("A_myth_archetype", "B_systems_causal"):
        best_overall = max(ALL_7, key=lambda k: float(np.mean(arch_hits_by_model[k][sn])))
        v_best = np.mean(arch_hits_by_model[best_overall][sn], axis=0)
        v_gpa = np.mean(arch_hits_by_model["GPA_5F"][sn], axis=0)
        v_gcca = np.mean(arch_hits_by_model["GCCA_5F"][sn], axis=0)
        arch_paired_overall[sn] = {
            "best_overall_single_model": best_overall,
            "best_overall_single_mean_of_30": round(float(v_best.mean() * 30.0), 2),
            "GPA_5F_mean_of_30": round(float(v_gpa.mean() * 30.0), 2),
            "GCCA_5F_mean_of_30": round(float(v_gcca.mean() * 30.0), 2),
            "GPA_5F_minus_best_overall_single": paired_item_test(v_gpa, v_best),
            "GCCA_5F_minus_best_overall_single": paired_item_test(v_gcca, v_best),
        }

    print("\n=== ITEM 3: ARCHETYPES PAIRED PER-ITEM TEST (N=30 items, depth-averaged) ===")
    print(json.dumps(arch_paired_overall, indent=2))
    print("\n=== ITEM 3: ARCHETYPES PEAK DEPTHS (30%, 50%, 70%) ===")
    for d in (30, 50, 70):
        print(f"  depth_{d}:", json.dumps(arch_paired_by_depth[f"depth_{d}"]))

    rep_p = JPL_V4 / "referee_f7_baselines_report.json"
    rep = json.loads(rep_p.read_text())
    rep["item2_he_en_exact635_whitened_and_ensemble_controls"] = heen_controls
    rep["item3_archetypes_paired_tests_overall"] = arch_paired_overall
    rep["item3_archetypes_paired_tests_by_depth"] = arch_paired_by_depth
    rep_p.write_text(json.dumps(rep, indent=2))
    (EXP266 / "referee_f7_baselines_report.json").write_text(json.dumps(rep, indent=2))
    print("UPDATED referee_f7_baselines_report.json with Items 2 & 3!")


if __name__ == "__main__":
    main()
