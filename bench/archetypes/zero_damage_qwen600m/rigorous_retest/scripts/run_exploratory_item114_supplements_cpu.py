#!/usr/bin/env python3
"""
Exploratory Descriptive Supplement to Pre-Registered Item 114 (CPU-only):
  1. Complete 15 / 90% depth endpoints for 114a/114d shape (`pts`, matching primary 30/50/70/85%)
     per Author Direction (2026-11-30 22:09 PT, Point 5).
  2. Complete 15 / 30 / 50 / 70 / 85 / 90% Jung archetype recheck (`114e-114f`: Item 108 lex_adv,
     Item 110 fair far_vs_far & far_vs_near, Item 109 Claim C Q_jung7-PCA7_sc & 5-pair cos) on
     BOTH registered reads (`word_mean` and `clause_end`) plus `mean_excl_tok0` at `15/30/90%`,
     per Author Direction (2026-11-30 22:35 PT, Section D.1).

Strictly descriptive; the registered primary Item 114 verdict ("base higher", prereg_item114_base_vs_chat_report.json)
is NOT changed. Zero GPU, zero training, zero paper edits, zero text stored in output JSON.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
RIG_DIR = SCRIPT_DIR.parent
JPL_V4 = RIG_DIR / "v4_reasoning_unlock"
REPO_ROOT = SCRIPT_DIR.parents[4]
SYS_ROOT = Path(os.environ.get("SYSTEMONE_ROOT", str(REPO_ROOT.parent)))
REPO_ARCH = REPO_ROOT / "bench" / "archetypes"
V6_DIR = REPO_ROOT / "scripts" / "v6"

for _p in (str(REPO_ARCH), str(REPO_ARCH / "fluent"), str(V6_DIR), str(SCRIPT_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import named_arch235 as NA235  # noqa: E402
import nonjung_roles237 as NJ237  # noqa: E402
import plato_data as PD  # noqa: E402
import real_myth_basis239 as R239  # noqa: E402
import run_exploratory_item107_sec444_lexical_audit_cpu as i107  # noqa: E402
import run_exploratory_item108_110_partb_cpu as i108  # noqa: E402
import run_exploratory_item109_claim_c_recheck_cpu as i109  # noqa: E402
import run_prereg_item114_base_vs_chat_cpu as i114  # noqa: E402


def _eval_arch_read_depth(db, dc, d109b, d109c, pname: str, dep: int, read_kind: str,
                          S_tf_atu, atu_ids, prov_g, raw_p, divs, y_a, div2i,
                          j_s, j_r, w_s, w_r, f_s, f_r, rjt, rwt, div_t, vp, n_boot_109: int = 1000) -> dict:
    dk = f"d{dep}"
    key_aft = f"aft480__{dk}__{read_kind}"
    key_jung = f"jung__{dk}__{read_kind}"
    key_jobs = f"jobs__{dk}__{read_kind}"
    key_fam = f"fam__{dk}__{read_kind}"
    if key_aft not in db.files or key_aft not in dc.files:
        return {"missing": True, "key": key_aft}

    # 108 lex_adv
    rb = i108._score_atu_triplets_by_type(i108._cosine_sim_matrix(db[key_aft]), S_tf_atu, atu_ids, prov_g, raw_p, divs)
    rc = i108._score_atu_triplets_by_type(i108._cosine_sim_matrix(dc[key_aft]), S_tf_atu, atu_ids, prov_g, raw_p, divs)
    keep = rb["cnts"]["lexically_adversarial"] > 0
    hb, hc, cc = rb["hits"]["lexically_adversarial"][keep], rc["hits"]["lexically_adversarial"][keep], rb["cnts"]["lexically_adversarial"][keep]
    rng = np.random.default_rng(i114._det_seed(f"114sup|108|{read_kind}|{pname}|{dep}"))
    ix = rng.integers(0, len(cc), size=(5000, len(cc)))
    b108 = (hb[ix].sum(1) - hc[ix].sum(1)) / np.maximum(1.0, cc[ix].sum(1))
    lo3, hi3 = np.percentile(b108, [0.833333, 99.166667])
    m108 = {
        "base_acc": round(float(hb.sum() / cc.sum()), 5),
        "chat_acc": round(float(hc.sum() / cc.sum()), 5),
        "base_minus_chat": round(float((hb.sum() - hc.sum()) / cc.sum()), 5),
        "ci_bonf3": [round(float(lo3), 5), round(float(hi3), 5)],
        "sig_base_gt_chat": bool(lo3 > 0.0),
        "sig_chat_gt_base": bool(hi3 < 0.0),
    }

    # 110 fair
    m110 = {}
    rjb = i107._score_triplets_by_setting(i108._cosine_sim_matrix(db[key_jung]), j_s, j_r, 0.5)
    rwb = i107._score_triplets_by_setting(i108._cosine_sim_matrix(db[key_jobs]), w_s, w_r, 0.5)
    rjc = i107._score_triplets_by_setting(i108._cosine_sim_matrix(dc[key_jung]), j_s, j_r, 0.5)
    rwc = i107._score_triplets_by_setting(i108._cosine_sim_matrix(dc[key_jobs]), w_s, w_r, 0.5)
    for mode in ("far_vs_far_any_other_s", "far_vs_near"):
        gb = (rjb[mode]["acc_by_setting"] - rjt[mode]["acc_by_setting"]) - (rwb[mode]["acc_by_setting"] - rwt[mode]["acc_by_setting"])
        gc = (rjc[mode]["acc_by_setting"] - rjt[mode]["acc_by_setting"]) - (rwc[mode]["acc_by_setting"] - rwt[mode]["acc_by_setting"])
        dd = gb - gc
        rng2 = np.random.default_rng(i114._det_seed(f"114sup|110|{read_kind}|{pname}|{dep}|{mode}"))
        ix2 = rng2.integers(0, len(dd), size=(5000, len(dd)))
        bd = dd[ix2].mean(1)
        lo3, hi3 = np.percentile(bd, [0.833333, 99.166667])
        m110[mode] = {
            "base_gap": round(float(gb.mean()), 5),
            "chat_gap": round(float(gc.mean()), 5),
            "base_minus_chat": round(float(dd.mean()), 5),
            "ci_bonf3": [round(float(lo3), 5), round(float(hi3), 5)],
            "sig_base_gt_chat": bool(lo3 > 0.0),
            "sig_chat_gt_base": bool(hi3 < 0.0),
        }

    # 109 Claim C
    m109 = None
    if d109b is not None and d109c is not None and key_jung in d109b.files and key_jung in d109c.files:
        Zb_j = d109b[key_jung].astype(np.float64)
        Zc_j = d109c[key_jung].astype(np.float64)
        Zb_a = d109b[key_aft].astype(np.float64)
        Zc_a = d109c[key_aft].astype(np.float64)
        Qb_j = R239._centroid_basis_k(Zb_j, j_r, 8, 7)
        Qb_p = i109.A245._setting_centered_pca_basis_k(Zb_j, j_s, 7)
        Qc_j = R239._centroid_basis_k(Zc_j, j_r, 8, 7)
        Qc_p = i109.A245._setting_centered_pca_basis_k(Zc_j, j_s, 7)
        Ujb = NA235._ovr_dirs(Zb_j - Zb_j.mean(0, keepdims=True), j_r, 8)
        Ujc = NA235._ovr_dirs(Zc_j - Zc_j.mean(0, keepdims=True), j_r, 8)
        Uab0 = NA235._ovr_dirs(Zb_a - Zb_a.mean(0, keepdims=True), y_a, 10)
        Uac0 = NA235._ovr_dirs(Zc_a - Zc_a.mean(0, keepdims=True), y_a, 10)
        qp_b = float(np.mean(np.sum((Uab0 @ Qb_j) ** 2, 1)) - np.mean(np.sum((Uab0 @ Qb_p) ** 2, 1)))
        qp_c = float(np.mean(np.sum((Uac0 @ Qc_j) ** 2, 1)) - np.mean(np.sum((Uac0 @ Qc_p) ** 2, 1)))
        cb0 = Ujb @ Uab0.T
        cc0 = Ujc @ Uac0.T
        p5_b = float(np.mean([cb0[ji, di] for ji, di in vp]))
        p5_c = float(np.mean([cc0[ji, di] for ji, di in vp]))

        rng3 = np.random.default_rng(i114._det_seed(f"114sup|109|{read_kind}|{pname}|{dep}"))
        d_qp = np.empty(n_boot_109, dtype=np.float64)
        d_5p = np.empty(n_boot_109, dtype=np.float64)
        for bi in range(n_boot_109):
            parts = []
            for gs in div_t:
                parts.extend([gs[g] for g in rng3.integers(0, len(gs), size=len(gs))])
            ixb = np.concatenate(parts)
            yb = y_a[ixb]
            Uab = NA235._ovr_dirs(Zb_a[ixb] - Zb_a[ixb].mean(0, keepdims=True), yb, 10)
            Uac = NA235._ovr_dirs(Zc_a[ixb] - Zc_a[ixb].mean(0, keepdims=True), yb, 10)
            d_qp[bi] = (
                (np.mean(np.sum((Uab @ Qb_j) ** 2, 1)) - np.mean(np.sum((Uab @ Qb_p) ** 2, 1)))
                - (np.mean(np.sum((Uac @ Qc_j) ** 2, 1)) - np.mean(np.sum((Uac @ Qc_p) ** 2, 1)))
            )
            cb = Ujb @ Uab.T
            cc = Ujc @ Uac.T
            d_5p[bi] = float(np.mean([cb[ji, di] - cc[ji, di] for ji, di in vp]))
        lo_qp, hi_qp = np.percentile(d_qp, [0.833333, 99.166667])
        lo_5p, hi_5p = np.percentile(d_5p, [0.833333, 99.166667])
        m109 = {
            "Q_jung7_minus_PCA7_setcent": {
                "base": round(qp_b, 5),
                "chat": round(qp_c, 5),
                "base_minus_chat": round(qp_b - qp_c, 5),
                "ci_bonf3": [round(float(lo_qp), 5), round(float(hi_qp), 5)],
                "sig_base_gt_chat": bool(lo_qp > 0.0),
                "sig_chat_gt_base": bool(hi_qp < 0.0),
            },
            "predicted_5_pairings_mean_cos": {
                "base": round(p5_b, 5),
                "chat": round(p5_c, 5),
                "base_minus_chat": round(p5_b - p5_c, 5),
                "ci_bonf3": [round(float(lo_5p), 5), round(float(hi_5p), 5)],
                "sig_base_gt_chat": bool(lo_5p > 0.0),
                "sig_chat_gt_base": bool(hi_5p < 0.0),
            },
        }
    return {"item108_lex_adv": m108, "item110_fair": m110, "item109_claim_c": m109}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--states-dir", type=Path, required=True)
    ap.add_argument("--plato-dir", type=Path, default=REPO_ARCH / "fluent/plato")
    ap.add_argument("--folk-dir", type=Path, default=SYS_ROOT / "datasets/folklore_local_data")
    ap.add_argument("--out-json", type=Path, default=JPL_V4 / "exploratory_item114_supplements_report.json")
    args = ap.parse_args()
    t0 = time.time()

    # Part 1: Shape d15 & d90 (exact same mask & pipeline as primary Item 114)
    tr_rows = [json.loads(l) for l in open(args.plato_dir / "passages.jsonl", encoding="utf-8") if l.strip()]
    ev_rows = [json.loads(l) for l in open(args.plato_dir / "eval_passages.jsonl", encoding="utf-8") if l.strip()]
    shape_models = list(i114.BASE_TEACHERS) + [i114.BASE_TARGET] + list(i114.CHAT_TEACHERS) + [i114.CHAT_TARGET]
    sec41_npzs = {m: np.load(args.states_dir / f"sec41_states_{m}.npz") for m in shape_models}
    tr_keep = np.ones(len(tr_rows), dtype=bool)
    ev_keep = np.ones(len(ev_rows), dtype=bool)
    for d in sec41_npzs.values():
        tr_keep &= d["tr_ok"].astype(bool)
        ev_keep &= d["ev_ok"].astype(bool)
    ev_gids, ev_doms = [], []
    for i, r in enumerate(ev_rows):
        if ev_keep[i]:
            ns = int(len(r["segs"]))
            ev_gids.extend([str(r["group_id"])] * ns)
            ev_doms.extend([str(r["domain"])] * ns)

    shape_d15_d90 = {}
    for dep in (15, 90):
        dk = f"d{dep}"
        Z_tr, Z_ev = {}, {}
        for m in shape_models:
            Xtr = i114._slice_pts_keep(sec41_npzs[m][f"tr_pts_{dep}"], sec41_npzs[m]["tr_cnt"], sec41_npzs[m]["tr_ok"], tr_keep)
            Xev = i114._slice_pts_keep(sec41_npzs[m][f"ev_pts_{dep}"], sec41_npzs[m]["ev_cnt"], sec41_npzs[m]["ev_ok"], ev_keep)
            Z_tr[m], Z_ev[m], _ = PD.pca_project(Xtr, Xev, d_out=256)
        _, C_base_ev, _, ev_al_base, _ = PD.generalized_procrustes_consensus([Z_tr[m] for m in i114.BASE_TEACHERS], [Z_ev[m] for m in i114.BASE_TEACHERS], n_iters=10)
        _, C_chat_ev, _, ev_al_chat, _ = PD.generalized_procrustes_consensus([Z_tr[m] for m in i114.CHAT_TEACHERS], [Z_ev[m] for m in i114.CHAT_TEACHERS], n_iters=10)

        def _eval_lineup(C_ev, teachers, tgt_key, tag):
            sse_c, sst_t, r2_c = i114._sec41_2fold_procrustes_group_errors(C_ev, Z_ev[tgt_key], ev_gids, ev_doms)
            singles = {}
            for tm in teachers:
                sse_s, _, r2_s = i114._sec41_2fold_procrustes_group_errors(Z_ev[tm], Z_ev[tgt_key], ev_gids, ev_doms)
                singles[tm] = (sse_s, r2_s)
            best_t = max(singles, key=lambda k: singles[k][1])
            s2_boot = i114._boot_r2_diff(sse_c, sst_t, singles[best_t][0], sst_t, i114._det_seed(f"114sup|S2|{tag}|{dep}"))
            return {
                "S1_consensus_r2_frob": round(r2_c, 5),
                "best_single_teacher": best_t,
                "best_single_r2_frob": round(singles[best_t][1], 5),
                "all_singles_r2_frob": {k: round(v[1], 5) for k, v in singles.items()},
                "S2_consensus_minus_best_single": s2_boot,
                "_sse_c": sse_c,
                "_sst_t": sst_t,
            }

        res_b = _eval_lineup(C_base_ev, i114.BASE_TEACHERS, i114.BASE_TARGET, "base")
        res_c = _eval_lineup(C_chat_ev, i114.CHAT_TEACHERS, i114.CHAT_TARGET, "chat")
        res_b["S3_mean_pairwise_post_gpa_cosine"] = i114._mean_pairwise_cosine(ev_al_base)
        res_c["S3_mean_pairwise_post_gpa_cosine"] = i114._mean_pairwise_cosine(ev_al_chat)
        s1_diff = i114._boot_r2_diff(res_b.pop("_sse_c"), res_b.pop("_sst_t"), res_c.pop("_sse_c"), res_c.pop("_sst_t"), i114._det_seed(f"114sup|S1|{dep}"))
        _, _, r2_b2c = i114._sec41_2fold_procrustes_group_errors(C_base_ev, Z_ev[i114.CHAT_TARGET], ev_gids, ev_doms)
        _, _, r2_c2b = i114._sec41_2fold_procrustes_group_errors(C_chat_ev, Z_ev[i114.BASE_TARGET], ev_gids, ev_doms)
        fam_direct = {}
        for fam, mb, mc in (("gemma4_e4b", "gemma4_e4b_base", "gemma4_e4b"), ("qwen35_9b", "qwen35_9b_base", "qwen35_9b"), ("mistral7b", "mistral7b_base", "mistral7b"), ("olmo3_7b", "olmo3_7b_base", "olmo3_7b")):
            _, _, r_bc = i114._sec41_2fold_procrustes_group_errors(Z_ev[mb], Z_ev[mc], ev_gids, ev_doms)
            _, _, r_cb = i114._sec41_2fold_procrustes_group_errors(Z_ev[mc], Z_ev[mb], ev_gids, ev_doms)
            fam_direct[fam] = {"base_to_chat_r2": round(r_bc, 5), "chat_to_base_r2": round(r_cb, 5), "sym_r2": round(0.5 * (r_bc + r_cb), 5)}
        shape_d15_d90[dk] = {
            "base_lineup": res_b,
            "chat_lineup": res_c,
            "S1_base_minus_chat": s1_diff,
            "item114d_same_shape": {
                "base_consensus_to_chat_heldout_r2": round(r2_b2c, 5),
                "chat_consensus_to_base_heldout_r2": round(r2_c2b, 5),
                "direct_family_base_vs_chat_r2": fam_direct,
            },
        }
        print(f"[114_SUP] shape {dk}: base={res_b['S1_consensus_r2_frob']:.5f} chat={res_c['S1_consensus_r2_frob']:.5f} diff={s1_diff['diff']:+.5f} {s1_diff['ci95']}", flush=True)

    # Part 2: Jung recheck across 15/30/50/70/85/90% on BOTH word_mean and clause_end (plus mean_excl_tok0 at 15/30/90%)
    aft_all = json.loads((args.folk_dir / "aft_real_myths_500.json").read_text(encoding="utf-8"))
    manifest = json.loads((REPO_ARCH / "selfshape/aft_clean248_manifest.json").read_text(encoding="utf-8"))
    keep480 = np.array([bool(m["included"]) for m in manifest], dtype=bool)
    aft_480 = [r for r, k in zip(aft_all, keep480) if k]
    atu_ids = np.array([str(r["atu_id"]) for r in aft_480])
    prov_g = np.array([str(r["adjudicated_provenance"]) for r in aft_480])
    raw_p = np.array([str(r["provenance"]) for r in aft_480])
    divs = np.array([str(r["division"]) for r in aft_480])
    div_names = list(R239.ATU_DIVS)
    div2i = {d: i for i, d in enumerate(div_names)}
    y_a = np.array([div2i[r["division"]] for r in aft_480], dtype=int)
    S_tf_atu = i107._tfidf_cosine_matrix([str(r["text"]) for r in aft_480])

    j_rows = NA235.load_named_arch_data()
    w_rows = NJ237.load_nonjung_data()
    f_rows = json.loads((REPO_ARCH / "selfshape/family_roles239_data.json").read_text(encoding="utf-8"))
    j_s = np.array([int(r["setting_id"]) for r in j_rows], dtype=np.int32)
    j_r = np.array([NA235.ARCHETYPES.index(str(r["archetype"])) for r in j_rows], dtype=np.int32)
    w_s = np.array([int(r["setting_id"]) for r in w_rows], dtype=np.int32)
    w_r = np.array([NJ237.ROLES.index(str(r["role"])) for r in w_rows], dtype=np.int32)
    f_s = np.array([int(r["setting_id"]) for r in f_rows], dtype=np.int32)
    f_r = np.array([R239.FAM_ROLES.index(str(r["role"])) for r in f_rows], dtype=np.int32)
    Sj_tf = i107._tfidf_cosine_matrix([str(r["text"]) for r in j_rows])
    Sw_tf = i107._tfidf_cosine_matrix([str(r["text"]) for r in w_rows])
    rjt = i107._score_triplets_by_setting(Sj_tf, j_s, j_r, 0.5)
    rwt = i107._score_triplets_by_setting(Sw_tf, w_s, w_r, 0.5)

    j2i = {a: i for i, a in enumerate(NA235.ARCHETYPES)}
    vp = [(j2i[ja], div2i[da]) for ja, da in i109.MAPPED_PAIRS_5]
    div_t = []
    for c in range(10):
        ix_c = np.where(y_a == c)[0]
        by_t = {}
        for ii in ix_c:
            by_t.setdefault(str(atu_ids[ii]), []).append(ii)
        div_t.append([np.array(v, dtype=int) for v in by_t.values()])

    read_schedules = {
        "word_mean": (15, 30, 50, 70, 85, 90),
        "clause_end": (15, 30, 50, 70, 85, 90),
        "mean_excl_tok0": (15, 30, 90),
    }
    arch_sup = {rk: {} for rk in read_schedules}
    for pname, mb, mc in i114.ALL_6_PAIRS_111A:
        db = np.load(args.states_dir / f"partb_states_{mb}.npz")
        dc = np.load(args.states_dir / f"partb_states_{mc}.npz")
        p109b = args.states_dir / f"item109b_states_{mb}.npz"
        p109c = args.states_dir / f"item109b_states_{mc}.npz"
        d109b = np.load(p109b) if p109b.exists() else None
        d109c = np.load(p109c) if p109c.exists() else None
        for rk, deps in read_schedules.items():
            arch_sup[rk][pname] = {}
            for dep in deps:
                arch_sup[rk][pname][f"d{dep}"] = _eval_arch_read_depth(
                    db, dc, d109b, d109c, pname, dep, rk,
                    S_tf_atu, atu_ids, prov_g, raw_p, divs, y_a, div2i,
                    j_s, j_r, w_s, w_r, f_s, f_r, rjt, rwt, div_t, vp, n_boot_109=1000,
                )
        print(f"[114_SUP] finished archetypes pair={pname} elapsed={time.time()-t0:.1f}s", flush=True)

    # Compute descriptive verdicts per read & depth using the exact 114f rule
    verdicts_sup = {}
    for rk, deps in read_schedules.items():
        verdicts_sup[rk] = {}
        for metric_name, getter in (
            ("item108_lex_adv", lambda d: d["item108_lex_adv"]),
            ("item110_far_vs_far", lambda d: d["item110_fair"]["far_vs_far_any_other_s"]),
            ("item110_far_vs_near", lambda d: d["item110_fair"]["far_vs_near"]),
            ("item109_Qjung_minus_PCA7sc", lambda d: d["item109_claim_c"]["Q_jung7_minus_PCA7_setcent"]),
            ("item109_5pair_cos", lambda d: d["item109_claim_c"]["predicted_5_pairings_mean_cos"]),
        ):
            verdicts_sup[rk][metric_name] = {}
            for dep in deps:
                dk = f"d{dep}"
                g_rec = getter(arch_sup[rk]["gemma4_31b"][dk])
                others = [getter(arch_sup[rk][p][dk]) for p in arch_sup[rk] if p != "gemma4_31b"]
                n_b = sum(1 for x in others if x["sig_base_gt_chat"])
                n_c = sum(1 for x in others if x["sig_chat_gt_base"])
                if g_rec["sig_base_gt_chat"] and n_b >= 4:
                    vd = "Base models carry more"
                elif g_rec["sig_chat_gt_base"] and n_c >= 4:
                    vd = "chat tuning adds"
                else:
                    vd = "mixed"
                verdicts_sup[rk][metric_name][dk] = {
                    "verdict": vd,
                    "gemma_sig_base": bool(g_rec["sig_base_gt_chat"]),
                    "gemma_sig_chat": bool(g_rec["sig_chat_gt_base"]),
                    "n_other_sig_base": int(n_b),
                    "n_other_sig_chat": int(n_c),
                }

    out = {
        "status": "COMPLETE",
        "exploratory_only": True,
        "descriptive_only": True,
        "registered_item114_verdict_unchanged": True,
        "item": "Item 114 Descriptive Supplements — d15/d90 Shape + All-Depth (15-90%) Both-Read (word_mean & clause_end) Jung Recheck",
        "shape_d15_d90_descriptive": shape_d15_d90,
        "archetypes_by_read_and_pair_descriptive": arch_sup,
        "archetypes_verdicts_descriptive": verdicts_sup,
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "elapsed_sec": round(time.time() - t0, 2),
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"[114_SUP DONE] saved -> {args.out_json} in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
