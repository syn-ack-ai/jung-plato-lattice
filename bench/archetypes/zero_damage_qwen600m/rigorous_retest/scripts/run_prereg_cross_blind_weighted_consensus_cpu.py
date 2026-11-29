"""Pre-Registered Replication (Referee Item 4): Cross-Blind Weighted Consensus Transfer (`phi4_mini` <-> `olmo3_7b`).

STATUS: PREREGISTERED REPLICATION (logged 2026-11-29T08:00-08:00 in `prereg_missing_part.md`).
QUEUED STRICTLY BEHIND PHASE A TIER 1 — DO NOT RUN BEFORE TIER 1 REVIEW!

Protocol (strictly zero target-family leakage):
  In `exploratory_weighted_consensus_report.json`, inner-CV simplex weights `w` were fitted on the
  fit split `(Z_tr, Y_tr)` of the SAME blind target family whose held-out fold `Y_te` was scored.
  Because the simplex contains every one-hot single teacher (`w_k = 1`), beating the best single
  teacher on the same target family is nearly guaranteed in-class.

  This pre-registered replication tests TRUE CROSS-BLIND GENERALIZATION of learned family weights:
    - Fit non-negative simplex weights `w_{phi4}` (`w_k >= 0, sum_k w_k = 1`, both per-depth and
      global across depths) strictly on `phi4_mini`'s outer train fold (`Z_tr`, `Y_{phi4, tr}`),
      FREEZE `w_{phi4}`, and score the resulting weighted consensus on `olmo3_7b`'s held-out fold!
    - Reverse: fit `w_{olmo3}` strictly on `olmo3_7b`'s outer train fold, FREEZE `w_{olmo3}`, and
      score on `phi4_mini`'s held-out fold!
  Evaluates Prose Sec. 4.1 (`30% C5`, `30/50% C4`), World Myth (`15/30/50/70/85/90%`), and Code
  (`15/30/50/70/85/90%`) across all 3 map classes (`procrustes`, `procrustes_per_axis_scale`,
  `ridge`), reporting cross-blind weighted consensus minus (a) best single teacher, (b) equal-weight
  GPA, and (c) same-blind inner-CV weighted consensus, all with 10k paired group-bootstrap 95% CIs.
"""
from collections import defaultdict
import json
import os
from pathlib import Path
import random
import sys
import time

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[5]
RIG_DIR = Path(__file__).resolve().parent.parent
JPL_V4 = RIG_DIR / "v4_reasoning_unlock"
SYS_ROOT = Path(os.environ.get("SYSTEMONE_ROOT", str(REPO_ROOT.parent)))

E258_DIR = SYS_ROOT / "exp258_code_lattice"
E264_DIR = SYS_ROOT / "exp264_world_myth_jung"
E267_DIR = SYS_ROOT / "exp267_code_5fam_6depth"
FLUENT_DIR = REPO_ROOT / "bench" / "archetypes" / "fluent"
for p in (str(E258_DIR), str(E264_DIR), str(FLUENT_DIR), str(Path(__file__).resolve().parent)):
    if p not in sys.path:
        sys.path.insert(0, p)

import run_exploratory_weighted_consensus_cpu as wc  # noqa: E402
import run_section2_1_lexical_lattice_baselines as s21  # noqa: E402
import run_unified_ridge_procrustes_ladder_cpu as ul  # noqa: E402


def run_cross_blind_suite(name, depths, teacher_keys, blind_keys, X_by_d_k, Y_by_d_bk, folds, grps, g_ids, n_groups, fixed_ref_teacher):
    assert len(blind_keys) == 2, f"Expected exactly 2 blind targets, got {blind_keys}"
    b0, b1 = blind_keys[0], blind_keys[1]
    other_blind = {b0: b1, b1: b0}
    K = len(teacher_keys)
    modes = ("procrustes", "procrustes_per_axis_scale", "ridge")

    # 1. Outer-fold train-only GPA rotations (exact parity with `wc.run_weighted_consensus_suite`)
    Z_al = {d: {} for d in depths}
    for d in depths:
        for tf in (0, 1):
            tr, te = folds != tf, folds == tf
            Z_al[d][tf] = wc.fit_gpa_rotations_train_only(
                [X_by_d_k[d][k][tr] for k in teacher_keys],
                [X_by_d_k[d][k][te] for k in teacher_keys],
                n_iters=10,
            )

    # 2. Global cross-blind weights fitted strictly on each blind target's outer train fold
    w_global = {bk: {} for bk in blind_keys}
    for tf in (0, 1):
        tr = folds != tf
        grps_tr = [grps[i] for i in np.flatnonzero(tr)]
        for bk in blind_keys:
            w_global[bk][tf] = wc.fit_innercv_target_simplex_weights(
                [Z_al[d][tf][0] for d in depths],
                [Y_by_d_bk[d][bk][tr] for d in depths],
                grps_tr,
                seed=2026 + tf,
            )

    variants = (
        "equal_gpa",
        "cross_blind_per_depth",
        "cross_blind_global",
        "same_blind_per_depth",
        "same_blind_global",
    )
    suite_out = {
        "name": name,
        "depths": list(depths),
        "teacher_keys": list(teacher_keys),
        "blind_keys": list(blind_keys),
        "cross_blind_mapping": {bk: f"weights_fitted_on_{other_blind[bk]}_frozen_scored_on_{bk}" for bk in blind_keys},
        "global_weights_by_source_blind_fold": {
            bk: {f"fold{tf}": {k: round(float(w_global[bk][tf][i]), 4) for i, k in enumerate(teacher_keys)} for tf in (0, 1)}
            for bk in blind_keys
        },
        "by_depth": {},
    }

    for d in depths:
        w_d = {bk: {} for bk in blind_keys}
        for tf in (0, 1):
            tr = folds != tf
            grps_tr = [grps[i] for i in np.flatnonzero(tr)]
            for bk in blind_keys:
                w_d[bk][tf] = wc.fit_innercv_target_simplex_weights(
                    [Z_al[d][tf][0]], [Y_by_d_bk[d][bk][tr]], grps_tr, seed=3000 + d + tf
                )

        raw_m = {m: {cand: {} for cand in list(teacher_keys) + list(variants)} for m in modes}
        for tk in teacher_keys:
            X_tf = {tf: (X_by_d_k[d][tk][folds != tf], X_by_d_k[d][tk][folds == tf]) for tf in (0, 1)}
            for bk in blind_keys:
                r3 = wc.eval_3maps_from_fold_features(X_tf, Y_by_d_bk[d][bk], folds, grps, g_ids, n_groups)
                for m in modes:
                    raw_m[m][tk][bk] = r3[m]

        for vname in variants:
            for bk in blind_keys:
                src_bk = other_blind[bk] if vname.startswith("cross_blind") else bk
                X_tf = {}
                for tf in (0, 1):
                    if vname == "equal_gpa":
                        w = np.full(K, 1.0 / K, dtype=np.float64)
                    elif vname.endswith("per_depth"):
                        w = w_d[src_bk][tf]
                    else:
                        w = w_global[src_bk][tf]
                    z_tr_l, z_te_l = Z_al[d][tf]
                    X_tr_raw = sum(w[i] * z_tr_l[i] for i in range(K))
                    X_te_raw = sum(w[i] * z_te_l[i] for i in range(K))
                    tr_mu = X_tr_raw.mean(axis=0, keepdims=True)
                    tr_rms = max(1e-12, float(np.sqrt(np.mean((X_tr_raw - tr_mu) ** 2))))
                    X_tf[tf] = ((X_tr_raw - tr_mu) / tr_rms, (X_te_raw - tr_mu) / tr_rms)
                r3 = wc.eval_3maps_from_fold_features(X_tf, Y_by_d_bk[d][bk], folds, grps, g_ids, n_groups)
                for m in modes:
                    raw_m[m][vname][bk] = r3[m]

        depth_out = {
            "per_depth_weights_by_source_blind_fold": {
                bk: {f"fold{tf}": {k: round(float(w_d[bk][tf][i]), 4) for i, k in enumerate(teacher_keys)} for tf in (0, 1)}
                for bk in blind_keys
            },
            "by_map": {},
        }
        for m in modes:
            mean_r2 = {cand: round(float(np.mean([raw_m[m][cand][bk]["r2_frob"] for bk in blind_keys])), 5) for cand in list(teacher_keys) + list(variants)}
            per_blind_r2 = {
                bk: {cand: raw_m[m][cand][bk]["r2_frob"] for cand in list(teacher_keys) + list(variants)}
                for bk in blind_keys
            }
            best_t = max(teacher_keys, key=lambda k: mean_r2[k])
            contrasts = {}
            for vname in ("cross_blind_per_depth", "cross_blind_global", "equal_gpa"):
                contrasts[f"{vname}_minus_best_single_{best_t}"] = ul.paired_group_boot_diff(raw_m[m][vname], raw_m[m][best_t], seed=2026 + d)
                contrasts[f"{vname}_minus_fixed_ref_{fixed_ref_teacher}"] = ul.paired_group_boot_diff(raw_m[m][vname], raw_m[m][fixed_ref_teacher], seed=2126 + d)
            contrasts["cross_blind_per_depth_minus_equal_gpa"] = ul.paired_group_boot_diff(raw_m[m]["cross_blind_per_depth"], raw_m[m]["equal_gpa"], seed=2226 + d)
            contrasts["cross_blind_global_minus_equal_gpa"] = ul.paired_group_boot_diff(raw_m[m]["cross_blind_global"], raw_m[m]["equal_gpa"], seed=2326 + d)
            contrasts["cross_blind_per_depth_minus_same_blind_per_depth"] = ul.paired_group_boot_diff(raw_m[m]["cross_blind_per_depth"], raw_m[m]["same_blind_per_depth"], seed=2426 + d)
            depth_out["by_map"][m] = {
                "mean_r2_frob": mean_r2,
                "per_blind_r2_frob": per_blind_r2,
                "best_single_teacher": best_t,
                "contrasts_10k_group_boot": contrasts,
            }
        suite_out["by_depth"][f"d{d}"] = depth_out
        bm = depth_out["by_map"]["ridge"]
        bt = bm["best_single_teacher"]
        mr = bm["mean_r2_frob"]
        print(
            f"  [XBLIND {name} d={d:2d}% RIDGE] best({bt})={mr[bt]:.5f} | eq={mr['equal_gpa']:.5f} ({mr['equal_gpa']-mr[bt]:+.5f}) | "
            f"xblind_d={mr['cross_blind_per_depth']:.5f} ({mr['cross_blind_per_depth']-mr[bt]:+.5f}) | "
            f"xblind_g={mr['cross_blind_global']:.5f} ({mr['cross_blind_global']-mr[bt]:+.5f})",
            flush=True,
        )
    return suite_out


def main():
    t0 = time.time()
    import extract_world_myth_5fam_mlx as e264
    import plato_data as pd_mod

    report = {
        "status": "PREREGISTERED_REPLICATION",
        "prereg_timestamp": "2026-11-29T08:00-08:00",
        "description": (
            "Pre-registered cross-blind weighted consensus replication: simplex weights fitted strictly "
            "on phi4_mini outer train fold, frozen, and scored on olmo3_7b held-out fold, and the reverse."
        ),
        "suites": {},
    }

    # Suite 1: Paper Sec. 4.1 Prose
    plato_dir = SYS_ROOT / "bench" / "archetypes" / "fluent" / "plato"
    train_rows = [json.loads(l) for l in open(plato_dir / "passages.jsonl")]
    eval_rows = [json.loads(l) for l in open(plato_dir / "eval_passages.jsonl")]
    tk = pd_mod.load_bpe8k()
    bpe_enc = lambda s: tk.encode(s).ids
    c5_keys = list(pd_mod.CONSENSUS_KEYS)
    blinds = list(pd_mod.BLIND_KEYS)
    all_keys = c5_keys + blinds
    raw = {k: {fld: d[fld] for fld in d.files} for k, d in ((kk, np.load(plato_dir / f"raw_{kk}.npz")) for kk in all_keys)}

    tr_keep_masks = {k: [] for k in all_keys}
    for r_i, r in enumerate(train_rows):
        n_seg = len(r["segs"])
        b_ids, b_pts = pd_mod.boundary_token_indices(bpe_enc, r["segs"])
        ok = (2 <= len(b_ids) <= 512 and len(b_pts) == n_seg and all(bool(raw[k]["tr_ok"][r_i]) and int(raw[k]["tr_cnt"][r_i]) == n_seg for k in all_keys))
        for k in all_keys:
            tr_keep_masks[k].extend([ok] * int(raw[k]["tr_cnt"][r_i]))

    ev_keep_masks = {k: [] for k in all_keys}
    ev_pt_groups, ev_pt_domains = [], []
    for r_i, r in enumerate(eval_rows):
        n_seg = len(r["segs"])
        b_ids, b_pts = pd_mod.boundary_token_indices(bpe_enc, r["segs"])
        ok = (2 <= len(b_ids) <= 512 and len(b_pts) == n_seg and all(bool(raw[k]["ev_ok"][r_i]) and int(raw[k]["ev_cnt"][r_i]) == n_seg for k in all_keys))
        for k in all_keys:
            ev_keep_masks[k].extend([ok] * int(raw[k]["ev_cnt"][r_i]))
        if ok:
            for _ in range(n_seg):
                ev_pt_groups.append(r.get("group_id", ""))
                ev_pt_domains.append(r.get("domain", ""))

    Y30_ev = {}
    for k in all_keys:
        _, Y30_ev[k], _ = pd_mod.pca_project(
            raw[k]["tr_pts"][np.array(tr_keep_masks[k], dtype=bool)].astype(np.float64),
            raw[k]["ev_pts"][np.array(ev_keep_masks[k], dtype=bool)].astype(np.float64),
            d_out=256,
        )

    dom_groups = defaultdict(list)
    seen_g = set()
    for g, dm in zip(ev_pt_groups, ev_pt_domains):
        if g not in seen_g:
            seen_g.add(g); dom_groups[dm].append(g)
    g_fold = {}
    rng = random.Random(2288)
    for dm in sorted(dom_groups):
        gs = list(dom_groups[dm]); rng.shuffle(gs)
        half = len(gs) // 2
        for i, g in enumerate(gs):
            g_fold[g] = 0 if i < half else 1
    folds_p = np.array([g_fold[g] for g in ev_pt_groups], dtype=np.int32)
    uniq_gp = sorted(set(ev_pt_groups))
    g_to_idx_p = {g: i for i, g in enumerate(uniq_gp)}
    g_ids_p = np.array([g_to_idx_p[g] for g in ev_pt_groups], dtype=np.int32)

    report["suites"]["prose_sec4_1_30pct_C5"] = run_cross_blind_suite(
        "prose_sec4_1_30pct_C5", (30,), c5_keys, blinds,
        {30: {k: Y30_ev[k] for k in c5_keys}}, {30: {bk: Y30_ev[bk] for bk in blinds}},
        folds_p, ev_pt_groups, g_ids_p, len(uniq_gp), fixed_ref_teacher="mistral7b",
    )

    d50_dir = plato_dir / "depth50_distill"
    keys_50_t = ["gemma4_e4b", "qwen35_9b", "llama31_8b", "mistral7b"]
    raw50 = {k: np.load(d50_dir / f"raw50_{k}.npz") for k in keys_50_t + blinds}
    n_tr50 = len(raw50["mistral7b"]["tr_ok"])
    tr50_keep = {k: [] for k in keys_50_t + blinds}
    for i in range(n_tr50):
        cnt0 = int(raw50["mistral7b"]["tr_cnt"][i])
        ok = all(bool(raw50[k]["tr_ok"][i]) and int(raw50[k]["tr_cnt"][i]) == cnt0 for k in keys_50_t + blinds)
        for k in keys_50_t + blinds:
            tr50_keep[k].extend([ok] * int(raw50[k]["tr_cnt"][i]))
    Y50_ev = {}
    for k in keys_50_t + blinds:
        _, Y50_ev[k], _ = pd_mod.pca_project(
            raw50[k]["tr_pts"][np.array(tr50_keep[k], dtype=bool)].astype(np.float64),
            raw50[k]["ev_pts"].astype(np.float64),
            d_out=256,
        )
    report["suites"]["prose_sec4_1_30_50_C4"] = run_cross_blind_suite(
        "prose_sec4_1_30_50_C4", (30, 50), keys_50_t, blinds,
        {30: {k: Y30_ev[k] for k in keys_50_t}, 50: {k: Y50_ev[k] for k in keys_50_t}},
        {30: {bk: Y30_ev[bk] for bk in blinds}, 50: {bk: Y50_ev[bk] for bk in blinds}},
        folds_p, ev_pt_groups, g_ids_p, len(uniq_gp), fixed_ref_teacher="mistral7b",
    )

    # Suites 2 & 3: World Myth & Code (6 depths)
    _, tok_q = s21.load_qwen06b_embeddings()
    t5_5f = ("gemma4_31b", "qwen38_27b", "inkling2_mini", "llama31_8b", "mistral7b")
    blinds_5f = ("phi4_mini", "olmo3_7b")
    depths_6 = (15, 30, 50, 70, 85, 90)

    d264 = dict(np.load(E264_DIR / "targets_world_myth_5fam_gcca_gpa.npz", allow_pickle=True))
    m264 = ul.load_teacher_eval_matrices_5fam(
        E264_DIR / "cache", "raw_world_myth", E264_DIR / "data" / "world_myth_train.jsonl", E264_DIR / "data" / "world_myth_eval.jsonl",
        d264, depths_6, tok_q, stratify_fn=lambda rs: e264.stratify_balanced(rs, per_work=100),
    )
    grps_264 = [str(x) for x in d264["ev_pt_groups"]]
    folds_264, uniq_264, g_ids_264 = ul.make_2fold_groups(grps_264)
    report["suites"]["world_myth_5fam_6depth"] = run_cross_blind_suite(
        "world_myth_5fam_6depth", depths_6, t5_5f, blinds_5f,
        {d: {k: m264[d][k] for k in t5_5f} for d in depths_6},
        {d: {bk: d264[f"{bk}_{d}_ev"].astype(np.float64) for bk in blinds_5f} for d in depths_6},
        folds_264, grps_264, g_ids_264, len(uniq_264), fixed_ref_teacher="mistral7b",
    )

    e261_dir = SYS_ROOT / "exp261_whole_model"
    d267 = dict(np.load(E267_DIR / "targets_code_5fam_6depth_gcca_gpa.npz", allow_pickle=True))
    m267 = ul.load_teacher_eval_matrices_5fam(
        E267_DIR / "cache", "raw_code5f", e261_dir / "code_train_ast_dense.jsonl", e261_dir / "code_eval_ast_dense.jsonl",
        d267, depths_6, tok_q, stratify_fn=None,
    )
    grps_267 = [str(x) for x in d267["ev_pt_groups"]]
    folds_267, uniq_267, g_ids_267 = ul.make_2fold_groups(grps_267)
    report["suites"]["code_5fam_6depth"] = run_cross_blind_suite(
        "code_5fam_6depth", depths_6, t5_5f, blinds_5f,
        {d: {k: m267[d][k] for k in t5_5f} for d in depths_6},
        {d: {bk: d267[f"{bk}_{d}_ev"].astype(np.float64) for bk in blinds_5f} for d in depths_6},
        folds_267, grps_267, g_ids_267, len(uniq_267), fixed_ref_teacher="llama31_8b",
    )

    report["elapsed_sec"] = round(time.time() - t0, 1)
    out_p = JPL_V4 / "prereg_cross_blind_weighted_consensus_report.json"
    out_p.write_text(json.dumps(report, indent=2))
    print(f"\n[DONE] Saved {out_p} in {report['elapsed_sec']}s", flush=True)


if __name__ == "__main__":
    main()
