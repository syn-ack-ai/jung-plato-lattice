"""Pre-Registered Cross-Blind Weighted Consensus Study (`phi4_mini` <-> `olmo3_7b`).

STATUS: PREREGISTERED (amended 2026-11-29T08:22-08:00 in `prereg_missing_part.md` BEFORE execution).
QUEUED STRICTLY BEHIND PHASE A TIER 1 — DO NOT RUN BEFORE TIER 1 REVIEW!

Two strictly separated parts (ONLY Part B may be called a replication in notes or paper):
  - Part A — Same-Data Robustness Check (NOT a replication; already inspected with inner-CV weights in `63cbab5`):
      * `prose_sec4_1_30pct_C5`, `prose_sec4_1_30_50_C4`
      * `world_myth_5fam_6depth` (`15/30/50/70/85/90%`)
      * `code_5fam_6depth`       (`15/30/50/70/85/90%`)
  - Part B — Confirmatory Replication Sets (completely untouched by any prior weighting analysis):
      * `formal_logic_5fam_6depth`  (`exp266`, 295 passage groups across 2 unseen works: Carroll + Spinoza; 6 depths)
      * `english_bible_5fam_6depth` (`exp265`, 269 passage groups across 3 unseen books: Deut + Job + Luke; 6 depths;
                                     requires re-running committed `extract_torah_bible_5fam_mlx.py` to restore cleaned raw caches)
      * `hebrew_torah_5fam_6depth`  (`exp265`, 129 non-overlapping 5-verse passage groups from 1 unseen book [Deuteronomy —
                                     single-book caveat recorded pre-run]; 6 depths; restored by the same script)

Locked Decision Rule (recorded pre-run in `prereg_missing_part.md`):
  - Primary endpoint: **Ridge**, per-depth simplex weights (`w_k >= 0, sum_k w_k = 1`) fitted strictly
    on one blind family's outer train fold and FROZEN, evaluated on the OTHER blind family's held-out
    fold. Contrast: `cross_blind_per_depth - best_single_teacher` (where `best_single_teacher` is
    selected by held-out score on THAT target blind family), 10,000-draw paired group-bootstrap 95% CI.
  - Pass rule: A text set PASSES ONLY IF the primary Ridge contrast is strictly positive with 95% CI
    excluding `0` at **EVERY depth** in **BOTH directions** (`phi4_mini -> olmo3_7b` AND
    `olmo3_7b -> phi4_mini`).
  - Meaning of FAIL: The learned family weights are **target-specific** (do not generalize across
    blind target families).
  - Secondary endpoints (reported either way): `cross_blind - same_blind` and `cross_blind - equal_gpa`
    (with 10k paired group-bootstrap 95% CIs in each direction and averaged across both directions), plus
    global cross-depth weights and Procrustes / per-axis-scale Procrustes maps.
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
E265_DIR = SYS_ROOT / "exp265_torah_bible_myth"
E266_DIR = SYS_ROOT / "exp266_formal_logic"
E267_DIR = SYS_ROOT / "exp267_code_5fam_6depth"
FLUENT_DIR = REPO_ROOT / "bench" / "archetypes" / "fluent"
for p in (str(E258_DIR), str(E264_DIR), str(FLUENT_DIR), str(Path(__file__).resolve().parent)):
    if p not in sys.path:
        sys.path.insert(0, p)

import extract_and_align_code_lattice as cl  # noqa: E402
import run_exploratory_weighted_consensus_cpu as wc  # noqa: E402
import run_section2_1_lexical_lattice_baselines as s21  # noqa: E402
import run_unified_ridge_procrustes_ladder_cpu as ul  # noqa: E402


def single_blind_group_boot_diff(res_a: dict, res_b: dict, n_boot: int = 10000, seed: int = 2026):
    """Exact 10k paired group-bootstrap 95% CI for `res_a - res_b` on ONE specific blind target family."""
    ga_sse, ga_sst = np.asarray(res_a["g_sse"], dtype=np.float64), np.asarray(res_a["g_sst"], dtype=np.float64)
    gb_sse, gb_sst = np.asarray(res_b["g_sse"], dtype=np.float64), np.asarray(res_b["g_sst"], dtype=np.float64)
    n_g = len(ga_sse)
    obs_a = 1.0 - float(ga_sse.sum()) / max(1e-12, float(ga_sst.sum()))
    obs_b = 1.0 - float(gb_sse.sum()) / max(1e-12, float(gb_sst.sum()))
    obs_d = obs_a - obs_b

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n_g, size=(n_boot, n_g))
    ra = 1.0 - ga_sse[idx].sum(axis=1) / np.maximum(1e-12, ga_sst[idx].sum(axis=1))
    rb = 1.0 - gb_sse[idx].sum(axis=1) / np.maximum(1e-12, gb_sst[idx].sum(axis=1))
    diffs = ra - rb
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    p = min(1.0, 2.0 * min(float(np.mean(diffs <= 0.0)), float(np.mean(diffs >= 0.0))))
    return {
        "n_groups": int(n_g),
        "r2_a": round(obs_a, 5),
        "r2_b": round(obs_b, 5),
        "delta_r2_frob": round(obs_d, 5),
        "r2_boot_ci95": [round(float(lo), 5), round(float(hi), 5)],
        "r2_boot_p": round(max(p, 1.0 / n_boot), 5),
        "r2_excludes_zero": bool(lo > 0.0 or hi < 0.0),
        "positive_and_excludes_zero": bool(obs_d > 0.0 and lo > 0.0),
    }


def run_cross_blind_suite(name, role_label, depths, teacher_keys, blind_keys, X_by_d_k, Y_by_d_bk, folds, grps, g_ids, n_groups, fixed_ref_teacher, caveat=None):
    assert len(blind_keys) == 2, f"Expected exactly 2 blind targets, got {blind_keys}"
    b0, b1 = blind_keys[0], blind_keys[1]
    other_blind = {b0: b1, b1: b0}
    K = len(teacher_keys)
    modes = ("procrustes", "procrustes_per_axis_scale", "ridge")

    Z_al = {d: {} for d in depths}
    for d in depths:
        for tf in (0, 1):
            tr, te = folds != tf, folds == tf
            Z_al[d][tf] = wc.fit_gpa_rotations_train_only(
                [X_by_d_k[d][k][tr] for k in teacher_keys],
                [X_by_d_k[d][k][te] for k in teacher_keys],
                n_iters=10,
            )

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

    variants = ("equal_gpa", "cross_blind_per_depth", "cross_blind_global", "same_blind_per_depth", "same_blind_global")
    suite_out = {
        "name": name,
        "role": role_label,
        "caveat": caveat,
        "n_groups": int(n_groups),
        "depths": list(depths),
        "teacher_keys": list(teacher_keys),
        "blind_keys": list(blind_keys),
        "cross_blind_directions": {f"{other_blind[bk]}_to_{bk}": {"fit_source": other_blind[bk], "eval_target": bk} for bk in blind_keys},
        "global_weights_by_source_blind_fold": {
            bk: {f"fold{tf}": {k: round(float(w_global[bk][tf][i]), 4) for i, k in enumerate(teacher_keys)} for tf in (0, 1)}
            for bk in blind_keys
        },
        "by_depth": {},
    }

    primary_dir_pass = {f"{other_blind[bk]}_to_{bk}": [] for bk in blind_keys}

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
            best_t_avg = max(teacher_keys, key=lambda k: mean_r2[k])

            # Per-direction exact tests (each blind family's OWN held-out best single teacher!)
            by_direction = {}
            for bi, bk in enumerate(blind_keys):
                dir_key = f"{other_blind[bk]}_to_{bk}"
                bt_bk = max(teacher_keys, key=lambda k: raw_m[m][k][bk]["r2_frob"])
                c_vs_best = single_blind_group_boot_diff(raw_m[m]["cross_blind_per_depth"][bk], raw_m[m][bt_bk][bk], seed=5000 + 100 * bi + d)
                c_vs_same = single_blind_group_boot_diff(raw_m[m]["cross_blind_per_depth"][bk], raw_m[m]["same_blind_per_depth"][bk], seed=5500 + 100 * bi + d)
                c_vs_eq = single_blind_group_boot_diff(raw_m[m]["cross_blind_per_depth"][bk], raw_m[m]["equal_gpa"][bk], seed=6000 + 100 * bi + d)
                cg_vs_best = single_blind_group_boot_diff(raw_m[m]["cross_blind_global"][bk], raw_m[m][bt_bk][bk], seed=6500 + 100 * bi + d)
                by_direction[dir_key] = {
                    "target_best_single_teacher": bt_bk,
                    "r2_by_candidate": {cand: raw_m[m][cand][bk]["r2_frob"] for cand in list(teacher_keys) + list(variants)},
                    "primary_cross_blind_per_depth_minus_best_single": c_vs_best,
                    "secondary_cross_blind_per_depth_minus_same_blind": c_vs_same,
                    "secondary_cross_blind_per_depth_minus_equal_gpa": c_vs_eq,
                    "secondary_cross_blind_global_minus_best_single": cg_vs_best,
                }
                if m == "ridge":
                    primary_dir_pass[dir_key].append(bool(c_vs_best["positive_and_excludes_zero"]))

            # Pooled 2-blind contrasts as secondary summary
            pooled = {
                f"cross_blind_per_depth_minus_best_single_{best_t_avg}": ul.paired_group_boot_diff(raw_m[m]["cross_blind_per_depth"], raw_m[m][best_t_avg], seed=2026 + d),
                "cross_blind_per_depth_minus_same_blind": ul.paired_group_boot_diff(raw_m[m]["cross_blind_per_depth"], raw_m[m]["same_blind_per_depth"], seed=2426 + d),
                "cross_blind_per_depth_minus_equal_gpa": ul.paired_group_boot_diff(raw_m[m]["cross_blind_per_depth"], raw_m[m]["equal_gpa"], seed=2226 + d),
                f"equal_gpa_minus_best_single_{best_t_avg}": ul.paired_group_boot_diff(raw_m[m]["equal_gpa"], raw_m[m][best_t_avg], seed=2526 + d),
            }
            depth_out["by_map"][m] = {
                "mean_r2_frob": mean_r2,
                "best_single_teacher_mean": best_t_avg,
                "by_direction": by_direction,
                "pooled_2blind_contrasts": pooled,
            }
        suite_out["by_depth"][f"d{d}"] = depth_out
        rd = depth_out["by_map"]["ridge"]["by_direction"]
        d1k, d2k = list(rd.keys())
        print(
            f"  [XBLIND:{name} d={d:2d}% RIDGE] {d1k}: {rd[d1k]['primary_cross_blind_per_depth_minus_best_single']['delta_r2_frob']:+.5f}"
            f"({rd[d1k]['primary_cross_blind_per_depth_minus_best_single']['positive_and_excludes_zero']}) | "
            f"{d2k}: {rd[d2k]['primary_cross_blind_per_depth_minus_best_single']['delta_r2_frob']:+.5f}"
            f"({rd[d2k]['primary_cross_blind_per_depth_minus_best_single']['positive_and_excludes_zero']})",
            flush=True,
        )

    both_pass = all(all(v) for v in primary_dir_pass.values())
    suite_out["locked_decision_verdict"] = {
        "primary_endpoint": "ridge_per_depth_cross_blind_minus_target_best_single_teacher_10k_group_boot_ci95",
        "pass_by_direction_per_depth": primary_dir_pass,
        "all_depths_both_directions_pass": bool(both_pass),
        "verdict": "PASS" if both_pass else "FAIL_WEIGHTS_ARE_TARGET_SPECIFIC",
    }
    return suite_out


def load_raw_5fam_suite(raw_dir: Path, pfx: str, tr_rows_path: Path, ev_rows_path: Path, depths: tuple, tok, split_prefix_map=None):
    """Load 5 consensus teachers + 2 blind targets (`phi4_mini`, `olmo3_7b`) directly from raw MLX NPZs via
    fit-only PCA (`d=256`), guaranteeing identical alignment with `ev_rows_path`."""
    q_enc = lambda s: tok.encode(s, add_special_tokens=False)
    teachers_5 = ("gemma4_31b", "qwen38_27b", "inkling2_mini", "llama31_8b", "mistral7b")
    blinds_2 = ("phi4_mini", "olmo3_7b")
    all_keys = list(teachers_5) + list(blinds_2)
    raw = {k: np.load(raw_dir / f"{pfx}_{k}.npz") for k in all_keys}
    tr_rows = [json.loads(l) for l in open(tr_rows_path) if l.strip()]
    ev_rows = [json.loads(l) for l in open(ev_rows_path) if l.strip()]

    tr_pfx = split_prefix_map["tr"] if split_prefix_map else "tr"
    ev_pfx = split_prefix_map["ev"] if split_prefix_map else "ev"

    def keep_mask(rows, sp):
        ks = []
        for i, r in enumerate(rows):
            ns = len(r["segs"])
            ok_m = all(bool(raw[k][f"{sp}_ok"][i]) and int(raw[k][f"{sp}_cnt"][i]) == ns for k in all_keys)
            q_ids, q_pts = cl.boundary_token_indices(q_enc, r["segs"], allow_merge_tie=True)
            ks.append(ok_m and (4 <= len(q_ids) <= 512) and (len(q_pts) == ns))
        return np.array(ks, dtype=bool)

    tr_k = keep_mask(tr_rows, tr_pfx)
    ev_k = keep_mask(ev_rows, ev_pfx)
    ev_pt_groups = []
    for i, r in enumerate(ev_rows):
        if ev_k[i]:
            gid = str(r.get("group_id", r.get("id", f"p{i}")))
            ev_pt_groups.extend([gid] * len(r["segs"]))

    X_by_d, Y_by_d = {}, {}
    for dep in depths:
        X_by_d[dep], Y_by_d[dep] = {}, {}
        for k in all_keys:
            _, zev, _ = cl.pca_project(
                cl._slice_keep(raw[k][f"{tr_pfx}_pts_{dep}"], raw[k][f"{tr_pfx}_cnt"], raw[k][f"{tr_pfx}_ok"], tr_k),
                cl._slice_keep(raw[k][f"{ev_pfx}_pts_{dep}"], raw[k][f"{ev_pfx}_cnt"], raw[k][f"{ev_pfx}_ok"], ev_k),
                d_out=256,
            )
            if k in teachers_5:
                X_by_d[dep][k] = zev
            else:
                Y_by_d[dep][k] = zev
    return X_by_d, Y_by_d, ev_pt_groups


def main():
    t0 = time.time()
    import extract_world_myth_5fam_mlx as e264
    import plato_data as pd_mod

    report = {
        "status": "PREREGISTERED_CROSS_BLIND_STUDY",
        "prereg_timestamp": "2026-11-29T08:00-08:00",
        "prereg_amendment_timestamp": "2026-11-29T08:22-08:00",
        "locked_decision_rule": (
            "Primary endpoint: Ridge, per-depth simplex weights fitted on one blind family outer train fold "
            "and frozen, contrast cross_blind_per_depth minus target's held-out best_single_teacher (10k paired "
            "group-bootstrap 95% CI). A text set passes ONLY IF positive with CI excluding 0 at EVERY depth in "
            "BOTH directions (phi4_mini -> olmo3_7b and olmo3_7b -> phi4_mini). Fail means learned weights are "
            "target-specific. ONLY Part B (untouched confirmatory sets) may be called a replication."
        ),
        "part_a_same_data_robustness_check": {},
        "part_b_confirmatory_replication": {},
    }

    # --- PART A: Same-data robustness check (Prose Sec. 4.1, World Myth, Code) ---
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

    report["part_a_same_data_robustness_check"]["prose_sec4_1_30pct_C5"] = run_cross_blind_suite(
        "prose_sec4_1_30pct_C5", "same_data_robustness_check_not_replication", (30,), c5_keys, blinds,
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
    report["part_a_same_data_robustness_check"]["prose_sec4_1_30_50_C4"] = run_cross_blind_suite(
        "prose_sec4_1_30_50_C4", "same_data_robustness_check_not_replication", (30, 50), keys_50_t, blinds,
        {30: {k: Y30_ev[k] for k in keys_50_t}, 50: {k: Y50_ev[k] for k in keys_50_t}},
        {30: {bk: Y30_ev[bk] for bk in blinds}, 50: {bk: Y50_ev[bk] for bk in blinds}},
        folds_p, ev_pt_groups, g_ids_p, len(uniq_gp), fixed_ref_teacher="mistral7b",
    )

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
    report["part_a_same_data_robustness_check"]["world_myth_5fam_6depth"] = run_cross_blind_suite(
        "world_myth_5fam_6depth", "same_data_robustness_check_not_replication", depths_6, t5_5f, blinds_5f,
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
    report["part_a_same_data_robustness_check"]["code_5fam_6depth"] = run_cross_blind_suite(
        "code_5fam_6depth", "same_data_robustness_check_not_replication", depths_6, t5_5f, blinds_5f,
        {d: {k: m267[d][k] for k in t5_5f} for d in depths_6},
        {d: {bk: d267[f"{bk}_{d}_ev"].astype(np.float64) for bk in blinds_5f} for d in depths_6},
        folds_267, grps_267, g_ids_267, len(uniq_267), fixed_ref_teacher="llama31_8b",
    )

    # --- PART B: Confirmatory Replication Sets (untouched by any weighting analysis!) ---
    # B1: Formal Logic (Exp 266 — 295 passage groups across Carroll + Spinoza; all 7 raw NPZs cached)
    print("\n=== PART B CONFIRMATORY REPLICATION: Formal Logic (Exp 266) ===", flush=True)
    X_log, Y_log, grps_log = load_raw_5fam_suite(
        E266_DIR / "cache", "raw_logic_jung", E266_DIR / "data" / "logic_train.jsonl", E266_DIR / "data" / "logic_eval.jsonl",
        depths_6, tok_q,
    )
    folds_log, uniq_log, g_ids_log = ul.make_2fold_groups(grps_log)
    report["part_b_confirmatory_replication"]["formal_logic_5fam_6depth"] = run_cross_blind_suite(
        "formal_logic_5fam_6depth", "confirmatory_replication", depths_6, t5_5f, blinds_5f,
        X_log, Y_log, folds_log, grps_log, g_ids_log, len(uniq_log), fixed_ref_teacher="mistral7b",
    )

    # B2 & B3: English Bible & Hebrew Torah (Exp 265 — requires raw_torah_bible_*.npz restored by extract_torah_bible_5fam_mlx.py)
    exp265_cache = E265_DIR / "cache"
    if (exp265_cache / "raw_torah_bible_mistral7b.npz").exists():
        print("\n=== PART B CONFIRMATORY REPLICATION: English Bible (Exp 265) ===", flush=True)
        X_en, Y_en, grps_en = load_raw_5fam_suite(
            exp265_cache, "raw_torah_bible", E265_DIR / "data" / "bible_en_train.jsonl", E265_DIR / "data" / "bible_en_eval.jsonl",
            depths_6, tok_q, split_prefix_map={"tr": "en_tr", "ev": "en_ev"},
        )
        folds_en, uniq_en, g_ids_en = ul.make_2fold_groups(grps_en)
        report["part_b_confirmatory_replication"]["english_bible_5fam_6depth"] = run_cross_blind_suite(
            "english_bible_5fam_6depth", "confirmatory_replication", depths_6, t5_5f, blinds_5f,
            X_en, Y_en, folds_en, grps_en, g_ids_en, len(uniq_en), fixed_ref_teacher="mistral7b",
        )

        print("\n=== PART B CONFIRMATORY REPLICATION: Hebrew Torah (Exp 265) ===", flush=True)
        X_he, Y_he, grps_he = load_raw_5fam_suite(
            exp265_cache, "raw_torah_bible", E265_DIR / "data" / "torah_he_train.jsonl", E265_DIR / "data" / "torah_he_eval.jsonl",
            depths_6, tok_q, split_prefix_map={"tr": "he_tr", "ev": "he_ev"},
        )
        folds_he, uniq_he, g_ids_he = ul.make_2fold_groups(grps_he)
        report["part_b_confirmatory_replication"]["hebrew_torah_5fam_6depth"] = run_cross_blind_suite(
            "hebrew_torah_5fam_6depth", "confirmatory_replication", depths_6, t5_5f, blinds_5f,
            X_he, Y_he, folds_he, grps_he, g_ids_he, len(uniq_he), fixed_ref_teacher="mistral7b",
            caveat="All 129 non-overlapping 5-verse eval passage groups come from 1 unseen book (Deuteronomy).",
        )
    else:
        raise FileNotFoundError(
            f"Missing {exp265_cache / 'raw_torah_bible_*.npz'}. Re-run committed extract_torah_bible_5fam_mlx.py "
            "behind Tier 1 BEFORE executing Part B confirmatory replication so all 3 confirmatory sets run together!"
        )

    report["elapsed_sec"] = round(time.time() - t0, 1)
    out_p = JPL_V4 / "prereg_cross_blind_weighted_consensus_report.json"
    out_p.write_text(json.dumps(report, indent=2))
    print(f"\n[DONE] Saved {out_p} in {report['elapsed_sec']}s", flush=True)


if __name__ == "__main__":
    main()
