r"""Exploratory Item 65 — Leave-One-Out Consensus R^2 Predicting Each Teacher's Top-256 (CPU Only, Cached World Myth States, No Training).

STATUS: EXPLORATORY_UNREGISTERED (Referee Note Item 65; CPU only, cached states, zero training, no claim changes before HARD STOP review).

Protocol (Referee Note Item 65):
  - Dataset & setup: World Myth Spec 7d subset (`600` train -> `380` eval passages, `k = 256` train-fitted PCA,
    exact Spec 7d 2-fold group-aware train-CV Ridge grid `[0.1, 1, 10, 100, 1000, 10000]`), depths `15, 30, 50, 70, 85, 90%`,
    with `inkling2_mini` at loop-exit rule visits (`v5 / v17 / v29 / v41 / v47 / v47`, matching Spec 7d / Item 52c).
  - Primary measure: For each of the 5 teachers `t in (gemma4_31b, qwen38_27b, inkling2_mini, llama31_8b, mistral7b)`
    and each depth `d`, build the leave-one-out GPA consensus of the OTHER FOUR teachers (equal-weight GPA fitted
    strictly on the 600 train passages, applied to the 380 eval passages), fit Ridge on train predicting `Z_tr[t]`,
    and report held-out Frobenius `R^2` on the 380 eval passages with a 10,000-draw passage-bootstrap 95% CI.
  - Secondary sensitivity columns:
      (1) Leave-one-out agreement-weighted consensus of the other four teachers (train-only agreement weights);
      (2) Full 5-teacher GPA consensus (self-included reference only, clearly labelled).
  - Paired contrasts: `gemma4_31b` minus every other teacher (and specifically minus the next-lowest teacher) at each
    depth, with 10,000-draw paired passage-bootstrap 95% CIs.
  - Side-by-side census table: attaches each teacher's ARN `far_vs_near` census accuracy (Condition 1 raw, all items
    and clean) from `--census-report` (`exploratory_arn_skill_census_report.json`) when present.
  - Pre-stated question (Item 65): Is `gemma4_31b` the least-reproduced teacher at `50-90%`?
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
SYS_ROOT = Path(os.environ.get("SYSTEMONE_ROOT", str(SCRIPT_DIR.parents[4].parent)))
E258_DIR = SYS_ROOT / "exp258_code_lattice"
E264_DIR = SYS_ROOT / "exp264_world_myth_jung"
SPEC7D_CACHE_DIR = SYS_ROOT / "exp_spec7d_inkling48_cache"

for p in (str(E258_DIR), str(E264_DIR), str(SCRIPT_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

import extract_and_align_code_lattice as cl  # noqa: E402
import run_exploratory_spec7d_inkling_48visit_depth_map_mlx_cpu as s7d  # noqa: E402
import run_exploratory_spec7d_rule_visit_sensitivity_cpu as s7s  # noqa: E402

TEACHERS_5 = ("gemma4_31b", "qwen38_27b", "inkling2_mini", "llama31_8b", "mistral7b")
ALL_DEPTHS = (15, 30, 50, 70, 85, 90)
PRIMARY_DEPTHS = (50, 70, 85, 90)
RULE_VISITS = {15: 5, 30: 17, 50: 29, 70: 41, 85: 47, 90: 47}
K_DIM = 256


def _boot_r2_single(g_sse: np.ndarray, g_sst: np.ndarray, seed: int, n_boot: int = 10000) -> dict:
    """10,000-draw passage-bootstrap 95% CI on a single Frobenius R^2."""
    n_g = len(g_sse)
    obs = 1.0 - float(g_sse.sum()) / max(1e-12, float(g_sst.sum()))
    rng = np.random.default_rng(seed)
    vals = np.empty(n_boot, dtype=np.float64)
    chunk = 1000
    for st in range(0, n_boot, chunk):
        m = min(chunk, n_boot - st)
        idx = rng.integers(0, n_g, size=(m, n_g))
        W = np.zeros((m, n_g), dtype=np.float64)
        np.add.at(W, (np.arange(m)[:, None], idx), 1.0)
        vals[st : st + m] = 1.0 - (W @ g_sse) / np.maximum(1e-12, W @ g_sst)
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return {
        "r2_frob": round(float(obs), 5),
        "ci95": [round(float(lo), 5), round(float(hi), 5)],
    }


def _train_agreement_weights_subset(Z_tr_by_t: dict, members: list, tr_folds: np.ndarray) -> dict:
    """Train-only agreement weights among a 4-teacher leave-one-out subset."""
    scores = {}
    for t in members:
        r2s = []
        Xt = Z_tr_by_t[t]
        for o in members:
            if o == t:
                continue
            Yo = Z_tr_by_t[o]
            best_r = -1e9
            for a in (10.0, 100.0, 1000.0):
                oof = np.empty_like(Yo, dtype=np.float64)
                for fv in (0, 1):
                    mt, mv = tr_folds != fv, tr_folds == fv
                    mx = Xt[mt].mean(0, keepdims=True)
                    my = Yo[mt].mean(0, keepdims=True)
                    Xc, Yc = Xt[mt] - mx, Yo[mt] - my
                    W = np.linalg.solve(Xc.T @ Xc + float(a) * np.eye(Xc.shape[1]), Xc.T @ Yc)
                    oof[mv] = (Xt[mv] - mx) @ W + my
                yc = Yo - Yo.mean(0, keepdims=True)
                r2 = 1.0 - float(np.sum((Yo - oof) ** 2)) / max(1e-12, float(np.sum(yc ** 2)))
                if r2 > best_r:
                    best_r = r2
            r2s.append(max(1e-6, best_r))
        scores[t] = float(np.mean(r2s))
    tot = sum(scores.values())
    return {t: scores[t] / tot for t in members}


def _load_census_far_vs_near(census_json: Path, item54_json: Path) -> dict:
    """Attach each teacher's ARN far_vs_near accuracy (Condition 1 raw) from committed Part B / Item 54 JSON if available."""
    out = {t: {"source": None, "cond1_raw_far_vs_near_all": None, "cond1_raw_far_vs_near_clean": None, "ci95_all": None, "ci95_clean": None} for t in TEACHERS_5}
    if item54_json and item54_json.exists():
        d54 = json.loads(item54_json.read_text(encoding="utf-8"))
        mc = d54.get("census_models") or d54.get("by_model_condition") or {}
        for t in TEACHERS_5:
            mrec = mc.get(t, {})
            rec = mrec.get("cond1_zero_shot_raw") or mrec.get("cond1_raw")
            if isinstance(rec, dict):
                p_all = (rec.get("all_excl_3ex") or rec.get("all_items") or {}).get("by_partition", {}).get("far_vs_near")
                p_cln = (rec.get("clean_excl_3ex") or rec.get("clean_subset") or {}).get("by_partition", {}).get("far_vs_near")
                if isinstance(p_all, dict):
                    out[t]["source"] = str(item54_json.name)
                    out[t]["cond1_raw_far_vs_near_all"] = p_all.get("acc")
                    out[t]["ci95_all"] = p_all.get("acc_ci95") or p_all.get("ci95")
                if isinstance(p_cln, dict):
                    out[t]["source"] = str(item54_json.name)
                    out[t]["cond1_raw_far_vs_near_clean"] = p_cln.get("acc")
                    out[t]["ci95_clean"] = p_cln.get("acc_ci95") or p_cln.get("ci95")
    if census_json and census_json.exists():
        dc = json.loads(census_json.read_text(encoding="utf-8"))
        by_m = dc.get("by_model") or dc.get("models") or {}
        for t in TEACHERS_5:
            if out[t]["cond1_raw_far_vs_near_all"] is not None:
                continue
            mrec = by_m.get(t, {})
            c1 = mrec.get("cond1_zero_shot_raw") or mrec.get("cond1_raw") or (mrec.get("conditions") or {}).get("cond1_zero_shot_raw") or {}
            fn = (c1.get("by_category") or c1.get("by_partition") or {}).get("far_vs_near")
            if isinstance(fn, dict):
                out[t]["source"] = str(census_json.name)
                out[t]["cond1_raw_far_vs_near_all"] = fn.get("acc") if "acc" in fn else fn.get("accuracy")
                out[t]["ci95_all"] = fn.get("acc_ci95") or fn.get("ci95")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--census-report", type=Path, default=JPL_V4 / "exploratory_arn_skill_census_report.json")
    ap.add_argument("--item54-report", type=Path, default=JPL_V4 / "exploratory_item54_arn_census_diagnostics_report.json")
    ap.add_argument("--out-json", type=Path, default=JPL_V4 / "exploratory_item65_loo_consensus_r2_report.json")
    args = ap.parse_args()

    t0 = time.time()
    tr_rows, ev_rows, chosen_tr, ev_aligned, _meta = s7d.build_subset_manifest()
    ink_d = np.load(SPEC7D_CACHE_DIR / "inkling2_mini_48visits_wm600_ev380.npz")
    assert np.array_equal(ink_d["chosen_tr"], np.array(chosen_tr, dtype=np.int32))
    assert np.array_equal(ink_d["ev_aligned"], np.array(ev_aligned, dtype=np.int32))
    tr_ok_sub = ink_d["tr_ok"].astype(bool)
    ev_ok_sub = ink_d["ev_ok"].astype(bool)

    tr_keep_full = np.zeros(len(tr_rows), dtype=bool)
    for ii, ridx in enumerate(chosen_tr):
        if tr_ok_sub[ii]:
            tr_keep_full[ridx] = True
    ev_keep_full = np.zeros(len(ev_rows), dtype=bool)
    for ii, ridx in enumerate(ev_aligned):
        if ev_ok_sub[ii]:
            ev_keep_full[ridx] = True

    tr_grps = [str(tr_rows[i]["id"]) for i in range(len(tr_rows)) if tr_keep_full[i] for _ in range(len(tr_rows[i]["segs"]))]
    ev_grps = [str(ev_rows[i]["id"]) for i in range(len(ev_rows)) if ev_keep_full[i] for _ in range(len(ev_rows[i]["segs"]))]
    uniq_tr = sorted(set(tr_grps))
    rng_f = np.random.default_rng(2588)
    perm = rng_f.permutation(len(uniq_tr))
    g2fold = {uniq_tr[idx]: int(pos % 2) for pos, idx in enumerate(perm)}
    tr_folds = np.array([g2fold[g] for g in tr_grps], dtype=np.int32)

    uniq_ev = sorted(set(ev_grps))
    ev_g2i = {g: i for i, g in enumerate(uniq_ev)}
    ev_gids = np.array([ev_g2i[g] for g in ev_grps], dtype=np.int32)
    n_ev_groups = len(uniq_ev)

    ink_tr_48 = ink_d["tr_48"]
    ink_ev_48 = ink_d["ev_48"]
    assert ink_tr_48.shape[1] == len(tr_grps) and ink_ev_48.shape[1] == len(ev_grps)

    Z_ink_tr, Z_ink_ev, var_ink = {}, {}, {}
    for v in sorted(set(RULE_VISITS.values())):
        ztr, zev, ve = cl.pca_project(ink_tr_48[v].astype(np.float64), ink_ev_48[v].astype(np.float64), d_out=K_DIM)
        Z_ink_tr[v], Z_ink_ev[v], var_ink[v] = ztr, zev, round(float(ve), 5)

    raw_other = {m: np.load(E264_DIR / "cache" / f"raw_world_myth_{m}.npz") for m in TEACHERS_5 if m != "inkling2_mini"}
    census_fn = _load_census_far_vs_near(args.census_report, args.item54_report)

    print(
        f"[ITEM65] World Myth Spec 7d subset: {len(uniq_tr)} train ({len(tr_grps)} pts) -> {n_ev_groups} eval ({len(ev_grps)} pts), k={K_DIM}",
        flush=True,
    )

    by_depth = {}
    gemma_primary_checks = {}

    for dep in ALL_DEPTHS:
        td = time.time()
        v_ink = RULE_VISITS[dep]
        Z_tr = {"inkling2_mini": Z_ink_tr[v_ink]}
        Z_ev = {"inkling2_mini": Z_ink_ev[v_ink]}
        var256 = {"inkling2_mini": var_ink[v_ink]}
        for m in TEACHERS_5:
            if m == "inkling2_mini":
                continue
            Xtr = cl._slice_keep(raw_other[m][f"tr_pts_{dep}"], raw_other[m]["tr_cnt"], raw_other[m]["tr_ok"], tr_keep_full)
            Xev = cl._slice_keep(raw_other[m][f"ev_pts_{dep}"], raw_other[m]["ev_cnt"], raw_other[m]["ev_ok"], ev_keep_full)
            ztr, zev, ve = cl.pca_project(Xtr, Xev, d_out=K_DIM)
            Z_tr[m], Z_ev[m], var256[m] = ztr, zev, round(float(ve), 5)

        # Secondary reference: full 5-teacher GPA (self-included, clearly labelled)
        full5_tr, full5_ev = cl.gpa_consensus([Z_tr[t] for t in TEACHERS_5], [Z_ev[t] for t in TEACHERS_5], n_iters=10)

        loo_eq_fits = {}
        loo_ag_fits = {}
        full5_fits = {}
        loo_ag_weights = {}

        for t in TEACHERS_5:
            others = [o for o in TEACHERS_5 if o != t]
            # Primary: equal-weight 4-teacher LOO GPA consensus
            loo_tr, loo_ev = cl.gpa_consensus([Z_tr[o] for o in others], [Z_ev[o] for o in others], n_iters=10)
            loo_eq_fits[t] = s7s._fit_ridge_train_eval(loo_tr, Z_tr[t], loo_ev, Z_ev[t], tr_folds, ev_gids, n_ev_groups)

            # Secondary 1: agreement-weighted 4-teacher LOO GPA consensus
            w_sub = _train_agreement_weights_subset(Z_tr, others, tr_folds)
            loo_ag_weights[t] = {k: round(float(v), 5) for k, v in w_sub.items()}
            lag_tr, lag_ev = s7s._weighted_gpa_consensus([Z_tr[o] for o in others], [Z_ev[o] for o in others], [w_sub[o] for o in others], n_iters=10)
            loo_ag_fits[t] = s7s._fit_ridge_train_eval(lag_tr, Z_tr[t], lag_ev, Z_ev[t], tr_folds, ev_gids, n_ev_groups)

            # Secondary 2: self-included 5-teacher GPA reference
            full5_fits[t] = s7s._fit_ridge_train_eval(full5_tr, Z_tr[t], full5_ev, Z_ev[t], tr_folds, ev_gids, n_ev_groups)

        # Rank 1 = highest R^2, 5 = lowest (least reproduced)
        order_desc = sorted(TEACHERS_5, key=lambda x: loo_eq_fits[x]["r2_frob"], reverse=True)
        rank_map = {t: i + 1 for i, t in enumerate(order_desc)}
        least_teacher = order_desc[-1]
        other_teachers_asc = sorted([o for o in TEACHERS_5 if o != "gemma4_31b"], key=lambda x: loo_eq_fits[x]["r2_frob"])
        closest_other_to_bottom = other_teachers_asc[0]

        gemma_vs_others = {}
        for o in TEACHERS_5:
            if o == "gemma4_31b":
                continue
            gemma_vs_others[o] = s7s._boot_r2_diff(
                [loo_eq_fits["gemma4_31b"]["g_sse"]],
                [loo_eq_fits["gemma4_31b"]["g_sst"]],
                [loo_eq_fits[o]["g_sse"]],
                [loo_eq_fits[o]["g_sst"]],
                s7s._det_seed(f"item65|{dep}|gemma_minus_{o}"),
            )

        teachers_pub = {}
        for t in TEACHERS_5:
            b_eq = _boot_r2_single(loo_eq_fits[t]["g_sse"], loo_eq_fits[t]["g_sst"], s7s._det_seed(f"item65|{dep}|eq|{t}"))
            b_ag = _boot_r2_single(loo_ag_fits[t]["g_sse"], loo_ag_fits[t]["g_sst"], s7s._det_seed(f"item65|{dep}|ag|{t}"))
            b_f5 = _boot_r2_single(full5_fits[t]["g_sse"], full5_fits[t]["g_sst"], s7s._det_seed(f"item65|{dep}|f5|{t}"))
            teachers_pub[t] = {
                "rank_1highest_5lowest_primary": int(rank_map[t]),
                "target_train_var256": var256[t],
                "loo_equal_gpa_primary": {
                    "r2_frob": b_eq["r2_frob"],
                    "ci95": b_eq["ci95"],
                    "ridge_alpha": loo_eq_fits[t]["alpha"],
                    "train_cv_r2": loo_eq_fits[t]["train_cv_r2"],
                },
                "loo_agreement_weighted_secondary": {
                    "r2_frob": b_ag["r2_frob"],
                    "ci95": b_ag["ci95"],
                    "ridge_alpha": loo_ag_fits[t]["alpha"],
                    "train_cv_r2": loo_ag_fits[t]["train_cv_r2"],
                    "other4_weights": loo_ag_weights[t],
                },
                "full_5teacher_gpa_self_included_ref": {
                    "r2_frob": b_f5["r2_frob"],
                    "ci95": b_f5["ci95"],
                    "ridge_alpha": full5_fits[t]["alpha"],
                },
                "census_far_vs_near": census_fn[t],
            }

        g_vs_lowest_other = gemma_vs_others[closest_other_to_bottom]
        gemma_strictly_lowest_ci = bool(g_vs_lowest_other["ci95"][1] < 0.0)
        gemma_lowest_point = bool(least_teacher == "gemma4_31b")
        if dep in PRIMARY_DEPTHS:
            gemma_primary_checks[f"{dep}pct"] = {
                "gemma_r2": teachers_pub["gemma4_31b"]["loo_equal_gpa_primary"]["r2_frob"],
                "gemma_rank": int(rank_map["gemma4_31b"]),
                "least_reproduced_teacher": least_teacher,
                "lowest_other_teacher": closest_other_to_bottom,
                "lowest_other_r2": teachers_pub[closest_other_to_bottom]["loo_equal_gpa_primary"]["r2_frob"],
                "gemma_minus_lowest_other": g_vs_lowest_other,
                "gemma_is_least_point": gemma_lowest_point,
                "gemma_below_all_others_ci95": gemma_strictly_lowest_ci,
            }

        by_depth[f"{dep}pct"] = {
            "depth_pct": int(dep),
            "inkling_rule_visit": int(v_ink),
            "rank_desc_primary": order_desc,
            "least_reproduced_primary": least_teacher,
            "gemma_minus_other_primary": gemma_vs_others,
            "by_teacher": teachers_pub,
            "elapsed_sec": round(time.time() - td, 2),
        }

        row_str = " | ".join(f"{t}:{teachers_pub[t]['loo_equal_gpa_primary']['r2_frob']:.4f}(#{rank_map[t]})" for t in TEACHERS_5)
        print(f"  [d={dep:2d}% v_ink={v_ink:2d}] {row_str} | least={least_teacher} ({time.time()-td:.1f}s)", flush=True)

    all_point = all(gemma_primary_checks[f"{d}pct"]["gemma_is_least_point"] for d in PRIMARY_DEPTHS)
    all_ci = all(gemma_primary_checks[f"{d}pct"]["gemma_below_all_others_ci95"] for d in PRIMARY_DEPTHS)
    n_point = sum(1 for d in PRIMARY_DEPTHS if gemma_primary_checks[f"{d}pct"]["gemma_is_least_point"])
    n_ci = sum(1 for d in PRIMARY_DEPTHS if gemma_primary_checks[f"{d}pct"]["gemma_below_all_others_ci95"])

    # Side-by-side summary table (teachers x depths + census far_vs_near)
    summary_table = {}
    for t in TEACHERS_5:
        summary_table[t] = {
            "census_far_vs_near_all": census_fn[t]["cond1_raw_far_vs_near_all"],
            "census_far_vs_near_clean": census_fn[t]["cond1_raw_far_vs_near_clean"],
            "loo_r2_by_depth": {f"{d}pct": by_depth[f"{d}pct"]["by_teacher"][t]["loo_equal_gpa_primary"]["r2_frob"] for d in ALL_DEPTHS},
            "loo_rank_by_depth": {f"{d}pct": by_depth[f"{d}pct"]["by_teacher"][t]["rank_1highest_5lowest_primary"] for d in ALL_DEPTHS},
            "mean_loo_r2_50_90": round(float(np.mean([by_depth[f"{d}pct"]["by_teacher"][t]["loo_equal_gpa_primary"]["r2_frob"] for d in PRIMARY_DEPTHS])), 5),
        }

    report = {
        "status": "COMPLETE",
        "exploratory_only": True,
        "item": "Item 65 (Referee Note — LOO consensus R^2 predicting each teacher's top-256 on held-out World Myth passages, Inkling at rule visits)",
        "dataset": "world_myth_spec7d_600tr_380ev",
        "n_train_passages": len(uniq_tr),
        "n_train_points": len(tr_grps),
        "n_eval_passages": n_ev_groups,
        "n_eval_points": len(ev_grps),
        "k_dim": K_DIM,
        "inkling_rule_visits": {f"{d}pct": int(RULE_VISITS[d]) for d in ALL_DEPTHS},
        "prestated_question": {
            "question": "Is gemma4_31b the least-reproduced teacher by the leave-one-out consensus (other four teachers) at 50-90%?",
            "primary_depths": [f"{d}pct" for d in PRIMARY_DEPTHS],
            "gemma_least_point_count_of_4": int(n_point),
            "gemma_least_point_all_50_90": bool(all_point),
            "gemma_below_all_others_ci95_count_of_4": int(n_ci),
            "gemma_below_all_others_ci95_all_50_90": bool(all_ci),
            "by_primary_depth": gemma_primary_checks,
        },
        "summary_side_by_side_with_census": summary_table,
        "by_depth": by_depth,
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "elapsed_sec": round(time.time() - t0, 2),
    }

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(
        f"[ITEM65 DONE] Saved {args.out_json} in {report['elapsed_sec']}s | "
        f"gemma least (50-90%): point={n_point}/4 ({all_point}), CI_excl0={n_ci}/4 ({all_ci})",
        flush=True,
    )


if __name__ == "__main__":
    main()
