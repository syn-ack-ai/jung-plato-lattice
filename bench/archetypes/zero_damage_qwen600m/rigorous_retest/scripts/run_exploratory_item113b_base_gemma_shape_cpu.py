#!/usr/bin/env python3
"""
Exploratory Item 113b — Pre-Trained vs Post-Trained Shape: Rerun Item 65 (LOO Consensus R^2) & Item 52c (UPGMA Branch Support)
with Base `google/gemma-4-31B` in Place of `google/gemma-4-31B-it` on World Myth 600/380 (CPU Only).

STATUS: EXPLORATORY_UNREGISTERED (Referee Note Part B Item 113b; pre-registered BEFORE running;
CPU analysis only, zero training, zero paper edits, Item 99 dynamic findings hygiene).

Pre-stated question (Item 113b):
  - When base `google/gemma-4-31B` replaces `google/gemma-4-31B-it` on World Myth ladder passages
    (exact same 600 train / 380 eval subset & Inkling loop-exit rule visits `v5/v17/v29/v41/v47/v47`):
      (1) Item 65 rerun: Is base `gemma-4-31B` still the least-reproduced teacher at 50-90% depth?
      (2) Item 52c rerun: Is base `gemma-4-31B` still last to join in >= 95% of 1,000 UPGMA eval-passage resamples
          at each of 50%, 70%, 85%, and 90%?
  - Optional BF16-vs-MLX parity reference: if `--it-bf16-npz` is also supplied, runs the identical check with BF16 `-it`
    and reports direct `gemma4_31b_base` vs `gemma4_31b_it` Ridge R^2 & UPGMA join comparison!
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
from scipy.cluster.hierarchy import cophenet, linkage
from scipy.spatial.distance import squareform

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
import run_exploratory_item52c_wm_upgma_branch_support_cpu as i52c  # noqa: E402
import run_exploratory_item65_loo_consensus_r2_cpu as i65  # noqa: E402
import run_exploratory_spec7d_inkling_48visit_depth_map_mlx_cpu as s7d  # noqa: E402

TEACHERS_5 = ("gemma4_31b", "qwen38_27b", "inkling2_mini", "llama31_8b", "mistral7b")
ALL_7 = ("gemma4_31b", "qwen38_27b", "inkling2_mini", "llama31_8b", "mistral7b", "phi4_mini", "olmo3_7b")
ALL_DEPTHS = (15, 30, 50, 70, 85, 90)
PRIMARY_DEPTHS = (50, 70, 85, 90)
RULE_VISITS = {15: 5, 30: 17, 50: 29, 70: 41, 85: 47, 90: 47}
K_DIM = 256


def _extract_upgma_last_to_join(dist_mat: np.ndarray, names: tuple) -> tuple:
    """Return (last_to_join_singleton_name_or_None, root_clade_sizes, root_join_dist)."""
    Z = linkage(squareform(dist_mat, checks=False), method="average")
    n = len(names)
    members = {i: frozenset([names[i]]) for i in range(n)}
    for k in range(len(Z)):
        c1, c2 = int(Z[k, 0]), int(Z[k, 1])
        members[n + k] = members[c1] | members[c2]
    last_c1, last_c2 = int(Z[-1, 0]), int(Z[-1, 1])
    s1, s2 = members[last_c1], members[last_c2]
    singleton = None
    if len(s1) == 1:
        singleton = next(iter(s1))
    elif len(s2) == 1:
        singleton = next(iter(s2))
    return singleton, sorted([len(s1), len(s2)]), float(Z[-1, 2])


def _run_suite_with_gemma_variant(
    variant_label: str,
    gemma_npz,
    Z_ink_tr: dict,
    Z_ink_ev: dict,
    raw_other: dict,
    tr_keep_full: np.ndarray,
    ev_keep_full: np.ndarray,
    tr_folds: np.ndarray,
    ev_gids: np.ndarray,
    n_ev_groups: int,
    n_boot_52c: int = 1000,
) -> dict:
    item65_by_d = {}
    item52c_by_d = {}
    least_repro_50_90 = {}
    last_to_join_50_90 = {}

    for dep in ALL_DEPTHS:
        v_ink = RULE_VISITS[dep]
        Z_tr = {"inkling2_mini": Z_ink_tr[v_ink]}
        Z_ev = {"inkling2_mini": Z_ink_ev[v_ink]}

        # Load gemma variant from extracted wm600/ev380 NPZ (already sliced to the exact 600/380 passages!)
        Xg_tr = gemma_npz[f"tr_pts_{dep}"].astype(np.float64)
        Xg_ev = gemma_npz[f"ev_pts_{dep}"].astype(np.float64)
        zg_tr, zg_ev, _ = cl.pca_project(Xg_tr, Xg_ev, d_out=K_DIM)
        Z_tr["gemma4_31b"], Z_ev["gemma4_31b"] = zg_tr, zg_ev

        for m in ALL_7:
            if m in ("inkling2_mini", "gemma4_31b"):
                continue
            Xtr = cl._slice_keep(raw_other[m][f"tr_pts_{dep}"], raw_other[m]["tr_cnt"], raw_other[m]["tr_ok"], tr_keep_full)
            Xev = cl._slice_keep(raw_other[m][f"ev_pts_{dep}"], raw_other[m]["ev_cnt"], raw_other[m]["ev_ok"], ev_keep_full)
            Z_tr[m], Z_ev[m], _ = cl.pca_project(Xtr, Xev, d_out=K_DIM)

        # ---- Item 65 LOO Consensus R^2 (5 teachers) ----
        loo_fits = {}
        loo_summary = {}
        for t in TEACHERS_5:
            others = [o for o in TEACHERS_5 if o != t]
            c_tr, c_ev = cl.gpa_consensus([Z_tr[o] for o in others], [Z_ev[o] for o in others], n_iters=10)
            fit = i52c._fit_ridge_fixed_map(c_tr, Z_tr[t], c_ev, Z_ev[t], tr_folds, ev_gids, n_ev_groups)
            loo_fits[t] = fit
            boot = i65._boot_r2_single(fit["g_sse"], fit["g_sst_fixed_mean"], i52c._det_seed(f"113b|{variant_label}|65|{dep}|{t}"))
            loo_summary[t] = boot

        ranking = sorted(TEACHERS_5, key=lambda t: loo_summary[t]["r2_frob"])
        g_is_lowest = (ranking[0] == "gemma4_31b")
        next_low = ranking[1] if g_is_lowest else ranking[0]
        # Paired passage-bootstrap contrast: gemma - next_lowest
        fg, fn = loo_fits["gemma4_31b"], loo_fits[next_low]
        rng_p = np.random.default_rng(i52c._det_seed(f"113b|{variant_label}|65diff|{dep}"))
        idx_p = rng_p.integers(0, n_ev_groups, size=(10000, n_ev_groups))
        r2_g = 1.0 - fg["g_sse"][idx_p].sum(1) / np.maximum(1e-12, fg["g_sst_fixed_mean"][idx_p].sum(1))
        r2_n = 1.0 - fn["g_sse"][idx_p].sum(1) / np.maximum(1e-12, fn["g_sst_fixed_mean"][idx_p].sum(1))
        dd = r2_g - r2_n
        lo_d, hi_d = np.percentile(dd, [2.5, 97.5])

        item65_by_d[f"d{dep}"] = {
            "loo_equal_r2_by_teacher": loo_summary,
            "ranking_lowest_to_highest": ranking,
            "gemma_is_lowest": bool(g_is_lowest),
            "gemma_minus_next_lowest_or_lowest": {
                "comparator": next_low,
                "diff": round(float(loo_summary["gemma4_31b"]["r2_frob"] - loo_summary[next_low]["r2_frob"]), 5),
                "ci95": [round(float(lo_d), 5), round(float(hi_d), 5)],
                "strictly_below_zero": bool(hi_d < 0.0),
            },
        }
        if dep in PRIMARY_DEPTHS:
            least_repro_50_90[f"d{dep}"] = bool(g_is_lowest and hi_d < 0.0)

        # ---- Item 52c UPGMA Branch Support (7 models, 1,000 fixed-map eval-passage resamples) ----
        n7 = len(ALL_7)
        pair_sse = np.zeros((n7, n7, n_ev_groups), dtype=np.float64)
        pair_sst = np.zeros((n7, n7, n_ev_groups), dtype=np.float64)
        r2_full = np.ones((n7, n7), dtype=np.float64)
        for i in range(n7):
            for j in range(n7):
                if i == j:
                    continue
                fit = i52c._fit_ridge_fixed_map(Z_tr[ALL_7[i]], Z_tr[ALL_7[j]], Z_ev[ALL_7[i]], Z_ev[ALL_7[j]], tr_folds, ev_gids, n_ev_groups)
                pair_sse[i, j] = fit["g_sse"]
                pair_sst[i, j] = fit["g_sst_fixed_mean"]
                r2_full[i, j] = 1.0 - float(fit["g_sse"].sum()) / max(1e-12, float(fit["g_sst_fixed_mean"].sum()))

        dist_full = 1.0 - 0.5 * (r2_full + r2_full.T)
        np.fill_diagonal(dist_full, 0.0)
        dist_full = np.maximum(0.0, dist_full)
        full_last, full_sizes, full_h = _extract_upgma_last_to_join(dist_full, ALL_7)

        rng_u = np.random.default_rng(i52c._det_seed(f"113b|{variant_label}|52c|{dep}"))
        gemma_last_cnt = 0
        for _ in range(n_boot_52c):
            w = np.bincount(rng_u.integers(0, n_ev_groups, size=n_ev_groups), minlength=n_ev_groups).astype(np.float64)
            sse_b = np.tensordot(pair_sse, w, axes=([2], [0]))
            sst_b = np.tensordot(pair_sst, w, axes=([2], [0]))
            r2_b = np.ones((n7, n7), dtype=np.float64)
            off = ~np.eye(n7, dtype=bool)
            r2_b[off] = 1.0 - sse_b[off] / np.maximum(1e-12, sst_b[off])
            db = np.maximum(0.0, 1.0 - 0.5 * (r2_b + r2_b.T))
            np.fill_diagonal(db, 0.0)
            lt, _, _ = _extract_upgma_last_to_join(db, ALL_7)
            if lt == "gemma4_31b":
                gemma_last_cnt += 1

        share_last = gemma_last_cnt / float(n_boot_52c)
        item52c_by_d[f"d{dep}"] = {
            "full_data_last_to_join_singleton": full_last,
            "full_data_root_clade_sizes": full_sizes,
            "full_data_root_join_dist": round(full_h, 5),
            "gemma_last_to_join_support": round(share_last, 4),
            "passes_ge_095": bool(share_last >= 0.95),
            "mean_sym_r2_gemma_to_others": round(float(np.mean([0.5 * (r2_full[0, j] + r2_full[j, 0]) for j in range(1, n7)])), 5),
        }
        if dep in PRIMARY_DEPTHS:
            last_to_join_50_90[f"d{dep}"] = bool(share_last >= 0.95)
        print(
            f"  [113b:{variant_label:10s} d{dep:2d}] 65_LOO_gemma={loo_summary['gemma4_31b']['r2_frob']:.4f} "
            f"(lowest={g_is_lowest}, rank={ranking[0]}/{ranking[1]}) | "
            f"52c_last={full_last} support={share_last:.3f}",
            flush=True,
        )

    mean_g_50_90 = float(np.mean([item65_by_d[f"d{d}"]["loo_equal_r2_by_teacher"]["gemma4_31b"]["r2_frob"] for d in PRIMARY_DEPTHS]))
    return {
        "item65_rerun": item65_by_d,
        "item52c_rerun": item52c_by_d,
        "summary_50_90": {
            "gemma_mean_loo_r2_50_90": round(mean_g_50_90, 5),
            "still_least_reproduced_50_90_all4": all(least_repro_50_90.values()),
            "least_reproduced_by_depth": least_repro_50_90,
            "still_last_to_join_ge95_50_90_all4": all(last_to_join_50_90.values()),
            "last_to_join_ge95_by_depth": last_to_join_50_90,
        },
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-npz", type=Path, required=True, help="Extracted item113b_wm600_ev380_gemma4_31b_base.npz")
    ap.add_argument("--it-bf16-npz", type=Path, default=None, help="Optional BF16 -it NPZ for stack-matched comparison")
    ap.add_argument("--out-json", type=Path, default=JPL_V4 / "exploratory_item113b_base_gemma_shape_report.json")
    args = ap.parse_args()
    t0 = time.time()

    tr_rows, ev_rows, chosen_tr, ev_aligned, _meta = s7d.build_subset_manifest()
    ink_d = np.load(SPEC7D_CACHE_DIR / "inkling2_mini_48visits_wm600_ev380.npz")
    tr_ok_sub, ev_ok_sub = ink_d["tr_ok"].astype(bool), ink_d["ev_ok"].astype(bool)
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
    perm = np.random.default_rng(2588).permutation(len(uniq_tr))
    g2fold = {uniq_tr[idx]: int(pos % 2) for pos, idx in enumerate(perm)}
    tr_folds = np.array([g2fold[g] for g in tr_grps], dtype=np.int32)
    uniq_ev = sorted(set(ev_grps))
    ev_g2i = {g: i for i, g in enumerate(uniq_ev)}
    ev_gids = np.array([ev_g2i[g] for g in ev_grps], dtype=np.int32)
    n_ev_groups = len(uniq_ev)

    Z_ink_tr, Z_ink_ev = {}, {}
    for v in sorted(set(RULE_VISITS.values())):
        ztr, zev, _ = cl.pca_project(ink_d["tr_48"][v].astype(np.float64), ink_d["ev_48"][v].astype(np.float64), d_out=K_DIM)
        Z_ink_tr[v], Z_ink_ev[v] = ztr, zev

    raw_other = {m: np.load(E264_DIR / "cache" / f"raw_world_myth_{m}.npz") for m in ALL_7 if m not in ("inkling2_mini", "gemma4_31b")}

    base_npz = np.load(args.base_npz)
    res_base = _run_suite_with_gemma_variant(
        "base_bf16", base_npz, Z_ink_tr, Z_ink_ev, raw_other, tr_keep_full, ev_keep_full, tr_folds, ev_gids, n_ev_groups
    )

    res_it_bf16 = None
    direct_base_vs_it = {}
    if args.it_bf16_npz is not None and args.it_bf16_npz.exists():
        it_npz = np.load(args.it_bf16_npz)
        res_it_bf16 = _run_suite_with_gemma_variant(
            "it_bf16", it_npz, Z_ink_tr, Z_ink_ev, raw_other, tr_keep_full, ev_keep_full, tr_folds, ev_gids, n_ev_groups
        )
        for dep in ALL_DEPTHS:
            zb_tr, zb_ev, _ = cl.pca_project(base_npz[f"tr_pts_{dep}"].astype(np.float64), base_npz[f"ev_pts_{dep}"].astype(np.float64), d_out=K_DIM)
            zi_tr, zi_ev, _ = cl.pca_project(it_npz[f"tr_pts_{dep}"].astype(np.float64), it_npz[f"ev_pts_{dep}"].astype(np.float64), d_out=K_DIM)
            f_bi = i52c._fit_ridge_fixed_map(zb_tr, zi_tr, zb_ev, zi_ev, tr_folds, ev_gids, n_ev_groups)
            f_ib = i52c._fit_ridge_fixed_map(zi_tr, zb_tr, zi_ev, zb_ev, tr_folds, ev_gids, n_ev_groups)
            r_bi = 1.0 - float(f_bi["g_sse"].sum()) / max(1e-12, float(f_bi["g_sst_fixed_mean"].sum()))
            r_ib = 1.0 - float(f_ib["g_sse"].sum()) / max(1e-12, float(f_ib["g_sst_fixed_mean"].sum()))
            direct_base_vs_it[f"d{dep}"] = {"base_to_it_r2": round(r_bi, 5), "it_to_base_r2": round(r_ib, 5), "sym_r2": round(0.5 * (r_bi + r_ib), 5)}

    sb = res_base["summary_50_90"]
    findings = [
        (
            f"Item 113b base google/gemma-4-31B (World Myth 600/380, replacing gemma-4-31B-it): "
            f"mean 50-90% LOO consensus R^2 = {sb['gemma_mean_loo_r2_50_90']:.4f} "
            f"(d15={res_base['item65_rerun']['d15']['loo_equal_r2_by_teacher']['gemma4_31b']['r2_frob']:.4f}, "
            f"d30={res_base['item65_rerun']['d30']['loo_equal_r2_by_teacher']['gemma4_31b']['r2_frob']:.4f}, "
            f"d50={res_base['item65_rerun']['d50']['loo_equal_r2_by_teacher']['gemma4_31b']['r2_frob']:.4f}, "
            f"d70={res_base['item65_rerun']['d70']['loo_equal_r2_by_teacher']['gemma4_31b']['r2_frob']:.4f}, "
            f"d85={res_base['item65_rerun']['d85']['loo_equal_r2_by_teacher']['gemma4_31b']['r2_frob']:.4f}, "
            f"d90={res_base['item65_rerun']['d90']['loo_equal_r2_by_teacher']['gemma4_31b']['r2_frob']:.4f}); "
            f"still least-reproduced at 50-90% (all 4): {sb['still_least_reproduced_50_90_all4']} ({sb['least_reproduced_by_depth']}); "
            f"still last to join UPGMA >=95% at 50-90% (all 4): {sb['still_last_to_join_ge95_50_90_all4']} ({sb['last_to_join_ge95_by_depth']})."
        )
    ]

    report = {
        "status": "COMPLETE",
        "exploratory_only": True,
        "item": "Item 113b — Base google/gemma-4-31B Shape on World Myth 600/380 (Item 65 LOO R^2 & Item 52c UPGMA Branch Support)",
        "base_gemma4_31b": res_base,
        "it_bf16_reference": res_it_bf16,
        "direct_base_vs_it_bf16_r2": direct_base_vs_it,
        "findings_dynamic_item99": findings,
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "elapsed_sec": round(time.time() - t0, 2),
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"[ITEM113b DONE] Saved -> {args.out_json} in {report['elapsed_sec']}s", flush=True)


if __name__ == "__main__":
    main()
