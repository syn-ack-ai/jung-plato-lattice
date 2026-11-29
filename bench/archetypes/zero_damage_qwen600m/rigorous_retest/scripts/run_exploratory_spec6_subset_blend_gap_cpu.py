"""Exploratory Spec 6 — Subset-Blend Check of the Top-Two Gap Rule (CPU, Cached States).

STATUS: EXPLORATORY_UNREGISTERED (Referee Note on da730e0, Item 4; dated pre-run amendment committed before running).
No GPU runs; does not displace Spec 4.

Protocol (bit-for-bit same k=256 PCA, 10-iter GPA, seed-2588 2-fold group-aware split, and Ridge grid
as `ladder_fairness_and_loto_report.json`):
  - Corpora: World Myth (`exp264`) and Code (`exp267`) at all 6 ladder depths (`15, 30, 50, 70, 85, 90%`).
  - For EVERY subset of `2, 3, or 4` teachers out of the 5 consensus teachers (`10 + 10 + 5 = 25` subsets per depth,
    150 subset cells per corpus; plus full 5-teacher set logged separately as reference):
      * Equal-weight 10-iter GPA blend (`blend_r2`) fit strictly on training passages, evaluated via 2-fold
        group-aware OOF Ridge `R2_frob` on held-out `phi4_mini` and `olmo3_7b` (and their mean).
      * Best single teacher IN THE SUBSET (`best_single_r2`), second-best single teacher IN THE SUBSET
        (`second_best_single_r2`), `top_two_gap = best_single_r2 - second_best_single_r2`, and
        `blend_minus_best_single = blend_r2 - best_single_r2`.
      * Reported per held-out family (`phi4_mini`, `olmo3_7b`) AND mean across the two held-out families,
        with full scatter table per corpus and within-corpus Spearman rho (**STRICTLY NO p-values**, because
        subset cells share teachers, held-out families, passages, and adjacent depths!).
  - Pre-stated question: On world myth, do wide-gap subsets put the blend behind the best single teacher,
    as on deep code?
"""
import gc
from itertools import combinations
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
from scipy.stats import spearmanr
from transformers import AutoTokenizer

SCRIPT_DIR = Path(__file__).resolve().parent
RIG_DIR = SCRIPT_DIR.parent
JPL_V4 = RIG_DIR / "v4_reasoning_unlock"
REPO_ROOT = SCRIPT_DIR.parents[4]
SYS_ROOT = Path(os.environ.get("SYSTEMONE_ROOT", str(REPO_ROOT.parent)))

E258_DIR = SYS_ROOT / "exp258_code_lattice"
E264_DIR = SYS_ROOT / "exp264_world_myth_jung"
E267_DIR = SYS_ROOT / "exp267_code_5fam_6depth"
for p in (str(SCRIPT_DIR), str(E258_DIR), str(E264_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

import extract_and_align_code_lattice as cl  # noqa: E402
import extract_world_myth_5fam_mlx as e264  # noqa: E402
import run_section2_1_lexical_lattice_baselines as s21  # noqa: E402
import run_unified_ridge_procrustes_ladder_cpu as ul  # noqa: E402

TEACHERS_5 = ("gemma4_31b", "qwen38_27b", "inkling2_mini", "llama31_8b", "mistral7b")
BLINDS = ("phi4_mini", "olmo3_7b")
ALL_7 = TEACHERS_5 + BLINDS
DEPTHS = (15, 30, 50, 70, 85, 90)


def _spearman_rho_only(xs: list, ys: list) -> float:
    """Return Spearman rank correlation ONLY (no p-values — cells share teachers, passages, and depths)."""
    if len(xs) < 2:
        return 0.0
    r = spearmanr(xs, ys).statistic
    return round(float(r), 5) if np.isfinite(r) else 0.0


def run_corpus(ds_name: str, raw_dir: Path, raw_pfx: str, tr_rows_path: Path, ev_rows_path: Path, d_pack_path: Path, tok, stratify_fn=None):
    t0 = time.time()
    d_pack = dict(np.load(d_pack_path, allow_pickle=True))
    grps = [str(x) for x in d_pack["ev_pt_groups"].tolist()]
    folds, uniq, g_ids = ul.make_2fold_groups(grps)
    n_groups = len(uniq)
    q_enc = lambda s: tok.encode(s, add_special_tokens=False)

    raw_files = {k: np.load(raw_dir / f"{raw_pfx}_{k}.npz") for k in ALL_7}
    tr_rows = [json.loads(l) for l in open(tr_rows_path) if l.strip()]
    if stratify_fn is not None:
        tr_rows = stratify_fn(tr_rows)
    ev_rows = [json.loads(l) for l in open(ev_rows_path) if l.strip()]

    def keep_mask(rows, split_pfx):
        ks = []
        for i, r in enumerate(rows):
            ns = len(r["segs"])
            ok_m = all(bool(raw_files[k][f"{split_pfx}_ok"][i]) and int(raw_files[k][f"{split_pfx}_cnt"][i]) == ns for k in ALL_7)
            q_ids, q_pts = cl.boundary_token_indices(q_enc, r["segs"], allow_merge_tie=True)
            ks.append(ok_m and (4 <= len(q_ids) <= 512) and (len(q_pts) == ns))
        return np.array(ks, dtype=bool)

    tr_k = keep_mask(tr_rows, "tr")
    ev_k = keep_mask(ev_rows, "ev")
    print(f"[SPEC6:{ds_name}] Aligned: tr={int(tr_k.sum())}/{len(tr_k)} ev={int(ev_k.sum())}/{len(ev_k)} pts={len(grps)} groups={n_groups}", flush=True)

    subsets_2_4 = [comb for sz in (2, 3, 4) for comb in combinations(TEACHERS_5, sz)]
    scatter_2_4 = []
    full5_ref = []

    for dep in DEPTHS:
        td = time.time()
        Ys = {bk: d_pack[f"{bk}_{dep}_ev"].astype(np.float64) for bk in BLINDS}

        Z_tr, Z_ev = {}, {}
        for k in TEACHERS_5:
            Xtr_k = cl._slice_keep(raw_files[k][f"tr_pts_{dep}"], raw_files[k]["tr_cnt"], raw_files[k]["tr_ok"], tr_k)
            Xev_k = cl._slice_keep(raw_files[k][f"ev_pts_{dep}"], raw_files[k]["ev_cnt"], raw_files[k]["ev_ok"], ev_k)
            ztr, zev, _ = cl.pca_project(Xtr_k, Xev_k, d_out=256)
            Z_tr[k] = ztr.astype(np.float64)
            Z_ev[k] = zev.astype(np.float64)
            del Xtr_k, Xev_k

        # Evaluate each single teacher once per depth on both blind targets
        single_r2 = {}
        for k in TEACHERS_5:
            g_tf = {tf: s21.dual_gram_centered(Z_ev[k][folds != tf], Z_ev[k][folds == tf]) for tf in (0, 1)}
            single_r2[k] = {
                bk: ul.score_oof_ridge_gram(g_tf, Ys[bk], folds, grps, g_ids, n_groups)["r2_frob"]
                for bk in BLINDS
            }
            single_r2[k]["mean"] = round(0.5 * (single_r2[k]["phi4_mini"] + single_r2[k]["olmo3_7b"]), 5)

        def _eval_subset(comb):
            _, g_ev = cl.gpa_consensus([Z_tr[k] for k in comb], [Z_ev[k] for k in comb], n_iters=10)
            g_tf = {tf: s21.dual_gram_centered(g_ev[folds != tf], g_ev[folds == tf]) for tf in (0, 1)}
            b_r2 = {
                bk: ul.score_oof_ridge_gram(g_tf, Ys[bk], folds, grps, g_ids, n_groups)["r2_frob"]
                for bk in BLINDS
            }
            b_r2["mean"] = round(0.5 * (b_r2["phi4_mini"] + b_r2["olmo3_7b"]), 5)

            row = {
                "depth_pct": dep,
                "subset_size": len(comb),
                "teachers": list(comb),
                "by_target": {},
            }
            for tk in ("phi4_mini", "olmo3_7b", "mean"):
                ranked = sorted([(single_r2[k][tk], k) for k in comb], reverse=True)
                best_v, best_k = ranked[0]
                sec_v, sec_k = ranked[1]
                gap = round(best_v - sec_v, 5)
                margin = round(b_r2[tk] - best_v, 5)
                row["by_target"][tk] = {
                    "blend_r2": b_r2[tk],
                    "best_single": best_k,
                    "best_single_r2": best_v,
                    "second_single": sec_k,
                    "second_single_r2": sec_v,
                    "top_two_gap": gap,
                    "blend_minus_best_single": margin,
                    "blend_behind_best_single": bool(margin < 0.0),
                }
            return row

        for comb in subsets_2_4:
            scatter_2_4.append(_eval_subset(comb))
        full5_ref.append(_eval_subset(TEACHERS_5))

        d_rows = [r for r in scatter_2_4 if r["depth_pct"] == dep]
        n_beh = sum(1 for r in d_rows if r["by_target"]["mean"]["blend_behind_best_single"])
        max_g = max(r["by_target"]["mean"]["top_two_gap"] for r in d_rows)
        min_m = min(r["by_target"]["mean"]["blend_minus_best_single"] for r in d_rows)
        print(
            f"  [SPEC6 {ds_name[:12]} d={dep:2d}%] ({time.time()-td:.1f}s) "
            f"25 subsets(2..4): behind={n_beh}/25 | max_gap={max_g:.4f} | min_margin={min_m:+.4f}",
            flush=True,
        )
        del Z_tr, Z_ev
        gc.collect()

    # Summaries (within-corpus Spearman rho ONLY — ZERO p-values!)
    summary = {}
    for tk in ("mean", "phi4_mini", "olmo3_7b"):
        gaps = [r["by_target"][tk]["top_two_gap"] for r in scatter_2_4]
        margins = [r["by_target"][tk]["blend_minus_best_single"] for r in scatter_2_4]
        n_beh = sum(1 for m in margins if m < 0.0)
        by_sz = {}
        for sz in (2, 3, 4):
            sub = [r for r in scatter_2_4 if r["subset_size"] == sz]
            gs = [r["by_target"][tk]["top_two_gap"] for r in sub]
            ms = [r["by_target"][tk]["blend_minus_best_single"] for r in sub]
            by_sz[f"size_{sz}"] = {
                "n_cells": len(sub),
                "spearman_rho_no_p": _spearman_rho_only(gs, ms),
                "n_blend_behind_best_single": sum(1 for m in ms if m < 0.0),
                "max_top_two_gap": round(max(gs), 5),
                "min_blend_minus_best": round(min(ms), 5),
                "max_blend_minus_best": round(max(ms), 5),
            }
        # Gap-threshold bins (descriptive)
        bins = {}
        for lbl, lo_g, hi_g in (
            ("gap_lt_0p02", 0.0, 0.02),
            ("gap_0p02_to_0p05", 0.02, 0.05),
            ("gap_0p05_to_0p10", 0.05, 0.10),
            ("gap_ge_0p10", 0.10, 10.0),
        ):
            sub_m = [m for g, m in zip(gaps, margins) if lo_g <= g < hi_g]
            bins[lbl] = {
                "n_cells": len(sub_m),
                "n_blend_behind": sum(1 for m in sub_m if m < 0.0),
                "mean_margin": round(float(np.mean(sub_m)), 5) if sub_m else None,
                "min_margin": round(float(min(sub_m)), 5) if sub_m else None,
                "max_margin": round(float(max(sub_m)), 5) if sub_m else None,
            }
        # Top-10 widest-gap subsets for inspection
        widest = sorted(scatter_2_4, key=lambda r: r["by_target"][tk]["top_two_gap"], reverse=True)[:10]
        summary[tk] = {
            "n_subset_cells_size_2_to_4": len(scatter_2_4),
            "within_corpus_spearman_rho_no_p": _spearman_rho_only(gaps, margins),
            "n_blend_behind_best_single": n_beh,
            "gap_range": [round(min(gaps), 5), round(max(gaps), 5)],
            "margin_range": [round(min(margins), 5), round(max(margins), 5)],
            "by_subset_size": by_sz,
            "by_gap_bin": bins,
            "top10_widest_gap_subsets": [
                {
                    "depth_pct": r["depth_pct"],
                    "subset_size": r["subset_size"],
                    "teachers": r["teachers"],
                    **r["by_target"][tk],
                }
                for r in widest
            ],
        }

    return {
        "n_train_passages": int(tr_k.sum()),
        "n_eval_passages": int(ev_k.sum()),
        "n_eval_pts": len(grps),
        "n_groups": n_groups,
        "summary_size_2_to_4_no_pvalues": summary,
        "scatter_size_2_to_4": scatter_2_4,
        "reference_full_5_teachers": full5_ref,
        "elapsed_sec": round(time.time() - t0, 1),
    }


def main():
    t0 = time.time()
    tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B")

    myth_res = run_corpus(
        "exp264_world_myth_5fam_6depth",
        E264_DIR / "cache", "raw_world_myth",
        E264_DIR / "data" / "world_myth_train.jsonl",
        E264_DIR / "data" / "world_myth_eval.jsonl",
        E264_DIR / "targets_world_myth_5fam_6depth_gcca_gpa.npz",
        tok, stratify_fn=lambda rows: e264.stratify_balanced(rows, per_work=100),
    )
    code_res = run_corpus(
        "exp267_code_5fam_6depth",
        E267_DIR / "cache", "raw_code_5fam",
        E267_DIR / "code_5fam_aligned_train.jsonl",
        E267_DIR / "code_5fam_aligned_eval.jsonl",
        E267_DIR / "targets_code_5fam_6depth_gcca_gpa.npz",
        tok, stratify_fn=None,
    )

    report = {
        "status": "EXPLORATORY_UNREGISTERED",
        "exploratory_only": True,
        "test": "SPEC6_SUBSET_BLEND_TOP_TWO_GAP_CHECK",
        "p_values_omitted_note": (
            "No p-values are reported because subset cells share teachers, held-out families, passages, and adjacent depths."
        ),
        "protocol": {
            "k_dim": 256,
            "subset_sizes": [2, 3, 4],
            "subsets_per_depth": 25,
            "depths": list(DEPTHS),
            "cv_split": "2-fold group-aware Random(2588)",
            "ridge_grid": ul.ALPHAS,
        },
        "pre_stated_question": (
            "On world myth, do wide-gap subsets put the equal-weight GPA blend behind the best single teacher, as on deep code?"
        ),
        "exp264_world_myth_5fam_6depth": myth_res,
        "exp267_code_5fam_6depth": code_res,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    out_p = JPL_V4 / "exploratory_spec6_subset_blend_gap_report.json"
    out_p.write_text(json.dumps(report, indent=2))
    print(f"\n[SPEC6 DONE] Saved {out_p} ({out_p.stat().st_size / 1e3:.1f} KB) in {report['elapsed_sec']}s", flush=True)


if __name__ == "__main__":
    main()
