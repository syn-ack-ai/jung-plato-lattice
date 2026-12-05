r"""Exploratory Item 50 — Hierarchical Cluster Analysis (UPGMA & Ward) of the 7x7 Model Kinship Matrices (CPU Only).

STATUS: EXPLORATORY_UNREGISTERED (Referee Note Item 50a–50d; descriptive only; candidate figure for the paper;
no claim changes before the HARD STOP review).

Inputs (existing committed 7x7 Ridge R^2_frob matrices; distance d(i, j) = 1 - 0.5 * (R^2(i->j) + R^2(j->i))):
  1. World Myth (ladder line-up, 15 / 30 / 50 / 70 / 85 / 90%):
       - PRIMARY: Spec 7d (`exploratory_spec7d_rule_visit_sensitivity_report.json`, `rule_loop_exit`,
         600 -> 380 WM subset) using `inkling2_mini` at structural rule visits (`v5 / v17 / v29 / v41 / v47 / v47`).
       - SENSITIVITY (beside it): full-corpus Spec 7 (`exploratory_spec7_model_kinship_matrix_report.json`,
         2,487 -> 380 WM, `inkling2_mini` at old linear visits `v7 / v14 / v24 / v33 / v40 / v42`).
  2. Code (ladder line-up, 15 / 30 / 50 / 70 / 85 / 90%):
       - Spec 7 (`exploratory_spec7_model_kinship_matrix_report.json`, `exp267_code_5fam_6depth`,
         `inkling2_mini` at linear visits `v7 / v14 / v24 / v33 / v40 / v42`; Spec 7d has no Code rule-visit extraction).
  3. Section 4.1 line-up (30 / 50 / 70 / 85%):
       - Spec 7c (`exploratory_spec7c_sec41_kinship_matrix_report.json`, `PUNCT` clause-end states,
         models `gemma4_e4b, qwen35_9b, inkling2_mini, llama31_8b, mistral7b, phi4_mini, olmo3_7b`;
         `inkling2_mini` at linear visits `v14 / v24 / v33 / v40`).

Linkage rules:
  - UPGMA (`average`) and Ward (`ward`), reporting exact merge tables, Newick strings, cophenetic correlations,
    top-level split agreement, and Item 50c pre-stated checks:
      * Do both rules put `{llama31_8b, mistral7b, phi4_mini, olmo3_7b}` in one pure cluster (clade) at every depth?
      * Does `gemma4_31b` join last (singleton in final root split) at `50–90%`?
"""
import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np
from scipy.cluster.hierarchy import cophenet, linkage
from scipy.spatial.distance import squareform

SCRIPT_DIR = Path(__file__).resolve().parent
RIG_DIR = SCRIPT_DIR.parent
JPL_V4 = RIG_DIR / "v4_reasoning_unlock"

TEXT4_SET = frozenset(("llama31_8b", "mistral7b", "phi4_mini", "olmo3_7b"))
LADDER_MODELS_7 = ("gemma4_31b", "qwen38_27b", "inkling2_mini", "llama31_8b", "mistral7b", "phi4_mini", "olmo3_7b")
SEC41_MODELS_7 = ("gemma4_e4b", "qwen35_9b", "inkling2_mini", "llama31_8b", "mistral7b", "phi4_mini", "olmo3_7b")
DEPTHS_6 = (15, 30, 50, 70, 85, 90)
DEPTHS_4 = (30, 50, 70, 85)


def _symmetric_distance_matrix(mat_dict: dict, models: tuple) -> tuple:
    """Compute symmetric distance d(i, j) = 1 - 0.5 * (R2(i->j) + R2(j->i)) with zero diagonal."""
    n = len(models)
    sym_r2 = np.ones((n, n), dtype=np.float64)
    dist = np.zeros((n, n), dtype=np.float64)
    for i, mi in enumerate(models):
        for j, mj in enumerate(models):
            if i == j:
                continue
            r_ij = float(mat_dict[mi][mj])
            r_ji = float(mat_dict[mj][mi])
            s = 0.5 * (r_ij + r_ji)
            sym_r2[i, j] = s
            dist[i, j] = 1.0 - s
    assert np.all(np.isfinite(dist)), "Non-finite distance entry"
    assert np.all(dist >= -1e-12), f"Negative distance entry: min={dist.min()}"
    dist = np.maximum(0.0, dist)
    np.fill_diagonal(dist, 0.0)
    # Check metric triangle inequality as a diagnostic (informative for Ward linkage)
    n_tri_viol = 0
    max_tri_viol = 0.0
    for i in range(n):
        for j in range(i + 1, n):
            for k in range(n):
                if k == i or k == j:
                    continue
                excess = dist[i, j] - (dist[i, k] + dist[k, j])
                if excess > 1e-12:
                    n_tri_viol += 1
                    max_tri_viol = max(max_tri_viol, float(excess))
    return sym_r2, dist, {"n_triangle_inequality_violations": n_tri_viol, "max_violation": round(max_tri_viol, 6)}


def _decode_linkage(Z: np.ndarray, models: tuple, condensed_d: np.ndarray) -> dict:
    """Extract exact merge steps, Newick string, cophenetic r, top-level split, and Item 50c clade checks."""
    n = len(models)
    coph_r, _ = cophenet(Z, condensed_d)

    clusters = {i: frozenset([models[i]]) for i in range(n)}
    heights = {i: 0.0 for i in range(n)}
    newick = {i: models[i] for i in range(n)}
    merges = []
    all_clades = set(clusters.values())

    for step_idx, row in enumerate(Z):
        c1, c2, h, sz = int(row[0]), int(row[1]), float(row[2]), int(row[3])
        cid = n + step_idx
        members = clusters[c1] | clusters[c2]
        clusters[cid] = members
        heights[cid] = h
        all_clades.add(members)

        # Canonical child ordering (sorted member list) for deterministic Newick & display
        s1 = sorted(clusters[c1])
        s2 = sorted(clusters[c2])
        if s1 > s2:
            c1, c2 = c2, c1
            s1, s2 = s2, s1
        b1 = max(0.0, 0.5 * h - 0.5 * heights[c1])
        b2 = max(0.0, 0.5 * h - 0.5 * heights[c2])
        newick[cid] = f"({newick[c1]}:{b1:.5f},{newick[c2]}:{b2:.5f})"

        merges.append({
            "step": step_idx + 1,
            "left": s1,
            "right": s2,
            "height": round(h, 5),
            "size": sz,
        })

    root_id = n + len(Z) - 1
    top_left = sorted(clusters[int(Z[-1, 0])])
    top_right = sorted(clusters[int(Z[-1, 1])])
    top_split_canon = sorted([top_left, top_right], key=lambda lst: (len(lst), lst))
    top_split_key = tuple(tuple(x) for x in top_split_canon)

    # Item 50c Check 1: exact monophyletic clade TEXT4 = {llama31_8b, mistral7b, phi4_mini, olmo3_7b}
    text4_pure_clade = bool(TEXT4_SET in all_clades)
    # Smallest clade containing all 4 text-only models (shows which model(s), if any, intrude before TEXT4 closes!)
    containing_text4 = sorted([sorted(c) for c in all_clades if TEXT4_SET.issubset(c)], key=len)
    smallest_clade_containing_text4 = containing_text4[0]
    intruders_in_text4_clade = sorted(set(smallest_clade_containing_text4) - set(TEXT4_SET))

    # Item 50c Check 2: does gemma4_31b (or gemma4_e4b on Sec. 4.1) join LAST (singleton branch of final root merge)?
    root_singletons = [b[0] for b in top_split_canon if len(b) == 1]
    gemma31_joins_last = bool("gemma4_31b" in root_singletons)
    gemma4e_joins_last = bool("gemma4_e4b" in root_singletons)

    return {
        "cophenetic_r": round(float(coph_r), 5),
        "top_level_split": top_split_canon,
        "top_level_split_key": top_split_key,
        "root_singleton_joining_last": root_singletons[0] if len(root_singletons) == 1 else None,
        "text4_exact_pure_cluster": text4_pure_clade,
        "smallest_clade_containing_text4": smallest_clade_containing_text4,
        "intruders_in_smallest_text4_clade": intruders_in_text4_clade,
        "gemma4_31b_joins_last": gemma31_joins_last,
        "gemma4_e4b_joins_last": gemma4e_joins_last,
        "newick": newick[root_id] + ";",
        "merges": merges,
    }


def _analyze_matrix(mat_dict: dict, models: tuple, depth_pct: int, inkling_visit_note: str) -> dict:
    sym_r2, dist, tri_diag = _symmetric_distance_matrix(mat_dict, models)
    condensed_d = squareform(dist, checks=True)
    Z_upgma = linkage(condensed_d, method="average")
    Z_ward = linkage(condensed_d, method="ward")
    res_u = _decode_linkage(Z_upgma, models, condensed_d)
    res_w = _decode_linkage(Z_ward, models, condensed_d)
    same_top = bool(res_u["top_level_split_key"] == res_w["top_level_split_key"])
    # Remove tuple keys before JSON serialization
    res_u_clean = {k: v for k, v in res_u.items() if k != "top_level_split_key"}
    res_w_clean = {k: v for k, v in res_w.items() if k != "top_level_split_key"}

    return {
        "depth_pct": depth_pct,
        "inkling_visit_note": inkling_visit_note,
        "distance_range": [round(float(condensed_d.min()), 5), round(float(condensed_d.max()), 5)],
        "metric_triangle_check": tri_diag,
        "symmetric_distance_matrix": {
            mi: {mj: round(float(dist[i, j]), 5) for j, mj in enumerate(models)}
            for i, mi in enumerate(models)
        },
        "upgma": res_u_clean,
        "ward": res_w_clean,
        "same_top_level_split": same_top,
        "both_rules_text4_exact_pure_cluster": bool(res_u["text4_exact_pure_cluster"] and res_w["text4_exact_pure_cluster"]),
        "both_rules_gemma4_31b_joins_last": bool(res_u["gemma4_31b_joins_last"] and res_w["gemma4_31b_joins_last"]),
        "both_rules_gemma4_e4b_joins_last": bool(res_u["gemma4_e4b_joins_last"] and res_w["gemma4_e4b_joins_last"]),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-json", type=Path, default=JPL_V4 / "exploratory_item50_kinship_hierarchical_clustering_report.json")
    args = ap.parse_args()

    t0 = time.time()
    p_s7 = JPL_V4 / "exploratory_spec7_model_kinship_matrix_report.json"
    p_s7d = JPL_V4 / "exploratory_spec7d_rule_visit_sensitivity_report.json"
    p_s7c = JPL_V4 / "exploratory_spec7c_sec41_kinship_matrix_report.json"

    d7 = json.loads(p_s7.read_text())
    d7d = json.loads(p_s7d.read_text())
    d7c = json.loads(p_s7c.read_text())

    input_hashes = {
        p.name: hashlib.sha256(p.read_bytes()).hexdigest()
        for p in (p_s7, p_s7d, p_s7c)
    }

    # 1. World Myth (PRIMARY: Spec 7d rule visits v5/v17/v29/v41/v47/v47; SENSITIVITY: full Spec 7 linear visits)
    wm_rule = {}
    wm_full_linear = {}
    for d in DEPTHS_6:
        dk = f"depth_{d}"
        rv = d7d["by_depth"][dk]["rule_visit"]
        ov = d7d["by_depth"][dk]["old_visit"]
        wm_rule[dk] = _analyze_matrix(
            d7d["by_depth"][dk]["rule_loop_exit"]["part_3a_kinship"]["matrix_7x7_r2_frob"],
            LADDER_MODELS_7,
            d,
            f"Spec 7d structural rule loop-exit visit v{rv} (600->380 WM subset)",
        )
        wm_full_linear[dk] = _analyze_matrix(
            d7["exp264_world_myth_5fam_6depth"]["by_depth"][dk]["matrix_7x7_r2_frob"],
            LADDER_MODELS_7,
            d,
            f"Spec 7 full WM (2487->380) old linear visit v{ov}",
        )

    # 2. Code (Spec 7 linear visits; Spec 7d has no Code rule-visit extraction)
    code_linear = {}
    for d in DEPTHS_6:
        dk = f"depth_{d}"
        ov = d7d["old_linear_mapping"][str(d)]
        code_linear[dk] = _analyze_matrix(
            d7["exp267_code_5fam_6depth"]["by_depth"][dk]["matrix_7x7_r2_frob"],
            LADDER_MODELS_7,
            d,
            f"Spec 7 Code old linear visit v{ov} (Spec 7d has no Code rule-visit extraction)",
        )

    # 3. Section 4.1 line-up (Spec 7c, 30/50/70/85%, PUNCT)
    sec41 = {}
    for d in DEPTHS_4:
        dk = f"depth_{d}"
        ov = d7d["old_linear_mapping"][str(d)]
        sec41[dk] = _analyze_matrix(
            d7c["by_depth"][dk]["matrix_7x7_r2_frob"],
            SEC41_MODELS_7,
            d,
            f"Spec 7c Sec. 4.1 PUNCT old linear visit v{ov} (Spec 7d has no Sec. 4.1 extraction)",
        )

    def _summarize_corpus(d_map: dict, depths: tuple, check_gemma31: bool):
        same_split_n = sum(1 for d in depths if d_map[f"depth_{d}"]["same_top_level_split"])
        text4_both_n = sum(1 for d in depths if d_map[f"depth_{d}"]["both_rules_text4_exact_pure_cluster"])
        g31_50_90 = [d for d in depths if d >= 50]
        g31_both_n = sum(1 for d in g31_50_90 if d_map[f"depth_{d}"]["both_rules_gemma4_31b_joins_last"]) if check_gemma31 else None
        return {
            "n_depths": len(depths),
            "n_same_top_level_split_upgma_vs_ward": same_split_n,
            "n_depths_both_rules_text4_exact_pure_cluster": text4_both_n,
            "all_depths_both_rules_text4_exact_pure_cluster": bool(text4_both_n == len(depths)),
            "n_depths_50_90_both_rules_gemma4_31b_joins_last": g31_both_n,
            "all_50_90_both_rules_gemma4_31b_joins_last": bool(g31_both_n == len(g31_50_90)) if check_gemma31 else None,
            "mean_cophenetic_r_upgma": round(float(np.mean([d_map[f"depth_{d}"]["upgma"]["cophenetic_r"] for d in depths])), 5),
            "mean_cophenetic_r_ward": round(float(np.mean([d_map[f"depth_{d}"]["ward"]["cophenetic_r"] for d in depths])), 5),
        }

    summary_50c = {
        "world_myth_spec7d_rule_visits_primary": _summarize_corpus(wm_rule, DEPTHS_6, check_gemma31=True),
        "world_myth_spec7_full_linear_sensitivity": _summarize_corpus(wm_full_linear, DEPTHS_6, check_gemma31=True),
        "code_spec7_linear": _summarize_corpus(code_linear, DEPTHS_6, check_gemma31=True),
        "sec41_spec7c_punct": _summarize_corpus(sec41, DEPTHS_4, check_gemma31=False),
    }

    report = {
        "status": "EXPLORATORY_UNREGISTERED",
        "exploratory_only": True,
        "descriptive_only": True,
        "candidate_figure_for_paper": True,
        "no_claim_changes_before_review": True,
        "test": "ITEM_50_KINSHIP_HIERARCHICAL_CLUSTER_ANALYSIS_UPGMA_AND_WARD",
        "distance_definition": "d(i, j) = 1 - 0.5 * (R^2_frob(i -> j) + R^2_frob(j -> i))",
        "linkage_methods": ["UPGMA (scipy average)", "Ward (scipy ward)"],
        "inkling_rule_visit_cells_statement": (
            "Inkling structural rule loop-exit visits (v5/v17/v29/v41/v47/v47 from Spec 7d, 600->380 WM subset) "
            "are used for ALL 6 World Myth ladder depths (15/30/50/70/85/90%); full-corpus Spec 7 World Myth "
            "(2487->380, linear visits v7/v14/v24/v33/v40/v42) is reported alongside as sensitivity. "
            "Code (6 depths) and Sec. 4.1 (4 depths) use Spec 7 / Spec 7c linear Inkling visits because Spec 7d "
            "extracted Inkling's 48 visits on World Myth only."
        ),
        "input_json_sha256": input_hashes,
        "pre_stated_question_50c": (
            "Do both rules (UPGMA and Ward) put llama31_8b, mistral7b, phi4_mini, and olmo3_7b in one cluster "
            "at every depth, with gemma4_31b joining last at 50-90%?"
        ),
        "summary_50c": summary_50c,
        "world_myth_spec7d_rule_visits_primary": wm_rule,
        "world_myth_spec7_full_linear_sensitivity": wm_full_linear,
        "code_spec7_linear": code_linear,
        "sec41_spec7c_punct": sec41,
        "elapsed_sec": round(time.time() - t0, 2),
    }

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(report, indent=2))
    print(f"[ITEM50 DONE] saved -> {args.out_json} in {report['elapsed_sec']}s", flush=True)
    for cname, cmap, ds in (
        ("WM_RULE (Spec7d)", wm_rule, DEPTHS_6),
        ("WM_FULL_LIN (Spec7)", wm_full_linear, DEPTHS_6),
        ("CODE (Spec7)", code_linear, DEPTHS_6),
        ("SEC41 (Spec7c)", sec41, DEPTHS_4),
    ):
        print(f"\n=== {cname} ===")
        for d in ds:
            c = cmap[f"depth_{d}"]
            u, w = c["upgma"], c["ward"]
            print(
                f"  d{d:2d}: coph U={u['cophenetic_r']:.4f} W={w['cophenetic_r']:.4f} | same_top={str(c['same_top_level_split']):5s} | "
                f"txt4 U={str(u['text4_exact_pure_cluster']):5s}(intr={u['intruders_in_smallest_text4_clade']}) "
                f"W={str(w['text4_exact_pure_cluster']):5s}(intr={w['intruders_in_smallest_text4_clade']}) | "
                f"top U={u['top_level_split']} | top W={w['top_level_split']}"
            )


if __name__ == "__main__":
    main()
