#!/usr/bin/env python3
"""Exploratory Item 162 CPU Split by Query-Blind TF-IDF (1,2) Classifier
(Referee Note 2026-12-01 20:15 PT Point 2 — CPU-ONLY, ZERO TRAINING, ZERO ARN TEXT STORED).

Exact Specification:
  - Re-fits the exact `tfidf_word_1_2_pairwise_C1` query-blind bag-of-words classifier of
    report `836a14d4` (`score_exploratory_item162_queryswap_and_candidate_cues_cpu.py`,
    `24edda18`) strictly on the `268` fit items of canonical split `1af9f98a1d34...` and
    asserts exact match to `836a14d4` on `far_vs_near` (`72/124 = 0.58065`) and
    `far_vs_far` (`102/168 = 0.60714`).
  - For `far_vs_near` (n=124) and `far_vs_far` (n=168), splits held-out test items into:
      * `cue_right`: query-blind TF-IDF (1,2) classifier picks the analogy (margin > 0)
      * `cue_wrong`: query-blind TF-IDF (1,2) classifier picks the distractor (margin <= 0)
  - From saved per-item both-orders `.npz` files (`efcca693`, `item162_qwen06b_all_arms_and_sa_swap_local`,
    `db514f4f`, plus optional `--extra-arm-npz` e.g. `gold_debiased_w3`), reports in EACH half:
      * `right_query_acc` (order-averaged & per-prompt) and `wrong_query_acc`
      * `right_minus_wrong` (order-averaged & per-prompt, 10k paired item-bootstrap 95% CI)
      * `right_query_pA`, `right_query_cd`, `wrong_query_pA`, `wrong_query_cd`
    for `untouched`, `gold`, `teacher_zero`, `gold_debiased` (and optional extra arm),
    plus paired 10k item-bootstrap 95% CIs for `gold - untouched` and `gold_debiased - untouched`
    (both `right_query_acc` and `right_minus_wrong`) in EACH half.
  - Locked Reading (`20:15 PT Point 2`, evaluated on `far_vs_near` `cue_wrong` half, n=52):
      * "the gain reaches items the cue gets wrong" if `gold_debiased - untouched` is strictly
        above 0 (95% CI > 0) on `far_vs_near` `cue_wrong`;
      * otherwise "the gain follows the candidate cue".
    Evaluates and reports both `right_query` and `right_minus_wrong` contrasts explicitly.
  - Also reports mean `P(A)` for `gold_debiased` (and optional extra arm) on wrong-query prompts
    per partition (`total` and all 4 partitions).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import score_exploratory_item162_queryswap_and_candidate_cues_cpu as CUE

ALL_PARTITIONS = ("far_vs_far", "far_vs_near", "near_vs_far", "near_vs_near")
FAR_PARTITIONS = ("far_vs_near", "far_vs_far")
EXPECTED_FVN_CUE_RIGHT = 72
EXPECTED_FVF_CUE_RIGHT = 102


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def _det_seed(tag: str) -> int:
    return int(hashlib.sha256(tag.encode("utf-8")).hexdigest()[:8], 16)


def fit_query_blind_tfidf_1_2_predictions(arn_csv: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict]:
    """Fit exact `tfidf_word_1_2_pairwise_C1` strictly on the 268 fit items and return:
    `(fit_idx, test_idx, test_cats, cue_right_bool_596, meta)`."""
    rows = CUE._load_arn_rows_csv(arn_csv)
    fit_idx, test_idx, split_sha = CUE.build_strict_3story_disjoint_arn_split(rows)
    fit_rows = [rows[int(i)] for i in fit_idx]
    test_rows = [rows[int(i)] for i in test_idx]
    test_cats = np.array([r["category"] for r in test_rows])

    fit_ana = [r["analogy"] for r in fit_rows]
    fit_dis = [r["distractor"] for r in fit_rows]
    test_ana = [r["analogy"] for r in test_rows]
    test_dis = [r["distractor"] for r in test_rows]

    vec = CUE._fit_bow_vectorizer(fit_ana + fit_dis, ngram_max=2, min_df=2, use_tfidf=True)
    X_fa = CUE._transform_bow(fit_ana, vec)
    X_fd = CUE._transform_bow(fit_dis, vec)
    X_ta = CUE._transform_bow(test_ana, vec)
    X_td = CUE._transform_bow(test_dis, vec)

    w = CUE._fit_exact_l2_logreg_pairwise(X_fa - X_fd, C=1.0)
    scores = (X_ta - X_td) @ w
    n_ties = int(np.sum(scores == 0.0))
    assert n_ties == 0, f"Unexpected exact zero score ties: {n_ties}"
    cue_right = (scores > 0.0)

    fvn_m = (test_cats == "far_vs_near")
    fvf_m = (test_cats == "far_vs_far")
    n_fvn_r = int(cue_right[fvn_m].sum())
    n_fvf_r = int(cue_right[fvf_m].sum())
    assert n_fvn_r == EXPECTED_FVN_CUE_RIGHT, f"fvn cue_right mismatch: {n_fvn_r} vs {EXPECTED_FVN_CUE_RIGHT}"
    assert n_fvf_r == EXPECTED_FVF_CUE_RIGHT, f"fvf cue_right mismatch: {n_fvf_r} vs {EXPECTED_FVF_CUE_RIGHT}"

    meta = {
        "classifier": "tfidf_word_1_2_pairwise_C1",
        "fit_only_n_items": int(len(fit_rows)),
        "vocab_size": int(len(vec["vocab"])),
        "split_sha256": split_sha,
        "test_total_acc": round(float(cue_right.mean()), 5),
        "far_vs_near_cue_right": n_fvn_r,
        "far_vs_near_cue_wrong": int(fvn_m.sum()) - n_fvn_r,
        "far_vs_near_acc": round(float(cue_right[fvn_m].mean()), 5),
        "far_vs_far_cue_right": n_fvf_r,
        "far_vs_far_cue_wrong": int(fvf_m.sum()) - n_fvf_r,
        "far_vs_far_acc": round(float(cue_right[fvf_m].mean()), 5),
        "matches_report_836a14d4_asserted": True,
    }
    return fit_idx, test_idx, test_cats, cue_right, meta


def classify_cue_split_reading(diff_right_query_fvn_cue_wrong: dict, diff_rmw_fvn_cue_wrong: dict, arm_name: str) -> dict:
    """Locked Reading (`2026-12-01 20:15 PT Point 2`):
      - 'the gain reaches items the cue gets wrong' if `<arm> - untouched` > 0 (95% CI > 0)
        on the `cue_wrong` half of `far_vs_near`;
      - otherwise 'the gain follows the candidate cue'."""
    rq_ok = bool(diff_right_query_fvn_cue_wrong["sig_gt_0"])
    rmw_ok = bool(diff_rmw_fvn_cue_wrong["sig_gt_0"])
    lbl_rq = "the gain reaches items the cue gets wrong" if rq_ok else "the gain follows the candidate cue"
    lbl_rmw = "the gain reaches items the cue gets wrong" if rmw_ok else "the gain follows the candidate cue"
    return {
        "arm": arm_name,
        "locked_reading_by_right_query": lbl_rq,
        "locked_reading_by_right_minus_wrong": lbl_rmw,
        "both_metrics_agree": bool(lbl_rq == lbl_rmw),
        "fvn_cue_wrong_minus_untouched_right_query": diff_right_query_fvn_cue_wrong,
        "fvn_cue_wrong_minus_untouched_right_minus_wrong": diff_rmw_fvn_cue_wrong,
    }


def _summarize_arm_half(rm: dict, wm: dict, mask: np.ndarray, tag: str, n_boot: int) -> dict:
    r_oa = rm["oa_hit"].mean(axis=0)[mask]
    w_oa = wm["oa_hit"].mean(axis=0)[mask]
    r_pp = rm["pp_hit"].mean(axis=0)[mask]
    w_pp = wm["pp_hit"].mean(axis=0)[mask]
    return {
        "n_items": int(mask.sum()),
        "right_query_order_avg": round(float(r_oa.mean()), 5),
        "right_query_order_avg_ci95": CUE._boot_mean_ci(r_oa, _det_seed(f"{tag}|r_oa"), n_boot=n_boot)["ci95"],
        "wrong_query_order_avg": round(float(w_oa.mean()), 5),
        "wrong_query_order_avg_ci95": CUE._boot_mean_ci(w_oa, _det_seed(f"{tag}|w_oa"), n_boot=n_boot)["ci95"],
        "right_minus_wrong_order_avg": CUE._paired_boot_diff_ci(r_oa, w_oa, _det_seed(f"{tag}|rmw_oa"), n_boot=n_boot),
        "right_query_per_prompt": round(float(r_pp.mean()), 5),
        "wrong_query_per_prompt": round(float(w_pp.mean()), 5),
        "right_minus_wrong_per_prompt": CUE._paired_boot_diff_ci(r_pp, w_pp, _det_seed(f"{tag}|rmw_pp"), n_boot=n_boot),
        "right_query_pA": round(float(rm["pA"][:, mask].mean()), 5),
        "right_query_cd": round(float(rm["same_story"][:, mask].mean()), 5),
        "wrong_query_pA": round(float(wm["pA"][:, mask].mean()), 5),
        "wrong_query_cd": round(float(wm["same_story"][:, mask].mean()), 5),
    }


def compute_cue_split_report(
    arn_csv: Path,
    npz_162: Path,
    npz_swap: Path,
    npz_gd: Path,
    extra_arm_name: str | None = None,
    extra_arm_npz: Path | None = None,
    n_boot: int = 10000,
) -> dict:
    fit_idx, test_idx, test_cats, cue_right, clf_meta = fit_query_blind_tfidf_1_2_predictions(arn_csv)

    d162 = np.load(npz_162, allow_pickle=True)
    dsw = np.load(npz_swap, allow_pickle=True)
    dgd = np.load(npz_gd, allow_pickle=True)
    for tag_n, d_obj in (("npz_162", d162), ("npz_swap", dsw), ("npz_gd", dgd)):
        assert np.array_equal(d_obj["test_idx"], test_idx), f"test_idx mismatch in {tag_n}"

    arms_data = {
        "untouched": (
            CUE._arm_item_metrics(d162["untouched__arn_diff_ab"], d162["untouched__arn_diff_ba"]),
            CUE._arm_item_metrics(dsw["arn_swap__untouched_diff_ab"], dsw["arn_swap__untouched_diff_ba"]),
        ),
        "gold": (
            CUE._arm_item_metrics(d162["gold__arn_diff_ab"], d162["gold__arn_diff_ba"]),
            CUE._arm_item_metrics(dsw["arn_swap__gold_diff_ab"], dsw["arn_swap__gold_diff_ba"]),
        ),
        "teacher_zero": (
            CUE._arm_item_metrics(d162["teacher_zero__arn_diff_ab"], d162["teacher_zero__arn_diff_ba"]),
            CUE._arm_item_metrics(dsw["arn_swap__teacher_zero_diff_ab"], dsw["arn_swap__teacher_zero_diff_ba"]),
        ),
        "gold_debiased": (
            CUE._arm_item_metrics(dgd["gold_debiased__arn_diff_ab"], dgd["gold_debiased__arn_diff_ba"]),
            CUE._arm_item_metrics(dgd["gold_debiased__arn_swap_diff_ab"], dgd["gold_debiased__arn_swap_diff_ba"]),
        ),
    }

    extra_sources = {}
    if extra_arm_name and extra_arm_npz:
        dex = np.load(extra_arm_npz, allow_pickle=True)
        assert np.array_equal(dex["test_idx"], test_idx), f"test_idx mismatch in {extra_arm_name}"
        arms_data[extra_arm_name] = (
            CUE._arm_item_metrics(dex[f"{extra_arm_name}__arn_diff_ab"], dex[f"{extra_arm_name}__arn_diff_ba"]),
            CUE._arm_item_metrics(dex[f"{extra_arm_name}__arn_swap_diff_ab"], dex[f"{extra_arm_name}__arn_swap_diff_ba"]),
        )
        extra_sources[extra_arm_name] = {"file": extra_arm_npz.name, "sha256": _sha256_file(extra_arm_npz)}

    split_tables = {}
    for part in FAR_PARTITIONS:
        p_mask = (test_cats == part)
        split_tables[part] = {}
        for half_name, h_bool in (("cue_right", True), ("cue_wrong", False)):
            mask = p_mask & (cue_right == h_bool)
            arms_out = {}
            for a_name, (rm, wm) in arms_data.items():
                arms_out[a_name] = _summarize_arm_half(rm, wm, mask, f"{part}|{half_name}|{a_name}", n_boot)

            # Paired contrasts vs untouched (and vs gold) for right_query_acc AND right_minus_wrong
            u_r = arms_data["untouched"][0]["oa_hit"].mean(axis=0)[mask]
            u_w = arms_data["untouched"][1]["oa_hit"].mean(axis=0)[mask]
            u_rmw = u_r - u_w
            g_r = arms_data["gold"][0]["oa_hit"].mean(axis=0)[mask]
            g_w = arms_data["gold"][1]["oa_hit"].mean(axis=0)[mask]
            g_rmw = g_r - g_w

            contrasts = {}
            for target_arm in [k for k in arms_data.keys() if k != "untouched"]:
                t_r = arms_data[target_arm][0]["oa_hit"].mean(axis=0)[mask]
                t_w = arms_data[target_arm][1]["oa_hit"].mean(axis=0)[mask]
                t_rmw = t_r - t_w
                contrasts[f"{target_arm}_minus_untouched"] = {
                    "right_query_order_avg": CUE._paired_boot_diff_ci(t_r, u_r, _det_seed(f"{part}|{half_name}|{target_arm}_v_u|r"), n_boot),
                    "right_minus_wrong_order_avg": CUE._paired_boot_diff_ci(t_rmw, u_rmw, _det_seed(f"{part}|{half_name}|{target_arm}_v_u|rmw"), n_boot),
                }
                if target_arm != "gold":
                    contrasts[f"{target_arm}_minus_gold"] = {
                        "right_query_order_avg": CUE._paired_boot_diff_ci(t_r, g_r, _det_seed(f"{part}|{half_name}|{target_arm}_v_g|r"), n_boot),
                        "right_minus_wrong_order_avg": CUE._paired_boot_diff_ci(t_rmw, g_rmw, _det_seed(f"{part}|{half_name}|{target_arm}_v_g|rmw"), n_boot),
                    }

            split_tables[part][half_name] = {
                "n_items": int(mask.sum()),
                "arms": arms_out,
                "paired_contrasts": contrasts,
            }

    # Mean P(A) on wrong-query prompts per partition (total + 4 partitions)
    wrong_pA_by_arm = {}
    for a_name in [k for k in ("gold_debiased", extra_arm_name, "gold", "untouched") if k and k in arms_data]:
        wm = arms_data[a_name][1]
        p_rec = {}
        for part in ("total",) + ALL_PARTITIONS:
            m = np.ones(len(test_cats), dtype=bool) if part == "total" else (test_cats == part)
            p_rec[part] = {
                "n": int(m.sum()),
                "wrong_query_mean_pA": round(float(wm["pA"][:, m].mean()), 5),
                "wrong_query_pA_per_seed": [round(float(wm["pA"][s, m].mean()), 5) for s in range(wm["pA"].shape[0])],
                "wrong_query_cd": round(float(wm["same_story"][:, m].mean()), 5),
            }
        wrong_pA_by_arm[a_name] = p_rec

    readings = {
        "gold_debiased": classify_cue_split_reading(
            split_tables["far_vs_near"]["cue_wrong"]["paired_contrasts"]["gold_debiased_minus_untouched"]["right_query_order_avg"],
            split_tables["far_vs_near"]["cue_wrong"]["paired_contrasts"]["gold_debiased_minus_untouched"]["right_minus_wrong_order_avg"],
            "gold_debiased",
        ),
    }
    if extra_arm_name and extra_arm_name in arms_data:
        readings[extra_arm_name] = classify_cue_split_reading(
            split_tables["far_vs_near"]["cue_wrong"]["paired_contrasts"][f"{extra_arm_name}_minus_untouched"]["right_query_order_avg"],
            split_tables["far_vs_near"]["cue_wrong"]["paired_contrasts"][f"{extra_arm_name}_minus_untouched"]["right_minus_wrong_order_avg"],
            extra_arm_name,
        )

    return {
        "status": "COMPLETE",
        "exploratory_only": True,
        "cpu_only_from_saved_per_item_files": True,
        "zero_arn_text_stored": True,
        "item": "Item 162 Query-Blind TF-IDF (1,2) Cue-Right vs Cue-Wrong Split (Referee Note 2026-12-01 20:15 PT Point 2)",
        "model_hf_id": "Qwen/Qwen3-0.6B-Base",
        "precision": "float32",
        "newline_prefix": True,
        "seeds": [int(s) for s in d162["seeds"]],
        "sources": {
            "npz_162": {"file": npz_162.name, "sha256": _sha256_file(npz_162)},
            "npz_swap": {"file": npz_swap.name, "sha256": _sha256_file(npz_swap)},
            "npz_gold_debiased": {"file": npz_gd.name, "sha256": _sha256_file(npz_gd)},
            **extra_sources,
        },
        "classifier_meta": clf_meta,
        "locked_readings_point2": readings,
        "cue_split_tables": split_tables,
        "wrong_query_mean_pA_per_partition": wrong_pA_by_arm,
        "script_sha256": _sha256_file(Path(__file__).resolve()),
    }


def _self_test_cpu() -> None:
    pos = {"obs": 0.25, "ci95": [0.10, 0.40], "sig_gt_0": True, "sig_lt_0": False, "excludes_zero": True}
    ns = {"obs": 0.02, "ci95": [-0.08, 0.12], "sig_gt_0": False, "sig_lt_0": False, "excludes_zero": False}
    r1 = classify_cue_split_reading(pos, pos, "gd")
    assert r1["locked_reading_by_right_query"] == "the gain reaches items the cue gets wrong" and r1["both_metrics_agree"]
    r2 = classify_cue_split_reading(ns, ns, "gd")
    assert r2["locked_reading_by_right_query"] == "the gain follows the candidate cue" and r2["both_metrics_agree"]
    print("ITEM162_TFIDF_CUE_SPLIT_SELF_TEST_OK")


def main() -> None:
    ap = argparse.ArgumentParser(description="Item 162 CPU Split by Query-Blind TF-IDF (1,2) Classifier (20:15 PT Pt 2)")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--arn-csv", type=Path, default=None)
    ap.add_argument("--npz-162", type=Path, default=None)
    ap.add_argument("--npz-swap", type=Path, default=None)
    ap.add_argument("--npz-gd", type=Path, default=None)
    ap.add_argument("--extra-arm-name", type=str, default=None)
    ap.add_argument("--extra-arm-npz", type=Path, default=None)
    ap.add_argument("--n-boot", type=int, default=10000)
    ap.add_argument("--out-json", type=Path, default=None)
    args = ap.parse_args()

    if args.self_test:
        _self_test_cpu()
        return

    t0 = time.time()
    rep = compute_cue_split_report(
        arn_csv=args.arn_csv,
        npz_162=args.npz_162,
        npz_swap=args.npz_swap,
        npz_gd=args.npz_gd,
        extra_arm_name=args.extra_arm_name,
        extra_arm_npz=args.extra_arm_npz,
        n_boot=args.n_boot,
    )
    rep["elapsed_sec"] = round(time.time() - t0, 2)
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
    print(f"[CUE_SPLIT] WROTE {args.out_json.name} sha={_sha256_file(args.out_json)[:12]}", flush=True)
    rd = rep["locked_readings_point2"]["gold_debiased"]
    print(
        f"[CUE_SPLIT] READING(gold_debiased): rq='{rd['locked_reading_by_right_query']}' "
        f"rmw='{rd['locked_reading_by_right_minus_wrong']}' agree={rd['both_metrics_agree']}",
        flush=True,
    )


if __name__ == "__main__":
    main()
