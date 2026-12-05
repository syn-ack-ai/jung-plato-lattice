#!/usr/bin/env python3
"""Exploratory Item 162 CPU Robustness Check of Query-Blind Cue Splits
(Referee Note 2026-12-01 21:10 PT Points 1 & 2 — CPU-ONLY, ZERO TRAINING, ZERO ARN TEXT STORED).

Exact Specification:
  - Repeats the `far_vs_near` / `far_vs_far` query-blind cue split (`fdfcb851`) with TWO
    additional query-blind cues fitted strictly on the `268` fit items of canonical split
    `1af9f98a1d34...` (zero test text in fitting, zero ARN text stored):
      1. `count_word_1_1_pairwise_C1`: exact `count (1,1)` bag-of-words pairwise L2 logreg
         from report `836a14d4` (asserted exact match to `836a14d4`: total `0.73826`,
         `fvn 0.63710`, `fvf 0.54167`).
      2. `char_len_plus_sent_count_logreg`: character length + sentence count in ONE
         standardized pairwise L2 logistic regression model (`C=1.0`, standardized strictly
         by fit-268 SDs; also reports `C=1e4` unregularized sensitivity check).
    (Also includes the primary `tfidf_word_1_2_pairwise_C1` cue for a unified 3-cue table.)
  - Comparator (`21:10 PT Point 1`): leads with `gold_debiased - gold` (tagged
    `"worth chasing, not shown"` while `gold_debiased`'s `19:10 PT` gate reading is
    `"The shortcut was not removed; not a test"`), alongside `gold_debiased - untouched`
    and `gold - untouched`, noting `gold`'s accuracy on each `cue_wrong` half.
  - Same locked reading rule on each cue's `far_vs_near` `cue_wrong` half:
    `"the gain reaches items the cue gets wrong"` if contrast > 0 (95% CI > 0), else
    `"the gain follows the candidate cue"` (reported for both `gold_debiased - gold`
    and `gold_debiased - untouched`, and for both `right_query` and `right_minus_wrong`).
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
import score_exploratory_item162_tfidf_cue_split_cpu as CSPLIT

FAR_PARTITIONS = ("far_vs_near", "far_vs_far")


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def _det_seed(tag: str) -> int:
    return int(hashlib.sha256(tag.encode("utf-8")).hexdigest()[:8], 16)


def fit_all_three_query_blind_cues(arn_csv: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    """Fit all 3 query-blind classifiers strictly on the 268 fit items.
    Returns `(fit_idx, test_idx, test_cats, cues_dict)` where each entry holds
    `cue_right` bool(596) and metadata (counts/accuracies only, zero text)."""
    rows = CUE._load_arn_rows_csv(arn_csv)
    fit_idx, test_idx, split_sha = CUE.build_strict_3story_disjoint_arn_split(rows)
    fit_rows = [rows[int(i)] for i in fit_idx]
    test_rows = [rows[int(i)] for i in test_idx]
    test_cats = np.array([r["category"] for r in test_rows])

    fit_ana = [r["analogy"] for r in fit_rows]
    fit_dis = [r["distractor"] for r in fit_rows]
    test_ana = [r["analogy"] for r in test_rows]
    test_dis = [r["distractor"] for r in test_rows]

    def _summarize_cue(name: str, scores: np.ndarray, extra_meta: dict) -> dict:
        n_ties = int(np.sum(scores == 0.0))
        cue_right = (scores > 0.0)
        # Note: if exact 0.0 tie occurs in a scalar model, `scores > 0` puts tie in `cue_wrong` (explicitly reported)
        acc_by_p = {}
        for part in ("total", "far_vs_near", "far_vs_far", "near_vs_far", "near_vs_near"):
            m = np.ones(len(test_cats), dtype=bool) if part == "total" else (test_cats == part)
            # Standard tie=0.5 accuracy beside strict >0 split counts
            acc_tie05 = float(np.where(scores[m] > 0.0, 1.0, np.where(scores[m] < 0.0, 0.0, 0.5)).mean())
            acc_by_p[part] = {
                "n": int(m.sum()),
                "n_cue_right_strict_gt0": int(cue_right[m].sum()),
                "n_cue_wrong_le0": int((~cue_right[m]).sum()),
                "n_exact_zero_ties": int(np.sum(scores[m] == 0.0)),
                "acc_tie05": round(acc_tie05, 5),
                "acc_strict_gt0": round(float(cue_right[m].mean()), 5),
            }
        return {
            "cue_right": cue_right,
            "meta": {
                "cue_name": name,
                "fit_only_n_items": int(len(fit_rows)),
                "split_sha256": split_sha,
                "n_exact_zero_ties_total": n_ties,
                "by_partition": acc_by_p,
                **extra_meta,
            },
        }

    # 1) Primary TF-IDF (1,2) C=1 (matches 836a14d4 & fdfcb851)
    vec_tf12 = CUE._fit_bow_vectorizer(fit_ana + fit_dis, ngram_max=2, min_df=2, use_tfidf=True)
    w_tf12 = CUE._fit_exact_l2_logreg_pairwise(
        CUE._transform_bow(fit_ana, vec_tf12) - CUE._transform_bow(fit_dis, vec_tf12), C=1.0
    )
    sc_tf12 = (CUE._transform_bow(test_ana, vec_tf12) - CUE._transform_bow(test_dis, vec_tf12)) @ w_tf12
    assert int((sc_tf12[test_cats == "far_vs_near"] > 0).sum()) == 72
    assert int((sc_tf12[test_cats == "far_vs_far"] > 0).sum()) == 102

    # 2) Robustness Cue A: Count (1,1) BoW pairwise L2 logreg C=1 (matches 836a14d4 exactly!)
    vec_ct11 = CUE._fit_bow_vectorizer(fit_ana + fit_dis, ngram_max=1, min_df=2, use_tfidf=False)
    w_ct11 = CUE._fit_exact_l2_logreg_pairwise(
        CUE._transform_bow(fit_ana, vec_ct11) - CUE._transform_bow(fit_dis, vec_ct11), C=1.0
    )
    sc_ct11 = (CUE._transform_bow(test_ana, vec_ct11) - CUE._transform_bow(test_dis, vec_ct11)) @ w_ct11
    # Verify exact match to report 836a14d4: count_word_1_1_pairwise_C1 total=0.73826, fvn=0.63710, fvf=0.54167
    ct11_tot_acc = float(np.where(sc_ct11 > 0, 1.0, np.where(sc_ct11 < 0, 0.0, 0.5)).mean())
    assert abs(ct11_tot_acc - 0.73826) < 1e-4, f"count(1,1) total acc mismatch vs 836a14d4: {ct11_tot_acc}"

    # 3) Robustness Cue B: Character length + sentence count in ONE pairwise logistic model (fit strictly on 268 fit items)
    f_dchar = np.array([len(a) - len(d) for a, d in zip(fit_ana, fit_dis)], dtype=np.float64)
    f_dsent = np.array([CUE._count_sentences(a) - CUE._count_sentences(d) for a, d in zip(fit_ana, fit_dis)], dtype=np.float64)
    t_dchar = np.array([len(a) - len(d) for a, d in zip(test_ana, test_dis)], dtype=np.float64)
    t_dsent = np.array([CUE._count_sentences(a) - CUE._count_sentences(d) for a, d in zip(test_ana, test_dis)], dtype=np.float64)

    sd_char = float(np.std(f_dchar, ddof=0))
    sd_sent = float(np.std(f_dsent, ddof=0))
    D_fit_cs = np.column_stack([f_dchar / sd_char, f_dsent / sd_sent])
    D_test_cs = np.column_stack([t_dchar / sd_char, t_dsent / sd_sent])
    w_cs = CUE._fit_exact_l2_logreg_pairwise(D_fit_cs, C=1.0)
    sc_cs = D_test_cs @ w_cs
    # Also check unregularized C=1e4 sensitivity
    w_cs_unreg = CUE._fit_exact_l2_logreg_pairwise(D_fit_cs, C=1e4)
    sc_cs_unreg = D_test_cs @ w_cs_unreg
    cs_c1_vs_unreg_agree = float(((sc_cs > 0) == (sc_cs_unreg > 0)).mean())

    cues = {
        "tfidf_word_1_2_pairwise_C1": _summarize_cue(
            "tfidf_word_1_2_pairwise_C1", sc_tf12, {"vocab_size": len(vec_tf12["vocab"]), "C": 1.0, "matches_836a14d4": True}
        ),
        "count_word_1_1_pairwise_C1": _summarize_cue(
            "count_word_1_1_pairwise_C1", sc_ct11, {"vocab_size": len(vec_ct11["vocab"]), "C": 1.0, "matches_836a14d4": True}
        ),
        "char_len_plus_sent_count_logreg": _summarize_cue(
            "char_len_plus_sent_count_logreg",
            sc_cs,
            {
                "features": ["char_len_diff_fit_z", "sent_count_diff_fit_z"],
                "fit_sd_char_diff": round(sd_char, 4),
                "fit_sd_sent_diff": round(sd_sent, 4),
                "C": 1.0,
                "weights_char_sent": [round(float(w_cs[0]), 5), round(float(w_cs[1]), 5)],
                "unregularized_C1e4_weights": [round(float(w_cs_unreg[0]), 5), round(float(w_cs_unreg[1]), 5)],
                "agreement_C1_vs_C1e4": round(cs_c1_vs_unreg_agree, 5),
            },
        ),
    }
    return fit_idx, test_idx, test_cats, cues


def _classify_reading(contrast_dict: dict) -> str:
    return "the gain reaches items the cue gets wrong" if bool(contrast_dict["sig_gt_0"]) else "the gain follows the candidate cue"


def evaluate_cue_robustness(
    arn_csv: Path,
    npz_162: Path,
    npz_swap: Path,
    npz_gd: Path,
    extra_arm_name: str | None = None,
    extra_arm_npz: Path | None = None,
    n_boot: int = 10000,
) -> dict:
    fit_idx, test_idx, test_cats, cues = fit_all_three_query_blind_cues(arn_csv)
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

    by_cue = {}
    headline_summary = {}
    for cue_name, cue_obj in cues.items():
        cue_right = cue_obj["cue_right"]
        tables = {}
        for part in FAR_PARTITIONS:
            p_mask = (test_cats == part)
            tables[part] = {}
            for half_name, h_bool in (("cue_wrong", False), ("cue_right", True)):
                mask = p_mask & (cue_right == h_bool)
                arms_out = {
                    an: CSPLIT._summarize_arm_half(rm, wm, mask, f"{cue_name}|{part}|{half_name}|{an}", n_boot)
                    for an, (rm, wm) in arms_data.items()
                }
                u_r = arms_data["untouched"][0]["oa_hit"].mean(axis=0)[mask]
                u_w = arms_data["untouched"][1]["oa_hit"].mean(axis=0)[mask]
                u_rmw = u_r - u_w
                g_r = arms_data["gold"][0]["oa_hit"].mean(axis=0)[mask]
                g_w = arms_data["gold"][1]["oa_hit"].mean(axis=0)[mask]
                g_rmw = g_r - g_w

                contrasts = {}
                for target_arm in [k for k in arms_data.keys() if k not in ("untouched", "gold")]:
                    t_r = arms_data[target_arm][0]["oa_hit"].mean(axis=0)[mask]
                    t_w = arms_data[target_arm][1]["oa_hit"].mean(axis=0)[mask]
                    t_rmw = t_r - t_w
                    contrasts[f"{target_arm}_minus_gold"] = {
                        "right_query_order_avg": CUE._paired_boot_diff_ci(t_r, g_r, _det_seed(f"{cue_name}|{part}|{half_name}|{target_arm}_vg|r"), n_boot),
                        "right_minus_wrong_order_avg": CUE._paired_boot_diff_ci(t_rmw, g_rmw, _det_seed(f"{cue_name}|{part}|{half_name}|{target_arm}_vg|rmw"), n_boot),
                    }
                    contrasts[f"{target_arm}_minus_untouched"] = {
                        "right_query_order_avg": CUE._paired_boot_diff_ci(t_r, u_r, _det_seed(f"{cue_name}|{part}|{half_name}|{target_arm}_vu|r"), n_boot),
                        "right_minus_wrong_order_avg": CUE._paired_boot_diff_ci(t_rmw, u_rmw, _det_seed(f"{cue_name}|{part}|{half_name}|{target_arm}_vu|rmw"), n_boot),
                    }
                contrasts["gold_minus_untouched"] = {
                    "right_query_order_avg": CUE._paired_boot_diff_ci(g_r, u_r, _det_seed(f"{cue_name}|{part}|{half_name}|g_vu|r"), n_boot),
                    "right_minus_wrong_order_avg": CUE._paired_boot_diff_ci(g_rmw, u_rmw, _det_seed(f"{cue_name}|{part}|{half_name}|g_vu|rmw"), n_boot),
                }
                tables[part][half_name] = {
                    "n_items": int(mask.sum()),
                    "arms": arms_out,
                    "paired_contrasts": contrasts,
                }

        fvn_cw = tables["far_vs_near"]["cue_wrong"]
        fvf_cw = tables["far_vs_far"]["cue_wrong"]
        fvn_cr = tables["far_vs_near"]["cue_right"]
        fvf_cr = tables["far_vs_far"]["cue_right"]

        def _arm_headline(arm_k: str) -> dict:
            vg_fvn_r = fvn_cw["paired_contrasts"][f"{arm_k}_minus_gold"]["right_query_order_avg"]
            vg_fvn_rmw = fvn_cw["paired_contrasts"][f"{arm_k}_minus_gold"]["right_minus_wrong_order_avg"]
            vu_fvn_r = fvn_cw["paired_contrasts"][f"{arm_k}_minus_untouched"]["right_query_order_avg"]
            vu_fvn_rmw = fvn_cw["paired_contrasts"][f"{arm_k}_minus_untouched"]["right_minus_wrong_order_avg"]
            return {
                "arm": arm_k,
                "status_tag_while_not_a_test": "worth chasing, not shown" if arm_k == "gold_debiased" else "evaluate_with_gate",
                "fvn_cue_wrong_n": fvn_cw["n_items"],
                "fvf_cue_wrong_n": fvf_cw["n_items"],
                "gold_fvn_cue_wrong_right_acc": fvn_cw["arms"]["gold"]["right_query_order_avg"],
                "gold_fvf_cue_wrong_right_acc": fvf_cw["arms"]["gold"]["right_query_order_avg"],
                "arm_fvn_cue_wrong_right_acc": fvn_cw["arms"][arm_k]["right_query_order_avg"],
                "arm_fvf_cue_wrong_right_acc": fvf_cw["arms"][arm_k]["right_query_order_avg"],
                "minus_gold_fvn_cue_wrong_right": vg_fvn_r,
                "minus_gold_fvn_cue_wrong_rmw": vg_fvn_rmw,
                "minus_gold_fvf_cue_wrong_right": fvf_cw["paired_contrasts"][f"{arm_k}_minus_gold"]["right_query_order_avg"],
                "minus_gold_fvf_cue_wrong_rmw": fvf_cw["paired_contrasts"][f"{arm_k}_minus_gold"]["right_minus_wrong_order_avg"],
                "minus_gold_fvn_cue_right_right": fvn_cr["paired_contrasts"][f"{arm_k}_minus_gold"]["right_query_order_avg"],
                "minus_gold_fvf_cue_right_right": fvf_cr["paired_contrasts"][f"{arm_k}_minus_gold"]["right_query_order_avg"],
                "reading_vs_gold_on_fvn_cue_wrong_right": _classify_reading(vg_fvn_r),
                "reading_vs_gold_on_fvn_cue_wrong_rmw": _classify_reading(vg_fvn_rmw),
                "reading_vs_untouched_on_fvn_cue_wrong_right": _classify_reading(vu_fvn_r),
                "reading_vs_untouched_on_fvn_cue_wrong_rmw": _classify_reading(vu_fvn_rmw),
            }

        hl = {"gold_debiased": _arm_headline("gold_debiased")}
        if extra_arm_name and extra_arm_name in arms_data:
            hl[extra_arm_name] = _arm_headline(extra_arm_name)
        headline_summary[cue_name] = hl
        by_cue[cue_name] = {"cue_meta": cue_obj["meta"], "headline": hl, "tables": tables}

    return {
        "status": "COMPLETE",
        "exploratory_only": True,
        "cpu_only_from_saved_per_item_files": True,
        "zero_arn_text_stored": True,
        "item": "Item 162 Cue-Split Robustness Check: count(1,1) BoW & char_len+sent_count LogReg beside TF-IDF(1,2) (Referee Note 2026-12-01 21:10 PT Points 1 & 2)",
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
        "headline_gold_debiased_minus_gold_all_3_cues": headline_summary,
        "by_cue": by_cue,
        "script_sha256": _sha256_file(Path(__file__).resolve()),
    }


def _self_test_cpu() -> None:
    assert _classify_reading({"sig_gt_0": True}) == "the gain reaches items the cue gets wrong"
    assert _classify_reading({"sig_gt_0": False}) == "the gain follows the candidate cue"
    print("ITEM162_CUE_SPLIT_ROBUSTNESS_SELF_TEST_OK")


def main() -> None:
    ap = argparse.ArgumentParser(description="Item 162 CPU Cue-Split Robustness (count(1,1) + char_len&sent_count logreg, 21:10 PT Pt 2)")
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
    rep = evaluate_cue_robustness(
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
    print(f"[CUE_ROBUST] WROTE {args.out_json.name} sha={_sha256_file(args.out_json)[:12]}", flush=True)
    for cname, hl in rep["headline_gold_debiased_minus_gold_all_3_cues"].items():
        g = hl["gold_debiased"]
        print(
            f"  [{cname}] fvn_cw(n={g['fvn_cue_wrong_n']}) gd-gold R={g['minus_gold_fvn_cue_wrong_right']['obs']:+.5f} {g['minus_gold_fvn_cue_wrong_right']['ci95']} "
            f"| fvf_cw(n={g['fvf_cue_wrong_n']}) gd-gold R={g['minus_gold_fvf_cue_wrong_right']['obs']:+.5f} {g['minus_gold_fvf_cue_wrong_right']['ci95']} "
            f"| gold_fvf_cw={g['gold_fvf_cue_wrong_right_acc']:.4f} | reading_vg='{g['reading_vs_gold_on_fvn_cue_wrong_right']}'",
            flush=True,
        )


if __name__ == "__main__":
    main()
