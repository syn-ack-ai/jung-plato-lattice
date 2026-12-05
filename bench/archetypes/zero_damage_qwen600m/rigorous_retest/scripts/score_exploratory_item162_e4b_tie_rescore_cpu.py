#!/usr/bin/env python3
"""Exploratory Item 162 / 162b / 162d E4B Exact-Tie Audit & Tie=0.5 Rescore Companion (CPU ONLY).

Implements Referee Note 2026-12-02 05:40 PT Point 1a:
  - Strictly CPU-only from the 6 saved outside-git per-item NPZs:
      * item162_e4b_per_item_orders_local.npz       (6162011d...)
      * item162_e4b_query_swap_per_item_local.npz   (a3376c40...)
      * item162b_e4b_per_item_orders_local.npz      (454451d5...)
      * item162b_e4b_query_swap_per_item_local.npz  (04e08f8b...)
      * item162d_e4b_per_item_orders_local.npz      (fa34512e...)
      * item162d_e4b_query_swap_per_item_local.npz  (0b0781f8...)
  - Reports exact-tie shares (`diff == 0.0` per-prompt and `0.5*(diff_ab - diff_ba) == 0.0`
    order-averaged), `P(A)_strict`, `P(B)_strict`, `P(A)_tie0p5`, and rescored accuracy /
    `right - wrong` with exact ties counted as `0.5` beside the original strict (`> 0`)
    scores for every E4B arm (Item 162, 162b, and 162d) and partition (ARN, StoryAnalogy,
    and Item 108d).
  - Does NOT alter any committed report; writes a standalone companion JSON report.
  - Zero ARN / StoryAnalogy text stored.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np

PARTITIONS = ("total", "far_vs_near", "far_vs_far", "near_vs_far", "near_vs_near")


def _sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _det_seed(tag: str) -> int:
    return int(hashlib.sha256(tag.encode("utf-8")).hexdigest()[:8], 16)


def _paired_boot_ci(a: np.ndarray, b: np.ndarray, seed: int, n_boot: int = 10000) -> dict:
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    assert a.shape == b.shape and a.ndim == 1
    d = a - b
    n = int(len(d))
    obs = float(d.mean())
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    means = d[idx].mean(axis=1)
    lo, hi = np.quantile(means, [0.025, 0.975])
    se = float(means.std(ddof=1))
    return {
        "n_items": n,
        "obs": round(obs, 5),
        "se_boot": round(se, 5),
        "ci95": [round(float(lo), 5), round(float(hi), 5)],
        "sig_gt_0": bool(lo > 0.0),
        "sig_lt_0": bool(hi < 0.0),
        "excludes_zero": bool(lo > 0.0 or hi < 0.0),
    }


def compute_pair_arrays(diff_ab: np.ndarray, diff_ba: np.ndarray) -> dict[str, np.ndarray]:
    """Compute per-item seed-averaged strict & tie-0.5 arrays from (S, N) or (N,) diffs."""
    ab = np.asarray(diff_ab, dtype=np.float64)
    ba = np.asarray(diff_ba, dtype=np.float64)
    if ab.ndim == 1:
        ab = ab[None, :]
        ba = ba[None, :]
    assert ab.shape == ba.shape and ab.ndim == 2

    oa_margin = 0.5 * (ab - ba)
    ab_tie = (ab == 0.0).astype(np.float64)
    ba_tie = (ba == 0.0).astype(np.float64)
    oa_tie = (oa_margin == 0.0).astype(np.float64)
    pp_tie = 0.5 * (ab_tie + ba_tie)

    strict_pp = 0.5 * ((ab > 0.0).astype(np.float64) + (ba < 0.0).astype(np.float64))
    strict_oa = (oa_margin > 0.0).astype(np.float64)

    tie05_pp = 0.5 * (
        (ab > 0.0).astype(np.float64)
        + 0.5 * ab_tie
        + (ba < 0.0).astype(np.float64)
        + 0.5 * ba_tie
    )
    tie05_oa = (oa_margin > 0.0).astype(np.float64) + 0.5 * oa_tie

    pA_strict = 0.5 * ((ab > 0.0).astype(np.float64) + (ba > 0.0).astype(np.float64))
    pB_strict = 0.5 * ((ab < 0.0).astype(np.float64) + (ba < 0.0).astype(np.float64))
    pA_tie05 = pA_strict + 0.5 * pp_tie
    strict_cd = ((ab > 0.0) != (ba > 0.0)).astype(np.float64)
    strict_cd_nonzero = (((ab > 0.0) & (ba < 0.0)) | ((ab < 0.0) & (ba > 0.0))).astype(np.float64)

    # Seed-mean per item (shape [N])
    return {
        "strict_pp": strict_pp.mean(axis=0),
        "strict_oa": strict_oa.mean(axis=0),
        "tie05_pp": tie05_pp.mean(axis=0),
        "tie05_oa": tie05_oa.mean(axis=0),
        "pp_tie_share": pp_tie.mean(axis=0),
        "oa_tie_share": oa_tie.mean(axis=0),
        "both_orders_exact_tie_share": ((ab == 0.0) & (ba == 0.0)).astype(np.float64).mean(axis=0),
        "pA_strict": pA_strict.mean(axis=0),
        "pB_strict": pB_strict.mean(axis=0),
        "pA_tie05": pA_tie05.mean(axis=0),
        "strict_cd": strict_cd.mean(axis=0),
        "strict_cd_nonzero": strict_cd_nonzero.mean(axis=0),
    }


def summarize_mask(arrs: dict[str, np.ndarray], mask: np.ndarray) -> dict:
    m = np.asarray(mask, dtype=bool)
    n = int(m.sum())
    pA_s = float(arrs["pA_strict"][m].mean())
    pB_s = float(arrs["pB_strict"][m].mean())
    pp_t = float(arrs["pp_tie_share"][m].mean())
    assert abs((pA_s + pB_s + pp_t) - 1.0) < 1e-9, f"Sum check failed: {pA_s}+{pB_s}+{pp_t}"
    return {
        "n": n,
        "strict_order_avg": round(float(arrs["strict_oa"][m].mean()), 5),
        "strict_per_prompt": round(float(arrs["strict_pp"][m].mean()), 5),
        "tie05_order_avg": round(float(arrs["tie05_oa"][m].mean()), 5),
        "tie05_per_prompt": round(float(arrs["tie05_pp"][m].mean()), 5),
        "pp_exact_tie_share": round(pp_t, 5),
        "oa_exact_tie_share": round(float(arrs["oa_tie_share"][m].mean()), 5),
        "both_orders_exact_tie_share": round(float(arrs["both_orders_exact_tie_share"][m].mean()), 5),
        "pA_strict": round(pA_s, 5),
        "pB_strict": round(pB_s, 5),
        "pA_tie05": round(float(arrs["pA_tie05"][m].mean()), 5),
        "strict_cd": round(float(arrs["strict_cd"][m].mean()), 5),
        "strict_cd_nonzero": round(float(arrs["strict_cd_nonzero"][m].mean()), 5),
    }


def summarize_right_and_wrong(
    norm_ab: np.ndarray,
    norm_ba: np.ndarray,
    swap_ab: np.ndarray | None,
    swap_ba: np.ndarray | None,
    masks: dict[str, np.ndarray],
    tag_prefix: str,
    n_boot: int = 10000,
) -> dict:
    r_arr = compute_pair_arrays(norm_ab, norm_ba)
    w_arr = compute_pair_arrays(swap_ab, swap_ba) if (swap_ab is not None and swap_ba is not None) else None
    out = {}
    for pname, m in masks.items():
        rec = {"right": summarize_mask(r_arr, m)}
        if w_arr is not None:
            rec["wrong"] = summarize_mask(w_arr, m)
            rec["rmw_strict_order_avg"] = _paired_boot_ci(
                r_arr["strict_oa"][m], w_arr["strict_oa"][m], _det_seed(f"{tag_prefix}|{pname}|s_oa"), n_boot=n_boot
            )
            rec["rmw_tie05_order_avg"] = _paired_boot_ci(
                r_arr["tie05_oa"][m], w_arr["tie05_oa"][m], _det_seed(f"{tag_prefix}|{pname}|t_oa"), n_boot=n_boot
            )
            rec["rmw_strict_per_prompt"] = _paired_boot_ci(
                r_arr["strict_pp"][m], w_arr["strict_pp"][m], _det_seed(f"{tag_prefix}|{pname}|s_pp"), n_boot=n_boot
            )
            rec["rmw_tie05_per_prompt"] = _paired_boot_ci(
                r_arr["tie05_pp"][m], w_arr["tie05_pp"][m], _det_seed(f"{tag_prefix}|{pname}|t_pp"), n_boot=n_boot
            )
        out[pname] = rec
    return out


def _extract_arm_names(npz_obj) -> list[str]:
    arms = []
    for k in sorted(npz_obj.files):
        if k.endswith("__arn_diff_ab"):
            arms.append(k[: -len("__arn_diff_ab")])
    return arms


def _self_test() -> None:
    # 1) Exact 50/50 ties everywhere (e.g. bf16 ce = ln 2)
    z = np.zeros((3, 20), dtype=np.float32)
    az = compute_pair_arrays(z, z)
    sz = summarize_mask(az, np.ones(20, dtype=bool))
    assert sz["pp_exact_tie_share"] == 1.0
    assert sz["oa_exact_tie_share"] == 1.0
    assert sz["strict_per_prompt"] == 0.0 and sz["strict_order_avg"] == 0.0
    assert sz["tie05_per_prompt"] == 0.5 and sz["tie05_order_avg"] == 0.5
    assert sz["pA_strict"] == 0.0 and sz["pB_strict"] == 0.0 and sz["pA_tie05"] == 0.5

    # 2) Constant "B" everywhere (diff_ab = -1, diff_ba = -1): scores 0.5 per-prompt even strictly!
    nb = np.full((3, 20), -1.0, dtype=np.float32)
    ab = compute_pair_arrays(nb, nb)
    sb = summarize_mask(ab, np.ones(20, dtype=bool))
    assert sb["pp_exact_tie_share"] == 0.0 and sb["oa_exact_tie_share"] == 1.0
    assert sb["strict_per_prompt"] == 0.5 and sb["strict_order_avg"] == 0.0
    assert sb["tie05_per_prompt"] == 0.5 and sb["tie05_order_avg"] == 0.5
    assert sb["pA_strict"] == 0.0 and sb["pB_strict"] == 1.0

    # 3) Constant "A" everywhere (diff_ab = +1, diff_ba = +1)
    na = np.full((3, 20), +1.0, dtype=np.float32)
    aa = compute_pair_arrays(na, na)
    sa = summarize_mask(aa, np.ones(20, dtype=bool))
    assert sa["pp_exact_tie_share"] == 0.0 and sa["oa_exact_tie_share"] == 1.0
    assert sa["strict_per_prompt"] == 0.5 and sa["tie05_per_prompt"] == 0.5 and sa["tie05_order_avg"] == 0.5
    assert sa["pA_strict"] == 1.0 and sa["pB_strict"] == 0.0

    # 4) Perfect content answering (diff_ab = +1, diff_ba = -1)
    ap = compute_pair_arrays(na, nb)
    sp = summarize_mask(ap, np.ones(20, dtype=bool))
    assert sp["pp_exact_tie_share"] == 0.0 and sp["oa_exact_tie_share"] == 0.0
    assert sp["strict_per_prompt"] == 1.0 and sp["strict_order_avg"] == 1.0
    assert sp["tie05_per_prompt"] == 1.0 and sp["tie05_order_avg"] == 1.0
    assert sp["pA_strict"] == 0.5 and sp["pB_strict"] == 0.5
    print("ITEM162_E4B_TIE_RESCORE_SELF_TEST_OK")


def main() -> None:
    ap = argparse.ArgumentParser(description="CPU-only exact-tie audit & tie=0.5 rescore for E4B Item 162, 162b, 162d")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--npz-162", type=Path)
    ap.add_argument("--npz-162-swap", type=Path)
    ap.add_argument("--npz-162b", type=Path)
    ap.add_argument("--npz-162b-swap", type=Path)
    ap.add_argument("--npz-162d", type=Path)
    ap.add_argument("--npz-162d-swap", type=Path)
    ap.add_argument("--out-json", type=Path)
    ap.add_argument("--n-boot", type=int, default=10000)
    args = ap.parse_args()

    if args.self_test:
        _self_test()
        return

    t0 = time.time()
    sources = {
        "item162": (args.npz_162, args.npz_162_swap),
        "item162b": (args.npz_162b, args.npz_162b_swap),
        "item162d": (args.npz_162d, args.npz_162d_swap),
    }
    source_hashes = {}
    suites_out = {}

    for suite_name, (norm_p, swap_p) in sources.items():
        if norm_p is None:
            continue
        source_hashes[f"{suite_name}_norm"] = {"name": norm_p.name, "sha256": _sha256_file(norm_p)}
        d_norm = np.load(norm_p, allow_pickle=True)
        d_swap = None
        if swap_p is not None and swap_p.exists():
            source_hashes[f"{suite_name}_swap"] = {"name": swap_p.name, "sha256": _sha256_file(swap_p)}
            d_swap = np.load(swap_p, allow_pickle=True)

        cats = np.array([str(x) for x in d_norm["test_cats"]])
        arn_masks = {"total": np.ones(len(cats), dtype=bool)}
        for p in ("far_vs_near", "far_vs_far", "near_vs_far", "near_vs_near"):
            arn_masks[p] = (cats == p)

        h108_is_adv = np.asarray(d_norm["h108_is_adv"], dtype=bool)
        h108_masks = {"all": np.ones(len(h108_is_adv), dtype=bool), "adv": h108_is_adv}

        suite_arms = {}
        for arm in _extract_arm_names(d_norm):
            # ARN
            sab = d_swap[f"arn_swap__{arm}_diff_ab"] if (d_swap is not None and f"arn_swap__{arm}_diff_ab" in d_swap) else None
            sba = d_swap[f"arn_swap__{arm}_diff_ba"] if (d_swap is not None and f"arn_swap__{arm}_diff_ba" in d_swap) else None
            arn_res = summarize_right_and_wrong(
                d_norm[f"{arm}__arn_diff_ab"],
                d_norm[f"{arm}__arn_diff_ba"],
                sab,
                sba,
                arn_masks,
                f"{suite_name}|{arm}|arn",
                n_boot=args.n_boot,
            )

            # StoryAnalogy (optional if an arm omits SA in that suite's NPZ)
            sa_res = None
            if f"{arm}__sa_diff_ab" in d_norm and f"{arm}__sa_diff_ba" in d_norm:
                sa_ab = d_norm[f"{arm}__sa_diff_ab"]
                sa_ba = d_norm[f"{arm}__sa_diff_ba"]
                sa_sab = d_swap[f"sa_swap__{arm}_diff_ab"] if (d_swap is not None and f"sa_swap__{arm}_diff_ab" in d_swap) else None
                sa_sba = d_swap[f"sa_swap__{arm}_diff_ba"] if (d_swap is not None and f"sa_swap__{arm}_diff_ba" in d_swap) else None
                sa_n = int(sa_ab.shape[-1])
                sa_res = summarize_right_and_wrong(
                    sa_ab,
                    sa_ba,
                    sa_sab,
                    sa_sba,
                    {"all_360": np.ones(sa_n, dtype=bool)},
                    f"{suite_name}|{arm}|sa",
                    n_boot=args.n_boot,
                )["all_360"]

            # Item 108d (optional)
            h_res = None
            if f"{arm}__h108_diff_ab" in d_norm and f"{arm}__h108_diff_ba" in d_norm:
                h_ab = d_norm[f"{arm}__h108_diff_ab"]
                h_ba = d_norm[f"{arm}__h108_diff_ba"]
                h_arr = compute_pair_arrays(h_ab, h_ba)
                h_res = {k: summarize_mask(h_arr, m) for k, m in h108_masks.items()}

            suite_arms[arm] = {
                "arn": arn_res,
                "storyanalogy_360": sa_res,
                "item108d": h_res,
            }
            tot_r = arn_res["total"]["right"]
            print(
                f"[{suite_name:8s}:{arm:38s}] ARN tot: strict_oa={tot_r['strict_order_avg']:.4f} tie05_oa={tot_r['tie05_order_avg']:.4f} "
                f"| strict_pp={tot_r['strict_per_prompt']:.4f} tie05_pp={tot_r['tie05_per_prompt']:.4f} "
                f"| pA={tot_r['pA_strict']:.4f} pB={tot_r['pB_strict']:.4f} pp_tie={tot_r['pp_exact_tie_share']:.4f} oa_tie={tot_r['oa_exact_tie_share']:.4f}",
                flush=True,
            )

        suites_out[suite_name] = suite_arms

    # Explicit Item 162d tie-0.5 diagnostic summary
    d162d_summary = {}
    if "item162d" in suites_out:
        for arm in ("item162_arm_f_ref", "armf_plus_donor", "armf_plus_donor_shuffled"):
            if arm in suites_out["item162d"]:
                a = suites_out["item162d"][arm]
                d162d_summary[arm] = {
                    "arn_total_pp_exact_tie_share": a["arn"]["total"]["right"]["pp_exact_tie_share"],
                    "arn_total_oa_exact_tie_share": a["arn"]["total"]["right"]["oa_exact_tie_share"],
                    "arn_total_tie05_order_avg": a["arn"]["total"]["right"]["tie05_order_avg"],
                    "arn_total_tie05_per_prompt": a["arn"]["total"]["right"]["tie05_per_prompt"],
                    "sa_pp_exact_tie_share": a["storyanalogy_360"]["right"]["pp_exact_tie_share"],
                    "sa_tie05_order_avg": a["storyanalogy_360"]["right"]["tie05_order_avg"],
                    "item108d_all_pp_exact_tie_share": a["item108d"]["all"]["pp_exact_tie_share"],
                    "item108d_all_tie05_order_avg": a["item108d"]["all"]["tie05_order_avg"],
                }

    rep = {
        "status": "COMPLETE",
        "exploratory_only": True,
        "cpu_only_from_saved_per_item_files": True,
        "zero_arn_or_storyanalogy_text_stored": True,
        "item": "Item 162 / 162b / 162d E4B Exact-Tie Share Audit & Tie=0.5 Rescore Companion (Referee Note 2026-12-02 05:40 PT Point 1a)",
        "model_hf_id": "google/gemma-4-E4B",
        "precision": "bfloat16",
        "newline_prefix": False,
        "item162d_corrected_reading": "the arm outputs 50/50; not a test",
        "tie_scoring_rule_note": (
            "Original scoring used strict inequalities (diff_ab > 0, diff_ba < 0, 0.5*(diff_ab - diff_ba) > 0), "
            "counting exact bf16 ties (diff == 0.0) as 0. This companion report leaves committed reports unchanged "
            "and reports exact-tie shares alongside P(A)_strict, P(B)_strict, and tie=0.5 rescored accuracies."
        ),
        "source_npz_sha256s": source_hashes,
        "item162d_tie_summary": d162d_summary,
        "suites": suites_out,
        "script_sha256": _sha256_file(Path(__file__).resolve()),
        "elapsed_sec": round(time.time() - t0, 2),
    }

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
    print(f"[TIE_RESCORE] WROTE {args.out_json.name} sha256={_sha256_file(args.out_json)[:12]} elapsed={rep['elapsed_sec']}s", flush=True)


if __name__ == "__main__":
    main()
