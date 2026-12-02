#!/usr/bin/env python3
"""Exploratory Item 162 Addendum (Referee Note 2026-12-01 18:30 PT Point 3, CPU-only, NO training):
Check whether the `gold` arm's gain on ARN is tied to proverbs seen in the 268 fit items.

Inputs:
  - `arn_dataset.csv` (1,095 rows; one item-level `proverb` per row, 175 unique proverbs)
  - Saved per-item both-orders NPZ from `Item 162` (`item162_qwen06b_per_item_orders_local.npz`
    or `item162_e4b_per_item_orders_local.npz`)

Outputs (ZERO ARN proverb or story text stored):
  3a. Exact proverb counts:
      - Unique proverbs in total (1,095), in the 268 fit items, and in the 596 test items
        (both `strip().lower()` and punctuation-stripped alphanumeric normalization).
      - Test items whose item-level proverb occurs in any fit item (`proverb_seen` vs
        `proverb_unseen`), overall and by each of the 4 ARN partitions.
      - Bonus diagnostic: whether a test item's `distractor` story appears as `query` or
        `analogy` under a fit proverb elsewhere in the 1,095-row CSV (separate from item proverb).
  3b. For `untouched`, `gold`, `teacher_zero`, and `shuffled` across all saved seeds:
      - `order_avg_acc`, `P(A)`, `content_answered_share`, `per_prompt_acc` on test items
        split into `proverb_seen` and `proverb_unseen`, per partition and total.
      - `gold - untouched` difference (`order_avg_acc` and `per_prompt_acc`) with paired
        item-bootstrap 95% CI (B=10,000, deterministic seed) in each half.
      - `seen - unseen` gap of `(gold - untouched)` with two-sample item-bootstrap 95% CI
        when both halves are non-empty.
      - Fixed reading on `far_vs_near` per Referee Note 2026-12-01 18:30 PT Point 3:
          * `"too few unseen items to tell"` if `n_unseen(far_vs_near) < 25`
            (with proposed proverb-disjoint split counts, NO training);
          * `"the gain carries to unseen proverbs"` if `gold - untouched > 0` on
            `proverb_unseen` `far_vs_near` with paired 95% CI strictly above 0;
          * `"the gain is tied to seen proverbs"` if `gold - untouched` is clear of 0 on
            `proverb_seen` `far_vs_near` AND the `seen - unseen` gap is clear of 0;
          * otherwise `"inconclusive (unseen CI includes 0 and seen-tied gate not met)"`.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import time
from pathlib import Path

import numpy as np

PARTITIONS = ("far_vs_far", "far_vs_near", "near_vs_far", "near_vs_near")
TARGET_ARMS = ("untouched", "gold", "teacher_zero", "shuffled")
EXPECTED_SPLIT_SHA256 = "1af9f98a1d349a3231b2d13aff613662d9d80310f2edaba8c36bd8e93397c153"


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _det_seed(tag: str) -> int:
    return int(hashlib.sha256(tag.encode("utf-8")).hexdigest()[:8], 16)


def _norm_alnum(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", s.strip().lower()).strip()


def _load_arn_rows_csv(arn_csv: Path) -> list[dict]:
    """Load ARN CSV with exact column mapping used in I150/I156/I162 (zero text ever written out)."""
    rows = []
    with arn_csv.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        for r in reader:
            q = (r["query_narrative"] or "").strip()
            c1 = (r["first_choice"] or "").strip()
            c2 = (r["second_choice"] or "").strip()
            ca = str(r["correct_answer"]).strip()
            assert ca in ("1", "2"), f"Unexpected correct_answer: {ca!r}"
            ana, dis = (c1, c2) if ca == "1" else (c2, c1)
            al = (r["analogy_level"] or "").strip().lower()
            ds = (r["distractor_similarity"] or "").strip().lower()
            assert al in ("far", "near"), f"Unexpected analogy_level: {al!r}"
            assert ds in ("high", "low"), f"Unexpected distractor_similarity: {ds!r}"
            cat = f"{al}_vs_{'near' if ds == 'high' else 'far'}"
            rows.append({
                "proverb": (r["proverb"] or "").strip(),
                "query": q,
                "analogy": ana,
                "distractor": dis,
                "category": cat,
            })
    return rows


def build_strict_3story_disjoint_arn_split(
    rows: list[dict],
    target_fit_frac: float = 0.25,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Exact reproduction of `I156.build_strict_3story_disjoint_arn_split` (pure stdlib + numpy)."""
    N = len(rows)
    assert N == 1095, f"Expected 1095 ARN rows, got {N}"
    by_prov: dict[str, list[int]] = {}
    for i, r in enumerate(rows):
        pv = r["proverb"].strip().lower()
        by_prov.setdefault(pv, []).append(i)
    provs = sorted(by_prov.keys(), key=lambda p: hashlib.sha256(f"strict3story|{p}".encode()).hexdigest())
    k_fit = max(1, int(round(len(provs) * target_fit_frac)))
    fit_idx = sorted(i for p in provs[:k_fit] for i in by_prov[p])
    fit_stories = set()
    for i in fit_idx:
        for col in ("query", "analogy", "distractor"):
            fit_stories.add(rows[i][col].strip().lower())

    test_idx = []
    for p in provs[k_fit:]:
        for i in by_prov[p]:
            if all(rows[i][col].strip().lower() not in fit_stories for col in ("query", "analogy", "distractor")):
                test_idx.append(i)
    test_idx.sort()

    test_stories = {rows[i][col].strip().lower() for i in test_idx for col in ("query", "analogy", "distractor")}
    assert len(fit_stories & test_stories) == 0, "3-story leakage detected!"
    fit_provs = {rows[i]["proverb"].strip().lower() for i in fit_idx}
    test_provs = {rows[i]["proverb"].strip().lower() for i in test_idx}
    assert len(fit_provs & test_provs) == 0, "Proverb leakage detected!"

    split_sha = hashlib.sha256(
        (",".join(map(str, fit_idx)) + "|" + ",".join(map(str, test_idx))).encode()
    ).hexdigest()
    meta = {
        "rule": "strict_zero_3story_overlap_between_fit_and_test",
        "n_total": N,
        "n_fit": len(fit_idx),
        "n_test_strict_disjoint": len(test_idx),
        "n_dropped_cross_cut": N - len(fit_idx) - len(test_idx),
        "fit_by_partition": {p: sum(1 for i in fit_idx if rows[i]["category"] == p) for p in PARTITIONS},
        "test_by_partition": {p: sum(1 for i in test_idx if rows[i]["category"] == p) for p in PARTITIONS},
        "zero_3story_overlap_verified": True,
        "zero_item_proverb_overlap_verified": len(fit_provs & test_provs) == 0,
        "split_sha256": split_sha,
    }
    return np.array(fit_idx, dtype=np.int32), np.array(test_idx, dtype=np.int32), meta


def _paired_boot_diff_ci(
    a: np.ndarray,
    b: np.ndarray,
    seed: int,
    n_boot: int = 10000,
) -> dict:
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    assert a.shape == b.shape
    n = int(a.shape[0])
    if n == 0:
        return {"n_items": 0, "obs": None, "se_boot": None, "ci95": None, "sig_gt_0": False, "sig_lt_0": False, "excludes_zero": False}
    diff = a - b
    obs = float(diff.mean())
    if n == 1:
        return {"n_items": 1, "obs": round(obs, 5), "se_boot": 0.0, "ci95": [round(obs, 5), round(obs, 5)], "sig_gt_0": obs > 0.0, "sig_lt_0": obs < 0.0, "excludes_zero": obs != 0.0}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    boots = diff[idx].mean(axis=1)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    se = float(boots.std(ddof=1))
    return {
        "n_items": n,
        "obs": round(obs, 5),
        "se_boot": round(se, 5),
        "ci95": [round(float(lo), 5), round(float(hi), 5)],
        "sig_gt_0": bool(lo > 0.0),
        "sig_lt_0": bool(hi < 0.0),
        "excludes_zero": bool(lo > 0.0 or hi < 0.0),
    }


def _two_sample_boot_gap_ci(
    diff_seen: np.ndarray,
    diff_unseen: np.ndarray,
    seed: int,
    n_boot: int = 10000,
) -> dict:
    s = np.asarray(diff_seen, dtype=np.float64)
    u = np.asarray(diff_unseen, dtype=np.float64)
    ns, nu = int(s.shape[0]), int(u.shape[0])
    if ns == 0 or nu == 0:
        return {
            "n_seen": ns,
            "n_unseen": nu,
            "obs": None,
            "se_boot": None,
            "ci95": None,
            "sig_gt_0": False,
            "sig_lt_0": False,
            "excludes_zero": False,
        }
    obs = float(s.mean() - u.mean())
    rng = np.random.default_rng(seed)
    idx_s = rng.integers(0, ns, size=(n_boot, ns))
    idx_u = rng.integers(0, nu, size=(n_boot, nu))
    boots = s[idx_s].mean(axis=1) - u[idx_u].mean(axis=1)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    se = float(boots.std(ddof=1))
    return {
        "n_seen": ns,
        "n_unseen": nu,
        "obs": round(obs, 5),
        "se_boot": round(se, 5),
        "ci95": [round(float(lo), 5), round(float(hi), 5)],
        "sig_gt_0": bool(lo > 0.0),
        "sig_lt_0": bool(hi < 0.0),
        "excludes_zero": bool(lo > 0.0 or hi < 0.0),
    }


def _arm_item_metrics(diff_ab: np.ndarray, diff_ba: np.ndarray) -> dict[str, np.ndarray]:
    """Convert `[S, N]` or `[N]` order-1/order-2 logit margins (`A - B`) to per-seed per-item arrays
    matching `I162` lines 358-396 identically."""
    ab = np.asarray(diff_ab, dtype=np.float64)
    ba = np.asarray(diff_ba, dtype=np.float64)
    if ab.ndim == 1:
        ab = ab[None, :]
        ba = ba[None, :]
    m_ord1 = ab
    m_ord2 = -ba
    oa_margin = 0.5 * (m_ord1 + m_ord2)
    oa_hit = (oa_margin > 0.0).astype(np.float64)
    same_story = ((ab > 0.0) != (ba > 0.0)).astype(np.float64)
    pp_hit = 0.5 * ((ab > 0.0).astype(np.float64) + (ba < 0.0).astype(np.float64))
    pA = 0.5 * ((ab > 0.0).astype(np.float64) + (ba > 0.0).astype(np.float64))
    return {
        "oa_hit": oa_hit,         # [S, N]
        "pp_hit": pp_hit,         # [S, N]
        "pA": pA,                 # [S, N]
        "same_story": same_story, # [S, N]
    }


def _summarize_subset(m: dict[str, np.ndarray], mask: np.ndarray) -> dict:
    n = int(mask.sum())
    if n == 0:
        return {
            "n": 0,
            "order_avg_acc": None,
            "pA": None,
            "content_answered_share": None,
            "per_prompt_acc": None,
        }
    return {
        "n": n,
        "order_avg_acc": round(float(m["oa_hit"][:, mask].mean()), 5),
        "pA": round(float(m["pA"][:, mask].mean()), 5),
        "content_answered_share": round(float(m["same_story"][:, mask].mean()), 5),
        "per_prompt_acc": round(float(m["pp_hit"][:, mask].mean()), 5),
    }


def decide_far_vs_near_reading(
    n_seen_fvn: int,
    n_unseen_fvn: int,
    gold_minus_untouched_seen_oa: dict,
    gold_minus_untouched_unseen_oa: dict,
    seen_minus_unseen_gap_oa: dict,
) -> dict:
    """Exact fixed reading rule from Referee Note 2026-12-01 18:30 PT Point 3 on `far_vs_near`."""
    if n_unseen_fvn < 25:
        reading = "too few unseen items to tell"
    elif gold_minus_untouched_unseen_oa["sig_gt_0"]:
        reading = "the gain carries to unseen proverbs"
    elif (
        n_seen_fvn > 0
        and gold_minus_untouched_seen_oa["sig_gt_0"]
        and seen_minus_unseen_gap_oa["sig_gt_0"]
    ):
        reading = "the gain is tied to seen proverbs"
    else:
        reading = "inconclusive (unseen CI includes 0 and seen-tied gate not met)"
    return {
        "partition": "far_vs_near",
        "n_proverb_seen": n_seen_fvn,
        "n_proverb_unseen": n_unseen_fvn,
        "gold_minus_untouched_seen_oa": gold_minus_untouched_seen_oa,
        "gold_minus_untouched_unseen_oa": gold_minus_untouched_unseen_oa,
        "seen_minus_unseen_gap_oa": seen_minus_unseen_gap_oa,
        "locked_reading": reading,
    }


def score_proverb_overlap(
    arn_csv: Path,
    npz_path: Path,
    student_label: str,
    report_sha256: str | None = None,
    n_boot: int = 10000,
) -> dict:
    t0 = time.time()
    rows = _load_arn_rows_csv(arn_csv)
    fit_idx, test_idx, split_meta = build_strict_3story_disjoint_arn_split(rows)
    assert split_meta["split_sha256"] == EXPECTED_SPLIT_SHA256, (
        f"Split SHA mismatch: got {split_meta['split_sha256']}, expected {EXPECTED_SPLIT_SHA256}"
    )

    npz = np.load(npz_path, allow_pickle=True)
    npz_test_idx = npz["test_idx"].astype(np.int32)
    assert np.array_equal(test_idx, npz_test_idx), "NPZ test_idx does not match canonical strict_3story split!"
    test_cats = np.array([str(x) for x in npz["test_cats"]])
    for pos, ridx in enumerate(test_idx):
        assert rows[int(ridx)]["category"] == test_cats[pos], f"Category mismatch at pos {pos}"
    seeds = [int(s) for s in npz["seeds"]]

    # Point 3a: proverb overlap counts (exact strip().lower() AND alnum-normalized)
    all_provs_exact = {r["proverb"].strip().lower() for r in rows}
    fit_provs_exact = {rows[int(i)]["proverb"].strip().lower() for i in fit_idx}
    test_provs_exact = {rows[int(i)]["proverb"].strip().lower() for i in test_idx}

    all_provs_alnum = {_norm_alnum(r["proverb"]) for r in rows}
    fit_provs_alnum = {_norm_alnum(rows[int(i)]["proverb"]) for i in fit_idx}
    test_provs_alnum = {_norm_alnum(rows[int(i)]["proverb"]) for i in test_idx}

    seen_mask_exact = np.array([rows[int(i)]["proverb"].strip().lower() in fit_provs_exact for i in test_idx], dtype=bool)
    seen_mask_alnum = np.array([_norm_alnum(rows[int(i)]["proverb"]) in fit_provs_alnum for i in test_idx], dtype=bool)

    # Secondary diagnostic (distinct from item-level proverb): does the distractor story belong
    # to any fit proverb elsewhere in the 1,095-row CSV? (Note: strict 3-story disjointness
    # already guarantees the distractor story itself never appeared in any fit item.)
    story_to_provs: dict[str, set[str]] = {}
    for r in rows:
        pv = r["proverb"].strip().lower()
        story_to_provs.setdefault(r["query"].strip().lower(), set()).add(pv)
        story_to_provs.setdefault(r["analogy"].strip().lower(), set()).add(pv)
    dist_proverb_in_fit_mask = np.array([
        bool(story_to_provs.get(rows[int(i)]["distractor"].strip().lower(), set()) & fit_provs_exact)
        for i in test_idx
    ], dtype=bool)

    def _counts_by_part(mask: np.ndarray) -> dict:
        out = {
            "total": {
                "n_total": int(len(mask)),
                "n_proverb_seen": int(mask.sum()),
                "n_proverb_unseen": int((~mask).sum()),
            }
        }
        for p in PARTITIONS:
            pm = test_cats == p
            out[p] = {
                "n_total": int(pm.sum()),
                "n_proverb_seen": int((pm & mask).sum()),
                "n_proverb_unseen": int((pm & (~mask)).sum()),
            }
        return out

    point3a = {
        "n_arn_total_rows": len(rows),
        "unique_proverbs_exact_lower": {
            "total_1095": len(all_provs_exact),
            "fit_268": len(fit_provs_exact),
            "test_596": len(test_provs_exact),
            "fit_intersect_test": len(fit_provs_exact & test_provs_exact),
        },
        "unique_proverbs_alnum_norm": {
            "total_1095": len(all_provs_alnum),
            "fit_268": len(fit_provs_alnum),
            "test_596": len(test_provs_alnum),
            "fit_intersect_test": len(fit_provs_alnum & test_provs_alnum),
        },
        "test_items_by_item_proverb_seen_exact": _counts_by_part(seen_mask_exact),
        "test_items_by_item_proverb_seen_alnum": _counts_by_part(seen_mask_alnum),
        "structural_explanation": (
            "I156.build_strict_3story_disjoint_arn_split partitions the 175 unique proverbs "
            "first (44 fit proverbs vs 131 held-out proverbs) and enforces assert len(fit_provs & test_provs) == 0 "
            "BEFORE filtering out cross-cut story overlaps. Hence 0/596 test items share an item-level proverb "
            "with any fit item (596/596 test items are proverb-unseen under both exact and alnum normalization)."
        ),
        "secondary_diagnostic_distractor_proverb_in_fit_elsewhere": {
            "note": (
                "Even though 0/596 test items share an item-level proverb OR any of the 3 stories with any fit item, "
                "this checks whether a test item's distractor story is associated with a fit proverb elsewhere in the 1,095-row CSV."
            ),
            "counts": _counts_by_part(dist_proverb_in_fit_mask),
        },
    }

    # Point 3b: per-arm metrics & gold-minus-untouched CIs on proverb_seen vs proverb_unseen
    arm_metrics: dict[str, dict[str, np.ndarray]] = {}
    for arm in TARGET_ARMS:
        k_ab, k_ba = f"{arm}__arn_diff_ab", f"{arm}__arn_diff_ba"
        assert k_ab in npz and k_ba in npz, f"Missing keys {k_ab}/{k_ba} in {npz_path}"
        arm_metrics[arm] = _arm_item_metrics(npz[k_ab], npz[k_ba])

    # Per-item seed-averaged vectors for paired item bootstrap (exact I162 convention)
    gold_oa_item = arm_metrics["gold"]["oa_hit"].mean(axis=0)
    unt_oa_item = arm_metrics["untouched"]["oa_hit"].mean(axis=0)
    gold_pp_item = arm_metrics["gold"]["pp_hit"].mean(axis=0)
    unt_pp_item = arm_metrics["untouched"]["pp_hit"].mean(axis=0)

    def _build_split_table(seen_mask: np.ndarray, tag_prefix: str) -> dict:
        table = {}
        for part in ("total",) + PARTITIONS:
            pm = np.ones(len(test_cats), dtype=bool) if part == "total" else (test_cats == part)
            m_seen = pm & seen_mask
            m_unseen = pm & (~seen_mask)
            part_entry = {
                "n_proverb_seen": int(m_seen.sum()),
                "n_proverb_unseen": int(m_unseen.sum()),
                "arms": {},
                "gold_minus_untouched": {
                    "proverb_seen_order_avg": _paired_boot_diff_ci(
                        gold_oa_item[m_seen], unt_oa_item[m_seen],
                        _det_seed(f"{tag_prefix}|{part}|seen|oa"), n_boot=n_boot,
                    ),
                    "proverb_unseen_order_avg": _paired_boot_diff_ci(
                        gold_oa_item[m_unseen], unt_oa_item[m_unseen],
                        _det_seed(f"{tag_prefix}|{part}|unseen|oa"), n_boot=n_boot,
                    ),
                    "seen_minus_unseen_gap_order_avg": _two_sample_boot_gap_ci(
                        gold_oa_item[m_seen] - unt_oa_item[m_seen],
                        gold_oa_item[m_unseen] - unt_oa_item[m_unseen],
                        _det_seed(f"{tag_prefix}|{part}|gap|oa"), n_boot=n_boot,
                    ),
                    "proverb_seen_per_prompt": _paired_boot_diff_ci(
                        gold_pp_item[m_seen], unt_pp_item[m_seen],
                        _det_seed(f"{tag_prefix}|{part}|seen|pp"), n_boot=n_boot,
                    ),
                    "proverb_unseen_per_prompt": _paired_boot_diff_ci(
                        gold_pp_item[m_unseen], unt_pp_item[m_unseen],
                        _det_seed(f"{tag_prefix}|{part}|unseen|pp"), n_boot=n_boot,
                    ),
                },
            }
            for arm in TARGET_ARMS:
                part_entry["arms"][arm] = {
                    "proverb_seen": _summarize_subset(arm_metrics[arm], m_seen),
                    "proverb_unseen": _summarize_subset(arm_metrics[arm], m_unseen),
                }
            table[part] = part_entry
        return table

    table_item_proverb = _build_split_table(seen_mask_exact, f"162_prov|{student_label}|item")
    fvn = table_item_proverb["far_vs_near"]
    reading_fvn = decide_far_vs_near_reading(
        n_seen_fvn=fvn["n_proverb_seen"],
        n_unseen_fvn=fvn["n_proverb_unseen"],
        gold_minus_untouched_seen_oa=fvn["gold_minus_untouched"]["proverb_seen_order_avg"],
        gold_minus_untouched_unseen_oa=fvn["gold_minus_untouched"]["proverb_unseen_order_avg"],
        seen_minus_unseen_gap_oa=fvn["gold_minus_untouched"]["seen_minus_unseen_gap_order_avg"],
    )

    # Also compute the secondary distractor-proverb-in-fit sensitivity table (clearly labelled secondary!)
    table_dist_diag = _build_split_table(dist_proverb_in_fit_mask, f"162_prov|{student_label}|dist_diag")

    return {
        "status": "COMPLETE",
        "exploratory_only": True,
        "item": (
            "Item 162 Addendum (Referee Note 2026-12-01 18:30 PT Point 3, CPU-only, NO training): "
            f"Proverb-Seen vs Proverb-Unseen Split on {student_label}"
        ),
        "student_label": student_label,
        "seeds": seeds,
        "n_seeds": len(seeds),
        "n_boot": n_boot,
        "zero_arn_text_stored": True,
        "source_per_item_orders_npz_name": npz_path.name,
        "source_per_item_orders_npz_sha256": _sha256_file(npz_path),
        "source_item162_report_sha256": report_sha256,
        "arn_csv_sha256": _sha256_file(arn_csv),
        "strict_3story_split": split_meta,
        "point3a_proverb_overlap_counts": point3a,
        "point3b_proverb_seen_vs_unseen_item_proverb": table_item_proverb,
        "point3b_far_vs_near_locked_reading": reading_fvn,
        "secondary_diagnostic_distractor_proverb_overlap_split": table_dist_diag,
        "script_sha256": _sha256_file(Path(__file__).resolve()),
        "elapsed_sec": round(time.time() - t0, 3),
    }


def _run_self_test() -> None:
    # Synthetic verification of all 3 reading branches + exact metric calculation
    rng = np.random.default_rng(12345)
    ab_u = np.full((1, 40), 1.0)
    ba_u = np.full((1, 40), 1.0)  # always picks A -> pA=1.0, cd=0.0, pp=0.5, oa=0.0 (margin=0 -> hit=0)
    mu = _arm_item_metrics(ab_u, ba_u)
    assert np.all(mu["pA"] == 1.0)
    assert np.all(mu["same_story"] == 0.0)
    assert np.all(mu["pp_hit"] == 0.5)
    assert np.all(mu["oa_hit"] == 0.0)

    ab_g = np.full((5, 40), 2.0)
    ba_g = np.full((5, 40), -2.0)  # always picks correct story in both orders
    mg = _arm_item_metrics(ab_g, ba_g)
    assert np.all(mg["pA"] == 0.5)
    assert np.all(mg["same_story"] == 1.0)
    assert np.all(mg["pp_hit"] == 1.0)
    assert np.all(mg["oa_hit"] == 1.0)

    # Branch 1: too few unseen (< 25)
    c_u = _paired_boot_diff_ci(np.ones(20), np.zeros(20), seed=1, n_boot=500)
    c_s = _paired_boot_diff_ci(np.ones(20), np.zeros(20), seed=2, n_boot=500)
    g_su = _two_sample_boot_gap_ci(np.ones(20), np.ones(20), seed=3, n_boot=500)
    r1 = decide_far_vs_near_reading(20, 20, c_s, c_u, g_su)
    assert r1["locked_reading"] == "too few unseen items to tell"

    # Branch 2: carries to unseen proverbs (n_unseen >= 25, unseen CI > 0)
    c_u2 = _paired_boot_diff_ci(np.ones(40), np.zeros(40), seed=4, n_boot=500)
    c_s2 = _paired_boot_diff_ci(np.array([]), np.array([]), seed=5, n_boot=500)
    g_su2 = _two_sample_boot_gap_ci(np.array([]), np.ones(40), seed=6, n_boot=500)
    r2 = decide_far_vs_near_reading(0, 40, c_s2, c_u2, g_su2)
    assert r2["locked_reading"] == "the gain carries to unseen proverbs"

    # Branch 3: tied to seen proverbs (unseen flat, seen > 0, seen - unseen > 0)
    u_zero = rng.choice([0.0, 1.0], size=40)
    c_u3 = _paired_boot_diff_ci(u_zero, u_zero, seed=7, n_boot=500)
    c_s3 = _paired_boot_diff_ci(np.ones(40), np.zeros(40), seed=8, n_boot=500)
    g_su3 = _two_sample_boot_gap_ci(np.ones(40), np.zeros(40), seed=9, n_boot=500)
    r3 = decide_far_vs_near_reading(40, 40, c_s3, c_u3, g_su3)
    assert r3["locked_reading"] == "the gain is tied to seen proverbs"

    print("ITEM162_PROVERB_OVERLAP_CPU_SELF_TEST_OK")


def main() -> None:
    ap = argparse.ArgumentParser(description="Item 162 Proverb-Seen vs Proverb-Unseen CPU Addendum")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--arn-csv", type=Path, default=None)
    ap.add_argument("--per-item-npz", type=Path, default=None)
    ap.add_argument("--student-label", type=str, default="Qwen3-0.6B-Base")
    ap.add_argument("--source-report-sha256", type=str, default=None)
    ap.add_argument("--out-json", type=Path, default=None)
    ap.add_argument("--n-boot", type=int, default=10000)
    args = ap.parse_args()

    if args.self_test:
        _run_self_test()
        return

    assert args.arn_csv is not None and args.arn_csv.exists(), f"Missing --arn-csv: {args.arn_csv}"
    assert args.per_item_npz is not None and args.per_item_npz.exists(), f"Missing --per-item-npz: {args.per_item_npz}"
    rep = score_proverb_overlap(
        arn_csv=args.arn_csv,
        npz_path=args.per_item_npz,
        student_label=args.student_label,
        report_sha256=args.source_report_sha256,
        n_boot=args.n_boot,
    )
    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
        print(f"[ITEM162_PROVERB] WROTE {args.out_json} sha256={_sha256_file(args.out_json)[:12]}")
    print(f"[ITEM162_PROVERB] locked_reading(far_vs_near)='{rep['point3b_far_vs_near_locked_reading']['locked_reading']}'")
    p3a = rep["point3a_proverb_overlap_counts"]
    print(f"[ITEM162_PROVERB] unique_provs exact={p3a['unique_proverbs_exact_lower']} alnum={p3a['unique_proverbs_alnum_norm']}")
    for part in ("total",) + PARTITIONS:
        row = rep["point3b_proverb_seen_vs_unseen_item_proverb"][part]
        gu = row["gold_minus_untouched"]["proverb_unseen_order_avg"]
        print(
            f"  {part:12s}: seen={row['n_proverb_seen']:3d} unseen={row['n_proverb_unseen']:3d} | "
            f"gold-unt(unseen oa)={gu['obs']} {gu['ci95']} sig_gt0={gu['sig_gt_0']}"
        )


if __name__ == "__main__":
    main()
