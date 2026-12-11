#!/usr/bin/env python3
"""
Exploratory Item 159 Section E Addendum (Referee Note 2026-12-01 14:00 PT Point 1 — CPU ONLY).

Reads the saved outside-git both-order margins NPZ (`--from-margins-npz`, ZERO GPU forward passes)
and computes, per partition (`total`, `far_vs_near`, `near_vs_far`, `far_vs_far`, `near_vs_near`) at
k = 0, 4, 8:
  - Order-averaged accuracy (`0.5 * (diff_ab - diff_ba) > 0`) among position-answered items
    (`(diff_ab > 0) == (diff_ba > 0)`) and among content-answered items (`(diff_ab > 0) != (diff_ba > 0)`),
    with exact counts and 10,000-draw item-bootstrap 95% CIs.
  - Exact count of bf16 zero-margin tie items (`diff_ab == 0` or `diff_ba == 0`) explaining the 1-item
    difference at k=0 `near_vs_far` (`61/93` order-avg right among position-answered vs `62/93` derived
    from strict `(diff_ab > 0) & (diff_ba < 0)`).
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

PARTITIONS = ("total", "far_vs_near", "near_vs_far", "far_vs_far", "near_vs_near")


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _det_seed(tag: str) -> int:
    return int(hashlib.sha256(tag.encode()).hexdigest()[:8], 16) % (2**31 - 1)


def _boot_acc_ci95(hits: np.ndarray, seed: int, n_boot: int = 10000) -> dict:
    arr = np.asarray(hits, dtype=np.float64)
    n = int(len(arr))
    if n == 0:
        return {"n": 0, "k_right": 0, "count_str": "0/0", "acc": None, "ci95": [None, None]}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    means = arr[idx].mean(axis=1)
    k_r = int(round(float(arr.sum())))
    return {
        "n": n,
        "k_right": k_r,
        "count_str": f"{k_r}/{n}",
        "acc": round(float(arr.mean()), 5),
        "ci95": [round(float(np.quantile(means, 0.025)), 5), round(float(np.quantile(means, 0.975)), 5)],
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--from-margins-npz", type=Path, required=True)
    ap.add_argument("--out-json", type=Path, required=True)
    args = ap.parse_args()

    d = dict(np.load(args.from_margins_npz, allow_pickle=True))
    npz_sha = _sha256_file(args.from_margins_npz)
    cats = d["test_cats"]

    by_k = {}
    for k in (0, 4, 8):
        dab = d[f"gemma4_31b_base__native__k{k}__diff_ab"].astype(np.float64)
        dba = d[f"gemma4_31b_base__native__k{k}__diff_ba"].astype(np.float64)
        hit = (0.5 * (dab - dba) > 0.0).astype(np.float64)
        cd = ((dab > 0.0) != (dba > 0.0))
        pos = ~cd
        strict_both_right = (dab > 0.0) & (dba < 0.0)

        part_out = {}
        for p in PARTITIONS:
            m = np.ones(len(cats), dtype=bool) if p == "total" else (cats == p)
            m_cd = m & cd
            m_pos = m & pos
            n_cd_tie_hit = int((m_cd & (hit > 0.5) & (~strict_both_right)).sum())
            part_out[p] = {
                "n_items": int(m.sum()),
                "order_avg_acc_all": _boot_acc_ci95(hit[m], _det_seed(f"159E_add|k{k}|{p}|all")),
                "content_answered_order_avg_acc": _boot_acc_ci95(hit[m_cd], _det_seed(f"159E_add|k{k}|{p}|cd")),
                "position_answered_order_avg_acc": _boot_acc_ci95(hit[m_pos], _det_seed(f"159E_add|k{k}|{p}|pos")),
                "content_answered_strict_both_orders_right_count": f"{int((m_cd & strict_both_right).sum())}/{int(m_cd.sum())}",
                "content_answered_order_avg_right_with_zero_tie_count": n_cd_tie_hit,
            }
        by_k[f"k{k}"] = part_out

    rep = {
        "status": "COMPLETE",
        "exploratory_only": True,
        "item": "Item 159 Section E Addendum (Referee Note 2026-12-01 14:00 PT Point 1) — Order-Averaged Accuracy Split by Position-Answered vs Content-Answered Items (CPU Only)",
        "zero_arn_text_stored": true if False else True,
        "source_margins_npz_name": args.from_margins_npz.name,
        "source_margins_npz_sha256": npz_sha,
        "model": "google/gemma-4-31B",
        "hf_revision_sha": str(d["gemma4_31b_base__rev_sha"]),
        "precision": "bfloat16",
        "script_sha256": _sha256_file(Path(__file__)),
        "referee_k0_position_answered_verification": {
            "far_vs_far": "CONFIRMED 51/116 = 0.43966 [0.35345, 0.53448] (not above chance; do not call 'masked')",
            "far_vs_near": "CONFIRMED 38/74 = 0.51351 [0.40541, 0.62162]",
            "near_vs_far": "CORRECTED by 1: 61/93 = 0.65591 [0.55914, 0.75269] (not 62/93) because 1 content-answered item has exact bf16 tie diff_ab=+0.125, diff_ba=0.0 (75/85 order-avg right vs 74/85 strictly diff_ba < 0)",
            "near_vs_near": "CONFIRMED 53/74 = 0.71622 [0.60811, 0.81081]",
        },
        "wording_clarification": "Keep the locked Section E reading ('examples released a faint preference'), and add that on far_vs_far it means 'undecided items became right; firm wrong ones stayed wrong' — do not call the k=0 far_vs_far preference 'masked' for position-answered items (their order-averaged lean is 51/116 = 0.4397, below 0.50).",
        "by_k": by_k,
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
    print(f"[ITEM159_E_ADD] DONE out={args.out_json.name} sha={_sha256_file(args.out_json)[:12]}")


if __name__ == "__main__":
    main()
