#!/usr/bin/env python3
"""
Exploratory CPU Evaluator — Referee Note 2026-12-01 16:50 PT Point 3:
Repeat-Run Robustness Rule for Items 162b and 162d (Log-Only Addition).

Protocol (fixed 2026-12-01 16:50 PT):
  - Leaves the 0.95 parity gate and fallback in Items 162b and 162d untouched.
  - When the 0.95 gate trips, the fallback produces TWO realizations of the comparison arm:
      * 162b: `item162_arm_b_ref` (saved) and `answers_only_same_code` (same-code)
      * 162d: `item162_arm_f_ref` (saved) and `armf_only_same_code` (same-code)
  - Computes paired item-bootstrap 95% CIs on CPU directly from the saved per-item both-orders NPZ
    for all five primary contrasts (`far_vs_far`, `far_vs_near`, `storyanalogy`, `item108d_all`,
    `item108d_adv`) plus `arn_total`:
      * treatment arm vs saved comparison realization
      * treatment arm vs same-code comparison realization
      * shuffled twin vs saved comparison realization
      * shuffled twin vs same-code comparison realization
      * treatment arm vs shuffled twin
      * repeat-vs-repeat (`same_code - saved`) on all five measures + `arn_total`
  - Rule: a contrast counts toward a locked label ONLY IF its 95% CI excludes 0 (with positive sign
    for the gain criteria) against BOTH realizations of the comparison arm; otherwise append
    `"not robust to repeat-run variation"`.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

FIVE_CONTRASTS = ("far_vs_far", "far_vs_near", "storyanalogy", "item108d_all", "item108d_adv")
ALL_MEASURES = ("arn_total",) + FIVE_CONTRASTS


def _paired_boot_diff_ci(a_vec: np.ndarray, b_vec: np.ndarray, seed: int, n_boot: int = 10000) -> dict:
    """Exact match to `S0._paired_boot_diff_ci` (pure NumPy, zero torch dependency)."""
    d = np.asarray(a_vec, dtype=np.float64) - np.asarray(b_vec, dtype=np.float64)
    n = len(d)
    obs = float(d.mean())
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    boots = d[idx].mean(axis=1)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    se = float(np.std(boots, ddof=1))
    return {
        "n_items": int(n),
        "obs": round(obs, 5),
        "se_boot": round(se, 5),
        "mde_80pct_alpha05": round(2.8 * se, 5),
        "ci95": [round(float(lo), 5), round(float(hi), 5)],
        "sig_gt_0": bool(lo > 0.0),
        "sig_lt_0": bool(hi < 0.0),
        "excludes_zero": bool(lo > 0.0 or hi < 0.0),
    }


def _det_seed(tag: str) -> int:
    return int.from_bytes(hashlib.sha256(tag.encode("utf-8")).digest()[:4], "little")


def _sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _order_avg_hits_from_npz(d: dict, arm_key: str) -> dict[str, np.ndarray]:
    """Mean across seeds of order-averaged item hits (`0.5*(diff_ab - diff_ba) > 0`)."""
    out = {}
    for sk in ("arn", "sa", "h108"):
        ab = np.asarray(d[f"{arm_key}__{sk}_diff_ab"], dtype=np.float64)
        ba = np.asarray(d[f"{arm_key}__{sk}_diff_ba"], dtype=np.float64)
        margins = 0.5 * (ab - ba)
        hits = (margins > 0.0).astype(np.float64)
        out[sk] = hits.mean(axis=0) if hits.ndim == 2 else hits
    return out


def _paired_six(hits_a: dict[str, np.ndarray], hits_b: dict[str, np.ndarray], test_cats: np.ndarray, is_adv: np.ndarray, tag: str) -> dict:
    return {
        "arn_total": _paired_boot_diff_ci(hits_a["arn"], hits_b["arn"], _det_seed(f"rr|{tag}|tot")),
        "far_vs_far": _paired_boot_diff_ci(hits_a["arn"][test_cats == "far_vs_far"], hits_b["arn"][test_cats == "far_vs_far"], _det_seed(f"rr|{tag}|fvf")),
        "far_vs_near": _paired_boot_diff_ci(hits_a["arn"][test_cats == "far_vs_near"], hits_b["arn"][test_cats == "far_vs_near"], _det_seed(f"rr|{tag}|fvn")),
        "storyanalogy": _paired_boot_diff_ci(hits_a["sa"], hits_b["sa"], _det_seed(f"rr|{tag}|sa")),
        "item108d_all": _paired_boot_diff_ci(hits_a["h108"], hits_b["h108"], _det_seed(f"rr|{tag}|108a")),
        "item108d_adv": _paired_boot_diff_ci(hits_a["h108"][is_adv], hits_b["h108"][is_adv], _det_seed(f"rr|{tag}|108v")),
    }


def _classify_four_way(pos_label: str, real_vs_comp_flags: dict[str, bool], real_vs_shuf_flags: dict[str, bool], shuf_vs_comp_flags: dict[str, bool], nll_dmg: bool) -> str:
    far_vs_b = bool(real_vs_comp_flags["far_vs_far"] or real_vs_comp_flags["far_vs_near"])
    far_vs_s = bool(real_vs_shuf_flags["far_vs_far"] or real_vs_shuf_flags["far_vs_near"])
    xfer_vs_b = bool(real_vs_comp_flags["storyanalogy"] or real_vs_comp_flags["item108d_all"] or real_vs_comp_flags["item108d_adv"])
    xfer_vs_s = bool(real_vs_shuf_flags["storyanalogy"] or real_vs_shuf_flags["item108d_all"] or real_vs_shuf_flags["item108d_adv"])
    shuf_beats_b = bool(
        (shuf_vs_comp_flags["far_vs_far"] or shuf_vs_comp_flags["far_vs_near"])
        and (shuf_vs_comp_flags["storyanalogy"] or shuf_vs_comp_flags["item108d_all"] or shuf_vs_comp_flags["item108d_adv"])
    )
    cleared_any = any(real_vs_comp_flags[k] for k in FIVE_CONTRASTS)
    if far_vs_b and far_vs_s and xfer_vs_b and xfer_vs_s and (not nll_dmg):
        return pos_label
    if far_vs_b and xfer_vs_b and shuf_beats_b and (not (far_vs_s and xfer_vs_s)) and (not nll_dmg):
        return "an extra state loss helps, content does not matter"
    if not cleared_any:
        return "no added effect shown"
    return "mixed, not classified"


def apply_repeat_run_rule(
    pos_label: str,
    real_vs_saved: dict,
    real_vs_same: dict,
    real_vs_shuf: dict,
    shuf_vs_saved: dict,
    shuf_vs_same: dict,
    nll_dmg: bool,
) -> dict:
    """Apply Referee Note 16:50 PT Point 3 repeat-run robustness rule."""
    f_saved = {k: bool(real_vs_saved[k]["sig_gt_0"]) for k in FIVE_CONTRASTS}
    f_same = {k: bool(real_vs_same[k]["sig_gt_0"]) for k in FIVE_CONTRASTS}
    f_both = {k: bool(f_saved[k] and f_same[k]) for k in FIVE_CONTRASTS}
    f_shuf = {k: bool(real_vs_shuf[k]["sig_gt_0"]) for k in FIVE_CONTRASTS}
    s_saved = {k: bool(shuf_vs_saved[k]["sig_gt_0"]) for k in FIVE_CONTRASTS}
    s_same = {k: bool(shuf_vs_same[k]["sig_gt_0"]) for k in FIVE_CONTRASTS}
    s_both = {k: bool(s_saved[k] and s_same[k]) for k in FIVE_CONTRASTS}

    # Track any contrast where CI excludes 0 (in either direction) against one realization only
    divergent_gt0 = [k for k in FIVE_CONTRASTS if f_saved[k] != f_same[k]]
    divergent_excl0 = [
        k for k in FIVE_CONTRASTS
        if bool(real_vs_saved[k]["excludes_zero"]) != bool(real_vs_same[k]["excludes_zero"])
    ]
    label_vs_saved = _classify_four_way(pos_label, f_saved, f_shuf, s_saved, nll_dmg)
    label_vs_same = _classify_four_way(pos_label, f_same, f_shuf, s_same, nll_dmg)
    label_both = _classify_four_way(pos_label, f_both, f_shuf, s_both, nll_dmg)

    not_robust = bool(divergent_gt0 or divergent_excl0 or (label_vs_saved != label_vs_same) or (label_both != label_vs_same))
    final_label = f"{label_both}; not robust to repeat-run variation" if not_robust else label_both
    return {
        "label_vs_saved_only": label_vs_saved,
        "label_vs_same_code_only": label_vs_same,
        "label_requiring_both_realizations": label_both,
        "divergent_sig_gt_0_contrasts": divergent_gt0,
        "divergent_excludes_zero_contrasts": divergent_excl0,
        "not_robust_to_repeat_run_variation": not_robust,
        "final_qualified_reading": final_label,
        "cleared_both_realizations": [k for k in FIVE_CONTRASTS if f_both[k]],
        "cleared_saved_only": [k for k in FIVE_CONTRASTS if f_saved[k]],
        "cleared_same_code_only": [k for k in FIVE_CONTRASTS if f_same[k]],
    }


def _self_test() -> None:
    def _mk(sig_gt: bool, sig_lt: bool = False):
        return {"obs": 0.05 if sig_gt else 0.0, "ci95": [0.01, 0.09] if sig_gt else [-0.02, 0.02], "sig_gt_0": sig_gt, "sig_lt_0": sig_lt, "excludes_zero": sig_gt or sig_lt}

    base_zero = {k: _mk(False) for k in FIVE_CONTRASTS}
    pos_both = dict(base_zero, far_vs_far=_mk(True), storyanalogy=_mk(True))
    pos_one = dict(base_zero, far_vs_far=_mk(True))

    # Case 1: Robust positive across both realizations
    r1 = apply_repeat_run_rule("donor states help at the answer", pos_both, pos_both, pos_both, base_zero, base_zero, False)
    assert r1["final_qualified_reading"] == "donor states help at the answer", r1
    assert r1["not_robust_to_repeat_run_variation"] is False

    # Case 2: Clears against same-code only, not saved -> appends "not robust to repeat-run variation"
    r2 = apply_repeat_run_rule("donor states help at the answer", pos_one, pos_both, pos_both, base_zero, base_zero, False)
    assert "not robust to repeat-run variation" in r2["final_qualified_reading"], r2
    assert r2["label_requiring_both_realizations"] == "mixed, not classified", r2
    assert r2["divergent_sig_gt_0_contrasts"] == ["storyanalogy"], r2

    # Case 3: Clean null against both realizations
    r3 = apply_repeat_run_rule("donor states help at the answer", base_zero, base_zero, base_zero, base_zero, base_zero, False)
    assert r3["final_qualified_reading"] == "no added effect shown", r3
    assert r3["not_robust_to_repeat_run_variation"] is False
    print("ITEM162BD_REPEAT_RUN_RULE_SELF_TEST_OK")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--item-kind", choices=("162b", "162d"), default=None)
    ap.add_argument("--report-json", type=Path, default=None)
    ap.add_argument("--per-item-npz", type=Path, default=None)
    ap.add_argument("--out-json", type=Path, default=None)
    args = ap.parse_args()

    if args.self_test:
        _self_test()
        return

    assert args.item_kind and args.report_json and args.per_item_npz and args.out_json
    rep = json.loads(args.report_json.read_text(encoding="utf-8"))
    npz = dict(np.load(args.per_item_npz, allow_pickle=True))
    test_cats = np.asarray(npz["test_cats"])
    is_adv = np.asarray(npz["h108_is_adv"]).astype(bool)

    if args.item_kind == "162b":
        saved_k, same_k = "item162_arm_b_ref", "answers_only_same_code"
        real_k, shuf_k = "answers_plus_donor", "answers_plus_donor_shuffled"
        pos_label = "donor states help at the answer"
        nll_dmg = bool(rep["section_B_contrasts"]["nll_damage_detected"])
    else:
        saved_k, same_k = "item162_arm_f_ref", "armf_only_same_code"
        real_k, shuf_k = "armf_plus_donor", "armf_plus_donor_shuffled"
        pos_label = "shape adds content through a label-free tie"
        nll_dmg = bool(rep["point3b_contrasts"]["nll_damage_detected"])

    gate_tripped = f"{same_k}__arn_diff_ab" in npz
    h_saved = _order_avg_hits_from_npz(npz, saved_k)
    h_real = _order_avg_hits_from_npz(npz, real_k)
    h_shuf = _order_avg_hits_from_npz(npz, shuf_k)

    out = {
        "status": "COMPLETE",
        "item_kind": args.item_kind,
        "report_json_sha256": _sha256_file(args.report_json),
        "per_item_npz_sha256": _sha256_file(args.per_item_npz),
        "script_sha256": _sha256_file(Path(__file__)),
        "parity_gate_tripped_two_realizations_present": gate_tripped,
        "saved_comparison_key": saved_k,
        "same_code_comparison_key": same_k if gate_tripped else None,
        "real_vs_saved": _paired_six(h_real, h_saved, test_cats, is_adv, f"{args.item_kind}|real_vs_saved"),
        "real_vs_shuf": _paired_six(h_real, h_shuf, test_cats, is_adv, f"{args.item_kind}|real_vs_shuf"),
        "shuf_vs_saved": _paired_six(h_shuf, h_saved, test_cats, is_adv, f"{args.item_kind}|shuf_vs_saved"),
    }

    if gate_tripped:
        h_same = _order_avg_hits_from_npz(npz, same_k)
        out["real_vs_same_code"] = _paired_six(h_real, h_same, test_cats, is_adv, f"{args.item_kind}|real_vs_same")
        out["shuf_vs_same_code"] = _paired_six(h_shuf, h_same, test_cats, is_adv, f"{args.item_kind}|shuf_vs_same")
        out["repeat_vs_repeat_same_minus_saved"] = _paired_six(h_same, h_saved, test_cats, is_adv, f"{args.item_kind}|same_vs_saved")
        out["repeat_run_rule_verdict"] = apply_repeat_run_rule(
            pos_label,
            out["real_vs_saved"],
            out["real_vs_same_code"],
            out["real_vs_shuf"],
            out["shuf_vs_saved"],
            out["shuf_vs_same_code"],
            nll_dmg,
        )
        print(f"[REPEAT_RUN:{args.item_kind}] gate_tripped=True | final='{out['repeat_run_rule_verdict']['final_qualified_reading']}'")
        for m in ALL_MEASURES:
            c = out["repeat_vs_repeat_same_minus_saved"][m]
            print(f"  repeat_vs_repeat ({same_k} - {saved_k}) {m:14s}: {c['obs']:+.5f} [{c['ci95'][0]:+.5f}, {c['ci95'][1]:+.5f}] excl0={c['excludes_zero']}")
    else:
        print(f"[REPEAT_RUN:{args.item_kind}] gate_tripped=False (single comparison realization `{saved_k}`; rule not triggered)")

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
