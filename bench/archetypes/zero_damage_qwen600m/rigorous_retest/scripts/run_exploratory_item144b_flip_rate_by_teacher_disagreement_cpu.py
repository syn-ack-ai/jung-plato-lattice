#!/usr/bin/env python3
"""
Exploratory Item 144b (Referee Addition, 2026-11-30) — Flip Rate by Teacher Disagreement (CPU-Only).

STATUS: EXPLORATORY_UNREGISTERED (Referee's own addition; pre-committed BEFORE running; CPU-only on exact
same inputs as Item 144: Stage 0 per-item vectors + saved ARN census teacher choices; zero ARN text stored
in repo/JSON/logs; stdout emits allow-listed `[ITEM144B ...]` lines only).

Protocol (144b.a-d):
  - Scope: `T1, T1s, T2, T2s` at `x4` and `x16`, BOTH passes (`120c_frozen` and `120d_trainable`), raw format.
  - (a) Stratify the 1,095 ARN items into 8 strata by `(partition [4], base_right [right=1, wrong=0])`,
        eliminating flip-direction confounding (within every stratum, every flip has identical direction).
  - (b) Within each stratum, partition items into 4 mutually exclusive cells:
        `only_gemma_differs` (`g != b & q == b`), `only_qwen_differs` (`g == b & q != b`),
        `both_differ` (`g != b & q != b`), `neither_differs` (`g == b & q == b`).
  - (c) Report per-cell student flip rate pooled over seeds, plus the stratum-weighted difference
        `flip_rate(only_gemma_differs) - flip_rate(only_qwen_differs)` with 10k item-bootstrap 95% CIs:
        primary weighting = Cochran-Mantel-Haenszel (`w_k = n_g * n_q / (n_g + n_q)`, optimal variance
        across strata with small cells), alongside stratum-size (`w_k = n_k`) and disagree-count
        (`w_k = n_g + n_q`) weighting sensitivities, PLUS zero-tie-excluded sensitivity (`g_margin != 0 & q_margin != 0`).
  - (d) Reading per `(pass, dose)`: `"teacher-specific copying"` iff stratum-weighted diff is strictly > 0 for
        `T1` (95% CI > 0), at or below 0 for `T2` (with CI reported; strict `T2 ci95[1] <= 0` and non-positive
        `T2 obs <= 0 & ci95[0] <= 0` both reported), and near zero for `T1s`/`T2s` (CI includes 0, |obs| <= 0.02);
        otherwise `"no item-level copying shown"`.
"""
import argparse
import hashlib
import json
from pathlib import Path
import time
import zlib

import numpy as np

ARMS = ("T1", "T1s", "T2", "T2s")
DOSES = ("x4", "x16")
PARTITIONS = ("far_vs_near", "near_vs_far", "far_vs_far", "near_vs_near")
CELL_NAMES = ("only_gemma_differs", "only_qwen_differs", "both_differ", "neither_differs")


def _det_seed(tag: str) -> int:
    return int(zlib.crc32(tag.encode("utf-8")) & 0x7FFFFFFF)


def _sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def _cell_ids(b: np.ndarray, g: np.ndarray, q: np.ndarray) -> np.ndarray:
    """Return 0=only_gemma, 1=only_qwen, 2=both, 3=neither per item."""
    gd = (g != b)
    qd = (q != b)
    cid = np.full(len(b), 3, dtype=np.int32)
    cid[gd & (~qd)] = 0
    cid[(~gd) & qd] = 1
    cid[gd & qd] = 2
    return cid


def _stratum_ids(arn_cats: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, list[str]]:
    names = []
    sid = np.full(len(b), -1, dtype=np.int32)
    idx = 0
    for p in PARTITIONS:
        for br in (1, 0):
            names.append(f"{p}__base_{'right' if br == 1 else 'wrong'}")
            sid[(arn_cats == p) & (b == br)] = idx
            idx += 1
    assert np.all(sid >= 0)
    return sid, names


def _analyze_arm(
    arm_h: np.ndarray,
    base_h: np.ndarray,
    g_h: np.ndarray,
    q_h: np.ndarray,
    arn_cats: np.ndarray,
    valid_mask: np.ndarray,
    seed_tag: str,
    n_boot: int = 10000,
) -> dict:
    vm = valid_mask
    ah = arm_h[:, vm]
    b = base_h[vm]
    g = g_h[vm]
    q = q_h[vm]
    cats = arn_cats[vm]
    n_seeds, n_items = ah.shape
    f_i = (ah != b[None, :]).mean(axis=0).astype(np.float64)  # per-item seed-pooled flip rate

    sid, snames = _stratum_ids(cats, b)
    cid = _cell_ids(b, g, q)
    n_strata = len(snames)

    # Observed per-stratum, per-cell stats
    strata_out = {}
    obs_ng = np.zeros(n_strata, dtype=np.float64)
    obs_nq = np.zeros(n_strata, dtype=np.float64)
    obs_nk = np.zeros(n_strata, dtype=np.float64)
    obs_rg = np.full(n_strata, np.nan, dtype=np.float64)
    obs_rq = np.full(n_strata, np.nan, dtype=np.float64)

    for k in range(n_strata):
        mk = (sid == k)
        obs_nk[k] = float(mk.sum())
        c_out = {}
        for ci, cname in enumerate(CELL_NAMES):
            mc = mk & (cid == ci)
            cnt = int(mc.sum())
            rate = float(f_i[mc].mean()) if cnt > 0 else None
            c_out[cname] = {"n_items": cnt, "flip_rate_pooled": round(rate, 5) if rate is not None else None}
            if ci == 0:
                obs_ng[k] = float(cnt)
                if cnt > 0:
                    obs_rg[k] = rate
            elif ci == 1:
                obs_nq[k] = float(cnt)
                if cnt > 0:
                    obs_rq[k] = rate
        diff_k = (obs_rg[k] - obs_rq[k]) if (obs_ng[k] > 0 and obs_nq[k] > 0) else None
        strata_out[snames[k]] = {
            "n_items": int(obs_nk[k]),
            "cells": c_out,
            "diff_only_gemma_minus_only_qwen": round(float(diff_k), 5) if diff_k is not None else None,
        }

    # Three stratum weighting schemes over valid strata (obs_ng > 0 & obs_nq > 0)
    ok_k = (obs_ng > 0) & (obs_nq > 0)
    weights_map = {
        "cmh_harmonic_primary": np.where(ok_k, (obs_ng * obs_nq) / np.maximum(1.0, obs_ng + obs_nq), 0.0),
        "stratum_size_nk": np.where(ok_k, obs_nk, 0.0),
        "disagree_count_ng_plus_nq": np.where(ok_k, obs_ng + obs_nq, 0.0),
    }

    # Pre-build indicator matrices (n_strata, n_items) for ultra-fast vectorized 10k item-bootstrap
    G_mat = np.zeros((n_strata, n_items), dtype=np.float64)
    Q_mat = np.zeros((n_strata, n_items), dtype=np.float64)
    Gf_mat = np.zeros((n_strata, n_items), dtype=np.float64)
    Qf_mat = np.zeros((n_strata, n_items), dtype=np.float64)
    for k in range(n_strata):
        mg = (sid == k) & (cid == 0)
        mq = (sid == k) & (cid == 1)
        G_mat[k, mg] = 1.0
        Q_mat[k, mq] = 1.0
        Gf_mat[k, mg] = f_i[mg]
        Qf_mat[k, mq] = f_i[mq]

    # Pooled cell flip rates across all 1,095 items (unstratified reference)
    pooled_cells = {}
    for ci, cname in enumerate(CELL_NAMES):
        mc = (cid == ci)
        pooled_cells[cname] = {
            "n_items": int(mc.sum()),
            "flip_rate_pooled": round(float(f_i[mc].mean()), 5) if mc.sum() > 0 else None,
        }

    # Vectorized 10k item bootstrap (chunked to keep peak memory tiny)
    rng = np.random.default_rng(_det_seed(f"144b|{seed_tag}"))
    boot_res = {wk: np.empty(n_boot, dtype=np.float64) for wk in weights_map}
    chunk = 500
    for st in range(0, n_boot, chunk):
        B = min(chunk, n_boot - st)
        idx = rng.integers(0, n_items, size=(B, n_items))
        # Count occurrences of each item per bootstrap draw: (B, n_items)
        # Use bincount-style matrix via np.add.at or flat bincount
        offsets = (np.arange(B, dtype=np.int64) * n_items)[:, None]
        counts = np.bincount((idx + offsets).ravel(), minlength=B * n_items).reshape(B, n_items).astype(np.float64)
        # (B, n_strata)
        b_ng = counts @ G_mat.T
        b_nq = counts @ Q_mat.T
        b_fg = counts @ Gf_mat.T
        b_fq = counts @ Qf_mat.T
        valid_b = (b_ng > 0) & (b_nq > 0)
        b_diff = np.where(valid_b, (b_fg / np.maximum(1.0, b_ng)) - (b_fq / np.maximum(1.0, b_nq)), 0.0)
        for wk, w_fixed in weights_map.items():
            # Use fixed observed stratum weights renormalized over strata present in draw
            w_eff = np.where(valid_b, w_fixed[None, :], 0.0)
            w_sum = w_eff.sum(axis=1)
            boot_res[wk][st : st + B] = np.where(w_sum > 0, (w_eff * b_diff).sum(axis=1) / np.maximum(1e-12, w_sum), np.nan)

    weighted_summary = {}
    for wk, w_fixed in weights_map.items():
        w_sum = float(w_fixed.sum())
        obs_d = float((w_fixed[ok_k] * (obs_rg[ok_k] - obs_rq[ok_k])).sum() / w_sum) if w_sum > 0 else None
        bv = boot_res[wk]
        bv = bv[~np.isnan(bv)]
        lo, hi = np.percentile(bv, [2.5, 97.5]) if len(bv) > 0 else (np.nan, np.nan)
        weighted_summary[wk] = {
            "n_valid_strata": int(ok_k.sum()),
            "obs": round(obs_d, 5) if obs_d is not None else None,
            "ci95": [round(float(lo), 5), round(float(hi), 5)] if len(bv) > 0 else [None, None],
            "sig_gt_0": bool(lo > 0.0) if len(bv) > 0 else False,
            "sig_lt_0": bool(hi < 0.0) if len(bv) > 0 else False,
            "excludes_zero": bool(lo > 0.0 or hi < 0.0) if len(bv) > 0 else False,
        }

    return {
        "n_items": int(n_items),
        "mean_flip_rate_overall": round(float(f_i.mean()), 5),
        "pooled_unstratified_cells": pooled_cells,
        "stratum_weighted_only_gemma_minus_only_qwen": weighted_summary,
        "strata": strata_out,
    }


def _evaluate_reading_144b(dose_dict: dict, weight_key: str = "cmh_harmonic_primary") -> dict:
    """144b.d reading rule for one (pass, dose)."""
    def _g(arm):
        return dose_dict[arm]["all_1095"]["stratum_weighted_only_gemma_minus_only_qwen"][weight_key]

    t1, t1s, t2, t2s = _g("T1"), _g("T1s"), _g("T2"), _g("T2s")
    t1_gt_0 = bool(t1["sig_gt_0"])
    t2_strict_le_0 = bool(t2["obs"] is not None and t2["obs"] <= 0.0 and t2["ci95"][1] <= 0.0)
    t2_point_le_0_not_sig_pos = bool(t2["obs"] is not None and t2["obs"] <= 0.0 and not t2["sig_gt_0"])
    shuf_near_0 = bool(
        (not t1s["excludes_zero"]) and (not t2s["excludes_zero"])
        and abs(t1s["obs"] or 0.0) <= 0.02 and abs(t2s["obs"] or 0.0) <= 0.02
    )
    strict_pass = bool(t1_gt_0 and t2_strict_le_0 and shuf_near_0)
    weak_t2_pass = bool(t1_gt_0 and t2_point_le_0_not_sig_pos and shuf_near_0)
    return {
        "weight_key": weight_key,
        "T1_diff": t1["obs"], "T1_ci95": t1["ci95"], "T1_sig_gt_0": t1_gt_0,
        "T2_diff": t2["obs"], "T2_ci95": t2["ci95"],
        "T2_strict_ci_le_0": t2_strict_le_0,
        "T2_point_le_0_and_not_sig_gt_0": t2_point_le_0_not_sig_pos,
        "T1s_diff": t1s["obs"], "T1s_ci95": t1s["ci95"],
        "T2s_diff": t2s["obs"], "T2s_ci95": t2s["ci95"],
        "shuffled_near_zero": shuf_near_0,
        "verdict_strict_T2_ci_le_0": "teacher-specific copying" if strict_pass else "no item-level copying shown",
        "verdict_T2_point_le_0": "teacher-specific copying" if weak_t2_pass else "no item-level copying shown",
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage0-hits-npz", type=Path, required=True)
    ap.add_argument("--census-ckpt-json", type=Path, required=True)
    ap.add_argument("--out-json", type=Path, required=True)
    args = ap.parse_args()

    t0 = time.time()
    script_sha = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    stage0_sha = _sha256_file(args.stage0_hits_npz)
    census_sha = _sha256_file(args.census_ckpt_json)

    z = np.load(args.stage0_hits_npz, allow_pickle=True)
    arn_cats = z["arn_cats"]
    base_h = z["base__arn_raw_hit"].astype(np.uint8)
    n_items = len(base_h)
    assert n_items == 1095

    census = json.loads(args.census_ckpt_json.read_text(encoding="utf-8"))
    g_raw = census["gemma4_31b"]["cond1_zero_shot_raw"]
    q_raw = census["qwen38_27b"]["cond1_zero_shot_raw"]
    expected_arn_ids = [str(i) for i in range(1, 1097) if i != 753]
    assert [str(x) for x in g_raw["ids"]] == [str(x) for x in q_raw["ids"]] == expected_arn_ids

    g_h = np.array([1 if float(x) > 0.5 else 0 for x in g_raw["hits"]], dtype=np.uint8)
    q_h = np.array([1 if float(x) > 0.5 else 0 for x in q_raw["hits"]], dtype=np.uint8)
    nz_mask = (np.array(g_raw["margins"], dtype=np.float64) != 0.0) & (np.array(q_raw["margins"], dtype=np.float64) != 0.0)
    all_mask = np.ones(n_items, dtype=bool)

    passes_out = {}
    for ptag in ("120c_frozen", "120d_trainable"):
        p_out = {}
        for dose in DOSES:
            d_arms = {}
            for arm in ARMS:
                key = f"{ptag}__{dose}__{arm}__arn_raw_hit"
                if key not in z:
                    continue
                arm_h = z[key].astype(np.uint8)
                d_arms[arm] = {
                    "all_1095": _analyze_arm(arm_h, base_h, g_h, q_h, arn_cats, all_mask, f"{ptag}|{dose}|{arm}|all"),
                    "sensitivity_nonzero_teacher_margin": _analyze_arm(arm_h, base_h, g_h, q_h, arn_cats, nz_mask, f"{ptag}|{dose}|{arm}|nz"),
                }
                c_p = d_arms[arm]["all_1095"]["stratum_weighted_only_gemma_minus_only_qwen"]["cmh_harmonic_primary"]
                s_p = d_arms[arm]["all_1095"]["stratum_weighted_only_gemma_minus_only_qwen"]["stratum_size_nk"]
                print(
                    f"[ITEM144B] {ptag} {dose} {arm:3s} | CMH(onlyG-onlyQ)={c_p['obs']:+.4f} {c_p['ci95']} | "
                    f"nk_w={s_p['obs']:+.4f} {s_p['ci95']}",
                    flush=True,
                )
            readings = {
                wk: _evaluate_reading_144b(d_arms, wk)
                for wk in ("cmh_harmonic_primary", "stratum_size_nk", "disagree_count_ng_plus_nq")
            }
            p_out[dose] = {"arms": d_arms, "reading_144b_d": readings}
            r0 = readings["cmh_harmonic_primary"]
            print(
                f"[ITEM144B] VERDICT {ptag} {dose} (CMH): strict='{r0['verdict_strict_T2_ci_le_0']}' "
                f"point='{r0['verdict_T2_point_le_0']}' | T1={r0['T1_diff']:+.4f} T2={r0['T2_diff']:+.4f}",
                flush=True,
            )
        passes_out[ptag] = p_out

    rep = {
        "status": "COMPLETE",
        "exploratory_only": True,
        "origin_note": "Referee addition 144b (2026-11-30); author may strike.",
        "item": "Item 144b — Stratum-Controlled ARN Flip Rate by Teacher Disagreement (Only Gemma vs Only Qwen3.8 Differs)",
        "zero_arn_text_stored": True,
        "script_sha256": script_sha,
        "stage0_hits_npz_sha256": stage0_sha,
        "census_ckpt_json_sha256": census_sha,
        "n_items_all": int(n_items),
        "n_items_nonzero_teacher_margin": int(nz_mask.sum()),
        "passes": passes_out,
        "elapsed_sec": round(time.time() - t0, 2),
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
    print(f"[ITEM144B] ALL_DONE out={args.out_json.name} elapsed_s={rep['elapsed_sec']}", flush=True)


if __name__ == "__main__":
    main()
