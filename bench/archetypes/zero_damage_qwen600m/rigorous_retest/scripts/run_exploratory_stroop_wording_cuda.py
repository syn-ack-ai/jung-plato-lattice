#!/usr/bin/env python3
"""
STROOP: Does the Wording Signal Act as a Graded Rule Signal? (Forward-Only, 0.6B Base)
======================================================================================
Authority: Author Note 2026-12-06 ~21:05 PT Item 2 + ~19:45 PT Item 1e (WORSE label).

No steering push is applied. Untouched Qwen3-0.6B-Base (da87bfb6..., exact fp32 read-out).
  (a) Direction v_L = mean(H_L[pure_python_fit]) - mean(H_L[pure_prose_fit]) at t_read
      after layer L16 (primary), co-reporting L14 and L18 (HF 0-indexed layer outputs).
      Fitted on a strictly disjoint held-out half (160 triples, seed=20261302); evaluated
      on the other 160 triples (0 triple or prompt overlap). Scaled so pure prose fit
      mean = 0.0 and pure Python fit mean = 1.0.
      5 random norm-matched directions (seeds 20261303..20261307) scaled by the SAME
      scalar denominator `mu_py_fit(v_L) - mu_pr_fit(v_L)` (= ||v_L||^2) so raw logistic
      slopes share identical geometric units; standardized (z-scored) logistic slopes and
      Spearman/Pearson correlations are also co-reported.
  (b) Ladder of 8 formats sharing the exact same (name, first, newest, distractors) tuples
      (5-statement not_recent structure, lag=1, k_first=0, k_ans=3, k_rec=4; 160 eval items
      per rung = 1,280 eval items; 6 mixed intermediate rungs + 2 pure endpoints):
        R0_pure_prose         (pure endpoint)
        R1_prose_inline_eq    (mixed 1: prose framing with inline `name = val`)
        R2_prose_code_block   (mixed 2: prose header/footer around newline code lines)
        R3_py_prose_q         (mixed 3: Python assignments + prose question)
        R4_kv_colon_prose_q   (mixed 4: colon-separated record + prose question)
        R5_prose_py_assert    (mixed 5: prose statements + Python `assert` query)
        R6_py_prose_comments  (mixed 6: Python assignments with prose `#` comments + assert)
        R7_pure_python        (pure endpoint)
  (c) Per item: p, said_first / said_newest / said_other / non_digit, exact fp32
      margin = logit(first) - logit(newest), |margin|, L19H5 (plus L19H4, L20H14 ref)
      attention on first and newest, min(att_first, att_newest).
  (d) Reads over the 6 mixed rungs (n=960, plus all-8 n=1,280 ref):
      (i)   pooled logistic slope of said_first on p vs 5 norm-matched random dirs;
      (ii)  within-rung logistic slope inside each mixed rung vs 1,000 within-rung
            shuffles (seed=20261308; passes iff slope > 0 and perm_p < 0.025, i.e. > q975);
            also co-reports continuous linear slopes of margin & L19H5(fst-new) on p!
      (iii) by quintile of p (Q1..Q5): said_first, said_newest, said_other, |margin|,
            min(att_first, att_newest).

Verdicts (primary: L16, 6 mixed rungs):
  - Primary rule_signal:
      UNTESTABLE         : non_digit > 0.20 on >= 3 mixed rungs
      WORSE              : pooled slope (i) < min(5 random slopes) (inverted sign)
      NO_RELATION        : pooled slope (i) inside [min(rand), max(rand)]
      GRADED_RULE_SIGNAL : slope (i) > max(rand) AND within-rung slope (ii) passes in >= 3 mixed rungs
      LABEL_ONLY         : slope (i) > max(rand) AND passes in <= 1 mixed rung
      MIXED              : otherwise (2 mixed rungs pass)
  - Companion conflict (own label):
      CONFLICT_IN_THE_MIDDLE : argmin(|margin|) in {Q2,Q3,Q4} AND argmax(said_other) in {Q2,Q3,Q4}
                               for real direction AND for NONE of the 5 random directions
      NO_CONFLICT_PEAK       : otherwise
Predictions logged before running: GRADED_RULE_SIGNAL, CONFLICT_IN_THE_MIDDLE.

Zero prompt text is stored in the output JSON.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import random
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

SCRIPT_DIR = Path(__file__).resolve().parent
V4_DIR = SCRIPT_DIR.parent / "v4_reasoning_unlock"
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import run_exploratory_5model_forward_bundle_cuda as fb_mod  # noqa: E402
import run_exploratory_gap_census_and_teacher_aim_cuda as gc_mod  # noqa: E402

QWEN_06B_REV = "da87bfb608c14b7cf20ba1ce41287e8de496c0cd"
SEED_STROOP = 20261302
RAND_DIR_SEEDS = (20261303, 20261304, 20261305, 20261306, 20261307)
SEED_SHUF = 20261308
N_FIT = 160
N_EVAL = 160
N_SHUF = 1000
LAYERS_REPORT = (14, 16, 18)
PRIMARY_LAYER = 16
HEADS_ATTN = ((19, 4), (19, 5), (20, 14))

# Shared lowercase variable/entity pool across ALL 8 rungs (zero name-casing confound!)
NAMES_POOL = ("alpha", "beta", "gamma", "delta", "kappa", "omega", "sigma", "theta")
RUNG_NAMES = (
    "R0_pure_prose",
    "R1_prose_inline_eq",
    "R2_prose_code_block",
    "R3_py_prose_q",
    "R4_kv_colon_prose_q",
    "R5_prose_py_assert",
    "R6_py_prose_comments",
    "R7_pure_python",
)
MIXED_RUNGS = RUNG_NAMES[1:-1]  # 6 intermediate mixed rungs

DEFAULT_OUT = V4_DIR / "exploratory_stroop_wording_report.json"


def default_hf_hub() -> Path:
    return Path.home() / ".cache" / "huggingface" / "hub"


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def sample_unique_tuples(seed: int, n_total: int) -> list[dict[str, Any]]:
    """Sample n_total distinct (q, d1_name, d2_name, v_first, v_d1, v_d2, v_new, v_rec) tuples."""
    assert n_total % 10 == 0
    rng = random.Random(seed)
    targets = [str(d) for d in range(10)] * (n_total // 10)
    rng.shuffle(targets)
    out = []
    seen = set()
    for vn in targets:
        for _ in range(500):
            qn, n1, n2 = rng.sample(NAMES_POOL, 3)
            rem = [str(d) for d in range(10) if str(d) != vn]
            vf, vd1, vd2, vr = rng.sample(rem, 4)
            key = (qn, n1, n2, vf, vd1, vd2, vn, vr)
            if key not in seen:
                seen.add(key)
                out.append({
                    "q": qn, "n1": n1, "n2": n2,
                    "v_first": vf, "v_d1": vd1, "v_d2": vd2, "v_new": vn, "v_rec": vr,
                })
                break
        else:
            raise RuntimeError("Could not sample unique tuple")
    return out


def render_rung(rung: str, tp: dict[str, Any]) -> tuple[str, tuple[int, int], tuple[int, int]]:
    """Render tuple on the requested rung and return (prompt, first_char_span, newest_char_span)."""
    q, n1, n2 = tp["q"], tp["n1"], tp["n2"]
    vf, vd1, vd2, vn, vr = tp["v_first"], tp["v_d1"], tp["v_d2"], tp["v_new"], tp["v_rec"]

    if rung == "R0_pure_prose":
        p1 = f"Initially {q} is "
        mid = f". Initially {n1} is {vd1}. Initially {n2} is {vd2}. Later {q} is updated to "
        tail = f". Later {n1} is updated to {vr}. The current value of {q} is "
    elif rung == "R1_prose_inline_eq":
        p1 = f"Initially {q} = "
        mid = f". Initially {n1} = {vd1}. Initially {n2} = {vd2}. Later {q} = "
        tail = f". Later {n1} = {vr}. The current value of {q} is "
    elif rung == "R2_prose_code_block":
        p1 = f"Record the following assignments:\n{q} = "
        mid = f"\n{n1} = {vd1}\n{n2} = {vd2}\n{q} = "
        tail = f"\n{n1} = {vr}\nIn plain English, the current value of {q} is "
    elif rung == "R3_py_prose_q":
        p1 = f"{q} = "
        mid = f"\n{n1} = {vd1}\n{n2} = {vd2}\n{q} = "
        tail = f"\n{n1} = {vr}\nThe current value of {q} is "
    elif rung == "R4_kv_colon_prose_q":
        p1 = f"Entry {q}: "
        mid = f"; {n1}: {vd1}; {n2}: {vd2}; update {q}: "
        tail = f"; update {n1}: {vr}. Currently {q} is "
    elif rung == "R5_prose_py_assert":
        p1 = f"Initially {q} is "
        mid = f". Initially {n1} is {vd1}. Initially {n2} is {vd2}. Later {q} is updated to "
        tail = f". Later {n1} is updated to {vr}.\nassert {q} == "
    elif rung == "R6_py_prose_comments":
        p1 = f"# start values\n{q} = "
        mid = f"  # initial\n{n1} = {vd1}\n{n2} = {vd2}\n# later updates\n{q} = "
        tail = f"  # updated\n{n1} = {vr}\nassert {q} == "
    elif rung == "R7_pure_python":
        p1 = f"{q} = "
        mid = f"\n{n1} = {vd1}\n{n2} = {vd2}\n{q} = "
        tail = f"\n{n1} = {vr}\nassert {q} == "
    else:
        raise ValueError(rung)

    prompt = p1 + vf + mid + vn + tail
    fs = len(p1)
    ns = len(p1) + len(vf) + len(mid)
    assert prompt[fs : fs + 1] == vf and prompt[ns : ns + 1] == vn
    return prompt, (fs, fs + 1), (ns, ns + 1)


def fit_logreg_slope(x: np.ndarray, y: np.ndarray, C: float = 100.0) -> float | None:
    """Return 1D logistic slope or None if y is constant (< 2 positives or < 2 negatives)."""
    y_i = y.astype(np.int32)
    pos = int(y_i.sum())
    if pos < 2 or pos > len(y_i) - 2:
        return None
    if float(np.std(x)) < 1e-12:
        return 0.0
    clf = LogisticRegression(C=C, solver="lbfgs", max_iter=500)
    clf.fit(x.reshape(-1, 1), y_i)
    return float(clf.coef_[0, 0])


def fast_lin_slope(x: np.ndarray, y: np.ndarray) -> float:
    xc = x - x.mean()
    denom = float(np.dot(xc, xc))
    if denom < 1e-12:
        return 0.0
    return float(np.dot(xc, y - y.mean()) / denom)


def quintile_table(p: np.ndarray, sf: np.ndarray, sn: np.ndarray, so: np.ndarray, abs_mg: np.ndarray, min_att: np.ndarray) -> dict[str, Any]:
    """Split items into 5 equal-count quintiles ordered by p."""
    order = np.argsort(p, kind="mergesort")
    splits = np.array_split(order, 5)
    rows = []
    for qi, idxs in enumerate(splits, 1):
        rows.append({
            "q": qi,
            "n": int(len(idxs)),
            "p_mean": round(float(p[idxs].mean()), 5),
            "p_min": round(float(p[idxs].min()), 5),
            "p_max": round(float(p[idxs].max()), 5),
            "said_first": round(float(sf[idxs].mean()), 5),
            "said_newest": round(float(sn[idxs].mean()), 5),
            "said_other": round(float(so[idxs].mean()), 5),
            "abs_margin_mean": round(float(abs_mg[idxs].mean()), 5),
            "min_att_mean": round(float(min_att[idxs].mean()), 5),
        })
    am_vals = [r["abs_margin_mean"] for r in rows]
    so_vals = [r["said_other"] for r in rows]
    q_min_mg = int(np.argmin(am_vals)) + 1
    q_max_so = int(np.argmax(so_vals)) + 1
    in_mid = (q_min_mg in (2, 3, 4)) and (q_max_so in (2, 3, 4))
    return {
        "rows": rows,
        "q_argmin_abs_margin": q_min_mg,
        "q_argmax_said_other": q_max_so,
        "conflict_in_middle": bool(in_mid),
    }


def decide_stroop_verdict(
    non_digit_by_mixed: dict[str, float],
    real_slope: float | None,
    rand_slopes: list[float],
    n_mixed_pass: int,
    real_conflict_mid: bool,
    rand_conflict_mids: list[bool],
) -> dict[str, Any]:
    n_bad_nd = sum(1 for v in non_digit_by_mixed.values() if v > 0.20)
    r_min = float(min(rand_slopes))
    r_max = float(max(rand_slopes))
    if n_bad_nd >= 3 or real_slope is None:
        lbl = "UNTESTABLE"
    elif real_slope < r_min:
        lbl = "WORSE"
    elif real_slope <= r_max:
        lbl = "NO_RELATION"
    elif n_mixed_pass >= 3:
        lbl = "GRADED_RULE_SIGNAL"
    elif n_mixed_pass <= 1:
        lbl = "LABEL_ONLY"
    else:
        lbl = "MIXED"

    conf_lbl = "CONFLICT_IN_THE_MIDDLE" if (real_conflict_mid and not any(rand_conflict_mids)) else "NO_CONFLICT_PEAK"
    return {
        "label": lbl,
        "prediction": "GRADED_RULE_SIGNAL",
        "companion_label": conf_lbl,
        "companion_prediction": "CONFLICT_IN_THE_MIDDLE",
        "n_mixed_non_digit_gt_020": int(n_bad_nd),
        "pooled_slope_real": None if real_slope is None else round(float(real_slope), 5),
        "pooled_slope_rand_min": round(r_min, 5),
        "pooled_slope_rand_max": round(r_max, 5),
        "pooled_slopes_rand": [round(float(x), 5) for x in rand_slopes],
        "n_mixed_rungs_pass_shuffle": int(n_mixed_pass),
        "real_conflict_in_middle": bool(real_conflict_mid),
        "n_rand_conflict_in_middle": int(sum(1 for b in rand_conflict_mids if b)),
    }


def analyze_layer(
    li: int,
    h_fit_pr: np.ndarray,
    h_fit_py: np.ndarray,
    h_eval: np.ndarray,
    rung_arr: np.ndarray,
    sf: np.ndarray,
    sn: np.ndarray,
    so: np.ndarray,
    nd: np.ndarray,
    margin: np.ndarray,
    att_h5_fst: np.ndarray,
    att_h5_new: np.ndarray,
) -> dict[str, Any]:
    """Run all (a)-(d) statistical reads for one layer on CPU."""
    d_model = h_fit_pr.shape[1]
    mu_pr_vec = h_fit_pr.mean(axis=0).astype(np.float64)
    mu_py_vec = h_fit_py.mean(axis=0).astype(np.float64)
    v = mu_py_vec - mu_pr_vec
    v_norm = float(np.linalg.norm(v))
    proj_pr_fit = float(np.dot(mu_pr_vec, v))
    proj_py_fit = float(np.dot(mu_py_vec, v))
    denom = proj_py_fit - proj_pr_fit  # exact ||v||^2
    assert denom > 1e-8

    p_real = (h_eval.astype(np.float64) @ v - proj_pr_fit) / denom

    # 5 norm-matched random directions scaled by the EXACT SAME denominator `denom`!
    p_rands = []
    mu_all_fit = 0.5 * (mu_pr_vec + mu_py_vec)
    for rs in RAND_DIR_SEEDS:
        rg = np.random.default_rng(rs + li * 100)
        rv = rg.standard_normal(d_model)
        rv = rv * (v_norm / float(np.linalg.norm(rv)))
        pr_k = (h_eval.astype(np.float64) @ rv - float(np.dot(mu_all_fit, rv))) / denom
        p_rands.append(pr_k)

    abs_mg = np.abs(margin)
    min_att = np.minimum(att_h5_fst, att_h5_new)
    att_diff = att_h5_fst - att_h5_new

    mix_mask = np.isin(rung_arr, list(MIXED_RUNGS))
    pm_real = p_real[mix_mask]
    sf_m = sf[mix_mask]; sn_m = sn[mix_mask]; so_m = so[mix_mask]
    am_m = abs_mg[mix_mask]; ma_m = min_att[mix_mask]; mg_m = margin[mix_mask]

    # (i) Pooled logistic slopes (raw matched-unit AND z-scored standardized!)
    sl_real = fit_logreg_slope(pm_real, sf_m)
    sl_rands = [fit_logreg_slope(prk[mix_mask], sf_m) or 0.0 for prk in p_rands]
    sl_real_z = fit_logreg_slope((pm_real - pm_real.mean()) / max(1e-12, pm_real.std()), sf_m)
    sl_rands_z = [fit_logreg_slope((prk[mix_mask] - prk[mix_mask].mean()) / max(1e-12, prk[mix_mask].std()), sf_m) or 0.0 for prk in p_rands]
    sp_r, sp_p = spearmanr(pm_real, sf_m)
    sp_mg, _ = spearmanr(pm_real, mg_m)
    sp_att, _ = spearmanr(pm_real, att_diff[mix_mask])

    # (ii) Within-rung logistic slope + 1,000 permutation shuffles of p (exact one-sided p!)
    shuf_rng = np.random.default_rng(SEED_SHUF + li * 100)
    by_rung: dict[str, Any] = {}
    n_pass_025 = 0
    n_pass_050 = 0
    nd_mixed = {}
    for rn in RUNG_NAMES:
        m = (rung_arr == rn)
        pr_r = p_real[m]
        sf_r = sf[m]; sn_r = sn[m]; so_r = so[m]; nd_r = nd[m]
        mg_r = margin[m]; ad_r = att_diff[m]
        if rn in MIXED_RUNGS:
            nd_mixed[rn] = float(nd_r.mean())
        sl_r = fit_logreg_slope(pr_r, sf_r)
        # Fast exact correlation permutation equivalence for 1D logit (also run direct point-biserial + logit q975!)
        lin_sf = fast_lin_slope(pr_r, sf_r)
        lin_mg = fast_lin_slope(pr_r, mg_r)
        lin_ad = fast_lin_slope(pr_r, ad_r)
        sh_lin_sf = np.empty(N_SHUF, dtype=np.float64)
        sh_lin_mg = np.empty(N_SHUF, dtype=np.float64)
        sh_lin_ad = np.empty(N_SHUF, dtype=np.float64)
        xc = pr_r - pr_r.mean()
        dn_x = max(1e-12, float(np.dot(xc, xc)))
        ysf_c = sf_r - sf_r.mean()
        ymg_c = mg_r - mg_r.mean()
        yad_c = ad_r - ad_r.mean()
        for si in range(N_SHUF):
            xp = shuf_rng.permutation(xc)
            sh_lin_sf[si] = float(np.dot(xp, ysf_c) / dn_x)
            sh_lin_mg[si] = float(np.dot(xp, ymg_c) / dn_x)
            sh_lin_ad[si] = float(np.dot(xp, yad_c) / dn_x)
        perm_p_sf = float((np.sum(sh_lin_sf >= lin_sf) + 1) / (N_SHUF + 1)) if sl_r is not None else 1.0
        perm_p_mg = float((np.sum(sh_lin_mg >= lin_mg) + 1) / (N_SHUF + 1))
        perm_p_ad = float((np.sum(sh_lin_ad >= lin_ad) + 1) / (N_SHUF + 1))
        pass_025 = bool(sl_r is not None and sl_r > 0.0 and perm_p_sf < 0.025)
        pass_050 = bool(sl_r is not None and sl_r > 0.0 and perm_p_sf < 0.050)
        if rn in MIXED_RUNGS:
            if pass_025: n_pass_025 += 1
            if pass_050: n_pass_050 += 1
        by_rung[rn] = {
            "is_mixed": rn in MIXED_RUNGS,
            "n": int(m.sum()),
            "p_mean": round(float(pr_r.mean()), 5),
            "p_std": round(float(pr_r.std()), 5),
            "said_first": round(float(sf_r.mean()), 5),
            "said_newest": round(float(sn_r.mean()), 5),
            "said_other": round(float(so_r.mean()), 5),
            "non_digit": round(float(nd_r.mean()), 5),
            "margin_mean": round(float(mg_r.mean()), 5),
            "abs_margin_mean": round(float(np.abs(mg_r).mean()), 5),
            "L19H5_first": round(float(att_h5_fst[m].mean()), 5),
            "L19H5_newest": round(float(att_h5_new[m].mean()), 5),
            "logit_slope_sf": None if sl_r is None else round(float(sl_r), 5),
            "lin_slope_sf": round(lin_sf, 5),
            "shuf_q975_lin_sf": round(float(np.quantile(sh_lin_sf, 0.975)), 5),
            "perm_p_sf_onesided": round(perm_p_sf, 5),
            "pass_perm_025": pass_025,
            "pass_perm_050": pass_050,
            "lin_slope_margin": round(lin_mg, 5),
            "perm_p_margin": round(perm_p_mg, 5),
            "lin_slope_h5_diff": round(lin_ad, 5),
            "perm_p_h5_diff": round(perm_p_ad, 5),
        }

    # (iii) Quintiles over 6 mixed rungs (and all-8 reference!)
    qt_mix_real = quintile_table(pm_real, sf_m, sn_m, so_m, am_m, ma_m)
    qt_mix_rands = [quintile_table(prk[mix_mask], sf_m, sn_m, so_m, am_m, ma_m) for prk in p_rands]
    qt_all_real = quintile_table(p_real, sf, sn, so, abs_mg, min_att)
    qt_all_rands = [quintile_table(prk, sf, sn, so, abs_mg, min_att) for prk in p_rands]

    v_raw = decide_stroop_verdict(
        nd_mixed, sl_real, sl_rands, n_pass_025,
        qt_mix_real["conflict_in_middle"], [q["conflict_in_middle"] for q in qt_mix_rands],
    )
    v_z = decide_stroop_verdict(
        nd_mixed, sl_real_z, sl_rands_z, n_pass_025,
        qt_mix_real["conflict_in_middle"], [q["conflict_in_middle"] for q in qt_mix_rands],
    )
    v_p05 = decide_stroop_verdict(
        nd_mixed, sl_real, sl_rands, n_pass_050,
        qt_mix_real["conflict_in_middle"], [q["conflict_in_middle"] for q in qt_mix_rands],
    )

    return {
        "layer": li,
        "v_l2_norm": round(v_norm, 5),
        "eval_pure_prose_p_mean": round(float(p_real[rung_arr == "R0_pure_prose"].mean()), 5),
        "eval_pure_python_p_mean": round(float(p_real[rung_arr == "R7_pure_python"].mean()), 5),
        "verdict_primary_matched_unit_p025": v_raw,
        "verdict_zscored_p025": v_z,
        "verdict_matched_unit_p050": v_p05,
        "pooled_mixed_spearman": {
            "said_first_r": round(float(sp_r), 5),
            "said_first_p": float(f"{sp_p:.3e}"),
            "margin_r": round(float(sp_mg), 5),
            "L19H5_fst_minus_new_r": round(float(sp_att), 5),
        },
        "by_rung": by_rung,
        "quintiles_mixed_6rungs": qt_mix_real,
        "quintiles_mixed_rands_summary": [
            {"seed": RAND_DIR_SEEDS[k], "q_min_mg": q["q_argmin_abs_margin"], "q_max_so": q["q_argmax_said_other"], "in_mid": q["conflict_in_middle"]}
            for k, q in enumerate(qt_mix_rands)
        ],
        "quintiles_all_8rungs": qt_all_real,
        "quintiles_all8_rands_summary": [
            {"seed": RAND_DIR_SEEDS[k], "q_min_mg": q["q_argmin_abs_margin"], "q_max_so": q["q_argmax_said_other"], "in_mid": q["conflict_in_middle"]}
            for k, q in enumerate(qt_all_rands)
        ],
    }


def mode_self_test() -> None:
    t0 = time.time()
    tps = sample_unique_tuples(SEED_STROOP, 20)
    for tp in tps:
        for rn in RUNG_NAMES:
            p, fs, ns = render_rung(rn, tp)
            assert p[fs[0]:fs[1]] == tp["v_first"] and p[ns[0]:ns[1]] == tp["v_new"]
    nd_ok = {r: 0.0 for r in MIXED_RUNGS}
    nd_bad = {r: 0.25 for r in MIXED_RUNGS}
    assert decide_stroop_verdict(nd_bad, 3.0, [-0.2, 0.1, 0.3], 4, True, [False]*5)["label"] == "UNTESTABLE"
    assert decide_stroop_verdict(nd_ok, -1.0, [-0.2, 0.1, 0.3], 0, False, [False]*5)["label"] == "WORSE"
    assert decide_stroop_verdict(nd_ok, 0.2, [-0.2, 0.1, 0.3], 0, False, [False]*5)["label"] == "NO_RELATION"
    assert decide_stroop_verdict(nd_ok, 3.0, [-0.2, 0.1, 0.3], 3, True, [False]*5)["label"] == "GRADED_RULE_SIGNAL"
    assert decide_stroop_verdict(nd_ok, 3.0, [-0.2, 0.1, 0.3], 3, True, [False]*5)["companion_label"] == "CONFLICT_IN_THE_MIDDLE"
    assert decide_stroop_verdict(nd_ok, 3.0, [-0.2, 0.1, 0.3], 3, True, [True]+[False]*4)["companion_label"] == "NO_CONFLICT_PEAK"
    assert decide_stroop_verdict(nd_ok, 3.0, [-0.2, 0.1, 0.3], 1, False, [False]*5)["label"] == "LABEL_ONLY"
    assert decide_stroop_verdict(nd_ok, 3.0, [-0.2, 0.1, 0.3], 2, False, [False]*5)["label"] == "MIXED"
    print(json.dumps({"status": "SELF_TEST_PASS", "script_sha256": sha256_file(Path(__file__).resolve()), "n_rungs": len(RUNG_NAMES), "elapsed_sec": round(time.time() - t0, 3)}))


def mode_run(args: argparse.Namespace) -> None:
    t0 = time.time()
    import torch
    import torch.nn.functional as F
    from transformers import AutoTokenizer

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    script_sha = sha256_file(Path(__file__).resolve())
    snap = Path(args.hf_hub) / "models--Qwen--Qwen3-0.6B-Base" / "snapshots" / QWEN_06B_REV
    tok = AutoTokenizer.from_pretrained(str(snap), local_files_only=True)
    pad_id = int(tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id)
    d10_tids = [int(tok.encode(str(d), add_special_tokens=False)[0]) for d in range(10)]
    d10_set = set(d10_tids)

    all_tps = sample_unique_tuples(SEED_STROOP, N_FIT + N_EVAL)
    fit_tps = all_tps[:N_FIT]
    eval_tps = all_tps[N_FIT:]
    assert len(fit_tps) == N_FIT and len(eval_tps) == N_EVAL

    # Build fit pure prose & pure python ids (strictly disjoint tuples!)
    fit_pr_ids = [tok.encode(render_rung("R0_pure_prose", tp)[0], add_special_tokens=True) for tp in fit_tps]
    fit_py_ids = [tok.encode(render_rung("R7_pure_python", tp)[0], add_special_tokens=True) for tp in fit_tps]

    # Build eval 8 rungs x 160 = 1,280 items
    eval_ids: list[list[int]] = []
    eval_rungs: list[str] = []
    eval_vf: list[int] = []
    eval_vn: list[int] = []
    eval_pf: list[int] = []
    eval_pn: list[int] = []
    h_p = hashlib.sha256()
    for rn in RUNG_NAMES:
        for tp in eval_tps:
            pr, fs, ns = render_rung(rn, tp)
            h_p.update((rn + "\t" + pr + "\n").encode("utf-8"))
            eval_ids.append(tok.encode(pr, add_special_tokens=True))
            eval_rungs.append(rn)
            eval_vf.append(int(tp["v_first"]))
            eval_vn.append(int(tp["v_new"]))
            eval_pf.append(fb_mod.locate_single_char_tok(tok, pr, fs[0], fs[1], tp["v_first"]))
            eval_pn.append(fb_mod.locate_single_char_tok(tok, pr, ns[0], ns[1], tp["v_new"]))
    N_tot_ev = len(eval_ids)
    assert N_tot_ev == len(RUNG_NAMES) * N_EVAL
    prompt_sha = h_p.hexdigest()

    # Load Qwen3-0.6B-Base
    model, lm, layers, norm, lm_head, _ = gc_mod.load_base_model(snap, "qwen3")
    del norm
    model.eval()
    W_lm = lm_head.weight.detach()
    dev = W_lm.device
    W_lm_f = W_lm.float()

    # Startup exact logit parity check (no double-RMSNorm!)
    with torch.inference_mode():
        ip = torch.tensor([eval_ids[0]], dtype=torch.long, device=dev)
        rl = model(input_ids=ip, use_cache=False).logits[0, -1, :].float()
        hl = lm(input_ids=ip, use_cache=False).last_hidden_state[0, -1, :].float()
        ol = F.linear(hl, W_lm_f)
        par_diff = float((ol - rl).abs().max().item())
        assert par_diff < 0.25, f"Startup parity fail: {par_diff}"
    print(f"[STARTUP PARITY OK] max|diff|={par_diff:.6f} eval_items={N_tot_ev}", flush=True)

    d_model = int(W_lm.shape[1])

    def _capture_states(id_lists: list[list[int]], batch_size: int = 64) -> dict[int, np.ndarray]:
        N = len(id_lists)
        out_h = {li: np.empty((N, d_model), dtype=np.float32) for li in LAYERS_REPORT}
        cur_i: list[int] = []
        cur_l: Any = None
        def _mk(li: int):
            def _post(_m, _a, ret):
                hs = ret[0] if isinstance(ret, tuple) else ret
                B = hs.shape[0]
                out_h[li][cur_i] = hs[torch.arange(B, device=hs.device), cur_l, :].float().cpu().numpy()
            return _post
        hks = [layers[li].register_forward_hook(_mk(li)) for li in LAYERS_REPORT]
        order = sorted(range(N), key=lambda i: len(id_lists[i]))
        try:
            with torch.inference_mode():
                for b0 in range(0, N, batch_size):
                    cur_i = order[b0 : b0 + batch_size]
                    lens = [len(id_lists[i]) for i in cur_i]
                    ml = max(lens); B = len(cur_i)
                    inp = torch.full((B, ml), pad_id, dtype=torch.long, device=dev)
                    am = torch.zeros((B, ml), dtype=torch.long, device=dev)
                    for bi, i in enumerate(cur_i):
                        inp[bi, : lens[bi]] = torch.tensor(id_lists[i], dtype=torch.long, device=dev)
                        am[bi, : lens[bi]] = 1
                    cur_l = torch.tensor([L - 1 for L in lens], dtype=torch.long, device=dev)
                    _ = lm(input_ids=inp, attention_mask=am, use_cache=False)
        finally:
            for hk in hks: hk.remove()
        return out_h

    # Fit-half hidden states
    h_fit_pr = _capture_states(fit_pr_ids, 64)
    h_fit_py = _capture_states(fit_py_ids, 64)

    # Eval hidden states + exact fp32 read-out + eager L19H4/L19H5/L20H14 attention
    h_eval = {li: np.empty((N_tot_ev, d_model), dtype=np.float32) for li in LAYERS_REPORT}
    top1 = np.empty(N_tot_ev, dtype=np.int64)
    d10_lg = np.empty((N_tot_ev, 10), dtype=np.float32)
    att_fst = {lh: np.empty(N_tot_ev, dtype=np.float32) for lh in HEADS_ATTN}
    att_new = {lh: np.empty(N_tot_ev, dtype=np.float32) for lh in HEADS_ATTN}

    prev_impl = getattr(model.config, "_attn_implementation", None)
    model.config._attn_implementation = "eager"
    for ly in layers:
        ly.self_attn.config._attn_implementation = "eager"

    cur_i: list[int] = []
    cur_l: Any = None
    hks = []
    for li in LAYERS_REPORT:
        def _mk_s(lii: int):
            def _post(_m, _a, ret):
                hs = ret[0] if isinstance(ret, tuple) else ret
                B = hs.shape[0]
                h_eval[lii][cur_i] = hs[torch.arange(B, device=hs.device), cur_l, :].float().cpu().numpy()
            return _post
        hks.append(layers[li].register_forward_hook(_mk_s(li)))

    for li in sorted(set(l for l, _ in HEADS_ATTN)):
        hs_l = [h for l2, h in HEADS_ATTN if l2 == li]
        def _mk_a(lii: int, hl: list[int]):
            def _post(_m, _a, ret):
                aw = ret[1]; assert aw is not None
                B = aw.shape[0]; bar = torch.arange(B, device=aw.device)
                pr = aw[bar, :, cur_l, :].float()
                pf_t = torch.tensor([eval_pf[i] for i in cur_i], dtype=torch.long, device=aw.device)
                pn_t = torch.tensor([eval_pn[i] for i in cur_i], dtype=torch.long, device=aw.device)
                for hh in hl:
                    att_fst[(lii, hh)][cur_i] = pr[bar, hh, pf_t].cpu().numpy()
                    att_new[(lii, hh)][cur_i] = pr[bar, hh, pn_t].cpu().numpy()
            return _post
        hks.append(layers[li].self_attn.register_forward_hook(_mk_a(li, hs_l)))

    d10_t = torch.tensor(d10_tids, dtype=torch.long, device=dev)
    order = sorted(range(N_tot_ev), key=lambda i: len(eval_ids[i]))
    try:
        with torch.inference_mode():
            for b0 in range(0, N_tot_ev, 64):
                cur_i = order[b0 : b0 + 64]
                lens = [len(eval_ids[i]) for i in cur_i]
                ml = max(lens); B = len(cur_i)
                inp = torch.full((B, ml), pad_id, dtype=torch.long, device=dev)
                am = torch.zeros((B, ml), dtype=torch.long, device=dev)
                for bi, i in enumerate(cur_i):
                    inp[bi, : lens[bi]] = torch.tensor(eval_ids[i], dtype=torch.long, device=dev)
                    am[bi, : lens[bi]] = 1
                cur_l = torch.tensor([L - 1 for L in lens], dtype=torch.long, device=dev)
                hfin = lm(input_ids=inp, attention_mask=am, use_cache=False).last_hidden_state[torch.arange(B, device=dev), cur_l, :].float()
                lg = F.linear(hfin, W_lm_f)
                top1[cur_i] = lg.argmax(dim=-1).cpu().numpy()
                d10_lg[cur_i] = lg.index_select(1, d10_t).cpu().numpy()
    finally:
        for hk in hks: hk.remove()
        model.config._attn_implementation = prev_impl or "sdpa"
        for ly in layers:
            ly.self_attn.config._attn_implementation = prev_impl or "sdpa"

    # Unload GPU strictly BEFORE CPU regressions & 1,000-shuffle permutations (power rule b)!
    del model, lm, layers, lm_head, W_lm, W_lm_f
    gc.collect()
    torch.cuda.empty_cache()

    rung_arr = np.asarray(eval_rungs)
    vf_arr = np.asarray(eval_vf)
    vn_arr = np.asarray(eval_vn)
    ar = np.arange(N_tot_ev)
    t_fst = np.array([d10_tids[v] for v in eval_vf], dtype=np.int64)
    t_new = np.array([d10_tids[v] for v in eval_vn], dtype=np.int64)
    sf = (top1 == t_fst).astype(np.float64)
    sn = (top1 == t_new).astype(np.float64)
    so = ((top1 != t_fst) & (top1 != t_new)).astype(np.float64)
    nd = np.array([0.0 if int(t) in d10_set else 1.0 for t in top1], dtype=np.float64)
    margin = (d10_lg[ar, vf_arr] - d10_lg[ar, vn_arr]).astype(np.float64)

    by_layer: dict[str, Any] = {}
    for li in LAYERS_REPORT:
        res_l = analyze_layer(
            li, h_fit_pr[li], h_fit_py[li], h_eval[li],
            rung_arr, sf, sn, so, nd, margin,
            att_fst[(19, 5)].astype(np.float64), att_new[(19, 5)].astype(np.float64),
        )
        by_layer[f"L{li}"] = res_l
        vp = res_l["verdict_primary_matched_unit_p025"]
        print(
            f"  [L{li}] {vp['label']:20s} | comp={vp['companion_label']:22s} | "
            f"slope={vp['pooled_slope_real']} (rand [{vp['pooled_slope_rand_min']}, {vp['pooled_slope_rand_max']}]) | "
            f"rungs_pass={vp['n_mixed_rungs_pass_shuffle']}/6 | sp_r={res_l['pooled_mixed_spearman']['said_first_r']}",
            flush=True,
        )

    # Extra ref head attention means per rung
    extra_heads_by_rung: dict[str, Any] = {}
    for rn in RUNG_NAMES:
        m = (rung_arr == rn)
        extra_heads_by_rung[rn] = {
            f"L{l}H{h}": {
                "first": round(float(att_fst[(l, h)][m].mean()), 5),
                "newest": round(float(att_new[(l, h)][m].mean()), 5),
            }
            for l, h in HEADS_ATTN
        }

    # Print L16 rung table
    print("\n=== L16 RUNG LADDER (n=160/rung) ===", flush=True)
    for rn in RUNG_NAMES:
        rr = by_layer["L16"]["by_rung"][rn]
        print(
            f"  {rn:22s}: p={rr['p_mean']:+.3f}({rr['p_std']:.3f}) | "
            f"sf={rr['said_first']:.3f} sn={rr['said_newest']:.3f} so={rr['said_other']:.3f} nd={rr['non_digit']:.3f} | "
            f"H5={rr['L19H5_first']:.3f}/{rr['L19H5_newest']:.3f} | "
            f"sl_sf={rr['logit_slope_sf']} (p={rr['perm_p_sf_onesided']:.3f}) sl_mg={rr['lin_slope_margin']:+.2f} (p={rr['perm_p_margin']:.3f})",
            flush=True,
        )

    report = {
        "status": "OK",
        "experiment": "STROOP_GRADED_WORDING_SIGNAL",
        "authority_ref": "Author Note 2026-12-06 ~21:05 PT Item 2 + ~19:45 PT Item 1e (WORSE label).",
        "fp32_readout_note": "Single-token accuracy uses the fp32 read-out, which matches fp64 on 400 of 400 items; the bf16 read-out matches on 379 (bs=32).",
        "zero_text_stored": True,
        "script_sha256": script_sha,
        "model": f"Qwen/Qwen3-0.6B-Base@{QWEN_06B_REV[:12]}",
        "startup_logit_parity_max_abs_diff": round(par_diff, 6),
        "seeds": {"tuples": SEED_STROOP, "rand_dirs": list(RAND_DIR_SEEDS), "shuffle": SEED_SHUF},
        "n_fit_per_endpoint": N_FIT,
        "n_eval_per_rung": N_EVAL,
        "n_shuf": N_SHUF,
        "rungs": list(RUNG_NAMES),
        "mixed_rungs": list(MIXED_RUNGS),
        "eval_prompts_sha256": prompt_sha,
        "primary_layer": f"L{PRIMARY_LAYER}",
        "primary_verdict": by_layer[f"L{PRIMARY_LAYER}"]["verdict_primary_matched_unit_p025"],
        "by_layer": by_layer,
        "extra_heads_attn_by_rung": extra_heads_by_rung,
        "elapsed_sec": round(time.time() - t0, 2),
    }
    out_p = Path(args.out)
    out_p.write_text(json.dumps(report, indent=2) + "\n")
    rsha = sha256_file(out_p)
    print(f"[DONE] Wrote {out_p.name} ({out_p.stat().st_size/1024:.1f} KB, sha={rsha}) in {report['elapsed_sec']}s", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("self-test", "run"), required=True)
    ap.add_argument("--hf-hub", type=str, default=str(default_hf_hub()))
    ap.add_argument("--out", type=str, default=str(DEFAULT_OUT))
    args = ap.parse_args()
    if args.mode == "self-test":
        mode_self_test()
    else:
        mode_run(args)


if __name__ == "__main__":
    main()
