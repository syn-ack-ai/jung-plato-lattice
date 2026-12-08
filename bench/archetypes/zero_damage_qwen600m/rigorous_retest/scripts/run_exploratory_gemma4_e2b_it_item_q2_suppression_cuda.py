#!/usr/bin/env python3
"""AUTHOR'S NOTE 2026-12-08 11:05 PT: Item Q2 — k=3 suppression check & fair probe baselines.

Forward-only, untouched google/gemma-4-E2B-it ONLY, 0 training, TF32 disabled.
Reuses exact Item Q swap-tracking twins & 150/150 splits (gen_item_q_swap_twins.py SHA fc971fd3,
seeds 20262800 / 20262801), k = 3, 5, 7. Fits probes on L19..29 ONLY (skips L0..18 and the
10-shuffle controls already run in Item Q report 3887811e).

Analyses:
  (a) Logit lens L19..34, all 300 items primary (test 150 beside it):
      m = logit(start) - max_{j != start} logit(j) over the k candidate object tokens
      (post-softcap=30.0 fp32 logits; identical to log-prob margin), reported separately for
      final == start and final != start items. Splits final == start into never_swapped
      (queried person in no swap) vs swapped (>=1 swap) with exact counts (k=5, 7 + k=3).
  (b) Start-only baselines on Item Q probe-test split (n = 150):
      1. always_start: predict start_obj_id directly.
      2. start_onehot_lr: multinomial L2 LR on k-dim start_obj_id one-hot alone (same 5-fold
         CV seed 20262802 and C_GRID as Item Q; exact standardized + unstandardized companion).
      Paired item bootstrap (10k, boot_seed = 20262808) of best band primary probe (L19..29)
      minus the better of the two baselines (plus diffs vs each baseline individually).
  (c) open_pos vs final_obj_id on probe-test (n = 150), paired by item:
      primary = each probe at its own best layer in L19..29; companion = same-layer paired
      diff at both peak layers (l*_opos and l*_prim).

Labels (per k):
  - LATE_SUPPRESSION: on final == start items (all 300 primary; test 150 beside it),
      mean m > 0 at some layer in L19..23 AND mean m < 0 at L34.
  - TRACKING_IN_SUPPRESSION vs NO_CONDITIONAL_DIFFERENCE: at L34,
      mean m(final == start) - mean m(final != start) > 0 with two-sample bootstrap 95% CI
      excluding 0 (lo > 0.0).
  - TRACKING_BEYOND_START: (b) paired 95% CI excludes 0 with probe higher (lo > 0.0).
  - SLOT_OVER_OBJECT: (c) primary paired 95% CI excludes 0 with open_pos higher (lo > 0.0).

Blind 11:05 PT referee predictions (verbatim):
  Q2-P1: LATE_SUPPRESSION at k=3.
  Q2-P2 (low confidence): TRACKING_IN_SUPPRESSION at k=3.
  Q2-P3 (low confidence): TRACKING_BEYOND_START at k=3.
  Q2-P4 (low confidence): SLOT_OVER_OBJECT at no k.

Exploratory diagnostic only (0 paper/ diffs; zero raw prompt/reply text stored).
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import platform
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")

import gen_item_q_swap_twins as gen_q  # noqa: E402
import run_exploratory_gap_census_and_teacher_aim_cuda as gc_mod  # noqa: E402
import run_exploratory_gemma4_e2b_it_g1_find_cuda as g1_mod  # noqa: E402
import run_exploratory_gemma4_e2b_it_g2_step2_train_cuda as old_s2  # noqa: E402
import run_exploratory_gemma4_e2b_it_item_q_swap_probe_cuda as iq_mod  # noqa: E402
import run_exploratory_gemma4_e2b_repair_pilot_cuda as gp_mod  # noqa: E402

REV_E2B_IT = g1_mod.REV_E2B_IT
N_LAYERS = 35
EARLY_LENS_LAYERS: tuple[int, ...] = tuple(range(19, 24))  # 19..23 inclusive
BAND_LAYERS: tuple[int, ...] = tuple(range(19, 30))        # 19..29 inclusive
LENS_LAYERS: tuple[int, ...] = tuple(range(19, 35))        # 19..34 inclusive
N_BOOT = 10000

SEED_GEN = 20262800
SEED_SPLIT = 20262801
SEED_CV = int(getattr(iq_mod, "SEED_CV", 20262802))
SEED_LR = int(getattr(iq_mod, "SEED_LR", 20262805))
assert SEED_CV == 20262802 and SEED_LR == 20262805
BOOT_SEED_Q2 = 20262808  # locked by AUTHOR'S NOTE 2026-12-08 11:05 PT
C_GRID: tuple[float, ...] = iq_mod.C_GRID

EXPECTED_GEN_SHA = "fc971fd3c880cc98ed6d2f34b71addbdf73a05501be57f087994774c971b3959"
EXPECTED_ITEM_Q_SCRIPT_SHA = "c577344251e5e23c05035166d1f160cb8cb5f61037687f59d77348e94f57ce3e"
EXPECTED_ITEM_Q_REPORT_SHA = "3887811ea13ba649c51ff0fba744bd7aa7909f9288b55790f056153f73ab7503"

VERBATIM_REFEREE_PREDS = {
    "Q2-P1": "Q2-P1: LATE_SUPPRESSION at k=3.",
    "Q2-P2": "Q2-P2 (low confidence): TRACKING_IN_SUPPRESSION at k=3.",
    "Q2-P3": "Q2-P3 (low confidence): TRACKING_BEYOND_START at k=3.",
    "Q2-P4": "Q2-P4 (low confidence): SLOT_OVER_OBJECT at no k.",
}


def default_v4_dir() -> Path:
    return SCRIPT_DIR.parent / "v4_reasoning_unlock"


def default_bbh_dir() -> Path:
    return Path.home() / "systemone/saved_livesync_ckpts/bbh_track_pinned"


def default_report_path() -> Path:
    return default_v4_dir() / "exploratory_gemma4_e2b_it_item_q2_suppression_report.json"


def paired_boot_diff(a: np.ndarray, b: np.ndarray, rng: np.random.Generator, n_boot: int = N_BOOT) -> dict[str, Any]:
    """Paired bootstrap of mean(a - b)."""
    va = np.asarray(a, dtype=np.float64)
    vb = np.asarray(b, dtype=np.float64)
    assert va.shape == vb.shape and va.ndim == 1 and len(va) > 0
    n = len(va)
    d = va - vb
    obs = float(d.mean())
    idx = rng.integers(0, n, size=(n_boot, n))
    means = d[idx].mean(axis=1)
    lo = float(np.percentile(means, 2.5))
    hi = float(np.percentile(means, 97.5))
    return {
        "n_items": n,
        "a_mean": round(float(va.mean()), 6),
        "b_mean": round(float(vb.mean()), 6),
        "diff_a_minus_b": round(obs, 6),
        "obs_gt_zero_unrounded": bool(obs > 0.0),
        "ci95": [round(lo, 6), round(hi, 6)],
        "excludes_zero": bool(lo > 0.0 or hi < 0.0),
        "a_strictly_gt_b_ci": bool(obs > 0.0 and lo > 0.0),
    }


def two_sample_boot_diff(
    x: np.ndarray, y: np.ndarray, rng: np.random.Generator, n_boot: int = N_BOOT
) -> dict[str, Any]:
    """Independent two-sample bootstrap of mean(x) - mean(y)."""
    vx = np.asarray(x, dtype=np.float64)
    vy = np.asarray(y, dtype=np.float64)
    assert vx.ndim == 1 and vy.ndim == 1 and len(vx) > 0 and len(vy) > 0
    obs = float(vx.mean() - vy.mean())
    ix = rng.integers(0, len(vx), size=(n_boot, len(vx)))
    iy = rng.integers(0, len(vy), size=(n_boot, len(vy)))
    diffs = vx[ix].mean(axis=1) - vy[iy].mean(axis=1)
    lo = float(np.percentile(diffs, 2.5))
    hi = float(np.percentile(diffs, 97.5))
    return {
        "n_x": int(len(vx)),
        "n_y": int(len(vy)),
        "x_mean": round(float(vx.mean()), 5),
        "y_mean": round(float(vy.mean()), 5),
        "diff_x_minus_y": round(obs, 5),
        "obs_gt_zero_unrounded": bool(obs > 0.0),
        "ci95": [round(lo, 5), round(hi, 5)],
        "excludes_zero": bool(lo > 0.0 or hi < 0.0),
        "x_strictly_gt_y_ci": bool(obs > 0.0 and lo > 0.0),
    }


def is_never_swapped(item: dict[str, Any]) -> bool:
    """True iff queried person's opening index q_open_pos appears in zero swap pairs."""
    qp = int(item["q_open_pos"])
    return all(qp != int(da) and qp != int(db) for da, db in item["swaps"])


def fit_eval_onehot_unstd_cv(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_te: np.ndarray,
    y_te: np.ndarray,
    c_grid: tuple[float, ...],
    cv_seed: int,
    lr_seed: int,
) -> dict[str, Any]:
    """Companion unstandardized L2 multinomial LR on start_obj_id one-hot (same 5-fold CV & C_GRID)."""
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=cv_seed)
    folds = list(skf.split(X_tr, y_tr))
    cv_scores = []
    for c_val in c_grid:
        ok_tot = 0
        for fi, vi in folds:
            clf = LogisticRegression(C=float(c_val), l1_ratio=0.0, solver="lbfgs", max_iter=1000, random_state=lr_seed)
            clf.fit(X_tr[fi], y_tr[fi])
            ok_tot += int(np.sum(clf.predict(X_tr[vi]) == y_tr[vi]))
        cv_scores.append(ok_tot / len(y_tr))
    best_idx = 0
    for i in range(1, len(c_grid)):
        if cv_scores[i] > cv_scores[best_idx] + 1e-12:
            best_idx = i
    best_c = float(c_grid[best_idx])
    clf_f = LogisticRegression(C=best_c, l1_ratio=0.0, solver="lbfgs", max_iter=1000, random_state=lr_seed)
    clf_f.fit(X_tr, y_tr)
    ok_te = (clf_f.predict(X_te) == y_te).astype(np.float64)
    return {
        "test_acc": round(float(ok_te.mean()), 6),
        "n_test_correct": int(ok_te.sum()),
        "best_C": best_c,
        "best_cv_acc": round(float(cv_scores[best_idx]), 6),
        "ok_vec": ok_te,
    }


def compute_start_margin_by_layer(
    logits_k: np.ndarray, start_ids: np.ndarray
) -> np.ndarray:
    """m_i = logit(start_i) - max_{j != start_i} logit(j) over k candidate object tokens."""
    n, k = logits_k.shape
    out = np.empty(n, dtype=np.float64)
    for i in range(n):
        st = int(start_ids[i])
        row = logits_k[i]
        best_other = max(float(row[j]) for j in range(k) if j != st)
        out[i] = float(row[st]) - best_other
    return out


def classify_q2_labels_for_k(
    k: int,
    eq_means_all: dict[int, float],
    eq_means_test: dict[int, float],
    l34_twosamp_all: dict[str, Any],
    l34_twosamp_test: dict[str, Any],
    boot_probe_vs_best_start: dict[str, Any],
    boot_opos_vs_prim: dict[str, Any],
) -> dict[str, Any]:
    """Exact 11:05 PT per-k labels."""
    def _late_sup(eq_m: dict[int, float]) -> dict[str, Any]:
        early_pos = [l for l in EARLY_LENS_LAYERS if eq_m[l] > 0.0]
        l34_neg = eq_m[34] < 0.0
        return {
            "triggered": bool(len(early_pos) > 0 and l34_neg),
            "early_layers_L19_23_gt_0": early_pos,
            "max_early_L19_23_mean_m": round(max(eq_m[l] for l in EARLY_LENS_LAYERS), 5),
            "L34_mean_m": round(eq_m[34], 5),
        }

    ls_all = _late_sup(eq_means_all)
    ls_test = _late_sup(eq_means_test)
    tis_all = bool(l34_twosamp_all["x_strictly_gt_y_ci"])
    tis_test = bool(l34_twosamp_test["x_strictly_gt_y_ci"])
    tbs = bool(boot_probe_vs_best_start["a_strictly_gt_b_ci"])
    soo = bool(boot_opos_vs_prim["a_strictly_gt_b_ci"])

    active = []
    if ls_all["triggered"]:
        active.append("LATE_SUPPRESSION")
    active.append("TRACKING_IN_SUPPRESSION" if tis_all else "NO_CONDITIONAL_DIFFERENCE")
    if tbs:
        active.append("TRACKING_BEYOND_START")
    if soo:
        active.append("SLOT_OVER_OBJECT")

    return {
        "k": k,
        "active_labels": active,
        "LATE_SUPPRESSION": ls_all["triggered"],
        "LATE_SUPPRESSION_all300": ls_all,
        "LATE_SUPPRESSION_test150_companion": ls_test,
        "LATE_SUPPRESSION_all_and_test_agree": ls_all["triggered"] == ls_test["triggered"],
        "suppression_conditional_label": ("TRACKING_IN_SUPPRESSION" if tis_all else "NO_CONDITIONAL_DIFFERENCE"),
        "TRACKING_IN_SUPPRESSION": tis_all,
        "TRACKING_IN_SUPPRESSION_test150_companion": tis_test,
        "TRACKING_IN_SUPPRESSION_all_and_test_agree": tis_all == tis_test,
        "TRACKING_BEYOND_START": tbs,
        "SLOT_OVER_OBJECT": soo,
    }


def score_referee_q2(labels_by_k: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Score verbatim blind 11:05 PT referee predictions Q2-P1..Q2-P4."""
    p1 = bool(labels_by_k["3"]["LATE_SUPPRESSION"])
    p2 = bool(labels_by_k["3"]["TRACKING_IN_SUPPRESSION"])
    p3 = bool(labels_by_k["3"]["TRACKING_BEYOND_START"])
    soo_ks = [int(k) for k in ("3", "5", "7") if labels_by_k[k]["SLOT_OVER_OBJECT"]]
    p4 = len(soo_ks) == 0

    checks = {
        "Q2_P1_LATE_SUPPRESSION_at_k3": {
            "verbatim": VERBATIM_REFEREE_PREDS["Q2-P1"],
            "match": p1,
            "observed_all300": p1,
            "observed_test150": labels_by_k["3"]["LATE_SUPPRESSION_test150_companion"]["triggered"],
        },
        "Q2_P2_TRACKING_IN_SUPPRESSION_at_k3_low_conf": {
            "verbatim": VERBATIM_REFEREE_PREDS["Q2-P2"],
            "confidence": "low",
            "match": p2,
            "observed_all300": labels_by_k["3"]["suppression_conditional_label"],
            "observed_test150": (
                "TRACKING_IN_SUPPRESSION" if labels_by_k["3"]["TRACKING_IN_SUPPRESSION_test150_companion"] else "NO_CONDITIONAL_DIFFERENCE"
            ),
        },
        "Q2_P3_TRACKING_BEYOND_START_at_k3_low_conf": {
            "verbatim": VERBATIM_REFEREE_PREDS["Q2-P3"],
            "confidence": "low",
            "match": p3,
            "observed": p3,
        },
        "Q2_P4_SLOT_OVER_OBJECT_at_no_k_low_conf": {
            "verbatim": VERBATIM_REFEREE_PREDS["Q2-P4"],
            "confidence": "low",
            "match": p4,
            "ks_with_SLOT_OVER_OBJECT": soo_ks,
        },
    }
    nm = sum(1 for v in checks.values() if v["match"])
    return {
        "status": "BLIND_BEFORE_PREREG_AND_RUN",
        "authority": "AUTHOR'S NOTE 2026-12-08 11:05 PT Item Q2",
        "n_matched": nm,
        "n_total": 4,
        "overall_match": nm == 4,
        "checks": checks,
    }


def mode_self_test() -> None:
    from transformers import AutoTokenizer

    assert BOOT_SEED_Q2 == 20262808
    assert old_s2.sha256_file(SCRIPT_DIR / "gen_item_q_swap_twins.py") == EXPECTED_GEN_SHA
    assert old_s2.sha256_file(SCRIPT_DIR / "run_exploratory_gemma4_e2b_it_item_q_swap_probe_cuda.py") == EXPECTED_ITEM_Q_SCRIPT_SHA
    iq_rep_p = default_v4_dir() / "exploratory_gemma4_e2b_it_item_q_swap_probe_report.json"
    assert old_s2.sha256_file(iq_rep_p) == EXPECTED_ITEM_Q_REPORT_SHA
    iq_rep = json.loads(iq_rep_p.read_text(encoding="utf-8"))

    # Regenerate exact Item Q twins & verify exact item_list_sha256 + never_swapped sanity!
    all_items, gmeta = gen_q.generate_all_twins(SEED_GEN, SEED_SPLIT, gen_q.N_PER_K, gen_q.N_TRAIN, default_bbh_dir())
    ns_counts = {}
    for k in gen_q.K_VALUES:
        ks = str(k)
        assert gmeta["per_k"][ks]["item_list_sha256"] == iq_rep["generator_metadata"]["per_k"][ks]["item_list_sha256"]
        assert gmeta["per_k"][ks]["train_indices"] == iq_rep["generator_metadata"]["per_k"][ks]["train_indices"]
        assert gmeta["per_k"][ks]["test_indices"] == iq_rep["generator_metadata"]["per_k"][ks]["test_indices"]
        # Verify all downstream iq_rep key paths before GPU forward pass
        _ = float(iq_rep["untouched_output_by_k"][ks]["all_n300"]["acc"])
        _ = float(iq_rep["untouched_output_by_k"][ks]["probe_test_n150"]["acc"])
        for li in BAND_LAYERS:
            _ = float(iq_rep["untouched_probes_layers_0_34"][ks]["primary_final_obj_id"][str(li)]["test_acc"])
            _ = float(iq_rep["untouched_probes_layers_0_34"][ks]["companion_b_final_obj_open_pos"][str(li)]["test_acc"])
        eq_its = [it for it in all_items[k] if it["final_eq_start"]]
        ns = sum(is_never_swapped(it) for it in eq_its)
        # Never-swapped MUST imply final == start!
        for it in all_items[k]:
            if is_never_swapped(it):
                assert it["final_eq_start"], (k, it["idx"])
        ns_counts[k] = (ns, len(eq_its) - ns, len(eq_its))

    # Margin unit check (verify post-softcap logits margin == log_softmax margin exactly!)
    L_mock = np.array([[2.0, 5.0, -1.0], [4.0, 1.0, 4.0]])
    s_mock = np.array([0, 2])
    m_raw = compute_start_margin_by_layer(L_mock, s_mock)
    assert np.allclose(m_raw, [-3.0, 0.0], atol=1e-12)
    lsm_mock = L_mock - np.log(np.sum(np.exp(L_mock), axis=1, keepdims=True))
    assert np.allclose(m_raw, compute_start_margin_by_layer(lsm_mock, s_mock), atol=1e-12)

    # Live smoke-test of iq_mod.fit_eval_l2_logistic_cv + fit_eval_onehot_unstd_cv + JSON-serializability
    tr_k3 = np.asarray(gmeta["per_k"]["3"]["train_indices"], dtype=np.int64)
    te_k3 = np.asarray(gmeta["per_k"]["3"]["test_indices"], dtype=np.int64)
    assert sum(all_items[3][int(i)]["final_eq_start"] for i in te_k3) == 55  # 55/150 = 0.366667!
    st_k3 = np.asarray([it["start_obj_id"] for it in all_items[3]], dtype=np.int64)
    fn_k3 = np.asarray([it["final_obj_id"] for it in all_items[3]], dtype=np.int64)
    X_oh_tr3 = np.eye(3, dtype=np.float64)[st_k3[tr_k3]]
    X_oh_te3 = np.eye(3, dtype=np.float64)[st_k3[te_k3]]
    sm_std = iq_mod.fit_eval_l2_logistic_cv(X_oh_tr3, fn_k3[tr_k3], X_oh_te3, fn_k3[te_k3], C_GRID, SEED_CV, SEED_LR)
    ok_sm_std = sm_std.pop("ok_vec")
    assert ok_sm_std.shape == (len(te_k3),)
    assert "test_acc" in sm_std
    json.dumps(sm_std)
    sm_unstd = fit_eval_onehot_unstd_cv(X_oh_tr3, fn_k3[tr_k3], X_oh_te3, fn_k3[te_k3], C_GRID, SEED_CV, SEED_LR)
    ok_sm_unstd = sm_unstd.pop("ok_vec")
    assert ok_sm_unstd.shape == (len(te_k3),)
    json.dumps(sm_unstd)

    # Exact integer-count tie-break unit check (prevents 55/150 rounded 0.366667 > 0.3666666... bug)
    ok_tie_a = np.zeros(150, dtype=np.float64); ok_tie_a[:55] = 1.0
    ok_tie_b = np.zeros(150, dtype=np.float64); ok_tie_b[:55] = 1.0
    assert not (int(np.sum(ok_tie_b)) > int(np.sum(ok_tie_a)))
    assert int(np.sum(ok_tie_b)) == int(np.sum(ok_tie_a)) == 55

    # Bootstrap helper smoke-tests
    rng_t = np.random.default_rng(12345)
    pb_t = paired_boot_diff(np.ones(20), np.zeros(20), rng_t, n_boot=200)
    assert pb_t["a_strictly_gt_b_ci"] is True and pb_t["diff_a_minus_b"] == 1.0
    ts_t = two_sample_boot_diff(np.ones(20), np.zeros(20), rng_t, n_boot=200)
    assert ts_t["x_strictly_gt_y_ci"] is True and ts_t["diff_x_minus_y"] == 1.0
    json.dumps({"pb": pb_t, "ts": ts_t})

    # Label & referee boundary unit checks (incl. L24-only positive must NOT trigger LATE_SUPPRESSION!)
    eq_pos = {l: (1.0 if l == 20 else -0.5) for l in LENS_LAYERS}
    eq_l24_only = {l: (1.0 if l == 24 else -0.5) for l in LENS_LAYERS}
    ts_ok = {"diff_x_minus_y": 0.5, "x_strictly_gt_y_ci": True}
    ts_no = {"diff_x_minus_y": 0.5, "x_strictly_gt_y_ci": False}
    pb_ok = {"diff_a_minus_b": 0.1, "a_strictly_gt_b_ci": True}
    pb_no = {"diff_a_minus_b": 0.1, "a_strictly_gt_b_ci": False}
    l3 = classify_q2_labels_for_k(3, eq_pos, eq_pos, ts_ok, ts_ok, pb_ok, pb_no)
    l3_l24 = classify_q2_labels_for_k(3, eq_l24_only, eq_l24_only, ts_no, ts_no, pb_no, pb_no)
    assert not l3_l24["LATE_SUPPRESSION"]
    l5 = classify_q2_labels_for_k(5, {l: -1.0 for l in LENS_LAYERS}, {l: -1.0 for l in LENS_LAYERS}, ts_no, ts_no, pb_no, pb_no)
    l7 = dict(l5, k=7)
    assert l3["LATE_SUPPRESSION"] and l3["TRACKING_IN_SUPPRESSION"] and l3["TRACKING_BEYOND_START"] and not l3["SLOT_OVER_OBJECT"]
    assert score_referee_q2({"3": l3, "5": l5, "7": l7})["n_matched"] == 4
    l7_soo = classify_q2_labels_for_k(7, {l: -1.0 for l in LENS_LAYERS}, {l: -1.0 for l in LENS_LAYERS}, ts_no, ts_no, pb_no, pb_ok)
    assert score_referee_q2({"3": l3, "5": l5, "7": l7_soo})["checks"]["Q2_P4_SLOT_OVER_OBJECT_at_no_k_low_conf"]["match"] is False

    # Tokenizer seam check
    snap_it = Path.home() / ".cache/huggingface/hub/models--google--gemma-4-E2B-it/snapshots" / REV_E2B_IT
    gtok = AutoTokenizer.from_pretrained(str(snap_it), local_files_only=True)
    _, _, ta = iq_mod.build_and_verify_tokenized_items(gtok, all_items)
    assert ta["n_items_checked"] == 900 and ta["n_seam_merges"] == 0

    with tempfile.TemporaryDirectory() as td:
        tp = Path(td) / "q2.json"
        old_s2.atomic_write_json(tp, {"ok": True})
        assert json.loads(tp.read_text(encoding="utf-8"))["ok"] is True

    print(
        f"SELF_TEST_OK: Item Q2 | boot_seed={BOOT_SEED_Q2} | exact Item Q twin parity (900/900) | "
        f"final==start (never_swapped, swapped, total) all300={ns_counts}."
    )


def mode_run(args: argparse.Namespace) -> None:
    import torch
    from transformers import AutoTokenizer

    t0 = time.time()
    assert torch.cuda.is_available()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")

    rep_path = Path(args.report_path) if args.report_path else default_report_path()
    assert old_s2.sha256_file(SCRIPT_DIR / "gen_item_q_swap_twins.py") == EXPECTED_GEN_SHA
    assert old_s2.sha256_file(SCRIPT_DIR / "run_exploratory_gemma4_e2b_it_item_q_swap_probe_cuda.py") == EXPECTED_ITEM_Q_SCRIPT_SHA
    iq_rep_p = default_v4_dir() / "exploratory_gemma4_e2b_it_item_q_swap_probe_report.json"
    assert old_s2.sha256_file(iq_rep_p) == EXPECTED_ITEM_Q_REPORT_SHA
    iq_rep = json.loads(iq_rep_p.read_text(encoding="utf-8"))

    all_items, gmeta = gen_q.generate_all_twins(SEED_GEN, SEED_SPLIT, gen_q.N_PER_K, gen_q.N_TRAIN, default_bbh_dir())
    for k in gen_q.K_VALUES:
        assert gmeta["per_k"][str(k)]["item_list_sha256"] == iq_rep["generator_metadata"]["per_k"][str(k)]["item_list_sha256"]
        assert gmeta["per_k"][str(k)]["train_indices"] == iq_rep["generator_metadata"]["per_k"][str(k)]["train_indices"]
        assert gmeta["per_k"][str(k)]["test_indices"] == iq_rep["generator_metadata"]["per_k"][str(k)]["test_indices"]

    snap_it = Path.home() / ".cache/huggingface/hub/models--google--gemma-4-E2B-it/snapshots" / REV_E2B_IT
    gtok = AutoTokenizer.from_pretrained(str(snap_it), local_files_only=True)
    seq_by_k, cand_tids_by_k, tok_audit = iq_mod.build_and_verify_tokenized_items(gtok, all_items)

    # Load SINGLE untouched GPU model (forward-only, 0 training, TF32 off)
    print(f"[MODEL] Loading untouched google/gemma-4-E2B-it@{REV_E2B_IT[:12]} (TF32=False, 0 training)...", flush=True)
    model, lm, layers, norm_mod, lm_head, softcap = gc_mod.load_base_model(snap_it, "gemma4")
    for p in model.parameters():
        p.requires_grad_(False)
    model.eval()
    gp_mod.set_gemma_attn_impl(model, "sdpa")
    assert len(layers) == N_LAYERS
    assert getattr(lm_head, "bias", None) is None, "Expected bias-free lm_head"
    dev = lm_head.weight.device
    W_lm_f32 = lm_head.weight.detach().float()
    sc_val = float(softcap)
    assert abs(sc_val - 30.0) < 1e-6
    norm_dtype = norm_mod.weight.dtype

    resids_band_by_k: dict[int, dict[int, np.ndarray]] = {}
    lens_logits_by_k: dict[int, dict[int, np.ndarray]] = {}
    parity_checks: dict[str, Any] = {}

    for k in gen_q.K_VALUES:
        gids = [it["final_obj_id"] for it in all_items[k]]
        ur = iq_mod._forward_eval_k(lm, layers, W_lm_f32, sc_val, seq_by_k[k], cand_tids_by_k[k], gids, dev, capture_residuals=True)
        R = ur.pop("residuals")  # (300, 35, 1536) float32
        resids_band_by_k[k] = {li: R[:, li, :].copy() for li in BAND_LAYERS}

        cand_t = torch.tensor(cand_tids_by_k[k], dtype=torch.long, device=dev)
        assert cand_t.ndim == 1 and int(cand_t.shape[0]) == k, (k, tuple(cand_t.shape))
        # Softcap (30 * tanh(x/30)) is elementwise, so slicing the k candidate rows before matmul is exact.
        W_cand_t = W_lm_f32.index_select(0, cand_t).t().contiguous()
        ll_k: dict[int, np.ndarray] = {}
        diff_m: float | None = None
        lsm_ref = np.asarray(ur["raw_k_lsm"], dtype=np.float64)
        with torch.no_grad():
            for li in LENS_LAYERS:
                h_t = torch.from_numpy(R[:, li, :]).to(device=dev, dtype=norm_dtype)
                hn = norm_mod(h_t).float()
                logits_k = hn @ W_cand_t
                if sc_val > 0.0:
                    logits_k = float(sc_val) * torch.tanh(logits_k / float(sc_val))
                kv = logits_k.cpu().to(torch.float64).numpy()
                ll_k[li] = kv
                if li == 34:
                    # Compare logit margin differences vs raw_k_lsm (additively invariant to log Z!)
                    diff_m = float(np.max(np.abs((kv - kv[:, :1]) - (lsm_ref - lsm_ref[:, :1]))))
                    assert diff_m < 1e-4, (k, diff_m)
                del h_t, hn, logits_k
        assert diff_m is not None
        del W_cand_t, cand_t, R
        lens_logits_by_k[k] = ll_k

        acc_all = float(np.mean(np.argmax(lsm_ref, axis=1) == np.asarray(gids)))
        te_ix = gmeta["per_k"][str(k)]["test_indices"]
        acc_te = float(np.mean(np.argmax(lsm_ref[te_ix], axis=1) == np.asarray(gids)[te_ix]))
        iq_acc_all = float(iq_rep["untouched_output_by_k"][str(k)]["all_n300"]["acc"])
        iq_acc_te = float(iq_rep["untouched_output_by_k"][str(k)]["probe_test_n150"]["acc"])
        if abs(acc_all - iq_acc_all) > 1e-6 or abs(acc_te - iq_acc_te) > 1e-6:
            print(f"  [WARN PARITY k={k}] acc_all={acc_all:.6f} vs Q={iq_acc_all:.6f}; acc_te={acc_te:.6f} vs Q={iq_acc_te:.6f}", flush=True)
        parity_checks[f"k{k}"] = {
            "L34_rel_logit_diff_vs_output": float(f"{diff_m:.3e}"),
            "acc_all300": round(acc_all, 6),
            "item_q_acc_all300": iq_acc_all,
            "diff_all300_vs_item_q": round(acc_all - iq_acc_all, 6),
            "acc_test150": round(acc_te, 6),
            "item_q_acc_test150": iq_acc_te,
            "diff_test150_vs_item_q": round(acc_te - iq_acc_te, 6),
        }
        del ur, lsm_ref
        print(f"  [FWD k={k}] acc_all={acc_all:.4f} (Q={iq_acc_all:.4f}) acc_te={acc_te:.4f} (Q={iq_acc_te:.4f}) L34_diff={diff_m:.1e}", flush=True)

    # Unload GPU cleanly BEFORE CPU probes & bootstraps
    del W_lm_f32, norm_mod, lm_head, layers, lm, model
    gc.collect()
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    resid_mb = round(torch.cuda.memory_allocated() / (1024.0 * 1024.0), 2)
    assert resid_mb < 128.0, f"Residual VRAM {resid_mb} MB >= 128 MB"
    print(f"[GPU UNLOADED] residual_vram={resid_mb:.2f} MB. Running (a)/(b)/(c) analysis...", flush=True)

    rng_boot = np.random.default_rng(BOOT_SEED_Q2)
    part_a: dict[str, Any] = {}
    part_b: dict[str, Any] = {}
    part_c: dict[str, Any] = {}
    labels_by_k: dict[str, dict[str, Any]] = {}

    for k in gen_q.K_VALUES:
        ks = str(k)
        items = all_items[k]
        n = len(items)
        tr_ix = np.asarray(gmeta["per_k"][ks]["train_indices"], dtype=np.int64)
        te_ix = np.asarray(gmeta["per_k"][ks]["test_indices"], dtype=np.int64)
        start_all = np.asarray([it["start_obj_id"] for it in items], dtype=np.int64)
        final_all = np.asarray([it["final_obj_id"] for it in items], dtype=np.int64)
        opos_all = np.asarray([it["final_obj_open_pos"] for it in items], dtype=np.int64)
        eq_all = (final_all == start_all)
        ne_all = ~eq_all
        ns_all = np.asarray([is_never_swapped(it) for it in items], dtype=bool)
        assert np.all(eq_all[ns_all]), f"k={k}: never_swapped item with final != start!"
        ns_eq_all = eq_all & ns_all
        sw_eq_all = eq_all & (~ns_all)
        assert int(ns_eq_all.sum()) + int(sw_eq_all.sum()) == int(eq_all.sum())

        # ---- (a) Logit lens L19..34: m = logit(start) - max_{j != start} logit(j) ----
        te_mask = np.zeros(n, dtype=bool)
        te_mask[te_ix] = True
        assert int(eq_all.sum()) > 0 and int(ne_all.sum()) > 0
        assert int((eq_all & te_mask).sum()) > 0 and int((ne_all & te_mask).sum()) > 0

        def _grp_stat(m_vec: np.ndarray, mask: np.ndarray) -> dict[str, Any]:
            cnt = int(mask.sum())
            if cnt == 0:
                return {"n": 0, "mean": None, "std": None, "frac_gt_0": None}
            v = m_vec[mask]
            return {
                "n": cnt,
                "mean": round(float(v.mean()), 5),
                "std": round(float(v.std(ddof=1)), 5) if cnt > 1 else None,
                "frac_gt_0": round(float(np.mean(v > 0.0)), 5),
            }

        layers_a: dict[str, Any] = {}
        eq_means_all: dict[int, float] = {}
        eq_means_te: dict[int, float] = {}
        m_l34 = None
        for li in LENS_LAYERS:
            mv = compute_start_margin_by_layer(lens_logits_by_k[k][li], start_all)
            if li == 34:
                m_l34 = mv
            eq_means_all[li] = float(mv[eq_all].mean())
            eq_means_te[li] = float(mv[eq_all & te_mask].mean())
            layers_a[str(li)] = {
                "all_n300": {
                    "final_eq_start": _grp_stat(mv, eq_all),
                    "final_ne_start": _grp_stat(mv, ne_all),
                    "final_eq_start_never_swapped": _grp_stat(mv, ns_eq_all),
                    "final_eq_start_swapped": _grp_stat(mv, sw_eq_all),
                },
                "test_n150": {
                    "final_eq_start": _grp_stat(mv, eq_all & te_mask),
                    "final_ne_start": _grp_stat(mv, ne_all & te_mask),
                    "final_eq_start_never_swapped": _grp_stat(mv, ns_eq_all & te_mask),
                    "final_eq_start_swapped": _grp_stat(mv, sw_eq_all & te_mask),
                },
            }
        assert m_l34 is not None
        l34_ts_all = two_sample_boot_diff(m_l34[eq_all], m_l34[ne_all], rng_boot)
        l34_ts_te = two_sample_boot_diff(m_l34[eq_all & te_mask], m_l34[ne_all & te_mask], rng_boot)
        l34_sw_vs_ne_all = (
            two_sample_boot_diff(m_l34[sw_eq_all], m_l34[ne_all], rng_boot) if int(sw_eq_all.sum()) > 0 else None
        )
        part_a[ks] = {
            "definition": "m = logit(start) - max_{j != start} logit(j) over k candidate object tokens (post-softcap=30.0 fp32 logits)",
            "counts_all300": {
                "final_eq_start": int(eq_all.sum()),
                "final_ne_start": int(ne_all.sum()),
                "final_eq_start_never_swapped": int(ns_eq_all.sum()),
                "final_eq_start_swapped": int(sw_eq_all.sum()),
            },
            "counts_test150": {
                "final_eq_start": int((eq_all & te_mask).sum()),
                "final_ne_start": int((ne_all & te_mask).sum()),
                "final_eq_start_never_swapped": int((ns_eq_all & te_mask).sum()),
                "final_eq_start_swapped": int((sw_eq_all & te_mask).sum()),
            },
            "L34_eq_minus_ne_twosamp_boot_all300": l34_ts_all,
            "L34_eq_minus_ne_twosamp_boot_test150": l34_ts_te,
            "L34_swapped_eq_minus_ne_companion_all300": l34_sw_vs_ne_all,
            "layers_19_34": layers_a,
        }

        # ---- Fit L19..29 primary (final_obj_id) & open_pos probes (skip L0..18 & shuffles!) ----
        y_f_tr, y_f_te = final_all[tr_ix], final_all[te_ix]
        y_o_tr, y_o_te = opos_all[tr_ix], opos_all[te_ix]
        prim_by_l: dict[int, dict[str, Any]] = {}
        prim_ok_l: dict[int, np.ndarray] = {}
        opos_by_l: dict[int, dict[str, Any]] = {}
        opos_ok_l: dict[int, np.ndarray] = {}
        max_prim_diff_q = 0.0
        max_opos_diff_q = 0.0

        for li in BAND_LAYERS:
            Xtr = resids_band_by_k[k][li][tr_ix]
            Xte = resids_band_by_k[k][li][te_ix]
            rp = iq_mod.fit_eval_l2_logistic_cv(Xtr, y_f_tr, Xte, y_f_te, C_GRID, SEED_CV, SEED_LR)
            prim_ok_l[li] = rp.pop("ok_vec")
            prim_by_l[li] = rp
            ro = iq_mod.fit_eval_l2_logistic_cv(Xtr, y_o_tr, Xte, y_o_te, C_GRID, SEED_CV, SEED_LR)
            opos_ok_l[li] = ro.pop("ok_vec")
            opos_by_l[li] = ro

            qp = float(iq_rep["untouched_probes_layers_0_34"][ks]["primary_final_obj_id"][str(li)]["test_acc"])
            qo = float(iq_rep["untouched_probes_layers_0_34"][ks]["companion_b_final_obj_open_pos"][str(li)]["test_acc"])
            max_prim_diff_q = max(max_prim_diff_q, abs(rp["test_acc"] - qp))
            max_opos_diff_q = max(max_opos_diff_q, abs(ro["test_acc"] - qo))

        best_p_l = max(BAND_LAYERS, key=lambda l: (prim_by_l[l]["test_acc"], -l))
        best_o_l = max(BAND_LAYERS, key=lambda l: (opos_by_l[l]["test_acc"], -l))
        tied_p = [l for l in BAND_LAYERS if abs(prim_by_l[l]["test_acc"] - prim_by_l[best_p_l]["test_acc"]) < 1e-12]
        tied_o = [l for l in BAND_LAYERS if abs(opos_by_l[l]["test_acc"] - opos_by_l[best_o_l]["test_acc"]) < 1e-12]

        # ---- (b) Start-only baselines on probe-test (n = 150) ----
        ok_always_start = (start_all[te_ix] == y_f_te).astype(np.float64)
        n_ok_always = int(ok_always_start.sum())
        acc_always_start = float(ok_always_start.mean())

        X_oh_tr = np.eye(k, dtype=np.float64)[start_all[tr_ix]]
        X_oh_te = np.eye(k, dtype=np.float64)[start_all[te_ix]]
        oh_std = iq_mod.fit_eval_l2_logistic_cv(X_oh_tr, y_f_tr, X_oh_te, y_f_te, C_GRID, SEED_CV, SEED_LR)
        ok_oh_std = oh_std.pop("ok_vec")
        n_ok_oh_std = int(ok_oh_std.sum())
        oh_unstd = fit_eval_onehot_unstd_cv(X_oh_tr, y_f_tr, X_oh_te, y_f_te, C_GRID, SEED_CV, SEED_LR)
        ok_oh_unstd = oh_unstd.pop("ok_vec")
        n_ok_oh_unstd = int(ok_oh_unstd.sum())

        # Compare exact integer counts to avoid 6-decimal rounding artifacts (e.g. 55/150 -> 0.366667 > 0.3666666...).
        baseline_tied = bool(n_ok_oh_std == n_ok_always)
        baseline_tied_identical_preds = bool(baseline_tied and np.array_equal(ok_oh_std, ok_always_start))
        if n_ok_oh_std > n_ok_always:
            better_name = "start_onehot_lr_std"
            ok_better = ok_oh_std
            n_ok_better = n_ok_oh_std
        else:
            better_name = "always_start"
            ok_better = ok_always_start
            n_ok_better = n_ok_always
        acc_better = float(ok_better.mean())

        boot_vs_better = paired_boot_diff(prim_ok_l[best_p_l], ok_better, rng_boot)
        boot_vs_always = paired_boot_diff(prim_ok_l[best_p_l], ok_always_start, rng_boot)
        boot_vs_oh_std = paired_boot_diff(prim_ok_l[best_p_l], ok_oh_std, rng_boot)
        boot_vs_oh_unstd = paired_boot_diff(prim_ok_l[best_p_l], ok_oh_unstd, rng_boot)
        oh_unstd_beats_primary_better = bool(n_ok_oh_unstd > n_ok_better)
        if max_prim_diff_q > 1e-6 or max_opos_diff_q > 1e-6:
            print(f"  [WARN PROBE PARITY k={k}] max_prim_diff_q={max_prim_diff_q:.6f} max_opos_diff_q={max_opos_diff_q:.6f}", flush=True)

        part_b[ks] = {
            "best_band_primary_layer": int(best_p_l),
            "tied_best_primary_layers": tied_p,
            "best_band_primary_acc": prim_by_l[best_p_l]["test_acc"],
            "max_abs_primary_diff_vs_item_q": round(max_prim_diff_q, 6),
            "baseline_always_start": {
                "test_acc": round(acc_always_start, 6),
                "n_test_correct": n_ok_always,
                "n_test": int(len(ok_always_start)),
            },
            "baseline_start_onehot_lr_same_cv_std": oh_std,
            "baseline_start_onehot_lr_unstd_companion": oh_unstd,
            "better_baseline_name": better_name,
            "better_baseline_n_correct": n_ok_better,
            "better_baseline_acc": round(acc_better, 6),
            "baseline_tied": baseline_tied,
            "baseline_tied_identical_preds": baseline_tied_identical_preds,
            "oh_unstd_beats_primary_better": oh_unstd_beats_primary_better,
            "oh_unstd_would_change_tbs": bool(
                oh_unstd_beats_primary_better
                and (boot_vs_oh_unstd["a_strictly_gt_b_ci"] != boot_vs_better["a_strictly_gt_b_ci"])
            ),
            "primary_paired_boot_probe_minus_better_baseline": boot_vs_better,
            "companion_paired_boot_probe_minus_always_start": boot_vs_always,
            "companion_paired_boot_probe_minus_onehot_std": boot_vs_oh_std,
            "companion_paired_boot_probe_minus_onehot_unstd": boot_vs_oh_unstd,
            "primary_L19_29": {str(l): prim_by_l[l] for l in BAND_LAYERS},
        }

        # ---- (c) open_pos vs final_obj_id paired by item (probe-test n = 150) ----
        boot_c_prim = paired_boot_diff(opos_ok_l[best_o_l], prim_ok_l[best_p_l], rng_boot)
        boot_c_at_o = dict(boot_c_prim) if best_o_l == best_p_l else paired_boot_diff(opos_ok_l[best_o_l], prim_ok_l[best_o_l], rng_boot)
        boot_c_at_p = dict(boot_c_prim) if best_o_l == best_p_l else paired_boot_diff(opos_ok_l[best_p_l], prim_ok_l[best_p_l], rng_boot)
        part_c[ks] = {
            "best_band_open_pos_layer": int(best_o_l),
            "tied_best_open_pos_layers": tied_o,
            "best_band_open_pos_acc": opos_by_l[best_o_l]["test_acc"],
            "best_band_final_obj_id_layer": int(best_p_l),
            "best_band_final_obj_id_acc": prim_by_l[best_p_l]["test_acc"],
            "max_abs_open_pos_diff_vs_item_q": round(max_opos_diff_q, 6),
            "primary_paired_boot_own_peak_opos_minus_prim": boot_c_prim,
            "same_layer_at_opos_peak": {"layer": int(best_o_l), "boot": boot_c_at_o},
            "same_layer_at_prim_peak": {"layer": int(best_p_l), "boot": boot_c_at_p},
            "open_pos_L19_29": {str(l): opos_by_l[l] for l in BAND_LAYERS},
        }

        lbl = classify_q2_labels_for_k(k, eq_means_all, eq_means_te, l34_ts_all, l34_ts_te, boot_vs_better, boot_c_prim)
        labels_by_k[ks] = lbl
        print(
            f"  [Q2 k={k}] labels={lbl['active_labels']} | "
            f"L19-23_eq_max={lbl['LATE_SUPPRESSION_all300']['max_early_L19_23_mean_m']:+.2f} "
            f"L34_eq={l34_ts_all['x_mean']:+.2f} L34_ne={l34_ts_all['y_mean']:+.2f} "
            f"diff={l34_ts_all['diff_x_minus_y']:+.2f} CI={l34_ts_all['ci95']} | "
            f"probe L{best_p_l}={prim_by_l[best_p_l]['test_acc']:.4f} vs {better_name}={acc_better:.4f} "
            f"(d={boot_vs_better['diff_a_minus_b']:+.4f} CI={boot_vs_better['ci95']}) | "
            f"opos L{best_o_l}={opos_by_l[best_o_l]['test_acc']:.4f} (d={boot_c_prim['diff_a_minus_b']:+.4f} CI={boot_c_prim['ci95']})",
            flush=True,
        )

    ref_sc = score_referee_q2(labels_by_k)

    report = {
        "status": "OK",
        "experiment": "item_q2_suppression_and_fair_probe_baselines",
        "authority_ref": "AUTHOR'S NOTE 2026-12-08 11:05 PT Item Q2",
        "model_chat": f"google/gemma-4-E2B-it@{REV_E2B_IT}",
        "disclaimer": "Exploratory forward-only diagnostic on untouched model using exact Item Q non-BBH twins (0 training; 0 paper/ diffs; zero raw text stored).",
        "zero_text_stored": True,
        "code_executed": False,
        "allow_tf32": False,
        "seeds": {
            "seed_gen": SEED_GEN,
            "seed_split": SEED_SPLIT,
            "seed_cv": SEED_CV,
            "seed_lr": SEED_LR,
            "boot_seed_q2": BOOT_SEED_Q2,
        },
        "upstream_hashes": {
            "generator_fc971fd3": EXPECTED_GEN_SHA,
            "item_q_script": EXPECTED_ITEM_Q_SCRIPT_SHA,
            "item_q_report": EXPECTED_ITEM_Q_REPORT_SHA,
        },
        "tokenizer_seam_audit": tok_audit,
        "parity_vs_item_q_3887811e": parity_checks,
        "labels_by_k": labels_by_k,
        "referee_scorecard_1105pt": ref_sc,
        "part_a_start_suppression_logit_lens_19_34": part_a,
        "part_b_start_only_probe_baselines_test150": part_b,
        "part_c_open_pos_vs_final_obj_id_test150": part_c,
        "env": {"python": platform.python_version(), "host": platform.node()},
        "post_unload_vram_mb": resid_mb,
        "elapsed_sec": round(time.time() - t0, 2),
        "script_sha256": old_s2.sha256_file(Path(__file__)),
    }
    old_s2.atomic_write_json(rep_path, report)
    rep_sha = old_s2.sha256_file(rep_path)
    print(
        f"\n[DONE ITEM Q2] {rep_path.name} ({rep_path.stat().st_size} B, SHA={rep_sha}) "
        f"in {report['elapsed_sec']:.1f}s | ref={ref_sc['n_matched']}/{ref_sc['n_total']} | "
        f"post_vram={resid_mb:.2f} MB",
        flush=True,
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("self_test", "run"), required=True)
    ap.add_argument("--report-path", default=None)
    args = ap.parse_args()
    if args.mode == "self_test":
        mode_self_test()
    else:
        mode_run(args)


if __name__ == "__main__":
    main()
