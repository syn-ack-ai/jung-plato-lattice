#!/usr/bin/env python3
"""20:24 PT Item A: True fp32-tail X_struct KL(1.0) & q1/q0.5 split (10 trained vs 4 untrained guard cells).

Implements AUTHOR'S NOTE 2026-12-07 20:24 PT item A:
  - GPU forward-only, ZERO training, ZERO held-out items ever touch GPU.
  - Exact 6ed6f02 token weighting (uniform 1 single-token answer position per item across all
    1,120 = 14 x 80 X_struct non-test items, SHA 4244700d...).
  - Programmatically splits the 14 X_struct cells against the c67f00ed training manifest
    (nc_items family_tags) into:
      (i)  10 trained-family cells (800 items):
           s3a:prose_ledger_{not_recent,recent}, s3a:python_assign_{not_recent,recent},
           scope_V1:{prose,py_cmt}, c2:compute_inc:{A,A2,A3,B}
           (also sub-splits exact trained cells [8 cells, 640 items] vs compute_inc siblings A/A2 [2 cells, 160 items])
      (ii) 4 untrained guard cells (320 items):
           c2:var_shadowing:A, c2:var_shadowing:B, c2:pronoun_reference:A, c2:pronoun_reference:B
    Cross-asserts exact set equality with pb_mod.TESTC_XSTRUCT_C67F_OVERLAP_10 / UNTRAINED_4.
  - True fp32 tail replay (fp32 layers + fp32 weights + fp32 delta + fp32 W_lm + fp32 softcap=30
    + fp64 full-vocab per-item KL(p_0 || p_t)) at t in {0.25, 0.50, 0.75, 1.00}:
      * S_HEAD_TOP3 x 3 (s101/102/103) — L15..L34 (plus exploratory s101 step-100 companion)
      * S_HEAD_MED3 x 3 (s101/102/103) — L21..L34 (plus exploratory s101 step-100 companion)
      * TESTC_KFAC  x 3 (s101/102/103) — L27..L34
  - Asserts exact all-14 X_struct KL(t) parity vs committed 6ed6f02 (rel diff < 1e-6) on all
    TOP3 and MED3 deltas.
  - Scores blind 20:24 PT item A referee prediction on 3-seed means of group aggregates.
  - Exports reusable split helpers for Test D D1 (20:24 PT item C).

Exploratory open-book diagnostic only (0 paper/ diffs; zero raw prompt/reply text stored).
"""

from __future__ import annotations

import argparse
import copy
import gc
import json
import math
import os
import sys
import tempfile
import time
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")

import run_exploratory_gap_census_and_teacher_aim_cuda as gc_mod  # noqa: E402
import run_exploratory_gemma4_e2b_it_g1_find_cuda as g1_mod  # noqa: E402
import run_exploratory_gemma4_e2b_it_g2_step1_stack_cuda as g2s1_mod  # noqa: E402
import run_exploratory_gemma4_e2b_it_g2_step2_train_cuda as old_s2  # noqa: E402
import run_exploratory_gemma4_e2b_it_g2_step2_v0935_cuda as v0935  # noqa: E402
import run_exploratory_gemma4_e2b_it_protected_broad_cuda as pb_mod  # noqa: E402
import run_exploratory_gemma4_e2b_it_shead_d0_curvature_cuda as sd0_mod  # noqa: E402
import run_exploratory_gemma4_e2b_it_testb_replay_fisher_cuda as tb_mod  # noqa: E402
import run_exploratory_gemma4_e2b_it_testd_d0_curvature_cuda as d0_mod  # noqa: E402
import run_exploratory_gemma4_e2b_repair_pilot_cuda as gp_mod  # noqa: E402

REV_E2B_IT = g1_mod.REV_E2B_IT
T_GRID = d0_mod.T_GRID
TOUCHED_LAYERS: tuple[int, ...] = (15, 21, 24, 27, 29)

S_HEAD_TOP3: tuple[tuple[int, int], ...] = sd0_mod.S_HEAD_TOP3
S_HEAD_MED3: tuple[tuple[int, int], ...] = sd0_mod.S_HEAD_MED3
CHAT_OWN: tuple[tuple[int, int], ...] = tuple(v0935.CHAT_OWN)

EXPECTED_SHEAD_D0_SHA = "a50ebfe31bf9071b66b479412df029e4772df78e1ab604454b68fac8802b67c6"
EXPECTED_TESTC_SHA = "035559f2b4b9365f2c941984f0a90b9a97392723f1cf69355424c721b7cc8c44"
EXPECTED_ORIG_D0_SHA = "13fdb47763b45e2478431cf2e7a4b0696de15aa8d265f77497e2ff377df3535f"
EXPECTED_XSTRUCT_FULL_SHA = d0_mod.EXPECTED_XSTRUCT_FULL_SHA


def default_v4_dir() -> Path:
    return SCRIPT_DIR.parent / "v4_reasoning_unlock"


def default_report_path() -> Path:
    return default_v4_dir() / "exploratory_gemma4_e2b_it_xstruct_kl_split_report.json"


def _canonical_family_from_train_tag(ftag: str) -> str:
    """Map a c67f00ed family_tag deterministically to its canonical family key."""
    if ftag.startswith("cinc_"):
        return "compute_inc"
    if ftag.startswith("scope_V1_"):
        return "scope_V1"
    if ftag.startswith("scope_V2_"):
        return "scope_V2"
    if ftag.startswith("lk2_") or ftag.startswith("lk3_"):
        body = ftag[4:]
        for suf in ("_nr", "_r"):
            if body.endswith(suf):
                return body[: -len(suf)]
        return body
    return ftag


def _canonical_family_from_xstruct_tag(xtag: str) -> str:
    """Map an X_struct cell tag deterministically to its canonical family key."""
    if xtag.startswith("c2:"):
        return xtag.split(":")[1]
    if xtag.startswith("scope_V1:"):
        return "scope_V1"
    if xtag.startswith("s3a:"):
        body = xtag[4:]
        for suf in ("_not_recent", "_recent"):
            if body.endswith(suf):
                return body[: -len(suf)]
        return body
    return xtag


def classify_xstruct_against_c67f_manifest(
    xs_tags: list[str],
    train_family_tags: list[str],
) -> dict[str, Any]:
    """Programmatically split X_struct cells into trained-family vs untrained-guard vs c67f00ed manifest."""
    tr_cnt = Counter(train_family_tags)
    tr_fams = {_canonical_family_from_train_tag(ft) for ft in tr_cnt}
    xs_cnt = Counter(xs_tags)
    all_cells = sorted(xs_cnt.keys())

    trained_cells: list[str] = []
    guard_cells: list[str] = []
    exact_cells: list[str] = []
    sibling_cells: list[str] = []
    cell_manifest: dict[str, Any] = {}

    for cell in all_cells:
        cfam = _canonical_family_from_xstruct_tag(cell)
        matched_tr = sorted(ft for ft in tr_cnt if _canonical_family_from_train_tag(ft) == cfam)
        is_trained = cfam in tr_fams
        if is_trained:
            trained_cells.append(cell)
            # Distinguish exact compute_inc:A3/B vs same-family compute_inc:A/A2
            if cell in ("c2:compute_inc:A", "c2:compute_inc:A2"):
                sub = "trained_family_sibling_variant"
                sibling_cells.append(cell)
            else:
                sub = "trained_exact_cell_or_format"
                exact_cells.append(cell)
        else:
            guard_cells.append(cell)
            sub = "untrained_guard"
        cell_manifest[cell] = {
            "n_items": int(xs_cnt[cell]),
            "canonical_family": cfam,
            "in_c67f00ed_train_manifest": is_trained,
            "subgroup": sub,
            "matched_c67f00ed_tags": matched_tr,
            "matched_c67f00ed_item_count": int(sum(tr_cnt[ft] for ft in matched_tr)),
        }

    # Cross-assert exact match with pb_mod constants
    exp_tr = {c for c, _, _ in pb_mod.TESTC_XSTRUCT_C67F_OVERLAP_10}
    exp_gd = set(pb_mod.TESTC_XSTRUCT_UNTRAINED_4)
    assert set(trained_cells) == exp_tr and len(trained_cells) == 10, (trained_cells, exp_tr)
    assert set(guard_cells) == exp_gd and len(guard_cells) == 4, (guard_cells, exp_gd)
    assert len(exact_cells) == 8 and len(sibling_cells) == 2, (exact_cells, sibling_cells)

    idx_by_cell = {c: np.array([i for i, tg in enumerate(xs_tags) if tg == c], dtype=np.int64) for c in all_cells}
    idx_tr = np.sort(np.concatenate([idx_by_cell[c] for c in trained_cells]))
    idx_gd = np.sort(np.concatenate([idx_by_cell[c] for c in guard_cells]))
    idx_ex = np.sort(np.concatenate([idx_by_cell[c] for c in exact_cells]))
    idx_sb = np.sort(np.concatenate([idx_by_cell[c] for c in sibling_cells]))
    assert len(idx_tr) == 800 and len(idx_gd) == 320 and len(idx_tr) + len(idx_gd) == len(xs_tags) == 1120

    return {
        "n_total": len(xs_tags),
        "n_cells": len(all_cells),
        "trained_10_cells": trained_cells,
        "guard_4_cells": guard_cells,
        "trained_exact_8_cells": exact_cells,
        "trained_sibling_2_cells": sibling_cells,
        "n_trained_10": int(len(idx_tr)),
        "n_guard_4": int(len(idx_gd)),
        "cell_manifest": cell_manifest,
        "idx_by_cell": idx_by_cell,
        "idx_groups": {
            "all_14": np.arange(len(xs_tags), dtype=np.int64),
            "trained_10": idx_tr,
            "guard_4": idx_gd,
            "trained_exact_8": idx_ex,
            "trained_sibling_2": idx_sb,
        },
        "c67f00ed_canonical_families": sorted(tr_fams),
    }


def per_item_fp64_kl_fp32_head(
    h0_f32: Any,
    ht_f32: Any,
    W_f32: Any,
    softcap: float,
    chunk: int = 32,
) -> np.ndarray:
    """Exact per-item fp32 matmul + fp32 softcap + fp64 full-vocab KL(p_0 || p_t)."""
    import torch
    import torch.nn.functional as F

    n = int(h0_f32.shape[0])
    dev = W_f32.device
    out = np.empty(n, dtype=np.float64)
    with torch.no_grad():
        for st in range(0, n, chunk):
            ed = min(n, st + chunk)
            lg0 = gp_mod.apply_softcap(F.linear(h0_f32[st:ed].to(dev), W_f32), softcap)
            lgt = gp_mod.apply_softcap(F.linear(ht_f32[st:ed].to(dev), W_f32), softcap)
            lp0 = F.log_softmax(lg0, dim=-1).double()
            lpt = F.log_softmax(lgt, dim=-1).double()
            kl_vec = (lp0.exp() * (lp0 - lpt)).sum(dim=-1)
            out[st:ed] = kl_vec.cpu().numpy()
            del lg0, lgt, lp0, lpt, kl_vec
    return out


def summarize_xstruct_split_from_per_item_kl(
    kl_vecs_by_t: dict[str, np.ndarray],
    split_info: dict[str, Any],
) -> dict[str, Any]:
    """Reusable helper (also for D1 per 20:24 PT item C): group aggregates, shares, and 14 per-cell curves."""
    all_sum_1 = float(kl_vecs_by_t["1.00"].sum())
    groups_out: dict[str, Any] = {}
    for gname, idxs in split_info["idx_groups"].items():
        kl_by_t = {tk: float(kl_vecs_by_t[tk][idxs].mean()) for tk in kl_vecs_by_t}
        curve = d0_mod.summarize_line_curve(kl_by_t, None)
        s1 = float(kl_vecs_by_t["1.00"][idxs].sum())
        share_1 = (s1 / all_sum_1) if all_sum_1 > 0.0 else 0.0
        groups_out[gname] = {
            "n_items": int(len(idxs)),
            "sum_kl_1p0": float(f"{s1:.8e}"),
            "share_of_total_xstruct_kl_1p0": round(share_1, 6),
            "item_weight_share": round(len(idxs) / split_info["n_total"], 6),
            "median_item_kl_1p0": float(f"{float(np.median(kl_vecs_by_t['1.00'][idxs])):.8e}"),
            "p90_item_kl_1p0": float(f"{float(np.percentile(kl_vecs_by_t['1.00'][idxs], 90)):.8e}"),
            "max_item_kl_1p0": float(f"{float(np.max(kl_vecs_by_t['1.00'][idxs])):.8e}"),
            **curve,
        }

    # Verify exact additivity: sum(trained_10) + sum(guard_4) == sum(all_14)
    st_sum = float(kl_vecs_by_t["1.00"][split_info["idx_groups"]["trained_10"]].sum())
    gd_sum = float(kl_vecs_by_t["1.00"][split_info["idx_groups"]["guard_4"]].sum())
    assert abs((st_sum + gd_sum) - all_sum_1) <= 1e-12 * max(1.0, all_sum_1)

    cells_out: dict[str, Any] = {}
    for cell, idxs in split_info["idx_by_cell"].items():
        kl_by_t = {tk: float(kl_vecs_by_t[tk][idxs].mean()) for tk in kl_vecs_by_t}
        curve = d0_mod.summarize_line_curve(kl_by_t, None)
        s1 = float(kl_vecs_by_t["1.00"][idxs].sum())
        cells_out[cell] = {
            "n_items": int(len(idxs)),
            "in_c67f00ed": bool(split_info["cell_manifest"][cell]["in_c67f00ed_train_manifest"]),
            "subgroup": split_info["cell_manifest"][cell]["subgroup"],
            "share_of_total_xstruct_kl_1p0": round((s1 / all_sum_1) if all_sum_1 > 0.0 else 0.0, 6),
            **curve,
        }
    return {"groups": groups_out, "per_cell": cells_out}


def aggregate_arm_splits(recs: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute 3-seed (or 1-seed) mean aggregates and per-cell means."""
    g_names = list(recs[0]["xstruct_split"]["groups"].keys())
    c_names = list(recs[0]["xstruct_split"]["per_cell"].keys())
    groups_avg: dict[str, Any] = {}
    for gn in g_names:
        kl1s = [r["xstruct_split"]["groups"][gn]["kl_by_t"]["1.00"] for r in recs]
        kl05s = [r["xstruct_split"]["groups"][gn]["kl_by_t"]["0.50"] for r in recs]
        kl025s = [r["xstruct_split"]["groups"][gn]["kl_by_t"]["0.25"] for r in recs]
        kl075s = [r["xstruct_split"]["groups"][gn]["kl_by_t"]["0.75"] for r in recs]
        qs = [r["xstruct_split"]["groups"][gn]["q1p0_over_q0p5"] for r in recs]
        shs = [r["xstruct_split"]["groups"][gn]["share_of_total_xstruct_kl_1p0"] for r in recs]
        sum1s = [r["xstruct_split"]["groups"][gn]["sum_kl_1p0"] for r in recs]
        m_kl1 = float(np.mean(kl1s))
        m_kl05 = float(np.mean(kl05s))
        q_of_mean = (m_kl1 / (4.0 * m_kl05)) if m_kl05 > 0.0 else None
        groups_avg[gn] = {
            "n_items": recs[0]["xstruct_split"]["groups"][gn]["n_items"],
            "n_seeds": len(recs),
            "kl_by_t_mean": {
                "0.25": float(f"{float(np.mean(kl025s)):.8e}"),
                "0.50": float(f"{m_kl05:.8e}"),
                "0.75": float(f"{float(np.mean(kl075s)):.8e}"),
                "1.00": float(f"{m_kl1:.8e}"),
            },
            "kl_1p0_per_seed": [float(f"{x:.8e}") for x in kl1s],
            "sum_kl_1p0_mean": float(f"{float(np.mean(sum1s)):.8e}"),
            "share_of_total_kl_1p0_mean_of_seeds": round(float(np.mean(shs)), 6),
            "share_of_total_kl_1p0_per_seed": [round(x, 6) for x in shs],
            "q1p0_over_q0p5_mean_of_seeds": round(float(np.mean(qs)), 6),
            "q1p0_over_q0p5_of_mean_curve": round(q_of_mean, 6) if q_of_mean is not None else None,
            "q1p0_over_q0p5_per_seed": [round(x, 6) for x in qs],
        }
    # Ratio-of-means share as well
    all_m_sum = groups_avg["all_14"]["sum_kl_1p0_mean"]
    for gn in g_names:
        groups_avg[gn]["share_of_total_kl_1p0_ratio_of_means"] = round(
            groups_avg[gn]["sum_kl_1p0_mean"] / all_m_sum if all_m_sum > 0.0 else 0.0, 6
        )

    cells_avg: dict[str, Any] = {}
    for cn in c_names:
        kl1s = [r["xstruct_split"]["per_cell"][cn]["kl_by_t"]["1.00"] for r in recs]
        qs = [r["xstruct_split"]["per_cell"][cn]["q1p0_over_q0p5"] for r in recs]
        shs = [r["xstruct_split"]["per_cell"][cn]["share_of_total_xstruct_kl_1p0"] for r in recs]
        cells_avg[cn] = {
            "in_c67f00ed": recs[0]["xstruct_split"]["per_cell"][cn]["in_c67f00ed"],
            "subgroup": recs[0]["xstruct_split"]["per_cell"][cn]["subgroup"],
            "kl_1p0_mean": float(f"{float(np.mean(kl1s)):.8e}"),
            "kl_1p0_per_seed": [float(f"{x:.8e}") for x in kl1s],
            "share_of_total_kl_1p0_mean": round(float(np.mean(shs)), 6),
            "q1p0_over_q0p5_mean": round(float(np.mean(qs)), 6),
            "q1p0_over_q0p5_per_seed": [round(x, 6) for x in qs],
        }
    return {"groups": groups_avg, "per_cell": cells_avg}


def score_referee_2024pt_a(
    top3_avg: dict[str, Any],
    testc_avg: dict[str, Any],
) -> dict[str, Any]:
    """Score blind 20:24 PT item A referee prediction on 3-seed means of group aggregates."""
    tr_share_mean = float(top3_avg["groups"]["trained_10"]["share_of_total_kl_1p0_mean_of_seeds"])
    tr_share_rom = float(top3_avg["groups"]["trained_10"]["share_of_total_kl_1p0_ratio_of_means"])
    top_gd_kl = float(top3_avg["groups"]["guard_4"]["kl_by_t_mean"]["1.00"])
    tc_gd_kl = float(testc_avg["groups"]["guard_4"]["kl_by_t_mean"]["1.00"])
    gd_ratio = top_gd_kl / tc_gd_kl if tc_gd_kl > 0.0 else float("inf")
    top_gd_q_mean = float(top3_avg["groups"]["guard_4"]["q1p0_over_q0p5_mean_of_seeds"])
    top_gd_q_omc = float(top3_avg["groups"]["guard_4"]["q1p0_over_q0p5_of_mean_curve"])

    ok_share = bool(tr_share_mean >= 0.90)
    ok_ratio = bool(gd_ratio <= 3.0)
    ok_quad = bool(top_gd_q_mean <= 1.5)
    return {
        "status": "BLIND_BEFORE_PREREG_AND_RUN",
        "authority": "AUTHOR'S NOTE 2026-12-07 20:24 PT item A",
        "n_matched": int(ok_share) + int(ok_ratio) + int(ok_quad),
        "n_total": 3,
        "overall_match": bool(ok_share and ok_ratio and ok_quad),
        "checks": {
            "A1_top3_trained10_share_ge_0p90": {
                "match": ok_share,
                "share_mean_of_seeds": round(tr_share_mean, 6),
                "share_ratio_of_means": round(tr_share_rom, 6),
                "match_ratio_of_means": bool(tr_share_rom >= 0.90),
            },
            "A2_top3_guard4_kl1_le_3x_testc_guard4": {
                "match": ok_ratio,
                "top3_guard4_kl1_mean": float(f"{top_gd_kl:.8e}"),
                "testc_guard4_kl1_mean": float(f"{tc_gd_kl:.8e}"),
                "ratio_top3_over_testc": round(gd_ratio, 6),
            },
            "A3_top3_guard4_q1_over_q05_le_1p5": {
                "match": ok_quad,
                "q1_over_q05_mean_of_seeds": round(top_gd_q_mean, 6),
                "q1_over_q05_of_mean_curve": round(top_gd_q_omc, 6),
                "match_of_mean_curve": bool(top_gd_q_omc <= 1.5),
            },
        },
    }


def mode_self_test() -> None:
    """Zero-GPU unit tests: programmatic manifest split, per-item KL parity, additivity, scorer, SHAs."""
    import torch

    # 1. Programmatic manifest classification on synthetic 14x80 tags
    all_14 = list(pb_mod.ALL_14_TESTC_XSTRUCT)
    xs_tags = [c for c in all_14 for _ in range(80)]
    tr_tags = [
        "cinc_A3", "cinc_B", "lk2_prose_ledger_nr", "lk2_prose_ledger_r",
        "lk2_python_assign_nr", "lk2_python_assign_r", "lk2_kv_log_nr",
        "lk2_table_rows_nr", "scope_V1_A", "scope_V1_B", "scope_V2_A",
    ]
    sp = classify_xstruct_against_c67f_manifest(xs_tags, tr_tags)
    assert sp["n_trained_10"] == 800 and sp["n_guard_4"] == 320

    # 2. Per-item KL equals d0_mod sum helper to < 1e-12
    torch.manual_seed(0)
    h0 = torch.randn(16, 8, dtype=torch.float32)
    ht = h0 + 0.05 * torch.randn(16, 8, dtype=torch.float32)
    W = torch.randn(64, 8, dtype=torch.float32)
    kv = per_item_fp64_kl_fp32_head(h0, ht, W, 30.0, chunk=5)
    ksum, kn = d0_mod.exact_fp64_kl_sum_from_hidden_fp32_head(h0, ht, W, 30.0, chunk=5)
    assert kn == 16 and abs(float(kv.sum()) - ksum) < 1e-12
    assert float(per_item_fp64_kl_fp32_head(h0, h0, W, 30.0).max()) < 1e-14

    # 3. Synthetic split aggregation + additivity + referee scorer
    kl_by_t = {}
    for t in T_GRID:
        v = np.empty(1120, dtype=np.float64)
        v[sp["idx_groups"]["trained_10"]] = 1.0e-2 * (t ** 4)
        v[sp["idx_groups"]["guard_4"]] = 1.0e-4 * (t ** 2)
        kl_by_t[f"{t:.2f}"] = v
    res = summarize_xstruct_split_from_per_item_kl(kl_by_t, sp)
    assert abs(res["groups"]["trained_10"]["share_of_total_xstruct_kl_1p0"] - (8.0 / 8.032)) < 1e-6
    assert abs(res["groups"]["guard_4"]["q1p0_over_q0p5"] - 1.0) < 1e-6
    assert abs(res["groups"]["trained_10"]["q1p0_over_q0p5"] - 4.0) < 1e-6
    avg = aggregate_arm_splits([{"xstruct_split": res}] * 3)
    sc = score_referee_2024pt_a(avg, avg)
    assert sc["overall_match"] is True and sc["n_matched"] == 3

    # 4. Upstream SHA locks & saved delta presence
    v4 = default_v4_dir()
    assert old_s2.sha256_file(v4 / "exploratory_gemma4_e2b_it_shead_d0_curvature_report.json") == EXPECTED_SHEAD_D0_SHA
    assert old_s2.sha256_file(v4 / "exploratory_gemma4_e2b_it_testc_kfac_report.json") == EXPECTED_TESTC_SHA
    assert old_s2.sha256_file(v4 / "exploratory_gemma4_e2b_it_testd_d0_curvature_report.json") == EXPECTED_ORIG_D0_SHA
    ck_root = Path.home() / "systemone/saved_livesync_ckpts"
    for s in (101, 102, 103):
        assert (ck_root / f"gemma4_e2b_it_shead_arm/delta_S_HEAD_TOP3_s{s}.pt").exists()
        assert (ck_root / f"gemma4_e2b_it_shead_arm/delta_S_HEAD_MED3_s{s}.pt").exists()
        assert (ck_root / f"gemma4_e2b_it_testc_kfac/delta_TESTC_KFAC_s{s}.pt").exists()

    with tempfile.TemporaryDirectory() as td:
        tp = Path(td) / "a.json"
        old_s2.atomic_write_json(tp, {"ok": True, "sc": sc})
        assert json.loads(tp.read_text(encoding="utf-8"))["ok"] is True

    print("SELF_TEST_OK: all 4 unit checks passed (manifest split, per-item KL parity, additivity/scorer, SHAs).")


def mode_run(args: argparse.Namespace) -> None:
    import torch
    from transformers import AutoTokenizer

    t0 = time.time()
    assert torch.cuda.is_available()
    v4 = default_v4_dir()
    sd0_p = v4 / "exploratory_gemma4_e2b_it_shead_d0_curvature_report.json"
    assert old_s2.sha256_file(sd0_p) == EXPECTED_SHEAD_D0_SHA
    assert old_s2.sha256_file(v4 / "exploratory_gemma4_e2b_it_testc_kfac_report.json") == EXPECTED_TESTC_SHA
    assert old_s2.sha256_file(v4 / "exploratory_gemma4_e2b_it_testd_d0_curvature_report.json") == EXPECTED_ORIG_D0_SHA
    sd0_rep = json.loads(sd0_p.read_text(encoding="utf-8"))
    ref_xs_6ed = {
        r["arm_name"]: r["line_test_fp32_primary"]["nontest_subpools"]["x_struct"]["kl_by_t"]
        for r in sd0_rep["required_deltas_step500"] + sd0_rep["exploratory_companions_step100"]
    }

    # Build X_struct & c67f00ed train manifest strictly on CPU (ZERO held-out items on GPU!)
    snap_it = Path.home() / ".cache/huggingface/hub/models--google--gemma-4-E2B-it/snapshots" / REV_E2B_IT
    qtok = AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B-Base", local_files_only=True)
    gtok = AutoTokenizer.from_pretrained(str(snap_it), local_files_only=True)
    recs_cpu, _, _, _ = g2s1_mod.build_g1_eval_records(gtok)
    raw_p = [gtok.decode(r["ids_raw"][1:], skip_special_tokens=False) for r in recs_cpu]
    del recs_cpu
    mix = v0935.build_training_mixes(qtok, gtok, raw_p)
    tr_ftags = [str(it["family_tag"]) for it in mix["nc_items"]]
    nc_ids_sha = v0935.sha256_id_lists(mix["nc_ids"])
    del mix, qtok
    xs_ids, xs_tags, _ = tb_mod.build_fresh_xstruct_nontest(gtok, set(raw_p))
    del raw_p
    assert v0935.sha256_id_lists(xs_ids) == EXPECTED_XSTRUCT_FULL_SHA
    split_info = classify_xstruct_against_c67f_manifest(xs_tags, tr_ftags)
    del tr_ftags, xs_tags
    print(f"[MANIFEST OK] trained_10={split_info['trained_10_cells']} | guard_4={split_info['guard_4_cells']}", flush=True)

    # Load SINGLE GPU model, cache X_struct prefixes at L15, L21, L27 in eager mode (exact match to 6ed6f02)
    model, lm, _layers, _norm, lm_head, softcap = gc_mod.load_base_model(snap_it, "gemma4")
    for p in model.parameters():
        p.requires_grad_(False)
    model.eval()
    gp_mod.set_gemma_attn_impl(model, "eager")
    dev = lm_head.weight.device
    sc_val = float(softcap)
    assert abs(sc_val - 30.0) < 1e-6

    caches = {
        15: tb_mod.cache_single_token_prefix(lm, xs_ids, 15, dev, batch_size=64),
        21: tb_mod.cache_single_token_prefix(lm, xs_ids, 21, dev, batch_size=64),
        27: tb_mod.cache_single_token_prefix(lm, xs_ids, 27, dev, batch_size=64),
    }
    del xs_ids

    # Offload bf16 model to CPU and build SINGLE fp32 tail L15..L34 + norm + W_lm
    W_f32_cpu = lm_head.weight.detach().float().cpu().clone()
    model.to("cpu")
    gc.collect()
    torch.cuda.empty_cache()
    lm.rotary_emb.to(dev)

    layers_f32 = torch.nn.ModuleList([copy.deepcopy(lm.layers[li]).to(dtype=torch.float32, device=dev) for li in range(15, 35)])
    norm_f32 = copy.deepcopy(lm.norm).to(dtype=torch.float32, device=dev)
    W_f32 = W_f32_cpu.to(dev)
    del W_f32_cpu
    orig_q_f32 = {li: layers_f32[li - 15].self_attn.q_proj.weight.detach().cpu().clone() for li in TOUCHED_LAYERS}
    vram_fp32_mb = round(torch.cuda.memory_allocated() / (1024.0 * 1024.0), 2)
    print(f"[FP32 READY] L15..L34 + norm + W_lm VRAM={vram_fp32_mb:.1f} MB", flush=True)

    def _replay_xs(sl: int) -> Any:
        sub = layers_f32[sl - 15 :]
        cc = caches[sl]
        n = int(cc["h_in"].shape[0])
        with torch.no_grad():
            return torch.cat(
                [
                    d0_mod.replay_single_tok_fp32_tail(sub, norm_f32, lm, cc, list(range(st, min(n, st + 32))), sl, dev).cpu()
                    for st in range(0, n, 32)
                ],
                dim=0,
            )

    h0_map = {sl: _replay_xs(sl) for sl in (15, 21, 27)}
    for sl in (15, 21, 27):
        assert float(per_item_fp64_kl_fp32_head(h0_map[sl][:32], h0_map[sl][:32], W_f32, sc_val).max()) < 1e-13

    ck_root = Path.home() / "systemone/saved_livesync_ckpts"
    specs = (
        [("S_HEAD_TOP3", s, 500, True, ck_root / f"gemma4_e2b_it_shead_arm/delta_S_HEAD_TOP3_s{s}.pt", S_HEAD_TOP3, 15) for s in (101, 102, 103)]
        + [("S_HEAD_MED3", s, 500, True, ck_root / f"gemma4_e2b_it_shead_arm/delta_S_HEAD_MED3_s{s}.pt", S_HEAD_MED3, 21) for s in (101, 102, 103)]
        + [("TESTC_KFAC", s, 500, True, ck_root / f"gemma4_e2b_it_testc_kfac/delta_TESTC_KFAC_s{s}.pt", CHAT_OWN, 27) for s in (101, 102, 103)]
        + [("S_HEAD_TOP3_step100", 101, 100, False, ck_root / "gemma4_e2b_it_shead_arm/delta_S_HEAD_TOP3_s101_step100.pt", S_HEAD_TOP3, 15)]
        + [("S_HEAD_MED3_step100", 101, 100, False, ck_root / "gemma4_e2b_it_shead_arm/delta_S_HEAD_MED3_s101_step100.pt", S_HEAD_MED3, 21)]
    )

    by_group: dict[str, list[dict[str, Any]]] = {}
    req_recs: list[dict[str, Any]] = []
    comp_recs: list[dict[str, Any]] = []
    parity_max_rel = 0.0

    for ji, (gn, s, step_tag, is_req, dp, hds, sl) in enumerate(specs, 1):
        an = f"{gn}_s{s}" if step_tag == 500 else f"{gn.replace('_step100', '')}_s{s}_step100"
        td = time.time()
        dq, _, dsha = d0_mod.load_delta_dq(dp)
        assert set(dq.keys()) == set(hds), (an, dq.keys(), hds)
        kl_vecs: dict[str, np.ndarray] = {}
        for t in T_GRID:
            tk = f"{t:.2f}"
            sd0_mod.apply_scaled_delta_fp32_tail(layers_f32, orig_q_f32, 15, dq, t, dev)
            if t == 1.0:
                assert sd0_mod.verify_fp32_untargeted_exact(layers_f32, orig_q_f32, 15, hds)
            ht = _replay_xs(sl)
            kl_vecs[tk] = per_item_fp64_kl_fp32_head(h0_map[sl], ht, W_f32, sc_val)
            del ht
        sd0_mod.apply_scaled_delta_fp32_tail(layers_f32, orig_q_f32, 15, dq, 0.0, dev)
        assert sd0_mod.verify_fp32_untargeted_exact(layers_f32, orig_q_f32, 15, ())

        # Verify exact parity vs 6ed6f02 on all TOP3 and MED3 deltas
        p_diff = None
        if an in ref_xs_6ed:
            p_diff = max(
                abs(float(kl_vecs[tk].mean()) - float(ref_xs_6ed[an][tk])) / max(float(ref_xs_6ed[an][tk]), 1e-30)
                for tk in kl_vecs
            )
            parity_max_rel = max(parity_max_rel, p_diff)
            assert p_diff < 1e-6, f"Parity mismatch vs 6ed6f02 for {an}: {p_diff}"

        sp_res = summarize_xstruct_split_from_per_item_kl(kl_vecs, split_info)
        rec = {
            "arm_name": an,
            "group_name": gn,
            "seed": s,
            "checkpoint_step": step_tag,
            "required": is_req,
            "heads": [f"L{l}H{h}" for l, h in hds],
            "fp32_tail_start_layer": sl,
            "delta_sha256": dsha,
            "parity_max_rel_diff_vs_6ed6f02": float(f"{p_diff:.3e}") if p_diff is not None else None,
            "xstruct_split": sp_res,
            "elapsed_sec": round(time.time() - td, 2),
        }
        by_group.setdefault(gn, []).append(rec)
        (req_recs if is_req else comp_recs).append(rec)
        ga = sp_res["groups"]["all_14"]
        gt = sp_res["groups"]["trained_10"]
        gg = sp_res["groups"]["guard_4"]
        print(
            f"  [{ji:2d}/{len(specs)}] {an:25s} L{sl}..34 | all14={ga['kl_by_t']['1.00']:.3e} [q={ga['q1p0_over_q0p5']:.3f}] | "
            f"tr10={gt['kl_by_t']['1.00']:.3e} (sh={gt['share_of_total_xstruct_kl_1p0']*100:.2f}%, q={gt['q1p0_over_q0p5']:.3f}) | "
            f"gd4={gg['kl_by_t']['1.00']:.3e} (sh={gg['share_of_total_xstruct_kl_1p0']*100:.2f}%, q={gg['q1p0_over_q0p5']:.3f}) [{rec['elapsed_sec']:.1f}s]",
            flush=True,
        )

    group_summaries = {gn: aggregate_arm_splits(recs) for gn, recs in by_group.items()}
    referee = score_referee_2024pt_a(group_summaries["S_HEAD_TOP3"], group_summaries["TESTC_KFAC"])

    # Full GPU cleanup & assert < 128 MB residual VRAM
    del layers_f32, norm_f32, W_f32, orig_q_f32, h0_map, caches, lm_head, _norm, _layers, lm, model
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.synchronize()
    resid_mb = round(torch.cuda.memory_allocated() / (1024.0 * 1024.0), 2)
    assert resid_mb < 128.0, f"Residual VRAM {resid_mb} MB >= 128 MB"

    elapsed = round(time.time() - t0, 2)
    manifest_json = {k: v for k, v in split_info.items() if k not in ("idx_by_cell", "idx_groups")}
    report = {
        "status": "OK",
        "experiment": "xstruct_kl_split_trained10_vs_guard4_fp32",
        "authority_ref": "AUTHOR'S NOTE 2026-12-07 20:24 PT item A",
        "model_chat": f"google/gemma-4-E2B-it@{REV_E2B_IT}",
        "open_book_disclaimer": "Exploratory open-book diagnostic only (0 paper/ diffs; not a coding benchmark).",
        "zero_text_stored": True,
        "heldout_items_read": 0,
        "training_steps_run": 0,
        "token_weighting": "Exact 6ed6f02 single-token uniform weighting: 1 answer position per item across 1,120 = 14 x 80 X_struct items (800 trained_10 = 71.43% of items; 320 guard_4 = 28.57% of items).",
        "forward_dtype": "fp32 tail replay (L15..34 TOP3, L21..34 MED3, L27..34 TESTC), fp32 weights/deltas/W_lm, fp32 softcap=30.0, fp64 full-vocab KL(p_0 || p_t).",
        "upstream_hashes": {
            "shead_d0_report_sha256": EXPECTED_SHEAD_D0_SHA,
            "testc_report_sha256": EXPECTED_TESTC_SHA,
            "orig_d0_report_sha256": EXPECTED_ORIG_D0_SHA,
            "x_struct_nontest_sha256": EXPECTED_XSTRUCT_FULL_SHA,
            "c67f00ed_nc_ids_sha256": nc_ids_sha,
        },
        "parity_max_rel_diff_vs_6ed6f02": float(f"{parity_max_rel:.3e}"),
        "programmatic_manifest_split": manifest_json,
        "group_summaries": group_summaries,
        "referee_prediction_scorecard_2024pt_a": referee,
        "required_deltas_step500": req_recs,
        "exploratory_companions_step100": comp_recs,
        "vram_fp32_tail_allocated_mb": vram_fp32_mb,
        "post_unload_vram_mb": resid_mb,
        "elapsed_sec": elapsed,
        "script_sha256": old_s2.sha256_file(Path(__file__).resolve()),
    }
    out_p = Path(args.report_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    old_s2.atomic_write_json(out_p, report)
    rsha = old_s2.sha256_file(out_p)
    print(f"[DONE] {out_p.name} ({out_p.stat().st_size} B, SHA={rsha}) in {elapsed:.1f}s | parity_max_rel={parity_max_rel:.2e} | post_vram={resid_mb} MB", flush=True)


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="20:24 PT Item A: fp32 X_struct KL split (10 trained vs 4 guard cells).")
    ap.add_argument("--mode", choices=("self_test", "run"), required=True)
    ap.add_argument("--report-path", default=str(default_report_path()))
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    if args.mode == "self_test":
        mode_self_test()
    else:
        mode_run(args)


if __name__ == "__main__":
    main()
