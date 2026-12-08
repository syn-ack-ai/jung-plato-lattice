#!/usr/bin/env python3
"""AUTHOR'S NOTE 2026-12-08 10:27 PT: Item R — UNION6_BROAD per-head zeroing (eval only, 0 training).

Goal: inspect which UNION6_BROAD heads carry tables, lift alias_chain:A, drag alias_chain:B,
and carry chat drift inside the saved step-500 Q-row deltas (b458bca, seeds s101..s103).

CAVEAT: The heads were trained jointly, so zeroing one after training is not the same as
training without it. Read results as pointers, not proof.

Protocol:
  - Inputs : UNION6_BROAD step-500 Q-row deltas, s101..s103 (b458bca); full SHA-256s recorded;
             Q-row-only asserted on load (0 o_proj keys, 3,932,160 params). Read-only (originals
             never modified; masked deltas applied via TemporaryDirectory copies).
  - Arms   : 7 arms x 3 seeds = 21 evals: FULL (all 6 heads) + ZERO_<head> for each of
             L24H7, L24H3, L15H1, L27H7, L29H1, L29H5 (zero that head, keep the other 5).
  - Gate   : FULL must reproduce b458bca's reported primary values (per-seed WEAK-8, 8 cells,
             table_rows_2, ac:A, ac:B, fab:B, scope_V1:py_nocmt) AND fp32 chat50 KL + id48.
             If not, emit status='REPRO_MISMATCH' and omit interpretation/labels.
  - Readout: primary form (exact Item P eval code, bf16 forward sdpa, fp32 softcap=30.0 readout,
             TF32 disabled) + IEEE fp32 L15-tail chat50 KL & id48 (89851fa protocol, TF32 off).
  - Stats  : paired item bootstrap of each ZERO_<head> vs FULL, SEEDS POOLED (10,000 reps,
             boot_seed = 20262795), plus companion item-clustered (seed-averaged) bootstrap
             and exact McNemar counts.
  - Labels (3-seed means, primary seeds-pooled paired 95% CI must exclude 0; multiple allowed):
      TABLE_CARRIER : zeroing drops table_rows_2 by >= 0.20 (full - zero >= 0.20)
      AC_A_LIFTER   : zeroing drops alias_chain:A by >= 0.05 (full - zero >= 0.05)
      AC_B_DRAG     : zeroing raises alias_chain:B by >= 0.05 (zero - full >= 0.05)
      else          : NO_SINGLE_HEAD_EFFECT
    Each arm's fp32 chat50 KL is reported as a ratio to FULL (no label).
  - Blind 10:27 PT referee predictions (verbatim):
      R-P1: zeroing L15H1 gives the largest table_rows_2 drop of the six heads, and it is >= 0.20.
      R-P2 (low confidence): at least one of L27H7, L29H1, L29H5 is AC_A_LIFTER.
      R-P3 (low confidence): no head is AC_B_DRAG (the alias_chain:B cost is spread).

Exploratory open-book diagnostic only (0 paper/ diffs; zero raw prompt/reply text stored).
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
from scipy.stats import binomtest

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")

import run_exploratory_gap_census_and_teacher_aim_cuda as gc_mod  # noqa: E402
import run_exploratory_gemma4_e2b_it_chat50_fp32_cuda as c50_mod  # noqa: E402
import run_exploratory_gemma4_e2b_it_g1_find_cuda as g1_mod  # noqa: E402
import run_exploratory_gemma4_e2b_it_g2_step1_stack_cuda as g2s1_mod  # noqa: E402
import run_exploratory_gemma4_e2b_it_g2_step2_train_cuda as old_s2  # noqa: E402
import run_exploratory_gemma4_e2b_it_g2_step2_v0935_cuda as v0935  # noqa: E402
import run_exploratory_gemma4_e2b_it_gradnorm_top3_chat50_fp32_cuda as gnfp_mod  # noqa: E402
import run_exploratory_gemma4_e2b_it_item_m_swap3_spec4_cuda as itm_mod  # noqa: E402
import run_exploratory_gemma4_e2b_it_step4_m4_testa_cuda as s4_mod  # noqa: E402
import run_exploratory_gemma4_e2b_it_testd_d0_curvature_cuda as d0_mod  # noqa: E402
import run_exploratory_gemma4_e2b_repair_pilot_cuda as gp_mod  # noqa: E402

REV_E2B_IT = g1_mod.REV_E2B_IT
PAD_ID = int(g1_mod.PAD_ID)
SEEDS_3: tuple[int, int, int] = (101, 102, 103)
UNION6_HEADS: tuple[tuple[int, int], ...] = (
    (24, 7),
    (24, 3),
    (15, 1),
    (27, 7),
    (29, 1),
    (29, 5),
)
UNION6_HEAD_NAMES: tuple[str, ...] = tuple(f"L{l}H{h}" for l, h in UNION6_HEADS)
TOUCHED_LAYERS: tuple[int, ...] = (15, 24, 27, 29)
COMMON_FP32_START_LAYER = 15
EXPECTED_U6_PARAMS = 3932160
TABLE_2_CELLS: tuple[str, str] = ("s3a:table_rows_not_recent", "s3a:table_rows_recent")
BOOT_SEED_R = 20262795  # locked by AUTHOR'S NOTE 2026-12-08 10:27 PT
N_BOOT = 10000

EXPECTED_U6B_REP_SHA = "0ad7ba2824814cd2f7ead46f66c2fa03ebb67687527959117f06d00b95527fba"
EXPECTED_ITEM_M_SCRIPT_SHA = "e4acc435386262562e640a7cbd1022eea8be6db9dca8c8b36da801ad1b95ba4b"
EXPECTED_CHAT50_FP32_SHA = "1e19f29f8bb208244218f0454eea84a9d0511b9b4326b2dd1ad7fe9ef34a64eb"
TOP3_FP32_KL_S101_89851FA = 7.41201968e-05

REPRO_ACC_TOL = 1e-5   # b458bca stores 5-decimal rounded per-cell accuracies
REPRO_W8_TOL = 2e-6    # b458bca stores 6-decimal rounded WEAK-8
REPRO_KL_TOL = 1e-10   # IEEE fp32 exact reproduction

REQUIRED_CAVEAT = (
    "The heads were trained jointly, so zeroing one after training is not the same as "
    "training without it. Read results as pointers, not proof."
)
VERBATIM_REFEREE_PREDS = {
    "R-P1": "zeroing L15H1 gives the largest table_rows_2 drop of the six heads, and it is >= 0.20.",
    "R-P2": "(low confidence): at least one of L27H7, L29H1, L29H5 is AC_A_LIFTER.",
    "R-P3": "(low confidence): no head is AC_B_DRAG (the alias_chain:B cost is spread).",
}


def default_v4_dir() -> Path:
    return SCRIPT_DIR.parent / "v4_reasoning_unlock"


def default_u6b_ckpt_dir() -> Path:
    return Path.home() / "systemone/saved_livesync_ckpts/gemma4_e2b_it_union6_broad"


def default_report_path() -> Path:
    return default_v4_dir() / "exploratory_gemma4_e2b_it_item_r_union6_zeroing_report.json"


def paired_boot_zero_minus_full(
    zero_vec: np.ndarray,
    full_vec: np.ndarray,
    rng: np.random.Generator,
    n_boot: int = N_BOOT,
    include_mcnemar: bool = True,
) -> dict[str, Any]:
    """Paired bootstrap of (zero - full) and exact drop (full - zero)."""
    z = np.asarray(zero_vec, dtype=np.float64)
    f = np.asarray(full_vec, dtype=np.float64)
    assert z.shape == f.shape and z.ndim == 1
    n = len(z)
    d = z - f
    obs = float(d.mean())
    idx = rng.integers(0, n, size=(n_boot, n))
    means = d[idx].mean(axis=1)
    lo = float(np.percentile(means, 2.5))
    hi = float(np.percentile(means, 97.5))
    excl0 = bool(lo > 0.0 or hi < 0.0)
    out: dict[str, Any] = {
        "n_obs": n,
        "full_mean": round(float(f.mean()), 6),
        "zero_mean": round(float(z.mean()), 6),
        "diff_zero_minus_full": round(obs, 6),
        "ci95_zero_minus_full": [round(lo, 6), round(hi, 6)],
        "drop_full_minus_zero": round(-obs, 6),
        "ci95_drop_full_minus_zero": [round(-hi, 6), round(-lo, 6)],
        "excludes_zero": excl0,
    }
    if include_mcnemar:
        # Only meaningful for binary 0/1 pooled vectors
        gained = int(np.sum((f == 0.0) & (z == 1.0)))
        lost = int(np.sum((f == 1.0) & (z == 0.0)))
        nt = gained + lost
        out["mcnemar_zero_vs_full"] = {
            "gained_when_zeroed": gained,
            "lost_when_zeroed": lost,
            "exact_p": round(float(binomtest(gained, nt, 0.5).pvalue), 6) if nt > 0 else 1.0,
        }
    return out


def classify_head_labels(
    tbl2_boot: dict[str, Any],
    aca_boot: dict[str, Any],
    acb_boot: dict[str, Any],
) -> dict[str, Any]:
    """Exact 10:27 PT per-head label rules (3-seed means, seeds-pooled paired CI must exclude 0)."""
    tbl_drop = float(tbl2_boot["drop_full_minus_zero"])
    tbl_ci_excl = bool(tbl2_boot["excludes_zero"]) and tbl2_boot["ci95_drop_full_minus_zero"][0] > 0.0
    is_tbl = bool(tbl_drop >= 0.20 - 1e-12 and tbl_ci_excl)

    aca_drop = float(aca_boot["drop_full_minus_zero"])
    aca_ci_excl = bool(aca_boot["excludes_zero"]) and aca_boot["ci95_drop_full_minus_zero"][0] > 0.0
    is_aca = bool(aca_drop >= 0.05 - 1e-12 and aca_ci_excl)

    acb_rise = float(acb_boot["diff_zero_minus_full"])
    acb_ci_excl = bool(acb_boot["excludes_zero"]) and acb_boot["ci95_zero_minus_full"][0] > 0.0
    is_acb = bool(acb_rise >= 0.05 - 1e-12 and acb_ci_excl)

    labels: list[str] = []
    if is_tbl:
        labels.append("TABLE_CARRIER")
    if is_aca:
        labels.append("AC_A_LIFTER")
    if is_acb:
        labels.append("AC_B_DRAG")
    if not labels:
        labels.append("NO_SINGLE_HEAD_EFFECT")

    return {
        "labels": labels,
        "checks": {
            "TABLE_CARRIER": {
                "triggered": is_tbl,
                "drop_full_minus_zero": round(tbl_drop, 6),
                "bar_ge": 0.20,
                "ci95_drop": tbl2_boot["ci95_drop_full_minus_zero"],
                "ci_excludes_zero_pos_drop": tbl_ci_excl,
            },
            "AC_A_LIFTER": {
                "triggered": is_aca,
                "drop_full_minus_zero": round(aca_drop, 6),
                "bar_ge": 0.05,
                "ci95_drop": aca_boot["ci95_drop_full_minus_zero"],
                "ci_excludes_zero_pos_drop": aca_ci_excl,
            },
            "AC_B_DRAG": {
                "triggered": is_acb,
                "rise_zero_minus_full": round(acb_rise, 6),
                "bar_ge": 0.05,
                "ci95_rise": acb_boot["ci95_zero_minus_full"],
                "ci_excludes_zero_pos_rise": acb_ci_excl,
            },
        },
    }


def score_referee_item_r(per_head_labels: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Score verbatim blind 10:27 PT referee predictions R-P1..R-P3."""
    tbl_drops = {
        hn: float(per_head_labels[hn]["checks"]["TABLE_CARRIER"]["drop_full_minus_zero"])
        for hn in UNION6_HEAD_NAMES
    }
    max_drop = max(tbl_drops.values())
    l15_drop = tbl_drops["L15H1"]
    top_heads = [hn for hn, dv in tbl_drops.items() if abs(dv - max_drop) <= 1e-12]
    l15_strictly_largest = (top_heads == ["L15H1"])
    r_p1 = bool(l15_strictly_largest and l15_drop >= 0.20 - 1e-12)

    late_3 = ("L27H7", "L29H1", "L29H5")
    late_aca = [hn for hn in late_3 if "AC_A_LIFTER" in per_head_labels[hn]["labels"]]
    r_p2 = len(late_aca) >= 1

    acb_drags = [hn for hn in UNION6_HEAD_NAMES if "AC_B_DRAG" in per_head_labels[hn]["labels"]]
    r_p3 = len(acb_drags) == 0

    checks = {
        "R_P1_L15H1_largest_tbl2_drop_ge_0p20": {
            "verbatim": VERBATIM_REFEREE_PREDS["R-P1"],
            "match": r_p1,
            "L15H1_tbl2_drop": round(l15_drop, 6),
            "L15H1_is_TABLE_CARRIER": "TABLE_CARRIER" in per_head_labels["L15H1"]["labels"],
            "largest_drop_heads": top_heads,
            "strictly_largest": l15_strictly_largest,
            "all_head_tbl2_drops": {hn: round(tbl_drops[hn], 6) for hn in UNION6_HEAD_NAMES},
        },
        "R_P2_late_head_is_AC_A_LIFTER_low_conf": {
            "verbatim": VERBATIM_REFEREE_PREDS["R-P2"],
            "confidence": "low",
            "match": r_p2,
            "late_heads_with_AC_A_LIFTER": late_aca,
            "all_heads_with_AC_A_LIFTER": [hn for hn in UNION6_HEAD_NAMES if "AC_A_LIFTER" in per_head_labels[hn]["labels"]],
        },
        "R_P3_no_head_is_AC_B_DRAG_low_conf": {
            "verbatim": VERBATIM_REFEREE_PREDS["R-P3"],
            "confidence": "low",
            "match": r_p3,
            "heads_with_AC_B_DRAG": acb_drags,
        },
    }
    nm = sum(1 for v in checks.values() if v["match"])
    return {
        "status": "BLIND_BEFORE_PREREG_AND_RUN",
        "authority": "AUTHOR'S NOTE 2026-12-08 10:27 PT Item R",
        "n_matched": nm,
        "n_total": 3,
        "overall_match": nm == 3,
        "checks": checks,
    }


def make_zeroed_delta_copy(src_pt: Path, dst_pt: Path, zero_head: tuple[int, int] | None) -> tuple[list[tuple[int, int]], float]:
    """Write a read-only copy of delta .pt with zero_head's dq set to exact zeros (never touches src_pt!)."""
    import torch

    assert src_pt.resolve() != dst_pt.resolve(), "Refusing to overwrite source delta checkpoint!"
    ck = torch.load(src_pt, map_location="cpu", weights_only=True)
    # Deep-copy tensors dict so we never mutate shared storage
    out: dict[str, Any] = {}
    for k, v in ck.items():
        if isinstance(v, dict):
            out[k] = {sk: (sv.clone() if torch.is_tensor(sv) else sv) for sk, sv in v.items()}
        elif torch.is_tensor(v):
            out[k] = v.clone()
        else:
            out[k] = v

    zeroed_l2 = 0.0
    if zero_head is None:
        old_s2.atomic_torch_save(dst_pt, out)
        return list(UNION6_HEADS), 0.0

    # Verify exact key layout in UNION6_BROAD delta checkpoint
    zl, zh = zero_head
    target_key_variants = (f"{zl}:{zh}", f"L{zl}H{zh}")
    found = False
    if "dq" in out and isinstance(out["dq"], dict):
        dq_d = out["dq"]
        for tk in target_key_variants:
            if tk in dq_d:
                zeroed_l2 = float(dq_d[tk].float().norm().item())
                dq_d[tk].zero_()
                found = True
                break
        if not found:
            # Handle integer-layer -> tensor or tuple keys if present
            if (zl, zh) in dq_d:
                zeroed_l2 = float(dq_d[(zl, zh)].float().norm().item())
                dq_d[(zl, zh)].zero_()
                found = True
    assert found, f"Could not locate head {zero_head} in {src_pt.name}; keys={list(out.keys())}, dq_keys={list(out.get('dq', {}).keys()) if isinstance(out.get('dq'), dict) else type(out.get('dq'))}"
    old_s2.atomic_torch_save(dst_pt, out)
    active = [lh for lh in UNION6_HEADS if lh != zero_head]
    return active, zeroed_l2


def mode_self_test() -> None:
    import torch

    # 1. Seed & head checks
    assert BOOT_SEED_R == 20262795
    assert len(UNION6_HEADS) == 6 and len(set(UNION6_HEADS)) == 6
    assert sum((512 if l in (4, 9, 14, 19, 24, 29, 34) else 256) * 1536 for l, _ in UNION6_HEADS) == EXPECTED_U6_PARAMS

    # 2. Upstream SHAs & live JSON key audit for b458bca
    v4 = default_v4_dir()
    u6b_p = v4 / "exploratory_gemma4_e2b_it_union6_broad_report.json"
    assert old_s2.sha256_file(u6b_p) == EXPECTED_U6B_REP_SHA
    assert old_s2.sha256_file(SCRIPT_DIR / "run_exploratory_gemma4_e2b_it_item_m_swap3_spec4_cuda.py") == EXPECTED_ITEM_M_SCRIPT_SHA
    assert old_s2.sha256_file(v4 / "exploratory_gemma4_e2b_it_chat50_fp32_report.json") == EXPECTED_CHAT50_FP32_SHA
    assert old_s2.sha256_file(v0935.default_chat50_path()) == v0935.EXPECTED_CHAT50_SHA

    u6b = json.loads(u6b_p.read_text(encoding="utf-8"))
    gs = u6b["step_500_group_summary"]
    fp_ref = u6b["chat50_fp32_l15_tail_primary"]
    assert len(gs["aggregates_by_form"]["primary"]["WEAK_8"]["seeds"]) == 3
    assert len(fp_ref["step_500_kl_seeds"]) == 3
    assert len(fp_ref["step_500_id48_seeds"]) == 3
    for c in list(v0935.WEAK_8_CELLS) + ["c2:alias_chain:A", "c2:alias_chain:B", "c2:func_arg_binding:B", "scope_V1:py_nocmt"]:
        assert len(gs["cell_means_primary"][c]["seeds"]) == 3, c

    # 3. Verify all 3 UNION6_BROAD deltas exist, are Q-row-only, and test make_zeroed_delta_copy in temp dir!
    u6_dir = default_u6b_ckpt_dir()
    shas = {}
    with tempfile.TemporaryDirectory() as td:
        for s in SEEDS_3:
            dp = u6_dir / f"delta_UNION6_BROAD_s{s}.pt"
            assert dp.is_file(), dp
            itm_mod.assert_q_row_only(dp, UNION6_HEADS, EXPECTED_U6_PARAMS)
            shas[f"s{s}"] = old_s2.sha256_file(dp)
            assert (u6_dir / f"preds_UNION6_BROAD_s{s}_pri.npy").is_file()
        # Live zeroing test on s101 for every single head + load via d0_mod.load_delta_dq!
        src101 = u6_dir / "delta_UNION6_BROAD_s101.pt"
        dq_orig, _, _ = d0_mod.load_delta_dq(src101)
        for lh in UNION6_HEADS:
            tp = Path(td) / f"z_{lh[0]}_{lh[1]}.pt"
            active, zl2 = make_zeroed_delta_copy(src101, tp, lh)
            assert len(active) == 5 and lh not in active and zl2 > 0.0
            dq_z, _, _ = d0_mod.load_delta_dq(tp)
            assert float(dq_z[lh].float().norm().item()) == 0.0
            for oh in active:
                assert torch.equal(dq_z[oh], dq_orig[oh])
        # Verify original src101 SHA completely untouched!
        assert old_s2.sha256_file(src101) == shas["s101"]
        tp_j = Path(td) / "r.json"
        old_s2.atomic_write_json(tp_j, {"ok": True})
        assert json.loads(tp_j.read_text(encoding="utf-8"))["ok"] is True

    # 4. Label & blind referee scorer boundary unit checks (incl. multi-label & CI-must-exclude-0!)
    mk_b = lambda d_zmf, lo, hi: {
        "diff_zero_minus_full": d_zmf, "ci95_zero_minus_full": [lo, hi],
        "drop_full_minus_zero": -d_zmf, "ci95_drop_full_minus_zero": [-hi, -lo],
        "excludes_zero": (lo > 0.0 or hi < 0.0),
    }
    assert classify_head_labels(mk_b(-0.20, -0.25, -0.15), mk_b(0.0, -0.02, 0.02), mk_b(0.0, -0.02, 0.02))["labels"] == ["TABLE_CARRIER"]
    # Threshold met, CI crosses 0 -> NOT triggered!
    assert classify_head_labels(mk_b(-0.22, -0.45, 0.01), mk_b(-0.06, -0.12, 0.00), mk_b(0.06, 0.00, 0.12))["labels"] == ["NO_SINGLE_HEAD_EFFECT"]
    # Multi-label!
    assert classify_head_labels(mk_b(-0.30, -0.35, -0.25), mk_b(-0.08, -0.11, -0.05), mk_b(0.07, 0.03, 0.11))["labels"] == ["TABLE_CARRIER", "AC_A_LIFTER", "AC_B_DRAG"]
    # Referee scorer
    mock_ph = {hn: classify_head_labels(mk_b(-0.05, -0.08, -0.02), mk_b(0.0, -0.01, 0.01), mk_b(0.01, -0.01, 0.03)) for hn in UNION6_HEAD_NAMES}
    mock_ph["L15H1"] = classify_head_labels(mk_b(-0.40, -0.45, -0.35), mk_b(0.0, -0.01, 0.01), mk_b(0.01, -0.01, 0.03))
    mock_ph["L29H1"] = classify_head_labels(mk_b(-0.02, -0.05, 0.01), mk_b(-0.07, -0.10, -0.04), mk_b(0.02, -0.01, 0.05))
    rs = score_referee_item_r(mock_ph)
    assert rs["n_matched"] == 3 and rs["overall_match"] is True
    # Tie on L15H1 drops R-P1
    mock_ph["L24H7"] = classify_head_labels(mk_b(-0.40, -0.45, -0.35), mk_b(0.0, -0.01, 0.01), mk_b(0.01, -0.01, 0.03))
    assert score_referee_item_r(mock_ph)["checks"]["R_P1_L15H1_largest_tbl2_drop_ge_0p20"]["match"] is False

    # 5. Live TOP3 s101 checkpoint exists & heads lie inside TOUCHED_LAYERS for 89851fa parity
    t3_101 = Path.home() / "systemone/saved_livesync_ckpts/gemma4_e2b_it_shead_arm/delta_S_HEAD_TOP3_s101.pt"
    assert t3_101.is_file()
    dq_t3_chk, _, _ = d0_mod.load_delta_dq(t3_101)
    assert all(l in TOUCHED_LAYERS for l, _ in dq_t3_chk), list(dq_t3_chk.keys())
    assert set(TABLE_2_CELLS).issubset(set(v0935.WEAK_8_CELLS))

    print(
        f"SELF_TEST_OK: Item R (UNION6_BROAD per-head zeroing) | boot_seed={BOOT_SEED_R} | "
        f"6/6 head zero-copy verified (originals untouched) | "
        f"delta_shas={{s101:{shas['s101'][:12]}, s102:{shas['s102'][:12]}, s103:{shas['s103'][:12]}}}."
    )


def mode_run(args: argparse.Namespace) -> None:
    import torch
    from transformers import AutoTokenizer

    t0 = time.time()
    assert torch.cuda.is_available()
    # Explicitly disable TF32 across the entire run (per 10:27 PT note)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")

    v4 = default_v4_dir()
    u6_dir = default_u6b_ckpt_dir()
    rep_path = Path(args.report_path) if args.report_path else default_report_path()
    rep_path.parent.mkdir(parents=True, exist_ok=True)

    # Verify frozen upstream SHAs
    u6b_p = v4 / "exploratory_gemma4_e2b_it_union6_broad_report.json"
    assert old_s2.sha256_file(u6b_p) == EXPECTED_U6B_REP_SHA
    assert old_s2.sha256_file(SCRIPT_DIR / "run_exploratory_gemma4_e2b_it_item_m_swap3_spec4_cuda.py") == EXPECTED_ITEM_M_SCRIPT_SHA
    assert old_s2.sha256_file(v4 / "exploratory_gemma4_e2b_it_chat50_fp32_report.json") == EXPECTED_CHAT50_FP32_SHA
    assert old_s2.sha256_file(v0935.default_chat50_path()) == v0935.EXPECTED_CHAT50_SHA

    u6b_rep = json.loads(u6b_p.read_text(encoding="utf-8"))
    u6b_gs = u6b_rep["step_500_group_summary"]
    u6b_fp = u6b_rep["chat50_fp32_l15_tail_primary"]

    # Record & assert Q-row-only on all 3 UNION6_BROAD deltas before loading model
    delta_paths: dict[int, Path] = {}
    delta_shas: dict[str, str] = {}
    for s in SEEDS_3:
        dp = u6_dir / f"delta_UNION6_BROAD_s{s}.pt"
        itm_mod.assert_q_row_only(dp, UNION6_HEADS, EXPECTED_U6_PARAMS)
        delta_paths[s] = dp
        delta_shas[f"UNION6_BROAD_s{s}"] = old_s2.sha256_file(dp)

    # Tokenizers & exact Item P / UNION6_BROAD primary evaluation records
    snap_it = Path.home() / ".cache/huggingface/hub/models--google--gemma-4-E2B-it/snapshots" / REV_E2B_IT
    gtok = AutoTokenizer.from_pretrained(str(snap_it), local_files_only=True)
    assert g1_mod.format_spec_hashes() == g2s1_mod.EXPECTED_SPEC_HASHES
    records, slice_indices, all_cls, _ = g2s1_mod.build_g1_eval_records(gtok)
    raw_prompts = [gtok.decode(r["ids_raw"][1:], skip_special_tokens=False) for r in records]
    pri_ids = [r["ids_pri"] for r in records]
    ans_arr = np.asarray([r["ans_tid"] for r in records], dtype=np.int64)
    cmp_arr = np.asarray([r["comp_tid"] for r in records], dtype=np.int64)
    mid_arr = np.asarray([r["mid_tid"] for r in records], dtype=np.int64)

    # Build digit token map directly from gtok (matches v0935 d10_tids without loading Qwen tokenizer!)
    d10_tids: list[int] = []
    for d in range(10):
        enc = gtok.encode(str(d), add_special_tokens=False)
        assert len(enc) == 1, (d, enc)
        tid = int(enc[0])
        assert gtok.decode([tid]) == str(d) and gtok.convert_ids_to_tokens(tid) == str(d), (d, tid, gtok.decode([tid]))
        d10_tids.append(tid)
    d10_set = set(d10_tids)
    assert len(d10_set) == 10
    tid_to_digit = {tid: str(d) for d, tid in enumerate(d10_tids)}

    s2_dir = v0935.default_out_dir()
    chat_rec = json.loads((s2_dir / "eval_chat_alone.json").read_text(encoding="utf-8"))
    t1_p0 = np.load(s2_dir / "preds_chat_alone_pri.npy").astype(np.int64)
    unt_pri = chat_rec["forms"]["primary"]

    chat50_ids, chat50_sha = c50_mod.build_chat50_prompt_ids(gtok)

    def _sum_st(t1_arr: np.ndarray) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for sn, idxs in slice_indices.items():
            ix = np.asarray(idxs, dtype=np.int64)
            st_ = t1_arr[ix]
            rec: dict[str, Any] = {
                "acc": round(float((st_ == ans_arr[ix]).mean()), 5),
                "said_comp": round(float((st_ == cmp_arr[ix]).mean()), 5),
                "said_other": round(float(((st_ != ans_arr[ix]) & (st_ != cmp_arr[ix])).mean()), 5),
            }
            if records[idxs[0]]["is_digit"]:
                rec["non_digit"] = round(float(np.mean([int(t) not in d10_set for t in st_])), 5)
            if mid_arr[ix][0] >= 0:
                rec["said_mid"] = round(float((st_ == mid_arr[ix]).mean()), 5)
            out[sn] = rec
        for dt in ("s2a", "s3a", "lk2_fresh", "lk3_fresh"):
            ks = [k for k in slice_indices if k.startswith(f"{dt}:")]
            out[f"{dt}:all_1280"] = {
                k: round(float(np.mean([out[c][k] for c in ks])), 5)
                for k in ("acc", "said_comp", "said_other")
            }
        return out

    # Load SINGLE GPU model (eval-only, 0 training)
    print(f"[MODEL] Loading google/gemma-4-E2B-it@{REV_E2B_IT[:12]} (TF32=False, eval-only)...", flush=True)
    model, lm, layers, _norm, lm_head, softcap = gc_mod.load_base_model(snap_it, "gemma4")
    for p in model.parameters():
        p.requires_grad_(False)
    model.eval()
    gp_mod.set_gemma_attn_impl(model, "sdpa")
    dev = lm_head.weight.device
    W_lm = lm_head.weight.detach()
    sc_val = float(softcap)
    assert abs(sc_val - 30.0) < 1e-6
    orig_snap = old_s2.snapshot_q_weights_any_hd(lm, TOUCHED_LAYERS)

    # Build reference greedy chat50 cache on untouched model first
    cc_0, ref_chat_cache = g2s1_mod.eval_chat_cost_50(model, lm, W_lm, softcap, gtok, chat50_ids, dev, None)
    assert cc_0["replies_sha256"] == chat_rec["chat_cost_50"]["replies_sha256"]

    arm_defs: list[tuple[str, tuple[int, int] | None]] = [("FULL", None)] + [
        (f"ZERO_L{l}H{h}", (l, h)) for l, h in UNION6_HEADS
    ]
    preds_by_arm: dict[str, dict[int, np.ndarray]] = {a: {} for a, _ in arm_defs}
    scores_by_arm: dict[str, dict[int, dict[str, Any]]] = {a: {} for a, _ in arm_defs}
    zeroed_l2_by_head: dict[str, dict[str, float]] = {hn: {} for hn in UNION6_HEAD_NAMES}

    # 1. Primary form evaluation across all 7 arms x 3 seeds = 21 forward sweeps
    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        for s in SEEDS_3:
            src_pt = delta_paths[s]
            for arm_name, z_head in arm_defs:
                te = time.time()
                if z_head is None:
                    use_pt = src_pt
                    active_heads = list(UNION6_HEADS)
                else:
                    use_pt = td_p / f"{arm_name}_s{s}.pt"
                    active_heads, zl2 = make_zeroed_delta_copy(src_pt, use_pt, z_head)
                    zeroed_l2_by_head[f"L{z_head[0]}H{z_head[1]}"][f"s{s}"] = round(zl2, 6)

                old_s2.apply_gemma_delta_any_hd(lm, orig_snap, use_pt)
                iv = old_s2.verify_untargeted_rows_exact_any_hd(lm, orig_snap, active_heads)
                assert iv["untargeted_q_o_and_donor_k_exact_match"] is True, (arm_name, s, iv)
                t1_p, _ = gp_mod.eval_fp32_readout_batched(lm, W_lm, softcap, pri_ids, PAD_ID, all_cls, batch_size=32)
                old_s2.restore_q_weights_any_hd(lm, orig_snap)

                sc_p = _sum_st(t1_p)
                ag = v0935.compute_aggregates(sc_p)
                tbl2 = 0.5 * (sc_p[TABLE_2_CELLS[0]]["acc"] + sc_p[TABLE_2_CELLS[1]]["acc"])
                preds_by_arm[arm_name][s] = t1_p.astype(np.int64)
                scores_by_arm[arm_name][s] = sc_p
                print(
                    f"  [PRI {arm_name:10s} s{s}] W8={ag['WEAK_8']:.5f} tbl2={tbl2:.4f} "
                    f"sV1={sc_p['scope_V1:py_nocmt']['acc']:.4f} fabB={sc_p['c2:func_arg_binding:B']['acc']:.4f} "
                    f"acA={sc_p['c2:alias_chain:A']['acc']:.4f} acB={sc_p['c2:alias_chain:B']['acc']:.4f} "
                    f"({time.time()-te:.1f}s)",
                    flush=True,
                )

    # Verify untouched weights restored & TF32 still disabled before building fp32 context
    iv_rest = old_s2.verify_untargeted_rows_exact_any_hd(lm, orig_snap, [])
    assert iv_rest["untargeted_q_o_and_donor_k_exact_match"] is True, iv_rest
    assert torch.backends.cuda.matmul.allow_tf32 is False and torch.backends.cudnn.allow_tf32 is False

    # 2. IEEE fp32 L15-tail chat50 KL & id48 (89851fa protocol, TF32 off) on ALL 7 arms x 3 seeds!
    print(f"\n[FP32 CHAT50] Building shared L15 IEEE fp32 tail (allow_tf32=False, touched={TOUCHED_LAYERS})...", flush=True)
    ctx = c50_mod.build_chat50_fp32_context(
        model, lm, W_lm, sc_val, gtok, chat50_ids, ref_chat_cache,
        TOUCHED_LAYERS, COMMON_FP32_START_LAYER, dev, batch_size=10,
    )
    assert torch.backends.cuda.matmul.allow_tf32 is False and torch.backends.cudnn.allow_tf32 is False
    z_chk = c50_mod.eval_chat50_fp32_cached(ctx, lm, {}, dev, scale=0.0)
    assert z_chk["mean_kl_first32_full_vocab"] == 0.0 and z_chk["frac_identical_tok_seq_48"] == 1.0, z_chk

    t3_101_p = Path.home() / "systemone/saved_livesync_ckpts/gemma4_e2b_it_shead_arm/delta_S_HEAD_TOP3_s101.pt"
    dq_t3, _, t3_sha = d0_mod.load_delta_dq(t3_101_p)
    assert all(l in TOUCHED_LAYERS for l, _ in dq_t3), list(dq_t3.keys())
    r_t3 = c50_mod.eval_chat50_fp32_cached(ctx, lm, dq_t3, dev, scale=1.0)
    del dq_t3
    t3_diff = abs(float(r_t3["mean_kl_first32_full_vocab"]) - TOP3_FP32_KL_S101_89851FA)
    assert t3_diff < 1e-10, f"TOP3 s101 fp32 parity fail: {r_t3['mean_kl_first32_full_vocab']} vs {TOP3_FP32_KL_S101_89851FA}"
    print(f"  [PARITY vs 89851fa] S_HEAD_TOP3 s101 fp32_kl={r_t3['mean_kl_first32_full_vocab']:.8e} abs_diff={t3_diff:.3e} PASS", flush=True)

    fp_by_arm: dict[str, dict[str, Any]] = {a: {} for a, _ in arm_defs}
    for s in SEEDS_3:
        dq_full, _, _ = d0_mod.load_delta_dq(delta_paths[s])
        assert set(dq_full.keys()) == set(UNION6_HEADS), (s, sorted(dq_full.keys()))
        for arm_name, z_head in arm_defs:
            dq_use = dq_full if z_head is None else {lh: t for lh, t in dq_full.items() if lh != z_head}
            assert len(dq_use) == (6 if z_head is None else 5), (arm_name, s, len(dq_use))
            res = c50_mod.eval_chat50_fp32_cached(ctx, lm, dq_use, dev, scale=1.0)
            fp_by_arm[arm_name][f"s{s}"] = res
        fkl = float(fp_by_arm["FULL"][f"s{s}"]["mean_kl_first32_full_vocab"])
        print(
            f"  [FP32 s{s}] FULL={fkl:.6e} (id48={fp_by_arm['FULL'][f's{s}']['frac_identical_tok_seq_48']:.2f}) | "
            + " ".join(
                (f"-{hn}={float(fp_by_arm[f'ZERO_{hn}'][f's{s}']['mean_kl_first32_full_vocab'])/fkl:.3f}x" if fkl > 0.0 else f"-{hn}=nan")
                for hn in UNION6_HEAD_NAMES
            ),
            flush=True,
        )
        del dq_full

    fp_ctx_meta = dict(ctx["meta"])
    c50_mod.release_chat50_fp32_context(ctx)
    del ctx, orig_snap, ref_chat_cache, W_lm, lm_head, _norm, layers, lm, model, softcap
    gc.collect(); torch.cuda.synchronize(); torch.cuda.empty_cache()
    resid_mb = round(torch.cuda.memory_allocated() / (1024.0 * 1024.0), 2)
    assert resid_mb < 128.0, f"Residual VRAM {resid_mb} MB >= 128 MB"

    # Re-verify original UNION6_BROAD delta SHAs completely untouched on disk
    for s in SEEDS_3:
        assert old_s2.sha256_file(delta_paths[s]) == delta_shas[f"UNION6_BROAD_s{s}"]

    # 3. FULL reproduction gate vs b458bca (exploratory_gemma4_e2b_it_union6_broad_report.json)
    mismatches: list[dict[str, Any]] = []
    assert set(TABLE_2_CELLS).issubset(set(v0935.WEAK_8_CELLS))
    check_cells = list(v0935.WEAK_8_CELLS) + list(TABLE_2_CELLS) + [
        "c2:alias_chain:A", "c2:alias_chain:B", "c2:func_arg_binding:B", "scope_V1:py_nocmt",
    ]
    check_cells = list(dict.fromkeys(check_cells))
    for c in check_cells:
        assert len(slice_indices[c]) == 160, (c, len(slice_indices[c]))
    pred_exact_diffs: dict[str, int] = {}
    max_cell_diff = 0.0
    max_w8_diff = 0.0
    max_kl_diff = 0.0
    max_id48_diff = 0.0

    for si, s in enumerate(SEEDS_3):
        ref_preds = np.load(u6_dir / f"preds_UNION6_BROAD_s{s}_pri.npy").astype(np.int64)
        n_tok_diff = int(np.sum(preds_by_arm["FULL"][s] != ref_preds))
        pred_exact_diffs[f"s{s}"] = n_tok_diff

        obs_w8 = float(v0935.compute_aggregates(scores_by_arm["FULL"][s])["WEAK_8"])
        ref_w8 = float(u6b_gs["aggregates_by_form"]["primary"]["WEAK_8"]["seeds"][si])
        dw8 = abs(obs_w8 - ref_w8)
        max_w8_diff = max(max_w8_diff, dw8)
        if dw8 > REPRO_W8_TOL:
            mismatches.append({"metric": f"WEAK_8_s{s}", "obs": obs_w8, "ref": ref_w8, "abs_diff": dw8})

        for c in check_cells:
            oc = float(scores_by_arm["FULL"][s][c]["acc"])
            rc = float(u6b_gs["cell_means_primary"][c]["seeds"][si])
            dc = abs(oc - rc)
            max_cell_diff = max(max_cell_diff, dc)
            if dc > REPRO_ACC_TOL:
                mismatches.append({"metric": f"{c}_s{s}", "obs": oc, "ref": rc, "abs_diff": dc})

        okl = float(fp_by_arm["FULL"][f"s{s}"]["mean_kl_first32_full_vocab"])
        rkl = float(u6b_fp["step_500_kl_seeds"][si])
        dkl = abs(okl - rkl)
        max_kl_diff = max(max_kl_diff, dkl)
        if dkl > REPRO_KL_TOL:
            mismatches.append({"metric": f"fp32_chat50_kl_s{s}", "obs": okl, "ref": rkl, "abs_diff": dkl})

        oid = float(fp_by_arm["FULL"][f"s{s}"]["frac_identical_tok_seq_48"])
        rid = float(u6b_fp["step_500_id48_seeds"][si])
        did = abs(oid - rid)
        max_id48_diff = max(max_id48_diff, did)
        if did > 1e-12:
            mismatches.append({"metric": f"fp32_chat50_id48_s{s}", "obs": oid, "ref": rid, "abs_diff": did})

    repro_passed = len(mismatches) == 0
    repro_gate = {
        "passed": repro_passed,
        "reference_commit": "b458bca",
        "reference_report_sha256": EXPECTED_U6B_REP_SHA,
        "tolerances": {"weak8": REPRO_W8_TOL, "cell_acc": REPRO_ACC_TOL, "fp32_kl": REPRO_KL_TOL, "fp32_id48": 1e-12},
        "max_abs_diff_weak8": float(f"{max_w8_diff:.3e}"),
        "max_abs_diff_cell_acc": float(f"{max_cell_diff:.3e}"),
        "max_abs_diff_fp32_kl": float(f"{max_kl_diff:.3e}"),
        "max_abs_diff_fp32_id48": float(f"{max_id48_diff:.3e}"),
        "n_token_pred_diffs_vs_saved_npy": pred_exact_diffs,
        "mismatches": mismatches,
    }
    print(
        f"\n[REPRO GATE vs b458bca] passed={repro_passed} | max_dW8={max_w8_diff:.2e} "
        f"max_dCell={max_cell_diff:.2e} max_dKL={max_kl_diff:.2e} tok_diffs={pred_exact_diffs}",
        flush=True,
    )

    # 4. Arm summaries (3-seed primary means, 7-class alias_chain errors, fp32 chat50 KL + ratio to FULL)
    ac_parsers: dict[str, list[Any]] = {}
    for cn in ("c2:alias_chain:A", "c2:alias_chain:B"):
        ix = np.asarray(slice_indices[cn], dtype=np.int64)
        fm = cn.split(":")[-1]
        ac_parsers[cn] = [
            s4_mod.parse_alias_chain(raw_prompts[i], fm, str(records[i]["ans_str"]), str(records[i]["comp_str"]))
            for i in ix
        ]

    fp_full_sum = gnfp_mod.summarize_3seed_fp32(fp_by_arm["FULL"])
    fp_full_mean = float(fp_full_sum["mean_kl_first32_full_vocab_mean"])

    arm_summaries: dict[str, Any] = {}
    for arm_name, z_head in arm_defs:
        w8_seeds = [round(float(v0935.compute_aggregates(scores_by_arm[arm_name][s])["WEAK_8"]), 6) for s in SEEDS_3]
        w6_seeds = [round(float(v0935.compute_aggregates(scores_by_arm[arm_name][s])["WEAK_6"]), 6) for s in SEEDS_3]
        t2_seeds = [
            round(0.5 * (scores_by_arm[arm_name][s][TABLE_2_CELLS[0]]["acc"] + scores_by_arm[arm_name][s][TABLE_2_CELLS[1]]["acc"]), 6)
            for s in SEEDS_3
        ]
        cells_out = {}
        for c in check_cells:
            cs = [float(scores_by_arm[arm_name][s][c]["acc"]) for s in SEEDS_3]
            cells_out[c] = {"mean": round(float(np.mean(cs)), 6), "seeds": cs}
        all_cells_mean = {
            c: round(float(np.mean([scores_by_arm[arm_name][s][c]["acc"] for s in SEEDS_3])), 5)
            for c in sorted(slice_indices.keys())
        }
        ac_7c = {}
        for cn in ("c2:alias_chain:A", "c2:alias_chain:B"):
            ix = np.asarray(slice_indices[cn], dtype=np.int64)
            ps = [preds_by_arm[arm_name][s][ix] for s in SEEDS_3]
            pm = ac_parsers[cn]
            ac_7c[cn] = {
                "untouched": s4_mod.classify_alias_chain_7class(t1_p0[ix], pm, tid_to_digit)["frac_of_all"],
                "pooled": s4_mod.classify_alias_chain_7class(np.concatenate(ps), pm * 3, tid_to_digit),
                "per_seed_frac_all": {
                    f"s{SEEDS_3[k]}": s4_mod.classify_alias_chain_7class(ps[k], pm, tid_to_digit)["frac_of_all"]
                    for k in range(3)
                },
            }
        fp_s = gnfp_mod.summarize_3seed_fp32(fp_by_arm[arm_name])
        fp_m = float(fp_s["mean_kl_first32_full_vocab_mean"])
        per_seed_ratios_raw = [
            (
                float(fp_by_arm[arm_name][f"s{s}"]["mean_kl_first32_full_vocab"])
                / float(fp_by_arm["FULL"][f"s{s}"]["mean_kl_first32_full_vocab"])
                if float(fp_by_arm["FULL"][f"s{s}"]["mean_kl_first32_full_vocab"]) > 0.0
                else None
            )
            for s in SEEDS_3
        ]
        per_seed_ratios = [round(x, 5) if x is not None else None for x in per_seed_ratios_raw]
        valid_ratios = [x for x in per_seed_ratios_raw if x is not None]
        arm_summaries[arm_name] = {
            "zeroed_head": (f"L{z_head[0]}H{z_head[1]}" if z_head is not None else None),
            "zeroed_head_l2_by_seed": (zeroed_l2_by_head[f"L{z_head[0]}H{z_head[1]}"] if z_head is not None else None),
            "WEAK_8_primary": {"mean": round(float(np.mean(w8_seeds)), 6), "seeds": w8_seeds},
            "WEAK_6_primary": {"mean": round(float(np.mean(w6_seeds)), 6), "seeds": w6_seeds},
            "table_rows_2_primary": {"mean": round(float(np.mean(t2_seeds)), 6), "seeds": t2_seeds},
            "key_cells_primary": cells_out,
            "all_eval_cells_primary_mean": all_cells_mean,
            "alias_chain_7class_primary": ac_7c,
            "chat50_fp32_primary": {
                "summary_3seed": fp_s,
                "ratio_to_FULL_mean_kl": (round(fp_m / fp_full_mean, 5) if fp_full_mean > 0.0 else None),
                "ratio_to_FULL_per_seed": per_seed_ratios,
                "ratio_to_FULL_mean_of_seed_ratios": (round(float(np.mean(valid_ratios)), 5) if len(valid_ratios) == 3 else None),
                "per_seed_full": fp_by_arm[arm_name],
            },
        }

    # 5. If REPRO_MISMATCH: save raw numbers and STOP without interpreting or labeling!
    if not repro_passed:
        rep_mm = {
            "status": "REPRO_MISMATCH",
            "experiment": "item_r_union6_broad_per_head_zeroing",
            "authority_ref": "AUTHOR'S NOTE 2026-12-08 10:27 PT Item R",
            "model_chat": f"google/gemma-4-E2B-it@{REV_E2B_IT}",
            "caveat": REQUIRED_CAVEAT,
            "verbatim_referee_predictions_unscored": VERBATIM_REFEREE_PREDS,
            "note": "FULL did not reproduce b458bca within tolerances; per 10:27 PT protocol, stopping without labels or interpretation.",
            "zero_text_stored": True,
            "q_row_only_deltas_asserted": True,
            "allow_tf32": False,
            "input_delta_sha256": delta_shas,
            "repro_gate_vs_b458bca": repro_gate,
            "arm_summaries": arm_summaries,
            "post_unload_vram_mb": resid_mb,
            "elapsed_sec": round(time.time() - t0, 2),
            "script_sha256": old_s2.sha256_file(Path(__file__)),
        }
        old_s2.atomic_write_json(rep_path, rep_mm)
        print(f"[CAVEAT] {REQUIRED_CAVEAT}", flush=True)
        print(f"[REPRO_MISMATCH] Wrote {rep_path.name} without interpretation ({len(mismatches)} mismatches).", flush=True)
        return

    # 6. Paired item bootstraps (ZERO_<head> vs FULL), SEEDS POOLED (primary, boot_seed = 20262795)
    rng_pool = np.random.default_rng(BOOT_SEED_R)
    rng_clust = np.random.default_rng(np.random.SeedSequence([BOOT_SEED_R, 1]))

    ix_w8 = np.concatenate([np.asarray(slice_indices[c], dtype=np.int64) for c in v0935.WEAK_8_CELLS])
    ix_t2 = np.concatenate([np.asarray(slice_indices[c], dtype=np.int64) for c in TABLE_2_CELLS])
    assert len(ix_w8) == 1280 and len(set(ix_w8.tolist())) == 1280
    assert len(ix_t2) == 320 and len(set(ix_t2.tolist())) == 320

    def _pooled_ok(arm_name: str, ix: np.ndarray) -> np.ndarray:
        return np.concatenate([(preds_by_arm[arm_name][s][ix] == ans_arr[ix]).astype(np.float64) for s in SEEDS_3])

    def _seed_avg_ok(arm_name: str, ix: np.ndarray) -> np.ndarray:
        return np.mean([(preds_by_arm[arm_name][s][ix] == ans_arr[ix]).astype(np.float64) for s in SEEDS_3], axis=0)

    paired_pooled: dict[str, Any] = {}
    paired_seed_avg_companion: dict[str, Any] = {}
    per_head_labels: dict[str, dict[str, Any]] = {}
    ac_7c_delta_vs_full: dict[str, Any] = {}

    for hn in UNION6_HEAD_NAMES:
        an = f"ZERO_{hn}"
        pp = {
            "WEAK_8_pooled_3840": paired_boot_zero_minus_full(_pooled_ok(an, ix_w8), _pooled_ok("FULL", ix_w8), rng_pool),
            "table_rows_2_pooled_960": paired_boot_zero_minus_full(_pooled_ok(an, ix_t2), _pooled_ok("FULL", ix_t2), rng_pool),
            "cells_pooled_480": {
                c: paired_boot_zero_minus_full(
                    _pooled_ok(an, np.asarray(slice_indices[c], dtype=np.int64)),
                    _pooled_ok("FULL", np.asarray(slice_indices[c], dtype=np.int64)),
                    rng_pool,
                )
                for c in check_cells
            },
        }
        paired_pooled[hn] = pp

        pc = {
            "WEAK_8_item_avg_1280": paired_boot_zero_minus_full(_seed_avg_ok(an, ix_w8), _seed_avg_ok("FULL", ix_w8), rng_clust, include_mcnemar=False),
            "table_rows_2_item_avg_320": paired_boot_zero_minus_full(_seed_avg_ok(an, ix_t2), _seed_avg_ok("FULL", ix_t2), rng_clust, include_mcnemar=False),
            "cells_item_avg_160": {
                c: paired_boot_zero_minus_full(
                    _seed_avg_ok(an, np.asarray(slice_indices[c], dtype=np.int64)),
                    _seed_avg_ok("FULL", np.asarray(slice_indices[c], dtype=np.int64)),
                    rng_clust,
                    include_mcnemar=False,
                )
                for c in ("c2:alias_chain:A", "c2:alias_chain:B", "c2:func_arg_binding:B", "scope_V1:py_nocmt")
            },
        }
        paired_seed_avg_companion[hn] = pc

        lbl = classify_head_labels(
            pp["table_rows_2_pooled_960"],
            pp["cells_pooled_480"]["c2:alias_chain:A"],
            pp["cells_pooled_480"]["c2:alias_chain:B"],
        )
        # Note whether item-clustered CI gives identical labels
        lbl_cl = classify_head_labels(
            pc["table_rows_2_item_avg_320"],
            pc["cells_item_avg_160"]["c2:alias_chain:A"],
            pc["cells_item_avg_160"]["c2:alias_chain:B"],
        )
        lbl["companion_item_clustered_labels"] = lbl_cl["labels"]
        lbl["pooled_and_clustered_labels_agree"] = lbl["labels"] == lbl_cl["labels"]
        lbl["fp32_chat50_kl_ratio_to_FULL"] = arm_summaries[an]["chat50_fp32_primary"]["ratio_to_FULL_mean_kl"]
        per_head_labels[hn] = lbl

        ac_7c_delta_vs_full[hn] = {}
        for cn in ("c2:alias_chain:A", "c2:alias_chain:B"):
            ff = arm_summaries["FULL"]["alias_chain_7class_primary"][cn]["pooled"]["frac_of_all"]
            zf = arm_summaries[an]["alias_chain_7class_primary"][cn]["pooled"]["frac_of_all"]
            ac_7c_delta_vs_full[hn][cn] = {k: round(zf[k] - ff[k], 5) for k in ff}

        print(
            f"  [HEAD {hn}] labels={lbl['labels']} | d_W8={pp['WEAK_8_pooled_3840']['diff_zero_minus_full']:+.4f} "
            f"d_tbl2={pp['table_rows_2_pooled_960']['diff_zero_minus_full']:+.4f} "
            f"d_acA={pp['cells_pooled_480']['c2:alias_chain:A']['diff_zero_minus_full']:+.4f} "
            f"d_acB={pp['cells_pooled_480']['c2:alias_chain:B']['diff_zero_minus_full']:+.4f} "
            f"d_sV1={pp['cells_pooled_480']['scope_V1:py_nocmt']['diff_zero_minus_full']:+.4f} "
            f"d_fabB={pp['cells_pooled_480']['c2:func_arg_binding:B']['diff_zero_minus_full']:+.4f} | "
            f"KL/FULL={lbl['fp32_chat50_kl_ratio_to_FULL']:.3f}x",
            flush=True,
        )

    ref_sc = score_referee_item_r(per_head_labels)

    report = {
        "status": "OK",
        "experiment": "item_r_union6_broad_per_head_zeroing",
        "authority_ref": "AUTHOR'S NOTE 2026-12-08 10:27 PT Item R",
        "model_chat": f"google/gemma-4-E2B-it@{REV_E2B_IT}",
        "open_book_disclaimer": "Exploratory open-book diagnostic only (0 training; 0 paper/ diffs; zero raw text stored).",
        "caveat": REQUIRED_CAVEAT,
        "zero_text_stored": True,
        "code_executed": False,
        "q_row_only_deltas_asserted": True,
        "allow_tf32": False,
        "config": {
            "heads": list(UNION6_HEAD_NAMES),
            "expected_n_params_full": EXPECTED_U6_PARAMS,
            "seeds": list(SEEDS_3),
            "n_arms_per_seed": len(arm_defs),
            "n_total_evals": len(arm_defs) * len(SEEDS_3),
            "boot_seed_pooled_primary": BOOT_SEED_R,
            "n_boot": N_BOOT,
            "fab_b_note": "c2:func_arg_binding:B is TRAINED in BROAD_9600; c2:alias_chain:A and :B are strictly held-out.",
            "chat50_protocol": "common L15 IEEE fp32-tail (allow_tf32=False, exact 89851fa protocol)",
            "chat50_requests_sha256": chat50_sha,
        },
        "input_delta_sha256": delta_shas,
        "upstream_hashes": {
            "union6_broad_report": EXPECTED_U6B_REP_SHA,
            "item_m_script": EXPECTED_ITEM_M_SCRIPT_SHA,
            "chat50_fp32_report": EXPECTED_CHAT50_FP32_SHA,
            "top3_s101_delta": t3_sha,
        },
        "fp32_parity_checks": {
            "ZERO_CONTROL_kl": z_chk["mean_kl_first32_full_vocab"],
            "ZERO_CONTROL_id48": z_chk["frac_identical_tok_seq_48"],
            "S_HEAD_TOP3_s101_observed": float(f"{r_t3['mean_kl_first32_full_vocab']:.8e}"),
            "S_HEAD_TOP3_s101_89851fa": TOP3_FP32_KL_S101_89851FA,
            "S_HEAD_TOP3_s101_abs_diff": float(f"{t3_diff:.3e}"),
            "ctx_meta": fp_ctx_meta,
        },
        "repro_gate_vs_b458bca": repro_gate,
        "untouched_reference_primary": {
            c: unt_pri[c]["acc"] for c in check_cells
        },
        "per_head_labels_1027pt": per_head_labels,
        "referee_scorecard_1027pt": ref_sc,
        "paired_boot_seeds_pooled_primary": paired_pooled,
        "paired_boot_item_clustered_companion": paired_seed_avg_companion,
        "alias_chain_7class_delta_zero_minus_full": ac_7c_delta_vs_full,
        "arm_summaries": arm_summaries,
        "env": {"python": platform.python_version(), "host": platform.node()},
        "post_unload_vram_mb": resid_mb,
        "elapsed_sec": round(time.time() - t0, 2),
        "script_sha256": old_s2.sha256_file(Path(__file__)),
    }
    old_s2.atomic_write_json(rep_path, report)
    rep_sha = old_s2.sha256_file(rep_path)
    print(f"\n[CAVEAT] {REQUIRED_CAVEAT}", flush=True)
    print(
        f"[DONE ITEM R] {rep_path.name} ({rep_path.stat().st_size} B, SHA={rep_sha}) "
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
