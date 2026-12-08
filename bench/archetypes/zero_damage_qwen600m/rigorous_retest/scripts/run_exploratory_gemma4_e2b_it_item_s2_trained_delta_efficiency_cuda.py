#!/usr/bin/env python3
"""AUTHOR'S NOTE 2026-12-08 13:06 PT: Item S2 — One-Step Efficiency of the Directions Training Actually Took.

Eval-only, 0 training steps, untouched google/gemma-4-E2B-it, TF32 disabled, Q rows ONLY.
Directly reuses Item S (4a08462, script b5d101b6) protocol, IEEE fp32 L15..34 tail, K-FAC
curvature (bbf05227 / 93e324f1, 14 X_struct cells, seed 20262641, M=2), gradient slices
(seed 20262850, n=1,412), validation slices (seed 20262851, n=1,412), and eps (0.05 primary,
0.02 check) on SPEC4 heads ((24,7), (24,3), (20,3), (18,7)).

Directions (12 total), each normalized to total SPEC4 Q-row L2 = eps:
  - Saved trained deltas (already descent moves W_trained - W_0), applied as W_0 + eps * d:
      * P1_DELTA_s101..s103    (P1 SPEC4_BROAD step-500)
      * P1_DELTA100_s101..s103 (P1 SPEC4_BROAD step-100; verified existing, never retrained)
      * M2_DELTA_s101..s103    (M2 SPEC4 step-500)
  - Gradient directions, applied as W_0 - eps * d (exact Item S sign convention):
      * RAW, NAT_1e-4 (gamma=1e-4), NAT_1e-3 (gamma=1e-3)
      * Must match Item S report 452c0e0e to <= 1e-6 relative (KL, val loss drop, pred KL,
        efficiency), else write status='REPRO_MISMATCH' and exit nonzero!

Label (eps = 0.05, unrounded):
  - NAT_HEADROOM: max(eff(NAT_1e-4), eff(NAT_1e-3)) >= 10.0 * mean(eff(P1_DELTA_s101..103)).
    (Companion using mean(dL)/mean(KL), P1_DELTA100, M2_DELTA, and table-only efficiency logged.)

Mandatory caveats (13:06 PT, printed verbatim):
  (i)   compares step directions at one small size, not 500-step training;
  (ii)  a trained delta is a 500-step chord, not a step-0 tangent, which lowers its step-0 loss drop;
  (iii) P1 trained on the BROAD_9600 pool the validation slices are drawn from, which raises its loss drop;
  (iv)  M2 trained on the narrower M2 mix, so read M2_DELTA mainly on table and WEAK-6.

Blind referee predictions (13:06 PT, verbatim):
  S2-P1 (low confidence): NAT_HEADROOM does NOT hold.
  S2-P2: P1_DELTA measured/predicted KL ratio lies between 10 and 60 (the under-count range seen in training).

zero_text_stored = True; code_executed = False; exploratory; 0 paper/ diffs.
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
import platform
import sys
import tempfile
import time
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
import run_exploratory_gemma4_e2b_it_chat50_fp32_cuda as c50_mod  # noqa: E402
import run_exploratory_gemma4_e2b_it_g1_find_cuda as g1_mod  # noqa: E402
import run_exploratory_gemma4_e2b_it_g2_step1_stack_cuda as g2s1_mod  # noqa: E402
import run_exploratory_gemma4_e2b_it_g2_step2_train_cuda as old_s2  # noqa: E402
import run_exploratory_gemma4_e2b_it_g2_step2_v0935_cuda as v0935  # noqa: E402
import run_exploratory_gemma4_e2b_it_item_s_nullspace_cuda as smod  # noqa: E402
import run_exploratory_gemma4_e2b_it_shead_d0_curvature_cuda as sd0_mod  # noqa: E402
import run_exploratory_gemma4_e2b_it_testb_replay_fisher_cuda as tb_mod  # noqa: E402
import run_exploratory_gemma4_e2b_repair_pilot_cuda as gp_mod  # noqa: E402

REV_E2B_IT = g1_mod.REV_E2B_IT
START_LAYER = int(smod.START_LAYER)  # 15
ALL_7_LAYERS: tuple[int, ...] = tuple(smod.ALL_7_LAYERS)
SPEC4_HEADS: tuple[tuple[int, int], ...] = ((24, 7), (24, 3), (20, 3), (18, 7))
SPEC4_KEYS: set[str] = {f"{l}:{h}" for l, h in SPEC4_HEADS}
SPEC4_LAYERS: tuple[int, ...] = (18, 20, 24)
SEEDS_3: tuple[int, int, int] = (101, 102, 103)

EPS_PRIMARY = 0.05
EPS_CHECK = 0.02
REPRO_REL_TOL = 1e-6
QUAD_EXPECTED = (EPS_PRIMARY / EPS_CHECK) ** 2  # 6.25
QUAD_LO = QUAD_EXPECTED * 0.75  # 4.6875
QUAD_HI = QUAD_EXPECTED * 1.25  # 7.8125

EXPECTED_ITEM_S_SCRIPT_SHA = "b5d101b6aef72cbfcfb3c19c73ea839bfdc91df547f3bdb0dbaff6c824ef7817"
EXPECTED_ITEM_S_REPORT_SHA = "452c0e0e5ee94edbebc0620c8e93dea427aee718e8c02d86fc9775133f1fa3f0"
EXPECTED_KFAC_P2_SHA = "bbf05227125e180afe0f5286fae3966293438fe35c39f339494e073f942f6cbb"
EXPECTED_KFAC_EXT_SHA = "93e324f126fcb9cb4b2b5a56b63c81f55176dd09aca75e54422af774d3910fab"
EXPECTED_CHAT50_FP32_SHA = "1e19f29f8bb208244218f0454eea84a9d0511b9b4326b2dd1ad7fe9ef34a64eb"
EXPECTED_TOP3_S101_SHA = "b9de102073cd1aa52837d6dd9dab7cf2981f6a63643fd2fcb13858b0cbc8fb41"
EXPECTED_TOP3_S101_FP32_KL = 7.41201968e-5
EXPECTED_BROAD_MIX_SHA = "db2b515d6bba012c9dda29051da7ad60f90f9aa864d5d1290b6dfa612296cb2b"

DELTA_SPECS: tuple[tuple[str, str, str, str], ...] = (
    ("P1_DELTA_s101", "P1_DELTA", "gemma4_e2b_it_item_p1_spec4_broad/delta_P1_SPEC4_BROAD_s101.pt", "68ff64024db087b0fe6b59a6883a50328f4c43623441a31d8f770f551e1fb717"),
    ("P1_DELTA_s102", "P1_DELTA", "gemma4_e2b_it_item_p1_spec4_broad/delta_P1_SPEC4_BROAD_s102.pt", "44ebd1a647075728532439b95ecd9721934ac07c8f75f382d921411cb01a1f8e"),
    ("P1_DELTA_s103", "P1_DELTA", "gemma4_e2b_it_item_p1_spec4_broad/delta_P1_SPEC4_BROAD_s103.pt", "2cfa215dc3ad32e33dc9706860ad2c07cc9305bc99a4f9b40fa64e62868ff381"),
    ("P1_DELTA100_s101", "P1_DELTA100", "gemma4_e2b_it_item_p1_spec4_broad/delta_P1_SPEC4_BROAD_s101_step100.pt", "85cf09835508382030782e1a35730a3983bf371774b39f7f2730246aaeea5e19"),
    ("P1_DELTA100_s102", "P1_DELTA100", "gemma4_e2b_it_item_p1_spec4_broad/delta_P1_SPEC4_BROAD_s102_step100.pt", "6522fa08de114ae9fc17cd36de8017ae8736ec7abc8a075fa50d518a89a254dd"),
    ("P1_DELTA100_s103", "P1_DELTA100", "gemma4_e2b_it_item_p1_spec4_broad/delta_P1_SPEC4_BROAD_s103_step100.pt", "d662b540ad10f7ac1cf4beb4340b37dd161dec3898c6ee337bde186a1462eaa8"),
    ("M2_DELTA_s101", "M2_DELTA", "gemma4_e2b_it_item_m2_spec4/delta_M2_SPEC4_s101.pt", "1555dab68115fc97c6dc87f378274e237e47f6fc57b1157777757135f274161e"),
    ("M2_DELTA_s102", "M2_DELTA", "gemma4_e2b_it_item_m2_spec4/delta_M2_SPEC4_s102.pt", "939a70b0dd5e629634b47b291db538d11a694c6f886215148d55248fd76e0dd5"),
    ("M2_DELTA_s103", "M2_DELTA", "gemma4_e2b_it_item_m2_spec4/delta_M2_SPEC4_s103.pt", "1dbaa94f69ff2f78d05bb5e65d5ace7e37291ec85de00d9e31b96d302bf93200"),
)

MANDATORY_CAVEATS_S2: list[str] = [
    "(i) compares step directions at one small size, not 500-step training;",
    "(ii) a trained delta is a 500-step chord, not a step-0 tangent, which lowers its step-0 loss drop;",
    "(iii) P1 trained on the BROAD_9600 pool the validation slices are drawn from, which raises its loss drop;",
    "(iv) M2 trained on the narrower M2 mix, so read M2_DELTA mainly on table and WEAK-6.",
]

VERBATIM_REFEREE_S2: dict[str, str] = {
    "S2-P1": "S2-P1 (low confidence): NAT_HEADROOM does NOT hold.",
    "S2-P2": "S2-P2: P1_DELTA measured/predicted KL ratio lies between 10 and 60 (the under-count range seen in training).",
}


def default_v4_dir() -> Path:
    return SCRIPT_DIR.parent / "v4_reasoning_unlock"


def default_ck_root() -> Path:
    return Path.home() / "systemone/saved_livesync_ckpts"


def default_report_path() -> Path:
    return default_v4_dir() / "exploratory_gemma4_e2b_it_item_s2_trained_delta_efficiency_report.json"


def load_spec4_qrow_delta_f64(path: Path, expected_sha: str) -> tuple[dict[tuple[int, int], np.ndarray], dict[str, Any]]:
    """Read-only load of a saved SPEC4 Q-row delta with strict SHA + Q-row-only + finiteness assertions."""
    import torch

    got_sha = old_s2.sha256_file(path)
    assert got_sha == expected_sha, f"SHA mismatch on {path.name}: {got_sha} != {expected_sha}"
    ck = torch.load(path, map_location="cpu", weights_only=True)
    bad_top = [k for k in ck.keys() if str(k).lower() in ("o", "do", "o_proj", "o_heads") or "o_proj" in str(k).lower()]
    assert not bad_top, f"Unexpected o_proj key(s) in {path.name}: {bad_top}"
    assert "dq" in ck and set(ck["dq"].keys()) == SPEC4_KEYS, (path.name, sorted(ck.get("dq", {}).keys()))
    out: dict[tuple[int, int], np.ndarray] = {}
    exp_hd = {(24, 7): 512, (24, 3): 512, (20, 3): 256, (18, 7): 256}
    sq = 0.0
    for lh in SPEC4_HEADS:
        arr = ck["dq"][f"{lh[0]}:{lh[1]}"].detach().to(torch.float64).numpy().copy()
        assert arr.shape == (exp_hd[lh], 1536) and np.all(np.isfinite(arr)), (path.name, lh, arr.shape)
        out[lh] = arr
        sq += float(np.sum(arr * arr))
    fro = math.sqrt(sq)
    assert fro > 0.0 and math.isfinite(fro), (path.name, fro)
    audit = {
        "basename": path.name,
        "sha256": got_sha,
        "top_keys": sorted(ck.keys()),
        "dq_keys": sorted(ck["dq"].keys()),
        "n_o_keys": 0,
        "unscaled_fro_l2": round(fro, 6),
        "unscaled_fro_l2_unrounded": fro,
    }
    return out, audit


def rel_diff(obs: float, ref: float) -> float:
    assert math.isfinite(obs) and math.isfinite(ref), (obs, ref)
    denom = max(abs(ref), 1e-30)
    return abs(obs - ref) / denom


def check_item_s_repro(
    s2_eps05: dict[str, dict[str, Any]],
    s2_eps02: dict[str, dict[str, Any]],
    item_s_rep: dict[str, Any],
    tol: float = REPRO_REL_TOL,
) -> dict[str, Any]:
    """Verify RAW, NAT_1e-4 (eps=0.05 & 0.02) and NAT_1e-3 (eps=0.05) match Item S to <= 1e-6 relative."""
    sp = item_s_rep["part_c_one_step_test"]["SPEC4"]
    pairs: list[tuple[str, dict[str, Any], dict[str, Any]]] = [
        ("eps0.05_RAW", s2_eps05["RAW"], sp["eps_results"]["0.05"]["RAW"]),
        ("eps0.05_NAT_1e-4", s2_eps05["NAT_1e-4"], sp["eps_results"]["0.05"]["NAT"]),
        ("eps0.05_NAT_1e-3", s2_eps05["NAT_1e-3"], sp["nat_damping_sensitivity_eps05"]["NAT_kron_0.001"]),
        ("eps0.02_RAW", s2_eps02["RAW"], sp["eps_results"]["0.02"]["RAW"]),
        ("eps0.02_NAT_1e-4", s2_eps02["NAT_1e-4"], sp["eps_results"]["0.02"]["NAT"]),
    ]
    checks: dict[str, dict[str, Any]] = {}
    max_rel_all = 0.0
    mismatches: list[str] = []
    for tag, got, ref in pairs:
        g_kl = float(got["fp32_chat50_kl_unrounded"])
        r_kl = float(ref["fp32_chat50_kl_unrounded"])
        g_dl = float(got["val_loss_drop_pooled_unrounded"])
        r_dl = float(ref["val_loss_drop_pooled_unrounded"])
        g_pr = float(got["pred_kfac_kl_undamped_unrounded"])
        r_pr = float(ref["pred_kfac_kl_undamped"])  # stored with 9 sig figs in Item S (e.g. .8e -> <= 5e-9 rounding)
        assert g_kl > 0.0 and r_kl > 0.0, (tag, g_kl, r_kl)
        g_ef = g_dl / g_kl
        r_ef = r_dl / r_kl
        rk = rel_diff(g_kl, r_kl)
        rd = rel_diff(g_dl, r_dl)
        rp = rel_diff(g_pr, r_pr)
        re_ = rel_diff(g_ef, r_ef)
        id48_ok = True
        if "fp32_chat50_id48" in ref:
            id48_ok = (float(got["fp32_chat50_id48"]) == float(ref["fp32_chat50_id48"]))
        mx = max(rk, rd, rp, re_)
        max_rel_all = max(max_rel_all, mx)
        ok = (mx <= tol) and id48_ok
        if not ok:
            mismatches.append(f"{tag}(max_rel={mx:.6e},id48_ok={id48_ok})")
        checks[tag] = {
            "kl_rel": float(f"{rk:.6e}"),
            "val_drop_pooled_rel": float(f"{rd:.6e}"),
            "pred_kfac_kl_rel": float(f"{rp:.6e}"),
            "eff_pooled_rel": float(f"{re_:.6e}"),
            "id48_exact_match": id48_ok,
            "max_rel": float(f"{mx:.6e}"),
            "pass": ok,
        }
    return {
        "tol_rel": tol,
        "passed": len(mismatches) == 0,
        "max_rel_across_all": float(f"{max_rel_all:.6e}"),
        "mismatches": mismatches,
        "per_direction": checks,
    }


def classify_and_score_s2(
    eff_nat_1e4: float,
    eff_nat_1e3: float,
    p1_seed_effs: list[float],
    p1_seed_dls: list[float],
    p1_seed_kls: list[float],
    p1_seed_mps: list[float],
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Exact 13:06 PT NAT_HEADROOM label & blind referee scorecard (unrounded at eps=0.05)."""
    assert len(p1_seed_effs) == 3 and len(p1_seed_mps) == 3 and len(p1_seed_dls) == 3 and len(p1_seed_kls) == 3
    mean_p1_kl = float(np.mean(p1_seed_kls))
    assert mean_p1_kl > 0.0 and math.isfinite(mean_p1_kl), p1_seed_kls
    better_nat_name = "NAT_1e-4" if eff_nat_1e4 >= eff_nat_1e3 else "NAT_1e-3"
    better_nat_eff = max(eff_nat_1e4, eff_nat_1e3)
    mean_p1_eff = float(np.mean(p1_seed_effs))
    ratio_of_means_eff = float(np.mean(p1_seed_dls)) / mean_p1_kl

    if mean_p1_eff > 0.0:
        ratio_nat_over_p1: float | None = better_nat_eff / mean_p1_eff
        nat_headroom = bool(better_nat_eff >= 10.0 * mean_p1_eff)
        nonpos_note = None
    elif better_nat_eff > 0.0:
        ratio_nat_over_p1 = None
        nat_headroom = True
        nonpos_note = "P1_DELTA mean efficiency <= 0 while better NAT efficiency > 0."
    else:
        ratio_nat_over_p1 = None
        nat_headroom = False
        nonpos_note = "Both P1_DELTA mean efficiency <= 0 and better NAT efficiency <= 0."

    rom_headroom = bool(better_nat_eff >= 10.0 * ratio_of_means_eff) if ratio_of_means_eff > 0.0 else bool(better_nat_eff > 0.0)

    labels = {
        "NAT_HEADROOM": nat_headroom,
        "active_labels": ["NAT_HEADROOM"] if nat_headroom else [],
        "better_nat_direction": better_nat_name,
        "better_nat_eff_unrounded": better_nat_eff,
        "eff_NAT_1e4_unrounded": eff_nat_1e4,
        "eff_NAT_1e3_unrounded": eff_nat_1e3,
        "P1_DELTA_mean_eff_unrounded": mean_p1_eff,
        "P1_DELTA_seed_effs": [float(f"{x:.6e}") for x in p1_seed_effs],
        "ratio_better_nat_over_mean_P1_eff": float(f"{ratio_nat_over_p1:.6e}") if ratio_nat_over_p1 is not None else None,
        "bar_ge": 10.0,
        "nonpositive_p1_note": nonpos_note,
        "companion_ratio_of_means_P1_eff": float(f"{ratio_of_means_eff:.6e}"),
        "companion_ratio_better_nat_over_rom_P1": (
            float(f"{better_nat_eff / ratio_of_means_eff:.6e}") if ratio_of_means_eff > 0.0 else None
        ),
        "companion_NAT_HEADROOM_using_ratio_of_means": rom_headroom,
    }

    mean_p1_mp = float(np.mean(p1_seed_mps))
    n_seeds_in_10_60 = sum(1 for v in p1_seed_mps if 10.0 <= v <= 60.0)
    p1_hit = bool(not nat_headroom)
    p2_hit = bool(10.0 <= mean_p1_mp <= 60.0)
    checks = {
        "S2_P1_no_NAT_HEADROOM_low_conf": {
            "verbatim": VERBATIM_REFEREE_S2["S2-P1"],
            "confidence": "low",
            "match": p1_hit,
            "observed_NAT_HEADROOM": nat_headroom,
            "ratio_better_nat_over_mean_P1_eff": labels["ratio_better_nat_over_mean_P1_eff"],
        },
        "S2_P2_P1_DELTA_mp_in_10_to_60": {
            "verbatim": VERBATIM_REFEREE_S2["S2-P2"],
            "match": p2_hit,
            "band": [10.0, 60.0],
            "observed_P1_mean_mp": round(mean_p1_mp, 6),
            "observed_P1_seed_mps": [round(v, 6) for v in p1_seed_mps],
            "n_seeds_in_band": n_seeds_in_10_60,
        },
    }
    nm = int(p1_hit) + int(p2_hit)
    ref_sc = {
        "status": "BLIND_BEFORE_PREREG_AND_RUN",
        "authority": "AUTHOR'S NOTE 2026-12-08 13:06 PT Item S2",
        "n_matched": nm,
        "n_total": 2,
        "score_str": f"{nm}/2",
        "overall_match": nm == 2,
        "checks": checks,
    }
    return labels, ref_sc


def dir_cosine(
    a: dict[tuple[int, int], np.ndarray],
    b: dict[tuple[int, int], np.ndarray],
) -> float:
    va = np.concatenate([a[lh].reshape(-1) for lh in SPEC4_HEADS])
    vb = np.concatenate([b[lh].reshape(-1) for lh in SPEC4_HEADS])
    na = float(np.linalg.norm(va))
    nb = float(np.linalg.norm(vb))
    assert na > 0.0 and nb > 0.0
    return float(np.dot(va, vb) / (na * nb))


def mode_self_test() -> None:
    assert tuple(smod.HEAD_SETS_B["SPEC4"]) == SPEC4_HEADS
    assert old_s2.sha256_file(SCRIPT_DIR / "run_exploratory_gemma4_e2b_it_item_s_nullspace_cuda.py") == EXPECTED_ITEM_S_SCRIPT_SHA
    sr_p = default_v4_dir() / "exploratory_gemma4_e2b_it_item_s_nullspace_report.json"
    assert old_s2.sha256_file(sr_p) == EXPECTED_ITEM_S_REPORT_SHA
    s_rep = json.loads(sr_p.read_text(encoding="utf-8"))
    sp = s_rep["part_c_one_step_test"]["SPEC4"]
    # Pre-touch all 5 reference entries in Item S report
    for ek, dk in (("0.05", "RAW"), ("0.05", "NAT"), ("0.02", "RAW"), ("0.02", "NAT")):
        e = sp["eps_results"][ek][dk]
        _ = float(e["fp32_chat50_kl_unrounded"])
        _ = float(e["val_loss_drop_pooled_unrounded"])
        _ = float(e["pred_kfac_kl_undamped"])
    e3 = sp["nat_damping_sensitivity_eps05"]["NAT_kron_0.001"]
    _ = float(e3["fp32_chat50_kl_unrounded"]), float(e3["val_loss_drop_pooled_unrounded"]), float(e3["pred_kfac_kl_undamped"])

    # Verify upstream K-FAC / chat50 / anchor files
    assert old_s2.sha256_file(smod.default_kfac_p2_path()) == EXPECTED_KFAC_P2_SHA
    assert old_s2.sha256_file(smod.default_kfac_ext_path()) == EXPECTED_KFAC_EXT_SHA
    assert old_s2.sha256_file(default_v4_dir() / "exploratory_gemma4_e2b_it_chat50_fp32_report.json") == EXPECTED_CHAT50_FP32_SHA
    assert old_s2.sha256_file(default_ck_root() / "gemma4_e2b_it_shead_arm/delta_S_HEAD_TOP3_s101.pt") == EXPECTED_TOP3_S101_SHA

    # Verify all 9 saved SPEC4 deltas exist, match pinned SHA, Q-row-only (0 o_proj keys), exact shapes, finite
    ck_root = default_ck_root()
    fros: dict[str, float] = {}
    for dname, _grp, rel_p, sha in DELTA_SPECS:
        _dm, aud = load_spec4_qrow_delta_f64(ck_root / rel_p, sha)
        assert aud["n_o_keys"] == 0
        fros[dname] = aud["unscaled_fro_l2"]

    # Unit checks for repro gate, label, and referee scorecard
    mock05 = {
        "RAW": {**sp["eps_results"]["0.05"]["RAW"], "pred_kfac_kl_undamped_unrounded": float(sp["eps_results"]["0.05"]["RAW"]["pred_kfac_kl_undamped"])},
        "NAT_1e-4": {**sp["eps_results"]["0.05"]["NAT"], "pred_kfac_kl_undamped_unrounded": float(sp["eps_results"]["0.05"]["NAT"]["pred_kfac_kl_undamped"])},
        "NAT_1e-3": {**e3, "pred_kfac_kl_undamped_unrounded": float(e3["pred_kfac_kl_undamped"])},
    }
    mock02 = {
        "RAW": {**sp["eps_results"]["0.02"]["RAW"], "pred_kfac_kl_undamped_unrounded": float(sp["eps_results"]["0.02"]["RAW"]["pred_kfac_kl_undamped"])},
        "NAT_1e-4": {**sp["eps_results"]["0.02"]["NAT"], "pred_kfac_kl_undamped_unrounded": float(sp["eps_results"]["0.02"]["NAT"]["pred_kfac_kl_undamped"])},
    }
    assert check_item_s_repro(mock05, mock02, s_rep)["passed"] is True
    bad05 = dict(mock05)
    bad05["RAW"] = dict(mock05["RAW"], fp32_chat50_kl_unrounded=mock05["RAW"]["fp32_chat50_kl_unrounded"] * 1.00001)
    assert check_item_s_repro(bad05, mock02, s_rep)["passed"] is False

    l_yes, r_yes = classify_and_score_s2(2.4e6, 5.0e5, [2.0e5, 2.4e5, 2.8e5], [0.1, 0.1, 0.1], [5e-7, 4e-7, 3.5e-7], [15.0, 25.0, 35.0])
    assert l_yes["NAT_HEADROOM"] is True and r_yes["n_matched"] == 1  # S2-P1 MISS, S2-P2 HIT
    l_no, r_no = classify_and_score_s2(2.4e6, 5.0e5, [3.0e5, 3.0e5, 3.0e5], [0.1, 0.1, 0.1], [3e-7, 3e-7, 3e-7], [10.0, 60.0, 35.0])
    assert l_no["NAT_HEADROOM"] is False and r_no["n_matched"] == 2
    l_neg, _ = classify_and_score_s2(2.4e6, 5.0e5, [-1.0, -2.0, -3.0], [-0.01, -0.02, -0.03], [1e-6, 1e-6, 1e-6], [5.0, 6.0, 7.0])
    assert l_neg["NAT_HEADROOM"] is True and l_neg["ratio_better_nat_over_mean_P1_eff"] is None

    with tempfile.TemporaryDirectory() as td:
        tp = Path(td) / "s2.json"
        json.dumps({"ok": True, "l": l_no, "r": r_no}, allow_nan=False)
        old_s2.atomic_write_json(tp, {"ok": True, "l": l_no, "r": r_no})
        assert json.loads(tp.read_text(encoding="utf-8"))["ok"] is True

    print(f"SELF_TEST_OK: Item S2 | 9/9 SPEC4 Q-row deltas verified (incl. P1 step-100!) | Item S repro gate & labels OK | fros={fros}")


def mode_run(args: argparse.Namespace) -> None:
    import torch
    from transformers import AutoTokenizer

    t0_all = time.time()
    assert platform.system() == "Linux"
    assert torch.cuda.is_available()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")

    assert old_s2.sha256_file(SCRIPT_DIR / "run_exploratory_gemma4_e2b_it_item_s_nullspace_cuda.py") == EXPECTED_ITEM_S_SCRIPT_SHA
    sr_p = default_v4_dir() / "exploratory_gemma4_e2b_it_item_s_nullspace_report.json"
    assert old_s2.sha256_file(sr_p) == EXPECTED_ITEM_S_REPORT_SHA
    item_s_rep = json.loads(sr_p.read_text(encoding="utf-8"))

    p2_kp = smod.default_kfac_p2_path()
    ext_kp = smod.default_kfac_ext_path()
    c50_p = default_v4_dir() / "exploratory_gemma4_e2b_it_chat50_fp32_report.json"
    t3_p = default_ck_root() / "gemma4_e2b_it_shead_arm/delta_S_HEAD_TOP3_s101.pt"
    chat50_p = v0935.default_chat50_path()
    assert old_s2.sha256_file(p2_kp) == EXPECTED_KFAC_P2_SHA
    assert old_s2.sha256_file(ext_kp) == EXPECTED_KFAC_EXT_SHA
    assert old_s2.sha256_file(c50_p) == EXPECTED_CHAT50_FP32_SHA
    assert old_s2.sha256_file(t3_p) == EXPECTED_TOP3_S101_SHA
    assert old_s2.sha256_file(chat50_p) == v0935.EXPECTED_CHAT50_SHA

    rep_path = Path(args.report_path) if args.report_path else default_report_path()
    ck_root = default_ck_root()

    # Load all 9 saved SPEC4 Q-row deltas (read-only, SHA & Q-row-only asserted)
    saved_deltas: dict[str, dict[tuple[int, int], np.ndarray]] = {}
    delta_audits: dict[str, dict[str, Any]] = {}
    for dname, grp, rel_p, sha in DELTA_SPECS:
        dm, aud = load_spec4_qrow_delta_f64(ck_root / rel_p, sha)
        aud["group"] = grp
        saved_deltas[dname] = dm
        delta_audits[dname] = aud

    # Load verified K-FAC curvature for SPEC4 layers (18, 20, 24) from bbf05227 and assert exact 0.0 vs 93e324f1
    assert tuple(smod.HEAD_SETS_B["SPEC4"]) == SPEC4_HEADS
    ck_p2 = torch.load(p2_kp, map_location="cpu", weights_only=True)
    ck_ext = torch.load(ext_kp, map_location="cpu", weights_only=True)
    A_map: dict[int, np.ndarray] = {}
    G_map: dict[tuple[int, int], np.ndarray] = {}
    kfac_rel_diffs: dict[str, float] = {}
    for li in SPEC4_LAYERS:
        a_p2 = ck_p2["A_all"][str(li)].double().numpy().copy()
        a_ex = ck_ext["A_all"][str(li)].double().numpy()
        r = float(np.linalg.norm(a_p2 - a_ex) / np.linalg.norm(a_ex))
        assert r == 0.0, (li, r)
        kfac_rel_diffs[f"A_L{li}"] = r
        A_map[li] = a_p2
    for lh in SPEC4_HEADS:
        g_p2 = ck_p2["G_all"][f"{lh[0]}:{lh[1]}"].double().numpy().copy()
        g_ex = ck_ext["G_all"][f"{lh[0]}:{lh[1]}"].double().numpy()
        r = float(np.linalg.norm(g_p2 - g_ex) / np.linalg.norm(g_ex))
        assert r == 0.0, (lh, r)
        kfac_rel_diffs[f"G_L{lh[0]}H{lh[1]}"] = r
        G_map[lh] = g_p2
    del ck_p2, ck_ext

    # Exact Item S BROAD_9600 split (seed 20262850 grad, seed 20262851 val)
    snap_it = Path.home() / ".cache/huggingface/hub/models--google--gemma-4-E2B-it/snapshots" / REV_E2B_IT
    gtok = AutoTokenizer.from_pretrained(str(snap_it), local_files_only=True)
    qtok = AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B-Base", local_files_only=True)
    assert g1_mod.format_spec_hashes() == g2s1_mod.EXPECTED_SPEC_HASHES

    records, _, _, _ = g2s1_mod.build_g1_eval_records(gtok)
    raw_prompts = [gtok.decode(r["ids_raw"][1:], skip_special_tokens=False) for r in records]
    mix = v0935.build_training_mixes(qtok, gtok, raw_prompts)
    broad_items = mix["broad_items"]
    broad_ids = mix["broad_ids"]
    broad_ans = [int(x) for x in mix["broad_ans"]]
    assert len(broad_ids) == 9600 and v0935.sha256_id_lists(broad_ids) == EXPECTED_BROAD_MIX_SHA
    grad_idx, val_idx, split_meta = smod.split_broad_groups(broad_items)
    for gn in ("table", "weak6", "broad"):
        assert split_meta[gn]["grad_idx_sha256"] == item_s_rep["data_splits_broad_9600"][gn]["grad_idx_sha256"]
        assert split_meta[gn]["val_idx_sha256"] == item_s_rep["data_splits_broad_9600"][gn]["val_idx_sha256"]

    chat50_reqs = list(json.loads(chat50_p.read_text(encoding="utf-8"))["requests"])
    chat50_ids = [
        gtok.encode(
            gtok.apply_chat_template([{"role": "user", "content": r}], tokenize=False, add_generation_prompt=True, enable_thinking=False),
            add_special_tokens=False,
        )
        for r in chat50_reqs
    ]
    del qtok, records, raw_prompts

    grad_flat_ids: list[list[int]] = []
    grad_flat_ans: list[int] = []
    grad_slices: dict[str, tuple[int, int]] = {}
    val_flat_ids: list[list[int]] = []
    val_flat_ans: list[int] = []
    val_slices: dict[str, tuple[int, int]] = {}
    for gn in ("table", "weak6", "broad"):
        gs = len(grad_flat_ids)
        for i in grad_idx[gn]:
            grad_flat_ids.append(broad_ids[i])
            grad_flat_ans.append(broad_ans[i])
        grad_slices[gn] = (gs, len(grad_flat_ids))
        vs = len(val_flat_ids)
        for i in val_idx[gn]:
            val_flat_ids.append(broad_ids[i])
            val_flat_ans.append(broad_ans[i])
        val_slices[gn] = (vs, len(val_flat_ids))
    del mix, broad_items, broad_ids, broad_ans

    # Exact fp64 eigendecompositions of SPEC4 A & G
    eig_A: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    eig_G: dict[tuple[int, int], tuple[np.ndarray, np.ndarray]] = {}
    raw_ev_A: dict[int, np.ndarray] = {}
    raw_ev_G: dict[tuple[int, int], np.ndarray] = {}
    for li in SPEC4_LAYERS:
        ea, Qa, _mr, er = smod.eigh_sym_clamped_f64(A_map[li])
        eig_A[li] = (ea, Qa)
        raw_ev_A[li] = er
    for lh in SPEC4_HEADS:
        eg, Qg, _mr, er = smod.eigh_sym_clamped_f64(G_map[lh])
        eig_G[lh] = (eg, Qg)
        raw_ev_G[lh] = er

    print(f"[MODEL] Loading untouched google/gemma-4-E2B-it@{REV_E2B_IT[:12]} (TF32=False, 0 training)...", flush=True)
    model, lm, _layers, _norm, lm_head, softcap = gc_mod.load_base_model(snap_it, "gemma4")
    for p in model.parameters():
        p.requires_grad_(False)
    model.eval()
    gp_mod.set_gemma_attn_impl(model, "sdpa")
    dev = lm_head.weight.device
    W_lm = lm_head.weight.detach()
    sc_val = float(softcap)
    assert abs(sc_val - 30.0) < 1e-6

    grad_cache = tb_mod.cache_single_token_prefix(lm, grad_flat_ids, START_LAYER, dev, batch_size=64, store_kv_on_cpu=True)
    val_cache = tb_mod.cache_single_token_prefix(lm, val_flat_ids, START_LAYER, dev, batch_size=64, store_kv_on_cpu=True)

    _, ref_bf16_cache = g2s1_mod.eval_chat_cost_50(model, lm, W_lm, sc_val, gtok, chat50_ids, dev, None)
    ctx = c50_mod.build_chat50_fp32_context(
        model, lm, W_lm, sc_val, gtok, chat50_ids, ref_bf16_cache,
        touched_layers=ALL_7_LAYERS, start_layer=START_LAYER, dev=dev, batch_size=10,
    )
    del ref_bf16_cache

    z_c50 = c50_mod.eval_chat50_fp32_cached(ctx, lm, {}, dev, scale=0.0)
    assert float(z_c50["mean_kl_first32_full_vocab"]) == 0.0 and float(z_c50["frac_identical_tok_seq_48"]) == 1.0
    t3_ck = torch.load(t3_p, map_location="cpu", weights_only=True)
    assert not any(str(k).lower() in ("o", "do", "o_proj", "o_heads") or "o_proj" in str(k).lower() for k in t3_ck)
    t3_dq = {tuple(map(int, k.split(":"))): v for k, v in t3_ck["dq"].items()}
    r_t3 = c50_mod.eval_chat50_fp32_cached(ctx, lm, t3_dq, dev, scale=1.0)
    t3_kl = float(r_t3["mean_kl_first32_full_vocab"])
    t3_diff = abs(t3_kl - EXPECTED_TOP3_S101_FP32_KL)
    assert t3_diff < 1e-10, (t3_kl, t3_diff)
    del t3_ck, t3_dq, z_c50, r_t3
    print(f"  [PARITY] ZERO_CONTROL KL=0.0 (id48=1.0) | S_HEAD_TOP3 s101={t3_kl:.8e} (diff={t3_diff:.2e})", flush=True)

    layers_f32 = ctx["layers_f32"]
    norm_f32 = ctx["norm_f32"]
    W_f32 = ctx["W_f32"]
    orig_q_f32 = ctx["orig_q_f32"]

    # Compute exact step-0 pooled g_all (matching Item S bitwise!)
    grad_cache = smod._clone_cache_for_autograd(grad_cache)
    grad_ans_t = torch.tensor(grad_flat_ans, dtype=torch.long, device=dev)
    val_ans_t = torch.tensor(val_flat_ans, dtype=torch.long, device=dev)
    g_groups: dict[str, dict[tuple[int, int], np.ndarray]] = {}
    for gn in ("table", "weak6", "broad"):
        gg, _gl = smod._compute_group_grads_fp32_tail(
            layers_f32, norm_f32, W_f32, lm, sc_val, grad_cache, grad_ans_t, grad_slices[gn], dev,
            batch_size=int(args.grad_batch_size),
        )
        g_groups[gn] = {lh: gg[lh] for lh in SPEC4_HEADS}
    del grad_cache, grad_ans_t
    gc.collect()
    torch.cuda.empty_cache()

    n_t = split_meta["table"]["n_grad"]
    n_w = split_meta["weak6"]["n_grad"]
    n_b = split_meta["broad"]["n_grad"]
    n_all = n_t + n_w + n_b
    g_all = {
        lh: (n_t * g_groups["table"][lh] + n_w * g_groups["weak6"][lh] + n_b * g_groups["broad"][lh]) / float(n_all)
        for lh in SPEC4_HEADS
    }
    M_all = {lh: eig_G[lh][1].T @ g_all[lh] @ eig_A[lh[0]][1] for lh in SPEC4_HEADS}

    def _back(M_map: dict[tuple[int, int], np.ndarray]) -> dict[tuple[int, int], np.ndarray]:
        return {lh: eig_G[lh][1] @ M_map[lh] @ eig_A[lh[0]][1].T for lh in SPEC4_HEADS}

    grad_dirs: dict[str, dict[tuple[int, int], np.ndarray]] = {
        "RAW": g_all,
        "NAT_1e-4": _back({lh: M_all[lh] / smod.denom_grid(eig_G[lh][0], eig_A[lh[0]][0], "kron_0.0001") for lh in SPEC4_HEADS}),
        "NAT_1e-3": _back({lh: M_all[lh] / smod.denom_grid(eig_G[lh][0], eig_A[lh[0]][0], "kron_0.001") for lh in SPEC4_HEADS}),
    }

    # Baseline untouched fp32 val loss + restore check
    val_loss_0 = smod._eval_val_loss_fp32_tail(layers_f32, norm_f32, W_f32, lm, sc_val, val_cache, val_ans_t, val_slices, dev)
    sd0_mod.apply_scaled_delta_fp32_tail(layers_f32, orig_q_f32, START_LAYER, {}, 0.0, dev)
    val_loss_z = smod._eval_val_loss_fp32_tail(layers_f32, norm_f32, W_f32, lm, sc_val, val_cache, val_ans_t, val_slices, dev)
    assert max(abs(val_loss_0[k] - val_loss_z[k]) for k in val_loss_0) == 0.0

    # Ordered list: (name, raw_dict, apply_sign)  [+1.0 for saved descent deltas, -1.0 for gradients!]
    all_dir_specs: list[tuple[str, dict[tuple[int, int], np.ndarray], float]] = [
        ("RAW", grad_dirs["RAW"], -1.0),
        ("NAT_1e-4", grad_dirs["NAT_1e-4"], -1.0),
        ("NAT_1e-3", grad_dirs["NAT_1e-3"], -1.0),
    ] + [(dname, saved_deltas[dname], +1.0) for dname, _, _, _ in DELTA_SPECS]

    def _eval_one(dname: str, raw_dir: dict[tuple[int, int], np.ndarray], sign: float, eps: float) -> dict[str, Any]:
        assert sign in (-1.0, +1.0)
        unit, raw_norm = smod.scale_dict_to_l2(raw_dir, 1.0)
        step_f64 = {lh: (sign * float(eps)) * unit[lh] for lh in SPEC4_HEADS}
        step_l2 = math.sqrt(sum(float(np.sum(v * v)) for v in step_f64.values()))
        assert abs(step_l2 - eps) <= 1e-12, (dname, step_l2, eps)

        pred_und = 0.0
        pred_d1e4 = 0.0
        taylor_drop = 0.0
        for lh in SPEC4_HEADS:
            Md = eig_G[lh][1].T @ step_f64[lh] @ eig_A[lh[0]][1]
            lam_h = np.outer(eig_G[lh][0], eig_A[lh[0]][0])
            pred_und += 0.5 * float(np.sum(lam_h * (Md * Md)))
            pred_d1e4 += 0.5 * float(np.sum((lam_h + 1e-4) * (Md * Md)))
            taylor_drop += -float(np.sum(g_all[lh] * step_f64[lh]))
        # Unclamped Kronecker identity check on one hd=512 and one hd=256 head
        for hc in (SPEC4_HEADS[0], SPEC4_HEADS[-1]):
            Gs = 0.5 * (G_map[hc] + G_map[hc].T)
            As = 0.5 * (A_map[hc[0]] + A_map[hc[0]].T)
            q_dir = 0.5 * float(np.sum((Gs @ step_f64[hc]) * (step_f64[hc] @ As)))
            Mdc = eig_G[hc][1].T @ step_f64[hc] @ eig_A[hc[0]][1]
            q_eig = 0.5 * float(np.sum(np.outer(raw_ev_G[hc], raw_ev_A[hc[0]]) * (Mdc * Mdc)))
            assert abs(q_dir - q_eig) <= 1e-10 * max(1.0, abs(q_dir), abs(q_eig)), (dname, hc, q_dir, q_eig)

        dq_t = {lh: torch.from_numpy(step_f64[lh].astype(np.float32)) for lh in SPEC4_HEADS}
        rc = c50_mod.eval_chat50_fp32_cached(ctx, lm, dq_t, dev, scale=1.0)
        meas_kl = float(rc["mean_kl_first32_full_vocab"])
        assert math.isfinite(meas_kl) and meas_kl > 0.0, (dname, eps, meas_kl)

        sd0_mod.apply_scaled_delta_fp32_tail(layers_f32, orig_q_f32, START_LAYER, dq_t, 1.0, dev)
        assert sd0_mod.verify_fp32_untargeted_exact(layers_f32, orig_q_f32, START_LAYER, SPEC4_HEADS) is True
        vl = smod._eval_val_loss_fp32_tail(layers_f32, norm_f32, W_f32, lm, sc_val, val_cache, val_ans_t, val_slices, dev)
        sd0_mod.apply_scaled_delta_fp32_tail(layers_f32, orig_q_f32, START_LAYER, {}, 0.0, dev)
        del dq_t

        drops = {k: float(val_loss_0[k] - vl[k]) for k in ("pooled", "equal_group_mean", "table", "weak6", "broad")}
        assert math.isfinite(pred_und) and pred_und > 0.0, (dname, eps, pred_und)
        eff_pool = drops["pooled"] / meas_kl
        eff_tbl = drops["table"] / meas_kl
        eff_w6 = drops["weak6"] / meas_kl
        eff_br = drops["broad"] / meas_kl
        mp = meas_kl / pred_und
        return {
            "direction": dname,
            "apply_sign": "+1 (W_0 + eps*d)" if sign > 0.0 else "-1 (W_0 - eps*d)",
            "eps_l2": eps,
            "unscaled_dir_l2": float(f"{raw_norm:.6e}"),
            "fp32_chat50_kl": float(f"{meas_kl:.8e}"),
            "fp32_chat50_kl_unrounded": meas_kl,
            "fp32_chat50_kl_fp32ref32": float(rc["mean_kl_first32_fp32ref_full_vocab"]),
            "fp32_chat50_kl_fp32ref48": float(rc["mean_kl_full48_fp32ref_full_vocab"]),
            "fp32_chat50_id48": float(rc["frac_identical_tok_seq_48"]),
            "fp32_chat50_id32": float(rc["frac_identical_tok_seq_32"]),
            "pred_kfac_kl_undamped": float(f"{pred_und:.8e}"),
            "pred_kfac_kl_undamped_unrounded": pred_und,
            "pred_kfac_kl_damped_1e4_companion": float(f"{pred_d1e4:.8e}"),
            "ratio_measured_over_pred_kfac_kl": float(f"{mp:.6e}"),
            "ratio_measured_over_pred_unrounded": mp,
            "val_loss_after": {k: round(vl[k], 6) for k in ("pooled", "equal_group_mean", "table", "weak6", "broad")},
            "val_loss_drop": {k: round(drops[k], 6) for k in ("pooled", "equal_group_mean", "table", "weak6", "broad")},
            "val_loss_drop_pooled_unrounded": drops["pooled"],
            "val_loss_drop_table_unrounded": drops["table"],
            "val_loss_drop_weak6_unrounded": drops["weak6"],
            "val_loss_drop_broad_unrounded": drops["broad"],
            "first_order_taylor_drop_on_grad_slice": round(taylor_drop, 6),
            "efficiency_pooled_drop_over_kl": float(f"{eff_pool:.6e}"),
            "efficiency_pooled_unrounded": eff_pool,
            "efficiency_table_drop_over_kl": float(f"{eff_tbl:.6e}"),
            "efficiency_weak6_drop_over_kl": float(f"{eff_w6:.6e}"),
            "efficiency_broad_drop_over_kl": float(f"{eff_br:.6e}"),
        }

    eps_results: dict[str, dict[str, Any]] = {"0.05": {}, "0.02": {}}
    for eps in (EPS_PRIMARY, EPS_CHECK):
        ek = f"{eps:.2f}"
        print(f"\n=== SPEC4 ONE-STEP TEST (eps={ek}) ===", flush=True)
        for dname, rdir, sign in all_dir_specs:
            r = _eval_one(dname, rdir, sign, eps)
            eps_results[ek][dname] = r
            print(
                f"  [eps={ek} {dname:17s} sgn={'+' if sign>0 else '-'}] "
                f"KL={r['fp32_chat50_kl']:.3e} pred={r['pred_kfac_kl_undamped']:.2e} m/p={r['ratio_measured_over_pred_kfac_kl']:6.2f} "
                f"id48={r['fp32_chat50_id48']:.2f} | dL={r['val_loss_drop']['pooled']:+.5f} "
                f"(t={r['val_loss_drop']['table']:+.5f} w={r['val_loss_drop']['weak6']:+.5f} b={r['val_loss_drop']['broad']:+.5f}) "
                f"eff={r['efficiency_pooled_drop_over_kl']:.3e}",
                flush=True,
            )

    # Free GPU cleanly (< 128 MB residual VRAM) BEFORE finalizing JSON
    del _eval_one, layers_f32, norm_f32, W_f32, orig_q_f32, val_cache, val_ans_t
    c50_mod.release_chat50_fp32_context(ctx)
    del ctx, W_lm, lm_head, _norm, _layers, lm, model, softcap
    gc.collect()
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    resid_mb = round(torch.cuda.memory_allocated(dev) / (1024.0 * 1024.0), 2)
    assert resid_mb < 128.0, f"Residual VRAM {resid_mb} MB >= 128 MB"

    # Re-verify all 9 saved deltas strictly unmodified on disk
    for dname, _, rel_p, sha in DELTA_SPECS:
        assert old_s2.sha256_file(ck_root / rel_p) == sha, f"Delta modified: {dname}"

    # Repro check vs Item S (452c0e0e), <= 1e-6 relative
    repro = check_item_s_repro(eps_results["0.05"], eps_results["0.02"], item_s_rep, tol=REPRO_REL_TOL)
    status = "OK" if repro["passed"] else "REPRO_MISMATCH"

    # Local-regime quadratic scaling check KL(0.05) / KL(0.02)
    local_regime: dict[str, dict[str, Any]] = {}
    for dname, _, _ in all_dir_specs:
        k05 = float(eps_results["0.05"][dname]["fp32_chat50_kl_unrounded"])
        k02 = float(eps_results["0.02"][dname]["fp32_chat50_kl_unrounded"])
        rat = k05 / k02
        local_regime[dname] = {
            "kl_0p05": float(f"{k05:.8e}"),
            "kl_0p02": float(f"{k02:.8e}"),
            "ratio_0p05_over_0p02": round(rat, 4),
            "within_25pct": bool(QUAD_LO <= rat <= QUAD_HI),
            "band": [QUAD_LO, QUAD_HI],
        }

    # Cosine alignments (descent-signed: saved deltas +d vs -RAW, -NAT_1e-4, -NAT_1e-3) + bottom-50% energy share
    m50_g, _ = smod.build_headset_bottom_masks(SPEC4_HEADS, eig_G, eig_A, 0.50, "global")
    m25_g, _ = smod.build_headset_bottom_masks(SPEC4_HEADS, eig_G, eig_A, 0.25, "global")
    neg_grads = {k: {lh: -v[lh] for lh in SPEC4_HEADS} for k, v in grad_dirs.items()}
    delta_geometry: dict[str, dict[str, Any]] = {}
    for dname, _, _, _ in DELTA_SPECS:
        dm = saved_deltas[dname]
        tot_e = sum(float(np.sum(dm[lh] ** 2)) for lh in SPEC4_HEADS)
        e50 = 0.0
        e25 = 0.0
        for lh in SPEC4_HEADS:
            Md2 = (eig_G[lh][1].T @ dm[lh] @ eig_A[lh[0]][1]) ** 2
            e50 += float(Md2[m50_g[lh]].sum())
            e25 += float(Md2[m25_g[lh]].sum())
        delta_geometry[dname] = {
            "cos_vs_neg_RAW_eucl": round(dir_cosine(dm, neg_grads["RAW"]), 6),
            "cos_vs_neg_NAT_1e4_eucl": round(dir_cosine(dm, neg_grads["NAT_1e-4"]), 6),
            "cos_vs_neg_NAT_1e3_eucl": round(dir_cosine(dm, neg_grads["NAT_1e-3"]), 6),
            "bottom_50pct_global_energy_share": round(e50 / tot_e, 6),
            "bottom_25pct_global_energy_share": round(e25 / tot_e, 6),
        }

    # 3-seed group summaries at eps=0.05 and eps=0.02
    group_summaries: dict[str, dict[str, Any]] = {}
    for ek in ("0.05", "0.02"):
        gs_e: dict[str, Any] = {}
        for grp in ("P1_DELTA", "P1_DELTA100", "M2_DELTA"):
            names = [f"{grp}_s{s}" for s in SEEDS_3]
            rs = [eps_results[ek][nm] for nm in names]
            kls = [float(r["fp32_chat50_kl_unrounded"]) for r in rs]
            prs = [float(r["pred_kfac_kl_undamped_unrounded"]) for r in rs]
            mps = [float(r["ratio_measured_over_pred_unrounded"]) for r in rs]
            dls = [float(r["val_loss_drop_pooled_unrounded"]) for r in rs]
            dts = [float(r["val_loss_drop_table_unrounded"]) for r in rs]
            dws = [float(r["val_loss_drop_weak6_unrounded"]) for r in rs]
            dbs = [float(r["val_loss_drop_broad_unrounded"]) for r in rs]
            efs = [float(r["efficiency_pooled_unrounded"]) for r in rs]
            etbls = [float(r["val_loss_drop_table_unrounded"]) / float(r["fp32_chat50_kl_unrounded"]) for r in rs]
            ew6s = [float(r["val_loss_drop_weak6_unrounded"]) / float(r["fp32_chat50_kl_unrounded"]) for r in rs]
            ebrs = [float(r["val_loss_drop_broad_unrounded"]) / float(r["fp32_chat50_kl_unrounded"]) for r in rs]
            gs_e[grp] = {
                "seeds": names,
                "fp32_chat50_kl_mean": float(f"{float(np.mean(kls)):.8e}"),
                "pred_kfac_kl_undamped_mean": float(f"{float(np.mean(prs)):.8e}"),
                "ratio_mp_mean": round(float(np.mean(mps)), 6),
                "ratio_mp_seeds": [round(x, 6) for x in mps],
                "id48_mean": round(float(np.mean([r["fp32_chat50_id48"] for r in rs])), 4),
                "val_loss_drop_pooled_mean": round(float(np.mean(dls)), 6),
                "val_loss_drop_table_mean": round(float(np.mean(dts)), 6),
                "val_loss_drop_weak6_mean": round(float(np.mean(dws)), 6),
                "val_loss_drop_broad_mean": round(float(np.mean(dbs)), 6),
                "efficiency_pooled_mean_of_seeds": float(f"{float(np.mean(efs)):.6e}"),
                "efficiency_pooled_mean_of_seeds_unrounded": float(np.mean(efs)),
                "efficiency_pooled_ratio_of_means": float(f"{float(np.mean(dls)) / float(np.mean(kls)):.6e}"),
                "efficiency_table_mean_of_seeds": float(f"{float(np.mean(etbls)):.6e}"),
                "efficiency_weak6_mean_of_seeds": float(f"{float(np.mean(ew6s)):.6e}"),
                "efficiency_broad_mean_of_seeds": float(f"{float(np.mean(ebrs)):.6e}"),
            }
        group_summaries[ek] = gs_e

    p1_rs = [eps_results["0.05"][f"P1_DELTA_s{s}"] for s in SEEDS_3]
    labels, ref_sc = classify_and_score_s2(
        float(eps_results["0.05"]["NAT_1e-4"]["efficiency_pooled_unrounded"]),
        float(eps_results["0.05"]["NAT_1e-3"]["efficiency_pooled_unrounded"]),
        [float(r["efficiency_pooled_unrounded"]) for r in p1_rs],
        [float(r["val_loss_drop_pooled_unrounded"]) for r in p1_rs],
        [float(r["fp32_chat50_kl_unrounded"]) for r in p1_rs],
        [float(r["ratio_measured_over_pred_unrounded"]) for r in p1_rs],
    )

    labels["valid"] = (status == "OK")
    ref_sc["valid"] = (status == "OK")

    report = {
        "status": status,
        "experiment": "item_s2_trained_delta_one_step_efficiency",
        "authority_ref": "AUTHOR'S NOTE 2026-12-08 13:06 PT Item S2",
        "model_chat": f"google/gemma-4-E2B-it@{REV_E2B_IT}",
        "disclaimer": (
            "Exploratory forward/backward-only 1-step direction audit on untouched model (0 training, "
            "0 paper/ diffs, zero raw text stored, saved checkpoints verified untouched)."
        ),
        "mandatory_caveats_1306pt": MANDATORY_CAVEATS_S2,
        "zero_text_stored": True,
        "code_executed": False,
        "q_row_only": True,
        "allow_tf32": False,
        "training_steps_run": 0,
        "heads": [f"L{l}H{h}" for l, h in SPEC4_HEADS],
        "p1_step100_included": True,
        "seeds": {"grad_sub": 20262850, "val_sub": 20262851, "kfac_mc": 20262641},
        "eps_values": {"primary": EPS_PRIMARY, "check": EPS_CHECK},
        "upstream_hashes": {
            "item_s_script": EXPECTED_ITEM_S_SCRIPT_SHA,
            "item_s_report": EXPECTED_ITEM_S_REPORT_SHA,
            "kfac_p2_bbf05227": EXPECTED_KFAC_P2_SHA,
            "kfac_ext_93e324f1": EXPECTED_KFAC_EXT_SHA,
            "chat50_fp32_report": EXPECTED_CHAT50_FP32_SHA,
            "top3_s101_delta": EXPECTED_TOP3_S101_SHA,
            "broad_9600_mix": EXPECTED_BROAD_MIX_SHA,
        },
        "saved_delta_audits_qrow_only": delta_audits,
        "kfac_rel_diffs_bbf_vs_ext": kfac_rel_diffs,
        "fp32_chat50_parity": {
            "ZERO_CONTROL_kl": 0.0,
            "ZERO_CONTROL_id48": 1.0,
            "S_HEAD_TOP3_s101_kl": t3_kl,
            "S_HEAD_TOP3_s101_abs_diff_vs_89851fa": float(f"{t3_diff:.3e}"),
        },
        "item_s_repro_gate_1e6": repro,
        "data_splits_broad_9600": split_meta,
        "baseline_val_loss_untouched_fp32": {k: round(val_loss_0[k], 6) for k in val_loss_0},
        "labels_1306pt": labels,
        "referee_scorecard_1306pt": ref_sc,
        "group_summaries_3seed": group_summaries,
        "local_regime_check_kl05_over_kl02": local_regime,
        "delta_geometry_vs_step0_grads": delta_geometry,
        "eps_results": eps_results,
        "env": {"python": platform.python_version()},
        "post_unload_vram_mb": resid_mb,
        "elapsed_sec": round(time.time() - t0_all, 2),
        "script_sha256": old_s2.sha256_file(Path(__file__)),
    }
    json.dumps(report, allow_nan=False)
    rep_path.parent.mkdir(parents=True, exist_ok=True)
    old_s2.atomic_write_json(rep_path, report)
    rep_sha = old_s2.sha256_file(rep_path)

    print("\n[MANDATORY CAVEATS 13:06 PT]")
    for cv in MANDATORY_CAVEATS_S2:
        print(f"  {cv}")
    print(
        f"\n[DONE ITEM S2] status={status} | {rep_path.name} ({rep_path.stat().st_size} B, SHA={rep_sha}) "
        f"in {report['elapsed_sec']:.1f}s | repro_max_rel={repro['max_rel_across_all']:.2e} | "
        f"NAT_HEADROOM={labels['NAT_HEADROOM']} (ratio={labels['ratio_better_nat_over_mean_P1_eff']}) | "
        f"P1_mean_mp={group_summaries['0.05']['P1_DELTA']['ratio_mp_mean']:.2f} | "
        f"ref={ref_sc['score_str']} | post_vram={resid_mb:.2f} MB",
        flush=True,
    )
    if status != "OK":
        raise SystemExit(2)


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Item S2: one-step efficiency of trained SPEC4 deltas (13:06 PT).")
    ap.add_argument("--mode", choices=("self_test", "run"), required=True)
    ap.add_argument("--grad-batch-size", type=int, default=16)
    ap.add_argument("--report-path", default="")
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    if args.mode == "self_test":
        mode_self_test()
    else:
        mode_run(args)


if __name__ == "__main__":
    main()
