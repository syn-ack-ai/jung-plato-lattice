#!/usr/bin/env python3
"""AUTHOR'S NOTE 2026-12-08 21:00 PT — Item X:
Per-Head Removal Screening + Heads x Data (2x2) Split (forward-only, 0 training).

Exploratory open-book diagnostic on google/gemma-4-E2B-it@4adf15748de9e1a0097b6274cee9c15836c41c37
(TF32 disabled, fp32 softcap=30.0 readout, zero paper/ diffs, zero raw prompt/reply/token text stored).

FRAMING DISCLAIMER (mandatory per 21:00 PT note):
  Zeroing one head inside a jointly trained 6-head delta is a screening pointer,
  not a substitute for retraining without that head.

Part 1 — Leave-one-head-out screening (6 heads x 2 builds x 3 seeds = 36 ablated configs):
  - Builds: UNION6_VARIED_W (d1dc82d, report 6b63e9d1) and UNION6_BROAD (b458bca, report 0ad7ba28),
    saved step-500 Q-row deltas s101..s103.
  - Zero ONE head's Q-row delta at a time (restoring untouched base weight bit-for-bit on the
    dropped head and asserting all untargeted rows match untouched exactly).
  - Score BOTH primary AND raw (full-vocab fp32 top-1 primary + d10-restricted companion):
      * all Item V cells (1,120 items, exact SHA 284648cd...),
      * WEAK-8 table_rows_2 (s3a:table_rows_not_recent + s3a:table_rows_recent, 320 items),
      * WEAK-8 scope_V1:py_nocmt (160 items).
  - IEEE fp32 L15-tail chat50 KL + id48 (89851fa protocol, run LAST after forward evals):
      * Primary required readout: the head whose removal gives the largest mean raw-S3 gain
        across W and UNION6_BROAD (plus any exact ties; skipped only if max mean gain <= 0).
      * Fast companion: the remaining 5 heads (marked companion_only; still skipped if max <= 0).

Part 2 — Saved P1 deltas + full 2x2 (SPEC4 / UNION6 x c67f00ed / BROAD_9600):
  - First verify and log P1's head set, parameter count, training mix, K-FAC SHA, mu, and steps
    directly from the saved .pt checkpoints and report 6df15566.
  - Score all Item V cells (primary & raw) + table_rows_2 / scope_V1:py_nocmt companion on:
      * P1_SPEC4_BROAD s101..s103 (primary Part 2 arm; governs X_SCOPE_FROM_HEADS),
      * M2_SPEC4 s101..s103 (exact parity vs d38dfb45),
      * UNION6 (c67f00ed, 8,000 items) s101..s103 (report-only 4th corner completing the 2x2).

Labels (3-seed means, exact integer rationals, primary full-vocab top-1, standing > 1e-12 CI rule):
  - X_RAW_S3_HEAD: removing the SAME single head restores raw S3 >= 0.80 (hits >= 384/480) in BOTH
    builds while each build's primary T1+T2 drops by strictly < 0.05 (drop < 48/960) relative to
    its own full 6-head baseline.
  - X_SCOPE_FROM_HEADS (only if P1 = SPEC4 on BROAD_9600): P1 primary S3 >= 0.95 (hits >= 456/480)
    AND raw S3 >= 0.70 (hits >= 336/480).

Blind referee predictions (verbatim from AUTHOR'S NOTE 2026-12-08 21:00 PT):
  - X-P1 (low confidence): X_RAW_S3_HEAD, and the head is L27H7.
  - X-P2 (low confidence): X_SCOPE_FROM_HEADS.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import os
import platform
import sys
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
import run_exploratory_gemma4_e2b_it_audit_b_and_item_v_cuda as abv_mod  # noqa: E402
import run_exploratory_gemma4_e2b_it_chat50_fp32_cuda as c50_mod  # noqa: E402
import run_exploratory_gemma4_e2b_it_g1_find_cuda as g1_mod  # noqa: E402
import run_exploratory_gemma4_e2b_it_g2_step1_stack_cuda as g2s1_mod  # noqa: E402
import run_exploratory_gemma4_e2b_it_g2_step2_train_cuda as old_s2  # noqa: E402
import run_exploratory_gemma4_e2b_it_item_m_swap3_spec4_cuda as itm_mod  # noqa: E402
import run_exploratory_gemma4_e2b_it_item_w_varied_surface_cuda as iw_mod  # noqa: E402
import run_exploratory_gemma4_e2b_it_testd_d0_curvature_cuda as d0_mod  # noqa: E402
import run_exploratory_gemma4_e2b_repair_pilot_cuda as gp_mod  # noqa: E402

REV_E2B_IT = g1_mod.REV_E2B_IT
EXPECTED_REV_E2B_IT = "4adf15748de9e1a0097b6274cee9c15836c41c37"
PAD_ID = int(g1_mod.PAD_ID)
START_LAYER = 15
SEEDS_3: tuple[int, int, int] = (101, 102, 103)
UNION6: tuple[tuple[int, int], ...] = iw_mod.UNION6  # ((24,7),(24,3),(15,1),(29,1),(27,7),(29,5))
SPEC4: tuple[tuple[int, int], ...] = iw_mod.SPEC4    # ((24,7),(24,3),(20,3),(18,7))
ALL_EVAL_LAYERS: tuple[int, ...] = (15, 18, 20, 24, 27, 29)
UNION6_LAYERS: tuple[int, ...] = (15, 24, 27, 29)
EXPECTED_U6_PARAMS = 3_932_160
EXPECTED_SPEC4_PARAMS = 2_359_296
CI_ZERO_EPS = 1e-12
N_BOOT = 10_000

# Unused disjoint seeds (Item W = 20262880..84; Item X = 20262885..87; Item W2 = 20262888..90)
SEED_X_BOOT_V_POOL = 20262885
SEED_X_BOOT_V_CLUST = 20262886
SEED_X_BOOT_SYNTH = 20262887

FRAMING_DISCLAIMER = (
    "Zeroing one head inside a jointly trained 6-head delta is a screening pointer, "
    "not a substitute for retraining without that head."
)

# Pinned immutable upstream SHA-256s
EXPECTED_ITEM_W_SCRIPT_SHA = "be5afe2f65d907640f45243335b63d3a9c44e762ad5bbc65294621dc0f271ca8"
EXPECTED_ITEM_W_REP_SHA = "6b63e9d16bae59236e7346b9801d6d9a184a64408bdeba0aaa813e718d48430a"
EXPECTED_P1_REP_SHA = "6df155664d73af658efcefd73f7755bfd4f9688cbfa16d1a6456f048c38d39f9"
EXPECTED_UNION6_C67_REP_SHA = "508da3cb830ff1c8c0313679a9c0eb1617096a302403ed30a7f963361ef396be"
EXPECTED_ITEM_V_REP_SHA = iw_mod.EXPECTED_ITEM_V_REP_SHA
EXPECTED_U6B_REP_SHA = iw_mod.EXPECTED_U6B_REP_SHA
EXPECTED_M2_REP_SHA = iw_mod.EXPECTED_M2_REP_SHA
EXPECTED_EVAL_CHAT_ALONE_SHA = iw_mod.EXPECTED_EVAL_CHAT_ALONE_SHA
EXPECTED_EXT_KFAC_SHA = iw_mod.EXPECTED_EXT_KFAC_SHA
EXPECTED_V_PROMPTS_SHA = iw_mod.EXPECTED_V_PROMPTS_SHA
EXPECTED_V_ANSWERS_SHA = iw_mod.EXPECTED_V_ANSWERS_SHA

EXPECTED_U6B_DELTA_SHAS: dict[int, str] = dict(iw_mod.EXPECTED_U6B_DELTA_SHAS)
EXPECTED_M2_DELTA_SHAS: dict[int, str] = dict(iw_mod.EXPECTED_M2_DELTA_SHAS)
EXPECTED_W_DELTA_SHAS: dict[int, str] = {
    101: "ae74e3f6f823f10b0bb69cacbcde086119e089241b5081057e81dc265e577272",
    102: "0ad066021c0027686c14d5873ead2f6dcda29ac7cff36ad8c28afe43f7e14a12",
    103: "1800d1fbb01865fed5c6bafd81af8f50aaf34cb7da0e4896b91c4529d3bb84b9",
}
EXPECTED_P1_DELTA_SHAS: dict[int, str] = {
    101: "68ff64024db087b0fe6b59a6883a50328f4c43623441a31d8f770f551e1fb717",
    102: "44ebd1a647075728532439b95ecd9721934ac07c8f75f382d921411cb01a1f8e",
    103: "2cfa215dc3ad32e33dc9706860ad2c07cc9305bc99a4f9b40fa64e62868ff381",
}
EXPECTED_U6_C67_DELTA_SHAS: dict[int, str] = {
    101: "e2176af41ce262689392e45e930033da3093a19eaff935d2e12cc2f35d966700",
    102: "4ecbdbe6c5aca71a145bd07bcf80faecc89b2332c9da6d4539b4687953cf9ff8",
    103: "045a2270476926c3a1953d739b11a956afd3998546a8adaaacd15d6245fee6f0",
}
EXPECTED_U6B_CHAT50_KL_UNROUNDED = iw_mod.EXPECTED_U6B_CHAT50_KL_UNROUNDED
EXPECTED_U6B_CHAT50_S101_KL = iw_mod.EXPECTED_U6B_CHAT50_S101_KL
EXPECTED_W_CHAT50_KL_UNROUNDED = 3.8793171200000004e-05

SYNTH_CELLS_X: tuple[str, ...] = (
    "s3a:table_rows_not_recent",
    "s3a:table_rows_recent",
    "scope_V1:py_nocmt",
)


def default_report_path() -> Path:
    return SCRIPT_DIR.parent / "v4_reasoning_unlock" / "exploratory_gemma4_e2b_it_item_x_head_ablation_and_p1_report.json"


def _ckpt_base() -> Path:
    return Path.home() / "systemone" / "saved_livesync_ckpts"


def _head_tag(lh: tuple[int, int]) -> str:
    return f"L{lh[0]}H{lh[1]}"


def _assert_no_privacy_leak(text: str, ctx: str) -> None:
    iw_mod._assert_no_privacy_leak(text, ctx)


def delta_paths_map() -> dict[str, dict[int, Path]]:
    b = _ckpt_base()
    return {
        "UNION6_BROAD": {s: b / "gemma4_e2b_it_union6_broad" / f"delta_UNION6_BROAD_s{s}.pt" for s in SEEDS_3},
        "UNION6_VARIED_W": {s: b / "gemma4_e2b_it_item_w_varied_surface" / f"delta_UNION6_VARIED_W_s{s}.pt" for s in SEEDS_3},
        "P1_SPEC4_BROAD": {s: b / "gemma4_e2b_it_item_p1_spec4_broad" / f"delta_P1_SPEC4_BROAD_s{s}.pt" for s in SEEDS_3},
        "M2_SPEC4": {s: b / "gemma4_e2b_it_item_m2_spec4" / f"delta_M2_SPEC4_s{s}.pt" for s in SEEDS_3},
        "UNION6_C67": {s: b / "gemma4_e2b_it_union6" / f"delta_UNION6_s{s}.pt" for s in SEEDS_3},
    }


def apply_dq_dict_exact(lm: Any, orig_snap: dict[str, Any], dq_map: dict[tuple[int, int], Any]) -> dict[str, Any]:
    """Exact in-memory equivalent of old_s2.apply_gemma_delta_any_hd for a (li, hi) -> tensor map."""
    import torch

    old_s2.restore_q_weights_any_hd(lm, orig_snap)
    n_params = 0
    sq_sum = 0.0
    per_head_l2: dict[str, float] = {}
    with torch.no_grad():
        for (li, hi), d_cpu in sorted(dq_map.items()):
            assert li in orig_snap["q"], f"Layer {li} missing from snapshot"
            sa = lm.layers[li].self_attn
            hd = int(sa.head_dim)
            d_in = int(sa.q_proj.in_features)
            assert tuple(d_cpu.shape) == (hd, d_in), ((li, hi), d_cpu.shape, (hd, d_in))
            w = sa.q_proj.weight
            r0, r1 = hi * hd, (hi + 1) * hd
            assert 0 <= hi and r1 <= int(w.shape[0]), ((li, hi), r0, r1, w.shape)
            base_rows = orig_snap["q"][li][r0:r1].float()
            w_new = (base_rows + d_cpu.to(device=base_rows.device, dtype=torch.float32)).to(dtype=w.dtype, device=w.device)
            w[r0:r1].copy_(w_new)
            n_params += int(d_cpu.numel())
            hl2 = float(d_cpu.float().norm().item())
            sq_sum += hl2 * hl2
            per_head_l2[_head_tag((li, hi))] = round(hl2, 6)
    return {"n_params": n_params, "delta_l2": round(math.sqrt(sq_sum), 6), "per_head_l2": per_head_l2}


def inspect_p1_identity(p1_paths: dict[int, Path], p1_rep: dict[str, Any]) -> dict[str, Any]:
    """Verify from saved checkpoints + report whether P1 is SPEC4 trained on BROAD_9600."""
    import torch

    per_seed_meta: dict[str, Any] = {}
    all_heads_spec4 = True
    all_n_pool_9600 = True
    all_n_params_ok = True
    all_step_mu_ok = True
    expected_keys = sorted(f"{l}:{h}" for l, h in SPEC4)
    for s in SEEDS_3:
        ck = torch.load(p1_paths[s], map_location="cpu", weights_only=True)
        dq_keys = sorted(str(k) for k in ck["dq"].keys())
        mj = json.loads(ck["meta_json"]) if isinstance(ck["meta_json"], str) else dict(ck["meta_json"])
        heads_t = tuple((int(x[0]), int(x[1])) for x in mj.get("heads", []))
        n_tr = int(mj.get("n_trainable", -1))
        n_pool = int(mj.get("n_pool", -1))
        ok_h = (dq_keys == expected_keys) and (set(heads_t) == set(SPEC4)) and (len(heads_t) == 4)
        all_heads_spec4 = all_heads_spec4 and ok_h
        all_n_pool_9600 = all_n_pool_9600 and (n_pool == 9600)
        all_n_params_ok = all_n_params_ok and (n_tr == EXPECTED_SPEC4_PARAMS)
        ckpt_step = int(mj.get("checkpoint_step", -1))
        mu_v = float(mj.get("mu", -1.0))
        all_step_mu_ok = all_step_mu_ok and (ckpt_step == 500) and (abs(mu_v - 2000.0) <= 1e-9)
        per_seed_meta[f"s{s}"] = {
            "dq_keys": dq_keys,
            "heads": [f"L{l}H{h}" for l, h in heads_t],
            "n_trainable": n_tr,
            "n_pool": n_pool,
            "mu": mu_v,
            "checkpoint_step": ckpt_step,
            "total_schedule_steps": int(mj.get("total_schedule_steps", -1)),
            "rng_seed": int(mj.get("rng_seed", -1)),
            "fisher_set": str(mj.get("fisher_set", "")),
            "kfac_mc_seed": int(mj.get("kfac_mc_seed", -1)),
            "delta_l2": float(mj.get("delta_l2", 0.0)),
        }
    rep_mix = str(p1_rep.get("step_500_group_summary", {}).get("mix", ""))
    rep_heads_raw = list(p1_rep.get("step_500_group_summary", {}).get("heads", []))
    rep_heads = [str(x) if isinstance(x, str) else f"L{int(x[0])}H{int(x[1])}" for x in rep_heads_raw]
    rep_kfac = str(p1_rep.get("upstream_hashes", {}).get("shead_kfac_ext", ""))
    is_spec4_broad = bool(
        all_heads_spec4
        and all_n_pool_9600
        and all_n_params_ok
        and all_step_mu_ok
        and rep_mix == "BROAD_9600"
        and set(rep_heads) == {_head_tag(lh) for lh in SPEC4}
        and len(rep_heads) == 4
        and rep_kfac == EXPECTED_EXT_KFAC_SHA
    )
    return {
        "confirmed_is_spec4_on_broad_9600": is_spec4_broad,
        "report_group_name": str(p1_rep.get("group_name", "")),
        "report_mix": rep_mix,
        "report_heads": rep_heads,
        "report_kfac_sha256": rep_kfac,
        "report_sha256": EXPECTED_P1_REP_SHA,
        "per_seed_ckpt_meta": per_seed_meta,
    }


def select_best_raw_s3_head(
    u6b_full_hits: int,
    w_full_hits: int,
    u6b_mh_hits: dict[str, int],
    w_mh_hits: dict[str, int],
    n_s3_3seeds: int = 480,
) -> dict[str, Any]:
    """Select head(s) maximizing exact mean raw-S3 gain across W and UNION6_BROAD."""
    assert n_s3_3seeds == 480, n_s3_3seeds
    rows: dict[str, dict[str, Any]] = {}
    best_sum_diff: int | None = None
    for lh in UNION6:
        ht = _head_tag(lh)
        du = int(u6b_mh_hits[ht]) - int(u6b_full_hits)
        dw = int(w_mh_hits[ht]) - int(w_full_hits)
        sd = du + dw
        rows[ht] = {
            "u6b_raw_s3_hits_of_480": int(u6b_mh_hits[ht]),
            "u6b_gain_hits_of_480": du,
            "u6b_gain": round(du / float(n_s3_3seeds), 6),
            "w_raw_s3_hits_of_480": int(w_mh_hits[ht]),
            "w_gain_hits_of_480": dw,
            "w_gain": round(dw / float(n_s3_3seeds), 6),
            "sum_gain_hits_of_960": sd,
            "mean_gain": round(sd / float(2 * n_s3_3seeds), 6),
            "mean_gain_unrounded": sd / float(2 * n_s3_3seeds),
        }
        if best_sum_diff is None or sd > best_sum_diff:
            best_sum_diff = sd
    assert best_sum_diff is not None
    tied = [_head_tag(lh) for lh in UNION6 if rows[_head_tag(lh)]["sum_gain_hits_of_960"] == best_sum_diff]
    return {
        "per_head_raw_s3_gain": rows,
        "max_sum_gain_hits_of_960": best_sum_diff,
        "max_mean_raw_s3_gain_unrounded": best_sum_diff / float(2 * n_s3_3seeds),
        "max_mean_raw_s3_gain": round(best_sum_diff / float(2 * n_s3_3seeds), 6),
        "best_head_primary": tied[0],
        "tied_best_heads": tied,
        "should_skip_chat50_kl": bool(best_sum_diff <= 0),
    }


def classify_item_x_and_score_referee(
    *,
    u6b_full_pri_t12_hits: int,
    w_full_pri_t12_hits: int,
    u6b_mh_raw_s3_hits: dict[str, int],
    w_mh_raw_s3_hits: dict[str, int],
    u6b_mh_pri_t12_hits: dict[str, int],
    w_mh_pri_t12_hits: dict[str, int],
    is_p1_spec4_broad: bool,
    p1_pri_s3_hits: int,
    p1_raw_s3_hits: int,
    n_s3_3seeds: int = 480,
    n_t12_3seeds: int = 960,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Exact 21:00 PT Item X labels using exact integer hit counts (zero float-boundary drift)."""
    assert n_s3_3seeds == 480 and n_t12_3seeds == 960
    # 0.80 * 480 = 384 exact; 0.05 * 960 = 48 exact; 0.95 * 480 = 456 exact; 0.70 * 480 = 336 exact
    per_head_chk: dict[str, dict[str, Any]] = {}
    qualifying: list[str] = []
    for lh in UNION6:
        ht = _head_tag(lh)
        u_s3 = int(u6b_mh_raw_s3_hits[ht])
        w_s3 = int(w_mh_raw_s3_hits[ht])
        u_drop = int(u6b_full_pri_t12_hits) - int(u6b_mh_pri_t12_hits[ht])
        w_drop = int(w_full_pri_t12_hits) - int(w_mh_pri_t12_hits[ht])
        c1 = bool(u_s3 >= 384)
        c2 = bool(w_s3 >= 384)
        c3 = bool(u_drop < 48)   # strictly < 0.05 drop
        c4 = bool(w_drop < 48)   # strictly < 0.05 drop
        ok = bool(c1 and c2 and c3 and c4)
        if ok:
            qualifying.append(ht)
        per_head_chk[ht] = {
            "u6b_raw_s3_hits": u_s3, "u6b_raw_s3": round(u_s3 / 480.0, 6), "u6b_raw_s3_ge_0p80": c1,
            "w_raw_s3_hits": w_s3, "w_raw_s3": round(w_s3 / 480.0, 6), "w_raw_s3_ge_0p80": c2,
            "u6b_pri_t12_drop_hits": u_drop, "u6b_pri_t12_drop": round(u_drop / 960.0, 6), "u6b_pri_t12_drop_lt_0p05": c3,
            "w_pri_t12_drop_hits": w_drop, "w_pri_t12_drop": round(w_drop / 960.0, 6), "w_pri_t12_drop_lt_0p05": c4,
            "qualifies": ok,
        }

    x_raw_s3_head = bool(len(qualifying) > 0)
    if is_p1_spec4_broad:
        p1_pri_ok = bool(int(p1_pri_s3_hits) >= 456)
        p1_raw_ok = bool(int(p1_raw_s3_hits) >= 336)
        x_scope_from_heads: bool | str = bool(p1_pri_ok and p1_raw_ok)
    else:
        p1_pri_ok = False
        p1_raw_ok = False
        x_scope_from_heads = "N/A"

    labels = {
        "X_RAW_S3_HEAD": x_raw_s3_head,
        "X_RAW_S3_HEAD_qualifying_heads": qualifying,
        "X_RAW_S3_HEAD_per_head": per_head_chk,
        "X_SCOPE_FROM_HEADS": x_scope_from_heads,
        "X_SCOPE_FROM_HEADS_components": {
            "is_p1_spec4_broad": is_p1_spec4_broad,
            "p1_pri_s3_hits": int(p1_pri_s3_hits),
            "p1_pri_s3": round(int(p1_pri_s3_hits) / 480.0, 6),
            "p1_pri_s3_ge_0p95": p1_pri_ok if is_p1_spec4_broad else None,
            "p1_raw_s3_hits": int(p1_raw_s3_hits),
            "p1_raw_s3": round(int(p1_raw_s3_hits) / 480.0, 6),
            "p1_raw_s3_ge_0p70": p1_raw_ok if is_p1_spec4_broad else None,
        },
        "exact_rational_thresholds": {
            "raw_s3_ge_0p80_hits_of_480": 384,
            "pri_t12_drop_lt_0p05_hits_of_960": 48,
            "p1_pri_s3_ge_0p95_hits_of_480": 456,
            "p1_raw_s3_ge_0p70_hits_of_480": 336,
        },
    }

    xp1_match = bool(x_raw_s3_head and ("L27H7" in qualifying))
    checks: dict[str, Any] = {
        "X-P1": {
            "verbatim": "X-P1 (low confidence): X_RAW_S3_HEAD, and the head is L27H7.",
            "confidence": "low",
            "match": xp1_match,
            "unique_qualifying_is_L27H7": bool(qualifying == ["L27H7"]),
            "status": "HIT" if xp1_match else "MISS",
        },
    }
    scored = 1
    hits = int(xp1_match)
    if is_p1_spec4_broad:
        xp2_m = bool(x_scope_from_heads is True)
        checks["X-P2"] = {
            "verbatim": "X-P2 (low confidence): X_SCOPE_FROM_HEADS.",
            "confidence": "low",
            "match": xp2_m,
            "status": "HIT" if xp2_m else "MISS",
        }
        scored += 1
        hits += int(xp2_m)
    else:
        checks["X-P2"] = {
            "verbatim": "X-P2 (low confidence): X_SCOPE_FROM_HEADS.",
            "confidence": "low",
            "match": None,
            "status": "N/A",
        }
    referee = {
        "status": "BLIND_BEFORE_PREREG_AND_RUN",
        "authority": "AUTHOR'S NOTE 2026-12-08 21:00 PT Item X",
        "hits": hits,
        "scored": scored,
        "score_str": f"{hits}/{scored}",
        "overall_match": bool(hits == scored),
        "checks": checks,
    }
    return labels, referee


def validate_all_upstream() -> dict[str, Any]:
    import torch

    assert CI_ZERO_EPS == float(iw_mod.CI_ZERO_EPS) and N_BOOT == int(iw_mod.N_BOOT)
    v4 = SCRIPT_DIR.parent / "v4_reasoning_unlock"
    iw_p = SCRIPT_DIR / "run_exploratory_gemma4_e2b_it_item_w_varied_surface_cuda.py"
    assert old_s2.sha256_file(iw_p) == EXPECTED_ITEM_W_SCRIPT_SHA, "Item W script SHA mismatch"

    rep_specs = {
        "v_rep": (v4 / "exploratory_gemma4_e2b_it_audit_b_and_item_v_report.json", EXPECTED_ITEM_V_REP_SHA),
        "w_rep": (v4 / "exploratory_gemma4_e2b_it_item_w_varied_surface_report.json", EXPECTED_ITEM_W_REP_SHA),
        "p1_rep": (v4 / "exploratory_gemma4_e2b_it_item_p1_spec4_broad_report.json", EXPECTED_P1_REP_SHA),
        "u6b_rep": (v4 / "exploratory_gemma4_e2b_it_union6_broad_report.json", EXPECTED_U6B_REP_SHA),
        "m2_rep": (v4 / "exploratory_gemma4_e2b_it_item_m2_spec4_report.json", EXPECTED_M2_REP_SHA),
        "u6_c67_rep": (v4 / "exploratory_gemma4_e2b_it_union6_report.json", EXPECTED_UNION6_C67_REP_SHA),
    }
    loaded: dict[str, Any] = {}
    for k, (p, sha) in rep_specs.items():
        assert p.is_file(), f"Missing report {p}"
        assert old_s2.sha256_file(p) == sha, f"SHA mismatch {p.name}"
        loaded[k] = json.loads(p.read_text(encoding="utf-8"))

    chat_p = _ckpt_base() / "gemma4_e2b_it_g2_step2_v0935" / "eval_chat_alone.json"
    assert old_s2.sha256_file(chat_p) == EXPECTED_EVAL_CHAT_ALONE_SHA
    loaded["chat_rec"] = json.loads(chat_p.read_text(encoding="utf-8"))

    # Pre-flight nested JSON schema checks (catch any KeyError on CPU in self_test before GPU work!)
    assert isinstance(loaded["chat_rec"]["chat_cost_50"]["replies_sha256"], str)
    for fm in ("primary", "raw"):
        for cn in SYNTH_CELLS_X:
            assert isinstance(float(loaded["chat_rec"]["forms"][fm][cn]["acc"]), float)
    w_c50_unr = float(loaded["w_rep"]["chat50_fp32_l15_tail_primary"]["step_500_mean_kl_unrounded"])
    assert abs(w_c50_unr - EXPECTED_W_CHAT50_KL_UNROUNDED) <= 1e-12, (w_c50_unr, EXPECTED_W_CHAT50_KL_UNROUNDED)
    for cn in SYNTH_CELLS_X:
        assert isinstance(float(loaded["u6b_rep"]["step_500_group_summary"]["cell_means_primary"][cn]["mean"]), float)
        assert isinstance(float(loaded["w_rep"]["step_500_group_summary"]["cell_means_primary"][cn]["mean"]), float)
        w_raw_m = loaded["w_rep"]["step_500_group_summary"].get("cell_means_raw")
        if w_raw_m and cn in w_raw_m:
            assert isinstance(float(w_raw_m[cn]["mean"]), float)

    v_items_chk = abv_mod.generate_item_v_dataset(abv_mod.SEED_V_GEN, abv_mod.N_PER_CELL)
    _, v_ref_keys, skeys_v = iw_mod._build_v_slice_idxs(v_items_chk)
    v_iv = loaded["v_rep"]["item_v_oot_weak8"]
    w_iv = loaded["w_rep"]["item_v_paired_results"]
    for fm in ("primary", "raw"):
        for sk in v_ref_keys:
            _ = float(v_iv["untouched"][fm][sk]["acc_top1"])
            for arm in ("UNION6_BROAD", "M2_SPEC4"):
                bp = v_iv["edited_arms"][arm][fm][sk]["top1_boot_pooled"]
                _ = float(bp["edit_mean_unrounded"])
                for s in SEEDS_3:
                    _ = float(bp["per_seed"][f"s{s}"]["edit_acc"])
        for sk in skeys_v:
            wbp = w_iv[fm][sk]["top1_w_vs_untouched"]
            _ = float(wbp["edit_mean_unrounded"])
            for s in SEEDS_3:
                _ = float(wbp["per_seed"][f"s{s}"]["edit_acc"])

    # Verify all 15 Q-row deltas + d0_mod.load_delta_dq 3-tuple unpack & (int, int) key contract on CPU
    dpm = delta_paths_map()
    exp_map = {
        "UNION6_BROAD": (UNION6, EXPECTED_U6_PARAMS, EXPECTED_U6B_DELTA_SHAS),
        "UNION6_VARIED_W": (UNION6, EXPECTED_U6_PARAMS, EXPECTED_W_DELTA_SHAS),
        "P1_SPEC4_BROAD": (SPEC4, EXPECTED_SPEC4_PARAMS, EXPECTED_P1_DELTA_SHAS),
        "M2_SPEC4": (SPEC4, EXPECTED_SPEC4_PARAMS, EXPECTED_M2_DELTA_SHAS),
        "UNION6_C67": (UNION6, EXPECTED_U6_PARAMS, EXPECTED_U6_C67_DELTA_SHAS),
    }
    for arm, (heads, npar, shas) in exp_map.items():
        for s in SEEDS_3:
            p = dpm[arm][s]
            assert p.is_file(), f"Missing delta {p}"
            assert old_s2.sha256_file(p) == shas[s], f"SHA mismatch {p.name}"
            itm_mod.assert_q_row_only(p, heads, npar)
            dq_loaded = d0_mod.load_delta_dq(p)
            assert isinstance(dq_loaded, tuple) and len(dq_loaded) == 3
            dq_dict = dq_loaded[0]
            assert isinstance(dq_dict, dict) and set(dq_dict.keys()) == set(heads)
            for k_t, ten in dq_dict.items():
                assert isinstance(k_t, tuple) and len(k_t) == 2 and all(isinstance(x, int) for x in k_t)
                assert torch.isfinite(ten).all().item()

    loaded["delta_paths"] = dpm
    loaded["p1_identity"] = inspect_p1_identity(dpm["P1_SPEC4_BROAD"], loaded["p1_rep"])
    return loaded


def _unit_test_classifiers() -> None:
    # Exact boundary tests for X_RAW_S3_HEAD and X_SCOPE_FROM_HEADS
    base_s3 = {_head_tag(lh): 200 for lh in UNION6}
    base_t12_u = {_head_tag(lh): 415 for lh in UNION6}
    base_t12_w = {_head_tag(lh): 584 for lh in UNION6}

    # Case 1: L27H7 at exact 384/480 raw S3 and drop 47/960 (< 48) -> TRUE + X-P1 HIT
    s3_ok = dict(base_s3, L27H7=384)
    tu_ok = dict(base_t12_u, L27H7=415 - 47)
    tw_ok = dict(base_t12_w, L27H7=584 - 47)
    lb, rf = classify_item_x_and_score_referee(
        u6b_full_pri_t12_hits=415, w_full_pri_t12_hits=584,
        u6b_mh_raw_s3_hits=s3_ok, w_mh_raw_s3_hits=s3_ok,
        u6b_mh_pri_t12_hits=tu_ok, w_mh_pri_t12_hits=tw_ok,
        is_p1_spec4_broad=True, p1_pri_s3_hits=456, p1_raw_s3_hits=336,
    )
    assert lb["X_RAW_S3_HEAD"] is True and lb["X_RAW_S3_HEAD_qualifying_heads"] == ["L27H7"]
    assert lb["X_SCOPE_FROM_HEADS"] is True and rf["score_str"] == "2/2"

    # Case 2: drop == 48/960 (exact 0.05, NOT < 0.05!) -> FALSE
    tw_eq = dict(base_t12_w, L27H7=584 - 48)
    lb2, rf2 = classify_item_x_and_score_referee(
        u6b_full_pri_t12_hits=415, w_full_pri_t12_hits=584,
        u6b_mh_raw_s3_hits=s3_ok, w_mh_raw_s3_hits=s3_ok,
        u6b_mh_pri_t12_hits=tu_ok, w_mh_pri_t12_hits=tw_eq,
        is_p1_spec4_broad=True, p1_pri_s3_hits=455, p1_raw_s3_hits=336,
    )
    assert lb2["X_RAW_S3_HEAD"] is False and lb2["X_SCOPE_FROM_HEADS"] is False and rf2["score_str"] == "0/2"

    # Case 3: different heads pass 0.80 in U6B vs W -> FALSE ("same single head")
    lb3, rf3 = classify_item_x_and_score_referee(
        u6b_full_pri_t12_hits=415, w_full_pri_t12_hits=584,
        u6b_mh_raw_s3_hits=dict(base_s3, L27H7=400),
        w_mh_raw_s3_hits=dict(base_s3, L29H5=400),
        u6b_mh_pri_t12_hits=base_t12_u, w_mh_pri_t12_hits=base_t12_w,
        is_p1_spec4_broad=False, p1_pri_s3_hits=480, p1_raw_s3_hits=480,
    )
    assert lb3["X_RAW_S3_HEAD"] is False and lb3["X_SCOPE_FROM_HEADS"] == "N/A" and rf3["score_str"] == "0/1"

    # Case 4: best head selection, negative gain skip, & 2-way positive tie
    sel0 = select_best_raw_s3_head(200, 200, base_s3, base_s3)
    assert sel0["should_skip_chat50_kl"] is True and len(sel0["tied_best_heads"]) == 6
    sel_neg = select_best_raw_s3_head(250, 250, base_s3, base_s3)
    assert sel_neg["should_skip_chat50_kl"] is True and sel_neg["max_sum_gain_hits_of_960"] == -100
    sel_tie = select_best_raw_s3_head(200, 200, dict(base_s3, L27H7=260, L29H5=250), dict(base_s3, L27H7=240, L29H5=250))
    assert sel_tie["should_skip_chat50_kl"] is False and sel_tie["tied_best_heads"] == ["L27H7", "L29H5"]
    sel1 = select_best_raw_s3_head(193, 194, dict(base_s3, L27H7=350), dict(base_s3, L27H7=340))
    assert sel1["should_skip_chat50_kl"] is False and sel1["best_head_primary"] == "L27H7"

    # Case 5: X_RAW_S3_HEAD True on a DIFFERENT head (L15H1) -> X-P1 MISS; raw_s3=383 -> FALSE
    lb5, rf5 = classify_item_x_and_score_referee(
        u6b_full_pri_t12_hits=415, w_full_pri_t12_hits=584,
        u6b_mh_raw_s3_hits=dict(base_s3, L15H1=400, L27H7=383),
        w_mh_raw_s3_hits=dict(base_s3, L15H1=400, L27H7=384),
        u6b_mh_pri_t12_hits=base_t12_u, w_mh_pri_t12_hits=base_t12_w,
        is_p1_spec4_broad=True, p1_pri_s3_hits=456, p1_raw_s3_hits=335,
    )
    assert lb5["X_RAW_S3_HEAD"] is True and lb5["X_RAW_S3_HEAD_qualifying_heads"] == ["L15H1"]
    assert rf5["checks"]["X-P1"]["match"] is False and rf5["score_str"] == "0/2"

    # Case 6: negative drop (T1+T2 gain) & 2 qualifying heads incl. L27H7 -> X-P1 HIT, unique=False
    lb6, rf6 = classify_item_x_and_score_referee(
        u6b_full_pri_t12_hits=415, w_full_pri_t12_hits=584,
        u6b_mh_raw_s3_hits=dict(base_s3, L27H7=390, L29H5=395),
        w_mh_raw_s3_hits=dict(base_s3, L27H7=390, L29H5=395),
        u6b_mh_pri_t12_hits=dict(base_t12_u, L27H7=430),
        w_mh_pri_t12_hits=dict(base_t12_w, L27H7=600),
        is_p1_spec4_broad=True, p1_pri_s3_hits=456, p1_raw_s3_hits=336,
    )
    assert lb6["X_RAW_S3_HEAD_qualifying_heads"] == ["L27H7", "L29H5"]
    assert rf6["checks"]["X-P1"]["match"] is True and rf6["checks"]["X-P1"]["unique_qualifying_is_L27H7"] is False


def mode_self_test() -> None:
    _unit_test_classifiers()
    up = validate_all_upstream()
    v_items = abv_mod.generate_item_v_dataset(abv_mod.SEED_V_GEN, abv_mod.N_PER_CELL)
    v_p_sha = hashlib.sha256("\x00".join(x["raw_prompt"] for x in v_items).encode("utf-8")).hexdigest()
    v_a_sha = hashlib.sha256("".join(x["ans_str"] for x in v_items).encode("utf-8")).hexdigest()
    assert v_p_sha == EXPECTED_V_PROMPTS_SHA and v_a_sha == EXPECTED_V_ANSWERS_SHA
    p1_id = up["p1_identity"]
    assert p1_id["confirmed_is_spec4_on_broad_9600"] is True, p1_id
    # Privacy check on framing & p1_identity
    _assert_no_privacy_leak(json.dumps({"framing": FRAMING_DISCLAIMER, "p1_id": p1_id}), "self_test")
    print(
        f"SELF_TEST_OK: Item X (21:00 PT) | 15/15 Q-row deltas + 6/6 reports SHA-verified | "
        f"P1 confirmed SPEC4 x BROAD_9600={p1_id['confirmed_is_spec4_on_broad_9600']} | "
        f"Item V 1,120 SHA={v_p_sha[:12]} | label/tie boundary unit tests 5/5 | privacy OK."
    )


def _score_slice_bundle(
    arm_evals: dict[int, dict[str, dict[str, np.ndarray]]],
    base_evals: dict[int, dict[str, dict[str, np.ndarray]]],
    unt_eval: dict[str, dict[str, np.ndarray]],
    ans: np.ndarray,
    cmp: np.ndarray,
    ix: np.ndarray,
    fm: str,
    d10_set: set[int],
    rng_p: np.random.Generator,
    rng_c: np.random.Generator,
) -> dict[str, Any]:
    a_s = ans[ix]
    c_s = cmp[ix]
    ed_t1 = {s: (arm_evals[s][fm]["top1"][ix] == a_s).astype(np.int64) for s in SEEDS_3}
    ba_t1 = {s: (base_evals[s][fm]["top1"][ix] == a_s).astype(np.int64) for s in SEEDS_3}
    un_t1 = {s: (unt_eval[fm]["top1"][ix] == a_s).astype(np.int64) for s in SEEDS_3}
    ed_d10 = {s: (arm_evals[s][fm]["d10_top1"][ix] == a_s).astype(np.int64) for s in SEEDS_3}
    ba_d10 = {s: (base_evals[s][fm]["d10_top1"][ix] == a_s).astype(np.int64) for s in SEEDS_3}
    nd_s = [float(np.mean([int(x) not in d10_set for x in arm_evals[s][fm]["top1"][ix]])) for s in SEEDS_3]
    ms_s = [float(arm_evals[s][fm]["d10_mass"][ix].mean()) for s in SEEDS_3]
    cp_s = [float((arm_evals[s][fm]["top1"][ix] == c_s).mean()) for s in SEEDS_3]
    hits_3n = sum(int(ed_t1[s].sum()) for s in SEEDS_3)
    d10_hits_3n = sum(int(ed_d10[s].sum()) for s in SEEDS_3)
    return {
        "n": int(ix.size),
        "n_3seeds": int(3 * ix.size),
        "hits_of_3n": hits_3n,
        "acc_top1": round(hits_3n / float(3 * ix.size), 6),
        "acc_top1_unrounded": hits_3n / float(3 * ix.size),
        "acc_top1_seeds": [round(float(ed_t1[s].mean()), 6) for s in SEEDS_3],
        "d10_hits_of_3n": d10_hits_3n,
        "acc_d10": round(d10_hits_3n / float(3 * ix.size), 6),
        "non_digit_rate_mean": round(float(np.mean(nd_s)), 6),
        "d10_mass_mean": round(float(np.mean(ms_s)), 6),
        "said_comp_top1_mean": round(float(np.mean(cp_s)), 6),
        "vs_full_baseline": iw_mod.paired_binary_boot_both(ba_t1, ed_t1, rng_p, rng_c),
        "vs_untouched": iw_mod.paired_binary_boot_both(un_t1, ed_t1, rng_p, rng_c),
        "d10_vs_full_baseline": iw_mod.paired_binary_boot_both(ba_d10, ed_d10, rng_p, rng_c),
    }


def mode_run(args: argparse.Namespace) -> None:
    import torch
    from transformers import AutoTokenizer

    t0 = time.time()
    assert platform.system() == "Linux", "HARD_BLOCK: runs on Linux CUDA host!"
    assert torch.cuda.is_available()
    assert REV_E2B_IT == EXPECTED_REV_E2B_IT
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")

    rep_path = Path(args.report_path) if args.report_path else default_report_path()
    assert "paper" not in rep_path.resolve().parts, "HARD_BLOCK: zero paper/ writes allowed!"
    rep_path.parent.mkdir(parents=True, exist_ok=True)

    print(f"[ITEM X FRAMING] {FRAMING_DISCLAIMER}", flush=True)
    _unit_test_classifiers()
    up = validate_all_upstream()
    dpm = up["delta_paths"]
    v_rep = up["v_rep"]
    w_rep = up["w_rep"]
    u6b_rep = up["u6b_rep"]
    chat_rec = up["chat_rec"]
    p1_id = up["p1_identity"]
    print(f"[PART 2 CHECK] P1 confirmed SPEC4 x BROAD_9600 = {p1_id['confirmed_is_spec4_on_broad_9600']} "
          f"(heads={p1_id['report_heads']}, mix={p1_id['report_mix']})", flush=True)

    # Datasets (zero text stored)
    v_items = abv_mod.generate_item_v_dataset(abv_mod.SEED_V_GEN, abv_mod.N_PER_CELL)
    v_p_sha = hashlib.sha256("\x00".join(x["raw_prompt"] for x in v_items).encode("utf-8")).hexdigest()
    v_a_sha = hashlib.sha256("".join(x["ans_str"] for x in v_items).encode("utf-8")).hexdigest()
    assert v_p_sha == EXPECTED_V_PROMPTS_SHA and v_a_sha == EXPECTED_V_ANSWERS_SHA
    cix_v, v_ref_keys, skeys_v = iw_mod._build_v_slice_idxs(v_items)

    snap_it = Path.home() / ".cache/huggingface/hub/models--google--gemma-4-E2B-it/snapshots" / REV_E2B_IT
    gtok = AutoTokenizer.from_pretrained(str(snap_it), local_files_only=True)
    assert g1_mod.format_spec_hashes() == g2s1_mod.EXPECTED_SPEC_HASHES
    d10_tids: list[int] = []
    for d in range(10):
        enc = gtok.encode(str(d), add_special_tokens=False)
        assert len(enc) == 1, (d, enc)
        d10_tids.append(int(enc[0]))
    abv_mod._verify_d10_tids(gtok, d10_tids)
    d10_set = set(d10_tids)
    assert len(d10_set) == 10

    v_pri = [g1_mod.encode_primary(gtok, it["raw_prompt"]) for it in v_items]
    v_raw = [g1_mod.encode_raw(gtok, it["raw_prompt"]) for it in v_items]
    v_ans = np.asarray([d10_tids[int(it["ans_str"])] for it in v_items], dtype=np.int64)
    v_cmp = np.asarray([d10_tids[int(it["comp_str"])] for it in v_items], dtype=np.int64)

    # Synthetic subset: WEAK-8 table_rows_2 (320) + scope_V1:py_nocmt (160) = 480 items
    records, slice_indices, _, _ = g2s1_mod.build_g1_eval_records(gtok)
    sy_orig_idxs: list[int] = []
    cix_sy: dict[str, np.ndarray] = {}
    cursor = 0
    for cn in SYNTH_CELLS_X:
        ix = list(slice_indices[cn])
        assert len(ix) == 160
        sy_orig_idxs.extend(ix)
        cix_sy[cn] = np.arange(cursor, cursor + len(ix), dtype=np.int64)
        cursor += len(ix)
    cix_sy["table_rows_2_pooled"] = np.concatenate([cix_sy["s3a:table_rows_not_recent"], cix_sy["s3a:table_rows_recent"]])
    skeys_sy = ("s3a:table_rows_not_recent", "s3a:table_rows_recent", "table_rows_2_pooled", "scope_V1:py_nocmt")
    sy_pri = [records[i]["ids_pri"] for i in sy_orig_idxs]
    sy_raw = [records[i]["ids_raw"] for i in sy_orig_idxs]
    sy_ans = np.asarray([int(records[i]["ans_tid"]) for i in sy_orig_idxs], dtype=np.int64)
    sy_cmp = np.asarray([int(records[i]["comp_tid"]) for i in sy_orig_idxs], dtype=np.int64)
    del records, slice_indices

    chat50_ids, _ = c50_mod.build_chat50_prompt_ids(gtok)

    # Pre-load all 15 deltas in CPU RAM (tiny: ~15 MB each = ~225 MB total)
    dq_cache: dict[str, dict[int, dict[tuple[int, int], Any]]] = {}
    for arm in ("UNION6_BROAD", "UNION6_VARIED_W", "P1_SPEC4_BROAD", "M2_SPEC4", "UNION6_C67"):
        dq_cache[arm] = {}
        for s in SEEDS_3:
            dq, _, _ = d0_mod.load_delta_dq(dpm[arm][s])
            dq_cache[arm][s] = dq

    # Load SINGLE GPU model (bf16 sdpa, TF32=False)
    print(f"[MODEL] Loading google/gemma-4-E2B-it@{REV_E2B_IT[:12]} (TF32=False)...", flush=True)
    model, lm, _layers, _norm, lm_head, softcap = gc_mod.load_base_model(snap_it, "gemma4")
    for p in model.parameters():
        p.requires_grad_(False)
    del p
    model.eval()
    gp_mod.set_gemma_attn_impl(model, "sdpa")
    assert torch.backends.cuda.matmul.allow_tf32 is False and torch.backends.cudnn.allow_tf32 is False
    dev = lm_head.weight.device
    W_lm = lm_head.weight.detach()
    sc_val = float(softcap)
    assert abs(sc_val - 30.0) < 1e-6
    orig_snap = old_s2.snapshot_q_weights_any_hd(lm, ALL_EVAL_LAYERS)

    # Verify apply_dq_dict_exact == old_s2.apply_gemma_delta_any_hd BIT-FOR-BIT on U6B s101
    old_s2.apply_gemma_delta_any_hd(lm, orig_snap, dpm["UNION6_BROAD"][101])
    ref_w = {li: lm.layers[li].self_attn.q_proj.weight.detach().clone() for li in UNION6_LAYERS}
    apply_dq_dict_exact(lm, orig_snap, dq_cache["UNION6_BROAD"][101])
    max_apply_diff = max(
        float((lm.layers[li].self_attn.q_proj.weight.detach() - ref_w[li]).abs().max().item())
        for li in UNION6_LAYERS
    )
    assert max_apply_diff == 0.0, max_apply_diff
    del ref_w
    old_s2.restore_q_weights_any_hd(lm, orig_snap)
    assert old_s2.verify_untargeted_rows_exact_any_hd(lm, orig_snap, [])["untargeted_q_o_and_donor_k_exact_match"] is True

    def _eval_both(do_synth: bool = True) -> tuple[dict[str, dict[str, np.ndarray]], dict[str, dict[str, np.ndarray]] | None]:
        vp = abv_mod.eval_fp32_next_token_full(lm, W_lm, sc_val, v_pri, PAD_ID, d10_tids, batch_size=32)
        vr = abv_mod.eval_fp32_next_token_full(lm, W_lm, sc_val, v_raw, PAD_ID, d10_tids, batch_size=32)
        vo = {"primary": vp, "raw": vr}
        so = None
        if do_synth:
            sp = abv_mod.eval_fp32_next_token_full(lm, W_lm, sc_val, sy_pri, PAD_ID, d10_tids, batch_size=32)
            sr = abv_mod.eval_fp32_next_token_full(lm, W_lm, sc_val, sy_raw, PAD_ID, d10_tids, batch_size=32)
            so = {"primary": sp, "raw": sr}
        return vo, so

    # UNTOUCHED + pre zero-control
    unt_v, unt_sy = _eval_both(True)
    assert unt_sy is not None
    b0_idxs = sorted(range(len(v_pri)), key=lambda i: len(v_pri[i]))[:32]
    b0_ids = [v_pri[i] for i in b0_idxs]
    z_pre = abv_mod.eval_fp32_next_token_full(lm, W_lm, sc_val, b0_ids, PAD_ID, d10_tids, batch_size=32)
    assert np.array_equal(z_pre["top1"], unt_v["primary"]["top1"][b0_idxs])
    assert float(np.max(np.abs(z_pre["d10_probs"] - unt_v["primary"]["d10_probs"][b0_idxs]))) == 0.0
    print(f"  [UNTOUCHED] V pri={(unt_v['primary']['top1']==v_ans).mean():.4f} raw={(unt_v['raw']['top1']==v_ans).mean():.4f}", flush=True)

    # Full baselines (U6B, W, P1, M2, UNION6_C67)
    full_v: dict[str, dict[int, dict[str, dict[str, np.ndarray]]]] = {}
    full_sy: dict[str, dict[int, dict[str, dict[str, np.ndarray]]]] = {}
    for arm, heads in (
        ("UNION6_BROAD", UNION6),
        ("UNION6_VARIED_W", UNION6),
        ("P1_SPEC4_BROAD", SPEC4),
        ("M2_SPEC4", SPEC4),
        ("UNION6_C67", UNION6),
    ):
        full_v[arm] = {}
        full_sy[arm] = {}
        for s in SEEDS_3:
            apply_dq_dict_exact(lm, orig_snap, dq_cache[arm][s])
            assert old_s2.verify_untargeted_rows_exact_any_hd(lm, orig_snap, list(heads))["untargeted_q_o_and_donor_k_exact_match"] is True
            vo, so = _eval_both(True)
            assert so is not None
            full_v[arm][s] = vo
            full_sy[arm][s] = so
            old_s2.restore_q_weights_any_hd(lm, orig_snap)
        s3p = np.mean([float((full_v[arm][s]["primary"]["top1"][cix_v["V:S3_scope_return"]] == v_ans[cix_v["V:S3_scope_return"]]).mean()) for s in SEEDS_3])
        s3r = np.mean([float((full_v[arm][s]["raw"]["top1"][cix_v["V:S3_scope_return"]] == v_ans[cix_v["V:S3_scope_return"]]).mean()) for s in SEEDS_3])
        t12p = np.mean([float((full_v[arm][s]["primary"]["top1"][cix_v["V:T1_T2_pooled"]] == v_ans[cix_v["V:T1_T2_pooled"]]).mean()) for s in SEEDS_3])
        print(f"  [FULL {arm:16s}] V pri_T12={t12p:.4f} pri_S3={s3p:.4f} raw_S3={s3r:.4f}", flush=True)

    # Exact Item V parity checks vs d38dfb45 (UNTOUCHED, U6B, M2) and vs 6b63e9d1 (W)
    v_ref_iv = v_rep["item_v_oot_weak8"]
    for fm in ("primary", "raw"):
        for sk in v_ref_keys:
            ix = cix_v[sk]
            assert abs(float((unt_v[fm]["top1"][ix] == v_ans[ix]).mean()) - float(v_ref_iv["untouched"][fm][sk]["acc_top1"])) <= 1e-6
            for arm in ("UNION6_BROAD", "M2_SPEC4"):
                obs_m = float(np.mean([float((full_v[arm][s][fm]["top1"][ix] == v_ans[ix]).mean()) for s in SEEDS_3]))
                bp = v_ref_iv["edited_arms"][arm][fm][sk]["top1_boot_pooled"]
                assert abs(obs_m - float(bp["edit_mean_unrounded"])) <= 1e-6, (arm, fm, sk, obs_m)
                for s in SEEDS_3:
                    obs_s = float((full_v[arm][s][fm]["top1"][ix] == v_ans[ix]).mean())
                    assert abs(obs_s - float(bp["per_seed"][f"s{s}"]["edit_acc"])) <= 1e-6, (arm, s, fm, sk, obs_s)
        for sk in skeys_v:
            ix = cix_v[sk]
            obs_w = float(np.mean([float((full_v["UNION6_VARIED_W"][s][fm]["top1"][ix] == v_ans[ix]).mean()) for s in SEEDS_3]))
            wbp = w_rep["item_v_paired_results"][fm][sk]["top1_w_vs_untouched"]
            ref_w_m = float(wbp["edit_mean_unrounded"])
            assert abs(obs_w - ref_w_m) <= 1e-6, ("W parity", fm, sk, obs_w, ref_w_m)
            for s in SEEDS_3:
                obs_ws = float((full_v["UNION6_VARIED_W"][s][fm]["top1"][ix] == v_ans[ix]).mean())
                assert abs(obs_ws - float(wbp["per_seed"][f"s{s}"]["edit_acc"])) <= 1e-6, ("W seed parity", s, fm, sk, obs_ws)

    # Log synthetic 480-item subset parity vs full 10,880-item reports (U6B, W, UNTOUCHED)
    synth_parity: dict[str, Any] = {}
    for arm, r_pri, r_raw in (
        ("UNTOUCHED", chat_rec["forms"]["primary"], chat_rec["forms"]["raw"]),
        ("UNION6_BROAD", u6b_rep["step_500_group_summary"]["cell_means_primary"], u6b_rep["step_500_group_summary"].get("cell_means_raw")),
        ("UNION6_VARIED_W", w_rep["step_500_group_summary"]["cell_means_primary"], w_rep["step_500_group_summary"].get("cell_means_raw")),
    ):
        synth_parity[arm] = {}
        for cn in SYNTH_CELLS_X:
            ix = cix_sy[cn]
            if arm == "UNTOUCHED":
                op = float((unt_sy["primary"]["top1"][ix] == sy_ans[ix]).mean())
                orw = float((unt_sy["raw"]["top1"][ix] == sy_ans[ix]).mean())
                rp_v = float(r_pri[cn]["acc"])
                rr_v = float(r_raw[cn]["acc"])
            else:
                op = float(np.mean([float((full_sy[arm][s]["primary"]["top1"][ix] == sy_ans[ix]).mean()) for s in SEEDS_3]))
                orw = float(np.mean([float((full_sy[arm][s]["raw"]["top1"][ix] == sy_ans[ix]).mean()) for s in SEEDS_3]))
                rp_v = float(r_pri[cn]["mean"])
                rr_v = float(r_raw[cn]["mean"]) if r_raw and cn in r_raw else None
            dp = abs(op - rp_v)
            assert dp <= 0.01, (arm, cn, "pri", op, rp_v)
            dr = abs(orw - rr_v) if rr_v is not None else None
            if dr is not None:
                assert dr <= 0.01, (arm, cn, "raw", orw, rr_v)
            synth_parity[arm][cn] = {
                "pri_obs": round(op, 6), "pri_ref": round(rp_v, 6), "pri_abs_diff": round(dp, 6),
                "raw_obs": round(orw, 6), "raw_ref": round(rr_v, 6) if rr_v is not None else None,
                "raw_abs_diff": round(dr, 6) if dr is not None else None,
            }

    # ==== PART 1: Leave-one-head-out (6 heads x 2 builds x 3 seeds = 36 configs) ====
    print("\n[PART 1] Leave-one-head-out forward eval (6 heads x 2 builds x 3 seeds = 36)...", flush=True)
    loho_v: dict[str, dict[str, dict[int, dict[str, dict[str, np.ndarray]]]]] = {"UNION6_BROAD": {}, "UNION6_VARIED_W": {}}
    loho_sy: dict[str, dict[str, dict[int, dict[str, dict[str, np.ndarray]]]]] = {"UNION6_BROAD": {}, "UNION6_VARIED_W": {}}
    loho_norms: dict[str, dict[str, dict[str, Any]]] = {"UNION6_BROAD": {}, "UNION6_VARIED_W": {}}

    for build in ("UNION6_BROAD", "UNION6_VARIED_W"):
        for drop_lh in UNION6:
            ht = _head_tag(drop_lh)
            kept = [lh for lh in UNION6 if lh != drop_lh]
            loho_v[build][ht] = {}
            loho_sy[build][ht] = {}
            rem_l2s: list[float] = []
            drp_l2s: list[float] = []
            drp_sq_shares: list[float] = []
            for s in SEEDS_3:
                full_dq = dq_cache[build][s]
                sub_dq = {lh: full_dq[lh] for lh in kept}
                assert drop_lh not in sub_dq and len(sub_dq) == 5
                full_sq = sum(float(v.float().pow(2).sum().item()) for v in full_dq.values())
                assert full_sq > 0.0, (build, s)
                drp_sq = float(full_dq[drop_lh].float().pow(2).sum().item())
                rem_sq = sum(float(v.float().pow(2).sum().item()) for v in sub_dq.values())
                drp_l2s.append(math.sqrt(drp_sq))
                rem_l2s.append(math.sqrt(rem_sq))
                drp_sq_shares.append(drp_sq / full_sq)
                apply_dq_dict_exact(lm, orig_snap, sub_dq)
                # Proves BOTH dropped head AND all untargeted weights match untouched BIT-FOR-BIT!
                assert old_s2.verify_untargeted_rows_exact_any_hd(lm, orig_snap, kept)["untargeted_q_o_and_donor_k_exact_match"] is True
                vo, so = _eval_both(True)
                assert so is not None
                loho_v[build][ht][s] = vo
                loho_sy[build][ht][s] = so
                old_s2.restore_q_weights_any_hd(lm, orig_snap)
            loho_norms[build][ht] = {
                "dropped_head_l2_mean": round(float(np.mean(drp_l2s)), 6),
                "dropped_head_l2_seeds": [round(x, 6) for x in drp_l2s],
                "remaining_5head_l2_mean": round(float(np.mean(rem_l2s)), 6),
                "dropped_sq_energy_share_mean": round(float(np.mean(drp_sq_shares)), 6),
            }
            ix_s3 = cix_v["V:S3_scope_return"]
            ix_t12 = cix_v["V:T1_T2_pooled"]
            s3p = np.mean([float((loho_v[build][ht][s]["primary"]["top1"][ix_s3] == v_ans[ix_s3]).mean()) for s in SEEDS_3])
            s3r = np.mean([float((loho_v[build][ht][s]["raw"]["top1"][ix_s3] == v_ans[ix_s3]).mean()) for s in SEEDS_3])
            t12p = np.mean([float((loho_v[build][ht][s]["primary"]["top1"][ix_t12] == v_ans[ix_t12]).mean()) for s in SEEDS_3])
            t12r = np.mean([float((loho_v[build][ht][s]["raw"]["top1"][ix_t12] == v_ans[ix_t12]).mean()) for s in SEEDS_3])
            tblp = np.mean([float((loho_sy[build][ht][s]["primary"]["top1"][cix_sy["table_rows_2_pooled"]] == sy_ans[cix_sy["table_rows_2_pooled"]]).mean()) for s in SEEDS_3])
            sv1p = np.mean([float((loho_sy[build][ht][s]["primary"]["top1"][cix_sy["scope_V1:py_nocmt"]] == sy_ans[cix_sy["scope_V1:py_nocmt"]]).mean()) for s in SEEDS_3])
            print(
                f"  [{build:15s} -{ht}] V pri_T12={t12p:.4f} raw_T12={t12r:.4f} | "
                f"pri_S3={s3p:.4f} raw_S3={s3r:.4f} | W8 pri_tbl2={tblp:.4f} pri_sV1={sv1p:.4f}",
                flush=True,
            )

    # Post zero-control (exact restore)
    assert old_s2.verify_untargeted_rows_exact_any_hd(lm, orig_snap, [])["untargeted_q_o_and_donor_k_exact_match"] is True
    z_post = abv_mod.eval_fp32_next_token_full(lm, W_lm, sc_val, b0_ids, PAD_ID, d10_tids, batch_size=32)
    z_post_diff = float(np.max(np.abs(z_post["d10_probs"] - z_pre["d10_probs"])))
    assert np.array_equal(z_post["top1"], z_pre["top1"]) and z_post_diff == 0.0
    del z_pre, z_post, v_pri, v_raw, sy_pri, sy_raw

    # Determine best raw-S3 head before building fp32 chat50 context
    ix_s3 = cix_v["V:S3_scope_return"]
    ix_t12 = cix_v["V:T1_T2_pooled"]
    def _hits_3n(ev_map: dict[int, dict[str, dict[str, np.ndarray]]], fm: str, ix: np.ndarray) -> int:
        return sum(int((ev_map[s][fm]["top1"][ix] == v_ans[ix]).sum()) for s in SEEDS_3)

    u6b_full_raw_s3_hits = _hits_3n(full_v["UNION6_BROAD"], "raw", ix_s3)
    w_full_raw_s3_hits = _hits_3n(full_v["UNION6_VARIED_W"], "raw", ix_s3)
    u6b_full_pri_t12_hits = _hits_3n(full_v["UNION6_BROAD"], "primary", ix_t12)
    w_full_pri_t12_hits = _hits_3n(full_v["UNION6_VARIED_W"], "primary", ix_t12)
    u6b_mh_raw_s3_hits = {_head_tag(lh): _hits_3n(loho_v["UNION6_BROAD"][_head_tag(lh)], "raw", ix_s3) for lh in UNION6}
    w_mh_raw_s3_hits = {_head_tag(lh): _hits_3n(loho_v["UNION6_VARIED_W"][_head_tag(lh)], "raw", ix_s3) for lh in UNION6}
    u6b_mh_pri_t12_hits = {_head_tag(lh): _hits_3n(loho_v["UNION6_BROAD"][_head_tag(lh)], "primary", ix_t12) for lh in UNION6}
    w_mh_pri_t12_hits = {_head_tag(lh): _hits_3n(loho_v["UNION6_VARIED_W"][_head_tag(lh)], "primary", ix_t12) for lh in UNION6}

    best_sel = select_best_raw_s3_head(
        u6b_full_raw_s3_hits, w_full_raw_s3_hits, u6b_mh_raw_s3_hits, w_mh_raw_s3_hits,
        n_s3_3seeds=3 * int(ix_s3.size),
    )
    print(
        f"\n[BEST RAW-S3 HEAD] {best_sel['best_head_primary']} (tied={best_sel['tied_best_heads']}) | "
        f"mean_gain={best_sel['max_mean_raw_s3_gain']:+.4f} ({best_sel['max_sum_gain_hits_of_960']}/960) | "
        f"skip_chat50={best_sel['should_skip_chat50_kl']}",
        flush=True,
    )

    # ==== PHASE 3 (VERY LAST GPU PHASE — c50_mod moves model to CPU!): IEEE fp32 chat50 KL ====
    ref_chat_cache = None
    chat50_block: dict[str, Any]
    if best_sel["should_skip_chat50_kl"]:
        chat50_block = {
            "skipped": True,
            "reason": "max_mean_raw_s3_gain_le_0",
            "selection": best_sel,
        }
    else:
        print("[PHASE 3] Evaluating IEEE fp32 L15-tail chat50 KL (89851fa, allow_tf32=False)...", flush=True)
        # Untouched weights already verified restored (z_post_diff == 0.0); generate reference chat50 cache only on non-skip path
        cc_0, ref_chat_cache = g2s1_mod.eval_chat_cost_50(model, lm, W_lm, softcap, gtok, chat50_ids, dev, None)
        assert cc_0["replies_sha256"] == chat_rec["chat_cost_50"]["replies_sha256"]
        fp32_ctx = c50_mod.build_chat50_fp32_context(
            model, lm, W_lm, sc_val, gtok, chat50_ids, ref_chat_cache,
            UNION6_LAYERS, START_LAYER, dev, batch_size=10,
        )
        fp32_meta = dict(fp32_ctx["meta"])
        zc = c50_mod.eval_chat50_fp32_cached(fp32_ctx, lm, {}, dev, scale=0.0)
        assert zc["mean_kl_first32_full_vocab"] == 0.0 and zc["frac_identical_tok_seq_48"] == 1.0
        assert "mean_kl_first32_fp32ref_full_vocab" in zc

        # Exact parity check on full U6B & full W baselines
        full_c50: dict[str, dict[str, Any]] = {}
        for build, exp_mean in (
            ("UNION6_BROAD", EXPECTED_U6B_CHAT50_KL_UNROUNDED),
            ("UNION6_VARIED_W", EXPECTED_W_CHAT50_KL_UNROUNDED),
        ):
            kls, id48s = [], []
            for s in SEEDS_3:
                rs = c50_mod.eval_chat50_fp32_cached(fp32_ctx, lm, dq_cache[build][s], dev, scale=1.0)
                kls.append(float(rs["mean_kl_first32_full_vocab"]))
                id48s.append(float(rs["frac_identical_tok_seq_48"]))
            mn = float(np.mean(kls))
            ad = abs(mn - exp_mean)
            assert ad <= 1e-11, (build, mn, exp_mean, ad)
            full_c50[build] = {
                "mean_kl_unrounded": mn,
                "mean_kl_first32_full_vocab": float(f"{mn:.8e}"),
                "kl_seeds": kls,
                "mean_id48": round(float(np.mean(id48s)), 5),
                "id48_seeds": id48s,
                "parity_abs_diff_vs_committed": float(f"{ad:.3e}"),
            }
        assert abs(full_c50["UNION6_BROAD"]["kl_seeds"][0] - EXPECTED_U6B_CHAT50_S101_KL) <= 1e-11
        # Post-full_c50 zero-control (scale=1.0, dq={}) proves full fp32 layer restoration before single-head drops (L15H1 / L27H7)!
        zc_mid = c50_mod.eval_chat50_fp32_cached(fp32_ctx, lm, {}, dev, scale=1.0)
        assert zc_mid["mean_kl_first32_full_vocab"] == 0.0 and zc_mid["frac_identical_tok_seq_48"] == 1.0

        def _eval_loho_c50(drop_lh: tuple[int, int]) -> dict[str, Any]:
            kept = [lh for lh in UNION6 if lh != drop_lh]
            out_h: dict[str, Any] = {}
            for build in ("UNION6_BROAD", "UNION6_VARIED_W"):
                kls, kls_r, id48s = [], [], []
                for s in SEEDS_3:
                    sub_dq = {lh: dq_cache[build][s][lh] for lh in kept}
                    rs = c50_mod.eval_chat50_fp32_cached(fp32_ctx, lm, sub_dq, dev, scale=1.0)
                    kls.append(float(rs["mean_kl_first32_full_vocab"]))
                    kls_r.append(float(rs["mean_kl_first32_fp32ref_full_vocab"]))
                    id48s.append(float(rs["frac_identical_tok_seq_48"]))
                mn = float(np.mean(kls))
                base_mn = full_c50[build]["mean_kl_unrounded"]
                out_h[build] = {
                    "mean_kl_first32_full_vocab": float(f"{mn:.8e}"),
                    "mean_kl_unrounded": mn,
                    "ratio_vs_own_full": round(mn / base_mn, 6),
                    "ratio_vs_u6b_full": round(mn / EXPECTED_U6B_CHAT50_KL_UNROUNDED, 6),
                    "kl_seeds": kls,
                    "mean_kl_fp32ref_full_vocab": float(f"{float(np.mean(kls_r)):.8e}"),
                    "mean_id48": round(float(np.mean(id48s)), 5),
                    "id48_seeds": id48s,
                }
            return out_h

        primary_heads_set = set(best_sel["tied_best_heads"])
        primary_c50: dict[str, Any] = {}
        companion_c50: dict[str, Any] = {}
        for lh in UNION6:
            ht = _head_tag(lh)
            res_h = _eval_loho_c50(lh)
            if ht in primary_heads_set:
                primary_c50[ht] = res_h
                print(
                    f"  [CHAT50 PRIMARY -{ht}] U6B={res_h['UNION6_BROAD']['mean_kl_unrounded']:.4e} "
                    f"({res_h['UNION6_BROAD']['ratio_vs_own_full']:.3f}x full) | "
                    f"W={res_h['UNION6_VARIED_W']['mean_kl_unrounded']:.4e} "
                    f"({res_h['UNION6_VARIED_W']['ratio_vs_own_full']:.3f}x full)",
                    flush=True,
                )
            else:
                companion_c50[ht] = res_h

        c50_mod.release_chat50_fp32_context(fp32_ctx)
        del fp32_ctx
        chat50_block = {
            "skipped": False,
            "protocol": "common L15 IEEE fp32-tail (allow_tf32=False, exact 89851fa protocol)",
            "parity_checks": {"ZERO_CONTROL_kl": 0.0, "ZERO_CONTROL_id48": 1.0},
            "reference_meta": fp32_meta,
            "selection": best_sel,
            "full_baselines_parity": full_c50,
            "primary_best_raw_s3_head_fp32_chat50": primary_c50,
            "companion_other_heads_fp32_chat50": companion_c50,
        }

    del ref_chat_cache, chat50_ids, orig_snap, W_lm, lm_head, _norm, _layers, lm, model, softcap, dq_cache
    gc.collect()
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    resid_mb = round(torch.cuda.memory_allocated(dev) / (1024.0 * 1024.0), 2)
    assert resid_mb < 128.0, f"Residual VRAM {resid_mb} MB >= 128 MB"

    # Re-verify ALL 15 saved deltas remain bit-for-bit untouched
    for arm, shas in (
        ("UNION6_BROAD", EXPECTED_U6B_DELTA_SHAS),
        ("UNION6_VARIED_W", EXPECTED_W_DELTA_SHAS),
        ("P1_SPEC4_BROAD", EXPECTED_P1_DELTA_SHAS),
        ("M2_SPEC4", EXPECTED_M2_DELTA_SHAS),
        ("UNION6_C67", EXPECTED_U6_C67_DELTA_SHAS),
    ):
        for s in SEEDS_3:
            assert old_s2.sha256_file(dpm[arm][s]) == shas[s], (arm, s)

    # ==== PHASE 4: Paired bootstraps, 2x2 table, official labels & referee scorecard ====
    rv_p = np.random.default_rng(SEED_X_BOOT_V_POOL)
    rv_c = np.random.default_rng(SEED_X_BOOT_V_CLUST)
    rsy_p, rsy_c = [np.random.default_rng(c) for c in np.random.SeedSequence(SEED_X_BOOT_SYNTH).spawn(2)]

    part1_results: dict[str, Any] = {}
    for build in ("UNION6_BROAD", "UNION6_VARIED_W"):
        b_full_v: dict[str, dict[str, Any]] = {"primary": {}, "raw": {}}
        b_full_sy: dict[str, dict[str, Any]] = {"primary": {}, "raw": {}}
        for fm in ("primary", "raw"):
            for sk in skeys_v:
                ix = cix_v[sk]
                h3 = _hits_3n(full_v[build], fm, ix)
                b_full_v[fm][sk] = {
                    "n": int(ix.size), "hits_of_3n": h3,
                    "acc_top1": round(h3 / float(3 * ix.size), 6),
                    "acc_top1_unrounded": h3 / float(3 * ix.size),
                    "acc_top1_seeds": [round(float((full_v[build][s][fm]["top1"][ix] == v_ans[ix]).mean()), 6) for s in SEEDS_3],
                }
            for sk in skeys_sy:
                ix = cix_sy[sk]
                h3 = sum(int((full_sy[build][s][fm]["top1"][ix] == sy_ans[ix]).sum()) for s in SEEDS_3)
                b_full_sy[fm][sk] = {
                    "n": int(ix.size), "hits_of_3n": h3,
                    "acc_top1": round(h3 / float(3 * ix.size), 6),
                    "acc_top1_seeds": [round(float((full_sy[build][s][fm]["top1"][ix] == sy_ans[ix]).mean()), 6) for s in SEEDS_3],
                }
        mh_out: dict[str, Any] = {}
        for drop_lh in UNION6:
            ht = _head_tag(drop_lh)
            iv_m: dict[str, dict[str, Any]] = {"primary": {}, "raw": {}}
            sy_m: dict[str, dict[str, Any]] = {"primary": {}, "raw": {}}
            for fm in ("primary", "raw"):
                for sk in skeys_v:
                    iv_m[fm][sk] = _score_slice_bundle(
                        loho_v[build][ht], full_v[build], unt_v, v_ans, v_cmp,
                        cix_v[sk], fm, d10_set, rv_p, rv_c,
                    )
                for sk in skeys_sy:
                    sy_m[fm][sk] = _score_slice_bundle(
                        loho_sy[build][ht], full_sy[build], unt_sy, sy_ans, sy_cmp,
                        cix_sy[sk], fm, d10_set, rsy_p, rsy_c,
                    )
            mh_out[ht] = {
                "dropped_head": ht,
                "norms": loho_norms[build][ht],
                "item_v": iv_m,
                "weak8_subset": sy_m,
            }
        part1_results[build] = {
            "full_6head_item_v": b_full_v,
            "full_6head_weak8_subset": b_full_sy,
            "minus_one_head": mh_out,
        }

    # Part 2: P1_SPEC4_BROAD (primary) + full 2x2 with M2_SPEC4, UNION6_BROAD, & UNION6_C67 (report-only 4th corner)
    part2_p1_v: dict[str, dict[str, Any]] = {"primary": {}, "raw": {}}
    part2_u6c67_v: dict[str, dict[str, Any]] = {"primary": {}, "raw": {}}
    for fm in ("primary", "raw"):
        for sk in skeys_v:
            ix = cix_v[sk]
            a_s = v_ans[ix]; c_s = v_cmp[ix]
            u_t1 = {s: (unt_v[fm]["top1"][ix] == a_s).astype(np.int64) for s in SEEDS_3}
            p1_t1 = {s: (full_v["P1_SPEC4_BROAD"][s][fm]["top1"][ix] == a_s).astype(np.int64) for s in SEEDS_3}
            m2_t1 = {s: (full_v["M2_SPEC4"][s][fm]["top1"][ix] == a_s).astype(np.int64) for s in SEEDS_3}
            u6b_t1 = {s: (full_v["UNION6_BROAD"][s][fm]["top1"][ix] == a_s).astype(np.int64) for s in SEEDS_3}
            w_t1 = {s: (full_v["UNION6_VARIED_W"][s][fm]["top1"][ix] == a_s).astype(np.int64) for s in SEEDS_3}
            u6c_t1 = {s: (full_v["UNION6_C67"][s][fm]["top1"][ix] == a_s).astype(np.int64) for s in SEEDS_3}
            p1_d10 = {s: (full_v["P1_SPEC4_BROAD"][s][fm]["d10_top1"][ix] == a_s).astype(np.int64) for s in SEEDS_3}
            u6c_d10 = {s: (full_v["UNION6_C67"][s][fm]["d10_top1"][ix] == a_s).astype(np.int64) for s in SEEDS_3}
            p1_h = sum(int(p1_t1[s].sum()) for s in SEEDS_3)
            u6c_h = sum(int(u6c_t1[s].sum()) for s in SEEDS_3)
            part2_p1_v[fm][sk] = {
                "n": int(ix.size), "hits_of_3n": p1_h,
                "acc_top1": round(p1_h / float(3 * ix.size), 6),
                "acc_top1_unrounded": p1_h / float(3 * ix.size),
                "acc_top1_seeds": [round(float(p1_t1[s].mean()), 6) for s in SEEDS_3],
                "acc_d10": round(sum(int(p1_d10[s].sum()) for s in SEEDS_3) / float(3 * ix.size), 6),
                "non_digit_rate_mean": round(float(np.mean([float(np.mean([int(x) not in d10_set for x in full_v["P1_SPEC4_BROAD"][s][fm]["top1"][ix]])) for s in SEEDS_3])), 6),
                "d10_mass_mean": round(float(np.mean([float(full_v["P1_SPEC4_BROAD"][s][fm]["d10_mass"][ix].mean()) for s in SEEDS_3])), 6),
                "said_comp_top1_mean": round(float(np.mean([float((full_v["P1_SPEC4_BROAD"][s][fm]["top1"][ix] == c_s).mean()) for s in SEEDS_3])), 6),
                "vs_untouched": iw_mod.paired_binary_boot_both(u_t1, p1_t1, rv_p, rv_c),
                "vs_m2_spec4": iw_mod.paired_binary_boot_both(m2_t1, p1_t1, rv_p, rv_c),
                "vs_union6_broad": iw_mod.paired_binary_boot_both(u6b_t1, p1_t1, rv_p, rv_c),
                "vs_varied_w": iw_mod.paired_binary_boot_both(w_t1, p1_t1, rv_p, rv_c),
            }
            part2_u6c67_v[fm][sk] = {
                "report_only_4th_corner": True,
                "n": int(ix.size), "hits_of_3n": u6c_h,
                "acc_top1": round(u6c_h / float(3 * ix.size), 6),
                "acc_top1_unrounded": u6c_h / float(3 * ix.size),
                "acc_top1_seeds": [round(float(u6c_t1[s].mean()), 6) for s in SEEDS_3],
                "acc_d10": round(sum(int(u6c_d10[s].sum()) for s in SEEDS_3) / float(3 * ix.size), 6),
                "non_digit_rate_mean": round(float(np.mean([float(np.mean([int(x) not in d10_set for x in full_v["UNION6_C67"][s][fm]["top1"][ix]])) for s in SEEDS_3])), 6),
                "d10_mass_mean": round(float(np.mean([float(full_v["UNION6_C67"][s][fm]["d10_mass"][ix].mean()) for s in SEEDS_3])), 6),
                "said_comp_top1_mean": round(float(np.mean([float((full_v["UNION6_C67"][s][fm]["top1"][ix] == c_s).mean()) for s in SEEDS_3])), 6),
                "vs_untouched": iw_mod.paired_binary_boot_both(u_t1, u6c_t1, rv_p, rv_c),
                "vs_m2_spec4": iw_mod.paired_binary_boot_both(m2_t1, u6c_t1, rv_p, rv_c),
                "vs_union6_broad": iw_mod.paired_binary_boot_both(u6b_t1, u6c_t1, rv_p, rv_c),
            }

    # Serialize Part 2 WEAK-8 subset companion (table_rows_2 & scope_V1:py_nocmt) for P1, M2, & UNION6_C67
    part2_weak8_comp: dict[str, Any] = {}
    for arm in ("P1_SPEC4_BROAD", "M2_SPEC4", "UNION6_C67"):
        part2_weak8_comp[arm] = {"primary": {}, "raw": {}}
        for fm in ("primary", "raw"):
            for sk in skeys_sy:
                ix = cix_sy[sk]
                h3 = sum(int((full_sy[arm][s][fm]["top1"][ix] == sy_ans[ix]).sum()) for s in SEEDS_3)
                part2_weak8_comp[arm][fm][sk] = {
                    "n": int(ix.size),
                    "hits_of_3n": h3,
                    "acc_top1": round(h3 / float(3 * ix.size), 6),
                    "acc_top1_seeds": [round(float((full_sy[arm][s][fm]["top1"][ix] == sy_ans[ix]).mean()), 6) for s in SEEDS_3],
                }

    is_p1_ok = bool(p1_id["confirmed_is_spec4_on_broad_9600"])
    two_by_two: dict[str, Any] = {"valid_2x2": is_p1_ok, "primary": {}, "raw": {}}
    for fm in ("primary", "raw"):
        for sk in skeys_v:
            ix = cix_v[sk]
            u_m = float((unt_v[fm]["top1"][ix] == v_ans[ix]).mean())
            m2_m = _hits_3n(full_v["M2_SPEC4"], fm, ix) / float(3 * ix.size)
            p1_m = _hits_3n(full_v["P1_SPEC4_BROAD"], fm, ix) / float(3 * ix.size)
            u6c_m = _hits_3n(full_v["UNION6_C67"], fm, ix) / float(3 * ix.size)
            u6b_m = _hits_3n(full_v["UNION6_BROAD"], fm, ix) / float(3 * ix.size)
            w_m = _hits_3n(full_v["UNION6_VARIED_W"], fm, ix) / float(3 * ix.size)
            two_by_two[fm][sk] = {
                "untouched": round(u_m, 6),
                "SPEC4_x_c67f00ed_M2": round(m2_m, 6),
                "SPEC4_x_BROAD_9600_P1": round(p1_m, 6),
                "UNION6_x_c67f00ed_ro": round(u6c_m, 6),
                "UNION6_x_BROAD_9600_U6B": round(u6b_m, 6),
                "UNION6_x_VARIED_W_ref": round(w_m, 6),
                "heads_effect_SPEC4_minus_UNION6_on_c67": round(m2_m - u6c_m, 6),
                "heads_effect_SPEC4_minus_UNION6_on_BROAD": round(p1_m - u6b_m, 6),
                "data_effect_BROAD_minus_c67_on_SPEC4": round(p1_m - m2_m, 6),
                "data_effect_BROAD_minus_c67_on_UNION6": round(u6b_m - u6c_m, 6),
                "interaction_DiD": round((p1_m - m2_m) - (u6b_m - u6c_m), 6),
            }

    p1_pri_s3_hits = _hits_3n(full_v["P1_SPEC4_BROAD"], "primary", ix_s3)
    p1_raw_s3_hits = _hits_3n(full_v["P1_SPEC4_BROAD"], "raw", ix_s3)
    labels, referee = classify_item_x_and_score_referee(
        u6b_full_pri_t12_hits=u6b_full_pri_t12_hits,
        w_full_pri_t12_hits=w_full_pri_t12_hits,
        u6b_mh_raw_s3_hits=u6b_mh_raw_s3_hits,
        w_mh_raw_s3_hits=w_mh_raw_s3_hits,
        u6b_mh_pri_t12_hits=u6b_mh_pri_t12_hits,
        w_mh_pri_t12_hits=w_mh_pri_t12_hits,
        is_p1_spec4_broad=is_p1_ok,
        p1_pri_s3_hits=p1_pri_s3_hits,
        p1_raw_s3_hits=p1_raw_s3_hits,
        n_s3_3seeds=3 * int(ix_s3.size),
        n_t12_3seeds=3 * int(ix_t12.size),
    )

    report = {
        "status": "OK",
        "experiment": "item_x_head_ablation_and_p1_2x2",
        "authority_ref": "AUTHOR'S NOTE 2026-12-08 21:00 PT Item X",
        "model_chat": f"google/gemma-4-E2B-it@{REV_E2B_IT}",
        "framing_disclaimer": FRAMING_DISCLAIMER,
        "open_book_disclaimer": (
            "Exploratory open-book chat-model diagnostic only (0 training steps, 0 paper/ diffs, zero raw text stored). "
            "WEAK-8 measures single-pass accuracy on new items of trained task templates; always cite alias_chain:B beside WEAK-8."
        ),
        "training_steps_run": 0,
        "zero_text_stored": True,
        "q_row_only_deltas_asserted": True,
        "allow_tf32": False,
        "ci_zero_eps_standing_rule": CI_ZERO_EPS,
        "seeds": {
            "x_boot_v_pooled": SEED_X_BOOT_V_POOL,
            "x_boot_v_clustered": SEED_X_BOOT_V_CLUST,
            "x_boot_synth_seedseq_spawn2": SEED_X_BOOT_SYNTH,
            "n_boot": N_BOOT,
        },
        "upstream_hashes": {
            "item_w_script": EXPECTED_ITEM_W_SCRIPT_SHA,
            "item_w_report": EXPECTED_ITEM_W_REP_SHA,
            "p1_report": EXPECTED_P1_REP_SHA,
            "union6_c67_report": EXPECTED_UNION6_C67_REP_SHA,
            "audit_b_item_v_report": EXPECTED_ITEM_V_REP_SHA,
            "union6_broad_report": EXPECTED_U6B_REP_SHA,
            "m2_spec4_report": EXPECTED_M2_REP_SHA,
            "item_v_prompts": v_p_sha,
            "item_v_answers": v_a_sha,
            "deltas": {
                "UNION6_BROAD": {f"s{s}": EXPECTED_U6B_DELTA_SHAS[s] for s in SEEDS_3},
                "UNION6_VARIED_W": {f"s{s}": EXPECTED_W_DELTA_SHAS[s] for s in SEEDS_3},
                "P1_SPEC4_BROAD": {f"s{s}": EXPECTED_P1_DELTA_SHAS[s] for s in SEEDS_3},
                "M2_SPEC4": {f"s{s}": EXPECTED_M2_DELTA_SHAS[s] for s in SEEDS_3},
                "UNION6_C67_ro": {f"s{s}": EXPECTED_U6_C67_DELTA_SHAS[s] for s in SEEDS_3},
            },
        },
        "parity_and_controls": {
            "apply_dq_dict_exact_max_diff": max_apply_diff,
            "item_v_exact_parity_vs_d38dfb45_and_6b63e9d1": True,
            "zero_control_post_diff": z_post_diff,
            "weak8_subset_480_parity_vs_committed_10880": synth_parity,
            "all_15_saved_deltas_untouched_post_run": True,
        },
        "labels_2100pt": labels,
        "referee_scorecard_2100pt": referee,
        "part1_leave_one_head_out": part1_results,
        "part1_chat50_fp32_l15_tail": chat50_block,
        "part2_p1_identity_check": p1_id,
        "part2_p1_spec4_broad_item_v": part2_p1_v,
        "part2_companion_union6_c67f00ed_item_v_report_only": part2_u6c67_v,
        "part2_weak8_subset_companion": part2_weak8_comp,
        "part2_2x2_heads_by_data_summary": two_by_two,
        "untouched_item_v_summary": {
            fm: {
                sk: {
                    "n": int(cix_v[sk].size),
                    "acc_top1": round(float((unt_v[fm]["top1"][cix_v[sk]] == v_ans[cix_v[sk]]).mean()), 6),
                    "acc_d10": round(float((unt_v[fm]["d10_top1"][cix_v[sk]] == v_ans[cix_v[sk]]).mean()), 6),
                }
                for sk in skeys_v
            }
            for fm in ("primary", "raw")
        },
        "env": {"python": platform.python_version()},
        "post_unload_vram_mb": resid_mb,
        "elapsed_sec": round(time.time() - t0, 2),
        "script_sha256": old_s2.sha256_file(Path(__file__)),
    }
    rep_str = json.dumps(report, allow_nan=False)
    _assert_no_privacy_leak(rep_str, "item_x_report")
    old_s2.atomic_write_json(rep_path, report)
    rsha = old_s2.sha256_file(rep_path)
    print(
        f"\n[DONE ITEM X] {rep_path.name} ({rep_path.stat().st_size} B, SHA={rsha}) in {report['elapsed_sec']:.1f}s | "
        f"X_RAW_S3_HEAD={labels['X_RAW_S3_HEAD']} (qual={labels['X_RAW_S3_HEAD_qualifying_heads']}) | "
        f"best_raw_s3=-{best_sel['best_head_primary']} ({best_sel['max_mean_raw_s3_gain']:+.4f}) | "
        f"P1 pri_S3={p1_pri_s3_hits/480:.4f} raw_S3={p1_raw_s3_hits/480:.4f} X_SCOPE_FROM_HEADS={labels['X_SCOPE_FROM_HEADS']} | "
        f"ref={referee['score_str']} | post_vram={resid_mb:.2f} MB",
        flush=True,
    )


def main() -> None:
    ap = argparse.ArgumentParser(description="Item X: per-head removal + P1 2x2 heads x data split.")
    ap.add_argument("--mode", choices=("self_test", "run"), required=True)
    ap.add_argument("--report-path", default=None)
    args = ap.parse_args()
    if args.mode == "self_test":
        mode_self_test()
    else:
        mode_run(args)


if __name__ == "__main__":
    main()
