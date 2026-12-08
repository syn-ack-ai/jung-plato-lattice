#!/usr/bin/env python3
"""21:30 PT UNION6_BROAD: 3 seeds on UNION6 (6 heads, 2x params) trained on BROAD_9600.

Implements AUTHOR'S NOTE 2026-12-07 21:30 PT & 22:16 PT (`UNION6_BROAD`, 3 seeds 101/102/103):
  - Capability candidate (3,932,160 trainable params = 2x vs 3-head arms; NOT a parameter-
    matched specificity test).
  - Heads: S_HEAD_TOP3 (L24H7, L24H3, L15H1) + CHAT_OWN (L29H1, L27H7, L29H5).
  - Frozen recipe: mu = 2000.0 strictly SUMMED across all 6 heads (never averaged), 500 steps
    (plus step-100 snapshot saved per seed), lambda_kl = 0.0, BROAD_9600 mix
    (rng_seed = v0935.SEED_TRAIN_BASE_BROAD + s).
  - Protection pool (REUSES cached `shead_kfac_ext_L15_18_20_21_24_27_29.pt`, M=2, seed=20262641,
    max_rel=0.0 vs `shead_kfac_all.pt`, 3,168 pos = 2,048 fluency + all 14 X_struct cells 1,120 pos):
    exact same X_struct rule as PROTECTED_BROAD (115e7b5) — asserts 0 overlap between X_struct
    and ADDED_1600 (`0` items dropped; all 14 cells kept per 22:16 PT build rule).
  - Held-out read: `c2:alias_chain:A` and `c2:alias_chain:B` ONLY (`func_arg_binding`,
    `entity_in_box`, `list_indexing`, `dict_lookup` are TRAINED in BROAD_9600).
  - Reports all 4 prompt forms (primary, q_near, raw, free), per-cell accuracy, paired
    bootstrap (disjoint boot_seed = 20262700), 7-class alias_chain errors, eager line-level
    delta_alpha, PRIMARY true IEEE fp32 L15-tail chat50 KL & teacher-forced fp32 id48
    (allow_tf32=False, exact 89851fa protocol on all 3 seeds + s101 step 100), dWT2 with BOS
    (plus without BOS descriptive), cost bars, sub-delta cosines vs UNION6 (65cf5d5),
    PROTECTED_BROAD (115e7b5), and S_HEAD_TOP3 (3002729).
  - Scores blind 21:30 PT referee predictions & records G3 primary candidate selection
    (`UNION6_BROAD` if 0 missed cost bars, else `UNION6` fallback).

Exploratory open-book capability run only (0 paper/ diffs; zero raw prompt/reply text stored).
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import os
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
import run_exploratory_gemma4_e2b_it_alias_line_swap_cuda as sw_mod  # noqa: E402
import run_exploratory_gemma4_e2b_it_step0b_and_m2b_qnear_cuda as s0b_mod  # noqa: E402
import run_exploratory_gemma4_e2b_it_shead_followups_cuda as fu_mod  # noqa: E402
import run_exploratory_gemma4_e2b_it_step4_m4_testa_cuda as s4_mod  # noqa: E402
import run_exploratory_gemma4_e2b_it_testb_replay_fisher_cuda as tb_mod  # noqa: E402
import run_exploratory_gemma4_e2b_it_testc_kfac_cuda as tc_mod  # noqa: E402
import run_exploratory_gemma4_e2b_it_testd_d0_curvature_cuda as d0_mod  # noqa: E402
import run_exploratory_gemma4_e2b_it_wt2_pos_split_and_boot_cuda as qc_mod  # noqa: E402
import run_exploratory_gemma4_e2b_repair_pilot_cuda as gp_mod  # noqa: E402

REV_E2B_IT = g1_mod.REV_E2B_IT
PAD_ID = g1_mod.PAD_ID
BOS_ID = g1_mod.BOS_ID
EVAL_SCHEMA_VERSION = "gemma4_e2b_it_union6_broad_v1"

GROUP_NAME = "UNION6_BROAD"
SEEDS: tuple[int, int, int] = (101, 102, 103)
TOP3: tuple[tuple[int, int], ...] = ((24, 7), (24, 3), (15, 1))
CHAT_OWN: tuple[tuple[int, int], ...] = ((29, 1), (27, 7), (29, 5))
UNION6: tuple[tuple[int, int], ...] = TOP3 + CHAT_OWN
TOUCHED_LAYERS: tuple[int, ...] = (15, 24, 27, 29)
EXPECTED_N_PARAMS = 3932160
FROZEN_MU = 2000.0
FROZEN_STEPS = 500
EARLY_STEP = 100
COMMON_FP32_START_LAYER = 15

TABLE_2_CELLS: tuple[str, str] = ("s3a:table_rows_not_recent", "s3a:table_rows_recent")
STRICT_HELDOUT_2: tuple[str, str] = ("c2:alias_chain:A", "c2:alias_chain:B")
BOOT_4_CELLS: tuple[str, ...] = ("c2:alias_chain:A", "c2:alias_chain:B", "c2:func_arg_binding:A", "c2:func_arg_binding:B")

# Disjoint bootstrap seed strictly above prior max used (20262693 in NOASSIGN_RENORM_s101)
SEED_UNION6_BROAD_BOOT = 20262700

EXPECTED_STEP2_SHA = fu_mod.EXPECTED_STEP2_SHA
EXPECTED_PB_SHA = fu_mod.EXPECTED_PB_SHA
EXPECTED_SHEAD_ARM_SHA = fu_mod.EXPECTED_SHEAD_ARM_SHA
EXPECTED_UNION6_SHA = "508da3cb830ff1c8c0313679a9c0eb1617096a302403ed30a7f963361ef396be"
EXPECTED_EXT_KFAC_SHA = "93e324f126fcb9cb4b2b5a56b63c81f55176dd09aca75e54422af774d3910fab"
EXPECTED_XSTRUCT_FULL_SHA = fu_mod.EXPECTED_XSTRUCT_FULL_SHA
EXPECTED_BROAD_MIX_SHA = "db2b515d6bba012c9dda29051da7ad60f90f9aa864d5d1290b6dfa612296cb2b"
EXPECTED_CHAT50_FP32_SHA = "1e19f29f8bb208244218f0454eea84a9d0511b9b4326b2dd1ad7fe9ef34a64eb"


def default_v4_dir() -> Path:
    return SCRIPT_DIR.parent / "v4_reasoning_unlock"


def default_out_dir() -> Path:
    return Path.home() / "systemone/saved_livesync_ckpts/gemma4_e2b_it_union6_broad"


def default_report_path() -> Path:
    return default_v4_dir() / "exploratory_gemma4_e2b_it_union6_broad_report.json"


def score_referee_union6_broad(
    fab_b_mean: float,
    ac_a_mean: float,
    ac_b_seeds: list[float],
    unt_ac_b: float,
    w8_mean: float,
    n_missed_bars: int,
    missed_labels: list[str],
) -> dict[str, Any]:
    """Score locked blind 21:30 PT UNION6_BROAD referee predictions (primary, 3-seed mean unless noted)."""
    ac_b_drops = [round(unt_ac_b - x, 6) for x in ac_b_seeds]
    ok_fab = fab_b_mean >= 0.93 - 1e-12
    ok_aca = ac_a_mean >= 0.70 - 1e-12
    ok_acb_3of3 = len(ac_b_drops) == 3 and all(d < 0.10 - 1e-12 for d in ac_b_drops)
    ok_w8 = w8_mean >= 0.95 - 1e-12
    ok_bars = int(n_missed_bars) == 0
    checks = {
        "fabB_trained_ge_0p93": {"match": bool(ok_fab), "observed": round(fab_b_mean, 5)},
        "acA_heldout_ge_0p70": {"match": bool(ok_aca), "observed": round(ac_a_mean, 5)},
        "acB_heldout_raw_drop_lt_0p10_all_3_seeds": {
            "match": bool(ok_acb_3of3),
            "untouched": round(unt_ac_b, 5),
            "seeds": [round(x, 5) for x in ac_b_seeds],
            "raw_drops": ac_b_drops,
            "n_seeds_lt_0p10": int(sum(d < 0.10 - 1e-12 for d in ac_b_drops)),
        },
        "WEAK_8_ge_0p95": {"match": bool(ok_w8), "observed": round(w8_mean, 6)},
        "zero_missed_cost_bars": {"match": bool(ok_bars), "n_missed": int(n_missed_bars), "missed_labels": list(missed_labels)},
    }
    n_hit = sum(1 for v in checks.values() if v["match"])
    return {
        "g3_primary_candidate_selected": "UNION6_BROAD" if ok_bars else "UNION6_FALLBACK",
        "g3_selection_rule": "AUTHOR'S NOTE 2026-12-07 21:30 PT: UNION6_BROAD if 0 missed cost bars, else UNION6 fallback",
        "referee_prediction": {
            "status": "BLIND_BEFORE_PREREG_AND_RUN",
            "authority": "AUTHOR'S NOTE 2026-12-07 21:30 PT (UNION6_BROAD, locked at 2ce067b)",
            "n_matched": int(n_hit),
            "n_total": 5,
            "overall_match": bool(n_hit == 5),
            "checks": checks,
        },
    }


def compute_cosines_f64(out_dir: Path, seeds: tuple[int, ...]) -> dict[str, Any]:
    """Float64 delta cosines vs UNION6 (65cf5d5, full 6 + TOP3 + CHAT_OWN + per-head),
    plus CHAT_OWN subset vs PROTECTED_BROAD (115e7b5) and TOP3 subset vs S_HEAD_TOP3 (3002729)."""
    import torch

    ck_root = Path.home() / "systemone/saved_livesync_ckpts"

    def _cos(d1: dict[str, Any], d2: dict[str, Any], hlist: tuple[tuple[int, int], ...]) -> dict[str, Any]:
        v1s, v2s, ph = [], [], {}
        for l, h in hlist:
            k = f"{l}:{h}"
            a = d1[k].detach().to(torch.float64).reshape(-1)
            b = d2[k].detach().to(torch.float64).reshape(-1)
            ph[f"L{l}H{h}"] = round(float(torch.dot(a, b) / (a.norm() * b.norm())), 6)
            v1s.append(a); v2s.append(b)
        ca = torch.cat(v1s); cb = torch.cat(v2s)
        return {"combined": round(float(torch.dot(ca, cb) / (ca.norm() * cb.norm())), 6), "per_head": ph}

    vs_u6_all, vs_u6_t3, vs_u6_co, vs_pb_co, vs_t3_solo = {}, {}, {}, {}, {}
    sub_l2 = {}
    for s in seeds:
        dub = torch.load(out_dir / f"delta_{GROUP_NAME}_s{s}.pt", map_location="cpu", weights_only=True)["dq"]
        du6 = torch.load(ck_root / f"gemma4_e2b_it_union6/delta_UNION6_s{s}.pt", map_location="cpu", weights_only=True)["dq"]
        dpb = torch.load(ck_root / f"gemma4_e2b_it_protected_broad/delta_PROTECTED_BROAD_s{s}.pt", map_location="cpu", weights_only=True)["dq"]
        dt3 = torch.load(ck_root / f"gemma4_e2b_it_shead_arm/delta_S_HEAD_TOP3_s{s}.pt", map_location="cpu", weights_only=True)["dq"]
        vs_u6_all[f"s{s}"] = _cos(dub, du6, UNION6)
        vs_u6_t3[f"s{s}"] = _cos(dub, du6, TOP3)
        vs_u6_co[f"s{s}"] = _cos(dub, du6, CHAT_OWN)
        vs_pb_co[f"s{s}"] = _cos(dub, dpb, CHAT_OWN)
        vs_t3_solo[f"s{s}"] = _cos(dub, dt3, TOP3)
        sub_l2[f"s{s}"] = {
            "full_6_l2": round(math.sqrt(sum(float(dub[f"{l}:{h}"].double().pow(2).sum().item()) for l, h in UNION6)), 5),
            "top3_sub_l2": round(math.sqrt(sum(float(dub[f"{l}:{h}"].double().pow(2).sum().item()) for l, h in TOP3)), 5),
            "chat_own_sub_l2": round(math.sqrt(sum(float(dub[f"{l}:{h}"].double().pow(2).sum().item()) for l, h in CHAT_OWN)), 5),
        }

    def _agg(m: dict[str, Any]) -> dict[str, Any]:
        return {"mean_combined": round(float(np.mean([m[f"s{s}"]["combined"] for s in seeds])), 6), "per_seed": m}

    return {
        "vs_UNION6_full6": _agg(vs_u6_all),
        "vs_UNION6_top3_subset": _agg(vs_u6_t3),
        "vs_UNION6_chat_own_subset": _agg(vs_u6_co),
        "chat_own_subset_vs_PROTECTED_BROAD": _agg(vs_pb_co),
        "top3_subset_vs_S_HEAD_TOP3": _agg(vs_t3_solo),
        "subset_l2": {
            "top3_sub_l2_mean": round(float(np.mean([sub_l2[f"s{s}"]["top3_sub_l2"] for s in seeds])), 5),
            "chat_own_sub_l2_mean": round(float(np.mean([sub_l2[f"s{s}"]["chat_own_sub_l2"] for s in seeds])), 5),
            "per_seed": sub_l2,
        },
    }


def mode_self_test() -> None:
    # 1. Disjoint seed check
    assert SEED_UNION6_BROAD_BOOT not in set(range(20262641, 20262699))

    # 2. Head set & parameter geometry check
    assert len(UNION6) == 6 and len(set(UNION6)) == 6
    assert set(TOP3).isdisjoint(set(CHAT_OWN))

    # 3. Blind 21:30 PT scorer unit checks (incl. 3/3 seed ac:B strict < 0.10 boundary!)
    s_ok = score_referee_union6_broad(0.98, 0.75, [0.72, 0.70, 0.67], 0.7625, 0.965, 0, [])
    assert s_ok["g3_primary_candidate_selected"] == "UNION6_BROAD"
    assert s_ok["referee_prediction"]["overall_match"] is True and s_ok["referee_prediction"]["n_matched"] == 5
    s_bad_acb = score_referee_union6_broad(0.98, 0.75, [0.72, 0.70, 0.6625], 0.7625, 0.965, 0, [])
    assert s_bad_acb["referee_prediction"]["checks"]["acB_heldout_raw_drop_lt_0p10_all_3_seeds"]["match"] is False
    s_fb = score_referee_union6_broad(0.98, 0.75, [0.72, 0.70, 0.65], 0.7625, 0.965, 1, ["c2:alias_chain:B(stay_out_8)"])
    assert s_fb["g3_primary_candidate_selected"] == "UNION6_FALLBACK" and s_fb["referee_prediction"]["n_matched"] == 3

    # 4. Upstream report SHAs, cached K-FAC SHA, chat50 SHA, & all comparison checkpoints
    v4 = default_v4_dir()
    assert old_s2.sha256_file(v4 / "exploratory_gemma4_e2b_it_g2_step2_v0935_report.json") == EXPECTED_STEP2_SHA
    assert old_s2.sha256_file(v4 / "exploratory_gemma4_e2b_it_protected_broad_report.json") == EXPECTED_PB_SHA
    assert old_s2.sha256_file(v4 / "exploratory_gemma4_e2b_it_shead_arm_report.json") == EXPECTED_SHEAD_ARM_SHA
    assert old_s2.sha256_file(v4 / "exploratory_gemma4_e2b_it_union6_report.json") == EXPECTED_UNION6_SHA
    assert old_s2.sha256_file(v4 / "exploratory_gemma4_e2b_it_chat50_fp32_report.json") == EXPECTED_CHAT50_FP32_SHA
    assert old_s2.sha256_file(v0935.default_chat50_path()) == v0935.EXPECTED_CHAT50_SHA
    ext_kp = fu_mod.default_ext_kfac_path()
    assert old_s2.sha256_file(ext_kp) == EXPECTED_EXT_KFAC_SHA
    ck_root = Path.home() / "systemone/saved_livesync_ckpts"
    for s in SEEDS:
        assert (ck_root / f"gemma4_e2b_it_union6/delta_UNION6_s{s}.pt").is_file()
        assert (ck_root / f"gemma4_e2b_it_protected_broad/delta_PROTECTED_BROAD_s{s}.pt").is_file()
        assert (ck_root / f"gemma4_e2b_it_shead_arm/delta_S_HEAD_TOP3_s{s}.pt").is_file()
    assert (v0935.default_out_dir() / "eval_chat_alone.json").is_file()
    assert (v0935.default_out_dir() / "preds_chat_alone_pri.npy").is_file()

    with tempfile.TemporaryDirectory() as td:
        tp = Path(td) / "r.json"
        old_s2.atomic_write_json(tp, {"ok": True, "s": s_ok})
        assert json.loads(tp.read_text(encoding="utf-8"))["ok"] is True

    print("SELF_TEST_OK: all 4 unit checks passed (seed, heads, 21:30 PT scorer, upstream SHAs & 9 comparison ckpts).")


def mode_run(args: argparse.Namespace) -> None:
    import torch
    from transformers import AutoTokenizer

    t0 = time.time()
    assert torch.cuda.is_available()
    v4 = default_v4_dir()
    out_dir = default_out_dir()
    out_dir.mkdir(parents=True, exist_ok=True)
    rep_path = Path(args.report_path) if args.report_path else default_report_path()

    # Verify all upstream SHAs before loading model
    assert old_s2.sha256_file(v4 / "exploratory_gemma4_e2b_it_g2_step2_v0935_report.json") == EXPECTED_STEP2_SHA
    assert old_s2.sha256_file(v4 / "exploratory_gemma4_e2b_it_protected_broad_report.json") == EXPECTED_PB_SHA
    assert old_s2.sha256_file(v4 / "exploratory_gemma4_e2b_it_shead_arm_report.json") == EXPECTED_SHEAD_ARM_SHA
    assert old_s2.sha256_file(v4 / "exploratory_gemma4_e2b_it_union6_report.json") == EXPECTED_UNION6_SHA
    assert old_s2.sha256_file(v4 / "exploratory_gemma4_e2b_it_chat50_fp32_report.json") == EXPECTED_CHAT50_FP32_SHA
    ext_kp = fu_mod.default_ext_kfac_path()
    assert old_s2.sha256_file(ext_kp) == EXPECTED_EXT_KFAC_SHA

    snap_it = Path.home() / ".cache/huggingface/hub/models--google--gemma-4-E2B-it/snapshots" / REV_E2B_IT
    gtok = AutoTokenizer.from_pretrained(str(snap_it), local_files_only=True)
    qtok = AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B-Base", local_files_only=True)

    chat_rec = json.loads((v0935.default_out_dir() / "eval_chat_alone.json").read_text(encoding="utf-8"))
    t1_p0 = np.load(v0935.default_out_dir() / "preds_chat_alone_pri.npy").astype(np.int64)
    unt_pri = chat_rec["forms"]["primary"]
    u_wt2_bos = float(chat_rec["wt2_bos_nll"])
    u_wt2_raw = float(chat_rec["wt2_raw_nll"])

    chat50_ids, chat50_sha = c50_mod.build_chat50_prompt_ids(gtok)
    chat50_reqs = list(json.loads(v0935.default_chat50_path().read_text(encoding="utf-8"))["requests"])

    assert g1_mod.format_spec_hashes() == g2s1_mod.EXPECTED_SPEC_HASHES
    records, slice_indices, all_cls, _ = g2s1_mod.build_g1_eval_records(gtok)
    raw_prompts = [gtok.decode(r["ids_raw"][1:], skip_special_tokens=False) for r in records]
    pri_ids = [r["ids_pri"] for r in records]
    raw_ids = [r["ids_raw"] for r in records]
    free_ids = [r["ids_fre"] for r in records]
    qn_ids = [s0b_mod.encode_q_near(gtok, rp) for rp in raw_prompts]
    aux = v0935.build_g1h_metas_and_e2_tables(gtok, records, slice_indices, raw_prompts)
    _, base_cls_map = v0935.summarize_g1h_for_preds(t1_p0, slice_indices, aux["g1h_metas"], gtok, None)

    mix = v0935.build_training_mixes(qtok, gtok, raw_prompts)
    tr_ids = mix["broad_ids"]
    tr_ans = [int(x) for x in mix["broad_ans"]]
    tr_ids_sha = v0935.sha256_id_lists(tr_ids)
    assert tr_ids_sha == EXPECTED_BROAD_MIX_SHA, f"BROAD_9600 sha mismatch: {tr_ids_sha}"
    assert len(tr_ids) == 9600
    d10_tids = mix["d10_tids"]
    d10_set = set(int(x) for x in d10_tids)
    tid_to_digit = {int(tid): str(d) for d, tid in enumerate(d10_tids)}

    # Verify exact 0 overlap between full 14-cell X_struct (1120 items) and ADDED_1600 / BROAD_9600 (PROTECTED_BROAD rule!)
    excl_xs_eval = set(raw_prompts)
    excl_xs_broad = set(raw_prompts) | {str(x["prompt"]) for x in mix["broad_items"]}
    xs_ids, xs_tags, _ = tb_mod.build_fresh_xstruct_nontest(gtok, excl_xs_eval)
    xs_ids_b, _, _ = tb_mod.build_fresh_xstruct_nontest(gtok, excl_xs_broad)
    assert v0935.sha256_id_lists(xs_ids) == EXPECTED_XSTRUCT_FULL_SHA
    assert v0935.sha256_id_lists(xs_ids_b) == EXPECTED_XSTRUCT_FULL_SHA, "BROAD exclusion changed X_struct!"
    nc_set = {tuple(x) for x in mix["nc_ids"]}
    added_1600_set = {tuple(x) for x in tr_ids if tuple(x) not in nc_set}
    xs_set = {tuple(x) for x in xs_ids}
    n_overlap_added1600 = len(xs_set & added_1600_set)
    n_overlap_broad_all = len(xs_set & {tuple(x) for x in tr_ids})
    assert n_overlap_added1600 == 0 and n_overlap_broad_all == 0, (n_overlap_added1600, n_overlap_broad_all)
    n_unique_xs_cells = len(set(xs_tags))
    assert n_unique_xs_cells == 14 and len(xs_ids) == 1120
    del excl_xs_eval, excl_xs_broad, xs_ids, xs_ids_b, xs_tags, nc_set, added_1600_set, xs_set, mix
    print(f"[{GROUP_NAME}] BROAD_9600 n=9600 sha={tr_ids_sha[:12]} | X_struct 14 cells (1120 items): overlap_vs_ADDED_1600=0, overlap_vs_BROAD_9600=0 -> 0 dropped!", flush=True)

    # Load cached extended K-FAC (reused strictly unchanged from 3ec1c08 / 65cf5d5!)
    ext_ck = torch.load(ext_kp, map_location="cpu", weights_only=True)
    ext_meta = json.loads(ext_ck["meta_json"])
    A_map_cpu = {li: ext_ck["A_all"][str(li)].clone() for li in TOUCHED_LAYERS}
    G_map_cpu = {(l, h): ext_ck["G_all"][f"{l}:{h}"].clone() for l, h in UNION6}
    del ext_ck
    psd_audit = {
        "A": {f"L{li}": tc_mod.check_sym_psd(A_map_cpu[li], f"A[{li}]") for li in TOUCHED_LAYERS},
        "G": {f"L{l}H{h}": tc_mod.check_sym_psd(G_map_cpu[(l, h)], f"G[{l}:{h}]") for l, h in UNION6},
    }

    dd = gp_mod.default_data_dir()
    _, kl_dv_raw, kl_dv_tpl, _ = old_s2.build_mixed_kl_pool(
        dd / "live_sync_frames_pack.npz", qtok, gtok,
        gp_mod.KL_POOL_TRAIN_N, gp_mod.KL_DEV_N, gp_mod.KL_MAX_LEN,
        gp_mod.SEED_KL_SAMPLE, v0935.SEED_KL_SPLIT, chat50_reqs,
    )
    del qtok
    wt2_lines = json.loads((dd / "wikitext2_raw_test.json").read_text(encoding="utf-8"))
    wt2_all = gtok.encode("\n\n".join(x for x in wt2_lines if str(x).strip()), add_special_tokens=False)
    wt2_raw = [wt2_all[i : i + gp_mod.WT2_SEQ_LEN] for i in range(0, min(len(wt2_all) - gp_mod.WT2_SEQ_LEN, gp_mod.WT2_MAX_CHUNKS * gp_mod.WT2_SEQ_LEN), gp_mod.WT2_SEQ_LEN)]
    wt2_bos = [[BOS_ID] + ch[:-1] for ch in wt2_raw]

    ans_arr = np.asarray([r["ans_tid"] for r in records], dtype=np.int64)
    cmp_arr = np.asarray([r["comp_tid"] for r in records], dtype=np.int64)
    mid_arr = np.asarray([r["mid_tid"] for r in records], dtype=np.int64)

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
            out[f"{dt}:all_1280"] = {k: round(float(np.mean([out[c][k] for c in ks])), 5) for k in ("acc", "said_comp", "said_other")}
        return out

    def _sum_free(replies: list[str]) -> tuple[dict[str, Any], str]:
        hr = hashlib.sha256()
        for rp in replies:
            hr.update(rp.encode("utf-8", errors="replace") + b"\x00")
        out: dict[str, Any] = {}
        for sn, idxs in slice_indices.items():
            n = len(idxs)
            is_d = records[idxs[0]]["is_digit"]
            ca = cc = cm = cn_ = 0
            for i in idxs:
                rr = records[i]
                tg = g1_mod.score_free_digit(replies[i], rr["ans_str"], rr["comp_str"], rr["mid_str"]) if is_d else g1_mod.score_free_word(replies[i], rr["ans_str"], rr["comp_str"], rr["classes_str"])
                if tg == "ans": ca += 1
                elif tg == "comp": cc += 1
                elif tg == "mid": cm += 1
                elif tg in ("no_number", "no_match"): cn_ += 1
            rec: dict[str, Any] = {"acc": round(ca / n, 5), "said_comp": round(cc / n, 5), "said_other": round((n - ca - cc) / n, 5), "no_parse_rate": round(cn_ / n, 5)}
            if records[idxs[0]]["mid_str"] is not None:
                rec["said_mid"] = round(cm / n, 5)
            out[sn] = rec
        for dt in ("s2a", "s3a", "lk2_fresh", "lk3_fresh"):
            ks = [k for k in slice_indices if k.startswith(f"{dt}:")]
            out[f"{dt}:all_1280"] = {k: round(float(np.mean([out[c][k] for c in ks])), 5) for k in ("acc", "said_comp", "said_other", "no_parse_rate")}
        return out, hr.hexdigest()

    # Load SINGLE GPU model
    print(f"[MODEL] Loading google/gemma-4-E2B-it@{REV_E2B_IT[:12]}...", flush=True)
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

    dev_ref_raw = old_s2.build_local_dev_ref_cache(lm, W_lm, softcap, kl_dv_raw, PAD_ID, dev, batch_size=4)
    dev_ref_tpl = old_s2.build_local_dev_ref_cache(lm, W_lm, softcap, kl_dv_tpl, PAD_ID, dev, batch_size=4)
    cc_0, ref_chat_cache = g2s1_mod.eval_chat_cost_50(model, lm, W_lm, softcap, gtok, chat50_ids, dev, None)
    assert cc_0["replies_sha256"] == chat_rec["chat_cost_50"]["replies_sha256"]

    recs_100: list[dict[str, Any]] = []
    recs_500: list[dict[str, Any]] = []
    delta_paths_500: dict[int, Path] = {}
    delta_paths_100: dict[int, Path] = {}

    for s in SEEDS:
        an = f"{GROUP_NAME}_s{s}"
        rng_seed = int(v0935.SEED_TRAIN_BASE_BROAD + s)
        dp100 = out_dir / f"delta_{an}_step100.pt"
        dp500 = out_dir / f"delta_{an}.pt"
        delta_paths_100[s] = dp100
        delta_paths_500[s] = dp500

        print(f"\n=== [TRAIN {an}] BROAD_9600 rng_seed={rng_seed} mu={FROZEN_MU} (SUMMED over 6 heads) ===", flush=True)
        ts0 = time.time()
        tm100, tm500 = fu_mod.train_one_kfac_delta_general(
            an, GROUP_NAME, s, UNION6, EXPECTED_N_PARAMS, tr_ids, tr_ans,
            A_map_cpu, G_map_cpu, FROZEN_MU, FROZEN_STEPS, EARLY_STEP,
            lm, W_lm, sc_val, orig_snap, dp100, dp500, rng_seed, dev,
        )
        dsha500 = old_s2.sha256_file(dp500)

        # Quick step-100 eval (primary, raw, q_near, WT2)
        old_s2.apply_gemma_delta_any_hd(lm, orig_snap, dp100)
        iv100 = old_s2.verify_untargeted_rows_exact_any_hd(lm, orig_snap, list(UNION6))
        assert iv100["untargeted_q_o_and_donor_k_exact_match"] is True
        t1p_100, _ = gp_mod.eval_fp32_readout_batched(lm, W_lm, softcap, pri_ids, PAD_ID, all_cls, batch_size=32)
        t1r_100, _ = gp_mod.eval_fp32_readout_batched(lm, W_lm, softcap, raw_ids, PAD_ID, all_cls, batch_size=32)
        t1q_100, _ = gp_mod.eval_fp32_readout_batched(lm, W_lm, softcap, qn_ids, PAD_ID, all_cls, batch_size=32)
        wb_100 = float(gp_mod.eval_wt2_nll_gemma(lm, W_lm, softcap, wt2_bos, 64))
        wr_100 = float(gp_mod.eval_wt2_nll_gemma(lm, W_lm, softcap, wt2_raw, 64))
        old_s2.restore_q_weights_any_hd(lm, orig_snap)
        sc_p100, sc_r100, sc_q100 = _sum_st(t1p_100), _sum_st(t1r_100), _sum_st(t1q_100)
        a100 = v0935.compute_aggregates(sc_p100)
        r100 = {
            "seed": s, "step": EARLY_STEP, "delta_l2": tm100["delta_l2"],
            "fisher_pen_all": tm100["final_fisher_pen_all"],
            "d_wt2_bos_nll": round(wb_100 - u_wt2_bos, 6),
            "d_wt2_raw_nll": round(wr_100 - u_wt2_raw, 6),
            "forms": {"primary": sc_p100, "raw": sc_r100, "q_near": sc_q100},
        }
        recs_100.append(r100)
        print(
            f"  [EVAL100 {an}] W8={a100['WEAK_8']:.4f} W6={a100['WEAK_6']:.4f} "
            f"tbl2={0.5*(sc_p100[TABLE_2_CELLS[0]]['acc']+sc_p100[TABLE_2_CELLS[1]]['acc']):.3f} "
            f"sV1={sc_p100['scope_V1:py_nocmt']['acc']:.3f} acA={sc_p100['c2:alias_chain:A']['acc']:.3f} "
            f"acB={sc_p100['c2:alias_chain:B']['acc']:.3f} fabB(tr)={sc_p100['c2:func_arg_binding:B']['acc']:.3f} "
            f"dWTb={wb_100-u_wt2_bos:+.6f}",
            flush=True,
        )

        # Full step-500 4-form eval (primary, raw, q_near, free) + E2 + G1h + WT2 + devKL + legacy bf16 chat50 (retired column for schema parity)
        ai = old_s2.apply_gemma_delta_any_hd(lm, orig_snap, dp500)
        iv = old_s2.verify_untargeted_rows_exact_any_hd(lm, orig_snap, list(UNION6))
        assert iv["untargeted_q_o_and_donor_k_exact_match"] is True
        t1_p, _ = gp_mod.eval_fp32_readout_batched(lm, W_lm, softcap, pri_ids, PAD_ID, all_cls, batch_size=32)
        t1_r, _ = gp_mod.eval_fp32_readout_batched(lm, W_lm, softcap, raw_ids, PAD_ID, all_cls, batch_size=32)
        t1_q, _ = gp_mod.eval_fp32_readout_batched(lm, W_lm, softcap, qn_ids, PAD_ID, all_cls, batch_size=32)
        sc_p, sc_r, sc_q = _sum_st(t1_p), _sum_st(t1_r), _sum_st(t1_q)
        rep_f = g1_mod.batch_greedy_generate_gemma(model, gtok, free_ids, max_new_tokens=16, batch_size=64, device=dev)
        sc_f, fre_sha = _sum_free(rep_f)
        del rep_f
        e2_r: dict[str, Any] = {}
        for ek, ed in aux["e2_cells"].items():
            at = np.asarray(ed["ans_tids"], dtype=np.int64); ct = np.asarray(ed["comp_tids"], dtype=np.int64)
            e2_r[ek] = {}
            for fm, ik in (("primary", "ids_pri"), ("raw", "ids_raw"), ("q_near", "ids_q_near")):
                t1, _ = gp_mod.eval_fp32_readout_batched(lm, W_lm, softcap, ed[ik], PAD_ID, d10_tids, batch_size=32)
                e2_r[ek][fm] = {"acc": round(float((t1 == at).mean()), 5), "said_comp": round(float((t1 == ct).mean()), 5), "non_digit": round(float(np.mean([int(x) not in d10_set for x in t1])), 5)}
        w_raw = float(gp_mod.eval_wt2_nll_gemma(lm, W_lm, softcap, wt2_raw, 64))
        w_bos = float(gp_mod.eval_wt2_nll_gemma(lm, W_lm, softcap, wt2_bos, 64))
        dk_r = old_s2.eval_dev_kl_gemma(lm, W_lm, softcap, dev_ref_raw, dev)
        dk_t = old_s2.eval_dev_kl_gemma(lm, W_lm, softcap, dev_ref_tpl, dev)
        cc_r_leg, _ = g2s1_mod.eval_chat_cost_50(model, lm, W_lm, softcap, gtok, chat50_ids, dev, ref_chat_cache)
        g1h_r, _ = v0935.summarize_g1h_for_preds(t1_p, slice_indices, aux["g1h_metas"], gtok, base_cls_map)
        old_s2.restore_q_weights_any_hd(lm, orig_snap)

        pp500 = out_dir / f"preds_{an}_pri.npy"
        np.save(out_dir / f"preds_{an}_pri.tmp.npy", t1_p.astype(np.uint32))
        os.replace(out_dir / f"preds_{an}_pri.tmp.npy", pp500)

        rec500 = {
            "schema_version": EVAL_SCHEMA_VERSION, "arm": an, "group": GROUP_NAME, "seed": s, "step": FROZEN_STEPS,
            "heads": [f"L{l}H{h}" for l, h in UNION6], "delta_l2": tm500["delta_l2"], "delta_sha256": dsha500,
            "train_meta": tm500, "apply_info": ai, "invariance": iv,
            "wt2_bos_nll": round(w_bos, 6), "d_wt2_bos_nll": round(w_bos - u_wt2_bos, 6),
            "wt2_raw_nll": round(w_raw, 6), "d_wt2_raw_nll": round(w_raw - u_wt2_raw, 6),
            "dev_kl_raw_bos": round(dk_r, 6), "dev_kl_template": round(dk_t, 6),
            "chat_cost_50": cc_r_leg,  # legacy bf16 column kept for tc_mod schema parity (retired below 1e-3; see fp32 primary!)
            "free_replies_sha256": fre_sha,
            "e2_tables": e2_r, "g1h_primary": g1h_r,
            "forms": {"primary": sc_p, "raw": sc_r, "free": sc_f, "q_near": sc_q},
        }
        old_s2.atomic_write_json(out_dir / f"eval_{an}.json", rec500)
        recs_500.append(rec500)
        a500 = v0935.compute_aggregates(sc_p)
        a500_f = v0935.compute_aggregates(sc_f)
        print(
            f"  [EVAL500 {an}] W8={a500['WEAK_8']:.4f} freeW8={a500_f['WEAK_8']:.4f} "
            f"tbl2={0.5*(sc_p[TABLE_2_CELLS[0]]['acc']+sc_p[TABLE_2_CELLS[1]]['acc']):.3f} "
            f"sV1={sc_p['scope_V1:py_nocmt']['acc']:.3f} acA(HO)={sc_p['c2:alias_chain:A']['acc']:.3f} "
            f"acB(HO)={sc_p['c2:alias_chain:B']['acc']:.3f} fabB(tr)={sc_p['c2:func_arg_binding:B']['acc']:.3f} "
            f"eibB(tr)={sc_p['c2:entity_in_box:B']['acc']:.3f} dWTb={w_bos-u_wt2_bos:+.6f} L2={tm500['delta_l2']:.3f} [{time.time()-ts0:.1f}s]",
            flush=True,
        )

    # Eager alias_chain:A/B line-level delta_alpha across all 3 seeds (step 500)
    print("\n[EAGER ATT] Extracting alias_chain:A/B line-level delta_alpha across 3 seeds...", flush=True)
    gp_mod.set_gemma_attn_impl(model, "eager")
    eval_ac_ids = {fm: [pri_ids[i] for i in slice_indices[f"c2:alias_chain:{fm}"]] for fm in ("A", "B")}
    eval_ac_rpos = {
        fm: [s4_mod.locate_alias_chain_line_tokens(gtok, pri_ids[i], s4_mod.parse_alias_chain(raw_prompts[i], fm, str(records[i]["ans_str"]), str(records[i]["comp_str"]))) for i in slice_indices[f"c2:alias_chain:{fm}"]]
        for fm in ("A", "B")
    }
    unt_att = {fm: sw_mod._extract_eager_att_by_role_and_slot(lm, layers, eval_ac_ids[fm], eval_ac_rpos[fm], ("b", "c", "a", "d"), UNION6, dev, batch_size=32, check_softmax_sum=(fm == "A")) for fm in ("A", "B")}
    da_per_seed: dict[str, Any] = {}
    for s in SEEDS:
        old_s2.apply_gemma_delta_any_hd(lm, orig_snap, delta_paths_500[s])
        ed_att = {fm: sw_mod._extract_eager_att_by_role_and_slot(lm, layers, eval_ac_ids[fm], eval_ac_rpos[fm], ("b", "c", "a", "d"), UNION6, dev, batch_size=32) for fm in ("A", "B")}
        da_per_seed[f"s{s}"] = {
            fm: {
                "by_role": {k: round(ed_att[fm]["by_role"][k] - unt_att[fm]["by_role"][k], 5) for k in sw_mod.ALL_SEM_ROLES},
                "by_slot": {k: round(ed_att[fm]["by_slot"][k] - unt_att[fm]["by_slot"][k], 5) for k in ("slot_1", "slot_2", "slot_3", "slot_4")},
            }
            for fm in ("A", "B")
        }
    old_s2.restore_q_weights_any_hd(lm, orig_snap)
    eager_da = {
        "mean": {
            fm: {
                "by_role": {k: round(float(np.mean([da_per_seed[f"s{s}"][fm]["by_role"][k] for s in SEEDS])), 5) for k in sw_mod.ALL_SEM_ROLES},
                "by_slot": {k: round(float(np.mean([da_per_seed[f"s{s}"][fm]["by_slot"][k] for s in SEEDS])), 5) for k in ("slot_1", "slot_2", "slot_3", "slot_4")},
            }
            for fm in ("A", "B")
        },
        "per_seed": da_per_seed,
    }

    # PRIMARY chat fluency read: common L15 IEEE fp32-tail chat50 KL & teacher-forced fp32 id48 (89851fa protocol)
    print(f"\n[FP32 CHAT50] Evaluating all 3 seeds (+ s101 step 100) on shared L{COMMON_FP32_START_LAYER} IEEE fp32 tail (allow_tf32=False)...", flush=True)
    fp32_ctx = c50_mod.build_chat50_fp32_context(
        model, lm, W_lm, sc_val, gtok, chat50_ids, ref_chat_cache,
        TOUCHED_LAYERS, COMMON_FP32_START_LAYER, dev, batch_size=10,
    )
    fp32_meta = dict(fp32_ctx["meta"])
    z_chk = c50_mod.eval_chat50_fp32_cached(fp32_ctx, lm, {}, dev, scale=0.0)
    assert z_chk["mean_kl_first32_full_vocab"] == 0.0 and z_chk["frac_identical_tok_seq_48"] == 1.0
    dq_101_100, _, _ = d0_mod.load_delta_dq(delta_paths_100[101])
    fp32_s101_100 = c50_mod.eval_chat50_fp32_cached(fp32_ctx, lm, dq_101_100, dev, scale=1.0)
    del dq_101_100
    fp32_500_by_seed: dict[str, Any] = {}
    for s in SEEDS:
        dqs, _, _ = d0_mod.load_delta_dq(delta_paths_500[s])
        fp32_500_by_seed[f"s{s}"] = c50_mod.eval_chat50_fp32_cached(fp32_ctx, lm, dqs, dev, scale=1.0)
        del dqs
    c50_mod.release_chat50_fp32_context(fp32_ctx)

    fp32_kls = [float(fp32_500_by_seed[f"s{s}"]["mean_kl_first32_full_vocab"]) for s in SEEDS]
    fp32_kls_r = [float(fp32_500_by_seed[f"s{s}"]["mean_kl_first32_fp32ref_full_vocab"]) for s in SEEDS]
    fp32_id48s = [float(fp32_500_by_seed[f"s{s}"]["frac_identical_tok_seq_48"]) for s in SEEDS]
    fp32_id32s = [float(fp32_500_by_seed[f"s{s}"]["frac_identical_tok_seq_32"]) for s in SEEDS]
    chat50_fp32_summary = {
        "protocol": "common L15 IEEE fp32-tail (allow_tf32=False, exact 89851fa protocol)",
        "common_start_layer": COMMON_FP32_START_LAYER,
        "allow_tf32": False,
        "reference_meta": fp32_meta,
        "step_500_mean_kl_first32_full_vocab": float(f"{float(np.mean(fp32_kls)):.8e}"),
        "step_500_kl_seeds": fp32_kls,
        "step_500_mean_kl_fp32ref_full_vocab": float(f"{float(np.mean(fp32_kls_r)):.8e}"),
        "step_500_kl_fp32ref_seeds": fp32_kls_r,
        "step_500_mean_id48_teacher_forced": round(float(np.mean(fp32_id48s)), 5),
        "step_500_id48_seeds": fp32_id48s,
        "step_500_mean_id32_teacher_forced": round(float(np.mean(fp32_id32s)), 5),
        "step_500_per_seed_full": fp32_500_by_seed,
        "step_100_s101": fp32_s101_100,
    }
    print(f"  [FP32 CHAT50 OK] 3-seed mean kl={chat50_fp32_summary['step_500_mean_kl_first32_full_vocab']:.4e} seeds={[round(x*1e5,3) for x in fp32_kls]}e-5 | id48={chat50_fp32_summary['step_500_mean_id48_teacher_forced']:.3f} {fp32_id48s}", flush=True)

    # Full GPU unload & assert < 128 MB residual VRAM
    del orig_snap, dev_ref_raw, dev_ref_tpl, ref_chat_cache, W_lm, lm_head, _norm, layers, lm, model, A_map_cpu, G_map_cpu
    gc.collect(); torch.cuda.empty_cache(); torch.cuda.synchronize()
    resid_mb = round(torch.cuda.memory_allocated() / (1024.0 * 1024.0), 2)
    assert resid_mb < 128.0, f"Residual VRAM {resid_mb} MB >= 128 MB"

    # Summaries, cost bars, 7-class alias_chain, paired bootstrap, cosines, referee scorecard
    unt_aggs = {fm: v0935.compute_aggregates(chat_rec["forms"][fm]) for fm in ("primary", "q_near", "raw", "free")}
    gs500 = fu_mod.summarize_group_any_n(GROUP_NAME, UNION6, recs_500, unt_aggs, u_wt2_bos, u_wt2_raw)
    gs500["mix"] = "BROAD_9600"
    gs500["chat_cost_50_legacy_bf16_note"] = "Legacy bf16 chat_cost_50_mean is RETIRED below 1e-3 (89851fa); use top-level chat50_fp32_l15_tail_primary."
    cb500 = v0935.evaluate_cost_bars(unt_pri, [r["forms"]["primary"] for r in recs_500], [float(r["d_wt2_bos_nll"]) for r in recs_500], u_wt2_bos)

    out100_f = {}
    for fm in ("primary", "raw", "q_near"):
        w8s = [v0935.compute_aggregates(r["forms"][fm])["WEAK_8"] for r in recs_100]
        w6s = [v0935.compute_aggregates(r["forms"][fm])["WEAK_6"] for r in recs_100]
        t2s = [0.5 * (r["forms"][fm][TABLE_2_CELLS[0]]["acc"] + r["forms"][fm][TABLE_2_CELLS[1]]["acc"]) for r in recs_100]
        out100_f[fm] = {
            "WEAK_8": {"mean": round(float(np.mean(w8s)), 5), "seeds": [round(float(x), 5) for x in w8s]},
            "WEAK_6": {"mean": round(float(np.mean(w6s)), 5), "seeds": [round(float(x), 5) for x in w6s]},
            "table_rows_2": {"mean": round(float(np.mean(t2s)), 5), "seeds": [round(float(x), 5) for x in t2s]},
        }
    kc100 = ("scope_V1:py_nocmt", "scope_V2:py_nocmt", "s3a:table_rows_not_recent", "s3a:table_rows_recent", "c2:alias_chain:A", "c2:alias_chain:B", "c2:func_arg_binding:B", "c2:entity_in_box:B")
    sum100 = {
        "step": EARLY_STEP,
        "delta_l2_mean": round(float(np.mean([r["delta_l2"] for r in recs_100])), 5),
        "delta_l2_seeds": [round(float(r["delta_l2"]), 5) for r in recs_100],
        "dWT2_with_BOS_mean": round(float(np.mean([r["d_wt2_bos_nll"] for r in recs_100])), 6),
        "aggregates": out100_f,
        "key_cells_primary": {c: {"mean": round(float(np.mean([r["forms"]["primary"][c]["acc"] for r in recs_100])), 5), "seeds": [r["forms"]["primary"][c]["acc"] for r in recs_100]} for c in kc100},
    }

    brng = np.random.default_rng(SEED_UNION6_BROAD_BOOT)
    ac_bd: dict[str, Any] = {}
    paired_boot: dict[str, Any] = {}
    for cn in BOOT_4_CELLS:
        ix = np.asarray(slice_indices[cn], dtype=np.int64)
        ok_u = (t1_p0[ix] == ans_arr[ix]).astype(np.float64)
        ps = [np.load(out_dir / f"preds_{GROUP_NAME}_s{s}_pri.npy").astype(np.int64)[ix] for s in SEEDS]
        if cn.startswith("c2:alias_chain:"):
            fm = cn.split(":")[-1]
            pm = [s4_mod.parse_alias_chain(raw_prompts[i], fm, str(records[i]["ans_str"]), str(records[i]["comp_str"])) for i in ix]
            ac_bd[cn] = {
                "untouched": s4_mod.classify_alias_chain_7class(t1_p0[ix], pm, tid_to_digit),
                "pooled": s4_mod.classify_alias_chain_7class(np.concatenate(ps), pm * len(SEEDS), tid_to_digit),
                "per_seed_frac_all": {f"s{SEEDS[k]}": s4_mod.classify_alias_chain_7class(ps[k], pm, tid_to_digit)["frac_of_all"] for k in range(len(SEEDS))},
            }
        s_oks = [(p == ans_arr[ix]).astype(np.float64) for p in ps]
        paired_boot[cn] = {
            "role": "STRICTLY_HELDOUT" if cn in STRICT_HELDOUT_2 else "TRAINED_IN_BROAD_9600",
            "seed_avg_per_item_n160": qc_mod.paired_item_boot(np.mean(s_oks, axis=0), ok_u, brng),
            "per_seed": {f"s{SEEDS[k]}": qc_mod.paired_item_boot(s_oks[k], ok_u, brng) for k in range(len(SEEDS))},
        }

    cosines = compute_cosines_f64(out_dir, SEEDS)
    verdict = score_referee_union6_broad(
        float(gs500["cell_means_primary"]["c2:func_arg_binding:B"]["mean"]),
        float(gs500["cell_means_primary"]["c2:alias_chain:A"]["mean"]),
        [float(x) for x in gs500["cell_means_primary"]["c2:alias_chain:B"]["seeds"]],
        float(unt_pri["c2:alias_chain:B"]["acc"]),
        float(gs500["aggregates_by_form"]["primary"]["WEAK_8"]["mean"]),
        int(cb500["n_missed_cost_bars"]),
        list(cb500["distinct_missed_labels"]),
    )

    elapsed = round(time.time() - t0, 2)
    report = {
        "status": "OK",
        "experiment": "union6_broad",
        "group_name": GROUP_NAME,
        "authority_ref": "AUTHOR'S NOTE 2026-12-07 21:30 PT & 22:16 PT (UNION6_BROAD)",
        "model_chat": f"google/gemma-4-E2B-it@{REV_E2B_IT}",
        "open_book_disclaimer": "Exploratory open-book capability candidate only (2x trainable params = 3,932,160; NOT a specificity test; 0 paper/ diffs; NOT a coding benchmark).",
        "heldout_scope_note": "Strictly held-out read = c2:alias_chain:A and c2:alias_chain:B ONLY. func_arg_binding, entity_in_box, list_indexing, and dict_lookup are TRAINED in BROAD_9600.",
        "zero_text_stored": True,
        "frozen_config": {
            "heads": [f"L{l}H{h}" for l, h in UNION6],
            "n_params": EXPECTED_N_PARAMS,
            "param_mult_vs_3head": 2.0,
            "seeds": list(SEEDS),
            "rng_seeds": [int(v0935.SEED_TRAIN_BASE_BROAD + s) for s in SEEDS],
            "mix": "BROAD_9600",
            "mix_n": 9600,
            "mix_ids_sha256": tr_ids_sha,
            "mu": FROZEN_MU,
            "penalty_aggregation": "STRICT_SUM_OVER_6_HEADS",
            "steps": FROZEN_STEPS,
            "early_step": EARLY_STEP,
            "lambda_kl": 0.0,
            "boot_seed": SEED_UNION6_BROAD_BOOT,
        },
        "kfac_reuse_audit": {
            "reused_cached_bundle": True,
            "bundle_filename": ext_kp.name,
            "bundle_sha256": EXPECTED_EXT_KFAC_SHA,
            "seed_kfac_mc": int(ext_meta["seed"]),
            "n_pos_A": int(ext_meta["n_pos_A"]),
            "n_guard_used": int(ext_meta["n_guard_used"]),
            "n_xstruct_cells_kept": 14,
            "n_xstruct_items_dropped": 0,
            "overlap_xstruct_vs_ADDED_1600": n_overlap_added1600,
            "overlap_xstruct_vs_BROAD_9600": n_overlap_broad_all,
            "max_rel_diff_vs_shead_kfac_all": ext_meta["max_rel_diff_vs_shead_kfac_all"],
            "rel_diff_A27_vs_testb_bundle": ext_meta["rel_diff_A27_vs_testb_bundle"],
            "rel_diff_A29_vs_testb_bundle": ext_meta["rel_diff_A29_vs_testb_bundle"],
            "rule_note": "Identical X_struct rule to PROTECTED_BROAD (115e7b5): all 14 cells kept, 0 ADDED_1600 overlap.",
        },
        "kfac_psd_audit": psd_audit,
        "wt2_baselines": {"with_bos_untouched": round(u_wt2_bos, 6), "without_bos_untouched_descriptive": round(u_wt2_raw, 6)},
        "upstream_hashes": {
            "step2": EXPECTED_STEP2_SHA, "protected_broad": EXPECTED_PB_SHA,
            "shead_arm": EXPECTED_SHEAD_ARM_SHA, "union6": EXPECTED_UNION6_SHA,
            "chat50_fp32": EXPECTED_CHAT50_FP32_SHA, "chat50_requests": chat50_sha,
            "shead_kfac_ext": EXPECTED_EXT_KFAC_SHA,
        },
        "verdict_and_referee_scorecard": verdict,
        "chat50_fp32_l15_tail_primary": chat50_fp32_summary,
        "step_100_summary": sum100,
        "step_500_group_summary": gs500,
        "step_500_cost_bars": cb500,
        "step_500_alias_chain_7class_primary": ac_bd,
        "step_500_paired_boot_primary": paired_boot,
        "eager_alias_chain_line_delta_alpha_s500": eager_da,
        "subdelta_cosines_f64": cosines,
        "post_unload_vram_mb": resid_mb,
        "elapsed_sec": elapsed,
        "script_sha256": old_s2.sha256_file(Path(__file__).resolve()),
    }
    rep_path.parent.mkdir(parents=True, exist_ok=True)
    old_s2.atomic_write_json(rep_path, report)
    rsha = old_s2.sha256_file(rep_path)
    print(
        f"\n[DONE {GROUP_NAME}] {rep_path.name} ({rep_path.stat().st_size} B, SHA={rsha}) in {elapsed:.1f}s | "
        f"ref={verdict['referee_prediction']['n_matched']}/5 | G3={verdict['g3_primary_candidate_selected']} | post_vram={resid_mb} MB",
        flush=True,
    )


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="21:30 PT UNION6_BROAD (3 seeds, 6 heads, BROAD_9600, mu=2000 summed).")
    ap.add_argument("--mode", choices=("self_test", "run"), required=True)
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
