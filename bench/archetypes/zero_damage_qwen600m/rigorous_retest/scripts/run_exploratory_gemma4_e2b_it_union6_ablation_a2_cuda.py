#!/usr/bin/env python3
"""21:20 PT Item A2: UNION6 leave-one-head-out (6) + 3-head subset-only (2) forward-only ablations.

Implements AUTHOR'S NOTE 2026-12-07 21:20 PT item A2:
  - Diagnostic forward-only ablation on the 3 saved UNION6 deltas (65cf5d5, s101/s102/s103).
    Note: a jointly trained edit minus one head is NOT the same as training without it.
  - 8 masks per seed (24 evals total) + s101 full-6-head joint replay parity check vs 65cf5d5:
      * 6 LOO masks: drop_L24H7, drop_L24H3, drop_L15H1, drop_L29H1, drop_L27H7, drop_L29H5
      * 2 subset-only masks: only_TOP3 (L24H7/L24H3/L15H1), only_CHAT_OWN (L29H1/L27H7/L29H5)
  - Reports 3-seed means & per-seed values (plus diffs vs full UNION6 and vs untouched) for:
      primary WEAK-8, WEAK-6, table_rows_2, scope_V1:py_nocmt, scope_V2:py_nocmt,
      s3a:kv_log_not_recent, c2:alias_chain:A, c2:alias_chain:B, c2:func_arg_binding:A,
      c2:func_arg_binding:B, c2:var_shadowing:A/B, and chat50 KL (+ identical-text fraction).
  - Scores blind 21:20 PT item A2 referee prediction (3-seed mean, primary):
      removing at least one CHAT_OWN head (L29H1, L27H7, or L29H5) recovers >= half of the
      fab:B cost (fab:B >= 0.89; also checks exact midpoint >= 0.89271) while WEAK-8 >= 0.93.

Exploratory open-book diagnostic only (0 paper/ diffs; zero raw prompt/reply text stored).
"""

from __future__ import annotations

import argparse
import gc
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
import run_exploratory_gemma4_e2b_it_g1_find_cuda as g1_mod  # noqa: E402
import run_exploratory_gemma4_e2b_it_g2_step1_stack_cuda as g2s1_mod  # noqa: E402
import run_exploratory_gemma4_e2b_it_g2_step2_train_cuda as old_s2  # noqa: E402
import run_exploratory_gemma4_e2b_it_g2_step2_v0935_cuda as v0935  # noqa: E402
import run_exploratory_gemma4_e2b_it_chat50_fp32_cuda as c50_mod  # noqa: E402
import run_exploratory_gemma4_e2b_it_testd_d0_curvature_cuda as d0_mod  # noqa: E402
import run_exploratory_gemma4_e2b_repair_pilot_cuda as gp_mod  # noqa: E402

REV_E2B_IT = g1_mod.REV_E2B_IT
PAD_ID = g1_mod.PAD_ID
SEEDS = (101, 102, 103)

TOP3: tuple[tuple[int, int], ...] = ((24, 7), (24, 3), (15, 1))
CHAT_OWN: tuple[tuple[int, int], ...] = ((29, 1), (27, 7), (29, 5))
UNION6: tuple[tuple[int, int], ...] = TOP3 + CHAT_OWN
TOUCHED_LAYERS: tuple[int, ...] = (15, 24, 27, 29)
TABLE_2_CELLS: tuple[str, str] = ("s3a:table_rows_not_recent", "s3a:table_rows_recent")

EXPECTED_UNION6_SHA = "508da3cb830ff1c8c0313679a9c0eb1617096a302403ed30a7f963361ef396be"
EXPECTED_CHAT50_FP32_SHA = "1e19f29f8bb208244218f0454eea84a9d0511b9b4326b2dd1ad7fe9ef34a64eb"
COMMON_FP32_START_LAYER = 15


def default_v4_dir() -> Path:
    return SCRIPT_DIR.parent / "v4_reasoning_unlock"


def default_report_path() -> Path:
    return default_v4_dir() / "exploratory_gemma4_e2b_it_union6_ablation_a2_report.json"


def build_mask_specs() -> list[tuple[str, str, tuple[tuple[int, int], ...], tuple[tuple[int, int], ...]]]:
    """Return list of (mask_name, kind, kept_heads, dropped_heads)."""
    specs = []
    for h in UNION6:
        hn = f"L{h[0]}H{h[1]}"
        grp = "TOP3" if h in TOP3 else "CHAT_OWN"
        kept = tuple(x for x in UNION6 if x != h)
        specs.append((f"drop_{hn}", f"LOO_{grp}", kept, (h,)))
    specs.append(("only_TOP3", "SUBSET_ONLY", TOP3, CHAT_OWN))
    specs.append(("only_CHAT_OWN", "SUBSET_ONLY", CHAT_OWN, TOP3))
    return specs


def score_referee_a2(
    mask_summaries: dict[str, Any],
    unt_fab_b: float,
    full_fab_b: float,
) -> dict[str, Any]:
    """Score blind 21:20 PT item A2 referee prediction (3-seed mean, primary)."""
    exact_half_fab = full_fab_b + 0.5 * (unt_fab_b - full_fab_b)
    per_co: dict[str, Any] = {}
    any_lit = False
    any_exact = False
    for li, hi in CHAT_OWN:
        mk = f"drop_L{li}H{hi}"
        ms = mask_summaries[mk]
        fb = float(ms["metrics"]["c2:func_arg_binding:B"]["mean"])
        w8 = float(ms["metrics"]["WEAK_8"]["mean"])
        ok_l = bool(fb >= 0.89 and w8 >= 0.93)
        ok_e = bool(fb >= exact_half_fab and w8 >= 0.93)
        if ok_l:
            any_lit = True
        if ok_e:
            any_exact = True
        per_co[mk] = {
            "fab_B_mean": round(fb, 5),
            "WEAK_8_mean": round(w8, 5),
            "fab_B_cost_recovered_frac": round((fb - full_fab_b) / (unt_fab_b - full_fab_b), 4) if (unt_fab_b > full_fab_b) else None,
            "pass_literal_0p89_and_w8_0p93": ok_l,
            "pass_exact_half_and_w8_0p93": ok_e,
        }
    return {
        "status": "BLIND_BEFORE_PREREG_AND_RUN",
        "authority": "AUTHOR'S NOTE 2026-12-07 21:20 PT item A2",
        "untouched_fab_B": round(unt_fab_b, 5),
        "union6_full_fab_B": round(full_fab_b, 5),
        "literal_fab_B_bar": 0.89,
        "exact_half_recovery_fab_B": round(exact_half_fab, 5),
        "weak8_bar": 0.93,
        "overall_match_literal_0p89": any_lit,
        "overall_match_exact_half": any_exact,
        "chat_own_loo_checks": per_co,
    }


def score_referee_a2_chat_fp32(
    mask_summaries: dict[str, Any],
    full_fp32_kl_mean: float,
    full_fp32ref_kl_mean: float,
) -> dict[str, Any]:
    """Score blind 22:05 PT A2 fp32 chat50 KL prediction (3-seed mean vs full UNION6 3-seed mean):
    removing L15H1 lowers fp32 chat50 KL by >= 30%, and NO other single removal lowers it by >= 30%."""
    per_loo: dict[str, Any] = {}
    l15_ge30 = False
    other_ge30: list[str] = []
    l15_ge30_r = False
    other_ge30_r: list[str] = []
    for li, hi in UNION6:
        hn = f"L{li}H{hi}"
        mk = f"drop_{hn}"
        m_kl = float(mask_summaries[mk]["metrics"]["fp32_chat50_kl"]["mean"])
        frac_red = (full_fp32_kl_mean - m_kl) / max(1e-30, full_fp32_kl_mean)
        hit = frac_red >= 0.30 - 1e-12
        m_kl_r = float(mask_summaries[mk]["metrics"]["fp32_chat50_kl_fp32ref"]["mean"])
        frac_red_r = (full_fp32ref_kl_mean - m_kl_r) / max(1e-30, full_fp32ref_kl_mean)
        hit_r = frac_red_r >= 0.30 - 1e-12
        per_loo[mk] = {
            "fp32_kl_mean": float(f"{m_kl:.8e}"),
            "frac_reduction_vs_full": round(frac_red, 6),
            "reduction_ge_30pct": bool(hit),
            "companion_fp32ref_frac_reduction": round(frac_red_r, 6),
        }
        if (li, hi) == (15, 1):
            l15_ge30 = hit
            l15_ge30_r = hit_r
        else:
            if hit:
                other_ge30.append(mk)
            if hit_r:
                other_ge30_r.append(mk)
    no_other = len(other_ge30) == 0
    return {
        "status": "BLIND_BEFORE_PREREG_AND_RUN",
        "authority": "AUTHOR'S NOTE 2026-12-07 22:05 PT (A2 fp32 chat50 KL, locked at abf0fa9)",
        "full_union6_fp32_kl_3seed_mean": float(f"{full_fp32_kl_mean:.8e}"),
        "threshold_frac_reduction": 0.30,
        "l15h1_reduction_ge_30pct": bool(l15_ge30),
        "no_other_single_removal_ge_30pct": bool(no_other),
        "other_single_removals_ge_30pct": other_ge30,
        "n_matched": int(l15_ge30) + int(no_other),
        "n_total": 2,
        "overall_match": bool(l15_ge30 and no_other),
        "companion_fp32ref_overall_match": bool(l15_ge30_r and len(other_ge30_r) == 0),
        "per_single_removal": per_loo,
    }


def mode_self_test() -> None:
    """Zero-GPU unit tests: masks, scorer, upstream SHA & UNION6 checkpoints."""
    ms = build_mask_specs()
    assert len(ms) == 8
    assert sum(1 for _, k, kp, dr in ms if k.startswith("LOO_") and len(kp) == 5 and len(dr) == 1) == 6
    assert sum(1 for _, k, kp, dr in ms if k == "SUBSET_ONLY" and len(kp) == 3 and len(dr) == 3) == 2

    fake_ms = {
        "drop_L29H1": {"metrics": {"c2:func_arg_binding:B": {"mean": 0.91}, "WEAK_8": {"mean": 0.95}}},
        "drop_L27H7": {"metrics": {"c2:func_arg_binding:B": {"mean": 0.86}, "WEAK_8": {"mean": 0.94}}},
        "drop_L29H5": {"metrics": {"c2:func_arg_binding:B": {"mean": 0.85}, "WEAK_8": {"mean": 0.96}}},
    }
    sc = score_referee_a2(fake_ms, 0.9375, 0.84792)
    assert sc["overall_match_literal_0p89"] is True and sc["overall_match_exact_half"] is True
    fake_ms["drop_L29H1"]["metrics"]["WEAK_8"]["mean"] = 0.91
    assert score_referee_a2(fake_ms, 0.9375, 0.84792)["overall_match_literal_0p89"] is False

    v4 = default_v4_dir()
    fake_c = {
        f"drop_L{l}H{h}": {"metrics": {
            "fp32_chat50_kl": {"mean": 2.0e-5 if (l, h) == (15, 1) else 4.2e-5},
            "fp32_chat50_kl_fp32ref": {"mean": 2.0e-5 if (l, h) == (15, 1) else 4.2e-5},
        }}
        for l, h in UNION6
    }
    rc = score_referee_a2_chat_fp32(fake_c, 5.0e-5, 5.0e-5)
    assert rc["overall_match"] is True and rc["n_matched"] == 2
    fake_c["drop_L24H7"]["metrics"]["fp32_chat50_kl"]["mean"] = 3.0e-5
    assert score_referee_a2_chat_fp32(fake_c, 5.0e-5, 5.0e-5)["overall_match"] is False

    assert old_s2.sha256_file(v4 / "exploratory_gemma4_e2b_it_union6_report.json") == EXPECTED_UNION6_SHA
    c50_p = v4 / "exploratory_gemma4_e2b_it_chat50_fp32_report.json"
    assert old_s2.sha256_file(c50_p) == EXPECTED_CHAT50_FP32_SHA
    c50_r = json.loads(c50_p.read_text(encoding="utf-8"))
    assert abs(float(c50_r["part_b_s101_arms"]["UNION6"]["fp32"]["mean_kl_first32_full_vocab"]) - 4.94059795e-05) < 1e-11
    assert old_s2.sha256_file(v0935.default_chat50_path()) == v0935.EXPECTED_CHAT50_SHA
    ck = Path.home() / "systemone/saved_livesync_ckpts/gemma4_e2b_it_union6"
    for s in SEEDS:
        assert (ck / f"delta_UNION6_s{s}.pt").exists()
    with tempfile.TemporaryDirectory() as td:
        tp = Path(td) / "a2.json"
        old_s2.atomic_write_json(tp, {"ok": True})
        assert json.loads(tp.read_text(encoding="utf-8"))["ok"] is True
    print("SELF_TEST_OK: all unit checks passed (8 masks, A2 scorer, UNION6 SHA & checkpoints).")


def mode_run(args: argparse.Namespace) -> None:
    import torch
    from transformers import AutoTokenizer

    t0 = time.time()
    assert torch.cuda.is_available()
    v4 = default_v4_dir()
    u6_p = v4 / "exploratory_gemma4_e2b_it_union6_report.json"
    assert old_s2.sha256_file(u6_p) == EXPECTED_UNION6_SHA
    u6_rep = json.loads(u6_p.read_text(encoding="utf-8"))
    u6_gs = u6_rep["step_500_group_summary"]

    snap_it = Path.home() / ".cache/huggingface/hub/models--google--gemma-4-E2B-it/snapshots" / REV_E2B_IT
    gtok = AutoTokenizer.from_pretrained(str(snap_it), local_files_only=True)
    assert g1_mod.format_spec_hashes() == g2s1_mod.EXPECTED_SPEC_HASHES

    records, slice_indices, all_cls, _ = g2s1_mod.build_g1_eval_records(gtok)
    # Evaluate exact union of WEAK_8 (contains WEAK_6, table_rows_2, scope_V1/V2, kv_log), HELDOUT_4, and var_shadowing A/B!
    eval_cells = tuple(sorted(
        set(v0935.WEAK_8_CELLS)
        | set(v0935.WEAK_6_CELLS)
        | {"c2:alias_chain:A", "c2:alias_chain:B", "c2:func_arg_binding:A", "c2:func_arg_binding:B", "c2:var_shadowing:A", "c2:var_shadowing:B"}
    ))
    sub_global_idxs: list[int] = []
    sub_slice_pos: dict[str, np.ndarray] = {}
    for c in eval_cells:
        st = len(sub_global_idxs)
        gix = list(slice_indices[c])
        sub_global_idxs.extend(gix)
        sub_slice_pos[c] = np.arange(st, len(sub_global_idxs), dtype=np.int64)
    sub_pri_ids = [records[i]["ids_pri"] for i in sub_global_idxs]
    sub_ans = np.asarray([records[i]["ans_tid"] for i in sub_global_idxs], dtype=np.int64)
    print(f"[EVAL SUBSET] {len(eval_cells)} cells, {len(sub_pri_ids)} primary items (of {len(records)} total)", flush=True)

    chat_rec = json.loads((v0935.default_out_dir() / "eval_chat_alone.json").read_text(encoding="utf-8"))
    unt_pri = chat_rec["forms"]["primary"]
    unt_w8 = float(v0935.compute_aggregates(unt_pri)["WEAK_8"])
    unt_w6 = float(v0935.compute_aggregates(unt_pri)["WEAK_6"])
    unt_t2 = 0.5 * (float(unt_pri[TABLE_2_CELLS[0]]["acc"]) + float(unt_pri[TABLE_2_CELLS[1]]["acc"]))

    chat50_p = v0935.default_chat50_path()
    assert old_s2.sha256_file(chat50_p) == v0935.EXPECTED_CHAT50_SHA
    chat50_reqs = list(json.loads(chat50_p.read_text(encoding="utf-8"))["requests"])
    chat50_ids = [
        gtok.encode(
            gtok.apply_chat_template([{"role": "user", "content": r}], tokenize=False, add_generation_prompt=True, enable_thinking=False),
            add_special_tokens=False,
        )
        for r in chat50_reqs
    ]

    model, lm, _layers, _norm, lm_head, softcap = gc_mod.load_base_model(snap_it, "gemma4")
    for p in model.parameters():
        p.requires_grad_(False)
    model.eval()
    gp_mod.set_gemma_attn_impl(model, "sdpa")
    dev = lm_head.weight.device
    W_lm = lm_head.weight.detach()
    assert abs(float(softcap) - 30.0) < 1e-6
    orig_snap = old_s2.snapshot_q_weights_any_hd(lm, TOUCHED_LAYERS)

    cc_0, ref_chat_cache = g2s1_mod.eval_chat_cost_50(model, lm, W_lm, softcap, gtok, chat50_ids, dev, None)
    assert cc_0["replies_sha256"] == chat_rec["chat_cost_50"]["replies_sha256"]

    c50_rep_p = v4 / "exploratory_gemma4_e2b_it_chat50_fp32_report.json"
    assert old_s2.sha256_file(c50_rep_p) == EXPECTED_CHAT50_FP32_SHA
    c50_rep = json.loads(c50_rep_p.read_text(encoding="utf-8"))
    exp_u6_s101_fp32_kl = float(c50_rep["part_b_s101_arms"]["UNION6"]["fp32"]["mean_kl_first32_full_vocab"])
    exp_u6_s101_fp32ref_kl = float(c50_rep["part_b_s101_arms"]["UNION6"]["fp32"]["mean_kl_first32_fp32ref_full_vocab"])
    del c50_rep

    def _eval_acc_only(dq_sub: dict[tuple[int, int], Any], active_hds: tuple[tuple[int, int], ...]) -> dict[str, float]:
        d0_mod.apply_scaled_delta_bf16(lm, orig_snap, dq_sub, 1.0)
        iv = old_s2.verify_untargeted_rows_exact_any_hd(lm, orig_snap, list(active_hds))
        assert iv["untargeted_q_o_and_donor_k_exact_match"] is True
        t1, _ = gp_mod.eval_fp32_readout_batched(lm, W_lm, softcap, sub_pri_ids, PAD_ID, all_cls, batch_size=32)
        old_s2.restore_q_weights_any_hd(lm, orig_snap)
        out: dict[str, float] = {}
        for c in eval_cells:
            ix = sub_slice_pos[c]
            out[c] = round(float((t1[ix] == sub_ans[ix]).mean()), 5)
        out["WEAK_8"] = round(float(np.mean([out[c] for c in v0935.WEAK_8_CELLS])), 6)
        out["WEAK_6"] = round(float(np.mean([out[c] for c in v0935.WEAK_6_CELLS])), 6)
        out["table_rows_2"] = round(0.5 * (out[TABLE_2_CELLS[0]] + out[TABLE_2_CELLS[1]]), 5)
        out["active_l2"] = round(math.sqrt(sum(float(v.detach().to(torch.float64).pow(2).sum().item()) for v in dq_sub.values())), 6)
        return out

    ck_dir = Path.home() / "systemone/saved_livesync_ckpts/gemma4_e2b_it_union6"
    dqs: dict[int, dict[tuple[int, int], Any]] = {}
    delta_shas: dict[str, str] = {}
    for s in SEEDS:
        dq, _, dsha = d0_mod.load_delta_dq(ck_dir / f"delta_UNION6_s{s}.pt")
        assert set(dq.keys()) == set(UNION6)
        dqs[s] = dq
        delta_shas[f"UNION6_s{s}"] = dsha

    # Phase 1: primary accuracy parity check (s101 vs 65cf5d5) + 8 masks x 3 seeds
    tp1 = time.time()
    p101 = _eval_acc_only(dqs[101], UNION6)
    ref_w8_101 = float(u6_gs["aggregates_by_form"]["primary"]["WEAK_8"]["seeds"][0])
    ref_fb_101 = float(u6_gs["cell_means_primary"]["c2:func_arg_binding:B"]["seeds"][0])
    assert abs(p101["WEAK_8"] - ref_w8_101) <= 2e-5 and abs(p101["c2:func_arg_binding:B"] - ref_fb_101) <= 2e-5, (p101, ref_w8_101, ref_fb_101)
    print(f"[PHASE 1 PARITY OK] UNION6_s101 W8={p101['WEAK_8']} fabB={p101['c2:func_arg_binding:B']}", flush=True)

    mask_specs = build_mask_specs()
    acc_per_mask: dict[str, dict[int, dict[str, float]]] = {}
    drop_l2_per_mask: dict[str, list[float]] = {}
    for mi, (mname, mkind, kept, dropped) in enumerate(mask_specs, 1):
        per_s: dict[int, dict[str, float]] = {}
        dr_l2s: list[float] = []
        for s in SEEDS:
            dq_sub = {lh: dqs[s][lh] for lh in kept}
            dr_l2s.append(math.sqrt(sum(float(dqs[s][lh].detach().to(torch.float64).pow(2).sum().item()) for lh in dropped)))
            per_s[s] = _eval_acc_only(dq_sub, kept)
        acc_per_mask[mname] = per_s
        drop_l2_per_mask[mname] = dr_l2s
        print(
            f"  [acc {mi}/8] {mname:14s} | W8={np.mean([per_s[s]['WEAK_8'] for s in SEEDS]):.4f} "
            f"tbl2={np.mean([per_s[s]['table_rows_2'] for s in SEEDS]):.3f} "
            f"sV1={np.mean([per_s[s]['scope_V1:py_nocmt'] for s in SEEDS]):.3f} "
            f"acA={np.mean([per_s[s]['c2:alias_chain:A'] for s in SEEDS]):.3f} "
            f"acB={np.mean([per_s[s]['c2:alias_chain:B'] for s in SEEDS]):.3f} "
            f"fabB={np.mean([per_s[s]['c2:func_arg_binding:B'] for s in SEEDS]):.3f}",
            flush=True,
        )
    p1_sec = round(time.time() - tp1, 2)

    # Phase 2: common L15 IEEE fp32-tail chat50 KL & teacher-forced fp32 id48 (allow_tf32=False, exact 89851fa protocol)
    print(f"[PHASE 2] Building shared L{COMMON_FP32_START_LAYER} IEEE fp32-tail chat50 context (allow_tf32=False)...", flush=True)
    tp2 = time.time()
    fp32_ctx = c50_mod.build_chat50_fp32_context(
        model, lm, W_lm, float(softcap), gtok, chat50_ids, ref_chat_cache,
        TOUCHED_LAYERS, COMMON_FP32_START_LAYER, dev, batch_size=10,
    )
    fp32_ref_meta = dict(fp32_ctx["meta"])
    z_chk = c50_mod.eval_chat50_fp32_cached(fp32_ctx, lm, {}, dev, scale=0.0)
    assert z_chk["mean_kl_first32_full_vocab"] == 0.0 and z_chk["frac_identical_tok_seq_48"] == 1.0

    # Full 6-head UNION6 across all 3 seeds + parity check s101 vs 89851fa (4.94059795e-05)
    full_fp32_by_seed: dict[int, dict[str, Any]] = {}
    for s in SEEDS:
        full_fp32_by_seed[s] = c50_mod.eval_chat50_fp32_cached(fp32_ctx, lm, dqs[s], dev, scale=1.0)
    obs_u6_s101_kl = float(full_fp32_by_seed[101]["mean_kl_first32_full_vocab"])
    obs_u6_s101_kl_r = float(full_fp32_by_seed[101]["mean_kl_first32_fp32ref_full_vocab"])
    rel_fp32_diff = abs(obs_u6_s101_kl - exp_u6_s101_fp32_kl) / max(1e-30, exp_u6_s101_fp32_kl)
    assert rel_fp32_diff <= 1e-5, f"UNION6 s101 fp32 KL parity fail: obs={obs_u6_s101_kl} exp={exp_u6_s101_fp32_kl}"
    full_fp32_kl_mean = float(np.mean([full_fp32_by_seed[s]["mean_kl_first32_full_vocab"] for s in SEEDS]))
    full_fp32ref_kl_mean = float(np.mean([full_fp32_by_seed[s]["mean_kl_first32_fp32ref_full_vocab"] for s in SEEDS]))
    full_fp32_id48_mean = float(np.mean([full_fp32_by_seed[s]["frac_identical_tok_seq_48"] for s in SEEDS]))
    full_fp32_id32_mean = float(np.mean([full_fp32_by_seed[s]["frac_identical_tok_seq_32"] for s in SEEDS]))
    print(
        f"[PHASE 2 PARITY OK] UNION6_s101 fp32_kl={obs_u6_s101_kl:.8e} (exp={exp_u6_s101_fp32_kl:.8e}, rel={rel_fp32_diff:.2e}) | "
        f"3-seed mean={full_fp32_kl_mean:.4e} seeds={[round(full_fp32_by_seed[s]['mean_kl_first32_full_vocab'], 8) for s in SEEDS]} id48_mean={full_fp32_id48_mean:.3f}",
        flush=True,
    )

    parity_s101 = {
        "W8_diff_vs_65cf5d5": round(abs(p101["WEAK_8"] - ref_w8_101), 7),
        "fabB_diff_vs_65cf5d5": round(abs(p101["c2:func_arg_binding:B"] - ref_fb_101), 7),
        "fp32_chat50_kl_obs": obs_u6_s101_kl,
        "fp32_chat50_kl_exp_89851fa": exp_u6_s101_fp32_kl,
        "fp32_chat50_kl_rel_diff": float(f"{rel_fp32_diff:.3e}"),
        "fp32ref_chat50_kl_obs": obs_u6_s101_kl_r,
        "fp32ref_chat50_kl_exp_89851fa": exp_u6_s101_fp32ref_kl,
    }

    fp32_per_mask: dict[str, dict[int, dict[str, Any]]] = {}
    for mi, (mname, mkind, kept, _dropped) in enumerate(mask_specs, 1):
        ps: dict[int, dict[str, Any]] = {}
        for s in SEEDS:
            dq_sub = {lh: dqs[s][lh] for lh in kept}
            ps[s] = c50_mod.eval_chat50_fp32_cached(fp32_ctx, lm, dq_sub, dev, scale=1.0)
        fp32_per_mask[mname] = ps
        mk_kl = float(np.mean([ps[s]["mean_kl_first32_full_vocab"] for s in SEEDS]))
        mk_id = float(np.mean([ps[s]["frac_identical_tok_seq_48"] for s in SEEDS]))
        red = (full_fp32_kl_mean - mk_kl) / max(1e-30, full_fp32_kl_mean)
        print(f"  [fp32 {mi}/8] {mname:14s} | kl={mk_kl:.4e} (red={red*100:+.1f}%) id48={mk_id:.3f}", flush=True)
    p2_sec = round(time.time() - tp2, 2)

    c50_mod.release_chat50_fp32_context(fp32_ctx)
    del orig_snap, ref_chat_cache, W_lm, lm_head, _norm, _layers, lm, model, dqs
    gc.collect(); torch.cuda.empty_cache(); torch.cuda.synchronize()
    resid_mb = round(torch.cuda.memory_allocated() / (1024.0 * 1024.0), 2)
    assert resid_mb < 128.0, f"Residual VRAM {resid_mb} MB >= 128 MB"

    full_ref = {
        "WEAK_8": float(u6_gs["aggregates_by_form"]["primary"]["WEAK_8"]["mean"]),
        "WEAK_6": float(u6_gs["aggregates_by_form"]["primary"]["WEAK_6"]["mean"]),
        "table_rows_2": float(u6_gs["table_rows_2_primary"]),
        "fp32_chat50_kl": float(f"{full_fp32_kl_mean:.8e}"),
        "fp32_chat50_kl_seeds": [full_fp32_by_seed[s]["mean_kl_first32_full_vocab"] for s in SEEDS],
        "fp32_chat50_kl_fp32ref": float(f"{full_fp32ref_kl_mean:.8e}"),
        "fp32_chat50_kl_fp32ref_seeds": [full_fp32_by_seed[s]["mean_kl_first32_fp32ref_full_vocab"] for s in SEEDS],
        "fp32_chat50_id48": round(full_fp32_id48_mean, 5),
        "fp32_chat50_id48_seeds": [full_fp32_by_seed[s]["frac_identical_tok_seq_48"] for s in SEEDS],
        "fp32_chat50_id32": round(full_fp32_id32_mean, 5),
        "fp32_chat50_per_seed_full": {f"s{s}": full_fp32_by_seed[s] for s in SEEDS},
        **{c: float(u6_gs["cell_means_primary"][c]["mean"]) for c in eval_cells},
    }
    unt_ref = {
        "WEAK_8": round(unt_w8, 6), "WEAK_6": round(unt_w6, 6), "table_rows_2": round(unt_t2, 5),
        "fp32_chat50_kl": 0.0, "fp32_chat50_kl_fp32ref": 0.0, "fp32_chat50_id48": 1.0,
        **{c: round(float(unt_pri[c]["acc"]), 5) for c in eval_cells},
    }

    acc_keys = ("WEAK_8", "WEAK_6", "table_rows_2", "scope_V1:py_nocmt", "scope_V2:py_nocmt", "s3a:kv_log_not_recent", "c2:alias_chain:A", "c2:alias_chain:B", "c2:func_arg_binding:A", "c2:func_arg_binding:B", "c2:var_shadowing:A", "c2:var_shadowing:B", "active_l2")
    mask_summaries: dict[str, Any] = {}
    for mname, mkind, kept, dropped in mask_specs:
        per_s = acc_per_mask[mname]
        fps = fp32_per_mask[mname]
        metrics_out: dict[str, Any] = {}
        for k in acc_keys:
            vals = [per_s[s][k] for s in SEEDS]
            mv = float(np.mean(vals))
            entry: dict[str, Any] = {"mean": round(mv, 6), "seeds": vals}
            if k in full_ref:
                entry["diff_vs_full_union6"] = round(mv - full_ref[k], 6)
                entry["diff_vs_untouched"] = round(mv - unt_ref[k], 6)
            metrics_out[k] = entry
        kls = [float(fps[s]["mean_kl_first32_full_vocab"]) for s in SEEDS]
        kls_r = [float(fps[s]["mean_kl_first32_fp32ref_full_vocab"]) for s in SEEDS]
        id48s = [float(fps[s]["frac_identical_tok_seq_48"]) for s in SEEDS]
        id32s = [float(fps[s]["frac_identical_tok_seq_32"]) for s in SEEDS]
        tfb32s = [float(fps[s]["tf_seq_match_on_bf16_ref32"]) for s in SEEDS]
        m_kl = float(np.mean(kls))
        m_kl_r = float(np.mean(kls_r))
        metrics_out["fp32_chat50_kl"] = {
            "mean": float(f"{m_kl:.8e}"),
            "seeds": kls,
            "diff_vs_full_union6": float(f"{m_kl - full_fp32_kl_mean:.8e}"),
            "frac_reduction_vs_full_mean": round((full_fp32_kl_mean - m_kl) / max(1e-30, full_fp32_kl_mean), 6),
            "frac_reduction_per_seed": [round((full_fp32_by_seed[s]["mean_kl_first32_full_vocab"] - fps[s]["mean_kl_first32_full_vocab"]) / max(1e-30, full_fp32_by_seed[s]["mean_kl_first32_full_vocab"]), 6) for s in SEEDS],
        }
        metrics_out["fp32_chat50_kl_fp32ref"] = {
            "mean": float(f"{m_kl_r:.8e}"),
            "seeds": kls_r,
            "frac_reduction_vs_full_mean": round((full_fp32ref_kl_mean - m_kl_r) / max(1e-30, full_fp32ref_kl_mean), 6),
        }
        metrics_out["fp32_chat50_id48"] = {
            "mean": round(float(np.mean(id48s)), 5),
            "seeds": id48s,
            "n_identical_seeds": [int(fps[s]["n_identical_tok_seq_48"]) for s in SEEDS],
            "diff_vs_full_union6": round(float(np.mean(id48s)) - full_fp32_id48_mean, 5),
        }
        metrics_out["fp32_chat50_id32"] = {"mean": round(float(np.mean(id32s)), 5), "seeds": id32s}
        metrics_out["fp32_chat50_tf_seq_match_bf16ref32"] = {"mean": round(float(np.mean(tfb32s)), 5), "seeds": tfb32s}
        all_cells_out = {c: {"mean": round(float(np.mean([per_s[s][c] for s in SEEDS])), 5), "seeds": [per_s[s][c] for s in SEEDS]} for c in eval_cells}
        mask_summaries[mname] = {
            "kind": mkind,
            "kept_heads": [f"L{l}H{h}" for l, h in kept],
            "dropped_heads": [f"L{l}H{h}" for l, h in dropped],
            "dropped_l2_mean": round(float(np.mean(drop_l2_per_mask[mname])), 6),
            "metrics": metrics_out,
            "fp32_chat50_per_seed_full": {f"s{s}": fps[s] for s in SEEDS},
            "all_eval_cells_primary": all_cells_out,
        }

    referee_acc = score_referee_a2(mask_summaries, float(unt_pri["c2:func_arg_binding:B"]["acc"]), float(full_ref["c2:func_arg_binding:B"]))
    referee_chat = score_referee_a2_chat_fp32(mask_summaries, full_fp32_kl_mean, full_fp32ref_kl_mean)

    elapsed = round(time.time() - t0, 2)
    report = {
        "status": "OK",
        "experiment": "union6_loo_and_subset_ablation_a2",
        "authority_ref": "AUTHOR'S NOTE 2026-12-07 21:30 PT & 22:05 PT item A2 (replaces 21:20 PT)",
        "diagnostic_disclaimer": "Diagnostic forward-only ablation only: removing a head from a jointly trained edit is NOT equivalent to training without that head.",
        "open_book_disclaimer": "Exploratory open-book scores only (0 paper/ diffs; not a coding benchmark).",
        "model_chat": f"google/gemma-4-E2B-it@{REV_E2B_IT}",
        "zero_text_stored": True,
        "training_steps_run": 0,
        "upstream_hashes": {"union6_report": EXPECTED_UNION6_SHA, "chat50_fp32_report": EXPECTED_CHAT50_FP32_SHA, "deltas": delta_shas, "chat50": v0935.EXPECTED_CHAT50_SHA},
        "fp32_tail_protocol": {"common_start_layer": COMMON_FP32_START_LAYER, "allow_tf32": False, "reference_meta": fp32_ref_meta},
        "phase_timings_sec": {"phase1_primary_acc": p1_sec, "phase2_fp32_chat50": p2_sec},
        "s101_full_replay_parity": parity_s101,
        "references_3seed_mean_primary": {"untouched": unt_ref, "UNION6_full_65cf5d5": full_ref},
        "mask_summaries": mask_summaries,
        "referee_prediction_scorecard_2130pt_fabB_weak8": referee_acc,
        "referee_prediction_scorecard_2205pt_fp32_chat50": referee_chat,
        "post_unload_vram_mb": resid_mb,
        "elapsed_sec": elapsed,
        "script_sha256": old_s2.sha256_file(Path(__file__).resolve()),
    }
    out_p = Path(args.report_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    old_s2.atomic_write_json(out_p, report)
    rsha = old_s2.sha256_file(out_p)
    print(f"[DONE A2] {out_p.name} ({out_p.stat().st_size} B, SHA={rsha}) in {elapsed:.1f}s | post_vram={resid_mb} MB", flush=True)


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="21:20 PT Item A2: UNION6 LOO + 2 subset-only ablations.")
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
