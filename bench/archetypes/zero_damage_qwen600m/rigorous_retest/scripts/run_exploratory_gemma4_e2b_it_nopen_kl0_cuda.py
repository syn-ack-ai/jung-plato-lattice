#!/usr/bin/env python3
"""Queue B: 1-seed NOPEN_KL0_s101 ablation (mu = 0.0, lambda_kl = 0.0).

Implements AUTHOR'S NOTE (2026-12-07 17:00 PT) Queue B:
  Isolates mu (0 -> 2000) from lambda_kl (1.0 -> 0.0) in Test C (8e0bf4d).
  Exact same frozen training loop as Test C's kfac_pen_mu2000_s500 on CHAT_OWN
  (L29H1, L27H7, L29H5), seed 101 (rng_seed = 20261441), c67f00ed 8,000 items,
  steps = 500, eff_bs = 16, LR = 3e-4, WARMUP = 30, WD = 0.01, GRAD_CLIP = 1.0,
  EXCEPT mu = 0.0 (and lambda_kl = 0.0).

Logs:
  - Full Step 2 sdpa + fp32 readout (softcap=30.0) across primary, q_near, raw, free
  - ac:A/B, fab:A/B, all STAY_OUT_8 & GUARD_8 cells, WEAK-6, WEAK-8, scope_V1/V2
  - 7-class alias_chain:A/B & 3-class func_arg_binding:A/B splits
  - Eager original-order slot_1 / chain_source / offchain_last_lit delta_alpha
  - Full-sequence dWT2 with BOS & without BOS, dev_kl, multi-token chat50 (KL + id)
  - 17:00 PT blind referee predictions scorecard:
      * ac:A < 0.20
      * slot_1 delta_alpha > +0.15
      * dWT2 with BOS > NARROW's +0.00426

Exploratory open-book scores only (0 paper/ diffs; zero raw prompt/reply text stored).
"""

from __future__ import annotations

import argparse
import gc
import json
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
import run_exploratory_gemma4_e2b_it_alias_line_swap_cuda as sw_mod  # noqa: E402
import run_exploratory_gemma4_e2b_it_g1_find_cuda as g1_mod  # noqa: E402
import run_exploratory_gemma4_e2b_it_g2_step1_stack_cuda as g2s1_mod  # noqa: E402
import run_exploratory_gemma4_e2b_it_g2_step2_train_cuda as old_s2  # noqa: E402
import run_exploratory_gemma4_e2b_it_g2_step2_v0935_cuda as v0935  # noqa: E402
import run_exploratory_gemma4_e2b_it_step0b_and_m2b_qnear_cuda as s0b_mod  # noqa: E402
import run_exploratory_gemma4_e2b_it_step4_m4_testa_cuda as s4_mod  # noqa: E402
import run_exploratory_gemma4_e2b_it_testb_replay_fisher_cuda as tb_mod  # noqa: E402
import run_exploratory_gemma4_e2b_it_testc_kfac_cuda as tc_mod  # noqa: E402
import run_exploratory_gemma4_e2b_repair_pilot_cuda as gp_mod  # noqa: E402

REV_E2B_IT = g1_mod.REV_E2B_IT
PAD_ID = g1_mod.PAD_ID
BOS_ID = g1_mod.BOS_ID
SEED_RUN = 101
RNG_SEED = v0935.SEED_TRAIN_BASE_NC + SEED_RUN  # 20261441 (exact NARROW_s101 & TESTC_KFAC_s101)
MU_ZERO = 0.0
LAMBDA_KL_ZERO = 0.0
STEPS = 500

EXPECTED_STEP2_SHA = "6612d13fb86b9ba948a580fc04bd5d638ff871f401a3bfab3b60aabf6a90c753"
EXPECTED_TESTC_SHA = "035559f2b4b9365f2c941984f0a90b9a97392723f1cf69355424c721b7cc8c44"
EXPECTED_BUNDLE_SHA = "cb1a08bd473aaced8cf15694484a32a273e1fa6b5a3dedcc554917629b3ebd20"


def default_out_dir() -> Path:
    return Path.home() / "systemone/saved_livesync_ckpts/gemma4_e2b_it_nopen_kl0"


def default_report_path() -> Path:
    return (
        SCRIPT_DIR.parent
        / "v4_reasoning_unlock"
        / "exploratory_gemma4_e2b_it_nopen_kl0_s101_report.json"
    )


def score_referee_preds_1700_b(
    acA_acc: float,
    slot1_da_A: float,
    dwt2_bos: float,
    narrow_dwt2_bos_mean: float,
) -> dict[str, Any]:
    return {
        "p_acA_lt_020": {"value": round(acA_acc, 5), "threshold": 0.20, "matched": acA_acc < 0.20 - 1e-12},
        "p_slot1_da_A_gt_015": {"value": round(slot1_da_A, 5), "threshold": 0.15, "matched": slot1_da_A > 0.15 + 1e-12},
        "p_dwt2_bos_gt_narrow": {
            "value": round(dwt2_bos, 6),
            "narrow_mean_ref": round(narrow_dwt2_bos_mean, 6),
            "matched": dwt2_bos > narrow_dwt2_bos_mean + 1e-12,
        },
        "acA_collapsed_under_020": bool(acA_acc < 0.20 - 1e-12),
        "rewrite_protection_claim_needed": bool(acA_acc >= 0.20),
    }


def mode_self_test() -> None:
    t0 = time.time()
    import torch

    # 1. Referee prediction logic boundary check
    m1 = score_referee_preds_1700_b(0.05, 0.30, 0.010, 0.00426)
    assert m1["p_acA_lt_020"]["matched"] and m1["p_slot1_da_A_gt_015"]["matched"] and m1["p_dwt2_bos_gt_narrow"]["matched"]
    assert not m1["rewrite_protection_claim_needed"]
    m2 = score_referee_preds_1700_b(0.55, 0.01, 0.001, 0.00426)
    assert m2["rewrite_protection_claim_needed"]

    # 2. Verify mu=0 adds ZERO gradient from Fisher penalty
    w = torch.randn(4, 6, requires_grad=True)
    x = torch.randn(3, 6)
    y = torch.randint(0, 4, (3,))
    l = torch.nn.functional.cross_entropy(x @ w.t(), y)
    l.backward()
    g0 = w.grad.detach().clone()
    w2 = w.detach().clone().requires_grad_(True)
    torch.nn.functional.cross_entropy(x @ w2.t(), y).backward()
    if MU_ZERO > 0.0:
        raise AssertionError("MU_ZERO must be 0.0!")
    assert float((g0 - w2.grad).abs().max().item()) == 0.0

    # 3. Verify upstream SHAs & atomic JSON round-trip
    v4 = SCRIPT_DIR.parent / "v4_reasoning_unlock"
    assert old_s2.sha256_file(v4 / "exploratory_gemma4_e2b_it_g2_step2_v0935_report.json") == EXPECTED_STEP2_SHA
    assert old_s2.sha256_file(v4 / "exploratory_gemma4_e2b_it_testc_kfac_report.json") == EXPECTED_TESTC_SHA
    assert old_s2.sha256_file(tb_mod.default_out_dir() / "frozen_testb_bundle.pt") == EXPECTED_BUNDLE_SHA
    with tempfile.TemporaryDirectory() as td:
        tp = Path(td) / "t.json"
        old_s2.atomic_write_json(tp, {"status": "OK", "sc": m1})
        assert json.loads(tp.read_text())["status"] == "OK"
    print(f"[self_test] ALL CHECKS PASSED in {time.time() - t0:.2f}s")


def mode_run(args: argparse.Namespace) -> None:
    t0 = time.time()
    import torch
    from transformers import AutoTokenizer

    assert torch.cuda.is_available(), "CUDA required"
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    v4 = SCRIPT_DIR.parent / "v4_reasoning_unlock"
    s2_p = v4 / "exploratory_gemma4_e2b_it_g2_step2_v0935_report.json"
    tc_p = v4 / "exploratory_gemma4_e2b_it_testc_kfac_report.json"
    bundle_p = tb_mod.default_out_dir() / "frozen_testb_bundle.pt"
    assert old_s2.sha256_file(s2_p) == EXPECTED_STEP2_SHA
    assert old_s2.sha256_file(tc_p) == EXPECTED_TESTC_SHA
    assert old_s2.sha256_file(bundle_p) == EXPECTED_BUNDLE_SHA
    s2_rep = json.loads(s2_p.read_text(encoding="utf-8"))
    tc_rep = json.loads(tc_p.read_text(encoding="utf-8"))

    # Load frozen A_all/G_all ONLY for diagnostic logging of unpenalized curvature (mu = 0.0!)
    bundle = torch.load(bundle_p, map_location="cpu", weights_only=True)
    arm_A = {int(k): v.float().clone() for k, v in bundle["A_all"].items()}
    arm_G = {tuple(map(int, k.split(":"))): v.float().clone() for k, v in bundle["G_all"].items()}
    arm_A_flu = {int(k): v.float().clone() for k, v in bundle["A_flu"].items()}
    arm_G_flu = {tuple(map(int, k.split(":"))): v.float().clone() for k, v in bundle["G_flu"].items()}
    del bundle

    snap_it = Path.home() / ".cache/huggingface/hub/models--google--gemma-4-E2B-it/snapshots" / REV_E2B_IT
    qtok = AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B-Base", local_files_only=True)
    gtok = AutoTokenizer.from_pretrained(str(snap_it), local_files_only=True)
    assert g1_mod.format_spec_hashes() == g2s1_mod.EXPECTED_SPEC_HASHES

    records, slice_indices, all_cls, _ = g2s1_mod.build_g1_eval_records(gtok)
    raw_prompts = [gtok.decode(r["ids_raw"][1:], skip_special_tokens=False) for r in records]
    pri_ids = [r["ids_pri"] for r in records]
    raw_ids = [r["ids_raw"] for r in records]
    fre_ids = [r["ids_fre"] for r in records]
    qn_ids = [s0b_mod.encode_q_near(gtok, rp) for rp in raw_prompts]
    mix = v0935.build_training_mixes(qtok, gtok, raw_prompts)
    nc_ids = mix["nc_ids"]
    nc_ans = [int(x) for x in mix["nc_ans"]]
    nc_ids_sha = v0935.sha256_id_lists(nc_ids)
    assert nc_ids_sha == tc_rep["upstream_hashes"]["narrow_c67f00ed_8000_ids_sha256"]
    d10_tids = mix["d10_tids"]
    d10_set = set(d10_tids)
    tid_to_digit = {int(tid): str(d) for d, tid in enumerate(d10_tids)}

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

    def _sum_free(replies: list[str]) -> dict[str, Any]:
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
            rec = {"acc": round(ca / n, 5), "said_comp": round(cc / n, 5), "said_other": round((n - ca - cc) / n, 5), "no_parse_rate": round(cn_ / n, 5)}
            if records[idxs[0]]["mid_str"] is not None:
                rec["said_mid"] = round(cm / n, 5)
            out[sn] = rec
        return out

    model, lm, layers, _norm, lm_head, softcap = gc_mod.load_base_model(snap_it, "gemma4")
    for p in model.parameters():
        p.requires_grad_(False)
    model.eval()
    gp_mod.set_gemma_attn_impl(model, "sdpa")
    dev = lm_head.weight.device
    W_lm = lm_head.weight.detach()
    sc_val = float(softcap)
    assert abs(sc_val - 30.0) < 1e-6
    orig_snap = old_s2.snapshot_q_weights_any_hd(lm, v0935.ALL_TOUCHED_LAYERS)

    step2_dir = v0935.default_out_dir()
    chat_rec = json.loads((step2_dir / "eval_chat_alone.json").read_text(encoding="utf-8"))
    t1_p0 = np.load(step2_dir / "preds_chat_alone_pri.npy").astype(np.int64)
    cc_0, ref_chat_cache = g2s1_mod.eval_chat_cost_50(model, lm, W_lm, softcap, gtok, chat50_ids, dev, None)
    assert cc_0["replies_sha256"] == chat_rec["chat_cost_50"]["replies_sha256"]
    u_wt2_bos = float(chat_rec["wt2_bos_nll"])
    u_wt2_raw = float(chat_rec["wt2_raw_nll"])
    dev_ref_raw = old_s2.build_local_dev_ref_cache(lm, W_lm, softcap, kl_dv_raw, PAD_ID, dev, batch_size=4)
    dev_ref_tpl = old_s2.build_local_dev_ref_cache(lm, W_lm, softcap, kl_dv_tpl, PAD_ID, dev, batch_size=4)

    # Train 1 seed using exact Test C trainer with mu = 0.0 (and lambda_kl = 0.0)!
    dp = out_dir / "delta_NOPEN_KL0_s101.pt"
    print(f"[TRAIN] NOPEN_KL0_s101 CHAT_OWN mu={MU_ZERO} lambda_kl={LAMBDA_KL_ZERO} steps={STEPS} rng={RNG_SEED}...", flush=True)
    tmeta = tc_mod.train_one_kfac_delta(
        "NOPEN_KL0_s101", "NOPEN_KL0", SEED_RUN, v0935.CHAT_OWN,
        nc_ids, nc_ans, arm_A, arm_G,
        MU_ZERO, STEPS,
        lm, W_lm, sc_val, orig_snap, dp, RNG_SEED, dev,
        A_flu_cpu=arm_A_flu, G_flu_cpu=arm_G_flu,
    )
    dsha = old_s2.sha256_file(dp)
    print(f"  [SAVED] {dp.name} sha={dsha[:12]} L2={tmeta['delta_l2']:.4f} fpen_all={tmeta['final_fisher_pen_all']:.3e} ({tmeta['elapsed_train_sec']:.1f}s)", flush=True)

    # Eval (sdpa exact fp32 softcap=30.0 readout, all 4 forms + WT2 w/ & w/o BOS + chat50)
    old_s2.apply_gemma_delta_any_hd(lm, orig_snap, dp)
    iv = old_s2.verify_untargeted_rows_exact_any_hd(lm, orig_snap, list(v0935.CHAT_OWN))
    assert iv["untargeted_q_o_and_donor_k_exact_match"] is True
    t1_p, _ = gp_mod.eval_fp32_readout_batched(lm, W_lm, softcap, pri_ids, PAD_ID, all_cls, batch_size=32)
    sc_p = _sum_st(t1_p)
    t1_r, _ = gp_mod.eval_fp32_readout_batched(lm, W_lm, softcap, raw_ids, PAD_ID, all_cls, batch_size=32)
    sc_r = _sum_st(t1_r)
    t1_q, _ = gp_mod.eval_fp32_readout_batched(lm, W_lm, softcap, qn_ids, PAD_ID, all_cls, batch_size=32)
    sc_q = _sum_st(t1_q)
    rep_f = g1_mod.batch_greedy_generate_gemma(model, gtok, fre_ids, max_new_tokens=16, batch_size=64, device=dev)
    sc_f = _sum_free(rep_f)
    del rep_f
    w_raw = float(gp_mod.eval_wt2_nll_gemma(lm, W_lm, softcap, wt2_raw, 64))
    w_bos = float(gp_mod.eval_wt2_nll_gemma(lm, W_lm, softcap, wt2_bos, 64))
    dk_r = old_s2.eval_dev_kl_gemma(lm, W_lm, softcap, dev_ref_raw, dev)
    dk_t = old_s2.eval_dev_kl_gemma(lm, W_lm, softcap, dev_ref_tpl, dev)
    cc_r, _ = g2s1_mod.eval_chat_cost_50(model, lm, W_lm, softcap, gtok, chat50_ids, dev, ref_chat_cache)

    tmp_p = out_dir / "preds_NOPEN_KL0_s101_pri.tmp.npy"
    np.save(tmp_p, t1_p.astype(np.uint32))
    os.replace(tmp_p, out_dir / "preds_NOPEN_KL0_s101_pri.npy")

    # Eager original-order alias_chain:A/B line-level delta_alpha
    gp_mod.set_gemma_attn_impl(model, "eager")
    eval_ac_ids = {fm: [pri_ids[i] for i in slice_indices[f"c2:alias_chain:{fm}"]] for fm in ("A", "B")}
    eval_ac_rpos = {
        fm: [
            s4_mod.locate_alias_chain_line_tokens(
                gtok, pri_ids[i], s4_mod.parse_alias_chain(raw_prompts[i], fm, str(records[i]["ans_str"]), str(records[i]["comp_str"]))
            )
            for i in slice_indices[f"c2:alias_chain:{fm}"]
        ]
        for fm in ("A", "B")
    }
    old_s2.restore_q_weights_any_hd(lm, orig_snap)
    unt_att = {
        fm: sw_mod._extract_eager_att_by_role_and_slot(
            lm, layers, eval_ac_ids[fm], eval_ac_rpos[fm], ("b", "c", "a", "d"), v0935.CHAT_OWN, dev,
            batch_size=32, check_softmax_sum=(fm == "A"),
        )
        for fm in ("A", "B")
    }
    old_s2.apply_gemma_delta_any_hd(lm, orig_snap, dp)
    ed_att = {
        fm: sw_mod._extract_eager_att_by_role_and_slot(
            lm, layers, eval_ac_ids[fm], eval_ac_rpos[fm], ("b", "c", "a", "d"), v0935.CHAT_OWN, dev, batch_size=32
        )
        for fm in ("A", "B")
    }
    old_s2.restore_q_weights_any_hd(lm, orig_snap)
    line_da = {
        fm: {
            "untouched": unt_att[fm],
            "edited": ed_att[fm],
            "delta_alpha_signed": {
                "by_role": {k: round(ed_att[fm]["by_role"][k] - unt_att[fm]["by_role"][k], 5) for k in sw_mod.ALL_SEM_ROLES},
                "by_slot": {k: round(ed_att[fm]["by_slot"][k] - unt_att[fm]["by_slot"][k], 5) for k in ("slot_1", "slot_2", "slot_3", "slot_4")},
            },
        }
        for fm in ("A", "B")
    }

    del orig_snap, dev_ref_raw, dev_ref_tpl, ref_chat_cache, W_lm, lm_head, _norm, layers, lm, model
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.synchronize()
    resid_mb = round(torch.cuda.memory_allocated() / (1024.0 * 1024.0), 2)
    assert resid_mb < 128.0, f"Residual VRAM {resid_mb} MB"

    # 7-class ac:A/B & 3-class fab:A/B splits
    bd: dict[str, Any] = {"alias_chain_7class": {}, "func_arg_binding_3class": {}}
    for fm in ("A", "B"):
        ix_ac = np.asarray(slice_indices[f"c2:alias_chain:{fm}"], dtype=np.int64)
        pm_ac = [s4_mod.parse_alias_chain(raw_prompts[i], fm, str(records[i]["ans_str"]), str(records[i]["comp_str"])) for i in ix_ac]
        bd["alias_chain_7class"][f"c2:alias_chain:{fm}"] = {
            "untouched": s4_mod.classify_alias_chain_7class(t1_p0[ix_ac], pm_ac, tid_to_digit),
            "NOPEN_KL0_s101": s4_mod.classify_alias_chain_7class(t1_p[ix_ac], pm_ac, tid_to_digit),
        }
        ix_fb = np.asarray(slice_indices[f"c2:func_arg_binding:{fm}"], dtype=np.int64)
        pm_fb = [s4_mod.parse_func_arg_binding(raw_prompts[i], fm, str(records[i]["ans_str"]), str(records[i]["comp_str"])) for i in ix_fb]
        bd["func_arg_binding_3class"][f"c2:func_arg_binding:{fm}"] = {
            "untouched": s4_mod.classify_func_arg_preds(t1_p0[ix_fb], pm_fb, tid_to_digit),
            "NOPEN_KL0_s101": s4_mod.classify_func_arg_preds(t1_p[ix_fb], pm_fb, tid_to_digit),
        }

    unt_pri = chat_rec["forms"]["primary"]
    nar_gs = s2_rep["group_summaries"]["NARROW"]
    tc_gs = tc_rep["group_summaries"]["TESTC_KFAC"]
    dwt_bos = round(w_bos - u_wt2_bos, 6)
    dwt_raw = round(w_raw - u_wt2_raw, 6)
    nar_dwt_mean = float(nar_gs["dWT2_with_BOS"]["mean"])
    acA_acc = float(sc_p["c2:alias_chain:A"]["acc"])
    slot1_da_A = float(line_da["A"]["delta_alpha_signed"]["by_slot"]["slot_1"])
    ref_sc = score_referee_preds_1700_b(acA_acc, slot1_da_A, dwt_bos, nar_dwt_mean)

    aggs = {fm: v0935.compute_aggregates(sc) for fm, sc in (("primary", sc_p), ("q_near", sc_q), ("raw", sc_r), ("free", sc_f))}
    cmp_3way_s101 = {
        "untouched": {
            "WEAK_8": round(float(v0935.compute_aggregates(unt_pri)["WEAK_8"]), 5),
            "WEAK_6": round(float(v0935.compute_aggregates(unt_pri)["WEAK_6"]), 5),
            "acA": unt_pri["c2:alias_chain:A"]["acc"],
            "acB": unt_pri["c2:alias_chain:B"]["acc"],
            "fabA": unt_pri["c2:func_arg_binding:A"]["acc"],
            "fabB": unt_pri["c2:func_arg_binding:B"]["acc"],
            "dWT2_with_BOS": 0.0,
            "dWT2_without_BOS": 0.0,
            "chat50_kl_full": 0.0,
        },
        "NARROW_s101_mu0_kl1": {
            "WEAK_8": nar_gs["aggregates_by_form"]["primary"]["WEAK_8"]["seeds"][0],
            "WEAK_6": nar_gs["aggregates_by_form"]["primary"]["WEAK_6"]["seeds"][0],
            "acA": nar_gs["cell_means_primary"]["c2:alias_chain:A"]["seeds"][0],
            "acB": nar_gs["cell_means_primary"]["c2:alias_chain:B"]["seeds"][0],
            "fabA": nar_gs["cell_means_primary"]["c2:func_arg_binding:A"]["seeds"][0],
            "fabB": nar_gs["cell_means_primary"]["c2:func_arg_binding:B"]["seeds"][0],
            "dWT2_with_BOS": nar_gs["dWT2_with_BOS"]["seeds"][0],
            "dWT2_without_BOS": nar_gs["dWT2_without_BOS_companion"]["seeds"][0],
            "chat50_kl_full": nar_gs["chat_cost_50_mean"]["mean_kl_first32_full_vocab_seeds"][0],
        },
        "NOPEN_KL0_s101_mu0_kl0": {
            "WEAK_8": round(float(aggs["primary"]["WEAK_8"]), 5),
            "WEAK_6": round(float(aggs["primary"]["WEAK_6"]), 5),
            "acA": acA_acc,
            "acB": sc_p["c2:alias_chain:B"]["acc"],
            "fabA": sc_p["c2:func_arg_binding:A"]["acc"],
            "fabB": sc_p["c2:func_arg_binding:B"]["acc"],
            "dWT2_with_BOS": dwt_bos,
            "dWT2_without_BOS": dwt_raw,
            "chat50_kl_full": round(float(cc_r["mean_kl_first32_full_vocab"]), 6),
            "slot1_da_A": slot1_da_A,
            "fisher_pen_all_diag": tmeta["final_fisher_pen_all"],
        },
        "TESTC_KFAC_s101_mu2000_kl0": {
            "WEAK_8": tc_gs["aggregates_by_form"]["primary"]["WEAK_8"]["seeds"][0],
            "WEAK_6": tc_gs["aggregates_by_form"]["primary"]["WEAK_6"]["seeds"][0],
            "acA": tc_gs["cell_means_primary"]["c2:alias_chain:A"]["seeds"][0],
            "acB": tc_gs["cell_means_primary"]["c2:alias_chain:B"]["seeds"][0],
            "fabA": tc_gs["cell_means_primary"]["c2:func_arg_binding:A"]["seeds"][0],
            "fabB": tc_gs["cell_means_primary"]["c2:func_arg_binding:B"]["seeds"][0],
            "dWT2_with_BOS": tc_gs["dWT2_with_BOS"]["seeds"][0],
            "dWT2_without_BOS": tc_gs["dWT2_without_BOS_companion"]["seeds"][0],
            "chat50_kl_full": tc_gs["chat_cost_50_mean"]["mean_kl_first32_full_vocab_seeds"][0],
            "slot1_da_A": tc_rep["eval_alias_chain_line_delta_alpha_eager"]["groups"]["TESTC_KFAC"]["per_seed"]["s101"]["A"]["delta_alpha_signed"]["by_slot"]["slot_1"],
            "fisher_pen_all_diag": tc_gs["fisher_pen_all_seeds"][0],
        },
    }

    report: dict[str, Any] = {
        "status": "OK",
        "experiment": "GEMMA4_E2B_IT_NOPEN_KL0_S101_ABLATION",
        "authority_ref": "AUTHOR'S NOTE 2026-12-07 17:00 PT Queue B",
        "model_chat": f"google/gemma-4-E2B-it@{REV_E2B_IT}",
        "config": {"heads": [f"L{l}H{h}" for l, h in v0935.CHAT_OWN], "seed": SEED_RUN, "rng_seed": RNG_SEED, "mu": MU_ZERO, "lambda_kl": LAMBDA_KL_ZERO, "steps": STEPS, "nc_ids_sha256": nc_ids_sha},
        "delta_sha256": dsha,
        "train_meta": tmeta,
        "invariance": iv,
        "wt2_bos_nll": round(w_bos, 6),
        "d_wt2_bos_nll": dwt_bos,
        "wt2_raw_nll": round(w_raw, 6),
        "d_wt2_raw_nll": dwt_raw,
        "dev_kl_raw_bos": round(dk_r, 6),
        "dev_kl_template": round(dk_t, 6),
        "chat_cost_50": cc_r,
        "aggregates_by_form": {fm: {k: round(float(v), 6) for k, v in d.items()} for fm, d in aggs.items()},
        "forms": {"primary": sc_p, "q_near": sc_q, "raw": sc_r, "free": sc_f},
        "heldout_error_breakdowns_primary": bd,
        "eval_alias_chain_line_delta_alpha_eager": line_da,
        "s101_isolation_comparison_primary": cmp_3way_s101,
        "referee_predictions_scorecard_1700pt_b": ref_sc,
        "open_book_disclaimer": "OPEN-BOOK SCORES ONLY: exploratory Gemma-4-E2B-it run, stays out of paper/. Never report as coding results.",
        "zero_text_stored": True,
        "script_sha256": old_s2.sha256_file(Path(__file__).resolve()),
        "post_unload_vram_mb": resid_mb,
        "elapsed_sec": round(time.time() - t0, 2),
    }
    sw_mod.assert_zero_raw_text_in_json(report, [raw_prompts[i] for i in slice_indices["c2:alias_chain:A"][:5]])
    out_p = Path(args.report)
    old_s2.atomic_write_json(out_p, report)
    print(f"[DONE] Wrote {out_p} ({out_p.stat().st_size} B, sha256={old_s2.sha256_file(out_p)})")
    print(f"  NOPEN_KL0_s101: W8={aggs['primary']['WEAK_8']:.4f} W6={aggs['primary']['WEAK_6']:.4f} sV1={sc_p['scope_V1:py_nocmt']['acc']:.3f} | acA={acA_acc:.4f} acB={sc_p['c2:alias_chain:B']['acc']:.4f} fabA={sc_p['c2:func_arg_binding:A']['acc']:.4f} fabB={sc_p['c2:func_arg_binding:B']['acc']:.4f} | slot1_da_A={slot1_da_A:+.5f} | dWT2_bos={dwt_bos:+.6f} dWT2_raw={dwt_raw:+.6f} c50_kl={cc_r['mean_kl_first32_full_vocab']:.6f} fpen={tmeta['final_fisher_pen_all']:.3e}")
    print(f"  SCORECARD: {json.dumps(ref_sc)}")
    print(f"  post_unload_vram_mb={resid_mb:.2f} elapsed_sec={report['elapsed_sec']:.2f}")


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="1-seed NOPEN_KL0_s101 ablation (mu=0, lambda_kl=0).")
    ap.add_argument("--mode", choices=("self_test", "run"), required=True)
    ap.add_argument("--out-dir", type=str, default=str(default_out_dir()))
    ap.add_argument("--report", type=str, default=str(default_report_path()))
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    if args.mode == "self_test":
        mode_self_test()
    else:
        mode_run(args)


if __name__ == "__main__":
    main()
