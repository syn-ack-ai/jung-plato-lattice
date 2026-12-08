#!/usr/bin/env python3
"""Forward-only IEEE fp32 L15-tail chat50 KL companion for Item F (GRADNORM_TOP3, 3 seeds).

Keeps the already-verified shared 4-arm runner (1dd3cc19) byte-for-byte untouched while
providing the mandatory post-89851fa IEEE fp32 L15-tail chat50 KL & teacher-forced fp32 id48
readout (allow_tf32 = False) for:
  - GRADNORM_TOP3 s101, s102, s103 (step 500) + s101 step 100
  - GRADNORM_TOP3 per-head solos (L24H7, L20H3, L18H7) on s101, s102, s103 (+ additivity ratio)
  - S_HEAD_TOP3 s101, s102, s103 (step 500; parity-checks s101 vs 89851fa 7.41201968e-05!)
  - ZERO_CONTROL (scale = 0.0 -> KL == 0.0, id48 == 1.0)

Also records the 20:02 PT Item F blind chat-KL sub-prediction under TRUE fp32 L15-tail
(GRADNORM_TOP3 3-seed mean > S_HEAD_TOP3 3-seed mean) alongside noting that 1dd3cc19's
internal bf16 threshold (> 0.000645) belongs to the retired pre-89851fa bf16 era.
Zero raw prompt/reply text stored; 0 paper/ diffs.
"""
from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import run_exploratory_gap_census_and_teacher_aim_cuda as gc_mod  # noqa: E402
import run_exploratory_gemma4_e2b_it_chat50_fp32_cuda as c50_mod  # noqa: E402
import run_exploratory_gemma4_e2b_it_g1_find_cuda as g1_mod  # noqa: E402
import run_exploratory_gemma4_e2b_it_g2_step1_stack_cuda as g2s1_mod  # noqa: E402
import run_exploratory_gemma4_e2b_it_g2_step2_train_cuda as old_s2  # noqa: E402
import run_exploratory_gemma4_e2b_it_g2_step2_v0935_cuda as v0935  # noqa: E402
import run_exploratory_gemma4_e2b_it_testd_d0_curvature_cuda as d0_mod  # noqa: E402
import run_exploratory_gemma4_e2b_repair_pilot_cuda as gp_mod  # noqa: E402

REV_E2B_IT = g1_mod.REV_E2B_IT
SEEDS_3: tuple[int, int, int] = (101, 102, 103)
GRADNORM_HEADS: tuple[tuple[int, int], ...] = ((24, 7), (20, 3), (18, 7))
TOP3_HEADS: tuple[tuple[int, int], ...] = ((24, 7), (24, 3), (15, 1))
TOUCHED_LAYERS: tuple[int, ...] = (15, 18, 20, 24)
COMMON_START_LAYER = 15

EXPECTED_STEP2_SHA = "6612d13fb86b9ba948a580fc04bd5d638ff871f401a3bfab3b60aabf6a90c753"
EXPECTED_C50_FP32_REP_SHA = "1e19f29f8bb208244218f0454eea84a9d0511b9b4326b2dd1ad7fe9ef34a64eb"
EXPECTED_FU_SCRIPT_SHA = "1dd3cc19716b138e30ca42b42b99d80b42dd5d6f36287a24876f1f5f2fe7863e"


def default_v4_dir() -> Path:
    return SCRIPT_DIR.parent / "v4_reasoning_unlock"


def default_report_path() -> Path:
    return default_v4_dir() / "exploratory_gemma4_e2b_it_gradnorm_top3_chat50_fp32_report.json"


def summarize_3seed_fp32(per_seed: dict[str, dict[str, Any]]) -> dict[str, Any]:
    kls = [float(per_seed[f"s{s}"]["mean_kl_first32_full_vocab"]) for s in SEEDS_3]
    kls_f = [float(per_seed[f"s{s}"]["mean_kl_first32_fp32ref_full_vocab"]) for s in SEEDS_3]
    kls_48 = [float(per_seed[f"s{s}"]["mean_kl_full48_fp32ref_full_vocab"]) for s in SEEDS_3]
    id48 = [float(per_seed[f"s{s}"]["frac_identical_tok_seq_48"]) for s in SEEDS_3]
    id32 = [float(per_seed[f"s{s}"]["frac_identical_tok_seq_32"]) for s in SEEDS_3]
    return {
        "mean_kl_first32_full_vocab_mean": float(f"{float(np.mean(kls)):.8e}"),
        "mean_kl_first32_full_vocab_std": float(f"{float(np.std(kls, ddof=1)):.8e}"),
        "mean_kl_first32_full_vocab_seeds": [float(f"{x:.8e}") for x in kls],
        "mean_kl_first32_fp32ref_mean": float(f"{float(np.mean(kls_f)):.8e}"),
        "mean_kl_full48_fp32ref_mean": float(f"{float(np.mean(kls_48)):.8e}"),
        "frac_identical_tok_seq_48_mean": round(float(np.mean(id48)), 5),
        "frac_identical_tok_seq_48_seeds": id48,
        "frac_identical_tok_seq_32_mean": round(float(np.mean(id32)), 5),
    }


def mode_self_test() -> None:
    v4 = default_v4_dir()
    ck = Path.home() / "systemone/saved_livesync_ckpts"
    assert old_s2.sha256_file(SCRIPT_DIR / "run_exploratory_gemma4_e2b_it_shead_followups_cuda.py") == EXPECTED_FU_SCRIPT_SHA
    assert old_s2.sha256_file(v4 / "exploratory_gemma4_e2b_it_g2_step2_v0935_report.json") == EXPECTED_STEP2_SHA
    c50_p = v4 / "exploratory_gemma4_e2b_it_chat50_fp32_report.json"
    assert old_s2.sha256_file(c50_p) == EXPECTED_C50_FP32_REP_SHA
    ref_kl = float(json.loads(c50_p.read_text(encoding="utf-8"))["part_c_s101_solo_set_summary"]["S_HEAD_TOP3"]["joint_fp32_kl"])
    assert abs(ref_kl - 7.41201968e-05) < 1e-11, ref_kl
    for s in SEEDS_3:
        assert (ck / f"gemma4_e2b_it_shead_arm/delta_S_HEAD_TOP3_s{s}.pt").is_file()
    fake = {
        f"s{s}": {
            "mean_kl_first32_full_vocab": 1e-5 * i,
            "mean_kl_first32_fp32ref_full_vocab": 1e-5 * i,
            "mean_kl_full48_fp32ref_full_vocab": 1.2e-5 * i,
            "frac_identical_tok_seq_48": 0.94,
            "frac_identical_tok_seq_32": 0.96,
        }
        for i, s in enumerate(SEEDS_3, 1)
    }
    sm = summarize_3seed_fp32(fake)
    assert abs(sm["mean_kl_first32_full_vocab_mean"] - 2e-5) < 1e-12
    print(f"SELF_TEST_OK: 1dd3cc19 untouched, 89851fa ref S_HEAD_TOP3 s101={ref_kl:.8e}, S_HEAD_TOP3 3 ckpts ok.")


def mode_run(args: argparse.Namespace) -> None:
    import torch
    from transformers import AutoTokenizer

    t0 = time.time()
    assert torch.cuda.is_available()
    v4 = default_v4_dir()
    ck = Path.home() / "systemone/saved_livesync_ckpts"
    rep_path = Path(args.report_path) if args.report_path else default_report_path()

    assert old_s2.sha256_file(SCRIPT_DIR / "run_exploratory_gemma4_e2b_it_shead_followups_cuda.py") == EXPECTED_FU_SCRIPT_SHA
    s2_rep = json.loads((v4 / "exploratory_gemma4_e2b_it_g2_step2_v0935_report.json").read_text(encoding="utf-8"))
    assert old_s2.sha256_file(v4 / "exploratory_gemma4_e2b_it_g2_step2_v0935_report.json") == EXPECTED_STEP2_SHA
    c50_rep = json.loads((v4 / "exploratory_gemma4_e2b_it_chat50_fp32_report.json").read_text(encoding="utf-8"))
    assert old_s2.sha256_file(v4 / "exploratory_gemma4_e2b_it_chat50_fp32_report.json") == EXPECTED_C50_FP32_REP_SHA
    ref_top3_s101_kl = float(c50_rep["part_c_s101_solo_set_summary"]["S_HEAD_TOP3"]["joint_fp32_kl"])

    gn_rep_p = v4 / "exploratory_gemma4_e2b_it_gradnorm_top3_report.json"
    assert gn_rep_p.is_file(), f"Run unchanged 1dd3cc19 --arm gradnorm_top3 first: missing {gn_rep_p}"
    gn_rep_sha = old_s2.sha256_file(gn_rep_p)

    # Verify all checkpoints exist
    gn_dir = ck / "gemma4_e2b_it_gradnorm_top3"
    t3_dir = ck / "gemma4_e2b_it_shead_arm"
    delta_shas: dict[str, str] = {}
    for s in SEEDS_3:
        for p in (gn_dir / f"delta_GRADNORM_TOP3_s{s}.pt", t3_dir / f"delta_S_HEAD_TOP3_s{s}.pt"):
            assert p.is_file(), p
    gn_s101_100 = gn_dir / "delta_GRADNORM_TOP3_s101_step100.pt"
    assert gn_s101_100.is_file(), gn_s101_100

    # Prepare chat50 prompt token ids
    snap_it = Path.home() / ".cache/huggingface/hub/models--google--gemma-4-E2B-it/snapshots" / REV_E2B_IT
    gtok = AutoTokenizer.from_pretrained(str(snap_it), local_files_only=True)
    chat50_p = v0935.default_chat50_path()
    assert old_s2.sha256_file(chat50_p) == v0935.EXPECTED_CHAT50_SHA
    chat50_reqs = list(json.loads(chat50_p.read_text(encoding="utf-8"))["requests"])
    chat50_ids = [
        gtok.encode(gtok.apply_chat_template([{"role": "user", "content": r}], tokenize=False, add_generation_prompt=True, enable_thinking=False), add_special_tokens=False)
        for r in chat50_reqs
    ]

    model, lm, _layers, _norm, lm_head, softcap = gc_mod.load_base_model(snap_it, "gemma4")
    for p in model.parameters():
        p.requires_grad_(False)
    model.eval()
    gp_mod.set_gemma_attn_impl(model, "sdpa")
    dev = lm_head.weight.device
    W_lm = lm_head.weight.detach()
    sc_val = float(softcap)

    chat_rec = json.loads((ck / "gemma4_e2b_it_g2_step2_v0935/eval_chat_alone.json").read_text(encoding="utf-8"))
    cc_0, ref_chat_cache = g2s1_mod.eval_chat_cost_50(model, lm, W_lm, softcap, gtok, chat50_ids, dev, None)
    assert cc_0["replies_sha256"] == chat_rec["chat_cost_50"]["replies_sha256"]

    print("[FP32 CTX] Building shared L15 IEEE fp32 tail (allow_tf32=False, touched L15/18/20/24)...", flush=True)
    ctx = c50_mod.build_chat50_fp32_context(
        model, lm, W_lm, sc_val, gtok, chat50_ids, ref_chat_cache,
        TOUCHED_LAYERS, COMMON_START_LAYER, dev, batch_size=10,
    )
    z_chk = c50_mod.eval_chat50_fp32_cached(ctx, lm, {}, dev, scale=0.0)
    assert z_chk["mean_kl_first32_full_vocab"] == 0.0 and z_chk["frac_identical_tok_seq_48"] == 1.0, z_chk

    t3_per_seed: dict[str, Any] = {}
    for s in SEEDS_3:
        dp = t3_dir / f"delta_S_HEAD_TOP3_s{s}.pt"
        dq, _, sha_ = d0_mod.load_delta_dq(dp)
        delta_shas[f"S_HEAD_TOP3_s{s}"] = sha_
        res = c50_mod.eval_chat50_fp32_cached(ctx, lm, dq, dev, scale=1.0)
        t3_per_seed[f"s{s}"] = res
        print(f"  [S_HEAD_TOP3 s{s}]   fp32_kl={res['mean_kl_first32_full_vocab']:.6e} id48={res['frac_identical_tok_seq_48']:.2f}", flush=True)
        del dq
    parity_diff = abs(float(t3_per_seed["s101"]["mean_kl_first32_full_vocab"]) - ref_top3_s101_kl)
    assert parity_diff < 1e-10, (t3_per_seed["s101"]["mean_kl_first32_full_vocab"], ref_top3_s101_kl, parity_diff)
    print(f"  [PARITY vs 89851fa] S_HEAD_TOP3 s101 abs_diff={parity_diff:.3e} PASS", flush=True)

    gn_per_seed: dict[str, Any] = {}
    gn_solos: dict[str, dict[str, Any]] = {f"L{l}H{h}": {} for l, h in GRADNORM_HEADS}
    additivity: dict[str, Any] = {}
    for s in SEEDS_3:
        dp = gn_dir / f"delta_GRADNORM_TOP3_s{s}.pt"
        dq, _, sha_ = d0_mod.load_delta_dq(dp)
        delta_shas[f"GRADNORM_TOP3_s{s}"] = sha_
        res = c50_mod.eval_chat50_fp32_cached(ctx, lm, dq, dev, scale=1.0)
        gn_per_seed[f"s{s}"] = res
        sum_s = 0.0
        for lh in GRADNORM_HEADS:
            hn = f"L{lh[0]}H{lh[1]}"
            r_h = c50_mod.eval_chat50_fp32_cached(ctx, lm, {lh: dq[lh]}, dev, scale=1.0)
            r_h["head_l2_fp32"] = round(float(dq[lh].float().norm().item()), 6)
            r_h["share_of_joint_kl"] = round(float(r_h["mean_kl_first32_full_vocab"]) / max(float(res["mean_kl_first32_full_vocab"]), 1e-30), 5)
            gn_solos[hn][f"s{s}"] = r_h
            sum_s += float(r_h["mean_kl_first32_full_vocab"])
        jkl = float(res["mean_kl_first32_full_vocab"])
        additivity[f"s{s}"] = {"joint_kl": float(f"{jkl:.8e}"), "sum_solo_kl": float(f"{sum_s:.8e}"), "ratio_sum_over_joint": round(sum_s / max(jkl, 1e-30), 5)}
        print(
            f"  [GRADNORM_TOP3 s{s}] fp32_kl={jkl:.6e} id48={res['frac_identical_tok_seq_48']:.2f} "
            f"| solos: " + ", ".join(f"L{l}H{h}={gn_solos[f'L{l}H{h}'][f's{s}']['share_of_joint_kl']*100:.1f}%" for l, h in GRADNORM_HEADS)
            + f" (sum/joint={additivity[f's{s}']['ratio_sum_over_joint']:.3f}x)",
            flush=True,
        )
        del dq

    dq100, _, sha100 = d0_mod.load_delta_dq(gn_s101_100)
    delta_shas["GRADNORM_TOP3_s101_step100"] = sha100
    gn_s101_100_res = c50_mod.eval_chat50_fp32_cached(ctx, lm, dq100, dev, scale=1.0)
    del dq100

    ref_meta = dict(ctx["meta"])
    c50_mod.release_chat50_fp32_context(ctx)
    del ref_chat_cache, W_lm, lm_head, _norm, _layers, lm, model
    gc.collect(); torch.cuda.empty_cache(); torch.cuda.synchronize()
    resid_mb = round(torch.cuda.memory_allocated() / (1024.0 * 1024.0), 2)
    assert resid_mb < 128.0, f"Residual VRAM {resid_mb} MB >= 128 MB"

    t3_sum = summarize_3seed_fp32(t3_per_seed)
    gn_sum = summarize_3seed_fp32(gn_per_seed)
    solo_sum = {
        hn: {
            **summarize_3seed_fp32(gn_solos[hn]),
            "head_l2_mean": round(float(np.mean([gn_solos[hn][f"s{s}"]["head_l2_fp32"] for s in SEEDS_3])), 6),
            "mean_share_of_joint_kl": round(float(np.mean([gn_solos[hn][f"s{s}"]["share_of_joint_kl"] for s in SEEDS_3])), 5),
        }
        for hn in gn_solos
    }
    ratio_gn_over_t3 = float(gn_sum["mean_kl_first32_full_vocab_mean"]) / max(float(t3_sum["mean_kl_first32_full_vocab_mean"]), 1e-30)

    report = {
        "status": "OK",
        "experiment": "gradnorm_top3_chat50_fp32_companion",
        "authority_ref": "AUTHOR'S NOTE 2026-12-07 22:05 PT & 2026-12-08 06:44 PT (Item F with fp32 L15-tail chat50 KL)",
        "model_chat": f"google/gemma-4-E2B-it@{REV_E2B_IT}",
        "open_book_disclaimer": "Exploratory fluency audit only (0 paper/ diffs; zero raw prompt/reply text stored).",
        "zero_text_stored": True,
        "protocol": {"common_start_layer": COMMON_START_LAYER, "allow_tf32": False, "touched_layers": list(TOUCHED_LAYERS), "reference_meta": ref_meta},
        "parity_checks": {
            "zero_control_kl": z_chk["mean_kl_first32_full_vocab"],
            "zero_control_id48": z_chk["frac_identical_tok_seq_48"],
            "s_head_top3_s101_expected_89851fa": ref_top3_s101_kl,
            "s_head_top3_s101_observed": float(t3_per_seed["s101"]["mean_kl_first32_full_vocab"]),
            "s_head_top3_s101_abs_diff": float(f"{parity_diff:.3e}"),
        },
        "upstream_hashes": {
            "shead_followups_script_untouched": EXPECTED_FU_SCRIPT_SHA,
            "gradnorm_top3_report": gn_rep_sha,
            "chat50_fp32_89851fa_report": EXPECTED_C50_FP32_REP_SHA,
            "step2_report": EXPECTED_STEP2_SHA,
            "deltas": delta_shas,
        },
        "comparison_3seed_mean_fp32": {
            "GRADNORM_TOP3_kl_mean": gn_sum["mean_kl_first32_full_vocab_mean"],
            "S_HEAD_TOP3_kl_mean": t3_sum["mean_kl_first32_full_vocab_mean"],
            "ratio_GRADNORM_over_TOP3": round(ratio_gn_over_t3, 5),
            "GRADNORM_gt_TOP3_fp32": bool(gn_sum["mean_kl_first32_full_vocab_mean"] > t3_sum["mean_kl_first32_full_vocab_mean"]),
            "GRADNORM_id48_mean": gn_sum["frac_identical_tok_seq_48_mean"],
            "S_HEAD_TOP3_id48_mean": t3_sum["frac_identical_tok_seq_48_mean"],
            "note_legacy_bf16_retired": "1dd3cc19's internal c50kl > 0.000645 check used pre-89851fa bf16 chat50 KL (retired for comparisons < 1e-3); use this IEEE fp32 L15-tail readout.",
        },
        "GRADNORM_TOP3": {"summary_3seed": gn_sum, "per_seed_step500": gn_per_seed, "s101_step100": gn_s101_100_res, "additivity_by_seed": additivity, "additivity_mean_ratio": round(float(np.mean([additivity[f"s{s}"]["ratio_sum_over_joint"] for s in SEEDS_3])), 5), "per_head_solos_summary": solo_sum, "per_head_solos_per_seed": gn_solos},
        "S_HEAD_TOP3": {"summary_3seed": t3_sum, "per_seed_step500": t3_per_seed},
        "post_unload_vram_mb": resid_mb,
        "elapsed_sec": round(time.time() - t0, 2),
        "script_sha256": old_s2.sha256_file(Path(__file__)),
    }
    old_s2.atomic_write_json(rep_path, report)
    rep_sha = old_s2.sha256_file(rep_path)
    print(
        f"\n[DONE GRADNORM_TOP3_CHAT50_FP32] {rep_path.name} ({rep_path.stat().st_size} B, SHA={rep_sha}) "
        f"in {report['elapsed_sec']:.1f}s | GN={gn_sum['mean_kl_first32_full_vocab_mean']:.3e} vs "
        f"TOP3={t3_sum['mean_kl_first32_full_vocab_mean']:.3e} ({ratio_gn_over_t3:.2f}x) | post_vram={resid_mb} MB",
        flush=True,
    )


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="IEEE fp32 L15-tail chat50 KL companion for Item F (GRADNORM_TOP3).")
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
