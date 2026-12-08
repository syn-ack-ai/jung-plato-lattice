#!/usr/bin/env python3
"""21:02 PT Item A: Per-head chat drift (solo-head ablation on saved TOP3 & LAYER_LOW3 deltas).

Implements AUTHOR'S NOTE 2026-12-07 21:02 PT item A:
  - Forward-only, ZERO training.
  - Applies each saved head delta ALONE (s101, s102, s103) for:
      * S_HEAD_TOP3 (L24H7, L24H3, L15H1) — 3002729
      * LAYER_LOW3  (L24H5, L24H6, L15H0) — 3ec1c08
    (18 solo evaluations + s101 joint parity verification against committed reports).
  - Measures chat50 KL (mean_kl_first32_full_vocab + frac_identical_text), dWT2 with BOS
    (untouched 5.206671), dWT2 without BOS (descriptive companion, untouched 9.733856),
    each head's saved float64 L2 norm, solo/joint chat50 KL share, and the
    sum(solo chat50 KL) / joint chat50 KL additivity ratio.
  - Scores blind 21:02 PT item A referee prediction (scored on 3-seed means; per-seed reported):
      the layer-15 head alone gives >= 50% of its set's full chat50 KL in BOTH sets.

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
import run_exploratory_gemma4_e2b_it_testd_d0_curvature_cuda as d0_mod  # noqa: E402
import run_exploratory_gemma4_e2b_repair_pilot_cuda as gp_mod  # noqa: E402

REV_E2B_IT = g1_mod.REV_E2B_IT
BOS_ID = g1_mod.BOS_ID
SEEDS = (101, 102, 103)
TOUCHED_LAYERS = (15, 24)

S_HEAD_TOP3 = ((24, 7), (24, 3), (15, 1))
LAYER_LOW3 = ((24, 5), (24, 6), (15, 0))

EXPECTED_SHEAD_ARM_SHA = "42b6c733352c3986ab0ea44b8b07f2b5de7df1dd891db0e690e70e27ea464375"
EXPECTED_LAYER_LOW3_SHA = "4317a3d838c8bcb336fa19f9ed334c0b857b7beabd101e3ad9031ae7013f55e2"


def default_v4_dir() -> Path:
    return SCRIPT_DIR.parent / "v4_reasoning_unlock"


def default_report_path() -> Path:
    return default_v4_dir() / "exploratory_gemma4_e2b_it_perhead_chat_drift_report.json"


def summarize_set_drift(
    set_name: str,
    heads: tuple[tuple[int, int], ...],
    joint_kl_by_seed: dict[int, float],
    joint_ident_by_seed: dict[int, float],
    joint_dwt_bos_by_seed: dict[int, float],
    solo_recs: dict[str, dict[int, dict[str, Any]]],
) -> dict[str, Any]:
    """Summarize per-head solo drift, share of joint (ratio of 3-seed means + mean of per-seed), & additivity."""
    j_kls = [joint_kl_by_seed[s] for s in SEEDS]
    j_kl_mean = float(np.mean(j_kls))
    j_id_mean = float(np.mean([joint_ident_by_seed[s] for s in SEEDS]))
    j_dw_mean = float(np.mean([joint_dwt_bos_by_seed[s] for s in SEEDS]))

    per_head_out: dict[str, Any] = {}
    for li, hi in heads:
        hn = f"L{li}H{hi}"
        skls = [solo_recs[hn][s]["chat50_kl"] for s in SEEDS]
        sids = [solo_recs[hn][s]["chat50_ident"] for s in SEEDS]
        sdwb = [solo_recs[hn][s]["d_wt2_bos_nll"] for s in SEEDS]
        sdwr = [solo_recs[hn][s]["d_wt2_raw_nll"] for s in SEEDS]
        sl2s = [solo_recs[hn][s]["head_l2"] for s in SEEDS]
        sh_per_seed = [sk / jk for sk, jk in zip(skls, j_kls)]
        sk_mean = float(np.mean(skls))
        per_head_out[hn] = {
            "layer": li,
            "h": hi,
            "head_l2_mean": round(float(np.mean(sl2s)), 6),
            "head_l2_seeds": [round(x, 6) for x in sl2s],
            "chat50_kl_mean": round(sk_mean, 6),
            "chat50_kl_seeds": [round(x, 6) for x in skls],
            "share_of_joint_ratio_of_means": round(sk_mean / j_kl_mean, 6),
            "share_of_joint_mean_of_seeds": round(float(np.mean(sh_per_seed)), 6),
            "share_of_joint_seeds": [round(x, 6) for x in sh_per_seed],
            "n_seeds_ge_50pct": int(sum(x >= 0.50 for x in sh_per_seed)),
            "chat50_ident_mean": round(float(np.mean(sids)), 5),
            "chat50_ident_seeds": [round(x, 5) for x in sids],
            "d_wt2_bos_mean": round(float(np.mean(sdwb)), 6),
            "d_wt2_bos_seeds": [round(x, 6) for x in sdwb],
            "d_wt2_raw_mean_descriptive": round(float(np.mean(sdwr)), 6),
            "d_wt2_raw_seeds_descriptive": [round(x, 6) for x in sdwr],
        }

    sum_solo_seeds = [sum(solo_recs[f"L{li}H{hi}"][s]["chat50_kl"] for li, hi in heads) for s in SEEDS]
    add_ratios = [ss / jk for ss, jk in zip(sum_solo_seeds, j_kls)]
    sum_solo_mean = float(np.mean(sum_solo_seeds))
    return {
        "set_name": set_name,
        "heads": [f"L{li}H{hi}" for li, hi in heads],
        "joint_chat50_kl_mean": round(j_kl_mean, 6),
        "joint_chat50_kl_seeds": [round(x, 6) for x in j_kls],
        "joint_chat50_ident_mean": round(j_id_mean, 5),
        "joint_d_wt2_bos_mean": round(j_dw_mean, 6),
        "sum_of_solos_chat50_kl_mean": round(sum_solo_mean, 6),
        "sum_of_solos_chat50_kl_seeds": [round(x, 6) for x in sum_solo_seeds],
        "additivity_ratio_sum_solos_over_joint_ratio_of_means": round(sum_solo_mean / j_kl_mean, 6),
        "additivity_ratio_mean_of_seeds": round(float(np.mean(add_ratios)), 6),
        "additivity_ratio_seeds": [round(x, 6) for x in add_ratios],
        "per_head": per_head_out,
    }


def score_referee_2102pt_a(top3_sum: dict[str, Any], low3_sum: dict[str, Any]) -> dict[str, Any]:
    """Score blind 21:02 PT item A referee prediction on 3-seed means."""
    t_sh = float(top3_sum["per_head"]["L15H1"]["share_of_joint_ratio_of_means"])
    l_sh = float(low3_sum["per_head"]["L15H0"]["share_of_joint_ratio_of_means"])
    ok_t = bool(t_sh >= 0.50)
    ok_l = bool(l_sh >= 0.50)
    return {
        "status": "BLIND_BEFORE_PREREG_AND_RUN",
        "authority": "AUTHOR'S NOTE 2026-12-07 21:02 PT item A",
        "n_matched": int(ok_t) + int(ok_l),
        "n_total": 2,
        "overall_match": bool(ok_t and ok_l),
        "checks": {
            "TOP3_L15H1_ge_50pct_of_joint_mean": {
                "match": ok_t,
                "ratio_of_means": t_sh,
                "mean_of_seed_ratios": top3_sum["per_head"]["L15H1"]["share_of_joint_mean_of_seeds"],
                "per_seed_ratios": top3_sum["per_head"]["L15H1"]["share_of_joint_seeds"],
                "n_seeds_ge_50pct": top3_sum["per_head"]["L15H1"]["n_seeds_ge_50pct"],
            },
            "LAYER_LOW3_L15H0_ge_50pct_of_joint_mean": {
                "match": ok_l,
                "ratio_of_means": l_sh,
                "mean_of_seed_ratios": low3_sum["per_head"]["L15H0"]["share_of_joint_mean_of_seeds"],
                "per_seed_ratios": low3_sum["per_head"]["L15H0"]["share_of_joint_seeds"],
                "n_seeds_ge_50pct": low3_sum["per_head"]["L15H0"]["n_seeds_ge_50pct"],
            },
        },
    }


def mode_self_test() -> None:
    """Zero-GPU unit tests: summary math, additivity ratio, scorer, upstream SHAs & delta files."""
    jk = {101: 0.0006, 102: 0.0006, 103: 0.0006}
    ji = {101: 0.75, 102: 0.75, 103: 0.75}
    jd = {101: 0.0005, 102: 0.0005, 103: 0.0005}
    def _mk(kl: float) -> dict[int, dict[str, Any]]:
        return {s: {"chat50_kl": kl, "chat50_ident": 0.9, "d_wt2_bos_nll": 0.0001, "d_wt2_raw_nll": 0.0002, "head_l2": 2.0} for s in SEEDS}
    ts = summarize_set_drift("TOP3", S_HEAD_TOP3, jk, ji, jd, {"L24H7": _mk(0.0001), "L24H3": _mk(0.0001), "L15H1": _mk(0.0004)})
    ls = summarize_set_drift("LOW3", LAYER_LOW3, jk, ji, jd, {"L24H5": _mk(0.0001), "L24H6": _mk(0.0002), "L15H0": _mk(0.0003)})
    assert abs(ts["additivity_ratio_sum_solos_over_joint_ratio_of_means"] - 1.0) < 1e-6
    sc = score_referee_2102pt_a(ts, ls)
    assert sc["overall_match"] is True and sc["n_matched"] == 2

    v4 = default_v4_dir()
    assert old_s2.sha256_file(v4 / "exploratory_gemma4_e2b_it_shead_arm_report.json") == EXPECTED_SHEAD_ARM_SHA
    assert old_s2.sha256_file(v4 / "exploratory_gemma4_e2b_it_layer_low3_report.json") == EXPECTED_LAYER_LOW3_SHA
    ck = Path.home() / "systemone/saved_livesync_ckpts"
    for s in SEEDS:
        assert (ck / f"gemma4_e2b_it_shead_arm/delta_S_HEAD_TOP3_s{s}.pt").exists()
        assert (ck / f"gemma4_e2b_it_layer_low3/delta_LAYER_LOW3_s{s}.pt").exists()
    with tempfile.TemporaryDirectory() as td:
        tp = Path(td) / "p.json"
        old_s2.atomic_write_json(tp, {"ok": True, "sc": sc})
        assert json.loads(tp.read_text(encoding="utf-8"))["ok"] is True
    print("SELF_TEST_OK: all unit checks passed (summary, additivity, scorer, upstream SHAs & checkpoints).")


def mode_run(args: argparse.Namespace) -> None:
    import torch
    from transformers import AutoTokenizer

    t0 = time.time()
    assert torch.cuda.is_available()
    v4 = default_v4_dir()
    sh_p = v4 / "exploratory_gemma4_e2b_it_shead_arm_report.json"
    ll_p = v4 / "exploratory_gemma4_e2b_it_layer_low3_report.json"
    assert old_s2.sha256_file(sh_p) == EXPECTED_SHEAD_ARM_SHA
    assert old_s2.sha256_file(ll_p) == EXPECTED_LAYER_LOW3_SHA
    sh_gs = json.loads(sh_p.read_text(encoding="utf-8"))["group_summaries_step500"]["S_HEAD_TOP3"]
    ll_gs = json.loads(ll_p.read_text(encoding="utf-8"))["step_500_group_summary"]

    snap_it = Path.home() / ".cache/huggingface/hub/models--google--gemma-4-E2B-it/snapshots" / REV_E2B_IT
    gtok = AutoTokenizer.from_pretrained(str(snap_it), local_files_only=True)
    chat_rec = json.loads((v0935.default_out_dir() / "eval_chat_alone.json").read_text(encoding="utf-8"))
    u_wt2_bos = float(chat_rec["wt2_bos_nll"])
    u_wt2_raw = float(chat_rec["wt2_raw_nll"])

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
    wt2_lines = json.loads((dd / "wikitext2_raw_test.json").read_text(encoding="utf-8"))
    wt2_all = gtok.encode("\n\n".join(x for x in wt2_lines if str(x).strip()), add_special_tokens=False)
    wt2_raw = [wt2_all[i : i + gp_mod.WT2_SEQ_LEN] for i in range(0, min(len(wt2_all) - gp_mod.WT2_SEQ_LEN, gp_mod.WT2_MAX_CHUNKS * gp_mod.WT2_SEQ_LEN), gp_mod.WT2_SEQ_LEN)]
    wt2_bos = [[BOS_ID] + ch[:-1] for ch in wt2_raw]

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

    ck_root = Path.home() / "systemone/saved_livesync_ckpts"
    set_configs = (
        ("S_HEAD_TOP3", S_HEAD_TOP3, ck_root / "gemma4_e2b_it_shead_arm", sh_gs),
        ("LAYER_LOW3", LAYER_LOW3, ck_root / "gemma4_e2b_it_layer_low3", ll_gs),
    )

    def _eval_dq(dq_sub: dict[tuple[int, int], Any], active_hds: list[tuple[int, int]]) -> dict[str, Any]:
        d0_mod.apply_scaled_delta_bf16(lm, orig_snap, dq_sub, 1.0)
        iv = old_s2.verify_untargeted_rows_exact_any_hd(lm, orig_snap, active_hds)
        assert iv["untargeted_q_o_and_donor_k_exact_match"] is True
        w_bos = float(gp_mod.eval_wt2_nll_gemma(lm, W_lm, softcap, wt2_bos, 64))
        w_raw = float(gp_mod.eval_wt2_nll_gemma(lm, W_lm, softcap, wt2_raw, 64))
        cc_r, _ = g2s1_mod.eval_chat_cost_50(model, lm, W_lm, softcap, gtok, chat50_ids, dev, ref_chat_cache)
        old_s2.restore_q_weights_any_hd(lm, orig_snap)
        return {
            "chat50_kl": float(cc_r["mean_kl_first32_full_vocab"]),
            "chat50_ident": float(cc_r["frac_identical_text"]),
            "wt2_bos_nll": round(w_bos, 6),
            "d_wt2_bos_nll": round(w_bos - u_wt2_bos, 6),
            "wt2_raw_nll": round(w_raw, 6),
            "d_wt2_raw_nll": round(w_raw - u_wt2_raw, 6),
        }

    summaries: dict[str, Any] = {}
    joint_parity_checks: dict[str, Any] = {}
    delta_shas: dict[str, str] = {}

    for sname, hds, cdir, ref_gs in set_configs:
        j_kl = {SEEDS[i]: float(ref_gs["chat_cost_50_mean"]["mean_kl_first32_full_vocab_seeds"][i]) for i in range(3)}
        j_id = {SEEDS[i]: float(ref_gs["chat_cost_50_mean"]["frac_identical_text_seeds"][i]) for i in range(3)}
        j_dw = {SEEDS[i]: float(ref_gs["dWT2_with_BOS"]["seeds"][i]) for i in range(3)}
        solo_recs: dict[str, dict[int, dict[str, Any]]] = {f"L{l}H{h}": {} for l, h in hds}

        for s in SEEDS:
            dp = cdir / f"delta_{sname}_s{s}.pt"
            dq, _, dsha = d0_mod.load_delta_dq(dp)
            delta_shas[f"{sname}_s{s}"] = dsha
            assert set(dq.keys()) == set(hds)

            # Verify exact s101 joint replay parity against committed report!
            if s == 101:
                jr = _eval_dq(dq, list(hds))
                dk = abs(jr["chat50_kl"] - j_kl[101])
                dw = abs(jr["d_wt2_bos_nll"] - j_dw[101])
                joint_parity_checks[f"{sname}_s101"] = {
                    "replayed_chat50_kl": round(jr["chat50_kl"], 6),
                    "committed_chat50_kl": round(j_kl[101], 6),
                    "abs_diff_kl": float(f"{dk:.2e}"),
                    "replayed_d_wt2_bos": jr["d_wt2_bos_nll"],
                    "committed_d_wt2_bos": j_dw[101],
                    "abs_diff_dwt": float(f"{dw:.2e}"),
                }
                assert dk <= 2e-6 and dw <= 2e-6, joint_parity_checks[f"{sname}_s101"]
                print(f"  [PARITY OK] {sname}_s101 joint c50kl={jr['chat50_kl']:.6f} (diff={dk:.1e}) dWTb={jr['d_wt2_bos_nll']:+.6f}", flush=True)

            for li, hi in hds:
                hn = f"L{li}H{hi}"
                hl2 = float(dq[(li, hi)].detach().to(torch.float64).norm().item())
                res = _eval_dq({(li, hi): dq[(li, hi)]}, [(li, hi)])
                res["head_l2"] = round(hl2, 6)
                solo_recs[hn][s] = res
                print(
                    f"  [SOLO] {sname}_s{s} {hn:6s} L2={hl2:.4f} | c50kl={res['chat50_kl']:.6f} "
                    f"({100.0 * res['chat50_kl'] / j_kl[s]:5.1f}% of joint {j_kl[s]:.6f}) id={res['chat50_ident']:.2f} "
                    f"| dWTb={res['d_wt2_bos_nll']:+.6f} dWTr={res['d_wt2_raw_nll']:+.6f}",
                    flush=True,
                )
        summaries[sname] = summarize_set_drift(sname, hds, j_kl, j_id, j_dw, solo_recs)

    referee = score_referee_2102pt_a(summaries["S_HEAD_TOP3"], summaries["LAYER_LOW3"])

    del orig_snap, ref_chat_cache, W_lm, lm_head, _norm, _layers, lm, model
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.synchronize()
    resid_mb = round(torch.cuda.memory_allocated() / (1024.0 * 1024.0), 2)
    assert resid_mb < 128.0, f"Residual VRAM {resid_mb} MB >= 128 MB"

    elapsed = round(time.time() - t0, 2)
    report = {
        "status": "OK",
        "experiment": "perhead_chat_drift_2102pt_item_a",
        "authority_ref": "AUTHOR'S NOTE 2026-12-07 21:02 PT item A",
        "model_chat": f"google/gemma-4-E2B-it@{REV_E2B_IT}",
        "open_book_disclaimer": "Exploratory open-book diagnostic only (0 paper/ diffs; not a coding benchmark).",
        "zero_text_stored": True,
        "training_steps_run": 0,
        "wt2_baselines": {"with_bos_untouched": round(u_wt2_bos, 6), "without_bos_untouched_descriptive": round(u_wt2_raw, 6)},
        "upstream_hashes": {
            "shead_arm_report": EXPECTED_SHEAD_ARM_SHA,
            "layer_low3_report": EXPECTED_LAYER_LOW3_SHA,
            "chat50": v0935.EXPECTED_CHAT50_SHA,
            "deltas": delta_shas,
        },
        "joint_s101_replay_parity": joint_parity_checks,
        "summaries": summaries,
        "referee_prediction_scorecard_2102pt_a": referee,
        "post_unload_vram_mb": resid_mb,
        "elapsed_sec": elapsed,
        "script_sha256": old_s2.sha256_file(Path(__file__).resolve()),
    }
    out_p = Path(args.report_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    old_s2.atomic_write_json(out_p, report)
    rsha = old_s2.sha256_file(out_p)
    print(f"[DONE] {out_p.name} ({out_p.stat().st_size} B, SHA={rsha}) in {elapsed:.1f}s | post_vram={resid_mb} MB", flush=True)


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="21:02 PT Item A: per-head chat50 KL & dWT2 ablation.")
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
