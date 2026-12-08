#!/usr/bin/env python3
"""Queue C (16:13 PT Sec 4(c) / 18:00 PT / 18:25 PT): S_HEAD_ARM (6 deltas, step 100 & step 500).

Direct head-choice test comparing top-3 post-L14 heads by Test B B2(iv) S_head(lam = 0.01)
against a type- & parameter-count-matched set of 3 median-S_head post-L14 heads, under the
EXACT frozen Test C penalty recipe (c67f00ed 8,000 items, mu = 2000.0, steps = 500, lambda_kl = 0.0,
exact 14-cell X_struct 4244700d + BOS-only wt2_fisher 15d6303f + chat_fisher 1912eb84, M = 2):

  - S_HEAD_TOP3 (ranks #1, #2, #3 of 160; 2 full [hd=512] + 1 sliding [hd=256] = 1,966,080 params):
      * L24H7 (#1, full_attention,    hd=512, S_head=4986.071897)
      * L24H3 (#2, full_attention,    hd=512, S_head=3273.719414)  [also in BASE_HEADS]
      * L15H1 (#3, sliding_attention, hd=256, S_head=2068.553497)
      * mean S_head = 3442.781603; mean layer = 21.00
  - S_HEAD_MED3 (objective rule: 2 full [hd=512] + 1 sliding [hd=256] = 1,966,080 params,
    disjoint from TOP3/CHAT_OWN/CTRL_CHAT_OWN/BASE_HEADS, minimizing |S_head - 116.103237|):
      * L24H1 (#75, full_attention,    hd=512, S_head=125.712020)
      * L29H3 (#88, full_attention,    hd=512, S_head= 86.771757)
      * L21H0 (#80, sliding_attention, hd=256, S_head=116.476598)
      * mean S_head = 109.653458 (31.4x below TOP3, right at overall median 116.103237); mean layer = 24.67
    (Note: raw ranks #79/#80/#81 = L15H0/L21H0/L22H4 are all sliding_attention = 1,179,648 params,
    40% fewer parameters than TOP3; type-matching removes that capacity confound.)

Both alias_chain:A/B and func_arg_binding:A/B are STRICTLY HELD OUT in c67f00ed.
Saves and evaluates BOTH step 100 (primary, q_near, raw, dWT2 w/ & w/o BOS, chat50, eager d_alpha)
AND step 500 (full 4 forms, E2 tables, G1(h), dWT2 w/ & w/o BOS, dev_kl, chat50, 7-class ac,
3-class fab, paired per-item bootstrap, eager d_alpha), plus saves shead_kfac_all.pt for the
follow-up Test D D0 repeat on S_HEAD_ARM deltas.

Reports the +0.10 specificity bar without using it as the main reading (controls already reach
0.85-0.96 under c67f00ed). Exploratory open-book scores only (0 paper/ diffs; zero raw text stored).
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
import run_exploratory_gemma4_e2b_it_alias_line_swap_cuda as sw_mod  # noqa: E402
import run_exploratory_gemma4_e2b_it_g1_find_cuda as g1_mod  # noqa: E402
import run_exploratory_gemma4_e2b_it_g2_step0_loop_cuda as s0_mod  # noqa: E402
import run_exploratory_gemma4_e2b_it_g2_step1_stack_cuda as g2s1_mod  # noqa: E402
import run_exploratory_gemma4_e2b_it_g2_step2_train_cuda as old_s2  # noqa: E402
import run_exploratory_gemma4_e2b_it_g2_step2_v0935_cuda as v0935  # noqa: E402
import run_exploratory_gemma4_e2b_it_protected_broad_cuda as pb_mod  # noqa: E402
import run_exploratory_gemma4_e2b_it_step0b_and_m2b_qnear_cuda as s0b_mod  # noqa: E402
import run_exploratory_gemma4_e2b_it_step4_m4_testa_cuda as s4_mod  # noqa: E402
import run_exploratory_gemma4_e2b_it_testb_replay_fisher_cuda as tb_mod  # noqa: E402
import run_exploratory_gemma4_e2b_it_testc_kfac_cuda as tc_mod  # noqa: E402
import run_exploratory_gemma4_e2b_it_wt2_pos_split_and_boot_cuda as qc_mod  # noqa: E402
import run_exploratory_gemma4_e2b_repair_pilot_cuda as gp_mod  # noqa: E402

REV_E2B_IT = g1_mod.REV_E2B_IT
PAD_ID = g1_mod.PAD_ID
BOS_ID = g1_mod.BOS_ID
EVAL_SCHEMA_VERSION = "gemma4_e2b_it_shead_arm_v1"

FROZEN_MU = 2000.0
FROZEN_STEPS = 500
EARLY_STEP = 100
FROZEN_LAMBDA_KL = 0.0
MC_SAMPLES = 2

# Disjoint seeds strictly above Test D D0 (20262633)
SEED_SH_KFAC_MC = 20262641
SEED_SH_BOOT = 20262642

S_HEAD_TOP3: tuple[tuple[int, int], ...] = ((24, 7), (24, 3), (15, 1))
S_HEAD_MED3: tuple[tuple[int, int], ...] = ((24, 1), (29, 3), (21, 0))
TOUCHED_LAYERS: tuple[int, ...] = (15, 21, 24, 29)
TABLE_2_CELLS: tuple[str, str] = ("s3a:table_rows_not_recent", "s3a:table_rows_recent")

TOP3_META = [
    {"head": "L24H7", "rank_of_160": 1, "type": "full_attention", "head_dim": 512, "S_head_lam001": 4986.071897},
    {"head": "L24H3", "rank_of_160": 2, "type": "full_attention", "head_dim": 512, "S_head_lam001": 3273.719414},
    {"head": "L15H1", "rank_of_160": 3, "type": "sliding_attention", "head_dim": 256, "S_head_lam001": 2068.553497},
]
MED3_META = [
    {"head": "L24H1", "rank_of_160": 75, "type": "full_attention", "head_dim": 512, "S_head_lam001": 125.712020},
    {"head": "L29H3", "rank_of_160": 88, "type": "full_attention", "head_dim": 512, "S_head_lam001": 86.771757},
    {"head": "L21H0", "rank_of_160": 80, "type": "sliding_attention", "head_dim": 256, "S_head_lam001": 116.476598},
]

EXPECTED_STEP2_SHA = "6612d13fb86b9ba948a580fc04bd5d638ff871f401a3bfab3b60aabf6a90c753"
EXPECTED_TESTB_BLIND_SHA = "e2d7960c763834832f0d6f8d6d8f03852dcabd825b5c0f58e5cbce27517a196d"
EXPECTED_TESTC_SHA = "035559f2b4b9365f2c941984f0a90b9a97392723f1cf69355424c721b7cc8c44"
EXPECTED_PB_SHA = "89d3ff2beb9367292357f6df89660b7e90971c435843e9c928e50ad8289cd387"
EXPECTED_BUNDLE_SHA = "cb1a08bd473aaced8cf15694484a32a273e1fa6b5a3dedcc554917629b3ebd20"
EXPECTED_CTRL_KFAC_SHA = "73815776b7d8af6e775963aeb164f8157fd3c82d586dab411739b6753f1dc8b4"
EXPECTED_XSTRUCT_FULL_SHA = "4244700dc2c0a7ed56424ded9e292c3bc9649cbc8312350564316ae64e2014f3"
EXPECTED_WT2_FISH_SHA = "15d6303f6eb5744d8099368f89a1b7a5439c3dded75c8002a9833f139b1de024"
EXPECTED_CHAT_FISH_SHA = "1912eb84f48a2641dc2fc6bfafe4c0d320cd56782b50ee7af93a0e253200ec60"


def default_out_dir() -> Path:
    return Path.home() / "systemone/saved_livesync_ckpts/gemma4_e2b_it_shead_arm"


def default_v4_dir() -> Path:
    return SCRIPT_DIR.parent / "v4_reasoning_unlock"


def default_report_path() -> Path:
    return default_v4_dir() / "exploratory_gemma4_e2b_it_shead_arm_report.json"


def select_matched_median_heads(all_160: list[dict[str, Any]]) -> list[str]:
    """Deterministic objective rule: 2 full + 1 sliding closest to overall median, disjoint from prior arms."""
    med = float(np.median([float(r["S_head"]) for r in all_160]))
    excl = {f"L{l}H{h}" for l, h in (S_HEAD_TOP3 + v0935.CHAT_OWN + v0935.CTRL_CHAT_OWN + v0935.BASE_HEADS)}
    full_c = sorted([r for r in all_160 if r["type"] == "full_attention" and r["head"] not in excl], key=lambda r: (abs(float(r["S_head"]) - med), r["head"]))
    slid_c = sorted([r for r in all_160 if r["type"] == "sliding_attention" and r["head"] not in excl], key=lambda r: (abs(float(r["S_head"]) - med), r["head"]))
    return [full_c[0]["head"], full_c[1]["head"], slid_c[0]["head"]]


def classify_shead_reading(
    dw8_100: float,
    dw6_100: float,
    dw8_500: float,
    top_max_drop: float,
    med_max_drop: float,
    top_miss: int,
    med_miss: int,
    top_dwt_bos: float,
    med_dwt_bos: float,
) -> dict[str, Any]:
    """Pre-registered comparative S_HEAD_TOP3 vs S_HEAD_MED3 reading (beyond +0.10 specificity bar)."""
    faster = (dw8_100 >= 0.03) or (dw6_100 >= 0.03)
    safer = ((med_max_drop - top_max_drop) >= 0.03 or (top_miss < med_miss)) and (top_dwt_bos <= med_dwt_bos + 0.002)
    if faster and dw8_500 >= 0.03 and top_miss <= med_miss and top_dwt_bos <= 0.01:
        label = "SHEAD_FASTER_AND_BETTER"
    elif faster and abs(dw8_500) < 0.03:
        label = "SHEAD_FASTER_ONLY"
    elif abs(dw8_500) < 0.03 and safer:
        label = "SHEAD_SAFER_SIMILAR_ACC"
    elif (not faster) and dw8_500 <= 0.0 and (not safer):
        label = "MED3_MATCHES_OR_BEATS"
    else:
        label = "MIXED"
    return {
        "label": label,
        "faster_at_step100_ge_3pp": bool(faster),
        "safer_at_step500": bool(safer),
        "dW8_step100_top_minus_med": round(dw8_100, 6),
        "dW6_step100_top_minus_med": round(dw6_100, 6),
        "dW8_step500_top_minus_med": round(dw8_500, 6),
        "max_stayout_drop_top": round(top_max_drop, 5),
        "max_stayout_drop_med": round(med_max_drop, 5),
        "missed_bars_top": int(top_miss),
        "missed_bars_med": int(med_miss),
        "dWT2_bos_top": round(top_dwt_bos, 6),
        "dWT2_bos_med": round(med_dwt_bos, 6),
    }


def train_one_kfac_delta_with_ckpt100(
    arm_name: str,
    group_name: str,
    seed: int,
    heads: tuple[tuple[int, int], ...],
    tr_ids: list[list[int]],
    tr_ans: list[int],
    A_map_cpu: dict[int, Any],
    G_map_cpu: dict[tuple[int, int], Any],
    mu: float,
    steps: int,
    early_step: int,
    lm: Any,
    W_lm: Any,
    softcap: float,
    orig_snap: dict[str, Any],
    delta_early_path: Path,
    delta_final_path: Path,
    rng_seed: int,
    dev: Any,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Exact copy of tc_mod.train_one_kfac_delta saving an extra post-update snapshot at early_step.

    Does NOT touch RNG, AdamW state, or LR schedule at early_step, so final step 500 is identical.
    """
    import torch
    import torch.nn.functional as F

    assert mu >= 0.0 and 1 <= early_step < steps
    assert len(tr_ids) == len(tr_ans)
    old_s2.restore_q_weights_any_hd(lm, orig_snap)
    torch.manual_seed(rng_seed)
    rng = np.random.default_rng(rng_seed)
    n_tr = len(tr_ids)
    lk_perm = rng.permutation(n_tr)
    lk_ptr = 0

    touched_ls = sorted({li for li, _ in heads})
    A_gpu = {li: (0.5 * (A_map_cpu[li] + A_map_cpu[li].t())).to(device=dev, dtype=torch.float32) for li in touched_ls}
    G_gpu = {lh: (0.5 * (G_map_cpu[lh] + G_map_cpu[lh].t())).to(device=dev, dtype=torch.float32) for lh in heads}

    ta = time.time()
    torch.cuda.reset_peak_memory_stats(dev)
    peak_vram_gb = 0.0
    early_meta: dict[str, Any] = {}

    def _snapshot_dq(cur_step: int, sp_obj: dict[str, Any], path_out: Path, hist_so_far: list[dict[str, Any]]) -> dict[str, Any]:
        dq_out: dict[str, Any] = {}
        sq_sum = 0.0
        fpen_post = 0.0
        per_head_l2: dict[str, float] = {}
        with torch.no_grad():
            for (li, hi), prm in sorted(sp_obj["dq"].items()):
                dt_g = prm.detach().to(dtype=torch.float32)
                fpen_post += float(tb_mod.fisher_quad_penalty(dt_g, G_gpu[(li, hi)], A_gpu[li]).item())
                dt = dt_g.cpu().clone()
                hs = float((dt * dt).sum().item())
                sq_sum += hs
                per_head_l2[f"L{li}H{hi}"] = round(math.sqrt(hs), 6)
                dq_out[f"{li}:{hi}"] = dt
        dl2 = math.sqrt(sq_sum)
        pv = max(peak_vram_gb, torch.cuda.max_memory_allocated(dev) / (1024.0 ** 3))
        tm = {
            "schema_version": EVAL_SCHEMA_VERSION,
            "arm_name": f"{arm_name}_step{cur_step}" if cur_step != steps else arm_name,
            "group_name": group_name,
            "seed": seed,
            "rng_seed": rng_seed,
            "checkpoint_step": cur_step,
            "total_schedule_steps": steps,
            "objective": "ce_hard_plus_true_fisher_kfac",
            "frozen_config_name": "kfac_pen_mu2000_s500",
            "used_answer_key": True,
            "heads": [[li, hi] for li, hi in heads],
            "n_trainable": sum(int(p.numel()) for p in sp_obj["params"]),
            "mu": mu,
            "lambda_kl": FROZEN_LAMBDA_KL,
            "fisher_set": "wt2_chat_guards_14cell_3168",
            "custom_grad_hooks": False,
            "n_pool": n_tr,
            "eff_bs": gp_mod.GRAD_ACCUM * gp_mod.LOOKUP_MB,
            "delta_l2": round(dl2, 6),
            "per_head_l2": per_head_l2,
            "final_fisher_pen_all": float(f"{fpen_post:.6e}"),
            "peak_vram_gb": round(pv, 2),
            "elapsed_train_sec": round(time.time() - ta, 2),
            "history": list(hist_so_far),
        }
        old_s2.atomic_torch_save(
            path_out,
            {"dq": dq_out, "heads": [[li, hi] for li, hi in heads], "q_heads": [[li, hi] for li, hi in heads], "meta_json": json.dumps(tm)},
        )
        return tm

    with old_s2.sparse_gemma_patch_any_hd(lm, list(heads), dev) as sp:
        n_trainable = sum(int(p.numel()) for p in sp["params"])
        assert n_trainable == v0935.head_param_count_gemma(heads) == 1966080, (n_trainable, heads)

        # Step-0 zero-delta invariance check
        with torch.inference_mode():
            tb, tab = gp_mod.make_padded_batch(tr_ids[:2], PAD_ID, dev)
            sp["enabled"] = False
            h0 = lm(input_ids=tb, attention_mask=tab, use_cache=False).last_hidden_state
            sp["enabled"] = True
            h1 = lm(input_ids=tb, attention_mask=tab, use_cache=False).last_hidden_state
            assert float((h1 - h0).abs().max().item()) == 0.0
            del tb, tab, h0, h1

        opt = torch.optim.AdamW(sp["params"], lr=gp_mod.LR, weight_decay=gp_mod.WEIGHT_DECAY)
        hist: list[dict[str, Any]] = []

        for step in range(1, steps + 1):
            if step <= gp_mod.WARMUP:
                cur_lr = gp_mod.LR * (step / float(gp_mod.WARMUP))
            else:
                prog = (step - gp_mod.WARMUP) / float(max(1, steps - gp_mod.WARMUP))
                cur_lr = gp_mod.LR * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog)))
            for pg in opt.param_groups:
                pg["lr"] = cur_lr

            opt.zero_grad(set_to_none=True)
            s_ce = 0.0
            for _ga in range(gp_mod.GRAD_ACCUM):
                if lk_ptr + gp_mod.LOOKUP_MB > n_tr:
                    lk_perm = rng.permutation(n_tr)
                    lk_ptr = 0
                bi_idx = lk_perm[lk_ptr : lk_ptr + gp_mod.LOOKUP_MB].tolist()
                lk_ptr += gp_mod.LOOKUP_MB
                seqs_l = [tr_ids[g] for g in bi_idx]
                inp_l, att_l = gp_mod.make_padded_batch(seqs_l, PAD_ID, dev)
                lp_l = torch.tensor([len(s) - 1 for s in seqs_l], dtype=torch.long, device=dev)
                ans_t = torch.tensor([tr_ans[g] for g in bi_idx], dtype=torch.long, device=dev)

                sp["enabled"] = True
                hs_l = lm(input_ids=inp_l, attention_mask=att_l, use_cache=False).last_hidden_state
                h_r = hs_l[torch.arange(gp_mod.LOOKUP_MB, device=dev), lp_l, :]
                lg_r = gp_mod.apply_softcap(F.linear(h_r.to(W_lm.dtype), W_lm).float(), softcap)
                l_ce = F.cross_entropy(lg_r, ans_t)
                s_ce += float(l_ce.item()) / float(gp_mod.GRAD_ACCUM)
                (l_ce / float(gp_mod.GRAD_ACCUM)).backward()
                del inp_l, att_l, lp_l, ans_t, hs_l, h_r, lg_r, l_ce

            fpen = torch.zeros((), dtype=torch.float32, device=dev)
            for lh in heads:
                fpen = fpen + tb_mod.fisher_quad_penalty(sp["dq"][lh], G_gpu[lh], A_gpu[lh[0]])
            fpen_val = float(fpen.item())
            if mu > 0.0:
                (mu * fpen).backward()
            del fpen

            gnorm = float(torch.nn.utils.clip_grad_norm_(sp["params"], gp_mod.GRAD_CLIP).item())
            assert math.isfinite(s_ce) and math.isfinite(fpen_val) and math.isfinite(gnorm)
            opt.step()

            if step in (1, early_step, 250, 400, steps):
                with torch.no_grad():
                    cur_l2 = math.sqrt(sum(float((p * p).sum().item()) for p in sp["params"]))
                peak_vram_gb = max(peak_vram_gb, torch.cuda.max_memory_allocated(dev) / (1024.0 ** 3))
                hist.append({
                    "step": step,
                    "lr": round(cur_lr, 7),
                    "loss_ce": round(s_ce, 5),
                    "fisher_pen_all": float(f"{fpen_val:.6e}"),
                    "mu_times_fpen": round(mu * fpen_val, 5),
                    "grad_norm": round(gnorm, 4),
                    "delta_l2": round(cur_l2, 5),
                })
                print(
                    f"    [{arm_name} step {step:3d}/{steps}] ce={s_ce:.4f} fpen={fpen_val:.2e} "
                    f"mu*fp={mu*fpen_val:.4f} L2={cur_l2:.3f} gnorm={gnorm:.2f}",
                    flush=True,
                )
            if step == early_step:
                early_meta = _snapshot_dq(early_step, sp, delta_early_path, hist)

        final_meta = _snapshot_dq(steps, sp, delta_final_path, hist)

    del A_gpu, G_gpu
    old_s2.restore_q_weights_any_hd(lm, orig_snap)
    inv_chk = old_s2.verify_untargeted_rows_exact_any_hd(lm, orig_snap, [])
    assert inv_chk["untargeted_q_o_and_donor_k_exact_match"] is True, inv_chk
    return early_meta, final_meta


def mode_self_test() -> None:
    t0 = time.time()
    # 1. Exact param-count equality & disjointness
    assert v0935.head_param_count_gemma(S_HEAD_TOP3) == 1966080
    assert v0935.head_param_count_gemma(S_HEAD_MED3) == 1966080
    assert set(S_HEAD_TOP3).isdisjoint(set(S_HEAD_MED3))
    assert set(S_HEAD_MED3).isdisjoint(set(v0935.CHAT_OWN) | set(v0935.CTRL_CHAT_OWN) | set(v0935.BASE_HEADS))

    # 2. Verify saved B2(iv) all-160 table selects exact S_HEAD_MED3 = [L24H1, L29H3, L21H0]
    b2p = default_out_dir() / "b2iv_all160_lam001.json"
    assert b2p.exists(), f"Missing {b2p}"
    b2d = json.loads(b2p.read_text(encoding="utf-8"))
    assert len(b2d["all_160"]) == 160 and b2d["max_top15_diff_vs_6acbea6"] == 0.0
    assert [r["head"] for r in b2d["all_160"][:3]] == ["L24H7", "L24H3", "L15H1"]
    picked_med = select_matched_median_heads(b2d["all_160"])
    assert picked_med == ["L24H1", "L29H3", "L21H0"], picked_med

    # 3. Comparative reading label unit tests
    assert classify_shead_reading(0.05, 0.04, 0.04, 0.02, 0.05, 0, 1, 0.0, 0.0)["label"] == "SHEAD_FASTER_AND_BETTER"
    assert classify_shead_reading(0.05, 0.04, 0.01, 0.05, 0.05, 1, 1, 0.0, 0.0)["label"] == "SHEAD_FASTER_ONLY"
    assert classify_shead_reading(0.01, 0.01, 0.00, 0.02, 0.08, 0, 1, 0.0, 0.0)["label"] == "SHEAD_SAFER_SIMILAR_ACC"
    assert classify_shead_reading(0.00, 0.01, -0.02, 0.05, 0.04, 1, 1, 0.0, 0.0)["label"] == "MED3_MATCHES_OR_BEATS"
    assert classify_shead_reading(0.00, 0.00, 0.05, 0.05, 0.05, 1, 1, 0.0, 0.0)["label"] == "MIXED"

    # 4. Upstream SHA locks & h2h helper verification
    v4 = default_v4_dir()
    s2_p = v4 / "exploratory_gemma4_e2b_it_g2_step2_v0935_report.json"
    tb_p = v4 / "exploratory_gemma4_e2b_it_testb_frozen_blind_report.json"
    tc_p = v4 / "exploratory_gemma4_e2b_it_testc_kfac_report.json"
    pb_p = v4 / "exploratory_gemma4_e2b_it_protected_broad_report.json"
    assert old_s2.sha256_file(s2_p) == EXPECTED_STEP2_SHA
    assert old_s2.sha256_file(tb_p) == EXPECTED_TESTB_BLIND_SHA
    assert old_s2.sha256_file(tc_p) == EXPECTED_TESTC_SHA
    assert old_s2.sha256_file(pb_p) == EXPECTED_PB_SHA
    assert old_s2.sha256_file(tb_mod.default_out_dir() / "frozen_testb_bundle.pt") == EXPECTED_BUNDLE_SHA
    assert old_s2.sha256_file(pb_mod.default_ctrl_kfac_path()) == EXPECTED_CTRL_KFAC_SHA

    chat_r = json.loads((v0935.default_out_dir() / "eval_chat_alone.json").read_text(encoding="utf-8"))
    s2_r = json.loads(s2_p.read_text(encoding="utf-8"))
    tc_r = json.loads(tc_p.read_text(encoding="utf-8"))
    pb_r = json.loads(pb_p.read_text(encoding="utf-8"))
    for k in ("NARROW", "BASE_HEADS"):
        _ = pb_mod.build_h2h_row(k, s2_r["group_summaries"][k], s2_r["arm_readings"][k]["cost_bars"], s2_r["arm_readings"][k]["weak_8"]["label"], chat_r["forms"]["primary"])
    _ = pb_mod.build_h2h_row("TESTC_KFAC", tc_r["group_summaries"]["TESTC_KFAC"], tc_r["cost_bars_arm"], tc_r["verdict_weak_8"]["label"], chat_r["forms"]["primary"])
    _ = pb_mod.build_h2h_row("PROTECTED_BROAD", pb_r["group_summaries"]["PROTECTED_BROAD"], pb_r["cost_bars_arm"], pb_r["verdict_weak_8"]["label"], chat_r["forms"]["primary"])

    with tempfile.TemporaryDirectory() as td:
        tp = Path(td) / "sh.json"
        old_s2.atomic_write_json(tp, {"status": "OK", "med3": picked_med})
        assert json.loads(tp.read_text())["status"] == "OK"

    print(f"  [heads OK] TOP3={[m['head'] for m in TOP3_META]} (1,966,080 params) vs MED3={picked_med} (1,966,080 params)")
    print(f"  [locks OK] 6 upstream SHAs + b2iv exact parity + 5 label tests + h2h verified.")
    print(f"[self_test] ALL CHECKS PASSED in {time.time() - t0:.2f}s")


def mode_run(args: argparse.Namespace) -> None:
    t0 = time.time()
    import torch
    from transformers import AutoTokenizer

    assert torch.cuda.is_available()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    v4 = default_v4_dir()

    s2_p = v4 / "exploratory_gemma4_e2b_it_g2_step2_v0935_report.json"
    tb_p = v4 / "exploratory_gemma4_e2b_it_testb_frozen_blind_report.json"
    tc_p = v4 / "exploratory_gemma4_e2b_it_testc_kfac_report.json"
    pb_p = v4 / "exploratory_gemma4_e2b_it_protected_broad_report.json"
    bundle_p = tb_mod.default_out_dir() / "frozen_testb_bundle.pt"
    ctrl_kp = pb_mod.default_ctrl_kfac_path()
    assert old_s2.sha256_file(s2_p) == EXPECTED_STEP2_SHA
    assert old_s2.sha256_file(tb_p) == EXPECTED_TESTB_BLIND_SHA
    assert old_s2.sha256_file(tc_p) == EXPECTED_TESTC_SHA
    assert old_s2.sha256_file(pb_p) == EXPECTED_PB_SHA
    assert old_s2.sha256_file(bundle_p) == EXPECTED_BUNDLE_SHA
    assert old_s2.sha256_file(ctrl_kp) == EXPECTED_CTRL_KFAC_SHA
    s2_rep = json.loads(s2_p.read_text(encoding="utf-8"))
    tc_rep = json.loads(tc_p.read_text(encoding="utf-8"))
    pb_rep = json.loads(pb_p.read_text(encoding="utf-8"))

    b2p = out_dir / "b2iv_all160_lam001.json"
    assert b2p.exists()
    b2_sha = old_s2.sha256_file(b2p)
    b2d = json.loads(b2p.read_text(encoding="utf-8"))
    assert select_matched_median_heads(b2d["all_160"]) == ["L24H1", "L29H3", "L21H0"]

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
    aux = v0935.build_g1h_metas_and_e2_tables(gtok, records, slice_indices, raw_prompts)

    # Exact c67f00ed 8,000-item mix (same as Test C & NARROW; BOTH alias_chain and func_arg_binding held out!)
    mix = v0935.build_training_mixes(qtok, gtok, raw_prompts)
    nc_ids = mix["nc_ids"]
    nc_ans = [int(x) for x in mix["nc_ans"]]
    assert len(nc_ids) == 8000 and len(nc_ans) == 8000
    nc_ids_sha = v0935.sha256_id_lists(nc_ids)
    d10_tids = mix["d10_tids"]
    d10_set = set(d10_tids)
    tid_to_digit = {int(tid): str(d) for d, tid in enumerate(d10_tids)}

    s2_dir = v0935.default_out_dir()
    chat_rec = json.loads((s2_dir / "eval_chat_alone.json").read_text(encoding="utf-8"))
    t1_p0 = np.load(s2_dir / "preds_chat_alone_pri.npy").astype(np.int64)
    unt_pri = chat_rec["forms"]["primary"]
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

    # Exact Test C non-test protection pool (3,168 pos)
    wt_fish, _, cf_prompts, _, pool_hashes = tb_mod.build_disjoint_wt2_and_chat_prompts(qtok, gtok, chat50_reqs)
    assert pool_hashes["wt2_fisher_sha256"] == EXPECTED_WT2_FISH_SHA
    assert pool_hashes["chat_fisher_prompts_sha256"] == EXPECTED_CHAT_FISH_SHA
    xs_ids, _, _ = tb_mod.build_fresh_xstruct_nontest(gtok, set(raw_prompts))
    assert v0935.sha256_id_lists(xs_ids) == EXPECTED_XSTRUCT_FULL_SHA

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
            rec = {"acc": round(ca / n, 5), "said_comp": round(cc / n, 5), "said_other": round((n - ca - cc) / n, 5), "no_parse_rate": round(cn_ / n, 5)}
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

    # 1. Build/load shared true-Fisher K-FAC at L15, L21, L24, L29 (exact Test C 3,168-pos pool, M=2)
    kfac_p = out_dir / "shead_kfac_all.pt"
    need_heads = tuple(sorted(set(S_HEAD_TOP3) | set(S_HEAD_MED3)))
    if kfac_p.exists():
        ck = torch.load(kfac_p, map_location="cpu", weights_only=True)
        sh_A = {int(k): v.float() for k, v in ck["A_all"].items()}
        sh_G = {tuple(map(int, k.split(":"))): v.float() for k, v in ck["G_all"].items()}
        kfac_meta = json.loads(str(ck["meta_json"]))
        del ck
        print(f"[K-FAC] Loaded cached {kfac_p.name}", flush=True)
    else:
        tf0 = time.time()
        print("[K-FAC] Accumulating shared L15/L21/L24/L29 true-Fisher K-FAC (exact Test C 3,168 pos, M=2)...", flush=True)
        cf_tks, _, cf_cuts = s0_mod.batch_greedy_with_cutoff(model, gtok, cf_prompts, tb_mod.CHAT_FISHER_MAX_NEW, 32, dev)
        cf_full = [p + r for p, r in zip(cf_prompts, cf_tks)]
        cf_plens = [len(p) for p in cf_prompts]
        del cf_tks
        gp_mod.set_gemma_attn_impl(model, "eager")
        c15_x = tb_mod.cache_single_token_prefix(lm, xs_ids, 15, dev, batch_size=64)
        b15_w = tb_mod.cache_full_seq_prefix(lm, wt_fish, 15, dev, batch_size=8)
        b15_c = tb_mod.cache_full_seq_prefix(lm, cf_full, 15, dev, batch_size=8)
        A15, G15_all, fm15 = tb_mod.accumulate_true_fisher_kfac(
            lm, W_lm, sc_val, 15, list(TOUCHED_LAYERS), b15_w, b15_c, cf_plens, c15_x,
            mc_samples=MC_SAMPLES, seed=SEED_SH_KFAC_MC, dev=dev,
        )
        del c15_x, b15_w, b15_c, cf_full
        sh_A = {li: A15[li].float().cpu().clone() for li in TOUCHED_LAYERS}
        sh_G = {lh: G15_all[lh].float().cpu().clone() for lh in need_heads}
        del A15, G15_all
        gc.collect()
        torch.cuda.empty_cache()
        gp_mod.set_gemma_attn_impl(model, "sdpa")
        assert int(fm15["n_pos_A"]) == 3168 and int(fm15["n_guard_used"]) == 1120, fm15

        # Cross-verify A[24] and A[29] parity against committed Test B/C K-FAC files!
        ck_c = torch.load(ctrl_kp, map_location="cpu", weights_only=True)
        bun = torch.load(bundle_p, map_location="cpu", weights_only=True)
        rel_a24 = float((sh_A[24].double() - ck_c["A_all"]["24"].double()).norm() / ck_c["A_all"]["24"].double().norm())
        rel_a29 = float((sh_A[29].double() - bun["A_all"]["29"].double()).norm() / bun["A_all"]["29"].double().norm())
        del ck_c, bun
        assert rel_a24 <= 5e-3 and rel_a29 <= 5e-3, (rel_a24, rel_a29)
        kfac_meta = {
            **fm15,
            "seed": SEED_SH_KFAC_MC,
            "start_layer": 15,
            "target_layers": list(TOUCHED_LAYERS),
            "rel_diff_A24_vs_testc_ctrl": float(f"{rel_a24:.4e}"),
            "rel_diff_A29_vs_testb_bundle": float(f"{rel_a29:.4e}"),
            "chat_cuts": cf_cuts,
            "pool_hashes": pool_hashes,
            "elapsed_sec": round(time.time() - tf0, 2),
        }
        old_s2.atomic_torch_save(
            kfac_p,
            {"A_all": {str(k): v for k, v in sh_A.items()}, "G_all": {f"{l}:{h}": v for (l, h), v in sh_G.items()}, "meta_json": json.dumps(kfac_meta)},
        )
        print(f"  [K-FAC OK] saved {kfac_p.name} relA24={rel_a24:.2e} relA29={rel_a29:.2e} ({kfac_meta['elapsed_sec']}s)", flush=True)
    kfac_sha = old_s2.sha256_file(kfac_p)

    psd_audit = {
        "A": {f"L{li}": tc_mod.check_sym_psd(sh_A[li], f"sh_A[{li}]") for li in TOUCHED_LAYERS},
        "G": {f"L{l}H{h}": tc_mod.check_sym_psd(sh_G[(l, h)], f"sh_G[{l}:{h}]") for l, h in need_heads},
    }
    del wt_fish, cf_prompts, xs_ids

    # 2. Chat50 baseline parity & dev KL caches
    cc_0, ref_chat_cache = g2s1_mod.eval_chat_cost_50(model, lm, W_lm, softcap, gtok, chat50_ids, dev, None)
    assert cc_0["replies_sha256"] == chat_rec["chat_cost_50"]["replies_sha256"]
    _, base_cls_map = v0935.summarize_g1h_for_preds(t1_p0, slice_indices, aux["g1h_metas"], gtok, None)
    dev_ref_raw = old_s2.build_local_dev_ref_cache(lm, W_lm, softcap, kl_dv_raw, PAD_ID, dev, batch_size=4)
    dev_ref_tpl = old_s2.build_local_dev_ref_cache(lm, W_lm, softcap, kl_dv_tpl, PAD_ID, dev, batch_size=4)

    def _eval_e2() -> dict[str, Any]:
        e2_out: dict[str, Any] = {}
        for ek, ed in aux["e2_cells"].items():
            at = np.asarray(ed["ans_tids"], dtype=np.int64)
            ct = np.asarray(ed["comp_tids"], dtype=np.int64)
            e2_out[ek] = {}
            for fm, ik in (("primary", "ids_pri"), ("raw", "ids_raw"), ("q_near", "ids_q_near")):
                t1, _ = gp_mod.eval_fp32_readout_batched(lm, W_lm, softcap, ed[ik], PAD_ID, d10_tids, batch_size=32)
                e2_out[ek][fm] = {"acc": round(float((t1 == at).mean()), 5), "said_comp": round(float((t1 == ct).mean()), 5), "non_digit": round(float(np.mean([int(x) not in d10_set for x in t1])), 5)}
        return e2_out

    def _eval_step100(gn: str, s: int, heads: tuple[tuple[int, int], ...], dp100: Path, tm100: dict[str, Any]) -> dict[str, Any]:
        an = f"{gn}_s{s}_step100"
        ep = out_dir / f"eval_{an}.json"
        dsha = old_s2.sha256_file(dp100)
        if ep.exists():
            ec = json.loads(ep.read_text(encoding="utf-8"))
            if ec.get("schema_version") == EVAL_SCHEMA_VERSION and ec.get("delta_sha256") == dsha:
                print(f"  [EVAL100 SKIP] {an}: cached", flush=True)
                return ec
        te = time.time()
        ai = old_s2.apply_gemma_delta_any_hd(lm, orig_snap, dp100)
        iv = old_s2.verify_untargeted_rows_exact_any_hd(lm, orig_snap, list(heads))
        assert iv["untargeted_q_o_and_donor_k_exact_match"] is True
        t1_p, _ = gp_mod.eval_fp32_readout_batched(lm, W_lm, softcap, pri_ids, PAD_ID, all_cls, batch_size=32)
        sc_p = _sum_st(t1_p)
        t1_r, _ = gp_mod.eval_fp32_readout_batched(lm, W_lm, softcap, raw_ids, PAD_ID, all_cls, batch_size=32)
        sc_r = _sum_st(t1_r)
        t1_q, _ = gp_mod.eval_fp32_readout_batched(lm, W_lm, softcap, qn_ids, PAD_ID, all_cls, batch_size=32)
        sc_q = _sum_st(t1_q)
        w_raw = float(gp_mod.eval_wt2_nll_gemma(lm, W_lm, softcap, wt2_raw, 64))
        w_bos = float(gp_mod.eval_wt2_nll_gemma(lm, W_lm, softcap, wt2_bos, 64))
        cc_r, _ = g2s1_mod.eval_chat_cost_50(model, lm, W_lm, softcap, gtok, chat50_ids, dev, ref_chat_cache)
        old_s2.restore_q_weights_any_hd(lm, orig_snap)
        rec = {
            "schema_version": EVAL_SCHEMA_VERSION, "arm": an, "group": gn, "seed": s, "step": EARLY_STEP,
            "heads": [f"L{l}H{h}" for l, h in heads], "delta_l2": tm100["delta_l2"], "delta_sha256": dsha,
            "fisher_pen_all": tm100["final_fisher_pen_all"], "per_head_l2": tm100.get("per_head_l2", {}),
            "apply_info": ai, "invariance": iv,
            "wt2_bos_nll": round(w_bos, 6), "d_wt2_bos_nll": round(w_bos - u_wt2_bos, 6),
            "wt2_raw_nll": round(w_raw, 6), "d_wt2_raw_nll": round(w_raw - u_wt2_raw, 6),
            "chat_cost_50": cc_r,
            "forms": {"primary": sc_p, "raw": sc_r, "q_near": sc_q},
            "elapsed_eval_sec": round(time.time() - te, 2),
        }
        old_s2.atomic_write_json(ep, rec)
        ap = v0935.compute_aggregates(sc_p)
        tbl2 = 0.5 * (sc_p[TABLE_2_CELLS[0]]["acc"] + sc_p[TABLE_2_CELLS[1]]["acc"])
        print(
            f"  [EVAL100 OK] {an}: W8={ap['WEAK_8']:.4f} W6={ap['WEAK_6']:.4f} tbl2={tbl2:.3f} sV1={sc_p['scope_V1:py_nocmt']['acc']:.3f} | "
            f"acA={sc_p['c2:alias_chain:A']['acc']:.3f} acB={sc_p['c2:alias_chain:B']['acc']:.3f} fabB={sc_p['c2:func_arg_binding:B']['acc']:.3f} | "
            f"dWTb={rec['d_wt2_bos_nll']:+.5f} c50kl={cc_r['mean_kl_first32_full_vocab']:.6f} ({rec['elapsed_eval_sec']:.1f}s)",
            flush=True,
        )
        return rec

    # 3. Train & evaluate 6 deltas (each evaluated at step 100 AND step 500)
    jobs = (
        [("S_HEAD_TOP3", s, S_HEAD_TOP3) for s in v0935.SEEDS_3]
        + [("S_HEAD_MED3", s, S_HEAD_MED3) for s in v0935.SEEDS_3]
    )
    recs_100: dict[str, list[dict[str, Any]]] = {"S_HEAD_TOP3": [], "S_HEAD_MED3": []}
    recs_500: dict[str, list[dict[str, Any]]] = {"S_HEAD_TOP3": [], "S_HEAD_MED3": []}

    for ji, (gn, s, heads) in enumerate(jobs, 1):
        an = f"{gn}_s{s}"
        dp100 = out_dir / f"delta_{an}_step100.pt"
        dp500 = out_dir / f"delta_{an}.pt"
        ep500 = out_dir / f"eval_{an}.json"
        pp500 = out_dir / f"preds_{an}_pri.npy"

        if dp100.exists() and dp500.exists():
            tm100 = json.loads(str(torch.load(dp100, map_location="cpu", weights_only=True)["meta_json"]))
            tm500 = json.loads(str(torch.load(dp500, map_location="cpu", weights_only=True)["meta_json"]))
            print(f"[TRAIN SKIP {ji}/6] {an}: cached (L2_100={tm100['delta_l2']:.3f}, L2_500={tm500['delta_l2']:.3f})", flush=True)
        else:
            print(f"[TRAIN {ji}/6] {an} heads={[f'L{l}H{h}' for l, h in heads]} mu={FROZEN_MU:g} steps={FROZEN_STEPS}...", flush=True)
            tm100, tm500 = train_one_kfac_delta_with_ckpt100(
                an, gn, s, heads, nc_ids, nc_ans, sh_A, sh_G,
                FROZEN_MU, FROZEN_STEPS, EARLY_STEP, lm, W_lm, sc_val, orig_snap,
                dp100, dp500, v0935.SEED_TRAIN_BASE_NC + s, dev,
            )
            print(f"  [SAVED] {an} L2_100={tm100['delta_l2']:.4f} L2_500={tm500['delta_l2']:.4f} fpen500={tm500['final_fisher_pen_all']:.2e} peak={tm500['peak_vram_gb']:.2f}GB ({tm500['elapsed_train_sec']:.1f}s)", flush=True)

        recs_100[gn].append(_eval_step100(gn, s, heads, dp100, tm100))

        dsha500 = old_s2.sha256_file(dp500)
        loaded5 = False
        if ep500.exists() and pp500.exists():
            ec = json.loads(ep500.read_text(encoding="utf-8"))
            if ec.get("schema_version") == EVAL_SCHEMA_VERSION and ec.get("delta_sha256") == dsha500:
                recs_500[gn].append(ec)
                loaded5 = True
                print(f"  [EVAL500 SKIP] {an}: cached", flush=True)

        if not loaded5:
            te = time.time()
            ai = old_s2.apply_gemma_delta_any_hd(lm, orig_snap, dp500)
            iv = old_s2.verify_untargeted_rows_exact_any_hd(lm, orig_snap, list(heads))
            assert iv["untargeted_q_o_and_donor_k_exact_match"] is True
            t1_p, _ = gp_mod.eval_fp32_readout_batched(lm, W_lm, softcap, pri_ids, PAD_ID, all_cls, batch_size=32)
            sc_p = _sum_st(t1_p)
            t1_r, _ = gp_mod.eval_fp32_readout_batched(lm, W_lm, softcap, raw_ids, PAD_ID, all_cls, batch_size=32)
            sc_r = _sum_st(t1_r)
            t1_q, _ = gp_mod.eval_fp32_readout_batched(lm, W_lm, softcap, qn_ids, PAD_ID, all_cls, batch_size=32)
            sc_q = _sum_st(t1_q)
            rep_f = g1_mod.batch_greedy_generate_gemma(model, gtok, fre_ids, max_new_tokens=16, batch_size=64, device=dev)
            sc_f, fre_sha = _sum_free(rep_f)
            del rep_f
            e2_r = _eval_e2()
            w_raw = float(gp_mod.eval_wt2_nll_gemma(lm, W_lm, softcap, wt2_raw, 64))
            w_bos = float(gp_mod.eval_wt2_nll_gemma(lm, W_lm, softcap, wt2_bos, 64))
            dk_r = old_s2.eval_dev_kl_gemma(lm, W_lm, softcap, dev_ref_raw, dev)
            dk_t = old_s2.eval_dev_kl_gemma(lm, W_lm, softcap, dev_ref_tpl, dev)
            cc_r, _ = g2s1_mod.eval_chat_cost_50(model, lm, W_lm, softcap, gtok, chat50_ids, dev, ref_chat_cache)
            g1h_r, _ = v0935.summarize_g1h_for_preds(t1_p, slice_indices, aux["g1h_metas"], gtok, base_cls_map)
            old_s2.restore_q_weights_any_hd(lm, orig_snap)

            tmp_p = out_dir / f"preds_{an}_pri.tmp.npy"
            np.save(tmp_p, t1_p.astype(np.uint32))
            os.replace(tmp_p, pp500)
            rec = {
                "schema_version": EVAL_SCHEMA_VERSION, "arm": an, "group": gn, "seed": s, "step": FROZEN_STEPS,
                "heads": [f"L{l}H{h}" for l, h in heads], "delta_l2": tm500["delta_l2"], "delta_sha256": dsha500,
                "train_meta": tm500, "apply_info": ai, "invariance": iv,
                "wt2_bos_nll": round(w_bos, 6), "d_wt2_bos_nll": round(w_bos - u_wt2_bos, 6),
                "wt2_raw_nll": round(w_raw, 6), "d_wt2_raw_nll": round(w_raw - u_wt2_raw, 6),
                "dev_kl_raw_bos": round(dk_r, 6), "dev_kl_template": round(dk_t, 6),
                "chat_cost_50": cc_r, "free_replies_sha256": fre_sha,
                "e2_tables": e2_r, "g1h_primary": g1h_r,
                "forms": {"primary": sc_p, "raw": sc_r, "free": sc_f, "q_near": sc_q},
                "elapsed_eval_sec": round(time.time() - te, 2),
            }
            old_s2.atomic_write_json(ep500, rec)
            recs_500[gn].append(rec)
            ap = v0935.compute_aggregates(sc_p)
            tbl2 = 0.5 * (sc_p[TABLE_2_CELLS[0]]["acc"] + sc_p[TABLE_2_CELLS[1]]["acc"])
            print(
                f"  [EVAL500 OK] {an}: W8={ap['WEAK_8']:.4f} W6={ap['WEAK_6']:.4f} tbl2={tbl2:.3f} sV1={sc_p['scope_V1:py_nocmt']['acc']:.3f} sV2={sc_p['scope_V2:py_nocmt']['acc']:.3f} | "
                f"acA={sc_p['c2:alias_chain:A']['acc']:.3f} acB={sc_p['c2:alias_chain:B']['acc']:.3f} fabA={sc_p['c2:func_arg_binding:A']['acc']:.3f} fabB={sc_p['c2:func_arg_binding:B']['acc']:.3f} vsB={sc_p['c2:var_shadowing:B']['acc']:.3f} | "
                f"dWTb={rec['d_wt2_bos_nll']:+.5f} dWTr={rec['d_wt2_raw_nll']:+.5f} c50kl={cc_r['mean_kl_first32_full_vocab']:.6f} ({rec['elapsed_eval_sec']:.1f}s)",
                flush=True,
            )

    # 4. Eager original-order alias_chain:A/B line-level delta_alpha at BOTH step 100 and step 500
    gp_mod.set_gemma_attn_impl(model, "eager")
    eval_ac_ids = {fm: [pri_ids[i] for i in slice_indices[f"c2:alias_chain:{fm}"]] for fm in ("A", "B")}
    eval_ac_rpos = {
        fm: [s4_mod.locate_alias_chain_line_tokens(gtok, pri_ids[i], s4_mod.parse_alias_chain(raw_prompts[i], fm, str(records[i]["ans_str"]), str(records[i]["comp_str"]))) for i in slice_indices[f"c2:alias_chain:{fm}"]]
        for fm in ("A", "B")
    }

    def _ad(cur, base):
        return {
            "by_role": {k: round(cur["by_role"][k] - base["by_role"][k], 5) for k in sw_mod.ALL_SEM_ROLES},
            "by_slot": {k: round(cur["by_slot"][k] - base["by_slot"][k], 5) for k in ("slot_1", "slot_2", "slot_3", "slot_4")},
        }

    old_s2.restore_q_weights_any_hd(lm, orig_snap)
    unt_att = {
        gn: {
            fm: sw_mod._extract_eager_att_by_role_and_slot(lm, layers, eval_ac_ids[fm], eval_ac_rpos[fm], ("b", "c", "a", "d"), hset, dev, batch_size=32, check_softmax_sum=(fm == "A"))
            for fm in ("A", "B")
        }
        for gn, hset in (("S_HEAD_TOP3", S_HEAD_TOP3), ("S_HEAD_MED3", S_HEAD_MED3))
    }
    eager_da: dict[str, Any] = {"untouched": unt_att, "step_100": {}, "step_500": {}}
    for st_lbl, suf in (("step_100", "_step100"), ("step_500", "")):
        for gn, hset in (("S_HEAD_TOP3", S_HEAD_TOP3), ("S_HEAD_MED3", S_HEAD_MED3)):
            psd = {}
            for s in v0935.SEEDS_3:
                old_s2.apply_gemma_delta_any_hd(lm, orig_snap, out_dir / f"delta_{gn}_s{s}{suf}.pt")
                psd[f"s{s}"] = {
                    fm: {"delta_alpha_signed": _ad(sw_mod._extract_eager_att_by_role_and_slot(lm, layers, eval_ac_ids[fm], eval_ac_rpos[fm], ("b", "c", "a", "d"), hset, dev, batch_size=32), unt_att[gn][fm])}
                    for fm in ("A", "B")
                }
            eager_da[st_lbl][gn] = {
                "per_seed": psd,
                "mean_delta_by_role": {fm: {rk: round(float(np.mean([psd[f"s{s}"][fm]["delta_alpha_signed"]["by_role"][rk] for s in v0935.SEEDS_3])), 5) for rk in sw_mod.ALL_SEM_ROLES} for fm in ("A", "B")},
                "mean_delta_by_slot": {fm: {sk: round(float(np.mean([psd[f"s{s}"][fm]["delta_alpha_signed"]["by_slot"][sk] for s in v0935.SEEDS_3])), 5) for sk in ("slot_1", "slot_2", "slot_3", "slot_4")} for fm in ("A", "B")},
            }
    old_s2.restore_q_weights_any_hd(lm, orig_snap)

    del orig_snap, dev_ref_raw, dev_ref_tpl, ref_chat_cache, W_lm, lm_head, _norm, layers, lm, model
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.synchronize()
    resid_mb = round(torch.cuda.memory_allocated() / (1024.0 * 1024.0), 2)
    assert resid_mb < 128.0, f"Residual VRAM {resid_mb} MB"

    # Summarize step 100 compactly
    def _sum100(gn: str, rs: list[dict[str, Any]]) -> dict[str, Any]:
        cb = v0935.evaluate_cost_bars(unt_pri, [r["forms"]["primary"] for r in rs], [float(r["d_wt2_bos_nll"]) for r in rs], u_wt2_bos)
        out_f = {}
        for fm in ("primary", "q_near", "raw"):
            w8s = [v0935.compute_aggregates(r["forms"][fm])["WEAK_8"] for r in rs]
            w6s = [v0935.compute_aggregates(r["forms"][fm])["WEAK_6"] for r in rs]
            t2s = [0.5 * (r["forms"][fm][TABLE_2_CELLS[0]]["acc"] + r["forms"][fm][TABLE_2_CELLS[1]]["acc"]) for r in rs]
            out_f[fm] = {
                "WEAK_8": {"mean": round(float(np.mean(w8s)), 5), "seeds": [round(float(x), 5) for x in w8s]},
                "WEAK_6": {"mean": round(float(np.mean(w6s)), 5), "seeds": [round(float(x), 5) for x in w6s]},
                "table_rows_2": {"mean": round(float(np.mean(t2s)), 5), "seeds": [round(float(x), 5) for x in t2s]},
            }
        kc_list = (
            "scope_V1:py_nocmt", "scope_V2:py_nocmt", "s3a:kv_log_not_recent",
            "s3a:table_rows_not_recent", "s3a:table_rows_recent",
            "c2:alias_chain:A", "c2:alias_chain:B", "c2:func_arg_binding:A", "c2:func_arg_binding:B",
            "c2:var_shadowing:A", "c2:var_shadowing:B",
        )
        return {
            "group": gn, "step": EARLY_STEP,
            "delta_l2_mean": round(float(np.mean([r["delta_l2"] for r in rs])), 5),
            "delta_l2_seeds": [round(float(r["delta_l2"]), 5) for r in rs],
            "fisher_pen_all_mean": float(f"{float(np.mean([r['fisher_pen_all'] for r in rs])):.4e}"),
            "aggregates": out_f,
            "key_cells_primary": {c: {"mean": round(float(np.mean([r["forms"]["primary"][c]["acc"] for r in rs])), 5), "seeds": [r["forms"]["primary"][c]["acc"] for r in rs]} for c in kc_list},
            "key_cells_q_near": {c: {"mean": round(float(np.mean([r["forms"]["q_near"][c]["acc"] for r in rs])), 5), "seeds": [r["forms"]["q_near"][c]["acc"] for r in rs]} for c in ("c2:alias_chain:A", "c2:alias_chain:B", "c2:func_arg_binding:A", "c2:func_arg_binding:B")},
            "dWT2_with_BOS_mean": round(float(np.mean([r["d_wt2_bos_nll"] for r in rs])), 6),
            "dWT2_without_BOS_mean": round(float(np.mean([r["d_wt2_raw_nll"] for r in rs])), 6),
            "chat50_kl_mean": round(float(np.mean([r["chat_cost_50"]["mean_kl_first32_full_vocab"] for r in rs])), 6),
            "chat50_ident_mean": round(float(np.mean([r["chat_cost_50"]["frac_identical_text"] for r in rs])), 5),
            "n_missed_cost_bars": int(cb["n_missed_cost_bars"]),
            "missed_cost_bars": cb["distinct_missed_labels"],
            "max_stayout_drop_mean": float(cb["stay_out_8"]["max_observed_drop_mean"]),
        }

    s100_top = _sum100("S_HEAD_TOP3", recs_100["S_HEAD_TOP3"])
    s100_med = _sum100("S_HEAD_MED3", recs_100["S_HEAD_MED3"])

    # Summarize step 500 via tc_mod.summarize_group_recs
    unt_aggs = {fm: v0935.compute_aggregates(chat_rec["forms"][fm]) for fm in ("primary", "q_near", "raw", "free")}
    gs_top = tc_mod.summarize_group_recs("S_HEAD_TOP3", S_HEAD_TOP3, recs_500["S_HEAD_TOP3"], unt_aggs, u_wt2_bos, u_wt2_raw)
    gs_med = tc_mod.summarize_group_recs("S_HEAD_MED3", S_HEAD_MED3, recs_500["S_HEAD_MED3"], unt_aggs, u_wt2_bos, u_wt2_raw)
    gs_top["table_rows_2_primary"] = round(0.5 * (gs_top["cell_means_primary"][TABLE_2_CELLS[0]]["mean"] + gs_top["cell_means_primary"][TABLE_2_CELLS[1]]["mean"]), 5)
    gs_med["table_rows_2_primary"] = round(0.5 * (gs_med["cell_means_primary"][TABLE_2_CELLS[0]]["mean"] + gs_med["cell_means_primary"][TABLE_2_CELLS[1]]["mean"]), 5)
    gs_top["per_head_l2_seeds"] = [r["train_meta"].get("per_head_l2", {}) for r in recs_500["S_HEAD_TOP3"]]
    gs_med["per_head_l2_seeds"] = [r["train_meta"].get("per_head_l2", {}) for r in recs_500["S_HEAD_MED3"]]

    cb_top = v0935.evaluate_cost_bars(unt_pri, [r["forms"]["primary"] for r in recs_500["S_HEAD_TOP3"]], [float(r["d_wt2_bos_nll"]) for r in recs_500["S_HEAD_TOP3"]], u_wt2_bos)
    cb_med = v0935.evaluate_cost_bars(unt_pri, [r["forms"]["primary"] for r in recs_500["S_HEAD_MED3"]], [float(r["d_wt2_bos_nll"]) for r in recs_500["S_HEAD_MED3"]], u_wt2_bos)
    w8_spec = v0935.classify_target_and_verdict(unt_aggs["primary"]["WEAK_8"], [v0935.compute_aggregates(r["forms"]["primary"])["WEAK_8"] for r in recs_500["S_HEAD_TOP3"]], [v0935.compute_aggregates(r["forms"]["primary"])["WEAK_8"] for r in recs_500["S_HEAD_MED3"]], cb_top["all_cost_bars_pass"], cb_top["distinct_missed_labels"])
    w6_spec = v0935.classify_target_and_verdict(unt_aggs["primary"]["WEAK_6"], [v0935.compute_aggregates(r["forms"]["primary"])["WEAK_6"] for r in recs_500["S_HEAD_TOP3"]], [v0935.compute_aggregates(r["forms"]["primary"])["WEAK_6"] for r in recs_500["S_HEAD_MED3"]], cb_top["all_cost_bars_pass"], cb_top["distinct_missed_labels"])

    main_reading = classify_shead_reading(
        s100_top["aggregates"]["primary"]["WEAK_8"]["mean"] - s100_med["aggregates"]["primary"]["WEAK_8"]["mean"],
        s100_top["aggregates"]["primary"]["WEAK_6"]["mean"] - s100_med["aggregates"]["primary"]["WEAK_6"]["mean"],
        gs_top["aggregates_by_form"]["primary"]["WEAK_8"]["mean"] - gs_med["aggregates_by_form"]["primary"]["WEAK_8"]["mean"],
        float(cb_top["stay_out_8"]["max_observed_drop_mean"]),
        float(cb_med["stay_out_8"]["max_observed_drop_mean"]),
        int(cb_top["n_missed_cost_bars"]),
        int(cb_med["n_missed_cost_bars"]),
        float(gs_top["dWT2_with_BOS"]["mean"]),
        float(gs_med["dWT2_with_BOS"]["mean"]),
    )

    # 7-class alias_chain + 3-class func_arg_binding + paired bootstrap (both strictly held out!)
    brng = np.random.default_rng(SEED_SH_BOOT)
    ac_bd: dict[str, Any] = {}
    ho_boot: dict[str, Any] = {}
    for cn in ("c2:alias_chain:A", "c2:alias_chain:B", "c2:func_arg_binding:A", "c2:func_arg_binding:B"):
        ix = np.asarray(slice_indices[cn], dtype=np.int64)
        ok_u = (t1_p0[ix] == ans_arr[ix]).astype(np.float64)
        ho_boot[cn] = {}
        is_ac = cn.startswith("c2:alias_chain:")
        if is_ac:
            fm = cn.split(":")[-1]
            pm = [s4_mod.parse_alias_chain(raw_prompts[i], fm, str(records[i]["ans_str"]), str(records[i]["comp_str"])) for i in ix]
            ac_bd[cn] = {"untouched": s4_mod.classify_alias_chain_7class(t1_p0[ix], pm, tid_to_digit)}
        for gn in ("S_HEAD_TOP3", "S_HEAD_MED3"):
            ps = [np.load(out_dir / f"preds_{gn}_s{s}_pri.npy").astype(np.int64)[ix] for s in v0935.SEEDS_3]
            if is_ac:
                ac_bd[cn][gn] = {
                    "pooled_480": s4_mod.classify_alias_chain_7class(np.concatenate(ps), pm * 3, tid_to_digit),
                    "per_seed_frac_all": {f"s{v0935.SEEDS_3[k]}": s4_mod.classify_alias_chain_7class(ps[k], pm, tid_to_digit)["frac_of_all"] for k in range(3)},
                }
            s_oks = [(p == ans_arr[ix]).astype(np.float64) for p in ps]
            ho_boot[cn][gn] = {
                "seed_avg_per_item_n160": qc_mod.paired_item_boot(np.mean(s_oks, axis=0), ok_u, brng),
                "per_seed": {f"s{v0935.SEEDS_3[k]}": qc_mod.paired_item_boot(s_oks[k], ok_u, brng) for k in range(3)},
            }

    # Held-out half-bars vs locked NARROW drops
    def _ho_bars(gs: dict[str, Any], cb: dict[str, Any]) -> dict[str, Any]:
        halves = {"c2:alias_chain:A": 0.228125, "c2:alias_chain:B": 0.160415, "c2:func_arg_binding:A": 0.050000, "c2:func_arg_binding:B": 0.225000}
        res = {}
        for c, hb in halves.items():
            d = round(float(unt_pri[c]["acc"]) - float(gs["cell_means_primary"][c]["mean"]), 5)
            ds = [round(float(unt_pri[c]["acc"]) - float(x), 5) for x in gs["cell_means_primary"][c]["seeds"]]
            res[c] = {"drop_mean": d, "drop_seeds": ds, "half_bar": hb, "below_half_mean": d < hb, "n_seeds_below_half": sum(x < hb for x in ds)}
        res["max_stayout_drop_mean"] = float(cb["stay_out_8"]["max_observed_drop_mean"])
        res["all_cost_bars_pass"] = bool(cb["all_cost_bars_pass"])
        res["n_missed_cost_bars"] = int(cb["n_missed_cost_bars"])
        res["missed_labels"] = cb["distinct_missed_labels"]
        return res

    # Head-to-head table with table_rows_2 column added
    def _tbl2(gs: dict[str, Any]) -> float:
        return round(0.5 * (float(gs["cell_means_primary"][TABLE_2_CELLS[0]]["mean"]) + float(gs["cell_means_primary"][TABLE_2_CELLS[1]]["mean"])), 5)

    h2h = [
        {**pb_mod.build_h2h_row("NARROW", s2_rep["group_summaries"]["NARROW"], s2_rep["arm_readings"]["NARROW"]["cost_bars"], s2_rep["arm_readings"]["NARROW"]["weak_8"]["label"], unt_pri), "table_rows_2": _tbl2(s2_rep["group_summaries"]["NARROW"])},
        {**pb_mod.build_h2h_row("BASE_HEADS", s2_rep["group_summaries"]["BASE_HEADS"], s2_rep["arm_readings"]["BASE_HEADS"]["cost_bars"], s2_rep["arm_readings"]["BASE_HEADS"]["weak_8"]["label"], unt_pri), "table_rows_2": _tbl2(s2_rep["group_summaries"]["BASE_HEADS"])},
        {**pb_mod.build_h2h_row("TESTC_KFAC", tc_rep["group_summaries"]["TESTC_KFAC"], tc_rep["cost_bars_arm"], tc_rep["verdict_weak_8"]["label"], unt_pri), "table_rows_2": _tbl2(tc_rep["group_summaries"]["TESTC_KFAC"])},
        {**pb_mod.build_h2h_row("CTRL_TESTC_KFAC", tc_rep["group_summaries"]["CTRL_TESTC_KFAC"], tc_rep["cost_bars_ctrl_reference"], "CTRL_REF", unt_pri), "table_rows_2": _tbl2(tc_rep["group_summaries"]["CTRL_TESTC_KFAC"])},
        {**pb_mod.build_h2h_row("PROTECTED_BROAD", pb_rep["group_summaries"]["PROTECTED_BROAD"], pb_rep["cost_bars_arm"], pb_rep["verdict_weak_8"]["label"], unt_pri), "table_rows_2": _tbl2(pb_rep["group_summaries"]["PROTECTED_BROAD"])},
        {**pb_mod.build_h2h_row("S_HEAD_TOP3", gs_top, cb_top, w8_spec["label"], unt_pri), "table_rows_2": gs_top["table_rows_2_primary"]},
        {**pb_mod.build_h2h_row("S_HEAD_MED3", gs_med, cb_med, "MED_CTRL", unt_pri), "table_rows_2": gs_med["table_rows_2_primary"]},
    ]
    top_minus_med_500 = {
        k: round(float(h2h[-2][k]) - float(h2h[-1][k]), 6)
        for k in ("WEAK_8", "WEAK_6", "table_rows_2", "sV1_nc", "sV2_nc", "kv_nr", "acA_heldout", "acB_heldout", "acA_q_near", "fabA", "fabB", "fabB_q_near", "vsA", "vsB", "dWT2_with_BOS", "dWT2_without_BOS", "chat50_kl_full")
    }
    top_minus_testc_500 = {
        k: round(float(h2h[-2][k]) - float(h2h[2][k]), 6)
        for k in ("WEAK_8", "WEAK_6", "table_rows_2", "sV1_nc", "sV2_nc", "kv_nr", "acA_heldout", "acB_heldout", "acA_q_near", "fabA", "fabB", "fabB_q_near", "vsA", "vsB", "dWT2_with_BOS", "dWT2_without_BOS", "chat50_kl_full")
    }

    report: dict[str, Any] = {
        "status": "OK",
        "experiment": "GEMMA4_E2B_IT_S_HEAD_ARM_3SEED_STEP100_500",
        "authority_ref": "AUTHOR'S NOTE 16:13 PT Sec 4(c) + 18:00 PT Queue C + 18:25 PT #3",
        "model_chat": f"google/gemma-4-E2B-it@{REV_E2B_IT}",
        "upstream_hashes": {
            "step2": EXPECTED_STEP2_SHA,
            "testb_blind": EXPECTED_TESTB_BLIND_SHA,
            "testc": EXPECTED_TESTC_SHA,
            "protected_broad": EXPECTED_PB_SHA,
            "bundle": EXPECTED_BUNDLE_SHA,
            "ctrl_kfac": EXPECTED_CTRL_KFAC_SHA,
            "b2iv_all160_lam001": b2_sha,
            "shead_kfac_all": kfac_sha,
            "c67f00ed_nc_ids": nc_ids_sha,
        },
        "head_selection": {
            "source": "Test B B2(iv) S_head(lam = 0.01), exact parity max_top15_diff=0.0 vs 6acbea6, overall median=116.103237",
            "S_HEAD_TOP3": {"heads": TOP3_META, "n_params": 1966080, "mean_S_head": round(float(np.mean([m["S_head_lam001"] for m in TOP3_META])), 6), "mean_layer": 21.0},
            "S_HEAD_MED3": {"heads": MED3_META, "n_params": 1966080, "mean_S_head": round(float(np.mean([m["S_head_lam001"] for m in MED3_META])), 6), "mean_layer": 24.67, "selection_rule": "2 full_attention + 1 sliding_attention (1,966,080 params exact match), disjoint from TOP3/CHAT_OWN/CTRL_CHAT_OWN/BASE_HEADS, minimizing |S_head - 116.103237|"},
            "raw_ranks_79_80_81_note": "L15H0 (#79, 118.93), L21H0 (#80, 116.48), L22H4 (#81, 115.73) are all sliding_attention (1,179,648 params, 40% fewer than TOP3).",
        },
        "frozen_config": {
            "mix": "c67f00ed_8000 (both alias_chain and func_arg_binding strictly held out)",
            "pool": "exact Test C 14-cell 3,168-pos (wt2_fisher 15d6303f + chat_fisher 1912eb84 + X_struct 4244700d), M=2",
            "mu": FROZEN_MU, "steps": FROZEN_STEPS, "early_step": EARLY_STEP, "lambda_kl": FROZEN_LAMBDA_KL,
            "rng_seeds": [v0935.SEED_TRAIN_BASE_NC + s for s in v0935.SEEDS_3],
            "kfac_mc_seed": SEED_SH_KFAC_MC, "boot_seed": SEED_SH_BOOT,
            "untouched_wt2_with_BOS": round(u_wt2_bos, 6),
            "untouched_wt2_without_BOS_descriptive": round(u_wt2_raw, 6),
        },
        "kfac_meta": kfac_meta,
        "kfac_psd_audit": psd_audit,
        "main_comparative_reading": main_reading,
        "specificity_bar_reported_not_main": {"weak_8": w8_spec, "weak_6": w6_spec, "note": "Per 16:13 PT Sec 4(c), +0.10 specificity bar is reported but NOT the main reading."},
        "step_100_summaries": {"S_HEAD_TOP3": s100_top, "S_HEAD_MED3": s100_med},
        "step_500_heldout_bars": {"S_HEAD_TOP3": _ho_bars(gs_top, cb_top), "S_HEAD_MED3": _ho_bars(gs_med, cb_med)},
        "step_500_cost_bars_top3": cb_top,
        "step_500_cost_bars_med3": cb_med,
        "step_500_alias_chain_7class_primary": ac_bd,
        "step_500_heldout_paired_boot_primary": ho_boot,
        "eager_alias_chain_line_delta_alpha": eager_da,
        "head_to_head_step500_primary": h2h,
        "two_sided_top3_minus_med3_step500": top_minus_med_500,
        "two_sided_top3_minus_testc_step500": top_minus_testc_500,
        "group_summaries_step500": {"S_HEAD_TOP3": gs_top, "S_HEAD_MED3": gs_med},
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
    print(f"  MAIN READING: {main_reading['label']} | s100 dW8={main_reading['dW8_step100_top_minus_med']:+.4f} dW6={main_reading['dW6_step100_top_minus_med']:+.4f} | s500 dW8={main_reading['dW8_step500_top_minus_med']:+.4f}")
    print(f"  TOP3 s500: W8={gs_top['aggregates_by_form']['primary']['WEAK_8']['mean']:.5f} W6={gs_top['aggregates_by_form']['primary']['WEAK_6']['mean']:.5f} tbl2={gs_top['table_rows_2_primary']:.4f} acA={gs_top['cell_means_primary']['c2:alias_chain:A']['mean']:.4f} acB={gs_top['cell_means_primary']['c2:alias_chain:B']['mean']:.4f} fabB={gs_top['cell_means_primary']['c2:func_arg_binding:B']['mean']:.4f} dWTb={gs_top['dWT2_with_BOS']['mean']:+.5f} c50kl={gs_top['chat_cost_50_mean']['mean_kl_first32_full_vocab_mean']:.6f} miss={cb_top['n_missed_cost_bars']} {cb_top['distinct_missed_labels']}")
    print(f"  MED3 s500: W8={gs_med['aggregates_by_form']['primary']['WEAK_8']['mean']:.5f} W6={gs_med['aggregates_by_form']['primary']['WEAK_6']['mean']:.5f} tbl2={gs_med['table_rows_2_primary']:.4f} acA={gs_med['cell_means_primary']['c2:alias_chain:A']['mean']:.4f} acB={gs_med['cell_means_primary']['c2:alias_chain:B']['mean']:.4f} fabB={gs_med['cell_means_primary']['c2:func_arg_binding:B']['mean']:.4f} dWTb={gs_med['dWT2_with_BOS']['mean']:+.5f} c50kl={gs_med['chat_cost_50_mean']['mean_kl_first32_full_vocab_mean']:.6f} miss={cb_med['n_missed_cost_bars']} {cb_med['distinct_missed_labels']}")
    print(f"  post_unload_vram_mb={resid_mb:.2f} elapsed_sec={report['elapsed_sec']:.2f}")


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Queue C: S_HEAD_ARM (top-3 vs matched median-3 S_head, step 100 & 500).")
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
