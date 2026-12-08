#!/usr/bin/env python3
"""Sequential S_HEAD_ARM Follow-Up Controls (19:52 PT B/C/D + 20:02 PT F).

Shared immutable runner executing ONE arm per invocation (--arm), strictly reusing the frozen
c67f00ed / kfac_pen_mu2000_s500 recipe (incl. step 100 & step 500 eval and shared M=2 K-FAC draw
SEED_SH_KFAC_MC = 20262641, exact parity <= 1e-6 vs shead_kfac_all.pt):
  1. layer_low3      (19:52 PT B, 3 seeds): L24H5 (#48), L24H6 (#38), L15H0 (#79) — 1,966,080 params,
                     exact same layers [L24, L24, L15] & types as TOP3; separates leverage vs layer.
  2. nopen_top3_s101 (19:52 PT C, 1 seed):  TOP3 heads, mu=0, lambda_kl=0 — highlights scope_V1:py_nocmt
                     (K-FAC damping vs L15/L24 capacity) and held-out protection.
  3. union6          (19:52 PT D, 3 seeds): TOP3 + CHAT_OWN (6 heads, 3,932,160 params — capability
                     candidate, NOT param-matched specificity); mu=2000 SUMMED across all 6 heads.
  4. gradnorm_top3   (20:02 PT F, 3 seeds): numerator top-3 L24H7 (full), L20H3 (slid), L18H7 (slid)
                     — 1,572,864 params (-20.0% vs TOP3's 1,966,080); tests S_head curvature term.

Both alias_chain:A/B and func_arg_binding:A/B are STRICTLY HELD OUT in c67f00ed.
Exploratory open-book scores only (0 paper/ diffs; zero raw prompt/reply text stored).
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
import run_exploratory_gemma4_e2b_it_shead_arm_cuda as sha_mod  # noqa: E402
import run_exploratory_gemma4_e2b_it_step0b_and_m2b_qnear_cuda as s0b_mod  # noqa: E402
import run_exploratory_gemma4_e2b_it_step4_m4_testa_cuda as s4_mod  # noqa: E402
import run_exploratory_gemma4_e2b_it_testb_replay_fisher_cuda as tb_mod  # noqa: E402
import run_exploratory_gemma4_e2b_it_testc_kfac_cuda as tc_mod  # noqa: E402
import run_exploratory_gemma4_e2b_it_wt2_pos_split_and_boot_cuda as qc_mod  # noqa: E402
import run_exploratory_gemma4_e2b_repair_pilot_cuda as gp_mod  # noqa: E402

REV_E2B_IT = g1_mod.REV_E2B_IT
PAD_ID = g1_mod.PAD_ID
BOS_ID = g1_mod.BOS_ID
EVAL_SCHEMA_VERSION = "gemma4_e2b_it_shead_followups_v1"

FROZEN_MU = 2000.0
FROZEN_STEPS = 500
EARLY_STEP = 100
FROZEN_LAMBDA_KL = 0.0
MC_SAMPLES = 2
SEED_SH_KFAC_MC = sha_mod.SEED_SH_KFAC_MC  # 20262641 — exact draw parity w/ S_HEAD_ARM!

EXT_KFAC_LAYERS: tuple[int, ...] = (15, 18, 20, 21, 24, 27, 29)
TABLE_2_CELLS: tuple[str, str] = ("s3a:table_rows_not_recent", "s3a:table_rows_recent")
HELDOUT_4: tuple[str, ...] = (
    "c2:alias_chain:A",
    "c2:alias_chain:B",
    "c2:func_arg_binding:A",
    "c2:func_arg_binding:B",
)
HALF_BARS: dict[str, float] = {
    "c2:alias_chain:A": 0.228125,
    "c2:alias_chain:B": 0.160415,
    "c2:func_arg_binding:A": 0.050000,
    "c2:func_arg_binding:B": 0.225000,
}

S_HEAD_TOP3: tuple[tuple[int, int], ...] = ((24, 7), (24, 3), (15, 1))
CHAT_OWN: tuple[tuple[int, int], ...] = tuple(v0935.CHAT_OWN)
LAYER_LOW3: tuple[tuple[int, int], ...] = ((24, 5), (24, 6), (15, 0))
UNION6: tuple[tuple[int, int], ...] = S_HEAD_TOP3 + CHAT_OWN
GRADNORM_TOP3: tuple[tuple[int, int], ...] = ((24, 7), (20, 3), (18, 7))

# Disjoint bootstrap seeds strictly above S_HEAD_ARM D0 (20262653)
ARM_SPECS: dict[str, dict[str, Any]] = {
    "layer_low3": {
        "group_name": "LAYER_LOW3",
        "heads": LAYER_LOW3,
        "expected_n_params": 1966080,
        "param_note": "2 full (512) + 1 sliding (256) = 1,966,080 params (exact layer/type/param match to TOP3; mean layer 21.00)",
        "seeds": (101, 102, 103),
        "mu": FROZEN_MU,
        "boot_seed": 20262655,
        "authority_ref": "AUTHOR'S NOTE 2026-12-07 19:52 PT item B (blind pred locked at 8d0eb2f)",
        "report_name": "exploratory_gemma4_e2b_it_layer_low3_report.json",
        "ckpt_subdir": "gemma4_e2b_it_layer_low3",
        "is_param_matched_specificity": True,
    },
    "nopen_top3_s101": {
        "group_name": "NOPEN_TOP3_s101",
        "heads": S_HEAD_TOP3,
        "expected_n_params": 1966080,
        "param_note": "2 full (512) + 1 sliding (256) = 1,966,080 params (same heads as TOP3; unprotected mu=0, lambda_kl=0)",
        "seeds": (101,),
        "mu": 0.0,
        "boot_seed": 20262656,
        "authority_ref": "AUTHOR'S NOTE 2026-12-07 19:52 PT item C (blind pred locked at 8d0eb2f)",
        "report_name": "exploratory_gemma4_e2b_it_nopen_top3_s101_report.json",
        "ckpt_subdir": "gemma4_e2b_it_nopen_top3_s101",
        "is_param_matched_specificity": False,
    },
    "union6": {
        "group_name": "UNION6",
        "heads": UNION6,
        "expected_n_params": 3932160,
        "param_note": "4 full (512) + 2 sliding (256) = 3,932,160 params (+100% vs TOP3; capability candidate, NOT param-matched specificity; mu=2000 SUMMED across all 6 heads)",
        "seeds": (101, 102, 103),
        "mu": FROZEN_MU,
        "boot_seed": 20262657,
        "authority_ref": "AUTHOR'S NOTE 2026-12-07 19:52 PT item D (blind pred locked at 8d0eb2f)",
        "report_name": "exploratory_gemma4_e2b_it_union6_report.json",
        "ckpt_subdir": "gemma4_e2b_it_union6",
        "is_param_matched_specificity": False,
    },
    "gradnorm_top3": {
        "group_name": "GRADNORM_TOP3",
        "heads": GRADNORM_TOP3,
        "expected_n_params": 1572864,
        "param_note": "1 full (512) + 2 sliding (256) = 1,572,864 params (-393,216 / -20.0% vs TOP3's 1,966,080); numerator top-3 heads",
        "seeds": (101, 102, 103),
        "mu": FROZEN_MU,
        "boot_seed": 20262658,
        "authority_ref": "AUTHOR'S NOTE 2026-12-07 20:02 PT item F (blind pred locked at 9bbb08c)",
        "report_name": "exploratory_gemma4_e2b_it_gradnorm_top3_report.json",
        "ckpt_subdir": "gemma4_e2b_it_gradnorm_top3",
        "is_param_matched_specificity": False,
    },
}

EXPECTED_STEP2_SHA = "6612d13fb86b9ba948a580fc04bd5d638ff871f401a3bfab3b60aabf6a90c753"
EXPECTED_TESTC_SHA = "035559f2b4b9365f2c941984f0a90b9a97392723f1cf69355424c721b7cc8c44"
EXPECTED_NOPEN_SHA = "994af079d91dd55b427ebf5c876725abcd517d1c2c6769ca38f5c4e85ecc8a45"
EXPECTED_PB_SHA = "89d3ff2beb9367292357f6df89660b7e90971c435843e9c928e50ad8289cd387"
EXPECTED_SHEAD_ARM_SHA = "42b6c733352c3986ab0ea44b8b07f2b5de7df1dd891db0e690e70e27ea464375"
EXPECTED_SHUFFLE_SHA = "a009d338c872259e7cc675c18f2d6ce9de08b03bdf00051f6fd0668929c01885"
EXPECTED_SHEAD_KFAC_SHA = "a6c75a1d7312fe0ecdde421917d2fe5cb561a51662f55c752f81f0ed88536013"
EXPECTED_BUNDLE_SHA = "cb1a08bd473aaced8cf15694484a32a273e1fa6b5a3dedcc554917629b3ebd20"
EXPECTED_XSTRUCT_FULL_SHA = "4244700dc2c0a7ed56424ded9e292c3bc9649cbc8312350564316ae64e2014f3"
EXPECTED_WT2_FISH_SHA = "15d6303f6eb5744d8099368f89a1b7a5439c3dded75c8002a9833f139b1de024"
EXPECTED_CHAT_FISH_SHA = "1912eb84f48a2641dc2fc6bfafe4c0d320cd56782b50ee7af93a0e253200ec60"


def default_v4_dir() -> Path:
    return SCRIPT_DIR.parent / "v4_reasoning_unlock"


def default_ext_kfac_path() -> Path:
    return sha_mod.default_out_dir() / "shead_kfac_ext_L15_18_20_21_24_27_29.pt"


def select_layer_low3_from_b2iv(all_160: list[dict[str, Any]]) -> tuple[tuple[int, int], ...]:
    """Programmatic 19:52 PT item B selection: lowest L15 sliding excl H1 + 2 lowest L24 in {2,4,5,6}."""
    l15 = sorted([r for r in all_160 if int(r["layer"]) == 15 and int(r["h"]) != 1], key=lambda x: (float(x["S_head"]), int(x["h"])))
    l24 = sorted([r for r in all_160 if int(r["layer"]) == 24 and int(r["h"]) in (2, 4, 5, 6)], key=lambda x: (float(x["S_head"]), int(x["h"])))
    assert len(l15) == 7 and len(l24) == 4
    return ((int(l24[0]["layer"]), int(l24[0]["h"])), (int(l24[1]["layer"]), int(l24[1]["h"])), (int(l15[0]["layer"]), int(l15[0]["h"])))


def select_gradnorm_top3_from_shuffle(all_160_shuf: list[dict[str, Any]]) -> tuple[tuple[int, int], ...]:
    """Programmatic 20:02 PT item F selection: top-3 heads by step-0 task ||grad||_F^2."""
    top3 = sorted(all_160_shuf, key=lambda x: (-float(x["numer_real_fro2"]), x["head"]))[:3]
    return tuple((int(r["layer"]), int(r["h"])) for r in top3)


def classify_layer_low3(w8_low3: float, w8_top3: float) -> str:
    """19:52 PT item B labels: LEVERAGE (<= TOP3 - 0.15), LAYER (>= TOP3 - 0.05), else MIXED."""
    if w8_low3 <= w8_top3 - 0.15:
        return "LEVERAGE"
    if w8_low3 >= w8_top3 - 0.05:
        return "LAYER"
    return "MIXED"


def score_arm_verdict_and_referee(
    arm_key: str,
    gs: dict[str, Any],
    cb: dict[str, Any],
    unt_pri: dict[str, Any],
    top3_w8: float,
    top3_c50kl: float,
) -> dict[str, Any]:
    """Compute pre-registered arm label + blind referee prediction scorecard."""
    w8 = float(gs["aggregates_by_form"]["primary"]["WEAK_8"]["mean"])
    sv1 = float(gs["cell_means_primary"]["scope_V1:py_nocmt"]["mean"])
    tbl2 = float(gs["table_rows_2_primary"])
    c50kl = float(gs["chat_cost_50_mean"]["mean_kl_first32_full_vocab_mean"])
    n_miss = int(cb["n_missed_cost_bars"])
    ho_acc = {c: float(gs["cell_means_primary"][c]["mean"]) for c in HELDOUT_4}
    ho_drop = {c: round(float(unt_pri[c]["acc"]) - ho_acc[c], 6) for c in HELDOUT_4}

    if arm_key == "layer_low3":
        lbl = classify_layer_low3(w8, top3_w8)
        ok_lbl = lbl == "MIXED"
        ok_rng = 0.55 <= w8 <= 0.75
        ok_kl = c50kl >= 0.0004
        return {
            "registered_label": lbl,
            "diff_vs_top3_weak8": round(w8 - top3_w8, 6),
            "thresholds": {"top3_weak8": top3_w8, "leverage_le": round(top3_w8 - 0.15, 6), "layer_ge": round(top3_w8 - 0.05, 6)},
            "referee_prediction": {
                "status": "BLIND_BEFORE_PREREG_AND_RUN",
                "authority": "AUTHOR'S NOTE 2026-12-07 19:52 PT item B (locked at 8d0eb2f)",
                "n_matched": int(ok_lbl) + int(ok_rng) + int(ok_kl),
                "n_total": 3,
                "overall_match": bool(ok_lbl and ok_rng and ok_kl),
                "checks": {
                    "label_is_MIXED": {"match": ok_lbl, "observed": lbl},
                    "weak8_in_0p55_0p75": {"match": ok_rng, "observed": round(w8, 6)},
                    "chat50_kl_ge_0p0004": {"match": ok_kl, "observed": round(c50kl, 6)},
                },
            },
        }
    if arm_key == "nopen_top3_s101":
        ac_a = ho_acc["c2:alias_chain:A"]
        fab_b = ho_acc["c2:func_arg_binding:B"]
        ok_ac = ac_a < 0.30
        ok_fb = fab_b < 0.70
        ok_w8 = w8 >= 0.85
        return {
            "registered_label": "UNPROTECTED_DIAGNOSTIC_S101",
            "referee_prediction": {
                "status": "BLIND_BEFORE_PREREG_AND_RUN",
                "authority": "AUTHOR'S NOTE 2026-12-07 19:52 PT item C (locked at 8d0eb2f)",
                "n_matched": int(ok_ac) + int(ok_fb) + int(ok_w8),
                "n_total": 3,
                "overall_match": bool(ok_ac and ok_fb and ok_w8),
                "checks": {
                    "acA_lt_0p30": {"match": ok_ac, "observed": round(ac_a, 6)},
                    "fabB_lt_0p70": {"match": ok_fb, "observed": round(fab_b, 6)},
                    "weak8_ge_0p85": {"match": ok_w8, "observed": round(w8, 6)},
                },
            },
        }
    if arm_key == "union6":
        ok_sv1 = sv1 >= 0.85
        ok_t2 = tbl2 >= 0.55
        ok_ho = all(v < 0.10 for v in ho_drop.values())
        ok_kl = c50kl <= 0.0008
        ok_mb = n_miss <= 1
        return {
            "registered_label": "CAPABILITY_CANDIDATE_0_OR_1_MISS" if ok_mb else f"CAPABILITY_CANDIDATE_{n_miss}_MISS",
            "referee_prediction": {
                "status": "BLIND_BEFORE_PREREG_AND_RUN",
                "authority": "AUTHOR'S NOTE 2026-12-07 19:52 PT item D (locked at 8d0eb2f)",
                "n_matched": int(ok_sv1) + int(ok_t2) + int(ok_ho) + int(ok_kl) + int(ok_mb),
                "n_total": 5,
                "overall_match": bool(ok_sv1 and ok_t2 and ok_ho and ok_kl and ok_mb),
                "checks": {
                    "scope_V1_nocmt_ge_0p85": {"match": ok_sv1, "observed": round(sv1, 6)},
                    "table_rows_2_ge_0p55": {"match": ok_t2, "observed": round(tbl2, 6)},
                    "all_4_heldout_drops_lt_0p10": {"match": ok_ho, "observed_drops": ho_drop},
                    "chat50_kl_le_0p0008": {"match": ok_kl, "observed": round(c50kl, 6)},
                    "missed_cost_bars_le_1": {"match": ok_mb, "observed": n_miss},
                },
            },
        }
    if arm_key == "gradnorm_top3":
        ok_w8 = abs(w8 - top3_w8) <= 0.08
        ok_kl = c50kl > top3_c50kl
        ok_ho = all(v < 0.10 for v in ho_drop.values())
        return {
            "registered_label": "CURVATURE_TERM_CONTROL_3SEED",
            "diff_vs_top3_weak8": round(w8 - top3_w8, 6),
            "diff_vs_top3_chat50_kl": round(c50kl - top3_c50kl, 6),
            "referee_prediction": {
                "status": "BLIND_BEFORE_PREREG_AND_RUN",
                "authority": "AUTHOR'S NOTE 2026-12-07 20:02 PT item F (locked at 9bbb08c)",
                "n_matched": int(ok_w8) + int(ok_kl) + int(ok_ho),
                "n_total": 3,
                "overall_match": bool(ok_w8 and ok_kl and ok_ho),
                "checks": {
                    "weak8_within_0p08_of_top3": {"match": ok_w8, "observed": round(w8, 6), "top3": top3_w8, "abs_diff": round(abs(w8 - top3_w8), 6)},
                    "chat50_kl_gt_top3": {"match": ok_kl, "observed": round(c50kl, 6), "top3": top3_c50kl},
                    "all_4_heldout_drops_lt_0p10": {"match": ok_ho, "observed_drops": ho_drop},
                },
            },
        }
    raise ValueError(f"Unknown arm_key={arm_key}")


def train_one_kfac_delta_general(
    arm_name: str,
    group_name: str,
    seed: int,
    heads: tuple[tuple[int, int], ...],
    expected_n_params: int,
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
    """Exact copy of sha_mod.train_one_kfac_delta_with_ckpt100 generalizing expected_n_params & logging per_head_fpen.

    K-FAC penalty is strictly SUMMED across all targeted heads (NOT averaged per head):
      fpen = sum_{lh in heads} 0.5 * Tr(dW_{lh}^T G_{lh} dW_{lh} A_l)
      loss = L_CE + mu * fpen   (when mu == 0, penalty backward is skipped; fpen still logged).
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
        per_head_fpen: dict[str, float] = {}
        with torch.no_grad():
            for (li, hi), prm in sorted(sp_obj["dq"].items()):
                dt_g = prm.detach().to(dtype=torch.float32)
                hp = float(tb_mod.fisher_quad_penalty(dt_g, G_gpu[(li, hi)], A_gpu[li]).item())
                fpen_post += hp
                per_head_fpen[f"L{li}H{hi}"] = float(f"{hp:.6e}")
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
            "objective": "ce_hard_plus_true_fisher_kfac" if mu > 0.0 else "ce_hard_only_mu0_kl0",
            "penalty_aggregation": "sum_over_heads",
            "frozen_config_name": "kfac_pen_mu2000_s500" if mu > 0.0 else "unprotected_mu0_kl0_s500",
            "used_answer_key": True,
            "heads": [[li, hi] for li, hi in heads],
            "n_trainable": sum(int(p.numel()) for p in sp_obj["params"]),
            "mu": mu,
            "lambda_kl": FROZEN_LAMBDA_KL,
            "fisher_set": "wt2_chat_guards_14cell_3168",
            "kfac_mc_seed": SEED_SH_KFAC_MC,
            "custom_grad_hooks": False,
            "n_pool": n_tr,
            "eff_bs": gp_mod.GRAD_ACCUM * gp_mod.LOOKUP_MB,
            "delta_l2": round(dl2, 6),
            "per_head_l2": per_head_l2,
            "per_head_fpen": per_head_fpen,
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
        assert n_trainable == v0935.head_param_count_gemma(heads) == expected_n_params, (n_trainable, expected_n_params, heads)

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

            # Strict SUM over all heads (never averaged per head!)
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


def summarize_group_any_n(
    gn: str,
    heads: tuple[tuple[int, int], ...],
    recs: list[dict[str, Any]],
    unt_aggs: dict[str, dict[str, float]],
    unt_wt2_bos: float,
    unt_wt2_raw: float,
) -> dict[str, Any]:
    """Use exact tc_mod.summarize_group_recs for n=3, and identical schema for n=1."""
    if len(recs) == 3:
        gs = tc_mod.summarize_group_recs(gn, heads, recs, unt_aggs, unt_wt2_bos, unt_wt2_raw)
    else:
        assert len(recs) == 1
        r = recs[0]
        aggs_by_form: dict[str, Any] = {}
        for fm in ("primary", "q_near", "raw", "free"):
            sa = v0935.compute_aggregates(r["forms"][fm])
            aggs_by_form[fm] = {
                k: {
                    "base": round(float(unt_aggs[fm][k]), 6),
                    "seeds": [round(float(sa[k]), 6)],
                    "mean": round(float(sa[k]), 6),
                    "std": 0.0,
                    "gain_vs_chat_alone": round(float(sa[k]) - float(unt_aggs[fm][k]), 6),
                }
                for k in sa
            }
        cell_pri = {
            c: {"seeds": [round(float(r["forms"]["primary"][c]["acc"]), 5)], "mean": round(float(r["forms"]["primary"][c]["acc"]), 5), "std": 0.0}
            for c in r["forms"]["primary"]
        }
        cell_qn = {
            c: {"seeds": [round(float(r["forms"]["q_near"][c]["acc"]), 5)], "mean": round(float(r["forms"]["q_near"][c]["acc"]), 5), "std": 0.0}
            for c in r["forms"]["q_near"]
        }
        cc = r["chat_cost_50"]
        gs = {
            "heads": [f"L{l}H{h}" for l, h in heads],
            "n_params": v0935.head_param_count_gemma(heads),
            "mix": "c67f00ed",
            "objective": r["train_meta"]["objective"],
            "frozen_config": r["train_meta"]["frozen_config_name"],
            "used_answer_key": True,
            "delta_l2_seeds": [round(float(r["delta_l2"]), 6)],
            "delta_l2_mean": round(float(r["delta_l2"]), 6),
            "fisher_pen_all_seeds": [float(r["train_meta"]["final_fisher_pen_all"])],
            "fisher_pen_all_mean": float(r["train_meta"]["final_fisher_pen_all"]),
            "delta_sha256s": [r["delta_sha256"]],
            "dWT2_with_BOS": {"base": round(unt_wt2_bos, 6), "seeds": [round(float(r["d_wt2_bos_nll"]), 6)], "mean": round(float(r["d_wt2_bos_nll"]), 6), "std": 0.0},
            "dWT2_without_BOS_companion": {"base": round(unt_wt2_raw, 6), "seeds": [round(float(r["d_wt2_raw_nll"]), 6)], "mean": round(float(r["d_wt2_raw_nll"]), 6), "std": 0.0},
            "dev_kl_raw_bos_mean": round(float(r["dev_kl_raw_bos"]), 6),
            "dev_kl_template_mean": round(float(r["dev_kl_template"]), 6),
            "chat_cost_50_mean": {
                "frac_identical_text_mean": round(float(cc["frac_identical_text"]), 5),
                "frac_identical_text_seeds": [round(float(cc["frac_identical_text"]), 5)],
                "mean_kl_first32_full_vocab_mean": round(float(cc["mean_kl_first32_full_vocab"]), 6),
                "mean_kl_first32_full_vocab_seeds": [round(float(cc["mean_kl_first32_full_vocab"]), 6)],
                "mean_kl_first32_top32_mean": round(float(cc.get("mean_kl_first32_top32", cc["mean_kl_first32_full_vocab"])), 6),
            },
            "aggregates_by_form": aggs_by_form,
            "e2_tables_no_bar": r["e2_tables"],
            "g1h_transitions_primary": r["g1h_primary"],
            "cell_means_primary": cell_pri,
            "cell_means_q_near": cell_qn,
        }
    gs["table_rows_2_primary"] = round(
        0.5 * (float(gs["cell_means_primary"][TABLE_2_CELLS[0]]["mean"]) + float(gs["cell_means_primary"][TABLE_2_CELLS[1]]["mean"])),
        5,
    )
    gs["per_head_l2_seeds"] = [r["train_meta"].get("per_head_l2", {}) for r in recs]
    gs["per_head_fpen_seeds"] = [r["train_meta"].get("per_head_fpen", {}) for r in recs]
    hkeys = sorted(gs["per_head_l2_seeds"][0].keys())
    gs["per_head_l2_mean"] = {k: round(float(np.mean([d[k] for d in gs["per_head_l2_seeds"]])), 6) for k in hkeys}
    gs["per_head_fpen_mean"] = {k: float(f"{float(np.mean([d[k] for d in gs['per_head_fpen_seeds']])):.6e}") for k in hkeys}
    gs["cell_means_free"] = {
        c: {"seeds": [round(float(r["forms"]["free"][c]["acc"]), 5) for r in recs], "mean": round(float(np.mean([r["forms"]["free"][c]["acc"] for r in recs])), 5)}
        for c in recs[0]["forms"]["free"]
    }
    gs["cell_means_raw"] = {
        c: {"seeds": [round(float(r["forms"]["raw"][c]["acc"]), 5) for r in recs], "mean": round(float(np.mean([r["forms"]["raw"][c]["acc"] for r in recs])), 5)}
        for c in recs[0]["forms"]["raw"]
    }
    return gs


def compute_subdelta_cosines_union6(out_dir: Path, seeds: tuple[int, ...]) -> dict[str, Any]:
    """Compare UNION6's TOP3 sub-delta vs S_HEAD_TOP3 and CHAT_OWN sub-delta vs TESTC_KFAC (float64)."""
    import torch

    ck_root = Path.home() / "systemone/saved_livesync_ckpts"
    def _cos_dict(d1: dict[str, Any], d2: dict[str, Any], hlist: tuple[tuple[int, int], ...]) -> dict[str, float]:
        v1s, v2s = [], []
        per_h = {}
        for l, h in hlist:
            k = f"{l}:{h}"
            a = d1[k].detach().to(torch.float64).reshape(-1)
            b = d2[k].detach().to(torch.float64).reshape(-1)
            per_h[f"L{l}H{h}"] = round(float(torch.dot(a, b) / (a.norm() * b.norm())), 6)
            v1s.append(a); v2s.append(b)
        ca = torch.cat(v1s); cb = torch.cat(v2s)
        return {"combined": round(float(torch.dot(ca, cb) / (ca.norm() * cb.norm())), 6), "per_head": per_h}

    vs_top3, vs_tc = {}, {}
    sub_l2 = {}
    for s in seeds:
        du = torch.load(out_dir / f"delta_UNION6_s{s}.pt", map_location="cpu", weights_only=True)["dq"]
        dt = torch.load(ck_root / f"gemma4_e2b_it_shead_arm/delta_S_HEAD_TOP3_s{s}.pt", map_location="cpu", weights_only=True)["dq"]
        dc = torch.load(ck_root / f"gemma4_e2b_it_testc_kfac/delta_TESTC_KFAC_s{s}.pt", map_location="cpu", weights_only=True)["dq"]
        vs_top3[f"s{s}"] = _cos_dict(du, dt, S_HEAD_TOP3)
        vs_tc[f"s{s}"] = _cos_dict(du, dc, CHAT_OWN)
        l2_t = math.sqrt(sum(float(du[f"{l}:{h}"].double().pow(2).sum().item()) for l, h in S_HEAD_TOP3))
        l2_c = math.sqrt(sum(float(du[f"{l}:{h}"].double().pow(2).sum().item()) for l, h in CHAT_OWN))
        sub_l2[f"s{s}"] = {"top3_sub_l2": round(l2_t, 5), "chat_own_sub_l2": round(l2_c, 5)}
    return {
        "union6_top3_subset_vs_S_HEAD_TOP3": {
            "mean_combined": round(float(np.mean([vs_top3[f"s{s}"]["combined"] for s in seeds])), 6),
            "per_seed": vs_top3,
        },
        "union6_chat_own_subset_vs_TESTC_KFAC": {
            "mean_combined": round(float(np.mean([vs_tc[f"s{s}"]["combined"] for s in seeds])), 6),
            "per_seed": vs_tc,
        },
        "subset_l2": sub_l2,
    }


def mode_self_test() -> None:
    """Zero-GPU unit tests: head selection, param counts, penalty summation, labels/scorers, n=1 cost_bars, SHAs."""
    import torch

    # 1. Disjoint bootstrap seeds strictly > 20262653
    bseeds = [sp["boot_seed"] for sp in ARM_SPECS.values()]
    assert len(set(bseeds)) == 4 and min(bseeds) > 20262653, bseeds

    # 2. Exact param counts
    for k, sp in ARM_SPECS.items():
        pc = v0935.head_param_count_gemma(sp["heads"])
        assert pc == sp["expected_n_params"], (k, pc, sp["expected_n_params"])
    assert ARM_SPECS["gradnorm_top3"]["expected_n_params"] == int(0.8 * 1966080)
    assert ARM_SPECS["union6"]["expected_n_params"] == 2 * 1966080

    # 3. Penalty summation check: 6 identical heads = 2.0x 3 identical heads (NOT averaged!)
    A_t = torch.eye(8)
    G_t = 2.0 * torch.eye(4)
    dw = torch.ones(4, 8)
    p3 = sum(float(tb_mod.fisher_quad_penalty(dw, G_t, A_t).item()) for _ in range(3))
    p6 = sum(float(tb_mod.fisher_quad_penalty(dw, G_t, A_t).item()) for _ in range(6))
    assert abs(p6 - 2.0 * p3) < 1e-10 and p3 > 0.0

    # 4. Programmatic head selections vs committed files + upstream SHA locks
    v4 = default_v4_dir()
    assert old_s2.sha256_file(v4 / "exploratory_gemma4_e2b_it_g2_step2_v0935_report.json") == EXPECTED_STEP2_SHA
    assert old_s2.sha256_file(v4 / "exploratory_gemma4_e2b_it_testc_kfac_report.json") == EXPECTED_TESTC_SHA
    assert old_s2.sha256_file(v4 / "exploratory_gemma4_e2b_it_nopen_kl0_s101_report.json") == EXPECTED_NOPEN_SHA
    assert old_s2.sha256_file(v4 / "exploratory_gemma4_e2b_it_protected_broad_report.json") == EXPECTED_PB_SHA
    assert old_s2.sha256_file(v4 / "exploratory_gemma4_e2b_it_shead_arm_report.json") == EXPECTED_SHEAD_ARM_SHA
    assert old_s2.sha256_file(v4 / "exploratory_gemma4_e2b_it_shead_shuffle_ctrl_report.json") == EXPECTED_SHUFFLE_SHA
    assert old_s2.sha256_file(sha_mod.default_out_dir() / "shead_kfac_all.pt") == EXPECTED_SHEAD_KFAC_SHA
    assert old_s2.sha256_file(tb_mod.default_out_dir() / "frozen_testb_bundle.pt") == EXPECTED_BUNDLE_SHA

    b2d = json.loads((sha_mod.default_out_dir() / "b2iv_all160_lam001.json").read_text(encoding="utf-8"))
    assert select_layer_low3_from_b2iv(b2d["all_160"]) == LAYER_LOW3
    shf = json.loads((v4 / "exploratory_gemma4_e2b_it_shead_shuffle_ctrl_report.json").read_text(encoding="utf-8"))
    assert select_gradnorm_top3_from_shuffle(shf["all_160_heads"]) == GRADNORM_TOP3

    # 5. Layer-low3 classifier + referee scorers for all 4 arms
    assert classify_layer_low3(0.65, 0.838542) == "LEVERAGE"
    assert classify_layer_low3(0.72, 0.838542) == "MIXED"
    assert classify_layer_low3(0.80, 0.838542) == "LAYER"
    unt_fake = {c: {"acc": 0.80} for c in HELDOUT_4}
    gs_fake = {
        "aggregates_by_form": {"primary": {"WEAK_8": {"mean": 0.72}}},
        "cell_means_primary": {**{c: {"mean": 0.78} for c in HELDOUT_4}, "scope_V1:py_nocmt": {"mean": 0.88}},
        "table_rows_2_primary": 0.60,
        "chat_cost_50_mean": {"mean_kl_first32_full_vocab_mean": 0.0005},
    }
    cb_fake = {"n_missed_cost_bars": 0}
    assert score_arm_verdict_and_referee("layer_low3", gs_fake, cb_fake, unt_fake, 0.838542, 0.000645)["referee_prediction"]["overall_match"] is True
    assert score_arm_verdict_and_referee("union6", gs_fake, cb_fake, unt_fake, 0.838542, 0.000645)["referee_prediction"]["overall_match"] is True
    assert score_arm_verdict_and_referee("gradnorm_top3", gs_fake, cb_fake, unt_fake, 0.838542, 0.000645)["referee_prediction"]["n_matched"] == 1
    assert score_arm_verdict_and_referee("nopen_top3_s101", gs_fake, cb_fake, unt_fake, 0.838542, 0.000645)["referee_prediction"]["n_matched"] == 0

    # 6. Verify v0935.evaluate_cost_bars works for BOTH n=1 and n=3 on real untouched eval_chat_alone.json
    chat_rec = json.loads((v0935.default_out_dir() / "eval_chat_alone.json").read_text(encoding="utf-8"))
    up = chat_rec["forms"]["primary"]
    uw = float(chat_rec["wt2_bos_nll"])
    cb1 = v0935.evaluate_cost_bars(up, [up], [0.0], uw)
    cb3 = v0935.evaluate_cost_bars(up, [up, up, up], [0.0, 0.0, 0.0], uw)
    assert cb1["n_missed_cost_bars"] == 0 and cb3["n_missed_cost_bars"] == 0

    with tempfile.TemporaryDirectory() as td:
        tp = Path(td) / "f.json"
        old_s2.atomic_write_json(tp, {"ok": True})
        assert json.loads(tp.read_text(encoding="utf-8"))["ok"] is True

    print("SELF_TEST_OK: all 6 unit checks passed (seeds, params, penalty sum, programmatic heads/SHAs, 4 scorers, n=1&3 cost_bars).")


def mode_run(args: argparse.Namespace) -> None:
    import torch
    from transformers import AutoTokenizer

    t0 = time.time()
    assert torch.cuda.is_available()
    arm_key = str(args.arm)
    spec = ARM_SPECS[arm_key]
    gn: str = spec["group_name"]
    heads: tuple[tuple[int, int], ...] = spec["heads"]
    seeds: tuple[int, ...] = spec["seeds"]
    mu: float = float(spec["mu"])
    exp_n_params: int = int(spec["expected_n_params"])
    boot_seed: int = int(spec["boot_seed"])

    v4 = default_v4_dir()
    out_dir = Path(args.out_dir) if args.out_dir else (Path.home() / "systemone/saved_livesync_ckpts" / spec["ckpt_subdir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    rep_path = Path(args.report_path) if args.report_path else (v4 / spec["report_name"])

    # Verify all upstream report & K-FAC locks
    s2_p = v4 / "exploratory_gemma4_e2b_it_g2_step2_v0935_report.json"
    tc_p = v4 / "exploratory_gemma4_e2b_it_testc_kfac_report.json"
    np_p = v4 / "exploratory_gemma4_e2b_it_nopen_kl0_s101_report.json"
    pb_p = v4 / "exploratory_gemma4_e2b_it_protected_broad_report.json"
    sh_p = v4 / "exploratory_gemma4_e2b_it_shead_arm_report.json"
    sf_p = v4 / "exploratory_gemma4_e2b_it_shead_shuffle_ctrl_report.json"
    sh_kp = sha_mod.default_out_dir() / "shead_kfac_all.pt"
    bun_p = tb_mod.default_out_dir() / "frozen_testb_bundle.pt"
    b2_p = sha_mod.default_out_dir() / "b2iv_all160_lam001.json"

    assert old_s2.sha256_file(s2_p) == EXPECTED_STEP2_SHA
    assert old_s2.sha256_file(tc_p) == EXPECTED_TESTC_SHA
    assert old_s2.sha256_file(np_p) == EXPECTED_NOPEN_SHA
    assert old_s2.sha256_file(pb_p) == EXPECTED_PB_SHA
    assert old_s2.sha256_file(sh_p) == EXPECTED_SHEAD_ARM_SHA
    assert old_s2.sha256_file(sf_p) == EXPECTED_SHUFFLE_SHA
    assert old_s2.sha256_file(sh_kp) == EXPECTED_SHEAD_KFAC_SHA
    assert old_s2.sha256_file(bun_p) == EXPECTED_BUNDLE_SHA

    s2_rep = json.loads(s2_p.read_text(encoding="utf-8"))
    tc_rep = json.loads(tc_p.read_text(encoding="utf-8"))
    np_rep = json.loads(np_p.read_text(encoding="utf-8"))
    pb_rep = json.loads(pb_p.read_text(encoding="utf-8"))
    sh_rep = json.loads(sh_p.read_text(encoding="utf-8"))
    sf_rep = json.loads(sf_p.read_text(encoding="utf-8"))
    b2_rep = json.loads(b2_p.read_text(encoding="utf-8"))
    b2_sha = old_s2.sha256_file(b2_p)

    # Programmatic selection cross-checks + step-0 head leverage / F_keep diagnostics
    assert select_layer_low3_from_b2iv(b2_rep["all_160"]) == LAYER_LOW3
    assert select_gradnorm_top3_from_shuffle(sf_rep["all_160_heads"]) == GRADNORM_TOP3
    sf_by_h = {r["head"]: r for r in sf_rep["all_160_heads"]}
    b2_by_h = {r["head"]: r for r in b2_rep["all_160"]}
    chosen_heads_diag = []
    for li, hi in heads:
        hn = f"L{li}H{hi}"
        sr = sf_by_h[hn]
        br = b2_by_h[hn]
        assert abs(float(sr["S_real"]) - float(br["S_head"])) < 1e-4
        chosen_heads_diag.append({
            "head": hn,
            "layer": li,
            "h": hi,
            "type": sr["type"],
            "head_dim": int(sr["head_dim"]),
            "n_params": int(sr["n_params"]),
            "S_head_lam001": float(br["S_head"]),
            "rank_S_of_160": int(br["rank"]),
            "task_grad_norm_sq": float(sr["numer_real_fro2"]),
            "rank_grad_norm_sq_of_160": int(sr["rank_numer_real"]),
            "S_over_numer_real": round(float(sr["S_real"]) / float(sr["numer_real_fro2"]), 4),
            "F_keep_trace_trG_trA": float(sr["denom_curv_trace_trG_trA"]),
            "F_keep_tr_G": float(sr["tr_G"]),
            "F_keep_tr_A": float(sr["tr_A"]),
            "F_keep_denom_inv_trace": float(sr["denom_inv_trace"]),
            "rank_S_shuf_e22679d": int(sr["rank_S_shuf"]),
            "grad_cos_real_vs_shuf": float(sr["grad_cosine_real_vs_shuf"]),
        })
    mean_layer = round(float(np.mean([li for li, _ in heads])), 4)
    print(f"[ARM {gn}] heads={[x['head'] for x in chosen_heads_diag]} n_params={exp_n_params} mean_layer={mean_layer} mu={mu:g} seeds={seeds}", flush=True)
    for hd_d in chosen_heads_diag:
        print(
            f"  {hd_d['head']} ({hd_d['type']} hd={hd_d['head_dim']}): S={hd_d['S_head_lam001']:.2f} (#{hd_d['rank_S_of_160']}) "
            f"||g||^2={hd_d['task_grad_norm_sq']:.4f} (#{hd_d['rank_grad_norm_sq_of_160']}) "
            f"S/num={hd_d['S_over_numer_real']:.1f} Tr(G)*Tr(A)={hd_d['F_keep_trace_trG_trA']:.2f}",
            flush=True,
        )

    # Tokenizers, eval suite, and exact c67f00ed 8,000-item mix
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
    arm_layers = tuple(sorted({li for li, _ in heads}))
    orig_snap = old_s2.snapshot_q_weights_any_hd(lm, arm_layers)

    # 1. Build/load shared extended K-FAC at L15,18,20,21,24,27,29 (exact SEED_SH_KFAC_MC=20262641 draw parity!)
    ext_kp = default_ext_kfac_path()
    all_ext_heads = tuple(sorted(set(S_HEAD_TOP3) | set(sha_mod.S_HEAD_MED3) | set(LAYER_LOW3) | set(CHAT_OWN) | set(GRADNORM_TOP3)))
    if ext_kp.exists():
        ck = torch.load(ext_kp, map_location="cpu", weights_only=True)
        sh_A = {int(k): v.float() for k, v in ck["A_all"].items()}
        sh_G = {tuple(map(int, k.split(":"))): v.float() for k, v in ck["G_all"].items()}
        kfac_meta = json.loads(str(ck["meta_json"]))
        del ck
        print(f"  [K-FAC LOAD] {ext_kp.name} (max_rel_vs_shead_all={kfac_meta['max_rel_diff_vs_shead_kfac_all']:.2e})", flush=True)
    else:
        tf0 = time.time()
        print(f"[K-FAC] Building shared ext K-FAC layers={EXT_KFAC_LAYERS} (3,168 pos, M=2, seed={SEED_SH_KFAC_MC})...", flush=True)
        cf_tks, _, cf_cuts = s0_mod.batch_greedy_with_cutoff(model, gtok, cf_prompts, tb_mod.CHAT_FISHER_MAX_NEW, 32, dev)
        cf_full = [p + r for p, r in zip(cf_prompts, cf_tks)]
        cf_plens = [len(p) for p in cf_prompts]
        del cf_tks
        gp_mod.set_gemma_attn_impl(model, "eager")
        c15_x = tb_mod.cache_single_token_prefix(lm, xs_ids, 15, dev, batch_size=64)
        b15_w = tb_mod.cache_full_seq_prefix(lm, wt_fish, 15, dev, batch_size=8)
        b15_c = tb_mod.cache_full_seq_prefix(lm, cf_full, 15, dev, batch_size=8)
        A15, G15_all, fm15 = tb_mod.accumulate_true_fisher_kfac(
            lm, W_lm, sc_val, 15, list(EXT_KFAC_LAYERS), b15_w, b15_c, cf_plens, c15_x,
            mc_samples=MC_SAMPLES, seed=SEED_SH_KFAC_MC, dev=dev,
        )
        del c15_x, b15_w, b15_c, cf_full
        sh_A = {li: A15[li].float().cpu().clone() for li in EXT_KFAC_LAYERS}
        sh_G = {lh: G15_all[lh].float().cpu().clone() for lh in all_ext_heads}
        del A15, G15_all
        gc.collect()
        torch.cuda.empty_cache()
        gp_mod.set_gemma_attn_impl(model, "sdpa")
        assert int(fm15["n_pos_A"]) == 3168 and int(fm15["n_guard_used"]) == 1120, fm15

        # Cross-verify exact M=2 draw parity against committed shead_kfac_all.pt!
        ck_s = torch.load(sh_kp, map_location="cpu", weights_only=True)
        rel_a_map = {}
        rel_g_map = {}
        for k, v in ck_s["A_all"].items():
            li = int(k)
            rel_a_map[f"L{li}"] = float((sh_A[li].double() - v.double()).norm() / v.double().norm())
        for k, v in ck_s["G_all"].items():
            li, hi = map(int, k.split(":"))
            rel_g_map[f"L{li}H{hi}"] = float((sh_G[(li, hi)].double() - v.double()).norm() / v.double().norm())
        del ck_s
        max_rel_sh = max(list(rel_a_map.values()) + list(rel_g_map.values()))
        assert max_rel_sh <= 1e-5, f"Draw parity mismatch vs shead_kfac_all.pt: A={rel_a_map} G={rel_g_map}"

        bun = torch.load(bun_p, map_location="cpu", weights_only=True)
        rel_a27 = float((sh_A[27].double() - bun["A_all"]["27"].double()).norm() / bun["A_all"]["27"].double().norm())
        rel_a29 = float((sh_A[29].double() - bun["A_all"]["29"].double()).norm() / bun["A_all"]["29"].double().norm())
        del bun
        kfac_meta = {
            **fm15,
            "seed": SEED_SH_KFAC_MC,
            "start_layer": 15,
            "target_layers": list(EXT_KFAC_LAYERS),
            "saved_heads": [f"L{l}H{h}" for l, h in all_ext_heads],
            "rel_diff_A_vs_shead_kfac_all": {k: float(f"{v:.3e}") for k, v in rel_a_map.items()},
            "rel_diff_G_vs_shead_kfac_all": {k: float(f"{v:.3e}") for k, v in rel_g_map.items()},
            "max_rel_diff_vs_shead_kfac_all": float(f"{max_rel_sh:.3e}"),
            "rel_diff_A27_vs_testb_bundle": float(f"{rel_a27:.4e}"),
            "rel_diff_A29_vs_testb_bundle": float(f"{rel_a29:.4e}"),
            "chat_cuts": cf_cuts,
            "pool_hashes": pool_hashes,
            "elapsed_sec": round(time.time() - tf0, 2),
        }
        old_s2.atomic_torch_save(
            ext_kp,
            {"A_all": {str(k): v for k, v in sh_A.items()}, "G_all": {f"{l}:{h}": v for (l, h), v in sh_G.items()}, "meta_json": json.dumps(kfac_meta)},
        )
        print(f"  [K-FAC SAVED] {ext_kp.name} max_rel_vs_shead={max_rel_sh:.2e} relA27={rel_a27:.2e} relA29={rel_a29:.2e} ({kfac_meta['elapsed_sec']}s)", flush=True)
    ext_kfac_sha = old_s2.sha256_file(ext_kp)

    psd_audit = {
        "A": {f"L{li}": tc_mod.check_sym_psd(sh_A[li], f"sh_A[{li}]") for li in arm_layers},
        "G": {f"L{l}H{h}": tc_mod.check_sym_psd(sh_G[(l, h)], f"sh_G[{l}:{h}]") for l, h in heads},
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
                e2_out[ek][fm] = {
                    "acc": round(float((t1 == at).mean()), 5),
                    "said_comp": round(float((t1 == ct).mean()), 5),
                    "non_digit": round(float(np.mean([int(x) not in d10_set for x in t1])), 5),
                }
        return e2_out

    def _eval_step100(s: int, dp100: Path, tm100: dict[str, Any]) -> dict[str, Any]:
        an = f"{gn}_s{s}_step100" if not gn.endswith(f"_s{s}") else f"{gn}_step100"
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
            "fisher_pen_all": tm100["final_fisher_pen_all"],
            "per_head_l2": tm100.get("per_head_l2", {}),
            "per_head_fpen": tm100.get("per_head_fpen", {}),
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

    # 3. Train & evaluate each seed at step 100 AND step 500
    recs_100: list[dict[str, Any]] = []
    recs_500: list[dict[str, Any]] = []
    for ji, s in enumerate(seeds, 1):
        an = f"{gn}_s{s}" if not gn.endswith(f"_s{s}") else gn
        dp100 = out_dir / f"delta_{an}_step100.pt"
        dp500 = out_dir / f"delta_{an}.pt"
        ep500 = out_dir / f"eval_{an}.json"
        pp500 = out_dir / f"preds_{an}_pri.npy"

        if dp100.exists() and dp500.exists():
            tm100 = json.loads(str(torch.load(dp100, map_location="cpu", weights_only=True)["meta_json"]))
            tm500 = json.loads(str(torch.load(dp500, map_location="cpu", weights_only=True)["meta_json"]))
            print(f"[TRAIN SKIP {ji}/{len(seeds)}] {an}: cached (L2_500={tm500['delta_l2']:.3f})", flush=True)
        else:
            print(f"[TRAIN {ji}/{len(seeds)}] {an} mu={mu:g} steps={FROZEN_STEPS} n_params={exp_n_params}...", flush=True)
            tm100, tm500 = train_one_kfac_delta_general(
                an, gn, s, heads, exp_n_params, nc_ids, nc_ans, sh_A, sh_G,
                mu, FROZEN_STEPS, EARLY_STEP, lm, W_lm, sc_val, orig_snap,
                dp100, dp500, v0935.SEED_TRAIN_BASE_NC + s, dev,
            )
            print(
                f"  [SAVED] {an} L2_100={tm100['delta_l2']:.4f} L2_500={tm500['delta_l2']:.4f} "
                f"fpen500={tm500['final_fisher_pen_all']:.2e} peak={tm500['peak_vram_gb']:.2f}GB ({tm500['elapsed_train_sec']:.1f}s)",
                flush=True,
            )

        recs_100.append(_eval_step100(s, dp100, tm100))

        dsha500 = old_s2.sha256_file(dp500)
        loaded5 = False
        if ep500.exists() and pp500.exists():
            ec = json.loads(ep500.read_text(encoding="utf-8"))
            if ec.get("schema_version") == EVAL_SCHEMA_VERSION and ec.get("delta_sha256") == dsha500:
                recs_500.append(ec)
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
            recs_500.append(rec)
            ap = v0935.compute_aggregates(sc_p)
            af = v0935.compute_aggregates(sc_f)
            aq = v0935.compute_aggregates(sc_q)
            tbl2 = 0.5 * (sc_p[TABLE_2_CELLS[0]]["acc"] + sc_p[TABLE_2_CELLS[1]]["acc"])
            print(
                f"  [EVAL500 OK] {an}: W8={ap['WEAK_8']:.4f} W6={ap['WEAK_6']:.4f} freeW8={af['WEAK_8']:.4f} qnW8={aq['WEAK_8']:.4f} "
                f"tbl2={tbl2:.3f} sV1={sc_p['scope_V1:py_nocmt']['acc']:.3f} sV2={sc_p['scope_V2:py_nocmt']['acc']:.3f} | "
                f"acA={sc_p['c2:alias_chain:A']['acc']:.3f} acB={sc_p['c2:alias_chain:B']['acc']:.3f} fabB={sc_p['c2:func_arg_binding:B']['acc']:.3f} vsB={sc_p['c2:var_shadowing:B']['acc']:.3f} | "
                f"qn_acA={sc_q['c2:alias_chain:A']['acc']:.3f} qn_fabB={sc_q['c2:func_arg_binding:B']['acc']:.3f} | "
                f"dWTb={rec['d_wt2_bos_nll']:+.5f} c50kl={cc_r['mean_kl_first32_full_vocab']:.6f} id={cc_r['frac_identical_text']:.2f} ({rec['elapsed_eval_sec']:.1f}s)",
                flush=True,
            )

    # 4. Eager original-order alias_chain:A/B line-level delta_alpha at step 100 & step 500
    gp_mod.set_gemma_attn_impl(model, "eager")
    eval_ac_ids = {fm: [pri_ids[i] for i in slice_indices[f"c2:alias_chain:{fm}"]] for fm in ("A", "B")}
    eval_ac_rpos = {
        fm: [s4_mod.locate_alias_chain_line_tokens(gtok, pri_ids[i], s4_mod.parse_alias_chain(raw_prompts[i], fm, str(records[i]["ans_str"]), str(records[i]["comp_str"]))) for i in slice_indices[f"c2:alias_chain:{fm}"]]
        for fm in ("A", "B")
    }
    def _ad(cur: dict[str, Any], base: dict[str, Any]) -> dict[str, Any]:
        return {
            "by_role": {k: round(cur["by_role"][k] - base["by_role"][k], 5) for k in sw_mod.ALL_SEM_ROLES},
            "by_slot": {k: round(cur["by_slot"][k] - base["by_slot"][k], 5) for k in ("slot_1", "slot_2", "slot_3", "slot_4")},
        }
    old_s2.restore_q_weights_any_hd(lm, orig_snap)
    unt_att = {
        fm: sw_mod._extract_eager_att_by_role_and_slot(lm, layers, eval_ac_ids[fm], eval_ac_rpos[fm], ("b", "c", "a", "d"), heads, dev, batch_size=32, check_softmax_sum=(fm == "A"))
        for fm in ("A", "B")
    }
    eager_da: dict[str, Any] = {"untouched": unt_att, "step_100": {}, "step_500": {}}
    for st_lbl, suf in (("step_100", "_step100"), ("step_500", "")):
        psd = {}
        for s in seeds:
            an = f"{gn}_s{s}" if not gn.endswith(f"_s{s}") else gn
            old_s2.apply_gemma_delta_any_hd(lm, orig_snap, out_dir / f"delta_{an}{suf}.pt")
            psd[f"s{s}"] = {
                fm: {"delta_alpha_signed": _ad(sw_mod._extract_eager_att_by_role_and_slot(lm, layers, eval_ac_ids[fm], eval_ac_rpos[fm], ("b", "c", "a", "d"), heads, dev, batch_size=32), unt_att[fm])}
                for fm in ("A", "B")
            }
        eager_da[st_lbl] = {
            "per_seed": psd,
            "mean_delta_by_role": {fm: {rk: round(float(np.mean([psd[f"s{s}"][fm]["delta_alpha_signed"]["by_role"][rk] for s in seeds])), 5) for rk in sw_mod.ALL_SEM_ROLES} for fm in ("A", "B")},
            "mean_delta_by_slot": {fm: {sk: round(float(np.mean([psd[f"s{s}"][fm]["delta_alpha_signed"]["by_slot"][sk] for s in seeds])), 5) for sk in ("slot_1", "slot_2", "slot_3", "slot_4")} for fm in ("A", "B")},
        }
    old_s2.restore_q_weights_any_hd(lm, orig_snap)

    # Full GPU cleanup & assert < 128 MB residual VRAM
    del orig_snap, dev_ref_raw, dev_ref_tpl, ref_chat_cache, W_lm, lm_head, _norm, layers, lm, model
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.synchronize()
    resid_mb = round(torch.cuda.memory_allocated() / (1024.0 * 1024.0), 2)
    assert resid_mb < 128.0, f"Residual VRAM {resid_mb} MB >= 128 MB"

    # 5. Step 100 & Step 500 summaries, cost bars, held-out half-bars, 7-class ac, paired bootstrap
    cb100 = v0935.evaluate_cost_bars(unt_pri, [r["forms"]["primary"] for r in recs_100], [float(r["d_wt2_bos_nll"]) for r in recs_100], u_wt2_bos)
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
    kc_list = (
        "scope_V1:py_nocmt", "scope_V2:py_nocmt", "s3a:kv_log_not_recent",
        "s3a:table_rows_not_recent", "s3a:table_rows_recent",
        "s3a:python_assign_not_recent", "scope_V1:py_cmt",
        "c2:alias_chain:A", "c2:alias_chain:B", "c2:func_arg_binding:A", "c2:func_arg_binding:B",
        "c2:var_shadowing:A", "c2:var_shadowing:B",
    )
    sum100 = {
        "group": gn, "step": EARLY_STEP,
        "delta_l2_mean": round(float(np.mean([r["delta_l2"] for r in recs_100])), 5),
        "delta_l2_seeds": [round(float(r["delta_l2"]), 5) for r in recs_100],
        "fisher_pen_all_mean": float(f"{float(np.mean([r['fisher_pen_all'] for r in recs_100])):.4e}"),
        "aggregates": out100_f,
        "key_cells_primary": {c: {"mean": round(float(np.mean([r["forms"]["primary"][c]["acc"] for r in recs_100])), 5), "seeds": [r["forms"]["primary"][c]["acc"] for r in recs_100]} for c in kc_list},
        "key_cells_q_near": {c: {"mean": round(float(np.mean([r["forms"]["q_near"][c]["acc"] for r in recs_100])), 5), "seeds": [r["forms"]["q_near"][c]["acc"] for r in recs_100]} for c in HELDOUT_4},
        "dWT2_with_BOS_mean": round(float(np.mean([r["d_wt2_bos_nll"] for r in recs_100])), 6),
        "dWT2_without_BOS_mean": round(float(np.mean([r["d_wt2_raw_nll"] for r in recs_100])), 6),
        "chat50_kl_mean": round(float(np.mean([r["chat_cost_50"]["mean_kl_first32_full_vocab"] for r in recs_100])), 6),
        "chat50_ident_mean": round(float(np.mean([r["chat_cost_50"]["frac_identical_text"] for r in recs_100])), 5),
        "n_missed_cost_bars": int(cb100["n_missed_cost_bars"]),
        "missed_cost_bars": cb100["distinct_missed_labels"],
    }

    unt_aggs = {fm: v0935.compute_aggregates(chat_rec["forms"][fm]) for fm in ("primary", "q_near", "raw", "free")}
    gs500 = summarize_group_any_n(gn, heads, recs_500, unt_aggs, u_wt2_bos, u_wt2_raw)
    cb500 = v0935.evaluate_cost_bars(unt_pri, [r["forms"]["primary"] for r in recs_500], [float(r["d_wt2_bos_nll"]) for r in recs_500], u_wt2_bos)

    ho_bars: dict[str, Any] = {}
    for c, hb in HALF_BARS.items():
        d = round(float(unt_pri[c]["acc"]) - float(gs500["cell_means_primary"][c]["mean"]), 5)
        ds = [round(float(unt_pri[c]["acc"]) - float(x), 5) for x in gs500["cell_means_primary"][c]["seeds"]]
        ho_bars[c] = {"untouched": round(float(unt_pri[c]["acc"]), 5), "acc_mean": gs500["cell_means_primary"][c]["mean"], "drop_mean": d, "drop_seeds": ds, "half_bar": hb, "below_half_mean": d < hb, "n_seeds_below_half": sum(x < hb for x in ds)}
    ho_bars["max_stayout_drop_mean"] = float(cb500["stay_out_8"]["max_observed_drop_mean"])
    ho_bars["all_cost_bars_pass"] = bool(cb500["all_cost_bars_pass"])
    ho_bars["n_missed_cost_bars"] = int(cb500["n_missed_cost_bars"])
    ho_bars["missed_labels"] = cb500["distinct_missed_labels"]

    brng = np.random.default_rng(boot_seed)
    ac_bd: dict[str, Any] = {}
    ho_boot: dict[str, Any] = {}
    for cn in HELDOUT_4:
        ix = np.asarray(slice_indices[cn], dtype=np.int64)
        ok_u = (t1_p0[ix] == ans_arr[ix]).astype(np.float64)
        ps = []
        for s in seeds:
            an = f"{gn}_s{s}" if not gn.endswith(f"_s{s}") else gn
            ps.append(np.load(out_dir / f"preds_{an}_pri.npy").astype(np.int64)[ix])
        if cn.startswith("c2:alias_chain:"):
            fm = cn.split(":")[-1]
            pm = [s4_mod.parse_alias_chain(raw_prompts[i], fm, str(records[i]["ans_str"]), str(records[i]["comp_str"])) for i in ix]
            ac_bd[cn] = {
                "untouched": s4_mod.classify_alias_chain_7class(t1_p0[ix], pm, tid_to_digit),
                "pooled": s4_mod.classify_alias_chain_7class(np.concatenate(ps), pm * len(seeds), tid_to_digit),
                "per_seed_frac_all": {f"s{seeds[k]}": s4_mod.classify_alias_chain_7class(ps[k], pm, tid_to_digit)["frac_of_all"] for k in range(len(seeds))},
            }
        s_oks = [(p == ans_arr[ix]).astype(np.float64) for p in ps]
        ho_boot[cn] = {
            "seed_avg_per_item_n160": qc_mod.paired_item_boot(np.mean(s_oks, axis=0), ok_u, brng),
            "per_seed": {f"s{seeds[k]}": qc_mod.paired_item_boot(s_oks[k], ok_u, brng) for k in range(len(seeds))},
        }

    # Reference baselines & arm-specific verdict / extras
    gs_top3 = sh_rep["group_summaries_step500"]["S_HEAD_TOP3"]
    gs_med3 = sh_rep["group_summaries_step500"]["S_HEAD_MED3"]
    gs_tc = tc_rep["group_summaries"]["TESTC_KFAC"]
    gs_ct = tc_rep["group_summaries"]["CTRL_TESTC_KFAC"]
    top3_w8 = float(gs_top3["aggregates_by_form"]["primary"]["WEAK_8"]["mean"])
    top3_c50kl = float(gs_top3["chat_cost_50_mean"]["mean_kl_first32_full_vocab_mean"])

    verdict_block = score_arm_verdict_and_referee(arm_key, gs500, cb500, unt_pri, top3_w8, top3_c50kl)

    arm_extras: dict[str, Any] = {}
    if arm_key == "nopen_top3_s101":
        np_rec = np_rep.get("eval_record") or np_rep.get("nopen_kl0_s101") or np_rep
        arm_extras["scope_v1_nocmt_highlight"] = {
            "untouched_primary": round(float(unt_pri["scope_V1:py_nocmt"]["acc"]), 5),
            "NOPEN_TOP3_s101_mu0_primary": gs500["cell_means_primary"]["scope_V1:py_nocmt"]["mean"],
            "S_HEAD_TOP3_s101_mu2000_primary": float(gs_top3["cell_means_primary"]["scope_V1:py_nocmt"]["seeds"][0]),
            "S_HEAD_TOP3_3seed_mu2000_primary": float(gs_top3["cell_means_primary"]["scope_V1:py_nocmt"]["mean"]),
            "TESTC_KFAC_s101_mu2000_primary": float(gs_tc["cell_means_primary"]["scope_V1:py_nocmt"]["seeds"][0]),
            "TESTC_KFAC_3seed_mu2000_primary": float(gs_tc["cell_means_primary"]["scope_V1:py_nocmt"]["mean"]),
            "NARROW_s101_primary": float(s2_rep["group_summaries"]["NARROW"]["cell_means_primary"]["scope_V1:py_nocmt"]["seeds"][0]),
            "NOPEN_TOP3_s101_step100_primary": sum100["key_cells_primary"]["scope_V1:py_nocmt"]["mean"],
            "NOPEN_KL0_s101_report_ref": EXPECTED_NOPEN_SHA[:12],
            "note": "Separates K-FAC damping (mu=2000) vs L15/L24 head capacity on scope_V1:py_nocmt.",
        }
        del np_rec
    elif arm_key == "union6":
        arm_extras["subdelta_cosines_vs_single_triplets"] = compute_subdelta_cosines_union6(out_dir, seeds)
        arm_extras["subset_fpen_mean"] = {
            "top3_subset_sum": float(f"{sum(gs500['per_head_fpen_mean'][f'L{l}H{h}'] for l, h in S_HEAD_TOP3):.6e}"),
            "chat_own_subset_sum": float(f"{sum(gs500['per_head_fpen_mean'][f'L{l}H{h}'] for l, h in CHAT_OWN):.6e}"),
            "total_sum": gs500["fisher_pen_all_mean"],
        }
    elif arm_key in ("layer_low3", "gradnorm_top3"):
        arm_extras["comparison_refs_step500"] = {
            "S_HEAD_TOP3": {"W8_pri": top3_w8, "W6_pri": gs_top3["aggregates_by_form"]["primary"]["WEAK_6"]["mean"], "W8_free": gs_top3["aggregates_by_form"]["free"]["WEAK_8"]["mean"], "tbl2": gs_top3["table_rows_2_primary"], "sV1": gs_top3["cell_means_primary"]["scope_V1:py_nocmt"]["mean"], "c50kl": top3_c50kl, "L2": gs_top3["delta_l2_mean"], "fpen": gs_top3["fisher_pen_all_mean"]},
            "S_HEAD_MED3": {"W8_pri": gs_med3["aggregates_by_form"]["primary"]["WEAK_8"]["mean"], "W6_pri": gs_med3["aggregates_by_form"]["primary"]["WEAK_6"]["mean"], "c50kl": gs_med3["chat_cost_50_mean"]["mean_kl_first32_full_vocab_mean"], "L2": gs_med3["delta_l2_mean"], "fpen": gs_med3["fisher_pen_all_mean"]},
            "TESTC_KFAC": {"W8_pri": gs_tc["aggregates_by_form"]["primary"]["WEAK_8"]["mean"], "W6_pri": gs_tc["aggregates_by_form"]["primary"]["WEAK_6"]["mean"], "W8_free": gs_tc["aggregates_by_form"]["free"]["WEAK_8"]["mean"], "c50kl": gs_tc["chat_cost_50_mean"]["mean_kl_first32_full_vocab_mean"]},
            "CTRL_TESTC_KFAC": {"W8_pri": gs_ct["aggregates_by_form"]["primary"]["WEAK_8"]["mean"], "W6_pri": gs_ct["aggregates_by_form"]["primary"]["WEAK_6"]["mean"], "c50kl": gs_ct["chat_cost_50_mean"]["mean_kl_first32_full_vocab_mean"]},
        }

    elapsed = round(time.time() - t0, 2)
    report = {
        "status": "OK",
        "experiment": f"shead_followup_{arm_key}",
        "arm_key": arm_key,
        "group_name": gn,
        "authority_ref": spec["authority_ref"],
        "model_chat": f"google/gemma-4-E2B-it@{REV_E2B_IT}",
        "open_book_disclaimer": "Exploratory open-book scores only (0 paper/ diffs; not a coding benchmark).",
        "zero_text_stored": True,
        "upstream_hashes": {
            "step2_v0935": EXPECTED_STEP2_SHA,
            "testc_kfac": EXPECTED_TESTC_SHA,
            "nopen_kl0_s101": EXPECTED_NOPEN_SHA,
            "protected_broad": EXPECTED_PB_SHA,
            "shead_arm": EXPECTED_SHEAD_ARM_SHA,
            "shead_shuffle_ctrl": EXPECTED_SHUFFLE_SHA,
            "shead_kfac_all": EXPECTED_SHEAD_KFAC_SHA,
            "shead_kfac_ext": ext_kfac_sha,
            "b2iv_all160": b2_sha,
            "c67f00ed_nc_ids": nc_ids_sha,
            "x_struct_nontest": EXPECTED_XSTRUCT_FULL_SHA,
            "pool_hashes": pool_hashes,
        },
        "frozen_config": {
            "mix": "c67f00ed",
            "n_items": 8000,
            "both_alias_chain_and_fab_heldout": True,
            "mu": mu,
            "penalty_aggregation": "sum_over_heads",
            "lambda_kl": FROZEN_LAMBDA_KL,
            "steps": FROZEN_STEPS,
            "early_step": EARLY_STEP,
            "mc_samples": MC_SAMPLES,
            "kfac_mc_seed": SEED_SH_KFAC_MC,
            "seeds": list(seeds),
            "rng_seeds": [v0935.SEED_TRAIN_BASE_NC + s for s in seeds],
            "boot_seed": boot_seed,
            "n_params": exp_n_params,
            "param_note": spec["param_note"],
            "is_param_matched_specificity": spec["is_param_matched_specificity"],
            "mean_layer": mean_layer,
        },
        "wt2_baselines": {"with_bos_untouched": round(u_wt2_bos, 6), "without_bos_untouched_descriptive": round(u_wt2_raw, 6)},
        "chosen_heads_step0_diagnostics": chosen_heads_diag,
        "kfac_meta": kfac_meta,
        "kfac_psd_audit": psd_audit,
        "verdict_and_referee_scorecard": verdict_block,
        "arm_specific_readouts": arm_extras,
        "step_100_summary": sum100,
        "step_500_group_summary": gs500,
        "step_500_cost_bars": cb500,
        "step_500_heldout_bars": ho_bars,
        "step_500_alias_chain_7class_primary": ac_bd,
        "step_500_heldout_paired_boot_primary": ho_boot,
        "eager_alias_chain_line_delta_alpha": eager_da,
        "post_unload_vram_mb": resid_mb,
        "elapsed_sec": elapsed,
        "script_sha256": old_s2.sha256_file(Path(__file__).resolve()),
    }
    del pb_rep
    rep_path.parent.mkdir(parents=True, exist_ok=True)
    old_s2.atomic_write_json(rep_path, report)
    rsha = old_s2.sha256_file(rep_path)
    print(f"[DONE {gn}] Wrote {rep_path.name} ({rep_path.stat().st_size} B, SHA={rsha}) in {elapsed:.1f}s | post_vram={resid_mb} MB", flush=True)


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Sequential S_HEAD_ARM follow-up controls (19:52 PT B/C/D + 20:02 PT F).")
    ap.add_argument("--mode", choices=("self_test", "run"), required=True)
    ap.add_argument("--arm", choices=tuple(ARM_SPECS.keys()), default="layer_low3")
    ap.add_argument("--out-dir", default="")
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
