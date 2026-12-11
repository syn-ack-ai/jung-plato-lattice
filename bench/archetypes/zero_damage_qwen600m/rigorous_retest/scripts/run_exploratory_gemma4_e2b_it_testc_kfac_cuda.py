#!/usr/bin/env python3
"""Test C: Full 3-seed verification arm for frozen Test B true-Fisher K-FAC config.

Implements AUTHOR'S NOTE (2026-12-07 12:31 PT) Sec 5, triggered by Test B Stage 1
blind commit 6acbea6 (SHA e2d7960c..., test_c_triggered=True) and ordered BEFORE
NO_SCOPE by the AUTHOR'S NOTE (2026-12-07 15:34 PT) Sec 2(b) fork after Test B
Stage 2 single held-out read 6acc54f (SHA bb33e47a...) eliminated the alias_chain:A
drop (-0.09375) and cut alias_chain:B drop 16x (+0.02500).

Frozen config (from 6acbea6, non-test selection only):
  - kfac_pen_mu2000_s500: mu = 2000.0, steps = 500, fisher_set = wt2_chat_guards
  - Training mix: c67f00ed 8,000 items (identical to NARROW), seeds 101/102/103
    (rng_seed = 20261340 + seed = 20261441..20261443), eff_bs = 16 (GRAD_ACCUM*LOOKUP_MB),
    LR = 3e-4, WARMUP = 30, cosine to 0.1*LR, WD = 0.01, GRAD_CLIP = 1.0.
  - Loss: full-vocab CE (fp32 readout, softcap=30.0) + (mu / 2) * sum_h Tr(dW_h^T G_all[h] dW_h A_all[l])
    added directly to training loss (lambda_kl = 0.0, matching B2 verbatim; NO custom gradient hooks).

Trains & evaluates 2 groups x 3 seeds = 6 deltas:
  - TESTC_KFAC      : CHAT_OWN      (L29H1, L27H7, L29H5) — A_all/G_all loaded verbatim from
                      SHA-locked frozen_testb_bundle.pt (cb1a08bd...).
  - CTRL_TESTC_KFAC : CTRL_CHAT_OWN (L24H0, L27H0, L29H6) — matched A_all/G_all accumulated
                      on the EXACT same non-test pool & seeds (20262501..20262505, 0 held-out items).

Full Step 2 evaluation (sdpa bf16 weights + exact fp32 readout softcap=30.0):
  all 4 prompt forms (primary, q_near, raw, free), dWT2 with BOS (<= +0.01 bar) & without BOS,
  dev_kl, multi-token chat50, E2 tables, G1(h) transitions, 7-class alias_chain & 3-class
  func_arg_binding breakdowns, cost bars, locked NARROW half-bars, head-to-head vs NARROW,
  BASE_HEADS, BROAD, CONSOLIDATE, LOOP_DISTILL, and two-sided TESTC - CTRL_TESTC table.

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
from collections import Counter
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
import run_exploratory_gemma4_e2b_it_g2_step0_loop_cuda as s0_mod  # noqa: E402
import run_exploratory_gemma4_e2b_it_step0b_and_m2b_qnear_cuda as s0b_mod  # noqa: E402
import run_exploratory_gemma4_e2b_it_alias_line_swap_cuda as sw_mod  # noqa: E402
import run_exploratory_gemma4_e2b_it_step4_m4_testa_cuda as s4_mod  # noqa: E402
import run_exploratory_gemma4_e2b_it_testb_replay_fisher_cuda as tb_mod  # noqa: E402
import run_exploratory_gemma4_e2b_repair_pilot_cuda as gp_mod  # noqa: E402

REV_E2B_IT = g1_mod.REV_E2B_IT
PAD_ID = g1_mod.PAD_ID
BOS_ID = g1_mod.BOS_ID
EVAL_SCHEMA_VERSION = "gemma4_e2b_it_testc_kfac_v1"

FROZEN_NAME = "kfac_pen_mu2000_s500"
FROZEN_MU = 2000.0
FROZEN_STEPS = 500
FROZEN_LAMBDA_KL = 0.0

EXPECTED_STEP2_SHA = "6612d13fb86b9ba948a580fc04bd5d638ff871f401a3bfab3b60aabf6a90c753"
EXPECTED_PARTC_SHA = "68e749ea7a006227074808a0d3e8479c70258e6b450bfcfc861a956488b757cb"
EXPECTED_TESTB_S1_SHA = "e2d7960c763834832f0d6f8d6d8f03852dcabd825b5c0f58e5cbce27517a196d"
EXPECTED_TESTB_S2_SHA = "bb33e47a8764496ef65618b6ace0e49cbf5289e8e9083f69432c09491c2e1d6e"
EXPECTED_TESTB_BUNDLE_SHA = "cb1a08bd473aaced8cf15694484a32a273e1fa6b5a3dedcc554917629b3ebd20"
EXPECTED_SWAP_SHA = "07cc5716f900b95aae639a7b1901474bbaca10a3d8aa036d3a7cca833b4f5e49"
WORDING_LOCK_1613_ALIAS = (
    "Untouched Gemma-4-E2B-it scores 0.00 on both alias_chain forms when b's line moves after a's; "
    "never describe as general or order-invariant chaining. Describe the protected edit as keeping "
    "and lifting the original-order circuit by removing the trained line-1 pull."
)
EXPECTED_XSTRUCT_SHA = "4244700dc2c0a7ed56424ded9e292c3bc9649cbc8312350564316ae64e2014f3"
EXPECTED_WT2_FISH_SHA = "15d6303f6eb5744d8099368f89a1b7a5439c3dded75c8002a9833f139b1de024"
EXPECTED_CHAT_FISH_SHA = "1912eb84f48a2641dc2fc6bfafe4c0d320cd56782b50ee7af93a0e253200ec60"

WORDING_LOCK_1231 = (
    "Exact zero-shift holds only for the recorded protection-set states; "
    "unseen prompts get approximate, small-change protection that depends on overlap."
)

TESTC_GROUPS: dict[str, tuple[tuple[int, int], ...]] = {
    "TESTC_KFAC": v0935.CHAT_OWN,
    "CTRL_TESTC_KFAC": v0935.CTRL_CHAT_OWN,
}


def default_out_dir() -> Path:
    return Path.home() / "systemone/saved_livesync_ckpts/gemma4_e2b_it_testc_kfac"


def default_report_path() -> Path:
    return (
        SCRIPT_DIR.parent
        / "v4_reasoning_unlock"
        / "exploratory_gemma4_e2b_it_testc_kfac_report.json"
    )


def default_v4_dir() -> Path:
    return SCRIPT_DIR.parent / "v4_reasoning_unlock"


def check_sym_psd(mat: Any, label: str, rtol: float = 1e-4) -> dict[str, float]:
    """Assert matrix is finite, symmetric, and PSD up to float32 round-off."""
    import torch

    m = mat.detach().to(dtype=torch.float64, device="cpu")
    assert m.ndim == 2 and m.shape[0] == m.shape[1], f"{label}: bad shape {m.shape}"
    assert torch.isfinite(m).all(), f"{label}: non-finite entries!"
    sym_err = float((m - m.t()).abs().max().item())
    m_sym = 0.5 * (m + m.t())
    ev = torch.linalg.eigvalsh(m_sym)
    ev_max = float(ev[-1].item())
    ev_min = float(ev[0].item())
    assert sym_err <= max(1e-6, rtol * max(ev_max, 1.0)), f"{label}: sym_err={sym_err}"
    assert ev_min >= -max(1e-6, rtol * max(ev_max, 1.0)), f"{label}: min_eig={ev_min} max_eig={ev_max}"
    return {
        "shape": int(m.shape[0]),
        "trace": round(float(torch.trace(m_sym).item()), 6),
        "max_eig": round(ev_max, 6),
        "min_eig": float(f"{ev_min:.3e}"),
        "sym_err": float(f"{sym_err:.3e}"),
    }


def train_one_kfac_delta(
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
    lm: Any,
    W_lm: Any,
    softcap: float,
    orig_snap: dict[str, Any],
    delta_path: Path,
    rng_seed: int,
    dev: Any,
    A_flu_cpu: dict[int, Any] | None = None,
    G_flu_cpu: dict[tuple[int, int], Any] | None = None,
) -> dict[str, Any]:
    """Full L0..L34 sparse Q-row AdamW with direct K-FAC Fisher penalty (zero grad hooks)."""
    import torch
    import torch.nn.functional as F

    assert mu >= 0.0 and steps >= 1
    assert len(tr_ids) == len(tr_ans)
    old_s2.restore_q_weights_any_hd(lm, orig_snap)
    torch.manual_seed(rng_seed)
    rng = np.random.default_rng(rng_seed)
    n_tr = len(tr_ids)
    lk_perm = rng.permutation(n_tr)
    lk_ptr = 0

    # Symmetrize & stage tiny float32 K-FAC factors on GPU
    touched_ls = sorted({li for li, _ in heads})
    A_gpu = {li: (0.5 * (A_map_cpu[li] + A_map_cpu[li].t())).to(device=dev, dtype=torch.float32) for li in touched_ls}
    G_gpu = {lh: (0.5 * (G_map_cpu[lh] + G_map_cpu[lh].t())).to(device=dev, dtype=torch.float32) for lh in heads}

    ta = time.time()
    torch.cuda.reset_peak_memory_stats(dev)
    peak_vram_gb = 0.0

    with old_s2.sparse_gemma_patch_any_hd(lm, list(heads), dev) as sp:
        n_trainable = sum(int(p.numel()) for p in sp["params"])
        assert n_trainable == v0935.head_param_count_gemma(heads), (n_trainable, heads)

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

            # Exact gradient accumulation over GRAD_ACCUM micro-batches (eff_bs = 16)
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

            # Add (mu / 2) * sum_h Tr(dW_h^T @ G_all[h] @ dW_h @ A_all[l]) ONCE per step (no grad hooks!)
            fpen = torch.zeros((), dtype=torch.float32, device=dev)
            for lh in heads:
                fpen = fpen + tb_mod.fisher_quad_penalty(sp["dq"][lh], G_gpu[lh], A_gpu[lh[0]])
            fpen_val = float(fpen.item())
            if mu > 0.0:
                (mu * fpen).backward()
            del fpen

            gnorm = float(torch.nn.utils.clip_grad_norm_(sp["params"], gp_mod.GRAD_CLIP).item())
            assert math.isfinite(s_ce) and math.isfinite(fpen_val) and math.isfinite(gnorm), (
                step, s_ce, fpen_val, gnorm
            )
            opt.step()

            if step in (1, 100, 250, 400, steps):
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

        # Final post-step metrics & CPU extraction
        dq_out: dict[str, Any] = {}
        sq_sum = 0.0
        final_fpen_all = 0.0
        final_fpen_flu = None
        with torch.no_grad():
            for (li, hi), p in sorted(sp["dq"].items()):
                dt_g = p.detach().to(dtype=torch.float32)
                final_fpen_all += float(tb_mod.fisher_quad_penalty(dt_g, G_gpu[(li, hi)], A_gpu[li]).item())
                dt = dt_g.cpu().clone()
                sq_sum += float((dt * dt).sum().item())
                dq_out[f"{li}:{hi}"] = dt
            if A_flu_cpu is not None and G_flu_cpu is not None:
                final_fpen_flu = 0.0
                for li, hi in heads:
                    dt_c = dq_out[f"{li}:{hi}"]
                    final_fpen_flu += float(tb_mod.fisher_quad_penalty(dt_c, G_flu_cpu[(li, hi)].float(), A_flu_cpu[li].float()).item())
        delta_l2 = math.sqrt(sq_sum)

    del A_gpu, G_gpu
    peak_vram_gb = max(peak_vram_gb, torch.cuda.max_memory_allocated(dev) / (1024.0 ** 3))
    el = round(time.time() - ta, 2)
    tmeta: dict[str, Any] = {
        "schema_version": EVAL_SCHEMA_VERSION,
        "arm_name": arm_name,
        "group_name": group_name,
        "seed": seed,
        "rng_seed": rng_seed,
        "objective": "ce_hard_plus_true_fisher_kfac",
        "frozen_config_name": FROZEN_NAME,
        "used_answer_key": True,
        "heads": [[li, hi] for li, hi in heads],
        "n_trainable": n_trainable,
        "mu": mu,
        "lambda_kl": FROZEN_LAMBDA_KL,
        "fisher_set": "wt2_chat_guards",
        "custom_grad_hooks": False,
        "steps": steps,
        "n_pool": n_tr,
        "eff_bs": gp_mod.GRAD_ACCUM * gp_mod.LOOKUP_MB,
        "n_item_passes": steps * gp_mod.GRAD_ACCUM * gp_mod.LOOKUP_MB,
        "delta_l2": round(delta_l2, 6),
        "final_fisher_pen_all": float(f"{final_fpen_all:.6e}"),
        "final_fisher_pen_flu": float(f"{final_fpen_flu:.6e}") if final_fpen_flu is not None else None,
        "peak_vram_gb": round(peak_vram_gb, 2),
        "elapsed_train_sec": el,
        "history": hist,
    }
    payload = {
        "dq": dq_out,
        "heads": [[li, hi] for li, hi in heads],
        "q_heads": [[li, hi] for li, hi in heads],
        "meta_json": json.dumps(tmeta),
    }
    old_s2.atomic_torch_save(delta_path, payload)
    old_s2.restore_q_weights_any_hd(lm, orig_snap)
    inv_chk = old_s2.verify_untargeted_rows_exact_any_hd(lm, orig_snap, [])
    assert inv_chk["untargeted_q_o_and_donor_k_exact_match"] is True, inv_chk
    return tmeta


def summarize_group_recs(
    gn: str,
    heads: tuple[tuple[int, int], ...],
    recs: list[dict[str, Any]],
    unt_aggs: dict[str, dict[str, float]],
    unt_wt2_bos: float,
    unt_wt2_raw: float,
) -> dict[str, Any]:
    """Build Step 2-compatible group summary from 3 seed eval records."""
    assert len(recs) == 3
    aggs_by_form: dict[str, Any] = {}
    for fm in ("primary", "q_near", "raw", "free"):
        s_a = [v0935.compute_aggregates(r["forms"][fm]) for r in recs]
        aggs_by_form[fm] = {}
        for k in s_a[0]:
            vals = [round(float(sa[k]), 6) for sa in s_a]
            m = float(np.mean(vals))
            sd = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
            aggs_by_form[fm][k] = {
                "base": round(float(unt_aggs[fm][k]), 6),
                "seeds": vals,
                "mean": round(m, 6),
                "std": round(sd, 6),
                "gain_vs_chat_alone": round(m - float(unt_aggs[fm][k]), 6),
            }

    def _cell_means(fm: str) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for cn in recs[0]["forms"][fm]:
            vs = [round(float(r["forms"][fm][cn]["acc"]), 5) for r in recs]
            out[cn] = {
                "seeds": vs,
                "mean": round(float(np.mean(vs)), 5),
                "std": round(float(np.std(vs, ddof=1)), 5),
            }
        return out

    d_bos = [round(float(r["d_wt2_bos_nll"]), 6) for r in recs]
    d_raw = [round(float(r["d_wt2_raw_nll"]), 6) for r in recs]
    c50_id = [round(float(r["chat_cost_50"]["frac_identical_text"]), 5) for r in recs]
    c50_kl = [float(r["chat_cost_50"]["mean_kl_first32_full_vocab"]) for r in recs]
    c50_t32 = [float(r["chat_cost_50"]["mean_kl_first32_top32"]) for r in recs]
    l2s = [round(float(r["delta_l2"]), 5) for r in recs]
    fps = [float(r["train_meta"]["final_fisher_pen_all"]) for r in recs]

    e2_pool: dict[str, Any] = {}
    for ek in recs[0]["e2_tables"]:
        e2_pool[ek] = {}
        for fm in ("primary", "raw", "q_near"):
            vs = [float(r["e2_tables"][ek][fm]["acc"]) for r in recs]
            e2_pool[ek][fm] = {"seeds": [round(x, 5) for x in vs], "mean": round(float(np.mean(vs)), 5)}

    g1h_pool: dict[str, Any] = {}
    for sn in v0935.G1H_AUDIT_CELLS:
        kr = sum(int(r["g1h_primary"][sn]["vs_chat_alone"]["kept_right"]) for r in recs)
        br = sum(int(r["g1h_primary"][sn]["vs_chat_alone"]["broken"]) for r in recs)
        fx = sum(int(r["g1h_primary"][sn]["vs_chat_alone"]["fixed"]) for r in recs)
        sw = sum(int(r["g1h_primary"][sn]["vs_chat_alone"]["still_wrong"]) for r in recs)
        b_to: Counter[str] = Counter()
        f_fr: Counter[str] = Counter()
        for r in recs:
            b_to.update(r["g1h_primary"][sn]["vs_chat_alone"]["broken_added_error_classes"])
            f_fr.update(r["g1h_primary"][sn]["vs_chat_alone"]["fixed_removed_error_classes"])
        g1h_pool[sn] = {
            "pooled_480": {"kept_right": kr, "broken": br, "fixed": fx, "still_wrong": sw},
            "broken_added_error_classes": dict(b_to),
            "fixed_removed_error_classes": dict(f_fr),
        }

    return {
        "heads": [f"L{l}H{h}" for l, h in heads],
        "n_params": v0935.head_param_count_gemma(heads),
        "mix": "NARROW_c67f00ed_8000",
        "objective": "ce_hard_plus_true_fisher_kfac",
        "frozen_config": {"name": FROZEN_NAME, "mu": FROZEN_MU, "steps": FROZEN_STEPS, "lambda_kl": FROZEN_LAMBDA_KL},
        "used_answer_key": True,
        "delta_l2_seeds": l2s,
        "delta_l2_mean": round(float(np.mean(l2s)), 5),
        "fisher_pen_all_seeds": [float(f"{x:.4e}") for x in fps],
        "fisher_pen_all_mean": float(f"{float(np.mean(fps)):.4e}"),
        "delta_sha256s": {f"s{r['seed']}": r["delta_sha256"] for r in recs},
        "dWT2_with_BOS": {
            "base": round(unt_wt2_bos, 6),
            "seeds": d_bos,
            "mean": round(float(np.mean(d_bos)), 6),
            "std": round(float(np.std(d_bos, ddof=1)), 6),
            "pct_of_base": round(100.0 * float(np.mean(d_bos)) / unt_wt2_bos, 4),
        },
        "dWT2_without_BOS_companion": {
            "base": round(unt_wt2_raw, 6),
            "seeds": d_raw,
            "mean": round(float(np.mean(d_raw)), 6),
            "std": round(float(np.std(d_raw, ddof=1)), 6),
            "pct_of_base": round(100.0 * float(np.mean(d_raw)) / unt_wt2_raw, 4),
        },
        "dev_kl_raw_bos_mean": round(float(np.mean([float(r["dev_kl_raw_bos"]) for r in recs])), 6),
        "dev_kl_template_mean": round(float(np.mean([float(r["dev_kl_template"]) for r in recs])), 6),
        "chat_cost_50_mean": {
            "frac_identical_text_mean": round(float(np.mean(c50_id)), 5),
            "frac_identical_text_seeds": c50_id,
            "mean_kl_first32_full_vocab_mean": round(float(np.mean(c50_kl)), 6),
            "mean_kl_first32_full_vocab_seeds": [round(x, 6) for x in c50_kl],
            "mean_kl_first32_top32_mean": round(float(np.mean(c50_t32)), 6),
        },
        "aggregates_by_form": aggs_by_form,
        "e2_tables_no_bar": e2_pool,
        "g1h_transitions_primary": g1h_pool,
        "cell_means_primary": _cell_means("primary"),
        "cell_means_q_near": _cell_means("q_near"),
    }


def build_testc_report(
    chat_rec: dict[str, Any],
    arm_recs: list[dict[str, Any]],
    ctrl_recs: list[dict[str, Any]],
    step2_rep: dict[str, Any],
    partc_rep: dict[str, Any],
    heldout_breakdowns: dict[str, Any],
    eval_ac_line_delta_alpha: dict[str, Any],
    swap5_results: dict[str, Any],
    fisher_audit: dict[str, Any],
    s101_vs_bundle: dict[str, Any],
    nc_ids_sha: str,
    elapsed_sec: float,
    resid_vram_mb: float,
    script_sha: str,
) -> dict[str, Any]:
    unt_pri = chat_rec["forms"]["primary"]
    unt_wt2_bos = float(chat_rec["wt2_bos_nll"])
    unt_wt2_raw = float(chat_rec["wt2_raw_nll"])
    unt_aggs = {fm: v0935.compute_aggregates(chat_rec["forms"][fm]) for fm in ("primary", "q_near", "raw", "free")}

    gs_arm = summarize_group_recs("TESTC_KFAC", TESTC_GROUPS["TESTC_KFAC"], arm_recs, unt_aggs, unt_wt2_bos, unt_wt2_raw)
    gs_ctrl = summarize_group_recs("CTRL_TESTC_KFAC", TESTC_GROUPS["CTRL_TESTC_KFAC"], ctrl_recs, unt_aggs, unt_wt2_bos, unt_wt2_raw)

    cb_arm = v0935.evaluate_cost_bars(
        unt_pri, [r["forms"]["primary"] for r in arm_recs], [float(r["d_wt2_bos_nll"]) for r in arm_recs], unt_wt2_bos
    )
    cb_ctrl = v0935.evaluate_cost_bars(
        unt_pri, [r["forms"]["primary"] for r in ctrl_recs], [float(r["d_wt2_bos_nll"]) for r in ctrl_recs], unt_wt2_bos
    )

    w8 = v0935.classify_target_and_verdict(
        unt_aggs["primary"]["WEAK_8"],
        [v0935.compute_aggregates(r["forms"]["primary"])["WEAK_8"] for r in arm_recs],
        [v0935.compute_aggregates(r["forms"]["primary"])["WEAK_8"] for r in ctrl_recs],
        cb_arm["all_cost_bars_pass"],
        cb_arm["distinct_missed_labels"],
    )
    w6 = v0935.classify_target_and_verdict(
        unt_aggs["primary"]["WEAK_6"],
        [v0935.compute_aggregates(r["forms"]["primary"])["WEAK_6"] for r in arm_recs],
        [v0935.compute_aggregates(r["forms"]["primary"])["WEAK_6"] for r in ctrl_recs],
        cb_arm["all_cost_bars_pass"],
        cb_arm["distinct_missed_labels"],
    )

    # Locked Step 2 NARROW drops (93b4b8b) & half-bars (12:31 PT Sec 5 + 13:51 PT Sec 1)
    nar_so = step2_rep["arm_readings"]["NARROW"]["cost_bars"]["stay_out_8"]
    nar_max_drop = float(nar_so["max_observed_drop_mean"])
    nar_acA_drop = float(nar_so["per_cell"]["c2:alias_chain:A"]["drop_mean"])
    nar_acB_drop = float(nar_so["per_cell"]["c2:alias_chain:B"]["drop_mean"])
    nar_fabA_drop = float(unt_pri["c2:func_arg_binding:A"]["acc"]) - float(step2_rep["group_summaries"]["NARROW"]["cell_means_primary"]["c2:func_arg_binding:A"]["mean"])
    nar_fabB_drop = float(unt_pri["c2:func_arg_binding:B"]["acc"]) - float(step2_rep["group_summaries"]["NARROW"]["cell_means_primary"]["c2:func_arg_binding:B"]["mean"])

    def _drop_stats(gs: dict[str, Any], cn: str) -> dict[str, Any]:
        u = float(unt_pri[cn]["acc"])
        sd_drops = [round(u - float(x), 5) for x in gs["cell_means_primary"][cn]["seeds"]]
        return {"untouched": round(u, 5), "seeds": gs["cell_means_primary"][cn]["seeds"], "mean": gs["cell_means_primary"][cn]["mean"], "drop_seeds": sd_drops, "drop_mean": round(u - float(gs["cell_means_primary"][cn]["mean"]), 5)}

    tc_acA = _drop_stats(gs_arm, "c2:alias_chain:A")
    tc_acB = _drop_stats(gs_arm, "c2:alias_chain:B")
    tc_fabA = _drop_stats(gs_arm, "c2:func_arg_binding:A")
    tc_fabB = _drop_stats(gs_arm, "c2:func_arg_binding:B")
    tc_max_stay = float(cb_arm["stay_out_8"]["max_observed_drop_mean"])
    ct_acA = _drop_stats(gs_ctrl, "c2:alias_chain:A")
    ct_acB = _drop_stats(gs_ctrl, "c2:alias_chain:B")
    ct_fabA = _drop_stats(gs_ctrl, "c2:func_arg_binding:A")
    ct_fabB = _drop_stats(gs_ctrl, "c2:func_arg_binding:B")
    ct_max_stay = float(cb_ctrl["stay_out_8"]["max_observed_drop_mean"])

    heldout_bars = {
        "committed_narrow_max_stayout_drop": round(nar_max_drop, 5),
        "half_bar_max_stayout": round(0.5 * nar_max_drop, 6),
        "testc_max_stayout_drop": round(tc_max_stay, 5),
        "testc_max_stayout_below_half": tc_max_stay < 0.5 * nar_max_drop - 1e-12,
        "ctrl_testc_max_stayout_drop": round(ct_max_stay, 5),
        "ctrl_testc_max_stayout_below_half": ct_max_stay < 0.5 * nar_max_drop - 1e-12,
        "c2:alias_chain:A": {**tc_acA, "narrow_drop": round(nar_acA_drop, 5), "half_bar": round(0.5 * nar_acA_drop, 6), "below_half": tc_acA["drop_mean"] < 0.5 * nar_acA_drop - 1e-12, "ctrl_drop_mean": ct_acA["drop_mean"]},
        "c2:alias_chain:B": {**tc_acB, "narrow_drop": round(nar_acB_drop, 5), "half_bar": round(0.5 * nar_acB_drop, 6), "below_half": tc_acB["drop_mean"] < 0.5 * nar_acB_drop - 1e-12, "ctrl_drop_mean": ct_acB["drop_mean"]},
        "c2:func_arg_binding:A": {**tc_fabA, "narrow_drop": round(nar_fabA_drop, 5), "half_bar": round(0.5 * nar_fabA_drop, 6), "below_half": tc_fabA["drop_mean"] < 0.5 * nar_fabA_drop - 1e-12, "ctrl_drop_mean": ct_fabA["drop_mean"]},
        "c2:func_arg_binding:B": {**tc_fabB, "narrow_drop": round(nar_fabB_drop, 5), "half_bar": round(0.5 * nar_fabB_drop, 6), "below_half": tc_fabB["drop_mean"] < 0.5 * nar_fabB_drop - 1e-12, "ctrl_drop_mean": ct_fabB["drop_mean"]},
        "dWT2_bos_le_001": gs_arm["dWT2_with_BOS"]["mean"] <= 0.01 + 1e-12,
        "weak_6_ge_085": gs_arm["aggregates_by_form"]["primary"]["WEAK_6"]["mean"] >= 0.85 - 1e-12,
        "scope_V1_py_nocmt_ge_080": gs_arm["cell_means_primary"]["scope_V1:py_nocmt"]["mean"] >= 0.80 - 1e-12,
        "all_step2_cost_bars_pass": bool(cb_arm["all_cost_bars_pass"]),
        "testc_verdict_1231_sec5_pass": bool(
            tc_max_stay < 0.5 * nar_max_drop - 1e-12
            and gs_arm["dWT2_with_BOS"]["mean"] <= 0.01 + 1e-12
            and gs_arm["aggregates_by_form"]["primary"]["WEAK_6"]["mean"] >= 0.85 - 1e-12
            and gs_arm["cell_means_primary"]["scope_V1:py_nocmt"]["mean"] >= 0.80 - 1e-12
        ),
        "phase_g3_g3b_eligible": bool(
            tc_max_stay < 0.5 * nar_max_drop - 1e-12
            and gs_arm["dWT2_with_BOS"]["mean"] <= 0.01 + 1e-12
        ),
    }

    # Two-sided paired-seed TESTC_KFAC minus CTRL_TESTC_KFAC table
    key_cells = [
        "scope_V1:py_nocmt", "scope_V2:py_nocmt", "scope_V2:py_cmt", "scope_V2:prose",
        "s3a:kv_log_not_recent", "s3a:kv_log_recent",
        "c2:alias_chain:A", "c2:alias_chain:B",
        "c2:func_arg_binding:A", "c2:func_arg_binding:B",
        "c2:list_indexing:A", "c2:list_indexing:B",
        "c2:pronoun_reference:B", "c2:var_shadowing:B",
    ]
    two_sided: dict[str, Any] = {}
    for cn in key_cells:
        a_s = gs_arm["cell_means_primary"][cn]["seeds"]
        c_s = gs_ctrl["cell_means_primary"][cn]["seeds"]
        ds = [round(a - c, 5) for a, c in zip(a_s, c_s)]
        two_sided[cn] = {
            "arm_mean": gs_arm["cell_means_primary"][cn]["mean"],
            "ctrl_mean": gs_ctrl["cell_means_primary"][cn]["mean"],
            "diff_arm_minus_ctrl": round(float(np.mean(ds)), 5),
            "per_seed_diff": ds,
        }
    for ak in ("WEAK_8", "WEAK_6"):
        a_s = gs_arm["aggregates_by_form"]["primary"][ak]["seeds"]
        c_s = gs_ctrl["aggregates_by_form"]["primary"][ak]["seeds"]
        ds = [round(a - c, 6) for a, c in zip(a_s, c_s)]
        two_sided[ak] = {
            "arm_mean": gs_arm["aggregates_by_form"]["primary"][ak]["mean"],
            "ctrl_mean": gs_ctrl["aggregates_by_form"]["primary"][ak]["mean"],
            "diff_arm_minus_ctrl": round(float(np.mean(ds)), 6),
            "per_seed_diff": ds,
        }
    two_sided["dWT2_with_BOS"] = {
        "arm_mean": gs_arm["dWT2_with_BOS"]["mean"],
        "ctrl_mean": gs_ctrl["dWT2_with_BOS"]["mean"],
        "diff_arm_minus_ctrl": round(gs_arm["dWT2_with_BOS"]["mean"] - gs_ctrl["dWT2_with_BOS"]["mean"], 6),
        "note": "negative favors arm",
    }
    two_sided["dWT2_without_BOS"] = {
        "arm_mean": gs_arm["dWT2_without_BOS_companion"]["mean"],
        "ctrl_mean": gs_ctrl["dWT2_without_BOS_companion"]["mean"],
        "diff_arm_minus_ctrl": round(gs_arm["dWT2_without_BOS_companion"]["mean"] - gs_ctrl["dWT2_without_BOS_companion"]["mean"], 6),
        "note": "negative favors arm",
    }
    two_sided["chat50_ident"] = {
        "arm_mean": gs_arm["chat_cost_50_mean"]["frac_identical_text_mean"],
        "ctrl_mean": gs_ctrl["chat_cost_50_mean"]["frac_identical_text_mean"],
        "diff_arm_minus_ctrl": round(gs_arm["chat_cost_50_mean"]["frac_identical_text_mean"] - gs_ctrl["chat_cost_50_mean"]["frac_identical_text_mean"], 5),
    }
    two_sided["chat50_kl_full"] = {
        "arm_mean": gs_arm["chat_cost_50_mean"]["mean_kl_first32_full_vocab_mean"],
        "ctrl_mean": gs_ctrl["chat_cost_50_mean"]["mean_kl_first32_full_vocab_mean"],
        "diff_arm_minus_ctrl": round(gs_arm["chat_cost_50_mean"]["mean_kl_first32_full_vocab_mean"] - gs_ctrl["chat_cost_50_mean"]["mean_kl_first32_full_vocab_mean"], 6),
        "note": "negative favors arm",
    }

    # Head-to-head table vs all prior Step 2 + Part C arms (primary form)
    def _h2h_row(label: str, gs: dict[str, Any], cb: dict[str, Any], v_w8: str, v_w6: str) -> dict[str, Any]:
        return {
            "arm": label,
            "WEAK_8": gs["aggregates_by_form"]["primary"]["WEAK_8"]["mean"],
            "WEAK_6": gs["aggregates_by_form"]["primary"]["WEAK_6"]["mean"],
            "verdict_W8": v_w8,
            "verdict_W6": v_w6,
            "scope_V1_py_nocmt": gs["cell_means_primary"]["scope_V1:py_nocmt"]["mean"],
            "scope_V2_py_nocmt": gs["cell_means_primary"]["scope_V2:py_nocmt"]["mean"],
            "kv_log_nr": gs["cell_means_primary"]["s3a:kv_log_not_recent"]["mean"],
            "alias_chain_A": gs["cell_means_primary"]["c2:alias_chain:A"]["mean"],
            "alias_chain_A_drop": round(float(unt_pri["c2:alias_chain:A"]["acc"]) - float(gs["cell_means_primary"]["c2:alias_chain:A"]["mean"]), 5),
            "alias_chain_B": gs["cell_means_primary"]["c2:alias_chain:B"]["mean"],
            "alias_chain_B_drop": round(float(unt_pri["c2:alias_chain:B"]["acc"]) - float(gs["cell_means_primary"]["c2:alias_chain:B"]["mean"]), 5),
            "func_arg_binding_A": gs["cell_means_primary"]["c2:func_arg_binding:A"]["mean"],
            "func_arg_binding_B": gs["cell_means_primary"]["c2:func_arg_binding:B"]["mean"],
            "dWT2_with_BOS": gs["dWT2_with_BOS"]["mean"],
            "dWT2_without_BOS": gs["dWT2_without_BOS_companion"]["mean"],
            "chat50_ident": gs["chat_cost_50_mean"]["frac_identical_text_mean"],
            "chat50_kl_full": gs["chat_cost_50_mean"]["mean_kl_first32_full_vocab_mean"],
            "delta_l2_mean": gs["delta_l2_mean"],
            "n_missed_cost_bars": int(cb["n_missed_cost_bars"]),
            "missed_cost_bars": list(cb["distinct_missed_labels"]),
        }

    h2h = []
    for an in ("NARROW", "BASE_HEADS", "BROAD", "CONSOLIDATE"):
        ar = step2_rep["arm_readings"][an]
        h2h.append(_h2h_row(an, step2_rep["group_summaries"][an], ar["cost_bars"], ar["weak_8"]["label"], ar["weak_6"]["label"]))
    h2h.append(_h2h_row(
        "LOOP_DISTILL",
        partc_rep["group_summaries"]["LOOP_DISTILL"],
        partc_rep["cost_bars"],
        partc_rep["verdict_weak_8"]["label"],
        partc_rep["verdict_weak_6"]["label"],
    ))
    h2h.append(_h2h_row("TESTC_KFAC", gs_arm, cb_arm, w8["label"], w6["label"]))
    h2h.append(_h2h_row("CTRL_TESTC_KFAC", gs_ctrl, cb_ctrl, "CTRL_REF", "CTRL_REF"))

    # Per-seed reference table: untouched + committed NARROW + TESTC_KFAC + CTRL_TESTC_KFAC (16:13 PT Sec 2)
    nar_gs = step2_rep["group_summaries"]["NARROW"]
    per_seed_cells = (
        ["scope_V1:py_nocmt", "scope_V2:py_nocmt", "scope_V2:py_cmt", "scope_V2:prose",
         "s3a:kv_log_not_recent", "s3a:kv_log_recent"]
        + list(v0935.STAY_OUT_8_FORMS)
        + list(v0935.GUARD_8_FORMS)
        + ["c2:func_arg_binding:A", "c2:func_arg_binding:B"]
    )
    per_seed_cells = list(dict.fromkeys(per_seed_cells))
    def _seed_block(label: str, gs: dict[str, Any]) -> dict[str, Any]:
        return {
            "label": label,
            "WEAK_8_by_form": {fm: gs["aggregates_by_form"][fm]["WEAK_8"]["seeds"] for fm in ("primary", "q_near", "raw", "free")},
            "WEAK_6_by_form": {fm: gs["aggregates_by_form"][fm]["WEAK_6"]["seeds"] for fm in ("primary", "q_near", "raw", "free")},
            "dWT2_with_BOS_seeds": gs["dWT2_with_BOS"]["seeds"],
            "dWT2_without_BOS_seeds": gs["dWT2_without_BOS_companion"]["seeds"],
            "chat50_ident_seeds": gs["chat_cost_50_mean"]["frac_identical_text_seeds"],
            "chat50_kl_full_seeds": gs["chat_cost_50_mean"]["mean_kl_first32_full_vocab_seeds"],
            "cells_primary_seeds": {cn: gs["cell_means_primary"][cn]["seeds"] for cn in per_seed_cells},
        }
    price_of_protection = {
        "untouched": {
            "WEAK_8_by_form": {fm: round(float(unt_aggs[fm]["WEAK_8"]), 6) for fm in ("primary", "q_near", "raw", "free")},
            "WEAK_6_by_form": {fm: round(float(unt_aggs[fm]["WEAK_6"]), 6) for fm in ("primary", "q_near", "raw", "free")},
            "wt2_with_BOS_nll": round(unt_wt2_bos, 6),
            "wt2_without_BOS_nll": round(unt_wt2_raw, 6),
            "cells_primary": {cn: round(float(unt_pri[cn]["acc"]), 5) for cn in per_seed_cells},
        },
        "NARROW_unprotected_committed_93b4b8b": _seed_block("NARROW", nar_gs),
        "TESTC_KFAC_protected": _seed_block("TESTC_KFAC", gs_arm),
        "CTRL_TESTC_KFAC_protected": _seed_block("CTRL_TESTC_KFAC", gs_ctrl),
    }

    # Exact 16:07 / 16:13 PT blind referee predictions scorecard (logged BEFORE running!)
    acA_n_ok = sum(1 for d in tc_acA["drop_seeds"] if d < 0.5 * nar_acA_drop - 1e-12)
    acB_n_ok = sum(1 for d in tc_acB["drop_seeds"] if d < 0.5 * nar_acB_drop - 1e-12)
    w6_m = float(gs_arm["aggregates_by_form"]["primary"]["WEAK_6"]["mean"])
    sv1_m = float(gs_arm["cell_means_primary"]["scope_V1:py_nocmt"]["mean"])
    dwt_m = float(gs_arm["dWT2_with_BOS"]["mean"])
    c50_m = float(gs_arm["chat_cost_50_mean"]["frac_identical_text_mean"])
    # Check |slot_1 delta_alpha| < 0.03 across all 3 seeds x 5 orders (Form A, Form B, both)
    def _max_abs_slot1(gn_k: str, forms_k: tuple[str, ...]) -> float | None:
        da_map = swap5_results.get("eager_delta_alpha_all_seeds", {}).get(gn_k)
        if not da_map:
            return None
        vals = []
        for sk in ("s101", "s102", "s103"):
            for fm in forms_k:
                for vn, _, _ in sw_mod.VARIANTS:
                    vals.append(abs(float(da_map[sk][fm][vn]["delta_alpha_signed"]["by_slot"]["slot_1"])))
        return round(max(vals), 5) if vals else None
    max_s1_arm_A = _max_abs_slot1("TESTC_KFAC", ("A",))
    max_s1_arm_B = _max_abs_slot1("TESTC_KFAC", ("B",))
    max_s1_arm_AB = _max_abs_slot1("TESTC_KFAC", ("A", "B"))
    max_s1_ctrl_AB = _max_abs_slot1("CTRL_TESTC_KFAC", ("A", "B"))
    ref_scorecard_1613 = {
        "p1_acA_below_half_3of3": {"n_seeds_below_half": acA_n_ok, "drop_seeds": tc_acA["drop_seeds"], "half_bar": round(0.5 * nar_acA_drop, 5), "matched": acA_n_ok == 3},
        "p1_acB_below_half_ge_2of3": {"n_seeds_below_half": acB_n_ok, "drop_seeds": tc_acB["drop_seeds"], "half_bar": round(0.5 * nar_acB_drop, 5), "matched": acB_n_ok >= 2},
        "p2_weak6_in_087_093": {"mean": w6_m, "matched": 0.87 <= w6_m <= 0.93},
        "p2_scope_V1_py_nocmt_ge_080": {"mean": sv1_m, "matched": sv1_m >= 0.80 - 1e-12},
        "p3_dWT2_bos_le_0005": {"mean": dwt_m, "matched": dwt_m <= 0.005 + 1e-12},
        "p3_chat50_ident_ge_085": {"mean": c50_m, "matched": c50_m >= 0.85 - 1e-12},
        "p4_ctrl_acA_drop_lt_0228": {"ctrl_drop_mean": ct_acA["drop_mean"], "ctrl_drop_seeds": ct_acA["drop_seeds"], "matched": ct_acA["drop_mean"] < 0.5 * nar_acA_drop - 1e-12},
        "p4_accuracy_not_specific": {"label_W8": w8["label"], "label_W6": w6["label"], "matched_W8": w8["label"] == "NOT_SPECIFIC", "matched_W6": w6["label"] == "NOT_SPECIFIC"},
        "p5_line1_delta_alpha_abs_lt_003_all_seeds_5orders": {
            "arm_max_abs_A": max_s1_arm_A,
            "arm_max_abs_B": max_s1_arm_B,
            "arm_max_abs_AB": max_s1_arm_AB,
            "ctrl_max_abs_AB": max_s1_ctrl_AB,
            "matched_arm_A": (max_s1_arm_A is not None and max_s1_arm_A < 0.03),
            "matched_arm_AB": (max_s1_arm_AB is not None and max_s1_arm_AB < 0.03),
        },
    }

    return {
        "status": "OK",
        "experiment": "GEMMA4_E2B_IT_TEST_C_TRUE_FISHER_KFAC_3SEED",
        "authority_ref": "AUTHOR'S NOTE 12:31 PT Sec 5 + 15:34 PT Sec 2(b) + 16:07/16:13 PT Sec 2",
        "model_chat": f"google/gemma-4-E2B-it@{REV_E2B_IT}",
        "upstream_hashes": {
            "step2_report_sha256": EXPECTED_STEP2_SHA,
            "partc_report_sha256": EXPECTED_PARTC_SHA,
            "testb_stage1_blind_report_sha256": EXPECTED_TESTB_S1_SHA,
            "testb_stage2_heldout_report_sha256": EXPECTED_TESTB_S2_SHA,
            "frozen_testb_bundle_sha256": EXPECTED_TESTB_BUNDLE_SHA,
            "line_order_swap_7332827_report_sha256": EXPECTED_SWAP_SHA,
            "narrow_c67f00ed_8000_ids_sha256": nc_ids_sha,
        },
        "frozen_config": {
            "name": FROZEN_NAME,
            "mu": FROZEN_MU,
            "steps": FROZEN_STEPS,
            "lambda_kl": FROZEN_LAMBDA_KL,
            "lr": gp_mod.LR,
            "warmup": gp_mod.WARMUP,
            "weight_decay": gp_mod.WEIGHT_DECAY,
            "grad_clip": gp_mod.GRAD_CLIP,
            "eff_bs": gp_mod.GRAD_ACCUM * gp_mod.LOOKUP_MB,
            "train_rng_seeds": [v0935.SEED_TRAIN_BASE_NC + s for s in v0935.SEEDS_3],
            "custom_grad_hooks": False,
            "loss_formula": "full_vocab_CE(softcap=30.0, fp32) + (mu / 2) * sum_h Tr(dW_h^T @ G_all[h] @ dW_h @ A_all[l])",
            "note_lambda_kl_zero": "Matches Test B B2 kfac_pen_mu2000_s500 verbatim; fluency curvature is carried by G_all/A_all.",
        },
        "fisher_audit": fisher_audit,
        "s101_vs_testb_frozen_bundle": s101_vs_bundle,
        "verdict_weak_8": w8,
        "verdict_weak_6": w6,
        "heldout_bars_1231_sec5": heldout_bars,
        "cost_bars_arm": cb_arm,
        "cost_bars_ctrl_reference": cb_ctrl,
        "two_sided_arm_minus_ctrl_primary": two_sided,
        "heldout_error_breakdowns_primary": heldout_breakdowns,
        "eval_alias_chain_line_delta_alpha_eager": eval_ac_line_delta_alpha,
        "line_order_swap_5variants_7332827": swap5_results,
        "per_seed_price_of_protection_table": price_of_protection,
        "referee_predictions_scorecard_1613pt": ref_scorecard_1613,
        "head_to_head_vs_step2_and_partc_primary": h2h,
        "group_summaries": {"TESTC_KFAC": gs_arm, "CTRL_TESTC_KFAC": gs_ctrl},
        "wording_lock_1231": WORDING_LOCK_1231,
        "wording_lock_1613_alias_chain": WORDING_LOCK_1613_ALIAS,
        "no_retuning_lock_1607pt": "kfac_pen_mu2000_s500 frozen verbatim from blind commit 6acbea6; zero retuning.",
        "fp32_readout_note": "sdpa bf16 weights + exact fp32 final-logit readout with softcap=30.0.",
        "open_book_disclaimer": "OPEN-BOOK SCORES ONLY: exploratory Gemma-4-E2B-it run, stays out of paper/. Never report as coding results.",
        "zero_text_stored": True,
        "script_sha256": script_sha,
        "post_unload_vram_mb": resid_vram_mb,
        "elapsed_sec": round(elapsed_sec, 2),
    }


def mode_self_test() -> None:
    import torch
    import torch.nn.functional as F

    t0 = time.time()
    print("[self_test] 1. Checking exact K-FAC autograd vs analytic grad & GA equivalence...")
    torch.manual_seed(20262605)
    H, D, GA, MB, mu = 8, 12, 2, 4, 2000.0
    rg = torch.randn(H, H)
    ra = torch.randn(D, D)
    G = (rg @ rg.t()) / H
    A = (ra @ ra.t()) / D
    X = torch.randn(GA * MB, D)
    Y = torch.randint(0, H, (GA * MB,))

    # Single-batch reference
    dW1 = torch.randn(H, D, requires_grad=True)
    loss1 = F.cross_entropy(X @ dW1.t(), Y) + mu * tb_mod.fisher_quad_penalty(dW1, G, A)
    loss1.backward()
    g_ref = dW1.grad.detach().clone()

    # Gradient-accumulated CE + once-per-step (mu * fpen).backward()
    dW2 = dW1.detach().clone().requires_grad_(True)
    for k in range(GA):
        xb = X[k * MB : (k + 1) * MB]
        yb = Y[k * MB : (k + 1) * MB]
        (F.cross_entropy(xb @ dW2.t(), yb) / float(GA)).backward()
    (mu * tb_mod.fisher_quad_penalty(dW2, G, A)).backward()
    g_ga = dW2.grad.detach().clone()
    err_ga = float((g_ref - g_ga).abs().max().item())
    assert err_ga < 1e-4, f"GA grad mismatch: {err_ga}"

    # Analytic Fisher gradient check: d/dW [0.5 * Tr(W^T G W A)] = G W A (for sym G, A)
    dW3 = dW1.detach().clone().requires_grad_(True)
    (mu * tb_mod.fisher_quad_penalty(dW3, G, A)).backward()
    g_ana = mu * (G @ dW1.detach() @ A)
    rel_err = float((dW3.grad - g_ana).norm().item() / g_ana.norm().item())
    assert rel_err < 1e-6, f"Analytic Fisher grad mismatch: {rel_err}"

    print("[self_test] 2. Checking SHA-locked frozen_testb_bundle.pt symmetry & PSD...")
    bp = tb_mod.default_out_dir() / "frozen_testb_bundle.pt"
    assert bp.exists(), bp
    assert old_s2.sha256_file(bp) == EXPECTED_TESTB_BUNDLE_SHA
    b = torch.load(bp, map_location="cpu", weights_only=True)
    assert b["frozen_name"] == FROZEN_NAME
    for li in (27, 29):
        check_sym_psd(b["A_all"][str(li)], f"A_all[{li}]")
    for li, hi in v0935.CHAT_OWN:
        check_sym_psd(b["G_all"][f"{li}:{hi}"], f"G_all[{li}:{hi}]")
    del b

    print("[self_test] 3. Checking end-to-end build_testc_report + atomic IO...")
    v4 = default_v4_dir()
    s2_p = v4 / "exploratory_gemma4_e2b_it_g2_step2_v0935_report.json"
    pc_p = v4 / "exploratory_gemma4_e2b_it_g2_step2_partc_loop_distill_report.json"
    assert old_s2.sha256_file(s2_p) == EXPECTED_STEP2_SHA
    assert old_s2.sha256_file(pc_p) == EXPECTED_PARTC_SHA
    assert old_s2.sha256_file(v4 / "exploratory_gemma4_e2b_it_testb_frozen_blind_report.json") == EXPECTED_TESTB_S1_SHA
    assert old_s2.sha256_file(v4 / "exploratory_gemma4_e2b_it_testb_heldout_read_report.json") == EXPECTED_TESTB_S2_SHA
    s2_rep = json.loads(s2_p.read_text(encoding="utf-8"))
    pc_rep = json.loads(pc_p.read_text(encoding="utf-8"))
    chat_rec = json.loads((v0935.default_out_dir() / "eval_chat_alone.json").read_text(encoding="utf-8"))

    mock_g1h = {
        sn: {
            "summary": chat_rec["g1h_primary"][sn]["summary"],
            "vs_chat_alone": {
                "kept_right": 100, "broken": 0, "fixed": 0, "still_wrong": 60,
                "broken_added_error_classes": {}, "fixed_removed_error_classes": {},
            },
        }
        for sn in v0935.G1H_AUDIT_CELLS
    }
    mk = []
    for s in v0935.SEEDS_3:
        r = dict(chat_rec)
        r["seed"] = s
        r["delta_l2"] = 5.0
        r["delta_sha256"] = "a" * 64
        r["d_wt2_bos_nll"] = 0.0
        r["d_wt2_raw_nll"] = 0.0
        r["dev_kl_raw_bos"] = 0.0
        r["dev_kl_template"] = 0.0
        r["train_meta"] = {"final_fisher_pen_all": 2.5e-5}
        r["g1h_primary"] = mock_g1h
        mk.append(r)

    assert old_s2.sha256_file(v4 / "exploratory_gemma4_e2b_it_alias_line_swap_report.json") == EXPECTED_SWAP_SHA
    rep = build_testc_report(
        chat_rec, mk, mk, s2_rep, pc_rep, {}, {}, {}, {"ok": True}, {"ok": True}, "b" * 64, 1.0, 8.0, "c" * 64
    )
    assert "p5_line1_delta_alpha_abs_lt_003_all_seeds_5orders" in rep["referee_predictions_scorecard_1613pt"]
    assert "NARROW_unprotected_committed_93b4b8b" in rep["per_seed_price_of_protection_table"]
    assert len(rep["head_to_head_vs_step2_and_partc_primary"]) == 7
    assert abs(rep["heldout_bars_1231_sec5"]["committed_narrow_max_stayout_drop"] - 0.45625) < 1e-6
    assert abs(rep["heldout_bars_1231_sec5"]["c2:func_arg_binding:A"]["narrow_drop"] - 0.10000) < 1e-6
    assert abs(rep["heldout_bars_1231_sec5"]["c2:func_arg_binding:B"]["narrow_drop"] - 0.45000) < 1e-6
    with tempfile.TemporaryDirectory() as td:
        jp = Path(td) / "rep.json"
        tp = Path(td) / "d.pt"
        old_s2.atomic_write_json(jp, rep)
        old_s2.atomic_torch_save(tp, {"dq": {"29:1": torch.zeros(2, 2)}, "meta_json": "{}"})
        assert json.loads(jp.read_text())["status"] == "OK"
        assert torch.load(tp, map_location="cpu", weights_only=True)["dq"]["29:1"].shape == (2, 2)

    print(f"[self_test] ALL CHECKS PASSED in {time.time() - t0:.2f}s (err_ga={err_ga:.2e}, rel_ana={rel_err:.2e})")


def mode_run(args: argparse.Namespace) -> None:
    t0 = time.time()
    import torch
    from transformers import AutoTokenizer

    assert torch.cuda.is_available(), "CUDA required"
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    v4 = default_v4_dir()

    s2_p = v4 / "exploratory_gemma4_e2b_it_g2_step2_v0935_report.json"
    pc_p = v4 / "exploratory_gemma4_e2b_it_g2_step2_partc_loop_distill_report.json"
    tb_s1_p = v4 / "exploratory_gemma4_e2b_it_testb_frozen_blind_report.json"
    tb_s2_p = v4 / "exploratory_gemma4_e2b_it_testb_heldout_read_report.json"
    bundle_p = tb_mod.default_out_dir() / "frozen_testb_bundle.pt"

    assert old_s2.sha256_file(s2_p) == EXPECTED_STEP2_SHA
    assert old_s2.sha256_file(pc_p) == EXPECTED_PARTC_SHA
    assert old_s2.sha256_file(tb_s1_p) == EXPECTED_TESTB_S1_SHA
    assert old_s2.sha256_file(tb_s2_p) == EXPECTED_TESTB_S2_SHA
    assert old_s2.sha256_file(bundle_p) == EXPECTED_TESTB_BUNDLE_SHA

    s2_rep = json.loads(s2_p.read_text(encoding="utf-8"))
    pc_rep = json.loads(pc_p.read_text(encoding="utf-8"))

    # Load frozen CHAT_OWN K-FAC matrices verbatim from SHA-locked Test B bundle
    bundle = torch.load(bundle_p, map_location="cpu", weights_only=True)
    assert bundle["frozen_name"] == FROZEN_NAME
    arm_A = {int(k): v.float().clone() for k, v in bundle["A_all"].items()}
    arm_G = {tuple(map(int, k.split(":"))): v.float().clone() for k, v in bundle["G_all"].items()}
    arm_A_flu = {int(k): v.float().clone() for k, v in bundle["A_flu"].items()}
    arm_G_flu = {tuple(map(int, k.split(":"))): v.float().clone() for k, v in bundle["G_flu"].items()}
    bundle_frozen_dq = {tuple(map(int, k.split(":"))): v.float().clone() for k, v in bundle["frozen_dq"].items()}
    del bundle

    fisher_audit: dict[str, Any] = {
        "arm_source": "frozen_testb_bundle.pt (verbatim, SHA cb1a08bd...)",
        "arm_A_psd": {f"L{li}": check_sym_psd(arm_A[li], f"arm_A[{li}]") for li in sorted(arm_A)},
        "arm_G_psd": {f"L{li}H{hi}": check_sym_psd(arm_G[(li, hi)], f"arm_G[{li}:{hi}]") for li, hi in sorted(arm_G)},
    }

    snap_it = Path.home() / ".cache/huggingface/hub/models--google--gemma-4-E2B-it/snapshots" / REV_E2B_IT
    assert snap_it.exists(), snap_it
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

    chat50_p = v0935.default_chat50_path()
    assert old_s2.sha256_file(chat50_p) == v0935.EXPECTED_CHAT50_SHA
    chat50_reqs = list(json.loads(chat50_p.read_text(encoding="utf-8"))["requests"])
    chat50_ids = [
        gtok.encode(
            gtok.apply_chat_template(
                [{"role": "user", "content": r}], tokenize=False, add_generation_prompt=True, enable_thinking=False
            ),
            add_special_tokens=False,
        )
        for r in chat50_reqs
    ]
    assert all(s[0] == BOS_ID and s[1] != BOS_ID for s in chat50_ids)

    # Exact Test B non-test Fisher pools (needed if ctrl_kfac_all.pt not yet cached)
    ctrl_kfac_p = out_dir / "ctrl_kfac_all.pt"
    wt_fish, _, cf_prompts, _, pool_hashes = tb_mod.build_disjoint_wt2_and_chat_prompts(qtok, gtok, chat50_reqs)
    assert pool_hashes["wt2_fisher_sha256"] == EXPECTED_WT2_FISH_SHA, pool_hashes
    assert pool_hashes["chat_fisher_prompts_sha256"] == EXPECTED_CHAT_FISH_SHA, pool_hashes
    excl = set(raw_prompts) | {str(x["prompt"]) for x in mix["broad_items"]}
    xs_ids, xs_tags, _xs_cnt = tb_mod.build_fresh_xstruct_nontest(gtok, excl)
    assert all("alias_chain" not in t and "func_arg_binding" not in t for t in xs_tags)
    xs_sha = v0935.sha256_id_lists(xs_ids)
    assert xs_sha == EXPECTED_XSTRUCT_SHA, xs_sha

    dd = gp_mod.default_data_dir()
    _, kl_dv_raw, kl_dv_tpl, _ = old_s2.build_mixed_kl_pool(
        dd / "live_sync_frames_pack.npz",
        qtok, gtok,
        gp_mod.KL_POOL_TRAIN_N, gp_mod.KL_DEV_N, gp_mod.KL_MAX_LEN,
        gp_mod.SEED_KL_SAMPLE, v0935.SEED_KL_SPLIT, chat50_reqs,
    )
    del qtok

    wt2_lines = json.loads((dd / "wikitext2_raw_test.json").read_text(encoding="utf-8"))
    wt2_all = gtok.encode("\n\n".join(x for x in wt2_lines if str(x).strip()), add_special_tokens=False)
    wt2_raw = [
        wt2_all[i : i + gp_mod.WT2_SEQ_LEN]
        for i in range(0, min(len(wt2_all) - gp_mod.WT2_SEQ_LEN, gp_mod.WT2_MAX_CHUNKS * gp_mod.WT2_SEQ_LEN), gp_mod.WT2_SEQ_LEN)
    ]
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
                tg = (
                    g1_mod.score_free_digit(replies[i], rr["ans_str"], rr["comp_str"], rr["mid_str"])
                    if is_d
                    else g1_mod.score_free_word(replies[i], rr["ans_str"], rr["comp_str"], rr["classes_str"])
                )
                if tg == "ans":
                    ca += 1
                elif tg == "comp":
                    cc += 1
                elif tg == "mid":
                    cm += 1
                elif tg in ("no_number", "no_match"):
                    cn_ += 1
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
    model, lm, _layers, _norm, lm_head, softcap = gc_mod.load_base_model(snap_it, "gemma4")
    for p in model.parameters():
        p.requires_grad_(False)
    model.eval()
    gp_mod.set_gemma_attn_impl(model, "sdpa")
    dev = lm_head.weight.device
    W_lm = lm_head.weight.detach()
    sc_val = float(softcap)
    assert abs(sc_val - 30.0) < 1e-6
    orig_snap = old_s2.snapshot_q_weights_any_hd(lm, v0935.ALL_TOUCHED_LAYERS)

    # 1. Build or load matched CTRL_CHAT_OWN (L24H0, L27H0, L29H6) true-Fisher K-FAC on exact same non-test pool!
    if ctrl_kfac_p.exists():
        print(f"[CTRL K-FAC] Loading cached {ctrl_kfac_p.name}...", flush=True)
        ck = torch.load(ctrl_kfac_p, map_location="cpu", weights_only=True)
        ctrl_A = {int(k): v.float() for k, v in ck["A_all"].items()}
        ctrl_G = {tuple(map(int, k.split(":"))): v.float() for k, v in ck["G_all"].items()}
        ctrl_fmeta = json.loads(str(ck["meta_json"]))
        del ck
    else:
        tf0 = time.time()
        print("[CTRL K-FAC] Accumulating matched L24/L27/L29 true-Fisher K-FAC (exact Test B pool, M=2, 0 held-out)...", flush=True)
        gp_mod.set_gemma_attn_impl(model, "sdpa")
        cf_tks, _, cf_cuts = s0_mod.batch_greedy_with_cutoff(model, gtok, cf_prompts, tb_mod.CHAT_FISHER_MAX_NEW, 32, dev)
        cf_full = [p + r for p, r in zip(cf_prompts, cf_tks)]
        cf_plens = [len(p) for p in cf_prompts]
        del cf_tks

        gp_mod.set_gemma_attn_impl(model, "eager")
        c24_xst = tb_mod.cache_single_token_prefix(lm, xs_ids, 24, dev, batch_size=64)
        b24_wtf = tb_mod.cache_full_seq_prefix(lm, wt_fish, 24, dev, batch_size=8)
        b24_chf = tb_mod.cache_full_seq_prefix(lm, cf_full, 24, dev, batch_size=8)
        A24, G24_all, fmeta24 = tb_mod.accumulate_true_fisher_kfac(
            lm, W_lm, sc_val, 24, [24, 27, 29], b24_wtf, b24_chf, cf_plens, c24_xst,
            mc_samples=2, seed=tb_mod.SEED_TB_FISHER_MC + 100, dev=dev,
        )
        del c24_xst, b24_wtf, b24_chf, cf_full
        ctrl_A = {li: A24[li].float().cpu().clone() for li in (24, 27, 29)}
        ctrl_G = {lh: G24_all[lh].float().cpu().clone() for lh in v0935.CTRL_CHAT_OWN}
        del A24, G24_all
        gc.collect()
        torch.cuda.empty_cache()
        gp_mod.set_gemma_attn_impl(model, "sdpa")

        # Sanity parity of ctrl_A[27], ctrl_A[29] vs frozen_testb_bundle.pt A_all
        rel27 = float((ctrl_A[27] - arm_A[27]).norm().item() / arm_A[27].norm().item())
        rel29 = float((ctrl_A[29] - arm_A[29]).norm().item() / arm_A[29].norm().item())
        ctrl_fmeta = {
            **fmeta24,
            "chat_cuts": cf_cuts,
            "x_struct_sha256": xs_sha,
            "wt2_fisher_sha256": pool_hashes["wt2_fisher_sha256"],
            "chat_fisher_prompts_sha256": pool_hashes["chat_fisher_prompts_sha256"],
            "parity_rel_fro_A27_vs_bundle": round(rel27, 6),
            "parity_rel_fro_A29_vs_bundle": round(rel29, 6),
            "elapsed_sec": round(time.time() - tf0, 2),
        }
        assert rel27 < 0.05 and rel29 < 0.05, f"A27/A29 parity drift: {rel27}, {rel29}"
        old_s2.atomic_torch_save(
            ctrl_kfac_p,
            {
                "A_all": {str(k): v for k, v in ctrl_A.items()},
                "G_all": {f"{l}:{h}": v for (l, h), v in ctrl_G.items()},
                "meta_json": json.dumps(ctrl_fmeta),
            },
        )
        print(f"  [CTRL K-FAC OK] saved {ctrl_kfac_p.name} ({ctrl_fmeta['elapsed_sec']}s, relA27={rel27:.2e}, relA29={rel29:.2e})", flush=True)

    fisher_audit["ctrl_source"] = "matched_L24_27_29_exact_TestB_pool_M2"
    fisher_audit["ctrl_meta"] = ctrl_fmeta
    fisher_audit["ctrl_kfac_sha256"] = old_s2.sha256_file(ctrl_kfac_p)
    fisher_audit["ctrl_A_psd"] = {f"L{li}": check_sym_psd(ctrl_A[li], f"ctrl_A[{li}]") for li in (24, 27, 29)}
    fisher_audit["ctrl_G_psd"] = {f"L{li}H{hi}": check_sym_psd(ctrl_G[(li, hi)], f"ctrl_G[{li}:{hi}]") for li, hi in sorted(ctrl_G)}
    del wt_fish, cf_prompts, xs_ids, xs_tags

    # 2. Reuse verified Step 2 chat_alone cache & check exact chat50 SHA parity
    step2_dir = v0935.default_out_dir()
    chat_rec = json.loads((step2_dir / "eval_chat_alone.json").read_text(encoding="utf-8"))
    t1_p0 = np.load(step2_dir / "preds_chat_alone_pri.npy").astype(np.int64)
    cc_0, ref_chat_cache = g2s1_mod.eval_chat_cost_50(model, lm, W_lm, softcap, gtok, chat50_ids, dev, None)
    assert cc_0["replies_sha256"] == chat_rec["chat_cost_50"]["replies_sha256"]
    _, base_cls_map = v0935.summarize_g1h_for_preds(t1_p0, slice_indices, aux["g1h_metas"], gtok, None)
    u_wt2_bos = float(chat_rec["wt2_bos_nll"])
    u_wt2_raw = float(chat_rec["wt2_raw_nll"])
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

    # 3. Train & evaluate TESTC_KFAC (3 seeds) + CTRL_TESTC_KFAC (3 seeds)
    jobs = [(gn, s) for gn in ("TESTC_KFAC", "CTRL_TESTC_KFAC") for s in v0935.SEEDS_3]
    out_recs: dict[str, list[dict[str, Any]]] = {"TESTC_KFAC": [], "CTRL_TESTC_KFAC": []}
    s101_vs_bundle: dict[str, Any] = {}

    for ji, (gn, s) in enumerate(jobs, 1):
        heads = TESTC_GROUPS[gn]
        an = f"{gn}_s{s}"
        dp = out_dir / f"delta_{an}.pt"
        ep = out_dir / f"eval_{an}.json"
        pp = out_dir / f"preds_{an}_pri.npy"

        if dp.exists():
            dsha = old_s2.sha256_file(dp)
            pay = torch.load(dp, map_location="cpu", weights_only=True)
            tmeta = json.loads(str(pay["meta_json"]))
            print(f"[TRAIN SKIP {ji}/6] {an}: cached (sha={dsha[:12]} L2={tmeta['delta_l2']:.4f} fpen={tmeta['final_fisher_pen_all']:.2e})", flush=True)
        else:
            print(f"[TRAIN {ji}/6] {an} heads={[f'L{l}H{h}' for l,h in heads]} mu={FROZEN_MU:g} steps={FROZEN_STEPS}...", flush=True)
            is_arm = gn == "TESTC_KFAC"
            tmeta = train_one_kfac_delta(
                an, gn, s, heads,
                nc_ids, nc_ans,
                arm_A if is_arm else ctrl_A,
                arm_G if is_arm else ctrl_G,
                FROZEN_MU, FROZEN_STEPS,
                lm, W_lm, sc_val, orig_snap, dp,
                v0935.SEED_TRAIN_BASE_NC + s,
                dev,
                A_flu_cpu=arm_A_flu if is_arm else None,
                G_flu_cpu=arm_G_flu if is_arm else None,
            )
            dsha = old_s2.sha256_file(dp)
            print(
                f"  [SAVED] {dp.name} sha={dsha[:12]} L2={tmeta['delta_l2']:.4f} "
                f"fpen={tmeta['final_fisher_pen_all']:.2e} ({tmeta['elapsed_train_sec']:.1f}s)",
                flush=True,
            )

        if an == "TESTC_KFAC_s101":
            pay1 = torch.load(dp, map_location="cpu", weights_only=True)
            v_tc = torch.cat([pay1["dq"][f"{l}:{h}"].float().reshape(-1) for l, h in v0935.CHAT_OWN])
            v_tb = torch.cat([bundle_frozen_dq[(l, h)].float().reshape(-1) for l, h in v0935.CHAT_OWN])
            cos = float(torch.dot(v_tc, v_tb).item() / (v_tc.norm().item() * v_tb.norm().item()))
            s101_vs_bundle = {
                "testc_s101_l2": round(float(v_tc.norm().item()), 5),
                "testb_bundle_l2": round(float(v_tb.norm().item()), 5),
                "rel_l2_diff": round(float((v_tc - v_tb).norm().item() / v_tb.norm().item()), 5),
                "cosine_sim": round(cos, 6),
                "testc_s101_fisher_pen_all": tmeta["final_fisher_pen_all"],
                "testb_bundle_fisher_pen_all_ref": 2.5e-5,
            }
            print(f"  [s101 vs Test B bundle] {json.dumps(s101_vs_bundle)}", flush=True)
            del pay1, v_tc, v_tb

        loaded = False
        if ep.exists() and pp.exists():
            ec = json.loads(ep.read_text(encoding="utf-8"))
            if ec.get("schema_version") == EVAL_SCHEMA_VERSION and ec.get("delta_sha256") == dsha:
                out_recs[gn].append(ec)
                loaded = True
                print(f"[EVAL SKIP {ji}/6] {an}: cached", flush=True)

        if not loaded:
            te = time.time()
            ai = old_s2.apply_gemma_delta_any_hd(lm, orig_snap, dp)
            iv = old_s2.verify_untargeted_rows_exact_any_hd(lm, orig_snap, list(heads))
            assert iv["untargeted_q_o_and_donor_k_exact_match"] is True, iv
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
            os.replace(tmp_p, pp)
            rec = {
                "schema_version": EVAL_SCHEMA_VERSION,
                "arm": an,
                "group": gn,
                "seed": s,
                "heads": [f"L{l}H{h}" for l, h in heads],
                "delta_l2": tmeta["delta_l2"],
                "delta_sha256": dsha,
                "train_meta": tmeta,
                "apply_info": ai,
                "invariance": iv,
                "wt2_bos_nll": round(w_bos, 6),
                "d_wt2_bos_nll": round(w_bos - u_wt2_bos, 6),
                "wt2_raw_nll": round(w_raw, 6),
                "d_wt2_raw_nll": round(w_raw - u_wt2_raw, 6),
                "dev_kl_raw_bos": round(dk_r, 6),
                "dev_kl_template": round(dk_t, 6),
                "chat_cost_50": cc_r,
                "free_replies_sha256": fre_sha,
                "e2_tables": e2_r,
                "g1h_primary": g1h_r,
                "forms": {"primary": sc_p, "raw": sc_r, "free": sc_f, "q_near": sc_q},
                "elapsed_eval_sec": round(time.time() - te, 2),
            }
            old_s2.atomic_write_json(ep, rec)
            out_recs[gn].append(rec)
            ap = v0935.compute_aggregates(sc_p)
            print(
                f"  [EVAL {ji}/6 OK] {an}: W8={ap['WEAK_8']:.4f} W6={ap['WEAK_6']:.4f} "
                f"sV1={sc_p['scope_V1:py_nocmt']['acc']:.3f} sV2={sc_p['scope_V2:py_nocmt']['acc']:.3f} "
                f"kv={sc_p['s3a:kv_log_not_recent']['acc']:.3f} | "
                f"acA={sc_p['c2:alias_chain:A']['acc']:.3f} acB={sc_p['c2:alias_chain:B']['acc']:.3f} "
                f"fabA={sc_p['c2:func_arg_binding:A']['acc']:.3f} fabB={sc_p['c2:func_arg_binding:B']['acc']:.3f} | "
                f"dWT2_bos={rec['d_wt2_bos_nll']:+.5f} c50={cc_r['frac_identical_text']:.2f} ({rec['elapsed_eval_sec']:.1f}s)",
                flush=True,
            )

    # 4. Pre-registered 16:07/16:13 PT Sec 2: score 5 swapped line orders (exact 7332827 SHA parity)
    #    + eager line-level delta_alpha on Step 2 eval alias_chain:A/B AND all 5 orders for ALL 6 deltas!
    t_p4 = time.time()
    swap_rep_p = v4 / "exploratory_gemma4_e2b_it_alias_line_swap_report.json"
    assert old_s2.sha256_file(swap_rep_p) == EXPECTED_SWAP_SHA
    swap_ref_hashes = json.loads(swap_rep_p.read_text(encoding="utf-8"))["variant_prompt_list_sha256"]

    excl_ac = {
        raw_prompts[ri]
        for cn in ("c2:alias_chain:A", "c2:alias_chain:B")
        for ri in slice_indices[cn]
    }
    assert len(excl_ac) == 320
    sw_base = sw_mod.generate_fresh_base_tuples(sw_mod.SEED_SWAP, sw_mod.N_PER_FORM, exclude_raw_prompts=excl_ac)
    sw_rend: dict[str, dict[str, list[dict[str, Any]]]] = {"A": {}, "B": {}}
    sw_ids: dict[str, dict[str, list[list[int]]]] = {"A": {}, "B": {}}
    sw_rpos: dict[str, dict[str, list[dict[str, list[int]]]]] = {"A": {}, "B": {}}
    sw_flat_ids: list[list[int]] = []
    sw_flat_keys: list[tuple[str, str, int, int]] = []
    for fm in ("A", "B"):
        for vn, ord4, _ in sw_mod.VARIANTS:
            rlist = [sw_mod.render_variant(it, ord4) for it in sw_base[fm]]
            plist = [r["raw_prompt"] for r in rlist]
            assert sw_mod.hash_prompt_list(plist) == swap_ref_hashes[f"{fm}:{vn}"], f"Swap hash mismatch {fm}:{vn}"
            ilist = [g1_mod.encode_primary(gtok, p) for p in plist]
            rpos = [sw_mod.locate_swap_line_tokens(gtok, ids, r) for ids, r in zip(ilist, rlist)]
            sw_rend[fm][vn] = rlist
            sw_ids[fm][vn] = ilist
            sw_rpos[fm][vn] = rpos
            st_i = len(sw_flat_ids)
            sw_flat_ids.extend(ilist)
            sw_flat_keys.append((fm, vn, st_i, len(sw_flat_ids)))

    # 4a. sdpa exact fp32 readout on 5 swapped orders (untouched + all 6 Test C deltas)
    gp_mod.set_gemma_attn_impl(model, "sdpa")
    sw_preds: dict[str, dict[str, dict[str, np.ndarray]]] = {}
    def _score_sw(lbl: str) -> None:
        t1_s, _ = gp_mod.eval_fp32_readout_batched(lm, W_lm, sc_val, sw_flat_ids, PAD_ID, d10_tids, batch_size=32)
        sw_preds[lbl] = {fm: {} for fm in ("A", "B")}
        for fm, vn, st_i, en_i in sw_flat_keys:
            sw_preds[lbl][fm][vn] = t1_s[st_i:en_i].astype(np.int64)

    old_s2.restore_q_weights_any_hd(lm, orig_snap)
    _score_sw("untouched")
    for gn in ("TESTC_KFAC", "CTRL_TESTC_KFAC"):
        for s in v0935.SEEDS_3:
            old_s2.apply_gemma_delta_any_hd(lm, orig_snap, out_dir / f"delta_{gn}_s{s}.pt")
            _score_sw(f"{gn}_s{s}")
    old_s2.restore_q_weights_any_hd(lm, orig_snap)

    # 4b. eager line/slot delta_alpha on Step 2 eval alias_chain:A/B AND all 5 swapped orders (ALL 6 seeds!)
    print("[PHASE 4] Computing eager line/slot delta_alpha on eval alias_chain & 5 swapped orders (all 6 seeds)...", flush=True)
    gp_mod.set_gemma_attn_impl(model, "eager")
    eval_ac_ids = {fm: [pri_ids[i] for i in slice_indices[f"c2:alias_chain:{fm}"]] for fm in ("A", "B")}
    eval_ac_rpos = {
        fm: [
            s4_mod.locate_alias_chain_line_tokens(
                gtok,
                pri_ids[i],
                s4_mod.parse_alias_chain(raw_prompts[i], fm, str(records[i]["ans_str"]), str(records[i]["comp_str"])),
            )
            for i in slice_indices[f"c2:alias_chain:{fm}"]
        ]
        for fm in ("A", "B")
    }

    def _att_delta(cur: dict[str, dict[str, float]], base: dict[str, dict[str, float]]) -> dict[str, dict[str, float]]:
        return {
            "by_role": {k: round(cur["by_role"][k] - base["by_role"][k], 5) for k in sw_mod.ALL_SEM_ROLES},
            "by_slot": {k: round(cur["by_slot"][k] - base["by_slot"][k], 5) for k in ("slot_1", "slot_2", "slot_3", "slot_4")},
        }

    unt_eval_att: dict[str, dict[str, Any]] = {}
    unt_sw_att: dict[str, dict[str, dict[str, Any]]] = {}
    first_chk = True
    for gn, hset in TESTC_GROUPS.items():
        unt_eval_att[gn] = {}
        unt_sw_att[gn] = {"A": {}, "B": {}}
        for fm in ("A", "B"):
            unt_eval_att[gn][fm] = sw_mod._extract_eager_att_by_role_and_slot(
                lm, _layers, eval_ac_ids[fm], eval_ac_rpos[fm], ("b", "c", "a", "d"), hset, dev,
                batch_size=32, check_softmax_sum=first_chk,
            )
            first_chk = False
            for vn, ord4, _ in sw_mod.VARIANTS:
                unt_sw_att[gn][fm][vn] = sw_mod._extract_eager_att_by_role_and_slot(
                    lm, _layers, sw_ids[fm][vn], sw_rpos[fm][vn], ord4, hset, dev, batch_size=32,
                )

    eval_ac_line_da: dict[str, Any] = {"untouched": unt_eval_att, "groups": {}}
    sw_eager_da: dict[str, Any] = {}
    for gn, hset in TESTC_GROUPS.items():
        eval_ac_line_da["groups"][gn] = {"per_seed": {}, "mean_delta_by_role": {}}
        sw_eager_da[gn] = {}
        for s in v0935.SEEDS_3:
            sk = f"s{s}"
            old_s2.apply_gemma_delta_any_hd(lm, orig_snap, out_dir / f"delta_{gn}_s{s}.pt")
            eval_ac_line_da["groups"][gn]["per_seed"][sk] = {}
            sw_eager_da[gn][sk] = {"A": {}, "B": {}}
            for fm in ("A", "B"):
                ce = sw_mod._extract_eager_att_by_role_and_slot(
                    lm, _layers, eval_ac_ids[fm], eval_ac_rpos[fm], ("b", "c", "a", "d"), hset, dev, batch_size=32,
                )
                eval_ac_line_da["groups"][gn]["per_seed"][sk][fm] = {
                    "edited": ce,
                    "delta_alpha_signed": _att_delta(ce, unt_eval_att[gn][fm]),
                }
                for vn, ord4, _ in sw_mod.VARIANTS:
                    cs = sw_mod._extract_eager_att_by_role_and_slot(
                        lm, _layers, sw_ids[fm][vn], sw_rpos[fm][vn], ord4, hset, dev, batch_size=32,
                    )
                    sw_eager_da[gn][sk][fm][vn] = {
                        "edited": cs,
                        "delta_alpha_signed": _att_delta(cs, unt_sw_att[gn][fm][vn]),
                    }
        for fm in ("A", "B"):
            eval_ac_line_da["groups"][gn]["mean_delta_by_role"][fm] = {
                rk: round(float(np.mean([eval_ac_line_da["groups"][gn]["per_seed"][f"s{s}"][fm]["delta_alpha_signed"]["by_role"][rk] for s in v0935.SEEDS_3])), 5)
                for rk in sw_mod.ALL_SEM_ROLES
            }
    old_s2.restore_q_weights_any_hd(lm, orig_snap)
    gp_mod.set_gemma_attn_impl(model, "sdpa")

    sw_cls_out: dict[str, Any] = {}
    for fm in ("A", "B"):
        ck = f"c2:alias_chain:{fm}"
        sw_cls_out[ck] = {"untouched": {}, "TESTC_KFAC": {}, "CTRL_TESTC_KFAC": {}}
        for vn, _, _ in sw_mod.VARIANTS:
            rl = sw_rend[fm][vn]
            sw_cls_out[ck]["untouched"][vn] = sw_mod.classify_swap_preds(sw_preds["untouched"][fm][vn], rl, tid_to_digit)
            for gn in ("TESTC_KFAC", "CTRL_TESTC_KFAC"):
                ps = [sw_mod.classify_swap_preds(sw_preds[f"{gn}_s{s}"][fm][vn], rl, tid_to_digit) for s in v0935.SEEDS_3]
                pl = sw_mod.classify_swap_preds(np.concatenate([sw_preds[f"{gn}_s{s}"][fm][vn] for s in v0935.SEEDS_3]), rl * 3, tid_to_digit)
                sw_cls_out[ck][gn][vn] = {
                    "pooled_480": pl,
                    "per_seed_frac_all": {f"s{v0935.SEEDS_3[k]}": ps[k]["frac_of_all"] for k in range(3)},
                    "per_seed_line1_frac": {f"s{v0935.SEEDS_3[k]}": ps[k]["line_1_literal_frac"] for k in range(3)},
                }

    swap5_results = {
        "source_commit": "7332827",
        "source_report_sha256": EXPECTED_SWAP_SHA,
        "seed": sw_mod.SEED_SWAP,
        "n_per_form": sw_mod.N_PER_FORM,
        "exact_prompt_hash_parity_verified": True,
        "sdpa_7class_by_form": sw_cls_out,
        "eager_untouched": unt_sw_att,
        "eager_delta_alpha_all_seeds": sw_eager_da,
        "elapsed_sec": round(time.time() - t_p4, 2),
    }
    print(f"  [PHASE 4 OK] 5-order swap + eager line/slot delta_alpha done in {swap5_results['elapsed_sec']}s", flush=True)

    # Strict GPU unload BEFORE final CPU breakdowns & report assembly
    del orig_snap, dev_ref_raw, dev_ref_tpl, ref_chat_cache, W_lm, lm_head, _norm, _layers, lm, model
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.synchronize()
    resid_mb = round(torch.cuda.memory_allocated() / (1024.0 * 1024.0), 2)
    assert resid_mb < 128.0, f"Residual VRAM {resid_mb} MB >= 128 MB!"

    # 7-class alias_chain & 3-class func_arg_binding breakdowns (zero raw text stored)
    heldout_bd: dict[str, Any] = {"alias_chain_7class": {}, "func_arg_binding_3class": {}}
    for fm in ("A", "B"):
        cn_ac = f"c2:alias_chain:{fm}"
        ix_ac = np.asarray(slice_indices[cn_ac], dtype=np.int64)
        pm_ac = [s4_mod.parse_alias_chain(raw_prompts[i], fm, str(records[i]["ans_str"]), str(records[i]["comp_str"])) for i in ix_ac]
        row_ac: dict[str, Any] = {"untouched": s4_mod.classify_alias_chain_7class(t1_p0[ix_ac], pm_ac, tid_to_digit)}
        for gn in ("TESTC_KFAC", "CTRL_TESTC_KFAC"):
            ps = [np.load(out_dir / f"preds_{gn}_s{s}_pri.npy").astype(np.int64)[ix_ac] for s in v0935.SEEDS_3]
            per_s = [s4_mod.classify_alias_chain_7class(p, pm_ac, tid_to_digit) for p in ps]
            row_ac[gn] = {
                "pooled_480": s4_mod.classify_alias_chain_7class(np.concatenate(ps), pm_ac * 3, tid_to_digit),
                "per_seed_frac_all": {f"s{v0935.SEEDS_3[k]}": per_s[k]["frac_of_all"] for k in range(3)},
            }
        heldout_bd["alias_chain_7class"][cn_ac] = row_ac

        cn_fb = f"c2:func_arg_binding:{fm}"
        ix_fb = np.asarray(slice_indices[cn_fb], dtype=np.int64)
        pm_fb = [s4_mod.parse_func_arg_binding(raw_prompts[i], fm, str(records[i]["ans_str"]), str(records[i]["comp_str"])) for i in ix_fb]
        row_fb: dict[str, Any] = {"untouched": s4_mod.classify_func_arg_preds(t1_p0[ix_fb], pm_fb, tid_to_digit)}
        for gn in ("TESTC_KFAC", "CTRL_TESTC_KFAC"):
            ps = [np.load(out_dir / f"preds_{gn}_s{s}_pri.npy").astype(np.int64)[ix_fb] for s in v0935.SEEDS_3]
            per_s = [s4_mod.classify_func_arg_preds(p, pm_fb, tid_to_digit) for p in ps]
            row_fb[gn] = {
                "pooled_480": s4_mod.classify_func_arg_preds(np.concatenate(ps), pm_fb * 3, tid_to_digit),
                "per_seed_3class": {f"s{v0935.SEEDS_3[k]}": per_s[k]["rollup_3class_frac_all"] for k in range(3)},
            }
        heldout_bd["func_arg_binding_3class"][cn_fb] = row_fb

    rep = build_testc_report(
        chat_rec,
        out_recs["TESTC_KFAC"],
        out_recs["CTRL_TESTC_KFAC"],
        s2_rep,
        pc_rep,
        heldout_bd,
        eval_ac_line_da,
        swap5_results,
        fisher_audit,
        s101_vs_bundle,
        nc_ids_sha,
        time.time() - t0,
        resid_mb,
        old_s2.sha256_file(Path(__file__).resolve()),
    )
    sw_mod.assert_zero_raw_text_in_json(rep, [raw_prompts[i] for i in slice_indices['c2:alias_chain:A'][:5]])
    out_rep = Path(args.report)
    old_s2.atomic_write_json(out_rep, rep)
    rsha = old_s2.sha256_file(out_rep)
    hb = rep["heldout_bars_1231_sec5"]
    print(f"[DONE] Wrote {out_rep} ({out_rep.stat().st_size} B, sha256={rsha})")
    print(
        f"  TESTC_KFAC: W8={rep['verdict_weak_8']['rep_mean']:.5f} ({rep['verdict_weak_8']['label']}) | "
        f"W6={rep['verdict_weak_6']['rep_mean']:.5f} ({rep['verdict_weak_6']['label']}) | "
        f"missed_cost_bars={rep['cost_bars_arm']['n_missed_cost_bars']} {rep['cost_bars_arm']['distinct_missed_labels']}"
    )
    print(
        f"  HELDOUT DROPS: max_stay={hb['testc_max_stayout_drop']:+.5f} (<{hb['half_bar_max_stayout']:.5f}? {hb['testc_max_stayout_below_half']}) | "
        f"acA={hb['c2:alias_chain:A']['drop_mean']:+.5f} acB={hb['c2:alias_chain:B']['drop_mean']:+.5f} "
        f"fabA={hb['c2:func_arg_binding:A']['drop_mean']:+.5f} fabB={hb['c2:func_arg_binding:B']['drop_mean']:+.5f} | "
        f"1231_PASS={hb['testc_verdict_1231_sec5_pass']}"
    )
    print(f"  post_unload_vram_mb={resid_mb:.2f} elapsed_sec={rep['elapsed_sec']:.2f}")


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Test C: 3-seed true-Fisher K-FAC verification arm.")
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
