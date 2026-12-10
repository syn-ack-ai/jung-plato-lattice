#!/usr/bin/env python3
"""Item M7-G2 (Option A): 3-Seed Second-Family Replication on Mistral-7B-Instruct-v0.3 (M7_WOV7 vs M7_CTRL7).

Publication-grade 3-seed controlled Q-row repair experiment on mistralai/Mistral-7B-Instruct-v0.3
(32L standard GQA, all global attention, zero shared KV, no PLE, no logit softcap; TF32=False,
300 W cap, zero_text_stored=True, 0 paper/ diffs).

Locked parameters from Item M7-G2-pilot (7a00847) & Item M7-G2-pilot-lr15 (1468ad5):
  - Arm 1 (M7_WOV7):  L18H0, L19H8, L19H9, L20H28, L21H7, L24H6, L30H26 (3,670,016 params = 0.051%)
                      Reuses cached kfac_m7_wov7_bigchat_1024.pt (sha b6492f6d9e99...) AND saved s101
                      LR=1.5e-4 checkpoints (4fa7d555... / 4ed1ec6b...) with exact SHA parity, plus
                      trains fresh seeds s102 & s103.
  - Arm 2 (M7_CTRL7): L18H9, L19H26, L19H27, L20H7, L21H25, L24H0, L30H13 (exact same 6 layers, exact
                      same 3,670,016 params = 0.051%, empirically 5-bar quiet verified in 1468ad5).
                      Builds & caches kfac_m7_ctrl7_bigchat_1024.pt (asserting < 1e-5 A_mix layer
                      parity against kfac_m7_wov7_bigchat_1024.pt!) and trains all 3 matched seeds
                      s101, s102, s103 on identical minibatch streams.
  - Recipe:           Y2-G Mix A (9,600 items, strictly zero-shot on Item V), LR = 1.5e-4 (30-step
                      warmup, cosine -> 1.5e-5 at step 1,000), mu_kfac = 2000.0 (summed), wd = 0.01,
                      eff_bs = 16 (2 x 8), grad_clip = 1.0, L0..L17 no_grad + L18..L31 checkpointed.
  - Evaluation:       UNTOUCHED + all 12 trained checkpoints ({M7_WOV7, M7_CTRL7} x {s101..s103} x
                      {step 500, step 1,000}) on:
                        * WEAK-8 (8 cells, pri_space & raw), table_rows_2, scope_V1:py_nocmt
                        * All 7 Item V out-of-template cells (pri_space & raw, + V:S1 4 subtags & V:S2 splits)
                        * All 12 c2: stay-out cost families (30 cells, pri_space)
                        * WT2 fp32 NLL (raw & with-BOS)
                        * Guard #1 post-edit P(29473) & top1_29473 rate
                        * bf16 greedy chat50 id48 & token match
                        * Layer-streamed exact IEEE fp32 KL(p_0 || p_t) on chat50 (50 prompts) &
                          OASST2 KD fresh (100 prompts) + fp32 tf_id48 + exact ZERO_CONTROL (0.0 KL)
  - Statistics:       Exact 10,000-rep item-paired & prompt-paired bootstrap 95% CIs (boot_seed=20262979,
                      3 seeds paired, "excludes 0" strictly past 1e-12) for:
                        M7_WOV7 vs UNTOUCHED, M7_CTRL7 vs UNTOUCHED, M7_WOV7 vs M7_CTRL7,
                        and M7_WOV7@1000 vs M7_WOV7@500.

Modes:
  --mode self_test : CPU unit tests (per-prompt fp32 KL parity vs c50_mod, bootstrap CI & 1e-12 rule,
                     cached K-FAC & s101 SHA verification, M7_CTRL7 head/layer contract, privacy clean).
  --mode run       : Full 3-seed Option A GPU run (~64 min on RTX 4090) -> committed report JSON.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import platform
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import run_exploratory_gemma4_e2b_it_chat50_fp32_cuda as c50_mod  # noqa: E402
import run_exploratory_gemma4_e2b_it_g2_step2_train_cuda as old_s2  # noqa: E402
import run_exploratory_gemma4_e2b_it_item_kv14_frozen_key_alignment_cuda as kv14_mod  # noqa: E402
import run_exploratory_gemma4_e2b_it_item_w3_bigchat_kfac_cuda as w3_mod  # noqa: E402
import run_exploratory_gemma4_e2b_it_item_w3s_small_dolly64_kfac_cuda as w3s_mod  # noqa: E402
import run_exploratory_gemma4_e2b_it_item_y2g_spec4_l29h5_cuda as y2g_mod  # noqa: E402
import run_exploratory_gemma4_e2b_repair_pilot_cuda as gp_mod  # noqa: E402
import run_exploratory_gap_census_and_teacher_aim_cuda as gc_mod  # noqa: E402
import run_exploratory_mistral7b_it_item_m7_g1_gap_census_cuda as m7g1  # noqa: E402
import run_exploratory_mistral7b_it_item_m7_g2_pilot_lr15_cuda as m7lr15  # noqa: E402
import run_exploratory_mistral7b_it_item_m7_g2_pilot_s101_wov7_cuda as m7p  # noqa: E402


# ---------------------------------------------------------------------------
# Pinned Constants (Locked from M7-G2-pilot & M7-G2-pilot-lr15)
# ---------------------------------------------------------------------------
M7_WOV7_HEADS: tuple[tuple[int, int], ...] = m7p.M7_WOV7_HEADS
# Empirically 5-bar verified quiet same-layer controls from 1468ad5 (L30H0 replaced by L30H13)
M7_CTRL7_HEADS: tuple[tuple[int, int], ...] = (
    (18, 9),
    (19, 26),
    (19, 27),
    (20, 7),
    (21, 25),
    (24, 0),
    (30, 13),
)
assert tuple(l for l, _ in M7_CTRL7_HEADS) == tuple(l for l, _ in M7_WOV7_HEADS)
assert set(M7_CTRL7_HEADS).isdisjoint(set(M7_WOV7_HEADS))

SEEDS: tuple[int, ...] = (101, 102, 103)
TRAIN_RNG_BY_SEED: dict[int, int] = {
    101: m7p.SEED_M7_TRAIN_S101,  # 20262961 (exact match to 1468ad5)
    102: 20262972,
    103: 20262973,
}
SEED_CTRL_PROBE = 20262974
BOOT_SEED_M7_G2 = 20262979
BOOT_REPS = 10000
EX0_EPS = 1e-12  # Standing rule: CI excludes 0 only past 1e-12

EXPECTED_WOV7_KFAC_SHA = "b6492f6d9e996a8a8b417e3764c87575a8285d666f749ec9c5459dba4d6751fd"
EXPECTED_WOV7_S101_500_SHA = "4fa7d555172ca8d6e836f0efa92cd9f293db783f94bc5e8b4e0de712e193bd93"
EXPECTED_WOV7_S101_1000_SHA = "4ed1ec6bc0488ccb140ae062956ef882e39dfbe7bc5c7c1472c1c09218589c33"

LR_OPT_A = m7lr15.LR15_PEAK           # 1.5e-4
STEPS_OPT_A = m7lr15.LR15_STEPS       # 1000
EARLY_STEP_OPT_A = m7lr15.LR15_EARLY_STEP  # 500
MU_OPT_A = m7lr15.LR15_MU             # 2000.0

ITEM_V_7_CELLS: tuple[str, ...] = (
    "V:T1_table_near",
    "V:T2_table_markdown",
    "V:T3_table_csv",
    "V:K1_kv_set_log",
    "V:S1_scope_shapes",
    "V:S2_scope_contrast",
    "V:S3_scope_return",
)
KEY_BOOT_PRI_METRICS: tuple[str, ...] = (
    "WEAK8",
    "table_rows_2",
    "V_ALL_7",
    "V_T1_T2",
    *m7g1.WEAK8_CELLS,
    *ITEM_V_7_CELLS,
    "V:S1_nested_before",
    "V:S1_nested_after",
    "V:S1_loop_before",
    "V:S1_loop_after",
    "V:S2_global",
    "V:S2_no_global",
    "c2:alias_chain:B",
    "c2:compute_inc:A",
    "c2:func_arg_binding:B",
    "c2:list_indexing:B",
    "c2:latest_status:B",
    "c2:entity_in_box:B",
)
KEY_BOOT_RAW_METRICS: tuple[str, ...] = (
    "WEAK8",
    "table_rows_2",
    "V_ALL_7",
    "V_T1_T2",
    "V:T1_table_near",
    "V:T2_table_markdown",
    "V:S1_scope_shapes",
    "V:S2_global",
    "V:S2_no_global",
    "V:S3_scope_return",
)


def default_report_path() -> Path:
    return (
        SCRIPT_DIR.parent
        / "v4_reasoning_unlock"
        / "exploratory_mistral7b_it_item_m7_g2_3seed_option_a_report.json"
    )


def default_opt_a_ckpt_dir() -> Path:
    return m7p.default_ckpt_dir().parent / "mistral7b_it_item_m7_g2_3seed"


# ---------------------------------------------------------------------------
# Exact Paired Bootstrap Helpers (10k reps, seeds paired, strict 1e-12 rule)
# ---------------------------------------------------------------------------
def paired_item_bootstrap_diff(
    hits_a: np.ndarray,
    hits_b: np.ndarray,
    boot_seed: int,
    n_reps: int = BOOT_REPS,
) -> dict[str, Any]:
    """Item-paired bootstrap of (mean(A) - mean(B)) where arrays have shape (S, N) or (N,).
    Items (axis -1) are resampled with replacement; all S seeds stay paired on the same items."""
    a = np.asarray(hits_a, dtype=np.float64)
    b = np.asarray(hits_b, dtype=np.float64)
    assert a.shape == b.shape and a.ndim in (1, 2)
    if a.ndim == 1:
        a = a[None, :]
        b = b[None, :]
    S, N = a.shape
    diff_per_item = (a - b).mean(axis=0)  # (N,) exact mean across paired seeds per item!
    mean_a = float(a.mean())
    mean_b = float(b.mean())
    diff_obs = float(diff_per_item.mean())
    per_seed_a = [round(float(a[s].mean()), 6) for s in range(S)]
    per_seed_b = [round(float(b[s].mean()), 6) for s in range(S)]
    per_seed_diff = [round(float((a[s] - b[s]).mean()), 6) for s in range(S)]

    rng = np.random.default_rng(boot_seed)
    # Chunked to keep RAM tiny (< 40 MB)
    boots = np.empty(n_reps, dtype=np.float64)
    chunk = 2000
    for st in range(0, n_reps, chunk):
        m = min(chunk, n_reps - st)
        idx = rng.integers(0, N, size=(m, N))
        boots[st : st + m] = diff_per_item[idx].mean(axis=1)
    lo, hi = np.quantile(boots, [0.025, 0.975])
    ex0 = bool((lo > EX0_EPS) or (hi < -EX0_EPS))
    return {
        "n_items": int(N),
        "n_seeds": int(S),
        "mean_a": round(mean_a, 6),
        "mean_b": round(mean_b, 6),
        "diff": round(diff_obs, 6),
        "ci95_lo": round(float(lo), 6),
        "ci95_hi": round(float(hi), 6),
        "excludes_0": ex0,
        "per_seed_a": per_seed_a,
        "per_seed_b": per_seed_b,
        "per_seed_diff": per_seed_diff,
    }


def paired_prompt_kl_bootstrap(
    sums_a: np.ndarray,
    sums_b: np.ndarray,
    tok_counts: np.ndarray,
    boot_seed: int,
    n_reps: int = BOOT_REPS,
) -> dict[str, Any]:
    """Prompt-paired token-weighted bootstrap of KL_A - KL_B and KL_A / KL_B.
    `sums_a`, `sums_b` have shape (S, P) (sum of per-token KL per prompt); `tok_counts` has shape (P,)."""
    sa = np.asarray(sums_a, dtype=np.float64)
    sb = np.asarray(sums_b, dtype=np.float64)
    tc = np.asarray(tok_counts, dtype=np.float64)
    assert sa.shape == sb.shape and sa.ndim == 2 and tc.shape == (sa.shape[1],)
    S, P = sa.shape
    tot_t = float(tc.sum())
    assert tot_t > 0.0
    per_seed_a = [float(f"{float(sa[s].sum() / tot_t):.8e}") for s in range(S)]
    per_seed_b = [float(f"{float(sb[s].sum() / tot_t):.8e}") for s in range(S)]
    # Seed-averaged prompt KL sums
    pa = sa.mean(axis=0)  # (P,)
    pb = sb.mean(axis=0)  # (P,)
    kl_a = float(pa.sum() / tot_t)
    kl_b = float(pb.sum() / tot_t)
    diff_obs = kl_a - kl_b
    ratio_obs = kl_a / kl_b if kl_b > 0.0 else float("nan")

    rng = np.random.default_rng(boot_seed)
    diffs = np.empty(n_reps, dtype=np.float64)
    ratios = np.empty(n_reps, dtype=np.float64)
    all_kb_pos = kl_b > 0.0
    chunk = 2000
    for st in range(0, n_reps, chunk):
        m = min(chunk, n_reps - st)
        idx = rng.integers(0, P, size=(m, P))
        den = tc[idx].sum(axis=1)
        assert float(den.min()) > 0.0, "Bootstrap resample drew zero-token prompts!"
        ka_b = pa[idx].sum(axis=1) / den
        kb_b = pb[idx].sum(axis=1) / den
        diffs[st : st + m] = ka_b - kb_b
        if all_kb_pos and bool(np.all(kb_b > 0.0)):
            ratios[st : st + m] = ka_b / kb_b
        else:
            all_kb_pos = False
            ratios[st : st + m] = np.divide(ka_b, kb_b, out=np.full_like(ka_b, np.nan), where=(kb_b > 0.0))
    d_lo, d_hi = np.quantile(diffs, [0.025, 0.975])
    if kl_b > 0.0 and all_kb_pos:
        r_lo, r_hi = np.quantile(ratios, [0.025, 0.975])
    else:
        r_lo, r_hi = float("nan"), float("nan")
    ex0 = bool((d_lo > EX0_EPS) or (d_hi < -EX0_EPS))
    return {
        "n_prompts": int(P),
        "n_seeds": int(S),
        "kl_a": float(f"{kl_a:.8e}"),
        "kl_b": float(f"{kl_b:.8e}"),
        "diff": float(f"{diff_obs:.8e}"),
        "diff_ci95_lo": float(f"{float(d_lo):.8e}"),
        "diff_ci95_hi": float(f"{float(d_hi):.8e}"),
        "ratio_a_over_b": round(float(ratio_obs), 5) if math.isfinite(ratio_obs) else None,
        "ratio_ci95_lo": round(float(r_lo), 5) if math.isfinite(r_lo) else None,
        "ratio_ci95_hi": round(float(r_hi), 5) if math.isfinite(r_hi) else None,
        "excludes_0": ex0,
        "per_seed_a": per_seed_a,
        "per_seed_b": per_seed_b,
    }


# ---------------------------------------------------------------------------
# Per-Prompt Exact IEEE fp32 KL Helper (Exact Parity with c50_mod)
# ---------------------------------------------------------------------------
def eval_fp32_stream_kl_with_prompts(
    lm_cpu: Any,
    W_lm_cpu: Any,
    ctx: dict[str, Any],
    dq_cpu: dict[tuple[int, int], Any] | None,
    dev: Any,
    chunk: int = 32,
) -> tuple[dict[str, Any], np.ndarray, np.ndarray]:
    """Exact layer-streamed IEEE fp32 KL(p_0 || p_t) returning BOTH summary dict (identical schema to
    m7p.eval_fp32_stream_kl) AND per-prompt (kl32_sums, tok32_counts) for prompt-paired bootstrap!"""
    import torch
    import torch.nn.functional as F

    n_q = int(lm_cpu.config.num_attention_heads)
    n_kv = int(lm_cpu.config.num_key_value_heads)
    hd = m7g1.MISTRAL_HEAD_DIM
    n_rep = n_q // n_kv
    eps = float(lm_cpu.config.rms_norm_eps)
    scaling = float(lm_cpu.layers[0].self_attn.scaling)
    start_layer = int(ctx["start_layer"])
    w_fnorm_gpu = lm_cpu.norm.weight.detach().to(device=dev, dtype=torch.float32)

    dq_by_l: dict[int, dict[int, Any]] = {}
    if dq_cpu is not None:
        for (li, hi), mat in dq_cpu.items():
            dq_by_l.setdefault(li, {})[hi] = mat

    ht_32_list: list[Any] = []
    ht_48_list: list[Any] = []
    with torch.inference_mode():
        for bc in ctx["batches"]:
            h = bc["h_start_cpu"].to(device=dev, dtype=torch.float32)
            cos = bc["cos_cpu"].to(device=dev, dtype=torch.float32)
            sin = bc["sin_cpu"].to(device=dev, dtype=torch.float32)
            ok_4d = bc["ok_4d_cpu"].to(device=dev)
            for l in range(start_layer, len(lm_cpu.layers)):
                h = m7p._stream_mistral_layer_fp32(
                    lm_cpu.layers[l], h, cos, sin, ok_4d, dq_by_l.get(l), n_q, n_kv, hd, n_rep, scaling, eps
                )
            h_normed = h * torch.rsqrt(h.pow(2).mean(dim=-1, keepdim=True) + eps) * w_fnorm_gpu
            if bc["sel32_b"]:
                ht_32_list.append(h_normed[bc["sel32_b"], bc["sel32_p"], :].cpu())
            if bc["sel48_b"]:
                ht_48_list.append(h_normed[bc["sel48_b"], bc["sel48_p"], :].cpu())
            del h, h_normed, cos, sin, ok_4d
    del w_fnorm_gpu

    ht_32 = torch.cat(ht_32_list, dim=0)
    ht_48 = torch.cat(ht_48_list, dim=0)
    h0_32 = ctx["h0_32"]
    h0_48 = ctx["h0_48"]
    W_gpu = W_lm_cpu.detach().to(device=dev, dtype=torch.float32)

    def _tok_kl_and_argmax(h0_f32: Any, ht_f32: Any) -> tuple[np.ndarray, float, list[int], list[int]]:
        n = int(h0_f32.shape[0])
        kl_vec = np.empty(n, dtype=np.float64)
        kl_top32_sum = 0.0
        arg0_l: list[int] = []
        argt_l: list[int] = []
        with torch.inference_mode():
            for st in range(0, n, chunk):
                x0 = h0_f32[st : st + chunk].to(dev, dtype=torch.float32)
                xt = ht_f32[st : st + chunk].to(dev, dtype=torch.float32)
                l0 = F.linear(x0, W_gpu).to(torch.float64)
                lt = F.linear(xt, W_gpu).to(torch.float64)
                lp0 = F.log_softmax(l0, dim=-1)
                lpt = F.log_softmax(lt, dim=-1)
                p0 = lp0.exp()
                kl_t = (p0 * (lp0 - lpt)).sum(dim=-1).clamp_min(0.0)
                kl_vec[st : st + len(x0)] = kl_t.cpu().numpy()
                tidx = torch.topk(l0, k=32, dim=-1).indices
                lp0_k = F.log_softmax(torch.gather(l0, -1, tidx), dim=-1)
                lpt_k = F.log_softmax(torch.gather(lt, -1, tidx), dim=-1)
                kl_top32_sum += float((lp0_k.exp() * (lp0_k - lpt_k)).sum(dim=-1).clamp_min(0.0).sum().item())
                arg0_l.extend(l0.argmax(dim=-1).cpu().tolist())
                argt_l.extend(lt.argmax(dim=-1).cpu().tolist())
                del x0, xt, l0, lt, lp0, lpt, p0, kl_t, tidx, lp0_k, lpt_k
        return kl_vec, kl_top32_sum / max(1, n), arg0_l, argt_l

    kl32_vec, kl32_top32, _, _ = _tok_kl_and_argmax(h0_32, ht_32)
    kl48_vec, _, arg0_48, argt_48 = _tok_kl_and_argmax(h0_48, ht_48)
    id48_tf = c50_mod.compute_exact_greedy_match_from_argmax(arg0_48, argt_48, ctx["rep_lens_48"], cap_toks=48)
    del W_gpu, ht_32, ht_48

    # Aggregate kl32_vec per prompt using ctx["rep_lens_32"]!
    lens32 = np.asarray(ctx["rep_lens_32"], dtype=np.int64)
    assert int(lens32.sum()) == len(kl32_vec), (int(lens32.sum()), len(kl32_vec))
    prompt_sums = np.zeros(len(lens32), dtype=np.float64)
    ptr = 0
    for pi, ln in enumerate(lens32.tolist()):
        if ln > 0:
            prompt_sums[pi] = float(kl32_vec[ptr : ptr + ln].sum())
            ptr += ln
    assert ptr == len(kl32_vec)

    summary = {
        "n_toks_32": int(len(kl32_vec)),
        "n_toks_48": int(len(kl48_vec)),
        "kl_full_32": float(f"{float(kl32_vec.mean()):.8e}"),
        "kl_top32_32": float(f"{float(kl32_top32):.8e}"),
        "kl_full_48": float(f"{float(kl48_vec.mean()):.8e}"),
        "tf_id48_identical_rate": round(float(id48_tf["frac_identical"]), 5),
        "tf_tok48_match_rate": round(float(id48_tf["tok_match_rate"]), 5),
    }
    return summary, prompt_sums, lens32.astype(np.float64)


# ---------------------------------------------------------------------------
# Full bf16 Eval Returning Both Exact Summaries AND Per-Item Binary Hits
# ---------------------------------------------------------------------------
def eval_bulk_with_item_hits(
    lm: Any,
    W_lm: Any,
    records: list[dict[str, Any]],
    item_idxs: list[int],
    ids_key: str,
    space_tid: int,
    dev: Any,
    batch_size: int = 32,
) -> tuple[dict[str, Any], np.ndarray]:
    """Exact replica of m7g1.eval_bulk_census_form's length-sorted bf16 SDPA pass returning
    (slice_and_agg_dict, ok_top1_bool_array) so 10k-rep item-paired bootstrap is 100% exact."""
    import torch
    import torch.nn.functional as F

    N = len(item_idxs)
    order = sorted(range(N), key=lambda k: len(records[item_idxs[k]][ids_key]))
    pred_top1 = np.zeros(N, dtype=np.int64)
    pred_restr = np.zeros(N, dtype=np.int64)
    p_space_arr = np.zeros(N, dtype=np.float32)

    with torch.inference_mode():
        for st in range(0, N, batch_size):
            b_pos = order[st : st + batch_size]
            seqs = [records[item_idxs[k]][ids_key] for k in b_pos]
            B = len(seqs)
            L_max = max(len(s) for s in seqs)
            inp = torch.full((B, L_max), m7g1.MISTRAL_PAD_ID, dtype=torch.long, device=dev)
            att = torch.zeros((B, L_max), dtype=torch.long, device=dev)
            lp = torch.empty(B, dtype=torch.long, device=dev)
            for j, s in enumerate(seqs):
                lj = len(s)
                inp[j, :lj] = torch.tensor(s, dtype=torch.long)
                att[j, :lj] = 1
                lp[j] = lj - 1
            out = lm(input_ids=inp, attention_mask=att, use_cache=False).last_hidden_state
            h_last = out[torch.arange(B, device=dev), lp, :]
            logits = F.linear(h_last, W_lm).float()
            probs = torch.softmax(logits, dim=-1)
            top1_b = logits.argmax(dim=-1).cpu().numpy()
            pspace_b = probs[:, space_tid].cpu().numpy()

            cand_groups: dict[tuple[int, ...], list[int]] = {}
            for j, k in enumerate(b_pos):
                ct = tuple(records[item_idxs[k]]["cand_tids"])
                cand_groups.setdefault(ct, []).append(j)
            for ct, j_list in cand_groups.items():
                ct_t = torch.tensor(ct, dtype=torch.long, device=dev)
                jl_t = torch.tensor(j_list, dtype=torch.long, device=dev)
                r_arg = logits[jl_t][:, ct_t].argmax(dim=-1).cpu().numpy()
                for m_i, j in enumerate(j_list):
                    k = b_pos[j]
                    pred_top1[k] = int(top1_b[j])
                    pred_restr[k] = int(ct[int(r_arg[m_i])])
                    p_space_arr[k] = float(pspace_b[j])
            del inp, att, lp, out, h_last, logits, probs

    ans_all = np.asarray([int(records[item_idxs[k]]["ans_tid"]) for k in range(N)], dtype=np.int64)
    ok_top1 = pred_top1 == ans_all
    ok_restr = pred_restr == ans_all

    by_slice: dict[str, list[int]] = {}
    for k, ri in enumerate(item_idxs):
        sl_name = str(records[ri]["slice"])
        by_slice.setdefault(sl_name, []).append(k)
        if sl_name == "V:S2_scope_contrast":
            st_tag = str(records[ri]["subtag"])
            by_slice.setdefault("V:S2_global" if st_tag.startswith("global_") else "V:S2_no_global", []).append(k)
        elif sl_name == "V:S1_scope_shapes":
            by_slice.setdefault(f"V:S1_{records[ri]['subtag']}", []).append(k)

    slice_stats: dict[str, Any] = {}
    for sname, k_list in sorted(by_slice.items()):
        ks = np.asarray(k_list, dtype=np.int64)
        slice_stats[sname] = {
            "n": int(len(ks)),
            "acc_top1": round(float(np.mean(ok_top1[ks])), 6),
            "acc_restricted": round(float(np.mean(ok_restr[ks])), 6),
            "p_space_29473": round(float(np.mean(p_space_arr[ks])), 6),
            "top1_is_space_29473_rate": round(float(np.mean(pred_top1[ks] == space_tid)), 6),
        }

    def _agg(cells: tuple[str, ...], key: str) -> float | None:
        if all(c in slice_stats for c in cells):
            return round(float(np.mean([slice_stats[c][key] for c in cells])), 6)
        return None

    aggs = {
        "WEAK8_top1": _agg(m7g1.WEAK8_CELLS, "acc_top1"),
        "WEAK8_restricted": _agg(m7g1.WEAK8_CELLS, "acc_restricted"),
        "table_rows_2_top1": _agg(("s3a:table_rows_not_recent", "s3a:table_rows_recent"), "acc_top1"),
        "table_rows_2_restricted": _agg(("s3a:table_rows_not_recent", "s3a:table_rows_recent"), "acc_restricted"),
        "V_ALL_7_top1": _agg(ITEM_V_7_CELLS, "acc_top1"),
        "V_ALL_7_restricted": _agg(ITEM_V_7_CELLS, "acc_restricted"),
        "V_T1_T2_top1": _agg(("V:T1_table_near", "V:T2_table_markdown"), "acc_top1"),
        "V_T1_T2_restricted": _agg(("V:T1_table_near", "V:T2_table_markdown"), "acc_restricted"),
    }
    return {"slices": slice_stats, "aggregates": aggs, "by_slice_local_idxs": by_slice}, ok_top1


def eval_bf16_arm_with_hits(
    model: Any,
    lm: Any,
    W_lm: Any,
    records: list[dict[str, Any]],
    pri_eval_idxs: list[int],
    raw_eval_idxs: list[int],
    wt2_eval_raw: list[list[int]],
    wt2_eval_bos: list[list[int]],
    chat50_ids: list[list[int]],
    untouched_chat50_replies: list[list[int]],
    tok_info: dict[str, Any],
    dev: Any,
) -> tuple[dict[str, Any], dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Full bf16 checkpoint eval returning (summary_dict, pri_hits_by_metric, raw_hits_by_metric)."""
    sp_tid = int(tok_info["space_29473_tid"])

    res_pri, ok_pri = eval_bulk_with_item_hits(lm, W_lm, records, pri_eval_idxs, "ids_pri_space", sp_tid, dev, batch_size=32)
    res_raw, ok_raw = eval_bulk_with_item_hits(lm, W_lm, records, raw_eval_idxs, "ids_raw", sp_tid, dev, batch_size=32)
    wt2_raw = float(gp_mod.eval_wt2_nll_gemma(lm, W_lm, None, wt2_eval_raw, 64))
    wt2_bos = float(gp_mod.eval_wt2_nll_gemma(lm, W_lm, None, wt2_eval_bos, 64))

    reps, rep_sha, rep_stats = m7p.batch_greedy_generate_mistral(model, chat50_ids, max_new_tokens=48, batch_size=10, dev=dev)
    n_id = sum(1 for a, b in zip(untouched_chat50_replies, reps) if a == b)
    tok_eq = sum(sum(1 for x, y in zip(a, b) if x == y) for a, b in zip(untouched_chat50_replies, reps))
    tok_tot = sum(max(len(a), len(b)) for a, b in zip(untouched_chat50_replies, reps))

    sl_p = res_pri["slices"]
    sl_r = res_raw["slices"]
    bs_p = res_pri["by_slice_local_idxs"]
    bs_r = res_raw["by_slice_local_idxs"]
    # Self-verify equal N=160 per cell so pooled item bootstrap == equal-cell mean!
    assert all(len(bs_p[c]) == 160 for c in (*m7g1.WEAK8_CELLS, *ITEM_V_7_CELLS))
    assert all(len(bs_r[c]) == 160 for c in (*m7g1.WEAK8_CELLS, *ITEM_V_7_CELLS))

    def _extract_hits(ok_vec: np.ndarray, bs: dict[str, list[int]], metrics: tuple[str, ...]) -> dict[str, np.ndarray]:
        out: dict[str, np.ndarray] = {}
        for m in metrics:
            if m == "WEAK8":
                idxs = [k for c in m7g1.WEAK8_CELLS for k in bs[c]]
            elif m == "table_rows_2":
                idxs = [k for c in ("s3a:table_rows_not_recent", "s3a:table_rows_recent") for k in bs[c]]
            elif m == "V_ALL_7":
                idxs = [k for c in ITEM_V_7_CELLS for k in bs[c]]
            elif m == "V_T1_T2":
                idxs = [k for c in ("V:T1_table_near", "V:T2_table_markdown") for k in bs[c]]
            else:
                idxs = bs[m]
            out[m] = ok_vec[np.asarray(idxs, dtype=np.int64)].copy()
        return out

    pri_hits = _extract_hits(ok_pri, bs_p, KEY_BOOT_PRI_METRICS)
    raw_hits = _extract_hits(ok_raw, bs_r, KEY_BOOT_RAW_METRICS)

    cost_summary = {
        fam: {suf: sl_p[f"c2:{fam}:{suf}"]["acc_top1"] for suf in ("A", "B", "A2", "A3") if f"c2:{fam}:{suf}" in sl_p}
        for fam in gc_mod.FAMILIES_12
    }
    max_p_29473_pri = max(float(v["p_space_29473"]) for v in sl_p.values())
    max_t1_29473_pri = max(float(v["top1_is_space_29473_rate"]) for v in sl_p.values())

    summary = {
        "pri_aggregates": res_pri["aggregates"],
        "raw_aggregates": res_raw["aggregates"],
        "guard1_post_edit_pri": {
            "max_cell_p_space_29473": round(max_p_29473_pri, 6),
            "max_cell_top1_is_space_29473_rate": round(max_t1_29473_pri, 6),
        },
        "key_cells_pri": {
            c: sl_p[c]["acc_top1"]
            for c in (
                *m7g1.WEAK8_CELLS,
                "V:T1_table_near", "V:T2_table_markdown", "V:T3_table_csv", "V:K1_kv_set_log",
                "V:S1_scope_shapes", "V:S1_nested_before", "V:S1_nested_after", "V:S1_loop_before", "V:S1_loop_after",
                "V:S2_scope_contrast", "V:S2_global", "V:S2_no_global", "V:S3_scope_return",
                "c2:alias_chain:B", "c2:compute_inc:A", "c2:compute_inc:B", "c2:func_arg_binding:B",
                "c2:entity_in_box:B", "c2:var_shadowing:B", "c2:latest_status:B", "c2:instruction_override:B",
                "c2:list_indexing:B",
            )
            if c in sl_p
        },
        "key_cells_raw": {
            c: sl_r[c]["acc_top1"]
            for c in (
                *m7g1.WEAK8_CELLS,
                "V:T1_table_near", "V:T2_table_markdown", "V:T3_table_csv", "V:K1_kv_set_log",
                "V:S1_scope_shapes", "V:S2_global", "V:S2_no_global", "V:S3_scope_return",
            )
            if c in sl_r
        },
        "cost_families_12_pri": cost_summary,
        "wt2_fp32_nll_raw": round(wt2_raw, 6),
        "wt2_fp32_nll_with_bos": round(wt2_bos, 6),
        "bf16_greedy_chat50": {
            "n_identical_of_50": n_id,
            "id48_rate": round(n_id / 50.0, 5),
            "tok_match_rate": round(tok_eq / max(1, tok_tot), 5),
            "replies_sha256": rep_sha,
            "mean_reply_len": rep_stats["mean_reply_len"],
        },
    }
    return summary, pri_hits, raw_hits


# ---------------------------------------------------------------------------
# Reusable Single-Seed Training Helper
# ---------------------------------------------------------------------------
def train_one_seed_qrow(
    lm: Any,
    W_lm: Any,
    heads: tuple[tuple[int, int], ...],
    layers: tuple[int, ...],
    A_mix_cpu_f32: dict[int, Any],
    G_mix_cpu_f32: dict[tuple[int, int], Any],
    A_parts_cpu_f32: dict[str, dict[int, Any]],
    G_parts_cpu_f32: dict[str, dict[tuple[int, int], Any]],
    tr_ids: list[list[int]],
    tr_ans: list[int],
    seed: int,
    rng_seed: int,
    ckpt_500_path: Path,
    ckpt_1000_path: Path,
    arm_tag: str,
    dev: Any,
    run_grad_parity: bool = False,
) -> tuple[dict[tuple[int, int], Any], dict[tuple[int, int], Any], dict[str, Any]]:
    import torch
    import torch.nn.functional as F

    A_mix_gpu = {li: A_mix_cpu_f32[li].to(dev) for li in layers}
    G_mix_gpu = {lh: G_mix_cpu_f32[lh].to(dev) for lh in heads}

    n_tr = len(tr_ids)
    torch.manual_seed(rng_seed)
    rng = np.random.default_rng(rng_seed)
    lk_perm = rng.permutation(n_tr)
    lk_ptr = 0

    train_hist: list[dict[str, Any]] = []
    dq_500: dict[tuple[int, int], Any] = {}
    dq_1000: dict[tuple[int, int], Any] = {}
    max_gdiff = 0.0
    t_tr0 = time.time()
    torch.cuda.reset_peak_memory_stats(dev)

    with m7p.sparse_mistral_qrow_patch(lm, heads, dev) as sp:
        assert sum(int(p.numel()) for p in sp["params"]) == m7p.EXPECTED_M7_WOV7_PARAMS
        if run_grad_parity:
            h_p0, cos0, sin0, ok0, lp0 = m7p._mistral_prefix_to_layer(lm, tr_ids[:2], m7p.START_LAYER_M7, dev)
            with torch.inference_mode():
                sp["enabled"] = False
                o0 = m7p._mistral_forward_from_layer(lm, h_p0, cos0, sin0, ok0, m7p.START_LAYER_M7, use_checkpoint=False)
                sp["enabled"] = True
                o1 = m7p._mistral_forward_from_layer(lm, h_p0, cos0, sin0, ok0, m7p.START_LAYER_M7, use_checkpoint=False)
                assert float((o1 - o0).abs().max().item()) == 0.0
            ans0 = torch.tensor(tr_ans[:2], dtype=torch.long, device=dev)
            o_nc = m7p._mistral_forward_from_layer(lm, h_p0, cos0, sin0, ok0, m7p.START_LAYER_M7, use_checkpoint=False)
            l_nc = F.cross_entropy(F.linear(o_nc[torch.arange(2, device=dev), lp0, :].to(W_lm.dtype), W_lm).float(), ans0)
            g_nc = torch.autograd.grad(l_nc, sp["params"])
            o_ck = m7p._mistral_forward_from_layer(lm, h_p0, cos0, sin0, ok0, m7p.START_LAYER_M7, use_checkpoint=True)
            l_ck = F.cross_entropy(F.linear(o_ck[torch.arange(2, device=dev), lp0, :].to(W_lm.dtype), W_lm).float(), ans0)
            g_ck = torch.autograd.grad(l_ck, sp["params"])
            max_gdiff = max(float((a - b).abs().max().item()) for a, b in zip(g_nc, g_ck))
            assert all(float(g.abs().max().item()) > 0.0 for g in g_ck) and max_gdiff <= 1e-4, max_gdiff
            del h_p0, cos0, sin0, ok0, lp0, o0, o1, ans0, o_nc, l_nc, g_nc, o_ck, l_ck, g_ck

        opt = torch.optim.AdamW(sp["params"], lr=LR_OPT_A, weight_decay=m7p.PILOT_WEIGHT_DECAY)
        for step in range(1, STEPS_OPT_A + 1):
            cur_lr = m7lr15.cosine_lr_custom(step, STEPS_OPT_A, LR_OPT_A, m7lr15.LR15_WARMUP, m7lr15.LR15_COSINE_MIN_MULT)
            for pg in opt.param_groups:
                pg["lr"] = cur_lr
            opt.zero_grad(set_to_none=True)
            s_ce = 0.0
            for _ga in range(m7p.PILOT_GRAD_ACCUM):
                if lk_ptr + m7p.PILOT_LOOKUP_MB > n_tr:
                    lk_perm = rng.permutation(n_tr)
                    lk_ptr = 0
                bi = lk_perm[lk_ptr : lk_ptr + m7p.PILOT_LOOKUP_MB].tolist()
                lk_ptr += m7p.PILOT_LOOKUP_MB
                seqs_b = [tr_ids[g] for g in bi]
                ans_b = torch.tensor([tr_ans[g] for g in bi], dtype=torch.long, device=dev)
                h_pref, cos_b, sin_b, ok_b, lp_b = m7p._mistral_prefix_to_layer(lm, seqs_b, m7p.START_LAYER_M7, dev)
                h_out = m7p._mistral_forward_from_layer(lm, h_pref, cos_b, sin_b, ok_b, m7p.START_LAYER_M7, use_checkpoint=True)
                hr = h_out[torch.arange(m7p.PILOT_LOOKUP_MB, device=dev), lp_b, :]
                lg = F.linear(hr.to(W_lm.dtype), W_lm).float()
                l_ce = F.cross_entropy(lg, ans_b)
                s_ce += float(l_ce.item()) / float(m7p.PILOT_GRAD_ACCUM)
                (l_ce / float(m7p.PILOT_GRAD_ACCUM)).backward()
                del h_pref, cos_b, sin_b, ok_b, lp_b, h_out, hr, lg, l_ce, ans_b

            fpen = torch.zeros((), dtype=torch.float32, device=dev)
            for lh in heads:
                fpen = fpen + m7p.kfac_quad_penalty(sp["dq"][lh], G_mix_gpu[lh], A_mix_gpu[lh[0]])
            fpen_pre = float(fpen.item())
            (MU_OPT_A * fpen).backward()
            del fpen

            gnorm = float(torch.nn.utils.clip_grad_norm_(sp["params"], m7p.PILOT_GRAD_CLIP).item())
            assert math.isfinite(s_ce) and math.isfinite(fpen_pre) and math.isfinite(gnorm)
            opt.step()

            if step in (1, 100, 500, 1000):
                dq_cur = {lh: sp["dq"][lh].detach().to(torch.float32).cpu().clone() for lh in heads}
                bd = m7p.eval_kfac_breakdown(dq_cur, A_mix_cpu_f32, G_mix_cpu_f32, A_parts_cpu_f32, G_parts_cpu_f32, heads)
                train_hist.append(
                    {
                        "step": step,
                        "lr": round(cur_lr, 7),
                        "loss_ce": round(s_ce, 5),
                        "mu_times_fpen_pre": round(MU_OPT_A * fpen_pre, 5),
                        "grad_norm": round(gnorm, 3),
                        "delta_l2": bd["delta_l2"],
                        "fpen_mixed_total": bd["fpen_mixed_total"],
                        "fpen_by_part_raw": bd["fpen_by_part_raw"],
                    }
                )
                print(
                    f"    [{arm_tag} s{seed} step {step:4d}] ce={s_ce:.4f} mu*fp={MU_OPT_A*fpen_pre:.4f} "
                    f"fp_mix={bd['fpen_mixed_total']:.2e} ||dQ||={bd['delta_l2']:.3f} gnorm={gnorm:.1f}",
                    flush=True,
                )
            if step == EARLY_STEP_OPT_A:
                dq_500 = {lh: sp["dq"][lh].detach().to(torch.float32).cpu().clone() for lh in heads}
                old_s2.atomic_torch_save(
                    ckpt_500_path,
                    {"dq": {f"{l}:{h}": v for (l, h), v in dq_500.items()}, "heads": [[l, h] for l, h in heads], "step": 500, "seed": seed, "lr": LR_OPT_A, "arm": arm_tag},
                )
            if step == STEPS_OPT_A:
                dq_1000 = {lh: sp["dq"][lh].detach().to(torch.float32).cpu().clone() for lh in heads}
                old_s2.atomic_torch_save(
                    ckpt_1000_path,
                    {"dq": {f"{l}:{h}": v for (l, h), v in dq_1000.items()}, "heads": [[l, h] for l, h in heads], "step": 1000, "seed": seed, "lr": LR_OPT_A, "arm": arm_tag, "history": train_hist},
                )

    peak_gb = round(float(torch.cuda.max_memory_allocated(dev) / (1024.0**3)), 2)
    el_sec = round(time.time() - t_tr0, 2)
    del sp, opt, A_mix_gpu, G_mix_gpu
    gc.collect()
    torch.cuda.empty_cache()

    meta = {
        "seed": seed,
        "rng_seed": rng_seed,
        "reused_saved_ckpt": False,
        "grad_ckpt_max_diff": float(f"{max_gdiff:.4e}") if run_grad_parity else None,
        "train_peak_vram_gb": peak_gb,
        "train_elapsed_sec": el_sec,
        "step500_ckpt_sha256": old_s2.sha256_file(ckpt_500_path),
        "step1000_ckpt_sha256": old_s2.sha256_file(ckpt_1000_path),
        "history": train_hist,
    }
    return dq_500, dq_1000, meta


def try_resume_seed_ckpts(
    ckpt_500_path: Path,
    ckpt_1000_path: Path,
    heads: tuple[tuple[int, int], ...],
    seed: int,
    rng_seed: int,
    arm_tag: str,
) -> tuple[dict[tuple[int, int], Any], dict[tuple[int, int], Any], dict[str, Any]] | None:
    """Resume completed seed checkpoints safely without overwriting or retraining if valid."""
    if not (ckpt_500_path.is_file() and ckpt_1000_path.is_file()):
        return None
    import torch

    p5 = torch.load(ckpt_500_path, map_location="cpu", weights_only=False)
    p10 = torch.load(ckpt_1000_path, map_location="cpu", weights_only=False)
    for pl, exp_step in ((p5, 500), (p10, 1000)):
        assert pl.get("arm") == arm_tag and int(pl.get("seed", -1)) == seed and int(pl.get("step", -1)) == exp_step, pl
        assert abs(float(pl.get("lr", -1.0)) - LR_OPT_A) <= 1e-12
        assert [tuple(int(x) for x in pair) for pair in pl["heads"]] == list(heads)
    dq5 = m7lr15.load_saved_dq_ckpt(ckpt_500_path, heads)
    dq10 = m7lr15.load_saved_dq_ckpt(ckpt_1000_path, heads)
    meta = {
        "seed": seed,
        "rng_seed": rng_seed,
        "reused_saved_ckpt": True,
        "step500_ckpt_sha256": old_s2.sha256_file(ckpt_500_path),
        "step1000_ckpt_sha256": old_s2.sha256_file(ckpt_1000_path),
        "history": p10.get("history", []),
    }
    return dq5, dq10, meta


# ---------------------------------------------------------------------------
# Unit Tests (--mode self_test, CPU-only)
# ---------------------------------------------------------------------------
def _unit_test_bootstrap_and_kl_math() -> None:
    import torch
    import torch.nn.functional as F

    # 1. Verify strict 1e-12 excludes_0 rule on zero & 1e-18 floating-point residue!
    a_eq = np.ones((3, 40), dtype=np.float64)
    b_eq = np.ones((3, 40), dtype=np.float64)
    r_eq = paired_item_bootstrap_diff(a_eq, b_eq, boot_seed=123, n_reps=1000)
    assert r_eq["diff"] == 0.0 and not r_eq["excludes_0"]

    a_eps = np.ones((3, 40), dtype=np.float64) + 1e-18
    r_eps = paired_item_bootstrap_diff(a_eps, b_eq, boot_seed=123, n_reps=1000)
    assert not r_eps["excludes_0"], r_eps

    a_hi = np.ones((3, 40), dtype=np.float64)
    b_lo = np.zeros((3, 40), dtype=np.float64)
    r_hi = paired_item_bootstrap_diff(a_hi, b_lo, boot_seed=123, n_reps=1000)
    assert r_hi["diff"] == 1.0 and r_hi["excludes_0"]

    # 2. Verify prompt-paired KL bootstrap math + JSON-safe None when kl_b == 0 (allow_nan=False!)
    rng = np.random.default_rng(456)
    tc = rng.integers(10, 33, size=(50,)).astype(np.float64)
    sa = tc[None, :] * (5e-5 + 1e-6 * rng.standard_normal((3, 50)))
    sb = tc[None, :] * (1e-4 + 1e-6 * rng.standard_normal((3, 50)))
    rk = paired_prompt_kl_bootstrap(sa, sb, tc, boot_seed=789, n_reps=1000)
    assert rk["excludes_0"] and 0.45 < rk["ratio_a_over_b"] < 0.55
    json.dumps(rk, allow_nan=False)

    rk_zero = paired_prompt_kl_bootstrap(sa, np.zeros_like(sa), tc, boot_seed=789, n_reps=1000)
    assert rk_zero["ratio_a_over_b"] is None and rk_zero["ratio_ci95_lo"] is None and rk_zero["ratio_ci95_hi"] is None
    json.dumps(rk_zero, allow_nan=False)

    # 3. Verify chunked per-token KL, top-32 KL, & argmax parity vs c50_mod.fp32_kl_and_argmax_from_hidden!
    h0 = torch.tensor(rng.standard_normal((24, 32)), dtype=torch.float32)
    ht = h0 + 0.05 * torch.tensor(rng.standard_normal((24, 32)), dtype=torch.float32)
    W = torch.tensor(rng.standard_normal((64, 32)), dtype=torch.float32)
    r_ref = c50_mod.fp32_kl_and_argmax_from_hidden(h0, ht, W, softcap=None, chunk=8)
    kl_v = np.empty(24, dtype=np.float64)
    k32_sum = 0.0
    a0_l: list[int] = []
    at_l: list[int] = []
    for st in range(0, 24, 8):
        l0 = F.linear(h0[st : st + 8], W).to(torch.float64)
        lt = F.linear(ht[st : st + 8], W).to(torch.float64)
        lp0 = F.log_softmax(l0, dim=-1)
        lpt = F.log_softmax(lt, dim=-1)
        kl_v[st : st + 8] = (lp0.exp() * (lp0 - lpt)).sum(dim=-1).clamp_min(0.0).numpy()
        tidx = torch.topk(l0, k=32, dim=-1).indices
        lp0_k = F.log_softmax(torch.gather(l0, -1, tidx), dim=-1)
        lpt_k = F.log_softmax(torch.gather(lt, -1, tidx), dim=-1)
        k32_sum += float((lp0_k.exp() * (lp0_k - lpt_k)).sum(dim=-1).clamp_min(0.0).sum().item())
        a0_l.extend(l0.argmax(dim=-1).tolist())
        at_l.extend(lt.argmax(dim=-1).tolist())
    assert abs(float(kl_v.mean()) - float(r_ref["mean_kl_full_vocab"])) <= 1e-14
    assert abs(k32_sum / 24.0 - float(r_ref["mean_kl_top32"])) <= 1e-14
    assert a0_l == r_ref["arg0"] and at_l == r_ref["argt"]


def run_self_test() -> None:
    _unit_test_bootstrap_and_kl_math()
    w3s_mod.assert_gpu_power_cap_le_300w(300.01)

    pilot_dir = m7p.default_ckpt_dir()
    wov_kf = pilot_dir / "kfac_m7_wov7_bigchat_1024.pt"
    s101_500 = pilot_dir / "m7_wov7_s101_lr15_step500.pt"
    s101_1000 = pilot_dir / "m7_wov7_s101_lr15_step1000.pt"
    ref_lr15_p = m7lr15.default_report_path()
    ref_3e4_p = m7p.default_report_path()
    assert wov_kf.is_file() and s101_500.is_file() and s101_1000.is_file() and ref_lr15_p.is_file() and ref_3e4_p.is_file()
    assert old_s2.sha256_file(wov_kf) == EXPECTED_WOV7_KFAC_SHA
    assert old_s2.sha256_file(s101_500) == EXPECTED_WOV7_S101_500_SHA
    assert old_s2.sha256_file(s101_1000) == EXPECTED_WOV7_S101_1000_SHA

    # Confirm M7_CTRL7 matches the locked 5-bar verified list & ref_3e4/ref_lr15 keys read by run_all()!
    ref_lr15 = json.loads(ref_lr15_p.read_text(encoding="utf-8"))
    ref_3e4 = json.loads(ref_3e4_p.read_text(encoding="utf-8"))
    locked_ctrl = ref_lr15["free_addition_b_live_ctrl7_5bar_audit"]["locked_m7_ctrl7_heads"]
    assert locked_ctrl == [f"L{l}H{h}" for l, h in M7_CTRL7_HEADS], (locked_ctrl, M7_CTRL7_HEADS)
    assert "M7_WOV7_lr15_step1000" in ref_lr15["bf16_evals"] and "M7_WOV7_lr15_step1000" in ref_lr15["fp32_stream_kl_evals"]
    assert "replies_tok_ids_sha256" in ref_3e4["datasets_and_kfac"]["kd_fresh_gen_stats"]
    assert "replies_tok_ids_sha256" in ref_3e4["datasets_and_kfac"]["dolly_gen_stats"]

    rep_path = default_report_path()
    assert "paper" not in rep_path.resolve().parts, "HARD_BLOCK: zero paper/ writes allowed!"
    kv14_mod._assert_no_privacy_leak(Path(__file__).read_text(encoding="utf-8"), "self_script")
    print(
        f"SELF_TEST_OK: Item M7-G2 (Option A, 3-seed M7_WOV7 vs M7_CTRL7={[f'L{l}H{h}' for l, h in M7_CTRL7_HEADS]}) | "
        f"reused K-FAC & s101 LR=1.5e-4 SHAs exact | 1468ad5 5-bar CTRL7 parity exact | bootstrap & fp32 KL unit tests OK | "
        f"power cap <= 300 W | privacy clean.",
        flush=True,
    )


# ---------------------------------------------------------------------------
# Main GPU Run (~64 min)
# ---------------------------------------------------------------------------
def run_all() -> None:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    t0 = time.time()
    assert platform.system() == "Linux", "HARD_BLOCK: runs on Linux CUDA host!"
    assert torch.cuda.is_available()
    pwr_cap = w3s_mod.assert_gpu_power_cap_le_300w(300.01)

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    assert not torch.backends.cuda.matmul.allow_tf32 and not torch.backends.cudnn.allow_tf32

    rep_path = default_report_path()
    assert "paper" not in rep_path.resolve().parts, "HARD_BLOCK: zero paper/ writes allowed!"
    rep_path.parent.mkdir(parents=True, exist_ok=True)
    opt_dir = default_opt_a_ckpt_dir()
    opt_dir.mkdir(parents=True, exist_ok=True)
    pilot_dir = m7p.default_ckpt_dir()

    wov_kf_p = pilot_dir / "kfac_m7_wov7_bigchat_1024.pt"
    s101_500_p = pilot_dir / "m7_wov7_s101_lr15_step500.pt"
    s101_1000_p = pilot_dir / "m7_wov7_s101_lr15_step1000.pt"
    assert old_s2.sha256_file(wov_kf_p) == EXPECTED_WOV7_KFAC_SHA
    assert old_s2.sha256_file(s101_500_p) == EXPECTED_WOV7_S101_500_SHA
    assert old_s2.sha256_file(s101_1000_p) == EXPECTED_WOV7_S101_1000_SHA

    ref_lr15 = json.loads(m7lr15.default_report_path().read_text(encoding="utf-8"))
    assert ref_lr15["free_addition_b_live_ctrl7_5bar_audit"]["locked_m7_ctrl7_heads"] == [f"L{l}H{h}" for l, h in M7_CTRL7_HEADS]
    ref_3e4 = json.loads(m7p.default_report_path().read_text(encoding="utf-8"))
    exp_kd_sha = ref_3e4["datasets_and_kfac"]["kd_fresh_gen_stats"]["replies_tok_ids_sha256"]
    exp_dolly_sha = ref_3e4["datasets_and_kfac"]["dolly_gen_stats"]["replies_tok_ids_sha256"]

    snap = m7g1.mistral_snapshot_dir()
    mtok = AutoTokenizer.from_pretrained(str(snap), local_files_only=True)
    tok_info = m7g1.verify_mistral_tokenizer_hygiene(mtok)

    print("[M7-G2 Opt-A] Building CPU datasets (Mix A 9,600 + 14 X_struct + Dolly-1,024 + WT2 + chat50 + KD fresh)...", flush=True)
    cpu = m7p.build_all_option_c_cpu_inputs(mtok, tok_info)
    pri_eval_idxs = [i for c in m7p.EVAL_PRI_CELLS for i in cpu["slice_indices"][c]]
    raw_eval_idxs = [i for c in m7p.EVAL_RAW_CELLS for i in cpu["slice_indices"][c]]

    print(f"[M7-G2 Opt-A] Loading {m7g1.MODEL_ID_MISTRAL} (bf16, sdpa, pwr_cap={pwr_cap:.1f}W)...", flush=True)
    dev = torch.device("cuda")
    model = AutoModelForCausalLM.from_pretrained(
        str(snap), dtype=torch.bfloat16, local_files_only=True, attn_implementation="sdpa"
    ).to(dev)
    for p in model.parameters():
        p.requires_grad_(False)
    del p
    model.eval()
    lm = model.model
    W_lm = model.lm_head.weight.detach()
    hd = m7g1.MISTRAL_HEAD_DIM

    orig_q_wov7 = {
        (li, hi): lm.layers[li].self_attn.q_proj.weight.detach()[hi * hd : (hi + 1) * hd, :].cpu().clone()
        for (li, hi) in M7_WOV7_HEADS
    }
    orig_q_ctrl7 = {
        (li, hi): lm.layers[li].self_attn.q_proj.weight.detach()[hi * hd : (hi + 1) * hd, :].cpu().clone()
        for (li, hi) in M7_CTRL7_HEADS
    }

    # ---- 1. UNTOUCHED GREEDY REFS (Verify exact SHA match to 7a00847!) ----
    tg0 = time.time()
    print("[M7-G2 Opt-A] Generating untouched greedy 48-tok refs (chat50, KD fresh, Dolly-1,024)...", flush=True)
    chat50_reps, chat50_rep_sha, _ = m7p.batch_greedy_generate_mistral(model, cpu["chat50_ids"], 48, 10, dev)
    assert chat50_rep_sha == m7p.EXPECTED_M7_CHAT50_SHA
    kd_reps, kd_rep_sha, _ = m7p.batch_greedy_generate_mistral(model, cpu["kd_fresh_ids"], 48, 20, dev)
    assert kd_rep_sha == exp_kd_sha

    ctrl_kf_p = opt_dir / "kfac_m7_ctrl7_bigchat_1024.pt"
    if not ctrl_kf_p.is_file():
        dolly_reps, dolly_rep_sha, _ = m7p.batch_greedy_generate_mistral(model, cpu["dolly_prompt_ids"], 48, 32, dev)
        assert dolly_rep_sha == exp_dolly_sha, (dolly_rep_sha, exp_dolly_sha)
    else:
        dolly_reps = None
        dolly_rep_sha = exp_dolly_sha

    chat50_full = [p + r for p, r in zip(cpu["chat50_ids"], chat50_reps)]
    chat50_plens = [len(p) for p in cpu["chat50_ids"]]
    kd_full = [p + r for p, r in zip(cpu["kd_fresh_ids"], kd_reps)]
    kd_plens = [len(p) for p in cpu["kd_fresh_ids"]]
    print(f"  [GEN OK in {time.time()-tg0:.1f}s] chat50={chat50_rep_sha[:12]} KD={kd_rep_sha[:12]} Dolly={dolly_rep_sha[:12]}", flush=True)

    # ---- 2. LOAD CACHED M7_WOV7 K-FAC & BUILD/LOAD M7_CTRL7 K-FAC (Assert < 1e-5 A_mix parity!) ----
    wov_blob = torch.load(wov_kf_p, map_location="cpu", weights_only=False)
    A_wov_mix = {int(k): v.to(torch.float32) for k, v in wov_blob["A_mix"].items()}
    G_wov_mix = {tuple(int(x) for x in k): v.to(torch.float32) for k, v in wov_blob["G_mix"].items()}
    A_wov_parts = {p: {int(k): v.to(torch.float32) for k, v in d.items()} for p, d in wov_blob["A_parts"].items()}
    G_wov_parts = {p: {tuple(int(x) for x in k): v.to(torch.float32) for k, v in d.items()} for p, d in wov_blob["G_parts"].items()}
    del wov_blob

    if not ctrl_kf_p.is_file():
        tk0 = time.time()
        print("[M7-G2 Opt-A] Accumulating native Mistral K-FAC for M7_CTRL7 (WT2 + Dolly-1,024 + 14 X_struct, MC=2)...", flush=True)
        dolly_full = [p + r for p, r in zip(cpu["dolly_prompt_ids"], dolly_reps)]
        dolly_plens = [len(p) for p in cpu["dolly_prompt_ids"]]
        dolly_order = sorted(range(len(dolly_full)), key=lambda i: len(dolly_full[i]))
        dolly_full_sorted = [dolly_full[i] for i in dolly_order]
        dolly_plens_sorted = [dolly_plens[i] for i in dolly_order]

        def _sel_wt2(_st: int, b_seqs: list[list[int]]) -> tuple[list[int], list[int]]:
            sb, sp = [], []
            for j, s in enumerate(b_seqs):
                for pt in sorted(set(np.linspace(4, len(s) - 2, y2g_mod.tb_mod.WT2_FISHER_POS_PER, dtype=int).tolist())):
                    sb.append(j)
                    sp.append(int(pt))
            return sb, sp

        def _sel_dolly_sorted(st: int, b_seqs: list[list[int]]) -> tuple[list[int], list[int]]:
            sb, sp = [], []
            for j, s in enumerate(b_seqs):
                pl = dolly_plens_sorted[st + j]
                lo, hi_p = max(1, pl - 1), len(s) - 2
                if hi_p >= lo:
                    k_take = min(w3_mod.CHAT_W3_POS_PER, hi_p - lo + 1)
                    for pt in sorted(set(np.linspace(lo, hi_p, k_take, dtype=int).tolist())):
                        sb.append(j)
                        sp.append(int(pt))
            return sb, sp

        def _sel_xstruct(_st: int, b_seqs: list[list[int]]) -> tuple[list[int], list[int]]:
            return list(range(len(b_seqs))), [len(s) - 1 for s in b_seqs]

        gen_kf = torch.Generator(device=dev).manual_seed(m7p.SEED_M7_KFAC_MC)
        torch.cuda.reset_peak_memory_stats(dev)
        A_wt2, G_wt2, pos_wt2, _ = m7p.accumulate_mistral_kfac_part(
            lm, W_lm, cpu["wt2_fisher_chunks"], _sel_wt2, M7_CTRL7_HEADS, m7p.M7_WOV7_LAYERS, m7p.START_LAYER_M7, m7p.KFAC_MC_SAMPLES, gen_kf, dev, batch_size=4
        )
        A_xs, G_xs, pos_xs, _ = m7p.accumulate_mistral_kfac_part(
            lm, W_lm, cpu["xs_ids"], _sel_xstruct, M7_CTRL7_HEADS, m7p.M7_WOV7_LAYERS, m7p.START_LAYER_M7, m7p.KFAC_MC_SAMPLES, gen_kf, dev, batch_size=8
        )
        A_ch, G_ch, pos_ch, _ = m7p.accumulate_mistral_kfac_part(
            lm, W_lm, dolly_full_sorted, _sel_dolly_sorted, M7_CTRL7_HEADS, m7p.M7_WOV7_LAYERS, m7p.START_LAYER_M7, m7p.KFAC_MC_SAMPLES, gen_kf, dev, batch_size=4
        )
        ctrl_kf_vram = round(float(torch.cuda.max_memory_allocated(dev) / (1024.0**3)), 2)
        assert pos_wt2 == 1024 and pos_xs == 1120 and pos_ch >= 10000

        A_parts_f64 = {"wt2": A_wt2, "chat": A_ch, "xstruct": A_xs}
        G_parts_f64 = {"wt2": G_wt2, "chat": G_ch, "xstruct": G_xs}
        A_mix_f64 = {
            li: 0.5 * (sum(m7p.KFAC_PART_WEIGHTS[p] * A_parts_f64[p][li] for p in m7p.KFAC_PARTS) + sum(m7p.KFAC_PART_WEIGHTS[p] * A_parts_f64[p][li] for p in m7p.KFAC_PARTS).t())
            for li in m7p.M7_WOV7_LAYERS
        }
        G_mix_f64 = {
            lh: 0.5 * (sum(m7p.KFAC_PART_WEIGHTS[p] * G_parts_f64[p][lh] for p in m7p.KFAC_PARTS) + sum(m7p.KFAC_PART_WEIGHTS[p] * G_parts_f64[p][lh] for p in m7p.KFAC_PARTS).t())
            for lh in M7_CTRL7_HEADS
        }
        A_ctrl_mix = {li: A_mix_f64[li].to(torch.float32) for li in m7p.M7_WOV7_LAYERS}
        G_ctrl_mix = {lh: G_mix_f64[lh].to(torch.float32) for lh in M7_CTRL7_HEADS}
        A_ctrl_parts = {p: {li: A_parts_f64[p][li].to(torch.float32) for li in m7p.M7_WOV7_LAYERS} for p in m7p.KFAC_PARTS}
        G_ctrl_parts = {p: {lh: G_parts_f64[p][lh].to(torch.float32) for lh in M7_CTRL7_HEADS} for p in m7p.KFAC_PARTS}
        for lh in M7_CTRL7_HEADS:
            assert float(torch.linalg.eigvalsh(G_mix_f64[lh]).min().item()) >= -1e-10

        ctrl_kf_sec = round(time.time() - tk0, 2)
        old_s2.atomic_torch_save(
            ctrl_kf_p,
            {
                "A_mix": A_ctrl_mix,
                "G_mix": G_ctrl_mix,
                "A_parts": A_ctrl_parts,
                "G_parts": G_ctrl_parts,
                "heads": [[l, h] for l, h in M7_CTRL7_HEADS],
                "layers": list(m7p.M7_WOV7_LAYERS),
                "pos_counts": {"wt2": pos_wt2, "chat": pos_ch, "xstruct": pos_xs},
                "kfac_peak_vram_gb": ctrl_kf_vram,
                "accum_sec": ctrl_kf_sec,
            },
        )
        del A_wt2, G_wt2, A_xs, G_xs, A_ch, G_ch, A_parts_f64, G_parts_f64, A_mix_f64, G_mix_f64, dolly_full, dolly_full_sorted, dolly_reps
        gc.collect()
        torch.cuda.empty_cache()
        print(f"  [M7_CTRL7 K-FAC OK in {ctrl_kf_sec:.1f}s] peak_vram={ctrl_kf_vram:.2f} GB | pos={pos_wt2}/{pos_ch}/{pos_xs}", flush=True)
    else:
        cblob = torch.load(ctrl_kf_p, map_location="cpu", weights_only=False)
        assert [tuple(int(x) for x in pair) for pair in cblob["heads"]] == list(M7_CTRL7_HEADS)
        assert list(cblob["layers"]) == list(m7p.M7_WOV7_LAYERS)
        A_ctrl_mix = {int(k): v.to(torch.float32) for k, v in cblob["A_mix"].items()}
        G_ctrl_mix = {tuple(int(x) for x in k): v.to(torch.float32) for k, v in cblob["G_mix"].items()}
        A_ctrl_parts = {p: {int(k): v.to(torch.float32) for k, v in d.items()} for p, d in cblob["A_parts"].items()}
        G_ctrl_parts = {p: {tuple(int(x) for x in k): v.to(torch.float32) for k, v in d.items()} for p, d in cblob["G_parts"].items()}
        del cblob

    ctrl_kf_sha = old_s2.sha256_file(ctrl_kf_p)
    # Exact layer-level A_mix parity check: M7_CTRL7 shares the exact 6 layers of M7_WOV7!
    max_a_rel_diff = 0.0
    for li in m7p.M7_WOV7_LAYERS:
        rel = float((A_ctrl_mix[li] - A_wov_mix[li]).norm().item() / max(1e-12, float(A_wov_mix[li].norm().item())))
        max_a_rel_diff = max(max_a_rel_diff, rel)
    assert max_a_rel_diff < 1e-5, f"M7_CTRL7 vs M7_WOV7 A_mix layer parity fail: {max_a_rel_diff}"

    # Unit-norm curvature comparison between M7_CTRL7 and M7_WOV7
    rng_pr = np.random.default_rng(SEED_CTRL_PROBE)
    probe_ctrl = {}
    for lh in M7_CTRL7_HEADS:
        z = rng_pr.standard_normal((hd, m7g1.MISTRAL_HIDDEN_SIZE))
        z = z / np.linalg.norm(z) / math.sqrt(float(len(M7_CTRL7_HEADS)))
        probe_ctrl[lh] = torch.tensor(z, dtype=torch.float32)
    ctrl_probe_audit = m7p.eval_kfac_breakdown(probe_ctrl, A_ctrl_mix, G_ctrl_mix, A_ctrl_parts, G_ctrl_parts, M7_CTRL7_HEADS)
    print(
        f"  [K-FAC Parity OK] A_mix_max_rel_diff={max_a_rel_diff:.2e} | ctrl_kfac_sha={ctrl_kf_sha[:12]} | "
        f"unit_probe ctrl_mix={ctrl_probe_audit['fpen_mixed_total']:.3e} (xs={ctrl_probe_audit['fpen_by_part_raw']['xstruct']:.3e}, ch={ctrl_probe_audit['fpen_by_part_raw']['chat']:.3e})",
        flush=True,
    )

    # ---- 3. UNTOUCHED BASELINE EVAL (with per-item hits) ----
    print("[M7-G2 Opt-A] Evaluating UNTOUCHED Mistral baseline with per-item binary hits...", flush=True)
    eval_untouched, unt_pri_hits, unt_raw_hits = eval_bf16_arm_with_hits(
        model, lm, W_lm, cpu["records"], pri_eval_idxs, raw_eval_idxs,
        cpu["wt2_eval_raw"], cpu["wt2_eval_bos"], cpu["chat50_ids"], chat50_reps, tok_info, dev,
    )
    assert eval_untouched["bf16_greedy_chat50"]["n_identical_of_50"] == 50

    # ---- 4. TRAIN / LOAD ALL 6 RUNS (M7_WOV7 s101..s103 + M7_CTRL7 s101..s103) ----
    train_meta: dict[str, dict[str, Any]] = {"M7_WOV7": {}, "M7_CTRL7": {}}
    dqs_all: dict[str, dict[str, dict[int, dict[tuple[int, int], Any]]]] = {
        "M7_WOV7": {f"s{s}": {} for s in SEEDS},
        "M7_CTRL7": {f"s{s}": {} for s in SEEDS},
    }

    # 4a. M7_WOV7 s101: reuse exact saved 1468ad5 checkpoints!
    print("[M7-G2 Opt-A] Loading verified M7_WOV7 s101 checkpoints from 1468ad5 (exact SHA match)...", flush=True)
    dqs_all["M7_WOV7"]["s101"][500] = m7lr15.load_saved_dq_ckpt(s101_500_p, M7_WOV7_HEADS)
    dqs_all["M7_WOV7"]["s101"][1000] = m7lr15.load_saved_dq_ckpt(s101_1000_p, M7_WOV7_HEADS)
    train_meta["M7_WOV7"]["s101"] = {
        "seed": 101,
        "rng_seed": TRAIN_RNG_BY_SEED[101],
        "reused_saved_ckpt": True,
        "step500_ckpt_sha256": EXPECTED_WOV7_S101_500_SHA,
        "step1000_ckpt_sha256": EXPECTED_WOV7_S101_1000_SHA,
    }

    # 4b. Train or resume M7_WOV7 s102 & s103
    for s in (102, 103):
        c500 = opt_dir / f"m7_wov7_s{s}_lr15_step500.pt"
        c1000 = opt_dir / f"m7_wov7_s{s}_lr15_step1000.pt"
        resumed = try_resume_seed_ckpts(c500, c1000, M7_WOV7_HEADS, s, TRAIN_RNG_BY_SEED[s], "M7_WOV7")
        if resumed is not None:
            print(f"[M7-G2 Opt-A] Resuming verified M7_WOV7 s{s} checkpoints from disk...", flush=True)
            d5, d10, tm = resumed
        else:
            print(f"[M7-G2 Opt-A] Training M7_WOV7 s{s} (lr={LR_OPT_A:.1e}, mu={MU_OPT_A}, {STEPS_OPT_A} steps)...", flush=True)
            d5, d10, tm = train_one_seed_qrow(
                lm, W_lm, M7_WOV7_HEADS, m7p.M7_WOV7_LAYERS, A_wov_mix, G_wov_mix, A_wov_parts, G_wov_parts,
                cpu["tr_ids"], cpu["tr_ans"], s, TRAIN_RNG_BY_SEED[s], c500, c1000, "M7_WOV7", dev, run_grad_parity=(s == 102),
            )
        dqs_all["M7_WOV7"][f"s{s}"][500] = d5
        dqs_all["M7_WOV7"][f"s{s}"][1000] = d10
        train_meta["M7_WOV7"][f"s{s}"] = tm
    del A_wov_mix, G_wov_mix, A_wov_parts, G_wov_parts
    gc.collect()

    # 4c. Train or resume matched M7_CTRL7 s101, s102, s103
    for s in SEEDS:
        c500 = opt_dir / f"m7_ctrl7_s{s}_lr15_step500.pt"
        c1000 = opt_dir / f"m7_ctrl7_s{s}_lr15_step1000.pt"
        resumed = try_resume_seed_ckpts(c500, c1000, M7_CTRL7_HEADS, s, TRAIN_RNG_BY_SEED[s], "M7_CTRL7")
        if resumed is not None:
            print(f"[M7-G2 Opt-A] Resuming verified M7_CTRL7 s{s} checkpoints from disk...", flush=True)
            d5, d10, tm = resumed
        else:
            print(f"[M7-G2 Opt-A] Training M7_CTRL7 s{s} (lr={LR_OPT_A:.1e}, mu={MU_OPT_A}, {STEPS_OPT_A} steps)...", flush=True)
            d5, d10, tm = train_one_seed_qrow(
                lm, W_lm, M7_CTRL7_HEADS, m7p.M7_WOV7_LAYERS, A_ctrl_mix, G_ctrl_mix, A_ctrl_parts, G_ctrl_parts,
                cpu["tr_ids"], cpu["tr_ans"], s, TRAIN_RNG_BY_SEED[s], c500, c1000, "M7_CTRL7", dev, run_grad_parity=(s == 101),
            )
        dqs_all["M7_CTRL7"][f"s{s}"][500] = d5
        dqs_all["M7_CTRL7"][f"s{s}"][1000] = d10
        train_meta["M7_CTRL7"][f"s{s}"] = tm
    del A_ctrl_mix, G_ctrl_mix, A_ctrl_parts, G_ctrl_parts
    gc.collect()
    torch.cuda.empty_cache()

    # ---- 5. PHASE A (bf16): FULL EVAL + PER-ITEM HITS ON ALL 12 CHECKPOINTS ----
    bf16_evals: dict[str, Any] = {"UNTOUCHED": eval_untouched}
    pri_hits_store: dict[str, dict[int, dict[str, list[np.ndarray]]]] = {
        arm: {st: {m: [] for m in KEY_BOOT_PRI_METRICS} for st in (500, 1000)} for arm in ("M7_WOV7", "M7_CTRL7")
    }
    raw_hits_store: dict[str, dict[int, dict[str, list[np.ndarray]]]] = {
        arm: {st: {m: [] for m in KEY_BOOT_RAW_METRICS} for st in (500, 1000)} for arm in ("M7_WOV7", "M7_CTRL7")
    }

    for arm, orig_q in (("M7_WOV7", orig_q_wov7), ("M7_CTRL7", orig_q_ctrl7)):
        bf16_evals[arm] = {}
        for s in SEEDS:
            sk = f"s{s}"
            bf16_evals[arm][sk] = {}
            for st in (500, 1000):
                te0 = time.time()
                m7p.apply_or_restore_mistral_q_deltas(lm, orig_q, dqs_all[arm][sk][st])
                ev, ph, rh = eval_bf16_arm_with_hits(
                    model, lm, W_lm, cpu["records"], pri_eval_idxs, raw_eval_idxs,
                    cpu["wt2_eval_raw"], cpu["wt2_eval_bos"], cpu["chat50_ids"], chat50_reps, tok_info, dev,
                )
                bf16_evals[arm][sk][f"step{st}"] = ev
                for m in KEY_BOOT_PRI_METRICS:
                    pri_hits_store[arm][st][m].append(ph[m])
                for m in KEY_BOOT_RAW_METRICS:
                    raw_hits_store[arm][st][m].append(rh[m])
                kp = ev["key_cells_pri"]
                print(
                    f"  [Eval {arm:8s} {sk} @{st:4d} {time.time()-te0:4.1f}s] WEAK8={ev['pri_aggregates']['WEAK8_top1']:.4f} "
                    f"tbl2={ev['pri_aggregates']['table_rows_2_top1']:.4f} sv1={kp['scope_V1:py_nocmt']:.4f} | "
                    f"V7={ev['pri_aggregates']['V_ALL_7_top1']:.4f} T1={kp['V:T1_table_near']:.4f} T2={kp['V:T2_table_markdown']:.4f} "
                    f"S1={kp['V:S1_scope_shapes']:.4f} S3={kp['V:S3_scope_return']:.3f} | "
                    f"acB={kp['c2:alias_chain:B']:.4f} id48={ev['bf16_greedy_chat50']['id48_rate']:.3f}",
                    flush=True,
                )
        # Restore untouched weights cleanly after each arm & assert exact equality!
        m7p.apply_or_restore_mistral_q_deltas(lm, orig_q, None)
        for (li, hi), orig_s in orig_q.items():
            cur_s = lm.layers[li].self_attn.q_proj.weight.detach()[hi * hd : (hi + 1) * hd, :].cpu()
            assert torch.equal(cur_s, orig_s), f"Restore mismatch {arm} L{li}H{hi}"

    # Verify M7_WOV7 s101@1000 matches committed 1468ad5 exactly!
    ref_s101_w8 = float(ref_lr15["bf16_evals"]["M7_WOV7_lr15_step1000"]["pri_aggregates"]["WEAK8_top1"])
    got_s101_w8 = float(bf16_evals["M7_WOV7"]["s101"]["step1000"]["pri_aggregates"]["WEAK8_top1"])
    assert abs(got_s101_w8 - ref_s101_w8) <= 1e-6, (got_s101_w8, ref_s101_w8)

    # ---- 6. PHASE B (Layer-Streaming Exact IEEE fp32 KL on chat50 & KD fresh, ALL 12 checkpoints!) ----
    print("[M7-G2 Opt-A] Phase B: Layer-streaming exact IEEE fp32 KL (chat50 & KD fresh) across all 12 checkpoints...", flush=True)
    tf0 = time.time()
    del W_lm, cpu
    model.to("cpu")
    lm_cpu = model.model
    W_lm_cpu = model.lm_head.weight.detach().cpu()
    gc.collect()
    torch.cuda.empty_cache()

    ctx_c50 = m7p.build_fp32_stream_context(lm_cpu, chat50_full, chat50_plens, m7p.START_LAYER_M7, dev, batch_size=10)
    ctx_kd = m7p.build_fp32_stream_context(lm_cpu, kd_full, kd_plens, m7p.START_LAYER_M7, dev, batch_size=10)
    zc_c50, zc_sums, c50_tok_counts = eval_fp32_stream_kl_with_prompts(lm_cpu, W_lm_cpu, ctx_c50, None, dev)
    assert zc_c50["kl_full_32"] == 0.0 and zc_c50["tf_id48_identical_rate"] == 1.0 and float(zc_sums.max()) == 0.0

    fp32_kl: dict[str, Any] = {"ZERO_CONTROL_chat50": zc_c50}
    c50_sums_store: dict[str, dict[int, list[np.ndarray]]] = {a: {500: [], 1000: []} for a in ("M7_WOV7", "M7_CTRL7")}
    kd_sums_store: dict[str, dict[int, list[np.ndarray]]] = {a: {500: [], 1000: []} for a in ("M7_WOV7", "M7_CTRL7")}
    kd_tok_counts: np.ndarray | None = None

    for arm in ("M7_WOV7", "M7_CTRL7"):
        fp32_kl[arm] = {}
        for s in SEEDS:
            sk = f"s{s}"
            fp32_kl[arm][sk] = {}
            for st in (500, 1000):
                dq_m = dqs_all[arm][sk][st]
                r_c50, s_c50, _ = eval_fp32_stream_kl_with_prompts(lm_cpu, W_lm_cpu, ctx_c50, dq_m, dev)
                r_kd, s_kd, tc_kd = eval_fp32_stream_kl_with_prompts(lm_cpu, W_lm_cpu, ctx_kd, dq_m, dev)
                if kd_tok_counts is None:
                    kd_tok_counts = tc_kd
                c50_sums_store[arm][st].append(s_c50)
                kd_sums_store[arm][st].append(s_kd)
                fp32_kl[arm][sk][f"step{st}"] = {"chat50_fp32": r_c50, "kd_fresh_fp32": r_kd}
                print(
                    f"  [fp32 KL {arm:8s} {sk} @{st:4d}] chat50_kl32={r_c50['kl_full_32']:.3e} (tf_id48={r_c50['tf_id48_identical_rate']:.3f}) | "
                    f"kd_kl32={r_kd['kl_full_32']:.3e}",
                    flush=True,
                )
    # Live fp32 KL parity assert for M7_WOV7 s101@1000 vs committed 1468ad5!
    ref_fp_s101 = ref_lr15["fp32_stream_kl_evals"]["M7_WOV7_lr15_step1000"]
    got_fp_s101 = fp32_kl["M7_WOV7"]["s101"]["step1000"]
    assert abs(float(got_fp_s101["chat50_fp32"]["kl_full_32"]) - float(ref_fp_s101["chat50_fp32"]["kl_full_32"])) <= 1e-9, (
        got_fp_s101["chat50_fp32"]["kl_full_32"], ref_fp_s101["chat50_fp32"]["kl_full_32"]
    )
    assert abs(float(got_fp_s101["kd_fresh_fp32"]["kl_full_32"]) - float(ref_fp_s101["kd_fresh_fp32"]["kl_full_32"])) <= 1e-9, (
        got_fp_s101["kd_fresh_fp32"]["kl_full_32"], ref_fp_s101["kd_fresh_fp32"]["kl_full_32"]
    )
    fp32_sec = round(time.time() - tf0, 2)

    del model, lm, lm_cpu, W_lm_cpu, ctx_c50, ctx_kd
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.synchronize()
    post_vram_mb = round(float(torch.cuda.memory_allocated(dev) / (1024.0 * 1024.0)), 2)
    assert post_vram_mb < 128.0, f"Post-unload VRAM leak: {post_vram_mb} MB"

    # ---- 7. 3-SEED AGGREGATES & 10,000-REP PAIRED BOOTSTRAP CIs (strict 1e-12 rule) ----
    print(f"[M7-G2 Opt-A] Computing 3-seed means & {BOOT_REPS}-rep paired bootstrap 95% CIs (boot_seed={BOOT_SEED_M7_G2})...", flush=True)
    bootstrap_pri: dict[str, dict[str, Any]] = {
        "WOV7_1000_vs_UNTOUCHED": {},
        "CTRL7_1000_vs_UNTOUCHED": {},
        "WOV7_1000_vs_CTRL7_1000": {},
        "WOV7_500_vs_CTRL7_500": {},
        "WOV7_1000_vs_WOV7_500": {},
    }
    for mi, m in enumerate(KEY_BOOT_PRI_METRICS):
        w10 = np.stack(pri_hits_store["M7_WOV7"][1000][m], axis=0)
        w5 = np.stack(pri_hits_store["M7_WOV7"][500][m], axis=0)
        c10 = np.stack(pri_hits_store["M7_CTRL7"][1000][m], axis=0)
        c5 = np.stack(pri_hits_store["M7_CTRL7"][500][m], axis=0)
        u3 = np.repeat(unt_pri_hits[m][None, :], len(SEEDS), axis=0)
        bootstrap_pri["WOV7_1000_vs_UNTOUCHED"][m] = paired_item_bootstrap_diff(w10, u3, BOOT_SEED_M7_G2 + 1000 + mi)
        bootstrap_pri["CTRL7_1000_vs_UNTOUCHED"][m] = paired_item_bootstrap_diff(c10, u3, BOOT_SEED_M7_G2 + 2000 + mi)
        bootstrap_pri["WOV7_1000_vs_CTRL7_1000"][m] = paired_item_bootstrap_diff(w10, c10, BOOT_SEED_M7_G2 + 3000 + mi)
        bootstrap_pri["WOV7_500_vs_CTRL7_500"][m] = paired_item_bootstrap_diff(w5, c5, BOOT_SEED_M7_G2 + 4000 + mi)
        bootstrap_pri["WOV7_1000_vs_WOV7_500"][m] = paired_item_bootstrap_diff(w10, w5, BOOT_SEED_M7_G2 + 5000 + mi)

    bootstrap_raw: dict[str, dict[str, Any]] = {
        "WOV7_1000_vs_UNTOUCHED": {},
        "CTRL7_1000_vs_UNTOUCHED": {},
        "WOV7_1000_vs_CTRL7_1000": {},
    }
    for mi, m in enumerate(KEY_BOOT_RAW_METRICS):
        w10 = np.stack(raw_hits_store["M7_WOV7"][1000][m], axis=0)
        c10 = np.stack(raw_hits_store["M7_CTRL7"][1000][m], axis=0)
        u3 = np.repeat(unt_raw_hits[m][None, :], len(SEEDS), axis=0)
        bootstrap_raw["WOV7_1000_vs_UNTOUCHED"][m] = paired_item_bootstrap_diff(w10, u3, BOOT_SEED_M7_G2 + 6000 + mi)
        bootstrap_raw["CTRL7_1000_vs_UNTOUCHED"][m] = paired_item_bootstrap_diff(c10, u3, BOOT_SEED_M7_G2 + 7000 + mi)
        bootstrap_raw["WOV7_1000_vs_CTRL7_1000"][m] = paired_item_bootstrap_diff(w10, c10, BOOT_SEED_M7_G2 + 8000 + mi)

    assert kd_tok_counts is not None
    bootstrap_kl = {
        "chat50_WOV7_1000_vs_CTRL7_1000": paired_prompt_kl_bootstrap(
            np.stack(c50_sums_store["M7_WOV7"][1000], axis=0),
            np.stack(c50_sums_store["M7_CTRL7"][1000], axis=0),
            c50_tok_counts,
            BOOT_SEED_M7_G2 + 9001,
        ),
        "chat50_WOV7_1000_vs_WOV7_500": paired_prompt_kl_bootstrap(
            np.stack(c50_sums_store["M7_WOV7"][1000], axis=0),
            np.stack(c50_sums_store["M7_WOV7"][500], axis=0),
            c50_tok_counts,
            BOOT_SEED_M7_G2 + 9002,
        ),
        "kd_fresh_WOV7_1000_vs_CTRL7_1000": paired_prompt_kl_bootstrap(
            np.stack(kd_sums_store["M7_WOV7"][1000], axis=0),
            np.stack(kd_sums_store["M7_CTRL7"][1000], axis=0),
            kd_tok_counts,
            BOOT_SEED_M7_G2 + 9003,
        ),
        "kd_fresh_WOV7_1000_vs_WOV7_500": paired_prompt_kl_bootstrap(
            np.stack(kd_sums_store["M7_WOV7"][1000], axis=0),
            np.stack(kd_sums_store["M7_WOV7"][500], axis=0),
            kd_tok_counts,
            BOOT_SEED_M7_G2 + 9004,
        ),
    }

    # 3-seed mean summary across all 12 c2: stay-out families & scalar metrics
    def _mean3_arm(arm: str, step_k: str) -> dict[str, Any]:
        evs = [bf16_evals[arm][f"s{s}"][step_k] for s in SEEDS]
        kls = [fp32_kl[arm][f"s{s}"][step_k] for s in SEEDS]
        c2_means: dict[str, dict[str, float]] = {}
        c2_drops_gt2pp: list[dict[str, Any]] = []
        for fam in gc_mod.FAMILIES_12:
            c2_means[fam] = {}
            for suf, v_unt in eval_untouched["cost_families_12_pri"][fam].items():
                m_val = round(float(np.mean([e["cost_families_12_pri"][fam][suf] for e in evs])), 6)
                c2_means[fam][suf] = m_val
                if m_val - float(v_unt) < -0.02:
                    c2_drops_gt2pp.append({"cell": f"c2:{fam}:{suf}", "untouched": v_unt, "mean3": m_val, "diff": round(m_val - float(v_unt), 5)})
        return {
            "pri_aggregates_mean3": {k: round(float(np.mean([e["pri_aggregates"][k] for e in evs])), 6) for k in evs[0]["pri_aggregates"]},
            "raw_aggregates_mean3": {k: round(float(np.mean([e["raw_aggregates"][k] for e in evs])), 6) for k in evs[0]["raw_aggregates"]},
            "key_cells_pri_mean3": {k: round(float(np.mean([e["key_cells_pri"][k] for e in evs])), 6) for k in evs[0]["key_cells_pri"]},
            "key_cells_raw_mean3": {k: round(float(np.mean([e["key_cells_raw"][k] for e in evs])), 6) for k in evs[0]["key_cells_raw"]},
            "cost_families_12_mean3": c2_means,
            "c2_drops_gt2pp": c2_drops_gt2pp,
            "wt2_fp32_raw_mean3": round(float(np.mean([e["wt2_fp32_nll_raw"] for e in evs])), 6),
            "wt2_fp32_bos_mean3": round(float(np.mean([e["wt2_fp32_nll_with_bos"] for e in evs])), 6),
            "bf16_id48_mean3": round(float(np.mean([e["bf16_greedy_chat50"]["id48_rate"] for e in evs])), 5),
            "bf16_tok_match_mean3": round(float(np.mean([e["bf16_greedy_chat50"]["tok_match_rate"] for e in evs])), 5),
            "chat50_fp32_kl32_mean3": float(f"{float(np.mean([x['chat50_fp32']['kl_full_32'] for x in kls])):.8e}"),
            "chat50_fp32_kl48_mean3": float(f"{float(np.mean([x['chat50_fp32']['kl_full_48'] for x in kls])):.8e}"),
            "chat50_fp32_tf_id48_mean3": round(float(np.mean([x["chat50_fp32"]["tf_id48_identical_rate"] for x in kls])), 5),
            "kd_fresh_fp32_kl32_mean3": float(f"{float(np.mean([x['kd_fresh_fp32']['kl_full_32'] for x in kls])):.8e}"),
            "max_p_29473_pri": max(float(e["guard1_post_edit_pri"]["max_cell_p_space_29473"]) for e in evs),
            "max_top1_29473_pri": max(float(e["guard1_post_edit_pri"]["max_cell_top1_is_space_29473_rate"]) for e in evs),
        }

    means_3seed = {
        "M7_WOV7_step500": _mean3_arm("M7_WOV7", "step500"),
        "M7_WOV7_step1000": _mean3_arm("M7_WOV7", "step1000"),
        "M7_CTRL7_step500": _mean3_arm("M7_CTRL7", "step500"),
        "M7_CTRL7_step1000": _mean3_arm("M7_CTRL7", "step1000"),
    }

    elapsed = round(time.time() - t0, 2)
    report: dict[str, Any] = {
        "status": "COMPLETE",
        "schema_version": "item_m7_g2_3seed_option_a_v1",
        "experiment": "item_m7_g2_mistral7b_it_3seed_wov7_vs_ctrl7",
        "model_id": m7g1.MODEL_ID_MISTRAL,
        "model_revision": m7g1.EXPECTED_REV_MISTRAL,
        "zero_text_stored": True,
        "allow_tf32": False,
        "gpu_power_cap_watts_verified": pwr_cap,
        "arms": {
            "M7_WOV7": [f"L{l}H{h}" for l, h in M7_WOV7_HEADS],
            "M7_CTRL7": [f"L{l}H{h}" for l, h in M7_CTRL7_HEADS],
        },
        "n_trainable_params_per_arm": m7p.EXPECTED_M7_WOV7_PARAMS,
        "hyperparameters": {
            "seeds": list(SEEDS),
            "train_rng_by_seed": {f"s{s}": TRAIN_RNG_BY_SEED[s] for s in SEEDS},
            "boot_seed": BOOT_SEED_M7_G2,
            "boot_reps": BOOT_REPS,
            "ex0_eps": EX0_EPS,
            "steps": STEPS_OPT_A,
            "early_step": EARLY_STEP_OPT_A,
            "lr": LR_OPT_A,
            "warmup_steps": m7lr15.LR15_WARMUP,
            "cosine_min_mult": m7lr15.LR15_COSINE_MIN_MULT,
            "mu_kfac_summed": MU_OPT_A,
            "weight_decay": m7p.PILOT_WEIGHT_DECAY,
            "grad_accum": m7p.PILOT_GRAD_ACCUM,
            "lookup_mb": m7p.PILOT_LOOKUP_MB,
            "grad_clip": m7p.PILOT_GRAD_CLIP,
        },
        "kfac_provenance": {
            "wov7_kfac_sha256": EXPECTED_WOV7_KFAC_SHA,
            "ctrl7_kfac_sha256": ctrl_kf_sha,
            "ctrl7_vs_wov7_A_mix_max_rel_diff": float(f"{max_a_rel_diff:.4e}"),
            "ctrl7_unit_probe_audit": ctrl_probe_audit,
        },
        "training_metadata": train_meta,
        "means_3seed": means_3seed,
        "paired_bootstrap_pri_10k": bootstrap_pri,
        "paired_bootstrap_raw_10k": bootstrap_raw,
        "paired_bootstrap_fp32_kl_10k": bootstrap_kl,
        "bf16_evals_by_seed": bf16_evals,
        "fp32_stream_kl_by_seed": fp32_kl,
        "fp32_stream_elapsed_sec": fp32_sec,
        "post_unload_vram_mb": post_vram_mb,
        "elapsed_sec": elapsed,
        "script_sha256": old_s2.sha256_file(Path(__file__)),
    }

    txt = json.dumps(report, indent=2, sort_keys=False, allow_nan=False)
    kv14_mod._assert_no_privacy_leak(txt, "m7_g2_3seed_option_a_report_json")
    rep_path.write_text(txt + "\n", encoding="utf-8")
    rep_sha = old_s2.sha256_file(rep_path)
    print(
        f"[M7-G2 Opt-A] DONE in {elapsed:.1f}s | WOV7@1000 WEAK8={means_3seed['M7_WOV7_step1000']['pri_aggregates_mean3']['WEAK8_top1']:.4f} "
        f"V7={means_3seed['M7_WOV7_step1000']['pri_aggregates_mean3']['V_ALL_7_top1']:.4f} kl32={means_3seed['M7_WOV7_step1000']['chat50_fp32_kl32_mean3']:.3e} | "
        f"CTRL7@1000 WEAK8={means_3seed['M7_CTRL7_step1000']['pri_aggregates_mean3']['WEAK8_top1']:.4f} "
        f"V7={means_3seed['M7_CTRL7_step1000']['pri_aggregates_mean3']['V_ALL_7_top1']:.4f} kl32={means_3seed['M7_CTRL7_step1000']['chat50_fp32_kl32_mean3']:.3e} | "
        f"post_vram={post_vram_mb:.2f} MB | report={rep_path.name} ({len(txt)} B, sha={rep_sha[:12]})",
        flush=True,
    )


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Item M7-G2 (Option A): 3-seed Mistral-7B M7_WOV7 vs M7_CTRL7.")
    ap.add_argument("--mode", choices=("self_test", "run"), required=True)
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    if args.mode == "self_test":
        run_self_test()
    else:
        run_all()


if __name__ == "__main__":
    main()
