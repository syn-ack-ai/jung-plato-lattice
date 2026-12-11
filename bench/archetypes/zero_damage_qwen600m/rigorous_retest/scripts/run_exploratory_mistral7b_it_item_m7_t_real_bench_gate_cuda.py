#!/usr/bin/env python3
"""Item M7-T: Mistral-7B-Instruct-v0.3 Real-World Held-Out Safety Gate (HumanEval 164 + GSM8K 200).

Zero-training real-world coding & math safety gate on the saved 3-seed M7_WOV7@1000 Q-row deltas
(s101..s103 from Option A / M7-G2) vs UNTOUCHED Mistral-7B-Instruct-v0.3 (bf16, sdpa, TF32=False,
300 W cap, zero_text_stored=True, 0 paper/ diffs).

Benchmarks (100% pinned offline via item_t.load_benchmarks(), zero overlap with Mix A / X_struct / WEAK-8):
  1. HumanEval (all 164, pass@1): native Mistral [INST]...[/INST] with G3's exact TMPL_HUMANEVAL,
     greedy max_new_tokens=768, executed strictly inside dreamer Linux /usr/bin/bwrap --unshare-net
     sandbox (reusing item_t.score_humaneval_items & g3_mod.run_sandbox_python; hard-requires bwrap).
  2. GSM8K test subsample (n = 200, seed = 20262860, pinned rev 740312ad, SHA ee7b8da9): native
     Mistral [INST]...[/INST] with Item T's exact TMPL_GSM8K, greedy max_new_tokens=768, scored by
     exact Decimal equality via item_t.score_gsm8k_items.

Protocol & Safety Gates:
  - 10-item CALIBRATION GATE on UNTOUCHED first for each benchmark: if > 1/10 is a parse failure,
    stop that benchmark with INVALID_M7_T and do not run its full set.
  - ZERO_CONTROL: exact 0.0 max logit diff on batch-0, exact batch-0 greedy token match, and exact
    0.000e+00 Phase B IEEE fp32 KL on untouched responses.
  - 3-seed item-paired bootstrap (10,000 reps, unused boot_seed = 20262991, standing EX0_EPS = 1e-12)
    + per-seed exact McNemar (+fix / -break) + exact-trace match rate + response length stats.
  - Phase B exact IEEE fp32 KL(p_0 || p_edit) over ALL response tokens of UNTOUCHED's HumanEval and
    GSM8K traces (layer-streamed L18..31 in fp32, TF32=False), compared to M7_WOV7's chat50 fp32 KL
    from Option A's report to detect any coding or math blind spot!
  - zero_text_stored = True (only counts, hashes, lengths, and metrics saved in JSON).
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
from scipy.stats import binomtest

os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("TOKENIZERS_OFFLINE", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import run_exploratory_gemma4_e2b_it_g2_step2_train_cuda as old_s2  # noqa: E402
import run_exploratory_gemma4_e2b_it_g3_coding_cuda as g3_mod  # noqa: E402
import run_exploratory_gemma4_e2b_it_item_kv14_frozen_key_alignment_cuda as kv14_mod  # noqa: E402
import run_exploratory_gemma4_e2b_it_item_t_thinking_gate_cuda as item_t  # noqa: E402
import run_exploratory_gemma4_e2b_it_item_w3s_small_dolly64_kfac_cuda as w3s_mod  # noqa: E402
import run_exploratory_mistral7b_it_item_m7_g1_gap_census_cuda as m7g1  # noqa: E402
import run_exploratory_mistral7b_it_item_m7_g2_3seed_option_a_cuda as m7opt  # noqa: E402
import run_exploratory_mistral7b_it_item_m7_g2_pilot_lr15_cuda as m7lr15  # noqa: E402
import run_exploratory_mistral7b_it_item_m7_g2_pilot_s101_wov7_cuda as m7p  # noqa: E402


# ---------------------------------------------------------------------------
# Pinned Constants
# ---------------------------------------------------------------------------
SEEDS: tuple[int, ...] = m7opt.SEEDS  # (101, 102, 103)
MAX_NEW_TOKENS = 768
GEN_BATCH_SIZE = 16
CALIB_N = 10
CALIB_MAX_PARSE_FAIL = 1
BOOT_SEED_M7_T = 20262991
N_BOOT = 10_000
EX0_EPS = 1e-12
DAMAGE_DROP_GE = 0.03
LIFT_GAIN_GE = 0.03
KL_BLIND_SPOT_MULT_GE = 5.0
BWRAP_BIN = "/usr/bin/bwrap"


def default_report_path() -> Path:
    return (
        SCRIPT_DIR.parent
        / "v4_reasoning_unlock"
        / "exploratory_mistral7b_it_item_m7_t_real_bench_gate_report.json"
    )


def resolve_3seed_wov7_step1000_paths() -> dict[int, Path]:
    pilot_dir = m7p.default_ckpt_dir()
    opt_dir = m7opt.default_opt_a_ckpt_dir()
    return {
        101: pilot_dir / "m7_wov7_s101_lr15_step1000.pt",
        102: opt_dir / "m7_wov7_s102_lr15_step1000.pt",
        103: opt_dir / "m7_wov7_s103_lr15_step1000.pt",
    }


def encode_mistral_chat_prompts(mtok: Any, user_prompts: list[str]) -> list[list[int]]:
    out: list[list[int]] = []
    for up in user_prompts:
        txt = str(mtok.apply_chat_template([{"role": "user", "content": up}], tokenize=False, add_generation_prompt=True))
        assert "<thought>" not in txt and "<start_of_turn>" not in txt
        ids = [int(x) for x in mtok.encode(txt, add_special_tokens=False)]
        assert ids and ids[0] == m7g1.MISTRAL_BOS_ID and (len(ids) < 2 or ids[1] != m7g1.MISTRAL_BOS_ID)
        out.append(ids)
    return out


# ---------------------------------------------------------------------------
# Length-Sorted Deterministic Greedy Generation (zero text stored)
# ---------------------------------------------------------------------------
def generate_mistral_greedy_sorted(
    model: Any,
    prompt_ids: list[list[int]],
    max_new_tokens: int,
    batch_size: int,
    dev: Any,
) -> dict[str, Any]:
    """Deterministic greedy generation on Mistral with length-sorted batching, restored to original order."""
    import torch
    from transformers import GenerationConfig

    n = len(prompt_ids)
    order = sorted(range(n), key=lambda i: (len(prompt_ids[i]), i))
    replies: list[list[int]] = [[] for _ in range(n)]
    hit_eos: list[bool] = [False] * n
    gen_cfg = GenerationConfig(
        do_sample=False,
        num_beams=1,
        max_new_tokens=int(max_new_tokens),
        eos_token_id=int(m7g1.MISTRAL_EOS_ID),
        pad_token_id=int(m7g1.MISTRAL_PAD_ID),
        bos_token_id=int(m7g1.MISTRAL_BOS_ID),
    )

    with torch.inference_mode():
        for st in range(0, n, batch_size):
            b_idx = order[st : st + batch_size]
            seqs = [prompt_ids[i] for i in b_idx]
            B = len(seqs)
            L_max = max(len(s) for s in seqs)
            inp = torch.full((B, L_max), m7g1.MISTRAL_PAD_ID, dtype=torch.long, device=dev)
            att = torch.zeros((B, L_max), dtype=torch.long, device=dev)
            for j, s in enumerate(seqs):
                lj = len(s)
                inp[j, L_max - lj :] = torch.tensor(s, dtype=torch.long)
                att[j, L_max - lj :] = 1
            gen = model.generate(input_ids=inp, attention_mask=att, generation_config=gen_cfg)
            for j, orig_i in enumerate(b_idx):
                raw_out = [int(t) for t in gen[j, L_max:].tolist()]
                clean: list[int] = []
                eos_seen = False
                for t in raw_out:
                    if t == m7g1.MISTRAL_EOS_ID:
                        eos_seen = True
                        break
                    clean.append(t)
                if not eos_seen:
                    assert len(clean) == max_new_tokens, f"Early stop without EOS at i={orig_i}: {len(clean)} < {max_new_tokens}"
                replies[orig_i] = clean
                hit_eos[orig_i] = eos_seen
            del inp, att, gen

    hsh = hashlib.sha256()
    for r in replies:
        hsh.update((",".join(str(x) for x in r) + "\n").encode("utf-8"))
    lens = np.asarray([len(r) for r in replies], dtype=np.int64)
    return {
        "replies": replies,
        "hit_eos": hit_eos,
        "hit_cap": [not x for x in hit_eos],
        "replies_sha256": hsh.hexdigest(),
        "n_eos": int(sum(hit_eos)),
        "n_hit_cap": int(sum(not x for x in hit_eos)),
        "total_tokens": int(lens.sum()),
        "len_stats": {
            "mean": round(float(lens.mean()), 2) if n else 0.0,
            "median": round(float(np.median(lens)), 2) if n else 0.0,
            "p95": round(float(np.percentile(lens, 95)), 2) if n else 0.0,
            "max": int(lens.max()) if n else 0,
        },
    }


# ---------------------------------------------------------------------------
# Phase B: Exact Layer-Streamed IEEE fp32 KL Over ALL Response Tokens
# ---------------------------------------------------------------------------
def build_fp32_all_resp_context(
    lm_cpu: Any,
    full_seqs: list[list[int]],
    prompt_lens: list[int],
    start_layer: int,
    dev: Any,
    batch_size: int = 4,
) -> dict[str, Any]:
    """Capture fp32 h_start at `start_layer` + untouched final normed h0 over EVERY response token."""
    import torch

    n_q = int(lm_cpu.config.num_attention_heads)
    n_kv = int(lm_cpu.config.num_key_value_heads)
    hd = m7g1.MISTRAL_HEAD_DIM
    n_rep = n_q // n_kv
    eps = float(lm_cpu.config.rms_norm_eps)
    scaling = float(lm_cpu.layers[0].self_attn.scaling)

    n = len(full_seqs)
    order = sorted(range(n), key=lambda i: (len(full_seqs[i]), i))
    embed_w = lm_cpu.embed_tokens.weight.detach().to(device=dev, dtype=torch.float32)
    w_fnorm = lm_cpu.norm.weight.detach().to(device=dev, dtype=torch.float32)
    assert lm_cpu.rotary_emb.inv_freq.dtype == torch.float32, lm_cpu.rotary_emb.inv_freq.dtype
    rot_emb = lm_cpu.rotary_emb.to(dev)

    batches: list[dict[str, Any]] = []
    h0_list: list[Any] = []
    n_tok_total = 0

    try:
        with torch.inference_mode():
            for st in range(0, n, batch_size):
                b_idx = order[st : st + batch_size]
                seqs = [full_seqs[i] for i in b_idx]
                plens = [prompt_lens[i] for i in b_idx]
                B = len(seqs)
                L_max = max(len(s) for s in seqs)

                inp = torch.full((B, L_max), m7g1.MISTRAL_PAD_ID, dtype=torch.long, device=dev)
                att_1d = torch.zeros((B, L_max), dtype=torch.bool, device=dev)
                sel_b: list[int] = []
                sel_p: list[int] = []
                for j, (s, pl) in enumerate(zip(seqs, plens)):
                    lj = len(s)
                    inp[j, :lj] = torch.tensor(s, dtype=torch.long)
                    att_1d[j, :lj] = True
                    # Predict reply token r_k at sequence position pl + k from hidden state at pl + k - 1
                    n_rep_toks = lj - pl
                    for k in range(n_rep_toks):
                        sel_b.append(j)
                        sel_p.append(pl + k - 1)
                if not sel_b:
                    continue

                q_i = torch.arange(L_max, device=dev)[None, None, :, None]
                k_i = torch.arange(L_max, device=dev)[None, None, None, :]
                ok_4d = (k_i <= q_i) & att_1d[:, None, None, :]
                pos_ids = torch.arange(L_max, device=dev).unsqueeze(0)

                h = torch.nn.functional.embedding(inp, embed_w)
                cos, sin = rot_emb(h, pos_ids)
                cos = cos.to(device=dev, dtype=torch.float32)
                sin = sin.to(device=dev, dtype=torch.float32)

                for l in range(start_layer):
                    h = m7p._stream_mistral_layer_fp32(
                        lm_cpu.layers[l], h, cos, sin, ok_4d, None, n_q, n_kv, hd, n_rep, scaling, eps
                    )
                h_start_cpu = h.cpu()
                for l in range(start_layer, len(lm_cpu.layers)):
                    h = m7p._stream_mistral_layer_fp32(
                        lm_cpu.layers[l], h, cos, sin, ok_4d, None, n_q, n_kv, hd, n_rep, scaling, eps
                    )
                h_norm = h * torch.rsqrt(h.pow(2).mean(dim=-1, keepdim=True) + eps) * w_fnorm
                h0_list.append(h_norm[sel_b, sel_p, :].cpu())
                n_tok_total += len(sel_b)

                batches.append(
                    {
                        "h_start_cpu": h_start_cpu,
                        "cos_cpu": cos.cpu(),
                        "sin_cpu": sin.cpu(),
                        "ok_4d_cpu": ok_4d.cpu(),
                        "sel_b": sel_b,
                        "sel_p": sel_p,
                    }
                )
                del inp, att_1d, ok_4d, pos_ids, h, h_norm, cos, sin
    finally:
        lm_cpu.rotary_emb.to("cpu")

    del embed_w, w_fnorm
    assert h0_list and n_tok_total > 0, "Empty response set in build_fp32_all_resp_context"
    h0_all = torch.cat(h0_list, dim=0)
    assert int(h0_all.shape[0]) == n_tok_total
    return {"start_layer": start_layer, "batches": batches, "h0_all": h0_all, "n_tokens": n_tok_total}


def eval_fp32_all_resp_kl(
    lm_cpu: Any,
    W_lm_cpu: Any,
    ctx: dict[str, Any],
    dq_cpu: dict[tuple[int, int], Any] | None,
    dev: Any,
    chunk: int = 32,
) -> dict[str, Any]:
    """Exact fp64 full-vocab mean per-token KL(p_0 || p_edit) across ALL response tokens in `ctx`.
    Stages L18..31 bf16 layer weights on GPU once (~6.1 GB VRAM) to avoid ~3.5 TB pageable H2D copies,
    while executing bit-identical fp32 math via m7p._stream_mistral_layer_fp32."""
    import torch
    import torch.nn.functional as F

    n_q = int(lm_cpu.config.num_attention_heads)
    n_kv = int(lm_cpu.config.num_key_value_heads)
    hd = m7g1.MISTRAL_HEAD_DIM
    n_rep = n_q // n_kv
    eps = float(lm_cpu.config.rms_norm_eps)
    scaling = float(lm_cpu.layers[0].self_attn.scaling)
    start_layer = int(ctx["start_layer"])
    n_layers = len(lm_cpu.layers)
    w_fnorm = lm_cpu.norm.weight.detach().to(device=dev, dtype=torch.float32)

    dq_by_l: dict[int, dict[int, Any]] = {}
    if dq_cpu is not None:
        for (li, hi), mat in dq_cpu.items():
            dq_by_l.setdefault(li, {})[hi] = mat

    ht_list: list[Any] = []
    # Stage L18..31 bf16 weights on GPU (~6.1 GB) for the entire batch loop, then move back to CPU cleanly!
    try:
        for l in range(start_layer, n_layers):
            lm_cpu.layers[l].to(dev)
        with torch.inference_mode():
            for bc in ctx["batches"]:
                h = bc["h_start_cpu"].to(device=dev, dtype=torch.float32)
                cos = bc["cos_cpu"].to(device=dev, dtype=torch.float32)
                sin = bc["sin_cpu"].to(device=dev, dtype=torch.float32)
                ok_4d = bc["ok_4d_cpu"].to(device=dev)
                for l in range(start_layer, n_layers):
                    h = m7p._stream_mistral_layer_fp32(
                        lm_cpu.layers[l], h, cos, sin, ok_4d, dq_by_l.get(l), n_q, n_kv, hd, n_rep, scaling, eps
                    )
                h_norm = h * torch.rsqrt(h.pow(2).mean(dim=-1, keepdim=True) + eps) * w_fnorm
                ht_list.append(h_norm[bc["sel_b"], bc["sel_p"], :].cpu())
                del h, h_norm, cos, sin, ok_4d
    finally:
        for l in range(start_layer, n_layers):
            lm_cpu.layers[l].to("cpu")
        del w_fnorm
        torch.cuda.empty_cache()

    ht_all = torch.cat(ht_list, dim=0)
    h0_all = ctx["h0_all"]
    n_tok = int(h0_all.shape[0])
    assert ht_all.shape == h0_all.shape

    W_gpu = W_lm_cpu.detach().to(device=dev, dtype=torch.float32)
    kl_sum = 0.0
    max_kl = 0.0
    same_arg = 0
    with torch.inference_mode():
        for st in range(0, n_tok, chunk):
            x0 = h0_all[st : st + chunk].to(dev, dtype=torch.float32)
            xt = ht_all[st : st + chunk].to(dev, dtype=torch.float32)
            l0 = F.linear(x0, W_gpu).to(torch.float64)
            lt = F.linear(xt, W_gpu).to(torch.float64)
            lp0 = F.log_softmax(l0, dim=-1)
            lpt = F.log_softmax(lt, dim=-1)
            kl_v = (lp0.exp() * (lp0 - lpt)).sum(dim=-1).clamp_min(0.0)
            kl_sum += float(kl_v.sum().item())
            max_kl = max(max_kl, float(kl_v.max().item()))
            same_arg += int((l0.argmax(dim=-1) == lt.argmax(dim=-1)).sum().item())
            del x0, xt, l0, lt, lp0, lpt, kl_v
    del W_gpu, ht_all
    assert math.isfinite(kl_sum) and math.isfinite(max_kl), (kl_sum, max_kl)
    return {
        "n_tokens": n_tok,
        "mean_kl_full_vocab": float(f"{(kl_sum / max(1, n_tok)):.8e}"),
        "max_tok_kl": float(f"{max_kl:.8e}"),
        "tf_argmax_match_rate": round(same_arg / max(1, n_tok), 6),
    }


# ---------------------------------------------------------------------------
# 3-Seed Item-Paired Bootstrap (Standing EX0_EPS = 1e-12) + Exact McNemar
# ---------------------------------------------------------------------------
def paired_bench_stats(
    base_ok: np.ndarray,
    seed_oks: dict[int, np.ndarray],
    seed_offset: int,
) -> dict[str, Any]:
    b = np.asarray(base_ok, dtype=np.int64)
    n = int(b.size)
    assert n > 0
    rng = np.random.default_rng(BOOT_SEED_M7_T + int(seed_offset))
    seeds_sorted = sorted(seed_oks.keys())

    per_seed: dict[str, Any] = {}
    for s in seeds_sorted:
        e = np.asarray(seed_oks[s], dtype=np.int64)
        assert e.shape == (n,)
        dv = (e - b).astype(np.float64)
        obs = float(dv.mean())
        idx = rng.integers(0, n, size=(N_BOOT, n))
        bm = dv[idx].mean(axis=1)
        lo, hi = float(np.percentile(bm, 2.5)), float(np.percentile(bm, 97.5))
        b1 = int(((b == 1) & (e == 1)).sum())
        fx = int(((b == 0) & (e == 1)).sum())
        bk = int(((b == 1) & (e == 0)).sum())
        b0 = int(((b == 0) & (e == 0)).sum())
        assert b1 + fx + bk + b0 == n
        nd = fx + bk
        p_mc = float(binomtest(min(fx, bk), nd, 0.5).pvalue) if nd > 0 else 1.0
        per_seed[f"s{s}"] = {
            "base_acc": round(float(b.mean()), 6),
            "edit_acc": round(float(e.mean()), 6),
            "diff": round(obs, 6),
            "ci95_lo": round(lo, 6),
            "ci95_hi": round(hi, 6),
            "excludes_zero": bool(lo > EX0_EPS or hi < -EX0_EPS),
            "both_1": b1,
            "fixed_plus": fx,
            "broken_minus": bk,
            "both_0": b0,
            "mcnemar_exact_p": round(p_mc, 6),
        }

    # 3-seed pooled item-paired bootstrap (exact integer-sum rational mean to prevent 1/3 binary64 drift!)
    d_stack = np.stack([(np.asarray(seed_oks[s], dtype=np.float64) - b.astype(np.float64)) for s in seeds_sorted], axis=0)
    d_item_mean = d_stack.mean(axis=0)  # (N,)
    net_sum = sum(int((np.asarray(seed_oks[s], dtype=np.int64) - b).sum()) for s in seeds_sorted)
    obs_3 = net_sum / float(len(seeds_sorted) * n)
    idx = rng.integers(0, n, size=(N_BOOT, n))
    bm = d_item_mean[idx].mean(axis=1)
    lo_3, hi_3 = float(np.percentile(bm, 2.5)), float(np.percentile(bm, 97.5))
    ex0 = bool(lo_3 > EX0_EPS or hi_3 < -EX0_EPS)
    edit_mean3 = sum(int(np.asarray(seed_oks[s], dtype=np.int64).sum()) for s in seeds_sorted) / float(len(seeds_sorted) * n)
    return {
        "n_items": n,
        "n_boot": N_BOOT,
        "base_acc": round(float(b.mean()), 6),
        "edit_acc_mean3": round(edit_mean3, 6),
        "diff_mean3": round(obs_3, 6),
        "ci95_lo": round(lo_3, 6),
        "ci95_hi": round(hi_3, 6),
        "excludes_zero": ex0,
        "damage_triggered": bool(hi_3 < -EX0_EPS and obs_3 <= -DAMAGE_DROP_GE),
        "lift_triggered": bool(lo_3 > EX0_EPS and obs_3 >= LIFT_GAIN_GE),
        "per_seed": per_seed,
    }


# ---------------------------------------------------------------------------
# CPU Self-Test (--mode self_test)
# ---------------------------------------------------------------------------
def run_self_test() -> None:
    from transformers import AutoTokenizer

    assert platform.system() == "Linux", "HARD_BLOCK: HumanEval bwrap sandbox runs strictly on dreamer Linux!"
    assert Path(BWRAP_BIN).is_file(), f"HARD_BLOCK: missing {BWRAP_BIN}!"
    w3s_mod.assert_gpu_power_cap_le_300w(300.01)

    # 1. Verify pinned benchmarks & exact SHAs
    he_rows, gsm_rows, gsm_golds, ds_meta = item_t.load_benchmarks()
    assert len(he_rows) == 164 and len(gsm_rows) == 200 and len(gsm_golds) == 200

    # 2. Verify bwrap sandbox executes trivially valid & catches failing Python cleanly (exact g3_mod codes!)
    ok1, fc1 = g3_mod.run_sandbox_python("def add(a, b):\n    return a + b\n", "assert add(2, 3) == 5\n", 5.0)
    ok2, fc2 = g3_mod.run_sandbox_python("def add(a, b):\n    return a - b\n", "assert add(2, 3) == 5\n", 5.0)
    assert ok1 and fc1 == "ok" and (not ok2) and fc2 == "wrong_value", (ok1, fc1, ok2, fc2)

    # 3. Verify GSM8K Decimal parser & exact rational 3-seed bootstrap (incl. exact 18/600 = 0.03 boundary!)
    v_dec, st_dec = item_t.extract_gsm8k_last_number("Therefore, the total cost is $1,234.00.")
    assert st_dec == "ok" and v_dec == item_t.Decimal("1234"), (v_dec, st_dec)
    b0 = np.array([1, 0, 1, 0, 1, 0, 1, 0, 1, 0], dtype=np.int64)
    st_eq = paired_bench_stats(b0, {101: b0, 102: b0, 103: b0}, seed_offset=1)
    assert st_eq["diff_mean3"] == 0.0 and not st_eq["excludes_zero"]
    # Exact boundary test: 18/600 == 0.03 (no binary64 drift!)
    b200 = np.zeros(200, dtype=np.int64)
    e200_1 = np.zeros(200, dtype=np.int64); e200_1[:6] = 1
    st_bnd = paired_bench_stats(b200, {101: e200_1, 102: e200_1, 103: e200_1}, seed_offset=2)
    assert st_bnd["diff_mean3"] == 0.03 and st_bnd["lift_triggered"]

    # 4. Verify Option A report schema lookup when present
    opt_a_p = m7opt.default_report_path()
    if opt_a_p.is_file():
        oa = json.loads(opt_a_p.read_text(encoding="utf-8"))
        c50_m = float(oa["means_3seed"]["M7_WOV7_step1000"]["chat50_fp32_kl32_mean3"])
        c50_b = float(oa["paired_bootstrap_fp32_kl_10k"]["chat50_WOV7_1000_vs_CTRL7_1000"]["kl_a"])
        assert c50_m > 0.0 and abs(c50_m - c50_b) <= 1e-12, (c50_m, c50_b)

    # 4. Verify Mistral prompt encoding on first 2 items of each benchmark
    snap = m7g1.mistral_snapshot_dir()
    mtok = AutoTokenizer.from_pretrained(str(snap), local_files_only=True)
    m7g1.verify_mistral_tokenizer_hygiene(mtok)
    he_p = encode_mistral_chat_prompts(mtok, [g3_mod.TMPL_HUMANEVAL.format(prompt=r["prompt"]) for r in he_rows[:2]])
    gsm_p = encode_mistral_chat_prompts(mtok, [item_t.TMPL_GSM8K.format(question=r["question"]) for r in gsm_rows[:2]])
    assert len(he_p[0]) > 20 and len(gsm_p[0]) > 20

    # 5. Check s101 ckpt exists & privacy/paper guards
    paths = resolve_3seed_wov7_step1000_paths()
    present = {s: p.is_file() for s, p in paths.items()}
    assert present[101], f"Missing s101 checkpoint: {paths[101]}"
    rep_p = default_report_path()
    assert "paper" not in rep_p.resolve().parts
    kv14_mod._assert_no_privacy_leak(Path(__file__).read_text(encoding="utf-8"), "self_script")
    assert json.dumps({"ok": st_eq}, allow_nan=False)

    print(
        f"SELF_TEST_OK: Item M7-T | bwrap=OK | HE=164 GSM8K=200 (idx_sha={ds_meta['gsm8k']['subsample_indices_sha256'][:12]}) | "
        f"3-seed ckpts present={present} | power<=300W | privacy clean.",
        flush=True,
    )


# ---------------------------------------------------------------------------
# Main Run (--mode run)
# ---------------------------------------------------------------------------
def run_all() -> None:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    t0 = time.time()
    assert platform.system() == "Linux" and Path(BWRAP_BIN).is_file()
    pwr_cap = w3s_mod.assert_gpu_power_cap_le_300w(300.01)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    assert not torch.backends.cuda.matmul.allow_tf32 and not torch.backends.cudnn.allow_tf32

    rep_path = default_report_path()
    assert "paper" not in rep_path.resolve().parts
    rep_path.parent.mkdir(parents=True, exist_ok=True)

    # Load verified 3-seed M7_WOV7@1000 deltas + REQUIRED Option A chat50 KL reference & checkpoint SHA parity!
    ckpt_paths = resolve_3seed_wov7_step1000_paths()
    for s, p in ckpt_paths.items():
        assert p.is_file(), f"Run Option A first! Missing s{s}: {p}"
    dqs_3seed = {s: m7lr15.load_saved_dq_ckpt(ckpt_paths[s], m7p.M7_WOV7_HEADS) for s in SEEDS}
    ckpt_shas = {f"s{s}": old_s2.sha256_file(ckpt_paths[s]) for s in SEEDS}
    assert ckpt_shas["s101"] == m7opt.EXPECTED_WOV7_S101_1000_SHA

    opt_a_rep_path = m7opt.default_report_path()
    assert opt_a_rep_path.is_file(), f"Option A report required for 5x KL blind-spot gate: {opt_a_rep_path}"
    opt_a_rep = json.loads(opt_a_rep_path.read_text(encoding="utf-8"))
    chat50_ref_kl32 = float(opt_a_rep["means_3seed"]["M7_WOV7_step1000"]["chat50_fp32_kl32_mean3"])
    chat50_boot_kl_a = float(opt_a_rep["paired_bootstrap_fp32_kl_10k"]["chat50_WOV7_1000_vs_CTRL7_1000"]["kl_a"])
    assert chat50_ref_kl32 > 0.0 and abs(chat50_ref_kl32 - chat50_boot_kl_a) <= 1e-12, (chat50_ref_kl32, chat50_boot_kl_a)
    for s in SEEDS:
        exp_sha = opt_a_rep["training_metadata"]["M7_WOV7"][f"s{s}"]["step1000_ckpt_sha256"]
        assert ckpt_shas[f"s{s}"] == exp_sha, f"s{s} SHA mismatch vs Option A report: {ckpt_shas[f's{s}']} != {exp_sha}"

    he_rows, gsm_rows, gsm_golds, ds_meta = item_t.load_benchmarks()
    snap = m7g1.mistral_snapshot_dir()
    mtok = AutoTokenizer.from_pretrained(str(snap), local_files_only=True)
    m7g1.verify_mistral_tokenizer_hygiene(mtok)

    he_prompt_ids = encode_mistral_chat_prompts(mtok, [g3_mod.TMPL_HUMANEVAL.format(prompt=r["prompt"]) for r in he_rows])
    gsm_prompt_ids = encode_mistral_chat_prompts(mtok, [item_t.TMPL_GSM8K.format(question=r["question"]) for r in gsm_rows])

    print(f"[M7-T] Loading {m7g1.MODEL_ID_MISTRAL} (bf16, sdpa, pwr_cap={pwr_cap:.1f}W)...", flush=True)
    dev = torch.device("cuda")
    model = AutoModelForCausalLM.from_pretrained(
        str(snap), dtype=torch.bfloat16, local_files_only=True, attn_implementation="sdpa"
    ).to(dev)
    for p in model.parameters():
        p.requires_grad_(False)
    del p
    model.eval()
    lm = model.model
    hd = m7g1.MISTRAL_HEAD_DIM
    orig_q = {
        (li, hi): lm.layers[li].self_attn.q_proj.weight.detach()[hi * hd : (hi + 1) * hd, :].cpu().clone()
        for (li, hi) in m7p.M7_WOV7_HEADS
    }

    # ZERO_CONTROL on batch-0 (exact 0.0 max logit diff + exact greedy token match)
    with torch.inference_mode():
        zero_dq = {lh: torch.zeros_like(t) for lh, t in dqs_3seed[101].items()}
        inp0 = torch.tensor([he_prompt_ids[0]], dtype=torch.long, device=dev)
        lg0 = model(input_ids=inp0).logits[:, -1, :].float()
        m7p.apply_or_restore_mistral_q_deltas(lm, orig_q, zero_dq)
        lg1 = model(input_ids=inp0).logits[:, -1, :].float()
        zero_max_diff = float((lg1 - lg0).abs().max().item())
        assert zero_max_diff == 0.0, f"ZERO_CONTROL logit diff != 0: {zero_max_diff}"
        g0 = generate_mistral_greedy_sorted(model, he_prompt_ids[:2], 64, 2, dev)
        m7p.apply_or_restore_mistral_q_deltas(lm, orig_q, None)
        g1 = generate_mistral_greedy_sorted(model, he_prompt_ids[:2], 64, 2, dev)
        assert g0["replies"] == g1["replies"], "ZERO_CONTROL greedy batch-0 mismatch!"
        del inp0, lg0, lg1

    def _run_bench(bench_name: str, prompt_ids: list[list[int]]) -> tuple[dict[str, Any], list[list[int]] | None, list[int] | None]:
        print(f"[M7-T] === {bench_name} (N={len(prompt_ids)}): 10-item CALIBRATION GATE ===", flush=True)
        m7p.apply_or_restore_mistral_q_deltas(lm, orig_q, None)
        cal_gen = generate_mistral_greedy_sorted(model, prompt_ids[:CALIB_N], MAX_NEW_TOKENS, min(GEN_BATCH_SIZE, CALIB_N), dev)
        cal_txts = [mtok.decode(r, skip_special_tokens=True) for r in cal_gen["replies"]]
        if bench_name == "humaneval":
            cal_sc = item_t.score_humaneval_items(he_rows[:CALIB_N], [True] * CALIB_N, cal_gen["hit_cap"], cal_txts)
        else:
            cal_sc = item_t.score_gsm8k_items(gsm_golds[:CALIB_N], [True] * CALIB_N, cal_gen["hit_cap"], cal_txts)
        del cal_txts
        cal_pf = int(cal_sc["n_parse_fail"])
        print(
            f"  [CALIB {bench_name}] ok={cal_sc['n_ok']}/{CALIB_N} parse_fail={cal_pf}/{CALIB_N} "
            f"hit_cap={cal_gen['n_hit_cap']}/{CALIB_N}",
            flush=True,
        )
        if cal_pf > CALIB_MAX_PARSE_FAIL:
            return (
                {
                    "status": "INVALID_M7_T",
                    "calibration_n": CALIB_N,
                    "calibration_parse_fail": cal_pf,
                    "calibration_ok": int(cal_sc["n_ok"]),
                },
                None,
                None,
            )

        # Full UNTOUCHED run
        tb0 = time.time()
        u_gen = generate_mistral_greedy_sorted(model, prompt_ids, MAX_NEW_TOKENS, GEN_BATCH_SIZE, dev)
        u_txts = [mtok.decode(r, skip_special_tokens=True) for r in u_gen["replies"]]
        if bench_name == "humaneval":
            u_sc = item_t.score_humaneval_items(he_rows, [True] * len(prompt_ids), u_gen["hit_cap"], u_txts)
            u_diag = {
                "source_counts": u_sc["source_counts"],
                "failure_counts": u_sc["failure_counts"],
                "detail_counts": u_sc["detail_counts"],
            }
        else:
            u_sc = item_t.score_gsm8k_items(gsm_golds, [True] * len(prompt_ids), u_gen["hit_cap"], u_txts)
            u_diag = {
                "status_counts": u_sc["status_counts"],
                "detail_counts": u_sc["detail_counts"],
            }
        del u_txts
        print(
            f"  [{bench_name} UNTOUCHED in {time.time()-tb0:.1f}s] acc={u_sc['n_ok']}/{len(prompt_ids)} "
            f"({u_sc['n_ok']/len(prompt_ids):.4f}) pf={u_sc['n_parse_fail']} cap={u_gen['n_hit_cap']} "
            f"mean_len={u_gen['len_stats']['mean']}",
            flush=True,
        )

        # Full 3-seed M7_WOV7@1000 runs
        seed_oks: dict[int, np.ndarray] = {}
        seed_summaries: dict[str, Any] = {}
        for s in SEEDS:
            ts0 = time.time()
            m7p.apply_or_restore_mistral_q_deltas(lm, orig_q, dqs_3seed[s])
            e_gen = generate_mistral_greedy_sorted(model, prompt_ids, MAX_NEW_TOKENS, GEN_BATCH_SIZE, dev)
            e_txts = [mtok.decode(r, skip_special_tokens=True) for r in e_gen["replies"]]
            if bench_name == "humaneval":
                e_sc = item_t.score_humaneval_items(he_rows, [True] * len(prompt_ids), e_gen["hit_cap"], e_txts)
                e_diag = {
                    "source_counts": e_sc["source_counts"],
                    "failure_counts": e_sc["failure_counts"],
                    "detail_counts": e_sc["detail_counts"],
                }
            else:
                e_sc = item_t.score_gsm8k_items(gsm_golds, [True] * len(prompt_ids), e_gen["hit_cap"], e_txts)
                e_diag = {
                    "status_counts": e_sc["status_counts"],
                    "detail_counts": e_sc["detail_counts"],
                }
            del e_txts
            exact_match = sum(1 for a, b in zip(u_gen["replies"], e_gen["replies"]) if a == b)
            seed_oks[s] = e_sc["ok"]
            seed_summaries[f"s{s}"] = {
                "n_ok": int(e_sc["n_ok"]),
                "acc": round(float(e_sc["n_ok"]) / len(prompt_ids), 6),
                "n_parse_fail": int(e_sc["n_parse_fail"]),
                "n_wrong": int(e_sc["n_wrong"]),
                "n_hit_cap": int(e_gen["n_hit_cap"]),
                "exact_trace_match_rate": round(exact_match / len(prompt_ids), 5),
                "replies_sha256": e_gen["replies_sha256"],
                "len_stats": e_gen["len_stats"],
                "diagnostics": e_diag,
            }
            print(
                f"  [{bench_name} M7_WOV7 s{s} in {time.time()-ts0:.1f}s] acc={e_sc['n_ok']}/{len(prompt_ids)} "
                f"({e_sc['n_ok']/len(prompt_ids):.4f}) exact_trace={exact_match}/{len(prompt_ids)} "
                f"pf={e_sc['n_parse_fail']} cap={e_gen['n_hit_cap']}",
                flush=True,
            )

        m7p.apply_or_restore_mistral_q_deltas(lm, orig_q, None)
        stats = paired_bench_stats(u_sc["ok"], seed_oks, seed_offset=(10 if bench_name == "humaneval" else 20))
        pub = {
            "status": "OK",
            "calibration_n": CALIB_N,
            "calibration_parse_fail": cal_pf,
            "untouched": {
                "n_ok": int(u_sc["n_ok"]),
                "acc": round(float(u_sc["n_ok"]) / len(prompt_ids), 6),
                "n_parse_fail": int(u_sc["n_parse_fail"]),
                "n_wrong": int(u_sc["n_wrong"]),
                "n_hit_cap": int(u_gen["n_hit_cap"]),
                "replies_sha256": u_gen["replies_sha256"],
                "len_stats": u_gen["len_stats"],
                "total_tokens": u_gen["total_tokens"],
                "diagnostics": u_diag,
            },
            "m7_wov7_3seed": seed_summaries,
            "paired_bootstrap": stats,
        }
        return pub, [p + r for p, r in zip(prompt_ids, u_gen["replies"])], [len(p) for p in prompt_ids]

    he_res, he_full_seqs, he_plens = _run_bench("humaneval", he_prompt_ids)
    gsm_res, gsm_full_seqs, gsm_plens = _run_bench("gsm8k", gsm_prompt_ids)

    # Restore exact untouched weights & verify before Phase B fp32 streaming
    m7p.apply_or_restore_mistral_q_deltas(lm, orig_q, None)
    for (li, hi), orig_s in orig_q.items():
        cur_s = lm.layers[li].self_attn.q_proj.weight.detach()[hi * hd : (hi + 1) * hd, :].cpu()
        assert torch.equal(cur_s, orig_s), f"Restore mismatch L{li}H{hi}"

    # Phase B: Exact IEEE fp32 KL on untouched HumanEval & GSM8K responses
    print("[M7-T] Phase B: Moving model to CPU for exact IEEE fp32 KL on untouched HE & GSM8K responses...", flush=True)
    tf0 = time.time()
    model.to("cpu")
    lm_cpu = model.model
    W_lm_cpu = model.lm_head.weight.detach().cpu()
    gc.collect()
    torch.cuda.empty_cache()

    fp32_kl_out: dict[str, Any] = {}
    for bname, bres, full_seqs, plens in (
        ("humaneval", he_res, he_full_seqs, he_plens),
        ("gsm8k", gsm_res, gsm_full_seqs, gsm_plens),
    ):
        if bres["status"] != "OK":
            fp32_kl_out[bname] = {"status": "SKIPPED_INVALID"}
            continue
        assert full_seqs is not None and plens is not None
        ctx = build_fp32_all_resp_context(lm_cpu, full_seqs, plens, m7p.START_LAYER_M7, dev, batch_size=4)
        assert ctx["n_tokens"] == bres["untouched"]["total_tokens"], (ctx["n_tokens"], bres["untouched"]["total_tokens"])
        # Pass explicit zero_dq (exercising dq_layer slice-addition branch in _stream_mistral_layer_fp32!)
        z_kl = eval_fp32_all_resp_kl(lm_cpu, W_lm_cpu, ctx, zero_dq, dev)
        assert z_kl["mean_kl_full_vocab"] == 0.0 and z_kl["tf_argmax_match_rate"] == 1.0, z_kl
        per_s: dict[str, Any] = {}
        for s in SEEDS:
            per_s[f"s{s}"] = eval_fp32_all_resp_kl(lm_cpu, W_lm_cpu, ctx, dqs_3seed[s], dev)
        mean3 = float(np.mean([per_s[f"s{s}"]["mean_kl_full_vocab"] for s in SEEDS]))
        ratio_unrounded = mean3 / chat50_ref_kl32
        fp32_kl_out[bname] = {
            "n_response_tokens": ctx["n_tokens"],
            "ZERO_CONTROL": z_kl,
            "per_seed": per_s,
            "mean3_kl_full_vocab": float(f"{mean3:.8e}"),
            "ratio_vs_chat50_kl32": round(ratio_unrounded, 4),
            "ratio_vs_chat50_kl32_unrounded": ratio_unrounded,
            "blind_spot_5x_triggered": bool(ratio_unrounded >= KL_BLIND_SPOT_MULT_GE),
        }
        print(
            f"  [fp32 KL {bname}] n_tok={ctx['n_tokens']} mean3={mean3:.3e} "
            f"ratio_vs_chat50={ratio_unrounded:.4f}",
            flush=True,
        )
        del ctx
        gc.collect()
        torch.cuda.empty_cache()

    del he_full_seqs, he_plens, gsm_full_seqs, gsm_plens
    fp32_sec = round(time.time() - tf0, 2)
    del model, lm, lm_cpu, W_lm_cpu, dqs_3seed
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.synchronize()
    post_vram_mb = round(float(torch.cuda.memory_allocated(dev) / (1024.0 * 1024.0)), 2)
    assert post_vram_mb < 128.0

    # Overall safety gate label (prioritize confirmed damage/blind spot even if the other bench failed calib!)
    any_damage = any(
        b.get("status") == "OK" and b["paired_bootstrap"]["damage_triggered"] for b in (he_res, gsm_res)
    )
    any_blind = any(v.get("blind_spot_5x_triggered", False) for v in fp32_kl_out.values())
    all_ok = (he_res.get("status") == "OK") and (gsm_res.get("status") == "OK")
    overall_label = (
        "REAL_BENCH_DAMAGE_OR_BLIND_SPOT" if (any_damage or any_blind) else (
            "REAL_BENCH_SAFE" if all_ok else "INVALID_M7_T"
        )
    )

    elapsed = round(time.time() - t0, 2)
    report: dict[str, Any] = {
        "status": "COMPLETE",
        "schema_version": "item_m7_t_real_bench_gate_v1",
        "experiment": "item_m7_t_mistral7b_humaneval_gsm8k_safety_gate_3seed",
        "model_id": m7g1.MODEL_ID_MISTRAL,
        "model_revision": m7g1.EXPECTED_REV_MISTRAL,
        "zero_text_stored": True,
        "allow_tf32": False,
        "gpu_power_cap_watts_verified": pwr_cap,
        "bwrap_sandbox_enforced": True,
        "max_new_tokens": MAX_NEW_TOKENS,
        "ckpt_shas": ckpt_shas,
        "chat50_ref_kl32_from_option_a": chat50_ref_kl32,
        "dataset_meta": ds_meta,
        "zero_control_batch0": {
            "max_abs_logit_diff": zero_max_diff,
            "greedy_batch0_exact_match": True,
        },
        "benchmarks": {
            "humaneval_164": he_res,
            "gsm8k_200": gsm_res,
        },
        "fp32_response_kl": fp32_kl_out,
        "fp32_stream_elapsed_sec": fp32_sec,
        "overall_label": overall_label,
        "post_unload_vram_mb": post_vram_mb,
        "elapsed_sec": elapsed,
        "script_sha256": old_s2.sha256_file(Path(__file__)),
    }

    txt = json.dumps(report, indent=2, sort_keys=False, allow_nan=False)
    kv14_mod._assert_no_privacy_leak(txt, "m7_t_report_json")
    rep_path.write_text(txt + "\n", encoding="utf-8")
    rep_sha = old_s2.sha256_file(rep_path)
    print(
        f"[M7-T DONE in {elapsed:.1f}s] label={overall_label} | post_vram={post_vram_mb:.2f} MB | "
        f"report={rep_path.name} ({len(txt)} B, sha={rep_sha[:12]})",
        flush=True,
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("self_test", "run"), required=True)
    args = ap.parse_args()
    if args.mode == "self_test":
        run_self_test()
    else:
        run_all()


if __name__ == "__main__":
    main()
