#!/usr/bin/env python3
"""Item Q8-RetGuard: Cross-Family Curvature-Only Function-Return Guard on Qwen/Qwen3-8B-Base (Q8_WOV8).

Scientific Motivation:
  1. Item Q8-G2 (92c32fd) achieved N = 3 model-family causal Q-row repair on Qwen/Qwen3-8B-Base
     (36L all-global GQA, WITH QK-norm, BPE, BASE model, 0.051% params):
       WEAK-8 = 0.9477 (+60.6 pp vs Q8_CTRL8), tbl2 = 0.9969 (+90.6 pp!), kv2 = 0.9938 (+88.8 pp),
       V_ALL_7 = 0.7563 (+20.7 pp), 0/30 missed c2: stay-out bars (worst_diff = 0.0000!),
       and prose50 fp32 KL = 2.096e-5 (0.612x Q8_CTRL8!).
  2. Crucially, Q8-G2 independently reproduced the EXACT SAME unguarded V:S3_scope_return drop
     (-36.25 pp: 1.000 -> 0.6375) seen in Gemma-4-E2B and Mistral-7B-Instruct — proving unguarded
     return-value nullspace intrusion is a universal N = 3 family phenomenon!
  3. On Mistral-7B-Instruct (Iter 8 & Iter 10: 98f391d / b54a066), adding a 0.98%-overhead
     curvature-only F_ret guard (160 disjoint synthetic return prompts across 4 non-isomorphic
     Python bodies, 0 assert/==, ZERO return task training, mu_ret = 50.0) lifted V:S3 +22.5/+27.5 pp
     (0.625 -> 0.850 pri / 0.819 raw), hit 0/30 missed c2: bars, reached V_ALL_7 = 0.8089, and
     lowered OASST2 KD to 0.953x!
  4. Test here (ZERO return task training, Mix A & kfac_q8_all16_bigdolly_1024_gen48.pt UNCHANGED):
       L_kfac = mu_kfac * F_mix(dQ) + mu_ret * F_ret(dQ)
     (A) Pre-train nullspace intrusion audit on saved unguarded Q8_WOV8@1000 delta(s) vs unit-norm
         random probe (does Qwen3-8B-Base exhibit the exact same ~100x-500x preferential intrusion?).
     (B) Train Q8_WOV8 with mu_ret (default 50.0) and measure whether V:S3 recovers toward 0.90+
         while preserving tbl2 ~0.99, WEAK-8 ~0.94+, 0/30 missed c2: bars, and lifting V_ALL_7 -> 0.80+!

Safety invariants:
  - 300 W GPU cap, TF32=False, zero_text_stored=True, 0 paper/ edits, privacy-clean JSON.
  - Pre-train untouched RETGUARD_160 gate (>= 0.90, mean P(space_220) < 0.01, top1_space220 == 0).
  - Exact 0.0 zero-delta & <= 1e-4 grad-checkpointing parity; exact 0.000e+00 Phase B fp32
    ZERO_CONTROL; atomic checkpoint saves with partial-overwrite guard; <128 MB residual VRAM.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import os
import platform
import random
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np

os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("TOKENIZERS_OFFLINE", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import run_exploratory_gemma4_e2b_it_audit_b_and_item_v_cuda as abv_mod  # noqa: E402
import run_exploratory_gemma4_e2b_it_g2_step2_train_cuda as old_s2  # noqa: E402
import run_exploratory_gemma4_e2b_it_item_kv14_frozen_key_alignment_cuda as kv14_mod  # noqa: E402
import run_exploratory_gemma4_e2b_it_item_w3s_small_dolly64_kfac_cuda as w3s_mod  # noqa: E402
import run_exploratory_mistral7b_it_item_m7_g2_3seed_option_a_cuda as opt_a  # noqa: E402
import run_exploratory_mistral7b_it_item_m7_g2_pilot_lr15_cuda as m7lr15  # noqa: E402
import run_exploratory_mistral7b_it_item_m7_g2_pilot_s101_wov7_cuda as m7p  # noqa: E402
import run_exploratory_mistral7b_it_item_m7_kfac_retguard_cuda as m7rg  # noqa: E402
import run_exploratory_mistral7b_it_item_m7_s3_bal_5050_cuda as m7bal  # noqa: E402
import run_exploratory_qwen3_8b_base_item_q8_g1_census_wov_cuda as q8g1  # noqa: E402
import run_exploratory_qwen3_8b_base_item_q8_g2_causal_repair_cuda as q8g2  # noqa: E402


# ---------------------------------------------------------------------------
# Pinned Constants & Cache Paths
# ---------------------------------------------------------------------------
SEED_Q8_RETGUARD_GEN = m7rg.SEED_RETGUARD_GEN  # Exact same 160 prompts as Mistral!
SEED_Q8_RETGUARD_MC = 20263051
SEED_Q8_RETGUARD_PROBE = 20263052
BOOT_SEED_Q8_RETGUARD = 20263053

N_RETGUARD_ITEMS = m7rg.N_RETGUARD_ITEMS  # 160 (all RAW for Qwen3-8B-Base!)
RETGUARD_MC_SAMPLES = q8g2.KFAC_MC_SAMPLES  # 2

DEFAULT_MU_KFAC = q8g2.DEFAULT_MU  # 2000.0
DEFAULT_MU_RET = 50.0  # Verified Mistral Pareto sweet spot
DEFAULT_LR = q8g2.DEFAULT_LR  # 1.5e-4
DEFAULT_STEPS = q8g2.DEFAULT_STEPS  # 1000
EARLY_STEP = q8g2.EARLY_STEP  # 500
WARMUP_STEPS = q8g2.WARMUP_STEPS  # 30
COSINE_MIN_MULT = q8g2.COSINE_MIN_MULT  # 0.1

Q8_WOV8_HEADS = q8g2.Q8_WOV8_HEADS
Q8_WOV8_LAYERS = q8g2.Q8_TOUCHED_LAYERS  # (28, 29, 32, 33)


def format_mu_tag(prefix: str, val: float) -> str:
    if abs(val - round(val)) < 1e-9:
        return f"{prefix}{int(round(val))}"
    return m7rg.format_float_tag(prefix, val)


def q8_retguard_cache_dir() -> Path:
    return Path.home() / "systemone" / "saved_livesync_ckpts" / "qwen3_8b_base_item_q8_retguard"


def q8_retguard_kfac_cache_path() -> Path:
    return q8_retguard_cache_dir() / "kfac_retguard_160_q8_wov8.pt"


def run_ckpt_dir(mu_ret: float, lr_peak: float, seed: int) -> Path:
    tag = f"q8_wov8_{format_mu_tag('mr', mu_ret)}_{m7rg.format_float_tag('lr', lr_peak)}_s{seed}"
    return q8_retguard_cache_dir() / tag


def default_report_path(mu_ret: float, lr_peak: float, seed: int) -> Path:
    tag = f"{format_mu_tag('mr', mu_ret)}_{m7rg.format_float_tag('lr', lr_peak)}_s{seed}"
    return (
        SCRIPT_DIR.parent
        / "v4_reasoning_unlock"
        / f"exploratory_qwen3_8b_base_item_q8_retguard_{tag}_report.json"
    )


# ---------------------------------------------------------------------------
# Build Exact Disjoint RETGUARD_160 Pool in Qwen3-8B-Base RAW BPE Format
# ---------------------------------------------------------------------------
def build_q8_retguard_160_pool(qtok: Any, tok_info: dict[str, Any]) -> dict[str, Any]:
    """Generate the exact 160 disjoint 4-body Python return prompts encoded in Qwen3 RAW BPE."""
    disj_audit = m7rg.assert_retguard_pool_disjointness()
    rng = random.Random(SEED_Q8_RETGUARD_GEN)
    d10 = [int(x) for x in tok_info["d10_tids"]]
    sp_tid = int(tok_info["space_220_tid"])

    seen_raw: set[str] = set()
    seqs: list[list[int]] = []
    gold_tids: list[int] = []
    comp_digits: list[int] = []
    templates: list[str] = []

    n_per_tmpl = N_RETGUARD_ITEMS // len(m7rg.RETGUARD_TEMPLATES)
    assert n_per_tmpl * len(m7rg.RETGUARD_TEMPLATES) == N_RETGUARD_ITEMS and n_per_tmpl % 4 == 0

    for tmpl in m7rg.RETGUARD_TEMPLATES:
        for i in range(n_per_tmpl):
            order = "before" if (i % 2 == 0) else "after"
            while True:
                v_q, v_d = rng.sample(list(m7rg.RETGUARD_VARS), 2)
                fn = rng.choice(m7rg.RETGUARD_FUNCS)
                d_out, d_d1, d_in, d_d2 = rng.sample(list(range(1, 10)), 4)

                if tmpl == "ret_val_res":
                    def_blk = [f"def {fn}():", f"    {v_d} = {d_d1}", f"    {v_q} = {d_in}", f"    return {v_q}"]
                    outer_blk = [f"{v_q} = {d_out}"]
                    tail = [f"res = {fn}()", "# Value of res: "]
                elif tmpl == "ret_print_out":
                    def_blk = [f"def {fn}():", f"    return {d_in}"]
                    outer_blk = [f"{v_q} = {d_out}", f"{v_d} = {d_d1}"]
                    tail = [f"print({fn}())  # output: "]
                elif tmpl == "ret_eval_to":
                    def_blk = [f"def {fn}():", f"    {v_d} = {d_in}", f"    return {v_d}"]
                    outer_blk = [f"{v_q} = {d_out}", f"{v_q} = {d_d2}"]
                    tail = [f"# {fn}() evaluates to "]
                else:
                    assert tmpl == "ret_got_digit"
                    def_blk = [f"def {fn}(arg_p={d_d1}):", f"    {v_q} = {d_in}", f"    return {v_q}"]
                    outer_blk = [f"{v_q} = {d_out}"]
                    tail = [f"got = {fn}()", "# Returned digit: "]

                code_lines = (outer_blk + def_blk) if order == "before" else (def_blk + outer_blk)
                rp = "\n".join(code_lines + tail)
                assert "assert" not in rp.lower() and "==" not in rp
                if rp not in seen_raw:
                    seen_raw.add(rp)
                    break

            m7rg._verify_python_return_exec(code_lines, fn, d_in)

            ids = [int(x) for x in qtok.encode(rp, add_special_tokens=False)]
            assert len(ids) >= 8 and ids[-1] == sp_tid, (tmpl, ids[-3:])
            for dig in range(0, 10):
                enc_cat = [int(x) for x in qtok.encode(rp + str(dig), add_special_tokens=False)]
                assert enc_cat == ids + [d10[dig]], f"Qwen3 BPE concat parity failed on {tmpl} digit {dig}"
                assert d10[dig] != sp_tid

            seqs.append(ids)
            gold_tids.append(int(d10[d_in]))
            comp_digits.append(d_out)
            templates.append(tmpl)

    assert len(seqs) == N_RETGUARD_ITEMS
    h_ids = hashlib.sha256()
    for s, g, c, tm in zip(seqs, gold_tids, comp_digits, templates):
        h_ids.update(f"raw|{tm}|{g}|{c}|".encode("utf-8"))
        h_ids.update(np.asarray(s, dtype=np.int32).tobytes())

    return {
        "seqs": seqs,
        "gold_tids": gold_tids,
        "comp_digits": comp_digits,
        "templates": templates,
        "raw_prompts_set": seen_raw,
        "pool_sha256": h_ids.hexdigest(),
        "disjointness_audit": disj_audit,
    }


def verify_q8_retguard_zero_overlap(ret_pool: dict[str, Any], cpu: dict[str, Any]) -> dict[str, Any]:
    eval_seq_set = {tuple(r["ids_raw"]) for r in cpu["records"]}
    ret_seq_set = {tuple(s) for s in ret_pool["seqs"]}
    assert len(ret_seq_set) == N_RETGUARD_ITEMS
    assert len(ret_seq_set & eval_seq_set) == 0, "Overlap with Q8 eval!"
    assert len(ret_seq_set & {tuple(s) for s in cpu["tr_ids"]}) == 0, "Overlap with Mix A!"
    assert len(ret_seq_set & {tuple(s) for s in cpu["xs_ids"]}) == 0, "Overlap with X_struct!"
    assert len(ret_seq_set & {tuple(s) for s in cpu["dolly_ids"]}) == 0, "Overlap with Dolly-1024!"
    assert len(ret_seq_set & {tuple(s) for s in cpu["prose50_ids"]}) == 0, "Overlap with prose50!"
    assert len(ret_seq_set & {tuple(s) for s in cpu["kd_fresh_ids"]}) == 0, "Overlap with KD fresh!"

    v_items = abv_mod.generate_item_v_dataset(abv_mod.SEED_V_GEN, abv_mod.N_PER_CELL)
    v_raws = {str(it["raw_prompt"]) for it in v_items}
    v_canon = {m7rg._canonicalize_retguard_prompt(rp) for rp in v_raws}
    ret_raws = ret_pool["raw_prompts_set"]
    ret_canon = {m7rg._canonicalize_retguard_prompt(rp) for rp in ret_raws}
    assert len(ret_raws & v_raws) == 0, "Exact raw overlap with Item V!"
    assert len(ret_canon & v_canon) == 0, "Canonical template overlap with Item V!"
    n_canon = len(ret_canon)
    del v_items, v_raws, v_canon, ret_canon, ret_pool["raw_prompts_set"]
    return {
        "eval_seq_overlap": 0,
        "train_seq_overlap": 0,
        "xstruct_seq_overlap": 0,
        "dolly_seq_overlap": 0,
        "prose_kd_seq_overlap": 0,
        "item_v_raw_overlap": 0,
        "item_v_canonical_template_overlap": 0,
        "n_distinct_canonical_templates": n_canon,
        "n_retguard_items": N_RETGUARD_ITEMS,
        "pool_sha256": ret_pool["pool_sha256"],
    }


def eval_q8_retguard_160(
    lm: Any,
    W_lm: Any,
    ret_pool: dict[str, Any],
    tok_info: dict[str, Any],
    dev: Any,
    batch_size: int = 16,
) -> dict[str, Any]:
    import torch
    import torch.nn.functional as F

    seqs = ret_pool["seqs"]
    golds = ret_pool["gold_tids"]
    comps = ret_pool["comp_digits"]
    d10 = [int(x) for x in tok_info["d10_tids"]]
    sp_tid = int(tok_info["space_220_tid"])
    pad_id = int(tok_info["pad_id_used"])

    n = len(seqs)
    ok_top1 = 0
    ok_d10 = 0
    said_comp = 0
    top1_sp = 0
    p_sp_sum = 0.0
    p_d10_sum = 0.0
    d10_t = torch.tensor(d10, dtype=torch.long, device=dev)

    with torch.inference_mode():
        for st in range(0, n, batch_size):
            b_seqs = seqs[st : st + batch_size]
            B = len(b_seqs)
            L = max(len(s) for s in b_seqs)
            inp = torch.full((B, L), pad_id, dtype=torch.long, device=dev)
            att = torch.zeros((B, L), dtype=torch.long, device=dev)
            lp = torch.tensor([len(s) - 1 for s in b_seqs], dtype=torch.long, device=dev)
            for j, s in enumerate(b_seqs):
                inp[j, : len(s)] = torch.tensor(s, dtype=torch.long)
                att[j, : len(s)] = 1
            h_last = lm(input_ids=inp, attention_mask=att, use_cache=False).last_hidden_state[
                torch.arange(B, device=dev), lp, :
            ]
            lgt = F.linear(h_last.to(W_lm.dtype), W_lm).float()
            probs = F.softmax(lgt, dim=-1)
            top1 = lgt.argmax(dim=-1).tolist()
            d10_arg = lgt[:, d10_t].argmax(dim=-1).tolist()
            p_sp = probs[:, sp_tid].tolist()
            p_d10 = probs[:, d10_t].sum(dim=-1).tolist()
            for j in range(B):
                idx = st + j
                g_tid = golds[idx]
                c_tid = d10[comps[idx]]
                if top1[j] == g_tid:
                    ok_top1 += 1
                if d10[d10_arg[j]] == g_tid:
                    ok_d10 += 1
                if top1[j] == c_tid:
                    said_comp += 1
                if top1[j] == sp_tid:
                    top1_sp += 1
                p_sp_sum += float(p_sp[j])
                p_d10_sum += float(p_d10[j])
            del inp, att, lp, h_last, lgt, probs

    return {
        "n_items": n,
        "acc_top1": round(ok_top1 / n, 6),
        "acc_d10_restricted": round(ok_d10 / n, 6),
        "said_comp_rate": round(said_comp / n, 6),
        "mean_p_space220": float(f"{(p_sp_sum / n):.4e}"),
        "top1_space220_rate": round(top1_sp / n, 6),
        "mean_p_d10": round(p_d10_sum / n, 5),
    }


# ---------------------------------------------------------------------------
# Build or Load Cached True-Fisher F_ret on Q8_WOV8 (L28..33)
# ---------------------------------------------------------------------------
def build_or_load_q8_retguard_kfac(
    lm: Any,
    W_lm: Any,
    ret_pool: dict[str, Any],
    untouched_ret_stats: dict[str, Any],
    dev: Any,
) -> tuple[dict[int, Any], dict[tuple[int, int], Any], dict[str, Any], str]:
    import torch

    cache_path = q8_retguard_kfac_cache_path()
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    if cache_path.is_file():
        pl = torch.load(cache_path, map_location="cpu", weights_only=False)
        assert pl.get("pool_sha256") == ret_pool["pool_sha256"]
        assert int(pl.get("pos_cnt", -1)) == N_RETGUARD_ITEMS
        assert int(pl.get("draw_cnt", -1)) == N_RETGUARD_ITEMS * RETGUARD_MC_SAMPLES
        assert int(pl.get("seed_retguard_mc", -1)) == SEED_Q8_RETGUARD_MC
        assert pl.get("model_revision") == q8g1.EXPECTED_REV_QWEN8B
        assert tuple((int(x[0]), int(x[1])) for x in pl["heads"]) == Q8_WOV8_HEADS
        assert tuple(int(x) for x in pl["layers"]) == Q8_WOV8_LAYERS
        A_ret = {int(k): v.float().cpu() for k, v in pl["A_ret"].items()}
        G_ret = {(int(k[0]), int(k[1])): v.float().cpu() for k, v in pl["G_ret"].items()}
        for li in Q8_WOV8_LAYERS:
            assert A_ret[li].shape == (q8g1.Q8_HIDDEN_SIZE, q8g1.Q8_HIDDEN_SIZE) and torch.isfinite(A_ret[li]).all()
        for lh in Q8_WOV8_HEADS:
            assert G_ret[lh].shape == (q8g1.Q8_HEAD_DIM, q8g1.Q8_HEAD_DIM) and torch.isfinite(G_ret[lh]).all()
        sha = old_s2.sha256_file(cache_path)
        meta = dict(pl["meta"])
        meta["loaded_from_cache"] = True
        return A_ret, G_ret, meta, sha

    print(
        f"[Q8-RetGuard] Accumulating true-Fisher F_ret on {N_RETGUARD_ITEMS} disjoint return prompts "
        f"(Q8_WOV8, L28..35, MC={RETGUARD_MC_SAMPLES})...",
        flush=True,
    )
    t0 = time.time()
    gen_kf = torch.Generator(device=dev).manual_seed(SEED_Q8_RETGUARD_MC)

    def _sel_last(_st: int, b_seqs: list[list[int]]) -> tuple[list[int], list[int]]:
        return list(range(len(b_seqs))), [len(s) - 1 for s in b_seqs]

    A_f64, G_f64, pos_cnt, draw_cnt = q8g2.accumulate_q8_kfac_part(
        lm, W_lm, ret_pool["seqs"], _sel_last,
        Q8_WOV8_HEADS, Q8_WOV8_LAYERS, q8g2.START_LAYER_Q8,
        RETGUARD_MC_SAMPLES, gen_kf, dev, batch_size=8,
    )
    assert pos_cnt == N_RETGUARD_ITEMS and draw_cnt == N_RETGUARD_ITEMS * RETGUARD_MC_SAMPLES

    a_traces: dict[str, float] = {}
    g_traces: dict[str, float] = {}
    g_min_eigs: dict[str, float] = {}
    for li in Q8_WOV8_LAYERS:
        assert torch.isfinite(A_f64[li]).all()
        tr_a = float(torch.trace(A_f64[li]).item())
        assert tr_a > 0.0
        a_traces[f"L{li}"] = round(tr_a, 4)
    for (li, hi) in Q8_WOV8_HEADS:
        hn = f"L{li}H{hi}"
        assert torch.isfinite(G_f64[(li, hi)]).all()
        eigs = torch.linalg.eigvalsh(G_f64[(li, hi)])
        me = float(eigs[0].item())
        tr_g = float(torch.trace(G_f64[(li, hi)]).item())
        assert me >= -1e-10 and tr_g > 0.0, (hn, me, tr_g)
        g_traces[hn] = float(f"{tr_g:.6e}")
        g_min_eigs[hn] = float(f"{me:.3e}")

    A_ret_f32 = {li: A_f64[li].to(torch.float32).cpu() for li in Q8_WOV8_LAYERS}
    G_ret_f32 = {lh: G_f64[lh].to(torch.float32).cpu() for lh in Q8_WOV8_HEADS}
    meta = {
        "loaded_from_cache": False,
        "pos_cnt": pos_cnt,
        "draw_cnt": draw_cnt,
        "mc_samples": RETGUARD_MC_SAMPLES,
        "seed_retguard_gen": SEED_Q8_RETGUARD_GEN,
        "seed_retguard_mc": SEED_Q8_RETGUARD_MC,
        "pool_sha256": ret_pool["pool_sha256"],
        "untouched_retguard_stats": untouched_ret_stats,
        "A_trace_by_layer": a_traces,
        "G_trace_by_head": g_traces,
        "G_min_eig_by_head": g_min_eigs,
        "build_elapsed_sec": round(time.time() - t0, 2),
    }
    old_s2.atomic_torch_save(
        cache_path,
        {
            "pool_sha256": ret_pool["pool_sha256"],
            "pos_cnt": pos_cnt,
            "draw_cnt": draw_cnt,
            "seed_retguard_mc": SEED_Q8_RETGUARD_MC,
            "model_revision": q8g1.EXPECTED_REV_QWEN8B,
            "heads": [[l, h] for (l, h) in Q8_WOV8_HEADS],
            "layers": list(Q8_WOV8_LAYERS),
            "A_ret": A_ret_f32,
            "G_ret": G_ret_f32,
            "meta": meta,
        },
    )
    sha = old_s2.sha256_file(cache_path)
    del A_f64, G_f64
    return A_ret_f32, G_ret_f32, meta, sha


# ---------------------------------------------------------------------------
# Pre-Train Nullspace Intrusion Audit (Saved Unguarded Q8_WOV8 vs Unit Probe)
# ---------------------------------------------------------------------------
def run_q8_nullspace_intrusion_audit(
    A_mix_cpu_f32: dict[int, Any],
    G_mix_cpu_f32: dict[tuple[int, int], Any],
    A_parts_cpu_f32: dict[str, dict[int, Any]],
    G_parts_cpu_f32: dict[str, dict[tuple[int, int], Any]],
    A_ret_cpu_f32: dict[int, Any],
    G_ret_cpu_f32: dict[tuple[int, int], Any],
    mu_kfac: float,
    mu_ret: float,
    saved_deltas: dict[str, dict[tuple[int, int], Any]],
) -> dict[str, Any]:
    import torch

    g_pr = torch.Generator(device="cpu").manual_seed(SEED_Q8_RETGUARD_PROBE)
    raw_probe = {
        lh: torch.randn((q8g1.Q8_HEAD_DIM, q8g1.Q8_HIDDEN_SIZE), generator=g_pr, dtype=torch.float32)
        for lh in Q8_WOV8_HEADS
    }
    nrm = math.sqrt(sum(float(v.pow(2).sum().item()) for v in raw_probe.values()))
    unit_probe = {lh: v / nrm for lh, v in raw_probe.items()}

    def _score_one(dq_map: dict[tuple[int, int], Any]) -> tuple[dict[str, Any], float]:
        bd = m7p.eval_kfac_breakdown(
            dq_map, A_mix_cpu_f32, G_mix_cpu_f32, A_parts_cpu_f32, G_parts_cpu_f32, Q8_WOV8_HEADS
        )
        fp_mix = float(bd["fpen_mixed_total"])
        fp_xs = float(bd["fpen_by_part_raw"]["xstruct"])
        fp_ch = float(bd["fpen_by_part_raw"]["chat"])
        fp_ret, fp_ret_by_h = m7rg.eval_ret_kfac_cpu(dq_map, A_ret_cpu_f32, G_ret_cpu_f32, Q8_WOV8_HEADS)
        r_ret_xs = fp_ret / max(fp_xs, 1e-30)
        rec = {
            "delta_l2": round(float(bd["delta_l2"]), 5),
            "fp_mix": float(f"{fp_mix:.6e}"),
            "fp_xstruct": float(f"{fp_xs:.6e}"),
            "fp_chat": float(f"{fp_ch:.6e}"),
            "fp_ret": fp_ret,
            "fp_ret_by_head": fp_ret_by_h,
            "ratio_ret_over_xstruct": float(f"{r_ret_xs:.6e}"),
            "weighted_mu_ret_over_mu_mix": float(f"{(mu_ret * fp_ret) / max(mu_kfac * fp_mix, 1e-30):.6e}"),
        }
        return rec, r_ret_xs

    probe_s, pr_xs = _score_one(unit_probe)
    out: dict[str, Any] = {"unit_norm_random_probe": probe_s}
    for name, dq in saved_deltas.items():
        sc, sc_xs = _score_one(dq)
        sc["intrusion_mult_ret_vs_xstruct"] = round(sc_xs / max(pr_xs, 1e-30), 2)
        out[name] = sc
    return out


# ---------------------------------------------------------------------------
# Verified Q8 Unguarded Checkpoint Loader & Resume Guard
# ---------------------------------------------------------------------------
def load_verified_q8_unguarded_ckpt(
    ckpt_path: Path,
    seed: int,
    expected_kfac_sha: str | None = None,
) -> dict[tuple[int, int], Any]:
    import torch

    assert ckpt_path.is_file(), f"Missing Q8 unguarded checkpoint: {ckpt_path}"
    pl = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    assert pl.get("arm") == "Q8_WOV8", pl.get("arm")
    assert int(pl.get("seed", -1)) == seed, (pl.get("seed"), seed)
    assert int(pl.get("rng_seed", -1)) == q8g2.TRAIN_RNG_BY_SEED[seed]
    assert int(pl.get("step", -1)) == DEFAULT_STEPS, pl.get("step")
    assert abs(float(pl.get("lr_peak", -1.0)) - DEFAULT_LR) < 1e-12
    assert abs(float(pl.get("mu_kfac", -1.0)) - DEFAULT_MU_KFAC) < 1e-9
    if expected_kfac_sha is not None:
        assert pl.get("kfac_sha256") == expected_kfac_sha, (pl.get("kfac_sha256"), expected_kfac_sha)
    assert tuple((int(x[0]), int(x[1])) for x in pl["heads"]) == Q8_WOV8_HEADS
    dq: dict[tuple[int, int], Any] = {}
    for (li, hi) in Q8_WOV8_HEADS:
        t = pl["dq"][f"{li}:{hi}"].float().cpu()
        assert t.shape == (q8g1.Q8_HEAD_DIM, q8g1.Q8_HIDDEN_SIZE) and torch.isfinite(t).all()
        dq[(li, hi)] = t
    return dq


def try_resume_q8_retguard_ckpts(
    p500: Path,
    p1000: Path,
    heads: tuple[tuple[int, int], ...],
    seed: int,
    rng_seed: int,
    arm_tag: str,
    lr_peak: float,
    mu_kfac: float,
    mu_ret: float,
    base_kfac_sha: str,
    ret_kfac_sha: str,
) -> tuple[dict[tuple[int, int], Any], dict[tuple[int, int], Any], dict[str, Any]] | None:
    import torch

    if not (p500.is_file() and p1000.is_file()):
        return None
    pl5 = torch.load(p500, map_location="cpu", weights_only=False)
    pl10 = torch.load(p1000, map_location="cpu", weights_only=False)
    for pl, exp_step in ((pl5, EARLY_STEP), (pl10, DEFAULT_STEPS)):
        assert pl.get("arm") == arm_tag
        assert int(pl.get("seed", -1)) == seed
        assert int(pl.get("rng_seed", -1)) == rng_seed
        assert int(pl.get("step", -1)) == exp_step
        assert abs(float(pl.get("lr_peak", -1.0)) - lr_peak) < 1e-12
        assert abs(float(pl.get("mu_kfac", -1.0)) - mu_kfac) < 1e-9
        assert abs(float(pl.get("mu_ret", -1.0)) - mu_ret) < 1e-9
        assert pl.get("base_kfac_sha256") == base_kfac_sha
        assert pl.get("retguard_kfac_sha256") == ret_kfac_sha
        assert tuple((int(x[0]), int(x[1])) for x in pl["heads"]) == heads
    dq5 = {(li, hi): pl5["dq"][f"{li}:{hi}"].float().cpu() for (li, hi) in heads}
    dq10 = {(li, hi): pl10["dq"][f"{li}:{hi}"].float().cpu() for (li, hi) in heads}
    for dm in (dq5, dq10):
        for lh in heads:
            assert dm[lh].shape == (q8g1.Q8_HEAD_DIM, q8g1.Q8_HIDDEN_SIZE) and torch.isfinite(dm[lh]).all()
    info = {
        "arm": arm_tag, "seed": seed, "rng_seed": rng_seed,
        "n_trainable_params": q8g2.EXPECTED_Q8_ARM_PARAMS,
        "lr_peak": lr_peak, "mu_kfac": mu_kfac, "mu_ret": mu_ret,
        "resumed_from_verified_ckpts": True,
        "step500_ckpt_sha256": old_s2.sha256_file(p500),
        "step1000_ckpt_sha256": old_s2.sha256_file(p1000),
        "history": pl10.get("history", []),
    }
    return dq5, dq10, info


def train_one_seed_q8_retguard(
    lm: Any,
    W_lm: Any,
    heads: tuple[tuple[int, int], ...],
    layers: tuple[int, ...],
    lr_peak: float,
    mu_kfac: float,
    mu_ret: float,
    A_mix_cpu_f32: dict[int, Any],
    G_mix_cpu_f32: dict[tuple[int, int], Any],
    A_parts_cpu_f32: dict[str, dict[int, Any]],
    G_parts_cpu_f32: dict[str, dict[tuple[int, int], Any]],
    A_ret_cpu_f32: dict[int, Any],
    G_ret_cpu_f32: dict[tuple[int, int], Any],
    base_kfac_sha: str,
    ret_kfac_sha: str,
    tr_ids: list[list[int]],
    tr_ans: list[int],
    seed: int,
    rng_seed: int,
    p500: Path,
    p1000: Path,
    arm_tag: str,
    dev: Any,
) -> tuple[dict[tuple[int, int], Any], dict[tuple[int, int], Any], dict[str, Any]]:
    import torch
    import torch.nn.functional as F

    A_mix_gpu = {li: A_mix_cpu_f32[li].to(dev) for li in layers}
    G_mix_gpu = {lh: G_mix_cpu_f32[lh].to(dev) for lh in heads}
    A_ret_gpu = {li: A_ret_cpu_f32[li].to(dev) for li in layers}
    G_ret_gpu = {lh: G_ret_cpu_f32[lh].to(dev) for lh in heads}

    n_tr = len(tr_ids)
    torch.manual_seed(rng_seed)
    rng = np.random.default_rng(rng_seed)
    lk_perm = rng.permutation(n_tr)
    lk_ptr = 0

    train_hist: list[dict[str, Any]] = []
    dq_500: dict[tuple[int, int], Any] = {}
    dq_1000: dict[tuple[int, int], Any] = {}
    t_tr0 = time.time()
    torch.cuda.reset_peak_memory_stats(dev)

    with q8g2.sparse_q8_qrow_patch(lm, heads, dev) as sp:
        n_params = sum(int(p.numel()) for p in sp["params"])
        assert n_params == q8g2.EXPECTED_Q8_ARM_PARAMS, (n_params, q8g2.EXPECTED_Q8_ARM_PARAMS)

        # 1. Exact 0.0 zero-delta gate
        h_p0, cos0, sin0, ok0, lp0 = q8g2._q8_prefix_to_layer(lm, tr_ids[:2], q8g2.START_LAYER_Q8, dev)
        with torch.inference_mode():
            sp["enabled"] = False
            o0 = q8g2._q8_forward_from_layer(lm, h_p0, cos0, sin0, ok0, q8g2.START_LAYER_Q8, use_checkpoint=False)
            sp["enabled"] = True
            o1 = q8g2._q8_forward_from_layer(lm, h_p0, cos0, sin0, ok0, q8g2.START_LAYER_Q8, use_checkpoint=False)
            assert float((o1 - o0).abs().max().item()) == 0.0

        # 2. Gradient-checkpointing parity on ALL 8 heads
        ans0 = torch.tensor(tr_ans[:2], dtype=torch.long, device=dev)
        o_nc = q8g2._q8_forward_from_layer(lm, h_p0, cos0, sin0, ok0, q8g2.START_LAYER_Q8, use_checkpoint=False)
        l_nc = F.cross_entropy(F.linear(o_nc[torch.arange(2, device=dev), lp0, :].to(W_lm.dtype), W_lm).float(), ans0)
        g_nc = torch.autograd.grad(l_nc, sp["params"])
        o_ck = q8g2._q8_forward_from_layer(lm, h_p0, cos0, sin0, ok0, q8g2.START_LAYER_Q8, use_checkpoint=True)
        l_ck = F.cross_entropy(F.linear(o_ck[torch.arange(2, device=dev), lp0, :].to(W_lm.dtype), W_lm).float(), ans0)
        g_ck = torch.autograd.grad(l_ck, sp["params"])
        max_gdiff = max(float((a - b).abs().max().item()) for a, b in zip(g_nc, g_ck))
        assert all(float(g.abs().max().item()) > 0.0 for g in g_ck) and max_gdiff <= 1e-4, max_gdiff
        del h_p0, cos0, sin0, ok0, lp0, o0, o1, ans0, o_nc, l_nc, g_nc, o_ck, l_ck, g_ck

        opt = torch.optim.AdamW(sp["params"], lr=lr_peak, weight_decay=m7p.PILOT_WEIGHT_DECAY)
        for step in range(1, DEFAULT_STEPS + 1):
            cur_lr = m7lr15.cosine_lr_custom(step, DEFAULT_STEPS, lr_peak, WARMUP_STEPS, COSINE_MIN_MULT)
            for pg in opt.param_groups:
                pg["lr"] = cur_lr
            opt.zero_grad(set_to_none=True)
            s_ce = 0.0
            for _ga in range(m7p.PILOT_GRAD_ACCUM):
                if lk_ptr + m7p.PILOT_LOOKUP_MB > n_tr:
                    lk_perm = rng.permutation(n_tr)
                    lk_ptr = 0
                b_ix = lk_perm[lk_ptr : lk_ptr + m7p.PILOT_LOOKUP_MB]
                lk_ptr += m7p.PILOT_LOOKUP_MB
                b_seqs = [tr_ids[int(j)] for j in b_ix]
                b_ans = torch.tensor([tr_ans[int(j)] for j in b_ix], dtype=torch.long, device=dev)
                h_pre, cos_b, sin_b, ok_b, lp_b = q8g2._q8_prefix_to_layer(lm, b_seqs, q8g2.START_LAYER_Q8, dev)
                h_fin = q8g2._q8_forward_from_layer(lm, h_pre, cos_b, sin_b, ok_b, q8g2.START_LAYER_Q8, use_checkpoint=True)
                lgt = F.linear(h_fin[torch.arange(len(b_seqs), device=dev), lp_b, :].to(W_lm.dtype), W_lm).float()
                loss_ce = F.cross_entropy(lgt, b_ans) / float(m7p.PILOT_GRAD_ACCUM)
                loss_ce.backward()
                s_ce += float(loss_ce.item())
                del h_pre, cos_b, sin_b, ok_b, lp_b, h_fin, lgt, loss_ce

            dq_gpu = sp["dq"]
            fp_mix_t = torch.zeros((), dtype=torch.float32, device=dev)
            fp_ret_t = torch.zeros((), dtype=torch.float32, device=dev)
            for (li, hi) in heads:
                dt = dq_gpu[(li, hi)]
                fp_mix_t = fp_mix_t + m7p.kfac_quad_penalty(dt, G_mix_gpu[(li, hi)], A_mix_gpu[li])
                fp_ret_t = fp_ret_t + m7p.kfac_quad_penalty(dt, G_ret_gpu[(li, hi)], A_ret_gpu[li])
            fpen_mix_pre = float(fp_mix_t.item())
            fpen_ret_pre = float(fp_ret_t.item())
            loss_pen = (float(mu_kfac) * fp_mix_t) + (float(mu_ret) * fp_ret_t)
            loss_pen.backward()
            del fp_mix_t, fp_ret_t, loss_pen

            gnorm = float(torch.nn.utils.clip_grad_norm_(sp["params"], m7p.PILOT_GRAD_CLIP).item())
            assert math.isfinite(s_ce) and math.isfinite(fpen_mix_pre) and math.isfinite(fpen_ret_pre) and math.isfinite(gnorm)
            opt.step()

            if step in (1, 50, 100, 250, 500, 700, 1000):
                with torch.no_grad():
                    dq_snap = {lh: sp["dq"][lh].detach().cpu().float() for lh in heads}
                bd = m7p.eval_kfac_breakdown(dq_snap, A_mix_cpu_f32, G_mix_cpu_f32, A_parts_cpu_f32, G_parts_cpu_f32, heads)
                fp_ret_post, _ = m7rg.eval_ret_kfac_cpu(dq_snap, A_ret_cpu_f32, G_ret_cpu_f32, heads)
                row = {
                    "step": step, "lr": round(cur_lr, 8), "loss_ce": round(s_ce, 5),
                    "mu_mix_fpen_pre": round(float(mu_kfac) * fpen_mix_pre, 5),
                    "mu_ret_fpen_pre": round(float(mu_ret) * fpen_ret_pre, 5),
                    "fp_mix": float(f"{float(bd['fpen_mixed_total']):.6e}"),
                    "fp_ret_raw": fp_ret_post,
                    "dq_l2": round(float(bd["delta_l2"]), 5),
                    "gnorm_raw": round(gnorm, 4),
                }
                train_hist.append(row)
                print(
                    f"    [{arm_tag} s{seed} step {step:4d}] ce={s_ce:.4f} mu_mix={row['mu_mix_fpen_pre']:.4f} "
                    f"mu_ret={row['mu_ret_fpen_pre']:.4f} fp_ret={fp_ret_post:.2e} ||dQ||={bd['delta_l2']:.3f} gnorm={gnorm:.2f}",
                    flush=True,
                )

            if step == EARLY_STEP:
                with torch.no_grad():
                    dq_500 = {lh: sp["dq"][lh].detach().cpu().float().clone() for lh in heads}
                old_s2.atomic_torch_save(
                    p500,
                    {
                        "arm": arm_tag, "seed": seed, "rng_seed": rng_seed, "step": EARLY_STEP,
                        "lr_peak": lr_peak, "mu_kfac": mu_kfac, "mu_ret": mu_ret,
                        "base_kfac_sha256": base_kfac_sha, "retguard_kfac_sha256": ret_kfac_sha,
                        "heads": [[l, h] for (l, h) in heads],
                        "dq": {f"{l}:{h}": v for (l, h), v in dq_500.items()},
                    },
                )
            elif step == DEFAULT_STEPS:
                with torch.no_grad():
                    dq_1000 = {lh: sp["dq"][lh].detach().cpu().float().clone() for lh in heads}
                old_s2.atomic_torch_save(
                    p1000,
                    {
                        "arm": arm_tag, "seed": seed, "rng_seed": rng_seed, "step": DEFAULT_STEPS,
                        "lr_peak": lr_peak, "mu_kfac": mu_kfac, "mu_ret": mu_ret,
                        "base_kfac_sha256": base_kfac_sha, "retguard_kfac_sha256": ret_kfac_sha,
                        "heads": [[l, h] for (l, h) in heads],
                        "dq": {f"{l}:{h}": v for (l, h), v in dq_1000.items()},
                        "history": train_hist,
                    },
                )
        del opt

    del A_mix_gpu, G_mix_gpu, A_ret_gpu, G_ret_gpu, sp
    gc.collect()
    torch.cuda.empty_cache()
    peak_gb = round(float(torch.cuda.max_memory_allocated(dev)) / (1024.0 ** 3), 2)
    info = {
        "arm": arm_tag, "seed": seed, "rng_seed": rng_seed,
        "n_trainable_params": q8g2.EXPECTED_Q8_ARM_PARAMS,
        "lr_peak": lr_peak, "mu_kfac": mu_kfac, "mu_ret": mu_ret,
        "resumed_from_verified_ckpts": False,
        "grad_ckpt_max_diff": float(f"{max_gdiff:.3e}"),
        "train_elapsed_sec": round(time.time() - t_tr0, 2),
        "train_peak_vram_gb": peak_gb,
        "step500_ckpt_sha256": old_s2.sha256_file(p500),
        "step1000_ckpt_sha256": old_s2.sha256_file(p1000),
        "history": train_hist,
    }
    return dq_500, dq_1000, info


# ---------------------------------------------------------------------------
# CPU Self-Test (--mode self_test)
# ---------------------------------------------------------------------------
def run_self_test(mu_ret: float, lr_peak: float, seed: int, report_path: Path) -> None:
    import torch
    from transformers import AutoTokenizer

    assert seed in q8g2.TRAIN_RNG_BY_SEED
    assert math.isfinite(mu_ret) and mu_ret >= 0.0 and math.isfinite(lr_peak) and lr_peak > 0.0
    assert "paper" not in report_path.resolve().parts, "HARD_BLOCK: zero paper/ writes allowed!"
    if platform.system() == "Linux":
        assert w3s_mod.assert_gpu_power_cap_le_300w(300.01) <= 300.01

    assert q8g2.kfac_cache_path().is_file(), f"Missing cached Q8 K-FAC: {q8g2.kfac_cache_path()}"
    p_unguarded_s = q8g2.default_ckpt_dir(DEFAULT_LR, DEFAULT_MU_KFAC) / f"q8_wov8_s{seed}_step1000.pt"
    dq_chk = load_verified_q8_unguarded_ckpt(p_unguarded_s, seed, expected_kfac_sha=old_s2.sha256_file(q8g2.kfac_cache_path()))
    assert len(dq_chk) == len(Q8_WOV8_HEADS)

    snap = q8g1.qwen8b_snapshot_dir()
    qtok = AutoTokenizer.from_pretrained(str(snap), local_files_only=True)
    tok_info = q8g1.verify_qwen8b_tokenizer_hygiene(qtok)
    cpu = q8g2.build_all_q8_cpu_inputs(qtok, tok_info)
    ret_pool = build_q8_retguard_160_pool(qtok, tok_info)
    ov_audit = verify_q8_retguard_zero_overlap(ret_pool, cpu)
    assert ov_audit["eval_seq_overlap"] == 0 and ov_audit["item_v_canonical_template_overlap"] == 0

    # Analytic 2-term K-FAC autograd parity test
    rng = torch.Generator().manual_seed(88)
    hd, hs = q8g1.Q8_HEAD_DIM, q8g1.Q8_HIDDEN_SIZE
    dq = torch.randn(hd, hs, generator=rng, dtype=torch.float32, requires_grad=True)
    M1, N1 = torch.randn(hd, 8, generator=rng), torch.randn(hs, 8, generator=rng)
    M2, N2 = torch.randn(hd, 8, generator=rng), torch.randn(hs, 8, generator=rng)
    G1, A1, G2, A2 = M1 @ M1.T, N1 @ N1.T, M2 @ M2.T, N2 @ N2.T
    loss2 = DEFAULT_MU_KFAC * m7p.kfac_quad_penalty(dq, G1, A1) + max(1.0, mu_ret) * m7p.kfac_quad_penalty(dq, G2, A2)
    g_auto = torch.autograd.grad(loss2, dq)[0]
    with torch.no_grad():
        g_ana = DEFAULT_MU_KFAC * (G1 @ dq @ A1) + max(1.0, mu_ret) * (G2 @ dq @ A2)
        rel_err = float((g_auto - g_ana).abs().max().item() / max(float(g_ana.abs().max().item()), 1e-12))
    assert rel_err < 1e-5, rel_err

    arm_tag = f"Q8_WOV8_{format_mu_tag('mr', mu_ret)}"
    synth_dq = {lh: torch.zeros((hd, hs), dtype=torch.float32) for lh in Q8_WOV8_HEADS}
    with tempfile.TemporaryDirectory() as td:
        p5, p10 = Path(td) / "s500.pt", Path(td) / "s1000.pt"
        for tp, stp in ((p5, EARLY_STEP), (p10, DEFAULT_STEPS)):
            torch.save(
                {
                    "arm": arm_tag, "seed": seed, "rng_seed": q8g2.TRAIN_RNG_BY_SEED[seed], "step": stp,
                    "lr_peak": lr_peak, "mu_kfac": DEFAULT_MU_KFAC, "mu_ret": mu_ret,
                    "base_kfac_sha256": "bsha", "retguard_kfac_sha256": "rsha",
                    "heads": [[l, h] for (l, h) in Q8_WOV8_HEADS],
                    "dq": {f"{l}:{h}": synth_dq[(l, h)] for (l, h) in Q8_WOV8_HEADS},
                    "history": [],
                },
                tp,
            )
        assert try_resume_q8_retguard_ckpts(
            p5, p10, Q8_WOV8_HEADS, seed, q8g2.TRAIN_RNG_BY_SEED[seed], arm_tag,
            lr_peak, DEFAULT_MU_KFAC, mu_ret, "bsha", "rsha"
        ) is not None
        caught = False
        try:
            try_resume_q8_retguard_ckpts(
                p5, p10, Q8_WOV8_HEADS, seed, q8g2.TRAIN_RNG_BY_SEED[seed], arm_tag,
                lr_peak, DEFAULT_MU_KFAC, mu_ret + 1.0, "bsha", "rsha"
            )
        except AssertionError:
            caught = True
        assert caught

    kv14_mod._assert_no_privacy_leak(Path(__file__).read_text(encoding="utf-8"), "q8_retguard_self_script")
    kv14_mod._assert_no_privacy_leak(json.dumps(ov_audit), "q8_retguard_self_audit")
    print(
        f"SELF_TEST_OK: Item Q8-RetGuard ({arm_tag}, s{seed}, lr={lr_peak:.1e}) | "
        f"160 RAW RETGUARD disjoint (0 eval/MixA/Xstruct/Dolly/ItemV overlap, 100% BPE parity), "
        f"2-term K-FAC autograd ({rel_err:.2e}) + resume guard verified | privacy clean.",
        flush=True,
    )


# ---------------------------------------------------------------------------
# Main Run (--mode run)
# ---------------------------------------------------------------------------
def run_all(mu_ret: float, lr_peak: float, seed: int, report_path: Path) -> None:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    t0 = time.time()
    assert seed in q8g2.TRAIN_RNG_BY_SEED
    assert math.isfinite(mu_ret) and mu_ret >= 0.0 and math.isfinite(lr_peak) and lr_peak > 0.0
    assert platform.system() == "Linux" and torch.cuda.is_available()
    assert "paper" not in report_path.resolve().parts, "HARD_BLOCK: zero paper/ writes allowed!"
    pwr_cap = w3s_mod.assert_gpu_power_cap_le_300w(300.01)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    assert not torch.backends.cuda.matmul.allow_tf32 and not torch.backends.cudnn.allow_tf32

    snap = q8g1.qwen8b_snapshot_dir()
    qtok = AutoTokenizer.from_pretrained(str(snap), local_files_only=True)
    tok_info = q8g1.verify_qwen8b_tokenizer_hygiene(qtok)
    cpu = q8g2.build_all_q8_cpu_inputs(qtok, tok_info)
    ret_pool = build_q8_retguard_160_pool(qtok, tok_info)
    ov_audit = verify_q8_retguard_zero_overlap(ret_pool, cpu)

    print(f"[Q8-RetGuard] Loading {q8g1.MODEL_ID_QWEN8B} (bf16, sdpa, pwr_cap={pwr_cap:.1f}W)...", flush=True)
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
    hd = q8g1.Q8_HEAD_DIM
    orig_q_slices = {
        (li, hi): lm.layers[li].self_attn.q_proj.weight.detach()[hi * hd : (hi + 1) * hd, :].cpu().clone()
        for (li, hi) in Q8_WOV8_HEADS
    }

    # Load cached Q8 shared 16-head K-FAC (subset to Q8_WOV8!)
    A_mix_all, G_mix_all, A_parts_all, G_parts_all, base_kfac_meta, base_kfac_sha = q8g2.build_or_load_q8_all16_kfac(
        model, cpu, dev
    )
    A_mix_cpu_f32 = {li: A_mix_all[li] for li in Q8_WOV8_LAYERS}
    G_mix_cpu_f32 = {lh: G_mix_all[lh] for lh in Q8_WOV8_HEADS}
    A_parts_cpu_f32 = {pk: {li: pv[li] for li in Q8_WOV8_LAYERS} for pk, pv in A_parts_all.items()}
    G_parts_cpu_f32 = {pk: {lh: pv[lh] for lh in Q8_WOV8_HEADS} for pk, pv in G_parts_all.items()}

    # Load saved unguarded Q8_WOV8 deltas with full provenance & kfac_sha256 validation!
    base_ckpt_dir = q8g2.default_ckpt_dir(DEFAULT_LR, DEFAULT_MU_KFAC)
    saved_deltas: dict[str, dict[tuple[int, int], Any]] = {}
    for s_chk in (101, 102, 103):
        p_u = base_ckpt_dir / f"q8_wov8_s{s_chk}_step1000.pt"
        if p_u.is_file():
            saved_deltas[f"unguarded_q8_wov8_s{s_chk}_step1000"] = load_verified_q8_unguarded_ckpt(
                p_u, s_chk, expected_kfac_sha=base_kfac_sha
            )
    assert f"unguarded_q8_wov8_s{seed}_step1000" in saved_deltas, (
        f"Missing unguarded q8_wov8_s{seed}_step1000.pt in {base_ckpt_dir}"
    )
    dq_unguarded_same_seed = saved_deltas[f"unguarded_q8_wov8_s{seed}_step1000"]

    # Gate 1: Verify untouched Qwen3-8B-Base solves RETGUARD_160 cleanly (>= 0.90, mean_p_space220 < 0.01, top1 == 0)
    ret_eval_base = eval_q8_retguard_160(lm, W_lm, ret_pool, tok_info, dev)
    print(f"[Q8-RetGuard] Untouched RETGUARD_160: {ret_eval_base}", flush=True)
    assert ret_eval_base["acc_top1"] >= 0.90, ret_eval_base
    assert float(ret_eval_base["mean_p_space220"]) < 0.01 and float(ret_eval_base["top1_space220_rate"]) == 0.0, ret_eval_base

    # Build/load cached F_ret & run pre-train nullspace intrusion audit!
    A_ret_cpu_f32, G_ret_cpu_f32, ret_kfac_meta, ret_kfac_sha = build_or_load_q8_retguard_kfac(
        lm, W_lm, ret_pool, ret_eval_base, dev
    )
    nullspace_audit = run_q8_nullspace_intrusion_audit(
        A_mix_cpu_f32, G_mix_cpu_f32, A_parts_cpu_f32, G_parts_cpu_f32,
        A_ret_cpu_f32, G_ret_cpu_f32, DEFAULT_MU_KFAC, mu_ret, saved_deltas,
    )
    print(f"[Q8-RetGuard] Pre-train F_ret audit: {json.dumps(nullspace_audit, allow_nan=False)}", flush=True)

    # Reference untouched greedy continuations on prose50_raw & kd_fresh_raw (exact 2-tuple return!)
    prose50_reps, prose50_rep_sha = q8g2.batch_greedy_generate_qwen8b(model, cpu["prose50_ids"], 48, 10, dev)
    kd_reps, kd_rep_sha = q8g2.batch_greedy_generate_qwen8b(model, cpu["kd_fresh_ids"], 48, 20, dev)
    prose50_full = [p + r for p, r in zip(cpu["prose50_ids"], prose50_reps)]
    prose50_plens = [len(p) for p in cpu["prose50_ids"]]
    kd_full = [p + r for p, r in zip(cpu["kd_fresh_ids"], kd_reps)]
    kd_plens = [len(p) for p in cpu["kd_fresh_ids"]]

    ev_base, _ = q8g2.eval_q8_bf16_arm(
        model, cpu["records"], cpu["slice_indices"], cpu["wt2_eval_raw"], cpu["prose50_ids"], prose50_reps, dev
    )
    assert int(ev_base["bf16_greedy_prose50"]["n_identical_of_50"]) == 50

    # Also score unguarded same-seed checkpoint for exact paired item bootstrap!
    q8g2.apply_or_restore_q8_q_deltas(lm, orig_q_slices, dq_unguarded_same_seed)
    ev_unguarded, hits_unguarded = q8g2.eval_q8_bf16_arm(
        model, cpu["records"], cpu["slice_indices"], cpu["wt2_eval_raw"], cpu["prose50_ids"], prose50_reps, dev
    )
    ret_eval_unguarded = eval_q8_retguard_160(lm, W_lm, ret_pool, tok_info, dev)
    stayout_unguarded = m7bal.compute_stayout_bars(ev_base["cost_30_nested"], ev_unguarded["cost_30_nested"])
    q8g2.apply_or_restore_q8_q_deltas(lm, orig_q_slices, None)

    # Train (or resume verified) additive Q8_WOV8 + F_ret
    arm_tag = f"Q8_WOV8_{format_mu_tag('mr', mu_ret)}"
    cdir = run_ckpt_dir(mu_ret, lr_peak, seed)
    cdir.mkdir(parents=True, exist_ok=True)
    p500, p1000 = cdir / "step500.pt", cdir / "step1000.pt"
    rng_seed = q8g2.TRAIN_RNG_BY_SEED[seed]

    resumed = try_resume_q8_retguard_ckpts(
        p500, p1000, Q8_WOV8_HEADS, seed, rng_seed, arm_tag,
        lr_peak, DEFAULT_MU_KFAC, mu_ret, base_kfac_sha, ret_kfac_sha,
    )
    if resumed is not None:
        print(f"[Q8-RetGuard] Resuming verified checkpoints from {cdir.name}...", flush=True)
        dq_500, dq_1000, tr_info = resumed
    else:
        assert not p500.exists() and not p1000.exists(), (
            f"Refusing overwrite of partial checkpoints: p500={p500.exists()}, p1000={p1000.exists()}"
        )
        print(f"[Q8-RetGuard] Training {arm_tag} s{seed} (lr={lr_peak:.1e}, mu={DEFAULT_MU_KFAC}, mu_ret={mu_ret})...", flush=True)
        dq_500, dq_1000, tr_info = train_one_seed_q8_retguard(
            lm, W_lm, Q8_WOV8_HEADS, Q8_WOV8_LAYERS, lr_peak, DEFAULT_MU_KFAC, mu_ret,
            A_mix_cpu_f32, G_mix_cpu_f32, A_parts_cpu_f32, G_parts_cpu_f32,
            A_ret_cpu_f32, G_ret_cpu_f32, base_kfac_sha, ret_kfac_sha,
            cpu["tr_ids"], cpu["tr_ans"], seed, rng_seed, p500, p1000, arm_tag, dev,
        )

    # Full bf16 evals (STEP500 & STEP1000)
    q8g2.apply_or_restore_q8_q_deltas(lm, orig_q_slices, dq_500)
    ev_500, _ = q8g2.eval_q8_bf16_arm(
        model, cpu["records"], cpu["slice_indices"], cpu["wt2_eval_raw"], cpu["prose50_ids"], prose50_reps, dev
    )
    ret_eval_500 = eval_q8_retguard_160(lm, W_lm, ret_pool, tok_info, dev)
    stayout_500 = m7bal.compute_stayout_bars(ev_base["cost_30_nested"], ev_500["cost_30_nested"])

    q8g2.apply_or_restore_q8_q_deltas(lm, orig_q_slices, dq_1000)
    ev_1000, hits_1000 = q8g2.eval_q8_bf16_arm(
        model, cpu["records"], cpu["slice_indices"], cpu["wt2_eval_raw"], cpu["prose50_ids"], prose50_reps, dev
    )
    ret_eval_1000 = eval_q8_retguard_160(lm, W_lm, ret_pool, tok_info, dev)
    stayout_1000 = m7bal.compute_stayout_bars(ev_base["cost_30_nested"], ev_1000["cost_30_nested"])

    # Restore untouched & verify bit-exact before moving model to CPU for Phase B fp32 streaming!
    q8g2.apply_or_restore_q8_q_deltas(lm, orig_q_slices, None)
    for (li, hi), orig_s in orig_q_slices.items():
        cur_s = lm.layers[li].self_attn.q_proj.weight.detach()[hi * hd : (hi + 1) * hd, :].cpu()
        assert torch.equal(cur_s, orig_s), f"Restore mismatch at L{li}H{hi}"

    # Phase B: Exact IEEE fp32 layer-streamed KL on prose50_raw & kd_fresh_raw (exact 3-tuple return!)
    print("[Q8-RetGuard] Phase B: Exact IEEE fp32 KL on prose50_raw & OASST2 kd_fresh_raw...", flush=True)
    model_cpu = model.to("cpu")
    del model, lm, W_lm, cpu
    gc.collect()
    torch.cuda.empty_cache()

    lm_cpu = model_cpu.model
    W_lm_cpu = model_cpu.lm_head.weight.detach()
    zero_dq = {lh: torch.zeros_like(t) for lh, t in dq_1000.items()}

    p50_ctx = q8g2.build_q8_fp32_stream_context(lm_cpu, prose50_full, prose50_plens, q8g2.START_LAYER_Q8, dev, batch_size=10)
    kd_ctx = q8g2.build_q8_fp32_stream_context(lm_cpu, kd_full, kd_plens, q8g2.START_LAYER_Q8, dev, batch_size=10)

    kl_p50_z, _, p50_tc = q8g2.eval_q8_fp32_stream_kl(lm_cpu, W_lm_cpu, p50_ctx, zero_dq, dev)
    kl_kd_z, _, kd_tc = q8g2.eval_q8_fp32_stream_kl(lm_cpu, W_lm_cpu, kd_ctx, zero_dq, dev)
    assert kl_p50_z["kl_full_32"] == 0.0 and kl_p50_z["tf_id48_identical_rate"] == 1.0
    assert kl_kd_z["kl_full_32"] == 0.0 and kl_kd_z["tf_id48_identical_rate"] == 1.0

    kl_p50_u, p50_sum_u, p50_tc_u = q8g2.eval_q8_fp32_stream_kl(lm_cpu, W_lm_cpu, p50_ctx, dq_unguarded_same_seed, dev)
    kl_p50_500, _, p50_tc_5 = q8g2.eval_q8_fp32_stream_kl(lm_cpu, W_lm_cpu, p50_ctx, dq_500, dev)
    kl_p50_1000, p50_sum_1000, p50_tc_10 = q8g2.eval_q8_fp32_stream_kl(lm_cpu, W_lm_cpu, p50_ctx, dq_1000, dev)
    assert np.array_equal(p50_tc, p50_tc_u) and np.array_equal(p50_tc, p50_tc_5) and np.array_equal(p50_tc, p50_tc_10)

    kl_kd_u, kd_sum_u, kd_tc_u = q8g2.eval_q8_fp32_stream_kl(lm_cpu, W_lm_cpu, kd_ctx, dq_unguarded_same_seed, dev)
    kl_kd_500, _, kd_tc_5 = q8g2.eval_q8_fp32_stream_kl(lm_cpu, W_lm_cpu, kd_ctx, dq_500, dev)
    kl_kd_1000, kd_sum_1000, kd_tc_10 = q8g2.eval_q8_fp32_stream_kl(lm_cpu, W_lm_cpu, kd_ctx, dq_1000, dev)
    assert np.array_equal(kd_tc, kd_tc_u) and np.array_equal(kd_tc, kd_tc_5) and np.array_equal(kd_tc, kd_tc_10)

    del model_cpu, lm_cpu, W_lm_cpu, p50_ctx, kd_ctx
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.synchronize()
    res_mb = round(torch.cuda.memory_allocated(dev) / (1024.0 ** 2), 2)
    assert res_mb < 128.0

    def _cat(hmap: dict[str, Any], cells: tuple[str, ...]) -> np.ndarray:
        return np.concatenate([hmap[c] for c in cells], axis=0)[None, :]

    paired_vs_unguarded = {
        "WEAK8_top1": opt_a.paired_item_bootstrap_diff(_cat(hits_1000, q8g1.WEAK8_CELLS), _cat(hits_unguarded, q8g1.WEAK8_CELLS), BOOT_SEED_Q8_RETGUARD),
        "table_rows_2_top1": opt_a.paired_item_bootstrap_diff(_cat(hits_1000, ("s3a:table_rows_not_recent", "s3a:table_rows_recent")), _cat(hits_unguarded, ("s3a:table_rows_not_recent", "s3a:table_rows_recent")), BOOT_SEED_Q8_RETGUARD + 1),
        "V_ALL_7_top1": opt_a.paired_item_bootstrap_diff(_cat(hits_1000, q8g1.ITEM_V_CELLS_7), _cat(hits_unguarded, q8g1.ITEM_V_CELLS_7), BOOT_SEED_Q8_RETGUARD + 2),
        "V:S1_scope_shapes": opt_a.paired_item_bootstrap_diff(_cat(hits_1000, ("V:S1_scope_shapes",)), _cat(hits_unguarded, ("V:S1_scope_shapes",)), BOOT_SEED_Q8_RETGUARD + 3),
        "V:S3_scope_return": opt_a.paired_item_bootstrap_diff(_cat(hits_1000, ("V:S3_scope_return",)), _cat(hits_unguarded, ("V:S3_scope_return",)), BOOT_SEED_Q8_RETGUARD + 4),
        "prose50_kl32_ratio": opt_a.paired_prompt_kl_bootstrap(p50_sum_1000[None, :], p50_sum_u[None, :], p50_tc, BOOT_SEED_Q8_RETGUARD + 5),
        "kd_fresh_kl32_ratio": opt_a.paired_prompt_kl_bootstrap(kd_sum_1000[None, :], kd_sum_u[None, :], kd_tc, BOOT_SEED_Q8_RETGUARD + 6),
    }

    report = {
        "schema": "exploratory_qwen3_8b_base_item_q8_retguard_v1",
        "experiment": f"Item Q8-RetGuard ({arm_tag}, s{seed})",
        "model_id": q8g1.MODEL_ID_QWEN8B,
        "model_revision": q8g1.EXPECTED_REV_QWEN8B,
        "zero_text_stored": True,
        "hardware_and_safety": {
            "gpu_power_cap_w": pwr_cap,
            "tf32_enabled": False,
            "residual_vram_mb_post_unload": res_mb,
            "total_elapsed_sec": round(time.time() - t0, 2),
        },
        "config": {
            "arm_tag": arm_tag,
            "heads": [f"L{l}H{h}" for l, h in Q8_WOV8_HEADS],
            "n_params": q8g2.EXPECTED_Q8_ARM_PARAMS,
            "mix": "raw_mix_a_unchanged_zero_return_task_training",
            "base_kfac_sha256": base_kfac_sha,
            "retguard_kfac_sha256": ret_kfac_sha,
            "lr_peak": lr_peak,
            "mu_kfac": DEFAULT_MU_KFAC,
            "mu_ret": mu_ret,
            "steps": DEFAULT_STEPS,
            "seed": seed,
            "prose50_ref_sha256": prose50_rep_sha,
            "kd_fresh_ref_sha256": kd_rep_sha,
            "ckpt_500_sha256": old_s2.sha256_file(p500),
            "ckpt_1000_sha256": old_s2.sha256_file(p1000),
        },
        "retguard_pool_and_kfac": {
            "disjointness_audit": ret_pool["disjointness_audit"],
            "zero_overlap_audit": ov_audit,
            "base_kfac_meta": base_kfac_meta,
            "ret_kfac_meta": ret_kfac_meta,
            "pre_train_nullspace_intrusion_audit": nullspace_audit,
        },
        "train_info": tr_info,
        "bf16_evals": {
            "UNTOUCHED": ev_base,
            "UNGUARDED_STEP1000": ev_unguarded,
            "STEP500": ev_500,
            "STEP1000": ev_1000,
        },
        "retguard_160_evals": {
            "UNTOUCHED": ret_eval_base,
            "UNGUARDED_STEP1000": ret_eval_unguarded,
            "STEP500": ret_eval_500,
            "STEP1000": ret_eval_1000,
        },
        "stayout_bars": {
            "UNGUARDED_STEP1000": stayout_unguarded,
            "STEP500": stayout_500,
            "STEP1000": stayout_1000,
        },
        "fp32_stream_kl_evals": {
            "prose50_raw": {"ZERO_CONTROL": kl_p50_z, "UNGUARDED_STEP1000": kl_p50_u, "STEP500": kl_p50_500, "STEP1000": kl_p50_1000},
            "kd_fresh_raw": {"ZERO_CONTROL": kl_kd_z, "UNGUARDED_STEP1000": kl_kd_u, "STEP500": kl_kd_500, "STEP1000": kl_kd_1000},
        },
        "paired_bootstrap_vs_unguarded_same_seed": paired_vs_unguarded,
        "script_sha256": old_s2.sha256_file(Path(__file__)),
    }

    txt = json.dumps(report, indent=2, allow_nan=False)
    kv14_mod._assert_no_privacy_leak(txt, "q8_retguard_report_json")
    report_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_p = report_path.with_suffix(report_path.suffix + ".tmp")
    tmp_p.write_text(txt + "\n", encoding="utf-8")
    os.replace(tmp_p, report_path)
    rep_sha = old_s2.sha256_file(report_path)

    a10 = ev_1000["aggregates"]
    s3_u = float(ev_unguarded["per_cell_raw"]["V:S3_scope_return"])
    s3_g = float(ev_1000["per_cell_raw"]["V:S3_scope_return"])
    s1_g = float(ev_1000["per_cell_raw"]["V:S1_scope_shapes"])
    print(
        f"[Q8-RetGuard DONE in {time.time()-t0:.1f}s] WEAK8={a10['WEAK8_top1']:.4f} tbl2={a10['table_rows_2_top1']:.4f} "
        f"V7={a10['V_ALL_7_top1']:.4f} | V:S3 {s3_u:.4f}->{s3_g:.4f} V:S1={s1_g:.4f} | "
        f"missed_c2={stayout_1000['n_missed']} | prose50_kl={kl_p50_1000['kl_full_32']:.3e} "
        f"({kl_p50_1000['kl_full_32']/max(kl_p50_u['kl_full_32'], 1e-30):.3f}x unguarded) | "
        f"report={report_path.name} (sha={rep_sha[:12]})",
        flush=True,
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("self_test", "run"), required=True)
    ap.add_argument("--mu-ret", type=float, default=DEFAULT_MU_RET)
    ap.add_argument("--lr", type=float, default=DEFAULT_LR)
    ap.add_argument("--seed", type=int, choices=list(q8g2.TRAIN_RNG_BY_SEED.keys()), default=101)
    ap.add_argument("--report-path", type=str, default="")
    args = ap.parse_args()
    rp = Path(args.report_path) if args.report_path else default_report_path(args.mu_ret, args.lr, args.seed)
    if args.mode == "self_test":
        run_self_test(args.mu_ret, args.lr, args.seed, rp)
    else:
        run_all(args.mu_ret, args.lr, args.seed, rp)


if __name__ == "__main__":
    main()
