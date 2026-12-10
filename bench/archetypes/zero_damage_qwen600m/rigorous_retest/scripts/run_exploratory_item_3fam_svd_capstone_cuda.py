#!/usr/bin/env python3
"""Item 3Fam-SVD-Capstone: Cross-Family 3-Seed Post-Hoc SVD Compression & Multi-Domain
Curvature Tail-Cancellation Test across ALL 9 Verified Curvature-Guarded Champions:
  1. Gemma-4-E2B-it       (UNION6,  W3-RetGuard mr100,          s101..s103, mixed 256/512 head_dim)
  2. Qwen/Qwen3-8B-Base   (Q8_WOV8, Q8-RetGuard mr250,          s101..s103, QK-norm BASE model)
  3. Mistral-7B-Instruct  (M7_WOV7, M7-CodeMathRet mr50 mg100,  s101..s103, 4-suite real-world KL)

Scientific Questions Answered (ZERO training, forward-only):
  (Q1) Tail-Cancellation vs Clean-Subspace Hypothesis:
       Do additive multi-domain K-FAC curvature guards (F_ret, F_gsm) steer the top-r singular
       directions themselves into the shared nullspace, OR do they place protective counter-terms
       in singular ranks > 8 so truncating to r=8 spikes F_ret / F_gsm curvature & real-world KL?
  (Q2) Exact Behavior + Safety + IEEE fp32 KL Tradeoff Curve across r in {2, 4, 8, 16, FULL}:
       At every rank r (no Frobenius rescaling, exact fp64 SVD), score BOTH task/safety accuracy
       (WEAK-8, table_rows_2, V_ALL_7, V:T1+T2, V:S1, V:S3, alias_chain:B / 30 c2: stay-out bars)
       AND exact K-FAC curvature (F_mix, F_ret, F_gsm) AND exact IEEE fp32 KL across ALL suites:
         - Gemma:   chat50 (L15 tail, id32/id48)
         - Qwen3:   prose50_raw + OASST2 kd_fresh_raw
         - Mistral: chat50 + OASST2 kd_fresh + GSM8K-200 (45,314 tok) + HumanEval-164 (24,276 tok)
  (Q3) Effective Parameter Budget & 3-Seed Paired 10k-Bootstrap vs FULL:
       Can all 3 guarded champions be compressed post-hoc to rank-8 (~0.003%-0.005% of LM
       parameters) while preserving skill, stay-out bars, and multi-domain fp32 KL compression?

Safety & Reproducibility Invariants:
  - 300 W GPU cap enforced, TF32=False, zero_text_stored=True, 0 paper/ edits, privacy-clean JSON
    verified via kv14_mod._assert_no_privacy_leak on both script source & serialized JSON report.
  - Strict SHA-256 provenance verification on all 9 checkpoints & all 7 cached K-FAC files.
  - Exact r=FULL parity assertions against committed s101..s103 reports for all 3 model families.
  - Exact 0.000e+00 Phase B fp32 ZERO_CONTROL (with explicit zero_dq, scale=1.0) across every KL
    suite; <128 MB residual VRAM after each model phase (one model loaded at a time).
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
os.environ.setdefault("TOKENIZERS_OFFLINE", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import run_exploratory_gap_census_and_teacher_aim_cuda as gc_mod  # noqa: E402
import run_exploratory_gemma4_e2b_it_audit_b_and_item_v_cuda as abv_mod  # noqa: E402
import run_exploratory_gemma4_e2b_it_chat50_fp32_cuda as c50_mod  # noqa: E402
import run_exploratory_gemma4_e2b_it_g1_find_cuda as g1_mod  # noqa: E402
import run_exploratory_gemma4_e2b_it_g2_step1_stack_cuda as g2s1_mod  # noqa: E402
import run_exploratory_gemma4_e2b_it_g2_step2_train_cuda as old_s2  # noqa: E402
import run_exploratory_gemma4_e2b_it_g2_step2_v0935_cuda as v0935  # noqa: E402
import run_exploratory_gemma4_e2b_it_item_kv14_frozen_key_alignment_cuda as kv14_mod  # noqa: E402
import run_exploratory_gemma4_e2b_it_item_t_thinking_gate_cuda as item_t  # noqa: E402
import run_exploratory_gemma4_e2b_it_item_w2_1000steps_cuda as w2_mod  # noqa: E402
import run_exploratory_gemma4_e2b_it_item_w3_bigchat_kfac_cuda as w3_mod  # noqa: E402
import run_exploratory_gemma4_e2b_it_item_w3_retguard_cuda as w3rg  # noqa: E402
import run_exploratory_gemma4_e2b_it_item_w3s_small_dolly64_kfac_cuda as w3s_mod  # noqa: E402
import run_exploratory_gemma4_e2b_it_testb_replay_fisher_cuda as tb_mod  # noqa: E402
import run_exploratory_gemma4_e2b_repair_pilot_cuda as gp_mod  # noqa: E402
import run_exploratory_mistral7b_it_item_m7_g1_gap_census_cuda as m7g1  # noqa: E402
import run_exploratory_mistral7b_it_item_m7_g2_3seed_option_a_cuda as opt_a  # noqa: E402
import run_exploratory_mistral7b_it_item_m7_g2_pilot_lr15_cuda as m7lr15  # noqa: E402
import run_exploratory_mistral7b_it_item_m7_g2_pilot_s101_wov7_cuda as m7p  # noqa: E402
import run_exploratory_mistral7b_it_item_m7_k2_relay_alignment_cuda as m7k2  # noqa: E402
import run_exploratory_mistral7b_it_item_m7_kfac_codemathret_cuda as m7cmr  # noqa: E402
import run_exploratory_mistral7b_it_item_m7_kfac_retguard_cuda as m7rg  # noqa: E402
import run_exploratory_mistral7b_it_item_m7_s3_bal_5050_cuda as m7bal  # noqa: E402
import run_exploratory_mistral7b_it_item_m7_t_real_bench_gate_cuda as m7t  # noqa: E402
import run_exploratory_qwen3_8b_base_item_q8_g1_census_wov_cuda as q8g1  # noqa: E402
import run_exploratory_qwen3_8b_base_item_q8_g2_causal_repair_cuda as q8g2  # noqa: E402
import run_exploratory_qwen3_8b_base_item_q8_retguard_cuda as q8rg  # noqa: E402


# ---------------------------------------------------------------------------
# Pinned Constants & Report Path
# ---------------------------------------------------------------------------
MODEL_ID_GEMMA_E2B_IT = "google/gemma-4-E2B-it"
SEEDS_3: tuple[int, ...] = (101, 102, 103)
RANKS: tuple[int | None, ...] = (2, 4, 8, 16, None)  # None -> exact unmodified FULL
RANK_LABELS: tuple[str, ...] = ("r2", "r4", "r8", "r16", "FULL")

GEMMA_MU_RET = 100.0
Q8_MU_RET = 250.0
M7_MU_RET = 50.0
M7_MU_GSM = 100.0

BOOT_SEED_CAPSTONE = 20263081  # Unused deterministic bootstrap seed


def default_report_path() -> Path:
    return (
        SCRIPT_DIR.parent
        / "v4_reasoning_unlock"
        / "exploratory_item_3fam_svd_capstone_report.json"
    )


def rank_label(r: int | None) -> str:
    return "FULL" if r is None else f"r{int(r)}"


# ---------------------------------------------------------------------------
# Pure-Math Helpers: Checkpoint Loading, fp64 K-FAC Quadratic, SVD & Effective Params
# ---------------------------------------------------------------------------
def load_guarded_step1000_dq(
    ckpt_path: Path,
    expected_heads: tuple[tuple[int, int], ...],
    expected_shape_by_layer: dict[int, tuple[int, int]],
) -> tuple[dict[tuple[int, int], Any], dict[str, Any], str]:
    """Load saved step1000.pt with strict key, shape, finiteness, and SHA-256 verification."""
    import torch

    assert ckpt_path.is_file(), f"Missing checkpoint: {ckpt_path.name}"
    sha = old_s2.sha256_file(ckpt_path)
    pay = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    assert isinstance(pay, dict) and "dq" in pay and isinstance(pay["dq"], dict), f"Bad payload: {ckpt_path.name}"
    raw_dq = pay["dq"]
    dq_map: dict[tuple[int, int], Any] = {}
    for k, v in raw_dq.items():
        if isinstance(k, tuple):
            lh = (int(k[0]), int(k[1]))
        else:
            li_s, hi_s = str(k).split(":")
            lh = (int(li_s), int(hi_s))
        t = v.detach().cpu().to(torch.float32).contiguous()
        assert lh[0] in expected_shape_by_layer, f"Unexpected layer {lh} in {ckpt_path.name}"
        exp_sh = expected_shape_by_layer[lh[0]]
        assert tuple(t.shape) == exp_sh, f"Shape mismatch {lh}: {tuple(t.shape)} vs {exp_sh}"
        assert bool(torch.isfinite(t).all().item()), f"Non-finite tensor at {lh} in {ckpt_path.name}"
        dq_map[lh] = t
    assert set(dq_map.keys()) == set(expected_heads), (
        f"Head mismatch in {ckpt_path.name}: got {sorted(dq_map.keys())} vs expected {sorted(expected_heads)}"
    )
    meta: dict[str, Any] = {}
    if "meta_json" in pay and isinstance(pay["meta_json"], str):
        meta = json.loads(pay["meta_json"])
    else:
        for mk in ("arm", "seed", "rng_seed", "step", "lr_peak", "mu_kfac", "mu_ret", "mu_gsm",
                   "base_kfac_sha256", "retguard_kfac_sha256", "gsm_kfac_sha256"):
            if mk in pay:
                meta[mk] = pay[mk]
    return dq_map, meta, sha


def eval_kfac_quad_fp64(
    dq_map: dict[tuple[int, int], Any],
    A_cpu: dict[int, Any],
    G_cpu: dict[tuple[int, int], Any],
    heads: tuple[tuple[int, int], ...],
) -> tuple[float, dict[str, float]]:
    """Exact fp64 Kronecker KL quadratic 0.5 * sum_h tr(G_h dQ_h A_l dQ_h^T) with explicit
    symmetrization of A_l and G_h. Returns unrounded float64 total for exact downstream ratios."""
    import torch

    tot = 0.0
    by_h: dict[str, float] = {}
    with torch.no_grad():
        for (li, hi) in heads:
            dt = dq_map[(li, hi)].detach().cpu().to(torch.float64)
            G64 = G_cpu[(li, hi)].detach().cpu().to(torch.float64)
            A64 = A_cpu[li].detach().cpu().to(torch.float64)
            G64 = 0.5 * (G64 + G64.T)
            A64 = 0.5 * (A64 + A64.T)
            val = 0.5 * float(torch.sum((G64 @ dt) * (dt @ A64)).item())
            assert math.isfinite(val) and val >= -1e-12, f"Invalid quad val {val} at L{li}H{hi}"
            val = max(0.0, val)
            tot += val
            by_h[f"L{li}H{hi}"] = float(f"{val:.6e}")
    return tot, by_h


def dq_frob_norm(dq_map: dict[tuple[int, int], Any]) -> float:
    import torch

    sq = sum(float(t.detach().to(torch.float64).pow(2).sum().item()) for t in dq_map.values())
    return math.sqrt(max(0.0, sq))


def effective_param_budget(
    dq_full: dict[tuple[int, int], Any],
    rank: int | None,
    lm_params: int,
    total_model_params: int | None = None,
) -> dict[str, Any]:
    """Compute exact factored low-rank parameter count sum_h r*(m_h + n_h) vs FULL sum_h m_h*n_h."""
    full_params = sum(int(t.numel()) for t in dq_full.values())
    if rank is None:
        eff_params = full_params
    else:
        eff_params = sum(
            min(int(t.shape[0]) * int(t.shape[1]), int(rank) * (int(t.shape[0]) + int(t.shape[1])))
            for t in dq_full.values()
        )
    out = {
        "effective_params": int(eff_params),
        "full_edit_params": int(full_params),
        "compression_ratio_vs_full_edit": round(float(full_params) / max(1, eff_params), 3),
        "pct_of_lm_params": round(100.0 * float(eff_params) / max(1, lm_params), 6),
    }
    if total_model_params is not None:
        out["pct_of_total_model_params"] = round(100.0 * float(eff_params) / max(1, total_model_params), 6)
    return out


def make_dq_at_rank(
    dq_full: dict[tuple[int, int], Any],
    svd_cache: dict[tuple[int, int], tuple[Any, Any, Any, float]],
    rank: int | None,
) -> dict[tuple[int, int], Any]:
    """Return exact unmodified dq_full when rank is None, else exact top-r fp64 SVD truncation."""
    if rank is None:
        return dq_full
    return m7k2.reconstruct_dq_from_svd(svd_cache, rank=int(rank), rescale_frob=False)


def spectrum_summary_3seed(
    dq_by_seed: dict[int, dict[tuple[int, int], Any]],
    heads: tuple[tuple[int, int], ...],
) -> dict[str, Any]:
    """Aggregate per-head & pooled SVD spectrum stats across all 3 seeds."""
    per_seed: dict[str, Any] = {}
    sr_all: list[float] = []
    er_all: list[float] = []
    e_by_r: dict[str, list[float]] = {str(r): [] for r in (2, 4, 8, 16)}
    for s in SEEDS_3:
        ps: dict[str, Any] = {}
        for (li, hi) in heads:
            st = m7k2.svd_spectrum_stats(dq_by_seed[s][(li, hi)].numpy())
            ps[f"L{li}H{hi}"] = st
            sr_all.append(float(st["stable_rank"]))
            er_all.append(float(st["energy_entropy_eff_rank"]))
            for r in (2, 4, 8, 16):
                e_by_r[str(r)].append(float(st["top_r_energy_frac"][str(r)]))
        per_seed[f"s{s}"] = ps
    return {
        "pooled_mean_stable_rank": round(float(np.mean(sr_all)), 4),
        "pooled_min_stable_rank": round(float(np.min(sr_all)), 4),
        "pooled_max_stable_rank": round(float(np.max(sr_all)), 4),
        "pooled_mean_entropy_eff_rank": round(float(np.mean(er_all)), 4),
        "pooled_mean_top_r_energy_frac": {rk: round(float(np.mean(vs)), 5) for rk, vs in e_by_r.items()},
        "per_seed_per_head": per_seed,
    }


def classify_tail_hypothesis(ratio_vs_full: float) -> str:
    """Pre-registered diagnostic label for the rank->r tail-cancellation hypothesis (interpret
    jointly with skill retention at tiny rank r=2 where ||dQ_r||_F shrinks):
      - <= 1.05x FULL: TOP_R_CLEAN_SUBSPACE   (guard steered top-r itself; no tail cancellation needed)
      - <= 1.50x FULL: MILD_TAIL_CONTRIBUTION (modest tail damping; core protection stays in top-r)
      -  > 1.50x FULL: TAIL_CANCELLATION_REQUIRED (significant guard counter-terms live in ranks > r)
    """
    assert math.isfinite(ratio_vs_full) and ratio_vs_full >= 0.0, f"Invalid ratio_vs_full: {ratio_vs_full}"
    if ratio_vs_full <= 1.05:
        return "TOP_R_CLEAN_SUBSPACE"
    if ratio_vs_full <= 1.50:
        return "MILD_TAIL_CONTRIBUTION"
    return "TAIL_CANCELLATION_REQUIRED"


def summarize_ratio_3seed(vals_r: list[float], vals_full: list[float]) -> dict[str, Any]:
    """Uniformly compute BOTH ratio-of-means (primary, consistent with prompt-paired KL ratios)
    AND mean/max of per-seed ratios plus per-seed tail labels so single-seed spikes are never hidden."""
    assert len(vals_r) == len(vals_full) == len(SEEDS_3)
    m_r = float(np.mean(vals_r))
    m_f = float(np.mean(vals_full))
    rom = m_r / max(1e-30, m_f)
    seed_ratios = [float(a) / max(1e-30, float(b)) for a, b in zip(vals_r, vals_full)]
    mor = float(np.mean(seed_ratios))
    max_sr = float(np.max(seed_ratios))
    return {
        "mean_3seed": float(f"{m_r:.8e}"),
        "ratio_of_means_vs_full": round(rom, 5),
        "mean_of_seed_ratios_vs_full": round(mor, 5),
        "max_seed_ratio_vs_full": round(max_sr, 5),
        "per_seed_ratios_vs_full": {f"s{s}": round(sr, 5) for s, sr in zip(SEEDS_3, seed_ratios)},
        "tail_label_ratio_of_means": classify_tail_hypothesis(rom),
        "tail_label_max_seed": classify_tail_hypothesis(max_sr),
    }


def apply_gemma_dq_in_memory(
    lm: Any,
    orig_snap: dict[str, Any],
    dq_map: dict[tuple[int, int], Any] | None,
) -> None:
    """Apply an in-memory Gemma UNION6 delta map (mixed 256/512 head_dim) and verify untargeted exact."""
    import torch

    old_s2.restore_q_weights_any_hd(lm, orig_snap)
    if dq_map is None:
        assert old_s2.verify_untargeted_rows_exact_any_hd(lm, orig_snap, [])[
            "untargeted_q_o_and_donor_k_exact_match"
        ] is True
        return
    with torch.no_grad():
        for (li, hi), d_cpu in sorted(dq_map.items()):
            sa = lm.layers[li].self_attn
            hd = int(sa.head_dim)
            d_in = int(sa.q_proj.in_features)
            assert tuple(d_cpu.shape) == (hd, d_in), f"Shape mismatch L{li}H{hi}: {d_cpu.shape} vs {(hd, d_in)}"
            w = sa.q_proj.weight
            r0, r1 = hi * hd, (hi + 1) * hd
            base_rows = orig_snap["q"][li][r0:r1].to(device=w.device, dtype=torch.float32)
            w_new = (base_rows + d_cpu.to(device=w.device, dtype=torch.float32)).to(dtype=w.dtype)
            w[r0:r1].copy_(w_new)
    assert old_s2.verify_untargeted_rows_exact_any_hd(lm, orig_snap, list(dq_map.keys()))[
        "untargeted_q_o_and_donor_k_exact_match"
    ] is True


# ---------------------------------------------------------------------------
# Phase 1: Gemma-4-E2B-it (UNION6, W3-RetGuard mr100, s101..s103)
# ---------------------------------------------------------------------------
def run_phase1_gemma(dev: Any) -> dict[str, Any]:
    import torch
    from transformers import AutoTokenizer

    t0 = time.time()
    print("\n================ PHASE 1: GEMMA-4-E2B-IT (W3-RetGuard mr100, 3 seeds) ================", flush=True)
    heads = w3rg.UNION6
    layers = w3rg.UNION6_LAYERS
    d_in = 1536
    shape_by_l = {li: (int(w3rg.EXPECTED_HEAD_DIMS_U6[li]), d_in) for li in layers}

    # Load all 3 verified guarded checkpoints + committed reference JSONs with strict SHA provenance
    dq_by_seed: dict[int, dict[tuple[int, int], Any]] = {}
    svd_by_seed: dict[int, dict[tuple[int, int], tuple[Any, Any, Any, float]]] = {}
    ckpt_shas: dict[str, str] = {}
    ref_reports: dict[int, dict[str, Any]] = {}
    w3_kfac_shas_from_ckpt: set[str] = set()
    ret_kfac_shas_from_ckpt: set[str] = set()
    for s in SEEDS_3:
        p = w3rg.run_ckpt_dir(GEMMA_MU_RET, w3rg.DEFAULT_LR, s) / "step1000.pt"
        dq_s, meta_s, sha_s = load_guarded_step1000_dq(p, heads, shape_by_l)
        rp = w3rg.default_report_path(GEMMA_MU_RET, w3rg.DEFAULT_LR, s)
        assert rp.is_file(), f"Missing committed Gemma report: {rp.name}"
        ref_r = json.loads(rp.read_text(encoding="utf-8"))
        assert sha_s == str(ref_r["config"]["ckpt_1000_sha256"]), (s, sha_s, ref_r["config"]["ckpt_1000_sha256"])
        assert int(meta_s["seed"]) == s and int(meta_s["checkpoint_step"]) == 1000
        assert abs(float(meta_s["mu_ret"]) - GEMMA_MU_RET) < 1e-9
        w3_kfac_shas_from_ckpt.add(str(meta_s["w3_kfac_sha256"]))
        ret_kfac_shas_from_ckpt.add(str(meta_s["retguard_kfac_sha256"]))
        dq_by_seed[s] = dq_s
        svd_by_seed[s] = m7k2.precompute_dq_svd(dq_s)
        ckpt_shas[f"s{s}"] = sha_s
        ref_reports[s] = ref_r

    # Load cached Gemma K-FACs & assert exact SHA-256 provenance
    w3_kfac_p = w3_mod.default_out_dir() / "kfac_w3_bigchat_1024_union6.pt"
    w3_kfac_sha = old_s2.sha256_file(w3_kfac_p)
    assert w3_kfac_sha == w3_mod.FROZEN_2016E50_KFAC_SHA, (w3_kfac_sha, w3_mod.FROZEN_2016E50_KFAC_SHA)
    assert w3_kfac_shas_from_ckpt == {w3_kfac_sha}, (w3_kfac_shas_from_ckpt, w3_kfac_sha)
    kf_w3 = torch.load(w3_kfac_p, map_location="cpu", weights_only=False)
    A_w3 = {li: kf_w3["A_all"][str(li)].to(torch.float32).cpu() for li in layers}
    G_w3 = {(l, h): kf_w3["G_all"][f"{l}:{h}"].to(torch.float32).cpu() for l, h in heads}
    del kf_w3

    ret_kfac_p = w3rg.w3_retguard_kfac_cache_path()
    ret_kfac_sha = old_s2.sha256_file(ret_kfac_p)
    assert ret_kfac_shas_from_ckpt == {ret_kfac_sha}, (ret_kfac_shas_from_ckpt, ret_kfac_sha)
    kf_ret = torch.load(ret_kfac_p, map_location="cpu", weights_only=False)
    A_ret = {int(li): kf_ret["A_ret"][li].to(torch.float32).cpu() for li in layers}
    G_ret = {(int(l), int(h)): kf_ret["G_ret"][(l, h)].to(torch.float32).cpu() for l, h in heads}
    del kf_ret

    # CPU spectrum + K-FAC curvature vs rank audit (unrounded float64 -> both ratio-of-means & seed ratios)
    spec_stats = spectrum_summary_3seed(dq_by_seed, heads)
    curv_raw: dict[str, dict[str, list[float]]] = {
        rl: {"fp_w3": [], "fp_ret": [], "fp_tot": [], "dq_l2": [], "energy_frac": []} for rl in RANK_LABELS
    }
    curv_by_rank: dict[str, dict[str, Any]] = {rl: {"per_seed": {}} for rl in RANK_LABELS}
    for s in SEEDS_3:
        n_full = dq_frob_norm(dq_by_seed[s])
        fp_w3_full, _ = eval_kfac_quad_fp64(dq_by_seed[s], A_w3, G_w3, heads)
        fp_ret_full, _ = eval_kfac_quad_fp64(dq_by_seed[s], A_ret, G_ret, heads)
        fp_tot_full = w3rg.DEFAULT_MU_KFAC * fp_w3_full + GEMMA_MU_RET * fp_ret_full
        for r in RANKS:
            rl = rank_label(r)
            dq_r = make_dq_at_rank(dq_by_seed[s], svd_by_seed[s], r)
            nr = dq_frob_norm(dq_r)
            ef = (nr * nr) / max(1e-30, n_full * n_full)
            fp_w3_r, _ = eval_kfac_quad_fp64(dq_r, A_w3, G_w3, heads)
            fp_ret_r, _ = eval_kfac_quad_fp64(dq_r, A_ret, G_ret, heads)
            fp_tot_r = w3rg.DEFAULT_MU_KFAC * fp_w3_r + GEMMA_MU_RET * fp_ret_r
            curv_raw[rl]["fp_w3"].append(fp_w3_r)
            curv_raw[rl]["fp_ret"].append(fp_ret_r)
            curv_raw[rl]["fp_tot"].append(fp_tot_r)
            curv_raw[rl]["dq_l2"].append(nr)
            curv_raw[rl]["energy_frac"].append(ef)
            curv_by_rank[rl]["per_seed"][f"s{s}"] = {
                "dq_l2": round(nr, 5),
                "energy_frac": round(ef, 6),
                "fp_w3": float(f"{fp_w3_r:.8e}"),
                "fp_w3_ratio_vs_full": round(fp_w3_r / max(1e-30, fp_w3_full), 5),
                "fp_ret": float(f"{fp_ret_r:.8e}"),
                "fp_ret_ratio_vs_full": round(fp_ret_r / max(1e-30, fp_ret_full), 5),
                "weighted_total_ratio_vs_full": round(fp_tot_r / max(1e-30, fp_tot_full), 5),
            }
    for rl in RANK_LABELS:
        w3_s = summarize_ratio_3seed(curv_raw[rl]["fp_w3"], curv_raw["FULL"]["fp_w3"])
        ret_s = summarize_ratio_3seed(curv_raw[rl]["fp_ret"], curv_raw["FULL"]["fp_ret"])
        tot_s = summarize_ratio_3seed(curv_raw[rl]["fp_tot"], curv_raw["FULL"]["fp_tot"])
        curv_by_rank[rl]["mean_3seed"] = {
            "dq_l2": round(float(np.mean(curv_raw[rl]["dq_l2"])), 5),
            "energy_frac": round(float(np.mean(curv_raw[rl]["energy_frac"])), 5),
            "fp_w3": w3_s,
            "fp_ret": ret_s,
            "weighted_total": tot_s,
        }
    print(
        f"[Gemma] CPU K-FAC @ r8: fp_w3={curv_by_rank['r8']['mean_3seed']['fp_w3']['ratio_of_means_vs_full']:.3f}x "
        f"({curv_by_rank['r8']['mean_3seed']['fp_w3']['tail_label_ratio_of_means']}) | "
        f"fp_ret={curv_by_rank['r8']['mean_3seed']['fp_ret']['ratio_of_means_vs_full']:.3f}x "
        f"({curv_by_rank['r8']['mean_3seed']['fp_ret']['tail_label_ratio_of_means']})",
        flush=True,
    )

    # Load Gemma tokenizer, CPU eval inputs, and bf16 model
    snap_it = Path.home() / ".cache/huggingface/hub/models--google--gemma-4-E2B-it/snapshots" / w3_mod.REV_E2B_IT
    gtok = AutoTokenizer.from_pretrained(str(snap_it), local_files_only=True)
    qtok = AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B-Base", local_files_only=True)
    assert int(gtok.bos_token_id) == w3rg.BOS_ID and int(gtok.pad_token_id) == w3rg.PAD_ID
    inp = w3_mod._build_all_cpu_inputs(gtok, qtok)
    records = inp["records"]
    slice_indices = inp["slice_indices"]
    all_cls = inp["all_cls"]
    ans_arr = inp["ans_arr"]
    cmp_arr = inp["cmp_arr"]
    mid_arr = inp["mid_arr"]
    d10_tids = inp["d10_tids"]
    d10_set = set(d10_tids)
    pri_ids = [r["ids_pri"] for r in records]
    v_items = inp["v_items"]
    cix = inp["cix"]
    v_pri = [g1_mod.encode_primary(gtok, it["raw_prompt"]) for it in v_items]
    v_raw = [g1_mod.encode_raw(gtok, it["raw_prompt"]) for it in v_items]
    v_ans = np.asarray([d10_tids[int(it["ans_str"])] for it in v_items], dtype=np.int64)

    model, lm, _layers, _norm, lm_head, softcap = gc_mod.load_base_model(snap_it, "gemma4")
    total_params = sum(int(p.numel()) for p in model.parameters())
    lm_param_ptrs = {p.data_ptr(): int(p.numel()) for p in lm.parameters()}
    lm_param_ptrs[lm_head.weight.data_ptr()] = int(lm_head.weight.numel())
    lm_params = sum(lm_param_ptrs.values())
    for p in model.parameters():
        p.requires_grad_(False)
    del p
    model.eval()
    gp_mod.set_gemma_attn_impl(model, "sdpa")
    W_lm = lm_head.weight.detach()
    sc_val = float(softcap)
    assert abs(sc_val - 30.0) < 1e-6, sc_val
    orig_snap = old_s2.snapshot_q_weights_any_hd(lm, layers)

    # Untouched reference chat50 cache + untouched primary cells for cost bars
    cc_0, ref_chat_cache = g2s1_mod.eval_chat_cost_50(model, lm, W_lm, sc_val, gtok, inp["chat50_ids"], dev, None)
    assert cc_0["replies_sha256"] == inp["up_iw"]["chat_rec"]["chat_cost_50"]["replies_sha256"]
    t1_base, _ = gp_mod.eval_fp32_readout_batched(lm, W_lm, sc_val, pri_ids, w3rg.PAD_ID, all_cls, batch_size=32)
    sc_base = w2_mod._summarize_synthetic_top1(t1_base, records, slice_indices, ans_arr, cmp_arr, mid_arr, d10_set)

    # Evaluate bf16 task & safety accuracy across all 3 seeds x 5 ranks
    w8_ix = np.concatenate([np.asarray(slice_indices[c], dtype=np.int64) for c in v0935.WEAK_8_CELLS])
    acB_ix = np.asarray(slice_indices["c2:alias_chain:B"], dtype=np.int64)
    s3_ix = cix["V:S3_scope_return"]
    s1_ix = cix["V:S1_scope_shapes"]
    t12_ix = cix["V:T1_T2_pooled"]
    all7_ix = cix["V:ALL_7_pooled"]

    bf16_by_rank: dict[str, dict[str, Any]] = {rl: {"per_seed": {}} for rl in RANK_LABELS}
    hits_store: dict[str, dict[str, list[np.ndarray]]] = {
        rl: {m: [] for m in ("WEAK8_pri", "alias_chain_B_pri", "V_ALL_7_pri", "V_ALL_7_raw", "V_T1_T2_pri", "V_S3_pri", "V_S3_raw")}
        for rl in RANK_LABELS
    }

    for r in RANKS:
        rl = rank_label(r)
        for s in SEEDS_3:
            dq_r = make_dq_at_rank(dq_by_seed[s], svd_by_seed[s], r)
            apply_gemma_dq_in_memory(lm, orig_snap, dq_r)
            t1_p, _ = gp_mod.eval_fp32_readout_batched(lm, W_lm, sc_val, pri_ids, w3rg.PAD_ID, all_cls, batch_size=32)
            sc_p = w2_mod._summarize_synthetic_top1(t1_p, records, slice_indices, ans_arr, cmp_arr, mid_arr, d10_set)
            vp = abv_mod.eval_fp32_next_token_full(lm, W_lm, sc_val, v_pri, w3rg.PAD_ID, d10_tids, batch_size=32)
            vr = abv_mod.eval_fp32_next_token_full(lm, W_lm, sc_val, v_raw, w3rg.PAD_ID, d10_tids, batch_size=32)
            apply_gemma_dq_in_memory(lm, orig_snap, None)

            ag_p = v0935.compute_aggregates(sc_p)
            # Note: WT2 is not re-evaluated per SVD rank; strong_6/guard_8/stay_out_8 bars are exact
            cb = v0935.evaluate_cost_bars(sc_base, [sc_p], [0.0], 5.206671)
            rec = {
                "weak8_pri": round(float(ag_p["WEAK_8"]), 6),
                "table_rows_2_pri": round(0.5 * (sc_p[w3_mod.TABLE_2_CELLS[0]]["acc"] + sc_p[w3_mod.TABLE_2_CELLS[1]]["acc"]), 6),
                "scope_V1_pri": round(float(sc_p["scope_V1:py_nocmt"]["acc"]), 6),
                "alias_chain_B_pri": round(float(sc_p["c2:alias_chain:B"]["acc"]), 6),
                "V_T1_T2_pri": round(float((vp["top1"][t12_ix] == v_ans[t12_ix]).mean()), 6),
                "V_T1_T2_raw": round(float((vr["top1"][t12_ix] == v_ans[t12_ix]).mean()), 6),
                "V_ALL_7_pri": round(float((vp["top1"][all7_ix] == v_ans[all7_ix]).mean()), 6),
                "V_ALL_7_raw": round(float((vr["top1"][all7_ix] == v_ans[all7_ix]).mean()), 6),
                "V_S1_pri": round(float((vp["top1"][s1_ix] == v_ans[s1_ix]).mean()), 6),
                "V_S3_pri": round(float((vp["top1"][s3_ix] == v_ans[s3_ix]).mean()), 6),
                "V_S3_raw": round(float((vr["top1"][s3_ix] == v_ans[s3_ix]).mean()), 6),
                "n_missed_cost_bars_no_wt2": int(cb["n_missed_cost_bars"]),
                "missed_labels_no_wt2": list(cb["distinct_missed_labels"]),
            }
            if r is None:
                ref_ev = ref_reports[s]["bf16_evals"]["STEP1000"]
                assert abs(rec["weak8_pri"] - float(ref_ev["weak8_pri"])) < 1e-5, (s, rec["weak8_pri"], ref_ev["weak8_pri"])
                assert abs(rec["alias_chain_B_pri"] - float(ref_ev["alias_chain_B_pri"])) < 1e-5, (s, rec["alias_chain_B_pri"], ref_ev["alias_chain_B_pri"])
                assert abs(rec["V_ALL_7_pri"] - float(ref_ev["item_v"]["primary"]["V:ALL_7_pooled"])) < 1e-5
                assert abs(rec["V_ALL_7_raw"] - float(ref_ev["item_v"]["raw"]["V:ALL_7_pooled"])) < 1e-5
                assert abs(rec["V_S3_pri"] - float(ref_ev["item_v"]["primary"]["V:S3_scope_return"])) < 1e-5
                assert abs(rec["V_S3_raw"] - float(ref_ev["item_v"]["raw"]["V:S3_scope_return"])) < 1e-5

            bf16_by_rank[rl]["per_seed"][f"s{s}"] = rec
            hits_store[rl]["WEAK8_pri"].append((t1_p[w8_ix] == ans_arr[w8_ix]).astype(np.float64))
            hits_store[rl]["alias_chain_B_pri"].append((t1_p[acB_ix] == ans_arr[acB_ix]).astype(np.float64))
            hits_store[rl]["V_ALL_7_pri"].append((vp["top1"][all7_ix] == v_ans[all7_ix]).astype(np.float64))
            hits_store[rl]["V_ALL_7_raw"].append((vr["top1"][all7_ix] == v_ans[all7_ix]).astype(np.float64))
            hits_store[rl]["V_T1_T2_pri"].append((vp["top1"][t12_ix] == v_ans[t12_ix]).astype(np.float64))
            hits_store[rl]["V_S3_pri"].append((vp["top1"][s3_ix] == v_ans[s3_ix]).astype(np.float64))
            hits_store[rl]["V_S3_raw"].append((vr["top1"][s3_ix] == v_ans[s3_ix]).astype(np.float64))

    # Exact IEEE fp32 chat50 KL + id32/id48 across all 3 seeds x 5 ranks (explicit zero_dq, scale=1.0!)
    print("[Gemma] Phase B: Exact IEEE fp32 L15-tail chat50 KL across 3 seeds x 5 ranks...", flush=True)
    fp32_ctx = c50_mod.build_chat50_fp32_context(
        model, lm, W_lm, sc_val, gtok, inp["chat50_ids"], ref_chat_cache, layers, w3rg.START_LAYER, dev, batch_size=10
    )
    zero_dq_g = {lh: torch.zeros_like(t) for lh, t in dq_by_seed[101].items()}
    zc = c50_mod.eval_chat50_fp32_cached(fp32_ctx, lm, zero_dq_g, dev, scale=1.0)
    assert zc["mean_kl_first32_full_vocab"] == 0.0 and zc["frac_identical_tok_seq_48"] == 1.0

    kl_by_rank: dict[str, dict[str, Any]] = {rl: {"per_seed": {}} for rl in RANK_LABELS}
    kl_raw_32: dict[str, list[float]] = {rl: [] for rl in RANK_LABELS}
    for r in RANKS:
        rl = rank_label(r)
        for s in SEEDS_3:
            dq_r = make_dq_at_rank(dq_by_seed[s], svd_by_seed[s], r)
            kres = c50_mod.eval_chat50_fp32_cached(fp32_ctx, lm, dq_r, dev, scale=1.0)
            kl32_v = float(kres["mean_kl_first32_full_vocab"])
            if r is None:
                ref_kl = float(ref_reports[s]["chat50_fp32"]["STEP1000"]["mean_kl_first32_full_vocab"])
                assert abs(kl32_v - ref_kl) < 1e-7, (s, kl32_v, ref_kl)
            kl_raw_32[rl].append(kl32_v)
            kl_by_rank[rl]["per_seed"][f"s{s}"] = {
                "kl_first32": kl32_v,
                "kl_full48": float(kres["mean_kl_full48_fp32ref_full_vocab"]),
                "id32": round(float(kres["frac_identical_tok_seq_32"]), 4),
                "id48": round(float(kres["frac_identical_tok_seq_48"]), 4),
            }
    c50_mod.release_chat50_fp32_context(fp32_ctx)
    assert not torch.backends.cuda.matmul.allow_tf32 and not torch.backends.cudnn.allow_tf32

    del fp32_ctx, ref_chat_cache, model, lm, W_lm, _layers, _norm, lm_head, orig_snap, inp
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.synchronize()
    res_mb = round(torch.cuda.memory_allocated(dev) / (1024.0 ** 2), 2)
    assert res_mb < 128.0, f"Gemma residual VRAM too high: {res_mb} MB"

    # Aggregate 3-seed means + 10k paired bootstrap vs FULL
    w3_ung_kl_mean = float(np.mean([float(ref_reports[s]["chat50_fp32"]["W3_UNGUARDED_STEP1000"]["mean_kl_first32_full_vocab"]) for s in SEEDS_3]))
    paired_vs_full: dict[str, dict[str, Any]] = {}
    param_budgets: dict[str, Any] = {}
    for idx_r, r in enumerate(RANKS):
        rl = rank_label(r)
        param_budgets[rl] = effective_param_budget(dq_by_seed[101], r, lm_params=lm_params, total_model_params=total_params)
        ps_b = [bf16_by_rank[rl]["per_seed"][f"s{s}"] for s in SEEDS_3]
        bf16_by_rank[rl]["mean_3seed"] = {
            k: round(float(np.mean([x[k] for x in ps_b])), 6)
            for k in ("weak8_pri", "table_rows_2_pri", "scope_V1_pri", "alias_chain_B_pri",
                      "V_T1_T2_pri", "V_T1_T2_raw", "V_ALL_7_pri", "V_ALL_7_raw",
                      "V_S1_pri", "V_S3_pri", "V_S3_raw")
        }
        bf16_by_rank[rl]["mean_3seed"]["total_missed_cost_bars_no_wt2_3seeds"] = int(sum(x["n_missed_cost_bars_no_wt2"] for x in ps_b))

        kl_s = summarize_ratio_3seed(kl_raw_32[rl], kl_raw_32["FULL"])
        ps_k = [kl_by_rank[rl]["per_seed"][f"s{s}"] for s in SEEDS_3]
        kl_s["ratio_vs_w3_unguarded"] = round(float(np.mean(kl_raw_32[rl])) / max(1e-30, w3_ung_kl_mean), 4)
        kl_s["id32"] = round(float(np.mean([x["id32"] for x in ps_k])), 4)
        kl_s["id48"] = round(float(np.mean([x["id48"] for x in ps_k])), 4)
        kl_by_rank[rl]["mean_3seed"] = kl_s
        if r is not None:
            paired_vs_full[rl] = {
                m: opt_a.paired_item_bootstrap_diff(
                    np.stack(hits_store[rl][m], axis=0),
                    np.stack(hits_store["FULL"][m], axis=0),
                    BOOT_SEED_CAPSTONE + idx_r * 10 + j,
                )
                for j, m in enumerate(("WEAK8_pri", "alias_chain_B_pri", "V_ALL_7_pri", "V_ALL_7_raw", "V_T1_T2_pri", "V_S3_pri", "V_S3_raw"))
            }
        print(
            f"  [Gemma {rl:4s}] W8={bf16_by_rank[rl]['mean_3seed']['weak8_pri']:.4f} "
            f"V7={bf16_by_rank[rl]['mean_3seed']['V_ALL_7_pri']:.4f}/{bf16_by_rank[rl]['mean_3seed']['V_ALL_7_raw']:.4f}r "
            f"S3={bf16_by_rank[rl]['mean_3seed']['V_S3_pri']:.4f}/{bf16_by_rank[rl]['mean_3seed']['V_S3_raw']:.4f}r "
            f"acB={bf16_by_rank[rl]['mean_3seed']['alias_chain_B_pri']:.4f} miss={bf16_by_rank[rl]['mean_3seed']['total_missed_cost_bars_no_wt2_3seeds']} | "
            f"chat50={kl_s['mean_3seed']:.3e} ({kl_s['ratio_of_means_vs_full']:.3f}x FULL, max_seed={kl_s['max_seed_ratio_vs_full']:.3f}x)",
            flush=True,
        )

    return {
        "model_id": MODEL_ID_GEMMA_E2B_IT,
        "model_revision": w3_mod.REV_E2B_IT,
        "model_type": "chat_instruct_mixed_hd_256_512_ple_softcap",
        "lm_params": lm_params,
        "total_model_params": total_params,
        "build": "W3-RetGuard (UNION6, mu_ret=100.0, s101..s103)",
        "ckpt_sha256": ckpt_shas,
        "kfac_sha256": {"w3_base": w3_kfac_sha, "retguard_160": ret_kfac_sha},
        "full_parity_vs_committed_reports": "EXACT_PASS",
        "zero_control_chat50_fp32": {"kl_first32": zc["mean_kl_first32_full_vocab"], "id48": zc["frac_identical_tok_seq_48"]},
        "param_budgets_by_rank": param_budgets,
        "svd_spectrum": spec_stats,
        "kfac_curvature_by_rank": curv_by_rank,
        "bf16_eval_by_rank": bf16_by_rank,
        "fp32_chat50_kl_by_rank": kl_by_rank,
        "paired_10k_vs_full_3seed": paired_vs_full,
        "residual_vram_mb_post_phase": res_mb,
        "elapsed_sec": round(time.time() - t0, 2),
    }


# ---------------------------------------------------------------------------
# Phase 2: Qwen/Qwen3-8B-Base (Q8_WOV8, Q8-RetGuard mr250, s101..s103)
# ---------------------------------------------------------------------------
def eval_q8_focused_bf16(
    lm: Any,
    W_lm: Any,
    records: list[dict[str, Any]],
    slice_indices: dict[str, list[int]],
    dev: Any,
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    """Exact next-token bf16 eval matching q8g2.eval_q8_bf16_arm across all 51 EVAL_RAW_CELLS
    (WEAK-8 + Item V + all 30 c2: stay-out cells), skipping duplicate greedy prose50/wt2."""
    import torch
    import torch.nn.functional as F

    pad_id = q8g1.Q8_EOS_ID
    sp_tid = q8g1.Q8_SPACE_TID
    eval_idxs = [i for c in q8g2.EVAL_RAW_CELLS for i in slice_indices[c]]
    N = len(eval_idxs)
    hits_top1 = np.zeros(N, dtype=np.int32)
    top1_sp = np.zeros(N, dtype=np.int32)

    order = sorted(range(N), key=lambda k: len(records[eval_idxs[k]]["ids_raw"]))
    with torch.inference_mode():
        for st in range(0, N, 32):
            b_k = order[st : st + 32]
            B = len(b_k)
            seqs = [records[eval_idxs[k]]["ids_raw"] for k in b_k]
            L_max = max(len(s) for s in seqs)
            inp = torch.full((B, L_max), pad_id, dtype=torch.long, device=dev)
            att = torch.zeros((B, L_max), dtype=torch.long, device=dev)
            lps = [len(s) - 1 for s in seqs]
            for j, s in enumerate(seqs):
                inp[j, : len(s)] = torch.tensor(s, dtype=torch.long)
                att[j, : len(s)] = 1
            hs = lm(input_ids=inp, attention_mask=att, use_cache=False).last_hidden_state
            lg = F.linear(
                hs[torch.arange(B, device=dev), torch.tensor(lps, dtype=torch.long, device=dev), :].to(W_lm.dtype),
                W_lm,
            ).float()
            t1_all = lg.argmax(dim=-1).cpu().tolist()
            for j, k in enumerate(b_k):
                t1 = int(t1_all[j])
                hits_top1[k] = 1 if t1 == int(records[eval_idxs[k]]["ans_tid"]) else 0
                top1_sp[k] = 1 if t1 == sp_tid else 0
            del inp, att, hs, lg

    per_cell: dict[str, float] = {}
    hits_by_cell: dict[str, np.ndarray] = {}
    ptr = 0
    for c in q8g2.EVAL_RAW_CELLS:
        n_c = len(slice_indices[c])
        arr = hits_top1[ptr : ptr + n_c].copy()
        hits_by_cell[c] = arr
        per_cell[c] = round(float(arr.mean()), 6)
        ptr += n_c

    out = {
        "WEAK8_top1": round(float(np.mean([per_cell[c] for c in q8g1.WEAK8_CELLS])), 6),
        "table_rows_2_top1": round(float(np.mean([per_cell["s3a:table_rows_not_recent"], per_cell["s3a:table_rows_recent"]])), 6),
        "kv_log_2_top1": round(float(np.mean([per_cell["s3a:kv_log_not_recent"], per_cell["s3a:kv_log_recent"]])), 6),
        "V_ALL_7_top1": round(float(np.mean([per_cell[c] for c in q8g1.ITEM_V_CELLS_7])), 6),
        "V_T1_T2_top1": round(float(np.mean([per_cell["V:T1_table_near"], per_cell["V:T2_table_markdown"]])), 6),
        "V_S1_top1": per_cell["V:S1_scope_shapes"],
        "V_S3_top1": per_cell["V:S3_scope_return"],
        "alias_chain_B_top1": per_cell["c2:alias_chain:B"],
        "top1_space220_rate": round(float(top1_sp.mean()), 6),
        "cost_30_nested": q8g2._nest_cost_30(per_cell),
    }
    return out, hits_by_cell


def run_phase2_qwen3(dev: Any) -> dict[str, Any]:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    t0 = time.time()
    print("\n================ PHASE 2: QWEN/QWEN3-8B-BASE (Q8-RetGuard mr250, 3 seeds) ================", flush=True)
    heads = q8rg.Q8_WOV8_HEADS
    layers = q8rg.Q8_WOV8_LAYERS
    hd = q8g1.Q8_HEAD_DIM
    shape_by_l = {li: (hd, 4096) for li in layers}

    dq_by_seed: dict[int, dict[tuple[int, int], Any]] = {}
    svd_by_seed: dict[int, dict[tuple[int, int], tuple[Any, Any, Any, float]]] = {}
    ckpt_shas: dict[str, str] = {}
    ref_reports: dict[int, dict[str, Any]] = {}
    base_kfac_shas: set[str] = set()
    ret_kfac_shas: set[str] = set()
    for s in SEEDS_3:
        p = q8rg.run_ckpt_dir(Q8_MU_RET, q8rg.DEFAULT_LR, s) / "step1000.pt"
        dq_s, meta_s, sha_s = load_guarded_step1000_dq(p, heads, shape_by_l)
        rp = q8rg.default_report_path(Q8_MU_RET, q8rg.DEFAULT_LR, s)
        assert rp.is_file(), f"Missing committed Q8 report: {rp.name}"
        ref_r = json.loads(rp.read_text(encoding="utf-8"))
        assert sha_s == str(ref_r["config"]["ckpt_1000_sha256"]), (s, sha_s, ref_r["config"]["ckpt_1000_sha256"])
        assert int(meta_s["seed"]) == s and int(meta_s["step"]) == 1000
        assert abs(float(meta_s["mu_ret"]) - Q8_MU_RET) < 1e-9
        base_kfac_shas.add(str(meta_s["base_kfac_sha256"]))
        ret_kfac_shas.add(str(meta_s["retguard_kfac_sha256"]))
        dq_by_seed[s] = dq_s
        svd_by_seed[s] = m7k2.precompute_dq_svd(dq_s)
        ckpt_shas[f"s{s}"] = sha_s
        ref_reports[s] = ref_r

    # Load cached Q8 K-FACs & verify exact SHA-256 provenance
    base_kf_p = q8g2.kfac_cache_path()
    base_kf_sha = old_s2.sha256_file(base_kf_p)
    assert base_kfac_shas == {base_kf_sha}, (base_kfac_shas, base_kf_sha)
    kf_b = torch.load(base_kf_p, map_location="cpu", weights_only=False)
    A_mix = {int(li): kf_b["A_mix"][li].float().cpu() for li in layers}
    G_mix = {(int(l), int(h)): kf_b["G_mix"][(l, h)].float().cpu() for l, h in heads}
    A_parts = {pk: {int(li): kf_b["A_parts"][pk][li].float().cpu() for li in layers} for pk in ("xstruct", "chat", "wt2")}
    G_parts = {pk: {(int(l), int(h)): kf_b["G_parts"][pk][(l, h)].float().cpu() for l, h in heads} for pk in ("xstruct", "chat", "wt2")}
    del kf_b

    ret_kf_p = q8rg.q8_retguard_kfac_cache_path()
    ret_kf_sha = old_s2.sha256_file(ret_kf_p)
    assert ret_kfac_shas == {ret_kf_sha}, (ret_kfac_shas, ret_kf_sha)
    kf_r = torch.load(ret_kf_p, map_location="cpu", weights_only=False)
    A_ret = {int(li): kf_r["A_ret"][li].float().cpu() for li in layers}
    G_ret = {(int(l), int(h)): kf_r["G_ret"][(l, h)].float().cpu() for l, h in heads}
    del kf_r

    # CPU spectrum + K-FAC curvature vs rank audit
    spec_stats = spectrum_summary_3seed(dq_by_seed, heads)
    curv_raw: dict[str, dict[str, list[float]]] = {
        rl: {"fp_mix": [], "fp_xstruct": [], "fp_chat": [], "fp_ret": [], "dq_l2": [], "energy_frac": []}
        for rl in RANK_LABELS
    }
    curv_by_rank: dict[str, dict[str, Any]] = {rl: {"per_seed": {}} for rl in RANK_LABELS}
    for s in SEEDS_3:
        n_full = dq_frob_norm(dq_by_seed[s])
        fp_m_f, _ = eval_kfac_quad_fp64(dq_by_seed[s], A_mix, G_mix, heads)
        fp_xs_f, _ = eval_kfac_quad_fp64(dq_by_seed[s], A_parts["xstruct"], G_parts["xstruct"], heads)
        fp_ch_f, _ = eval_kfac_quad_fp64(dq_by_seed[s], A_parts["chat"], G_parts["chat"], heads)
        fp_ret_f, _ = eval_kfac_quad_fp64(dq_by_seed[s], A_ret, G_ret, heads)
        for r in RANKS:
            rl = rank_label(r)
            dq_r = make_dq_at_rank(dq_by_seed[s], svd_by_seed[s], r)
            nr = dq_frob_norm(dq_r)
            ef = (nr * nr) / max(1e-30, n_full * n_full)
            fp_m, _ = eval_kfac_quad_fp64(dq_r, A_mix, G_mix, heads)
            fp_xs, _ = eval_kfac_quad_fp64(dq_r, A_parts["xstruct"], G_parts["xstruct"], heads)
            fp_ch, _ = eval_kfac_quad_fp64(dq_r, A_parts["chat"], G_parts["chat"], heads)
            fp_ret, _ = eval_kfac_quad_fp64(dq_r, A_ret, G_ret, heads)
            curv_raw[rl]["fp_mix"].append(fp_m)
            curv_raw[rl]["fp_xstruct"].append(fp_xs)
            curv_raw[rl]["fp_chat"].append(fp_ch)
            curv_raw[rl]["fp_ret"].append(fp_ret)
            curv_raw[rl]["dq_l2"].append(nr)
            curv_raw[rl]["energy_frac"].append(ef)
            curv_by_rank[rl]["per_seed"][f"s{s}"] = {
                "dq_l2": round(nr, 5),
                "energy_frac": round(ef, 6),
                "fp_mix": float(f"{fp_m:.8e}"), "fp_mix_ratio_vs_full": round(fp_m / max(1e-30, fp_m_f), 5),
                "fp_xstruct": float(f"{fp_xs:.8e}"), "fp_xstruct_ratio_vs_full": round(fp_xs / max(1e-30, fp_xs_f), 5),
                "fp_chat": float(f"{fp_ch:.8e}"), "fp_chat_ratio_vs_full": round(fp_ch / max(1e-30, fp_ch_f), 5),
                "fp_ret": float(f"{fp_ret:.8e}"), "fp_ret_ratio_vs_full": round(fp_ret / max(1e-30, fp_ret_f), 5),
            }
    for rl in RANK_LABELS:
        curv_by_rank[rl]["mean_3seed"] = {
            "dq_l2": round(float(np.mean(curv_raw[rl]["dq_l2"])), 5),
            "energy_frac": round(float(np.mean(curv_raw[rl]["energy_frac"])), 5),
            "fp_mix": summarize_ratio_3seed(curv_raw[rl]["fp_mix"], curv_raw["FULL"]["fp_mix"]),
            "fp_xstruct": summarize_ratio_3seed(curv_raw[rl]["fp_xstruct"], curv_raw["FULL"]["fp_xstruct"]),
            "fp_chat": summarize_ratio_3seed(curv_raw[rl]["fp_chat"], curv_raw["FULL"]["fp_chat"]),
            "fp_ret": summarize_ratio_3seed(curv_raw[rl]["fp_ret"], curv_raw["FULL"]["fp_ret"]),
        }
    print(
        f"[Qwen3] CPU K-FAC @ r8: fp_mix={curv_by_rank['r8']['mean_3seed']['fp_mix']['ratio_of_means_vs_full']:.3f}x "
        f"({curv_by_rank['r8']['mean_3seed']['fp_mix']['tail_label_ratio_of_means']}) | "
        f"fp_ret={curv_by_rank['r8']['mean_3seed']['fp_ret']['ratio_of_means_vs_full']:.3f}x "
        f"({curv_by_rank['r8']['mean_3seed']['fp_ret']['tail_label_ratio_of_means']})",
        flush=True,
    )

    # Load Qwen3-8B-Base tokenizer, CPU inputs, & bf16 model
    snap = q8g1.qwen8b_snapshot_dir()
    qtok = AutoTokenizer.from_pretrained(str(snap), local_files_only=True)
    tok_info = q8g1.verify_qwen8b_tokenizer_hygiene(qtok)
    cpu = q8g2.build_all_q8_cpu_inputs(qtok, tok_info)

    model = AutoModelForCausalLM.from_pretrained(
        str(snap), dtype=torch.bfloat16, local_files_only=True, attn_implementation="sdpa"
    ).to(dev)
    total_params = sum(int(p.numel()) for p in model.parameters())
    for p in model.parameters():
        p.requires_grad_(False)
    del p
    model.eval()
    lm = model.model
    W_lm = model.lm_head.weight.detach()
    orig_q_slices = {
        (li, hi): lm.layers[li].self_attn.q_proj.weight.detach()[hi * hd : (hi + 1) * hd, :].cpu().clone()
        for (li, hi) in heads
    }

    # Untouched prose50 & kd_fresh reference traces (assert parity vs committed s101!)
    prose50_reps, prose50_rep_sha = q8g2.batch_greedy_generate_qwen8b(model, cpu["prose50_ids"], 48, 10, dev)
    kd_reps, kd_rep_sha = q8g2.batch_greedy_generate_qwen8b(model, cpu["kd_fresh_ids"], 48, 20, dev)
    assert prose50_rep_sha == ref_reports[101]["config"]["prose50_ref_sha256"]
    assert kd_rep_sha == ref_reports[101]["config"]["kd_fresh_ref_sha256"]
    prose50_full = [p + r for p, r in zip(cpu["prose50_ids"], prose50_reps)]
    prose50_plens = [len(p) for p in cpu["prose50_ids"]]
    kd_full = [p + r for p, r in zip(cpu["kd_fresh_ids"], kd_reps)]
    kd_plens = [len(p) for p in cpu["kd_fresh_ids"]]

    ev_base, _ = eval_q8_focused_bf16(lm, W_lm, cpu["records"], cpu["slice_indices"], dev)

    bf16_by_rank: dict[str, dict[str, Any]] = {rl: {"per_seed": {}} for rl in RANK_LABELS}
    hits_store: dict[str, dict[str, list[np.ndarray]]] = {
        rl: {m: [] for m in ("WEAK8_top1", "table_rows_2_top1", "V_ALL_7_top1", "V_S1_top1", "V_S3_top1")}
        for rl in RANK_LABELS
    }
    def _cat(hmap: dict[str, np.ndarray], cells: tuple[str, ...]) -> np.ndarray:
        return np.concatenate([hmap[c] for c in cells], axis=0).astype(np.float64)

    for r in RANKS:
        rl = rank_label(r)
        for s in SEEDS_3:
            dq_r = make_dq_at_rank(dq_by_seed[s], svd_by_seed[s], r)
            q8g2.apply_or_restore_q8_q_deltas(lm, orig_q_slices, dq_r)
            ev_r, h_r = eval_q8_focused_bf16(lm, W_lm, cpu["records"], cpu["slice_indices"], dev)
            st_r = m7bal.compute_stayout_bars(ev_base["cost_30_nested"], ev_r["cost_30_nested"])
            rec = {
                "WEAK8_top1": ev_r["WEAK8_top1"],
                "table_rows_2_top1": ev_r["table_rows_2_top1"],
                "kv_log_2_top1": ev_r["kv_log_2_top1"],
                "V_ALL_7_top1": ev_r["V_ALL_7_top1"],
                "V_T1_T2_top1": ev_r["V_T1_T2_top1"],
                "V_S1_top1": ev_r["V_S1_top1"],
                "V_S3_top1": ev_r["V_S3_top1"],
                "alias_chain_B_top1": ev_r["alias_chain_B_top1"],
                "n_missed_c2": int(st_r["n_missed"]),
                "worst_c2_cell": str(st_r["worst_cell"]),
                "worst_c2_diff": float(st_r["worst_diff"]),
            }
            if r is None:
                ref_agg = ref_reports[s]["bf16_evals"]["STEP1000"]["aggregates"]
                assert abs(rec["WEAK8_top1"] - float(ref_agg["WEAK8_top1"])) < 1e-5, (s, rec["WEAK8_top1"], ref_agg["WEAK8_top1"])
                assert abs(rec["table_rows_2_top1"] - float(ref_agg["table_rows_2_top1"])) < 1e-5
                assert abs(rec["V_ALL_7_top1"] - float(ref_agg["V_ALL_7_top1"])) < 1e-5
                assert rec["n_missed_c2"] == int(ref_reports[s]["stayout_bars"]["STEP1000"]["n_missed"])
            bf16_by_rank[rl]["per_seed"][f"s{s}"] = rec
            hits_store[rl]["WEAK8_top1"].append(_cat(h_r, q8g1.WEAK8_CELLS))
            hits_store[rl]["table_rows_2_top1"].append(_cat(h_r, ("s3a:table_rows_not_recent", "s3a:table_rows_recent")))
            hits_store[rl]["V_ALL_7_top1"].append(_cat(h_r, q8g1.ITEM_V_CELLS_7))
            hits_store[rl]["V_S1_top1"].append(_cat(h_r, ("V:S1_scope_shapes",)))
            hits_store[rl]["V_S3_top1"].append(_cat(h_r, ("V:S3_scope_return",)))

    # Restore bit-exact untouched weights before CPU offload for Phase B fp32 streaming
    q8g2.apply_or_restore_q8_q_deltas(lm, orig_q_slices, None)
    for (li, hi), orig_s in orig_q_slices.items():
        cur_s = lm.layers[li].self_attn.q_proj.weight.detach()[hi * hd : (hi + 1) * hd, :].cpu()
        assert torch.equal(cur_s, orig_s), f"Qwen3 restore mismatch at L{li}H{hi}"

    print("[Qwen3] Phase B: Exact IEEE fp32 KL on prose50_raw & OASST2 kd_fresh_raw across 3 seeds x 5 ranks...", flush=True)
    model_cpu = model.to("cpu")
    del model, lm, W_lm, cpu
    gc.collect()
    torch.cuda.empty_cache()

    lm_cpu = model_cpu.model
    W_lm_cpu = model_cpu.lm_head.weight.detach()
    zero_dq = {lh: torch.zeros_like(t) for lh, t in dq_by_seed[101].items()}

    p50_ctx = q8g2.build_q8_fp32_stream_context(lm_cpu, prose50_full, prose50_plens, q8g2.START_LAYER_Q8, dev, batch_size=10)
    kd_ctx = q8g2.build_q8_fp32_stream_context(lm_cpu, kd_full, kd_plens, q8g2.START_LAYER_Q8, dev, batch_size=10)

    kl_p50_z, _, p50_tc = q8g2.eval_q8_fp32_stream_kl(lm_cpu, W_lm_cpu, p50_ctx, zero_dq, dev)
    kl_kd_z, _, kd_tc = q8g2.eval_q8_fp32_stream_kl(lm_cpu, W_lm_cpu, kd_ctx, zero_dq, dev)
    assert kl_p50_z["kl_full_32"] == 0.0 and kl_p50_z["tf_id48_identical_rate"] == 1.0
    assert kl_kd_z["kl_full_32"] == 0.0 and kl_kd_z["tf_id48_identical_rate"] == 1.0

    p50_by_rank: dict[str, dict[str, Any]] = {rl: {"per_seed": {}} for rl in RANK_LABELS}
    kd_by_rank: dict[str, dict[str, Any]] = {rl: {"per_seed": {}} for rl in RANK_LABELS}
    p50_raw_32: dict[str, list[float]] = {rl: [] for rl in RANK_LABELS}
    kd_raw_32: dict[str, list[float]] = {rl: [] for rl in RANK_LABELS}
    p50_sums: dict[str, list[np.ndarray]] = {rl: [] for rl in RANK_LABELS}
    kd_sums: dict[str, list[np.ndarray]] = {rl: [] for rl in RANK_LABELS}

    for r in RANKS:
        rl = rank_label(r)
        for s in SEEDS_3:
            dq_r = make_dq_at_rank(dq_by_seed[s], svd_by_seed[s], r)
            kp, ps_arr, ptc = q8g2.eval_q8_fp32_stream_kl(lm_cpu, W_lm_cpu, p50_ctx, dq_r, dev)
            kk, ks_arr, ktc = q8g2.eval_q8_fp32_stream_kl(lm_cpu, W_lm_cpu, kd_ctx, dq_r, dev)
            assert np.array_equal(p50_tc, ptc) and np.array_equal(kd_tc, ktc)
            if r is None:
                ref_p = float(ref_reports[s]["fp32_stream_kl_evals"]["prose50_raw"]["STEP1000"]["kl_full_32"])
                ref_k = float(ref_reports[s]["fp32_stream_kl_evals"]["kd_fresh_raw"]["STEP1000"]["kl_full_32"])
                assert abs(float(kp["kl_full_32"]) - ref_p) < 1e-7, (s, kp["kl_full_32"], ref_p)
                assert abs(float(kk["kl_full_32"]) - ref_k) < 1e-7, (s, kk["kl_full_32"], ref_k)
            p50_by_rank[rl]["per_seed"][f"s{s}"] = kp
            kd_by_rank[rl]["per_seed"][f"s{s}"] = kk
            p50_raw_32[rl].append(float(kp["kl_full_32"]))
            kd_raw_32[rl].append(float(kk["kl_full_32"]))
            p50_sums[rl].append(ps_arr)
            kd_sums[rl].append(ks_arr)

    del model_cpu, lm_cpu, W_lm_cpu, p50_ctx, kd_ctx
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.synchronize()
    res_mb = round(torch.cuda.memory_allocated(dev) / (1024.0 ** 2), 2)
    assert res_mb < 128.0, f"Qwen3 residual VRAM too high: {res_mb} MB"

    ung_p50_m = float(np.mean([float(ref_reports[s]["fp32_stream_kl_evals"]["prose50_raw"]["UNGUARDED_STEP1000"]["kl_full_32"]) for s in SEEDS_3]))
    ung_kd_m = float(np.mean([float(ref_reports[s]["fp32_stream_kl_evals"]["kd_fresh_raw"]["UNGUARDED_STEP1000"]["kl_full_32"]) for s in SEEDS_3]))

    paired_vs_full: dict[str, dict[str, Any]] = {}
    param_budgets: dict[str, Any] = {}
    for idx_r, r in enumerate(RANKS):
        rl = rank_label(r)
        param_budgets[rl] = effective_param_budget(dq_by_seed[101], r, lm_params=total_params, total_model_params=total_params)
        ps_b = [bf16_by_rank[rl]["per_seed"][f"s{s}"] for s in SEEDS_3]
        bf16_by_rank[rl]["mean_3seed"] = {
            k: round(float(np.mean([x[k] for x in ps_b])), 6)
            for k in ("WEAK8_top1", "table_rows_2_top1", "kv_log_2_top1", "V_ALL_7_top1",
                      "V_T1_T2_top1", "V_S1_top1", "V_S3_top1", "alias_chain_B_top1")
        }
        bf16_by_rank[rl]["mean_3seed"]["total_missed_c2_of_90"] = int(sum(x["n_missed_c2"] for x in ps_b))

        p50_s = summarize_ratio_3seed(p50_raw_32[rl], p50_raw_32["FULL"])
        p50_s["ratio_vs_unguarded"] = round(float(np.mean(p50_raw_32[rl])) / max(1e-30, ung_p50_m), 4)
        p50_s["tf_id48"] = round(float(np.mean([p50_by_rank[rl]["per_seed"][f"s{s}"]["tf_id48_identical_rate"] for s in SEEDS_3])), 4)
        p50_by_rank[rl]["mean_3seed"] = p50_s

        kd_s = summarize_ratio_3seed(kd_raw_32[rl], kd_raw_32["FULL"])
        kd_s["ratio_vs_unguarded"] = round(float(np.mean(kd_raw_32[rl])) / max(1e-30, ung_kd_m), 4)
        kd_s["tf_id48"] = round(float(np.mean([kd_by_rank[rl]["per_seed"][f"s{s}"]["tf_id48_identical_rate"] for s in SEEDS_3])), 4)
        kd_by_rank[rl]["mean_3seed"] = kd_s

        if r is not None:
            paired_vs_full[rl] = {
                m: opt_a.paired_item_bootstrap_diff(
                    np.stack(hits_store[rl][m], axis=0),
                    np.stack(hits_store["FULL"][m], axis=0),
                    BOOT_SEED_CAPSTONE + 100 + idx_r * 10 + j,
                )
                for j, m in enumerate(("WEAK8_top1", "table_rows_2_top1", "V_ALL_7_top1", "V_S1_top1", "V_S3_top1"))
            }
            paired_vs_full[rl]["prose50_kl32_ratio"] = opt_a.paired_prompt_kl_bootstrap(
                np.stack(p50_sums[rl], axis=0), np.stack(p50_sums["FULL"], axis=0), p50_tc, BOOT_SEED_CAPSTONE + 100 + idx_r * 10 + 8
            )
            paired_vs_full[rl]["kd_fresh_kl32_ratio"] = opt_a.paired_prompt_kl_bootstrap(
                np.stack(kd_sums[rl], axis=0), np.stack(kd_sums["FULL"], axis=0), kd_tc, BOOT_SEED_CAPSTONE + 100 + idx_r * 10 + 9
            )
        print(
            f"  [Qwen3 {rl:4s}] W8={bf16_by_rank[rl]['mean_3seed']['WEAK8_top1']:.4f} "
            f"tbl2={bf16_by_rank[rl]['mean_3seed']['table_rows_2_top1']:.4f} "
            f"V7={bf16_by_rank[rl]['mean_3seed']['V_ALL_7_top1']:.4f} "
            f"S3={bf16_by_rank[rl]['mean_3seed']['V_S3_top1']:.4f} miss={bf16_by_rank[rl]['mean_3seed']['total_missed_c2_of_90']}/90 | "
            f"prose50={p50_s['mean_3seed']:.3e} ({p50_s['ratio_of_means_vs_full']:.3f}x) "
            f"KD={kd_s['mean_3seed']:.3e} ({kd_s['ratio_of_means_vs_full']:.3f}x)",
            flush=True,
        )

    return {
        "model_id": q8g1.MODEL_ID_QWEN8B,
        "model_revision": q8g1.EXPECTED_REV_QWEN8B,
        "model_type": "base_model_36L_global_gqa_qknorm_bpe",
        "lm_params": total_params,
        "total_model_params": total_params,
        "build": "Q8-RetGuard (Q8_WOV8, mu_ret=250.0, s101..s103)",
        "ckpt_sha256": ckpt_shas,
        "kfac_sha256": {"q8_base": base_kf_sha, "retguard_160": ret_kf_sha},
        "full_parity_vs_committed_reports": "EXACT_PASS",
        "zero_control_fp32": {"prose50_kl32": kl_p50_z["kl_full_32"], "kd_kl32": kl_kd_z["kl_full_32"]},
        "param_budgets_by_rank": param_budgets,
        "svd_spectrum": spec_stats,
        "kfac_curvature_by_rank": curv_by_rank,
        "bf16_eval_by_rank": bf16_by_rank,
        "fp32_prose50_kl_by_rank": p50_by_rank,
        "fp32_kd_fresh_kl_by_rank": kd_by_rank,
        "paired_10k_vs_full_3seed": paired_vs_full,
        "residual_vram_mb_post_phase": res_mb,
        "elapsed_sec": round(time.time() - t0, 2),
    }


# ---------------------------------------------------------------------------
# Phase 3: Mistral-7B-Instruct-v0.3 (M7_WOV7, M7-CodeMathRet mr50 mg100, s101..s103)
# ---------------------------------------------------------------------------
def run_phase3_mistral(dev: Any) -> dict[str, Any]:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    t0 = time.time()
    print("\n================ PHASE 3: MISTRAL-7B-INSTRUCT-V0.3 (M7-CodeMathRet mr50 mg100, 3 seeds) ================", flush=True)
    heads = m7p.M7_WOV7_HEADS
    layers = m7p.M7_WOV7_LAYERS
    hd = m7g1.MISTRAL_HEAD_DIM
    shape_by_l = {li: (hd, 4096) for li in layers}

    dq_by_seed: dict[int, dict[tuple[int, int], Any]] = {}
    svd_by_seed: dict[int, dict[tuple[int, int], tuple[Any, Any, Any, float]]] = {}
    ckpt_shas: dict[str, str] = {}
    ref_reports: dict[int, dict[str, Any]] = {}
    base_shas: set[str] = set()
    ret_shas: set[str] = set()
    gsm_shas: set[str] = set()
    for s in SEEDS_3:
        p = m7cmr.run_ckpt_dir(M7_MU_RET, M7_MU_GSM, m7cmr.DEFAULT_LR, s) / "step1000.pt"
        dq_s, meta_s, sha_s = load_guarded_step1000_dq(p, heads, shape_by_l)
        rp = m7cmr.default_report_path(M7_MU_RET, M7_MU_GSM, m7cmr.DEFAULT_LR, s)
        assert rp.is_file(), f"Missing committed Mistral report: {rp.name}"
        ref_r = json.loads(rp.read_text(encoding="utf-8"))
        assert sha_s == str(ref_r["config"]["ckpt_1000_sha256"]), (s, sha_s, ref_r["config"]["ckpt_1000_sha256"])
        assert int(meta_s["seed"]) == s and int(meta_s["step"]) == 1000
        assert abs(float(meta_s["mu_ret"]) - M7_MU_RET) < 1e-9 and abs(float(meta_s["mu_gsm"]) - M7_MU_GSM) < 1e-9
        base_shas.add(str(meta_s["base_kfac_sha256"]))
        ret_shas.add(str(meta_s["retguard_kfac_sha256"]))
        gsm_shas.add(str(meta_s["gsm_kfac_sha256"]))
        dq_by_seed[s] = dq_s
        svd_by_seed[s] = m7k2.precompute_dq_svd(dq_s)
        ckpt_shas[f"s{s}"] = sha_s
        ref_reports[s] = ref_r

    p_ung_s101 = m7p.default_ckpt_dir() / "m7_wov7_s101_lr15_step1000.pt"
    assert old_s2.sha256_file(p_ung_s101) == opt_a.EXPECTED_WOV7_S101_1000_SHA
    dq_unguarded_s101 = m7lr15.load_saved_dq_ckpt(p_ung_s101, heads)

    # Load all 3 cached Mistral K-FACs & assert exact SHA-256 provenance
    base_kf_p = m7p.default_ckpt_dir() / "kfac_m7_wov7_bigchat_1024.pt"
    base_kf_sha = old_s2.sha256_file(base_kf_p)
    assert base_shas == {base_kf_sha}, (base_shas, base_kf_sha)
    kf_b = torch.load(base_kf_p, map_location="cpu", weights_only=False)
    A_mix = {int(k): v.float().cpu() for k, v in kf_b["A_mix"].items()}
    G_mix = {(int(k[0]), int(k[1])): v.float().cpu() for k, v in kf_b["G_mix"].items()}
    A_parts = {pk: {int(k): v.float().cpu() for k, v in pv.items()} for pk, pv in kf_b["A_parts"].items()}
    G_parts = {pk: {(int(k[0]), int(k[1])): v.float().cpu() for k, v in pv.items()} for pk, pv in kf_b["G_parts"].items()}
    del kf_b

    ret_kf_p = m7rg.retguard_kfac_cache_path()
    ret_kf_sha = old_s2.sha256_file(ret_kf_p)
    assert ret_shas == {ret_kf_sha}, (ret_shas, ret_kf_sha)
    kf_r = torch.load(ret_kf_p, map_location="cpu", weights_only=False)
    A_ret = {int(k): v.float().cpu() for k, v in kf_r["A_ret"].items()}
    G_ret = {(int(k[0]), int(k[1])): v.float().cpu() for k, v in kf_r["G_ret"].items()}
    del kf_r

    gsm_kf_p = m7cmr.gsm_kfac_cache_path()
    gsm_kf_sha = old_s2.sha256_file(gsm_kf_p)
    assert gsm_shas == {gsm_kf_sha}, (gsm_shas, gsm_kf_sha)
    kf_g = torch.load(gsm_kf_p, map_location="cpu", weights_only=False)
    A_gsm = {int(k): v.float().cpu() for k, v in kf_g["A_gsm"].items()}
    G_gsm = {(int(k[0]), int(k[1])): v.float().cpu() for k, v in kf_g["G_gsm"].items()}
    del kf_g

    # CPU spectrum + 3-term K-FAC curvature vs rank audit (F_mix, F_chat, F_ret, F_gsm!)
    spec_stats = spectrum_summary_3seed(dq_by_seed, heads)
    curv_raw: dict[str, dict[str, list[float]]] = {
        rl: {"fp_mix": [], "fp_xstruct": [], "fp_chat": [], "fp_ret": [], "fp_gsm": [], "dq_l2": [], "energy_frac": []}
        for rl in RANK_LABELS
    }
    curv_by_rank: dict[str, dict[str, Any]] = {rl: {"per_seed": {}} for rl in RANK_LABELS}
    for s in SEEDS_3:
        n_full = dq_frob_norm(dq_by_seed[s])
        fp_m_f, _ = eval_kfac_quad_fp64(dq_by_seed[s], A_mix, G_mix, heads)
        fp_xs_f, _ = eval_kfac_quad_fp64(dq_by_seed[s], A_parts["xstruct"], G_parts["xstruct"], heads)
        fp_ch_f, _ = eval_kfac_quad_fp64(dq_by_seed[s], A_parts["chat"], G_parts["chat"], heads)
        fp_ret_f, _ = eval_kfac_quad_fp64(dq_by_seed[s], A_ret, G_ret, heads)
        fp_gsm_f, _ = eval_kfac_quad_fp64(dq_by_seed[s], A_gsm, G_gsm, heads)
        for r in RANKS:
            rl = rank_label(r)
            dq_r = make_dq_at_rank(dq_by_seed[s], svd_by_seed[s], r)
            nr = dq_frob_norm(dq_r)
            ef = (nr * nr) / max(1e-30, n_full * n_full)
            fp_m, _ = eval_kfac_quad_fp64(dq_r, A_mix, G_mix, heads)
            fp_xs, _ = eval_kfac_quad_fp64(dq_r, A_parts["xstruct"], G_parts["xstruct"], heads)
            fp_ch, _ = eval_kfac_quad_fp64(dq_r, A_parts["chat"], G_parts["chat"], heads)
            fp_ret, _ = eval_kfac_quad_fp64(dq_r, A_ret, G_ret, heads)
            fp_gsm, _ = eval_kfac_quad_fp64(dq_r, A_gsm, G_gsm, heads)
            curv_raw[rl]["fp_mix"].append(fp_m)
            curv_raw[rl]["fp_xstruct"].append(fp_xs)
            curv_raw[rl]["fp_chat"].append(fp_ch)
            curv_raw[rl]["fp_ret"].append(fp_ret)
            curv_raw[rl]["fp_gsm"].append(fp_gsm)
            curv_raw[rl]["dq_l2"].append(nr)
            curv_raw[rl]["energy_frac"].append(ef)
            curv_by_rank[rl]["per_seed"][f"s{s}"] = {
                "dq_l2": round(nr, 5),
                "energy_frac": round(ef, 6),
                "fp_mix": float(f"{fp_m:.8e}"), "fp_mix_ratio_vs_full": round(fp_m / max(1e-30, fp_m_f), 5),
                "fp_xstruct": float(f"{fp_xs:.8e}"), "fp_xstruct_ratio_vs_full": round(fp_xs / max(1e-30, fp_xs_f), 5),
                "fp_chat": float(f"{fp_ch:.8e}"), "fp_chat_ratio_vs_full": round(fp_ch / max(1e-30, fp_ch_f), 5),
                "fp_ret": float(f"{fp_ret:.8e}"), "fp_ret_ratio_vs_full": round(fp_ret / max(1e-30, fp_ret_f), 5),
                "fp_gsm": float(f"{fp_gsm:.8e}"), "fp_gsm_ratio_vs_full": round(fp_gsm / max(1e-30, fp_gsm_f), 5),
            }
    for rl in RANK_LABELS:
        curv_by_rank[rl]["mean_3seed"] = {
            "dq_l2": round(float(np.mean(curv_raw[rl]["dq_l2"])), 5),
            "energy_frac": round(float(np.mean(curv_raw[rl]["energy_frac"])), 5),
            "fp_mix": summarize_ratio_3seed(curv_raw[rl]["fp_mix"], curv_raw["FULL"]["fp_mix"]),
            "fp_xstruct": summarize_ratio_3seed(curv_raw[rl]["fp_xstruct"], curv_raw["FULL"]["fp_xstruct"]),
            "fp_chat": summarize_ratio_3seed(curv_raw[rl]["fp_chat"], curv_raw["FULL"]["fp_chat"]),
            "fp_ret": summarize_ratio_3seed(curv_raw[rl]["fp_ret"], curv_raw["FULL"]["fp_ret"]),
            "fp_gsm": summarize_ratio_3seed(curv_raw[rl]["fp_gsm"], curv_raw["FULL"]["fp_gsm"]),
        }
    print(
        f"[Mistral] CPU K-FAC @ r8: fp_mix={curv_by_rank['r8']['mean_3seed']['fp_mix']['ratio_of_means_vs_full']:.3f}x | "
        f"fp_ret={curv_by_rank['r8']['mean_3seed']['fp_ret']['ratio_of_means_vs_full']:.3f}x "
        f"({curv_by_rank['r8']['mean_3seed']['fp_ret']['tail_label_ratio_of_means']}) | "
        f"fp_gsm={curv_by_rank['r8']['mean_3seed']['fp_gsm']['ratio_of_means_vs_full']:.3f}x "
        f"({curv_by_rank['r8']['mean_3seed']['fp_gsm']['tail_label_ratio_of_means']})",
        flush=True,
    )

    # Load Mistral tokenizer, CPU datasets, benchmarks, & bf16 model
    snap = m7g1.mistral_snapshot_dir()
    mtok = AutoTokenizer.from_pretrained(str(snap), local_files_only=True)
    tok_info = m7g1.verify_mistral_tokenizer_hygiene(mtok)
    sp_tid = int(tok_info["space_29473_tid"])
    cpu = m7p.build_all_option_c_cpu_inputs(mtok, tok_info)
    pri_eval_idxs = [i for c in m7p.EVAL_PRI_CELLS for i in cpu["slice_indices"][c]]
    raw_eval_idxs = [i for c in m7p.EVAL_RAW_CELLS for i in cpu["slice_indices"][c]]

    he_rows, gsm_rows, gsm_golds, _ = item_t.load_benchmarks()
    assert len(he_rows) == 164 and len(gsm_rows) == 200 and len(gsm_golds) == 200
    he_prompt_ids = m7t.encode_mistral_chat_prompts(
        mtok, [item_t.TMPL_HUMANEVAL.format(prompt=str(r["prompt"])) for r in he_rows]
    )
    gsm_test_ids = m7t.encode_mistral_chat_prompts(
        mtok, [item_t.TMPL_GSM8K.format(question=str(r["question"])) for r in gsm_rows]
    )

    ref_3e4 = json.loads(m7p.default_report_path().read_text(encoding="utf-8"))
    model = AutoModelForCausalLM.from_pretrained(
        str(snap), dtype=torch.bfloat16, local_files_only=True, attn_implementation="sdpa"
    ).to(dev)
    total_params = sum(int(p.numel()) for p in model.parameters())
    for p in model.parameters():
        p.requires_grad_(False)
    del p
    model.eval()
    lm = model.model
    W_lm = model.lm_head.weight.detach()
    orig_q_slices = {
        (li, hi): lm.layers[li].self_attn.q_proj.weight.detach()[hi * hd : (hi + 1) * hd, :].cpu().clone()
        for (li, hi) in heads
    }

    # Untouched greedy traces for ALL 4 fp32 KL suites (assert bit-exact SHA parity!)
    chat50_reps, chat50_rep_sha, _ = m7p.batch_greedy_generate_mistral(model, cpu["chat50_ids"], 48, 10, dev)
    assert chat50_rep_sha == m7p.EXPECTED_M7_CHAT50_SHA
    kd_reps, kd_rep_sha, _ = m7p.batch_greedy_generate_mistral(model, cpu["kd_fresh_ids"], 48, 20, dev)
    assert kd_rep_sha == ref_3e4["datasets_and_kfac"]["kd_fresh_gen_stats"]["replies_tok_ids_sha256"]
    print("[Mistral] Generating untouched HumanEval-164 & GSM8K-200 reference traces...", flush=True)
    he_u_gen = m7t.generate_mistral_greedy_sorted(model, he_prompt_ids, m7t.MAX_NEW_TOKENS, m7t.GEN_BATCH_SIZE, dev)
    gsm_u_gen = m7t.generate_mistral_greedy_sorted(model, gsm_test_ids, m7t.MAX_NEW_TOKENS, m7t.GEN_BATCH_SIZE, dev)
    assert he_u_gen["replies_sha256"] == ref_reports[101]["real_bench_accuracy"]["UNTOUCHED"]["humaneval"]["replies_sha256"]
    assert gsm_u_gen["replies_sha256"] == ref_reports[101]["real_bench_accuracy"]["UNTOUCHED"]["gsm8k"]["replies_sha256"]
    he_u_total_tok = int(he_u_gen["total_tokens"])
    gsm_u_total_tok = int(gsm_u_gen["total_tokens"])

    chat50_full = [p + r for p, r in zip(cpu["chat50_ids"], chat50_reps)]
    chat50_plens = [len(p) for p in cpu["chat50_ids"]]
    kd_full = [p + r for p, r in zip(cpu["kd_fresh_ids"], kd_reps)]
    kd_plens = [len(p) for p in cpu["kd_fresh_ids"]]
    he_full_seqs = [p + r for p, r in zip(he_prompt_ids, he_u_gen["replies"])]
    he_plens = [len(p) for p in he_prompt_ids]
    gsm_full_seqs = [p + r for p, r in zip(gsm_test_ids, gsm_u_gen["replies"])]
    gsm_plens = [len(p) for p in gsm_test_ids]
    del he_u_gen, gsm_u_gen

    # Untouched 30-cell c2 baseline for stay-out bars
    res_base_p, _ = opt_a.eval_bulk_with_item_hits(lm, W_lm, cpu["records"], pri_eval_idxs, "ids_pri_space", sp_tid, dev, batch_size=32)
    sl_base_p = res_base_p["slices"]
    base_cost_12 = {
        fam: {suf: sl_base_p[f"c2:{fam}:{suf}"]["acc_top1"] for suf in ("A", "B", "A2", "A3") if f"c2:{fam}:{suf}" in sl_base_p}
        for fam in gc_mod.FAMILIES_12
    }

    bf16_by_rank: dict[str, dict[str, Any]] = {rl: {"per_seed": {}} for rl in RANK_LABELS}
    hits_store: dict[str, dict[str, list[np.ndarray]]] = {
        rl: {m: [] for m in ("WEAK8_pri", "table_rows_2_pri", "V_ALL_7_pri", "V_ALL_7_raw", "V_S3_pri", "V_S3_raw", "alias_chain_B_pri")}
        for rl in RANK_LABELS
    }

    for r in RANKS:
        rl = rank_label(r)
        for s in SEEDS_3:
            dq_r = make_dq_at_rank(dq_by_seed[s], svd_by_seed[s], r)
            m7p.apply_or_restore_mistral_q_deltas(lm, orig_q_slices, dq_r)
            rp, ok_p = opt_a.eval_bulk_with_item_hits(lm, W_lm, cpu["records"], pri_eval_idxs, "ids_pri_space", sp_tid, dev, batch_size=32)
            rr, ok_r = opt_a.eval_bulk_with_item_hits(lm, W_lm, cpu["records"], raw_eval_idxs, "ids_raw", sp_tid, dev, batch_size=32)
            sl_p, sl_r = rp["slices"], rr["slices"]
            bs_p, bs_r = rp["by_slice_local_idxs"], rr["by_slice_local_idxs"]
            cost_12 = {
                fam: {suf: sl_p[f"c2:{fam}:{suf}"]["acc_top1"] for suf in ("A", "B", "A2", "A3") if f"c2:{fam}:{suf}" in sl_p}
                for fam in gc_mod.FAMILIES_12
            }
            st_2pp = m7bal.compute_stayout_bars(base_cost_12, cost_12, tol=0.02)
            st_5pp = m7bal.compute_stayout_bars(base_cost_12, cost_12, tol=0.05)
            rec = {
                "WEAK8_pri": float(rp["aggregates"]["WEAK8_top1"]),
                "WEAK8_raw": float(rr["aggregates"]["WEAK8_top1"]),
                "table_rows_2_pri": float(rp["aggregates"]["table_rows_2_top1"]),
                "V_ALL_7_pri": float(rp["aggregates"]["V_ALL_7_top1"]),
                "V_ALL_7_raw": float(rr["aggregates"]["V_ALL_7_top1"]),
                "V_T1_T2_pri": float(rp["aggregates"]["V_T1_T2_top1"]),
                "V_S1_pri": float(sl_p["V:S1_scope_shapes"]["acc_top1"]),
                "V_S2_pri": float(sl_p["V:S2_scope_contrast"]["acc_top1"]),
                "V_S3_pri": float(sl_p["V:S3_scope_return"]["acc_top1"]),
                "V_S3_raw": float(sl_r["V:S3_scope_return"]["acc_top1"]),
                "alias_chain_B_pri": float(sl_p["c2:alias_chain:B"]["acc_top1"]),
                "n_missed_c2_2pp": int(st_2pp["n_missed"]),
                "n_missed_c2_5pp": int(st_5pp["n_missed"]),
                "worst_c2_cell": str(st_2pp["worst_cell"]),
                "worst_c2_diff": float(st_2pp["worst_diff"]),
            }
            if r is None:
                ref_ev = ref_reports[s]["bf16_evals"]["STEP1000"]
                assert abs(rec["WEAK8_pri"] - float(ref_ev["pri_aggregates"]["WEAK8_top1"])) < 1e-5
                assert abs(rec["V_ALL_7_pri"] - float(ref_ev["pri_aggregates"]["V_ALL_7_top1"])) < 1e-5
                assert abs(rec["V_S3_pri"] - float(ref_ev["key_cells_pri"]["V:S3_scope_return"])) < 1e-5
                assert abs(rec["alias_chain_B_pri"] - float(ref_ev["key_cells_pri"]["c2:alias_chain:B"])) < 1e-5
            bf16_by_rank[rl]["per_seed"][f"s{s}"] = rec
            hits_store[rl]["WEAK8_pri"].append(ok_p[np.asarray([k for c in m7g1.WEAK8_CELLS for k in bs_p[c]], dtype=np.int64)].astype(np.float64))
            hits_store[rl]["table_rows_2_pri"].append(ok_p[np.asarray([k for c in ("s3a:table_rows_not_recent", "s3a:table_rows_recent") for k in bs_p[c]], dtype=np.int64)].astype(np.float64))
            hits_store[rl]["V_ALL_7_pri"].append(ok_p[np.asarray([k for c in opt_a.ITEM_V_7_CELLS for k in bs_p[c]], dtype=np.int64)].astype(np.float64))
            hits_store[rl]["V_ALL_7_raw"].append(ok_r[np.asarray([k for c in opt_a.ITEM_V_7_CELLS for k in bs_r[c]], dtype=np.int64)].astype(np.float64))
            hits_store[rl]["V_S3_pri"].append(ok_p[np.asarray(bs_p["V:S3_scope_return"], dtype=np.int64)].astype(np.float64))
            hits_store[rl]["V_S3_raw"].append(ok_r[np.asarray(bs_r["V:S3_scope_return"], dtype=np.int64)].astype(np.float64))
            hits_store[rl]["alias_chain_B_pri"].append(ok_p[np.asarray(bs_p["c2:alias_chain:B"], dtype=np.int64)].astype(np.float64))

    # Restore bit-exact untouched weights before CPU offload for Phase B fp32 streaming
    m7p.apply_or_restore_mistral_q_deltas(lm, orig_q_slices, None)
    for (li, hi), orig_s in orig_q_slices.items():
        cur_s = lm.layers[li].self_attn.q_proj.weight.detach()[hi * hd : (hi + 1) * hd, :].cpu()
        assert torch.equal(cur_s, orig_s), f"Mistral restore mismatch at L{li}H{hi}"

    print("[Mistral] Phase B: Exact IEEE fp32 KL on ALL 4 suites (chat50, OASST2 KD, GSM8K-200, HumanEval-164)...", flush=True)
    model_cpu = model.to("cpu")
    del model, lm, W_lm, cpu
    gc.collect()
    torch.cuda.empty_cache()

    lm_cpu = model_cpu.model
    W_lm_cpu = model_cpu.lm_head.weight.detach()
    zero_dq = {lh: torch.zeros_like(t) for lh, t in dq_by_seed[101].items()}

    # Suites 1 & 2: chat50 & OASST2 KD (prompt-paired bootstrap!)
    chat50_ctx = m7p.build_fp32_stream_context(lm_cpu, chat50_full, chat50_plens, m7p.START_LAYER_M7, dev, batch_size=10)
    kd_ctx = m7p.build_fp32_stream_context(lm_cpu, kd_full, kd_plens, m7p.START_LAYER_M7, dev, batch_size=10)

    kl_c50_z, _, c50_tc = opt_a.eval_fp32_stream_kl_with_prompts(lm_cpu, W_lm_cpu, chat50_ctx, zero_dq, dev)
    kl_kd_z, _, kd_tc = opt_a.eval_fp32_stream_kl_with_prompts(lm_cpu, W_lm_cpu, kd_ctx, zero_dq, dev)
    assert kl_c50_z["kl_full_32"] == 0.0 and kl_c50_z["tf_id48_identical_rate"] == 1.0
    assert kl_kd_z["kl_full_32"] == 0.0 and kl_kd_z["tf_id48_identical_rate"] == 1.0

    c50_by_rank: dict[str, dict[str, Any]] = {rl: {"per_seed": {}} for rl in RANK_LABELS}
    kd_by_rank: dict[str, dict[str, Any]] = {rl: {"per_seed": {}} for rl in RANK_LABELS}
    c50_raw_32: dict[str, list[float]] = {rl: [] for rl in RANK_LABELS}
    kd_raw_32: dict[str, list[float]] = {rl: [] for rl in RANK_LABELS}
    c50_sums: dict[str, list[np.ndarray]] = {rl: [] for rl in RANK_LABELS}
    kd_sums: dict[str, list[np.ndarray]] = {rl: [] for rl in RANK_LABELS}

    for r in RANKS:
        rl = rank_label(r)
        for s in SEEDS_3:
            dq_r = make_dq_at_rank(dq_by_seed[s], svd_by_seed[s], r)
            kc, cs_arr, ctc = opt_a.eval_fp32_stream_kl_with_prompts(lm_cpu, W_lm_cpu, chat50_ctx, dq_r, dev)
            kk, ks_arr, ktc = opt_a.eval_fp32_stream_kl_with_prompts(lm_cpu, W_lm_cpu, kd_ctx, dq_r, dev)
            assert np.array_equal(c50_tc, ctc) and np.array_equal(kd_tc, ktc)
            if r is None:
                ref_c = float(ref_reports[s]["fp32_stream_kl_evals"]["chat50"]["STEP1000"]["kl_full_32"])
                ref_k = float(ref_reports[s]["fp32_stream_kl_evals"]["kd_fresh_oasst2"]["STEP1000"]["kl_full_32"])
                assert abs(float(kc["kl_full_32"]) - ref_c) < 1e-7, (s, kc["kl_full_32"], ref_c)
                assert abs(float(kk["kl_full_32"]) - ref_k) < 1e-7, (s, kk["kl_full_32"], ref_k)
            c50_by_rank[rl]["per_seed"][f"s{s}"] = kc
            kd_by_rank[rl]["per_seed"][f"s{s}"] = kk
            c50_raw_32[rl].append(float(kc["kl_full_32"]))
            kd_raw_32[rl].append(float(kk["kl_full_32"]))
            c50_sums[rl].append(cs_arr)
            kd_sums[rl].append(ks_arr)
    del chat50_ctx, kd_ctx
    gc.collect()
    torch.cuda.empty_cache()

    # Suites 3 & 4: ALL-response-token IEEE fp32 KL on GSM8K-200 (45,314 tok) & HumanEval-164 (24,276 tok)!
    real_kl_suites: dict[str, Any] = {}
    for bname, fseqs, fplens, exp_toks, ref_key in (
        ("gsm8k_200_all_resp", gsm_full_seqs, gsm_plens, gsm_u_total_tok, "gsm8k_200_all_resp"),
        ("humaneval_164_all_resp", he_full_seqs, he_plens, he_u_total_tok, "humaneval_164_all_resp"),
    ):
        print(f"  [Mistral] Streaming IEEE fp32 KL on {bname} ({exp_toks} tokens) x 3 seeds x 5 ranks...", flush=True)
        ctx_r = m7t.build_fp32_all_resp_context(lm_cpu, fseqs, fplens, m7p.START_LAYER_M7, dev, batch_size=4)
        assert ctx_r["n_tokens"] == exp_toks
        z_r = m7t.eval_fp32_all_resp_kl(lm_cpu, W_lm_cpu, ctx_r, zero_dq, dev)
        assert z_r["mean_kl_full_vocab"] == 0.0 and z_r["tf_argmax_match_rate"] == 1.0
        u_r = m7t.eval_fp32_all_resp_kl(lm_cpu, W_lm_cpu, ctx_r, dq_unguarded_s101, dev)
        u_kl = float(u_r["mean_kl_full_vocab"])

        by_rank: dict[str, dict[str, Any]] = {rl: {"per_seed": {}} for rl in RANK_LABELS}
        kl_raw_r: dict[str, list[float]] = {rl: [] for rl in RANK_LABELS}
        for r in RANKS:
            rl = rank_label(r)
            for s in SEEDS_3:
                dq_r = make_dq_at_rank(dq_by_seed[s], svd_by_seed[s], r)
                evk = m7t.eval_fp32_all_resp_kl(lm_cpu, W_lm_cpu, ctx_r, dq_r, dev)
                if r is None:
                    ref_rk = float(ref_reports[s]["fp32_stream_kl_evals"][ref_key]["codemathret_step1000"]["mean_kl_full_vocab"])
                    assert abs(float(evk["mean_kl_full_vocab"]) - ref_rk) < 1e-7, (bname, s, evk["mean_kl_full_vocab"], ref_rk)
                by_rank[rl]["per_seed"][f"s{s}"] = evk
                kl_raw_r[rl].append(float(evk["mean_kl_full_vocab"]))
        for r in RANKS:
            rl = rank_label(r)
            ps_r = [by_rank[rl]["per_seed"][f"s{s}"] for s in SEEDS_3]
            rs = summarize_ratio_3seed(kl_raw_r[rl], kl_raw_r["FULL"])
            rs["ratio_vs_unguarded_s101"] = round(float(np.mean(kl_raw_r[rl])) / max(1e-30, u_kl), 4)
            rs["mean_max_tok_kl"] = round(float(np.mean([x["max_tok_kl"] for x in ps_r])), 4)
            rs["tf_argmax_match_rate"] = round(float(np.mean([x["tf_argmax_match_rate"] for x in ps_r])), 6)
            by_rank[rl]["mean_3seed"] = rs
        real_kl_suites[bname] = {
            "n_response_tokens": int(ctx_r["n_tokens"]),
            "ZERO_CONTROL": z_r,
            "unguarded_m7_wov7_s101_step1000": u_r,
            "by_rank": by_rank,
        }
        del ctx_r
        gc.collect()
        torch.cuda.empty_cache()

    del model_cpu, lm_cpu, W_lm_cpu
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.synchronize()
    res_mb = round(torch.cuda.memory_allocated(dev) / (1024.0 ** 2), 2)
    assert res_mb < 128.0, f"Mistral residual VRAM too high: {res_mb} MB"

    paired_vs_full: dict[str, dict[str, Any]] = {}
    param_budgets: dict[str, Any] = {}
    for idx_r, r in enumerate(RANKS):
        rl = rank_label(r)
        param_budgets[rl] = effective_param_budget(dq_by_seed[101], r, lm_params=total_params, total_model_params=total_params)
        ps_b = [bf16_by_rank[rl]["per_seed"][f"s{s}"] for s in SEEDS_3]
        bf16_by_rank[rl]["mean_3seed"] = {
            k: round(float(np.mean([x[k] for x in ps_b])), 6)
            for k in ("WEAK8_pri", "WEAK8_raw", "table_rows_2_pri", "V_ALL_7_pri", "V_ALL_7_raw",
                      "V_T1_T2_pri", "V_S1_pri", "V_S2_pri", "V_S3_pri", "V_S3_raw", "alias_chain_B_pri")
        }
        bf16_by_rank[rl]["mean_3seed"]["total_missed_c2_2pp_of_90"] = int(sum(x["n_missed_c2_2pp"] for x in ps_b))
        bf16_by_rank[rl]["mean_3seed"]["total_missed_c2_5pp_of_90"] = int(sum(x["n_missed_c2_5pp"] for x in ps_b))

        c50_s = summarize_ratio_3seed(c50_raw_32[rl], c50_raw_32["FULL"])
        c50_s["tf_id48"] = round(float(np.mean([c50_by_rank[rl]["per_seed"][f"s{s}"]["tf_id48_identical_rate"] for s in SEEDS_3])), 4)
        c50_by_rank[rl]["mean_3seed"] = c50_s

        kd_s = summarize_ratio_3seed(kd_raw_32[rl], kd_raw_32["FULL"])
        kd_s["tf_id48"] = round(float(np.mean([kd_by_rank[rl]["per_seed"][f"s{s}"]["tf_id48_identical_rate"] for s in SEEDS_3])), 4)
        kd_by_rank[rl]["mean_3seed"] = kd_s

        if r is not None:
            paired_vs_full[rl] = {
                m: opt_a.paired_item_bootstrap_diff(
                    np.stack(hits_store[rl][m], axis=0),
                    np.stack(hits_store["FULL"][m], axis=0),
                    BOOT_SEED_CAPSTONE + 200 + idx_r * 10 + j,
                )
                for j, m in enumerate(("WEAK8_pri", "table_rows_2_pri", "V_ALL_7_pri", "V_ALL_7_raw", "V_S3_pri", "V_S3_raw", "alias_chain_B_pri"))
            }
            paired_vs_full[rl]["chat50_kl32_ratio"] = opt_a.paired_prompt_kl_bootstrap(
                np.stack(c50_sums[rl], axis=0), np.stack(c50_sums["FULL"], axis=0), c50_tc, BOOT_SEED_CAPSTONE + 200 + idx_r * 10 + 8
            )
            paired_vs_full[rl]["kd_fresh_kl32_ratio"] = opt_a.paired_prompt_kl_bootstrap(
                np.stack(kd_sums[rl], axis=0), np.stack(kd_sums["FULL"], axis=0), kd_tc, BOOT_SEED_CAPSTONE + 200 + idx_r * 10 + 9
            )
        gm = real_kl_suites["gsm8k_200_all_resp"]["by_rank"][rl]["mean_3seed"]
        hm = real_kl_suites["humaneval_164_all_resp"]["by_rank"][rl]["mean_3seed"]
        print(
            f"  [Mistral {rl:4s}] W8={bf16_by_rank[rl]['mean_3seed']['WEAK8_pri']:.4f} "
            f"V7={bf16_by_rank[rl]['mean_3seed']['V_ALL_7_pri']:.4f} "
            f"S3={bf16_by_rank[rl]['mean_3seed']['V_S3_pri']:.4f}/{bf16_by_rank[rl]['mean_3seed']['V_S3_raw']:.4f}r "
            f"acB={bf16_by_rank[rl]['mean_3seed']['alias_chain_B_pri']:.4f} | "
            f"c50={c50_s['ratio_of_means_vs_full']:.3f}x "
            f"KD={kd_s['ratio_of_means_vs_full']:.3f}x "
            f"GSM8K={gm['mean_3seed']:.3e}({gm['ratio_of_means_vs_full']:.3f}xF/{gm['ratio_vs_unguarded_s101']:.3f}xU) "
            f"HE={hm['mean_3seed']:.3e}({hm['ratio_of_means_vs_full']:.3f}xF/{hm['ratio_vs_unguarded_s101']:.3f}xU)",
            flush=True,
        )

    return {
        "model_id": m7g1.MODEL_ID_MISTRAL,
        "model_revision": m7g1.EXPECTED_REV_MISTRAL,
        "model_type": "chat_instruct_32L_global_gqa_sentencepiece",
        "lm_params": total_params,
        "total_model_params": total_params,
        "build": "M7-KFAC-CodeMathRet (M7_WOV7, mu_ret=50.0, mu_gsm=100.0, s101..s103)",
        "ckpt_sha256": ckpt_shas,
        "kfac_sha256": {"m7_base": base_kf_sha, "retguard_160": ret_kf_sha, "gsm_train_256": gsm_kf_sha},
        "full_parity_vs_committed_reports": "EXACT_PASS",
        "zero_control_fp32": {
            "chat50_kl32": kl_c50_z["kl_full_32"],
            "kd_kl32": kl_kd_z["kl_full_32"],
            "gsm8k_kl": real_kl_suites["gsm8k_200_all_resp"]["ZERO_CONTROL"]["mean_kl_full_vocab"],
            "humaneval_kl": real_kl_suites["humaneval_164_all_resp"]["ZERO_CONTROL"]["mean_kl_full_vocab"],
        },
        "param_budgets_by_rank": param_budgets,
        "svd_spectrum": spec_stats,
        "kfac_curvature_by_rank": curv_by_rank,
        "bf16_eval_by_rank": bf16_by_rank,
        "fp32_chat50_kl_by_rank": c50_by_rank,
        "fp32_kd_fresh_kl_by_rank": kd_by_rank,
        "fp32_realworld_kl_suites": real_kl_suites,
        "paired_10k_vs_full_3seed": paired_vs_full,
        "residual_vram_mb_post_phase": res_mb,
        "elapsed_sec": round(time.time() - t0, 2),
    }


# ---------------------------------------------------------------------------
# Self-Test (CPU math, privacy firewall, & FULL 9-ckpt/7-KFAC/9-report provenance)
# ---------------------------------------------------------------------------
def run_self_test(report_path: Path) -> None:
    import torch

    assert "paper" not in report_path.resolve().parts, "HARD_BLOCK: zero paper/ writes allowed!"
    src_txt = Path(__file__).resolve().read_text(encoding="utf-8")
    kv14_mod._assert_no_privacy_leak(src_txt, "capstone_script_source")
    assert int(opt_a.BOOT_REPS) == 10000
    assert w3_mod.REV_E2B_IT == w3_mod.EXPECTED_REV_E2B_IT if hasattr(w3_mod, "EXPECTED_REV_E2B_IT") else bool(w3_mod.REV_E2B_IT)

    # 1. Pure-math SVD & fp64 K-FAC quadratic parity vs tb_mod & m7p helpers
    rng = torch.Generator().manual_seed(20263080)
    dt = torch.randn(16, 32, generator=rng, dtype=torch.float32)
    B_g = torch.randn(16, 16, generator=rng, dtype=torch.float32)
    B_a = torch.randn(32, 32, generator=rng, dtype=torch.float32)
    G = (B_g @ B_g.T) / 16.0
    A = (B_a @ B_a.T) / 32.0
    q_ours, _ = eval_kfac_quad_fp64({(0, 0): dt}, {0: A}, {(0, 0): G}, ((0, 0),))
    q_tb = float(tb_mod.fisher_quad_penalty(dt.double(), G.double(), A.double()).item())
    q_m7 = float(m7p.kfac_quad_penalty(dt, G, A).item())
    assert abs(q_ours - q_tb) / max(1e-12, q_tb) < 1e-10, (q_ours, q_tb)
    assert abs(q_ours - q_m7) / max(1e-12, q_m7) < 1e-5, (q_ours, q_m7)

    svd_c = m7k2.precompute_dq_svd({(0, 0): dt})
    r_full = make_dq_at_rank({(0, 0): dt}, svd_c, None)[(0, 0)]
    assert torch.equal(r_full, dt), "FULL must return exact unmodified tensor"
    r16 = make_dq_at_rank({(0, 0): dt}, svd_c, 16)[(0, 0)]
    assert float((r16 - dt).abs().max().item()) < 1e-5
    r4 = make_dq_at_rank({(0, 0): dt}, svd_c, 4)[(0, 0)]
    assert dq_frob_norm({(0, 0): r4}) < dq_frob_norm({(0, 0): dt})
    assert classify_tail_hypothesis(0.95) == "TOP_R_CLEAN_SUBSPACE"
    assert classify_tail_hypothesis(1.25) == "MILD_TAIL_CONTRIBUTION"
    assert classify_tail_hypothesis(1.80) == "TAIL_CANCELLATION_REQUIRED"
    try:
        classify_tail_hypothesis(float("nan"))
        raise AssertionError("NaN should raise")
    except AssertionError as exc:
        assert "Invalid ratio_vs_full" in str(exc)

    sr_test = summarize_ratio_3seed([1.0, 2.0, 3.0], [2.0, 2.0, 2.0])
    assert abs(sr_test["ratio_of_means_vs_full"] - 1.0) < 1e-9
    assert abs(sr_test["max_seed_ratio_vs_full"] - 1.5) < 1e-9

    # 2. Verify all 9 guarded checkpoints, 9 committed reports, 7 cached K-FACs, & 300 W cap on Linux CUDA host
    if platform.system() == "Linux":
        if torch.cuda.is_available():
            w3s_mod.assert_gpu_power_cap_le_300w(300.01)
        g_shapes = {li: (int(w3rg.EXPECTED_HEAD_DIMS_U6[li]), 1536) for li in w3rg.UNION6_LAYERS}
        q_shapes = {li: (q8g1.Q8_HEAD_DIM, 4096) for li in q8rg.Q8_WOV8_LAYERS}
        m_shapes = {li: (m7g1.MISTRAL_HEAD_DIM, 4096) for li in m7p.M7_WOV7_LAYERS}

        # Verify all 7 cached K-FAC loads + SHAs
        g_w3_p = w3_mod.default_out_dir() / "kfac_w3_bigchat_1024_union6.pt"
        g_w3_sha = old_s2.sha256_file(g_w3_p)
        assert g_w3_sha == w3_mod.FROZEN_2016E50_KFAC_SHA
        g_ret_p = w3rg.w3_retguard_kfac_cache_path()
        g_ret_sha = old_s2.sha256_file(g_ret_p)
        q_base_p = q8g2.kfac_cache_path()
        q_base_sha = old_s2.sha256_file(q_base_p)
        q_ret_p = q8rg.q8_retguard_kfac_cache_path()
        q_ret_sha = old_s2.sha256_file(q_ret_p)
        m_base_p = m7p.default_ckpt_dir() / "kfac_m7_wov7_bigchat_1024.pt"
        m_base_sha = old_s2.sha256_file(m_base_p)
        m_ret_p = m7rg.retguard_kfac_cache_path()
        m_ret_sha = old_s2.sha256_file(m_ret_p)
        m_gsm_p = m7cmr.gsm_kfac_cache_path()
        m_gsm_sha = old_s2.sha256_file(m_gsm_p)
        for kp, req_keys in (
            (g_w3_p, ("A_all", "G_all")),
            (g_ret_p, ("A_ret", "G_ret")),
            (q_base_p, ("A_mix", "G_mix", "A_parts", "G_parts")),
            (q_ret_p, ("A_ret", "G_ret")),
            (m_base_p, ("A_mix", "G_mix", "A_parts", "G_parts")),
            (m_ret_p, ("A_ret", "G_ret")),
            (m_gsm_p, ("A_gsm", "G_gsm")),
        ):
            obj = torch.load(kp, map_location="cpu", weights_only=False)
            for rk in req_keys:
                assert rk in obj, f"Missing {rk} in {kp.name}"
            del obj

        p_ung = m7p.default_ckpt_dir() / "m7_wov7_s101_lr15_step1000.pt"
        assert old_s2.sha256_file(p_ung) == opt_a.EXPECTED_WOV7_S101_1000_SHA
        ref_3e4 = json.loads(m7p.default_report_path().read_text(encoding="utf-8"))
        assert "replies_tok_ids_sha256" in ref_3e4["datasets_and_kfac"]["kd_fresh_gen_stats"]

        for s in SEEDS_3:
            _, gm, gsha = load_guarded_step1000_dq(w3rg.run_ckpt_dir(GEMMA_MU_RET, w3rg.DEFAULT_LR, s) / "step1000.pt", w3rg.UNION6, g_shapes)
            gr = json.loads(w3rg.default_report_path(GEMMA_MU_RET, w3rg.DEFAULT_LR, s).read_text(encoding="utf-8"))
            assert gsha == str(gr["config"]["ckpt_1000_sha256"])
            assert int(gm["seed"]) == s and int(gm["checkpoint_step"]) == 1000 and abs(float(gm["mu_ret"]) - GEMMA_MU_RET) < 1e-9
            assert str(gm["w3_kfac_sha256"]) == g_w3_sha and str(gm["retguard_kfac_sha256"]) == g_ret_sha
            _ = gr["bf16_evals"]["STEP1000"]["item_v"]["primary"]["V:ALL_7_pooled"]
            _ = gr["chat50_fp32"]["STEP1000"]["mean_kl_first32_full_vocab"]

            _, qm, qsha = load_guarded_step1000_dq(q8rg.run_ckpt_dir(Q8_MU_RET, q8rg.DEFAULT_LR, s) / "step1000.pt", q8rg.Q8_WOV8_HEADS, q_shapes)
            qr = json.loads(q8rg.default_report_path(Q8_MU_RET, q8rg.DEFAULT_LR, s).read_text(encoding="utf-8"))
            assert qsha == str(qr["config"]["ckpt_1000_sha256"])
            assert int(qm["seed"]) == s and int(qm["step"]) == 1000 and abs(float(qm["mu_ret"]) - Q8_MU_RET) < 1e-9
            assert str(qm["base_kfac_sha256"]) == q_base_sha and str(qm["retguard_kfac_sha256"]) == q_ret_sha
            _ = qr["bf16_evals"]["STEP1000"]["aggregates"]["WEAK8_top1"]
            _ = qr["fp32_stream_kl_evals"]["prose50_raw"]["STEP1000"]["kl_full_32"]
            _ = qr["fp32_stream_kl_evals"]["kd_fresh_raw"]["STEP1000"]["kl_full_32"]

            _, mm, msha = load_guarded_step1000_dq(m7cmr.run_ckpt_dir(M7_MU_RET, M7_MU_GSM, m7cmr.DEFAULT_LR, s) / "step1000.pt", m7p.M7_WOV7_HEADS, m_shapes)
            mr = json.loads(m7cmr.default_report_path(M7_MU_RET, M7_MU_GSM, m7cmr.DEFAULT_LR, s).read_text(encoding="utf-8"))
            assert msha == str(mr["config"]["ckpt_1000_sha256"])
            assert int(mm["seed"]) == s and int(mm["step"]) == 1000
            assert abs(float(mm["mu_ret"]) - M7_MU_RET) < 1e-9 and abs(float(mm["mu_gsm"]) - M7_MU_GSM) < 1e-9
            assert str(mm["base_kfac_sha256"]) == m_base_sha and str(mm["retguard_kfac_sha256"]) == m_ret_sha and str(mm["gsm_kfac_sha256"]) == m_gsm_sha
            _ = mr["bf16_evals"]["STEP1000"]["pri_aggregates"]["V_ALL_7_top1"]
            _ = mr["fp32_stream_kl_evals"]["gsm8k_200_all_resp"]["codemathret_step1000"]["mean_kl_full_vocab"]
            _ = mr["fp32_stream_kl_evals"]["humaneval_164_all_resp"]["codemathret_step1000"]["mean_kl_full_vocab"]
            if s == 101:
                _ = mr["real_bench_accuracy"]["UNTOUCHED"]["humaneval"]["replies_sha256"]
                _ = mr["real_bench_accuracy"]["UNTOUCHED"]["gsm8k"]["replies_sha256"]
    print("SELF_TEST_OK")


# ---------------------------------------------------------------------------
# Full Run Orchestrator
# ---------------------------------------------------------------------------
def _compact_family_rank_view(gemma_res: dict[str, Any], qwen3_res: dict[str, Any], mistral_res: dict[str, Any], rl: str) -> dict[str, Any]:
    return {
        "gemma4_e2b_it_W3_RetGuard_mr100": {
            "pct_lm_params": gemma_res["param_budgets_by_rank"][rl]["pct_of_lm_params"],
            "energy_frac": gemma_res["kfac_curvature_by_rank"][rl]["mean_3seed"]["energy_frac"],
            "fp_w3_ratio": gemma_res["kfac_curvature_by_rank"][rl]["mean_3seed"]["fp_w3"]["ratio_of_means_vs_full"],
            "fp_ret_ratio": gemma_res["kfac_curvature_by_rank"][rl]["mean_3seed"]["fp_ret"]["ratio_of_means_vs_full"],
            "fp_ret_tail_label": gemma_res["kfac_curvature_by_rank"][rl]["mean_3seed"]["fp_ret"]["tail_label_ratio_of_means"],
            "chat50_kl_ratio": gemma_res["fp32_chat50_kl_by_rank"][rl]["mean_3seed"]["ratio_of_means_vs_full"],
            "chat50_tail_label": gemma_res["fp32_chat50_kl_by_rank"][rl]["mean_3seed"]["tail_label_ratio_of_means"],
            "WEAK8_pri": gemma_res["bf16_eval_by_rank"][rl]["mean_3seed"]["weak8_pri"],
            "V_ALL_7_pri": gemma_res["bf16_eval_by_rank"][rl]["mean_3seed"]["V_ALL_7_pri"],
            "V_ALL_7_raw": gemma_res["bf16_eval_by_rank"][rl]["mean_3seed"]["V_ALL_7_raw"],
            "V_S3_pri": gemma_res["bf16_eval_by_rank"][rl]["mean_3seed"]["V_S3_pri"],
            "acB_pri": gemma_res["bf16_eval_by_rank"][rl]["mean_3seed"]["alias_chain_B_pri"],
            "missed_cost_bars_no_wt2_3seeds": gemma_res["bf16_eval_by_rank"][rl]["mean_3seed"]["total_missed_cost_bars_no_wt2_3seeds"],
        },
        "qwen3_8b_base_Q8_RetGuard_mr250": {
            "pct_lm_params": qwen3_res["param_budgets_by_rank"][rl]["pct_of_lm_params"],
            "energy_frac": qwen3_res["kfac_curvature_by_rank"][rl]["mean_3seed"]["energy_frac"],
            "fp_mix_ratio": qwen3_res["kfac_curvature_by_rank"][rl]["mean_3seed"]["fp_mix"]["ratio_of_means_vs_full"],
            "fp_ret_ratio": qwen3_res["kfac_curvature_by_rank"][rl]["mean_3seed"]["fp_ret"]["ratio_of_means_vs_full"],
            "fp_ret_tail_label": qwen3_res["kfac_curvature_by_rank"][rl]["mean_3seed"]["fp_ret"]["tail_label_ratio_of_means"],
            "prose50_kl_ratio": qwen3_res["fp32_prose50_kl_by_rank"][rl]["mean_3seed"]["ratio_of_means_vs_full"],
            "kd_kl_ratio": qwen3_res["fp32_kd_fresh_kl_by_rank"][rl]["mean_3seed"]["ratio_of_means_vs_full"],
            "WEAK8_top1": qwen3_res["bf16_eval_by_rank"][rl]["mean_3seed"]["WEAK8_top1"],
            "V_ALL_7_top1": qwen3_res["bf16_eval_by_rank"][rl]["mean_3seed"]["V_ALL_7_top1"],
            "V_S3_top1": qwen3_res["bf16_eval_by_rank"][rl]["mean_3seed"]["V_S3_top1"],
            "missed_c2_of_90": qwen3_res["bf16_eval_by_rank"][rl]["mean_3seed"]["total_missed_c2_of_90"],
        },
        "mistral7b_it_M7_CodeMathRet_mr50_mg100": {
            "pct_lm_params": mistral_res["param_budgets_by_rank"][rl]["pct_of_lm_params"],
            "energy_frac": mistral_res["kfac_curvature_by_rank"][rl]["mean_3seed"]["energy_frac"],
            "fp_mix_ratio": mistral_res["kfac_curvature_by_rank"][rl]["mean_3seed"]["fp_mix"]["ratio_of_means_vs_full"],
            "fp_ret_ratio": mistral_res["kfac_curvature_by_rank"][rl]["mean_3seed"]["fp_ret"]["ratio_of_means_vs_full"],
            "fp_ret_tail_label": mistral_res["kfac_curvature_by_rank"][rl]["mean_3seed"]["fp_ret"]["tail_label_ratio_of_means"],
            "fp_gsm_ratio": mistral_res["kfac_curvature_by_rank"][rl]["mean_3seed"]["fp_gsm"]["ratio_of_means_vs_full"],
            "fp_gsm_tail_label": mistral_res["kfac_curvature_by_rank"][rl]["mean_3seed"]["fp_gsm"]["tail_label_ratio_of_means"],
            "chat50_kl_ratio": mistral_res["fp32_chat50_kl_by_rank"][rl]["mean_3seed"]["ratio_of_means_vs_full"],
            "kd_kl_ratio": mistral_res["fp32_kd_fresh_kl_by_rank"][rl]["mean_3seed"]["ratio_of_means_vs_full"],
            "gsm8k_kl_ratio_vs_full": mistral_res["fp32_realworld_kl_suites"]["gsm8k_200_all_resp"]["by_rank"][rl]["mean_3seed"]["ratio_of_means_vs_full"],
            "gsm8k_kl_ratio_vs_unguarded": mistral_res["fp32_realworld_kl_suites"]["gsm8k_200_all_resp"]["by_rank"][rl]["mean_3seed"]["ratio_vs_unguarded_s101"],
            "gsm8k_tail_label": mistral_res["fp32_realworld_kl_suites"]["gsm8k_200_all_resp"]["by_rank"][rl]["mean_3seed"]["tail_label_ratio_of_means"],
            "he_kl_ratio_vs_full": mistral_res["fp32_realworld_kl_suites"]["humaneval_164_all_resp"]["by_rank"][rl]["mean_3seed"]["ratio_of_means_vs_full"],
            "he_kl_ratio_vs_unguarded": mistral_res["fp32_realworld_kl_suites"]["humaneval_164_all_resp"]["by_rank"][rl]["mean_3seed"]["ratio_vs_unguarded_s101"],
            "he_tail_label": mistral_res["fp32_realworld_kl_suites"]["humaneval_164_all_resp"]["by_rank"][rl]["mean_3seed"]["tail_label_ratio_of_means"],
            "WEAK8_pri": mistral_res["bf16_eval_by_rank"][rl]["mean_3seed"]["WEAK8_pri"],
            "V_ALL_7_pri": mistral_res["bf16_eval_by_rank"][rl]["mean_3seed"]["V_ALL_7_pri"],
            "V_S3_pri": mistral_res["bf16_eval_by_rank"][rl]["mean_3seed"]["V_S3_pri"],
            "acB_pri": mistral_res["bf16_eval_by_rank"][rl]["mean_3seed"]["alias_chain_B_pri"],
            "missed_c2_2pp_of_90": mistral_res["bf16_eval_by_rank"][rl]["mean_3seed"]["total_missed_c2_2pp_of_90"],
            "missed_c2_5pp_of_90": mistral_res["bf16_eval_by_rank"][rl]["mean_3seed"]["total_missed_c2_5pp_of_90"],
        },
    }


def run_all(report_path: Path) -> None:
    import torch

    t0 = time.time()
    assert platform.system() == "Linux" and torch.cuda.is_available()
    assert "paper" not in report_path.resolve().parts, "HARD_BLOCK: zero paper/ writes allowed!"
    pwr_cap = w3s_mod.assert_gpu_power_cap_le_300w(300.01)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    assert not torch.backends.cuda.matmul.allow_tf32 and not torch.backends.cudnn.allow_tf32

    dev = torch.device("cuda")
    gemma_res = run_phase1_gemma(dev)
    qwen3_res = run_phase2_qwen3(dev)
    mistral_res = run_phase3_mistral(dev)

    # Compact cross-family r8 & r16 verdict table directly answering the rank->8 hypothesis
    cross_family_r8_r16_summary = {
        "r8": _compact_family_rank_view(gemma_res, qwen3_res, mistral_res, "r8"),
        "r16": _compact_family_rank_view(gemma_res, qwen3_res, mistral_res, "r16"),
    }

    report = {
        "schema": "exploratory_item_3fam_svd_capstone_v1",
        "experiment": "Item 3Fam-SVD-Capstone (N=3 Families x 3 Seeds x 5 Ranks {2, 4, 8, 16, FULL}, 0 training)",
        "zero_text_stored": True,
        "hardware_and_safety": {
            "gpu_power_cap_w": pwr_cap,
            "tf32_enabled": False,
            "total_elapsed_sec": round(time.time() - t0, 2),
        },
        "protocol": {
            "ranks": list(RANK_LABELS),
            "rescale_frob": False,
            "seeds": list(SEEDS_3),
            "boot_seed": BOOT_SEED_CAPSTONE,
            "n_boot": int(opt_a.BOOT_REPS),
            "tail_hypothesis_thresholds": {
                "TOP_R_CLEAN_SUBSPACE": "<= 1.05x FULL",
                "MILD_TAIL_CONTRIBUTION": "(1.05x, 1.50x] FULL",
                "TAIL_CANCELLATION_REQUIRED": "> 1.50x FULL",
            },
        },
        "cross_family_r8_r16_summary": cross_family_r8_r16_summary,
        "families": {
            "gemma4_e2b_it": gemma_res,
            "qwen3_8b_base": qwen3_res,
            "mistral7b_it": mistral_res,
        },
        "script_sha256": old_s2.sha256_file(Path(__file__).resolve()),
    }

    payload_txt = json.dumps(report, indent=2, allow_nan=False) + "\n"
    kv14_mod._assert_no_privacy_leak(payload_txt, "capstone_report_json")
    report_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = report_path.with_suffix(report_path.suffix + ".tmp")
    tmp.write_text(payload_txt, encoding="utf-8")
    os.replace(tmp, report_path)
    rsha = old_s2.sha256_file(report_path)
    print(
        f"\n[3Fam-SVD-Capstone DONE in {report['hardware_and_safety']['total_elapsed_sec']:.1f}s] "
        f"report={report_path.name} (sha={rsha[:12]})",
        flush=True,
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("self_test", "run"), required=True)
    ap.add_argument("--report-path", type=str, default="")
    args = ap.parse_args()
    rp = Path(args.report_path) if args.report_path else default_report_path()
    if args.mode == "self_test":
        run_self_test(rp)
    else:
        run_all(rp)


if __name__ == "__main__":
    main()
