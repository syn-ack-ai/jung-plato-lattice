#!/usr/bin/env python3
"""Item M7-LoRA-r8: Rank-r Factored Q-Row Bottleneck on Mistral-7B-Instruct-v0.3 (M7_WOV7, s101).

Adaptive autoresearch hypothesis directly motivated by Iter 3 (Item M7-K2-Relay, 31b0428):
  - Iter 3 proved post-hoc top-8 SVD truncation (`trunc_r8`) of full-rank M7_WOV7@1000 retains
    99.7% of out-of-template V_ALL_7 (0.8042 vs 0.8063) and beats FULL on V:T2 (0.9313 vs 0.9292),
    while cutting exact IEEE fp32 chat50 KL MORE THAN IN HALF (2.362e-5 = 0.465x FULL!) and
    recovering +12.7 pp on V:S3 (0.7604 vs 0.6333). Meanwhile ranks 9..128 paid a 2.15x drift tax
    and -12.7 pp V:S3 drop mainly to memorize ambiguous in-template WEAK-8 surfaces.
  - Hypothesis: Training DIRECTLY inside a strict rank-r (default r=8) factored Q-row bottleneck
    `dQ_h = B_h @ A_h` (`B_h: (128, r)` zero-init, `A_h: (r, 4096)` exact orthonormal QR init) on
    the exact same 7 W_OV-selected Chooser heads (`236,544` trainable params total = `0.00326%` of
    Mistral-7B = `15.5x` fewer params than full-rank M7_WOV7!), under the exact same cached Dolly-1,024
    K-FAC penalty (`b6492f6d9e99`, `mu = 2000`), tests whether a hard rank-8 architectural bottleneck
    trains WEAK-8 back up toward 0.87+ WHILE keeping V_ALL_7 >= 0.81, healing V:S3, achieving 0 missed
    c2: stay-out bars, and holding exact IEEE fp32 chat50 KL near ~2.5-3.5e-5!

Safety invariants:
  - 300 W GPU cap, TF32=False, zero_text_stored=True, 0 paper/ edits, privacy-clean JSON (no hostnames),
    resume-safe checkpoints in dedicated mistral7b_it_item_m7_lora_r{rank}_{mix}_{lr_tag}/ dir (never overwrites).
  - Exact 0.0 pre-train zero-delta gate + non-zero gradient-checkpointing parity on BOTH B_h and A_h.
  - Exact 0.000e+00 Phase B IEEE fp32 ZERO_CONTROL parity gate + <128 MB residual VRAM check.
"""

from __future__ import annotations

import argparse
from contextlib import contextmanager
import gc
import json
import math
import os
import platform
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

import run_exploratory_gemma4_e2b_it_g2_step2_train_cuda as old_s2  # noqa: E402
import run_exploratory_gemma4_e2b_it_item_kv14_frozen_key_alignment_cuda as kv14_mod  # noqa: E402
import run_exploratory_gemma4_e2b_it_item_w3s_small_dolly64_kfac_cuda as w3s_mod  # noqa: E402
import run_exploratory_mistral7b_it_item_m7_g1_gap_census_cuda as m7g1  # noqa: E402
import run_exploratory_mistral7b_it_item_m7_g2_3seed_option_a_cuda as opt_a  # noqa: E402
import run_exploratory_mistral7b_it_item_m7_g2_pilot_lr15_cuda as m7lr15  # noqa: E402
import run_exploratory_mistral7b_it_item_m7_g2_pilot_s101_wov7_cuda as m7p  # noqa: E402
import run_exploratory_mistral7b_it_item_m7_s3_bal_5050_cuda as m7bal  # noqa: E402


# ---------------------------------------------------------------------------
# Pinned Constants
# ---------------------------------------------------------------------------
DEFAULT_RANK = 8
DEFAULT_LR_LORA = 3.0e-4   # At orthonormal A (A A^T = I_r) & B=0, step-1 ||dQ|| ~ lr*sqrt(128*8) = 32*lr ~ 0.0096
DEFAULT_MU = m7lr15.LR15_MU  # 2000.0
DEFAULT_STEPS = m7lr15.LR15_STEPS  # 1000
EARLY_STEP = m7lr15.LR15_EARLY_STEP  # 500
WARMUP_STEPS = m7lr15.LR15_WARMUP  # 30
COSINE_MIN_MULT = m7lr15.LR15_COSINE_MIN_MULT  # 0.1
SEED_LORA_INIT_OFFSET = 7000
EXPECTED_KFAC_SHA_PREFIX = m7lr15.EXPECTED_KFAC_SHA_PREFIX  # "b6492f6d9e99"


def format_lr_tag(lr_peak: float) -> str:
    return f"lr{lr_peak:.2e}".replace("+", "").replace("-", "m").replace(".", "p")


def default_report_path(rank: int, mix_name: str, lr_peak: float = DEFAULT_LR_LORA) -> Path:
    lr_tag = format_lr_tag(lr_peak)
    return (
        SCRIPT_DIR.parent
        / "v4_reasoning_unlock"
        / f"exploratory_mistral7b_it_item_m7_lora_r{rank}_{mix_name}_{lr_tag}_report.json"
    )


def default_ckpt_dir(rank: int, mix_name: str, lr_peak: float = DEFAULT_LR_LORA) -> Path:
    lr_tag = format_lr_tag(lr_peak)
    return Path.home() / "systemone" / "saved_livesync_ckpts" / f"mistral7b_it_item_m7_lora_r{rank}_{mix_name}_{lr_tag}"


# ---------------------------------------------------------------------------
# Factored Rank-r Q-Row Patch (Exact Orthonormal A Init, Zero B Init)
# ---------------------------------------------------------------------------
def make_orthonormal_a_init(rank: int, d_model: int, seed: int) -> Any:
    """Deterministic exact orthonormal rows A in R^{rank x d_model} with A @ A^T == I_rank."""
    import torch

    assert 1 <= rank <= d_model, (rank, d_model)
    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    g = torch.randn((d_model, rank), generator=gen, dtype=torch.float64)
    q, _ = torch.linalg.qr(g, mode="reduced")  # (d_model, rank), Q^T Q == I_rank
    A = q.t().contiguous().to(torch.float32)   # (rank, d_model)
    err = float((A.double() @ A.double().t() - torch.eye(rank, dtype=torch.float64)).abs().max().item())
    assert err <= 1e-6, f"Orthonormal A init error: {err}"
    return A


@contextmanager
def sparse_mistral_qrow_lowrank_patch(
    lm: Any,
    heads: tuple[tuple[int, int], ...],
    rank: int,
    init_seed: int,
    dev: Any,
) -> Any:
    """Attach trainable fp32 rank-r factored Q-row deltas dQ_h = B_h @ A_h to specified Mistral heads."""
    import torch

    hd = m7g1.MISTRAL_HEAD_DIM
    D = int(lm.config.hidden_size)
    assert 1 <= rank <= hd, (rank, hd)

    B_map: dict[tuple[int, int], Any] = {}
    A_map: dict[tuple[int, int], Any] = {}
    by_l: dict[int, list[int]] = {}
    params: list[Any] = []
    for idx_h, (l, h) in enumerate(heads):
        a0 = make_orthonormal_a_init(rank, D, seed=int(init_seed) + idx_h * 17 + l * 100 + h).to(dev)
        b0 = torch.zeros((hd, rank), dtype=torch.float32, device=dev)
        pB = torch.nn.Parameter(b0)
        pA = torch.nn.Parameter(a0)
        B_map[(l, h)] = pB
        A_map[(l, h)] = pA
        params.extend([pB, pA])
        by_l.setdefault(l, []).append(h)

    def _materialize_dq_map() -> dict[tuple[int, int], Any]:
        return {lh: torch.matmul(B_map[lh], A_map[lh]) for lh in heads}

    state: dict[str, Any] = {
        "B": B_map,
        "A": A_map,
        "params": params,
        "materialize_dq": _materialize_dq_map,
        "enabled": True,
        "rank": int(rank),
    }

    hooks = []
    for li, h_list in sorted(by_l.items()):
        def _mk(layer_i: int, hs: list[int]) -> Any:
            def _post(_mod: Any, args: Any, out: Any) -> Any:
                if not state["enabled"]:
                    return out
                x = args[0]  # (B, L, D) bf16
                o2 = out.clone()
                for h_i in hs:
                    dq_h = torch.matmul(state["B"][(layer_i, h_i)], state["A"][(layer_i, h_i)])
                    delta = torch.matmul(x, dq_h.to(x.dtype).t())  # (B, L, 128)
                    o2[:, :, h_i * hd : (h_i + 1) * hd] = o2[:, :, h_i * hd : (h_i + 1) * hd] + delta
                return o2
            return _post
        hooks.append(lm.layers[li].self_attn.q_proj.register_forward_hook(_mk(li, h_list)))

    try:
        yield state
    finally:
        for hk in hooks:
            hk.remove()


def verify_exact_rank_le_r(dq_map: dict[tuple[int, int], Any], rank: int) -> dict[str, float]:
    """Assert every head's materialized delta has exact numerical rank <= rank (sv[rank]/sv[0] < 1e-5)."""
    import torch

    tail_ratios: dict[str, float] = {}
    for (li, hi), mat in dq_map.items():
        s = torch.linalg.svdvals(mat.detach().to(torch.float64).cpu())
        s0 = float(s[0].item()) if s.numel() > 0 else 0.0
        tail = float(s[rank].item()) if s.numel() > rank else 0.0
        ratio = tail / max(1e-30, s0) if s0 > 1e-12 else 0.0
        assert ratio <= 1e-5, f"Rank-{rank} violated on L{li}H{hi}: sv[{rank}]/sv[0]={ratio:.3e}"
        tail_ratios[f"L{li}H{hi}"] = float(f"{ratio:.3e}")
    return tail_ratios


def try_resume_lowrank_ckpts(
    ckpt_500_path: Path,
    ckpt_1000_path: Path,
    heads: tuple[tuple[int, int], ...],
    seed: int,
    rng_seed: int,
    arm_tag: str,
    rank: int,
    lr_peak: float,
    mu_kfac: float,
) -> tuple[dict[tuple[int, int], Any], dict[tuple[int, int], Any], dict[str, Any]] | None:
    """Dedicated low-rank checkpoint resume validating arm, seed, rng_seed, step, heads, rank, lr_peak, mu_kfac."""
    import torch

    if not (ckpt_500_path.is_file() and ckpt_1000_path.is_file()):
        return None

    loaded: list[tuple[dict[tuple[int, int], Any], dict[str, Any]]] = []
    for p, exp_step in ((ckpt_500_path, EARLY_STEP), (ckpt_1000_path, DEFAULT_STEPS)):
        pl = torch.load(p, map_location="cpu", weights_only=False)
        assert pl.get("arm") == arm_tag, (pl.get("arm"), arm_tag)
        assert int(pl.get("seed", -1)) == int(seed), (pl.get("seed"), seed)
        assert int(pl.get("rng_seed", -1)) == int(rng_seed), (pl.get("rng_seed"), rng_seed)
        assert int(pl.get("step", -1)) == int(exp_step), (pl.get("step"), exp_step)
        assert int(pl.get("rank", -1)) == int(rank), (pl.get("rank"), rank)
        assert abs(float(pl.get("lr_peak", -1.0)) - float(lr_peak)) <= 1e-12, (pl.get("lr_peak"), lr_peak)
        assert abs(float(pl.get("mu_kfac", -1.0)) - float(mu_kfac)) <= 1e-12, (pl.get("mu_kfac"), mu_kfac)
        got_heads = tuple((int(x[0]), int(x[1])) for x in pl["heads"])
        assert got_heads == tuple(heads), (got_heads, heads)
        dq = {
            (l, h): pl["dq"][f"{l}:{h}"].detach().cpu().float().clone()
            for (l, h) in heads
        }
        for lh, mat in dq.items():
            assert tuple(mat.shape) == (m7g1.MISTRAL_HEAD_DIM, m7g1.MISTRAL_HIDDEN_SIZE), (lh, mat.shape)
        loaded.append((dq, pl))

    dq_500, _pl500 = loaded[0]
    dq_1000, pl1000 = loaded[1]
    rt500 = verify_exact_rank_le_r(dq_500, rank)
    rt1000 = verify_exact_rank_le_r(dq_1000, rank)
    expected_params = len(heads) * (m7g1.MISTRAL_HEAD_DIM * rank + rank * m7g1.MISTRAL_HIDDEN_SIZE)
    info = {
        "arm": arm_tag,
        "seed": int(seed),
        "rng_seed": int(rng_seed),
        "rank": int(rank),
        "n_trainable_params": expected_params,
        "param_compression_vs_full": round(m7p.EXPECTED_M7_WOV7_PARAMS / float(expected_params), 3),
        "lr_peak": float(lr_peak),
        "mu_kfac": float(mu_kfac),
        "resumed_from_verified_ckpts": True,
        "rank_tail_ratio_step500": rt500,
        "rank_tail_ratio_step1000": rt1000,
        "step500_ckpt_sha256": old_s2.sha256_file(ckpt_500_path),
        "step1000_ckpt_sha256": old_s2.sha256_file(ckpt_1000_path),
        "history": list(pl1000.get("history", [])),
    }
    return dq_500, dq_1000, info


# ---------------------------------------------------------------------------
# Single-Seed Factored Low-Rank Training Helper
# ---------------------------------------------------------------------------
def train_one_seed_lowrank_qrow(
    lm: Any,
    W_lm: Any,
    heads: tuple[tuple[int, int], ...],
    layers: tuple[int, ...],
    rank: int,
    lr_peak: float,
    mu_kfac: float,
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

    expected_params = len(heads) * (m7g1.MISTRAL_HEAD_DIM * rank + rank * m7g1.MISTRAL_HIDDEN_SIZE)
    train_hist: list[dict[str, Any]] = []
    dq_500: dict[tuple[int, int], Any] = {}
    dq_1000: dict[tuple[int, int], Any] = {}
    t_tr0 = time.time()
    torch.cuda.reset_peak_memory_stats(dev)

    with sparse_mistral_qrow_lowrank_patch(lm, heads, rank, init_seed=rng_seed + SEED_LORA_INIT_OFFSET, dev=dev) as sp:
        n_params = sum(int(p.numel()) for p in sp["params"])
        assert n_params == expected_params, (n_params, expected_params)

        # 1. Exact 0.0 zero-delta parity gate at init (B == 0 -> dQ == 0)
        h_p0, cos0, sin0, ok0, lp0 = m7p._mistral_prefix_to_layer(lm, tr_ids[:2], m7p.START_LAYER_M7, dev)
        with torch.inference_mode():
            sp["enabled"] = False
            o0 = m7p._mistral_forward_from_layer(lm, h_p0, cos0, sin0, ok0, m7p.START_LAYER_M7, use_checkpoint=False)
            sp["enabled"] = True
            o1 = m7p._mistral_forward_from_layer(lm, h_p0, cos0, sin0, ok0, m7p.START_LAYER_M7, use_checkpoint=False)
            assert float((o1 - o0).abs().max().item()) == 0.0

        # 2. Gradient-checkpointing parity on BOTH B and A (using tiny probe B=1e-3, then reset B=0!)
        with torch.no_grad():
            for pB in sp["B"].values():
                pB.fill_(1e-3)
        ans0 = torch.tensor(tr_ans[:2], dtype=torch.long, device=dev)
        o_nc = m7p._mistral_forward_from_layer(lm, h_p0, cos0, sin0, ok0, m7p.START_LAYER_M7, use_checkpoint=False)
        l_nc = F.cross_entropy(F.linear(o_nc[torch.arange(2, device=dev), lp0, :].to(W_lm.dtype), W_lm).float(), ans0)
        g_nc = torch.autograd.grad(l_nc, sp["params"])
        o_ck = m7p._mistral_forward_from_layer(lm, h_p0, cos0, sin0, ok0, m7p.START_LAYER_M7, use_checkpoint=True)
        l_ck = F.cross_entropy(F.linear(o_ck[torch.arange(2, device=dev), lp0, :].to(W_lm.dtype), W_lm).float(), ans0)
        g_ck = torch.autograd.grad(l_ck, sp["params"])
        max_gdiff = max(float((a - b).abs().max().item()) for a, b in zip(g_nc, g_ck))
        assert all(float(g.abs().max().item()) > 0.0 for g in g_ck) and max_gdiff <= 1e-4, max_gdiff
        with torch.no_grad():
            for pB in sp["B"].values():
                pB.zero_()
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
                h_pre, cos, sin, ok_4d, lp = m7p._mistral_prefix_to_layer(lm, b_seqs, m7p.START_LAYER_M7, dev)
                h_out = m7p._mistral_forward_from_layer(lm, h_pre, cos, sin, ok_4d, m7p.START_LAYER_M7, use_checkpoint=True)
                logits = F.linear(h_out[torch.arange(len(b_seqs), device=dev), lp, :].to(W_lm.dtype), W_lm).float()
                ce = F.cross_entropy(logits, b_ans)
                (ce / float(m7p.PILOT_GRAD_ACCUM)).backward()
                s_ce += float(ce.item()) / float(m7p.PILOT_GRAD_ACCUM)
                del h_pre, cos, sin, ok_4d, lp, h_out, logits, ce

            # Exact K-FAC quadratic penalty via m7p.kfac_quad_penalty on materialized dQ_h = B_h @ A_h!
            dq_cur = sp["materialize_dq"]()
            fpen = torch.zeros((), dtype=torch.float32, device=dev)
            for (li, hi) in heads:
                fpen = fpen + m7p.kfac_quad_penalty(dq_cur[(li, hi)], G_mix_gpu[(li, hi)], A_mix_gpu[li])
            fpen_pre = float(fpen.item())
            (float(mu_kfac) * fpen).backward()
            del dq_cur, fpen
            gnorm = float(torch.nn.utils.clip_grad_norm_(sp["params"], m7p.PILOT_GRAD_CLIP).item())
            assert math.isfinite(s_ce) and math.isfinite(fpen_pre) and math.isfinite(gnorm), (step, s_ce, fpen_pre, gnorm)
            opt.step()

            if step in (1, 50, 100, 250, 500, 700, 1000):
                with torch.no_grad():
                    dq_cpu_snap = {lh: torch.matmul(sp["B"][lh], sp["A"][lh]).detach().cpu().float() for lh in heads}
                bd = m7p.eval_kfac_breakdown(dq_cpu_snap, A_mix_cpu_f32, G_mix_cpu_f32, A_parts_cpu_f32, G_parts_cpu_f32, heads)
                row = {
                    "step": step,
                    "lr": round(cur_lr, 8),
                    "loss_ce": round(s_ce, 5),
                    "mu_times_fpen_pre": round(float(mu_kfac) * fpen_pre, 5),
                    "fp_mix": float(f"{float(bd['fpen_mixed_total']):.6e}"),
                    "fp_xstruct_raw": float(f"{float(bd['fpen_by_part_raw']['xstruct']):.6e}"),
                    "fp_chat_raw": float(f"{float(bd['fpen_by_part_raw']['chat']):.6e}"),
                    "fp_wt2_raw": float(f"{float(bd['fpen_by_part_raw']['wt2']):.6e}"),
                    "dq_l2": round(float(bd["delta_l2"]), 5),
                    "gnorm_raw": round(gnorm, 4),
                }
                train_hist.append(row)
                print(
                    f"    [{arm_tag} s{seed} r={rank} step {step:4d}] ce={s_ce:.4f} mu*fp_pre={row['mu_times_fpen_pre']:.4f} "
                    f"fp_mix={bd['fpen_mixed_total']:.2e} ||dQ||={bd['delta_l2']:.3f} gnorm={gnorm:.1f}",
                    flush=True,
                )

            if step == EARLY_STEP:
                with torch.no_grad():
                    dq_500 = {lh: torch.matmul(sp["B"][lh], sp["A"][lh]).detach().cpu().float().clone() for lh in heads}
                old_s2.atomic_torch_save(
                    ckpt_500_path,
                    {
                        "arm": arm_tag,
                        "seed": seed,
                        "rng_seed": rng_seed,
                        "step": EARLY_STEP,
                        "rank": rank,
                        "lr_peak": lr_peak,
                        "mu_kfac": mu_kfac,
                        "heads": [[l, h] for (l, h) in heads],
                        "dq": {f"{l}:{h}": v for (l, h), v in dq_500.items()},
                    },
                )
            elif step == DEFAULT_STEPS:
                with torch.no_grad():
                    dq_1000 = {lh: torch.matmul(sp["B"][lh], sp["A"][lh]).detach().cpu().float().clone() for lh in heads}
                    B_save = {f"{l}:{h}": sp["B"][(l, h)].detach().cpu().float().clone() for (l, h) in heads}
                    A_save = {f"{l}:{h}": sp["A"][(l, h)].detach().cpu().float().clone() for (l, h) in heads}
                old_s2.atomic_torch_save(
                    ckpt_1000_path,
                    {
                        "arm": arm_tag,
                        "seed": seed,
                        "rng_seed": rng_seed,
                        "step": DEFAULT_STEPS,
                        "rank": rank,
                        "lr_peak": lr_peak,
                        "mu_kfac": mu_kfac,
                        "heads": [[l, h] for (l, h) in heads],
                        "dq": {f"{l}:{h}": v for (l, h), v in dq_1000.items()},
                        "B": B_save,
                        "A": A_save,
                        "history": train_hist,
                    },
                )
        del opt

    del A_mix_gpu, G_mix_gpu, sp
    gc.collect()
    torch.cuda.empty_cache()
    peak_gb = round(float(torch.cuda.max_memory_allocated(dev)) / (1024.0 ** 3), 2)
    rank_500 = verify_exact_rank_le_r(dq_500, rank)
    rank_1000 = verify_exact_rank_le_r(dq_1000, rank)
    info = {
        "arm": arm_tag,
        "seed": seed,
        "rng_seed": rng_seed,
        "rank": rank,
        "n_trainable_params": expected_params,
        "param_compression_vs_full": round(m7p.EXPECTED_M7_WOV7_PARAMS / float(expected_params), 3),
        "lr_peak": lr_peak,
        "mu_kfac": mu_kfac,
        "resumed_from_verified_ckpts": False,
        "grad_ckpt_max_diff": float(f"{max_gdiff:.3e}"),
        "train_elapsed_sec": round(time.time() - t_tr0, 2),
        "train_peak_vram_gb": peak_gb,
        "rank_tail_ratio_step500": rank_500,
        "rank_tail_ratio_step1000": rank_1000,
        "step500_ckpt_sha256": old_s2.sha256_file(ckpt_500_path),
        "step1000_ckpt_sha256": old_s2.sha256_file(ckpt_1000_path),
        "history": train_hist,
    }
    return dq_500, dq_1000, info


# ---------------------------------------------------------------------------
# CPU Self-Test (--mode self_test)
# ---------------------------------------------------------------------------
def run_self_test(rank: int, mix_name: str, lr_peak: float, report_path: Path) -> None:
    import torch

    assert 1 <= rank <= m7g1.MISTRAL_HEAD_DIM, f"rank must be in [1, {m7g1.MISTRAL_HEAD_DIM}], got {rank}"
    assert "paper" not in report_path.resolve().parts, "HARD_BLOCK: zero paper/ writes allowed!"
    kv14_mod._assert_no_privacy_leak(Path(__file__).read_text(encoding="utf-8"), "self_script")
    w3s_mod.assert_gpu_power_cap_le_300w(300.01)

    # 1. Verify exact orthonormal A init, exact rank-r materialization, AND closed-form K-FAC gradients through B @ A!
    A0 = make_orthonormal_a_init(rank, m7g1.MISTRAL_HIDDEN_SIZE, seed=20262999)
    assert tuple(A0.shape) == (rank, m7g1.MISTRAL_HIDDEN_SIZE)
    B_p = torch.nn.Parameter(torch.randn((m7g1.MISTRAL_HEAD_DIM, rank), dtype=torch.float32) * 0.05)
    A_p = torch.nn.Parameter(A0.clone())
    dmat = torch.matmul(B_p, A_p)
    rt = verify_exact_rank_le_r({(18, 0): dmat}, rank)
    assert rt["L18H0"] <= 1e-6

    G_s = torch.randn((m7g1.MISTRAL_HEAD_DIM, m7g1.MISTRAL_HEAD_DIM), dtype=torch.float32)
    G_s = 0.5 * (G_s + G_s.t()) * 0.01
    A_kf_s = torch.randn((32, 32), dtype=torch.float32)
    A_kf_s = 0.5 * (A_kf_s + A_kf_s.t()) * 0.01
    B_s = torch.nn.Parameter(torch.randn((m7g1.MISTRAL_HEAD_DIM, rank), dtype=torch.float32) * 0.1)
    A_s = torch.nn.Parameter(torch.randn((rank, 32), dtype=torch.float32) * 0.1)
    d_s = torch.matmul(B_s, A_s)
    pen_s = m7p.kfac_quad_penalty(d_s, G_s, A_kf_s)
    gB, gA = torch.autograd.grad(pen_s, (B_s, A_s))
    exp_gB = G_s @ d_s.detach() @ A_kf_s @ A_s.detach().t()
    exp_gA = B_s.detach().t() @ G_s @ d_s.detach() @ A_kf_s
    assert float((gB - exp_gB).abs().max().item()) <= 1e-5
    assert float((gA - exp_gA).abs().max().item()) <= 1e-5

    # 2. Verify cached K-FAC schema & live eval_kfac_breakdown on synthetic dq
    kfac_path = m7p.default_ckpt_dir() / "kfac_m7_wov7_bigchat_1024.pt"
    assert kfac_path.is_file() and old_s2.sha256_file(kfac_path).startswith(EXPECTED_KFAC_SHA_PREFIX)
    kf = torch.load(kfac_path, map_location="cpu", weights_only=False)
    for kreq in ("A_mix", "G_mix", "A_parts", "G_parts"):
        assert kreq in kf, kreq
    for part in ("xstruct", "chat", "wt2"):
        assert part in kf["A_parts"] and part in kf["G_parts"], part
    A_mix_c = {int(k): v.float() for k, v in kf["A_mix"].items()}
    G_mix_c = {(int(k[0]), int(k[1])): v.float() for k, v in kf["G_mix"].items()}
    A_parts_c = {pk: {int(k): v.float() for k, v in pv.items()} for pk, pv in kf["A_parts"].items()}
    G_parts_c = {pk: {(int(k[0]), int(k[1])): v.float() for k, v in pv.items()} for pk, pv in kf["G_parts"].items()}
    synth_dq = {lh: torch.zeros((m7g1.MISTRAL_HEAD_DIM, m7g1.MISTRAL_HIDDEN_SIZE), dtype=torch.float32) for lh in m7p.M7_WOV7_HEADS}
    synth_dq[(18, 0)] = dmat.detach()
    bd = m7p.eval_kfac_breakdown(synth_dq, A_mix_c, G_mix_c, A_parts_c, G_parts_c, m7p.M7_WOV7_HEADS)
    assert bd["fpen_mixed_total"] > 0.0 and "xstruct" in bd["fpen_by_part_raw"] and "chat" in bd["fpen_by_part_raw"]
    del kf, A_mix_c, G_mix_c, A_parts_c, G_parts_c

    # 3. Verify upstream committed report keys read by run_all()
    ref_lr15 = json.loads(m7lr15.default_report_path().read_text(encoding="utf-8"))
    kl_blk = ref_lr15["fp32_stream_kl_evals"]["M7_WOV7_lr15_step1000"]
    assert float(kl_blk["chat50_fp32"]["kl_full_32"]) > 0.0 and float(kl_blk["kd_fresh_fp32"]["kl_full_32"]) > 0.0
    ref_3e4 = json.loads(m7p.default_report_path().read_text(encoding="utf-8"))
    assert len(str(ref_3e4["datasets_and_kfac"]["kd_fresh_gen_stats"]["replies_tok_ids_sha256"])) == 64

    # 4. Unit-test dedicated try_resume_lowrank_ckpts (accepts exact match, rejects wrong rank & wrong lr_peak!)
    with tempfile.TemporaryDirectory() as td:
        tp500 = Path(td) / "s500.pt"
        tp1000 = Path(td) / "s1000.pt"
        for tp, stp in ((tp500, EARLY_STEP), (tp1000, DEFAULT_STEPS)):
            torch.save(
                {
                    "arm": "TEST_ARM",
                    "seed": 101,
                    "rng_seed": 999,
                    "step": stp,
                    "rank": rank,
                    "lr_peak": lr_peak,
                    "mu_kfac": DEFAULT_MU,
                    "heads": [[l, h] for (l, h) in m7p.M7_WOV7_HEADS],
                    "dq": {f"{l}:{h}": synth_dq[(l, h)] for (l, h) in m7p.M7_WOV7_HEADS},
                    "history": [],
                },
                tp,
            )
        ok_res = try_resume_lowrank_ckpts(tp500, tp1000, m7p.M7_WOV7_HEADS, 101, 999, "TEST_ARM", rank, lr_peak, DEFAULT_MU)
        assert ok_res is not None and ok_res[2]["rank"] == rank
        for bad_r, bad_lr in ((rank + 1, lr_peak), (rank, lr_peak * 2.0)):
            caught = False
            try:
                try_resume_lowrank_ckpts(tp500, tp1000, m7p.M7_WOV7_HEADS, 101, 999, "TEST_ARM", bad_r, bad_lr, DEFAULT_MU)
            except AssertionError:
                caught = True
            assert caught, (bad_r, bad_lr)

    n_params = len(m7p.M7_WOV7_HEADS) * (m7g1.MISTRAL_HEAD_DIM * rank + rank * m7g1.MISTRAL_HIDDEN_SIZE)
    assert json.dumps({"rank": rank, "mix": mix_name, "lr": lr_peak, "n_params": n_params, "rt": rt}, allow_nan=False)

    print(
        f"SELF_TEST_OK: Item M7-LoRA-r{rank} ({mix_name}, {format_lr_tag(lr_peak)}) | exact orthonormal A, "
        f"rank<={rank}, K-FAC autograd & breakdown, resume guard verified | "
        f"params={n_params:,} ({m7p.EXPECTED_M7_WOV7_PARAMS/n_params:.2f}x smaller) | power<=300W | privacy clean.",
        flush=True,
    )


# ---------------------------------------------------------------------------
# Main Run (--mode run)
# ---------------------------------------------------------------------------
def run_all(rank: int, mix_name: str, lr_peak: float, report_path: Path) -> None:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    t0 = time.time()
    assert 1 <= rank <= m7g1.MISTRAL_HEAD_DIM, f"rank must be in [1, {m7g1.MISTRAL_HEAD_DIM}], got {rank}"
    assert platform.system() == "Linux" and torch.cuda.is_available()
    assert "paper" not in report_path.resolve().parts, "HARD_BLOCK: zero paper/ writes allowed!"
    pwr_cap = w3s_mod.assert_gpu_power_cap_le_300w(300.01)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    assert not torch.backends.cuda.matmul.allow_tf32 and not torch.backends.cudnn.allow_tf32

    kfac_path = m7p.default_ckpt_dir() / "kfac_m7_wov7_bigchat_1024.pt"
    kfac_sha = old_s2.sha256_file(kfac_path)
    assert kfac_sha.startswith(EXPECTED_KFAC_SHA_PREFIX)
    kf_payload = torch.load(kfac_path, map_location="cpu", weights_only=False)
    A_mix_cpu_f32 = {int(k): v.float().cpu() for k, v in kf_payload["A_mix"].items()}
    G_mix_cpu_f32 = {(int(k[0]), int(k[1])): v.float().cpu() for k, v in kf_payload["G_mix"].items()}
    A_parts_cpu_f32 = {pk: {int(k): v.float().cpu() for k, v in pv.items()} for pk, pv in kf_payload["A_parts"].items()}
    G_parts_cpu_f32 = {pk: {(int(k[0]), int(k[1])): v.float().cpu() for k, v in pv.items()} for pk, pv in kf_payload["G_parts"].items()}

    ref_3e4 = json.loads(m7p.default_report_path().read_text(encoding="utf-8"))
    ref_lr15 = json.loads(m7lr15.default_report_path().read_text(encoding="utf-8"))

    snap = m7g1.mistral_snapshot_dir()
    mtok = AutoTokenizer.from_pretrained(str(snap), local_files_only=True)
    tok_info = m7g1.verify_mistral_tokenizer_hygiene(mtok)

    print(f"[M7-LoRA-r{rank}] Building CPU datasets (mix={mix_name}, lr={lr_peak:.1e})...", flush=True)
    cpu = m7p.build_all_option_c_cpu_inputs(mtok, tok_info)
    if mix_name == "mix_a":
        tr_ids, tr_ans = cpu["tr_ids"], cpu["tr_ans"]
        mix_meta = {"mix": "mix_a", "tr_ids_sha256": cpu["tr_ids_sha256"]}
    else:
        assert mix_name == "mix_b_bal"
        tr_ids, tr_ans, bal_audit, _ = m7bal.build_mistral_mix_b_bal_tokens(mtok, tok_info)
        mix_meta = {"mix": "mix_b_bal", "tr_ids_sha256": bal_audit["mistral_tr_ids_sha256"]}
    pri_eval_idxs = [i for c in m7p.EVAL_PRI_CELLS for i in cpu["slice_indices"][c]]
    raw_eval_idxs = [i for c in m7p.EVAL_RAW_CELLS for i in cpu["slice_indices"][c]]

    print(f"[M7-LoRA-r{rank}] Loading {m7g1.MODEL_ID_MISTRAL} (bf16, sdpa, pwr_cap={pwr_cap:.1f}W)...", flush=True)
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
    orig_q_slices = {
        (li, hi): lm.layers[li].self_attn.q_proj.weight.detach()[hi * hd : (hi + 1) * hd, :].cpu().clone()
        for (li, hi) in m7p.M7_WOV7_HEADS
    }

    chat50_reps, chat50_rep_sha, _ = m7p.batch_greedy_generate_mistral(model, cpu["chat50_ids"], 48, 10, dev)
    assert chat50_rep_sha == m7p.EXPECTED_M7_CHAT50_SHA
    kd_reps, kd_rep_sha, _ = m7p.batch_greedy_generate_mistral(model, cpu["kd_fresh_ids"], 48, 20, dev)
    assert kd_rep_sha == ref_3e4["datasets_and_kfac"]["kd_fresh_gen_stats"]["replies_tok_ids_sha256"]
    chat50_full = [p + r for p, r in zip(cpu["chat50_ids"], chat50_reps)]
    chat50_plens = [len(p) for p in cpu["chat50_ids"]]
    kd_full = [p + r for p, r in zip(cpu["kd_fresh_ids"], kd_reps)]
    kd_plens = [len(p) for p in cpu["kd_fresh_ids"]]

    lr_tag = format_lr_tag(lr_peak)
    arm_tag = f"M7_WOV7_LORA_R{rank}_{mix_name.upper()}_{lr_tag.upper()}"
    ckpt_dir = default_ckpt_dir(rank, mix_name, lr_peak)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    p500 = ckpt_dir / f"m7_wov7_s101_lora_r{rank}_{mix_name}_{lr_tag}_step500.pt"
    p1000 = ckpt_dir / f"m7_wov7_s101_lora_r{rank}_{mix_name}_{lr_tag}_step1000.pt"

    resumed = try_resume_lowrank_ckpts(
        p500, p1000, m7p.M7_WOV7_HEADS, 101, m7p.SEED_M7_TRAIN_S101, arm_tag, rank, lr_peak, DEFAULT_MU
    )
    if resumed is not None:
        dq_500, dq_1000, tr_info = resumed
        print(f"[M7-LoRA-r{rank}] Resumed verified existing checkpoints!", flush=True)
    else:
        assert not p500.exists() and not p1000.exists(), f"Refusing overwrite: {p500.exists()}/{p1000.exists()}"
        dq_500, dq_1000, tr_info = train_one_seed_lowrank_qrow(
            lm, W_lm, m7p.M7_WOV7_HEADS, m7p.M7_WOV7_LAYERS, rank, lr_peak, DEFAULT_MU,
            A_mix_cpu_f32, G_mix_cpu_f32, A_parts_cpu_f32, G_parts_cpu_f32,
            tr_ids, tr_ans, 101, m7p.SEED_M7_TRAIN_S101, p500, p1000, arm_tag, dev,
        )

    print(f"[M7-LoRA-r{rank}] Evaluating UNTOUCHED, step 500, and step 1,000 (bf16)...", flush=True)
    m7p.apply_or_restore_mistral_q_deltas(lm, orig_q_slices, None)
    ev_base, _, _ = opt_a.eval_bf16_arm_with_hits(
        model, lm, W_lm, cpu["records"], pri_eval_idxs, raw_eval_idxs,
        cpu["wt2_eval_raw"], cpu["wt2_eval_bos"], cpu["chat50_ids"], chat50_reps, tok_info, dev,
    )
    assert ev_base["bf16_greedy_chat50"]["n_identical_of_50"] == 50
    m7p.apply_or_restore_mistral_q_deltas(lm, orig_q_slices, dq_500)
    ev_500, _, _ = opt_a.eval_bf16_arm_with_hits(
        model, lm, W_lm, cpu["records"], pri_eval_idxs, raw_eval_idxs,
        cpu["wt2_eval_raw"], cpu["wt2_eval_bos"], cpu["chat50_ids"], chat50_reps, tok_info, dev,
    )
    m7p.apply_or_restore_mistral_q_deltas(lm, orig_q_slices, dq_1000)
    ev_1000, _, _ = opt_a.eval_bf16_arm_with_hits(
        model, lm, W_lm, cpu["records"], pri_eval_idxs, raw_eval_idxs,
        cpu["wt2_eval_raw"], cpu["wt2_eval_bos"], cpu["chat50_ids"], chat50_reps, tok_info, dev,
    )

    m7p.apply_or_restore_mistral_q_deltas(lm, orig_q_slices, None)
    for (li, hi), orig_s in orig_q_slices.items():
        cur_s = lm.layers[li].self_attn.q_proj.weight.detach()[hi * hd : (hi + 1) * hd, :].cpu()
        assert torch.equal(cur_s, orig_s), f"Pre-PhaseB restore mismatch at L{li}H{hi}"

    stayout_500 = m7bal.compute_stayout_bars(ev_base["cost_families_12_pri"], ev_500["cost_families_12_pri"])
    stayout_1000 = m7bal.compute_stayout_bars(ev_base["cost_families_12_pri"], ev_1000["cost_families_12_pri"])

    print(f"[M7-LoRA-r{rank}] Phase B: Layer-streamed exact IEEE fp32 KL on chat50 & OASST2 KD fresh...", flush=True)
    model_cpu = model.to("cpu")
    del model, lm, W_lm, cpu
    gc.collect()
    torch.cuda.empty_cache()

    lm_cpu = model_cpu.model
    W_lm_cpu = model_cpu.lm_head.weight.detach()
    chat50_ctx = m7p.build_fp32_stream_context(lm_cpu, chat50_full, chat50_plens, m7p.START_LAYER_M7, dev, batch_size=10)
    kd_ctx = m7p.build_fp32_stream_context(lm_cpu, kd_full, kd_plens, m7p.START_LAYER_M7, dev, batch_size=10)

    kl_c50_z = m7p.eval_fp32_stream_kl(lm_cpu, W_lm_cpu, chat50_ctx, None, dev)
    kl_kd_z = m7p.eval_fp32_stream_kl(lm_cpu, W_lm_cpu, kd_ctx, None, dev)
    assert kl_c50_z["kl_full_32"] == 0.0 and kl_c50_z["tf_id48_identical_rate"] == 1.0
    assert kl_kd_z["kl_full_32"] == 0.0 and kl_kd_z["tf_id48_identical_rate"] == 1.0

    kl_c50_500 = m7p.eval_fp32_stream_kl(lm_cpu, W_lm_cpu, chat50_ctx, dq_500, dev)
    kl_c50_1000 = m7p.eval_fp32_stream_kl(lm_cpu, W_lm_cpu, chat50_ctx, dq_1000, dev)
    kl_kd_500 = m7p.eval_fp32_stream_kl(lm_cpu, W_lm_cpu, kd_ctx, dq_500, dev)
    kl_kd_1000 = m7p.eval_fp32_stream_kl(lm_cpu, W_lm_cpu, kd_ctx, dq_1000, dev)

    del model_cpu, lm_cpu, W_lm_cpu, chat50_ctx, kd_ctx
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.synchronize()
    res_mb = round(torch.cuda.memory_allocated(dev) / (1024.0 ** 2), 2)
    assert res_mb < 128.0

    ref1_kl = float(ref_lr15["fp32_stream_kl_evals"]["M7_WOV7_lr15_step1000"]["chat50_fp32"]["kl_full_32"])
    ref1_kd = float(ref_lr15["fp32_stream_kl_evals"]["M7_WOV7_lr15_step1000"]["kd_fresh_fp32"]["kl_full_32"])
    c50_kl = float(kl_c50_1000["kl_full_32"])
    kd_kl = float(kl_kd_1000["kl_full_32"])
    w8 = float(ev_1000["pri_aggregates"]["WEAK8_top1"])
    v7 = float(ev_1000["pri_aggregates"]["V_ALL_7_top1"])
    vs3 = float(ev_1000["key_cells_pri"]["V:S3_scope_return"])

    report = {
        "schema": "exploratory_mistral7b_it_item_m7_lora_qrow_v1",
        "experiment": f"Item M7-LoRA-r{rank}: Rank-{rank} Factored Q-Row Bottleneck ({mix_name}, {lr_tag}, s101)",
        "model_id": m7g1.MODEL_ID_MISTRAL,
        "model_revision": m7g1.EXPECTED_REV_MISTRAL,
        "zero_text_stored": True,
        "hardware_and_safety": {
            "gpu_power_cap_w": pwr_cap,
            "tf32_enabled": False,
            "residual_vram_mb_post_unload": res_mb,
            "total_elapsed_sec": round(time.time() - t0, 2),
        },
        "config": {
            "arm_tag": arm_tag,
            "heads": [f"L{l}H{h}" for l, h in m7p.M7_WOV7_HEADS],
            "rank": rank,
            "mix": mix_meta,
            "kfac_sha256": kfac_sha,
            "lr_peak": lr_peak,
            "mu_kfac": DEFAULT_MU,
            "steps": DEFAULT_STEPS,
            "seed": 101,
            "ckpt_500_sha256": old_s2.sha256_file(p500),
            "ckpt_1000_sha256": old_s2.sha256_file(p1000),
        },
        "train_info": tr_info,
        "bf16_evals": {"UNTOUCHED": ev_base, "STEP500": ev_500, "STEP1000": ev_1000},
        "stayout_bars": {"STEP500": stayout_500, "STEP1000": stayout_1000},
        "fp32_stream_kl_evals": {
            "chat50": {"ZERO_CONTROL": kl_c50_z, "STEP500": kl_c50_500, "STEP1000": kl_c50_1000},
            "kd_fresh_oasst2": {"ZERO_CONTROL": kl_kd_z, "STEP500": kl_kd_500, "STEP1000": kl_kd_1000},
        },
        "ratios_vs_iter1_fullrank_s101": {
            "chat50_kl_ratio": round(c50_kl / ref1_kl, 4),
            "kd_fresh_kl_ratio": round(kd_kl / ref1_kd, 4),
        },
        "script_sha256": old_s2.sha256_file(Path(__file__)),
    }

    txt = json.dumps(report, indent=2, allow_nan=False)
    kv14_mod._assert_no_privacy_leak(txt, "m7_lora_report_json")
    report_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_p = report_path.with_suffix(report_path.suffix + ".tmp")
    tmp_p.write_text(txt + "\n", encoding="utf-8")
    os.replace(tmp_p, report_path)
    rep_sha = old_s2.sha256_file(report_path)
    print(
        f"[M7-LoRA-r{rank} DONE in {time.time()-t0:.1f}s] WEAK8={w8:.4f} V7={v7:.4f} S3={vs3:.4f} | "
        f"missed_c2={stayout_1000['n_missed']} | chat50_kl32={c50_kl:.3e} ({c50_kl/ref1_kl:.3f}x full) | "
        f"report={report_path.name} (sha={rep_sha[:12]})",
        flush=True,
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("self_test", "run"), required=True)
    ap.add_argument("--rank", type=int, default=DEFAULT_RANK)
    ap.add_argument("--mix", choices=("mix_a", "mix_b_bal"), default="mix_a")
    ap.add_argument("--lr", type=float, default=DEFAULT_LR_LORA)
    ap.add_argument("--report-path", type=Path, default=None)
    args = ap.parse_args()
    rp = args.report_path if args.report_path is not None else default_report_path(args.rank, args.mix, args.lr)
    if args.mode == "self_test":
        run_self_test(args.rank, args.mix, args.lr, rp)
    else:
        run_all(args.rank, args.mix, args.lr, rp)


if __name__ == "__main__":
    main()
