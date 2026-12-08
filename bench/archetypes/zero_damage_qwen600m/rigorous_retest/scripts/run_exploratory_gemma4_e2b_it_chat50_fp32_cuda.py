#!/usr/bin/env python3
"""21:30 PT CHAT50_FP32: Side-by-side bf16 vs true fp32-tail chat50 KL & identical-match.

Implements AUTHOR'S NOTE 2026-12-07 21:30 PT (`CHAT50_FP32`, ~3 min, forward-only):
  - Common start_layer = 15 across ALL arms against ONE shared L15-tail untouched reference
    (pure IEEE fp32 with allow_tf32=False, fp64 exact full-vocab KL & top-32 KL) so
    cross-depth comparisons (L15 vs L24 vs L27 vs L29) are apples-to-apples.
  - Same 50 chat requests, side by side in bf16 (exact legacy eval_chat_cost_50 + companion
    bf16 eager L15-tail check on identical cache) and true fp32 tail:
      (a) Noise-floor controls: random-direction deltas of L2 in {1e-3, 1e-2, 1e-1} on
          L15H1, L24H7, L27H7 (3 draws each = 27 disjoint seeds 20262665..20262691, logged;
          also logs n_bf16_weights_changed and realized_bf16_l2 per draw).
      (b) s101 saved deltas: TESTC_KFAC, PROTECTED_BROAD, S_HEAD_TOP3, LAYER_LOW3, UNION6,
          NARROW (unprotected), NOPEN_TOP3 (+ NOOV_RENORM & TOP3_NOSCOPE_POOL as labeled
          companion s101 rows).
      (c) Per-head solos (s101): S_HEAD_TOP3 (L24H7, L24H3, L15H1) and LAYER_LOW3
          (L24H5, L24H6, L15H0).
  - Scores locked blind 21:30 PT referee predictions P1-P4.
  - Also exports reusable `build_chat50_fp32_context` and `eval_chat50_fp32_cached` for
    subsequent runs (`A2`, `UNION6_BROAD`, etc.).

Exploratory diagnostic only (0 paper/ diffs; zero raw prompt/reply text stored).
"""

from __future__ import annotations

import argparse
import copy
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
import run_exploratory_gemma4_e2b_it_g1_find_cuda as g1_mod  # noqa: E402
import run_exploratory_gemma4_e2b_it_g2_step1_stack_cuda as g2s1_mod  # noqa: E402
import run_exploratory_gemma4_e2b_it_g2_step2_train_cuda as old_s2  # noqa: E402
import run_exploratory_gemma4_e2b_it_g2_step2_v0935_cuda as v0935  # noqa: E402
import run_exploratory_gemma4_e2b_it_shead_d0_curvature_cuda as sd0_mod  # noqa: E402
import run_exploratory_gemma4_e2b_it_testb_replay_fisher_cuda as tb_mod  # noqa: E402
import run_exploratory_gemma4_e2b_it_testd_d0_curvature_cuda as d0_mod  # noqa: E402
import run_exploratory_gemma4_e2b_repair_pilot_cuda as gp_mod  # noqa: E402

REV_E2B_IT = g1_mod.REV_E2B_IT
START_LAYER = 15
ALL_TOUCHED_LAYERS = (15, 24, 27, 29)
NOISE_HEADS = ((15, 1), (24, 7), (27, 7))
NOISE_NORMS = (1e-3, 1e-2, 1e-1)
N_DRAWS = 3
# Disjoint seed block: 20262665..20262691 (27 unique seeds; prior max used was 20262662)
SEED_NOISE_BASE = 20262665
PRIOR_USED_SEEDS = {
    20262641, 20262642, 20262645,
    20262651, 20262652, 20262653,
    20262655, 20262656, 20262657, 20262658,
    20262659, 20262660, 20262661, 20262662,
}

S_HEAD_TOP3 = ((24, 7), (24, 3), (15, 1))
LAYER_LOW3 = ((24, 5), (24, 6), (15, 0))
REQUIRED_PROTECTED_B = ("TESTC_KFAC", "PROTECTED_BROAD", "S_HEAD_TOP3", "LAYER_LOW3", "UNION6")
REQUIRED_UNPROTECTED_B = ("NARROW", "NOPEN_TOP3")
COMPANION_B = ("NOOV_RENORM", "TOP3_NOSCOPE_POOL")

EXPECTED_STEP2_SHA = "6612d13fb86b9ba948a580fc04bd5d638ff871f401a3bfab3b60aabf6a90c753"
EXPECTED_TESTC_SHA = "035559f2b4b9365f2c941984f0a90b9a97392723f1cf69355424c721b7cc8c44"
EXPECTED_PB_SHA = "89d3ff2b"  # prefix checked + exact recorded
EXPECTED_SHEAD_ARM_SHA = "42b6c733352c3986ab0ea44b8b07f2b5de7df1dd891db0e690e70e27ea464375"
EXPECTED_LAYER_LOW3_SHA = "4317a3d838c8bcb336fa19f9ed334c0b857b7beabd101e3ad9031ae7013f55e2"
EXPECTED_NOPEN_TOP3_SHA = "775f81c418c1338875c9c17337a1d9e997ff8086414551cd480ecaf58e052501"
EXPECTED_UNION6_SHA = "508da3cb830ff1c8c0313679a9c0eb1617096a302403ed30a7f963361ef396be"
EXPECTED_NOOV_RENORM_SHA = "bd1587309d52f46350b1d9c5a0adfaf5760d2844a0ce2f5a925038cddf538b18"
EXPECTED_TOP3_NOSCOPE_SHA = "7e1475ebc2e99e0fae12c6140a68f27ba0ef15d32e79304babbadb64f6a83bfb"


def default_v4_dir() -> Path:
    return SCRIPT_DIR.parent / "v4_reasoning_unlock"


def default_report_path() -> Path:
    return default_v4_dir() / "exploratory_gemma4_e2b_it_chat50_fp32_report.json"


def build_chat50_prompt_ids(gtok: Any) -> tuple[list[list[int]], str]:
    chat50_p = v0935.default_chat50_path()
    sha = old_s2.sha256_file(chat50_p)
    assert sha == v0935.EXPECTED_CHAT50_SHA, f"chat50 sha mismatch: {sha}"
    reqs = list(json.loads(chat50_p.read_text(encoding="utf-8"))["requests"])
    assert len(reqs) == 50
    ids = [
        gtok.encode(
            gtok.apply_chat_template(
                [{"role": "user", "content": r}],
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            ),
            add_special_tokens=False,
        )
        for r in reqs
    ]
    return ids, sha


def make_random_head_delta(head_dim: int, hidden_size: int, target_l2: float, seed: int) -> Any:
    """Deterministic isotropic Gaussian random direction in float64 scaled to exact L2 norm."""
    import torch

    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    g = torch.randn((head_dim, hidden_size), generator=gen, dtype=torch.float64)
    nrm = float(g.norm().item())
    assert nrm > 0.0
    dw = (g * (float(target_l2) / nrm)).to(torch.float32)
    return dw


def count_bf16_weight_changes(lm: Any, orig_snap: dict[str, Any], dq: dict[tuple[int, int], Any]) -> dict[str, Any]:
    """Count exact bf16 elements changed after applying dq onto lm vs orig_snap, plus realized bf16 L2."""
    import torch

    n_tot = 0
    n_chg = 0
    sq_bf16 = 0.0
    sq_f32 = 0.0
    with torch.no_grad():
        for (li, hi), dw in dq.items():
            sa = lm.layers[li].self_attn
            hd = int(sa.head_dim)
            r0, r1 = hi * hd, (hi + 1) * hd
            w_cur = sa.q_proj.weight[r0:r1].detach().cpu()
            w_orig = orig_snap["q"][li][r0:r1].detach().cpu()
            assert w_cur.shape == w_orig.shape == dw.shape
            n_tot += int(w_cur.numel())
            n_chg += int((w_cur != w_orig).sum().item())
            diff = w_cur.to(torch.float64) - w_orig.to(torch.float64)
            sq_bf16 += float((diff * diff).sum().item())
            dw64 = dw.detach().cpu().to(torch.float64)
            sq_f32 += float((dw64 * dw64).sum().item())
    return {
        "n_params": n_tot,
        "n_bf16_weights_changed": n_chg,
        "frac_bf16_weights_changed": round(n_chg / max(1, n_tot), 6),
        "fp32_l2": float(f"{math.sqrt(sq_f32):.8g}"),
        "realized_bf16_l2": float(f"{math.sqrt(sq_bf16):.8g}"),
    }


def extract_ranges_fp32(
    layers_f32: Any,
    norm_f32: Any,
    lm_ref: Any,
    blks: list[dict[str, Any]],
    ranges: list[tuple[int, int]],
    start_layer: int,
    dev: Any,
) -> Any:
    """Replay cached prefix blocks in true fp32 and extract slice [st : st + k_len] per sequence."""
    import torch

    parts = []
    off_seq = 0
    with torch.inference_mode():
        for blk in blks:
            hs = d0_mod.replay_full_seq_fp32_tail(layers_f32, norm_f32, lm_ref, blk, start_layer, dev)
            b_n = len(blk["lens"])
            for j in range(b_n):
                st, kl = ranges[off_seq + j]
                if kl > 0:
                    parts.append(hs[j, st : st + kl, :].detach().cpu().clone())
            off_seq += b_n
            del hs
    assert off_seq == len(ranges)
    return torch.cat(parts, dim=0)  # [N_tok, D] float32 on CPU


def extract_ranges_bf16_tail(
    lm: Any,
    blks: list[dict[str, Any]],
    ranges: list[tuple[int, int]],
    start_layer: int,
    dev: Any,
) -> Any:
    """Replay cached prefix blocks in bf16 eager tail (same L0..start_layer-1 cache as fp32)."""
    import torch

    parts = []
    off_seq = 0
    with torch.inference_mode():
        for blk in blks:
            hs = tb_mod.replay_full_seq_batch(lm, blk, start_layer, dev)
            b_n = len(blk["lens"])
            for j in range(b_n):
                st, kl = ranges[off_seq + j]
                if kl > 0:
                    parts.append(hs[j, st : st + kl, :].detach().cpu().clone())
            off_seq += b_n
            del hs
    assert off_seq == len(ranges)
    return torch.cat(parts, dim=0)  # [N_tok, D] bfloat16 on CPU


def fp32_kl_and_argmax_from_hidden(
    h0_f32: Any,
    ht_f32: Any,
    W_f32: Any,
    softcap: float,
    chunk: int = 32,
) -> dict[str, Any]:
    """Exact fp32 matmul + fp32 softcap + fp64 full-vocab & top-32 KL(p_0 || p_t) + argmax ids."""
    import torch
    import torch.nn.functional as F

    assert h0_f32.shape == ht_f32.shape
    n = int(h0_f32.shape[0])
    kl_full_sum = 0.0
    kl_top32_sum = 0.0
    arg0_list: list[int] = []
    argt_list: list[int] = []
    with torch.inference_mode():
        for st in range(0, n, chunk):
            x0 = h0_f32[st : st + chunk].to(W_f32.device, dtype=torch.float32)
            xt = ht_f32[st : st + chunk].to(W_f32.device, dtype=torch.float32)
            l0 = gp_mod.apply_softcap(F.linear(x0, W_f32), softcap).to(torch.float64)
            lt = gp_mod.apply_softcap(F.linear(xt, W_f32), softcap).to(torch.float64)
            lp0 = F.log_softmax(l0, dim=-1)
            lpt = F.log_softmax(lt, dim=-1)
            p0 = lp0.exp()
            kl_tok = (p0 * (lp0 - lpt)).sum(dim=-1).clamp_min(0.0)
            kl_full_sum += float(kl_tok.sum().item())
            # Top-32 KL over p0's top-32 tokens (renormalized as standard companion)
            tidx = torch.topk(l0, k=32, dim=-1).indices
            lp0_k = F.log_softmax(torch.gather(l0, -1, tidx), dim=-1)
            lpt_k = F.log_softmax(torch.gather(lt, -1, tidx), dim=-1)
            kl_k = (lp0_k.exp() * (lp0_k - lpt_k)).sum(dim=-1).clamp_min(0.0)
            kl_top32_sum += float(kl_k.sum().item())
            arg0_list.extend(l0.argmax(dim=-1).cpu().tolist())
            argt_list.extend(lt.argmax(dim=-1).cpu().tolist())
            del x0, xt, l0, lt, lp0, lpt, p0, kl_tok, tidx, lp0_k, lpt_k, kl_k
    return {
        "n_toks": n,
        "mean_kl_full_vocab": kl_full_sum / max(1, n),
        "mean_kl_top32": kl_top32_sum / max(1, n),
        "arg0": arg0_list,
        "argt": argt_list,
    }


def compute_exact_greedy_match_from_argmax(
    arg_ref: list[int],
    arg_cur: list[int],
    lengths: list[int],
    cap_toks: int = 48,
) -> dict[str, Any]:
    """By induction, deterministic greedy decoding matches a reference sequence of length k iff
    every teacher-forced argmax at t=0..k-1 equals the reference token (including EOS if k < cap)."""
    assert len(arg_ref) == len(arg_cur) == sum(lengths)
    n_seq = len(lengths)
    n_id = 0
    first_divs: list[int] = []
    tok_match = 0
    tok_tot = 0
    pos = 0
    for kl in lengths:
        k_use = min(kl, cap_toks)
        r_sl = arg_ref[pos : pos + k_use]
        c_sl = arg_cur[pos : pos + k_use]
        pos += kl
        eq = [int(a == b) for a, b in zip(r_sl, c_sl)]
        tok_match += sum(eq)
        tok_tot += k_use
        if all(eq):
            n_id += 1
            first_divs.append(cap_toks)
        else:
            first_divs.append(eq.index(0))
    return {
        "n_seq": n_seq,
        "n_identical": n_id,
        "frac_identical": round(n_id / max(1, n_seq), 5),
        "tok_match_rate": round(tok_match / max(1, tok_tot), 6),
        "mean_first_div": round(float(np.mean(first_divs)), 3),
    }


def generate_untouched_fp32_tail_chat50(
    lm: Any,
    layers_f32: Any,
    norm_f32: Any,
    W_f32: Any,
    softcap: float,
    prompt_ids_50: list[list[int]],
    start_layer: int,
    max_new: int,
    eos_ids: set[int],
    dev: Any,
    batch_size: int = 10,
) -> tuple[list[list[int]], list[list[int]], list[tuple[int, int]], list[int], str]:
    """Generate untouched greedy replies using L0..start_layer-1 (bf16 eager) + L_start..34 (fp32).

    Returns:
      - gen_tok_seqs: replies WITHOUT trailing EOS (matches eval_chat_cost_50 convention)
      - full_seqs: prompt + tokens_with_eos[:-1] (predicts every generated token including EOS)
      - full_ranges: (len(prompt) - 1, len(tokens_with_eos))
      - target_toks_flat: flattened tokens_with_eos
      - seqs_sha256: SHA-256 hash of generated token IDs (zero text stored!)
    """
    import torch
    import torch.nn.functional as F

    n = len(prompt_ids_50)
    gen_no_eos: list[list[int]] = [[] for _ in range(n)]
    gen_with_eos: list[list[int]] = [[] for _ in range(n)]

    with torch.inference_mode():
        for b0 in range(0, n, batch_size):
            b_idx = list(range(b0, min(n, b0 + batch_size)))
            cur = [list(prompt_ids_50[i]) for i in b_idx]
            done = [False] * len(b_idx)
            for _step in range(max_new):
                act = [j for j, d in enumerate(done) if not d]
                if not act:
                    break
                act_seqs = [cur[j] for j in act]
                blks = tb_mod.cache_full_seq_prefix(lm, act_seqs, start_layer, dev, batch_size=len(act_seqs))
                blk = blks[0]
                hs = d0_mod.replay_full_seq_fp32_tail(layers_f32, norm_f32, lm, blk, start_layer, dev)
                last_h = torch.stack([hs[k, len(act_seqs[k]) - 1, :] for k in range(len(act))], dim=0)
                logits = gp_mod.apply_softcap(F.linear(last_h, W_f32), softcap)
                nxt = logits.argmax(dim=-1).cpu().tolist()
                for k, j in enumerate(act):
                    tid = int(nxt[k])
                    gi = b_idx[j]
                    gen_with_eos[gi].append(tid)
                    if tid in eos_ids:
                        done[j] = True
                    else:
                        gen_no_eos[gi].append(tid)
                        cur[j].append(tid)
                del blks, blk, hs, last_h, logits

    full_seqs: list[list[int]] = []
    full_ranges: list[tuple[int, int]] = []
    target_flat: list[int] = []
    hsh = hashlib.sha256()
    for pids, r_we, r_ne in zip(prompt_ids_50, gen_with_eos, gen_no_eos):
        assert len(r_we) >= 1
        full_seqs.append(pids + r_we[:-1])
        full_ranges.append((len(pids) - 1, len(r_we)))
        target_flat.extend(r_we)
        hsh.update((",".join(str(x) for x in r_ne) + "\n").encode("utf-8"))
    return gen_no_eos, full_seqs, full_ranges, target_flat, hsh.hexdigest()


def build_chat50_fp32_context(
    model: Any,
    lm: Any,
    W_lm: Any,
    softcap: float,
    gtok: Any,
    prompt_ids_50: list[list[int]],
    ref_bf16_cache: dict[str, Any],
    touched_layers: tuple[int, ...],
    start_layer: int,
    dev: Any,
    batch_size: int = 10,
) -> dict[str, Any]:
    """Offload L_start..34 to fp32 on GPU, generate shared untouched fp32-tail ref once,
    cache L0..start_layer-1 prefixes for BOTH bf16-ref first-32 and fp32-ref full-48,
    then offload the bf16 prefix to CPU so only the ~6.5 GB fp32 tail remains on GPU."""
    import torch

    prev_tf32_mm = bool(torch.backends.cuda.matmul.allow_tf32)
    prev_tf32_cudnn = bool(torch.backends.cudnn.allow_tf32)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    gp_mod.set_gemma_attn_impl(model, "eager")
    # Cache exact bf16 first-32 ref tokens through L0..start_layer-1 first
    tf_seqs_bf16 = ref_bf16_cache["tf_seqs"]
    tf_ranges_bf16 = ref_bf16_cache["tf_ranges"]
    blks_bf16_ref = tb_mod.cache_full_seq_prefix(lm, tf_seqs_bf16, start_layer, dev, batch_size=batch_size)

    # Clone W_lm to fp32 (tied with embed_tokens — never mutate in place!)
    W_f32_cpu = W_lm.detach().float().cpu().clone()
    # Build fp32 tail while immediately moving bf16 layers[start_layer:] to CPU to keep VRAM ~10 GB
    n_layers = int(lm.config.num_hidden_layers)
    f32_list = []
    for li in range(start_layer, n_layers):
        lf = copy.deepcopy(lm.layers[li]).to(dtype=torch.float32, device=dev)
        f32_list.append(lf)
        lm.layers[li].to("cpu")
    layers_f32 = torch.nn.ModuleList(f32_list)
    norm_f32 = copy.deepcopy(lm.norm).to(dtype=torch.float32, device=dev)
    lm.norm.to("cpu")
    gc.collect()
    torch.cuda.empty_cache()
    W_f32 = W_f32_cpu.to(dev)
    del W_f32_cpu

    # Generate untouched fp32-tail 48-token greedy replies once (shared L15 reference!)
    t_gen = time.time()
    eos_set = set(int(x) for x in g2s1_mod.EOS_IDS)
    gen_fp32_no_eos, full_seqs_fp32, full_ranges_fp32, target_flat_fp32, gen_fp32_sha = (
        generate_untouched_fp32_tail_chat50(
            lm, layers_f32, norm_f32, W_f32, float(softcap),
            prompt_ids_50, start_layer, g2s1_mod.CHAT_COST_MAX_NEW, eos_set, dev, batch_size=batch_size,
        )
    )
    gen_fp32_sec = round(time.time() - t_gen, 2)
    blks_fp32_full = tb_mod.cache_full_seq_prefix(lm, full_seqs_fp32, start_layer, dev, batch_size=batch_size)

    # First-32 positions inside full_ranges_fp32 (for fp32-ref KL companion)
    ranges_fp32_32 = [(st, min(g2s1_mod.CHAT_COST_KL_TOKS, len(r_ne))) for (st, _), r_ne in zip(full_ranges_fp32, gen_fp32_no_eos)]

    # Offload remaining bf16 prefix (embed_tokens + L0..start_layer-1) to CPU; keep rotary_emb on GPU
    model.to("cpu")
    gc.collect()
    torch.cuda.empty_cache()
    lm.rotary_emb.to(dev)
    vram_fp32_mb = round(torch.cuda.memory_allocated() / (1024.0 * 1024.0), 2)

    orig_q_f32 = {
        li: layers_f32[li - start_layer].self_attn.q_proj.weight.detach().cpu().clone()
        for li in touched_layers
    }

    # Untouched fp32-tail hidden states
    h0_bf16ref = extract_ranges_fp32(layers_f32, norm_f32, lm, blks_bf16_ref, tf_ranges_bf16, start_layer, dev)
    h0_fp32full = extract_ranges_fp32(layers_f32, norm_f32, lm, blks_fp32_full, full_ranges_fp32, start_layer, dev)

    # Self-zero and self-consistency verification
    z_chk = fp32_kl_and_argmax_from_hidden(h0_bf16ref, h0_bf16ref, W_f32, float(softcap))
    assert z_chk["mean_kl_full_vocab"] == 0.0, z_chk["mean_kl_full_vocab"]
    f_chk = fp32_kl_and_argmax_from_hidden(h0_fp32full, h0_fp32full, W_f32, float(softcap))
    assert f_chk["mean_kl_full_vocab"] == 0.0, f_chk["mean_kl_full_vocab"]
    full_lens = [kl for _, kl in full_ranges_fp32]
    sc_match = compute_exact_greedy_match_from_argmax(target_flat_fp32, f_chk["arg0"], full_lens, cap_toks=g2s1_mod.CHAT_COST_MAX_NEW)

    # Compare untouched fp32-tail replies vs untouched bf16 replies
    bf16_seqs = ref_bf16_cache["gen_tok_seqs"]
    n_same_unt = sum(1 for a, b in zip(bf16_seqs, gen_fp32_no_eos) if a == b)
    n_same_txt = sum(
        1 for a, b in zip(bf16_seqs, gen_fp32_no_eos)
        if gtok.decode(a, skip_special_tokens=True) == gtok.decode(b, skip_special_tokens=True)
    )

    # Precompute index mask for first-32 non-EOS reply positions inside h0_fp32full
    idx_fp32_32: list[int] = []
    off = 0
    for (_, kl_full), (_, kl_32) in zip(full_ranges_fp32, ranges_fp32_32):
        idx_fp32_32.extend(range(off, off + kl_32))
        off += kl_full
    idx_fp32_32_t = torch.tensor(idx_fp32_32, dtype=torch.long)

    return {
        "start_layer": start_layer,
        "softcap": float(softcap),
        "layers_f32": layers_f32,
        "norm_f32": norm_f32,
        "W_f32": W_f32,
        "orig_q_f32": orig_q_f32,
        "blks_bf16_ref": blks_bf16_ref,
        "tf_ranges_bf16": tf_ranges_bf16,
        "tf_lens_bf16": [kl for _, kl in tf_ranges_bf16],
        "h0_bf16ref": h0_bf16ref,
        "blks_fp32_full": blks_fp32_full,
        "full_ranges_fp32": full_ranges_fp32,
        "full_lens_fp32": full_lens,
        "target_flat_fp32": target_flat_fp32,
        "h0_fp32full": h0_fp32full,
        "h0_fp32full_arg0": f_chk["arg0"],
        "idx_fp32_32_t": idx_fp32_32_t,
        "prev_tf32": (prev_tf32_mm, prev_tf32_cudnn),
        "meta": {
            "start_layer": start_layer,
            "allow_tf32": False,
            "vram_fp32_tail_mb": vram_fp32_mb,
            "gen_untouched_fp32_sec": gen_fp32_sec,
            "gen_fp32_tok_seqs_sha256": gen_fp32_sha,
            "mean_reply_len_fp32": round(float(np.mean([len(x) for x in gen_fp32_no_eos])), 2),
            "n_kl_toks_bf16_ref32": int(h0_bf16ref.shape[0]),
            "n_kl_toks_fp32_ref32": int(len(idx_fp32_32)),
            "n_toks_fp32_full48_with_eos": int(h0_fp32full.shape[0]),
            "untouched_fp32_vs_bf16_same_tok_seq_of_50": int(n_same_unt),
            "untouched_fp32_vs_bf16_same_text_of_50": int(n_same_txt),
            "untouched_fp32_tf_self_consistency_vs_gen": sc_match,
        },
    }


def eval_chat50_fp32_cached(
    ctx: dict[str, Any],
    lm_ref: Any,
    dq: dict[tuple[int, int], Any],
    dev: Any,
    scale: float = 1.0,
) -> dict[str, Any]:
    """Apply dq onto fp32 tail, verify untargeted rows exact, evaluate KL & exact identical-match, restore."""
    sl = ctx["start_layer"]
    layers_f32 = ctx["layers_f32"]
    norm_f32 = ctx["norm_f32"]
    W_f32 = ctx["W_f32"]
    orig_q_f32 = ctx["orig_q_f32"]
    sc_val = ctx["softcap"]

    active_hds = tuple(dq.keys()) if scale != 0.0 else ()
    sd0_mod.apply_scaled_delta_fp32_tail(layers_f32, orig_q_f32, sl, dq, scale, dev)
    assert sd0_mod.verify_fp32_untargeted_exact(layers_f32, orig_q_f32, sl, active_hds) is True

    ht_b = extract_ranges_fp32(layers_f32, norm_f32, lm_ref, ctx["blks_bf16_ref"], ctx["tf_ranges_bf16"], sl, dev)
    kb = fp32_kl_and_argmax_from_hidden(ctx["h0_bf16ref"], ht_b, W_f32, sc_val)
    mb = compute_exact_greedy_match_from_argmax(kb["arg0"], kb["argt"], ctx["tf_lens_bf16"], cap_toks=g2s1_mod.CHAT_COST_KL_TOKS)

    ht_f = extract_ranges_fp32(layers_f32, norm_f32, lm_ref, ctx["blks_fp32_full"], ctx["full_ranges_fp32"], sl, dev)
    kf = fp32_kl_and_argmax_from_hidden(ctx["h0_fp32full"], ht_f, W_f32, sc_val)
    mf48_h0 = compute_exact_greedy_match_from_argmax(kf["arg0"], kf["argt"], ctx["full_lens_fp32"], cap_toks=g2s1_mod.CHAT_COST_MAX_NEW)
    mf32_h0 = compute_exact_greedy_match_from_argmax(kf["arg0"], kf["argt"], ctx["full_lens_fp32"], cap_toks=g2s1_mod.CHAT_COST_KL_TOKS)
    mf48_gen = compute_exact_greedy_match_from_argmax(ctx["target_flat_fp32"], kf["argt"], ctx["full_lens_fp32"], cap_toks=g2s1_mod.CHAT_COST_MAX_NEW)

    idx32 = ctx["idx_fp32_32_t"]
    kf32 = fp32_kl_and_argmax_from_hidden(ctx["h0_fp32full"][idx32], ht_f[idx32], W_f32, sc_val)

    # Restore exact W_0
    sd0_mod.apply_scaled_delta_fp32_tail(layers_f32, orig_q_f32, sl, {}, 0.0, dev)
    del ht_b, ht_f

    return {
        "mean_kl_first32_full_vocab": float(f"{kb['mean_kl_full_vocab']:.8e}"),
        "mean_kl_first32_top32": float(f"{kb['mean_kl_top32']:.8e}"),
        "mean_kl_first32_fp32ref_full_vocab": float(f"{kf32['mean_kl_full_vocab']:.8e}"),
        "mean_kl_full48_fp32ref_full_vocab": float(f"{kf['mean_kl_full_vocab']:.8e}"),
        "frac_identical_tok_seq_48": mf48_h0["frac_identical"],
        "n_identical_tok_seq_48": mf48_h0["n_identical"],
        "mean_first_div_48": mf48_h0["mean_first_div"],
        "tok_match_rate_48": mf48_h0["tok_match_rate"],
        "frac_identical_tok_seq_32": mf32_h0["frac_identical"],
        "frac_identical_vs_fp32_gen_48": mf48_gen["frac_identical"],
        "tf_seq_match_on_bf16_ref32": mb["frac_identical"],
        "tf_tok_match_on_bf16_ref32": mb["tok_match_rate"],
    }


def release_chat50_fp32_context(ctx: dict[str, Any]) -> None:
    import torch

    pm, pc = ctx["prev_tf32"]
    torch.backends.cuda.matmul.allow_tf32 = pm
    torch.backends.cudnn.allow_tf32 = pc
    for k in list(ctx.keys()):
        ctx[k] = None
    ctx.clear()
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def score_referee_p1_p4(
    noise_summary: dict[str, Any],
    arms_b: dict[str, Any],
    solos_c: dict[str, Any],
) -> dict[str, Any]:
    """Score locked blind 21:30 PT CHAT50_FP32 referee predictions P1-P4."""
    # P1: smallest tested L2 on L15H1 with n_bf16_weights_changed > 0 (also report 1e-2 / 1e-1)
    l15_tbl = noise_summary["L15H1"]
    chosen_r = None
    for r in NOISE_NORMS:
        rk = f"{r:.0e}"
        if l15_tbl[rk]["n_bf16_weights_changed_mean"] > 0.0:
            chosen_r = rk
            break
    if chosen_r is None:
        p1_hit = False
        p1_det = {"chosen_l2": None, "reason": "no_bf16_weight_changed"}
    else:
        row = l15_tbl[chosen_r]
        bf_kl = float(row["bf16_kl_mean"])
        fp_kl = float(row["fp32_kl_mean"])
        ratio = (bf_kl / fp_kl) if fp_kl > 0.0 else float("inf")
        p1_hit = (bf_kl >= 1e-4) and (fp_kl <= bf_kl / 10.0)
        p1_det = {
            "chosen_l2": chosen_r,
            "n_bf16_weights_changed_mean": row["n_bf16_weights_changed_mean"],
            "bf16_kl_mean": bf_kl,
            "fp32_kl_mean": fp_kl,
            "bf16_over_fp32_ratio": float(f"{ratio:.6g}"),
            "per_l2_checks": {
                f"{r:.0e}": {
                    "n_chg_mean": l15_tbl[f"{r:.0e}"]["n_bf16_weights_changed_mean"],
                    "bf16_kl_mean": l15_tbl[f"{r:.0e}"]["bf16_kl_mean"],
                    "fp32_kl_mean": l15_tbl[f"{r:.0e}"]["fp32_kl_mean"],
                    "bf16_ge_1e4": l15_tbl[f"{r:.0e}"]["bf16_kl_mean"] >= 1e-4,
                    "fp32_le_tenth_bf16": l15_tbl[f"{r:.0e}"]["fp32_kl_mean"] <= l15_tbl[f"{r:.0e}"]["bf16_kl_mean"] / 10.0,
                }
                for r in NOISE_NORMS
            },
        }

    # P2: fp32 chat50 KL <= 2e-4 for S_HEAD_TOP3 s101 & UNION6 s101, and <= 6e-5 for TESTC_KFAC s101
    top3_fp = float(arms_b["S_HEAD_TOP3"]["fp32"]["mean_kl_first32_full_vocab"])
    uni6_fp = float(arms_b["UNION6"]["fp32"]["mean_kl_first32_full_vocab"])
    tc_fp = float(arms_b["TESTC_KFAC"]["fp32"]["mean_kl_first32_full_vocab"])
    p2_hit = (top3_fp <= 2e-4) and (uni6_fp <= 2e-4) and (tc_fp <= 6e-5)
    p2_det = {
        "S_HEAD_TOP3_fp32_kl": top3_fp, "S_HEAD_TOP3_le_2e4": top3_fp <= 2e-4,
        "UNION6_fp32_kl": uni6_fp, "UNION6_le_2e4": uni6_fp <= 2e-4,
        "TESTC_KFAC_fp32_kl": tc_fp, "TESTC_KFAC_le_6e5": tc_fp <= 6e-5,
        "companion_fp32ref_match": (
            float(arms_b["S_HEAD_TOP3"]["fp32"]["mean_kl_first32_fp32ref_full_vocab"]) <= 2e-4
            and float(arms_b["UNION6"]["fp32"]["mean_kl_first32_fp32ref_full_vocab"]) <= 2e-4
            and float(arms_b["TESTC_KFAC"]["fp32"]["mean_kl_first32_fp32ref_full_vocab"]) <= 6e-5
        ),
    }

    # P3: NARROW and NOPEN_TOP3 >= 5x every protected arm in (b)
    prot_kls = {k: float(arms_b[k]["fp32"]["mean_kl_first32_full_vocab"]) for k in REQUIRED_PROTECTED_B}
    unprot_kls = {k: float(arms_b[k]["fp32"]["mean_kl_first32_full_vocab"]) for k in REQUIRED_UNPROTECTED_B}
    max_prot_k = max(prot_kls, key=lambda k: prot_kls[k])
    min_unprot_k = min(unprot_kls, key=lambda k: unprot_kls[k])
    min_ratio = unprot_kls[min_unprot_k] / max(1e-30, prot_kls[max_prot_k])
    p3_hit = min_ratio >= 5.0
    p3_det = {
        "max_protected_arm": max_prot_k, "max_protected_fp32_kl": prot_kls[max_prot_k],
        "min_unprotected_arm": min_unprot_k, "min_unprotected_fp32_kl": unprot_kls[min_unprot_k],
        "min_unprot_over_prot_ratio": round(min_ratio, 4),
        "pairwise_ratios": {
            uk: {pk: round(unprot_kls[uk] / max(1e-30, prot_kls[pk]), 4) for pk in REQUIRED_PROTECTED_B}
            for uk in REQUIRED_UNPROTECTED_B
        },
    }

    # P4: fp32 TOP3 L24 solos (L24H7 vs L24H3) no longer agree within 10%
    k_h7 = float(solos_c["S_HEAD_TOP3:L24H7"]["fp32"]["mean_kl_first32_full_vocab"])
    k_h3 = float(solos_c["S_HEAD_TOP3:L24H3"]["fp32"]["mean_kl_first32_full_vocab"])
    rel_max = abs(k_h7 - k_h3) / max(1e-30, max(k_h7, k_h3))
    rel_min = abs(k_h7 - k_h3) / max(1e-30, min(k_h7, k_h3))
    k_h5 = float(solos_c["LAYER_LOW3:L24H5"]["fp32"]["mean_kl_first32_full_vocab"])
    k_h6 = float(solos_c["LAYER_LOW3:L24H6"]["fp32"]["mean_kl_first32_full_vocab"])
    ll_rel_max = abs(k_h5 - k_h6) / max(1e-30, max(k_h5, k_h6))
    p4_hit = rel_max > 0.10
    p4_det = {
        "TOP3_L24H7_fp32_kl": k_h7, "TOP3_L24H3_fp32_kl": k_h3,
        "rel_diff_vs_max": round(rel_max, 5), "rel_diff_vs_min": round(rel_min, 5),
        "ratio_max_over_min": round(max(k_h7, k_h3) / max(1e-30, min(k_h7, k_h3)), 4),
        "companion_LAYER_LOW3_L24H5_vs_L24H6_rel_diff_vs_max": round(ll_rel_max, 5),
        "companion_bf16_TOP3_L24_rel_diff_vs_max": round(
            abs(float(solos_c["S_HEAD_TOP3:L24H7"]["bf16"]["mean_kl_first32_full_vocab"])
                - float(solos_c["S_HEAD_TOP3:L24H3"]["bf16"]["mean_kl_first32_full_vocab"]))
            / max(1e-30, max(float(solos_c["S_HEAD_TOP3:L24H7"]["bf16"]["mean_kl_first32_full_vocab"]),
                             float(solos_c["S_HEAD_TOP3:L24H3"]["bf16"]["mean_kl_first32_full_vocab"]))),
            5,
        ),
    }

    checks = {
        "P1_bf16_floor_ge_1e4_and_fp32_10x_smaller": {"match": bool(p1_hit), **p1_det},
        "P2_fp32_protected_kl_caps": {"match": bool(p2_hit), **p2_det},
        "P3_fp32_unprot_ge_5x_prot": {"match": bool(p3_hit), **p3_det},
        "P4_fp32_top3_l24_solos_diverge_gt_10pct": {"match": bool(p4_hit), **p4_det},
    }
    n_hit = sum(1 for v in checks.values() if v["match"])
    return {
        "status": "BLIND_BEFORE_PREREG_AND_RUN",
        "authority": "AUTHOR'S NOTE 2026-12-07 21:30 PT (CHAT50_FP32, locked at 2ce067b)",
        "n_matched": int(n_hit),
        "n_total": 4,
        "overall_match": bool(n_hit == 4),
        "checks": checks,
    }


def load_expected_bf16_refs(v4: Path) -> tuple[str, dict[str, float], str]:
    """Load untouched chat50 replies SHA and legacy bf16 s101 chat50 KL from locked committed reports."""
    s2_rep = json.loads((v4 / "exploratory_gemma4_e2b_it_g2_step2_v0935_report.json").read_text(encoding="utf-8"))
    tc_rep = json.loads((v4 / "exploratory_gemma4_e2b_it_testc_kfac_report.json").read_text(encoding="utf-8"))
    pb_rep = json.loads((v4 / "exploratory_gemma4_e2b_it_protected_broad_report.json").read_text(encoding="utf-8"))
    sh_rep = json.loads((v4 / "exploratory_gemma4_e2b_it_shead_arm_report.json").read_text(encoding="utf-8"))
    ll_rep = json.loads((v4 / "exploratory_gemma4_e2b_it_layer_low3_report.json").read_text(encoding="utf-8"))
    np_rep = json.loads((v4 / "exploratory_gemma4_e2b_it_nopen_top3_s101_report.json").read_text(encoding="utf-8"))
    u6_rep = json.loads((v4 / "exploratory_gemma4_e2b_it_union6_report.json").read_text(encoding="utf-8"))
    nr_rep = json.loads((v4 / "exploratory_gemma4_e2b_it_noov_renorm_s101_report.json").read_text(encoding="utf-8"))
    ns_rep = json.loads((v4 / "exploratory_gemma4_e2b_it_top3_noscope_pool_s101_report.json").read_text(encoding="utf-8"))
    pb_sha = old_s2.sha256_file(v4 / "exploratory_gemma4_e2b_it_protected_broad_report.json")
    assert old_s2.sha256_file(v4 / "exploratory_gemma4_e2b_it_g2_step2_v0935_report.json") == EXPECTED_STEP2_SHA
    assert old_s2.sha256_file(v4 / "exploratory_gemma4_e2b_it_testc_kfac_report.json") == EXPECTED_TESTC_SHA
    assert pb_sha.startswith(EXPECTED_PB_SHA)
    assert old_s2.sha256_file(v4 / "exploratory_gemma4_e2b_it_shead_arm_report.json") == EXPECTED_SHEAD_ARM_SHA
    assert old_s2.sha256_file(v4 / "exploratory_gemma4_e2b_it_layer_low3_report.json") == EXPECTED_LAYER_LOW3_SHA
    assert old_s2.sha256_file(v4 / "exploratory_gemma4_e2b_it_nopen_top3_s101_report.json") == EXPECTED_NOPEN_TOP3_SHA
    assert old_s2.sha256_file(v4 / "exploratory_gemma4_e2b_it_union6_report.json") == EXPECTED_UNION6_SHA
    assert old_s2.sha256_file(v4 / "exploratory_gemma4_e2b_it_noov_renorm_s101_report.json") == EXPECTED_NOOV_RENORM_SHA
    assert old_s2.sha256_file(v4 / "exploratory_gemma4_e2b_it_top3_noscope_pool_s101_report.json") == EXPECTED_TOP3_NOSCOPE_SHA
    chat_rec = json.loads((v0935.default_out_dir() / "eval_chat_alone.json").read_text(encoding="utf-8"))
    unt_sha = str(chat_rec["chat_cost_50"]["replies_sha256"])
    exp_kls = {
        "TESTC_KFAC": float(tc_rep["group_summaries"]["TESTC_KFAC"]["chat_cost_50_mean"]["mean_kl_first32_full_vocab_seeds"][0]),
        "PROTECTED_BROAD": float(pb_rep["group_summaries"]["PROTECTED_BROAD"]["chat_cost_50_mean"]["mean_kl_first32_full_vocab_seeds"][0]),
        "S_HEAD_TOP3": float(sh_rep["group_summaries_step500"]["S_HEAD_TOP3"]["chat_cost_50_mean"]["mean_kl_first32_full_vocab_seeds"][0]),
        "LAYER_LOW3": float(ll_rep["step_500_group_summary"]["chat_cost_50_mean"]["mean_kl_first32_full_vocab_seeds"][0]),
        "UNION6": float(u6_rep["step_500_group_summary"]["chat_cost_50_mean"]["mean_kl_first32_full_vocab_seeds"][0]),
        "NARROW": float(s2_rep["group_summaries"]["NARROW"]["chat_cost_50_mean"]["mean_kl_first32_full_vocab_seeds"][0]),
        "NOPEN_TOP3": float(np_rep["step_500_group_summary"]["chat_cost_50_mean"]["mean_kl_first32_full_vocab_seeds"][0]),
        "NOOV_RENORM": float(nr_rep["step_500_group_summary"]["chat_cost_50_mean"]["mean_kl_first32_full_vocab_seeds"][0]),
        "TOP3_NOSCOPE_POOL": float(ns_rep["step_500_group_summary"]["chat_cost_50_mean"]["mean_kl_first32_full_vocab_seeds"][0]),
    }
    return unt_sha, exp_kls, pb_sha


def mode_self_test() -> None:
    import torch

    # 1. Disjoint seed check
    my_seeds = [SEED_NOISE_BASE + i for i in range(len(NOISE_HEADS) * len(NOISE_NORMS) * N_DRAWS)]
    assert len(set(my_seeds)) == 27
    assert not (set(my_seeds) & PRIOR_USED_SEEDS)

    # 2. Random head delta exact L2 norm & determinism
    d1 = make_random_head_delta(256, 1536, 1e-2, my_seeds[0])
    d2 = make_random_head_delta(256, 1536, 1e-2, my_seeds[0])
    d3 = make_random_head_delta(256, 1536, 1e-2, my_seeds[1])
    assert torch.equal(d1, d2) and not torch.equal(d1, d3)
    assert abs(float(d1.double().norm().item()) - 1e-2) < 1e-7

    # 3. Greedy match induction helper & KL helper
    gm = compute_exact_greedy_match_from_argmax([1, 2, 3, 4, 5], [1, 2, 3, 4, 9], [3, 2], cap_toks=48)
    assert gm["n_identical"] == 1 and gm["frac_identical"] == 0.5 and gm["mean_first_div"] == 24.5
    W = torch.randn((64, 8), dtype=torch.float32)
    h0 = torch.randn((5, 8), dtype=torch.float32)
    kz = fp32_kl_and_argmax_from_hidden(h0, h0, W, 30.0)
    assert kz["mean_kl_full_vocab"] == 0.0 and kz["arg0"] == kz["argt"]
    kp = fp32_kl_and_argmax_from_hidden(h0, h0 + 0.1, W, 30.0)
    assert kp["mean_kl_full_vocab"] > 0.0

    # 4. P1-P4 scorer sanity
    ns = {"L15H1": {
        "1e-03": {"n_bf16_weights_changed_mean": 0.0, "bf16_kl_mean": 0.0, "fp32_kl_mean": 1e-10},
        "1e-02": {"n_bf16_weights_changed_mean": 12.0, "bf16_kl_mean": 2e-4, "fp32_kl_mean": 1e-8},
        "1e-01": {"n_bf16_weights_changed_mean": 500.0, "bf16_kl_mean": 3e-4, "fp32_kl_mean": 1e-6},
    }}
    ab = {
        "TESTC_KFAC": {"fp32": {"mean_kl_first32_full_vocab": 2e-5, "mean_kl_first32_fp32ref_full_vocab": 2e-5}},
        "PROTECTED_BROAD": {"fp32": {"mean_kl_first32_full_vocab": 2e-5, "mean_kl_first32_fp32ref_full_vocab": 2e-5}},
        "S_HEAD_TOP3": {"fp32": {"mean_kl_first32_full_vocab": 5e-5, "mean_kl_first32_fp32ref_full_vocab": 5e-5}},
        "LAYER_LOW3": {"fp32": {"mean_kl_first32_full_vocab": 4e-5, "mean_kl_first32_fp32ref_full_vocab": 4e-5}},
        "UNION6": {"fp32": {"mean_kl_first32_full_vocab": 6e-5, "mean_kl_first32_fp32ref_full_vocab": 6e-5}},
        "NARROW": {"fp32": {"mean_kl_first32_full_vocab": 1e-3}},
        "NOPEN_TOP3": {"fp32": {"mean_kl_first32_full_vocab": 5e-3}},
    }
    sc = {
        "S_HEAD_TOP3:L24H7": {"fp32": {"mean_kl_first32_full_vocab": 3e-5}, "bf16": {"mean_kl_first32_full_vocab": 2.45e-4}},
        "S_HEAD_TOP3:L24H3": {"fp32": {"mean_kl_first32_full_vocab": 1.5e-5}, "bf16": {"mean_kl_first32_full_vocab": 2.42e-4}},
        "LAYER_LOW3:L24H5": {"fp32": {"mean_kl_first32_full_vocab": 1e-5}, "bf16": {"mean_kl_first32_full_vocab": 2.49e-4}},
        "LAYER_LOW3:L24H6": {"fp32": {"mean_kl_first32_full_vocab": 2e-5}, "bf16": {"mean_kl_first32_full_vocab": 2.57e-4}},
    }
    res = score_referee_p1_p4(ns, ab, sc)
    assert res["n_matched"] == 4 and res["overall_match"] is True

    # 5. Upstream report SHAs, JSON parity keys, count_bf16_weight_changes schema & all 9 checkpoint files
    v4 = default_v4_dir()
    assert old_s2.sha256_file(v0935.default_chat50_path()) == v0935.EXPECTED_CHAT50_SHA
    unt_sha_chk, exp_kls_chk, _ = load_expected_bf16_refs(v4)
    assert len(unt_sha_chk) == 64 and len(exp_kls_chk) == 9 and all(v > 0.0 for v in exp_kls_chk.values())
    class _DummyProj:
        def __init__(self, w): self.weight = w
    class _DummySA:
        def __init__(self, w, hd): self.q_proj = _DummyProj(w); self.head_dim = hd
    class _DummyLayer:
        def __init__(self, w, hd): self.self_attn = _DummySA(w, hd)
    class _DummyLM:
        def __init__(self, d): self.layers = d
    w0 = torch.ones((4, 3), dtype=torch.bfloat16)
    w1 = w0.clone(); w1[2, 1] = torch.tensor(1.5, dtype=torch.bfloat16)
    wc = count_bf16_weight_changes(_DummyLM({15: _DummyLayer(w1, 2)}), {"q": {15: w0}}, {(15, 1): torch.full((2, 3), 0.1)})
    assert wc["n_params"] == 6 and wc["n_bf16_weights_changed"] == 1 and abs(wc["realized_bf16_l2"] - 0.5) < 1e-6
    ck = Path.home() / "systemone/saved_livesync_ckpts"
    for rel in (
        "gemma4_e2b_it_testc_kfac/delta_TESTC_KFAC_s101.pt",
        "gemma4_e2b_it_protected_broad/delta_PROTECTED_BROAD_s101.pt",
        "gemma4_e2b_it_shead_arm/delta_S_HEAD_TOP3_s101.pt",
        "gemma4_e2b_it_layer_low3/delta_LAYER_LOW3_s101.pt",
        "gemma4_e2b_it_union6/delta_UNION6_s101.pt",
        "gemma4_e2b_it_g2_step2_v0935/delta_NARROW_s101.pt",
        "gemma4_e2b_it_nopen_top3_s101/delta_NOPEN_TOP3_s101.pt",
        "gemma4_e2b_it_noov_renorm_s101/delta_NOOV_RENORM_s101.pt",
        "gemma4_e2b_it_top3_noscope_pool_s101/delta_TOP3_NOSCOPE_POOL_s101.pt",
    ):
        assert (ck / rel).is_file(), f"missing ckpt: {rel}"

    with tempfile.TemporaryDirectory() as td:
        tp = Path(td) / "r.json"
        old_s2.atomic_write_json(tp, {"ok": True, "res": res})
        assert json.loads(tp.read_text(encoding="utf-8"))["ok"] is True

    print("SELF_TEST_OK: all 5 unit checks passed (27 disjoint seeds, L2/determ, KL/argmax, P1-P4 scorer, 9 upstream SHAs & ckpts).")


def mode_run(args: argparse.Namespace) -> None:
    import torch
    from transformers import AutoTokenizer

    t0 = time.time()
    assert torch.cuda.is_available()
    v4 = default_v4_dir()
    ck = Path.home() / "systemone/saved_livesync_ckpts"
    rep_path = Path(args.report_path) if args.report_path else default_report_path()

    unt_replies_sha, expected_bf16_kl, pb_sha = load_expected_bf16_refs(v4)

    snap_it = Path.home() / ".cache/huggingface/hub/models--google--gemma-4-E2B-it/snapshots" / REV_E2B_IT
    gtok = AutoTokenizer.from_pretrained(str(snap_it), local_files_only=True)
    chat50_ids, chat50_sha = build_chat50_prompt_ids(gtok)

    # Load SINGLE GPU model
    print(f"[MODEL] Loading google/gemma-4-E2B-it@{REV_E2B_IT[:12]}...", flush=True)
    model, lm, _layers, _norm, lm_head, softcap = gc_mod.load_base_model(snap_it, "gemma4")
    for p in model.parameters():
        p.requires_grad_(False)
    model.eval()
    dev = lm_head.weight.device
    W_lm = lm_head.weight.detach()
    sc_val = float(softcap)
    assert abs(sc_val - 30.0) < 1e-6
    D = int(lm.config.hidden_size)
    head_dims = {li: int(lm.layers[li].self_attn.head_dim) for li in ALL_TOUCHED_LAYERS}
    orig_snap = old_s2.snapshot_q_weights_any_hd(lm, ALL_TOUCHED_LAYERS)

    # Build ordered job catalog: ZERO_CONTROL + (a) 27 noise + (b) 9 s101 arms + (c) 6 solos = 43
    delta_paths = {
        "TESTC_KFAC": ck / "gemma4_e2b_it_testc_kfac/delta_TESTC_KFAC_s101.pt",
        "PROTECTED_BROAD": ck / "gemma4_e2b_it_protected_broad/delta_PROTECTED_BROAD_s101.pt",
        "S_HEAD_TOP3": ck / "gemma4_e2b_it_shead_arm/delta_S_HEAD_TOP3_s101.pt",
        "LAYER_LOW3": ck / "gemma4_e2b_it_layer_low3/delta_LAYER_LOW3_s101.pt",
        "UNION6": ck / "gemma4_e2b_it_union6/delta_UNION6_s101.pt",
        "NARROW": ck / "gemma4_e2b_it_g2_step2_v0935/delta_NARROW_s101.pt",
        "NOPEN_TOP3": ck / "gemma4_e2b_it_nopen_top3_s101/delta_NOPEN_TOP3_s101.pt",
        "NOOV_RENORM": ck / "gemma4_e2b_it_noov_renorm_s101/delta_NOOV_RENORM_s101.pt",
        "TOP3_NOSCOPE_POOL": ck / "gemma4_e2b_it_top3_noscope_pool_s101/delta_TOP3_NOSCOPE_POOL_s101.pt",
    }
    loaded_dqs: dict[str, dict[tuple[int, int], Any]] = {}
    ckpt_shas: dict[str, str] = {}
    for name, dp in delta_paths.items():
        dq, _m, dsha = d0_mod.load_delta_dq(dp)
        loaded_dqs[name] = dq
        ckpt_shas[name] = dsha

    jobs: list[dict[str, Any]] = []
    jobs.append({"kind": "zero", "key": "ZERO_CONTROL", "dq": {}, "meta": {}})
    s_idx = 0
    for li, hi in NOISE_HEADS:
        hn = f"L{li}H{hi}"
        for r in NOISE_NORMS:
            rk = f"{r:.0e}"
            for dr in range(N_DRAWS):
                sd = SEED_NOISE_BASE + s_idx
                s_idx += 1
                dw = make_random_head_delta(head_dims[li], D, r, sd)
                jobs.append({
                    "kind": "noise",
                    "key": f"{hn}:{rk}:d{dr}",
                    "dq": {(li, hi): dw},
                    "meta": {"head": hn, "layer": li, "h": hi, "head_dim": head_dims[li], "target_l2": r, "l2_key": rk, "draw": dr, "seed": sd},
                })
    for name in REQUIRED_PROTECTED_B + REQUIRED_UNPROTECTED_B + COMPANION_B:
        jobs.append({
            "kind": "arm_b",
            "key": name,
            "dq": loaded_dqs[name],
            "meta": {"required": name not in COMPANION_B, "protected": name in REQUIRED_PROTECTED_B, "ckpt_sha256": ckpt_shas[name], "heads": [f"L{l}H{h}" for l, h in sorted(loaded_dqs[name])]},
        })
    for set_n, hds in (("S_HEAD_TOP3", S_HEAD_TOP3), ("LAYER_LOW3", LAYER_LOW3)):
        full_dq = loaded_dqs[set_n]
        for li, hi in hds:
            hn = f"L{li}H{hi}"
            jobs.append({
                "kind": "solo_c",
                "key": f"{set_n}:{hn}",
                "dq": {(li, hi): full_dq[(li, hi)]},
                "meta": {"set": set_n, "head": hn, "layer": li, "h": hi, "ckpt_sha256": ckpt_shas[set_n]},
            })
    assert len(jobs) == 1 + 27 + 9 + 6

    # ---------------- PHASE 1: Legacy bf16 eval_chat_cost_50 (sdpa) ----------------
    print(f"[PHASE 1] Running legacy bf16 eval_chat_cost_50 (sdpa) on {len(jobs)} entries...", flush=True)
    tp1 = time.time()
    gp_mod.set_gemma_attn_impl(model, "sdpa")
    cc0, ref_bf16_cache = g2s1_mod.eval_chat_cost_50(model, lm, W_lm, sc_val, gtok, chat50_ids, dev, None)
    assert cc0["replies_sha256"] == unt_replies_sha, "untouched bf16 chat50 replies SHA mismatch!"

    bf16_res: dict[str, dict[str, Any]] = {}
    wchg_res: dict[str, dict[str, Any]] = {}
    for ji, jb in enumerate(jobs, 1):
        dq = jb["dq"]
        key = jb["key"]
        d0_mod.apply_scaled_delta_bf16(lm, orig_snap, dq, 1.0 if dq else 0.0)
        iv = old_s2.verify_untargeted_rows_exact_any_hd(lm, orig_snap, list(dq.keys()))
        assert iv["untargeted_q_o_and_donor_k_exact_match"] is True
        wc = count_bf16_weight_changes(lm, orig_snap, dq)
        cc, _ = g2s1_mod.eval_chat_cost_50(model, lm, W_lm, sc_val, gtok, chat50_ids, dev, ref_bf16_cache)
        old_s2.restore_q_weights_any_hd(lm, orig_snap)
        wchg_res[key] = wc
        bf16_res[key] = {
            "mean_kl_first32_full_vocab": float(cc["mean_kl_first32_full_vocab"]),
            "mean_kl_first32_top32": float(cc["mean_kl_first32_top32"]),
            "frac_identical_tok_seq": float(cc["frac_identical_tok_seq"]),
            "frac_identical_text": float(cc["frac_identical_text"]),
            "n_identical_tok_seq": int(cc["n_identical_tok_seq"]),
            "replies_sha256": str(cc["replies_sha256"]),
        }
        if ji in (1, 10, 19, 28, 37, len(jobs)):
            print(f"  [bf16 {ji:2d}/{len(jobs)}] {key}: kl={cc['mean_kl_first32_full_vocab']:.6f} id_tok={cc['frac_identical_tok_seq']:.2f} n_chg={wc['n_bf16_weights_changed']}", flush=True)
    assert bf16_res["ZERO_CONTROL"]["mean_kl_first32_full_vocab"] == 0.0
    assert bf16_res["ZERO_CONTROL"]["frac_identical_tok_seq"] == 1.0

    bf16_parity: dict[str, dict[str, float]] = {}
    for name, exp_kl in expected_bf16_kl.items():
        obs = bf16_res[name]["mean_kl_first32_full_vocab"]
        diff = abs(obs - exp_kl)
        bf16_parity[name] = {"expected": exp_kl, "observed": obs, "abs_diff": float(f"{diff:.3e}")}
        assert diff <= 2e-6, f"bf16 parity fail on {name}: exp={exp_kl} obs={obs}"
    p1_sec = round(time.time() - tp1, 2)
    print(f"  [PHASE 1 OK] all 9 s101 legacy bf16 parities <= 2e-6 ({p1_sec:.1f}s)", flush=True)

    # ---------------- PHASE 1b: Companion bf16 L15-tail eager KL (eliminates sdpa-vs-eager confound) ----------------
    print("[PHASE 1b] Companion bf16 eager L15-tail KL on identical cache...", flush=True)
    tp1b = time.time()
    gp_mod.set_gemma_attn_impl(model, "eager")
    blks_b16_chk = tb_mod.cache_full_seq_prefix(lm, ref_bf16_cache["tf_seqs"], START_LAYER, dev, batch_size=10)
    h0_b16_tail = extract_ranges_bf16_tail(lm, blks_b16_chk, ref_bf16_cache["tf_ranges"], START_LAYER, dev)
    W_f32_tmp = W_lm.detach().float()
    bf16_tail_kl: dict[str, float] = {}
    for jb in jobs:
        dq = jb["dq"]
        d0_mod.apply_scaled_delta_bf16(lm, orig_snap, dq, 1.0 if dq else 0.0)
        ht = extract_ranges_bf16_tail(lm, blks_b16_chk, ref_bf16_cache["tf_ranges"], START_LAYER, dev)
        old_s2.restore_q_weights_any_hd(lm, orig_snap)
        ks = fp32_kl_and_argmax_from_hidden(h0_b16_tail.float(), ht.float(), W_f32_tmp, sc_val)
        bf16_tail_kl[jb["key"]] = float(f"{ks['mean_kl_full_vocab']:.8e}")
        del ht
    del blks_b16_chk, h0_b16_tail, W_f32_tmp
    gc.collect()
    torch.cuda.empty_cache()
    p1b_sec = round(time.time() - tp1b, 2)
    print(f"  [PHASE 1b OK] ({p1b_sec:.1f}s)", flush=True)

    # ---------------- PHASE 2: True IEEE fp32 L15-tail (allow_tf32=False) ----------------
    print(f"[PHASE 2] Building shared true fp32 tail L{START_LAYER}..L34 + norm + W_lm (allow_tf32=False)...", flush=True)
    tp2 = time.time()
    fp32_ctx = build_chat50_fp32_context(
        model, lm, W_lm, sc_val, gtok, chat50_ids, ref_bf16_cache,
        ALL_TOUCHED_LAYERS, START_LAYER, dev, batch_size=10,
    )
    del W_lm
    fp32_meta = dict(fp32_ctx["meta"])
    print(f"  [FP32 CTX OK] {fp32_meta}", flush=True)

    fp32_res: dict[str, dict[str, Any]] = {}
    for ji, jb in enumerate(jobs, 1):
        key = jb["key"]
        dq = jb["dq"]
        fr = eval_chat50_fp32_cached(fp32_ctx, lm, dq, dev, scale=1.0 if dq else 0.0)
        fp32_res[key] = fr
        if ji in (1, 10, 19, 28, 37, len(jobs)):
            print(f"  [fp32 {ji:2d}/{len(jobs)}] {key}: kl={fr['mean_kl_first32_full_vocab']:.3e} (fp32ref={fr['mean_kl_first32_fp32ref_full_vocab']:.3e}) id48={fr['frac_identical_tok_seq_48']:.2f}", flush=True)
    assert fp32_res["ZERO_CONTROL"]["mean_kl_first32_full_vocab"] == 0.0
    assert fp32_res["ZERO_CONTROL"]["frac_identical_tok_seq_48"] == 1.0
    p2_sec = round(time.time() - tp2, 2)

    # Unload everything & check residual VRAM < 128 MB
    release_chat50_fp32_context(fp32_ctx)
    del model, lm, orig_snap, loaded_dqs
    gc.collect()
    torch.cuda.empty_cache()
    resid_mb = round(torch.cuda.memory_allocated() / (1024.0 * 1024.0), 2)
    assert resid_mb < 128.0, f"residual VRAM too high: {resid_mb} MB"

    # Assemble structured report sections
    def _pack(key: str, meta: dict[str, Any]) -> dict[str, Any]:
        bk = bf16_res[key]["mean_kl_first32_full_vocab"]
        fk = fp32_res[key]["mean_kl_first32_full_vocab"]
        return {
            **meta,
            "weights": wchg_res[key],
            "bf16": bf16_res[key],
            "bf16_l15_tail_eager_kl": bf16_tail_kl[key],
            "fp32": fp32_res[key],
            "ratio_bf16_over_fp32_kl": (float(f"{bk / fk:.6g}") if fk > 0.0 else None),
        }

    noise_draws: list[dict[str, Any]] = []
    noise_summary: dict[str, dict[str, Any]] = {}
    for li, hi in NOISE_HEADS:
        hn = f"L{li}H{hi}"
        noise_summary[hn] = {}
        for r in NOISE_NORMS:
            rk = f"{r:.0e}"
            drows = []
            for dr in range(N_DRAWS):
                k = f"{hn}:{rk}:d{dr}"
                jb = next(x for x in jobs if x["key"] == k)
                rec = _pack(k, jb["meta"])
                noise_draws.append(rec)
                drows.append(rec)
            bf_m = float(np.mean([d["bf16"]["mean_kl_first32_full_vocab"] for d in drows]))
            bt_m = float(np.mean([d["bf16_l15_tail_eager_kl"] for d in drows]))
            fp_m = float(np.mean([d["fp32"]["mean_kl_first32_full_vocab"] for d in drows]))
            fp_r_m = float(np.mean([d["fp32"]["mean_kl_first32_fp32ref_full_vocab"] for d in drows]))
            nc_m = float(np.mean([d["weights"]["n_bf16_weights_changed"] for d in drows]))
            noise_summary[hn][rk] = {
                "seeds": [d["seed"] for d in drows],
                "n_bf16_weights_changed_per_draw": [d["weights"]["n_bf16_weights_changed"] for d in drows],
                "n_bf16_weights_changed_mean": round(nc_m, 2),
                "realized_bf16_l2_per_draw": [d["weights"]["realized_bf16_l2"] for d in drows],
                "bf16_kl_mean": float(f"{bf_m:.8e}"),
                "bf16_kl_per_draw": [d["bf16"]["mean_kl_first32_full_vocab"] for d in drows],
                "bf16_tail_eager_kl_mean": float(f"{bt_m:.8e}"),
                "bf16_ident_tok_mean": round(float(np.mean([d["bf16"]["frac_identical_tok_seq"] for d in drows])), 5),
                "fp32_kl_mean": float(f"{fp_m:.8e}"),
                "fp32_kl_per_draw": [d["fp32"]["mean_kl_first32_full_vocab"] for d in drows],
                "fp32_kl_fp32ref_mean": float(f"{fp_r_m:.8e}"),
                "fp32_ident_tok48_mean": round(float(np.mean([d["fp32"]["frac_identical_tok_seq_48"] for d in drows])), 5),
                "ratio_bf16_over_fp32_mean": (float(f"{bf_m / fp_m:.6g}") if fp_m > 0.0 else None),
            }

    arms_b = {
        jb["key"]: _pack(jb["key"], jb["meta"])
        for jb in jobs if jb["kind"] == "arm_b"
    }
    solos_c = {
        jb["key"]: _pack(jb["key"], jb["meta"])
        for jb in jobs if jb["kind"] == "solo_c"
    }

    # Additivity & layer-15 share summaries for (c) in BOTH bf16 and fp32
    solo_set_summary: dict[str, Any] = {}
    for set_n, hds in (("S_HEAD_TOP3", S_HEAD_TOP3), ("LAYER_LOW3", LAYER_LOW3)):
        j_bf = arms_b[set_n]["bf16"]["mean_kl_first32_full_vocab"]
        j_bt = arms_b[set_n]["bf16_l15_tail_eager_kl"]
        j_fp = arms_b[set_n]["fp32"]["mean_kl_first32_full_vocab"]
        j_fpr = arms_b[set_n]["fp32"]["mean_kl_first32_fp32ref_full_vocab"]
        per_h = {}
        s_bf = s_bt = s_fp = s_fpr = 0.0
        for li, hi in hds:
            hn = f"L{li}H{hi}"
            rr = solos_c[f"{set_n}:{hn}"]
            b_, bt_, f_, fr_ = (
                rr["bf16"]["mean_kl_first32_full_vocab"],
                rr["bf16_l15_tail_eager_kl"],
                rr["fp32"]["mean_kl_first32_full_vocab"],
                rr["fp32"]["mean_kl_first32_fp32ref_full_vocab"],
            )
            s_bf += b_; s_bt += bt_; s_fp += f_; s_fpr += fr_
            per_h[hn] = {
                "fp32_l2": rr["weights"]["fp32_l2"],
                "bf16_kl": b_, "bf16_share_of_joint": round(b_ / max(1e-30, j_bf), 5),
                "bf16_tail_kl": bt_, "bf16_tail_share": round(bt_ / max(1e-30, j_bt), 5),
                "fp32_kl": f_, "fp32_share_of_joint": round(f_ / max(1e-30, j_fp), 5),
                "fp32_ident48": rr["fp32"]["frac_identical_tok_seq_48"],
                "bf16_ident_tok": rr["bf16"]["frac_identical_tok_seq"],
                "fp32ref_kl": fr_, "fp32ref_share": round(fr_ / max(1e-30, j_fpr), 5),
            }
        solo_set_summary[set_n] = {
            "joint_bf16_kl": j_bf, "sum_solo_bf16_kl": float(f"{s_bf:.8e}"), "bf16_additivity_ratio": round(s_bf / max(1e-30, j_bf), 4),
            "joint_bf16_tail_kl": j_bt, "sum_solo_bf16_tail_kl": float(f"{s_bt:.8e}"), "bf16_tail_additivity_ratio": round(s_bt / max(1e-30, j_bt), 4),
            "joint_fp32_kl": j_fp, "sum_solo_fp32_kl": float(f"{s_fp:.8e}"), "fp32_additivity_ratio": round(s_fp / max(1e-30, j_fp), 4),
            "joint_fp32ref_kl": j_fpr, "sum_solo_fp32ref_kl": float(f"{s_fpr:.8e}"), "fp32ref_additivity_ratio": round(s_fpr / max(1e-30, j_fpr), 4),
            "per_head": per_h,
        }

    ref_score = score_referee_p1_p4(noise_summary, arms_b, solos_c)
    elapsed = round(time.time() - t0, 2)
    report = {
        "status": "OK",
        "experiment": "chat50_fp32",
        "authority_ref": "AUTHOR'S NOTE 2026-12-07 21:30 PT (CHAT50_FP32)",
        "model_chat": f"google/gemma-4-E2B-it@{REV_E2B_IT}",
        "open_book_disclaimer": "Exploratory diagnostic only (0 paper/ diffs; forward-only; zero raw prompt/reply text stored).",
        "zero_text_stored": True,
        "config": {
            "common_start_layer": START_LAYER,
            "allow_tf32_in_fp32": False,
            "chat50_requests_sha256": chat50_sha,
            "untouched_bf16_replies_sha256": unt_replies_sha,
            "noise_heads": [f"L{l}H{h}" for l, h in NOISE_HEADS],
            "noise_norms": list(NOISE_NORMS),
            "n_draws": N_DRAWS,
            "seed_noise_base": SEED_NOISE_BASE,
            "seed_noise_range": [SEED_NOISE_BASE, SEED_NOISE_BASE + 26],
            "n_total_evals": len(jobs),
        },
        "upstream_hashes": {
            "step2": EXPECTED_STEP2_SHA,
            "testc": EXPECTED_TESTC_SHA,
            "protected_broad": pb_sha,
            "shead_arm": EXPECTED_SHEAD_ARM_SHA,
            "layer_low3": EXPECTED_LAYER_LOW3_SHA,
            "nopen_top3": EXPECTED_NOPEN_TOP3_SHA,
            "union6": EXPECTED_UNION6_SHA,
            "noov_renorm": EXPECTED_NOOV_RENORM_SHA,
            "top3_noscope_pool": EXPECTED_TOP3_NOSCOPE_SHA,
        },
        "zero_control": _pack("ZERO_CONTROL", {}),
        "bf16_legacy_s101_parity_vs_committed": bf16_parity,
        "fp32_tail_reference_meta": fp32_meta,
        "referee_scorecard_p1_p4": ref_score,
        "part_a_noise_floor_summary": noise_summary,
        "part_a_noise_floor_draws": noise_draws,
        "part_b_s101_arms": arms_b,
        "part_c_s101_solo_set_summary": solo_set_summary,
        "part_c_s101_solos": solos_c,
        "phase_timings_sec": {"phase1_bf16_sdpa": p1_sec, "phase1b_bf16_tail_eager": p1b_sec, "phase2_fp32_tail": p2_sec, "total": elapsed},
        "post_unload_vram_mb": resid_mb,
        "script_sha256": old_s2.sha256_file(Path(__file__).resolve()),
    }
    rep_path.parent.mkdir(parents=True, exist_ok=True)
    old_s2.atomic_write_json(rep_path, report)
    rsha = old_s2.sha256_file(rep_path)
    print(f"[DONE CHAT50_FP32] {rep_path.name} ({rep_path.stat().st_size} B, SHA={rsha}) in {elapsed:.1f}s | ref={ref_score['n_matched']}/4 | post_vram={resid_mb} MB", flush=True)


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Side-by-side bf16 vs true fp32-tail chat50 KL & identical-match diagnostic.")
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
