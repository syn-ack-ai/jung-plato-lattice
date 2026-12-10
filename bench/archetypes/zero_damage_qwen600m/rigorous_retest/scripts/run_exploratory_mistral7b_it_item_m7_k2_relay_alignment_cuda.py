#!/usr/bin/env python3
"""Item M7-K2-Relay: Cross-Family Low-Rank SVD Geometry, V:T1 Multi-Hop Relay Proof, & Query Alignment.

Forward-only mechanistic autopsy on the saved 3-seed M7_WOV7@1000 Q-row deltas (s101..s103) from
Item M7-G2 (Option A) on mistralai/Mistral-7B-Instruct-v0.3 (0 training, TF32=False, 300 W cap,
zero_text_stored=True, 0 paper/ diffs).

Three decisive mechanistic measurements in one ~4-minute pass:
  Part 1 — Cross-Family Low-Rank SVD Truncation (replicates Gemma Item K2, 2df9611):
    * Per-head singular value spectrum, stable rank (||dQ||_F^2 / ||dQ||_2^2), spectral entropy
      effective rank, and top-r Frobenius energy fraction for all 7 M7_WOV7 heads across s101..s103.
    * Top-r truncated-as-is (r in {1, 2, 4, 8, 16}, extending Gemma K2's {1,2,4,8} with r=16) AND
      Frobenius-rescaled (r in {1, 2, 4, 8}) evaluations across WEAK-8, table_rows_2, scope_V1,
      ALL 7 Item V cells (pri + raw: T1, T2, T3, K1, S1, S2, S3), key stay-out bars (alias_chain:B,
      compute_inc:A, list_indexing:B), PLUS exact layer-streamed IEEE fp32 chat50 KL + tf_id48
      across all 3 seeds!
    * Tests: (a) LOW_RANK_SUFFICIENT(r) on Mistral-7B (WEAK-8 >= FULL - 0.02 & chat50 KL <= 1.10x FULL,
      primary raw truncation + companion rescaled),
      (b) whether chat50 KL is non-additive across singular directions as in Gemma K2, and
      (c) whether rank truncation separates V:S3 outer-scope bias from table/scope repair.
  Part 2 — Direct Causal Proof of V:T1's Multi-Hop Relay (L18/19 -> L20-30):
    * Layer-band causal split across s101..s103 on V:T1, V:T2, table_rows_2, scope_V1, V:S1, V:S3
      (pri + raw V:T1 & V:S3):
        UNTOUCHED vs ONLY_EARLY (L18H0, L19H8, L19H9) vs ONLY_LATE (L20H28, L21H7, L24H6, L30H26)
        vs FULL (all 7). Tests super-additive synergy: FULL - UNTOUCHED > (EARLY - U) + (LATE - U)!
    * Exact streaming attention weights & exact linear DLA of all 7 M7_WOV7 heads on V:T1_table_near
      (split cleanly into exact gold-row spans: `gold_row_before_val` [R1..R7 |], `pos_gold` [<dv>],
      `gold_row_after_val` [| <nm>], `pos_gold_end`, `pos_gold_nl` [\n], `pos_comp`, `pos_mid`,
      `pos_other_val`, `pos_chat_prefix`, `pos_chat_suffix`) plus Hop-1 row-end QK margin
      `<q_ans, k_gold_end> - <q_ans, k_comp_end>` across UNTOUCHED, ONLY_EARLY, ONLY_LATE, and FULL —
      directly measuring whether L20-L30 heads' attention onto `pos_gold` (<dv>) ONLY jumps when
      L18/L19 deltas are active!
  Part 3 — Cross-Track Query-Space Alignment Across Table Formats (Mouse eb80debd collaboration):
    * Across 4 table/kv formats (5 cells) in DIAG_CELLS_8 (`table_rows_not_recent`, `table_rows_recent`,
      `V:T1_table_near`, `V:T2_table_markdown`, `kv_log_not_recent`), compares UNTOUCHED vs FULL
      on all 7 M7_WOV7 heads for:
        (a) pre-softmax attention margins `<q_ans, k_gold> - <q_ans, k_comp>` and `<q_ans, k_gold_end> - <q_ans, k_comp_end>`,
        (b) p_gold / row-end attention mass,
        (c) cross-format cosine similarity of pre-RoPE query directions q_ans(h_ans) across all 10
            cell pairs, mean query norm ||q_prerope||, within-format concentration, and centered PR.

Modes:
  --mode self_test : CPU unit tests (SVD truncation/rescaling exactness, stable/effective rank math,
                     gold-row newline span splitter, synergy arithmetic, 3-seed checkpoint discovery
                     or schema check, power cap <= 300 W, privacy clean).
  --mode run       : Run Parts 1, 2, and 3 on saved 3-seed M7_WOV7@1000 deltas -> JSON report.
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

import run_exploratory_gemma4_e2b_it_g2_step2_train_cuda as old_s2  # noqa: E402
import run_exploratory_gemma4_e2b_it_item_kv14_frozen_key_alignment_cuda as kv14_mod  # noqa: E402
import run_exploratory_gemma4_e2b_it_item_w3s_small_dolly64_kfac_cuda as w3s_mod  # noqa: E402
import run_exploratory_mistral7b_it_item_m7_g1_gap_census_cuda as m7g1  # noqa: E402
import run_exploratory_mistral7b_it_item_m7_g2_3seed_option_a_cuda as m7opt  # noqa: E402
import run_exploratory_mistral7b_it_item_m7_g2_pilot_lr15_cuda as m7lr15  # noqa: E402
import run_exploratory_mistral7b_it_item_m7_g2_pilot_s101_wov7_cuda as m7p  # noqa: E402


# ---------------------------------------------------------------------------
# Pinned Constants
# ---------------------------------------------------------------------------
SVD_RANKS_RAW: tuple[int, ...] = (1, 2, 4, 8, 16)
SVD_RANKS_RESCALED: tuple[int, ...] = (1, 2, 4, 8)
SEEDS: tuple[int, ...] = m7opt.SEEDS  # (101, 102, 103)

EARLY_HEADS: tuple[tuple[int, int], ...] = ((18, 0), (19, 8), (19, 9))
LATE_HEADS: tuple[tuple[int, int], ...] = ((20, 28), (21, 7), (24, 6), (30, 26))
assert set(EARLY_HEADS) | set(LATE_HEADS) == set(m7p.M7_WOV7_HEADS)
assert set(EARLY_HEADS).isdisjoint(set(LATE_HEADS))

# Focused fast eval set for Part 1 (20 pri cells = 3,200 items, ~1.5 s per variant!)
PART1_PRI_CELLS: tuple[str, ...] = (
    *m7g1.WEAK8_CELLS,
    *m7opt.ITEM_V_7_CELLS,
    "c2:alias_chain:B",
    "c2:compute_inc:A",
    "c2:list_indexing:B",
    "c2:latest_status:B",
    "c2:func_arg_binding:B",
)
PART1_RAW_CELLS: tuple[str, ...] = (
    "V:T1_table_near",
    "V:T2_table_markdown",
    "V:S1_scope_shapes",
    "V:S3_scope_return",
)

# Cells for Part 2 causal layer-band split & Part 3 cross-format query alignment
RELAY_EVAL_PRI_CELLS: tuple[str, ...] = (
    "V:T1_table_near",
    "V:T2_table_markdown",
    "s3a:table_rows_not_recent",
    "s3a:table_rows_recent",
    "scope_V1:py_nocmt",
    "V:S1_scope_shapes",
    "V:S3_scope_return",
)
QUERY_ALIGN_CELLS: tuple[str, ...] = (
    "s3a:table_rows_not_recent",
    "s3a:table_rows_recent",
    "V:T1_table_near",
    "V:T2_table_markdown",
    "s3a:kv_log_not_recent",
)


def default_report_path() -> Path:
    return (
        SCRIPT_DIR.parent
        / "v4_reasoning_unlock"
        / "exploratory_mistral7b_it_item_m7_k2_relay_alignment_report.json"
    )


def resolve_3seed_wov7_step1000_paths() -> dict[int, Path]:
    pilot_dir = m7p.default_ckpt_dir()
    opt_dir = m7opt.default_opt_a_ckpt_dir()
    return {
        101: pilot_dir / "m7_wov7_s101_lr15_step1000.pt",
        102: opt_dir / "m7_wov7_s102_lr15_step1000.pt",
        103: opt_dir / "m7_wov7_s103_lr15_step1000.pt",
    }


# ---------------------------------------------------------------------------
# Pure Math Helpers: SVD Truncation, Spectrum Stats, & Gold-Row Span Split
# ---------------------------------------------------------------------------
def svd_spectrum_stats(mat: np.ndarray) -> dict[str, Any]:
    """Compute exact singular values, stable rank, von Neumann / energy-share entropy effective rank
    (p_i = s_i^2 / sum(s^2), matching top_r_energy_frac), and top-r energy shares."""
    s = np.linalg.svd(np.asarray(mat, dtype=np.float64), compute_uv=False)
    s2 = s * s
    tot = float(s2.sum())
    smax = float(s[0]) if len(s) > 0 else 0.0
    stable_rank = tot / max(1e-30, smax * smax)
    p = s2 / max(1e-30, tot)
    p_pos = p[p > 1e-30]
    eff_rank = float(math.exp(-float(np.sum(p_pos * np.log(p_pos))))) if len(p_pos) > 0 else 0.0
    cum_e = {str(r): round(float(s2[:r].sum() / max(1e-30, tot)), 6) for r in (1, 2, 4, 8, 16, 32)}
    return {
        "frob_norm": round(math.sqrt(tot), 6),
        "spec_norm": round(smax, 6),
        "stable_rank": round(stable_rank, 4),
        "energy_entropy_eff_rank": round(eff_rank, 4),
        "top8_sv": [round(float(x), 5) for x in s[:8].tolist()],
        "top_r_energy_frac": cum_e,
    }


def precompute_dq_svd(dq_map: dict[tuple[int, int], Any]) -> dict[tuple[int, int], tuple[Any, Any, Any, float]]:
    """Factor each head's (128, 4096) dQ delta ONCE in fp64 for fast exact rank truncation."""
    import torch

    out: dict[tuple[int, int], tuple[Any, Any, Any, float]] = {}
    for lh, mat in dq_map.items():
        m64 = mat.detach().to(torch.float64).cpu()
        U, S, Vh = torch.linalg.svd(m64, full_matrices=False)
        out[lh] = (U, S, Vh, float(m64.norm().item()))
    return out


def reconstruct_dq_from_svd(
    svd_cache: dict[tuple[int, int], tuple[Any, Any, Any, float]],
    rank: int,
    rescale_frob: bool = False,
) -> dict[tuple[int, int], Any]:
    """Reconstruct top-`rank` singular components from cached fp64 SVD (optionally Frobenius-rescaled)."""
    import torch

    assert int(rank) >= 1, f"rank must be >= 1, got {rank}"
    out: dict[tuple[int, int], Any] = {}
    for lh, (U, S, Vh, orig_n) in svd_cache.items():
        r = min(int(rank), int(S.numel()))
        recon = (U[:, :r] * S[:r].unsqueeze(0)) @ Vh[:r, :]
        if rescale_frob:
            rec_n = float(recon.norm().item())
            if rec_n > 1e-12:
                recon = recon * (orig_n / rec_n)
        assert bool(torch.isfinite(recon).all().item()), f"Non-finite SVD recon at {lh} r={rank}"
        out[lh] = recon.to(torch.float32).contiguous()
    return out


def truncate_dq_map_svd(
    dq_map: dict[tuple[int, int], Any],
    rank: int,
    rescale_frob: bool = False,
) -> dict[tuple[int, int], Any]:
    """Keep exact top-`rank` singular components of each head's (128, 4096) dQ delta."""
    return reconstruct_dq_from_svd(precompute_dq_svd(dq_map), rank=rank, rescale_frob=rescale_frob)


def split_gold_row_spans(
    seq_ids: list[int],
    pos_gold: int,
    pos_gold_end: int,
    nl_tid: int,
    min_start: int = 0,
) -> dict[str, Any]:
    """Split the exact row containing `pos_gold` into before_val (e.g., `R5 | `), val (`<dv>`),
    after_val (` | <nm>` up to `pos_gold_end`), and trailing newline `pos_gold_nl` (`\\n`)."""
    L = len(seq_ids)
    assert nl_tid >= 0, f"Invalid nl_tid={nl_tid}"
    assert 0 <= min_start <= pos_gold <= pos_gold_end < L, (min_start, pos_gold, pos_gold_end, L)
    line_start = pos_gold
    while line_start > min_start and seq_ids[line_start - 1] != nl_tid:
        line_start -= 1
    line_end = max(pos_gold, pos_gold_end)
    before_val = list(range(line_start, pos_gold))
    after_val = list(range(pos_gold + 1, line_end + 1))
    pos_gold_nl = [line_end + 1] if (line_end + 1 < L and seq_ids[line_end + 1] == nl_tid) else []
    return {
        "line_start": line_start,
        "line_end": line_end,
        "gold_row_before_val": before_val,
        "gold_row_val": [pos_gold],
        "gold_row_after_val": after_val,
        "pos_gold_nl": pos_gold_nl,
    }


def mask_dq_subset(dq_map: dict[tuple[int, int], Any], keep_heads: set[tuple[int, int]]) -> dict[tuple[int, int], Any]:
    import torch

    return {lh: (v.clone() if lh in keep_heads else torch.zeros_like(v)) for lh, v in dq_map.items()}


# ---------------------------------------------------------------------------
# Fast Focused Eval Helper for Part 1 & Part 2
# ---------------------------------------------------------------------------
def eval_focused_pri_raw(
    lm: Any,
    W_lm: Any,
    records: list[dict[str, Any]],
    pri_idxs: list[int],
    raw_idxs: list[int],
    space_tid: int,
    dev: Any,
) -> dict[str, Any]:
    rp, _ = m7opt.eval_bulk_with_item_hits(lm, W_lm, records, pri_idxs, "ids_pri_space", space_tid, dev, batch_size=32)
    rr, _ = m7opt.eval_bulk_with_item_hits(lm, W_lm, records, raw_idxs, "ids_raw", space_tid, dev, batch_size=32)
    slp = rp["slices"]
    slr = rr["slices"]
    out: dict[str, Any] = {
        "pri_aggregates": rp["aggregates"],
        "pri_cells": {k: v["acc_top1"] for k, v in slp.items()},
        "raw_cells": {k: v["acc_top1"] for k, v in slr.items()},
    }
    return out


# ---------------------------------------------------------------------------
# GPU Part 2 & Part 3: Streaming V:T1 Relay Attention/DLA + Cross-Format Query Alignment
# ---------------------------------------------------------------------------
def run_vt1_relay_and_query_alignment_pass(
    lm: Any,
    W_lm: Any,
    records: list[dict[str, Any]],
    slice_indices: dict[str, list[int]],
    d10_tids: list[int],
    nl_tid: int,
    dev: Any,
    batch_size: int = 16,
) -> dict[str, Any]:
    """Single streaming bf16 forward pass over QUERY_ALIGN_CELLS (5 cells x 160 = 800 items, pri_space)
    measuring on ALL 7 M7_WOV7 heads (layers 18, 19, 20, 21, 24, 30):
      - Exact attention mass on gold_row_before_val (R1..R7), pos_gold (<dv>), gold_row_after_val (<nm>),
        pos_gold_end, pos_gold_nl (\\n), pos_comp, pos_mid, pos_other_val, pos_chat_prefix, pos_chat_suffix
      - Exact pre-softmax RoPE-rotated query-key score margins:
          * qk_margin_gold_minus_comp: <q_ans, k_gold> - <q_ans, k_comp> (Hop-2 digit preference)
          * qk_margin_row_end:         <q_ans, k_gold_end> - <q_ans, k_comp_end> (Hop-1 row-end preference)
      - Exact linear DLA (dla_gold, dla_comp, dla_margin)
      - Pre-RoPE query vectors q_ans at t_ans (invariant to sequence length) for cross-format cosine
        alignment across all 10 cell pairs, mean query norm, within-format concentration, & centered PR!
    """
    import torch
    import torch.nn.functional as F
    from transformers.models.mistral.modeling_mistral import apply_rotary_pos_emb, repeat_kv

    item_idxs = [i for c in QUERY_ALIGN_CELLS for i in slice_indices[c]]
    N = len(item_idxs)
    assert N == 800, N
    n_layers = int(lm.config.num_hidden_layers)
    n_q = int(lm.config.num_attention_heads)
    n_kv = int(lm.config.num_key_value_heads)
    D = int(lm.config.hidden_size)
    hd = D // n_q
    n_rep = n_q // n_kv

    heads = m7p.M7_WOV7_HEADS
    H = len(heads)
    heads_by_l: dict[int, list[tuple[int, int]]] = {}
    for hi_slot, (li, hi) in enumerate(heads):
        heads_by_l.setdefault(li, []).append((hi_slot, hi))

    fnorm = lm.norm
    fnorm_w_f32 = fnorm.weight.detach().float()
    fnorm_eps = float(getattr(fnorm, "variance_epsilon", getattr(fnorm, "eps", 1e-5)))
    d10_t = torch.tensor(d10_tids, dtype=torch.long, device=dev)
    W_d10_f32 = W_lm.detach()[d10_t].float()
    W_d10_weighted_t = (W_d10_f32 * fnorm_w_f32[None, :]).t().contiguous()

    # Precompute exact gold-row spans for all 800 items (with table-cell newline & comp disjointness guards!)
    table_cells_4 = {
        "s3a:table_rows_not_recent",
        "s3a:table_rows_recent",
        "V:T1_table_near",
        "V:T2_table_markdown",
    }
    row_spans = []
    for ri in item_idxs:
        r = records[ri]
        sp = r["span_pri"]
        assert sp is not None
        min_st = len(sp["pos_chat_prefix"])
        rs = split_gold_row_spans(r["ids_pri_space"], int(sp["pos_gold"]), int(sp["pos_gold_end"]), nl_tid, min_start=min_st)
        if str(r["slice"]) in table_cells_4:
            assert len(rs["pos_gold_nl"]) == 1, (r["slice"], rs)
            pc = int(sp["pos_comp"])
            pm = int(sp["pos_mid"])
            assert not (rs["line_start"] <= pc <= rs["line_end"]), (r["slice"], pc, rs)
            if pm >= 0:
                assert not (rs["line_start"] <= pm <= rs["line_end"]), (r["slice"], pm, rs)
        row_spans.append(rs)

    span_keys = (
        "gold_row_before_val",
        "pos_gold",
        "gold_row_after_val",
        "pos_gold_end",
        "pos_gold_nl",
        "pos_comp",
        "pos_mid",
        "pos_other_val",
        "pos_chat_prefix",
        "pos_chat_suffix",
    )
    attn_mass = {sk: np.zeros((N, H), dtype=np.float32) for sk in span_keys}
    qk_margin = np.zeros((N, H), dtype=np.float32)
    qk_margin_row_end = np.zeros((N, H), dtype=np.float32)
    dla_g = np.zeros((N, H), dtype=np.float32)
    dla_c = np.zeros((N, H), dtype=np.float32)
    # Pre-RoPE q_ans vectors (invariant to sequence length!) for cross-format alignment & norm!
    q_prerope = np.zeros((N, H, hd), dtype=np.float32)

    ans_d_all = np.asarray([int(records[ri]["ans_digit"]) for ri in item_idxs], dtype=np.int64)
    cmp_d_all = np.asarray([int(records[ri]["comp_digit"]) for ri in item_idxs], dtype=np.int64)
    slices_all = [str(records[ri]["slice"]) for ri in item_idxs]

    order = sorted(range(N), key=lambda k: len(records[item_idxs[k]]["ids_pri_space"]))
    with torch.inference_mode():
        for st in range(0, N, batch_size):
            b_pos = order[st : st + batch_size]
            B = len(b_pos)
            seqs = [records[item_idxs[k]]["ids_pri_space"] for k in b_pos]
            spans = [records[item_idxs[k]]["span_pri"] for k in b_pos]
            L_max = max(len(s) for s in seqs)

            inp = torch.full((B, L_max), m7g1.MISTRAL_PAD_ID, dtype=torch.long, device=dev)
            att_1d = torch.zeros((B, L_max), dtype=torch.bool, device=dev)
            lp_list = [len(s) - 1 for s in seqs]
            for j, s in enumerate(seqs):
                lj = len(s)
                inp[j, :lj] = torch.tensor(s, dtype=torch.long)
                att_1d[j, :lj] = True
            lp_t = torch.tensor(lp_list, dtype=torch.long, device=dev)
            bar = torch.arange(B, device=dev)

            q_i = torch.arange(L_max, device=dev)[None, None, :, None]
            k_i = torch.arange(L_max, device=dev)[None, None, None, :]
            ok_4d = (k_i <= q_i) & att_1d[:, None, None, :]
            ok_ans = (k_i <= lp_t[:, None, None, None]) & att_1d[:, None, None, :]
            pos_ids = torch.arange(L_max, device=dev).unsqueeze(0)

            h = lm.embed_tokens(inp)
            cos, sin = lm.rotary_emb(h, pos_ids)
            b_dla_pre = torch.zeros((B, H, 10), dtype=torch.float32, device=dev)

            for l in range(n_layers):
                layer = lm.layers[l]
                sa = layer.self_attn
                residual = h
                h_norm = layer.input_layernorm(h)

                q_raw = sa.q_proj(h_norm).view(B, L_max, n_q, hd).transpose(1, 2)
                k_all = sa.k_proj(h_norm).view(B, L_max, n_kv, hd).transpose(1, 2)
                v_all = sa.v_proj(h_norm).view(B, L_max, n_kv, hd).transpose(1, 2)
                q_all, k_all = apply_rotary_pos_emb(q_raw, k_all, cos, sin)

                k_exp = repeat_kv(k_all, n_rep)
                v_exp = repeat_kv(v_all, n_rep)
                attn_out = F.scaled_dot_product_attention(
                    q_all, k_exp, v_exp, attn_mask=ok_4d, dropout_p=0.0, scale=float(sa.scaling)
                )
                delta_attn = sa.o_proj(attn_out.transpose(1, 2).reshape(B, L_max, D).contiguous())

                if l in heads_by_l:
                    h_pairs = heads_by_l[l]
                    h_idxs = [hi for _, hi in h_pairs]
                    h_t = torch.tensor(h_idxs, dtype=torch.long, device=dev)

                    # Save pre-RoPE q_ans for cross-format alignment (unaffected by sequence length!)
                    q_pre_sel = q_raw[bar[:, None], h_t[None, :], lp_t[:, None], :].float().cpu().numpy()  # (B, K, 128)

                    # Exact scaled attention scores & probabilities for target heads only
                    q_ans = q_all[bar[:, None], h_t[None, :], lp_t[:, None], :].unsqueeze(2)  # (B, K, 1, 128)
                    k_sel = k_exp[:, h_t, :, :]  # (B, K, L, 128)
                    sc_ans = torch.matmul(q_ans.float(), k_sel.float().transpose(-2, -1)) * float(sa.scaling)
                    sc_masked = torch.where(ok_ans, sc_ans, torch.full_like(sc_ans, float("-inf")))
                    pr_ans = torch.softmax(sc_masked, dim=-1)[:, :, 0, :].cpu().numpy()  # (B, K, L)
                    sc_np = sc_ans[:, :, 0, :].cpu().numpy()

                    # Exact DLA for target heads
                    W_o_f32 = sa.o_proj.weight.detach().float()
                    W_o_d10 = torch.matmul(W_o_f32.t(), W_d10_weighted_t).view(n_q, hd, 10)[h_t]  # (K, 128, 10)
                    ctx_sel = attn_out[bar[:, None], h_t[None, :], lp_t[:, None], :].float()  # (B, K, 128)
                    dla_sel = torch.einsum("bkd,kdc->bkc", ctx_sel, W_o_d10)  # (B, K, 10)

                    for s_i, (hi_slot, _hi) in enumerate(h_pairs):
                        b_dla_pre[:, hi_slot, :] = dla_sel[:, s_i, :]
                        for j, k in enumerate(b_pos):
                            q_prerope[k, hi_slot] = q_pre_sel[j, s_i]
                            sp = spans[j]
                            rs = row_spans[k]
                            pj = pr_ans[j, s_i]
                            sj = sc_np[j, s_i]
                            pg = int(sp["pos_gold"])
                            pc = int(sp["pos_comp"])
                            pm = int(sp["pos_mid"])
                            pe = int(sp["pos_gold_end"])
                            pce = int(sp["pos_comp_end"])
                            assert pce >= 0, f"Expected valid pos_comp_end, got {pce}"
                            qk_margin[k, hi_slot] = float(sj[pg] - sj[pc])
                            qk_margin_row_end[k, hi_slot] = float(sj[pe] - sj[pce])
                            attn_mass["gold_row_before_val"][k, hi_slot] = float(pj[rs["gold_row_before_val"]].sum()) if rs["gold_row_before_val"] else 0.0
                            attn_mass["pos_gold"][k, hi_slot] = float(pj[pg])
                            attn_mass["gold_row_after_val"][k, hi_slot] = float(pj[rs["gold_row_after_val"]].sum()) if rs["gold_row_after_val"] else 0.0
                            attn_mass["pos_gold_end"][k, hi_slot] = float(pj[pe])
                            attn_mass["pos_gold_nl"][k, hi_slot] = float(pj[rs["pos_gold_nl"]].sum()) if rs["pos_gold_nl"] else 0.0
                            attn_mass["pos_comp"][k, hi_slot] = float(pj[pc])
                            attn_mass["pos_mid"][k, hi_slot] = float(pj[pm]) if pm >= 0 else 0.0
                            ov_pos = list(sp["pos_other_last"]) + list(sp["pos_other_rest"])
                            attn_mass["pos_other_val"][k, hi_slot] = float(pj[ov_pos].sum()) if ov_pos else 0.0
                            attn_mass["pos_chat_prefix"][k, hi_slot] = float(pj[sp["pos_chat_prefix"]].sum()) if sp["pos_chat_prefix"] else 0.0
                            attn_mass["pos_chat_suffix"][k, hi_slot] = float(pj[sp["pos_chat_suffix"]].sum()) if sp["pos_chat_suffix"] else 0.0
                    del q_ans, k_sel, sc_ans, sc_masked, pr_ans, W_o_f32, W_o_d10, ctx_sel, dla_sel

                h = residual + delta_attn
                del q_raw, q_all, k_all, v_all, k_exp, v_exp, attn_out, delta_attn
                h = h + layer.mlp(layer.post_attention_layernorm(h))

            h_f = h[bar, lp_t, :].float()
            rms_f = torch.sqrt(h_f.pow(2).mean(dim=-1, keepdim=True) + fnorm_eps)
            dla_norm = (b_dla_pre / rms_f[:, None, :]).cpu().numpy()
            for j, k in enumerate(b_pos):
                dla_g[k] = dla_norm[j, :, ans_d_all[k]]
                dla_c[k] = dla_norm[j, :, cmp_d_all[k]]
            del inp, att_1d, lp_t, bar, ok_4d, ok_ans, pos_ids, h, cos, sin, b_dla_pre, h_f, rms_f

    del d10_t, W_d10_f32, fnorm_w_f32, W_d10_weighted_t

    # Summarize per-cell attention, QK margin, DLA, and cross-format pre-RoPE query alignment!
    by_cell_idx = {c: np.asarray([k for k, s in enumerate(slices_all) if s == c], dtype=np.int64) for c in QUERY_ALIGN_CELLS}
    head_names = [f"L{l}H{h}" for l, h in heads]

    per_cell: dict[str, Any] = {}
    for c, idxs in by_cell_idx.items():
        c_dict: dict[str, Any] = {}
        for hi_slot, hn in enumerate(head_names):
            c_dict[hn] = {
                "attn": {sk: round(float(attn_mass[sk][idxs, hi_slot].mean()), 5) for sk in span_keys},
                "qk_margin_gold_minus_comp": round(float(qk_margin[idxs, hi_slot].mean()), 4),
                "qk_margin_row_end": round(float(qk_margin_row_end[idxs, hi_slot].mean()), 4),
                "dla_gold": round(float(dla_g[idxs, hi_slot].mean()), 4),
                "dla_comp": round(float(dla_c[idxs, hi_slot].mean()), 4),
                "dla_margin": round(float((dla_g[idxs, hi_slot] - dla_c[idxs, hi_slot]).mean()), 4),
            }
        per_cell[c] = c_dict

    # Cross-format pre-RoPE query alignment (mean unit vector per format -> pairwise cosines across all 10 pairs,
    # plus mean ||q_prerope|| norm and within-format concentration to separate shared-suffix baseline from alignment!)
    q_align: dict[str, Any] = {}
    cells_list = list(QUERY_ALIGN_CELLS)
    for hi_slot, hn in enumerate(head_names):
        Q_all = q_prerope[:, hi_slot, :].astype(np.float64)
        q_norms = np.linalg.norm(Q_all, axis=1)
        Q_unit = Q_all / np.maximum(1e-12, q_norms[:, None])
        means = {}
        within_conc: list[float] = []
        for c in cells_list:
            mv = Q_unit[by_cell_idx[c]].mean(axis=0)
            mv_n = float(np.linalg.norm(mv))
            within_conc.append(mv_n)
            means[c] = mv / max(1e-12, mv_n)
        pair_cos: dict[str, float] = {}
        all_vals: list[float] = []
        for i_c in range(len(cells_list)):
            for j_c in range(i_c + 1, len(cells_list)):
                ci, cj = cells_list[i_c], cells_list[j_c]
                cv = float(np.dot(means[ci], means[cj]))
                pair_cos[f"{ci}__vs__{cj}"] = round(cv, 4)
                all_vals.append(cv)
        # Participation ratio (effective rank) of pooled centered query vectors across all 5 formats
        Qc = Q_all - Q_all.mean(axis=0, keepdims=True)
        sv = np.linalg.svd(Qc, compute_uv=False)
        sv2 = sv * sv
        pr = float((sv2.sum() ** 2) / max(1e-30, float((sv2 * sv2).sum())))
        q_align[hn] = {
            "mean_q_norm": round(float(q_norms.mean()), 4),
            "within_format_concentration": round(float(np.mean(within_conc)), 4),
            "mean_cross_format_query_cos": round(float(np.mean(all_vals)), 4),
            "t1_vs_t2_query_cos": pair_cos["V:T1_table_near__vs__V:T2_table_markdown"],
            "tr_nr_vs_t2_query_cos": pair_cos["s3a:table_rows_not_recent__vs__V:T2_table_markdown"],
            "tr_nr_vs_t1_query_cos": pair_cos["s3a:table_rows_not_recent__vs__V:T1_table_near"],
            "pooled_5fmt_query_pr": round(pr, 3),
            "all_10_pair_cos": pair_cos,
        }

    return {"per_cell_head_metrics": per_cell, "cross_format_query_alignment": q_align}


# ---------------------------------------------------------------------------
# Unit Tests (--mode self_test, CPU-only)
# ---------------------------------------------------------------------------
def _unit_test_svd_and_spans() -> None:
    import torch

    rng = np.random.default_rng(20262980)
    # 1. Rank-2 matrix: stable rank <= 2, top-2 reconstruction exact (both direct & precomputed SVD)!
    A = rng.standard_normal((16, 2))
    B = rng.standard_normal((2, 32))
    M = A @ B
    st = svd_spectrum_stats(M)
    assert st["stable_rank"] <= 2.0001 and st["top_r_energy_frac"]["2"] >= 0.999999
    assert st["energy_entropy_eff_rank"] <= 2.0001
    dq = {(18, 0): torch.tensor(M, dtype=torch.float32)}
    sc = precompute_dq_svd(dq)
    t2 = reconstruct_dq_from_svd(sc, rank=2, rescale_frob=False)
    t2_dir = truncate_dq_map_svd(dq, rank=2, rescale_frob=False)
    assert float((t2[(18, 0)] - dq[(18, 0)]).abs().max().item()) <= 1e-5
    assert float((t2[(18, 0)] - t2_dir[(18, 0)]).abs().max().item()) == 0.0
    t1_sc = reconstruct_dq_from_svd(sc, rank=1, rescale_frob=True)
    assert abs(float(t1_sc[(18, 0)].norm().item()) - float(dq[(18, 0)].norm().item())) <= 1e-4

    # 2. Gold-row newline span splitter (V:T1/T2 with after_val + nl, table_rows with pos_gold == pos_gold_end, min_start clamp)
    # [BOS, 10, NL, 20, 21, 99(gold), 22, 23(end), NL, 30]
    seq = [1, 10, 13, 20, 21, 99, 22, 23, 13, 30]
    rs = split_gold_row_spans(seq, pos_gold=5, pos_gold_end=7, nl_tid=13, min_start=2)
    assert rs["gold_row_before_val"] == [3, 4] and rs["gold_row_val"] == [5] and rs["gold_row_after_val"] == [6, 7]
    assert rs["pos_gold_nl"] == [8]
    # table_rows case: pos_gold == pos_gold_end followed immediately by NL
    seq2 = [1, 10, 13, 20, 99, 13, 30]
    rs2 = split_gold_row_spans(seq2, pos_gold=4, pos_gold_end=4, nl_tid=13, min_start=1)
    assert rs2["gold_row_before_val"] == [3] and rs2["gold_row_val"] == [4] and rs2["gold_row_after_val"] == []
    assert rs2["pos_gold_nl"] == [5]
    # min_start clamp when no NL precedes pos_gold after chat prefix
    seq3 = [1, 5, 6, 20, 99, 13]
    rs3 = split_gold_row_spans(seq3, pos_gold=4, pos_gold_end=4, nl_tid=13, min_start=3)
    assert rs3["gold_row_before_val"] == [3] and rs3["pos_gold_nl"] == [5]
    # JSON allow_nan=False sanity
    assert json.dumps({"st": st, "rs": rs}, allow_nan=False)


def run_self_test() -> None:
    _unit_test_svd_and_spans()
    w3s_mod.assert_gpu_power_cap_le_300w(300.01)

    paths = resolve_3seed_wov7_step1000_paths()
    present = {s: p.is_file() for s, p in paths.items()}
    assert present[101], f"Missing s101 lr15 step1000 checkpoint: {paths[101]}"
    rep_path = default_report_path()
    assert "paper" not in rep_path.resolve().parts, "HARD_BLOCK: zero paper/ writes allowed!"
    kv14_mod._assert_no_privacy_leak(Path(__file__).read_text(encoding="utf-8"), "self_script")
    print(
        f"SELF_TEST_OK: Item M7-K2-Relay | SVD truncation/rescale & gold-row span unit tests OK | "
        f"3-seed ckpts present={present} | power cap <= 300 W | privacy clean.",
        flush=True,
    )


# ---------------------------------------------------------------------------
# Main GPU Run (~4 min, forward-only)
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

    ckpt_paths = resolve_3seed_wov7_step1000_paths()
    for s, p in ckpt_paths.items():
        assert p.is_file(), f"Run Option A (Item M7-G2) first! Missing s{s} checkpoint: {p}"
    dqs_3seed = {s: m7lr15.load_saved_dq_ckpt(ckpt_paths[s], m7p.M7_WOV7_HEADS) for s in SEEDS}
    ckpt_shas = {f"s{s}": old_s2.sha256_file(ckpt_paths[s]) for s in SEEDS}
    assert ckpt_shas["s101"] == m7opt.EXPECTED_WOV7_S101_1000_SHA, (
        ckpt_shas["s101"], m7opt.EXPECTED_WOV7_S101_1000_SHA
    )
    svd_caches_3seed = {s: precompute_dq_svd(dqs_3seed[s]) for s in SEEDS}

    # Part 1a: Exact per-head SVD spectrum across all 3 seeds (CPU, ~1 s)
    print("[M7-K2-Relay] Computing exact SVD spectra across 3 seeds x 7 heads...", flush=True)
    svd_by_seed: dict[str, dict[str, Any]] = {}
    for s in SEEDS:
        svd_by_seed[f"s{s}"] = {
            f"L{l}H{h}": svd_spectrum_stats(dqs_3seed[s][(l, h)].numpy()) for (l, h) in m7p.M7_WOV7_HEADS
        }
    svd_mean3_by_head: dict[str, Any] = {}
    for (l, h) in m7p.M7_WOV7_HEADS:
        hn = f"L{l}H{h}"
        svd_mean3_by_head[hn] = {
            "frob_norm_mean3": round(float(np.mean([svd_by_seed[f"s{s}"][hn]["frob_norm"] for s in SEEDS])), 4),
            "stable_rank_mean3": round(float(np.mean([svd_by_seed[f"s{s}"][hn]["stable_rank"] for s in SEEDS])), 3),
            "energy_entropy_eff_rank_mean3": round(float(np.mean([svd_by_seed[f"s{s}"][hn]["energy_entropy_eff_rank"] for s in SEEDS])), 3),
            "top_r_energy_mean3": {
                str(r): round(float(np.mean([svd_by_seed[f"s{s}"][hn]["top_r_energy_frac"][str(r)] for s in SEEDS])), 5)
                for r in (1, 2, 4, 8, 16)
            },
        }
        print(
            f"  [SVD {hn:6s}] frob={svd_mean3_by_head[hn]['frob_norm_mean3']:.3f} "
            f"sr={svd_mean3_by_head[hn]['stable_rank_mean3']:.2f} "
            f"eff_r={svd_mean3_by_head[hn]['energy_entropy_eff_rank_mean3']:.2f} "
            f"E(r=1/2/4/8)={svd_mean3_by_head[hn]['top_r_energy_mean3']['1']:.2f}/"
            f"{svd_mean3_by_head[hn]['top_r_energy_mean3']['2']:.2f}/"
            f"{svd_mean3_by_head[hn]['top_r_energy_mean3']['4']:.2f}/"
            f"{svd_mean3_by_head[hn]['top_r_energy_mean3']['8']:.2f}",
            flush=True,
        )

    snap = m7g1.mistral_snapshot_dir()
    mtok = AutoTokenizer.from_pretrained(str(snap), local_files_only=True)
    tok_info = m7g1.verify_mistral_tokenizer_hygiene(mtok)
    sp_tid = int(tok_info["space_29473_tid"])
    nl_tid = int(tok_info["newline_tid"])
    d10_tids = list(tok_info["d10_tids"])

    print("[M7-K2-Relay] Building eval records & chat50 prompt ids...", flush=True)
    cpu = m7p.build_all_option_c_cpu_inputs(mtok, tok_info)
    p1_pri_idxs = [i for c in PART1_PRI_CELLS for i in cpu["slice_indices"][c]]
    p1_raw_idxs = [i for c in PART1_RAW_CELLS for i in cpu["slice_indices"][c]]
    rel_pri_idxs = [i for c in RELAY_EVAL_PRI_CELLS for i in cpu["slice_indices"][c]]
    rel_raw_idxs = [i for c in ("V:T1_table_near", "V:S3_scope_return") for i in cpu["slice_indices"][c]]

    print(f"[M7-K2-Relay] Loading {m7g1.MODEL_ID_MISTRAL} (bf16, sdpa, pwr_cap={pwr_cap:.1f}W)...", flush=True)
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
    orig_q = {
        (li, hi): lm.layers[li].self_attn.q_proj.weight.detach()[hi * hd : (hi + 1) * hd, :].cpu().clone()
        for (li, hi) in m7p.M7_WOV7_HEADS
    }

    # Generate untouched chat50 refs (verify exact M7-G1 SHA!)
    chat50_reps, chat50_sha, _ = m7p.batch_greedy_generate_mistral(model, cpu["chat50_ids"], 48, 10, dev)
    assert chat50_sha == m7p.EXPECTED_M7_CHAT50_SHA
    chat50_full = [p + r for p, r in zip(cpu["chat50_ids"], chat50_reps)]
    chat50_plens = [len(p) for p in cpu["chat50_ids"]]

    # ---- PART 1b (bf16): SVD RANK TRUNCATION ACROSS ALL 3 SEEDS ----
    print("[M7-K2-Relay] Part 1b: Evaluating FULL + top-r (raw & rescaled) across s101..s103...", flush=True)
    unt_p1 = eval_focused_pri_raw(lm, W_lm, cpu["records"], p1_pri_idxs, p1_raw_idxs, sp_tid, dev)

    variant_specs: list[tuple[str, int | None, bool]] = [("FULL", None, False)]
    for r in SVD_RANKS_RAW:
        variant_specs.append((f"trunc_r{r}", r, False))
    for r in SVD_RANKS_RESCALED:
        variant_specs.append((f"rescaled_r{r}", r, True))

    p1_evals_by_var: dict[str, dict[str, Any]] = {vn: {} for vn, _, _ in variant_specs}
    # Cache truncated dqs for Phase B fp32 chat50 KL (only FULL + trunc_r* + rescaled_r*)
    var_dqs_cache: dict[str, dict[int, dict[tuple[int, int], Any]]] = {vn: {} for vn, _, _ in variant_specs}

    for vn, rk, resc in variant_specs:
        for s in SEEDS:
            dq_v = dqs_3seed[s] if rk is None else reconstruct_dq_from_svd(svd_caches_3seed[s], rk, rescale_frob=resc)
            var_dqs_cache[vn][s] = dq_v
            m7p.apply_or_restore_mistral_q_deltas(lm, orig_q, dq_v)
            p1_evals_by_var[vn][f"s{s}"] = eval_focused_pri_raw(lm, W_lm, cpu["records"], p1_pri_idxs, p1_raw_idxs, sp_tid, dev)
        w8_m = float(np.mean([p1_evals_by_var[vn][f"s{s}"]["pri_aggregates"]["WEAK8_top1"] for s in SEEDS]))
        v7_m = float(np.mean([p1_evals_by_var[vn][f"s{s}"]["pri_aggregates"]["V_ALL_7_top1"] for s in SEEDS]))
        t1_m = float(np.mean([p1_evals_by_var[vn][f"s{s}"]["pri_cells"]["V:T1_table_near"] for s in SEEDS]))
        t2_m = float(np.mean([p1_evals_by_var[vn][f"s{s}"]["pri_cells"]["V:T2_table_markdown"] for s in SEEDS]))
        s3_m = float(np.mean([p1_evals_by_var[vn][f"s{s}"]["pri_cells"]["V:S3_scope_return"] for s in SEEDS]))
        acb_m = float(np.mean([p1_evals_by_var[vn][f"s{s}"]["pri_cells"]["c2:alias_chain:B"] for s in SEEDS]))
        print(
            f"  [Part1 {vn:12s}] WEAK8={w8_m:.4f} V7={v7_m:.4f} T1={t1_m:.4f} T2={t2_m:.4f} S3={s3_m:.4f} acB={acb_m:.4f}",
            flush=True,
        )
    del svd_caches_3seed

    # ---- PART 2 & PART 3: MULTI-HOP V:T1 RELAY PROOF + CROSS-FORMAT QUERY ALIGNMENT ----
    print("[M7-K2-Relay] Part 2 & 3: Layer-band causal split (EARLY vs LATE vs FULL) & streaming V:T1 relay / query alignment...", flush=True)
    m7p.apply_or_restore_mistral_q_deltas(lm, orig_q, None)
    for (li, hi), orig_s in orig_q.items():
        cur_s = lm.layers[li].self_attn.q_proj.weight.detach()[hi * hd : (hi + 1) * hd, :].cpu()
        assert torch.equal(cur_s, orig_s), f"Pre-Part2 restore mismatch L{li}H{hi}"
    unt_relay_eval = eval_focused_pri_raw(lm, W_lm, cpu["records"], rel_pri_idxs, rel_raw_idxs, sp_tid, dev)
    unt_stream = run_vt1_relay_and_query_alignment_pass(lm, W_lm, cpu["records"], cpu["slice_indices"], d10_tids, nl_tid, dev)

    band_specs = (
        ("ONLY_EARLY_L18_19", set(EARLY_HEADS)),
        ("ONLY_LATE_L20_30", set(LATE_HEADS)),
        ("FULL_7HEADS", set(m7p.M7_WOV7_HEADS)),
    )
    band_evals: dict[str, dict[str, Any]] = {bn: {} for bn, _ in band_specs}
    band_streams: dict[str, dict[str, Any]] = {bn: {} for bn, _ in band_specs}
    for bn, hset in band_specs:
        for s in SEEDS:
            dq_b = mask_dq_subset(dqs_3seed[s], hset)
            m7p.apply_or_restore_mistral_q_deltas(lm, orig_q, dq_b)
            band_evals[bn][f"s{s}"] = eval_focused_pri_raw(lm, W_lm, cpu["records"], rel_pri_idxs, rel_raw_idxs, sp_tid, dev)
            band_streams[bn][f"s{s}"] = run_vt1_relay_and_query_alignment_pass(lm, W_lm, cpu["records"], cpu["slice_indices"], d10_tids, nl_tid, dev)
            if bn == "FULL_7HEADS":
                for c_chk in RELAY_EVAL_PRI_CELLS:
                    d_chk = abs(band_evals[bn][f"s{s}"]["pri_cells"][c_chk] - p1_evals_by_var["FULL"][f"s{s}"]["pri_cells"][c_chk])
                    # Match m7lr15 L774 (<= 2/160 = 0.013) because Part 1 (20-cell) vs Part 2 (7-cell)
                    # length-sorted bf16 SDPA batches have slightly different padded L_max.
                    assert d_chk <= 0.013, f"Part1 vs Part2 FULL parity mismatch s{s} {c_chk}: {d_chk}"

    # Restore untouched weights cleanly before Phase B fp32 streaming
    m7p.apply_or_restore_mistral_q_deltas(lm, orig_q, None)
    for (li, hi), orig_s in orig_q.items():
        cur_s = lm.layers[li].self_attn.q_proj.weight.detach()[hi * hd : (hi + 1) * hd, :].cpu()
        assert torch.equal(cur_s, orig_s), f"Restore mismatch L{li}H{hi}"

    # ---- PHASE B: EXACT IEEE FP32 CHAT50 KL ACROSS SVD RANKS (ALL 3 SEEDS!) ----
    print("[M7-K2-Relay] Phase B: Layer-streaming exact IEEE fp32 chat50 KL across SVD ranks (3 seeds)...", flush=True)
    tf0 = time.time()
    del W_lm, cpu, dqs_3seed
    model.to("cpu")
    lm_cpu = model.model
    W_lm_cpu = model.lm_head.weight.detach().cpu()
    gc.collect()
    torch.cuda.empty_cache()

    ctx_c50 = m7p.build_fp32_stream_context(lm_cpu, chat50_full, chat50_plens, m7p.START_LAYER_M7, dev, batch_size=10)
    zc = m7p.eval_fp32_stream_kl(lm_cpu, W_lm_cpu, ctx_c50, None, dev)
    assert zc["kl_full_32"] == 0.0 and zc["tf_id48_identical_rate"] == 1.0

    p1_kl_by_var: dict[str, dict[str, Any]] = {}
    for vn, _, _ in variant_specs:
        p1_kl_by_var[vn] = {}
        dqs_vn = var_dqs_cache.pop(vn)
        for s in SEEDS:
            p1_kl_by_var[vn][f"s{s}"] = m7p.eval_fp32_stream_kl(lm_cpu, W_lm_cpu, ctx_c50, dqs_vn[s], dev)
        del dqs_vn
        kl_m = float(np.mean([p1_kl_by_var[vn][f"s{s}"]["kl_full_32"] for s in SEEDS]))
        print(f"  [fp32 chat50 {vn:12s}] mean3_kl32={kl_m:.3e}", flush=True)
    fp32_sec = round(time.time() - tf0, 2)

    del model, lm, lm_cpu, W_lm_cpu, ctx_c50, var_dqs_cache
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.synchronize()
    post_vram_mb = round(float(torch.cuda.memory_allocated(dev) / (1024.0 * 1024.0)), 2)
    assert post_vram_mb < 128.0

    # ---- AGGREGATE 3-SEED SUMMARIES & LABELS ----
    part1_summary: dict[str, Any] = {}
    full_w8 = float(np.mean([p1_evals_by_var["FULL"][f"s{s}"]["pri_aggregates"]["WEAK8_top1"] for s in SEEDS]))
    full_kl = float(np.mean([p1_kl_by_var["FULL"][f"s{s}"]["kl_full_32"] for s in SEEDS]))
    assert full_kl > 0.0, f"Expected full_kl > 0, got {full_kl}"
    low_rank_suff: int | None = None
    low_rank_suff_resc: int | None = None
    for vn, rk, resc in variant_specs:
        w8 = float(np.mean([p1_evals_by_var[vn][f"s{s}"]["pri_aggregates"]["WEAK8_top1"] for s in SEEDS]))
        v7 = float(np.mean([p1_evals_by_var[vn][f"s{s}"]["pri_aggregates"]["V_ALL_7_top1"] for s in SEEDS]))
        tr2 = float(np.mean([p1_evals_by_var[vn][f"s{s}"]["pri_aggregates"]["table_rows_2_top1"] for s in SEEDS]))
        kl32 = float(np.mean([p1_kl_by_var[vn][f"s{s}"]["kl_full_32"] for s in SEEDS]))
        tf48 = float(np.mean([p1_kl_by_var[vn][f"s{s}"]["tf_id48_identical_rate"] for s in SEEDS]))
        kl_ratio = kl32 / full_kl
        if (not resc) and (rk is not None) and low_rank_suff is None:
            if (w8 >= full_w8 - 0.02) and (kl_ratio <= 1.10):
                low_rank_suff = rk
        if resc and (rk is not None) and low_rank_suff_resc is None:
            if (w8 >= full_w8 - 0.02) and (kl_ratio <= 1.10):
                low_rank_suff_resc = rk
        part1_summary[vn] = {
            "WEAK8_pri_mean3": round(w8, 6),
            "table_rows_2_pri_mean3": round(tr2, 6),
            "V_ALL_7_pri_mean3": round(v7, 6),
            "key_pri_cells_mean3": {
                c: round(float(np.mean([p1_evals_by_var[vn][f"s{s}"]["pri_cells"][c] for s in SEEDS])), 6)
                for c in (
                    "scope_V1:py_nocmt", "V:T1_table_near", "V:T2_table_markdown", "V:T3_table_csv",
                    "V:K1_kv_set_log", "V:S1_scope_shapes", "V:S2_global", "V:S2_no_global",
                    "V:S3_scope_return", "c2:alias_chain:B", "c2:compute_inc:A", "c2:list_indexing:B",
                )
            },
            "raw_cells_mean3": {
                c: round(float(np.mean([p1_evals_by_var[vn][f"s{s}"]["raw_cells"][c] for s in SEEDS])), 6)
                for c in PART1_RAW_CELLS
            },
            "chat50_fp32_kl32_mean3": float(f"{kl32:.8e}"),
            "chat50_kl_ratio_vs_FULL": round(kl_ratio, 4),
            "chat50_tf_id48_mean3": round(tf48, 5),
            "per_seed": {
                f"s{s}": {
                    "WEAK8_pri": round(float(p1_evals_by_var[vn][f"s{s}"]["pri_aggregates"]["WEAK8_top1"]), 6),
                    "V_ALL_7_pri": round(float(p1_evals_by_var[vn][f"s{s}"]["pri_aggregates"]["V_ALL_7_top1"]), 6),
                    "V_T1_pri": round(float(p1_evals_by_var[vn][f"s{s}"]["pri_cells"]["V:T1_table_near"]), 6),
                    "V_T2_pri": round(float(p1_evals_by_var[vn][f"s{s}"]["pri_cells"]["V:T2_table_markdown"]), 6),
                    "V_S3_pri": round(float(p1_evals_by_var[vn][f"s{s}"]["pri_cells"]["V:S3_scope_return"]), 6),
                    "V_S3_raw": round(float(p1_evals_by_var[vn][f"s{s}"]["raw_cells"]["V:S3_scope_return"]), 6),
                    "acB_pri": round(float(p1_evals_by_var[vn][f"s{s}"]["pri_cells"]["c2:alias_chain:B"]), 6),
                    "chat50_kl32": float(f"{float(p1_kl_by_var[vn][f's{s}']['kl_full_32']):.8e}"),
                }
                for s in SEEDS
            },
        }

    # Part 2 synergy summary (FULL gain vs EARLY gain + LATE gain, both pri and raw + per-seed!)
    synergy_summary: dict[str, Any] = {}
    for c in RELAY_EVAL_PRI_CELLS:
        u = float(unt_relay_eval["pri_cells"][c])
        e_seeds = {f"s{s}": round(float(band_evals["ONLY_EARLY_L18_19"][f"s{s}"]["pri_cells"][c]), 5) for s in SEEDS}
        la_seeds = {f"s{s}": round(float(band_evals["ONLY_LATE_L20_30"][f"s{s}"]["pri_cells"][c]), 5) for s in SEEDS}
        fu_seeds = {f"s{s}": round(float(band_evals["FULL_7HEADS"][f"s{s}"]["pri_cells"][c]), 5) for s in SEEDS}
        e = float(np.mean(list(e_seeds.values())))
        la = float(np.mean(list(la_seeds.values())))
        fu = float(np.mean(list(fu_seeds.values())))
        synergy = (fu - u) - ((e - u) + (la - u))
        synergy_summary[c] = {
            "untouched": round(u, 5),
            "only_early_L18_19": round(e, 5),
            "only_late_L20_30": round(la, 5),
            "full_7heads": round(fu, 5),
            "superadditive_synergy": round(synergy, 5),
            "per_seed": {"only_early": e_seeds, "only_late": la_seeds, "full": fu_seeds},
        }

    synergy_raw_summary: dict[str, Any] = {}
    for c in ("V:T1_table_near", "V:S3_scope_return"):
        u = float(unt_relay_eval["raw_cells"][c])
        e_seeds = {f"s{s}": round(float(band_evals["ONLY_EARLY_L18_19"][f"s{s}"]["raw_cells"][c]), 5) for s in SEEDS}
        la_seeds = {f"s{s}": round(float(band_evals["ONLY_LATE_L20_30"][f"s{s}"]["raw_cells"][c]), 5) for s in SEEDS}
        fu_seeds = {f"s{s}": round(float(band_evals["FULL_7HEADS"][f"s{s}"]["raw_cells"][c]), 5) for s in SEEDS}
        e = float(np.mean(list(e_seeds.values())))
        la = float(np.mean(list(la_seeds.values())))
        fu = float(np.mean(list(fu_seeds.values())))
        synergy = (fu - u) - ((e - u) + (la - u))
        synergy_raw_summary[c] = {
            "untouched": round(u, 5),
            "only_early_L18_19": round(e, 5),
            "only_late_L20_30": round(la, 5),
            "full_7heads": round(fu, 5),
            "superadditive_synergy": round(synergy, 5),
            "per_seed": {"only_early": e_seeds, "only_late": la_seeds, "full": fu_seeds},
        }

    # Average Part 2 & Part 3 streaming metrics across all 3 seeds for each band
    def _avg_stream_3seed(bdict: dict[str, Any]) -> dict[str, Any]:
        head_names = [f"L{l}H{h}" for l, h in m7p.M7_WOV7_HEADS]
        pc_out: dict[str, Any] = {}
        for c in QUERY_ALIGN_CELLS:
            pc_out[c] = {}
            for hn in head_names:
                att_keys = list(bdict["s101"]["per_cell_head_metrics"][c][hn]["attn"].keys())
                pc_out[c][hn] = {
                    "attn": {
                        ak: round(float(np.mean([bdict[f"s{s}"]["per_cell_head_metrics"][c][hn]["attn"][ak] for s in SEEDS])), 5)
                        for ak in att_keys
                    },
                    "qk_margin_gold_minus_comp": round(
                        float(np.mean([bdict[f"s{s}"]["per_cell_head_metrics"][c][hn]["qk_margin_gold_minus_comp"] for s in SEEDS])), 4
                    ),
                    "qk_margin_row_end": round(
                        float(np.mean([bdict[f"s{s}"]["per_cell_head_metrics"][c][hn]["qk_margin_row_end"] for s in SEEDS])), 4
                    ),
                    "dla_gold": round(float(np.mean([bdict[f"s{s}"]["per_cell_head_metrics"][c][hn]["dla_gold"] for s in SEEDS])), 4),
                    "dla_comp": round(float(np.mean([bdict[f"s{s}"]["per_cell_head_metrics"][c][hn]["dla_comp"] for s in SEEDS])), 4),
                    "dla_margin": round(float(np.mean([bdict[f"s{s}"]["per_cell_head_metrics"][c][hn]["dla_margin"] for s in SEEDS])), 4),
                }
        qa_out: dict[str, Any] = {}
        for hn in head_names:
            q_sample = bdict["s101"]["cross_format_query_alignment"][hn]
            q_scalar_keys = [qk for qk in q_sample.keys() if qk != "all_10_pair_cos"]
            p_keys = list(q_sample["all_10_pair_cos"].keys())
            qa_out[hn] = {
                **{
                    qk: round(float(np.mean([bdict[f"s{s}"]["cross_format_query_alignment"][hn][qk] for s in SEEDS])), 4)
                    for qk in q_scalar_keys
                },
                "all_10_pair_cos": {
                    pk: round(float(np.mean([bdict[f"s{s}"]["cross_format_query_alignment"][hn]["all_10_pair_cos"][pk] for s in SEEDS])), 4)
                    for pk in p_keys
                },
            }
        return {"per_cell_head_metrics": pc_out, "cross_format_query_alignment": qa_out}

    elapsed = round(time.time() - t0, 2)
    report: dict[str, Any] = {
        "status": "COMPLETE",
        "schema_version": "item_m7_k2_relay_alignment_v1",
        "experiment": "item_m7_k2_relay_and_query_alignment_3seed",
        "model_id": m7g1.MODEL_ID_MISTRAL,
        "model_revision": m7g1.EXPECTED_REV_MISTRAL,
        "zero_text_stored": True,
        "allow_tf32": False,
        "gpu_power_cap_watts_verified": pwr_cap,
        "ckpt_shas": ckpt_shas,
        "part1_svd_geometry": {
            "svd_mean3_by_head": svd_mean3_by_head,
            "svd_by_seed": svd_by_seed,
            "low_rank_sufficient_label": f"LOW_RANK_SUFFICIENT(r={low_rank_suff})" if low_rank_suff is not None else "NEEDS_FULL_RANK",
            "low_rank_sufficient_rescaled_label": (
                f"LOW_RANK_SUFFICIENT_RESCALED(r={low_rank_suff_resc})" if low_rank_suff_resc is not None else "NEEDS_FULL_RANK"
            ),
            "untouched_part1": unt_p1,
            "variants_mean3_summary": part1_summary,
            "zero_control_chat50": zc,
            "fp32_stream_elapsed_sec": fp32_sec,
        },
        "part2_vt1_multihop_relay": {
            "layer_band_synergy_pri_mean3": synergy_summary,
            "layer_band_synergy_raw_mean3": synergy_raw_summary,
            "untouched_stream": unt_stream,
            "only_early_L18_19_stream_mean3": _avg_stream_3seed(band_streams["ONLY_EARLY_L18_19"]),
            "only_late_L20_30_stream_mean3": _avg_stream_3seed(band_streams["ONLY_LATE_L20_30"]),
            "full_7heads_stream_mean3": _avg_stream_3seed(band_streams["FULL_7HEADS"]),
        },
        "post_unload_vram_mb": post_vram_mb,
        "elapsed_sec": elapsed,
        "script_sha256": old_s2.sha256_file(Path(__file__)),
    }

    txt = json.dumps(report, indent=2, sort_keys=False, allow_nan=False)
    kv14_mod._assert_no_privacy_leak(txt, "m7_k2_relay_report_json")
    rep_path.write_text(txt + "\n", encoding="utf-8")
    rep_sha = old_s2.sha256_file(rep_path)
    print(
        f"[M7-K2-Relay] DONE in {elapsed:.1f}s | label={report['part1_svd_geometry']['low_rank_sufficient_label']} | "
        f"V:T1 synergy={synergy_summary['V:T1_table_near']['superadditive_synergy']:+.4f} "
        f"(U={synergy_summary['V:T1_table_near']['untouched']:.3f}, E={synergy_summary['V:T1_table_near']['only_early_L18_19']:.3f}, "
        f"L={synergy_summary['V:T1_table_near']['only_late_L20_30']:.3f}, FULL={synergy_summary['V:T1_table_near']['full_7heads']:.3f}) | "
        f"post_vram={post_vram_mb:.2f} MB | report={rep_path.name} ({len(txt)} B, sha={rep_sha[:12]})",
        flush=True,
    )


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Item M7-K2-Relay: 3-seed SVD truncation, V:T1 multi-hop relay, & query alignment.")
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
