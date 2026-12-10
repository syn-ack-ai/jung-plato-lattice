#!/usr/bin/env python3
"""Item M7-G2-pilot-lr15: Mistral-7B-Instruct-v0.3 s101 LR=1.5e-4 Calibration + Free Additions A & B.

Companion calibration & Option-A locking run importing directly from Item M7-G2-pilot (14222c4),
with ZERO edits to existing scripts or checkpoints (TF32=False, 300 W cap, zero_text_stored=True,
0 paper/ diffs).

What this ~11-12 minute run resolves before committing ~80 min to 3-seed Option A:
  1. LR = 1.5e-4 (cosine warmup 30 -> 1.5e-5, same mu = 2000, same s101 RNG seed 20262961,
     reusing cached kfac_m7_wov7_bigchat_1024.pt SHA b6492f6d9e99...):
     Tests whether halving peak LR removes the steps 50-700 X_struct stiffness bounce (gnorm 356-711),
     stabilizes table_rows_not_recent (0.744 -> 0.625 slide at 3e-4), lifts bf16 greedy chat50 id48
     toward 0.90+ & lowers exact IEEE fp32 chat50 KL below 5.71e-5, while holding V_ALL_7 >= 0.80,
     WEAK-8 >= 0.88, and 0 missed c2: stay-out bars.
  2. Free Addition A (7-head single-head ZERO_dQ screen on BOTH saved 3e-4@1000 & new 1.5e-4@1000):
     Evaluates FULL + each of the 7 single-head ZERO_dQ ablations across:
       - Primary: V:S3_scope_return, V:T1_table_near, V:S1_scope_shapes (+4 subtags),
                  scope_V1:py_nocmt, table_rows_2 (s3a:table_rows_not_recent + recent)
       - Raw:     V:S3_scope_return, V:T1_table_near
     Separates any droppable L29H1-style V:S3 culprit from essential scope/table carriers and
     localizes V:T1's +40.6 pp mid-band multi-hop relay.
  3. Free Addition B (Live 5-bar M7_CTRL7 audit on all 32 heads of L18, L19, L20, L21, L24, L30):
     Computes exact untouched W_OV (margin vs other 9), attention p_either, and exact linear
     DLA (dla_g, dla_m) across lookup_6cells, tables_4cells, and scope_2cells (m7g1.DIAG_CELLS_8),
     enforcing ALL FIVE strict quiet-control guards:
       |wov_lk| < 0.1, |wov_sc| < 0.1, p_ei < 0.004, |dla_g| < 0.05, |dla_m| < 0.05
     (catching sink-attending late dampers like L30H28 with p_ei=0.004 yet dla_g=-0.40..-0.83)
     and locking the verified 7-head M7_CTRL7 roster for 3-seed Option A.

Modes:
  --mode self_test : CPU unit tests (cosine LR schedule, 5-bar control filter logic, cached K-FAC
                     and saved 3e-4@1000 checkpoint SHA & metadata verification, Mix A / DIAG_CELLS_8
                     span sanity, power cap <= 300 W, privacy clean).
  --mode run       : Run Free Addition B (live control audit) + s101 LR=1.5e-4 training + full
                     bf16 evals (@500, @1000) + Free Addition A (7-head ZERO_dQ on both 3e-4 &
                     1.5e-4 @1000) + Phase B layer-streamed exact IEEE fp32 KL -> JSON report.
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

import run_exploratory_gemma4_e2b_it_g2_step2_train_cuda as old_s2  # noqa: E402
import run_exploratory_gemma4_e2b_it_item_kv14_frozen_key_alignment_cuda as kv14_mod  # noqa: E402
import run_exploratory_gemma4_e2b_it_item_w3s_small_dolly64_kfac_cuda as w3s_mod  # noqa: E402
import run_exploratory_mistral7b_it_item_m7_g1_gap_census_cuda as m7g1  # noqa: E402
import run_exploratory_mistral7b_it_item_m7_g2_pilot_s101_wov7_cuda as m7p  # noqa: E402


# ---------------------------------------------------------------------------
# Pinned Constants
# ---------------------------------------------------------------------------
LR15_PEAK = 1.5e-4
LR15_STEPS = m7p.PILOT_STEPS          # 1000
LR15_EARLY_STEP = m7p.PILOT_EARLY_STEP  # 500
LR15_WARMUP = m7p.PILOT_WARMUP        # 30
LR15_COSINE_MIN_MULT = m7p.PILOT_COSINE_MIN_MULT  # 0.1 -> 1.5e-5 at step 1000
LR15_MU = m7p.PILOT_MU                # 2000.0

EXPECTED_KFAC_SHA_PREFIX = "b6492f6d9e99"
EXPECTED_LR3E4_STEP1000_SHA = "2a8bfb62a55a4b12ec8cc4a5950ae7f7f1e95cea9b4ed38c374d15392bf1866b"

# Prior M7_CTRL7 candidates to audit first on each target layer
PRIOR_CTRL7_CANDIDATES: tuple[tuple[int, int, str], ...] = (
    (18, 9, "L18H0"),
    (19, 26, "L19H8"),
    (19, 27, "L19H9"),
    (20, 7, "L20H28"),
    (21, 25, "L21H7"),
    (24, 0, "L24H6"),
    (30, 0, "L30H26"),
)

# Strict 5-bar thresholds for Free Addition B
CTRL_MAX_ABS_WOV = 0.10
CTRL_MAX_P_EITHER = 0.004
CTRL_MAX_ABS_DLA_G = 0.05
CTRL_MAX_ABS_DLA_M = 0.05

# Free Addition A focused cell sets
FA_A_PRI_CELLS: tuple[str, ...] = (
    "V:S3_scope_return",
    "V:T1_table_near",
    "V:S1_scope_shapes",
    "scope_V1:py_nocmt",
    "s3a:table_rows_not_recent",
    "s3a:table_rows_recent",
)
FA_A_RAW_CELLS: tuple[str, ...] = (
    "V:S3_scope_return",
    "V:T1_table_near",
)

# Exact M7-G1 / M7-G1b diagnostic groups inside m7g1.DIAG_CELLS_8
LOOKUP_6CELLS: tuple[str, ...] = (
    "V:T2_table_markdown",
    "V:T1_table_near",
    "s3a:table_rows_not_recent",
    "s3a:table_rows_recent",
    "s3a:python_assign_not_recent",
    "s3a:kv_log_not_recent",
)
TABLES_4CELLS: tuple[str, ...] = (
    "V:T2_table_markdown",
    "V:T1_table_near",
    "s3a:table_rows_not_recent",
    "s3a:table_rows_recent",
)
SCOPE_2CELLS: tuple[str, ...] = (
    "scope_V1:py_nocmt",
    "V:S1_scope_shapes",
)


def default_report_path() -> Path:
    return (
        SCRIPT_DIR.parent
        / "v4_reasoning_unlock"
        / "exploratory_mistral7b_it_item_m7_g2_pilot_lr15_report.json"
    )


def cosine_lr_custom(
    step: int,
    total_steps: int = LR15_STEPS,
    peak_lr: float = LR15_PEAK,
    warmup: int = LR15_WARMUP,
    min_mult: float = LR15_COSINE_MIN_MULT,
) -> float:
    if step <= warmup:
        return peak_lr * (float(step) / float(warmup))
    prog = float(step - warmup) / float(max(1, total_steps - warmup))
    prog = min(1.0, max(0.0, prog))
    return peak_lr * (min_mult + 0.5 * (1.0 - min_mult) * (1.0 + math.cos(math.pi * prog)))


def load_saved_dq_ckpt(ckpt_path: Path, expected_heads: tuple[tuple[int, int], ...]) -> dict[tuple[int, int], Any]:
    import torch

    payload = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    heads_loaded = [tuple(int(x) for x in pair) for pair in payload["heads"]]
    assert tuple(heads_loaded) == tuple(expected_heads), (heads_loaded, expected_heads)
    dq: dict[tuple[int, int], Any] = {}
    for (li, hi) in expected_heads:
        t = payload["dq"][f"{li}:{hi}"].to(torch.float32).cpu().clone()
        assert tuple(t.shape) == (m7g1.MISTRAL_HEAD_DIM, m7g1.MISTRAL_HIDDEN_SIZE), t.shape
        dq[(li, hi)] = t
    return dq


def select_verified_m7_ctrl7(
    layer_head_metrics: dict[int, list[dict[str, Any]]],
    prior_candidates: tuple[tuple[int, int, str], ...] = PRIOR_CTRL7_CANDIDATES,
    forbidden_heads: set[tuple[int, int]] | None = None,
) -> dict[str, Any]:
    """Apply strict 5-bar quiet-control filter on all 32 heads of each M7_WOV7 layer and lock M7_CTRL7."""
    forb = set(m7p.M7_WOV7_HEADS) if forbidden_heads is None else set(forbidden_heads)

    def _passes(row: dict[str, Any]) -> bool:
        return (
            abs(float(row["wov_lk"])) < CTRL_MAX_ABS_WOV
            and abs(float(row["wov_tb"])) < CTRL_MAX_ABS_WOV
            and abs(float(row["wov_sc"])) < CTRL_MAX_ABS_WOV
            and float(row["p_ei_max"]) < CTRL_MAX_P_EITHER
            and float(row["abs_dla_g_max"]) < CTRL_MAX_ABS_DLA_G
            and float(row["abs_dla_m_max"]) < CTRL_MAX_ABS_DLA_M
            and (int(row["layer"]), int(row["h_idx"])) not in forb
        )

    def _quiet_score(row: dict[str, Any]) -> float:
        # Lower = quieter across all 5 guards (balanced dimensionless sum)
        return (
            max(abs(float(row["wov_lk"])), abs(float(row["wov_tb"])), abs(float(row["wov_sc"]))) / CTRL_MAX_ABS_WOV
            + float(row["p_ei_max"]) / CTRL_MAX_P_EITHER
            + float(row["abs_dla_g_max"]) / CTRL_MAX_ABS_DLA_G
            + float(row["abs_dla_m_max"]) / CTRL_MAX_ABS_DLA_M
        )

    passing_by_layer: dict[int, list[dict[str, Any]]] = {}
    all_nonforb_by_layer: dict[int, list[dict[str, Any]]] = {}
    by_lh: dict[tuple[int, int], dict[str, Any]] = {}
    for li, rows in layer_head_metrics.items():
        for r in rows:
            r_copy = dict(r)
            r_copy["abs_wov_max"] = round(
                max(abs(float(r_copy["wov_lk"])), abs(float(r_copy["wov_tb"])), abs(float(r_copy["wov_sc"]))), 4
            )
            r_copy["passes_5bar"] = _passes(r_copy)
            r_copy["quiet_score"] = round(_quiet_score(r_copy), 4)
            by_lh[(li, int(r_copy["h_idx"]))] = r_copy
        nf_rows = [
            by_lh[(li, int(r["h_idx"]))]
            for r in rows
            if (li, int(r["h_idx"])) not in forb
        ]
        nf_rows.sort(key=lambda x: (x["quiet_score"], x["h_idx"]))
        all_nonforb_by_layer[li] = nf_rows
        p_rows = [x for x in nf_rows if x["passes_5bar"]]
        passing_by_layer[li] = p_rows

    # Pre-reserve passing prior candidates so an auto-replacement on shared layer L19 cannot steal a passing sibling!
    reserved_priors = {(li, hi) for (li, hi, _) in prior_candidates if by_lh[(li, hi)]["passes_5bar"]}

    prior_audit: list[dict[str, Any]] = []
    locked: list[dict[str, Any]] = []
    used: set[tuple[int, int]] = set()
    for (li, hi, matched_to) in prior_candidates:
        cand = by_lh[(li, hi)]
        prior_audit.append({"matched_to": matched_to, **cand})
        if cand["passes_5bar"] and (li, hi) not in used:
            pick = cand
            status = "KEPT_PRIOR_PASS"
        else:
            avail = [
                x for x in passing_by_layer[li]
                if (li, int(x["h_idx"])) not in (used | reserved_priors)
            ]
            if not avail:
                diag_top3 = all_nonforb_by_layer[li][:3]
                raise AssertionError(
                    f"No 5-bar passing control head found on layer L{li}! "
                    f"Top-3 quietest non-forbidden on L{li}: {diag_top3}"
                )
            pick = avail[0]
            status = "AUTO_REPLACED_WITH_QUIETEST_PASS"
        used.add((li, int(pick["h_idx"])))
        locked.append({"matched_to": matched_to, "selection_status": status, **pick})

    assert len(locked) == 7 and len(used) == 7
    assert all(x["passes_5bar"] for x in locked)
    return {
        "thresholds": {
            "abs_wov_lk_lt": CTRL_MAX_ABS_WOV,
            "abs_wov_tb_lt": CTRL_MAX_ABS_WOV,
            "abs_wov_sc_lt": CTRL_MAX_ABS_WOV,
            "p_ei_max_lt": CTRL_MAX_P_EITHER,
            "abs_dla_g_max_lt": CTRL_MAX_ABS_DLA_G,
            "abs_dla_m_max_lt": CTRL_MAX_ABS_DLA_M,
        },
        "prior_candidates_7_audit": prior_audit,
        "locked_m7_ctrl7": locked,
        "locked_m7_ctrl7_heads": [x["head"] for x in locked],
        "passing_counts_by_layer": {f"L{li}": len(passing_by_layer[li]) for li in sorted(passing_by_layer)},
        "top5_quietest_by_layer": {f"L{li}": passing_by_layer[li][:5] for li in sorted(passing_by_layer)},
        "all_32_heads_L24_L30": {
            f"L{li}": [by_lh[(li, h)] for h in range(m7g1.MISTRAL_N_Q_HEADS)]
            for li in (24, 30)
            if li in layer_head_metrics
        },
    }


# ---------------------------------------------------------------------------
# Free Addition B (GPU): Live 5-Bar Control Audit Across All 6 M7_WOV7 Layers
# ---------------------------------------------------------------------------
def run_live_ctrl7_5bar_audit(
    lm: Any,
    W_lm: Any,
    records: list[dict[str, Any]],
    slice_indices: dict[str, list[int]],
    d10_tids: list[int],
    dev: Any,
    target_layers: tuple[int, ...] = m7p.M7_WOV7_LAYERS,
    batch_size: int = 16,
) -> dict[str, Any]:
    """Single streaming untouched pass over m7g1.DIAG_CELLS_8 (1,280 items, pri_space) computing exact
    W_OV (margin vs other 9), attention p_either, and exact linear DLA (dla_g, dla_m) for ALL 32 heads
    of every layer in `target_layers` (L18, L19, L20, L21, L24, L30)."""
    import torch
    import torch.nn.functional as F
    from transformers.models.mistral.modeling_mistral import apply_rotary_pos_emb, repeat_kv

    item_idxs = [i for c in m7g1.DIAG_CELLS_8 for i in slice_indices[c]]
    N = len(item_idxs)
    assert N == 1280, N
    n_layers = int(lm.config.num_hidden_layers)
    n_q = int(lm.config.num_attention_heads)
    n_kv = int(lm.config.num_key_value_heads)
    D = int(lm.config.hidden_size)
    hd = D // n_q
    n_rep = n_q // n_kv
    T = len(target_layers)
    layer_to_ti = {l: ti for ti, l in enumerate(target_layers)}

    fnorm = lm.norm
    fnorm_w_f32 = fnorm.weight.detach().float()
    fnorm_eps = float(getattr(fnorm, "variance_epsilon", getattr(fnorm, "eps", 1e-5)))
    d10_t = torch.tensor(d10_tids, dtype=torch.long, device=dev)
    W_d10_f32 = W_lm.detach()[d10_t].float()  # (10, D)
    W_d10_weighted_t = (W_d10_f32 * fnorm_w_f32[None, :]).t().contiguous()  # (D, 10)

    # Pre-allocate compact (N, T, 32) arrays (< 4 MB total!)
    p_either_arr = np.zeros((N, T, n_q), dtype=np.float32)
    dla_g_arr = np.zeros((N, T, n_q), dtype=np.float32)
    dla_m_arr = np.zeros((N, T, n_q), dtype=np.float32)
    wov_mm_arr = np.zeros((N, T, n_q), dtype=np.float32)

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
            assert all(sp is not None for sp in spans)
            L_max = max(len(s) for s in seqs)

            inp = torch.full((B, L_max), m7g1.MISTRAL_PAD_ID, dtype=torch.long, device=dev)
            att_1d = torch.zeros((B, L_max), dtype=torch.bool, device=dev)
            lp_list = [len(s) - 1 for s in seqs]
            for j, s in enumerate(seqs):
                lj = len(s)
                inp[j, :lj] = torch.tensor(s, dtype=torch.long)
                att_1d[j, :lj] = True
            lp_t = torch.tensor(lp_list, dtype=torch.long, device=dev)
            pg_t = torch.tensor([int(sp["pos_gold"]) for sp in spans], dtype=torch.long, device=dev)
            bar = torch.arange(B, device=dev)

            q_i = torch.arange(L_max, device=dev)[None, None, :, None]
            k_i = torch.arange(L_max, device=dev)[None, None, None, :]
            ok_4d = (k_i <= q_i) & att_1d[:, None, None, :]
            ok_ans = (k_i <= lp_t[:, None, None, None]) & att_1d[:, None, None, :]
            pos_ids = torch.arange(L_max, device=dev).unsqueeze(0)

            h = lm.embed_tokens(inp)
            cos, sin = lm.rotary_emb(h, pos_ids)

            b_dla_pre = torch.zeros((B, T, n_q, 10), dtype=torch.float32, device=dev)
            b_wov_pre = torch.zeros((B, T, n_q, 10), dtype=torch.float32, device=dev)

            for l in range(n_layers):
                layer = lm.layers[l]
                sa = layer.self_attn
                residual = h
                h_norm = layer.input_layernorm(h)

                q_all = sa.q_proj(h_norm).view(B, L_max, n_q, hd).transpose(1, 2)
                k_all = sa.k_proj(h_norm).view(B, L_max, n_kv, hd).transpose(1, 2)
                v_all = sa.v_proj(h_norm).view(B, L_max, n_kv, hd).transpose(1, 2)
                q_all, k_all = apply_rotary_pos_emb(q_all, k_all, cos, sin)

                k_exp = repeat_kv(k_all, n_rep)
                v_exp = repeat_kv(v_all, n_rep)
                attn_out = F.scaled_dot_product_attention(
                    q_all, k_exp, v_exp, attn_mask=ok_4d, dropout_p=0.0, scale=float(sa.scaling)
                )
                delta_attn = sa.o_proj(attn_out.transpose(1, 2).reshape(B, L_max, D).contiguous())

                if l in layer_to_ti:
                    ti = layer_to_ti[l]
                    # 1. Final-query attention p_either = p_gold + p_comp + (p_mid if present)
                    q_ans = q_all[bar, :, lp_t, :].unsqueeze(2)
                    scores_ans = torch.matmul(q_ans.float(), k_exp.float().transpose(-2, -1)) * float(sa.scaling)
                    scores_ans = torch.where(ok_ans, scores_ans, torch.full_like(scores_ans, float("-inf")))
                    probs_ans_2d = torch.softmax(scores_ans, dim=-1)[:, :, 0, :].cpu().numpy()  # (B, 32, L)
                    for j, k in enumerate(b_pos):
                        sp = spans[j]
                        pj = probs_ans_2d[j]
                        pe_j = pj[:, int(sp["pos_gold"])] + pj[:, int(sp["pos_comp"])]
                        if int(sp["pos_mid"]) >= 0:
                            pe_j = pe_j + pj[:, int(sp["pos_mid"])]
                        p_either_arr[k, ti] = pe_j
                    del q_ans, scores_ans, probs_ans_2d

                    # 2. Exact per-head DLA & frozen W_OV on the 10 digits (shared W_o_d10!)
                    W_o_f32 = sa.o_proj.weight.detach().float()
                    W_o_d10 = torch.matmul(W_o_f32.t(), W_d10_weighted_t).view(n_q, hd, 10)
                    head_ctx = attn_out[bar, :, lp_t, :].float()
                    b_dla_pre[:, ti] = torch.einsum("bhd,hdk->bhk", head_ctx, W_o_d10)
                    v_g = v_all[bar, :, pg_t, :].float().repeat_interleave(n_rep, dim=1)
                    b_wov_pre[:, ti] = torch.einsum("bhd,hdk->bhk", v_g, W_o_d10)
                    del W_o_f32, W_o_d10, head_ctx, v_g

                h = residual + delta_attn
                del q_all, k_all, v_all, k_exp, v_exp, attn_out, delta_attn
                h = h + layer.mlp(layer.post_attention_layernorm(h))

            h_f = h[bar, lp_t, :].float()
            rms_f = torch.sqrt(h_f.pow(2).mean(dim=-1, keepdim=True) + fnorm_eps)  # (B, 1)
            dla_norm = (b_dla_pre / rms_f[:, None, None, :]).cpu().numpy()  # (B, T, 32, 10)
            wov_norm = (b_wov_pre / rms_f[:, None, None, :]).cpu().numpy()  # (B, T, 32, 10)

            for j, k in enumerate(b_pos):
                ad = int(ans_d_all[k])
                cd = int(cmp_d_all[k])
                dj = dla_norm[j]
                wj = wov_norm[j]
                dla_g_arr[k] = dj[:, :, ad]
                dla_m_arr[k] = dj[:, :, ad] - dj[:, :, cd]
                wg_g = wj[:, :, ad]
                wov_mm_arr[k] = wg_g - (wj.sum(axis=-1) - wg_g) / 9.0

            del inp, att_1d, lp_t, pg_t, bar, ok_4d, ok_ans, pos_ids, h, cos, sin, b_dla_pre, b_wov_pre, h_f, rms_f

    del d10_t, W_d10_f32, fnorm_w_f32, W_d10_weighted_t

    idx_lk = np.asarray([k for k, s in enumerate(slices_all) if s in LOOKUP_6CELLS], dtype=np.int64)
    idx_tb = np.asarray([k for k, s in enumerate(slices_all) if s in TABLES_4CELLS], dtype=np.int64)
    idx_sc = np.asarray([k for k, s in enumerate(slices_all) if s in SCOPE_2CELLS], dtype=np.int64)
    assert len(idx_lk) == 960 and len(idx_tb) == 640 and len(idx_sc) == 320

    layer_head_metrics: dict[int, list[dict[str, Any]]] = {}
    for ti, li in enumerate(target_layers):
        rows_l: list[dict[str, Any]] = []
        for hi in range(n_q):
            w_lk = float(wov_mm_arr[idx_lk, ti, hi].mean())
            w_tb = float(wov_mm_arr[idx_tb, ti, hi].mean())
            w_sc = float(wov_mm_arr[idx_sc, ti, hi].mean())
            pe_lk = float(p_either_arr[idx_lk, ti, hi].mean())
            pe_tb = float(p_either_arr[idx_tb, ti, hi].mean())
            pe_sc = float(p_either_arr[idx_sc, ti, hi].mean())
            dg_lk = float(dla_g_arr[idx_lk, ti, hi].mean())
            dg_tb = float(dla_g_arr[idx_tb, ti, hi].mean())
            dg_sc = float(dla_g_arr[idx_sc, ti, hi].mean())
            dm_lk = float(dla_m_arr[idx_lk, ti, hi].mean())
            dm_tb = float(dla_m_arr[idx_tb, ti, hi].mean())
            dm_sc = float(dla_m_arr[idx_sc, ti, hi].mean())
            rows_l.append(
                {
                    "head": f"L{li}H{hi}",
                    "layer": li,
                    "h_idx": hi,
                    "wov_lk": round(w_lk, 4),
                    "wov_tb": round(w_tb, 4),
                    "wov_sc": round(w_sc, 4),
                    "p_ei_lk": round(pe_lk, 5),
                    "p_ei_tb": round(pe_tb, 5),
                    "p_ei_sc": round(pe_sc, 5),
                    "p_ei_max": round(max(pe_lk, pe_tb, pe_sc), 5),
                    "dla_g_lk": round(dg_lk, 4),
                    "dla_g_tb": round(dg_tb, 4),
                    "dla_g_sc": round(dg_sc, 4),
                    "abs_dla_g_max": round(max(abs(dg_lk), abs(dg_tb), abs(dg_sc)), 4),
                    "dla_m_lk": round(dm_lk, 4),
                    "dla_m_tb": round(dm_tb, 4),
                    "dla_m_sc": round(dm_sc, 4),
                    "abs_dla_m_max": round(max(abs(dm_lk), abs(dm_tb), abs(dm_sc)), 4),
                }
            )
        layer_head_metrics[li] = rows_l

    # Live calibration anchors against committed M7-G1 & M7-G1b reports!
    by_lh = {(li, r["h_idx"]): r for li, rows in layer_head_metrics.items() for r in rows}
    l30h26 = by_lh[(30, 26)]
    l30h28 = by_lh[(30, 28)]
    l19h8 = by_lh[(19, 8)]
    assert abs(l30h26["wov_lk"] - 8.16) < 0.15, f"L30H26 W_OV calibration mismatch: {l30h26}"
    assert l30h28["dla_g_lk"] < -0.30 and l30h28["dla_g_sc"] < -0.60, f"L30H28 damper anchor mismatch: {l30h28}"
    assert l19h8["p_ei_sc"] > 0.30, f"L19H8 scope attention anchor mismatch: {l19h8}"

    res = select_verified_m7_ctrl7(layer_head_metrics)
    res["live_calibration_anchors"] = {
        "L30H26_copier": l30h26,
        "L30H28_sink_damper": l30h28,
        "L19H8_scope_chooser": l19h8,
    }
    return res


# ---------------------------------------------------------------------------
# Free Addition A (GPU): 7-Head Single-Head ZERO_dQ Attribution Screen
# ---------------------------------------------------------------------------
def run_free_addition_a_7head_screen(
    lm: Any,
    W_lm: Any,
    orig_q_slices: dict[tuple[int, int], Any],
    dq_map: dict[tuple[int, int], Any],
    records: list[dict[str, Any]],
    slice_indices: dict[str, list[int]],
    tok_info: dict[str, Any],
    dev: Any,
    label: str,
) -> dict[str, Any]:
    """Run FULL + 7 single-head ZERO_dQ ablations on V:S3 (pri+raw), V:T1 (pri+raw),
    V:S1 (+4 subtags), scope_V1:py_nocmt, and table_rows_2 (pri)."""
    import torch

    d10_tids = list(tok_info["d10_tids"])
    sp_tid = int(tok_info["space_29473_tid"])
    nl_tid = int(tok_info["newline_tid"])
    pri_idxs = [i for c in FA_A_PRI_CELLS for i in slice_indices[c]]
    raw_idxs = [i for c in FA_A_RAW_CELLS for i in slice_indices[c]]

    def _eval_one(cur_dq: dict[tuple[int, int], Any]) -> dict[str, float]:
        m7p.apply_or_restore_mistral_q_deltas(lm, orig_q_slices, cur_dq)
        rp = m7g1.eval_bulk_census_form(lm, W_lm, records, pri_idxs, "ids_pri_space", d10_tids, sp_tid, nl_tid, dev, batch_size=32)
        rr = m7g1.eval_bulk_census_form(lm, W_lm, records, raw_idxs, "ids_raw", d10_tids, sp_tid, nl_tid, dev, batch_size=32)
        slp = rp["slices"]
        slr = rr["slices"]
        tr2 = 0.5 * (float(slp["s3a:table_rows_not_recent"]["acc_top1"]) + float(slp["s3a:table_rows_recent"]["acc_top1"]))
        return {
            "pri:V:S3_scope_return": round(float(slp["V:S3_scope_return"]["acc_top1"]), 5),
            "raw:V:S3_scope_return": round(float(slr["V:S3_scope_return"]["acc_top1"]), 5),
            "pri:V:T1_table_near": round(float(slp["V:T1_table_near"]["acc_top1"]), 5),
            "raw:V:T1_table_near": round(float(slr["V:T1_table_near"]["acc_top1"]), 5),
            "pri:V:S1_scope_shapes": round(float(slp["V:S1_scope_shapes"]["acc_top1"]), 5),
            "pri:V:S1_nested_before": round(float(slp["V:S1_nested_before"]["acc_top1"]), 5),
            "pri:V:S1_nested_after": round(float(slp["V:S1_nested_after"]["acc_top1"]), 5),
            "pri:V:S1_loop_before": round(float(slp["V:S1_loop_before"]["acc_top1"]), 5),
            "pri:V:S1_loop_after": round(float(slp["V:S1_loop_after"]["acc_top1"]), 5),
            "pri:scope_V1:py_nocmt": round(float(slp["scope_V1:py_nocmt"]["acc_top1"]), 5),
            "pri:table_rows_2": round(tr2, 5),
            "pri:table_rows_not_recent": round(float(slp["s3a:table_rows_not_recent"]["acc_top1"]), 5),
            "pri:table_rows_recent": round(float(slp["s3a:table_rows_recent"]["acc_top1"]), 5),
        }

    full_scores = _eval_one(dq_map)
    by_head: dict[str, Any] = {}
    for lh in m7p.M7_WOV7_HEADS:
        hn = f"L{lh[0]}H{lh[1]}"
        sub_dq = {k: (torch.zeros_like(v) if k == lh else v) for k, v in dq_map.items()}
        sc = _eval_one(sub_dq)
        deltas = {k: round(sc[k] - full_scores[k], 5) for k in full_scores}
        by_head[f"ZERO_dQ_{hn}"] = {"head": hn, "acc": sc, "delta_vs_full": deltas}
        print(
            f"  [FA-A {label} ZERO {hn:6s}] dS3={deltas['pri:V:S3_scope_return']:+.4f} "
            f"(raw {deltas['raw:V:S3_scope_return']:+.4f}) | dT1={deltas['pri:V:T1_table_near']:+.4f} | "
            f"dS1={deltas['pri:V:S1_scope_shapes']:+.4f} | dSV1={deltas['pri:scope_V1:py_nocmt']:+.4f} | "
            f"dTR2={deltas['pri:table_rows_2']:+.4f}",
            flush=True,
        )

    m7p.apply_or_restore_mistral_q_deltas(lm, orig_q_slices, None)
    return {"label": label, "FULL": full_scores, "single_head_zero_dq": by_head}


# ---------------------------------------------------------------------------
# CPU Unit Tests (--mode self_test)
# ---------------------------------------------------------------------------
def _unit_test_ctrl7_selector_and_schedule() -> None:
    # 1. Cosine LR schedule endpoints for LR=1.5e-4
    assert abs(cosine_lr_custom(1) - LR15_PEAK / LR15_WARMUP) <= 1e-12
    assert abs(cosine_lr_custom(LR15_WARMUP) - LR15_PEAK) <= 1e-12
    assert abs(cosine_lr_custom(LR15_STEPS) - LR15_PEAK * LR15_COSINE_MIN_MULT) <= 1e-12

    # 2. Synthetic 5-bar control selector catches:
    #    (a) hidden sink damper (L30H0: passes p_ei & wov, fails dla_g)
    #    (b) table-specific W_OV cancellation trap (L24H0: wov_lk=0.04 OK, wov_tb=0.14 FAILS!)
    #    (c) shared-layer L19 sibling reservation (L19H26 fails, L19H27 is quietest passing -> L19H27 stays reserved for L19H9!)
    synth: dict[int, list[dict[str, Any]]] = {}
    for li in m7p.M7_WOV7_LAYERS:
        rows = []
        for hi in range(32):
            rows.append(
                {
                    "head": f"L{li}H{hi}",
                    "layer": li,
                    "h_idx": hi,
                    "wov_lk": 0.02,
                    "wov_tb": 0.02,
                    "wov_sc": -0.01,
                    "p_ei_max": 0.0005,
                    "abs_dla_g_max": 0.01,
                    "abs_dla_m_max": 0.01,
                }
            )
        synth[li] = rows
    synth[30][0]["abs_dla_g_max"] = 0.42
    synth[24][0]["wov_lk"] = 0.04
    synth[24][0]["wov_tb"] = 0.14
    synth[19][26]["p_ei_max"] = 0.009
    synth[19][27]["wov_lk"] = 0.001
    synth[19][27]["wov_tb"] = 0.001
    synth[19][27]["wov_sc"] = 0.001
    synth[19][27]["p_ei_max"] = 0.0001
    synth[19][27]["abs_dla_g_max"] = 0.001
    synth[19][27]["abs_dla_m_max"] = 0.001
    sel = select_verified_m7_ctrl7(synth)
    by_m = {x["matched_to"]: x for x in sel["locked_m7_ctrl7"]}
    assert by_m["L30H26"]["head"] != "L30H0" and by_m["L30H26"]["selection_status"] == "AUTO_REPLACED_WITH_QUIETEST_PASS"
    assert by_m["L24H6"]["head"] != "L24H0" and by_m["L24H6"]["selection_status"] == "AUTO_REPLACED_WITH_QUIETEST_PASS"
    assert by_m["L19H8"]["head"] not in ("L19H26", "L19H27") and by_m["L19H8"]["selection_status"] == "AUTO_REPLACED_WITH_QUIETEST_PASS"
    assert by_m["L19H9"]["head"] == "L19H27" and by_m["L19H9"]["selection_status"] == "KEPT_PRIOR_PASS"
    assert by_m["L18H0"]["head"] == "L18H9" and by_m["L18H0"]["selection_status"] == "KEPT_PRIOR_PASS"


def run_self_test() -> None:
    from transformers import AutoTokenizer

    _unit_test_ctrl7_selector_and_schedule()
    w3s_mod.assert_gpu_power_cap_le_300w(300.01)

    ckpt_dir = m7p.default_ckpt_dir()
    kfac_path = ckpt_dir / "kfac_m7_wov7_bigchat_1024.pt"
    s3e4_path = ckpt_dir / "m7_wov7_s101_step1000.pt"
    ref_3e4_p = m7p.default_report_path()
    assert kfac_path.is_file(), f"Missing cached K-FAC: {kfac_path}"
    assert s3e4_path.is_file(), f"Missing saved 3e-4@1000 ckpt: {s3e4_path}"
    assert ref_3e4_p.is_file(), f"Missing committed 3e-4 report: {ref_3e4_p}"
    kfac_sha = old_s2.sha256_file(kfac_path)
    s3e4_sha = old_s2.sha256_file(s3e4_path)
    assert kfac_sha.startswith(EXPECTED_KFAC_SHA_PREFIX), (kfac_sha, EXPECTED_KFAC_SHA_PREFIX)
    assert s3e4_sha == EXPECTED_LR3E4_STEP1000_SHA, (s3e4_sha, EXPECTED_LR3E4_STEP1000_SHA)

    # Verify committed 3e-4 report schema read by run_all()
    ref_3e4 = json.loads(ref_3e4_p.read_text(encoding="utf-8"))
    assert "replies_tok_ids_sha256" in ref_3e4["datasets_and_kfac"]["kd_fresh_gen_stats"]
    for arm_k in ("M7_WOV7_step500", "M7_WOV7_step1000", "ZERO_dQ_L30H26_step1000"):
        assert arm_k in ref_3e4["bf16_evals"] and arm_k in ref_3e4["fp32_stream_kl_evals"], arm_k

    # Verify saved 3e-4@1000 delta shapes & cached K-FAC keys + matrix shapes
    import torch

    dq_3e4 = load_saved_dq_ckpt(s3e4_path, m7p.M7_WOV7_HEADS)
    assert len(dq_3e4) == 7
    kfac_blob = torch.load(kfac_path, map_location="cpu", weights_only=False)
    assert [tuple(int(x) for x in pair) for pair in kfac_blob["heads"]] == list(m7p.M7_WOV7_HEADS)
    assert list(kfac_blob["layers"]) == list(m7p.M7_WOV7_LAYERS)
    for li in m7p.M7_WOV7_LAYERS:
        assert tuple(kfac_blob["A_mix"][li].shape) == (m7g1.MISTRAL_HIDDEN_SIZE, m7g1.MISTRAL_HIDDEN_SIZE)
    for lh in m7p.M7_WOV7_HEADS:
        assert tuple(kfac_blob["G_mix"][lh].shape) == (m7g1.MISTRAL_HEAD_DIM, m7g1.MISTRAL_HEAD_DIM)

    # Verify DIAG_CELLS_8 spans & Free Addition A slices on CPU
    snap = m7g1.mistral_snapshot_dir()
    mtok = AutoTokenizer.from_pretrained(str(snap), local_files_only=True)
    tok_info = m7g1.verify_mistral_tokenizer_hygiene(mtok)
    cpu = m7p.build_all_option_c_cpu_inputs(mtok, tok_info)
    for c in m7g1.DIAG_CELLS_8:
        idxs = cpu["slice_indices"][c]
        assert len(idxs) == 160 and all(cpu["records"][i]["span_pri"] is not None for i in idxs), c
    for c in FA_A_PRI_CELLS:
        assert len(cpu["slice_indices"][c]) == 160, c
    for c in FA_A_RAW_CELLS:
        assert len(cpu["slice_indices"][c]) == 160, c

    rep_path = default_report_path()
    assert "paper" not in rep_path.resolve().parts, "HARD_BLOCK: zero paper/ writes allowed!"
    kv14_mod._assert_no_privacy_leak(Path(__file__).read_text(encoding="utf-8"), "self_script")
    print(
        f"SELF_TEST_OK: Item M7-G2-pilot-lr15 (LR={LR15_PEAK:.1e}->{LR15_PEAK*LR15_COSINE_MIN_MULT:.1e}, mu={LR15_MU}) | "
        f"cached K-FAC sha={kfac_sha[:12]} OK | saved 3e-4@1000 sha={s3e4_sha[:12]} OK | "
        f"DIAG_CELLS_8 spans (1,280/1,280) & 5-bar ctrl selector unit test OK | power cap <= 300 W | privacy clean.",
        flush=True,
    )


# ---------------------------------------------------------------------------
# Main GPU Run (~11-12 min)
# ---------------------------------------------------------------------------
def run_all() -> None:
    import torch
    import torch.nn.functional as F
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
    ckpt_dir = m7p.default_ckpt_dir()
    kfac_path = ckpt_dir / "kfac_m7_wov7_bigchat_1024.pt"
    s3e4_path = ckpt_dir / "m7_wov7_s101_step1000.pt"
    kfac_sha = old_s2.sha256_file(kfac_path)
    s3e4_sha = old_s2.sha256_file(s3e4_path)
    assert kfac_sha.startswith(EXPECTED_KFAC_SHA_PREFIX), (kfac_sha, EXPECTED_KFAC_SHA_PREFIX)
    assert s3e4_sha == EXPECTED_LR3E4_STEP1000_SHA, (s3e4_sha, EXPECTED_LR3E4_STEP1000_SHA)

    # Load cached K-FAC (ZERO rebuild!) and saved 3e-4@1000 delta
    kfac_blob = torch.load(kfac_path, map_location="cpu", weights_only=False)
    A_mix_cpu_f32 = {int(k): v.to(torch.float32) for k, v in kfac_blob["A_mix"].items()}
    G_mix_cpu_f32 = {tuple(int(x) for x in k): v.to(torch.float32) for k, v in kfac_blob["G_mix"].items()}
    A_parts_cpu_f32 = {
        p: {int(k): v.to(torch.float32) for k, v in d.items()} for p, d in kfac_blob["A_parts"].items()
    }
    G_parts_cpu_f32 = {
        p: {tuple(int(x) for x in k): v.to(torch.float32) for k, v in d.items()} for p, d in kfac_blob["G_parts"].items()
    }
    dq_lr3e4_1000 = load_saved_dq_ckpt(s3e4_path, m7p.M7_WOV7_HEADS)

    # Load committed 3e-4 pilot report for exact parity verification & side-by-side comparison block
    ref_3e4_rep_path = m7p.default_report_path()
    assert ref_3e4_rep_path.is_file(), ref_3e4_rep_path
    ref_3e4 = json.loads(ref_3e4_rep_path.read_text(encoding="utf-8"))

    snap = m7g1.mistral_snapshot_dir()
    mtok = AutoTokenizer.from_pretrained(str(snap), local_files_only=True)
    tok_info = m7g1.verify_mistral_tokenizer_hygiene(mtok)

    print("[M7-G2-lr15] Building CPU datasets (Mix A 9,600 + eval suite + chat50 + KD fresh)...", flush=True)
    cpu = m7p.build_all_option_c_cpu_inputs(mtok, tok_info)
    pri_eval_idxs = [i for c in m7p.EVAL_PRI_CELLS for i in cpu["slice_indices"][c]]
    raw_eval_idxs = [i for c in m7p.EVAL_RAW_CELLS for i in cpu["slice_indices"][c]]

    print(f"[M7-G2-lr15] Loading {m7g1.MODEL_ID_MISTRAL} (bf16, sdpa, pwr_cap={pwr_cap:.1f}W)...", flush=True)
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

    # ---- FREE ADDITION B: LIVE 5-BAR M7_CTRL7 AUDIT ON UNTOUCHED MODEL (~15 s) ----
    tb0 = time.time()
    print("[M7-G2-lr15] Free Addition B: Live 5-bar control audit across L18/19/20/21/24/30 (1,280 DIAG items)...", flush=True)
    ctrl7_live_audit = run_live_ctrl7_5bar_audit(lm, W_lm, cpu["records"], cpu["slice_indices"], list(tok_info["d10_tids"]), dev)
    fa_b_sec = round(time.time() - tb0, 2)
    print(
        f"  [FA-B OK in {fa_b_sec:.1f}s] locked_M7_CTRL7={ctrl7_live_audit['locked_m7_ctrl7_heads']} | "
        f"passing_counts={ctrl7_live_audit['passing_counts_by_layer']}",
        flush=True,
    )
    for x in ctrl7_live_audit["locked_m7_ctrl7"]:
        print(
            f"    {x['matched_to']:6s} -> {x['head']:6s} ({x['selection_status']}) | "
            f"wov=({x['wov_lk']:+.4f}/{x['wov_tb']:+.4f}/{x['wov_sc']:+.4f}) p_ei={x['p_ei_max']:.5f} "
            f"|dla_g|={x['abs_dla_g_max']:.4f} |dla_m|={x['abs_dla_m_max']:.4f}",
            flush=True,
        )

    # ---- FREE ADDITION A (PART 1 — FAIL-FAST BEFORE TRAINING!): 7-HEAD ZERO_dQ ON SAVED 3e-4@1000 ----
    ta0 = time.time()
    print("[M7-G2-lr15] Free Addition A (Part 1, fail-fast): 7-head ZERO_dQ on saved 3e-4@1000...", flush=True)
    fa_a_3e4 = run_free_addition_a_7head_screen(
        lm, W_lm, orig_q_slices, dq_lr3e4_1000, cpu["records"], cpu["slice_indices"], tok_info, dev, label="lr3e4_step1000"
    )
    ref_kp = ref_3e4["bf16_evals"]["M7_WOV7_step1000"]["key_cells_pri"]
    ref_kr = ref_3e4["bf16_evals"]["M7_WOV7_step1000"]["key_cells_raw"]
    ref_no30_kp = ref_3e4["bf16_evals"]["ZERO_dQ_L30H26_step1000"]["key_cells_pri"]
    fa_a_3e4_parity = {
        "diff_full_pri_V_S3": round(fa_a_3e4["FULL"]["pri:V:S3_scope_return"] - float(ref_kp["V:S3_scope_return"]), 5),
        "diff_full_raw_V_S3": round(fa_a_3e4["FULL"]["raw:V:S3_scope_return"] - float(ref_kr["V:S3_scope_return"]), 5),
        "diff_full_pri_V_T1": round(fa_a_3e4["FULL"]["pri:V:T1_table_near"] - float(ref_kp["V:T1_table_near"]), 5),
        "diff_zero_L30H26_pri_V_S3": round(
            fa_a_3e4["single_head_zero_dq"]["ZERO_dQ_L30H26"]["acc"]["pri:V:S3_scope_return"] - float(ref_no30_kp["V:S3_scope_return"]), 5
        ),
        "diff_zero_L30H26_pri_V_T1": round(
            fa_a_3e4["single_head_zero_dq"]["ZERO_dQ_L30H26"]["acc"]["pri:V:T1_table_near"] - float(ref_no30_kp["V:T1_table_near"]), 5
        ),
    }
    fa_a_3e4["parity_vs_committed_7a00847"] = fa_a_3e4_parity
    for pk, pv in fa_a_3e4_parity.items():
        assert abs(pv) <= 0.013, f"FA-A saved 3e-4@1000 parity mismatch {pk}={pv} (> 2/160)"
    # Verify exact untouched restoration before chat50/KD generation & training!
    for (li, hi), orig_s in orig_q_slices.items():
        cur_s = lm.layers[li].self_attn.q_proj.weight.detach()[hi * hd : (hi + 1) * hd, :].cpu()
        assert torch.equal(cur_s, orig_s), f"Pre-train restore mismatch at L{li}H{hi}"
    fa_a_p1_sec = time.time() - ta0
    print(f"  [FA-A Part 1 OK in {fa_a_p1_sec:.1f}s] parity_vs_7a00847={fa_a_3e4_parity}", flush=True)

    # ---- UNTOUCHED CHAT50 & KD FRESH GREEDY REFS (Verify exact SHAs against 7a00847!) ----
    tg0 = time.time()
    print("[M7-G2-lr15] Generating untouched greedy 48-tok refs (chat50 & KD fresh, verifying SHA parity)...", flush=True)
    chat50_reps, chat50_rep_sha, chat50_gen_stats = m7p.batch_greedy_generate_mistral(model, cpu["chat50_ids"], 48, 10, dev)
    assert chat50_rep_sha == m7p.EXPECTED_M7_CHAT50_SHA, (chat50_rep_sha, m7p.EXPECTED_M7_CHAT50_SHA)
    kd_reps, kd_rep_sha, kd_gen_stats = m7p.batch_greedy_generate_mistral(model, cpu["kd_fresh_ids"], 48, 20, dev)
    exp_kd_sha = ref_3e4["datasets_and_kfac"]["kd_fresh_gen_stats"]["replies_tok_ids_sha256"]
    assert kd_rep_sha == exp_kd_sha, (kd_rep_sha, exp_kd_sha)
    chat50_full = [p + r for p, r in zip(cpu["chat50_ids"], chat50_reps)]
    chat50_plens = [len(p) for p in cpu["chat50_ids"]]
    kd_full = [p + r for p, r in zip(cpu["kd_fresh_ids"], kd_reps)]
    kd_plens = [len(p) for p in cpu["kd_fresh_ids"]]
    print(f"  [GEN OK in {time.time()-tg0:.1f}s] chat50={chat50_rep_sha[:12]} KD={kd_rep_sha[:12]} (exact 7a00847 match!)", flush=True)

    # ---- TRAIN s101 AT LR = 1.5e-4 (cosine -> 1.5e-5, mu = 2000, cached K-FAC b6492f6d9e99) ----
    print(
        f"[M7-G2-lr15] Training s{m7p.PILOT_SEED} on M7_WOV7 (lr={LR15_PEAK:.1e}->{LR15_PEAK*LR15_COSINE_MIN_MULT:.1e}, "
        f"mu={LR15_MU}, {LR15_STEPS} steps, cached K-FAC {kfac_sha[:12]})...",
        flush=True,
    )
    A_mix_gpu = {li: A_mix_cpu_f32[li].to(dev) for li in m7p.M7_WOV7_LAYERS}
    G_mix_gpu = {lh: G_mix_cpu_f32[lh].to(dev) for lh in m7p.M7_WOV7_HEADS}

    tr_ids = cpu["tr_ids"]
    tr_ans = cpu["tr_ans"]
    n_tr = len(tr_ids)
    torch.manual_seed(m7p.SEED_M7_TRAIN_S101)
    rng = np.random.default_rng(m7p.SEED_M7_TRAIN_S101)
    lk_perm = rng.permutation(n_tr)
    lk_ptr = 0

    train_hist: list[dict[str, Any]] = []
    dq_step500: dict[tuple[int, int], Any] = {}
    dq_step1000: dict[tuple[int, int], Any] = {}
    t_tr0 = time.time()
    torch.cuda.reset_peak_memory_stats(dev)

    with m7p.sparse_mistral_qrow_patch(lm, m7p.M7_WOV7_HEADS, dev) as sp:
        assert sum(int(p.numel()) for p in sp["params"]) == m7p.EXPECTED_M7_WOV7_PARAMS

        # Pre-train zero-delta & gradient-checkpointing parity gates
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

        opt = torch.optim.AdamW(sp["params"], lr=LR15_PEAK, weight_decay=m7p.PILOT_WEIGHT_DECAY)
        for step in range(1, LR15_STEPS + 1):
            cur_lr = cosine_lr_custom(step, LR15_STEPS, LR15_PEAK, LR15_WARMUP, LR15_COSINE_MIN_MULT)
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
            for lh in m7p.M7_WOV7_HEADS:
                fpen = fpen + m7p.kfac_quad_penalty(sp["dq"][lh], G_mix_gpu[lh], A_mix_gpu[lh[0]])
            fpen_pre = float(fpen.item())
            (LR15_MU * fpen).backward()
            del fpen

            gnorm = float(torch.nn.utils.clip_grad_norm_(sp["params"], m7p.PILOT_GRAD_CLIP).item())
            assert math.isfinite(s_ce) and math.isfinite(fpen_pre) and math.isfinite(gnorm)
            opt.step()

            if step in m7p.PILOT_LOG_STEPS:
                dq_cur_cpu = {lh: sp["dq"][lh].detach().to(torch.float32).cpu().clone() for lh in m7p.M7_WOV7_HEADS}
                bd = m7p.eval_kfac_breakdown(dq_cur_cpu, A_mix_cpu_f32, G_mix_cpu_f32, A_parts_cpu_f32, G_parts_cpu_f32, m7p.M7_WOV7_HEADS)
                train_hist.append(
                    {
                        "step": step,
                        "lr": round(cur_lr, 7),
                        "loss_ce": round(s_ce, 5),
                        "fpen_pre": float(f"{fpen_pre:.6e}"),
                        "mu_times_fpen_pre": round(LR15_MU * fpen_pre, 5),
                        "grad_norm": round(gnorm, 4),
                        "breakdown_post": bd,
                    }
                )
                print(
                    f"  [step {step:4d}/{LR15_STEPS}] lr={cur_lr:.2e} ce={s_ce:.4f} mu*fp={LR15_MU*fpen_pre:.4f} "
                    f"fp(mix={bd['fpen_mixed_total']:.2e} xs={bd['fpen_by_part_raw']['xstruct']:.2e} "
                    f"wt2={bd['fpen_by_part_raw']['wt2']:.2e} ch={bd['fpen_by_part_raw']['chat']:.2e}) "
                    f"||dQ||={bd['delta_l2']:.3f} L30H26={bd['per_head_l2']['L30H26']:.3f} gnorm={gnorm:.2f}",
                    flush=True,
                )
            if step == LR15_EARLY_STEP:
                dq_step500 = {lh: sp["dq"][lh].detach().to(torch.float32).cpu().clone() for lh in m7p.M7_WOV7_HEADS}
                old_s2.atomic_torch_save(
                    ckpt_dir / "m7_wov7_s101_lr15_step500.pt",
                    {"dq": {f"{l}:{h}": v for (l, h), v in dq_step500.items()}, "heads": [[l, h] for l, h in m7p.M7_WOV7_HEADS], "step": 500, "seed": m7p.PILOT_SEED, "lr": LR15_PEAK},
                )
            if step == LR15_STEPS:
                dq_step1000 = {lh: sp["dq"][lh].detach().to(torch.float32).cpu().clone() for lh in m7p.M7_WOV7_HEADS}
                old_s2.atomic_torch_save(
                    ckpt_dir / "m7_wov7_s101_lr15_step1000.pt",
                    {"dq": {f"{l}:{h}": v for (l, h), v in dq_step1000.items()}, "heads": [[l, h] for l, h in m7p.M7_WOV7_HEADS], "step": 1000, "seed": m7p.PILOT_SEED, "lr": LR15_PEAK},
                )

    train_peak_vram_gb = round(float(torch.cuda.max_memory_allocated(dev) / (1024.0**3)), 2)
    train_sec = round(time.time() - t_tr0, 2)
    del sp, opt, A_mix_gpu, G_mix_gpu, kfac_blob, A_mix_cpu_f32, G_mix_cpu_f32, A_parts_cpu_f32, G_parts_cpu_f32
    gc.collect()
    torch.cuda.empty_cache()
    print(f"  [Train OK in {train_sec:.1f}s] peak_train_vram={train_peak_vram_gb:.2f} GB", flush=True)

    # ---- PHASE A (bf16): FULL EVAL OF LR=1.5e-4 @500 & @1000 ----
    arms_dq = {
        "M7_WOV7_lr15_step500": dq_step500,
        "M7_WOV7_lr15_step1000": dq_step1000,
    }
    bf16_evals: dict[str, Any] = {}
    for aname, dq_map in arms_dq.items():
        te0 = time.time()
        m7p.apply_or_restore_mistral_q_deltas(lm, orig_q_slices, dq_map)
        ev = m7p.eval_bf16_checkpoint_full(
            model, lm, W_lm, cpu["records"], pri_eval_idxs, raw_eval_idxs,
            cpu["wt2_eval_raw"], cpu["wt2_eval_bos"], cpu["chat50_ids"], chat50_reps, tok_info, dev,
        )
        bf16_evals[aname] = ev
        kp = ev["key_cells_pri"]
        kr = ev["key_cells_raw"]
        print(
            f"  [Eval {aname:22s} {time.time()-te0:4.1f}s] WEAK8={ev['pri_aggregates']['WEAK8_top1']:.4f} "
            f"(raw={ev['raw_aggregates']['WEAK8_top1']:.4f}) tbl2={ev['pri_aggregates']['table_rows_2_top1']:.4f} "
            f"(nr={kp['s3a:table_rows_not_recent']:.4f} rec={kp['s3a:table_rows_recent']:.4f}) sv1={kp['scope_V1:py_nocmt']:.4f} | "
            f"V7={ev['pri_aggregates']['V_ALL_7_top1']:.4f} T1={kp['V:T1_table_near']:.4f} T2={kp['V:T2_table_markdown']:.4f} "
            f"S1={kp['V:S1_scope_shapes']:.4f} S3={kp['V:S3_scope_return']:.3f}/{kr['V:S3_scope_return']:.3f} | "
            f"acB={kp['c2:alias_chain:B']:.4f} incA={kp['c2:compute_inc:A']:.4f} | "
            f"id48={ev['bf16_greedy_chat50']['id48_rate']:.3f} wt2={ev['wt2_fp32_nll_raw']:.5f}",
            flush=True,
        )

    # ---- FREE ADDITION A (PART 2): 7-HEAD SINGLE-HEAD ZERO_dQ SCREEN ON NEW 1.5e-4@1000 ----
    ta1 = time.time()
    print("[M7-G2-lr15] Free Addition A (Part 2): 7-head ZERO_dQ attribution on new 1.5e-4@1000...", flush=True)
    fa_a_15 = run_free_addition_a_7head_screen(
        lm, W_lm, orig_q_slices, dq_step1000, cpu["records"], cpu["slice_indices"], tok_info, dev, label="lr15_step1000"
    )
    fa_a_sec = round(fa_a_p1_sec + (time.time() - ta1), 2)
    print(f"  [FA-A Part 2 OK | total FA-A={fa_a_sec:.1f}s]", flush=True)

    # Verify exact restoration of untouched weights before Phase B fp32 streaming
    m7p.apply_or_restore_mistral_q_deltas(lm, orig_q_slices, None)
    for (li, hi), orig_s in orig_q_slices.items():
        cur_s = lm.layers[li].self_attn.q_proj.weight.detach()[hi * hd : (hi + 1) * hd, :].cpu()
        assert torch.equal(cur_s, orig_s), f"Restore mismatch at L{li}H{hi}"

    # ---- PHASE B (Layer-Streaming Exact IEEE fp32 KL on chat50 & KD fresh) ----
    print("[M7-G2-lr15] Phase B: Layer-streaming exact IEEE fp32 KL on chat50 & KD fresh...", flush=True)
    tf0 = time.time()
    del W_lm
    model.to("cpu")
    lm_cpu = model.model
    W_lm_cpu = model.lm_head.weight.detach().cpu()
    gc.collect()
    torch.cuda.empty_cache()

    ctx_c50 = m7p.build_fp32_stream_context(lm_cpu, chat50_full, chat50_plens, m7p.START_LAYER_M7, dev, batch_size=10)
    ctx_kd = m7p.build_fp32_stream_context(lm_cpu, kd_full, kd_plens, m7p.START_LAYER_M7, dev, batch_size=10)
    zc_c50 = m7p.eval_fp32_stream_kl(lm_cpu, W_lm_cpu, ctx_c50, None, dev)
    assert zc_c50["kl_full_32"] == 0.0 and zc_c50["tf_id48_identical_rate"] == 1.0, zc_c50

    fp32_kl_results: dict[str, Any] = {"ZERO_CONTROL_chat50": zc_c50}
    for aname, dq_map in arms_dq.items():
        r_c50 = m7p.eval_fp32_stream_kl(lm_cpu, W_lm_cpu, ctx_c50, dq_map, dev)
        r_kd = m7p.eval_fp32_stream_kl(lm_cpu, W_lm_cpu, ctx_kd, dq_map, dev)
        fp32_kl_results[aname] = {"chat50_fp32": r_c50, "kd_fresh_fp32": r_kd}
        print(
            f"  [fp32 KL {aname:22s}] chat50_kl32={r_c50['kl_full_32']:.3e} (kl48={r_c50['kl_full_48']:.3e}, tf_id48={r_c50['tf_id48_identical_rate']:.3f}) | "
            f"kd_fresh_kl32={r_kd['kl_full_32']:.3e}",
            flush=True,
        )
    fp32_sec = round(time.time() - tf0, 2)

    del model, lm, lm_cpu, W_lm_cpu, ctx_c50, ctx_kd
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.synchronize()
    post_vram_mb = round(float(torch.cuda.memory_allocated(dev) / (1024.0 * 1024.0)), 2)
    assert post_vram_mb < 128.0, f"Post-unload VRAM leak: {post_vram_mb} MB"

    # Build compact side-by-side comparison vs committed 3e-4 pilot (7a00847)
    def _snap(ev: dict[str, Any], fp: dict[str, Any]) -> dict[str, Any]:
        kp = ev["key_cells_pri"]
        kr = ev["key_cells_raw"]
        return {
            "WEAK8_pri": ev["pri_aggregates"]["WEAK8_top1"],
            "WEAK8_raw": ev["raw_aggregates"]["WEAK8_top1"],
            "table_rows_2_pri": ev["pri_aggregates"]["table_rows_2_top1"],
            "table_rows_not_recent_pri": kp["s3a:table_rows_not_recent"],
            "table_rows_recent_pri": kp["s3a:table_rows_recent"],
            "scope_V1_pri": kp["scope_V1:py_nocmt"],
            "V_ALL_7_pri": ev["pri_aggregates"]["V_ALL_7_top1"],
            "V_T1_T2_pri": ev["pri_aggregates"]["V_T1_T2_top1"],
            "V_T1_pri": kp["V:T1_table_near"],
            "V_T2_pri": kp["V:T2_table_markdown"],
            "V_S1_pri": kp["V:S1_scope_shapes"],
            "V_S2_global_pri": kp["V:S2_global"],
            "V_S2_no_global_pri": kp["V:S2_no_global"],
            "V_S3_pri": kp["V:S3_scope_return"],
            "V_S3_raw": kr["V:S3_scope_return"],
            "alias_chain_B": kp["c2:alias_chain:B"],
            "compute_inc_A": kp["c2:compute_inc:A"],
            "wt2_fp32_raw": ev["wt2_fp32_nll_raw"],
            "bf16_id48": ev["bf16_greedy_chat50"]["id48_rate"],
            "bf16_tok_match": ev["bf16_greedy_chat50"]["tok_match_rate"],
            "chat50_fp32_kl32": fp["chat50_fp32"]["kl_full_32"],
            "chat50_fp32_tf_id48": fp["chat50_fp32"]["tf_id48_identical_rate"],
            "kd_fresh_fp32_kl32": fp["kd_fresh_fp32"]["kl_full_32"],
        }

    side_by_side = {
        "lr3e4_step500": _snap(ref_3e4["bf16_evals"]["M7_WOV7_step500"], ref_3e4["fp32_stream_kl_evals"]["M7_WOV7_step500"]),
        "lr3e4_step1000": _snap(ref_3e4["bf16_evals"]["M7_WOV7_step1000"], ref_3e4["fp32_stream_kl_evals"]["M7_WOV7_step1000"]),
        "lr15_step500": _snap(bf16_evals["M7_WOV7_lr15_step500"], fp32_kl_results["M7_WOV7_lr15_step500"]),
        "lr15_step1000": _snap(bf16_evals["M7_WOV7_lr15_step1000"], fp32_kl_results["M7_WOV7_lr15_step1000"]),
    }

    elapsed = round(time.time() - t0, 2)
    report: dict[str, Any] = {
        "status": "COMPLETE",
        "schema_version": "item_m7_g2_pilot_lr15_v1",
        "experiment": "item_m7_g2_pilot_lr15_and_fa_ab",
        "model_id": m7g1.MODEL_ID_MISTRAL,
        "model_revision": m7g1.EXPECTED_REV_MISTRAL,
        "zero_text_stored": True,
        "allow_tf32": False,
        "gpu_power_cap_watts_verified": pwr_cap,
        "heads_wov7": [f"L{l}H{h}" for l, h in m7p.M7_WOV7_HEADS],
        "reused_kfac_sha256": kfac_sha,
        "reused_lr3e4_step1000_sha256": s3e4_sha,
        "hyperparameters": {
            "seed": m7p.PILOT_SEED,
            "rng_seed": m7p.SEED_M7_TRAIN_S101,
            "steps": LR15_STEPS,
            "early_step": LR15_EARLY_STEP,
            "lr": LR15_PEAK,
            "warmup_steps": LR15_WARMUP,
            "cosine_min_mult": LR15_COSINE_MIN_MULT,
            "mu_kfac_summed": LR15_MU,
            "weight_decay": m7p.PILOT_WEIGHT_DECAY,
            "grad_accum": m7p.PILOT_GRAD_ACCUM,
            "lookup_mb": m7p.PILOT_LOOKUP_MB,
            "grad_clip": m7p.PILOT_GRAD_CLIP,
        },
        "free_addition_b_live_ctrl7_5bar_audit": ctrl7_live_audit,
        "free_addition_b_elapsed_sec": fa_b_sec,
        "training_calibration_s101_lr15": {
            "pre_train_zero_delta_diff": 0.0,
            "pre_train_grad_ckpt_max_diff": float(f"{max_gdiff:.4e}"),
            "train_peak_vram_gb": train_peak_vram_gb,
            "train_elapsed_sec": train_sec,
            "step500_ckpt_sha256": old_s2.sha256_file(ckpt_dir / "m7_wov7_s101_lr15_step500.pt"),
            "step1000_ckpt_sha256": old_s2.sha256_file(ckpt_dir / "m7_wov7_s101_lr15_step1000.pt"),
            "history": train_hist,
        },
        "bf16_evals": bf16_evals,
        "free_addition_a_7head_zero_dq": {
            "lr3e4_step1000": fa_a_3e4,
            "lr15_step1000": fa_a_15,
            "elapsed_sec": fa_a_sec,
        },
        "fp32_stream_kl_evals": fp32_kl_results,
        "fp32_stream_elapsed_sec": fp32_sec,
        "side_by_side_lr3e4_vs_lr15": side_by_side,
        "post_unload_vram_mb": post_vram_mb,
        "elapsed_sec": elapsed,
        "script_sha256": old_s2.sha256_file(Path(__file__)),
    }

    txt = json.dumps(report, indent=2, sort_keys=False, allow_nan=False)
    kv14_mod._assert_no_privacy_leak(txt, "m7_g2_pilot_lr15_report_json")
    rep_path.write_text(txt + "\n", encoding="utf-8")
    rep_sha = old_s2.sha256_file(rep_path)
    print(
        f"[M7-G2-lr15] DONE in {elapsed:.1f}s | train={train_sec:.1f}s ({train_peak_vram_gb:.2f} GB) | "
        f"post_vram={post_vram_mb:.2f} MB | report={rep_path.name} ({len(txt)} B, sha={rep_sha[:12]})",
        flush=True,
    )


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Item M7-G2-pilot-lr15: s101 LR=1.5e-4 check + Free Additions A & B.")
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
