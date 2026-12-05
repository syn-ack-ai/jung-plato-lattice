#!/usr/bin/env python3
"""Exploratory Item 165: Shape Capture v2 — Stage A Second Pass (AMENDED BEFORE RUNNING per
Referee Note 2026-12-02 07:25 PT Section 6; Base Models Only, bf16 CUDA on partb1 96GB,
Pre-Committed Strictly Before Running, NO Student Training).

Note on precision vs. mouse project (`18:15 PT Point 2.4`):
  All 4 teachers in Item 165 Second Pass run in `bfloat16` CUDA (`partb1` Blackwell G4 96GB);
  the author's mouse project used 4-bit MLX teachers.

Teachers (`SECOND_PASS_TEACHERS`, 4 base models, reading teacher = `gemma4_31b_base` 5,376-D):
  - `gemma4_31b_base` (`google/gemma-4-31B`, 5,376-D) — accepts optional `preloaded_gemma=(model, tok, rev_sha)`
    so `partb1` shares the single 62.55 GB bf16 load with Item 164 Step 1 Redo (`07:25 PT Section 5`).
  - `llama31_8b_base` (`meta-llama/Llama-3.1-8B`, 4,096-D)
  - `mistral7b_base` (`mistralai/Mistral-7B-v0.3`, 4,096-D)
  - `qwen3_8b_base` (`Qwen/Qwen3-8B-Base`, 4,096-D)

Exact Rows Computed (`07:25 PT Section 6` + `18:15 PT Point 2.2`):
  - Row 1: `Gemma-31B` whole (5x-median capped + uncapped check + fit-sample check).
  - Row 1p: `Gemma-31B` held-out deviation shrunk to 1/4 orthogonal to first narrow teacher's image.
  - Row 2: `Gemma-31B` PCA-256 on clean fit rows.
  - Registered Rotation Rows (kept beside ridge rows per Section 6):
      * Row 3a: plain equal-weight 10-round rectangular Procrustes GPA (4 teachers).
      * Row 3b: coverage-normalized 10-round rectangular Procrustes GPA (`18:15 PT Pt 2.2`).
  - Per-Teacher Ridge Linear Map Rows (primary combined rows per Section 6, exact `3d` rule):
      * Each narrow teacher alone through its ridge linear map into `Gemma-31B`'s 5,376-D frame
        (`rel_lam` chosen per teacher on an 80/20 fit-passage split, refitted on all clean fit rows).
      * Row 3d: equal-weight 4-teacher ridge combination + per-passage win count vs. Row 1 + 95% CI.
      * Row 3e_ridge: convex Gemma-weighted 4-teacher ridge combination (shares chosen strictly on
        the 20% fit-validation split) + per-passage win count vs. Row 1 + 95% CI.
  - Rows 4 & 5: variance squeeze (`k in {384, 1024, 2560}`) and KL-fitted linear codec
    (`noise=0.5`, eval `0.0/0.25/0.5`, saves `codec_second_ridge_k384.npz` outside git) built on
    **Row 3d (per-teacher ridge equal-weight)** per Section 6 (`"use per-teacher ridge maps (as 3d)
    for every combined row"`).
  - Row 7 + Fitted Forecast Mixture (`mouse project entry 30b`, Section 6):
      * Plain equal-weight 1/4 probability ensemble on exact-boundary shared-piece positions beside
        Gemma alone (`Row 1`), `Row 3a`, `Row 3b`, `Row 3d`, and `Row 3e_ridge` (both full-vocab and
        shared-vocab renormalized).
      * Fitted forecast mixture: convex shares `w = (w_gemma, w_llama, w_mistral, w_qwen)` (`w >= 0,
        sum w = 1`) minimizing exact NLL strictly on **ALL fit-passage** exact-boundary shared-piece
        positions (both full-vocab primary and shared-vocab renormalized secondary), evaluated unchanged
        on held-out exact-boundary shared-piece positions beside Gemma alone, reporting exact shares,
        per-passage win counts, and paired 95% bootstrap CI.

LOCKED READINGS:
  - Reading 1 (registered rotation 3b & ridge 3d): `"the combined shape is at least as good as one teacher"`
    if combined <= Row 1.
  - Reading 2 (Rows 4 & 5 on ridge 3d): `"the fitted code beats the squeeze"` if Row 5 < Row 4 - 0.10 at
    the same k AND `(heldout_loss - fit_loss) < 0.30`.
  - Reading 30b (Section 6, verbatim): **`"a fitted forecast mixture beats Gemma alone"`** if the fitted
    forecast mixture is below Gemma alone on held-out exact-boundary shared-piece positions with a
    per-passage paired 95% CI strictly clear of 0 (`hi < 0`).
  - Stage B is NEVER opened automatically (`stageB_auto_opened: false`).
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import run_exploratory_item165_shape_capture_v2_stageA_cuda as I165A
import run_exploratory_item165_stageA_companions_3cde_cuda as I165C

TEACHERS = I165A.SECOND_PASS_TEACHERS  # (gemma4_31b, llama31_8b, mistral7b, qwen3_8b)
READ_KEY = "gemma4_31b_base"
READ_HF = "google/gemma-4-31B"
FIT_VAL_SEED = I165C.FIT_VAL_SEED
FIT_VAL_FRAC = I165C.FIT_VAL_FRAC
RIDGE_REL_GRID = (1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1, 3e-1, 1.0, 3.0, 10.0)


def _sha256_file(p: Path) -> str:
    return I165A._sha256_file(p)


def _det_seed(tag: str) -> int:
    return I165A._det_seed(tag)


def fit_convex_forecast_mixture_em(P_fit: np.ndarray, max_iter: int = 400, tol: float = 1e-9) -> tuple[np.ndarray, float]:
    """Exact globally-optimal EM / multiplicative-weights solver for convex mixture NLL:
       min_{w >= 0, sum w = 1}  -mean_i log( sum_k w_k P_fit[k, i] ).
    Since -log(w^T p_i) is convex in w on the probability simplex, EM is guaranteed to decrease
    NLL monotonically to the unique global optimum with zero step-size tuning."""
    P = np.clip(np.asarray(P_fit, dtype=np.float64), 1e-15, 1.0)  # [K, N]
    K, N = P.shape
    w = np.full(K, 1.0 / float(K), dtype=np.float64)
    prev_nll = float("inf")
    for _ in range(max_iter):
        mix = w @ P  # [N]
        mix = np.maximum(mix, 1e-30)
        nll = float(-np.log(mix).mean())
        if prev_nll - nll < tol:
            prev_nll = nll
            break
        prev_nll = nll
        # EM responsibility update: w_new[k] = mean_i (w[k] * P[k, i] / mix[i])
        inv_mix = 1.0 / mix
        w_new = w * (P @ inv_mix) / float(N)
        w_new = np.maximum(w_new, 0.0)
        w = w_new / float(w_new.sum())
    mix_f = np.maximum(w @ P, 1e-30)
    final_nll = float(-np.log(mix_f).mean())
    return w, final_nll


def eval_forecast_mixture_vs_gemma(
    w: np.ndarray,
    P_held: np.ndarray,
    held_pass_ids: np.ndarray,
    gemma_idx: int,
    tag: str,
) -> dict:
    """Evaluate fixed convex mixture `w` vs Gemma alone on held-out exact-boundary shared-piece positions,
    computing both token-level NLL and paired per-passage win counts + 10,000-rep bootstrap 95% CI."""
    P = np.clip(np.asarray(P_held, dtype=np.float64), 1e-15, 1.0)  # [K, N]
    mix_p = np.maximum(w @ P, 1e-30)
    gem_p = np.maximum(P[gemma_idx], 1e-30)
    nll_mix_tok = -np.log(mix_p)
    nll_gem_tok = -np.log(gem_p)

    # Aggregate strictly by passage (every held-out passage with >= 1 exact-boundary shared token)
    uniq_p = np.unique(held_pass_ids)
    p_mix = np.empty(len(uniq_p), dtype=np.float64)
    p_gem = np.empty(len(uniq_p), dtype=np.float64)
    for idx_u, pid in enumerate(uniq_p):
        m = (held_pass_ids == pid)
        p_mix[idx_u] = float(nll_mix_tok[m].mean())
        p_gem[idx_u] = float(nll_gem_tok[m].mean())
    diff = p_mix - p_gem
    rng = np.random.default_rng(_det_seed(f"165_2nd_mix30b|{tag}"))
    b_idx = rng.integers(0, len(diff), size=(10000, len(diff)))
    bm = diff[b_idx].mean(axis=1)
    lo, hi = float(np.quantile(bm, 0.025)), float(np.quantile(bm, 0.975))

    tok_mix = float(nll_mix_tok.mean())
    tok_gem = float(nll_gem_tok.mean())
    beats = bool((tok_mix < tok_gem) and (hi < 0.0))
    return {
        "n_held_positions": int(P.shape[1]),
        "n_held_passages_with_positions": int(len(uniq_p)),
        "mixture_heldout_nll": round(tok_mix, 5),
        "gemma_alone_same_pos_heldout_nll": round(tok_gem, 5),
        "token_diff_mix_minus_gemma": round(tok_mix - tok_gem, 5),
        "mixture_wins_lower_loss": int((p_mix < p_gem).sum()),
        "gemma_wins_lower_loss": int((p_gem < p_mix).sum()),
        "ties": int((p_mix == p_gem).sum()),
        "mixture_win_share": round(float((p_mix < p_gem).mean()), 5),
        "passage_mean_diff_mix_minus_gemma": round(float(diff.mean()), 5),
        "passage_diff_ci95": [round(lo, 5), round(hi, 5)],
        "beats_gemma_clear_of_zero": beats,
        "locked_reading_30b": (
            "a fitted forecast mixture beats Gemma alone"
            if beats
            else "fitted forecast mixture did not beat Gemma alone"
        ),
    }


def _optimize_4teacher_simplex_on_fit_val(
    views_val: list[np.ndarray],
    mu_g: np.ndarray,
    y_v: np.ndarray,
    W_t: torch.Tensor,
    b_t: torch.Tensor | None,
    dev: torch.device,
) -> tuple[tuple[float, float, float, float], float]:
    """Choose convex weights (w_gemma, w_llama, w_mistral, w_qwen) strictly on `fit_val` next-token NLL."""
    rng = np.random.default_rng(FIT_VAL_SEED + 77)
    n_v = len(y_v)
    sub_idx = np.sort(rng.choice(n_v, size=min(25000, n_v), replace=False))
    devs_sub = [(V[sub_idx] - mu_g).astype(np.float32) for V in views_val]
    y_sub = y_v[sub_idx]

    def _score_sub(ws: tuple[float, float, float, float]) -> float:
        H = mu_g + ws[0] * devs_sub[0] + ws[1] * devs_sub[1] + ws[2] * devs_sub[2] + ws[3] * devs_sub[3]
        loss, _ = I165A._eval_nll_through_head(H, y_sub, W_t, b_t, dev, batch_size=256)
        return float(loss)

    # Coarse grid over 4-simplex (step 0.10 -> 286 points? Use step 0.20 = 56 points, then coordinate refine!)
    best_loss = 1e9
    best_w = (1.0, 0.0, 0.0, 0.0)
    grid = (0.0, 0.2, 0.4, 0.6, 0.8, 1.0)
    for wg in grid:
        rem1 = round(1.0 - wg, 4)
        for wl in grid:
            if wl > rem1 + 1e-6:
                continue
            rem2 = round(rem1 - wl, 4)
            for wm in grid:
                if wm > rem2 + 1e-6:
                    continue
                wq = round(max(0.0, rem2 - wm), 4)
                ws = (wg, wl, wm, wq)
                loss = _score_sub(ws)
                if loss < best_loss:
                    best_loss = loss
                    best_w = ws

    # Two rounds of coordinate simplex refinement (delta=0.10, then delta=0.04)
    for delta in (0.10, 0.04):
        improved = True
        while improved:
            improved = False
            cur = list(best_w)
            for i in range(4):
                for j in range(4):
                    if i == j or cur[j] < delta - 1e-9:
                        continue
                    cand = list(cur)
                    cand[i] = round(cand[i] + delta, 4)
                    cand[j] = round(max(0.0, cand[j] - delta), 4)
                    s = sum(cand)
                    cand = [round(x / s, 4) for x in cand]
                    loss = _score_sub(tuple(cand))
                    if loss + 1e-5 < best_loss:
                        best_loss = loss
                        best_w = tuple(cand)
                        improved = True

    # Score final weights on ALL fit_val rows
    H_all = mu_g + best_w[0] * (views_val[0] - mu_g) + best_w[1] * (views_val[1] - mu_g) + best_w[2] * (views_val[2] - mu_g) + best_w[3] * (views_val[3] - mu_g)
    full_val_loss, _ = I165A._eval_nll_through_head(H_all.astype(np.float32), y_v, W_t, b_t, dev, batch_size=256)
    return best_w, float(full_val_loss)


def _self_test_cpu() -> None:
    rng = np.random.default_rng(16530)
    # 1) Test convex EM forecast mixture recovers true dominating mixture and beats teacher 0
    K, N = 4, 2000
    P_fit = rng.uniform(0.05, 0.9, size=(K, N))
    P_fit[0] *= 0.65
    P_fit[3] = np.clip(P_fit[3] * 1.1, 1e-3, 1.0)
    w, nll_fit = fit_convex_forecast_mixture_em(P_fit)
    assert abs(float(w.sum()) - 1.0) < 1e-8 and np.all(w >= -1e-12)
    eq_nll = float(-np.log(P_fit.mean(axis=0)).mean())
    assert nll_fit <= eq_nll + 1e-7, f"EM NLL {nll_fit} > equal {eq_nll}"
    P_held = rng.uniform(0.05, 0.9, size=(K, 500))
    P_held[0] *= 0.65
    P_held[3] = np.clip(P_held[3] * 1.1, 1e-3, 1.0)
    pids = np.repeat(np.arange(50), 10)
    ev = eval_forecast_mixture_vs_gemma(w, P_held, pids, gemma_idx=0, tag="selftest")
    assert ev["locked_reading_30b"] == "a fitted forecast mixture beats Gemma alone"
    assert ev["beats_gemma_clear_of_zero"] is True
    # Also verify null case when Gemma dominates every token
    P_dom = np.tile(np.array([[0.9], [0.1], [0.1], [0.1]]), (1, 500))
    ev_null = eval_forecast_mixture_vs_gemma(np.array([1.0, 0.0, 0.0, 0.0]), P_dom, pids, gemma_idx=0, tag="selftest_null")
    assert ev_null["locked_reading_30b"] == "fitted forecast mixture did not beat Gemma alone"
    print(f"ITEM165_SECOND_PASS_CPU_SELF_TEST_OK w={[round(float(x), 3) for x in w]} nll_fit={nll_fit:.4f}")


def run_second_pass_core(
    segs_json: Path,
    work_dir: Path,
    out_json: Path,
    batch_size: int = 8,
    codec_steps: int = I165A.CODEC_STEPS,
    preloaded_gemma_box: list | None = None,
) -> dict:
    """Execute Section-6-amended Item 165 Stage A Second Pass; accepts optional mutable
    `preloaded_gemma_box=[model, tok, rev_sha]` (cleared upon extraction so all 62.5 GB VRAM is freed!)."""
    t_all = time.time()
    dev = torch.device("cuda")
    gpu_name = torch.cuda.get_device_name(0)
    gpu_mem_gb = round(torch.cuda.get_device_properties(0).total_memory / (1024 ** 3), 2)
    print(f"[ITEM165_2ND] gpu='{gpu_name}' ({gpu_mem_gb} GB) | script_sha={_sha256_file(Path(__file__))[:12]}", flush=True)

    read_idx = [k for k, _ in TEACHERS].index(READ_KEY)
    work_dir.mkdir(parents=True, exist_ok=True)
    seg_obj = json.loads(segs_json.read_text(encoding="utf-8"))
    texts = ["".join(s) for s in seg_obj["segs"]]
    n_pass = len(texts)
    assert n_pass == 4907, f"Expected 4907 passages, got {n_pass}"
    fit_pass_idx, held_pass_idx, split_sha = I165A.build_passage_split(n_pass)
    held_pass_set = set(held_pass_idx.tolist())
    fit_pass_set = set(fit_pass_idx.tolist())

    # 80/20 split of fit_pass_idx strictly for ridge lambda & 3e_ridge weight selection
    rng_fv = np.random.default_rng(FIT_VAL_SEED)
    perm_f = rng_fv.permutation(len(fit_pass_idx))
    n_fv = int(round(len(fit_pass_idx) * FIT_VAL_FRAC))
    fv_pass_idx = np.sort(fit_pass_idx[perm_f[:n_fv]]).astype(np.int32)
    ft_pass_idx = np.sort(fit_pass_idx[perm_f[n_fv:]]).astype(np.int32)
    fv_pass_set = set(fv_pass_idx.tolist())
    assert len(set(ft_pass_idx.tolist()) & fv_pass_set) == 0

    # 1) Build student token grid (Gemma-31B tokenizer) & shared single-token vocab across all 4 teachers
    read_tok = preloaded_gemma_box[1] if (preloaded_gemma_box and getattr(preloaded_gemma_box[1], "is_fast", False)) else AutoTokenizer.from_pretrained(READ_HF, use_fast=True)
    assert read_tok.is_fast, f"Reading tokenizer must be fast: {READ_HF}"
    s_ids_list, s_ends_list = [], []
    for txt in texts:
        enc = read_tok(txt, add_special_tokens=False, return_offsets_mapping=True)
        s_ids_list.append([int(x) for x in enc["input_ids"]])
        s_ends_list.append([int(b) for _, b in enc["offset_mapping"]])
    p_off = np.concatenate([[0], np.cumsum([len(x) for x in s_ids_list])]).astype(np.int64)
    n_tot_rows = int(p_off[-1])
    s_ids_flat = np.concatenate([np.array(x, dtype=np.int32) for x in s_ids_list])
    print(f"[ITEM165_2ND] Grid ({READ_HF}): passages={n_pass} (fit={len(fit_pass_idx)}, held={len(held_pass_idx)}), total_tokens={n_tot_rows:,}", flush=True)

    teacher_toks = {}
    for tkey, thf in TEACHERS:
        tok_t = read_tok if tkey == READ_KEY else AutoTokenizer.from_pretrained(thf, use_fast=True)
        assert tok_t.is_fast, f"Teacher tokenizer must be fast: {thf}"
        teacher_toks[tkey] = tok_t

    shared_vocab = I165A.build_shared_piece_vocab(read_tok, {k: teacher_toks[k] for k, _ in TEACHERS})
    n_shared_pieces = int(len(shared_vocab["_read"]))
    read_id_to_shared = np.full(len(read_tok) + 1024, -1, dtype=np.int32)
    read_id_to_shared[shared_vocab["_read"]] = np.arange(n_shared_pieces, dtype=np.int32)
    print(f"[ITEM165_2ND] Shared single-token pieces across all 4 tokenizers: {n_shared_pieces:,}", flush=True)

    align_data = {}
    all_exact_mask = np.ones(n_tot_rows, dtype=bool)
    align_stats = {}
    for tkey, thf in TEACHERS:
        tok_t = teacher_toks[tkey]
        lead = I165A.lead_in_tokens(tok_t)
        items_t = []
        tot_ex, tot_lg = 0, 0
        ex_flat = np.zeros(n_tot_rows, dtype=bool)
        for pi in range(n_pass):
            t_ids, pts, nex, nlg, em = I165A.align_teacher_to_student_grid(tok_t, s_ends_list[pi], texts[pi], lead)
            items_t.append((t_ids, pts))
            tot_ex += nex
            tot_lg += nlg
            ex_flat[p_off[pi] : p_off[pi + 1]] = em
        all_exact_mask &= ex_flat
        align_data[tkey] = (items_t, lead)
        align_stats[tkey] = {
            "hf_id": thf,
            "has_bos": bool(tok_t.bos_token_id is not None),
            "lead_in_len": len(lead),
            "min_read_pos": int(min(min(pts) for _, pts in items_t)),
            "exact_end_count": int(tot_ex),
            "lag_count": int(tot_lg),
            "exact_end_share": round(tot_ex / float(n_tot_rows), 5),
            "lag_share": round(tot_lg / float(n_tot_rows), 5),
        }
        print(f"  [ALIGN:{tkey}] exact={align_stats[tkey]['exact_end_share']:.4f} lag={align_stats[tkey]['lag_share']:.4f}", flush=True)

    def _build_next_tok_arrays(pass_indices: np.ndarray):
        rl, yl, pl, offs = [], [], [], [0]
        for pi in pass_indices.tolist():
            a, b = int(p_off[pi]), int(p_off[pi + 1])
            if b - a >= 2:
                rl.append(np.arange(a, b - 1, dtype=np.int64))
                yl.append(s_ids_flat[a + 1 : b].astype(np.int32))
                pl.append(np.full(b - a - 1, int(pi), dtype=np.int32))
                offs.append(offs[-1] + (b - a - 1))
            else:
                offs.append(offs[-1])
        return np.concatenate(rl), np.concatenate(yl), np.concatenate(pl), np.array(offs, dtype=np.int64)

    held_rows, held_y, held_pass_id_per_row, held_pass_row_off = _build_next_tok_arrays(held_pass_idx)
    sm_pass_idx = np.sort(np.random.default_rng(I165A.SPLIT_SEED + 7).choice(fit_pass_idx, size=500, replace=False)).astype(np.int32)
    sm_rows, sm_y, _, _ = _build_next_tok_arrays(sm_pass_idx)
    fv_nt_rows, fv_nt_y, _, _ = _build_next_tok_arrays(fv_pass_idx)
    fit_nt_rows, fit_nt_y, _, _ = _build_next_tok_arrays(fit_pass_idx)

    fit_rows = np.concatenate([np.arange(int(p_off[pi]), int(p_off[pi + 1]), dtype=np.int64) for pi in fit_pass_idx.tolist()])

    # Row 7 & Entry 30b exact-boundary shared-piece positions on BOTH held-out AND ALL fit passages!
    r7_held_mask = all_exact_mask[held_rows] & (read_id_to_shared[held_y] >= 0)
    r7_held_pos_idx = np.flatnonzero(r7_held_mask).astype(np.int64)
    r7_held_global_rows = held_rows[r7_held_pos_idx]
    r7_held_y_shared = read_id_to_shared[held_y[r7_held_pos_idx]].astype(np.int32)
    r7_held_pass_ids = held_pass_id_per_row[r7_held_pos_idx].astype(np.int32)
    r7_held_row_to_slot = {int(r): int(s) for s, r in enumerate(r7_held_global_rows.tolist())}

    r7_fit_mask = all_exact_mask[fit_nt_rows] & (read_id_to_shared[fit_nt_y] >= 0)
    r7_fit_pos_idx = np.flatnonzero(r7_fit_mask).astype(np.int64)
    r7_fit_global_rows = fit_nt_rows[r7_fit_pos_idx]
    r7_fit_y_shared = read_id_to_shared[fit_nt_y[r7_fit_pos_idx]].astype(np.int32)
    r7_fit_row_to_slot = {int(r): int(s) for s, r in enumerate(r7_fit_global_rows.tolist())}

    print(
        f"[ITEM165_2ND] Held pairs={len(held_rows):,} | Row7/30b exact-boundary shared: "
        f"held={len(r7_held_pos_idx):,} ({100.0*len(r7_held_pos_idx)/len(held_rows):.1f}%), "
        f"fit={len(r7_fit_pos_idx):,} ({100.0*len(r7_fit_pos_idx)/len(fit_nt_rows):.1f}%)",
        flush=True,
    )

    # 2) Extract final-norm hidden states + Row 7/30b held & fit probabilities per teacher
    extract_meta = {}
    dims = []
    for tkey, thf in TEACHERS:
        state_npy = work_dir / f"states_second_{tkey}.npy"
        r7_npz = work_dir / f"row7_30b_second_{tkey}.npz"
        meta_json = work_dir / f"meta_second_{tkey}.json"
        head_npz = work_dir / f"head_second_{READ_KEY}.npz"

        if state_npy.exists() and r7_npz.exists() and meta_json.exists() and (tkey != READ_KEY or head_npz.exists()):
            m_old = json.loads(meta_json.read_text(encoding="utf-8"))
            extract_meta[tkey] = m_old
            dims.append(int(m_old["d_model"]))
            print(f"[EXTRACT:{tkey}] RESUMED {state_npy.name} d={m_old['d_model']}", flush=True)
            if tkey == READ_KEY and preloaded_gemma_box:
                # Release preloaded Gemma before loading narrow teachers!
                preloaded_gemma_box.clear()
                gc.collect()
                torch.cuda.empty_cache()
            continue

        t0 = time.time()
        if tkey == READ_KEY and preloaded_gemma_box:
            model, _, rev_sha = preloaded_gemma_box
            preloaded_gemma_box.clear()  # sole ownership now in `model`; freed in `finally`!
            print(f"[EXTRACT:{tkey}] Reusing preloaded {thf} in bfloat16 (rev={rev_sha[:12]})...", flush=True)
        else:
            print(f"[EXTRACT:{tkey}] Loading {thf} in bfloat16...", flush=True)
            model = AutoModelForCausalLM.from_pretrained(thf, torch_dtype=torch.bfloat16, device_map=None).to(dev)
            rev_sha = str(getattr(model.config, "_commit_hash", "unknown"))
        model.eval()
        for p in model.parameters():
            p.requires_grad_(False)

        norm_mod, W_head, b_head = I165A._find_final_norm_and_head(model)
        d_model = int(W_head.shape[1])
        dims.append(d_model)
        if tkey == READ_KEY:
            np.savez(
                head_npz,
                W=W_head.astype(np.float16),
                has_bias=np.array(b_head is not None),
                b=(b_head.astype(np.float32) if b_head is not None else np.zeros(1, dtype=np.float32)),
            )

        tok_t = teacher_toks[tkey]
        pad_id = int(tok_t.pad_token_id) if tok_t.pad_token_id is not None else int(tok_t.eos_token_id or 0)
        items_t, _lead = align_data[tkey]

        mm = np.lib.format.open_memmap(str(state_npy), mode="w+", dtype=np.float16, shape=(n_tot_rows, d_model))
        r7_held_p_full = np.zeros(len(r7_held_pos_idx), dtype=np.float32)
        r7_held_p_shared = np.zeros(len(r7_held_pos_idx), dtype=np.float32)
        r7_fit_p_full = np.zeros(len(r7_fit_pos_idx), dtype=np.float32)
        r7_fit_p_shared = np.zeros(len(r7_fit_pos_idx), dtype=np.float32)

        shared_ids_t = torch.from_numpy(shared_vocab[tkey].astype(np.int64)).to(dev)
        # Keep fp32 head weight on 96GB GPU so Row 7 / Entry 30b matches _eval_nll_through_head identically!
        W_t_dev = torch.from_numpy(W_head.T.astype(np.float32)).to(dev)
        b_t_dev = torch.from_numpy(b_head.astype(np.float32)).to(dev) if b_head is not None else None

        cap_h = {}
        hk = norm_mod.register_forward_hook(lambda _m, _i, o: cap_h.__setitem__("h", (o[0] if isinstance(o, tuple) else o).detach()))

        def _score_r7_slots(h_p_dev: torch.Tensor, s_loc: list[int], s_glob: list[int], s_ys: list[int], out_full: np.ndarray, out_sh: np.ndarray):
            for c0 in range(0, len(s_loc), 128):
                c1 = min(len(s_loc), c0 + 128)
                loc_t = torch.tensor(s_loc[c0:c1], dtype=torch.long, device=dev)
                hs = h_p_dev[loc_t].float()
                lg = hs @ W_t_dev
                if b_t_dev is not None:
                    lg = lg + b_t_dev
                lse_full = torch.logsumexp(lg, dim=-1)
                lg_sh = lg[:, shared_ids_t]
                lse_sh = torch.logsumexp(lg_sh, dim=-1)
                ys_t = torch.tensor(s_ys[c0:c1], dtype=torch.long, device=dev)
                tgt_lg = lg_sh[torch.arange(c1 - c0, device=dev), ys_t]
                out_full[s_glob[c0:c1]] = torch.exp(tgt_lg - lse_full).cpu().numpy()
                out_sh[s_glob[c0:c1]] = torch.exp(tgt_lg - lse_sh).cpu().numpy()
                del loc_t, hs, lg, lse_full, lg_sh, lse_sh, ys_t, tgt_lg

        order = np.argsort([len(x[0]) for x in items_t], kind="stable").tolist()
        bs_cur = int(batch_size)
        n_tok_proc = 0
        pos_i = 0
        try:
            with torch.inference_mode():
                while pos_i < len(order):
                    batch_pis = order[pos_i : pos_i + bs_cur]
                    ml = max(len(items_t[pi][0]) for pi in batch_pis)
                    inp = torch.full((len(batch_pis), ml), pad_id, dtype=torch.long, device=dev)
                    attn = torch.zeros((len(batch_pis), ml), dtype=torch.long, device=dev)
                    for bi, pi in enumerate(batch_pis):
                        ids = items_t[pi][0]
                        inp[bi, : len(ids)] = torch.tensor(ids, dtype=torch.long, device=dev)
                        attn[bi, : len(ids)] = 1
                    try:
                        cap_h.clear()
                        with torch.autocast("cuda", dtype=torch.bfloat16):
                            if hasattr(model, "model") and hasattr(model.model, "language_model"):
                                model.model.language_model(input_ids=inp, attention_mask=attn, use_cache=False)
                            else:
                                model.model(input_ids=inp, attention_mask=attn, use_cache=False)
                    except torch.OutOfMemoryError:
                        del inp, attn
                        torch.cuda.empty_cache()
                        if bs_cur == 1:
                            raise
                        bs_cur = max(1, bs_cur // 2)
                        print(f"  [EXTRACT:{tkey}] OOM shrink batch_size -> {bs_cur}", flush=True)
                        continue

                    h_all = cap_h["h"]
                    for bi, pi in enumerate(batch_pis):
                        pts = items_t[pi][1]
                        pts_t = torch.tensor(pts, dtype=torch.long, device=dev)
                        h_p = h_all[bi, pts_t, :]
                        a0, a1 = int(p_off[pi]), int(p_off[pi + 1])
                        mm[a0:a1] = h_p.to(torch.float16).cpu().numpy()

                        if pi in held_pass_set:
                            s_loc, s_glob, s_ys = [], [], []
                            for loc_j in range(a1 - a0 - 1):
                                sl = r7_held_row_to_slot.get(a0 + loc_j)
                                if sl is not None:
                                    s_loc.append(loc_j); s_glob.append(sl); s_ys.append(int(r7_held_y_shared[sl]))
                            if s_loc:
                                _score_r7_slots(h_p, s_loc, s_glob, s_ys, r7_held_p_full, r7_held_p_shared)
                        elif pi in fit_pass_set:
                            s_loc, s_glob, s_ys = [], [], []
                            for loc_j in range(a1 - a0 - 1):
                                sl = r7_fit_row_to_slot.get(a0 + loc_j)
                                if sl is not None:
                                    s_loc.append(loc_j); s_glob.append(sl); s_ys.append(int(r7_fit_y_shared[sl]))
                            if s_loc:
                                _score_r7_slots(h_p, s_loc, s_glob, s_ys, r7_fit_p_full, r7_fit_p_shared)
                        del pts_t, h_p

                    n_tok_proc += sum(len(items_t[pi][0]) for pi in batch_pis)
                    pos_i += len(batch_pis)
                    del inp, attn, h_all
                    if pos_i % 800 < bs_cur or pos_i == len(order):
                        el = time.time() - t0
                        print(f"  [EXTRACT:{tkey}] {pos_i}/{n_pass} ({100.0*pos_i/n_pass:.1f}%) | {n_tok_proc/max(el,1e-3):.0f} tok/s | {el:.1f}s", flush=True)
        finally:
            hk.remove()
            mm.flush()
            del mm, model, W_t_dev, b_t_dev, shared_ids_t
            gc.collect()
            torch.cuda.empty_cache()

        np.savez_compressed(
            r7_npz,
            held_p_full=r7_held_p_full,
            held_p_shared=r7_held_p_shared,
            fit_p_full=r7_fit_p_full,
            fit_p_shared=r7_fit_p_shared,
        )
        st_bytes = int(state_npy.stat().st_size)
        el_tot = round(time.time() - t0, 1)
        m_info = {
            "teacher_key": tkey,
            "hf_id": thf,
            "hf_revision_sha": rev_sha,
            "precision": "bfloat16_cuda",
            "machine_gpu": gpu_name,
            "d_model": d_model,
            "storage_bytes": st_bytes,
            "storage_gib": round(st_bytes / (1024 ** 3), 3),
            "extract_sec": el_tot,
            "teacher_tokens": int(n_tok_proc),
            "alignment": align_stats[tkey],
        }
        meta_json.write_text(json.dumps(m_info, indent=2) + "\n", encoding="utf-8")
        extract_meta[tkey] = m_info
        print(f"[EXTRACT:{tkey}] DONE in {el_tot}s | {m_info['storage_gib']} GiB", flush=True)

    # 3) Load memmaps, Gemma head, & 5x-median caps strictly on fit rows
    mmaps = [np.load(work_dir / f"states_second_{k}.npy", mmap_mode="r") for k, _ in TEACHERS]
    head_d = np.load(work_dir / f"head_second_{READ_KEY}.npz")
    W_head = head_d["W"].astype(np.float32)  # [V, 5376]
    b_head = head_d["b"].astype(np.float32) if bool(head_d["has_bias"].item()) else None
    d_read = int(W_head.shape[1])
    W_t = torch.from_numpy(W_head.T.copy()).to(dev)
    b_t = torch.from_numpy(b_head.copy()).to(dev) if b_head is not None else None

    caps = []
    oversized_stats = {}
    clean_fit_mask = np.ones(len(fit_rows), dtype=bool)
    for ti, (tkey, _thf) in enumerate(TEACHERS):
        fit_nrms = np.empty(len(fit_rows), dtype=np.float32)
        for a in range(0, len(fit_rows), 65536):
            X = mmaps[ti][fit_rows[a : a + 65536]].astype(np.float32)
            fit_nrms[a : a + 65536] = np.linalg.norm(X, axis=1)
        med = float(np.median(fit_nrms))
        cap = I165A.CAP_TIMES_MEDIAN * med
        over_fit = fit_nrms > cap
        clean_fit_mask &= (~over_fit)
        held_nrms = np.empty(len(held_rows), dtype=np.float32)
        for a in range(0, len(held_rows), 65536):
            X = mmaps[ti][held_rows[a : a + 65536]].astype(np.float32)
            held_nrms[a : a + 65536] = np.linalg.norm(X, axis=1)
        over_held = held_nrms > cap
        caps.append(cap)
        oversized_stats[tkey] = {
            "fit_median_norm": round(med, 4),
            "cap_5x_median": round(cap, 4),
            "fit_oversized_count": int(over_fit.sum()),
            "fit_oversized_share": round(float(over_fit.mean()), 6),
            "held_oversized_count": int(over_held.sum()),
            "held_oversized_share": round(float(over_held.mean()), 6),
        }

    clean_fit_rows = fit_rows[clean_fit_mask]
    # Also identify clean fit-train rows (in ft_pass_idx) for 80/20 ridge lambda selection
    ft_pass_set = set(ft_pass_idx.tolist())
    row_to_pass = np.empty(n_tot_rows, dtype=np.int32)
    for pi in range(n_pass):
        row_to_pass[int(p_off[pi]) : int(p_off[pi + 1])] = pi
    clean_ft_rows = clean_fit_rows[np.isin(row_to_pass[clean_fit_rows], ft_pass_idx)]
    print(f"[ITEM165_2ND] Clean fit rows={len(clean_fit_rows):,}/{len(fit_rows):,} | clean 80% ft rows={len(clean_ft_rows):,}", flush=True)

    def _get_capped(ti: int, row_idx: np.ndarray) -> np.ndarray:
        X = mmaps[ti][row_idx].astype(np.float32)
        nrm = np.linalg.norm(X, axis=1, keepdims=True)
        return X * np.minimum(1.0, caps[ti] / np.maximum(nrm, 1e-6))

    rms_list = [I165A._chunked_mean_and_rms(mmaps[ti], clean_fit_rows, caps[ti])[1] for ti in range(len(TEACHERS))]

    # 4) ROW 1: Gemma-31B whole
    print("[ITEM165_2ND] Scoring Row 1 (Gemma-31B whole)...", flush=True)
    r1_held_states = _get_capped(read_idx, held_rows)
    row1_loss, row1_per_row = I165A._eval_nll_through_head(r1_held_states, held_y, W_t, b_t, dev, return_per_row=True)
    row1_uncapped_loss, _ = I165A._eval_nll_through_head(mmaps[read_idx][held_rows].astype(np.float32), held_y, W_t, b_t, dev)
    r1_sm_states = _get_capped(read_idx, sm_rows)
    row1_fit_loss, _ = I165A._eval_nll_through_head(r1_sm_states, sm_y, W_t, b_t, dev)
    r1_fv_states = _get_capped(read_idx, fv_nt_rows)
    print(f"  [ROW 1] held={row1_loss:.5f} (uncapped={row1_uncapped_loss:.5f}) fit={row1_fit_loss:.5f}", flush=True)

    # 5) ROW 2: Gemma-31B PCA-256
    print("[ITEM165_2ND] Computing Row 2 (Gemma-31B PCA-256)...", flush=True)
    read_clean_fp16 = np.empty((len(clean_fit_rows), d_read), dtype=np.float16)
    for a in range(0, len(clean_fit_rows), 32768):
        b = min(len(clean_fit_rows), a + 32768)
        read_clean_fp16[a:b] = _get_capped(read_idx, clean_fit_rows[a:b]).astype(np.float16)
    mu_r, ev_r, V_r = I165A._chunked_pca(read_clean_fp16, dev)
    V_r256 = V_r[:, :256]
    r2_held = mu_r + ((r1_held_states - mu_r) @ V_r256) @ V_r256.T
    row2_loss, _ = I165A._eval_nll_through_head(r2_held, held_y, W_t, b_t, dev)
    r2_sm = mu_r + ((r1_sm_states - mu_r) @ V_r256) @ V_r256.T
    row2_fit_loss, _ = I165A._eval_nll_through_head(r2_sm, sm_y, W_t, b_t, dev)
    del r2_held, r2_sm, V_r
    print(f"  [ROW 2] PCA-256 held={row2_loss:.5f} fit={row2_fit_loss:.5f}", flush=True)

    # 6) REGISTERED ROTATION ROWS (3a, 1p, 3b — kept beside ridge rows per Section 6!)
    def _get_norm_clean_view(ti: int, a: int, b: int) -> np.ndarray:
        return _get_capped(ti, clean_fit_rows[a:b]) / float(rms_list[ti])

    def _build_rot_combined(row_idx: np.ndarray, maps_u, invP_u, m_read_u) -> np.ndarray:
        out = np.empty((len(row_idx), d_read), dtype=np.float32)
        for a in range(0, len(row_idx), 16384):
            b = min(len(row_idx), a + 16384)
            rviews = [_get_capped(ti, row_idx[a:b]) for ti in range(len(TEACHERS))]
            out[a:b] = I165A._apply_combined_chunk(rviews, rms_list, maps_u, invP_u, m_read_u)
        return out

    print("[ITEM165_2ND] Running Registered Rotation Row 3a (plain equal-weight rectangular Procrustes GPA)...", flush=True)
    maps_3a, invP_3a, avg_fit_3a = I165A.run_gpa_fit(_get_norm_clean_view, len(clean_fit_rows), dims, d_read, dev, coverage_normalized=False)
    m_to_read_3a = I165A._fit_procrustes_map_chunked(
        lambda a, b: avg_fit_3a[a:b].astype(np.float32),
        lambda a, b: read_clean_fp16[a:b].astype(np.float32),
        len(clean_fit_rows), d_read, d_read, dev,
    )
    del avg_fit_3a
    r3a_held = _build_rot_combined(held_rows, maps_3a, invP_3a, m_to_read_3a)
    row3a_loss, row3a_per_row = I165A._eval_nll_through_head(r3a_held, held_y, W_t, b_t, dev, return_per_row=True)
    r3a_sm = _build_rot_combined(sm_rows, maps_3a, invP_3a, m_to_read_3a)
    row3a_fit_loss, _ = I165A._eval_nll_through_head(r3a_sm, sm_y, W_t, b_t, dev)
    r3a_pass = I165C._passage_wins_vs_row1(row3a_per_row, row1_per_row, held_pass_row_off, "2nd_3a")
    del r3a_sm
    print(f"  [ROW 3a (rot)] held={row3a_loss:.5f} fit={row3a_fit_loss:.5f} wins={r3a_pass['row_wins_lower_loss']}/491", flush=True)

    # Row 1p: Gemma shrunk 1/4 orth to first narrow teacher's image
    narrow_k = next(k for k in range(len(TEACHERS)) if dims[k] < d_read)
    R_n = maps_3a[narrow_k][2].astype(np.float32)
    P_n = R_n @ R_n.T
    dev_g = r1_held_states - mu_r
    dev_in = dev_g @ P_n
    r1p_held = mu_r + dev_in + 0.25 * (dev_g - dev_in)
    row1p_loss, _ = I165A._eval_nll_through_head(r1p_held, held_y, W_t, b_t, dev)
    row1p_res = {"heldout_loss": round(row1p_loss, 5), "minus_row1": round(row1p_loss - row1_loss, 5), "narrow_teacher_ref": TEACHERS[narrow_k][0]}
    print(f"  [ROW 1p] held={row1p_loss:.5f} (vs Row 1: {row1p_loss - row1_loss:+.5f})", flush=True)
    del dev_g, dev_in, r1p_held, P_n

    print("[ITEM165_2ND] Running Registered Rotation Row 3b (coverage-normalized rectangular Procrustes GPA)...", flush=True)
    maps_3b, invP_3b, avg_fit_3b = I165A.run_gpa_fit(_get_norm_clean_view, len(clean_fit_rows), dims, d_read, dev, coverage_normalized=True)
    m_to_read_3b = I165A._fit_procrustes_map_chunked(
        lambda a, b: avg_fit_3b[a:b].astype(np.float32),
        lambda a, b: read_clean_fp16[a:b].astype(np.float32),
        len(clean_fit_rows), d_read, d_read, dev,
    )
    del avg_fit_3b, read_clean_fp16
    gc.collect()
    r3b_held = _build_rot_combined(held_rows, maps_3b, invP_3b, m_to_read_3b)
    row3b_loss, row3b_per_row = I165A._eval_nll_through_head(r3b_held, held_y, W_t, b_t, dev, return_per_row=True)
    r3b_sm = _build_rot_combined(sm_rows, maps_3b, invP_3b, m_to_read_3b)
    row3b_fit_loss, _ = I165A._eval_nll_through_head(r3b_sm, sm_y, W_t, b_t, dev)
    r3b_pass = I165C._passage_wins_vs_row1(row3b_per_row, row1_per_row, held_pass_row_off, "2nd_3b")
    del r3b_sm
    print(f"  [ROW 3b (rot cov-norm)] held={row3b_loss:.5f} fit={row3b_fit_loss:.5f} wins={r3b_pass['row_wins_lower_loss']}/491", flush=True)

    # 7) SECTION 6 PRIMARY: PER-TEACHER RIDGE LINEAR MAPS INTO GEMMA-31B FRAME (Row 3d + Row 3e_ridge)
    print("[ITEM165_2ND] === Computing Section-6 Per-Teacher Ridge Maps (Row 3d & Row 3e_ridge) ===", flush=True)
    ridge_maps = {}  # tkey -> (mu_x, mu_y, W_full_f32)
    ridge_alone = {}
    views_held_ridge = [None] * len(TEACHERS)
    views_sm_ridge = [None] * len(TEACHERS)
    views_fv_ridge = [None] * len(TEACHERS)
    views_held_ridge[read_idx] = r1_held_states
    views_sm_ridge[read_idx] = r1_sm_states
    views_fv_ridge[read_idx] = r1_fv_states

    for ti, (tkey, _thf) in enumerate(TEACHERS):
        if ti == read_idx:
            continue
        # Step A: choose rel_lam strictly on 80/20 fit_train -> fit_val split
        mu_x_ft, mu_y_ft, G_ft, C_ft = I165C._accum_centered_gram_and_cross(
            lambda a, b, ti_=ti: _get_capped(ti_, clean_ft_rows[a:b]),
            lambda a, b: _get_capped(read_idx, clean_ft_rows[a:b]),
            len(clean_ft_rows), dims[ti], d_read, dev,
        )
        evals_ft, evecs_ft = np.linalg.eigh(G_ft)
        QtC_ft = evecs_ft.T @ C_ft
        mean_eig_ft = float(np.maximum(evals_ft, 0.0).mean())
        X_fv = _get_capped(ti, fv_nt_rows) - mu_x_ft
        best_lam_rel, best_fv_loss = None, 1e9
        lam_curve = {}
        for rel_l in RIDGE_REL_GRID:
            W_cand = I165C._solve_ridge_from_eig(evals_ft, evecs_ft, QtC_ft, rel_l * mean_eig_ft).astype(np.float32)
            pred_fv = mu_y_ft + X_fv @ W_cand
            fv_l, _ = I165A._eval_nll_through_head(pred_fv, fv_nt_y, W_t, b_t, dev)
            lam_curve[str(rel_l)] = round(float(fv_l), 5)
            if fv_l < best_fv_loss:
                best_fv_loss = float(fv_l)
                best_lam_rel = float(rel_l)
            del W_cand, pred_fv
        # Also keep fit_val predictions from best 80% map (ZERO leakage for 3e_ridge weight tuning!)
        W_ft_best = I165C._solve_ridge_from_eig(evals_ft, evecs_ft, QtC_ft, best_lam_rel * mean_eig_ft).astype(np.float32)
        views_fv_ridge[ti] = (mu_y_ft + X_fv @ W_ft_best).astype(np.float32)
        del G_ft, C_ft, evals_ft, evecs_ft, QtC_ft, X_fv, W_ft_best

        # Step B: refit ridge map on ALL 4,416 clean fit passages with chosen rel_lam
        mu_x_all, mu_y_all, G_all, C_all = I165C._accum_centered_gram_and_cross(
            lambda a, b, ti_=ti: _get_capped(ti_, clean_fit_rows[a:b]),
            lambda a, b: _get_capped(read_idx, clean_fit_rows[a:b]),
            len(clean_fit_rows), dims[ti], d_read, dev,
        )
        evals_all, evecs_all = np.linalg.eigh(G_all)
        QtC_all = evecs_all.T @ C_all
        mean_eig_all = float(np.maximum(evals_all, 0.0).mean())
        W_all = I165C._solve_ridge_from_eig(evals_all, evecs_all, QtC_all, best_lam_rel * mean_eig_all).astype(np.float32)
        del G_all, C_all, evals_all, evecs_all, QtC_all
        ridge_maps[tkey] = (mu_x_all, mu_y_all, W_all)

        pred_held = mu_y_all + (_get_capped(ti, held_rows) - mu_x_all) @ W_all
        pred_sm = mu_y_all + (_get_capped(ti, sm_rows) - mu_x_all) @ W_all
        views_held_ridge[ti] = pred_held
        views_sm_ridge[ti] = pred_sm
        hl, _ = I165A._eval_nll_through_head(pred_held, held_y, W_t, b_t, dev)
        sl, _ = I165A._eval_nll_through_head(pred_sm, sm_y, W_t, b_t, dev)
        ridge_alone[tkey] = {
            "chosen_rel_lambda": best_lam_rel,
            "fit_val_loss_at_chosen": round(best_fv_loss, 5),
            "fit_val_lambda_curve": lam_curve,
            "heldout_loss": round(float(hl), 5),
            "fit_sample_loss": round(float(sl), 5),
        }
        print(f"  [3d alone:{tkey}] rel_lam={best_lam_rel} fit_val={best_fv_loss:.5f} | held={hl:.5f} fit={sl:.5f}", flush=True)

    # Row 3d: equal-weight average of Gemma + 3 ridge-mapped narrow teachers
    r3d_held = sum(views_held_ridge) / float(len(TEACHERS))
    r3d_sm = sum(views_sm_ridge) / float(len(TEACHERS))
    row3d_loss, row3d_per_row = I165A._eval_nll_through_head(r3d_held, held_y, W_t, b_t, dev, return_per_row=True)
    row3d_fit_loss, _ = I165A._eval_nll_through_head(r3d_sm, sm_y, W_t, b_t, dev)
    r3d_pass = I165C._passage_wins_vs_row1(row3d_per_row, row1_per_row, held_pass_row_off, "2nd_3d")
    print(
        f"  [ROW 3d (ridge equal-wt)] held={row3d_loss:.5f} fit={row3d_fit_loss:.5f} gap={row3d_loss-row3d_fit_loss:+.5f} | "
        f"wins={r3d_pass['row_wins_lower_loss']}/491 diff={r3d_pass['passage_mean_diff_row_minus_row1']:+.5f} {r3d_pass['passage_diff_ci95']}",
        flush=True,
    )

    # Row 3e_ridge: Gemma-weighted convex combination fitted strictly on 20% fit_val (zero held-out leakage!)
    w3e, w3e_fv_loss = _optimize_4teacher_simplex_on_fit_val(views_fv_ridge, mu_r, fv_nt_y, W_t, b_t, dev)
    r3e_held = mu_r + sum(w3e[ti] * (views_held_ridge[ti] - mu_r) for ti in range(len(TEACHERS)))
    r3e_sm = mu_r + sum(w3e[ti] * (views_sm_ridge[ti] - mu_r) for ti in range(len(TEACHERS)))
    row3e_loss, row3e_per_row = I165A._eval_nll_through_head(r3e_held.astype(np.float32), held_y, W_t, b_t, dev, return_per_row=True)
    row3e_fit_loss, _ = I165A._eval_nll_through_head(r3e_sm.astype(np.float32), sm_y, W_t, b_t, dev)
    r3e_pass = I165C._passage_wins_vs_row1(row3e_per_row, row1_per_row, held_pass_row_off, "2nd_3e_ridge")
    del views_fv_ridge, views_held_ridge, views_sm_ridge
    gc.collect()
    print(
        f"  [ROW 3e_ridge w={dict(zip([k for k,_ in TEACHERS], w3e))}] fit_val={w3e_fv_loss:.5f} | "
        f"held={row3e_loss:.5f} fit={row3e_fit_loss:.5f} gap={row3e_loss-row3e_fit_loss:+.5f} | "
        f"wins={r3e_pass['row_wins_lower_loss']}/491 diff={r3e_pass['passage_mean_diff_row_minus_row1']:+.5f} {r3e_pass['passage_diff_ci95']}",
        flush=True,
    )

    # 8) ROWS 4 & 5 on Row 3d (per-teacher ridge combined row, Section 6)
    print("[ITEM165_2ND] Computing clean-fit Row 3d (ridge) PCA for Rows 4 & 5...", flush=True)
    r3d_fit_fp16 = np.empty((len(clean_fit_rows), d_read), dtype=np.float16)
    for a in range(0, len(clean_fit_rows), 16384):
        b = min(len(clean_fit_rows), a + 16384)
        idx_c = clean_fit_rows[a:b]
        acc = _get_capped(read_idx, idx_c)
        for ti, (tkey, _thf) in enumerate(TEACHERS):
            if ti == read_idx:
                continue
            mx, my, W_m = ridge_maps[tkey]
            acc += my + (_get_capped(ti, idx_c) - mx) @ W_m
        r3d_fit_fp16[a:b] = (acc / float(len(TEACHERS))).astype(np.float16)
    mu_3, ev_3, V_3 = I165A._chunked_pca(r3d_fit_fp16, dev)
    C_tr_pca = np.empty_like(r3d_fit_fp16)
    for a in range(0, len(r3d_fit_fp16), 32768):
        b = min(len(r3d_fit_fp16), a + 32768)
        C_tr_pca[a:b] = ((r3d_fit_fp16[a:b].astype(np.float32) - mu_3) @ V_3).astype(np.float16)
    del r3d_fit_fp16
    gc.collect()
    C_sm_pca = ((r3d_sm - mu_3) @ V_3).astype(np.float32)
    C_he_pca = ((r3d_held - mu_3) @ V_3).astype(np.float32)

    row4_results = {}
    row5_results = {}
    for k in I165A.CODEC_KS:
        V_k = V_3[:, :k]
        r4_he = mu_3 + C_he_pca[:, :k] @ V_k.T
        r4_sm = mu_3 + C_sm_pca[:, :k] @ V_k.T
        r4_he_loss, _ = I165A._eval_nll_through_head(r4_he, held_y, W_t, b_t, dev)
        r4_sm_loss, _ = I165A._eval_nll_through_head(r4_sm, sm_y, W_t, b_t, dev)
        row4_results[k] = {
            "k": k,
            "variance_kept": round(float(ev_3[:k].sum() / max(1e-12, ev_3.sum())), 5),
            "heldout_loss": round(float(r4_he_loss), 5),
            "fit_sample_loss": round(float(r4_sm_loss), 5),
            "fit_vs_heldout_gap": round(float(r4_he_loss - r4_sm_loss), 5),
        }
        print(f"  [ROW 4 (3d_ridge) k={k:4d}] held={r4_he_loss:.5f} fit={r4_sm_loss:.5f} var={row4_results[k]['variance_kept']:.4f}", flush=True)

        r5_res, E_k, Dm_k = I165A._fit_and_eval_linear_codec(
            C_tr_pca, C_sm_pca, sm_y, C_he_pca, held_y, ev_3, V_3, mu_3, W_head, b_head,
            k=k, dev=dev, steps=codec_steps,
        )
        row5_results[k] = r5_res
        print(f"  [ROW 5 (3d_ridge) k={k:4d}] held={r5_res['heldout_loss']:.5f} fit={r5_res['fit_sample_loss']:.5f} gap={r5_res['fit_vs_heldout_gap']:+.5f} (vs R4: {r5_res['heldout_loss'] - r4_he_loss:+.5f})", flush=True)
        if k == 384:
            np.savez(work_dir / "codec_second_ridge_k384.npz", E=E_k, Dm=Dm_k, V=V_3, mu_s=mu_3, evals=ev_3)
    del C_tr_pca, C_sm_pca, C_he_pca
    gc.collect()

    # 9) ROW 7 (plain ensemble) + SECTION 6 ENTRY 30b FITTED FORECAST MIXTURE
    print("[ITEM165_2ND] Computing Row 7 (plain ensemble) & Section-6 Entry 30b (fitted forecast mixture)...", flush=True)
    held_pf_list, held_ps_list = [], []
    fit_pf_list, fit_ps_list = [], []
    per_teacher_r7 = {}
    for tkey, _thf in TEACHERS:
        d7 = np.load(work_dir / f"row7_30b_second_{tkey}.npz")
        hpf = np.clip(d7["held_p_full"].astype(np.float64), 1e-12, 1.0)
        hps = np.clip(d7["held_p_shared"].astype(np.float64), 1e-12, 1.0)
        fpf = np.clip(d7["fit_p_full"].astype(np.float64), 1e-12, 1.0)
        fps = np.clip(d7["fit_p_shared"].astype(np.float64), 1e-12, 1.0)
        held_pf_list.append(hpf); held_ps_list.append(hps)
        fit_pf_list.append(fpf); fit_ps_list.append(fps)
        per_teacher_r7[tkey] = {
            "held_full_vocab_nll": round(float(-np.log(hpf).mean()), 5),
            "held_shared_renorm_nll": round(float(-np.log(hps).mean()), 5),
            "fit_full_vocab_nll": round(float(-np.log(fpf).mean()), 5),
            "fit_shared_renorm_nll": round(float(-np.log(fps).mean()), 5),
        }

    P_held_full = np.stack(held_pf_list, axis=0)
    P_held_sh = np.stack(held_ps_list, axis=0)
    P_fit_full = np.stack(fit_pf_list, axis=0)
    P_fit_sh = np.stack(fit_ps_list, axis=0)

    ens_full_nll = float(-np.log(P_held_full.mean(axis=0)).mean())
    ens_sh_nll = float(-np.log(P_held_sh.mean(axis=0)).mean())

    # Fit exact convex shares strictly on ALL fit rows (Entry 30b)
    w_mix_full, mix_fit_full_nll = fit_convex_forecast_mixture_em(P_fit_full)
    w_mix_sh, mix_fit_sh_nll = fit_convex_forecast_mixture_em(P_fit_sh)
    ev_mix_full = eval_forecast_mixture_vs_gemma(w_mix_full, P_held_full, r7_held_pass_ids, gemma_idx=read_idx, tag="full_vocab")
    ev_mix_sh = eval_forecast_mixture_vs_gemma(w_mix_sh, P_held_sh, r7_held_pass_ids, gemma_idx=read_idx, tag="shared_renorm")

    tkeys = [k for k, _ in TEACHERS]
    mix30b_res = {
        "fitted_on": "all_fit_passage_exact_boundary_shared_piece_positions",
        "n_fit_positions": int(P_fit_full.shape[1]),
        "n_held_positions": int(P_held_full.shape[1]),
        "full_vocab_primary": {
            "fitted_shares": {tk: round(float(w_mix_full[i]), 5) for i, tk in enumerate(tkeys)},
            "fit_nll": round(mix_fit_full_nll, 5),
            **ev_mix_full,
        },
        "shared_renorm_secondary": {
            "fitted_shares": {tk: round(float(w_mix_sh[i]), 5) for i, tk in enumerate(tkeys)},
            "fit_nll": round(mix_fit_sh_nll, 5),
            **ev_mix_sh,
        },
    }
    print(
        f"  [ENTRY 30b FITTED MIXTURE full_vocab] shares={mix30b_res['full_vocab_primary']['fitted_shares']} | "
        f"mix={ev_mix_full['mixture_heldout_nll']:.5f} vs Gemma={ev_mix_full['gemma_alone_same_pos_heldout_nll']:.5f} "
        f"(diff={ev_mix_full['passage_mean_diff_mix_minus_gemma']:+.5f} {ev_mix_full['passage_diff_ci95']}, "
        f"wins={ev_mix_full['mixture_wins_lower_loss']}/{ev_mix_full['n_held_passages_with_positions']}) -> '{ev_mix_full['locked_reading_30b']}'",
        flush=True,
    )

    # Also score Row 1, Row 3a, Row 3b, Row 3d, Row 3e_ridge on the EXACT SAME r7_held_pos_idx positions
    shared_read_t = torch.from_numpy(shared_vocab["_read"].astype(np.int64)).to(dev)

    def _eval_r7_same_pos(states_h: np.ndarray) -> tuple[float, float]:
        sub_s = states_h[r7_held_pos_idx]
        sub_y_full = held_y[r7_held_pos_idx]
        f_sum, s_sum = 0.0, 0.0
        with torch.no_grad():
            for a in range(0, len(sub_s), 512):
                b = min(len(sub_s), a + 512)
                h = torch.from_numpy(sub_s[a:b].astype(np.float32)).to(dev)
                lg = h @ W_t
                if b_t is not None:
                    lg = lg + b_t
                yf = torch.from_numpy(sub_y_full[a:b].astype(np.int64)).to(dev)
                f_sum += float(F.cross_entropy(lg, yf, reduction="sum").item())
                lg_sh = lg[:, shared_read_t]
                ys = torch.from_numpy(r7_held_y_shared[a:b].astype(np.int64)).to(dev)
                s_sum += float(F.cross_entropy(lg_sh, ys, reduction="sum").item())
                del h, lg, yf, lg_sh, ys
        return round(f_sum / float(len(sub_s)), 5), round(s_sum / float(len(sub_s)), 5)

    r1_r7_f, r1_r7_s = _eval_r7_same_pos(r1_held_states)
    r3a_r7_f, r3a_r7_s = _eval_r7_same_pos(r3a_held)
    r3b_r7_f, r3b_r7_s = _eval_r7_same_pos(r3b_held)
    r3d_r7_f, r3d_r7_s = _eval_r7_same_pos(r3d_held)
    r3e_r7_f, r3e_r7_s = _eval_r7_same_pos(r3e_held)

    row7_res = {
        "n_shared_vocab_pieces": n_shared_pieces,
        "n_exact_boundary_shared_positions_held": int(len(r7_held_pos_idx)),
        "share_of_heldout_positions": round(len(r7_held_pos_idx) / float(len(held_rows)), 5),
        "plain_ensemble_full_vocab_nll": round(ens_full_nll, 5),
        "plain_ensemble_shared_renorm_nll": round(ens_sh_nll, 5),
        "fitted_mixture_30b_full_vocab_nll": ev_mix_full["mixture_heldout_nll"],
        "fitted_mixture_30b_shared_renorm_nll": ev_mix_sh["mixture_heldout_nll"],
        "same_positions_full_vocab_nll": {
            "row1_gemma_whole": r1_r7_f,
            "row3a_rot_plain": r3a_r7_f,
            "row3b_rot_covnorm": r3b_r7_f,
            "row3d_ridge_equal": r3d_r7_f,
            "row3e_ridge_weighted": r3e_r7_f,
        },
        "same_positions_shared_renorm_nll": {
            "row1_gemma_whole": r1_r7_s,
            "row3a_rot_plain": r3a_r7_s,
            "row3b_rot_covnorm": r3b_r7_s,
            "row3d_ridge_equal": r3d_r7_s,
            "row3e_ridge_weighted": r3e_r7_s,
        },
        "per_teacher_same_positions": per_teacher_r7,
    }
    print(f"  [ROW 7 full_vocab] Gemma={r1_r7_f:.5f} | mix30b={ev_mix_full['mixture_heldout_nll']:.5f} | plain_ens={ens_full_nll:.5f} | 3d_ridge={r3d_r7_f:.5f} | 3e_ridge={r3e_r7_f:.5f} | 3b_rot={r3b_r7_f:.5f}", flush=True)

    # 10) Locked readings
    r2_per_k = {}
    for k in I165A.CODEC_KS:
        r4k = row4_results[k]["heldout_loss"]
        r5k = row5_results[k]["heldout_loss"]
        gapk = row5_results[k]["fit_vs_heldout_gap"]
        r2_per_k[str(k)] = {
            "row4": r4k, "row5": r5k, "diff": round(r5k - r4k, 5), "gap": gapk,
            "holds": bool((r5k < r4k - 0.10) and (gapk < 0.30)),
        }
    r2_lbl = "the fitted code beats the squeeze" if r2_per_k["384"]["holds"] else "fitted code did not beat squeeze by >0.10"

    readings = {
        "reading1_registered_rotation_3b": {
            "row1": round(row1_loss, 5),
            "row3b": round(row3b_loss, 5),
            "holds": bool(row3b_loss <= row1_loss),
            "locked_reading": "the combined shape is at least as good as one teacher" if row3b_loss <= row1_loss else "combined shape worse than one teacher",
        },
        "reading1_ridge_3d_equal_weight": {
            "row1": round(row1_loss, 5),
            "row3d": round(row3d_loss, 5),
            "holds": bool(row3d_loss <= row1_loss),
            "locked_reading": "the combined shape is at least as good as one teacher" if row3d_loss <= row1_loss else "combined shape worse than one teacher",
        },
        "reading1_ridge_3e_weighted": {
            "row1": round(row1_loss, 5),
            "row3e": round(row3e_loss, 5),
            "beats_row1_ci_clear": bool((row3e_loss < row1_loss) and (r3e_pass["passage_diff_ci95"][1] < 0.0)),
            "passage_diff_ci95": r3e_pass["passage_diff_ci95"],
        },
        "reading2_fitted_code_vs_squeeze_on_3d_ridge": {
            "by_k": r2_per_k,
            "holds_k384": r2_per_k["384"]["holds"],
            "locked_reading": r2_lbl,
        },
        "reading_section6_entry30b_fitted_forecast_mixture_full_vocab": {
            "locked_reading": ev_mix_full["locked_reading_30b"],
            "beats_gemma_clear_of_zero": ev_mix_full["beats_gemma_clear_of_zero"],
            "fitted_shares": mix30b_res["full_vocab_primary"]["fitted_shares"],
            "passage_mean_diff_mix_minus_gemma": ev_mix_full["passage_mean_diff_mix_minus_gemma"],
            "passage_diff_ci95": ev_mix_full["passage_diff_ci95"],
        },
        "reading_section6_entry30b_fitted_forecast_mixture_shared_renorm": {
            "locked_reading": ev_mix_sh["locked_reading_30b"],
            "beats_gemma_clear_of_zero": ev_mix_sh["beats_gemma_clear_of_zero"],
            "fitted_shares": mix30b_res["shared_renorm_secondary"]["fitted_shares"],
            "passage_mean_diff_mix_minus_gemma": ev_mix_sh["passage_mean_diff_mix_minus_gemma"],
            "passage_diff_ci95": ev_mix_sh["passage_diff_ci95"],
        },
        "stageB_auto_opened": False,
    }

    rep = {
        "status": "COMPLETE",
        "exploratory_only": True,
        "item": "Item 165: Shape Capture v2 — Stage A Second Pass (AMENDED per 07:25 PT Section 6: Ridge 3d/3e + Registered Rotations + Entry 30b Fitted Forecast Mixture, bf16 CUDA)",
        "pass_kind": "second_amended_section6",
        "precision_comparison_note": "All 4 teachers in Item 165 Second Pass ran in bfloat16 CUDA; the author's mouse project used 4-bit MLX teachers.",
        "machine_gpu": gpu_name,
        "machine_gpu_vram_gb": gpu_mem_gb,
        "corpus": {
            "segs_json_name": segs_json.name,
            "segs_json_sha256": _sha256_file(segs_json),
            "n_passages": n_pass,
            "n_fit_passages": int(len(fit_pass_idx)),
            "n_held_passages": int(len(held_pass_idx)),
            "split_seed": I165A.SPLIT_SEED,
            "split_sha256": split_sha,
            "total_student_tokens": n_tot_rows,
            "n_held_next_token_pairs": int(len(held_rows)),
            "n_clean_fit_rows": int(len(clean_fit_rows)),
        },
        "reading_teacher": {"key": READ_KEY, "hf_id": READ_HF, "d_model": d_read, "vocab_size": int(W_head.shape[0])},
        "teachers_extract_alignment_and_storage": extract_meta,
        "oversized_state_caps_5x_median": oversized_stats,
        "rows": {
            "row1_gemma31b_whole": {
                "heldout_loss": round(row1_loss, 5),
                "heldout_loss_uncapped_check": round(row1_uncapped_loss, 5),
                "fit_sample_loss": round(row1_fit_loss, 5),
            },
            "row1p_gemma_orth_quarter_shrink": row1p_res,
            "row2_gemma31b_pca256": {
                "heldout_loss": round(row2_loss, 5),
                "fit_sample_loss": round(row2_fit_loss, 5),
                "fit_vs_heldout_gap": round(row2_loss - row2_fit_loss, 5),
            },
            "row3a_registered_rot_plain": {
                "heldout_loss": round(row3a_loss, 5),
                "fit_sample_loss": round(row3a_fit_loss, 5),
                "fit_vs_heldout_gap": round(row3a_loss - row3a_fit_loss, 5),
                "vs_row1_passages": r3a_pass,
            },
            "row3b_registered_rot_covnorm": {
                "heldout_loss": round(row3b_loss, 5),
                "fit_sample_loss": round(row3b_fit_loss, 5),
                "fit_vs_heldout_gap": round(row3b_loss - row3b_fit_loss, 5),
                "vs_row1_passages": r3b_pass,
            },
            "row3d_ridge_alone_per_teacher": ridge_alone,
            "row3d_ridge_equal_weight": {
                "heldout_loss": round(row3d_loss, 5),
                "fit_sample_loss": round(row3d_fit_loss, 5),
                "fit_vs_heldout_gap": round(row3d_loss - row3d_fit_loss, 5),
                "vs_row1_passages": r3d_pass,
            },
            "row3e_ridge_gemma_weighted": {
                "fitted_weights_on_fit_val": {tkeys[i]: round(float(w3e[i]), 5) for i in range(len(tkeys))},
                "fit_val_loss": round(w3e_fv_loss, 5),
                "heldout_loss": round(row3e_loss, 5),
                "fit_sample_loss": round(row3e_fit_loss, 5),
                "fit_vs_heldout_gap": round(row3e_loss - row3e_fit_loss, 5),
                "vs_row1_passages": r3e_pass,
            },
            "rows_4_and_5_source": "row3d_ridge_equal_weight",
            "row4_3d_ridge_squeeze_by_variance": {str(k): row4_results[k] for k in I165A.CODEC_KS},
            "row5_3d_ridge_fitted_linear_code_noise0p5": {str(k): row5_results[k] for k in I165A.CODEC_KS},
            "row7_plain_ensemble_shared_pieces": row7_res,
            "entry30b_fitted_forecast_mixture": mix30b_res,
        },
        "locked_readings": readings,
        "script_sha256": _sha256_file(Path(__file__).resolve()),
        "elapsed_sec": round(time.time() - t_all, 1),
    }

    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
    print(f"[ITEM165_2ND] WROTE {out_json} sha256={_sha256_file(out_json)[:12]} elapsed={rep['elapsed_sec']}s", flush=True)
    return rep


def main() -> None:
    ap = argparse.ArgumentParser(description="Item 165 Stage A Second Pass (Amended Section 6)")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--segs-json", type=Path, default=None)
    ap.add_argument("--work-dir", type=Path, default=None)
    ap.add_argument("--out-json", type=Path, default=None)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--codec-steps", type=int, default=I165A.CODEC_STEPS)
    args = ap.parse_args()
    if args.self_test:
        _self_test_cpu()
        return
    assert args.segs_json is not None and args.work_dir is not None and args.out_json is not None
    run_second_pass_core(args.segs_json, args.work_dir, args.out_json, batch_size=args.batch_size, codec_steps=args.codec_steps)


if __name__ == "__main__":
    main()
