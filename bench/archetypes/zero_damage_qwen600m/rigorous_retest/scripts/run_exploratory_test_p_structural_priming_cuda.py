"""Exploratory Test P — Structural Priming Output Flow Test + P-dose + P-lens on ARN (CONDITIONAL on Test R1-rep).

STATUS: EXPLORATORY_UNREGISTERED (Part A1 + Item 3 + P-dose/P-lens dated pre-run amendments committed BEFORE running).
STRICT CONDITION GATE: Runs ONLY IF the committed Test R1-rep primary endpoint (`exploratory_test_r1_rep_arn_student_report.json`)
has `primary_endpoint_locked.replicated == True`! Refuses to execute otherwise.

Components (all in ONE GPU pass under the same condition gate & toggle guard):
  1. Test P (Primary):
       - Post-leak-audit ARN triples (primary: 98 clean `far_vs_near`; secondary proper-name strata: all 254 `far_vs_near`,
         156 name-dropped `far_vs_near`, clean-minus-dropped bootstrap CI; plus clean other 3 categories).
       - Arms: `base`, saved Stage 1 adapters (`pure_jpl`, `pure_shuf`, `plain_ce_norm054`, `plain_ce_wt2`, seeds 101-105),
         plus post hoc `only_G1_L2_8` for `pure_jpl` and `pure_shuf`, with mandatory `verify_lora_toggle_guard`.
       - Mean NLL of Q's tokens ONLY (`cv2` primary, `raw` secondary) under `none`, `A + "\\n\\n" + Q`, `N + "\\n\\n" + Q`.
       - `SPI = NLL(Q | N) - NLL(Q | A)`. Flow shown iff `pure_jpl - pure_shuf > 0` AND `pure_jpl - plain_ce_norm054 > 0`
         (item-bootstrap 95% CIs excluding 0) on the 98 clean `far_vs_near` triples.
  2. P-lens (Secondary diagnostic — closed-form base-model Ridge translator `L_b: h_b -> h_27`, `b in {14, 19, 23}`):
       - Fitted on BASE model ONLY over seeded subsample of 200,000 tokens from All-4 training passages, penalty by
         3-fold passage-grouped CV; reports held-out R2_frob of each map and exact `lm_head(final_norm(h_27))` parity.
       - Decodes logits as `lm_head(final_norm(L_b h_b))` for every arm and scores SPI + next-token NLL through each lens
         beside the real last blocks; evaluates pre-stated readings (a)/(b)/(c). Diagnostic only, not a model.
  3. P-dose (Secondary — LoRA multiplier `s in {0.5, 1.0, 1.5, 2.0, 3.0}`):
       - Scales saved Stage 1 LoRA contribution for `pure_jpl` & `pure_shuf` (`all_on` and `only_G1_L2_8`, seeds 101-105).
       - Reports on `far_vs_near` (clean 98 & all 254): R1 centered margin at L19, SPI (`cv2` & `raw`), and held next-token
         NLL cost on `held_myth` & `wikitext2`, plus OLS slope vs. `s` with 10,000-draw paired item-bootstrap 95% CI.
"""
import argparse
import gc
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

SCRIPT_DIR = Path(__file__).resolve().parent
RIG_DIR = SCRIPT_DIR.parent
JPL_V4 = RIG_DIR / "v4_reasoning_unlock"
EXP263_DIR = SCRIPT_DIR if (SCRIPT_DIR / "cache").exists() else SCRIPT_DIR.parent
for p in (str(SCRIPT_DIR), str(EXP263_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

import run_exploratory_test_r_relational_structure_cuda as tr  # noqa: E402
import run_exploratory_test_r1_rep_arn_cuda_mlx as r1rep  # noqa: E402

MODEL_ID = "Qwen/Qwen3-0.6B"
SEEDS = (101, 102, 103, 104, 105)
ARMS_STAGE1 = (
    "pure_jpl_all4_mega_4d",
    "pure_shuf_all4_mega_4d",
    "plain_ce_all4_norm054_matched",
    "plain_ce_all4_wt2_matched",
)
POSTHOC_ARMS = ("pure_jpl_all4_mega_4d", "pure_shuf_all4_mega_4d")
LENS_BLOCKS = (14, 19, 23)
LENS_ALPHAS = (0.1, 1.0, 10.0, 100.0, 1000.0, 10000.0)
LENS_N_TOKENS = 200_000
DOSE_SCALES = (0.5, 1.0, 1.5, 2.0, 3.0)


def _cv2_from_item_nll_T(item_nll_T: np.ndarray, item_tok: np.ndarray) -> np.ndarray:
    """Exact 2-fold cv2 mean NLL per item strictly within the supplied item slice (zero cross-stratum T leak)."""
    n = len(item_tok)
    cv2_sum = np.zeros(n, dtype=np.float64)
    for f in (0, 1):
        tr_m = (np.arange(n) % 2) != f
        te_m = ~tr_m
        best_ti = int(np.argmin(item_nll_T[tr_m].sum(axis=0)))
        cv2_sum[te_m] = item_nll_T[te_m, best_ti]
    tok_safe = np.maximum(1, item_tok).astype(np.float64)
    return cv2_sum / tok_safe


def _cv2_aggregate_nll(item_nll_T: np.ndarray, item_tok: np.ndarray, groups: list = None):
    """Exact corpus-level raw & 2-fold group-aware cv2 mean NLL per token (matching Stage 1 held_myth / wikitext2)."""
    n = len(item_tok)
    if groups is None:
        g_ids = np.arange(n, dtype=np.int64)
    else:
        uniq = sorted(set(groups))
        gmap = {g: i for i, g in enumerate(uniq)}
        g_ids = np.array([gmap[g] for g in groups], dtype=np.int64)
    tot_tok = max(1, int(item_tok.sum()))
    # Index 0 of T_grid is NOT guaranteed to be 1.0; raw is passed separately by caller
    cv2_sum = 0.0
    for f in (0, 1):
        tr_m = (g_ids % 2) != f
        te_m = ~tr_m
        best_ti = int(np.argmin(item_nll_T[tr_m].sum(axis=0)))
        cv2_sum += float(item_nll_T[te_m, best_ti].sum())
    return cv2_sum / float(tot_tok)


def fit_base_ridge_lenses_fp32(model, all4_texts_jsonl: Path, tok, pad_id: int, dev, batch_size: int = 8):
    """Item 2 (P-lens): On BASE model ONLY, fit closed-form Ridge maps `L_b: h_b -> h_27` (`b in {14, 19, 23}`)
    on a deterministic seeded subsample of 200,000 tokens from All-4 training passages, penalty by 3-fold passage-grouped CV."""
    t0 = time.time()
    assert all4_texts_jsonl.exists(), f"Missing All-4 training texts: {all4_texts_jsonl}"
    all4_texts = [json.loads(l)["text"] for l in open(all4_texts_jsonl, encoding="utf-8") if l.strip()]
    seqs = [tok.encode(t, add_special_tokens=False)[:512] for t in all4_texts]
    seqs = [s for s in seqs if len(s) >= 2]
    total_avail = sum(len(s) for s in seqs)
    n_target = min(LENS_N_TOKENS, total_avail)

    # Deterministic seeded subsample of 200,000 (passage_idx, tok_pos) pairs across all token positions
    rng = np.random.default_rng(202629)
    chosen_flat = np.sort(rng.choice(total_avail, size=n_target, replace=False))
    offs = np.concatenate([[0], np.cumsum([len(s) for s in seqs])])
    p_idxs = np.searchsorted(offs[1:], chosen_flat, side="right")
    t_idxs = chosen_flat - offs[p_idxs]
    by_passage = {}
    for pi, ti in zip(p_idxs.tolist(), t_idxs.tolist()):
        by_passage.setdefault(pi, []).append(ti)
    active_pids = sorted(by_passage.keys())

    # Capture h_14, h_19, h_23, h_27 on active passages + mandatory parity check `lm_head(norm(h_27)) == logits`!
    cap_blocks = LENS_BLOCKS + (27,)
    captured = {b: [] for b in cap_blocks}
    hooks = []
    for b in cap_blocks:
        def _mk(bi):
            def _hk(_m, _i, out):
                h = out[0] if isinstance(out, tuple) else out
                captured[bi].append(h.detach())
            return _hk
        hooks.append(model.model.layers[b].register_forward_hook(_mk(b)))

    D = int(model.config.hidden_size)
    X_buf = {b: np.empty((n_target, D), dtype=np.float32) for b in cap_blocks}
    pid_vec = np.empty(n_target, dtype=np.int32)
    ptr = 0
    parity_max_diff = None

    try:
        with torch.no_grad():
            for st in range(0, len(active_pids), batch_size):
                b_pids = active_pids[st : st + batch_size]
                b_seqs = [seqs[pi] for pi in b_pids]
                mx = max(len(s) for s in b_seqs)
                inp = torch.full((len(b_seqs), mx), pad_id, dtype=torch.long, device=dev)
                am = torch.zeros((len(b_seqs), mx), dtype=torch.long, device=dev)
                for bi, s in enumerate(b_seqs):
                    inp[bi, : len(s)] = torch.tensor(s, dtype=torch.long, device=dev)
                    am[bi, : len(s)] = 1
                for b in cap_blocks:
                    captured[b].clear()
                out_logits = model(input_ids=inp, attention_mask=am, use_cache=False).logits.float()
                if parity_max_diff is None:
                    h27_chk = captured[27][-1][0, : len(b_seqs[0])].float()
                    rec_logits = model.lm_head(model.model.norm(h27_chk)).float()
                    parity_max_diff = float((rec_logits - out_logits[0, : len(b_seqs[0])]).abs().max().item())
                    assert parity_max_diff < 1e-3, f"P-lens h_27 -> norm -> lm_head parity failed: {parity_max_diff}"
                for bi, pi in enumerate(b_pids):
                    tlist = by_passage[pi]
                    k = len(tlist)
                    t_t = torch.tensor(tlist, dtype=torch.long, device=dev)
                    for b in cap_blocks:
                        X_buf[b][ptr : ptr + k] = captured[b][-1][bi, t_t].float().cpu().numpy()
                    pid_vec[ptr : ptr + k] = pi
                    ptr += k
    finally:
        for hk in hooks:
            hk.remove()
    assert ptr == n_target

    # Fit primal Ridge L_b: h_b -> h_27 with 3-fold passage-grouped CV (group = passage index % 3)
    Y = X_buf[27].astype(np.float64)
    folds3 = pid_vec % 3
    I_d = np.eye(D, dtype=np.float64)
    lenses_gpu = {}
    lens_meta = {
        "n_tokens_subsampled": int(n_target),
        "n_all4_passages_used": len(active_pids),
        "h27_norm_lmhead_parity_max_abs_diff": float(f"{parity_max_diff:.3e}"),
        "cv_folds": 3,
        "by_block": {},
    }

    for b in LENS_BLOCKS:
        X = X_buf[b].astype(np.float64)
        # Precompute per-fold stats for fast exact 3-fold primal CV
        sse_by_a = np.zeros(len(LENS_ALPHAS), dtype=np.float64)
        oof_preds_by_a = {a: np.empty_like(Y) for a in LENS_ALPHAS}
        for kf in (0, 1, 2):
            tr_m = folds3 != kf
            va_m = ~tr_m
            mx = X[tr_m].mean(axis=0, keepdims=True)
            my = Y[tr_m].mean(axis=0, keepdims=True)
            Xc = X[tr_m] - mx
            Yc = Y[tr_m] - my
            XtX = Xc.T @ Xc
            XtY = Xc.T @ Yc
            Xv = X[va_m] - mx
            Yv = Y[va_m]
            for ai, a in enumerate(LENS_ALPHAS):
                W = np.linalg.solve(XtX + float(a) * I_d, XtY)
                P = my + Xv @ W
                oof_preds_by_a[a][va_m] = P
                sse_by_a[ai] += float(np.sum((Yv - P) ** 2))
        best_ai = int(np.argmin(sse_by_a))
        best_a = LENS_ALPHAS[best_ai]
        sst = float(np.sum((Y - Y.mean(axis=0, keepdims=True)) ** 2))
        oof_r2 = 1.0 - float(sse_by_a[best_ai]) / max(1e-12, sst)

        # Final fit on all 200k tokens at selected penalty
        mx_all = X.mean(axis=0, keepdims=True)
        my_all = Y.mean(axis=0, keepdims=True)
        Xc_all = X - mx_all
        Yc_all = Y - my_all
        W_all = np.linalg.solve(Xc_all.T @ Xc_all + float(best_a) * I_d, Xc_all.T @ Yc_all)
        lenses_gpu[b] = (
            torch.tensor(mx_all[0], dtype=torch.float32, device=dev),
            torch.tensor(W_all, dtype=torch.float32, device=dev),
            torch.tensor(my_all[0], dtype=torch.float32, device=dev),
        )
        lens_meta["by_block"][f"L{b}"] = {
            "selected_lambda": float(best_a),
            "heldout_3fold_oof_r2_frob": round(oof_r2, 5),
            "oof_r2_by_lambda": {str(a): round(1.0 - float(sse_by_a[i]) / max(1e-12, sst), 5) for i, a in enumerate(LENS_ALPHAS)},
        }
        print(f"  [P-LENS FIT L{b}] lambda*={best_a} | 3-fold OOF R2_frob={oof_r2:.5f}", flush=True)
        del oof_preds_by_a
    del X_buf, Y
    gc.collect()
    lens_meta["fit_elapsed_sec"] = round(time.time() - t0, 1)
    return lenses_gpu, lens_meta


def _score_query_nll_with_optional_lenses_fp32(
    model, prefixes: list, queries: list, tok, pad_id: int, dev, T_grid, batch_size: int = 4, lenses_gpu: dict = None
):
    """Score exact per-item raw & per-T NLL on Q's tokens ONLY from real output AND (optionally) through
    closed-form Ridge lenses `L_14, L_19, L_23` in ONE GPU forward pass!"""
    n = len(queries)
    nT = len(T_grid)
    keys = ["real"] + ([f"L{b}" for b in LENS_BLOCKS] if lenses_gpu else [])
    item_nll_T = {k: np.zeros((n, nT), dtype=np.float64) for k in keys}
    item_raw_sum = {k: np.zeros(n, dtype=np.float64) for k in keys}
    item_tok = np.zeros(n, dtype=np.int64)

    full_seqs, q_starts = [], []
    for pref, q in zip(prefixes, queries):
        if pref:
            p_ids = tok.encode(pref + "\n\n", add_special_tokens=False)
            full_ids = tok.encode(pref + "\n\n" + q, add_special_tokens=False)[:768]
            q_st = max(1, min(len(full_ids) - 1, len(p_ids)))
        else:
            full_ids = tok.encode(q, add_special_tokens=False)[:768]
            q_st = 1
        full_seqs.append(full_ids)
        q_starts.append(q_st)

    captured = {b: [] for b in LENS_BLOCKS}
    hooks = []
    if lenses_gpu:
        for b in LENS_BLOCKS:
            def _mk(bi):
                def _hk(_m, _i, out):
                    h = out[0] if isinstance(out, tuple) else out
                    captured[bi].append(h.detach())
                return _hk
            hooks.append(model.model.layers[b].register_forward_hook(_mk(b)))

    try:
        with torch.no_grad():
            for st in range(0, n, batch_size):
                ed = min(n, st + batch_size)
                b_seqs = full_seqs[st:ed]
                b_qst = q_starts[st:ed]
                mx = max(len(s) for s in b_seqs)
                inp = torch.full((len(b_seqs), mx), pad_id, dtype=torch.long, device=dev)
                am = torch.zeros((len(b_seqs), mx), dtype=torch.long, device=dev)
                for bi, s in enumerate(b_seqs):
                    inp[bi, : len(s)] = torch.tensor(s, dtype=torch.long, device=dev)
                    am[bi, : len(s)] = 1
                if lenses_gpu:
                    for b in LENS_BLOCKS:
                        captured[b].clear()
                logits = model(input_ids=inp, attention_mask=am, use_cache=False).logits.float()
                for bi, (s, qs) in enumerate(zip(b_seqs, b_qst)):
                    gi = st + bi
                    L = len(s)
                    if L <= qs:
                        continue
                    sl_t = inp[bi, qs:L]
                    item_tok[gi] = int(sl_t.numel())
                    sl_l = logits[bi, qs - 1 : L - 1, :]
                    item_raw_sum["real"][gi] = F.cross_entropy(sl_l, sl_t, reduction="sum").item()
                    for ti, T in enumerate(T_grid):
                        item_nll_T["real"][gi, ti] = F.cross_entropy(sl_l / float(T), sl_t, reduction="sum").item()

                    if lenses_gpu:
                        for b in LENS_BLOCKS:
                            mu_b, W_b, mu_27 = lenses_gpu[b]
                            hb = captured[b][-1][bi, qs - 1 : L - 1, :].float()
                            h27_hat = (hb - mu_b) @ W_b + mu_27
                            ll_b = model.lm_head(model.model.norm(h27_hat)).float()
                            lk = f"L{b}"
                            item_raw_sum[lk][gi] = F.cross_entropy(ll_b, sl_t, reduction="sum").item()
                            for ti, T in enumerate(T_grid):
                                item_nll_T[lk][gi, ti] = F.cross_entropy(ll_b / float(T), sl_t, reduction="sum").item()
    finally:
        for hk in hooks:
            hk.remove()

    tok_safe = np.maximum(1, item_tok).astype(np.float64)
    out = {}
    for k in keys:
        out[k] = {
            "raw_mean_per_item": item_raw_sum[k] / tok_safe,
            "cv2_mean_per_item": _cv2_from_item_nll_T(item_nll_T[k], item_tok),
            "item_nll_T": item_nll_T[k],
            "item_tok": item_tok,
        }
    return out


def _score_held_view_nll_fp32(model, seqs: list, groups: list, pad_id: int, dev, T_grid, batch_size: int = 4, lenses_gpu: dict = None):
    """Score exact raw & 2-fold group-aware cv2 next-token NLL on a held view (`held_myth` or `wikitext2`),
    optionally also decoding through `P-lens` `L_14, L_19, L_23` in the SAME pass!"""
    n = len(seqs)
    nT = len(T_grid)
    keys = ["real"] + ([f"L{b}" for b in LENS_BLOCKS] if lenses_gpu else [])
    item_nll_T = {k: np.zeros((n, nT), dtype=np.float64) for k in keys}
    item_raw_sum = {k: np.zeros(n, dtype=np.float64) for k in keys}
    item_tok = np.zeros(n, dtype=np.int64)

    captured = {b: [] for b in LENS_BLOCKS}
    hooks = []
    if lenses_gpu:
        for b in LENS_BLOCKS:
            def _mk(bi):
                def _hk(_m, _i, out):
                    h = out[0] if isinstance(out, tuple) else out
                    captured[bi].append(h.detach())
                return _hk
            hooks.append(model.model.layers[b].register_forward_hook(_mk(b)))

    try:
        with torch.no_grad():
            for st in range(0, n, batch_size):
                ed = min(n, st + batch_size)
                b_seqs = seqs[st:ed]
                mx = max(len(s) for s in b_seqs)
                inp = torch.full((len(b_seqs), mx), pad_id, dtype=torch.long, device=dev)
                am = torch.zeros((len(b_seqs), mx), dtype=torch.long, device=dev)
                for bi, s in enumerate(b_seqs):
                    inp[bi, : len(s)] = torch.tensor(s, dtype=torch.long, device=dev)
                    am[bi, : len(s)] = 1
                if lenses_gpu:
                    for b in LENS_BLOCKS:
                        captured[b].clear()
                logits = model(input_ids=inp, attention_mask=am, use_cache=False).logits.float()
                for bi, s in enumerate(b_seqs):
                    gi = st + bi
                    L = len(s)
                    if L < 2:
                        continue
                    sl_t = inp[bi, 1:L]
                    item_tok[gi] = int(sl_t.numel())
                    sl_l = logits[bi, : L - 1, :]
                    item_raw_sum["real"][gi] = F.cross_entropy(sl_l, sl_t, reduction="sum").item()
                    for ti, T in enumerate(T_grid):
                        item_nll_T["real"][gi, ti] = F.cross_entropy(sl_l / float(T), sl_t, reduction="sum").item()
                    if lenses_gpu:
                        for b in LENS_BLOCKS:
                            mu_b, W_b, mu_27 = lenses_gpu[b]
                            hb = captured[b][-1][bi, : L - 1, :].float()
                            h27_hat = (hb - mu_b) @ W_b + mu_27
                            ll_b = model.lm_head(model.model.norm(h27_hat)).float()
                            lk = f"L{b}"
                            item_raw_sum[lk][gi] = F.cross_entropy(ll_b, sl_t, reduction="sum").item()
                            for ti, T in enumerate(T_grid):
                                item_nll_T[lk][gi, ti] = F.cross_entropy(ll_b / float(T), sl_t, reduction="sum").item()
    finally:
        for hk in hooks:
            hk.remove()

    tot_tok = max(1, int(item_tok.sum()))
    return {
        k: {
            "raw_nll": round(float(item_raw_sum[k].sum()) / float(tot_tok), 6),
            "cv2_nll": round(_cv2_aggregate_nll(item_nll_T[k], item_tok, groups=groups), 6),
        }
        for k in keys
    }


def _pack_spi_slice(r_none: dict, r_ana: dict, r_dis: dict, mask: np.ndarray = None) -> dict:
    """Compute exact SPI and context NLLs (`cv2` calibrated strictly within `mask` + `raw`)."""
    m = np.ones(len(r_none["item_tok"]), dtype=bool) if mask is None else np.asarray(mask, dtype=bool)
    n_cv2 = _cv2_from_item_nll_T(r_none["item_nll_T"][m], r_none["item_tok"][m])
    a_cv2 = _cv2_from_item_nll_T(r_ana["item_nll_T"][m], r_ana["item_tok"][m])
    d_cv2 = _cv2_from_item_nll_T(r_dis["item_nll_T"][m], r_dis["item_tok"][m])
    n_raw = r_none["raw_mean_per_item"][m]
    a_raw = r_ana["raw_mean_per_item"][m]
    d_raw = r_dis["raw_mean_per_item"][m]
    return {
        "spi_cv2": d_cv2 - a_cv2,
        "spi_raw": d_raw - a_raw,
        "nll_none_cv2": n_cv2,
        "nll_analogy_cv2": a_cv2,
        "nll_distractor_cv2": d_cv2,
        "nll_none_raw": n_raw,
        "nll_analogy_raw": a_raw,
        "nll_distractor_raw": d_raw,
    }


def _eval_model_spi_and_lenses(
    model, clean_by_cat: dict, fvn_all: list, fvn_clean_mask: np.ndarray, fvn_ndrop_mask: np.ndarray,
    tok, pad_id: int, dev, T_grid, batch_size: int = 4, lenses_gpu: dict = None
):
    """Score real-output SPI across all 4 clean ARN categories + far_vs_near secondary strata AND P-lens on far_vs_near."""
    out_real = {}
    out_lens = {f"L{b}": {} for b in LENS_BLOCKS} if lenses_gpu else None

    qs_f = [it["query"] for it in fvn_all]
    as_f = [it["analogy"] for it in fvn_all]
    ns_f = [it["distractor"] for it in fvn_all]
    r_none_f = _score_query_nll_with_optional_lenses_fp32(model, [""] * len(fvn_all), qs_f, tok, pad_id, dev, T_grid, batch_size=batch_size, lenses_gpu=lenses_gpu)
    r_ana_f = _score_query_nll_with_optional_lenses_fp32(model, as_f, qs_f, tok, pad_id, dev, T_grid, batch_size=batch_size, lenses_gpu=lenses_gpu)
    r_dis_f = _score_query_nll_with_optional_lenses_fp32(model, ns_f, qs_f, tok, pad_id, dev, T_grid, batch_size=batch_size, lenses_gpu=lenses_gpu)

    out_real["far_vs_near"] = _pack_spi_slice(r_none_f["real"], r_ana_f["real"], r_dis_f["real"], fvn_clean_mask)
    out_real["far_vs_near_all_254"] = _pack_spi_slice(r_none_f["real"], r_ana_f["real"], r_dis_f["real"], None)
    out_real["far_vs_near_name_dropped_156"] = _pack_spi_slice(r_none_f["real"], r_ana_f["real"], r_dis_f["real"], fvn_ndrop_mask)

    if lenses_gpu:
        for b in LENS_BLOCKS:
            lk = f"L{b}"
            out_lens[lk]["far_vs_near"] = _pack_spi_slice(r_none_f[lk], r_ana_f[lk], r_dis_f[lk], fvn_clean_mask)
            out_lens[lk]["far_vs_near_all_254"] = _pack_spi_slice(r_none_f[lk], r_ana_f[lk], r_dis_f[lk], None)
            out_lens[lk]["far_vs_near_name_dropped_156"] = _pack_spi_slice(r_none_f[lk], r_ana_f[lk], r_dis_f[lk], fvn_ndrop_mask)

    for cat in ("far_vs_far", "near_vs_near", "near_vs_far"):
        lst = clean_by_cat[cat]
        qs = [it["query"] for it in lst]
        as_ = [it["analogy"] for it in lst]
        ns = [it["distractor"] for it in lst]
        r_none = _score_query_nll_with_optional_lenses_fp32(model, [""] * len(lst), qs, tok, pad_id, dev, T_grid, batch_size=batch_size, lenses_gpu=None)
        r_ana = _score_query_nll_with_optional_lenses_fp32(model, as_, qs, tok, pad_id, dev, T_grid, batch_size=batch_size, lenses_gpu=None)
        r_dis = _score_query_nll_with_optional_lenses_fp32(model, ns, qs, tok, pad_id, dev, T_grid, batch_size=batch_size, lenses_gpu=None)
        out_real[cat] = _pack_spi_slice(r_none["real"], r_ana["real"], r_dis["real"], None)
    return out_real, out_lens


def _eval_fvn_r1_L19_fp32(model, fvn_uniq_texts: list, fvn_txt_to_idx: dict, fvn_clean: list, fvn_all: list, tok, pad_id: int, dev, batch_size: int = 8):
    """Exact R1 centered margin at block L19 (`last_token`) on clean 98 & all 254 `far_vs_near` triples (for P-dose)."""
    pos_d, _ = r1rep.extract_three_positions_fp32(model, fvn_uniq_texts, tok, pad_id, dev, blocks=(19,), batch_size=batch_size)
    H19 = pos_d["last_token"][19]
    sc_c = r1rep._score_triples_from_state_table(H19, fvn_clean, fvn_txt_to_idx)["centered_margin"]
    sc_a = r1rep._score_triples_from_state_table(H19, fvn_all, fvn_txt_to_idx)["centered_margin"]
    return sc_c, sc_a


def _dose_ols_slope_boot(diff_by_s: list, s_vals: tuple, n_boot: int = 10000, seed: int = 77000) -> dict:
    """Exact OLS slope of item-level contrast `(N_items,)` across dose multipliers `s_vals` with 10k item-bootstrap 95% CI."""
    s_arr = np.asarray(s_vals, dtype=np.float64)
    sc = s_arr - s_arr.mean()
    w = sc / float(np.sum(sc ** 2))  # linear weights such that sum_m w_m * y_m == OLS slope
    M = np.stack([np.asarray(v, dtype=np.float64) for v in diff_by_s], axis=1)  # (N_items, n_s)
    item_slopes = M @ w  # (N_items,)
    obs = float(item_slopes.mean())
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(item_slopes), size=(n_boot, len(item_slopes)))
    boots = item_slopes[idx].mean(axis=1)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return {
        "slope_per_unit_s": round(obs, 6),
        "ci95": [round(float(lo), 6), round(float(hi), 6)],
        "sig_gt_0": bool(lo > 0.0),
        "sig_lt_0": bool(hi < 0.0),
        "means_by_s": {str(sv): round(float(M[:, mi].mean()), 6) for mi, sv in enumerate(s_vals)},
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--r1-rep-report", type=Path, required=True, help="Committed Test R1-rep report JSON (MANDATORY CONDITION GATE)")
    ap.add_argument("--arn-csv", type=Path, required=True, help="External path to ARN CSV (kept strictly outside git)")
    ap.add_argument("--all4-texts-jsonl", type=Path, default=EXP263_DIR / "cache" / "all4_train_texts.jsonl")
    ap.add_argument("--adapters-dir", type=Path, default=EXP263_DIR / "results_phase_a_isolation" / "adapters")
    ap.add_argument("--out-json", type=Path, default=JPL_V4 / "exploratory_test_p_structural_priming_report.json")
    ap.add_argument("--batch-size", type=int, default=4)
    args = ap.parse_args()

    t0 = time.time()
    assert args.r1_rep_report.exists(), f"CONDITION GATE FAILED: missing Test R1-rep report: {args.r1_rep_report}"
    r1_rep = json.loads(args.r1_rep_report.read_text())
    if not bool(r1_rep.get("primary_endpoint_locked", {}).get("replicated", False)):
        raise SystemExit(
            "[TEST_P BLOCKED BY CONDITION GATE] Test R1-rep primary endpoint did NOT replicate; "
            "Test P, P-dose, and P-lens are strictly conditional on R1-rep replication and MUST NOT RUN."
        )

    import run_phase_a_isolation_stage1_cuda as s1
    import eval_rigorous as ev
    import exp258_code_lattice_train_cuda as base258

    audit_summary, clean_by_cat, all_by_cat, _name_dropped_by_cat = r1rep.run_arn_leak_audit(
        args.arn_csv, args.all4_texts_jsonl, out_audit_json=None, return_all=True
    )
    fvn_all = all_by_cat["far_vs_near"]
    fvn_clean = clean_by_cat["far_vs_near"]
    fvn_clean_mask = np.array([bool(it["is_clean"]) for it in fvn_all], dtype=bool)
    fvn_ndrop_mask = np.array([bool(it["hit_proper_name"] and not it["hit_13gram"]) for it in fvn_all], dtype=bool)
    fvn_uniq_texts = sorted({t for it in fvn_all for t in (it["query"], it["analogy"], it["distractor"])})
    fvn_txt_to_idx = {t: i for i, t in enumerate(fvn_uniq_texts)}

    for arm in ARMS_STAGE1:
        for sd in SEEDS:
            assert (args.adapters_dir / f"{arm}_s{sd}.pt").exists(), f"Missing saved adapter {arm}_s{sd}.pt"

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id

    # Load exact Stage 1 held_myth & wikitext2 views for P-dose & P-lens held NLL cost!
    paths = ev.default_paths()
    exp258_dir = EXP263_DIR.parent / "exp258_code_lattice"
    d_c = dict(np.load(exp258_dir / "targets_qwen600m_code_lattice_30_50_70.npz", allow_pickle=True))
    d_m_eval = dict(np.load(EXP263_DIR / "cache" / "targets_myth_epic_31b_gpa_gcca.npz", allow_pickle=True))
    sets = s1.load_all_5_sets(tok, base258.EXP257_DATA, paths["plato_dir"], d_c, d_m_eval)
    hm_seqs, hm_grps = sets["held_myth"]
    wt_seqs, wt_grps = sets["wikitext2"]

    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.float32).to(dev)
    model.eval()

    guard_seqs = [tok.encode(it["query"], add_special_tokens=False)[:128] for it in fvn_clean[:4]]
    guard_tuple = s1.capture_unwrapped_guard_logits(model, guard_seqs, pad_id, dev)

    # 1. Fit P-lens closed-form Ridge translators on BASE model ONLY!
    lenses_gpu, lens_fit_meta = fit_base_ridge_lenses_fp32(
        model, args.all4_texts_jsonl, tok, pad_id, dev, batch_size=max(4, args.batch_size)
    )

    # 2. Evaluate BASE model (Test P + P-lens + held NLL + base L19 R1 for P-dose)
    base_real, base_lens = _eval_model_spi_and_lenses(
        model, clean_by_cat, fvn_all, fvn_clean_mask, fvn_ndrop_mask, tok, pad_id, dev, s1.T_GRID,
        batch_size=args.batch_size, lenses_gpu=lenses_gpu,
    )
    base_hm_nll = _score_held_view_nll_fp32(model, hm_seqs, hm_grps, pad_id, dev, s1.T_GRID, batch_size=args.batch_size, lenses_gpu=lenses_gpu)
    base_wt_nll = _score_held_view_nll_fp32(model, wt_seqs, wt_grps, pad_id, dev, s1.T_GRID, batch_size=args.batch_size, lenses_gpu=lenses_gpu)
    base_r1_c, base_r1_a = _eval_fvn_r1_L19_fp32(model, fvn_uniq_texts, fvn_txt_to_idx, fvn_clean, fvn_all, tok, pad_id, dev, batch_size=max(4, args.batch_size))
    print(
        f"[TEST_P:BASE] fvn clean(n={int(fvn_clean_mask.sum())}) SPI_cv2={base_real['far_vs_near']['spi_cv2'].mean():+.5f} "
        f"| held_myth raw={base_hm_nll['real']['raw_nll']:.5f} | wt2 raw={base_wt_nll['real']['raw_nll']:.5f}",
        flush=True,
    )

    arm_keys = list(ARMS_STAGE1) + ["posthoc_only_G1_pure_jpl", "posthoc_only_G1_pure_shuf"]
    metrics = ("spi_cv2", "spi_raw", "nll_none_cv2", "nll_analogy_cv2", "nll_distractor_cv2", "nll_none_raw", "nll_analogy_raw", "nll_distractor_raw")
    eval_keys_lengths = {
        "far_vs_near": int(fvn_clean_mask.sum()),
        "far_vs_near_all_254": len(fvn_all),
        "far_vs_near_name_dropped_156": int(fvn_ndrop_mask.sum()),
        "far_vs_far": len(clean_by_cat["far_vs_far"]),
        "near_vs_near": len(clean_by_cat["near_vs_near"]),
        "near_vs_far": len(clean_by_cat["near_vs_far"]),
    }
    arm_store = {ek: {mk: {ak: np.zeros((len(SEEDS), nlen), dtype=np.float64) for ak in arm_keys} for mk in metrics} for ek, nlen in eval_keys_lengths.items()}
    lens_eval_lens = {k: eval_keys_lengths[k] for k in ("far_vs_near", "far_vs_near_all_254", "far_vs_near_name_dropped_156")}
    lens_store = {
        f"L{b}": {ek: {mk: {ak: np.zeros((len(SEEDS), nlen), dtype=np.float64) for ak in arm_keys} for mk in metrics} for ek, nlen in lens_eval_lens.items()}
        for b in LENS_BLOCKS
    }
    held_nll_store = {v: {ak: [] for ak in arm_keys} for v in ("held_myth", "wikitext2")}

    # P-dose storage for pure_jpl & pure_shuf (all_on & only_G1_L2_8) across DOSE_SCALES
    dose_arms = ("pure_jpl_all_on", "pure_shuf_all_on", "pure_jpl_only_G1_L2_8", "pure_shuf_only_G1_L2_8")
    dose_store = {
        da: {
            s: {
                "r1_L19_clean": np.zeros((len(SEEDS), len(fvn_clean)), dtype=np.float64),
                "r1_L19_all": np.zeros((len(SEEDS), len(fvn_all)), dtype=np.float64),
                "spi_cv2_clean": np.zeros((len(SEEDS), len(fvn_clean)), dtype=np.float64),
                "spi_raw_clean": np.zeros((len(SEEDS), len(fvn_clean)), dtype=np.float64),
                "spi_cv2_all": np.zeros((len(SEEDS), len(fvn_all)), dtype=np.float64),
                "spi_raw_all": np.zeros((len(SEEDS), len(fvn_all)), dtype=np.float64),
                "held_myth_nll": [],
                "wikitext2_nll": [],
            }
            for s in DOSE_SCALES
        }
        for da in dose_arms
    }

    wrappers = s1.attach_lora_wrappers(model, rank=16)
    n_guards = 0
    max_gdiff = 0.0
    try:
        for arm in ARMS_STAGE1:
            for si, sd in enumerate(SEEDS):
                st = torch.load(args.adapters_dir / f"{arm}_s{sd}.pt", map_location="cpu", weights_only=True)
                b_scales = s1.load_adapter_into_wrappers(wrappers, st, dev)
                tg = s1.verify_lora_toggle_guard(model, wrappers, b_scales, guard_tuple, dev, label=f"TEST_P:{arm}_s{sd}")
                n_guards += 1
                max_gdiff = max(max_gdiff, float(tg["all_off_max_abs_diff_vs_unwrapped_fp32"]))

                def _run_primary_and_lens_for_key(ak_store: str, only_g1: bool):
                    for tag, li, _, _, w in wrappers:
                        w.scale = float(b_scales[tag])
                        w.enabled = bool(2 <= int(li) <= 8) if only_g1 else True
                    res_r, res_l = _eval_model_spi_and_lenses(
                        model, clean_by_cat, fvn_all, fvn_clean_mask, fvn_ndrop_mask, tok, pad_id, dev, s1.T_GRID,
                        batch_size=args.batch_size, lenses_gpu=lenses_gpu,
                    )
                    for ek in eval_keys_lengths:
                        for mk in metrics:
                            arm_store[ek][mk][ak_store][si] = res_r[ek][mk]
                    for b in LENS_BLOCKS:
                        lk = f"L{b}"
                        for ek in lens_eval_lens:
                            for mk in metrics:
                                lens_store[lk][ek][mk][ak_store][si] = res_l[lk][ek][mk]
                    hm_r = _score_held_view_nll_fp32(model, hm_seqs, hm_grps, pad_id, dev, s1.T_GRID, batch_size=args.batch_size, lenses_gpu=lenses_gpu)
                    wt_r = _score_held_view_nll_fp32(model, wt_seqs, wt_grps, pad_id, dev, s1.T_GRID, batch_size=args.batch_size, lenses_gpu=lenses_gpu)
                    held_nll_store["held_myth"][ak_store].append(hm_r)
                    held_nll_store["wikitext2"][ak_store].append(wt_r)
                    return res_r, hm_r["real"], wt_r["real"]

                res_r_all, hm_all_1, wt_all_1 = _run_primary_and_lens_for_key(arm, only_g1=False)

                if arm in POSTHOC_ARMS:
                    is_jpl = arm.startswith("pure_jpl")
                    ph_key = "posthoc_only_G1_pure_jpl" if is_jpl else "posthoc_only_G1_pure_shuf"
                    res_r_g1, hm_g1_1, wt_g1_1 = _run_primary_and_lens_for_key(ph_key, only_g1=True)

                    # Item 1 (P-dose): scale LoRA contribution by s in {0.5, 1.0, 1.5, 2.0, 3.0} for all_on & only_G1_L2_8!
                    for cfg_lbl, only_g1, reuse_res, reuse_hm, reuse_wt in (
                        ("pure_jpl_all_on" if is_jpl else "pure_shuf_all_on", False, res_r_all, hm_all_1, wt_all_1),
                        ("pure_jpl_only_G1_L2_8" if is_jpl else "pure_shuf_only_G1_L2_8", True, res_r_g1, hm_g1_1, wt_g1_1),
                    ):
                        for s_mult in DOSE_SCALES:
                            for tag, li, _, _, w in wrappers:
                                w.scale = float(b_scales[tag]) * float(s_mult)
                                w.enabled = bool(2 <= int(li) <= 8) if only_g1 else True
                            r1_c, r1_a = _eval_fvn_r1_L19_fp32(
                                model, fvn_uniq_texts, fvn_txt_to_idx, fvn_clean, fvn_all, tok, pad_id, dev, batch_size=max(4, args.batch_size)
                            )
                            dose_store[cfg_lbl][s_mult]["r1_L19_clean"][si] = r1_c
                            dose_store[cfg_lbl][s_mult]["r1_L19_all"][si] = r1_a
                            if abs(s_mult - 1.0) < 1e-9:
                                dose_store[cfg_lbl][s_mult]["spi_cv2_clean"][si] = reuse_res["far_vs_near"]["spi_cv2"]
                                dose_store[cfg_lbl][s_mult]["spi_raw_clean"][si] = reuse_res["far_vs_near"]["spi_raw"]
                                dose_store[cfg_lbl][s_mult]["spi_cv2_all"][si] = reuse_res["far_vs_near_all_254"]["spi_cv2"]
                                dose_store[cfg_lbl][s_mult]["spi_raw_all"][si] = reuse_res["far_vs_near_all_254"]["spi_raw"]
                                dose_store[cfg_lbl][s_mult]["held_myth_nll"].append(reuse_hm)
                                dose_store[cfg_lbl][s_mult]["wikitext2_nll"].append(reuse_wt)
                            else:
                                qs_f = [it["query"] for it in fvn_all]
                                as_f = [it["analogy"] for it in fvn_all]
                                ns_f = [it["distractor"] for it in fvn_all]
                                rn = _score_query_nll_with_optional_lenses_fp32(model, [""] * len(fvn_all), qs_f, tok, pad_id, dev, s1.T_GRID, batch_size=args.batch_size, lenses_gpu=None)["real"]
                                ra = _score_query_nll_with_optional_lenses_fp32(model, as_f, qs_f, tok, pad_id, dev, s1.T_GRID, batch_size=args.batch_size, lenses_gpu=None)["real"]
                                rd = _score_query_nll_with_optional_lenses_fp32(model, ns_f, qs_f, tok, pad_id, dev, s1.T_GRID, batch_size=args.batch_size, lenses_gpu=None)["real"]
                                sl_c = _pack_spi_slice(rn, ra, rd, fvn_clean_mask)
                                sl_a = _pack_spi_slice(rn, ra, rd, None)
                                dose_store[cfg_lbl][s_mult]["spi_cv2_clean"][si] = sl_c["spi_cv2"]
                                dose_store[cfg_lbl][s_mult]["spi_raw_clean"][si] = sl_c["spi_raw"]
                                dose_store[cfg_lbl][s_mult]["spi_cv2_all"][si] = sl_a["spi_cv2"]
                                dose_store[cfg_lbl][s_mult]["spi_raw_all"][si] = sl_a["spi_raw"]
                                dose_store[cfg_lbl][s_mult]["held_myth_nll"].append(
                                    _score_held_view_nll_fp32(model, hm_seqs, hm_grps, pad_id, dev, s1.T_GRID, batch_size=args.batch_size, lenses_gpu=None)["real"]
                                )
                                dose_store[cfg_lbl][s_mult]["wikitext2_nll"].append(
                                    _score_held_view_nll_fp32(model, wt_seqs, wt_grps, pad_id, dev, s1.T_GRID, batch_size=args.batch_size, lenses_gpu=None)["real"]
                                )
                print(f"  [TEST_P+LENS+DOSE DONE] {arm} s{sd} ({time.time()-t0:.1f}s)", flush=True)
    finally:
        s1.detach_lora_wrappers(wrappers)

    # ---- Summarize Test P (Primary + Secondary Proper-Name Strata) ----
    by_cat_out = {}
    for ci, ek in enumerate(("far_vs_near", "far_vs_far", "near_vs_near", "near_vs_far", "far_vs_near_all_254", "far_vs_near_name_dropped_156")):
        by_cat_out[ek] = {
            mk: r1rep._summarize_arm_contrasts(base_real[ek][mk], arm_store[ek][mk], seed_base=60000 + ci * 2000 + mi * 150)
            for mi, mk in enumerate(metrics)
        }

    prim_cv2 = by_cat_out["far_vs_near"]["spi_cv2"]
    prim_raw = by_cat_out["far_vs_near"]["spi_raw"]
    flow_cv2 = bool(prim_cv2["pure_jpl_minus_shuf"]["item_boot"]["sig_gt_0"] and prim_cv2["pure_jpl_minus_plain_ce_norm054"]["item_boot"]["sig_gt_0"])
    flow_raw = bool(prim_raw["pure_jpl_minus_shuf"]["item_boot"]["sig_gt_0"] and prim_raw["pure_jpl_minus_plain_ce_norm054"]["item_boot"]["sig_gt_0"])

    stratum_diff_cv2 = r1rep._summarize_stratum_diff_all_contrasts(
        base_real["far_vs_near"]["spi_cv2"], arm_store["far_vs_near"]["spi_cv2"],
        base_real["far_vs_near_name_dropped_156"]["spi_cv2"], arm_store["far_vs_near_name_dropped_156"]["spi_cv2"],
        seed_base=160000,
    )
    stratum_diff_raw = r1rep._summarize_stratum_diff_all_contrasts(
        base_real["far_vs_near"]["spi_raw"], arm_store["far_vs_near"]["spi_raw"],
        base_real["far_vs_near_name_dropped_156"]["spi_raw"], arm_store["far_vs_near_name_dropped_156"]["spi_raw"],
        seed_base=161000,
    )

    # ---- Summarize P-lens (Item 2, secondary diagnostic) ----
    lens_summary = {
        "note": "The lens is fitted on base states and is an approximation: a diagnostic, not a model.",
        "fit_meta": lens_fit_meta,
        "real_output_reference_clean98_cv2": {
            "pure_jpl_minus_shuf": prim_cv2["pure_jpl_minus_shuf"],
            "pure_jpl_minus_plain_ce_norm054": prim_cv2["pure_jpl_minus_plain_ce_norm054"],
            "flow_shown": flow_cv2,
        },
        "held_next_token_nll_through_lenses": {
            "base": {"held_myth": base_hm_nll, "wikitext2": base_wt_nll},
            "arms_mean_5seeds": {
                v: {
                    ak: {
                        lk: {
                            "raw_nll": round(float(np.mean([x[lk]["raw_nll"] for x in held_nll_store[v][ak]])), 6),
                            "cv2_nll": round(float(np.mean([x[lk]["cv2_nll"] for x in held_nll_store[v][ak]])), 6),
                        }
                        for lk in (["real"] + [f"L{b}" for b in LENS_BLOCKS])
                    }
                    for ak in arm_keys
                }
                for v in ("held_myth", "wikitext2")
            },
        },
        "by_lens_block": {},
    }
    any_lens_flow_cv2 = False
    for bi, b in enumerate(LENS_BLOCKS):
        lk = f"L{b}"
        lens_summary["by_lens_block"][lk] = {}
        for ei, ek in enumerate(("far_vs_near", "far_vs_near_all_254", "far_vs_near_name_dropped_156")):
            lens_summary["by_lens_block"][lk][ek] = {
                mk: r1rep._summarize_arm_contrasts(base_lens[lk][ek][mk], lens_store[lk][ek][mk], seed_base=260000 + bi * 10000 + ei * 2000 + mi * 150)
                for mi, mk in enumerate(metrics)
            }
        lc98 = lens_summary["by_lens_block"][lk]["far_vs_near"]["spi_cv2"]
        l_flow = bool(lc98["pure_jpl_minus_shuf"]["item_boot"]["sig_gt_0"] and lc98["pure_jpl_minus_plain_ce_norm054"]["item_boot"]["sig_gt_0"])
        lens_summary["by_lens_block"][lk]["clean98_cv2_shows_both_contrasts"] = l_flow
        if l_flow:
            any_lens_flow_cv2 = True

    if any_lens_flow_cv2 and not flow_cv2:
        p_lens_reading = "A_LENS_YES_REAL_NO_LAST_BLOCKS_LOSE_IT_TEST_O_SUPPORTED"
    elif (not any_lens_flow_cv2) and (not flow_cv2):
        p_lens_reading = "B_NEITHER_LENS_NOR_REAL_PRACTICE_MATERIAL_ON_HARD_STOP_AGENDA"
    elif any_lens_flow_cv2 and flow_cv2:
        p_lens_reading = "C_BOTH_SHOW_IT_OUTPUT_FLOW_EXISTS"
    else:
        p_lens_reading = "REAL_YES_LENS_NO_NONLINEAR_OUTPUT_FLOW_EXISTS"
    lens_summary["pre_stated_reading"] = p_lens_reading

    # ---- Summarize P-dose (Item 1, secondary) ----
    def _mean_nll_delta(lst, base_dict):
        return {
            "raw_nll": round(float(np.mean([x["raw_nll"] for x in lst])), 6),
            "delta_raw_vs_base": round(float(np.mean([x["raw_nll"] - base_dict["raw_nll"] for x in lst])), 6),
            "cv2_nll": round(float(np.mean([x["cv2_nll"] for x in lst])), 6),
            "delta_cv2_vs_base": round(float(np.mean([x["cv2_nll"] - base_dict["cv2_nll"] for x in lst])), 6),
        }

    p_dose_summary = {"scales": list(DOSE_SCALES), "by_config": {}}
    for ci_cfg, (cfg_name, k_jpl, k_shuf) in enumerate((
        ("all_on", "pure_jpl_all_on", "pure_shuf_all_on"),
        ("only_G1_L2_8", "pure_jpl_only_G1_L2_8", "pure_shuf_only_G1_L2_8"),
    )):
        by_s = {}
        diffs_spi_cv2_c, diffs_spi_raw_c, diffs_r1_c = [], [], []
        diffs_spi_cv2_a, diffs_spi_raw_a, diffs_r1_a = [], [], []
        for si_s, s_mult in enumerate(DOSE_SCALES):
            dj = dose_store[k_jpl][s_mult]
            ds = dose_store[k_shuf][s_mult]
            d_r1_c = dj["r1_L19_clean"].mean(axis=0) - ds["r1_L19_clean"].mean(axis=0)
            d_r1_a = dj["r1_L19_all"].mean(axis=0) - ds["r1_L19_all"].mean(axis=0)
            d_sc_c = dj["spi_cv2_clean"].mean(axis=0) - ds["spi_cv2_clean"].mean(axis=0)
            d_sr_c = dj["spi_raw_clean"].mean(axis=0) - ds["spi_raw_clean"].mean(axis=0)
            d_sc_a = dj["spi_cv2_all"].mean(axis=0) - ds["spi_cv2_all"].mean(axis=0)
            d_sr_a = dj["spi_raw_all"].mean(axis=0) - ds["spi_raw_all"].mean(axis=0)
            diffs_r1_c.append(d_r1_c); diffs_r1_a.append(d_r1_a)
            diffs_spi_cv2_c.append(d_sc_c); diffs_spi_raw_c.append(d_sr_c)
            diffs_spi_cv2_a.append(d_sc_a); diffs_spi_raw_a.append(d_sr_a)
            sb_d = 350000 + ci_cfg * 10000 + si_s * 500
            by_s[str(s_mult)] = {
                "clean_98": {
                    "r1_L19_jpl_minus_base": tr.paired_item_boot_ci(dj["r1_L19_clean"].mean(axis=0), base_r1_c, seed=sb_d + 1),
                    "r1_L19_jpl_minus_shuf": tr.paired_item_boot_ci(dj["r1_L19_clean"].mean(axis=0), ds["r1_L19_clean"].mean(axis=0), seed=sb_d + 2),
                    "spi_cv2_jpl_minus_shuf": tr.paired_item_boot_ci(dj["spi_cv2_clean"].mean(axis=0), ds["spi_cv2_clean"].mean(axis=0), seed=sb_d + 3),
                    "spi_raw_jpl_minus_shuf": tr.paired_item_boot_ci(dj["spi_raw_clean"].mean(axis=0), ds["spi_raw_clean"].mean(axis=0), seed=sb_d + 4),
                },
                "all_254": {
                    "r1_L19_jpl_minus_base": tr.paired_item_boot_ci(dj["r1_L19_all"].mean(axis=0), base_r1_a, seed=sb_d + 11),
                    "r1_L19_jpl_minus_shuf": tr.paired_item_boot_ci(dj["r1_L19_all"].mean(axis=0), ds["r1_L19_all"].mean(axis=0), seed=sb_d + 12),
                    "spi_cv2_jpl_minus_shuf": tr.paired_item_boot_ci(dj["spi_cv2_all"].mean(axis=0), ds["spi_cv2_all"].mean(axis=0), seed=sb_d + 13),
                    "spi_raw_jpl_minus_shuf": tr.paired_item_boot_ci(dj["spi_raw_all"].mean(axis=0), ds["spi_raw_all"].mean(axis=0), seed=sb_d + 14),
                },
                "held_nll_cost": {
                    "pure_jpl_held_myth": _mean_nll_delta(dj["held_myth_nll"], base_hm_nll["real"]),
                    "pure_shuf_held_myth": _mean_nll_delta(ds["held_myth_nll"], base_hm_nll["real"]),
                    "pure_jpl_wikitext2": _mean_nll_delta(dj["wikitext2_nll"], base_wt_nll["real"]),
                    "pure_shuf_wikitext2": _mean_nll_delta(ds["wikitext2_nll"], base_wt_nll["real"]),
                },
            }
        p_dose_summary["by_config"][cfg_name] = {
            "by_scale": by_s,
            "slopes_vs_s": {
                "clean_98": {
                    "r1_L19_jpl_minus_shuf": _dose_ols_slope_boot(diffs_r1_c, DOSE_SCALES, seed=380000 + ci_cfg * 100 + 1),
                    "spi_cv2_jpl_minus_shuf": _dose_ols_slope_boot(diffs_spi_cv2_c, DOSE_SCALES, seed=380000 + ci_cfg * 100 + 2),
                    "spi_raw_jpl_minus_shuf": _dose_ols_slope_boot(diffs_spi_raw_c, DOSE_SCALES, seed=380000 + ci_cfg * 100 + 3),
                },
                "all_254": {
                    "r1_L19_jpl_minus_shuf": _dose_ols_slope_boot(diffs_r1_a, DOSE_SCALES, seed=380000 + ci_cfg * 100 + 11),
                    "spi_cv2_jpl_minus_shuf": _dose_ols_slope_boot(diffs_spi_cv2_a, DOSE_SCALES, seed=380000 + ci_cfg * 100 + 12),
                    "spi_raw_jpl_minus_shuf": _dose_ols_slope_boot(diffs_spi_raw_a, DOSE_SCALES, seed=380000 + ci_cfg * 100 + 13),
                },
            },
        }

    report = {
        "status": "EXPLORATORY_UNREGISTERED",
        "exploratory_only": True,
        "test": "TEST_P_STRUCTURAL_PRIMING_AND_P_LENS_AND_P_DOSE_ARN",
        "condition_gate_verified_r1_rep_replicated": True,
        "model_id": MODEL_ID,
        "dtype": "float32",
        "gpu_name": gpu_name,
        "toggle_guard_verified_on_every_load": True,
        "n_toggle_guard_checks": n_guards,
        "max_abs_toggle_guard_diff": float(f"{max_gdiff:.3e}"),
        "leak_audit_counts": {k: v for k, v in audit_summary.items() if k != "dropped_triples"},
        "primary_endpoint_locked": {
            "endpoint": "SPI = NLL(Q | N) - NLL(Q | A) on 98 clean far_vs_near (far-analogy vs near-disanalogy)",
            "n_triples": audit_summary["clean_by_category"]["far_vs_near"],
            "cv2_base_spi": prim_cv2["base"],
            "cv2_pure_jpl_minus_shuf": prim_cv2["pure_jpl_minus_shuf"],
            "cv2_pure_jpl_minus_plain_ce_norm054": prim_cv2["pure_jpl_minus_plain_ce_norm054"],
            "raw_base_spi": prim_raw["base"],
            "raw_pure_jpl_minus_shuf": prim_raw["pure_jpl_minus_shuf"],
            "raw_pure_jpl_minus_plain_ce_norm054": prim_raw["pure_jpl_minus_plain_ce_norm054"],
            "flow_shown_cv2_primary": flow_cv2,
            "flow_shown_raw": flow_raw,
            "verdict": "OUTPUT_FLOW_SHOWN" if flow_cv2 else "NO_OUTPUT_FLOW_CANDIDATE_FOR_TEST_O_AT_REVIEW",
        },
        "pre_declared_secondary_proper_name_sensitivity_far_vs_near": {
            "i_all_254_far_vs_near_13gram_only": {
                "n_triples": len(fvn_all),
                "spi_cv2": by_cat_out["far_vs_near_all_254"]["spi_cv2"],
                "spi_raw": by_cat_out["far_vs_near_all_254"]["spi_raw"],
            },
            "ii_name_dropped_156_far_vs_near": {
                "n_triples": int(fvn_ndrop_mask.sum()),
                "spi_cv2": by_cat_out["far_vs_near_name_dropped_156"]["spi_cv2"],
                "spi_raw": by_cat_out["far_vs_near_name_dropped_156"]["spi_raw"],
            },
            "iii_clean_98_minus_name_dropped_156_bootstrap": {
                "spi_cv2": stratum_diff_cv2,
                "spi_raw": stratum_diff_raw,
            },
        },
        "secondary_p_lens_diagnostic": lens_summary,
        "secondary_p_dose_multiplier": p_dose_summary,
        "by_category": {k: by_cat_out[k] for k in ("far_vs_near", "far_vs_far", "near_vs_near", "near_vs_far")},
        "elapsed_sec": round(time.time() - t0, 1),
    }

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    txt = json.dumps(report, indent=2)
    if len(txt.encode("utf-8")) > 1_800_000:
        txt = json.dumps(report, separators=(",", ":"))
    args.out_json.write_text(txt)
    print(
        f"\n[TEST_P+LENS+DOSE DONE] verdict={report['primary_endpoint_locked']['verdict']} | "
        f"p_lens={p_lens_reading} | saved -> {args.out_json} in {report['elapsed_sec']}s",
        flush=True,
    )


if __name__ == "__main__":
    main()
