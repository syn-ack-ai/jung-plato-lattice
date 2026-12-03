#!/usr/bin/env python3
"""
Exploratory Item 167 — R0: Teacher Traces and Activation Capture on T1c (Two Interleaved Chains, ZERO Training).
(Referee Note 2026-12-02 16:00 PT + Referee Correction 16:15 PT — Benjamin's reasoning-trajectory shape transfer.)

STATUS: EXPLORATORY_UNREGISTERED (NO training; pre-committed BEFORE running; base models ONLY:
`google/gemma-4-31B` and `google/gemma-4-E4B`, `bf16`, native single BOS; ZERO task text or
activations in git — counts, metrics, shortcut rates, and SHA-256 hashes only).

Exact Specification (16:00 PT + 16:15 PT):
  1. Task T1c (`item167_t1c_interleaved_chains.py`): TWO disjoint chains of length L each, randomly
     interleaved (rejecting strict alternation), fit lengths 2..4 (1,000 problems), test lengths
     2, 3, 4, 6, 8, 12, 16 (100/length, disjoint seeds), answers evenly over [-5L, 5L] (<=6% freq).
  2. Teacher (`google/gemma-4-31B` base, bf16, 4-shot, greedy): direct-answer & worked-trace
     accuracy across fit and all 7 test lengths; keep ONLY fit traces whose EVERY computed step
     value AND final answer are correct; report exact counts.
  3. Student (`google/gemma-4-E4B` base, bf16, 4-shot, greedy): direct-answer & worked-trace
     accuracy across all 7 test lengths.
  4. Shortcut checks (16:15 PT): report BOTH `shortcut_sum_all` (sum of every number written) and
     `shortcut_parity` (sum over asked chain's strict-alternation parity positions) match rates and
     the `>= 3x` "uses a shortcut" flag for every model, mode, and length, beside the 1,000/length audit.
  5. Outside-git fp16 activation capture (exact B=1 unpadded, zero padding bleed):
     (i)  For kept fit traces: teacher's L29..L33 band at EVERY trace token (per-layer if < 4 GB total,
          otherwise band mean — exact 16:00 PT rule);
     (ii) For ALL kept fit and step-correct test traces: teacher states at EVERY computed step-end
          token (2nd statement onward of each chain) at L29..L33 AND 30/50/70/85% depth grid
          (L18, L30, L41, L50 -> 8 unique layers), plus token-to-step & chain maps.
  6. Locked Task-Difficulty Gate (stated BEFORE running):
     Usable if teacher worked >= 0.80 and E4B direct <= 0.40 at L=8 (else read L=12 and L=16).
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np
import torch
from transformers import StoppingCriteria, StoppingCriteriaList

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import extract_partb_108_109_110_111_113b_cuda as PB
import item167_t1c_interleaved_chains as T1C

TEACHER_HF_ID = "google/gemma-4-31B"
STUDENT_HF_ID = "google/gemma-4-E4B"
TEACHER_BAND_157 = (29, 30, 31, 32, 33)
DEPTH_GRID_PCTS = (30, 50, 70, 85)
TEACHER_DEPTH_GRID_LAYERS = (18, 30, 41, 50)
TEACHER_ALL_LAYERS = tuple(sorted(set(TEACHER_BAND_157) | set(TEACHER_DEPTH_GRID_LAYERS)))  # 8 layers
GATE_TEACHER_MIN_WORKED = 0.80
GATE_STUDENT_MAX_DIRECT = 0.40
FIT_BAND_PER_LAYER_MAX_BYTES = 4_000_000_000  # 4 GB per 16:00 PT rule


def _sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


class _BatchTraceStopCriteria(StoppingCriteria):
    def __init__(self, tok, prompt_width: int, mode: str):
        super().__init__()
        self.tok = tok
        self.prompt_width = int(prompt_width)
        self.mode = mode
        self.finished: list[bool] | None = None

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor, **kwargs) -> bool:
        bs = input_ids.shape[0]
        if self.finished is None:
            self.finished = [False] * bs
        gen_part = input_ids[:, self.prompt_width :]
        if gen_part.shape[1] < 2:
            return False
        for i in range(bs):
            if self.finished[i]:
                continue
            txt = self.tok.decode(gen_part[i].tolist(), skip_special_tokens=True)
            if self.mode == "direct":
                if "\n" in txt:
                    self.finished[i] = True
            else:
                if "\n\n" in txt or "\nProblem:" in txt:
                    self.finished[i] = True
                else:
                    for ln in txt.split("\n")[:-1]:
                        if T1C.ANS_LINE_RE.match(ln):
                            self.finished[i] = True
                            break
        return all(self.finished)


def _encode_single_native_bos(tok, text: str) -> list[int]:
    ids = tok.encode(text, add_special_tokens=False)
    bos_id = tok.bos_token_id
    if bos_id is not None and (not ids or ids[0] != int(bos_id)):
        ids = [int(bos_id)] + ids
    return ids


@torch.no_grad()
def _greedy_generate_texts(
    model,
    tok,
    prompts: list[str],
    max_new_tokens: int,
    mode: str,
    dev: torch.device,
    batch_size: int = 32,
    force_b1: bool = False,
) -> list[str]:
    model.eval()
    pad_id = int(tok.pad_token_id) if tok.pad_token_id is not None else int(tok.eos_token_id)
    id_seqs = [_encode_single_native_bos(tok, p) for p in prompts]
    n = len(id_seqs)
    outs = [""] * n
    eff_bs = 1 if force_b1 else max(1, int(batch_size))

    order = sorted(range(n), key=lambda i: len(id_seqs[i]))
    pos = 0
    while pos < n:
        chunk_idx = order[pos : pos + eff_bs]
        ml = max(len(id_seqs[i]) for i in chunk_idx)
        inp = torch.full((len(chunk_idx), ml), pad_id, dtype=torch.long, device=dev)
        att = torch.zeros((len(chunk_idx), ml), dtype=torch.long, device=dev)
        for bi, oi in enumerate(chunk_idx):
            s = id_seqs[oi]
            inp[bi, ml - len(s) :] = torch.tensor(s, dtype=torch.long, device=dev)
            att[bi, ml - len(s) :] = 1
        sc = StoppingCriteriaList([_BatchTraceStopCriteria(tok, ml, mode=mode)])
        try:
            with torch.autocast("cuda", dtype=torch.bfloat16):
                gen = model.generate(
                    input_ids=inp,
                    attention_mask=att,
                    max_new_tokens=int(max_new_tokens),
                    do_sample=False,
                    pad_token_id=pad_id,
                    use_cache=True,
                    stopping_criteria=sc,
                )
        except torch.OutOfMemoryError:
            del inp, att
            torch.cuda.empty_cache()
            if eff_bs == 1:
                raise
            eff_bs = max(1, eff_bs // 2)
            print(f"  [R0_T1C_GEN] OOM -> shrink batch_size={eff_bs}", flush=True)
            continue

        gen_new = gen[:, ml:].cpu().tolist()
        for bi, oi in enumerate(chunk_idx):
            outs[oi] = tok.decode(gen_new[bi], skip_special_tokens=True)
        del inp, att, gen
        pos += len(chunk_idx)
    return outs


def _verify_batch_vs_b1_parity(model, tok, prompts: list[str], max_new_tokens: int, mode: str, dev: torch.device) -> tuple[bool, int]:
    sample = prompts[: min(4, len(prompts))]
    b1_out = _greedy_generate_texts(model, tok, sample, max_new_tokens, mode, dev, batch_size=1, force_b1=True)
    b4_out = _greedy_generate_texts(model, tok, sample, max_new_tokens, mode, dev, batch_size=len(sample), force_b1=False)
    n_match = 0
    for a, b in zip(b1_out, b4_out):
        ok = (T1C.parse_direct_answer(a) == T1C.parse_direct_answer(b)) if mode == "direct" else (T1C.truncate_trace_at_answer(a) == T1C.truncate_trace_at_answer(b))
        if ok:
            n_match += 1
    return (n_match == len(sample)), n_match


def _binom_ci95(hits: np.ndarray, seed: int = 167010, n_boot: int = 10000) -> dict[str, Any]:
    h = np.asarray(hits, dtype=np.float64)
    n = len(h)
    pt = float(h.mean()) if n > 0 else 0.0
    if n == 0:
        return {"n": 0, "n_correct": 0, "acc": 0.0, "ci95": [0.0, 0.0]}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    lo, hi = np.quantile(h[idx].mean(axis=1), [0.025, 0.975])
    return {"n": int(n), "n_correct": int(h.sum()), "acc": round(pt, 5), "ci95": [round(float(lo), 5), round(float(hi), 5)]}


def evaluate_difficulty_gate(teacher_worked_by_len: dict[int, float], e4b_direct_by_len: dict[int, float]) -> dict[str, Any]:
    t8 = float(teacher_worked_by_len[8])
    s8 = float(e4b_direct_by_len[8])
    if s8 <= GATE_STUDENT_MAX_DIRECT:
        checked_lengths = [8]
        branch = "L8_student_direct_le_0p40"
    else:
        checked_lengths = [12, 16]
        branch = "L8_student_direct_gt_0p40_reading_L12_L16"
    qualifying = [L for L in checked_lengths if float(teacher_worked_by_len[L]) >= GATE_TEACHER_MIN_WORKED and float(e4b_direct_by_len[L]) <= GATE_STUDENT_MAX_DIRECT]
    all_qual_ge8 = [L for L in (8, 12, 16) if float(teacher_worked_by_len[L]) >= GATE_TEACHER_MIN_WORKED and float(e4b_direct_by_len[L]) <= GATE_STUDENT_MAX_DIRECT]
    usable = len(qualifying) > 0
    longest_qual = max(all_qual_ge8) if all_qual_ge8 else None
    next_down = None
    if longest_qual is not None:
        idx_l = list(T1C.TEST_LENGTHS).index(longest_qual)
        if idx_l > 0:
            next_down = int(T1C.TEST_LENGTHS[idx_l - 1])
    return {
        "rule": "teacher_worked_acc >= 0.80 AND e4b_direct_acc <= 0.40 at L=8 (or L=12/16 if e4b_direct(L=8) > 0.40)",
        "branch_taken": branch,
        "checked_lengths": checked_lengths,
        "L8_teacher_worked_acc": round(t8, 5),
        "L8_e4b_direct_acc": round(s8, 5),
        "qualifying_lengths_on_branch": qualifying,
        "all_qualifying_lengths_ge8": all_qual_ge8,
        "task_usable": bool(usable),
        "longest_qualifying_length": longest_qual,
        "next_length_down": next_down,
        "r2_authorized_by_gate": bool(usable),
        "stop_after_r1_reason": None if usable else "NO_LENGTH_QUALIFIED_DIFFICULTY_GATE",
    }


def _eval_model_direct_and_worked(
    model,
    tok,
    ds: dict[str, Any],
    dev: torch.device,
    tag: str,
    include_fit: bool,
    bs_short: int,
    bs_long: int,
) -> dict[str, Any]:
    fewshot = ds["fewshot"]
    sample_dir = [T1C.build_direct_prompt(it["problem"], fewshot) for it in ds["test_by_len"][4][:4]]
    sample_tr = [T1C.build_trace_prompt(it["problem"], fewshot) for it in ds["test_by_len"][4][:4]]
    par_dir_ok, par_dir_n = _verify_batch_vs_b1_parity(model, tok, sample_dir, max_new_tokens=12, mode="direct", dev=dev)
    par_tr_ok, par_tr_n = _verify_batch_vs_b1_parity(model, tok, sample_tr, max_new_tokens=130, mode="trace", dev=dev)
    force_b1_dir = not par_dir_ok
    force_b1_tr = not par_tr_ok
    print(f"[ITEM167_R0:{tag}] batch_vs_b1_parity: direct={par_dir_n}/4 (force_b1={force_b1_dir}) | trace={par_tr_n}/4 (force_b1={force_b1_tr})", flush=True)

    test_metrics: dict[str, Any] = {}
    test_traces_parsed: dict[int, list[dict[str, Any]]] = {}
    test_direct_hits: dict[int, np.ndarray] = {}
    test_worked_hits: dict[int, np.ndarray] = {}

    for L in T1C.TEST_LENGTHS:
        tL = time.time()
        items = ds["test_by_len"][L]
        bs_use = bs_short if L <= 6 else bs_long

        dir_prompts = [T1C.build_direct_prompt(it["problem"], fewshot) for it in items]
        dir_gens = _greedy_generate_texts(model, tok, dir_prompts, max_new_tokens=12, mode="direct", dev=dev, batch_size=bs_use, force_b1=force_b1_dir)
        dir_preds = [T1C.parse_direct_answer(g) for g in dir_gens]
        dir_hits = np.array([1 if (p is not None and p == int(it["answer"])) else 0 for p, it in zip(dir_preds, items)], dtype=np.uint8)
        dir_sc = T1C.compute_shortcut_metrics(dir_preds, items)
        test_direct_hits[L] = dir_hits

        max_toks = 28 * L + 24
        tr_prompts = [T1C.build_trace_prompt(it["problem"], fewshot) for it in items]
        tr_gens = _greedy_generate_texts(model, tok, tr_prompts, max_new_tokens=max_toks, mode="trace", dev=dev, batch_size=bs_use, force_b1=force_b1_tr)
        parsed = [T1C.verify_trace_and_extract_spans(g, it) for g, it in zip(tr_gens, items)]
        test_traces_parsed[L] = parsed
        wk_preds = [p["pred_answer"] for p in parsed]
        wk_final = np.array([1 if p["final_correct"] else 0 for p in parsed], dtype=np.uint8)
        wk_all = np.array([1 if p["all_steps_and_final_correct"] else 0 for p in parsed], dtype=np.uint8)
        wk_sc = T1C.compute_shortcut_metrics(wk_preds, items)
        test_worked_hits[L] = wk_final

        test_metrics[f"L{L}"] = {
            "length": int(L),
            "direct": {**_binom_ci95(dir_hits, seed=167100 + L), "n_unparsed": int(sum(1 for p in dir_preds if p is None)), "shortcuts": dir_sc},
            "worked_final": {**_binom_ci95(wk_final, seed=167200 + L), "n_unparsed": int(sum(1 for p in wk_preds if p is None)), "shortcuts": wk_sc},
            "worked_all_steps": _binom_ci95(wk_all, seed=167300 + L),
            "elapsed_s": round(time.time() - tL, 1),
        }
        print(
            f"  [ITEM167_R0:{tag} TEST L={L:2d}] dir={test_metrics[f'L{L}']['direct']['acc']:.4f} "
            f"(s1={dir_sc['shortcut_sum_all_pred_rate']:.2f}, s2={dir_sc['shortcut_parity_pred_rate']:.2f}, use_sc={dir_sc['uses_any_shortcut']}) | "
            f"wk_fin={test_metrics[f'L{L}']['worked_final']['acc']:.4f} wk_all={test_metrics[f'L{L}']['worked_all_steps']['acc']:.4f} "
            f"(use_sc={wk_sc['uses_any_shortcut']}) ({time.time()-tL:.1f}s)",
            flush=True,
        )

    fit_metrics: dict[str, Any] = {}
    fit_traces_parsed: list[dict[str, Any]] = []
    if include_fit:
        tF = time.time()
        fit_items = ds["fit"]
        fit_dir_p = [T1C.build_direct_prompt(it["problem"], fewshot) for it in fit_items]
        fit_dir_g = _greedy_generate_texts(model, tok, fit_dir_p, max_new_tokens=12, mode="direct", dev=dev, batch_size=bs_short, force_b1=force_b1_dir)
        fit_dir_preds = [T1C.parse_direct_answer(g) for g in fit_dir_g]
        fit_dir_hits = np.array([1 if (p is not None and p == int(it["answer"])) else 0 for p, it in zip(fit_dir_preds, fit_items)], dtype=np.uint8)

        fit_traces_parsed = [None] * len(fit_items)  # type: ignore[list-item]
        for L in T1C.FIT_LENGTHS:
            idxs = [i for i, it in enumerate(fit_items) if it["length"] == L]
            tr_p = [T1C.build_trace_prompt(fit_items[i]["problem"], fewshot) for i in idxs]
            tr_g = _greedy_generate_texts(model, tok, tr_p, max_new_tokens=28 * L + 24, mode="trace", dev=dev, batch_size=bs_short, force_b1=force_b1_tr)
            for oi, g in zip(idxs, tr_g):
                fit_traces_parsed[oi] = T1C.verify_trace_and_extract_spans(g, fit_items[oi])

        fit_wk_preds = [p["pred_answer"] for p in fit_traces_parsed]
        fit_wk_final = np.array([1 if p["final_correct"] else 0 for p in fit_traces_parsed], dtype=np.uint8)
        fit_wk_all = np.array([1 if p["all_steps_and_final_correct"] else 0 for p in fit_traces_parsed], dtype=np.uint8)
        fit_metrics["all_1000"] = {
            "direct": {**_binom_ci95(fit_dir_hits, seed=167400), "shortcuts": T1C.compute_shortcut_metrics(fit_dir_preds, fit_items)},
            "worked_final": {**_binom_ci95(fit_wk_final, seed=167401), "shortcuts": T1C.compute_shortcut_metrics(fit_wk_preds, fit_items)},
            "worked_all_steps_kept": _binom_ci95(fit_wk_all, seed=167402),
            "elapsed_s": round(time.time() - tF, 1),
        }
        for L in T1C.FIT_LENGTHS:
            m = np.array([it["length"] == L for it in fit_items], dtype=bool)
            fit_metrics[f"L{L}"] = {
                "direct": _binom_ci95(fit_dir_hits[m], seed=167410 + L),
                "worked_final": _binom_ci95(fit_wk_final[m], seed=167420 + L),
                "worked_all_steps_kept": _binom_ci95(fit_wk_all[m], seed=167430 + L),
            }
        print(
            f"  [ITEM167_R0:{tag} FIT 1000] direct={fit_metrics['all_1000']['direct']['acc']:.4f} | "
            f"worked_final={fit_metrics['all_1000']['worked_final']['acc']:.4f} | "
            f"kept_all_steps={int(fit_wk_all.sum())}/1000 ({time.time()-tF:.1f}s)",
            flush=True,
        )

    return {
        "batch_vs_b1_parity": {"direct_match": f"{par_dir_n}/4", "trace_match": f"{par_tr_n}/4", "force_b1_direct": force_b1_dir, "force_b1_trace": force_b1_tr},
        "test_by_length": test_metrics,
        "fit_by_length": fit_metrics,
        "test_traces_parsed": test_traces_parsed,
        "fit_traces_parsed": fit_traces_parsed,
        "test_direct_hits": test_direct_hits,
        "test_worked_hits": test_worked_hits,
    }


@torch.no_grad()
def _capture_teacher_activations_b1(
    model,
    tok,
    ds: dict[str, Any],
    fit_traces_parsed: list[dict[str, Any]],
    test_traces_parsed: dict[int, list[dict[str, Any]]],
    dev: torch.device,
) -> tuple[dict[str, Any], str]:
    """Exact B=1 unpadded activation capture (16:00 PT exact storage spec):
      (i)  For kept fit traces: L29..L33 at EVERY trace token (per-layer if < 4 GB total, else band mean);
      (ii) For ALL kept fit + step-correct test traces: L29..L33 + 30/50/70/85% depth grid at EVERY
           computed step-end token (2nd statement onward of each chain).
    """
    t0 = time.time()
    layers, _emb = PB._find_decoder_layers_and_embed(model)
    assert len(layers) == 60
    assert tuple(PB._depth_to_layer_idx(len(layers), d) for d in DEPTH_GRID_PCTS) == TEACHER_DEPTH_GRID_LAYERS

    fewshot = ds["fewshot"]
    fit_items = ds["fit"]

    fit_kept_records = []
    for idx, (it, parsed) in enumerate(zip(fit_items, fit_traces_parsed)):
        if not parsed["all_steps_and_final_correct"]:
            continue
        ptxt = T1C.build_trace_prompt(it["problem"], fewshot)
        al = T1C.align_trace_tokens_to_steps(tok, ptxt, parsed["clean_trace"], parsed["step_val_char_spans"], parsed["line_char_spans"])
        fit_kept_records.append((idx, int(it["length"]), al))

    test_kept_records = []
    g_i = 0
    for L in T1C.TEST_LENGTHS:
        for loc_i, (it, parsed) in enumerate(zip(ds["test_by_len"][L], test_traces_parsed[L])):
            if parsed["all_steps_and_final_correct"]:
                ptxt = T1C.build_trace_prompt(it["problem"], fewshot)
                al = T1C.align_trace_tokens_to_steps(tok, ptxt, parsed["clean_trace"], parsed["step_val_char_spans"], parsed["line_char_spans"])
                test_kept_records.append((g_i, int(L), loc_i, al))
            g_i += 1

    n_fit_kept = len(fit_kept_records)
    n_fit_toks = sum(len(r[2]["trace_tok_indices"]) for r in fit_kept_records)
    n_fit_steps = sum(len(r[2]["step_end_tok_indices"]) for r in fit_kept_records)
    n_test_kept = len(test_kept_records)
    n_test_steps = sum(len(r[3]["step_end_tok_indices"]) for r in test_kept_records)
    d_model = 5376

    per_layer_fit_bytes = n_fit_toks * len(TEACHER_BAND_157) * d_model * 2
    store_per_layer = per_layer_fit_bytes < FIT_BAND_PER_LAYER_MAX_BYTES
    storage_mode = "per_layer_L29_L33" if store_per_layer else "band_mean_L29_L33"
    print(
        f"[ITEM167_R0_CAP] fit_kept={n_fit_kept}/1000 ({n_fit_toks:,} trace toks, {n_fit_steps:,} comp steps, "
        f"band_bytes={per_layer_fit_bytes/1e9:.2f}GB -> {storage_mode}) | "
        f"test_kept={n_test_kept}/700 ({n_test_steps:,} comp steps)",
        flush=True,
    )

    cap: dict[int, torch.Tensor] = {}
    hooks = [
        layers[li].register_forward_hook(
            lambda _m, _i, o, idx=li: cap.__setitem__(idx, (o[0] if isinstance(o, tuple) else o).detach())
        )
        for li in TEACHER_ALL_LAYERS
    ]

    fit_band_acts = {li: np.empty((n_fit_toks, d_model), dtype=np.float16) for li in TEACHER_BAND_157} if store_per_layer else None
    fit_band_mean = None if store_per_layer else np.empty((n_fit_toks, d_model), dtype=np.float16)
    fit_step_acts = {li: np.empty((n_fit_steps, d_model), dtype=np.float16) for li in TEACHER_ALL_LAYERS}
    test_step_acts = {li: np.empty((n_test_steps, d_model), dtype=np.float16) for li in TEACHER_ALL_LAYERS}

    fit_trace_offsets = np.zeros(n_fit_kept + 1, dtype=np.int64)
    fit_tok_steps = np.empty(n_fit_toks, dtype=np.int16)
    fit_kept_item_idx = np.empty(n_fit_kept, dtype=np.int32)
    fit_kept_lengths = np.empty(n_fit_kept, dtype=np.int16)
    fit_step_running_vals: list[int] = []
    fit_step_problem_pos: list[int] = []
    fit_step_chain_ids: list[int] = []
    fit_step_chain_step_idxs: list[int] = []
    fit_full_ids_chunks: list[np.ndarray] = []
    fit_full_ids_offsets = np.zeros(n_fit_kept + 1, dtype=np.int64)
    fit_trace_tok_in_full_chunks: list[np.ndarray] = []
    fit_step_end_in_full_chunks: list[np.ndarray] = []
    fit_step_end_offsets = np.zeros(n_fit_kept + 1, dtype=np.int64)

    test_kept_global_idx = np.empty(n_test_kept, dtype=np.int32)
    test_kept_lengths = np.empty(n_test_kept, dtype=np.int16)
    test_step_running_vals: list[int] = []
    test_step_problem_pos: list[int] = []
    test_step_lengths: list[int] = []
    test_step_chain_ids: list[int] = []
    test_step_chain_step_idxs: list[int] = []
    test_full_ids_chunks: list[np.ndarray] = []
    test_full_ids_offsets = np.zeros(n_test_kept + 1, dtype=np.int64)
    test_step_end_in_full_chunks: list[np.ndarray] = []
    test_step_end_offsets = np.zeros(n_test_kept + 1, dtype=np.int64)

    try:
        cur_tok = 0
        cur_fs = 0
        cur_fid = 0
        for rec_i, (orig_idx, L, al) in enumerate(fit_kept_records):
            cap.clear()
            fids = al["full_ids"]
            inp = torch.tensor([fids], dtype=torch.long, device=dev)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                PB._forward_hidden_only(model, inp, torch.ones_like(inp))
            t_pos = al["trace_tok_indices"]
            se_pos = al["step_end_tok_indices"]
            nt, ns = len(t_pos), len(se_pos)
            t_pos_t = torch.tensor(t_pos, dtype=torch.long, device=dev)
            se_pos_t = torch.tensor(se_pos, dtype=torch.long, device=dev)

            if store_per_layer:
                assert fit_band_acts is not None
                for li in TEACHER_BAND_157:
                    fit_band_acts[li][cur_tok : cur_tok + nt] = cap[li][0, t_pos_t, :].to(torch.float16).cpu().numpy()
            else:
                assert fit_band_mean is not None
                bmean = sum(cap[li][0, t_pos_t, :].float() for li in TEACHER_BAND_157) / float(len(TEACHER_BAND_157))
                fit_band_mean[cur_tok : cur_tok + nt] = bmean.to(torch.float16).cpu().numpy()

            for li in TEACHER_ALL_LAYERS:
                fit_step_acts[li][cur_fs : cur_fs + ns] = cap[li][0, se_pos_t, :].to(torch.float16).cpu().numpy()
            cap.clear()
            del inp, t_pos_t, se_pos_t

            fit_trace_offsets[rec_i] = cur_tok
            fit_trace_offsets[rec_i + 1] = cur_tok + nt
            fit_tok_steps[cur_tok : cur_tok + nt] = np.asarray(al["trace_tok_steps"], dtype=np.int16)
            fit_kept_item_idx[rec_i] = orig_idx
            fit_kept_lengths[rec_i] = L

            for rval, cid, cstep in zip(al["step_running_vals"], al["step_chain_ids"], al["step_chain_step_idxs"]):
                assert cstep >= 1, "Only computed values (2nd statement onward of each chain) allowed!"
                fit_step_running_vals.append(int(rval))
                fit_step_problem_pos.append(int(rec_i))
                fit_step_chain_ids.append(int(cid))
                fit_step_chain_step_idxs.append(int(cstep))

            fit_full_ids_chunks.append(np.asarray(fids, dtype=np.int32))
            fit_full_ids_offsets[rec_i] = cur_fid
            cur_fid += len(fids)
            fit_full_ids_offsets[rec_i + 1] = cur_fid
            fit_trace_tok_in_full_chunks.append(np.asarray(t_pos, dtype=np.int32))
            fit_step_end_in_full_chunks.append(np.asarray(se_pos, dtype=np.int32))
            fit_step_end_offsets[rec_i] = cur_fs
            cur_fs += ns
            fit_step_end_offsets[rec_i + 1] = cur_fs
            cur_tok += nt
            if (rec_i + 1) % 250 == 0 or (rec_i + 1) == n_fit_kept:
                print(f"  [ITEM167_R0_CAP:fit] {rec_i+1}/{n_fit_kept} ({time.time()-t0:.1f}s)", flush=True)

        cur_ts = 0
        cur_tfid = 0
        for rec_i, (g_idx, L, _loc_i, al) in enumerate(test_kept_records):
            cap.clear()
            fids = al["full_ids"]
            inp = torch.tensor([fids], dtype=torch.long, device=dev)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                PB._forward_hidden_only(model, inp, torch.ones_like(inp))
            se_pos = al["step_end_tok_indices"]
            ns = len(se_pos)
            se_pos_t = torch.tensor(se_pos, dtype=torch.long, device=dev)
            for li in TEACHER_ALL_LAYERS:
                test_step_acts[li][cur_ts : cur_ts + ns] = cap[li][0, se_pos_t, :].to(torch.float16).cpu().numpy()
            cap.clear()
            del inp, se_pos_t

            test_kept_global_idx[rec_i] = g_idx
            test_kept_lengths[rec_i] = L
            for rval, cid, cstep in zip(al["step_running_vals"], al["step_chain_ids"], al["step_chain_step_idxs"]):
                assert cstep >= 1
                test_step_running_vals.append(int(rval))
                test_step_problem_pos.append(int(rec_i))
                test_step_lengths.append(int(L))
                test_step_chain_ids.append(int(cid))
                test_step_chain_step_idxs.append(int(cstep))

            test_full_ids_chunks.append(np.asarray(fids, dtype=np.int32))
            test_full_ids_offsets[rec_i] = cur_tfid
            cur_tfid += len(fids)
            test_full_ids_offsets[rec_i + 1] = cur_tfid
            test_step_end_in_full_chunks.append(np.asarray(se_pos, dtype=np.int32))
            test_step_end_offsets[rec_i] = cur_ts
            cur_ts += ns
            test_step_end_offsets[rec_i + 1] = cur_ts
            if (rec_i + 1) % 200 == 0 or (rec_i + 1) == n_test_kept:
                print(f"  [ITEM167_R0_CAP:test] {rec_i+1}/{n_test_kept} ({time.time()-t0:.1f}s)", flush=True)
    finally:
        for hk in hooks:
            hk.remove()

    pack: dict[str, Any] = {
        "storage_mode": np.array(storage_mode),
        "teacher_all_layers": np.asarray(TEACHER_ALL_LAYERS, dtype=np.int32),
        "teacher_band_157": np.asarray(TEACHER_BAND_157, dtype=np.int32),
        "teacher_depth_grid_layers": np.asarray(TEACHER_DEPTH_GRID_LAYERS, dtype=np.int32),
        "depth_grid_pcts": np.asarray(DEPTH_GRID_PCTS, dtype=np.int32),
        "fit_trace_offsets": fit_trace_offsets,
        "fit_tok_steps": fit_tok_steps,
        "fit_kept_item_idx": fit_kept_item_idx,
        "fit_kept_lengths": fit_kept_lengths,
        "fit_step_running_vals": np.asarray(fit_step_running_vals, dtype=np.int32),
        "fit_step_problem_pos": np.asarray(fit_step_problem_pos, dtype=np.int32),
        "fit_step_chain_ids": np.asarray(fit_step_chain_ids, dtype=np.int8),
        "fit_step_chain_step_idxs": np.asarray(fit_step_chain_step_idxs, dtype=np.int16),
        "fit_full_ids_flat": np.concatenate(fit_full_ids_chunks) if fit_full_ids_chunks else np.zeros(0, dtype=np.int32),
        "fit_full_ids_offsets": fit_full_ids_offsets,
        "fit_trace_tok_in_full_flat": np.concatenate(fit_trace_tok_in_full_chunks) if fit_trace_tok_in_full_chunks else np.zeros(0, dtype=np.int32),
        "fit_step_end_in_full_flat": np.concatenate(fit_step_end_in_full_chunks) if fit_step_end_in_full_chunks else np.zeros(0, dtype=np.int32),
        "fit_step_end_offsets": fit_step_end_offsets,
        "test_kept_global_idx": test_kept_global_idx,
        "test_kept_lengths": test_kept_lengths,
        "test_step_running_vals": np.asarray(test_step_running_vals, dtype=np.int32),
        "test_step_problem_pos": np.asarray(test_step_problem_pos, dtype=np.int32),
        "test_step_lengths": np.asarray(test_step_lengths, dtype=np.int16),
        "test_step_chain_ids": np.asarray(test_step_chain_ids, dtype=np.int8),
        "test_step_chain_step_idxs": np.asarray(test_step_chain_step_idxs, dtype=np.int16),
        "test_full_ids_flat": np.concatenate(test_full_ids_chunks) if test_full_ids_chunks else np.zeros(0, dtype=np.int32),
        "test_full_ids_offsets": test_full_ids_offsets,
        "test_step_end_in_full_flat": np.concatenate(test_step_end_in_full_chunks) if test_step_end_in_full_chunks else np.zeros(0, dtype=np.int32),
        "test_step_end_offsets": test_step_end_offsets,
    }
    if store_per_layer and fit_band_acts is not None:
        for li in TEACHER_BAND_157:
            pack[f"fit_band_L{li}"] = fit_band_acts[li]
    elif fit_band_mean is not None:
        pack["fit_band_mean_L29_L33"] = fit_band_mean
    for li in TEACHER_ALL_LAYERS:
        pack[f"fit_step_L{li}"] = fit_step_acts[li]
        pack[f"test_step_L{li}"] = test_step_acts[li]
    return pack, storage_mode


def _self_test() -> None:
    T1C._self_test()
    g1 = evaluate_difficulty_gate({8: 0.90, 12: 0.85, 16: 0.70}, {8: 0.25, 12: 0.15, 16: 0.08})
    assert g1["task_usable"] is True and g1["longest_qualifying_length"] == 12
    g2 = evaluate_difficulty_gate({8: 0.95, 12: 0.88, 16: 0.82}, {8: 0.55, 12: 0.30, 16: 0.12})
    assert g2["task_usable"] is True and g2["longest_qualifying_length"] == 16
    g3 = evaluate_difficulty_gate({8: 0.95, 12: 0.70, 16: 0.50}, {8: 0.55, 12: 0.25, 16: 0.10})
    assert g3["task_usable"] is False
    print("[ITEM167_R0_SELF_TEST] PASS (T1c + 1k/len shortcut audit + all 3 difficulty-gate branches verified)")


def main() -> None:
    repo_root = Path(__file__).resolve().parents[5]
    ap = argparse.ArgumentParser(description="Item 167 R0 (T1c): teacher traces + activation capture + shortcut audit")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--out-dir", type=Path, default=repo_root.parent / "item167_t1c_out")
    ap.add_argument("--out-json", type=Path, default=SCRIPT_DIR.parent / "v4_reasoning_unlock" / "exploratory_item167_t1c_r0_teacher_traces_report.json")
    ap.add_argument("--bs-31b-short", type=int, default=32)
    ap.add_argument("--bs-31b-long", type=int, default=16)
    ap.add_argument("--bs-e4b-short", type=int, default=64)
    ap.add_argument("--bs-e4b-long", type=int, default=32)
    args = ap.parse_args()

    if args.self_test:
        _self_test()
        return

    assert torch.cuda.is_available(), "CUDA GPU required for Item 167 R0"
    dev = torch.device("cuda")
    t0_all = time.time()
    hf_token = os.environ.get("HF_TOKEN") or None

    audit_1k = T1C.audit_shortcuts_1000_per_length()
    ds = T1C.generate_item167_t1c_datasets()
    print(f"[ITEM167_R0] T1c generated: fit={ds['manifest']['n_fit']} ({ds['manifest']['sha256']['fit'][:12]}), test={ds['manifest']['n_test']} ({ds['manifest']['sha256']['test'][:12]})", flush=True)

    # 1) Teacher google/gemma-4-31B base
    t_31b = time.time()
    model_31b, tok_31b, rev_31b = PB._load_model_bf16(TEACHER_HF_ID, hf_token)
    res_31b = _eval_model_direct_and_worked(
        model_31b, tok_31b, ds, dev, tag="gemma4_31b_base", include_fit=True,
        bs_short=args.bs_31b_short, bs_long=args.bs_31b_long,
    )
    pack, storage_mode = _capture_teacher_activations_b1(
        model_31b, tok_31b, ds, res_31b["fit_traces_parsed"], res_31b["test_traces_parsed"], dev,
    )
    del model_31b
    gc.collect()
    torch.cuda.empty_cache()
    elapsed_31b = time.time() - t_31b

    args.out_dir.mkdir(parents=True, exist_ok=True)
    pack_path = args.out_dir / "item167_t1c_r0_teacher_pack_local.npz"
    pack["teacher_rev_sha"] = np.array(rev_31b)
    pack["fit_dataset_sha256"] = np.array(ds["manifest"]["sha256"]["fit"])
    pack["test_dataset_sha256"] = np.array(ds["manifest"]["sha256"]["test"])
    np.savez(pack_path, **pack)
    pack_sha = _sha256_file(pack_path)
    pack_mb = pack_path.stat().st_size / 1e6
    print(f"[ITEM167_R0] SAVED {pack_path.name} ({pack_mb:.2f} MB, mode={storage_mode}) sha256={pack_sha}", flush=True)

    # 2) Student google/gemma-4-E4B base
    t_e4b = time.time()
    model_e4b, tok_e4b, rev_e4b = PB._load_model_bf16(STUDENT_HF_ID, hf_token)
    res_e4b = _eval_model_direct_and_worked(
        model_e4b, tok_e4b, ds, dev, tag="gemma4_e4b_base", include_fit=False,
        bs_short=args.bs_e4b_short, bs_long=args.bs_e4b_long,
    )
    del model_e4b
    gc.collect()
    torch.cuda.empty_cache()
    elapsed_e4b = time.time() - t_e4b

    hits_path = args.out_dir / "item167_t1c_r0_baseline_hits_local.npz"
    hd: dict[str, Any] = {}
    for L in T1C.TEST_LENGTHS:
        hd[f"t31b_direct_L{L}"] = res_31b["test_direct_hits"][L]
        hd[f"t31b_worked_L{L}"] = res_31b["test_worked_hits"][L]
        hd[f"e4b_direct_L{L}"] = res_e4b["test_direct_hits"][L]
        hd[f"e4b_worked_L{L}"] = res_e4b["test_worked_hits"][L]
    np.savez(hits_path, **hd)
    hits_sha = _sha256_file(hits_path)

    t_wk_by_l = {L: res_31b["test_by_length"][f"L{L}"]["worked_final"]["acc"] for L in T1C.TEST_LENGTHS}
    e_dir_by_l = {L: res_e4b["test_by_length"][f"L{L}"]["direct"]["acc"] for L in T1C.TEST_LENGTHS}
    gate = evaluate_difficulty_gate(t_wk_by_l, e_dir_by_l)

    report = {
        "status": "EXPLORATORY_UNREGISTERED",
        "item": "item167_t1c_r0_teacher_traces_and_capture",
        "source_directive": "REFEREE NOTE 16:00 PT + REFEREE CORRECTION 16:15 PT (T1c two randomly interleaved chains)",
        "student_training_performed": False,
        "script_sha256": _sha256_file(Path(__file__).resolve()),
        "generator_sha256": _sha256_file(Path(T1C.__file__).resolve()),
        "pre_run_shortcut_audit_1000_per_length": audit_1k,
        "dataset_manifest": ds["manifest"],
        "models": {
            "teacher": {"hf_id": TEACHER_HF_ID, "rev_sha": rev_31b, "layers_captured_step_end": list(TEACHER_ALL_LAYERS), "fit_band_storage_mode": storage_mode, "elapsed_s": round(elapsed_31b, 1)},
            "student": {"hf_id": STUDENT_HF_ID, "rev_sha": rev_e4b, "elapsed_s": round(elapsed_e4b, 1)},
        },
        "teacher_31b_base": {
            "batch_vs_b1_parity": res_31b["batch_vs_b1_parity"],
            "fit_by_length": res_31b["fit_by_length"],
            "test_by_length": res_31b["test_by_length"],
        },
        "student_e4b_base": {
            "batch_vs_b1_parity": res_e4b["batch_vs_b1_parity"],
            "test_by_length": res_e4b["test_by_length"],
        },
        "captured_activation_pack": {
            "filename": pack_path.name,
            "size_mb": round(pack_mb, 2),
            "sha256": pack_sha,
            "dtype": "float16",
            "fit_band_storage_mode": storage_mode,
            "n_fit_kept_traces": int(len(pack["fit_kept_item_idx"])),
            "n_fit_kept_trace_tokens": int(pack["fit_trace_offsets"][-1]),
            "n_fit_kept_computed_step_tokens": int(len(pack["fit_step_running_vals"])),
            "n_test_kept_traces": int(len(pack["test_kept_global_idx"])),
            "n_test_kept_computed_step_tokens": int(len(pack["test_step_running_vals"])),
            "baseline_hits_npz": hits_path.name,
            "baseline_hits_sha256": hits_sha,
        },
        "task_difficulty_gate": gate,
        "elapsed_s": round(time.time() - t0_all, 1),
    }

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    out_sha = _sha256_file(args.out_json)
    print(f"[ITEM167_R0] DONE_OK json={args.out_json.name} sha={out_sha[:12]} gate_usable={gate['task_usable']} longest_qual={gate['longest_qualifying_length']}", flush=True)


if __name__ == "__main__":
    main()
