#!/usr/bin/env python3
"""
Exploratory Item 168 — R0: Branching DAG Search (Task G1) Teacher Traces, Order-Balanced Baseline,
Activation Capture, and Difficulty Gate (ZERO Training; Next G4 Session).
(Referee Note 2026-12-02 20:40 PT; BENJAMIN APPROVED Item 168 R0 ONLY — NO TRAINING.)

STATUS: EXPLORATORY_UNREGISTERED (NO training; pre-committed BEFORE running; base models ONLY:
`google/gemma-4-31B` and `google/gemma-4-E4B`, `bf16`, 4-shot, greedy, native single BOS;
ZERO task text or activations in git — counts, surface-cue audit, order-averaged accuracies,
`P(first option)`, difficulty gate, and SHA-256 hashes only).

Exact Specification (Referee Note 2026-12-02 20:40 PT):
  - Task G1 (`item168_g1_branching_dag.py`): fit `D = 3..5` (1,000 problems), test `D = 3..5, 7, 9`
    (100 base problems per D, EACH evaluated in BOTH option orders `A/B` and `B/A`).
  - Report order-averaged accuracy and `P(first option)` for direct and worked modes at every `D`,
    for both `google/gemma-4-31B` base and `google/gemma-4-E4B` base (4-shot, greedy).
  - Keep ONLY fit traces whose every hop and final answer are exact; report kept count.
  - Save outside git, fp16 (`item168_g1_r0_teacher_pack_local.npz`):
      (i)  31B `L29..L33` at EVERY trace token of kept fit traces (per-layer if < 4 GB else mean),
      (ii) 31B states at each hop's PRE-VALUE token (`' a'` before target name) and `"Answer:"`
           pre-value token (`':'`) at `L29..L33` and the `30/50/70/85%` depth grid (`L18, 30, 41, 50`).
  - Locked Difficulty Gate (fixed before running):
      Usable if `31B worked (order-averaged) >= 0.85` AND `E4B direct (order-averaged) <= 0.65`
      (chance `0.50`) at `D = 7`; else read `D = 9`.
      Do NOT train on Item 168 before separate author approval after R0 report.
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
import item168_g1_branching_dag as G1
import run_exploratory_item167_r0_teacher_traces_cuda as R0_167

TEACHER_HF_ID = "google/gemma-4-31B"
STUDENT_HF_ID = "google/gemma-4-E4B"
TEACHER_BAND_157 = (29, 30, 31, 32, 33)
DEPTH_GRID_PCTS = (30, 50, 70, 85)
TEACHER_DEPTH_GRID_LAYERS = (18, 30, 41, 50)
TEACHER_ALL_LAYERS = tuple(sorted(set(TEACHER_BAND_157) | set(TEACHER_DEPTH_GRID_LAYERS)))
MAX_PER_LAYER_BYTES = 4_000_000_000  # 4 GB cap

GATE_TEACHER_WORKED_MIN = 0.85
GATE_E4B_DIRECT_MAX = 0.65


def _sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def _boot_ci95_float(vals: np.ndarray, seed: int, n_boot: int = 5000) -> list[float]:
    arr = np.asarray(vals, dtype=np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(n_boot, len(arr)))
    means = arr[idx].mean(axis=1)
    lo, hi = np.quantile(means, [0.025, 0.975])
    return [round(float(lo), 5), round(float(hi), 5)]


class _G1StopCriteria(StoppingCriteria):
    def __init__(self, tok, prompt_width: int, mode: str):
        super().__init__()
        self.tok = tok
        self.prompt_width = int(prompt_width)
        self.mode = mode
        self.done: list[bool] | None = None

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor, **kwargs) -> bool:
        bs = input_ids.shape[0]
        if self.done is None:
            self.done = [False] * bs
        gp = input_ids[:, self.prompt_width :]
        if gp.shape[1] < 2:
            return False
        for i in range(bs):
            if self.done[i]:
                continue
            txt = self.tok.decode(gp[i].tolist(), skip_special_tokens=True)
            if self.mode == "direct":
                if "\n" in txt:
                    self.done[i] = True
            else:
                if "\n\n" in txt or "\nProblem:" in txt:
                    self.done[i] = True
                else:
                    for ln in txt.split("\n")[:-1]:
                        if G1.ANS_LINE_RE.match(ln):
                            self.done[i] = True
                            break
        return all(self.done)


@torch.no_grad()
def _greedy_generate_g1(
    model, tok, prompts: list[str], max_new_tokens: int, mode: str, dev: torch.device, batch_size: int, force_b1: bool
) -> list[str]:
    eff_bs = 1 if force_b1 else max(1, int(batch_size))
    bos_id = tok.bos_token_id
    pad_id = int(tok.pad_token_id) if tok.pad_token_id is not None else int(tok.eos_token_id)
    eos_id = int(tok.eos_token_id) if tok.eos_token_id is not None else pad_id
    enc_list: list[list[int]] = []
    for pr in prompts:
        ids = tok.encode(pr, add_special_tokens=False)
        if bos_id is not None and (not ids or ids[0] != int(bos_id)):
            ids = [int(bos_id)] + ids
        enc_list.append(ids)

    out_texts = [""] * len(prompts)
    order = sorted(range(len(prompts)), key=lambda i: len(enc_list[i]))
    for b0 in range(0, len(order), eff_bs):
        chunk = order[b0 : b0 + eff_bs]
        max_len = max(len(enc_list[i]) for i in chunk)
        inp = torch.full((len(chunk), max_len), pad_id, dtype=torch.long, device=dev)
        att = torch.zeros((len(chunk), max_len), dtype=torch.long, device=dev)
        for bi, orig_i in enumerate(chunk):
            seq = enc_list[orig_i]
            inp[bi, max_len - len(seq) :] = torch.tensor(seq, dtype=torch.long, device=dev)
            att[bi, max_len - len(seq) :] = 1
        sc = StoppingCriteriaList([_G1StopCriteria(tok, max_len, mode)])
        with torch.autocast("cuda", dtype=torch.bfloat16):
            gen = model.generate(
                input_ids=inp,
                attention_mask=att,
                max_new_tokens=int(max_new_tokens),
                do_sample=False,
                pad_token_id=pad_id,
                eos_token_id=eos_id,
                stopping_criteria=sc,
                use_cache=True,
            )
        for bi, orig_i in enumerate(chunk):
            out_texts[orig_i] = tok.decode(gen[bi, max_len:].tolist(), skip_special_tokens=True)
        del inp, att, gen
    return out_texts


def _verify_g1_batch_vs_b1_parity(model, tok, prompts: list[str], max_new_tokens: int, mode: str, dev: torch.device) -> tuple[bool, int]:
    sub = prompts[:4]
    g_b1 = _greedy_generate_g1(model, tok, sub, max_new_tokens, mode, dev, 1, True)
    g_b4 = _greedy_generate_g1(model, tok, sub, max_new_tokens, mode, dev, 4, False)
    if mode == "direct":
        n_m = sum(1 for a, b in zip(g_b1, g_b4) if a.split("\n", 1)[0].strip() == b.split("\n", 1)[0].strip())
    else:
        n_m = sum(1 for a, b in zip(g_b1, g_b4) if G1.truncate_trace_at_answer(a) == G1.truncate_trace_at_answer(b))
    return (n_m == len(sub)), n_m


def _eval_model_order_balanced_by_d(
    model,
    tok,
    ds: dict[str, Any],
    dev: torch.device,
    model_tag: str,
    bs_short: int,
    bs_long: int,
    collect_fit_traces: bool = False,
) -> dict[str, Any]:
    fewshot = ds["fewshot"]
    p_dir_ok, n_dir_m = _verify_g1_batch_vs_b1_parity(
        model, tok, [G1.build_direct_prompt(it["problem_ab"], fewshot) for it in ds["test_by_d"][3][:4]], 8, "direct", dev
    )
    p_tr_ok, n_tr_m = _verify_g1_batch_vs_b1_parity(
        model, tok, [G1.build_trace_prompt(it["problem_ab"], fewshot) for it in ds["test_by_d"][3][:4]], 80, "trace", dev
    )
    force_b1_dir, force_b1_tr = (not p_dir_ok), (not p_tr_ok)
    print(
        f"  [ITEM168_R0:{model_tag}] parity direct={n_dir_m}/4 (b1={force_b1_dir}) trace={n_tr_m}/4 (b1={force_b1_tr})",
        flush=True,
    )

    test_by_d_summary: dict[str, Any] = {}
    kept_test_records: list[dict[str, Any]] = []
    global_test_offset = 0

    for D in G1.TEST_DIFFICULTIES:
        ts = time.time()
        items = ds["test_by_d"][D]
        bs_use = bs_short if D <= 5 else bs_long
        max_tr_toks = 14 * D + 24

        # Direct A/B and B/A
        dir_ab_g = _greedy_generate_g1(model, tok, [G1.build_direct_prompt(it["problem_ab"], fewshot) for it in items], 8, "direct", dev, bs_use, force_b1_dir)
        dir_ba_g = _greedy_generate_g1(model, tok, [G1.build_direct_prompt(it["problem_ba"], fewshot) for it in items], 8, "direct", dev, bs_use, force_b1_dir)
        dir_ab_p = [G1.parse_direct_answer(g, it["opt0_ab"], it["opt1_ab"]) for g, it in zip(dir_ab_g, items)]
        dir_ba_p = [G1.parse_direct_answer(g, it["opt1_ab"], it["opt0_ab"]) for g, it in zip(dir_ba_g, items)]
        dir_ab_h = np.array([1.0 if p == it["answer"] else 0.0 for p, it in zip(dir_ab_p, items)], dtype=np.float64)
        dir_ba_h = np.array([1.0 if p == it["answer"] else 0.0 for p, it in zip(dir_ba_p, items)], dtype=np.float64)
        dir_avg = 0.5 * (dir_ab_h + dir_ba_h)
        dir_first_picks = [
            (1.0 if p == it["opt0_ab"] else (0.0 if p == it["opt1_ab"] else np.nan))
            for p, it in zip(dir_ab_p, items)
        ] + [
            (1.0 if p == it["opt1_ab"] else (0.0 if p == it["opt0_ab"] else np.nan))
            for p, it in zip(dir_ba_p, items)
        ]
        dir_valid_fp = [x for x in dir_first_picks if not np.isnan(x)]

        # Worked A/B and B/A
        tr_ab_g = _greedy_generate_g1(model, tok, [G1.build_trace_prompt(it["problem_ab"], fewshot) for it in items], max_tr_toks, "trace", dev, bs_use, force_b1_tr)
        tr_ba_g = _greedy_generate_g1(model, tok, [G1.build_trace_prompt(it["problem_ba"], fewshot) for it in items], max_tr_toks, "trace", dev, bs_use, force_b1_tr)
        tr_ab_v = [G1.verify_trace_and_extract_spans(g, it) for g, it in zip(tr_ab_g, items)]
        tr_ba_v = [G1.verify_trace_and_extract_spans(g, it) for g, it in zip(tr_ba_g, items)]
        wk_ab_h = np.array([1.0 if v["final_correct"] else 0.0 for v in tr_ab_v], dtype=np.float64)
        wk_ba_h = np.array([1.0 if v["final_correct"] else 0.0 for v in tr_ba_v], dtype=np.float64)
        wk_avg = 0.5 * (wk_ab_h + wk_ba_h)
        wk_all_avg = 0.5 * (
            np.array([1.0 if v["all_hops_and_final_correct"] else 0.0 for v in tr_ab_v], dtype=np.float64)
            + np.array([1.0 if v["all_hops_and_final_correct"] else 0.0 for v in tr_ba_v], dtype=np.float64)
        )
        wk_first_picks = [
            (1.0 if v["pred_answer"] == it["opt0_ab"] else (0.0 if v["pred_answer"] == it["opt1_ab"] else np.nan))
            for v, it in zip(tr_ab_v, items)
        ] + [
            (1.0 if v["pred_answer"] == it["opt1_ab"] else (0.0 if v["pred_answer"] == it["opt0_ab"] else np.nan))
            for v, it in zip(tr_ba_v, items)
        ]
        wk_valid_fp = [x for x in wk_first_picks if not np.isnan(x)]

        if collect_fit_traces:
            for local_i, (it, v_ab) in enumerate(zip(items, tr_ab_v)):
                if v_ab["all_hops_and_final_correct"]:
                    kept_test_records.append(
                        {
                            "global_idx": global_test_offset + local_i,
                            "depth_d": int(D),
                            "prompt_text": G1.build_trace_prompt(it["problem_ab"], fewshot),
                            "verified": v_ab,
                        }
                    )
        global_test_offset += len(items)

        test_by_d_summary[f"D{D}"] = {
            "depth_d": int(D),
            "n_base_problems": len(items),
            "n_order_balanced_evals": 2 * len(items),
            "direct": {
                "order_avg_acc": round(float(dir_avg.mean()), 5),
                "order_avg_ci95": _boot_ci95_float(dir_avg, 168100 + D),
                "acc_ab": round(float(dir_ab_h.mean()), 5),
                "acc_ba": round(float(dir_ba_h.mean()), 5),
                "both_orders_correct": round(float(np.mean((dir_ab_h == 1.0) & (dir_ba_h == 1.0))), 5),
                "p_first_option": round(float(np.mean(dir_valid_fp)), 5) if dir_valid_fp else None,
                "n_valid_option_parsed": len(dir_valid_fp),
            },
            "worked": {
                "order_avg_final_acc": round(float(wk_avg.mean()), 5),
                "order_avg_final_ci95": _boot_ci95_float(wk_avg, 168200 + D),
                "acc_ab": round(float(wk_ab_h.mean()), 5),
                "acc_ba": round(float(wk_ba_h.mean()), 5),
                "both_orders_correct": round(float(np.mean((wk_ab_h == 1.0) & (wk_ba_h == 1.0))), 5),
                "order_avg_all_hops_and_final_acc": round(float(wk_all_avg.mean()), 5),
                "p_first_option": round(float(np.mean(wk_valid_fp)), 5) if wk_valid_fp else None,
                "n_valid_option_parsed": len(wk_valid_fp),
            },
            "elapsed_s": round(time.time() - ts, 1),
        }
        print(
            f"  [ITEM168_R0:{model_tag} D={D}] direct_avg={test_by_d_summary[f'D{D}']['direct']['order_avg_acc']:.4f} "
            f"(P1st={test_by_d_summary[f'D{D}']['direct']['p_first_option']:.3f}) | "
            f"worked_avg={test_by_d_summary[f'D{D}']['worked']['order_avg_final_acc']:.4f} "
            f"(all_hops={test_by_d_summary[f'D{D}']['worked']['order_avg_all_hops_and_final_acc']:.4f}, "
            f"P1st={test_by_d_summary[f'D{D}']['worked']['p_first_option']:.3f}) ({time.time()-ts:.1f}s)",
            flush=True,
        )

    fit_summary = None
    kept_fit_records: list[dict[str, Any]] = []
    if collect_fit_traces:
        tf = time.time()
        fit_items = ds["fit"]
        fit_prompts = [G1.build_trace_prompt(it["problem_ab"], fewshot) for it in fit_items]
        fit_gens = _greedy_generate_g1(model, tok, fit_prompts, 14 * 5 + 24, "trace", dev, bs_short, force_b1_tr)
        by_d_counts = {f"D{D}": {"n": 0, "final_ok": 0, "all_hops_kept": 0} for D in G1.FIT_DIFFICULTIES}
        for fi, (it, pt, g) in enumerate(zip(fit_items, fit_prompts, fit_gens)):
            dk = f"D{it['depth_d']}"
            by_d_counts[dk]["n"] += 1
            v = G1.verify_trace_and_extract_spans(g, it)
            if v["final_correct"]:
                by_d_counts[dk]["final_ok"] += 1
            if v["all_hops_and_final_correct"]:
                by_d_counts[dk]["all_hops_kept"] += 1
                kept_fit_records.append({"fit_idx": fi, "depth_d": int(it["depth_d"]), "prompt_text": pt, "verified": v})
        fit_summary = {
            "n_total_fit": len(fit_items),
            "n_kept_all_hops_and_final": len(kept_fit_records),
            "kept_rate": round(len(kept_fit_records) / float(len(fit_items)), 5),
            "by_depth_d": by_d_counts,
            "elapsed_s": round(time.time() - tf, 1),
        }
        print(f"  [ITEM168_R0:{model_tag} FIT] kept={len(kept_fit_records)}/{len(fit_items)} ({time.time()-tf:.1f}s)", flush=True)

    return {
        "batch_vs_b1_parity": {"direct_4_of_4": p_dir_ok, "trace_4_of_4": p_tr_ok},
        "test_by_difficulty": test_by_d_summary,
        "fit_traces": fit_summary,
        "kept_fit_records": kept_fit_records,
        "kept_test_records": kept_test_records,
    }


@torch.no_grad()
def _capture_31b_g1_pack(
    model, tok, kept_fit_records: list[dict[str, Any]], kept_test_records: list[dict[str, Any]],
    dev: torch.device, out_npz: Path, teacher_rev_sha: str, ds_manifest: dict[str, Any],
) -> dict[str, Any]:
    """Capture 31B L29..L33 at every trace token of kept fit traces AND 31B states at every hop's
    pre-value token (`' a'`) + `"Answer:"` pre-value token (`':'`) at L29..L33 + 30/50/70/85% grid."""
    t0 = time.time()
    layers, emb = PB._find_decoder_layers_and_embed(model)
    d_model = int(emb.weight.shape[1])
    assert len(layers) == 60
    assert tuple(PB._depth_to_layer_idx(len(layers), d) for d in DEPTH_GRID_PCTS) == TEACHER_DEPTH_GRID_LAYERS

    fit_aligned = [
        G1.align_g1_trace_tokens(tok, r["prompt_text"], r["verified"]["clean_trace"], r["verified"]["hop_val_char_spans"], r["verified"]["ans_val_char_span"])
        for r in kept_fit_records
    ]
    test_aligned = [
        G1.align_g1_trace_tokens(tok, r["prompt_text"], r["verified"]["clean_trace"], r["verified"]["hop_val_char_spans"], r["verified"]["ans_val_char_span"])
        for r in kept_test_records
    ]

    n_fit_trace_toks = sum(len(a["trace_tok_indices"]) for a in fit_aligned)
    est_bytes = n_fit_trace_toks * len(TEACHER_BAND_157) * d_model * 2
    storage_mode = "per_layer_L29_L33" if est_bytes < MAX_PER_LAYER_BYTES else "band_mean_L29_L33"
    n_fit_hops = sum(len(a["hop_preval_tok_indices"]) for a in fit_aligned)
    n_test_hops = sum(len(a["hop_preval_tok_indices"]) for a in test_aligned)

    cap: dict[int, torch.Tensor] = {}
    hooks = [
        layers[li].register_forward_hook(lambda _m, _i, o, idx=li: cap.__setitem__(idx, (o[0] if isinstance(o, tuple) else o).detach()))
        for li in TEACHER_ALL_LAYERS
    ]

    fit_band = {li: np.empty((n_fit_trace_toks, d_model), dtype=np.float16) for li in TEACHER_BAND_157} if storage_mode == "per_layer_L29_L33" else {"mean": np.empty((n_fit_trace_toks, d_model), dtype=np.float16)}
    fit_hop_pv = {li: np.empty((n_fit_hops, d_model), dtype=np.float16) for li in TEACHER_ALL_LAYERS}
    fit_ans_pv = {li: np.empty((len(fit_aligned), d_model), dtype=np.float16) for li in TEACHER_ALL_LAYERS}
    test_hop_pv = {li: np.empty((n_test_hops, d_model), dtype=np.float16) for li in TEACHER_ALL_LAYERS}
    test_ans_pv = {li: np.empty((len(test_aligned), d_model), dtype=np.float16) for li in TEACHER_ALL_LAYERS}

    try:
        tr_cur, hp_cur = 0, 0
        for pi, al in enumerate(fit_aligned):
            inp = torch.tensor([al["full_ids"]], dtype=torch.long, device=dev)
            cap.clear()
            with torch.autocast("cuda", dtype=torch.bfloat16):
                PB._forward_hidden_only(model, inp, torch.ones_like(inp))
            tr_t = torch.tensor(al["trace_tok_indices"], dtype=torch.long, device=dev)
            hp_t = torch.tensor(al["hop_preval_tok_indices"], dtype=torch.long, device=dev)
            ap = int(al["ans_preval_tok_idx"])
            nt, nh = len(al["trace_tok_indices"]), len(al["hop_preval_tok_indices"])
            if storage_mode == "per_layer_L29_L33":
                for li in TEACHER_BAND_157:
                    fit_band[li][tr_cur : tr_cur + nt] = cap[li][0, tr_t, :].to(torch.float16).cpu().numpy()
            else:
                bm = sum(cap[li][0, tr_t, :].float() for li in TEACHER_BAND_157) / float(len(TEACHER_BAND_157))
                fit_band["mean"][tr_cur : tr_cur + nt] = bm.to(torch.float16).cpu().numpy()
            for li in TEACHER_ALL_LAYERS:
                fit_hop_pv[li][hp_cur : hp_cur + nh] = cap[li][0, hp_t, :].to(torch.float16).cpu().numpy()
                fit_ans_pv[li][pi] = cap[li][0, ap, :].to(torch.float16).cpu().numpy()
            tr_cur += nt
            hp_cur += nh
            cap.clear()
            del inp, tr_t, hp_t
            if (pi + 1) % 250 == 0 or (pi + 1) == len(fit_aligned):
                print(f"  [ITEM168_R0_CAP:fit] {pi+1}/{len(fit_aligned)} ({time.time()-t0:.1f}s)", flush=True)

        th_cur = 0
        for pi, al in enumerate(test_aligned):
            inp = torch.tensor([al["full_ids"]], dtype=torch.long, device=dev)
            cap.clear()
            with torch.autocast("cuda", dtype=torch.bfloat16):
                PB._forward_hidden_only(model, inp, torch.ones_like(inp))
            hp_t = torch.tensor(al["hop_preval_tok_indices"], dtype=torch.long, device=dev)
            ap = int(al["ans_preval_tok_idx"])
            nh = len(al["hop_preval_tok_indices"])
            for li in TEACHER_ALL_LAYERS:
                test_hop_pv[li][th_cur : th_cur + nh] = cap[li][0, hp_t, :].to(torch.float16).cpu().numpy()
                test_ans_pv[li][pi] = cap[li][0, ap, :].to(torch.float16).cpu().numpy()
            th_cur += nh
            cap.clear()
            del inp, hp_t
            if (pi + 1) % 250 == 0 or (pi + 1) == len(test_aligned):
                print(f"  [ITEM168_R0_CAP:test] {pi+1}/{len(test_aligned)} ({time.time()-t0:.1f}s)", flush=True)
    finally:
        for hk in hooks:
            hk.remove()

    def _pack_flat(seqs: list[list[int]]) -> tuple[np.ndarray, np.ndarray]:
        offs = [0]
        flat: list[int] = []
        for s in seqs:
            flat.extend(s)
            offs.append(len(flat))
        return np.array(flat, dtype=np.int32), np.array(offs, dtype=np.int64)

    fit_fids_flat, fit_fids_off = _pack_flat([a["full_ids"] for a in fit_aligned])
    fit_tr_flat, fit_tr_off = _pack_flat([a["trace_tok_indices"] for a in fit_aligned])
    fit_hp_flat, fit_hp_off = _pack_flat([a["hop_preval_tok_indices"] for a in fit_aligned])
    test_fids_flat, test_fids_off = _pack_flat([a["full_ids"] for a in test_aligned])
    test_hp_flat, test_hp_off = _pack_flat([a["hop_preval_tok_indices"] for a in test_aligned])

    arrays: dict[str, Any] = {
        "storage_mode": np.array(storage_mode),
        "teacher_rev_sha": np.array(teacher_rev_sha),
        "fit_dataset_sha256": np.array(ds_manifest["sha256"]["fit"]),
        "test_dataset_sha256": np.array(ds_manifest["sha256"]["test"]),
        "teacher_band_157": np.array(TEACHER_BAND_157, dtype=np.int32),
        "teacher_depth_grid_layers": np.array(TEACHER_DEPTH_GRID_LAYERS, dtype=np.int32),
        "fit_kept_item_idx": np.array([r["fit_idx"] for r in kept_fit_records], dtype=np.int32),
        "fit_kept_depths": np.array([r["depth_d"] for r in kept_fit_records], dtype=np.int16),
        "fit_full_ids_flat": fit_fids_flat,
        "fit_full_ids_offsets": fit_fids_off,
        "fit_trace_tok_in_full_flat": fit_tr_flat,
        "fit_trace_offsets": fit_tr_off,
        "fit_hop_preval_in_full_flat": fit_hp_flat,
        "fit_hop_preval_offsets": fit_hp_off,
        "fit_ans_preval_in_full": np.array([a["ans_preval_tok_idx"] for a in fit_aligned], dtype=np.int32),
        "test_kept_global_idx": np.array([r["global_idx"] for r in kept_test_records], dtype=np.int32),
        "test_kept_depths": np.array([r["depth_d"] for r in kept_test_records], dtype=np.int16),
        "test_full_ids_flat": test_fids_flat,
        "test_full_ids_offsets": test_fids_off,
        "test_hop_preval_in_full_flat": test_hp_flat,
        "test_hop_preval_offsets": test_hp_off,
        "test_ans_preval_in_full": np.array([a["ans_preval_tok_idx"] for a in test_aligned], dtype=np.int32),
    }
    if storage_mode == "per_layer_L29_L33":
        for li in TEACHER_BAND_157:
            arrays[f"fit_band_L{li}"] = fit_band[li]
    else:
        arrays["fit_band_mean_L29_L33"] = fit_band["mean"]
    for li in TEACHER_ALL_LAYERS:
        arrays[f"fit_hop_pv_L{li}"] = fit_hop_pv[li]
        arrays[f"fit_ans_pv_L{li}"] = fit_ans_pv[li]
        arrays[f"test_hop_pv_L{li}"] = test_hop_pv[li]
        arrays[f"test_ans_pv_L{li}"] = test_ans_pv[li]

    out_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out_npz, **arrays)
    pack_sha = _sha256_file(out_npz)
    return {
        "filename": out_npz.name,
        "size_mb": round(out_npz.stat().st_size / (1024 * 1024), 2),
        "sha256": pack_sha,
        "dtype": "float16",
        "fit_band_storage_mode": storage_mode,
        "n_fit_kept_traces": len(fit_aligned),
        "n_fit_kept_trace_tokens": int(n_fit_trace_toks),
        "n_fit_kept_hop_preval_tokens": int(n_fit_hops),
        "n_test_kept_traces": len(test_aligned),
        "n_test_kept_hop_preval_tokens": int(n_test_hops),
    }


def evaluate_g1_difficulty_gate(teacher_by_d: dict[str, Any], e4b_by_d: dict[str, Any]) -> dict[str, Any]:
    """Locked difficulty gate (Referee Note 20:40 PT): usable if 31B worked >= 0.85 AND E4B direct <= 0.65
    (order-averaged; chance 0.50) at D=7, else read D=9."""
    t7 = float(teacher_by_d["D7"]["worked"]["order_avg_final_acc"])
    e7 = float(e4b_by_d["D7"]["direct"]["order_avg_acc"])
    t9 = float(teacher_by_d["D9"]["worked"]["order_avg_final_acc"])
    e9 = float(e4b_by_d["D9"]["direct"]["order_avg_acc"])
    pass_d7 = (t7 >= GATE_TEACHER_WORKED_MIN) and (e7 <= GATE_E4B_DIRECT_MAX)
    pass_d9 = (t9 >= GATE_TEACHER_WORKED_MIN) and (e9 <= GATE_E4B_DIRECT_MAX)
    if pass_d7:
        branch = "D7_qualified"
        usable = True
        qual_d = 7
    elif pass_d9:
        branch = "D7_failed_fallback_D9_qualified"
        usable = True
        qual_d = 9
    else:
        branch = "neither_D7_nor_D9_qualified"
        usable = False
        qual_d = None
    return {
        "rule": "teacher_worked_order_avg >= 0.85 AND e4b_direct_order_avg <= 0.65 (chance 0.50) at D=7, else read D=9",
        "D7_teacher_worked_order_avg": round(t7, 5),
        "D7_e4b_direct_order_avg": round(e7, 5),
        "D7_passed": bool(pass_d7),
        "D9_teacher_worked_order_avg": round(t9, 5),
        "D9_e4b_direct_order_avg": round(e9, 5),
        "D9_passed": bool(pass_d9),
        "branch_taken": branch,
        "task_usable": bool(usable),
        "qualifying_difficulty_d": qual_d,
        "training_authorized": False,
        "training_authorization_note": "Item 168 training strictly requires separate author approval AFTER reviewing this R0 report.",
    }


def _self_test() -> None:
    def _mk(w7, d7, w9, d9):
        t = {"D7": {"worked": {"order_avg_final_acc": w7}}, "D9": {"worked": {"order_avg_final_acc": w9}}}
        e = {"D7": {"direct": {"order_avg_acc": d7}}, "D9": {"direct": {"order_avg_acc": d9}}}
        return evaluate_g1_difficulty_gate(t, e)

    assert _mk(0.95, 0.55, 0.90, 0.52)["task_usable"] is True and _mk(0.95, 0.55, 0.90, 0.52)["qualifying_difficulty_d"] == 7
    assert _mk(0.95, 0.72, 0.90, 0.58)["task_usable"] is True and _mk(0.95, 0.72, 0.90, 0.58)["qualifying_difficulty_d"] == 9
    assert _mk(0.75, 0.55, 0.80, 0.55)["task_usable"] is False
    assert _mk(0.95, 0.55, 0.90, 0.52)["training_authorized"] is False
    print("[ITEM168_R0_G1_SELF_TEST] PASS (all difficulty-gate branches + training_authorized=False verified)")


def main() -> None:
    repo_root = Path(__file__).resolve().parents[5]
    ap = argparse.ArgumentParser(description="Item 168 R0 (G1 branching DAG): teacher & E4B traces, pack capture, difficulty gate")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--out-dir", type=Path, default=repo_root.parent / "item168_g1_out")
    ap.add_argument("--out-json", type=Path, default=SCRIPT_DIR.parent / "v4_reasoning_unlock" / "exploratory_item168_g1_r0_teacher_traces_report.json")
    ap.add_argument("--bs-short", type=int, default=64)
    ap.add_argument("--bs-long", type=int, default=32)
    args = ap.parse_args()

    if args.self_test:
        _self_test()
        return

    assert torch.cuda.is_available(), "CUDA GPU required for Item 168 R0"
    t0_all = time.time()
    hf_token = os.environ.get("HF_TOKEN") or None
    dev = torch.device("cuda")

    print("[ITEM168_R0] Running mandatory 1,000/D surface-cue audit...", flush=True)
    audit_1k = G1.audit_surface_cues_1000_per_d()
    ds = G1.generate_item168_g1_datasets()

    # 1) Teacher 31B base
    model_t, tok_t, rev_t = PB._load_model_bf16(TEACHER_HF_ID, hf_token)
    res_t = _eval_model_order_balanced_by_d(model_t, tok_t, ds, dev, "31B", args.bs_short, args.bs_long, collect_fit_traces=True)
    pack_meta = _capture_31b_g1_pack(
        model_t, tok_t, res_t["kept_fit_records"], res_t["kept_test_records"],
        dev, args.out_dir / "item168_g1_r0_teacher_pack_local.npz", rev_t, ds["manifest"],
    )
    del model_t
    gc.collect()
    torch.cuda.empty_cache()

    # 2) Student E4B base
    model_s, tok_s, rev_s = PB._load_model_bf16(STUDENT_HF_ID, hf_token)
    res_s = _eval_model_order_balanced_by_d(model_s, tok_s, ds, dev, "E4B", args.bs_short, args.bs_long, collect_fit_traces=False)
    del model_s
    gc.collect()
    torch.cuda.empty_cache()

    gate = evaluate_g1_difficulty_gate(res_t["test_by_difficulty"], res_s["test_by_difficulty"])
    report = {
        "status": "EXPLORATORY_UNREGISTERED",
        "item": "item168_g1_r0_branching_dag_teacher_traces",
        "source_directive": "REFEREE NOTE 2026-12-02 20:40 PT (BENJAMIN APPROVED Item 168 R0 ONLY; NO TRAINING)",
        "student_training_performed": False,
        "script_sha256": _sha256_file(Path(__file__).resolve()),
        "generator_sha256": _sha256_file(SCRIPT_DIR / "item168_g1_branching_dag.py"),
        "pre_run_surface_cue_audit_1000_per_d": audit_1k,
        "dataset_manifest": ds["manifest"],
        "models": {
            "teacher": {"hf_id": TEACHER_HF_ID, "rev_sha": rev_t, "precision": "bfloat16", "band_157": list(TEACHER_BAND_157), "depth_grid": list(TEACHER_DEPTH_GRID_LAYERS)},
            "student": {"hf_id": STUDENT_HF_ID, "rev_sha": rev_s, "precision": "bfloat16"},
        },
        "teacher_31b_base": {
            "batch_vs_b1_parity": res_t["batch_vs_b1_parity"],
            "fit_traces": res_t["fit_traces"],
            "test_by_difficulty": res_t["test_by_difficulty"],
        },
        "student_e4b_base": {
            "batch_vs_b1_parity": res_s["batch_vs_b1_parity"],
            "test_by_difficulty": res_s["test_by_difficulty"],
        },
        "captured_activation_pack": pack_meta,
        "task_difficulty_gate": gate,
        "elapsed_s": round(time.time() - t0_all, 1),
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"[ITEM168_R0] DONE_OK json={args.out_json.name} sha={_sha256_file(args.out_json)[:12]} usable={gate['task_usable']} D_qual={gate['qualifying_difficulty_d']}", flush=True)


if __name__ == "__main__":
    main()
