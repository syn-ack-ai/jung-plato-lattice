#!/usr/bin/env python3
"""
Exploratory Item 159 Section C.2 + Section E Follow-Up (2026-12-01 10:15 PT & 12:33 PT) —
  - C.2: Exact Paired Item Counts (right->wrong, wrong->right) Between k=0, k=4, and k=8 Across Every ARN Partition.
  - E.1: Per-partition P(A), content-answered share (same story in both orders), and per-prompt accuracy (actual
         answers) beside order-averaged accuracy at k=0, k=4, k=8.
  - E.2: On far_vs_far and far_vs_near (k=0 -> k=4), per transition cell (both_right, wrong_to_right,
         right_to_wrong, both_wrong): median |order_avg_margin| at k=0, content-answered share at k=0,
         and 10k item-bootstrap 95% CI for median(wrong_to_right) - median(both_wrong).
         Locked reading: "examples released a faint preference" if wrong_to_right k=0 median |margin| < both_wrong
         with 95% CI strictly below 0; otherwise "examples changed the preference".
  - Saves per-item both-order logit diffs (`diff_ab`, `diff_ba`) outside git when `--save-margins-npz` is passed
    (and supports `--from-margins-npz` for pure-CPU re-analysis without touching the GPU).

STATUS: EXPLORATORY_UNREGISTERED (ZERO TRAINING; read-only inference; zero ARN text stored).
Uses the exact same 596-item strict 3-story test split and exact same seed=159001 non-alternating
few-shot prefixes as `run_exploratory_item159_fewshot_base_models_cuda.py`, asserting 100% parity
with the committed Item 159 report accuracies when `--item159-report-json` is provided.
"""
import argparse
import csv
import gc
import hashlib
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import extract_partb_108_109_110_111_113b_cuda as PB
import run_exploratory_item142_stageBC_cuda as SBC
import run_exploratory_item150_anchor_swap_comparison_stage_cuda as I150
import run_exploratory_item156_working_out_relay_cuda as I156
import run_exploratory_item159_fewshot_base_models_cuda as I159

PARTITIONS = I159.PARTITIONS
KS = (0, 4, 8)


@torch.no_grad()
def _score_pairs_exact_b1_full(model, pairs: list[tuple[list[int], list[int]]], tok_A: int, tok_B: int, dev, use_bf16: bool) -> dict:
    """Identical B=1 forward passes to `I159._score_pairs_exact_b1`, also returning raw `diff_ab`, `diff_ba`,
    `same_story` (same story chosen in both orders), and `per_prompt_hit`."""
    model.eval()
    n = len(pairs)
    diff_ab = np.empty(n, dtype=np.float64)
    diff_ba = np.empty(n, dtype=np.float64)
    for i, (ids_ab, ids_ba) in enumerate(pairs):
        for j, ids in enumerate((ids_ab, ids_ba)):
            inp = torch.tensor([ids], dtype=torch.long, device=dev)
            if use_bf16:
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    lg = model(input_ids=inp, use_cache=False).logits[0, -1].float()
            else:
                lg = model(input_ids=inp, use_cache=False).logits[0, -1].float()
            d_ab = float(lg[tok_A].item() - lg[tok_B].item())
            if j == 0:
                diff_ab[i] = d_ab
            else:
                diff_ba[i] = d_ab
            del inp
    return _arrays_from_diffs(diff_ab, diff_ba)


def _arrays_from_diffs(diff_ab: np.ndarray, diff_ba: np.ndarray) -> dict:
    diff_ab = np.asarray(diff_ab, dtype=np.float64)
    diff_ba = np.asarray(diff_ba, dtype=np.float64)
    m_ord1 = diff_ab
    m_ord2 = -diff_ba
    order_avg_margin = 0.5 * (m_ord1 + m_ord2)
    hit = (order_avg_margin > 0.0).astype(np.float64)
    same_story = ((diff_ab > 0.0) != (diff_ba > 0.0)).astype(np.float64)
    same_story_correct = ((diff_ab > 0.0) & (diff_ba < 0.0)).astype(np.float64)
    per_prompt_hit = 0.5 * ((diff_ab > 0.0).astype(np.float64) + (diff_ba < 0.0).astype(np.float64))
    return {
        "diff_ab": diff_ab,
        "diff_ba": diff_ba,
        "margin": order_avg_margin,
        "hit": hit,
        "same_story": same_story,
        "same_story_correct": same_story_correct,
        "per_prompt_hit": per_prompt_hit,
    }


def _section_E1_per_k(sc: dict, test_cats: np.ndarray) -> dict:
    """Section E.1: per partition (+ total), P(A), content-answered share (same story in both orders),
    per-prompt accuracy (actual answers), beside order-averaged accuracy."""
    def _one(mask: np.ndarray) -> dict:
        dab = sc["diff_ab"][mask]
        dba = sc["diff_ba"][mask]
        ss = sc["same_story"][mask]
        ssc = sc["same_story_correct"][mask]
        pph = sc["per_prompt_hit"][mask]
        oah = sc["hit"][mask]
        n = int(mask.sum())
        n_ss = int(ss.sum())
        n_ssc = int(ssc.sum())
        pA_ab = float((dab > 0.0).mean())
        pA_ba = float((dba > 0.0).mean())
        return {
            "n_items": n,
            "n_prompts": 2 * n,
            "pA": round(0.5 * (pA_ab + pA_ba), 5),
            "pA_ord_ab": round(pA_ab, 5),
            "pA_ord_ba": round(pA_ba, 5),
            "content_answered_share": round(float(ss.mean()), 5),
            "content_answered_count": f"{n_ss}/{n}",
            "acc_among_content_answered": round(float(n_ssc / n_ss), 5) if n_ss > 0 else None,
            "per_prompt_acc_actual_answers": round(float(pph.mean()), 5),
            "order_avg_acc": round(float(oah.mean()), 5),
        }
    out = {"total": _one(np.ones(len(test_cats), dtype=bool))}
    for p in PARTITIONS:
        out[p] = _one(test_cats == p)
    return out


def _section_E2_k0_to_k4(sc0: dict, sc4: dict, test_cats: np.ndarray, tag_prefix: str) -> dict:
    """Section E.2: on far_vs_far and far_vs_near (k=0 -> k=4), per transition cell:
    median |order_avg_margin| at k=0, content-answered share at k=0, and 10k item-bootstrap 95% CI
    for median(wrong_to_right) - median(both_wrong)."""
    out = {}
    for part in ("far_vs_far", "far_vs_near"):
        pm = (test_cats == part)
        h0 = sc0["hit"][pm] > 0.5
        h4 = sc4["hit"][pm] > 0.5
        m0_abs = np.abs(sc0["margin"][pm])
        m0_signed = sc0["margin"][pm]
        ss0 = sc0["same_story"][pm]

        cell_masks = {
            "both_right": h4 & h0,
            "wrong_to_right": h4 & (~h0),
            "right_to_wrong": (~h4) & h0,
            "both_wrong": (~h4) & (~h0),
        }
        cells_out = {}
        for cname, cm in cell_masks.items():
            n_c = int(cm.sum())
            vals = m0_abs[cm]
            svals = m0_signed[cm]
            ss_c = ss0[cm]
            cells_out[cname] = {
                "n": n_c,
                "median_abs_order_avg_margin_k0": round(float(np.median(vals)), 5) if n_c > 0 else None,
                "iqr_abs_order_avg_margin_k0": [round(float(np.quantile(vals, 0.25)), 5), round(float(np.quantile(vals, 0.75)), 5)] if n_c > 0 else None,
                "mean_abs_order_avg_margin_k0": round(float(vals.mean()), 5) if n_c > 0 else None,
                "median_signed_order_avg_margin_k0": round(float(np.median(svals)), 5) if n_c > 0 else None,
                "content_answered_share_at_k0": round(float(ss_c.mean()), 5) if n_c > 0 else None,
                "content_answered_count_at_k0": f"{int(ss_c.sum())}/{n_c}",
            }

        w2r_v = m0_abs[cell_masks["wrong_to_right"]]
        bw_v = m0_abs[cell_masks["both_wrong"]]
        obs_diff = float(np.median(w2r_v) - np.median(bw_v))

        # Primary 10k group-stratified item bootstrap (resampling w2r and bw cells independently)
        rng = np.random.default_rng(I159._det_seed(f"{tag_prefix}|E2|{part}|med_diff"))
        idx_w = rng.integers(0, len(w2r_v), size=(10000, len(w2r_v)))
        idx_b = rng.integers(0, len(bw_v), size=(10000, len(bw_v)))
        b_diffs = np.median(w2r_v[idx_w], axis=1) - np.median(bw_v[idx_b], axis=1)
        ci_lo, ci_hi = float(np.quantile(b_diffs, 0.025)), float(np.quantile(b_diffs, 0.975))

        # Secondary sensitivity: 10k joint-partition item bootstrap (resampling all n_part items together)
        rng_j = np.random.default_rng(I159._det_seed(f"{tag_prefix}|E2|{part}|med_diff_joint"))
        n_part = int(pm.sum())
        w2r_flag = cell_masks["wrong_to_right"]
        bw_flag = cell_masks["both_wrong"]
        j_diffs = []
        for _ in range(10000):
            ii = rng_j.integers(0, n_part, size=n_part)
            wv = m0_abs[ii][w2r_flag[ii]]
            bv = m0_abs[ii][bw_flag[ii]]
            if len(wv) > 0 and len(bv) > 0:
                j_diffs.append(float(np.median(wv) - np.median(bv)))
        j_arr = np.asarray(j_diffs, dtype=np.float64)
        j_ci = [round(float(np.quantile(j_arr, 0.025)), 5), round(float(np.quantile(j_arr, 0.975)), 5)]

        # Referee 2026-12-01 12:50 PT Section F (supersedes two-outcome reading BEFORE Section E runs):
        # Three outcomes on primary (cell-stratified) bootstrap CI for median(|m0|[w2r]) - median(|m0|[bw]):
        if ci_hi < 0.0:
            reading_E = "examples released a faint preference"
        elif ci_lo > 0.0:
            reading_E = "examples changed firm preferences"
        else:
            reading_E = "not separated on this example set"
        out[part] = {
            "cells": cells_out,
            "wrong_to_right_minus_both_wrong_median_abs_margin_k0": {
                "n_w2r": int(len(w2r_v)),
                "n_bw": int(len(bw_v)),
                "median_w2r": round(float(np.median(w2r_v)), 5),
                "median_bw": round(float(np.median(bw_v)), 5),
                "obs_diff_w2r_minus_bw": round(obs_diff, 5),
                "ci95_item_boot_10k": [round(ci_lo, 5), round(ci_hi, 5)],
                "ci_high_lt_0": bool(ci_hi < 0.0),
                "ci_low_gt_0": bool(ci_lo > 0.0),
                "ci95_joint_partition_boot_10k_sensitivity": j_ci,
            },
            "locked_reading_E": reading_E,
            "reading_note": ("descriptive, n = 13" if (part == "far_vs_near" and len(w2r_v) == 13) else None),
        }
    return out


def _paired_transition_stats(h_new: np.ndarray, h_old: np.ndarray, seed: int) -> dict:
    a = np.asarray(h_new, dtype=np.float64) > 0.5
    b = np.asarray(h_old, dtype=np.float64) > 0.5
    both_right = int(np.sum(a & b))
    both_wrong = int(np.sum((~a) & (~b)))
    wrong_to_right = int(np.sum(a & (~b)))
    right_to_wrong = int(np.sum((~a) & b))
    boot = I156._paired_boot_diff_ci(a.astype(np.float64), b.astype(np.float64), seed)
    return {
        "n": int(len(a)),
        "acc_old": round(float(b.mean()), 5),
        "acc_new": round(float(a.mean()), 5),
        "both_right": both_right,
        "both_wrong": both_wrong,
        "wrong_to_right": wrong_to_right,
        "right_to_wrong": right_to_wrong,
        "net_flips": wrong_to_right - right_to_wrong,
        "diff_boot_ci95": boot,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arn-csv", type=Path, required=True)
    ap.add_argument("--item159-report-json", type=Path, default=None)
    ap.add_argument("--models", type=str, default="gemma4_31b_base")
    ap.add_argument("--save-margins-npz", type=Path, default=None, help="Save per-item both-order logit diffs outside git")
    ap.add_argument("--from-margins-npz", type=Path, default=None, help="CPU-only: compute C.2 + E.1 + E.2 from saved margins NPZ")
    ap.add_argument("--out-json", type=Path, required=True)
    args = ap.parse_args()

    t0 = time.time()
    hf_token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    if not hf_token and Path("/root/.cache/huggingface/token").exists():
        hf_token = Path("/root/.cache/huggingface/token").read_text(encoding="utf-8").strip()

    arn_rows = I150._load_arn_rows(args.arn_csv)
    with args.arn_csv.open("r", encoding="utf-8-sig", newline="") as f:
        provs = [r["proverb"].strip() for r in csv.DictReader(f)]
    for row, pv in zip(arn_rows, provs):
        row["proverb"] = pv
    fit_idx, test_idx, split_meta = I156.build_strict_3story_disjoint_arn_split(arn_rows)
    arn_examples, arn_ex_meta = I159._select_arn_fewshot_examples(arn_rows, fit_idx, test_idx)
    test_cats = np.array([arn_rows[int(i)]["category"] for i in test_idx])
    arn_prefixes = {
        0: "",
        4: "".join(I159._format_example(e["query"], e["cand_a"], e["cand_b"], e["ans"]) for e in arn_examples[:4]),
        8: "".join(I159._format_example(e["query"], e["cand_a"], e["cand_b"], e["ans"]) for e in arn_examples[:8]),
    }

    prev_rep = json.loads(args.item159_report_json.read_text(encoding="utf-8")) if (args.item159_report_json and args.item159_report_json.exists()) else None
    m_list = [x.strip() for x in args.models.split(",") if x.strip()]
    out_models = {}
    saved_margins = {"test_idx": test_idx.astype(np.int32), "test_cats": test_cats}
    loaded_npz = dict(np.load(args.from_margins_npz, allow_pickle=True)) if (args.from_margins_npz and args.from_margins_npz.exists()) else None

    for mkey in m_list:
        repo_id = PB.MODEL_REGISTRY[mkey]
        use_fp32 = (mkey == "qwen3_06b_base")
        prec_str = "float32" if use_fp32 else "bfloat16"
        conds = (("native", ""), ("newline_prefix", "\n")) if mkey == "qwen3_06b_base" else (("native", ""),)
        if loaded_npz is not None:
            model, tok, dev = None, None, None
            rev_sha = str(loaded_npz.get(f"{mkey}__rev_sha", "from_margins_npz"))
        else:
            print(f"[ITEM159_C2] loading {mkey} ({repo_id}, precision={prec_str})...", flush=True)
            if use_fp32:
                tok = AutoTokenizer.from_pretrained(repo_id, token=hf_token)
                if tok.pad_token_id is None:
                    tok.pad_token = tok.eos_token
                model = AutoModelForCausalLM.from_pretrained(repo_id, dtype=torch.float32, token=hf_token).to("cuda")
                model.eval()
                rev_sha = str(getattr(model.config, "_commit_hash", "unknown"))
            else:
                model, tok, rev_sha = PB._load_model_bf16(repo_id, hf_token=hf_token)
            dev = next(model.parameters()).device
            tok_A = tok.encode("Answer: Option A", add_special_tokens=False)[-1]
            tok_B = tok.encode("Answer: Option B", add_special_tokens=False)[-1]
            saved_margins[f"{mkey}__rev_sha"] = np.array(rev_sha)

        m_res = {"hf_id": repo_id, "hf_revision_sha": rev_sha, "precision": prec_str, "conditions": {}}

        for cname, cpref in conds:
            sc_by_k = {}
            for k in KS:
                if loaded_npz is not None:
                    dab = loaded_npz[f"{mkey}__{cname}__k{k}__diff_ab"]
                    dba = loaded_npz[f"{mkey}__{cname}__k{k}__diff_ba"]
                    sc = _arrays_from_diffs(dab, dba)
                else:
                    pairs = []
                    for i in test_idx.tolist():
                        r = arn_rows[int(i)]
                        p_ab = cpref + arn_prefixes[k] + SBC.R2_PROMPT_TEMPLATE.format(anchor=r["query"], cand_a=r["analogy"], cand_b=r["distractor"])
                        p_ba = cpref + arn_prefixes[k] + SBC.R2_PROMPT_TEMPLATE.format(anchor=r["query"], cand_a=r["distractor"], cand_b=r["analogy"])
                        pairs.append((SBC._encode_native(tok, p_ab), SBC._encode_native(tok, p_ba)))
                    sc = _score_pairs_exact_b1_full(model, pairs, tok_A, tok_B, dev, use_bf16=(not use_fp32))
                    saved_margins[f"{mkey}__{cname}__k{k}__diff_ab"] = sc["diff_ab"].astype(np.float32)
                    saved_margins[f"{mkey}__{cname}__k{k}__diff_ba"] = sc["diff_ba"].astype(np.float32)
                sc_by_k[k] = sc
                if prev_rep is not None and mkey in prev_rep.get("models", {}):
                    ref_tot = prev_rep["models"][mkey]["conditions"][cname]["arn_strict_test_596"][f"k{k}"]["total"]
                    obs_tot = round(float(sc["hit"].mean()), 5)
                    assert abs(obs_tot - ref_tot) <= 1e-5, f"Parity mismatch {mkey}/{cname}/k{k}: {obs_tot} vs {ref_tot}"

            pairs_out = {}
            for k_old, k_new in ((0, 4), (0, 8), (4, 8)):
                tag = f"k{k_old}_to_k{k_new}"
                p_dict = {"total": _paired_transition_stats(sc_by_k[k_new]["hit"], sc_by_k[k_old]["hit"], I159._det_seed(f"159c2|{mkey}|{cname}|{tag}|tot"))}
                for p in PARTITIONS:
                    mask = test_cats == p
                    p_dict[p] = _paired_transition_stats(sc_by_k[k_new]["hit"][mask], sc_by_k[k_old]["hit"][mask], I159._det_seed(f"159c2|{mkey}|{cname}|{tag}|{p}"))
                pairs_out[tag] = p_dict
                fvn = p_dict["far_vs_near"]
                fvf = p_dict["far_vs_far"]
                print(
                    f"[ITEM159_C2] {mkey:16s} [{cname:6s}] {tag} | "
                    f"fvn: w2r={fvn['wrong_to_right']} r2w={fvn['right_to_wrong']} diff={fvn['diff_boot_ci95']['obs']:+.4f} {fvn['diff_boot_ci95']['ci95']} | "
                    f"fvf: w2r={fvf['wrong_to_right']} r2w={fvf['right_to_wrong']} diff={fvf['diff_boot_ci95']['obs']:+.4f} {fvf['diff_boot_ci95']['ci95']}",
                    flush=True,
                )

            sec_E1 = {f"k{k}": _section_E1_per_k(sc_by_k[k], test_cats) for k in KS}
            sec_E2 = _section_E2_k0_to_k4(sc_by_k[0], sc_by_k[4], test_cats, f"159E|{mkey}|{cname}")
            for part in ("far_vs_far", "far_vs_near"):
                e2p = sec_E2[part]
                md = e2p["wrong_to_right_minus_both_wrong_median_abs_margin_k0"]
                print(
                    f"[ITEM159_E2] {mkey:16s} [{cname:6s}] {part:11s} | med|m0| w2r={md['median_w2r']:.5f} bw={md['median_bw']:.5f} "
                    f"diff={md['obs_diff_w2r_minus_bw']:+.5f} ci={md['ci95_item_boot_10k']} | {e2p['locked_reading_E']}",
                    flush=True,
                )

            m_res["conditions"][cname] = {
                "parity_with_item159_verified": bool(prev_rep is not None),
                "paired_transitions": pairs_out,
                "section_E1_per_k_actual_vs_order_avg": sec_E1,
                "section_E2_k0_to_k4_margin_by_cell": sec_E2,
            }
        out_models[mkey] = m_res
        if model is not None:
            del model, tok
            gc.collect()
            torch.cuda.empty_cache()

    saved_margins_sha = None
    if args.save_margins_npz is not None and loaded_npz is None:
        args.save_margins_npz.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(args.save_margins_npz, **saved_margins)
        saved_margins_sha = hashlib.sha256(args.save_margins_npz.read_bytes()).hexdigest()
        print(f"[ITEM159_C2] saved per-item both-order margins -> {args.save_margins_npz.name} sha={saved_margins_sha[:12]}", flush=True)

    rep = {
        "status": "COMPLETE",
        "exploratory_only": True,
        "item": "Item 159 Section C.2 + Section E — Paired Transitions, Per-Prompt Actual Answers, & k=0 Margin Analysis by Transition Cell",
        "zero_arn_text_stored": True,
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "item159_report_sha256": hashlib.sha256(args.item159_report_json.read_bytes()).hexdigest() if (args.item159_report_json and args.item159_report_json.exists()) else None,
        "saved_margins_npz_name": args.save_margins_npz.name if args.save_margins_npz else (args.from_margins_npz.name if args.from_margins_npz else None),
        "saved_margins_npz_sha256": saved_margins_sha or (hashlib.sha256(args.from_margins_npz.read_bytes()).hexdigest() if (args.from_margins_npz and args.from_margins_npz.exists()) else None),
        "arn_strict_3story_split": split_meta,
        "arn_fewshot_examples_meta": arn_ex_meta,
        "models": out_models,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
    print(f"[ITEM159_C2] ALL_DONE out={args.out_json.name} elapsed_s={rep['elapsed_sec']}", flush=True)


if __name__ == "__main__":
    main()
