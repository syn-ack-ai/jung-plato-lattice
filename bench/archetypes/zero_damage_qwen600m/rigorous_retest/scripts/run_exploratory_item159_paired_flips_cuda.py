#!/usr/bin/env python3
"""
Exploratory Item 159 Section C.2 Follow-Up (2026-12-01 10:15 PT) — Exact Paired Item Counts
(right->wrong, wrong->right) Between k=0, k=4, and k=8 Across Every ARN Partition with 95% CIs.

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

    for mkey in m_list:
        repo_id = PB.MODEL_REGISTRY[mkey]
        use_fp32 = (mkey == "qwen3_06b_base")
        prec_str = "float32" if use_fp32 else "bfloat16"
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
        conds = (("native", ""), ("newline_prefix", "\n")) if mkey == "qwen3_06b_base" else (("native", ""),)
        m_res = {"hf_id": repo_id, "hf_revision_sha": rev_sha, "precision": prec_str, "conditions": {}}

        for cname, cpref in conds:
            hits_by_k = {}
            for k in KS:
                pairs = []
                for i in test_idx.tolist():
                    r = arn_rows[int(i)]
                    p_ab = cpref + arn_prefixes[k] + SBC.R2_PROMPT_TEMPLATE.format(anchor=r["query"], cand_a=r["analogy"], cand_b=r["distractor"])
                    p_ba = cpref + arn_prefixes[k] + SBC.R2_PROMPT_TEMPLATE.format(anchor=r["query"], cand_a=r["distractor"], cand_b=r["analogy"])
                    pairs.append((SBC._encode_native(tok, p_ab), SBC._encode_native(tok, p_ba)))
                sc = I159._score_pairs_exact_b1(model, pairs, tok_A, tok_B, dev, use_bf16=(not use_fp32))
                hits_by_k[k] = sc["hit"]
                if prev_rep is not None and mkey in prev_rep.get("models", {}):
                    ref_tot = prev_rep["models"][mkey]["conditions"][cname]["arn_strict_test_596"][f"k{k}"]["total"]
                    obs_tot = round(float(sc["hit"].mean()), 5)
                    assert abs(obs_tot - ref_tot) <= 1e-5, f"Parity mismatch {mkey}/{cname}/k{k}: {obs_tot} vs {ref_tot}"

            pairs_out = {}
            for k_old, k_new in ((0, 4), (0, 8), (4, 8)):
                tag = f"k{k_old}_to_k{k_new}"
                p_dict = {"total": _paired_transition_stats(hits_by_k[k_new], hits_by_k[k_old], I159._det_seed(f"159c2|{mkey}|{cname}|{tag}|tot"))}
                for p in PARTITIONS:
                    mask = test_cats == p
                    p_dict[p] = _paired_transition_stats(hits_by_k[k_new][mask], hits_by_k[k_old][mask], I159._det_seed(f"159c2|{mkey}|{cname}|{tag}|{p}"))
                pairs_out[tag] = p_dict
                fvn = p_dict["far_vs_near"]
                fvf = p_dict["far_vs_far"]
                print(
                    f"[ITEM159_C2] {mkey:16s} [{cname:6s}] {tag} | "
                    f"fvn: w2r={fvn['wrong_to_right']} r2w={fvn['right_to_wrong']} diff={fvn['diff_boot_ci95']['obs']:+.4f} {fvn['diff_boot_ci95']['ci95']} | "
                    f"fvf: w2r={fvf['wrong_to_right']} r2w={fvf['right_to_wrong']} diff={fvf['diff_boot_ci95']['obs']:+.4f} {fvf['diff_boot_ci95']['ci95']}",
                    flush=True,
                )
            m_res["conditions"][cname] = {"parity_with_item159_verified": bool(prev_rep is not None), "paired_transitions": pairs_out}
        out_models[mkey] = m_res
        del model, tok
        gc.collect()
        torch.cuda.empty_cache()

    rep = {
        "status": "COMPLETE",
        "exploratory_only": True,
        "item": "Item 159 Section C.2 — Paired Item Transition Counts (right->wrong, wrong->right) Between k=0, k=4, k=8 Across Every Partition",
        "zero_arn_text_stored": True,
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "item159_report_sha256": hashlib.sha256(args.item159_report_json.read_bytes()).hexdigest() if (args.item159_report_json and args.item159_report_json.exists()) else None,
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
