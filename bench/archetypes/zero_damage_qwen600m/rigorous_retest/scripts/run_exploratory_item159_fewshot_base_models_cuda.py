#!/usr/bin/env python3
"""
Exploratory Item 159 (Section C, 2026-12-01 06:35 PT) — Few-Shot Check on the Five Base Models of Item 150.

STATUS: EXPLORATORY_UNREGISTERED (ZERO TRAINING; pre-committed before running;
zero ARN/StoryAnalogy text stored in repo/JSON/logs).

Exact Specification (Author's Direction Section C):
  1. Models: the five base models of Item 150:
     - `gemma4_31b_base` (`google/gemma-4-31B`, bf16)
     - `gemma4_e4b_base` (`google/gemma-4-E4B`, bf16)
     - `qwen35_9b_base` (`Qwen/Qwen3.5-9B-Base`, bf16)
     - `llama31_8b_base` (`meta-llama/Llama-3.1-8B`, bf16)
     - `qwen3_06b_base` (`Qwen/Qwen3-0.6B-Base`, **fp32** per Referee Section A.5; run both native & newline-prefixed)
  2. ARN: k = 0 (zero-shot), k = 4, and k = 8 solved examples before each test item, drawn from the
     strict 3-story-disjoint selection half (`fit=268`, ZERO shared proverb and ZERO shared story with
     any test item, verified by assert), answers balanced A/B (2A/2B for k=4; 4A/4B for k=8; balanced
     across all 4 partitions), fixed by seed. Score the strict 3-story test set (`596` items) in BOTH orders.
  3. Report per (model, k): precision, all 4 partitions (`fvn, nvf, fvf, nvn`), total, surface slope,
     P(A) per order & mean, and count & rate of content-driven items (`cd_items`, items answered correctly
     in BOTH orders on `near_vs_far` AND across all test items), beside zero-shot (`k=0`) with paired
     item-bootstrap 95% CIs.
  4. StoryAnalogy (`360` items): hold out `8` deterministic balanced examples (`4` A, `4` B, fixed seed,
     NEVER scored); score the remaining `352` items at k = 0, 4, 8 in both orders (`acc`, `P(A)`, `cd_items`).
  5. Pre-stated guess (C.4): few-shot raises base `gemma-4-31B`'s `fvf` and content-driven count toward
     its chat twin's zero-shot values (`fvf = 0.707`, `cd = 239/294 = 0.8129`).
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

PARTITIONS = ("far_vs_near", "near_vs_far", "far_vs_far", "near_vs_near")
BASE_MODELS_5 = ("gemma4_31b_base", "gemma4_e4b_base", "qwen35_9b_base", "llama31_8b_base", "qwen3_06b_base")
KS = (0, 4, 8)
# Non-alternating balanced label orders per Referee Note A1.b (2026-12-01 07:05 PT)
K4_LABEL_ORDER = ("A", "B", "B", "A")
K8_LABEL_ORDER = ("A", "B", "B", "A", "B", "A", "A", "B")
G31B_K4_EXTRA_SEEDS = (159003, 159004)
# Approximate full-set reference per Referee Note A1.a (Item 151 sha=72c75f0f did NOT save per-item both-order vectors)
CHAT_TWIN_ZERO_SHOT_APPROX_REF = {
    "per_item_both_orders_saved_in_item151": False,
    "approximate_note": (
        "Item 151 (72c75f0f) saved aggregate means on full 1,095 ARN & 360 StoryAnalogy items, not per-item "
        "both-order vectors; Item 134 239/294 cd_nvf rate is 4-bit MLX on full 294 near_vs_far. "
        "All values below are APPROXIMATE full-set references; comparisons use rates, not raw counts."
    ),
    "item151_bf16_chat_raw_full1095_approx": {
        "fvn": 0.64173, "nvf": 0.74320, "fvf": 0.70748, "nvn": 0.71937,
        "total": 0.70457, "surface_slope": 0.10146, "storyanalogy_full360": 0.94167,
    },
    "item151_bf16_chat_tmpl_full1095_approx": {
        "fvn": 0.64961, "nvf": 0.74490, "fvf": 0.69728, "nvn": 0.72332,
        "total": 0.70502, "surface_slope": 0.09529, "storyanalogy_full360": 0.96111,
    },
    "item134_4bit_mlx_chat_cd_nvf_rate_approx": round(239.0 / 294.0, 5),
}


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _det_seed(tag: str) -> int:
    return int(hashlib.sha256(tag.encode()).hexdigest()[:8], 16) % (2**31 - 1)


def _format_example(anchor: str, cand_a: str, cand_b: str, ans_letter: str) -> str:
    return SBC.R2_PROMPT_TEMPLATE.format(anchor=anchor, cand_a=cand_a, cand_b=cand_b) + f" {ans_letter}\n\n"


def _select_arn_fewshot_examples(rows: list[dict], fit_idx: np.ndarray, test_idx: np.ndarray, seed: int = 159001) -> tuple[list[dict], dict]:
    """Select 8 fixed balanced solved ARN examples using NON-ALTERNATING balanced label order
    (k=4: A, B, B, A; k=8: A, B, B, A, B, A, A, B per Referee Note A1.b), 1 per partition in k=4
    and 2 per partition in k=8, strictly from `fit_idx`, asserting ZERO proverb or story overlap with `test_idx`."""
    test_provs = {rows[int(i)]["proverb"].strip().lower() for i in test_idx}
    test_stories = set()
    for i in test_idx:
        r = rows[int(i)]
        for k in ("query", "analogy", "distractor"):
            test_stories.add(r[k].strip())

    rng = np.random.default_rng(seed)
    by_part = {p: [] for p in PARTITIONS}
    for i in fit_idx.tolist():
        by_part[rows[int(i)]["category"]].append(int(i))
    for p in PARTITIONS:
        by_part[p] = sorted(by_part[p])
        rng.shuffle(by_part[p])

    used_provs = set()
    chosen = []
    for round_j, letters in enumerate((K4_LABEL_ORDER, K8_LABEL_ORDER[4:])):
        for part, ans_l in zip(PARTITIONS, letters):
            picked = None
            for idx in by_part[part]:
                r = rows[idx]
                pv = r["proverb"].strip().lower()
                if pv in used_provs or pv in test_provs:
                    continue
                if any(r[k].strip() in test_stories for k in ("query", "analogy", "distractor")):
                    continue
                picked = idx
                used_provs.add(pv)
                break
            assert picked is not None, f"Could not find disjoint example for {part} round {round_j}"
            r = rows[picked]
            ca, cb = (r["analogy"], r["distractor"]) if ans_l == "A" else (r["distractor"], r["analogy"])
            chosen.append({"row_idx": int(picked), "category": part, "ans": ans_l, "query": r["query"], "cand_a": ca, "cand_b": cb})

    assert len(chosen) == 8
    assert tuple(e["ans"] for e in chosen[:4]) == K4_LABEL_ORDER
    assert tuple(e["ans"] for e in chosen) == K8_LABEL_ORDER
    meta = {
        "seed": int(seed),
        "k4_row_indices": [e["row_idx"] for e in chosen[:4]],
        "k4_answers": [e["ans"] for e in chosen[:4]],
        "k8_row_indices": [e["row_idx"] for e in chosen],
        "k8_answers": [e["ans"] for e in chosen],
        "non_alternating_balanced_order_verified": True,
        "zero_proverb_or_story_overlap_with_test_asserted": True,
    }
    return chosen, meta


def _load_storyanalogy_items(sa_json: Path) -> list[dict]:
    data = json.loads(sa_json.read_text(encoding="utf-8"))
    out = []
    for idx, item in enumerate(data):
        choices = item["choices"]
        types = item["types"]
        ans = int(item["answer"])
        assert types[ans] == "target"
        noun_i = [j for j, t in enumerate(types) if t == "noun"][0]
        out.append({
            "idx": idx,
            "query": str(item["source"]).strip(),
            "analogy": str(choices[ans]).strip(),
            "distractor": str(choices[noun_i]).strip(),
        })
    assert len(out) == 360
    return out


def _select_sa_fewshot_and_eval(sa_items: list[dict], seed: int = 159002, fixed_ev_idxs: list[int] | None = None) -> tuple[list[dict], list[dict], dict]:
    rng = np.random.default_rng(seed)
    if fixed_ev_idxs is None:
        perm = rng.permutation(len(sa_items)).tolist()
        ex_idxs = perm[:8]
        ev_idxs = sorted(perm[8:])
    else:
        ev_set = set(fixed_ev_idxs)
        pool = [i for i in range(len(sa_items)) if i not in ev_set]
        # Draw 4 examples from held-out 8 (or sample a fresh disjoint order if extra seed)
        rng.shuffle(pool)
        ex_idxs = pool[:8]
        ev_idxs = list(fixed_ev_idxs)
    assert set(ex_idxs).isdisjoint(set(ev_idxs)) and len(ev_idxs) == 352
    chosen = []
    for idx, ans_l in zip(ex_idxs, K8_LABEL_ORDER):
        r = sa_items[idx]
        ca, cb = (r["analogy"], r["distractor"]) if ans_l == "A" else (r["distractor"], r["analogy"])
        chosen.append({"sa_idx": int(idx), "ans": ans_l, "query": r["query"], "cand_a": ca, "cand_b": cb})
    assert tuple(e["ans"] for e in chosen[:4]) == K4_LABEL_ORDER
    assert tuple(e["ans"] for e in chosen) == K8_LABEL_ORDER
    ev_items = [sa_items[i] for i in ev_idxs]
    meta = {
        "seed": int(seed),
        "n_total": 360,
        "n_heldout_examples": 8,
        "n_scored_eval": 352,
        "k4_sa_indices": [e["sa_idx"] for e in chosen[:4]],
        "k4_answers": [e["ans"] for e in chosen[:4]],
        "k8_sa_indices": [e["sa_idx"] for e in chosen],
        "k8_answers": [e["ans"] for e in chosen],
        "non_alternating_balanced_order_verified": True,
        "zero_overlap_with_scored_asserted": True,
    }
    return chosen, ev_items, meta


@torch.no_grad()
def _score_pairs_exact_b1(model, pairs: list[tuple[list[int], list[int]]], tok_A: int, tok_B: int, dev, use_bf16: bool) -> dict:
    """B=1 exact forward passes (zero padding bleed!) returning per-order logit diffs, order-avg margin, hits, P(A), and cd flags."""
    model.eval()
    n = len(pairs)
    diff_ab = np.empty(n, dtype=np.float64)  # A=true, B=dist -> logit(A) - logit(B)
    diff_ba = np.empty(n, dtype=np.float64)  # A=dist, B=true -> logit(A) - logit(B)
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
    # Signed margins in each order (positive = chose true analogy)
    m_ord1 = diff_ab
    m_ord2 = -diff_ba
    order_avg_margin = 0.5 * (m_ord1 + m_ord2)
    hit = (order_avg_margin > 0.0).astype(np.float64)
    cd = ((m_ord1 > 0.0) & (m_ord2 > 0.0)).astype(np.float64)  # content-driven: correct in BOTH orders!
    pA_ord1 = float((diff_ab > 0.0).mean())
    pA_ord2 = float((diff_ba > 0.0).mean())
    return {
        "hit": hit,
        "margin": order_avg_margin,
        "cd": cd,
        "pA_ord_ab": round(pA_ord1, 5),
        "pA_ord_ba": round(pA_ord2, 5),
        "pA_mean": round(0.5 * (pA_ord1 + pA_ord2), 5),
    }


def _summarize_arn(sc: dict, cats: np.ndarray, sc0: dict | None, tag: str) -> dict:
    h, cd = sc["hit"], sc["cd"]
    by_p = {p: round(float(h[cats == p].mean()), 5) for p in PARTITIONS}
    tot = float(h.mean())
    slope = float(h[cats == "near_vs_far"].mean() - h[cats == "far_vs_near"].mean())
    nvf_mask = cats == "near_vs_far"
    cd_nvf_n = int(cd[nvf_mask].sum())
    nvf_tot = int(nvf_mask.sum())
    cd_all_n = int(cd.sum())
    out = {
        "by_partition": by_p,
        "total": round(tot, 5),
        "surface_slope": round(slope, 5),
        "pA_ord_ab": sc["pA_ord_ab"],
        "pA_ord_ba": sc["pA_ord_ba"],
        "pA_mean": sc["pA_mean"],
        "cd_nvf_count": cd_nvf_n,
        "cd_nvf_total": nvf_tot,
        "cd_nvf_rate": round(float(cd_nvf_n) / float(max(1, nvf_tot)), 5),
        "cd_all_count": cd_all_n,
        "cd_all_total": int(len(cd)),
        "cd_all_rate": round(float(cd_all_n) / float(max(1, len(cd))), 5),
    }
    if sc0 is not None:
        out["vs_k0_total_boot"] = I156._paired_boot_diff_ci(h, sc0["hit"], _det_seed(f"159|{tag}|tot"))
        out["vs_k0_fvf_boot"] = I156._paired_boot_diff_ci(h[cats == "far_vs_far"], sc0["hit"][cats == "far_vs_far"], _det_seed(f"159|{tag}|fvf"))
        out["vs_k0_fvn_boot"] = I156._paired_boot_diff_ci(h[cats == "far_vs_near"], sc0["hit"][cats == "far_vs_near"], _det_seed(f"159|{tag}|fvn"))
        out["vs_k0_cd_nvf_boot"] = I156._paired_boot_diff_ci(cd[nvf_mask], sc0["cd"][nvf_mask], _det_seed(f"159|{tag}|cdnvf"))
    return out


def _summarize_sa(sc: dict, sc0: dict | None, tag: str) -> dict:
    h, cd = sc["hit"], sc["cd"]
    out = {
        "acc": round(float(h.mean()), 5),
        "pA_ord_ab": sc["pA_ord_ab"],
        "pA_ord_ba": sc["pA_ord_ba"],
        "pA_mean": sc["pA_mean"],
        "cd_count": int(cd.sum()),
        "cd_total": int(len(cd)),
        "cd_rate": round(float(cd.mean()), 5),
    }
    if sc0 is not None:
        out["vs_k0_acc_boot"] = I156._paired_boot_diff_ci(h, sc0["hit"], _det_seed(f"159|{tag}|sa"))
        out["vs_k0_cd_boot"] = I156._paired_boot_diff_ci(cd, sc0["cd"], _det_seed(f"159|{tag}|sacd"))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arn-csv", type=Path, required=True)
    ap.add_argument("--storyanalogy-json", type=Path, required=True)
    ap.add_argument("--out-json", type=Path, required=True)
    ap.add_argument("--models", type=str, default=",".join(BASE_MODELS_5))
    args = ap.parse_args()

    t0 = time.time()
    hf_token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    if not hf_token and Path("/root/.cache/huggingface/token").exists():
        hf_token = Path("/root/.cache/huggingface/token").read_text(encoding="utf-8").strip()

    arn_rows = I150._load_arn_rows(args.arn_csv)
    with args.arn_csv.open("r", encoding="utf-8-sig", newline="") as _f:
        _provs = [r["proverb"].strip() for r in csv.DictReader(_f)]
    assert len(_provs) == len(arn_rows), f"Proverb count mismatch: {len(_provs)} vs {len(arn_rows)}"
    for _row, _pv in zip(arn_rows, _provs):
        _row["proverb"] = _pv
    fit_idx, test_idx, split_meta = I156.build_strict_3story_disjoint_arn_split(arn_rows)
    arn_examples, arn_ex_meta = _select_arn_fewshot_examples(arn_rows, fit_idx, test_idx)
    test_cats = np.array([arn_rows[int(i)]["category"] for i in test_idx])

    sa_items = _load_storyanalogy_items(args.storyanalogy_json)
    sa_examples, sa_eval_items, sa_ex_meta = _select_sa_fewshot_and_eval(sa_items)

    arn_prefixes = {
        0: "",
        4: "".join(_format_example(e["query"], e["cand_a"], e["cand_b"], e["ans"]) for e in arn_examples[:4]),
        8: "".join(_format_example(e["query"], e["cand_a"], e["cand_b"], e["ans"]) for e in arn_examples[:8]),
    }
    sa_prefixes = {
        0: "",
        4: "".join(_format_example(e["query"], e["cand_a"], e["cand_b"], e["ans"]) for e in sa_examples[:4]),
        8: "".join(_format_example(e["query"], e["cand_a"], e["cand_b"], e["ans"]) for e in sa_examples[:8]),
    }

    m_list = [x.strip() for x in args.models.split(",") if x.strip()]
    results = {}
    for mkey in m_list:
        repo_id = PB.MODEL_REGISTRY[mkey]
        use_fp32 = (mkey == "qwen3_06b_base")
        prec_str = "float32" if use_fp32 else "bfloat16"
        print(f"[ITEM159] loading {mkey} ({repo_id}, precision={prec_str})...", flush=True)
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

        # Per Item 155, run qwen3_06b_base in both native and newline-prefixed; all others native only
        conds = (("native", ""), ("newline_prefix", "\n")) if mkey == "qwen3_06b_base" else (("native", ""),)
        m_out = {"hf_id": repo_id, "hf_revision_sha": rev_sha, "precision": prec_str, "conditions": {}}

        for cname, cpref in conds:
            c_arn, c_sa = {}, {}
            arn_sc0, sa_sc0 = None, None
            for k in KS:
                # Build ARN prompts
                arn_pairs = []
                for i in test_idx.tolist():
                    r = arn_rows[int(i)]
                    p_ab = cpref + arn_prefixes[k] + SBC.R2_PROMPT_TEMPLATE.format(anchor=r["query"], cand_a=r["analogy"], cand_b=r["distractor"])
                    p_ba = cpref + arn_prefixes[k] + SBC.R2_PROMPT_TEMPLATE.format(anchor=r["query"], cand_a=r["distractor"], cand_b=r["analogy"])
                    arn_pairs.append((SBC._encode_native(tok, p_ab), SBC._encode_native(tok, p_ba)))
                sc_a = _score_pairs_exact_b1(model, arn_pairs, tok_A, tok_B, dev, use_bf16=(not use_fp32))
                if k == 0:
                    arn_sc0 = sc_a
                sum_a = _summarize_arn(sc_a, test_cats, None if k == 0 else arn_sc0, f"{mkey}|{cname}|arn|k{k}")
                sum_a["median_prompt_toks"] = float(np.median([len(p[0]) for p in arn_pairs]))
                sum_a["max_prompt_toks"] = int(max(max(len(p[0]), len(p[1])) for p in arn_pairs))
                c_arn[f"k{k}"] = sum_a

                # Build StoryAnalogy prompts
                sa_pairs = []
                for r in sa_eval_items:
                    p_ab = cpref + sa_prefixes[k] + SBC.R2_PROMPT_TEMPLATE.format(anchor=r["query"], cand_a=r["analogy"], cand_b=r["distractor"])
                    p_ba = cpref + sa_prefixes[k] + SBC.R2_PROMPT_TEMPLATE.format(anchor=r["query"], cand_a=r["distractor"], cand_b=r["analogy"])
                    sa_pairs.append((SBC._encode_native(tok, p_ab), SBC._encode_native(tok, p_ba)))
                sc_s = _score_pairs_exact_b1(model, sa_pairs, tok_A, tok_B, dev, use_bf16=(not use_fp32))
                if k == 0:
                    sa_sc0 = sc_s
                sum_s = _summarize_sa(sc_s, None if k == 0 else sa_sc0, f"{mkey}|{cname}|sa|k{k}")
                sum_s["median_prompt_toks"] = float(np.median([len(p[0]) for p in sa_pairs]))
                c_sa[f"k{k}"] = sum_s

                bp = sum_a["by_partition"]
                print(
                    f"[ITEM159] {mkey:16s} [{cname:6s}] ({prec_str:8s}) k={k} | "
                    f"ARN tot={sum_a['total']:.4f} (fvn={bp['far_vs_near']:.4f} nvf={bp['near_vs_far']:.4f} fvf={bp['far_vs_far']:.4f} nvn={bp['near_vs_near']:.4f}) "
                    f"slp={sum_a['surface_slope']:+.4f} P(A)={sum_a['pA_mean']:.3f} cd_nvf={sum_a['cd_nvf_count']}/{sum_a['cd_nvf_total']} ({sum_a['cd_nvf_rate']:.3f}) | "
                    f"SA={sum_s['acc']:.4f} (cd={sum_s['cd_count']}/{sum_s['cd_total']})",
                    flush=True,
                )
            m_out["conditions"][cname] = {"arn_strict_test_596": c_arn, "storyanalogy_eval_352": c_sa}

            # Referee Addition A1.c: two extra k=4 example sets (seeds 159003, 159004) on gemma4_31b_base
            if mkey == "gemma4_31b_base" and cname == "native":
                extra_k4 = {"seed_159001": {"arn": c_arn["k4"], "sa": c_sa["k4"], "arn_examples_meta": arn_ex_meta}}
                ev_sa_idxs = [r["idx"] for r in sa_eval_items]
                for ex_sd in G31B_K4_EXTRA_SEEDS:
                    ex_arn, ex_arn_meta = _select_arn_fewshot_examples(arn_rows, fit_idx, test_idx, seed=ex_sd)
                    ex_arn_pref = "".join(_format_example(e["query"], e["cand_a"], e["cand_b"], e["ans"]) for e in ex_arn[:4])
                    arn_p_ex = [
                        (
                            SBC._encode_native(tok, ex_arn_pref + SBC.R2_PROMPT_TEMPLATE.format(anchor=arn_rows[int(i)]["query"], cand_a=arn_rows[int(i)]["analogy"], cand_b=arn_rows[int(i)]["distractor"])),
                            SBC._encode_native(tok, ex_arn_pref + SBC.R2_PROMPT_TEMPLATE.format(anchor=arn_rows[int(i)]["query"], cand_a=arn_rows[int(i)]["distractor"], cand_b=arn_rows[int(i)]["analogy"])),
                        )
                        for i in test_idx.tolist()
                    ]
                    sc_a_ex = _score_pairs_exact_b1(model, arn_p_ex, tok_A, tok_B, dev, use_bf16=True)
                    sum_a_ex = _summarize_arn(sc_a_ex, test_cats, arn_sc0, f"{mkey}|extra|arn|s{ex_sd}")

                    ex_sa, _, ex_sa_meta = _select_sa_fewshot_and_eval(sa_items, seed=ex_sd, fixed_ev_idxs=ev_sa_idxs)
                    ex_sa_pref = "".join(_format_example(e["query"], e["cand_a"], e["cand_b"], e["ans"]) for e in ex_sa[:4])
                    sa_p_ex = [
                        (
                            SBC._encode_native(tok, ex_sa_pref + SBC.R2_PROMPT_TEMPLATE.format(anchor=r["query"], cand_a=r["analogy"], cand_b=r["distractor"])),
                            SBC._encode_native(tok, ex_sa_pref + SBC.R2_PROMPT_TEMPLATE.format(anchor=r["query"], cand_a=r["distractor"], cand_b=r["analogy"])),
                        )
                        for r in sa_eval_items
                    ]
                    sc_s_ex = _score_pairs_exact_b1(model, sa_p_ex, tok_A, tok_B, dev, use_bf16=True)
                    sum_s_ex = _summarize_sa(sc_s_ex, sa_sc0, f"{mkey}|extra|sa|s{ex_sd}")
                    extra_k4[f"seed_{ex_sd}"] = {"arn": sum_a_ex, "sa": sum_s_ex, "arn_examples_meta": ex_arn_meta, "sa_examples_meta": ex_sa_meta}
                    bp_e = sum_a_ex["by_partition"]
                    print(
                        f"[ITEM159] {mkey:16s} [A1c_s{ex_sd}] (bfloat16) k=4 | "
                        f"ARN tot={sum_a_ex['total']:.4f} (fvn={bp_e['far_vs_near']:.4f} fvf={bp_e['far_vs_far']:.4f}) "
                        f"slp={sum_a_ex['surface_slope']:+.4f} P(A)={sum_a_ex['pA_mean']:.3f} cd_nvf_rate={sum_a_ex['cd_nvf_rate']:.3f} | SA={sum_s_ex['acc']:.4f}",
                        flush=True,
                    )
                # Spread summary across the 3 seeds (159001, 159003, 159004)
                skeys = ["seed_159001", "seed_159003", "seed_159004"]
                def _spread(vals):
                    arr = np.array(vals, dtype=np.float64)
                    return {"values": [round(float(x), 5) for x in vals], "mean": round(float(arr.mean()), 5), "sd": round(float(arr.std(ddof=1)), 5), "min": round(float(arr.min()), 5), "max": round(float(arr.max()), 5), "range": round(float(arr.max() - arr.min()), 5)}
                m_out["referee_A1c_g31b_k4_3seed_spread"] = {
                    "seeds": [159001, 159003, 159004],
                    "arn_total": _spread([extra_k4[k]["arn"]["total"] for k in skeys]),
                    "arn_far_vs_far": _spread([extra_k4[k]["arn"]["by_partition"]["far_vs_far"] for k in skeys]),
                    "arn_far_vs_near": _spread([extra_k4[k]["arn"]["by_partition"]["far_vs_near"] for k in skeys]),
                    "arn_surface_slope": _spread([extra_k4[k]["arn"]["surface_slope"] for k in skeys]),
                    "arn_cd_nvf_rate": _spread([extra_k4[k]["arn"]["cd_nvf_rate"] for k in skeys]),
                    "storyanalogy_acc": _spread([extra_k4[k]["sa"]["acc"] for k in skeys]),
                    "by_seed": extra_k4,
                }
        results[mkey] = m_out
        del model, tok
        gc.collect()
        torch.cuda.empty_cache()

    # Check pre-stated guess C.4 on gemma4_31b_base (comparing rates against APPROXIMATE full-set ref per A1.a)
    guess_c4 = None
    if "gemma4_31b_base" in results:
        g = results["gemma4_31b_base"]["conditions"]["native"]["arn_strict_test_596"]
        gs = results["gemma4_31b_base"]["conditions"]["native"]["storyanalogy_eval_352"]
        guess_c4 = {
            "chat_twin_zero_shot_approx_ref_A1a": CHAT_TWIN_ZERO_SHOT_APPROX_REF,
            "k0_fvf": g["k0"]["by_partition"]["far_vs_far"],
            "k4_fvf": g["k4"]["by_partition"]["far_vs_far"],
            "k8_fvf": g["k8"]["by_partition"]["far_vs_far"],
            "k4_fvf_vs_k0": g["k4"]["vs_k0_fvf_boot"],
            "k8_fvf_vs_k0": g["k8"]["vs_k0_fvf_boot"],
            "k0_cd_nvf_rate": g["k0"]["cd_nvf_rate"],
            "k4_cd_nvf_rate": g["k4"]["cd_nvf_rate"],
            "k8_cd_nvf_rate": g["k8"]["cd_nvf_rate"],
            "k4_cd_nvf_vs_k0": g["k4"]["vs_k0_cd_nvf_boot"],
            "k8_cd_nvf_vs_k0": g["k8"]["vs_k0_cd_nvf_boot"],
            "k0_sa_acc_352": gs["k0"]["acc"],
            "k4_sa_acc_352": gs["k4"]["acc"],
            "k8_sa_acc_352": gs["k8"]["acc"],
            "fvf_raised_sig_k4_or_k8": bool(g["k4"]["vs_k0_fvf_boot"]["sig_gt_0"] or g["k8"]["vs_k0_fvf_boot"]["sig_gt_0"]),
            "cd_nvf_raised_sig_k4_or_k8": bool(g["k4"]["vs_k0_cd_nvf_boot"]["sig_gt_0"] or g["k8"]["vs_k0_cd_nvf_boot"]["sig_gt_0"]),
        }

    rep = {
        "status": "COMPLETE",
        "exploratory_only": True,
        "item": "Item 159 (Section C) — Few-Shot Check (k=0, 4, 8) on Five Base Models (ARN Strict 3-Story Test 596 & StoryAnalogy 352)",
        "zero_arn_text_stored": True,
        "script_sha256": _sha256_file(Path(__file__)),
        "arn_strict_3story_split": split_meta,
        "arn_fewshot_examples_meta": arn_ex_meta,
        "storyanalogy_fewshot_meta": sa_ex_meta,
        "models_order": m_list,
        "models": results,
        "section_C4_gemma31b_guess_check": guess_c4,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
    print(f"[ITEM159] ALL_DONE saved -> {args.out_json.name} elapsed_s={rep['elapsed_sec']}", flush=True)


if __name__ == "__main__":
    main()
