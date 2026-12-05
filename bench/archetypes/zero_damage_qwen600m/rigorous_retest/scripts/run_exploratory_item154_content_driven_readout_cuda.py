#!/usr/bin/env python3
"""
Exploratory Referee Addition C.1 (2026-12-01 11:35 PT) — Content-Driven Share Per Arm in Item 154
(NO TRAINING; Re-Scoring Saved LoRA Adapters in Both Answer Orders on All 1,095 ARN Items).

STATUS: EXPLORATORY_UNREGISTERED (NO TRAINING; forward passes only on saved Item 154 adapters;
zero ARN text stored in JSON/stdout).

Exact Specification (Referee 2026-12-01 11:35 PT C.1):
  - Base student: `Qwen/Qwen3-0.6B-Base` (`fp32`, exact Item 154 prompt format via
    `SA._load_arn_raw_and_optional_chat(..., include_chat=False)`).
  - Arms (all 5 seeds `101..105` each; verified toggle guard on every adapter):
      * `untouched` (base `Qwen/Qwen3-0.6B-Base`)
      * `S1_base_x1_T1b` (`T1b x1`)
      * `S1_base_x4_T1b` (`T1b x4`)
      * `S1_base_x4_T1bs` (`T1bs x4`)
      * `S1_base_x4_C0b` (`C0b x4`)
      * `S1_base_x8_plain_ce` (`plain_ce x8`)
  - Evaluates BOTH answer orders (`AB`: Option A = analogy, Option B = distractor;
    `BA`: Option A = distractor, Option B = analogy) on all `1,095` ARN items.
  - Reports per arm (mean ± SD across 5 seeds + paired 10k item-bootstrap 95% CIs vs untouched
    where applicable, plus 5-decimal parity check against committed Item 154 order-avg hits):
      1. Content-driven share: fraction of items where the model picks the SAME story in both
         orders (`(diff_ab > 0) == (diff_ba < 0)`), overall and per partition;
      2. `P(A)`: fraction of prompts choosing Option A (overall, order `AB`, order `BA`);
      3. All 4 partitions (`far_vs_near`, `near_vs_far`, `far_vs_far`, `near_vs_near`, and `total`)
         AMONG CONTENT-ANSWERED ITEMS ONLY (both per-seed mean/SD and pooled over all 5 seeds);
      4. Also records the same breakdown on the `596` strict test subset for direct cross-reference
         with Item 159 / C.2.
"""
import argparse
import gc
import hashlib
import json
from pathlib import Path
import sys
import time
import zlib

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import run_exploratory_item102_teacher_dose_grid_cuda as I102
import run_exploratory_item142_stage0_arn_all4_cuda as S0
import run_exploratory_item142_stageA_s1_cuda as SA
import run_exploratory_item150_anchor_swap_comparison_stage_cuda as I150
import run_exploratory_item156_working_out_relay_cuda as I156

MODEL_ID = "Qwen/Qwen3-0.6B-Base"
PARTITIONS = ("far_vs_near", "near_vs_far", "far_vs_far", "near_vs_near")
SEEDS = (101, 102, 103, 104, 105)
ARM_SPECS = [
    ("T1b_x1", "S1_base_x1_T1b"),
    ("T1b_x4", "S1_base_x4_T1b"),
    ("T1bs_x4", "S1_base_x4_T1bs"),
    ("C0b_x4", "S1_base_x4_C0b"),
    ("plain_ce_x8", "S1_base_x8_plain_ce"),
]


def _det_seed(tag: str) -> int:
    return int(zlib.crc32(tag.encode("utf-8")) & 0x7FFFFFFF)


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


@torch.no_grad()
def _eval_arn_both_orders_fp32(model, pairs: list[tuple[list[int], list[int]]], tok_A: int, tok_B: int, pad_id: int, dev, bs: int = 8) -> dict:
    """Exact fp32 batched evaluation matching `I102.eval_ab_prompts_fp32`, returning BOTH orders separately."""
    model.eval()
    flat = []
    for p_ab, p_ba in pairs:
        flat.append(p_ab)
        flat.append(p_ba)
    diffs = np.empty(len(flat), dtype=np.float64)
    for i in range(0, len(flat), bs):
        ch = flat[i : i + bs]
        ml = max(len(s) for s in ch)
        inp = torch.full((len(ch), ml), pad_id, dtype=torch.long, device=dev)
        att = torch.zeros((len(ch), ml), dtype=torch.long, device=dev)
        lens = []
        for bi, s in enumerate(ch):
            inp[bi, : len(s)] = torch.tensor(s, dtype=torch.long, device=dev)
            att[bi, : len(s)] = 1
            lens.append(len(s) - 1)
        lg = model(input_ids=inp, attention_mask=att, use_cache=False).logits
        for bi, lp in enumerate(lens):
            diffs[i + bi] = float(lg[bi, lp, tok_A].item() - lg[bi, lp, tok_B].item())
        del inp, att, lg
    diff_ab = diffs[0::2]  # Option A = true analogy, Option B = distractor
    diff_ba = diffs[1::2]  # Option A = distractor, Option B = true analogy
    # Chose Option A in each order:
    chose_A_ab = (diff_ab > 0.0)
    chose_A_ba = (diff_ba > 0.0)
    # Signed hits in each order (chose true analogy):
    hit_ab = (diff_ab > 0.0).astype(np.float64)
    hit_ba = (diff_ba < 0.0).astype(np.float64)
    ord_avg_hit = 0.5 * (hit_ab + hit_ba)
    # Content-driven: chose the SAME story in both orders (either A in AB & B in BA -> true, OR B in AB & A in BA -> dist)
    is_cd = (chose_A_ab != chose_A_ba)
    # Among content-driven items, correct iff chose true analogy in both orders (ord_avg_hit == 1.0)
    cd_correct = is_cd & (ord_avg_hit > 0.5)
    return {
        "diff_ab": diff_ab,
        "diff_ba": diff_ba,
        "chose_A_ab": chose_A_ab,
        "chose_A_ba": chose_A_ba,
        "ord_avg_hit": ord_avg_hit,
        "is_cd": is_cd,
        "cd_correct": cd_correct,
    }


def _summarize_subset(seed_evals: list[dict], cats: np.ndarray, subset_mask: np.ndarray, base_eval: dict | None, tag: str) -> dict:
    """Summarize content-driven share, P(A), all-item accuracy, and content-only accuracy per partition."""
    n_seeds = len(seed_evals)
    sub_cats = cats[subset_mask]
    n_sub = int(subset_mask.sum())

    # Per-seed scalars
    cd_share_s = [float(ev["is_cd"][subset_mask].mean()) for ev in seed_evals]
    pA_all_s = [float(0.5 * (ev["chose_A_ab"][subset_mask].mean() + ev["chose_A_ba"][subset_mask].mean())) for ev in seed_evals]
    pA_ab_s = [float(ev["chose_A_ab"][subset_mask].mean()) for ev in seed_evals]
    pA_ba_s = [float(ev["chose_A_ba"][subset_mask].mean()) for ev in seed_evals]
    tot_all_s = [float(ev["ord_avg_hit"][subset_mask].mean()) for ev in seed_evals]

    # Seed-averaged per-item vectors for paired item bootstrap vs untouched
    cd_item_mean = np.mean([ev["is_cd"][subset_mask].astype(np.float64) for ev in seed_evals], axis=0)
    hit_item_mean = np.mean([ev["ord_avg_hit"][subset_mask] for ev in seed_evals], axis=0)

    out = {
        "n_items": n_sub,
        "n_seeds": n_seeds,
        "content_driven_share": {
            "mean": round(float(np.mean(cd_share_s)), 5),
            "sd": round(float(np.std(cd_share_s, ddof=1)), 5) if n_seeds > 1 else 0.0,
            "per_seed": [round(x, 5) for x in cd_share_s],
            "mean_count": round(float(np.mean([ev["is_cd"][subset_mask].sum() for ev in seed_evals])), 2),
        },
        "pA": {
            "overall_mean": round(float(np.mean(pA_all_s)), 5),
            "overall_sd": round(float(np.std(pA_all_s, ddof=1)), 5) if n_seeds > 1 else 0.0,
            "ord_ab_mean": round(float(np.mean(pA_ab_s)), 5),
            "ord_ba_mean": round(float(np.mean(pA_ba_s)), 5),
        },
        "all_items_order_avg_acc": {
            "total": round(float(np.mean(tot_all_s)), 5),
            "by_partition": {},
        },
        "content_answered_only": {
            "by_partition": {},
        },
    }
    if base_eval is not None:
        b_cd = base_eval["is_cd"][subset_mask].astype(np.float64)
        out["content_driven_share"]["vs_untouched"] = S0._paired_boot_diff_ci(cd_item_mean, b_cd, _det_seed(f"c1|{tag}|cd"))

    # Pooled content-answered total across seeds (sum(cd_correct) / sum(is_cd)) + per-seed mean
    cd_tot_seed = []
    cd_tot_num, cd_tot_den = 0, 0
    for ev in seed_evals:
        m_cd = ev["is_cd"][subset_mask]
        c_cd = ev["cd_correct"][subset_mask]
        d = int(m_cd.sum())
        n_c = int(c_cd.sum())
        cd_tot_num += n_c
        cd_tot_den += d
        cd_tot_seed.append(float(n_c / d) if d > 0 else float("nan"))
    valid_tot = [x for x in cd_tot_seed if not np.isnan(x)]
    out["content_answered_only"]["total"] = {
        "acc_seed_mean": round(float(np.mean(valid_tot)), 5) if valid_tot else None,
        "acc_seed_sd": round(float(np.std(valid_tot, ddof=1)), 5) if len(valid_tot) > 1 else 0.0,
        "acc_pooled": round(float(cd_tot_num / cd_tot_den), 5) if cd_tot_den > 0 else None,
        "pooled_correct_over_cd": f"{cd_tot_num}/{cd_tot_den}",
        "mean_cd_count_per_seed": round(float(cd_tot_den / n_seeds), 2),
    }

    for p in PARTITIONS:
        pm = (sub_cats == p)
        n_p = int(pm.sum())
        # All-items order-averaged
        all_p_s = [float(ev["ord_avg_hit"][subset_mask][pm].mean()) for ev in seed_evals]
        out["all_items_order_avg_acc"]["by_partition"][p] = {
            "n": n_p,
            "acc": round(float(np.mean(all_p_s)), 5),
        }
        # Content-answered share and accuracy among content-answered items only
        cd_p_share_s = [float(ev["is_cd"][subset_mask][pm].mean()) for ev in seed_evals]
        cd_p_acc_s = []
        p_num, p_den = 0, 0
        for ev in seed_evals:
            m_cd = ev["is_cd"][subset_mask][pm]
            c_cd = ev["cd_correct"][subset_mask][pm]
            d = int(m_cd.sum())
            n_c = int(c_cd.sum())
            p_num += n_c
            p_den += d
            cd_p_acc_s.append(float(n_c / d) if d > 0 else float("nan"))
        valid_p = [x for x in cd_p_acc_s if not np.isnan(x)]
        # Item-level bootstrap on pooled content-answered items (cluster by item across seeds)
        # For each item i in partition p, compute its total cd_correct and total is_cd across seeds
        item_c = np.sum([ev["cd_correct"][subset_mask][pm].astype(np.float64) for ev in seed_evals], axis=0)
        item_d = np.sum([ev["is_cd"][subset_mask][pm].astype(np.float64) for ev in seed_evals], axis=0)
        rng = np.random.default_rng(_det_seed(f"c1|{tag}|{p}|cdacc"))
        idx_b = rng.integers(0, n_p, size=(10000, n_p))
        den_b = item_d[idx_b].sum(axis=1)
        num_b = item_c[idx_b].sum(axis=1)
        ok_b = den_b > 0
        if ok_b.any():
            rat_b = num_b[ok_b] / den_b[ok_b]
            ci_p = [round(float(np.quantile(rat_b, 0.025)), 5), round(float(np.quantile(rat_b, 0.975)), 5)]
        else:
            ci_p = [None, None]
        out["content_answered_only"]["by_partition"][p] = {
            "n_total": n_p,
            "cd_share_mean": round(float(np.mean(cd_p_share_s)), 5),
            "mean_cd_count_per_seed": round(float(p_den / n_seeds), 2),
            "acc_seed_mean": round(float(np.mean(valid_p)), 5) if valid_p else None,
            "acc_seed_sd": round(float(np.std(valid_p, ddof=1)), 5) if len(valid_p) > 1 else 0.0,
            "acc_pooled": round(float(p_num / p_den), 5) if p_den > 0 else None,
            "acc_pooled_item_boot_ci95": ci_p,
            "pooled_correct_over_cd": f"{p_num}/{p_den}",
        }

    all_bp = out["all_items_order_avg_acc"]["by_partition"]
    out["all_items_order_avg_acc"]["surface_slope"] = round(
        float(all_bp["near_vs_far"]["acc"] - all_bp["far_vs_near"]["acc"]), 5
    )
    cd_bp = out["content_answered_only"]["by_partition"]
    if cd_bp["near_vs_far"]["acc_pooled"] is not None and cd_bp["far_vs_near"]["acc_pooled"] is not None:
        out["content_answered_only"]["surface_slope_pooled"] = round(
            float(cd_bp["near_vs_far"]["acc_pooled"] - cd_bp["far_vs_near"]["acc_pooled"]), 5
        )
    else:
        out["content_answered_only"]["surface_slope_pooled"] = None
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp263-dir", type=Path, required=True)
    ap.add_argument("--adapters-dir", type=Path, required=True)
    ap.add_argument("--item154-report-json", type=Path, default=None)
    ap.add_argument("--out-json", type=Path, required=True)
    ap.add_argument("--batch-size", type=int, default=8)
    args = ap.parse_args()

    t0 = time.time()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    s1 = I102.s1
    arn_csv = args.exp263_dir / "cache/arn_dataset.csv"
    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    tok_A = tok.encode(" A", add_special_tokens=False)[-1]
    tok_B = tok.encode(" B", add_special_tokens=False)[-1]

    arn_cats, arn_raw_pairs, _ = SA._load_arn_raw_and_optional_chat(arn_csv, tok, include_chat=False)
    assert len(arn_raw_pairs) == 1095
    import csv
    rows_150 = I150._load_arn_rows(arn_csv)
    with arn_csv.open("r", encoding="utf-8-sig", newline="") as f:
        for row, r_csv in zip(rows_150, csv.DictReader(f)):
            row["proverb"] = r_csv["proverb"].strip()
    _, test_idx_596, split_meta = I156.build_strict_3story_disjoint_arn_split(rows_150)
    mask_all = np.ones(1095, dtype=bool)
    mask_596 = np.zeros(1095, dtype=bool)
    mask_596[test_idx_596] = True

    # Guard sequences for toggle guard
    dt = np.load(args.exp263_dir / "cache/test_s_frozen_donors_22_30_50.npz", allow_pickle=True)
    wm_f, wm_o = dt["wm_ev_ids_flat"], dt["wm_ev_ids_off"]
    wm_guard = [wm_f[int(wm_o[i]) : int(wm_o[i + 1])].astype(np.int64)[:512].tolist() for i in range(min(4, len(wm_o) - 1))]

    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.float32).to(dev)
    model.eval()
    guard_tuple = s1.capture_unwrapped_guard_logits(model, wm_guard, pad_id, dev)

    # Check adapter availability first
    missing_adapters = []
    for arm_lbl, pref in ARM_SPECS:
        for sd in SEEDS:
            pt = args.adapters_dir / f"{pref}_s{sd}.pt"
            if not pt.exists():
                missing_adapters.append(pt.name)

    base_ev = _eval_arn_both_orders_fp32(model, arn_raw_pairs, tok_A, tok_B, pad_id, dev, args.batch_size)
    arms_out = {
        "untouched": {
            "adapter_prefix": None,
            "toggle_guards_all_passed": True,
            "arn_all_1095": _summarize_subset([base_ev], arn_cats, mask_all, None, "untouched|1095"),
            "arn_strict_test_596": _summarize_subset([base_ev], arn_cats, mask_596, None, "untouched|596"),
        }
    }
    b1095 = arms_out["untouched"]["arn_all_1095"]
    print(
        f"[C1] untouched     | cd={b1095['content_driven_share']['mean']:.4f} P(A)={b1095['pA']['overall_mean']:.4f} "
        f"| all_tot={b1095['all_items_order_avg_acc']['total']:.5f} "
        f"| cd_only: fvn={b1095['content_answered_only']['by_partition']['far_vs_near']['acc_pooled']} "
        f"nvf={b1095['content_answered_only']['by_partition']['near_vs_far']['acc_pooled']} "
        f"fvf={b1095['content_answered_only']['by_partition']['far_vs_far']['acc_pooled']} "
        f"nvn={b1095['content_answered_only']['by_partition']['near_vs_near']['acc_pooled']}",
        flush=True,
    )

    for arm_lbl, pref in ARM_SPECS:
        seed_evs = []
        tgs_ok = True
        seeds_found = []
        for sd in SEEDS:
            pt = args.adapters_dir / f"{pref}_s{sd}.pt"
            if not pt.exists():
                continue
            st = torch.load(pt, map_location="cpu", weights_only=False)
            if isinstance(st, dict) and "adapter_state" in st:
                st = st["adapter_state"]
            wrappers = s1.attach_lora_wrappers(model, rank=16)
            try:
                b_scales = s1.load_adapter_into_wrappers(wrappers, st, dev)
                tg = s1.verify_lora_toggle_guard(model, wrappers, b_scales, guard_tuple, dev, label=f"c1:{pref}_s{sd}")
                tgs_ok = tgs_ok and bool(tg["verified"])
                seed_evs.append(_eval_arn_both_orders_fp32(model, arn_raw_pairs, tok_A, tok_B, pad_id, dev, args.batch_size))
                seeds_found.append(sd)
            finally:
                s1.detach_lora_wrappers(wrappers)
                del wrappers, st
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

        a_rec = {
            "adapter_prefix": pref,
            "seeds_scored": seeds_found,
            "toggle_guards_all_passed": tgs_ok,
            "arn_all_1095": _summarize_subset(seed_evs, arn_cats, mask_all, base_ev, f"{arm_lbl}|1095"),
            "arn_strict_test_596": _summarize_subset(seed_evs, arn_cats, mask_596, base_ev, f"{arm_lbl}|596"),
        }
        arms_out[arm_lbl] = a_rec
        r1095 = a_rec["arn_all_1095"]
        cd_bp = r1095["content_answered_only"]["by_partition"]
        print(
            f"[C1] {arm_lbl:13s} | cd={r1095['content_driven_share']['mean']:.4f} (±{r1095['content_driven_share']['sd']:.4f}) "
            f"P(A)={r1095['pA']['overall_mean']:.4f} | all_tot={r1095['all_items_order_avg_acc']['total']:.5f} "
            f"| cd_only: fvn={cd_bp['far_vs_near']['acc_pooled']} nvf={cd_bp['near_vs_far']['acc_pooled']} "
            f"fvf={cd_bp['far_vs_far']['acc_pooled']} nvn={cd_bp['near_vs_near']['acc_pooled']}",
            flush=True,
        )

    # Parity check vs committed Item 154 report if provided
    parity_diffs = {}
    if args.item154_report_json is not None and args.item154_report_json.exists():
        ref154 = json.loads(args.item154_report_json.read_text(encoding="utf-8"))
        parity_diffs["untouched_tot_diff"] = round(
            arms_out["untouched"]["arn_all_1095"]["all_items_order_avg_acc"]["total"] - ref154["base_reference"]["arn_raw"]["total"], 6
        )
        for arm_lbl, pref in ARM_SPECS:
            ref_key = pref.replace("S1_base_", "")
            # Check in ref154["arms"] or ref154["by_dose"]
            ref_tot = None
            if ref_key in ref154.get("arms", {}):
                ref_tot = ref154["arms"][ref_key]["arn_raw"]["total"]["acc"]
            elif pref in ref154.get("arms", {}):
                ref_tot = ref154["arms"][pref]["arn_raw"]["total"]["acc"]
            if ref_tot is not None:
                parity_diffs[f"{arm_lbl}_tot_diff"] = round(
                    arms_out[arm_lbl]["arn_all_1095"]["all_items_order_avg_acc"]["total"] - ref_tot, 6
                )

    rep = {
        "status": "COMPLETE",
        "exploratory_only": True,
        "item": "Referee Addition C.1 (2026-12-01 11:35 PT) — Item 154 Content-Driven Share Per Arm (Saved Adapters, No Training)",
        "model_hf_id": MODEL_ID,
        "precision": "float32",
        "zero_arn_text_stored": True,
        "script_sha256": _sha256_file(Path(__file__)),
        "missing_adapters": missing_adapters,
        "split_596_sha256": split_meta["split_sha256"],
        "parity_vs_item154_report": parity_diffs,
        "arms": arms_out,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
    print(f"[C1] ALL_DONE missing={len(missing_adapters)} parity={parity_diffs} elapsed_s={rep['elapsed_sec']}", flush=True)


if __name__ == "__main__":
    main()
