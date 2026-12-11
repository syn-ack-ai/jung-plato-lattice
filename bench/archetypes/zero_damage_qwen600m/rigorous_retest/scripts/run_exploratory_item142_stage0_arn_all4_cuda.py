#!/usr/bin/env python3
"""
Exploratory Item 142 Stage 0 + Referee Note Point 3 — Full 4-Partition ARN Re-Scoring & Paired Item-Bootstrap CIs
on Saved Item 102 Adapters (dreamer RTX 4090, FP32, ZERO Retraining).

STATUS: EXPLORATORY_UNREGISTERED (Author Direction 2026-11-30 19:09 PT Stage 0 + Referee Note on 42db3b3 Point 3;
pre-committed BEFORE running; forward passes ONLY on saved LoRA checkpoints; zero training; zero ARN text stored
in repo/JSON/logs; stdout emits allow-listed `[ITEM142_S0 ...]` lines only).

What it computes (exact FP32 forced-choice logit read, `enable_thinking=False` on `arn_chat`, 0.000 empty/truncated):
  - Pass 1 (`120c` frozen, 135 saved adapters: C0, C0s, T1, T1s, T2, T2s, T8, T8s, plain_ce at x1/x4/x16, seeds 101-105):
      * ALL FOUR ARN partitions (1,095 items): `far_vs_near` (hard), `near_vs_far` (easy),
        `far_vs_far` (previously unscored), `near_vs_near` (previously unscored), `total` (1,095), and
        `surface_slope = near_vs_far - far_vs_near`, in BOTH `raw` and `chat` formats.
      * Paired 10k item-bootstrap 95% CIs vs. untouched base AND 5-seed t 95% CIs for every partition, total, & slope.
      * Item 142 Reading Rule on `total` (1,095): `T1 - T1s` and `T1 - base` (paired item-boot CI + 5-seed t CI + MDE).
      * Saves BOTH per-item hit AND margin vectors for ARN (raw & chat, 1,095) AND StoryAnalogy (360) strictly locally
        outside git on `dreamer` (`--hits-cache-npz`) so later intervals need no further pass (Referee Note Point 2).
  - Pass 2 (`120d` trainable, 135 saved adapters, same 9 arms x 3 doses x 5 seeds):
      * Same full 4-partition + total + slope + StoryAnalogy + paired 10k item-bootstrap 95% CIs & saved hit/margin vectors.
"""
import argparse
import gc
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import run_exploratory_item102_teacher_dose_grid_cuda as I102

MODEL_ID = "Qwen/Qwen3-0.6B"
SEEDS = (101, 102, 103, 104, 105)
DOSES = ("x1", "x4", "x16")
ARMS = ("C0", "C0s", "T1", "T1s", "T2", "T2s", "T8", "T8s", "plain_ce")
PARTITIONS = ("far_vs_near", "near_vs_far", "far_vs_far", "near_vs_near")


def _paired_boot_diff_ci(a_vec: np.ndarray, b_vec: np.ndarray, seed: int, n_boot: int = 10000) -> dict:
    d = np.asarray(a_vec, dtype=np.float64) - np.asarray(b_vec, dtype=np.float64)
    n = len(d)
    obs = float(d.mean())
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    boots = d[idx].mean(axis=1)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    se = float(np.std(boots, ddof=1))
    return {
        "n_items": int(n),
        "obs": round(obs, 5),
        "se_boot": round(se, 5),
        "mde_80pct_alpha05": round(2.8 * se, 5),
        "ci95": [round(float(lo), 5), round(float(hi), 5)],
        "sig_gt_0": bool(lo > 0.0),
        "sig_lt_0": bool(hi < 0.0),
        "excludes_zero": bool(lo > 0.0 or hi < 0.0),
    }


def _paired_boot_slope_diff_ci(
    arm_nvf: np.ndarray, base_nvf: np.ndarray, arm_fvn: np.ndarray, base_fvn: np.ndarray, seed: int, n_boot: int = 10000
) -> dict:
    """Paired bootstrap 95% CI for delta(surface_slope) = (arm_nvf - arm_fvn) - (base_nvf - base_fvn)
    resampling nvf items and fvn items independently in paired arm-vs-base differences."""
    d_nvf = np.asarray(arm_nvf, dtype=np.float64) - np.asarray(base_nvf, dtype=np.float64)
    d_fvn = np.asarray(arm_fvn, dtype=np.float64) - np.asarray(base_fvn, dtype=np.float64)
    obs = float(d_nvf.mean() - d_fvn.mean())
    rng = np.random.default_rng(seed)
    i_n = rng.integers(0, len(d_nvf), size=(n_boot, len(d_nvf)))
    i_f = rng.integers(0, len(d_fvn), size=(n_boot, len(d_fvn)))
    boots = d_nvf[i_n].mean(axis=1) - d_fvn[i_f].mean(axis=1)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return {
        "obs": round(obs, 5),
        "ci95": [round(float(lo), 5), round(float(hi), 5)],
        "sig_gt_0": bool(lo > 0.0),
        "sig_lt_0": bool(hi < 0.0),
        "excludes_zero": bool(lo > 0.0 or hi < 0.0),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp263-dir", type=Path, default=I102.EXP263_DIR)
    ap.add_argument("--storyanalogy-json", type=Path, default=None)
    ap.add_argument("--out-json", type=Path, required=True)
    ap.add_argument("--hits-cache-npz", type=Path, required=True, help="Local outside-git NPZ storing per-item hit & margin vectors for ARN & StoryAnalogy")
    ap.add_argument("--batch-size-ab", type=int, default=32)
    args = ap.parse_args()

    t0 = time.time()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    s1 = I102.s1
    script_sha = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()

    sa_json = args.storyanalogy_json
    if sa_json is None:
        cand = args.exp263_dir.resolve().parents[3] / "datasets/storyanalogy_mit/storyanalogy_multiple_choice.json"
        if cand.exists():
            sa_json = cand
    assert sa_json is not None and sa_json.exists(), f"Missing StoryAnalogy JSON (checked {sa_json})"

    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    tok_A = tok.encode(" A", add_special_tokens=False)[-1]
    tok_B = tok.encode(" B", add_special_tokens=False)[-1]

    arn_cats, arn_raw_pairs, arn_chat_pairs = I102._load_arn_prompts(args.exp263_dir / "cache/arn_dataset.csv", tok)
    sa_pairs = I102._load_storyanalogy_prompts(sa_json, tok)
    masks = {p: (arn_cats == p) for p in PARTITIONS}
    part_counts = {p: int(masks[p].sum()) for p in PARTITIONS}
    part_counts["total"] = int(len(arn_cats))
    assert sum(part_counts[p] for p in PARTITIONS) == len(arn_cats), f"Unexpected ARN category in {set(arn_cats.tolist())}"
    print(f"[ITEM142_S0] loaded ARN total={len(arn_cats)} counts={part_counts} StoryAnalogy={len(sa_pairs)}", flush=True)

    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.float32).to(dev)
    model.eval()

    # Load quick 4-seq guard tuple for toggle verification on every adapter
    dt = np.load(args.exp263_dir / "cache/test_s_frozen_donors_22_30_50.npz", allow_pickle=True)
    wm_f, wm_o = dt["wm_ev_ids_flat"], dt["wm_ev_ids_off"]
    guard_seqs = [wm_f[int(wm_o[i]) : int(wm_o[i + 1])].astype(np.int64)[:512].tolist() for i in range(4)]
    guard_tuple = s1.capture_unwrapped_guard_logits(model, guard_seqs, pad_id, dev)

    # Evaluate untouched base once (saving BOTH hit AND margin vectors for ARN raw/chat & StoryAnalogy!)
    _, base_raw_m, base_raw_h = I102.eval_ab_prompts_fp32(model, arn_raw_pairs, tok_A, tok_B, pad_id, dev, args.batch_size_ab)
    _, base_chat_m, base_chat_h = I102.eval_ab_prompts_fp32(model, arn_chat_pairs, tok_A, tok_B, pad_id, dev, args.batch_size_ab)
    _, base_sa_m, base_sa_h = I102.eval_ab_prompts_fp32(model, sa_pairs, tok_A, tok_B, pad_id, dev, args.batch_size_ab)
    base_hits = {"arn_raw": base_raw_h, "arn_chat": base_chat_h}

    base_summary = {}
    for fmt, hv in base_hits.items():
        base_summary[fmt] = {
            **{p: round(float(hv[masks[p]].mean()), 5) for p in PARTITIONS},
            "total": round(float(hv.mean()), 5),
            "surface_slope": round(float(hv[masks["near_vs_far"]].mean() - hv[masks["far_vs_near"]].mean()), 5),
        }
    base_summary["storyanalogy"] = {
        "acc": round(float(base_sa_h.mean()), 5),
        "margin": round(float(base_sa_m.mean()), 5),
    }
    print(
        f"[ITEM142_S0] base raw_total={base_summary['arn_raw']['total']:.4f} "
        f"(fvn={base_summary['arn_raw']['far_vs_near']:.4f} nvf={base_summary['arn_raw']['near_vs_far']:.4f} "
        f"fvf={base_summary['arn_raw']['far_vs_far']:.4f} nvn={base_summary['arn_raw']['near_vs_near']:.4f}) | "
        f"chat_total={base_summary['arn_chat']['total']:.4f} | SA={base_summary['storyanalogy']['acc']:.4f}",
        flush=True,
    )

    hits_cache = {
        "arn_cats": arn_cats,
        "base__arn_raw_hit": base_raw_h.astype(np.uint8),
        "base__arn_raw_margin": base_raw_m.astype(np.float32),
        "base__arn_chat_hit": base_chat_h.astype(np.uint8),
        "base__arn_chat_margin": base_chat_m.astype(np.float32),
        "base__sa_hit": base_sa_h.astype(np.uint8),
        "base__sa_margin": base_sa_m.astype(np.float32),
    }

    passes_spec = [
        ("120c_frozen",    args.exp263_dir / "results_item102_wave1_primary_frozen/adapters"),
        ("120d_trainable", args.exp263_dir / "results_item102_wave1_sensitivity_trainable/adapters"),
    ]
    passes_out = {}

    for ptag, adir in passes_spec:
        tp0 = time.time()
        pass_rec = {"by_dose": {}, "toggle_guards_passed": 0, "toggle_guards_total": 0}
        for dose in DOSES:
            dose_hits = {}
            arm_summaries = {}
            for arm in ARMS:
                raw_h_seeds, raw_m_seeds = [], []
                chat_h_seeds, chat_m_seeds = [], []
                sa_h_seeds, sa_m_seeds = [], []
                for sd in SEEDS:
                    pt_p = adir / f"{dose}_{arm}_s{sd}.pt"
                    st = torch.load(pt_p, map_location="cpu", weights_only=True)
                    wrappers = s1.attach_lora_wrappers(model, rank=16)
                    try:
                        b_scales = s1.load_adapter_into_wrappers(wrappers, st, dev)
                        tg = s1.verify_lora_toggle_guard(model, wrappers, b_scales, guard_tuple, dev, label=f"142s0:{ptag}_{dose}_{arm}_s{sd}")
                        pass_rec["toggle_guards_total"] += 1
                        if tg["verified"]:
                            pass_rec["toggle_guards_passed"] += 1
                        _, rm, rh = I102.eval_ab_prompts_fp32(model, arn_raw_pairs, tok_A, tok_B, pad_id, dev, args.batch_size_ab)
                        _, cm, ch = I102.eval_ab_prompts_fp32(model, arn_chat_pairs, tok_A, tok_B, pad_id, dev, args.batch_size_ab)
                        _, sm, sh = I102.eval_ab_prompts_fp32(model, sa_pairs, tok_A, tok_B, pad_id, dev, args.batch_size_ab)
                        raw_h_seeds.append(rh); raw_m_seeds.append(rm)
                        chat_h_seeds.append(ch); chat_m_seeds.append(cm)
                        sa_h_seeds.append(sh); sa_m_seeds.append(sm)
                    finally:
                        s1.detach_lora_wrappers(wrappers)
                        del wrappers, st
                        gc.collect()
                        torch.cuda.empty_cache()

                raw_arr = np.stack(raw_h_seeds, axis=0)
                chat_arr = np.stack(chat_h_seeds, axis=0)
                sa_arr = np.stack(sa_h_seeds, axis=0)
                dose_hits[arm] = {"arn_raw": raw_arr, "arn_chat": chat_arr}
                hits_cache[f"{ptag}__{dose}__{arm}__arn_raw_hit"] = raw_arr.astype(np.uint8)
                hits_cache[f"{ptag}__{dose}__{arm}__arn_raw_margin"] = np.stack(raw_m_seeds, axis=0).astype(np.float32)
                hits_cache[f"{ptag}__{dose}__{arm}__arn_chat_hit"] = chat_arr.astype(np.uint8)
                hits_cache[f"{ptag}__{dose}__{arm}__arn_chat_margin"] = np.stack(chat_m_seeds, axis=0).astype(np.float32)
                hits_cache[f"{ptag}__{dose}__{arm}__sa_hit"] = sa_arr.astype(np.uint8)
                hits_cache[f"{ptag}__{dose}__{arm}__sa_margin"] = np.stack(sa_m_seeds, axis=0).astype(np.float32)

                a_rec = {}
                for fmt, arr in (("arn_raw", raw_arr), ("arn_chat", chat_arr)):
                    bh = base_hits[fmt]
                    mean_item_h = arr.mean(axis=0)
                    f_rec = {}
                    for pname in PARTITIONS:
                        mk = masks[pname]
                        seed_vals = [float(arr[si, mk].mean()) for si in range(len(SEEDS))]
                        seed_d = [v - float(bh[mk].mean()) for v in seed_vals]
                        f_rec[pname] = {
                            "acc_seed_t": I102._five_seed_t_ci(seed_vals),
                            "delta_vs_base_seed_t": I102._five_seed_t_ci(seed_d),
                            "delta_vs_base_item_boot": _paired_boot_diff_ci(mean_item_h[mk], bh[mk], I102._det_seed(f"142s0|{ptag}|{dose}|{arm}|{fmt}|{pname}")),
                        }
                    tot_vals = [float(arr[si].mean()) for si in range(len(SEEDS))]
                    tot_d = [v - float(bh.mean()) for v in tot_vals]
                    f_rec["total"] = {
                        "acc_seed_t": I102._five_seed_t_ci(tot_vals),
                        "delta_vs_base_seed_t": I102._five_seed_t_ci(tot_d),
                        "delta_vs_base_item_boot": _paired_boot_diff_ci(mean_item_h, bh, I102._det_seed(f"142s0|{ptag}|{dose}|{arm}|{fmt}|total")),
                    }
                    slp_vals = [float(arr[si, masks["near_vs_far"]].mean() - arr[si, masks["far_vs_near"]].mean()) for si in range(len(SEEDS))]
                    base_slp = float(bh[masks["near_vs_far"]].mean() - bh[masks["far_vs_near"]].mean())
                    f_rec["surface_slope"] = {
                        "slope_seed_t": I102._five_seed_t_ci(slp_vals),
                        "delta_vs_base_seed_t": I102._five_seed_t_ci([v - base_slp for v in slp_vals]),
                        "delta_vs_base_item_boot": _paired_boot_slope_diff_ci(
                            mean_item_h[masks["near_vs_far"]], bh[masks["near_vs_far"]],
                            mean_item_h[masks["far_vs_near"]], bh[masks["far_vs_near"]],
                            I102._det_seed(f"142s0|{ptag}|{dose}|{arm}|{fmt}|slope"),
                        ),
                    }
                    a_rec[fmt] = f_rec
                sa_m_arr = np.stack(sa_m_seeds, axis=0)
                sa_acc_vals = [float(sa_arr[si].mean()) for si in range(len(SEEDS))]
                sa_m_vals = [float(sa_m_arr[si].mean()) for si in range(len(SEEDS))]
                a_rec["storyanalogy"] = {
                    "acc_seed_t": I102._five_seed_t_ci(sa_acc_vals),
                    "margin_seed_t": I102._five_seed_t_ci(sa_m_vals),
                    "delta_acc_vs_base_item_boot": _paired_boot_diff_ci(
                        sa_arr.mean(axis=0), base_sa_h, I102._det_seed(f"142s0|{ptag}|{dose}|{arm}|sa_acc")
                    ),
                    "delta_margin_vs_base_item_boot": _paired_boot_diff_ci(
                        sa_m_arr.mean(axis=0), base_sa_m, I102._det_seed(f"142s0|{ptag}|{dose}|{arm}|sa_margin")
                    ),
                }
                arm_summaries[arm] = a_rec

            # Item 142 Reading Rule contrasts on total ARN accuracy (T1 - T1s, T1 - base)
            reading = {}
            for fmt in ("arn_raw", "arn_chat"):
                t1_arr = dose_hits["T1"][fmt]
                t1s_arr = dose_hits["T1s"][fmt]
                bh = base_hits[fmt]
                d_seed_t1_t1s = [float(t1_arr[i].mean() - t1s_arr[i].mean()) for i in range(len(SEEDS))]
                st_ci = I102._five_seed_t_ci(d_seed_t1_t1s)
                bt_ci = _paired_boot_diff_ci(t1_arr.mean(axis=0), t1s_arr.mean(axis=0), I102._det_seed(f"142s0|rr|{ptag}|{dose}|{fmt}"))
                d_seed_t1_base = [float(t1_arr[i].mean() - bh.mean()) for i in range(len(SEEDS))]
                reading[fmt] = {
                    "T1_minus_T1s_total": {
                        "seed_t_ci": st_ci,
                        "item_boot_ci": bt_ci,
                        "both_cis_gt_0_gemma_specific_gain": bool(st_ci["sig_gt_0"] and bt_ci["sig_gt_0"]),
                    },
                    "T1_minus_untouched_total": {
                        "seed_t_ci": I102._five_seed_t_ci(d_seed_t1_base),
                        "item_boot_ci": arm_summaries["T1"][fmt]["total"]["delta_vs_base_item_boot"],
                    },
                }

            pass_rec["by_dose"][dose] = {"arms": arm_summaries, "reading_rule_T1_total": reading}
            t1r = arm_summaries["T1"]["arn_raw"]["total"]
            t1sr = arm_summaries["T1s"]["arn_raw"]["total"]
            print(
                f"[ITEM142_S0] pass={ptag} dose={dose} T1_raw_tot={t1r['acc_seed_t']['mean']:.4f} "
                f"(vs_base={t1r['delta_vs_base_item_boot']['obs']:+.4f} {t1r['delta_vs_base_item_boot']['ci95']}) "
                f"T1s_raw_tot={t1sr['acc_seed_t']['mean']:.4f} "
                f"T1-T1s={reading['arn_raw']['T1_minus_T1s_total']['item_boot_ci']['obs']:+.4f} "
                f"gemma_gain={reading['arn_raw']['T1_minus_T1s_total']['both_cis_gt_0_gemma_specific_gain']} "
                f"elapsed_s={time.time()-tp0:.1f}",
                flush=True,
            )
        pass_rec["elapsed_sec"] = round(time.time() - tp0, 1)
        passes_out[ptag] = pass_rec

    args.hits_cache_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.hits_cache_npz, **hits_cache)

    rep = {
        "status": "COMPLETE",
        "exploratory_only": True,
        "item": "Item 142 Stage 0 + Referee Note Point 3 — Full 4-Partition ARN Re-Scoring & Paired Item-Bootstrap CIs on Saved Item 102 Adapters",
        "zero_arn_text_stored": True,
        "control_136_audit": {
            "eval_mode": "single_token_forced_choice_logit_diff_FP32",
            "arn_raw_thinking": "none (raw prompt)",
            "arn_chat_enable_thinking": False,
            "max_new_tokens": "N/A (0 generated tokens)",
            "truncated_or_empty_share_all_arms": 0.0,
            "max_diff_vs_baseline": 0.0,
            "flagged_gt_002": False,
        },
        "script_sha256": script_sha,
        "arn_partition_counts": part_counts,
        "base_reference": base_summary,
        "passes": passes_out,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
    print(f"[ITEM142_S0] ALL_DONE out={args.out_json.name} elapsed_s={rep['elapsed_sec']}", flush=True)


if __name__ == "__main__":
    main()
