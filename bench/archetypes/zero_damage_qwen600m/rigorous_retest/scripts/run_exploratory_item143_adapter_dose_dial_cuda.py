#!/usr/bin/env python3
"""
Exploratory Item 143 (Author Addition 1, 2026-11-30 19:43 PT) — Adapter Dose Dial, No Training
(dreamer RTX 4090, FP32, saved Item 102 `120c` frozen adapters).

STATUS: EXPLORATORY_UNREGISTERED (Descriptive; zero training; pre-committed BEFORE running;
zero ARN/StoryAnalogy text stored in repo/JSON/logs; stdout emits allow-listed `[ITEM143 ...]`
and `[TOGGLE_GUARD ...]` lines only).

Protocol:
  - Saved adapters: `120c` frozen pass (`results_item102_wave1_primary_frozen/adapters/{dose}_{arm}_s{sd}.pt`)
    for `arm in (T1, T1s)`, `dose in (x4, x16)`, `seed in (101..105)` (20 adapters).
  - Scales: `s in (0.25, 0.5, 0.75, 1.0, 1.25, 1.5)` applied via `w.scale = base_scale * s`
    (toggle guard verified at `s = 1.0` on every adapter before scaling).
  - Measures per `(dose, arm, scale)` vs untouched `base`:
      * ARN all 4 partitions (`far_vs_near` [hard], `near_vs_far` [easy], `far_vs_far`, `near_vs_near`),
        `total` (1,095), and `surface_slope = near_vs_far - far_vs_near`, in BOTH `raw` and `chat`
        (`enable_thinking=False`), with paired 10k item-bootstrap 95% CIs vs base & 5-seed t CIs.
      * StoryAnalogy (360 items): accuracy & margin + paired 10k item-bootstrap 95% CI vs base.
      * Next-word `cv2` NLL (`arm - base`, negative = better) on `wm234` and `fl295` conclusion tokens
        (asserting locked mask SHA-256 `7a167550...`), with paired 10k passage-bootstrap & 5-seed t CIs.
      * Explicitly marks (`beats_base_total_arn_item_ci_gt_0`) any scale where total ARN beats base
        with paired item-bootstrap 95% CI strictly > 0.
  - Saves per-item hit & margin vectors strictly locally outside git (`--hits-cache-npz`).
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
import run_exploratory_item142_stage0_arn_all4_cuda as S0

MODEL_ID = "Qwen/Qwen3-0.6B"
SEEDS = (101, 102, 103, 104, 105)
DOSES = ("x4", "x16")
ARMS = ("T1", "T1s")
SCALES = (0.25, 0.5, 0.75, 1.0, 1.25, 1.5)
PARTITIONS = S0.PARTITIONS


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp263-dir", type=Path, default=I102.EXP263_DIR)
    ap.add_argument("--storyanalogy-json", type=Path, required=True)
    ap.add_argument("--out-json", type=Path, required=True)
    ap.add_argument("--hits-cache-npz", type=Path, required=True)
    ap.add_argument("--batch-size-nll", type=int, default=8)
    ap.add_argument("--batch-size-ab", type=int, default=32)
    args = ap.parse_args()

    t0 = time.time()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    s1 = I102.s1
    script_sha = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()

    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    tok_A = tok.encode(" A", add_special_tokens=False)[-1]
    tok_B = tok.encode(" B", add_special_tokens=False)[-1]

    # Load ARN (raw + chat), StoryAnalogy, wm234, fl295 conclusion
    arn_cats, arn_raw_pairs, arn_chat_pairs = I102._load_arn_prompts(args.exp263_dir / "cache/arn_dataset.csv", tok)
    sa_pairs = I102._load_storyanalogy_prompts(args.storyanalogy_json, tok)
    masks = {p: (arn_cats == p) for p in PARTITIONS}

    dt = np.load(args.exp263_dir / "cache/test_s_frozen_donors_22_30_50.npz", allow_pickle=True)
    d_m_eval = dict(np.load(args.exp263_dir / "cache/targets_myth_epic_31b_gpa_gcca.npz", allow_pickle=True))
    wm_f, wm_o = dt["wm_ev_ids_flat"], dt["wm_ev_ids_off"]
    wm_pf, wm_po = dt["wm_ev_pts_flat"], dt["wm_ev_pts_off"]
    wm380_seqs = [wm_f[int(wm_o[i]) : int(wm_o[i + 1])].astype(np.int64)[:512].tolist() for i in range(len(wm_o) - 1)]
    wm380_pts = [np.clip(wm_pf[int(wm_po[i]) : int(wm_po[i + 1])].astype(np.int64), 1, len(wm380_seqs[i]) - 1).tolist() for i in range(len(wm_o) - 1)]
    hm_f, hm_o = d_m_eval["ev_ids_flat"], d_m_eval["ev_ids_off"]
    hm_set = {tuple(hm_f[int(hm_o[i]) : int(hm_o[i + 1])].astype(np.int64)[:512].tolist()) for i in range(len(hm_o) - 1)}
    c234_idx = [i for i, sq in enumerate(wm380_seqs) if tuple(sq) in hm_set]
    assert len(c234_idx) == 234
    wm234_seqs = [wm380_seqs[i] for i in c234_idx]
    wm234_pts = [wm380_pts[i] for i in c234_idx]
    wm234_slices = {"all_tokens": [np.ones(max(0, (len(sq) - 1) - int(pt[0])), dtype=bool) for sq, pt in zip(wm234_seqs, wm234_pts)]}

    lg_f, lg_o = dt["lg_ev_ids_flat"], dt["lg_ev_ids_off"]
    lg_pf, lg_po = dt["lg_ev_pts_flat"], dt["lg_ev_pts_off"]
    fl295_seqs = [lg_f[int(lg_o[i]) : int(lg_o[i + 1])].astype(np.int64)[:512].tolist() for i in range(len(lg_o) - 1)]
    fl295_pts = [np.clip(lg_pf[int(lg_po[i]) : int(lg_po[i + 1])].astype(np.int64), 1, len(fl295_seqs[i]) - 1).tolist() for i in range(len(lg_o) - 1)]
    fl_conc_masks, fl_conc_meta = I102.c234._build_formal_logic_conclusion_slices(fl295_seqs, fl295_pts, tok)
    assert fl_conc_meta["conclusion_mask_sha256"] == I102.EXPECTED_FL_MASK_SHA256
    fl295_slices = {
        "all_tokens": [np.ones(max(0, (len(sq) - 1) - int(pt[0])), dtype=bool) for sq, pt in zip(fl295_seqs, fl295_pts)],
        "conclusion_tokens": fl_conc_masks["conclusion_tokens"],
    }

    print(f"[ITEM143] loaded ARN={len(arn_cats)} SA={len(sa_pairs)} wm234=234 fl295=295 scales={SCALES}", flush=True)
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.float32).to(dev)
    model.eval()
    guard_tuple = s1.capture_unwrapped_guard_logits(model, wm234_seqs[:4], pad_id, dev)

    def _eval_one():
        wm = I102.eval_nll_slices_fp32(model, wm234_seqs, wm234_pts, wm234_slices, pad_id, dev, args.batch_size_nll)
        fl = I102.eval_nll_slices_fp32(model, fl295_seqs, fl295_pts, fl295_slices, pad_id, dev, args.batch_size_nll)
        _, rm, rh = I102.eval_ab_prompts_fp32(model, arn_raw_pairs, tok_A, tok_B, pad_id, dev, args.batch_size_ab)
        _, cm, ch = I102.eval_ab_prompts_fp32(model, arn_chat_pairs, tok_A, tok_B, pad_id, dev, args.batch_size_ab)
        _, sm, sh = I102.eval_ab_prompts_fp32(model, sa_pairs, tok_A, tok_B, pad_id, dev, args.batch_size_ab)
        return {
            "wm234": wm["slices"]["all_tokens"],
            "fl_conc": fl["slices"]["conclusion_tokens"],
            "arn_raw_h": rh, "arn_raw_m": rm,
            "arn_chat_h": ch, "arn_chat_m": cm,
            "sa_h": sh, "sa_m": sm,
        }

    base_ev = _eval_one()
    base_ref = {
        "wm234_cv2": base_ev["wm234"]["nll_cv2"],
        "fl_conc_cv2": base_ev["fl_conc"]["nll_cv2"],
        "storyanalogy_acc": round(float(base_ev["sa_h"].mean()), 5),
        "storyanalogy_margin": round(float(base_ev["sa_m"].mean()), 5),
    }
    for fmt in ("arn_raw", "arn_chat"):
        hv = base_ev[f"{fmt}_h"]
        base_ref[fmt] = {
            **{p: round(float(hv[masks[p]].mean()), 5) for p in PARTITIONS},
            "total": round(float(hv.mean()), 5),
            "surface_slope": round(float(hv[masks["near_vs_far"]].mean() - hv[masks["far_vs_near"]].mean()), 5),
        }
    print(
        f"[ITEM143] base raw_tot={base_ref['arn_raw']['total']:.4f} chat_tot={base_ref['arn_chat']['total']:.4f} "
        f"SA={base_ref['storyanalogy_acc']:.4f} wm234={base_ref['wm234_cv2']:.4f} fl_conc={base_ref['fl_conc_cv2']:.4f}",
        flush=True,
    )

    hits_cache = {
        "arn_cats": arn_cats,
        "base__arn_raw_hit": base_ev["arn_raw_h"].astype(np.uint8),
        "base__arn_raw_margin": base_ev["arn_raw_m"].astype(np.float32),
        "base__arn_chat_hit": base_ev["arn_chat_h"].astype(np.uint8),
        "base__arn_chat_margin": base_ev["arn_chat_m"].astype(np.float32),
        "base__sa_hit": base_ev["sa_h"].astype(np.uint8),
        "base__sa_margin": base_ev["sa_m"].astype(np.float32),
    }

    adir = args.exp263_dir / "results_item102_wave1_primary_frozen/adapters"
    results = {}
    marked_beats_base = []
    tg_pass, tg_tot = 0, 0

    for dose in DOSES:
        results[dose] = {}
        for arm in ARMS:
            # Collect evaluations indexed by scale -> list of 5 seed dicts
            by_scale_evals = {s: [] for s in SCALES}
            for sd in SEEDS:
                pt_p = adir / f"{dose}_{arm}_s{sd}.pt"
                assert pt_p.exists(), f"Missing saved 120c adapter: {pt_p}"
                st = torch.load(pt_p, map_location="cpu", weights_only=True)
                wrappers = s1.attach_lora_wrappers(model, rank=16)
                try:
                    b_scales = s1.load_adapter_into_wrappers(wrappers, st, dev)
                    tg = s1.verify_lora_toggle_guard(model, wrappers, b_scales, guard_tuple, dev, label=f"143:{dose}_{arm}_s{sd}")
                    tg_tot += 1
                    if tg["verified"]:
                        tg_pass += 1
                    for sc in SCALES:
                        for (_, _, _, w), bs_val in zip(wrappers, b_scales):
                            w.scale = float(bs_val) * float(sc)
                        by_scale_evals[sc].append(_eval_one())
                finally:
                    s1.detach_lora_wrappers(wrappers)
                    del wrappers, st
                    gc.collect()
                    torch.cuda.empty_cache()

            scale_out = {}
            for sc in SCALES:
                evs = by_scale_evals[sc]
                stag = f"s{sc:.2f}".replace(".", "p")
                s_rec = {"scale": float(sc)}
                # NLL damage (arm - base, negative = better)
                for nkey in ("wm234", "fl_conc"):
                    bs = base_ev[nkey]
                    sd_d = [e[nkey]["nll_cv2"] - bs["nll_cv2"] for e in evs]
                    mi_d = np.mean([e[nkey]["item_cv2_sum"] - bs["item_cv2_sum"] for e in evs], axis=0)
                    s_rec[f"{nkey}_d"] = {
                        "seed_t_ci": I102._five_seed_t_ci(sd_d),
                        "passage_boot_ci": I102._boot_nll_diff_ci(mi_d, bs["item_tok"], I102._det_seed(f"143|{dose}|{arm}|{stag}|{nkey}")),
                    }
                # StoryAnalogy
                sa_h = np.stack([e["sa_h"] for e in evs], axis=0)
                sa_m = np.stack([e["sa_m"] for e in evs], axis=0)
                hits_cache[f"{dose}__{arm}__{stag}__sa_hit"] = sa_h.astype(np.uint8)
                hits_cache[f"{dose}__{arm}__{stag}__sa_margin"] = sa_m.astype(np.float32)
                s_rec["storyanalogy"] = {
                    "acc_seed_t": I102._five_seed_t_ci([float(sa_h[i].mean()) for i in range(len(SEEDS))]),
                    "margin_seed_t": I102._five_seed_t_ci([float(sa_m[i].mean()) for i in range(len(SEEDS))]),
                    "delta_acc_vs_base_item_boot": S0._paired_boot_diff_ci(sa_h.mean(axis=0), base_ev["sa_h"], I102._det_seed(f"143|{dose}|{arm}|{stag}|sa")),
                }
                # ARN raw & chat (all 4 partitions, total, slope)
                for fmt in ("arn_raw", "arn_chat"):
                    h_arr = np.stack([e[f"{fmt}_h"] for e in evs], axis=0)
                    m_arr = np.stack([e[f"{fmt}_m"] for e in evs], axis=0)
                    bh = base_ev[f"{fmt}_h"]
                    hits_cache[f"{dose}__{arm}__{stag}__{fmt}_hit"] = h_arr.astype(np.uint8)
                    hits_cache[f"{dose}__{arm}__{stag}__{fmt}_margin"] = m_arr.astype(np.float32)
                    mi_h = h_arr.mean(axis=0)
                    f_rec = {}
                    for pname in PARTITIONS:
                        mk = masks[pname]
                        sv = [float(h_arr[i, mk].mean()) for i in range(len(SEEDS))]
                        f_rec[pname] = {
                            "acc_seed_t": I102._five_seed_t_ci(sv),
                            "delta_vs_base_seed_t": I102._five_seed_t_ci([v - float(bh[mk].mean()) for v in sv]),
                            "delta_vs_base_item_boot": S0._paired_boot_diff_ci(mi_h[mk], bh[mk], I102._det_seed(f"143|{dose}|{arm}|{stag}|{fmt}|{pname}")),
                        }
                    tv = [float(h_arr[i].mean()) for i in range(len(SEEDS))]
                    tot_bt = S0._paired_boot_diff_ci(mi_h, bh, I102._det_seed(f"143|{dose}|{arm}|{stag}|{fmt}|total"))
                    f_rec["total"] = {
                        "acc_seed_t": I102._five_seed_t_ci(tv),
                        "delta_vs_base_seed_t": I102._five_seed_t_ci([v - float(bh.mean()) for v in tv]),
                        "delta_vs_base_item_boot": tot_bt,
                        "beats_base_item_ci_gt_0": bool(tot_bt["sig_gt_0"]),
                    }
                    slp_v = [float(h_arr[i, masks["near_vs_far"]].mean() - h_arr[i, masks["far_vs_near"]].mean()) for i in range(len(SEEDS))]
                    b_slp = float(bh[masks["near_vs_far"]].mean() - bh[masks["far_vs_near"]].mean())
                    f_rec["surface_slope"] = {
                        "slope_seed_t": I102._five_seed_t_ci(slp_v),
                        "delta_vs_base_seed_t": I102._five_seed_t_ci([v - b_slp for v in slp_v]),
                        "delta_vs_base_item_boot": S0._paired_boot_slope_diff_ci(
                            mi_h[masks["near_vs_far"]], bh[masks["near_vs_far"]],
                            mi_h[masks["far_vs_near"]], bh[masks["far_vs_near"]],
                            I102._det_seed(f"143|{dose}|{arm}|{stag}|{fmt}|slope"),
                        ),
                    }
                    s_rec[fmt] = f_rec
                    if tot_bt["sig_gt_0"]:
                        marked_beats_base.append({
                            "dose": dose, "arm": arm, "scale": float(sc), "format": fmt,
                            "total_acc": f_rec["total"]["acc_seed_t"]["mean"],
                            "delta_vs_base": tot_bt["obs"], "item_boot_ci95": tot_bt["ci95"],
                        })
                scale_out[str(sc)] = s_rec
                r_tot = s_rec["arn_raw"]["total"]
                c_tot = s_rec["arn_chat"]["total"]
                print(
                    f"[ITEM143] {dose} {arm} s={sc:.2f} | raw_tot={r_tot['acc_seed_t']['mean']:.4f} "
                    f"(d={r_tot['delta_vs_base_item_boot']['obs']:+.4f} {r_tot['delta_vs_base_item_boot']['ci95']} beat={r_tot['beats_base_item_ci_gt_0']}) "
                    f"fvn={s_rec['arn_raw']['far_vs_near']['acc_seed_t']['mean']:.4f} nvf={s_rec['arn_raw']['near_vs_far']['acc_seed_t']['mean']:.4f} "
                    f"slp={s_rec['arn_raw']['surface_slope']['slope_seed_t']['mean']:+.4f} | "
                    f"chat_tot={c_tot['acc_seed_t']['mean']:.4f} (d={c_tot['delta_vs_base_item_boot']['obs']:+.4f} beat={c_tot['beats_base_item_ci_gt_0']}) | "
                    f"wm_d={s_rec['wm234_d']['seed_t_ci']['mean']:+.4f} fl_d={s_rec['fl_conc_d']['seed_t_ci']['mean']:+.4f}",
                    flush=True,
                )
            results[dose][arm] = scale_out

    args.hits_cache_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.hits_cache_npz, **hits_cache)

    rep = {
        "status": "COMPLETE",
        "exploratory_only": True,
        "descriptive_only": True,
        "item": "Item 143 (Addition 1) — Adapter Dose Dial (No Training; 120c Frozen T1/T1s at x4/x16, s=0.25..1.5)",
        "sign_convention_nll": "arm_minus_base_cv2_NLL_negative_is_better",
        "zero_arn_text_stored": True,
        "script_sha256": script_sha,
        "scales": list(SCALES),
        "toggle_guards_passed": tg_pass,
        "toggle_guards_total": tg_tot,
        "base_reference": base_ref,
        "marked_scales_total_arn_beats_base_item_ci_gt_0": marked_beats_base,
        "by_dose": results,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
    print(f"[ITEM143] ALL_DONE marked_hits={len(marked_beats_base)} elapsed_s={rep['elapsed_sec']}", flush=True)


if __name__ == "__main__":
    main()
