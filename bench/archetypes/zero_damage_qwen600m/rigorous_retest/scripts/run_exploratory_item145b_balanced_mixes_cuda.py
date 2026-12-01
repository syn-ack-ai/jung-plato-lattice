#!/usr/bin/env python3
"""
Exploratory Item 145b (Referee Addition, 2026-11-30) — Balanced Mixed Recipes:
CE weight 0.1 and CE weight 0.03 + Item 102 Alignment Loss (weight 0.40) on T1 vs T1s
(dreamer RTX 4090, Qwen3-0.6B chat, x4, runs strictly after Item 145).

STATUS: EXPLORATORY_UNREGISTERED (Referee's own addition; author may strike; pre-committed BEFORE running;
zero ARN/StoryAnalogy text stored in repo/JSON/logs; stdout emits allow-listed `[ITEM145B ...]` and
`[TOGGLE_GUARD ...]` lines only).

Motivation:
  In Item 102 logs, alignment-only gradient norm at x4 is ~0.08 (T1, jpl_w=0.40 applied) vs ~0.76 for
  plain_ce, so Item 145 (CE 1.0 + JPL 0.40) is ~90% next-word training. Item 145b tests balanced weights:
    - `ce0p1_T1` & `ce0p1_T1s` (`ce_weight = 0.10`, `jpl_weight = 0.40`)
    - `ce0p03_T1` & `ce0p03_T1s` (`ce_weight = 0.03`, `jpl_weight = 0.40`)
  Exact same x4 schedule (240 steps, warmup 32), seeds 101-105, frozen pre-warmed heads, same ARN (all 4
  partitions, raw & chat), StoryAnalogy, next-word NLL (wm234, fl295 conc, brand_new, code_eval), fro,
  kl_on, and separate per-term gradient norms + mean ratio as Item 145.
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
import run_exploratory_item145_mixed_recipe_cuda as I145

MODEL_ID = I145.MODEL_ID
SEEDS = I145.SEEDS
PARTITIONS = S0.PARTITIONS
MIX_SPECS = [
    ("ce0p1", 0.10),
    ("ce0p03", 0.03),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp263-dir", type=Path, default=I102.EXP263_DIR)
    ap.add_argument("--storyanalogy-json", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--out-json", type=Path, required=True)
    ap.add_argument("--batch-size-nll", type=int, default=8)
    ap.add_argument("--batch-size-ab", type=int, default=32)
    args = ap.parse_args()

    t0 = time.time()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    s1 = I102.s1
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "adapters").mkdir(parents=True, exist_ok=True)
    script_sha = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()

    targets_p = args.exp263_dir / "cache/targets_item102_wave1_targets_256.npz"
    t_sha = I145._sha256_file(targets_p)
    assert t_sha == I145.EXPECTED_TARGETS_SHA
    t_npz = dict(np.load(targets_p, allow_pickle=True))

    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    tok_A = tok.encode(" A", add_special_tokens=False)[-1]
    tok_B = tok.encode(" B", add_special_tokens=False)[-1]

    arn_cats, arn_raw_pairs, arn_chat_pairs = I102._load_arn_prompts(args.exp263_dir / "cache/arn_dataset.csv", tok)
    sa_pairs = I102._load_storyanalogy_prompts(args.storyanalogy_json, tok)
    masks = {p: (arn_cats == p) for p in PARTITIONS}

    dt = np.load(args.exp263_dir / "cache/test_s_frozen_donors_22_30_50.npz", allow_pickle=True)
    d_c = dict(np.load(args.exp263_dir.parent / "exp258_code_lattice/targets_qwen600m_code_lattice_30_50_70.npz", allow_pickle=True))
    d_m_eval = dict(np.load(args.exp263_dir / "cache/targets_myth_epic_31b_gpa_gcca.npz", allow_pickle=True))
    n_code_tr = len(d_c["tr_ids_off"]) - 1

    wm_f, wm_o = dt["wm_ev_ids_flat"], dt["wm_ev_ids_off"]
    wm_pf, wm_po = dt["wm_ev_pts_flat"], dt["wm_ev_pts_off"]
    wm380_seqs = [wm_f[int(wm_o[i]) : int(wm_o[i + 1])].astype(np.int64)[:512].tolist() for i in range(len(wm_o) - 1)]
    wm380_pts = [np.clip(wm_pf[int(wm_po[i]) : int(wm_po[i + 1])].astype(np.int64), 1, len(wm380_seqs[i]) - 1).tolist() for i in range(len(wm_o) - 1)]
    hm_f, hm_o = d_m_eval["ev_ids_flat"], d_m_eval["ev_ids_off"]
    hm_set = {tuple(hm_f[int(hm_o[i]) : int(hm_o[i + 1])].astype(np.int64)[:512].tolist()) for i in range(len(hm_o) - 1)}
    c234_idx = [i for i, sq in enumerate(wm380_seqs) if tuple(sq) in hm_set]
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

    bn_rows = [json.loads(l) for l in open(args.exp263_dir / "cache/brand_new_myths.jsonl") if l.strip()]
    bn_seqs = [tok.encode(r["text"], add_special_tokens=False) for r in bn_rows]
    bn_slices = {"all_tokens": [np.ones(len(sq) - 1, dtype=bool) for sq in bn_seqs]}
    ev_cf, ev_co = d_c["ev_ids_flat"], d_c["ev_ids_off"]
    code_seqs = [ev_cf[int(ev_co[i]) : int(ev_co[i + 1])].astype(np.int64).tolist() for i in range(len(ev_co) - 1)]
    code_slices = {"all_tokens": [np.ones(len(sq) - 1, dtype=bool) for sq in code_seqs]}

    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.float32).to(dev)
    model.eval()
    guard_tuple = s1.capture_unwrapped_guard_logits(model, wm234_seqs[:4], pad_id, dev)

    def _eval_all():
        res = {
            "wm234": I102.eval_nll_slices_fp32(model, wm234_seqs, wm234_pts, wm234_slices, pad_id, dev, args.batch_size_nll),
            "fl295": I102.eval_nll_slices_fp32(model, fl295_seqs, fl295_pts, fl295_slices, pad_id, dev, args.batch_size_nll),
            "brand_new": I102.eval_nll_slices_fp32(model, bn_seqs, None, bn_slices, pad_id, dev, args.batch_size_nll),
            "code_eval": I102.eval_nll_slices_fp32(model, code_seqs, None, code_slices, pad_id, dev, args.batch_size_nll),
        }
        _, sm, sh = I102.eval_ab_prompts_fp32(model, sa_pairs, tok_A, tok_B, pad_id, dev, args.batch_size_ab)
        _, rm, rh = I102.eval_ab_prompts_fp32(model, arn_raw_pairs, tok_A, tok_B, pad_id, dev, args.batch_size_ab)
        _, cm, ch = I102.eval_ab_prompts_fp32(model, arn_chat_pairs, tok_A, tok_B, pad_id, dev, args.batch_size_ab)
        res["storyanalogy"] = {"hit": sh, "margin": sm}
        res["arn_raw"] = {"hit": rh, "margin": rm}
        res["arn_chat"] = {"hit": ch, "margin": cm}
        return res

    base_ev = _eval_all()
    base_ref = {
        "wm234_cv2": base_ev["wm234"]["slices"]["all_tokens"]["nll_cv2"],
        "fl_conc_cv2": base_ev["fl295"]["slices"]["conclusion_tokens"]["nll_cv2"],
        "brand_new_cv2": base_ev["brand_new"]["slices"]["all_tokens"]["nll_cv2"],
        "code_eval_cv2": base_ev["code_eval"]["slices"]["all_tokens"]["nll_cv2"],
        "storyanalogy_acc": round(float(base_ev["storyanalogy"]["hit"].mean()), 5),
        "storyanalogy_margin": round(float(base_ev["storyanalogy"]["margin"].mean()), 5),
    }
    for fmt in ("arn_raw", "arn_chat"):
        hv = base_ev[fmt]["hit"]
        base_ref[fmt] = {
            **{p: round(float(hv[masks[p]].mean()), 5) for p in PARTITIONS},
            "total": round(float(hv.mean()), 5),
            "surface_slope": round(float(hv[masks["near_vs_far"]].mean() - hv[masks["far_vs_near"]].mean()), 5),
        }

    hits_cache = {
        "arn_cats": arn_cats,
        "base__arn_raw_hit": base_ev["arn_raw"]["hit"].astype(np.uint8),
        "base__arn_raw_margin": base_ev["arn_raw"]["margin"].astype(np.float32),
        "base__arn_chat_hit": base_ev["arn_chat"]["hit"].astype(np.uint8),
        "base__arn_chat_margin": base_ev["arn_chat"]["margin"].astype(np.float32),
        "base__sa_hit": base_ev["storyanalogy"]["hit"].astype(np.uint8),
        "base__sa_margin": base_ev["storyanalogy"]["margin"].astype(np.float32),
    }

    reuse_dir = args.exp263_dir / "results_item102_wave1_primary_frozen/adapters"
    arms_spec = []
    for mtag, cew in MIX_SPECS:
        arms_spec.append((f"{mtag}_T1", "train", "T1", cew))
        arms_spec.append((f"{mtag}_T1s", "train", "T1s", cew))
    arms_spec.append(("T1_x4", "reuse", "x4_T1", 0.0))
    arms_spec.append(("plain_ce_x4", "reuse", "x4_plain_ce", 1.0))

    arm_evals, arm_diags, arm_summaries = {}, {}, {}

    for aname, mode, tag, cew in arms_spec:
        arm_evals[aname], arm_diags[aname] = [], []
        for sd in SEEDS:
            if mode == "reuse":
                pt_p = reuse_dir / f"{tag}_s{sd}.pt"
                st = torch.load(pt_p, map_location="cpu", weights_only=True)
                fro_sq = sum(float(torch.linalg.matrix_norm((v["lora_B"] @ v["lora_A"]).float() * float(v["scale"])).item() ** 2) for v in st.values())
                dg = {"arm": aname, "seed": sd, "reused_from_item102_120c": True, "fro": round(float(fro_sq ** 0.5), 5)}
            else:
                pt_p = args.out_dir / "adapters" / f"{aname}_s{sd}.pt"
                dg_p = args.out_dir / "adapters" / f"{aname}_s{sd}.json"
                if pt_p.exists() and dg_p.exists():
                    st = torch.load(pt_p, map_location="cpu", weights_only=True)
                    dg = json.loads(dg_p.read_text(encoding="utf-8"))
                else:
                    st, dg = I145.train_mixed_arm(
                        model, tok, t_npz, target_arm=tag, seed=sd, n_code_tr=n_code_tr,
                        ce_weight=cew, jpl_weight=I145.JPL_WEIGHT, grad_log_every=20,
                    )
                    dg["arm"] = aname
                    torch.save(st, pt_p)
                    dg_p.write_text(json.dumps(dg, indent=2) + "\n", encoding="utf-8")

            wrappers = s1.attach_lora_wrappers(model, rank=16)
            try:
                b_scales = s1.load_adapter_into_wrappers(wrappers, st, dev)
                tg = s1.verify_lora_toggle_guard(model, wrappers, b_scales, guard_tuple, dev, label=f"145b:{aname}_s{sd}")
                ev = _eval_all()
                dg["kl_on"] = round(float(tg["all_on_kl_from_base"]), 6)
                dg["kl_off"] = round(float(tg["all_off_kl_from_base"]), 6)
                dg["off_max_diff"] = float(tg["all_off_max_abs_diff_vs_unwrapped_fp32"])
                dg["toggle_verified"] = bool(tg["verified"])
            finally:
                s1.detach_lora_wrappers(wrappers)
                del wrappers, st
                gc.collect()
                torch.cuda.empty_cache()
            arm_evals[aname].append(ev)
            arm_diags[aname].append(dg)

        evs = arm_evals[aname]
        dgs = arm_diags[aname]
        s_rec = {
            "ce_weight": float(cew),
            "jpl_weight": I145.JPL_WEIGHT if mode == "train" else None,
            "fro": I102._five_seed_t_ci([d["fro"] for d in dgs]),
            "kl_on": I102._five_seed_t_ci([d["kl_on"] for d in dgs]),
            "toggle_guards_all_passed": all(bool(d["toggle_verified"]) for d in dgs),
            "reused_from_item102_120c": bool(dgs[0].get("reused_from_item102_120c", False)),
            "per_seed_fro_kl": [{"seed": d["seed"], "fro": d["fro"], "kl_on": d["kl_on"]} for d in dgs],
            "per_term_grad_norms": (
                {
                    "mean_ce_weighted_grad_norm": round(float(np.mean([d["per_term_grad_summary"]["mean_ce_weighted_grad_norm"] for d in dgs])), 6),
                    "mean_jpl_weighted_grad_norm": round(float(np.mean([d["per_term_grad_summary"]["mean_jpl_weighted_grad_norm"] for d in dgs])), 6),
                    "mean_ratio_ce_over_jpl": round(float(np.mean([d["per_term_grad_summary"]["mean_ratio_ce_over_jpl"] for d in dgs])), 5),
                    "mean_jpl_norm_share": round(float(np.mean([d["per_term_grad_summary"]["mean_jpl_norm_share"] for d in dgs])), 5),
                    "mean_grad_cos_ce_vs_jpl": round(float(np.mean([d["per_term_grad_summary"]["mean_grad_cos_ce_vs_jpl"] for d in dgs])), 5),
                }
                if "per_term_grad_summary" in dgs[0]
                else None
            ),
            "nll_vs_base": {},
        }
        for ds_k, sn in (("wm234", "all_tokens"), ("fl295", "conclusion_tokens"), ("brand_new", "all_tokens"), ("code_eval", "all_tokens")):
            bs = base_ev[ds_k]["slices"][sn]
            sd_d = [e[ds_k]["slices"][sn]["nll_cv2"] - bs["nll_cv2"] for e in evs]
            mi_d = np.mean([e[ds_k]["slices"][sn]["item_cv2_sum"] - bs["item_cv2_sum"] for e in evs], axis=0)
            s_rec["nll_vs_base"][f"{ds_k}__{sn}"] = {
                "seed_t_ci": I102._five_seed_t_ci(sd_d),
                "passage_boot_ci": I102._boot_nll_diff_ci(mi_d, bs["item_tok"], I102._det_seed(f"145b|{aname}|{ds_k}|{sn}")),
            }
        sa_h = np.stack([e["storyanalogy"]["hit"] for e in evs], axis=0)
        sa_m = np.stack([e["storyanalogy"]["margin"] for e in evs], axis=0)
        hits_cache[f"{aname}__sa_hit"] = sa_h.astype(np.uint8)
        hits_cache[f"{aname}__sa_margin"] = sa_m.astype(np.float32)
        s_rec["storyanalogy"] = {
            "acc_seed_t": I102._five_seed_t_ci([float(sa_h[i].mean()) for i in range(len(SEEDS))]),
            "margin_seed_t": I102._five_seed_t_ci([float(sa_m[i].mean()) for i in range(len(SEEDS))]),
            "delta_acc_vs_base_item_boot": S0._paired_boot_diff_ci(sa_h.mean(axis=0), base_ev["storyanalogy"]["hit"], I102._det_seed(f"145b|{aname}|sa")),
        }
        for fmt in ("arn_raw", "arn_chat"):
            h_arr = np.stack([e[fmt]["hit"] for e in evs], axis=0)
            m_arr = np.stack([e[fmt]["margin"] for e in evs], axis=0)
            bh = base_ev[fmt]["hit"]
            hits_cache[f"{aname}__{fmt}_hit"] = h_arr.astype(np.uint8)
            hits_cache[f"{aname}__{fmt}_margin"] = m_arr.astype(np.float32)
            mi_h = h_arr.mean(axis=0)
            f_rec = {}
            for pname in PARTITIONS:
                mk = masks[pname]
                sv = [float(h_arr[i, mk].mean()) for i in range(len(SEEDS))]
                f_rec[pname] = {
                    "acc_seed_t": I102._five_seed_t_ci(sv),
                    "delta_vs_base_seed_t": I102._five_seed_t_ci([v - float(bh[mk].mean()) for v in sv]),
                    "delta_vs_base_item_boot": S0._paired_boot_diff_ci(mi_h[mk], bh[mk], I102._det_seed(f"145b|{aname}|{fmt}|{pname}")),
                }
            tv = [float(h_arr[i].mean()) for i in range(len(SEEDS))]
            f_rec["total"] = {
                "acc_seed_t": I102._five_seed_t_ci(tv),
                "delta_vs_base_seed_t": I102._five_seed_t_ci([v - float(bh.mean()) for v in tv]),
                "delta_vs_base_item_boot": S0._paired_boot_diff_ci(mi_h, bh, I102._det_seed(f"145b|{aname}|{fmt}|total")),
            }
            slp_v = [float(h_arr[i, masks["near_vs_far"]].mean() - h_arr[i, masks["far_vs_near"]].mean()) for i in range(len(SEEDS))]
            b_slp = float(bh[masks["near_vs_far"]].mean() - bh[masks["far_vs_near"]].mean())
            f_rec["surface_slope"] = {
                "slope_seed_t": I102._five_seed_t_ci(slp_v),
                "delta_vs_base_seed_t": I102._five_seed_t_ci([v - b_slp for v in slp_v]),
                "delta_vs_base_item_boot": S0._paired_boot_slope_diff_ci(
                    mi_h[masks["near_vs_far"]], bh[masks["near_vs_far"]],
                    mi_h[masks["far_vs_near"]], bh[masks["far_vs_near"]],
                    I102._det_seed(f"145b|{aname}|{fmt}|slope"),
                ),
            }
            s_rec[fmt] = f_rec
        arm_summaries[aname] = s_rec
        rt = s_rec["arn_raw"]["total"]
        gn = s_rec["per_term_grad_norms"]
        gstr = f"ce/jpl={gn['mean_ratio_ce_over_jpl']:.2f}" if gn else "ref"
        print(
            f"[ITEM145B] {aname:11s} | {gstr:11s} | fro={s_rec['fro']['mean']:.3f} kl_on={s_rec['kl_on']['mean']:.4f} | "
            f"wm_d={s_rec['nll_vs_base']['wm234__all_tokens']['seed_t_ci']['mean']:+.4f} "
            f"fl_d={s_rec['nll_vs_base']['fl295__conclusion_tokens']['seed_t_ci']['mean']:+.4f} | "
            f"raw_tot={rt['acc_seed_t']['mean']:.4f} ({rt['delta_vs_base_item_boot']['obs']:+.4f} {rt['delta_vs_base_item_boot']['ci95']}) | "
            f"SA={s_rec['storyanalogy']['acc_seed_t']['mean']:.4f}",
            flush=True,
        )

    contrasts = {}
    for mtag, _ in MIX_SPECS:
        contrasts[mtag] = {}
        for fmt in ("arn_raw", "arn_chat"):
            m1 = np.stack([e[fmt]["hit"] for e in arm_evals[f"{mtag}_T1"]], axis=0)
            contrasts[mtag][fmt] = {}
            for ref_arm in (f"{mtag}_T1s", "T1_x4", "plain_ce_x4"):
                r_arr = np.stack([e[fmt]["hit"] for e in arm_evals[ref_arm]], axis=0)
                st = I102._five_seed_t_ci([float(m1[i].mean() - r_arr[i].mean()) for i in range(len(SEEDS))])
                bt = S0._paired_boot_diff_ci(m1.mean(axis=0), r_arr.mean(axis=0), I102._det_seed(f"145b|c|{mtag}|{fmt}|{ref_arm}"))
                contrasts[mtag][fmt][f"{mtag}_T1_minus_{ref_arm}_total"] = {
                    "seed_t_ci": st, "item_boot_ci": bt,
                    "both_cis_gt_0": bool(st["sig_gt_0"] and bt["sig_gt_0"]),
                }

    np.savez_compressed(args.out_dir / "item145b_balanced_mixes_hits_local.npz", **hits_cache)
    rep = {
        "status": "COMPLETE",
        "exploratory_only": True,
        "origin_note": "Referee addition 145b (2026-11-30); author may strike.",
        "item": "Item 145b — Balanced Mixed Recipes (CE 0.1 & CE 0.03 + 0.40*JPL on T1 vs T1s, Qwen3-0.6B Chat x4)",
        "sign_convention_nll": "arm_minus_base_cv2_NLL_negative_is_better",
        "zero_arn_text_stored": True,
        "targets_sha256": t_sha,
        "script_sha256": script_sha,
        "base_reference": base_ref,
        "arms": arm_summaries,
        "paired_contrasts_total_arn": contrasts,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
    print(f"[ITEM145B] ALL_DONE out={args.out_json.name} elapsed_s={rep['elapsed_sec']}", flush=True)


if __name__ == "__main__":
    main()
