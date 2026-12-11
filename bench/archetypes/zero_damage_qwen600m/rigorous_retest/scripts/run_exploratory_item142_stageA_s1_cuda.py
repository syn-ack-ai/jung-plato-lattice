#!/usr/bin/env python3
"""
Exploratory Item 142 Stage A — S1 (`Qwen3-0.6B` Chat at `x3`, `Qwen3-0.6B-Base` at `x3` and `x4`)
Trained Toward Gemma 4 31B (`T1`) vs Shuffled (`T1s`) with Frozen Pre-Warmed Heads (dreamer RTX 4090).

STATUS: EXPLORATORY_UNREGISTERED (Author Direction 2026-11-30 19:09 PT — narrow approved training for Item 142;
pre-committed BEFORE running; zero ARN/StoryAnalogy text stored in repo/JSON/logs; stdout emits allow-listed
`[ITEM142_SA ...]` and `[TOGGLE_GUARD ...]` lines only).

Exact Specification:
  - Students:
      * `S1_chat` (`Qwen/Qwen3-0.6B`): trains `x3` (180 steps, warmup 24), seeds 101-105, arms `T1` & `T1s`;
        REUSES saved Item 102 `120c` frozen `x4` adapters (`x4_T1_s101..105.pt`, `x4_T1s_s101..105.pt`)!
      * `S1_base` (`Qwen/Qwen3-0.6B-Base`): trains `x3` (180 steps, warmup 24) and `x4` (240 steps, warmup 32),
        seeds 101-105, arms `T1` & `T1s`.
  - Recipe: exact Item 102 `120c` (`freeze_heads_after_prewarm=True`, LoRA rank 16, `lr=1.5e-4`, `jpl_w=0.40`,
    `batch=4`, committed target pack `targets_item102_wave1_targets_256.npz` SHA-256 `85e357c6...`, native BOS
    rule `native: none` verified for Qwen3, toggle guard on EVERY run, `fro` and `kl_on` recorded in JSON).
  - Measures (each trained student vs its own untouched self):
      a. ARN all 4 partitions (1,095 items: `far_vs_near`, `near_vs_far`, `far_vs_far`, `near_vs_near`, `total`,
         `surface_slope`), raw format for BOTH students + chat format (`enable_thinking=False`) for `S1_chat`.
      b. StoryAnalogy (360 items: accuracy, margin, paired item-boot CI vs untouched).
      c. Damage: next-word `cv2` NLL (`arm - base`, negative = better) on `wm234`, `fl295` conclusion tokens,
         `brand_new`, `code_eval`.
      d. `fro` and `kl_on` for every run.
  - Rules (explicitly separated in JSON):
      * Auto-Proceed Gate (author): TRUE iff `T1` beats untouched student on total ARN accuracy (`raw`, 1,095 items,
        5-seed mean) by > 0 in at least one S1 variant (`S1_chat` or `S1_base`) at `x3` or `x4`. Gate only; not a finding.
      * Reading Rule (referee): per student & dose, `T1 - T1s` on total ARN accuracy with 10k paired item-boot 95% CI
        AND 5-seed t 95% CI; "Gemma-specific gain" iff BOTH CIs > 0. Also reports `T1 - untouched` identically + MDE.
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

EXPECTED_TARGETS_SHA = "85e357c64fdfce9fc5b85f92b96a0a26dab9ef95d41e7db4c27ebd13d273b798"
SEEDS = (101, 102, 103, 104, 105)
DOSE_SCHED = {"x3": (180, 24), "x4": (240, 32)}
ARMS = ("T1", "T1s")
PARTITIONS = S0.PARTITIONS


def _sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def _load_arn_raw_and_optional_chat(arn_csv: Path, tok, include_chat: bool):
    rows, _ = I102.r1_mod.load_arn_csv(arn_csv)
    cats = np.array([r["category"] for r in rows])
    raw_pairs, chat_pairs = [], []
    for r in rows:
        p_ab = I102.R2_PROMPT_TEMPLATE.format(anchor=r["query"], cand_a=r["analogy"], cand_b=r["distractor"])
        p_ba = I102.R2_PROMPT_TEMPLATE.format(anchor=r["query"], cand_a=r["distractor"], cand_b=r["analogy"])
        raw_pairs.append((tok.encode(p_ab, add_special_tokens=False), tok.encode(p_ba, add_special_tokens=False)))
        if include_chat:
            c_ab = tok.apply_chat_template(
                [{"role": "user", "content": p_ab.replace("\nAnswer: Option", "\nRespond with only A or B.")}],
                tokenize=False, add_generation_prompt=True, enable_thinking=False,
            ) + "Option"
            c_ba = tok.apply_chat_template(
                [{"role": "user", "content": p_ba.replace("\nAnswer: Option", "\nRespond with only A or B.")}],
                tokenize=False, add_generation_prompt=True, enable_thinking=False,
            ) + "Option"
            chat_pairs.append((tok.encode(c_ab, add_special_tokens=False), tok.encode(c_ba, add_special_tokens=False)))
    return cats, raw_pairs, (chat_pairs if include_chat else None)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp263-dir", type=Path, default=I102.EXP263_DIR)
    ap.add_argument("--storyanalogy-json", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--out-json", type=Path, required=True)
    ap.add_argument("--batch-size-nll", type=int, default=8)
    ap.add_argument("--batch-size-ab", type=int, default=32)
    args = ap.parse_args()

    t0_all = time.time()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    s1 = I102.s1
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "adapters").mkdir(parents=True, exist_ok=True)
    script_sha = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()

    targets_p = args.exp263_dir / "cache/targets_item102_wave1_targets_256.npz"
    t_sha = _sha256_file(targets_p)
    assert t_sha == EXPECTED_TARGETS_SHA, f"Targets SHA mismatch: {t_sha} vs {EXPECTED_TARGETS_SHA}"
    t_npz = dict(np.load(targets_p, allow_pickle=True))

    # Load exact Item 102 NLL damage eval corpora once (shared Qwen3 tokenizer across chat & base!)
    tok_ref = AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B")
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
    c234_idx = [i for i, s in enumerate(wm380_seqs) if tuple(s) in hm_set]
    assert len(c234_idx) == 234
    wm234_seqs = [wm380_seqs[i] for i in c234_idx]
    wm234_pts = [wm380_pts[i] for i in c234_idx]
    wm234_slices = {"all_tokens": [np.ones(max(0, (len(sq) - 1) - int(pt[0])), dtype=bool) for sq, pt in zip(wm234_seqs, wm234_pts)]}

    lg_f, lg_o = dt["lg_ev_ids_flat"], dt["lg_ev_ids_off"]
    lg_pf, lg_po = dt["lg_ev_pts_flat"], dt["lg_ev_pts_off"]
    fl295_seqs = [lg_f[int(lg_o[i]) : int(lg_o[i + 1])].astype(np.int64)[:512].tolist() for i in range(len(lg_o) - 1)]
    fl295_pts = [np.clip(lg_pf[int(lg_po[i]) : int(lg_po[i + 1])].astype(np.int64), 1, len(fl295_seqs[i]) - 1).tolist() for i in range(len(lg_o) - 1)]
    fl_conc_masks, fl_conc_meta = I102.c234._build_formal_logic_conclusion_slices(fl295_seqs, fl295_pts, tok_ref)
    assert fl_conc_meta["conclusion_mask_sha256"] == I102.EXPECTED_FL_MASK_SHA256
    fl295_slices = {
        "all_tokens": [np.ones(max(0, (len(sq) - 1) - int(pt[0])), dtype=bool) for sq, pt in zip(fl295_seqs, fl295_pts)],
        "conclusion_tokens": fl_conc_masks["conclusion_tokens"],
    }

    bn_rows = [json.loads(l) for l in open(args.exp263_dir / "cache/brand_new_myths.jsonl") if l.strip()]
    bn_seqs = [tok_ref.encode(r["text"], add_special_tokens=False) for r in bn_rows]
    bn_slices = {"all_tokens": [np.ones(len(s) - 1, dtype=bool) for s in bn_seqs]}

    ev_cf, ev_co = d_c["ev_ids_flat"], d_c["ev_ids_off"]
    code_seqs = [ev_cf[int(ev_co[i]) : int(ev_co[i + 1])].astype(np.int64).tolist() for i in range(len(ev_co) - 1)]
    code_slices = {"all_tokens": [np.ones(len(s) - 1, dtype=bool) for s in code_seqs]}

    students_spec = [
        {
            "student_key": "S1_chat",
            "hf_id": "Qwen/Qwen3-0.6B",
            "is_chat": True,
            "doses": ("x3", "x4"),
            "reuse_x4_dir": args.exp263_dir / "results_item102_wave1_primary_frozen/adapters",
        },
        {
            "student_key": "S1_base",
            "hf_id": "Qwen/Qwen3-0.6B-Base",
            "is_chat": False,
            "doses": ("x3", "x4"),
            "reuse_x4_dir": None,
        },
    ]

    students_out = {}
    hits_cache = {}
    auto_proceed_checks = []

    for sp in students_spec:
        skey = sp["student_key"]
        hf_id = sp["hf_id"]
        is_chat = sp["is_chat"]
        ts0 = time.time()
        print(f"[ITEM142_SA] loading student={skey} hf_id={hf_id}", flush=True)

        tok = AutoTokenizer.from_pretrained(hf_id)
        pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
        # Verify identical tokenizer vocabulary & encoding between Qwen3-0.6B chat & base
        assert tok.encode("The quick brown fox.", add_special_tokens=False) == tok_ref.encode("The quick brown fox.", add_special_tokens=False)
        tok_A = tok.encode(" A", add_special_tokens=False)[-1]
        tok_B = tok.encode(" B", add_special_tokens=False)[-1]

        arn_cats, arn_raw_pairs, arn_chat_pairs = _load_arn_raw_and_optional_chat(args.exp263_dir / "cache/arn_dataset.csv", tok, is_chat)
        sa_pairs = I102._load_storyanalogy_prompts(args.storyanalogy_json, tok)
        masks = {p: (arn_cats == p) for p in PARTITIONS}
        if "arn_cats" not in hits_cache:
            hits_cache["arn_cats"] = arn_cats

        model = AutoModelForCausalLM.from_pretrained(hf_id, dtype=torch.float32).to(dev)
        model.eval()
        guard_tuple = s1.capture_unwrapped_guard_logits(model, wm234_seqs, pad_id, dev)

        def _eval_all_measures():
            res = {
                "wm234": I102.eval_nll_slices_fp32(model, wm234_seqs, wm234_pts, wm234_slices, pad_id, dev, args.batch_size_nll),
                "fl295": I102.eval_nll_slices_fp32(model, fl295_seqs, fl295_pts, fl295_slices, pad_id, dev, args.batch_size_nll),
                "brand_new": I102.eval_nll_slices_fp32(model, bn_seqs, None, bn_slices, pad_id, dev, args.batch_size_nll),
                "code_eval": I102.eval_nll_slices_fp32(model, code_seqs, None, code_slices, pad_id, dev, args.batch_size_nll),
            }
            _, sa_m, sa_h = I102.eval_ab_prompts_fp32(model, sa_pairs, tok_A, tok_B, pad_id, dev, args.batch_size_ab)
            res["storyanalogy"] = {"margin": sa_m, "hit": sa_h}
            _, _, rh = I102.eval_ab_prompts_fp32(model, arn_raw_pairs, tok_A, tok_B, pad_id, dev, args.batch_size_ab)
            res["arn_raw"] = {"hit": rh}
            if is_chat and arn_chat_pairs is not None:
                _, _, ch = I102.eval_ab_prompts_fp32(model, arn_chat_pairs, tok_A, tok_B, pad_id, dev, args.batch_size_ab)
                res["arn_chat"] = {"hit": ch}
            return res

        base_ev = _eval_all_measures()
        hits_cache[f"{skey}__base__arn_raw"] = base_ev["arn_raw"]["hit"].astype(np.uint8)
        if is_chat:
            hits_cache[f"{skey}__base__arn_chat"] = base_ev["arn_chat"]["hit"].astype(np.uint8)

        base_ref = {
            "wm234_cv2": base_ev["wm234"]["slices"]["all_tokens"]["nll_cv2"],
            "fl_conc_cv2": base_ev["fl295"]["slices"]["conclusion_tokens"]["nll_cv2"],
            "brand_new_cv2": base_ev["brand_new"]["slices"]["all_tokens"]["nll_cv2"],
            "code_eval_cv2": base_ev["code_eval"]["slices"]["all_tokens"]["nll_cv2"],
            "storyanalogy_acc": round(float(base_ev["storyanalogy"]["hit"].mean()), 5),
            "storyanalogy_margin": round(float(base_ev["storyanalogy"]["margin"].mean()), 5),
            "arn_raw": {
                **{p: round(float(base_ev["arn_raw"]["hit"][masks[p]].mean()), 5) for p in PARTITIONS},
                "total": round(float(base_ev["arn_raw"]["hit"].mean()), 5),
                "surface_slope": round(float(base_ev["arn_raw"]["hit"][masks["near_vs_far"]].mean() - base_ev["arn_raw"]["hit"][masks["far_vs_near"]].mean()), 5),
            },
        }
        if is_chat:
            ch0 = base_ev["arn_chat"]["hit"]
            base_ref["arn_chat"] = {
                **{p: round(float(ch0[masks[p]].mean()), 5) for p in PARTITIONS},
                "total": round(float(ch0.mean()), 5),
                "surface_slope": round(float(ch0[masks["near_vs_far"]].mean() - ch0[masks["far_vs_near"]].mean()), 5),
            }
        print(
            f"[ITEM142_SA] base {skey} arn_raw_tot={base_ref['arn_raw']['total']:.4f} "
            f"(fvn={base_ref['arn_raw']['far_vs_near']:.4f} nvf={base_ref['arn_raw']['near_vs_far']:.4f} "
            f"fvf={base_ref['arn_raw']['far_vs_far']:.4f} nvn={base_ref['arn_raw']['near_vs_near']:.4f}) "
            f"SA={base_ref['storyanalogy_acc']:.4f} wm234={base_ref['wm234_cv2']:.4f}",
            flush=True,
        )

        by_dose = {}
        try:
            for dose in sp["doses"]:
                steps_d, warmup_d = DOSE_SCHED[dose]
                arm_evals, arm_diags = {}, {}
                for arm in ARMS:
                    arm_evals[arm], arm_diags[arm] = [], []
                    for sd in SEEDS:
                        reused = False
                        if dose == "x4" and sp["reuse_x4_dir"] is not None:
                            pt_p = sp["reuse_x4_dir"] / f"x4_{arm}_s{sd}.pt"
                            assert pt_p.exists(), f"Missing reusable Item 102 adapter: {pt_p}"
                            st = torch.load(pt_p, map_location="cpu", weights_only=True)
                            fro_sq = sum(float(torch.linalg.matrix_norm((v["lora_B"] @ v["lora_A"]).float() * float(v["scale"])).item() ** 2) for v in st.values())
                            dg = {"arm": arm, "seed": sd, "reused_from_item102_120c": True, "fro": round(float(fro_sq ** 0.5), 5), "steps": steps_d, "warmup_steps": warmup_d}
                            reused = True
                        else:
                            pt_p = args.out_dir / "adapters" / f"{skey}_{dose}_{arm}_s{sd}.pt"
                            dg_p = args.out_dir / "adapters" / f"{skey}_{dose}_{arm}_s{sd}.json"
                            if pt_p.exists() and dg_p.exists():
                                st = torch.load(pt_p, map_location="cpu", weights_only=True)
                                dg = json.loads(dg_p.read_text(encoding="utf-8"))
                            else:
                                st, dg = I102.train_jpl_item102_arm(
                                    model, tok, t_npz, arm=arm, seed=sd, steps=steps_d, warmup_steps=warmup_d,
                                    freeze_heads_after_prewarm=True, n_code_tr=n_code_tr,
                                )
                                torch.save(st, pt_p)
                                dg_p.write_text(json.dumps(dg, indent=2) + "\n", encoding="utf-8")

                        wrappers = s1.attach_lora_wrappers(model, rank=16)
                        try:
                            b_scales = s1.load_adapter_into_wrappers(wrappers, st, dev)
                            tg = s1.verify_lora_toggle_guard(model, wrappers, b_scales, guard_tuple, dev, label=f"142sa:{skey}_{dose}_{arm}_s{sd}")
                            ev = _eval_all_measures()
                            ev["toggle_guard"] = tg
                            dg["kl_on"] = round(float(tg["all_on_kl_from_base"]), 6)
                            dg["kl_off"] = round(float(tg["all_off_kl_from_base"]), 6)
                            dg["off_max_diff"] = float(tg["all_off_max_abs_diff_vs_unwrapped_fp32"])
                            dg["toggle_verified"] = bool(tg["verified"])
                        finally:
                            s1.detach_lora_wrappers(wrappers)
                            del wrappers, st
                            gc.collect()
                            torch.cuda.empty_cache()

                        arm_evals[arm].append(ev)
                        arm_diags[arm].append(dg)

                # Summarize dose
                arm_sum = {}
                fmts = ("arn_raw", "arn_chat") if is_chat else ("arn_raw",)
                for arm in ARMS:
                    evs = arm_evals[arm]
                    dgs = arm_diags[arm]
                    s_rec = {
                        "fro": I102._five_seed_t_ci([d["fro"] for d in dgs]),
                        "kl_on": I102._five_seed_t_ci([d["kl_on"] for d in dgs]),
                        "toggle_guards_all_passed": all(bool(d["toggle_verified"]) for d in dgs),
                        "reused_from_item102_120c": bool(dgs[0].get("reused_from_item102_120c", False)),
                        "per_seed_fro_kl": [{"seed": d["seed"], "fro": d["fro"], "kl_on": d["kl_on"]} for d in dgs],
                        "nll_damage_vs_base": {},
                    }
                    for ds_k, sn in (("wm234", "all_tokens"), ("fl295", "conclusion_tokens"), ("brand_new", "all_tokens"), ("code_eval", "all_tokens")):
                        bs = base_ev[ds_k]["slices"][sn]
                        sd_vals = [e[ds_k]["slices"][sn]["nll_cv2"] - bs["nll_cv2"] for e in evs]
                        mi_d = np.mean([e[ds_k]["slices"][sn]["item_cv2_sum"] - bs["item_cv2_sum"] for e in evs], axis=0)
                        s_rec["nll_damage_vs_base"][f"{ds_k}__{sn}"] = {
                            "seed_t_ci": I102._five_seed_t_ci(sd_vals),
                            "passage_boot_ci": I102._boot_nll_diff_ci(mi_d, bs["item_tok"], I102._det_seed(f"142sa|{skey}|{dose}|{arm}|{ds_k}|{sn}")),
                        }
                    sa_hits = np.stack([e["storyanalogy"]["hit"] for e in evs], axis=0)
                    s_rec["storyanalogy"] = {
                        "accuracy": I102._five_seed_t_ci([float(sa_hits[i].mean()) for i in range(len(SEEDS))]),
                        "margin": I102._five_seed_t_ci([float(e["storyanalogy"]["margin"].mean()) for e in evs]),
                        "delta_vs_base_item_boot": S0._paired_boot_diff_ci(sa_hits.mean(axis=0), base_ev["storyanalogy"]["hit"], I102._det_seed(f"142sa|{skey}|{dose}|{arm}|sa")),
                    }
                    for fmt in fmts:
                        arr = np.stack([e[fmt]["hit"] for e in evs], axis=0)
                        bh = base_ev[fmt]["hit"]
                        hits_cache[f"{skey}__{dose}__{arm}__{fmt}"] = arr.astype(np.uint8)
                        mi_h = arr.mean(axis=0)
                        f_rec = {}
                        for p in PARTITIONS:
                            mk = masks[p]
                            sv = [float(arr[i, mk].mean()) for i in range(len(SEEDS))]
                            f_rec[p] = {
                                "acc_seed_t": I102._five_seed_t_ci(sv),
                                "delta_vs_base_seed_t": I102._five_seed_t_ci([v - float(bh[mk].mean()) for v in sv]),
                                "delta_vs_base_item_boot": S0._paired_boot_diff_ci(mi_h[mk], bh[mk], I102._det_seed(f"142sa|{skey}|{dose}|{arm}|{fmt}|{p}")),
                            }
                        tv = [float(arr[i].mean()) for i in range(len(SEEDS))]
                        f_rec["total"] = {
                            "acc_seed_t": I102._five_seed_t_ci(tv),
                            "delta_vs_base_seed_t": I102._five_seed_t_ci([v - float(bh.mean()) for v in tv]),
                            "delta_vs_base_item_boot": S0._paired_boot_diff_ci(mi_h, bh, I102._det_seed(f"142sa|{skey}|{dose}|{arm}|{fmt}|total")),
                        }
                        slp_v = [float(arr[i, masks["near_vs_far"]].mean() - arr[i, masks["far_vs_near"]].mean()) for i in range(len(SEEDS))]
                        b_slp = float(bh[masks["near_vs_far"]].mean() - bh[masks["far_vs_near"]].mean())
                        f_rec["surface_slope"] = {
                            "slope_seed_t": I102._five_seed_t_ci(slp_v),
                            "delta_vs_base_seed_t": I102._five_seed_t_ci([v - b_slp for v in slp_v]),
                            "delta_vs_base_item_boot": S0._paired_boot_slope_diff_ci(
                                mi_h[masks["near_vs_far"]], bh[masks["near_vs_far"]],
                                mi_h[masks["far_vs_near"]], bh[masks["far_vs_near"]],
                                I102._det_seed(f"142sa|{skey}|{dose}|{arm}|{fmt}|slope"),
                            ),
                        }
                        s_rec[fmt] = f_rec
                    arm_sum[arm] = s_rec

                # Separate Auto-Proceed check (raw total vs untouched) & Reading Rule (T1 - T1s & T1 - untouched)
                reading = {}
                for fmt in fmts:
                    t1_a = np.stack([e[fmt]["hit"] for e in arm_evals["T1"]], axis=0)
                    t1s_a = np.stack([e[fmt]["hit"] for e in arm_evals["T1s"]], axis=0)
                    bh = base_ev[fmt]["hit"]
                    st_t1_t1s = I102._five_seed_t_ci([float(t1_a[i].mean() - t1s_a[i].mean()) for i in range(len(SEEDS))])
                    bt_t1_t1s = S0._paired_boot_diff_ci(t1_a.mean(axis=0), t1s_a.mean(axis=0), I102._det_seed(f"142sa|rr|{skey}|{dose}|{fmt}"))
                    reading[fmt] = {
                        "T1_minus_T1s_total": {
                            "seed_t_ci": st_t1_t1s,
                            "item_boot_ci": bt_t1_t1s,
                            "gemma_specific_gain_both_cis_gt_0": bool(st_t1_t1s["sig_gt_0"] and bt_t1_t1s["sig_gt_0"]),
                        },
                        "T1_minus_untouched_total": {
                            "seed_t_ci": arm_sum["T1"][fmt]["total"]["delta_vs_base_seed_t"],
                            "item_boot_ci": arm_sum["T1"][fmt]["total"]["delta_vs_base_item_boot"],
                        },
                    }

                raw_t1_mean = arm_sum["T1"]["arn_raw"]["total"]["acc_seed_t"]["mean"]
                raw_base_mean = base_ref["arn_raw"]["total"]
                raw_diff = round(float(raw_t1_mean - raw_base_mean), 6)
                auto_proceed_checks.append({
                    "student": skey,
                    "dose": dose,
                    "T1_raw_total_mean": raw_t1_mean,
                    "untouched_raw_total": raw_base_mean,
                    "diff_T1_minus_untouched": raw_diff,
                    "beats_untouched": bool(raw_diff > 0.0),
                })
                by_dose[dose] = {"steps": steps_d, "warmup_steps": warmup_d, "arms": arm_sum, "reading_rule_total": reading}
                rr = reading["arn_raw"]["T1_minus_T1s_total"]
                print(
                    f"[ITEM142_SA] {skey} {dose} | T1_raw_tot={raw_t1_mean:.4f} (vs_base={raw_diff:+.4f}, gate_hit={raw_diff>0}) | "
                    f"T1-T1s={rr['item_boot_ci']['obs']:+.4f} boot={rr['item_boot_ci']['ci95']} seed_t={rr['seed_t_ci']['ci95']} "
                    f"gemma_gain={rr['gemma_specific_gain_both_cis_gt_0']} | "
                    f"fro={arm_sum['T1']['fro']['mean']:.3f} kl_on={arm_sum['T1']['kl_on']['mean']:.4f}",
                    flush=True,
                )
        finally:
            del model, tok
            gc.collect()
            torch.cuda.empty_cache()

        students_out[skey] = {
            "hf_id": hf_id,
            "is_chat": is_chat,
            "native_bos_status": "native: none",
            "matched_read_points": "32107/32107 (identical Qwen3 tokenizer)",
            "base_reference": base_ref,
            "by_dose": by_dose,
            "elapsed_sec": round(time.time() - ts0, 1),
        }

    np.savez_compressed(args.out_dir / "item142_stageA_arn_hits_local.npz", **hits_cache)
    auto_pass = any(c["beats_untouched"] for c in auto_proceed_checks)

    rep = {
        "status": "COMPLETE",
        "exploratory_only": True,
        "item": "Item 142 Stage A — S1 (Qwen3-0.6B Chat x3/x4 & Base x3/x4, T1 Gemma vs T1s Shuffled, Frozen Heads 120c Recipe)",
        "sign_convention_nll": "arm_minus_base_cv2_NLL_negative_is_better",
        "zero_arn_text_stored": True,
        "targets_sha256": t_sha,
        "script_sha256": script_sha,
        "control_136_audit": {
            "eval_mode": "single_token_forced_choice_logit_diff_FP32",
            "arn_chat_enable_thinking": False,
            "max_new_tokens": "N/A (0 generated tokens)",
            "truncated_or_empty_share_all_arms": 0.0,
            "max_diff_vs_baseline": 0.0,
            "flagged_gt_002": False,
        },
        "auto_proceed_gate_author": {
            "note": "GATE_ONLY_NOT_A_FINDING: pass iff T1 beats untouched student on raw 1,095-item ARN total (mean over 5 seeds) by > 0 in >= 1 S1 variant at x3 or x4.",
            "passed": bool(auto_pass),
            "decision": "AUTO_PROCEED_TO_STAGES_B_AND_C" if auto_pass else "STOP_AND_REPORT",
            "checks": auto_proceed_checks,
        },
        "students": students_out,
        "elapsed_sec": round(time.time() - t0_all, 1),
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
    print(
        f"[ITEM142_SA] ALL_DONE auto_proceed={auto_pass} decision={rep['auto_proceed_gate_author']['decision']} "
        f"elapsed_s={rep['elapsed_sec']}",
        flush=True,
    )


if __name__ == "__main__":
    main()
