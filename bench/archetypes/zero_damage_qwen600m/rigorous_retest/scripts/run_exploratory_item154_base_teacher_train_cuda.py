#!/usr/bin/env python3
"""
Exploratory Item 154 (Author Reorientation Direction Section C.2–C.3, 2026-11-30 22:35 PT) —
Base-Teacher Training (`T1b`, `T1bs`, `C0b`, `C0bs`) into `Qwen3-0.6B-Base` and `Qwen3-0.6B` Chat at `x4`.

STATUS: EXPLORATORY_UNREGISTERED (TRAINING APPROVED BY THE AUTHOR FOR THESE ARMS ONLY — Section C.2;
pre-committed BEFORE running; zero ARN/StoryAnalogy text stored in repo/JSON/logs; stdout emits allow-listed
`[ITEM154 ...]` and `[TOGGLE_GUARD ...]` lines only).

Exact Specification (Section C.2–C.3):
  - Targets: `T1b` (base Gemma-4-31B), `T1bs` (shuffled twin), `C0b` (base-teacher consensus), `C0bs`
    (shuffled twin) from Item 153 `targets_item153_base_teachers_256.npz` (exact Item 102 `k=256` common frame).
  - Students: `S1_base` (`Qwen/Qwen3-0.6B-Base`) and `S1_chat` (`Qwen/Qwen3-0.6B`).
  - Recipe: exact Item 102 `120c` (`x4` = 240 steps, warmup 32, seeds `101..105`, frozen pre-warmed heads,
    LoRA rank 16 `o_proj`/`down_proj` layers `2-27`, `lr=1.5e-4`, `jpl_w=0.40`, `batch=4`, toggle guard on EVERY run).
  - Measures (identical to Item 142 Stage A, PLUS `fro`, `kl_on`, and `rsa58` Item 58 similarity):
      a. ARN all 4 partitions + total + surface_slope (raw for both students; chat format also for `S1_chat`)
      b. StoryAnalogy (360 items: acc & margin)
      c. Damage: next-word `cv2` NLL (`arm - base`, negative = better) on `wm234`, `fl295` conclusion, `brand_new`, `code_eval`
      d. `fro` and `kl_on` (`all_on_kl_from_base`) on every adapter
      e. `rsa58` (Item 58 full-width type-mean-removed partial Spearman RSA on `wm380_ev` & `lg295_ev` at `d30/50/70/85`)
  - Side-by-side comparison vs `T1 x4` & `C0 x4` and pre-stated C.3 predictions:
      (i)   T1b costs less next-word loss than T1 at x4;
      (ii)  C0b does at least as well as C0 on wm234;
      (iii) whether T1b keeps the ARN edge depends on Item 151 (Section B).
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
import run_exploratory_item142_stageA_s1_cuda as SA

SEEDS = (101, 102, 103, 104, 105)
STEPS_X4, WARMUP_X4 = 240, 32
ARMS_154 = ("T1b", "T1bs", "C0b", "C0bs")
PARTITIONS = S0.PARTITIONS


def _sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def _make_base_arm_proxy_npz(t153_npz: dict, arm: str) -> tuple[dict, str]:
    """Map T1b/T1bs -> T1/T1s and C0b/C0bs -> C0/C0s so I102.train_jpl_item102_arm runs identically."""
    proxy = {
        "tr_ids_flat": t153_npz["tr_ids_flat"],
        "tr_ids_off": t153_npz["tr_ids_off"],
        "tr_pts_flat": t153_npz["tr_pts_flat"],
        "tr_pts_off": t153_npz["tr_pts_off"],
    }
    if arm in ("T1b", "T1bs"):
        for d in I102.DEPTHS:
            proxy[f"T1_gemma_{d}_tr"] = t153_npz[f"T1b_{d}_tr"]
        return proxy, ("T1" if arm == "T1b" else "T1s")
    elif arm in ("C0b", "C0bs"):
        for d in I102.DEPTHS:
            proxy[f"C0_{d}_tr"] = t153_npz[f"C0b_{d}_tr"]
        return proxy, ("C0" if arm == "C0b" else "C0s")
    raise ValueError(f"Unknown arm: {arm}")


def _load_rsa_ds(rsa_npz_path: Path, wm380_seqs, wm380_pts, fl295_seqs, fl295_pts) -> dict:
    from scipy.stats import rankdata
    d_r = np.load(rsa_npz_path, allow_pickle=True)
    out = {}
    for key, seqs, pts_l in (("wm", wm380_seqs, wm380_pts), ("lg", fl295_seqs, fl295_pts)):
        pids = d_r[f"{key}__pids"]
        tkeys = d_r[f"{key}__type_keys"]
        T_tf = d_r[f"{key}__T_tfidf"].astype(np.float64)
        n = len(pids)
        wi_i, wi_j = np.where((pids[:, None] == pids[None, :]) & (np.arange(n)[:, None] < np.arange(n)[None, :]))
        ac_i, ac_j = np.where((pids[:, None] != pids[None, :]) & (np.arange(n)[:, None] < np.arange(n)[None, :]))
        rng = np.random.default_rng(5800 + (0 if key == "wm" else 1))
        if len(ac_i) > 20000:
            sel = rng.choice(len(ac_i), size=20000, replace=False)
            ac_i, ac_j = ac_i[sel], ac_j[sel]
        z_wi = rankdata(T_tf[wi_i, wi_j]).astype(np.float64); z_wi = (z_wi - z_wi.mean()) / max(1e-12, z_wi.std())
        z_ac = rankdata(T_tf[ac_i, ac_j]).astype(np.float64); z_ac = (z_ac - z_ac.mean()) / max(1e-12, z_ac.std())
        ref_ranks = {}
        for dep in I102.DEPTHS:
            ref_ranks[dep] = {}
            for rname, rkey in (("gemma4_31b", "S_gemma"), ("teacher_avg5", "S_teacher_avg5")):
                S_ref = d_r[f"{key}__d{dep}__{rkey}"].astype(np.float64)
                rw = rankdata(S_ref[wi_i, wi_j]).astype(np.float64); rw = (rw - rw.mean()) / max(1e-12, rw.std())
                ra = rankdata(S_ref[ac_i, ac_j]).astype(np.float64); ra = (ra - ra.mean()) / max(1e-12, ra.std())
                ref_ranks[dep][rname] = (rw, ra)
        out[key] = {
            "seqs": seqs, "pts_l": pts_l, "type_keys": tkeys,
            "wi_i": wi_i, "wi_j": wi_j, "ac_i": ac_i, "ac_j": ac_j,
            "z_wi": z_wi, "z_ac": z_ac, "ref_ranks": ref_ranks,
        }
    return out


def _agg_rsa_5seeds(rsa_list: list[dict]) -> dict:
    out = {}
    for ds_key in rsa_list[0]:
        out[ds_key] = {}
        for dk in rsa_list[0][ds_key]:
            out[ds_key][dk] = {}
            for ref in rsa_list[0][ds_key][dk]:
                out[ds_key][dk][ref] = {
                    m: round(float(np.mean([r[ds_key][dk][ref][m] for r in rsa_list])), 5)
                    for m in ("within_raw", "within_partial", "across_raw", "across_partial")
                }
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp263-dir", type=Path, default=I102.EXP263_DIR)
    ap.add_argument("--item153-targets-npz", type=Path, required=True)
    ap.add_argument("--storyanalogy-json", type=Path, required=True)
    ap.add_argument("--rsa-targets-npz", type=Path, default=None, help="eval_item102_rsa_targets.npz")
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
    script_sha = _sha256_file(Path(__file__))
    t153_sha = _sha256_file(args.item153_targets_npz)
    t153_npz = dict(np.load(args.item153_targets_npz, allow_pickle=True))

    rsa_p = args.rsa_targets_npz or (args.exp263_dir / "cache/eval_item102_rsa_targets.npz")
    rsa_sha = _sha256_file(rsa_p) if rsa_p.exists() else None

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

    rsa_ds = _load_rsa_ds(rsa_p, wm380_seqs, wm380_pts, fl295_seqs, fl295_pts) if rsa_p.exists() else None

    students_spec = [
        ("S1_base", "Qwen/Qwen3-0.6B-Base", False),
        ("S1_chat", "Qwen/Qwen3-0.6B", True),
    ]
    students_out = {}

    for skey, hf_id, is_chat in students_spec:
        ts0 = time.time()
        print(f"[ITEM154] loading student={skey} hf_id={hf_id}", flush=True)
        tok = AutoTokenizer.from_pretrained(hf_id)
        pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
        tok_A = tok.encode(" A", add_special_tokens=False)[-1]
        tok_B = tok.encode(" B", add_special_tokens=False)[-1]

        arn_cats, arn_raw_pairs, arn_chat_pairs = SA._load_arn_raw_and_optional_chat(args.exp263_dir / "cache/arn_dataset.csv", tok, is_chat)
        sa_pairs = I102._load_storyanalogy_prompts(args.storyanalogy_json, tok)
        masks = {p: (arn_cats == p) for p in PARTITIONS}

        model = AutoModelForCausalLM.from_pretrained(hf_id, dtype=torch.float32).to(dev)
        model.eval()
        guard_tuple = s1.capture_unwrapped_guard_logits(model, wm234_seqs, pad_id, dev)

        def _eval_all():
            res = {
                "wm234": I102.eval_nll_slices_fp32(model, wm234_seqs, wm234_pts, wm234_slices, pad_id, dev, args.batch_size_nll),
                "fl295": I102.eval_nll_slices_fp32(model, fl295_seqs, fl295_pts, fl295_slices, pad_id, dev, args.batch_size_nll),
                "brand_new": I102.eval_nll_slices_fp32(model, bn_seqs, None, bn_slices, pad_id, dev, args.batch_size_nll),
                "code_eval": I102.eval_nll_slices_fp32(model, code_seqs, None, code_slices, pad_id, dev, args.batch_size_nll),
                "rsa58": (I102.eval_item58_rsa_one_model(model, rsa_ds, pad_id, dev, args.batch_size_nll) if rsa_ds is not None else None),
            }
            _, sa_m, sa_h = I102.eval_ab_prompts_fp32(model, sa_pairs, tok_A, tok_B, pad_id, dev, args.batch_size_ab)
            res["storyanalogy"] = {"margin": sa_m, "hit": sa_h}
            _, _, rh = I102.eval_ab_prompts_fp32(model, arn_raw_pairs, tok_A, tok_B, pad_id, dev, args.batch_size_ab)
            res["arn_raw"] = {"hit": rh}
            if is_chat and arn_chat_pairs is not None:
                _, _, ch = I102.eval_ab_prompts_fp32(model, arn_chat_pairs, tok_A, tok_B, pad_id, dev, args.batch_size_ab)
                res["arn_chat"] = {"hit": ch}
            return res

        base_ev = _eval_all()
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
            "rsa58": base_ev["rsa58"],
        }
        if is_chat:
            ch0 = base_ev["arn_chat"]["hit"]
            base_ref["arn_chat"] = {
                **{p: round(float(ch0[masks[p]].mean()), 5) for p in PARTITIONS},
                "total": round(float(ch0.mean()), 5),
                "surface_slope": round(float(ch0[masks["near_vs_far"]].mean() - ch0[masks["far_vs_near"]].mean()), 5),
            }

        arm_evals, arm_diags = {}, {}
        try:
            for arm in ARMS_154:
                arm_evals[arm], arm_diags[arm] = [], []
                proxy_npz, proxy_arm = _make_base_arm_proxy_npz(t153_npz, arm)
                for sd in SEEDS:
                    ad_p = args.out_dir / "adapters" / f"{skey}_x4_{arm}_s{sd}.pt"
                    if ad_p.exists():
                        ck = torch.load(ad_p, map_location="cpu", weights_only=False)
                        state = ck["adapter_state"] if isinstance(ck, dict) and "adapter_state" in ck else ck
                        diag = ck.get("diag", {"arm": arm, "seed": sd, "resumed": True}) if isinstance(ck, dict) else {"arm": arm, "seed": sd, "resumed": True}
                    else:
                        state, diag = I102.train_jpl_item102_arm(
                            model, tok, proxy_npz, proxy_arm, sd, STEPS_X4, WARMUP_X4,
                            freeze_heads_after_prewarm=True, n_code_tr=n_code_tr,
                        )
                        diag["arm"] = arm
                        torch.save({"adapter_state": state, "diag": diag}, ad_p)

                    wrappers = s1.attach_lora_wrappers(model, rank=16)
                    try:
                        b_scales = s1.load_adapter_into_wrappers(wrappers, state, dev)
                        tg = s1.verify_lora_toggle_guard(model, wrappers, b_scales, guard_tuple, wm234_seqs, pad_id, dev, f"154:{skey}_{arm}_s{sd}")
                        diag["kl_on"] = round(float(tg["all_on_kl_from_base"]), 6)
                        diag["kl_off"] = round(float(tg["all_off_kl_from_base"]), 8)
                        diag["off_max_diff"] = float(tg["all_off_max_abs_diff_vs_unwrapped_fp32"])
                        if "fro" not in diag:
                            fro_sq = sum(float(torch.linalg.matrix_norm((v["lora_B"].float() @ v["lora_A"].float()) * float(v["scale"])).item() ** 2) for v in state.values())
                            diag["fro"] = round(float(np.sqrt(fro_sq)), 5)
                        s1.set_lora_scales(wrappers, b_scales)
                        ev_r = _eval_all()
                    finally:
                        s1.detach_lora_wrappers(wrappers)
                    arm_evals[arm].append(ev_r)
                    arm_diags[arm].append(diag)

            def _summarize_arm(arm):
                evs = arm_evals[arm]
                dgs = arm_diags[arm]
                def _nll_vs_base(k, sl):
                    b_sl = base_ev[k]["slices"][sl]
                    diffs_s = [e[k]["slices"][sl]["nll_cv2"] - b_sl["nll_cv2"] for e in evs]
                    it_d = np.mean([e[k]["slices"][sl]["item_cv2_sum"] - b_sl["item_cv2_sum"] for e in evs], axis=0)
                    bt = I102._paired_passage_boot_nll(it_d, b_sl["item_tok"], I102._det_seed(f"154|{skey}|{arm}|{k}|{sl}"))
                    return {"delta_cv2_5seed_mean": round(float(np.mean(diffs_s)), 6), "seed_t_ci95": I102._five_seed_t_ci(diffs_s), "passage_boot": bt}

                raw_h_mat = np.stack([e["arn_raw"]["hit"] for e in evs], axis=0)
                raw_h_mean = raw_h_mat.mean(axis=0)
                base_rh = base_ev["arn_raw"]["hit"]
                arn_raw_out = {}
                for p in PARTITIONS:
                    mk = masks[p]
                    arn_raw_out[p] = {
                        "acc": round(float(raw_h_mean[mk].mean()), 5),
                        "vs_base": S0._paired_item_boot_ci(raw_h_mean[mk], base_rh[mk], I102._det_seed(f"154|{skey}|{arm}|raw|{p}")),
                    }
                tot_ds = [float(raw_h_mat[i].mean() - base_rh.mean()) for i in range(len(SEEDS))]
                arn_raw_out["total"] = {
                    "acc": round(float(raw_h_mean.mean()), 5),
                    "vs_base_item_boot": S0._paired_item_boot_ci(raw_h_mean, base_rh, I102._det_seed(f"154|{skey}|{arm}|raw|tot")),
                    "vs_base_seed_t": I102._five_seed_t_ci(tot_ds),
                }
                arn_raw_out["surface_slope"] = round(float(raw_h_mean[masks["near_vs_far"]].mean() - raw_h_mean[masks["far_vs_near"]].mean()), 5)

                sa_h_mean = np.mean([e["storyanalogy"]["hit"] for e in evs], axis=0)
                sa_m_mean = np.mean([e["storyanalogy"]["margin"] for e in evs], axis=0)

                out_a = {
                    "fro_mean": round(float(np.mean([d["fro"] for d in dgs])), 5),
                    "kl_on_mean": round(float(np.mean([d["kl_on"] for d in dgs])), 6),
                    "per_seed_diag": dgs,
                    "nll_vs_base": {
                        "wm234": _nll_vs_base("wm234", "all_tokens"),
                        "fl295_conclusion": _nll_vs_base("fl295", "conclusion_tokens"),
                        "brand_new": _nll_vs_base("brand_new", "all_tokens"),
                        "code_eval": _nll_vs_base("code_eval", "all_tokens"),
                    },
                    "storyanalogy": {
                        "acc": round(float(sa_h_mean.mean()), 5),
                        "margin": round(float(sa_m_mean.mean()), 5),
                        "acc_vs_base_boot": S0._paired_item_boot_ci(sa_h_mean, base_ev["storyanalogy"]["hit"], I102._det_seed(f"154|{skey}|{arm}|sa")),
                    },
                    "arn_raw": arn_raw_out,
                    "rsa58_mean": (_agg_rsa_5seeds([e["rsa58"] for e in evs]) if rsa_ds is not None else None),
                }
                if is_chat:
                    ch_mat = np.stack([e["arn_chat"]["hit"] for e in evs], axis=0)
                    ch_mean = ch_mat.mean(axis=0)
                    b_ch = base_ev["arn_chat"]["hit"]
                    out_a["arn_chat"] = {
                        **{p: round(float(ch_mean[masks[p]].mean()), 5) for p in PARTITIONS},
                        "total": round(float(ch_mean.mean()), 5),
                        "total_vs_base_boot": S0._paired_item_boot_ci(ch_mean, b_ch, I102._det_seed(f"154|{skey}|{arm}|chat|tot")),
                        "surface_slope": round(float(ch_mean[masks["near_vs_far"]].mean() - ch_mean[masks["far_vs_near"]].mean()), 5),
                    }
                return out_a

            def _contrast_pair(a_real, a_shuf):
                rm = np.stack([e["arn_raw"]["hit"] for e in arm_evals[a_real]], axis=0)
                sm = np.stack([e["arn_raw"]["hit"] for e in arm_evals[a_shuf]], axis=0)
                ds = [float(rm[i].mean() - sm[i].mean()) for i in range(len(SEEDS))]
                bt = S0._paired_item_boot_ci(rm.mean(0), sm.mean(0), I102._det_seed(f"154|{skey}|{a_real}_m_{a_shuf}"))
                st = I102._five_seed_t_ci(ds)
                wm_ds = [
                    arm_evals[a_real][i]["wm234"]["slices"]["all_tokens"]["nll_cv2"] - arm_evals[a_shuf][i]["wm234"]["slices"]["all_tokens"]["nll_cv2"]
                    for i in range(len(SEEDS))
                ]
                return {
                    "arn_raw_total_diff_item_boot": bt,
                    "arn_raw_total_diff_seed_t": st,
                    "both_cis_gt_0": bool(bt["sig_gt_0"] and st["ci95"][0] > 0.0),
                    "wm234_cv2_diff_5seed": round(float(np.mean(wm_ds)), 6),
                    "wm234_cv2_diff_seed_t": I102._five_seed_t_ci(wm_ds),
                }

            arms_sum = {a: _summarize_arm(a) for a in ARMS_154}
            contrasts = {
                "T1b_minus_T1bs": _contrast_pair("T1b", "T1bs"),
                "C0b_minus_C0bs": _contrast_pair("C0b", "C0bs"),
                "T1b_minus_C0b": _contrast_pair("T1b", "C0b"),
            }
            students_out[skey] = {
                "hf_id": hf_id,
                "base_reference": base_ref,
                "arms_x4": arms_sum,
                "contrasts": contrasts,
                "elapsed_sec": round(time.time() - ts0, 1),
            }
            for a in ARMS_154:
                ar = arms_sum[a]
                print(
                    f"[ITEM154] {skey:7s} {a:4s} x4 | arn_raw={ar['arn_raw']['total']['acc']:.4f} "
                    f"(vs_base={ar['arn_raw']['total']['vs_base_item_boot']['diff']:+.4f}) "
                    f"SA={ar['storyanalogy']['acc']:.4f} wm234={ar['nll_vs_base']['wm234']['delta_cv2_5seed_mean']:+.5f} "
                    f"fro={ar['fro_mean']:.3f} kl_on={ar['kl_on_mean']:.4f}",
                    flush=True,
                )
        finally:
            del model
            gc.collect()
            torch.cuda.empty_cache()

    rep = {
        "status": "COMPLETE",
        "exploratory_only": True,
        "author_approved_training": "AUTHOR'S DIRECTION: REORIENT TO BASE MODELS (2026-11-30 22:35 PT), Section C.2 ONLY",
        "item": "Item 154 — Base-Teacher Training (T1b, T1bs, C0b, C0bs) into Qwen3-0.6B-Base & Qwen3-0.6B Chat at x4 (Frozen Heads, Seeds 101-105)",
        "zero_arn_text_stored": True,
        "script_sha256": script_sha,
        "item153_targets_npz_sha256": t153_sha,
        "rsa_targets_npz_sha256": rsa_sha,
        "prestated_predictions_section_C3": [
            "(i) T1b costs less next-word loss than T1 at x4",
            "(ii) C0b does at least as well as C0 on wm234",
            "(iii) whether T1b keeps the ARN edge depends on Item 151 (Section B)",
        ],
        "students": students_out,
        "elapsed_sec": round(time.time() - t0_all, 1),
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.out_json.with_suffix(".tmp.json")
    tmp.write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
    tmp.replace(args.out_json)
    print(f"[ITEM154] ALL_DONE saved -> {args.out_json} elapsed_s={rep['elapsed_sec']}", flush=True)


if __name__ == "__main__":
    main()
