#!/usr/bin/env python3
"""
Exploratory Item 147 (Author Addition H1, 2026-11-30 20:10 PT) — Natural-Direction Filter
on Saved Frozen-Pass Adapters T1 x4 and T1 x16 (dreamer RTX 4090, FP32, ZERO Training).

STATUS: EXPLORATORY_UNREGISTERED (Pre-committed BEFORE running; zero training; zero ARN/StoryAnalogy text
stored in repo/JSON/logs; stdout emits allow-listed `[ITEM147 ...]` and `[TOGGLE_GUARD ...]` lines only).
ORIGIN NOTE (mandatory): Referee's proposal; a guess to test, not an expected result.

Protocol (H1a-H1f):
  - (a) On 500 training passages (strictly disjoint from all eval sets), collect untouched `Qwen3-0.6B`
        residual-stream states (all valid tokens pos >= 1) at the output of each adapted block `L2..L27`.
        Compute exact FP64 per-layer mean `mu_L`, covariance `S_L`, eigenvalues, and principal directions `V_L`.
  - (b) For saved `120c` frozen adapters `T1 x4` and `T1 x16` (seeds 101-105), project each LoRA write
        (`o_proj` and `down_proj`, both writing into the 1024-d residual stream) into the student's top-k
        principal directions at that layer via `lora_B' = P_k @ lora_B`, for `k in (16, 64, 256)`.
  - (c) Complement control: `lora_B' = (I - P_k) @ lora_B` for `k in (16, 64, 256)`.
  - (d) Soft shrink variant: `lora_B' = S_L (S_L + lam_med * I)^-1 @ lora_B`, where `lam_med = median(eigvals)`.
  - (e) Score ARN (all 4 partitions: hard, easy, far_vs_far, near_vs_near, total, surface_slope; raw & chat),
        StoryAnalogy (360), and next-word `cv2` NLL (`arm - base`, negative = better) on `wm234`, `fl295`
        conclusion, and `brand_new`, with paired 10k item/passage-bootstrap 95% CIs vs base & vs unfiltered.
  - (f) Reading: `"harmonizing helps"` if a filtered setting (`top_k*` or `soft_shrink`) keeps the drop in
        `surface_slope` while its next-word loss delta (`wm234` & `fl_conc`) is clearly smaller than the
        unfiltered adapter's (paired CI < 0 vs unfiltered). Reports complement `(I - P_k)` directly beside it.
  - Saves per-item hit & margin vectors strictly locally outside git (`--hits-cache-npz`).
"""
import argparse
import gc
import hashlib
import json
import math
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
import run_exploratory_item146_part123_surgery_cuda as P123

MODEL_ID = "Qwen/Qwen3-0.6B"
SEEDS = (101, 102, 103, 104, 105)
ADAPTER_SPECS = [
    ("T1_x4", "x4_T1"),
    ("T1_x16", "x16_T1"),
]
KS = (16, 64, 256)
FILTER_ORDER = (
    "unfiltered",
    "top_k16", "comp_k16",
    "top_k64", "comp_k64",
    "top_k256", "comp_k256",
    "soft_shrink",
)
ACTIVE_LAYERS = list(range(2, 28))
PARTITIONS = S0.PARTITIONS


@torch.no_grad()
def fit_student_natural_directions(model, t_npz, pad_id: int, dev, n_passages: int = 500, batch_size: int = 8):
    """Collect untouched Qwen3-0.6B residual-stream states at output of L2..L27 on 500 training passages
    (all non-pad tokens pos >= 1) and compute exact FP64 per-layer mean, covariance, & eigendecomposition."""
    t0 = time.time()
    model.eval()
    ids_f, ids_o = t_npz["tr_ids_flat"], t_npz["tr_ids_off"]
    n_tot = len(ids_o) - 1
    rng = np.random.default_rng(147001)
    chosen = sorted(rng.choice(n_tot, size=min(n_passages, n_tot), replace=False).tolist())
    chosen_sha = hashlib.sha256(json.dumps(chosen).encode("utf-8")).hexdigest()

    seqs = [ids_f[int(ids_o[pi]) : int(ids_o[pi + 1])].astype(np.int64)[:512].tolist() for pi in chosen]
    D = int(model.config.hidden_size)
    sum_x = {li: torch.zeros(D, dtype=torch.float64, device=dev) for li in ACTIVE_LAYERS}
    sum_xx = {li: torch.zeros((D, D), dtype=torch.float64, device=dev) for li in ACTIVE_LAYERS}
    n_tok_total = 0

    cap = {}
    hks = [
        model.model.layers[li].register_forward_hook(
            lambda _m, _i, out, idx=li: cap.__setitem__(idx, (out[0] if isinstance(out, tuple) else out).detach())
        )
        for li in ACTIVE_LAYERS
    ]
    try:
        for st in range(0, len(seqs), batch_size):
            b = seqs[st : st + batch_size]
            ml = max(len(x) for x in b)
            inp = torch.full((len(b), ml), pad_id, dtype=torch.long, device=dev)
            att = torch.zeros((len(b), ml), dtype=torch.long, device=dev)
            valid_mask = torch.zeros((len(b), ml), dtype=torch.bool, device=dev)
            for bi, ids in enumerate(b):
                L = len(ids)
                inp[bi, :L] = torch.tensor(ids, dtype=torch.long, device=dev)
                att[bi, :L] = 1
                if L > 1:
                    valid_mask[bi, 1:L] = True
            _ = model.model(input_ids=inp, attention_mask=att, use_cache=False)
            flat_m = valid_mask.reshape(-1)
            n_tok_total += int(flat_m.sum().item())
            for li in ACTIVE_LAYERS:
                h = cap[li].reshape(-1, D)[flat_m].to(torch.float64)
                sum_x[li] += h.sum(dim=0)
                sum_xx[li] += h.T @ h
            cap.clear()
            del inp, att, valid_mask
    finally:
        for hk in hks:
            hk.remove()
    torch.cuda.empty_cache()

    filters = {fname: {} for fname in FILTER_ORDER if fname != "unfiltered"}
    layer_stats = {}
    I_D = torch.eye(D, dtype=torch.float64, device=dev)
    for li in ACTIVE_LAYERS:
        mu = sum_x[li] / float(n_tok_total)
        cov = (sum_xx[li] / float(n_tok_total)) - torch.outer(mu, mu)
        cov = 0.5 * (cov + cov.T)
        evals, evecs = torch.linalg.eigh(cov)
        evals = torch.clamp(evals.flip(0), min=0.0)
        evecs = evecs.flip(1)
        tot_var = float(evals.sum().item())
        lam_med = float(torch.median(evals).item())

        for k in KS:
            Vk = evecs[:, :k]
            Pk = (Vk @ Vk.T)
            if li == 8 and k == 16:
                assert float((Pk @ Pk - Pk).abs().max().item()) < 1e-6, "P_k not idempotent!"
                assert float((Pk @ (I_D - Pk)).abs().max().item()) < 1e-6, "P_k not orthogonal to I-P_k!"
            filters[f"top_k{k}"][li] = Pk.to(torch.float32).cpu()
            filters[f"comp_k{k}"][li] = (I_D - Pk).to(torch.float32).cpu()

        # Soft shrink: S (S + lam_med I)^-1 = V diag(e / (e + lam_med)) V^T
        shrink_diag = evals / (evals + max(1e-12, lam_med))
        F_soft = (evecs * shrink_diag.unsqueeze(0)) @ evecs.T
        filters["soft_shrink"][li] = F_soft.to(torch.float32).cpu()

        layer_stats[f"L{li}"] = {
            "median_eigenvalue": round(lam_med, 6),
            "top1_var_share": round(float(evals[0].item() / max(1e-12, tot_var)), 5),
            "top16_var_share": round(float(evals[:16].sum().item() / max(1e-12, tot_var)), 5),
            "top64_var_share": round(float(evals[:64].sum().item() / max(1e-12, tot_var)), 5),
            "top256_var_share": round(float(evals[:256].sum().item() / max(1e-12, tot_var)), 5),
        }

    del sum_x, sum_xx
    torch.cuda.empty_cache()
    meta = {
        "n_passages": len(chosen),
        "n_tokens_pos_ge_1": int(n_tok_total),
        "chosen_indices_sha256": chosen_sha,
        "elapsed_sec": round(time.time() - t0, 1),
        "layer_spectrum_summary": layer_stats,
    }
    print(f"[ITEM147] fitted natural directions on {len(chosen)} train passages ({n_tok_total} tok) in {meta['elapsed_sec']}s", flush=True)
    return filters, meta


def _apply_filter_to_wrappers(wrappers, orig_Bs, b_scales, filter_mats_by_layer, dev):
    """Left-multiply each LoRA delta by M_L via lora_B <- M_L @ orig_B and return retained Frobenius fraction."""
    orig_sq, filt_sq = 0.0, 0.0
    with torch.no_grad():
        for (tag, _, _, w), ob, bs in zip(wrappers, orig_Bs, b_scales):
            li, _ = P123._parse_tag(tag)
            w.scale = float(bs)
            if filter_mats_by_layer is None:
                nb = ob.to(dev)
            else:
                M = filter_mats_by_layer[li].to(dev)
                nb = M @ ob.to(dev)
            w.lora_B.copy_(nb)
            dw_o = (ob.to(dev) @ w.lora_A) * float(bs)
            dw_f = (nb @ w.lora_A) * float(bs)
            orig_sq += float(dw_o.float().pow(2).sum().item())
            filt_sq += float(dw_f.float().pow(2).sum().item())
    return math.sqrt(filt_sq / max(1e-12, orig_sq))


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

    t_npz = dict(np.load(args.exp263_dir / "cache/targets_item102_wave1_targets_256.npz", allow_pickle=True))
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

    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.float32).to(dev)
    model.eval()
    guard_tuple = s1.capture_unwrapped_guard_logits(model, wm234_seqs[:4], pad_id, dev)

    # H1a: Fit untouched student natural directions on 500 training passages
    filters, dir_meta = fit_student_natural_directions(model, t_npz, pad_id, dev, n_passages=500, batch_size=args.batch_size_nll)

    def _eval_one():
        wm = I102.eval_nll_slices_fp32(model, wm234_seqs, wm234_pts, wm234_slices, pad_id, dev, args.batch_size_nll)
        fl = I102.eval_nll_slices_fp32(model, fl295_seqs, fl295_pts, fl295_slices, pad_id, dev, args.batch_size_nll)
        bn = I102.eval_nll_slices_fp32(model, bn_seqs, None, bn_slices, pad_id, dev, args.batch_size_nll)
        _, rm, rh = I102.eval_ab_prompts_fp32(model, arn_raw_pairs, tok_A, tok_B, pad_id, dev, args.batch_size_ab)
        _, cm, ch = I102.eval_ab_prompts_fp32(model, arn_chat_pairs, tok_A, tok_B, pad_id, dev, args.batch_size_ab)
        _, sm, sh = I102.eval_ab_prompts_fp32(model, sa_pairs, tok_A, tok_B, pad_id, dev, args.batch_size_ab)
        return {
            "wm234": wm["slices"]["all_tokens"],
            "fl_conc": fl["slices"]["conclusion_tokens"],
            "brand_new": bn["slices"]["all_tokens"],
            "arn_raw_h": rh, "arn_raw_m": rm,
            "arn_chat_h": ch, "arn_chat_m": cm,
            "sa_h": sh, "sa_m": sm,
        }

    base_ev = _eval_one()
    base_ref = {
        "wm234_cv2": base_ev["wm234"]["nll_cv2"],
        "fl_conc_cv2": base_ev["fl_conc"]["nll_cv2"],
        "brand_new_cv2": base_ev["brand_new"]["nll_cv2"],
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
    adapters_out = {}
    tg_pass, tg_tot = 0, 0

    for akey, fprefix in ADAPTER_SPECS:
        ta0 = time.time()
        by_f_evals = {fn: [] for fn in FILTER_ORDER}
        by_f_fracs = {fn: [] for fn in FILTER_ORDER}
        for sd in SEEDS:
            st = torch.load(adir / f"{fprefix}_s{sd}.pt", map_location="cpu", weights_only=True)
            wrappers = s1.attach_lora_wrappers(model, rank=16)
            try:
                b_scales = s1.load_adapter_into_wrappers(wrappers, st, dev)
                tg = s1.verify_lora_toggle_guard(model, wrappers, b_scales, guard_tuple, dev, label=f"147:{akey}_s{sd}")
                tg_tot += 1
                if tg["verified"]:
                    tg_pass += 1
                orig_Bs = [w.lora_B.detach().cpu().clone() for _, _, _, w in wrappers]
                for fn in FILTER_ORDER:
                    fmats = None if fn == "unfiltered" else filters[fn]
                    frac = _apply_filter_to_wrappers(wrappers, orig_Bs, b_scales, fmats, dev)
                    by_f_fracs[fn].append(frac)
                    by_f_evals[fn].append(_eval_one())
            finally:
                s1.detach_lora_wrappers(wrappers)
                del wrappers, st
                gc.collect()
                torch.cuda.empty_cache()

        unf_evs = by_f_evals["unfiltered"]
        f_out = {}
        for fn in FILTER_ORDER:
            evs = by_f_evals[fn]
            for fmt in ("arn_raw", "arn_chat"):
                hits_cache[f"{akey}__{fn}__{fmt}_hit"] = np.stack([e[f"{fmt}_h"] for e in evs], axis=0).astype(np.uint8)
                hits_cache[f"{akey}__{fn}__{fmt}_margin"] = np.stack([e[f"{fmt}_m"] for e in evs], axis=0).astype(np.float32)
            hits_cache[f"{akey}__{fn}__sa_hit"] = np.stack([e["sa_h"] for e in evs], axis=0).astype(np.uint8)
            hits_cache[f"{akey}__{fn}__sa_margin"] = np.stack([e["sa_m"] for e in evs], axis=0).astype(np.float32)

            s_rec = P123._summarize_setting(evs, base_ev, (None if fn == "unfiltered" else unf_evs), masks, f"147|{akey}|{fn}")
            s_rec["retained_fro_norm_frac"] = round(float(np.mean(by_f_fracs[fn])), 5)
            f_out[fn] = s_rec

            rt = s_rec["arn_raw"]["total"]
            slp = s_rec["arn_raw"]["surface_slope"]
            wm_d = s_rec["nll_vs_base"]["wm234"]["seed_t_ci"]["mean"]
            fl_d = s_rec["nll_vs_base"]["fl_conc"]["seed_t_ci"]["mean"]
            bn_d = s_rec["nll_vs_base"]["brand_new"]["seed_t_ci"]["mean"]
            print(
                f"[ITEM147] {akey:6s} {fn:11s} (fro%={s_rec['retained_fro_norm_frac']:.3f}) | "
                f"raw_tot={rt['acc_seed_t']['mean']:.4f} (vb={rt['delta_vs_base_item_boot']['obs']:+.4f} {rt['delta_vs_base_item_boot']['ci95']}) "
                f"slp={slp['slope_seed_t']['mean']:+.4f} (d_vb={slp['delta_vs_base_item_boot']['obs']:+.4f}) | "
                f"wm={wm_d:+.4f} fl={fl_d:+.4f} bn={bn_d:+.4f} SA={s_rec['storyanalogy']['acc_seed_t']['mean']:.4f}",
                flush=True,
            )

        # H1f reading check per adapter
        unf_slp_drop = f_out["unfiltered"]["arn_raw"]["surface_slope"]["delta_vs_base_item_boot"]["obs"]
        unf_wm = f_out["unfiltered"]["nll_vs_base"]["wm234"]["seed_t_ci"]["mean"]
        h1f_checks = {}
        any_helps = False
        for fn in ("top_k16", "top_k64", "top_k256", "soft_shrink"):
            sr = f_out[fn]
            f_slp_drop = sr["arn_raw"]["surface_slope"]["delta_vs_base_item_boot"]["obs"]
            kept_frac = (f_slp_drop / unf_slp_drop) if (unf_slp_drop < -1e-4) else None
            wm_smaller = bool(sr["nll_vs_full"]["wm234"]["passage_boot_ci"]["sig_lt_0"] and sr["nll_vs_full"]["fl_conc"]["passage_boot_ci"]["sig_lt_0"])
            keeps_slope = bool(sr["arn_raw"]["surface_slope"]["delta_vs_base_item_boot"]["sig_lt_0"] and (kept_frac is not None and kept_frac >= 0.50))
            helps = bool(keeps_slope and wm_smaller)
            if helps:
                any_helps = True
            h1f_checks[fn] = {
                "slope_delta_vs_base": f_slp_drop,
                "unfiltered_slope_delta_vs_base": unf_slp_drop,
                "slope_drop_kept_frac": round(kept_frac, 4) if kept_frac is not None else None,
                "wm234_delta_vs_base": sr["nll_vs_base"]["wm234"]["seed_t_ci"]["mean"],
                "unfiltered_wm234_delta_vs_base": unf_wm,
                "nll_clearly_smaller_than_unfiltered": wm_smaller,
                "keeps_slope_drop_ge_50pct_and_sig": keeps_slope,
                "reading": "harmonizing helps" if helps else "does not meet harmonizing-helps criterion",
            }
        adapters_out[akey] = {
            "filters": f_out,
            "h1f_reading": {"any_harmonizing_helps": any_helps, "by_filter": h1f_checks},
            "elapsed_sec": round(time.time() - ta0, 1),
        }

    args.hits_cache_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.hits_cache_npz, **hits_cache)

    rep = {
        "status": "COMPLETE",
        "exploratory_only": True,
        "origin_note": "Referee proposal H1; a guess to test, not an expected result.",
        "item": "Item 147 (H1) — Natural-Direction Filter (P_k, I-P_k for k=16/64/256 & Soft Shrink on T1 x4 & T1 x16; Zero Training)",
        "sign_convention_nll": "arm_minus_base_cv2_NLL_negative_is_better",
        "zero_arn_text_stored": True,
        "script_sha256": script_sha,
        "natural_directions_fit": dir_meta,
        "toggle_guards_passed": tg_pass,
        "toggle_guards_total": tg_tot,
        "base_reference": base_ref,
        "adapters": adapters_out,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
    print(f"[ITEM147] ALL_DONE out={args.out_json.name} elapsed_s={rep['elapsed_sec']}", flush=True)


if __name__ == "__main__":
    main()
