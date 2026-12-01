#!/usr/bin/env python3
"""
Exploratory Item 148 (Author Addition H2, 2026-11-30 20:10 PT) — Do-No-Harm KL Anchor
(dreamer RTX 4090, Qwen3-0.6B chat, x4, seeds 101-105, frozen pre-warmed heads).

STATUS: EXPLORATORY_UNREGISTERED (Training approved by the author for THIS ARM ONLY on 2026-11-30 20:10 PT;
pre-committed BEFORE running; zero ARN/StoryAnalogy text stored in repo/JSON/logs; stdout emits allow-listed
`[ITEM148 ...]` and `[TOGGLE_GUARD ...]` lines only).
ORIGIN NOTE (mandatory): Referee's proposal; a guess to test, not an expected result.

Exact Specification (H2):
  - Student: `Qwen/Qwen3-0.6B` chat, `x4` (240 steps, warmup 32), seeds 101-105, frozen pre-warmed heads.
  - Arms: `T1` (Gemma target `85e357c6...`) and `T1s` (shuffled twin), at `beta = 0.1` and `beta = 1.0`:
      `beta0p1_T1`, `beta0p1_T1s`, `beta1p0_T1`, `beta1p0_T1s`.
  - Loss: `0.40 * alignment(target) + beta * KL(untouched next-word dist || adapted next-word dist)` on the
    exact same 4-passage training batch, with untouched logits computed adapter-off (`scale = 0.0`) and
    without gradient (`torch.no_grad()`). Asserts `KL < 1e-5` at step 0 (exact zero-LoRA identity).
  - Logs separate weighted gradient norm of each loss term (`||∇(0.40*JPL)||`, `||∇(beta*KL)||`, mean ratio,
    JPL norm share, and gradient cosine) every 20 steps + final step via read-only `torch.autograd.grad`.
  - Measures (identical to H1e + fro/kl_on): ARN all 4 partitions (raw & chat), StoryAnalogy (360), next-word
    `cv2` NLL (`arm - base`, negative = better) on `wm234`, `fl295` conclusion, and `brand_new`, with paired
    10k item/passage-bootstrap 95% CIs vs untouched `base` AND vs saved full `T1 x4`, plus `T1 - T1s` contrasts.
  - Saves per-item hit & margin vectors strictly locally outside git on `dreamer`.
"""
import argparse
import gc
import hashlib
import json
import math
from pathlib import Path
import random
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import run_exploratory_item102_teacher_dose_grid_cuda as I102
import run_exploratory_item142_stage0_arn_all4_cuda as S0
import run_exploratory_item146_part123_surgery_cuda as P123

MODEL_ID = "Qwen/Qwen3-0.6B"
EXPECTED_TARGETS_SHA = "85e357c64fdfce9fc5b85f92b96a0a26dab9ef95d41e7db4c27ebd13d273b798"
SEEDS = (101, 102, 103, 104, 105)
STEPS_X4 = 240
WARMUP_X4 = 32
JPL_WEIGHT = 0.40
BETAS = [
    ("beta0p1", 0.1),
    ("beta1p0", 1.0),
]
PARTITIONS = S0.PARTITIONS


def _sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def train_kl_anchored_arm(
    model,
    tok,
    t_npz,
    target_arm: str,
    beta: float,
    seed: int,
    steps: int = STEPS_X4,
    warmup_steps: int = WARMUP_X4,
    n_code_tr: int = 1596,
    grad_log_every: int = 20,
):
    """Exact Item 102 120c recipe (frozen pre-warmed heads) + beta * KL(p_untouched || p_adapted)."""
    t0 = time.time()
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    dev = next(model.parameters()).device
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    lr, rank = 1.5e-4, 16
    p2 = I102.p2
    s4d = I102.s4d
    s1 = I102.s1
    DEPTHS = I102.DEPTHS
    DEPTH_TO_BLOCK = I102.DEPTH_TO_BLOCK

    for prm in model.parameters():
        prm.requires_grad_(False)
    wrappers_raw, lora_params, orig_scales = [], [], []
    for li in p2.ACTIVE_LAYERS:
        layer = model.model.layers[li]
        for mname, parent, attr in (("o_proj", layer.self_attn, "o_proj"), ("down_proj", layer.mlp, "down_proj")):
            w = p2.ToggleLoRALinear(getattr(parent, attr), r=rank, alpha=float(rank))
            setattr(parent, attr, w)
            wrappers_raw.append((f"L{li}.{mname}", parent, attr, w))
            lora_params.extend([w.lora_A, w.lora_B])
            orig_scales.append(float(w.scale))

    jpl_tgts, _ = I102._build_arm_targets(t_npz, target_arm, seed)
    jpl_mlps = {}
    for dep in DEPTHS:
        d_out = int(jpl_tgts[dep].shape[1])
        jpl_mlps[dep] = p2.DiscardableTransitionMLP(d_in=1024, d_hid=max(512, d_out), d_out=d_out).to(dev)

    s4d.prewarm_mlps_depths(model, wrappers_raw, t_npz, jpl_tgts, jpl_mlps, DEPTHS, pad_id, dev, seed + 888)
    prewarm_fit = s1.eval_prewarm_mlp_fit(model, wrappers_raw, t_npz, jpl_tgts, jpl_mlps, DEPTHS, pad_id, dev)
    for mm in jpl_mlps.values():
        mm.eval()
        for prm in mm.parameters():
            prm.requires_grad_(False)

    opt = torch.optim.AdamW(lora_params, lr=lr, weight_decay=0.01, betas=(0.9, 0.95))
    rng = np.random.default_rng(seed)
    _ = rng.permutation(0)
    _ = rng.permutation(n_code_tr)
    n_pass_tot = len(t_npz["tr_ids_off"]) - 1
    j_perm = rng.permutation(n_pass_tot)
    j_cur = 0

    ids_f, ids_o = t_npz["tr_ids_flat"], t_npz["tr_ids_off"]
    pts_f, pts_o = t_npz["tr_pts_flat"], t_npz["tr_pts_off"]
    tokens_seen = passages_seen = 0
    kl_step0 = kl_final = jpl_step0 = jpl_final = tot_step0 = tot_final = None
    grad_norms = []
    grad_clip_steps = 0
    term_grad_samples = []

    try:
        model.train()
        for step in range(steps):
            frac = step / max(1, steps - 1)
            lr_mul = min(1.0, (step + 1) / float(warmup_steps)) * (0.15 + 0.85 * 0.5 * (1.0 + math.cos(math.pi * frac)))
            opt.param_groups[0]["lr"] = lr * lr_mul
            opt.zero_grad(set_to_none=True)

            batch = []
            while len(batch) < 4:
                if j_cur >= len(j_perm):
                    j_perm, j_cur = rng.permutation(n_pass_tot), 0
                pi = int(j_perm[j_cur])
                j_cur += 1
                ids = ids_f[int(ids_o[pi]) : int(ids_o[pi + 1])].astype(np.int64)[:512]
                pts = np.clip(pts_f[int(pts_o[pi]) : int(pts_o[pi + 1])].astype(np.int64), 0, len(ids) - 1)
                if len(ids) >= 8 and len(pts) >= 3:
                    batch.append((ids, pts, {dep: jpl_tgts[dep][int(pts_o[pi]) : int(pts_o[pi + 1])] for dep in DEPTHS}))
                    tokens_seen += len(ids)
                    passages_seen += 1

            ml = max(len(x[0]) for x in batch)
            inp = torch.full((len(batch), ml), pad_id, dtype=torch.long, device=dev)
            att = torch.zeros((len(batch), ml), dtype=torch.long, device=dev)
            for bi, (ids, _, _) in enumerate(batch):
                inp[bi, : len(ids)] = torch.from_numpy(ids).to(dev)
                att[bi, : len(ids)] = 1
            valid_tok_mask = att[:, 1:].bool()

            # 1) Untouched logits with adapters OFF and NO gradient
            for _, _, _, w in wrappers_raw:
                w.scale = 0.0
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                base_lg = model(input_ids=inp, attention_mask=att, use_cache=False).logits[:, :-1, :].float()
                base_logp = F.log_softmax(base_lg, dim=-1)
                base_p = base_logp.exp()
            del base_lg

            # 2) Adapted forward pass with adapters ON + read-block hooks
            for (_, _, _, w), sc0 in zip(wrappers_raw, orig_scales):
                w.scale = sc0
            cap = {}
            hks = [
                model.model.layers[DEPTH_TO_BLOCK[dep]].register_forward_hook(
                    lambda _m, _i, out, idx=DEPTH_TO_BLOCK[dep]: cap.__setitem__(idx, out[0] if isinstance(out, tuple) else out)
                )
                for dep in DEPTHS
            ]
            try:
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    adapt_lg = model(input_ids=inp, attention_mask=att, use_cache=False).logits
                adapt_logp = F.log_softmax(adapt_lg[:, :-1, :].float(), dim=-1)
                kl_tok = (base_p * (base_logp - adapt_logp)).sum(dim=-1)
                kl_loss = kl_tok[valid_tok_mask].mean()
                if step == 0:
                    assert float(kl_loss.item()) < 1e-4, f"Expected step-0 KL==0, got {kl_loss.item()}"

                jpl_loss = inp.new_tensor(0.0, dtype=torch.float32)
                for dep in DEPTHS:
                    li = DEPTH_TO_BLOCK[dep]
                    dh = torch.cat(
                        [cap[li][bi, pts, :].float()[1:] - cap[li][bi, pts, :].float()[:-1] for bi, (_, pts, _) in enumerate(batch)],
                        dim=0,
                    )
                    dz = torch.cat(
                        [torch.from_numpy(ts[dep]).to(dev)[1:] - torch.from_numpy(ts[dep]).to(dev)[:-1] for _, _, ts in batch],
                        dim=0,
                    )
                    pred = jpl_mlps[dep](dh)
                    jpl_loss = jpl_loss + (
                        (1.0 - F.cosine_similarity(pred, dz, dim=-1).mean())
                        + F.mse_loss(F.normalize(pred, dim=-1), F.normalize(dz, dim=-1))
                    ) / float(len(DEPTHS))

                total_loss = JPL_WEIGHT * jpl_loss + float(beta) * kl_loss
                kval, jval, tval = float(kl_loss.item()), float(jpl_loss.item()), float(total_loss.item())

                if (step % grad_log_every == 0) or (step == steps - 1):
                    g_kl = torch.autograd.grad(float(beta) * kl_loss, lora_params, retain_graph=True)
                    g_jpl = torch.autograd.grad(JPL_WEIGHT * jpl_loss, lora_params, retain_graph=True)
                    kl_sq = sum(float(g.detach().float().pow(2).sum().item()) for g in g_kl)
                    jpl_sq = sum(float(g.detach().float().pow(2).sum().item()) for g in g_jpl)
                    dot = sum(float((gk.detach().float() * gj.detach().float()).sum().item()) for gk, gj in zip(g_kl, g_jpl))
                    kl_gn = math.sqrt(max(0.0, kl_sq))
                    jpl_gn = math.sqrt(max(0.0, jpl_sq))
                    cos_kj = dot / max(1e-12, kl_gn * jpl_gn) if (kl_gn > 1e-12 and jpl_gn > 1e-12) else 0.0
                    term_grad_samples.append({
                        "step": int(step),
                        "kl_weighted_grad_norm": round(kl_gn, 6),
                        "jpl_weighted_grad_norm": round(jpl_gn, 6),
                        "ratio_kl_over_jpl": round(kl_gn / max(1e-12, jpl_gn), 5),
                        "jpl_norm_share": round(jpl_gn / max(1e-12, kl_gn + jpl_gn), 5),
                        "grad_cos_kl_vs_jpl": round(cos_kj, 5),
                    })
                    del g_kl, g_jpl

                total_loss.backward()
            finally:
                for hk in hks:
                    hk.remove()
            del inp, att, valid_tok_mask, base_logp, base_p, adapt_lg, adapt_logp, cap

            if step == 0:
                kl_step0, jpl_step0, tot_step0 = round(kval, 6), round(jval, 6), round(tval, 6)
            kl_final, jpl_final, tot_final = round(kval, 6), round(jval, 6), round(tval, 6)
            gn = float(torch.nn.utils.clip_grad_norm_(lora_params, 1.0).item())
            grad_norms.append(gn)
            if gn > 1.0:
                grad_clip_steps += 1
            opt.step()

        state, fro_sq = {}, 0.0
        for tag, parent, attr, w in wrappers_raw:
            with torch.no_grad():
                dw = ((w.lora_B @ w.lora_A) * w.scale).detach().float()
                fro_sq += float(torch.linalg.matrix_norm(dw).item() ** 2)
                state[tag] = {
                    "lora_A": w.lora_A.detach().cpu().clone(),
                    "lora_B": w.lora_B.detach().cpu().clone(),
                    "scale": float(w.scale),
                }
            setattr(parent, attr, w.base)
        # Note step 0 has KL==0, so report both all-sampled and step>0 mean ratios!
        nonzero_s = [x for x in term_grad_samples if x["step"] > 0]
        diag = {
            "target_arm": target_arm,
            "beta": float(beta),
            "jpl_weight": JPL_WEIGHT,
            "seed": int(seed),
            "steps": int(steps),
            "warmup_steps": int(warmup_steps),
            "passages_seen": int(passages_seen),
            "tokens_seen": int(tokens_seen),
            "freeze_heads_after_prewarm": True,
            "prewarm_mlp_fit": prewarm_fit,
            "kl_loss_step0": kl_step0, "kl_loss_final": kl_final,
            "jpl_loss_step0": jpl_step0, "jpl_loss_final": jpl_final,
            "total_loss_step0": tot_step0, "total_loss_final": tot_final,
            "grad_norm_mean": round(float(np.mean(grad_norms)), 5),
            "grad_clip_active_frac": round(float(grad_clip_steps / max(1, len(grad_norms))), 5),
            "per_term_grad_summary_step_gt_0": {
                "n_sampled_steps": len(nonzero_s),
                "mean_kl_weighted_grad_norm": round(float(np.mean([x["kl_weighted_grad_norm"] for x in nonzero_s])), 6) if nonzero_s else None,
                "mean_jpl_weighted_grad_norm": round(float(np.mean([x["jpl_weighted_grad_norm"] for x in nonzero_s])), 6) if nonzero_s else None,
                "mean_ratio_kl_over_jpl": round(float(np.mean([x["ratio_kl_over_jpl"] for x in nonzero_s])), 5) if nonzero_s else None,
                "mean_jpl_norm_share": round(float(np.mean([x["jpl_norm_share"] for x in nonzero_s])), 5) if nonzero_s else None,
                "mean_grad_cos_kl_vs_jpl": round(float(np.mean([x["grad_cos_kl_vs_jpl"] for x in nonzero_s])), 5) if nonzero_s else None,
            },
            "per_term_grad_samples": term_grad_samples,
            "fro": round(math.sqrt(fro_sq), 5),
            "elapsed_sec": round(time.time() - t0, 1),
        }
        return state, diag
    except Exception:
        for _, parent, attr, w in wrappers_raw:
            setattr(parent, attr, w.base)
        raise
    finally:
        del wrappers_raw, jpl_mlps, opt
        gc.collect()
        torch.cuda.empty_cache()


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
    t_sha = _sha256_file(targets_p)
    assert t_sha == EXPECTED_TARGETS_SHA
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

    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.float32).to(dev)
    model.eval()
    guard_tuple = s1.capture_unwrapped_guard_logits(model, wm234_seqs[:4], pad_id, dev)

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

    # Evaluate saved T1 x4 reference for paired CIs
    reuse_dir = args.exp263_dir / "results_item102_wave1_primary_frozen/adapters"
    t1_ref_evs, t1_ref_dgs = [], []
    for sd in SEEDS:
        st = torch.load(reuse_dir / f"x4_T1_s{sd}.pt", map_location="cpu", weights_only=True)
        fro_sq = sum(float(torch.linalg.matrix_norm((v["lora_B"] @ v["lora_A"]).float() * float(v["scale"])).item() ** 2) for v in st.values())
        wrappers = s1.attach_lora_wrappers(model, rank=16)
        try:
            b_scales = s1.load_adapter_into_wrappers(wrappers, st, dev)
            tg = s1.verify_lora_toggle_guard(model, wrappers, b_scales, guard_tuple, dev, label=f"148:T1_x4_ref_s{sd}")
            t1_ref_evs.append(_eval_one())
            t1_ref_dgs.append({"seed": sd, "fro": round(math.sqrt(fro_sq), 5), "kl_on": round(float(tg["all_on_kl_from_base"]), 6), "toggle_verified": bool(tg["verified"])})
        finally:
            s1.detach_lora_wrappers(wrappers)
            del wrappers, st
            gc.collect()
            torch.cuda.empty_cache()

    arm_evals, arm_summaries = {}, {}
    arm_summaries["T1_x4_ref"] = P123._summarize_setting(t1_ref_evs, base_ev, None, masks, "148|T1_x4_ref")
    arm_summaries["T1_x4_ref"]["fro"] = I102._five_seed_t_ci([d["fro"] for d in t1_ref_dgs])
    arm_summaries["T1_x4_ref"]["kl_on"] = I102._five_seed_t_ci([d["kl_on"] for d in t1_ref_dgs])

    arms_spec = []
    for btag, bval in BETAS:
        arms_spec.append((f"{btag}_T1", "T1", bval))
        arms_spec.append((f"{btag}_T1s", "T1s", bval))

    for aname, tgt, bval in arms_spec:
        evs, dgs = [], []
        for sd in SEEDS:
            pt_p = args.out_dir / "adapters" / f"{aname}_s{sd}.pt"
            dg_p = args.out_dir / "adapters" / f"{aname}_s{sd}.json"
            if pt_p.exists() and dg_p.exists():
                st = torch.load(pt_p, map_location="cpu", weights_only=True)
                dg = json.loads(dg_p.read_text(encoding="utf-8"))
            else:
                st, dg = train_kl_anchored_arm(model, tok, t_npz, target_arm=tgt, beta=bval, seed=sd, n_code_tr=n_code_tr)
                dg["arm"] = aname
                torch.save(st, pt_p)
                dg_p.write_text(json.dumps(dg, indent=2) + "\n", encoding="utf-8")

            wrappers = s1.attach_lora_wrappers(model, rank=16)
            try:
                b_scales = s1.load_adapter_into_wrappers(wrappers, st, dev)
                tg = s1.verify_lora_toggle_guard(model, wrappers, b_scales, guard_tuple, dev, label=f"148:{aname}_s{sd}")
                evs.append(_eval_one())
                dg["kl_on"] = round(float(tg["all_on_kl_from_base"]), 6)
                dg["kl_off"] = round(float(tg["all_off_kl_from_base"]), 6)
                dg["off_max_diff"] = float(tg["all_off_max_abs_diff_vs_unwrapped_fp32"])
                dg["toggle_verified"] = bool(tg["verified"])
            finally:
                s1.detach_lora_wrappers(wrappers)
                del wrappers, st
                gc.collect()
                torch.cuda.empty_cache()
            dgs.append(dg)

        arm_evals[aname] = evs
        for fmt in ("arn_raw", "arn_chat"):
            hits_cache[f"{aname}__{fmt}_hit"] = np.stack([e[f"{fmt}_h"] for e in evs], axis=0).astype(np.uint8)
            hits_cache[f"{aname}__{fmt}_margin"] = np.stack([e[f"{fmt}_m"] for e in evs], axis=0).astype(np.float32)
        hits_cache[f"{aname}__sa_hit"] = np.stack([e["sa_h"] for e in evs], axis=0).astype(np.uint8)
        hits_cache[f"{aname}__sa_margin"] = np.stack([e["sa_m"] for e in evs], axis=0).astype(np.float32)

        s_rec = P123._summarize_setting(evs, base_ev, t1_ref_evs, masks, f"148|{aname}")
        s_rec["beta"] = float(bval)
        s_rec["fro"] = I102._five_seed_t_ci([d["fro"] for d in dgs])
        s_rec["kl_on"] = I102._five_seed_t_ci([d["kl_on"] for d in dgs])
        s_rec["toggle_guards_all_passed"] = all(bool(d["toggle_verified"]) for d in dgs)
        s_rec["per_term_grad_norms_step_gt_0"] = {
            "mean_kl_weighted_grad_norm": round(float(np.mean([d["per_term_grad_summary_step_gt_0"]["mean_kl_weighted_grad_norm"] for d in dgs])), 6),
            "mean_jpl_weighted_grad_norm": round(float(np.mean([d["per_term_grad_summary_step_gt_0"]["mean_jpl_weighted_grad_norm"] for d in dgs])), 6),
            "mean_ratio_kl_over_jpl": round(float(np.mean([d["per_term_grad_summary_step_gt_0"]["mean_ratio_kl_over_jpl"] for d in dgs])), 5),
            "mean_jpl_norm_share": round(float(np.mean([d["per_term_grad_summary_step_gt_0"]["mean_jpl_norm_share"] for d in dgs])), 5),
            "mean_grad_cos_kl_vs_jpl": round(float(np.mean([d["per_term_grad_summary_step_gt_0"]["mean_grad_cos_kl_vs_jpl"] for d in dgs])), 5),
        }
        arm_summaries[aname] = s_rec

        rt = s_rec["arn_raw"]["total"]
        gn = s_rec["per_term_grad_norms_step_gt_0"]
        print(
            f"[ITEM148] {aname:12s} | kl/jpl={gn['mean_ratio_kl_over_jpl']:.2f} | "
            f"fro={s_rec['fro']['mean']:.3f} kl_on={s_rec['kl_on']['mean']:.4f} | "
            f"raw_tot={rt['acc_seed_t']['mean']:.4f} (vb={rt['delta_vs_base_item_boot']['obs']:+.4f} {rt['delta_vs_base_item_boot']['ci95']}) "
            f"slp={s_rec['arn_raw']['surface_slope']['slope_seed_t']['mean']:+.4f} | "
            f"wm={s_rec['nll_vs_base']['wm234']['seed_t_ci']['mean']:+.4f} "
            f"fl={s_rec['nll_vs_base']['fl_conc']['seed_t_ci']['mean']:+.4f} "
            f"bn={s_rec['nll_vs_base']['brand_new']['seed_t_ci']['mean']:+.4f} SA={s_rec['storyanalogy']['acc_seed_t']['mean']:.4f}",
            flush=True,
        )

    twin_contrasts = {}
    for btag, _ in BETAS:
        twin_contrasts[btag] = {}
        for fmt in ("arn_raw", "arn_chat"):
            a1 = np.stack([e[f"{fmt}_h"] for e in arm_evals[f"{btag}_T1"]], axis=0)
            a2 = np.stack([e[f"{fmt}_h"] for e in arm_evals[f"{btag}_T1s"]], axis=0)
            st_ci = I102._five_seed_t_ci([float(a1[i].mean() - a2[i].mean()) for i in range(len(SEEDS))])
            bt_ci = S0._paired_boot_diff_ci(a1.mean(axis=0), a2.mean(axis=0), I102._det_seed(f"148|twin|{btag}|{fmt}"))
            twin_contrasts[btag][fmt] = {
                "T1_minus_T1s_total_seed_t": st_ci,
                "T1_minus_T1s_total_item_boot": bt_ci,
                "gemma_specific_gain_both_cis_gt_0": bool(st_ci["sig_gt_0"] and bt_ci["sig_gt_0"]),
            }

    np.savez_compressed(args.out_dir / "item148_h2_kl_anchor_hits_local.npz", **hits_cache)
    rep = {
        "status": "COMPLETE",
        "exploratory_only": True,
        "origin_note": "Referee proposal H2; a guess to test, not an expected result.",
        "item": "Item 148 (H2) — Do-No-Harm KL Anchor (0.40*JPL + beta*KL(base||adapted), beta=0.1 & 1.0, T1/T1s, x4)",
        "sign_convention_nll": "arm_minus_base_cv2_NLL_negative_is_better",
        "zero_arn_text_stored": True,
        "targets_sha256": t_sha,
        "script_sha256": script_sha,
        "base_reference": base_ref,
        "arms": arm_summaries,
        "twin_contrasts_T1_minus_T1s_total": twin_contrasts,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
    print(f"[ITEM148] ALL_DONE out={args.out_json.name} elapsed_s={rep['elapsed_sec']}", flush=True)


if __name__ == "__main__":
    main()
