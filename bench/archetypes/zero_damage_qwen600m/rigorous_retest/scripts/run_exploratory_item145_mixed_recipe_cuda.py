#!/usr/bin/env python3
"""
Exploratory Item 145 (Author Addition 3, 2026-11-30 19:43 PT) — Mixed Recipe: Next-Word CE (1.0)
+ Item 102 Alignment Loss (0.40) on T1 vs T1s (dreamer RTX 4090, Qwen3-0.6B chat, x4).

STATUS: EXPLORATORY_UNREGISTERED (Training approved by the author for this arm ONLY on 2026-11-30 19:43 PT;
pre-committed BEFORE running; zero ARN/StoryAnalogy text stored in repo/JSON/logs; stdout emits allow-listed
`[ITEM145 ...]` and `[TOGGLE_GUARD ...]` lines only).
ORIGIN NOTE (mandatory): This recipe was suggested by the referee and is a guess to test, not an expected result.

Exact Specification:
  - Student: `Qwen/Qwen3-0.6B` chat, `x4` (240 steps, warmup 32), seeds `101..105`, frozen pre-warmed heads.
  - Loss: `1.0 * CE(next_word) + 0.40 * JPL_align(target)` computed on the exact same 4-passage batch & single
    forward pass (`torch.autocast("cuda", dtype=torch.bfloat16)`), `LoRA r=16`, `lr=1.5e-4`, `4,907` passages,
    committed target pack `targets_item102_wave1_targets_256.npz` (SHA-256 `85e357c6...`).
  - Trained arms: `mixed_T1` (Gemma T1 target) and `mixed_T1s` (shuffled Gemma T1s twin).
  - Reference arms (reused from saved Item 102 `120c` frozen `x4` adapters + untouched base):
      `base`, `T1_x4` (`x4_T1_s101..105.pt`), `plain_ce_x4` (`x4_plain_ce_s101..105.pt`).
  - Measures: ARN all 4 partitions + total + surface slope (`raw` & `chat`), StoryAnalogy (`360`), next-word
    `cv2` NLL (`arm - base`, negative = better) on `wm234`, `fl295` conclusion, `brand_new`, `code_eval`,
    plus `fro` and `kl_on` for every run. Saves per-item hit & margin vectors outside git on `dreamer`.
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

MODEL_ID = "Qwen/Qwen3-0.6B"
EXPECTED_TARGETS_SHA = "85e357c64fdfce9fc5b85f92b96a0a26dab9ef95d41e7db4c27ebd13d273b798"
SEEDS = (101, 102, 103, 104, 105)
STEPS_X4 = 240
WARMUP_X4 = 32
CE_WEIGHT = 1.0
JPL_WEIGHT = 0.40
PARTITIONS = S0.PARTITIONS


def _sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def train_mixed_arm(
    model,
    tok,
    t_npz,
    target_arm: str,
    seed: int,
    steps: int = STEPS_X4,
    warmup_steps: int = WARMUP_X4,
    n_code_tr: int = 1596,
    ce_weight: float = CE_WEIGHT,
    jpl_weight: float = JPL_WEIGHT,
    grad_log_every: int = 20,
):
    """Exact Item 102 120c recipe (frozen pre-warmed heads) with loss = ce_weight * CE + jpl_weight * JPL_align.
    Read-only per-term gradient norms are logged every `grad_log_every` steps without altering training updates."""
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
    wrappers_raw, lora_params = [], []
    for li in p2.ACTIVE_LAYERS:
        layer = model.model.layers[li]
        for mname, parent, attr in (("o_proj", layer.self_attn, "o_proj"), ("down_proj", layer.mlp, "down_proj")):
            w = p2.ToggleLoRALinear(getattr(parent, attr), r=rank, alpha=float(rank))
            setattr(parent, attr, w)
            wrappers_raw.append((f"L{li}.{mname}", parent, attr, w))
            lora_params.extend([w.lora_A, w.lora_B])

    jpl_tgts, std_meta = I102._build_arm_targets(t_npz, target_arm, seed)
    jpl_mlps = {}
    for dep in DEPTHS:
        d_out = int(jpl_tgts[dep].shape[1])
        mm = p2.DiscardableTransitionMLP(d_in=1024, d_hid=max(512, d_out), d_out=d_out).to(dev)
        jpl_mlps[dep] = mm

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
    tokens_seen, passages_seen = 0, 0
    ce_step0 = ce_final = jpl_step0 = jpl_final = tot_step0 = tot_final = None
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
            lbl = torch.full((len(batch), ml), -100, dtype=torch.long, device=dev)
            for bi, (ids, _, _) in enumerate(batch):
                t_ids = torch.from_numpy(ids).to(dev)
                inp[bi, : len(ids)] = t_ids
                att[bi, : len(ids)] = 1
                lbl[bi, : len(ids)] = t_ids

            cap = {}
            hks = [
                model.model.layers[DEPTH_TO_BLOCK[dep]].register_forward_hook(
                    lambda _m, _i, out, idx=DEPTH_TO_BLOCK[dep]: cap.__setitem__(idx, out[0] if isinstance(out, tuple) else out)
                )
                for dep in DEPTHS
            ]
            try:
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    lg = model(input_ids=inp, attention_mask=att, use_cache=False).logits
                ce_loss = F.cross_entropy(lg[:, :-1, :].float().reshape(-1, lg.size(-1)), lbl[:, 1:].reshape(-1), ignore_index=-100)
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
                total_loss = ce_weight * ce_loss + jpl_weight * jpl_loss
                cval, jval, tval = float(ce_loss.item()), float(jpl_loss.item()), float(total_loss.item())
                if (step % grad_log_every == 0) or (step == steps - 1):
                    # Read-only per-term gradient norm telemetry (Referee Note 145b); zero effect on .grad or RNG
                    g_ce = torch.autograd.grad(ce_weight * ce_loss, lora_params, retain_graph=True)
                    g_jpl = torch.autograd.grad(jpl_weight * jpl_loss, lora_params, retain_graph=True)
                    ce_sq = sum(float(g.detach().float().pow(2).sum().item()) for g in g_ce)
                    jpl_sq = sum(float(g.detach().float().pow(2).sum().item()) for g in g_jpl)
                    dot = sum(float((gc_.detach().float() * gj_.detach().float()).sum().item()) for gc_, gj_ in zip(g_ce, g_jpl))
                    ce_gn = math.sqrt(max(0.0, ce_sq))
                    jpl_gn = math.sqrt(max(0.0, jpl_sq))
                    cos_cj = dot / max(1e-12, ce_gn * jpl_gn)
                    term_grad_samples.append({
                        "step": int(step),
                        "ce_weighted_grad_norm": round(ce_gn, 6),
                        "jpl_weighted_grad_norm": round(jpl_gn, 6),
                        "ratio_ce_over_jpl": round(ce_gn / max(1e-12, jpl_gn), 5),
                        "jpl_norm_share": round(jpl_gn / max(1e-12, ce_gn + jpl_gn), 5),
                        "grad_cos_ce_vs_jpl": round(cos_cj, 5),
                    })
                    del g_ce, g_jpl
                total_loss.backward()
            finally:
                for hk in hks:
                    hk.remove()
            del inp, att, lbl, lg, cap

            if step == 0:
                ce_step0, jpl_step0, tot_step0 = round(cval, 6), round(jval, 6), round(tval, 6)
            ce_final, jpl_final, tot_final = round(cval, 6), round(jval, 6), round(tval, 6)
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
        diag = {
            "arm": f"mixed_{target_arm}",
            "target_arm": target_arm,
            "ce_weight": float(ce_weight),
            "jpl_weight": float(jpl_weight),
            "seed": int(seed),
            "steps": int(steps),
            "warmup_steps": int(warmup_steps),
            "passages_seen": int(passages_seen),
            "tokens_seen": int(tokens_seen),
            "passes_over_data": round(float(passages_seen / float(n_pass_tot)), 5),
            "freeze_heads_after_prewarm": True,
            "prewarm_mlp_fit": prewarm_fit,
            "ce_loss_step0": ce_step0, "ce_loss_final": ce_final,
            "jpl_loss_step0": jpl_step0, "jpl_loss_final": jpl_final,
            "total_loss_step0": tot_step0, "total_loss_final": tot_final,
            "grad_clip_active_frac": round(float(grad_clip_steps / max(1, len(grad_norms))), 5),
            "grad_norm_mean": round(float(np.mean(grad_norms)), 5),
            "per_term_grad_summary": {
                "n_sampled_steps": len(term_grad_samples),
                "mean_ce_weighted_grad_norm": round(float(np.mean([x["ce_weighted_grad_norm"] for x in term_grad_samples])), 6) if term_grad_samples else None,
                "mean_jpl_weighted_grad_norm": round(float(np.mean([x["jpl_weighted_grad_norm"] for x in term_grad_samples])), 6) if term_grad_samples else None,
                "mean_ratio_ce_over_jpl": round(float(np.mean([x["ratio_ce_over_jpl"] for x in term_grad_samples])), 5) if term_grad_samples else None,
                "mean_jpl_norm_share": round(float(np.mean([x["jpl_norm_share"] for x in term_grad_samples])), 5) if term_grad_samples else None,
                "mean_grad_cos_ce_vs_jpl": round(float(np.mean([x["grad_cos_ce_vs_jpl"] for x in term_grad_samples])), 5) if term_grad_samples else None,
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
    print(f"[ITEM145] base raw_tot={base_ref['arn_raw']['total']:.4f} chat_tot={base_ref['arn_chat']['total']:.4f} wm234={base_ref['wm234_cv2']:.4f}", flush=True)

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
    arms_spec = [
        ("mixed_T1", "train", "T1"),
        ("mixed_T1s", "train", "T1s"),
        ("T1_x4", "reuse", "x4_T1"),
        ("plain_ce_x4", "reuse", "x4_plain_ce"),
    ]
    arm_evals, arm_diags, arm_summaries = {}, {}, {}

    for aname, mode, tag in arms_spec:
        arm_evals[aname], arm_diags[aname] = [], []
        for sd in SEEDS:
            if mode == "reuse":
                pt_p = reuse_dir / f"{tag}_s{sd}.pt"
                assert pt_p.exists(), f"Missing reusable 120c adapter: {pt_p}"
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
                    st, dg = train_mixed_arm(model, tok, t_npz, target_arm=tag, seed=sd, n_code_tr=n_code_tr)
                    torch.save(st, pt_p)
                    dg_p.write_text(json.dumps(dg, indent=2) + "\n", encoding="utf-8")

            wrappers = s1.attach_lora_wrappers(model, rank=16)
            try:
                b_scales = s1.load_adapter_into_wrappers(wrappers, st, dev)
                tg = s1.verify_lora_toggle_guard(model, wrappers, b_scales, guard_tuple, dev, label=f"145:{aname}_s{sd}")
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
                "passage_boot_ci": I102._boot_nll_diff_ci(mi_d, bs["item_tok"], I102._det_seed(f"145|{aname}|{ds_k}|{sn}")),
            }
        sa_h = np.stack([e["storyanalogy"]["hit"] for e in evs], axis=0)
        sa_m = np.stack([e["storyanalogy"]["margin"] for e in evs], axis=0)
        hits_cache[f"{aname}__sa_hit"] = sa_h.astype(np.uint8)
        hits_cache[f"{aname}__sa_margin"] = sa_m.astype(np.float32)
        s_rec["storyanalogy"] = {
            "acc_seed_t": I102._five_seed_t_ci([float(sa_h[i].mean()) for i in range(len(SEEDS))]),
            "margin_seed_t": I102._five_seed_t_ci([float(sa_m[i].mean()) for i in range(len(SEEDS))]),
            "delta_acc_vs_base_item_boot": S0._paired_boot_diff_ci(sa_h.mean(axis=0), base_ev["storyanalogy"]["hit"], I102._det_seed(f"145|{aname}|sa")),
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
                    "delta_vs_base_item_boot": S0._paired_boot_diff_ci(mi_h[mk], bh[mk], I102._det_seed(f"145|{aname}|{fmt}|{pname}")),
                }
            tv = [float(h_arr[i].mean()) for i in range(len(SEEDS))]
            f_rec["total"] = {
                "acc_seed_t": I102._five_seed_t_ci(tv),
                "delta_vs_base_seed_t": I102._five_seed_t_ci([v - float(bh.mean()) for v in tv]),
                "delta_vs_base_item_boot": S0._paired_boot_diff_ci(mi_h, bh, I102._det_seed(f"145|{aname}|{fmt}|total")),
            }
            slp_v = [float(h_arr[i, masks["near_vs_far"]].mean() - h_arr[i, masks["far_vs_near"]].mean()) for i in range(len(SEEDS))]
            b_slp = float(bh[masks["near_vs_far"]].mean() - bh[masks["far_vs_near"]].mean())
            f_rec["surface_slope"] = {
                "slope_seed_t": I102._five_seed_t_ci(slp_v),
                "delta_vs_base_seed_t": I102._five_seed_t_ci([v - b_slp for v in slp_v]),
                "delta_vs_base_item_boot": S0._paired_boot_slope_diff_ci(
                    mi_h[masks["near_vs_far"]], bh[masks["near_vs_far"]],
                    mi_h[masks["far_vs_near"]], bh[masks["far_vs_near"]],
                    I102._det_seed(f"145|{aname}|{fmt}|slope"),
                ),
            }
            s_rec[fmt] = f_rec
        arm_summaries[aname] = s_rec
        rt = s_rec["arn_raw"]["total"]
        ct = s_rec["arn_chat"]["total"]
        print(
            f"[ITEM145] {aname:11s} | fro={s_rec['fro']['mean']:.3f} kl_on={s_rec['kl_on']['mean']:.4f} | "
            f"wm_d={s_rec['nll_vs_base']['wm234__all_tokens']['seed_t_ci']['mean']:+.4f} "
            f"fl_d={s_rec['nll_vs_base']['fl295__conclusion_tokens']['seed_t_ci']['mean']:+.4f} | "
            f"raw_tot={rt['acc_seed_t']['mean']:.4f} ({rt['delta_vs_base_item_boot']['obs']:+.4f} {rt['delta_vs_base_item_boot']['ci95']}) | "
            f"chat_tot={ct['acc_seed_t']['mean']:.4f} ({ct['delta_vs_base_item_boot']['obs']:+.4f}) | SA={s_rec['storyanalogy']['acc_seed_t']['mean']:.4f}",
            flush=True,
        )

    # Paired contrasts for mixed_T1 vs mixed_T1s, vs T1_x4, vs plain_ce_x4
    contrasts = {}
    for fmt in ("arn_raw", "arn_chat"):
        m1 = np.stack([e[fmt]["hit"] for e in arm_evals["mixed_T1"]], axis=0)
        contrasts[fmt] = {}
        for ref_arm in ("mixed_T1s", "T1_x4", "plain_ce_x4"):
            r_arr = np.stack([e[fmt]["hit"] for e in arm_evals[ref_arm]], axis=0)
            st = I102._five_seed_t_ci([float(m1[i].mean() - r_arr[i].mean()) for i in range(len(SEEDS))])
            bt = S0._paired_boot_diff_ci(m1.mean(axis=0), r_arr.mean(axis=0), I102._det_seed(f"145|c|{fmt}|{ref_arm}"))
            contrasts[fmt][f"mixed_T1_minus_{ref_arm}_total"] = {
                "seed_t_ci": st, "item_boot_ci": bt,
                "both_cis_gt_0": bool(st["sig_gt_0"] and bt["sig_gt_0"]),
            }

    np.savez_compressed(args.out_dir / "item145_mixed_recipe_hits_local.npz", **hits_cache)
    rep = {
        "status": "COMPLETE",
        "exploratory_only": True,
        "item": "Item 145 (Addition 3) — Mixed Recipe (1.0*CE + 0.40*JPL on T1 vs T1s, Qwen3-0.6B Chat x4, Frozen Heads)",
        "recipe_origin_note": "Suggested by the referee; a guess to test, not an expected result.",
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
        "base_reference": base_ref,
        "arms": arm_summaries,
        "paired_contrasts_total_arn": contrasts,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
    print(f"[ITEM145] ALL_DONE out={args.out_json.name} elapsed_s={rep['elapsed_sec']}", flush=True)


if __name__ == "__main__":
    main()
