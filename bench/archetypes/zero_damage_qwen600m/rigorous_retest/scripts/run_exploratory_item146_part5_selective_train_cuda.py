#!/usr/bin/env python3
"""
Exploratory Item 146 Part 5 (Author Go-Ahead, 2026-11-30 20:05 PT) — Selective Training
(dreamer RTX 4090, Qwen3-0.6B chat, x4, seeds 101-105, frozen pre-warmed heads).

STATUS: EXPLORATORY_UNREGISTERED (Training approved by the author for THESE ARMS ONLY on 2026-11-30 20:05 PT;
pre-committed BEFORE running; runs strictly AFTER Parts 1-3 with `--best-band` chosen and logged with rationale
before launch; zero ARN/StoryAnalogy text stored in repo/JSON/logs; stdout emits allow-listed
`[ITEM146_P5 ...]` and `[TOGGLE_GUARD ...]` lines only).
ORIGIN NOTE (mandatory): These selective-training recipes are guesses to test, not expected results.

Arms (each with its T1s shuffled twin, x4 = 240 steps, warmup 32, seeds 101-105, frozen pre-warmed heads):
  - 5a (`band_<best>_T1`, `band_<best>_T1s`): LoRA restricted strictly to the best band from Part 1
       (`--best-band`, with `--best-band-rationale` logged in JSON; asserts band has layers <= 23 so alignment
       gradients reach it; alignment depths 30/50/70/85% as in Item 102).
  - 5b (`d70_only_T1`, `d70_only_T1s`): Full LoRA (L2..L27), Gemma target at `d70` (block 19) ONLY;
       loss divided by `len(active_depths)=1` (4x Item 102 per-depth weight); zero loss term at d30/d50/d85.
  - 5c (`d50_d70_only_T1`, `d50_d70_only_T1s`): Full LoRA (L2..L27), Gemma target at `d50` & `d70`
       (blocks 14, 19) ONLY; loss divided by `len(active_depths)=2` (2x Item 102 per-depth weight).
  - 5d (`d70_only_w1over4_T1`, `d70_only_w1over4_T1s`; Referee Addition 2026-11-30, author may strike):
       Full LoRA (L2..L27), Gemma target at `d70` ONLY, loss divided by `4.0` (1/4 Item 102 per-depth weight).
  - 5e (`d50_d70_only_w1over4_T1`, `d50_d70_only_w1over4_T1s`; Referee Addition 2026-11-30, author may strike):
       Full LoRA (L2..L27), Gemma target at `d50` & `d70` ONLY, loss divided by `4.0` (1/4 per-depth weight each).
  - 5f (`d30_only_w1over4_T1`, `d30_only_w1over4_T1s`; Author Addition 2026-11-30 20:48 PT, referee proposal):
       Full LoRA (L2..L27), Gemma target at `d30` (block 8) ONLY, loss divided by `4.0` (1/4 Item 102 weight).
  - 5g (`d30_d50_only_w1over4_T1`, `d30_d50_only_w1over4_T1s`; Author Addition 2026-11-30 20:48 PT, referee proposal):
       Full LoRA (L2..L27), Gemma target at `d30` & `d50` (blocks 8, 14) ONLY, loss divided by `4.0` (1/4 each).
  - 5h (`xdepth_s30_t70_w1over4_T1`, `xdepth_s30_t70_w1over4_T1s`; Author Addition 2026-11-30 20:48 PT, referee proposal):
       Full LoRA (L2..L27), CROSS-DEPTH: student read block for `d30` (block 8) taught with Gemma `d70` target,
       no loss term at other depths, loss divided by `4.0` (1/4 weight), pre-warmed head & fit reported.
  - References: untouched `base` and saved full `T1_x4` (`x4_T1_s101..105.pt`).

Measures (identical to Part 3 + fro/kl_on):
  ARN all 4 partitions (hard, easy, far_vs_far, near_vs_near, total, surface_slope; raw & chat),
  StoryAnalogy (360), next-word `cv2` NLL (`arm - base`, negative = better) on `wm234`, `fl295` conclusion,
  and `brand_new`, paired 10k item/passage-bootstrap 95% CIs vs base AND vs full `T1 x4` (plus T1 - T1s),
  fro, kl_on, toggle guards, and per-item hit & margin vectors saved outside git on `dreamer`.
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
PARTITIONS = S0.PARTITIONS

BAND_LAYERS = {
    "L2_8": list(range(2, 9)),
    "L9_14": list(range(9, 15)),
    "L15_19": list(range(15, 20)),
    "L20_23": list(range(20, 24)),
    "L24_27": list(range(24, 28)),
    "L2_19": list(range(2, 20)),
    "L2_23": list(range(2, 24)),
}


def _sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def train_selective_jpl_arm(
    model,
    tok,
    t_npz,
    target_arm: str,
    active_layers: list[int],
    active_depth_pairs: tuple[tuple[int, int], ...],
    seed: int,
    steps: int = STEPS_X4,
    warmup_steps: int = WARMUP_X4,
    n_code_tr: int = 1596,
    loss_divisor: float = None,
):
    """Exact Item 102 120c recipe (frozen pre-warmed heads) generalized to selective LoRA layers and arbitrary
    (student_depth, target_depth) pairings (supporting both depth-matched 5a-5g and cross-depth 5h)."""
    t0 = time.time()
    student_depths = tuple(sd_ for sd_, _ in active_depth_pairs)
    assert len(set(student_depths)) == len(student_depths), f"Duplicate student depths in {active_depth_pairs}"
    div_val = float(len(active_depth_pairs)) if loss_divisor is None else float(loss_divisor)
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    dev = next(model.parameters()).device
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    lr, rank, jpl_w = 1.5e-4, 16, 0.40
    p2 = I102.p2
    s4d = I102.s4d
    s1 = I102.s1
    DEPTH_TO_BLOCK = I102.DEPTH_TO_BLOCK

    max_read_blk = max(DEPTH_TO_BLOCK[s_dep] for s_dep in student_depths)
    assert min(active_layers) <= max_read_blk, f"No LoRA layer <= max read block {max_read_blk}!"

    for prm in model.parameters():
        prm.requires_grad_(False)
    wrappers_raw, lora_params = [], []
    for li in active_layers:
        layer = model.model.layers[li]
        for mname, parent, attr in (("o_proj", layer.self_attn, "o_proj"), ("down_proj", layer.mlp, "down_proj")):
            w = p2.ToggleLoRALinear(getattr(parent, attr), r=rank, alpha=float(rank))
            setattr(parent, attr, w)
            wrappers_raw.append((f"L{li}.{mname}", parent, attr, w))
            lora_params.extend([w.lora_A, w.lora_B])

    all_tgts, std_meta = I102._build_arm_targets(t_npz, target_arm, seed)
    # Key jpl_tgts & jpl_mlps by student_depth so s4d.prewarm_mlps_depths & eval_prewarm_mlp_fit
    # hook DEPTH_TO_BLOCK[student_depth] while regressing onto target_depth's Gemma target!
    jpl_tgts = {s_dep: all_tgts[t_dep] for s_dep, t_dep in active_depth_pairs}
    jpl_mlps = {}
    for s_dep, _ in active_depth_pairs:
        d_out = int(jpl_tgts[s_dep].shape[1])
        jpl_mlps[s_dep] = p2.DiscardableTransitionMLP(d_in=1024, d_hid=max(512, d_out), d_out=d_out).to(dev)

    s4d.prewarm_mlps_depths(model, wrappers_raw, t_npz, jpl_tgts, jpl_mlps, student_depths, pad_id, dev, seed + 888)
    prewarm_fit = s1.eval_prewarm_mlp_fit(model, wrappers_raw, t_npz, jpl_tgts, jpl_mlps, student_depths, pad_id, dev)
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
    loss_step0 = loss_final = None
    grad_norms = []
    grad_clip_steps = 0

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
                    batch.append((ids, pts, {s_dep: jpl_tgts[s_dep][int(pts_o[pi]) : int(pts_o[pi + 1])] for s_dep in student_depths}))
                    tokens_seen += len(ids)
                    passages_seen += 1

            ml = max(len(x[0]) for x in batch)
            inp = torch.full((len(batch), ml), pad_id, dtype=torch.long, device=dev)
            att = torch.zeros((len(batch), ml), dtype=torch.long, device=dev)
            for bi, (ids, _, _) in enumerate(batch):
                inp[bi, : len(ids)] = torch.from_numpy(ids).to(dev)
                att[bi, : len(ids)] = 1

            cap = {}
            hks = [
                model.model.layers[DEPTH_TO_BLOCK[s_dep]].register_forward_hook(
                    lambda _m, _i, out, idx=DEPTH_TO_BLOCK[s_dep]: cap.__setitem__(idx, out[0] if isinstance(out, tuple) else out)
                )
                for s_dep in student_depths
            ]
            try:
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    _ = model.model(input_ids=inp, attention_mask=att, use_cache=False)
                loss = inp.new_tensor(0.0, dtype=torch.float32)
                for s_dep in student_depths:
                    li = DEPTH_TO_BLOCK[s_dep]
                    dh = torch.cat(
                        [cap[li][bi, pts, :].float()[1:] - cap[li][bi, pts, :].float()[:-1] for bi, (_, pts, _) in enumerate(batch)],
                        dim=0,
                    )
                    dz = torch.cat(
                        [torch.from_numpy(ts[s_dep]).to(dev)[1:] - torch.from_numpy(ts[s_dep]).to(dev)[:-1] for _, _, ts in batch],
                        dim=0,
                    )
                    pred = jpl_mlps[s_dep](dh)
                    loss = loss + (
                        (1.0 - F.cosine_similarity(pred, dz, dim=-1).mean())
                        + F.mse_loss(F.normalize(pred, dim=-1), F.normalize(dz, dim=-1))
                    ) / div_val
                lval = float(loss.item())
                (jpl_w * loss).backward()
            finally:
                for hk in hks:
                    hk.remove()
            del inp, att, cap

            if step == 0:
                loss_step0 = round(lval, 6)
            loss_final = round(lval, 6)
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
            "target_arm": target_arm,
            "active_layers": list(active_layers),
            "active_depth_pairs_student_to_target": [[int(s_d), int(t_d)] for s_d, t_d in active_depth_pairs],
            "active_student_blocks": [int(DEPTH_TO_BLOCK[s_d]) for s_d in student_depths],
            "loss_divisor": div_val,
            "per_depth_weight": round(1.0 / div_val, 5),
            "seed": int(seed),
            "steps": int(steps),
            "warmup_steps": int(warmup_steps),
            "passages_seen": int(passages_seen),
            "tokens_seen": int(tokens_seen),
            "freeze_heads_after_prewarm": True,
            "prewarm_mlp_fit": prewarm_fit,
            "loss_step0": loss_step0, "loss_final": loss_final,
            "grad_norm_mean": round(float(np.mean(grad_norms)), 5),
            "grad_clip_active_frac": round(float(grad_clip_steps / max(1, len(grad_norms))), 5),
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


def _attach_and_load_selective(model, state_dict: dict, dev):
    """Attach LoRA wrappers ONLY to layers present in state_dict (works for both band-restricted & full adapters)."""
    p2 = I102.p2
    wrappers = []
    b_scales = []
    for tag, vals in state_dict.items():
        li, mname = P123._parse_tag(tag)
        layer = model.model.layers[li]
        parent = layer.self_attn if mname == "o_proj" else layer.mlp
        r = int(vals["lora_A"].shape[0])
        w = p2.ToggleLoRALinear(getattr(parent, mname), r=r, alpha=float(r)).to(dev)
        with torch.no_grad():
            w.lora_A.copy_(vals["lora_A"].to(dev))
            w.lora_B.copy_(vals["lora_B"].to(dev))
            w.scale = float(vals["scale"])
        setattr(parent, mname, w)
        wrappers.append((tag, parent, mname, w))
        b_scales.append(float(vals["scale"]))
    return wrappers, b_scales


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp263-dir", type=Path, default=I102.EXP263_DIR)
    ap.add_argument("--storyanalogy-json", type=Path, required=True)
    ap.add_argument("--best-band", type=str, required=True, choices=sorted(BAND_LAYERS.keys()))
    ap.add_argument("--best-band-rationale", type=str, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--out-json", type=Path, required=True)
    ap.add_argument("--skip-5de", action="store_true", help="Skip Referee Addition 5d/5e if struck by author")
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

    # Evaluate saved full T1 x4 reference first so every selective arm gets paired CIs vs BOTH base AND full T1 x4
    reuse_dir = args.exp263_dir / "results_item102_wave1_primary_frozen/adapters"
    full_t1_evals, full_t1_diags = [], []
    for sd in SEEDS:
        st = torch.load(reuse_dir / f"x4_T1_s{sd}.pt", map_location="cpu", weights_only=True)
        fro_sq = sum(float(torch.linalg.matrix_norm((v["lora_B"] @ v["lora_A"]).float() * float(v["scale"])).item() ** 2) for v in st.values())
        wrappers, b_scales = _attach_and_load_selective(model, st, dev)
        try:
            tg = s1.verify_lora_toggle_guard(model, wrappers, b_scales, guard_tuple, dev, label=f"146p5:full_T1_x4_s{sd}")
            full_t1_evals.append(_eval_one())
            full_t1_diags.append({"seed": sd, "fro": round(math.sqrt(fro_sq), 5), "kl_on": round(float(tg["all_on_kl_from_base"]), 6), "toggle_verified": bool(tg["verified"])})
        finally:
            s1.detach_lora_wrappers(wrappers)
            del wrappers, st
            gc.collect()
            torch.cuda.empty_cache()

    best_lays = BAND_LAYERS[args.best_band]
    all_lays = list(range(2, 28))
    # Each tuple: (arm_name, target_arm, active_layers, active_depth_pairs [(student_d, target_d)], loss_divisor, convention_desc)
    arms_spec = [
        (f"5a_band_{args.best_band}_T1", "T1", best_lays, ((30, 30), (50, 50), (70, 70), (85, 85)), 4.0, "div_by_4 (1/4 per depth, exact Item 102)"),
        (f"5a_band_{args.best_band}_T1s", "T1s", best_lays, ((30, 30), (50, 50), (70, 70), (85, 85)), 4.0, "div_by_4 (1/4 per depth, exact Item 102)"),
        ("5b_d70_only_T1", "T1", all_lays, ((70, 70),), 1.0, "div_by_len_active (1/1 = 4x Item 102 per-depth weight)"),
        ("5b_d70_only_T1s", "T1s", all_lays, ((70, 70),), 1.0, "div_by_len_active (1/1 = 4x Item 102 per-depth weight)"),
        ("5c_d50_d70_only_T1", "T1", all_lays, ((50, 50), (70, 70)), 2.0, "div_by_len_active (1/2 = 2x Item 102 per-depth weight)"),
        ("5c_d50_d70_only_T1s", "T1s", all_lays, ((50, 50), (70, 70)), 2.0, "div_by_len_active (1/2 = 2x Item 102 per-depth weight)"),
    ]
    if not args.skip_5de:
        arms_spec.extend([
            ("5d_d70_only_w1over4_T1", "T1", all_lays, ((70, 70),), 4.0, "div_by_4 (1/4 per depth, exact Item 102 weight; Referee 5d)"),
            ("5d_d70_only_w1over4_T1s", "T1s", all_lays, ((70, 70),), 4.0, "div_by_4 (1/4 per depth, exact Item 102 weight; Referee 5d)"),
            ("5e_d50_d70_only_w1over4_T1", "T1", all_lays, ((50, 50), (70, 70)), 4.0, "div_by_4 (1/4 per depth each, exact Item 102 weight; Referee 5e)"),
            ("5e_d50_d70_only_w1over4_T1s", "T1s", all_lays, ((50, 50), (70, 70)), 4.0, "div_by_4 (1/4 per depth each, exact Item 102 weight; Referee 5e)"),
        ])
    # Author Addition (2026-11-30 20:48 PT): Early-window (5f, 5g) and Cross-depth (5h), run strictly after 5a-5e
    arms_spec.extend([
        ("5f_d30_only_w1over4_T1", "T1", all_lays, ((30, 30),), 4.0, "div_by_4 (1/4 per depth, exact Item 102 weight; 5f early d30 only)"),
        ("5f_d30_only_w1over4_T1s", "T1s", all_lays, ((30, 30),), 4.0, "div_by_4 (1/4 per depth, exact Item 102 weight; 5f early d30 only)"),
        ("5g_d30_d50_only_w1over4_T1", "T1", all_lays, ((30, 30), (50, 50)), 4.0, "div_by_4 (1/4 per depth each, exact Item 102 weight; 5g early d30+d50)"),
        ("5g_d30_d50_only_w1over4_T1s", "T1s", all_lays, ((30, 30), (50, 50)), 4.0, "div_by_4 (1/4 per depth each, exact Item 102 weight; 5g early d30+d50)"),
        ("5h_xdepth_s30_t70_w1over4_T1", "T1", all_lays, ((30, 70),), 4.0, "div_by_4 (1/4 weight; 5h cross-depth student d30/L8 <- Gemma d70)"),
        ("5h_xdepth_s30_t70_w1over4_T1s", "T1s", all_lays, ((30, 70),), 4.0, "div_by_4 (1/4 weight; 5h cross-depth student d30/L8 <- Gemma d70 shuffled)"),
    ])

    arm_evals, arm_summaries = {}, {}
    arm_summaries["full_T1_x4_ref"] = P123._summarize_setting(full_t1_evals, base_ev, None, masks, "146p5|full_T1_x4_ref")
    arm_summaries["full_T1_x4_ref"]["weight_convention"] = "div_by_4 (1/4 per depth across d30/d50/d70/d85; Item 102 120c)"
    arm_summaries["full_T1_x4_ref"]["fro"] = I102._five_seed_t_ci([d["fro"] for d in full_t1_diags])
    arm_summaries["full_T1_x4_ref"]["kl_on"] = I102._five_seed_t_ci([d["kl_on"] for d in full_t1_diags])

    for aname, tgt, lays, dep_pairs, ldiv, wconv in arms_spec:
        evs, dgs = [], []
        for sd in SEEDS:
            pt_p = args.out_dir / "adapters" / f"{aname}_s{sd}.pt"
            dg_p = args.out_dir / "adapters" / f"{aname}_s{sd}.json"
            if pt_p.exists() and dg_p.exists():
                st = torch.load(pt_p, map_location="cpu", weights_only=True)
                dg = json.loads(dg_p.read_text(encoding="utf-8"))
            else:
                st, dg = train_selective_jpl_arm(
                    model, tok, t_npz, target_arm=tgt, active_layers=lays, active_depth_pairs=dep_pairs,
                    seed=sd, n_code_tr=n_code_tr, loss_divisor=ldiv,
                )
                dg["arm"] = aname
                dg["weight_convention"] = wconv
                torch.save(st, pt_p)
                dg_p.write_text(json.dumps(dg, indent=2) + "\n", encoding="utf-8")

            wrappers, b_scales = _attach_and_load_selective(model, st, dev)
            try:
                tg = s1.verify_lora_toggle_guard(model, wrappers, b_scales, guard_tuple, dev, label=f"146p5:{aname}_s{sd}")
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

        s_rec = P123._summarize_setting(evs, base_ev, full_t1_evals, masks, f"146p5|{aname}")
        s_rec["active_layers"] = lays
        s_rec["active_depth_pairs_student_to_target"] = [[int(s_d), int(t_d)] for s_d, t_d in dep_pairs]
        s_rec["loss_divisor"] = ldiv
        s_rec["per_depth_weight"] = round(1.0 / ldiv, 5)
        s_rec["weight_convention"] = wconv
        s_rec["prewarm_mlp_fit_per_seed"] = [d.get("prewarm_mlp_fit") for d in dgs]
        s_rec["fro"] = I102._five_seed_t_ci([d["fro"] for d in dgs])
        s_rec["kl_on"] = I102._five_seed_t_ci([d["kl_on"] for d in dgs])
        s_rec["toggle_guards_all_passed"] = all(bool(d["toggle_verified"]) for d in dgs)
        arm_summaries[aname] = s_rec

        rt = s_rec["arn_raw"]["total"]
        print(
            f"[ITEM146_P5] {aname:28s} (div={ldiv:.0f}) | fro={s_rec['fro']['mean']:.3f} kl_on={s_rec['kl_on']['mean']:.4f} | "
            f"raw_tot={rt['acc_seed_t']['mean']:.4f} (vb={rt['delta_vs_base_item_boot']['obs']:+.4f} {rt['delta_vs_base_item_boot']['ci95']}) | "
            f"wm={s_rec['nll_vs_base']['wm234']['seed_t_ci']['mean']:+.4f} "
            f"fl={s_rec['nll_vs_base']['fl_conc']['seed_t_ci']['mean']:+.4f} "
            f"bn={s_rec['nll_vs_base']['brand_new']['seed_t_ci']['mean']:+.4f} "
            f"SA={s_rec['storyanalogy']['acc_seed_t']['mean']:.4f}",
            flush=True,
        )

    # Reading-rule T1 - T1s contrasts for each of 5a-5h
    twin_pairs = [
        ("5a_best_band", f"5a_band_{args.best_band}_T1", f"5a_band_{args.best_band}_T1s"),
        ("5b_d70_only", "5b_d70_only_T1", "5b_d70_only_T1s"),
        ("5c_d50_d70_only", "5c_d50_d70_only_T1", "5c_d50_d70_only_T1s"),
    ]
    if not args.skip_5de:
        twin_pairs.extend([
            ("5d_d70_only_w1over4", "5d_d70_only_w1over4_T1", "5d_d70_only_w1over4_T1s"),
            ("5e_d50_d70_only_w1over4", "5e_d50_d70_only_w1over4_T1", "5e_d50_d70_only_w1over4_T1s"),
        ])
    twin_pairs.extend([
        ("5f_d30_only_w1over4", "5f_d30_only_w1over4_T1", "5f_d30_only_w1over4_T1s"),
        ("5g_d30_d50_only_w1over4", "5g_d30_d50_only_w1over4_T1", "5g_d30_d50_only_w1over4_T1s"),
        ("5h_xdepth_s30_t70_w1over4", "5h_xdepth_s30_t70_w1over4_T1", "5h_xdepth_s30_t70_w1over4_T1s"),
    ])
    twin_contrasts = {}
    for prefix, t1_k, t1s_k in twin_pairs:
        twin_contrasts[prefix] = {}
        for fmt in ("arn_raw", "arn_chat"):
            a1 = np.stack([e[f"{fmt}_h"] for e in arm_evals[t1_k]], axis=0)
            a2 = np.stack([e[f"{fmt}_h"] for e in arm_evals[t1s_k]], axis=0)
            st_ci = I102._five_seed_t_ci([float(a1[i].mean() - a2[i].mean()) for i in range(len(SEEDS))])
            bt_ci = S0._paired_boot_diff_ci(a1.mean(axis=0), a2.mean(axis=0), I102._det_seed(f"146p5|twin|{prefix}|{fmt}"))
            twin_contrasts[prefix][fmt] = {
                "T1_minus_T1s_total_seed_t": st_ci,
                "T1_minus_T1s_total_item_boot": bt_ci,
                "gemma_specific_gain_both_cis_gt_0": bool(st_ci["sig_gt_0"] and bt_ci["sig_gt_0"]),
            }

    np.savez_compressed(args.out_dir / "item146_part5_selective_hits_local.npz", **hits_cache)
    rep = {
        "status": "COMPLETE",
        "exploratory_only": True,
        "origin_note": "These selective-training recipes are guesses to test, not expected results.",
        "item": "Item 146 Part 5 — Selective Training (5a Best Band LoRA, 5b d70-only, 5c d50+d70-only; Qwen3-0.6B Chat x4)",
        "sign_convention_nll": "arm_minus_base_cv2_NLL_negative_is_better",
        "zero_arn_text_stored": True,
        "targets_sha256": t_sha,
        "script_sha256": script_sha,
        "best_band_selected_from_part1": args.best_band,
        "best_band_rationale": args.best_band_rationale,
        "base_reference": base_ref,
        "arms": arm_summaries,
        "twin_contrasts_T1_minus_T1s_total": twin_contrasts,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
    print(f"[ITEM146_P5] ALL_DONE out={args.out_json.name} elapsed_s={rep['elapsed_sec']}", flush=True)


if __name__ == "__main__":
    main()
