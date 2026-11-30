#!/usr/bin/env python3
"""
Exploratory Item 102 — Teacher-Choice x Dose Training Grid Wave 1 (dreamer RTX 4090, Qwen3-0.6B).

STATUS: EXPLORATORY (Author-approved 2026-11-30 HARD STOP decision; Item 101 pre-registration,
script SHA-256, and target-file SHA-256 hashes committed BEFORE the first run).
ZERO ARN or StoryAnalogy text stored in repo, JSON, or logs; scoring stays strictly on dreamer.

Protocol (Referee Note Items 101 & 102a-102h):
  - Harness & base: Existing Stage 1 harness (`run_phase_a_isolation_stage1_cuda.py`), `Qwen/Qwen3-0.6B`,
    same 4,907 All-4 training passages, 32,107 clause-end read points, depths `30/50/70/85%` (blocks `8/14/19/23`),
    LoRA rank 16 (`o_proj`, `down_proj` across blocks `2-27`), loss `1 - cos + mse(norm)`, `jpl_w = 0.40`,
    `lr = 1.5e-4`, batch size 4 passages, seeds `101..105`.
  - Arms (`102a`, 9 arms per dose):
      `C0` (consensus = pure_jpl), `C0s` (consensus shuffled = pure_shuf),
      `T1` (gemma_only in common JPL frame k=256), `T1s` (gemma shuffled across passages),
      `T2` (qwen38_only in common JPL frame k=256), `T2s` (qwen38 shuffled across passages),
      `T8` (hybrid: C0 at d30, T1 gemma_only at d50/70/85), `T8s` (built from C0s at d30 & T1s at d50/70/85),
      `plain_ce` (norm-matched to each seed's C0 Frobenius norm at each dose — the norm054 convention).
  - Heads & standardisation (`102b`):
      Each arm/seed gets fresh DiscardableTransitionMLPs (`1024 -> 512 -> 256`), pre-warmed with the identical
      procedure and budget (`s4d.prewarm_mlps_depths`: 240 passages, 250 AdamW steps `lr=2.5e-3`, seed+888),
      THEN FROZEN (excluded from LoRA AdamW). Per-dimension standardisation is computed per target. Both recorded.
  - Doses (`102c`):
      `x1` = 60 steps (warmup 8), `x4` = 240 steps (warmup 32), `x16` = 960 steps (warmup 128); identical schedule shape.
      Exact steps, tokens seen, passages seen, and passes over the 4,907 passages recorded for every arm & dose.
  - Fail-fast Parity Gate (`102d`):
      `C0` at `x1` runs FIRST and MUST reproduce committed `pure_jpl` `world_myth_234_common` cv2 gain (`-0.034451`)
      within `0.002` under `verify_lora_toggle_guard` before ANY other arm runs.
  - PRIMARY outcome (`102e`):
      Formal Logic conclusion tokens (`6,879` tokens, asserting mask SHA-256 `7a167550...`), `cv2` next-word loss, at `x1`:
        `P1 = (T1 - T1s) - (C0 - C0s)`
        `P2 = (T1 - T1s) - (T2 - T2s)`
      Reading `"standout target helps"` ONLY if `P1 < 0` AND `P2 < 0`, each with BOTH 10k passage-bootstrap CI
      and 5-seed t-CI excluding `0`. Otherwise record `"no standout effect at x1"`.
  - Secondary descriptive (`102f`):
      Same contrasts at `x4` & `x16` and for `T8`; share of `plain_ce` gain per Item 43 slice on FL 295 & WM 234-common;
      Item 58 partial-Spearman relationship-map similarity to `gemma4_31b` and to `5-teacher-avg` at blocks `8/14/19/23`;
      StoryAnalogy (`360` MIT items) order-averaged margin & accuracy; ARN surface slope & `far_vs_near` (raw & chat).
  - Damage checks (`102g`):
      Next-word loss on `brand_new_unfamiliar` & `code_eval`, and ARN `near_vs_far` (raw & chat). Flag any `(arm, dose)`
      worse than `base` with both CIs excluding `0`.
"""
import argparse
import csv
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import random
import sys
import time
import zlib

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

SCRIPT_DIR = Path(__file__).resolve().parent
EXP263_DIR = SCRIPT_DIR if (SCRIPT_DIR / "cache").exists() else SCRIPT_DIR.parent
for _p in (
    str(SCRIPT_DIR),
    str(EXP263_DIR),
    str(EXP263_DIR.parent / "exp258_code_lattice"),
    str(EXP263_DIR.parent / "exp257_rigorous"),
):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import eval_rigorous as ev  # noqa: E402
import pillar2_grpo_transition_mlp as p2  # noqa: E402
import run_dev_code_cuda as base258  # noqa: E402
import run_exploratory_item58_relationship_map_cuda_cpu as i58  # noqa: E402
import run_exploratory_stage1_vs_test_s_234_common_cuda as c234  # noqa: E402
import run_exploratory_test_r_relational_structure_cuda as tr_mod  # noqa: E402
import run_exploratory_test_r1_rep_arn_cuda_mlx as r1_mod  # noqa: E402
import run_p2_jpl_5fam_4depth_showdown as s4d  # noqa: E402
import run_phase_a_isolation_stage1_cuda as s1  # noqa: E402

MODEL_ID = "Qwen/Qwen3-0.6B"
DEPTHS = (30, 50, 70, 85)
DEPTH_TO_BLOCK = {30: 8, 50: 14, 70: 19, 85: 23}
SEEDS_DEFAULT = (101, 102, 103, 104, 105)
DOSE_STEPS = {"x1": (60, 8), "x4": (240, 32), "x16": (960, 128)}  # (total_steps, warmup_steps)
ARMS_JPL_BASE = ("C0", "C0s", "T1", "T1s", "T2", "T2s", "T8", "T8s")
ARMS_JPL_WIDE_117E = ("T1w512", "T1w512s", "T1w1024", "T1w1024s")
COMMITTED_234_C0_GAIN = -0.034451
PARITY_TOL = 0.002
EXPECTED_FL_MASK_SHA256 = c234.EXPECTED_FL_CONCLUSION_MASK_SHA256
T_CRIT_DF4 = 2.7764451051977987
R2_PROMPT_TEMPLATE = tr_mod.R2_PROMPT_TEMPLATE
T_GRID = s1.T_GRID
T1_IDX = s1.T1_IDX


def _det_seed(tag: str) -> int:
    return int(zlib.crc32(tag.encode("utf-8")) & 0x7FFFFFFF)


def _sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _five_seed_t_ci(vals) -> dict:
    arr = np.asarray(vals, dtype=np.float64)
    n = len(arr)
    m = float(arr.mean())
    sd = float(arr.std(ddof=1)) if n > 1 else 0.0
    se = sd / math.sqrt(max(1, n))
    tc = T_CRIT_DF4 if n == 5 else (2.776445 if n > 1 else 0.0)
    lo, hi = m - tc * se, m + tc * se
    return {
        "n": int(n),
        "mean": round(m, 6),
        "sd": round(sd, 6),
        "ci95": [round(lo, 6), round(hi, 6)],
        "excludes_zero": bool(lo > 0.0 or hi < 0.0),
        "sig_lt_0": bool(hi < 0.0),
        "sig_gt_0": bool(lo > 0.0),
        "values": [round(float(x), 6) for x in arr],
    }


def _boot_nll_diff_ci(item_diff_vec: np.ndarray, item_tok: np.ndarray, seed: int, n_boot: int = 10000) -> dict:
    """10,000-draw passage-bootstrap CI on token-weighted NLL diff = sum(d_i) / sum(tok_i)."""
    d = np.asarray(item_diff_vec, dtype=np.float64)
    t = np.asarray(item_tok, dtype=np.float64)
    keep = t > 0
    d, t = d[keep], t[keep]
    n = len(d)
    obs = float(d.sum() / max(1.0, t.sum()))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    boots = d[idx].sum(axis=1) / np.maximum(1.0, t[idx].sum(axis=1))
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return {
        "n_passages": int(n),
        "n_tokens": int(t.sum()),
        "obs": round(obs, 6),
        "ci95": [round(float(lo), 6), round(float(hi), 6)],
        "excludes_zero": bool(lo > 0.0 or hi < 0.0),
        "sig_lt_0": bool(hi < 0.0),
        "sig_gt_0": bool(lo > 0.0),
    }


def _boot_ratio_ci(num_vec: np.ndarray, den_vec: np.ndarray, seed: int, n_boot: int = 10000) -> dict:
    """Paired passage-bootstrap CI on ratio sum(num_i) / sum(den_i)."""
    nv = np.asarray(num_vec, dtype=np.float64)
    dv = np.asarray(den_vec, dtype=np.float64)
    n = len(nv)
    obs_den = float(dv.sum())
    if abs(obs_den) < 1e-9:
        return {"obs": None, "ci95": [None, None]}
    obs = float(nv.sum() / obs_den)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    ns = nv[idx].sum(axis=1)
    ds = dv[idx].sum(axis=1)
    valid = np.abs(ds) > 1e-8
    boots = ns[valid] / ds[valid]
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return {"obs": round(obs, 5), "ci95": [round(float(lo), 5), round(float(hi), 5)]}


def _boot_item_mean_diff_ci(a_vals: np.ndarray, b_vals: np.ndarray, seed: int, n_boot: int = 10000) -> dict:
    d = np.asarray(a_vals, dtype=np.float64) - np.asarray(b_vals, dtype=np.float64)
    n = len(d)
    obs = float(d.mean())
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    boots = d[idx].mean(axis=1)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return {
        "n": int(n),
        "obs": round(obs, 5),
        "ci95": [round(float(lo), 5), round(float(hi), 5)],
        "excludes_zero": bool(lo > 0.0 or hi < 0.0),
        "sig_lt_0": bool(hi < 0.0),
        "sig_gt_0": bool(lo > 0.0),
    }


def _build_arm_targets(t_npz, arm: str, seed: int):
    """Build per-depth standardized (and optionally passage-shuffled) targets for `arm` + record stats (102b)."""
    is_shuf = arm.endswith("s")
    base_arm = arm[:-1] if is_shuf else arm
    jpl_tgts = {}
    std_meta = {}
    for dep in DEPTHS:
        if base_arm == "C0":
            raw = t_npz[f"C0_{dep}_tr"].astype(np.float32)
        elif base_arm == "T1":
            raw = t_npz[f"T1_gemma_{dep}_tr"].astype(np.float32)
        elif base_arm == "T2":
            raw = t_npz[f"T2_qwen38_{dep}_tr"].astype(np.float32)
        elif base_arm == "T8":
            raw = (t_npz[f"C0_{dep}_tr"] if dep == 30 else t_npz[f"T1_gemma_{dep}_tr"]).astype(np.float32)
        elif base_arm == "T1w512":
            raw = t_npz[f"T1w512_gemma_{dep}_tr"].astype(np.float32)
        elif base_arm == "T1w1024":
            raw = t_npz[f"T1w1024_gemma_{dep}_tr"].astype(np.float32)
        else:
            raise ValueError(f"Unknown JPL arm: {arm}")

        mu = raw.mean(axis=0, keepdims=True)
        sd = raw.std(axis=0, keepdims=True)
        am = (raw - mu) / (sd + 1e-6)
        std_meta[f"d{dep}"] = {
            "k": int(am.shape[1]),
            "raw_mean_abs_max": round(float(np.max(np.abs(mu))), 6),
            "raw_std_mean": round(float(sd.mean()), 6),
            "std_after_mean": round(float(am.std(axis=0).mean()), 6),
            "shuffled": bool(is_shuf),
        }
        if is_shuf:
            # Exact Stage 1 pure_shuf global row permutation (T8s uses C0s at d30 and T1s at d50/70/85 identically)
            perm = np.random.default_rng(seed + dep + 500).permutation(len(am))
            am = am[perm]
        jpl_tgts[dep] = am
    return jpl_tgts, std_meta


def train_jpl_item102_arm(
    model,
    tok,
    t_npz,
    arm: str,
    seed: int,
    steps: int,
    warmup_steps: int,
    freeze_heads_after_prewarm: bool = True,
    n_code_tr: int = 1596,
):
    """Exact Stage 1 recipe with Item 102b frozen pre-warmed heads and Item 102c dose schedule."""
    t0 = time.time()
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    dev = next(model.parameters()).device
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    lr, rank, jpl_w = 1.5e-4, 16, 0.40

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

    jpl_tgts, std_meta = _build_arm_targets(t_npz, arm, seed)
    jpl_mlps = {}
    mlp_params = []
    for dep in DEPTHS:
        d_out = int(jpl_tgts[dep].shape[1])
        d_hid = max(512, d_out)  # Item 117e: k=256/512 -> d_hid=512; k=1024 -> d_hid=1024 (no rank-512 bottleneck)
        mm = p2.DiscardableTransitionMLP(d_in=1024, d_hid=d_hid, d_out=d_out).to(dev)
        jpl_mlps[dep] = mm
        mlp_params.extend(list(mm.parameters()))

    # Identical pre-warm procedure & budget for EVERY arm (Item 102b)
    s4d.prewarm_mlps_depths(model, wrappers_raw, t_npz, jpl_tgts, jpl_mlps, DEPTHS, pad_id, dev, seed + 888)
    prewarm_fit = s1.eval_prewarm_mlp_fit(model, wrappers_raw, t_npz, jpl_tgts, jpl_mlps, DEPTHS, pad_id, dev)

    # Item 102b: freeze transition heads after pre-warming!
    if freeze_heads_after_prewarm:
        for mm in jpl_mlps.values():
            mm.eval()
            for prm in mm.parameters():
                prm.requires_grad_(False)
        train_params = list(lora_params)
    else:
        train_params = list(lora_params) + list(mlp_params)

    opt = torch.optim.AdamW(train_params, lr=lr, weight_decay=0.01, betas=(0.9, 0.95))
    rng = np.random.default_rng(seed)
    _ = rng.permutation(0)
    _ = rng.permutation(n_code_tr)
    n_pass_tot = len(t_npz["tr_ids_off"]) - 1
    j_perm = rng.permutation(n_pass_tot)
    j_cur = 0

    ids_f, ids_o = t_npz["tr_ids_flat"], t_npz["tr_ids_off"]
    pts_f, pts_o = t_npz["tr_pts_flat"], t_npz["tr_pts_off"]
    tokens_seen = 0
    passages_seen = 0
    loss_step0, loss_final = None, None
    grad_norms = []
    grad_clip_active_steps = 0

    try:
        model.train()
        for step in range(steps):
            frac = step / max(1, steps - 1)
            lr_mul = min(1.0, (step + 1) / float(warmup_steps)) * (0.15 + 0.85 * 0.5 * (1.0 + math.cos(math.pi * frac)))
            opt.param_groups[0]["lr"] = lr * lr_mul
            opt.zero_grad(set_to_none=True)

            # Exact batch construction matching geo_step_with_loss while counting tokens_seen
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

            cap = {}
            hks = [
                model.model.layers[DEPTH_TO_BLOCK[dep]].register_forward_hook(
                    lambda _m, _i, out, idx=DEPTH_TO_BLOCK[dep]: cap.__setitem__(idx, out[0] if isinstance(out, tuple) else out)
                )
                for dep in DEPTHS
            ]
            try:
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    _ = model.model(input_ids=inp, attention_mask=att, use_cache=False)
                loss = inp.new_tensor(0.0, dtype=torch.float32)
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
                    loss = loss + (
                        (1.0 - F.cosine_similarity(pred, dz, dim=-1).mean())
                        + F.mse_loss(F.normalize(pred, dim=-1), F.normalize(dz, dim=-1))
                    ) / float(len(DEPTHS))
                lval = float(loss.item())
                (jpl_w * loss).backward()
            finally:
                for hk in hks:
                    hk.remove()
            del inp, att, cap

            if step == 0:
                loss_step0 = round(lval, 6)
            loss_final = round(lval, 6)
            gn = float(torch.nn.utils.clip_grad_norm_(train_params, 1.0).item())
            grad_norms.append(gn)
            if gn > 1.0:
                grad_clip_active_steps += 1
            opt.step()

        state = {}
        fro_sq = 0.0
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
            "arm": arm,
            "seed": int(seed),
            "steps": int(steps),
            "warmup_steps": int(warmup_steps),
            "passages_seen": int(passages_seen),
            "tokens_seen": int(tokens_seen),
            "passes_over_data": round(float(passages_seen / float(n_pass_tot)), 5),
            "freeze_heads_after_prewarm": bool(freeze_heads_after_prewarm),
            "per_dim_standardization": std_meta,
            "prewarm_mlp_fit": prewarm_fit,
            "grad_clip_max_norm": 1.0,
            "grad_clip_active_steps": int(grad_clip_active_steps),
            "grad_clip_active_frac": round(float(grad_clip_active_steps / max(1, len(grad_norms))), 5),
            "grad_norm_mean": round(float(np.mean(grad_norms)), 5) if grad_norms else 0.0,
            "grad_norm_max": round(float(np.max(grad_norms)), 5) if grad_norms else 0.0,
            "loss_step0": loss_step0,
            "loss_final": loss_final,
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


def train_plain_ce_norm_matched(model, t_npz, pad_id, dev, seed: int, target_fro: float, dose_steps: int, warmup_steps: int):
    """Exact norm054 convention matching target_fro = fro(C0, dose, seed) with scaled schedule."""
    t0 = time.time()
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    for prm in model.parameters():
        prm.requires_grad_(False)
    wrappers_raw, train_params = [], []
    for li in p2.ACTIVE_LAYERS:
        layer = model.model.layers[li]
        for mname, parent, attr in (("o_proj", layer.self_attn, "o_proj"), ("down_proj", layer.mlp, "down_proj")):
            w = p2.ToggleLoRALinear(getattr(parent, attr), r=16, alpha=16.0)
            setattr(parent, attr, w)
            wrappers_raw.append((f"L{li}.{mname}", parent, attr, w))
            train_params.extend([w.lora_A, w.lora_B])

    opt = torch.optim.AdamW(train_params, lr=1.5e-4, weight_decay=0.01, betas=(0.9, 0.95))
    ids_f, ids_o = t_npz["tr_ids_flat"], t_npz["tr_ids_off"]
    n_tot = len(ids_o) - 1
    rng = np.random.default_rng(seed)
    perm, cur = rng.permutation(n_tot), 0
    max_steps = max(240, 2 * int(dose_steps))
    hit_step = max_steps
    tokens_seen = 0
    passages_seen = 0
    loss_step0, loss_final = None, None
    ce_grad_norms = []
    ce_clip_steps = 0
    try:
        model.train()
        for step in range(1, max_steps + 1):
            if step <= dose_steps:
                frac = (step - 1) / max(1, dose_steps - 1)
                lr_mul = min(1.0, step / float(warmup_steps)) * (0.15 + 0.85 * 0.5 * (1.0 + math.cos(math.pi * frac)))
            else:
                lr_mul = 0.50
            opt.param_groups[0]["lr"] = 1.5e-4 * lr_mul
            opt.zero_grad(set_to_none=True)
            batch = []
            while len(batch) < 4:
                if cur >= len(perm):
                    perm, cur = rng.permutation(n_tot), 0
                pi = int(perm[cur])
                cur += 1
                ids = ids_f[int(ids_o[pi]) : int(ids_o[pi + 1])].astype(np.int64)[:512]
                if len(ids) >= 8:
                    batch.append(ids)
                    tokens_seen += len(ids)
                    passages_seen += 1
            ml = max(len(x) for x in batch)
            inp = torch.full((len(batch), ml), pad_id, dtype=torch.long, device=dev)
            att = torch.zeros((len(batch), ml), dtype=torch.long, device=dev)
            lbl = torch.full((len(batch), ml), -100, dtype=torch.long, device=dev)
            for bi, ids in enumerate(batch):
                inp[bi, : len(ids)] = torch.from_numpy(ids).to(dev)
                att[bi, : len(ids)] = 1
                lbl[bi, : len(ids)] = torch.from_numpy(ids).to(dev)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                lg = model(input_ids=inp, attention_mask=att, use_cache=False).logits
            loss = F.cross_entropy(lg[:, :-1, :].float().reshape(-1, lg.size(-1)), lbl[:, 1:].reshape(-1), ignore_index=-100)
            if step == 1:
                loss_step0 = round(float(loss.item()), 6)
            loss_final = round(float(loss.item()), 6)
            loss.backward()
            gn_ce = float(torch.nn.utils.clip_grad_norm_(train_params, 1.0).item())
            ce_grad_norms.append(gn_ce)
            if gn_ce > 1.0:
                ce_clip_steps += 1
            opt.step()
            fro_now = math.sqrt(sum(
                float(torch.linalg.matrix_norm(((w.lora_B @ w.lora_A) * w.scale).detach().float()).item() ** 2)
                for _, _, _, w in wrappers_raw
            ))
            if fro_now >= target_fro:
                fix = target_fro / max(1e-12, fro_now)
                with torch.no_grad():
                    for _, _, _, w in wrappers_raw:
                        w.lora_B.mul_(fix)
                hit_step = step
                break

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
            "arm": "plain_ce",
            "seed": int(seed),
            "target_fro": round(float(target_fro), 5),
            "fro": round(math.sqrt(fro_sq), 5),
            "steps": int(hit_step),
            "passages_seen": int(passages_seen),
            "tokens_seen": int(tokens_seen),
            "passes_over_data": round(float(passages_seen / float(n_tot)), 5),
            "grad_clip_max_norm": 1.0,
            "grad_clip_active_steps": int(ce_clip_steps),
            "grad_clip_active_frac": round(float(ce_clip_steps / max(1, len(ce_grad_norms))), 5),
            "grad_norm_mean": round(float(np.mean(ce_grad_norms)), 5) if ce_grad_norms else 0.0,
            "grad_norm_max": round(float(np.max(ce_grad_norms)), 5) if ce_grad_norms else 0.0,
            "loss_step0": loss_step0,
            "loss_final": loss_final,
            "elapsed_sec": round(time.time() - t0, 1),
        }
        return state, diag
    except Exception:
        for _, parent, attr, w in wrappers_raw:
            setattr(parent, attr, w.base)
        raise
    finally:
        del wrappers_raw, opt
        gc.collect()
        torch.cuda.empty_cache()


@torch.no_grad()
def eval_nll_slices_fp32(model, seqs: list, pts_list: list, slice_masks: dict, pad_id: int, dev, batch_size: int = 8):
    """Exact FP32 cv2 + raw NLL scoring strictly on t >= pts[0], with arbitrary boolean token slices (Item 43 / 102e)."""
    model.eval()
    n_items = len(seqs)
    nT = len(T_GRID)
    snames = list(slice_masks.keys())
    item_nll = {sn: np.zeros((n_items, nT), dtype=np.float64) for sn in snames}
    item_tok = {sn: np.zeros(n_items, dtype=np.int64) for sn in snames}

    for st in range(0, n_items, batch_size):
        batch = seqs[st : st + batch_size]
        ml = max(len(x) for x in batch)
        inp = torch.full((len(batch), ml), pad_id, dtype=torch.long, device=dev)
        att = torch.zeros((len(batch), ml), dtype=torch.long, device=dev)
        for bi, ids in enumerate(batch):
            inp[bi, : len(ids)] = torch.tensor(ids, dtype=torch.long, device=dev)
            att[bi, : len(ids)] = 1
        logits = model(input_ids=inp, attention_mask=att, use_cache=False).logits
        for bi, ids in enumerate(batch):
            gi = st + bi
            L = len(ids)
            fp = int(pts_list[gi][0]) if pts_list is not None else 0
            L_sc = max(0, (L - 1) - fp)
            if L_sc == 0:
                continue
            lg = logits[bi, fp : L - 1].float()  # (L_sc, V)
            tgt = inp[bi, fp + 1 : L]
            tgt_lg = lg.gather(1, tgt.unsqueeze(1)).squeeze(1)
            # Compute per-token NLL across T_GRID once
            nll_mat = np.empty((L_sc, nT), dtype=np.float64)
            for ti, T in enumerate(T_GRID):
                invT = 1.0 / T
                nll_mat[:, ti] = (torch.logsumexp(lg * invT, dim=-1) - tgt_lg * invT).cpu().numpy()
            for sn in snames:
                m = slice_masks[sn][gi]
                cnt = int(m.sum())
                item_tok[sn][gi] = cnt
                if cnt > 0:
                    item_nll[sn][gi] = nll_mat[m].sum(axis=0)
        del logits, inp, att
    torch.cuda.empty_cache()

    folds = np.array([i % 2 for i in range(n_items)], dtype=np.int32)
    # Fit 2-fold cv2 temperatures on `all_tokens` (exact Item 43 / Stage 1 convention: shared model temperature!)
    all_nll = item_nll["all_tokens"]
    all_tok = item_tok["all_tokens"]
    cv2_ti = []
    for f in (0, 1):
        tr_m = folds != f
        ti = int(np.argmin(all_nll[tr_m].sum(axis=0) / max(1, int(all_tok[tr_m].sum()))))
        cv2_ti.append(ti)

    out = {"cv2_T": [T_GRID[cv2_ti[0]], T_GRID[cv2_ti[1]]], "slices": {}}
    for sn in snames:
        mat = item_nll[sn]
        tk = item_tok[sn]
        tot_tok = int(tk.sum())
        cv2_sums = np.zeros(n_items, dtype=np.float64)
        for f in (0, 1):
            te_m = folds == f
            cv2_sums[te_m] = mat[te_m, cv2_ti[f]]
        raw_sums = mat[:, T1_IDX]
        out["slices"][sn] = {
            "n_tokens": tot_tok,
            "nll_raw": round(float(raw_sums.sum() / max(1, tot_tok)), 6),
            "nll_cv2": round(float(cv2_sums.sum() / max(1, tot_tok)), 6),
            "item_raw_sum": raw_sums,
            "item_cv2_sum": cv2_sums,
            "item_tok": tk,
        }
    return out


@torch.no_grad()
def eval_item58_rsa_one_model(model, rsa_ds: dict, pad_id: int, dev, batch_size: int = 8) -> dict:
    """Compute Item 58 full-width (1024-d) type-mean-removed partial Spearman RSA to S_gemma & S_teacher_avg5."""
    from scipy.stats import rankdata

    model.eval()
    out = {}
    for ds_key, info in rsa_ds.items():
        seqs, pts_l = info["seqs"], info["pts_l"]
        cap = {}
        hks = [
            model.model.layers[DEPTH_TO_BLOCK[dep]].register_forward_hook(
                lambda _m, _i, o, d=dep: cap.__setitem__(d, (o[0] if isinstance(o, tuple) else o).detach().float())
            )
            for dep in DEPTHS
        ]
        by_dep = {d: [] for d in DEPTHS}
        try:
            for st in range(0, len(seqs), batch_size):
                b_s = seqs[st : st + batch_size]
                b_p = pts_l[st : st + batch_size]
                ml = max(len(x) for x in b_s)
                inp = torch.full((len(b_s), ml), pad_id, dtype=torch.long, device=dev)
                att = torch.zeros((len(b_s), ml), dtype=torch.long, device=dev)
                for bi, s in enumerate(b_s):
                    inp[bi, : len(s)] = torch.tensor(s, dtype=torch.long, device=dev)
                    att[bi, : len(s)] = 1
                cap.clear()
                _ = model.model(input_ids=inp, attention_mask=att, use_cache=False)
                for d in DEPTHS:
                    H = cap[d]
                    for bi, ps in enumerate(b_p):
                        by_dep[d].append(H[bi, ps, :].cpu().numpy())
                del inp, att
                cap.clear()
        finally:
            for hk in hks:
                hk.remove()

        ds_out = {}
        wi_i, wi_j = info["wi_i"], info["wi_j"]
        ac_i, ac_j = info["ac_i"], info["ac_j"]
        z_wi, z_ac = info["z_wi"], info["z_ac"]
        tkeys = info["type_keys"]

        for d in DEPTHS:
            X = np.concatenate(by_dep[d], axis=0)
            S = i58._type_mean_removed_cosine(X, tkeys)
            r_wi = rankdata(S[wi_i, wi_j]).astype(np.float64)
            r_wi = (r_wi - r_wi.mean()) / max(1e-12, r_wi.std())
            r_ac = rankdata(S[ac_i, ac_j]).astype(np.float64)
            r_ac = (r_ac - r_ac.mean()) / max(1e-12, r_ac.std())
            d_res = {}
            for ref_name in ("gemma4_31b", "teacher_avg5"):
                rv_wi, rv_ac = info["ref_ranks"][d][ref_name]
                raw_wi, part_wi = i58._spearman_and_partial(r_wi, rv_wi, z_wi)
                raw_ac, part_ac = i58._spearman_and_partial(r_ac, rv_ac, z_ac)
                d_res[ref_name] = {
                    "within_raw": raw_wi,
                    "within_partial": part_wi,
                    "across_raw": raw_ac,
                    "across_partial": part_ac,
                }
            ds_out[f"d{d}"] = d_res
        out[ds_key] = ds_out
    torch.cuda.empty_cache()
    return out


@torch.no_grad()
def eval_ab_prompts_fp32(model, prompt_id_pairs: list, tok_A: int, tok_B: int, pad_id: int, dev, batch_size: int = 16):
    """Evaluate N items x 2 orders (`AB`, `BA`) returning `diff_ab` (N, 2) = `logit(A) - logit(B)` in FP32."""
    model.eval()
    flat = []
    for p_ab, p_ba in prompt_id_pairs:
        flat.append(p_ab)
        flat.append(p_ba)
    diffs = np.empty(len(flat), dtype=np.float64)
    # Sort by length for minimal padding waste
    order = np.argsort([len(x) for x in flat])
    for st in range(0, len(order), batch_size):
        idxs = order[st : st + batch_size]
        b = [flat[i] for i in idxs]
        ml = max(len(x) for x in b)
        inp = torch.full((len(b), ml), pad_id, dtype=torch.long, device=dev)
        att = torch.zeros((len(b), ml), dtype=torch.long, device=dev)
        lens = []
        for bi, ids in enumerate(b):
            inp[bi, : len(ids)] = torch.tensor(ids, dtype=torch.long, device=dev)
            att[bi, : len(ids)] = 1
            lens.append(len(ids) - 1)
        lg = model(input_ids=inp, attention_mask=att, use_cache=False).logits
        for bi, (orig_i, last_p) in enumerate(zip(idxs, lens)):
            v = lg[bi, last_p].float()
            diffs[orig_i] = float((v[tok_A] - v[tok_B]).item())
        del lg, inp, att
    torch.cuda.empty_cache()
    arr = diffs.reshape(len(prompt_id_pairs), 2)
    margin = 0.5 * (arr[:, 0] - arr[:, 1])
    hit = (margin > 0.0).astype(np.float64)
    return arr, margin, hit


def _load_arn_prompts(arn_csv: Path, tok):
    """Load ARN triples locally on dreamer via r1_mod.load_arn_csv (NEVER logged or stored in repo)."""
    rows, _arn_meta = r1_mod.load_arn_csv(arn_csv)
    cats = np.array([r["category"] for r in rows])
    raw_pairs, chat_pairs = [], []
    for r in rows:
        p_ab = R2_PROMPT_TEMPLATE.format(anchor=r["query"], cand_a=r["analogy"], cand_b=r["distractor"])
        p_ba = R2_PROMPT_TEMPLATE.format(anchor=r["query"], cand_a=r["distractor"], cand_b=r["analogy"])
        raw_pairs.append((tok.encode(p_ab, add_special_tokens=False), tok.encode(p_ba, add_special_tokens=False)))
        c_ab = tok.apply_chat_template(
            [{"role": "user", "content": p_ab.replace("\nAnswer: Option", "\nRespond with only A or B.")}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        ) + "Option"
        c_ba = tok.apply_chat_template(
            [{"role": "user", "content": p_ba.replace("\nAnswer: Option", "\nRespond with only A or B.")}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        ) + "Option"
        chat_pairs.append((tok.encode(c_ab, add_special_tokens=False), tok.encode(c_ba, add_special_tokens=False)))
    return cats, raw_pairs, chat_pairs


def _load_storyanalogy_prompts(sa_json: Path, tok):
    raw = json.loads(sa_json.read_text(encoding="utf-8"))
    pairs = []
    for row in raw:
        choices = row["choices"]
        types = row["types"]
        ans = int(row["answer"])
        assert types[ans] == "target"
        noun_i = [j for j, t in enumerate(types) if t == "noun"][0]
        q = str(row["source"]).strip()
        a = str(choices[ans]).strip()
        d = str(choices[noun_i]).strip()
        p_ab = R2_PROMPT_TEMPLATE.format(anchor=q, cand_a=a, cand_b=d)
        p_ba = R2_PROMPT_TEMPLATE.format(anchor=q, cand_a=d, cand_b=a)
        pairs.append((tok.encode(p_ab, add_special_tokens=False), tok.encode(p_ba, add_special_tokens=False)))
    return pairs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--targets-npz", type=Path, required=True)
    ap.add_argument("--wide-targets-npz", type=Path, default=None, help="Optional Item 117e T1w512/T1w1024 targets NPZ")
    ap.add_argument("--expected-wide-sha256", type=str, default=None)
    ap.add_argument("--rsa-ref-npz", type=Path, required=True)
    ap.add_argument("--donors-npz", type=Path, default=EXP263_DIR / "cache/test_s_frozen_donors_22_30_50.npz")
    ap.add_argument("--arn-csv", type=Path, default=EXP263_DIR / "cache/arn_dataset.csv")
    ap.add_argument("--storyanalogy-json", type=Path, required=True)
    ap.add_argument("--doses", type=str, default="x1,x4,x16")
    ap.add_argument("--seeds", type=str, default="101,102,103,104,105")
    ap.add_argument("--freeze-heads-after-prewarm", choices=("true", "false"), default="true")
    ap.add_argument("--allow-frozen-parity-baseline", action="store_true", help="Only set if author explicitly approves Option A (frozen heads -0.031423 after unfrozen parity 0.000105)")
    ap.add_argument("--out-dir", type=Path, default=EXP263_DIR / "results_item102_wave1")
    ap.add_argument("--out-json", type=Path, default=EXP263_DIR / "results_item102_wave1/exploratory_item102_teacher_dose_grid_report.json")
    ap.add_argument("--expected-targets-sha256", type=str, default=None)
    ap.add_argument("--batch-size-nll", type=int, default=8)
    ap.add_argument("--batch-size-ab", type=int, default=16)
    args = ap.parse_args()

    t_all = time.time()
    freeze_heads_flag = (args.freeze_heads_after_prewarm == "true")
    doses = [d.strip() for d in args.doses.split(",") if d.strip()]
    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    for d in doses:
        assert d in DOSE_STEPS, f"Unknown dose {d}"
    assert doses[0] == "x1", "Item 102d requires x1 (C0 parity gate) to run first!"

    targets_sha = _sha256_file(args.targets_npz)
    rsa_sha = _sha256_file(args.rsa_ref_npz)
    wide_sha = None
    if args.expected_targets_sha256:
        assert targets_sha == args.expected_targets_sha256, f"Targets SHA mismatch: {targets_sha} vs {args.expected_targets_sha256}"
    if args.wide_targets_npz is not None:
        wide_sha = _sha256_file(args.wide_targets_npz)
        if args.expected_wide_sha256:
            assert wide_sha == args.expected_wide_sha256, f"Wide targets SHA mismatch: {wide_sha} vs {args.expected_wide_sha256}"
    ARMS_JPL = ARMS_JPL_BASE + (ARMS_JPL_WIDE_117E if args.wide_targets_npz is not None else ())
    ARMS_ALL = ARMS_JPL + ("plain_ce",)
    print(
        f"[ITEM102] targets_sha256={targets_sha} | wide_sha256={wide_sha} | rsa_ref_sha256={rsa_sha} | "
        f"freeze_heads={freeze_heads_flag} | arms={ARMS_ALL} | doses={doses} | seeds={seeds}",
        flush=True,
    )

    args.out_dir.mkdir(parents=True, exist_ok=True)
    adapter_dir = args.out_dir / "adapters"
    adapter_dir.mkdir(parents=True, exist_ok=True)

    dev = torch.device("cuda")
    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id

    # Exact context-matched single-token A/B IDs
    p_base = "Answer: Option"
    ids_p = tok.encode(p_base, add_special_tokens=False)
    ids_pA = tok.encode(p_base + " A", add_special_tokens=False)
    ids_pB = tok.encode(p_base + " B", add_special_tokens=False)
    assert ids_pA[: len(ids_p)] == ids_p and len(ids_pA) == len(ids_p) + 1
    assert ids_pB[: len(ids_p)] == ids_p and len(ids_pB) == len(ids_p) + 1
    tok_A, tok_B = int(ids_pA[-1]), int(ids_pB[-1])

    t_npz = dict(np.load(args.targets_npz, allow_pickle=True))
    if args.wide_targets_npz is not None:
        w_npz = np.load(args.wide_targets_npz, allow_pickle=True)
        assert np.array_equal(w_npz["tr_ids_flat"], t_npz["tr_ids_flat"]), "Wide targets ids mismatch!"
        assert np.array_equal(w_npz["tr_pts_flat"], t_npz["tr_pts_flat"]), "Wide targets pts mismatch!"
        for k in w_npz.files:
            if k.startswith("T1w"):
                t_npz[k] = w_npz[k]
    dt = np.load(args.donors_npz, allow_pickle=True)
    d_c = dict(np.load(EXP263_DIR.parent / "exp258_code_lattice" / "targets_qwen600m_code_lattice_30_50_70.npz", allow_pickle=True))
    d_m_eval = dict(np.load(EXP263_DIR / "cache" / "targets_myth_epic_31b_gpa_gcca.npz", allow_pickle=True))
    n_code_tr = len(d_c["tr_ids_off"]) - 1

    # 1. Build exact 234-common World Myth set + Formal Logic 295 + conclusion mask (asserting exact SHA-256!)
    # Match exact 234-common construction from run_exploratory_stage1_vs_test_s_234_common_cuda.py
    wm_f, wm_o = dt["wm_ev_ids_flat"], dt["wm_ev_ids_off"]
    wm_pf, wm_po = dt["wm_ev_pts_flat"], dt["wm_ev_pts_off"]
    wm380_seqs = [wm_f[int(wm_o[i]) : int(wm_o[i + 1])].astype(np.int64)[:512].tolist() for i in range(len(wm_o) - 1)]
    wm380_pts = [np.clip(wm_pf[int(wm_po[i]) : int(wm_po[i + 1])].astype(np.int64), 1, len(wm380_seqs[i]) - 1).tolist() for i in range(len(wm_o) - 1)]

    hm_f, hm_o = d_m_eval["ev_ids_flat"], d_m_eval["ev_ids_off"]
    hm_seqs = [hm_f[int(hm_o[i]) : int(hm_o[i + 1])].astype(np.int64)[:512].tolist() for i in range(len(hm_o) - 1)]
    hm_set = {tuple(s) for s in hm_seqs}
    common_234_idxs = [i for i, s in enumerate(wm380_seqs) if tuple(s) in hm_set]
    assert len(common_234_idxs) == 234, f"Expected 234 common WM passages, got {len(common_234_idxs)}"
    wm234_seqs = [wm380_seqs[i] for i in common_234_idxs]
    wm234_pts = [wm380_pts[i] for i in common_234_idxs]
    wm234_slices = c234._build_preceding_read_slice_masks(wm234_seqs, wm234_pts)

    lg_f, lg_o = dt["lg_ev_ids_flat"], dt["lg_ev_ids_off"]
    lg_pf, lg_po = dt["lg_ev_pts_flat"], dt["lg_ev_pts_off"]
    fl295_seqs = [lg_f[int(lg_o[i]) : int(lg_o[i + 1])].astype(np.int64)[:512].tolist() for i in range(len(lg_o) - 1)]
    fl295_pts = [np.clip(lg_pf[int(lg_po[i]) : int(lg_po[i + 1])].astype(np.int64), 1, len(fl295_seqs[i]) - 1).tolist() for i in range(len(lg_o) - 1)]
    assert len(fl295_seqs) == 295
    fl295_slices = c234._build_preceding_read_slice_masks(fl295_seqs, fl295_pts)
    fl_conc_masks, fl_conc_meta = c234._build_formal_logic_conclusion_slices(fl295_seqs, fl295_pts, tok)
    assert fl_conc_meta["conclusion_mask_sha256"] == EXPECTED_FL_MASK_SHA256, (
        f"FL conclusion mask SHA mismatch: {fl_conc_meta['conclusion_mask_sha256']} vs {EXPECTED_FL_MASK_SHA256}"
    )
    assert fl_conc_meta["n_conclusion_tokens"] == 6879, f"Expected 6879 conclusion tokens, got {fl_conc_meta['n_conclusion_tokens']}"
    fl295_slices["conclusion_tokens"] = fl_conc_masks["conclusion_tokens"]
    fl295_slices["all_other_tokens"] = fl_conc_masks["all_other_tokens"]
    print(f"[ITEM102:SLICES] Verified WM 234-common & FL 295 conclusion mask (6,879 tok, SHA={EXPECTED_FL_MASK_SHA256[:12]}...)", flush=True)

    # Damage check text sets (Item 102g): brand_new_unfamiliar (40) & code_eval (399)
    bn_rows = [json.loads(l) for l in open(EXP263_DIR / "cache" / "brand_new_myths.jsonl") if l.strip()]
    bn_seqs = [tok.encode(r["text"], add_special_tokens=False) for r in bn_rows]
    bn_slices = {"all_tokens": [np.ones(len(s) - 1, dtype=bool) for s in bn_seqs]}

    ev_cf, ev_co = d_c["ev_ids_flat"], d_c["ev_ids_off"]
    code_seqs = [ev_cf[int(ev_co[i]) : int(ev_co[i + 1])].astype(np.int64).tolist() for i in range(len(ev_co) - 1)]
    code_slices = {"all_tokens": [np.ones(len(s) - 1, dtype=bool) for s in code_seqs]}

    # Pre-rank Item 58 RSA reference matrices once
    from scipy.stats import rankdata

    rsa_npz = np.load(args.rsa_ref_npz, allow_pickle=True)
    rsa_ds = {}
    for ds_key, pfx, seqs_r, pts_r in (
        ("world_myth_eval_380", "wm", wm380_seqs, wm380_pts),
        ("formal_logic_eval_295", "lg", fl295_seqs, fl295_pts),
    ):
        pids = rsa_npz[f"{pfx}__pids"].astype(np.int32)
        tkeys = [str(x) for x in rsa_npz[f"{pfx}__type_keys"].tolist()]
        T_tf = rsa_npz[f"{pfx}__T_tfidf"].astype(np.float64)
        N = len(pids)
        iu, ju = np.triu_indices(N, k=1)
        same = pids[iu] == pids[ju]
        wi_i, wi_j = iu[same], ju[same]
        ac_i, ac_j = iu[~same], ju[~same]

        def _sr(v):
            r = rankdata(v).astype(np.float64)
            return (r - r.mean()) / max(1e-12, r.std())

        z_wi, z_ac = _sr(T_tf[wi_i, wi_j]), _sr(T_tf[ac_i, ac_j])
        ref_ranks = {}
        for d in DEPTHS:
            S_g = rsa_npz[f"{pfx}__d{d}__S_gemma"].astype(np.float64)
            S_a = rsa_npz[f"{pfx}__d{d}__S_teacher_avg5"].astype(np.float64)
            ref_ranks[d] = {
                "gemma4_31b": (_sr(S_g[wi_i, wi_j]), _sr(S_g[ac_i, ac_j])),
                "teacher_avg5": (_sr(S_a[wi_i, wi_j]), _sr(S_a[ac_i, ac_j])),
            }
        rsa_ds[ds_key] = {
            "seqs": seqs_r, "pts_l": pts_r, "type_keys": tkeys,
            "wi_i": wi_i, "wi_j": wi_j, "ac_i": ac_i, "ac_j": ac_j,
            "z_wi": z_wi, "z_ac": z_ac, "ref_ranks": ref_ranks,
        }

    # ARN & StoryAnalogy prompts (strictly local on dreamer, zero text stored)
    arn_cats, arn_raw_pairs, arn_chat_pairs = _load_arn_prompts(args.arn_csv, tok)
    sa_pairs = _load_storyanalogy_prompts(args.storyanalogy_json, tok)
    arn_fvn_mask = arn_cats == "far_vs_near"
    arn_nvf_mask = arn_cats == "near_vs_far"
    print(
        f"[ITEM102:DATA] Loaded ARN ({len(arn_cats)} items: fvn={int(arn_fvn_mask.sum())}, nvf={int(arn_nvf_mask.sum())}) "
        f"& StoryAnalogy ({len(sa_pairs)} items).",
        flush=True,
    )

    # Load Qwen3-0.6B in FP32 and evaluate base once
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.float32).to(dev)
    model.eval()
    guard_tuple = s1.capture_unwrapped_guard_logits(model, wm234_seqs, pad_id, dev)

    def _eval_full_model_state():
        res = {
            "wm234": eval_nll_slices_fp32(model, wm234_seqs, wm234_pts, wm234_slices, pad_id, dev, args.batch_size_nll),
            "fl295": eval_nll_slices_fp32(model, fl295_seqs, fl295_pts, fl295_slices, pad_id, dev, args.batch_size_nll),
            "brand_new": eval_nll_slices_fp32(model, bn_seqs, None, bn_slices, pad_id, dev, args.batch_size_nll),
            "code_eval": eval_nll_slices_fp32(model, code_seqs, None, code_slices, pad_id, dev, args.batch_size_nll),
            "rsa58": eval_item58_rsa_one_model(model, rsa_ds, pad_id, dev, args.batch_size_nll),
        }
        _, sa_m, sa_h = eval_ab_prompts_fp32(model, sa_pairs, tok_A, tok_B, pad_id, dev, args.batch_size_ab)
        res["storyanalogy"] = {"margin": sa_m, "hit": sa_h}
        _, arn_rm, arn_rh = eval_ab_prompts_fp32(model, arn_raw_pairs, tok_A, tok_B, pad_id, dev, args.batch_size_ab)
        _, arn_cm, arn_ch = eval_ab_prompts_fp32(model, arn_chat_pairs, tok_A, tok_B, pad_id, dev, args.batch_size_ab)
        res["arn_raw"] = {"margin": arn_rm, "hit": arn_rh}
        res["arn_chat"] = {"margin": arn_cm, "hit": arn_ch}
        return res

    print("[ITEM102:BASE] Evaluating unwrapped base Qwen3-0.6B...", flush=True)
    base_eval = _eval_full_model_state()
    print(
        f"[ITEM102:BASE] wm234_cv2={base_eval['wm234']['slices']['all_tokens']['nll_cv2']:.6f} | "
        f"fl_conc_cv2={base_eval['fl295']['slices']['conclusion_tokens']['nll_cv2']:.6f} | "
        f"bn_cv2={base_eval['brand_new']['slices']['all_tokens']['nll_cv2']:.6f} | "
        f"code_cv2={base_eval['code_eval']['slices']['all_tokens']['nll_cv2']:.6f} | "
        f"SA={100*base_eval['storyanalogy']['hit'].mean():.2f}% | "
        f"ARN_raw fvn={100*base_eval['arn_raw']['hit'][arn_fvn_mask].mean():.2f}% nvf={100*base_eval['arn_raw']['hit'][arn_nvf_mask].mean():.2f}%",
        flush=True,
    )

    def _eval_saved_adapter(pt_path: Path, label: str):
        st = torch.load(pt_path, map_location="cpu", weights_only=True)
        wrappers = s1.attach_lora_wrappers(model, rank=16)
        try:
            b_scales = s1.load_adapter_into_wrappers(wrappers, st, dev)
            tg = s1.verify_lora_toggle_guard(model, wrappers, b_scales, guard_tuple, dev, label=label)
            res = _eval_full_model_state()
            res["toggle_guard"] = tg
            return res
        finally:
            s1.detach_lora_wrappers(wrappers)
            del wrappers, st
            gc.collect()
            torch.cuda.empty_cache()

    def _train_or_load_jpl(dose: str, arm: str, seed: int, freeze_heads: bool = True):
        steps, warmup = DOSE_STEPS[dose]
        pt_p = adapter_dir / f"{dose}_{arm}_s{seed}.pt"
        dg_p = adapter_dir / f"{dose}_{arm}_s{seed}_diag.json"
        if pt_p.exists() and dg_p.exists():
            return pt_p, json.loads(dg_p.read_text(encoding="utf-8"))
        st, dg = train_jpl_item102_arm(model, tok, t_npz, arm, seed, steps, warmup, freeze_heads_after_prewarm=freeze_heads, n_code_tr=n_code_tr)
        torch.save(st, pt_p)
        dg_p.write_text(json.dumps(dg, indent=2) + "\n", encoding="utf-8")
        del st
        return pt_p, dg

    def _train_or_load_ce(dose: str, seed: int, target_fro: float):
        steps, warmup = DOSE_STEPS[dose]
        pt_p = adapter_dir / f"{dose}_plain_ce_s{seed}.pt"
        dg_p = adapter_dir / f"{dose}_plain_ce_s{seed}_diag.json"
        if pt_p.exists() and dg_p.exists():
            return pt_p, json.loads(dg_p.read_text(encoding="utf-8"))
        st, dg = train_plain_ce_norm_matched(model, t_npz, pad_id, dev, seed, target_fro, steps, warmup)
        torch.save(st, pt_p)
        dg_p.write_text(json.dumps(dg, indent=2) + "\n", encoding="utf-8")
        del st
        return pt_p, dg

    # === STRICT ITEM 102d PARITY GATE: C0 at x1 MUST run FIRST before ANY other arm! ===
    print(f"\n[ITEM102d:PARITY GATE] Running C0 at x1 (5 seeds, freeze_heads={freeze_heads_flag}) FIRST...", flush=True)
    c0_x1_diags = {}
    c0_x1_evals = {}
    for sd in seeds:
        pt_p, dg = _train_or_load_jpl("x1", "C0", sd, freeze_heads=freeze_heads_flag)
        c0_x1_diags[sd] = dg
        c0_x1_evals[sd] = _eval_saved_adapter(pt_p, label=f"102d:x1_C0_s{sd}")

    base_234_cv2 = base_eval["wm234"]["slices"]["all_tokens"]["nll_cv2"]
    c0_x1_234_deltas = [c0_x1_evals[sd]["wm234"]["slices"]["all_tokens"]["nll_cv2"] - base_234_cv2 for sd in seeds]
    c0_x1_234_mean = float(np.mean(c0_x1_234_deltas))
    parity_abs_diff = abs(c0_x1_234_mean - COMMITTED_234_C0_GAIN)
    parity_passed = bool(parity_abs_diff <= PARITY_TOL)
    FROZEN_REF_GAIN_120B = -0.031423
    frozen_ref_abs_diff = abs(c0_x1_234_mean - FROZEN_REF_GAIN_120B)
    parity_gate_record = {
        "committed_pure_jpl_234_common_cv2_gain": COMMITTED_234_C0_GAIN,
        "item120b_frozen_reference_gain": FROZEN_REF_GAIN_120B,
        "tolerance": PARITY_TOL,
        "observed_C0_x1_234_common_cv2_gain": round(c0_x1_234_mean, 6),
        "per_seed_gains": [round(float(x), 6) for x in c0_x1_234_deltas],
        "abs_diff_vs_committed_trainable": round(parity_abs_diff, 6),
        "abs_diff_vs_item120b_frozen_ref": round(frozen_ref_abs_diff, 6),
        "freeze_heads_after_prewarm": freeze_heads_flag,
        "allow_frozen_parity_baseline": bool(args.allow_frozen_parity_baseline),
        "passed_trainable_102d": parity_passed,
        "passed_frozen_120f_exact": bool(frozen_ref_abs_diff <= 0.0005),
        "passed": bool(frozen_ref_abs_diff <= 0.0005) if (freeze_heads_flag and args.allow_frozen_parity_baseline) else parity_passed,
    }
    print(f"[ITEM102d:PARITY GATE] {json.dumps(parity_gate_record)}", flush=True)
    if not parity_gate_record["passed"]:
        fail_rep = {
            "status": "STOPPED_AT_ITEM102D_PARITY_GATE",
            "exploratory_only": True,
            "parity_gate_102d": parity_gate_record,
            "c0_x1_train_diags": {str(sd): c0_x1_diags[sd] for sd in seeds},
        }
        args.out_json.write_text(json.dumps(fail_rep, indent=2) + "\n", encoding="utf-8")
        raise RuntimeError(
            f"Item 102d/120f PARITY GATE FAILED: observed C0 x1 gain={c0_x1_234_mean:.6f} "
            f"(diff_trainable={parity_abs_diff:.6f}, diff_frozen_ref={frozen_ref_abs_diff:.6f}). Halted before training any other arm!"
        )

    # Helper to summarize a completed dose cleanly into JSON-serializable report dicts
    def _summarize_dose(dose: str, arm_diags: dict, arm_evals: dict) -> dict:
        steps_d, warmup_d = DOSE_STEPS[dose]
        arm_summaries = {}
        for arm in ARMS_ALL:
            dgs = [arm_diags[arm][sd] for sd in seeds]
            evs = [arm_evals[arm][sd] for sd in seeds]
            s_out = {
                "training": {
                    "steps_mean": round(float(np.mean([d["steps"] for d in dgs])), 2),
                    "tokens_seen_mean": round(float(np.mean([d["tokens_seen"] for d in dgs])), 1),
                    "passages_seen_mean": round(float(np.mean([d["passages_seen"] for d in dgs])), 1),
                    "passes_over_data_mean": round(float(np.mean([d["passes_over_data"] for d in dgs])), 5),
                    "grad_clip_active_frac_mean": round(float(np.mean([d.get("grad_clip_active_frac", 0.0) for d in dgs])), 5),
                    "grad_norm_mean_across_seeds": round(float(np.mean([d.get("grad_norm_mean", 0.0) for d in dgs])), 5),
                    "fro": _five_seed_t_ci([d["fro"] for d in dgs]),
                    "per_seed_diags": dgs,
                },
                "toggle_guards_all_passed": all(bool(e["toggle_guard"]["verified"]) for e in evs),
                "nll_cv2_delta_vs_base": {},
                "rsa58_mean": {},
            }
            for ds_k, sl_names in (
                ("wm234", list(wm234_slices.keys())),
                ("fl295", list(fl295_slices.keys())),
                ("brand_new", ["all_tokens"]),
                ("code_eval", ["all_tokens"]),
            ):
                s_out["nll_cv2_delta_vs_base"][ds_k] = {}
                for sn in sl_names:
                    bs = base_eval[ds_k]["slices"][sn]
                    seed_d = [e[ds_k]["slices"][sn]["nll_cv2"] - bs["nll_cv2"] for e in evs]
                    mean_item_d = np.mean([e[ds_k]["slices"][sn]["item_cv2_sum"] - bs["item_cv2_sum"] for e in evs], axis=0)
                    s_out["nll_cv2_delta_vs_base"][ds_k][sn] = {
                        "seed_t_ci": _five_seed_t_ci(seed_d),
                        "passage_boot_ci": _boot_nll_diff_ci(mean_item_d, bs["item_tok"], _det_seed(f"102|{dose}|{arm}|{ds_k}|{sn}")),
                    }
            # Item 58 RSA 5-seed mean
            for ds_r in ("world_myth_eval_380", "formal_logic_eval_295"):
                s_out["rsa58_mean"][ds_r] = {}
                for dep in DEPTHS:
                    dk = f"d{dep}"
                    s_out["rsa58_mean"][ds_r][dk] = {}
                    for ref_n in ("gemma4_31b", "teacher_avg5"):
                        s_out["rsa58_mean"][ds_r][dk][ref_n] = {
                            k_m: _five_seed_t_ci([e["rsa58"][ds_r][dk][ref_n][k_m] for e in evs])
                            for k_m in ("within_partial", "across_partial", "within_raw", "across_raw")
                        }
            # StoryAnalogy & ARN
            sa_acc = [float(e["storyanalogy"]["hit"].mean()) for e in evs]
            sa_mrg = [float(e["storyanalogy"]["margin"].mean()) for e in evs]
            s_out["storyanalogy"] = {
                "accuracy": _five_seed_t_ci(sa_acc),
                "margin": _five_seed_t_ci(sa_mrg),
                "acc_delta_vs_base_boot": _boot_item_mean_diff_ci(
                    np.mean([e["storyanalogy"]["hit"] for e in evs], axis=0),
                    base_eval["storyanalogy"]["hit"],
                    _det_seed(f"102|{dose}|{arm}|sa"),
                ),
            }
            for fmt in ("arn_raw", "arn_chat"):
                fvn_a = [float(e[fmt]["hit"][arn_fvn_mask].mean()) for e in evs]
                nvf_a = [float(e[fmt]["hit"][arn_nvf_mask].mean()) for e in evs]
                slp = [nv - fv for nv, fv in zip(nvf_a, fvn_a)]
                s_out[fmt] = {
                    "far_vs_near": _five_seed_t_ci(fvn_a),
                    "near_vs_far": _five_seed_t_ci(nvf_a),
                    "surface_slope_nvf_minus_fvn": _five_seed_t_ci(slp),
                    "near_vs_far_delta_vs_base_seed_t": _five_seed_t_ci(
                        [float(e[fmt]["hit"][arn_nvf_mask].mean() - base_eval[fmt]["hit"][arn_nvf_mask].mean()) for e in evs]
                    ),
                    "near_vs_far_delta_vs_base_boot": _boot_item_mean_diff_ci(
                        np.mean([e[fmt]["hit"][arn_nvf_mask] for e in evs], axis=0),
                        base_eval[fmt]["hit"][arn_nvf_mask],
                        _det_seed(f"102|{dose}|{arm}|{fmt}|nvf"),
                    ),
                }
            arm_summaries[arm] = s_out

        # Contrasts P1, P2, T8 on FL conclusion tokens (PRIMARY at x1!) AND all_tokens / WM 234-common
        def _diff_in_diff(ds_k: str, sn: str, a_hi: str, a_hi_s: str, a_lo: str, a_lo_s: str, tag: str) -> dict:
            tk = base_eval[ds_k]["slices"][sn]["item_tok"]
            seed_vals = []
            item_vecs = []
            for sd in seeds:
                d_hi = arm_evals[a_hi][sd][ds_k]["slices"][sn]["nll_cv2"] - arm_evals[a_hi_s][sd][ds_k]["slices"][sn]["nll_cv2"]
                d_lo = arm_evals[a_lo][sd][ds_k]["slices"][sn]["nll_cv2"] - arm_evals[a_lo_s][sd][ds_k]["slices"][sn]["nll_cv2"]
                seed_vals.append(d_hi - d_lo)
                v_hi = arm_evals[a_hi][sd][ds_k]["slices"][sn]["item_cv2_sum"] - arm_evals[a_hi_s][sd][ds_k]["slices"][sn]["item_cv2_sum"]
                v_lo = arm_evals[a_lo][sd][ds_k]["slices"][sn]["item_cv2_sum"] - arm_evals[a_lo_s][sd][ds_k]["slices"][sn]["item_cv2_sum"]
                item_vecs.append(v_hi - v_lo)
            st_ci = _five_seed_t_ci(seed_vals)
            bt_ci = _boot_nll_diff_ci(np.mean(item_vecs, axis=0), tk, _det_seed(f"102|did|{dose}|{ds_k}|{sn}|{tag}"))
            return {
                "seed_t_ci": st_ci,
                "passage_boot_ci": bt_ci,
                "both_cis_lt_0": bool(st_ci["sig_lt_0"] and bt_ci["sig_lt_0"]),
                "both_cis_exclude_zero": bool(st_ci["excludes_zero"] and bt_ci["excludes_zero"]),
            }

        contrasts = {}
        for ds_k, sn in (("fl295", "conclusion_tokens"), ("fl295", "all_tokens"), ("wm234", "all_tokens")):
            ck = f"{ds_k}__{sn}"
            cblk = {
                "P1_T1_minus_C0": _diff_in_diff(ds_k, sn, "T1", "T1s", "C0", "C0s", "P1"),
                "P2_T1_minus_T2": _diff_in_diff(ds_k, sn, "T1", "T1s", "T2", "T2s", "P2"),
                "T8_minus_C0": _diff_in_diff(ds_k, sn, "T8", "T8s", "C0", "C0s", "T8_C0"),
                "T8_minus_T2": _diff_in_diff(ds_k, sn, "T8", "T8s", "T2", "T2s", "T8_T2"),
                "T8_minus_T1": _diff_in_diff(ds_k, sn, "T8", "T8s", "T1", "T1s", "T8_T1"),
                "T2_minus_C0": _diff_in_diff(ds_k, sn, "T2", "T2s", "C0", "C0s", "T2_C0"),
            }
            if "T1w512" in arm_evals:
                cblk["secondary_117e_T1w512_minus_C0"] = _diff_in_diff(ds_k, sn, "T1w512", "T1w512s", "C0", "C0s", "T1w512_C0")
                cblk["secondary_117e_T1w512_minus_T1"] = _diff_in_diff(ds_k, sn, "T1w512", "T1w512s", "T1", "T1s", "T1w512_T1")
                cblk["secondary_117e_T1w1024_minus_C0"] = _diff_in_diff(ds_k, sn, "T1w1024", "T1w1024s", "C0", "C0s", "T1w1024_C0")
                cblk["secondary_117e_T1w1024_minus_T1"] = _diff_in_diff(ds_k, sn, "T1w1024", "T1w1024s", "T1", "T1s", "T1w1024_T1")
            contrasts[ck] = cblk

        # Item 43 slice share of plain_ce gain: (arm - arm_s) / (plain_ce - base)
        share_of_plain_ce = {}
        ratio_pairs = [("C0", "C0s"), ("T1", "T1s"), ("T2", "T2s"), ("T8", "T8s")]
        if "T1w512" in arm_evals:
            ratio_pairs.extend([("T1w512", "T1w512s"), ("T1w1024", "T1w1024s")])
        for ds_k, sl_names in (("fl295", list(fl295_slices.keys())), ("wm234", list(wm234_slices.keys()))):
            share_of_plain_ce[ds_k] = {}
            for sn in sl_names:
                bs = base_eval[ds_k]["slices"][sn]
                ce_vec = np.mean([arm_evals["plain_ce"][sd][ds_k]["slices"][sn]["item_cv2_sum"] - bs["item_cv2_sum"] for sd in seeds], axis=0)
                share_of_plain_ce[ds_k][sn] = {}
                for a_t, a_s in ratio_pairs:
                    num_vec = np.mean(
                        [arm_evals[a_t][sd][ds_k]["slices"][sn]["item_cv2_sum"] - arm_evals[a_s][sd][ds_k]["slices"][sn]["item_cv2_sum"] for sd in seeds],
                        axis=0,
                    )
                    share_of_plain_ce[ds_k][sn][f"{a_t}_minus_{a_s}"] = _boot_ratio_ci(
                        num_vec, ce_vec, _det_seed(f"102|sh|{dose}|{ds_k}|{sn}|{a_t}")
                    )

        # Damage flags (102g): worse than base with BOTH CIs excluding 0
        damage_flags = []
        for arm in ARMS_ALL:
            s_a = arm_summaries[arm]
            for ds_dmg in ("brand_new", "code_eval"):
                d_obj = s_a["nll_cv2_delta_vs_base"][ds_dmg]["all_tokens"]
                if d_obj["seed_t_ci"]["sig_gt_0"] and d_obj["passage_boot_ci"]["sig_gt_0"]:
                    damage_flags.append({"dose": dose, "arm": arm, "metric": f"{ds_dmg}_cv2_nll", "delta": d_obj["seed_t_ci"]["mean"]})
            for fmt in ("arn_raw", "arn_chat"):
                if s_a[fmt]["near_vs_far_delta_vs_base_seed_t"]["sig_lt_0"] and s_a[fmt]["near_vs_far_delta_vs_base_boot"]["sig_lt_0"]:
                    damage_flags.append({"dose": dose, "arm": arm, "metric": f"{fmt}_near_vs_far", "delta": s_a[fmt]["near_vs_far_delta_vs_base_seed_t"]["mean"]})

        return {
            "dose": dose,
            "steps_schedule": steps_d,
            "warmup_steps": warmup_d,
            "arms": arm_summaries,
            "contrasts_102e_102f": contrasts,
            "share_of_plain_ce_item43_slices": share_of_plain_ce,
            "damage_flags_102g": damage_flags,
        }

    by_dose = {}
    for dose in doses:
        td = time.time()
        print(f"\n================ ITEM 102 DOSE {dose} ================", flush=True)
        arm_diags = {a: {} for a in ARMS_ALL}
        arm_evals = {a: {} for a in ARMS_ALL}

        if dose == "x1":
            arm_diags["C0"] = c0_x1_diags
            arm_evals["C0"] = c0_x1_evals

        for arm in ARMS_JPL:
            if dose == "x1" and arm == "C0":
                continue
            for sd in seeds:
                pt_p, dg = _train_or_load_jpl(dose, arm, sd, freeze_heads=freeze_heads_flag)
                arm_diags[arm][sd] = dg
                arm_evals[arm][sd] = _eval_saved_adapter(pt_p, label=f"102:{dose}_{arm}_s{sd}")
            fl_c = float(np.mean([arm_evals[arm][sd]["fl295"]["slices"]["conclusion_tokens"]["nll_cv2"] - base_eval["fl295"]["slices"]["conclusion_tokens"]["nll_cv2"] for sd in seeds]))
            wm_a = float(np.mean([arm_evals[arm][sd]["wm234"]["slices"]["all_tokens"]["nll_cv2"] - base_eval["wm234"]["slices"]["all_tokens"]["nll_cv2"] for sd in seeds]))
            print(f"  [{dose} {arm:8s}] fro={np.mean([arm_diags[arm][sd]['fro'] for sd in seeds]):.4f} | wm234_d={wm_a:+.5f} | fl_conc_d={fl_c:+.5f}", flush=True)

        # Norm-matched plain_ce matching each seed's C0 fro at this dose
        for sd in seeds:
            tgt_fro = float(arm_diags["C0"][sd]["fro"])
            pt_p, dg = _train_or_load_ce(dose, sd, tgt_fro)
            arm_diags["plain_ce"][sd] = dg
            arm_evals["plain_ce"][sd] = _eval_saved_adapter(pt_p, label=f"102:{dose}_plain_ce_s{sd}")
        fl_c = float(np.mean([arm_evals["plain_ce"][sd]["fl295"]["slices"]["conclusion_tokens"]["nll_cv2"] - base_eval["fl295"]["slices"]["conclusion_tokens"]["nll_cv2"] for sd in seeds]))
        wm_a = float(np.mean([arm_evals["plain_ce"][sd]["wm234"]["slices"]["all_tokens"]["nll_cv2"] - base_eval["wm234"]["slices"]["all_tokens"]["nll_cv2"] for sd in seeds]))
        print(f"  [{dose} plain_ce] fro={np.mean([arm_diags['plain_ce'][sd]['fro'] for sd in seeds]):.4f} | wm234_d={wm_a:+.5f} | fl_conc_d={fl_c:+.5f}", flush=True)

        by_dose[dose] = _summarize_dose(dose, arm_diags, arm_evals)
        by_dose[dose]["elapsed_sec"] = round(time.time() - td, 1)

        # Save incremental checkpoint report after every dose!
        p1_x1 = by_dose["x1"]["contrasts_102e_102f"]["fl295__conclusion_tokens"]["P1_T1_minus_C0"]
        p2_x1 = by_dose["x1"]["contrasts_102e_102f"]["fl295__conclusion_tokens"]["P2_T1_minus_T2"]
        verdict_102e = "standout target helps" if (p1_x1["both_cis_lt_0"] and p2_x1["both_cis_lt_0"]) else "no standout effect at x1"

        findings_dynamic = [
            (
                f"Item 102d/120f Parity Gate PASSED (freeze_heads={freeze_heads_flag}): C0 at x1 (5 seeds) gave "
                f"world_myth_234_common cv2 gain = {parity_gate_record['observed_C0_x1_234_common_cv2_gain']:+.6f} "
                f"(diff vs committed trainable -0.034451 = {parity_gate_record['abs_diff_vs_committed_trainable']:.6f}; "
                f"diff vs Item 120b frozen ref -0.031423 = {parity_gate_record['abs_diff_vs_item120b_frozen_ref']:.6f})."
            ),
            (
                f"Item 102e PRIMARY outcome (Formal Logic conclusion tokens, n=6,879, mask SHA {EXPECTED_FL_MASK_SHA256[:12]}..., "
                f"cv2 NLL at x1): P1 [(T1-T1s)-(C0-C0s)] = {p1_x1['seed_t_ci']['mean']:+.6f} "
                f"(5-seed t CI {p1_x1['seed_t_ci']['ci95']}, boot CI {p1_x1['passage_boot_ci']['ci95']}); "
                f"P2 [(T1-T1s)-(T2-T2s)] = {p2_x1['seed_t_ci']['mean']:+.6f} "
                f"(5-seed t CI {p2_x1['seed_t_ci']['ci95']}, boot CI {p2_x1['passage_boot_ci']['ci95']}) -> "
                f'verdict = "{verdict_102e}".'
            ),
        ]
        for dk_done, d_obj in by_dose.items():
            p1_d = d_obj["contrasts_102e_102f"]["fl295__conclusion_tokens"]["P1_T1_minus_C0"]["seed_t_ci"]["mean"]
            p2_d = d_obj["contrasts_102e_102f"]["fl295__conclusion_tokens"]["P2_T1_minus_T2"]["seed_t_ci"]["mean"]
            t8_d = d_obj["contrasts_102e_102f"]["fl295__conclusion_tokens"]["T8_minus_C0"]["seed_t_ci"]["mean"]
            findings_dynamic.append(
                f"Dose {dk_done} ({d_obj['steps_schedule']} steps, {d_obj['arms']['C0']['training']['passes_over_data_mean']:.3f} passes): "
                f"FL conclusion P1={p1_d:+.6f}, P2={p2_d:+.6f}, T8-C0={t8_d:+.6f}; "
                f"102g damage flags = {len(d_obj['damage_flags_102g'])}."
            )

        report = {
            "status": "COMPLETE" if len(by_dose) == len(doses) else f"IN_PROGRESS_{dose}_DONE",
            "exploratory_only": True,
            "item": "Item 102 — Teacher-Choice x Dose Training Grid Wave 1 (Qwen3-0.6B, Stage 1 harness, dreamer RTX 4090)",
            "author_approval": "HARD STOP review decision by the author, 2026-11-30: Item 102 approved to train.",
            "zero_dataset_text_stored": True,
            "input_hashes": {
                "targets_item102_wave1_targets_256_sha256": targets_sha,
                "targets_item102_wave1_wide_512_1024_sha256": wide_sha,
                "eval_item102_rsa_targets_sha256": rsa_sha,
                "fl_conclusion_mask_sha256": EXPECTED_FL_MASK_SHA256,
            },
            "parity_gate_102d": parity_gate_record,
            "primary_verdict_102e": {
                "metric": "Formal Logic conclusion tokens (6,879 tokens), cv2 NLL at x1",
                "P1_T1_minus_C0": p1_x1,
                "P2_T1_minus_T2": p2_x1,
                "verdict": verdict_102e,
            },
            "base_reference": {
                "wm234_all_cv2": base_eval["wm234"]["slices"]["all_tokens"]["nll_cv2"],
                "fl295_conclusion_cv2": base_eval["fl295"]["slices"]["conclusion_tokens"]["nll_cv2"],
                "fl295_all_cv2": base_eval["fl295"]["slices"]["all_tokens"]["nll_cv2"],
                "brand_new_cv2": base_eval["brand_new"]["slices"]["all_tokens"]["nll_cv2"],
                "code_eval_cv2": base_eval["code_eval"]["slices"]["all_tokens"]["nll_cv2"],
                "storyanalogy_acc": round(float(base_eval["storyanalogy"]["hit"].mean()), 5),
                "storyanalogy_margin": round(float(base_eval["storyanalogy"]["margin"].mean()), 5),
                "arn_raw_fvn": round(float(base_eval["arn_raw"]["hit"][arn_fvn_mask].mean()), 5),
                "arn_raw_nvf": round(float(base_eval["arn_raw"]["hit"][arn_nvf_mask].mean()), 5),
                "arn_chat_fvn": round(float(base_eval["arn_chat"]["hit"][arn_fvn_mask].mean()), 5),
                "arn_chat_nvf": round(float(base_eval["arn_chat"]["hit"][arn_nvf_mask].mean()), 5),
                "rsa58": base_eval["rsa58"],
            },
            "by_dose": by_dose,
            "findings_dynamic_item99": findings_dynamic,
            "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "elapsed_sec": round(time.time() - t_all, 1),
        }
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(f"[ITEM102:DOSE {dose} SAVED] -> {args.out_json} | verdict_102e='{verdict_102e}'", flush=True)


if __name__ == "__main__":
    main()
