#!/usr/bin/env python3
"""
Exploratory Item 166 — R2: Trajectory Shape Transfer on `google/gemma-4-E4B` Base.
(Referee Note 2026-12-02 15:55 PT — Benjamin's reasoning-trajectory shape transfer idea;
AUTHOR-APPROVED TRAINING FOR THESE FOUR ARMS ONLY.)

STATUS: EXPLORATORY_UNREGISTERED (AUTHOR-APPROVED TRAINING for arms a/b/c/d ONLY;
pre-committed BEFORE running; base models ONLY: `google/gemma-4-E4B` student with
`google/gemma-4-31B` teacher trajectories from R0; ZERO task text or activations in git).

Exact Specification (R2):
  - Student: `google/gemma-4-E4B` base (`bf16`, native single BOS, LoRA as Item 161:
    `S4._attach_e4b_lora` on L2..L41 rank=16, PLE & KV-sharing untouched).
  - Optimizer & schedule (equal steps for ALL 4 arms): `AdamW(lr=1.5e-4, betas=(0.9, 0.95),
    wd=0.01)`, warmup `32` + cosine to `0.15` floor over `N_STEPS = 400` steps (`accum = 4`
    correct fit traces/step), Replay KL anchor `beta = 1.0` over `4` unpadded E4B continuations
    per step (`item162_e4b_replay_2000x128_local.npz`).
  - Seeds: `101, 102, 103`.
  - Four Approved Arms (and ONLY these four):
    (a) `a_trace_ce_only`: next-word CE loss on the correct fit traces only (+ replay KL).
    (b) `b_trace_ce_plus_align`: (a) + Item 157 part 3b alignment loss (whitened Procrustes,
        `alpha = 0.25, gamma = 0.02`, `weight = 0.40`, `(1 - cos) + mse`, pre-warmed frozen
        `SBC.TransitionMLP` heads) between E4B `L14..L19` and teacher `L29..L33` at EVERY
        trace token (same forward pass as CE).
    (c) `c_trace_ce_plus_align_deranged`: (a) + the same alignment loss toward teacher
        trajectories deranged across fit problems of the EXACT SAME LENGTH (step-aligned twin).
    (d) `d_align_only`: the alignment loss only, NO next-word CE loss (+ replay KL, equal steps).
  - Evaluation:
    - All 7 test lengths `L in (2, 3, 4, 6, 8, 12, 16)`: BOTH direct-answer accuracy AND
      worked-trace accuracy (student writes its own trace).
    - Statement-swap control at every test length: same question with the statements of another
      problem of the same length (answer-disjoint); reports as-written minus swapped gap.
    - Next-word NLL damage (`wm380`, `fl295`, `brand_new`) beside each arm.

Locked Reading (fixed BEFORE R2 runs, Referee Note 2026-12-02 15:55 PT):
  - "The reasoning shape transfers" ONLY IF (b) beats BOTH (a) and (c) at the longest
    qualifying length (or the next one down), with 95% CIs > 0, a swap gap >= 0.15, and
    no NLL damage.
  - "An extra state loss helps, content does not matter" if (b) = (c) > (a).
  - "Traces alone do the work" if (b) = (a).
  - Report (d) on its own, without a label.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import random
import sys
import time
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer

SCRIPT_DIR = Path(__file__).resolve().parent
for _p in (SCRIPT_DIR, SCRIPT_DIR.parent, SCRIPT_DIR.parent / "v4_reasoning_unlock"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import extract_partb_108_109_110_111_113b_cuda as PB
import item166_t1_variable_tracking as T1
import run_exploratory_item142_s4_e4b_base_cuda as S4
import run_exploratory_item142_stage0_arn_all4_cuda as S0
import run_exploratory_item142_stageBC_cuda as SBC
import run_exploratory_item156_working_out_relay_cuda as I156
import run_exploratory_item166_r0_teacher_traces_cuda as R0
import run_exploratory_item166_r1_student_probe_cka_cuda as R1

STUDENT_HF_ID = "google/gemma-4-E4B"
DONOR_BAND = R0.TEACHER_BAND_157      # (29, 30, 31, 32, 33)
RECIP_BAND = R1.STUDENT_BAND_157      # (14, 15, 16, 17, 18, 19)
SEEDS = (101, 102, 103)
N_STEPS = 400
WARMUP_STEPS = 32
ACCUM = 4
LR = 1.5e-4
BETA_KL = 1.0
ALIGN_WEIGHT = 0.40
WHITEN_ALPHA = 0.25
WHITEN_GAMMA = 0.02
SWAP_GAP_MIN = 0.15
NLL_DAMAGE_MAX_NATS = 0.01

ARMS = (
    ("a_trace_ce_only", 1.0, 0.0, False),
    ("b_trace_ce_plus_align", 1.0, ALIGN_WEIGHT, False),
    ("c_trace_ce_plus_align_deranged", 1.0, ALIGN_WEIGHT, True),
    ("d_align_only", 0.0, ALIGN_WEIGHT, False),
)


def _sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def _det_seed(tag: str) -> int:
    return int(hashlib.sha256(tag.encode()).hexdigest()[:8], 16) % (2**31 - 1)


def _paired_t_ci95_3seeds(deltas: list[float]) -> dict[str, Any]:
    arr = np.asarray(deltas, dtype=np.float64)
    mean = float(arr.mean())
    sd = float(arr.std(ddof=1)) if len(arr) > 1 else 0.0
    se = sd / math.sqrt(max(1, len(arr)))
    t_crit = 4.302652729911275 if len(arr) == 3 else 1.96
    lo, hi = mean - t_crit * se, mean + t_crit * se
    return {
        "mean": round(mean, 6),
        "per_seed": [round(float(x), 6) for x in arr.tolist()],
        "ci95": [round(float(lo), 6), round(float(hi), 6)],
        "sig_gt_0": bool(lo > 0.0),
    }


def _build_same_length_derangement(lengths: np.ndarray, seed: int = 166950) -> np.ndarray:
    """Derange problem indices strictly WITHIN each exact problem length L (asserts perm[i] != i and len[perm[i]] == len[i])."""
    n = len(lengths)
    perm = np.full(n, -1, dtype=np.int32)
    rng = np.random.default_rng(seed)
    for L in sorted(set(lengths.tolist())):
        idxs = np.where(lengths == L)[0]
        assert len(idxs) >= 2, f"Need >=2 fit problems at length L={L} for same-length derangement"
        p = rng.permutation(len(idxs))
        for k in range(len(idxs)):
            if p[k] == k:
                nxt = (k + 1) % len(idxs)
                p[k], p[nxt] = p[nxt], p[k]
        for k in range(len(idxs)):
            perm[idxs[k]] = idxs[p[k]]
    assert np.all(perm >= 0)
    assert np.all(perm != np.arange(n))
    assert np.all(lengths[perm] == lengths)
    return perm


def _resample_step_aligned(
    src_acts: np.ndarray,
    src_steps: np.ndarray,
    dst_steps: np.ndarray,
) -> np.ndarray:
    """Resample `src_acts` ([n_src, d]) to `len(dst_steps)` tokens aligned step-by-step with `dst_steps`."""
    n_dst = len(dst_steps)
    n_src = len(src_acts)
    idx_out = np.empty(n_dst, dtype=np.int64)
    for sid in sorted(set(dst_steps.tolist())):
        d_pos = np.where(dst_steps == sid)[0]
        s_pos = np.where(src_steps == sid)[0]
        if len(s_pos) > 0:
            pick = np.clip(np.round(np.linspace(0, len(s_pos) - 1, len(d_pos))).astype(np.int64), 0, len(s_pos) - 1)
            idx_out[d_pos] = s_pos[pick]
        else:
            # Fallback to global relative position if step marker absent
            rel = np.clip(np.round(d_pos * (max(1, n_src - 1) / float(max(1, n_dst - 1)))).astype(np.int64), 0, n_src - 1)
            idx_out[d_pos] = rel
    return src_acts[idx_out]


@torch.no_grad()
def _capture_e4b_fit_trace_acts(
    model,
    layers,
    fit_records: list[tuple[list[int], list[int]]],
    dev: torch.device,
) -> dict[int, list[np.ndarray]]:
    """Capture untouched E4B base fp16 activations at EVERY fit trace token for RECIP_BAND (B=1 unpadded)."""
    t0 = time.time()
    model.eval()
    out: dict[int, list[np.ndarray]] = {li: [] for li in RECIP_BAND}
    cap: dict[int, torch.Tensor] = {}
    hooks = [
        layers[li].register_forward_hook(
            lambda _m, _i, o, idx=li: cap.__setitem__(idx, (o[0] if isinstance(o, tuple) else o).detach())
        )
        for li in RECIP_BAND
    ]
    try:
        for pi, (fids, tpos) in enumerate(fit_records):
            cap.clear()
            inp = torch.tensor([fids], dtype=torch.long, device=dev)
            att = torch.ones_like(inp)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                PB._forward_hidden_only(model, inp, att)
            pt = torch.tensor(tpos, dtype=torch.long, device=dev)
            for li in RECIP_BAND:
                out[li].append(cap[li][0, pt, :].to(torch.float16).cpu().numpy())
            cap.clear()
            del inp, att, pt
            if (pi + 1) % 250 == 0 or (pi + 1) == len(fit_records):
                print(f"  [ITEM166_R2_CAP_E4B] {pi+1}/{len(fit_records)} ({time.time()-t0:.1f}s)", flush=True)
    finally:
        for hk in hooks:
            hk.remove()
    return out


def _prewarm_frozen_alignment_heads(
    e4b_fit_acts_base: dict[int, list[np.ndarray]],
    target_by_layer: dict[int, list[np.ndarray]],
    d_model: int,
    dev: torch.device,
    seed: int,
) -> dict[int, torch.nn.Module]:
    """Pre-warm frozen `SBC.TransitionMLP(d_in=d_model, d_hid=512, d_out=d_out)` heads directly on the
    captured untouched-E4B base fit trace activations (mathematically identical to running LoRA-OFF forward
    passes, saving ~15s/seed; saves/restores torch RNG state cleanly)."""
    cpu_rng = torch.get_rng_state()
    cuda_rng = torch.cuda.get_rng_state(dev) if torch.cuda.is_available() else None
    try:
        torch.manual_seed(seed)
        d_out = int(target_by_layer[RECIP_BAND[0]][0].shape[1])
        jpl_mlps = {li: SBC.TransitionMLP(d_in=d_model, d_hid=512, d_out=d_out).to(dev) for li in RECIP_BAND}
        pw_opt = torch.optim.AdamW([p for m in jpl_mlps.values() for p in m.parameters()], lr=2.5e-3, weight_decay=0.01)
        for li in RECIP_BAND:
            Xh = torch.from_numpy(np.concatenate(e4b_fit_acts_base[li], axis=0)).to(device=dev, dtype=torch.float32)
            Yz = torch.from_numpy(np.concatenate(target_by_layer[li], axis=0)).to(device=dev, dtype=torch.float32)
            for _ in range(250):
                ii = torch.randint(0, len(Xh), (min(512, len(Xh)),), device=dev)
                pr = jpl_mlps[li](Xh[ii])
                l_pw = (1.0 - F.cosine_similarity(pr, Yz[ii], dim=-1).mean()) + F.mse_loss(
                    F.normalize(pr, dim=-1), F.normalize(Yz[ii], dim=-1)
                )
                pw_opt.zero_grad(set_to_none=True)
                l_pw.backward()
                pw_opt.step()
            jpl_mlps[li].eval()
            for prm in jpl_mlps[li].parameters():
                prm.requires_grad_(False)
            del Xh, Yz
        del pw_opt
        torch.cuda.empty_cache()
        return jpl_mlps
    finally:
        torch.set_rng_state(cpu_rng)
        if cuda_rng is not None:
            torch.cuda.set_rng_state(cuda_rng, dev)


def _train_r2_one_seed(
    model,
    layers,
    d_model: int,
    fit_records: list[tuple[list[int], list[int]]],
    e4b_fit_acts_base: dict[int, list[np.ndarray]],
    target_by_layer: dict[int, list[np.ndarray]] | None,
    replay_seqs: np.ndarray,
    prompt_lens: np.ndarray,
    pad_id: int,
    dev: torch.device,
    *,
    arm_name: str,
    ce_w: float,
    align_w: float,
    seed: int,
    n_steps: int = N_STEPS,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Train one seed of one Item 166 R2 arm on `google/gemma-4-E4B` base with exact equal steps & replay KL."""
    t0 = time.time()
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)

    for p in model.parameters():
        p.requires_grad_(False)
    wrappers, lora_params = S4._attach_e4b_lora(layers, rank=16)

    def _set_lora(on: bool):
        for _, _, _, w in wrappers:
            w.active_scale = w.scale if on else 0.0

    use_ce = float(ce_w) > 0.0
    use_align = float(align_w) > 0.0
    assert use_ce or use_align

    jpl_mlps = None
    if use_align:
        assert target_by_layer is not None
        jpl_mlps = _prewarm_frozen_alignment_heads(e4b_fit_acts_base, target_by_layer, d_model, dev, seed=seed)

    n_fit = len(fit_records)
    rng = np.random.default_rng(seed)
    schedule: list[int] = []
    while len(schedule) < n_steps * ACCUM:
        schedule.extend(rng.permutation(n_fit).tolist())
    schedule = schedule[: n_steps * ACCUM]

    r_rng = np.random.default_rng(seed + 77700)
    r_perm = r_rng.permutation(len(replay_seqs))
    r_cur = 0

    opt = torch.optim.AdamW(lora_params, lr=LR, weight_decay=0.01, betas=(0.9, 0.95))
    ce0 = ce_end = 0.0
    al0 = al_end = 0.0
    kl0 = kl_end = 0.0

    try:
        model.train()
        for step in range(n_steps):
            frac = step / max(1, n_steps - 1)
            lr_mul = min(1.0, (step + 1) / float(WARMUP_STEPS)) * (0.15 + 0.85 * 0.5 * (1.0 + math.cos(math.pi * frac)))
            opt.param_groups[0]["lr"] = LR * lr_mul
            opt.zero_grad(set_to_none=True)

            # 1) Task loss (trace CE and/or trace-token alignment) over ACCUM=4 kept fit traces at B=1
            _set_lora(True)
            step_ce = 0.0
            step_al = 0.0
            for bi in range(ACCUM):
                inst_idx = schedule[step * ACCUM + bi]
                fids, tpos = fit_records[inst_idx]
                inp = torch.tensor([fids], dtype=torch.long, device=dev)
                att = torch.ones_like(inp)
                pt_t = torch.tensor(tpos, dtype=torch.long, device=dev)

                cap: dict[int, torch.Tensor] = {}
                hks = (
                    [
                        layers[li].register_forward_hook(
                            lambda _m, _i, out, idx=li: cap.__setitem__(idx, out[0] if isinstance(out, tuple) else out)
                        )
                        for li in RECIP_BAND
                    ]
                    if use_align
                    else []
                )
                try:
                    if use_ce:
                        with torch.autocast("cuda", dtype=torch.bfloat16):
                            lg_all = model(input_ids=inp, attention_mask=att, use_cache=False).logits[0]  # [T, V]
                        # Predict token tpos[k] from logits at position tpos[k] - 1
                        pred_pos = pt_t - 1
                        assert int(pred_pos.min().item()) >= 0
                        lg_tr = lg_all[pred_pos, :].float()
                        tgt_tr = inp[0, pt_t]
                        ce_v = F.cross_entropy(lg_tr, tgt_tr)
                        del lg_all, lg_tr, tgt_tr
                    else:
                        with torch.autocast("cuda", dtype=torch.bfloat16):
                            PB._forward_hidden_only(model, inp, att)
                        ce_v = inp.new_tensor(0.0, dtype=torch.float32)

                    if use_align:
                        loss_al = inp.new_tensor(0.0, dtype=torch.float32)
                        for li in RECIP_BAND:
                            hs = cap[li][0, pt_t, :].float()
                            zs = torch.from_numpy(target_by_layer[li][inst_idx]).to(device=dev, dtype=torch.float32)
                            pr = jpl_mlps[li](hs)
                            loss_al = loss_al + (
                                (1.0 - F.cosine_similarity(pr, zs, dim=-1).mean())
                                + F.mse_loss(F.normalize(pr, dim=-1), F.normalize(zs, dim=-1))
                            ) / float(len(RECIP_BAND))
                    else:
                        loss_al = inp.new_tensor(0.0, dtype=torch.float32)

                    total_loss = (float(ce_w) * ce_v + float(align_w) * loss_al) / float(ACCUM)
                    total_loss.backward()
                    step_ce += float(ce_v.item()) / float(ACCUM)
                    step_al += float(loss_al.item()) / float(ACCUM)
                finally:
                    for hk in hks:
                        hk.remove()
                del inp, att, pt_t, cap, ce_v, loss_al, total_loss

            # 2) Replay-buffer KL anchor (beta = 1.0) over 4 untouched continuations (exact Item 161/162b!)
            if r_cur + ACCUM > len(r_perm):
                r_perm, r_cur = r_rng.permutation(len(replay_seqs)), 0
            r_idxs = r_perm[r_cur : r_cur + ACCUM]
            r_cur += ACCUM
            step_kl = 0.0
            for ri in r_idxs.tolist():
                row_np = replay_seqs[ri].astype(np.int64)
                pl = int(prompt_lens[ri])
                valid_len = int(np.sum(row_np != pad_id))
                if valid_len <= pl + 1:
                    continue
                r_inp = torch.tensor([row_np[:valid_len].tolist()], dtype=torch.long, device=dev)
                _set_lora(False)
                with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                    b_lg = model(input_ids=r_inp, use_cache=False).logits[0, pl - 1 : valid_len - 1, :].float()
                    b_logp = F.log_softmax(b_lg, dim=-1)
                    b_p = b_logp.exp()
                del b_lg
                _set_lora(True)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    a_lg = model(input_ids=r_inp, use_cache=False).logits[0, pl - 1 : valid_len - 1, :].float()
                a_logp = F.log_softmax(a_lg, dim=-1)
                kl_v = (b_p * (b_logp - a_logp)).sum(dim=-1).mean()
                if step == 0:
                    assert float(kl_v.item()) < 1e-4, f"Expected step-0 KL==0, got {kl_v.item()}"
                (BETA_KL * kl_v / float(ACCUM)).backward()
                step_kl += float(kl_v.item()) / float(ACCUM)
                del r_inp, b_logp, b_p, a_lg, a_logp, kl_v

            torch.nn.utils.clip_grad_norm_(lora_params, 1.0)
            opt.step()
            if step == 0:
                ce0, al0, kl0 = step_ce, step_al, step_kl
            ce_end, al_end, kl_end = step_ce, step_al, step_kl
            if (step + 1) % 100 == 0 or (step + 1) == n_steps:
                print(
                    f"  [ITEM166_R2:{arm_name} s={seed}] step {step+1:3d}/{n_steps} | "
                    f"ce={step_ce:.4f} al={step_al:.4f} kl={step_kl:.4f} ({time.time()-t0:.1f}s)",
                    flush=True,
                )

        state = {
            n: {"lora_A": w.lora_A.detach().cpu(), "lora_B": w.lora_B.detach().cpu(), "scale": float(w.scale)}
            for n, _, _, w in wrappers
        }
    finally:
        model.eval()
        S4._detach_e4b_lora(wrappers)
        if jpl_mlps is not None:
            del jpl_mlps
        del opt
        gc.collect()
        torch.cuda.empty_cache()

    fro = math.sqrt(
        sum(float((v["lora_B"].float() @ v["lora_A"].float()).pow(2).sum().item()) * (v["scale"] ** 2) for v in state.values())
    )
    return state, {
        "arm": arm_name,
        "seed": int(seed),
        "n_steps": int(n_steps),
        "ce_w": float(ce_w),
        "align_w": float(align_w),
        "ce_step0": round(float(ce0), 6),
        "ce_final": round(float(ce_end), 6),
        "align_step0": round(float(al0), 6),
        "align_final": round(float(al_end), 6),
        "kl_step0": round(float(kl0), 6),
        "kl_final": round(float(kl_end), 6),
        "fro": round(fro, 5),
        "elapsed_sec": round(time.time() - t0, 1),
    }


def _eval_t1_full_with_swap(
    model,
    tok,
    ds: dict[str, Any],
    dev: torch.device,
    force_b1_dir: bool,
    force_b1_tr: bool,
    bs_short: int = 64,
    bs_long: int = 32,
) -> dict[int, dict[str, np.ndarray]]:
    """Evaluate direct-answer, worked-trace, AND statement-swap controls on all 7 test lengths."""
    fewshot = ds["fewshot"]
    out: dict[int, dict[str, np.ndarray]] = {}
    for L in T1.TEST_LENGTHS:
        items = ds["test_by_len"][L]
        swaps = ds["swap_by_len"][L]
        bs_use = bs_short if L <= 6 else bs_long
        max_toks = 14 * L + 20

        # 1) As-written direct
        dir_p = [T1.build_direct_prompt(it["problem"], fewshot) for it in items]
        dir_g = R0._greedy_generate_texts(model, tok, dir_p, max_new_tokens=12, mode="direct", dev=dev, batch_size=bs_use, force_b1=force_b1_dir)
        dir_h = np.array([1 if (T1.parse_direct_answer(g) == int(it["answer"])) else 0 for g, it in zip(dir_g, items)], dtype=np.uint8)

        # 2) Swapped direct
        sw_dir_p = [T1.build_direct_prompt(sw["problem"], fewshot) for sw in swaps]
        sw_dir_g = R0._greedy_generate_texts(model, tok, sw_dir_p, max_new_tokens=12, mode="direct", dev=dev, batch_size=bs_use, force_b1=force_b1_dir)
        sw_dir_orig_h = np.array([1 if (T1.parse_direct_answer(g) == int(sw["orig_answer"])) else 0 for g, sw in zip(sw_dir_g, swaps)], dtype=np.uint8)
        sw_dir_new_h = np.array([1 if (T1.parse_direct_answer(g) == int(sw["swapped_answer"])) else 0 for g, sw in zip(sw_dir_g, swaps)], dtype=np.uint8)

        # 3) As-written worked trace
        tr_p = [T1.build_trace_prompt(it["problem"], fewshot) for it in items]
        tr_g = R0._greedy_generate_texts(model, tok, tr_p, max_new_tokens=max_toks, mode="trace", dev=dev, batch_size=bs_use, force_b1=force_b1_tr)
        tr_parsed = [T1.verify_trace_and_extract_spans(g, it) for g, it in zip(tr_g, items)]
        wk_final_h = np.array([1 if p["final_correct"] else 0 for p in tr_parsed], dtype=np.uint8)
        wk_all_h = np.array([1 if p["all_steps_and_final_correct"] else 0 for p in tr_parsed], dtype=np.uint8)

        # 4) Swapped worked trace
        sw_tr_p = [T1.build_trace_prompt(sw["problem"], fewshot) for sw in swaps]
        sw_tr_g = R0._greedy_generate_texts(model, tok, sw_tr_p, max_new_tokens=max_toks, mode="trace", dev=dev, batch_size=bs_use, force_b1=force_b1_tr)
        sw_preds = []
        for g in sw_tr_g:
            clean = T1.truncate_trace_at_answer(g)
            pa = None
            for ln in clean.split("\n"):
                m = T1.ANS_LINE_RE.match(ln)
                if m is not None:
                    pa = int(m.group(1))
                    break
            sw_preds.append(pa)
        sw_wk_orig_h = np.array([1 if (p is not None and p == int(sw["orig_answer"])) else 0 for p, sw in zip(sw_preds, swaps)], dtype=np.uint8)
        sw_wk_new_h = np.array([1 if (p is not None and p == int(sw["swapped_answer"])) else 0 for p, sw in zip(sw_preds, swaps)], dtype=np.uint8)

        out[L] = {
            "direct_hit": dir_h,
            "swap_direct_orig_hit": sw_dir_orig_h,
            "swap_direct_new_hit": sw_dir_new_h,
            "worked_final_hit": wk_final_h,
            "worked_all_steps_hit": wk_all_h,
            "swap_worked_orig_hit": sw_wk_orig_h,
            "swap_worked_new_hit": sw_wk_new_h,
        }
    return out


def classify_r2_locked_reading(
    b_vs_a_by_len: dict[int, dict[str, Any]],
    b_vs_c_by_len: dict[int, dict[str, Any]],
    c_vs_a_by_len: dict[int, dict[str, Any]],
    b_swap_gap_by_len: dict[int, float],
    b_nll_deltas: dict[str, dict[str, Any]],
    qual_lengths_to_check: list[int],
) -> dict[str, Any]:
    """Apply the locked R2 reading (Referee Note 2026-12-02 15:55 PT) verbatim."""
    max_nll_delta = max(float(b_nll_deltas[k]["mean"]) for k in ("wm380", "fl295", "brand_new"))
    any_nll_sig_gt_tol = any(
        float(b_nll_deltas[k]["mean"]) > NLL_DAMAGE_MAX_NATS and bool(b_nll_deltas[k]["sig_gt_0"])
        for k in ("wm380", "fl295", "brand_new")
    )
    no_nll_damage = (max_nll_delta <= NLL_DAMAGE_MAX_NATS) and (not any_nll_sig_gt_tol)

    per_len_checks = {}
    transfers_hit = []
    content_irrel_hit = []
    any_b_gt_a = False

    for L in qual_lengths_to_check:
        b_gt_a = bool(b_vs_a_by_len[L]["ci95"][0] > 0.0)
        b_gt_c = bool(b_vs_c_by_len[L]["ci95"][0] > 0.0)
        c_gt_a = bool(c_vs_a_by_len[L]["ci95"][0] > 0.0)
        sg = float(b_swap_gap_by_len[L])
        swap_ok = sg >= SWAP_GAP_MIN
        if b_gt_a:
            any_b_gt_a = True
        if b_gt_a and b_gt_c and swap_ok and no_nll_damage:
            transfers_hit.append(L)
        if b_gt_a and c_gt_a and (not b_gt_c) and no_nll_damage:
            content_irrel_hit.append(L)
        per_len_checks[f"L{L}"] = {
            "b_gt_a_ci95_gt_0": b_gt_a,
            "b_gt_c_ci95_gt_0": b_gt_c,
            "c_gt_a_ci95_gt_0": c_gt_a,
            "b_swap_gap": round(sg, 5),
            "swap_gap_ge_0p15": swap_ok,
        }

    if transfers_hit:
        verdict = "The reasoning shape transfers"
    elif content_irrel_hit:
        verdict = "An extra state loss helps, content does not matter"
    elif not any_b_gt_a:
        verdict = "Traces alone do the work"
    else:
        verdict = "mixed, not classified"

    return {
        "locked_reading": verdict,
        "checked_qualifying_lengths": qual_lengths_to_check,
        "transfers_qualified_at_lengths": transfers_hit,
        "content_irrelevant_qualified_at_lengths": content_irrel_hit,
        "no_nll_damage": bool(no_nll_damage),
        "max_nll_delta_nats": round(max_nll_delta, 6),
        "nll_damage_threshold_nats": NLL_DAMAGE_MAX_NATS,
        "per_length_checks": per_len_checks,
    }


def _self_test() -> None:
    # 1) Test same-length derangement & step-aligned resampling
    lens = np.array([2, 2, 2, 3, 3, 4, 4, 4], dtype=np.int16)
    perm = _build_same_length_derangement(lens, seed=166950)
    assert np.all(perm != np.arange(len(lens))) and np.all(lens[perm] == lens)
    src = np.arange(10 * 4, dtype=np.float32).reshape(10, 4)
    out = _resample_step_aligned(src, np.array([1, 1, 1, 1, 2, 2, 2, 3, 3, 3]), np.array([1, 1, 2, 2, 2, 2, 3, 3]))
    assert out.shape == (8, 4)

    # 2) Test all 4 branches of locked reading classifier
    good_nll = {k: {"mean": 0.001, "sig_gt_0": False} for k in ("wm380", "fl295", "brand_new")}
    bad_nll = {**good_nll, "wm380": {"mean": 0.05, "sig_gt_0": True}}
    pos = {"ci95": [0.05, 0.25]}
    zero = {"ci95": [-0.05, 0.05]}

    c1 = classify_r2_locked_reading({12: pos, 8: zero}, {12: pos, 8: zero}, {12: zero, 8: zero}, {12: 0.45, 8: 0.40}, good_nll, [12, 8])
    assert c1["locked_reading"] == "The reasoning shape transfers"
    c1_bad_swap = classify_r2_locked_reading({12: pos, 8: zero}, {12: pos, 8: zero}, {12: zero, 8: zero}, {12: 0.10, 8: 0.10}, good_nll, [12, 8])
    assert c1_bad_swap["locked_reading"] == "mixed, not classified"
    c1_bad_nll = classify_r2_locked_reading({12: pos, 8: zero}, {12: pos, 8: zero}, {12: zero, 8: zero}, {12: 0.45, 8: 0.40}, bad_nll, [12, 8])
    assert c1_bad_nll["locked_reading"] == "mixed, not classified"
    c2 = classify_r2_locked_reading({12: pos, 8: zero}, {12: zero, 8: zero}, {12: pos, 8: zero}, {12: 0.45, 8: 0.40}, good_nll, [12, 8])
    assert c2["locked_reading"] == "An extra state loss helps, content does not matter"
    c3 = classify_r2_locked_reading({12: zero, 8: zero}, {12: zero, 8: zero}, {12: zero, 8: zero}, {12: 0.45, 8: 0.40}, good_nll, [12, 8])
    assert c3["locked_reading"] == "Traces alone do the work"
    print("[ITEM166_R2_SELF_TEST] PASS (same-length derangement, step resampling, and all 5 locked-reading cases verified)")


def main() -> None:
    repo_root = Path(__file__).resolve().parents[5]
    ap = argparse.ArgumentParser(description="Item 166 R2: trajectory shape transfer (4 approved arms x 3 seeds)")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--r0-report-json", type=Path, default=SCRIPT_DIR.parent / "v4_reasoning_unlock" / "exploratory_item166_r0_teacher_traces_report.json")
    ap.add_argument("--r0-pack-npz", type=Path, default=repo_root.parent / "item166_out" / "item166_r0_teacher_pack_local.npz")
    ap.add_argument("--replay-buffer-npz", type=Path, required=False)
    ap.add_argument("--eval-donors-npz", type=Path, required=False)
    ap.add_argument("--brand-new-jsonl", type=Path, required=False)
    ap.add_argument("--out-dir", type=Path, default=repo_root.parent / "item166_out" / "r2")
    ap.add_argument(
        "--out-json",
        type=Path,
        default=SCRIPT_DIR.parent / "v4_reasoning_unlock" / "exploratory_item166_r2_trajectory_transfer_report.json",
    )
    ap.add_argument("--n-steps", type=int, default=N_STEPS)
    ap.add_argument("--bs-short", type=int, default=64)
    ap.add_argument("--bs-long", type=int, default=32)
    args = ap.parse_args()

    if args.self_test:
        _self_test()
        return

    assert torch.cuda.is_available(), "CUDA GPU required for Item 166 R2"
    assert args.replay_buffer_npz and args.eval_donors_npz and args.brand_new_jsonl
    t0_all = time.time()
    hf_token = os.environ.get("HF_TOKEN") or None

    # 1) Hard check on R0 Task-Difficulty Gate BEFORE loading weights or training!
    r0_rep = json.loads(args.r0_report_json.read_text(encoding="utf-8"))
    r0_rep_sha = _sha256_file(args.r0_report_json)
    gate = r0_rep["task_difficulty_gate"]
    assert gate["task_usable"] is True and gate["r2_authorized_by_gate"] is True, (
        f"R0 task-difficulty gate FAILED — R2 is blocked: {gate}"
    )
    longest_qual = int(gate["longest_qualifying_length"])
    next_down = int(gate["next_length_down"])
    qual_check_lens = [longest_qual, next_down] if next_down != longest_qual else [longest_qual]
    print(
        f"[ITEM166_R2] R0 difficulty gate PASSED: longest_qual=L{longest_qual}, next_down=L{next_down}, "
        f"n_steps={args.n_steps}, seeds={SEEDS}",
        flush=True,
    )

    ds = T1.generate_item166_datasets()
    assert ds["manifest"]["sha256"]["fit"] == r0_rep["dataset_manifest"]["sha256"]["fit"]
    assert ds["manifest"]["sha256"]["test"] == r0_rep["dataset_manifest"]["sha256"]["test"]

    r0_pack_sha = _sha256_file(args.r0_pack_npz)
    pack = dict(np.load(args.r0_pack_npz, allow_pickle=False))
    n_fit_kept = int(len(pack["fit_kept_item_idx"]))
    fit_lengths = pack["fit_kept_lengths"].astype(np.int16)

    # Reconstruct exact per-problem token lists & step maps from R0 pack
    fit_records: list[tuple[list[int], list[int]]] = []
    fit_tok_steps_list: list[np.ndarray] = []
    t_acts_per_prob: dict[int, list[np.ndarray]] = {dl: [] for dl in DONOR_BAND}
    fid_flat = pack["fit_full_ids_flat"]
    fid_off = pack["fit_full_ids_offsets"]
    tr_flat = pack["fit_trace_tok_in_full_flat"]
    tr_off = pack["fit_trace_offsets"]
    tok_steps = pack["fit_tok_steps"]
    for i in range(n_fit_kept):
        f0, f1 = int(fid_off[i]), int(fid_off[i + 1])
        t0_i, t1_i = int(tr_off[i]), int(tr_off[i + 1])
        fit_records.append((fid_flat[f0:f1].tolist(), tr_flat[t0_i:t1_i].tolist()))
        fit_tok_steps_list.append(tok_steps[t0_i:t1_i])
        for dl in DONOR_BAND:
            t_acts_per_prob[dl].append(pack[f"fit_L{dl}"][t0_i:t1_i])

    # Load student google/gemma-4-E4B base
    model, tok, rev_e4b = PB._load_model_bf16(STUDENT_HF_ID, hf_token)
    dev = next(model.parameters()).device
    pad_id = int(tok.pad_token_id) if tok.pad_token_id is not None else int(tok.eos_token_id)
    layers, emb = PB._find_decoder_layers_and_embed(model)
    d_model = int(emb.weight.shape[1])
    assert len(layers) == 42 and d_model == 2560

    # Verify batch vs B=1 parity for E4B generation
    fewshot = ds["fewshot"]
    s_dir = [T1.build_direct_prompt(it["problem"], fewshot) for it in ds["test_by_len"][4][:4]]
    s_tr = [T1.build_trace_prompt(it["problem"], fewshot) for it in ds["test_by_len"][4][:4]]
    p_dir_ok, p_dir_n = R0._verify_batch_vs_b1_parity(model, tok, s_dir, max_new_tokens=12, mode="direct", dev=dev)
    p_tr_ok, p_tr_n = R0._verify_batch_vs_b1_parity(model, tok, s_tr, max_new_tokens=72, mode="trace", dev=dev)
    force_b1_dir, force_b1_tr = (not p_dir_ok), (not p_tr_ok)
    print(f"[ITEM166_R2] E4B gen parity: direct={p_dir_n}/4 trace={p_tr_n}/4", flush=True)

    # Capture untouched E4B fit trace activations & fit whitened Procrustes (alpha=0.25, gamma=0.02)
    e4b_fit_acts_base = _capture_e4b_fit_trace_acts(model, layers, fit_records, dev)
    d_idx_map = [DONOR_BAND[int(round((len(DONOR_BAND) - 1) * (j / float(len(RECIP_BAND) - 1))))] for j in range(len(RECIP_BAND))]
    same_len_perm = _build_same_length_derangement(fit_lengths, seed=166950)

    target_real_by_layer: dict[int, list[np.ndarray]] = {}
    target_deranged_by_layer: dict[int, list[np.ndarray]] = {}
    for rl, dl in zip(RECIP_BAND, d_idx_map):
        X_fit = np.concatenate(t_acts_per_prob[dl], axis=0)
        Y_fit = np.concatenate(e4b_fit_acts_base[rl], axis=0)
        mp = I156._fit_whitened_procrustes(X_fit, Y_fit, alpha=WHITEN_ALPHA, gamma=WHITEN_GAMMA)
        mapped_real = [I156._apply_map(a, mp).astype(np.float16) for a in t_acts_per_prob[dl]]
        target_real_by_layer[rl] = mapped_real
        der_list = []
        for i in range(n_fit_kept):
            j = int(same_len_perm[i])
            der_list.append(_resample_step_aligned(mapped_real[j], fit_tok_steps_list[j], fit_tok_steps_list[i]))
        target_deranged_by_layer[rl] = der_list
        del X_fit, Y_fit
    del t_acts_per_prob, pack
    gc.collect()
    print(f"[ITEM166_R2] Fitted whitened Procrustes (alpha={WHITEN_ALPHA}, gamma={WHITEN_GAMMA}) for L29..L33 -> L14..L19", flush=True)

    # Load saved E4B replay buffer + exact NLL eval suites (wm380, fl295, brand_new)
    rb = np.load(args.replay_buffer_npz, allow_pickle=False)
    replay_seqs = rb["seqs"]
    prompt_lens = rb["prompt_lens"]
    replay_sha = _sha256_file(args.replay_buffer_npz)

    tok_ref = AutoTokenizer.from_pretrained(SBC.REF_TOKENIZER_ID, token=hf_token)
    dt = np.load(args.eval_donors_npz, allow_pickle=True)
    wm_f, wm_o = dt["wm_ev_ids_flat"], dt["wm_ev_ids_off"]
    wm_seqs = [SBC._encode_native(tok, tok_ref.decode(wm_f[int(wm_o[i]) : int(wm_o[i + 1])].astype(np.int64)[:512].tolist()))[:512] for i in range(len(wm_o) - 1)]
    lg_f, lg_o = dt["lg_ev_ids_flat"], dt["lg_ev_ids_off"]
    fl_seqs = [SBC._encode_native(tok, tok_ref.decode(lg_f[int(lg_o[i]) : int(lg_o[i + 1])].astype(np.int64)[:512].tolist()))[:512] for i in range(len(lg_o) - 1)]
    bn_rows = [json.loads(l) for l in args.brand_new_jsonl.read_text(encoding="utf-8").splitlines() if l.strip()]
    bn_seqs = [SBC._encode_native(tok, r["text"])[:512] for r in bn_rows]
    eff_bs_nll, _ = SBC._check_pad_guard(model, wm_seqs[:20], pad_id, dev, 4)

    guard_seqs = bn_seqs[:4]
    base_guard_lp = []
    model.eval()
    with torch.no_grad():
        for sq in guard_seqs:
            inp = torch.tensor([sq], dtype=torch.long, device=dev)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                lg = model(input_ids=inp, use_cache=False).logits[0, -1].float()
            base_guard_lp.append(F.log_softmax(lg, dim=-1).detach())

    def _eval_nll_all() -> dict[str, float]:
        return {
            "wm380": float(SBC._eval_nll_bf16(model, wm_seqs, None, pad_id, dev, eff_bs_nll)["nll_cv2"]),
            "fl295": float(SBC._eval_nll_bf16(model, fl_seqs, None, pad_id, dev, eff_bs_nll)["nll_cv2"]),
            "brand_new": float(SBC._eval_nll_bf16(model, bn_seqs, None, pad_id, dev, eff_bs_nll)["nll_cv2"]),
        }

    # Untouched E4B baseline evaluation (T1 + swaps + NLL)
    print("[ITEM166_R2] Evaluating untouched E4B base (T1 all lengths + statement-swap + wm380/fl295/brand_new NLL)...", flush=True)
    base_t1 = _eval_t1_full_with_swap(model, tok, ds, dev, force_b1_dir, force_b1_tr, args.bs_short, args.bs_long)
    base_nll = _eval_nll_all()
    print(
        f"  [ITEM166_R2:UNTOUCHED] wm380={base_nll['wm380']:.4f} fl295={base_nll['fl295']:.4f} bn={base_nll['brand_new']:.4f} | "
        f"L{longest_qual} dir={base_t1[longest_qual]['direct_hit'].mean():.3f} wk={base_t1[longest_qual]['worked_final_hit'].mean():.3f}",
        flush=True,
    )

    def _eval_adapter_state(state: dict[str, Any], tag: str) -> dict[str, Any]:
        wrappers, _ = S4._attach_e4b_lora(layers, rank=16)
        try:
            for n, _, _, w in wrappers:
                w.lora_A.data.copy_(state[n]["lora_A"].to(dev))
                w.lora_B.data.copy_(state[n]["lora_B"].to(dev))
                w.scale = float(state[n]["scale"])
            # Toggle guard: LoRA OFF must match untouched base identically
            for _, _, _, w in wrappers:
                w.active_scale = 0.0
            model.eval()
            max_tg_kl = 0.0
            with torch.no_grad():
                for sq, blp in zip(guard_seqs, base_guard_lp):
                    inp = torch.tensor([sq], dtype=torch.long, device=dev)
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        lg = model(input_ids=inp, use_cache=False).logits[0, -1].float()
                    alp = F.log_softmax(lg, dim=-1)
                    kl = float((blp.exp() * (blp - alp)).sum().item())
                    max_tg_kl = max(max_tg_kl, abs(kl))
            assert max_tg_kl < 1e-4, f"Toggle guard failed on {tag}: max_kl={max_tg_kl}"

            for _, _, _, w in wrappers:
                w.active_scale = w.scale
            t1_res = _eval_t1_full_with_swap(model, tok, ds, dev, force_b1_dir, force_b1_tr, args.bs_short, args.bs_long)
            nll_res = _eval_nll_all()
            return {"t1": t1_res, "nll": nll_res, "toggle_guard_max_kl": round(max_tg_kl, 8)}
        finally:
            model.eval()
            S4._detach_e4b_lora(wrappers)
            gc.collect()
            torch.cuda.empty_cache()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    arm_evals: dict[str, list[dict[str, Any]]] = {}
    arm_diags: dict[str, list[dict[str, Any]]] = {}

    for arm_name, ce_w, al_w, use_deranged in ARMS:
        evs_a, dgs_a = [], []
        tgt_d = (target_deranged_by_layer if use_deranged else target_real_by_layer) if al_w > 0.0 else None
        for sd in SEEDS:
            ckpt_p = args.out_dir / f"item166_r2_{arm_name}_s{sd}.pt"
            if ckpt_p.exists():
                ck = torch.load(ckpt_p, map_location="cpu", weights_only=False)
                state, diag = ck["adapter_state"], ck["diag"]
                print(f"[ITEM166_R2] RESUMED {ckpt_p.name}", flush=True)
            else:
                state, diag = _train_r2_one_seed(
                    model, layers, d_model, fit_records, e4b_fit_acts_base, tgt_d,
                    replay_seqs, prompt_lens, pad_id, dev,
                    arm_name=arm_name, ce_w=ce_w, align_w=al_w, seed=sd, n_steps=args.n_steps,
                )
                torch.save({"adapter_state": state, "diag": diag}, ckpt_p)
            ev = _eval_adapter_state(state, f"{arm_name}_s{sd}")
            evs_a.append(ev)
            dgs_a.append(diag)
            t_lq = ev["t1"][longest_qual]
            print(
                f"  [ITEM166_R2_EVAL:{arm_name} s={sd}] L{longest_qual} wk={t_lq['worked_final_hit'].mean():.3f} "
                f"(swap_gap={t_lq['worked_final_hit'].mean()-t_lq['swap_worked_orig_hit'].mean():+.3f}, sw_new={t_lq['swap_worked_new_hit'].mean():.3f}) "
                f"dir={t_lq['direct_hit'].mean():.3f} | "
                f"dNLL wm={ev['nll']['wm380']-base_nll['wm380']:+.5f} fl={ev['nll']['fl295']-base_nll['fl295']:+.5f} bn={ev['nll']['brand_new']-base_nll['brand_new']:+.5f}",
                flush=True,
            )
        arm_evals[arm_name] = evs_a
        arm_diags[arm_name] = dgs_a

    # Summarize every arm across all 7 test lengths + NLL deltas
    def _summarize_arm(arm_name: str, evs: list[dict[str, Any]], dgs: list[dict[str, Any]]) -> dict[str, Any]:
        by_len = {}
        for L in T1.TEST_LENGTHS:
            dir_m = np.mean([e["t1"][L]["direct_hit"].astype(np.float64) for e in evs], axis=0)
            sw_dir_orig_m = np.mean([e["t1"][L]["swap_direct_orig_hit"].astype(np.float64) for e in evs], axis=0)
            sw_dir_new_m = np.mean([e["t1"][L]["swap_direct_new_hit"].astype(np.float64) for e in evs], axis=0)
            wk_m = np.mean([e["t1"][L]["worked_final_hit"].astype(np.float64) for e in evs], axis=0)
            wk_all_m = np.mean([e["t1"][L]["worked_all_steps_hit"].astype(np.float64) for e in evs], axis=0)
            sw_wk_orig_m = np.mean([e["t1"][L]["swap_worked_orig_hit"].astype(np.float64) for e in evs], axis=0)
            sw_wk_new_m = np.mean([e["t1"][L]["swap_worked_new_hit"].astype(np.float64) for e in evs], axis=0)

            by_len[f"L{L}"] = {
                "direct_3seed_mean": round(float(dir_m.mean()), 5),
                "direct_per_seed": [round(float(e["t1"][L]["direct_hit"].mean()), 5) for e in evs],
                "direct_swap_orig_acc": round(float(sw_dir_orig_m.mean()), 5),
                "direct_swap_new_acc": round(float(sw_dir_new_m.mean()), 5),
                "direct_swap_gap": S0._paired_boot_diff_ci(dir_m, sw_dir_orig_m, _det_seed(f"166r2|{arm_name}|L{L}|dsw")),
                "worked_final_3seed_mean": round(float(wk_m.mean()), 5),
                "worked_final_per_seed": [round(float(e["t1"][L]["worked_final_hit"].mean()), 5) for e in evs],
                "worked_all_steps_3seed_mean": round(float(wk_all_m.mean()), 5),
                "worked_swap_orig_acc": round(float(sw_wk_orig_m.mean()), 5),
                "worked_swap_new_acc": round(float(sw_wk_new_m.mean()), 5),
                "worked_swap_gap": S0._paired_boot_diff_ci(wk_m, sw_wk_orig_m, _det_seed(f"166r2|{arm_name}|L{L}|wsw")),
            }
        nll_deltas = {
            k: _paired_t_ci95_3seeds([e["nll"][k] - base_nll[k] for e in evs])
            for k in ("wm380", "fl295", "brand_new")
        }
        return {
            "arm": arm_name,
            "by_length": by_len,
            "nll_delta_vs_untouched": nll_deltas,
            "train_diagnostics_per_seed": dgs,
            "toggle_guard_max_kl": max(e["toggle_guard_max_kl"] for e in evs),
        }

    arms_summary = {an: _summarize_arm(an, arm_evals[an], arm_diags[an]) for an, _, _, _ in ARMS}

    # Paired item-bootstrap contrasts between (b), (a), and (c) across all 7 lengths for worked & direct
    def _paired_contrast_all_lens(arm_hi: str, arm_lo: str, key: str) -> dict[int, dict[str, Any]]:
        out_c = {}
        for L in T1.TEST_LENGTHS:
            v_hi = np.mean([e["t1"][L][key].astype(np.float64) for e in arm_evals[arm_hi]], axis=0)
            v_lo = np.mean([e["t1"][L][key].astype(np.float64) for e in arm_evals[arm_lo]], axis=0)
            out_c[L] = S0._paired_boot_diff_ci(v_hi, v_lo, _det_seed(f"166r2|{arm_hi}_vs_{arm_lo}|{key}|L{L}"))
        return out_c

    wk_b_vs_a = _paired_contrast_all_lens("b_trace_ce_plus_align", "a_trace_ce_only", "worked_final_hit")
    wk_b_vs_c = _paired_contrast_all_lens("b_trace_ce_plus_align", "c_trace_ce_plus_align_deranged", "worked_final_hit")
    wk_c_vs_a = _paired_contrast_all_lens("c_trace_ce_plus_align_deranged", "a_trace_ce_only", "worked_final_hit")
    dir_b_vs_a = _paired_contrast_all_lens("b_trace_ce_plus_align", "a_trace_ce_only", "direct_hit")
    dir_b_vs_c = _paired_contrast_all_lens("b_trace_ce_plus_align", "c_trace_ce_plus_align_deranged", "direct_hit")
    dir_c_vs_a = _paired_contrast_all_lens("c_trace_ce_plus_align_deranged", "a_trace_ce_only", "direct_hit")

    b_wk_sw_gap = {L: float(arms_summary["b_trace_ce_plus_align"]["by_length"][f"L{L}"]["worked_swap_gap"]["diff"]) for L in T1.TEST_LENGTHS}
    b_dir_sw_gap = {L: float(arms_summary["b_trace_ce_plus_align"]["by_length"][f"L{L}"]["direct_swap_gap"]["diff"]) for L in T1.TEST_LENGTHS}

    reading_worked = classify_r2_locked_reading(
        wk_b_vs_a, wk_b_vs_c, wk_c_vs_a, b_wk_sw_gap,
        arms_summary["b_trace_ce_plus_align"]["nll_delta_vs_untouched"], qual_check_lens,
    )
    reading_direct = classify_r2_locked_reading(
        dir_b_vs_a, dir_b_vs_c, dir_c_vs_a, b_dir_sw_gap,
        arms_summary["b_trace_ce_plus_align"]["nll_delta_vs_untouched"], qual_check_lens,
    )

    # Save per-item binary hits outside git
    hits_npz = args.out_dir / "item166_r2_per_item_hits_local.npz"
    hp: dict[str, Any] = {"seeds": np.array(SEEDS, dtype=np.int32)}
    for L in T1.TEST_LENGTHS:
        for k, arr in base_t1[L].items():
            hp[f"untouched__L{L}__{k}"] = arr
        for an, _, _, _ in ARMS:
            for k in base_t1[L].keys():
                hp[f"{an}__L{L}__{k}"] = np.stack([e["t1"][L][k] for e in arm_evals[an]], axis=0)
    np.savez_compressed(hits_npz, **hp)
    hits_sha = _sha256_file(hits_npz)

    untouched_summary = {}
    for L in T1.TEST_LENGTHS:
        bL = base_t1[L]
        untouched_summary[f"L{L}"] = {
            "direct_acc": round(float(bL["direct_hit"].mean()), 5),
            "direct_swap_gap": round(float(bL["direct_hit"].mean() - bL["swap_direct_orig_hit"].mean()), 5),
            "worked_final_acc": round(float(bL["worked_final_hit"].mean()), 5),
            "worked_all_steps_acc": round(float(bL["worked_all_steps_hit"].mean()), 5),
            "worked_swap_gap": round(float(bL["worked_final_hit"].mean() - bL["swap_worked_orig_hit"].mean()), 5),
        }

    report = {
        "status": "EXPLORATORY_UNREGISTERED",
        "item": "item166_r2_trajectory_shape_transfer",
        "source_directive": "REFEREE NOTE, 2026-12-02 15:55 PT — BENJAMIN APPROVED R2 (arms a/b/c/d ONLY, base models only)",
        "script_sha256": _sha256_file(Path(__file__).resolve()),
        "r0_report_sha256": r0_rep_sha,
        "r0_pack_sha256": r0_pack_sha,
        "replay_buffer_sha256": replay_sha,
        "per_item_hits_npz": hits_npz.name,
        "per_item_hits_sha256": hits_sha,
        "student_model": {"hf_id": STUDENT_HF_ID, "rev_sha": rev_e4b, "lora_placement": "S4_L2_to_L41_rank16", "precision": "bfloat16"},
        "hyperparameters": {
            "seeds": list(SEEDS),
            "n_steps_equal_all_arms": int(args.n_steps),
            "warmup_steps": WARMUP_STEPS,
            "accum": ACCUM,
            "lr": LR,
            "kl_beta": BETA_KL,
            "align_weight": ALIGN_WEIGHT,
            "whitened_procrustes_alpha": WHITEN_ALPHA,
            "whitened_procrustes_gamma": WHITEN_GAMMA,
            "donor_band": list(DONOR_BAND),
            "recip_band": list(RECIP_BAND),
            "n_fit_kept_traces": n_fit_kept,
        },
        "untouched_e4b_base": {
            "by_length": untouched_summary,
            "nll": {k: round(v, 5) for k, v in base_nll.items()},
        },
        "arms_abc_for_locked_reading": {
            k: arms_summary[k] for k in ("a_trace_ce_only", "b_trace_ce_plus_align", "c_trace_ce_plus_align_deranged")
        },
        "paired_contrasts_worked": {
            "b_minus_a": {f"L{L}": wk_b_vs_a[L] for L in T1.TEST_LENGTHS},
            "b_minus_c": {f"L{L}": wk_b_vs_c[L] for L in T1.TEST_LENGTHS},
            "c_minus_a": {f"L{L}": wk_c_vs_a[L] for L in T1.TEST_LENGTHS},
        },
        "paired_contrasts_direct": {
            "b_minus_a": {f"L{L}": dir_b_vs_a[L] for L in T1.TEST_LENGTHS},
            "b_minus_c": {f"L{L}": dir_b_vs_c[L] for L in T1.TEST_LENGTHS},
            "c_minus_a": {f"L{L}": dir_c_vs_a[L] for L in T1.TEST_LENGTHS},
        },
        "locked_reading_worked_trace_primary": reading_worked,
        "locked_reading_direct_answer_companion": reading_direct,
        "arm_d_alignment_only_unlabelled": {
            "label": None,
            "note": "Reported on its own without a verdict label per Referee Note 2026-12-02 15:55 PT.",
            **arms_summary["d_align_only"],
        },
        "elapsed_s": round(time.time() - t0_all, 1),
    }

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    out_sha = _sha256_file(args.out_json)
    print(
        f"[ITEM166_R2] DONE_OK json={args.out_json.name} sha={out_sha[:12]} | "
        f"worked_reading={reading_worked['locked_reading']!r} | "
        f"direct_reading={reading_direct['locked_reading']!r} | elapsed_s={report['elapsed_s']}",
        flush=True,
    )


if __name__ == "__main__":
    main()
