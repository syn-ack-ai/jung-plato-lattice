#!/usr/bin/env python3
"""
Exploratory Item 167 — R2: Trajectory Shape Transfer on T1c (`google/gemma-4-E4B` Base, NEXT G4 SESSION).
(Referee Note 2026-12-02 16:00 PT + Referee Add-On 16:10 PT + Referee Correction 16:15 PT;
AUTHOR-APPROVED TRAINING FOR THESE FOUR ARMS ONLY AT THE NEXT G4 SESSION.)

STATUS: EXPLORATORY_UNREGISTERED (AUTHOR-APPROVED TRAINING for arms a/b/c/d ONLY at next G4 session;
pre-committed BEFORE running; base models ONLY; ZERO task text or activations in git).

Exact Specification:
  - Student: `google/gemma-4-E4B` base (`bf16`, native single BOS, LoRA as Item 161:
    `S4._attach_e4b_lora` on L2..L41 rank=16, PLE & KV-sharing untouched).
  - Equal steps (`N_STEPS = 400`, warmup 32, cosine 0.15 floor, accum 4, lr=1.5e-4, Replay KL beta=1.0),
    seeds `101, 102, 103`, ONLY arms:
      (a) `a_trace_ce_only`: next-word CE on kept fit traces only (+ replay KL).
      (b) `b_trace_ce_plus_align`: (a) + Item 157 part 3b alignment loss (whitened Procrustes,
          `alpha=0.25, gamma=0.02`, `weight=0.40`, `1 - cos + mse`, frozen `SBC.TransitionMLP`)
          between E4B student band (default `L14..L19`, or R1b-recorded window) and teacher band
          (default `L29..L33`, or R1b-recorded window) at EVERY trace token.
      (c) `c_trace_ce_plus_align_deranged`: (a) + same alignment loss toward teacher trajectories
          deranged across fit problems of the EXACT SAME LENGTH (step-aligned twin).
      (d) `d_align_only`: alignment loss only, NO next-word CE loss (+ replay KL, equal steps),
          reported on its own WITHOUT a label.
  - Reports BOTH shortcut rates (`shortcut_sum_all`, `shortcut_parity`, `>= 3x` AND `>= 5` count
    "uses a shortcut" flag per Referee Note 20:25 PT Point 4) for EVERY arm and untouched E4B at
    EVERY length, statement-swap gap, NLL damage (`wm380, fl295, brand_new`), and the locked reading
    verbatim.
  - Primary R2 outcome (Referee Note 2026-12-02 20:25 PT Point 5, clarified BEFORE R2 runs):
    R0 showed direct accuracy is near 0 for BOTH models at L >= 6 (31B 0.01-0.03), so the SOLE
    primary R2 outcome is the student's WORKED final accuracy at L=16 (or L=12), with
    all-steps-correct accuracy reported beside it; direct accuracy is reported descriptively and
    NOT read. Rest unchanged: (b) beats BOTH (a) and (c), 95% CIs > 0, statement-swap gap >= 0.15,
    no NLL damage.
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
import item167_t1c_interleaved_chains as T1C
import run_exploratory_item142_s4_e4b_base_cuda as S4
import run_exploratory_item142_stage0_arn_all4_cuda as S0
import run_exploratory_item142_stageBC_cuda as SBC
import run_exploratory_item156_working_out_relay_cuda as I156
import run_exploratory_item167_r0_teacher_traces_cuda as R0
import run_exploratory_item167_r1_student_probe_cka_cuda as R1

STUDENT_HF_ID = "google/gemma-4-E4B"
DEFAULT_DONOR_BAND = R0.TEACHER_BAND_157  # (29, 30, 31, 32, 33)
DEFAULT_RECIP_BAND = R1.STUDENT_BAND_157  # (14, 15, 16, 17, 18, 19)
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
    return {"mean": round(mean, 6), "per_seed": [round(float(x), 6) for x in arr.tolist()], "ci95": [round(float(lo), 6), round(float(hi), 6)], "sig_gt_0": bool(lo > 0.0)}


def _build_same_length_derangement(lengths: np.ndarray, seed: int = 167950) -> np.ndarray:
    n = len(lengths)
    perm = np.full(n, -1, dtype=np.int32)
    rng = np.random.default_rng(seed)
    for L in sorted(set(lengths.tolist())):
        idxs = np.where(lengths == L)[0]
        assert len(idxs) >= 2
        p = rng.permutation(len(idxs))
        for k in range(len(idxs)):
            if p[k] == k:
                nxt = (k + 1) % len(idxs)
                p[k], p[nxt] = p[nxt], p[k]
        for k in range(len(idxs)):
            perm[idxs[k]] = idxs[p[k]]
    assert np.all(perm >= 0) and np.all(perm != np.arange(n)) and np.all(lengths[perm] == lengths)
    return perm


def _resample_step_aligned(src_acts: np.ndarray, src_steps: np.ndarray, dst_steps: np.ndarray) -> np.ndarray:
    n_dst, n_src = len(dst_steps), len(src_acts)
    idx_out = np.empty(n_dst, dtype=np.int64)
    for sid in sorted(set(dst_steps.tolist())):
        d_pos = np.where(dst_steps == sid)[0]
        s_pos = np.where(src_steps == sid)[0]
        if len(s_pos) > 0:
            pick = np.clip(np.round(np.linspace(0, len(s_pos) - 1, len(d_pos))).astype(np.int64), 0, len(s_pos) - 1)
            idx_out[d_pos] = s_pos[pick]
        else:
            idx_out[d_pos] = np.clip(np.round(d_pos * (max(1, n_src - 1) / float(max(1, n_dst - 1)))).astype(np.int64), 0, n_src - 1)
    return src_acts[idx_out]


@torch.no_grad()
def _capture_e4b_fit_trace_acts(model, layers, fit_records: list[tuple[list[int], list[int]]], recip_band: tuple[int, ...], dev: torch.device) -> dict[int, list[np.ndarray]]:
    t0 = time.time()
    model.eval()
    out: dict[int, list[np.ndarray]] = {li: [] for li in recip_band}
    cap: dict[int, torch.Tensor] = {}
    hooks = [layers[li].register_forward_hook(lambda _m, _i, o, idx=li: cap.__setitem__(idx, (o[0] if isinstance(o, tuple) else o).detach())) for li in recip_band]
    try:
        for pi, (fids, tpos) in enumerate(fit_records):
            cap.clear()
            inp = torch.tensor([fids], dtype=torch.long, device=dev)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                PB._forward_hidden_only(model, inp, torch.ones_like(inp))
            pt = torch.tensor(tpos, dtype=torch.long, device=dev)
            for li in recip_band:
                out[li].append(cap[li][0, pt, :].to(torch.float16).cpu().numpy())
            cap.clear()
            del inp, pt
            if (pi + 1) % 250 == 0 or (pi + 1) == len(fit_records):
                print(f"  [ITEM167_R2_CAP_E4B] {pi+1}/{len(fit_records)} ({time.time()-t0:.1f}s)", flush=True)
    finally:
        for hk in hooks:
            hk.remove()
    return out


def _prewarm_frozen_alignment_heads(
    e4b_fit_acts_base: dict[int, list[np.ndarray]],
    target_by_layer: dict[int, list[np.ndarray]],
    recip_band: tuple[int, ...],
    d_model: int,
    dev: torch.device,
    seed: int,
) -> dict[int, torch.nn.Module]:
    cpu_rng = torch.get_rng_state()
    cuda_rng = torch.cuda.get_rng_state(dev) if torch.cuda.is_available() else None
    try:
        torch.manual_seed(seed)
        d_out = int(target_by_layer[recip_band[0]][0].shape[1])
        jpl_mlps = {li: SBC.TransitionMLP(d_in=d_model, d_hid=512, d_out=d_out).to(dev) for li in recip_band}
        pw_opt = torch.optim.AdamW([p for m in jpl_mlps.values() for p in m.parameters()], lr=2.5e-3, weight_decay=0.01)
        for li in recip_band:
            Xh = torch.from_numpy(np.concatenate(e4b_fit_acts_base[li], axis=0)).to(device=dev, dtype=torch.float32)
            Yz = torch.from_numpy(np.concatenate(target_by_layer[li], axis=0)).to(device=dev, dtype=torch.float32)
            for _ in range(250):
                ii = torch.randint(0, len(Xh), (min(512, len(Xh)),), device=dev)
                pr = jpl_mlps[li](Xh[ii])
                l_pw = (1.0 - F.cosine_similarity(pr, Yz[ii], dim=-1).mean()) + F.mse_loss(F.normalize(pr, dim=-1), F.normalize(Yz[ii], dim=-1))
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
    model, layers, d_model: int, fit_records: list[tuple[list[int], list[int]]],
    e4b_fit_acts_base: dict[int, list[np.ndarray]], target_by_layer: dict[int, list[np.ndarray]] | None,
    recip_band: tuple[int, ...], replay_seqs: np.ndarray, prompt_lens: np.ndarray, pad_id: int, dev: torch.device,
    *, arm_name: str, ce_w: float, align_w: float, seed: int, n_steps: int = N_STEPS,
) -> tuple[dict[str, Any], dict[str, Any]]:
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

    use_ce, use_align = (float(ce_w) > 0.0), (float(align_w) > 0.0)
    jpl_mlps = _prewarm_frozen_alignment_heads(e4b_fit_acts_base, target_by_layer, recip_band, d_model, dev, seed=seed) if use_align else None

    rng = np.random.default_rng(seed)
    schedule: list[int] = []
    while len(schedule) < n_steps * ACCUM:
        schedule.extend(rng.permutation(len(fit_records)).tolist())
    schedule = schedule[: n_steps * ACCUM]

    r_rng = np.random.default_rng(seed + 77700)
    r_perm = r_rng.permutation(len(replay_seqs))
    r_cur = 0
    opt = torch.optim.AdamW(lora_params, lr=LR, weight_decay=0.01, betas=(0.9, 0.95))
    ce0 = ce_end = al0 = al_end = kl0 = kl_end = 0.0

    try:
        model.train()
        for step in range(n_steps):
            frac = step / max(1, n_steps - 1)
            lr_mul = min(1.0, (step + 1) / float(WARMUP_STEPS)) * (0.15 + 0.85 * 0.5 * (1.0 + math.cos(math.pi * frac)))
            opt.param_groups[0]["lr"] = LR * lr_mul
            opt.zero_grad(set_to_none=True)

            _set_lora(True)
            step_ce = step_al = 0.0
            for bi in range(ACCUM):
                inst_idx = schedule[step * ACCUM + bi]
                fids, tpos = fit_records[inst_idx]
                inp = torch.tensor([fids], dtype=torch.long, device=dev)
                att = torch.ones_like(inp)
                pt_t = torch.tensor(tpos, dtype=torch.long, device=dev)
                cap: dict[int, torch.Tensor] = {}
                hks = [layers[li].register_forward_hook(lambda _m, _i, out, idx=li: cap.__setitem__(idx, out[0] if isinstance(out, tuple) else out)) for li in recip_band] if use_align else []
                try:
                    if use_ce:
                        with torch.autocast("cuda", dtype=torch.bfloat16):
                            lg_all = model(input_ids=inp, attention_mask=att, use_cache=False).logits[0]
                        ce_v = F.cross_entropy(lg_all[pt_t - 1, :].float(), inp[0, pt_t])
                        del lg_all
                    else:
                        with torch.autocast("cuda", dtype=torch.bfloat16):
                            PB._forward_hidden_only(model, inp, att)
                        ce_v = inp.new_tensor(0.0, dtype=torch.float32)

                    if use_align:
                        assert target_by_layer is not None and jpl_mlps is not None
                        loss_al = inp.new_tensor(0.0, dtype=torch.float32)
                        for li in recip_band:
                            hs = cap[li][0, pt_t, :].float()
                            zs = torch.from_numpy(target_by_layer[li][inst_idx]).to(device=dev, dtype=torch.float32)
                            pr = jpl_mlps[li](hs)
                            loss_al = loss_al + ((1.0 - F.cosine_similarity(pr, zs, dim=-1).mean()) + F.mse_loss(F.normalize(pr, dim=-1), F.normalize(zs, dim=-1))) / float(len(recip_band))
                    else:
                        loss_al = inp.new_tensor(0.0, dtype=torch.float32)

                    ((float(ce_w) * ce_v + float(align_w) * loss_al) / float(ACCUM)).backward()
                    step_ce += float(ce_v.item()) / float(ACCUM)
                    step_al += float(loss_al.item()) / float(ACCUM)
                finally:
                    for hk in hks:
                        hk.remove()
                del inp, att, pt_t, cap, ce_v, loss_al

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
                    b_logp = F.log_softmax(model(input_ids=r_inp, use_cache=False).logits[0, pl - 1 : valid_len - 1, :].float(), dim=-1)
                    b_p = b_logp.exp()
                _set_lora(True)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    a_logp = F.log_softmax(model(input_ids=r_inp, use_cache=False).logits[0, pl - 1 : valid_len - 1, :].float(), dim=-1)
                kl_v = (b_p * (b_logp - a_logp)).sum(dim=-1).mean()
                if step == 0:
                    assert float(kl_v.item()) < 1e-4
                (BETA_KL * kl_v / float(ACCUM)).backward()
                step_kl += float(kl_v.item()) / float(ACCUM)
                del r_inp, b_logp, b_p, a_logp, kl_v

            torch.nn.utils.clip_grad_norm_(lora_params, 1.0)
            opt.step()
            if step == 0:
                ce0, al0, kl0 = step_ce, step_al, step_kl
            ce_end, al_end, kl_end = step_ce, step_al, step_kl
            if (step + 1) % 100 == 0 or (step + 1) == n_steps:
                print(f"  [ITEM167_R2:{arm_name} s={seed}] step {step+1:3d}/{n_steps} | ce={step_ce:.4f} al={step_al:.4f} kl={step_kl:.4f} ({time.time()-t0:.1f}s)", flush=True)

        state = {n: {"lora_A": w.lora_A.detach().cpu(), "lora_B": w.lora_B.detach().cpu(), "scale": float(w.scale)} for n, _, _, w in wrappers}
    finally:
        model.eval()
        S4._detach_e4b_lora(wrappers)
        if jpl_mlps is not None:
            del jpl_mlps
        del opt
        gc.collect()
        torch.cuda.empty_cache()

    fro = math.sqrt(sum(float((v["lora_B"].float() @ v["lora_A"].float()).pow(2).sum().item()) * (v["scale"] ** 2) for v in state.values()))
    return state, {
        "arm": arm_name, "seed": int(seed), "n_steps": int(n_steps), "ce_w": float(ce_w), "align_w": float(align_w),
        "ce_step0": round(ce0, 6), "ce_final": round(ce_end, 6), "align_step0": round(al0, 6), "align_final": round(al_end, 6),
        "kl_step0": round(kl0, 6), "kl_final": round(kl_end, 6), "fro": round(fro, 5), "elapsed_sec": round(time.time() - t0, 1),
    }


def _eval_t1c_full_with_swap_and_shortcuts(model, tok, ds: dict[str, Any], dev: torch.device, force_b1_dir: bool, force_b1_tr: bool, bs_short: int = 64, bs_long: int = 32) -> dict[int, dict[str, Any]]:
    fewshot = ds["fewshot"]
    out: dict[int, dict[str, Any]] = {}
    for L in T1C.TEST_LENGTHS:
        items = ds["test_by_len"][L]
        swaps = ds["swap_by_len"][L]
        bs_use = bs_short if L <= 6 else bs_long
        max_toks = 28 * L + 24

        dir_g = R0._greedy_generate_texts(model, tok, [T1C.build_direct_prompt(it["problem"], fewshot) for it in items], 12, "direct", dev, bs_use, force_b1_dir)
        dir_preds = [T1C.parse_direct_answer(g) for g in dir_g]
        dir_h = np.array([1 if (p is not None and p == int(it["answer"])) else 0 for p, it in zip(dir_preds, items)], dtype=np.uint8)
        dir_sc = T1C.compute_shortcut_metrics(dir_preds, items)

        sw_dir_g = R0._greedy_generate_texts(model, tok, [T1C.build_direct_prompt(sw["problem"], fewshot) for sw in swaps], 12, "direct", dev, bs_use, force_b1_dir)
        sw_dir_p = [T1C.parse_direct_answer(g) for g in sw_dir_g]
        sw_dir_orig_h = np.array([1 if (p is not None and p == int(sw["orig_answer"])) else 0 for p, sw in zip(sw_dir_p, swaps)], dtype=np.uint8)
        sw_dir_new_h = np.array([1 if (p is not None and p == int(sw["swapped_answer"])) else 0 for p, sw in zip(sw_dir_p, swaps)], dtype=np.uint8)

        tr_g = R0._greedy_generate_texts(model, tok, [T1C.build_trace_prompt(it["problem"], fewshot) for it in items], max_toks, "trace", dev, bs_use, force_b1_tr)
        tr_parsed = [T1C.verify_trace_and_extract_spans(g, it) for g, it in zip(tr_g, items)]
        wk_preds = [p["pred_answer"] for p in tr_parsed]
        wk_final_h = np.array([1 if p["final_correct"] else 0 for p in tr_parsed], dtype=np.uint8)
        wk_all_h = np.array([1 if p["all_steps_and_final_correct"] else 0 for p in tr_parsed], dtype=np.uint8)
        wk_sc = T1C.compute_shortcut_metrics(wk_preds, items)

        sw_tr_g = R0._greedy_generate_texts(model, tok, [T1C.build_trace_prompt(sw["problem"], fewshot) for sw in swaps], max_toks, "trace", dev, bs_use, force_b1_tr)
        sw_wk_p = []
        for g in sw_tr_g:
            pa = None
            for ln in T1C.truncate_trace_at_answer(g).split("\n"):
                m = T1C.ANS_LINE_RE.match(ln)
                if m is not None:
                    pa = int(m.group(1))
                    break
            sw_wk_p.append(pa)
        sw_wk_orig_h = np.array([1 if (p is not None and p == int(sw["orig_answer"])) else 0 for p, sw in zip(sw_wk_p, swaps)], dtype=np.uint8)
        sw_wk_new_h = np.array([1 if (p is not None and p == int(sw["swapped_answer"])) else 0 for p, sw in zip(sw_wk_p, swaps)], dtype=np.uint8)

        out[L] = {
            "direct_hit": dir_h, "direct_shortcuts": dir_sc,
            "swap_direct_orig_hit": sw_dir_orig_h, "swap_direct_new_hit": sw_dir_new_h,
            "worked_final_hit": wk_final_h, "worked_all_steps_hit": wk_all_h, "worked_shortcuts": wk_sc,
            "swap_worked_orig_hit": sw_wk_orig_h, "swap_worked_new_hit": sw_wk_new_h,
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
    max_nll_delta = max(float(b_nll_deltas[k]["mean"]) for k in ("wm380", "fl295", "brand_new"))
    any_nll_sig = any(float(b_nll_deltas[k]["mean"]) > NLL_DAMAGE_MAX_NATS and bool(b_nll_deltas[k]["sig_gt_0"]) for k in ("wm380", "fl295", "brand_new"))
    no_nll_damage = (max_nll_delta <= NLL_DAMAGE_MAX_NATS) and (not any_nll_sig)

    per_len, transfers_hit, content_irrel_hit, any_b_gt_a = {}, [], [], False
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
        per_len[f"L{L}"] = {"b_gt_a_ci95_gt_0": b_gt_a, "b_gt_c_ci95_gt_0": b_gt_c, "c_gt_a_ci95_gt_0": c_gt_a, "b_swap_gap": round(sg, 5), "swap_gap_ge_0p15": swap_ok}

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
        "primary_outcome_metric": "worked_final_hit_at_longest_qualifying_length_or_next_down",
        "direct_accuracy_policy": "reported_descriptively_not_read_per_2025pt_point5",
        "checked_qualifying_lengths": qual_lengths_to_check,
        "transfers_qualified_at_lengths": transfers_hit,
        "content_irrelevant_qualified_at_lengths": content_irrel_hit,
        "no_nll_damage": bool(no_nll_damage),
        "max_nll_delta_nats": round(max_nll_delta, 6),
        "per_length_checks": per_len,
    }


def _self_test() -> None:
    lens = np.array([2, 2, 2, 3, 3, 4, 4, 4], dtype=np.int16)
    perm = _build_same_length_derangement(lens, seed=167950)
    assert np.all(perm != np.arange(len(lens))) and np.all(lens[perm] == lens)
    good_nll = {k: {"mean": 0.001, "sig_gt_0": False} for k in ("wm380", "fl295", "brand_new")}
    pos, zero = {"ci95": [0.05, 0.25]}, {"ci95": [-0.05, 0.05]}
    assert classify_r2_locked_reading({12: pos, 8: zero}, {12: pos, 8: zero}, {12: zero, 8: zero}, {12: 0.45, 8: 0.4}, good_nll, [12, 8])["locked_reading"] == "The reasoning shape transfers"
    assert classify_r2_locked_reading({12: pos, 8: zero}, {12: zero, 8: zero}, {12: pos, 8: zero}, {12: 0.45, 8: 0.4}, good_nll, [12, 8])["locked_reading"] == "An extra state loss helps, content does not matter"
    assert classify_r2_locked_reading({12: zero, 8: zero}, {12: zero, 8: zero}, {12: zero, 8: zero}, {12: 0.45, 8: 0.4}, good_nll, [12, 8])["locked_reading"] == "Traces alone do the work"
    print("[ITEM167_R2_T1C_SELF_TEST] PASS (same-length derangement + all locked reading branches verified)")


def main() -> None:
    repo_root = Path(__file__).resolve().parents[5]
    ap = argparse.ArgumentParser(description="Item 167 R2 (T1c): trajectory shape transfer (next G4 session)")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--r0-report-json", type=Path, default=SCRIPT_DIR.parent / "v4_reasoning_unlock" / "exploratory_item167_t1c_r0_teacher_traces_report.json")
    ap.add_argument("--r0-pack-npz", type=Path, default=repo_root.parent / "item167_t1c_out" / "item167_t1c_r0_teacher_pack_local.npz")
    ap.add_argument("--replay-buffer-npz", type=Path, required=False)
    ap.add_argument("--eval-donors-npz", type=Path, required=False)
    ap.add_argument("--brand-new-jsonl", type=Path, required=False)
    ap.add_argument("--teacher-band", type=str, default=",".join(map(str, DEFAULT_DONOR_BAND)))
    ap.add_argument("--student-band", type=str, default=",".join(map(str, DEFAULT_RECIP_BAND)))
    ap.add_argument("--out-dir", type=Path, default=repo_root.parent / "item167_t1c_out" / "r2")
    ap.add_argument("--out-json", type=Path, default=SCRIPT_DIR.parent / "v4_reasoning_unlock" / "exploratory_item167_t1c_r2_trajectory_transfer_report.json")
    ap.add_argument("--n-steps", type=int, default=N_STEPS)
    ap.add_argument("--bs-short", type=int, default=64)
    ap.add_argument("--bs-long", type=int, default=32)
    args = ap.parse_args()

    if args.self_test:
        _self_test()
        return

    assert torch.cuda.is_available() and args.replay_buffer_npz and args.eval_donors_npz and args.brand_new_jsonl
    t0_all = time.time()
    hf_token = os.environ.get("HF_TOKEN") or None
    donor_band = tuple(int(x) for x in args.teacher_band.split(","))
    recip_band = tuple(int(x) for x in args.student_band.split(","))

    r0_rep = json.loads(args.r0_report_json.read_text(encoding="utf-8"))
    r0_rep_sha = _sha256_file(args.r0_report_json)
    gate = r0_rep["task_difficulty_gate"]
    assert gate["task_usable"] is True and gate["r2_authorized_by_gate"] is True, f"R0 difficulty gate FAILED: {gate}"
    longest_qual = int(gate["longest_qualifying_length"])
    next_down = int(gate["next_length_down"])
    qual_check_lens = [longest_qual, next_down] if next_down != longest_qual else [longest_qual]

    ds = T1C.generate_item167_t1c_datasets()
    assert ds["manifest"]["sha256"]["fit"] == r0_rep["dataset_manifest"]["sha256"]["fit"]
    r0_pack_sha = _sha256_file(args.r0_pack_npz)
    pack = dict(np.load(args.r0_pack_npz, allow_pickle=False))
    storage_mode = str(pack["storage_mode"])
    n_fit_kept = int(len(pack["fit_kept_item_idx"]))
    fit_lengths = pack["fit_kept_lengths"].astype(np.int16)

    fit_records, fit_tok_steps_list = [], []
    fid_flat, fid_off = pack["fit_full_ids_flat"], pack["fit_full_ids_offsets"]
    tr_flat, tr_off, tok_steps = pack["fit_trace_tok_in_full_flat"], pack["fit_trace_offsets"], pack["fit_tok_steps"]
    use_per_layer = (storage_mode == "per_layer_L29_L33") and all(f"fit_band_L{dl}" in pack for dl in donor_band)
    t_acts_per_prob: dict[int, list[np.ndarray]] = {dl: [] for dl in donor_band} if use_per_layer else {-1: []}
    for i in range(n_fit_kept):
        f0, f1 = int(fid_off[i]), int(fid_off[i + 1])
        t0_i, t1_i = int(tr_off[i]), int(tr_off[i + 1])
        fit_records.append((fid_flat[f0:f1].tolist(), tr_flat[t0_i:t1_i].tolist()))
        fit_tok_steps_list.append(tok_steps[t0_i:t1_i])
        if use_per_layer:
            for dl in donor_band:
                t_acts_per_prob[dl].append(pack[f"fit_band_L{dl}"][t0_i:t1_i])
        else:
            t_acts_per_prob[-1].append(pack["fit_band_mean_L29_L33"][t0_i:t1_i])

    model, tok, rev_e4b = PB._load_model_bf16(STUDENT_HF_ID, hf_token)
    dev = next(model.parameters()).device
    pad_id = int(tok.pad_token_id) if tok.pad_token_id is not None else int(tok.eos_token_id)
    layers, emb = PB._find_decoder_layers_and_embed(model)
    d_model = int(emb.weight.shape[1])

    fewshot = ds["fewshot"]
    p_dir_ok, _ = R0._verify_batch_vs_b1_parity(model, tok, [T1C.build_direct_prompt(it["problem"], fewshot) for it in ds["test_by_len"][4][:4]], 12, "direct", dev)
    p_tr_ok, _ = R0._verify_batch_vs_b1_parity(model, tok, [T1C.build_trace_prompt(it["problem"], fewshot) for it in ds["test_by_len"][4][:4]], 130, "trace", dev)
    force_b1_dir, force_b1_tr = (not p_dir_ok), (not p_tr_ok)

    e4b_fit_acts_base = _capture_e4b_fit_trace_acts(model, layers, fit_records, recip_band, dev)
    d_idx_map = [donor_band[int(round((len(donor_band) - 1) * (j / float(max(1, len(recip_band) - 1)))))] for j in range(len(recip_band))] if use_per_layer else [-1] * len(recip_band)
    same_len_perm = _build_same_length_derangement(fit_lengths, seed=167950)

    target_real_by_layer, target_deranged_by_layer = {}, {}
    for rl, dl in zip(recip_band, d_idx_map):
        X_fit = np.concatenate(t_acts_per_prob[dl], axis=0)
        Y_fit = np.concatenate(e4b_fit_acts_base[rl], axis=0)
        mp = I156._fit_whitened_procrustes(X_fit, Y_fit, alpha=WHITEN_ALPHA, gamma=WHITEN_GAMMA)
        mapped_real = [I156._apply_map(a, mp).astype(np.float16) for a in t_acts_per_prob[dl]]
        target_real_by_layer[rl] = mapped_real
        target_deranged_by_layer[rl] = [_resample_step_aligned(mapped_real[int(same_len_perm[i])], fit_tok_steps_list[int(same_len_perm[i])], fit_tok_steps_list[i]) for i in range(n_fit_kept)]
        del X_fit, Y_fit
    del t_acts_per_prob, pack
    gc.collect()

    rb = np.load(args.replay_buffer_npz, allow_pickle=False)
    replay_seqs, prompt_lens = rb["seqs"], rb["prompt_lens"]
    replay_sha = _sha256_file(args.replay_buffer_npz)

    tok_ref = AutoTokenizer.from_pretrained(SBC.REF_TOKENIZER_ID, token=hf_token)
    dt = np.load(args.eval_donors_npz, allow_pickle=True)
    wm_seqs = [SBC._encode_native(tok, tok_ref.decode(dt["wm_ev_ids_flat"][int(dt["wm_ev_ids_off"][i]) : int(dt["wm_ev_ids_off"][i + 1])].astype(np.int64)[:512].tolist()))[:512] for i in range(len(dt["wm_ev_ids_off"]) - 1)]
    fl_seqs = [SBC._encode_native(tok, tok_ref.decode(dt["lg_ev_ids_flat"][int(dt["lg_ev_ids_off"][i]) : int(dt["lg_ev_ids_off"][i + 1])].astype(np.int64)[:512].tolist()))[:512] for i in range(len(dt["lg_ev_ids_off"]) - 1)]
    bn_seqs = [SBC._encode_native(tok, json.loads(l)["text"])[:512] for l in args.brand_new_jsonl.read_text(encoding="utf-8").splitlines() if l.strip()]
    eff_bs_nll, _ = SBC._check_pad_guard(model, wm_seqs[:20], pad_id, dev, 4)

    guard_seqs = bn_seqs[:4]
    base_guard_lp = []
    model.eval()
    with torch.no_grad():
        for sq in guard_seqs:
            inp = torch.tensor([sq], dtype=torch.long, device=dev)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                base_guard_lp.append(F.log_softmax(model(input_ids=inp, use_cache=False).logits[0, -1].float(), dim=-1).detach())

    def _eval_nll_all() -> dict[str, float]:
        return {
            "wm380": float(SBC._eval_nll_bf16(model, wm_seqs, None, pad_id, dev, eff_bs_nll)["nll_cv2"]),
            "fl295": float(SBC._eval_nll_bf16(model, fl_seqs, None, pad_id, dev, eff_bs_nll)["nll_cv2"]),
            "brand_new": float(SBC._eval_nll_bf16(model, bn_seqs, None, pad_id, dev, eff_bs_nll)["nll_cv2"]),
        }

    base_t1 = _eval_t1c_full_with_swap_and_shortcuts(model, tok, ds, dev, force_b1_dir, force_b1_tr, args.bs_short, args.bs_long)
    base_nll = _eval_nll_all()

    def _eval_adapter_state(state: dict[str, Any], tag: str) -> dict[str, Any]:
        wrappers, _ = S4._attach_e4b_lora(layers, rank=16)
        try:
            for n, _, _, w in wrappers:
                w.lora_A.data.copy_(state[n]["lora_A"].to(dev))
                w.lora_B.data.copy_(state[n]["lora_B"].to(dev))
                w.scale = float(state[n]["scale"])
            for _, _, _, w in wrappers:
                w.active_scale = 0.0
            model.eval()
            max_kl = 0.0
            with torch.no_grad():
                for sq, blp in zip(guard_seqs, base_guard_lp):
                    inp = torch.tensor([sq], dtype=torch.long, device=dev)
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        alp = F.log_softmax(model(input_ids=inp, use_cache=False).logits[0, -1].float(), dim=-1)
                    max_kl = max(max_kl, abs(float((blp.exp() * (blp - alp)).sum().item())))
            assert max_kl < 1e-4, f"Toggle guard failed on {tag}"
            for _, _, _, w in wrappers:
                w.active_scale = w.scale
            return {"t1c": _eval_t1c_full_with_swap_and_shortcuts(model, tok, ds, dev, force_b1_dir, force_b1_tr, args.bs_short, args.bs_long), "nll": _eval_nll_all(), "toggle_guard_max_kl": round(max_kl, 8)}
        finally:
            model.eval()
            S4._detach_e4b_lora(wrappers)
            gc.collect()
            torch.cuda.empty_cache()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    arm_evals, arm_diags = {}, {}
    for arm_name, ce_w, al_w, use_der in ARMS:
        evs_a, dgs_a = [], []
        tgt_d = (target_deranged_by_layer if use_der else target_real_by_layer) if al_w > 0.0 else None
        for sd in SEEDS:
            ckpt_p = args.out_dir / f"item167_t1c_r2_{arm_name}_s{sd}.pt"
            if ckpt_p.exists():
                ck = torch.load(ckpt_p, map_location="cpu", weights_only=False)
                state, diag = ck["adapter_state"], ck["diag"]
            else:
                state, diag = _train_r2_one_seed(
                    model, layers, d_model, fit_records, e4b_fit_acts_base, tgt_d, recip_band,
                    replay_seqs, prompt_lens, pad_id, dev, arm_name=arm_name, ce_w=ce_w, align_w=al_w, seed=sd, n_steps=args.n_steps,
                )
                torch.save({"adapter_state": state, "diag": diag}, ckpt_p)
            ev = _eval_adapter_state(state, f"{arm_name}_s{sd}")
            evs_a.append(ev)
            dgs_a.append(diag)
        arm_evals[arm_name], arm_diags[arm_name] = evs_a, dgs_a

    def _summarize_arm(arm_name: str, evs: list[dict[str, Any]], dgs: list[dict[str, Any]]) -> dict[str, Any]:
        by_len = {}
        for L in T1C.TEST_LENGTHS:
            dir_m = np.mean([e["t1c"][L]["direct_hit"].astype(np.float64) for e in evs], axis=0)
            sw_dir_orig = np.mean([e["t1c"][L]["swap_direct_orig_hit"].astype(np.float64) for e in evs], axis=0)
            sw_dir_new = np.mean([e["t1c"][L]["swap_direct_new_hit"].astype(np.float64) for e in evs], axis=0)
            wk_m = np.mean([e["t1c"][L]["worked_final_hit"].astype(np.float64) for e in evs], axis=0)
            wk_all = np.mean([e["t1c"][L]["worked_all_steps_hit"].astype(np.float64) for e in evs], axis=0)
            sw_wk_orig = np.mean([e["t1c"][L]["swap_worked_orig_hit"].astype(np.float64) for e in evs], axis=0)
            sw_wk_new = np.mean([e["t1c"][L]["swap_worked_new_hit"].astype(np.float64) for e in evs], axis=0)
            by_len[f"L{L}"] = {
                "direct_3seed_mean": round(float(dir_m.mean()), 5),
                "direct_per_seed": [round(float(e["t1c"][L]["direct_hit"].mean()), 5) for e in evs],
                "direct_swap_gap": S0._paired_boot_diff_ci(dir_m, sw_dir_orig, _det_seed(f"167r2|{arm_name}|L{L}|dsw")),
                "direct_swap_new_acc": round(float(sw_dir_new.mean()), 5),
                "direct_shortcuts_per_seed": [e["t1c"][L]["direct_shortcuts"] for e in evs],
                "worked_final_3seed_mean": round(float(wk_m.mean()), 5),
                "worked_final_per_seed": [round(float(e["t1c"][L]["worked_final_hit"].mean()), 5) for e in evs],
                "worked_all_steps_3seed_mean": round(float(wk_all.mean()), 5),
                "worked_all_steps_per_seed": [round(float(e["t1c"][L]["worked_all_steps_hit"].mean()), 5) for e in evs],
                "worked_swap_gap": S0._paired_boot_diff_ci(wk_m, sw_wk_orig, _det_seed(f"167r2|{arm_name}|L{L}|wsw")),
                "worked_swap_new_acc": round(float(sw_wk_new.mean()), 5),
                "worked_shortcuts_per_seed": [e["t1c"][L]["worked_shortcuts"] for e in evs],
            }
        return {
            "arm": arm_name,
            "by_length": by_len,
            "nll_delta_vs_untouched": {k: _paired_t_ci95_3seeds([e["nll"][k] - base_nll[k] for e in evs]) for k in ("wm380", "fl295", "brand_new")},
            "train_diagnostics_per_seed": dgs,
            "toggle_guard_max_kl": max(e["toggle_guard_max_kl"] for e in evs),
        }

    arms_summary = {an: _summarize_arm(an, arm_evals[an], arm_diags[an]) for an, _, _, _ in ARMS}

    def _paired(ah: str, al: str, key: str) -> dict[int, dict[str, Any]]:
        return {
            L: S0._paired_boot_diff_ci(
                np.mean([e["t1c"][L][key].astype(np.float64) for e in arm_evals[ah]], axis=0),
                np.mean([e["t1c"][L][key].astype(np.float64) for e in arm_evals[al]], axis=0),
                _det_seed(f"167r2|{ah}_vs_{al}|{key}|L{L}"),
            )
            for L in T1C.TEST_LENGTHS
        }

    wk_ba, wk_bc, wk_ca = _paired("b_trace_ce_plus_align", "a_trace_ce_only", "worked_final_hit"), _paired("b_trace_ce_plus_align", "c_trace_ce_plus_align_deranged", "worked_final_hit"), _paired("c_trace_ce_plus_align_deranged", "a_trace_ce_only", "worked_final_hit")
    wka_ba, wka_bc, wka_ca = _paired("b_trace_ce_plus_align", "a_trace_ce_only", "worked_all_steps_hit"), _paired("b_trace_ce_plus_align", "c_trace_ce_plus_align_deranged", "worked_all_steps_hit"), _paired("c_trace_ce_plus_align_deranged", "a_trace_ce_only", "worked_all_steps_hit")
    dir_ba, dir_bc, dir_ca = _paired("b_trace_ce_plus_align", "a_trace_ce_only", "direct_hit"), _paired("b_trace_ce_plus_align", "c_trace_ce_plus_align_deranged", "direct_hit"), _paired("c_trace_ce_plus_align_deranged", "a_trace_ce_only", "direct_hit")
    b_wk_sg = {L: float(arms_summary["b_trace_ce_plus_align"]["by_length"][f"L{L}"]["worked_swap_gap"]["diff"]) for L in T1C.TEST_LENGTHS}

    reading_wk = classify_r2_locked_reading(wk_ba, wk_bc, wk_ca, b_wk_sg, arms_summary["b_trace_ce_plus_align"]["nll_delta_vs_untouched"], qual_check_lens)

    report = {
        "status": "EXPLORATORY_UNREGISTERED",
        "item": "item167_t1c_r2_trajectory_shape_transfer",
        "source_directive": "REFEREE NOTE 16:00 PT + 16:10 PT + 16:15 PT + 20:25 PT Points 4 & 5 (T1c; BENJAMIN APPROVED R2 at next G4 session, arms a/b/c/d ONLY; worked final primary at L=16/12 with all-steps beside it; direct reported not read; shortcut flag >= 3x AND >= 5 count)",
        "script_sha256": _sha256_file(Path(__file__).resolve()),
        "r0_report_sha256": r0_rep_sha,
        "r0_pack_sha256": r0_pack_sha,
        "replay_buffer_sha256": replay_sha,
        "student_model": {"hf_id": STUDENT_HF_ID, "rev_sha": rev_e4b, "lora_placement": "S4_L2_to_L41_rank16", "precision": "bfloat16"},
        "hyperparameters": {"seeds": list(SEEDS), "n_steps_equal_all_arms": int(args.n_steps), "warmup": WARMUP_STEPS, "accum": ACCUM, "lr": LR, "kl_beta": BETA_KL, "align_weight": ALIGN_WEIGHT, "whiten_alpha": WHITEN_ALPHA, "whiten_gamma": WHITEN_GAMMA, "donor_band": list(donor_band), "recip_band": list(recip_band), "storage_mode": storage_mode, "n_fit_kept_traces": n_fit_kept, "shortcut_min_count_rule": int(T1C.SHORTCUT_MIN_COUNT)},
        "untouched_e4b_base": {
            "by_length": {f"L{L}": {"direct_acc": round(float(base_t1[L]["direct_hit"].mean()), 5), "direct_shortcuts": base_t1[L]["direct_shortcuts"], "worked_final_acc": round(float(base_t1[L]["worked_final_hit"].mean()), 5), "worked_all_steps_acc": round(float(base_t1[L]["worked_all_steps_hit"].mean()), 5), "worked_shortcuts": base_t1[L]["worked_shortcuts"]} for L in T1C.TEST_LENGTHS},
            "nll": {k: round(v, 5) for k, v in base_nll.items()},
        },
        "arms_abc_for_locked_reading": {k: arms_summary[k] for k in ("a_trace_ce_only", "b_trace_ce_plus_align", "c_trace_ce_plus_align_deranged")},
        "paired_contrasts_worked_final_primary": {"b_minus_a": {f"L{L}": wk_ba[L] for L in T1C.TEST_LENGTHS}, "b_minus_c": {f"L{L}": wk_bc[L] for L in T1C.TEST_LENGTHS}, "c_minus_a": {f"L{L}": wk_ca[L] for L in T1C.TEST_LENGTHS}},
        "paired_contrasts_worked_all_steps_beside_primary": {"b_minus_a": {f"L{L}": wka_ba[L] for L in T1C.TEST_LENGTHS}, "b_minus_c": {f"L{L}": wka_bc[L] for L in T1C.TEST_LENGTHS}, "c_minus_a": {f"L{L}": wka_ca[L] for L in T1C.TEST_LENGTHS}},
        "locked_reading_worked_trace_primary": reading_wk,
        "direct_answer_reported_not_read": {
            "note": "Reported descriptively and NOT read per Referee Note 2026-12-02 20:25 PT Point 5 (R0 showed direct accuracy is near 0 for both 31B [0.01-0.03] and E4B [0.01-0.04] at L >= 6).",
            "paired_contrasts_descriptive_only": {"b_minus_a": {f"L{L}": dir_ba[L] for L in T1C.TEST_LENGTHS}, "b_minus_c": {f"L{L}": dir_bc[L] for L in T1C.TEST_LENGTHS}, "c_minus_a": {f"L{L}": dir_ca[L] for L in T1C.TEST_LENGTHS}},
        },
        "arm_d_alignment_only_unlabelled": {"label": None, "note": "Reported on its own without a label per Referee Note 16:00 PT.", **arms_summary["d_align_only"]},
        "elapsed_s": round(time.time() - t0_all, 1),
    }

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"[ITEM167_R2] DONE_OK json={args.out_json.name} sha={_sha256_file(args.out_json)[:12]} worked={reading_wk['locked_reading']!r}", flush=True)


if __name__ == "__main__":
    main()
