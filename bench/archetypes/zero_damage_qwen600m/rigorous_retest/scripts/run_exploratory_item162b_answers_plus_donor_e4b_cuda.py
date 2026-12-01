#!/usr/bin/env python3
"""
Exploratory Item 162b (Referee Notes 2026-12-01 12:50 PT Section B & 13:25 PT Fix — Author-Approved New Arm Pair on E4B Base):
  Tests the sixth cell of the 2x3 Author's Guess Grid ("answer-token shapes / answer training"):
    - `answers_plus_donor`: identical to `I162._train_copy_one_seed` for arm b on `google/gemma-4-E4B` base
      (`S4._attach_e4b_lora` on L2..L41 covering L2..L19, `lr=1.5e-4`, `betas=(0.9, 0.95)`, warmup 32 + cosine
      with 0.15 floor over 402 steps = 3 passes x 536 prompt instances at B=1 accum x 4, 4 unpadded replay KL
      passages one at a time at beta=1.0, RNG streams `seed` and `seed+77700`, `model.train()`, no grad_ckpt),
      PLUS the identical `I157._train_3b_one_seed` candidate-token alignment loss at `RECIP_BAND` (`L14..L19`)
      on the SAME fit prompts (donor = base `google/gemma-4-31B` `L29..L33` zero-shot prompt, whitened Procrustes
      alpha=0.5 gamma=0.02, pre-warmed frozen `SBC.TransitionMLP` heads per layer, weight = `I157.JPL_WEIGHT` = 0.40).
      Forward pass sharing: YES — alignment hooks capture `layers[14..19]` during the EXACT SAME single forward pass
      as the answer soft-label CE loss on each of the 4 fit prompts per step (`((ce_v + 0.40 * loss_al) / 4.0).backward()`).
    - `answers_plus_donor_shuffled`: identical, donor states shuffled across fit items by the exact Item 157 part 3b
      derangement rule (`I157._det_seed("157|shuf|gemma4_31b_base|gemma4_e4b_base")`).
    - Point 3 Parity Gate (Referee 13:25 PT, runs BEFORE the two arms unless struck via `--skip-parity-gate`):
      trains seed 101 with `donor_align_w = 0.0` and compares against saved `162_e4b_teacher_fewshot_s101.pt` on
      `ce_step0`, `kl_step0`, `ce_final`, `kl_final`, `fro`, share of 596 test items with identical order-averaged hit,
      and share with identical actual answers in both orders. If either item-agreement share is < 95%, also trains
      `answers_only_same_code` on seeds 101..103 and uses it as the comparison arm in the locked reading.

STATUS: EXPLORATORY_UNREGISTERED (AUTHOR-APPROVED TRAINING for these two arms via 2026-12-01 12:50 PT Section B;
dated correction 2026-12-01 13:25 PT supersedes 19d808b8 BEFORE Step 4 starts; base models ONLY; zero ARN text stored
in JSON/git; saves per-item answers in BOTH answer orders to outside-git NPZ).

Locked Reading (2026-12-01 12:50 PT Section B + 13:25 PT Point 6 four-way classification):
  Five contrasts against comparison arm (`item162_arm_b_ref`, or `answers_only_same_code` if parity gate < 95%):
    `far_vs_far`, `far_vs_near`, `storyanalogy`, `item108d_all`, `item108d_adv`.
  - "donor states help at the answer": `answers_plus_donor` beats BOTH comparison arm AND its shuffled twin on
    (`far_vs_far` OR `far_vs_near`) AND (`storyanalogy` OR `item108d_all` OR `item108d_adv`), 95% CIs > 0, no NLL damage.
  - "an extra state loss helps, content does not matter": BOTH `answers_plus_donor` and its shuffled twin beat the
    comparison arm on far + transfer with no separation between `answers_plus_donor` and its twin, no NLL damage.
  - "no added effect shown": `answers_plus_donor` clears NONE of the five contrasts against the comparison arm
    (reported alongside exact 95% CI widths on all five contrasts).
  - "mixed, not classified": any other unmatched pattern, explicitly listing the contrasts that cleared.
"""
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

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import extract_partb_108_109_110_111_113b_cuda as PB
import run_exploratory_item142_s4_e4b_base_cuda as S4
import run_exploratory_item142_stage0_arn_all4_cuda as S0
import run_exploratory_item142_stageBC_cuda as SBC
import run_exploratory_item156_working_out_relay_cuda as I156
import run_exploratory_item157_make_it_stick_cuda as I157
import run_exploratory_item159_fewshot_base_models_cuda as I159
import run_exploratory_item161_whitened25_e4b_base_cuda as I161
import run_exploratory_item162_copy_base_teacher_answers_cuda as I162

DONOR_HF_ID = "google/gemma-4-31B"
RECIP_HF_ID = "google/gemma-4-E4B"
DONOR_BAND = [29, 30, 31, 32, 33]
RECIP_BAND = [14, 15, 16, 17, 18, 19]
SEEDS = (101, 102, 103)
N_EPOCHS = I162.N_EPOCHS          # 3 passes over 536 prompt instances = 1,608 / 4 = 402 steps
BETA_KL = I162.BETA_KL            # 1.0
DONOR_ALIGN_W = I157.JPL_WEIGHT   # 0.40 (exact Item 157 part 3b weight)
LR = I162.LR                      # 1.5e-4
WARMUP_STEPS = I162.WARMUP_STEPS  # 32
PARTITIONS = I162.PARTITIONS
FIVE_CONTRASTS = ("far_vs_far", "far_vs_near", "storyanalogy", "item108d_all", "item108d_adv")
PARITY_MIN_AGREEMENT = 0.95


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _det_seed(tag: str) -> int:
    return int(hashlib.sha256(tag.encode()).hexdigest()[:8], 16) % (2**31 - 1)


def _mk_arn_prompts(rows: list[dict], idxs: np.ndarray, tok, exact_all_opt_tokens: bool = True, nl_prefix: bool = False) -> list[tuple[list[int], list[int]]]:
    """Identical to Item 157 part 3b's local `_mk_arn_prompts` (uses `I156._make_prompt_with_spans` +
    `I156._prepare_prompt_and_option_positions`)."""
    out = []
    for i in idxs:
        r = rows[int(i)]
        for ca, cb in ((r["analogy"], r["distractor"]), (r["distractor"], r["analogy"])):
            ptxt, cs, ce = I156._make_prompt_with_spans(r["query"], ca, cb)
            out.append(I156._prepare_prompt_and_option_positions(tok, ptxt, cs, ce, exact_all_opt_tokens=exact_all_opt_tokens, nl_prefix=nl_prefix))
    return out


def _prewarm_frozen_alignment_heads_157(
    model,
    layers,
    d_model: int,
    fit_prompts_with_pos: list[tuple[list[int], list[int]]],
    target_by_layer: dict[int, list[np.ndarray]],
    band_layers: list[int],
    dev,
    seed: int,
) -> dict[int, torch.nn.Module]:
    """Identical to `I157._train_3b_one_seed` lines 375-415: pre-warm `SBC.TransitionMLP(d_in=d_model, d_hid=512,
    d_out=d_out)` heads at `band_layers` on fit candidate tokens with adapters OFF (`250` AdamW steps, `lr=2.5e-3`,
    `wd=0.01`, batch `min(512, len(Xh))`, `(1 - cos) + mse`), then freeze (`eval()`, `requires_grad_(False)`).
    Saves and restores global torch CPU/CUDA RNG state so LoRA & step-loop RNG streams remain identical to I162."""
    cpu_rng = torch.get_rng_state()
    cuda_rng = torch.cuda.get_rng_state(dev) if torch.cuda.is_available() else None
    try:
        torch.manual_seed(seed)
        d_out = int(target_by_layer[band_layers[0]][0].shape[1])
        jpl_mlps = {li: SBC.TransitionMLP(d_in=d_model, d_hid=512, d_out=d_out).to(dev) for li in band_layers}
        pw_h = {li: [] for li in band_layers}
        pw_z = {li: [] for li in band_layers}
        cap = {}
        hks = [
            layers[li].register_forward_hook(
                lambda _m, _i, out, idx=li: cap.__setitem__(idx, (out[0] if isinstance(out, tuple) else out).detach())
            )
            for li in band_layers
        ]
        model.eval()
        try:
            with torch.no_grad():
                for pi, (ids, pos) in enumerate(fit_prompts_with_pos):
                    cap.clear()
                    inp = torch.tensor([ids], dtype=torch.long, device=dev)
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        PB._forward_hidden_only(model, inp, torch.ones_like(inp))
                    pt = torch.tensor(pos, dtype=torch.long, device=dev)
                    for li in band_layers:
                        pw_h[li].append(cap[li][0, pt, :].float().cpu())
                        pw_z[li].append(torch.from_numpy(target_by_layer[li][pi]).float())
                    del inp
        finally:
            for hk in hks:
                hk.remove()
        cap.clear()

        pw_opt = torch.optim.AdamW([p for m in jpl_mlps.values() for p in m.parameters()], lr=2.5e-3, weight_decay=0.01)
        for li in band_layers:
            Xh = torch.cat(pw_h[li], dim=0).to(dev)
            Yz = torch.cat(pw_z[li], dim=0).to(dev)
            for _ in range(250):
                ii = torch.randint(0, len(Xh), (min(512, len(Xh)),), device=dev)
                pr = jpl_mlps[li](Xh[ii])
                l_pw = (1.0 - F.cosine_similarity(pr, Yz[ii], dim=-1).mean()) + F.mse_loss(
                    F.normalize(pr, dim=-1), F.normalize(Yz[ii], dim=-1)
                )
                pw_opt.zero_grad()
                l_pw.backward()
                pw_opt.step()
            jpl_mlps[li].eval()
            for prm in jpl_mlps[li].parameters():
                prm.requires_grad_(False)
            del Xh, Yz
        del pw_h, pw_z, pw_opt
        torch.cuda.empty_cache()
        return jpl_mlps
    finally:
        torch.set_rng_state(cpu_rng)
        if cuda_rng is not None:
            torch.cuda.set_rng_state(cuda_rng, dev)


def _train_answers_plus_donor_one_seed(
    model,
    layers,
    d_model: int,
    fit_pairs: list[tuple[list[int], list[int]]],
    fit_prompts_with_pos: list[tuple[list[int], list[int]]],
    p_true_vec: np.ndarray,
    target_by_layer: dict[int, list[np.ndarray]] | None,
    tok_A: int,
    tok_B: int,
    replay_seqs: np.ndarray,
    prompt_lens: np.ndarray,
    pad_id: int,
    dev,
    seed: int,
    donor_align_w: float = DONOR_ALIGN_W,
):
    """Exact `I162._train_copy_one_seed` (`student_kind="e4b"`, `bf16`, `S4._attach_e4b_lora` L2..L41,
    `AdamW(lr=1.5e-4, wd=0.01, betas=(0.9, 0.95))`, warmup 32 + cosine with 0.15 floor over 402 steps,
    4 unpadded replay KL passages one at a time at `beta=1.0`, RNG streams `seed` and `seed+77700`, `model.train()`,
    no grad_ckpt) PLUS (when `donor_align_w > 0`) `I157._train_3b_one_seed`'s pre-warmed frozen `SBC.TransitionMLP`
    candidate-token alignment loss at `RECIP_BAND` (`L14..L19`), sharing the EXACT SAME forward pass as the answer term."""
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

    use_align = (float(donor_align_w) > 0.0)
    jpl_mlps = None
    if use_align:
        assert target_by_layer is not None, "target_by_layer required when donor_align_w > 0"
        _set_lora(False)
        jpl_mlps = _prewarm_frozen_alignment_heads_157(
            model, layers, d_model, fit_prompts_with_pos, target_by_layer, RECIP_BAND, dev, seed=seed
        )

    # Exact Item 162 instances & RNG streams (lines 586-602 of I162)
    instances = []
    for (ids_ab, ids_ba), pt in zip(fit_pairs, p_true_vec.tolist()):
        instances.append((ids_ab, float(pt), float(1.0 - pt)))
        instances.append((ids_ba, float(1.0 - pt), float(pt)))
    assert len(instances) == 536

    rng = np.random.default_rng(seed)
    r_rng = np.random.default_rng(seed + 77700)
    r_perm = r_rng.permutation(len(replay_seqs))
    r_cur = 0
    schedule = []
    for _ep in range(N_EPOCHS):
        ep_perm = rng.permutation(len(instances)).tolist()
        schedule.extend(ep_perm)
    n_steps = len(schedule) // 4  # 3 * 536 / 4 = 402 steps

    opt = torch.optim.AdamW(lora_params, lr=LR, weight_decay=0.01, betas=(0.9, 0.95))
    ce0 = ce_end = kl0 = kl_end = None
    al0 = al_end = 0.0

    try:
        model.train()
        for step in range(n_steps):
            frac = step / max(1, n_steps - 1)
            lr_mul = min(1.0, (step + 1) / float(WARMUP_STEPS)) * (0.15 + 0.85 * 0.5 * (1.0 + math.cos(math.pi * frac)))
            opt.param_groups[0]["lr"] = LR * lr_mul
            opt.zero_grad(set_to_none=True)

            # 1) Answer 2-token soft-label CE (+ alignment on SAME forward pass when donor_align_w > 0), B=1 accum x 4
            _set_lora(True)
            step_ce = 0.0
            step_al = 0.0
            for bi in range(4):
                inst_idx = schedule[step * 4 + bi]
                ids, pA, pB = instances[inst_idx]
                inp = torch.tensor([ids], dtype=torch.long, device=dev)
                if use_align:
                    pos = fit_prompts_with_pos[inst_idx][1]
                    pt_t = torch.tensor(pos, dtype=torch.long, device=dev)
                    cap = {}
                    hks = [
                        layers[li].register_forward_hook(
                            lambda _m, _i, out, idx=li: cap.__setitem__(idx, out[0] if isinstance(out, tuple) else out)
                        )
                        for li in RECIP_BAND
                    ]
                    try:
                        with torch.autocast("cuda", dtype=torch.bfloat16):
                            lg_last = model(input_ids=inp, use_cache=False).logits[0, -1, :].float()
                        two_lg = torch.stack([lg_last[tok_A], lg_last[tok_B]], dim=0)
                        lp2 = F.log_softmax(two_lg, dim=0)
                        ce_v = -(pA * lp2[0] + pB * lp2[1])
                        loss_al = inp.new_tensor(0.0, dtype=torch.float32)
                        for li in RECIP_BAND:
                            hs = cap[li][0, pt_t, :].float()
                            zs = torch.from_numpy(target_by_layer[li][inst_idx]).to(device=dev, dtype=torch.float32)
                            pr = jpl_mlps[li](hs)
                            loss_al = loss_al + (
                                (1.0 - F.cosine_similarity(pr, zs, dim=-1).mean())
                                + F.mse_loss(F.normalize(pr, dim=-1), F.normalize(zs, dim=-1))
                            ) / float(len(RECIP_BAND))
                        ((ce_v + float(donor_align_w) * loss_al) / 4.0).backward()
                        step_ce += float(ce_v.item()) / 4.0
                        step_al += float(loss_al.item()) / 4.0
                    finally:
                        for hk in hks:
                            hk.remove()
                    del inp, pt_t, cap, lg_last, two_lg, lp2, ce_v, loss_al
                else:
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        lg_last = model(input_ids=inp, use_cache=False).logits[0, -1, :].float()
                    two_lg = torch.stack([lg_last[tok_A], lg_last[tok_B]], dim=0)
                    lp2 = F.log_softmax(two_lg, dim=0)
                    ce_v = -(pA * lp2[0] + pB * lp2[1])
                    (ce_v / 4.0).backward()
                    step_ce += float(ce_v.item()) / 4.0
                    del inp, lg_last, two_lg, lp2, ce_v

            # 2) Replay-buffer KL anchor (beta = 1.0) over 4 untouched continuations (B=1 accum, exact I162 lines 631-665)
            if r_cur + 4 > len(r_perm):
                r_perm, r_cur = r_rng.permutation(len(replay_seqs)), 0
            r_idxs = r_perm[r_cur : r_cur + 4]
            r_cur += 4
            step_kl = 0.0
            for ri in r_idxs.tolist():
                row_np = replay_seqs[ri].astype(np.int64)
                pl = int(prompt_lens[ri])
                valid_len = int(np.sum(row_np != pad_id))
                if valid_len <= pl + 1:
                    continue
                r_inp = torch.tensor([row_np[:valid_len].tolist()], dtype=torch.long, device=dev)
                _set_lora(False)
                with torch.no_grad():
                    with torch.autocast("cuda", dtype=torch.bfloat16):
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
                (BETA_KL * kl_v / 4.0).backward()
                step_kl += float(kl_v.item()) / 4.0
                del r_inp, b_logp, b_p, a_lg, a_logp, kl_v

            torch.nn.utils.clip_grad_norm_(lora_params, 1.0)
            opt.step()
            if step == 0:
                ce0, kl0, al0 = step_ce, step_kl, step_al
            ce_end, kl_end, al_end = step_ce, step_kl, step_al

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

    fro = math.sqrt(sum(float((v["lora_B"].float() @ v["lora_A"].float()).pow(2).sum().item()) * (v["scale"] ** 2) for v in state.values()))
    return state, {
        "seed": int(seed),
        "donor_align_w": float(donor_align_w),
        "ce_step0": round(float(ce0), 6),
        "ce_final": round(float(ce_end), 6),
        "align_step0": round(float(al0), 6),
        "align_final": round(float(al_end), 6),
        "kl_step0": round(float(kl0), 6),
        "kl_final": round(float(kl_end), 6),
        "fro": round(fro, 5),
        "elapsed_sec": round(time.time() - t0, 1),
    }


def classify_section_B_reading(real_vs_comp: dict, real_vs_shuf: dict, shuf_vs_comp: dict, nll_dmg: bool) -> dict:
    """Referee 2026-12-01 12:50 PT Section B + 13:25 PT Point 6 four-way classification."""
    cleared_vs_comp = [k for k in FIVE_CONTRASTS if bool(real_vs_comp[k]["sig_gt_0"])]
    cleared_vs_shuf = [k for k in FIVE_CONTRASTS if bool(real_vs_shuf[k]["sig_gt_0"])]
    cleared_shuf_vs_comp = [k for k in FIVE_CONTRASTS if bool(shuf_vs_comp[k]["sig_gt_0"])]
    ci95_widths_vs_comp = {
        k: round(float(real_vs_comp[k]["ci95"][1] - real_vs_comp[k]["ci95"][0]), 5) for k in FIVE_CONTRASTS
    }
    ci95_widths_vs_shuf = {
        k: round(float(real_vs_shuf[k]["ci95"][1] - real_vs_shuf[k]["ci95"][0]), 5) for k in FIVE_CONTRASTS
    }

    far_vs_b = bool(real_vs_comp["far_vs_far"]["sig_gt_0"] or real_vs_comp["far_vs_near"]["sig_gt_0"])
    far_vs_s = bool(real_vs_shuf["far_vs_far"]["sig_gt_0"] or real_vs_shuf["far_vs_near"]["sig_gt_0"])
    xfer_vs_b = bool(
        real_vs_comp["storyanalogy"]["sig_gt_0"]
        or real_vs_comp["item108d_all"]["sig_gt_0"]
        or real_vs_comp["item108d_adv"]["sig_gt_0"]
    )
    xfer_vs_s = bool(
        real_vs_shuf["storyanalogy"]["sig_gt_0"]
        or real_vs_shuf["item108d_all"]["sig_gt_0"]
        or real_vs_shuf["item108d_adv"]["sig_gt_0"]
    )
    shuf_beats_b = bool(
        (shuf_vs_comp["far_vs_far"]["sig_gt_0"] or shuf_vs_comp["far_vs_near"]["sig_gt_0"])
        and (
            shuf_vs_comp["storyanalogy"]["sig_gt_0"]
            or shuf_vs_comp["item108d_all"]["sig_gt_0"]
            or shuf_vs_comp["item108d_adv"]["sig_gt_0"]
        )
    )

    if far_vs_b and far_vs_s and xfer_vs_b and xfer_vs_s and (not nll_dmg):
        label = "donor states help at the answer"
    elif far_vs_b and xfer_vs_b and shuf_beats_b and (not (far_vs_s and xfer_vs_s)) and (not nll_dmg):
        label = "an extra state loss helps, content does not matter"
    elif len(cleared_vs_comp) == 0:
        label = "no added effect shown"
    else:
        label = "mixed, not classified"

    return {
        "locked_reading_section_B": label,
        "cleared_contrasts_vs_comparison_arm": cleared_vs_comp,
        "cleared_contrasts_vs_shuffled_twin": cleared_vs_shuf,
        "cleared_contrasts_shuffled_twin_vs_comparison_arm": cleared_shuf_vs_comp,
        "ci95_widths_vs_comparison_arm": ci95_widths_vs_comp,
        "ci95_widths_vs_shuffled_twin": ci95_widths_vs_shuf,
        "nll_damage_detected": bool(nll_dmg),
    }


def _compute_parity_gate_metrics(ev_saved: dict, dg_saved: dict, ev_w0: dict, dg_w0: dict) -> dict:
    """Point 3 Parity Gate comparison on seed 101 against saved Item 162 arm b adapter."""
    n_items = int(len(ev_saved["arn"]["hit"]))
    assert n_items == 596, f"Expected 596 test ARN items, got {n_items}"
    same_hit = (ev_saved["arn"]["hit"] == ev_w0["arn"]["hit"])
    same_ab = ((ev_saved["arn"]["diff_ab"] > 0.0) == (ev_w0["arn"]["diff_ab"] > 0.0))
    same_ba = ((ev_saved["arn"]["diff_ba"] > 0.0) == (ev_w0["arn"]["diff_ba"] > 0.0))
    same_both_orders = same_ab & same_ba

    hit_share = float(same_hit.mean())
    both_share = float(same_both_orders.mean())
    prompt_share = float(0.5 * (same_ab.mean() + same_ba.mean()))
    passed = bool((hit_share >= PARITY_MIN_AGREEMENT) and (both_share >= PARITY_MIN_AGREEMENT))

    def _pair_num(k: str) -> dict:
        sv = float(dg_saved[k])
        wv = float(dg_w0[k])
        return {"saved_arm_b_s101": round(sv, 6), "donor_w0_s101": round(wv, 6), "abs_diff": round(abs(sv - wv), 6)}

    return {
        "seed": 101,
        "n_test_items": n_items,
        "ce_step0": _pair_num("ce_step0"),
        "kl_step0": _pair_num("kl_step0"),
        "ce_final": _pair_num("ce_final"),
        "kl_final": _pair_num("kl_final"),
        "fro": _pair_num("fro"),
        "same_order_avg_hit_count": f"{int(same_hit.sum())}/{n_items}",
        "same_order_avg_hit_share": round(hit_share, 5),
        "same_actual_answers_both_orders_count": f"{int(same_both_orders.sum())}/{n_items}",
        "same_actual_answers_both_orders_share": round(both_share, 5),
        "same_actual_answers_per_prompt_count": f"{int(same_ab.sum() + same_ba.sum())}/{2 * n_items}",
        "same_actual_answers_per_prompt_share": round(prompt_share, 5),
        "max_abs_logit_diff_ab": round(float(np.max(np.abs(ev_saved["arn"]["diff_ab"] - ev_w0["arn"]["diff_ab"]))), 5),
        "max_abs_logit_diff_ba": round(float(np.max(np.abs(ev_saved["arn"]["diff_ba"] - ev_w0["arn"]["diff_ba"]))), 5),
        "threshold_min_item_agreement": PARITY_MIN_AGREEMENT,
        "parity_gate_passed": passed,
        "comparison_arm_selected": ("item162_arm_b_ref" if passed else "answers_only_same_code"),
    }


def _self_test_cpu() -> None:
    """Zero-GPU CPU self-test of prompt template identity and Point 6 4-way reading logic."""
    a, ca, cb = "Anchor passage.", "Candidate A text.", "Candidate B text."
    pt1, cs, ce = I156._make_prompt_with_spans(a, ca, cb)
    pt2 = SBC.R2_PROMPT_TEMPLATE.format(anchor=a, cand_a=ca, cand_b=cb)
    assert pt1 == pt2, f"Prompt template mismatch:\n{pt1!r}\nvs\n{pt2!r}"
    assert pt1[cs:ce] == f"Option A: {ca}\n\nOption B: {cb}"

    def _mk_ci(sig: bool, w: float = 0.08):
        return {"sig_gt_0": sig, "ci95": ([0.01, 0.01 + w] if sig else [-w / 2.0, w / 2.0])}

    all_null = {k: _mk_ci(False) for k in FIVE_CONTRASTS}
    fvf_sa = {k: _mk_ci(k in ("far_vs_far", "storyanalogy")) for k in FIVE_CONTRASTS}
    fvf_only = {k: _mk_ci(k == "far_vs_far") for k in FIVE_CONTRASTS}

    r1 = classify_section_B_reading(fvf_sa, fvf_sa, all_null, False)
    assert r1["locked_reading_section_B"] == "donor states help at the answer", r1
    r2 = classify_section_B_reading(fvf_sa, all_null, fvf_sa, False)
    assert r2["locked_reading_section_B"] == "an extra state loss helps, content does not matter", r2
    r3 = classify_section_B_reading(all_null, all_null, all_null, False)
    assert r3["locked_reading_section_B"] == "no added effect shown" and r3["cleared_contrasts_vs_comparison_arm"] == [], r3
    r4 = classify_section_B_reading(fvf_only, fvf_only, all_null, False)
    assert r4["locked_reading_section_B"] == "mixed, not classified" and r4["cleared_contrasts_vs_comparison_arm"] == ["far_vs_far"], r4
    r5 = classify_section_B_reading(fvf_sa, fvf_sa, all_null, True)
    assert r5["locked_reading_section_B"] == "mixed, not classified" and r5["nll_damage_detected"] is True, r5
    print("ITEM162B_CPU_SELF_TEST_OK")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--self-test", action="store_true", help="Run zero-GPU CPU self-test and exit")
    ap.add_argument("--arn-csv", type=Path, default=None)
    ap.add_argument("--storyanalogy-json", type=Path, default=None)
    ap.add_argument("--manifest-108d-json", type=Path, default=None)
    ap.add_argument("--aft-json", type=Path, default=None)
    ap.add_argument("--teacher-pack-npz", type=Path, default=None)
    ap.add_argument("--segs-json", type=Path, default=None)
    ap.add_argument("--eval-donors-npz", type=Path, default=None)
    ap.add_argument("--brand-new-jsonl", type=Path, default=None)
    ap.add_argument("--replay-buffer-npz", type=Path, default=None)
    ap.add_argument("--item162-adapters-dir", type=Path, default=None, help="Directory holding 162_e4b_teacher_fewshot_s10*.pt")
    ap.add_argument("--out-dir", type=Path, default=None)
    ap.add_argument("--out-json", type=Path, default=None)
    ap.add_argument("--grad-ckpt", action="store_true", help="Accepted for CLI compatibility; ignored to match I162._train_copy_one_seed (no grad_ckpt)")
    ap.add_argument("--skip-parity-gate", action="store_true", help="Only if struck by author; default runs Point 3 parity gate on seed 101")
    args = ap.parse_args()

    if args.self_test:
        _self_test_cpu()
        return

    for req in ("arn_csv", "storyanalogy_json", "manifest_108d_json", "aft_json", "teacher_pack_npz",
                "segs_json", "eval_donors_npz", "brand_new_jsonl", "replay_buffer_npz",
                "item162_adapters_dir", "out_dir", "out_json"):
        assert getattr(args, req) is not None, f"Missing required argument --{req.replace('_', '-')}"

    if args.grad_ckpt:
        print("[ITEM162B] Note: --grad-ckpt accepted for CLI compatibility and disabled to match I162._train_copy_one_seed exactly (no grad_ckpt).", flush=True)

    t0_all = time.time()
    hf_token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    if not hf_token and Path("/root/.cache/huggingface/token").exists():
        hf_token = Path("/root/.cache/huggingface/token").read_text(encoding="utf-8").strip()

    tpack = dict(np.load(args.teacher_pack_npz, allow_pickle=True))
    tpack_sha = _sha256_file(args.teacher_pack_npz)
    rows = I162._load_arn_rows_with_proverb(args.arn_csv)
    fit_idx, test_idx, split_meta = I156.build_strict_3story_disjoint_arn_split(rows)
    assert split_meta["split_sha256"] == str(tpack["split_mask_sha256"])
    test_cats = np.array([rows[int(i)]["category"] for i in test_idx])
    is_adv_108d = tpack["h108_is_adv"].astype(bool)
    fit_p_fs4 = tpack["fit_p_fs4"].astype(np.float64)

    # Verify Item 162 arm b saved adapters & replay buffer exist before starting
    for sd in SEEDS:
        ap_b = args.item162_adapters_dir / f"162_e4b_teacher_fewshot_s{sd}.pt"
        assert ap_b.exists(), f"Missing Item 162 arm b adapter for comparison: {ap_b}"
    assert args.replay_buffer_npz.exists(), f"Expected Item 162 E4B replay buffer to exist from Step 3: {args.replay_buffer_npz}"
    replay_npz_sha = _sha256_file(args.replay_buffer_npz)

    # 1) Capture base Gemma-31B zero-shot donor states on fit items at DONOR_BAND = L29..L33
    print(f"[ITEM162B] capturing zero-shot donor {DONOR_HF_ID} states at {DONOR_BAND}...", flush=True)
    d_model_net, d_tok, d_rev = PB._load_model_bf16(DONOR_HF_ID, hf_token=hf_token)
    d_dev = next(d_model_net.parameters()).device
    d_layers, _ = PB._find_decoder_layers_and_embed(d_model_net)
    d_A = d_tok.encode("Answer: Option A", add_special_tokens=False)[-1]
    d_B = d_tok.encode("Answer: Option B", add_special_tokens=False)[-1]
    d_fit_p = _mk_arn_prompts(rows, fit_idx, d_tok, exact_all_opt_tokens=True, nl_prefix=False)
    d_fit_opt_ids = [[ids[t] for t in pos] for ids, pos in d_fit_p]
    d_fit_st, _ = I156._capture_candidate_states_and_score(d_model_net, d_layers, d_A, d_B, d_fit_p, DONOR_BAND, d_dev)
    del d_model_net, d_layers, d_tok
    gc.collect()
    torch.cuda.empty_cache()

    # 2) Load E4B base recipient, assert 536/536 prompt-ID parity vs Item 162 & option-block parity vs Item 157 3b
    print(f"[ITEM162B] loading recipient {RECIP_HF_ID} (bf16), LoRA placement = S4 L2..L41 (includes L2..L19)...", flush=True)
    tok_ref = AutoTokenizer.from_pretrained(SBC.REF_TOKENIZER_ID, token=hf_token)
    model, tok, r_rev = PB._load_model_bf16(RECIP_HF_ID, hf_token=hf_token)
    dev = next(model.parameters()).device
    pad_id = int(tok.pad_token_id) if tok.pad_token_id is not None else int(tok.eos_token_id)
    layers, r_emb = PB._find_decoder_layers_and_embed(model)
    r_dmodel = int(r_emb.weight.shape[1])
    tok_A = tok.encode("Answer: Option A", add_special_tokens=False)[-1]
    tok_B = tok.encode("Answer: Option B", add_special_tokens=False)[-1]

    def _mk_s_pair(r):
        p_ab = SBC.R2_PROMPT_TEMPLATE.format(anchor=r["query"], cand_a=r["analogy"], cand_b=r["distractor"])
        p_ba = SBC.R2_PROMPT_TEMPLATE.format(anchor=r["query"], cand_a=r["distractor"], cand_b=r["analogy"])
        return (SBC._encode_native(tok, p_ab), SBC._encode_native(tok, p_ba))

    fit_pairs_162 = [_mk_s_pair(rows[int(i)]) for i in fit_idx.tolist()]
    r_fit_p = _mk_arn_prompts(rows, fit_idx, tok, exact_all_opt_tokens=True, nl_prefix=False)
    assert len(r_fit_p) == 536 and len(fit_pairs_162) == 268
    # Point 2 hard assertions: exact 536 token-ID list parity vs I162 fit_pairs AND exact option-block parity vs donor/I157
    for k in range(len(fit_idx)):
        assert r_fit_p[2 * k][0] == fit_pairs_162[k][0], f"Fit AB token-ID mismatch vs I162 at item {k}"
        assert r_fit_p[2 * k + 1][0] == fit_pairs_162[k][1], f"Fit BA token-ID mismatch vs I162 at item {k}"
    r_fit_opt_ids = [[ids[t] for t in pos] for ids, pos in r_fit_p]
    for pi in range(len(r_fit_p)):
        assert r_fit_opt_ids[pi] == d_fit_opt_ids[pi], f"Option token-ID mismatch donor vs recipient at prompt {pi}"
    print("[ITEM162B] PROMPT_PARITY_VERIFIED: 536/536 token-ID lists == I162 fit_pairs & 536/536 cand positions == I157 part 3b", flush=True)

    r_fit_st_base, _ = I156._capture_candidate_states_and_score(model, layers, tok_A, tok_B, r_fit_p, RECIP_BAND, dev)

    # Exact Item 157 part 3b fit-item derangement for shuffled donor twin
    sh_rng = np.random.default_rng(I157._det_seed("157|shuf|gemma4_31b_base|gemma4_e4b_base"))
    sh_item_perm = sh_rng.permutation(len(fit_idx))
    for ii in range(len(sh_item_perm)):
        if sh_item_perm[ii] == ii:
            nxt = (ii + 1) % len(sh_item_perm)
            sh_item_perm[ii], sh_item_perm[nxt] = sh_item_perm[nxt], sh_item_perm[ii]

    # Map DONOR_BAND (5 layers L29..L33) -> RECIP_BAND (6 layers L14..L19) monotonically via exact Item 157 rule
    d_idx_map = [DONOR_BAND[int(round((len(DONOR_BAND) - 1) * (j / float(len(RECIP_BAND) - 1))))] for j in range(len(RECIP_BAND))]
    target_real_by_layer, target_shuf_by_layer = {}, {}
    for rl, dl in zip(RECIP_BAND, d_idx_map):
        d_al = []
        for da, (_, rpos) in zip(d_fit_st[dl], r_fit_p):
            assert len(da) == len(rpos), f"Exact token-ID length mismatch: {len(da)} vs {len(rpos)}"
            d_al.append(da)
        X_fit = np.concatenate(d_al, axis=0)
        Y_fit = np.concatenate(r_fit_st_base[rl], axis=0)
        mp = I156._fit_whitened_procrustes(X_fit, Y_fit, alpha=0.5, gamma=0.02)
        target_real_by_layer[rl] = [I156._apply_map(a, mp) for a in d_al]
        sh_list = []
        for pi in range(len(r_fit_p)):
            spi = int(sh_item_perm[pi // 2]) * 2 + (pi % 2)
            da = d_fit_st[dl][spi]
            nr = len(r_fit_p[pi][1])
            idx = np.clip(np.round(np.linspace(0, len(da) - 1, nr)).astype(int), 0, len(da) - 1)
            sh_list.append(I156._apply_map(da[idx], mp))
        target_shuf_by_layer[rl] = sh_list
    del d_fit_st, r_fit_st_base
    gc.collect()

    # Load saved Item 162 E4B replay buffer + eval suites identically to Item 162 E4B
    segs_list = json.loads(args.segs_json.read_text(encoding="utf-8"))["segs"]
    native_req, bos_id, _, _, _ = PB._detect_native_bos_85(tok)
    tr_seqs = []
    for segs in segs_list:
        txt = "".join(segs)
        enc = tok(txt, add_special_tokens=False)
        ids = ([int(bos_id)] if (native_req and bos_id is not None) else []) + [int(x) for x in enc["input_ids"]]
        tr_seqs.append(ids[:512])
    replay_seqs, prompt_lens, _, replay_meta = I161._build_or_load_e4b_replay_buffer(model, tok, tr_seqs, args.replay_buffer_npz, dev)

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
                lg = model(input_ids=inp, use_cache=False).logits[0, :-1, :].float()
            base_guard_lp.append(F.log_softmax(lg, dim=-1).cpu())

    def _nll_fn():
        return {
            "wm": SBC._eval_nll_bf16(model, wm_seqs, None, pad_id, dev, eff_bs_nll)["nll_cv2"],
            "fl": SBC._eval_nll_bf16(model, fl_seqs, None, pad_id, dev, eff_bs_nll)["nll_cv2"],
            "bn": SBC._eval_nll_bf16(model, bn_seqs, None, pad_id, dev, eff_bs_nll)["nll_cv2"],
        }

    test_pairs = [_mk_s_pair(rows[int(i)]) for i in test_idx.tolist()]
    sa_items = I159._load_storyanalogy_items(args.storyanalogy_json)
    sa_pairs = [_mk_s_pair(r) for r in sa_items]
    p108d_pairs, _ = I157._load_108d_prompts_native(args.manifest_108d_json, args.aft_json, tok, nl_prefix=False)

    teacher_ref = {
        "teacher_hf_id": DONOR_HF_ID,
        "teacher_rev_sha": str(tpack["teacher_rev_sha"]),
        "precision": "bfloat16",
        "arn_by_partition": {p: round(float(tpack["test_arn_hit"][test_cats == p].mean()), 5) for p in PARTITIONS},
        "arn_total": round(float(tpack["test_arn_hit"].mean()), 5),
        "storyanalogy_acc": round(float(tpack["sa_hit"].mean()), 5),
        "item108d_all_acc": round(float(tpack["h108_hit"].mean()), 5),
        "item108d_adv_acc": round(float(tpack["h108_hit"][is_adv_108d].mean()), 5),
    }

    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "adapters").mkdir(parents=True, exist_ok=True)

    base_ev = I162._eval_student_suite(model, test_pairs, sa_pairs, p108d_pairs, tok_A, tok_B, dev, use_bf16=True, nll_eval_fn=_nll_fn)

    def _eval_saved_state(state: dict, diag: dict, label: str):
        model.eval()
        wrappers, _ = S4._attach_e4b_lora(layers, rank=16)
        try:
            for name, _, _, w in wrappers:
                w.lora_A.data.copy_(state[name]["lora_A"].to(dev))
                w.lora_B.data.copy_(state[name]["lora_B"].to(dev))
                w.scale = float(state[name]["scale"])
                w.active_scale = w.scale
            tg = S4._toggle_guard_bf16(model, wrappers, guard_seqs, base_guard_lp, pad_id, dev, label)
            for _, _, _, w in wrappers:
                w.active_scale = w.scale
            ev_r = I162._eval_student_suite(model, test_pairs, sa_pairs, p108d_pairs, tok_A, tok_B, dev, use_bf16=True, nll_eval_fn=_nll_fn)
            diag["kl_on"] = round(float(tg["all_on_kl"]), 6)
            diag["off_max_diff"] = float(tg["all_off_max_abs_diff"])
        finally:
            S4._detach_e4b_lora(wrappers)
        return ev_r, diag

    # A) Reload saved Item 162 arm b (teacher_fewshot) adapters on seeds 101..103
    armb_evs, armb_dgs = [], []
    for sd in SEEDS:
        ck = torch.load(args.item162_adapters_dir / f"162_e4b_teacher_fewshot_s{sd}.pt", map_location="cpu", weights_only=False)
        ev_r, dg_r = _eval_saved_state(ck["adapter_state"], dict(ck["diag"]), f"162b:arm_b_ref_s{sd}")
        armb_evs.append(ev_r)
        armb_dgs.append(dg_r)

    arm_evs = {"item162_arm_b_ref": armb_evs}
    arm_dgs = {"item162_arm_b_ref": armb_dgs}

    # B) Point 3 Parity Gate BEFORE training the two arms: donor_align_w = 0 on seed 101 vs saved arm b s101
    parity_gate_report = None
    comparison_arm_key = "item162_arm_b_ref"
    if not args.skip_parity_gate:
        print("[ITEM162B] PARITY GATE: running fixed trainer with donor_align_w=0.0 on seed 101 vs saved Item 162 arm b s101...", flush=True)
        ad_w0_101 = args.out_dir / "adapters" / "162b_e4b_answers_only_same_code_s101.pt"
        if ad_w0_101.exists():
            ck0 = torch.load(ad_w0_101, map_location="cpu", weights_only=False)
            st0, dg0 = ck0["adapter_state"], dict(ck0["diag"])
        else:
            st0, dg0 = _train_answers_plus_donor_one_seed(
                model, layers, r_dmodel, fit_pairs_162, r_fit_p, fit_p_fs4, None, tok_A, tok_B,
                replay_seqs, prompt_lens, pad_id, dev, seed=101, donor_align_w=0.0,
            )
            torch.save({"adapter_state": st0, "diag": dg0}, ad_w0_101)
        ev0, dg0 = _eval_saved_state(st0, dg0, "162b:parity_w0_s101")
        parity_gate_report = _compute_parity_gate_metrics(armb_evs[0], armb_dgs[0], ev0, dg0)
        print(
            f"[ITEM162B] PARITY_GATE_RESULT pass={parity_gate_report['parity_gate_passed']} | "
            f"hit_agree={parity_gate_report['same_order_avg_hit_count']} ({parity_gate_report['same_order_avg_hit_share']:.4f}) | "
            f"actual_both_orders={parity_gate_report['same_actual_answers_both_orders_count']} ({parity_gate_report['same_actual_answers_both_orders_share']:.4f}) | "
            f"ce0={parity_gate_report['ce_step0']['saved_arm_b_s101']:.4f}/{parity_gate_report['ce_step0']['donor_w0_s101']:.4f} "
            f"ceF={parity_gate_report['ce_final']['saved_arm_b_s101']:.4f}/{parity_gate_report['ce_final']['donor_w0_s101']:.4f} "
            f"fro={parity_gate_report['fro']['saved_arm_b_s101']:.4f}/{parity_gate_report['fro']['donor_w0_s101']:.4f}",
            flush=True,
        )
        if not parity_gate_report["parity_gate_passed"]:
            print("[ITEM162B] PARITY_GATE < 0.95 -> training answers_only_same_code seeds 102..103 as comparison arm!", flush=True)
            aosc_evs, aosc_dgs = [ev0], [dg0]
            for sd in (102, 103):
                ad_p = args.out_dir / "adapters" / f"162b_e4b_answers_only_same_code_s{sd}.pt"
                if ad_p.exists():
                    ck = torch.load(ad_p, map_location="cpu", weights_only=False)
                    st, dg = ck["adapter_state"], dict(ck["diag"])
                else:
                    st, dg = _train_answers_plus_donor_one_seed(
                        model, layers, r_dmodel, fit_pairs_162, r_fit_p, fit_p_fs4, None, tok_A, tok_B,
                        replay_seqs, prompt_lens, pad_id, dev, seed=sd, donor_align_w=0.0,
                    )
                    torch.save({"adapter_state": st, "diag": dg}, ad_p)
                ev_r, dg_r = _eval_saved_state(st, dg, f"162b:answers_only_same_code_s{sd}")
                aosc_evs.append(ev_r)
                aosc_dgs.append(dg_r)
            arm_evs["answers_only_same_code"] = aosc_evs
            arm_dgs["answers_only_same_code"] = aosc_dgs
            comparison_arm_key = "answers_only_same_code"

    # C) Train answers_plus_donor and answers_plus_donor_shuffled on seeds 101..103
    for ak, tgt_d in (("answers_plus_donor", target_real_by_layer), ("answers_plus_donor_shuffled", target_shuf_by_layer)):
        evs, dgs = [], []
        for sd in SEEDS:
            ad_p = args.out_dir / "adapters" / f"162b_e4b_{ak}_s{sd}.pt"
            if ad_p.exists():
                ck = torch.load(ad_p, map_location="cpu", weights_only=False)
                state, diag = ck["adapter_state"], dict(ck["diag"])
            else:
                state, diag = _train_answers_plus_donor_one_seed(
                    model, layers, r_dmodel, fit_pairs_162, r_fit_p, fit_p_fs4, tgt_d, tok_A, tok_B,
                    replay_seqs, prompt_lens, pad_id, dev, seed=sd, donor_align_w=DONOR_ALIGN_W,
                )
                torch.save({"adapter_state": state, "diag": diag}, ad_p)
            ev_r, dg_r = _eval_saved_state(state, diag, f"162b:{ak}_s{sd}")
            evs.append(ev_r)
            dgs.append(dg_r)
        arm_evs[ak] = evs
        arm_dgs[ak] = dgs

    # Summarize all arms with Section D + Section B (11:55 PT) + paired contrasts vs comparison arm & vs twin
    arms_summary = {
        "item162_arm_b_ref": I162._summarize_student_arm("item162_arm_b_ref", arm_evs["item162_arm_b_ref"], arm_dgs["item162_arm_b_ref"], base_ev, None, teacher_ref, test_cats, is_adv_108d, "bfloat16"),
    }
    if "answers_only_same_code" in arm_evs:
        arms_summary["answers_only_same_code"] = I162._summarize_student_arm(
            "answers_only_same_code", arm_evs["answers_only_same_code"], arm_dgs["answers_only_same_code"], base_ev, None, teacher_ref, test_cats, is_adv_108d, "bfloat16"
        )
    rep_shuf = I162._summarize_student_arm("answers_plus_donor_shuffled", arm_evs["answers_plus_donor_shuffled"], arm_dgs["answers_plus_donor_shuffled"], base_ev, None, teacher_ref, test_cats, is_adv_108d, "bfloat16")
    rep_real = I162._summarize_student_arm("answers_plus_donor", arm_evs["answers_plus_donor"], arm_dgs["answers_plus_donor"], base_ev, arm_evs["answers_plus_donor_shuffled"], teacher_ref, test_cats, is_adv_108d, "bfloat16")
    arms_summary["answers_plus_donor"] = rep_real
    arms_summary["answers_plus_donor_shuffled"] = rep_shuf

    def _paired_vs(evs_a, evs_b, tag_p):
        ha = np.mean([e["arn"]["hit"] for e in evs_a], axis=0)
        hb = np.mean([e["arn"]["hit"] for e in evs_b], axis=0)
        saa = np.mean([e["sa"]["hit"] for e in evs_a], axis=0)
        sab = np.mean([e["sa"]["hit"] for e in evs_b], axis=0)
        h108a = np.mean([e["h108"]["hit"] for e in evs_a], axis=0)
        h108b = np.mean([e["h108"]["hit"] for e in evs_b], axis=0)
        return {
            "arn_total": S0._paired_boot_diff_ci(ha, hb, _det_seed(f"162b|{tag_p}|tot")),
            "far_vs_near": S0._paired_boot_diff_ci(ha[test_cats == "far_vs_near"], hb[test_cats == "far_vs_near"], _det_seed(f"162b|{tag_p}|fvn")),
            "far_vs_far": S0._paired_boot_diff_ci(ha[test_cats == "far_vs_far"], hb[test_cats == "far_vs_far"], _det_seed(f"162b|{tag_p}|fvf")),
            "storyanalogy": S0._paired_boot_diff_ci(saa, sab, _det_seed(f"162b|{tag_p}|sa")),
            "item108d_all": S0._paired_boot_diff_ci(h108a, h108b, _det_seed(f"162b|{tag_p}|108a")),
            "item108d_adv": S0._paired_boot_diff_ci(h108a[is_adv_108d], h108b[is_adv_108d], _det_seed(f"162b|{tag_p}|108v")),
        }

    real_vs_comp = _paired_vs(arm_evs["answers_plus_donor"], arm_evs[comparison_arm_key], "real_vs_comp")
    real_vs_shuf = _paired_vs(arm_evs["answers_plus_donor"], arm_evs["answers_plus_donor_shuffled"], "real_vs_shuf")
    shuf_vs_comp = _paired_vs(arm_evs["answers_plus_donor_shuffled"], arm_evs[comparison_arm_key], "shuf_vs_comp")
    nll_dmg = any(v["seed_t_ci95"]["sig_gt_0"] for k, v in rep_real["nll_vs_base"].items() if k in ("wm", "bn"))
    reading_info = classify_section_B_reading(real_vs_comp, real_vs_shuf, shuf_vs_comp, nll_dmg)
    reading_B = reading_info["locked_reading_section_B"]

    # Save per-item answers in BOTH answer orders outside git
    per_item_npz = args.out_dir / "item162b_e4b_per_item_orders_local.npz"
    orders_pack = {
        "seeds": np.array(SEEDS, dtype=np.int32),
        "test_idx": test_idx.astype(np.int32),
        "test_cats": test_cats,
        "h108_is_adv": is_adv_108d.astype(np.uint8),
        "untouched__arn_diff_ab": base_ev["arn"]["diff_ab"].astype(np.float32),
        "untouched__arn_diff_ba": base_ev["arn"]["diff_ba"].astype(np.float32),
        "untouched__sa_diff_ab": base_ev["sa"]["diff_ab"].astype(np.float32),
        "untouched__sa_diff_ba": base_ev["sa"]["diff_ba"].astype(np.float32),
        "untouched__h108_diff_ab": base_ev["h108"]["diff_ab"].astype(np.float32),
        "untouched__h108_diff_ba": base_ev["h108"]["diff_ba"].astype(np.float32),
    }
    for ak, ev_list in arm_evs.items():
        for suite_k in ("arn", "sa", "h108"):
            orders_pack[f"{ak}__{suite_k}_diff_ab"] = np.stack([e[suite_k]["diff_ab"] for e in ev_list], axis=0).astype(np.float32)
            orders_pack[f"{ak}__{suite_k}_diff_ba"] = np.stack([e[suite_k]["diff_ba"] for e in ev_list], axis=0).astype(np.float32)
    np.savez_compressed(per_item_npz, **orders_pack)
    per_item_sha = _sha256_file(per_item_npz)

    rep_comp = arms_summary[comparison_arm_key]
    rep = {
        "status": "COMPLETE",
        "exploratory_only": True,
        "item": "Item 162b (Referee 2026-12-01 12:50 PT Section B + 13:25 PT Fix) — E4B Base answers_plus_donor & answers_plus_donor_shuffled vs comparison arm",
        "author_approved_training": "REFEREE NOTE 2026-12-01 12:50 PT Section B (author approval for answers_plus_donor and answers_plus_donor_shuffled); fixed pre-run per 13:25 PT note",
        "base_models_only_verified": True,
        "precision": "bfloat16",
        "recipe_alignment_statement": {
            "answer_term_optim_schedule_replay_rng_train_mode": "Identical to I162._train_copy_one_seed (e4b bf16): S4._attach_e4b_lora L2..L41, AdamW betas=(0.9,0.95) wd=0.01, lr=1.5e-4 warmup=32 cosine-with-0.15-floor over 402 steps, 4 unpadded replay KL passages one at a time beta=1.0, RNG streams seed & seed+77700, model.train(), no grad_ckpt.",
            "alignment_term": "Identical to I157._train_3b_one_seed: whitened Procrustes alpha=0.5 gamma=0.02 mapping L29..L33 -> L14..L19, pre-warmed frozen SBC.TransitionMLP(d_in=2560, d_hid=512, d_out=2560) per layer (250 AdamW steps lr=2.5e-3), loss=(1-cos)+mse, weight=0.40.",
            "same_forward_pass_as_answer_term": True,
            "fit_prompt_536_token_id_parity_vs_item162": "536/536",
            "fit_cand_pos_parity_vs_item157_3b": "536/536",
        },
        "donor_hf_id": DONOR_HF_ID,
        "donor_hf_revision_sha": d_rev,
        "donor_band_layers": DONOR_BAND,
        "donor_prompt_mode": "zero-shot (k=0), aligned by exact 536/536 token-ID identity inside option block",
        "recipient_hf_id": RECIP_HF_ID,
        "recipient_hf_revision_sha": r_rev,
        "recipient_band_layers": RECIP_BAND,
        "donor_align_weight": DONOR_ALIGN_W,
        "kl_beta": BETA_KL,
        "teacher_pack_sha256": tpack_sha,
        "replay_buffer_npz_sha256": replay_npz_sha,
        "replay_buffer_meta": replay_meta,
        "strict_3story_split": split_meta,
        "parity_gate_seed101": parity_gate_report,
        "comparison_arm_key": comparison_arm_key,
        "per_item_both_orders_npz_name": per_item_npz.name,
        "per_item_both_orders_npz_sha256": per_item_sha,
        "teacher_zero_far_vs_far_fit_vs_test_note": "Teacher zero-shot far_vs_far accuracy is 42/61 (0.68852) on fit items and 87/168 (0.51786) on test items; the split is strictly by 3-story overlap.",
        "untouched_student_reference": {
            "precision": "bfloat16",
            "section_D_arn_actual_vs_order_avg": I162._summarize_section_D_arn([base_ev], test_cats),
            "content_answered_refB": I162._summarize_content_answered_refB([base_ev], None, test_cats, "untouched"),
            "storyanalogy_acc": round(float(base_ev["sa"]["hit"].mean()), 5),
            "item108d_all_acc": round(float(base_ev["h108"]["hit"].mean()), 5),
            "item108d_adv_acc": round(float(base_ev["h108"]["hit"][is_adv_108d].mean()), 5),
            "nll_cv2": base_ev["nll"],
        },
        "arms": arms_summary,
        "section_B_contrasts": {
            "comparison_arm_key": comparison_arm_key,
            "answers_plus_donor_vs_comparison_arm": real_vs_comp,
            "answers_plus_donor_vs_shuffled_twin": real_vs_shuf,
            "shuffled_twin_vs_comparison_arm": shuf_vs_comp,
            **reading_info,
        },
        "script_sha256": _sha256_file(Path(__file__)),
        "elapsed_sec": round(time.time() - t0_all, 1),
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
    print(
        f"[ITEM162B] ALL_DONE reading='{reading_B}' comp={comparison_arm_key} | "
        f"comp fvf={rep_comp['arn_test_596']['by_partition']['far_vs_far']['acc']:.4f} SA={rep_comp['storyanalogy_360']['acc']:.4f} | "
        f"real fvf={rep_real['arn_test_596']['by_partition']['far_vs_far']['acc']:.4f} SA={rep_real['storyanalogy_360']['acc']:.4f} | "
        f"shuf fvf={rep_shuf['arn_test_596']['by_partition']['far_vs_far']['acc']:.4f} SA={rep_shuf['storyanalogy_360']['acc']:.4f} "
        f"elapsed_s={rep['elapsed_sec']}",
        flush=True,
    )


if __name__ == "__main__":
    main()
