#!/usr/bin/env python3
"""Exploratory Item 162 New Arm `gold_debiased` on Qwen3-0.6B-Base
(Referee Note 2026-12-01 19:10 PT Point 1 — AUTHOR-APPROVED TRAINING BY PASTED BLOCK;
Qwen3-0.6B-Base, dreamer RTX 4090, fp32, \\n prefix, 5 seeds 101..105).

PRE-RUN DISCLOSED STEP MIXING & DEPARTURES FROM UNIFIED ITEM 162 ARM `gold`:
  1. Training data (fit-only; zero test text):
     - Normal half: exact 268 fit items of canonical strict 3-story-disjoint split (`1af9f98a1d34...`),
       both orders (`536` prompt instances), gold targets (`p_A=1.0` AB, `p_A=0.0` BA).
     - Debias half: exact same 268 fit items with `query` replaced by the `query` of another FIT item
       having a DIFFERENT proverb & DIFFERENT query (deterministic fixed-seed derangement strictly
       inside the 268 fit items, `seed=1622028`, asserted 268/268 different proverb & query),
       both orders (`536` prompt instances), uniform targets (`p_A=0.5, p_B=0.5`).
  2. Per-step mixing (same `402` optimizer steps, `LR=1.5e-4`, `WARMUP_STEPS=32`, cosine `0.15` floor,
     `BETA_KL=1.0`, `LoRA r=16` blocks `2..27`, `4` unpadded replay KL sequences/step, `fp32`, `\\n` prefix):
     - Every optimizer step accumulates `4` normal-query gold instances (identical 3-pass permutation
       schedule & RNG stream to `I162` arm `gold`) PLUS `4` wrong-query `0.5/0.5` instances (independent
       3-pass permutation schedule seeded by `seed + 55500`), giving exact 50/50 task weighting per step:
         `L_task = 0.5 * mean_CE(4 normal gold) + 0.5 * mean_CE(4 wrong-query 0.5/0.5)`
       (= mean CE over the 8 instances per step), plus `BETA_KL * mean_KL(4 replay sequences)`.
  3. Exact departures from `I162` arm `gold`:
     - Task instances accumulated per step: `8` (`4` normal + `4` wrong-query) instead of `4` (normal only);
       total optimizer steps (`402`), normal-half epochs (`3`), replay sequences/step (`4`), and LR/LoRA
       hyperparameters remain identical.
     - Implemented as a standalone script importing `I162` utilities so the committed `I162` script stays untouched.

LOCKED READINGS (Referee Note 2026-12-01 19:10 PT Point 1, verbatim):
  - If `wrong_query_order_avg >= 0.60` on EITHER `near_vs_far` OR `near_vs_near`:
      `"The shortcut was not removed; not a test"`
  - Else (`wrong_query_order_avg < 0.60` on BOTH `near_vs_far` AND `near_vs_near`):
      * If `right_minus_wrong` on `far_vs_near` has paired 95% CI strictly > 0:
          `"the relational gain survives without the shortcut"`
      * Else:
          `"The gain went with the shortcut"`

HEADLINE RULE (Point 4):
  Headline ARN numbers are `right - wrong` on `far_vs_near` and `far_vs_far`; order-averaged totals
  and near partitions are reported beside them, labelled as including the candidates-only cue.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import run_exploratory_item102_teacher_dose_grid_cuda as I102
import run_exploratory_item142_stage0_arn_all4_cuda as S0
import run_exploratory_item142_stageBC_cuda as SBC
import run_exploratory_item148b_replay_kl_base_cuda as I148B
import run_exploratory_item156_working_out_relay_cuda as I156
import run_exploratory_item157_make_it_stick_cuda as I157
import run_exploratory_item159_fewshot_base_models_cuda as I159
import run_exploratory_item162_copy_base_teacher_answers_cuda as I162
import run_exploratory_item162c_gold_shortcut_and_armf_b7_qwen06b_cuda as I162C
import run_exploratory_item162_query_swap_all_arms_cuda as I162SW
import score_exploratory_item162_tfidf_cue_split_cpu as CUESPLIT

PARTITIONS = I162.PARTITIONS
SEEDS = (101, 102, 103, 104, 105)
N_EPOCHS = I162.N_EPOCHS  # 3 -> 402 steps
LR = I162.LR              # 1.5e-4
WARMUP_STEPS = I162.WARMUP_STEPS  # 32
BETA_KL = I162.BETA_KL    # 1.0
FIT_DEBIAS_SEED = 1622028


def _sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _det_seed(tag: str) -> int:
    return int(hashlib.sha256(tag.encode("utf-8")).hexdigest()[:8], 16)


def classify_gold_debiased_reading(arn_summary: dict) -> dict:
    """Exact verbatim locked reading rule from Referee Note 2026-12-01 19:10 PT Point 1."""
    by_p = arn_summary["by_partition"]
    w_nvf = float(by_p["near_vs_far"]["wrong_query_order_avg"])
    w_nvn = float(by_p["near_vs_near"]["wrong_query_order_avg"])
    rmw_fvn = by_p["far_vs_near"]["right_minus_wrong_order_avg"]
    shortcut_removed = (w_nvf < 0.60) and (w_nvn < 0.60)
    if not shortcut_removed:
        verdict = "The shortcut was not removed; not a test"
    elif bool(rmw_fvn["sig_gt_0"]):
        verdict = "the relational gain survives without the shortcut"
    else:
        verdict = "The gain went with the shortcut"
    return {
        "locked_reading": verdict,
        "shortcut_removed_both_near_lt_0p60": bool(shortcut_removed),
        "wrong_query_near_vs_far": w_nvf,
        "wrong_query_near_vs_near": w_nvn,
        "right_minus_wrong_far_vs_near": rmw_fvn,
    }


def _train_gold_debiased_one_seed(
    model,
    fit_normal_pairs: list[tuple[list[int], list[int]]],
    fit_swapped_pairs: list[tuple[list[int], list[int]]],
    tok_A: int,
    tok_B: int,
    replay_seqs: np.ndarray,
    prompt_lens: np.ndarray,
    pad_id: int,
    dev,
    seed: int,
    normal_weight: float = 0.5,
):
    """Exact unified Item 162 fp32 LoRA recipe with `normal_weight` / `(1 - normal_weight)` per-step mixing:
       4 normal gold instances (p=1/0) + 4 wrong-query instances (p=0.5/0.5) + 4 replay KL (beta=1.0),
       402 optimizer steps. Default `normal_weight=0.5` is bit-for-bit `gold_debiased` (`90f8155b`);
       `normal_weight=0.25` is `gold_debiased_w3` (`20:15 PT Point 3`: 0.25 normal + 0.75 wrong-query)."""
    w_norm = float(normal_weight)
    w_swap = 1.0 - w_norm
    assert 0.0 < w_norm < 1.0, f"Invalid normal_weight: {w_norm}"
    t0 = time.time()
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)

    for p in model.parameters():
        p.requires_grad_(False)

    p2 = I102.p2
    wrappers, lora_params, orig_scales = [], [], []
    for li in p2.ACTIVE_LAYERS:
        layer = model.model.layers[li]
        for mname, parent, attr in (("o_proj", layer.self_attn, "o_proj"), ("down_proj", layer.mlp, "down_proj")):
            w = p2.ToggleLoRALinear(getattr(parent, attr), r=16, alpha=16.0)
            setattr(parent, attr, w)
            wrappers.append((f"L{li}.{mname}", parent, attr, w))
            lora_params.extend([w.lora_A, w.lora_B])
            orig_scales.append(float(w.scale))

    def _set_lora(on: bool):
        for (_, _, _, w), sc0 in zip(wrappers, orig_scales):
            w.scale = sc0 if on else 0.0

    def _detach():
        for _, parent, attr, w in wrappers:
            setattr(parent, attr, w.base)

    def _extract_state():
        return {
            n: {"lora_A": w.lora_A.detach().cpu(), "lora_B": w.lora_B.detach().cpu(), "scale": float(sc0)}
            for (n, _, _, w), sc0 in zip(wrappers, orig_scales)
        }

    # 536 normal gold instances + 536 wrong-query 0.5/0.5 instances
    norm_instances = []
    for ids_ab, ids_ba in fit_normal_pairs:
        norm_instances.append((ids_ab, 1.0, 0.0))
        norm_instances.append((ids_ba, 0.0, 1.0))
    swap_instances = []
    for ids_ab, ids_ba in fit_swapped_pairs:
        swap_instances.append((ids_ab, 0.5, 0.5))
        swap_instances.append((ids_ba, 0.5, 0.5))
    assert len(norm_instances) == 536 and len(swap_instances) == 536

    rng_n = np.random.default_rng(seed)
    rng_s = np.random.default_rng(seed + 55500)
    r_rng = np.random.default_rng(seed + 77700)
    r_perm = r_rng.permutation(len(replay_seqs))
    r_cur = 0

    sched_n, sched_s = [], []
    for _ep in range(N_EPOCHS):
        sched_n.extend(rng_n.permutation(len(norm_instances)).tolist())
        sched_s.extend(rng_s.permutation(len(swap_instances)).tolist())
    n_steps = len(sched_n) // 4  # 3 * 536 / 4 = 402 steps
    assert n_steps == 402

    opt = torch.optim.AdamW(lora_params, lr=LR, weight_decay=0.01, betas=(0.9, 0.95))
    ce_n0 = ce_n_end = ce_s0 = ce_s_end = kl0 = kl_end = None
    try:
        model.train()
        for step in range(n_steps):
            frac = step / max(1, n_steps - 1)
            lr_mul = min(1.0, (step + 1) / float(WARMUP_STEPS)) * (0.15 + 0.85 * 0.5 * (1.0 + math.cos(math.pi * frac)))
            opt.param_groups[0]["lr"] = LR * lr_mul
            opt.zero_grad(set_to_none=True)

            _set_lora(True)
            step_ce_n = 0.0
            step_ce_s = 0.0
            # 1a) 4 normal gold instances (weight w_norm / 4 each)
            for bi in range(4):
                ids, pA, pB = norm_instances[sched_n[step * 4 + bi]]
                inp = torch.tensor([ids], dtype=torch.long, device=dev)
                lg_last = model(input_ids=inp, use_cache=False).logits[0, -1, :].float()
                lp2 = F.log_softmax(torch.stack([lg_last[tok_A], lg_last[tok_B]], dim=0), dim=0)
                ce_v = -(pA * lp2[0] + pB * lp2[1])
                (w_norm * ce_v / 4.0).backward()
                step_ce_n += float(ce_v.item()) / 4.0
                del inp, lg_last, lp2, ce_v

            # 1b) 4 wrong-query 0.5/0.5 instances (weight w_swap / 4 each)
            for bi in range(4):
                ids, pA, pB = swap_instances[sched_s[step * 4 + bi]]
                inp = torch.tensor([ids], dtype=torch.long, device=dev)
                lg_last = model(input_ids=inp, use_cache=False).logits[0, -1, :].float()
                lp2 = F.log_softmax(torch.stack([lg_last[tok_A], lg_last[tok_B]], dim=0), dim=0)
                ce_v = -(pA * lp2[0] + pB * lp2[1])
                (w_swap * ce_v / 4.0).backward()
                step_ce_s += float(ce_v.item()) / 4.0
                del inp, lg_last, lp2, ce_v

            # 2) Unpadded replay KL over 4 replay sequences (exact I162 loop)
            step_kl = 0.0
            for _ri in range(4):
                if r_cur >= len(r_perm):
                    r_perm, r_cur = r_rng.permutation(len(replay_seqs)), 0
                rix = int(r_perm[r_cur]); r_cur += 1
                seq_r = replay_seqs[rix]
                pl = int(prompt_lens[rix])
                valid_len = int(np.sum(seq_r != pad_id))
                if valid_len <= pl + 1:
                    continue
                r_inp = torch.tensor([seq_r[:valid_len].tolist()], dtype=torch.long, device=dev)
                _set_lora(False)
                with torch.no_grad():
                    b_lg = model(input_ids=r_inp, use_cache=False).logits[0, pl - 1 : valid_len - 1, :].float()
                    b_logp = F.log_softmax(b_lg, dim=-1)
                    b_p = b_logp.exp()
                del b_lg
                _set_lora(True)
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
                ce_n0, ce_s0, kl0 = step_ce_n, step_ce_s, step_kl
            ce_n_end, ce_s_end, kl_end = step_ce_n, step_ce_s, step_kl

        fro = math.sqrt(sum(float((w.lora_B.float() @ w.lora_A.float()).pow(2).sum().item()) * (sc0 ** 2) for (_, _, _, w), sc0 in zip(wrappers, orig_scales)))
        state = _extract_state()
        diag = {
            "seed": seed,
            "n_steps": n_steps,
            "ce_normal_step0": round(float(ce_n0), 6),
            "ce_normal_final": round(float(ce_n_end), 6),
            "ce_swapped_step0": round(float(ce_s0), 6),
            "ce_swapped_final": round(float(ce_s_end), 6),
            "kl_step0": round(float(kl0), 6),
            "kl_final": round(float(kl_end), 6),
            "fro": round(float(fro), 5),
            "elapsed_sec": round(time.time() - t0, 1),
        }
        return state, diag
    finally:
        _detach()
        del opt
        torch.cuda.empty_cache()


def _self_test_cpu() -> None:
    # Verify all 3 locked reading branches
    def _mk(w_nvf, w_nvn, rmw_sig):
        return {
            "by_partition": {
                "near_vs_far": {"wrong_query_order_avg": w_nvf},
                "near_vs_near": {"wrong_query_order_avg": w_nvn},
                "far_vs_near": {"right_minus_wrong_order_avg": {"obs": 0.15 if rmw_sig else 0.02, "ci95": [0.05, 0.25] if rmw_sig else [-0.04, 0.08], "sig_gt_0": rmw_sig}},
            }
        }
    assert classify_gold_debiased_reading(_mk(0.55, 0.54, True))["locked_reading"] == "the relational gain survives without the shortcut"
    assert classify_gold_debiased_reading(_mk(0.55, 0.54, False))["locked_reading"] == "The gain went with the shortcut"
    assert classify_gold_debiased_reading(_mk(0.62, 0.54, True))["locked_reading"] == "The shortcut was not removed; not a test"
    assert classify_gold_debiased_reading(_mk(0.55, 0.60, True))["locked_reading"] == "The shortcut was not removed; not a test"
    # Verify fit-only derangement builder
    provs = [f"p{i % 20}" for i in range(60)]
    qs = [f"q{i}" for i in range(60)]
    perm = I162C.build_diff_proverb_derangement(provs, qs, seed=FIT_DEBIAS_SEED)
    assert all(provs[int(perm[i])] != provs[i] and qs[int(perm[i])] != qs[i] for i in range(60))
    print("ITEM162_GOLD_DEBIASED_SELF_TEST_OK")


def main() -> None:
    ap = argparse.ArgumentParser(description="Item 162 gold_debiased arm on Qwen3-0.6B-Base (19:10 PT Point 1)")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--exp263-dir", type=Path, default=None)
    ap.add_argument("--arn-csv", type=Path, default=None)
    ap.add_argument("--storyanalogy-json", type=Path, default=None)
    ap.add_argument("--manifest-108d-json", type=Path, default=None)
    ap.add_argument("--aft-json", type=Path, default=None)
    ap.add_argument("--eval-donors-npz", type=Path, default=None)
    ap.add_argument("--item153-targets-npz", type=Path, default=None)
    ap.add_argument("--replay-buffer-npz", type=Path, default=None)
    ap.add_argument("--npz-162", type=Path, default=None)
    ap.add_argument("--npz-162c", type=Path, default=None)
    ap.add_argument("--npz-swap", type=Path, default=None)
    ap.add_argument("--npz-gold-debiased", type=Path, default=None)
    ap.add_argument("--normal-weight", type=float, default=0.5)
    ap.add_argument("--arm-tag", type=str, default="gold_debiased")
    ap.add_argument("--out-dir", type=Path, default=None)
    ap.add_argument("--out-json", type=Path, default=None)
    args = ap.parse_args()

    if args.self_test:
        _self_test_cpu()
        return

    t0 = time.time()
    dev = torch.device("cuda")
    model_id = "Qwen/Qwen3-0.6B-Base"

    rows = I162._load_arn_rows_with_proverb(args.arn_csv)
    fit_idx, test_idx, split_meta = I156.build_strict_3story_disjoint_arn_split(rows)
    test_cats = np.array([rows[int(i)]["category"] for i in test_idx])

    # Fit-only wrong-query derangement (strictly inside 268 fit items; zero test text)
    fit_provs = [rows[int(i)]["proverb"] for i in fit_idx.tolist()]
    fit_qs = [rows[int(i)]["query"] for i in fit_idx.tolist()]
    fit_debias_perm = I162C.build_diff_proverb_derangement(fit_provs, fit_qs, seed=FIT_DEBIAS_SEED)
    fit_debias_perm_sha = hashlib.sha256(fit_debias_perm.tobytes()).hexdigest()

    # Exact test ARN swap derangement (162c seed=1622026) & SA swap derangement (seed=1622027)
    test_provs = [rows[int(i)]["proverb"] for i in test_idx.tolist()]
    test_qs = [rows[int(i)]["query"] for i in test_idx.tolist()]
    test_swap_perm = I162C.build_diff_proverb_derangement(test_provs, test_qs, seed=I162SW.ARN_SWAP_SEED)
    test_swap_perm_sha = hashlib.sha256(test_swap_perm.tobytes()).hexdigest()
    assert test_swap_perm_sha == I162SW.EXPECTED_ARN_SWAP_SHA

    sa_items = I159._load_storyanalogy_items(args.storyanalogy_json)
    sa_qs = [r["query"] for r in sa_items]
    sa_swap_perm = I162SW.build_sa_query_derangement(sa_qs, seed=I162SW.SA_SWAP_SEED)
    sa_swap_perm_sha = hashlib.sha256(sa_swap_perm.tobytes()).hexdigest()

    tok = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    pad_id = int(tok.pad_token_id)
    tok_A = tok.encode(" A", add_special_tokens=False)[-1]
    tok_B = tok.encode(" B", add_special_tokens=False)[-1]

    model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=torch.float32, trust_remote_code=True).to(dev)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    # NLL eval packs + guard + replay buffer (identical to Item 162c)
    s1 = I102.s1
    dt = dict(np.load(args.eval_donors_npz, allow_pickle=True))
    t153_npz = dict(np.load(args.item153_targets_npz, allow_pickle=True))
    d_m_eval = dict(np.load(args.exp263_dir / "cache/targets_myth_epic_31b_gpa_gcca.npz", allow_pickle=True))
    d_c = dict(np.load(args.exp263_dir.parent / "exp258_code_lattice/targets_qwen600m_code_lattice_30_50_70.npz", allow_pickle=True))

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
    fl_conc_masks, _ = I102.c234._build_formal_logic_conclusion_slices(fl295_seqs, fl295_pts, tok)
    fl_slices = {
        "all_tokens": [np.ones(max(0, (len(sq) - 1) - int(pt[0])), dtype=bool) for sq, pt in zip(fl295_seqs, fl295_pts)],
        "conclusion_tokens": fl_conc_masks["conclusion_tokens"],
    }
    bn_rows = [json.loads(l) for l in open(args.exp263_dir / "cache/brand_new_myths.jsonl") if l.strip()]
    bn_seqs = [tok.encode(r["text"], add_special_tokens=False) for r in bn_rows]
    bn_slices = {"all_tokens": [np.ones(len(s) - 1, dtype=bool) for s in bn_seqs]}
    ev_cf, ev_co = d_c["ev_ids_flat"], d_c["ev_ids_off"]
    code_seqs = [ev_cf[int(ev_co[i]) : int(ev_co[i + 1])].astype(np.int64).tolist() for i in range(len(ev_co) - 1)]
    code_slices = {"all_tokens": [np.ones(len(s) - 1, dtype=bool) for s in code_seqs]}
    guard_tuple = s1.capture_unwrapped_guard_logits(model, wm234_seqs, pad_id, dev)
    replay_seqs, prompt_lens, _train_pass_idx, replay_meta = I148B._build_or_load_replay_buffer(model, tok, t153_npz, args.replay_buffer_npz, dev)

    def _nll_fn():
        return {
            "wm234": I102.eval_nll_slices_fp32(model, wm234_seqs, wm234_pts, wm234_slices, pad_id, dev, 4)["slices"]["all_tokens"]["nll_cv2"],
            "fl_conc": I102.eval_nll_slices_fp32(model, fl295_seqs, fl295_pts, fl_slices, pad_id, dev, 4)["slices"]["conclusion_tokens"]["nll_cv2"],
            "brand_new": I102.eval_nll_slices_fp32(model, bn_seqs, None, bn_slices, pad_id, dev, 4)["slices"]["all_tokens"]["nll_cv2"],
            "code_eval": I102.eval_nll_slices_fp32(model, code_seqs, None, code_slices, pad_id, dev, 4)["slices"]["all_tokens"]["nll_cv2"],
        }

    def _mk_s_pair(r: dict, anchor_override: str | None = None):
        anc = anchor_override if anchor_override is not None else r["query"]
        p_ab = "\n" + SBC.R2_PROMPT_TEMPLATE.format(anchor=anc, cand_a=r["analogy"], cand_b=r["distractor"])
        p_ba = "\n" + SBC.R2_PROMPT_TEMPLATE.format(anchor=anc, cand_a=r["distractor"], cand_b=r["analogy"])
        return (SBC._encode_native(tok, p_ab), SBC._encode_native(tok, p_ba))

    fit_normal_pairs = [_mk_s_pair(rows[int(i)]) for i in fit_idx.tolist()]
    fit_swapped_pairs = [_mk_s_pair(rows[int(fit_idx[k])], anchor_override=fit_qs[int(fit_debias_perm[k])]) for k in range(len(fit_idx))]
    test_pairs = [_mk_s_pair(rows[int(i)]) for i in test_idx.tolist()]
    test_swap_pairs = [_mk_s_pair(rows[int(test_idx[k])], anchor_override=test_qs[int(test_swap_perm[k])]) for k in range(len(test_idx))]
    sa_pairs = [_mk_s_pair(r) for r in sa_items]
    sa_swap_pairs = [_mk_s_pair(sa_items[k], anchor_override=sa_qs[int(sa_swap_perm[k])]) for k in range(len(sa_items))]
    p108d_pairs, is_adv_108d = I157._load_108d_prompts_native(args.manifest_108d_json, args.aft_json, tok, nl_prefix=True)
    is_adv_108d = np.asarray(is_adv_108d, dtype=bool)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "adapters").mkdir(parents=True, exist_ok=True)

    base_nll = _nll_fn()
    d162 = np.load(args.npz_162, allow_pickle=True)
    d162c = np.load(args.npz_162c, allow_pickle=True)

    def _with_loaded_adapter(state: dict, label: str, fn):
        wrappers = s1.attach_lora_wrappers(model, rank=16)
        try:
            b_scales = s1.load_adapter_into_wrappers(wrappers, state, dev)
            tg = s1.verify_lora_toggle_guard(model, wrappers, b_scales, guard_tuple, dev, label=label)
            for wtag, _, _, _, w in wrappers:
                w.scale = b_scales[wtag]
                w.enabled = True
            out = fn()
        finally:
            s1.detach_lora_wrappers(wrappers)
        return out, tg

    norm_arn_ab, norm_arn_ba, swap_arn_ab, swap_arn_ba = [], [], [], []
    norm_sa_ab, norm_sa_ba, swap_sa_ab, swap_sa_ba = [], [], [], []
    h108_ab, h108_ba = [], []
    nll_deltas = {k: [] for k in base_nll}
    seed_diags, toggle_guards = [], []

    arm_tag = str(args.arm_tag).strip()
    w_norm = float(args.normal_weight)
    w_swap = round(1.0 - w_norm, 6)

    for sd in SEEDS:
        apath = args.out_dir / "adapters" / f"162_qwen06b_{arm_tag}_s{sd}.pt"
        if apath.exists():
            print(f"[{arm_tag.upper()}] Resuming existing adapter {apath.name}", flush=True)
            ck = torch.load(apath, map_location="cpu", weights_only=False)
            st = ck["adapter_state"] if (isinstance(ck, dict) and "adapter_state" in ck) else ck
            dg = dict(ck["diag"]) if (isinstance(ck, dict) and "diag" in ck) else {"seed": sd, "resumed": True}
        else:
            print(f"[{arm_tag.upper()}] Training seed {sd} (402 steps, w_norm={w_norm:.2f} / w_swap={w_swap:.2f}, 4 normal + 4 wrong-query 0.5/0.5 + 4 replay KL)...", flush=True)
            st, dg = _train_gold_debiased_one_seed(
                model, fit_normal_pairs, fit_swapped_pairs, tok_A, tok_B,
                replay_seqs, prompt_lens, pad_id, dev, sd, normal_weight=w_norm,
            )
            torch.save({"adapter_state": st, "diag": dg}, apath)
        dg["adapter_sha256"] = _sha256_file(apath)
        seed_diags.append(dg)

        def _eval_all():
            return {
                "arn": I162._score_pairs_exact_b1_with_orders(model, test_pairs, tok_A, tok_B, dev, use_bf16=False),
                "arn_swap": I162._score_pairs_exact_b1_with_orders(model, test_swap_pairs, tok_A, tok_B, dev, use_bf16=False),
                "sa": I162._score_pairs_exact_b1_with_orders(model, sa_pairs, tok_A, tok_B, dev, use_bf16=False),
                "sa_swap": I162._score_pairs_exact_b1_with_orders(model, sa_swap_pairs, tok_A, tok_B, dev, use_bf16=False),
                "h108": I162._score_pairs_exact_b1_with_orders(model, p108d_pairs, tok_A, tok_B, dev, use_bf16=False),
                "nll": _nll_fn(),
            }
        ev, tg = _with_loaded_adapter(st, f"162_{arm_tag}:s{sd}", _eval_all)
        off_diff = float(tg.get("off_max_diff", tg.get("all_off_max_abs_diff_vs_unwrapped_fp32", 0.0)))
        tg_pass = bool(tg.get("passed", off_diff <= 1e-6))
        assert tg_pass, f"Toggle guard failed on {arm_tag} s{sd}: {tg}"
        toggle_guards.append({"seed": sd, "off_max_diff": off_diff, "passed": True})

        norm_arn_ab.append(ev["arn"]["diff_ab"]); norm_arn_ba.append(ev["arn"]["diff_ba"])
        swap_arn_ab.append(ev["arn_swap"]["diff_ab"]); swap_arn_ba.append(ev["arn_swap"]["diff_ba"])
        norm_sa_ab.append(ev["sa"]["diff_ab"]); norm_sa_ba.append(ev["sa"]["diff_ba"])
        swap_sa_ab.append(ev["sa_swap"]["diff_ab"]); swap_sa_ba.append(ev["sa_swap"]["diff_ba"])
        h108_ab.append(ev["h108"]["diff_ab"]); h108_ba.append(ev["h108"]["diff_ba"])
        for k in base_nll:
            nll_deltas[k].append(float(ev["nll"][k] - base_nll[k]))
        print(
            f"  [{arm_tag.upper()} s{sd}] ARN right={ev['arn']['hit'].mean():.4f} wrong={ev['arn_swap']['hit'].mean():.4f} "
            f"| SA right={ev['sa']['hit'].mean():.4f} wrong={ev['sa_swap']['hit'].mean():.4f} "
            f"| 108d={ev['h108']['hit'].mean():.4f}/{ev['h108']['hit'][is_adv_108d].mean():.4f}",
            flush=True,
        )

    nab, nba = np.stack(norm_arn_ab), np.stack(norm_arn_ba)
    sab, sba = np.stack(swap_arn_ab), np.stack(swap_arn_ba)
    sa_nab, sa_nba = np.stack(norm_sa_ab), np.stack(norm_sa_ba)
    sa_sab, sa_sba = np.stack(swap_sa_ab), np.stack(swap_sa_ba)
    h_ab, h_ba = np.stack(h108_ab), np.stack(h108_ba)

    gd_arn = I162SW.summarize_right_vs_wrong_arn(nab, nba, sab, sba, test_cats, arm_tag, is_trained=True)
    gold_arn = I162SW.summarize_right_vs_wrong_arn(
        d162["gold__arn_diff_ab"], d162["gold__arn_diff_ba"],
        d162c["anchor_swap__gold_diff_ab"], d162c["anchor_swap__gold_diff_ba"],
        test_cats, "gold_ref", is_trained=True,
    )
    gd_sa = I162SW.summarize_right_vs_wrong_sa(sa_nab, sa_nba, sa_sab, sa_sba, arm_tag)

    # Contrasts: arm vs untouched & vs gold (and vs gold_debiased if provided)
    gd_sa_hit = (0.5 * (sa_nab - sa_nba) > 0.0).mean(axis=0)
    unt_sa_hit = (0.5 * (d162["untouched__sa_diff_ab"] - d162["untouched__sa_diff_ba"]) > 0.0).astype(np.float64)
    gold_sa_hit = (0.5 * (d162["gold__sa_diff_ab"] - d162["gold__sa_diff_ba"]) > 0.0).mean(axis=0)

    gd_h108_hit = (0.5 * (h_ab - h_ba) > 0.0).mean(axis=0)
    unt_h108_hit = (0.5 * (d162["untouched__h108_diff_ab"] - d162["untouched__h108_diff_ba"]) > 0.0).astype(np.float64)
    gold_h108_hit = (0.5 * (d162["gold__h108_diff_ab"] - d162["gold__h108_diff_ba"]) > 0.0).mean(axis=0)

    gd_rmw_item = (0.5 * (nab - nba) > 0.0).mean(axis=0) - (0.5 * (sab - sba) > 0.0).mean(axis=0)
    gold_rmw_item = (0.5 * (d162["gold__arn_diff_ab"] - d162["gold__arn_diff_ba"]) > 0.0).mean(axis=0) - (0.5 * (d162c["anchor_swap__gold_diff_ab"] - d162c["anchor_swap__gold_diff_ba"]) > 0.0).mean(axis=0)

    verdict = classify_gold_debiased_reading(gd_arn)

    out_npz = args.out_dir / f"item162_{arm_tag}_qwen06b_per_item_orders_local.npz"
    npz_payload = {
        "seeds": np.array(SEEDS, dtype=np.int32),
        "test_idx": test_idx.astype(np.int32),
        "test_cats": test_cats,
        "fit_debias_perm": fit_debias_perm,
        "test_swap_perm": test_swap_perm,
        "sa_swap_perm": sa_swap_perm,
        f"{arm_tag}__arn_diff_ab": nab.astype(np.float32),
        f"{arm_tag}__arn_diff_ba": nba.astype(np.float32),
        f"{arm_tag}__arn_swap_diff_ab": sab.astype(np.float32),
        f"{arm_tag}__arn_swap_diff_ba": sba.astype(np.float32),
        f"{arm_tag}__sa_diff_ab": sa_nab.astype(np.float32),
        f"{arm_tag}__sa_diff_ba": sa_nba.astype(np.float32),
        f"{arm_tag}__sa_swap_diff_ab": sa_sab.astype(np.float32),
        f"{arm_tag}__sa_swap_diff_ba": sa_sba.astype(np.float32),
        f"{arm_tag}__h108_diff_ab": h_ab.astype(np.float32),
        f"{arm_tag}__h108_diff_ba": h_ba.astype(np.float32),
    }
    np.savez_compressed(out_npz, **npz_payload)
    out_npz_sha = _sha256_file(out_npz)

    # Optional comparison vs gold_debiased (w=0.5/0.5) & Section 2 TF-IDF cue split
    vs_gd_block = None
    cue_split_block = None
    if args.npz_gold_debiased is not None and args.npz_gold_debiased.exists():
        dgd = np.load(args.npz_gold_debiased, allow_pickle=True)
        gd_ref_arn = I162SW.summarize_right_vs_wrong_arn(
            dgd["gold_debiased__arn_diff_ab"], dgd["gold_debiased__arn_diff_ba"],
            dgd["gold_debiased__arn_swap_diff_ab"], dgd["gold_debiased__arn_swap_diff_ba"],
            test_cats, "gold_debiased_ref", is_trained=True,
        )
        gd_ref_rmw = (0.5 * (dgd["gold_debiased__arn_diff_ab"] - dgd["gold_debiased__arn_diff_ba"]) > 0.0).mean(axis=0) - (0.5 * (dgd["gold_debiased__arn_swap_diff_ab"] - dgd["gold_debiased__arn_swap_diff_ba"]) > 0.0).mean(axis=0)
        gd_ref_sa = (0.5 * (dgd["gold_debiased__sa_diff_ab"] - dgd["gold_debiased__sa_diff_ba"]) > 0.0).mean(axis=0)
        gd_ref_h108 = (0.5 * (dgd["gold_debiased__h108_diff_ab"] - dgd["gold_debiased__h108_diff_ba"]) > 0.0).mean(axis=0)
        vs_gd_block = {
            "gold_debiased_npz_sha256": _sha256_file(args.npz_gold_debiased),
            "arn_gold_debiased_reference": gd_ref_arn,
            "vs_gold_debiased_rmw_far_vs_near": S0._paired_boot_diff_ci(
                gd_rmw_item[test_cats == "far_vs_near"], gd_ref_rmw[test_cats == "far_vs_near"], _det_seed(f"{arm_tag}|vgd|rmw|fvn")
            ),
            "vs_gold_debiased_rmw_far_vs_far": S0._paired_boot_diff_ci(
                gd_rmw_item[test_cats == "far_vs_far"], gd_ref_rmw[test_cats == "far_vs_far"], _det_seed(f"{arm_tag}|vgd|rmw|fvf")
            ),
            "vs_gold_debiased_sa_right": S0._paired_boot_diff_ci(gd_sa_hit, gd_ref_sa, _det_seed(f"{arm_tag}|vgd|sa")),
            "vs_gold_debiased_108d_all": S0._paired_boot_diff_ci(gd_h108_hit, gd_ref_h108, _det_seed(f"{arm_tag}|vgd|108all")),
            "vs_gold_debiased_108d_adv": S0._paired_boot_diff_ci(gd_h108_hit[is_adv_108d], gd_ref_h108[is_adv_108d], _det_seed(f"{arm_tag}|vgd|108adv")),
            "gold_debiased_ref_sa_right": round(float(gd_ref_sa.mean()), 5),
            "gold_debiased_ref_108d_all_adv": [round(float(gd_ref_h108.mean()), 5), round(float(gd_ref_h108[is_adv_108d].mean()), 5)],
        }
        if args.npz_swap is not None and args.npz_swap.exists():
            cs_rep = CUESPLIT.compute_cue_split_report(
                arn_csv=args.arn_csv,
                npz_162=args.npz_162,
                npz_swap=args.npz_swap,
                npz_gd=args.npz_gold_debiased,
                extra_arm_name=arm_tag,
                extra_arm_npz=out_npz,
                n_boot=10000,
            )
            cue_split_block = {
                "locked_reading_section2_cue_split": cs_rep["locked_readings_point2"][arm_tag],
                "cue_split_tables": cs_rep["cue_split_tables"],
                "wrong_query_mean_pA_per_partition": cs_rep["wrong_query_mean_pA_per_partition"][arm_tag],
            }

    rep = {
        "status": "COMPLETE",
        "exploratory_only": True,
        "author_approved_training": (
            "Referee Note 2026-12-01 20:15 PT Point 3 (pasted by user)"
            if arm_tag == "gold_debiased_w3"
            else "Referee Note 2026-12-01 19:10 PT Point 1 (pasted by user)"
        ),
        "item": f"Item 162 New Arm {arm_tag} on Qwen3-0.6B-Base (5 seeds, fp32, \\n prefix, normal_weight={w_norm:.2f} / wrong_weight={w_swap:.2f})",
        "arm_tag": arm_tag,
        "model_hf_id": model_id,
        "precision": "float32",
        "newline_prefix": True,
        "seeds": list(SEEDS),
        "zero_arn_or_storyanalogy_text_stored": True,
        "step_mixing_and_departures_disclosure": {
            "n_steps": 402,
            "n_epochs_each_half": N_EPOCHS,
            "normal_weight": w_norm,
            "wrong_query_weight": w_swap,
            "per_step_task_mix": f"4 normal gold instances (p=1/0) + 4 wrong-query instances (p=0.5/0.5), weighted {w_norm:.2f} / {w_swap:.2f}",
            "per_step_replay_kl": "4 unpadded replay sequences at BETA_KL=1.0",
            "fit_debias_derangement_seed": FIT_DEBIAS_SEED,
            "fit_debias_derangement_sha256": fit_debias_perm_sha,
            "fit_debias_verified": "268/268 different proverb & different query strictly inside 268 fit items (zero test text)",
            "departure_from_gold_debiased": (
                "NONE except normal_weight=0.25 and wrong_query_weight=0.75 (vs 0.50/0.50 in gold_debiased); exact same 4+4 instances/step, 402 steps, RNG seeds, LR=1.5e-4, warmup=32, LoRA r=16 blocks 2..27, BETA_KL=1.0, fp32, newline prefix."
                if arm_tag == "gold_debiased_w3"
                else "8 task instances/step (4 normal + 4 wrong-query 0.5/0.5) vs 4 normal-only in I162 gold."
            ),
        },
        "test_swap_perm_sha256": test_swap_perm_sha,
        "sa_swap_perm_sha256": sa_swap_perm_sha,
        "locked_reading_point1": verdict,
        "headline_arn": {
            "far_vs_near_right_minus_wrong": gd_arn["headline_right_minus_wrong_far_vs_near"],
            "far_vs_far_right_minus_wrong": gd_arn["headline_right_minus_wrong_far_vs_far"],
            "vs_gold_rmw_far_vs_near": S0._paired_boot_diff_ci(
                gd_rmw_item[test_cats == "far_vs_near"], gold_rmw_item[test_cats == "far_vs_near"], _det_seed(f"{arm_tag}|vgold|rmw|fvn")
            ),
            "vs_gold_rmw_far_vs_far": S0._paired_boot_diff_ci(
                gd_rmw_item[test_cats == "far_vs_far"], gold_rmw_item[test_cats == "far_vs_far"], _det_seed(f"{arm_tag}|vgold|rmw|fvf")
            ),
        },
        f"arn_{arm_tag}": gd_arn,
        "arn_gold_reference": gold_arn,
        "comparison_vs_gold_debiased": vs_gd_block,
        "section2_tfidf_cue_split": cue_split_block,
        "storyanalogy_360": {
            f"{arm_tag}_right_vs_wrong": gd_sa,
            f"{arm_tag}_vs_untouched_right": S0._paired_boot_diff_ci(gd_sa_hit, unt_sa_hit, _det_seed(f"{arm_tag}|sa|base")),
            f"{arm_tag}_vs_gold_right": S0._paired_boot_diff_ci(gd_sa_hit, gold_sa_hit, _det_seed(f"{arm_tag}|sa|gold")),
            "gold_ref_right_acc": round(float(gold_sa_hit.mean()), 5),
            "untouched_ref_right_acc": round(float(unt_sa_hit.mean()), 5),
        },
        "item108d_600": {
            "all_acc": round(float(gd_h108_hit.mean()), 5),
            "all_vs_untouched": S0._paired_boot_diff_ci(gd_h108_hit, unt_h108_hit, _det_seed(f"{arm_tag}|108all|base")),
            "all_vs_gold": S0._paired_boot_diff_ci(gd_h108_hit, gold_h108_hit, _det_seed(f"{arm_tag}|108all|gold")),
            "adv_acc": round(float(gd_h108_hit[is_adv_108d].mean()), 5),
            "adv_vs_untouched": S0._paired_boot_diff_ci(gd_h108_hit[is_adv_108d], unt_h108_hit[is_adv_108d], _det_seed(f"{arm_tag}|108adv|base")),
            "adv_vs_gold": S0._paired_boot_diff_ci(gd_h108_hit[is_adv_108d], gold_h108_hit[is_adv_108d], _det_seed(f"{arm_tag}|108adv|gold")),
            "gold_ref_all_adv": [round(float(gold_h108_hit.mean()), 5), round(float(gold_h108_hit[is_adv_108d].mean()), 5)],
            "untouched_ref_all_adv": [round(float(unt_h108_hit.mean()), 5), round(float(unt_h108_hit[is_adv_108d].mean()), 5)],
        },
        "nll_deltas_vs_base": {
            k: {
                "mean": round(float(np.mean(vs)), 6),
                "sd": round(float(np.std(vs, ddof=1)), 6),
                "values": [round(float(x), 6) for x in vs],
            }
            for k, vs in nll_deltas.items()
        },
        "toggle_guards": toggle_guards,
        "seed_diagnostics": seed_diags,
        "replay_buffer_meta": replay_meta,
        "saved_npz_name": out_npz.name,
        "saved_npz_sha256": out_npz_sha,
        "script_sha256": _sha256_file(Path(__file__).resolve()),
        "elapsed_sec": round(time.time() - t0, 1),
    }

    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
        print(f"[{arm_tag.upper()}] WROTE {args.out_json} sha256={_sha256_file(args.out_json)[:12]}", flush=True)
    print(f"[{arm_tag.upper()}] ALL_DONE reading='{verdict['locked_reading']}' elapsed_s={rep['elapsed_sec']}", flush=True)


if __name__ == "__main__":
    main()
