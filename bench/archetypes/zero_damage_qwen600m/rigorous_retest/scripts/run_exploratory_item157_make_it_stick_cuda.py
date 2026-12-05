#!/usr/bin/env python3
"""
Exploratory Item 157 (Working-Out Transplant Step 3 — Make It Stick, Donor Unplugged at Test; 2026-11-30 22:57 PT
& Referee Note A.3 23:29 PT) — Closed-Form Sequential `W_down` Imprint (`3a`) & Targeted Candidate-Token Training
with KL Anchor (`3b`) on Base Models (`gemma-4-E4B` base, `Qwen3-0.6B-Base`).

STATUS: EXPLORATORY_UNREGISTERED (Guess to test; TRAINING APPROVED BY THE AUTHOR FOR `3b` ARMS ONLY; pre-committed
BEFORE running; zero ARN/StoryAnalogy/folktale text stored in repo/JSON/logs; stdout emits allow-listed
`[ITEM157 ...]` and `[TOGGLE_GUARD ...]` lines only).
ATTRIBUTION: Sequential `W_down` ridge imprint & whitened Procrustes inspired by "Plato's Imprint" (Vernij, Divergent
Labs, MIT licence, github.com/divergentlabsxyz/platos-imprint).

IRON RULE & REFEREE A.3 STRICT SPLIT:
  - Uses ONLY the strict 3-story-disjoint ARN split (`build_strict_3story_disjoint_arn_split` from Item 156:
    `268` fit items / `596` strictly 3-story-disjoint held-out test items / `231` dropped cross-cut items).
    Asserts ZERO overlap of `query_narrative`, `first_choice`, `second_choice`, or `proverb` between fit and test.
  - `StoryAnalogy` (360) and `Item 108d` folktale triplets (600) are NEVER used for fitting, editing, or training.
  - Edits and aligns ONLY at candidate (option-block) tokens inside the comparison band; NEVER touches tail tokens
    or final position.

Exact Specification:
  - Donor: `gemma4_31b_base` (`google/gemma-4-31B`, base).
  - Recipients: `gemma4_e4b_base` (`google/gemma-4-E4B` base, same tokenizer), then `qwen3_06b_base` (`Qwen/Qwen3-0.6B-Base`).
  - 3a. Closed-form sequential `W_down` imprint across comparison band (`lambda in {0.5, 2.0, 5.0, 20.0}`),
        background keys from 600 ordinary public training passages; controls: `shuffled_donor_imprint` and
        `single_layer_imprint`.
  - 3b. Targeted training (`TRAINING APPROVED FOR THESE ARMS ONLY`): Item 102 alignment loss read at candidate
        tokens in the comparison band on the fit prompts (NOT clause ends of ordinary passages), LoRA rank-16
        restricted strictly to layers `L2..L_band_end`, plus Item 148 KL anchor (`beta=1.0`) on ordinary passages;
        `x4`-equivalent (240 steps, warmup 32), seeds `101..103`, with matched shuffled-donor twin.
  - Measures: fit ARN (memorisation diagnostic), held-out 3-story-disjoint ARN (4 partitions, total, slope),
    StoryAnalogy (360), Item 108d folktales (600: all/adv/aln), and next-word `cv2` NLL damage on `wm234`/`wm380`,
    `fl295` conclusion, and `brand_new`.
  - Reading rule: `"skill transferred"` ONLY IF held-out ARN total AND at least one of StoryAnalogy or 108d rise
    above untouched AND above shuffled control with 10k paired item-boot 95% CIs > 0; gain on fit items only ->
    `"items memorised"`; else `"no transfer shown"`.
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
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoTokenizer

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import extract_partb_108_109_110_111_113b_cuda as PB
import run_exploratory_item142_stageBC_cuda as SBC
import run_exploratory_item150_anchor_swap_comparison_stage_cuda as I150
import run_exploratory_item156_working_out_relay_cuda as I156

PARTITIONS = I156.PARTITIONS
K4_LABEL_ORDER_162B = ("A", "B", "B", "A")
LAMBDAS = (0.5, 2.0, 5.0, 20.0)
SEEDS_3B = (101, 102, 103)
STEPS_3B = 240
WARMUP_3B = 32
JPL_WEIGHT = 0.40
KL_BETA = 1.0


def _det_seed(tag: str) -> int:
    return int(zlib.crc32(tag.encode("utf-8")) & 0x7FFFFFFF)


def _det_seed_162b(tag: str) -> int:
    """Bit-for-bit identical seed function to Item 162 arm b (`_det_seed`)."""
    return int(hashlib.sha256(tag.encode()).hexdigest()[:8], 16) % (2**31 - 1)


def _select_fit_k4_examples_162b(rows: list[dict], fit_idx: np.ndarray, target_row_idx: int) -> list[dict]:
    """Bit-for-bit identical to Item 162 arm b `_select_fit_k4_examples_for_item`:
    4 balanced non-alternating (A, B, B, A) solved examples (1 per partition) for `target_row_idx`
    drawn strictly from OTHER fit items of different proverbs and disjoint stories."""
    tr = rows[target_row_idx]
    forb_prov = tr["proverb"].strip().lower()
    forb_stories = {tr["query"].strip(), tr["analogy"].strip(), tr["distractor"].strip()}
    rng = np.random.default_rng(_det_seed_162b(f"162|k4fit|{target_row_idx}"))
    by_p = {p: [] for p in PARTITIONS}
    for i in fit_idx.tolist():
        if i == target_row_idx:
            continue
        r = rows[int(i)]
        if r["proverb"].strip().lower() == forb_prov:
            continue
        if any(r[k].strip() in forb_stories for k in ("query", "analogy", "distractor")):
            continue
        by_p[r["category"]].append(int(i))
    chosen, used_p = [], set()
    for part, ans_l in zip(PARTITIONS, K4_LABEL_ORDER_162B):
        cands = sorted(by_p[part])
        rng.shuffle(cands)
        pick = next((idx for idx in cands if rows[idx]["proverb"].strip().lower() not in used_p), None)
        assert pick is not None, f"No disjoint k=4 fit example for row {target_row_idx} part {part}"
        r = rows[pick]
        used_p.add(r["proverb"].strip().lower())
        ca, cb = (r["analogy"], r["distractor"]) if ans_l == "A" else (r["distractor"], r["analogy"])
        chosen.append({"row_idx": int(pick), "ans": ans_l, "query": r["query"], "cand_a": ca, "cand_b": cb})
    assert tuple(e["ans"] for e in chosen) == K4_LABEL_ORDER_162B
    return chosen


def _format_fewshot_example_162b(anchor: str, cand_a: str, cand_b: str, ans_letter: str) -> str:
    return SBC.R2_PROMPT_TEMPLATE.format(anchor=anchor, cand_a=cand_a, cand_b=cand_b) + f" {ans_letter}\n\n"


def _load_108d_prompts_native(manifest_json: Path, aft_json: Path, tok, nl_prefix: bool) -> tuple[list, np.ndarray]:
    man = json.loads(manifest_json.read_text(encoding="utf-8"))
    aft = json.loads(aft_json.read_text(encoding="utf-8"))
    aft_idx2txt = {int(r["aft_idx"]): str(r["text"]) for r in aft if "aft_idx" in r}
    aft480 = [str(r["text"]) for r in aft if bool(r.get("included", True))]
    id2txt = {str(r.get("id", r.get("idx", i))): str(r["text"]) for i, r in enumerate(aft)}
    for i, r in enumerate(aft):
        id2txt[str(i)] = str(r["text"])
    triplets = man["triplets"] if isinstance(man, dict) and "triplets" in man else man
    pairs, is_adv = [], []
    for t in triplets:
        if "q_aft_idx" in t and "m_aft_idx" in t and "d_aft_idx" in t:
            a_txt = aft_idx2txt[int(t["q_aft_idx"])]
            p_txt = aft_idx2txt[int(t["m_aft_idx"])]
            n_txt = aft_idx2txt[int(t["d_aft_idx"])]
            if "q_row480" in t and len(aft480) == 480:
                assert a_txt == aft480[int(t["q_row480"])]
                assert p_txt == aft480[int(t["m_row480"])]
                assert n_txt == aft480[int(t["d_row480"])]
        else:
            a_txt = t["anchor_text"] if "anchor_text" in t else id2txt[str(t["anchor_idx"])]
            p_txt = t["pos_text"] if "pos_text" in t else id2txt[str(t["pos_idx"])]
            n_txt = t["neg_text"] if "neg_text" in t else id2txt[str(t["neg_idx"])]
        p_ab = SBC.R2_PROMPT_TEMPLATE.format(anchor=a_txt, cand_a=p_txt, cand_b=n_txt)
        p_ba = SBC.R2_PROMPT_TEMPLATE.format(anchor=a_txt, cand_a=n_txt, cand_b=p_txt)
        if nl_prefix:
            p_ab, p_ba = "\n" + p_ab, "\n" + p_ba
        pairs.append((SBC._encode_native(tok, p_ab), SBC._encode_native(tok, p_ba)))
        is_adv.append(
            bool(t.get("lexically_adversarial", False))
            or bool(t.get("is_adversarial", False))
            or str(t.get("stratum", t.get("type", ""))).lower().startswith("lexically_adv")
        )
    assert len(pairs) == 600 and int(np.sum(is_adv)) > 0, f"Unexpected 108d load: n={len(pairs)} adv={int(np.sum(is_adv))}"
    return pairs, np.array(is_adv, dtype=bool)


@torch.no_grad()
def _eval_ab_b1_or_batched(model, pairs: list, tok_A: int, tok_B: int, pad_id: int, dev, batch_size: int) -> tuple[np.ndarray, np.ndarray]:
    return SBC._eval_ab_bf16(model, pairs, tok_A, tok_B, pad_id, dev, batch_size)


@torch.no_grad()
def _eval_ab_with_orders_bf16(model, pairs: list, tok_A: int, tok_B: int, pad_id: int, dev, batch_size: int) -> dict:
    """Identical forward passes to `SBC._eval_ab_bf16`, also returning `same_story` (same story chosen in
    both answer orders) and `same_story_correct` for Referee 2026-12-01 11:55 PT Section B reporting."""
    model.eval()
    flat = [x for ab, ba in pairs for x in (ab, ba)]
    diffs = np.empty(len(flat), dtype=np.float64)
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
        with torch.autocast("cuda", dtype=torch.bfloat16):
            lg = model(input_ids=inp, attention_mask=att, use_cache=False).logits
        for bi, (oi, lp) in enumerate(zip(idxs, lens)):
            diffs[oi] = float(lg[bi, lp, tok_A].float().item() - lg[bi, lp, tok_B].float().item())
        del inp, att, lg
    ab = diffs[0::2]
    ba = diffs[1::2]
    margins = 0.5 * (ab - ba)
    hits = (margins > 0.0).astype(np.float64)
    same_story = ((ab > 0.0) != (ba > 0.0)).astype(np.float64)
    same_story_correct = ((ab > 0.0) & (ba < 0.0)).astype(np.float64)
    per_prompt_hit = 0.5 * ((ab > 0.0).astype(np.float64) + (ba < 0.0).astype(np.float64))
    return {
        "margins": margins, "hits": hits, "diff_ab": ab, "diff_ba": ba,
        "same_story": same_story, "same_story_correct": same_story_correct,
        "per_prompt_hit": per_prompt_hit,
    }


def _summarize_section_D_157(ev_list: list[dict], test_cats: np.ndarray) -> dict:
    """Referee 2026-12-01 12:50 PT Section D: P(A), content-answered share, per-prompt accuracy,
    beside order-averaged score for total and every partition."""
    def _one(mask: np.ndarray) -> dict:
        pA_s = [float(0.5 * ((e["test_dab"][mask] > 0.0).mean() + (e["test_dba"][mask] > 0.0).mean())) for e in ev_list]
        ss_s = [float(e["test_ss"][mask].mean()) for e in ev_list]
        pph_s = [float(e["test_pph"][mask].mean()) for e in ev_list]
        oah_s = [float(e["test_h"][mask].mean()) for e in ev_list]
        return {
            "n": int(mask.sum()),
            "pA": round(float(np.mean(pA_s)), 5),
            "content_answered_share": round(float(np.mean(ss_s)), 5),
            "per_prompt_acc": round(float(np.mean(pph_s)), 5),
            "order_avg_acc": round(float(np.mean(oah_s)), 5),
        }
    out = {"total": _one(np.ones(len(test_cats), dtype=bool))}
    for p in PARTITIONS:
        out[p] = _one(test_cats == p)
    return out


def _summarize_content_answered_157(ev_list: list[dict], base_ev: dict | None, test_cats: np.ndarray, tag: str) -> dict:
    """Referee 2026-12-01 11:55 PT Section B: for far_vs_near and far_vs_far, report share answered by
    content (same story in both orders) and accuracy among content-answered items."""
    out = {}
    n_seeds = len(ev_list)
    for part in ("far_vs_near", "far_vs_far"):
        m = (test_cats == part)
        n_p = int(m.sum())
        ss_seeds = [e["test_ss"][m].astype(np.float64) for e in ev_list]
        sc_seeds = [e["test_sc"][m].astype(np.float64) for e in ev_list]
        ss_mean_item = np.mean(ss_seeds, axis=0)
        share_per_seed = [float(x.mean()) for x in ss_seeds]
        acc_per_seed = [float(c.sum() / d.sum()) if d.sum() > 0 else float("nan") for c, d in zip(sc_seeds, ss_seeds)]
        valid_acc = [x for x in acc_per_seed if not np.isnan(x)]
        item_c = np.sum(sc_seeds, axis=0)
        item_d = np.sum(ss_seeds, axis=0)
        tot_c, tot_d = int(item_c.sum()), int(item_d.sum())
        rng = np.random.default_rng(_det_seed(f"157|refB|{tag}|{part}|acc"))
        idx_b = rng.integers(0, n_p, size=(10000, n_p))
        den_b = item_d[idx_b].sum(axis=1)
        num_b = item_c[idx_b].sum(axis=1)
        ok_b = den_b > 0
        if ok_b.any():
            rat_b = num_b[ok_b] / den_b[ok_b]
            acc_ci = [round(float(np.quantile(rat_b, 0.025)), 5), round(float(np.quantile(rat_b, 0.975)), 5)]
        else:
            acc_ci = [None, None]
        rec = {
            "n_items": n_p,
            "content_answered_share": round(float(np.mean(share_per_seed)), 5),
            "content_answered_share_sd": round(float(np.std(share_per_seed, ddof=1)), 5) if n_seeds > 1 else 0.0,
            "mean_content_answered_count": round(float(tot_d / n_seeds), 2),
            "acc_among_content_answered_pooled": round(float(tot_c / tot_d), 5) if tot_d > 0 else None,
            "acc_among_content_answered_ci95": acc_ci,
            "acc_among_content_answered_seed_mean": round(float(np.mean(valid_acc)), 5) if valid_acc else None,
            "pooled_correct_over_content_answered": f"{tot_c}/{tot_d}",
        }
        if base_ev is not None:
            b_ss = base_ev["test_ss"][m].astype(np.float64)
            rec["content_answered_share_vs_base"] = I156._paired_boot_diff_ci(ss_mean_item, b_ss, _det_seed(f"157|refB|{tag}|{part}|cd_b"))
        out[part] = rec
    return out


@torch.no_grad()
def _capture_layer_inputs_and_outputs(model, layers, li: int, prompts: list[tuple[list[int], list[int]]], dev) -> tuple[np.ndarray, np.ndarray]:
    """Capture `mlp.down_proj` input `K` and post-layer residual `H` ONLY at candidate token positions (`B=1`)."""
    model.eval()
    ks, hs = [], []
    cap_k, cap_h = {}, {}
    hk_in = layers[li].mlp.down_proj.register_forward_pre_hook(lambda _m, inp: cap_k.__setitem__(0, inp[0].detach()))
    hk_out = layers[li].register_forward_hook(lambda _m, _i, out: cap_h.__setitem__(0, (out[0] if isinstance(out, tuple) else out).detach()))
    try:
        for ids, pos in prompts:
            cap_k.clear(); cap_h.clear()
            inp = torch.tensor([ids], dtype=torch.long, device=dev)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                PB._forward_hidden_only(model, inp, torch.ones_like(inp))
            pt = torch.tensor(pos, dtype=torch.long, device=dev)
            ks.append(cap_k[0][0, pt, :].to(torch.float32).cpu().numpy())
            hs.append(cap_h[0][0, pt, :].to(torch.float32).cpu().numpy())
            del inp
    finally:
        hk_in.remove()
        hk_out.remove()
    return np.concatenate(ks, axis=0), np.concatenate(hs, axis=0)


@torch.no_grad()
def _accumulate_bg_covariance(model, layers, li: int, bg_seqs: list[list[int]], dev) -> tuple[torch.Tensor, int]:
    """Accumulate `K_bg^T @ K_bg` on CUDA in float32 over 600 ordinary background training passages (`B=1`)."""
    model.eval()
    d_mlp = int(layers[li].mlp.down_proj.in_features)
    C_bg = torch.zeros((d_mlp, d_mlp), dtype=torch.float32, device=dev)
    n_tok = 0
    cap_k = {}
    hk_in = layers[li].mlp.down_proj.register_forward_pre_hook(lambda _m, inp: cap_k.__setitem__(0, inp[0].detach()))
    try:
        for sq in bg_seqs:
            cap_k.clear()
            inp = torch.tensor([sq], dtype=torch.long, device=dev)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                PB._forward_hidden_only(model, inp, torch.ones_like(inp))
            K = cap_k[0][0].float()  # [L, d_mlp]
            if K.shape[0] > 1:
                K = K[1:]  # exclude pos 0
            C_bg.addmm_(K.T, K)
            n_tok += int(K.shape[0])
            del inp, K
    finally:
        hk_in.remove()
    return C_bg / float(max(1, n_tok)), n_tok


def _solve_wdown_update_gpu(K_fit_np: np.ndarray, dY_np: np.ndarray, C_bg_norm: torch.Tensor, lam: float, dev) -> torch.Tensor:
    """Solve `(C_fit + lam * C_bg + eps * I) @ dW^T = R_fit` in float32 on GPU, returning `dW` of shape `[d_out, d_mlp]`."""
    K = torch.from_numpy(K_fit_np).to(device=dev, dtype=torch.float32)
    dY = torch.from_numpy(dY_np).to(device=dev, dtype=torch.float32)
    n_f = float(max(1, K.shape[0]))
    C_fit = (K.T @ K) / n_f
    R_fit = (K.T @ dY) / n_f
    A = C_fit + float(lam) * C_bg_norm
    tr_mean = float(torch.diagonal(A).mean().item())
    eps = 1e-4 * max(1e-6, tr_mean)
    A.diagonal().add_(eps)
    try:
        L = torch.linalg.cholesky(A)
        dW_T = torch.cholesky_solve(R_fit, L)
    except RuntimeError:
        dW_T = torch.linalg.solve(A + (1e-3 * max(1e-6, tr_mean)) * torch.eye(A.shape[0], device=dev), R_fit)
    return dW_T.T.contiguous()  # [d_model, d_mlp]


def _train_3b_one_seed(
    model,
    layers,
    d_model: int,
    fit_prompts: list[tuple[list[int], list[int]]],
    target_by_layer_prompt: dict[int, list[np.ndarray]],
    bg_seqs: list[list[int]],
    band_layers: list[int],
    seed: int,
    pad_id: int,
    dev,
    grad_ckpt: bool,
):
    """3b Targeted Training (APPROVED FOR THESE ARMS ONLY):
    - LoRA rank-16 strictly on layers `L2..L_band_end` (`self_attn.o_proj` & `mlp.down_proj`, NEVER upper layers!).
    - Item 102 alignment loss read ONLY at candidate tokens inside `band_layers` on fit prompts.
    - Item 148 KL anchor (`beta=1.0`) on ordinary background training passages (untouched adapter-off `no_grad`)."""
    t0 = time.time()
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    band_end = max(band_layers)
    d_out = int(target_by_layer_prompt[band_layers[0]][0].shape[1])

    for prm in model.parameters():
        prm.requires_grad_(False)
    wrappers, lora_params = [], []
    for li in range(2, band_end + 1):
        layer = layers[li]
        if hasattr(layer, "self_attn") and hasattr(layer.self_attn, "o_proj"):
            w = SBC.BF16ToggleLoRALinear(layer.self_attn.o_proj, r=16, alpha=16.0)
            layer.self_attn.o_proj = w
            wrappers.append((f"L{li}.self_attn.o_proj", layer.self_attn, "o_proj", w))
            lora_params.extend([w.lora_A, w.lora_B])
        if hasattr(layer, "mlp") and hasattr(layer.mlp, "down_proj"):
            w = SBC.BF16ToggleLoRALinear(layer.mlp.down_proj, r=16, alpha=16.0)
            layer.mlp.down_proj = w
            wrappers.append((f"L{li}.mlp.down_proj", layer.mlp, "down_proj", w))
            lora_params.extend([w.lora_A, w.lora_B])

    # Pre-warm frozen linear/MLP projection heads at band_layers on fit prompts (adapters OFF)
    jpl_mlps = {li: SBC.TransitionMLP(d_in=d_model, d_hid=512, d_out=d_out).to(dev) for li in band_layers}
    for _, _, _, w in wrappers:
        w.scale = 0.0
    pw_h = {li: [] for li in band_layers}
    pw_z = {li: [] for li in band_layers}
    cap = {}
    hks = [layers[li].register_forward_hook(lambda _m, _i, out, idx=li: cap.__setitem__(idx, (out[0] if isinstance(out, tuple) else out).detach())) for li in band_layers]
    model.eval()
    try:
        with torch.no_grad():
            for pi, (ids, pos) in enumerate(fit_prompts):
                cap.clear()
                inp = torch.tensor([ids], dtype=torch.long, device=dev)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    PB._forward_hidden_only(model, inp, torch.ones_like(inp))
                pt = torch.tensor(pos, dtype=torch.long, device=dev)
                for li in band_layers:
                    pw_h[li].append(cap[li][0, pt, :].float().cpu())
                    pw_z[li].append(torch.from_numpy(target_by_layer_prompt[li][pi]).float())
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
            l_pw = (1.0 - F.cosine_similarity(pr, Yz[ii], dim=-1).mean()) + F.mse_loss(F.normalize(pr, dim=-1), F.normalize(Yz[ii], dim=-1))
            pw_opt.zero_grad(); l_pw.backward(); pw_opt.step()
        jpl_mlps[li].eval()
        for prm in jpl_mlps[li].parameters():
            prm.requires_grad_(False)
        del Xh, Yz
    del pw_h, pw_z, pw_opt
    torch.cuda.empty_cache()

    for _, _, _, w in wrappers:
        w.scale = 1.0
    if grad_ckpt and hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable()
        if hasattr(model, "enable_input_require_grads") and not getattr(model, "_item157_input_req_grads", False):
            model.enable_input_require_grads()
            model._item157_input_req_grads = True

    class _StopAfterBand(Exception):
        pass

    opt = torch.optim.AdamW(lora_params, lr=1.5e-4, weight_decay=0.01, betas=(0.9, 0.95))
    rng = np.random.default_rng(seed)
    f_perm, f_cur = rng.permutation(len(fit_prompts)), 0
    b_perm, b_cur = rng.permutation(len(bg_seqs)), 0
    kl_step0 = jpl_final = kl_final = None

    try:
        model.train()
        for step in range(STEPS_3B):
            frac = step / max(1, STEPS_3B - 1)
            lr_mul = min(1.0, (step + 1) / float(WARMUP_3B)) * (0.15 + 0.85 * 0.5 * (1.0 + math.cos(math.pi * frac)))
            opt.param_groups[0]["lr"] = 1.5e-4 * lr_mul
            opt.zero_grad(set_to_none=True)

            # Sample 4 fit prompts (B=1 grad accum for zero pad bleed!) and 2 bg passages for KL anchor
            f_idxs = []
            for _ in range(4):
                if f_cur >= len(f_perm):
                    f_perm, f_cur = rng.permutation(len(fit_prompts)), 0
                f_idxs.append(int(f_perm[f_cur])); f_cur += 1
            b_idxs = []
            for _ in range(2):
                if b_cur >= len(b_perm):
                    b_perm, b_cur = rng.permutation(len(bg_seqs)), 0
                b_idxs.append(int(b_perm[b_cur])); b_cur += 1

            # 1) Candidate-token JPL alignment loss across 4 fit prompts (B=1 each, scaled by 1/4).
            # Early-stop right after `band_end`: identical forward/grad through L0..band_end and prevents
            # un-backpropped upper layers (L20..L41 on Gemma-4) from retaining ~24.6 MB/pass autograd graphs.
            jpl_sum = 0.0
            for pi in f_idxs:
                ids, pos = fit_prompts[pi]
                inp = torch.tensor([ids], dtype=torch.long, device=dev)
                pt = torch.tensor(pos, dtype=torch.long, device=dev)
                cap = {}

                def _make_hook(idx: int):
                    def _hk(_m, _i, out):
                        cap[idx] = out[0] if isinstance(out, tuple) else out
                        if idx == band_end:
                            raise _StopAfterBand()
                    return _hk

                hks = [layers[li].register_forward_hook(_make_hook(li)) for li in band_layers]
                try:
                    try:
                        with torch.autocast("cuda", dtype=torch.bfloat16):
                            PB._forward_hidden_only(model, inp, torch.ones_like(inp))
                    except _StopAfterBand:
                        pass
                    loss_p = inp.new_tensor(0.0, dtype=torch.float32)
                    for li in band_layers:
                        hs = cap[li][0, pt, :].float()
                        zs = torch.from_numpy(target_by_layer_prompt[li][pi]).to(device=dev, dtype=torch.float32)
                        pr = jpl_mlps[li](hs)
                        loss_p = loss_p + ((1.0 - F.cosine_similarity(pr, zs, dim=-1).mean()) + F.mse_loss(F.normalize(pr, dim=-1), F.normalize(zs, dim=-1))) / float(len(band_layers))
                    jpl_sum += float(loss_p.item()) / 4.0
                    ((JPL_WEIGHT / 4.0) * loss_p).backward()
                    del loss_p
                finally:
                    for hk in hks:
                        hk.remove()
                del inp, pt, cap

            # 2) Item 148 KL anchor (beta=1.0) on ordinary background passages (B=1 each, scaled by 1/2)
            kl_sum = 0.0
            for bi in b_idxs:
                sq = bg_seqs[bi]
                inp = torch.tensor([sq], dtype=torch.long, device=dev)
                for _, _, _, w in wrappers:
                    w.scale = 0.0
                with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                    b_lg = model(input_ids=inp, use_cache=False).logits[0, :-1].float()
                    b_lp = F.log_softmax(b_lg, dim=-1)
                    b_p = b_lp.exp()
                del b_lg
                for _, _, _, w in wrappers:
                    w.scale = 1.0
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    a_lg = model(input_ids=inp, use_cache=False).logits[0, :-1].float()
                a_lp = F.log_softmax(a_lg, dim=-1)
                kl_p = (b_p * (b_lp - a_lp)).sum(dim=-1).mean()
                kl_sum += float(kl_p.item()) / 2.0
                ((KL_BETA / 2.0) * kl_p).backward()
                del inp, b_lp, b_p, a_lg, a_lp, kl_p

            if step == 0:
                kl_step0 = kl_sum
                assert kl_step0 < 1e-4, f"Expected step-0 KL==0, got {kl_step0}"
            jpl_final, kl_final = jpl_sum, kl_sum
            torch.nn.utils.clip_grad_norm_(lora_params, 1.0)
            opt.step()

        if grad_ckpt and hasattr(model, "gradient_checkpointing_disable"):
            model.gradient_checkpointing_disable()
        model.eval()
        fro_sq = 0.0
        state = {}
        for tag, _, _, w in wrappers:
            with torch.no_grad():
                dw = ((w.lora_B @ w.lora_A) * w.scale).detach().float()
                fro_sq += float(torch.linalg.matrix_norm(dw).item() ** 2)
                state[tag] = {"lora_A": w.lora_A.detach().cpu().clone(), "lora_B": w.lora_B.detach().cpu().clone(), "scale": float(w.scale)}
        diag = {
            "seed": int(seed), "band_layers": band_layers, "lora_max_layer": int(band_end),
            "kl_step0": round(float(kl_step0), 6), "kl_final": round(float(kl_final), 6),
            "jpl_final": round(float(jpl_final), 6), "fro": round(math.sqrt(fro_sq), 5),
            "elapsed_sec": round(time.time() - t0, 1),
        }
        return wrappers, state, diag
    except Exception:
        SBC._detach_lora_layers(wrappers)
        raise
    finally:
        del jpl_mlps, opt
        gc.collect()
        torch.cuda.empty_cache()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--donor", type=str, default="gemma4_31b_base")
    ap.add_argument("--recipient", type=str, default="gemma4_e4b_base")
    ap.add_argument("--arn-csv", type=Path, required=True)
    ap.add_argument("--storyanalogy-json", type=Path, required=True)
    ap.add_argument("--manifest-108d-json", type=Path, required=True)
    ap.add_argument("--aft-json", type=Path, required=True)
    ap.add_argument("--bg-segs-json", type=Path, required=True, help="item153_4907_public_train_segs.json (600 bg passages)")
    ap.add_argument("--eval-donors-npz", type=Path, required=True)
    ap.add_argument("--brand-new-jsonl", type=Path, required=True)
    ap.add_argument("--item150-report-json", type=Path, default=None)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--out-json", type=Path, required=True)
    ap.add_argument("--newline-prefix-recipient", action="store_true")
    ap.add_argument("--grad-ckpt", action="store_true")
    ap.add_argument("--skip-3a", action="store_true", help="Author 09:40 PT stop: skip closed-form 3a imprint, run 3b only")
    ap.add_argument("--recipient-band-override", type=str, default=None, help="Comma-separated recipient layer indices (e.g. '14,15,16,17,18,19')")
    ap.add_argument("--donor-band-override", type=str, default=None, help="Comma-separated donor layer indices (e.g. '26,27,28,29,30' or Item 150b peak)")
    ap.add_argument("--donor-band-note", type=str, default="", help="Provenance note for donor band override")
    ap.add_argument("--include-fewshot-donor", action="store_true", help="Author 10:30 PT amendment: add fewshot_donor (Item 162 arm b k=4 prefix) and fewshot_donor_shuffled arms to part 3b")
    args = ap.parse_args()

    t0 = time.time()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    hf_token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    if not hf_token and Path("/root/.cache/huggingface/token").exists():
        hf_token = Path("/root/.cache/huggingface/token").read_text(encoding="utf-8").strip()

    rows_raw = []
    with args.arn_csv.open("r", encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            cat = I150.CAT_MAP[(r["analogy_level"].strip().lower(), r["distractor_similarity"].strip().lower())]
            c1, c2 = r["first_choice"].strip(), r["second_choice"].strip()
            a_txt, d_txt = (c1, c2) if int(r["correct_answer"]) == 1 else (c2, c1)
            rows_raw.append({"proverb": r["proverb"].strip(), "category": cat, "query": r["query_narrative"].strip(), "analogy": a_txt, "distractor": d_txt})
    assert len(rows_raw) == 1095
    fit_idx, test_idx, split_meta = I156.build_strict_3story_disjoint_arn_split(rows_raw, target_fit_frac=0.25)
    fit_cats = np.array([rows_raw[int(i)]["category"] for i in fit_idx])
    test_cats = np.array([rows_raw[int(i)]["category"] for i in test_idx])
    same_tok = (args.donor.startswith("gemma4_") and args.recipient.startswith("gemma4_"))
    print(f"[ITEM157] {args.donor} -> {args.recipient} | strict 3-story split: fit={len(fit_idx)} test={len(test_idx)}", flush=True)

    def _mk_arn_prompts(tok, idxs, nl_pref: bool):
        out = []
        for i in idxs:
            r = rows_raw[int(i)]
            for ca, cb in ((r["analogy"], r["distractor"]), (r["distractor"], r["analogy"])):
                ptxt, cs, ce = I156._make_prompt_with_spans(r["query"], ca, cb)
                out.append(I156._prepare_prompt_and_option_positions(tok, ptxt, cs, ce, exact_all_opt_tokens=same_tok, nl_prefix=nl_pref))
        return out

    # ---- STAGE 1: DONOR FIT CANDIDATE STATES ----
    d_repo = PB.MODEL_REGISTRY[args.donor]
    r_repo = PB.MODEL_REGISTRY[args.recipient]
    d_model, d_tok, d_rev = PB._load_model_bf16(d_repo, hf_token=hf_token)
    d_dev = next(d_model.parameters()).device
    d_layers, _ = PB._find_decoder_layers_and_embed(d_model)
    d_nl = len(d_layers)
    d_A = d_tok.encode("Answer: Option A", add_special_tokens=False)[-1]
    d_B = d_tok.encode("Answer: Option B", add_special_tokens=False)[-1]
    if args.donor_band_override:
        d_ov = sorted({int(x.strip()) for x in args.donor_band_override.split(",") if x.strip()})
        assert len(d_ov) >= 1 and 0 <= d_ov[0] and d_ov[-1] < d_nl, f"Invalid donor band override {d_ov} for d_nl={d_nl}"
        d_win_lo, d_win_hi = d_ov[0], d_ov[-1]
        d_win_src = "author_amendment_2026_12_01_0940_donor_override" + (f" ({args.donor_band_note})" if args.donor_band_note else "")
        d_needed = d_ov
    else:
        d_win_lo, d_win_hi, d_win_src = I156._load_window_from_item150(args.item150_report_json, args.donor, d_nl)
        d_needed = list(range(d_win_lo, d_win_hi + 1))
    d_fit_p = _mk_arn_prompts(d_tok, fit_idx, nl_pref=False)
    d_zero_opt_ids = [[ids[t] for t in pos] for ids, pos in d_fit_p]
    d_fit_st, d_fit_m_zero = I156._capture_candidate_states_and_score(d_model, d_layers, d_A, d_B, d_fit_p, d_needed, d_dev)

    d_fit_st_fs = None
    d_fs_opt_ids = None
    d_fit_diag = {
        "zero_shot_fit_arn_acc": round(float((0.5 * (d_fit_m_zero[0::2] - d_fit_m_zero[1::2]) > 0.0).mean()), 5),
        "zero_shot_fit_cd_rate": round(float(((d_fit_m_zero[0::2] > 0.0) & (d_fit_m_zero[1::2] < 0.0)).mean()), 5),
    }
    if args.include_fewshot_donor:
        assert same_tok, "Author 10:30 PT fewshot_donor requires identical donor/recipient tokenizers for option-block token-ID alignment!"
        d_fit_p_fs = []
        for i in fit_idx:
            r = rows_raw[int(i)]
            exs = _select_fit_k4_examples_162b(rows_raw, fit_idx, int(i))
            pref = "".join(_format_fewshot_example_162b(e["query"], e["cand_a"], e["cand_b"], e["ans"]) for e in exs)
            for ca, cb in ((r["analogy"], r["distractor"]), (r["distractor"], r["analogy"])):
                ptxt, cs, ce = I156._make_prompt_with_spans(r["query"], ca, cb)
                full_txt = pref + ptxt
                d_fit_p_fs.append(
                    I156._prepare_prompt_and_option_positions(
                        d_tok, full_txt, len(pref) + cs, len(pref) + ce, exact_all_opt_tokens=True, nl_prefix=False
                    )
                )
        d_fs_opt_ids = [[ids[t] for t in pos] for ids, pos in d_fit_p_fs]
        for pi in range(len(d_fit_p)):
            assert d_fs_opt_ids[pi] == d_zero_opt_ids[pi], (
                f"Option-block token-ID mismatch between few-shot and zero-shot donor at fit prompt {pi}: "
                f"len {len(d_fs_opt_ids[pi])} vs {len(d_zero_opt_ids[pi])}"
            )
        d_fit_st_fs, d_fit_m_fs = I156._capture_candidate_states_and_score(d_model, d_layers, d_A, d_B, d_fit_p_fs, d_needed, d_dev)
        d_fit_diag["fewshot_k4_fit_arn_acc"] = round(float((0.5 * (d_fit_m_fs[0::2] - d_fit_m_fs[1::2]) > 0.0).mean()), 5)
        d_fit_diag["fewshot_k4_fit_cd_rate"] = round(float(((d_fit_m_fs[0::2] > 0.0) & (d_fit_m_fs[1::2] < 0.0)).mean()), 5)
        d_fit_diag["fewshot_donor_vs_zero_donor_opt_token_id_match"] = f"{len(d_fit_p)}/{len(d_fit_p)}"
        print(
            f"[ITEM157] donor fit diag | zero_acc={d_fit_diag['zero_shot_fit_arn_acc']:.4f} cd={d_fit_diag['zero_shot_fit_cd_rate']:.4f} "
            f"| fewshot_k4_acc={d_fit_diag['fewshot_k4_fit_arn_acc']:.4f} cd={d_fit_diag['fewshot_k4_fit_cd_rate']:.4f} "
            f"| opt_tok_id_match={d_fit_diag['fewshot_donor_vs_zero_donor_opt_token_id_match']}",
            flush=True,
        )
    del d_model, d_layers, d_tok
    gc.collect()
    torch.cuda.empty_cache()

    # ---- STAGE 2: RECIPIENT SETUP, TARGET MAPS & BASELINE EVAL ----
    tok_ref = AutoTokenizer.from_pretrained(SBC.REF_TOKENIZER_ID, token=hf_token)
    r_model, r_tok, r_rev = PB._load_model_bf16(r_repo, hf_token=hf_token)
    r_dev = next(r_model.parameters()).device
    pad_id = int(r_tok.pad_token_id)
    r_layers, r_emb = PB._find_decoder_layers_and_embed(r_model)
    r_nl = len(r_layers)
    r_dmodel = int(r_emb.weight.shape[1])
    r_A = r_tok.encode("Answer: Option A", add_special_tokens=False)[-1]
    r_B = r_tok.encode("Answer: Option B", add_special_tokens=False)[-1]
    if args.recipient_band_override:
        r_band = sorted({int(x.strip()) for x in args.recipient_band_override.split(",") if x.strip()})
        assert len(r_band) >= 1 and 2 <= r_band[0] and r_band[-1] < r_nl, f"Invalid recipient band override {r_band} for r_nl={r_nl}"
        r_win_lo, r_win_hi = r_band[0], r_band[-1]
        r_win_src = "author_amendment_2026_12_01_0940_recipient_peak_override"
    else:
        r_win_lo, r_win_hi, r_win_src = I156._load_window_from_item150(args.item150_report_json, args.recipient, r_nl)
        # Use up to 8 contiguous layers centered inside comparison window for imprint & 3b
        r_band = I156._select_band_layers(r_win_lo, r_win_hi, min(8, r_win_hi - r_win_lo + 1), r_nl)
    if len(r_band) == 1:
        d_band = [d_needed[len(d_needed) // 2]]
    else:
        d_band = [d_needed[int(round((len(d_needed) - 1) * (j / float(len(r_band) - 1))))] for j in range(len(r_band))]
    print(f"[ITEM157] bands | donor={d_band} ({d_win_src}) -> recipient={r_band} ({r_win_src}) | LoRA=L2..L{max(r_band)} | skip_3a={args.skip_3a}", flush=True)

    r_fit_p = _mk_arn_prompts(r_tok, fit_idx, nl_pref=args.newline_prefix_recipient)
    r_test_p = _mk_arn_prompts(r_tok, test_idx, nl_pref=args.newline_prefix_recipient)
    fit_ab_pairs = [(r_fit_p[2 * k][0], r_fit_p[2 * k + 1][0]) for k in range(len(fit_idx))]
    test_ab_pairs = [(r_test_p[2 * k][0], r_test_p[2 * k + 1][0]) for k in range(len(test_idx))]
    sa_pairs = SBC._load_storyanalogy_native(args.storyanalogy_json, r_tok)
    p108d_pairs, is_adv_108d = _load_108d_prompts_native(args.manifest_108d_json, args.aft_json, r_tok, nl_prefix=args.newline_prefix_recipient)

    # Background 600 ordinary public passages (deterministic subset of 4,907)
    bg_raw = json.loads(args.bg_segs_json.read_text(encoding="utf-8"))
    if isinstance(bg_raw, dict) and "segs" in bg_raw:
        bg_pass_list = bg_raw["segs"]
    elif isinstance(bg_raw, dict) and "passages" in bg_raw:
        bg_pass_list = bg_raw["passages"]
    else:
        bg_pass_list = bg_raw
    assert len(bg_pass_list) >= 600, f"Unexpected bg_pass_list len={len(bg_pass_list)}"
    bg_rng = np.random.default_rng(157600)
    bg_pick = sorted(bg_rng.choice(len(bg_pass_list), size=min(600, len(bg_pass_list)), replace=False).tolist())
    bg_seqs = []
    for bi in bg_pick:
        item = bg_pass_list[bi]
        txt = "".join(item["segs"]) if isinstance(item, dict) and "segs" in item else ("".join(item) if isinstance(item, list) else str(item))
        sq = SBC._encode_native(r_tok, ("\n" + txt) if args.newline_prefix_recipient else txt)[:512]
        if len(sq) >= 8:
            bg_seqs.append(sq)
    assert len(bg_seqs) >= 590, f"Unexpected bg_seqs len={len(bg_seqs)}"

    # NLL eval corpora (`wm380`, `fl295`, `brand_new`)
    dt = np.load(args.eval_donors_npz, allow_pickle=True)
    wm_f, wm_o = dt["wm_ev_ids_flat"], dt["wm_ev_ids_off"]
    wm_seqs = [SBC._encode_native(r_tok, tok_ref.decode(wm_f[int(wm_o[i]) : int(wm_o[i + 1])].astype(np.int64)[:512].tolist()))[:512] for i in range(len(wm_o) - 1)]
    lg_f, lg_o = dt["lg_ev_ids_flat"], dt["lg_ev_ids_off"]
    fl_seqs = [SBC._encode_native(r_tok, tok_ref.decode(lg_f[int(lg_o[i]) : int(lg_o[i + 1])].astype(np.int64)[:512].tolist()))[:512] for i in range(len(lg_o) - 1)]
    bn_rows = [json.loads(l) for l in args.brand_new_jsonl.read_text(encoding="utf-8").splitlines() if l.strip()]
    bn_seqs = [SBC._encode_native(r_tok, r["text"])[:512] for r in bn_rows]

    eff_bs_ab, pg_ab = SBC._check_pad_guard(r_model, [p[0] for p in test_ab_pairs[:20]], pad_id, r_dev, 8)
    eff_bs_nll, pg_nll = SBC._check_pad_guard(r_model, wm_seqs[:20], pad_id, r_dev, 4)
    guard_seqs = wm_seqs[:4]
    ref_guard_logits = SBC._capture_guard_logits(r_model, guard_seqs, r_dev)

    # Fit whitened Procrustes target maps (donor -> recipient) on fit items' candidate tokens ONLY
    r_fit_opt_ids = [[ids[t] for t in pos] for ids, pos in r_fit_p]
    if same_tok:
        for pi in range(len(r_fit_p)):
            assert r_fit_opt_ids[pi] == d_zero_opt_ids[pi], f"Option-block token-ID mismatch donor vs recipient at prompt {pi}"
            if d_fs_opt_ids is not None:
                assert r_fit_opt_ids[pi] == d_fs_opt_ids[pi], f"Option-block token-ID mismatch fewshot donor vs recipient at prompt {pi}"
        d_fit_diag["donor_recipient_opt_token_id_identity"] = f"{len(r_fit_p)}/{len(r_fit_p)}"

    r_fit_st_base, _ = I156._capture_candidate_states_and_score(r_model, r_layers, r_A, r_B, r_fit_p, r_band, r_dev)
    sh_rng = np.random.default_rng(_det_seed(f"157|shuf|{args.donor}|{args.recipient}"))
    sh_item_perm = sh_rng.permutation(len(fit_idx))
    for ii in range(len(sh_item_perm)):
        if sh_item_perm[ii] == ii:
            nxt = (ii + 1) % len(sh_item_perm)
            sh_item_perm[ii], sh_item_perm[nxt] = sh_item_perm[nxt], sh_item_perm[ii]

    def _build_target_pair(donor_st_dict: dict[int, list[np.ndarray]]) -> tuple[dict[int, list[np.ndarray]], dict[int, list[np.ndarray]]]:
        t_real, t_shuf = {}, {}
        for rl, dl in zip(r_band, d_band):
            d_al = []
            for da, (_, rpos) in zip(donor_st_dict[dl], r_fit_p):
                if same_tok or len(da) == len(rpos):
                    assert len(da) == len(rpos), f"Exact token-ID length mismatch: {len(da)} vs {len(rpos)}"
                    d_al.append(da)
                else:
                    idx = np.clip(np.round(np.linspace(0, len(da) - 1, len(rpos))).astype(int), 0, len(da) - 1)
                    d_al.append(da[idx])
            X_fit = np.concatenate(d_al, axis=0)
            Y_fit = np.concatenate(r_fit_st_base[rl], axis=0)
            mp = I156._fit_whitened_procrustes(X_fit, Y_fit, alpha=0.5, gamma=0.02)
            t_real[rl] = [I156._apply_map(a, mp) for a in d_al]
            sh_list = []
            for pi in range(len(r_fit_p)):
                spi = int(sh_item_perm[pi // 2]) * 2 + (pi % 2)
                da = donor_st_dict[dl][spi]
                nr = len(r_fit_p[pi][1])
                idx = np.clip(np.round(np.linspace(0, len(da) - 1, nr)).astype(int), 0, len(da) - 1)
                sh_list.append(I156._apply_map(da[idx], mp))
            t_shuf[rl] = sh_list
        return t_real, t_shuf

    target_real_by_layer, target_shuf_by_layer = _build_target_pair(d_fit_st)
    target_fs_real_by_layer, target_fs_shuf_by_layer = (_build_target_pair(d_fit_st_fs) if d_fit_st_fs is not None else (None, None))

    def _eval_full():
        _, fh = _eval_ab_b1_or_batched(r_model, fit_ab_pairs, r_A, r_B, pad_id, r_dev, eff_bs_ab)
        t_ord = _eval_ab_with_orders_bf16(r_model, test_ab_pairs, r_A, r_B, pad_id, r_dev, eff_bs_ab)
        th = t_ord["hits"]
        _, sah = _eval_ab_b1_or_batched(r_model, sa_pairs, r_A, r_B, pad_id, r_dev, eff_bs_ab)
        _, h108 = _eval_ab_b1_or_batched(r_model, p108d_pairs, r_A, r_B, pad_id, r_dev, eff_bs_ab)
        wm = SBC._eval_nll_bf16(r_model, wm_seqs, None, pad_id, r_dev, eff_bs_nll)
        fl = SBC._eval_nll_bf16(r_model, fl_seqs, None, pad_id, r_dev, eff_bs_nll)
        bn = SBC._eval_nll_bf16(r_model, bn_seqs, None, pad_id, r_dev, eff_bs_nll)
        return {
            "fit_h": fh, "test_h": th,
            "test_dab": t_ord["diff_ab"], "test_dba": t_ord["diff_ba"],
            "test_ss": t_ord["same_story"], "test_sc": t_ord["same_story_correct"],
            "test_pph": t_ord["per_prompt_hit"],
            "sa_h": sah, "h108": h108, "wm": wm, "fl": fl, "bn": bn,
        }

    base_ev = _eval_full()
    print(
        f"[ITEM157] BASE {args.recipient} | fit_arn={base_ev['fit_h'].mean():.4f} test_arn={base_ev['test_h'].mean():.4f} "
        f"SA={base_ev['sa_h'].mean():.4f} 108d_all={base_ev['h108'].mean():.4f} 108d_adv={base_ev['h108'][is_adv_108d].mean():.4f} wm={base_ev['wm']['nll_cv2']:.4f}",
        flush=True,
    )

    def _summarize_vs_base_and_shuf(ev: dict, sh_ev: dict | None, tag: str, raw_evs: list[dict] | None = None) -> dict:
        th, fh, sah, h108 = ev["test_h"], ev["fit_h"], ev["sa_h"], ev["h108"]
        out = {
            "fit_arn_total": round(float(fh.mean()), 5),
            "fit_arn_vs_base": I156._paired_boot_diff_ci(fh, base_ev["fit_h"], _det_seed(f"157|{tag}|fit|b")),
            "test_arn_by_partition": {p: round(float(th[test_cats == p].mean()), 5) for p in PARTITIONS},
            "test_arn_total": round(float(th.mean()), 5),
            "test_arn_slope": round(float(th[test_cats == "near_vs_far"].mean() - th[test_cats == "far_vs_near"].mean()), 5),
            "test_arn_vs_base": I156._paired_boot_diff_ci(th, base_ev["test_h"], _det_seed(f"157|{tag}|tst|b")),
            "test_arn_fvf_vs_base": I156._paired_boot_diff_ci(th[test_cats == "far_vs_far"], base_ev["test_h"][test_cats == "far_vs_far"], _det_seed(f"157|{tag}|fvf|b")),
            "test_arn_fvn_vs_base": I156._paired_boot_diff_ci(th[test_cats == "far_vs_near"], base_ev["test_h"][test_cats == "far_vs_near"], _det_seed(f"157|{tag}|fvn|b")),
            "storyanalogy_acc": round(float(sah.mean()), 5),
            "storyanalogy_vs_base": I156._paired_boot_diff_ci(sah, base_ev["sa_h"], _det_seed(f"157|{tag}|sa|b")),
            "item108d_all_acc": round(float(h108.mean()), 5),
            "item108d_all_vs_base": I156._paired_boot_diff_ci(h108, base_ev["h108"], _det_seed(f"157|{tag}|108a|b")),
            "item108d_adv_acc": round(float(h108[is_adv_108d].mean()), 5),
            "item108d_adv_vs_base": I156._paired_boot_diff_ci(h108[is_adv_108d], base_ev["h108"][is_adv_108d], _det_seed(f"157|{tag}|108v|b")),
            "nll_delta_vs_base": {
                k: round(float(ev[k]["nll_cv2"] - base_ev[k]["nll_cv2"]), 5) for k in ("wm", "fl", "bn")
            },
        }
        # Referee 2026-12-01 11:35 PT Section D + 11:55 PT Section B:
        # Content-answered share & accuracy on far_vs_near and far_vs_far;
        # replace "moved toward chance" with "less lure-following" vs "noisier".
        ev_list_b = raw_evs if raw_evs is not None else [ev]
        ca_refB = _summarize_content_answered_157(ev_list_b, base_ev, test_cats, tag)
        out["section_D_arn_actual_vs_order_avg"] = _summarize_section_D_157(ev_list_b, test_cats)
        out["content_answered_refB"] = ca_refB
        fvf_v = th[test_cats == "far_vs_far"]
        fvf_val = float(fvf_v.mean())
        vs_ch = I156._paired_boot_diff_ci(fvf_v, np.full(len(fvf_v), 0.5, dtype=np.float64), _det_seed(f"157|{tag}|fvf|ch05"))
        ci_abs = [round(0.5 + vs_ch["ci95"][0], 5), round(0.5 + vs_ch["ci95"][1], 5)]
        gained_fvf = bool(out["test_arn_fvf_vs_base"]["sig_gt_0"])
        cd_fell_fvf = bool(ca_refB["far_vs_far"]["content_answered_share_vs_base"]["sig_lt_0"])
        if cd_fell_fvf and fvf_val <= 0.50:
            lbl_ch = "noisier"
        elif cd_fell_fvf and fvf_val > 0.50:
            lbl_ch = "above_0p50_noisier"
        elif fvf_val > 0.50:
            lbl_ch = "above_0p50_ci_gt_0p50" if ci_abs[0] > 0.50 else "above_0p50_ci_includes_0p50"
        elif gained_fvf:
            lbl_ch = "less lure-following"
        else:
            lbl_ch = "at_or_below_0p50_no_gain"
        out["test_arn_fvf_vs_chance_0p50"] = {
            "acc": round(fvf_val, 5),
            "acc_ci95": ci_abs,
            "ends_above_0p50": bool(fvf_val > 0.50),
            "ci95_excludes_0p50_above": bool(ci_abs[0] > 0.50),
            "is_less_lure_following": bool((fvf_val <= 0.50) and gained_fvf and (not cd_fell_fvf)),
            "is_noisier": bool(cd_fell_fvf),
            "label": lbl_ch,
        }
        if sh_ev is not None:
            out["test_arn_vs_shuf"] = I156._paired_boot_diff_ci(th, sh_ev["test_h"], _det_seed(f"157|{tag}|tst|s"))
            out["test_arn_fvf_vs_shuf"] = I156._paired_boot_diff_ci(th[test_cats == "far_vs_far"], sh_ev["test_h"][test_cats == "far_vs_far"], _det_seed(f"157|{tag}|fvf|s"))
            out["test_arn_fvn_vs_shuf"] = I156._paired_boot_diff_ci(th[test_cats == "far_vs_near"], sh_ev["test_h"][test_cats == "far_vs_near"], _det_seed(f"157|{tag}|fvn|s"))
            out["storyanalogy_vs_shuf"] = I156._paired_boot_diff_ci(sah, sh_ev["sa_h"], _det_seed(f"157|{tag}|sa|s"))
            out["item108d_all_vs_shuf"] = I156._paired_boot_diff_ci(h108, sh_ev["h108"], _det_seed(f"157|{tag}|108a|s"))
            out["item108d_adv_vs_shuf"] = I156._paired_boot_diff_ci(h108[is_adv_108d], sh_ev["h108"][is_adv_108d], _det_seed(f"157|{tag}|108v|s"))
            arn_ok = out["test_arn_vs_base"]["sig_gt_0"] and out["test_arn_vs_shuf"]["sig_gt_0"]
            sa_ok = out["storyanalogy_vs_base"]["sig_gt_0"] and out["storyanalogy_vs_shuf"]["sig_gt_0"]
            f108_ok = (out["item108d_all_vs_base"]["sig_gt_0"] and out["item108d_all_vs_shuf"]["sig_gt_0"]) or (
                out["item108d_adv_vs_base"]["sig_gt_0"] and out["item108d_adv_vs_shuf"]["sig_gt_0"]
            )
            if arn_ok and (sa_ok or f108_ok):
                out["reading_step3"] = "skill transferred"
            elif out["fit_arn_vs_base"]["sig_gt_0"] and not arn_ok:
                out["reading_step3"] = "items memorised"
            else:
                out["reading_step3"] = "no transfer shown"
        return out

    # ---- PART 3a: CLOSED-FORM SEQUENTIAL W_DOWN IMPRINT ----
    if args.skip_3a:
        res_3a = {
            "status": "stopped_by_author_not_run",
            "reason": "the imprint writes the relay's mapping into weights; no comparison band was located in the 0.6B",
        }
        print("[ITEM157] 3a skipped (stopped by the author, not run; 2026-12-01 09:40 PT)", flush=True)
    else:
        orig_wdown = {li: r_layers[li].mlp.down_proj.weight.detach().cpu().clone() for li in r_band}
        res_3a = {}
        mid_layer = r_band[len(r_band) // 2]

        def _run_imprint(edit_layers: list[int], tgt_dict: dict[int, list[np.ndarray]], lam: float) -> tuple[dict, float]:
            fro_sq = 0.0
            try:
                for li in edit_layers:
                    K_fit, H_cur = _capture_layer_inputs_and_outputs(r_model, r_layers, li, r_fit_p, r_dev)
                    Y_tgt = np.concatenate(tgt_dict[li], axis=0)
                    dY = Y_tgt - H_cur
                    C_bg, _ = _accumulate_bg_covariance(r_model, r_layers, li, bg_seqs, r_dev)
                    dW = _solve_wdown_update_gpu(K_fit, dY, C_bg, lam, r_dev)
                    fro_sq += float(torch.linalg.matrix_norm(dW).item() ** 2)
                    with torch.no_grad():
                        r_layers[li].mlp.down_proj.weight.data.add_(dW.to(r_layers[li].mlp.down_proj.weight.dtype))
                    del C_bg, dW
                    torch.cuda.empty_cache()
                ev = _eval_full()
                return ev, math.sqrt(fro_sq)
            finally:
                with torch.no_grad():
                    for li in edit_layers:
                        r_layers[li].mlp.down_proj.weight.data.copy_(orig_wdown[li].to(r_dev))
                torch.cuda.empty_cache()

        for lam in LAMBDAS:
            ev_real, fro_r = _run_imprint(r_band, target_real_by_layer, lam)
            ev_shuf, fro_s = _run_imprint(r_band, target_shuf_by_layer, lam)
            ev_1l, fro_1l = _run_imprint([mid_layer], target_real_by_layer, lam)
            s_real = _summarize_vs_base_and_shuf(ev_real, ev_shuf, f"3a_lam{lam}_real")
            s_shuf = _summarize_vs_base_and_shuf(ev_shuf, None, f"3a_lam{lam}_shuf")
            s_1l = _summarize_vs_base_and_shuf(ev_1l, ev_shuf, f"3a_lam{lam}_1layer")
            s_real["fro"] = round(fro_r, 5); s_shuf["fro"] = round(fro_s, 5); s_1l["fro"] = round(fro_1l, 5)
            res_3a[f"lambda_{lam}"] = {"band_imprint": s_real, "shuffled_donor_imprint": s_shuf, "single_layer_imprint": s_1l}
            print(
                f"[ITEM157] 3a lam={lam:4.1f} | real: fit={s_real['fit_arn_total']:.4f} test={s_real['test_arn_total']:.4f} "
                f"SA={s_real['storyanalogy_acc']:.4f} 108d={s_real['item108d_all_acc']:.4f} wm={s_real['nll_delta_vs_base']['wm']:+.4f} "
                f"| shuf_test={s_shuf['test_arn_total']:.4f} 1L_test={s_1l['test_arn_total']:.4f} | {s_real['reading_step3']}",
                flush=True,
            )

    # ---- PART 3b: TARGETED CANDIDATE-TOKEN TRAINING + ITEM 148 KL ANCHOR (SEEDS 101-103) ----
    res_3b = {}
    arm_3b_evs = {}
    arm_specs_3b = [
        ("real_donor", target_real_by_layer),
        ("shuffled_donor", target_shuf_by_layer),
    ]
    if args.include_fewshot_donor:
        arm_specs_3b.extend([
            ("fewshot_donor", target_fs_real_by_layer),
            ("fewshot_donor_shuffled", target_fs_shuf_by_layer),
        ])

    for arm_name, tgt_dict in arm_specs_3b:
        evs, dgs = [], []
        for sd in SEEDS_3B:
            ad_path = args.out_dir / f"item157_3b_{args.recipient}_{arm_name}_s{sd}.pt"
            if ad_path.exists():
                state = torch.load(ad_path, map_location="cpu", weights_only=False)
                band_end = max(r_band)
                wrappers = []
                fro_sq = 0.0
                for li in range(2, band_end + 1):
                    layer = r_layers[li]
                    for attr, tag in (("o_proj", f"L{li}.self_attn.o_proj"), ("down_proj", f"L{li}.mlp.down_proj")):
                        parent = layer.self_attn if attr == "o_proj" else layer.mlp
                        if hasattr(parent, attr) and tag in state:
                            w = SBC.BF16ToggleLoRALinear(getattr(parent, attr), r=16, alpha=16.0)
                            with torch.no_grad():
                                w.lora_A.data.copy_(state[tag]["lora_A"].to(r_dev))
                                w.lora_B.data.copy_(state[tag]["lora_B"].to(r_dev))
                                w.scale = float(state[tag]["scale"])
                                dw = ((w.lora_B @ w.lora_A) * w.scale).detach().float()
                                fro_sq += float(torch.linalg.matrix_norm(dw).item() ** 2)
                            setattr(parent, attr, w)
                            wrappers.append((tag, parent, attr, w))
                assert len(wrappers) == len(state), f"Resumed adapter wrapper mismatch: {len(wrappers)} vs {len(state)}"
                dg = {"seed": int(sd), "band_layers": r_band, "lora_max_layer": int(band_end), "fro": round(math.sqrt(fro_sq), 5), "resumed": True}
                print(f"[ITEM157] RESUMED saved adapter {ad_path.name} (fro={dg['fro']:.5f})", flush=True)
            else:
                wrappers, state, dg = _train_3b_one_seed(
                    r_model, r_layers, r_dmodel, r_fit_p, tgt_dict, bg_seqs, r_band, sd, pad_id, r_dev, args.grad_ckpt
                )
            try:
                orig_scales = [float(w.scale) for _, _, _, w in wrappers]
                tg = SBC._verify_toggle_guard(r_model, wrappers, orig_scales, guard_seqs, ref_guard_logits, r_dev, label=f"157_3b:{args.recipient}_{arm_name}_s{sd}")
                dg["kl_on"] = round(float(tg["kl_on"]), 6)
                dg["toggle_verified"] = bool(tg["verified"])
                evs.append(_eval_full())
                if not ad_path.exists():
                    torch.save(state, ad_path)
            finally:
                SBC._detach_lora_layers(wrappers)
                del wrappers, state
                gc.collect()
                torch.cuda.empty_cache()
            dgs.append(dg)
        arm_3b_evs[arm_name] = (evs, dgs)

    def _mean_ev(evs: list[dict]) -> dict:
        return {
            "fit_h": np.mean([e["fit_h"] for e in evs], axis=0),
            "test_h": np.mean([e["test_h"] for e in evs], axis=0),
            "sa_h": np.mean([e["sa_h"] for e in evs], axis=0),
            "h108": np.mean([e["h108"] for e in evs], axis=0),
            "wm": {"nll_cv2": float(np.mean([e["wm"]["nll_cv2"] for e in evs]))},
            "fl": {"nll_cv2": float(np.mean([e["fl"]["nll_cv2"] for e in evs]))},
            "bn": {"nll_cv2": float(np.mean([e["bn"]["nll_cv2"] for e in evs]))},
        }

    m_real = _mean_ev(arm_3b_evs["real_donor"][0])
    m_shuf = _mean_ev(arm_3b_evs["shuffled_donor"][0])
    s3b_real = _summarize_vs_base_and_shuf(m_real, m_shuf, "3b_real", raw_evs=arm_3b_evs["real_donor"][0])
    s3b_shuf = _summarize_vs_base_and_shuf(m_shuf, None, "3b_shuf", raw_evs=arm_3b_evs["shuffled_donor"][0])
    s3b_real["fro_seed_t"] = SBC._seed_t_ci([d["fro"] for d in arm_3b_evs["real_donor"][1]])
    s3b_real["kl_on_seed_t"] = SBC._seed_t_ci([d["kl_on"] for d in arm_3b_evs["real_donor"][1]])
    s3b_shuf["fro_seed_t"] = SBC._seed_t_ci([d["fro"] for d in arm_3b_evs["shuffled_donor"][1]])
    s3b_shuf["kl_on_seed_t"] = SBC._seed_t_ci([d["kl_on"] for d in arm_3b_evs["shuffled_donor"][1]])
    res_3b = {"real_donor": s3b_real, "shuffled_donor": s3b_shuf}
    print(
        f"[ITEM157] 3b ZERO-SHOT DONOR | real: fvf={s3b_real['test_arn_by_partition']['far_vs_far']:.4f} SA={s3b_real['storyanalogy_acc']:.4f} "
        f"108d={s3b_real['item108d_all_acc']:.4f} (adv={s3b_real['item108d_adv_acc']:.4f}) | tot={s3b_real['test_arn_total']:.4f} "
        f"fvn={s3b_real['test_arn_by_partition']['far_vs_near']:.4f} wm={s3b_real['nll_delta_vs_base']['wm']:+.4f} "
        f"| shuf_fvf={s3b_shuf['test_arn_by_partition']['far_vs_far']:.4f} shuf_tot={s3b_shuf['test_arn_total']:.4f} | {s3b_real['reading_step3']}",
        flush=True,
    )
    if args.include_fewshot_donor:
        m_fs = _mean_ev(arm_3b_evs["fewshot_donor"][0])
        m_fs_sh = _mean_ev(arm_3b_evs["fewshot_donor_shuffled"][0])
        s3b_fs = _summarize_vs_base_and_shuf(m_fs, m_fs_sh, "3b_fewshot_donor", raw_evs=arm_3b_evs["fewshot_donor"][0])
        s3b_fs_sh = _summarize_vs_base_and_shuf(m_fs_sh, None, "3b_fewshot_donor_shuf", raw_evs=arm_3b_evs["fewshot_donor_shuffled"][0])
        s3b_fs["fro_seed_t"] = SBC._seed_t_ci([d["fro"] for d in arm_3b_evs["fewshot_donor"][1]])
        s3b_fs["kl_on_seed_t"] = SBC._seed_t_ci([d["kl_on"] for d in arm_3b_evs["fewshot_donor"][1]])
        s3b_fs_sh["fro_seed_t"] = SBC._seed_t_ci([d["fro"] for d in arm_3b_evs["fewshot_donor_shuffled"][1]])
        s3b_fs_sh["kl_on_seed_t"] = SBC._seed_t_ci([d["kl_on"] for d in arm_3b_evs["fewshot_donor_shuffled"][1]])
        res_3b["fewshot_donor"] = s3b_fs
        res_3b["fewshot_donor_shuffled"] = s3b_fs_sh
        print(
            f"[ITEM157] 3b FEW-SHOT DONOR  | real: fvf={s3b_fs['test_arn_by_partition']['far_vs_far']:.4f} SA={s3b_fs['storyanalogy_acc']:.4f} "
            f"108d={s3b_fs['item108d_all_acc']:.4f} (adv={s3b_fs['item108d_adv_acc']:.4f}) | tot={s3b_fs['test_arn_total']:.4f} "
            f"fvn={s3b_fs['test_arn_by_partition']['far_vs_near']:.4f} wm={s3b_fs['nll_delta_vs_base']['wm']:+.4f} "
            f"| shuf_fvf={s3b_fs_sh['test_arn_by_partition']['far_vs_far']:.4f} shuf_tot={s3b_fs_sh['test_arn_total']:.4f} | {s3b_fs['reading_step3']}",
            flush=True,
        )

    headline_fvf_sa_108d_first = {}
    for aname, sdict in res_3b.items():
        headline_fvf_sa_108d_first[aname] = {
            "far_vs_far": sdict["test_arn_by_partition"]["far_vs_far"],
            "far_vs_far_vs_base": sdict["test_arn_fvf_vs_base"],
            "far_vs_far_vs_shuf": sdict.get("test_arn_fvf_vs_shuf"),
            "storyanalogy_acc": sdict["storyanalogy_acc"],
            "storyanalogy_vs_base": sdict["storyanalogy_vs_base"],
            "storyanalogy_vs_shuf": sdict.get("storyanalogy_vs_shuf"),
            "item108d_all_acc": sdict["item108d_all_acc"],
            "item108d_all_vs_base": sdict["item108d_all_vs_base"],
            "item108d_all_vs_shuf": sdict.get("item108d_all_vs_shuf"),
            "item108d_adv_acc": sdict["item108d_adv_acc"],
            "item108d_adv_vs_base": sdict["item108d_adv_vs_base"],
            "item108d_adv_vs_shuf": sdict.get("item108d_adv_vs_shuf"),
            "test_arn_total": sdict["test_arn_total"],
            "far_vs_near": sdict["test_arn_by_partition"]["far_vs_near"],
            "nll_delta_vs_base": sdict["nll_delta_vs_base"],
            "reading_step3": sdict.get("reading_step3"),
        }

    rep = {
        "status": "COMPLETE",
        "exploratory_only": True,
        "item": f"Item 157 — Working-Out Step 3 Make It Stick ({args.donor} -> {args.recipient}, 3a W_down Imprint + 3b Targeted Training)",
        "attribution": "Sequential W_down ridge imprint & whitened Procrustes inspired by Plato's Imprint (Vernij, Divergent Labs, MIT licence).",
        "strict_3story_disjoint_split_referee_A3": split_meta,
        "donor": args.donor,
        "donor_hf_revision_sha": d_rev,
        "donor_band_layers": d_band,
        "donor_window_source": d_win_src,
        "donor_band_caveat_1030": "Donor band was located on no-example (k=0) prompts.",
        "donor_fit_diagnostics": d_fit_diag,
        "recipient": args.recipient,
        "recipient_hf_revision_sha": r_rev,
        "recipient_band_layers": r_band,
        "recipient_window_source": r_win_src,
        "lora_layer_range": [2, int(max(r_band))],
        "precision": "bfloat16 (LoRA/KL/JPL float32)",
        "amendment_2026_12_01_0940_and_1030": {
            "skip_3a": bool(args.skip_3a),
            "recipient_band_override": args.recipient_band_override,
            "donor_band_override": args.donor_band_override,
            "donor_band_note": args.donor_band_note,
            "include_fewshot_donor": bool(args.include_fewshot_donor),
            "fewshot_donor_prefix_rule": "Item 162 arm b (k=4, A/B/B/A, 1/partition, other fit items, different proverbs & disjoint stories); donor states at final-item candidate tokens only; aligned by exact token ID inside option block; recipient zero-shot.",
        },
        "fallback_caveat_D3": (
            "Steps 2-3 then move story descriptions, not a located comparing step."
            if ("fallback" in d_win_src or "fallback" in r_win_src)
            else None
        ),
        "pad_guard": {"ab": pg_ab, "nll": pg_nll},
        "summary_headline_fvf_sa_108d_first": headline_fvf_sa_108d_first,
        "base_reference": {
            "fit_arn_total": round(float(base_ev["fit_h"].mean()), 5),
            "test_arn_total": round(float(base_ev["test_h"].mean()), 5),
            "test_arn_by_partition": {p: round(float(base_ev["test_h"][test_cats == p].mean()), 5) for p in PARTITIONS},
            "section_D_arn_actual_vs_order_avg": _summarize_section_D_157([base_ev], test_cats),
            "content_answered_refB": _summarize_content_answered_157([base_ev], None, test_cats, "untouched"),
            "storyanalogy_acc": round(float(base_ev["sa_h"].mean()), 5),
            "item108d_all_acc": round(float(base_ev["h108"].mean()), 5),
            "item108d_adv_acc": round(float(base_ev["h108"][is_adv_108d].mean()), 5),
            "wm_cv2": base_ev["wm"]["nll_cv2"],
            "fl_cv2": base_ev["fl"]["nll_cv2"],
            "bn_cv2": base_ev["bn"]["nll_cv2"],
        },
        "part_3a_closed_form_imprint": res_3a,
        "part_3b_targeted_training": res_3b,
        "part_3b_per_seed_diagnostics": {k: arm_3b_evs[k][1] for k in arm_3b_evs},
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "elapsed_sec": round(time.time() - t0, 1),
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
    print(f"[ITEM157] ALL_DONE out={args.out_json.name} elapsed_s={rep['elapsed_sec']}", flush=True)


if __name__ == "__main__":
    main()
