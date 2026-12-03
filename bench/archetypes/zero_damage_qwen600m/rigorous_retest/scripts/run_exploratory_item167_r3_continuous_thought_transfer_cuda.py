#!/usr/bin/env python3
"""
Exploratory Item 167 — R3: Continuous-Thought Reasoning Transfer on T1c (`google/gemma-4-E4B` Base,
Coconut / CODI; NEXT G4 SESSION AFTER R1c + R2).
(Referee Note 2026-12-02 20:40 PT; BENJAMIN APPROVED TRAINING FOR ARMS e0–e3 ONLY.)

STATUS: EXPLORATORY_UNREGISTERED (AUTHOR-APPROVED TRAINING for arms e0, e1, e2, e3 ONLY at next G4
session after R1c and R2; pre-committed BEFORE running; base models ONLY; ZERO task text or
activations in git).

Exact Gemma-4 Continuous-Thought Input Path (stated & self-tested BEFORE any run):
  1. Backbone accessor: `lm = model.model.language_model` (Gemma4TextModel).
  2. Continuous thought definition: `h_prev = out.last_hidden_state[:, -1:, :]` (already after
     `lm.norm`, the final RMSNorm). Because Gemma-4's `lm.embed_tokens` scales token embeddings by
     `sqrt(hidden_size)` (`sqrt(2560) = 50.5964`), each continuous thought is differentiably rescaled
     to exact L2 norm `target_embed_norm` (the empirical mean L2 norm of E4B's scaled input embeddings
     across all kept fit trace tokens), and both `target_embed_norm` and the mean rescale factor are
     recorded in the report.
  3. Per-Layer Embeddings (PLE) placeholder: `Gemma4TextModel.forward` requires explicit
     `per_layer_inputs` whenever `inputs_embeds` is passed (otherwise it attempts to reverse-lookup
     every embedding vector against the vocab matrix). At every continuous-thought position, we pass
     the PLE of ONE fixed placeholder token: `PLE_PLACEHOLDER_TOKEN = "<pad>"` (`id = tok.pad_token_id = 0`,
     matching Gemma-4's own `Gemma4Model.forward` convention for continuous multimodal embeddings!),
     while `lm.project_per_layer_inputs(inputs_embeds, per_layer_inputs)` still projects the live
     continuous thought into every decoder layer.
  4. Equivalence Self-Test (run in BOTH CPU `--self-test` on a real 4-layer `Gemma4ForCausalLM` with
     PLE + KV-sharing AND at CUDA startup on real `google/gemma-4-E4B` before training):
     replacing continuous thoughts with the real next-token embeddings and real next-token PLEs MUST
     match the normal `model(input_ids=...)` forward pass exactly (both uncached and KV-cached).
  5. Number of thoughts (`c = 1` per written trace line):
     In T1c, a problem of per-chain length `L` has `n_lines = 2 * (L - 1)` written computed trace lines
     (`L=2->2, L=3->4, L=4->6, L=6->10, L=8->14, L=12->22, L=16->30`), followed by `"Answer: <val>"`.
     Curriculum stages `s = 0, 2, 4, "all"` replace the first `min(s, n_lines)` written lines with
     `min(s, n_lines)` continuous thoughts; optimizer resets at each stage; CE loss is masked on the
     question/prompt and on continuous-thought positions. At test time, `n_thoughts = 2 * (L - 1)`
     continuous thoughts (one per written trace line) are run, followed by greedy generation of the answer.

Arms (seeds 101..103, equal total steps = 4 stages x 100 = 400, LoRA as Item 161, replay KL beta=1.0):
  - `e0_coconut_curriculum_only`: curriculum only (plain Coconut, no teacher states).
  - `e1_coconut_plus_step_align`: `e0` + Item 157 part 3b alignment loss (whitened Procrustes,
    `alpha=0.25, gamma=0.02`, `weight=0.40`, `1 - cos + mse`, frozen `TransitionMLP`) between E4B
    `L14..L19` at continuous thought `j` and 31B `L29..L33` at line `j`'s strictly leak-free pre-value
    token (`eq_tok = ' ='`) from the saved R0 pack (`61abd22c`).
  - `e2_coconut_plus_step_align_deranged`: `e1` with teacher trajectories deranged across fit problems
    of the exact same length (twin).
  - `e3_codi_single_point_answer`: `e0` + same alignment loss ONLY at the single `':'` token before
    `"Answer:"`'s value, toward 31B `L29..L33` at `':'` before `"Answer:"`'s value in its worked trace.
"""
from __future__ import annotations

import argparse
import contextlib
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
import run_exploratory_item167_r1b_locate_step_layers_cuda as R1B
import run_exploratory_item167_r2_trajectory_transfer_cuda as R2

STUDENT_HF_ID = "google/gemma-4-E4B"
DEFAULT_DONOR_BAND = R0.TEACHER_BAND_157  # (29, 30, 31, 32, 33)
DEFAULT_RECIP_BAND = R1.STUDENT_BAND_157  # (14, 15, 16, 17, 18, 19)
PLE_PLACEHOLDER_TOKEN_NAME = "<pad>"
SEEDS = (101, 102, 103)
CURRICULUM_STAGES = (0, 2, 4, -1)  # -1 means "all written trace lines replaced by continuous thoughts"
N_STEPS_PER_STAGE = 100            # 4 stages x 100 = 400 equal total steps (matching R2)
STAGE_WARMUP_STEPS = 12
ACCUM = 4
LR = 1.5e-4
BETA_KL = 1.0
ALIGN_WEIGHT = 0.40
WHITEN_ALPHA = 0.25
WHITEN_GAMMA = 0.02
SWAP_GAP_MIN = 0.15
NLL_DAMAGE_MAX_NATS = 0.01
PRIMARY_LENGTH_E0_MIN_ACC = 0.10

ARMS_R3 = (
    ("e0_coconut_curriculum_only", "none"),
    ("e1_coconut_plus_step_align", "step_real"),
    ("e2_coconut_plus_step_align_deranged", "step_deranged"),
    ("e3_codi_single_point_answer", "answer_single"),
)


def _sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def _det_seed(tag: str) -> int:
    return int(hashlib.sha256(tag.encode()).hexdigest()[:8], 16) % (2**31 - 1)


def _get_text_lm_and_head(model):
    lm = model.model.language_model if (hasattr(model, "model") and hasattr(model.model, "language_model")) else model.model
    lm_head = getattr(model, "lm_head", None) or model.get_output_embeddings()
    softcap = None
    cfg = getattr(model, "config", None)
    if cfg is not None:
        for obj in (getattr(cfg, "text_config", None), cfg):
            if obj is not None:
                sc = getattr(obj, "final_logit_softcapping", None)
                if sc is not None and float(sc) > 0.0:
                    softcap = float(sc)
                    break
    return lm, lm_head, softcap


def _apply_lm_head(lm_head, hidden: torch.Tensor, softcap: float | None) -> torch.Tensor:
    lg = lm_head(hidden)
    if softcap is not None and softcap > 0.0:
        lg = float(softcap) * torch.tanh(lg / float(softcap))
    return lg


def _rescale_continuous_thought(h_normed: torch.Tensor, target_embed_norm: float) -> torch.Tensor:
    """Differentiably rescale final-norm hidden state to E4B's mean scaled input embedding norm."""
    nrm = h_normed.float().norm(dim=-1, keepdim=True).clamp_min(1e-6)
    scale = (float(target_embed_norm) / nrm).to(h_normed.dtype)
    return h_normed * scale


@torch.no_grad()
def verify_gemma4_ct_input_path_equivalence(model, sample_ids: list[int], dev: torch.device, tol_full: float = 1e-4, tol_inc: float = 5e-2) -> dict[str, Any]:
    """Mandatory self-test (Referee Note 20:40 PT): with continuous thoughts replaced by the real
    next-token embeddings and real next-token PLEs, outputs MUST match the normal forward pass."""
    model.eval()
    lm, lm_head, softcap = _get_text_lm_and_head(model)
    has_ple = bool(getattr(lm, "hidden_size_per_layer_input", 0))
    ids = torch.tensor([sample_ids], dtype=torch.long, device=dev)
    split_at = max(2, len(sample_ids) - 4)

    amp_ctx = torch.autocast("cuda", dtype=torch.bfloat16) if dev.type == "cuda" else torch.no_grad()
    with amp_ctx:
        ref_logits = model(input_ids=ids, use_cache=False).logits.float()

        emb_all = lm.embed_tokens(ids)
        ple_all = lm.get_per_layer_inputs(ids, None) if has_ple else None
        out_full = lm(inputs_embeds=emb_all, per_layer_inputs=ple_all, use_cache=False)
        lg_full = _apply_lm_head(lm_head, out_full.last_hidden_state, softcap).float()
        max_diff_full = float((ref_logits - lg_full).abs().max().item())

        # Incremental KV-cache check simulating Coconut step-by-step with real next-token embeddings + PLEs
        o = lm(
            inputs_embeds=emb_all[:, :split_at],
            per_layer_inputs=(ple_all[:, :split_at] if has_ple else None),
            use_cache=True,
        )
        pkv = o.past_key_values
        inc_chunks = [_apply_lm_head(lm_head, o.last_hidden_state, softcap).float()]
        for pos in range(split_at, len(sample_ids)):
            o = lm(
                inputs_embeds=emb_all[:, pos : pos + 1],
                per_layer_inputs=(ple_all[:, pos : pos + 1] if has_ple else None),
                past_key_values=pkv,
                use_cache=True,
            )
            pkv = o.past_key_values
            inc_chunks.append(_apply_lm_head(lm_head, o.last_hidden_state, softcap).float())
        lg_inc = torch.cat(inc_chunks, dim=1)
        max_diff_inc = float((ref_logits - lg_inc).abs().max().item())

    assert max_diff_full <= tol_full, f"Full inputs_embeds+PLE parity FAILED: max_diff={max_diff_full}"
    kv_cache_ok = bool(max_diff_inc <= tol_inc)
    return {
        "has_per_layer_embeddings": has_ple,
        "full_seq_inputs_embeds_plus_ple_max_abs_diff": round(max_diff_full, 8),
        "incremental_kv_cache_max_abs_diff": round(max_diff_inc, 8),
        "full_seq_parity_passed": True,
        "incremental_kv_cache_parity_passed": kv_cache_ok,
    }


def _build_fit_r3_records(tok, ds: dict[str, Any], pack: dict[str, np.ndarray], donor_band: tuple[int, ...]) -> tuple[list[dict[str, Any]], dict[int, list[np.ndarray]], dict[int, list[np.ndarray]]]:
    """Build exact per-problem prompt, per-line suffixes, step pre-value (`eq_tok`) teacher states,
    and `"Answer:"` `':'` teacher states directly from the saved R0 pack (`61abd22c`)."""
    assert str(pack["storage_mode"]) == "per_layer_L29_L33"
    fewshot = ds["fewshot"]
    fit_items = ds["fit"]
    kept_idxs = pack["fit_kept_item_idx"].tolist()
    fid_flat, fid_off = pack["fit_full_ids_flat"], pack["fit_full_ids_offsets"]
    tr_flat, tr_off = pack["fit_trace_tok_in_full_flat"], pack["fit_trace_offsets"]
    bos_id = tok.bos_token_id

    records: list[dict[str, Any]] = []
    t_step_acts: dict[int, list[np.ndarray]] = {dl: [] for dl in donor_band}
    t_ans_acts: dict[int, list[np.ndarray]] = {dl: [] for dl in donor_band}

    for pi, orig_idx in enumerate(kept_idxs):
        it = fit_items[int(orig_idx)]
        f0, f1 = int(fid_off[pi]), int(fid_off[pi + 1])
        t0_i, t1_i = int(tr_off[pi]), int(tr_off[pi + 1])
        fids_pack = fid_flat[f0:f1].tolist()
        tr_pos_to_global = {int(pos): (t0_i + rel) for rel, pos in enumerate(tr_flat[t0_i:t1_i].tolist())}

        ptxt = T1C.build_trace_prompt(it["problem"], fewshot)
        v = T1C.verify_trace_and_extract_spans(it["gold_trace"], it)
        assert v["all_steps_and_final_correct"]
        spans = R1B._locate_step_value_token_spans(tok, ptxt, v["clean_trace"], v["step_val_char_spans"])
        assert spans[0]["full_ids"] == fids_pack

        # Locate prompt token IDs (single native BOS)
        prompt_ids = tok.encode(ptxt, add_special_tokens=False)
        if bos_id is not None and (not prompt_ids or prompt_ids[0] != int(bos_id)):
            prompt_ids = [int(bos_id)] + prompt_ids

        # Locate exact `eq_tok` (' =') per trace line j = 0..n_lines-1 AND `':'` in "Answer:"
        eq_toks = [int(sp["eq_tok"]) for sp in spans]
        eq_gidxs = [tr_pos_to_global[p] for p in eq_toks]

        full_text = ptxt + v["clean_trace"]
        enc = tok(full_text, add_special_tokens=False, return_offsets_mapping=True)
        offs = list(enc["offset_mapping"])
        t_shift = 1 if (bos_id is not None and fids_pack[0] == int(bos_id) and enc["input_ids"][0] != int(bos_id)) else 0
        ans_pos_c = full_text.rfind("Answer:")
        colon_c = ans_pos_c + len("Answer:") - 1
        colon_tok = [ti + t_shift for ti, (cs, ce) in enumerate(offs) if cs <= colon_c < ce][-1]
        assert tok.decode([fids_pack[colon_tok]]) == ":"
        colon_gidx = tr_pos_to_global[colon_tok]

        # Pre-tokenize exact stage suffixes for s in (0, 2, 4, all) plus locate ':' inside each suffix!
        trace_lines = v["clean_trace"].split("\n")
        n_lines = len(spans)
        assert len(trace_lines) == n_lines + 1 and trace_lines[-1].startswith("Answer:")
        stage_suffixes: dict[int, tuple[list[int], int]] = {}
        for stg in CURRICULUM_STAGES:
            k_ct = n_lines if stg < 0 else min(int(stg), n_lines)
            suf_txt = "\n".join(trace_lines[k_ct:]) + "\n"
            s_enc = tok(suf_txt, add_special_tokens=False, return_offsets_mapping=True)
            s_ids = list(s_enc["input_ids"])
            s_offs = list(s_enc["offset_mapping"])
            sc_c = suf_txt.rfind("Answer:") + len("Answer:") - 1
            sc_rel = [ti for ti, (cs, ce) in enumerate(s_offs) if cs <= sc_c < ce][-1]
            assert tok.decode([s_ids[sc_rel]]) == ":"
            stage_suffixes[int(k_ct)] = (s_ids, int(sc_rel))

        for dl in donor_band:
            t_step_acts[dl].append(pack[f"fit_band_L{dl}"][eq_gidxs].copy())
            t_ans_acts[dl].append(pack[f"fit_band_L{dl}"][colon_gidx : colon_gidx + 1].copy())

        records.append(
            {
                "length": int(it["length"]),
                "n_lines": int(n_lines),
                "full_ids": fids_pack,
                "prompt_ids": prompt_ids,
                "eq_toks": eq_toks,
                "colon_tok": int(colon_tok),
                "stage_suffixes": stage_suffixes,
            }
        )
    return records, t_step_acts, t_ans_acts


@torch.no_grad()
def _capture_e4b_base_norms_and_prewarm_acts(
    model, layers, records: list[dict[str, Any]], recip_band: tuple[int, ...], dev: torch.device
) -> tuple[float, float, dict[int, list[np.ndarray]], dict[int, list[np.ndarray]]]:
    """Compute exact E4B scaled input embedding norm on fit traces, base final-norm hidden norm,
    and base E4B `L14..L19` states at `eq_tok` and `Answer ':'` for Whitened Procrustes + TransitionMLP."""
    t0 = time.time()
    model.eval()
    lm, _head, _sc = _get_text_lm_and_head(model)
    e4b_step_acts: dict[int, list[np.ndarray]] = {rl: [] for rl in recip_band}
    e4b_ans_acts: dict[int, list[np.ndarray]] = {rl: [] for rl in recip_band}
    emb_norms: list[float] = []
    hid_norms: list[float] = []

    cap: dict[int, torch.Tensor] = {}
    hooks = [
        layers[li].register_forward_hook(lambda _m, _i, o, idx=li: cap.__setitem__(idx, (o[0] if isinstance(o, tuple) else o).detach()))
        for li in recip_band
    ]
    try:
        for pi, rec in enumerate(records):
            fids = rec["full_ids"]
            p_len = len(rec["prompt_ids"])
            inp = torch.tensor([fids], dtype=torch.long, device=dev)
            cap.clear()
            with torch.autocast("cuda", dtype=torch.bfloat16):
                e_tr = lm.embed_tokens(inp[:, p_len:])
                out = lm(input_ids=inp, use_cache=False)
                h_tr = out.last_hidden_state[:, p_len:, :]
            emb_norms.append(float(e_tr.float().norm(dim=-1).mean().item()))
            hid_norms.append(float(h_tr.float().norm(dim=-1).mean().item()))
            eq_t = torch.tensor(rec["eq_toks"], dtype=torch.long, device=dev)
            ct = int(rec["colon_tok"])
            for rl in recip_band:
                e4b_step_acts[rl].append(cap[rl][0, eq_t, :].to(torch.float16).cpu().numpy())
                e4b_ans_acts[rl].append(cap[rl][0, ct : ct + 1, :].to(torch.float16).cpu().numpy())
            cap.clear()
            del inp, e_tr, out, h_tr, eq_t
            if (pi + 1) % 250 == 0 or (pi + 1) == len(records):
                print(f"  [ITEM167_R3_BASE_CAP] {pi+1}/{len(records)} ({time.time()-t0:.1f}s)", flush=True)
    finally:
        for hk in hooks:
            hk.remove()
    return float(np.mean(emb_norms)), float(np.mean(hid_norms)), e4b_step_acts, e4b_ans_acts


def _forward_coconut_train_one(
    lm, lm_head, softcap: float | None, layers, recip_band: tuple[int, ...],
    prompt_ids: list[int], suffix_ids: list[int], k_ct: int, target_embed_norm: float,
    pad_ple_1: torch.Tensor | None, dev: torch.device, capture_band: bool,
) -> tuple[torch.Tensor, dict[int, torch.Tensor]]:
    """Differentiable Coconut forward pass: generates `k_ct` continuous thoughts autoregressively
    (feeding back rescaled post-norm `last_hidden_state` + fixed `<pad>` PLE), then runs final pass
    over `[prompt, ct_0..ct_{k-1}, suffix]` capturing `recip_band` if requested."""
    has_ple = pad_ple_1 is not None
    p_t = torch.tensor([prompt_ids], dtype=torch.long, device=dev)
    s_t = torch.tensor([suffix_ids], dtype=torch.long, device=dev)
    amp_ctx = (lambda: torch.autocast("cuda", dtype=torch.bfloat16)) if dev.type == "cuda" else contextlib.nullcontext
    with amp_ctx():
        cur_emb = lm.embed_tokens(p_t)
        cur_ple = lm.get_per_layer_inputs(p_t, None) if has_ple else None
        for _j in range(k_ct):
            o_j = lm(inputs_embeds=cur_emb, per_layer_inputs=cur_ple, use_cache=False)
            h_last = o_j.last_hidden_state[:, -1:, :]
            ct_j = _rescale_continuous_thought(h_last, target_embed_norm)
            cur_emb = torch.cat([cur_emb, ct_j], dim=1)
            if has_ple:
                cur_ple = torch.cat([cur_ple, pad_ple_1], dim=1)
        suf_emb = lm.embed_tokens(s_t)
        full_emb = torch.cat([cur_emb, suf_emb], dim=1)
        full_ple = torch.cat([cur_ple, lm.get_per_layer_inputs(s_t, None)], dim=1) if has_ple else None

    cap: dict[int, torch.Tensor] = {}
    hks = (
        [layers[li].register_forward_hook(lambda _m, _i, o, idx=li: cap.__setitem__(idx, o[0] if isinstance(o, tuple) else o)) for li in recip_band]
        if capture_band
        else []
    )
    try:
        with amp_ctx():
            o_fin = lm(inputs_embeds=full_emb, per_layer_inputs=full_ple, use_cache=False)
            logits = _apply_lm_head(lm_head, o_fin.last_hidden_state, softcap)
    finally:
        for hk in hks:
            hk.remove()
    return logits, cap


def _train_r3_one_seed(
    model, layers, d_model: int, records: list[dict[str, Any]],
    e4b_step_base: dict[int, list[np.ndarray]], e4b_ans_base: dict[int, list[np.ndarray]],
    tgt_step_real: dict[int, list[np.ndarray]], tgt_step_der: dict[int, list[np.ndarray]], tgt_ans_real: dict[int, list[np.ndarray]],
    recip_band: tuple[int, ...], target_embed_norm: float, ple_placeholder_id: int,
    replay_seqs: np.ndarray, prompt_lens: np.ndarray, pad_id: int, dev: torch.device,
    *, arm_name: str, align_mode: str, seed: int, steps_per_stage: int = N_STEPS_PER_STAGE,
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

    lm, lm_head, softcap = _get_text_lm_and_head(model)
    has_ple = bool(getattr(lm, "hidden_size_per_layer_input", 0))
    with torch.no_grad():
        pad_ple_1 = lm.get_per_layer_inputs(torch.tensor([[ple_placeholder_id]], dtype=torch.long, device=dev), None).detach() if has_ple else None

    use_align = align_mode != "none"
    jpl_mlps = None
    tgt_use = None
    if align_mode == "step_real":
        tgt_use = tgt_step_real
        jpl_mlps = R2._prewarm_frozen_alignment_heads(e4b_step_base, tgt_step_real, recip_band, d_model, dev, seed=seed)
    elif align_mode == "step_deranged":
        tgt_use = tgt_step_der
        jpl_mlps = R2._prewarm_frozen_alignment_heads(e4b_step_base, tgt_step_der, recip_band, d_model, dev, seed=seed)
    elif align_mode == "answer_single":
        tgt_use = tgt_ans_real
        jpl_mlps = R2._prewarm_frozen_alignment_heads(e4b_ans_base, tgt_ans_real, recip_band, d_model, dev, seed=seed)

    rng = np.random.default_rng(seed)
    r_rng = np.random.default_rng(seed + 77700)
    r_perm = r_rng.permutation(len(replay_seqs))
    r_cur = 0
    stage_diags: list[dict[str, Any]] = []

    try:
        model.train()
        for stg_idx, stg_s in enumerate(CURRICULUM_STAGES):
            # Coconut rule: reset optimizer cleanly at EVERY curriculum stage!
            opt = torch.optim.AdamW(lora_params, lr=LR, weight_decay=0.01, betas=(0.9, 0.95))
            sched: list[int] = []
            while len(sched) < steps_per_stage * ACCUM:
                sched.extend(rng.permutation(len(records)).tolist())
            sched = sched[: steps_per_stage * ACCUM]

            ce0 = ce_end = al0 = al_end = kl0 = kl_end = 0.0
            for step in range(steps_per_stage):
                frac = step / max(1, steps_per_stage - 1)
                lr_mul = min(1.0, (step + 1) / float(STAGE_WARMUP_STEPS)) * (0.15 + 0.85 * 0.5 * (1.0 + math.cos(math.pi * frac)))
                opt.param_groups[0]["lr"] = LR * lr_mul
                opt.zero_grad(set_to_none=True)

                _set_lora(True)
                step_ce = step_al = 0.0
                for bi in range(ACCUM):
                    inst_idx = sched[step * ACCUM + bi]
                    rec = records[inst_idx]
                    n_lines = rec["n_lines"]
                    k_ct = n_lines if stg_s < 0 else min(int(stg_s), n_lines)
                    suf_ids, colon_rel = rec["stage_suffixes"][k_ct]
                    p_len = len(rec["prompt_ids"])

                    need_al = (align_mode in ("step_real", "step_deranged") and k_ct > 0) or (align_mode == "answer_single")
                    logits, cap = _forward_coconut_train_one(
                        lm, lm_head, softcap, layers, recip_band,
                        rec["prompt_ids"], suf_ids, k_ct, target_embed_norm, pad_ple_1, dev, capture_band=need_al,
                    )
                    # CE loss strictly on suffix tokens ONLY (prompt AND continuous-thought positions masked!)
                    s_start = p_len + k_ct
                    suf_t = torch.tensor(suf_ids, dtype=torch.long, device=dev)
                    ce_v = F.cross_entropy(logits[0, s_start - 1 : s_start - 1 + len(suf_ids), :].float(), suf_t)

                    if need_al:
                        assert jpl_mlps is not None and tgt_use is not None
                        loss_al = logits.new_tensor(0.0, dtype=torch.float32)
                        for rl in recip_band:
                            if align_mode in ("step_real", "step_deranged"):
                                hs = cap[rl][0, p_len : p_len + k_ct, :].float()
                                zs = torch.from_numpy(tgt_use[rl][inst_idx][:k_ct]).to(device=dev, dtype=torch.float32)
                            else:
                                a_pos = s_start + colon_rel
                                hs = cap[rl][0, a_pos : a_pos + 1, :].float()
                                zs = torch.from_numpy(tgt_use[rl][inst_idx]).to(device=dev, dtype=torch.float32)
                            pr = jpl_mlps[rl](hs)
                            loss_al = loss_al + (
                                (1.0 - F.cosine_similarity(pr, zs, dim=-1).mean())
                                + F.mse_loss(F.normalize(pr, dim=-1), F.normalize(zs, dim=-1))
                            ) / float(len(recip_band))
                    else:
                        loss_al = logits.new_tensor(0.0, dtype=torch.float32)

                    ((ce_v + (ALIGN_WEIGHT * loss_al if need_al else 0.0)) / float(ACCUM)).backward()
                    step_ce += float(ce_v.item()) / float(ACCUM)
                    step_al += float(loss_al.item()) / float(ACCUM)
                    del logits, cap, ce_v, loss_al, suf_t

                # Replay KL beta = 1.0 (exact Item 161 / R2 anchor)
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
                    if stg_idx == 0 and step == 0:
                        assert float(kl_v.item()) < 1e-4
                    (BETA_KL * kl_v / float(ACCUM)).backward()
                    step_kl += float(kl_v.item()) / float(ACCUM)
                    del r_inp, b_logp, b_p, a_logp, kl_v

                torch.nn.utils.clip_grad_norm_(lora_params, 1.0)
                opt.step()
                if step == 0:
                    ce0, al0, kl0 = step_ce, step_al, step_kl
                ce_end, al_end, kl_end = step_ce, step_al, step_kl
                if (step + 1) % 50 == 0 or (step + 1) == steps_per_stage:
                    print(
                        f"  [ITEM167_R3:{arm_name} s={seed} stg={stg_s}] step {step+1:3d}/{steps_per_stage} "
                        f"| ce={step_ce:.4f} al={step_al:.4f} kl={step_kl:.4f} ({time.time()-t0:.1f}s)",
                        flush=True,
                    )
            stage_diags.append(
                {
                    "stage_s": "all" if stg_s < 0 else int(stg_s),
                    "ce_start": round(ce0, 5), "ce_end": round(ce_end, 5),
                    "align_start": round(al0, 5), "align_end": round(al_end, 5),
                    "kl_start": round(kl0, 5), "kl_end": round(kl_end, 5),
                }
            )
            del opt
            torch.cuda.empty_cache()

        state = {n: {"lora_A": w.lora_A.detach().cpu(), "lora_B": w.lora_B.detach().cpu(), "scale": float(w.scale)} for n, _, _, w in wrappers}
    finally:
        model.eval()
        S4._detach_e4b_lora(wrappers)
        if jpl_mlps is not None:
            del jpl_mlps
        gc.collect()
        torch.cuda.empty_cache()

    fro = math.sqrt(sum(float((v["lora_B"].float() @ v["lora_A"].float()).pow(2).sum().item()) * (v["scale"] ** 2) for v in state.values()))
    return state, {
        "arm": arm_name, "align_mode": align_mode, "seed": int(seed),
        "total_steps": int(len(CURRICULUM_STAGES) * steps_per_stage),
        "stage_diagnostics": stage_diags, "fro": round(fro, 5), "elapsed_sec": round(time.time() - t0, 1),
    }


@torch.no_grad()
def _generate_latent_one(
    lm, lm_head, softcap: float | None, tok, prompt_text: str, n_thoughts: int,
    target_embed_norm: float, pad_ple_1: torch.Tensor | None, dev: torch.device,
    use_kv_cache: bool, max_ans_tokens: int = 16,
) -> tuple[str, list[int], int]:
    """Run `n_thoughts` continuous thoughts (recording top-1 decoded token ID at each thought for
    logit-lens diagnostics!), then greedy-generate up to `max_ans_tokens` answer tokens."""
    bos_id = tok.bos_token_id
    eos_id = int(tok.eos_token_id) if tok.eos_token_id is not None else -1
    p_ids = tok.encode(prompt_text, add_special_tokens=False)
    if bos_id is not None and (not p_ids or p_ids[0] != int(bos_id)):
        p_ids = [int(bos_id)] + p_ids
    has_ple = pad_ple_1 is not None
    p_t = torch.tensor([p_ids], dtype=torch.long, device=dev)

    thought_top1_ids: list[int] = []
    gen_ids: list[int] = []

    amp_ctx = (lambda: torch.autocast("cuda", dtype=torch.bfloat16)) if dev.type == "cuda" else contextlib.nullcontext
    with amp_ctx():
        cur_emb = lm.embed_tokens(p_t)
        cur_ple = lm.get_per_layer_inputs(p_t, None) if has_ple else None

        if use_kv_cache:
            out = lm(inputs_embeds=cur_emb, per_layer_inputs=cur_ple, use_cache=True)
            pkv = out.past_key_values
            h_last = out.last_hidden_state[:, -1:, :]
            for _j in range(n_thoughts):
                ct_j = _rescale_continuous_thought(h_last, target_embed_norm)
                out = lm(inputs_embeds=ct_j, per_layer_inputs=pad_ple_1, past_key_values=pkv, use_cache=True)
                pkv = out.past_key_values
                h_last = out.last_hidden_state[:, -1:, :]
                thought_top1_ids.append(int(torch.argmax(lm_head(h_last[0, 0]), dim=-1).item()))
            # Greedy text decoding after the final continuous thought
            for _t in range(max_ans_tokens):
                nxt_id = int(torch.argmax(lm_head(h_last[0, 0]), dim=-1).item())
                gen_ids.append(nxt_id)
                if nxt_id == eos_id:
                    break
                txt_so_far = tok.decode(gen_ids, skip_special_tokens=True)
                if "\n" in txt_so_far and len(txt_so_far.strip()) > 0:
                    break
                nt = torch.tensor([[nxt_id]], dtype=torch.long, device=dev)
                out = lm(
                    inputs_embeds=lm.embed_tokens(nt),
                    per_layer_inputs=(lm.get_per_layer_inputs(nt, None) if has_ple else None),
                    past_key_values=pkv,
                    use_cache=True,
                )
                pkv = out.past_key_values
                h_last = out.last_hidden_state[:, -1:, :]
        else:
            for _j in range(n_thoughts):
                out = lm(inputs_embeds=cur_emb, per_layer_inputs=cur_ple, use_cache=False)
                ct_j = _rescale_continuous_thought(out.last_hidden_state[:, -1:, :], target_embed_norm)
                cur_emb = torch.cat([cur_emb, ct_j], dim=1)
                if has_ple:
                    cur_ple = torch.cat([cur_ple, pad_ple_1], dim=1)
                out_ct = lm(inputs_embeds=cur_emb, per_layer_inputs=cur_ple, use_cache=False)
                h_last = out_ct.last_hidden_state[:, -1:, :]
                thought_top1_ids.append(int(torch.argmax(lm_head(h_last[0, 0]), dim=-1).item()))
            if n_thoughts == 0:
                h_last = lm(inputs_embeds=cur_emb, per_layer_inputs=cur_ple, use_cache=False).last_hidden_state[:, -1:, :]
            for _t in range(max_ans_tokens):
                nxt_id = int(torch.argmax(lm_head(h_last[0, 0]), dim=-1).item())
                gen_ids.append(nxt_id)
                if nxt_id == eos_id:
                    break
                txt_so_far = tok.decode(gen_ids, skip_special_tokens=True)
                if "\n" in txt_so_far and len(txt_so_far.strip()) > 0:
                    break
                nt = torch.tensor([[nxt_id]], dtype=torch.long, device=dev)
                cur_emb = torch.cat([cur_emb, lm.embed_tokens(nt)], dim=1)
                if has_ple:
                    cur_ple = torch.cat([cur_ple, lm.get_per_layer_inputs(nt, None)], dim=1)
                h_last = lm(inputs_embeds=cur_emb, per_layer_inputs=cur_ple, use_cache=False).last_hidden_state[:, -1:, :]

    return tok.decode(gen_ids, skip_special_tokens=True), thought_top1_ids, len(gen_ids)


def _parse_latent_answer(gen_text: str) -> int | None:
    for ln in gen_text.splitlines():
        m = T1C.ANS_LINE_RE.match(ln)
        if m is not None:
            return int(m.group(1))
    return T1C.parse_direct_answer(gen_text)


def _eval_r3_latent_full(
    model, tok, ds: dict[str, Any], target_embed_norm: float, ple_placeholder_id: int, dev: torch.device, use_kv_cache: bool
) -> dict[int, dict[str, Any]]:
    lm, lm_head, softcap = _get_text_lm_and_head(model)
    has_ple = bool(getattr(lm, "hidden_size_per_layer_input", 0))
    pad_ple_1 = lm.get_per_layer_inputs(torch.tensor([[ple_placeholder_id]], dtype=torch.long, device=dev), None).detach() if has_ple else None
    fewshot = ds["fewshot"]
    out: dict[int, dict[str, Any]] = {}

    for L in T1C.TEST_LENGTHS:
        items = ds["test_by_len"][L]
        swaps = ds["swap_by_len"][L]
        n_thoughts = 2 * (L - 1)  # c = 1 continuous thought per written trace line

        preds: list[int | None] = []
        toks_used: list[int] = []
        ll_first_char_hits = 0
        ll_first_digit_hits = 0
        ll_total_thoughts = 0

        for it in items:
            pt = T1C.build_trace_prompt(it["problem"], fewshot)
            txt, top1_ids, n_gen = _generate_latent_one(lm, lm_head, softcap, tok, pt, n_thoughts, target_embed_norm, pad_ple_1, dev, use_kv_cache)
            preds.append(_parse_latent_answer(txt))
            toks_used.append(n_gen)
            # Logit-lens check: compare thought j's top-1 token against line j's correct value's first token!
            v = T1C.verify_trace_and_extract_spans(it["gold_trace"], it)
            spans = R1B._locate_step_value_token_spans(tok, pt, v["clean_trace"], v["step_val_char_spans"])
            fids_g = spans[0]["full_ids"]
            assert len(spans) == len(top1_ids) == n_thoughts
            for sp, pred_tid in zip(spans, top1_ids):
                val = int(sp["running_val"])
                first_char_tid = int(fids_g[sp["digit_toks"][0]])
                first_dig_tid = int(fids_g[sp["digit_toks"][1] if val < 0 else sp["digit_toks"][0]])
                ll_first_char_hits += int(pred_tid == first_char_tid)
                ll_first_digit_hits += int(pred_tid == first_dig_tid)
                ll_total_thoughts += 1

        lat_h = np.array([1 if (p is not None and p == int(it["answer"])) else 0 for p, it in zip(preds, items)], dtype=np.uint8)
        sc = T1C.compute_shortcut_metrics(preds, items)

        sw_preds: list[int | None] = []
        for sw in swaps:
            pt = T1C.build_trace_prompt(sw["problem"], fewshot)
            txt, _t1, _ng = _generate_latent_one(lm, lm_head, softcap, tok, pt, n_thoughts, target_embed_norm, pad_ple_1, dev, use_kv_cache)
            sw_preds.append(_parse_latent_answer(txt))
        sw_orig_h = np.array([1 if (p is not None and p == int(sw["orig_answer"])) else 0 for p, sw in zip(sw_preds, swaps)], dtype=np.uint8)
        sw_new_h = np.array([1 if (p is not None and p == int(sw["swapped_answer"])) else 0 for p, sw in zip(sw_preds, swaps)], dtype=np.uint8)

        out[L] = {
            "latent_hit": lat_h,
            "latent_shortcuts": sc,
            "swap_orig_hit": sw_orig_h,
            "swap_new_hit": sw_new_h,
            "thoughts_used": int(n_thoughts),
            "mean_gen_tokens": round(float(np.mean(toks_used)), 3),
            "logit_lens_value_first_token_top1": round(ll_first_char_hits / float(max(1, ll_total_thoughts)), 5),
            "logit_lens_value_first_digit_top1": round(ll_first_digit_hits / float(max(1, ll_total_thoughts)), 5),
            "n_thoughts_scored": int(ll_total_thoughts),
        }
    return out


def select_r3_primary_length(e0_mean_acc_by_len: dict[int, float]) -> int:
    """Locked rule (Referee Note 20:40 PT): longest test length where e0's latent accuracy >= 0.10, else L=4."""
    for L in sorted(e0_mean_acc_by_len.keys(), reverse=True):
        if float(e0_mean_acc_by_len[L]) >= PRIMARY_LENGTH_E0_MIN_ACC:
            return int(L)
    return 4


def classify_r3_locked_reading(
    primary_L: int,
    e1_vs_e0: dict[str, Any],
    e1_vs_e2: dict[str, Any],
    e1_vs_e3: dict[str, Any],
    e2_vs_e0: dict[str, Any],
    e3_vs_e0: dict[str, Any],
    e1_swap_gap: float,
    e1_nll_deltas: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """Locked reading (verbatim from Referee Note 2026-12-02 20:40 PT, fixed BEFORE R3 runs)."""
    max_nll_delta = max(float(e1_nll_deltas[k]["mean"]) for k in ("wm380", "fl295", "brand_new"))
    any_nll_sig = any(float(e1_nll_deltas[k]["mean"]) > NLL_DAMAGE_MAX_NATS and bool(e1_nll_deltas[k]["sig_gt_0"]) for k in ("wm380", "fl295", "brand_new"))
    no_nll_damage = (max_nll_delta <= NLL_DAMAGE_MAX_NATS) and (not any_nll_sig)

    e1_gt_e0 = bool(e1_vs_e0["ci95"][0] > 0.0)
    e1_gt_e2 = bool(e1_vs_e2["ci95"][0] > 0.0)
    e1_gt_e3 = bool(e1_vs_e3["ci95"][0] > 0.0)
    e2_gt_e0 = bool(e2_vs_e0["ci95"][0] > 0.0)
    e3_gt_e0 = bool(e3_vs_e0["ci95"][0] > 0.0)
    swap_ok = float(e1_swap_gap) >= SWAP_GAP_MIN

    if e1_gt_e0 and e1_gt_e2 and swap_ok and no_nll_damage:
        if e3_gt_e0 and (not e1_gt_e3):
            verdict = "One aligned point is enough"
        else:
            verdict = "The teacher's reasoning trajectory transfers into latent steps"
    elif e1_gt_e0 and e3_gt_e0 and (not e1_gt_e3) and no_nll_damage:
        verdict = "One aligned point is enough"
    elif e1_gt_e0 and e2_gt_e0 and (not e1_gt_e2) and no_nll_damage:
        verdict = "Extra state loss helps, content does not matter"
    elif not e1_gt_e0:
        verdict = "The curriculum does the work"
    else:
        verdict = "mixed, not classified"

    return {
        "locked_reading": verdict,
        "primary_length": int(primary_L),
        "e1_gt_e0_ci95": e1_gt_e0,
        "e1_gt_e2_ci95": e1_gt_e2,
        "e1_gt_e3_ci95": e1_gt_e3,
        "e2_gt_e0_ci95": e2_gt_e0,
        "e3_gt_e0_ci95": e3_gt_e0,
        "e1_swap_gap": round(float(e1_swap_gap), 5),
        "swap_gap_ge_0p15": swap_ok,
        "no_nll_damage": bool(no_nll_damage),
        "max_nll_delta_nats": round(max_nll_delta, 6),
    }


def _self_test() -> None:
    from transformers.models.gemma4.configuration_gemma4 import Gemma4TextConfig
    from transformers.models.gemma4.modeling_gemma4 import Gemma4ForCausalLM

    torch.manual_seed(167300)
    cfg = Gemma4TextConfig(
        vocab_size=256, hidden_size=64, intermediate_size=128, num_hidden_layers=4,
        num_attention_heads=4, num_key_value_heads=2, head_dim=16, global_head_dim=16,
        hidden_size_per_layer_input=16, num_kv_shared_layers=2, sliding_window=32,
        layer_types=["sliding_attention", "full_attention", "sliding_attention", "full_attention"],
        pad_token_id=0, bos_token_id=2, eos_token_id=1, final_logit_softcapping=30.0,
    )
    m = Gemma4ForCausalLM(cfg).eval()
    dev = torch.device("cpu")
    eq = verify_gemma4_ct_input_path_equivalence(m, [2, 10, 20, 30, 40, 50, 60, 70], dev, tol_full=1e-6, tol_inc=1e-5)
    assert eq["full_seq_parity_passed"] and eq["incremental_kv_cache_parity_passed"]

    # End-to-end Coconut differentiable train forward + backward on Gemma4 with PLE + KV-sharing!
    lm, lm_head, softcap = _get_text_lm_and_head(m)
    pad_ple_1 = lm.get_per_layer_inputs(torch.tensor([[0]], dtype=torch.long), None).detach()
    m.train()
    lg_ct, cap_ct = _forward_coconut_train_one(lm, lm_head, softcap, lm.layers, (1, 2), [2, 10, 20, 30], [40, 50, 60], 2, 8.0, pad_ple_1, dev, capture_band=True)
    assert lg_ct.shape == (1, 9, 256) and cap_ct[1].shape == (1, 9, 64)
    loss_t = F.cross_entropy(lg_ct[0, 5:8], torch.tensor([40, 50, 60])) + cap_ct[1][0, 4:6].pow(2).mean()
    loss_t.backward()
    assert sum(p.grad.norm().item() for p in m.parameters() if p.grad is not None) > 0.0

    # Test primary length rule & all 4 locked reading branches
    assert select_r3_primary_length({2: 0.9, 3: 0.8, 4: 0.6, 6: 0.2, 8: 0.12, 12: 0.05, 16: 0.02}) == 8
    assert select_r3_primary_length({2: 0.05, 3: 0.03, 4: 0.02, 6: 0.01, 8: 0.0, 12: 0.0, 16: 0.0}) == 4
    good_nll = {k: {"mean": 0.001, "sig_gt_0": False} for k in ("wm380", "fl295", "brand_new")}
    pos, zero = {"ci95": [0.05, 0.25]}, {"ci95": [-0.05, 0.05]}
    assert classify_r3_locked_reading(8, pos, pos, pos, zero, zero, 0.40, good_nll)["locked_reading"] == "The teacher's reasoning trajectory transfers into latent steps"
    assert classify_r3_locked_reading(8, pos, pos, zero, zero, pos, 0.40, good_nll)["locked_reading"] == "One aligned point is enough"
    assert classify_r3_locked_reading(8, pos, zero, pos, pos, zero, 0.40, good_nll)["locked_reading"] == "Extra state loss helps, content does not matter"
    assert classify_r3_locked_reading(8, zero, zero, zero, zero, zero, 0.40, good_nll)["locked_reading"] == "The curriculum does the work"
    print(
        f"[ITEM167_R3_SELF_TEST] PASS | Gemma4 PLE+KV-share equivalence: full={eq['full_seq_inputs_embeds_plus_ple_max_abs_diff']} "
        f"inc={eq['incremental_kv_cache_max_abs_diff']} | all 4 locked reading branches verified"
    )


def main() -> None:
    repo_root = Path(__file__).resolve().parents[5]
    ap = argparse.ArgumentParser(description="Item 167 R3 (T1c): Continuous-thought reasoning transfer (Coconut/CODI, E4B base)")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--r0-pack-npz", type=Path, default=repo_root.parent / "item167_t1c_out" / "item167_t1c_r0_teacher_pack_local.npz")
    ap.add_argument("--r2-report-json", type=Path, default=SCRIPT_DIR.parent / "v4_reasoning_unlock" / "exploratory_item167_t1c_r2_trajectory_transfer_report.json")
    ap.add_argument("--replay-buffer-npz", type=Path, required=False)
    ap.add_argument("--eval-donors-npz", type=Path, required=False)
    ap.add_argument("--brand-new-jsonl", type=Path, required=False)
    ap.add_argument("--teacher-band", type=str, default=",".join(map(str, DEFAULT_DONOR_BAND)))
    ap.add_argument("--student-band", type=str, default=",".join(map(str, DEFAULT_RECIP_BAND)))
    ap.add_argument("--steps-per-stage", type=int, default=N_STEPS_PER_STAGE)
    ap.add_argument("--out-dir", type=Path, default=repo_root.parent / "item167_t1c_out" / "r3")
    ap.add_argument("--out-json", type=Path, default=SCRIPT_DIR.parent / "v4_reasoning_unlock" / "exploratory_item167_t1c_r3_continuous_thought_report.json")
    args = ap.parse_args()

    if args.self_test:
        _self_test()
        return

    assert torch.cuda.is_available() and args.replay_buffer_npz and args.eval_donors_npz and args.brand_new_jsonl
    t0_all = time.time()
    hf_token = os.environ.get("HF_TOKEN") or None
    donor_band = tuple(int(x) for x in args.teacher_band.split(","))
    recip_band = tuple(int(x) for x in args.student_band.split(","))

    ds = T1C.generate_item167_t1c_datasets()
    r0_pack_sha = _sha256_file(args.r0_pack_npz)
    pack = dict(np.load(args.r0_pack_npz, allow_pickle=False))
    assert ds["manifest"]["sha256"]["fit"] == str(pack["fit_dataset_sha256"])

    model, tok, rev_e4b = PB._load_model_bf16(STUDENT_HF_ID, hf_token)
    dev = next(model.parameters()).device
    pad_id = int(tok.pad_token_id) if tok.pad_token_id is not None else int(tok.eos_token_id)
    ple_placeholder_id = int(tok.pad_token_id)
    assert tok.decode([ple_placeholder_id]) == PLE_PLACEHOLDER_TOKEN_NAME
    layers, emb = PB._find_decoder_layers_and_embed(model)
    d_model = int(emb.weight.shape[1])

    # Build fit records & teacher targets from saved R0 pack
    records, t_step_acts, t_ans_acts = _build_fit_r3_records(tok, ds, pack, donor_band)
    fit_lengths = np.array([r["length"] for r in records], dtype=np.int16)
    del pack
    gc.collect()

    # Mandatory startup equivalence self-test on REAL Gemma-4-E4B weights BEFORE any training!
    eq_check = verify_gemma4_ct_input_path_equivalence(model, records[0]["full_ids"][:128], dev, tol_full=5e-2, tol_inc=1e-1)
    use_kv_cache = bool(eq_check["incremental_kv_cache_parity_passed"])
    print(f"[ITEM167_R3] REAL E4B equivalence self-test: {eq_check} | use_kv_cache={use_kv_cache}", flush=True)

    target_embed_norm, base_h_norm, e4b_step_base, e4b_ans_base = _capture_e4b_base_norms_and_prewarm_acts(model, layers, records, recip_band, dev)
    mean_rescale_factor = target_embed_norm / max(1e-6, base_h_norm)
    print(
        f"[ITEM167_R3] target_embed_norm={target_embed_norm:.4f} base_h_norm={base_h_norm:.4f} "
        f"mean_rescale_factor={mean_rescale_factor:.5f} ple_placeholder={PLE_PLACEHOLDER_TOKEN_NAME!r} (id={ple_placeholder_id})",
        flush=True,
    )

    # Fit Whitened Procrustes (alpha=0.25, gamma=0.02) for step pre-value (`e1`/`e2`) and Answer ':' (`e3`)
    d_idx_map = [donor_band[int(round((len(donor_band) - 1) * (j / float(max(1, len(recip_band) - 1)))))] for j in range(len(recip_band))]
    same_len_perm = R2._build_same_length_derangement(fit_lengths, seed=167953)
    tgt_step_real, tgt_step_der, tgt_ans_real = {}, {}, {}
    for rl, dl in zip(recip_band, d_idx_map):
        mp_st = I156._fit_whitened_procrustes(np.concatenate(t_step_acts[dl], axis=0), np.concatenate(e4b_step_base[rl], axis=0), alpha=WHITEN_ALPHA, gamma=WHITEN_GAMMA)
        mapped_st = [I156._apply_map(a, mp_st).astype(np.float16) for a in t_step_acts[dl]]
        tgt_step_real[rl] = mapped_st
        tgt_step_der[rl] = [mapped_st[int(same_len_perm[i])] for i in range(len(records))]
        mp_an = I156._fit_whitened_procrustes(np.concatenate(t_ans_acts[dl], axis=0), np.concatenate(e4b_ans_base[rl], axis=0), alpha=WHITEN_ALPHA, gamma=WHITEN_GAMMA)
        tgt_ans_real[rl] = [I156._apply_map(a, mp_an).astype(np.float16) for a in t_ans_acts[dl]]
    del t_step_acts, t_ans_acts
    gc.collect()

    # Replay & NLL suites (exact R2 setup)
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

    base_nll = _eval_nll_all()

    # Load R2 arm (a) written reference & untouched E4B direct reference if R2 report exists
    r2_ref_summary = None
    if args.r2_report_json is not None and args.r2_report_json.exists():
        r2_rep = json.loads(args.r2_report_json.read_text(encoding="utf-8"))
        r2_ref_summary = {
            "r2_report_sha256": _sha256_file(args.r2_report_json),
            "r2_arm_a_worked_final_by_length": {
                f"L{L}": r2_rep["arms_abc_for_locked_reading"]["a_trace_ce_only"]["by_length"][f"L{L}"]["worked_final_3seed_mean"]
                for L in T1C.TEST_LENGTHS
            },
            "untouched_e4b_direct_by_length": {
                f"L{L}": r2_rep["untouched_e4b_base"]["by_length"][f"L{L}"]["direct_acc"]
                for L in T1C.TEST_LENGTHS
            },
        }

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
            return {
                "latent": _eval_r3_latent_full(model, tok, ds, target_embed_norm, ple_placeholder_id, dev, use_kv_cache),
                "nll": _eval_nll_all(),
                "toggle_guard_max_kl": round(max_kl, 8),
            }
        finally:
            model.eval()
            S4._detach_e4b_lora(wrappers)
            gc.collect()
            torch.cuda.empty_cache()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    arm_evals, arm_diags = {}, {}
    for arm_name, align_mode in ARMS_R3:
        evs_a, dgs_a = [], []
        for sd in SEEDS:
            ckpt_p = args.out_dir / f"item167_t1c_r3_{arm_name}_s{sd}.pt"
            if ckpt_p.exists():
                ck = torch.load(ckpt_p, map_location="cpu", weights_only=False)
                state, diag = ck["adapter_state"], ck["diag"]
            else:
                state, diag = _train_r3_one_seed(
                    model, layers, d_model, records, e4b_step_base, e4b_ans_base,
                    tgt_step_real, tgt_step_der, tgt_ans_real, recip_band,
                    target_embed_norm, ple_placeholder_id, replay_seqs, prompt_lens, pad_id, dev,
                    arm_name=arm_name, align_mode=align_mode, seed=sd, steps_per_stage=args.steps_per_stage,
                )
                torch.save({"adapter_state": state, "diag": diag}, ckpt_p)
            evs_a.append(_eval_adapter_state(state, f"{arm_name}_s{sd}"))
            dgs_a.append(diag)
        arm_evals[arm_name], arm_diags[arm_name] = evs_a, dgs_a

    def _summarize_r3_arm(arm_name: str, evs: list[dict[str, Any]], dgs: list[dict[str, Any]]) -> dict[str, Any]:
        by_len = {}
        for L in T1C.TEST_LENGTHS:
            lat_m = np.mean([e["latent"][L]["latent_hit"].astype(np.float64) for e in evs], axis=0)
            sw_orig = np.mean([e["latent"][L]["swap_orig_hit"].astype(np.float64) for e in evs], axis=0)
            sw_new = np.mean([e["latent"][L]["swap_new_hit"].astype(np.float64) for e in evs], axis=0)
            by_len[f"L{L}"] = {
                "latent_acc_3seed_mean": round(float(lat_m.mean()), 5),
                "latent_acc_per_seed": [round(float(e["latent"][L]["latent_hit"].mean()), 5) for e in evs],
                "swap_gap": S0._paired_boot_diff_ci(lat_m, sw_orig, _det_seed(f"167r3|{arm_name}|L{L}|sw")),
                "swap_new_acc": round(float(sw_new.mean()), 5),
                "thoughts_used": int(evs[0]["latent"][L]["thoughts_used"]),
                "mean_gen_tokens_3seed": round(float(np.mean([e["latent"][L]["mean_gen_tokens"] for e in evs])), 3),
                "logit_lens_value_first_token_top1_3seed": round(float(np.mean([e["latent"][L]["logit_lens_value_first_token_top1"] for e in evs])), 5),
                "logit_lens_value_first_digit_top1_3seed": round(float(np.mean([e["latent"][L]["logit_lens_value_first_digit_top1"] for e in evs])), 5),
                "shortcuts_per_seed": [e["latent"][L]["latent_shortcuts"] for e in evs],
            }
        return {
            "arm": arm_name,
            "by_length": by_len,
            "nll_delta_vs_untouched": {k: R2._paired_t_ci95_3seeds([e["nll"][k] - base_nll[k] for e in evs]) for k in ("wm380", "fl295", "brand_new")},
            "train_diagnostics_per_seed": dgs,
            "toggle_guard_max_kl": max(e["toggle_guard_max_kl"] for e in evs),
        }

    arms_summary = {an: _summarize_r3_arm(an, arm_evals[an], arm_diags[an]) for an, _ in ARMS_R3}

    def _paired(ah: str, al: str) -> dict[int, dict[str, Any]]:
        return {
            L: S0._paired_boot_diff_ci(
                np.mean([e["latent"][L]["latent_hit"].astype(np.float64) for e in arm_evals[ah]], axis=0),
                np.mean([e["latent"][L]["latent_hit"].astype(np.float64) for e in arm_evals[al]], axis=0),
                _det_seed(f"167r3|{ah}_vs_{al}|L{L}"),
            )
            for L in T1C.TEST_LENGTHS
        }

    p_e1_e0 = _paired("e1_coconut_plus_step_align", "e0_coconut_curriculum_only")
    p_e1_e2 = _paired("e1_coconut_plus_step_align", "e2_coconut_plus_step_align_deranged")
    p_e1_e3 = _paired("e1_coconut_plus_step_align", "e3_codi_single_point_answer")
    p_e2_e0 = _paired("e2_coconut_plus_step_align_deranged", "e0_coconut_curriculum_only")
    p_e3_e0 = _paired("e3_codi_single_point_answer", "e0_coconut_curriculum_only")

    e0_means = {L: float(arms_summary["e0_coconut_curriculum_only"]["by_length"][f"L{L}"]["latent_acc_3seed_mean"]) for L in T1C.TEST_LENGTHS}
    primary_L = select_r3_primary_length(e0_means)
    e1_sg_primary = float(arms_summary["e1_coconut_plus_step_align"]["by_length"][f"L{primary_L}"]["swap_gap"]["diff"])
    reading = classify_r3_locked_reading(
        primary_L, p_e1_e0[primary_L], p_e1_e2[primary_L], p_e1_e3[primary_L],
        p_e2_e0[primary_L], p_e3_e0[primary_L], e1_sg_primary,
        arms_summary["e1_coconut_plus_step_align"]["nll_delta_vs_untouched"],
    )

    e1_vs_r2a_unlabelled = None
    if r2_ref_summary is not None:
        e1_vs_r2a_unlabelled = {
            "label": None,
            "note": "Reported without a label per Referee Note 2026-12-02 20:40 PT.",
            "by_length": {
                f"L{L}": {
                    "e1_latent_3seed_mean": arms_summary["e1_coconut_plus_step_align"]["by_length"][f"L{L}"]["latent_acc_3seed_mean"],
                    "r2_arm_a_written_3seed_mean": r2_ref_summary["r2_arm_a_worked_final_by_length"][f"L{L}"],
                    "e1_minus_r2_arm_a": round(
                        float(arms_summary["e1_coconut_plus_step_align"]["by_length"][f"L{L}"]["latent_acc_3seed_mean"])
                        - float(r2_ref_summary["r2_arm_a_worked_final_by_length"][f"L{L}"]),
                        5,
                    ),
                    "untouched_e4b_direct": r2_ref_summary["untouched_e4b_direct_by_length"][f"L{L}"],
                }
                for L in T1C.TEST_LENGTHS
            },
        }

    report = {
        "status": "EXPLORATORY_UNREGISTERED",
        "item": "item167_t1c_r3_continuous_thought_reasoning_transfer",
        "source_directive": "REFEREE NOTE 2026-12-02 20:40 PT (BENJAMIN APPROVED Item 167 R3 arms e0-e3 ONLY, next G4 session after R1c + R2)",
        "script_sha256": _sha256_file(Path(__file__).resolve()),
        "r0_pack_sha256": r0_pack_sha,
        "replay_buffer_sha256": replay_sha,
        "continuous_thought_input_path": {
            "thought_source": "E4B post-final-norm last_hidden_state (lm.norm output)",
            "target_embed_norm_fit_traces": round(target_embed_norm, 5),
            "base_post_norm_hidden_mean_norm": round(base_h_norm, 5),
            "empirical_mean_rescale_factor": round(mean_rescale_factor, 5),
            "ple_placeholder_token": PLE_PLACEHOLDER_TOKEN_NAME,
            "ple_placeholder_token_id": int(ple_placeholder_id),
            "thoughts_per_written_line_c": 1,
            "thoughts_formula_t1c": "2 * (L - 1) written trace lines (L=2->2, 3->4, 4->6, 6->10, 8->14, 12->22, 16->30)",
            "startup_equivalence_self_test": eq_check,
        },
        "hyperparameters": {
            "seeds": list(SEEDS), "curriculum_stages": ["0", "2", "4", "all"], "optimizer_reset_each_stage": True,
            "steps_per_stage": int(args.steps_per_stage), "total_steps_equal_all_arms": int(4 * args.steps_per_stage),
            "stage_warmup": STAGE_WARMUP_STEPS, "accum": ACCUM, "lr": LR, "kl_beta": BETA_KL,
            "align_weight": ALIGN_WEIGHT, "whiten_alpha": WHITEN_ALPHA, "whiten_gamma": WHITEN_GAMMA,
            "donor_band": list(donor_band), "recip_band": list(recip_band), "n_fit_kept_traces": len(records),
        },
        "untouched_e4b_nll": {k: round(v, 5) for k, v in base_nll.items()},
        "r2_written_reference": r2_ref_summary,
        "arms": arms_summary,
        "paired_contrasts_latent": {
            "e1_minus_e0": {f"L{L}": p_e1_e0[L] for L in T1C.TEST_LENGTHS},
            "e1_minus_e2": {f"L{L}": p_e1_e2[L] for L in T1C.TEST_LENGTHS},
            "e1_minus_e3": {f"L{L}": p_e1_e3[L] for L in T1C.TEST_LENGTHS},
            "e2_minus_e0": {f"L{L}": p_e2_e0[L] for L in T1C.TEST_LENGTHS},
            "e3_minus_e0": {f"L{L}": p_e3_e0[L] for L in T1C.TEST_LENGTHS},
        },
        "locked_reading": reading,
        "e1_vs_r2_arm_a_written_unlabelled": e1_vs_r2a_unlabelled,
        "elapsed_s": round(time.time() - t0_all, 1),
    }

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"[ITEM167_R3] DONE_OK json={args.out_json.name} sha={_sha256_file(args.out_json)[:12]} reading={reading['locked_reading']!r}", flush=True)


if __name__ == "__main__":
    main()
