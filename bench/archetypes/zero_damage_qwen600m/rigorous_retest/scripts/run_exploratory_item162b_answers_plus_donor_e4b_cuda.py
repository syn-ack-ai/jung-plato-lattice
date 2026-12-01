#!/usr/bin/env python3
"""
Exploratory Item 162b (Referee Note 2026-12-01 12:50 PT Section B — Author-Approved New Arm Pair on E4B Base):
  Tests the sixth cell of the 2x3 Author's Guess Grid ("answer-token shapes / answer training"):
    - `answers_plus_donor`: exact Item 162 arm b on `google/gemma-4-E4B` base (`S4._attach_e4b_lora` on L2..L41,
      which covers L2..L19, lr=1.5e-4, 3 passes over 268 fit items x 2 orders = 536 prompt instances, batch=4 accum
      -> 402 steps, replay KL beta=1.0, seeds 101..103), PLUS the Item 157 part 3b candidate-token alignment loss
      on the SAME fit prompts (donor = base `google/gemma-4-31B` L29..L33 zero-shot prompt, recipient = E4B L14..L19,
      whitened Procrustes alpha=0.5 gamma=0.02, weight = 0.40 = Item 157 part 3b's exact `JPL_WEIGHT`).
    - `answers_plus_donor_shuffled`: identical, donor states shuffled across fit items by the exact Item 157 part 3b
      derangement rule.
    - Comparison arm: Item 162 arm b (`teacher_fewshot`) saved `.pt` adapters on the exact same seeds `101..103`
      (reloaded with verified toggle guard, zero extra arm b training).

STATUS: EXPLORATORY_UNREGISTERED (AUTHOR-APPROVED TRAINING for these two arms via 2026-12-01 12:50 PT Section B;
pre-committed BEFORE running; base models ONLY; zero ARN text stored in JSON/git; saves per-item answers in BOTH
answer orders to outside-git NPZ).

Locked Reading (2026-12-01 12:50 PT Section B):
  - "donor states help at the answer" ONLY IF `answers_plus_donor` beats BOTH arm b (`teacher_fewshot`) AND
    its shuffled twin (`answers_plus_donor_shuffled`) on test `far_vs_far` OR `far_vs_near` AND on
    `StoryAnalogy` OR `Item 108d` (all or adv), 95% CIs strictly > 0, with no next-word NLL damage.
  - "an extra state loss helps, content does not matter" if both `answers_plus_donor` and its twin beat arm b
    with no separation between `answers_plus_donor` and its twin.
  - "answers alone do the work" otherwise.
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
N_EPOCHS = I162.N_EPOCHS       # 3 passes over 536 prompt instances = 1,608 / 4 = 402 steps
BETA_KL = I162.BETA_KL         # 1.0
DONOR_ALIGN_W = I157.JPL_WEIGHT  # 0.40 (exact Item 157 part 3b weight)
LR = I162.LR                   # 1.5e-4
WARMUP_STEPS = I162.WARMUP_STEPS  # 32
PARTITIONS = I162.PARTITIONS


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _det_seed(tag: str) -> int:
    return int(hashlib.sha256(tag.encode()).hexdigest()[:8], 16) % (2**31 - 1)


def _train_answers_plus_donor_one_seed(
    model,
    layers,
    fit_prompts_with_pos: list[tuple[list[int], list[int]]],
    p_true_vec: np.ndarray,
    target_by_layer: dict[int, list[np.ndarray]],
    tok_A: int,
    tok_B: int,
    replay_seqs: np.ndarray,
    prompt_lens: np.ndarray,
    pad_id: int,
    dev,
    seed: int,
    grad_ckpt: bool = True,
):
    """Exact Item 162 arm b training on E4B base (`S4._attach_e4b_lora` L2..L41, lr=1.5e-4, 3 passes x 536 instances,
    batch=4 accum -> 402 steps, replay KL beta=1.0) PLUS Item 157 part 3b candidate-token alignment loss at
    RECIP_BAND (L14..L19) on the exact same fit prompts (`weight = 0.40`, `1 - cos + mse`)."""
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

    # Build 536 (prompt_idx, target_pA) instances matching Item 162 exactly
    instances = []
    for i in range(len(p_true_vec)):
        pt = float(p_true_vec[i])
        instances.append((2 * i, pt))           # order AB: A = true analogy
        instances.append((2 * i + 1, 1.0 - pt)) # order BA: A = distractor

    total_steps = (len(instances) * N_EPOCHS) // 4  # 402 steps
    opt = torch.optim.AdamW(lora_params, lr=LR, weight_decay=0.01)
    rng = np.random.default_rng(seed + 7100)
    kl_rng = np.random.default_rng(seed + 22000)
    n_rep = len(replay_seqs)
    rep_perm, rep_cur = kl_rng.permutation(n_rep), 0

    if grad_ckpt and hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable()

    ce0, kl0, al0 = 0.0, 0.0, 0.0
    ce_end, kl_end, al_end = 0.0, 0.0, 0.0

    try:
        inst_stream = []
        for _ep in range(N_EPOCHS):
            ord_ep = rng.permutation(len(instances)).tolist()
            inst_stream.extend([instances[j] for j in ord_ep])

        for step in range(total_steps):
            lr_now = LR * float(step + 1) / float(WARMUP_STEPS) if step < WARMUP_STEPS else LR * 0.5 * (
                1.0 + math.cos(math.pi * float(step - WARMUP_STEPS) / float(max(1, total_steps - WARMUP_STEPS)))
            )
            for pg in opt.param_groups:
                pg["lr"] = lr_now

            opt.zero_grad(set_to_none=True)
            chunk = inst_stream[4 * step : 4 * (step + 1)]
            step_ce = 0.0
            step_al = 0.0

            # 1) Answer soft-label CE + candidate-token donor alignment loss on the SAME 4 fit prompts (B=1 accum)
            _set_lora(True)
            for pi, pA_tgt in chunk:
                ids, pos = fit_prompts_with_pos[pi]
                inp = torch.tensor([ids], dtype=torch.long, device=dev)
                cap = {}
                hks = [
                    layers[li].register_forward_hook(lambda _m, _i, out, l=li: cap.__setitem__(l, out[0] if isinstance(out, tuple) else out))
                    for li in RECIP_BAND
                ]
                try:
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        lg = model(input_ids=inp, use_cache=False).logits[0, -1, :].float()
                finally:
                    for hk in hks:
                        hk.remove()
                # Answer 2-token soft-label CE (exact Item 162 formula)
                lg2 = torch.stack([lg[tok_A], lg[tok_B]])
                logp2 = F.log_softmax(lg2, dim=-1)
                loss_ce = -(pA_tgt * logp2[0] + (1.0 - pA_tgt) * logp2[1])

                # Candidate-token alignment loss across RECIP_BAND (exact Item 157 part 3b formula)
                pos_t = torch.tensor(pos, dtype=torch.long, device=dev)
                al_terms = []
                for li in RECIP_BAND:
                    h_c = cap[li][0, pos_t, :].float()
                    tgt_c = torch.from_numpy(target_by_layer[li][pi]).to(dev, dtype=torch.float32)
                    al_terms.append(
                        (1.0 - F.cosine_similarity(h_c, tgt_c, dim=-1).mean())
                        + F.mse_loss(F.normalize(h_c, dim=-1), F.normalize(tgt_c, dim=-1))
                    )
                loss_al = sum(al_terms) / float(len(RECIP_BAND))
                ((loss_ce + DONOR_ALIGN_W * loss_al) / 4.0).backward()
                step_ce += float(loss_ce.item()) / 4.0
                step_al += float(loss_al.item()) / 4.0
                del inp, lg, cap

            # 2) Replay KL anchor (exact Item 162 formula, beta = 1.0)
            if rep_cur + 2 > n_rep:
                rep_perm, rep_cur = kl_rng.permutation(n_rep), 0
            r_idxs = rep_perm[rep_cur : rep_cur + 2]
            rep_cur += 2
            r_b = replay_seqs[r_idxs]
            r_pl = prompt_lens[r_idxs]
            inp_r = torch.from_numpy(r_b).long().to(dev)
            att_r = (inp_r != pad_id).long()
            _set_lora(False)
            with torch.no_grad():
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    ref_lg = model(input_ids=inp_r, attention_mask=att_r, use_cache=False).logits[:, :-1, :].float()
            _set_lora(True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                cur_lg = model(input_ids=inp_r, attention_mask=att_r, use_cache=False).logits[:, :-1, :].float()
            kl_terms = []
            for bi in range(len(r_idxs)):
                p0 = max(0, int(r_pl[bi]) - 1)
                p1 = int(att_r[bi].sum().item()) - 1
                if p1 > p0:
                    pr = F.softmax(ref_lg[bi, p0:p1], dim=-1)
                    lpr = F.log_softmax(ref_lg[bi, p0:p1], dim=-1)
                    lpc = F.log_softmax(cur_lg[bi, p0:p1], dim=-1)
                    kl_terms.append((pr * (lpr - lpc)).sum(dim=-1).mean())
            loss_kl = sum(kl_terms) / float(max(1, len(kl_terms)))
            (BETA_KL * loss_kl).backward()
            step_kl = float(loss_kl.item())
            del inp_r, att_r, ref_lg, cur_lg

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
        if grad_ckpt and hasattr(model, "gradient_checkpointing_disable"):
            model.gradient_checkpointing_disable()
        S4._detach_e4b_lora(wrappers)
        del opt
        gc.collect()
        torch.cuda.empty_cache()

    fro = math.sqrt(sum(float((v["lora_B"].float() @ v["lora_A"].float()).pow(2).sum().item()) * (v["scale"] ** 2) for v in state.values()))
    return state, {
        "seed": int(seed), "ce_step0": round(ce0, 6), "ce_final": round(ce_end, 6),
        "align_step0": round(al0, 6), "align_final": round(al_end, 6),
        "kl_step0": round(kl0, 6), "kl_final": round(kl_end, 6),
        "fro": round(fro, 5), "elapsed_sec": round(time.time() - t0, 1),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arn-csv", type=Path, required=True)
    ap.add_argument("--storyanalogy-json", type=Path, required=True)
    ap.add_argument("--manifest-108d-json", type=Path, required=True)
    ap.add_argument("--aft-json", type=Path, required=True)
    ap.add_argument("--teacher-pack-npz", type=Path, required=True)
    ap.add_argument("--segs-json", type=Path, required=True)
    ap.add_argument("--eval-donors-npz", type=Path, required=True)
    ap.add_argument("--brand-new-jsonl", type=Path, required=True)
    ap.add_argument("--replay-buffer-npz", type=Path, required=True)
    ap.add_argument("--item162-adapters-dir", type=Path, required=True, help="Directory holding 162_e4b_teacher_fewshot_s10*.pt")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--out-json", type=Path, required=True)
    ap.add_argument("--grad-ckpt", action="store_true")
    args = ap.parse_args()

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

    # Verify Item 162 arm b saved adapters exist for seeds 101..103 (no rerun of arm b!)
    for sd in SEEDS:
        ap_b = args.item162_adapters_dir / f"162_e4b_teacher_fewshot_s{sd}.pt"
        assert ap_b.exists(), f"Missing Item 162 arm b adapter for comparison: {ap_b}"

    # 1) Capture base Gemma-31B zero-shot donor states on fit items at DONOR_BAND = L29..L33
    print(f"[ITEM162B] capturing zero-shot donor {DONOR_HF_ID} states at {DONOR_BAND}...", flush=True)
    d_model, d_tok, d_rev = PB._load_model_bf16(DONOR_HF_ID, hf_token=hf_token)
    d_dev = next(d_model.parameters()).device
    d_layers, _ = PB._find_decoder_layers_and_embed(d_model)
    d_A = d_tok.encode("Answer: Option A", add_special_tokens=False)[-1]
    d_B = d_tok.encode("Answer: Option B", add_special_tokens=False)[-1]
    d_fit_p = I156._build_fit_prompts_with_cand_pos(rows, fit_idx, d_tok, nl_prefix=False)
    d_fit_opt_ids = [[ids[t] for t in pos] for ids, pos in d_fit_p]
    d_fit_st, _ = I156._capture_candidate_states_and_score(d_model, d_layers, d_A, d_B, d_fit_p, DONOR_BAND, d_dev)
    del d_model, d_layers
    gc.collect()
    torch.cuda.empty_cache()

    # 2) Load E4B base recipient, verify 536/536 option-block token-ID identity, fit whitened Procrustes maps
    print(f"[ITEM162B] loading recipient {RECIP_HF_ID} (bf16), LoRA placement = S4 L2..L41 (includes L2..L19)...", flush=True)
    tok_ref = AutoTokenizer.from_pretrained(SBC.REF_TOKENIZER_ID, token=hf_token)
    model, tok, r_rev = PB._load_model_bf16(RECIP_HF_ID, hf_token=hf_token)
    dev = next(model.parameters()).device
    pad_id = int(tok.pad_token_id) if tok.pad_token_id is not None else int(tok.eos_token_id)
    layers, _ = PB._find_decoder_layers_and_embed(model)
    tok_A = tok.encode("Answer: Option A", add_special_tokens=False)[-1]
    tok_B = tok.encode("Answer: Option B", add_special_tokens=False)[-1]

    r_fit_p = I156._build_fit_prompts_with_cand_pos(rows, fit_idx, tok, nl_prefix=False)
    r_fit_opt_ids = [[ids[t] for t in pos] for ids, pos in r_fit_p]
    for pi in range(len(r_fit_p)):
        assert r_fit_opt_ids[pi] == d_fit_opt_ids[pi], f"Option token-ID mismatch donor vs recipient at prompt {pi}"

    r_fit_st_base, _ = I156._capture_candidate_states_and_score(model, layers, tok_A, tok_B, r_fit_p, RECIP_BAND, dev)

    # Exact Item 157 part 3b fit-item derangement for shuffled donor twin
    sh_rng = np.random.default_rng(I157._det_seed("157|shuf|gemma4_31b_base|gemma4_e4b_base"))
    sh_item_perm = sh_rng.permutation(len(fit_idx))
    for ii in range(len(sh_item_perm)):
        if sh_item_perm[ii] == ii:
            nxt = (ii + 1) % len(sh_item_perm)
            sh_item_perm[ii], sh_item_perm[nxt] = sh_item_perm[nxt], sh_item_perm[ii]

    # Map DONOR_BAND (5 layers L29..L33) -> RECIP_BAND (6 layers L14..L19) monotonically via linspace index
    d_idx_map = [DONOR_BAND[int(round(i * (len(DONOR_BAND) - 1) / float(len(RECIP_BAND) - 1)))] for i in range(len(RECIP_BAND))]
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

    # Load replay buffer + eval suites identically to Item 162 E4B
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

    def _mk_s_pair(r):
        p_ab = SBC.R2_PROMPT_TEMPLATE.format(anchor=r["query"], cand_a=r["analogy"], cand_b=r["distractor"])
        p_ba = SBC.R2_PROMPT_TEMPLATE.format(anchor=r["query"], cand_a=r["distractor"], cand_b=r["analogy"])
        return (SBC._encode_native(tok, p_ab), SBC._encode_native(tok, p_ba))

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

    # A) Reload Item 162 arm b (teacher_fewshot) saved adapters on seeds 101..103 (no rerun!)
    armb_evs, armb_dgs = [], []
    for sd in SEEDS:
        ck = torch.load(args.item162_adapters_dir / f"162_e4b_teacher_fewshot_s{sd}.pt", map_location="cpu", weights_only=False)
        ev_r, dg_r = _eval_saved_state(ck["adapter_state"], dict(ck["diag"]), f"162b:arm_b_ref_s{sd}")
        armb_evs.append(ev_r); armb_dgs.append(dg_r)

    # B) Train answers_plus_donor and answers_plus_donor_shuffled on seeds 101..103
    arm_evs = {"item162_arm_b_ref": armb_evs}
    arm_dgs = {"item162_arm_b_ref": armb_dgs}
    for ak, tgt_d in (("answers_plus_donor", target_real_by_layer), ("answers_plus_donor_shuffled", target_shuf_by_layer)):
        evs, dgs = [], []
        for sd in SEEDS:
            ad_p = args.out_dir / "adapters" / f"162b_e4b_{ak}_s{sd}.pt"
            if ad_p.exists():
                ck = torch.load(ad_p, map_location="cpu", weights_only=False)
                state, diag = ck["adapter_state"], dict(ck["diag"])
            else:
                state, diag = _train_answers_plus_donor_one_seed(
                    model, layers, r_fit_p, fit_p_fs4, tgt_d, tok_A, tok_B,
                    replay_seqs, prompt_lens, pad_id, dev, seed=sd, grad_ckpt=args.grad_ckpt,
                )
                torch.save({"adapter_state": state, "diag": diag}, ad_p)
            ev_r, dg_r = _eval_saved_state(state, diag, f"162b:{ak}_s{sd}")
            evs.append(ev_r); dgs.append(dg_r)
        arm_evs[ak] = evs
        arm_dgs[ak] = dgs

    # Summarize all 3 arms with Section D + Section B (11:55 PT) + paired contrasts vs arm b & vs twin
    rep_armb = I162._summarize_student_arm("item162_arm_b_ref", arm_evs["item162_arm_b_ref"], arm_dgs["item162_arm_b_ref"], base_ev, None, teacher_ref, test_cats, is_adv_108d, "bfloat16")
    rep_shuf = I162._summarize_student_arm("answers_plus_donor_shuffled", arm_evs["answers_plus_donor_shuffled"], arm_dgs["answers_plus_donor_shuffled"], base_ev, None, teacher_ref, test_cats, is_adv_108d, "bfloat16")
    rep_real = I162._summarize_student_arm("answers_plus_donor", arm_evs["answers_plus_donor"], arm_dgs["answers_plus_donor"], base_ev, arm_evs["answers_plus_donor_shuffled"], teacher_ref, test_cats, is_adv_108d, "bfloat16")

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

    real_vs_armb = _paired_vs(arm_evs["answers_plus_donor"], arm_evs["item162_arm_b_ref"], "real_vs_armb")
    real_vs_shuf = _paired_vs(arm_evs["answers_plus_donor"], arm_evs["answers_plus_donor_shuffled"], "real_vs_shuf")
    shuf_vs_armb = _paired_vs(arm_evs["answers_plus_donor_shuffled"], arm_evs["item162_arm_b_ref"], "shuf_vs_armb")

    far_vs_b = real_vs_armb["far_vs_far"]["sig_gt_0"] or real_vs_armb["far_vs_near"]["sig_gt_0"]
    far_vs_s = real_vs_shuf["far_vs_far"]["sig_gt_0"] or real_vs_shuf["far_vs_near"]["sig_gt_0"]
    xfer_vs_b = real_vs_armb["storyanalogy"]["sig_gt_0"] or real_vs_armb["item108d_all"]["sig_gt_0"] or real_vs_armb["item108d_adv"]["sig_gt_0"]
    xfer_vs_s = real_vs_shuf["storyanalogy"]["sig_gt_0"] or real_vs_shuf["item108d_all"]["sig_gt_0"] or real_vs_shuf["item108d_adv"]["sig_gt_0"]
    nll_dmg = any(v["seed_t_ci95"]["sig_gt_0"] for k, v in rep_real["nll_vs_base"].items() if k in ("wm", "bn"))
    shuf_beats_b = (shuf_vs_armb["far_vs_far"]["sig_gt_0"] or shuf_vs_armb["far_vs_near"]["sig_gt_0"]) and (
        shuf_vs_armb["storyanalogy"]["sig_gt_0"] or shuf_vs_armb["item108d_all"]["sig_gt_0"] or shuf_vs_armb["item108d_adv"]["sig_gt_0"]
    )
    if far_vs_b and far_vs_s and xfer_vs_b and xfer_vs_s and (not nll_dmg):
        reading_B = "donor states help at the answer"
    elif far_vs_b and xfer_vs_b and shuf_beats_b and (not (far_vs_s and xfer_vs_s)) and (not nll_dmg):
        reading_B = "an extra state loss helps, content does not matter"
    else:
        reading_B = "answers alone do the work"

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

    rep = {
        "status": "COMPLETE",
        "exploratory_only": True,
        "item": "Item 162b (Referee 2026-12-01 12:50 PT Section B) — E4B Base answers_plus_donor & answers_plus_donor_shuffled vs Item 162 arm b",
        "author_approved_training": "REFEREE NOTE 2026-12-01 12:50 PT Section B (author approval for answers_plus_donor and answers_plus_donor_shuffled)",
        "base_models_only_verified": True,
        "precision": "bfloat16",
        "lora_placement_check": "Item 162 E4B LoRA (`S4._attach_e4b_lora`) attaches to L2..L41 (`o_proj`, `down_proj`), which already includes L2..L19 -> exact like-for-like comparison against saved Item 162 arm b adapters on seeds 101..103 with zero rerun of arm b.",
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
        "replay_buffer_meta": replay_meta,
        "strict_3story_split": split_meta,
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
        "arms": {
            "item162_arm_b_ref": rep_armb,
            "answers_plus_donor": rep_real,
            "answers_plus_donor_shuffled": rep_shuf,
        },
        "section_B_contrasts": {
            "answers_plus_donor_vs_arm_b": real_vs_armb,
            "answers_plus_donor_vs_shuffled_twin": real_vs_shuf,
            "shuffled_twin_vs_arm_b": shuf_vs_armb,
            "nll_damage_detected": bool(nll_dmg),
            "locked_reading_section_B": reading_B,
        },
        "script_sha256": _sha256_file(Path(__file__)),
        "elapsed_sec": round(time.time() - t0_all, 1),
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
    print(
        f"[ITEM162B] ALL_DONE reading='{reading_B}' | "
        f"armb fvf={rep_armb['arn_test_596']['by_partition']['far_vs_far']['acc']:.4f} SA={rep_armb['storyanalogy_360']['acc']:.4f} | "
        f"real fvf={rep_real['arn_test_596']['by_partition']['far_vs_far']['acc']:.4f} SA={rep_real['storyanalogy_360']['acc']:.4f} | "
        f"shuf fvf={rep_shuf['arn_test_596']['by_partition']['far_vs_far']['acc']:.4f} SA={rep_shuf['storyanalogy_360']['acc']:.4f} "
        f"elapsed_s={rep['elapsed_sec']}",
        flush=True,
    )


if __name__ == "__main__":
    main()
