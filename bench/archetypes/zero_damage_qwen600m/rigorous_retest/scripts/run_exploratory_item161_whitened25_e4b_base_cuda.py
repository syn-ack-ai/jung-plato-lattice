#!/usr/bin/env python3
"""
Exploratory Item 161 (Section B.2 & B.3, 2026-12-01 06:35 PT) — `google/gemma-4-E4B` Base ONLY
at `x4` (Seeds 101-103) With Replay-Buffer KL Anchor (`beta = 1.0`): `T1b`, `T1bs`, `T1bw25`, `T1bws25`.

STATUS: EXPLORATORY_UNREGISTERED (TRAINING APPROVED BY THE AUTHOR FOR THESE ARMS ONLY;
pre-committed BEFORE running; enforces TEACHER RULE via hard refusal assert against
chat-teacher pack `85e357c6...`; precision = `bfloat16` base + `fp32` LoRA; PLE & KV-sharing
untouched; zero ARN/StoryAnalogy/generation text stored in repo/JSON/logs).

Exact Specification (Author's Direction Section B.2 & B.3):
  - Student: `google/gemma-4-E4B` base ONLY (`42L, d=2560`, native BOS verified, PLE & KV-sharing untouched).
  - Teacher: Base teacher `T1b` from Item 153 (`targets_item153_base_teachers_256.npz`, `1f56c658...`).
  - Four Arms (`x4 = 240` steps, warmup `32`, seeds `101..103`, frozen heads re-warmed per arm/seed,
    ALL four arms anchored with CoT-Proxy replay-buffer KL `beta = 1.0` computed on a `2,000 x 128`
    temperature-1.0 continuation buffer from untouched `google/gemma-4-E4B` base stored outside git):
    1. `replay_T1b`
    2. `replay_T1bs`
    3. `replay_T1bw25` (`alpha = 0.25, gamma = 0.02`, exact mean-L2 norm preservation per depth)
    4. `replay_T1bws25`
  - Also directly tests whether the replay KL anchor removes the `-11.3 pp` StoryAnalogy loss seen in
    unanchored Item 142 Student S4 (`0.6500 -> 0.5366`).
  - Reading (B.3, pre-stated): same rule as `C.4`, read on **StoryAnalogy, `far_vs_far`, and `far_vs_near`
    first**, with next-word NLL (`wm380, fl295, brand_new`) beside each, plus full 4-partition ARN
    (`all 1,095`, `selection 547`, `test 548`), `surface_slope`, `P(A)`, and `12/12` toggle guards.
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
import run_exploratory_item102_teacher_dose_grid_cuda as I102
import run_exploratory_item142_s4_e4b_base_cuda as S4
import run_exploratory_item142_stage0_arn_all4_cuda as S0
import run_exploratory_item142_stageBC_cuda as SBC
import run_exploratory_item150_anchor_swap_comparison_stage_cuda as I150
import run_exploratory_item154_base_teacher_train_cuda as I154

FORBIDDEN_CHAT_TARGETS_SHA = "85e357c64fdfce9fc5b85f92b96a0a26dab9ef95d41e7db4c27ebd13d273b798"
STUDENT_HF_ID = "google/gemma-4-E4B"
DEPTHS = S4.DEPTHS
E4B_DEPTH_TO_BLOCK = S4.E4B_DEPTH_TO_BLOCK
SEEDS = (101, 102, 103)
STEPS_X4 = 240
WARMUP_X4 = 32
JPL_WEIGHT = 0.40
BETA = 1.0
ALPHA_W = 0.25
GAMMA_W = 0.02
N_REPLAY_TARGET = 2000
PROMPT_TOKS = 32
GEN_TOKS = 128
PARTITIONS = ("far_vs_near", "near_vs_far", "far_vs_far", "near_vs_near")


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _det_seed(tag: str) -> int:
    return int(hashlib.sha256(tag.encode()).hexdigest()[:8], 16) % (2**31 - 1)


@torch.no_grad()
def _build_or_load_e4b_replay_buffer(model, tok, tr_seqs: list[list[int]], buf_path: Path, dev, gen_bs: int = 32) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    """Build (or resume) ~2,000 continuations of 128 tokens from untouched google/gemma-4-E4B base
    prompted with first 32 tokens of held-out training passages at T=1.0. Stored strictly outside git."""
    n_pass = len(tr_seqs)
    rng = np.random.default_rng(161001)
    perm = rng.permutation(n_pass)
    heldout_idx = np.sort(perm[: min(N_REPLAY_TARGET, n_pass // 2)])
    train_idx = np.sort(perm[len(heldout_idx) :])

    if buf_path.exists():
        d = np.load(buf_path, allow_pickle=False)
        seqs = d["seqs"]
        plens = d["prompt_lens"]
        ho = d["heldout_pass_idx"]
        tr = d["train_pass_idx"]
        sha = _sha256_file(buf_path)
        print(f"[ITEM161] E4B replay buffer RESUMED n={len(seqs)} shape={seqs.shape} sha={sha[:12]}", flush=True)
        return seqs, plens, tr, {
            "reused": True, "n_continuations": int(len(seqs)), "prompt_tokens": PROMPT_TOKS, "gen_tokens": GEN_TOKS,
            "temperature": 1.0, "n_heldout_prompt_passages": int(len(ho)), "n_jpl_train_passages": int(len(tr)),
            "buffer_sha256": sha,
        }

    t0 = time.time()
    model.eval()
    pad_id = int(tok.pad_token_id) if tok.pad_token_id is not None else int(tok.eos_token_id)
    prompts = []
    for pi in heldout_idx.tolist():
        s = tr_seqs[pi][:PROMPT_TOKS]
        if len(s) >= 8:
            prompts.append(s)
    total_len = PROMPT_TOKS + GEN_TOKS
    out_seqs = np.full((len(prompts), total_len), pad_id, dtype=np.int32)
    out_plens = np.zeros(len(prompts), dtype=np.int32)

    torch.manual_seed(161001)
    for st in range(0, len(prompts), gen_bs):
        chunk = prompts[st : st + gen_bs]
        ml = max(len(x) for x in chunk)
        # Left-pad for batched causal generation
        inp = torch.full((len(chunk), ml), pad_id, dtype=torch.long, device=dev)
        att = torch.zeros((len(chunk), ml), dtype=torch.long, device=dev)
        for bi, s in enumerate(chunk):
            inp[bi, ml - len(s) :] = torch.tensor(s, dtype=torch.long, device=dev)
            att[bi, ml - len(s) :] = 1
        with torch.autocast("cuda", dtype=torch.bfloat16):
            gen = model.generate(
                input_ids=inp,
                attention_mask=att,
                max_new_tokens=GEN_TOKS,
                min_new_tokens=GEN_TOKS,
                do_sample=True,
                temperature=1.0,
                top_p=1.0,
                pad_token_id=pad_id,
                use_cache=True,
            )
        gen_cpu = gen.cpu().numpy()
        for bi, s in enumerate(chunk):
            # Strip left padding so sequence starts at real native BOS
            lpad = ml - len(s)
            row = gen_cpu[bi, lpad : lpad + total_len]
            out_seqs[st + bi, : len(row)] = row.astype(np.int32)
            out_plens[st + bi] = len(s)
        del inp, att, gen
        if ((st // gen_bs) + 1) % 10 == 0 or (st + gen_bs) >= len(prompts):
            print(f"[ITEM161] E4B replay buffer gen {min(st + gen_bs, len(prompts))}/{len(prompts)} elapsed_s={time.time() - t0:.1f}", flush=True)

    buf_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(buf_path, seqs=out_seqs, prompt_lens=out_plens, heldout_pass_idx=heldout_idx, train_pass_idx=train_idx)
    sha = _sha256_file(buf_path)
    print(f"[ITEM161] E4B replay buffer SAVED n={len(out_seqs)} sha={sha[:12]} elapsed_s={time.time() - t0:.1f}", flush=True)
    return out_seqs, out_plens, train_idx, {
        "reused": False, "n_continuations": int(len(out_seqs)), "prompt_tokens": PROMPT_TOKS, "gen_tokens": GEN_TOKS,
        "temperature": 1.0, "n_heldout_prompt_passages": int(len(heldout_idx)), "n_jpl_train_passages": int(len(train_idx)),
        "buffer_sha256": sha,
    }


def _build_e4b_targets(t153_npz: dict, arm: str, seed: int) -> tuple[dict, dict]:
    """Build per-depth targets for T1b/T1bs (standardized) or T1bw25/T1bws25 (whitened alpha=0.25, gamma=0.02, norm-preserved)."""
    is_shuf = arm.endswith("s") or arm.endswith("s25")
    is_w25 = "w25" in arm
    if is_w25:
        return I154._build_whitened_t1bw_targets(t153_npz, is_shuf=is_shuf, seed=seed, alpha=ALPHA_W, gamma=GAMMA_W)
    tgts, meta = {}, {}
    for d in DEPTHS:
        raw = t153_npz[f"T1b_{d}_tr"].astype(np.float32)
        am = (raw - raw.mean(0, keepdims=True)) / (raw.std(0, keepdims=True) + 1e-6)
        if is_shuf:
            perm = np.random.default_rng(seed + d + 500).permutation(len(am))
            am = am[perm]
        tgts[d] = am
        meta[f"d{d}"] = {"alpha": 0.0, "shuffled": bool(is_shuf)}
    return tgts, meta


def _train_e4b_replay_kl_arm(
    model,
    layers,
    tr_seqs: list[list[int]],
    tr_pts: list[list[int]],
    tr_pts_off: np.ndarray,
    train_pass_idx: np.ndarray,
    replay_seqs: np.ndarray,
    prompt_lens: np.ndarray,
    t153_npz: dict,
    arm: str,
    seed: int,
    pad_id: int,
    dev,
    grad_log_every: int = 30,
):
    t0 = time.time()
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)

    tgts, t_meta = _build_e4b_targets(t153_npz, arm, seed)
    for p in model.parameters():
        p.requires_grad_(False)
    wrappers, lora_params = S4._attach_e4b_lora(layers, rank=16)
    d_in = int(model.get_input_embeddings().weight.shape[1])
    heads = {d: S4.DiscardableHead(d_in=d_in, d_hid=512, d_out=256).to(dev) for d in DEPTHS}

    # Pre-warm heads on 240 passages from train_pass_idx with LoRA OFF (exact S4 / Item 102b budget)
    for _, _, _, w in wrappers:
        w.active_scale = 0.0
    rng_pw = np.random.default_rng(seed + 888)
    pw_idx = rng_pw.choice(train_pass_idx, size=min(240, len(train_pass_idx)), replace=False)
    dh_cache = {d: [] for d in DEPTHS}
    dz_cache = {d: [] for d in DEPTHS}
    cap = {}
    hks = [layers[E4B_DEPTH_TO_BLOCK[d]].register_forward_hook(lambda _m, _i, o, dd=d: cap.__setitem__(dd, (o[0] if isinstance(o, tuple) else o).detach())) for d in DEPTHS]
    try:
        with torch.no_grad():
            for pi in pw_idx.tolist():
                ids, pts = tr_seqs[pi], tr_pts[pi]
                if len(ids) < 8 or len(pts) < 3:
                    continue
                inp = torch.tensor([ids], dtype=torch.long, device=dev)
                cap.clear()
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    PB._forward_hidden_only(model, inp, torch.ones_like(inp))
                p0, p1 = int(tr_pts_off[pi]), int(tr_pts_off[pi + 1])
                for d in DEPTHS:
                    h_p = cap[d][0, pts, :].float().cpu()
                    dh_cache[d].append(h_p[1:] - h_p[:-1])
                    z_p = torch.from_numpy(tgts[d][p0:p1])
                    dz_cache[d].append(z_p[1:] - z_p[:-1])
                del inp
    finally:
        for hk in hks:
            hk.remove()
    for d in DEPTHS:
        X_dh = torch.cat(dh_cache[d], dim=0).to(dev)
        Y_dz = torch.cat(dz_cache[d], dim=0).to(dev)
        opt_h = torch.optim.AdamW(heads[d].parameters(), lr=2.5e-3, weight_decay=0.01)
        for _ in range(250):
            opt_h.zero_grad(set_to_none=True)
            pr = heads[d](X_dh)
            ls = (1.0 - F.cosine_similarity(pr, Y_dz, dim=-1).mean()) + F.mse_loss(F.normalize(pr, dim=-1), F.normalize(Y_dz, dim=-1))
            ls.backward()
            opt_h.step()
        heads[d].eval()
        for p in heads[d].parameters():
            p.requires_grad_(False)
        del X_dh, Y_dz, opt_h

    opt = torch.optim.AdamW(lora_params, lr=1.5e-4, weight_decay=0.01, betas=(0.9, 0.95))
    rng = np.random.default_rng(seed)
    perm = rng.permutation(train_pass_idx)
    cur = 0
    r_rng = np.random.default_rng(seed + 77700)
    r_perm = r_rng.permutation(len(replay_seqs))
    r_cur = 0
    jpl0 = jpl_end = kl0 = kl_end = None
    grad_ratios = []

    try:
        model.train()
        for step in range(STEPS_X4):
            frac = step / max(1, STEPS_X4 - 1)
            lr_mul = min(1.0, (step + 1) / float(WARMUP_X4)) * (0.15 + 0.85 * 0.5 * (1.0 + math.cos(math.pi * frac)))
            opt.param_groups[0]["lr"] = 1.5e-4 * lr_mul
            opt.zero_grad(set_to_none=True)

            log_grad_now = (step % grad_log_every == 0) or (step == STEPS_X4 - 1)
            # 1) Accumulate JPL over 4 passages at B=1 (zero padding bleed, exact batch=4 gradient)
            for _, _, _, w in wrappers:
                w.active_scale = w.scale
            step_jpl = 0.0
            n_done = 0
            while n_done < 4:
                if cur >= len(perm):
                    perm, cur = rng.permutation(train_pass_idx), 0
                pi = int(perm[cur]); cur += 1
                ids, pts = tr_seqs[pi], tr_pts[pi]
                if len(ids) < 8 or len(pts) < 3:
                    continue
                inp = torch.tensor([ids], dtype=torch.long, device=dev)
                p0, p1 = int(tr_pts_off[pi]), int(tr_pts_off[pi + 1])
                cap.clear()
                hks = [layers[E4B_DEPTH_TO_BLOCK[d]].register_forward_hook(lambda _m, _i, o, dd=d: cap.__setitem__(dd, o[0] if isinstance(o, tuple) else o)) for d in DEPTHS]
                try:
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        PB._forward_hidden_only(model, inp, torch.ones_like(inp))
                    loss = inp.new_tensor(0.0, dtype=torch.float32)
                    for d in DEPTHS:
                        hp = cap[d][0, pts, :].float()
                        dh = hp[1:] - hp[:-1]
                        zp = torch.from_numpy(tgts[d][p0:p1]).to(dev)
                        dz = zp[1:] - zp[:-1]
                        pr = heads[d](dh)
                        loss = loss + ((1.0 - F.cosine_similarity(pr, dz, dim=-1).mean()) + F.mse_loss(F.normalize(pr, dim=-1), F.normalize(dz, dim=-1))) / 4.0
                    (JPL_WEIGHT * loss / 4.0).backward()
                    step_jpl += float(loss.item()) / 4.0
                finally:
                    for hk in hks:
                        hk.remove()
                    cap.clear()
                    del inp
                n_done += 1

            jpl_gn = None
            if log_grad_now:
                jpl_gn = math.sqrt(sum(float(p.grad.detach().float().pow(2).sum().item()) for p in lora_params if p.grad is not None))

            # 2) Accumulate Replay-Buffer KL (beta = 1.0) over 4 untouched-E4B continuations at B=1 (exact PAD safety!)
            if r_cur + 4 > len(r_perm):
                r_perm, r_cur = r_rng.permutation(len(replay_seqs)), 0
            r_idxs = r_perm[r_cur : r_cur + 4]
            r_cur += 4
            step_kl = 0.0
            kl_g_sq_acc = [torch.zeros_like(p, dtype=torch.float32) for p in lora_params] if log_grad_now else None
            for ri in r_idxs.tolist():
                row_np = replay_seqs[ri].astype(np.int64)
                pl = int(prompt_lens[ri])
                # Trim trailing pad tokens cleanly
                valid_len = int(np.sum(row_np != pad_id))
                if valid_len <= pl + 1:
                    continue
                r_inp = torch.tensor([row_np[:valid_len].tolist()], dtype=torch.long, device=dev)
                # Untouched base logits (LoRA OFF)
                for _, _, _, w in wrappers:
                    w.active_scale = 0.0
                with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                    b_lg = model(input_ids=r_inp, use_cache=False).logits[0, pl - 1 : valid_len - 1, :].float()
                    b_logp = F.log_softmax(b_lg, dim=-1)
                    b_p = b_logp.exp()
                del b_lg
                # Adapted logits (LoRA ON)
                for _, _, _, w in wrappers:
                    w.active_scale = w.scale
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    a_lg = model(input_ids=r_inp, use_cache=False).logits[0, pl - 1 : valid_len - 1, :].float()
                a_logp = F.log_softmax(a_lg, dim=-1)
                kl_v = (b_p * (b_logp - a_logp)).sum(dim=-1).mean()
                if step == 0:
                    assert float(kl_v.item()) < 1e-4, f"Expected step-0 KL==0, got {kl_v.item()}"
                if log_grad_now:
                    g_k = torch.autograd.grad(BETA * kl_v / 4.0, lora_params, retain_graph=False, allow_unused=True)
                    for idx_p, (p, g) in enumerate(zip(lora_params, g_k)):
                        if g is not None:
                            kl_g_sq_acc[idx_p] += g.detach().float()
                            if p.grad is None:
                                p.grad = g.detach().clone()
                            else:
                                p.grad.add_(g.detach())
                    del g_k
                else:
                    (BETA * kl_v / 4.0).backward()
                step_kl += float(kl_v.item()) / 4.0
                del r_inp, b_logp, b_p, a_lg, a_logp, kl_v

            if log_grad_now and jpl_gn is not None:
                kl_gn = math.sqrt(sum(float(g.pow(2).sum().item()) for g in kl_g_sq_acc))
                grad_ratios.append(kl_gn / max(1e-12, jpl_gn))
                del kl_g_sq_acc

            torch.nn.utils.clip_grad_norm_(lora_params, 1.0)
            opt.step()
            if step == 0:
                jpl0, kl0 = step_jpl, step_kl
            jpl_end, kl_end = step_jpl, step_kl

        state = {
            name: {"lora_A": w.lora_A.detach().cpu(), "lora_B": w.lora_B.detach().cpu(), "scale": float(w.scale)}
            for name, _, _, w in wrappers
        }
    finally:
        S4._detach_e4b_lora(wrappers)
        del heads, opt
        torch.cuda.empty_cache()

    fro = math.sqrt(sum(float((v["lora_B"].float() @ v["lora_A"].float()).pow(2).sum().item()) * (v["scale"] ** 2) for v in state.values()))
    diag = {
        "arm": arm,
        "seed": int(seed),
        "jpl_step0": round(jpl0, 6),
        "jpl_final": round(jpl_end, 6),
        "kl_step0": round(kl0, 6),
        "kl_final": round(kl_end, 6),
        "mean_kl_over_jpl_grad_ratio": round(float(np.mean(grad_ratios)) if grad_ratios else 0.0, 5),
        "fro": round(fro, 5),
        "target_meta": t_meta,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    return state, diag


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arn-csv", type=Path, required=True)
    ap.add_argument("--storyanalogy-json", type=Path, required=True)
    ap.add_argument("--segs-json", type=Path, required=True)
    ap.add_argument("--item153-targets-npz", type=Path, required=True)
    ap.add_argument("--eval-donors-npz", type=Path, required=True)
    ap.add_argument("--brand-new-jsonl", type=Path, required=True)
    ap.add_argument("--replay-buffer-npz", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--out-json", type=Path, required=True)
    ap.add_argument("--hits-cache-npz", type=Path, required=True)
    ap.add_argument("--batch-size-ab", type=int, default=8)
    args = ap.parse_args()

    t0_all = time.time()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "adapters").mkdir(parents=True, exist_ok=True)
    script_sha = _sha256_file(Path(__file__))

    t153_sha = _sha256_file(args.item153_targets_npz)
    assert t153_sha != FORBIDDEN_CHAT_TARGETS_SHA, "TEACHER RULE VIOLATION: forbidden chat pack 85e357c6!"
    t153_npz = dict(np.load(args.item153_targets_npz, allow_pickle=True))
    assert "T1b_30_tr" in t153_npz

    hf_token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    if not hf_token and Path("/root/.cache/huggingface/token").exists():
        hf_token = Path("/root/.cache/huggingface/token").read_text(encoding="utf-8").strip()

    tok_ref = AutoTokenizer.from_pretrained(SBC.REF_TOKENIZER_ID, token=hf_token)
    model, tok, rev_sha = PB._load_model_bf16(STUDENT_HF_ID, hf_token=hf_token)
    dev = next(model.parameters()).device
    pad_id = int(tok.pad_token_id) if tok.pad_token_id is not None else int(tok.eos_token_id)
    layers, _ = PB._find_decoder_layers_and_embed(model)
    assert len(layers) == 42

    # Realign 4,907 passages into E4B tokenizer via segs-json (exact S4 method)
    segs_data = json.loads(args.segs_json.read_text(encoding="utf-8"))
    segs_list = segs_data["segs"]
    tr_seqs, tr_pts = [], []
    pts_off = [0]
    for segs in segs_list:
        txt = "".join(segs)
        enc = tok(txt, add_special_tokens=False, return_offsets_mapping=True)
        native_req, bos_id, _, _, _ = PB._detect_native_bos_85(tok)
        ids = ([int(bos_id)] if (native_req and bos_id is not None) else []) + [int(x) for x in enc["input_ids"]]
        shift = 1 if (native_req and bos_id is not None) else 0
        offs = enc["offset_mapping"]
        pts = []
        acc_c = 0
        for sg in segs:
            acc_c += len(sg)
            ti = 0
            for j, (cs, ce) in enumerate(offs):
                if ce <= acc_c:
                    ti = j
                elif cs < acc_c:
                    ti = j
                    break
            pts.append(min(len(ids) - 1, ti + shift))
        tr_seqs.append(ids[:512])
        tr_pts.append([min(511, p) for p in pts])
        pts_off.append(pts_off[-1] + len(pts))
    tr_pts_off = np.array(pts_off, dtype=np.int64)
    assert int(tr_pts_off[-1]) == int(t153_npz["T1b_30_tr"].shape[0])

    # Build/load E4B untouched replay buffer (stored strictly outside git)
    replay_seqs, prompt_lens, train_pass_idx, replay_meta = _build_or_load_e4b_replay_buffer(model, tok, tr_seqs, args.replay_buffer_npz, dev)

    # Eval datasets
    sel_mask, split_meta = I154._build_50_50_story_split(args.arn_csv)
    tst_mask = ~sel_mask
    arows = I150._load_arn_rows(args.arn_csv)
    arn_cats = np.array([r["category"] for r in arows])
    arn_pairs = [
        (
            SBC._encode_native(tok, SBC.R2_PROMPT_TEMPLATE.format(anchor=r["query"], cand_a=r["analogy"], cand_b=r["distractor"])),
            SBC._encode_native(tok, SBC.R2_PROMPT_TEMPLATE.format(anchor=r["query"], cand_a=r["distractor"], cand_b=r["analogy"])),
        )
        for r in arows
    ]
    sa_pairs = SBC._load_storyanalogy_native(args.storyanalogy_json, tok)
    masks = {p: (arn_cats == p) for p in PARTITIONS}

    dt = np.load(args.eval_donors_npz, allow_pickle=True)
    wm_f, wm_o = dt["wm_ev_ids_flat"], dt["wm_ev_ids_off"]
    wm_seqs = [SBC._encode_native(tok, tok_ref.decode(wm_f[int(wm_o[i]) : int(wm_o[i + 1])].astype(np.int64)[:512].tolist()))[:512] for i in range(len(wm_o) - 1)]
    lg_f, lg_o = dt["lg_ev_ids_flat"], dt["lg_ev_ids_off"]
    fl_seqs = [SBC._encode_native(tok, tok_ref.decode(lg_f[int(lg_o[i]) : int(lg_o[i + 1])].astype(np.int64)[:512].tolist()))[:512] for i in range(len(lg_o) - 1)]
    bn_rows = [json.loads(l) for l in args.brand_new_jsonl.read_text(encoding="utf-8").splitlines() if l.strip()]
    bn_seqs = [SBC._encode_native(tok, r["text"])[:512] for r in bn_rows]

    tok_A = tok.encode("Answer: Option A", add_special_tokens=False)[-1]
    tok_B = tok.encode("Answer: Option B", add_special_tokens=False)[-1]
    eff_bs_ab, pg_ab = SBC._check_pad_guard(model, [p[0] for p in arn_pairs[:20]], pad_id, dev, args.batch_size_ab)
    eff_bs_nll, pg_nll = SBC._check_pad_guard(model, wm_seqs[:20], pad_id, dev, 4)
    print(f"[ITEM161] PAD_GUARD ab={pg_ab} nll={pg_nll}", flush=True)

    guard_seqs = bn_seqs[:4]
    base_guard_lp = []
    with torch.no_grad():
        for sq in guard_seqs:
            inp = torch.tensor([sq], dtype=torch.long, device=dev)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                lg = model(input_ids=inp, use_cache=False).logits[0, :-1, :].float()
            base_guard_lp.append(F.log_softmax(lg, dim=-1).cpu())

    def _eval_all():
        sm, sh = SBC._eval_ab_bf16(model, sa_pairs, tok_A, tok_B, pad_id, dev, eff_bs_ab)
        rm, rh = SBC._eval_ab_bf16(model, arn_pairs, tok_A, tok_B, pad_id, dev, eff_bs_ab)
        wm = SBC._eval_nll_bf16(model, wm_seqs, None, pad_id, dev, eff_bs_nll)
        fl = SBC._eval_nll_bf16(model, fl_seqs, None, pad_id, dev, eff_bs_nll)
        bn = SBC._eval_nll_bf16(model, bn_seqs, None, pad_id, dev, eff_bs_nll)
        return {"sa_h": sh, "arn_h": rh, "wm": wm, "fl": fl, "bn": bn}

    base_ev = _eval_all()
    b_rh, b_sh = base_ev["arn_h"], base_ev["sa_h"]
    print(
        f"[ITEM161] BASE gemma-4-E4B (bf16) | SA={b_sh.mean():.4f} fvf={b_rh[masks['far_vs_far']].mean():.4f} "
        f"fvn={b_rh[masks['far_vs_near']].mean():.4f} tot={b_rh.mean():.4f} wm380={base_ev['wm']['nll_cv2']:.4f} bn={base_ev['bn']['nll_cv2']:.4f}",
        flush=True,
    )

    arms = ("replay_T1b", "replay_T1bs", "replay_T1bw25", "replay_T1bws25")
    arm_reports, arm_mats = {}, {}
    hits_save = {"base_arn_hit": b_rh, "base_sa_hit": b_sh, "sel_mask": sel_mask}

    for arm in arms:
        evs, dgs = [], []
        for sd in SEEDS:
            ad_p = args.out_dir / "adapters" / f"S4_e4b_x4_{arm}_s{sd}.pt"
            if ad_p.exists():
                ck = torch.load(ad_p, map_location="cpu", weights_only=False)
                state, diag = ck["adapter_state"], ck["diag"]
            else:
                state, diag = _train_e4b_replay_kl_arm(
                    model, layers, tr_seqs, tr_pts, tr_pts_off, train_pass_idx,
                    replay_seqs, prompt_lens, t153_npz, arm=arm, seed=sd, pad_id=pad_id, dev=dev,
                )
                torch.save({"adapter_state": state, "diag": diag}, ad_p)
            wrappers, _ = S4._attach_e4b_lora(layers, rank=16)
            try:
                for name, _, _, w in wrappers:
                    w.lora_A.data.copy_(state[name]["lora_A"].to(dev))
                    w.lora_B.data.copy_(state[name]["lora_B"].to(dev))
                    w.scale = float(state[name]["scale"])
                    w.active_scale = w.scale
                tg = S4._toggle_guard_bf16(model, wrappers, guard_seqs, base_guard_lp, pad_id, dev, f"161:{arm}_s{sd}")
                for _, _, _, w in wrappers:
                    w.active_scale = w.scale
                ev_r = _eval_all()
                diag["kl_on"] = round(float(tg["all_on_kl"]), 6)
                diag["off_max_diff"] = float(tg["all_off_max_abs_diff"])
            finally:
                S4._detach_e4b_lora(wrappers)
            evs.append(ev_r)
            dgs.append(diag)

        rh_mat = np.stack([e["arn_h"] for e in evs], axis=0)
        sh_mat = np.stack([e["sa_h"] for e in evs], axis=0)
        rh_mean, sh_mean = rh_mat.mean(0), sh_mat.mean(0)
        hits_save[f"{arm}_arn_hit_mat"] = rh_mat
        hits_save[f"{arm}_sa_hit_mat"] = sh_mat

        nll_vs_base = {}
        for k_n in ("wm", "fl", "bn"):
            d_cv2 = [float(e[k_n]["nll_cv2"] - base_ev[k_n]["nll_cv2"]) for e in evs]
            nll_vs_base[k_n] = {
                "delta_cv2_3seed_mean": round(float(np.mean(d_cv2)), 6),
                "delta_cv2_seed_t": I102._five_seed_t_ci(d_cv2),
            }
        arn_by_p = {
            p: {
                "acc": round(float(rh_mean[masks[p]].mean()), 5),
                "vs_base_item_boot": S0._paired_boot_diff_ci(rh_mean[masks[p]], b_rh[masks[p]], _det_seed(f"161|{arm}|{p}")),
            }
            for p in PARTITIONS
        }
        rec = {
            "precision": "bfloat16",
            "fro_mean": round(float(np.mean([d["fro"] for d in dgs])), 4),
            "kl_on_mean": round(float(np.mean([d["kl_on"] for d in dgs])), 6),
            "mean_kl_over_jpl_grad_ratio": round(float(np.mean([d["mean_kl_over_jpl_grad_ratio"] for d in dgs])), 5),
            "toggle_guards_all_passed": all(d["off_max_diff"] < 1e-4 for d in dgs),
            "priority_B3_summary": {
                "storyanalogy_acc": round(float(sh_mean.mean()), 5),
                "storyanalogy_vs_base": S0._paired_boot_diff_ci(sh_mean, b_sh, _det_seed(f"161|{arm}|sa")),
                "far_vs_far_acc": arn_by_p["far_vs_far"]["acc"],
                "far_vs_far_vs_base": arn_by_p["far_vs_far"]["vs_base_item_boot"],
                "far_vs_near_acc": arn_by_p["far_vs_near"]["acc"],
                "far_vs_near_vs_base": arn_by_p["far_vs_near"]["vs_base_item_boot"],
                "wm380_delta_cv2": nll_vs_base["wm"]["delta_cv2_3seed_mean"],
                "fl295_delta_cv2": nll_vs_base["fl"]["delta_cv2_3seed_mean"],
                "brand_new_delta_cv2": nll_vs_base["bn"]["delta_cv2_3seed_mean"],
            },
            "arn_raw": {
                "by_partition": arn_by_p,
                "total": {"acc": round(float(rh_mean.mean()), 5), "vs_base_item_boot": S0._paired_boot_diff_ci(rh_mean, b_rh, _det_seed(f"161|{arm}|tot"))},
                "test_half_total": {"acc": round(float(rh_mean[tst_mask].mean()), 5), "vs_base_item_boot": S0._paired_boot_diff_ci(rh_mean[tst_mask], b_rh[tst_mask], _det_seed(f"161|{arm}|tst"))},
                "surface_slope": round(float(arn_by_p["near_vs_far"]["acc"] - arn_by_p["far_vs_near"]["acc"]), 5),
            },
            "nll_vs_base": nll_vs_base,
        }
        arm_reports[arm] = rec
        arm_mats[arm] = (rh_mat, sh_mat)
        pr = rec["priority_B3_summary"]
        print(
            f"[ITEM161] {arm:16s} (bf16) | SA={pr['storyanalogy_acc']:.4f} ({pr['storyanalogy_vs_base']['obs']:+.4f}) "
            f"fvf={pr['far_vs_far_acc']:.4f} ({pr['far_vs_far_vs_base']['obs']:+.4f}) fvn={pr['far_vs_near_acc']:.4f} ({pr['far_vs_near_vs_base']['obs']:+.4f}) "
            f"tot={rec['arn_raw']['total']['acc']:.4f} | wm={pr['wm380_delta_cv2']:+.5f} bn={pr['brand_new_delta_cv2']:+.5f} fro={rec['fro_mean']:.3f} kl={rec['kl_on_mean']:.4f}",
            flush=True,
        )

    # Locked C.4 & B.3 contrasts: (T1bw25 - T1bws25) vs (T1b - T1bs)
    p_r, sp_r = arm_mats["replay_T1b"][0].mean(0), arm_mats["replay_T1b"][1].mean(0)
    p_s, sp_s = arm_mats["replay_T1bs"][0].mean(0), arm_mats["replay_T1bs"][1].mean(0)
    w_r, sw_r = arm_mats["replay_T1bw25"][0].mean(0), arm_mats["replay_T1bw25"][1].mean(0)
    w_s, sw_s = arm_mats["replay_T1bws25"][0].mean(0), arm_mats["replay_T1bws25"][1].mean(0)

    contrasts = {
        "plain_replay_T1b_minus_T1bs": {
            "storyanalogy": S0._paired_boot_diff_ci(sp_r, sp_s, _det_seed("161|p|sa")),
            "fvf": S0._paired_boot_diff_ci(p_r[masks["far_vs_far"]], p_s[masks["far_vs_far"]], _det_seed("161|p|fvf")),
            "fvn": S0._paired_boot_diff_ci(p_r[masks["far_vs_near"]], p_s[masks["far_vs_near"]], _det_seed("161|p|fvn")),
            "arn_total": S0._paired_boot_diff_ci(p_r, p_s, _det_seed("161|p|tot")),
            "arn_test_half": S0._paired_boot_diff_ci(p_r[tst_mask], p_s[tst_mask], _det_seed("161|p|tst")),
        },
        "whitened25_replay_T1bw25_minus_T1bws25": {
            "storyanalogy": S0._paired_boot_diff_ci(sw_r, sw_s, _det_seed("161|w|sa")),
            "fvf": S0._paired_boot_diff_ci(w_r[masks["far_vs_far"]], w_s[masks["far_vs_far"]], _det_seed("161|w|fvf")),
            "fvn": S0._paired_boot_diff_ci(w_r[masks["far_vs_near"]], w_s[masks["far_vs_near"]], _det_seed("161|w|fvn")),
            "arn_total": S0._paired_boot_diff_ci(w_r, w_s, _det_seed("161|w|tot")),
            "arn_test_half": S0._paired_boot_diff_ci(w_r[tst_mask], w_s[tst_mask], _det_seed("161|w|tst")),
        },
        "C4_double_diff_whitened25_minus_plain": {
            "storyanalogy": S0._paired_boot_diff_ci(sw_r - sw_s, sp_r - sp_s, _det_seed("161|dd|sa")),
            "fvf": S0._paired_boot_diff_ci((w_r - w_s)[masks["far_vs_far"]], (p_r - p_s)[masks["far_vs_far"]], _det_seed("161|dd|fvf")),
            "fvn": S0._paired_boot_diff_ci((w_r - w_s)[masks["far_vs_near"]], (p_r - p_s)[masks["far_vs_near"]], _det_seed("161|dd|fvn")),
            "arn_total": S0._paired_boot_diff_ci(w_r - w_s, p_r - p_s, _det_seed("161|dd|tot")),
            "arn_test_half": S0._paired_boot_diff_ci((w_r - w_s)[tst_mask], (p_r - p_s)[tst_mask], _det_seed("161|dd|tst")),
        },
        "s4_storyanalogy_damage_check": {
            "unanchored_S4_x4_T1b_SA_ref": 0.53657,
            "untouched_E4B_SA": round(float(b_sh.mean()), 5),
            "replay_T1b_SA": arm_reports["replay_T1b"]["priority_B3_summary"]["storyanalogy_acc"],
            "replay_T1bw25_SA": arm_reports["replay_T1bw25"]["priority_B3_summary"]["storyanalogy_acc"],
            "replay_T1b_removes_sig_SA_loss_vs_base": bool(not arm_reports["replay_T1b"]["priority_B3_summary"]["storyanalogy_vs_base"]["sig_lt_0"]),
            "replay_T1bw25_removes_sig_SA_loss_vs_base": bool(not arm_reports["replay_T1bw25"]["priority_B3_summary"]["storyanalogy_vs_base"]["sig_lt_0"]),
        },
    }

    np.savez_compressed(args.hits_cache_npz, **hits_save)
    rep = {
        "status": "COMPLETE",
        "exploratory_only": True,
        "author_approved_training": "AUTHOR'S DIRECTION Section B.2 (2026-12-01 06:35 PT) — gemma-4-E4B base x4 replay KL (beta=1.0) T1b/T1bs/T1bw25/T1bws25",
        "teacher_rule_enforced_no_chat_85e357c6": True,
        "precision": "bfloat16",
        "zero_arn_text_stored": True,
        "script_sha256": script_sha,
        "student_hf_id": STUDENT_HF_ID,
        "hf_revision_sha": rev_sha,
        "item153_targets_npz_sha256": t153_sha,
        "replay_buffer_meta": replay_meta,
        "pad_guard": {"ab": pg_ab, "nll": pg_nll},
        "arn_proverb_split": split_meta,
        "whitening_params": {"alpha": ALPHA_W, "gamma": GAMMA_W, "norm_preserved": True},
        "base_reference": {
            "precision": "bfloat16",
            "storyanalogy_acc": round(float(b_sh.mean()), 5),
            "arn_by_partition": {p: round(float(b_rh[masks[p]].mean()), 5) for p in PARTITIONS},
            "arn_total": round(float(b_rh.mean()), 5),
            "arn_test_half_total": round(float(b_rh[tst_mask].mean()), 5),
            "arn_surface_slope": round(float(b_rh[masks["near_vs_far"]].mean() - b_rh[masks["far_vs_near"]].mean()), 5),
            "wm380_cv2": base_ev["wm"]["nll_cv2"],
            "fl295_cv2": base_ev["fl"]["nll_cv2"],
            "brand_new_cv2": base_ev["bn"]["nll_cv2"],
        },
        "arms": arm_reports,
        "contrasts_B3_and_C4": contrasts,
        "elapsed_sec": round(time.time() - t0_all, 1),
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
    print(f"[ITEM161] ALL_DONE saved -> {args.out_json.name} elapsed_s={rep['elapsed_sec']}", flush=True)


if __name__ == "__main__":
    main()
