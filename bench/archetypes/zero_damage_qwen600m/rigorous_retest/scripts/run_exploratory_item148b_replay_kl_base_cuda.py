#!/usr/bin/env python3
"""
Exploratory Item 148b (Author's Note: CoT-Proxy arXiv:2611.33148, 2026-11-30 22:42 PT; converted to Base Student &
Base Teacher per Standing Rule 22:57 PT & Teacher Rule 23:07 PT) — Replay-Buffer Self-Generation KL Anchor
vs On-Passage KL Anchor (`beta = 1.0`, `Qwen/Qwen3-0.6B-Base`, `T1b` & `T1bs`, `x4`, seeds `101-105`, frozen heads).

STATUS: EXPLORATORY_UNREGISTERED (TRAINING APPROVED BY THE AUTHOR FOR THIS ARM ONLY; a guess to test;
pre-committed BEFORE running; enforces TEACHER RULE via hard refusal assert against chat-teacher pack `85e357c6...`;
replay buffer stored strictly outside git; zero ARN/StoryAnalogy/generation text stored in repo/JSON/logs;
stdout emits allow-listed `[ITEM148B ...]` and `[TOGGLE_GUARD ...]` lines only).
CITATION: CoT-Proxy (arXiv:2611.33148) — limits drift using a KL anchor on a replay buffer of the student's own
generations; cited here beside Item 148.

Exact Specification:
  - Student: `Qwen/Qwen3-0.6B-Base` (raw format, native BOS audit).
  - Teachers: `T1b` & `T1bs` from Item 153 `targets_item153_base_teachers_256.npz`.
  - Replay Buffer (built once outside git, deterministic seed 148001):
      * Split the 4,907 public training passages deterministically into 2,907 JPL-training passages and
        2,000 held-out prompt passages (0 overlap; x4 uses 240*4=960 passages <= 2,907).
      * Prompt untouched `Qwen3-0.6B-Base` with the first 32 tokens of each of the 2,000 held-out passages
        and sample 128 continuation tokens at temperature 1.0 (`do_sample=True, temperature=1.0, top_p=1.0`).
      * Store token IDs strictly outside git (`--replay-buffer-npz`); log only counts/lengths/SHA-256 in JSON.
  - Arms (`beta = 1.0`, `x4 = 240` steps, warmup `32`, seeds `101..105`, frozen pre-warmed heads):
      * `onpassage_beta1p0_T1b` / `onpassage_beta1p0_T1bs` (Item 148 baseline on base student/teacher)
      * `replay_beta1p0_T1b` / `replay_beta1p0_T1bs` (Item 148b: KL computed on replay buffer continuations `[32:]`)
  - Logs per-term weighted gradient norms (`||grad(0.40*JPL)||`, `||grad(1.0*KL)||`, ratio, share, cosine)
    every 20 steps + final step, plus full ARN (4 partitions, total, slope), StoryAnalogy, `wm234`, `fl295`
    conclusion, `brand_new`, `code_eval`, `fro`, `kl_on`, and paired 10k item-boot CIs.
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
import run_exploratory_item142_stageA_s1_cuda as SA

FORBIDDEN_CHAT_TARGETS_SHA = "85e357c64fdfce9fc5b85f92b96a0a26dab9ef95d41e7db4c27ebd13d273b798"
MODEL_ID = "Qwen/Qwen3-0.6B-Base"
SEEDS = (101, 102, 103, 104, 105)
STEPS_X4 = 240
WARMUP_X4 = 32
JPL_WEIGHT = 0.40
BETA = 1.0
N_REPLAY = 2000
PROMPT_TOKS = 32
GEN_TOKS = 128
PARTITIONS = S0.PARTITIONS


def _sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


@torch.no_grad()
def _build_or_load_replay_buffer(model, tok, t_npz: dict, buf_path: Path, dev, gen_bs: int = 64) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    """Deterministically hold out 2,000 of 4,907 passages for replay buffer (leaving 2,907 for JPL training),
    prompt untouched Qwen3-0.6B-Base with first 32 tokens, and sample 128 tokens at temperature 1.0."""
    n_pass = len(t_npz["tr_ids_off"]) - 1
    assert n_pass == 4907
    rng = np.random.default_rng(148001)
    perm = rng.permutation(n_pass)
    replay_pass_idx = np.sort(perm[:N_REPLAY])
    train_pass_idx = np.sort(perm[N_REPLAY:])
    assert len(set(replay_pass_idx.tolist()) & set(train_pass_idx.tolist())) == 0

    if buf_path.exists():
        d = np.load(buf_path)
        seqs = d["replay_seqs"]
        p_lens = d["prompt_lens"]
        meta = {
            "resumed": True,
            "n_replay": int(len(seqs)),
            "seq_shape": list(seqs.shape),
            "n_train_passages_disjoint": int(len(train_pass_idx)),
            "buffer_sha256": _sha256_file(buf_path),
        }
        print(f"[ITEM148B] replay buffer RESUMED n={len(seqs)} shape={seqs.shape} sha={meta['buffer_sha256'][:12]}", flush=True)
        return seqs, p_lens, train_pass_idx, meta

    t0 = time.time()
    ids_f, ids_o = t_npz["tr_ids_flat"], t_npz["tr_ids_off"]
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    prompts, p_lens = [], []
    for pi in replay_pass_idx:
        sq = ids_f[int(ids_o[pi]) : int(ids_o[pi + 1])].astype(np.int64).tolist()
        pr = sq[:PROMPT_TOKS]
        prompts.append(pr)
        p_lens.append(len(pr))

    model.eval()
    torch.manual_seed(148001)
    torch.cuda.manual_seed_all(148001)
    orig_pad_side = getattr(tok, "padding_side", "right")
    out_seqs = []
    max_tot = PROMPT_TOKS + GEN_TOKS
    for st in range(0, len(prompts), gen_bs):
        chunk = prompts[st : st + gen_bs]
        ml = max(len(x) for x in chunk)
        # Left-pad for batched causal generation
        inp = torch.full((len(chunk), ml), pad_id, dtype=torch.long, device=dev)
        att = torch.zeros((len(chunk), ml), dtype=torch.long, device=dev)
        for bi, pr in enumerate(chunk):
            inp[bi, ml - len(pr) :] = torch.tensor(pr, dtype=torch.long, device=dev)
            att[bi, ml - len(pr) :] = 1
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
        for bi, pr in enumerate(chunk):
            # Strip left padding so prompt starts at index 0
            pad_n = ml - len(pr)
            seq = gen_cpu[bi, pad_n : pad_n + len(pr) + GEN_TOKS]
            if len(seq) < max_tot:
                seq = np.pad(seq, (0, max_tot - len(seq)), constant_values=pad_id)
            out_seqs.append(seq[:max_tot].astype(np.int32))
        del inp, att, gen
        if (st // gen_bs) % 8 == 0:
            print(f"[ITEM148B] building replay buffer {min(st + gen_bs, len(prompts))}/{len(prompts)} elapsed={time.time()-t0:.1f}s", flush=True)

    tok.padding_side = orig_pad_side
    seqs_arr = np.stack(out_seqs, axis=0)
    plens_arr = np.array(p_lens, dtype=np.int32)
    buf_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = buf_path.with_name(buf_path.stem + ".tmp.npz")
    np.savez_compressed(tmp, replay_seqs=seqs_arr, prompt_lens=plens_arr, replay_pass_idx=replay_pass_idx, train_pass_idx=train_pass_idx)
    tmp.replace(buf_path)
    meta = {
        "resumed": False,
        "n_replay": int(len(seqs_arr)),
        "prompt_tokens_max": PROMPT_TOKS,
        "gen_tokens": GEN_TOKS,
        "temperature": 1.0,
        "seq_shape": list(seqs_arr.shape),
        "n_train_passages_disjoint": int(len(train_pass_idx)),
        "buffer_sha256": _sha256_file(buf_path),
        "build_elapsed_sec": round(time.time() - t0, 1),
    }
    print(f"[ITEM148B] replay buffer BUILT n={len(seqs_arr)} sha={meta['buffer_sha256'][:12]} elapsed={meta['build_elapsed_sec']}s", flush=True)
    return seqs_arr, plens_arr, train_pass_idx, meta


def _train_kl_arm_base(
    model,
    tok,
    t153_npz: dict,
    arm_base: str,
    kl_mode: str,
    replay_seqs: np.ndarray,
    prompt_lens: np.ndarray,
    train_pass_idx: np.ndarray,
    seed: int,
    n_code_tr: int = 1596,
    grad_log_every: int = 20,
):
    """Train Qwen3-0.6B-Base with 0.40*JPL(T1b/T1bs) + 1.0*KL(untouched||adapted) on either 'onpassage' or 'replay'."""
    assert arm_base in ("T1b", "T1bs") and kl_mode in ("onpassage", "replay")
    t0 = time.time()
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    dev = next(model.parameters()).device
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    lr, rank = 1.5e-4, 16
    p2, s4d, s1 = I102.p2, I102.s4d, I102.s1
    DEPTHS = I102.DEPTHS
    DEPTH_TO_BLOCK = I102.DEPTH_TO_BLOCK

    proxy_npz = {
        "tr_ids_flat": t153_npz["tr_ids_flat"],
        "tr_ids_off": t153_npz["tr_ids_off"],
        "tr_pts_flat": t153_npz["tr_pts_flat"],
        "tr_pts_off": t153_npz["tr_pts_off"],
    }
    for d in DEPTHS:
        proxy_npz[f"T1_gemma_{d}_tr"] = t153_npz[f"T1b_{d}_tr"]
    arm_alias = "T1" if arm_base == "T1b" else "T1s"

    for prm in model.parameters():
        prm.requires_grad_(False)
    wrappers_raw, lora_params, orig_scales = [], [], []
    for li in p2.ACTIVE_LAYERS:
        layer = model.model.layers[li]
        for mname, parent, attr in (("o_proj", layer.self_attn, "o_proj"), ("down_proj", layer.mlp, "down_proj")):
            w = p2.ToggleLoRALinear(getattr(parent, attr), r=rank, alpha=float(rank))
            setattr(parent, attr, w)
            wrappers_raw.append((f"L{li}.{mname}", parent, attr, w))
            lora_params.extend([w.lora_A, w.lora_B])
            orig_scales.append(float(w.scale))

    jpl_tgts, _ = I102._build_arm_targets(proxy_npz, arm_alias, seed)
    jpl_mlps = {d: p2.DiscardableTransitionMLP(d_in=1024, d_hid=max(512, int(jpl_tgts[d].shape[1])), d_out=int(jpl_tgts[d].shape[1])).to(dev) for d in DEPTHS}

    s4d.prewarm_mlps_depths(model, wrappers_raw, proxy_npz, jpl_tgts, jpl_mlps, DEPTHS, pad_id, dev, seed + 888)
    prewarm_fit = s1.eval_prewarm_mlp_fit(model, wrappers_raw, proxy_npz, jpl_tgts, jpl_mlps, DEPTHS, pad_id, dev)
    for mm in jpl_mlps.values():
        mm.eval()
        for prm in mm.parameters():
            prm.requires_grad_(False)

    opt = torch.optim.AdamW(lora_params, lr=lr, weight_decay=0.01, betas=(0.9, 0.95))
    rng = np.random.default_rng(seed)
    _ = rng.permutation(0)
    _ = rng.permutation(n_code_tr)
    pool = train_pass_idx if kl_mode == "replay" else np.arange(len(proxy_npz["tr_ids_off"]) - 1)
    j_perm = rng.permutation(pool)
    j_cur = 0
    r_rng = np.random.default_rng(seed + 77700)
    r_perm = r_rng.permutation(len(replay_seqs))
    r_cur = 0

    ids_f, ids_o = proxy_npz["tr_ids_flat"], proxy_npz["tr_ids_off"]
    pts_f, pts_o = proxy_npz["tr_pts_flat"], proxy_npz["tr_pts_off"]
    kl_step0 = kl_final = jpl_step0 = jpl_final = tot_step0 = tot_final = None
    grad_norms, term_grad_samples = [], []
    grad_clip_steps = 0

    try:
        model.train()
        for step in range(STEPS_X4):
            frac = step / max(1, STEPS_X4 - 1)
            lr_mul = min(1.0, (step + 1) / float(WARMUP_X4)) * (0.15 + 0.85 * 0.5 * (1.0 + math.cos(math.pi * frac)))
            opt.param_groups[0]["lr"] = lr * lr_mul
            opt.zero_grad(set_to_none=True)

            batch = []
            while len(batch) < 4:
                if j_cur >= len(j_perm):
                    j_perm, j_cur = rng.permutation(pool), 0
                pi = int(j_perm[j_cur])
                j_cur += 1
                ids = ids_f[int(ids_o[pi]) : int(ids_o[pi + 1])].astype(np.int64)[:512]
                pts = np.clip(pts_f[int(pts_o[pi]) : int(pts_o[pi + 1])].astype(np.int64), 0, len(ids) - 1)
                if len(ids) >= 8 and len(pts) >= 3:
                    batch.append((ids, pts, {dep: jpl_tgts[dep][int(pts_o[pi]) : int(pts_o[pi + 1])] for dep in DEPTHS}))

            ml = max(len(x[0]) for x in batch)
            inp = torch.full((len(batch), ml), pad_id, dtype=torch.long, device=dev)
            att = torch.zeros((len(batch), ml), dtype=torch.long, device=dev)
            for bi, (ids, _, _) in enumerate(batch):
                inp[bi, : len(ids)] = torch.from_numpy(ids).to(dev)
                att[bi, : len(ids)] = 1

            # Choose KL inputs: on-passage batch OR replay-buffer continuations
            if kl_mode == "onpassage":
                kl_inp, kl_att = inp, att
                kl_mask = att[:, 1:].bool()
            else:
                if r_cur + 4 > len(r_perm):
                    r_perm, r_cur = r_rng.permutation(len(replay_seqs)), 0
                r_idx = r_perm[r_cur : r_cur + 4]
                r_cur += 4
                r_mat = replay_seqs[r_idx].astype(np.int64)
                r_pl = prompt_lens[r_idx]
                kl_inp = torch.from_numpy(r_mat).to(dev)
                kl_att = (kl_inp != pad_id).long()
                # Mask strictly to continuation next-token predictions (targets at pos >= prompt_len)
                kl_mask = torch.zeros((len(r_idx), r_mat.shape[1] - 1), dtype=torch.bool, device=dev)
                for bi, pl in enumerate(r_pl):
                    end_p = min(int(pl) + GEN_TOKS, r_mat.shape[1])
                    if end_p > int(pl):
                        kl_mask[bi, max(0, int(pl) - 1) : end_p - 1] = True

            # 1) Untouched logits (adapters OFF, no_grad)
            for _, _, _, w in wrappers_raw:
                w.scale = 0.0
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                base_lg = model(input_ids=kl_inp, attention_mask=kl_att, use_cache=False).logits[:, :-1, :].float()
                base_logp = F.log_softmax(base_lg, dim=-1)
                base_p = base_logp.exp()
            del base_lg

            # 2) Adapted forward pass (adapters ON)
            for (_, _, _, w), sc0 in zip(wrappers_raw, orig_scales):
                w.scale = sc0
            cap = {}
            hks = [
                model.model.layers[DEPTH_TO_BLOCK[dep]].register_forward_hook(
                    lambda _m, _i, out, idx=DEPTH_TO_BLOCK[dep]: cap.__setitem__(idx, out[0] if isinstance(out, tuple) else out)
                )
                for dep in DEPTHS
            ]
            try:
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    jpl_out = model(input_ids=inp, attention_mask=att, use_cache=False).logits
                jpl_loss = inp.new_tensor(0.0, dtype=torch.float32)
                for dep in DEPTHS:
                    li = DEPTH_TO_BLOCK[dep]
                    dh = torch.cat([cap[li][bi, pts, :].float()[1:] - cap[li][bi, pts, :].float()[:-1] for bi, (_, pts, _) in enumerate(batch)], dim=0)
                    dz = torch.cat([torch.from_numpy(ts[dep]).to(dev)[1:] - torch.from_numpy(ts[dep]).to(dev)[:-1] for _, _, ts in batch], dim=0)
                    pred = jpl_mlps[dep](dh)
                    jpl_loss = jpl_loss + ((1.0 - F.cosine_similarity(pred, dz, dim=-1).mean()) + F.mse_loss(F.normalize(pred, dim=-1), F.normalize(dz, dim=-1))) / float(len(DEPTHS))
                for hk in hks:
                    hk.remove()
                hks = []
                cap.clear()

                if kl_mode == "onpassage":
                    adapt_lg = jpl_out
                else:
                    del jpl_out
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        adapt_lg = model(input_ids=kl_inp, attention_mask=kl_att, use_cache=False).logits

                adapt_logp = F.log_softmax(adapt_lg[:, :-1, :].float(), dim=-1)
                kl_tok = (base_p * (base_logp - adapt_logp)).sum(dim=-1)
                kl_loss = kl_tok[kl_mask].mean()
                if step == 0:
                    assert float(kl_loss.item()) < 1e-4, f"Expected step-0 KL==0, got {kl_loss.item()}"

                total_loss = JPL_WEIGHT * jpl_loss + BETA * kl_loss
                kval, jval, tval = float(kl_loss.item()), float(jpl_loss.item()), float(total_loss.item())

                if (step % grad_log_every == 0) or (step == STEPS_X4 - 1):
                    g_kl = torch.autograd.grad(BETA * kl_loss, lora_params, retain_graph=True, allow_unused=True)
                    g_jpl = torch.autograd.grad(JPL_WEIGHT * jpl_loss, lora_params, retain_graph=True, allow_unused=True)
                    kl_sq = sum(float(g.detach().float().pow(2).sum().item()) for g in g_kl if g is not None)
                    jpl_sq = sum(float(g.detach().float().pow(2).sum().item()) for g in g_jpl if g is not None)
                    dot = sum(
                        float((gk.detach().float() * gj.detach().float()).sum().item())
                        for gk, gj in zip(g_kl, g_jpl)
                        if (gk is not None and gj is not None)
                    )
                    kl_gn = math.sqrt(max(0.0, kl_sq))
                    jpl_gn = math.sqrt(max(0.0, jpl_sq))
                    cos_kj = dot / max(1e-12, kl_gn * jpl_gn) if (kl_gn > 1e-12 and jpl_gn > 1e-12) else 0.0
                    term_grad_samples.append({
                        "step": int(step),
                        "kl_weighted_grad_norm": round(kl_gn, 6),
                        "jpl_weighted_grad_norm": round(jpl_gn, 6),
                        "ratio_kl_over_jpl": round(kl_gn / max(1e-12, jpl_gn), 5),
                        "jpl_norm_share": round(jpl_gn / max(1e-12, kl_gn + jpl_gn), 5),
                        "grad_cos_kl_vs_jpl": round(cos_kj, 5),
                    })
                    del g_kl, g_jpl

                total_loss.backward()
            finally:
                for hk in hks:
                    hk.remove()
            del inp, att, base_logp, base_p, adapt_lg, adapt_logp, kl_mask

            if step == 0:
                kl_step0, jpl_step0, tot_step0 = round(kval, 6), round(jval, 6), round(tval, 6)
            kl_final, jpl_final, tot_final = round(kval, 6), round(jval, 6), round(tval, 6)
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
                state[tag] = {"lora_A": w.lora_A.detach().cpu().clone(), "lora_B": w.lora_B.detach().cpu().clone(), "scale": float(w.scale)}
            setattr(parent, attr, w.base)

        nz = [x for x in term_grad_samples if x["step"] > 0]
        diag = {
            "arm": f"{kl_mode}_beta1p0_{arm_base}",
            "kl_mode": kl_mode,
            "target_arm": arm_base,
            "beta": BETA,
            "jpl_weight": JPL_WEIGHT,
            "seed": int(seed),
            "steps": STEPS_X4,
            "warmup_steps": WARMUP_X4,
            "freeze_heads_after_prewarm": True,
            "prewarm_mlp_fit": prewarm_fit,
            "kl_loss_step0": kl_step0, "kl_loss_final": kl_final,
            "jpl_loss_step0": jpl_step0, "jpl_loss_final": jpl_final,
            "total_loss_step0": tot_step0, "total_loss_final": tot_final,
            "grad_norm_mean": round(float(np.mean(grad_norms)), 5),
            "grad_clip_active_frac": round(float(grad_clip_steps / max(1, len(grad_norms))), 5),
            "per_term_grad_summary_step_gt_0": {
                "n_sampled_steps": len(nz),
                "mean_kl_weighted_grad_norm": round(float(np.mean([x["kl_weighted_grad_norm"] for x in nz])), 6) if nz else None,
                "mean_jpl_weighted_grad_norm": round(float(np.mean([x["jpl_weighted_grad_norm"] for x in nz])), 6) if nz else None,
                "mean_ratio_kl_over_jpl": round(float(np.mean([x["ratio_kl_over_jpl"] for x in nz])), 5) if nz else None,
                "mean_jpl_norm_share": round(float(np.mean([x["jpl_norm_share"] for x in nz])), 5) if nz else None,
                "mean_grad_cos_kl_vs_jpl": round(float(np.mean([x["grad_cos_kl_vs_jpl"] for x in nz])), 5) if nz else None,
            },
            "per_term_grad_samples": term_grad_samples,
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp263-dir", type=Path, default=I102.EXP263_DIR)
    ap.add_argument("--item153-targets-npz", type=Path, required=True)
    ap.add_argument("--storyanalogy-json", type=Path, required=True)
    ap.add_argument("--replay-buffer-npz", type=Path, required=True, help="Stored outside git")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--out-json", type=Path, required=True)
    ap.add_argument("--batch-size-nll", type=int, default=8)
    ap.add_argument("--batch-size-ab", type=int, default=32)
    ap.add_argument("--gen-batch-size", type=int, default=64)
    args = ap.parse_args()

    t0 = time.time()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    s1 = I102.s1
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "adapters").mkdir(parents=True, exist_ok=True)
    script_sha = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()

    # TEACHER RULE HARD REFUSAL ASSERT
    t153_sha = _sha256_file(args.item153_targets_npz)
    assert t153_sha != FORBIDDEN_CHAT_TARGETS_SHA, "TEACHER RULE VIOLATION: chat-teacher pack 85e357c6 is forbidden!"
    t153_npz = dict(np.load(args.item153_targets_npz, allow_pickle=True))
    assert "T1b_30_tr" in t153_npz, "Missing T1b base targets!"

    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    tok_A = tok.encode(" A", add_special_tokens=False)[-1]
    tok_B = tok.encode(" B", add_special_tokens=False)[-1]

    arn_cats, arn_raw_pairs, _ = SA._load_arn_raw_and_optional_chat(args.exp263_dir / "cache/arn_dataset.csv", tok, include_chat=False)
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
    ev_cf, ev_co = d_c["ev_ids_flat"], d_c["ev_ids_off"]
    code_seqs = [ev_cf[int(ev_co[i]) : int(ev_co[i + 1])].astype(np.int64).tolist() for i in range(len(ev_co) - 1)]
    code_slices = {"all_tokens": [np.ones(len(sq) - 1, dtype=bool) for sq in code_seqs]}

    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.float32).to(dev)
    model.eval()
    guard_tuple = s1.capture_unwrapped_guard_logits(model, wm234_seqs[:4], pad_id, dev)

    replay_seqs, prompt_lens, train_pass_idx, buf_meta = _build_or_load_replay_buffer(
        model, tok, t153_npz, args.replay_buffer_npz, dev, gen_bs=args.gen_batch_size
    )

    def _eval_one():
        wm = I102.eval_nll_slices_fp32(model, wm234_seqs, wm234_pts, wm234_slices, pad_id, dev, args.batch_size_nll)
        fl = I102.eval_nll_slices_fp32(model, fl295_seqs, fl295_pts, fl295_slices, pad_id, dev, args.batch_size_nll)
        bn = I102.eval_nll_slices_fp32(model, bn_seqs, None, bn_slices, pad_id, dev, args.batch_size_nll)
        cd = I102.eval_nll_slices_fp32(model, code_seqs, None, code_slices, pad_id, dev, args.batch_size_nll)
        _, rm, rh = I102.eval_ab_prompts_fp32(model, arn_raw_pairs, tok_A, tok_B, pad_id, dev, args.batch_size_ab)
        _, sm, sh = I102.eval_ab_prompts_fp32(model, sa_pairs, tok_A, tok_B, pad_id, dev, args.batch_size_ab)
        return {
            "wm234": wm["slices"]["all_tokens"],
            "fl_conc": fl["slices"]["conclusion_tokens"],
            "brand_new": bn["slices"]["all_tokens"],
            "code_eval": cd["slices"]["all_tokens"],
            "arn_raw_h": rh, "arn_raw_m": rm,
            "sa_h": sh, "sa_m": sm,
        }

    base_ev = _eval_one()
    bh = base_ev["arn_raw_h"]
    base_ref = {
        "wm234_cv2": base_ev["wm234"]["nll_cv2"],
        "fl_conc_cv2": base_ev["fl_conc"]["nll_cv2"],
        "brand_new_cv2": base_ev["brand_new"]["nll_cv2"],
        "code_eval_cv2": base_ev["code_eval"]["nll_cv2"],
        "storyanalogy_acc": round(float(base_ev["sa_h"].mean()), 5),
        "storyanalogy_margin": round(float(base_ev["sa_m"].mean()), 5),
        "arn_raw": {
            **{p: round(float(bh[masks[p]].mean()), 5) for p in PARTITIONS},
            "total": round(float(bh.mean()), 5),
            "surface_slope": round(float(bh[masks["near_vs_far"]].mean() - bh[masks["far_vs_near"]].mean()), 5),
        },
    }
    print(f"[ITEM148B] BASE Qwen3-0.6B-Base raw_tot={base_ref['arn_raw']['total']:.4f} fvn={base_ref['arn_raw']['far_vs_near']:.4f} wm234={base_ref['wm234_cv2']:.4f}", flush=True)

    hits_cache = {
        "arn_cats": arn_cats,
        "base__arn_raw_hit": bh.astype(np.uint8),
        "base__arn_raw_margin": base_ev["arn_raw_m"].astype(np.float32),
        "base__sa_hit": base_ev["sa_h"].astype(np.uint8),
        "base__sa_margin": base_ev["sa_m"].astype(np.float32),
    }

    arms_spec = [
        ("onpassage_beta1p0_T1b", "onpassage", "T1b"),
        ("onpassage_beta1p0_T1bs", "onpassage", "T1bs"),
        ("replay_beta1p0_T1b", "replay", "T1b"),
        ("replay_beta1p0_T1bs", "replay", "T1bs"),
    ]
    arm_evals, arm_summaries = {}, {}
    for aname, kmode, arm_b in arms_spec:
        evs, dgs = [], []
        for sd in SEEDS:
            pt_p = args.out_dir / "adapters" / f"{aname}_s{sd}.pt"
            dg_p = args.out_dir / "adapters" / f"{aname}_s{sd}.json"
            if pt_p.exists() and dg_p.exists():
                st = torch.load(pt_p, map_location="cpu", weights_only=True)
                dg = json.loads(dg_p.read_text(encoding="utf-8"))
            else:
                st, dg = _train_kl_arm_base(model, tok, t153_npz, arm_b, kmode, replay_seqs, prompt_lens, train_pass_idx, sd, n_code_tr=n_code_tr)
                torch.save(st, pt_p)
                dg_p.write_text(json.dumps(dg, indent=2) + "\n", encoding="utf-8")

            wrappers = s1.attach_lora_wrappers(model, rank=16)
            try:
                b_scales = s1.load_adapter_into_wrappers(wrappers, st, dev)
                tg = s1.verify_lora_toggle_guard(model, wrappers, b_scales, guard_tuple, dev, label=f"148b:{aname}_s{sd}")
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
        h_arr = np.stack([e["arn_raw_h"] for e in evs], axis=0)
        m_arr = np.stack([e["arn_raw_m"] for e in evs], axis=0)
        sa_h = np.stack([e["sa_h"] for e in evs], axis=0)
        sa_m = np.stack([e["sa_m"] for e in evs], axis=0)
        hits_cache[f"{aname}__arn_raw_hit"] = h_arr.astype(np.uint8)
        hits_cache[f"{aname}__arn_raw_margin"] = m_arr.astype(np.float32)
        hits_cache[f"{aname}__sa_hit"] = sa_h.astype(np.uint8)
        hits_cache[f"{aname}__sa_margin"] = sa_m.astype(np.float32)

        def _nll_vs_b(nk):
            bs = base_ev[nk]
            sd_d = [e[nk]["nll_cv2"] - bs["nll_cv2"] for e in evs]
            mi_d = np.mean([e[nk]["item_cv2_sum"] - bs["item_cv2_sum"] for e in evs], axis=0)
            return {
                "seed_t_ci": I102._five_seed_t_ci(sd_d),
                "passage_boot_ci": I102._boot_nll_diff_ci(mi_d, bs["item_tok"], I102._det_seed(f"148b|{aname}|{nk}")),
            }

        mi_h = h_arr.mean(axis=0)
        f_rec = {}
        for p in PARTITIONS:
            mk = masks[p]
            sv = [float(h_arr[i, mk].mean()) for i in range(len(SEEDS))]
            f_rec[p] = {
                "acc_seed_t": I102._five_seed_t_ci(sv),
                "delta_vs_base_item_boot": S0._paired_boot_diff_ci(mi_h[mk], bh[mk], I102._det_seed(f"148b|{aname}|{p}")),
            }
        tv = [float(h_arr[i].mean()) for i in range(len(SEEDS))]
        f_rec["total"] = {
            "acc_seed_t": I102._five_seed_t_ci(tv),
            "delta_vs_base_seed_t": I102._five_seed_t_ci([v - float(bh.mean()) for v in tv]),
            "delta_vs_base_item_boot": S0._paired_boot_diff_ci(mi_h, bh, I102._det_seed(f"148b|{aname}|tot")),
        }
        slp_v = [float(h_arr[i, masks["near_vs_far"]].mean() - h_arr[i, masks["far_vs_near"]].mean()) for i in range(len(SEEDS))]
        f_rec["surface_slope"] = {
            "slope_seed_t": I102._five_seed_t_ci(slp_v),
            "delta_vs_base_item_boot": S0._paired_boot_slope_diff_ci(
                mi_h[masks["near_vs_far"]], bh[masks["near_vs_far"]],
                mi_h[masks["far_vs_near"]], bh[masks["far_vs_near"]],
                I102._det_seed(f"148b|{aname}|slp"),
            ),
        }
        s_rec = {
            "kl_mode": kmode,
            "beta": BETA,
            "fro": I102._five_seed_t_ci([d["fro"] for d in dgs]),
            "kl_on": I102._five_seed_t_ci([d["kl_on"] for d in dgs]),
            "toggle_guards_all_passed": all(bool(d["toggle_verified"]) for d in dgs),
            "per_term_grad_norms_step_gt_0": {
                "mean_kl_weighted_grad_norm": round(float(np.mean([d["per_term_grad_summary_step_gt_0"]["mean_kl_weighted_grad_norm"] for d in dgs])), 6),
                "mean_jpl_weighted_grad_norm": round(float(np.mean([d["per_term_grad_summary_step_gt_0"]["mean_jpl_weighted_grad_norm"] for d in dgs])), 6),
                "mean_ratio_kl_over_jpl": round(float(np.mean([d["per_term_grad_summary_step_gt_0"]["mean_ratio_kl_over_jpl"] for d in dgs])), 5),
                "mean_jpl_norm_share": round(float(np.mean([d["per_term_grad_summary_step_gt_0"]["mean_jpl_norm_share"] for d in dgs])), 5),
                "mean_grad_cos_kl_vs_jpl": round(float(np.mean([d["per_term_grad_summary_step_gt_0"]["mean_grad_cos_kl_vs_jpl"] for d in dgs])), 5),
            },
            "nll_vs_base": {nk: _nll_vs_b(nk) for nk in ("wm234", "fl_conc", "brand_new", "code_eval")},
            "storyanalogy": {
                "acc_seed_t": I102._five_seed_t_ci([float(sa_h[i].mean()) for i in range(len(SEEDS))]),
                "delta_vs_base_item_boot": S0._paired_boot_diff_ci(sa_h.mean(axis=0), base_ev["sa_h"], I102._det_seed(f"148b|{aname}|sa")),
            },
            "arn_raw": f_rec,
        }
        arm_summaries[aname] = s_rec
        gn = s_rec["per_term_grad_norms_step_gt_0"]
        print(
            f"[ITEM148B] {aname:22s} | kl/jpl={gn['mean_ratio_kl_over_jpl']:.2f} fro={s_rec['fro']['mean']:.3f} kl_on={s_rec['kl_on']['mean']:.4f} | "
            f"raw_tot={f_rec['total']['acc_seed_t']['mean']:.4f} (vb={f_rec['total']['delta_vs_base_item_boot']['obs']:+.4f} {f_rec['total']['delta_vs_base_item_boot']['ci95']}) | "
            f"wm={s_rec['nll_vs_base']['wm234']['seed_t_ci']['mean']:+.4f} fl={s_rec['nll_vs_base']['fl_conc']['seed_t_ci']['mean']:+.4f} "
            f"SA={s_rec['storyanalogy']['acc_seed_t']['mean']:.4f}",
            flush=True,
        )

    contrasts = {}
    for kmode in ("onpassage", "replay"):
        a1 = np.stack([e["arn_raw_h"] for e in arm_evals[f"{kmode}_beta1p0_T1b"]], axis=0)
        a2 = np.stack([e["arn_raw_h"] for e in arm_evals[f"{kmode}_beta1p0_T1bs"]], axis=0)
        contrasts[f"{kmode}_T1b_minus_T1bs"] = {
            "seed_t_ci": I102._five_seed_t_ci([float(a1[i].mean() - a2[i].mean()) for i in range(len(SEEDS))]),
            "item_boot_ci": S0._paired_boot_diff_ci(a1.mean(axis=0), a2.mean(axis=0), I102._det_seed(f"148b|twin|{kmode}")),
        }
    r1 = np.stack([e["arn_raw_h"] for e in arm_evals["replay_beta1p0_T1b"]], axis=0)
    o1 = np.stack([e["arn_raw_h"] for e in arm_evals["onpassage_beta1p0_T1b"]], axis=0)
    contrasts["replay_minus_onpassage_T1b"] = {
        "seed_t_ci": I102._five_seed_t_ci([float(r1[i].mean() - o1[i].mean()) for i in range(len(SEEDS))]),
        "item_boot_ci": S0._paired_boot_diff_ci(r1.mean(axis=0), o1.mean(axis=0), I102._det_seed("148b|r_minus_o")),
    }

    np.savez_compressed(args.out_dir / "item148b_replay_kl_base_hits_local.npz", **hits_cache)
    rep = {
        "status": "COMPLETE",
        "exploratory_only": True,
        "origin_note": "Author's Note CoT-Proxy (arXiv:2611.33148, 22:42 PT); a guess to test, not an expected result.",
        "item": "Item 148b (Base) — Replay-Buffer Self-Generation KL Anchor vs On-Passage KL Anchor (Qwen3-0.6B-Base, T1b/T1bs, beta=1.0, x4, seeds 101-105)",
        "sign_convention_nll": "arm_minus_base_cv2_NLL_negative_is_better",
        "zero_arn_text_stored": True,
        "teacher_rule_enforced_refused_chat_sha": FORBIDDEN_CHAT_TARGETS_SHA,
        "item153_targets_sha256": t153_sha,
        "replay_buffer_meta": buf_meta,
        "script_sha256": script_sha,
        "base_reference": base_ref,
        "arms": arm_summaries,
        "contrasts_arn_raw_total": contrasts,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
    print(f"[ITEM148B] ALL_DONE out={args.out_json.name} elapsed_s={rep['elapsed_sec']}", flush=True)


if __name__ == "__main__":
    main()
