#!/usr/bin/env python3
"""
Exploratory Item 160 (Section B.1, 2026-12-01 06:35 PT) — Whitening at Alpha = 0.25 on
`Qwen3-0.6B-Base` (`fp32`), Once Without an Anchor and Once With the Item 148b Replay KL Anchor (`beta = 1.0`).

STATUS: EXPLORATORY_UNREGISTERED (TRAINING APPROVED BY THE AUTHOR FOR THESE ARMS ONLY;
pre-committed BEFORE running; enforces TEACHER RULE via hard refusal assert against
chat-teacher pack `85e357c6...`; precision = exact `float32` per Referee Section A.5;
zero ARN/StoryAnalogy/generation text stored in repo/JSON/logs).

Exact Specification (Author's Direction Section B.1 & B.3):
  - Student: `Qwen/Qwen3-0.6B-Base` (**exact `float32`** eval; `r=16` `o_proj + down_proj` LoRA L2..L27).
  - Teacher: Base teacher `T1b` from Item 153 (`targets_item153_base_teachers_256.npz`, `1f56c658...`),
    whitened per depth at **`alpha = 0.25, gamma = 0.02`** with exact mean-L2 norm preservation
    (`I154._build_whitened_t1bw_targets(..., alpha=0.25, gamma=0.02)`), plus passage-shuffled twin `T1bws25`.
  - Dose & Seeds: `x4` (`240` steps, warmup `32`), seeds `101..105`, frozen heads re-warmed per arm/seed.
  - Four Arms:
    1. `no_anchor_T1bw25`
    2. `no_anchor_T1bws25`
    3. `replay_kl_beta1p0_T1bw25` (using Item 148b replay buffer `2,000 x 128` tok outside git, `beta = 1.0`)
    4. `replay_kl_beta1p0_T1bws25`
  - Reading (B.3, pre-stated): same rule as `C.4`, read on **StoryAnalogy, `far_vs_far`, and `far_vs_near`
    first**, with next-word `cv2` NLL (`wm234, fl_conc, brand_new, code_eval`) beside each, plus full 4-partition
    ARN (`all 1,095`, `selection 547`, `test 548`), `surface_slope`, `P(A)`, per-term/per-depth grad norms,
    and optional paired `C.4` double-difference vs committed Item 154 `x4 T1b/T1bs` and Item 148b `replay T1b/T1bs`
    hit caches if provided via `--item154-hits-npz` / `--item148b-hits-npz`.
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
import run_exploratory_item148b_replay_kl_base_cuda as I148B
import run_exploratory_item154_base_teacher_train_cuda as I154

FORBIDDEN_CHAT_TARGETS_SHA = "85e357c64fdfce9fc5b85f92b96a0a26dab9ef95d41e7db4c27ebd13d273b798"
SEEDS = (101, 102, 103, 104, 105)
STEPS_X4 = 240
WARMUP_X4 = 32
JPL_WEIGHT = 0.40
BETA = 1.0
ALPHA_W = 0.25
GAMMA_W = 0.02
PARTITIONS = ("far_vs_near", "near_vs_far", "far_vs_far", "near_vs_near")


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _det_seed(tag: str) -> int:
    return int(hashlib.sha256(tag.encode()).hexdigest()[:8], 16) % (2**31 - 1)


def _train_w25_arm(
    model,
    tok,
    t153_npz: dict,
    is_shuf: bool,
    use_replay_kl: bool,
    replay_seqs: np.ndarray | None,
    prompt_lens: np.ndarray | None,
    train_pass_idx: np.ndarray | None,
    seed: int,
    n_code_tr: int = 1596,
    grad_log_every: int = 20,
):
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
    jpl_tgts, w_meta = I154._build_whitened_t1bw_targets(t153_npz, is_shuf=is_shuf, seed=seed, alpha=ALPHA_W, gamma=GAMMA_W)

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
    pool = train_pass_idx if (use_replay_kl and train_pass_idx is not None) else np.arange(len(proxy_npz["tr_ids_off"]) - 1)
    j_perm = rng.permutation(pool)
    j_cur = 0
    r_rng = np.random.default_rng(seed + 77700)
    r_perm = r_rng.permutation(len(replay_seqs)) if use_replay_kl else None
    r_cur = 0

    ids_f, ids_o = proxy_npz["tr_ids_flat"], proxy_npz["tr_ids_off"]
    pts_f, pts_o = proxy_npz["tr_pts_flat"], proxy_npz["tr_pts_off"]
    jpl_step0 = jpl_final = kl_step0 = kl_final = None
    depth_grad_samples = {dep: [] for dep in DEPTHS}
    term_grad_samples = []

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

            kl_inp = kl_att = kl_mask = base_p = base_logp = None
            if use_replay_kl:
                if r_cur + 4 > len(r_perm):
                    r_perm, r_cur = r_rng.permutation(len(replay_seqs)), 0
                r_idx = r_perm[r_cur : r_cur + 4]
                r_cur += 4
                r_mat = replay_seqs[r_idx].astype(np.int64)
                r_pl = prompt_lens[r_idx]
                kl_inp = torch.from_numpy(r_mat).to(dev)
                kl_att = (kl_inp != pad_id).long()
                kl_mask = torch.zeros((len(r_idx), r_mat.shape[1] - 1), dtype=torch.bool, device=dev)
                for bi, pl in enumerate(r_pl):
                    end_p = min(int(pl) + I148B.GEN_TOKS, r_mat.shape[1])
                    if end_p > int(pl):
                        kl_mask[bi, max(0, int(pl) - 1) : end_p - 1] = True
                for _, _, _, w in wrappers_raw:
                    w.scale = 0.0
                with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                    base_lg = model(input_ids=kl_inp, attention_mask=kl_att, use_cache=False).logits[:, :-1, :].float()
                    base_logp = F.log_softmax(base_lg, dim=-1)
                    base_p = base_logp.exp()
                del base_lg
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
                    _ = model(input_ids=inp, attention_mask=att, use_cache=False)
                jpl_terms = {}
                for dep in DEPTHS:
                    li = DEPTH_TO_BLOCK[dep]
                    dh = torch.cat([cap[li][bi, pts, :].float()[1:] - cap[li][bi, pts, :].float()[:-1] for bi, (_, pts, _) in enumerate(batch)], dim=0)
                    dz = torch.cat([torch.from_numpy(ts[dep]).to(dev)[1:] - torch.from_numpy(ts[dep]).to(dev)[:-1] for _, _, ts in batch], dim=0)
                    pred = jpl_mlps[dep](dh)
                    jpl_terms[dep] = ((1.0 - F.cosine_similarity(pred, dz, dim=-1).mean()) + F.mse_loss(F.normalize(pred, dim=-1), F.normalize(dz, dim=-1))) / float(len(DEPTHS))
                jpl_loss = sum(jpl_terms.values())
                for hk in hks:
                    hk.remove()
                hks = []
                cap.clear()

                kl_loss = inp.new_tensor(0.0, dtype=torch.float32)
                if use_replay_kl:
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        adapt_lg = model(input_ids=kl_inp, attention_mask=kl_att, use_cache=False).logits
                    adapt_logp = F.log_softmax(adapt_lg[:, :-1, :].float(), dim=-1)
                    kl_tok = (base_p * (base_logp - adapt_logp)).sum(dim=-1)
                    kl_loss = kl_tok[kl_mask].mean()
                    if step == 0:
                        assert float(kl_loss.item()) < 1e-4, f"Expected step-0 KL==0, got {kl_loss.item()}"
                    del adapt_lg, adapt_logp, kl_tok

                total_loss = JPL_WEIGHT * jpl_loss + (BETA * kl_loss if use_replay_kl else 0.0)
                if step == 0:
                    jpl_step0 = float(jpl_loss.item())
                    kl_step0 = float(kl_loss.item())
                jpl_final = float(jpl_loss.item())
                kl_final = float(kl_loss.item())

                if (step % grad_log_every == 0) or (step == STEPS_X4 - 1):
                    for dep in DEPTHS:
                        gd = torch.autograd.grad(JPL_WEIGHT * jpl_terms[dep], lora_params, retain_graph=True, allow_unused=True)
                        gn = math.sqrt(sum(float(g.detach().float().pow(2).sum().item()) for g in gd if g is not None))
                        depth_grad_samples[dep].append(gn)
                        del gd
                    if use_replay_kl:
                        g_kl = torch.autograd.grad(BETA * kl_loss, lora_params, retain_graph=True, allow_unused=True)
                        g_jpl = torch.autograd.grad(JPL_WEIGHT * jpl_loss, lora_params, retain_graph=True, allow_unused=True)
                        kl_gn = math.sqrt(sum(float(g.detach().float().pow(2).sum().item()) for g in g_kl if g is not None))
                        jpl_gn = math.sqrt(sum(float(g.detach().float().pow(2).sum().item()) for g in g_jpl if g is not None))
                        term_grad_samples.append({
                            "step": int(step),
                            "kl_gn": round(kl_gn, 6),
                            "jpl_gn": round(jpl_gn, 6),
                            "ratio_kl_over_jpl": round(kl_gn / max(1e-12, jpl_gn), 5),
                        })
                        del g_kl, g_jpl

                total_loss.backward()
                torch.nn.utils.clip_grad_norm_(lora_params, 1.0)
                opt.step()
            finally:
                for hk in hks:
                    hk.remove()
                cap.clear()
                del inp, att
                if kl_inp is not None:
                    del kl_inp, kl_att, kl_mask, base_p, base_logp
        state = {
            name: {"lora_A": w.lora_A.detach().cpu(), "lora_B": w.lora_B.detach().cpu(), "scale": float(w.scale)}
            for name, _, _, w in wrappers_raw
        }
    finally:
        for _, parent, attr, w in wrappers_raw:
            setattr(parent, attr, w.base)
        del jpl_mlps, opt
        torch.cuda.empty_cache()

    diag = {
        "seed": int(seed),
        "alpha": ALPHA_W,
        "gamma": GAMMA_W,
        "is_shuf": bool(is_shuf),
        "use_replay_kl": bool(use_replay_kl),
        "jpl_step0": round(jpl_step0, 6),
        "jpl_final": round(jpl_final, 6),
        "kl_step0": round(kl_step0, 6),
        "kl_final": round(kl_final, 6),
        "prewarm_fit": prewarm_fit,
        "whitening_meta": w_meta,
        "per_depth_grad_norms": {f"d{dep}": round(float(np.mean(depth_grad_samples[dep])), 6) for dep in DEPTHS},
        "mean_kl_over_jpl_grad_ratio": (round(float(np.mean([s["ratio_kl_over_jpl"] for s in term_grad_samples])), 5) if term_grad_samples else 0.0),
        "elapsed_sec": round(time.time() - t0, 1),
    }
    return state, diag


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp263-dir", type=Path, default=I102.EXP263_DIR)
    ap.add_argument("--item153-targets-npz", type=Path, required=True)
    ap.add_argument("--storyanalogy-json", type=Path, required=True)
    ap.add_argument("--replay-buffer-npz", type=Path, required=True)
    ap.add_argument("--item154-hits-npz", type=Path, default=None, help="Optional Item 154 hits NPZ for paired C.4 no-anchor comparison")
    ap.add_argument("--item148b-hits-npz", type=Path, default=None, help="Optional Item 148b hits NPZ for paired C.4 replay comparison")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--out-json", type=Path, required=True)
    ap.add_argument("--hits-cache-npz", type=Path, required=True)
    ap.add_argument("--batch-size-nll", type=int, default=4)
    ap.add_argument("--batch-size-ab", type=int, default=16)
    args = ap.parse_args()

    t0_all = time.time()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    s1 = I102.s1
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "adapters").mkdir(parents=True, exist_ok=True)
    script_sha = _sha256_file(Path(__file__))

    t153_sha = _sha256_file(args.item153_targets_npz)
    assert t153_sha != FORBIDDEN_CHAT_TARGETS_SHA, "TEACHER RULE VIOLATION: forbidden chat pack 85e357c6!"
    t153_npz = dict(np.load(args.item153_targets_npz, allow_pickle=True))
    assert "T1b_30_tr" in t153_npz

    arn_csv = args.exp263_dir / "cache/arn_dataset.csv"
    sel_mask, split_meta = I154._build_50_50_story_split(arn_csv)
    tst_mask = ~sel_mask

    hf_id = "Qwen/Qwen3-0.6B-Base"
    tok = AutoTokenizer.from_pretrained(hf_id)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    tok_A = tok.encode(" A", add_special_tokens=False)[-1]
    tok_B = tok.encode(" B", add_special_tokens=False)[-1]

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
    c234_idx = [i for i, s in enumerate(wm380_seqs) if tuple(s) in hm_set]
    wm234_seqs = [wm380_seqs[i] for i in c234_idx]
    wm234_pts = [wm380_pts[i] for i in c234_idx]
    wm234_slices = {"all_tokens": [np.ones(max(0, (len(sq) - 1) - int(pt[0])), dtype=bool) for sq, pt in zip(wm234_seqs, wm234_pts)]}
    lg_f, lg_o = dt["lg_ev_ids_flat"], dt["lg_ev_ids_off"]
    lg_pf, lg_po = dt["lg_ev_pts_flat"], dt["lg_ev_pts_off"]
    fl295_seqs = [lg_f[int(lg_o[i]) : int(lg_o[i + 1])].astype(np.int64)[:512].tolist() for i in range(len(lg_o) - 1)]
    fl295_pts = [np.clip(lg_pf[int(lg_po[i]) : int(lg_po[i + 1])].astype(np.int64), 1, len(fl295_seqs[i]) - 1).tolist() for i in range(len(lg_o) - 1)]
    fl_conc_masks, fl_conc_meta = I102.c234._build_formal_logic_conclusion_slices(fl295_seqs, fl295_pts, tok)
    assert fl_conc_meta["conclusion_mask_sha256"] == I102.EXPECTED_FL_MASK_SHA256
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

    arn_cats, arn_raw_pairs, _ = SA._load_arn_raw_and_optional_chat(arn_csv, tok, include_chat=False)
    sa_pairs = I102._load_storyanalogy_prompts(args.storyanalogy_json, tok)
    masks = {p: (arn_cats == p) for p in PARTITIONS}

    model = AutoModelForCausalLM.from_pretrained(hf_id, dtype=torch.float32).to(dev)
    model.eval()
    guard_tuple = s1.capture_unwrapped_guard_logits(model, wm234_seqs, pad_id, dev)
    replay_seqs, prompt_lens, train_pass_idx, replay_meta = I148B._build_or_load_replay_buffer(model, tok, t153_npz, args.replay_buffer_npz, dev)

    def _eval_all():
        res = {
            "wm234": I102.eval_nll_slices_fp32(model, wm234_seqs, wm234_pts, wm234_slices, pad_id, dev, args.batch_size_nll),
            "fl_conc": I102.eval_nll_slices_fp32(model, fl295_seqs, fl295_pts, fl_slices, pad_id, dev, args.batch_size_nll),
            "brand_new": I102.eval_nll_slices_fp32(model, bn_seqs, None, bn_slices, pad_id, dev, args.batch_size_nll),
            "code_eval": I102.eval_nll_slices_fp32(model, code_seqs, None, code_slices, pad_id, dev, args.batch_size_nll),
        }
        _, sm, sh = I102.eval_ab_prompts_fp32(model, sa_pairs, tok_A, tok_B, pad_id, dev, args.batch_size_ab)
        _, rm, rh = I102.eval_ab_prompts_fp32(model, arn_raw_pairs, tok_A, tok_B, pad_id, dev, args.batch_size_ab)
        res["storyanalogy"] = {"hit": sh, "margin": sm}
        res["arn_raw"] = {"hit": rh, "margin": rm}
        return res

    base_ev = _eval_all()
    b_rh, b_sh = base_ev["arn_raw"]["hit"], base_ev["storyanalogy"]["hit"]
    print(
        f"[ITEM160] BASE Qwen3-0.6B-Base (fp32) | SA={b_sh.mean():.4f} fvf={b_rh[masks['far_vs_far']].mean():.4f} "
        f"fvn={b_rh[masks['far_vs_near']].mean():.4f} tot={b_rh.mean():.4f} wm234={base_ev['wm234']['slices']['all_tokens']['nll_cv2']:.4f}",
        flush=True,
    )

    arm_specs = (
        ("no_anchor_T1bw25", False, False),
        ("no_anchor_T1bws25", True, False),
        ("replay_kl_beta1p0_T1bw25", False, True),
        ("replay_kl_beta1p0_T1bws25", True, True),
    )

    arm_reports, arm_mats = {}, {}
    hits_save = {"base_arn_hit": b_rh, "base_sa_hit": b_sh, "sel_mask": sel_mask}

    for aname, is_sh, use_rkl in arm_specs:
        evs, dgs = [], []
        for sd in SEEDS:
            ad_p = args.out_dir / "adapters" / f"S1_base_x4_{aname}_s{sd}.pt"
            if ad_p.exists():
                ck = torch.load(ad_p, map_location="cpu", weights_only=False)
                state, diag = ck["adapter_state"], ck["diag"]
            else:
                state, diag = _train_w25_arm(
                    model, tok, t153_npz, is_shuf=is_sh, use_replay_kl=use_rkl,
                    replay_seqs=replay_seqs, prompt_lens=prompt_lens, train_pass_idx=train_pass_idx,
                    seed=sd, n_code_tr=n_code_tr,
                )
                torch.save({"adapter_state": state, "diag": diag}, ad_p)
            diag["fro"] = I154._adapter_fro(state, 1.0)
            wrappers = s1.attach_lora_wrappers(model, rank=16)
            try:
                b_scales = s1.load_adapter_into_wrappers(wrappers, state, dev)
                tg = s1.verify_lora_toggle_guard(model, wrappers, b_scales, guard_tuple, dev, label=f"160:{aname}_s{sd}")
                for wtag, _, _, _, w in wrappers:
                    w.scale = b_scales[wtag]
                    w.enabled = True
                ev_r = _eval_all()
                diag["kl_on"] = round(float(tg["all_on_kl_from_base"]), 6)
                diag["off_max_diff"] = float(tg["all_off_max_abs_diff_vs_unwrapped_fp32"])
            finally:
                s1.detach_lora_wrappers(wrappers)
            evs.append(ev_r)
            dgs.append(diag)

        rh_mat = np.stack([e["arn_raw"]["hit"] for e in evs], axis=0)
        sh_mat = np.stack([e["storyanalogy"]["hit"] for e in evs], axis=0)
        rh_mean, sh_mean = rh_mat.mean(0), sh_mat.mean(0)
        hits_save[f"{aname}_arn_hit_mat"] = rh_mat
        hits_save[f"{aname}_sa_hit_mat"] = sh_mat

        nll_vs_base = {}
        for k_n, sl in (("wm234", "all_tokens"), ("fl_conc", "conclusion_tokens"), ("brand_new", "all_tokens"), ("code_eval", "all_tokens")):
            b_sl = base_ev[k_n]["slices"][sl]
            d_cv2 = [float(e[k_n]["slices"][sl]["nll_cv2"] - b_sl["nll_cv2"]) for e in evs]
            it_d = np.mean([e[k_n]["slices"][sl]["item_cv2_sum"] - b_sl["item_cv2_sum"] for e in evs], axis=0)
            nll_vs_base[k_n] = {
                "delta_cv2_5seed_mean": round(float(np.mean(d_cv2)), 6),
                "delta_cv2_seed_t": I102._five_seed_t_ci(d_cv2),
                "passage_boot": I102._boot_nll_diff_ci(it_d, b_sl["item_tok"], _det_seed(f"160|{aname}|{k_n}")),
            }

        arn_by_p = {}
        for p in PARTITIONS:
            m = masks[p]
            arn_by_p[p] = {
                "acc": round(float(rh_mean[m].mean()), 5),
                "vs_base_item_boot": S0._paired_boot_diff_ci(rh_mean[m], b_rh[m], _det_seed(f"160|{aname}|{p}")),
            }
        rec = {
            "precision": "float32",
            "fro_mean": round(float(np.mean([d["fro"] for d in dgs])), 4),
            "kl_on_mean": round(float(np.mean([d["kl_on"] for d in dgs])), 6),
            "toggle_guards_all_passed": all(d["off_max_diff"] < 1e-5 for d in dgs),
            "per_depth_grad_norms_5seed_mean": {f"d{dep}": round(float(np.mean([d["per_depth_grad_norms"][f"d{dep}"] for d in dgs])), 6) for dep in I102.DEPTHS},
            "mean_kl_over_jpl_grad_ratio": round(float(np.mean([d["mean_kl_over_jpl_grad_ratio"] for d in dgs])), 5),
            "priority_B3_summary": {
                "storyanalogy_acc": round(float(sh_mean.mean()), 5),
                "storyanalogy_vs_base": S0._paired_boot_diff_ci(sh_mean, b_sh, _det_seed(f"160|{aname}|sa")),
                "far_vs_far_acc": arn_by_p["far_vs_far"]["acc"],
                "far_vs_far_vs_base": arn_by_p["far_vs_far"]["vs_base_item_boot"],
                "far_vs_near_acc": arn_by_p["far_vs_near"]["acc"],
                "far_vs_near_vs_base": arn_by_p["far_vs_near"]["vs_base_item_boot"],
                "wm234_delta_cv2": nll_vs_base["wm234"]["delta_cv2_5seed_mean"],
                "brand_new_delta_cv2": nll_vs_base["brand_new"]["delta_cv2_5seed_mean"],
            },
            "arn_raw": {
                "by_partition": arn_by_p,
                "total": {"acc": round(float(rh_mean.mean()), 5), "vs_base_item_boot": S0._paired_boot_diff_ci(rh_mean, b_rh, _det_seed(f"160|{aname}|tot"))},
                "test_half_total": {"acc": round(float(rh_mean[tst_mask].mean()), 5), "vs_base_item_boot": S0._paired_boot_diff_ci(rh_mean[tst_mask], b_rh[tst_mask], _det_seed(f"160|{aname}|tst"))},
                "surface_slope": round(float(arn_by_p["near_vs_far"]["acc"] - arn_by_p["far_vs_near"]["acc"]), 5),
            },
            "nll_vs_base": nll_vs_base,
        }
        arm_reports[aname] = rec
        arm_mats[aname] = (rh_mat, sh_mat)
        pr = rec["priority_B3_summary"]
        print(
            f"[ITEM160] {aname:26s} (fp32) | SA={pr['storyanalogy_acc']:.4f} ({pr['storyanalogy_vs_base']['obs']:+.4f}) "
            f"fvf={pr['far_vs_far_acc']:.4f} ({pr['far_vs_far_vs_base']['obs']:+.4f}) fvn={pr['far_vs_near_acc']:.4f} ({pr['far_vs_near_vs_base']['obs']:+.4f}) "
            f"tot={rec['arn_raw']['total']['acc']:.4f} | wm234={pr['wm234_delta_cv2']:+.5f} bn={pr['brand_new_delta_cv2']:+.5f} fro={rec['fro_mean']:.3f} kl={rec['kl_on_mean']:.4f}",
            flush=True,
        )

    # Twin contrasts (T1bw25 - T1bws25) & optional C.4 double-differences vs unwhitened T1b - T1bs
    contrasts = {}
    for mode_tag, a_real, a_shuf in (
        ("no_anchor", "no_anchor_T1bw25", "no_anchor_T1bws25"),
        ("replay_kl_beta1p0", "replay_kl_beta1p0_T1bw25", "replay_kl_beta1p0_T1bws25"),
    ):
        rh_r, sh_r = arm_mats[a_real]
        rh_s, sh_s = arm_mats[a_shuf]
        mr, ms = rh_r.mean(0), rh_s.mean(0)
        sr, ss = sh_r.mean(0), sh_s.mean(0)
        c_rec = {
            "storyanalogy_T1bw25_minus_T1bws25": S0._paired_boot_diff_ci(sr, ss, _det_seed(f"160|{mode_tag}|c|sa")),
            "fvf_T1bw25_minus_T1bws25": S0._paired_boot_diff_ci(mr[masks["far_vs_far"]], ms[masks["far_vs_far"]], _det_seed(f"160|{mode_tag}|c|fvf")),
            "fvn_T1bw25_minus_T1bws25": S0._paired_boot_diff_ci(mr[masks["far_vs_near"]], ms[masks["far_vs_near"]], _det_seed(f"160|{mode_tag}|c|fvn")),
            "arn_total_T1bw25_minus_T1bws25": S0._paired_boot_diff_ci(mr, ms, _det_seed(f"160|{mode_tag}|c|tot")),
            "arn_test_half_T1bw25_minus_T1bws25": S0._paired_boot_diff_ci(mr[tst_mask], ms[tst_mask], _det_seed(f"160|{mode_tag}|c|tst")),
        }
        # Optional C.4 paired double-difference vs unwhitened hit cache
        ref_p = args.item154_hits_npz if mode_tag == "no_anchor" else args.item148b_hits_npz
        if ref_p is not None and ref_p.exists():
            ref_d = dict(np.load(ref_p, allow_pickle=True))
            if mode_tag == "no_anchor" and "x4_T1b_sc1.0__arn_raw_hit" in ref_d and "x4_T1bs_sc1.0__arn_raw_hit" in ref_d:
                p_r = ref_d["x4_T1b_sc1.0__arn_raw_hit"].mean(0)
                p_s = ref_d["x4_T1bs_sc1.0__arn_raw_hit"].mean(0)
                sp_r = ref_d["x4_T1b_sc1.0__sa_hit"].mean(0)
                sp_s = ref_d["x4_T1bs_sc1.0__sa_hit"].mean(0)
                c_rec["C4_double_diff_vs_item154_x4_plain"] = {
                    "storyanalogy": S0._paired_boot_diff_ci(sr - ss, sp_r - sp_s, _det_seed("160|dd|noa|sa")),
                    "fvf": S0._paired_boot_diff_ci((mr - ms)[masks["far_vs_far"]], (p_r - p_s)[masks["far_vs_far"]], _det_seed("160|dd|noa|fvf")),
                    "fvn": S0._paired_boot_diff_ci((mr - ms)[masks["far_vs_near"]], (p_r - p_s)[masks["far_vs_near"]], _det_seed("160|dd|noa|fvn")),
                    "arn_total": S0._paired_boot_diff_ci(mr - ms, p_r - p_s, _det_seed("160|dd|noa|tot")),
                    "arn_test_half": S0._paired_boot_diff_ci((mr - ms)[tst_mask], (p_r - p_s)[tst_mask], _det_seed("160|dd|noa|tst")),
                }
            elif mode_tag == "replay_kl_beta1p0" and "replay_beta1p0_T1b__arn_raw_hit" in ref_d and "replay_beta1p0_T1bs__arn_raw_hit" in ref_d:
                p_r = ref_d["replay_beta1p0_T1b__arn_raw_hit"].mean(0)
                p_s = ref_d["replay_beta1p0_T1bs__arn_raw_hit"].mean(0)
                sp_r = ref_d["replay_beta1p0_T1b__sa_hit"].mean(0)
                sp_s = ref_d["replay_beta1p0_T1bs__sa_hit"].mean(0)
                c_rec["C4_double_diff_vs_item148b_replay_plain"] = {
                    "storyanalogy": S0._paired_boot_diff_ci(sr - ss, sp_r - sp_s, _det_seed("160|dd|rep|sa")),
                    "fvf": S0._paired_boot_diff_ci((mr - ms)[masks["far_vs_far"]], (p_r - p_s)[masks["far_vs_far"]], _det_seed("160|dd|rep|fvf")),
                    "fvn": S0._paired_boot_diff_ci((mr - ms)[masks["far_vs_near"]], (p_r - p_s)[masks["far_vs_near"]], _det_seed("160|dd|rep|fvn")),
                    "arn_total": S0._paired_boot_diff_ci(mr - ms, p_r - p_s, _det_seed("160|dd|rep|tot")),
                    "arn_test_half": S0._paired_boot_diff_ci((mr - ms)[tst_mask], (p_r - p_s)[tst_mask], _det_seed("160|dd|rep|tst")),
                }
        contrasts[mode_tag] = c_rec

    np.savez_compressed(args.hits_cache_npz, **hits_save)
    rep = {
        "status": "COMPLETE",
        "exploratory_only": True,
        "author_approved_training": "AUTHOR'S DIRECTION Section B.1 (2026-12-01 06:35 PT) — Qwen3-0.6B-Base fp32 x4 T1bw25/T1bws25 +/- replay KL",
        "teacher_rule_enforced_no_chat_85e357c6": True,
        "precision": "float32",
        "zero_arn_text_stored": True,
        "script_sha256": script_sha,
        "item153_targets_npz_sha256": t153_sha,
        "replay_buffer_meta": replay_meta,
        "arn_proverb_split": split_meta,
        "whitening_params": {"alpha": ALPHA_W, "gamma": GAMMA_W, "norm_preserved": True},
        "base_reference": {
            "precision": "float32",
            "storyanalogy_acc": round(float(b_sh.mean()), 5),
            "arn_by_partition": {p: round(float(b_rh[masks[p]].mean()), 5) for p in PARTITIONS},
            "arn_total": round(float(b_rh.mean()), 5),
            "arn_test_half_total": round(float(b_rh[tst_mask].mean()), 5),
            "arn_surface_slope": round(float(b_rh[masks["near_vs_far"]].mean() - b_rh[masks["far_vs_near"]].mean()), 5),
            "wm234_cv2": round(float(base_ev["wm234"]["slices"]["all_tokens"]["nll_cv2"]), 6),
            "fl_conc_cv2": round(float(base_ev["fl_conc"]["slices"]["conclusion_tokens"]["nll_cv2"]), 6),
            "brand_new_cv2": round(float(base_ev["brand_new"]["slices"]["all_tokens"]["nll_cv2"]), 6),
            "code_eval_cv2": round(float(base_ev["code_eval"]["slices"]["all_tokens"]["nll_cv2"]), 6),
        },
        "arms": arm_reports,
        "twin_and_C4_contrasts": contrasts,
        "elapsed_sec": round(time.time() - t0_all, 1),
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
    print(f"[ITEM160] ALL_DONE saved -> {args.out_json.name} elapsed_s={rep['elapsed_sec']}", flush=True)


if __name__ == "__main__":
    main()
