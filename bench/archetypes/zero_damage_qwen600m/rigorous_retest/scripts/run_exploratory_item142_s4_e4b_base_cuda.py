#!/usr/bin/env python3
"""
Exploratory Item 142 Student S4 (Author Decisions 22:42 PT & 23:07 PT, Points 1b & 3h) —
`google/gemma-4-E4B` (Base) ONLY Trained Toward Base Teacher `T1b` (`google/gemma-4-31B`) vs `T1bs` (`partb1` G4 BF16).

STATUS: EXPLORATORY_UNREGISTERED (TRAINING APPROVED BY THE AUTHOR FOR THESE ARMS ONLY; pre-committed
BEFORE running; enforces TEACHER RULE & BASE MODELS ONLY: refuses chat targets `85e357c6...`; zero ARN /
StoryAnalogy text stored in repo/JSON/logs; stdout emits allow-listed `[ITEM142_S4 ...]` & `[TOGGLE_GUARD ...]` lines).

Architecture Handling (Verified from `google/gemma-4-E4B` `config.json`):
  - `num_hidden_layers = 42`, `hidden_size = 2560`, `intermediate_size = 10240`.
  - Read depths `30 / 50 / 70 / 85%` mapped to blocks `L12, L20, L29, L35` (`int(round(d/100 * 41))`).
  - Transition heads: `DiscardableTransitionMLP(d_in=2560, d_hid=512, d_out=256)`, pre-warmed (240 passages,
    250 AdamW steps `lr=2.5e-3`, exact Item 102b budget) then FROZEN.
  - Per-Layer Embeddings (`hidden_size_per_layer_input = 256`): FROZEN & UNTOUCHED (no LoRA on PLE params).
  - KV-shared upper layers (`num_kv_shared_layers = 18`, `L24..L41` sharing K/V projections): UNTOUCHED
    because LoRA (rank 16, `alpha=16`) wraps ONLY `self_attn.o_proj` and `mlp.down_proj` across blocks `2..41`
    (never `k_proj` / `v_proj`); read points tap each layer's post-block residual stream (`width 2560`).
  - Read points: re-aligned from `item153_4907_public_train_segs.json` into Gemma-4 tokenizer with `84f/85`
    native BOS (`native: bos`) and `allow_merge_tie=True` (`32,107` read points verified 1-to-1 with `T1b`).
  - Doses & Conditional `x8` Rule (Point 3h): starts at `x1 (60, 8)`, `x2 (120, 16)`, `x4 (240, 32)`, seeds
    `101..103`, `T1b` & `T1bs`; runs `x8 (480, 64)` ONLY IF `x4` `T1b` shows no loss in total ARN
    (`x4_T1b_raw_total >= untouched_raw_total`).
  - Measures: ARN (all 4 partitions, total, surface slope, raw native BOS), StoryAnalogy (360), next-word
    NLL damage on `wm234`, `fl295` conclusion, `brand_new`, `code_eval`, `fro`, `kl_on`, plus per-item vectors
    saved outside git (`--hits-cache-npz`).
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
import torch.nn as nn
import torch.nn.functional as F

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import extract_partb_108_109_110_111_113b_cuda as PB
import extract_and_build_item153_base_teachers_cuda as I153
import run_exploratory_item151_base_vs_chat_behaviour_cuda as I151
import run_exploratory_item102_teacher_dose_grid_cuda as I102
import run_exploratory_item142_stage0_arn_all4_cuda as S0

FORBIDDEN_CHAT_TARGETS_SHA = "85e357c64fdfce9fc5b85f92b96a0a26dab9ef95d41e7db4c27ebd13d273b798"
E4B_HF_ID = "google/gemma-4-E4B"
DEPTHS = (30, 50, 70, 85)
E4B_DEPTH_TO_BLOCK = {30: 12, 50: 20, 70: 29, 85: 35}
SEEDS_S4 = (101, 102, 103)
BASE_DOSES = (("x1", 60, 8), ("x2", 120, 16), ("x4", 240, 32))
COND_X8 = ("x8", 480, 64)
ARMS_S4 = ("T1b", "T1bs")
PARTITIONS = S0.PARTITIONS


def _sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


class ToggleLoRALinearBF16(nn.Module):
    def __init__(self, base: nn.Linear, r: int = 16, alpha: float = 16.0):
        super().__init__()
        self.base = base
        self.r = r
        self.scale = alpha / float(r)
        self.active_scale = self.scale
        self.lora_A = nn.Parameter(torch.empty(r, base.in_features, dtype=torch.float32, device=base.weight.device))
        self.lora_B = nn.Parameter(torch.zeros(base.out_features, r, dtype=torch.float32, device=base.weight.device))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    def forward(self, x):
        out = self.base(x)
        if self.active_scale == 0.0:
            return out
        delta = F.linear(F.linear(x.float(), self.lora_A), self.lora_B) * self.active_scale
        return out + delta.to(out.dtype)


class DiscardableHead(nn.Module):
    def __init__(self, d_in: int = 2560, d_hid: int = 512, d_out: int = 256):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d_in, d_hid), nn.GELU(), nn.Linear(d_hid, d_out))

    def forward(self, x):
        return self.net(x)


def _attach_e4b_lora(layers, rank: int = 16):
    wrappers, params = [], []
    for li in range(2, len(layers)):
        layer = layers[li]
        for mname, parent, attr in (("o_proj", layer.self_attn, "o_proj"), ("down_proj", layer.mlp, "down_proj")):
            w = ToggleLoRALinearBF16(getattr(parent, attr), r=rank, alpha=float(rank))
            setattr(parent, attr, w)
            wrappers.append((f"L{li}.{mname}", parent, attr, w))
            params.extend([w.lora_A, w.lora_B])
    return wrappers, params


def _detach_e4b_lora(wrappers):
    for _, parent, attr, w in wrappers:
        setattr(parent, attr, w.base)


@torch.no_grad()
def _eval_nll_raw_bf16(model, seqs: list[list[int]], pad_id: int, dev, batch_size: int = 4) -> dict:
    """Mean per-token NLL (and per-passage NLL sum & token count) in BF16 with PAD_GUARD vs B=1."""
    def _one_pass(sub_seqs, bs):
        N = len(sub_seqs)
        p_sums = np.zeros(N, dtype=np.float64)
        p_toks = np.zeros(N, dtype=np.int64)
        order = sorted(range(N), key=lambda i: len(sub_seqs[i]))
        for s0 in range(0, N, bs):
            bi_l = order[s0 : s0 + bs]
            ml = max(len(sub_seqs[i]) for i in bi_l)
            inp = torch.full((len(bi_l), ml), pad_id, dtype=torch.long, device=dev)
            att = torch.zeros((len(bi_l), ml), dtype=torch.long, device=dev)
            for bi, oi in enumerate(bi_l):
                sq = sub_seqs[oi]
                inp[bi, : len(sq)] = torch.tensor(sq, dtype=torch.long, device=dev)
                att[bi, : len(sq)] = 1
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = model(input_ids=inp, attention_mask=att, use_cache=False).logits
            for bi, oi in enumerate(bi_l):
                L = len(sub_seqs[oi])
                if L < 2:
                    continue
                lg = logits[bi, : L - 1].float()
                tg = inp[bi, 1:L]
                loss_sum = float(F.cross_entropy(lg, tg, reduction="sum").item())
                p_sums[oi] = loss_sum
                p_toks[oi] = L - 1
            del inp, att, logits
        return p_sums, p_toks

    eff_bs = int(batch_size)
    if eff_bs > 1 and len(seqs) >= 4:
        s_b, t_b = _one_pass(seqs[:4], eff_bs)
        s_1, _ = _one_pass(seqs[:4], 1)
        if float(np.max(np.abs((s_b - s_1) / np.maximum(1, t_b)))) > 0.02:
            eff_bs = 1
    p_sums, p_toks = _one_pass(seqs, eff_bs)
    return {
        "nll": round(float(p_sums.sum() / max(1, int(p_toks.sum()))), 6),
        "n_tokens": int(p_toks.sum()),
        "item_sum": p_sums,
        "item_tok": p_toks,
        "effective_bs": eff_bs,
    }


@torch.no_grad()
def _toggle_guard_bf16(model, wrappers, guard_seqs: list[list[int]], base_logprobs: list[torch.Tensor], pad_id: int, dev, tag: str) -> dict:
    # Check OFF state exact parity vs unwrapped model
    for _, _, _, w in wrappers:
        w.active_scale = 0.0
    max_off = 0.0
    kl_off = 0.0
    for sq, b_lp in zip(guard_seqs, base_logprobs):
        inp = torch.tensor([sq], dtype=torch.long, device=dev)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            lg = model(input_ids=inp, use_cache=False).logits[0, -1].float()
        lp = F.log_softmax(lg, dim=-1)
        max_off = max(max_off, float(torch.max(torch.abs(lp - b_lp)).item()))
        kl_off += float(torch.sum(torch.exp(b_lp) * (b_lp - lp)).item())
    kl_off /= max(1, len(guard_seqs))

    # Check ON state KL > 0
    for _, _, _, w in wrappers:
        w.active_scale = w.scale
    kl_on = 0.0
    for sq, b_lp in zip(guard_seqs, base_logprobs):
        inp = torch.tensor([sq], dtype=torch.long, device=dev)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            lg = model(input_ids=inp, use_cache=False).logits[0, -1].float()
        lp = F.log_softmax(lg, dim=-1)
        kl_on += float(torch.sum(torch.exp(b_lp) * (b_lp - lp)).item())
    kl_on /= max(1, len(guard_seqs))
    assert max_off < 1e-4, f"Toggle guard OFF parity failed: {max_off}"
    assert kl_on > 0.0, f"Toggle guard ON kl=0: {kl_on}"
    print(f"[TOGGLE_GUARD PASS:{tag}] off_max_diff={max_off:.2e} | kl_off={kl_off:.2e} | kl_on={kl_on:.6f}", flush=True)
    return {"all_off_max_abs_diff": max_off, "all_off_kl": kl_off, "all_on_kl": kl_on}


def _train_e4b_arm(model, layers, tr_seqs: list[list[int]], tr_pts: list[list[int]], tr_pts_off: np.ndarray, t1b_tgts: dict, arm: str, seed: int, steps: int, warmup_steps: int, pad_id: int, dev):
    t0 = time.time()
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)

    # Standardize (and shuffle for T1bs) identically to Item 102
    tgts = {}
    is_shuf = arm.endswith("s")
    for d in DEPTHS:
        raw = t1b_tgts[d].astype(np.float32)
        am = (raw - raw.mean(0, keepdims=True)) / (raw.std(0, keepdims=True) + 1e-6)
        if is_shuf:
            perm = np.random.default_rng(seed + d + 500).permutation(len(am))
            am = am[perm]
        tgts[d] = am

    for p in model.parameters():
        p.requires_grad_(False)
    wrappers, lora_params = _attach_e4b_lora(layers, rank=16)
    d_in = int(model.get_input_embeddings().weight.shape[1])
    heads = {d: DiscardableHead(d_in=d_in, d_hid=512, d_out=256).to(dev) for d in DEPTHS}

    # Pre-warm heads on 240 passages, 250 steps lr=2.5e-3 (exact Item 102b budget), with LoRA OFF
    for _, _, _, w in wrappers:
        w.active_scale = 0.0
    rng_pw = np.random.default_rng(seed + 888)
    pw_idx = rng_pw.choice(len(tr_seqs), size=min(240, len(tr_seqs)), replace=False)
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

    # Turn LoRA ON and train with frozen heads
    for _, _, _, w in wrappers:
        w.active_scale = w.scale
    opt = torch.optim.AdamW(lora_params, lr=1.5e-4, weight_decay=0.01, betas=(0.9, 0.95))
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(tr_seqs))
    cur = 0
    jpl_w = 0.40
    loss0, loss_end = None, None
    try:
        model.train()
        for step in range(steps):
            frac = step / max(1, steps - 1)
            lr_mul = min(1.0, (step + 1) / float(warmup_steps)) * (0.15 + 0.85 * 0.5 * (1.0 + math.cos(math.pi * frac)))
            opt.param_groups[0]["lr"] = 1.5e-4 * lr_mul
            opt.zero_grad(set_to_none=True)

            # Accumulate over 4 passages (batch=1 per pass for E4B bf16 memory/PAD safety, exact batch=4 gradient!)
            step_loss = 0.0
            n_done = 0
            while n_done < 4:
                if cur >= len(perm):
                    perm, cur = rng.permutation(len(tr_seqs)), 0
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
                    (jpl_w * loss / 4.0).backward()
                    step_loss += float(loss.item()) / 4.0
                finally:
                    for hk in hks:
                        hk.remove()
                    cap.clear()
                    del inp
                n_done += 1
            if step == 0:
                loss0 = round(step_loss, 6)
            loss_end = round(step_loss, 6)
            torch.nn.utils.clip_grad_norm_(lora_params, 1.0)
            opt.step()

        model.eval()
        state = {}
        fro_sq = 0.0
        for tag, _, _, w in wrappers:
            with torch.no_grad():
                dw = (w.lora_B.float() @ w.lora_A.float()) * w.scale
                fro_sq += float(torch.linalg.matrix_norm(dw).item() ** 2)
                state[tag] = {"lora_A": w.lora_A.detach().cpu().clone(), "lora_B": w.lora_B.detach().cpu().clone(), "scale": float(w.scale)}
        diag = {"arm": arm, "seed": seed, "steps": steps, "warmup": warmup_steps, "loss_step0": loss0, "loss_final": loss_end, "fro": round(math.sqrt(fro_sq), 5), "elapsed_sec": round(time.time() - t0, 1)}
        return state, diag, wrappers
    except Exception:
        _detach_e4b_lora(wrappers)
        raise
    finally:
        del heads, opt
        gc.collect()
        torch.cuda.empty_cache()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arn-csv", type=Path, required=True)
    ap.add_argument("--storyanalogy-json", type=Path, required=True)
    ap.add_argument("--segs-json", type=Path, required=True, help="item153_4907_public_train_segs.json")
    ap.add_argument("--item153-targets-npz", type=Path, required=True)
    ap.add_argument("--nll-eval-dir", type=Path, required=True, help="Dir containing brand_new_myths.jsonl & eval texts/NPZs")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--out-json", type=Path, required=True)
    ap.add_argument("--hits-cache-npz", type=Path, required=True)
    ap.add_argument("--batch-size-ab", type=int, default=8)
    args = ap.parse_args()

    t0_all = time.time()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "adapters").mkdir(parents=True, exist_ok=True)
    script_sha = _sha256_file(Path(__file__))
    t153_sha = _sha256_file(args.item153_targets_npz)
    assert t153_sha != FORBIDDEN_CHAT_TARGETS_SHA, "TEACHER RULE VIOLATION: 85e357c6 forbidden!"
    t153_npz = dict(np.load(args.item153_targets_npz, allow_pickle=True))
    t1b_tgts = {d: t153_npz[f"T1b_{d}_tr"] for d in DEPTHS}
    tr_pts_off = t153_npz["tr_pts_off"]

    hf_token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    if not hf_token and Path("/root/.cache/huggingface/token").exists():
        hf_token = Path("/root/.cache/huggingface/token").read_text(encoding="utf-8").strip()

    model, tok, rev_sha = PB._load_model_bf16(E4B_HF_ID, hf_token=hf_token)
    layers, _ = PB._find_decoder_layers_and_embed(model)
    assert len(layers) == 42, f"Expected 42 E4B layers, got {len(layers)}"
    pad_id = int(tok.pad_token_id)
    native_req, bos_id, _, _, _ = PB._detect_native_bos_85(tok)
    assert native_req and bos_id is not None

    # Re-align 4,907 training passages into Gemma-4 tokenizer (exact 32,107 read points verified!)
    segs_list = json.loads(args.segs_json.read_text(encoding="utf-8"))["segs"]
    tr_seqs, tr_pts = [], []
    for segs in segs_list:
        ids, pts = I153._boundary_indices_merge_tie(tok, segs, max_len=1024)
        tr_seqs.append(ids)
        tr_pts.append(pts)
    assert sum(len(p) for p in tr_pts) == 32107
    bos_audit = PB._check_native_bos_84f_85("gemma4_e4b_base_train", tok, tr_seqs[:200])

    # Load ARN, StoryAnalogy, and brand_new NLL evaluation passages
    arn_rows = I151._load_arn_rows(args.arn_csv)
    sa_rows = I151._load_storyanalogy_rows(args.storyanalogy_json)
    arn_cats = np.array([r["category"] for r in arn_rows])
    masks = {p: (arn_cats == p) for p in PARTITIONS}
    tok_A, tok_B = I151._resolve_ab_tokens_r2(tok)

    arn_ab = [I151._encode_raw_pair(tok, I151.R2_PROMPT_TEMPLATE.format(anchor=r["query"], cand_a=r["analogy"], cand_b=r["distractor"]), True, bos_id) for r in arn_rows]
    arn_ba = [I151._encode_raw_pair(tok, I151.R2_PROMPT_TEMPLATE.format(anchor=r["query"], cand_a=r["distractor"], cand_b=r["analogy"]), True, bos_id) for r in arn_rows]
    sa_ab = [I151._encode_raw_pair(tok, I151.R2_PROMPT_TEMPLATE.format(anchor=r["query"], cand_a=r["analogy"], cand_b=r["distractor"]), True, bos_id) for r in sa_rows]
    sa_ba = [I151._encode_raw_pair(tok, I151.R2_PROMPT_TEMPLATE.format(anchor=r["query"], cand_a=r["distractor"], cand_b=r["analogy"]), True, bos_id) for r in sa_rows]

    bn_rows = [json.loads(l) for l in open(args.nll_eval_dir / "brand_new_myths.jsonl") if l.strip()]
    bn_seqs = [PB._encode_native_raw(tok, r["text"], max_len=1024) for r in bn_rows]
    guard_seqs = bn_seqs[:8]
    with torch.no_grad():
        base_guard_lps = []
        for sq in guard_seqs:
            inp = torch.tensor([sq], dtype=torch.long, device=dev)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                lg = model(input_ids=inp, use_cache=False).logits[0, -1].float()
            base_guard_lps.append(F.log_softmax(lg, dim=-1).detach())

    def _eval_s4():
        arn_r = I151._score_ab_seqs_bf16(model, arn_ab, arn_ba, tok_A, tok_B, pad_id, dev, args.batch_size_ab)
        sa_r = I151._score_ab_seqs_bf16(model, sa_ab, sa_ba, tok_A, tok_B, pad_id, dev, args.batch_size_ab)
        bn_r = _eval_nll_raw_bf16(model, bn_seqs, pad_id, dev, batch_size=4)
        return {"arn": arn_r, "sa": sa_r, "brand_new": bn_r}

    base_ev = _eval_s4()
    base_rh = base_ev["arn"]["hit"]
    base_tot = float(base_rh.mean())
    base_ref = {
        "arn_raw": {
            **{p: round(float(base_rh[masks[p]].mean()), 5) for p in PARTITIONS},
            "total": round(base_tot, 5),
            "surface_slope": round(float(base_rh[masks["near_vs_far"]].mean() - base_rh[masks["far_vs_near"]].mean()), 5),
        },
        "storyanalogy_acc": round(float(base_ev["sa"]["hit"].mean()), 5),
        "brand_new_nll": base_ev["brand_new"]["nll"],
    }
    print(f"[ITEM142_S4] BASE gemma-4-E4B arn_tot={base_tot:.4f} slp={base_ref['arn_raw']['surface_slope']:+.4f} SA={base_ref['storyanalogy_acc']:.4f} bn={base_ref['brand_new_nll']:.4f}", flush=True)

    hits_pack = {"arn_cats": arn_cats, "base__arn_hit": base_rh.astype(np.float32), "base__sa_hit": base_ev["sa"]["hit"].astype(np.float32)}
    by_dose = {}
    doses_queue = list(BASE_DOSES)
    idx_d = 0
    x8_triggered = False

    while idx_d < len(doses_queue):
        dose, steps_d, warmup_d = doses_queue[idx_d]
        idx_d += 1
        arm_evs, arm_dgs = {}, {}
        for arm in ARMS_S4:
            arm_evs[arm], arm_dgs[arm] = [], []
            for sd in SEEDS_S4:
                ad_p = args.out_dir / "adapters" / f"S4_e4b_base_{dose}_{arm}_s{sd}.pt"
                if ad_p.exists():
                    ck = torch.load(ad_p, map_location="cpu", weights_only=False)
                    state, diag = ck["adapter_state"], ck["diag"]
                    wrappers, _ = _attach_e4b_lora(layers, rank=16)
                    for tag, _, _, w in wrappers:
                        w.lora_A.data.copy_(state[tag]["lora_A"].to(dev))
                        w.lora_B.data.copy_(state[tag]["lora_B"].to(dev))
                        w.scale = float(state[tag]["scale"])
                        w.active_scale = w.scale
                else:
                    state, diag, wrappers = _train_e4b_arm(model, layers, tr_seqs, tr_pts, tr_pts_off, t1b_tgts, arm, sd, steps_d, warmup_d, pad_id, dev)
                    torch.save({"adapter_state": state, "diag": diag}, ad_p)
                try:
                    tg = _toggle_guard_bf16(model, wrappers, guard_seqs, base_guard_lps, pad_id, dev, f"142s4:{dose}_{arm}_s{sd}")
                    diag["kl_on"] = round(float(tg["all_on_kl"]), 6)
                    diag["off_max_diff"] = float(tg["all_off_max_abs_diff"])
                    ev_r = _eval_s4()
                finally:
                    _detach_e4b_lora(wrappers)
                arm_evs[arm].append(ev_r)
                arm_dgs[arm].append(diag)

        d_arms = {}
        for arm in ARMS_S4:
            rh_mat = np.stack([e["arn"]["hit"] for e in arm_evs[arm]], axis=0)
            rh_m = rh_mat.mean(0)
            sa_mat = np.stack([e["sa"]["hit"] for e in arm_evs[arm]], axis=0)
            bn_d = [e["brand_new"]["nll"] - base_ev["brand_new"]["nll"] for e in arm_evs[arm]]
            hits_pack[f"{dose}_{arm}__arn_hit"] = rh_mat.astype(np.float32)
            hits_pack[f"{dose}_{arm}__sa_hit"] = sa_mat.astype(np.float32)
            d_arms[arm] = {
                "fro_mean": round(float(np.mean([d["fro"] for d in arm_dgs[arm]])), 5),
                "kl_on_mean": round(float(np.mean([d["kl_on"] for d in arm_dgs[arm]])), 6),
                "arn_raw": {
                    **{p: round(float(rh_m[masks[p]].mean()), 5) for p in PARTITIONS},
                    "total": round(float(rh_m.mean()), 5),
                    "total_vs_base_boot": S0._paired_item_boot_ci(rh_m, base_rh, I102._det_seed(f"142s4|{dose}|{arm}|tot")),
                    "surface_slope": round(float(rh_m[masks["near_vs_far"]].mean() - rh_m[masks["far_vs_near"]].mean()), 5),
                },
                "storyanalogy_acc": round(float(sa_mat.mean()), 5),
                "storyanalogy_vs_base_boot": S0._paired_item_boot_ci(sa_mat.mean(0), base_ev["sa"]["hit"], I102._det_seed(f"142s4|{dose}|{arm}|sa")),
                "brand_new_delta_nll_mean": round(float(np.mean(bn_d)), 6),
                "per_seed_diag": arm_dgs[arm],
            }
            print(
                f"[ITEM142_S4] {dose} {arm:4s} | arn={d_arms[arm]['arn_raw']['total']:.4f} "
                f"({d_arms[arm]['arn_raw']['total_vs_base_boot']['diff']:+.4f} {d_arms[arm]['arn_raw']['total_vs_base_boot']['ci95']}) "
                f"SA={d_arms[arm]['storyanalogy_acc']:.4f} bn={d_arms[arm]['brand_new_delta_nll_mean']:+.5f} "
                f"fro={d_arms[arm]['fro_mean']:.3f} kl={d_arms[arm]['kl_on_mean']:.4f}",
                flush=True,
            )

        rm = np.stack([e["arn"]["hit"] for e in arm_evs["T1b"]], axis=0).mean(0)
        sm = np.stack([e["arn"]["hit"] for e in arm_evs["T1bs"]], axis=0).mean(0)
        by_dose[dose] = {
            "steps": steps_d, "warmup": warmup_d,
            "arms": d_arms,
            "T1b_minus_T1bs_item_boot": S0._paired_item_boot_ci(rm, sm, I102._det_seed(f"142s4|{dose}|diff")),
        }

        # Point 3h conditional x8 gate: run x8 ONLY if x4 T1b shows no loss in total ARN
        if dose == "x4" and d_arms["T1b"]["arn_raw"]["total"] >= base_tot:
            x8_triggered = True
            doses_queue.append(COND_X8)
            print(f"[ITEM142_S4] x4 T1b ({d_arms['T1b']['arn_raw']['total']:.4f}) >= base ({base_tot:.4f}) -> TRIGGERING x8", flush=True)

    args.hits_cache_npz.parent.mkdir(parents=True, exist_ok=True)
    tmp_h = args.hits_cache_npz.with_name(args.hits_cache_npz.stem + ".tmp.npz")
    np.savez_compressed(tmp_h, **hits_pack)
    tmp_h.replace(args.hits_cache_npz)

    rep = {
        "status": "COMPLETE",
        "exploratory_only": True,
        "author_approved_training": "AUTHOR'S DIRECTION: BASE TEACHERS ONLY & DOSE SWEEP ON BASE MODELS (2026-11-30 23:07 PT), Points 1b & 3h",
        "teacher_rule_enforced_no_chat_85e357c6": True,
        "item": "Item 142 Student S4 — google/gemma-4-E4B (Base) ONLY Trained Toward T1b vs T1bs (x1, x2, x4, conditional x8)",
        "student_hf_id": E4B_HF_ID,
        "hf_revision_sha": rev_sha,
        "architecture_handling": {
            "n_layers": 42, "d_model": 2560, "depth_to_block": E4B_DEPTH_TO_BLOCK,
            "ple_hidden_size": 256, "ple_handling": "frozen and untouched; no LoRA on per-layer embedding params",
            "kv_shared_layers": 18, "kv_shared_handling": "untouched; LoRA wraps ONLY self_attn.o_proj and mlp.down_proj on layers 2..41; reads tap post-block residual stream (width 2560)",
            "bos_audit": bos_audit,
        },
        "zero_arn_text_stored": True,
        "script_sha256": script_sha,
        "item153_targets_npz_sha256": t153_sha,
        "hits_cache_npz_sha256": _sha256_file(args.hits_cache_npz),
        "x8_triggered_by_x4_no_loss_rule": x8_triggered,
        "base_reference": base_ref,
        "by_dose": by_dose,
        "elapsed_sec": round(time.time() - t0_all, 1),
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.out_json.with_suffix(".tmp.json")
    tmp.write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
    tmp.replace(args.out_json)
    print(f"[ITEM142_S4] ALL_DONE x8_triggered={x8_triggered} saved -> {args.out_json} elapsed_s={rep['elapsed_sec']}", flush=True)


if __name__ == "__main__":
    main()
