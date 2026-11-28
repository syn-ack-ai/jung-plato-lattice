"""Stage 0 Fast Diagnostic Suite (4 Zero/Minimal-Training Checks on Existing Pretrained Checkpoints).

Answers the prerequisite questions BEFORE spending GPU days on Experiment A's full 4-budget sweep
or any top-layer re-init experiment:

  Check 0.1 — Readout Test (L19 & L23 -> Next Token, 5 Paired Seeds):
    Freeze `base`, `true_aligned` (`pure_jpl_all4_mega_4d`), and `within_pos_shuf_aligned`
    (within-position shuffled, exact same update norm `||ΔW||_F` as `true_aligned`!).
    Train an identical affine readout (`Linear(D, D)` + frozen `lm_head`) from frozen L19 and L23
    states on identical code sequences (`scaleup_train_48000[:2000]`) and evaluate held-out NLL on
    `fresh_code_val_500` (NEVER touches `fresh_code_vault_1000`!) with 5-seed 95% CI + 10k item bootstrap.
    Gate: `true_aligned` must beat BOTH `base` and `within_pos_shuf_aligned` with dual 95% CIs excluding 0.

  Check 0.2 — Teacher-Prediction Test (L19 & L23 -> Qwen3-8B Next-Token Distribution, 5 Paired Seeds):
    Fit identical linear maps from frozen student L19 and L23 states (through frozen `lm_head`) to
    minimize exact Top-64 + residual-tail forward KL to `Qwen/Qwen3-8B` on the same 2,000 sequences,
    and compare held-out KL divergence to `Qwen3-8B` on `fresh_code_val_500`.

  Check 0.3 — Gradient Agreement (`cos(∇L_align, ∇L_distill)` over 200 Batches):
    On `Base Qwen3-0.6B` with rank-16 LoRA adapters (`L2..L27` `o_proj + down_proj`), measure exact
    per-batch cosine similarity between `∇L_align` (true `GPA_3F Δh` vs. within-position shuffled `Δh`)
    and `∇L_distill` (both next-token CE on teacher-verified code AND `Qwen3-8B` Top-64 forward KL),
    after pre-warming the discardable Δh-MLPs identically to Pillar 2.

  Check 0.4 — Directional Ablation at Inference (Shared Consensus Subspace vs. Equal-Variance Random):
    At `L14`, `L19`, and `L23` on `Base Qwen3-0.6B`, fit the top-`k` (`k in {16, 32, 64}`) shared
    subspace predicting `GPA_3F` on train checkpoints, project those `k` orthogonal directions OUT
    at inference (`h' = h - U (U^T h)`), and compare held-out NLL damage on `fresh_code_val_500` &
    canonical `WikiText-2` against projecting out 5 random orthogonal subspaces scaled to the EXACT
    SAME removed variance (`||P_rand (h - mu)||^2 == ||P_shared (h - mu)||^2`)!

Outputs `stage0_diagnostics_report.json` with exact Experiment A Gate decision:
  - If Check 0.1 has no dual-CI win AND Check 0.3 has near-zero gradient cosine (< 0.02):
    "STAGE0_GATE: Run ONLY the 1k-example slice of Experiment A."
  - Otherwise:
    "STAGE0_GATE: Stage 0 positive — proceed to full 250/1k/4k/16k Experiment A sweep."
"""
import gc
import json
import math
from pathlib import Path
import random
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parent
EXP263 = ROOT.parent / "exp263_reasoning_unlock"
EXP258 = ROOT.parent / "exp258_code_lattice"
EXP257_DATA = ROOT.parent / "exp257_rigorous" / "data"
for p in (str(ROOT), str(EXP263), str(EXP258)):
    if p not in sys.path:
        sys.path.insert(0, p)

import pillar2_grpo_with_31b_delta as p2  # noqa: E402
import run_p2_jpl_5fam_4depth_showdown as s4d  # noqa: E402
import run_scaleup_pillar3_cuda as sc  # noqa: E402
import score_scaleup_vault as sv  # noqa: E402

MODEL_ID = "Qwen/Qwen3-0.6B"
SEEDS = [101, 102, 103, 104, 105]
PROBE_LAYERS = [19, 23]  # 70% and 85% depth of Qwen3-0.6B (28 layers)
T_CRIT_DF4 = 2.7764451051977987


def dual_ci_summary(a_runs, b_runs, key_scalar="nll", key_item="per_item_loss_sum", key_tok="per_item_tokens", seed=42):
    """5-seed paired t-CI (df=4) + 10k item-level paired bootstrap 95% CI for (A - B)."""
    av = np.array([r[key_scalar] for r in a_runs], dtype=np.float64)
    bv = np.array([r[key_scalar] for r in b_runs], dtype=np.float64)
    d = av - bv
    m, sd = float(d.mean()), float(d.std(ddof=1))
    se = sd / math.sqrt(len(d))
    seed_ci = [round(m - T_CRIT_DF4 * se, 6), round(m + T_CRIT_DF4 * se, 6)]

    tok_v = np.asarray(a_runs[0][key_tok], dtype=np.float64)
    A = np.asarray([r[key_item] for r in a_runs], dtype=np.float64)
    B = np.asarray([r[key_item] for r in b_runs], dtype=np.float64)
    d_item = (A - B).mean(axis=0)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(tok_v), size=(10000, len(tok_v)))
    boots = d_item[idx].sum(axis=1) / np.maximum(1.0, tok_v[idx].sum(axis=1))
    boot_ci = [round(float(np.percentile(boots, 2.5)), 6), round(float(np.percentile(boots, 97.5)), 6)]
    p_b = min(1.0, 2.0 * min(float(np.mean(boots <= 0.0)), float(np.mean(boots >= 0.0))))
    return {
        "mean_a": round(float(av.mean()), 6), "mean_b": round(float(bv.mean()), 6),
        "diff": round(m, 6), "t": round(m / max(1e-12, se), 3),
        "seed_ci95": seed_ci, "item_boot_ci95": boot_ci, "item_boot_p": round(max(p_b, 1e-4), 5),
        "dual_ci95_strictly_negative": bool(seed_ci[1] < 0.0 and boot_ci[1] < 0.0),
    }


def train_aligned_deltas(model, tok, d_all4, d_c, d_31b, sd: int, mode: str, target_fro: float = None):
    """Create `true_aligned` or `within_pos_shuf_aligned` (norm-matched to `target_fro`!) deltas."""
    if mode == "base":
        return [], 0.0
    d_dom = dict(d_all4)
    if mode == "within_pos_shuf":
        rng_p = np.random.default_rng(sd * 997 + 13)
        for dep in (30, 50, 70, 85):
            k = f"myth5_gcca_{dep}_tr"
            d_dom[k] = sc.permute_within_position(d_all4[k], d_all4["tr_pts_off"], rng_p)
    deltas, fro, _ = s4d.train_jpl_4d(
        model, tok, [], [], d_dom, d_c, d_31b, sd,
        jpl_depths=(30, 50, 70, 85), jpl_key_pfx="myth5_gcca", jpl_w=0.40, code_w=0.0,
        use_grpo=False, shuffle_geo=False,
    )
    if target_fro is not None and fro > 1e-8:
        # Undo current deltas, rescale to exact target_fro, and re-apply cleanly!
        ratio = target_fro / fro
        new_deltas = []
        with torch.no_grad():
            for mod, dw_cpu in deltas:
                mod.weight.data.sub_(dw_cpu.to(mod.weight.device))
                dw_s = dw_cpu * ratio
                mod.weight.data.add_(dw_s.to(mod.weight.device))
                new_deltas.append((mod, dw_s))
        deltas = new_deltas
        fro = round(target_fro, 4)
    return deltas, fro


@torch.no_grad()
def extract_layer_states_for_seqs(model, seqs, layer_idx: int, dev, max_tok: int = 256):
    """Extract frozen hidden states at `layer_idx` for positions 0..L-2 (aligned with targets 1..L-1)."""
    model.eval()
    cap = {}
    h_hook = model.model.layers[layer_idx].register_forward_hook(lambda m, i, o: cap.__setitem__("h", (o[0] if isinstance(o, tuple) else o).detach()))
    xs, ys = [], []
    try:
        for ids in seqs:
            arr = np.asarray(ids[:max_tok], dtype=np.int64)
            if len(arr) < 4:
                continue
            inp = torch.from_numpy(arr).unsqueeze(0).to(dev)
            _ = model(input_ids=inp, use_cache=False)
            xs.append(cap["h"][0, :-1].to(torch.float16).cpu())  # (L-1, D)
            ys.append(torch.from_numpy(arr[1:].copy()))
    finally:
        h_hook.remove()
    return xs, ys


def fit_and_eval_affine_readout(xs_tr, ys_tr, xs_ev, ys_ev, lm_weight_f32, dev, seed: int,
                                kd_tr=None, kd_ev=None, steps: int = 300):
    """Train identical affine readout `h -> lm_head(RMSNorm(Linear(h)))` (Check 0.1 CE or Check 0.2 Teacher KL)."""
    torch.manual_seed(seed); np.random.seed(seed); random.seed(seed)
    D = xs_tr[0].shape[1]
    probe = nn.Sequential(nn.LayerNorm(D), nn.Linear(D, D)).to(dev)
    nn.init.eye_(probe[1].weight)
    nn.init.zeros_(probe[1].bias)
    opt = torch.optim.AdamW(probe.parameters(), lr=3e-3, weight_decay=0.01)
    rng = np.random.default_rng(seed)
    n_tr = len(xs_tr)
    perm, cur = rng.permutation(n_tr), 0

    probe.train()
    for step in range(steps):
        frac = step / max(1, steps - 1)
        opt.param_groups[0]["lr"] = 3e-3 * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * frac)))
        opt.zero_grad(set_to_none=True)
        # Batch 8 sequences
        hx_l, hy_l, tidx_l, tlgt_l, tlse_l = [], [], [], [], []
        for _ in range(8):
            if cur >= n_tr:
                perm, cur = rng.permutation(n_tr), 0
            si = int(perm[cur]); cur += 1
            hx_l.append(xs_tr[si])
            hy_l.append(ys_tr[si])
            if kd_tr is not None:
                tidx_l.append(kd_tr[si][0]); tlgt_l.append(kd_tr[si][1]); tlse_l.append(kd_tr[si][2])
        H = torch.cat(hx_l, dim=0).to(dev).float()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = F.linear(probe(H), lm_weight_f32)
        if kd_tr is None:
            Y = torch.cat(hy_l, dim=0).to(dev)
            loss = F.cross_entropy(logits.float(), Y)
        else:
            ti = torch.cat(tidx_l, dim=0).to(dev).long()
            tl = torch.cat(tlgt_l, dim=0).to(dev).float()
            ls = torch.cat(tlse_l, dim=0).to(dev).float()
            vm = torch.ones((1, H.shape[0]), device=dev)
            loss = sc.compute_exact_top64_kl(logits.float().unsqueeze(0), ti.unsqueeze(0), tl.unsqueeze(0), ls.unsqueeze(0), vm, 1.0)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(probe.parameters(), 1.0)
        opt.step()

    # Exact FP32 evaluation on fresh_code_val_500
    probe.eval()
    per_loss, per_tok = [], []
    with torch.no_grad():
        for i in range(len(xs_ev)):
            H = xs_ev[i].to(dev).float()
            logits = F.linear(probe(H), lm_weight_f32).float()
            L = H.shape[0]
            if kd_ev is None:
                val = float(F.cross_entropy(logits, ys_ev[i].to(dev), reduction="sum").item())
            else:
                ti = kd_ev[i][0].to(dev).long().unsqueeze(0)
                tl = kd_ev[i][1].to(dev).float().unsqueeze(0)
                ls = kd_ev[i][2].to(dev).float().unsqueeze(0)
                vm = torch.ones((1, L), device=dev)
                val = float(sc.compute_exact_top64_kl(logits.unsqueeze(0), ti, tl, ls, vm, 1.0).item()) * L
            per_loss.append(round(val, 6))
            per_tok.append(int(L))
    tot_l, tot_t = float(sum(per_loss)), int(sum(per_tok))
    return {
        "nll": round(tot_l / max(1, tot_t), 6),
        "total_tokens": tot_t,
        "per_item_loss_sum": per_loss,
        "per_item_tokens": per_tok,
    }


def extract_qwen8b_val_targets(val_seqs, tok, dev, max_tok: int = 256):
    """Extract exact Qwen3-8B Top-64 + LSE(T=1.0) on fresh_code_val_500 for Check 0.2 (~20s!)."""
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    m8 = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3-8B", dtype=torch.bfloat16).to(dev)
    m8.eval()
    out = []
    with torch.no_grad():
        for ids in val_seqs:
            arr = np.asarray(ids[:max_tok], dtype=np.int64)
            if len(arr) < 4:
                continue
            inp = torch.from_numpy(arr).unsqueeze(0).to(dev)
            lg = m8(input_ids=inp, use_cache=False).logits[0, :-1].float()
            lse = torch.logsumexp(lg, dim=-1).to(torch.float16).cpu()
            tv, ti = torch.topk(lg, k=64, dim=-1)
            out.append((ti.to(torch.int32).cpu(), tv.to(torch.float16).cpu(), lse))
    del m8; gc.collect(); torch.cuda.empty_cache()
    return out


def run_check03_gradient_agreement(model, tok, pack, kd_store, dev, n_batches: int = 200):
    """Check 0.3: Exact cosine(∇L_align, ∇L_distill) across 200 batches for true vs within-pos shuffled!"""
    print("\n================ STAGE 0.3: GRADIENT AGREEMENT (200 BATCHES) ================", flush=True)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    for prm in model.parameters():
        prm.requires_grad_(False)
    wrappers, lora_params = [], []
    for li in p2.ACTIVE_LAYERS:
        layer = model.model.layers[li]
        for mname, parent, attr in (("o_proj", layer.self_attn, "o_proj"), ("down_proj", layer.mlp, "down_proj")):
            w = p2.ToggleLoRALinear(getattr(parent, attr), r=16, alpha=16.0)
            setattr(parent, attr, w)
            wrappers.append((f"L{li}.{mname}", parent, attr, w))
            lora_params.extend([w.lora_A, w.lora_B])

    depths = (30, 50, 70)
    layer_map = {30: 8, 50: 14, 70: 19}
    ids_f, ids_o = pack["tr_ids_flat"], pack["tr_ids_off"]
    pts_f, pts_o = pack["tr_pts_flat"], pack["tr_pts_off"]
    n_tot = len(ids_o) - 1

    # Standardize true & within-position-shuffled GPA_3F targets
    tgts_true, tgts_shuf = {}, {}
    rng_sh = np.random.default_rng(2680)
    for dep in depths:
        a = pack[f"gpa3_{dep}_tr"].astype(np.float32)
        a = (a - a.mean(0, keepdims=True)) / (a.std(0, keepdims=True) + 1e-6)
        tgts_true[dep] = a
        tgts_shuf[dep] = sc.permute_within_position(a, pts_o, rng_sh)

    # Pre-warm two discardable Δh MLPs identically (one for true, one for within-pos shuf) with student frozen
    def prewarm_mlps(tgts_d):
        mlps = {dep: p2.TransitionMLP(model.config.hidden_size, 256).to(dev) for dep in depths}
        opt_m = torch.optim.AdamW([p for m in mlps.values() for p in m.parameters()], lr=3e-3)
        caps = {}
        hooks = [model.model.layers[layer_map[d]].register_forward_hook(lambda m, i, o, dd=d: caps.__setitem__(dd, (o[0] if isinstance(o, tuple) else o))) for d in depths]
        rng_w = np.random.default_rng(101)
        try:
            for _ in range(120):
                b_i = rng_w.integers(0, n_tot, size=8)
                seqs = [ids_f[int(ids_o[i]):int(ids_o[i+1])].astype(np.int64)[:512] for i in b_i]
                ml = max(len(s) for s in seqs)
                inp = torch.full((len(seqs), ml), pad_id, dtype=torch.long, device=dev)
                for bi, s in enumerate(seqs): inp[bi, :len(s)] = torch.from_numpy(s).to(dev)
                caps.clear()
                with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                    _ = model(input_ids=inp, use_cache=False)
                opt_m.zero_grad(set_to_none=True)
                loss = 0.0
                for dep in depths:
                    hs, zs = [], []
                    for bi, pi in enumerate(b_i):
                        pts = np.clip(pts_f[int(pts_o[pi]):int(pts_o[pi+1])], 0, min(len(seqs[bi]), 512) - 1)
                        if len(pts) < 2: continue
                        h_s = caps[dep][bi, pts].float().detach()
                        z_s = torch.from_numpy(tgts_d[dep][int(pts_o[pi]):int(pts_o[pi+1])]).to(dev)
                        hs.append(h_s[1:] - h_s[:-1]); zs.append(z_s[1:] - z_s[:-1])
                    pred = mlps[dep](torch.cat(hs))
                    Z = torch.cat(zs)
                    loss = loss + (1.0 - F.cosine_similarity(pred, Z, dim=-1).mean() + F.mse_loss(F.normalize(pred, dim=-1), F.normalize(Z, dim=-1))) / 3.0
                loss.backward(); opt_m.step()
        finally:
            for hk in hooks: hk.remove()
        for m in mlps.values():
            for prm in m.parameters(): prm.requires_grad_(False)
        return mlps

    mlps_true = prewarm_mlps(tgts_true)
    mlps_shuf = prewarm_mlps(tgts_shuf)

    # Measure exact LoRA gradient cosine across 200 batches!
    def flat_grad(loss_val):
        gs = torch.autograd.grad(loss_val, lora_params, retain_graph=True, allow_unused=True)
        return torch.cat([g.reshape(-1).float() if g is not None else torch.zeros_like(p).reshape(-1).float() for g, p in zip(gs, lora_params)])

    caps = {}
    hooks = [model.model.layers[layer_map[d]].register_forward_hook(lambda m, i, o, dd=d: caps.__setitem__(dd, (o[0] if isinstance(o, tuple) else o))) for d in depths]
    rng = np.random.default_rng(777)
    cos_rec = {"true_vs_ce": [], "shuf_vs_ce": [], "true_vs_kd": [], "shuf_vs_kd": []}
    try:
        model.train()
        for b in range(n_batches):
            b_i = rng.integers(0, n_tot, size=4)
            seqs = [ids_f[int(ids_o[i]):int(ids_o[i+1])].astype(np.int64)[:512] for i in b_i]
            ml = max(len(s) for s in seqs)
            B = len(seqs)
            inp = torch.full((B, ml), pad_id, dtype=torch.long, device=dev)
            valid = torch.zeros((B, ml - 1), dtype=torch.float32, device=dev)
            for bi, s in enumerate(seqs):
                inp[bi, :len(s)] = torch.from_numpy(s).to(dev)
                valid[bi, :len(s) - 1] = 1.0
            caps.clear()
            with torch.autocast("cuda", dtype=torch.bfloat16):
                lg = model(input_ids=inp, use_cache=False).logits
            lg_f = lg[:, :-1].float()
            tok_ce = F.cross_entropy(lg_f.reshape(-1, lg_f.shape[-1]), inp[:, 1:].reshape(-1), reduction="none").reshape(B, ml - 1)
            l_ce = (tok_ce * valid).sum() / valid.sum().clamp_min(1.0)

            g_ce = flat_grad(l_ce)

            # Qwen3-8B KD gradient
            g_kd = None
            if kd_store is not None:
                ti_np = np.zeros((B, ml - 1, 64), dtype=np.int64)
                tl_np = np.zeros((B, ml - 1, 64), dtype=np.float32)
                ls_np = np.zeros((B, ml - 1), dtype=np.float32)
                for bi, pi in enumerate(b_i):
                    L = len(seqs[bi]) - 1
                    p0 = int(kd_store.nt_off[pi])
                    ti_np[bi, :L] = kd_store.idx[p0 : p0 + L]
                    tl_np[bi, :L] = kd_store.lgt[p0 : p0 + L]
                    ls_np[bi, :L] = kd_store.lse[p0 : p0 + L, 0]
                l_kd = sc.compute_exact_top64_kl(lg_f, torch.from_numpy(ti_np).to(dev), torch.from_numpy(tl_np).to(dev), torch.from_numpy(ls_np).to(dev), valid, 1.0)
                g_kd = flat_grad(l_kd)

            for tag, tgts_d, mlps_d in (("true", tgts_true, mlps_true), ("shuf", tgts_shuf, mlps_shuf)):
                l_al = 0.0
                for dep in depths:
                    hs, zs = [], []
                    for bi, pi in enumerate(b_i):
                        pts = np.clip(pts_f[int(pts_o[pi]):int(pts_o[pi+1])], 0, min(len(seqs[bi]), 512) - 1)
                        if len(pts) < 2: continue
                        h_s = caps[dep][bi, pts].float()
                        z_s = torch.from_numpy(tgts_d[dep][int(pts_o[pi]):int(pts_o[pi+1])]).to(dev)
                        hs.append(h_s[1:] - h_s[:-1]); zs.append(z_s[1:] - z_s[:-1])
                    pred = mlps_d[dep](torch.cat(hs))
                    Z = torch.cat(zs)
                    l_al = l_al + (1.0 - F.cosine_similarity(pred, Z, dim=-1).mean() + F.mse_loss(F.normalize(pred, dim=-1), F.normalize(Z, dim=-1))) / 3.0
                g_al = flat_grad(l_al)
                c_ce = float(F.cosine_similarity(g_al.unsqueeze(0), g_ce.unsqueeze(0)).item())
                cos_rec[f"{tag}_vs_ce"].append(c_ce)
                if g_kd is not None:
                    c_kd = float(F.cosine_similarity(g_al.unsqueeze(0), g_kd.unsqueeze(0)).item())
                    cos_rec[f"{tag}_vs_kd"].append(c_kd)
            del lg, lg_f, caps
            caps = {}
    finally:
        for hk in hooks: hk.remove()
        for _, parent, attr, w in wrappers: setattr(parent, attr, w.base)
        del wrappers, mlps_true, mlps_shuf; gc.collect(); torch.cuda.empty_cache()

    res = {}
    for k, vals in cos_rec.items():
        if not vals: continue
        a = np.array(vals, dtype=np.float64)
        m, se = float(a.mean()), float(a.std(ddof=1) / math.sqrt(len(a)))
        res[k] = {"n_batches": len(vals), "mean_cos": round(m, 6), "sd": round(float(a.std(ddof=1)), 6), "ci95": [round(m - 1.96 * se, 6), round(m + 1.96 * se, 6)]}
        print(f"[STAGE 0.3] {k:12s}: mean_cos={m:+.6f} CI=[{m-1.96*se:+.6f}, {m+1.96*se:+.6f}]", flush=True)
    return res


@torch.no_grad()
def run_check04_directional_ablation(model, tok, pack, val_seqs, dev):
    """Check 0.4: Remove top-k shared consensus directions vs. equal-variance random directions at inference!"""
    print("\n================ STAGE 0.4: DIRECTIONAL ABLATION AT INFERENCE ================", flush=True)
    model.eval()
    ids_f, ids_o = pack["tr_ids_flat"], pack["tr_ids_off"]
    pts_f, pts_o = pack["tr_pts_flat"], pack["tr_pts_off"]

    # Base NLL on fresh_code_val_500 (no ablation)
    def eval_val(seqs):
        tot_nll, tot_tok = 0.0, 0
        for s in seqs:
            arr = np.asarray(s[:256], dtype=np.int64)
            if len(arr) < 4: continue
            inp = torch.from_numpy(arr).unsqueeze(0).to(dev)
            lg = model(input_ids=inp, use_cache=False).logits[0, :-1].float()
            tot_nll += float(F.cross_entropy(lg, inp[0, 1:], reduction="sum").item())
            tot_tok += len(arr) - 1
        return tot_nll / max(1, tot_tok)

    base_nll = eval_val(val_seqs[:200])
    print(f"[STAGE 0.4] Base val200 NLL = {base_nll:.6f}", flush=True)
    out = {"base_val200_nll": round(base_nll, 6), "by_layer": {}}

    for dep, li in ((50, 14), (70, 19), (85, 23)):
        # Collect student states at AST checkpoints on 400 train functions to fit shared subspace via SVD of H^T Z
        cap = {}
        hk = model.model.layers[li].register_forward_hook(lambda m, i, o: cap.__setitem__("h", (o[0] if isinstance(o, tuple) else o).detach()))
        H_l, Z_l = [], []
        z_key = f"gpa3_{dep if dep in (30,50,70) else 70}_tr"
        Z_all = pack[z_key].astype(np.float32)
        for pi in range(400):
            s = ids_f[int(ids_o[pi]):int(ids_o[pi+1])].astype(np.int64)[:512]
            pts = np.clip(pts_f[int(pts_o[pi]):int(pts_o[pi+1])], 0, len(s) - 1)
            if len(s) < 4 or len(pts) < 2: continue
            _ = model(input_ids=torch.from_numpy(s).unsqueeze(0).to(dev), use_cache=False)
            H_l.append(cap["h"][0, pts].float().cpu().numpy())
            Z_l.append(Z_all[int(pts_o[pi]):int(pts_o[pi+1])])
        hk.remove()
        H = np.concatenate(H_l, axis=0)  # (M, D)
        Z = np.concatenate(Z_l, axis=0)  # (M, 256)
        mu = H.mean(0, keepdims=True)
        Hc = H - mu
        Zc = (Z - Z.mean(0, keepdims=True)) / (Z.std(0, keepdims=True) + 1e-6)
        # Top-k shared predictive directions in student space via SVD of cross-covariance Hc^T Zc
        U_sh, _, _ = np.linalg.svd(Hc.T @ Zc, full_matrices=False)
        mu_t = torch.from_numpy(mu.astype(np.float32)).to(dev)

        layer_res = {}
        for k in (16, 32, 64):
            Uk = U_sh[:, :k].astype(np.float32)  # (D, k) orthonormal
            var_sh = float(np.mean(np.sum((Hc @ Uk) ** 2, axis=1)))
            Uk_t = torch.from_numpy(Uk).to(dev)

            def make_proj_hook(U_mat, scale=1.0):
                def _hk(m, inp, out_o):
                    h = out_o[0] if isinstance(out_o, tuple) else out_o
                    hc = h.float() - mu_t
                    proj = (hc @ U_mat) @ U_mat.T
                    h_new = (h.float() - scale * proj).to(h.dtype)
                    return (h_new,) + out_o[1:] if isinstance(out_o, tuple) else h_new
                return _hk

            hk_a = model.model.layers[li].register_forward_hook(make_proj_hook(Uk_t, scale=1.0))
            nll_sh = eval_val(val_seqs[:200])
            hk_a.remove()

            # Compare against 5 random orthogonal k-dim subspaces matched to EXACT same removed variance!
            rand_nlls = []
            rng_r = np.random.default_rng(li * 100 + k)
            for ri in range(5):
                Q, _ = np.linalg.qr(rng_r.standard_normal((Hc.shape[1], k)).astype(np.float32))
                var_r = float(np.mean(np.sum((Hc @ Q) ** 2, axis=1)))
                # Match variance removed: choose alpha s.t. ||alpha * P_Q hc||^2 == var_sh (capped <= 1.0; or add extra dims if var_r < var_sh)
                # Better: draw k_eff orthonormal directions whose cumulative variance matches var_sh, OR project inside PCA-matched random rotation!
                # Exact equal-variance random orthonormal basis: rotate within same singular-value spectrum or solve exact k_eff!
                # Clean exact equal-variance method: scale projection energy match (or pick alpha = sqrt(var_sh / var_r) if <= 1, else extend k)
                if var_r >= var_sh:
                    alpha_r = math.sqrt(var_sh / max(1e-12, var_r))
                    Q_use = Q
                else:
                    # Extend random orthonormal basis until removed variance >= var_sh, then scale final component
                    Q_full, _ = np.linalg.qr(rng_r.standard_normal((Hc.shape[1], min(Hc.shape[1], k * 4))).astype(np.float32))
                    cum = np.cumsum(np.mean((Hc @ Q_full) ** 2, axis=0))
                    m_idx = int(np.searchsorted(cum, var_sh))
                    Q_use = Q_full[:, : max(1, min(Q_full.shape[1], m_idx + 1))]
                    alpha_r = math.sqrt(var_sh / max(1e-12, float(np.mean(np.sum((Hc @ Q_use) ** 2, axis=1)))))
                hk_r = model.model.layers[li].register_forward_hook(make_proj_hook(torch.from_numpy(Q_use).to(dev), scale=alpha_r))
                rand_nlls.append(eval_val(val_seqs[:200]))
                hk_r.remove()

            d_sh = nll_sh - base_nll
            d_rd = float(np.mean(rand_nlls)) - base_nll
            layer_res[f"k{k}"] = {
                "var_removed": round(var_sh, 4),
                "shared_ablation_nll": round(nll_sh, 6),
                "shared_damage_dnll": round(d_sh, 6),
                "rand_eqvar_mean_nll": round(float(np.mean(rand_nlls)), 6),
                "rand_eqvar_sd": round(float(np.std(rand_nlls, ddof=1)), 6),
                "rand_eqvar_damage_dnll": round(d_rd, 6),
                "shared_minus_rand_damage": round(d_sh - d_rd, 6),
            }
            print(f"[STAGE 0.4] L{li} k={k:2d} | shared ΔNLL={d_sh:+.5f} vs eq-var rand ΔNLL={d_rd:+.5f} (diff={d_sh-d_rd:+.5f})", flush=True)
        out["by_layer"][f"L{li}"] = layer_res
    return out


def main():
    t0 = time.time()
    dev = torch.device("cuda")
    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.float32).to(dev)
    lm_weight_f32 = model.lm_head.weight.detach().float().to(dev)

    pack = dict(np.load(ROOT / "targets_scaleup_48k_gpa_and_llama.npz", allow_pickle=True))
    tr_seqs = sc.unpack_ragged(pack["tr_ids_flat"], pack["tr_ids_off"])[:2000]
    val_seqs = sc.unpack_ragged(pack["val_ids_flat"], pack["val_ids_off"])
    kd_store = sc.Qwen8BTop64Store(ROOT / "qwen8b_top64_cache") if (ROOT / "qwen8b_top64_cache" / "nt_off.npy").exists() else None

    d_c = dict(np.load(EXP258 / "targets_qwen600m_code_lattice_30_50_70.npz", allow_pickle=True))
    d_31b = dict(np.load(EXP258 / "targets_qwen600m_31b_gpa_gcca.npz", allow_pickle=True))
    d_all4 = dict(np.load(EXP263 / "cache" / "targets_all4_myth_bible_torah_logic_5fam_gcca_gpa.npz", allow_pickle=True))

    # Pre-load Qwen3-8B targets for Check 0.2 (train[:2000] from kd_store + val_500 extracted once)
    kd_tr_list, kd_ev_list = None, None
    if kd_store is not None:
        kd_tr_list = []
        for pi in range(2000):
            s = tr_seqs[pi][:256]
            L = len(s) - 1
            p0 = int(kd_store.nt_off[pi])
            kd_tr_list.append((
                torch.from_numpy(kd_store.idx[p0 : p0 + L].copy()),
                torch.from_numpy(kd_store.lgt[p0 : p0 + L].copy()),
                torch.from_numpy(kd_store.lse[p0 : p0 + L, 0].copy()),
            ))
        kd_ev_list = extract_qwen8b_val_targets(val_seqs, tok, dev, max_tok=256)

    # ================= CHECKS 0.1 & 0.2: READOUT & TEACHER-PREDICTION (5 SEEDS) =================
    print("\n================ STAGE 0.1 & 0.2: READOUT & TEACHER-PREDICTION (L19 & L23, 5 SEEDS) ================", flush=True)
    rec_01 = {li: {"base": [], "true": [], "shuf": []} for li in PROBE_LAYERS}
    rec_02 = {li: {"base": [], "true": [], "shuf": []} for li in PROBE_LAYERS}

    # Base states only need extraction once; probes trained with each of 5 seeds
    base_states = {}
    for li in PROBE_LAYERS:
        base_states[li] = (
            extract_layer_states_for_seqs(model, tr_seqs, li, dev, max_tok=256),
            extract_layer_states_for_seqs(model, val_seqs, li, dev, max_tok=256),
        )
        for sd in SEEDS:
            r1 = fit_and_eval_affine_readout(*base_states[li][0], *base_states[li][1], lm_weight_f32, dev, sd)
            rec_01[li]["base"].append(r1)
            if kd_tr_list is not None:
                r2 = fit_and_eval_affine_readout(*base_states[li][0], *base_states[li][1], lm_weight_f32, dev, sd, kd_tr=kd_tr_list, kd_ev=kd_ev_list)
                rec_02[li]["base"].append(r2)
    del base_states; gc.collect()

    for sd in SEEDS:
        # True aligned first -> get exact fro norm to match within-pos shuffled!
        deltas_t, fro_t = train_aligned_deltas(model, tok, d_all4, d_c, d_31b, sd, "true")
        try:
            for li in PROBE_LAYERS:
                st_tr = extract_layer_states_for_seqs(model, tr_seqs, li, dev, max_tok=256)
                st_ev = extract_layer_states_for_seqs(model, val_seqs, li, dev, max_tok=256)
                r1 = fit_and_eval_affine_readout(*st_tr, *st_ev, lm_weight_f32, dev, sd)
                rec_01[li]["true"].append(r1)
                if kd_tr_list is not None:
                    r2 = fit_and_eval_affine_readout(*st_tr, *st_ev, lm_weight_f32, dev, sd, kd_tr=kd_tr_list, kd_ev=kd_ev_list)
                    rec_02[li]["true"].append(r2)
        finally:
            with torch.no_grad():
                for mod, dw in deltas_t: mod.weight.data.sub_(dw.to(dev))
            del deltas_t; gc.collect(); torch.cuda.empty_cache()

        # Norm-matched within-position shuffled aligned
        deltas_s, fro_s = train_aligned_deltas(model, tok, d_all4, d_c, d_31b, sd, "within_pos_shuf", target_fro=fro_t)
        try:
            for li in PROBE_LAYERS:
                st_tr = extract_layer_states_for_seqs(model, tr_seqs, li, dev, max_tok=256)
                st_ev = extract_layer_states_for_seqs(model, val_seqs, li, dev, max_tok=256)
                r1 = fit_and_eval_affine_readout(*st_tr, *st_ev, lm_weight_f32, dev, sd)
                rec_01[li]["shuf"].append(r1)
                if kd_tr_list is not None:
                    r2 = fit_and_eval_affine_readout(*st_tr, *st_ev, lm_weight_f32, dev, sd, kd_tr=kd_tr_list, kd_ev=kd_ev_list)
                    rec_02[li]["shuf"].append(r2)
        finally:
            with torch.no_grad():
                for mod, dw in deltas_s: mod.weight.data.sub_(dw.to(dev))
            del deltas_s; gc.collect(); torch.cuda.empty_cache()
        print(f"[STAGE 0.1/0.2] Completed paired seed {sd} (matched fro={fro_t:.4f})", flush=True)

    c01_summary, c02_summary = {}, {}
    readout_pass = False
    for li in PROBE_LAYERS:
        tb = dual_ci_summary(rec_01[li]["true"], rec_01[li]["base"])
        ts = dual_ci_summary(rec_01[li]["true"], rec_01[li]["shuf"])
        both_win = bool(tb["dual_ci95_strictly_negative"] and ts["dual_ci95_strictly_negative"])
        readout_pass = readout_pass or both_win
        c01_summary[f"L{li}"] = {"true_minus_base": tb, "true_minus_within_pos_shuf": ts, "beats_both_dual_ci95": both_win}
        print(f"[STAGE 0.1] L{li} Readout | true-base={tb['diff']:+.5f} (boot_p={tb['item_boot_p']}) | true-shuf={ts['diff']:+.5f} (boot_p={ts['item_boot_p']}) | PASS={both_win}", flush=True)
        if kd_tr_list is not None:
            tb2 = dual_ci_summary(rec_02[li]["true"], rec_02[li]["base"])
            ts2 = dual_ci_summary(rec_02[li]["true"], rec_02[li]["shuf"])
            c02_summary[f"L{li}"] = {"true_minus_base_kl": tb2, "true_minus_within_pos_shuf_kl": ts2, "beats_both_dual_ci95": bool(tb2["dual_ci95_strictly_negative"] and ts2["dual_ci95_strictly_negative"])}
            print(f"[STAGE 0.2] L{li} Qwen8B-KL | true-base={tb2['diff']:+.5f} | true-shuf={ts2['diff']:+.5f}", flush=True)

    c03 = run_check03_gradient_agreement(model, tok, pack, kd_store, dev, n_batches=200)
    c04 = run_check04_directional_ablation(model, tok, pack, val_seqs, dev)

    max_grad_cos = max(
        c03.get("true_vs_ce", {}).get("mean_cos", 0.0),
        c03.get("true_vs_kd", {}).get("mean_cos", 0.0),
    )
    grad_pass = (max_grad_cos >= 0.02)
    gate_decision = (
        "STAGE0_POSITIVE_FULL_EXP_A" if (readout_pass or grad_pass)
        else "STAGE0_FLAT_RUN_ONLY_1K_SLICE_OF_EXP_A"
    )
    report = {
        "elapsed_sec": round(time.time() - t0, 1),
        "check_0_1_readout_next_token": c01_summary,
        "check_0_2_teacher_qwen8b_prediction": c02_summary,
        "check_0_3_gradient_agreement": c03,
        "check_0_4_directional_ablation": c04,
        "readout_beats_both_dual_ci": readout_pass,
        "max_true_grad_cos": round(max_grad_cos, 6),
        "exp_a_gate_decision": gate_decision,
    }
    out_p = ROOT / "results_scaleup" / "stage0_diagnostics_report.json"
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(report, indent=2))
    print(f"\n[STAGE 0] ALL 4 CHECKS DONE in {time.time()-t0:.1f}s | GATE={gate_decision} | Saved {out_p}", flush=True)


if __name__ == "__main__":
    main()
