"""Post-Hoc Diagnostic: Is Exp 257 Alignment Cancelled Downstream by Blocks 15-20?

Context:
  In `recipe_rigorous.py` (Exp 257), the geometry loss reads blocks 8 (30%) and 14 (50%),
  while LoRA adapters span blocks 2-20 (`ACTIVE_LAYERS = range(2, 21)`). Consequently,
  LoRA tensors in blocks 15-20 receive zero geometry gradient (`g_pl is None`) and are
  trained SOLELY by the KL anchor (`kl_w = 3.20`). They may cancel upstream changes or
  repair damage from aligned states.

Protocol (eval/diagnostic only; no new arms; logged under Deviations):
  1. Retrain `true_stratified_r3` and `shuffle_within_domain` (seeds 101-105, unchanged
     `recipe_rigorous.py` math/RNG) and SAVE the unmerged adapters to disk.
  2. Evaluate each checkpoint three ways using the exact canonical FP32 evaluator:
       (a) `all_on`:        all LoRA adapters L2-20 active (reproduces Exp 257)
       (b) `zero_L15_20`:   adapters in blocks 15-20 zeroed (L2-14 active only)
       (c) `zero_L2_14`:    adapters in blocks 2-14 zeroed  (L15-20 active only)
  3. Report per arm x condition (paired by seed with df=4 95% t-CI + 10k item bootstrap):
       - `held_gut_nll` (canonical FP32, 100 passages)
       - `wikitext2_nll` (canonical FP32, 62 articles, 512-tok chunks)
       - `dev_code_nll` (canonical FP32, 399 Exp 258 held-out Python functions)
       - `kl_from_base_heldout` (exact FP32 mean token KL(base || cond) on a fixed
         64-passage domain-stratified held-out batch from `d_t` eval)
  4. Log during training, per block (`L2..L20`):
       - L2 norm of geometry gradient `||g_pl||` BEFORE and AFTER PCGrad projection,
         exact norm share removed (`1 - ||after||/||before||`) and energy share removed
         (`1 - ||after||^2/||before||^2`), KL gradient norm `||g_kl||`, projection count,
         and final per-block adapter Frobenius norm `||ΔW_l||_F`.

Stage 0 Non-Overlap Note:
  Stage 0 (`run_stage0_diagnostics_cuda.py`) tests frozen-state readout, teacher-KL
  prediction, code-distillation gradient cosine, and inference subspace ablation on the
  new KodCode corpus (`L14/L19/L23`). Stage 0 does NOT cover any of items 1-4 above
  (Exp 257 adapter-block ablation or per-block PCGrad norm removal on `recipe_rigorous.py`),
  so all 4 items are executed here.
"""
import gc
import json
import math
from pathlib import Path
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parent
EXP258_DIR = ROOT.parent / "exp258_code_lattice"
for p in (str(ROOT), str(EXP258_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

import eval_rigorous as ev  # noqa: E402
import recipe_rigorous as rec  # noqa: E402

SEEDS = [101, 102, 103, 104, 105]
ARMS = ("true_stratified_r3", "shuffle_within_domain")
T_CRIT_DF4 = 2.7764451051977987
OUT_DIR = ROOT / "results_cancellation_diag"
ADAPTER_DIR = OUT_DIR / "adapters"


def sample_stats(vals):
    arr = np.asarray(vals, dtype=np.float64)
    n = len(arr)
    m = float(arr.mean())
    sd = float(arr.std(ddof=1)) if n > 1 else 0.0
    se = sd / math.sqrt(n) if n > 1 else 0.0
    tc = T_CRIT_DF4 if n == 5 else 1.96
    return {
        "n": n,
        "mean": round(m, 6),
        "sd": round(sd, 6),
        "ci95_lo": round(m - tc * se, 6),
        "ci95_hi": round(m + tc * se, 6),
        "t_stat": round(m / max(1e-12, se), 3) if sd > 0 else 0.0,
        "excludes_zero": bool((m - tc * se) > 0.0 or (m + tc * se) < 0.0),
        "values": [round(float(x), 6) for x in arr],
    }


def item_bootstrap_nll(a_sums, b_sums, tok_counts, n_boot=10000, seed=257):
    """Token-weighted 10k item-level paired bootstrap for (A - B)."""
    A = np.asarray(a_sums, dtype=np.float64)
    B = np.asarray(b_sums, dtype=np.float64)
    T = np.asarray(tok_counts, dtype=np.float64)
    d_item = (A - B).mean(axis=0) if A.ndim == 2 else (A - B)
    N = len(T)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, N, size=(n_boot, N))
    boots = d_item[idx].sum(axis=1) / np.maximum(1.0, T[idx].sum(axis=1))
    lo, hi = np.percentile(boots, [2.5, 97.5])
    p = min(1.0, 2.0 * min(float(np.mean(boots <= 0.0)), float(np.mean(boots >= 0.0))))
    return {
        "n_items": int(N),
        "obs_diff": round(float(d_item.sum() / max(1.0, T.sum())), 6),
        "boot_ci95_lo": round(float(lo), 6),
        "boot_ci95_hi": round(float(hi), 6),
        "boot_p": round(max(p, 1.0 / n_boot), 5),
        "excludes_zero": bool(lo > 0.0 or hi < 0.0),
    }


def build_fixed_kl_batch(d_t, max_per_dom: int = 24):
    """Fixed deterministic held-out passages stratified across all Exp 257 eval domains."""
    ev_f, ev_o = d_t["ev_ids_flat"], d_t["ev_ids_off"]
    n_ev = len(ev_o) - 1
    if "ev_domains" in d_t:
        ev_doms = [str(x) for x in d_t["ev_domains"]]
    else:
        ev_doms = ["eval"] * n_ev
    by_dom = {}
    for i, dm in enumerate(ev_doms):
        by_dom.setdefault(dm, []).append(i)
    picked = []
    for dm in sorted(by_dom.keys()):
        picked.extend(by_dom[dm][:max_per_dom])
    seqs = [ev_f[int(ev_o[i]):int(ev_o[i + 1])].astype(np.int64).tolist() for i in picked if int(ev_o[i + 1]) - int(ev_o[i]) >= 2]
    return picked, seqs


@torch.no_grad()
def eval_dev_code_nll_fp32(model, tok, d_c):
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    ev_f, ev_o = d_c["ev_ids_flat"], d_c["ev_ids_off"]
    chunks = [ev_f[int(ev_o[i]):int(ev_o[i + 1])].astype(np.int64).tolist()
              for i in range(len(ev_o) - 1) if int(ev_o[i + 1]) - int(ev_o[i]) >= 2]
    ch_nll, ch_tok = ev._score_token_chunks_fp32(model, pad_id, chunks, batch_size=8)
    tot_nll, tot_tok = float(sum(ch_nll)), int(sum(ch_tok))
    return {
        "nll": round(tot_nll / max(1, tot_tok), 6),
        "n_fns": len(chunks),
        "n_tokens": tot_tok,
        "per_fn_nll_sum": [round(float(x), 6) for x in ch_nll],
        "per_fn_tokens": [int(x) for x in ch_tok],
    }


@torch.no_grad()
def eval_kl_from_base_fp32(model, wrappers, seqs, pad_id, dev, batch_size=4):
    """Exact FP32 mean token KL(p_base || p_cond) by toggling wrappers on the exact same batch."""
    saved_active = [w.active for _, _, _, w in wrappers]
    per_item_kl_sum, per_item_tok = [], []
    try:
        for s in range(0, len(seqs), batch_size):
            batch = seqs[s : s + batch_size]
            ml = max(len(x) for x in batch)
            inp = torch.full((len(batch), ml), pad_id, dtype=torch.long, device=dev)
            attn = torch.zeros((len(batch), ml), dtype=torch.long, device=dev)
            for bi, ids in enumerate(batch):
                inp[bi, : len(ids)] = torch.tensor(ids, dtype=torch.long, device=dev)
                attn[bi, : len(ids)] = 1

            # Base logits (all adapters off)
            for _, _, _, w in wrappers:
                w.active = False
            lg_b = model(input_ids=inp, attention_mask=attn, use_cache=False).logits.float()

            # Condition logits (requested subset active)
            for (_, _, _, w), act in zip(wrappers, saved_active):
                w.active = act
            lg_c = model(input_ids=inp, attention_mask=attn, use_cache=False).logits.float()

            for bi, ids in enumerate(batch):
                L = len(ids) - 1
                lp_b = F.log_softmax(lg_b[bi, :L], dim=-1)
                lp_c = F.log_softmax(lg_c[bi, :L], dim=-1)
                tok_kl = (lp_b.exp() * (lp_b - lp_c)).sum(dim=-1)
                per_item_kl_sum.append(float(tok_kl.sum().item()))
                per_item_tok.append(int(L))
            del lg_b, lg_c, inp, attn
        torch.cuda.empty_cache()
    finally:
        for (_, _, _, w), act in zip(wrappers, saved_active):
            w.active = act

    tot_kl = float(sum(per_item_kl_sum))
    tot_tok = int(sum(per_item_tok))
    return {
        "mean_tok_kl": round(tot_kl / max(1, tot_tok), 8),
        "n_passages": len(seqs),
        "n_tokens": tot_tok,
        "per_item_kl_sum": [round(float(x), 8) for x in per_item_kl_sum],
        "per_item_tokens": [int(x) for x in per_item_tok],
    }


def train_and_eval_one(model, tok, d_t, d_c, paths, kl_seqs, arm: str, seed: int):
    """Exact Exp 257 `recipe_rigorous.py` training + per-block PCGrad logging + 3-condition FP32 eval."""
    t0 = time.time()
    torch.manual_seed(seed)
    np.random.seed(seed)
    dev = next(model.parameters()).device
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id

    # Exact Exp 257 hyperparameters (unchanged!)
    rank = 24
    steps = 360
    batch_size = 8
    lr = 2.4e-4
    kl_w = 3.20
    w30 = 1.65
    w50 = 2.75
    perp_w = 0.85

    tr_domains = d_t["tr_domains"]
    r30_tr = d_t["r30_tr"] if "r30_tr" in d_t else d_t["r3_30_tr"]
    r50_tr = d_t["r50_tr"] if "r50_tr" in d_t else d_t["r3_50_tr"]
    if arm == "shuffle_within_domain":
        r30_tr, r50_tr, _ = rec.within_domain_segment_shuffle(r30_tr, r50_tr, d_t["tr_pts_off"], tr_domains, seed=seed)

    train_pool = list(range(len(tr_domains)))
    fit_idx, _ = rec.select_stratified_indices(tr_domains, n_fit=1200, seed=2026)
    prose_frames = rec.fit_native_frames_indexed(
        model, d_t["tr_ids_flat"], d_t["tr_ids_off"], d_t["tr_pts_flat"], d_t["tr_pts_off"],
        {rec.LAYER_30: r30_tr, rec.LAYER_50: r50_tr}, fit_idx, pad_id, dev,
    )

    for p in model.parameters():
        p.requires_grad_(False)

    wrappers = []
    all_lora = []
    param_block = []  # maps each index in `all_lora` -> block index `li`
    for li in rec.ACTIVE_LAYERS:
        layer = model.model.layers[li]
        for mod_name, parent, attr in (("o_proj", layer.self_attn, "o_proj"), ("down_proj", layer.mlp, "down_proj")):
            w = rec.LoRALinearWrap(getattr(parent, attr), r=rank, alpha=float(rank))
            setattr(parent, attr, w)
            wrappers.append((f"L{li}.{mod_name}", parent, attr, w))
            all_lora.extend([w.lora_A, w.lora_B])
            param_block.extend([li, li])

    cap = {}
    def _make_hk(idx):
        def _hk(_m, _i, out):
            cap[idx] = out[0] if isinstance(out, tuple) else out
        return _hk
    hooks = [
        model.model.layers[rec.LAYER_30].register_forward_hook(_make_hk(rec.LAYER_30)),
        model.model.layers[rec.LAYER_50].register_forward_hook(_make_hk(rec.LAYER_50)),
    ]

    opt = torch.optim.AdamW(all_lora, lr=lr, weight_decay=0.012, betas=(0.9, 0.95))
    rng = np.random.default_rng(seed)
    pool_arr = np.array(train_pool, dtype=np.int64)
    perm_p, cur_p = rng.permutation(pool_arr), 0

    # Per-block gradient & PCGrad accumulators
    blk_stats = {
        li: {
            "geo_steps": 0,
            "all_steps": 0,
            "gp_before_norm_sum": 0.0,
            "gp_after_norm_sum": 0.0,
            "gp_before_sq_sum": 0.0,
            "gp_after_sq_sum": 0.0,
            "gk_norm_sum": 0.0,
            "gk_norm_all_sum": 0.0,
            "proj_tensor_count": 0,
            "proj_tensor_total": 0,
        }
        for li in rec.ACTIVE_LAYERS
    }
    n_proj_total = 0

    try:
        for s in range(steps):
            frac = s / max(1, steps - 1)
            lr_mul = min(1.0, (s + 1) / 20.0) * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * frac)))
            opt.param_groups[0]["lr"] = lr * lr_mul

            if frac < 0.72:
                pw_scale = 1.0
            elif frac < 0.90:
                pw_scale = 1.0 - (frac - 0.72) / 0.18
            else:
                pw_scale = 0.0

            ids_f, ids_o = d_t["tr_ids_flat"], d_t["tr_ids_off"]
            pts_f, pts_o = d_t["tr_pts_flat"], d_t["tr_pts_off"]
            batch = []
            while len(batch) < batch_size:
                if cur_p >= len(perm_p):
                    perm_p, cur_p = rng.permutation(pool_arr), 0
                pi = int(perm_p[cur_p]); cur_p += 1
                ids = ids_f[int(ids_o[pi]):int(ids_o[pi + 1])].astype(np.int64)
                pts = pts_f[int(pts_o[pi]):int(pts_o[pi + 1])].astype(np.int64)
                t30 = r30_tr[int(pts_o[pi]):int(pts_o[pi + 1])]
                t50 = r50_tr[int(pts_o[pi]):int(pts_o[pi + 1])]
                if len(ids) >= 4 and len(pts) >= 1:
                    batch.append((ids, pts, t30, t50))

            ml = max(len(b[0]) for b in batch)
            B = len(batch)
            inp = torch.full((B, ml), pad_id, dtype=torch.long, device=dev)
            attn = torch.zeros((B, ml), dtype=torch.long, device=dev)
            valid_tok = torch.zeros((B, ml - 1), dtype=torch.float32, device=dev)
            b_idx_list, t_idx_list, t30_list, t50_list = [], [], [], []
            for bi, (ids, pts, t30, t50) in enumerate(batch):
                L = len(ids)
                inp[bi, :L] = torch.from_numpy(ids).to(dev)
                attn[bi, :L] = 1
                valid_tok[bi, : L - 1] = 1.0
                b_idx_list.append(torch.full((len(pts),), bi, dtype=torch.long, device=dev))
                t_idx_list.append(torch.from_numpy(pts).to(dev))
                t30_list.append(t30)
                t50_list.append(t50)

            b_idx = torch.cat(b_idx_list, dim=0)
            t_idx = torch.cat(t_idx_list, dim=0)
            y30_t = torch.from_numpy(np.concatenate(t30_list, axis=0)).to(dev, dtype=torch.float32)
            y50_t = torch.from_numpy(np.concatenate(t50_list, axis=0)).to(dev, dtype=torch.float32)
            v_sum = valid_tok.sum().clamp_min(1.0)

            for _, _, _, w in wrappers:
                w.active = False
            with torch.no_grad():
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    lg_r = model(input_ids=inp, attention_mask=attn, use_cache=False).logits[:, :-1, :]
                lp_ref = F.log_softmax(lg_r.float(), dim=-1)
                p_ref = lp_ref.exp()
                perp_b = {}
                for li in (rec.LAYER_30, rec.LAYER_50):
                    fr = prose_frames[li]
                    hc = cap[li][b_idx, t_idx, :].float() - fr["mu_x"]
                    z = hc @ fr["V_q"]
                    perp_b[li] = (hc - z @ fr["V_q"].T).detach()
            for _, _, _, w in wrappers:
                w.active = True

            with torch.autocast("cuda", dtype=torch.bfloat16):
                lg = model(input_ids=inp, attention_mask=attn, use_cache=False).logits[:, :-1, :]
            lp_cur = F.log_softmax(lg.float(), dim=-1)
            tok_kl = (p_ref * (lp_ref - lp_cur)).sum(dim=-1)
            kl = (tok_kl * valid_tok).sum() / v_sum

            g_pl = None
            if pw_scale > 0.0:
                loss_geo = lg.new_tensor(0.0, dtype=torch.float32)
                for li, y_t, lw in ((rec.LAYER_30, y30_t, w30), (rec.LAYER_50, y50_t, w50)):
                    fr = prose_frames[li]
                    hc = cap[li][b_idx, t_idx, :].float() - fr["mu_x"]
                    z_cur = hc @ fr["V_q"]
                    h_perp = hc - z_cur @ fr["V_q"].T
                    z_star = (y_t - fr["mu_y"]) @ fr["R_star"]
                    l_sub = rec.global_frob_cos_gram_loss(z_cur, z_star)
                    l_perp = F.mse_loss(h_perp, perp_b[li]) / (fr["rms_x"] ** 2)
                    loss_geo = loss_geo + lw * l_sub + perp_w * l_perp
                g_pl = torch.autograd.grad(pw_scale * loss_geo, all_lora, retain_graph=True, allow_unused=True)

            g_kl = torch.autograd.grad(kl_w * kl, all_lora, retain_graph=False, allow_unused=True)

            # Per-step per-block squared norm accumulation (exact same PCGrad math as recipe_rigorous.py!)
            step_before_sq = {li: 0.0 for li in rec.ACTIVE_LAYERS}
            step_after_sq = {li: 0.0 for li in rec.ACTIVE_LAYERS}
            step_gk_sq = {li: 0.0 for li in rec.ACTIVE_LAYERS}

            opt.zero_grad(set_to_none=True)
            for i, p in enumerate(all_lora):
                li = param_block[i]
                gk = g_kl[i] if g_kl[i] is not None else torch.zeros_like(p)
                gp_raw = (g_pl[i] if (g_pl is not None and g_pl[i] is not None) else None)
                gk_sq = float(torch.sum(gk * gk).item())
                step_gk_sq[li] += gk_sq

                if gp_raw is not None:
                    gp = gp_raw
                    b_sq = float(torch.sum(gp * gp).item())
                    step_before_sq[li] += b_sq
                    blk_stats[li]["proj_tensor_total"] += 1
                    dot = torch.sum(gp * gk)
                    if dot < 0.0:
                        denom = torch.sum(gk * gk).clamp_min(1e-12)
                        gp = gp - (dot / denom) * gk
                        n_proj_total += 1
                        blk_stats[li]["proj_tensor_count"] += 1
                    a_sq = float(torch.sum(gp * gp).item())
                    step_after_sq[li] += a_sq
                    p.grad = gk + gp
                else:
                    p.grad = gk

            for li in rec.ACTIVE_LAYERS:
                bs = blk_stats[li]
                bs["all_steps"] += 1
                gk_n = math.sqrt(step_gk_sq[li])
                bs["gk_norm_all_sum"] += gk_n
                if pw_scale > 0.0:
                    bs["geo_steps"] += 1
                    bs["gp_before_norm_sum"] += math.sqrt(step_before_sq[li])
                    bs["gp_after_norm_sum"] += math.sqrt(step_after_sq[li])
                    bs["gp_before_sq_sum"] += step_before_sq[li]
                    bs["gp_after_sq_sum"] += step_after_sq[li]
                    bs["gk_norm_sum"] += gk_n

            torch.nn.utils.clip_grad_norm_(all_lora, 1.0)
            opt.step()

        # Training done: remove training hooks, keep unmerged wrappers active!
        for hk in hooks:
            hk.remove()
        hooks = []
        cap.clear()
        opt.zero_grad(set_to_none=True)
        del opt
        gc.collect()
        torch.cuda.empty_cache()
        model.eval()

        # 1. Save unmerged adapters + record per-block Frobenius norms
        ADAPTER_DIR.mkdir(parents=True, exist_ok=True)
        adapter_state = {}
        block_fro_sq = {li: 0.0 for li in rec.ACTIVE_LAYERS}
        for tag, _, _, w in wrappers:
            li = int(tag.split(".")[0][1:])
            dw = w.delta_weight_fp32()
            block_fro_sq[li] += float(torch.sum(dw * dw).item())
            adapter_state[tag] = {
                "layer": li,
                "lora_A": w.lora_A.detach().cpu(),
                "lora_B": w.lora_B.detach().cpu(),
                "scale": float(w.scale),
            }
        adapter_path = ADAPTER_DIR / f"{arm}_s{seed}.pt"
        torch.save(adapter_state, adapter_path)

        # Format per-block gradient statistics
        per_block = {}
        for li in rec.ACTIVE_LAYERS:
            bs = blk_stats[li]
            gs = max(1, bs["geo_steps"])
            b_mean = bs["gp_before_norm_sum"] / gs
            a_mean = bs["gp_after_norm_sum"] / gs
            b_rms = math.sqrt(bs["gp_before_sq_sum"] / gs)
            a_rms = math.sqrt(bs["gp_after_sq_sum"] / gs)
            norm_share_rem = (1.0 - a_mean / b_mean) if b_mean > 1e-12 else 0.0
            energy_share_rem = (1.0 - bs["gp_after_sq_sum"] / bs["gp_before_sq_sum"]) if bs["gp_before_sq_sum"] > 1e-12 else 0.0
            per_block[f"L{li}"] = {
                "block": li,
                "geo_steps": bs["geo_steps"],
                "gp_before_mean_norm": round(b_mean, 6),
                "gp_after_mean_norm": round(a_mean, 6),
                "gp_before_rms_norm": round(b_rms, 6),
                "gp_after_rms_norm": round(a_rms, 6),
                "norm_share_removed": round(norm_share_rem, 5),
                "energy_share_removed": round(energy_share_rem, 5),
                "gk_mean_norm_geo_steps": round(bs["gk_norm_sum"] / gs, 6),
                "gk_mean_norm_all_steps": round(bs["gk_norm_all_sum"] / max(1, bs["all_steps"]), 6),
                "proj_tensor_count": bs["proj_tensor_count"],
                "proj_tensor_total": bs["proj_tensor_total"],
                "proj_rate": round(bs["proj_tensor_count"] / max(1, bs["proj_tensor_total"]), 5) if bs["proj_tensor_total"] > 0 else 0.0,
                "final_block_fro": round(math.sqrt(block_fro_sq[li]), 6),
            }

        # 2. Evaluate all 3 conditions in exact canonical FP32
        conditions = {
            "a_all_on": lambda li: True,
            "b_zero_L15_20": lambda li: li <= 14,
            "c_zero_L2_14": lambda li: li >= 15,
        }
        cond_results = {}
        for cname, keep_fn in conditions.items():
            for tag, _, _, w in wrappers:
                li = int(tag.split(".")[0][1:])
                w.active = bool(keep_fn(li))
            hg = ev.eval_held_gut_nll(model, tok, paths["plato_dir"])
            wt = ev.eval_wikitext2_nll(model, tok, paths["data_dir"])
            dc = eval_dev_code_nll_fp32(model, tok, d_c)
            kl_b = eval_kl_from_base_fp32(model, wrappers, kl_seqs, pad_id, dev, batch_size=4)
            cond_results[cname] = {
                "held_gut_nll": hg["nll"],
                "held_gut_per_passage_sum": [round(p["nll"] * p["n_tok"], 6) for p in hg["per_passage"]],
                "held_gut_per_passage_tok": [int(p["n_tok"]) for p in hg["per_passage"]],
                "wikitext2_nll": wt["nll"],
                "wikitext2_per_art_sum": [round(a["nll"] * a["n_tok"], 6) for a in wt["per_article"]],
                "wikitext2_per_art_tok": [int(a["n_tok"]) for a in wt["per_article"]],
                "dev_code_nll": dc["nll"],
                "dev_code_per_fn_sum": dc["per_fn_nll_sum"],
                "dev_code_per_fn_tok": dc["per_fn_tokens"],
                "kl_from_base_heldout": kl_b["mean_tok_kl"],
                "kl_per_item_sum": kl_b["per_item_kl_sum"],
                "kl_per_item_tok": kl_b["per_item_tokens"],
            }
            print(
                f"[DIAG:{arm}] s={seed} {cname:14s} | "
                f"gut={hg['nll']:.5f} wt2={wt['nll']:.5f} code={dc['nll']:.5f} KL={kl_b['mean_tok_kl']:.6f}",
                flush=True,
            )

        out = {
            "arm": arm,
            "seed": seed,
            "adapter_file": adapter_path.name,
            "pcgrad_projections_total": n_proj_total,
            "total_fro_L2_20": round(math.sqrt(sum(block_fro_sq.values())), 6),
            "fro_L2_14": round(math.sqrt(sum(v for k, v in block_fro_sq.items() if k <= 14)), 6),
            "fro_L15_20": round(math.sqrt(sum(v for k, v in block_fro_sq.items() if k >= 15)), 6),
            "per_block_pcgrad": per_block,
            "conditions": cond_results,
            "elapsed_sec": round(time.time() - t0, 1),
        }
        return out
    finally:
        for hk in hooks:
            hk.remove()
        cap.clear()
        # Restore pristine unmodified FP32 base modules!
        for _, parent, attr, w in wrappers:
            setattr(parent, attr, w.base)
        for p in model.parameters():
            p.requires_grad_(False)
        model.eval()
        del prose_frames, wrappers
        gc.collect()
        torch.cuda.empty_cache()


def main():
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    paths = ev.default_paths()
    dev = torch.device("cuda")
    tok = AutoTokenizer.from_pretrained(ev.MODEL_ID)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    model = AutoModelForCausalLM.from_pretrained(ev.MODEL_ID, dtype=torch.float32).to(dev)
    model.eval()

    d_t = dict(np.load(paths["targets_npz"], allow_pickle=True))
    d_c = dict(np.load(EXP258_DIR / "targets_qwen600m_code_lattice_30_50_70.npz", allow_pickle=True))
    kl_picked, kl_seqs = build_fixed_kl_batch(d_t, max_per_dom=24)

    # Canonical FP32 Base evaluation + assertions against committed Exp 257/258 base!
    b_hg = ev.eval_held_gut_nll(model, tok, paths["plato_dir"])
    b_wt = ev.eval_wikitext2_nll(model, tok, paths["data_dir"])
    b_dc = eval_dev_code_nll_fp32(model, tok, d_c)
    print(f"[DIAG:BASE] gut={b_hg['nll']:.6f} wt2={b_wt['nll']:.6f} code={b_dc['nll']:.6f} (kl_batch={len(kl_seqs)} passages)", flush=True)
    assert abs(b_hg["nll"] - 4.042420) < 2e-4, f"Base held_gut mismatch: {b_hg['nll']}"
    assert abs(b_wt["nll"] - 3.291073) < 2e-4, f"Base WT2 mismatch: {b_wt['nll']}"
    assert abs(b_dc["nll"] - 1.235318) < 2e-4, f"Base dev_code mismatch: {b_dc['nll']}"

    base_rec = {
        "held_gut_nll": b_hg["nll"],
        "held_gut_per_passage_sum": [round(p["nll"] * p["n_tok"], 6) for p in b_hg["per_passage"]],
        "held_gut_per_passage_tok": [int(p["n_tok"]) for p in b_hg["per_passage"]],
        "wikitext2_nll": b_wt["nll"],
        "wikitext2_per_art_sum": [round(a["nll"] * a["n_tok"], 6) for a in b_wt["per_article"]],
        "wikitext2_per_art_tok": [int(a["n_tok"]) for a in b_wt["per_article"]],
        "dev_code_nll": b_dc["nll"],
        "dev_code_per_fn_sum": b_dc["per_fn_nll_sum"],
        "dev_code_per_fn_tok": b_dc["per_fn_tokens"],
        "kl_from_base_heldout": 0.0,
    }

    runs = {arm: [] for arm in ARMS}
    for arm in ARMS:
        for sd in SEEDS:
            res = train_and_eval_one(model, tok, d_t, d_c, paths, kl_seqs, arm, sd)
            runs[arm].append(res)
            (OUT_DIR / f"diag_{arm}_s{sd}.json").write_text(json.dumps(res, indent=2))

    # Aggregate 5-seed paired statistics & per-block PCGrad summary
    metrics_cfg = [
        ("held_gut_nll", "held_gut_per_passage_sum", "held_gut_per_passage_tok"),
        ("wikitext2_nll", "wikitext2_per_art_sum", "wikitext2_per_art_tok"),
        ("dev_code_nll", "dev_code_per_fn_sum", "dev_code_per_fn_tok"),
        ("kl_from_base_heldout", "kl_per_item_sum", "kl_per_item_tok"),
    ]
    conds = ("a_all_on", "b_zero_L15_20", "c_zero_L2_14")
    summary = {"by_arm_condition": {}, "within_arm_contrasts": {}, "true_minus_shuf_by_condition": {}, "per_block_pcgrad_5seed": {}}

    for arm in ARMS:
        summary["by_arm_condition"][arm] = {}
        for cn in conds:
            entry = {}
            for mkey, skey, tkey in metrics_cfg:
                vals = [r["conditions"][cn][mkey] for r in runs[arm]]
                entry[mkey] = sample_stats(vals)
                if mkey != "kl_from_base_heldout":
                    bval = base_rec[mkey]
                    entry[f"{mkey}_minus_base"] = sample_stats([v - bval for v in vals])
                    entry[f"{mkey}_minus_base_item_boot"] = item_bootstrap_nll(
                        [r["conditions"][cn][skey] for r in runs[arm]],
                        [base_rec[skey] for _ in runs[arm]],
                        base_rec[tkey],
                    )
            summary["by_arm_condition"][arm][cn] = entry

        # Paired contrasts (b) - (a) and (c) - (a)
        wc = {}
        for cname in ("b_zero_L15_20", "c_zero_L2_14"):
            d_c_map = {}
            for mkey, skey, tkey in metrics_cfg:
                va = [r["conditions"][cname][mkey] for r in runs[arm]]
                vb = [r["conditions"]["a_all_on"][mkey] for r in runs[arm]]
                d_c_map[mkey] = {
                    "paired_seed": sample_stats([x - y for x, y in zip(va, vb)]),
                    "item_boot": item_bootstrap_nll(
                        [r["conditions"][cname][skey] for r in runs[arm]],
                        [r["conditions"]["a_all_on"][skey] for r in runs[arm]],
                        runs[arm][0]["conditions"]["a_all_on"][tkey],
                    ),
                }
            wc[f"{cname}_minus_a_all_on"] = d_c_map
        summary["within_arm_contrasts"][arm] = wc

        # Per-block 5-seed PCGrad norm & Frobenius summary
        pb_sum = {}
        for li in rec.ACTIVE_LAYERS:
            lk = f"L{li}"
            rows = [r["per_block_pcgrad"][lk] for r in runs[arm]]
            pb_sum[lk] = {
                "gp_before_mean_norm": round(float(np.mean([x["gp_before_mean_norm"] for x in rows])), 6),
                "gp_after_mean_norm": round(float(np.mean([x["gp_after_mean_norm"] for x in rows])), 6),
                "norm_share_removed": round(float(np.mean([x["norm_share_removed"] for x in rows])), 5),
                "energy_share_removed": round(float(np.mean([x["energy_share_removed"] for x in rows])), 5),
                "gk_mean_norm_geo_steps": round(float(np.mean([x["gk_mean_norm_geo_steps"] for x in rows])), 6),
                "proj_rate": round(float(np.mean([x["proj_rate"] for x in rows])), 5),
                "final_block_fro": round(float(np.mean([x["final_block_fro"] for x in rows])), 6),
            }
        summary["per_block_pcgrad_5seed"][arm] = {
            "fro_L2_14_mean": round(float(np.mean([r["fro_L2_14"] for r in runs[arm]])), 6),
            "fro_L15_20_mean": round(float(np.mean([r["fro_L15_20"] for r in runs[arm]])), 6),
            "blocks": pb_sum,
        }

    # True minus Shuffled per condition
    for cn in conds:
        tm = {}
        for mkey, skey, tkey in metrics_cfg:
            vt = [r["conditions"][cn][mkey] for r in runs["true_stratified_r3"]]
            vs = [r["conditions"][cn][mkey] for r in runs["shuffle_within_domain"]]
            tm[mkey] = {
                "paired_seed": sample_stats([x - y for x, y in zip(vt, vs)]),
                "item_boot": item_bootstrap_nll(
                    [r["conditions"][cn][skey] for r in runs["true_stratified_r3"]],
                    [r["conditions"][cn][skey] for r in runs["shuffle_within_domain"]],
                    runs["true_stratified_r3"][0]["conditions"][cn][tkey],
                ),
            }
        summary["true_minus_shuf_by_condition"][cn] = tm

    report = {
        "diagnostic_name": "exp257_downstream_cancellation_diagnostic",
        "status": "post_hoc_diagnostic_logged_in_deviations",
        "evaluator_sha256": ev.evaluator_sha256(),
        "seeds": SEEDS,
        "arms": list(ARMS),
        "kl_batch_n_passages": len(kl_seqs),
        "kl_batch_indices": [int(i) for i in kl_picked],
        "base_canonical_fp32": {k: base_rec[k] for k in ("held_gut_nll", "wikitext2_nll", "dev_code_nll")},
        "summary": summary,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    rep_p = OUT_DIR / "exp257_cancellation_diagnostic_report.json"
    rep_p.write_text(json.dumps(report, indent=2))
    print(f"[DIAG] COMPLETE in {time.time()-t0:.1f}s! Saved {rep_p}", flush=True)


if __name__ == "__main__":
    main()
