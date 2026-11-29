"""Phase A Loss-Gain Isolation — Stage 1 (Saved Adapters, Dose Curves, Group Ablations, Token Breakdowns & Plain-CE Correlation, All 5 Text Sets).

Implements Section 3 of the Phase A Isolation protocol (logged pre-run in `prereg_missing_part.md`):
  - Retrains once (seeds 101..105, saving ALL unmerged LoRA adapters in `results_phase_a_isolation/adapters/`):
      1. `pure_jpl_all4_mega_4d`       (true arm, blocks 2-27, 60 steps, exact Item 7 recipe)
      2. `pure_shuf_all4_mega_4d`      (global shuffle placebo, blocks 2-27, 60 steps)
      3. `plain_ce_all4_wt2_matched`   (Item 8 step-8 plain CE on All-4)
      4. `plain_ce_all4_norm054_matched` (Item 8 norm-matched plain CE matching each seed's `fro_true`)
  - Evaluates ALL 5 text sets in canonical FP32 (raw T=1, 2-fold CV scalar temp scaling, exact token KL from base,
    Frobenius norm, recovery ratio R_X = (X - base) / (true - base) with 10k item bootstrap CI, 5-seed t-CI & 10k item CI):
      `held_myth` (primary), `code_eval` (secondary), `wikitext2`, `modern_noncanon`, `brand_new_unfamiliar` (Exp 262b).
  - Stage 1 #1: Dose curves alpha in {0.25, 0.5, 0.75, 1.0, 1.25} for `true` and `shuf`, comparing at matched token KL
    and matched Frobenius norm with 5-seed CIs.
  - Stage 1 #2: Adapter-group ablations (leave-one-out & keep-only-one) for blocks {2-8, 9-14, 15-19, 20-23, 24-27}.
  - Stage 1 #3 & #4: Per-token temperature-scaled delta_t = log p_arm(y_t; T*) - log p_base(y_t; T*) on `held_myth`
    and `code_eval`: 2-fold item-grouped CV token-identity share, 5 required breakdowns (freq deciles, domain words,
    first 64 vs later, word-initial vs continuation, capitalized names vs rest), and Pearson/Spearman correlation with
    Item 8 `plain_ce_all4_norm054_matched`.
  - Stage 1 #6: Embeds `phase_a_stage1_leak_audit.json`.
"""
import gc
import json
import math
from pathlib import Path
import random
import re
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parent
CACHE = ROOT / "cache"
OUT_DIR = ROOT / "results_phase_a_isolation"
ADAPTER_DIR = OUT_DIR / "adapters"
OUT_DIR.mkdir(parents=True, exist_ok=True)
ADAPTER_DIR.mkdir(parents=True, exist_ok=True)

EXP258_DIR = ROOT.parent / "exp258_code_lattice"
EXP257_DIR = ROOT.parent / "exp257_rigorous"
for p in (str(ROOT), str(EXP258_DIR), str(EXP257_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

import eval_rigorous as ev  # noqa: E402
import pillar2_grpo_transition_mlp as p2  # noqa: E402
import run_dev_code_cuda as base258  # noqa: E402
import run_p2_jpl_5fam_4depth_showdown as s4d  # noqa: E402

MODEL_ID = "Qwen/Qwen3-0.6B"
SEEDS = [101, 102, 103, 104, 105]
T_GRID = [round(0.80 + 0.02 * i, 2) for i in range(31)]  # 0.80 .. 1.40
T1_IDX = T_GRID.index(1.0)
DOSE_ALPHAS = (0.25, 0.5, 0.75, 1.0, 1.25)
BLOCK_GROUPS = [
    ("G1_L2_8", 2, 8),
    ("G2_L9_14", 9, 14),
    ("G3_L15_19", 15, 19),
    ("G4_L20_23", 20, 23),
    ("G5_L24_27", 24, 27),
]
T_CRIT_DF4 = 2.7764451051977987
CAP_STOP = {
    "The", "And", "But", "For", "Not", "Yes", "Now", "When", "Then", "While", "After", "Before",
    "They", "This", "That", "There", "Here", "What", "Where", "Which", "Who", "With", "From",
    "Into", "Over", "Upon", "Under", "Through", "Between", "Among", "During", "Within", "Without",
    "Against", "Because", "Though", "Although", "Since", "Until", "Unless", "However", "Thus",
    "Therefore", "Once", "Still", "Yet", "His", "Her", "Its", "Our", "Your", "Their", "Him", "She",
    "You", "Can", "May", "Will", "Would", "Could", "Should", "Must", "Shall", "Might", "Did", "Does",
    "Had", "Has", "Have", "Was", "Were", "Are", "Being", "Been", "Let", "See", "Say", "Said",
    "True", "False", "None", "Return", "Def", "Class", "Import", "One", "Two", "Three", "All", "Some",
}


def sample_stats(vals):
    arr = np.asarray(vals, dtype=np.float64)
    n = len(arr)
    m = float(arr.mean())
    sd = float(arr.std(ddof=1)) if n > 1 else 0.0
    se = sd / math.sqrt(n) if n > 1 else 0.0
    tc = T_CRIT_DF4 if n == 5 else 1.96
    lo, hi = m - tc * se, m + tc * se
    return {
        "n": n, "mean": round(m, 6), "sd": round(sd, 6),
        "ci95_lo": round(lo, 6), "ci95_hi": round(hi, 6),
        "t_stat": round(m / max(1e-12, se), 3) if sd > 0 else 0.0,
        "excludes_zero": bool(lo > 0.0 or hi < 0.0),
        "seeds_neg": int(np.sum(arr < 0.0)),
        "values": [round(float(x), 6) for x in arr],
    }


def item_boot_nll(a_sums, b_sums, tok_counts, n_boot=10000, seed=31415):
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


def recovery_ratio_boot(x_sums, true_sums, base_sums, n_boot=10000, seed=27182):
    """R_X = (X - base) / (true - base) after cv2 scaling, with 10k paired item bootstrap 95% CI."""
    X = np.asarray(x_sums, dtype=np.float64)
    TR = np.asarray(true_sums, dtype=np.float64)
    BS = np.asarray(base_sums, dtype=np.float64)
    dx = (X - BS).mean(axis=0) if X.ndim == 2 else (X - BS)
    dt = (TR - BS).mean(axis=0) if TR.ndim == 2 else (TR - BS)
    obs_den = float(dt.sum())
    obs_num = float(dx.sum())
    if abs(obs_den) < 1e-9:
        return {"R_obs": None, "boot_ci95_lo": None, "boot_ci95_hi": None, "reading": "undefined_zero_denom"}
    R_obs = obs_num / obs_den
    N = len(dx)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, N, size=(n_boot, N))
    nums = dx[idx].sum(axis=1)
    dens = dt[idx].sum(axis=1)
    valid = np.abs(dens) > 1e-6
    boots = nums[valid] / dens[valid]
    lo, hi = np.percentile(boots, [2.5, 97.5])
    reading = "recovers_ge_0.8" if R_obs >= 0.8 else ("does_not_recover_le_0.2" if R_obs <= 0.2 else "partial_0.2_to_0.8")
    return {
        "R_obs": round(float(R_obs), 5),
        "boot_ci95_lo": round(float(lo), 5),
        "boot_ci95_hi": round(float(hi), 5),
        "reading": reading,
    }


def interp_curve_at_x(xs, ys, x_tgt):
    pts = sorted(zip(xs, ys), key=lambda p: p[0])
    if x_tgt <= pts[0][0]:
        return float(pts[0][1])
    for (x0, y0), (x1, y1) in zip(pts[:-1], pts[1:]):
        if x0 <= x_tgt <= x1:
            if x1 <= x0 + 1e-12:
                return float(y1)
            return float(y0 + ((x_tgt - x0) / (x1 - x0)) * (y1 - y0))
    return float(pts[-1][1])


def load_all_5_sets(tok, data_dir: Path, plato_dir: Path, d_c, d_m_eval):
    # 1. held_myth (PRIMARY — exact d_m_eval from Item 7, Base == 3.765457)
    mf, mo = d_m_eval["ev_ids_flat"], d_m_eval["ev_ids_off"]
    myth_seqs = [mf[int(mo[i]):int(mo[i + 1])].astype(np.int64).tolist() for i in range(len(mo) - 1) if int(mo[i + 1]) - int(mo[i]) >= 2]
    myth_grps = list(range(len(myth_seqs)))

    # 2. code_eval (SECONDARY — 399 unseen Exp 258 fns, Base == 1.235318)
    ev_f, ev_o = d_c["ev_ids_flat"], d_c["ev_ids_off"]
    code_seqs = [ev_f[int(ev_o[i]):int(ev_o[i + 1])].astype(np.int64).tolist() for i in range(len(ev_o) - 1) if int(ev_o[i + 1]) - int(ev_o[i]) >= 2]
    code_grps = list(range(len(code_seqs)))

    # 3. canonical wikitext2 (62 articles, 512-tok chunks, Base == 3.291073)
    lines = json.loads((data_dir / "wikitext2_raw_test.json").read_text())
    articles, cur = [], []
    for line in lines:
        if re.match(r"^\s*=\s[^=]+=\s*$", line) and cur:
            txt = "".join(cur).strip()
            if len(txt) >= 100:
                articles.append(txt)
            cur = [line]
        else:
            cur.append(line)
    if cur:
        txt = "".join(cur).strip()
        if len(txt) >= 100:
            articles.append(txt)
    wt_seqs, wt_grps = [], []
    for ai, art in enumerate(articles):
        ids = tok.encode(art, add_special_tokens=False)
        for st in range(0, len(ids), 512):
            ch = ids[st : st + 512]
            if len(ch) >= 2:
                wt_seqs.append(ch); wt_grps.append(ai)

    # 4. modern_study_written (400 study-written eval_passages.jsonl items3_mech)
    ev_rows = [json.loads(l) for l in open(plato_dir / "eval_passages.jsonl") if l.strip()]
    mod_rows = [r for r in ev_rows if r["domain"] == "items3_mech"]
    mod_seqs, mod_grps = [], []
    for i, r in enumerate(mod_rows):
        ids = tok.encode(r["text"], add_special_tokens=False)
        if len(ids) >= 2:
            mod_seqs.append(ids); mod_grps.append(i)

    # 5. modern_natural_prose (300 recent Dec 2024 BBC News articles, first 512 tokens each; NOT WikiText-2)
    nat_rows = [json.loads(l) for l in open(CACHE / "modern_natural_prose_bbc2024_12.jsonl") if l.strip()]
    nat_seqs, nat_grps = [], []
    for i, r in enumerate(nat_rows):
        ids = tok.encode(r["text"], add_special_tokens=False)[:512]
        if len(ids) >= 2:
            nat_seqs.append(ids); nat_grps.append(i)

    # 6. brand_new_unfamiliar (40 Exp 262b original stories)
    bn_rows = [json.loads(l) for l in open(CACHE / "brand_new_myths.jsonl") if l.strip()]
    bn_seqs, bn_grps = [], []
    for i, r in enumerate(bn_rows):
        ids = tok.encode(r["text"], add_special_tokens=False)
        if len(ids) >= 2:
            bn_seqs.append(ids); bn_grps.append(i)

    return {
        "held_myth": (myth_seqs, myth_grps),
        "code_eval": (code_seqs, code_grps),
        "wikitext2": (wt_seqs, wt_grps),
        "modern_study_written": (mod_seqs, mod_grps),
        "modern_natural_prose": (nat_seqs, nat_grps),
        "brand_new_unfamiliar": (bn_seqs, bn_grps),
    }


def stage1_module_sha256() -> str:
    import hashlib
    return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


@torch.no_grad()
def capture_unwrapped_guard_logits(model, seqs, pad_id, dev, n_seq=2, max_len=128):
    """Capture exact FP32 logits from the UNWRAPPED base model on 1 small batch before attaching LoRA wrappers."""
    model.eval()
    batch = [s[:max_len] for s in seqs[:n_seq]]
    ml = max(len(x) for x in batch)
    inp = torch.full((len(batch), ml), pad_id, dtype=torch.long, device=dev)
    attn = torch.zeros((len(batch), ml), dtype=torch.long, device=dev)
    for bi, ids in enumerate(batch):
        inp[bi, : len(ids)] = torch.tensor(ids, dtype=torch.long, device=dev)
        attn[bi, : len(ids)] = 1
    logits = model(input_ids=inp, attention_mask=attn, use_cache=False).logits.float().detach().cpu()
    return inp.cpu(), attn.cpu(), logits


@torch.no_grad()
def verify_lora_toggle_guard(model, wrappers, base_scales, guard_tuple, dev, label=""):
    """Fail-fast guard: after loading a trained adapter, assert on 1 batch in FP32 that:
       (1) switching all adapters OFF matches the UNWRAPPED base model (max abs diff < 1e-5, KL == 0), and
       (2) switching all adapters ON yields KL(p_base || p_on) > 0."""
    model.eval()
    for _, _, _, _, w in wrappers:
        assert hasattr(w, "enabled") and not hasattr(w, "active"), "Wrapper toggle attribute mismatch!"
    inp_cpu, attn_cpu, base_lg_cpu = guard_tuple
    inp, attn = inp_cpu.to(dev), attn_cpu.to(dev)
    base_lg = base_lg_cpu.to(dev)
    mask = attn.bool()
    lp_base = F.log_softmax(base_lg[mask], dim=-1)
    p_base = lp_base.exp()

    # 1. All-OFF check
    for _, _, _, _, w in wrappers:
        w.enabled = False
    off_lg = model(input_ids=inp, attention_mask=attn, use_cache=False).logits.float()
    max_abs_diff = float((off_lg[mask] - base_lg[mask]).abs().max().item())
    lp_off = F.log_softmax(off_lg[mask], dim=-1)
    kl_off = float((p_base * (lp_base - lp_off)).sum(dim=-1).mean().item())
    assert max_abs_diff < 1e-5, f"[TOGGLE_GUARD FAIL:{label}] all-OFF max_abs_diff={max_abs_diff:.3e} >= 1e-5!"
    assert abs(kl_off) < 1e-10, f"[TOGGLE_GUARD FAIL:{label}] all-OFF KL={kl_off:.3e} != 0!"

    # 2. All-ON check
    for tag, _, _, _, w in wrappers:
        w.scale = base_scales[tag]
        w.enabled = True
    on_lg = model(input_ids=inp, attention_mask=attn, use_cache=False).logits.float()
    lp_on = F.log_softmax(on_lg[mask], dim=-1)
    kl_on = float((p_base * (lp_base - lp_on)).sum(dim=-1).mean().item())
    assert kl_on > 1e-8, f"[TOGGLE_GUARD FAIL:{label}] all-ON KL={kl_on:.3e} <= 1e-8 (adapter had no effect)!"

    del inp, attn, base_lg, off_lg, on_lg, lp_base, p_base, lp_off, lp_on
    torch.cuda.empty_cache()
    res = {
        "verified": True,
        "label": label,
        "all_off_max_abs_diff_vs_unwrapped_fp32": float(f"{max_abs_diff:.3e}"),
        "all_off_kl_from_base": float(f"{kl_off:.3e}"),
        "all_on_kl_from_base": round(kl_on, 8),
    }
    print(
        f"[TOGGLE_GUARD PASS:{label}] off_max_diff={max_abs_diff:.2e} (<1e-5) | "
        f"kl_off={kl_off:.2e} (==0) | kl_on={kl_on:.6f} (>0)",
        flush=True,
    )
    return res


def attach_lora_wrappers(model, rank=16):
    wrappers = []
    for li in p2.ACTIVE_LAYERS:
        layer = model.model.layers[li]
        for mname, parent, attr in (("o_proj", layer.self_attn, "o_proj"), ("down_proj", layer.mlp, "down_proj")):
            w = p2.ToggleLoRALinear(getattr(parent, attr), r=rank, alpha=float(rank))
            setattr(parent, attr, w)
            wrappers.append((f"L{li}.{mname}", li, parent, attr, w))
    return wrappers


def detach_lora_wrappers(wrappers):
    for _, _, parent, attr, w in wrappers:
        setattr(parent, attr, w.base)


def load_adapter_into_wrappers(wrappers, state_dict, dev):
    base_scales = {}
    with torch.no_grad():
        for tag, _, _, _, w in wrappers:
            st = state_dict[tag]
            w.lora_A.copy_(st["lora_A"].to(dev))
            w.lora_B.copy_(st["lora_B"].to(dev))
            w.scale = float(st["scale"])
            w.enabled = True
            base_scales[tag] = float(st["scale"])
    return base_scales


def adapter_fro(state_dict, layer_filter=None):
    tot = 0.0
    for tag, st in state_dict.items():
        li = int(tag.split(".")[0][1:])
        if layer_filter is not None and not layer_filter(li):
            continue
        dw = (st["lora_B"].float() @ st["lora_A"].float()) * float(st["scale"])
        tot += float(torch.linalg.matrix_norm(dw).item() ** 2)
    return round(math.sqrt(tot), 5)


@torch.no_grad()
def eval_prewarm_mlp_fit(model, wrappers_raw, d_jpl, jpl_tgts, jpl_mlps, jpl_depths, pad_id, dev, n_probe=128):
    """Evaluate pre-warmed transition MLP fit (cos, r2_unit, r2_raw) on base student states (adapters OFF)."""
    for _, _, _, w in wrappers_raw:
        w.enabled = False
    model.eval()
    for mm in jpl_mlps.values():
        mm.eval()
    ids_f, ids_o = d_jpl["tr_ids_flat"], d_jpl["tr_ids_off"]
    pts_f, pts_o = d_jpl["tr_pts_flat"], d_jpl["tr_pts_off"]
    n_tot = len(ids_o) - 1
    probe_idxs = np.linspace(0, n_tot - 1, min(n_probe, n_tot), dtype=np.int64).tolist()
    preds_by_d = {dep: [] for dep in jpl_depths}
    tgts_by_d = {dep: [] for dep in jpl_depths}
    cap = {}
    hks = [
        model.model.layers[s4d.LAYERS_4D[dep]].register_forward_hook(
            lambda _m, _i, out, idx=s4d.LAYERS_4D[dep]: cap.__setitem__(idx, out[0] if isinstance(out, tuple) else out)
        )
        for dep in jpl_depths
    ]
    try:
        for s0 in range(0, len(probe_idxs), 8):
            batch = []
            for pi in probe_idxs[s0 : s0 + 8]:
                ids = ids_f[int(ids_o[pi]):int(ids_o[pi + 1])].astype(np.int64)[:512]
                pts = np.clip(pts_f[int(pts_o[pi]):int(pts_o[pi + 1])].astype(np.int64), 0, len(ids) - 1)
                if len(ids) >= 8 and len(pts) >= 3:
                    batch.append((ids, pts, {dep: jpl_tgts[dep][int(pts_o[pi]):int(pts_o[pi + 1])] for dep in jpl_depths}))
            if not batch:
                continue
            ml = max(len(x[0]) for x in batch)
            inp = torch.full((len(batch), ml), pad_id, dtype=torch.long, device=dev)
            att = torch.zeros((len(batch), ml), dtype=torch.long, device=dev)
            for bi, (ids, _, _) in enumerate(batch):
                inp[bi, : len(ids)] = torch.from_numpy(ids).to(dev); att[bi, : len(ids)] = 1
            cap.clear()
            with torch.autocast("cuda", dtype=torch.bfloat16):
                _ = model.model(input_ids=inp, attention_mask=att, use_cache=False)
            for dep in jpl_depths:
                li = s4d.LAYERS_4D[dep]
                dh = torch.cat([cap[li][bi, pts, :].float()[1:] - cap[li][bi, pts, :].float()[:-1] for bi, (_, pts, _) in enumerate(batch)], dim=0)
                dz = torch.cat([torch.from_numpy(ts[dep]).to(dev)[1:] - torch.from_numpy(ts[dep]).to(dev)[:-1] for _, _, ts in batch], dim=0)
                pr = jpl_mlps[dep](dh).float()
                preds_by_d[dep].append(pr.cpu().numpy())
                tgts_by_d[dep].append(dz.float().cpu().numpy())
            del inp, att
            cap.clear()
    finally:
        for hk in hks:
            hk.remove()
        for _, _, _, w in wrappers_raw:
            w.enabled = True
        for mm in jpl_mlps.values():
            mm.train()

    by_d = {}
    coss, r2us, r2rs = [], [], []
    for dep in jpl_depths:
        P = np.concatenate(preds_by_d[dep], axis=0).astype(np.float64)
        Z = np.concatenate(tgts_by_d[dep], axis=0).astype(np.float64)
        Pn = P / np.maximum(1e-12, np.linalg.norm(P, axis=1, keepdims=True))
        Zn = Z / np.maximum(1e-12, np.linalg.norm(Z, axis=1, keepdims=True))
        cos_v = float(np.sum(Pn * Zn, axis=1).mean())
        r2_u = 1.0 - float(np.sum((Zn - Pn) ** 2)) / max(1e-12, float(np.sum((Zn - Zn.mean(0, keepdims=True)) ** 2)))
        r2_r = 1.0 - float(np.sum((Z - P) ** 2)) / max(1e-12, float(np.sum((Z - Z.mean(0, keepdims=True)) ** 2)))
        by_d[f"d{dep}"] = {"cos": round(cos_v, 5), "r2_unit": round(r2_u, 5), "r2_raw": round(r2_r, 5)}
        coss.append(cos_v); r2us.append(r2_u); r2rs.append(r2_r)
    return {
        "by_depth": by_d,
        "mean_cos": round(float(np.mean(coss)), 5),
        "mean_r2_unit": round(float(np.mean(r2us)), 5),
        "mean_r2_raw": round(float(np.mean(r2rs)), 5),
    }


def geo_step_with_loss(model, d_dom, tgts_dom, mlps_dom, depths, perm, cur, rng, pad_id, dev, weight):
    """Bit-identical to `s4d.domain_delta_step_depths`, additionally returning scalar unweighted alignment loss."""
    ids_f, ids_o = d_dom["tr_ids_flat"], d_dom["tr_ids_off"]
    pts_f, pts_o = d_dom["tr_pts_flat"], d_dom["tr_pts_off"]
    n_tot = len(ids_o) - 1
    batch = []
    while len(batch) < 4:
        if cur >= len(perm):
            perm, cur = rng.permutation(n_tot), 0
        pi = int(perm[cur]); cur += 1
        ids = ids_f[int(ids_o[pi]):int(ids_o[pi + 1])].astype(np.int64)[:512]
        pts = np.clip(pts_f[int(pts_o[pi]):int(pts_o[pi + 1])].astype(np.int64), 0, len(ids) - 1)
        if len(ids) >= 8 and len(pts) >= 3:
            batch.append((ids, pts, {dep: tgts_dom[dep][int(pts_o[pi]):int(pts_o[pi + 1])] for dep in depths}))
    ml = max(len(x[0]) for x in batch)
    inp = torch.full((len(batch), ml), pad_id, dtype=torch.long, device=dev)
    att = torch.zeros((len(batch), ml), dtype=torch.long, device=dev)
    for bi, (ids, _, _) in enumerate(batch):
        inp[bi, : len(ids)] = torch.from_numpy(ids).to(dev); att[bi, : len(ids)] = 1
    cap = {}
    hks = [
        model.model.layers[s4d.LAYERS_4D[dep]].register_forward_hook(
            lambda _m, _i, out, idx=s4d.LAYERS_4D[dep]: cap.__setitem__(idx, out[0] if isinstance(out, tuple) else out)
        )
        for dep in depths
    ]
    try:
        with torch.autocast("cuda", dtype=torch.bfloat16):
            _ = model.model(input_ids=inp, attention_mask=att, use_cache=False)
        loss = inp.new_tensor(0.0, dtype=torch.float32)
        for dep in depths:
            li = s4d.LAYERS_4D[dep]
            dh = torch.cat([cap[li][bi, pts, :].float()[1:] - cap[li][bi, pts, :].float()[:-1] for bi, (_, pts, _) in enumerate(batch)], dim=0)
            dz = torch.cat([torch.from_numpy(ts[dep]).to(dev)[1:] - torch.from_numpy(ts[dep]).to(dev)[:-1] for _, _, ts in batch], dim=0)
            pred = mlps_dom[dep](dh)
            loss = loss + ((1.0 - F.cosine_similarity(pred, dz, dim=-1).mean()) + F.mse_loss(F.normalize(pred, dim=-1), F.normalize(dz, dim=-1))) / float(len(depths))
        loss_val = float(loss.item())
        (weight * loss).backward()
    finally:
        for hk in hks:
            hk.remove()
    del inp, att, cap
    return perm, cur, loss_val


def train_phase_a_and_save(model, tok, d_jpl, seed: int, jpl_tgts_override=None, shuffle_geo=False,
                           normalize_targets: bool = True, steps=60, stop_fro=None, max_steps=240, n_code_tr=1596,
                           active_depths=(30, 50, 70, 85)):
    """Exact Item 7 / Phase A pure-alignment recipe (blocks 2-27, rank 16, configurable active_depths).
       Supports depth 22% = block 6 of 28 (`s4d.LAYERS_4D[22] = 6`).
       Returns (state_dict, fro, hit_step, train_diag, elapsed) WITHOUT mutating base model weights!"""
    t0 = time.time()
    torch.manual_seed(seed); np.random.seed(seed); random.seed(seed)
    dev = next(model.parameters()).device
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    lr, rank, jpl_w = 1.5e-4, 16, 0.40
    if 22 not in s4d.LAYERS_4D:
        s4d.LAYERS_4D[22] = 6  # exact round(0.22 * 27) = block 6 of 28!
    jpl_depths = tuple(active_depths)

    for prm in model.parameters():
        prm.requires_grad_(False)
    wrappers_raw, train_params = [], []
    for li in p2.ACTIVE_LAYERS:
        layer = model.model.layers[li]
        for mname, parent, attr in (("o_proj", layer.self_attn, "o_proj"), ("down_proj", layer.mlp, "down_proj")):
            w = p2.ToggleLoRALinear(getattr(parent, attr), r=rank, alpha=float(rank))
            setattr(parent, attr, w)
            wrappers_raw.append((f"L{li}.{mname}", parent, attr, w))
            train_params.extend([w.lora_A, w.lora_B])

    jpl_tgts, jpl_mlps = {}, {}
    for dep in jpl_depths:
        if jpl_tgts_override is not None:
            am = jpl_tgts_override[dep].astype(np.float32).copy()
        else:
            am = d_jpl[f"myth5_gcca_{dep}_tr"].astype(np.float32)
        if normalize_targets:
            am = (am - am.mean(0, keepdims=True)) / (am.std(0, keepdims=True) + 1e-6)
        if shuffle_geo:
            am = am[np.random.default_rng(seed + dep + 500).permutation(len(am))]
        jpl_tgts[dep] = am
        mm = p2.DiscardableTransitionMLP(d_in=1024, d_hid=512, d_out=am.shape[1]).to(dev)
        jpl_mlps[dep] = mm
        train_params.extend(list(mm.parameters()))
    s4d.prewarm_mlps_depths(model, wrappers_raw, d_jpl, jpl_tgts, jpl_mlps, jpl_depths, pad_id, dev, seed + 888)
    prewarm_fit = eval_prewarm_mlp_fit(model, wrappers_raw, d_jpl, jpl_tgts, jpl_mlps, jpl_depths, pad_id, dev)

    opt = torch.optim.AdamW(train_params, lr=lr, weight_decay=0.01, betas=(0.9, 0.95))
    rng = np.random.default_rng(seed)
    # Match exact RNG consumption of s4d.train_jpl_4d (task_perm of [], c_perm, j_perm)
    _ = rng.permutation(0)
    _ = rng.permutation(n_code_tr)
    j_perm = rng.permutation(len(d_jpl["tr_ids_off"]) - 1); j_cur = 0
    total_steps = max_steps if stop_fro is not None else steps
    hit_step = steps
    loss_step0, loss_step60, loss_final = None, None, None
    try:
        for step in range(total_steps):
            if step < steps:
                frac = step / max(1, steps - 1)
                lr_mul = min(1.0, (step + 1) / 8.0) * (0.15 + 0.85 * 0.5 * (1.0 + math.cos(math.pi * frac)))
            else:
                lr_mul = 0.50  # steady continuation past step 60 when norm-matching upward (up to 240 steps)
            opt.param_groups[0]["lr"] = lr * lr_mul
            opt.zero_grad(set_to_none=True)
            j_perm, j_cur, lval = geo_step_with_loss(
                model, d_jpl, jpl_tgts, jpl_mlps, jpl_depths, j_perm, j_cur, rng, pad_id, dev, weight=jpl_w
            )
            if step == 0:
                loss_step0 = round(lval, 6)
            if step == 59:
                loss_step60 = round(lval, 6)
            loss_final = round(lval, 6)
            torch.nn.utils.clip_grad_norm_(train_params, 1.0)
            opt.step()
            if stop_fro is not None:
                fro_now = math.sqrt(sum(
                    float(torch.linalg.matrix_norm(((w.lora_B @ w.lora_A) * w.scale).detach().float()).item() ** 2)
                    for _, _, _, w in wrappers_raw
                ))
                if fro_now >= stop_fro:
                    fix = stop_fro / max(1e-12, fro_now)
                    with torch.no_grad():
                        for _, _, _, w in wrappers_raw:
                            w.lora_B.mul_(fix)
                    hit_step = step + 1
                    break
        state = {}
        fro_sq = 0.0
        for tag, parent, attr, w in wrappers_raw:
            with torch.no_grad():
                dw = ((w.lora_B @ w.lora_A) * w.scale).detach().float()
                fro_sq += float(torch.linalg.matrix_norm(dw).item() ** 2)
                state[tag] = {
                    "lora_A": w.lora_A.detach().cpu().clone(),
                    "lora_B": w.lora_B.detach().cpu().clone(),
                    "scale": float(w.scale),
                }
            setattr(parent, attr, w.base)
        train_diag = {
            "normalize_targets": bool(normalize_targets),
            "prewarm_mlp_fit": prewarm_fit,
            "loss_step0": loss_step0,
            "loss_step60": loss_step60,
            "loss_final": loss_final,
            "hit_step": int(hit_step),
            "max_steps_schedule": int(total_steps),
        }
        return state, round(math.sqrt(fro_sq), 5), hit_step, train_diag, round(time.time() - t0, 1)
    except Exception:
        for _, parent, attr, w in wrappers_raw:
            setattr(parent, attr, w.base)
        raise
    finally:
        del wrappers_raw, jpl_mlps, opt; gc.collect(); torch.cuda.empty_cache()


def train_dose_ce_and_save(model, d_all4, pad_id, dev, seed: int, mode: str, target_fro: float):
    """Exact Item 8 dose-matched plain CE on All-4, saving unmerged LoRA adapters."""
    t0 = time.time()
    torch.manual_seed(seed); np.random.seed(seed); random.seed(seed)
    for prm in model.parameters():
        prm.requires_grad_(False)
    wrappers_raw, train_params = [], []
    for li in p2.ACTIVE_LAYERS:
        layer = model.model.layers[li]
        for mname, parent, attr in (("o_proj", layer.self_attn, "o_proj"), ("down_proj", layer.mlp, "down_proj")):
            w = p2.ToggleLoRALinear(getattr(parent, attr), r=16, alpha=16.0)
            setattr(parent, attr, w)
            wrappers_raw.append((f"L{li}.{mname}", parent, attr, w))
            train_params.extend([w.lora_A, w.lora_B])
    opt = torch.optim.AdamW(train_params, lr=1.5e-4, weight_decay=0.01, betas=(0.9, 0.95))
    ids_f, ids_o = d_all4["tr_ids_flat"], d_all4["tr_ids_off"]
    n_tot = len(ids_o) - 1
    rng = np.random.default_rng(seed)
    perm, cur = rng.permutation(n_tot), 0
    max_steps, hit_step = 60, 60
    loss_step0, loss_final = None, None
    try:
        model.train()
        for step in range(1, max_steps + 1):
            frac = (step - 1) / max(1, max_steps - 1)
            lr_mul = min(1.0, step / 8.0) * (0.15 + 0.85 * 0.5 * (1.0 + math.cos(math.pi * frac)))
            opt.param_groups[0]["lr"] = 1.5e-4 * lr_mul
            opt.zero_grad(set_to_none=True)
            batch = []
            while len(batch) < 4:
                if cur >= len(perm):
                    perm, cur = rng.permutation(n_tot), 0
                pi = int(perm[cur]); cur += 1
                ids = ids_f[int(ids_o[pi]):int(ids_o[pi + 1])].astype(np.int64)[:512]
                if len(ids) >= 8:
                    batch.append(ids)
            ml = max(len(x) for x in batch)
            inp = torch.full((len(batch), ml), pad_id, dtype=torch.long, device=dev)
            att = torch.zeros((len(batch), ml), dtype=torch.long, device=dev)
            lbl = torch.full((len(batch), ml), -100, dtype=torch.long, device=dev)
            for bi, ids in enumerate(batch):
                inp[bi, :len(ids)] = torch.from_numpy(ids).to(dev)
                att[bi, :len(ids)] = 1
                lbl[bi, :len(ids)] = torch.from_numpy(ids).to(dev)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                lg = model(input_ids=inp, attention_mask=att, use_cache=False).logits
            loss = F.cross_entropy(lg[:, :-1, :].float().reshape(-1, lg.size(-1)), lbl[:, 1:].reshape(-1), ignore_index=-100)
            if step == 1:
                loss_step0 = round(float(loss.item()), 6)
            loss_final = round(float(loss.item()), 6)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(train_params, 1.0)
            opt.step()
            if mode == "wt2_matched" and step == 8:
                hit_step = step
                break
            elif mode == "norm_matched":
                fro_now = math.sqrt(sum(
                    float(torch.linalg.matrix_norm(((w.lora_B @ w.lora_A) * w.scale).detach().float()).item() ** 2)
                    for _, _, _, w in wrappers_raw
                ))
                if fro_now >= target_fro:
                    fix = target_fro / max(1e-12, fro_now)
                    with torch.no_grad():
                        for _, _, _, w in wrappers_raw:
                            w.lora_B.mul_(fix)
                    hit_step = step
                    break
        state, fro_sq = {}, 0.0
        for tag, parent, attr, w in wrappers_raw:
            with torch.no_grad():
                dw = ((w.lora_B @ w.lora_A) * w.scale).detach().float()
                fro_sq += float(torch.linalg.matrix_norm(dw).item() ** 2)
                state[tag] = {
                    "lora_A": w.lora_A.detach().cpu().clone(),
                    "lora_B": w.lora_B.detach().cpu().clone(),
                    "scale": float(w.scale),
                }
            setattr(parent, attr, w.base)
        ce_diag = {"loss_step0": loss_step0, "loss_final": loss_final, "hit_step": int(hit_step)}
        return state, round(math.sqrt(fro_sq), 5), hit_step, ce_diag, round(time.time() - t0, 1)
    except Exception:
        for _, parent, attr, w in wrappers_raw:
            setattr(parent, attr, w.base)
        raise
    finally:
        del wrappers_raw, opt; gc.collect(); torch.cuda.empty_cache()


@torch.no_grad()
def eval_set_multi_configs_fp32(model, wrappers, base_scales, seqs, groups, pad_id, dev, configs, batch_size=4, need_kl=True):
    """Evaluate 1 or more adapter configs on a set in exact FP32, reusing a SINGLE base forward pass per batch
       when `need_kl=True`! Each config is `(name, layer_scale_fn)` where `layer_scale_fn(li) -> float`."""
    model.eval()
    uniq_g = sorted(set(groups))
    g_to_i = {g: i for i, g in enumerate(uniq_g)}
    n_items = len(uniq_g)
    nT = len(T_GRID)
    nC = len(configs)

    item_nll = np.zeros((nC, n_items, nT), dtype=np.float64)
    item_kl = np.zeros((nC, n_items), dtype=np.float64)
    item_tok = np.zeros(n_items, dtype=np.int64)

    for s in range(0, len(seqs), batch_size):
        batch = seqs[s : s + batch_size]
        b_g = groups[s : s + batch_size]
        ml = max(len(x) for x in batch)
        inp = torch.full((len(batch), ml), pad_id, dtype=torch.long, device=dev)
        attn = torch.zeros((len(batch), ml), dtype=torch.long, device=dev)
        for bi, ids in enumerate(batch):
            inp[bi, : len(ids)] = torch.tensor(ids, dtype=torch.long, device=dev)
            attn[bi, : len(ids)] = 1

        lp_b_list, p_b_list = None, None
        if need_kl:
            for _, _, _, _, w in wrappers:
                w.enabled = False
            lg_b = model(input_ids=inp, attention_mask=attn, use_cache=False).logits
            lp_b_list, p_b_list = [], []
            for bi, (ids, grp) in enumerate(zip(batch, b_g)):
                L = len(ids) - 1
                item_tok[g_to_i[grp]] += L
                lpb = F.log_softmax(lg_b[bi, :L].float(), dim=-1)
                lp_b_list.append(lpb); p_b_list.append(lpb.exp())
            del lg_b
        else:
            for ids, grp in zip(batch, b_g):
                item_tok[g_to_i[grp]] += len(ids) - 1

        for ci, (_cname, scale_fn) in enumerate(configs):
            for tag, li, _, _, w in wrappers:
                sc = float(scale_fn(li))
                if sc == 0.0:
                    w.enabled = False
                else:
                    w.enabled = True
                    w.scale = base_scales[tag] * sc
            lg_m = model(input_ids=inp, attention_mask=attn, use_cache=False).logits
            for bi, (ids, grp) in enumerate(zip(batch, b_g)):
                L = len(ids) - 1
                gi = g_to_i[grp]
                lg = lg_m[bi, :L].float()
                tgt = inp[bi, 1 : L + 1]
                if need_kl:
                    lpm = F.log_softmax(lg, dim=-1)
                    item_kl[ci, gi] += float((p_b_list[bi] * (lp_b_list[bi] - lpm)).sum(dim=-1).sum().item())
                tgt_lg = lg.gather(1, tgt.unsqueeze(1)).squeeze(1)
                for ti, T in enumerate(T_GRID):
                    invT = 1.0 / T
                    item_nll[ci, gi, ti] += float((torch.logsumexp(lg * invT, dim=-1) - tgt_lg * invT).sum().item())
            del lg_m
        del lp_b_list, p_b_list, inp, attn
    torch.cuda.empty_cache()

    for tag, _, _, _, w in wrappers:
        w.scale = base_scales[tag]
        w.enabled = True

    folds = np.array([i % 2 for i in range(n_items)], dtype=np.int32)
    tot_tok = int(item_tok.sum())
    out = {}
    for ci, (cname, _) in enumerate(configs):
        tot_by_T = item_nll[ci].sum(axis=0) / max(1, tot_tok)
        cv2_T, item_cv2 = [], np.zeros(n_items, dtype=np.float64)
        for f in (0, 1):
            tr_m, te_m = folds != f, folds == f
            ti = int(np.argmin(item_nll[ci][tr_m].sum(axis=0) / max(1, int(item_tok[tr_m].sum()))))
            cv2_T.append(T_GRID[ti])
            item_cv2[te_m] = item_nll[ci][te_m, ti]
        out[cname] = {
            "nll_T1": round(float(tot_by_T[T1_IDX]), 6),
            "cv2_nll": round(float(item_cv2.sum() / max(1, tot_tok)), 6),
            "cv2_T": cv2_T,
            "token_kl_from_base": round(float(item_kl[ci].sum() / max(1, tot_tok)), 6) if need_kl else None,
            "n_items": int(n_items),
            "n_tokens": tot_tok,
            "item_raw_sum": [round(float(x), 6) for x in item_nll[ci, :, T1_IDX]],
            "item_cv2_sum": [round(float(x), 6) for x in item_cv2],
            "item_tok": [int(x) for x in item_tok],
        }
    return out


def build_held_myth_views(tok, myth_seqs, d_m_eval):
    """Build all 8 held_myth views (Odyssey/Phantastes split, with/without the 2 13-gram items {0, 21},
       and capitalized-name + all-continuation-pieces masking) with zero extra forward passes!"""
    n_seq = len(myth_seqs)
    works = []
    if "ev_pt_works" in d_m_eval and "ev_pts_off" in d_m_eval:
        epw, epo = d_m_eval["ev_pt_works"], d_m_eval["ev_pts_off"]
        for i in range(n_seq):
            works.append(str(epw[int(epo[i])]).lower())
    else:
        works = ["odyssey" if i < 219 else "phantastes" for i in range(n_seq)]
    assert sum(w == "odyssey" for w in works) == 219 and sum(w == "phantastes" for w in works) == 156, (
        f"Unexpected Odyssey/Phantastes counts: {sum(w=='odyssey' for w in works)}/{sum(w=='phantastes' for w in works)}"
    )

    # Exact multi-piece capitalized-name + continuation subword masking per sequence!
    # For target position pos (predicting ids[pos+1]), reconstruct full words across non-whitespace continuation pieces.
    tok_cache = {}
    name_keep_masks = []
    tot_tok_all, tot_masked_all = 0, 0
    for ids in myth_seqs:
        L = len(ids) - 1
        strs = []
        for tid in ids:
            t_i = int(tid)
            if t_i not in tok_cache:
                tok_cache[t_i] = tok.decode([t_i], skip_special_tokens=False)
            strs.append(tok_cache[t_i])
        # Group target positions 0..L-1 into words (a new word starts when s_cur begins with whitespace/punct/newline or pos==0)
        keep = np.ones(L, dtype=bool)
        pos = 0
        while pos < L:
            s_cur = strs[pos + 1]
            s_prev = strs[pos]
            prev_sent_end = (pos == 0) or bool(re.search(r"[.!?\n]\s*$", s_prev))
            # Check if pos starts a word (whitespace-prefixed or pos==0)
            if pos == 0 or (len(s_cur) > 0 and s_cur[0].isspace()):
                # Collect this token + all following continuation subword tokens (no leading space, alpha/apostrophe)
                end = pos + 1
                while end < L:
                    nxt = strs[end + 1]
                    if len(nxt) > 0 and (not nxt[0].isspace()) and re.match(r"^[A-Za-z']+$", nxt):
                        end += 1
                    else:
                        break
                full_word = "".join(strs[k + 1] for k in range(pos, end)).strip()
                # Strip trailing/leading punctuation from the reconstructed word before checking cap-name
                core = re.sub(r"^[^A-Za-z]+|[^A-Za-z']+$", "", full_word)
                if (
                    (not prev_sent_end)
                    and len(core) >= 3
                    and core[0].isupper()
                    and any(c.islower() for c in core[1:])
                    and core not in CAP_STOP
                ):
                    keep[pos:end] = False
                pos = end
            else:
                pos += 1
        name_keep_masks.append(keep)
        tot_tok_all += L
        tot_masked_all += int((~keep).sum())

    hit13_items = {0, 21}  # exact 2 items with 13-gram overlap from Stage 1 leak audit
    all_idx = list(range(n_seq))
    no13_idx = [i for i in all_idx if i not in hit13_items]
    ody_idx = [i for i in all_idx if works[i] == "odyssey"]
    ody_no13_idx = [i for i in ody_idx if i not in hit13_items]
    pha_idx = [i for i in all_idx if works[i] == "phantastes"]
    print(
        f"[MYTH_VIEWS] total={n_seq} (odyssey={len(ody_idx)}, phantastes={len(pha_idx)}, no13={len(no13_idx)}) | "
        f"name-masked tokens={tot_masked_all}/{tot_tok_all} ({100.0*tot_masked_all/max(1,tot_tok_all):.2f}%)",
        flush=True,
    )
    return {
        "name_keep_masks": name_keep_masks,
        "views": [
            ("held_myth", all_idx, False),
            ("held_myth_no_13gram", no13_idx, False),
            ("held_myth_odyssey", ody_idx, False),
            ("held_myth_odyssey_no_13gram", ody_no13_idx, False),
            ("held_myth_phantastes", pha_idx, False),
            ("held_myth_name_masked", all_idx, True),
            ("held_myth_odyssey_name_masked", ody_idx, True),
            ("held_myth_phantastes_name_masked", pha_idx, True),
        ],
    }


def _finalize_view_from_item_arrays(item_nll_sub, item_kl_sub, item_tok_sub, configs, need_kl):
    n_items = len(item_tok_sub)
    folds = np.array([i % 2 for i in range(n_items)], dtype=np.int32)
    tot_tok = int(item_tok_sub.sum())
    out = {}
    for ci, (cname, _) in enumerate(configs):
        tot_by_T = item_nll_sub[ci].sum(axis=0) / max(1, tot_tok)
        cv2_T, item_cv2 = [], np.zeros(n_items, dtype=np.float64)
        for f in (0, 1):
            tr_m, te_m = folds != f, folds == f
            ti = int(np.argmin(item_nll_sub[ci][tr_m].sum(axis=0) / max(1, int(item_tok_sub[tr_m].sum()))))
            cv2_T.append(T_GRID[ti])
            item_cv2[te_m] = item_nll_sub[ci][te_m, ti]
        out[cname] = {
            "nll_T1": round(float(tot_by_T[T1_IDX]), 6),
            "cv2_nll": round(float(item_cv2.sum() / max(1, tot_tok)), 6),
            "cv2_T": cv2_T,
            "token_kl_from_base": round(float(item_kl_sub[ci].sum() / max(1, tot_tok)), 6) if need_kl else None,
            "n_items": int(n_items),
            "n_tokens": tot_tok,
            "item_raw_sum": [round(float(x), 6) for x in item_nll_sub[ci, :, T1_IDX]],
            "item_cv2_sum": [round(float(x), 6) for x in item_cv2],
            "item_tok": [int(x) for x in item_tok_sub],
        }
    return out


@torch.no_grad()
def eval_held_myth_views_fp32(model, wrappers, base_scales, seqs, myth_views, pad_id, dev, configs, batch_size=4, need_kl=True):
    """Single FP32 forward pass over held_myth computing ALL 8 views (full, no_13gram, Odyssey, Phantastes, name-masked)."""
    model.eval()
    n_items = len(seqs)
    nT = len(T_GRID)
    nC = len(configs)
    keep_masks = myth_views["name_keep_masks"]

    # Accumulate both unmasked and name-masked per-item grids in ONE pass!
    nll_u = np.zeros((nC, n_items, nT), dtype=np.float64)
    kl_u = np.zeros((nC, n_items), dtype=np.float64)
    tok_u = np.zeros(n_items, dtype=np.int64)
    nll_m = np.zeros((nC, n_items, nT), dtype=np.float64)
    kl_m = np.zeros((nC, n_items), dtype=np.float64)
    tok_m = np.zeros(n_items, dtype=np.int64)

    for s in range(0, n_items, batch_size):
        batch = seqs[s : s + batch_size]
        ml = max(len(x) for x in batch)
        inp = torch.full((len(batch), ml), pad_id, dtype=torch.long, device=dev)
        attn = torch.zeros((len(batch), ml), dtype=torch.long, device=dev)
        for bi, ids in enumerate(batch):
            inp[bi, : len(ids)] = torch.tensor(ids, dtype=torch.long, device=dev)
            attn[bi, : len(ids)] = 1

        lp_b_list, p_b_list = None, None
        if need_kl:
            for _, _, _, _, w in wrappers:
                w.enabled = False
            lg_b = model(input_ids=inp, attention_mask=attn, use_cache=False).logits
            lp_b_list, p_b_list = [], []
            for bi, ids in enumerate(batch):
                gi = s + bi
                L = len(ids) - 1
                tok_u[gi] = L
                tok_m[gi] = int(keep_masks[gi].sum())
                lpb = F.log_softmax(lg_b[bi, :L].float(), dim=-1)
                lp_b_list.append(lpb); p_b_list.append(lpb.exp())
            del lg_b
        else:
            for bi, ids in enumerate(batch):
                gi = s + bi
                tok_u[gi] = len(ids) - 1
                tok_m[gi] = int(keep_masks[gi].sum())

        for ci, (_cname, scale_fn) in enumerate(configs):
            for tag, li, _, _, w in wrappers:
                sc = float(scale_fn(li))
                if sc == 0.0:
                    w.enabled = False
                else:
                    w.enabled = True
                    w.scale = base_scales[tag] * sc
            lg_mod = model(input_ids=inp, attention_mask=attn, use_cache=False).logits
            for bi, ids in enumerate(batch):
                gi = s + bi
                L = len(ids) - 1
                lg = lg_mod[bi, :L].float()
                tgt = inp[bi, 1 : L + 1]
                km = torch.from_numpy(keep_masks[gi]).to(dev)
                if need_kl:
                    lpm = F.log_softmax(lg, dim=-1)
                    kl_vec = (p_b_list[bi] * (lp_b_list[bi] - lpm)).sum(dim=-1)
                    kl_u[ci, gi] = float(kl_vec.sum().item())
                    kl_m[ci, gi] = float(kl_vec[km].sum().item())
                tgt_lg = lg.gather(1, tgt.unsqueeze(1)).squeeze(1)
                for ti, T in enumerate(T_GRID):
                    invT = 1.0 / T
                    nv = torch.logsumexp(lg * invT, dim=-1) - tgt_lg * invT
                    nll_u[ci, gi, ti] = float(nv.sum().item())
                    nll_m[ci, gi, ti] = float(nv[km].sum().item())
            del lg_mod
        del lp_b_list, p_b_list, inp, attn
    torch.cuda.empty_cache()

    for tag, _, _, _, w in wrappers:
        w.scale = base_scales[tag]
        w.enabled = True

    res_by_view = {}
    for vname, idx_list, use_mask in myth_views["views"]:
        idx = np.asarray(idx_list, dtype=np.int64)
        if use_mask:
            res_by_view[vname] = _finalize_view_from_item_arrays(nll_m[:, idx, :], kl_m[:, idx], tok_m[idx], configs, need_kl)
        else:
            res_by_view[vname] = _finalize_view_from_item_arrays(nll_u[:, idx, :], kl_u[:, idx], tok_u[idx], configs, need_kl)
    return res_by_view


def eval_all_views_multi_configs_fp32(model, wrappers, base_scales, sets, myth_views, pad_id, dev, configs, batch_size=4, need_kl=True):
    """Unified FP32 evaluator returning all 13 view names (8 held_myth views + 5 other sets) in minimal passes."""
    out = {}
    # 1. All 8 held_myth views in ONE pass
    out.update(eval_held_myth_views_fp32(model, wrappers, base_scales, sets["held_myth"][0], myth_views, pad_id, dev, configs, batch_size=batch_size, need_kl=need_kl))
    # 2. Remaining 5 sets
    for sn, (sq, gr) in sets.items():
        if sn == "held_myth":
            continue
        out[sn] = eval_set_multi_configs_fp32(model, wrappers, base_scales, sq, gr, pad_id, dev, configs, batch_size=batch_size, need_kl=need_kl)
    return out


@torch.no_grad()
def collect_per_token_logp_scaled(model, seqs, groups, cv2_T_pair, pad_id, dev, batch_size=8):
    """Exact per-token temperature-scaled log p(y_t; T_fold) using out-of-fold cv2 T* per item."""
    model.eval()
    uniq_g = sorted(set(groups))
    g_to_i = {g: i for i, g in enumerate(uniq_g)}
    chunks = []
    for s in range(0, len(seqs), batch_size):
        batch = seqs[s : s + batch_size]
        b_g = groups[s : s + batch_size]
        ml = max(len(x) for x in batch)
        inp = torch.full((len(batch), ml), pad_id, dtype=torch.long, device=dev)
        attn = torch.zeros((len(batch), ml), dtype=torch.long, device=dev)
        for bi, ids in enumerate(batch):
            inp[bi, : len(ids)] = torch.tensor(ids, dtype=torch.long, device=dev)
            attn[bi, : len(ids)] = 1
        logits = model(input_ids=inp, attention_mask=attn, use_cache=False).logits
        for bi, (ids, grp) in enumerate(zip(batch, b_g)):
            L = len(ids) - 1
            fold = g_to_i[grp] % 2
            invT = 1.0 / float(cv2_T_pair[fold])
            lg = logits[bi, :L].float() * invT
            tgt = inp[bi, 1 : L + 1]
            lp = lg.gather(1, tgt.unsqueeze(1)).squeeze(1) - torch.logsumexp(lg, dim=-1)
            chunks.append(lp.cpu().numpy().astype(np.float32))
        del logits, inp, attn
    torch.cuda.empty_cache()
    return np.concatenate(chunks, axis=0)


def build_token_metadata(tok, seqs, groups, gen_cnt, canon_cnt):
    """Precompute token IDs, item IDs, position-in-passage, word-initial, capitalized-name,
       general-text frequency decile, and canon/general domain-word ratio for every target token."""
    uniq_g = sorted(set(groups))
    g_to_i = {g: i for i, g in enumerate(uniq_g)}
    # Decode every unique token id once
    all_tids, all_items, all_pos, all_winit, all_capname = [], [], [], [], []
    tok_str_cache = {}
    for ids, grp in zip(seqs, groups):
        gi = g_to_i[grp]
        prev_sent_end = True
        for pos in range(len(ids) - 1):
            tid = int(ids[pos + 1])
            prev_tid = int(ids[pos])
            if tid not in tok_str_cache:
                tok_str_cache[tid] = tok.decode([tid], skip_special_tokens=False)
            if prev_tid not in tok_str_cache:
                tok_str_cache[prev_tid] = tok.decode([prev_tid], skip_special_tokens=False)
            s_cur = tok_str_cache[tid]
            s_prev = tok_str_cache[prev_tid]
            if pos > 0:
                prev_sent_end = bool(re.search(r"[.!?\n]\s*$", s_prev))
            w_init = (pos == 0) or (len(s_cur) > 0 and s_cur[0].isspace())
            stripped = s_cur.strip()
            is_cap = (
                (not prev_sent_end)
                and w_init
                and len(stripped) >= 3
                and stripped.isalpha()
                and stripped[0].isupper()
                and stripped[1:].islower()
                and stripped not in CAP_STOP
            )
            all_tids.append(tid)
            all_items.append(gi)
            all_pos.append(pos)
            all_winit.append(1 if w_init else 0)
            all_capname.append(1 if is_cap else 0)

    tids = np.array(all_tids, dtype=np.int32)
    items = np.array(all_items, dtype=np.int32)
    pos = np.array(all_pos, dtype=np.int32)
    winit = np.array(all_winit, dtype=np.int8)
    capname = np.array(all_capname, dtype=np.int8)

    gc_v = gen_cnt[np.minimum(tids, len(gen_cnt) - 1)].astype(np.float64)
    cc_v = canon_cnt[np.minimum(tids, len(canon_cnt) - 1)].astype(np.float64)
    p_gen = (gc_v + 1.0) / (float(gen_cnt.sum()) + len(gen_cnt))
    p_can = (cc_v + 1.0) / (float(canon_cnt.sum()) + len(canon_cnt))
    dom_ratio = p_can / p_gen

    # Frequency deciles in general text (0 = rarest .. 9 = most frequent)
    edges = np.quantile(gc_v, np.linspace(0.0, 1.0, 11))
    edges[0] = -1.0; edges[-1] = edges[-1] + 1.0
    decile = np.clip(np.searchsorted(edges[1:], gc_v, side="right"), 0, 9).astype(np.int8)
    return {
        "tids": tids, "items": items, "pos": pos, "winit": winit,
        "capname": capname, "dom_ratio": dom_ratio, "freq_decile": decile,
    }


def analyze_token_deltas(meta, delta_by_arm):
    """Stage 1 #3 & #4: 2-fold CV token-identity share, 5 breakdowns, and correlation with plain CE."""
    tids = meta["tids"]
    items = meta["items"]
    folds = items % 2
    out = {"n_tokens": int(len(tids)), "by_arm": {}, "plain_ce_correlations": {}}

    top10_dom_thr = float(np.quantile(meta["dom_ratio"], 0.90))
    masks = {
        "pos_first_64": meta["pos"] < 64,
        "pos_after_64": meta["pos"] >= 64,
        "word_initial": meta["winit"] == 1,
        "word_continuation": meta["winit"] == 0,
        "capitalized_name": meta["capname"] == 1,
        "non_capitalized_name": meta["capname"] == 0,
        "domain_word_ratio_ge2": meta["dom_ratio"] >= 2.0,
        "non_domain_ratio_lt2": meta["dom_ratio"] < 2.0,
        "domain_word_top10pct": meta["dom_ratio"] >= top10_dom_thr,
        "non_domain_bottom90pct": meta["dom_ratio"] < top10_dom_thr,
    }

    for aname, arr_seeds in delta_by_arm.items():
        d_mean = np.mean(arr_seeds, axis=0).astype(np.float64)  # (N_tok,) positive = improvement!
        # 2-fold item-grouped CV token-identity predictor (unseen token IDs predict 0.0)
        pred = np.zeros_like(d_mean)
        seen_mask = np.zeros(len(d_mean), dtype=bool)
        for f in (0, 1):
            tr_m, te_m = folds != f, folds == f
            tr_ids = tids[tr_m]
            tr_d = d_mean[tr_m]
            max_id = int(max(tids.max(), 1)) + 1
            sums = np.bincount(tr_ids, weights=tr_d, minlength=max_id)
            cnts = np.bincount(tr_ids, minlength=max_id)
            te_ids = tids[te_m]
            te_cnt = cnts[te_ids]
            p_te = np.where(te_cnt > 0, sums[te_ids] / np.maximum(1, te_cnt), 0.0)
            pred[te_m] = p_te
            seen_mask[te_m] = te_cnt > 0

        obs_m = float(d_mean.mean())
        pred_m = float(pred.mean())
        var_obs = float(np.var(d_mean))
        mse = float(np.mean((d_mean - pred) ** 2))
        r_tid = float(np.corrcoef(d_mean, pred)[0, 1]) if np.std(pred) > 1e-12 else 0.0

        bdown = {}
        for mname, m in masks.items():
            cnt = int(m.sum())
            bdown[mname] = {
                "n_tok": cnt,
                "frac_tok": round(cnt / max(1, len(d_mean)), 5),
                "mean_delta": round(float(d_mean[m].mean()), 6) if cnt > 0 else None,
                "share_of_total_gain": round(float(d_mean[m].sum() / d_mean.sum()), 5) if abs(d_mean.sum()) > 1e-9 else None,
            }
        deciles = {}
        for dec in range(10):
            m = meta["freq_decile"] == dec
            cnt = int(m.sum())
            deciles[f"D{dec}"] = {
                "n_tok": cnt,
                "mean_delta": round(float(d_mean[m].mean()), 6) if cnt > 0 else None,
                "share_of_total_gain": round(float(d_mean[m].sum() / d_mean.sum()), 5) if abs(d_mean.sum()) > 1e-9 else None,
            }
        out["by_arm"][aname] = {
            "mean_delta_logp": round(obs_m, 6),
            "token_identity_cv2": {
                "pred_mean": round(pred_m, 6),
                "share_of_mean_gain_explained": round(pred_m / obs_m, 5) if abs(obs_m) > 1e-9 else None,
                "var_r2": round(1.0 - mse / max(1e-12, var_obs), 5),
                "pearson_r": round(r_tid, 5),
                "frac_eval_tokens_seen_in_train_fold": round(float(seen_mask.mean()), 5),
            },
            "breakdowns": bdown,
            "freq_deciles_D0_rarest_to_D9_freq": deciles,
        }

    # Stage 1 #4: Correlations with Item 8 `plain_ce_all4_norm054_matched` across all token positions
    def rank_corr(a, b):
        # Fast exact rank Pearson via argsort (average ties negligible for continuous float32 logp diffs)
        ra = np.argsort(np.argsort(a)).astype(np.float64)
        rb = np.argsort(np.argsort(b)).astype(np.float64)
        return float(np.corrcoef(ra, rb)[0, 1])

    ce_seeds = delta_by_arm["plain_ce_all4_norm054_matched"]
    ce_mean = np.mean(ce_seeds, axis=0)
    for tag, vec_seeds in [
        ("true_vs_ce_norm054", delta_by_arm["pure_jpl_all4_mega_4d"]),
        ("shuf_vs_ce_norm054", delta_by_arm["pure_shuf_all4_mega_4d"]),
        ("true_minus_shuf_vs_ce_norm054", [t - s for t, s in zip(delta_by_arm["pure_jpl_all4_mega_4d"], delta_by_arm["pure_shuf_all4_mega_4d"])]),
    ]:
        v_mean = np.mean(vec_seeds, axis=0)
        seed_rs = [float(np.corrcoef(v, c)[0, 1]) for v, c in zip(vec_seeds, ce_seeds)]
        out["plain_ce_correlations"][tag] = {
            "pearson_r_5seed_mean_vec": round(float(np.corrcoef(v_mean, ce_mean)[0, 1]), 5),
            "spearman_rho_5seed_mean_vec": round(rank_corr(v_mean, ce_mean), 5),
            "per_seed_pearson_r": sample_stats(seed_rs),
        }
    return out


def main():
    t0 = time.time()
    paths = ev.default_paths()
    dev = torch.device("cuda")
    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.float32).to(dev)
    model.eval()

    d_c = dict(np.load(EXP258_DIR / "targets_qwen600m_code_lattice_30_50_70.npz", allow_pickle=True))
    d_m_eval = dict(np.load(CACHE / "targets_myth_epic_31b_gpa_gcca.npz", allow_pickle=True))
    d_all4 = dict(np.load(CACHE / "targets_all4_myth_bible_torah_logic_5fam_gcca_gpa.npz", allow_pickle=True))
    aux = dict(np.load(CACHE / "all4_phase_a_isolation_aux.npz", allow_pickle=True))
    sets = load_all_5_sets(tok, base258.EXP257_DATA, paths["plato_dir"], d_c, d_m_eval)
    myth_views = build_held_myth_views(tok, sets["held_myth"][0], d_m_eval)
    view_names = [vn for vn, _, _ in myth_views["views"]] + [sn for sn in sets if sn != "held_myth"]

    # 1. Train & save unmerged adapters + per-arm train diagnostics (pre-warm MLP cos/r2 + step 0/60 loss)
    arms_s1 = ("pure_jpl_all4_mega_4d", "pure_shuf_all4_mega_4d", "plain_ce_all4_wt2_matched", "plain_ce_all4_norm054_matched")
    fros = {a: [] for a in arms_s1}
    steps_used = {a: [] for a in arms_s1}
    train_diags = {a: [] for a in arms_s1}
    n_code_tr = len(d_c["tr_ids_off"]) - 1
    for sd in SEEDS:
        # True
        p_t, dp_t = ADAPTER_DIR / f"pure_jpl_all4_mega_4d_s{sd}.pt", ADAPTER_DIR / f"pure_jpl_all4_mega_4d_s{sd}_diag.json"
        if p_t.exists() and dp_t.exists():
            st_t = torch.load(p_t, map_location="cpu", weights_only=True)
            fro_t = adapter_fro(st_t); stp_t = 60; td_t = json.loads(dp_t.read_text())
        else:
            st_t, fro_t, stp_t, td_t, dt = train_phase_a_and_save(model, tok, d_all4, sd, shuffle_geo=False, n_code_tr=n_code_tr)
            torch.save(st_t, p_t); dp_t.write_text(json.dumps(td_t, indent=2))
        fros["pure_jpl_all4_mega_4d"].append(fro_t); steps_used["pure_jpl_all4_mega_4d"].append(stp_t); train_diags["pure_jpl_all4_mega_4d"].append({"seed": sd, **td_t})
        del st_t

        # Shuf
        p_s, dp_s = ADAPTER_DIR / f"pure_shuf_all4_mega_4d_s{sd}.pt", ADAPTER_DIR / f"pure_shuf_all4_mega_4d_s{sd}_diag.json"
        if p_s.exists() and dp_s.exists():
            st_s = torch.load(p_s, map_location="cpu", weights_only=True)
            fro_s = adapter_fro(st_s); stp_s = 60; td_s = json.loads(dp_s.read_text())
        else:
            st_s, fro_s, stp_s, td_s, dt = train_phase_a_and_save(model, tok, d_all4, sd, shuffle_geo=True, n_code_tr=n_code_tr)
            torch.save(st_s, p_s); dp_s.write_text(json.dumps(td_s, indent=2))
        fros["pure_shuf_all4_mega_4d"].append(fro_s); steps_used["pure_shuf_all4_mega_4d"].append(stp_s); train_diags["pure_shuf_all4_mega_4d"].append({"seed": sd, **td_s})
        del st_s

        # Plain CE wt2-matched (step 8) & norm-matched (exact fro_t)
        for aname, mode, tgt_f in (("plain_ce_all4_wt2_matched", "wt2_matched", 0.0), ("plain_ce_all4_norm054_matched", "norm_matched", fro_t)):
            p_c, dp_c = ADAPTER_DIR / f"{aname}_s{sd}.pt", ADAPTER_DIR / f"{aname}_s{sd}_diag.json"
            if p_c.exists() and dp_c.exists():
                st_c = torch.load(p_c, map_location="cpu", weights_only=True)
                fro_c = adapter_fro(st_c); td_c = json.loads(dp_c.read_text()); stp_c = td_c.get("hit_step", -1)
            else:
                st_c, fro_c, stp_c, td_c, dt = train_dose_ce_and_save(model, d_all4, pad_id, dev, sd, mode, tgt_f)
                torch.save(st_c, p_c); dp_c.write_text(json.dumps(td_c, indent=2))
            fros[aname].append(fro_c); steps_used[aname].append(stp_c); train_diags[aname].append({"seed": sd, **td_c})
            del st_c
        print(
            f"[S1:TRAIN s={sd}] fro true={fro_t} (pw_cos={td_t['prewarm_mlp_fit']['mean_cos']:.3f} L0={td_t['loss_step0']:.4f}->L60={td_t['loss_step60']:.4f}) | "
            f"shuf={fro_s} (pw_cos={td_s['prewarm_mlp_fit']['mean_cos']:.3f} L0={td_s['loss_step0']:.4f}->L60={td_s['loss_step60']:.4f})",
            flush=True,
        )

    # 2. Capture unwrapped base logits on 1 batch for fail-fast toggle guard, then attach wrappers ONCE!
    guard_tuple = capture_unwrapped_guard_logits(model, sets["held_myth"][0], pad_id, dev)
    wrappers = attach_lora_wrappers(model, rank=16)
    dummy_scales = {tag: 1.0 for tag, _, _, _, _ in wrappers}
    toggle_guard_res = None

    try:
        # 2a. Base evaluation across all 13 views + base per-token logp on held_myth & code_eval
        base_all = eval_all_views_multi_configs_fp32(
            model, wrappers, dummy_scales, sets, myth_views, pad_id, dev, [("base", lambda li: 0.0)], batch_size=8, need_kl=False
        )
        base_res = {vn: base_all[vn]["base"] for vn in view_names}
        for vn in view_names:
            r = base_res[vn]
            print(f"[S1:BASE {vn:30s}] T1={r['nll_T1']:.6f} cv2={r['cv2_nll']:.6f} T={r['cv2_T']} tok={r['n_tokens']}", flush=True)
        assert abs(base_res["wikitext2"]["nll_T1"] - 3.291073) < 2e-4
        assert abs(base_res["code_eval"]["nll_T1"] - 1.235318) < 2e-4
        assert abs(base_res["held_myth"]["nll_T1"] - 3.765457) < 2e-4

        base_tok_lp = {}
        for _, _, _, _, w in wrappers:
            w.enabled = False
        for sn in ("held_myth", "code_eval"):
            sq, gr = sets[sn]
            base_tok_lp[sn] = collect_per_token_logp_scaled(model, sq, gr, base_res[sn]["cv2_T"], pad_id, dev, batch_size=8)

        # 2b. Full arm evals + Dose curves (true & shuf) + Group ablations (true) + Per-token deltas across ALL 13 views!
        arm_runs = {a: {vn: [] for vn in view_names} for a in arms_s1}
        dose_runs = {a: {vn: [] for vn in view_names} for a in ("pure_jpl_all4_mega_4d", "pure_shuf_all4_mega_4d")}
        grp_configs = []
        for gname, lo_l, hi_l in BLOCK_GROUPS:
            grp_configs.append((f"zero_{gname}", lambda li, lo=lo_l, hi=hi_l: 0.0 if lo <= li <= hi else 1.0))
            grp_configs.append((f"only_{gname}", lambda li, lo=lo_l, hi=hi_l: 1.0 if lo <= li <= hi else 0.0))
        grp_runs = {cname: {vn: [] for vn in view_names} for cname, _ in grp_configs}
        grp_fros = {gname: [] for gname, _, _ in BLOCK_GROUPS}
        tok_deltas = {sn: {a: [] for a in ("pure_jpl_all4_mega_4d", "pure_shuf_all4_mega_4d", "plain_ce_all4_norm054_matched")} for sn in ("held_myth", "code_eval")}

        dose_cfgs = [(f"a{a}", lambda li, alpha=a: alpha) for a in DOSE_ALPHAS]

        for sd in SEEDS:
            for a in arms_s1:
                st = torch.load(ADAPTER_DIR / f"{a}_s{sd}.pt", map_location="cpu", weights_only=True)
                b_scales = load_adapter_into_wrappers(wrappers, st, dev)
                if toggle_guard_res is None:
                    toggle_guard_res = verify_lora_toggle_guard(model, wrappers, b_scales, guard_tuple, dev, label=f"S1:{a}_s{sd}")
                if a in ("pure_jpl_all4_mega_4d", "pure_shuf_all4_mega_4d"):
                    all_dc = eval_all_views_multi_configs_fp32(
                        model, wrappers, b_scales, sets, myth_views, pad_id, dev, dose_cfgs, batch_size=4, need_kl=True
                    )
                    for vn in view_names:
                        dose_runs[a][vn].append({"seed": sd, "by_alpha": all_dc[vn]})
                        arm_runs[a][vn].append({"seed": sd, **all_dc[vn]["a1.0"]})
                    print(
                        f"[S1:DOSE {a} s={sd}] myth={arm_runs[a]['held_myth'][-1]['cv2_nll']:.5f} "
                        f"ody={arm_runs[a]['held_myth_odyssey'][-1]['cv2_nll']:.5f} "
                        f"pha={arm_runs[a]['held_myth_phantastes'][-1]['cv2_nll']:.5f} "
                        f"nmask={arm_runs[a]['held_myth_name_masked'][-1]['cv2_nll']:.5f} "
                        f"nat={arm_runs[a]['modern_natural_prose'][-1]['cv2_nll']:.5f} "
                        f"bn={arm_runs[a]['brand_new_unfamiliar'][-1]['cv2_nll']:.5f}",
                        flush=True,
                    )
                    if a == "pure_jpl_all4_mega_4d":
                        for gname, lo_l, hi_l in BLOCK_GROUPS:
                            grp_fros[gname].append(adapter_fro(st, lambda li, lo=lo_l, hi=hi_l: lo <= li <= hi))
                        all_gr = eval_all_views_multi_configs_fp32(
                            model, wrappers, b_scales, sets, myth_views, pad_id, dev, grp_configs, batch_size=8, need_kl=False
                        )
                        for vn in view_names:
                            for cname, _ in grp_configs:
                                grp_runs[cname][vn].append({"seed": sd, **all_gr[vn][cname]})
                        print(f"[S1:GRPS true s={sd}] myth only(G1..G5)=" + "/".join(f"{grp_runs[f'only_{g}']['held_myth'][-1]['cv2_nll']:.5f}" for g, _, _ in BLOCK_GROUPS), flush=True)
                else:
                    all_r = eval_all_views_multi_configs_fp32(
                        model, wrappers, b_scales, sets, myth_views, pad_id, dev, [("full", lambda li: 1.0)], batch_size=4, need_kl=True
                    )
                    for vn in view_names:
                        arm_runs[a][vn].append({"seed": sd, **all_r[vn]["full"]})
                    print(
                        f"[S1:ARM  {a} s={sd}] myth={arm_runs[a]['held_myth'][-1]['cv2_nll']:.5f} "
                        f"ody={arm_runs[a]['held_myth_odyssey'][-1]['cv2_nll']:.5f} "
                        f"pha={arm_runs[a]['held_myth_phantastes'][-1]['cv2_nll']:.5f} "
                        f"nmask={arm_runs[a]['held_myth_name_masked'][-1]['cv2_nll']:.5f} "
                        f"code={arm_runs[a]['code_eval'][-1]['cv2_nll']:.5f}",
                        flush=True,
                    )

                # Per-token scaled logp deltas for true, shuf, and plain_ce_norm054
                if a in ("pure_jpl_all4_mega_4d", "pure_shuf_all4_mega_4d", "plain_ce_all4_norm054_matched"):
                    for tag, _, _, _, w in wrappers:
                        w.scale = b_scales[tag]; w.enabled = True
                    for sn in ("held_myth", "code_eval"):
                        sq, gr = sets[sn]
                        lp_a = collect_per_token_logp_scaled(model, sq, gr, arm_runs[a][sn][-1]["cv2_T"], pad_id, dev, batch_size=8)
                        tok_deltas[sn][a].append(lp_a - base_tok_lp[sn])
                del st
    finally:
        detach_lora_wrappers(wrappers)
        del wrappers; gc.collect(); torch.cuda.empty_cache()

    # 3. Assemble unified Stage 1 tables across ALL 13 views!
    main_table = {}
    for sn in view_names:
        bs = base_res[sn]
        tr_rs = arm_runs["pure_jpl_all4_mega_4d"][sn]
        sh_rs = arm_runs["pure_shuf_all4_mega_4d"][sn]
        by_arm = {}
        for a in arms_s1:
            rs = arm_runs[a][sn]
            by_arm[a] = {
                "fro": sample_stats(fros[a]),
                "token_kl_from_base": sample_stats([r["token_kl_from_base"] for r in rs]),
                "nll_T1": sample_stats([r["nll_T1"] for r in rs]),
                "cv2_nll": sample_stats([r["cv2_nll"] for r in rs]),
                "mean_T": round(float(np.mean([0.5 * (r["cv2_T"][0] + r["cv2_T"][1]) for r in rs])), 4),
                "delta_from_base_raw": {
                    "seed_ci": sample_stats([r["nll_T1"] - bs["nll_T1"] for r in rs]),
                    "item_ci": item_boot_nll([r["item_raw_sum"] for r in rs], bs["item_raw_sum"], bs["item_tok"]),
                },
                "delta_from_base_cv2": {
                    "seed_ci": sample_stats([r["cv2_nll"] - bs["cv2_nll"] for r in rs]),
                    "item_ci": item_boot_nll([r["item_cv2_sum"] for r in rs], bs["item_cv2_sum"], bs["item_tok"]),
                },
                "delta_from_shuf_cv2": {
                    "seed_ci": sample_stats([r["cv2_nll"] - s["cv2_nll"] for r, s in zip(rs, sh_rs)]),
                    "item_ci": item_boot_nll([r["item_cv2_sum"] for r in rs], [s["item_cv2_sum"] for s in sh_rs], bs["item_tok"]),
                },
                "recovery_ratio_cv2": recovery_ratio_boot(
                    [r["item_cv2_sum"] for r in rs], [t["item_cv2_sum"] for t in tr_rs], bs["item_cv2_sum"]
                ),
            }
        main_table[sn] = {
            "base": {k: v for k, v in bs.items() if not k.startswith("item_")},
            "by_arm": by_arm,
            "true_minus_shuf_raw": {
                "seed_ci": sample_stats([t["nll_T1"] - s["nll_T1"] for t, s in zip(tr_rs, sh_rs)]),
                "item_ci": item_boot_nll([t["item_raw_sum"] for t in tr_rs], [s["item_raw_sum"] for s in sh_rs], bs["item_tok"]),
            },
        }

    # 3b. Dose curves + matched-KL and matched-Frobenius-norm comparisons across ALL 13 views!
    dose_tables = {}
    for sn in view_names:
        bs_r, bs_c = base_res[sn]["nll_T1"], base_res[sn]["cv2_nll"]
        by_arm_d = {}
        for a in ("pure_jpl_all4_mega_4d", "pure_shuf_all4_mega_4d"):
            by_arm_d[a] = {}
            for alpha in DOSE_ALPHAS:
                ak = f"a{alpha}"
                rs = [r["by_alpha"][ak] for r in dose_runs[a][sn]]
                by_arm_d[a][ak] = {
                    "alpha": float(alpha),
                    "fro": sample_stats([alpha * f for f in fros[a]]),
                    "token_kl_from_base": sample_stats([x["token_kl_from_base"] for x in rs]),
                    "nll_T1": sample_stats([x["nll_T1"] for x in rs]),
                    "cv2_nll": sample_stats([x["cv2_nll"] for x in rs]),
                    "delta_base_raw": sample_stats([x["nll_T1"] - bs_r for x in rs]),
                    "delta_base_cv2": sample_stats([x["cv2_nll"] - bs_c for x in rs]),
                }
        kl_match_s, fro_match_s = [], []
        d_kl_raw, d_kl_cv2, d_fro_raw, d_fro_cv2 = [], [], [], []
        d_fro037_raw, d_fro037_cv2 = [], []
        for si in range(len(SEEDS)):
            tr_a = dose_runs["pure_jpl_all4_mega_4d"][sn][si]["by_alpha"]
            sh_a = dose_runs["pure_shuf_all4_mega_4d"][sn][si]["by_alpha"]
            kt = [0.0] + [tr_a[f"a{a}"]["token_kl_from_base"] for a in DOSE_ALPHAS]
            ks = [0.0] + [sh_a[f"a{a}"]["token_kl_from_base"] for a in DOSE_ALPHAS]
            ft = [0.0] + [a * fros["pure_jpl_all4_mega_4d"][si] for a in DOSE_ALPHAS]
            fs = [0.0] + [a * fros["pure_shuf_all4_mega_4d"][si] for a in DOSE_ALPHAS]
            rt = [bs_r] + [tr_a[f"a{a}"]["nll_T1"] for a in DOSE_ALPHAS]
            rs_v = [bs_r] + [sh_a[f"a{a}"]["nll_T1"] for a in DOSE_ALPHAS]
            ct = [bs_c] + [tr_a[f"a{a}"]["cv2_nll"] for a in DOSE_ALPHAS]
            cs = [bs_c] + [sh_a[f"a{a}"]["cv2_nll"] for a in DOSE_ALPHAS]

            kl_m = min(max(kt), max(ks))
            fro_m = min(max(ft), max(fs))
            fro_s1 = fros["pure_shuf_all4_mega_4d"][si]
            kl_match_s.append(kl_m); fro_match_s.append(fro_m)
            d_kl_raw.append(interp_curve_at_x(kt, rt, kl_m) - interp_curve_at_x(ks, rs_v, kl_m))
            d_kl_cv2.append(interp_curve_at_x(kt, ct, kl_m) - interp_curve_at_x(ks, cs, kl_m))
            d_fro_raw.append(interp_curve_at_x(ft, rt, fro_m) - interp_curve_at_x(fs, rs_v, fro_m))
            d_fro_cv2.append(interp_curve_at_x(ft, ct, fro_m) - interp_curve_at_x(fs, cs, fro_m))
            d_fro037_raw.append(interp_curve_at_x(ft, rt, fro_s1) - interp_curve_at_x(fs, rs_v, fro_s1))
            d_fro037_cv2.append(interp_curve_at_x(ft, ct, fro_s1) - interp_curve_at_x(fs, cs, fro_s1))

        dose_tables[sn] = {
            "by_arm_alpha": by_arm_d,
            "matched_token_kl_true_minus_shuf": {
                "mean_shared_kl": round(float(np.mean(kl_match_s)), 6),
                "raw_T1": sample_stats(d_kl_raw),
                "cv2_scaled": sample_stats(d_kl_cv2),
            },
            "matched_fro_max_shared_true_minus_shuf": {
                "mean_shared_fro": round(float(np.mean(fro_match_s)), 5),
                "raw_T1": sample_stats(d_fro_raw),
                "cv2_scaled": sample_stats(d_fro_cv2),
            },
            "matched_fro_at_shuf1_true_minus_shuf": {
                "mean_shuf1_fro": round(float(np.mean(fros["pure_shuf_all4_mega_4d"])), 5),
                "raw_T1": sample_stats(d_fro037_raw),
                "cv2_scaled": sample_stats(d_fro037_cv2),
            },
        }

    # 3c. Adapter-group ablations table across ALL 13 views!
    grp_table = {"group_fros": {g: sample_stats(grp_fros[g]) for g, _, _ in BLOCK_GROUPS}, "by_set": {}}
    for sn in view_names:
        bs = base_res[sn]
        tr_rs = arm_runs["pure_jpl_all4_mega_4d"][sn]
        grp_table["by_set"][sn] = {}
        for cname, _ in grp_configs:
            rs = grp_runs[cname][sn]
            grp_table["by_set"][sn][cname] = {
                "nll_T1": sample_stats([r["nll_T1"] for r in rs]),
                "cv2_nll": sample_stats([r["cv2_nll"] for r in rs]),
                "delta_from_base_cv2": sample_stats([r["cv2_nll"] - bs["cv2_nll"] for r in rs]),
                "delta_from_full_true_cv2": sample_stats([r["cv2_nll"] - t["cv2_nll"] for r, t in zip(rs, tr_rs)]),
                "recovery_ratio_cv2": recovery_ratio_boot([r["item_cv2_sum"] for r in rs], [t["item_cv2_sum"] for t in tr_rs], bs["item_cv2_sum"]),
            }

    # 3d. Token breakdowns + Plain-CE correlation on held_myth and code_eval
    token_analysis = {}
    for sn in ("held_myth", "code_eval"):
        sq, gr = sets[sn]
        meta = build_token_metadata(tok, sq, gr, aux["gen_tok_counts"], aux["canon_tok_counts"])
        token_analysis[sn] = analyze_token_deltas(meta, tok_deltas[sn])
        ta = token_analysis[sn]
        print(
            f"[S1:TOK {sn:10s}] true tok_id_share={ta['by_arm']['pure_jpl_all4_mega_4d']['token_identity_cv2']['share_of_mean_gain_explained']} "
            f"(r={ta['by_arm']['pure_jpl_all4_mega_4d']['token_identity_cv2']['pearson_r']}) | "
            f"corr(true,ce_norm054)={ta['plain_ce_correlations']['true_vs_ce_norm054']['pearson_r_5seed_mean_vec']} "
            f"rho={ta['plain_ce_correlations']['true_vs_ce_norm054']['spearman_rho_5seed_mean_vec']}",
            flush=True,
        )

    # 3e. Load CPU leak audit if synced in CACHE
    leak_p = CACHE / "phase_a_stage1_leak_audit.json"
    leak_audit = json.loads(leak_p.read_text()) if leak_p.exists() else {"status": "missing_in_cache"}

    # Save ref cache (item sums for base, true, shuf across ALL 13 views) for Stage 2 Tier 1!
    ref_cache = {
        "seeds": SEEDS,
        "view_names": view_names,
        "fros_true": fros["pure_jpl_all4_mega_4d"],
        "fros_shuf": fros["pure_shuf_all4_mega_4d"],
        "base": base_res,
        "true": arm_runs["pure_jpl_all4_mega_4d"],
        "shuf": arm_runs["pure_shuf_all4_mega_4d"],
    }
    (OUT_DIR / "stage1_ref_cache.json").write_text(json.dumps(ref_cache))

    # Summarize per-arm training diagnostics (pre-warm MLP cos/r2 + step 0 / step 60 / final loss)
    train_diag_summary = {}
    for a in arms_s1:
        ds = train_diags[a]
        entry = {
            "loss_step0": sample_stats([d["loss_step0"] for d in ds if d.get("loss_step0") is not None]),
            "loss_final": sample_stats([d["loss_final"] for d in ds if d.get("loss_final") is not None]),
            "per_seed": ds,
        }
        if "prewarm_mlp_fit" in ds[0]:
            entry["prewarm_mlp_cos"] = sample_stats([d["prewarm_mlp_fit"]["mean_cos"] for d in ds])
            entry["prewarm_mlp_r2_unit"] = sample_stats([d["prewarm_mlp_fit"]["mean_r2_unit"] for d in ds])
            entry["prewarm_mlp_r2_raw"] = sample_stats([d["prewarm_mlp_fit"]["mean_r2_raw"] for d in ds])
            entry["loss_step60"] = sample_stats([d["loss_step60"] for d in ds if d.get("loss_step60") is not None])
        train_diag_summary[a] = entry

    report = {
        "stage": "phase_a_isolation_stage1",
        "stage1_module_sha256": stage1_module_sha256(),
        "toggle_guard": toggle_guard_res,
        "evaluator_sha256": ev.evaluator_sha256(),
        "seeds": SEEDS,
        "text_sets_and_views": view_names,
        "train_diagnostics_by_arm": train_diag_summary,
        "main_table_by_set": main_table,
        "dose_curves_and_matched_comparisons": dose_tables,
        "adapter_group_ablations": grp_table,
        "token_breakdowns_and_plain_ce_corr": token_analysis,
        "leak_audit": leak_audit,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    out_p = OUT_DIR / "phase_a_isolation_stage1_report.json"
    out_p.write_text(json.dumps(report, indent=2))
    print(f"[STAGE 1] ALL DONE in {time.time()-t0:.1f}s! Saved {out_p}", flush=True)


if __name__ == "__main__":
    main()
