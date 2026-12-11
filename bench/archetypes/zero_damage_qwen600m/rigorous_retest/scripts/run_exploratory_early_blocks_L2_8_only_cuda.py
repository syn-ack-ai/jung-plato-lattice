"""Exploratory Trained Early-Blocks Arms (Blocks 2..8 Only, Reads at 22% & 30% Only + Block-Matched Plain CE).

STATUS: EXPLORATORY_UNREGISTERED (moved from POSTPONE to FIRST item AFTER the Tier 1 review per
        2026-11-29T11:15-08:00 referee queue amendment; HARD STOP after S, C, R, G, and Tier 1 stays in force).
Committed BEFORE running.

Motivation:
  Stage 1's post hoc group-switching ablation showed `only_G1_L2_8` beat all-on on `held_myth`,
  `brand_new_unfamiliar`, and `wikitext2` while staying level on `code_eval`, and `only_G3`/`only_G4`
  were neutral or harmful. Because switching off trained late blocks post hoc is NOT a trained arm,
  this script trains adapters strictly on blocks 2..8 only with reads strictly at 22% (block 6) and
  30% (block 8), alongside a block-matched plain-CE control on blocks 2..8 only at matched Frobenius norm.

Arms (5 paired seeds 101..105, exact FP32, unmerged adapters saved, verify_lora_toggle_guard on every load):
  1. `early_L2_8_pure_jpl_22_30`:
       rank-16 `o_proj + down_proj` LoRA on blocks 2..8 ONLY (7 blocks; blocks 9..27 untouched),
       All-4 5-family GCCA alignment reads strictly at 22% (block 6) and 30% (block 8),
       identical Stage 1 60-step AdamW schedule (`lr=1.5e-4`, `jpl_w=0.40`, 250-step MLP prewarm).
  2. `early_L2_8_pure_shuf_22_30`:
       identical blocks 2..8 adapters and 22%/30% reads with passage-shuffled targets (`shuffle_geo=True`).
  3. `early_L2_8_plain_ce_norm_matched`:
       plain next-token CE on identical `d_all4` passages with rank-16 `o_proj + down_proj` LoRA
       on blocks 2..8 ONLY, stopped per seed at the exact Frobenius norm of `early_L2_8_pure_jpl_22_30`.

Evaluations (all 13 Stage 1 views, FP32, `cv2` & `raw` NLL, token KL, dose curves `a in {0.25..1.25}`):
  - Paired contrasts vs. Stage 1 all-blocks `pure_jpl_all4_mega_4d` (paired by seed 101..105, 5-seed t-CI
    and 10k item-bootstrap CI).
  - Paired contrasts vs. `early_L2_8_pure_shuf_22_30` (both at `a=1.0` AND at matched Frobenius norm
    and matched token KL from dose curves).
  - Paired contrasts vs. block-matched `early_L2_8_plain_ce_norm_matched` (reported either way!).

Locked Decision Rule (committed pre-run):
  - The trained early-only arm (`early_L2_8_pure_jpl_22_30`) counts as BETTER than the all-blocks arm iff:
      (1) it beats Stage 1 `pure_jpl_all4_mega_4d` on `held_myth` (paired by seed, 95% CI excluding 0), AND
      (2) it beats Stage 1 `pure_jpl_all4_mega_4d` on `brand_new_unfamiliar` (paired by seed, 95% CI excluding 0), AND
      (3) `wikitext2` is NOT worse (paired difference `<= 0` or 95% CI not strictly `> 0`).
  - Report against block-matched `early_L2_8_plain_ce_norm_matched` either way.
  - Report all nulls in full.
"""
import argparse
import gc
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

ROOT = Path(__file__).resolve().parent
CACHE = ROOT / "cache"
OUT_DIR = ROOT / "results_phase_a_isolation"
ADAPTER_DIR = OUT_DIR / "adapters_early_L2_8"
EXP258_DIR = ROOT.parent / "exp258_code_lattice"
EXP257_DIR = ROOT.parent / "exp257_rigorous"
for p in (str(ROOT), str(EXP258_DIR), str(EXP257_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

import eval_rigorous as ev  # noqa: E402
import pillar2_grpo_transition_mlp as p2  # noqa: E402
import run_dev_code_cuda as base258  # noqa: E402
import run_phase_a_isolation_stage1_cuda as s1  # noqa: E402
import stage4_all4_depth_grid_cuda as s4d  # noqa: E402

SEEDS = s1.SEEDS
ACTIVE_LAYERS_L2_8 = list(range(2, 9))  # blocks 2..8 ONLY (7 blocks)
EARLY_DEPTHS = (22, 30)                 # 22% = block 6, 30% = block 8


def attach_lora_wrappers_l2_8(model, rank: int = 16):
    """Attach rank-16 o_proj + down_proj ToggleLoRALinear adapters ONLY on blocks 2..8."""
    wrappers = []
    for li in ACTIVE_LAYERS_L2_8:
        layer = model.model.layers[li]
        for mname, parent, attr in (("o_proj", layer.self_attn, "o_proj"), ("down_proj", layer.mlp, "down_proj")):
            w = p2.ToggleLoRALinear(getattr(parent, attr), r=rank, alpha=float(rank))
            setattr(parent, attr, w)
            wrappers.append((f"L{li}.{mname}", li, parent, attr, w))
    return wrappers


def train_early_l2_8_jpl(
    model, tok, d_jpl: dict, jpl_tgts_22_30: dict, seed: int, shuffle_geo: bool = False,
    steps: int = 60, n_code_tr: int = 1596,
):
    """Exact Stage 1 Phase A pure-alignment recipe restricted to blocks 2..8 and reads at 22%/30% only."""
    t0 = time.time()
    torch.manual_seed(seed); np.random.seed(seed); random.seed(seed)
    dev = next(model.parameters()).device
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    lr, rank, jpl_w = 1.5e-4, 16, 0.40
    if 22 not in s4d.LAYERS_4D:
        s4d.LAYERS_4D[22] = 6  # exact round(0.22 * 27) = block 6 of 28

    for prm in model.parameters():
        prm.requires_grad_(False)
    wrappers_raw, train_params = [], []
    for li in ACTIVE_LAYERS_L2_8:
        layer = model.model.layers[li]
        for mname, parent, attr in (("o_proj", layer.self_attn, "o_proj"), ("down_proj", layer.mlp, "down_proj")):
            w = p2.ToggleLoRALinear(getattr(parent, attr), r=rank, alpha=float(rank))
            setattr(parent, attr, w)
            wrappers_raw.append((f"L{li}.{mname}", parent, attr, w))
            train_params.extend([w.lora_A, w.lora_B])

    jpl_tgts, jpl_mlps = {}, {}
    for dep in EARLY_DEPTHS:
        am = jpl_tgts_22_30[dep].astype(np.float32).copy()
        am = (am - am.mean(0, keepdims=True)) / (am.std(0, keepdims=True) + 1e-6)
        if shuffle_geo:
            am = am[np.random.default_rng(seed + dep + 500).permutation(len(am))]
        jpl_tgts[dep] = am
        mm = p2.DiscardableTransitionMLP(d_in=1024, d_hid=512, d_out=am.shape[1]).to(dev)
        jpl_mlps[dep] = mm
        train_params.extend(list(mm.parameters()))

    s4d.prewarm_mlps_depths(model, wrappers_raw, d_jpl, jpl_tgts, jpl_mlps, EARLY_DEPTHS, pad_id, dev, seed + 888)
    prewarm_fit = s1.eval_prewarm_mlp_fit(model, wrappers_raw, d_jpl, jpl_tgts, jpl_mlps, EARLY_DEPTHS, pad_id, dev)

    opt = torch.optim.AdamW(train_params, lr=lr, weight_decay=0.01, betas=(0.9, 0.95))
    rng = np.random.default_rng(seed)
    _ = rng.permutation(0)
    _ = rng.permutation(n_code_tr)
    j_perm = rng.permutation(len(d_jpl["tr_ids_off"]) - 1); j_cur = 0
    loss_step0, loss_final = None, None
    try:
        for step in range(steps):
            frac = step / max(1, steps - 1)
            lr_mul = min(1.0, (step + 1) / 8.0) * (0.15 + 0.85 * 0.5 * (1.0 + math.cos(math.pi * frac)))
            opt.param_groups[0]["lr"] = lr * lr_mul
            opt.zero_grad(set_to_none=True)
            j_perm, j_cur, lval = s1.geo_step_with_loss(
                model, d_jpl, jpl_tgts, jpl_mlps, EARLY_DEPTHS, j_perm, j_cur, rng, pad_id, dev, weight=jpl_w
            )
            if step == 0:
                loss_step0 = round(lval, 6)
            loss_final = round(lval, 6)
            torch.nn.utils.clip_grad_norm_(train_params, 1.0)
            opt.step()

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
        diag = {
            "active_layers": ACTIVE_LAYERS_L2_8,
            "active_depths": list(EARLY_DEPTHS),
            "shuffle_geo": bool(shuffle_geo),
            "steps": steps,
            "prewarm_mlp_fit": prewarm_fit,
            "loss_step0": loss_step0,
            "loss_final": loss_final,
        }
        return state, round(math.sqrt(fro_sq), 5), steps, diag, round(time.time() - t0, 2)
    except Exception:
        for _, parent, attr, w in wrappers_raw:
            setattr(parent, attr, w.base)
        raise
    finally:
        del wrappers_raw, jpl_mlps, opt; gc.collect(); torch.cuda.empty_cache()


def train_early_l2_8_plain_ce(model, d_all4: dict, pad_id: int, dev, seed: int, target_fro: float, max_steps: int = 240):
    """Plain CE on identical d_all4 passages with rank-16 o_proj + down_proj LoRA on blocks 2..8 ONLY,
    stopped at exact per-seed Frobenius norm `target_fro`."""
    t0 = time.time()
    torch.manual_seed(seed); np.random.seed(seed); random.seed(seed)
    for prm in model.parameters():
        prm.requires_grad_(False)
    wrappers_raw, train_params = [], []
    for li in ACTIVE_LAYERS_L2_8:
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
    hit_step = max_steps
    try:
        for step in range(max_steps):
            frac = min(1.0, step / 59.0)
            lr_mul = min(1.0, (step + 1) / 8.0) * (0.15 + 0.85 * 0.5 * (1.0 + math.cos(math.pi * frac))) if step < 60 else 0.50
            opt.param_groups[0]["lr"] = 1.5e-4 * lr_mul
            opt.zero_grad(set_to_none=True)
            batch_ids = []
            while len(batch_ids) < 4:
                if cur >= len(perm):
                    perm, cur = rng.permutation(n_tot), 0
                pi = int(perm[cur]); cur += 1
                s = ids_f[int(ids_o[pi]) : int(ids_o[pi + 1])][:512]
                if len(s) >= 8:
                    batch_ids.append(s)
            ml = max(len(x) for x in batch_ids)
            inp = torch.full((len(batch_ids), ml), pad_id, dtype=torch.long, device=dev)
            att = torch.zeros((len(batch_ids), ml), dtype=torch.long, device=dev)
            lbl = torch.full((len(batch_ids), ml), -100, dtype=torch.long, device=dev)
            for bi, s in enumerate(batch_ids):
                t = torch.tensor(s, dtype=torch.long, device=dev)
                inp[bi, : len(s)] = t; att[bi, : len(s)] = 1; lbl[bi, : len(s)] = t
            loss = model(input_ids=inp, attention_mask=att, labels=lbl, use_cache=False).loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(train_params, 1.0)
            opt.step()
            del inp, att, lbl, loss

            fro_now = math.sqrt(sum(
                float(torch.linalg.matrix_norm(((w.lora_B @ w.lora_A) * w.scale).detach().float()).item() ** 2)
                for _, _, _, w in wrappers_raw
            ))
            if fro_now >= target_fro:
                fix = target_fro / max(1e-12, fro_now)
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
        return state, round(math.sqrt(fro_sq), 5), hit_step, {"active_layers": ACTIVE_LAYERS_L2_8, "target_fro": target_fro, "hit_step": hit_step}, round(time.time() - t0, 2)
    except Exception:
        for _, parent, attr, w in wrappers_raw:
            setattr(parent, attr, w.base)
        raise
    finally:
        del wrappers_raw, opt; gc.collect(); torch.cuda.empty_cache()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage1-report", type=Path, default=OUT_DIR / "phase_a_isolation_stage1_report.json")
    ap.add_argument("--depth22-npz", type=Path, default=CACHE / "all4_depth22_targets.npz")
    ap.add_argument("--out-json", type=Path, default=OUT_DIR / "exploratory_early_blocks_L2_8_only_report.json")
    ap.add_argument("--allow-run-after-tier1-review", action="store_true",
                    help="Explicitly confirm Tier 1 review stop is complete before running!")
    args = ap.parse_args()

    if not args.allow_run_after_tier1_review:
        raise RuntimeError(
            "QUEUE GATE: Trained early-blocks (L2..8-only) arms are queued as the FIRST item AFTER "
            "the S+C+R+G+Tier-1 review stop. Pass --allow-run-after-tier1-review once that review is complete."
        )

    t0 = time.time()
    assert args.stage1_report.exists(), f"Missing Stage 1 report: {args.stage1_report}"
    assert args.depth22_npz.exists(), f"Missing 22%-depth All-4 targets: {args.depth22_npz}"
    s1_rep = json.loads(args.stage1_report.read_text())
    ADAPTER_DIR.mkdir(parents=True, exist_ok=True)

    dev = torch.device("cuda")
    tok = AutoTokenizer.from_pretrained(s1.MODEL_ID)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    model = AutoModelForCausalLM.from_pretrained(s1.MODEL_ID, dtype=torch.float32).to(dev)
    model.eval()

    d_c = dict(np.load(EXP258_DIR / "targets_qwen600m_code_lattice_30_50_70.npz", allow_pickle=True))
    d_m_eval = dict(np.load(CACHE / "targets_myth_epic_31b_gpa_gcca.npz", allow_pickle=True))
    d_all4 = dict(np.load(CACHE / "targets_all4_myth_bible_torah_logic_5fam_gcca_gpa.npz", allow_pickle=True))
    d_22 = dict(np.load(args.depth22_npz, allow_pickle=True))
    n_code_tr = len(d_c["tr_ids_off"]) - 1
    jpl_tgts_22_30 = {
        22: d_22["myth5_gcca_22_tr"].astype(np.float32),
        30: d_all4["myth5_gcca_30_tr"].astype(np.float32),
    }

    paths = ev.resolve_paths(EXP257_DIR)
    sets = s1.load_all_5_sets(tok, base258.EXP257_DATA, paths["plato_dir"], d_c, d_m_eval)
    myth_views = s1.build_held_myth_views(tok, sets["held_myth"][0], d_m_eval)
    guard_t = s1.capture_unwrapped_guard_logits(model, sets["held_myth"][0], pad_id, dev)

    arms = ("early_L2_8_pure_jpl_22_30", "early_L2_8_pure_shuf_22_30", "early_L2_8_plain_ce_norm_matched")
    per_arm_seed_evals = {a: [] for a in arms}
    per_arm_train_diags = {a: [] for a in arms}

    # Base model reference scores (exact FP32, matching Stage 1)
    ws_base = attach_lora_wrappers_l2_8(model, rank=16)
    try:
        base_ev = s1.eval_all_views_multi_configs_fp32(
            model, ws_base, {tag: 0.0 for tag, *_ in ws_base}, sets, myth_views, pad_id, dev,
            [("base", lambda li: 0.0)], need_kl=False,
        )
    finally:
        s1.detach_lora_wrappers(ws_base)

    for sd in SEEDS:
        # 1. early_L2_8_pure_jpl_22_30
        st_jpl, fro_jpl, h_jpl, diag_jpl, dt_jpl = train_early_l2_8_jpl(
            model, tok, d_all4, jpl_tgts_22_30, sd, shuffle_geo=False, n_code_tr=n_code_tr
        )
        torch.save(st_jpl, ADAPTER_DIR / f"early_L2_8_pure_jpl_22_30_s{sd}.pt")
        per_arm_train_diags["early_L2_8_pure_jpl_22_30"].append({"seed": sd, "fro": fro_jpl, "hit_step": h_jpl, "wall_sec": dt_jpl, **diag_jpl})

        # 2. early_L2_8_pure_shuf_22_30
        st_shuf, fro_shuf, h_shuf, diag_shuf, dt_shuf = train_early_l2_8_jpl(
            model, tok, d_all4, jpl_tgts_22_30, sd, shuffle_geo=True, n_code_tr=n_code_tr
        )
        torch.save(st_shuf, ADAPTER_DIR / f"early_L2_8_pure_shuf_22_30_s{sd}.pt")
        per_arm_train_diags["early_L2_8_pure_shuf_22_30"].append({"seed": sd, "fro": fro_shuf, "hit_step": h_shuf, "wall_sec": dt_shuf, **diag_shuf})

        # 3. early_L2_8_plain_ce_norm_matched (exact Frobenius norm match to seed's early_L2_8_pure_jpl_22_30)
        st_ce, fro_ce, h_ce, diag_ce, dt_ce = train_early_l2_8_plain_ce(model, d_all4, pad_id, dev, sd, target_fro=fro_jpl)
        torch.save(st_ce, ADAPTER_DIR / f"early_L2_8_plain_ce_norm_matched_s{sd}.pt")
        per_arm_train_diags["early_L2_8_plain_ce_norm_matched"].append({"seed": sd, "fro": fro_ce, "hit_step": h_ce, "wall_sec": dt_ce, **diag_ce})

        for aname, st in (
            ("early_L2_8_pure_jpl_22_30", st_jpl),
            ("early_L2_8_pure_shuf_22_30", st_shuf),
            ("early_L2_8_plain_ce_norm_matched", st_ce),
        ):
            ws = attach_lora_wrappers_l2_8(model, rank=16)
            try:
                bsc = s1.load_adapter_into_wrappers(ws, st, dev)
                s1.verify_lora_toggle_guard(model, ws, bsc, guard_t, dev, label=f"{aname}_s{sd}")
                cfgs = [("a1.0", lambda li: 1.0)]
                if "plain_ce" not in aname:
                    cfgs = [(f"a{a}", lambda li, _a=a: _a) for a in s1.DOSE_ALPHAS]
                ev_r = s1.eval_all_views_multi_configs_fp32(model, ws, bsc, sets, myth_views, pad_id, dev, cfgs, need_kl=True)
                per_arm_seed_evals[aname].append(ev_r)
            finally:
                s1.detach_lora_wrappers(ws)
            del st
        gc.collect(); torch.cuda.empty_cache()

    # Summarize all 13 views + matched-norm & matched-KL true-vs-shuf + locked decision rule
    all_views = list(s1_rep["text_sets_and_views"])
    summary_by_view = {}
    for vn in all_views:
        b_cv2 = float(base_ev[vn]["base"]["cv2_nll"])
        s1_jpl_vals = s1_rep["main_table_by_set"][vn]["by_arm"]["pure_jpl_all4_mega_4d"]["delta_from_base_cv2"]["seed_ci"]["values"]
        v_rec = {"base_cv2": round(b_cv2, 6), "by_arm": {}}
        arm_d_vals = {}
        for aname in arms:
            vals = [float(per_arm_seed_evals[aname][si][vn]["a1.0"]["cv2_nll"]) - b_cv2 for si in range(len(SEEDS))]
            arm_d_vals[aname] = vals
            v_rec["by_arm"][aname] = {"delta_from_base_cv2": s1.sample_stats(vals)}
        v_rec["early_jpl_minus_stage1_allblocks_jpl_cv2"] = s1.sample_stats(
            [a - b for a, b in zip(arm_d_vals["early_L2_8_pure_jpl_22_30"], s1_jpl_vals)]
        )
        v_rec["early_jpl_minus_early_shuf_cv2"] = s1.sample_stats(
            [a - b for a, b in zip(arm_d_vals["early_L2_8_pure_jpl_22_30"], arm_d_vals["early_L2_8_pure_shuf_22_30"])]
        )
        v_rec["early_jpl_minus_early_plain_ce_cv2"] = s1.sample_stats(
            [a - b for a, b in zip(arm_d_vals["early_L2_8_pure_jpl_22_30"], arm_d_vals["early_L2_8_plain_ce_norm_matched"])]
        )
        # Matched-Frobenius-norm and matched-token-KL true-vs-shuf across DOSE_ALPHAS
        mfro_vals, mkl_vals, shared_fros, shared_kls = [], [], [], []
        for si in range(len(SEEDS)):
            fj = per_arm_train_diags["early_L2_8_pure_jpl_22_30"][si]["fro"]
            fs = per_arm_train_diags["early_L2_8_pure_shuf_22_30"][si]["fro"]
            xj_f = [0.0] + [a * fj for a in s1.DOSE_ALPHAS]
            xs_f = [0.0] + [a * fs for a in s1.DOSE_ALPHAS]
            xj_k = [0.0] + [float(per_arm_seed_evals["early_L2_8_pure_jpl_22_30"][si][vn][f"a{a}"]["token_kl_from_base"]) for a in s1.DOSE_ALPHAS]
            xs_k = [0.0] + [float(per_arm_seed_evals["early_L2_8_pure_shuf_22_30"][si][vn][f"a{a}"]["token_kl_from_base"]) for a in s1.DOSE_ALPHAS]
            yj = [0.0] + [float(per_arm_seed_evals["early_L2_8_pure_jpl_22_30"][si][vn][f"a{a}"]["cv2_nll"]) - b_cv2 for a in s1.DOSE_ALPHAS]
            ys = [0.0] + [float(per_arm_seed_evals["early_L2_8_pure_shuf_22_30"][si][vn][f"a{a}"]["cv2_nll"]) - b_cv2 for a in s1.DOSE_ALPHAS]
            f_tgt = min(fj, fs)
            k_tgt = min(xj_k[-1], xs_k[-1])
            shared_fros.append(f_tgt); shared_kls.append(k_tgt)
            mfro_vals.append(s1.interp_curve_at_x(xj_f, yj, f_tgt) - s1.interp_curve_at_x(xs_f, ys, f_tgt))
            mkl_vals.append(s1.interp_curve_at_x(xj_k, yj, k_tgt) - s1.interp_curve_at_x(xs_k, ys, k_tgt))
        v_rec["matched_fro_early_jpl_minus_shuf_cv2"] = {"mean_shared_fro": round(float(np.mean(shared_fros)), 5), **s1.sample_stats(mfro_vals)}
        v_rec["matched_kl_early_jpl_minus_shuf_cv2"] = {"mean_shared_kl": round(float(np.mean(shared_kls)), 6), **s1.sample_stats(mkl_vals)}
        summary_by_view[vn] = v_rec

    # Apply locked decision rule
    hm = summary_by_view["held_myth"]["early_jpl_minus_stage1_allblocks_jpl_cv2"]
    bn = summary_by_view["brand_new_unfamiliar"]["early_jpl_minus_stage1_allblocks_jpl_cv2"]
    wt = summary_by_view["wikitext2"]["early_jpl_minus_stage1_allblocks_jpl_cv2"]
    beats_hm = bool(hm["mean"] < 0 and hm["excludes_zero"])
    beats_bn = bool(bn["mean"] < 0 and bn["excludes_zero"])
    wt_not_worse = bool(wt["mean"] <= 0 or not wt["excludes_zero"])
    verdict = {
        "beats_allblocks_on_held_myth": beats_hm,
        "beats_allblocks_on_brand_new_unfamiliar": beats_bn,
        "wikitext2_not_worse_than_allblocks": wt_not_worse,
        "early_only_counts_as_better": bool(beats_hm and beats_bn and wt_not_worse),
        "vs_block_matched_plain_ce_held_myth_cv2": summary_by_view["held_myth"]["early_jpl_minus_early_plain_ce_cv2"],
        "vs_block_matched_plain_ce_brand_new_cv2": summary_by_view["brand_new_unfamiliar"]["early_jpl_minus_early_plain_ce_cv2"],
        "vs_block_matched_plain_ce_wikitext2_cv2": summary_by_view["wikitext2"]["early_jpl_minus_early_plain_ce_cv2"],
    }

    report = {
        "status": "EXPLORATORY_UNREGISTERED",
        "experiment": "Trained Early-Blocks Arms (Blocks 2..8 Only, Reads 22% & 30% Only + Block-Matched Plain CE)",
        "seeds": list(SEEDS),
        "active_layers": ACTIVE_LAYERS_L2_8,
        "active_depths": list(EARLY_DEPTHS),
        "train_diagnostics_by_arm": per_arm_train_diags,
        "summary_by_view": summary_by_view,
        "locked_rule_verdict": verdict,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    args.out_json.write_text(json.dumps(report, indent=2))
    print(f"[EARLY_L2_8 DONE] verdict={verdict['early_only_counts_as_better']} | saved -> {args.out_json}", flush=True)


if __name__ == "__main__":
    main()
