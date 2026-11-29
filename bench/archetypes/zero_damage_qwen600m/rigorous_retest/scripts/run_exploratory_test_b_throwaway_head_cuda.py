"""Exploratory Test B (Steps B0, B1 `head_frozen`, B2 `head_linear`): Does the Throwaway Head Absorb the Alignment Signal?

STATUS: EXPLORATORY_UNREGISTERED. Committed prior to execution.
Queue position: strictly AFTER Stage 1 report, Tier 1, Output-KD control, and ce_plus_jpl / ce_plus_shuf.
One change per arm: NEVER combine Test A and Test B.

Common settings (matching Stage 1 identically):
  Qwen/Qwen3-0.6B, blocks 2..27, rank 16, o_proj + down_proj, 60 steps, seeds 101..105, true and
  shuffled-target versions, adapters saved unmerged, `verify_lora_toggle_guard` on every load.
  Reported in Stage 1 unified table format across all 5 held sets / 13 views (raw T1 and cv2),
  paired by seed with dual 95% CIs, per-group Frobenius norms (G1..G5), AND evaluated at the exact
  per-seed dose `alpha` matching Stage 1 `pure_jpl_all4_mega_4d` Frobenius norm!

Steps:
  - B0 (diagnostic, current recipe, true arm, seeds 101..105):
      Re-runs the exact current Stage 1 recipe saving `DiscardableTransitionMLP` (658,176 weights/depth)
      at the end of 250-step prewarm AND at step 60. On 512 fixed All-4 passages strictly NOT drawn
      during prewarm (240 passages) OR during the 60 training steps (<= 240 passages) for that seed,
      measures exact alignment loss per depth (30/50/70/85%) in the 2 x 2:
        {prewarmed_head, final_head} x {adapters_off, adapters_on}.
      Head share = (loss[prewarmed, off] - loss[final, off]) / (loss[prewarmed, off] - loss[final, on]).
      Locked Rule B0: supports hypothesis if mean head share across the 4 depths >= 0.5.
      Verdict recorded FIRST before B1 and B2.

  - B1 (`head_frozen`, true & shuf, seeds 101..105):
      Same `DiscardableTransitionMLP` (658,176 weights/depth), prewarmed 250 steps with adapters off,
      then FROZEN (`requires_grad=False`, excluded from optimizer) for all 60 training steps.

  - B2 (`head_linear`, true & shuf, seeds 101..105):
      `LayerNorm(1024) + Linear(1024 -> 256)` (exact 264,448 weights/depth), prewarmed 250 steps with
      adapters off, trained jointly with LoRA for 60 steps.

Locked Rules for B1 / B2:
  - Gain rule: B1 or B2 counts as a gain ONLY IF its `true - shuf` on `held_myth` beats the standard
    Stage 1 recipe's `true - shuf` at matched Frobenius norm (paired by seed, 95% CI excluding 0)
    with `wikitext2` and `code_eval` cost not larger.
  - Secondary mark (reported either way): at matched Frobenius norm, fraction of the `held_myth` gap
    between `pure_jpl_all4_mega_4d` and `plain_ce_all4_norm054_matched` closed by the variant
    (`>= 50%` is the level that would change the picture).
"""
import argparse
import copy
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
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parent
CACHE = ROOT / "cache"
OUT_DIR = ROOT / "results_phase_a_isolation"
ADAPTER_DIR = OUT_DIR / "adapters"
EXP258_DIR = ROOT.parent / "exp258_code_lattice"
EXP257_DIR = ROOT.parent / "exp257_rigorous"
for p in (str(ROOT), str(EXP258_DIR), str(EXP257_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

import eval_rigorous as ev  # noqa: E402
import pillar2_grpo_transition_mlp as p2  # noqa: E402
import run_dev_code_cuda as base258  # noqa: E402
import run_p2_jpl_5fam_4depth_showdown as s4d  # noqa: E402
import run_phase_a_isolation_stage1_cuda as s1  # noqa: E402

SEEDS = s1.SEEDS
DEPTHS = (30, 50, 70, 85)
EXPECTED_MLP_PARAMS = 658176
EXPECTED_LIN_PARAMS = 264448


class LinearTransitionHead(nn.Module):
    """Test B2 linear throwaway head: LayerNorm(1024) + Linear(1024 -> 256) = exact 264,448 weights."""

    def __init__(self, d_in=1024, d_out=256):
        super().__init__()
        self.net = nn.Sequential(nn.LayerNorm(d_in), nn.Linear(d_in, d_out))

    def forward(self, x):
        return self.net(x)


@torch.no_grad()
def eval_alignment_loss_on_indices(model, wrappers_raw, d_all4, jpl_tgts, heads_by_dep, eval_indices, pad_id, dev, adapters_on: bool):
    """Exact per-depth alignment loss on fixed held-out All-4 indices for B0 2x2 grid."""
    for _, _, _, w in wrappers_raw:
        w.enabled = bool(adapters_on)
    model.eval()
    for mm in heads_by_dep.values():
        mm.eval()
    ids_f, ids_o = d_all4["tr_ids_flat"], d_all4["tr_ids_off"]
    pts_f, pts_o = d_all4["tr_pts_flat"], d_all4["tr_pts_off"]
    cap = {}
    hks = [
        model.model.layers[s4d.LAYERS_4D[dep]].register_forward_hook(
            lambda _m, _i, out, idx=s4d.LAYERS_4D[dep]: cap.__setitem__(idx, out[0] if isinstance(out, tuple) else out)
        )
        for dep in DEPTHS
    ]
    dh_by_d = {dep: [] for dep in DEPTHS}
    dz_by_d = {dep: [] for dep in DEPTHS}
    try:
        for s0 in range(0, len(eval_indices), 8):
            chunk = eval_indices[s0 : s0 + 8]
            b_ids, b_pts, b_pi = [], [], []
            for pi in chunk:
                ids = ids_f[int(ids_o[pi]):int(ids_o[pi + 1])].astype(np.int64)[:512]
                pts = np.clip(pts_f[int(pts_o[pi]):int(pts_o[pi + 1])].astype(np.int64), 0, len(ids) - 1)
                if len(ids) >= 8 and len(pts) >= 3:
                    b_ids.append(ids); b_pts.append(pts); b_pi.append(pi)
            if not b_ids:
                continue
            ml = max(len(x) for x in b_ids)
            inp = torch.full((len(b_ids), ml), pad_id, dtype=torch.long, device=dev)
            att = torch.zeros((len(b_ids), ml), dtype=torch.long, device=dev)
            for bi, ids in enumerate(b_ids):
                inp[bi, :len(ids)] = torch.from_numpy(ids).to(dev); att[bi, :len(ids)] = 1
            cap.clear()
            with torch.autocast("cuda", dtype=torch.bfloat16):
                _ = model.model(input_ids=inp, attention_mask=att, use_cache=False)
            for dep in DEPTHS:
                li = s4d.LAYERS_4D[dep]
                for bi, (pi, pts) in enumerate(zip(b_pi, b_pts)):
                    hs = cap[li][bi, pts, :].float()
                    zs = torch.from_numpy(jpl_tgts[dep][int(pts_o[pi]):int(pts_o[pi + 1])]).to(dev)
                    dh_by_d[dep].append(hs[1:] - hs[:-1])
                    dz_by_d[dep].append(zs[1:] - zs[:-1])
            del inp, att
    finally:
        for h in hks:
            h.remove()
    losses = {}
    for dep in DEPTHS:
        dh = torch.cat(dh_by_d[dep], dim=0)
        dz = torch.cat(dz_by_d[dep], dim=0)
        pred = heads_by_dep[dep](dh)
        lv = float(((1.0 - F.cosine_similarity(pred, dz, dim=-1).mean()) + F.mse_loss(F.normalize(pred, dim=-1), F.normalize(dz, dim=-1))).item())
        losses[f"d{dep}"] = round(lv, 6)
    losses["mean_4d"] = round(float(np.mean([losses[f"d{dep}"] for dep in DEPTHS])), 6)
    return losses


def train_variant_and_optional_b0(
    model, tok, d_all4, seed: int, variant: str, shuffle_geo: bool, n_code_tr: int, run_b0_diag: bool = False
):
    """Train one Test B variant (`standard_b0`, `head_frozen`, `head_linear`), returning adapter state,
    Frobenius norms (total & G1..G5), cost diagnostics, and (if `run_b0_diag`) exact 2x2 B0 loss table."""
    assert variant in ("standard_b0", "head_frozen", "head_linear")
    t0 = time.time()
    torch.manual_seed(seed); np.random.seed(seed); random.seed(seed)
    dev = next(model.parameters()).device
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    lr, rank, jpl_w, steps = 1.5e-4, 16, 0.40, 60

    for prm in model.parameters():
        prm.requires_grad_(False)
    wrappers_raw, lora_params = [], []
    for li in p2.ACTIVE_LAYERS:
        layer = model.model.layers[li]
        for mname, parent, attr in (("o_proj", layer.self_attn, "o_proj"), ("down_proj", layer.mlp, "down_proj")):
            w = p2.ToggleLoRALinear(getattr(parent, attr), r=rank, alpha=float(rank))
            setattr(parent, attr, w)
            wrappers_raw.append((f"L{li}.{mname}", parent, attr, w))
            lora_params.extend([w.lora_A, w.lora_B])
    n_lora = int(sum(p.numel() for p in lora_params))

    jpl_tgts, jpl_heads = {}, {}
    head_params = []
    for dep in DEPTHS:
        am = d_all4[f"myth5_gcca_{dep}_tr"].astype(np.float32)
        am = (am - am.mean(0, keepdims=True)) / (am.std(0, keepdims=True) + 1e-6)
        if shuffle_geo:
            am = am[np.random.default_rng(seed + dep + 500).permutation(len(am))]
        jpl_tgts[dep] = am
        if variant == "head_linear":
            hd = LinearTransitionHead(d_in=1024, d_out=am.shape[1]).to(dev)
            assert sum(p.numel() for p in hd.parameters()) == EXPECTED_LIN_PARAMS
        else:
            hd = p2.DiscardableTransitionMLP(d_in=1024, d_hid=512, d_out=am.shape[1]).to(dev)
            assert sum(p.numel() for p in hd.parameters()) == EXPECTED_MLP_PARAMS
        jpl_heads[dep] = hd
        head_params.extend(list(hd.parameters()))
    n_head = int(sum(p.numel() for p in head_params))

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(dev)

    # Exact prewarm (250 steps on 240 passages drawn with `seed + 888`)
    n_tot = len(d_all4["tr_ids_off"]) - 1
    prewarm_drawn = set(np.random.default_rng(seed + 888).choice(n_tot, size=min(240, n_tot), replace=False).tolist())
    s4d.prewarm_mlps_depths(model, wrappers_raw, d_all4, jpl_tgts, jpl_heads, DEPTHS, pad_id, dev, seed + 888)
    prewarm_fit = s1.eval_prewarm_mlp_fit(model, wrappers_raw, d_all4, jpl_tgts, jpl_heads, DEPTHS, pad_id, dev)

    # Save snapshot of prewarmed heads for B0 diagnostic
    pw_heads_snap = {dep: copy.deepcopy(jpl_heads[dep]).eval() for dep in DEPTHS} if run_b0_diag else None

    if variant == "head_frozen":
        for p in head_params:
            p.requires_grad_(False)
        for hd in jpl_heads.values():
            hd.eval()
        train_params = list(lora_params)
    else:
        train_params = list(lora_params) + list(head_params)
    n_train_active = int(sum(p.numel() for p in train_params))

    opt = torch.optim.AdamW(train_params, lr=lr, weight_decay=0.01, betas=(0.9, 0.95))
    rng = np.random.default_rng(seed)
    _ = rng.permutation(0)
    _ = rng.permutation(n_code_tr)
    j_perm = rng.permutation(n_tot); j_cur = 0
    step_drawn = set()
    ids_o = d_all4["tr_ids_off"]
    tokens_prewarm = int(sum(min(512, int(ids_o[i + 1]) - int(ids_o[i])) for i in prewarm_drawn))
    tokens_optim = 0
    loss_step0 = loss_step60 = None

    try:
        for _, _, _, w in wrappers_raw:
            w.enabled = True
        for step in range(steps):
            frac = step / max(1, steps - 1)
            lr_mul = min(1.0, (step + 1) / 8.0) * (0.15 + 0.85 * 0.5 * (1.0 + math.cos(math.pi * frac)))
            opt.param_groups[0]["lr"] = lr * lr_mul
            opt.zero_grad(set_to_none=True)

            # Track exact passage indices consumed by geo_step_with_loss
            c_before = j_cur
            p_before = j_perm.copy()
            j_perm, j_cur, lval = s1.geo_step_with_loss(
                model, d_all4, jpl_tgts, jpl_heads, DEPTHS, j_perm, j_cur, rng, pad_id, dev, weight=jpl_w
            )
            if j_cur > c_before:
                for pi in p_before[c_before:j_cur].tolist():
                    step_drawn.add(int(pi))
                    tokens_optim += min(512, int(ids_o[int(pi) + 1]) - int(ids_o[int(pi)]))
            if step == 0:
                loss_step0 = round(lval, 6)
            loss_step60 = round(lval, 6)
            torch.nn.utils.clip_grad_norm_(train_params, 1.0)
            opt.step()

        peak_mb = round(float(torch.cuda.max_memory_allocated(dev) / 1e6), 2)

        # B0 2x2 evaluation on 512 fixed All-4 passages strictly NOT in prewarm_drawn OR step_drawn!
        b0_diag = None
        if run_b0_diag:
            excl = prewarm_drawn | step_drawn
            avail = np.array([i for i in range(n_tot) if i not in excl], dtype=np.int64)
            assert len(avail) >= 512, f"Only {len(avail)} unseen All-4 passages available for B0!"
            eval_512 = np.random.default_rng(seed + 424242).choice(avail, size=512, replace=False).tolist()
            assert not (set(eval_512) & excl), "B0 eval overlap detected!"

            l_pw_off = eval_alignment_loss_on_indices(model, wrappers_raw, d_all4, jpl_tgts, pw_heads_snap, eval_512, pad_id, dev, adapters_on=False)
            l_pw_on = eval_alignment_loss_on_indices(model, wrappers_raw, d_all4, jpl_tgts, pw_heads_snap, eval_512, pad_id, dev, adapters_on=True)
            l_fin_off = eval_alignment_loss_on_indices(model, wrappers_raw, d_all4, jpl_tgts, jpl_heads, eval_512, pad_id, dev, adapters_on=False)
            l_fin_on = eval_alignment_loss_on_indices(model, wrappers_raw, d_all4, jpl_tgts, jpl_heads, eval_512, pad_id, dev, adapters_on=True)

            head_share = {}
            for dk in [f"d{dep}" for dep in DEPTHS]:
                num = l_pw_off[dk] - l_fin_off[dk]
                den = l_pw_off[dk] - l_fin_on[dk]
                head_share[dk] = round(num / den, 6) if abs(den) > 1e-9 else None
            valid_sh = [v for v in head_share.values() if v is not None]
            head_share["mean_4d"] = round(float(np.mean(valid_sh)), 6) if valid_sh else None
            b0_diag = {
                "seed": seed,
                "n_eval_unseen_passages": 512,
                "n_excluded_prewarm_or_train": len(excl),
                "loss_2x2": {
                    "prewarmed_head_adapters_off": l_pw_off,
                    "prewarmed_head_adapters_on": l_pw_on,
                    "final_head_adapters_off": l_fin_off,
                    "final_head_adapters_on": l_fin_on,
                },
                "head_share": head_share,
            }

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

        g_fros = {g: s1.adapter_fro(state, lambda li, lo=lo_l, hi=hi_l: lo <= li <= hi) for g, lo_l, hi_l in s1.BLOCK_GROUPS}
        diag = {
            "variant": variant,
            "shuffle_geo": bool(shuffle_geo),
            "optimizer_steps": steps,
            "tokens_seen_prewarm": tokens_prewarm,
            "tokens_seen_optim": tokens_optim,
            "tokens_seen_total": tokens_prewarm + tokens_optim,
            "trainable_params_lora": n_lora,
            "head_params_total_4d": n_head,
            "head_params_per_depth": n_head // len(DEPTHS),
            "trainable_params_active_in_opt": n_train_active,
            "peak_gpu_mem_mb": peak_mb,
            "train_wall_sec": round(time.time() - t0, 3),
            "prewarm_mlp_fit": prewarm_fit,
            "loss_step0": loss_step0,
            "loss_step60": loss_step60,
            "fro_total": round(math.sqrt(fro_sq), 5),
            "fro_by_group": g_fros,
        }
        return state, diag, b0_diag
    except Exception:
        for _, parent, attr, w in wrappers_raw:
            setattr(parent, attr, w.base)
        raise
    finally:
        del wrappers_raw, jpl_heads, pw_heads_snap, opt
        gc.collect()
        torch.cuda.empty_cache()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", choices=("all", "b0", "b1", "b2"), default="all")
    args = ap.parse_args()
    t0 = time.time()

    s1_path = OUT_DIR / "phase_a_isolation_stage1_report.json"
    ref_path = OUT_DIR / "stage1_ref_cache.json"
    assert s1_path.exists() and ref_path.exists(), f"Requires completed Stage 1 report & ref cache in {OUT_DIR}!"
    s1_rep = json.loads(s1_path.read_text())
    ref = json.loads(ref_path.read_text())
    true_fros = list(ref["fros_true"])
    base_res = ref["base"]
    s1_true_ref = ref["true"]
    s1_shuf_ref = ref["shuf"]

    paths = ev.default_paths()
    dev = torch.device("cuda")
    tok = AutoTokenizer.from_pretrained(s1.MODEL_ID)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    model = AutoModelForCausalLM.from_pretrained(s1.MODEL_ID, dtype=torch.float32).to(dev)
    model.eval()

    d_c = dict(np.load(EXP258_DIR / "targets_qwen600m_code_lattice_30_50_70.npz", allow_pickle=True))
    d_m_eval = dict(np.load(CACHE / "targets_myth_epic_31b_gpa_gcca.npz", allow_pickle=True))
    d_all4 = dict(np.load(CACHE / "targets_all4_myth_bible_torah_logic_5fam_gcca_gpa.npz", allow_pickle=True))
    sets = s1.load_all_5_sets(tok, base258.EXP257_DATA, paths["plato_dir"], d_c, d_m_eval)
    myth_views = s1.build_held_myth_views(tok, sets["held_myth"][0], d_m_eval)
    view_names = [vn for vn, _, _ in myth_views["views"]] + [sn for sn in sets if sn != "held_myth"]
    n_code_tr = len(d_c["tr_ids_off"]) - 1

    report = {
        "status": "EXPLORATORY_UNREGISTERED",
        "exploratory_only": True,
        "step": "Test_B_throwaway_head_B0_B1_B2",
        "stage1_module_sha256": hashlib.sha256(Path(s1.__file__).read_bytes()).hexdigest(),
    }

    # --- STEP B0 (Recorded FIRST!) ---
    if args.part in ("all", "b0"):
        b0_seeds = []
        for sd in SEEDS:
            _, dg, b0d = train_variant_and_optional_b0(
                model, tok, d_all4, sd, variant="standard_b0", shuffle_geo=False, n_code_tr=n_code_tr, run_b0_diag=True
            )
            b0_seeds.append(b0d)
            print(
                f"[B0 s={sd}] head_share 4d={b0d['head_share']['mean_4d']:.4f} "
                f"(d30/50/70/85={b0d['head_share']['d30']:.3f}/{b0d['head_share']['d50']:.3f}/"
                f"{b0d['head_share']['d70']:.3f}/{b0d['head_share']['d85']:.3f})",
                flush=True,
            )
        hs_by_d = {
            k: s1.sample_stats([x["head_share"][k] for x in b0_seeds if x["head_share"][k] is not None])
            for k in ("d30", "d50", "d70", "d85", "mean_4d")
        }
        b0_supported = bool(hs_by_d["mean_4d"]["mean"] >= 0.50)
        report["step_b0_diagnostic_recorded_first"] = {
            "head_share_summary": hs_by_d,
            "locked_rule_b0_verdict": {
                "mean_head_share_4d": hs_by_d["mean_4d"]["mean"],
                "supports_hypothesis_ge_0_5": b0_supported,
                "verdict": "SUPPORTS_HEAD_ABSORPTION_HYPOTHESIS" if b0_supported else "DOES_NOT_SUPPORT_HEAD_ABSORPTION_HYPOTHESIS",
            },
            "per_seed": b0_seeds,
        }
        print(f"[B0 VERDICT] mean_head_share_4d={hs_by_d['mean_4d']['mean']:.4f} -> {report['step_b0_diagnostic_recorded_first']['locked_rule_b0_verdict']['verdict']}", flush=True)

    # --- STEPS B1 (`head_frozen`) & B2 (`head_linear`) ---
    arms_b = []
    if args.part in ("all", "b1"):
        arms_b.extend([("b1_head_frozen_true", "head_frozen", False), ("b1_head_frozen_shuf", "head_frozen", True)])
    if args.part in ("all", "b2"):
        arms_b.extend([("b2_head_linear_true", "head_linear", False), ("b2_head_linear_shuf", "head_linear", True)])

    if arms_b:
        train_diags = {a: [] for a, _, _ in arms_b}
        tot_fros = {a: [] for a, _, _ in arms_b}
        grp_fros = {a: {g: [] for g, _, _ in s1.BLOCK_GROUPS} for a, _, _ in arms_b}
        for si, sd in enumerate(SEEDS):
            for aname, vname, shuf_f in arms_b:
                st, dg, _ = train_variant_and_optional_b0(
                    model, tok, d_all4, sd, variant=vname, shuffle_geo=shuf_f, n_code_tr=n_code_tr, run_b0_diag=False
                )
                torch.save(st, ADAPTER_DIR / f"{aname}_s{sd}.pt")
                tot_fros[aname].append(dg["fro_total"])
                for g, v in dg["fro_by_group"].items():
                    grp_fros[aname][g].append(v)
                train_diags[aname].append({"seed": sd, **dg})
                del st
                print(f"[B:TRAIN {aname:22s} s={sd}] fro={dg['fro_total']:.5f} wall={dg['train_wall_sec']:.1f}s peakMB={dg['peak_gpu_mem_mb']}", flush=True)

        # Canonical FP32 evaluation across all 13 views (full step-60 AND matched to Stage 1 pure_jpl Frobenius norm)
        guard_tuple = s1.capture_unwrapped_guard_logits(model, sets["held_myth"][0], pad_id, dev)
        wrappers = s1.attach_lora_wrappers(model, rank=16)
        toggle_guards = []
        eval_full = {a: {vn: [] for vn in view_names} for a, _, _ in arms_b}
        eval_nm = {a: {vn: [] for vn in view_names} for a, _, _ in arms_b}
        try:
            for si, sd in enumerate(SEEDS):
                for aname, _, _ in arms_b:
                    st = torch.load(ADAPTER_DIR / f"{aname}_s{sd}.pt", map_location="cpu", weights_only=True)
                    b_sc = s1.load_adapter_into_wrappers(wrappers, st, dev)
                    tg = s1.verify_lora_toggle_guard(model, wrappers, b_sc, guard_tuple, dev, label=f"B:{aname}_s{sd}")
                    toggle_guards.append(tg)
                    alpha_nm = true_fros[si] / max(1e-9, tot_fros[aname][si])
                    cfgs = [("full", lambda li: 1.0), ("norm_matched", lambda li, a=alpha_nm: a)]
                    all_r = s1.eval_all_views_multi_configs_fp32(model, wrappers, b_sc, sets, myth_views, pad_id, dev, cfgs, batch_size=4, need_kl=True)
                    for vn in view_names:
                        eval_full[aname][vn].append({"seed": sd, **all_r[vn]["full"]})
                        eval_nm[aname][vn].append({"seed": sd, "alpha": round(alpha_nm, 5), **all_r[vn]["norm_matched"]})
                    print(
                        f"[B:EVAL  {aname:22s} s={sd}] myth full={all_r['held_myth']['full']['cv2_nll']:.5f} "
                        f"nm(a={alpha_nm:.3f})={all_r['held_myth']['norm_matched']['cv2_nll']:.5f} "
                        f"wt2_nm={all_r['wikitext2']['norm_matched']['cv2_nll']:.5f}",
                        flush=True,
                    )
                    del st
        finally:
            s1.detach_lora_wrappers(wrappers)

        def _pack_eval(ev_dict):
            out = {}
            for aname, _, _ in arms_b:
                out[aname] = {}
                for vn in view_names:
                    rr, bs = ev_dict[aname][vn], base_res[vn]
                    out[aname][vn] = {
                        "raw_T1_delta": {
                            "seed_ci": s1.sample_stats([r["nll_T1"] - bs["nll_T1"] for r in rr]),
                            "item_ci": s1.item_boot_nll([r["item_raw_sum"] for r in rr], bs["item_raw_sum"], bs["item_tok"]),
                        },
                        "cv2_delta": {
                            "seed_ci": s1.sample_stats([r["cv2_nll"] - bs["cv2_nll"] for r in rr]),
                            "item_ci": s1.item_boot_nll([r["item_cv2_sum"] for r in rr], bs["item_cv2_sum"], bs["item_tok"]),
                        },
                        "token_kl_from_base": s1.sample_stats([r["token_kl_from_base"] for r in rr]),
                    }
            return out

        # Locked Rule B1 / B2 verdicts + Secondary Mark (fraction of pure_jpl -> plain_ce_norm054 gap closed!)
        ce_nm_myth_mean = float(s1_rep["main_table_by_set"]["held_myth"]["by_arm"]["plain_ce_all4_norm054_matched"]["delta_from_base_cv2"]["seed_ci"]["mean"])
        jpl_myth_mean = float(s1_rep["main_table_by_set"]["held_myth"]["by_arm"]["pure_jpl_all4_mega_4d"]["delta_from_base_cv2"]["seed_ci"]["mean"])
        gap_jpl_to_ce = jpl_myth_mean - ce_nm_myth_mean  # positive when plain_ce has lower loss than pure_jpl

        verdicts = {}
        for tag, t_arm, s_arm in (
            ("b1_head_frozen", "b1_head_frozen_true", "b1_head_frozen_shuf"),
            ("b2_head_linear", "b2_head_linear_true", "b2_head_linear_shuf"),
        ):
            if t_arm not in eval_nm:
                continue
            # Compare variant's true - shuf at matched norm vs standard Stage 1 pure_jpl - pure_shuf (paired by seed!)
            v_ts_myth = [t["cv2_nll"] - s["cv2_nll"] for t, s in zip(eval_nm[t_arm]["held_myth"], eval_nm[s_arm]["held_myth"])]
            std_ts_myth = [t["cv2_nll"] - s["cv2_nll"] for t, s in zip(s1_true_ref["held_myth"], s1_shuf_ref["held_myth"])]
            diff_ts_myth = s1.sample_stats([v - st for v, st in zip(v_ts_myth, std_ts_myth)])

            # Cost check at matched norm vs standard Stage 1 pure_jpl on wikitext2 and code_eval
            wt2_vs_std = s1.sample_stats([t["cv2_nll"] - st["cv2_nll"] for t, st in zip(eval_nm[t_arm]["wikitext2"], s1_true_ref["wikitext2"])])
            code_vs_std = s1.sample_stats([t["cv2_nll"] - st["cv2_nll"] for t, st in zip(eval_nm[t_arm]["code_eval"], s1_true_ref["code_eval"])])

            # Secondary mark: fraction of gap between pure_jpl and plain_ce_norm054 closed at matched norm
            v_myth_delta = float(np.mean([t["cv2_nll"] - base_res["held_myth"]["cv2_nll"] for t in eval_nm[t_arm]["held_myth"]]))
            gap_closed_frac = (jpl_myth_mean - v_myth_delta) / gap_jpl_to_ce if abs(gap_jpl_to_ce) > 1e-9 else None

            beats_std_ts = bool(diff_ts_myth["ci95_hi"] < 0.0)
            no_larger_wt2 = bool(wt2_vs_std["ci95_lo"] <= 0.0)
            no_larger_code = bool(code_vs_std["ci95_lo"] <= 0.0)
            verdicts[tag] = {
                "variant_true_minus_shuf_held_myth_norm_matched": s1.sample_stats(v_ts_myth),
                "standard_true_minus_shuf_held_myth": s1.sample_stats(std_ts_myth),
                "variant_minus_standard_true_minus_shuf_neg_favors_variant": diff_ts_myth,
                "variant_minus_standard_wikitext2_norm_matched": wt2_vs_std,
                "variant_minus_standard_code_eval_norm_matched": code_vs_std,
                "passes_locked_gain_rule": bool(beats_std_ts and no_larger_wt2 and no_larger_code),
                "secondary_mark_gap_to_plain_ce_norm054": {
                    "pure_jpl_held_myth_delta_cv2": round(jpl_myth_mean, 6),
                    "plain_ce_norm054_held_myth_delta_cv2": round(ce_nm_myth_mean, 6),
                    "variant_norm_matched_held_myth_delta_cv2": round(v_myth_delta, 6),
                    "gap_closed_fraction": round(float(gap_closed_frac), 5) if gap_closed_frac is not None else None,
                    "closes_ge_half_of_gap": bool(gap_closed_frac is not None and gap_closed_frac >= 0.50),
                },
            }

        report["steps_b1_b2"] = {
            "toggle_guards_verified_all": all(v["verified"] for v in toggle_guards),
            "toggle_guards_count": len(toggle_guards),
            "train_cost_and_diags": train_diags,
            "per_group_frobenius_norms": {a: {g: s1.sample_stats(v) for g, v in grp_fros[a].items()} for a, _, _ in arms_b},
            "total_frobenius_norms": {a: s1.sample_stats(tot_fros[a]) for a, _, _ in arms_b},
            "eval_full_step60": _pack_eval(eval_full),
            "eval_norm_matched_to_pure_jpl": _pack_eval(eval_nm),
            "locked_verdicts_and_secondary_mark": verdicts,
        }

    report["elapsed_sec"] = round(time.time() - t0, 1)
    out_p = OUT_DIR / f"exploratory_test_b_throwaway_head_{args.part}_report.json"
    out_p.write_text(json.dumps(report, separators=(",", ":")))
    print(f"\n[DONE Test B] Saved {out_p} ({out_p.stat().st_size / 1e6:.2f} MB) in {report['elapsed_sec']}s", flush=True)


if __name__ == "__main__":
    main()
