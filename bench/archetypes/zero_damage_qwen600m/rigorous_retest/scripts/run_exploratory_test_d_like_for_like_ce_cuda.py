"""Exploratory Test D (Steps D0, D1, D2): Like-for-Like Plain Training (Blocks 2..23 Only & Per-Group Norm Match).

STATUS: EXPLORATORY_UNREGISTERED. Committed prior to execution.
Order: (0) Stage 1 + Tier 1 + Output-KD + ce_plus_jpl/shuf -> (1) Test C -> (2) Test D -> (3) Test B -> (4) Test A -> (5) Test E -> (6) Test F.

Background:
  Pure alignment reads at blocks {8, 14, 19, 23} and has ZERO loss term after block 23, so blocks 24..27
  (G5_L24_27) receive identically zero gradient (`fro == 0.0`). Stage 1's plain-CE controls attach LoRA
  across blocks 2..27, allowing plain CE to move blocks 24..27 directly next to the LM head.

Steps:
  - D0 (per-group squared-Frobenius audit on saved Stage 1 adapters):
      For `pure_jpl_all4_mega_4d`, `pure_shuf_all4_mega_4d`, `plain_ce_all4_norm054_matched`, and
      `plain_ce_all4_wt2_matched` (seeds 101..105), reports per-group Frobenius norm, squared Frobenius
      norm, and share of total squared Frobenius norm in each group G1_L2_8..G5_L24_27.
  - D1 (`plain_ce_all4_L2_23_norm054_matched` & `plain_ce_all4_L2_23_wt2_matched`):
      Plain CE on identical `d_all4` passages with rank-16 `o_proj + down_proj` adapters on blocks 2..23
      ONLY (22 blocks; blocks 24..27 untouched), matched per seed exactly as Stage 1's existing arms
      (`norm054_matched`: matches each seed's Stage 1 `pure_jpl_all4_mega_4d` Frobenius norm;
       `wt2_matched`: exact step 8, plus an evaluation-only `alpha_wt2_exact` check if wt2 differs).
      Saved unmerged, `verify_lora_toggle_guard` on every load, full Stage 1 unified 13-view FP32 eval.
  - D2 (evaluation only, from saved D1 adapters):
      Rescales each group G1..G4 of `plain_ce_all4_L2_23_norm054_matched` so EVERY group's Frobenius norm
      equals `pure_jpl_all4_mega_4d`'s exact Frobenius norm for that seed (G5 = 0 in both), then evaluates
      all 13 Stage 1 views in FP32.

Locked Rule:
  - Location explains the gap if D1's `held_myth` `cv2` advantage over `pure_jpl` is half or less of the
    26-block Stage 1 plain-CE arm's advantage (paired by seed 101..105).
  - Standing baseline rule (regardless of outcome): use D1 (`plain_ce_all4_L2_23_norm054_matched`) as the
    plain-training baseline wherever `pure_jpl` is compared at equal weight change.
  - Cross-GPU parity guard: trains on the same GPU (RTX 4090) as Stage 1; if run on a different GPU
    (e.g. RTX 3080 Ti), requires `--verify-cross-gpu-parity` which first retrains `pure_jpl_all4_mega_4d`
    seed 101 and asserts `|held_myth_cv2 - stage1_4090_cv2| <= 1e-3`.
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
ADAPTER_DIR = OUT_DIR / "adapters"
EXP258_DIR = ROOT.parent / "exp258_code_lattice"
EXP257_DIR = ROOT.parent / "exp257_rigorous"
for p in (str(ROOT), str(EXP258_DIR), str(EXP257_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

import eval_rigorous as ev  # noqa: E402
import pillar2_grpo_transition_mlp as p2  # noqa: E402
import run_dev_code_cuda as base258  # noqa: E402
import run_phase_a_isolation_stage1_cuda as s1  # noqa: E402

SEEDS = s1.SEEDS
ACTIVE_LAYERS_L2_23 = list(range(2, 24))  # blocks 2..23 ONLY (22 blocks; blocks 24..27 untouched!)


def per_group_fro_and_sq_shares(state_dict: dict):
    """Return exact Frobenius norm, squared Frobenius norm, and share of squared Frobenius norm per group G1..G5."""
    sq_by_g = {}
    tot_sq = 0.0
    for gname, lo_l, hi_l in s1.BLOCK_GROUPS:
        g_sq = 0.0
        for tag, st in state_dict.items():
            li = int(tag.split(".")[0][1:])
            if lo_l <= li <= hi_l:
                dw = (st["lora_B"].float() @ st["lora_A"].float()) * float(st["scale"])
                g_sq += float(torch.linalg.matrix_norm(dw).item() ** 2)
        sq_by_g[gname] = g_sq
        tot_sq += g_sq
    out = {"total_fro": round(math.sqrt(tot_sq), 5), "total_fro_sq": round(tot_sq, 6), "by_group": {}}
    for gname, _, _ in s1.BLOCK_GROUPS:
        g_sq = sq_by_g[gname]
        out["by_group"][gname] = {
            "fro": round(math.sqrt(g_sq), 5),
            "fro_sq": round(g_sq, 6),
            "sq_share": round(g_sq / max(1e-12, tot_sq), 5),
        }
    return out


def verify_same_gpu_or_cross_gpu_parity(model, tok, d_all4, sets, myth_views, stage1_rep, pad_id, dev, n_code_tr: int, verify_flag: bool):
    """Enforce same-GPU policy: if not RTX 4090, require retraining 1 pure_jpl seed (101) and confirming held_myth cv2 <= 1e-3."""
    gpu_name = torch.cuda.get_device_name(0)
    if "4090" in gpu_name:
        return {"gpu_name": gpu_name, "same_as_stage1_4090": True, "cross_gpu_retrain_check": None}
    assert verify_flag, (
        f"Current GPU is {gpu_name} (not RTX 4090). Pass --verify-cross-gpu-parity to retrain pure_jpl s101 "
        "and verify held_myth cv2 matches the 4090 Stage 1 adapter within 1e-3 before running!"
    )
    print(f"[GPU_PARITY] Running mandatory cross-GPU parity retrain on {gpu_name} (pure_jpl s101)...", flush=True)
    st, fro_v, _, _, dt = s1.train_phase_a_and_save(model, tok, d_all4, 101, shuffle_geo=False, n_code_tr=n_code_tr)
    guard_t = s1.capture_unwrapped_guard_logits(model, sets["held_myth"][0], pad_id, dev)
    ws = s1.attach_lora_wrappers(model, rank=16)
    try:
        bsc = s1.load_adapter_into_wrappers(ws, st, dev)
        s1.verify_lora_toggle_guard(model, ws, bsc, guard_t, dev, label="cross_gpu_parity_s101")
        ev_r = s1.eval_held_myth_views_fp32(model, ws, bsc, sets["held_myth"][0], myth_views, pad_id, dev, [("full", lambda li: 1.0)], batch_size=4, need_kl=False)
    finally:
        s1.detach_lora_wrappers(ws)
    cv2_here = float(ev_r["held_myth"]["full"]["cv2_nll"])
    cv2_4090 = float(stage1_rep["main_table_by_set"]["held_myth"]["by_arm"]["pure_jpl_all4_mega_4d"]["cv2_nll"]["values"][0])
    diff = abs(cv2_here - cv2_4090)
    print(f"[GPU_PARITY] {gpu_name} cv2={cv2_here:.6f} vs 4090 cv2={cv2_4090:.6f} | abs_diff={diff:.6f} (limit 1e-3)", flush=True)
    assert diff <= 1e-3, f"Cross-GPU parity FAILED: |{cv2_here} - {cv2_4090}| = {diff} > 1e-3!"
    return {
        "gpu_name": gpu_name,
        "same_as_stage1_4090": False,
        "cross_gpu_retrain_check": {
            "seed": 101, "fro": fro_v, "wall_sec": dt,
            "cv2_this_gpu": round(cv2_here, 6), "cv2_stage1_4090": round(cv2_4090, 6),
            "abs_diff": round(diff, 6), "passed_le_1e3": True,
        },
    }


def attach_lora_wrappers_l2_23(model, rank=16):
    """Attach rank-16 o_proj + down_proj ToggleLoRALinear adapters ONLY on blocks 2..23."""
    wrappers = []
    for li in ACTIVE_LAYERS_L2_23:
        layer = model.model.layers[li]
        for mname, parent, attr in (("o_proj", layer.self_attn, "o_proj"), ("down_proj", layer.mlp, "down_proj")):
            w = p2.ToggleLoRALinear(getattr(parent, attr), r=rank, alpha=float(rank))
            setattr(parent, attr, w)
            wrappers.append((f"L{li}.{mname}", li, parent, attr, w))
    return wrappers


def train_dose_ce_l2_23_and_save(model, d_all4, pad_id, dev, seed: int, mode: str, target_fro: float):
    """Exact Stage 1 `train_dose_ce_and_save` restricted strictly to blocks 2..23 (`ACTIVE_LAYERS_L2_23`)."""
    t0 = time.time()
    torch.manual_seed(seed); np.random.seed(seed); random.seed(seed)
    for prm in model.parameters():
        prm.requires_grad_(False)
    wrappers_raw, train_params = [], []
    for li in ACTIVE_LAYERS_L2_23:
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
                ids = ids_f[int(ids_o[pi]) : int(ids_o[pi + 1])].astype(np.int64)[:512]
                if len(ids) >= 8:
                    batch.append(ids)
            ml = max(len(x) for x in batch)
            inp = torch.full((len(batch), ml), pad_id, dtype=torch.long, device=dev)
            att = torch.zeros((len(batch), ml), dtype=torch.long, device=dev)
            lbl = torch.full((len(batch), ml), -100, dtype=torch.long, device=dev)
            for bi, ids in enumerate(batch):
                inp[bi, : len(ids)] = torch.from_numpy(ids).to(dev)
                att[bi, : len(ids)] = 1
                lbl[bi, : len(ids)] = torch.from_numpy(ids).to(dev)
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
        ce_diag = {"loss_step0": loss_step0, "loss_final": loss_final, "hit_step": int(hit_step), "layers": "2..23_only"}
        return state, round(math.sqrt(fro_sq), 5), hit_step, ce_diag, round(time.time() - t0, 1)
    except Exception:
        for _, parent, attr, w in wrappers_raw:
            setattr(parent, attr, w.base)
        raise
    finally:
        del wrappers_raw, opt; gc.collect(); torch.cuda.empty_cache()


def summarize_unified_table(arm_runs_by_vn: dict, base_res: dict, view_names: list):
    """Format arm evaluations in exact Stage 1 unified table format (raw T1 & cv2, paired seed & 10k item CIs)."""
    out = {}
    for vn in view_names:
        b = base_res[vn]
        tok_c = b["item_tok"]
        b_raw_it, b_cv2_it = b["item_raw_sum"], b["item_cv2_sum"]
        out[vn] = {"base_nll_T1": b["nll_T1"], "base_cv2_nll": b["cv2_nll"], "by_arm": {}}
        for aname, runs in arm_runs_by_vn.items():
            raws = [r["nll_T1"] for r in runs[vn]]
            cv2s = [r["cv2_nll"] for r in runs[vn]]
            kls = [r["token_kl_from_base"] for r in runs[vn]]
            out[vn]["by_arm"][aname] = {
                "nll_T1": s1.sample_stats(raws),
                "cv2_nll": s1.sample_stats(cv2s),
                "token_kl_from_base": s1.sample_stats(kls),
                "delta_from_base_raw": {
                    "seed_ci": s1.sample_stats([x - b["nll_T1"] for x in raws]),
                    "item_ci": s1.item_boot_nll([r["item_raw_sum"] for r in runs[vn]], b_raw_it, tok_c),
                },
                "delta_from_base_cv2": {
                    "seed_ci": s1.sample_stats([x - b["cv2_nll"] for x in cv2s]),
                    "item_ci": s1.item_boot_nll([r["item_cv2_sum"] for r in runs[vn]], b_cv2_it, tok_c),
                },
            }
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--verify-cross-gpu-parity", action="store_true")
    ap.add_argument("--out-json", type=Path, default=OUT_DIR / "exploratory_test_d_like_for_like_ce_report.json")
    args = ap.parse_args()

    t0 = time.time()
    s1_rep_path = OUT_DIR / "phase_a_isolation_stage1_report.json"
    s1_ref_path = OUT_DIR / "stage1_ref_cache.json"
    assert s1_rep_path.exists() and s1_ref_path.exists(), "Stage 1 report & ref cache must exist before Test D!"
    s1_rep = json.loads(s1_rep_path.read_text())
    s1_ref = json.loads(s1_ref_path.read_text())

    # --- D0: Per-group squared-Frobenius share audit across all 4 Stage 1 arms ---
    d0_arms = ("pure_jpl_all4_mega_4d", "pure_shuf_all4_mega_4d", "plain_ce_all4_norm054_matched", "plain_ce_all4_wt2_matched")
    d0_per_seed = {a: [] for a in d0_arms}
    jpl_group_fros_by_seed = []
    jpl_total_fros_by_seed = []
    for sd in SEEDS:
        for a in d0_arms:
            st = torch.load(ADAPTER_DIR / f"{a}_s{sd}.pt", map_location="cpu", weights_only=True)
            info = per_group_fro_and_sq_shares(st)
            d0_per_seed[a].append({"seed": sd, **info})
            if a == "pure_jpl_all4_mega_4d":
                jpl_group_fros_by_seed.append({g: info["by_group"][g]["fro"] for g, _, _ in s1.BLOCK_GROUPS})
                jpl_total_fros_by_seed.append(info["total_fro"])
            del st

    d0_summary = {}
    for a in d0_arms:
        d0_summary[a] = {
            "total_fro": s1.sample_stats([r["total_fro"] for r in d0_per_seed[a]]),
            "by_group": {
                g: {
                    "fro": s1.sample_stats([r["by_group"][g]["fro"] for r in d0_per_seed[a]]),
                    "sq_share": s1.sample_stats([r["by_group"][g]["sq_share"] for r in d0_per_seed[a]]),
                }
                for g, _, _ in s1.BLOCK_GROUPS
            },
            "per_seed": d0_per_seed[a],
        }
        print(
            f"[D0 {a:30s}] sq_share(G1..G5)="
            + "/".join(f"{100*d0_summary[a]['by_group'][g]['sq_share']['mean']:4.1f}%" for g, _, _ in s1.BLOCK_GROUPS),
            flush=True,
        )

    # --- Load model & Stage 1 sets for D1 & D2 ---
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

    gpu_guard = verify_same_gpu_or_cross_gpu_parity(
        model, tok, d_all4, sets, myth_views, s1_rep, pad_id, dev, n_code_tr, args.verify_cross_gpu_parity
    )

    # --- D1: Train plain_ce_all4_L2_23_{norm054_matched, wt2_matched} ---
    d1_dir = OUT_DIR / "adapters_test_d"
    d1_dir.mkdir(parents=True, exist_ok=True)
    d1_arms = ("plain_ce_all4_L2_23_norm054_matched", "plain_ce_all4_L2_23_wt2_matched")
    d1_diags = {a: [] for a in d1_arms}
    d1_group_audit = {a: [] for a in d1_arms}
    d2_group_scales = []

    for si, sd in enumerate(SEEDS):
        tgt_fro = jpl_total_fros_by_seed[si]
        for aname, mode in (("plain_ce_all4_L2_23_norm054_matched", "norm_matched"), ("plain_ce_all4_L2_23_wt2_matched", "wt2_matched")):
            pt_p = d1_dir / f"{aname}_s{sd}.pt"
            dg_p = d1_dir / f"{aname}_s{sd}_diag.json"
            if pt_p.exists() and dg_p.exists():
                st = torch.load(pt_p, map_location="cpu", weights_only=True)
                td = json.loads(dg_p.read_text())
                fro_v = s1.adapter_fro(st)
            else:
                st, fro_v, stp, td, dt = train_dose_ce_l2_23_and_save(model, d_all4, pad_id, dev, sd, mode, tgt_fro)
                td["wall_sec"] = dt; td["fro"] = fro_v
                torch.save(st, pt_p); dg_p.write_text(json.dumps(td, indent=2))
            ga = per_group_fro_and_sq_shares(st)
            d1_diags[aname].append({"seed": sd, **td})
            d1_group_audit[aname].append({"seed": sd, **ga})
            if aname == "plain_ce_all4_L2_23_norm054_matched":
                # Compute exact per-group D2 rescaling factors so every group matches pure_jpl's Frobenius norm!
                sc_g = {}
                for gname, _, _ in s1.BLOCK_GROUPS:
                    f_j = jpl_group_fros_by_seed[si][gname]
                    f_d = ga["by_group"][gname]["fro"]
                    sc_g[gname] = (f_j / max(1e-12, f_d)) if (f_j > 0.0 and f_d > 0.0) else 0.0
                d2_group_scales.append({"seed": sd, "scales_by_group": {k: round(v, 6) for k, v in sc_g.items()}})
            print(f"[D1:TRAIN {aname:36s} s={sd}] fro={fro_v:.5f} hit_step={td['hit_step']}", flush=True)
            del st

    # --- Evaluate D1 (both arms) AND D2 (group-norm-matched D1_norm054) across all 13 views in FP32 ---
    guard_tuple = s1.capture_unwrapped_guard_logits(model, sets["held_myth"][0], pad_id, dev)
    wrappers = attach_lora_wrappers_l2_23(model, rank=16)
    toggle_guards = []
    eval_arms = (
        "plain_ce_all4_L2_23_norm054_matched",
        "plain_ce_all4_L2_23_wt2_matched",
        "plain_ce_all4_L2_23_D2_per_group_matched",
    )
    arm_runs = {a: {vn: [] for vn in view_names} for a in eval_arms}
    d2_post_scale_audit = []

    try:
        for si, sd in enumerate(SEEDS):
            # 1. D1 norm054 + D2 per-group rescaled in ONE paired load!
            st_nm = torch.load(d1_dir / f"plain_ce_all4_L2_23_norm054_matched_s{sd}.pt", map_location="cpu", weights_only=True)
            b_sc = s1.load_adapter_into_wrappers(wrappers, st_nm, dev)
            toggle_guards.append(s1.verify_lora_toggle_guard(model, wrappers, b_sc, guard_tuple, dev, label=f"D1_nm_s{sd}"))

            sc_map = d2_group_scales[si]["scales_by_group"]
            def _d2_scale_fn(li, sm=sc_map):
                for gname, lo_l, hi_l in s1.BLOCK_GROUPS:
                    if lo_l <= li <= hi_l:
                        return float(sm[gname])
                return 0.0

            # Audit exact post-scale Frobenius norms of D2 to verify per-group match to pure_jpl!
            st_d2_check = {}
            for tag, d in st_nm.items():
                li = int(tag.split(".")[0][1:])
                st_d2_check[tag] = {"lora_A": d["lora_A"], "lora_B": d["lora_B"], "scale": float(d["scale"]) * _d2_scale_fn(li)}
            d2_post_scale_audit.append({"seed": sd, **per_group_fro_and_sq_shares(st_d2_check)})
            del st_d2_check

            res_nm = s1.eval_all_views_multi_configs_fp32(
                model, wrappers, b_sc, sets, myth_views, pad_id, dev,
                [("D1_norm054", lambda li: 1.0), ("D2_per_group", _d2_scale_fn)],
                batch_size=4, need_kl=True,
            )
            for vn in view_names:
                arm_runs["plain_ce_all4_L2_23_norm054_matched"][vn].append({"seed": sd, **res_nm[vn]["D1_norm054"]})
                arm_runs["plain_ce_all4_L2_23_D2_per_group_matched"][vn].append({"seed": sd, **res_nm[vn]["D2_per_group"]})
            del st_nm

            # 2. D1 wt2_matched (step 8)
            st_wt = torch.load(d1_dir / f"plain_ce_all4_L2_23_wt2_matched_s{sd}.pt", map_location="cpu", weights_only=True)
            b_sc_w = s1.load_adapter_into_wrappers(wrappers, st_wt, dev)
            toggle_guards.append(s1.verify_lora_toggle_guard(model, wrappers, b_sc_w, guard_tuple, dev, label=f"D1_wt2_s{sd}"))
            res_wt = s1.eval_all_views_multi_configs_fp32(
                model, wrappers, b_sc_w, sets, myth_views, pad_id, dev,
                [("D1_wt2", lambda li: 1.0)],
                batch_size=4, need_kl=True,
            )
            for vn in view_names:
                arm_runs["plain_ce_all4_L2_23_wt2_matched"][vn].append({"seed": sd, **res_wt[vn]["D1_wt2"]})
            del st_wt

            print(
                f"[D1/D2 EVAL s={sd}] held_myth cv2: D1_nm={arm_runs['plain_ce_all4_L2_23_norm054_matched']['held_myth'][-1]['cv2_nll']:.5f} "
                f"D2_grp={arm_runs['plain_ce_all4_L2_23_D2_per_group_matched']['held_myth'][-1]['cv2_nll']:.5f} "
                f"D1_wt2={arm_runs['plain_ce_all4_L2_23_wt2_matched']['held_myth'][-1]['cv2_nll']:.5f}",
                flush=True,
            )
    finally:
        s1.detach_lora_wrappers(wrappers)
        del model; gc.collect(); torch.cuda.empty_cache()

    base_res = s1_ref["base"]
    unified_table = summarize_unified_table(arm_runs, base_res, view_names)

    # --- Locked Test D Decision Rule (paired by seed 101..105) ---
    jpl_myth_seeds = s1_rep["main_table_by_set"]["held_myth"]["by_arm"]["pure_jpl_all4_mega_4d"]["cv2_nll"]["values"]
    ce26_nm_seeds = s1_rep["main_table_by_set"]["held_myth"]["by_arm"]["plain_ce_all4_norm054_matched"]["cv2_nll"]["values"]
    ce26_wt_seeds = s1_rep["main_table_by_set"]["held_myth"]["by_arm"]["plain_ce_all4_wt2_matched"]["cv2_nll"]["values"]
    d1_nm_seeds = [r["cv2_nll"] for r in arm_runs["plain_ce_all4_L2_23_norm054_matched"]["held_myth"]]
    d1_wt_seeds = [r["cv2_nll"] for r in arm_runs["plain_ce_all4_L2_23_wt2_matched"]["held_myth"]]
    d2_grp_seeds = [r["cv2_nll"] for r in arm_runs["plain_ce_all4_L2_23_D2_per_group_matched"]["held_myth"]]

    # Positive advantage = plain CE has LOWER loss than pure_jpl (`jpl - ce`)
    adv_26_nm = [j - c for j, c in zip(jpl_myth_seeds, ce26_nm_seeds)]
    adv_d1_nm = [j - c for j, c in zip(jpl_myth_seeds, d1_nm_seeds)]
    adv_d2_nm = [j - c for j, c in zip(jpl_myth_seeds, d2_grp_seeds)]
    adv_26_wt = [j - c for j, c in zip(jpl_myth_seeds, ce26_wt_seeds)]
    adv_d1_wt = [j - c for j, c in zip(jpl_myth_seeds, d1_wt_seeds)]

    ratio_nm = float(np.mean(adv_d1_nm)) / max(1e-9, float(np.mean(adv_26_nm))) if np.mean(adv_26_nm) > 0 else None
    ratio_d2 = float(np.mean(adv_d2_nm)) / max(1e-9, float(np.mean(adv_26_nm))) if np.mean(adv_26_nm) > 0 else None
    ratio_wt = float(np.mean(adv_d1_wt)) / max(1e-9, float(np.mean(adv_26_wt))) if np.mean(adv_26_wt) > 0 else None

    loc_explains_nm = bool(ratio_nm is not None and ratio_nm <= 0.50)
    loc_explains_wt = bool(ratio_wt is not None and ratio_wt <= 0.50)

    verdict = {
        "rule": "Location explains the gap if D1's held_myth cv2 advantage over pure_jpl is <= 50% of the 26-block plain-CE arm's advantage (paired by seed).",
        "standing_baseline_rule": "Regardless of outcome, use D1 (plain_ce_all4_L2_23_norm054_matched) as the plain-training baseline wherever pure_jpl is compared at equal weight change.",
        "norm054_matched": {
            "adv_26block_jpl_minus_ce": s1.sample_stats(adv_26_nm),
            "adv_D1_L2_23_jpl_minus_ce": s1.sample_stats(adv_d1_nm),
            "adv_D2_per_group_jpl_minus_ce": s1.sample_stats(adv_d2_nm),
            "reduction_26block_minus_D1": s1.sample_stats([a - b for a, b in zip(adv_26_nm, adv_d1_nm)]),
            "D1_share_of_26block_advantage": round(ratio_nm, 5) if ratio_nm is not None else None,
            "D2_share_of_26block_advantage": round(ratio_d2, 5) if ratio_d2 is not None else None,
            "location_explains_gap_le_50pct": loc_explains_nm,
        },
        "wt2_matched": {
            "adv_26block_jpl_minus_ce": s1.sample_stats(adv_26_wt),
            "adv_D1_L2_23_jpl_minus_ce": s1.sample_stats(adv_d1_wt),
            "reduction_26block_minus_D1": s1.sample_stats([a - b for a, b in zip(adv_26_wt, adv_d1_wt)]),
            "D1_share_of_26block_advantage": round(ratio_wt, 5) if ratio_wt is not None else None,
            "location_explains_gap_le_50pct": loc_explains_wt,
        },
    }

    report = {
        "status": "EXPLORATORY_UNREGISTERED",
        "exploratory_only": True,
        "test": "TEST_D_LIKE_FOR_LIKE_PLAIN_CE_L2_23",
        "stage1_module_sha256": s1.stage1_module_sha256(),
        "gpu_parity_guard": gpu_guard,
        "elapsed_sec": round(time.time() - t0, 1),
        "toggle_guards_verified_count": len(toggle_guards),
        "all_toggle_guards_passed": all(g["verified"] for g in toggle_guards),
        "D0_stage1_per_group_sq_fro_audit": d0_summary,
        "D1_train_diagnostics": d1_diags,
        "D1_per_group_fro_audit": d1_group_audit,
        "D2_per_group_scale_factors": d2_group_scales,
        "D2_post_scale_per_group_fro_audit": d2_post_scale_audit,
        "locked_verdict": verdict,
        "main_table_by_set": unified_table,
    }
    args.out_json.write_text(json.dumps(report, indent=2))
    print(f"[TEST_D DONE] ratio_nm={ratio_nm} loc_explains_nm={loc_explains_nm} | saved -> {args.out_json}", flush=True)


if __name__ == "__main__":
    main()
