"""Exploratory Amendment: Joint `ce_plus_jpl` and `ce_plus_shuf` on All-4 (`d_all4`).

STATUS: EXPLORATORY_UNREGISTERED. Committed prior to execution. Queued behind Phase A Tier 1.
Dated pre-run amendment recorded in `v4_reasoning_unlock/prereg_missing_part.md` (2026-11-29T06:55-08:00).

Confirmed from `run_phase_a_isolation_stage1_cuda.py`: `plain_ce_all4_wt2_matched` and
`plain_ce_all4_norm054_matched` train on `d_all4`, the exact same passages as `pure_jpl_all4_mega_4d`.

Trains two joint arms across 5 paired seeds (`101..105`), exact same `d_all4` data, exact same
LoRA placement (`blocks 2..27`, `o_proj`/`down_proj`, `r=16`, `alpha=16`), fixed weights
`L = 1.0 * L_CE + 0.40 * L_JPL_4d` (matching Stage 1's exact `jpl_w = 0.40`):
  1. `ce_plus_jpl`  (true 5-family 4-depth GCCA targets)
  2. `ce_plus_shuf` (shuffled targets; controls for "any auxiliary loss")

Each arm is evaluated at TWO separate matchings against Stage 1 `plain_ce` alone:
  (a) Matched Frobenius norm (`*_norm054_matched`, per-seed matched to `pure_jpl_all4_mega_4d`,
      compared directly against `plain_ce_all4_norm054_matched`).
  (b) Matched `wikitext2` cost (`*_wt2_matched`, calibrated strictly on seed 101 `wikitext2` cv2
      only to match Stage 1 `plain_ce_all4_wt2_matched` / `pure_jpl` wt2 delta, compared directly
      against `plain_ce_all4_wt2_matched`).

Pre-stated decision rule:
  Alignment adds information beyond the text ONLY IF `ce_plus_jpl` beats `plain_ce` alone AND
  beats `ce_plus_shuf` on `held_myth` with BOTH 5-seed paired t-CI and 10k item-bootstrap CI
  excluding zero, without a larger `wikitext2` or `code_eval` cost.

Difference from earlier `Exp 260` (`exp260_ce_plus_gpa_gcca_summary.json`):
  Exp 260 trained on Python code (3-family 30/50/70%) without Frobenius-norm or `wikitext2`-cost
  matching (where plain CE beat CE+GPA on both `dev_code` and `wikitext2`). This experiment tests
  `CE + JPL` on All-4 5-family 4-depth prose/myth (`d_all4`) with exact Frobenius-norm and
  `wikitext2`-cost matching, temperature-scaled `cv2` NLL across all 13 Stage 1 views, and full
  referee cost accounting.
"""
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
import run_phase_a_isolation_stage2_tier1_cuda as t1  # noqa: E402

SEEDS = s1.SEEDS
DEPTHS = (30, 50, 70, 85)
CE_W = 1.0
JPL_W = 0.40  # exact fixed weight from Stage 1 `train_phase_a_and_save`
WT2_STEP_GRID = (2, 4, 6, 8, 10, 12, 16, 20, 24)


def train_ce_plus_jpl_all4(
    model, tok, d_all4, pad_id: int, dev, seed: int, shuffle_geo: bool,
    stop_fro: float = None, stop_step: int = None, max_steps: int = 60,
):
    """Joint CE + 4-depth JPL alignment on exact `d_all4` batches (`L = 1.0*CE + 0.40*JPL`)."""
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
    lora_params = int(sum(p.numel() for p in train_params))

    jpl_tgts, jpl_mlps = {}, {}
    mlp_params = 0
    for dep in DEPTHS:
        am = d_all4[f"myth5_gcca_{dep}_tr"].astype(np.float32)
        am = (am - am.mean(0, keepdims=True)) / (am.std(0, keepdims=True) + 1e-6)
        if shuffle_geo:
            am = am[np.random.default_rng(seed + dep + 500).permutation(len(am))]
        jpl_tgts[dep] = am
        mm = p2.DiscardableTransitionMLP(d_in=1024, d_hid=512, d_out=am.shape[1]).to(dev)
        jpl_mlps[dep] = mm
        ps = list(mm.parameters())
        train_params.extend(ps)
        mlp_params += int(sum(p.numel() for p in ps))

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(dev)
    s4d.prewarm_mlps_depths(model, wrappers_raw, d_all4, jpl_tgts, jpl_mlps, DEPTHS, pad_id, dev, seed + 888)
    for _, _, _, w in wrappers_raw:
        w.enabled = True

    opt = torch.optim.AdamW(train_params, lr=1.5e-4, weight_decay=0.01, betas=(0.9, 0.95))
    ids_f, ids_o = d_all4["tr_ids_flat"], d_all4["tr_ids_off"]
    pts_f, pts_o = d_all4["tr_pts_flat"], d_all4["tr_pts_off"]
    n_tot = len(ids_o) - 1
    rng = np.random.default_rng(seed)
    perm, cur = rng.permutation(n_tot), 0
    sub_idx = np.random.default_rng(seed + 888).choice(n_tot, size=min(240, n_tot), replace=False)
    tokens_prewarm = int(sum(min(512, int(ids_o[i + 1]) - int(ids_o[i])) for i in sub_idx))
    tokens_optim = 0
    hit_step = max_steps
    ce_first = ce_last = jpl_first = jpl_last = None

    cap = {}
    hks = [
        model.model.layers[s4d.LAYERS_4D[dep]].register_forward_hook(
            lambda _m, _i, out, idx=s4d.LAYERS_4D[dep]: cap.__setitem__(idx, out[0] if isinstance(out, tuple) else out)
        )
        for dep in DEPTHS
    ]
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
                pts = np.clip(pts_f[int(pts_o[pi]):int(pts_o[pi + 1])].astype(np.int64), 0, len(ids) - 1)
                if len(ids) >= 8 and len(pts) >= 3:
                    batch.append((ids, pts, {dep: jpl_tgts[dep][int(pts_o[pi]):int(pts_o[pi + 1])] for dep in DEPTHS}))
                    tokens_optim += len(ids)

            ml = max(len(x[0]) for x in batch)
            inp = torch.full((len(batch), ml), pad_id, dtype=torch.long, device=dev)
            att = torch.zeros((len(batch), ml), dtype=torch.long, device=dev)
            lbl = torch.full((len(batch), ml), -100, dtype=torch.long, device=dev)
            for bi, (ids, _, _) in enumerate(batch):
                inp[bi, :len(ids)] = torch.from_numpy(ids).to(dev)
                att[bi, :len(ids)] = 1
                lbl[bi, :len(ids)] = torch.from_numpy(ids).to(dev)

            cap.clear()
            with torch.autocast("cuda", dtype=torch.bfloat16):
                lg = model(input_ids=inp, attention_mask=att, use_cache=False).logits
            loss_ce = F.cross_entropy(lg[:, :-1, :].float().reshape(-1, lg.size(-1)), lbl[:, 1:].reshape(-1), ignore_index=-100)
            loss_jpl = inp.new_tensor(0.0, dtype=torch.float32)
            for dep in DEPTHS:
                li = s4d.LAYERS_4D[dep]
                dh = torch.cat([cap[li][bi, pts, :].float()[1:] - cap[li][bi, pts, :].float()[:-1] for bi, (_, pts, _) in enumerate(batch)], dim=0)
                dz = torch.cat([torch.from_numpy(ts[dep]).to(dev)[1:] - torch.from_numpy(ts[dep]).to(dev)[:-1] for _, _, ts in batch], dim=0)
                pred = jpl_mlps[dep](dh)
                loss_jpl = loss_jpl + ((1.0 - F.cosine_similarity(pred, dz, dim=-1).mean()) + F.mse_loss(F.normalize(pred, dim=-1), F.normalize(dz, dim=-1))) / float(len(DEPTHS))

            loss = CE_W * loss_ce + JPL_W * loss_jpl
            if step == 1:
                ce_first, jpl_first = round(float(loss_ce.item()), 6), round(float(loss_jpl.item()), 6)
            ce_last, jpl_last = round(float(loss_ce.item()), 6), round(float(loss_jpl.item()), 6)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(train_params, 1.0)
            opt.step()

            if stop_step is not None and step >= stop_step:
                hit_step = step
                break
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
                    hit_step = step
                    break

        peak_mb = round(float(torch.cuda.max_memory_allocated(dev) / 1e6), 2)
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
        diag = {
            "ce_w": CE_W,
            "jpl_w": JPL_W,
            "shuffle_geo": bool(shuffle_geo),
            "optimizer_steps": int(hit_step),
            "tokens_seen_prewarm": tokens_prewarm,
            "tokens_seen_optim": int(tokens_optim),
            "tokens_seen_total": int(tokens_prewarm + tokens_optim),
            "trainable_params_lora": lora_params,
            "trainable_params_mlp": mlp_params,
            "trainable_params_total": int(lora_params + mlp_params),
            "peak_gpu_mem_mb": peak_mb,
            "train_wall_sec": round(time.time() - t0, 3),
            "ce_step1": ce_first,
            "ce_final": ce_last,
            "jpl_step1": jpl_first,
            "jpl_final": jpl_last,
            "fro_final": round(math.sqrt(fro_sq), 5),
        }
        return state, round(math.sqrt(fro_sq), 5), diag
    except Exception:
        for _, parent, attr, w in wrappers_raw:
            setattr(parent, attr, w.base)
        raise
    finally:
        for h in hks:
            h.remove()
        del wrappers_raw, jpl_mlps, opt
        gc.collect()
        torch.cuda.empty_cache()


def main():
    t0 = time.time()
    s1_path = OUT_DIR / "phase_a_isolation_stage1_report.json"
    ref_path = OUT_DIR / "stage1_ref_cache.json"
    assert s1_path.exists() and ref_path.exists(), f"Requires completed Stage 1 report & ref cache in {OUT_DIR}!"
    s1_rep = json.loads(s1_path.read_text())
    ref = json.loads(ref_path.read_text())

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

    true_fros = list(ref["fros_true"])
    base_wt2_cv2 = float(s1_rep["main_table_by_set"]["wikitext2"]["base"]["cv2_nll"])
    target_wt2_delta = float(s1_rep["main_table_by_set"]["wikitext2"]["by_arm"]["plain_ce_all4_wt2_matched"]["delta_from_base_cv2"]["seed_ci"]["mean"])
    print(f"[CE+JPL] target_wt2_delta (plain_ce_wt2_matched)={target_wt2_delta:+.6f} | fro_true={true_fros}", flush=True)

    # 1. Calibrate wt2-matched stop_step on seed 101 strictly using wikitext2 ONLY (zero peek at held_myth or code_eval!)
    wt2_sq, wt2_gr = sets["wikitext2"]
    chosen_step = {}
    wt2_calib = {}
    for label, shuf_flag in (("ce_plus_jpl", False), ("ce_plus_shuf", True)):
        wt2_calib[label] = {}
        best_s, best_err = 8, 1e9
        for stp in WT2_STEP_GRID:
            st, fro_v, _ = train_ce_plus_jpl_all4(model, tok, d_all4, pad_id, dev, seed=101, shuffle_geo=shuf_flag, stop_step=stp, max_steps=60)
            wrappers = s1.attach_lora_wrappers(model, rank=16)
            try:
                b_sc = s1.load_adapter_into_wrappers(wrappers, st, dev)
                rw = s1.eval_set_multi_configs_fp32(model, wrappers, b_sc, wt2_sq, wt2_gr, pad_id, dev, [("full", lambda li: 1.0)], batch_size=4, need_kl=False)["full"]
                dw = rw["cv2_nll"] - base_wt2_cv2
            finally:
                s1.detach_lora_wrappers(wrappers)
            wt2_calib[label][f"step_{stp}"] = {"fro": fro_v, "wt2_delta_cv2": round(dw, 6)}
            if abs(dw - target_wt2_delta) < best_err:
                best_err = abs(dw - target_wt2_delta)
                best_s = stp
            del st
            print(f"  [CALIB_WT2 {label:12s} step={stp:2d}] fro={fro_v:.5f} wt2_delta={dw:+.6f} (target={target_wt2_delta:+.6f})", flush=True)
        chosen_step[label] = best_s
    print(f"[CE+JPL] Chosen wt2-matched steps: {chosen_step}", flush=True)

    # 2. Train all 4 arms x 5 seeds (`ce_plus_jpl` & `ce_plus_shuf` x {norm054_matched, wt2_matched})
    arms_ce = (
        ("ce_plus_jpl_norm054_matched", False, "norm"),
        ("ce_plus_shuf_norm054_matched", True, "norm"),
        ("ce_plus_jpl_wt2_matched", False, "wt2"),
        ("ce_plus_shuf_wt2_matched", True, "wt2"),
    )
    train_diags = {a: [] for a, _, _ in arms_ce}
    for si, sd in enumerate(SEEDS):
        for aname, shuf_flag, mode in arms_ce:
            ap = ADAPTER_DIR / f"{aname}_s{sd}.pt"
            dp = ADAPTER_DIR / f"{aname}_s{sd}_diag.json"
            if mode == "norm":
                st, fro_v, dg = train_ce_plus_jpl_all4(model, tok, d_all4, pad_id, dev, seed=sd, shuffle_geo=shuf_flag, stop_fro=true_fros[si], max_steps=60)
            else:
                stp = chosen_step["ce_plus_shuf" if shuf_flag else "ce_plus_jpl"]
                st, fro_v, dg = train_ce_plus_jpl_all4(model, tok, d_all4, pad_id, dev, seed=sd, shuffle_geo=shuf_flag, stop_step=stp, max_steps=60)
            torch.save(st, ap); dp.write_text(json.dumps(dg, indent=2))
            train_diags[aname].append({"seed": sd, **dg})
            del st
            print(f"[CE+JPL:TRAIN {aname:30s} s={sd}] step={dg['optimizer_steps']:2d} fro={fro_v:.5f} wall={dg['train_wall_sec']:.1f}s peakMB={dg['peak_gpu_mem_mb']}", flush=True)

    # 3. Canonical FP32 evaluation across all 13 views under `verify_lora_toggle_guard` + paired plain_ce re-eval for exact item sums
    guard_tuple = s1.capture_unwrapped_guard_logits(model, sets["held_myth"][0], pad_id, dev)
    wrappers = s1.attach_lora_wrappers(model, rank=16)
    toggle_guard_res = None
    eval_arms = [a for a, _, _ in arms_ce] + ["plain_ce_all4_norm054_matched", "plain_ce_all4_wt2_matched"]
    arm_runs = {a: {vn: [] for vn in view_names} for a in eval_arms}
    try:
        for sd in SEEDS:
            for aname in eval_arms:
                st = torch.load(ADAPTER_DIR / f"{aname}_s{sd}.pt", map_location="cpu", weights_only=True)
                b_sc = s1.load_adapter_into_wrappers(wrappers, st, dev)
                if toggle_guard_res is None:
                    toggle_guard_res = s1.verify_lora_toggle_guard(model, wrappers, b_sc, guard_tuple, dev, label=f"CEJPL:{aname}_s{sd}")
                all_r = s1.eval_all_views_multi_configs_fp32(
                    model, wrappers, b_sc, sets, myth_views, pad_id, dev, [("full", lambda li: 1.0)], batch_size=4, need_kl=True
                )
                for vn in view_names:
                    arm_runs[aname][vn].append({"seed": sd, **all_r[vn]["full"]})
                print(f"[CE+JPL:EVAL {aname:30s} s={sd}] myth={arm_runs[aname]['held_myth'][-1]['cv2_nll']:.5f} wt2={arm_runs[aname]['wikitext2'][-1]['cv2_nll']:.5f} code={arm_runs[aname]['code_eval'][-1]['cv2_nll']:.5f}", flush=True)
    finally:
        s1.detach_lora_wrappers(wrappers)

    # 4. Assemble paired dual-CI contrasts vs base, vs plain_ce alone, and vs ce_plus_shuf + pre-stated decision call
    base_res = ref["base"]
    def dual_pair(ra, rb, vn):
        toks = base_res[vn]["item_tok"]
        return {
            "seed_ci": s1.sample_stats([a["cv2_nll"] - b["cv2_nll"] for a, b in zip(ra, rb)]),
            "item_ci": s1.item_boot_nll([a["item_cv2_sum"] for a in ra], [b["item_cv2_sum"] for b in rb], toks),
        }

    vs_base = {}
    for aname in eval_arms:
        vs_base[aname] = {}
        for vn in view_names:
            rr = arm_runs[aname][vn]
            bs = base_res[vn]
            vs_base[aname][vn] = {
                "cv2_delta": {
                    "seed_ci": s1.sample_stats([r["cv2_nll"] - bs["cv2_nll"] for r in rr]),
                    "item_ci": s1.item_boot_nll([r["item_cv2_sum"] for r in rr], bs["item_cv2_sum"], bs["item_tok"]),
                },
                "token_kl_from_base": s1.sample_stats([r["token_kl_from_base"] for r in rr]),
            }

    decision_by_matching = {}
    for tag, j_arm, s_arm, c_arm in (
        ("norm054_matched", "ce_plus_jpl_norm054_matched", "ce_plus_shuf_norm054_matched", "plain_ce_all4_norm054_matched"),
        ("wt2_matched", "ce_plus_jpl_wt2_matched", "ce_plus_shuf_wt2_matched", "plain_ce_all4_wt2_matched"),
    ):
        j_minus_ce = {vn: dual_pair(arm_runs[j_arm][vn], arm_runs[c_arm][vn], vn) for vn in view_names}
        j_minus_sh = {vn: dual_pair(arm_runs[j_arm][vn], arm_runs[s_arm][vn], vn) for vn in view_names}
        s_minus_ce = {vn: dual_pair(arm_runs[s_arm][vn], arm_runs[c_arm][vn], vn) for vn in view_names}
        m_ce = j_minus_ce["held_myth"]
        m_sh = j_minus_sh["held_myth"]
        w_ce = j_minus_ce["wikitext2"]
        c_ce = j_minus_ce["code_eval"]
        beats_ce_myth = bool(m_ce["seed_ci"]["excludes_zero"] and m_ce["item_ci"]["excludes_zero"] and m_ce["seed_ci"]["mean"] < 0.0)
        beats_sh_myth = bool(m_sh["seed_ci"]["excludes_zero"] and m_sh["item_ci"]["excludes_zero"] and m_sh["seed_ci"]["mean"] < 0.0)
        no_larger_wt2 = bool(not (w_ce["seed_ci"]["ci95_lo"] > 0.0 or w_ce["item_ci"]["boot_ci95_lo"] > 0.0))
        no_larger_code = bool(not (c_ce["seed_ci"]["ci95_lo"] > 0.0 or c_ce["item_ci"]["boot_ci95_lo"] > 0.0))
        decision_by_matching[tag] = {
            "ce_plus_jpl_minus_plain_ce": j_minus_ce,
            "ce_plus_jpl_minus_ce_plus_shuf": j_minus_sh,
            "ce_plus_shuf_minus_plain_ce": s_minus_ce,
            "pre_stated_checks": {
                "beats_plain_ce_on_held_myth_dual_ci": beats_ce_myth,
                "beats_ce_plus_shuf_on_held_myth_dual_ci": beats_sh_myth,
                "no_larger_wikitext2_cost": no_larger_wt2,
                "no_larger_code_eval_cost": no_larger_code,
                "wt2_point_mean_le_zero": bool(w_ce["seed_ci"]["mean"] <= 0.0),
                "code_point_mean_le_zero": bool(c_ce["seed_ci"]["mean"] <= 0.0),
                "passes_pre_stated_rule": bool(beats_ce_myth and beats_sh_myth and no_larger_wt2 and no_larger_code),
            },
        }

    report = {
        "status": "EXPLORATORY_UNREGISTERED",
        "exploratory_only": True,
        "prereg_amendment_timestamp": "2026-11-29T06:55-08:00",
        "loss_weights_fixed_in_advance": {"ce_w": CE_W, "jpl_w": JPL_W},
        "stage1_module_sha256": hashlib.sha256(Path(s1.__file__).read_bytes()).hexdigest(),
        "toggle_guard": toggle_guard_res,
        "wt2_step_calibration_seed101": {"target_wt2_delta": round(target_wt2_delta, 6), "chosen_steps": chosen_step, "grid": wt2_calib},
        "train_cost_and_diags": train_diags,
        "vs_base": vs_base,
        "decision_by_matching": decision_by_matching,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    out_p = OUT_DIR / "exploratory_ce_plus_jpl_all4_report.json"
    out_p.write_text(json.dumps(report, separators=(",", ":")))
    print(f"\n[DONE] Wrote {out_p} ({out_p.stat().st_size / 1e6:.2f} MB) in {report['elapsed_sec']}s", flush=True)


if __name__ == "__main__":
    main()
