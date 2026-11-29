"""Phase A Loss-Gain Isolation — Stage 2 Tier 1 (14 One-Ingredient & Depth-Isolation Arms x 5 Seeds, STOP Before Tier 2).

Implements Section 4 Tier 1 + Pre-Run Fixes 1-4 + Promoted Depth-Isolation Arms (logged in `prereg_missing_part.md`):
  - Reuses Stage 1's saved `stage1_ref_cache.json` (`base`, `true`, `shuf`, per-seed `fros_true` & `fros_shuf`).
  - Original 8 Tier 1 arms (all 5 seeds 101..105):
      1. `shuf_global_norm_matched`       — global shuffle on up to 240-step schedule matched to `true` Frobenius norm
      2. `true_at_norm_037`               — true arm stopped at `shuf` Frobenius norm
      3. `shuf_within_canon`              — targets permuted strictly within (canon, checkpoint position)
      4. `canon_mean_targets`             — single-z-score cell mean (`normalize_targets=False`)
      5. `passage_residual_targets`       — single-z-score `A_z - canon_mean` (`normalize_targets=False`)
      6. `single_teacher_best`            — `mistral7b` 256-dim PCA (#1 blind-r2 on world myth)
      7. `single_teacher_llama31_8b`      — `llama31_8b` 256-dim PCA (#1 blind-r2 on code)
      8. `lexical_targets`                — prefix TF-IDF projected to 256 dims via SVD
  - 6 Promoted Depth-Isolation Tier 1 arms (60 steps, 5 seeds 101..105 each; untaught-row anchor rule preserved):
      9.  `depth_22_only`                      — All-4 5-family GCCA target at 22% (block 6 of 28) only
      10. `depth_30_only`                      — All-4 5-family GCCA target at 30% (block 8 of 28) only
      11. `depth_50_only`                      — All-4 5-family GCCA target at 50% (block 14 of 28) only
      12. `depth_70_only`                      — All-4 5-family GCCA target at 70% (block 19 of 28) only
      13. `depth_85_only`                      — All-4 5-family GCCA target at 85% (block 23 of 28) only
      14. `depth_30_only_single_teacher_best`  — `mistral7b` target at 30% (block 8 of 28) only
  - Caches each (arm, seed) adapter, train diag, AND canonical FP32 eval JSON so partial-queue resumption
    (e.g. adding `depth_22_only` after Mac MLX extraction completes) performs ZERO redundant GPU work!
  - Reports across ALL 13 text sets/views: recovery ratio `R`, update Frobenius norm, token KL from base,
    **loss change per unit of token KL** (benefit per unit of output shift, raw & cv2), dual CIs for
    `true - single_teacher_*` and `depth_30_only - depth_30_only_single_teacher_best`, plus the pre-stated
    Section 6 & depth readings. STOPS strictly before Tier 2!
"""
import argparse
import gc
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch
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
import run_dev_code_cuda as base258  # noqa: E402
import run_phase_a_isolation_stage1_cuda as s1  # noqa: E402

SEEDS = s1.SEEDS
DEPTHS = (30, 50, 70, 85)


def build_canon_cell_maps(pt_canon_id, pt_pos_idx):
    cells = {}
    for idx, (c, p) in enumerate(zip(pt_canon_id.tolist(), pt_pos_idx.tolist())):
        cells.setdefault((c, p), []).append(idx)
    return {k: np.asarray(v, dtype=np.int64) for k, v in cells.items()}


def make_canon_mean_and_residual_single_zscore(d_all4, cells):
    """Fix 1: z-score true targets ONCE per depth, then decompose A_z = M_cell + R_passage in that exact space!"""
    cmean, pres, var_rep = {}, {}, {}
    shares_between = []
    for dep in DEPTHS:
        A = d_all4[f"myth5_gcca_{dep}_tr"].astype(np.float64)
        Az = (A - A.mean(axis=0, keepdims=True)) / (A.std(axis=0, keepdims=True) + 1e-6)
        M = np.zeros_like(Az)
        for idxs in cells.values():
            M[idxs] = Az[idxs].mean(axis=0, keepdims=True)
        R = Az - M
        tot_var = float(np.sum((Az - Az.mean(axis=0, keepdims=True)) ** 2))
        btw_var = float(np.sum((M - Az.mean(axis=0, keepdims=True)) ** 2))
        wth_var = float(np.sum(R ** 2))
        share_b = btw_var / max(1e-12, tot_var)
        share_w = wth_var / max(1e-12, tot_var)
        shares_between.append(share_b)
        var_rep[f"depth_{dep}"] = {
            "between_cell_var_share": round(share_b, 5),
            "within_cell_residual_var_share": round(share_w, 5),
            "sum_check": round(share_b + share_w, 6),
            "mean_row_norm_Az": round(float(np.linalg.norm(Az, axis=1).mean()), 5),
            "mean_row_norm_canon_mean": round(float(np.linalg.norm(M, axis=1).mean()), 5),
            "mean_row_norm_passage_res": round(float(np.linalg.norm(R, axis=1).mean()), 5),
        }
        cmean[dep] = M.astype(np.float32)
        pres[dep] = R.astype(np.float32)
        print(
            f"[VAR_DECOMP d={dep:2d}%] between_(canon,pos)_cells={100*share_b:.2f}% | "
            f"within_cell_residual={100*share_w:.2f}% | row_norm(Az/M/R)="
            f"{var_rep[f'depth_{dep}']['mean_row_norm_Az']:.2f}/"
            f"{var_rep[f'depth_{dep}']['mean_row_norm_canon_mean']:.2f}/"
            f"{var_rep[f'depth_{dep}']['mean_row_norm_passage_res']:.2f}",
            flush=True,
        )
    var_rep["mean_between_cell_var_share"] = round(float(np.mean(shares_between)), 5)
    return cmean, pres, var_rep


def make_shuf_within_canon(d_all4, cells, seed: int):
    out = {}
    for dep in DEPTHS:
        A = d_all4[f"myth5_gcca_{dep}_tr"].astype(np.float32).copy()
        rng = np.random.default_rng(seed + dep + 7000)
        B = np.empty_like(A)
        for idxs in cells.values():
            B[idxs] = A[rng.permutation(idxs)]
        out[dep] = B
    return out


def count_phase_a_tokens_seen(d_all4, seed: int, hit_step: int, n_code_tr: int):
    """Exact bit-identical replay of `train_phase_a_and_save` RNG to count exact training & pre-warm tokens seen."""
    ids_f, ids_o = d_all4["tr_ids_flat"], d_all4["tr_ids_off"]
    pts_f, pts_o = d_all4["tr_pts_flat"], d_all4["tr_pts_off"]
    n_tot = len(ids_o) - 1
    # Pre-warm: exact `prewarm_mlps_depths` draw with `seed + 888`
    sub_idx = np.random.default_rng(seed + 888).choice(n_tot, size=min(240, n_tot), replace=False)
    prewarm_tok = int(sum(min(512, int(ids_o[i + 1]) - int(ids_o[i])) for i in sub_idx))
    # Optimizer steps: exact `train_phase_a_and_save` RNG consumption
    rng = np.random.default_rng(seed)
    _ = rng.permutation(0)
    _ = rng.permutation(n_code_tr)
    perm = rng.permutation(n_tot)
    cur = 0
    optim_tok = 0
    for _ in range(max(0, int(hit_step))):
        got = 0
        while got < 4:
            if cur >= len(perm):
                perm, cur = rng.permutation(n_tot), 0
            pi = int(perm[cur]); cur += 1
            n_ids = min(512, int(ids_o[pi + 1]) - int(ids_o[pi]))
            n_pts = int(pts_o[pi + 1]) - int(pts_o[pi])
            if n_ids >= 8 and n_pts >= 3:
                optim_tok += n_ids
                got += 1
    return prewarm_tok, optim_tok


def count_lora_params(state: dict) -> int:
    return int(sum(st["lora_A"].numel() + st["lora_B"].numel() for st in state.values()))


# Exact measured Apple M5 Max (MLX) one-time teacher extraction + PCA/GCCA wall-clock hours on All-4
# (from `extract_5fam_world_myth.log`, `extract_torah_bible_5fam.log`, `extract_logic_and_jung_5fam.log`,
# excluding one-time HuggingFace weight download; updated by `run_phase_a_cost_audit_and_merge.py` if refined).
ALL4_TEACHER_EXTRACTION_HOURS = {
    "consensus_5fam_full6depth_mlx_m5max": round((831.8 + 408.6 + 426.3 + 1558.2 + 1324.5) / 3600.0, 5),  # 1.26372 hr
    "single_mistral7b_full6depth_mlx_m5max": round(426.3 / 3600.0, 5),                                    # 0.11842 hr
    "single_llama31_8b_full6depth_mlx_m5max": round(408.6 / 3600.0, 5),                                   # 0.11350 hr
    "consensus_5fam_depth22_lazy_mlx_m5max": round(1086.0 / 3600.0, 5),                                   # 0.30167 hr
    "lexical_targets_cpu": 0.0,
}


def classify_depth_reading(r30, r50, r70, r85):
    if any(x is None for x in (r30, r50, r70, r85)):
        return "INDETERMINATE_MISSING_DEPTH"
    if r30 >= 0.8 and r85 <= 0.2:
        return "SHALLOW_DEPTH_EFFECT__MOVE_REPORT_ONLY_GATE_ROWS_AND_CORRECTOR_INPUT_TO_30PCT"
    if r85 >= 0.8 and r30 <= 0.2:
        return "DEEP_LAYER_EFFECT"
    if all(0.15 <= x < 0.85 for x in (r30, r50, r70, r85)):
        return "DEPTHS_CONTRIBUTE_ADDITIVELY"
    return f"MIXED_PATTERN (R30={r30:.3f}, R50={r50:.3f}, R70={r70:.3f}, R85={r85:.3f})"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--allow-missing-depth22",
        action="store_true",
        help="Run and cache the 13 ready Tier 1 arms even if all4_depth22_targets.npz has not arrived from MLX yet (exits before writing final report unless present).",
    )
    args = ap.parse_args()

    t0 = time.time()
    ref_p = OUT_DIR / "stage1_ref_cache.json"
    assert ref_p.exists(), f"Missing Stage 1 ref cache {ref_p} — run Stage 1 first!"
    ref = json.loads(ref_p.read_text())

    paths = ev.default_paths()
    dev = torch.device("cuda")
    tok = AutoTokenizer.from_pretrained(s1.MODEL_ID)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    model = AutoModelForCausalLM.from_pretrained(s1.MODEL_ID, dtype=torch.float32).to(dev)
    model.eval()

    d_c = dict(np.load(EXP258_DIR / "targets_qwen600m_code_lattice_30_50_70.npz", allow_pickle=True))
    d_m_eval = dict(np.load(CACHE / "targets_myth_epic_31b_gpa_gcca.npz", allow_pickle=True))
    d_all4 = dict(np.load(CACHE / "targets_all4_myth_bible_torah_logic_5fam_gcca_gpa.npz", allow_pickle=True))
    aux = dict(np.load(CACHE / "all4_phase_a_isolation_aux.npz", allow_pickle=True))
    d22_p = CACHE / "all4_depth22_targets.npz"
    has_d22 = d22_p.exists()
    d22_tgts = None
    d22_source_label = "pending"
    if has_d22:
        d22_pack = dict(np.load(d22_p, allow_pickle=True))
        d22_tgts = {22: d22_pack["myth5_gcca_22_tr"].astype(np.float32)}
        d22_source_label = str(d22_pack["source_label"].item()) if "source_label" in d22_pack else "all4_5fam_gcca_depth22_block6"
        assert d22_tgts[22].shape[0] == d_all4["myth5_gcca_30_tr"].shape[0], f"depth22 point count mismatch {d22_tgts[22].shape} vs {d_all4['myth5_gcca_30_tr'].shape}"
    elif not args.allow_missing_depth22:
        raise FileNotFoundError(f"Missing {d22_p}; pass --allow-missing-depth22 to pre-run the other 13 Tier 1 arms first.")

    sets = s1.load_all_5_sets(tok, base258.EXP257_DATA, paths["plato_dir"], d_c, d_m_eval)
    myth_views = s1.build_held_myth_views(tok, sets["held_myth"][0], d_m_eval)
    view_names = [vn for vn, _, _ in myth_views["views"]] + [sn for sn in sets if sn != "held_myth"]

    cells = build_canon_cell_maps(aux["pt_canon_id"], aux["pt_pos_idx"])
    canon_mean_tgts, passage_res_tgts, var_decomp = make_canon_mean_and_residual_single_zscore(d_all4, cells)
    single_mistral_tgts = {dep: aux[f"single_mistral7b_{dep}_tr"].astype(np.float32) for dep in DEPTHS}
    single_llama_tgts = {dep: aux[f"single_llama31_8b_{dep}_tr"].astype(np.float32) for dep in DEPTHS}
    lexical_tgts = {dep: aux[f"lexical_tfidf256_{dep}_tr"].astype(np.float32) for dep in DEPTHS}

    tier1_arms = [
        "shuf_global_norm_matched",
        "true_at_norm_037",
        "shuf_within_canon",
        "canon_mean_targets",
        "passage_residual_targets",
        "single_teacher_best",
        "single_teacher_llama31_8b",
        "lexical_targets",
        "depth_30_only",
        "depth_50_only",
        "depth_70_only",
        "depth_85_only",
        "depth_30_only_single_teacher_best",
    ]
    if has_d22:
        tier1_arms.insert(8, "depth_22_only")

    fros = {a: [] for a in tier1_arms}
    steps_used = {a: [] for a in tier1_arms}
    train_diags = {a: [] for a in tier1_arms}
    n_code_tr = len(d_c["tr_ids_off"]) - 1

    # 1. Train & save all Tier 1 arms x 5 seeds (reuse saved adapters + diag JSONs if present!)
    for si, sd in enumerate(SEEDS):
        fro_true_s = float(ref["fros_true"][si])
        fro_shuf_s = float(ref["fros_shuf"][si])
        # Tuple: (arm_name, tgts_ovr, shuf_flag, normalize_targets, steps, stop_fro, max_steps, active_depths)
        specs = [
            ("shuf_global_norm_matched", None, True, True, 60, fro_true_s, 240, DEPTHS),
            ("true_at_norm_037", None, False, True, 60, fro_shuf_s, 60, DEPTHS),
            ("shuf_within_canon", make_shuf_within_canon(d_all4, cells, sd), False, True, 60, None, 60, DEPTHS),
            ("canon_mean_targets", canon_mean_tgts, False, False, 60, None, 60, DEPTHS),
            ("passage_residual_targets", passage_res_tgts, False, False, 60, None, 60, DEPTHS),
            ("single_teacher_best", single_mistral_tgts, False, True, 60, None, 60, DEPTHS),
            ("single_teacher_llama31_8b", single_llama_tgts, False, True, 60, None, 60, DEPTHS),
            ("lexical_targets", lexical_tgts, False, True, 60, None, 60, DEPTHS),
            ("depth_30_only", None, False, True, 60, None, 60, (30,)),
            ("depth_50_only", None, False, True, 60, None, 60, (50,)),
            ("depth_70_only", None, False, True, 60, None, 60, (70,)),
            ("depth_85_only", None, False, True, 60, None, 60, (85,)),
            ("depth_30_only_single_teacher_best", {30: single_mistral_tgts[30]}, False, True, 60, None, 60, (30,)),
        ]
        if has_d22:
            specs.insert(8, ("depth_22_only", d22_tgts, False, True, 60, None, 60, (22,)))

        for aname, tgts_ovr, shuf_flag, norm_t, n_steps, stop_f, max_s, act_d in specs:
            ap = ADAPTER_DIR / f"{aname}_s{sd}.pt"
            dp = ADAPTER_DIR / f"{aname}_s{sd}_diag.json"
            if ap.exists() and dp.exists():
                st = torch.load(ap, map_location="cpu", weights_only=True)
                fro_v = s1.adapter_fro(st); td = json.loads(dp.read_text()); hstep = td.get("hit_step", -1); dt = float(td.get("train_wall_sec", 0.0))
            else:
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats(dev)
                st, fro_v, hstep, td, dt = s1.train_phase_a_and_save(
                    model, tok, d_all4, sd,
                    jpl_tgts_override=tgts_ovr, shuffle_geo=shuf_flag,
                    normalize_targets=norm_t, steps=n_steps, stop_fro=stop_f, max_steps=max_s,
                    n_code_tr=n_code_tr, active_depths=act_d,
                )
                peak_mb = round(float(torch.cuda.max_memory_allocated(dev) / 1e6), 2)
                pw_tok, opt_tok = count_phase_a_tokens_seen(d_all4, sd, hstep, n_code_tr)
                lora_p = count_lora_params(st)
                mlp_p = int(len(act_d) * (2 * 1024 + 1024 * 512 + 512 + 512 * 256 + 256))
                td["active_depths"] = list(act_d)
                td["train_wall_sec"] = round(float(dt), 3)
                td["optimizer_steps"] = int(hstep)
                td["tokens_seen_prewarm"] = int(pw_tok)
                td["tokens_seen_optim"] = int(opt_tok)
                td["tokens_seen_total"] = int(pw_tok + opt_tok)
                td["trainable_params_lora"] = int(lora_p)
                td["trainable_params_mlp"] = int(mlp_p)
                td["trainable_params_total"] = int(lora_p + mlp_p)
                td["peak_gpu_mem_mb"] = peak_mb
                torch.save(st, ap); dp.write_text(json.dumps(td, indent=2))
            fros[aname].append(fro_v); steps_used[aname].append(hstep); train_diags[aname].append({"seed": sd, **td})
            del st
            print(
                f"[T1:TRAIN {aname:33s} s={sd}] d={act_d} fro={fro_v:.5f} step={hstep} | "
                f"pw_cos={td['prewarm_mlp_fit']['mean_cos']:.3f} pw_r2u={td['prewarm_mlp_fit']['mean_r2_unit']:.3f} | "
                f"L0={td['loss_step0']:.4f} L60={td['loss_step60']} Lfin={td['loss_final']:.4f} | "
                f"tok={td.get('tokens_seen_optim')} peakMB={td.get('peak_gpu_mem_mb')} ({dt:.1f}s)",
                flush=True,
            )

    # 2. Capture unwrapped base logits for fail-fast toggle guard, then evaluate all Tier 1 adapters across ALL 13 views!
    s1_sha = s1.stage1_module_sha256()
    print(f"[T1:IMPORT] Loaded Stage 1 module sha256={s1_sha}", flush=True)
    guard_tuple = s1.capture_unwrapped_guard_logits(model, sets["held_myth"][0], pad_id, dev)
    wrappers = s1.attach_lora_wrappers(model, rank=16)
    toggle_guard_res = None
    arm_runs = {a: {vn: [] for vn in view_names} for a in tier1_arms}
    try:
        for sd in SEEDS:
            for aname in tier1_arms:
                ep = ADAPTER_DIR / f"{aname}_s{sd}_eval13.json"
                if ep.exists():
                    all_r_full = json.loads(ep.read_text())
                else:
                    st = torch.load(ADAPTER_DIR / f"{aname}_s{sd}.pt", map_location="cpu", weights_only=True)
                    b_scales = s1.load_adapter_into_wrappers(wrappers, st, dev)
                    if toggle_guard_res is None:
                        toggle_guard_res = s1.verify_lora_toggle_guard(model, wrappers, b_scales, guard_tuple, dev, label=f"T1:{aname}_s{sd}")
                    all_r = s1.eval_all_views_multi_configs_fp32(
                        model, wrappers, b_scales, sets, myth_views, pad_id, dev, [("full", lambda li: 1.0)], batch_size=4, need_kl=True
                    )
                    all_r_full = {vn: all_r[vn]["full"] for vn in view_names}
                    ep.write_text(json.dumps(all_r_full))
                    del st
                for vn in view_names:
                    arm_runs[aname][vn].append({"seed": sd, **all_r_full[vn]})
                print(
                    f"[T1:EVAL  {aname:33s} s={sd}] myth={arm_runs[aname]['held_myth'][-1]['cv2_nll']:.5f} "
                    f"KL={arm_runs[aname]['held_myth'][-1]['token_kl_from_base']:.5f} "
                    f"ody={arm_runs[aname]['held_myth_odyssey'][-1]['cv2_nll']:.5f} "
                    f"pha={arm_runs[aname]['held_myth_phantastes'][-1]['cv2_nll']:.5f} "
                    f"nmask={arm_runs[aname]['held_myth_name_masked'][-1]['cv2_nll']:.5f} "
                    f"code={arm_runs[aname]['code_eval'][-1]['cv2_nll']:.5f}",
                    flush=True,
                )
    finally:
        s1.detach_lora_wrappers(wrappers)
        del wrappers; gc.collect(); torch.cuda.empty_cache()

    if not has_d22:
        print("[STAGE 2 TIER 1] Pre-cached all 13 ready arms (65 adapters + evals)! Waiting for all4_depth22_targets.npz to finish depth_22_only and emit final 14-arm report.", flush=True)
        return

    # 3. Assemble full 14-arm Tier 1 tables across ALL 13 views (incl. loss change per unit of token KL!)
    table_by_set = {}
    for vn in view_names:
        bs = ref["base"][vn]
        tr_rs = ref["true"][vn]
        sh_rs = ref["shuf"][vn]
        by_arm = {}
        for aname in tier1_arms:
            rs = arm_runs[aname][vn]
            raw_per_kl = [(r["nll_T1"] - bs["nll_T1"]) / max(1e-9, r["token_kl_from_base"]) for r in rs]
            cv2_per_kl = [(r["cv2_nll"] - bs["cv2_nll"]) / max(1e-9, r["token_kl_from_base"]) for r in rs]
            by_arm[aname] = {
                "fro": s1.sample_stats(fros[aname]),
                "steps_used": steps_used[aname],
                "token_kl_from_base": s1.sample_stats([r["token_kl_from_base"] for r in rs]),
                "loss_change_per_unit_kl_raw": s1.sample_stats(raw_per_kl),
                "loss_change_per_unit_kl_cv2": s1.sample_stats(cv2_per_kl),
                "nll_T1": s1.sample_stats([r["nll_T1"] for r in rs]),
                "cv2_nll": s1.sample_stats([r["cv2_nll"] for r in rs]),
                "mean_T": round(float(np.mean([0.5 * (r["cv2_T"][0] + r["cv2_T"][1]) for r in rs])), 4),
                "delta_from_base_raw": {
                    "seed_ci": s1.sample_stats([r["nll_T1"] - bs["nll_T1"] for r in rs]),
                    "item_ci": s1.item_boot_nll([r["item_raw_sum"] for r in rs], bs["item_raw_sum"], bs["item_tok"]),
                },
                "delta_from_base_cv2": {
                    "seed_ci": s1.sample_stats([r["cv2_nll"] - bs["cv2_nll"] for r in rs]),
                    "item_ci": s1.item_boot_nll([r["item_cv2_sum"] for r in rs], bs["item_cv2_sum"], bs["item_tok"]),
                },
                "true_minus_arm_raw": {
                    "seed_ci": s1.sample_stats([t["nll_T1"] - r["nll_T1"] for t, r in zip(tr_rs, rs)]),
                    "item_ci": s1.item_boot_nll([t["item_raw_sum"] for t in tr_rs], [r["item_raw_sum"] for r in rs], bs["item_tok"]),
                },
                "true_minus_arm_cv2": {
                    "seed_ci": s1.sample_stats([t["cv2_nll"] - r["cv2_nll"] for t, r in zip(tr_rs, rs)]),
                    "item_ci": s1.item_boot_nll([t["item_cv2_sum"] for t in tr_rs], [r["item_cv2_sum"] for r in rs], bs["item_tok"]),
                },
                "arm_minus_shuf_cv2": {
                    "seed_ci": s1.sample_stats([r["cv2_nll"] - s["cv2_nll"] for r, s in zip(rs, sh_rs)]),
                    "item_ci": s1.item_boot_nll([r["item_cv2_sum"] for r in rs], [s["item_cv2_sum"] for s in sh_rs], bs["item_tok"]),
                },
                "recovery_ratio_cv2": s1.recovery_ratio_boot(
                    [r["item_cv2_sum"] for r in rs], [t["item_cv2_sum"] for t in tr_rs], bs["item_cv2_sum"]
                ),
            }
        # Explicit shallow consensus vs. shallow single-teacher contrast (`depth_30_only - depth_30_only_single_teacher_best`)!
        d30_rs = arm_runs["depth_30_only"][vn]
        d30s_rs = arm_runs["depth_30_only_single_teacher_best"][vn]
        by_arm["depth_30_only"]["consensus_minus_single_at_30_raw"] = {
            "seed_ci": s1.sample_stats([a["nll_T1"] - b["nll_T1"] for a, b in zip(d30_rs, d30s_rs)]),
            "item_ci": s1.item_boot_nll([a["item_raw_sum"] for a in d30_rs], [b["item_raw_sum"] for b in d30s_rs], bs["item_tok"]),
        }
        by_arm["depth_30_only"]["consensus_minus_single_at_30_cv2"] = {
            "seed_ci": s1.sample_stats([a["cv2_nll"] - b["cv2_nll"] for a, b in zip(d30_rs, d30s_rs)]),
            "item_ci": s1.item_boot_nll([a["item_cv2_sum"] for a in d30_rs], [b["item_cv2_sum"] for b in d30s_rs], bs["item_tok"]),
        }
        table_by_set[vn] = by_arm

    # Per-arm training diagnostic summary
    train_diag_summary = {}
    for aname in tier1_arms:
        ds = train_diags[aname]
        train_diag_summary[aname] = {
            "active_depths": ds[0].get("active_depths", list(DEPTHS)),
            "normalize_targets": ds[0]["normalize_targets"],
            "prewarm_mlp_cos": s1.sample_stats([d["prewarm_mlp_fit"]["mean_cos"] for d in ds]),
            "prewarm_mlp_r2_unit": s1.sample_stats([d["prewarm_mlp_fit"]["mean_r2_unit"] for d in ds]),
            "prewarm_mlp_r2_raw": s1.sample_stats([d["prewarm_mlp_fit"]["mean_r2_raw"] for d in ds]),
            "loss_step0": s1.sample_stats([d["loss_step0"] for d in ds if d.get("loss_step0") is not None]),
            "loss_step60": s1.sample_stats([d["loss_step60"] for d in ds if d.get("loss_step60") is not None]) if any(d.get("loss_step60") is not None for d in ds) else None,
            "loss_final": s1.sample_stats([d["loss_final"] for d in ds if d.get("loss_final") is not None]),
            "hit_steps": [d["hit_step"] for d in ds],
            "per_seed": ds,
        }

    # Evaluate pre-stated Section 6 + Depth readings across ALL key views!
    sec6 = {}
    for vn in view_names:
        b = table_by_set[vn]
        r_shuf_nm = b["shuf_global_norm_matched"]["recovery_ratio_cv2"]["R_obs"]
        r_cmean = b["canon_mean_targets"]["recovery_ratio_cv2"]["R_obs"]
        r_shuf_wc = b["shuf_within_canon"]["recovery_ratio_cv2"]["R_obs"]
        r_pres = b["passage_residual_targets"]["recovery_ratio_cv2"]["R_obs"]
        r_lex = b["lexical_targets"]["recovery_ratio_cv2"]["R_obs"]
        r_mis = b["single_teacher_best"]["recovery_ratio_cv2"]["R_obs"]
        r_lla = b["single_teacher_llama31_8b"]["recovery_ratio_cv2"]["R_obs"]
        r_d22 = b["depth_22_only"]["recovery_ratio_cv2"]["R_obs"]
        r_d30 = b["depth_30_only"]["recovery_ratio_cv2"]["R_obs"]
        r_d50 = b["depth_50_only"]["recovery_ratio_cv2"]["R_obs"]
        r_d70 = b["depth_70_only"]["recovery_ratio_cv2"]["R_obs"]
        r_d85 = b["depth_85_only"]["recovery_ratio_cv2"]["R_obs"]
        r_d30s = b["depth_30_only_single_teacher_best"]["recovery_ratio_cv2"]["R_obs"]
        tmm = b["single_teacher_best"]["true_minus_arm_cv2"]
        tml = b["single_teacher_llama31_8b"]["true_minus_arm_cv2"]
        d30c = b["depth_30_only"]["consensus_minus_single_at_30_cv2"]
        beats_mis = bool(tmm["seed_ci"]["excludes_zero"] and tmm["item_ci"]["excludes_zero"] and tmm["seed_ci"]["mean"] < 0.0)
        beats_lla = bool(tml["seed_ci"]["excludes_zero"] and tml["item_ci"]["excludes_zero"] and tml["seed_ci"]["mean"] < 0.0)
        d30_beats_single = bool(d30c["seed_ci"]["excludes_zero"] and d30c["item_ci"]["excludes_zero"] and d30c["seed_ci"]["mean"] < 0.0)
        depth_call = classify_depth_reading(r_d30, r_d50, r_d70, r_d85)
        sec6[vn] = {
            "shuf_global_norm_matched_recovers_ge_0.8": bool(r_shuf_nm is not None and r_shuf_nm >= 0.8),
            "canon_mean_recovers_ge_0.8": bool(r_cmean is not None and r_cmean >= 0.8),
            "shuf_within_canon_recovers_ge_0.8": bool(r_shuf_wc is not None and r_shuf_wc >= 0.8),
            "passage_residual_recovers_ge_0.8": bool(r_pres is not None and r_pres >= 0.8),
            "lexical_targets_recovers_ge_0.8": bool(r_lex is not None and r_lex >= 0.8),
            "single_teacher_best_mistral_recovers_ge_0.8": bool(r_mis is not None and r_mis >= 0.8),
            "single_teacher_llama31_recovers_ge_0.8": bool(r_lla is not None and r_lla >= 0.8),
            "true_beats_single_mistral_dual_ci_neg": beats_mis,
            "true_beats_single_llama31_dual_ci_neg": beats_lla,
            "true_beats_both_single_teachers_dual_ci_neg": bool(beats_mis and beats_lla),
            "depth_30_consensus_beats_single_dual_ci_neg": d30_beats_single,
            "depth_isolation_pre_stated_call": depth_call,
            "depth_R_ladder_cv2": {"d22": r_d22, "d30": r_d30, "d50": r_d50, "d70": r_d70, "d85": r_d85, "d30_single_mistral": r_d30s},
            "R_summary": {a: table_by_set[vn][a]["recovery_ratio_cv2"] for a in tier1_arms},
        }
        if vn in ("held_myth", "held_myth_odyssey", "held_myth_phantastes", "held_myth_name_masked", "code_eval", "modern_natural_prose", "brand_new_unfamiliar"):
            print(
                f"[SEC6:{vn:22s}] R(d22={r_d22}, d30={r_d30}, d50={r_d50}, d70={r_d70}, d85={r_d85}, d30_mis={r_d30s}) | "
                f"d30_vs_s={d30_beats_single} | depth_call={depth_call}",
                flush=True,
            )

    # Per-arm training cost accounting + effect per unit cost (held_myth gain / train_sec & / teacher_hr amortized over N=1,10,100)
    cost_accounting = {}
    for aname in tier1_arms:
        ds = train_diags[aname]
        t_secs = [float(d.get("train_wall_sec", 0.0)) for d in ds]
        opt_steps = [int(d.get("optimizer_steps", d.get("hit_step", 60))) for d in ds]
        tok_opt = [int(d.get("tokens_seen_optim", 0)) for d in ds]
        tok_pw = [int(d.get("tokens_seen_prewarm", 0)) for d in ds]
        peak_mb = [float(d.get("peak_gpu_mem_mb", 0.0)) for d in ds]
        # Teacher-extraction hours corresponding to this arm's target family
        if aname in ("single_teacher_best", "depth_30_only_single_teacher_best"):
            t_hr = ALL4_TEACHER_EXTRACTION_HOURS["single_mistral7b_full6depth_mlx_m5max"]
        elif aname == "single_teacher_llama31_8b":
            t_hr = ALL4_TEACHER_EXTRACTION_HOURS["single_llama31_8b_full6depth_mlx_m5max"]
        elif aname == "lexical_targets":
            t_hr = 0.0
        elif aname == "depth_22_only":
            t_hr = ALL4_TEACHER_EXTRACTION_HOURS["consensus_5fam_depth22_lazy_mlx_m5max"]
        else:
            t_hr = ALL4_TEACHER_EXTRACTION_HOURS["consensus_5fam_full6depth_mlx_m5max"]
        myth_gain = -float(table_by_set["held_myth"][aname]["delta_from_base_cv2"]["seed_ci"]["mean"])
        wt2_cost = float(table_by_set["wikitext2"][aname]["delta_from_base_cv2"]["seed_ci"]["mean"])
        mean_sec = float(np.mean(t_secs)) if t_secs else 0.0
        cost_accounting[aname] = {
            "train_wall_sec": s1.sample_stats(t_secs),
            "optimizer_steps": s1.sample_stats(opt_steps),
            "tokens_seen_optim": s1.sample_stats(tok_opt),
            "tokens_seen_prewarm": s1.sample_stats(tok_pw),
            "tokens_seen_total": s1.sample_stats([a + b for a, b in zip(tok_opt, tok_pw)]),
            "trainable_params_lora": ds[0].get("trainable_params_lora"),
            "trainable_params_mlp": ds[0].get("trainable_params_mlp"),
            "trainable_params_total": ds[0].get("trainable_params_total"),
            "peak_gpu_mem_mb": s1.sample_stats(peak_mb),
            "one_time_teacher_extraction_hours": t_hr,
            "held_myth_gain_cv2_nats": round(myth_gain, 6),
            "wikitext2_cost_cv2_nats": round(wt2_cost, 6),
            "held_myth_gain_per_unit_wt2_cost": round(myth_gain / wt2_cost, 4) if wt2_cost > 1e-9 else None,
            "held_myth_gain_per_train_sec": round(myth_gain / mean_sec, 6) if mean_sec > 1e-9 else None,
            "held_myth_gain_per_teacher_hr_amortized_N": {
                f"N_{N}": round(myth_gain / (t_hr / float(N)), 5) if t_hr > 1e-9 else None
                for N in (1, 10, 100)
            },
            "per_seed": [
                {
                    "seed": d["seed"],
                    "train_wall_sec": d.get("train_wall_sec"),
                    "optimizer_steps": d.get("optimizer_steps", d.get("hit_step")),
                    "tokens_seen_optim": d.get("tokens_seen_optim"),
                    "tokens_seen_prewarm": d.get("tokens_seen_prewarm"),
                    "trainable_params_total": d.get("trainable_params_total"),
                    "peak_gpu_mem_mb": d.get("peak_gpu_mem_mb"),
                }
                for d in ds
            ],
        }

    report = {
        "stage": "phase_a_isolation_stage2_tier1",
        "stage1_module_sha256": s1_sha,
        "toggle_guard": toggle_guard_res,
        "stop_before_tier2_enforced": True,
        "single_teacher_best_family": "mistral7b (highest blind r2 in world_myth_5fam_blind_oof_report.json: 0.52645 across 4 depths)",
        "single_teacher_promoted_to_tier1": "llama31_8b (leads code blind r2: 0.63-0.69 vs mistral 0.40-0.56)",
        "depth_22_source_label": d22_source_label,
        "promoted_depth_arms_in_tier1": [
            "depth_22_only", "depth_30_only", "depth_50_only", "depth_70_only", "depth_85_only", "depth_30_only_single_teacher_best"
        ],
        "shuf_global_norm_matched_schedule_note": (
            "shuf_global_norm_matched trains on up to a 240-step schedule (steps 0..59 use the identical 60-step "
            "cosine schedule as pure_shuf_all4_mega_4d, followed by steady lr_mul=0.50 continuation up to step 240 "
            "until Frobenius norm equals pure_jpl_all4_mega_4d on each seed; exact hit_step logged per seed)."
        ),
        "target_variance_decomposition_by_depth": var_decomp,
        "train_diagnostics_by_arm": train_diag_summary,
        "one_time_teacher_extraction_hours_reference": ALL4_TEACHER_EXTRACTION_HOURS,
        "cost_accounting_by_arm": cost_accounting,
        "evaluator_sha256": ev.evaluator_sha256(),
        "seeds": SEEDS,
        "tier1_arms": tier1_arms,
        "text_sets_and_views": view_names,
        "table_by_set": table_by_set,
        "section6_pre_stated_readings": sec6,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    out_p = OUT_DIR / "phase_a_isolation_stage2_tier1_report.json"
    out_p.write_text(json.dumps(report, indent=2))
    print(f"[STAGE 2 TIER 1] ALL DONE (14 arms) in {time.time()-t0:.1f}s! Saved {out_p} — STOPPING FOR REVIEW BEFORE TIER 2!", flush=True)


if __name__ == "__main__":
    main()
