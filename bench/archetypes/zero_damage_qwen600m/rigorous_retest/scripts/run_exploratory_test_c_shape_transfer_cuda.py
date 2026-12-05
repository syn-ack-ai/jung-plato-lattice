"""Exploratory Test C (Evaluation Only): Did the Shape Transfer on Unseen Text?

STATUS: EXPLORATORY_UNREGISTERED. Committed prior to execution.
Order: (0) Stage 1 + Tier 1 + Output-KD + ce_plus_jpl/shuf -> (1) Test C -> (2) Test D -> (3) Test B -> (4) Test A -> (5) Test E -> (6) Test F.
HARD GATE: If Test C fails its rule, PAUSE Tests A, B, E, and F and REPORT immediately.

Protocol:
  - Arms (from Stage 1 saved unmerged adapters, `verify_lora_toggle_guard` on every load; also supports
    evaluating Test E arms via `--extra-arms` without duplicating code):
      `base`, `pure_jpl_all4_mega_4d`, `pure_shuf_all4_mega_4d`,
      `plain_ce_all4_norm054_matched`, `plain_ce_all4_wt2_matched` (all 5 seeds 101..105).
  - Text set (explicitly named in `prereg_missing_part.md`):
      Primary: `world_myth_eval_380` (`exp264_world_myth_jung`: 380 held-out Odyssey + Phantastes
        passages, 2,750 read positions, 2,370 neighbouring-read-position steps, 380 passage groups).
        Why not Stage 1 `held_myth` (`targets_myth_epic_31b_gpa_gcca.npz`, 375 passages)? Because that
        older Exp 262 NPZ only stores 3 depths (30/50/70%) and individual blind-judge targets, NOT
        5-teacher consensus targets at 30/50/70/85%.
      Secondary OOD check: `formal_logic_eval_295` (`exp266_formal_logic`: 295 held-out Carroll +
        Spinoza passages, 1,983 read positions, 1,688 steps, 295 passage groups).
  - Zero-leakage target construction (`--phase prep-targets`, CPU):
      Fits 5-teacher 256-dim PCA (`cl.pca_project`), whitened 5-teacher GCCA (`e264.fit_whitened_gcca`,
      primary target matching Stage 1 training), and 5-teacher GPA (`cl.gpa_consensus`, secondary and
      primary for Test E) STRICTLY on training passages ONLY (`2,483` World Myth train passages for
      `world_myth_eval_380`; Formal Logic train passages for `formal_logic_eval_295`), freezes those
      projections, and transforms held-out teacher states. NEVER refits PCA, GCCA, or GPA on held-out text.
  - Fresh 2-fold group-aware Sec. 4.1 transfer maps (`--phase eval`, CUDA):
      At each read depth (30/50/70/85% = blocks 8, 14, 19, 23 of Qwen3-0.6B), extracts student FP32
      hidden states at the read positions WITHOUT using the trained throwaway head, and fits a FRESH
      2-fold group-aware map (passage groups, `seed = 2588`) from student (1024-dim) to 5-teacher
      consensus target (256-dim) under ALL THREE Sec. 4.1 map classes:
        1. `rotation_only_procrustes` (train-fold 256-dim PCA + orthogonal Procrustes, single global scale)
        2. `per_axis_scale_procrustes` (train-fold alternating-min `V_s diag(g) R`)
        3. `ridge` (dual-Gram Ridge with 3-fold inner group CV over `ALPHAS`)
      Evaluated for BOTH:
        - `states`: read-position hidden states `h_i -> z_i`
        - `steps`:  neighbouring read-position steps `h_{i+1} - h_i -> z_{i+1} - z_i` (within passage)
  - Inference & Locked Rule:
      Reports `arm - base` and `true - shuf` with 10,000-draw paired group-bootstrap 95% CIs (plus
      5-seed paired t-CIs alongside).
      Transfer is supported at a read depth iff `true - base > 0` AND `true - shuf > 0` (10k paired
      group-bootstrap 95% CI excluding 0) under BOTH `ridge` AND `rotation_only_procrustes`.
      If `true - shuf` is not supported at ANY read depth (30/50/70/85%), Test C FAILS -> PAUSE
      Tests A, B, E, and F and REPORT.
"""
import argparse
import gc
import json
import os
from pathlib import Path
import sys
import time

import numpy as np

_PARENTS = Path(__file__).resolve().parents
REPO_ROOT = _PARENTS[5] if len(_PARENTS) > 5 else _PARENTS[-1]
SYS_ROOT = Path(os.environ.get("SYSTEMONE_ROOT", str(REPO_ROOT.parent)))
SCRIPT_DIR = Path(__file__).resolve().parent

SEEDS = [101, 102, 103, 104, 105]
DEPTHS = (30, 50, 70, 85)
DEPTH_TO_BLOCK = {30: 8, 50: 14, 70: 19, 85: 23}
TEACHERS_5 = ("gemma4_31b", "qwen38_27b", "inkling2_mini", "llama31_8b", "mistral7b")
STAGE1_ARMS = (
    "pure_jpl_all4_mega_4d",
    "pure_shuf_all4_mega_4d",
    "plain_ce_all4_norm054_matched",
    "plain_ce_all4_wt2_matched",
)


def prep_frozen_eval_targets(out_npz: Path):
    """CPU phase: build frozen train-fitted 5-teacher GCCA & GPA targets on held-out text (ZERO held-out fitting)."""
    for p in (str(SCRIPT_DIR), str(SCRIPT_DIR.parent), str(SYS_ROOT / "exp258_code_lattice"), str(SYS_ROOT / "exp264_world_myth_jung")):
        if p not in sys.path:
            sys.path.insert(0, p)

    import extract_and_align_code_lattice as cl
    import extract_world_myth_5fam_mlx as e264
    from transformers import AutoTokenizer

    qtok = AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B")
    q_enc = lambda s: qtok.encode(s, add_special_tokens=False)

    pack = {}
    meta = {"sets": {}}

    # 1. Primary set: world_myth_eval_380 (exp264_world_myth_jung)
    e264_dir = SYS_ROOT / "exp264_world_myth_jung"
    raw_wm = {k: dict(np.load(e264_dir / "cache" / f"raw_world_myth_{k}.npz", allow_pickle=True)) for k in TEACHERS_5 + ("phi4_mini", "olmo3_7b")}
    wm_tr_rows = e264.stratify_balanced(
        [json.loads(l) for l in open(e264_dir / "data" / "world_myth_train.jsonl") if l.strip()],
        per_work=100,
    )
    wm_ev_rows = [json.loads(l) for l in open(e264_dir / "data" / "world_myth_eval.jsonl") if l.strip()]
    all_k_wm = list(raw_wm.keys())

    def _keep_wm(rows, pfx):
        keep, ids_l, pts_l, ids_o, pts_o, grps, works = [], [], [], [0], [0], [], []
        for i, r in enumerate(rows):
            ns = len(r["segs"])
            ok_m = all(bool(raw_wm[k][f"{pfx}_ok"][i]) and int(raw_wm[k][f"{pfx}_cnt"][i]) == ns for k in all_k_wm)
            q_ids, q_pts = cl.boundary_token_indices(q_enc, r["segs"], allow_merge_tie=True)
            ok = ok_m and (4 <= len(q_ids) <= 512) and (len(q_pts) == ns)
            keep.append(ok)
            if ok:
                ids_l.extend(q_ids); pts_l.extend(q_pts)
                ids_o.append(len(ids_l)); pts_o.append(len(pts_l))
                grps.extend([r["id"]] * ns); works.extend([r["work"]] * ns)
        return (
            np.array(keep, dtype=bool),
            np.array(ids_l, dtype=np.int32), np.array(ids_o, dtype=np.int64),
            np.array(pts_l, dtype=np.int32), np.array(pts_o, dtype=np.int64),
            np.array(grps), np.array(works),
        )

    wm_tr_k, _, _, _, _, _, _ = _keep_wm(wm_tr_rows, "tr")
    wm_ev_k, wm_if, wm_io, wm_pf, wm_po, wm_g, wm_w = _keep_wm(wm_ev_rows, "ev")
    ref_wm = np.load(e264_dir / "targets_world_myth_5fam_gcca_gpa.npz", allow_pickle=True)
    assert np.array_equal(wm_if, ref_wm["ev_ids_flat"]), "world_myth ev_ids_flat parity mismatch!"
    assert np.array_equal(wm_pf, ref_wm["ev_pts_flat"]), "world_myth ev_pts_flat parity mismatch!"

    pack["wm_ev_ids_flat"] = wm_if
    pack["wm_ev_ids_off"] = wm_io
    pack["wm_ev_pts_flat"] = wm_pf
    pack["wm_ev_pts_off"] = wm_po
    pack["wm_ev_pt_groups"] = wm_g
    pack["wm_ev_pt_works"] = wm_w

    for dep in DEPTHS:
        Ztr, Zev = {}, {}
        for k in TEACHERS_5:
            Ztr[k], Zev[k], _ = cl.pca_project(
                cl._slice_keep(raw_wm[k][f"tr_pts_{dep}"], raw_wm[k]["tr_cnt"], raw_wm[k]["tr_ok"], wm_tr_k),
                cl._slice_keep(raw_wm[k][f"ev_pts_{dep}"], raw_wm[k]["ev_cnt"], raw_wm[k]["ev_ok"], wm_ev_k),
                d_out=256,
            )
        gpa_tr, gpa_ev = cl.gpa_consensus([Ztr[k] for k in TEACHERS_5], [Zev[k] for k in TEACHERS_5], n_iters=10)
        gcca_tr, gcca_ev = e264.fit_whitened_gcca([Ztr[k] for k in TEACHERS_5], [Zev[k] for k in TEACHERS_5], d_out=256)
        # Verify train parity against saved targets_world_myth_5fam_gcca_gpa.npz
        err_gpa = float(np.max(np.abs(gpa_tr.astype(np.float32) - ref_wm[f"myth5_gpa_{dep}_tr"])))
        err_gcca = float(np.max(np.abs(np.abs(gcca_tr.astype(np.float32)) - np.abs(ref_wm[f"myth5_gcca_{dep}_tr"]))))
        print(f"[PREP world_myth d={dep}%] n_tr={len(gpa_tr)} n_ev={len(gpa_ev)} | parity max_abs gpa={err_gpa:.2e} gcca={err_gcca:.2e}", flush=True)
        assert err_gpa < 1e-3, f"world_myth GPA train parity failed: {err_gpa}"
        pack[f"wm_gcca5_{dep}_ev"] = gcca_ev.astype(np.float32)
        pack[f"wm_gpa5_{dep}_ev"] = gpa_ev.astype(np.float32)

    meta["sets"]["world_myth_eval_380"] = {
        "n_train_passages": int(wm_tr_k.sum()),
        "n_eval_passages": int(len(wm_io) - 1),
        "n_eval_pts": int(len(wm_pf)),
        "works": sorted(set(wm_w.tolist())),
        "projections_fitted_on": "train_only_zero_held_out_fitting",
    }

    # 2. Secondary OOD check: formal_logic_eval_295 (exp266_formal_logic)
    e266_dir = SYS_ROOT / "exp266_formal_logic"
    if (e266_dir / "cache" / "raw_logic_jung_gemma4_31b.npz").exists():
        raw_lg = {k: dict(np.load(e266_dir / "cache" / f"raw_logic_jung_{k}.npz", allow_pickle=True)) for k in TEACHERS_5 + ("phi4_mini", "olmo3_7b")}
        lg_tr_rows = [json.loads(l) for l in open(e266_dir / "data" / "logic_train.jsonl") if l.strip()]
        lg_ev_rows = [json.loads(l) for l in open(e266_dir / "data" / "logic_eval.jsonl") if l.strip()]
        all_k_lg = list(raw_lg.keys())

        def _keep_lg(rows, pfx):
            keep, ids_l, pts_l, ids_o, pts_o, grps = [], [], [], [0], [0], []
            for i, r in enumerate(rows):
                ns = len(r["segs"])
                ok_m = all(bool(raw_lg[k][f"{pfx}_ok"][i]) and int(raw_lg[k][f"{pfx}_cnt"][i]) == ns for k in all_k_lg)
                q_ids, q_pts = cl.boundary_token_indices(q_enc, r["segs"], allow_merge_tie=True)
                ok = ok_m and (4 <= len(q_ids) <= 512) and (len(q_pts) == ns)
                keep.append(ok)
                if ok:
                    ids_l.extend(q_ids); pts_l.extend(q_pts)
                    ids_o.append(len(ids_l)); pts_o.append(len(pts_l))
                    grps.extend([r["id"]] * ns)
            return (
                np.array(keep, dtype=bool),
                np.array(ids_l, dtype=np.int32), np.array(ids_o, dtype=np.int64),
                np.array(pts_l, dtype=np.int32), np.array(pts_o, dtype=np.int64),
                np.array(grps),
            )

        lg_tr_k, _, _, _, _, _ = _keep_lg(lg_tr_rows, "tr")
        lg_ev_k, lg_if, lg_io, lg_pf, lg_po, lg_g = _keep_lg(lg_ev_rows, "ev")
        pack["lg_ev_ids_flat"] = lg_if
        pack["lg_ev_ids_off"] = lg_io
        pack["lg_ev_pts_flat"] = lg_pf
        pack["lg_ev_pts_off"] = lg_po
        pack["lg_ev_pt_groups"] = lg_g

        for dep in DEPTHS:
            Ztr, Zev = {}, {}
            for k in TEACHERS_5:
                Ztr[k], Zev[k], _ = cl.pca_project(
                    cl._slice_keep(raw_lg[k][f"tr_pts_{dep}"], raw_lg[k]["tr_cnt"], raw_lg[k]["tr_ok"], lg_tr_k),
                    cl._slice_keep(raw_lg[k][f"ev_pts_{dep}"], raw_lg[k]["ev_cnt"], raw_lg[k]["ev_ok"], lg_ev_k),
                    d_out=256,
                )
            gpa_tr, gpa_ev = cl.gpa_consensus([Ztr[k] for k in TEACHERS_5], [Zev[k] for k in TEACHERS_5], n_iters=10)
            gcca_tr, gcca_ev = e264.fit_whitened_gcca([Ztr[k] for k in TEACHERS_5], [Zev[k] for k in TEACHERS_5], d_out=256)
            pack[f"lg_gcca5_{dep}_ev"] = gcca_ev.astype(np.float32)
            pack[f"lg_gpa5_{dep}_ev"] = gpa_ev.astype(np.float32)
            print(f"[PREP formal_logic d={dep}%] n_tr={len(gpa_tr)} n_ev={len(gpa_ev)}", flush=True)

        meta["sets"]["formal_logic_eval_295"] = {
            "n_train_passages": int(lg_tr_k.sum()),
            "n_eval_passages": int(len(lg_io) - 1),
            "n_eval_pts": int(len(lg_pf)),
            "projections_fitted_on": "train_only_zero_held_out_fitting",
        }

    pack["meta_json"] = np.array(json.dumps(meta))
    out_npz.parent.mkdir(parents=True, exist_ok=True)
    cl._atomic_savez(out_npz, **pack)
    print(f"[PREP] Saved frozen train-fitted Test C target bundle -> {out_npz} ({out_npz.stat().st_size / 1e6:.2f} MB)", flush=True)


def build_step_arrays(H: np.ndarray, pts_off: np.ndarray, pt_groups: np.ndarray):
    """Build within-passage neighbouring read-position steps `h_{i+1} - h_i` and aligned passage group IDs."""
    steps_h, step_grps = [], []
    n_pass = len(pts_off) - 1
    for pi in range(n_pass):
        a, b = int(pts_off[pi]), int(pts_off[pi + 1])
        if b - a >= 2:
            steps_h.append(H[a + 1 : b] - H[a : b - 1])
            step_grps.extend(pt_groups[a + 1 : b].tolist())
    return np.concatenate(steps_h, axis=0), step_grps


def score_student_3maps(X: np.ndarray, Y: np.ndarray, grps: list, ul):
    """Exact Section 4.1 2-fold group-aware protocol across all 3 map classes (rotation-only, per-axis-scale, ridge)."""
    X64 = np.asarray(X, dtype=np.float64)
    Y64 = np.asarray(Y, dtype=np.float64)
    folds, uniq, g_ids = ul.make_2fold_groups(grps)
    n_groups = len(uniq)

    # 1. Rotation-only Procrustes (train-fold 256-dim PCA + orthogonal Procrustes, single global scale)
    r_rot = ul.score_oof_procrustes(X64, Y64, folds, g_ids, n_groups, per_axis_scale=False)
    # 2. Per-axis-scale Procrustes (`V_s diag(g) R`, fitted strictly on train fold)
    r_pas = ul.score_oof_procrustes(X64, Y64, folds, g_ids, n_groups, per_axis_scale=True)
    # 3. Ridge (dual Gram + 3-fold inner group CV over ALPHAS)
    grams = {}
    for tf in (0, 1):
        tr, te = folds != tf, folds == tf
        mx = X64[tr].mean(0, keepdims=True)
        Xc_tr = X64[tr] - mx
        Xc_te = X64[te] - mx
        grams[tf] = (Xc_tr @ Xc_tr.T, Xc_te @ Xc_tr.T)
    r_rid = ul.score_oof_ridge_gram(grams, Y64, folds, grps, g_ids, n_groups)
    return {
        "rotation_only_procrustes": r_rot,
        "per_axis_scale_procrustes": r_pas,
        "ridge": r_rid,
    }


def paired_group_boot_multi_seed(res_a_seeds: list, res_b_seeds: list, s1, n_boot=10000, seed=2026):
    """Exact 10k paired group-bootstrap 95% CI over passage groups (averaging paired seeds per group) + 5-seed t-CI.
    `res_a_seeds` / `res_b_seeds` are lists of per-seed metric dicts (len 5, or len 1 for deterministic base)."""
    n_a, n_b = len(res_a_seeds), len(res_b_seeds)
    # Broadcast base (len 1) to match 5 seeds when comparing arm - base
    if n_b == 1 and n_a > 1:
        res_b_seeds = res_b_seeds * n_a
    elif n_a == 1 and n_b > 1:
        res_a_seeds = res_a_seeds * n_b
    assert len(res_a_seeds) == len(res_b_seeds)

    sst = res_a_seeds[0]["g_sst"]
    cnt = res_a_seeds[0]["g_cnt"]
    G = len(cnt)

    a_sse_mean = np.mean([r["g_sse"] for r in res_a_seeds], axis=0)
    b_sse_mean = np.mean([r["g_sse"] for r in res_b_seeds], axis=0)
    a_hit_mean = np.mean([r["g_hit"] for r in res_a_seeds], axis=0)
    b_hit_mean = np.mean([r["g_hit"] for r in res_b_seeds], axis=0)

    obs_r2_a = 1.0 - float(a_sse_mean.sum()) / max(1e-12, float(sst.sum()))
    obs_r2_b = 1.0 - float(b_sse_mean.sum()) / max(1e-12, float(sst.sum()))
    obs_dr2 = obs_r2_a - obs_r2_b
    obs_dt1 = float(a_hit_mean.sum() - b_hit_mean.sum()) / max(1.0, float(cnt.sum()))

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, G, size=(n_boot, G))
    sst_b = np.maximum(1e-12, sst[idx].sum(axis=1))
    cnt_b = np.maximum(1.0, cnt[idx].sum(axis=1))
    dr2_boot = (b_sse_mean[idx].sum(axis=1) - a_sse_mean[idx].sum(axis=1)) / sst_b
    dt1_boot = (a_hit_mean[idx].sum(axis=1) - b_hit_mean[idx].sum(axis=1)) / cnt_b

    r2_lo, r2_hi = np.percentile(dr2_boot, [2.5, 97.5])
    t1_lo, t1_hi = np.percentile(dt1_boot, [2.5, 97.5])
    r2_p = min(1.0, 2.0 * min(float(np.mean(dr2_boot <= 0.0)), float(np.mean(dr2_boot >= 0.0))))
    t1_p = min(1.0, 2.0 * min(float(np.mean(dt1_boot <= 0.0)), float(np.mean(dt1_boot >= 0.0))))

    seed_dr2 = [ra["r2_frob"] - rb["r2_frob"] for ra, rb in zip(res_a_seeds, res_b_seeds)]
    seed_dt1 = [ra["top1"] - rb["top1"] for ra, rb in zip(res_a_seeds, res_b_seeds)]

    return {
        "r2_frob_a": round(obs_r2_a, 5),
        "r2_frob_b": round(obs_r2_b, 5),
        "delta_r2_frob": round(obs_dr2, 5),
        "r2_group_boot_ci95": [round(float(r2_lo), 5), round(float(r2_hi), 5)],
        "r2_group_boot_p": round(max(r2_p, 1.0 / n_boot), 5),
        "r2_group_boot_excludes_zero": bool(r2_lo > 0.0 or r2_hi < 0.0),
        "r2_group_boot_positive_sig": bool(r2_lo > 0.0),
        "r2_paired_seed_ci95": s1.sample_stats(seed_dr2),
        "delta_top1": round(obs_dt1, 5),
        "top1_group_boot_ci95": [round(float(t1_lo), 5), round(float(t1_hi), 5)],
        "top1_group_boot_p": round(max(t1_p, 1.0 / n_boot), 5),
        "top1_group_boot_excludes_zero": bool(t1_lo > 0.0 or t1_hi < 0.0),
        "top1_paired_seed_ci95": s1.sample_stats(seed_dt1),
    }


def extract_student_read_states_fp32(model, ids_flat, ids_off, pts_flat, pts_off, pad_id, dev, batch_size=8):
    """Extract exact FP32 student hidden states at blocks 8, 14, 19, 23 at every read position (NO throwaway head!)."""
    import torch

    model.eval()
    n_pass = len(ids_off) - 1
    out_by_d = {dep: [] for dep in DEPTHS}
    cap = {}
    hks = [
        model.model.layers[DEPTH_TO_BLOCK[dep]].register_forward_hook(
            lambda _m, _i, out, idx=DEPTH_TO_BLOCK[dep]: cap.__setitem__(idx, out[0] if isinstance(out, tuple) else out)
        )
        for dep in DEPTHS
    ]
    try:
        with torch.no_grad():
            for s0 in range(0, n_pass, batch_size):
                s1_i = min(n_pass, s0 + batch_size)
                b_ids, b_pts = [], []
                for pi in range(s0, s1_i):
                    ids = ids_flat[int(ids_off[pi]) : int(ids_off[pi + 1])].astype(np.int64)[:512]
                    pts = np.clip(pts_flat[int(pts_off[pi]) : int(pts_off[pi + 1])].astype(np.int64), 0, len(ids) - 1)
                    b_ids.append(ids); b_pts.append(pts)
                ml = max(len(x) for x in b_ids)
                inp = torch.full((len(b_ids), ml), pad_id, dtype=torch.long, device=dev)
                att = torch.zeros((len(b_ids), ml), dtype=torch.long, device=dev)
                for bi, ids in enumerate(b_ids):
                    inp[bi, : len(ids)] = torch.from_numpy(ids).to(dev)
                    att[bi, : len(ids)] = 1
                cap.clear()
                _ = model.model(input_ids=inp, attention_mask=att, use_cache=False)
                for dep in DEPTHS:
                    li = DEPTH_TO_BLOCK[dep]
                    for bi, pts in enumerate(b_pts):
                        out_by_d[dep].append(cap[li][bi, pts, :].float().cpu().numpy())
                del inp, att
                cap.clear()
    finally:
        for hk in hks:
            hk.remove()
    torch.cuda.empty_cache()
    return {dep: np.concatenate(out_by_d[dep], axis=0) for dep in DEPTHS}


def evaluate_arms_on_test_c(
    model,
    wrappers,
    guard_tuple,
    pad_id,
    dev,
    targets_npz: Path,
    arm_specs: list,
    s1,
    ul,
    target_kinds=("gcca5", "gpa5"),
    eval_sets=("wm", "lg"),
):
    """Core Test C engine (reusable by Test C standalone AND by Test E1/E2!).
    `arm_specs`: list of `(arm_name, [(seed, adapter_path_or_None, scale_mult), ...])`.
    """
    import torch

    dt = dict(np.load(targets_npz, allow_pickle=True))
    set_map = {}
    if "wm" in eval_sets and "wm_ev_ids_flat" in dt:
        set_map["world_myth_eval_380"] = ("wm", dt["wm_ev_ids_flat"], dt["wm_ev_ids_off"], dt["wm_ev_pts_flat"], dt["wm_ev_pts_off"], dt["wm_ev_pt_groups"])
    if "lg" in eval_sets and "lg_ev_ids_flat" in dt:
        set_map["formal_logic_eval_295"] = ("lg", dt["lg_ev_ids_flat"], dt["lg_ev_ids_off"], dt["lg_ev_pts_flat"], dt["lg_ev_pts_off"], dt["lg_ev_pt_groups"])

    # Extract raw scores per set -> target_kind -> rep -> depth -> map_class -> arm -> list[seed_res]
    raw_scores = {}
    toggle_guards = []

    for set_label, (pfx, ids_f, ids_o, pts_f, pts_o, pt_grps) in set_map.items():
        grps_states = pt_grps.tolist()
        # Prebuild frozen target states and steps per target_kind and depth
        tgt_states = {tk: {} for tk in target_kinds}
        tgt_steps = {tk: {} for tk in target_kinds}
        grps_steps = None
        for tk in target_kinds:
            for dep in DEPTHS:
                Z = dt[f"{pfx}_{tk}_{dep}_ev"].astype(np.float64)
                tgt_states[tk][dep] = Z
                dZ, g_st = build_step_arrays(Z, pts_o, pt_grps)
                tgt_steps[tk][dep] = dZ
                if grps_steps is None:
                    grps_steps = g_st

        raw_scores[set_label] = {
            tk: {rep: {dep: {mc: {} for mc in ("rotation_only_procrustes", "per_axis_scale_procrustes", "ridge")} for dep in DEPTHS} for rep in ("states", "steps")}
            for tk in target_kinds
        }

        for arm_name, seed_entries in arm_specs:
            for entry in seed_entries:
                sd, ad_path, scale_mult = entry[0], entry[1], entry[2]
                layer_filter = entry[3] if len(entry) > 3 else None
                if ad_path is None:
                    for _, _, _, _, w in wrappers:
                        w.enabled = False
                else:
                    st = torch.load(ad_path, map_location="cpu", weights_only=True)
                    b_sc = s1.load_adapter_into_wrappers(wrappers, st, dev)
                    tg = s1.verify_lora_toggle_guard(model, wrappers, b_sc, guard_tuple, dev, label=f"C:{set_label}:{arm_name}_s{sd}")
                    toggle_guards.append(tg)
                    for tag, li, _, _, w in wrappers:
                        w.scale = b_sc[tag] * float(scale_mult)
                        w.enabled = True if layer_filter is None else bool(layer_filter(li))
                    del st

                H_by_d = extract_student_read_states_fp32(model, ids_f, ids_o, pts_f, pts_o, pad_id, dev, batch_size=8)
                for dep in DEPTHS:
                    dH, _ = build_step_arrays(H_by_d[dep], pts_o, pt_grps)
                    for tk in target_kinds:
                        sc_s = score_student_3maps(H_by_d[dep], tgt_states[tk][dep], grps_states, ul)
                        sc_d = score_student_3maps(dH, tgt_steps[tk][dep], grps_steps, ul)
                        for mc in ("rotation_only_procrustes", "per_axis_scale_procrustes", "ridge"):
                            raw_scores[set_label][tk]["states"][dep][mc].setdefault(arm_name, []).append(sc_s[mc])
                            raw_scores[set_label][tk]["steps"][dep][mc].setdefault(arm_name, []).append(sc_d[mc])
                print(
                    f"[TEST_C {set_label:22s} {arm_name:28s} s={sd}] "
                    f"gcca5 ridge states d30/50/70/85="
                    + "/".join(f"{raw_scores[set_label]['gcca5']['states'][d]['ridge'][arm_name][-1]['r2_frob']:.4f}" for d in DEPTHS)
                    + " | steps="
                    + "/".join(f"{raw_scores[set_label]['gcca5']['steps'][d]['ridge'][arm_name][-1]['r2_frob']:.4f}" for d in DEPTHS),
                    flush=True,
                )

    return raw_scores, toggle_guards


def summarize_test_c(raw_scores: dict, pair_specs: list, s1):
    """Summarize raw Test C scores into arm_means, arm - base, true - shuf (10k paired group-bootstrap CIs), and locked gate verdict."""
    out = {}
    for set_label, by_tk in raw_scores.items():
        out[set_label] = {}
        for tk, by_rep in by_tk.items():
            out[set_label][tk] = {}
            for rep, by_dep in by_rep.items():
                out[set_label][tk][rep] = {}
                for dep, by_mc in by_dep.items():
                    dep_out = {}
                    for mc, by_arm in by_mc.items():
                        arm_means = {}
                        arm_vs_base = {}
                        for aname, slist in by_arm.items():
                            arm_means[aname] = {
                                "r2_frob_mean": round(float(np.mean([r["r2_frob"] for r in slist])), 5),
                                "top1_mean": round(float(np.mean([r["top1"] for r in slist])), 5),
                                "r2_frob_by_seed": [r["r2_frob"] for r in slist],
                                "top1_by_seed": [r["top1"] for r in slist],
                            }
                            if aname != "base" and "base" in by_arm:
                                arm_vs_base[aname] = paired_group_boot_multi_seed(slist, by_arm["base"], s1, n_boot=10000, seed=2026 + dep)
                        contrasts = {}
                        for cname, a_name, b_name in pair_specs:
                            if a_name in by_arm and b_name in by_arm:
                                contrasts[cname] = paired_group_boot_multi_seed(by_arm[a_name], by_arm[b_name], s1, n_boot=10000, seed=3026 + dep)
                        dep_out[mc] = {
                            "arm_means": arm_means,
                            "arm_minus_base": arm_vs_base,
                            "contrasts": contrasts,
                        }
                    out[set_label][tk][rep][f"d{dep}_L{DEPTH_TO_BLOCK[dep]}"] = dep_out
    return out


def compute_locked_test_c_verdict(summary: dict, primary_set="world_myth_eval_380", primary_tk="gcca5", true_arm="pure_jpl_all4_mega_4d", ts_key="true_minus_shuf"):
    """Locked Test C rule:
    Supported at depth d iff `true - base > 0` AND `true - shuf > 0` (10k group-bootstrap 95% CI > 0)
    under BOTH `ridge` AND `rotation_only_procrustes`. If `true - shuf` is not supported at any depth,
    Test C FAILS -> PAUSE Tests A, B, E, and F and REPORT."""
    verdict = {"primary_set": primary_set, "primary_target": primary_tk, "by_representation": {}}
    any_supported = False
    for rep in ("states", "steps"):
        rep_v = {}
        sup_depths = []
        for dep in DEPTHS:
            dk = f"d{dep}_L{DEPTH_TO_BLOCK[dep]}"
            node = summary[primary_set][primary_tk][rep][dk]
            rid_tb = node["ridge"]["arm_minus_base"][true_arm]["r2_group_boot_positive_sig"]
            rid_ts = node["ridge"]["contrasts"][ts_key]["r2_group_boot_positive_sig"]
            rot_tb = node["rotation_only_procrustes"]["arm_minus_base"][true_arm]["r2_group_boot_positive_sig"]
            rot_ts = node["rotation_only_procrustes"]["contrasts"][ts_key]["r2_group_boot_positive_sig"]
            ok = bool(rid_tb and rid_ts and rot_tb and rot_ts)
            if ok:
                sup_depths.append(dep)
            rep_v[dk] = {
                "ridge_true_gt_base_ci_gt_0": rid_tb,
                "ridge_true_gt_shuf_ci_gt_0": rid_ts,
                "rot_procrustes_true_gt_base_ci_gt_0": rot_tb,
                "rot_procrustes_true_gt_shuf_ci_gt_0": rot_ts,
                "transfer_supported": ok,
            }
        verdict["by_representation"][rep] = {
            "by_depth": rep_v,
            "supported_depths": sup_depths,
            "any_depth_supported": bool(sup_depths),
        }
        if sup_depths:
            any_supported = True
    verdict["test_c_passed"] = bool(any_supported)
    verdict["gate_action"] = "PROCEED_TO_D_B_A_E_F" if any_supported else "PAUSE_TESTS_A_B_E_F_AND_REPORT"
    return verdict


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=("prep-targets", "eval"), required=True)
    ap.add_argument("--targets-npz", type=Path, default=SCRIPT_DIR / "cache" / "test_c_frozen_5fam_eval_targets.npz")
    ap.add_argument("--out-json", type=Path, default=SCRIPT_DIR / "results_phase_a_isolation" / "exploratory_test_c_shape_transfer_report.json")
    args = ap.parse_args()

    if args.phase == "prep-targets":
        prep_frozen_eval_targets(args.targets_npz)
        return

    t0 = time.time()
    for p in (str(SCRIPT_DIR), str(SCRIPT_DIR.parent), str(SCRIPT_DIR.parent / "exp258_code_lattice"), str(SCRIPT_DIR.parent / "exp257_rigorous")):
        if p not in sys.path:
            sys.path.insert(0, p)

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    import run_phase_a_isolation_stage1_cuda as s1
    import run_unified_ridge_procrustes_ladder_cpu as ul

    assert args.targets_npz.exists(), f"Missing frozen targets NPZ: {args.targets_npz} (run --phase prep-targets first!)"
    dev = torch.device("cuda")
    tok = AutoTokenizer.from_pretrained(s1.MODEL_ID)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    model = AutoModelForCausalLM.from_pretrained(s1.MODEL_ID, dtype=torch.float32).to(dev)
    model.eval()

    dt = np.load(args.targets_npz, allow_pickle=True)
    wm_if, wm_io = dt["wm_ev_ids_flat"], dt["wm_ev_ids_off"]
    guard_seqs = [wm_if[int(wm_io[i]) : int(wm_io[i + 1])].astype(np.int64).tolist() for i in range(min(4, len(wm_io) - 1))]
    guard_tuple = s1.capture_unwrapped_guard_logits(model, guard_seqs, pad_id, dev)
    wrappers = s1.attach_lora_wrappers(model, rank=16)

    arm_specs = [("base", [(0, None, 0.0, None)])]
    for aname in STAGE1_ARMS:
        entries = []
        for sd in SEEDS:
            ap_pt = s1.ADAPTER_DIR / f"{aname}_s{sd}.pt"
            assert ap_pt.exists(), f"Missing Stage 1 adapter: {ap_pt}"
            entries.append((sd, ap_pt, 1.0, None))
        arm_specs.append((aname, entries))
    # Pre-run Referee Item 3 (evaluation only, POST HOC SWITCHING, no new training):
    # pure_jpl and pure_shuf with ONLY G1_L2_8 active (blocks 2..8 on, blocks 9..27 switched off).
    g1_only_filter = lambda li: 2 <= li <= 8
    for base_arm, ph_name in (
        ("pure_jpl_all4_mega_4d", "pure_jpl_post_hoc_only_G1_L2_8"),
        ("pure_shuf_all4_mega_4d", "pure_shuf_post_hoc_only_G1_L2_8"),
    ):
        entries = [(sd, s1.ADAPTER_DIR / f"{base_arm}_s{sd}.pt", 1.0, g1_only_filter) for sd in SEEDS]
        arm_specs.append((ph_name, entries))

    try:
        raw_scores, toggle_guards = evaluate_arms_on_test_c(
            model, wrappers, guard_tuple, pad_id, dev, args.targets_npz, arm_specs, s1, ul
        )
    finally:
        s1.detach_lora_wrappers(wrappers)
        del model
        gc.collect()
        torch.cuda.empty_cache()

    pair_specs = [
        ("true_minus_shuf", "pure_jpl_all4_mega_4d", "pure_shuf_all4_mega_4d"),
        ("true_minus_ce_norm054", "pure_jpl_all4_mega_4d", "plain_ce_all4_norm054_matched"),
        ("true_minus_ce_wt2", "pure_jpl_all4_mega_4d", "plain_ce_all4_wt2_matched"),
        ("ce_norm054_minus_shuf", "plain_ce_all4_norm054_matched", "pure_shuf_all4_mega_4d"),
        # Post hoc switching contrasts (secondary; primary locked verdict stays on all-on above)
        ("post_hoc_only_G1_true_minus_shuf", "pure_jpl_post_hoc_only_G1_L2_8", "pure_shuf_post_hoc_only_G1_L2_8"),
        ("post_hoc_only_G1_true_minus_all_on_true", "pure_jpl_post_hoc_only_G1_L2_8", "pure_jpl_all4_mega_4d"),
        ("post_hoc_only_G1_true_minus_ce_norm054", "pure_jpl_post_hoc_only_G1_L2_8", "plain_ce_all4_norm054_matched"),
        ("post_hoc_only_G1_true_minus_ce_wt2", "pure_jpl_post_hoc_only_G1_L2_8", "plain_ce_all4_wt2_matched"),
    ]
    summary = summarize_test_c(raw_scores, pair_specs, s1)
    verdict = compute_locked_test_c_verdict(summary)
    verdict_post_hoc_g1 = compute_locked_test_c_verdict(
        summary,
        true_arm="pure_jpl_post_hoc_only_G1_L2_8",
        ts_key="post_hoc_only_G1_true_minus_shuf",
    )

    report = {
        "status": "EXPLORATORY_UNREGISTERED",
        "exploratory_only": True,
        "test": "TEST_C_SHAPE_TRANSFER_ON_UNSEEN_TEXT",
        "stage1_module_sha256": s1.stage1_module_sha256(),
        "gpu_name": torch.cuda.get_device_name(0),
        "elapsed_sec": round(time.time() - t0, 1),
        "targets_meta": json.loads(str(dt["meta_json"])),
        "toggle_guards_verified_count": len(toggle_guards),
        "all_toggle_guards_passed": all(g["verified"] for g in toggle_guards),
        "post_hoc_switching_note": (
            "pure_jpl_post_hoc_only_G1_L2_8 and pure_shuf_post_hoc_only_G1_L2_8 are POST HOC SWITCHING "
            "configurations (blocks 9..27 switched off on saved Stage 1 adapters; no new training). "
            "The primary locked Test C verdict stays strictly on the all-on configuration."
        ),
        "locked_verdict": verdict,
        "post_hoc_only_G1_L2_8_secondary_verdict": verdict_post_hoc_g1,
        "results_by_set": summary,
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(report, indent=2))
    print(f"[TEST_C DONE] passed={verdict['test_c_passed']} | gate_action={verdict['gate_action']} | saved -> {args.out_json}", flush=True)


if __name__ == "__main__":
    main()
