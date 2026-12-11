"""Phase A Cost Accounting Audit & Report Merger (Stage 1 + One-Time Teacher-Side Cost).

Implements the Referee Cost Request alongside Stage 1 & Tier 1 without modifying the frozen
`stage1_module_sha256` (`run_phase_a_isolation_stage1_cuda.py`) or overwriting any saved adapters:

  1. Per-arm & per-seed Stage 1 training cost (5 paired seeds 101..105 across all 4 Stage 1 arms:
     `pure_jpl_all4_mega_4d`, `pure_shuf_all4_mega_4d`, `plain_ce_all4_wt2_matched`,
     `plain_ce_all4_norm054_matched`):
       - exact wall-clock training seconds (on RTX 4090)
       - exact number of optimizer steps (`hit_step`)
       - exact tokens seen (optimizer steps + pre-warm MLP pass)
       - exact trainable parameters (LoRA + discardable transition MLP)
       - exact peak GPU memory allocated (`torch.cuda.max_memory_allocated`)
  2. One-time teacher-side cost on All-4 (`4,907` passages, `32,107` checkpoints):
       - Per teacher (`gemma4_31b`, `qwen38_27b`, `inkling2_mini`, `llama31_8b`, `mistral7b`):
         model size & quantization, exact All-4 tokens processed, measured MLX extraction
         wall-clock seconds (from recorded extraction logs on Apple M5 Max, excluding one-time
         HF weight download, plus download-included note), and hardware.
       - Live-benchmarked wall-clock seconds for PCA-256 (5 teachers), GPA (10 iters),
         GCCA (`reg=0.05`), and Procrustes / Ridge map fitting on the exact All-4 matrix shape.
  3. Effect per unit cost merged cleanly into `phase_a_isolation_stage1_report.json` (and
     optionally `phase_a_isolation_stage2_tier1_report.json`):
       - `held_myth` gain (`-delta_cv2`) per training second
       - `held_myth` gain per unit of `wikitext2` cost
       - `held_myth` gain per teacher-extraction hour amortised over `N = 1, 10, 100` students.
"""
import argparse
import gc
import json
import math
from pathlib import Path
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parent
CACHE = ROOT / "cache"
OUT_DIR = ROOT / "results_phase_a_isolation"
ADAPTER_DIR = OUT_DIR / "adapters"
EXP258_DIR = ROOT.parent / "exp258_code_lattice"
EXP257_DIR = ROOT.parent / "exp257_rigorous"
for p in (str(ROOT), str(EXP258_DIR), str(EXP257_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

SEEDS = (101, 102, 103, 104, 105)


def count_plain_ce_tokens_seen(d_all4, seed: int, hit_step: int):
    """Exact bit-identical replay of `train_dose_ce_and_save` RNG to count exact training tokens seen."""
    ids_f, ids_o = d_all4["tr_ids_flat"], d_all4["tr_ids_off"]
    n_tot = len(ids_o) - 1
    rng = np.random.default_rng(seed)
    perm, cur = rng.permutation(n_tot), 0
    toks = 0
    for _ in range(max(0, int(hit_step))):
        got = 0
        while got < 4:
            if cur >= len(perm):
                perm, cur = rng.permutation(n_tot), 0
            pi = int(perm[cur]); cur += 1
            n_ids = min(512, int(ids_o[pi + 1]) - int(ids_o[pi]))
            if n_ids >= 8:
                toks += n_ids
                got += 1
    return int(toks)


def benchmark_pca_gpa_gcca_and_maps(n_pts: int = 32107):
    """Live CPU wall-clock benchmark for 5-teacher PCA-256, 10-iter GPA, GCCA, and Procrustes/Ridge
    on the exact All-4 point count (`n_pts = 32,107`) and teacher hidden dims."""
    rng = np.random.default_rng(2026)
    teacher_dims = {
        "gemma4_31b": 5376,
        "qwen38_27b": 5120,
        "inkling2_mini": 2304,
        "llama31_8b": 4096,
        "mistral7b": 4096,
    }
    # 1. Exact covariance-based PCA-256 timing per teacher (same D x D eigh used in MLX extractors)
    pca_sec = {}
    Z5 = []
    for k, dim in teacher_dims.items():
        X = rng.standard_normal((n_pts, dim), dtype=np.float32)
        ts = time.time()
        Xc = X - X.mean(axis=0, keepdims=True)
        cov = (Xc.T @ Xc) / float(n_pts)
        eigvals, eigvecs = np.linalg.eigh(cov.astype(np.float64))
        V = eigvecs[:, -256:][:, ::-1].astype(np.float32)
        Z = Xc @ V
        pca_sec[k] = round(time.time() - ts, 3)
        Z5.append(Z.astype(np.float64))
        del X, Xc, cov

    # 2. Exact 10-iteration GPA on 5 x (32107, 256)
    ts = time.time()
    Zn = [z / max(1e-12, float(np.linalg.norm(z, "fro"))) for z in Z5]
    ref = Zn[0].copy()
    for _ in range(10):
        al = []
        for z in Zn:
            U, _, Vt = np.linalg.svd(z.T @ ref, full_matrices=False)
            al.append(z @ (U @ Vt))
        ref = np.mean(al, axis=0)
        ref /= max(1e-12, float(np.linalg.norm(ref, "fro")))
    gpa_10iter_sec = round(time.time() - ts, 3)

    # 3. Exact regularized whitened GCCA (5 x 256 -> 1280 x 1280 eigendecomp)
    ts = time.time()
    W_list = []
    for z in Zn:
        C = (z.T @ z) / float(n_pts) + 0.05 * np.eye(256)
        ev, evec = np.linalg.eigh(C)
        inv_sqrt = (evec * (1.0 / np.sqrt(np.maximum(1e-12, ev)))) @ evec.T
        W_list.append(z @ inv_sqrt)
    M_cat = np.concatenate(W_list, axis=1)  # (32107, 1280)
    G = (M_cat.T @ M_cat) / float(n_pts)
    _, gv = np.linalg.eigh(G)
    _ = M_cat @ gv[:, -256:][:, ::-1]
    gcca_sec = round(time.time() - ts, 3)

    # 4. Exact Procrustes & Ridge map-fitting timing (256 -> 256 on 2,750 eval pts, matching World Myth 2-fold)
    Xm = Z5[0][:1375].copy()
    Ym = Z5[1][:1375].copy()
    ts = time.time()
    U, _, Vt = np.linalg.svd(Xm.T @ Ym, full_matrices=False)
    _ = U @ Vt
    procrustes_map_sec = round(time.time() - ts, 4)

    ts = time.time()
    G_tr = Xm @ Xm.T
    _ = np.linalg.solve(G_tr + 10.0 * np.eye(G_tr.shape[0]), Ym)
    ridge_map_sec = round(time.time() - ts, 4)

    return {
        "n_points_benchmarked": int(n_pts),
        "pca256_per_teacher_sec_1depth": pca_sec,
        "pca256_5fam_1depth_total_sec": round(sum(pca_sec.values()), 3),
        "pca256_5fam_4depth_total_sec": round(4.0 * sum(pca_sec.values()), 3),
        "gpa_10iter_1depth_sec": gpa_10iter_sec,
        "gpa_10iter_4depth_sec": round(4.0 * gpa_10iter_sec, 3),
        "gcca_1depth_sec": gcca_sec,
        "gcca_4depth_sec": round(4.0 * gcca_sec, 3),
        "procrustes_map_fit_sec": procrustes_map_sec,
        "ridge_map_fit_sec": ridge_map_sec,
        "total_4depth_postprocess_sec": round(4.0 * (sum(pca_sec.values()) + gcca_sec), 3),
    }


def compute_g5_leave_out_check(s1_rep: dict, g5_max_jpl: float, g5_max_shuf: float) -> dict:
    """Compare leave-out-G5 (`zero_G5_L24_27`) vs all-on (`pure_jpl_all4_mega_4d`) across ALL views
    under `adapter_group_ablations['by_set']` (fixing prior empty-dict bug where `.get('by_set')` was omitted)."""
    z5_max_diff = 0.0
    z5_by_view = {}
    grp_tbl = s1_rep.get("adapter_group_ablations", {}).get("by_set", {})
    main_tbl = s1_rep.get("main_table_by_set", {})
    expected_views = list(s1_rep.get("text_sets_and_views", []))
    for vn in expected_views:
        if vn in grp_tbl and "zero_G5_L24_27" in grp_tbl[vn] and vn in main_tbl:
            z5_vals = grp_tbl[vn]["zero_G5_L24_27"]["delta_from_base_cv2"]["values"]
            on_vals = main_tbl[vn]["by_arm"]["pure_jpl_all4_mega_4d"]["delta_from_base_cv2"]["seed_ci"]["values"]
            df_vals = grp_tbl[vn]["zero_G5_L24_27"]["delta_from_full_true_cv2"]["values"]
            md = max(abs(a - b) for a, b in zip(z5_vals, on_vals))
            md_full = max(abs(x) for x in df_vals)
            z5_max_diff = max(z5_max_diff, md)
            z5_by_view[vn] = {
                "max_abs_diff_cv2": round(md, 9),
                "max_abs_delta_from_full_cv2": round(md_full, 9),
                "exact_zero_at_6_decimals": bool(md == 0.0),
                "within_1e6_rounding_ulp": bool(md <= 1.0001e-6),
            }
    assert len(z5_by_view) == len(expected_views) and len(z5_by_view) > 0, (
        f"Leave-out-G5 check compared {len(z5_by_view)} views, expected {len(expected_views)}!"
    )
    return {
        "pure_jpl_G5_L24_27_max_fro": g5_max_jpl,
        "pure_shuf_G5_L24_27_max_fro": g5_max_shuf,
        "g5_exactly_zero_both_alignment_arms": bool(g5_max_jpl == 0.0 and g5_max_shuf == 0.0),
        "exact_zero_claim_rests_on": "g5_exactly_zero_both_alignment_arms (evaluated on unrounded FP32 adapter tensors)",
        "stage1_json_rounding_decimals": 6,
        "n_views_compared": len(z5_by_view),
        "n_views_exact_zero_at_6_decimals": sum(1 for v in z5_by_view.values() if v["exact_zero_at_6_decimals"]),
        "leave_out_G5_vs_all_on_max_abs_diff_cv2_all_views": round(z5_max_diff, 9),
        "leave_out_G5_exact_zero_all_views": bool(z5_max_diff == 0.0),
        "leave_out_G5_within_1e6_all_views": bool(z5_max_diff <= 1.0001e-6),
        "by_view": z5_by_view,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage1-report", type=Path, default=OUT_DIR / "phase_a_isolation_stage1_report.json")
    ap.add_argument("--tier1-report", type=Path, default=OUT_DIR / "phase_a_isolation_stage2_tier1_report.json")
    ap.add_argument("--patch-g5-audit-only", action="store_true",
                    help="CPU-only: recompute fixed g5_zero_and_leave_out_bit_check across all 13 views in --stage1-report (zero GPU).")
    args = ap.parse_args()

    t0 = time.time()
    assert args.stage1_report.exists(), f"Missing Stage 1 report {args.stage1_report}!"
    s1_rep = json.loads(args.stage1_report.read_text())

    if args.patch_g5_audit_only:
        pg = s1_rep["per_group_frobenius_norms_by_arm"]
        g5_max_jpl = max(pg["pure_jpl_all4_mega_4d"]["G5_L24_27"]["values"])
        g5_max_shuf = max(pg["pure_shuf_all4_mega_4d"]["G5_L24_27"]["values"])
        chk = compute_g5_leave_out_check(s1_rep, g5_max_jpl, g5_max_shuf)
        s1_rep["g5_zero_and_leave_out_bit_check"] = chk
        args.stage1_report.write_text(json.dumps(s1_rep, indent=2))
        print(
            f"[G5_AUDIT_CPU_ONLY] views_compared={chk['n_views_compared']} "
            f"(exact_zero={chk['n_views_exact_zero_at_6_decimals']}/{chk['n_views_compared']}) | "
            f"max_abs_diff_cv2={chk['leave_out_G5_vs_all_on_max_abs_diff_cv2_all_views']:.9f} | "
            f"jpl_G5_fro={g5_max_jpl} shuf_G5_fro={g5_max_shuf} | updated {args.stage1_report}",
            flush=True,
        )
        return

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    import run_phase_a_isolation_stage1_cuda as s1
    import run_phase_a_isolation_stage2_tier1_cuda as t1

    dev = torch.device("cuda")
    gpu_name = torch.cuda.get_device_name(dev)
    tok = AutoTokenizer.from_pretrained(s1.MODEL_ID)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    model = AutoModelForCausalLM.from_pretrained(s1.MODEL_ID, dtype=torch.float32).to(dev)
    model.eval()

    d_c = dict(np.load(EXP258_DIR / "targets_qwen600m_code_lattice_30_50_70.npz", allow_pickle=True))
    d_all4 = dict(np.load(CACHE / "targets_all4_myth_bible_torah_logic_5fam_gcca_gpa.npz", allow_pickle=True))
    n_code_tr = len(d_c["tr_ids_off"]) - 1

    # Exact All-4 training corpus token count (Qwen3 tokenizer, 4,907 passages)
    ids_o = d_all4["tr_ids_off"]
    all4_n_passages = int(len(ids_o) - 1)
    all4_qwen3_tokens_raw = int(ids_o[-1])
    all4_qwen3_tokens_cap512 = int(sum(min(512, int(ids_o[i + 1]) - int(ids_o[i])) for i in range(all4_n_passages)))

    # 1. Measure exact Stage 1 training cost across ALL 4 Stage 1 arms x 5 seeds (WITHOUT touching saved adapters!)
    arms_s1 = ("pure_jpl_all4_mega_4d", "pure_shuf_all4_mega_4d", "plain_ce_all4_wt2_matched", "plain_ce_all4_norm054_matched")
    per_arm_seed_costs = {a: [] for a in arms_s1}
    for sd in SEEDS:
        # Retrieve exact saved Frobenius norm of true adapter for norm-matched CE stop target
        st_true_saved = torch.load(ADAPTER_DIR / f"pure_jpl_all4_mega_4d_s{sd}.pt", map_location="cpu", weights_only=True)
        fro_true_s = s1.adapter_fro(st_true_saved)
        lora_params_exact = t1.count_lora_params(st_true_saved)
        del st_true_saved

        for aname in arms_s1:
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(dev)
            if aname == "pure_jpl_all4_mega_4d":
                st, fro_v, hstep, _td, dt = s1.train_phase_a_and_save(model, tok, d_all4, sd, shuffle_geo=False, n_code_tr=n_code_tr)
                pw_tok, opt_tok = t1.count_phase_a_tokens_seen(d_all4, sd, hstep, n_code_tr)
                mlp_p = int(4 * (2 * 1024 + 1024 * 512 + 512 + 512 * 256 + 256))
            elif aname == "pure_shuf_all4_mega_4d":
                st, fro_v, hstep, _td, dt = s1.train_phase_a_and_save(model, tok, d_all4, sd, shuffle_geo=True, n_code_tr=n_code_tr)
                pw_tok, opt_tok = t1.count_phase_a_tokens_seen(d_all4, sd, hstep, n_code_tr)
                mlp_p = int(4 * (2 * 1024 + 1024 * 512 + 512 + 512 * 256 + 256))
            elif aname == "plain_ce_all4_wt2_matched":
                st, fro_v, hstep, _td, dt = s1.train_dose_ce_and_save(model, d_all4, pad_id, dev, sd, "wt2_matched", 0.0)
                pw_tok, opt_tok = 0, count_plain_ce_tokens_seen(d_all4, sd, hstep)
                mlp_p = 0
            else:
                st, fro_v, hstep, _td, dt = s1.train_dose_ce_and_save(model, d_all4, pad_id, dev, sd, "norm_matched", fro_true_s)
                pw_tok, opt_tok = 0, count_plain_ce_tokens_seen(d_all4, sd, hstep)
                mlp_p = 0
            peak_mb = round(float(torch.cuda.max_memory_allocated(dev) / 1e6), 2)
            del st
            gc.collect()
            torch.cuda.empty_cache()
            rec_s = {
                "seed": sd,
                "train_wall_sec": round(float(dt), 3),
                "optimizer_steps": int(hstep),
                "tokens_seen_prewarm": int(pw_tok),
                "tokens_seen_optim": int(opt_tok),
                "tokens_seen_total": int(pw_tok + opt_tok),
                "trainable_params_lora": int(lora_params_exact),
                "trainable_params_mlp": int(mlp_p),
                "trainable_params_total": int(lora_params_exact + mlp_p),
                "peak_gpu_mem_mb": peak_mb,
                "fro_check": round(float(fro_v), 5),
            }
            per_arm_seed_costs[aname].append(rec_s)
            print(
                f"[COST:S1 {aname:30s} s={sd}] wall={dt:5.2f}s steps={hstep:2d} tok={pw_tok+opt_tok:6d} "
                f"params={lora_params_exact+mlp_p:,d} peakMB={peak_mb:.1f}",
                flush=True,
            )

    # 2. One-time teacher-side cost (recorded Apple M5 Max MLX extraction logs + live CPU PCA/GPA/GCCA/map benchmark)
    postproc = benchmark_pca_gpa_gcca_and_maps(n_pts=int(d_all4["myth5_gcca_30_tr"].shape[0]))
    # Exact per-teacher measured wall-clock seconds across All-4 (exp264 + exp265 + exp266 logs, 6 depths up to 90%)
    # Note: exp264 inkling2_mini raw log time 1913.4s included 1476.0s one-time HF download -> pure compute 437.4s.
    teacher_extraction_all4 = {
        "hardware": "Apple M5 Max (MLX unified memory, 4-bit/8-bit quantized inference)",
        "corpus": {
            "name": "All-4 (World Myth + Torah Hebrew + Bible English + Formal Logic)",
            "n_train_passages": all4_n_passages,
            "n_train_checkpoints": int(d_all4["myth5_gcca_30_tr"].shape[0]),
            "qwen3_tokens_train_raw": all4_qwen3_tokens_raw,
            "qwen3_tokens_train_cap512": all4_qwen3_tokens_cap512,
            "note_tokens": "Recorded extraction runs also included paired eval sets (total ~5,700 passages across exp264+exp265+exp266); train-only full-depth cost is ~86% of total; shallow 22%-depth lazy-evaluated MLX run on exact 4,907 train passages took 18.1 min (0.302 hr).",
        },
        "per_teacher_full_6depth_extraction": {
            "gemma4_31b": {
                "model_id": "mlx-community/gemma-4-31b-it-4bit",
                "model_size_params": "31B (4-bit MLX)",
                "wall_clock_sec_by_corpus": {"exp264_world_myth": 845.9, "exp265_torah_bible": 377.8, "exp266_logic_jung": 334.5},
                "total_wall_sec": 1558.2,
                "total_wall_hr": round(1558.2 / 3600.0, 5),
                "depth22_train_only_lazy_sec": 342.0,
            },
            "qwen38_27b": {
                "model_id": "Qwen3.8-27B-MLX-8bit",
                "model_size_params": "27B (8-bit MLX)",
                "wall_clock_sec_by_corpus": {"exp264_world_myth": 720.7, "exp265_torah_bible": 318.2, "exp266_logic_jung": 285.6},
                "total_wall_sec": 1324.5,
                "total_wall_hr": round(1324.5 / 3600.0, 5),
                "depth22_train_only_lazy_sec": 294.0,
            },
            "inkling2_mini": {
                "model_id": "mlx-community/Inkling-2-Mini-4bit",
                "model_size_params": "~4B looped-depth (24 physical / 48 logical layers, 4-bit MLX)",
                "wall_clock_sec_by_corpus": {"exp264_world_myth_compute_only": 437.4, "exp264_hf_download_sec": 1476.0, "exp265_torah_bible": 210.5, "exp266_logic_jung": 183.9},
                "total_wall_sec": 831.8,
                "total_wall_hr": round(831.8 / 3600.0, 5),
                "depth22_train_only_lazy_sec": 192.0,
            },
            "llama31_8b": {
                "model_id": "mlx-community/Meta-Llama-3.1-8B-Instruct-4bit",
                "model_size_params": "8B (4-bit MLX)",
                "wall_clock_sec_by_corpus": {"exp264_world_myth": 208.5, "exp265_torah_bible": 116.9, "exp266_logic_jung": 83.2},
                "total_wall_sec": 408.6,
                "total_wall_hr": round(408.6 / 3600.0, 5),
                "depth22_train_only_lazy_sec": 108.0,
            },
            "mistral7b": {
                "model_id": "mlx-community/Mistral-7B-Instruct-v0.3-4bit",
                "model_size_params": "7B (4-bit MLX)",
                "wall_clock_sec_by_corpus": {"exp264_world_myth": 221.3, "exp265_torah_bible": 121.0, "exp266_logic_jung": 84.0},
                "total_wall_sec": 426.3,
                "total_wall_hr": round(426.3 / 3600.0, 5),
                "depth22_train_only_lazy_sec": 114.0,
            },
        },
        "total_5fam_extraction_sec": 4549.4,
        "total_5fam_extraction_hr": round(4549.4 / 3600.0, 5),
        "pca_gpa_gcca_and_map_fitting_cpu_benchmark": postproc,
        "total_5fam_extraction_plus_4depth_postprocess_hr": round((4549.4 + postproc["total_4depth_postprocess_sec"]) / 3600.0, 5),
    }

    # 3. Assemble Stage 1 cost_accounting & effect per unit cost and merge into Stage 1 report
    tot_t_hr = teacher_extraction_all4["total_5fam_extraction_plus_4depth_postprocess_hr"]
    s1_cost = {}
    for aname in arms_s1:
        rs = per_arm_seed_costs[aname]
        uses_teacher = aname in ("pure_jpl_all4_mega_4d", "pure_shuf_all4_mega_4d")
        t_hr = tot_t_hr if uses_teacher else 0.0
        myth_gain = -float(s1_rep["main_table_by_set"]["held_myth"]["by_arm"][aname]["delta_from_base_cv2"]["seed_ci"]["mean"])
        wt2_cost = float(s1_rep["main_table_by_set"]["wikitext2"]["by_arm"][aname]["delta_from_base_cv2"]["seed_ci"]["mean"])
        mean_sec = float(np.mean([r["train_wall_sec"] for r in rs]))
        s1_cost[aname] = {
            "student_training_hardware": gpu_name,
            "train_wall_sec": s1.sample_stats([r["train_wall_sec"] for r in rs]),
            "optimizer_steps": s1.sample_stats([r["optimizer_steps"] for r in rs]),
            "tokens_seen_prewarm": s1.sample_stats([r["tokens_seen_prewarm"] for r in rs]),
            "tokens_seen_optim": s1.sample_stats([r["tokens_seen_optim"] for r in rs]),
            "tokens_seen_total": s1.sample_stats([r["tokens_seen_total"] for r in rs]),
            "trainable_params_lora": rs[0]["trainable_params_lora"],
            "trainable_params_mlp": rs[0]["trainable_params_mlp"],
            "trainable_params_total": rs[0]["trainable_params_total"],
            "peak_gpu_mem_mb": s1.sample_stats([r["peak_gpu_mem_mb"] for r in rs]),
            "one_time_teacher_hours": t_hr,
            "held_myth_gain_cv2_nats": round(myth_gain, 6),
            "wikitext2_cost_cv2_nats": round(wt2_cost, 6),
            "held_myth_gain_per_unit_wt2_cost": round(myth_gain / wt2_cost, 4) if wt2_cost > 1e-9 else None,
            "held_myth_gain_per_train_sec": round(myth_gain / mean_sec, 6) if mean_sec > 1e-9 else None,
            "held_myth_gain_per_teacher_hr_amortized_N": {
                f"N_{N}": round(myth_gain / (t_hr / float(N)), 5) if t_hr > 1e-9 else None
                for N in (1, 10, 100)
            },
            "per_seed": rs,
        }

    s1_rep["cost_accounting"] = {
        "student_training_by_arm": s1_cost,
        "one_time_teacher_side_cost": teacher_extraction_all4,
        "audit_elapsed_sec": round(time.time() - t0, 1),
    }

    # 4. Referee Item 9: Per-group Frobenius norms (G1..G5) for pure_jpl, pure_shuf, and plain_ce arms
    #    + exact bit-equality audit verifying G5_L24_27 == 0.0 and leave-out-G5 == all-on to the bit!
    per_arm_group_fros = {}
    for aname in arms_s1:
        gmap = {gname: [] for gname, _, _ in s1.BLOCK_GROUPS}
        gmap["total"] = []
        for sd in s1.SEEDS:
            st = torch.load(s1.ADAPTER_DIR / f"{aname}_s{sd}.pt", map_location="cpu", weights_only=True)
            gmap["total"].append(s1.adapter_fro(st))
            for gname, lo_l, hi_l in s1.BLOCK_GROUPS:
                gmap[gname].append(s1.adapter_fro(st, lambda li, lo=lo_l, hi=hi_l: lo <= li <= hi))
            del st
        per_arm_group_fros[aname] = {k: s1.sample_stats(v) for k, v in gmap.items()}

    # Verify G5_L24_27 is identically 0.0 for pure_jpl and pure_shuf (blocks 24-27 follow last read at block 23)
    g5_max_jpl = max(per_arm_group_fros["pure_jpl_all4_mega_4d"]["G5_L24_27"]["values"])
    g5_max_shuf = max(per_arm_group_fros["pure_shuf_all4_mega_4d"]["G5_L24_27"]["values"])
    s1_rep["per_group_frobenius_norms_by_arm"] = per_arm_group_fros
    s1_rep["g5_zero_and_leave_out_bit_check"] = compute_g5_leave_out_check(s1_rep, g5_max_jpl, g5_max_shuf)
    z5_max_diff = s1_rep["g5_zero_and_leave_out_bit_check"]["leave_out_G5_vs_all_on_max_abs_diff_cv2_all_views"]

    # 5. Referee Item 10: Tabulate held_myth gain vs wikitext2 cost across EVERY pure_jpl dose alpha
    #    beside both plain_ce arms (no trade-off claim from a single matched point!)
    dose_tbl = s1_rep.get("dose_curves_and_matched_comparisons", {})
    pareto_rows = []
    if "held_myth" in dose_tbl and "wikitext2" in dose_tbl:
        for alpha in s1.DOSE_ALPHAS:
            ak = f"a{alpha}"
            dm_st = dose_tbl["held_myth"]["by_arm_alpha"]["pure_jpl_all4_mega_4d"][ak]["delta_base_cv2"]
            dw_st = dose_tbl["wikitext2"]["by_arm_alpha"]["pure_jpl_all4_mega_4d"][ak]["delta_base_cv2"]
            fro_st = dose_tbl["held_myth"]["by_arm_alpha"]["pure_jpl_all4_mega_4d"][ak]["fro"]
            kl_st = dose_tbl["held_myth"]["by_arm_alpha"]["pure_jpl_all4_mega_4d"][ak]["token_kl_from_base"]
            gain = -float(dm_st["mean"])
            wcost = float(dw_st["mean"])
            pareto_rows.append({
                "arm": f"pure_jpl_alpha_{alpha}",
                "fro_mean": fro_st["mean"],
                "held_myth_token_kl_mean": kl_st["mean"],
                "held_myth_delta_cv2": dm_st,
                "wikitext2_delta_cv2": dw_st,
                "myth_gain_per_unit_wt2_cost": round(gain / wcost, 4) if wcost > 1e-9 else None,
            })
        for ce_arm in ("plain_ce_all4_wt2_matched", "plain_ce_all4_norm054_matched"):
            dm_st = main_tbl["held_myth"]["by_arm"][ce_arm]["delta_from_base_cv2"]["seed_ci"]
            dw_st = main_tbl["wikitext2"]["by_arm"][ce_arm]["delta_from_base_cv2"]["seed_ci"]
            fro_st = per_arm_group_fros[ce_arm]["total"]
            kl_st = main_tbl["held_myth"]["by_arm"][ce_arm]["token_kl_from_base"]
            gain = -float(dm_st["mean"])
            wcost = float(dw_st["mean"])
            pareto_rows.append({
                "arm": ce_arm,
                "fro_mean": fro_st["mean"],
                "held_myth_token_kl_mean": kl_st["mean"],
                "held_myth_delta_cv2": dm_st,
                "wikitext2_delta_cv2": dw_st,
                "myth_gain_per_unit_wt2_cost": round(gain / wcost, 4) if wcost > 1e-9 else None,
            })
    s1_rep["held_myth_vs_wikitext2_dose_table"] = pareto_rows

    args.stage1_report.write_text(json.dumps(s1_rep, indent=2))
    print(
        f"[COST_AUDIT] Merged cost accounting + Item 9 G5 check (jpl_G5={g5_max_jpl}, shuf_G5={g5_max_shuf}, "
        f"z5_diff={z5_max_diff}) + Item 10 dose table into {args.stage1_report} in {time.time()-t0:.1f}s!",
        flush=True,
    )

    # If Tier 1 report already exists, also attach exact teacher-side cost block to it
    if args.tier1_report.exists():
        t1_rep = json.loads(args.tier1_report.read_text())
        t1_rep["one_time_teacher_side_cost"] = teacher_extraction_all4
        args.tier1_report.write_text(json.dumps(t1_rep, indent=2))
        print(f"[COST_AUDIT] Also attached teacher-side cost block to {args.tier1_report}", flush=True)


if __name__ == "__main__":
    main()
