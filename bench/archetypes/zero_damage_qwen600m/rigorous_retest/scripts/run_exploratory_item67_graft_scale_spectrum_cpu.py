r"""Exploratory Item 67a — Per-Dimension Variance Spectrum of Every Committed Graft Side State (CPU / Read-Only Side-State Audit; Zero Graft Training).

STATUS: EXPLORATORY_UNREGISTERED (Referee Note Item 67a; no graft training, no claim changes).

Protocol (Referee Note Item 67a):
  For every committed Test G / Item 47 / Item 48 / Item 51 side state on the training split per cell
  (World Myth & Formal Logic x blocks L6 [d22], L8 [d30], L14 [d50]):
    - Control_A_256, Control_A_512, Control_A_1024
    - G0_oracle_256, G0_oracle_512, G0_oracle_1024
    - G0_single_256, G0_single_512, G0_single_1024 (matched to each cell's committed train-selected teacher)
    - Control_B_256, Control_B_512, Control_B_1024 (passage-shuffled G0_oracle; marginal spectrum invariant)
    - Control_A_mlp_random (seeds 101..105; LayerNorm -> Linear -> GELU -> Linear, frozen random init)
    - Control_A_mlp_self   (seeds 101..105; exact g_phi 400-step fit to student top-256 PCA)
    - G1_learned           (seeds 101..105; exact g_phi 400-step fit to GPA_5Fam top-256)
    - Control_A_rand_linear_256 (seeds 101..105; LayerNorm -> Linear -> Identity -> Linear, frozen random init)
  Reports on the training split of each cell:
    - top1_var_share       : max_j Var(s_j) / sum_j Var(s_j)
    - top10_var_share      : sum(top-10 Var(s_j)) / sum_j Var(s_j)
    - eff_rank_shannon     : exp(-sum_j p_j log p_j), where p_j = Var(s_j) / sum_m Var(s_m) (Roy & Vetterli 2007)
    - eff_rank_part_ratio  : (sum_j Var(s_j))^2 / sum_j Var(s_j)^2  (secondary participation-ratio effective rank)
    - max_to_median_std    : max_j std(s_j) / median_j std(s_j)
    - upstream_per_dim_standardised : bool + exact upstream scaling provenance.

Two phases:
  --phase student-arms : extracts frozen base Qwen3-0.6B H_tr (no graft training) and computes spectra for
                         all student-derived arms + k=256 donor arms from `test_s_frozen_donors_22_30_50.npz`.
  --phase finalize-cpu : adds k=512 & k=1024 donor arms (`G0_oracle`, `G0_single`, `Control_B`) from
                         `spec5b_wide_donors_k512_k1024.npz` on CPU and writes the final committed JSON.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
RIG_DIR = SCRIPT_DIR.parent
JPL_V4 = RIG_DIR / "v4_reasoning_unlock"

DATASETS = (
    ("world_myth_eval_380", "wm"),
    ("formal_logic_eval_295", "lg"),
)
DEPTH_BLOCKS = (
    ("d22_L6", 22, 6),
    ("d30_L8", 30, 8),
    ("d50_L14", 50, 14),
)
SEEDS = (101, 102, 103, 104, 105)


def _norm_global_rms(z_tr: np.ndarray) -> np.ndarray:
    z64 = np.asarray(z_tr, dtype=np.float64)
    rms = max(1e-12, float(np.sqrt(np.mean(z64 ** 2))))
    return z64 / rms


def _variance_spectrum_stats(S_tr: np.ndarray) -> dict:
    """Per-dimension variance spectrum on training split (N_tr, k)."""
    X = np.asarray(S_tr, dtype=np.float64)
    n, k = X.shape
    v = np.var(X, axis=0, ddof=0)
    tot = float(np.sum(v))
    if tot <= 1e-18:
        return {
            "n_points": int(n), "k_dim": int(k),
            "top1_var_share": 0.0, "top10_var_share": 0.0,
            "eff_rank_shannon": 0.0, "eff_rank_part_ratio": 0.0,
            "max_to_median_std": 0.0, "min_std": 0.0, "max_std": 0.0,
        }
    v_sorted = np.sort(v)[::-1]
    p = v_sorted / tot
    p_pos = p[p > 1e-18]
    er_shannon = float(np.exp(-np.sum(p_pos * np.log(p_pos))))
    er_pr = float((tot * tot) / max(1e-18, float(np.sum(v * v))))
    stds = np.sqrt(np.maximum(0.0, v))
    med_std = float(np.median(stds))
    return {
        "n_points": int(n),
        "k_dim": int(k),
        "top1_var_share": round(float(p[0]), 5),
        "top10_var_share": round(float(np.sum(p[: min(10, k)])), 5),
        "eff_rank_shannon": round(er_shannon, 2),
        "eff_rank_part_ratio": round(er_pr, 2),
        "eff_rank_shannon_frac_of_k": round(er_shannon / float(k), 5),
        "max_to_median_std": round(float(np.max(stds)) / max(1e-12, med_std), 3),
        "min_std": round(float(np.min(stds)), 5),
        "max_std": round(float(np.max(stds)), 5),
    }


def _avg_seed_spectra(seed_stats: list) -> dict:
    keys = ("top1_var_share", "top10_var_share", "eff_rank_shannon", "eff_rank_part_ratio", "eff_rank_shannon_frac_of_k", "max_to_median_std", "min_std", "max_std")
    out = {
        "n_points": seed_stats[0]["n_points"],
        "k_dim": seed_stats[0]["k_dim"],
        "n_seeds": len(seed_stats),
    }
    for k in keys:
        vals = [s[k] for s in seed_stats]
        out[k] = round(float(np.mean(vals)), 5 if "share" in k or "frac" in k or "std" in k else 2)
        out[f"{k}_range"] = [min(vals), max(vals)]
    return out


UPSTREAM_PROVENANCE = {
    "Control_A_256": {
        "upstream_per_dim_standardised": False,
        "provenance": "Raw student top-256 PCA coordinates (mean-centred, unwhitened, retaining full eigenvalue decay) divided by ONE global scalar RMS on train.",
    },
    "Control_A_512": {
        "upstream_per_dim_standardised": False,
        "provenance": "Raw student top-512 PCA coordinates (mean-centred, unwhitened) divided by ONE global scalar RMS on train.",
    },
    "Control_A_1024": {
        "upstream_per_dim_standardised": False,
        "provenance": "Raw student full 1,024-d PCA coordinates (mean-centred, unwhitened) divided by ONE global scalar RMS on train.",
    },
    "G0_oracle_256": {
        "upstream_per_dim_standardised": False,
        "provenance": "5-teacher GPA consensus of unwhitened teacher top-256 PCA states (each teacher PCA-projected with one global scalar RMS; GPA averaged without per-dim whitening) divided by ONE global scalar RMS on train.",
    },
    "G0_oracle_512": {
        "upstream_per_dim_standardised": False,
        "provenance": "5-teacher GPA consensus of unwhitened teacher top-512 PCA states divided by ONE global scalar RMS on train.",
    },
    "G0_oracle_1024": {
        "upstream_per_dim_standardised": False,
        "provenance": "5-teacher GPA consensus of unwhitened teacher top-1,024 PCA states divided by ONE global scalar RMS on train.",
    },
    "G0_single_256": {
        "upstream_per_dim_standardised": False,
        "provenance": "Single train-selected teacher's unwhitened top-256 PCA coordinates divided by ONE global scalar RMS on train.",
    },
    "G0_single_512": {
        "upstream_per_dim_standardised": False,
        "provenance": "Single train-selected teacher's unwhitened top-512 PCA coordinates divided by ONE global scalar RMS on train.",
    },
    "G0_single_1024": {
        "upstream_per_dim_standardised": False,
        "provenance": "Single train-selected teacher's unwhitened top-1,024 PCA coordinates divided by ONE global scalar RMS on train.",
    },
    "Control_B_256": {
        "upstream_per_dim_standardised": False,
        "provenance": "Passage-shuffled G0_oracle_256 (exact same marginal per-dimension variance spectrum as G0_oracle_256; one global scalar RMS).",
    },
    "Control_B_512": {
        "upstream_per_dim_standardised": False,
        "provenance": "Passage-shuffled G0_oracle_512 (exact same marginal per-dimension variance spectrum as G0_oracle_512; one global scalar RMS).",
    },
    "Control_B_1024": {
        "upstream_per_dim_standardised": False,
        "provenance": "Passage-shuffled G0_oracle_1024 (exact same marginal per-dimension variance spectrum as G0_oracle_1024; one global scalar RMS).",
    },
    "Control_A_mlp_random": {
        "upstream_per_dim_standardised": False,
        "provenance": "Frozen random LayerNorm(1024)->Linear(1024,512)->GELU->Linear(512,256) divided by ONE global scalar RMS; NOT explicitly per-dim standardised, but random isotropic projection yields nearly flat variance across all 256 output coordinates.",
    },
    "Control_A_rand_linear_256": {
        "upstream_per_dim_standardised": False,
        "provenance": "Frozen random LayerNorm(1024)->Linear(1024,512)->Identity->Linear(512,256) divided by ONE global scalar RMS; NOT explicitly per-dim standardised, but random linear mixing spreads variance roughly evenly across all 256 output coordinates.",
    },
    "Control_A_mlp_self": {
        "upstream_per_dim_standardised": False,
        "provenance": "400-step MLP trained to predict unwhitened Control_A_256 (R^2 0.97-0.99), divided by ONE global scalar RMS; inherits Control_A_256's steep PCA variance decay.",
    },
    "G1_learned": {
        "upstream_per_dim_standardised": False,
        "provenance": "400-step MLP trained to predict unwhitened G0_oracle_256 (R^2 0.50-0.62), divided by ONE global scalar RMS; inherits G0_oracle_256's PCA variance decay (slightly flattened by lower R^2).",
    },
}


def _phase_student_arms(args):
    """Extract frozen base Qwen3-0.6B H_tr and compute exact Item 67a spectra for all student-derived & k=256 donor arms."""
    t0 = time.time()
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    sys.path.insert(0, str(SCRIPT_DIR))
    import run_exploratory_test_g_graft_cuda as tg
    import run_exploratory_test_s_swap_ceiling_cuda as ts

    assert args.donors_npz.exists(), f"Missing frozen donor bundle: {args.donors_npz}"
    dt = dict(np.load(args.donors_npz, allow_pickle=True))
    committed_g = json.loads(args.committed_test_g_report.read_text(encoding="utf-8"))

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    print(f"[ITEM67:STUDENT] Device={dev} ({gpu_name}) | Loading frozen {tg.MODEL_ID} FP32...", flush=True)

    tok = AutoTokenizer.from_pretrained(tg.MODEL_ID)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    model = AutoModelForCausalLM.from_pretrained(tg.MODEL_ID, dtype=torch.float32).to(dev)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    out_cells = {}
    for ds_label, pfx in DATASETS:
        tr_if, tr_io = dt[f"{pfx}_tr_ids_flat"], dt[f"{pfx}_tr_ids_off"]
        tr_pf, tr_po = dt[f"{pfx}_tr_pts_flat"], dt[f"{pfx}_tr_pts_off"]
        ev_if, ev_io = dt[f"{pfx}_ev_ids_flat"], dt[f"{pfx}_ev_ids_off"]
        ev_pf, ev_po = dt[f"{pfx}_ev_pts_flat"], dt[f"{pfx}_ev_pts_off"]

        H_tr_by_d = ts.extract_student_states_fp32(model, tr_if, tr_io, tr_pf, tr_po, pad_id, dev, batch_size=args.batch_size)
        H_ev_by_d = ts.extract_student_states_fp32(model, ev_if, ev_io, ev_pf, ev_po, pad_id, dev, batch_size=args.batch_size)

        ds_out = {}
        for dk, dep, blk in DEPTH_BLOCKS:
            H_tr = H_tr_by_d[dep].astype(np.float64)
            H_ev = H_ev_by_d[dep].astype(np.float64)
            ref_dep = committed_g["results_by_dataset"][ds_label]["by_depth"][dk]
            single_t = str(ref_dep["g0_single_teacher"])

            # Exact full-1024 train PCA of student state matching Test G / Item 48 bit-for-bit
            mu_s = H_tr.mean(axis=0, keepdims=True)
            Hc_tr = H_tr - mu_s
            vals, vecs = np.linalg.eigh((Hc_tr.T @ Hc_tr) / float(len(Hc_tr)))
            V_full = vecs[:, np.argsort(vals)[::-1]]
            Z_stu_tr_full = Hc_tr @ V_full
            Z_stu_ev_full = (H_ev - mu_s) @ V_full

            arms = {}
            for kw in (256, 512, 1024):
                s_ca = _norm_global_rms(Z_stu_tr_full[:, :kw])
                arms[f"Control_A_{kw}"] = {**UPSTREAM_PROVENANCE[f"Control_A_{kw}"], **_variance_spectrum_stats(s_ca)}

            # k=256 teacher donor arms
            z_g0_tr = dt[f"{pfx}_d{dep}_GPA_5Fam_tr"].astype(np.float64)
            z_g0_ev = dt[f"{pfx}_d{dep}_GPA_5Fam_ev"].astype(np.float64)
            z_gs_tr = dt[f"{pfx}_d{dep}_{single_t}_tr"].astype(np.float64)
            s_g0_256 = _norm_global_rms(z_g0_tr)
            s_gs_256 = _norm_global_rms(z_gs_tr)
            arms["G0_oracle_256"] = {**UPSTREAM_PROVENANCE["G0_oracle_256"], **_variance_spectrum_stats(s_g0_256)}
            arms["G0_single_256"] = {
                **UPSTREAM_PROVENANCE["G0_single_256"],
                "single_teacher": single_t,
                **_variance_spectrum_stats(s_gs_256),
            }
            arms["Control_B_256"] = {**UPSTREAM_PROVENANCE["Control_B_256"], **_variance_spectrum_stats(s_g0_256)}

            # Seed-dependent MLP / random-linear / G1 arms (all 5 seeds 101..105, exact Test G / Item 47 / Item 51 recipe)
            ca_rms = max(1e-12, float(np.sqrt(np.mean(Z_stu_tr_full[:, :256] ** 2))))
            ca_tr_256 = (Z_stu_tr_full[:, :256] / ca_rms).astype(np.float32)
            ca_ev_256 = (Z_stu_ev_full[:, :256] / ca_rms).astype(np.float32)
            g0_rms = max(1e-12, float(np.sqrt(np.mean(z_g0_tr ** 2))))
            g0_tr_256 = (z_g0_tr / g0_rms).astype(np.float32)
            g0_ev_256 = (z_g0_ev / g0_rms).astype(np.float32)
            H_tr32 = H_tr_by_d[dep]
            H_ev32 = H_ev_by_d[dep]

            seed_buckets = {
                "Control_A_mlp_random": [],
                "Control_A_rand_linear_256": [],
                "Control_A_mlp_self": [],
                "G1_learned": [],
            }
            for sd in SEEDS:
                _, pr_rnd, _, _ = tg.eval_random_g1_head_fp32(H_tr32, H_ev32, seed=sd * 31 + blk, dev=dev)
                seed_buckets["Control_A_mlp_random"].append(_variance_spectrum_stats(_norm_global_rms(pr_rnd)))

                _, pr_rlin, _, _ = tg.eval_rand_linear_head_fp32(H_tr32, H_ev32, seed=sd * 31 + blk, dev=dev)
                seed_buckets["Control_A_rand_linear_256"].append(_variance_spectrum_stats(_norm_global_rms(pr_rlin)))

                _, pr_slf, _, _, _, _ = tg.fit_g1_predictor_head_fp32(H_tr32, ca_tr_256, H_ev32, ca_ev_256, seed=sd * 31 + blk, dev=dev)
                seed_buckets["Control_A_mlp_self"].append(_variance_spectrum_stats(_norm_global_rms(pr_slf)))

                _, pr_g1, _, _, _, _ = tg.fit_g1_predictor_head_fp32(H_tr32, g0_tr_256, H_ev32, g0_ev_256, seed=sd * 31 + blk, dev=dev)
                seed_buckets["G1_learned"].append(_variance_spectrum_stats(_norm_global_rms(pr_g1)))

            for aname, slist in seed_buckets.items():
                arms[aname] = {**UPSTREAM_PROVENANCE[aname], **_avg_seed_spectra(slist)}

            ds_out[dk] = {"single_teacher": single_t, "arms": arms}
            print(
                f"  [67a {ds_label[:10]} {dk}] eff_rank(Shannon): CtrlA256={arms['Control_A_256']['eff_rank_shannon']} "
                f"CtrlA1024={arms['Control_A_1024']['eff_rank_shannon']} G0_256={arms['G0_oracle_256']['eff_rank_shannon']} "
                f"mlp_self={arms['Control_A_mlp_self']['eff_rank_shannon']} G1={arms['G1_learned']['eff_rank_shannon']} "
                f"mlp_rand={arms['Control_A_mlp_random']['eff_rank_shannon']} rand_lin={arms['Control_A_rand_linear_256']['eff_rank_shannon']}",
                flush=True,
            )
        out_cells[ds_label] = ds_out

    partial = {
        "phase": "student-arms",
        "device": f"{dev} ({gpu_name})",
        "results_by_dataset": out_cells,
        "elapsed_sec": round(time.time() - t0, 2),
    }
    args.partial_json.parent.mkdir(parents=True, exist_ok=True)
    args.partial_json.write_text(json.dumps(partial, indent=2) + "\n", encoding="utf-8")
    print(f"[ITEM67:STUDENT DONE] Saved {args.partial_json} in {partial['elapsed_sec']}s", flush=True)


def _phase_finalize_cpu(args):
    """Merge k=512 & k=1024 wide donor arms from `spec5b_wide_donors_k512_k1024.npz` on CPU and write final report."""
    t0 = time.time()
    partial = json.loads(args.partial_json.read_text(encoding="utf-8"))
    dw = np.load(args.wide_donors_npz, allow_pickle=True)

    arm_order = (
        "Control_A_256", "Control_A_512", "Control_A_1024",
        "G0_oracle_256", "G0_oracle_512", "G0_oracle_1024",
        "G0_single_256", "G0_single_512", "G0_single_1024",
        "Control_B_256", "Control_B_512", "Control_B_1024",
        "Control_A_mlp_self", "G1_learned",
        "Control_A_rand_linear_256", "Control_A_mlp_random",
    )

    out_ds = {}
    for ds_label, pfx in DATASETS:
        ds_out = {}
        for dk, dep, _blk in DEPTH_BLOCKS:
            cell = partial["results_by_dataset"][ds_label][dk]
            single_t = cell["single_teacher"]
            arms = dict(cell["arms"])
            for kw in (512, 1024):
                s_g0 = _norm_global_rms(dw[f"{pfx}_k{kw}_d{dep}_GPA_5Fam_tr"])
                s_gs = _norm_global_rms(dw[f"{pfx}_k{kw}_d{dep}_{single_t}_tr"])
                arms[f"G0_oracle_{kw}"] = {**UPSTREAM_PROVENANCE[f"G0_oracle_{kw}"], **_variance_spectrum_stats(s_g0)}
                arms[f"G0_single_{kw}"] = {
                    **UPSTREAM_PROVENANCE[f"G0_single_{kw}"],
                    "single_teacher": single_t,
                    **_variance_spectrum_stats(s_gs),
                }
                arms[f"Control_B_{kw}"] = {**UPSTREAM_PROVENANCE[f"Control_B_{kw}"], **_variance_spectrum_stats(s_g0)}
            ds_out[dk] = {
                "single_teacher": single_t,
                "arms": {a: arms[a] for a in arm_order if a in arms},
            }
        out_ds[ds_label] = ds_out

    report = {
        "status": "COMPLETE",
        "exploratory_only": True,
        "item": "Item 67a (Per-dimension training-split variance spectrum of every committed graft side state; zero graft training)",
        "definitions": {
            "top1_var_share": "max_j Var(s_j) / sum_j Var(s_j)",
            "top10_var_share": "sum(top-10 Var(s_j)) / sum_j Var(s_j)",
            "eff_rank_shannon": "exp(-sum_j p_j log p_j), p_j = Var(s_j) / sum_m Var(s_m) (Roy & Vetterli 2007)",
            "eff_rank_part_ratio": "(sum_j Var(s_j))^2 / sum_j Var(s_j)^2",
            "upstream_per_dim_standardised_any_arm": False,
            "summary_note": "ZERO committed graft arms were standardised per dimension upstream; all used one global scalar RMS.",
        },
        "results_by_dataset": out_ds,
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "elapsed_sec": round(time.time() - t0, 2),
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"[ITEM67:FINALIZE DONE] Saved {args.out_json} in {report['elapsed_sec']}s", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", required=True, choices=("student-arms", "finalize-cpu"))
    ap.add_argument("--donors-npz", type=Path)
    ap.add_argument("--wide-donors-npz", type=Path)
    ap.add_argument("--committed-test-g-report", type=Path, default=JPL_V4 / "exploratory_test_g_graft_report.json")
    ap.add_argument("--partial-json", type=Path, required=True)
    ap.add_argument("--out-json", type=Path, default=JPL_V4 / "exploratory_item67_graft_scale_spectrum_report.json")
    ap.add_argument("--batch-size", type=int, default=8)
    args = ap.parse_args()
    if args.phase == "student-arms":
        _phase_student_arms(args)
    else:
        _phase_finalize_cpu(args)


if __name__ == "__main__":
    main()
