"""PCA Robustness Extension (CPU-Only, Cached Activations): k-Sensitivity on World Myth & Code 5-Family Ladders.

Registered value remains STRICTLY `k = 256`; nothing here may be used to re-select `k`.
Committed prior to running. Reports every `k` in {128, 256, 512}.

Scope:
  - World Myth 5-family ladder (`exp264_world_myth_jung`, 380 held-out passages / 2,750 pts)
  - Code 5-family ladder (`exp267_code_5fam_6depth`, 399 held-out functions / 4,279 pts)
  - Depths: 50%, 70%, 85%, 90%
  - Dimensionalities: k in {128, 256, 512} (train-split centered-covariance PCA, no standardization)
  - Contrast: equal-weight `GPA_5Fam` minus best single teacher under BOTH:
      (a) best single teacher per depth/map/target (in-sample max, favouring single teacher)
      (b) fixed pre-selected teacher (`mistral7b` for myth, `llama31_8b` for code)
    evaluated under BOTH **Ridge** (dual Gram + 3-fold inner group CV over `ALPHAS`) and
    **rotation-only Procrustes** (global scale), using the IDENTICAL 2-fold group-aware split
    (`seed = 2588`) and 10,000-draw paired group-bootstrap 95% CIs as `unified_ridge_procrustes_ladder_report.json`.

Pre-stated question:
  Does the deep-code equal-weight `GPA_5Fam` deficit at `k = 256` (-0.041 to -0.050 Ridge) move toward
  zero at `k = 512`? Note that raw R^2_frob levels across `k` are not directly comparable because the
  target PCA subspace changes with `k`; the comparison tracks the within-k `GPA_5Fam - best_single`
  contrast at each `k` in {128, 256, 512}.
"""
import json
import os
from pathlib import Path
import sys
import time

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[5]
RIG_DIR = Path(__file__).resolve().parent.parent
JPL_V4 = RIG_DIR / "v4_reasoning_unlock"
SYS_ROOT = Path(os.environ.get("SYSTEMONE_ROOT", str(REPO_ROOT.parent)))
E258_DIR = SYS_ROOT / "exp258_code_lattice"
E261_DIR = SYS_ROOT / "exp261_whole_model"
E264_DIR = SYS_ROOT / "exp264_world_myth_jung"
E267_DIR = SYS_ROOT / "exp267_code_5fam_6depth"

for p in (str(Path(__file__).resolve().parent), str(RIG_DIR), str(E258_DIR), str(E264_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

import extract_and_align_code_lattice as cl  # noqa: E402
import extract_world_myth_5fam_mlx as e264  # noqa: E402
import run_unified_ridge_procrustes_ladder_cpu as ul  # noqa: E402

K_LIST = (128, 256, 512)
DEPTHS = (50, 70, 85, 90)
TEACHERS_5 = ("gemma4_31b", "qwen38_27b", "inkling2_mini", "llama31_8b", "mistral7b")
BLINDS = ("phi4_mini", "olmo3_7b")
ALL_7 = TEACHERS_5 + BLINDS


def eval_ladder_k_sensitivity(ds_label: str, raw_dir: Path, pfx: str, tr_rows_path: Path, ev_rows_path: Path,
                              d_pack, fixed_ref_teacher: str, tok, stratify_fn=None):
    """Exact same 2-fold group-aware split (`seed = 2588`) and 10k paired group-bootstrap CIs as unified ladder."""
    q_enc = lambda s: tok.encode(s, add_special_tokens=False)
    raw = {k: np.load(raw_dir / f"{pfx}_{k}.npz", allow_pickle=True) for k in ALL_7}
    tr_rows = [json.loads(l) for l in open(tr_rows_path) if l.strip()]
    if stratify_fn is not None:
        tr_rows = stratify_fn(tr_rows)
    ev_rows = [json.loads(l) for l in open(ev_rows_path) if l.strip()]

    def keep_mask(rows, split_pfx):
        ks = []
        for i, r in enumerate(rows):
            ns = len(r["segs"])
            ok_m = all(bool(raw[k][f"{split_pfx}_ok"][i]) and int(raw[k][f"{split_pfx}_cnt"][i]) == ns for k in ALL_7)
            q_ids, q_pts = cl.boundary_token_indices(q_enc, r["segs"], allow_merge_tie=True)
            ks.append(ok_m and (4 <= len(q_ids) <= 512) and (len(q_pts) == ns))
        return np.array(ks, dtype=bool)

    tr_k = keep_mask(tr_rows, "tr")
    ev_k = keep_mask(ev_rows, "ev")
    grps = d_pack["ev_pt_groups"].tolist()
    folds, uniq_g, g_ids = ul.make_2fold_groups(grps)
    n_groups = len(uniq_g)

    ds_out = {
        "fixed_preselected_teacher": fixed_ref_teacher,
        "n_train_passages": int(tr_k.sum()),
        "n_eval_groups": int(n_groups),
        "n_eval_pts": int(len(grps)),
        "fold_split_seed": 2588,
        "by_depth": {},
    }

    for dep in DEPTHS:
        # Precompute train-only PCA top-512 ONCE per model at this depth (exact match to pca_project!)
        pca_cache = {}
        for mk in ALL_7:
            Xtr = cl._slice_keep(raw[mk][f"tr_pts_{dep}"], raw[mk]["tr_cnt"], raw[mk]["tr_ok"], tr_k).astype(np.float64)
            Xev = cl._slice_keep(raw[mk][f"ev_pts_{dep}"], raw[mk]["ev_cnt"], raw[mk]["ev_ok"], ev_k).astype(np.float64)
            assert Xev.shape[0] == len(grps), f"{ds_label} d={dep} {mk} eval len mismatch"
            mu = Xtr.mean(axis=0, keepdims=True)
            Xc = Xtr - mu
            cov = (Xc.T @ Xc) / float(len(Xc))
            vals, vecs = np.linalg.eigh(cov)
            order = np.argsort(vals)[::-1]
            max_k = max(K_LIST)
            V_max = vecs[:, order[:max_k]]
            tot_v = float(np.maximum(0.0, vals).sum())
            pca_cache[mk] = (Xc @ V_max, (Xev - mu) @ V_max, vals[order[:max_k]], tot_v)

        dep_out = {}
        for kv in K_LIST:
            Ztr, Zev, var_k = {}, {}, {}
            for mk in ALL_7:
                Ztr_m, Zev_m, v_ord, tot_v = pca_cache[mk]
                zt, ze = Ztr_m[:, :kv], Zev_m[:, :kv]
                rms = float(np.sqrt(np.mean(zt ** 2)))
                Ztr[mk] = zt / max(1e-12, rms)
                Zev[mk] = ze / max(1e-12, rms)
                var_k[mk] = round(float(v_ord[:kv].sum() / max(1e-12, tot_v)), 6)

            _, gpa5_ev = cl.gpa_consensus([Ztr[t] for t in TEACHERS_5], [Zev[t] for t in TEACHERS_5], n_iters=10)
            cands = {t: Zev[t] for t in TEACHERS_5}
            cands["GPA_5Fam"] = gpa5_ev

            # Score all 5 single teachers + GPA_5Fam under rotation-only Procrustes & Ridge on BOTH blind targets
            res_map = {"procrustes": {}, "ridge": {}}
            for cname, Xmat in cands.items():
                # Build dual Grams ONCE per candidate across the 2 folds
                grams = {}
                for tf in (0, 1):
                    tr_m, te_m = folds != tf, folds == tf
                    mx = Xmat[tr_m].mean(axis=0, keepdims=True)
                    Xc_tr, Xc_te = Xmat[tr_m] - mx, Xmat[te_m] - mx
                    grams[tf] = (Xc_tr @ Xc_tr.T, Xc_te @ Xc_tr.T)

                res_map["procrustes"][cname] = {}
                res_map["ridge"][cname] = {}
                for bk in BLINDS:
                    Y_ev = Zev[bk]
                    res_map["procrustes"][cname][bk] = ul.score_oof_procrustes(Xmat, Y_ev, folds, g_ids, n_groups, per_axis_scale=False)
                    res_map["ridge"][cname][bk] = ul.score_oof_ridge_gram(grams, Y_ev, folds, grps, g_ids, n_groups)

            # Summarize equal-weight GPA_5Fam minus best single teacher (rule a: in-sample max; rule b: fixed ref)
            k_summary = {"var_kept": var_k, "by_map": {}}
            for mkey in ("ridge", "procrustes"):
                # Mean across the 2 blind families (matching unified_ridge_procrustes_ladder_report.json!)
                single_means = {
                    t: float(np.mean([res_map[mkey][t][bk]["r2_frob"] for bk in BLINDS]))
                    for t in TEACHERS_5
                }
                best_t_pooled = max(TEACHERS_5, key=lambda t: single_means[t])
                gpa_mean = float(np.mean([res_map[mkey]["GPA_5Fam"][bk]["r2_frob"] for bk in BLINDS]))
                diff_best_pooled = ul.paired_group_boot_diff(
                    res_map[mkey]["GPA_5Fam"], res_map[mkey][best_t_pooled], n_boot=10000, seed=2026 + dep * 10 + kv
                )
                diff_fixed_pooled = ul.paired_group_boot_diff(
                    res_map[mkey]["GPA_5Fam"], res_map[mkey][fixed_ref_teacher], n_boot=10000, seed=3026 + dep * 10 + kv
                )
                by_blind = {}
                for bk in BLINDS:
                    bt_bk = max(TEACHERS_5, key=lambda t: res_map[mkey][t][bk]["r2_frob"])
                    by_blind[bk] = {
                        "gpa5_r2_frob": res_map[mkey]["GPA_5Fam"][bk]["r2_frob"],
                        "best_single_teacher": bt_bk,
                        "best_single_r2_frob": res_map[mkey][bt_bk][bk]["r2_frob"],
                        "gpa5_minus_best_single": ul.paired_group_boot_diff(
                            {bk: res_map[mkey]["GPA_5Fam"][bk]}, {bk: res_map[mkey][bt_bk][bk]}, n_boot=10000, seed=4026 + dep * 10 + kv
                        ),
                        "gpa5_minus_fixed_ref": ul.paired_group_boot_diff(
                            {bk: res_map[mkey]["GPA_5Fam"][bk]}, {bk: res_map[mkey][fixed_ref_teacher][bk]}, n_boot=10000, seed=5026 + dep * 10 + kv
                        ),
                        "chosen_alphas": res_map[mkey]["GPA_5Fam"][bk].get("chosen_alphas"),
                    }
                k_summary["by_map"][mkey] = {
                    "gpa5_mean_r2_frob": round(gpa_mean, 5),
                    "single_teacher_mean_r2_frob": {t: round(v, 5) for t, v in single_means.items()},
                    "best_single_teacher_pooled": best_t_pooled,
                    "gpa5_minus_best_single_pooled": diff_best_pooled,
                    "gpa5_minus_fixed_ref_pooled": diff_fixed_pooled,
                    "by_blind_target": by_blind,
                }
            r_r = k_summary["by_map"]["ridge"]["gpa5_minus_best_single_pooled"]
            p_r = k_summary["by_map"]["procrustes"]["gpa5_minus_best_single_pooled"]
            print(
                f"[{ds_label:11s} d={dep:2d}% k={kv:3d}] "
                f"RIDGE GPA-best({k_summary['by_map']['ridge']['best_single_teacher_pooled'][:7]}): "
                f"{r_r['delta_r2_frob']:+.5f} {r_r['r2_boot_ci95']} | "
                f"PROC GPA-best({k_summary['by_map']['procrustes']['best_single_teacher_pooled'][:7]}): "
                f"{p_r['delta_r2_frob']:+.5f} {p_r['r2_boot_ci95']} | "
                f"gemma_var={100*var_k['gemma4_31b']:.1f}%",
                flush=True,
            )
            dep_out[f"k_{kv}"] = k_summary
        ds_out["by_depth"][f"depth_{dep}"] = dep_out
    return ds_out


def main():
    t0 = time.time()
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B")

    d264 = dict(np.load(E264_DIR / "targets_world_myth_5fam_gcca_gpa.npz", allow_pickle=True))
    d267 = dict(np.load(E267_DIR / "targets_code_5fam_6depth_gcca_gpa.npz", allow_pickle=True))

    res_myth = eval_ladder_k_sensitivity(
        "exp264_myth", E264_DIR / "cache", "raw_world_myth",
        E264_DIR / "data" / "world_myth_train.jsonl", E264_DIR / "data" / "world_myth_eval.jsonl",
        d264, "mistral7b", tok, stratify_fn=lambda rs: e264.stratify_balanced(rs, per_work=100),
    )
    res_code = eval_ladder_k_sensitivity(
        "exp267_code", E267_DIR / "cache", "raw_code5f",
        E261_DIR / "code_train_ast_dense.jsonl", E261_DIR / "code_eval_ast_dense.jsonl",
        d267, "llama31_8b", tok, stratify_fn=None,
    )

    # Pre-stated question summary: deep-code (70/85/90%) GPA_5Fam - best_single at k=128, 256, 512
    deep_code_check = {}
    for dep in (50, 70, 85, 90):
        dk = f"depth_{dep}"
        deep_code_check[dk] = {
            f"k_{kv}": {
                "ridge_delta": res_code["by_depth"][dk][f"k_{kv}"]["by_map"]["ridge"]["gpa5_minus_best_single_pooled"]["delta_r2_frob"],
                "ridge_ci95": res_code["by_depth"][dk][f"k_{kv}"]["by_map"]["ridge"]["gpa5_minus_best_single_pooled"]["r2_boot_ci95"],
                "proc_delta": res_code["by_depth"][dk][f"k_{kv}"]["by_map"]["procrustes"]["gpa5_minus_best_single_pooled"]["delta_r2_frob"],
                "proc_ci95": res_code["by_depth"][dk][f"k_{kv}"]["by_map"]["procrustes"]["gpa5_minus_best_single_pooled"]["r2_boot_ci95"],
            }
            for kv in K_LIST
        }

    report = {
        "description": (
            "PCA Robustness Extension (CPU-only, cached activations): k-sensitivity on World Myth (exp264) "
            "and Code (exp267) 5-family ladders at 50/70/85/90% depth for k in {128, 256, 512}. Registered k = 256 "
            "remains unchanged; values across k are not directly comparable in absolute level because the target "
            "PCA subspace changes with k."
        ),
        "registered_k": 256,
        "used_to_reselect_k": False,
        "pre_stated_question": "Does the deep-code equal-weight GPA_5Fam deficit at k = 256 (-0.041 to -0.050 Ridge) move toward zero at k = 512?",
        "deep_code_summary_by_k": deep_code_check,
        "world_myth_5fam_6depth": res_myth,
        "code_5fam_6depth": res_code,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    out_p = JPL_V4 / "pca_k_sensitivity_myth_code_ladders_report.json"
    out_p.write_text(json.dumps(report, indent=2))
    print(f"[PCA_K_LADDER DONE] in {time.time() - t0:.1f}s -> {out_p} ({out_p.stat().st_size / 1e6:.2f} MB)", flush=True)


if __name__ == "__main__":
    main()
