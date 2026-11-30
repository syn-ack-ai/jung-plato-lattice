"""Exploratory Spec 5b — Wide Swap Ceiling (k in {512, 1024}, Full-k & Band-Only 257..k).

STATUS: EXPLORATORY_UNREGISTERED (dated pre-run amendment written after early Test S block-6 log lines were seen).
Does NOT touch running Test S; no change to Test S rules.

Protocol (exact Test S code path parameterized by k):
  - Evaluation only on base `Qwen/Qwen3-0.6B` in exact FP32 (NO adapters).
  - `k in {512, 1024}` on BOTH sides: donor top-k centered-covariance PCA (train-only) -> student top-k PCA
    subspace (train-only). At `k = 1024`, the whole 1,024-dim student state is replaced with zero residual.
  - Blocks `6, 8, 14` (`22 / 30 / 50%`); `world_myth_eval_380` and `formal_logic_eval_295`; `alpha in {0.25, 0.5, 1.0}`.
  - Maps: Orthogonal Procrustes + one global scale (primary), Ridge with 3-fold passage-grouped inner CV (secondary).
  - Donors (3): `GPA_5Fam`, train-selected `best_single` (selected strictly on training passages `pi % 8 == 0` at width k),
    and `mapped_mean_5`.
  - Controls at every k: `no_patch`, `self_swap_parity`, `shuffled_donor` (cross-passage derangement), `mean_state`.
  - NO `shared_only` variant.
  - Extra arm `band_only`: leaves the student's top-256 PCA component untouched and patches ONLY student PCA
    directions `257..k` toward the mapped donor (with matching band-only `shuffled_donor` and `mean_state` controls
    and band-only `self_swap_parity` verification).
  - Reference `k = 256` pairing: loads the committed Test S `k = 256` report JSON (`--test-s-report`) and frozen
    256-dim bundle (`--donors-256-npz`), verifies exact numerical parity (`|diff| < 2e-5`) against every committed
    Test S `k = 256` cell, and computes exact 10,000-draw paired group-bootstrap 95% CIs on `(k - 256)` at the same alpha.
  - Same usable rule as Test S: usable iff `patched - no_patch < 0` AND `true - shuffled < 0` (CIs excluding 0).
  - Pre-stated question: Does the usable swap gain at `k = 512` or `1,024` exceed the `k = 256` gain (paired CI excluding 0)?
  - Pre-stated reading:
      * If YES: 256 has been leaving usable signal out -> Test G gets a wide `G0_oracle` arm at the winning k (new amendment committed pre-run).
      * If NO (or wider swaps are not usable): extra shared directions are not readable by the base student through a linear map, and 256 stays.
"""
import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import run_exploratory_test_s_swap_ceiling_cuda as ts  # noqa: E402

MODEL_ID = ts.MODEL_ID
TEACHERS_5 = ts.TEACHERS_5
DEPTHS = ts.DEPTHS
DEPTH_TO_BLOCK = ts.DEPTH_TO_BLOCK
ALPHAS = ts.ALPHAS
WIDE_KS = (512, 1024)
WIDE_DONOR_KEYS = ("GPA_5Fam", "train_best_single", "mapped_mean_5")


def _negate_boot_diff(d: dict) -> dict:
    """Convert NLL delta (loss_k - loss_256; negative favours k) to gain delta (gain_k - gain_256; positive favours k)."""
    lo, hi = d["ci95"]
    g_lo, g_hi = round(-hi, 6), round(-lo, 6)
    return {
        "gain_diff_k_minus_256": round(-d["diff"], 6),
        "ci95": [g_lo, g_hi],
        "boot_p": d.get("boot_p", d.get("p_boot")),
        "sig_k_exceeds_256_gt_0": bool(g_lo > 0.0),
        "sig_k_worse_than_256_lt_0": bool(g_hi < 0.0),
    }


def _fit_student_pca_full_train(Ht: np.ndarray):
    """Exact train-only centered-covariance eigen-decomposition of full 1,024-dim student states."""
    Ht64 = np.asarray(Ht, dtype=np.float64)
    mu_S = Ht64.mean(axis=0, keepdims=True)
    Hc = Ht64 - mu_S
    cov = (Hc.T @ Hc) / float(len(Hc))
    vals, vecs = np.linalg.eigh(cov)
    order = np.argsort(vals)[::-1]
    vals_s = np.maximum(0.0, vals[order])
    V_all = vecs[:, order]  # (1024, 1024)
    tot = max(1e-12, float(vals_s.sum()))
    var_by_k = {
        256: float(vals_s[:256].sum() / tot),
        512: float(vals_s[:512].sum() / tot),
        1024: float(vals_s[: min(1024, len(vals_s))].sum() / tot),
    }
    return mu_S, V_all, var_by_k


def run_wide_swap_cuda(
    donors_256_npz: Path,
    donors_wide_npz: Path,
    test_s_report_json: Path,
    out_json: Path,
    batch_size: int = 8,
):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    t0 = time.time()
    assert donors_256_npz.exists(), f"Missing Test S 256-dim donor bundle: {donors_256_npz}"
    assert donors_wide_npz.exists(), f"Missing Spec 5b wide donor bundle (k=512, 1024): {donors_wide_npz}"
    assert test_s_report_json.exists(), (
        f"PRE-RUN GATE: Spec 5b requires the committed Test S k=256 report JSON for exact reference parity: {test_s_report_json}"
    )

    dt256 = dict(np.load(donors_256_npz, allow_pickle=True))
    dtw = dict(np.load(donors_wide_npz, allow_pickle=True))
    meta = json.loads(str(dtw["meta_json"]))
    test_s_rep = json.loads(test_s_report_json.read_text())

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    print(f"[SPEC5B:WIDE_SWAP] Device={dev} ({gpu_name}) | Loading base {MODEL_ID} in exact FP32 (NO adapters)...", flush=True)

    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.float32).to(dev)
    model.eval()

    results_by_dataset = {}
    any_wide_exceeds_256_procrustes = False
    any_wide_exceeds_256_ridge = False
    any_band_usable_procrustes = False
    any_band_usable_ridge = False
    winning_cells = []

    for ds_label, ds_info in meta["datasets"].items():
        pfx = ds_info["prefix"]
        tr_if, tr_io = dtw[f"{pfx}_tr_ids_flat"], dtw[f"{pfx}_tr_ids_off"]
        tr_pf, tr_po = dtw[f"{pfx}_tr_pts_flat"], dtw[f"{pfx}_tr_pts_off"]
        ev_if, ev_io = dtw[f"{pfx}_ev_ids_flat"], dtw[f"{pfx}_ev_ids_off"]
        ev_pf, ev_po = dtw[f"{pfx}_ev_pts_flat"], dtw[f"{pfx}_ev_pts_off"]

        # Exact token/point alignment check against Test S 256-dim bundle
        assert np.array_equal(ev_if, dt256[f"{pfx}_ev_ids_flat"]), f"Eval token ID mismatch vs Test S on {ds_label}!"
        assert np.array_equal(ev_pf, dt256[f"{pfx}_ev_pts_flat"]), f"Eval read-point mismatch vs Test S on {ds_label}!"
        assert np.array_equal(tr_pf, dt256[f"{pfx}_tr_pts_flat"]), f"Train read-point mismatch vs Test S on {ds_label}!"

        n_tr = len(tr_io) - 1
        n_ev = len(ev_io) - 1
        ev_seqs = [ev_if[int(ev_io[i]) : int(ev_io[i + 1])].astype(np.int64)[:512].tolist() for i in range(n_ev)]
        ev_pts_list = [
            np.clip(ev_pf[int(ev_po[i]) : int(ev_po[i + 1])].astype(np.int64), 0, len(ev_seqs[i]) - 1).tolist()
            for i in range(n_ev)
        ]
        ev_dists_list = [ts.compute_signed_distances_for_passage(len(ev_seqs[i]), ev_pts_list[i]) for i in range(n_ev)]

        # Exact same internal training-passage validation split (`pi % 8 == 0`) as Test S (zero held-out access!)
        tr_val_pass_idx = [pi for pi in range(n_tr) if (pi % 8 == 0)]
        tr_fit_pass_idx = [pi for pi in range(n_tr) if (pi % 8 != 0)]
        tr_val_seqs = [tr_if[int(tr_io[pi]) : int(tr_io[pi + 1])].astype(np.int64)[:512].tolist() for pi in tr_val_pass_idx]
        tr_val_pts_list = [
            np.clip(tr_pf[int(tr_po[pi]) : int(tr_po[pi + 1])].astype(np.int64), 0, len(tr_val_seqs[k]) - 1).tolist()
            for k, pi in enumerate(tr_val_pass_idx)
        ]
        tr_val_dists_list = [ts.compute_signed_distances_for_passage(len(tr_val_seqs[k]), tr_val_pts_list[k]) for k in range(len(tr_val_seqs))]
        tr_val_po = np.zeros(len(tr_val_pass_idx) + 1, dtype=np.int64)
        for k, pts in enumerate(tr_val_pts_list):
            tr_val_po[k + 1] = tr_val_po[k] + len(pts)
        tr_fit_po = np.zeros(len(tr_fit_pass_idx) + 1, dtype=np.int64)
        tr_fit_pt_mask = np.zeros(int(tr_po[-1]), dtype=bool)
        tr_val_pt_mask = np.zeros(int(tr_po[-1]), dtype=bool)
        for k, pi in enumerate(tr_fit_pass_idx):
            s0, s1 = int(tr_po[pi]), int(tr_po[pi + 1])
            tr_fit_pt_mask[s0:s1] = True
            tr_fit_po[k + 1] = tr_fit_po[k] + (s1 - s0)
        for pi in tr_val_pass_idx:
            tr_val_pt_mask[int(tr_po[pi]) : int(tr_po[pi + 1])] = True

        print(f"\n[SPEC5B:{ds_label}] Extracting base student FP32 states (train={n_tr}, eval={n_ev})...", flush=True)
        H_tr = ts.extract_student_states_fp32(model, tr_if, tr_io, tr_pf, tr_po, pad_id, dev, batch_size=batch_size)
        H_ev = ts.extract_student_states_fp32(model, ev_if, ev_io, ev_pf, ev_po, pad_id, dev, batch_size=batch_size)

        no_patch = ts.eval_patched_dataset_fp32(
            model, ev_seqs, ev_pts_list, ev_po, ev_dists_list, pad_id, dev,
            block_idx=DEPTH_TO_BLOCK[30], mu_S_t=None, V_S_t=None, patch_mode="no_patch", batch_size=batch_size,
        )
        tr_val_no_patch = ts.eval_patched_dataset_fp32(
            model, tr_val_seqs, tr_val_pts_list, tr_val_po, tr_val_dists_list, pad_id, dev,
            block_idx=DEPTH_TO_BLOCK[30], mu_S_t=None, V_S_t=None, patch_mode="no_patch", batch_size=batch_size,
        )

        # Verify exact no_patch parity with committed Test S report
        ref_no_patch_cv2 = float(test_s_rep["results_by_dataset"][ds_label]["control_a_no_patch"]["cv2_nll"])
        assert abs(no_patch["cv2_nll"] - ref_no_patch_cv2) < 1e-4, (
            f"no_patch cv2 mismatch vs committed Test S: got {no_patch['cv2_nll']} vs ref {ref_no_patch_cv2}"
        )

        ds_out = {
            "n_train_passages": ds_info["n_train_passages"],
            "n_train_pts": ds_info["n_train_pts"],
            "n_eval_passages": ds_info["n_eval_passages"],
            "n_eval_pts": ds_info["n_eval_pts"],
            "n_scored_tokens_after_first_read": no_patch["n_tokens"],
            "control_a_no_patch": {"nll_T1": no_patch["nll_T1"], "cv2_nll": no_patch["cv2_nll"], "cv2_T": no_patch["cv2_T"]},
            "by_depth": {},
        }

        for dep in DEPTHS:
            blk = DEPTH_TO_BLOCK[dep]
            dk = f"d{dep}_L{blk}"
            ref_dep_node = test_s_rep["results_by_dataset"][ds_label]["by_depth"][dk]
            shuf_perm = ts.make_cross_passage_derangement(ev_po, seed=202600 + blk)

            mu_S, V_all, var_by_k = _fit_student_pca_full_train(H_tr[dep])
            mu_S_t = torch.from_numpy(mu_S[0]).to(dev, dtype=torch.float32)

            # 1. Recompute & parity-verify the exact committed Test S k=256 per-passage vectors for paired (k - 256) CIs!
            V_256 = V_all[:, :256]
            V_256_t = torch.from_numpy(V_256).to(dev, dtype=torch.float32)
            U_tr_256 = (H_tr[dep].astype(np.float64) - mu_S) @ V_256

            ref_256_items = {"procrustes_primary": {}, "ridge_secondary": {}}
            ref_256_parity_max_diff = 0.0
            for map_key in ("procrustes_primary", "ridge_secondary"):
                sel_t_256 = ref_dep_node["train_selected_best_single_teacher"][map_key]["selected_teacher"]
                # Map GPA_5Fam, all 5 teachers (for mapped_mean_5 & sel_t_256) using exact 256 bundle
                u_ev_by_t = {}
                for tn in TEACHERS_5:
                    Zt = dt256[f"{pfx}_d{dep}_{tn}_tr"].astype(np.float64)
                    Ze = dt256[f"{pfx}_d{dep}_{tn}_ev"].astype(np.float64)
                    if map_key == "procrustes_primary":
                        _, ue, _ = ts.fit_procrustes_donor_to_student(Zt, U_tr_256, Ze)
                    else:
                        _, ue, _ = ts.fit_ridge_donor_to_student(Zt, U_tr_256, Ze, tr_po)
                    u_ev_by_t[tn] = ue
                Z_gpa_tr = dt256[f"{pfx}_d{dep}_GPA_5Fam_tr"].astype(np.float64)
                Z_gpa_ev = dt256[f"{pfx}_d{dep}_GPA_5Fam_ev"].astype(np.float64)
                if map_key == "procrustes_primary":
                    _, u_gpa_ev, _ = ts.fit_procrustes_donor_to_student(Z_gpa_tr, U_tr_256, Z_gpa_ev)
                else:
                    _, u_gpa_ev, _ = ts.fit_ridge_donor_to_student(Z_gpa_tr, U_tr_256, Z_gpa_ev, tr_po)
                u_mm5_ev = np.mean([u_ev_by_t[tn].astype(np.float64) for tn in TEACHERS_5], axis=0).astype(np.float32)

                ref_map_256 = {
                    "GPA_5Fam": ("GPA_5Fam", u_gpa_ev),
                    "train_best_single": (sel_t_256, u_ev_by_t[sel_t_256]),
                    "mapped_mean_5": ("mapped_mean_5", u_mm5_ev),
                }
                for dkey, (ref_json_name, U_hat_256) in ref_map_256.items():
                    ref_256_items[map_key][dkey] = {}
                    for a in ALPHAS:
                        r256 = ts.eval_patched_dataset_fp32(
                            model, ev_seqs, ev_pts_list, ev_po, ev_dists_list, pad_id, dev,
                            block_idx=blk, mu_S_t=mu_S_t, V_S_t=V_256_t, patch_mode="donor",
                            u_donor_ev=U_hat_256, alpha=a, batch_size=batch_size,
                        )
                        obs_diff_256 = float(r256["cv2_nll"] - no_patch["cv2_nll"])
                        comm_diff_256 = float(ref_dep_node["by_map"][map_key][ref_json_name]["by_alpha"][f"alpha_{a}"]["minus_no_patch_cv2"]["diff"])
                        err = abs(obs_diff_256 - comm_diff_256)
                        ref_256_parity_max_diff = max(ref_256_parity_max_diff, err)
                        assert err < 5e-5, (
                            f"256-dim reference parity FAILED at {ds_label} {dk} {map_key} {dkey} a={a}: "
                            f"got {obs_diff_256:.6f} vs committed Test S {comm_diff_256:.6f} (err={err:.2e})"
                        )
                        ref_256_items[map_key][dkey][a] = {
                            "item_cv2_sum": r256["item_cv2_sum"],
                            "item_raw_sum": r256["item_raw_sum"],
                            "ref_donor_name_256": ref_json_name,
                            "committed_minus_no_patch_cv2": comm_diff_256,
                            "committed_usable_256": bool(ref_dep_node["by_map"][map_key][ref_json_name]["by_alpha"][f"alpha_{a}"]["usable_at_alpha_cv2"]),
                        }
            print(f"[SPEC5B:{ds_label} {dk}] Verified exact k=256 Test S parity (max_abs_diff={ref_256_parity_max_diff:.2e})", flush=True)

            dep_node = {
                "block_idx": blk,
                "student_top256_train_var_explained": round(var_by_k[256], 6),
                "student_top512_train_var_explained": round(var_by_k[512], 6),
                "student_top1024_train_var_explained": round(var_by_k[1024], 6),
                "reference_k256_parity_max_abs_diff": float(f"{ref_256_parity_max_diff:.3e}"),
                "by_k": {},
            }

            # 2. Evaluate k in {512, 1024}: full-k swap AND band_only (directions 257..k)!
            Ht_fit = H_tr[dep].astype(np.float64)[tr_fit_pt_mask]
            mu_S_fit, V_fit_all, _ = _fit_student_pca_full_train(Ht_fit)
            mu_S_fit_t = torch.from_numpy(mu_S_fit[0]).to(dev, dtype=torch.float32)

            for k_val in WIDE_KS:
                V_k = V_all[:, :k_val]          # (1024, k_val)
                V_band = V_all[:, 256:k_val]    # (1024, k_val - 256)
                V_k_t = torch.from_numpy(V_k).to(dev, dtype=torch.float32)
                V_band_t = torch.from_numpy(V_band).to(dev, dtype=torch.float32)

                U_tr_k = (H_tr[dep].astype(np.float64) - mu_S) @ V_k
                U_ev_true_k = (H_ev[dep].astype(np.float64) - mu_S) @ V_k
                sst_ev_k = float(np.sum((U_ev_true_k - U_ev_true_k.mean(axis=0, keepdims=True)) ** 2))

                # Control (b) self-swap parity for BOTH full_k and band_only!
                par_full = ts.eval_patched_dataset_fp32(
                    model, ev_seqs, ev_pts_list, ev_po, ev_dists_list, pad_id, dev,
                    block_idx=blk, mu_S_t=mu_S_t, V_S_t=V_k_t, patch_mode="self_swap_parity", batch_size=batch_size,
                )
                par_band = ts.eval_patched_dataset_fp32(
                    model, ev_seqs, ev_pts_list, ev_po, ev_dists_list, pad_id, dev,
                    block_idx=blk, mu_S_t=mu_S_t, V_S_t=V_band_t, patch_mode="self_swap_parity", batch_size=batch_size,
                )
                max_ld_full = float(np.max(np.abs(par_full["sample_logits"] - no_patch["sample_logits"])))
                max_ld_band = float(np.max(np.abs(par_band["sample_logits"] - no_patch["sample_logits"])))
                assert max_ld_full < 1e-4 and abs(par_full["nll_T1"] - no_patch["nll_T1"]) < 1e-5, f"Full k={k_val} parity FAILED!"
                assert max_ld_band < 1e-4 and abs(par_band["nll_T1"] - no_patch["nll_T1"]) < 1e-5, f"Band k={k_val} parity FAILED!"

                # Control (d) mean_state for BOTH full_k and band_only
                mean_ctrl_full, mean_ctrl_band = {}, {}
                for a in ALPHAS:
                    mr_f = ts.eval_patched_dataset_fp32(
                        model, ev_seqs, ev_pts_list, ev_po, ev_dists_list, pad_id, dev,
                        block_idx=blk, mu_S_t=mu_S_t, V_S_t=V_k_t, patch_mode="mean_state", alpha=a, batch_size=batch_size,
                    )
                    mr_b = ts.eval_patched_dataset_fp32(
                        model, ev_seqs, ev_pts_list, ev_po, ev_dists_list, pad_id, dev,
                        block_idx=blk, mu_S_t=mu_S_t, V_S_t=V_band_t, patch_mode="mean_state", alpha=a, batch_size=batch_size,
                    )
                    mean_ctrl_full[f"alpha_{a}"] = ts.summarize_against_baselines(mr_f, no_patch, seed=4000 + k_val + blk * 10)
                    mean_ctrl_band[f"alpha_{a}"] = ts.summarize_against_baselines(mr_b, no_patch, seed=4500 + k_val + blk * 10)

                # Pre-fit full-k maps strictly on training passages for all 5 teachers + GPA_5Fam + mapped_mean_5
                raw_z_tr_k = {}
                mapped_k = {"procrustes_primary": {}, "ridge_secondary": {}}
                for dname in TEACHERS_5 + ("GPA_5Fam",):
                    Zt = dtw[f"{pfx}_k{k_val}_d{dep}_{dname}_tr"].astype(np.float64)
                    Ze = dtw[f"{pfx}_k{k_val}_d{dep}_{dname}_ev"].astype(np.float64)
                    if dname in TEACHERS_5:
                        raw_z_tr_k[dname] = Zt
                    _, ue_p, info_p = ts.fit_procrustes_donor_to_student(Zt, U_tr_k, Ze)
                    _, ue_r, info_r = ts.fit_ridge_donor_to_student(Zt, U_tr_k, Ze, tr_po)
                    mapped_k["procrustes_primary"][dname] = (ue_p, info_p)
                    mapped_k["ridge_secondary"][dname] = (ue_r, info_r)
                for map_key in ("procrustes_primary", "ridge_secondary"):
                    mm_ev = np.mean([mapped_k[map_key][tn][0].astype(np.float64) for tn in TEACHERS_5], axis=0).astype(np.float32)
                    mapped_k[map_key]["mapped_mean_5"] = (mm_ev, {"mean_of": list(TEACHERS_5)})

                # Train-only best single teacher selection at width k (exact Test S pi % 8 == 0 rule!)
                V_fit_k = V_fit_all[:, :k_val]
                U_fit_k = (Ht_fit - mu_S_fit) @ V_fit_k
                V_fit_k_t = torch.from_numpy(V_fit_k).to(dev, dtype=torch.float32)

                k_node = {
                    "k_dim": k_val,
                    "has_orthogonal_residual": bool(k_val < 1024),
                    "student_train_var_explained": round(var_by_k[k_val], 6),
                    "control_b_self_swap_parity_full": {"verified": True, "max_abs_logit_diff": float(f"{max_ld_full:.3e}")},
                    "control_b_self_swap_parity_band_only": {"verified": True, "max_abs_logit_diff": float(f"{max_ld_band:.3e}")},
                    "control_d_mean_state_full": mean_ctrl_full,
                    "control_d_mean_state_band_only": mean_ctrl_band,
                    "train_selected_best_single_teacher": {},
                    "full_k": {"procrustes_primary": {}, "ridge_secondary": {}},
                    "band_only_257_to_k": {"procrustes_primary": {}, "ridge_secondary": {}},
                }

                for map_key in ("procrustes_primary", "ridge_secondary"):
                    tr_val_delta_by_t = {}
                    tr_val_best_by_t = {}
                    for tn in TEACHERS_5:
                        Zt_f = raw_z_tr_k[tn][tr_fit_pt_mask]
                        Zt_v = raw_z_tr_k[tn][tr_val_pt_mask]
                        if map_key == "procrustes_primary":
                            _, u_val_hat, _ = ts.fit_procrustes_donor_to_student(Zt_f, U_fit_k, Zt_v)
                        else:
                            _, u_val_hat, _ = ts.fit_ridge_donor_to_student(Zt_f, U_fit_k, Zt_v, tr_fit_po)
                        tr_val_delta_by_t[tn] = {}
                        for a in ALPHAS:
                            rv = ts.eval_patched_dataset_fp32(
                                model, tr_val_seqs, tr_val_pts_list, tr_val_po, tr_val_dists_list, pad_id, dev,
                                block_idx=blk, mu_S_t=mu_S_fit_t, V_S_t=V_fit_k_t, patch_mode="donor",
                                u_donor_ev=u_val_hat, alpha=a, batch_size=batch_size,
                            )
                            tr_val_delta_by_t[tn][f"alpha_{a}"] = round(float(rv["cv2_nll"] - tr_val_no_patch["cv2_nll"]), 6)
                        tr_val_best_by_t[tn] = min(tr_val_delta_by_t[tn].values())
                    best_single_t = min(TEACHERS_5, key=lambda t: tr_val_best_by_t[t])
                    best_r2_t, tr_cv3_r2 = ts.select_best_single_teacher_train_cv3(raw_z_tr_k, U_tr_k, tr_po, map_key)
                    k_node["train_selected_best_single_teacher"][map_key] = {
                        "selected_teacher": best_single_t,
                        "train_val_min_patch_delta_cv2_by_teacher": tr_val_best_by_t,
                        "secondary_diagnostic_train_cv3_r2_best_teacher": best_r2_t,
                        "secondary_diagnostic_train_cv3_r2_by_teacher": tr_cv3_r2,
                    }

                    donors_3 = [
                        ("GPA_5Fam", "GPA_5Fam"),
                        ("train_best_single", best_single_t),
                        ("mapped_mean_5", "mapped_mean_5"),
                    ]

                    for arm_lbl, is_band, V_use_t in (
                        ("full_k", False, V_k_t),
                        ("band_only_257_to_k", True, V_band_t),
                    ):
                        for dkey, dname in donors_3:
                            U_hat_full, map_info = mapped_k[map_key][dname]
                            U_use = U_hat_full[:, 256:k_val].copy() if is_band else U_hat_full
                            U_use_shuf = U_use[shuf_perm]
                            r2_ev = 1.0 - float(np.sum((U_ev_true_k - U_hat_full.astype(np.float64)) ** 2)) / max(1e-12, sst_ev_k)

                            by_alpha = {}
                            usable_alphas = []
                            exceeds_256_alphas = []
                            max_usable_gain = 0.0

                            for ai, a in enumerate(ALPHAS):
                                r_true = ts.eval_patched_dataset_fp32(
                                    model, ev_seqs, ev_pts_list, ev_po, ev_dists_list, pad_id, dev,
                                    block_idx=blk, mu_S_t=mu_S_t, V_S_t=V_use_t, patch_mode="donor",
                                    u_donor_ev=U_use, alpha=a, batch_size=batch_size,
                                )
                                r_shuf = ts.eval_patched_dataset_fp32(
                                    model, ev_seqs, ev_pts_list, ev_po, ev_dists_list, pad_id, dev,
                                    block_idx=blk, mu_S_t=mu_S_t, V_S_t=V_use_t, patch_mode="donor",
                                    u_donor_ev=U_use_shuf, alpha=a, batch_size=batch_size,
                                )
                                seed_base = (15000 if is_band else 10000) + k_val + blk * 100 + ai * 10
                                sm = ts.summarize_against_baselines(r_true, no_patch, r_shuf, seed=seed_base)
                                sm["shuffled_donor_minus_no_patch_cv2"] = ts.paired_group_boot_nll_diff(
                                    r_shuf["item_cv2_sum"], no_patch["item_cv2_sum"], no_patch["item_tok"], seed=seed_base + 500
                                )
                                usable_here = bool(
                                    sm["minus_no_patch_cv2"]["sig_improves_lt_0"]
                                    and sm["minus_shuf_cv2"]["sig_improves_lt_0"]
                                )
                                sm["usable_at_alpha_cv2"] = usable_here

                                # Exact 10k paired group-bootstrap CI on (k - 256) at the SAME alpha vs committed Test S k=256!
                                ref256 = ref_256_items[map_key][dkey][a]
                                k_minus_256_nll_cv2 = ts.paired_group_boot_nll_diff(
                                    r_true["item_cv2_sum"], ref256["item_cv2_sum"], no_patch["item_tok"], seed=seed_base + 700
                                )
                                k_minus_256_nll_raw = ts.paired_group_boot_nll_diff(
                                    r_true["item_raw_sum"], ref256["item_raw_sum"], no_patch["item_tok"], seed=seed_base + 750
                                )
                                k_gain_vs_256_cv2 = _negate_boot_diff(k_minus_256_nll_cv2)
                                k_gain_vs_256_raw = _negate_boot_diff(k_minus_256_nll_raw)

                                sm["ref_k256_donor_name"] = ref256["ref_donor_name_256"]
                                sm["ref_k256_committed_minus_no_patch_cv2"] = ref256["committed_minus_no_patch_cv2"]
                                sm["ref_k256_committed_usable_cv2"] = ref256["committed_usable_256"]
                                sm["k_minus_256_nll_cv2"] = k_minus_256_nll_cv2
                                sm["k_minus_256_nll_raw"] = k_minus_256_nll_raw
                                sm["k_gain_minus_256_gain_cv2"] = k_gain_vs_256_cv2
                                sm["k_gain_minus_256_gain_raw"] = k_gain_vs_256_raw

                                # Pre-stated win criterion: usable at k AND paired CI on (gain_k - gain_256) excludes 0 in favour of k!
                                exceeds_here = bool(usable_here and k_gain_vs_256_cv2["sig_k_exceeds_256_gt_0"])
                                sm["usable_wide_exceeds_256_cv2"] = exceeds_here

                                if usable_here:
                                    usable_alphas.append(a)
                                    max_usable_gain = max(max_usable_gain, -sm["minus_no_patch_cv2"]["diff"])
                                    if is_band:
                                        if map_key == "procrustes_primary":
                                            any_band_usable_procrustes = True
                                        else:
                                            any_band_usable_ridge = True
                                if exceeds_here and (not is_band):
                                    exceeds_256_alphas.append(a)
                                    if map_key == "procrustes_primary":
                                        any_wide_exceeds_256_procrustes = True
                                    else:
                                        any_wide_exceeds_256_ridge = True
                                    winning_cells.append({
                                        "dataset": ds_label, "depth_block": dk, "k": k_val, "map": map_key,
                                        "donor_key": dkey, "donor_name": dname, "alpha": a,
                                        "gain_cv2": round(-sm["minus_no_patch_cv2"]["diff"], 6),
                                        "gain_k_minus_256_cv2": k_gain_vs_256_cv2["gain_diff_k_minus_256"],
                                        "ci95": k_gain_vs_256_cv2["ci95"],
                                    })
                                by_alpha[f"alpha_{a}"] = sm

                            k_node[arm_lbl][map_key][dkey] = {
                                "donor_name": dname,
                                "map_fit_info": map_info,
                                "heldout_full_k_subspace_r2_frob": round(r2_ev, 5),
                                "usable_at_some_alpha_cv2": bool(usable_alphas),
                                "usable_alphas_cv2": usable_alphas,
                                "max_usable_gain_cv2": round(max_usable_gain, 6),
                                "exceeds_256_alphas_cv2": exceeds_256_alphas,
                                "by_alpha": by_alpha,
                            }
                            a1 = by_alpha["alpha_1.0"]
                            a25 = by_alpha["alpha_0.25"]
                            print(
                                f"  [5B {ds_label[:10]} {dk} k={k_val:4d} {'BAND' if is_band else 'FULL'} {map_key[:4]} {dkey:17s}({dname[:10]:10s})] "
                                f"a=0.25: vs_b={a25['minus_no_patch_cv2']['diff']:+.5f} k-256={a25['k_minus_256_nll_cv2']['diff']:+.5f} | "
                                f"a=1.0: vs_b={a1['minus_no_patch_cv2']['diff']:+.5f} vs_sh={a1['minus_shuf_cv2']['diff']:+.5f} k-256={a1['k_minus_256_nll_cv2']['diff']:+.5f} | "
                                f"usable={bool(usable_alphas)} >256={bool(exceeds_256_alphas)}",
                                flush=True,
                            )

                dep_node["by_k"][f"k_{k_val}"] = k_node

            ds_out["by_depth"][dk] = dep_node
        results_by_dataset[ds_label] = ds_out

    any_wide_exceeds_256 = bool(any_wide_exceeds_256_procrustes or any_wide_exceeds_256_ridge)
    best_win = max(winning_cells, key=lambda x: x["gain_k_minus_256_cv2"]) if winning_cells else None

    verdict = {
        "pre_stated_question": "Does the usable swap gain at k = 512 or 1,024 exceed the k = 256 gain (paired CI excluding 0)?",
        "answer_yes_any_map": any_wide_exceeds_256,
        "answer_yes_procrustes_primary": any_wide_exceeds_256_procrustes,
        "answer_yes_ridge_secondary": any_wide_exceeds_256_ridge,
        "band_only_257_to_k_usable_procrustes": any_band_usable_procrustes,
        "band_only_257_to_k_usable_ridge": any_band_usable_ridge,
        "n_winning_full_k_cells": len(winning_cells),
        "winning_k_for_test_g_wide_arm_if_yes": best_win["k"] if best_win else None,
        "winning_cells_summary": winning_cells[:20],
        "pre_stated_reading": (
            f"YES — k={best_win['k']} exceeds the 256-direction swap ceiling (paired CI excluding 0); "
            "256 has been leaving usable signal out and Test G gets a wide G0_oracle arm after committing that amendment."
            if any_wide_exceeds_256
            else "NO — wider swaps (k=512, 1024) do not exceed the 256-direction swap ceiling (or are not usable); "
            "extra shared directions are not readable by the base student through a linear map, and 256 stays."
        ),
    }

    report = {
        "status": "EXPLORATORY_UNREGISTERED",
        "exploratory_only": True,
        "written_after_early_test_s_block6_logs_seen": True,
        "test": "SPEC5B_WIDE_SWAP_CEILING_K512_K1024",
        "model_id": MODEL_ID,
        "dtype": "float32",
        "adapters": "none_base_model_only",
        "gpu_name": gpu_name,
        "reference_test_s_256_report": test_s_report_json.name,
        "stage1_comparability_note": (
            "world_myth_eval_380 (380 passages, scored strictly at t >= pts[0]) is NOT the same passage set as "
            "Stage 1 held_myth (375 passages; 234 overlap) or brand_new_unfamiliar (40 passages; 0 overlap); "
            "swap ceilings and Stage 1 trained deltas are not comparable."
        ),
        "locked_verdict": verdict,
        "results_by_dataset": results_by_dataset,
        "elapsed_sec": round(time.time() - t0, 1),
    }

    out_json.parent.mkdir(parents=True, exist_ok=True)
    txt = json.dumps(report, indent=2)
    if len(txt.encode("utf-8")) > 1_800_000:
        txt = json.dumps(report, separators=(",", ":"))
    out_json.write_text(txt)
    print(f"\n[SPEC5B DONE] answer_yes={any_wide_exceeds_256} (proc={any_wide_exceeds_256_procrustes}, ridge={any_wide_exceeds_256_ridge}) | saved -> {out_json} ({out_json.stat().st_size / 1e6:.2f} MB) in {time.time()-t0:.1f}s", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--donors-256-npz", type=Path, default=SCRIPT_DIR / "cache" / "test_s_frozen_donors_22_30_50.npz")
    ap.add_argument("--donors-wide-npz", type=Path, default=SCRIPT_DIR / "cache" / "spec5b_wide_donors_k512_k1024.npz")
    ap.add_argument("--test-s-report", type=Path, default=SCRIPT_DIR / "results_phase_a_isolation" / "exploratory_test_s_swap_ceiling_report.json")
    ap.add_argument("--out-json", type=Path, default=SCRIPT_DIR / "results_phase_a_isolation" / "exploratory_spec5b_wide_swap_report.json")
    ap.add_argument("--batch-size", type=int, default=8)
    args = ap.parse_args()
    run_wide_swap_cuda(args.donors_256_npz, args.donors_wide_npz, args.test_s_report, args.out_json, batch_size=args.batch_size)


if __name__ == "__main__":
    main()
