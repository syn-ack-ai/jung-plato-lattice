"""Exploratory Item-5 Add-On: Book-Level Split (Seen-Book vs. Unseen-Book) & Unseen-Book Myth
Controls for Part B Unconstrained vs. Source-Constrained E1.

STATUS: EXPLORATORY (UNREGISTERED).
Cites pre-Part-B commit `086dc9198d9d2912f17b7899d8dff35619c88bf8`.

Reuses the exact closed-form solves, lambdas, norm-matched shuffled (`shuffle_within_domain`)
and norm-matched random (`random_dw_matched`) controls from
`run_exploratory_bias_gain_radial_and_e1_cuda.py`, evaluating in canonical FP32 (raw T=1 and
2-fold CV temperature-scaled cv2) on:
  - `held_gut_seen_books`    (467 passages, 91,579 tokens, from 234 of the 265 fit books)
  - `held_gut_unseen_books`  (427 passages, 84,410 tokens, from 162 books with 0 fit overlap:
                              100 `held_gut_100` + 327 unseen-book unused `d_t` gut passages)
  - `held_myth_unseen_books` (380 passages, Odyssey + Phantastes, 0 book/13-gram overlap)
Merges the resulting book-split & unseen-book tables directly into
`results_exploratory_edits/exploratory_bias_gain_radial_and_constrained_e1_report.json`.
"""
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parent
EXP258_DIR = ROOT.parent / "exp258_code_lattice"
for p in (str(ROOT), str(EXP258_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

import eval_rigorous as ev  # noqa: E402
import recipe_rigorous as rec  # noqa: E402
import run_exploratory_bias_gain_radial_and_e1_cuda as ex  # noqa: E402
import run_exploratory_weight_edits_e1_e2_e3_cuda as e1_mod  # noqa: E402

PRE_PART_B_COMMIT = "086dc9198d9d2912f17b7899d8dff35619c88bf8"
SEEDS = ex.SEEDS
OUT_DIR = ex.OUT_DIR


def eval_book_splits_fp32(model, enl_seqs, seen_idx, unseen_idx, myth_seqs, pad_id, dev, batch_size=8):
    """One FP32 pass over held_gut_enlarged (sliced into seen_books and unseen_books) +
    one FP32 pass over held_myth_unseen_books."""
    enl_grps = list(range(len(enl_seqs)))
    _, nll_arr, ent_arr, tok_arr = ex.eval_set_temp_and_entropy_fast_fp32(
        model, enl_seqs, enl_grps, pad_id, dev, batch_size=batch_size, return_raw_arrays=True
    )
    si = np.asarray(seen_idx, dtype=np.int64)
    ui = np.asarray(unseen_idx, dtype=np.int64)
    seen_res = ex.finalize_tgrid_stats(nll_arr[si], ent_arr[si], tok_arr[si])
    unseen_res = ex.finalize_tgrid_stats(nll_arr[ui], ent_arr[ui], tok_arr[ui])
    myth_res = ex.eval_set_temp_and_entropy_fast_fp32(
        model, myth_seqs, list(range(len(myth_seqs))), pad_id, dev, batch_size=batch_size
    )
    return {
        "by_set": {
            "held_gut_seen_books": seen_res,
            "held_gut_unseen_books": unseen_res,
            "held_myth_unseen_books": myth_res,
        }
    }


def make_set_prediction_call(set_key, unc_vs_base, con_vs_base, con_vs_shuf_nm, con_vs_rand, wt2_unc_abs, wt2_con_abs, code_unc_abs, code_con_abs):
    """Apply the exact frozen `086dc91` Prediction A / B / not-decided rule to `set_key`,
    preserving the literal call AND adding `NO_UNCONSTRAINED_GAIN_ON_THIS_SET` when the
    unconstrained edit has no significant cv2 gain on `set_key`."""
    ub = unc_vs_base[set_key]["temp_scaled_cv2"]
    cb = con_vs_base[set_key]["temp_scaled_cv2"]
    cs = con_vs_shuf_nm[set_key]["temp_scaled_cv2"]
    cr = con_vs_rand[set_key]["temp_scaled_cv2"]
    u_g = float(ub["obs_diff"])
    u_sig = bool(ub["excludes_zero"] and u_g < 0.0)
    c_g = float(cb["obs_diff"])
    c_sig = bool(cb["excludes_zero"] and c_g < 0.0)
    c_ctrls = bool(cs["excludes_zero"] and float(cs["obs_diff"]) < 0.0 and cr["excludes_zero"] and float(cr["obs_diff"]) < 0.0)
    off_zero = bool((wt2_con_abs < wt2_unc_abs) and (code_con_abs < code_unc_abs))
    ret = (c_g / u_g) if u_g < -1e-6 else None
    if ret is not None and ret >= 0.70 and c_sig and c_ctrls and off_zero:
        call = "SUPPORTS_PREDICTION_A_OFFSET_IS_SIDE_EFFECT"
    elif (ret is not None and ret < 0.50) or (not c_sig) or (not c_ctrls):
        call = "SUPPORTS_PREDICTION_B_OFFSET_IS_EFFECT"
    else:
        call = "NOT_DECIDED_BY_PRE_STATED_RULE"
    return {
        "set": set_key,
        "call": call,
        "flag": None if u_sig else "NO_UNCONSTRAINED_GAIN_ON_THIS_SET",
        "unconstrained_vs_base_cv2": round(u_g, 6),
        "unconstrained_vs_base_cv2_ci95": [round(float(ub["boot_ci95_lo"]), 6), round(float(ub["boot_ci95_hi"]), 6)],
        "unconstrained_sig_gain_ci95": u_sig,
        "constrained_vs_base_cv2": round(c_g, 6),
        "constrained_vs_base_cv2_ci95": [round(float(cb["boot_ci95_lo"]), 6), round(float(cb["boot_ci95_hi"]), 6)],
        "retention": round(ret, 4) if ret is not None else None,
        "c_sig": c_sig,
        "c_ctrls": c_ctrls,
        "off_zero": off_zero,
        "wikitext2_abs_cv2_unc_to_con": [round(wt2_unc_abs, 6), round(wt2_con_abs, 6)],
        "dev_code_abs_cv2_unc_to_con": [round(code_unc_abs, 6), round(code_con_abs, 6)],
    }


def main():
    t0 = time.time()
    paths = ev.default_paths()
    dev = torch.device("cuda")
    tok = AutoTokenizer.from_pretrained(ev.MODEL_ID)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id

    book_split = json.loads((ROOT / "held_gut_enlarged_book_split.json").read_text())
    seen_idx = book_split["seen_indices"]
    unseen_idx = book_split["unseen_indices"]
    book_meta = {k: v for k, v in book_split.items() if not k.endswith("_indices")}

    report_p = OUT_DIR / "exploratory_bias_gain_radial_and_constrained_e1_report.json"
    assert report_p.exists(), f"Missing main report to merge into: {report_p}"
    main_rep = json.loads(report_p.read_text())

    model = AutoModelForCausalLM.from_pretrained(ev.MODEL_ID, dtype=torch.float32, attn_implementation="sdpa").to(dev)
    model.eval()

    d_t = dict(np.load(paths["targets_npz"], allow_pickle=True))
    d_c = dict(np.load(EXP258_DIR / "targets_qwen600m_code_lattice_30_50_70.npz", allow_pickle=True))
    tr_domains = d_t["tr_domains"]
    fit_idx, _ = rec.select_stratified_indices(tr_domains, n_fit=1200, seed=2026)

    sets, _ = ex.build_enlarged_eval_sets(tok, paths, d_t, d_c, fit_idx)
    enl_seqs = sets["held_gut_enlarged"][0]
    myth_seqs = sets["held_myth_unseen_books"][0]
    assert len(enl_seqs) == book_split["held_gut_enlarged_total"]
    split_names = ["held_gut_seen_books", "held_gut_unseen_books", "held_myth_unseen_books"]

    base_ev = eval_book_splits_fp32(model, enl_seqs, seen_idx, unseen_idx, myth_seqs, pad_id, dev)
    for sn in split_names:
        bs = base_ev["by_set"][sn]
        print(f"[ADDON:BASE {sn:23s}] T1={bs['nll_T1']:.6f} cv2={bs['cv2_nll']:.6f} T={bs['cv2_T']} tok={bs['n_tokens']}", flush=True)

    # Reconstruct exact same E1 unconstrained + constrained weight edits (identical seed & lambdas!)
    cov_seqs, _ = e1_mod.load_general_cov_sequences(tok, target_tokens=120000)
    r30_true, r50_true, pts_o = d_t["r3_30_tr"], d_t["r3_50_tr"], d_t["tr_pts_off"]

    def get_fit_targets(arr_all):
        return np.concatenate([arr_all[int(pts_o[i]):int(pts_o[i + 1])] for i in fit_idx], axis=0).astype(np.float64)

    true_frames = rec.fit_native_frames_indexed(
        model, d_t["tr_ids_flat"], d_t["tr_ids_off"], d_t["tr_pts_flat"], d_t["tr_pts_off"],
        {rec.LAYER_30: r30_true, rec.LAYER_50: r50_true}, fit_idx, pad_id, dev,
    )
    cov_base, kmean_cov_base, ncov_base = ex.compute_down_proj_cov_and_mean(model, cov_seqs, [8, 14], pad_id, dev)
    K_base, H_base, pass_ids = e1_mod.extract_fit_K_and_H(model, d_t, fit_idx, [8, 14], pad_id, dev)

    def make_dH(H_mat, Y_mat, fr):
        mu_x = fr["mu_x"].detach().cpu().numpy().astype(np.float64)
        V_q = fr["V_q"].detach().cpu().numpy().astype(np.float64)
        mu_y = fr["mu_y"].detach().cpu().numpy().astype(np.float64)
        R_star = fr["R_star"].detach().cpu().numpy().astype(np.float64)
        return ((Y_mat - mu_y) @ R_star - (H_mat - mu_x) @ V_q) @ V_q.T

    shuf_data = {}
    for sd in SEEDS:
        r30_s, r50_s, _ = rec.within_domain_segment_shuffle(r30_true, r50_true, pts_o, tr_domains, seed=sd)
        fr_s = rec.fit_native_frames_indexed(
            model, d_t["tr_ids_flat"], d_t["tr_ids_off"], d_t["tr_pts_flat"], d_t["tr_pts_off"],
            {rec.LAYER_30: r30_s, rec.LAYER_50: r50_s}, fit_idx, pad_id, dev,
        )
        shuf_data[sd] = {"r30": r30_s, "r50": r50_s, "frames": fr_s}

    lam8 = float(main_rep["part_B_unconstrained_vs_constrained_E1"]["block_8"]["chosen_lam"]["L8"])
    lam14 = float(main_rep["part_B_unconstrained_vs_constrained_E1"]["block_14"]["chosen_lam"]["L14"])
    lam14_seq = float(main_rep["part_B_unconstrained_vs_constrained_E1"]["both_8_14"]["chosen_lam"]["L14"])

    dH8_unc = make_dH(H_base[8], get_fit_targets(r30_true), true_frames[8])
    dW8_unc = ex.solve_closed_form_dw_constrained(K_base[8], dH8_unc, cov_base[8], ncov_base[8], lam8, None, False)
    dH14_unc = make_dH(H_base[14], get_fit_targets(r50_true), true_frames[14])
    dW14_unc = ex.solve_closed_form_dw_constrained(K_base[14], dH14_unc, cov_base[14], ncov_base[14], lam14, None, False)

    w8_orig = model.model.layers[8].mlp.down_proj.weight.data.clone()
    with torch.no_grad():
        model.model.layers[8].mlp.down_proj.weight.data.add_(torch.from_numpy(dW8_unc).to(dev, dtype=w8_orig.dtype))
    cov14_post8_unc, _, ncov14_post8_unc = ex.compute_down_proj_cov_and_mean(model, cov_seqs, [14], pad_id, dev)
    K14_post8_unc, H14_post8_unc, _ = e1_mod.extract_fit_K_and_H(model, d_t, fit_idx, [14], pad_id, dev)
    with torch.no_grad():
        model.model.layers[8].mlp.down_proj.weight.data.copy_(w8_orig)
    dH14_seq_unc = make_dH(H14_post8_unc[14], get_fit_targets(r50_true), true_frames[14])
    dW14_seq_unc = ex.solve_closed_form_dw_constrained(K14_post8_unc[14], dH14_seq_unc, cov14_post8_unc[14], ncov14_post8_unc[14], lam14_seq, None, False)

    dH8_con, _ = ex.project_out_mean_and_radial(dH8_unc, H_base[8])
    dW8_con = ex.solve_closed_form_dw_constrained(K_base[8], dH8_con, cov_base[8], ncov_base[8], lam8, kmean_cov_base[8], True)
    dH14_con, _ = ex.project_out_mean_and_radial(dH14_unc, H_base[14])
    dW14_con = ex.solve_closed_form_dw_constrained(K_base[14], dH14_con, cov_base[14], ncov_base[14], lam14, kmean_cov_base[14], True)

    with torch.no_grad():
        model.model.layers[8].mlp.down_proj.weight.data.add_(torch.from_numpy(dW8_con).to(dev, dtype=w8_orig.dtype))
    cov14_post8_con, kmean14_post8_con, ncov14_post8_con = ex.compute_down_proj_cov_and_mean(model, cov_seqs, [14], pad_id, dev)
    K14_post8_con, H14_post8_con, _ = e1_mod.extract_fit_K_and_H(model, d_t, fit_idx, [14], pad_id, dev)
    with torch.no_grad():
        model.model.layers[8].mlp.down_proj.weight.data.copy_(w8_orig)
    dH14_seq_con, _ = ex.project_out_mean_and_radial(make_dH(H14_post8_con[14], get_fit_targets(r50_true), true_frames[14]), H14_post8_con[14])
    dW14_seq_con = ex.solve_closed_form_dw_constrained(K14_post8_con[14], dH14_seq_con, cov14_post8_con[14], ncov14_post8_con[14], lam14_seq, kmean14_post8_con[14], True)

    def make_norm_matched_random_dw(true_dw, rng, k_constraints=None):
        R = rng.standard_normal(true_dw.shape).astype(np.float64)
        if k_constraints:
            Q, _ = np.linalg.qr(np.stack(k_constraints, axis=1))
            R = R - (R @ Q) @ Q.T
        R *= float(np.linalg.norm(true_dw, "fro")) / max(1e-12, float(np.linalg.norm(R, "fro")))
        return R.astype(np.float32)

    def run_dw(dw_dict, tag):
        saved = {}
        with torch.no_grad():
            for li, dw_np in dw_dict.items():
                mod = model.model.layers[li].mlp.down_proj
                saved[li] = mod.weight.data.clone()
                mod.weight.data.add_(torch.from_numpy(dw_np).to(dev, dtype=mod.weight.dtype))
        try:
            r = eval_book_splits_fp32(model, enl_seqs, seen_idx, unseen_idx, myth_seqs, pad_id, dev)
        finally:
            with torch.no_grad():
                for li, wo in saved.items():
                    model.model.layers[li].mlp.down_proj.weight.data.copy_(wo)
            del saved
            torch.cuda.empty_cache()
        ds = {sn: r["by_set"][sn]["cv2_nll"] - base_ev["by_set"][sn]["cv2_nll"] for sn in split_names}
        print(f"[ADDON:{tag:28s}] d_cv2 seen={ds['held_gut_seen_books']:+.5f} unseen={ds['held_gut_unseen_books']:+.5f} myth={ds['held_myth_unseen_books']:+.5f}", flush=True)
        return r

    config_specs = [
        ("block_8", [8], {8: lam8}, {8: dW8_unc}, {8: dW8_con}, {8: [K_base[8].mean(0), kmean_cov_base[8]]}),
        ("block_14", [14], {14: lam14}, {14: dW14_unc}, {14: dW14_con}, {14: [K_base[14].mean(0), kmean_cov_base[14]]}),
        ("both_8_14", [8, 14], {8: lam8, 14: lam14_seq}, {8: dW8_unc, 14: dW14_seq_unc}, {8: dW8_con, 14: dW14_seq_con},
         {8: [K_base[8].mean(0), kmean_cov_base[8]], 14: [K14_post8_con[14].mean(0), kmean14_post8_con[14]]}),
    ]

    addon_by_cfg = {}
    for cfg_name, target_layers, lam_map, unc_dws, con_dws, k_cons_map in config_specs:
        unc_t = run_dw(unc_dws, f"{cfg_name}:unc_true")
        con_t = run_dw(con_dws, f"{cfg_name}:con_true")
        unc_snm, unc_rnd, con_snm, con_rnd = [], [], [], []
        for sd in SEEDS:
            sd_obj = shuf_data[sd]
            for variant, is_con, ref_dws, nm_list, rnd_list in (
                ("unc", False, unc_dws, unc_snm, unc_rnd),
                ("con", True, con_dws, con_snm, con_rnd),
            ):
                sh_dws = {}
                if 8 in target_layers:
                    dh8_s = make_dH(H_base[8], get_fit_targets(sd_obj["r30"]), sd_obj["frames"][8])
                    if is_con:
                        dh8_s, _ = ex.project_out_mean_and_radial(dh8_s, H_base[8])
                        sh_dws[8] = ex.solve_closed_form_dw_constrained(K_base[8], dh8_s, cov_base[8], ncov_base[8], lam_map[8], kmean_cov_base[8], True)
                    else:
                        sh_dws[8] = ex.solve_closed_form_dw_constrained(K_base[8], dh8_s, cov_base[8], ncov_base[8], lam_map[8], None, False)
                if 14 in target_layers:
                    if 8 in target_layers:
                        with torch.no_grad():
                            model.model.layers[8].mlp.down_proj.weight.data.add_(torch.from_numpy(sh_dws[8]).to(dev, dtype=w8_orig.dtype))
                        K14_s, H14_s, _ = e1_mod.extract_fit_K_and_H(model, d_t, fit_idx, [14], pad_id, dev)
                        with torch.no_grad():
                            model.model.layers[8].mlp.down_proj.weight.data.copy_(w8_orig)
                        dh14_s = make_dH(H14_s[14], get_fit_targets(sd_obj["r50"]), sd_obj["frames"][14])
                        if is_con:
                            dh14_s, _ = ex.project_out_mean_and_radial(dh14_s, H14_s[14])
                            sh_dws[14] = ex.solve_closed_form_dw_constrained(K14_s[14], dh14_s, cov_base[14], ncov_base[14], lam_map[14], kmean_cov_base[14], True)
                        else:
                            sh_dws[14] = ex.solve_closed_form_dw_constrained(K14_s[14], dh14_s, cov_base[14], ncov_base[14], lam_map[14], None, False)
                    else:
                        dh14_s = make_dH(H_base[14], get_fit_targets(sd_obj["r50"]), sd_obj["frames"][14])
                        if is_con:
                            dh14_s, _ = ex.project_out_mean_and_radial(dh14_s, H_base[14])
                            sh_dws[14] = ex.solve_closed_form_dw_constrained(K_base[14], dh14_s, cov_base[14], ncov_base[14], lam_map[14], kmean_cov_base[14], True)
                        else:
                            sh_dws[14] = ex.solve_closed_form_dw_constrained(K_base[14], dh14_s, cov_base[14], ncov_base[14], lam_map[14], None, False)
                sh_nm = {li: (sh_dws[li] * (float(np.linalg.norm(ref_dws[li], "fro")) / max(1e-12, float(np.linalg.norm(sh_dws[li], "fro"))))).astype(np.float32) for li in target_layers}
                nm_list.append(run_dw(sh_nm, f"{cfg_name}:{variant}_shufNM_s{sd}"))
                rng_r = np.random.default_rng(sd + (77777 if is_con else 55555) + (100 if cfg_name == "both_8_14" else target_layers[0]))
                rd_dws = {li: make_norm_matched_random_dw(ref_dws[li], rng_r, k_cons_map[li] if is_con else None) for li in target_layers}
                rnd_list.append(run_dw(rd_dws, f"{cfg_name}:{variant}_rand_s{sd}"))

        u_con = {
            "true_minus_base": ex.contrast_eval_pair(unc_t, base_ev, split_names),
            "true_minus_shuf_norm_matched": ex.contrast_eval_pair(unc_t, unc_snm, split_names),
            "true_minus_rand_norm_matched": ex.contrast_eval_pair(unc_t, unc_rnd, split_names),
        }
        c_con = {
            "true_minus_base": ex.contrast_eval_pair(con_t, base_ev, split_names),
            "true_minus_shuf_norm_matched": ex.contrast_eval_pair(con_t, con_snm, split_names),
            "true_minus_rand_norm_matched": ex.contrast_eval_pair(con_t, con_rnd, split_names),
            "constrained_true_minus_unconstrained_true": ex.contrast_eval_pair(con_t, unc_t, split_names),
        }
        cfg_main = main_rep["part_B_unconstrained_vs_constrained_E1"][cfg_name]
        mc = cfg_main["pre_stated_prediction_call"]
        wt_u, wt_c = mc["wikitext2_abs_cv2_delta_unc_to_con"]
        cd_u, cd_c = mc["dev_code_abs_cv2_delta_unc_to_con"]

        # Unified table across held_gut_enlarged, held_gut_unseen_books, held_myth_unseen_books (+ seen_books)
        enl_call = make_set_prediction_call(
            "held_gut_enlarged",
            cfg_main["unconstrained"]["item_bootstrap_contrasts"]["true_minus_base"],
            cfg_main["constrained_no_mean_no_radial"]["item_bootstrap_contrasts"]["true_minus_base"],
            cfg_main["constrained_no_mean_no_radial"]["item_bootstrap_contrasts"]["true_minus_shuf_norm_matched"],
            cfg_main["constrained_no_mean_no_radial"]["item_bootstrap_contrasts"]["true_minus_rand_norm_matched"],
            wt_u, wt_c, cd_u, cd_c,
        )
        seen_call = make_set_prediction_call(
            "held_gut_seen_books",
            u_con["true_minus_base"], c_con["true_minus_base"],
            c_con["true_minus_shuf_norm_matched"], c_con["true_minus_rand_norm_matched"],
            wt_u, wt_c, cd_u, cd_c,
        )
        unseen_call = make_set_prediction_call(
            "held_gut_unseen_books",
            u_con["true_minus_base"], c_con["true_minus_base"],
            c_con["true_minus_shuf_norm_matched"], c_con["true_minus_rand_norm_matched"],
            wt_u, wt_c, cd_u, cd_c,
        )
        myth_call = make_set_prediction_call(
            "held_myth_unseen_books",
            u_con["true_minus_base"], c_con["true_minus_base"],
            c_con["true_minus_shuf_norm_matched"], c_con["true_minus_rand_norm_matched"],
            wt_u, wt_c, cd_u, cd_c,
        )
        unified_calls = {
            "held_gut_enlarged": enl_call,
            "held_gut_unseen_books": unseen_call,
            "held_myth_unseen_books": myth_call,
            "held_gut_seen_books": seen_call,
        }
        for sk_c, row_c in unified_calls.items():
            print(
                f"[ADDON:CALL {cfg_name:9s} {sk_c:22s}] unc={row_c['unconstrained_vs_base_cv2']:+.5f} "
                f"{row_c['unconstrained_vs_base_cv2_ci95']} | con={row_c['constrained_vs_base_cv2']:+.5f} "
                f"{row_c['constrained_vs_base_cv2_ci95']} | ret={row_c['retention']} c_sig={row_c['c_sig']} "
                f"c_ctrls={row_c['c_ctrls']} off_zero={row_c['off_zero']} | call={row_c['call']} flag={row_c['flag']}",
                flush=True,
            )
        addon_by_cfg[cfg_name] = {
            "unconstrained": {"true": ex.strip_eval_heavy(unc_t), "item_bootstrap_contrasts": u_con},
            "constrained_no_mean_no_radial": {"true": ex.strip_eval_heavy(con_t), "item_bootstrap_contrasts": c_con},
            "unified_set_prediction_calls": unified_calls,
        }

    # Merge into main report cleanly
    main_rep["pre_part_b_commit_sha"] = PRE_PART_B_COMMIT
    main_rep["book_level_overlap_audit"] = book_meta
    main_rep["item5_book_split_and_unseen_myth_addon"] = {
        "base": ex.strip_eval_heavy(base_ev),
        "by_config": addon_by_cfg,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    report_p.write_text(json.dumps(main_rep, indent=2), encoding="utf-8")
    print(f"[ADDON:DONE] Merged book-split & unseen-myth tables into {report_p} in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
