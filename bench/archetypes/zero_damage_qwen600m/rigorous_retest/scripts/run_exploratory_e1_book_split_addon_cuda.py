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
import math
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


@torch.no_grad()
def compute_vbar_sq_norms_for_dw(model_base, model_edit, dw_dict, set_seqs_map, pad_id, dev, batch_size=4):
    """Manipulation check (Item 2): exact squared L2 norm ||v_bar||_2^2 of set-wide mean logit shift
    v_bar = E_t[dz_c(t)] on every set for a single deterministic weight edit `dw_dict`."""
    saved = {}
    with torch.no_grad():
        for li, dw_np in dw_dict.items():
            mod = model_edit.model.layers[li].mlp.down_proj
            saved[li] = mod.weight.data.clone()
            mod.weight.data.add_(torch.from_numpy(dw_np).to(dev, dtype=mod.weight.dtype))
    V = int(model_base.config.vocab_size)
    out = {}
    try:
        for sname, seqs in set_seqs_map.items():
            sum_dz = torch.zeros(V, dtype=torch.float64, device=dev)
            n_tok = 0
            for s in range(0, len(seqs), batch_size):
                batch = seqs[s : s + batch_size]
                ml = max(len(x) for x in batch)
                inp = torch.full((len(batch), ml), pad_id, dtype=torch.long, device=dev)
                attn = torch.zeros((len(batch), ml), dtype=torch.long, device=dev)
                for bi, ids in enumerate(batch):
                    inp[bi, : len(ids)] = torch.tensor(ids, dtype=torch.long, device=dev)
                    attn[bi, : len(ids)] = 1
                lg_b = model_base(input_ids=inp, attention_mask=attn, use_cache=False).logits
                lg_e = model_edit(input_ids=inp, attention_mask=attn, use_cache=False).logits
                for bi, ids in enumerate(batch):
                    L = len(ids) - 1
                    z0 = lg_b[bi, :L].float()
                    ze = lg_e[bi, :L].float()
                    dzc = (ze - ze.mean(dim=-1, keepdim=True)) - (z0 - z0.mean(dim=-1, keepdim=True))
                    sum_dz += dzc.double().sum(dim=0)
                    n_tok += L
                    del z0, ze, dzc
                del lg_b, lg_e, inp, attn
            vb = sum_dz / max(1, n_tok)
            sq = float((vb ** 2).sum().item())
            out[sname] = {"v_bar_sq_norm": round(sq, 6), "v_bar_l2_norm": round(float(np.sqrt(sq)), 6), "n_tokens": n_tok}
        torch.cuda.empty_cache()
    finally:
        with torch.no_grad():
            for li, wo in saved.items():
                model_edit.model.layers[li].mlp.down_proj.weight.data.copy_(wo)
        del saved
        torch.cuda.empty_cache()
    return out


@torch.no_grad()
def run_jvp_first_order_mean_prop(model_base, model_edit, dw_dict, seqs, dev, source_layer=8):
    """Referee Item 2: Exact first-order Jacobian-vector product (torch.func.jvp) propagation of
    measured dh at `source_layer` through layers (source_layer+1..27) + final norm + lm_head.
    Reports at EVERY downstream layer m and at the vocab-centered logits:
      (a) predicted first-order mean shift (jvp_total, split into centered input-dependent
          sensitivity E[J(x)(dh - E[dh])] and source-mean term E[J(x)] E[dh]),
      (b) measured nonlinear mean shift,
      (c) share of measured mean shift explained at first order (R^2, cosine, projection share)
          vs higher-order nonlinear remainder."""
    model_base.eval()
    model_edit.eval()
    prev_b = getattr(model_base.config, "_attn_implementation", "sdpa")
    prev_e = getattr(model_edit.config, "_attn_implementation", "sdpa")
    model_base.set_attn_implementation("eager")
    model_edit.set_attn_implementation("eager")
    saved = {}
    for li, dw_np in dw_dict.items():
        mod = model_edit.model.layers[li].mlp.down_proj
        saved[li] = mod.weight.data.clone()
        mod.weight.data.add_(torch.from_numpy(dw_np).to(dev, dtype=mod.weight.dtype))

    n_layers = int(model_base.config.num_hidden_layers)
    d_model = int(model_base.config.hidden_size)
    V = int(model_base.config.vocab_size)
    down_layers = list(range(source_layer + 1, n_layers))

    def _run_prefix(mdl, inp_1):
        T = inp_1.shape[1]
        pos_ids = torch.arange(T, device=dev).unsqueeze(0)
        h = mdl.model.embed_tokens(inp_1)
        pe = mdl.model.rotary_emb(h, pos_ids)
        cm = torch.triu(torch.full((1, 1, T, T), float("-inf"), device=dev, dtype=h.dtype), diagonal=1)
        for li in range(source_layer + 1):
            h = mdl.model.layers[li](h, attention_mask=cm, position_embeddings=pe)
            if isinstance(h, tuple):
                h = h[0]
        return h, cm, pe

    try:
        # Pass 1: measure exact held-out mean dh_src = E_x[dh_src(x)] over the sequences
        sum_dh_src = torch.zeros(d_model, dtype=torch.float64, device=dev)
        sum_dh_src_sq = 0.0
        n_tok = 0
        for ids in seqs:
            inp_1 = torch.tensor(ids, dtype=torch.long, device=dev).unsqueeze(0)
            hb, _, _ = _run_prefix(model_base, inp_1)
            he, _, _ = _run_prefix(model_edit, inp_1)
            dh = (he - hb)[0].float()  # (T, d)
            sum_dh_src += dh.double().sum(dim=0)
            sum_dh_src_sq += float((dh.double() ** 2).sum().item())
            n_tok += int(dh.shape[0])
            del inp_1, hb, he, dh
        mu_dh_src = (sum_dh_src / max(1, n_tok)).float()  # (d,)
        src_mean_share = float(((mu_dh_src.double() ** 2).sum().item() * n_tok) / max(1e-20, sum_dh_src_sq))

        # Pass 2: exact JVP propagation of (i) measured dh_src and (ii) centered (dh_src - mu_dh_src)
        sum_meas_l = {m: torch.zeros(d_model, dtype=torch.float64, device=dev) for m in down_layers}
        sum_jvp_l = {m: torch.zeros(d_model, dtype=torch.float64, device=dev) for m in down_layers}
        sum_jvp_c_l = {m: torch.zeros(d_model, dtype=torch.float64, device=dev) for m in down_layers}
        sum_meas_v = torch.zeros(V, dtype=torch.float64, device=dev)
        sum_jvp_v = torch.zeros(V, dtype=torch.float64, device=dev)
        sum_jvp_c_v = torch.zeros(V, dtype=torch.float64, device=dev)
        checked_parity = False

        for ids in seqs:
            inp_1 = torch.tensor(ids, dtype=torch.long, device=dev).unsqueeze(0)
            hb, cm, pe = _run_prefix(model_base, inp_1)
            he, _, _ = _run_prefix(model_edit, inp_1)
            dh = he - hb
            dh_c = dh - mu_dh_src.view(1, 1, -1)

            def _fwd_tail(h_in):
                x = h_in
                outs = []
                for li in down_layers:
                    x = model_base.model.layers[li](x, attention_mask=cm, position_embeddings=pe)
                    if isinstance(x, tuple):
                        x = x[0]
                    outs.append(x)
                lg = model_base.lm_head(model_base.model.norm(x))
                return tuple(outs) + (lg,)

            prim, tang = torch.func.jvp(_fwd_tail, (hb,), (dh,))
            _, tang_c = torch.func.jvp(_fwd_tail, (hb,), (dh_c,))
            meas_e = _fwd_tail(he)

            if not checked_parity:
                ref_lg = model_base(input_ids=inp_1, use_cache=False).logits
                parity_err = float((prim[-1] - ref_lg).abs().max().item())
                assert parity_err < 1e-4, f"JVP tail parity mismatch: {parity_err:.3e}"
                checked_parity = True

            for idx_m, m in enumerate(down_layers):
                sum_meas_l[m] += (meas_e[idx_m] - prim[idx_m])[0].double().sum(dim=0)
                sum_jvp_l[m] += tang[idx_m][0].double().sum(dim=0)
                sum_jvp_c_l[m] += tang_c[idx_m][0].double().sum(dim=0)

            # Vocab-centered logit shift (matches v_bar definition!)
            dz_m = (meas_e[-1] - prim[-1])[0].float()
            dz_m = dz_m - dz_m.mean(dim=-1, keepdim=True)
            dz_j = tang[-1][0].float()
            dz_j = dz_j - dz_j.mean(dim=-1, keepdim=True)
            dz_jc = tang_c[-1][0].float()
            dz_jc = dz_jc - dz_jc.mean(dim=-1, keepdim=True)
            sum_meas_v += dz_m.double().sum(dim=0)
            sum_jvp_v += dz_j.double().sum(dim=0)
            sum_jvp_c_v += dz_jc.double().sum(dim=0)
            del inp_1, hb, he, dh, dh_c, prim, tang, tang_c, meas_e, dz_m, dz_j, dz_jc
        torch.cuda.empty_cache()
    finally:
        with torch.no_grad():
            for li, wo in saved.items():
                model_edit.model.layers[li].mlp.down_proj.weight.data.copy_(wo)
        model_base.set_attn_implementation(prev_b)
        model_edit.set_attn_implementation(prev_e)
        del saved
        torch.cuda.empty_cache()

    def _vec_stats(m_vec, j_vec, jc_vec):
        mv = m_vec / max(1, n_tok)
        jv = j_vec / max(1, n_tok)
        jcv = jc_vec / max(1, n_tok)
        jsv = jv - jcv  # source-mean propagated part E[J(x)] E[dh_src]
        rem = mv - jv   # higher-order / curvature remainder
        m_sq = float((mv ** 2).sum().item())
        j_sq = float((jv ** 2).sum().item())
        jc_sq = float((jcv ** 2).sum().item())
        js_sq = float((jsv ** 2).sum().item())
        rem_sq = float((rem ** 2).sum().item())
        dot_mj = float((mv * jv).sum().item())
        dot_mjc = float((mv * jcv).sum().item())
        dot_mjs = float((mv * jsv).sum().item())
        cos_mj = dot_mj / max(1e-20, math.sqrt(m_sq * j_sq))
        return {
            "meas_mean_sq_norm": round(m_sq, 6),
            "jvp_total_mean_sq_norm": round(j_sq, 6),
            "jvp_input_dep_mean_sq_norm": round(jc_sq, 6),
            "jvp_source_mean_prop_sq_norm": round(js_sq, 6),
            "higher_order_rem_sq_norm": round(rem_sq, 6),
            "first_order_r2_of_meas_mean": round(1.0 - rem_sq / max(1e-20, m_sq), 6),
            "first_order_cos_with_meas_mean": round(cos_mj, 6),
            "first_order_proj_share_of_meas_mean": round(dot_mj / max(1e-20, m_sq), 6),
            "input_dep_proj_share_of_meas_mean": round(dot_mjc / max(1e-20, m_sq), 6),
            "source_mean_proj_share_of_meas_mean": round(dot_mjs / max(1e-20, m_sq), 6),
            "higher_order_proj_share_of_meas_mean": round((m_sq - dot_mj) / max(1e-20, m_sq), 6),
        }

    per_layer = {f"L{m}": _vec_stats(sum_meas_l[m], sum_jvp_l[m], sum_jvp_c_l[m]) for m in down_layers}
    logits_st = _vec_stats(sum_meas_v, sum_jvp_v, sum_jvp_c_v)
    return {
        "source_layer": source_layer,
        "n_tokens": n_tok,
        "source_heldout_mean_energy_share": round(src_mean_share, 6),
        "logits_v_bar": logits_st,
        "per_downstream_layer": per_layer,
    }


def eval_book_splits_fp32(
    model, enl_seqs, seen_idx, unseen_idx, myth_seqs, pad_id, dev,
    extra_sets=None, hg100_n=100, batch_size=8,
):
    """One FP32 pass over held_gut_enlarged (sliced into enlarged, held_gut_100, seen_books,
    unseen_books) + one FP32 pass over held_myth_unseen_books (+ optional wikitext2/dev_code)."""
    enl_grps = list(range(len(enl_seqs)))
    enl_res, nll_arr, ent_arr, tok_arr = ex.eval_set_temp_and_entropy_fast_fp32(
        model, enl_seqs, enl_grps, pad_id, dev, batch_size=batch_size, return_raw_arrays=True
    )
    si = np.asarray(seen_idx, dtype=np.int64)
    ui = np.asarray(unseen_idx, dtype=np.int64)
    by_set = {
        "held_gut_enlarged": enl_res,
        "held_gut_100": ex.finalize_tgrid_stats(nll_arr[:hg100_n], ent_arr[:hg100_n], tok_arr[:hg100_n]),
        "held_gut_seen_books": ex.finalize_tgrid_stats(nll_arr[si], ent_arr[si], tok_arr[si]),
        "held_gut_unseen_books": ex.finalize_tgrid_stats(nll_arr[ui], ent_arr[ui], tok_arr[ui]),
        "held_myth_unseen_books": ex.eval_set_temp_and_entropy_fast_fp32(
            model, myth_seqs, list(range(len(myth_seqs))), pad_id, dev, batch_size=batch_size
        ),
    }
    if extra_sets:
        for esn, (esq, egr) in extra_sets.items():
            by_set[esn] = ex.eval_set_temp_and_entropy_fast_fp32(model, esq, egr, pad_id, dev, batch_size=batch_size)
    return {"by_set": by_set}


def contrast_list_minus_base(runs_5, base_ev, set_names):
    """10k item-level paired bootstrap for 5-seed control mean minus deterministic base."""
    out = {}
    for sn in set_names:
        toks = base_ev["by_set"][sn]["item_tok"]
        a_raws = [r["by_set"][sn]["item_raw_sum"] for r in runs_5]
        a_cv2s = [r["by_set"][sn]["item_cv2_sum"] for r in runs_5]
        b_raw = base_ev["by_set"][sn]["item_raw_sum"]
        b_cv2 = base_ev["by_set"][sn]["item_cv2_sum"]
        out[sn] = {
            "raw_T1": ex.diag257.item_bootstrap_nll(a_raws, [b_raw], toks),
            "temp_scaled_cv2": ex.diag257.item_bootstrap_nll(a_cv2s, [b_cv2], toks),
        }
    return out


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

    model_base = AutoModelForCausalLM.from_pretrained(ev.MODEL_ID, dtype=torch.float32, attn_implementation="sdpa").to(dev)
    model_base.eval()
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
    vbar_set_seqs = {
        "held_gut_enlarged": enl_seqs,
        "held_gut_seen_books": [enl_seqs[i] for i in seen_idx],
        "held_gut_unseen_books": [enl_seqs[i] for i in unseen_idx],
        "held_myth_unseen_books": myth_seqs,
        "wikitext2": sets["wikitext2"][0],
        "dev_code": sets["dev_code"][0],
    }

    off_extra_sets = {"wikitext2": sets["wikitext2"], "dev_code": sets["dev_code"]}
    all_leg_sets = ["held_gut_enlarged", "held_gut_100", "held_gut_seen_books", "held_gut_unseen_books", "held_myth_unseen_books", "wikitext2", "dev_code"]
    base_ev = eval_book_splits_fp32(model, enl_seqs, seen_idx, unseen_idx, myth_seqs, pad_id, dev, extra_sets=off_extra_sets)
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

    def run_dw(dw_dict, tag, include_off=False):
        saved = {}
        with torch.no_grad():
            for li, dw_np in dw_dict.items():
                mod = model.model.layers[li].mlp.down_proj
                saved[li] = mod.weight.data.clone()
                mod.weight.data.add_(torch.from_numpy(dw_np).to(dev, dtype=mod.weight.dtype))
        try:
            r = eval_book_splits_fp32(
                model, enl_seqs, seen_idx, unseen_idx, myth_seqs, pad_id, dev,
                extra_sets=off_extra_sets if include_off else None,
            )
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
                nm_list.append(run_dw(sh_nm, f"{cfg_name}:{variant}_shufNM_s{sd}", include_off=True))
                rng_r = np.random.default_rng(sd + (77777 if is_con else 55555) + (100 if cfg_name == "both_8_14" else target_layers[0]))
                rd_dws = {li: make_norm_matched_random_dw(ref_dws[li], rng_r, k_cons_map[li] if is_con else None) for li in target_layers}
                rnd_list.append(run_dw(rd_dws, f"{cfg_name}:{variant}_rand_s{sd}", include_off=False))

        u_con = {
            "true_minus_base": ex.contrast_eval_pair(unc_t, base_ev, split_names),
            "shuf_norm_matched_minus_base": contrast_list_minus_base(unc_snm, base_ev, all_leg_sets),
            "true_minus_shuf_norm_matched": ex.contrast_eval_pair(unc_t, unc_snm, split_names),
            "true_minus_rand_norm_matched": ex.contrast_eval_pair(unc_t, unc_rnd, split_names),
        }
        c_con = {
            "true_minus_base": ex.contrast_eval_pair(con_t, base_ev, split_names),
            "shuf_norm_matched_minus_base": contrast_list_minus_base(con_snm, base_ev, all_leg_sets),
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
        # Item 2 manipulation check: ||v_bar||_2^2 + mean_vocab_only delta cv2 for unc_true vs con_true
        # Reporting threshold (NOT part of the frozen 086dc91 Prediction A/B rule; set after the block_8
        # one-seed preview and before any add-on execution): offset treated as removed only when BOTH
        # con/unc ratios (v_bar_sq_norm and |mean_vocab_only delta cv2|) are <= 0.5 on held_gut_enlarged
        # and on wikitext2.
        vb_unc = compute_vbar_sq_norms_for_dw(model_base, model, unc_dws, vbar_set_seqs, pad_id, dev)
        vb_con = compute_vbar_sq_norms_for_dw(model_base, model, con_dws, vbar_set_seqs, pad_id, dev)
        u_l3w = cfg_main["unconstrained"]["true_circuit_and_logit_diag"]["logit_path_3way"]
        c_l3w = cfg_main["constrained_no_mean_no_radial"]["true_circuit_and_logit_diag"]["logit_path_3way"]
        manip_by_set = {}
        for sk_m in ("held_gut_enlarged", "wikitext2", "dev_code", "held_gut_seen_books", "held_gut_unseen_books", "held_myth_unseen_books"):
            u_sq = float(vb_unc[sk_m]["v_bar_sq_norm"])
            c_sq = float(vb_con[sk_m]["v_bar_sq_norm"])
            sq_ratio = (c_sq / u_sq) if u_sq > 1e-12 else None
            row_m = {
                "unc_v_bar_sq_norm": u_sq,
                "con_v_bar_sq_norm": c_sq,
                "v_bar_sq_norm_ratio_con_over_unc": round(sq_ratio, 4) if sq_ratio is not None else None,
                "v_bar_sq_norm_le_0p5": bool(sq_ratio is not None and sq_ratio <= 0.5),
            }
            if sk_m in u_l3w and sk_m in c_l3w:
                um = float(u_l3w[sk_m]["counterfactuals_oof"]["mean_vocab_only"]["delta_vs_base_cv2"]["obs_diff"])
                cm = float(c_l3w[sk_m]["counterfactuals_oof"]["mean_vocab_only"]["delta_vs_base_cv2"]["obs_diff"])
                mv_ratio = (abs(cm) / abs(um)) if abs(um) > 1e-12 else None
                row_m["unc_mean_vocab_only_delta_cv2"] = round(um, 6)
                row_m["con_mean_vocab_only_delta_cv2"] = round(cm, 6)
                row_m["abs_mean_vocab_delta_ratio_con_over_unc"] = round(mv_ratio, 4) if mv_ratio is not None else None
                row_m["abs_mean_vocab_delta_le_0p5"] = bool(mv_ratio is not None and mv_ratio <= 0.5)
            manip_by_set[sk_m] = row_m
        # Offset treated as removed ONLY when BOTH con/unc ratios are <= 0.5 on held_gut_enlarged AND wikitext2
        manip_ok = bool(
            manip_by_set["held_gut_enlarged"]["v_bar_sq_norm_le_0p5"]
            and manip_by_set["held_gut_enlarged"].get("abs_mean_vocab_delta_le_0p5", False)
            and manip_by_set["wikitext2"]["v_bar_sq_norm_le_0p5"]
            and manip_by_set["wikitext2"].get("abs_mean_vocab_delta_le_0p5", False)
        )
        manip_note = None if manip_ok else "source projection did not remove the output-level offset"
        print(
            f"[ADDON:MANIP {cfg_name:9s}] ok={manip_ok} note={manip_note} | "
            f"gut ||v||^2_ratio={manip_by_set['held_gut_enlarged']['v_bar_sq_norm_ratio_con_over_unc']} "
            f"mv_ratio={manip_by_set['held_gut_enlarged'].get('abs_mean_vocab_delta_ratio_con_over_unc')} | "
            f"wt2 ||v||^2_ratio={manip_by_set['wikitext2']['v_bar_sq_norm_ratio_con_over_unc']} "
            f"mv_ratio={manip_by_set['wikitext2'].get('abs_mean_vocab_delta_ratio_con_over_unc')}",
            flush=True,
        )

        # Item 3: 2x2 table for unc_true (held_gut_100 vs held_gut_enlarged x raw T1 vs cv2)
        u_tb_main = cfg_main["unconstrained"]["item_bootstrap_contrasts"]["true_minus_base"]
        unc_2x2 = {
            "held_gut_100_raw_T1": u_tb_main["held_gut_100"]["raw_T1"],
            "held_gut_100_cv2": u_tb_main["held_gut_100"]["temp_scaled_cv2"],
            "held_gut_enlarged_raw_T1": u_tb_main["held_gut_enlarged"]["raw_T1"],
            "held_gut_enlarged_cv2": u_tb_main["held_gut_enlarged"]["temp_scaled_cv2"],
        }

        # Item 4: Side-by-side nats + % of each set's base loss across in-domain & off-domain sets
        base_main = main_rep["base"]["by_set"]
        base_all_cv2 = {
            "held_gut_enlarged": base_main["held_gut_enlarged"]["cv2_nll"],
            "held_gut_100": base_main["held_gut_100"]["cv2_nll"],
            "held_gut_seen_books": base_ev["by_set"]["held_gut_seen_books"]["cv2_nll"],
            "held_gut_unseen_books": base_ev["by_set"]["held_gut_unseen_books"]["cv2_nll"],
            "held_myth_unseen_books": base_ev["by_set"]["held_myth_unseen_books"]["cv2_nll"],
            "wikitext2": base_main["wikitext2"]["cv2_nll"],
            "dev_code": base_main["dev_code"]["cv2_nll"],
        }
        def _pct_row(main_c, addon_c):
            row = {}
            for sk_p, bval in base_all_cv2.items():
                src = main_c[sk_p]["temp_scaled_cv2"] if sk_p in main_c else addon_c[sk_p]["temp_scaled_cv2"]
                dv = float(src["obs_diff"])
                lo = float(src["boot_ci95_lo"])
                hi = float(src["boot_ci95_hi"])
                denom = max(1e-12, float(bval))
                row[sk_p] = {
                    "delta_cv2_nats": round(dv, 6),
                    "delta_cv2_pct_of_base": round(100.0 * dv / denom, 4),
                    "ci95_nats": [round(lo, 6), round(hi, 6)],
                    "ci95_pct_of_base": [round(100.0 * lo / denom, 4), round(100.0 * hi / denom, 4)],
                    "excludes_zero": bool(src["excludes_zero"]),
                }
            return row

        u_c_main = cfg_main["unconstrained"]["item_bootstrap_contrasts"]
        c_c_main = cfg_main["constrained_no_mean_no_radial"]["item_bootstrap_contrasts"]
        nats_and_pct = {
            "base_cv2": base_all_cv2,
            "unc_true_minus_base": _pct_row(u_c_main["true_minus_base"], u_con["true_minus_base"]),
            "unc_shuf_norm_matched_minus_base": _pct_row({}, u_con["shuf_norm_matched_minus_base"]),
            "unc_true_minus_shuf_norm_matched": _pct_row(u_c_main["true_minus_shuf_norm_matched"], u_con["true_minus_shuf_norm_matched"]),
            "con_true_minus_base": _pct_row(c_c_main["true_minus_base"], c_con["true_minus_base"]),
            "con_shuf_norm_matched_minus_base": _pct_row({}, c_con["shuf_norm_matched_minus_base"]),
            "con_true_minus_shuf_norm_matched": _pct_row(c_c_main["true_minus_shuf_norm_matched"], c_con["true_minus_shuf_norm_matched"]),
        }
        for tag_s in ("unc_true_minus_shuf_norm_matched", "con_true_minus_shuf_norm_matched"):
            r_s = nats_and_pct[tag_s]
            print(
                f"[ADDON:SPEC {cfg_name:9s} {tag_s:32s}] "
                f"gut_enl={r_s['held_gut_enlarged']['delta_cv2_nats']:+.5f} ({r_s['held_gut_enlarged']['delta_cv2_pct_of_base']:+.3f}%) "
                f"unseen={r_s['held_gut_unseen_books']['delta_cv2_nats']:+.5f} "
                f"myth={r_s['held_myth_unseen_books']['delta_cv2_nats']:+.5f} | "
                f"wt2={r_s['wikitext2']['delta_cv2_nats']:+.5f} ({r_s['wikitext2']['delta_cv2_pct_of_base']:+.3f}%) "
                f"code={r_s['dev_code']['delta_cv2_nats']:+.5f} ({r_s['dev_code']['delta_cv2_pct_of_base']:+.3f}%)",
                flush=True,
            )

        for sk_c, row_c in unified_calls.items():
            row_c["manipulation_check_passed"] = manip_ok
            row_c["manipulation_check_note"] = manip_note
            print(
                f"[ADDON:CALL {cfg_name:9s} {sk_c:22s}] unc={row_c['unconstrained_vs_base_cv2']:+.5f} "
                f"{row_c['unconstrained_vs_base_cv2_ci95']} | con={row_c['constrained_vs_base_cv2']:+.5f} "
                f"{row_c['constrained_vs_base_cv2_ci95']} | ret={row_c['retention']} c_sig={row_c['c_sig']} "
                f"c_ctrls={row_c['c_ctrls']} off_zero={row_c['off_zero']} | call={row_c['call']} flag={row_c['flag']} manip_ok={manip_ok}",
                flush=True,
            )
        addon_by_cfg[cfg_name] = {
            "unconstrained": {"true": ex.strip_eval_heavy(unc_t), "item_bootstrap_contrasts": u_con},
            "constrained_no_mean_no_radial": {"true": ex.strip_eval_heavy(con_t), "item_bootstrap_contrasts": c_con},
            "manipulation_check_output_offset": {
                "passed": manip_ok,
                "note": manip_note,
                "reporting_threshold_note": (
                    "Reporting threshold (not part of the frozen 086dc91 Prediction A/B rule): "
                    "offset treated as removed only when con/unc <= 0.5 for BOTH v_bar_sq_norm and "
                    "|mean_vocab_only delta cv2| on held_gut_enlarged and on wikitext2; set after the "
                    "block_8 one-seed preview (held_gut mean_vocab_only -0.00181 -> -0.00159; "
                    "wikitext2 +0.00265 -> +0.00518) and before any add-on execution."
                ),
                "by_set": manip_by_set,
            },
            "unc_true_2x2_held_gut_100_vs_enlarged": unc_2x2,
            "nats_and_pct_of_base_cv2": nats_and_pct,
            "unified_set_prediction_calls": unified_calls,
        }

    # Referee Item 2: Exact first-order JVP mean-shift propagation for block_8 (con_true & unc_true)
    # on held_gut_enlarged and wikitext2 (tests E[J(x) dh(x)] != 0 vs higher-order curvature!)
    jvp_gut = ex.make_diag_subset(enl_seqs, max_passages=40, max_len=256)
    jvp_wt2 = ex.make_diag_subset(sets["wikitext2"][0], max_passages=32, max_len=256)
    jvp_block8 = {}
    for vtag, dw_d in (("block_8_con_true", {8: dW8_con}), ("block_8_unc_true", {8: dW8_unc})):
        jg = run_jvp_first_order_mean_prop(model_base, model, dw_d, jvp_gut, dev, source_layer=8)
        jw = run_jvp_first_order_mean_prop(model_base, model, dw_d, jvp_wt2, dev, source_layer=8)
        jvp_block8[vtag] = {"held_gut_enlarged": jg, "wikitext2": jw}
        for sname_j, jr in (("held_gut_enlarged", jg), ("wikitext2", jw)):
            lv = jr["logits_v_bar"]
            print(
                f"[ADDON:JVP {vtag:16s} {sname_j:17s}] R2_1st={lv['first_order_r2_of_meas_mean']:.4f} "
                f"cos={lv['first_order_cos_with_meas_mean']:.4f} | "
                f"proj_shares(1st={lv['first_order_proj_share_of_meas_mean']:.3f} "
                f"[in_dep={lv['input_dep_proj_share_of_meas_mean']:.3f}, src_mu={lv['source_mean_proj_share_of_meas_mean']:.3f}], "
                f"higher={lv['higher_order_proj_share_of_meas_mean']:.3f})",
                flush=True,
            )

    # Merge into main report cleanly
    main_rep["pre_part_b_commit_sha"] = PRE_PART_B_COMMIT
    main_rep["book_level_overlap_audit"] = book_meta
    main_rep["item5_book_split_and_unseen_myth_addon"] = {
        "base": ex.strip_eval_heavy(base_ev),
        "by_config": addon_by_cfg,
        "block8_jvp_first_order_mean_prop": jvp_block8,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    report_p.write_text(json.dumps(main_rep, indent=2), encoding="utf-8")
    print(f"[ADDON:DONE] Merged book-split & unseen-myth tables into {report_p} in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
