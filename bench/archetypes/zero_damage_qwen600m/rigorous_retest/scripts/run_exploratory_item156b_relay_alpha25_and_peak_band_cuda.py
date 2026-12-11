#!/usr/bin/env python3
"""
Exploratory Item 156b (Sections B.4 & E.1-E.3, 2026-12-01 06:35 PT) — Working-Out Live
Candidate-Token Relay Follow-Up Adding:
  - B.4: Whitened Procrustes at `alpha = 0.25` beside `alpha = 0.50` and `plain_rotation`
  - E.1: Full per-cell reporting of all 4 ARN partitions, total, P(A), answer-flip share vs
         self-relay, and paired item-bootstrap 95% CIs over BOTH controls (`diff_ref` and `shuffled`)
  - E.2: Explicit `fvn_beats_both_controls_cis_gt_0` check and plain `total_below_0p5` flag
  - E.3 (Referee's Addition): `gemma4_e4b_base` recipient band at its measured peak **`L14..L19`**
         beside its localized `5e` window **`L6..L11`**.

STATUS: EXPLORATORY_UNREGISTERED (ZERO TRAINING; pre-committed before running;
uses chunked eigh low-RAM whitened Procrustes from Item 156 `5248ec44...`; zero ARN text stored).
"""
import argparse
import gc
import hashlib
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
import torch

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import extract_partb_108_109_110_111_113b_cuda as PB
import run_exploratory_item150_anchor_swap_comparison_stage_cuda as I150
import run_exploratory_item156_working_out_relay_cuda as I156

PARTITIONS = I156.PARTITIONS


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _det_seed(tag: str) -> int:
    return int(hashlib.sha256(tag.encode()).hexdigest()[:8], 16) % (2**31 - 1)


def _decode_diffs(diffs_ab_ba: np.ndarray) -> dict:
    """From length 2N raw A-minus-B diffs [ab_0, ba_0, ab_1, ba_1, ...], compute
    order-avg margin, hits, per-order choice-A indicators, and per-order predicted answer indicators."""
    d_ab = diffs_ab_ba[0::2]
    d_ba = diffs_ab_ba[1::2]
    m_ord1 = d_ab
    m_ord2 = -d_ba
    margin = 0.5 * (m_ord1 + m_ord2)
    hit = (margin > 0.0).astype(np.float64)
    pA_ab = float((d_ab > 0.0).mean())
    pA_ba = float((d_ba > 0.0).mean())
    ans_ab = (d_ab > 0.0).astype(np.int8)
    ans_ba = (d_ba > 0.0).astype(np.int8)
    return {
        "hit": hit,
        "margin": margin,
        "ans_ab": ans_ab,
        "ans_ba": ans_ba,
        "pA_ord_ab": round(pA_ab, 5),
        "pA_ord_ba": round(pA_ba, 5),
        "pA_mean": round(0.5 * (pA_ab + pA_ba), 5),
    }


def _summarize_e1_e2(
    d_don: dict,
    d_dr: dict,
    d_sh: dict,
    d_sf: dict,
    base_hits: np.ndarray,
    donor_hits: np.ndarray,
    cats: np.ndarray,
    tag: str,
) -> dict:
    h_don, h_dr, h_sh, h_sf = d_don["hit"], d_dr["hit"], d_sh["hit"], d_sf["hit"]
    fvn_m = cats == "far_vs_near"
    fvf_m = cats == "far_vs_far"
    nvf_m = cats == "near_vs_far"
    nvn_m = cats == "near_vs_near"

    def _part_dict(h):
        return {p: round(float(h[cats == p].mean()), 5) for p in PARTITIONS}

    # Share of answers flipped against self-relay (per order & pooled across both orders, plus item-level hit flip)
    flip_ab = float((d_don["ans_ab"] != d_sf["ans_ab"]).mean())
    flip_ba = float((d_don["ans_ba"] != d_sf["ans_ba"]).mean())
    flip_item_hit = float((h_don != h_sf).mean())

    tot_vs_base = I156._paired_boot_diff_ci(h_don, base_hits, _det_seed(f"156b|{tag}|tot|base"))
    tot_vs_dr = I156._paired_boot_diff_ci(h_don, h_dr, _det_seed(f"156b|{tag}|tot|dr"))
    tot_vs_sh = I156._paired_boot_diff_ci(h_don, h_sh, _det_seed(f"156b|{tag}|tot|sh"))

    fvn_vs_base = I156._paired_boot_diff_ci(h_don[fvn_m], base_hits[fvn_m], _det_seed(f"156b|{tag}|fvn|base"))
    fvn_vs_dr = I156._paired_boot_diff_ci(h_don[fvn_m], h_dr[fvn_m], _det_seed(f"156b|{tag}|fvn|dr"))
    fvn_vs_sh = I156._paired_boot_diff_ci(h_don[fvn_m], h_sh[fvn_m], _det_seed(f"156b|{tag}|fvn|sh"))

    fvf_vs_base = I156._paired_boot_diff_ci(h_don[fvf_m], base_hits[fvf_m], _det_seed(f"156b|{tag}|fvf|base"))
    fvf_vs_dr = I156._paired_boot_diff_ci(h_don[fvf_m], h_dr[fvf_m], _det_seed(f"156b|{tag}|fvf|dr"))
    fvf_vs_sh = I156._paired_boot_diff_ci(h_don[fvf_m], h_sh[fvf_m], _det_seed(f"156b|{tag}|fvf|sh"))

    don_tot = float(h_don.mean())
    total_below_0p5 = bool(don_tot < 0.5)
    fvn_counts_e2 = bool(fvn_vs_base["sig_gt_0"] and fvn_vs_dr["sig_gt_0"] and fvn_vs_sh["sig_gt_0"])
    tot_counts_2e = bool(tot_vs_base["sig_gt_0"] and tot_vs_dr["sig_gt_0"] and tot_vs_sh["sig_gt_0"])

    return {
        "donor_by_partition": _part_dict(h_don),
        "donor_total": round(don_tot, 5),
        "donor_surface_slope": round(float(h_don[nvf_m].mean() - h_don[fvn_m].mean()), 5),
        "donor_pA_ord_ab": d_don["pA_ord_ab"],
        "donor_pA_ord_ba": d_don["pA_ord_ba"],
        "donor_pA_mean": d_don["pA_mean"],
        "flip_share_vs_self_relay": {
            "ord_ab": round(flip_ab, 5),
            "ord_ba": round(flip_ba, 5),
            "pooled_prompts": round(0.5 * (flip_ab + flip_ba), 5),
            "item_order_avg_hit_flip": round(flip_item_hit, 5),
        },
        "diff_ref_by_partition": _part_dict(h_dr),
        "diff_ref_total": round(float(h_dr.mean()), 5),
        "diff_ref_pA_mean": d_dr["pA_mean"],
        "shuffled_by_partition": _part_dict(h_sh),
        "shuffled_total": round(float(h_sh.mean()), 5),
        "shuffled_pA_mean": d_sh["pA_mean"],
        "self_relay_by_partition": _part_dict(h_sf),
        "self_relay_total": round(float(h_sf.mean()), 5),
        "self_relay_pA_mean": d_sf["pA_mean"],
        "total_vs_untouched_ci": tot_vs_base,
        "total_vs_diff_ref_ci": tot_vs_dr,
        "total_vs_shuffled_ci": tot_vs_sh,
        "fvn_vs_untouched_ci": fvn_vs_base,
        "fvn_vs_diff_ref_ci": fvn_vs_dr,
        "fvn_vs_shuffled_ci": fvn_vs_sh,
        "fvf_vs_untouched_ci": fvf_vs_base,
        "fvf_vs_diff_ref_ci": fvf_vs_dr,
        "fvf_vs_shuffled_ci": fvf_vs_sh,
        "total_below_0p5_flag": total_below_0p5,
        "fvn_rise_exceeds_both_controls_E2": fvn_counts_e2,
        "working_out_relay_total_gain_2e": tot_counts_2e,
        "reading_E2": (
            "TOTAL_ARN_BELOW_0.5"
            if total_below_0p5
            else ("working-out relay total gain" if tot_counts_2e else ("fvn gain exceeds both controls (total n.s.)" if fvn_counts_e2 else "no relay gain over both controls"))
        ),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--donor", type=str, default="gemma4_31b_base")
    ap.add_argument("--recipient", type=str, default="gemma4_e4b_base")
    ap.add_argument("--arn-csv", type=Path, required=True)
    ap.add_argument("--item150-report-json", type=Path, required=True)
    ap.add_argument("--out-json", type=Path, required=True)
    ap.add_argument("--newline-prefix-recipient", action="store_true")
    ap.add_argument("--include-e4b-peak-L14-L19", action="store_true", help="Referee E.3 Addition: test E4B measured peak L14..L19 beside L6..L11")
    ap.add_argument("--ks", type=str, default="1,4,0", help="0 means full band")
    args = ap.parse_args()

    t0 = time.time()
    hf_token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    if not hf_token and Path("/root/.cache/huggingface/token").exists():
        hf_token = Path("/root/.cache/huggingface/token").read_text(encoding="utf-8").strip()

    rows_raw = I150._load_arn_rows(args.arn_csv)
    fit_idx, test_idx, split_meta = I156.build_strict_3story_disjoint_arn_split(rows_raw)
    test_cats = np.array([rows_raw[int(i)]["category"] for i in test_idx])

    # Build deterministic different-reference map for test items (exact Item 156 logic)
    diff_ref_map = {}
    rng_dr = np.random.default_rng(_det_seed(f"156|diffref|{args.donor}|{args.recipient}"))
    by_prov_all = {}
    for i, r in enumerate(rows_raw):
        by_prov_all.setdefault(r["proverb"].strip().lower(), []).append(i)
    all_provs = sorted(by_prov_all.keys())
    for ti in test_idx.tolist():
        pv = rows_raw[ti]["proverb"].strip().lower()
        cand_provs = [p for p in all_provs if p != pv]
        chosen_p = cand_provs[int(rng_dr.integers(0, len(cand_provs)))]
        diff_ref_map[ti] = rows_raw[by_prov_all[chosen_p][0]]["query"]

    same_tok = (args.donor.startswith("gemma4_") and args.recipient.startswith("gemma4_") and not args.newline_prefix_recipient)

    def _build_prompts(tok, nl_pref: bool):
        fit_p, test_p, dr_p = [], [], []
        for idx_list, bucket, use_dr in ((fit_idx, fit_p, False), (test_idx, test_p, False), (test_idx, dr_p, True)):
            for i in idx_list:
                r = rows_raw[int(i)]
                anc = diff_ref_map[int(i)] if use_dr else r["query"]
                for ca, cb in ((r["analogy"], r["distractor"]), (r["distractor"], r["analogy"])):
                    ptxt, cs, ce = I156._make_prompt_with_spans(anc, ca, cb)
                    bucket.append(I156._prepare_prompt_and_option_positions(tok, ptxt, cs, ce, exact_all_opt_tokens=same_tok, nl_prefix=nl_pref))
        return fit_p, test_p, dr_p

    # ---- STAGE 1: DONOR ----
    d_repo = PB.MODEL_REGISTRY[args.donor]
    r_repo = PB.MODEL_REGISTRY[args.recipient]
    print(f"[ITEM156B] loading donor {args.donor} ({d_repo})...", flush=True)
    d_model, d_tok, d_rev = PB._load_model_bf16(d_repo, hf_token=hf_token)
    d_dev = next(d_model.parameters()).device
    d_layers, _ = PB._find_decoder_layers_and_embed(d_model)
    d_nl = len(d_layers)
    d_A = d_tok.encode("Answer: Option A", add_special_tokens=False)[-1]
    d_B = d_tok.encode("Answer: Option B", add_special_tokens=False)[-1]
    d_win_lo, d_win_hi, d_win_src = I156._load_window_from_item150(args.item150_report_json, args.donor, d_nl)
    d_late_lo = int(round(0.60 * (d_nl - 1)))
    d_late_hi = int(round(0.75 * (d_nl - 1)))
    d_needed = sorted(set(list(range(d_win_lo, d_win_hi + 1)) + list(range(d_late_lo, d_late_hi + 1))))

    d_fit_p, d_test_p, d_dr_p = _build_prompts(d_tok, nl_pref=False)
    d_fit_st, _ = I156._capture_candidate_states_and_score(d_model, d_layers, d_A, d_B, d_fit_p, d_needed, d_dev)
    d_test_st, d_test_diffs = I156._capture_candidate_states_and_score(d_model, d_layers, d_A, d_B, d_test_p, d_needed, d_dev)
    d_dr_st, _ = I156._capture_candidate_states_and_score(d_model, d_layers, d_A, d_B, d_dr_p, d_needed, d_dev)
    donor_dec = _decode_diffs(d_test_diffs)
    print(f"[ITEM156B] donor {args.donor} (bf16) test_tot={donor_dec['hit'].mean():.4f} P(A)={donor_dec['pA_mean']:.3f} window=[L{d_win_lo}..L{d_win_hi}] ({d_win_src})", flush=True)
    del d_model, d_layers, d_tok
    gc.collect()
    torch.cuda.empty_cache()

    # ---- STAGE 2: RECIPIENT ----
    print(f"[ITEM156B] loading recipient {args.recipient} ({r_repo})...", flush=True)
    r_model, r_tok, r_rev = PB._load_model_bf16(r_repo, hf_token=hf_token)
    r_dev = next(r_model.parameters()).device
    r_layers, _ = PB._find_decoder_layers_and_embed(r_model)
    r_nl = len(r_layers)
    r_A = r_tok.encode("Answer: Option A", add_special_tokens=False)[-1]
    r_B = r_tok.encode("Answer: Option B", add_special_tokens=False)[-1]
    r_win_lo, r_win_hi, r_win_src = I156._load_window_from_item150(args.item150_report_json, args.recipient, r_nl)

    rec_band_specs = [("win_150", r_win_lo, r_win_hi, r_win_src)]
    if args.include_e4b_peak_L14_L19 and args.recipient == "gemma4_e4b_base":
        rec_band_specs.append(("peak_E3_L14_L19", 14, 19, "referee_E3_measured_peak_L14_L19"))
    r_needed = sorted(set(li for _, lo, hi, _ in rec_band_specs for li in range(lo, hi + 1)))

    r_fit_p, r_test_p, _ = _build_prompts(r_tok, nl_pref=args.newline_prefix_recipient)
    r_fit_st, _ = I156._capture_candidate_states_and_score(r_model, r_layers, r_A, r_B, r_fit_p, r_needed, r_dev)
    r_test_st, r_test_diffs = I156._capture_candidate_states_and_score(r_model, r_layers, r_A, r_B, r_test_p, r_needed, r_dev)
    base_dec = _decode_diffs(r_test_diffs)
    print(
        f"[ITEM156B] recipient {args.recipient} (bf16) untouched test_tot={base_dec['hit'].mean():.4f} "
        f"fvn={base_dec['hit'][test_cats=='far_vs_near'].mean():.4f} fvf={base_dec['hit'][test_cats=='far_vs_far'].mean():.4f} "
        f"P(A)={base_dec['pA_mean']:.3f} bands={[(b[0], b[1], b[2]) for b in rec_band_specs]}",
        flush=True,
    )

    def _align_arrs(d_arrs, r_prompts):
        if same_tok:
            return d_arrs
        out = []
        for da, (_, rpos) in zip(d_arrs, r_prompts):
            nr, nd = len(rpos), len(da)
            if nr == nd:
                out.append(da)
            else:
                idx = np.clip(np.round(np.linspace(0, nd - 1, nr)).astype(int), 0, nd - 1)
                out.append(da[idx])
        return out

    shuf_rng = np.random.default_rng(_det_seed(f"156|shuf|{args.donor}|{args.recipient}"))
    shuf_item_perm = shuf_rng.permutation(len(test_idx))
    for ii in range(len(shuf_item_perm)):
        if shuf_item_perm[ii] == ii:
            nxt = (ii + 1) % len(shuf_item_perm)
            shuf_item_perm[ii], shuf_item_perm[nxt] = shuf_item_perm[nxt], shuf_item_perm[ii]

    ks = [int(x.strip()) for x in args.ks.split(",") if x.strip()]
    map_specs = (
        ("plain_rotation", None),
        ("whitened_a025", 0.25),
        ("whitened_a050", 0.50),
    )

    map_cache = {}
    results = {}
    for btag, b_lo, b_hi, b_src in rec_band_specs:
        for source_mode in ("depth_matched", "late_to_band"):
            src_lo, src_hi = (d_win_lo, d_win_hi) if source_mode == "depth_matched" else (d_late_lo, d_late_hi)
            for K in ks:
                k_tag = "full_band" if K <= 0 else f"K{K}"
                r_band = I156._select_band_layers(b_lo, b_hi, K, r_nl)
                if len(r_band) == 1:
                    d_band = [int(round(0.5 * (src_lo + src_hi)))]
                else:
                    d_band = [int(round(src_lo + (src_hi - src_lo) * (j / float(len(r_band) - 1)))) for j in range(len(r_band))]

                for mname, alpha_val in map_specs:
                    ckey = f"{btag}__{source_mode}__{k_tag}__{mname}"
                    repl_don, repl_dr, repl_sh, repl_sf = {}, {}, {}, {}
                    for rl, dl in zip(r_band, d_band):
                        mk = (rl, dl, mname)
                        ms = ("self", rl, mname)
                        if mk not in map_cache or ms not in map_cache:
                            X_fit = np.concatenate(_align_arrs(d_fit_st[dl], r_fit_p), axis=0)
                            Y_fit = np.concatenate(r_fit_st[rl], axis=0)
                            if mk not in map_cache:
                                map_cache[mk] = (
                                    I156._fit_plain_rotation(X_fit, Y_fit)
                                    if alpha_val is None
                                    else I156._fit_whitened_procrustes(X_fit, Y_fit, alpha=float(alpha_val), gamma=0.02)
                                )
                            if ms not in map_cache:
                                map_cache[ms] = (
                                    I156._fit_plain_rotation(Y_fit, Y_fit)
                                    if alpha_val is None
                                    else I156._fit_whitened_procrustes(Y_fit, Y_fit, alpha=float(alpha_val), gamma=0.02)
                                )
                            del X_fit, Y_fit
                            gc.collect()
                        mp, mp_sf = map_cache[mk], map_cache[ms]
                        d_te_al = _align_arrs(d_test_st[dl], r_test_p)
                        d_dr_al = _align_arrs(d_dr_st[dl], r_test_p)
                        repl_don[rl] = [I156._apply_map(a, mp).astype(np.float16) for a in d_te_al]
                        repl_dr[rl] = [I156._apply_map(a, mp).astype(np.float16) for a in d_dr_al]
                        sh_list = []
                        for pi in range(len(r_test_p)):
                            spi = int(shuf_item_perm[pi // 2]) * 2 + (pi % 2)
                            da = d_test_st[dl][spi]
                            nr = len(r_test_p[pi][1])
                            idx = np.clip(np.round(np.linspace(0, len(da) - 1, nr)).astype(int), 0, len(da) - 1)
                            sh_list.append(I156._apply_map(da[idx], mp).astype(np.float16))
                        repl_sh[rl] = sh_list
                        repl_sf[rl] = [I156._apply_map(a, mp_sf).astype(np.float16) for a in r_test_st[rl]]

                    d_don = _decode_diffs(I156._run_relayed_eval(r_model, r_layers, r_A, r_B, r_test_p, r_band, repl_don, r_dev))
                    d_dr = _decode_diffs(I156._run_relayed_eval(r_model, r_layers, r_A, r_B, r_test_p, r_band, repl_dr, r_dev))
                    d_sh = _decode_diffs(I156._run_relayed_eval(r_model, r_layers, r_A, r_B, r_test_p, r_band, repl_sh, r_dev))
                    d_sf = _decode_diffs(I156._run_relayed_eval(r_model, r_layers, r_A, r_B, r_test_p, r_band, repl_sf, r_dev))
                    del repl_don, repl_dr, repl_sh, repl_sf
                    gc.collect()

                    rec = _summarize_e1_e2(d_don, d_dr, d_sh, d_sf, base_dec["hit"], donor_dec["hit"], test_cats, ckey)
                    rec["recipient_band_tag"] = btag
                    rec["recipient_band_source"] = b_src
                    rec["recipient_band_layers"] = r_band
                    rec["donor_band_layers"] = d_band
                    rec["map_kind"] = mname
                    rec["alpha"] = alpha_val
                    results[ckey] = rec
                    bp = rec["donor_by_partition"]
                    print(
                        f"[ITEM156B] {ckey:48s} | tot={rec['donor_total']:.4f} (fvn={bp['far_vs_near']:.4f} nvf={bp['near_vs_far']:.4f} fvf={bp['far_vs_far']:.4f} nvn={bp['near_vs_near']:.4f}) "
                        f"P(A)={rec['donor_pA_mean']:.3f} flip={rec['flip_share_vs_self_relay']['pooled_prompts']:.3f} | "
                        f"dr={rec['diff_ref_total']:.4f} sh={rec['shuffled_total']:.4f} self={rec['self_relay_total']:.4f} | "
                        f"fvn_E2={rec['fvn_rise_exceeds_both_controls_E2']} {rec['reading_E2']}",
                        flush=True,
                    )

    rep = {
        "status": "COMPLETE",
        "exploratory_only": True,
        "item": f"Item 156b (Sections B.4 & E.1-E.3) — Working-Out Relay alpha=0.25 vs 0.50 & Peak Band ({args.donor} -> {args.recipient})",
        "precision": "bfloat16",
        "zero_arn_text_stored": True,
        "script_sha256": _sha256_file(Path(__file__)),
        "donor": args.donor,
        "donor_hf_revision_sha": d_rev,
        "donor_window": {"layer_start": d_win_lo, "layer_end": d_win_hi, "source": d_win_src},
        "donor_untouched_test": {
            "by_partition": {p: round(float(donor_dec["hit"][test_cats == p].mean()), 5) for p in PARTITIONS},
            "total": round(float(donor_dec["hit"].mean()), 5),
            "pA_mean": donor_dec["pA_mean"],
        },
        "recipient": args.recipient,
        "recipient_hf_revision_sha": r_rev,
        "recipient_bands_tested": [{"tag": b[0], "layer_start": b[1], "layer_end": b[2], "source": b[3]} for b in rec_band_specs],
        "newline_prefix_recipient": bool(args.newline_prefix_recipient),
        "recipient_untouched_test": {
            "by_partition": {p: round(float(base_dec["hit"][test_cats == p].mean()), 5) for p in PARTITIONS},
            "total": round(float(base_dec["hit"].mean()), 5),
            "pA_mean": base_dec["pA_mean"],
        },
        "strict_3story_split": split_meta,
        "conditions": results,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
    print(f"[ITEM156B] ALL_DONE saved -> {args.out_json.name} elapsed_s={rep['elapsed_sec']}", flush=True)


if __name__ == "__main__":
    main()
