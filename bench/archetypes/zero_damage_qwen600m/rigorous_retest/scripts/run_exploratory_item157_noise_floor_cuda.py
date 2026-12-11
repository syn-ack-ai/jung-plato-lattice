#!/usr/bin/env python3
"""
Exploratory Item 157 Noise Floor Check (Referee Note 2026-12-01 16:15 PT Point 1):
  Measures the run-to-run CUDA bf16 noise floor of `Item 157 part 3b` (`01e04cfa`) on `shuffled_donor s101`
  by training `shuffled_donor s101` under `01e04cfa` (`I157._train_3b_one_seed` verbatim) a SECOND time into a
  separate file (`item157_3b_gemma4_e4b_base_shuffled_donor_s101_01e04cfa_run2.pt`), and comparing:
    - `old_vs_new` (`50cecb64` saved adapter vs `01e04cfa` run 1 saved adapter)
    - `new_vs_new` (`01e04cfa` run 1 saved adapter vs `01e04cfa` run 2 freshly trained adapter)
    - `old_vs_new2` (`50cecb64` saved adapter vs `01e04cfa` run 2, descriptive cross-check)

  Reports for every pair:
    - Exact `PARITY_RESULT` line (`same_order_avg_hit`, `same_actual_answers_both_orders`, `fro`, `kl_on`, `max_w_diff`)
    - Per-prompt agreement over all `1,192` test prompts (`2 * 596`)
    - Median absolute difference in per-prompt logit margin over all `1,192` test prompts

  Locked Reading (fixed BEFORE running, 2026-12-01 16:15 PT Point 1):
    - "within run-to-run variation" if `old_vs_new` agreement on BOTH parity measures (`same_order_avg_hit_share`
      AND `same_actual_answers_both_orders_share`) is no lower than `new_vs_new - 0.03` (also reporting
      `per_prompt_agreement` margin beside it);
    - "the script change altered results" otherwise.

STATUS: EXPLORATORY_UNREGISTERED (Referee Note 2026-12-01 16:15 PT; base models only; zero ARN text stored;
ZERO script changes to Items 162b or 162d).
"""
import argparse
import csv
import gc
import hashlib
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
import torch
from transformers import AutoTokenizer

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import extract_partb_108_109_110_111_113b_cuda as PB
import run_exploratory_item142_stageBC_cuda as SBC
import run_exploratory_item150_anchor_swap_comparison_stage_cuda as I150
import run_exploratory_item156_working_out_relay_cuda as I156
import run_exploratory_item157_make_it_stick_cuda as I157
import run_exploratory_item157_parity_check_cuda as I157P

DONOR_BAND = I157P.DONOR_BAND
RECIP_BAND = I157P.RECIP_BAND
SHA_OLD_50CECB64 = I157P.SHA_OLD_50CECB64
SHA_NEW_01E04CFA = I157P.SHA_NEW_01E04CFA


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _max_lora_weight_diff(st_a: dict, st_b: dict) -> float:
    mx = 0.0
    for tag in st_a:
        for k in ("lora_A", "lora_B"):
            d = float((st_a[tag][k].float() - st_b[tag][k].float()).abs().max().item())
            if d > mx:
                mx = d
    return mx


def compute_pair_comparison(
    ord_a: dict,
    dg_a: dict,
    ord_b: dict,
    dg_b: dict,
    max_w_diff: float | None = None,
    label_a: str = "a",
    label_b: str = "b",
) -> dict:
    base_m = I157P.compute_parity_metrics(ord_a, dg_a, ord_b, dg_b, max_w_diff=max_w_diff)
    ab_a = np.asarray(ord_a["diff_ab"], dtype=np.float64)
    ba_a = np.asarray(ord_a["diff_ba"], dtype=np.float64)
    ab_b = np.asarray(ord_b["diff_ab"], dtype=np.float64)
    ba_b = np.asarray(ord_b["diff_ba"], dtype=np.float64)
    all_a = np.concatenate([ab_a, ba_a], axis=0)
    all_b = np.concatenate([ab_b, ba_b], axis=0)
    n_p = len(all_a)
    assert n_p == 2 * len(ab_a)
    same_pp = ((all_a > 0.0) == (all_b > 0.0))
    abs_diff = np.abs(all_a - all_b)

    return {
        "pair": f"{label_a}_vs_{label_b}",
        "n_test_items": base_m["n_test_items"],
        "n_test_prompts": int(n_p),
        "same_order_avg_hit_count": base_m["same_order_avg_hit_count"],
        "same_order_avg_hit_share": base_m["same_order_avg_hit_share"],
        "same_actual_answers_both_orders_count": base_m["same_actual_answers_both_orders_count"],
        "same_actual_answers_both_orders_share": base_m["same_actual_answers_both_orders_share"],
        "per_prompt_agreement_count": f"{int(same_pp.sum())}/{n_p}",
        "per_prompt_agreement_share": round(float(same_pp.mean()), 5),
        "median_abs_diff_per_prompt_logit_margin": round(float(np.median(abs_diff)), 6),
        "mean_abs_diff_per_prompt_logit_margin": round(float(np.mean(abs_diff)), 6),
        "max_abs_diff_per_prompt_logit_margin": round(float(np.max(abs_diff)), 6),
        "max_abs_lora_weight_diff": base_m["max_abs_lora_weight_diff"],
        "lora_norm_fro": {
            label_a: round(float(dg_a["fro"]), 5),
            label_b: round(float(dg_b["fro"]), 5),
            "diff": round(float(dg_b["fro"] - dg_a["fro"]), 5),
        },
        "kl_on": {
            label_a: round(float(dg_a["kl_on"]), 6),
            label_b: round(float(dg_b["kl_on"]), 6),
            "diff": round(float(dg_b["kl_on"] - dg_a["kl_on"]), 6),
        },
        "parity_gate_0p95_passed": base_m["parity_gate_passed"],
    }


def classify_noise_floor_reading(old_vs_new: dict, new_vs_new: dict, tol: float = 0.03) -> dict:
    """Locked Reading (2026-12-01 16:15 PT Point 1):
      'within run-to-run variation' iff old-vs-new agreement on both measures
      (same_order_avg_hit_share and same_actual_answers_both_orders_share) is no lower than
      new-vs-new minus 0.03; otherwise 'the script change altered results'."""
    hit_gap = float(old_vs_new["same_order_avg_hit_share"] - new_vs_new["same_order_avg_hit_share"])
    both_gap = float(old_vs_new["same_actual_answers_both_orders_share"] - new_vs_new["same_actual_answers_both_orders_share"])
    pp_gap = float(old_vs_new["per_prompt_agreement_share"] - new_vs_new["per_prompt_agreement_share"])
    hit_ok = bool(old_vs_new["same_order_avg_hit_share"] >= (new_vs_new["same_order_avg_hit_share"] - tol - 1e-12))
    both_ok = bool(old_vs_new["same_actual_answers_both_orders_share"] >= (new_vs_new["same_actual_answers_both_orders_share"] - tol - 1e-12))
    pp_ok = bool(old_vs_new["per_prompt_agreement_share"] >= (new_vs_new["per_prompt_agreement_share"] - tol - 1e-12))
    within = bool(hit_ok and both_ok)
    return {
        "locked_reading": "within run-to-run variation" if within else "the script change altered results",
        "tolerance": tol,
        "hit_share_old_minus_newnew": round(hit_gap, 5),
        "hit_share_within_tol": hit_ok,
        "both_orders_share_old_minus_newnew": round(both_gap, 5),
        "both_orders_share_within_tol": both_ok,
        "per_prompt_share_old_minus_newnew": round(pp_gap, 5),
        "per_prompt_share_within_tol": pp_ok,
        "reference_floor_for_162b_162d": {
            "order_avg_hit_floor": new_vs_new["same_order_avg_hit_share"],
            "order_avg_hit_floor_minus_0p03": round(float(new_vs_new["same_order_avg_hit_share"] - tol), 5),
            "both_orders_floor": new_vs_new["same_actual_answers_both_orders_share"],
            "both_orders_floor_minus_0p03": round(float(new_vs_new["same_actual_answers_both_orders_share"] - tol), 5),
            "per_prompt_floor": new_vs_new["per_prompt_agreement_share"],
            "per_prompt_floor_minus_0p03": round(float(new_vs_new["per_prompt_agreement_share"] - tol), 5),
        },
    }


def _self_test_cpu() -> None:
    rng = np.random.default_rng(1615)
    ab0 = rng.normal(0.0, 1.0, size=596)
    ba0 = rng.normal(0.0, 1.0, size=596)
    ab1 = ab0 + rng.normal(0.0, 0.08, size=596)
    ba1 = ba0 + rng.normal(0.0, 0.08, size=596)
    ab2 = ab0 + rng.normal(0.0, 0.08, size=596)
    ba2 = ba0 + rng.normal(0.0, 0.08, size=596)
    mk = lambda a, b: {"diff_ab": a, "diff_ba": b, "hits": ((0.5 * (a - b)) > 0.0).astype(np.float64)}
    dg = {"fro": 0.80, "kl_on": 0.0020}
    ovn = compute_pair_comparison(mk(ab0, ba0), dg, mk(ab1, ba1), dg, 0.01, "old", "new1")
    nvn = compute_pair_comparison(mk(ab1, ba1), dg, mk(ab2, ba2), dg, 0.01, "new1", "new2")
    assert ovn["n_test_prompts"] == 1192 and nvn["n_test_prompts"] == 1192
    r_ok = classify_noise_floor_reading(ovn, nvn)
    assert r_ok["locked_reading"] == "within run-to-run variation"
    bad_ovn = compute_pair_comparison(mk(-ab0, -ba0), dg, mk(ab1, ba1), dg, 0.5, "old", "new1")
    r_bad = classify_noise_floor_reading(bad_ovn, nvn)
    assert r_bad["locked_reading"] == "the script change altered results"
    print("ITEM157_NOISE_FLOOR_CPU_SELF_TEST_OK")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--arn-csv", type=Path, default=None)
    ap.add_argument("--bg-segs-json", type=Path, default=None)
    ap.add_argument("--eval-donors-npz", type=Path, default=None)
    ap.add_argument("--item157-dir", type=Path, default=None)
    ap.add_argument("--out-json", type=Path, default=None)
    args = ap.parse_args()

    if args.self_test:
        _self_test_cpu()
        return

    t0 = time.time()
    i157_sha = _sha256_file(SCRIPT_DIR / "run_exploratory_item157_make_it_stick_cuda.py")
    assert i157_sha == SHA_NEW_01E04CFA, f"Expected I157 SHA {SHA_NEW_01E04CFA}, got {i157_sha}"
    old_path = args.item157_dir / "item157_3b_gemma4_e4b_base_shuffled_donor_s101.pt"
    run1_path = args.item157_dir / "item157_3b_gemma4_e4b_base_shuffled_donor_s101_01e04cfa_parity.pt"
    run2_path = args.item157_dir / "item157_3b_gemma4_e4b_base_shuffled_donor_s101_01e04cfa_run2.pt"
    assert old_path.exists(), f"Missing 50cecb64 adapter: {old_path}"
    assert run1_path.exists(), f"Missing 01e04cfa run1 adapter: {run1_path}"

    hf_token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    if not hf_token and Path("/root/.cache/huggingface/token").exists():
        hf_token = Path("/root/.cache/huggingface/token").read_text(encoding="utf-8").strip()

    rows_raw = []
    with args.arn_csv.open("r", encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            cat = I150.CAT_MAP[(r["analogy_level"].strip().lower(), r["distractor_similarity"].strip().lower())]
            c1, c2 = r["first_choice"].strip(), r["second_choice"].strip()
            a_txt, d_txt = (c1, c2) if int(r["correct_answer"]) == 1 else (c2, c1)
            rows_raw.append({"proverb": r["proverb"].strip(), "category": cat, "query": r["query_narrative"].strip(), "analogy": a_txt, "distractor": d_txt})
    assert len(rows_raw) == 1095
    fit_idx, test_idx, _ = I156.build_strict_3story_disjoint_arn_split(rows_raw, target_fit_frac=0.25)

    def _mk_arn_prompts(tok, idxs):
        out = []
        for i in idxs:
            r = rows_raw[int(i)]
            for ca, cb in ((r["analogy"], r["distractor"]), (r["distractor"], r["analogy"])):
                ptxt, cs, ce = I156._make_prompt_with_spans(r["query"], ca, cb)
                out.append(I156._prepare_prompt_and_option_positions(tok, ptxt, cs, ce, exact_all_opt_tokens=True, nl_prefix=False))
        return out

    # 1) Capture zero-shot donor states identically to Item 157 Step 2
    d_model, d_tok, _ = PB._load_model_bf16(PB.MODEL_REGISTRY["gemma4_31b_base"], hf_token=hf_token)
    d_dev = next(d_model.parameters()).device
    d_layers, _ = PB._find_decoder_layers_and_embed(d_model)
    d_A = d_tok.encode("Answer: Option A", add_special_tokens=False)[-1]
    d_B = d_tok.encode("Answer: Option B", add_special_tokens=False)[-1]
    d_fit_p = _mk_arn_prompts(d_tok, fit_idx)
    d_fit_st, _ = I156._capture_candidate_states_and_score(d_model, d_layers, d_A, d_B, d_fit_p, DONOR_BAND, d_dev)
    del d_model, d_layers, d_tok
    gc.collect()
    torch.cuda.empty_cache()

    # 2) Load E4B recipient & build exact same target_shuf_by_layer + bg_seqs + guard_seqs
    tok_ref = AutoTokenizer.from_pretrained(SBC.REF_TOKENIZER_ID, token=hf_token)
    r_model, r_tok, _ = PB._load_model_bf16(PB.MODEL_REGISTRY["gemma4_e4b_base"], hf_token=hf_token)
    r_dev = next(r_model.parameters()).device
    pad_id = int(r_tok.pad_token_id)
    r_layers, r_emb = PB._find_decoder_layers_and_embed(r_model)
    r_dmodel = int(r_emb.weight.shape[1])
    r_A = r_tok.encode("Answer: Option A", add_special_tokens=False)[-1]
    r_B = r_tok.encode("Answer: Option B", add_special_tokens=False)[-1]
    r_fit_p = _mk_arn_prompts(r_tok, fit_idx)
    r_test_p = _mk_arn_prompts(r_tok, test_idx)
    test_ab_pairs = [(r_test_p[2 * k][0], r_test_p[2 * k + 1][0]) for k in range(len(test_idx))]

    bg_raw = json.loads(args.bg_segs_json.read_text(encoding="utf-8"))
    bg_pass_list = bg_raw["segs"] if isinstance(bg_raw, dict) and "segs" in bg_raw else bg_raw
    bg_rng = np.random.default_rng(157600)
    bg_pick = sorted(bg_rng.choice(len(bg_pass_list), size=min(600, len(bg_pass_list)), replace=False).tolist())
    bg_seqs = []
    for bi in bg_pick:
        item = bg_pass_list[bi]
        txt = "".join(item["segs"]) if isinstance(item, dict) and "segs" in item else ("".join(item) if isinstance(item, list) else str(item))
        sq = SBC._encode_native(r_tok, txt)[:512]
        if len(sq) >= 8:
            bg_seqs.append(sq)

    dt = np.load(args.eval_donors_npz, allow_pickle=True)
    wm_f, wm_o = dt["wm_ev_ids_flat"], dt["wm_ev_ids_off"]
    wm_seqs = [SBC._encode_native(r_tok, tok_ref.decode(wm_f[int(wm_o[i]) : int(wm_o[i + 1])].astype(np.int64)[:512].tolist()))[:512] for i in range(len(wm_o) - 1)]
    eff_bs_ab, _ = SBC._check_pad_guard(r_model, [p[0] for p in test_ab_pairs[:20]], pad_id, r_dev, 8)
    guard_seqs = wm_seqs[:4]
    ref_guard_logits = SBC._capture_guard_logits(r_model, guard_seqs, r_dev)

    r_fit_st_base, _ = I156._capture_candidate_states_and_score(r_model, r_layers, r_A, r_B, r_fit_p, RECIP_BAND, r_dev)
    sh_rng = np.random.default_rng(I157._det_seed("157|shuf|gemma4_31b_base|gemma4_e4b_base"))
    sh_item_perm = sh_rng.permutation(len(fit_idx))
    for ii in range(len(sh_item_perm)):
        if sh_item_perm[ii] == ii:
            nxt = (ii + 1) % len(sh_item_perm)
            sh_item_perm[ii], sh_item_perm[nxt] = sh_item_perm[nxt], sh_item_perm[ii]

    d_band = [DONOR_BAND[int(round((len(DONOR_BAND) - 1) * (j / float(len(RECIP_BAND) - 1))))] for j in range(len(RECIP_BAND))]
    target_shuf_by_layer = {}
    for rl, dl in zip(RECIP_BAND, d_band):
        d_al = [da for da, (_, rpos) in zip(d_fit_st[dl], r_fit_p) if len(da) == len(rpos)]
        X_fit = np.concatenate(d_al, axis=0)
        Y_fit = np.concatenate(r_fit_st_base[rl], axis=0)
        mp = I156._fit_whitened_procrustes(X_fit, Y_fit, alpha=0.5, gamma=0.02)
        sh_list = []
        for pi in range(len(r_fit_p)):
            spi = int(sh_item_perm[pi // 2]) * 2 + (pi % 2)
            da = d_fit_st[dl][spi]
            nr = len(r_fit_p[pi][1])
            idx = np.clip(np.round(np.linspace(0, len(da) - 1, nr)).astype(int), 0, len(da) - 1)
            sh_list.append(I156._apply_map(da[idx], mp))
        target_shuf_by_layer[rl] = sh_list
    del d_fit_st, r_fit_st_base
    gc.collect()

    def _score_saved(st: dict, lbl: str):
        ws, fro_v = I157P._load_state_wrappers(r_layers, RECIP_BAND, st, r_dev)
        try:
            os_s = [float(w.scale) for _, _, _, w in ws]
            tg = SBC._verify_toggle_guard(r_model, ws, os_s, guard_seqs, ref_guard_logits, r_dev, label=lbl)
            ord_r = I157._eval_ab_with_orders_bf16(r_model, test_ab_pairs, r_A, r_B, pad_id, r_dev, eff_bs_ab)
            dg = {"fro": fro_v, "kl_on": float(tg["kl_on"]), "off_max_diff": float(tg["off_max_diff"])}
        finally:
            SBC._detach_lora_layers(ws)
            del ws
            gc.collect()
            torch.cuda.empty_cache()
        return ord_r, dg

    # 3) Score saved 50cecb64 and saved 01e04cfa run 1
    st_old = torch.load(old_path, map_location="cpu", weights_only=False)
    st_r1 = torch.load(run1_path, map_location="cpu", weights_only=False)
    ord_old, dg_old = _score_saved(st_old, "157_nf:old_50cecb64")
    ord_r1, dg_r1 = _score_saved(st_r1, "157_nf:new1_01e04cfa")

    # 4) Train 01e04cfa run 2 into a separate file
    ws_r2, st_r2, dg_r2 = I157._train_3b_one_seed(
        r_model, r_layers, r_dmodel, r_fit_p, target_shuf_by_layer, bg_seqs, RECIP_BAND, 101, pad_id, r_dev, True
    )
    try:
        os_s = [float(w.scale) for _, _, _, w in ws_r2]
        tg_r2 = SBC._verify_toggle_guard(r_model, ws_r2, os_s, guard_seqs, ref_guard_logits, r_dev, label="157_nf:new2_01e04cfa")
        dg_r2["kl_on"] = round(float(tg_r2["kl_on"]), 6)
        dg_r2["off_max_diff"] = float(tg_r2["off_max_diff"])
        ord_r2 = I157._eval_ab_with_orders_bf16(r_model, test_ab_pairs, r_A, r_B, pad_id, r_dev, eff_bs_ab)
        torch.save(st_r2, run2_path)
    finally:
        SBC._detach_lora_layers(ws_r2)
        del ws_r2
        gc.collect()
        torch.cuda.empty_cache()

    ovn = compute_pair_comparison(ord_old, dg_old, ord_r1, dg_r1, _max_lora_weight_diff(st_old, st_r1), "old_50cecb64", "new1_01e04cfa")
    nvn = compute_pair_comparison(ord_r1, dg_r1, ord_r2, dg_r2, _max_lora_weight_diff(st_r1, st_r2), "new1_01e04cfa", "new2_01e04cfa")
    ovn2 = compute_pair_comparison(ord_old, dg_old, ord_r2, dg_r2, _max_lora_weight_diff(st_old, st_r2), "old_50cecb64", "new2_01e04cfa")
    reading = classify_noise_floor_reading(ovn, nvn, tol=0.03)

    print(
        f"[ITEM157_NOISE_FLOOR] PARITY_RESULT(new_vs_new) pass={nvn['parity_gate_0p95_passed']} | "
        f"hit_agree={nvn['same_order_avg_hit_count']} ({nvn['same_order_avg_hit_share']:.4f}) | "
        f"actual_both_orders={nvn['same_actual_answers_both_orders_count']} ({nvn['same_actual_answers_both_orders_share']:.4f}) | "
        f"per_prompt={nvn['per_prompt_agreement_count']} ({nvn['per_prompt_agreement_share']:.4f}) | "
        f"med_abs_margin_diff={nvn['median_abs_diff_per_prompt_logit_margin']:.6f} | "
        f"fro={nvn['lora_norm_fro']['new1_01e04cfa']:.5f}/{nvn['lora_norm_fro']['new2_01e04cfa']:.5f} | "
        f"kl_on={nvn['kl_on']['new1_01e04cfa']:.6f}/{nvn['kl_on']['new2_01e04cfa']:.6f} | "
        f"max_w_diff={nvn['max_abs_lora_weight_diff']}",
        flush=True,
    )
    print(
        f"[ITEM157_NOISE_FLOOR] PARITY_RESULT(old_vs_new) pass={ovn['parity_gate_0p95_passed']} | "
        f"hit_agree={ovn['same_order_avg_hit_count']} ({ovn['same_order_avg_hit_share']:.4f}) | "
        f"actual_both_orders={ovn['same_actual_answers_both_orders_count']} ({ovn['same_actual_answers_both_orders_share']:.4f}) | "
        f"per_prompt={ovn['per_prompt_agreement_count']} ({ovn['per_prompt_agreement_share']:.4f}) | "
        f"med_abs_margin_diff={ovn['median_abs_diff_per_prompt_logit_margin']:.6f} | "
        f"reading='{reading['locked_reading']}'",
        flush=True,
    )

    rep = {
        "status": "COMPLETE",
        "item": "Item 157 Noise Floor Check (Referee Note 2026-12-01 16:15 PT Point 1) — new-vs-new (01e04cfa run1 vs run2) vs old-vs-new (50cecb64 vs 01e04cfa)",
        "old_script_sha256": SHA_OLD_50CECB64,
        "new_script_sha256": SHA_NEW_01E04CFA,
        "noise_floor_script_sha256": _sha256_file(Path(__file__)),
        "adapters": {
            "old_50cecb64": old_path.name,
            "new1_01e04cfa": run1_path.name,
            "new2_01e04cfa": run2_path.name,
        },
        "run2_train_diag": dg_r2,
        "old_vs_new": ovn,
        "new_vs_new": nvn,
        "old_vs_new2_descriptive": ovn2,
        "reading": reading,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
    print(f"[ITEM157_NOISE_FLOOR] ALL_DONE reading='{reading['locked_reading']}' elapsed_s={rep['elapsed_sec']}", flush=True)


if __name__ == "__main__":
    main()
