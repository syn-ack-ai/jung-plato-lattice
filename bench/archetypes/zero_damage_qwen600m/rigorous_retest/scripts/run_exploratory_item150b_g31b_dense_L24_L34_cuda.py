#!/usr/bin/env python3
"""
Exploratory Item 150b (Section D Follow-Up, 2026-12-01 06:35 PT) — Dense Single-Layer
Anchor-Swap on `gemma4_31b_base` (`google/gemma-4-31B`, 60L, BF16) Across Every Layer L24..L34.

STATUS: EXPLORATORY_UNREGISTERED (ZERO TRAINING; pre-committed before running;
zero ARN text stored in repo/JSON/logs).

Purpose:
  In Item 150 (`exploratory_item150_anchor_swap_comparison_stage_report.json`), the even-layer
  grid on `gemma4_31b_base` jumped +0.44224 margin drop from L28 to L30, bracketing skipped
  full-attention layer L29. This follow-up reruns the exact same `N_cd=145` content-driven
  near_vs_far items and exact same derangement (`de063065...`) at EVERY layer L24..L34
  (plus emb_out & L0 anchor checks and same-ref zero-effect guard), explicitly reporting
  layer types and whether the largest single-layer step lands on L29 (`full_attention`).
"""
import argparse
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


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arn-csv", type=Path, required=True)
    ap.add_argument("--item150-report-json", type=Path, required=True)
    ap.add_argument("--out-json", type=Path, required=True)
    ap.add_argument("--layer-start", type=int, default=24)
    ap.add_argument("--layer-end", type=int, default=34)
    args = ap.parse_args()

    t0 = time.time()
    hf_token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    if not hf_token and Path("/root/.cache/huggingface/token").exists():
        hf_token = Path("/root/.cache/huggingface/token").read_text(encoding="utf-8").strip()

    i150_data = json.loads(args.item150_report_json.read_text(encoding="utf-8"))
    g31_prev = i150_data["models"]["gemma4_31b_base"]["native"]
    cd_idxs = [int(x) for x in g31_prev["cd_item_indices"]]
    prev_derang_sha = str(g31_prev["pairing_derangement_sha256"])

    rows = I150._load_arn_rows(args.arn_csv)
    partner_idxs = I150._make_deterministic_derangement(cd_idxs, rows, seed=I150._det_seed("150|der|gemma4_31b_base|native"))
    derang_sha = hashlib.sha256(json.dumps(list(zip(cd_idxs, partner_idxs))).encode("utf-8")).hexdigest()
    assert derang_sha == prev_derang_sha, f"Derangement SHA mismatch: {derang_sha} != {prev_derang_sha}"

    repo_id = PB.MODEL_REGISTRY["gemma4_31b_base"]
    print(f"[ITEM150B] loading {repo_id} (N_cd={len(cd_idxs)}, layers=L{args.layer_start}..L{args.layer_end}, derang={derang_sha[:12]})", flush=True)
    model, tok, rev_sha = PB._load_model_bf16(repo_id, hf_token=hf_token)
    dev = next(model.parameters()).device
    layers, emb_layer = PB._find_decoder_layers_and_embed(model)
    n_layers = len(layers)
    assert n_layers == 60, f"Expected 60 layers on gemma4_31b_base, got {n_layers}"

    # Extract exact layer_types from HF config
    cfg = model.config
    tcfg = getattr(cfg, "text_config", cfg)
    layer_types = list(getattr(tcfg, "layer_types", ["unknown"] * n_layers))
    if len(layer_types) < n_layers:
        layer_types = (layer_types * (n_layers // max(1, len(layer_types)) + 1))[:n_layers]
    print(f"[ITEM150B] layer_types L{args.layer_start}..L{args.layer_end}: " + ", ".join(f"L{l}:{layer_types[l]}" for l in range(args.layer_start, args.layer_end + 1)), flush=True)

    native_req, bos_id, _, _, _ = PB._detect_native_bos_85(tok)
    tok_A = tok.encode("Answer: Option A", add_special_tokens=False)[-1]
    tok_B = tok.encode("Answer: Option B", add_special_tokens=False)[-1]

    dense_layers = list(range(args.layer_start, args.layer_end + 1))
    eval_layers = [-1, 0] + dense_layers  # -1 = emb_out
    ctrl_layers = [-1, 0] + dense_layers

    # Tokenize all N_cd items (both orders, original + partner-anchor + opposite-order-block1)
    n_cd = len(cd_idxs)
    unp_acc = np.zeros(n_cd, dtype=np.float64)
    unp_margin = np.zeros(n_cd, dtype=np.float64)
    pat_acc = {lv: np.zeros(n_cd, dtype=np.float64) for lv in eval_layers}
    pat_margin = {lv: np.zeros(n_cd, dtype=np.float64) for lv in eval_layers}
    ctrl_flip = {lv: np.zeros(n_cd, dtype=np.float64) for lv in ctrl_layers}
    exact_matches = 0
    zero_guard_max_diff = 0.0

    for k_i, (ci, pi) in enumerate(zip(cd_idxs, partner_idxs)):
        r = rows[ci]
        rp = rows[pi]
        # Two orders: ord0=(analogy, distractor), ord1=(distractor, analogy)
        acc_orders_unp = []
        m_orders_unp = []
        per_lv_acc_o = {lv: [] for lv in eval_layers}
        per_lv_m_o = {lv: [] for lv in eval_layers}
        per_lv_ctrl_o = {lv: [] for lv in ctrl_layers}

        # Precompute original both orders for opposite-order control (exact Item 150 inclusive [t0 : t1 + 1] span)
        ord_data = []
        for ord_j, (ca, cb, true_is_a) in enumerate(((r["analogy"], r["distractor"], True), (r["distractor"], r["analogy"], False))):
            txt_r, _, opt_r = I150._build_prompt_and_opt_span(r["query"], ca, cb, prefix="")
            ids_r, r_t0, r_t1 = I150._tokenize_with_native_bos(tok, txt_r, opt_r, native_req, bos_id)
            txt_d, _, opt_d = I150._build_prompt_and_opt_span(rp["query"], ca, cb, prefix="")
            ids_d, d_t0, d_t1 = I150._tokenize_with_native_bos(tok, txt_d, opt_d, native_req, bos_id)
            r_opt = ids_r[r_t0 : r_t1 + 1]
            d_opt = ids_d[d_t0 : d_t1 + 1]
            assert len(r_opt) == len(d_opt), f"Option token span len mismatch at item {ci} ord {ord_j}: {len(r_opt)} vs {len(d_opt)}"
            assert r_opt == d_opt, f"Option token IDs mismatch at item {ci} ord {ord_j}"
            L_opt = len(r_opt)
            exact_matches += 1
            ord_data.append((ids_r, r_t0, L_opt, ids_d, d_t0, true_is_a))

        # Capture states on both original orders for control + both donor-anchor orders
        cap_orig = []
        for ord_j in range(2):
            ids_r, r_t0, L_opt, ids_d, d_t0, true_is_a = ord_data[ord_j]
            cap_r, lg_r = I150._capture_all_needed(model, layers, emb_layer, ids_r, eval_layers, dev)
            m_unp = float(lg_r[tok_A].item() - lg_r[tok_B].item())
            cap_orig.append((cap_r, lg_r, m_unp))
            signed_m = m_unp if true_is_a else -m_unp
            acc_orders_unp.append(1.0 if signed_m > 0.0 else 0.0)
            m_orders_unp.append(signed_m)

            # Same-ref zero-effect guard on first 2 items at L29
            if k_i < 2 and ord_j == 0:
                lg_g = I150._run_patched_single(model, layers, emb_layer, ids_r, 29, r_t0, cap_r[29][:, r_t0 : r_t0 + L_opt, :], dev)
                diff_g = float(torch.max(torch.abs(lg_g - lg_r)).item())
                zero_guard_max_diff = max(zero_guard_max_diff, diff_g)

            cap_d, _ = I150._capture_all_needed(model, layers, emb_layer, ids_d, eval_layers, dev)
            for lv in eval_layers:
                d_slice = cap_d[lv][:, d_t0 : d_t0 + L_opt, :]
                lg_p = I150._run_patched_single(model, layers, emb_layer, ids_r, lv, r_t0, d_slice, dev)
                mp = float(lg_p[tok_A].item() - lg_p[tok_B].item())
                sm = mp if true_is_a else -mp
                per_lv_acc_o[lv].append(1.0 if sm > 0.0 else 0.0)
                per_lv_m_o[lv].append(sm)
            del cap_d

        # Opposite-order block-1 flip control (swap option block from opposite order of same item, exact Item 150 rule)
        for ord_j in range(2):
            ids_r, r_t0, L_opt, _, _, true_is_a = ord_data[ord_j]
            opp_j = 1 - ord_j
            _, opp_t0, opp_L, _, _, _ = ord_data[opp_j]
            cap_opp, _, _ = cap_orig[opp_j]
            _, _, r_m_unp = cap_orig[ord_j]
            L_o = min(L_opt, opp_L)
            for lv in ctrl_layers:
                d_slice = cap_opp[lv][:, opp_t0 : opp_t0 + L_o, :]
                lg_c = I150._run_patched_single(model, layers, emb_layer, ids_r, lv, r_t0, d_slice, dev)
                mc = float(lg_c[tok_A].item() - lg_c[tok_B].item())
                flipped = ((mc > 0.0) != (r_m_unp > 0.0))
                per_lv_ctrl_o[lv].append(1.0 if flipped else 0.0)
        del cap_orig

        unp_acc[k_i] = float(np.mean(acc_orders_unp))
        unp_margin[k_i] = float(np.mean(m_orders_unp))
        for lv in eval_layers:
            pat_acc[lv][k_i] = float(np.mean(per_lv_acc_o[lv]))
            pat_margin[lv][k_i] = float(np.mean(per_lv_m_o[lv]))
        for lv in ctrl_layers:
            ctrl_flip[lv][k_i] = float(np.mean(per_lv_ctrl_o[lv])) if per_lv_ctrl_o[lv] else float("nan")

        if (k_i + 1) % 25 == 0 or (k_i + 1) == n_cd:
            print(f"[ITEM150B] progress {k_i + 1}/{n_cd} elapsed_s={time.time() - t0:.1f}", flush=True)

    assert zero_guard_max_diff <= 1e-2, f"Same-ref zero-effect guard failed: {zero_guard_max_diff}"

    by_layer = {}
    for lv in eval_layers:
        lkey = "emb_out" if lv == -1 else f"L{lv}"
        ltype = "embedding" if lv == -1 else str(layer_types[lv])
        ad_v = unp_acc - pat_acc[lv]
        md_v = unp_margin - pat_margin[lv]
        cf_v = ctrl_flip[lv][~np.isnan(ctrl_flip[lv])]
        rec = {
            "layer": int(lv),
            "layer_type": ltype,
            "depth_frac": round(-0.01 if lv == -1 else float(lv) / float(n_layers), 4),
            "patched_order_avg_acc": round(float(pat_acc[lv].mean()), 5),
            "patched_order_avg_margin": round(float(pat_margin[lv].mean()), 5),
            "acc_drop_unp_minus_pat": I150._paired_boot_mean_ci(ad_v, I150._det_seed(f"150b|{lkey}|ad")),
            "margin_drop_unp_minus_pat": I150._paired_boot_mean_ci(md_v, I150._det_seed(f"150b|{lkey}|md")),
            "control_opposite_order_block1_flip_rate": I150._paired_boot_mean_ci(cf_v, I150._det_seed(f"150b|{lkey}|cf")),
        }
        by_layer[lkey] = rec
        print(
            f"[ITEM150B] {lkey:7s} ({ltype:17s}) acc={rec['patched_order_avg_acc']:.4f} "
            f"adrop={rec['acc_drop_unp_minus_pat']['mean']:+.4f} {rec['acc_drop_unp_minus_pat']['ci95']} "
            f"mdrop={rec['margin_drop_unp_minus_pat']['mean']:+.4f} {rec['margin_drop_unp_minus_pat']['ci95']} "
            f"ctrl={rec['control_opposite_order_block1_flip_rate']['mean']:.3f}",
            flush=True,
        )

    # Single-layer steps across dense L24..L34
    single_layer_steps = []
    for lv in dense_layers[1:]:
        prev_lv = lv - 1
        md_step_v = (unp_margin - pat_margin[lv]) - (unp_margin - pat_margin[prev_lv])
        ad_step_v = (unp_acc - pat_acc[lv]) - (unp_acc - pat_acc[prev_lv])
        step_rec = {
            "from_layer": int(prev_lv),
            "to_layer": int(lv),
            "from_layer_type": str(layer_types[prev_lv]),
            "to_layer_type": str(layer_types[lv]),
            "margin_drop_step": I150._paired_boot_mean_ci(md_step_v, I150._det_seed(f"150b|step|m|{prev_lv}|{lv}")),
            "acc_drop_step": I150._paired_boot_mean_ci(ad_step_v, I150._det_seed(f"150b|step|a|{prev_lv}|{lv}")),
        }
        single_layer_steps.append(step_rec)
        print(
            f"[ITEM150B] STEP L{prev_lv}->L{lv} ({step_rec['to_layer_type']:17s}) | "
            f"d_mdrop={step_rec['margin_drop_step']['mean']:+.4f} {step_rec['margin_drop_step']['ci95']} | "
            f"d_adrop={step_rec['acc_drop_step']['mean']:+.4f} {step_rec['acc_drop_step']['ci95']}",
            flush=True,
        )

    max_m_step = max(single_layer_steps, key=lambda x: x["margin_drop_step"]["mean"])
    max_a_step = max(single_layer_steps, key=lambda x: x["acc_drop_step"]["mean"])
    peak_m_layer = max(dense_layers, key=lambda lv: by_layer[f"L{lv}"]["margin_drop_unp_minus_pat"]["mean"])
    peak_a_layer = max(dense_layers, key=lambda lv: by_layer[f"L{lv}"]["acc_drop_unp_minus_pat"]["mean"])

    rep = {
        "status": "COMPLETE",
        "exploratory_only": True,
        "item": "Item 150b (Section D Follow-Up) — Dense Single-Layer Anchor Swap L24..L34 on gemma4_31b_base",
        "precision": "bfloat16",
        "zero_arn_text_stored": True,
        "script_sha256": _sha256_file(Path(__file__)),
        "model_key": "gemma4_31b_base",
        "hf_id": repo_id,
        "hf_revision_sha": rev_sha,
        "n_layers": n_layers,
        "n_cd_items": n_cd,
        "pairing_derangement_sha256": derang_sha,
        "matches_item150_derangement": True,
        "exact_opt_block_tok_match_prompts": f"{exact_matches}/{2 * n_cd}",
        "same_ref_zero_effect_guard_L29": {"max_abs_logit_diff": zero_guard_max_diff, "passed": True},
        "bf16_unpatched_order_avg_acc": round(float(unp_acc.mean()), 5),
        "bf16_unpatched_order_avg_margin": round(float(unp_margin.mean()), 5),
        "by_layer": by_layer,
        "single_layer_steps_L24_to_L34": single_layer_steps,
        "section_D_verdict": {
            "largest_single_layer_margin_step": max_m_step,
            "largest_single_layer_acc_step": max_a_step,
            "largest_single_layer_margin_step_is_L29": bool(max_m_step["to_layer"] == 29),
            "largest_single_layer_acc_step_is_L29": bool(max_a_step["to_layer"] == 29),
            "L29_layer_type": str(layer_types[29]),
            "peak_margin_drop_layer": f"L{peak_m_layer}",
            "peak_margin_drop_layer_type": str(layer_types[peak_m_layer]),
            "peak_acc_drop_layer": f"L{peak_a_layer}",
            "peak_acc_drop_layer_type": str(layer_types[peak_a_layer]),
        },
        "elapsed_sec": round(time.time() - t0, 1),
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
    print(
        f"[ITEM150B] ALL_DONE max_m_step=L{max_m_step['from_layer']}->L{max_m_step['to_layer']}({max_m_step['to_layer_type']}, {max_m_step['margin_drop_step']['mean']:+.4f}) "
        f"is_L29={rep['section_D_verdict']['largest_single_layer_margin_step_is_L29']} "
        f"max_a_step=L{max_a_step['from_layer']}->L{max_a_step['to_layer']}({max_a_step['acc_drop_step']['mean']:+.4f}) "
        f"elapsed_s={rep['elapsed_sec']}",
        flush=True,
    )


if __name__ == "__main__":
    main()
