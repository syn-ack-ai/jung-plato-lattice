#!/usr/bin/env python3
"""
Exploratory Item 157 Part 3b Parity Check (Referee Note 2026-12-01 15:05 PT Point 1):
  Adapters `real_donor s101..103` and `shuffled_donor s101` were trained under `50cecb64`; the other 8
  adapters (`shuffled_donor s102..103`, `fewshot_donor s101..103`, `fewshot_donor_shuffled s101..103`)
  were trained under `01e04cfa` (Gemma-4 upper-layer autograd leak fix via early-stop after `band_end=19`).

  At the end of Step 2 on `partb1`:
  1. Retrain `shuffled_donor s101` under `01e04cfa` (`I157._train_3b_one_seed` verbatim) into a SEPARATE
     file (`item157_3b_gemma4_e4b_base_shuffled_donor_s101_01e04cfa_parity.pt`) without overwriting the
     saved `50cecb64` adapter.
  2. Compare the saved `50cecb64` adapter vs the retrained `01e04cfa` adapter on:
     - LoRA Frobenius norm (`fro`)
     - Toggle-guard `kl_on` (and `off_max_diff`)
     - Final training losses (`kl_step0`, `kl_final`, `jpl_final` for `01e04cfa`; `50cecb64` saved state only)
     - Max absolute LoRA weight diff (`lora_A`, `lora_B`)
     - Share of the 596 test items with the SAME order-averaged hit (`hits_old == hits_new`)
     - Share of the 596 test items with the SAME actual answers in BOTH orders
       (`(diff_ab_old > 0) == (diff_ab_new > 0) & (diff_ba_old > 0) == (diff_ba_new > 0)`).
  3. Conditional fallback: if EITHER share is `< 0.95`, retrain `real_donor s101..103` under `01e04cfa`
     (into separate `*_01e04cfa.pt` files) and recompute the `real_donor` and `shuffled_donor` report
     blocks in `exploratory_item157_part3b_e4b_4arms_report.json` using the `01e04cfa` adapters.
  4. Stamp `"adapter_script_provenance"` (marking every one of the 12 adapters with the exact script SHA-256
     it was trained under) and `"parity_check_50cecb64_vs_01e04cfa"` into BOTH the parity report JSON and
     `exploratory_item157_part3b_e4b_4arms_report.json`.

STATUS: EXPLORATORY_UNREGISTERED (Referee addition 2026-12-01 15:05 PT Point 1; base models only; zero ARN
text stored in repo/JSON/logs).
"""
import argparse
import csv
import gc
import hashlib
import json
import math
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

SHA_OLD_50CECB64 = "50cecb6412ebbdf4f811bf5fcc809b884e517bb08ae6f032ce1760a54fbb982e"
SHA_NEW_01E04CFA = "01e04cfa9b927b61913d8fd0c2e015fabcddfe23ea9ae63d85208f94f1140475"
DONOR_BAND = [29, 30, 31, 32, 33]
RECIP_BAND = [14, 15, 16, 17, 18, 19]
PARTITIONS = I157.PARTITIONS
SEEDS_3B = I157.SEEDS_3B


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def compute_parity_metrics(
    ord_old: dict,
    dg_old: dict,
    ord_new: dict,
    dg_new: dict,
    max_w_diff: float | None = None,
) -> dict:
    h_old = (np.asarray(ord_old["hits"], dtype=np.float64) > 0.5)
    h_new = (np.asarray(ord_new["hits"], dtype=np.float64) > 0.5)
    ab_old = np.asarray(ord_old["diff_ab"], dtype=np.float64)
    ba_old = np.asarray(ord_old["diff_ba"], dtype=np.float64)
    ab_new = np.asarray(ord_new["diff_ab"], dtype=np.float64)
    ba_new = np.asarray(ord_new["diff_ba"], dtype=np.float64)
    n = len(h_old)
    assert len(h_new) == n and len(ab_old) == n and len(ab_new) == n

    same_hit = (h_old == h_new)
    same_both = ((ab_old > 0.0) == (ab_new > 0.0)) & ((ba_old > 0.0) == (ba_new > 0.0))
    hit_share = float(same_hit.mean())
    both_share = float(same_both.mean())
    passed = bool((hit_share >= 0.95) and (both_share >= 0.95))

    return {
        "n_test_items": int(n),
        "same_order_avg_hit_count": f"{int(same_hit.sum())}/{n}",
        "same_order_avg_hit_share": round(hit_share, 5),
        "same_actual_answers_both_orders_count": f"{int(same_both.sum())}/{n}",
        "same_actual_answers_both_orders_share": round(both_share, 5),
        "max_abs_margin_diff_ab": round(float(np.max(np.abs(ab_old - ab_new))), 6),
        "max_abs_margin_diff_ba": round(float(np.max(np.abs(ba_old - ba_new))), 6),
        "max_abs_lora_weight_diff": (round(float(max_w_diff), 7) if max_w_diff is not None else None),
        "lora_norm_fro": {
            "saved_50cecb64": round(float(dg_old["fro"]), 5),
            "retrained_01e04cfa": round(float(dg_new["fro"]), 5),
            "diff": round(float(dg_new["fro"] - dg_old["fro"]), 5),
        },
        "kl_on": {
            "saved_50cecb64": round(float(dg_old["kl_on"]), 6),
            "retrained_01e04cfa": round(float(dg_new["kl_on"]), 6),
            "diff": round(float(dg_new["kl_on"] - dg_old["kl_on"]), 6),
        },
        "final_losses": {
            "saved_50cecb64": "not_saved_in_pt_adapter_state_only",
            "retrained_01e04cfa": {
                "kl_step0": dg_new.get("kl_step0"),
                "kl_final": dg_new.get("kl_final"),
                "jpl_final": dg_new.get("jpl_final"),
            },
        },
        "parity_threshold": 0.95,
        "parity_gate_passed": passed,
        "action_taken": "keep_resumed_50cecb64_adapters" if passed else "retrain_real_donor_s101_103_under_01e04cfa",
    }


def build_adapter_provenance(retrained_real_01e04cfa: bool, shuf_s101_uses_new: bool) -> dict:
    prov = {}
    for arm in ("real_donor", "shuffled_donor", "fewshot_donor", "fewshot_donor_shuffled"):
        prov[arm] = {}
        for sd in SEEDS_3B:
            if arm == "real_donor":
                sha = SHA_NEW_01E04CFA if retrained_real_01e04cfa else SHA_OLD_50CECB64
                fname = (
                    f"item157_3b_gemma4_e4b_base_real_donor_s{sd}_01e04cfa.pt"
                    if retrained_real_01e04cfa
                    else f"item157_3b_gemma4_e4b_base_real_donor_s{sd}.pt"
                )
            elif arm == "shuffled_donor" and sd == 101:
                sha = SHA_NEW_01E04CFA if shuf_s101_uses_new else SHA_OLD_50CECB64
                fname = (
                    "item157_3b_gemma4_e4b_base_shuffled_donor_s101_01e04cfa_parity.pt"
                    if shuf_s101_uses_new
                    else "item157_3b_gemma4_e4b_base_shuffled_donor_s101.pt"
                )
            else:
                sha = SHA_NEW_01E04CFA
                fname = f"item157_3b_gemma4_e4b_base_{arm}_s{sd}.pt"
            prov[arm][f"s{sd}"] = {"script_sha256": sha, "adapter_file": fname}
    return prov


def _self_test_cpu() -> None:
    rng = np.random.default_rng(15701)
    ab = rng.normal(0.0, 1.0, size=596)
    ba = rng.normal(0.0, 1.0, size=596)
    o1 = {"diff_ab": ab, "diff_ba": ba, "hits": ((0.5 * (ab - ba)) > 0.0).astype(np.float64)}
    o2 = {"diff_ab": ab + 1e-4, "diff_ba": ba - 1e-4, "hits": ((0.5 * ((ab + 1e-4) - (ba - 1e-4))) > 0.0).astype(np.float64)}
    dg1 = {"fro": 0.79755, "kl_on": 0.002240}
    dg2 = {"fro": 0.79760, "kl_on": 0.002241, "kl_step0": 0.0, "kl_final": 0.0021, "jpl_final": 0.123}
    m_pass = compute_parity_metrics(o1, dg1, o2, dg2, max_w_diff=1e-5)
    assert m_pass["parity_gate_passed"] is True
    o3 = {"diff_ab": -ab, "diff_ba": -ba, "hits": (1.0 - o1["hits"])}
    m_fail = compute_parity_metrics(o1, dg1, o3, dg2, max_w_diff=0.5)
    assert m_fail["parity_gate_passed"] is False and m_fail["action_taken"] == "retrain_real_donor_s101_103_under_01e04cfa"
    p_keep = build_adapter_provenance(False, False)
    assert p_keep["real_donor"]["s101"]["script_sha256"] == SHA_OLD_50CECB64
    assert p_keep["shuffled_donor"]["s101"]["script_sha256"] == SHA_OLD_50CECB64
    assert p_keep["shuffled_donor"]["s102"]["script_sha256"] == SHA_NEW_01E04CFA
    assert p_keep["fewshot_donor"]["s101"]["script_sha256"] == SHA_NEW_01E04CFA
    p_ret = build_adapter_provenance(True, True)
    assert all(
        p_ret[a][f"s{s}"]["script_sha256"] == SHA_NEW_01E04CFA
        for a in p_ret for s in SEEDS_3B
    )
    print("ITEM157_PARITY_CPU_SELF_TEST_OK")


def _load_state_wrappers(r_layers, r_band: list[int], state: dict, dev) -> tuple[list, float]:
    band_end = max(r_band)
    wrappers = []
    fro_sq = 0.0
    for li in range(2, band_end + 1):
        layer = r_layers[li]
        for attr, tag in (("o_proj", f"L{li}.self_attn.o_proj"), ("down_proj", f"L{li}.mlp.down_proj")):
            parent = layer.self_attn if attr == "o_proj" else layer.mlp
            if hasattr(parent, attr) and tag in state:
                w = SBC.BF16ToggleLoRALinear(getattr(parent, attr), r=16, alpha=16.0)
                with torch.no_grad():
                    w.lora_A.data.copy_(state[tag]["lora_A"].to(dev))
                    w.lora_B.data.copy_(state[tag]["lora_B"].to(dev))
                    w.scale = float(state[tag]["scale"])
                    dw = ((w.lora_B @ w.lora_A) * w.scale).detach().float()
                    fro_sq += float(torch.linalg.matrix_norm(dw).item() ** 2)
                setattr(parent, attr, w)
                wrappers.append((tag, parent, attr, w))
    assert len(wrappers) == len(state), f"Wrapper mismatch: {len(wrappers)} vs {len(state)}"
    return wrappers, math.sqrt(fro_sq)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--arn-csv", type=Path, default=None)
    ap.add_argument("--storyanalogy-json", type=Path, default=None)
    ap.add_argument("--manifest-108d-json", type=Path, default=None)
    ap.add_argument("--aft-json", type=Path, default=None)
    ap.add_argument("--bg-segs-json", type=Path, default=None)
    ap.add_argument("--eval-donors-npz", type=Path, default=None)
    ap.add_argument("--brand-new-jsonl", type=Path, default=None)
    ap.add_argument("--item157-dir", type=Path, default=None)
    ap.add_argument("--item157-report-json", type=Path, default=None)
    ap.add_argument("--out-json", type=Path, default=None)
    args = ap.parse_args()

    if args.self_test:
        _self_test_cpu()
        return

    t0 = time.time()
    i157_sha = _sha256_file(SCRIPT_DIR / "run_exploratory_item157_make_it_stick_cuda.py")
    assert i157_sha == SHA_NEW_01E04CFA, f"Expected I157 SHA {SHA_NEW_01E04CFA}, got {i157_sha}"
    old_shuf_path = args.item157_dir / "item157_3b_gemma4_e4b_base_shuffled_donor_s101.pt"
    assert old_shuf_path.exists(), f"Missing saved 50cecb64 adapter: {old_shuf_path}"
    assert args.item157_report_json.exists(), f"Missing Step 2 report JSON: {args.item157_report_json}"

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
    test_cats = np.array([rows_raw[int(i)]["category"] for i in test_idx])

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

    # 2) Load E4B recipient & build exact same Procrustes target maps + bg_seqs + guard_seqs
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
    fit_ab_pairs = [(r_fit_p[2 * k][0], r_fit_p[2 * k + 1][0]) for k in range(len(fit_idx))]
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
    lg_f, lg_o = dt["lg_ev_ids_flat"], dt["lg_ev_ids_off"]
    fl_seqs = [SBC._encode_native(r_tok, tok_ref.decode(lg_f[int(lg_o[i]) : int(lg_o[i + 1])].astype(np.int64)[:512].tolist()))[:512] for i in range(len(lg_o) - 1)]
    bn_rows = [json.loads(l) for l in args.brand_new_jsonl.read_text(encoding="utf-8").splitlines() if l.strip()]
    bn_seqs = [SBC._encode_native(r_tok, r["text"])[:512] for r in bn_rows]

    eff_bs_ab, _ = SBC._check_pad_guard(r_model, [p[0] for p in test_ab_pairs[:20]], pad_id, r_dev, 8)
    eff_bs_nll, _ = SBC._check_pad_guard(r_model, wm_seqs[:20], pad_id, r_dev, 4)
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
    target_real_by_layer, target_shuf_by_layer = {}, {}
    for rl, dl in zip(RECIP_BAND, d_band):
        d_al = [da for da, (_, rpos) in zip(d_fit_st[dl], r_fit_p) if len(da) == len(rpos)]
        assert len(d_al) == len(r_fit_p)
        X_fit = np.concatenate(d_al, axis=0)
        Y_fit = np.concatenate(r_fit_st_base[rl], axis=0)
        mp = I156._fit_whitened_procrustes(X_fit, Y_fit, alpha=0.5, gamma=0.02)
        target_real_by_layer[rl] = [I156._apply_map(a, mp) for a in d_al]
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

    # 3) Score saved 50cecb64 shuffled_donor s101 adapter
    st_old = torch.load(old_shuf_path, map_location="cpu", weights_only=False)
    wrappers_old, fro_old = _load_state_wrappers(r_layers, RECIP_BAND, st_old, r_dev)
    try:
        orig_scales = [float(w.scale) for _, _, _, w in wrappers_old]
        tg_old = SBC._verify_toggle_guard(r_model, wrappers_old, orig_scales, guard_seqs, ref_guard_logits, r_dev, label="157_parity:old_50cecb64_shuf_s101")
        ord_old = I157._eval_ab_with_orders_bf16(r_model, test_ab_pairs, r_A, r_B, pad_id, r_dev, eff_bs_ab)
        dg_old = {"fro": fro_old, "kl_on": float(tg_old["kl_on"]), "off_max_diff": float(tg_old["off_max_diff"])}
    finally:
        SBC._detach_lora_layers(wrappers_old)
        del wrappers_old
        gc.collect()
        torch.cuda.empty_cache()

    # 4) Retrain shuffled_donor s101 under 01e04cfa into a SEPARATE file
    new_shuf_path = args.item157_dir / "item157_3b_gemma4_e4b_base_shuffled_donor_s101_01e04cfa_parity.pt"
    wrappers_new, st_new, dg_new = I157._train_3b_one_seed(
        r_model, r_layers, r_dmodel, r_fit_p, target_shuf_by_layer, bg_seqs, RECIP_BAND, 101, pad_id, r_dev, True
    )
    try:
        orig_scales = [float(w.scale) for _, _, _, w in wrappers_new]
        tg_new = SBC._verify_toggle_guard(r_model, wrappers_new, orig_scales, guard_seqs, ref_guard_logits, r_dev, label="157_parity:new_01e04cfa_shuf_s101")
        dg_new["kl_on"] = round(float(tg_new["kl_on"]), 6)
        dg_new["off_max_diff"] = float(tg_new["off_max_diff"])
        ord_new = I157._eval_ab_with_orders_bf16(r_model, test_ab_pairs, r_A, r_B, pad_id, r_dev, eff_bs_ab)
        torch.save(st_new, new_shuf_path)
    finally:
        SBC._detach_lora_layers(wrappers_new)
        del wrappers_new
        gc.collect()
        torch.cuda.empty_cache()

    max_w_diff = 0.0
    for tag in st_old:
        for k in ("lora_A", "lora_B"):
            d = float((st_old[tag][k].float() - st_new[tag][k].float()).abs().max().item())
            if d > max_w_diff:
                max_w_diff = d

    parity = compute_parity_metrics(ord_old, dg_old, ord_new, dg_new, max_w_diff=max_w_diff)
    print(
        f"[ITEM157_PARITY] PARITY_RESULT pass={parity['parity_gate_passed']} | "
        f"hit_agree={parity['same_order_avg_hit_count']} ({parity['same_order_avg_hit_share']:.4f}) | "
        f"actual_both_orders={parity['same_actual_answers_both_orders_count']} ({parity['same_actual_answers_both_orders_share']:.4f}) | "
        f"fro={parity['lora_norm_fro']['saved_50cecb64']:.5f}/{parity['lora_norm_fro']['retrained_01e04cfa']:.5f} | "
        f"kl_on={parity['kl_on']['saved_50cecb64']:.6f}/{parity['kl_on']['retrained_01e04cfa']:.6f} | "
        f"max_w_diff={parity['max_abs_lora_weight_diff']}",
        flush=True,
    )

    rep157 = json.loads(args.item157_report_json.read_text(encoding="utf-8"))
    retrained_real = False

    # 5) Conditional fallback if either share < 0.95: retrain real_donor s101..103 under 01e04cfa & update report
    if not parity["parity_gate_passed"]:
        print("[ITEM157_PARITY] FALLBACK TRIGGERED (<0.95) -> retraining real_donor s101..103 under 01e04cfa...", flush=True)
        sa_pairs = SBC._load_storyanalogy_native(args.storyanalogy_json, r_tok)
        p108d_pairs, is_adv_108d = I157._load_108d_prompts_native(args.manifest_108d_json, args.aft_json, r_tok, nl_prefix=False)

        def _eval_full():
            _, fh = I157._eval_ab_b1_or_batched(r_model, fit_ab_pairs, r_A, r_B, pad_id, r_dev, eff_bs_ab)
            t_ord = I157._eval_ab_with_orders_bf16(r_model, test_ab_pairs, r_A, r_B, pad_id, r_dev, eff_bs_ab)
            _, sah = I157._eval_ab_b1_or_batched(r_model, sa_pairs, r_A, r_B, pad_id, r_dev, eff_bs_ab)
            _, h108 = I157._eval_ab_b1_or_batched(r_model, p108d_pairs, r_A, r_B, pad_id, r_dev, eff_bs_ab)
            wm = SBC._eval_nll_bf16(r_model, wm_seqs, None, pad_id, r_dev, eff_bs_nll)
            fl = SBC._eval_nll_bf16(r_model, fl_seqs, None, pad_id, r_dev, eff_bs_nll)
            bn = SBC._eval_nll_bf16(r_model, bn_seqs, None, pad_id, r_dev, eff_bs_nll)
            return {
                "fit_h": fh, "test_h": t_ord["hits"],
                "test_dab": t_ord["diff_ab"], "test_dba": t_ord["diff_ba"],
                "test_ss": t_ord["same_story"], "test_sc": t_ord["same_story_correct"],
                "test_pph": t_ord["per_prompt_hit"],
                "sa_h": sah, "h108": h108, "wm": wm, "fl": fl, "bn": bn,
            }

        base_ev = _eval_full()

        def _eval_state(st, lbl, dg_base):
            ws, fro_v = _load_state_wrappers(r_layers, RECIP_BAND, st, r_dev)
            try:
                os_s = [float(w.scale) for _, _, _, w in ws]
                tg = SBC._verify_toggle_guard(r_model, ws, os_s, guard_seqs, ref_guard_logits, r_dev, label=lbl)
                dg = dict(dg_base)
                dg["fro"] = round(float(fro_v), 5)
                dg["kl_on"] = round(float(tg["kl_on"]), 6)
                ev = _eval_full()
            finally:
                SBC._detach_lora_layers(ws)
                del ws
                gc.collect()
                torch.cuda.empty_cache()
            return ev, dg

        real_evs, real_dgs = [], []
        for sd in SEEDS_3B:
            ws, st_r, dg_r = I157._train_3b_one_seed(
                r_model, r_layers, r_dmodel, r_fit_p, target_real_by_layer, bg_seqs, RECIP_BAND, sd, pad_id, r_dev, True
            )
            try:
                os_s = [float(w.scale) for _, _, _, w in ws]
                tg = SBC._verify_toggle_guard(r_model, ws, os_s, guard_seqs, ref_guard_logits, r_dev, label=f"157_01e04cfa:real_donor_s{sd}")
                dg_r["kl_on"] = round(float(tg["kl_on"]), 6)
                real_evs.append(_eval_full())
                torch.save(st_r, args.item157_dir / f"item157_3b_gemma4_e4b_base_real_donor_s{sd}_01e04cfa.pt")
            finally:
                SBC._detach_lora_layers(ws)
                del ws, st_r
                gc.collect()
                torch.cuda.empty_cache()
            real_dgs.append(dg_r)

        shuf_evs, shuf_dgs = [], []
        ev_s101, dg_s101 = _eval_state(st_new, "157_01e04cfa:shuf_s101", dg_new)
        shuf_evs.append(ev_s101); shuf_dgs.append(dg_s101)
        for sd in (102, 103):
            st_s = torch.load(args.item157_dir / f"item157_3b_gemma4_e4b_base_shuffled_donor_s{sd}.pt", map_location="cpu", weights_only=False)
            ev_s, dg_s = _eval_state(st_s, f"157_01e04cfa:shuf_s{sd}", {"seed": sd})
            shuf_evs.append(ev_s); shuf_dgs.append(dg_s)

        def _mean_ev(evs):
            return {
                "fit_h": np.mean([e["fit_h"] for e in evs], axis=0),
                "test_h": np.mean([e["test_h"] for e in evs], axis=0),
                "sa_h": np.mean([e["sa_h"] for e in evs], axis=0),
                "h108": np.mean([e["h108"] for e in evs], axis=0),
                "wm": {"nll_cv2": float(np.mean([e["wm"]["nll_cv2"] for e in evs]))},
                "fl": {"nll_cv2": float(np.mean([e["fl"]["nll_cv2"] for e in evs]))},
                "bn": {"nll_cv2": float(np.mean([e["bn"]["nll_cv2"] for e in evs]))},
            }

        def _sum_arm(ev, sh_ev, tag, raw_evs):
            th, fh, sah, h108 = ev["test_h"], ev["fit_h"], ev["sa_h"], ev["h108"]
            out = {
                "fit_arn_total": round(float(fh.mean()), 5),
                "fit_arn_vs_base": I156._paired_boot_diff_ci(fh, base_ev["fit_h"], I157._det_seed(f"157|{tag}|fit|b")),
                "test_arn_by_partition": {p: round(float(th[test_cats == p].mean()), 5) for p in PARTITIONS},
                "test_arn_total": round(float(th.mean()), 5),
                "test_arn_slope": round(float(th[test_cats == "near_vs_far"].mean() - th[test_cats == "far_vs_near"].mean()), 5),
                "test_arn_vs_base": I156._paired_boot_diff_ci(th, base_ev["test_h"], I157._det_seed(f"157|{tag}|tst|b")),
                "test_arn_fvf_vs_base": I156._paired_boot_diff_ci(th[test_cats == "far_vs_far"], base_ev["test_h"][test_cats == "far_vs_far"], I157._det_seed(f"157|{tag}|fvf|b")),
                "test_arn_fvn_vs_base": I156._paired_boot_diff_ci(th[test_cats == "far_vs_near"], base_ev["test_h"][test_cats == "far_vs_near"], I157._det_seed(f"157|{tag}|fvn|b")),
                "storyanalogy_acc": round(float(sah.mean()), 5),
                "storyanalogy_vs_base": I156._paired_boot_diff_ci(sah, base_ev["sa_h"], I157._det_seed(f"157|{tag}|sa|b")),
                "item108d_all_acc": round(float(h108.mean()), 5),
                "item108d_all_vs_base": I156._paired_boot_diff_ci(h108, base_ev["h108"], I157._det_seed(f"157|{tag}|108a|b")),
                "item108d_adv_acc": round(float(h108[is_adv_108d].mean()), 5),
                "item108d_adv_vs_base": I156._paired_boot_diff_ci(h108[is_adv_108d], base_ev["h108"][is_adv_108d], I157._det_seed(f"157|{tag}|108v|b")),
                "nll_delta_vs_base": {k: round(float(ev[k]["nll_cv2"] - base_ev[k]["nll_cv2"]), 5) for k in ("wm", "fl", "bn")},
                "section_D_arn_actual_vs_order_avg": I157._summarize_section_D_157(raw_evs, test_cats),
                "content_answered_refB": I157._summarize_content_answered_157(raw_evs, base_ev, test_cats, tag),
            }
            if sh_ev is not None:
                out["test_arn_vs_shuf"] = I156._paired_boot_diff_ci(th, sh_ev["test_h"], I157._det_seed(f"157|{tag}|tst|s"))
                out["test_arn_fvf_vs_shuf"] = I156._paired_boot_diff_ci(th[test_cats == "far_vs_far"], sh_ev["test_h"][test_cats == "far_vs_far"], I157._det_seed(f"157|{tag}|fvf|s"))
                out["test_arn_fvn_vs_shuf"] = I156._paired_boot_diff_ci(th[test_cats == "far_vs_near"], sh_ev["test_h"][test_cats == "far_vs_near"], I157._det_seed(f"157|{tag}|fvn|s"))
                out["storyanalogy_vs_shuf"] = I156._paired_boot_diff_ci(sah, sh_ev["sa_h"], I157._det_seed(f"157|{tag}|sa|s"))
                out["item108d_all_vs_shuf"] = I156._paired_boot_diff_ci(h108, sh_ev["h108"], I157._det_seed(f"157|{tag}|108a|s"))
                out["item108d_adv_vs_shuf"] = I156._paired_boot_diff_ci(h108[is_adv_108d], sh_ev["h108"][is_adv_108d], I157._det_seed(f"157|{tag}|108v|s"))
                arn_ok = out["test_arn_vs_base"]["sig_gt_0"] and out["test_arn_vs_shuf"]["sig_gt_0"]
                sa_ok = out["storyanalogy_vs_base"]["sig_gt_0"] and out["storyanalogy_vs_shuf"]["sig_gt_0"]
                f108_ok = (out["item108d_all_vs_base"]["sig_gt_0"] and out["item108d_all_vs_shuf"]["sig_gt_0"]) or (
                    out["item108d_adv_vs_base"]["sig_gt_0"] and out["item108d_adv_vs_shuf"]["sig_gt_0"]
                )
                out["reading_step3"] = "skill transferred" if (arn_ok and (sa_ok or f108_ok)) else ("items memorised" if (out["fit_arn_vs_base"]["sig_gt_0"] and not arn_ok) else "no transfer shown")
            return out

        m_r, m_s = _mean_ev(real_evs), _mean_ev(shuf_evs)
        sr = _sum_arm(m_r, m_s, "3b_real_01e04cfa", real_evs)
        ss = _sum_arm(m_s, None, "3b_shuf_01e04cfa", shuf_evs)
        sr["fro_seed_t"] = SBC._seed_t_ci([d["fro"] for d in real_dgs])
        sr["kl_on_seed_t"] = SBC._seed_t_ci([d["kl_on"] for d in real_dgs])
        ss["fro_seed_t"] = SBC._seed_t_ci([d["fro"] for d in shuf_dgs])
        ss["kl_on_seed_t"] = SBC._seed_t_ci([d["kl_on"] for d in shuf_dgs])
        rep157["part_3b_targeted_training_pre_fallback_50cecb64"] = {
            "real_donor": rep157["part_3b_targeted_training"]["real_donor"],
            "shuffled_donor": rep157["part_3b_targeted_training"]["shuffled_donor"],
        }
        rep157["part_3b_targeted_training"]["real_donor"] = sr
        rep157["part_3b_targeted_training"]["shuffled_donor"] = ss
        retrained_real = True

    prov = build_adapter_provenance(retrained_real, retrained_real)
    rep157["parity_check_50cecb64_vs_01e04cfa"] = parity
    rep157["adapter_script_provenance"] = prov
    args.item157_report_json.write_text(json.dumps(rep157, indent=2) + "\n", encoding="utf-8")

    out_rep = {
        "status": "COMPLETE",
        "item": "Item 157 Part 3b Parity Check (Referee Note 2026-12-01 15:05 PT Point 1) — 50cecb64 vs 01e04cfa on shuffled_donor s101",
        "old_script_sha256": SHA_OLD_50CECB64,
        "new_script_sha256": SHA_NEW_01E04CFA,
        "parity_script_sha256": _sha256_file(Path(__file__)),
        "saved_50cecb64_adapter": old_shuf_path.name,
        "retrained_01e04cfa_adapter": new_shuf_path.name,
        "parity_check": parity,
        "fallback_retrained_real_donor_01e04cfa": retrained_real,
        "adapter_script_provenance": prov,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(out_rep, indent=2) + "\n", encoding="utf-8")
    print(f"[ITEM157_PARITY] ALL_DONE pass={parity['parity_gate_passed']} fallback={retrained_real} elapsed_s={out_rep['elapsed_sec']}", flush=True)


if __name__ == "__main__":
    main()
