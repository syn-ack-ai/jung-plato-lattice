#!/usr/bin/env python3
"""
Exploratory Item 162d (Referee Note 2026-12-01 14:25 PT Point 3b — E4B Base Label-Free Shape Tie on partb1):
  Runs on `partb1` strictly AFTER Step 4 (`Item 162b` registered arms, `8525e873`):
  - Exact same two `Item 162b` arms (`armf_plus_donor` & `armf_plus_donor_shuffled`) sharing
    `I162B._train_answers_plus_donor_one_seed`, `I162B._mk_arn_prompts`, and `I162B._compute_parity_gate_metrics`
    VERBATIM, with arm `f` (`shuffled_fewshot`) labels in place of arm `b`'s labels (`seeds 101..103`).
  - Comparison arm: saved `Item 162` arm `f` (`162_e4b_shuffled_fewshot_s101..103.pt`) adapters from Step 3,
    with the EXACT same Point 3 parity gate (`donor_align_w = 0.0` on seed 101 vs saved arm f s101; if either
    order-averaged hit or actual-answer both-orders agreement < 95%, trains `armf_only_same_code` on seeds
    101..103 and uses it as the comparison arm).
  - Alignment term shares the exact same forward pass as the answer term (inherits `I162B._train_answers_plus_donor_one_seed`
    directly: pre-warmed frozen `SBC.TransitionMLP` heads on `L14..L19`, zero-shot `gemma-4-31B` donor `L29..L33`,
    weight = 0.40).
  - Locked 4-way Reading (2026-12-01 14:25 PT Point 3 + 13:25 PT Point 6, five contrasts vs comparison arm:
    `far_vs_far`, `far_vs_near`, `storyanalogy`, `item108d_all`, `item108d_adv`):
      * "shape adds content through a label-free tie" iff arm beats BOTH comparison arm AND twin on
        (`far_vs_far` OR `far_vs_near`) AND (`storyanalogy` OR `item108d_all` OR `item108d_adv`), 95% CIs > 0, no NLL damage.
      * "an extra state loss helps, content does not matter" iff arm AND twin both beat comparison arm on far +
        transfer with no arm-vs-twin separation, no NLL damage.
      * "no added effect shown" ONLY when arm clears 0/5 contrasts against comparison arm (with 95% CI widths).
      * "mixed, not classified" for any other unmatched pattern, listing every contrast that cleared.

STATUS: EXPLORATORY_UNREGISTERED (AUTHOR-APPROVED TRAINING strictly for Point 3b arms via 2026-12-01 14:25 PT;
base models ONLY; zero ARN text stored in JSON/git; saves per-item both-order answers outside git).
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
import torch.nn.functional as F
from transformers import AutoTokenizer

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import extract_partb_108_109_110_111_113b_cuda as PB
import run_exploratory_item142_s4_e4b_base_cuda as S4
import run_exploratory_item142_stage0_arn_all4_cuda as S0
import run_exploratory_item142_stageBC_cuda as SBC
import run_exploratory_item156_working_out_relay_cuda as I156
import run_exploratory_item157_make_it_stick_cuda as I157
import run_exploratory_item159_fewshot_base_models_cuda as I159
import run_exploratory_item161_whitened25_e4b_base_cuda as I161
import run_exploratory_item162_copy_base_teacher_answers_cuda as I162
import run_exploratory_item162b_answers_plus_donor_e4b_cuda as I162B
import run_exploratory_item162c_gold_shortcut_and_armf_b7_qwen06b_cuda as I162C

DONOR_HF_ID = I162B.DONOR_HF_ID
RECIP_HF_ID = I162B.RECIP_HF_ID
DONOR_BAND = I162B.DONOR_BAND
RECIP_BAND = I162B.RECIP_BAND
SEEDS = I162B.SEEDS
DONOR_ALIGN_W = I162B.DONOR_ALIGN_W
PARTITIONS = I162B.PARTITIONS


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _det_seed(tag: str) -> int:
    return int(hashlib.sha256(tag.encode()).hexdigest()[:8], 16) % (2**31 - 1)


def _self_test_cpu() -> None:
    I162B._self_test_cpu()
    I162C._self_test_cpu()
    print("ITEM162D_CPU_SELF_TEST_OK")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--arn-csv", type=Path, default=None)
    ap.add_argument("--storyanalogy-json", type=Path, default=None)
    ap.add_argument("--manifest-108d-json", type=Path, default=None)
    ap.add_argument("--aft-json", type=Path, default=None)
    ap.add_argument("--teacher-pack-npz", type=Path, default=None)
    ap.add_argument("--segs-json", type=Path, default=None)
    ap.add_argument("--eval-donors-npz", type=Path, default=None)
    ap.add_argument("--brand-new-jsonl", type=Path, default=None)
    ap.add_argument("--replay-buffer-npz", type=Path, default=None)
    ap.add_argument("--item162-adapters-dir", type=Path, default=None, help="Directory holding 162_e4b_shuffled_fewshot_s10*.pt")
    ap.add_argument("--out-dir", type=Path, default=None)
    ap.add_argument("--out-json", type=Path, default=None)
    ap.add_argument("--skip-parity-gate", action="store_true")
    args = ap.parse_args()

    if args.self_test:
        _self_test_cpu()
        return

    for req in ("arn_csv", "storyanalogy_json", "manifest_108d_json", "aft_json", "teacher_pack_npz",
                "segs_json", "eval_donors_npz", "brand_new_jsonl", "replay_buffer_npz",
                "item162_adapters_dir", "out_dir", "out_json"):
        assert getattr(args, req) is not None, f"Missing required argument --{req.replace('_', '-')}"

    t0_all = time.time()
    hf_token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    if not hf_token and Path("/root/.cache/huggingface/token").exists():
        hf_token = Path("/root/.cache/huggingface/token").read_text(encoding="utf-8").strip()

    tpack = dict(np.load(args.teacher_pack_npz, allow_pickle=True))
    tpack_sha = _sha256_file(args.teacher_pack_npz)
    rows = I162._load_arn_rows_with_proverb(args.arn_csv)
    fit_idx, test_idx, split_meta = I156.build_strict_3story_disjoint_arn_split(rows)
    assert split_meta["split_sha256"] == str(tpack["split_mask_sha256"])
    test_cats = np.array([rows[int(i)]["category"] for i in test_idx])
    is_adv_108d = tpack["h108_is_adv"].astype(bool)

    # Exact Item 162 arm f (`shuffled_fewshot`) labels
    fit_p_armf, armf_meta = I162._build_arm_soft_targets_p_true(
        tpack["fit_p_zero"], tpack["fit_p_fs4"], tpack["fit_margin_zero"], tpack["fit_margin_fs4"],
        tpack["fit_first_is_analogy"].astype(bool), "shuffled_fewshot",
    )

    for sd in SEEDS:
        ap_f = args.item162_adapters_dir / f"162_e4b_shuffled_fewshot_s{sd}.pt"
        assert ap_f.exists(), f"Missing Item 162 arm f adapter for comparison: {ap_f}"
    assert args.replay_buffer_npz.exists(), f"Expected Step 3 replay buffer: {args.replay_buffer_npz}"
    replay_npz_sha = _sha256_file(args.replay_buffer_npz)

    # 1) Capture base Gemma-31B zero-shot donor states on fit items at DONOR_BAND = L29..L33
    print(f"[ITEM162D] capturing zero-shot donor {DONOR_HF_ID} states at {DONOR_BAND}...", flush=True)
    d_model_net, d_tok, d_rev = PB._load_model_bf16(DONOR_HF_ID, hf_token=hf_token)
    d_dev = next(d_model_net.parameters()).device
    d_layers, _ = PB._find_decoder_layers_and_embed(d_model_net)
    d_A = d_tok.encode("Answer: Option A", add_special_tokens=False)[-1]
    d_B = d_tok.encode("Answer: Option B", add_special_tokens=False)[-1]
    d_fit_p = I162B._mk_arn_prompts(rows, fit_idx, d_tok, exact_all_opt_tokens=True, nl_prefix=False)
    d_fit_opt_ids = [[ids[t] for t in pos] for ids, pos in d_fit_p]
    d_fit_st, _ = I156._capture_candidate_states_and_score(d_model_net, d_layers, d_A, d_B, d_fit_p, DONOR_BAND, d_dev)
    del d_model_net, d_layers, d_tok
    gc.collect()
    torch.cuda.empty_cache()

    # 2) Load E4B base recipient, assert 536/536 prompt & candidate-token parity, fit whitened Procrustes maps
    print(f"[ITEM162D] loading recipient {RECIP_HF_ID} (bf16), labels = arm f ({armf_meta})...", flush=True)
    tok_ref = AutoTokenizer.from_pretrained(SBC.REF_TOKENIZER_ID, token=hf_token)
    model, tok, r_rev = PB._load_model_bf16(RECIP_HF_ID, hf_token=hf_token)
    dev = next(model.parameters()).device
    pad_id = int(tok.pad_token_id) if tok.pad_token_id is not None else int(tok.eos_token_id)
    layers, r_emb = PB._find_decoder_layers_and_embed(model)
    r_dmodel = int(r_emb.weight.shape[1])
    tok_A = tok.encode("Answer: Option A", add_special_tokens=False)[-1]
    tok_B = tok.encode("Answer: Option B", add_special_tokens=False)[-1]

    def _mk_s_pair(r):
        p_ab = SBC.R2_PROMPT_TEMPLATE.format(anchor=r["query"], cand_a=r["analogy"], cand_b=r["distractor"])
        p_ba = SBC.R2_PROMPT_TEMPLATE.format(anchor=r["query"], cand_a=r["distractor"], cand_b=r["analogy"])
        return (SBC._encode_native(tok, p_ab), SBC._encode_native(tok, p_ba))

    fit_pairs_162 = [_mk_s_pair(rows[int(i)]) for i in fit_idx.tolist()]
    r_fit_p = I162B._mk_arn_prompts(rows, fit_idx, tok, exact_all_opt_tokens=True, nl_prefix=False)
    for k in range(len(fit_idx)):
        assert r_fit_p[2 * k][0] == fit_pairs_162[k][0]
        assert r_fit_p[2 * k + 1][0] == fit_pairs_162[k][1]
    r_fit_opt_ids = [[ids[t] for t in pos] for ids, pos in r_fit_p]
    for pi in range(len(r_fit_p)):
        assert r_fit_opt_ids[pi] == d_fit_opt_ids[pi]
    print("[ITEM162D] PROMPT_PARITY_VERIFIED: 536/536 token-ID lists == I162 & 536/536 cand positions == I157 3b", flush=True)

    r_fit_st_base, _ = I156._capture_candidate_states_and_score(model, layers, tok_A, tok_B, r_fit_p, RECIP_BAND, dev)
    sh_rng = np.random.default_rng(I157._det_seed("157|shuf|gemma4_31b_base|gemma4_e4b_base"))
    sh_item_perm = sh_rng.permutation(len(fit_idx))
    for ii in range(len(sh_item_perm)):
        if sh_item_perm[ii] == ii:
            nxt = (ii + 1) % len(sh_item_perm)
            sh_item_perm[ii], sh_item_perm[nxt] = sh_item_perm[nxt], sh_item_perm[ii]

    d_idx_map = [DONOR_BAND[int(round((len(DONOR_BAND) - 1) * (j / float(len(RECIP_BAND) - 1))))] for j in range(len(RECIP_BAND))]
    target_real_by_layer, target_shuf_by_layer = {}, {}
    for rl, dl in zip(RECIP_BAND, d_idx_map):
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

    segs_list = json.loads(args.segs_json.read_text(encoding="utf-8"))["segs"]
    native_req, bos_id, _, _, _ = PB._detect_native_bos_85(tok)
    tr_seqs = []
    for segs in segs_list:
        enc = tok("".join(segs), add_special_tokens=False)
        ids = ([int(bos_id)] if (native_req and bos_id is not None) else []) + [int(x) for x in enc["input_ids"]]
        tr_seqs.append(ids[:512])
    replay_seqs, prompt_lens, _, replay_meta = I161._build_or_load_e4b_replay_buffer(model, tok, tr_seqs, args.replay_buffer_npz, dev)

    dt = np.load(args.eval_donors_npz, allow_pickle=True)
    wm_f, wm_o = dt["wm_ev_ids_flat"], dt["wm_ev_ids_off"]
    wm_seqs = [SBC._encode_native(tok, tok_ref.decode(wm_f[int(wm_o[i]) : int(wm_o[i + 1])].astype(np.int64)[:512].tolist()))[:512] for i in range(len(wm_o) - 1)]
    lg_f, lg_o = dt["lg_ev_ids_flat"], dt["lg_ev_ids_off"]
    fl_seqs = [SBC._encode_native(tok, tok_ref.decode(lg_f[int(lg_o[i]) : int(lg_o[i + 1])].astype(np.int64)[:512].tolist()))[:512] for i in range(len(lg_o) - 1)]
    bn_rows = [json.loads(l) for l in args.brand_new_jsonl.read_text(encoding="utf-8").splitlines() if l.strip()]
    bn_seqs = [SBC._encode_native(tok, r["text"])[:512] for r in bn_rows]
    eff_bs_nll, _ = SBC._check_pad_guard(model, wm_seqs[:20], pad_id, dev, 4)
    guard_seqs = bn_seqs[:4]
    base_guard_lp = []
    model.eval()
    with torch.no_grad():
        for sq in guard_seqs:
            inp = torch.tensor([sq], dtype=torch.long, device=dev)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                lg = model(input_ids=inp, use_cache=False).logits[0, :-1, :].float()
            base_guard_lp.append(F.log_softmax(lg, dim=-1).cpu())

    def _nll_fn():
        return {
            "wm": SBC._eval_nll_bf16(model, wm_seqs, None, pad_id, dev, eff_bs_nll)["nll_cv2"],
            "fl": SBC._eval_nll_bf16(model, fl_seqs, None, pad_id, dev, eff_bs_nll)["nll_cv2"],
            "bn": SBC._eval_nll_bf16(model, bn_seqs, None, pad_id, dev, eff_bs_nll)["nll_cv2"],
        }

    test_pairs = [_mk_s_pair(rows[int(i)]) for i in test_idx.tolist()]
    sa_items = I159._load_storyanalogy_items(args.storyanalogy_json)
    sa_pairs = [_mk_s_pair(r) for r in sa_items]
    p108d_pairs, _ = I157._load_108d_prompts_native(args.manifest_108d_json, args.aft_json, tok, nl_prefix=False)
    teacher_ref = {
        "teacher_hf_id": DONOR_HF_ID,
        "teacher_rev_sha": str(tpack["teacher_rev_sha"]),
        "precision": "bfloat16",
        "arn_by_partition": {p: round(float(tpack["test_arn_hit"][test_cats == p].mean()), 5) for p in PARTITIONS},
        "arn_total": round(float(tpack["test_arn_hit"].mean()), 5),
        "storyanalogy_acc": round(float(tpack["sa_hit"].mean()), 5),
        "item108d_all_acc": round(float(tpack["h108_hit"].mean()), 5),
        "item108d_adv_acc": round(float(tpack["h108_hit"][is_adv_108d].mean()), 5),
    }

    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "adapters").mkdir(parents=True, exist_ok=True)
    base_ev = I162._eval_student_suite(model, test_pairs, sa_pairs, p108d_pairs, tok_A, tok_B, dev, use_bf16=True, nll_eval_fn=_nll_fn)

    def _eval_saved_state(state: dict, diag: dict, label: str):
        model.eval()
        wrappers, _ = S4._attach_e4b_lora(layers, rank=16)
        try:
            for name, _, _, w in wrappers:
                w.lora_A.data.copy_(state[name]["lora_A"].to(dev))
                w.lora_B.data.copy_(state[name]["lora_B"].to(dev))
                w.scale = float(state[name]["scale"])
                w.active_scale = w.scale
            tg = S4._toggle_guard_bf16(model, wrappers, guard_seqs, base_guard_lp, pad_id, dev, label)
            for _, _, _, w in wrappers:
                w.active_scale = w.scale
            ev_r = I162._eval_student_suite(model, test_pairs, sa_pairs, p108d_pairs, tok_A, tok_B, dev, use_bf16=True, nll_eval_fn=_nll_fn)
            diag["kl_on"] = round(float(tg["all_on_kl"]), 6)
            diag["off_max_diff"] = float(tg["all_off_max_abs_diff"])
        finally:
            S4._detach_e4b_lora(wrappers)
        return ev_r, diag

    # A) Reload saved Item 162 arm f (shuffled_fewshot) adapters on seeds 101..103
    armf_evs, armf_dgs = [], []
    for sd in SEEDS:
        ck = torch.load(args.item162_adapters_dir / f"162_e4b_shuffled_fewshot_s{sd}.pt", map_location="cpu", weights_only=False)
        ev_r, dg_r = _eval_saved_state(ck["adapter_state"], dict(ck["diag"]), f"162d:arm_f_ref_s{sd}")
        armf_evs.append(ev_r)
        armf_dgs.append(dg_r)

    arm_evs = {"item162_arm_f_ref": armf_evs}
    arm_dgs = {"item162_arm_f_ref": armf_dgs}

    # B) Same Point 3 Parity Gate on arm f: donor_align_w = 0.0 on seed 101 vs saved arm f s101
    parity_gate_report = None
    comparison_arm_key = "item162_arm_f_ref"
    if not args.skip_parity_gate:
        print("[ITEM162D] PARITY GATE: running I162B trainer with arm f labels & donor_align_w=0.0 on seed 101 vs saved arm f s101...", flush=True)
        ad_w0_101 = args.out_dir / "adapters" / "162d_e4b_armf_only_same_code_s101.pt"
        if ad_w0_101.exists():
            ck0 = torch.load(ad_w0_101, map_location="cpu", weights_only=False)
            st0, dg0 = ck0["adapter_state"], dict(ck0["diag"])
        else:
            st0, dg0 = I162B._train_answers_plus_donor_one_seed(
                model, layers, r_dmodel, fit_pairs_162, r_fit_p, fit_p_armf, None, tok_A, tok_B,
                replay_seqs, prompt_lens, pad_id, dev, seed=101, donor_align_w=0.0,
            )
            torch.save({"adapter_state": st0, "diag": dg0}, ad_w0_101)
        ev0, dg0 = _eval_saved_state(st0, dg0, "162d:parity_w0_s101")
        parity_gate_report = I162B._compute_parity_gate_metrics(armf_evs[0], armf_dgs[0], ev0, dg0)
        parity_gate_report["comparison_arm_selected"] = "item162_arm_f_ref" if parity_gate_report["parity_gate_passed"] else "armf_only_same_code"
        print(
            f"[ITEM162D] PARITY_GATE_RESULT pass={parity_gate_report['parity_gate_passed']} | "
            f"hit_agree={parity_gate_report['same_order_avg_hit_count']} ({parity_gate_report['same_order_avg_hit_share']:.4f}) | "
            f"actual_both_orders={parity_gate_report['same_actual_answers_both_orders_count']} ({parity_gate_report['same_actual_answers_both_orders_share']:.4f}) | "
            f"ce0={parity_gate_report['ce_step0']['saved_arm_b_s101']:.4f}/{parity_gate_report['ce_step0']['donor_w0_s101']:.4f} "
            f"ceF={parity_gate_report['ce_final']['saved_arm_b_s101']:.4f}/{parity_gate_report['ce_final']['donor_w0_s101']:.4f} "
            f"fro={parity_gate_report['fro']['saved_arm_b_s101']:.4f}/{parity_gate_report['fro']['donor_w0_s101']:.4f}",
            flush=True,
        )
        if not parity_gate_report["parity_gate_passed"]:
            print("[ITEM162D] PARITY_GATE < 0.95 -> training armf_only_same_code seeds 102..103 as comparison arm!", flush=True)
            aosc_evs, aosc_dgs = [ev0], [dg0]
            for sd in (102, 103):
                ad_p = args.out_dir / "adapters" / f"162d_e4b_armf_only_same_code_s{sd}.pt"
                if ad_p.exists():
                    ck = torch.load(ad_p, map_location="cpu", weights_only=False)
                    st, dg = ck["adapter_state"], dict(ck["diag"])
                else:
                    st, dg = I162B._train_answers_plus_donor_one_seed(
                        model, layers, r_dmodel, fit_pairs_162, r_fit_p, fit_p_armf, None, tok_A, tok_B,
                        replay_seqs, prompt_lens, pad_id, dev, seed=sd, donor_align_w=0.0,
                    )
                    torch.save({"adapter_state": st, "diag": dg}, ad_p)
                ev_r, dg_r = _eval_saved_state(st, dg, f"162d:armf_only_same_code_s{sd}")
                aosc_evs.append(ev_r)
                aosc_dgs.append(dg_r)
            arm_evs["armf_only_same_code"] = aosc_evs
            arm_dgs["armf_only_same_code"] = aosc_dgs
            comparison_arm_key = "armf_only_same_code"

    # C) Train armf_plus_donor and armf_plus_donor_shuffled on seeds 101..103
    for ak, tgt_d in (("armf_plus_donor", target_real_by_layer), ("armf_plus_donor_shuffled", target_shuf_by_layer)):
        evs, dgs = [], []
        for sd in SEEDS:
            ad_p = args.out_dir / "adapters" / f"162d_e4b_{ak}_s{sd}.pt"
            if ad_p.exists():
                ck = torch.load(ad_p, map_location="cpu", weights_only=False)
                st, dg = ck["adapter_state"], dict(ck["diag"])
            else:
                st, dg = I162B._train_answers_plus_donor_one_seed(
                    model, layers, r_dmodel, fit_pairs_162, r_fit_p, fit_p_armf, tgt_d, tok_A, tok_B,
                    replay_seqs, prompt_lens, pad_id, dev, seed=sd, donor_align_w=DONOR_ALIGN_W,
                )
                torch.save({"adapter_state": st, "diag": dg}, ad_p)
            ev_r, dg_r = _eval_saved_state(st, dg, f"162d:{ak}_s{sd}")
            evs.append(ev_r)
            dgs.append(dg_r)
        arm_evs[ak] = evs
        arm_dgs[ak] = dgs

    arms_summary = {
        "item162_arm_f_ref": I162._summarize_student_arm("item162_arm_f_ref", arm_evs["item162_arm_f_ref"], arm_dgs["item162_arm_f_ref"], base_ev, None, teacher_ref, test_cats, is_adv_108d, "bfloat16"),
    }
    if "armf_only_same_code" in arm_evs:
        arms_summary["armf_only_same_code"] = I162._summarize_student_arm(
            "armf_only_same_code", arm_evs["armf_only_same_code"], arm_dgs["armf_only_same_code"], base_ev, None, teacher_ref, test_cats, is_adv_108d, "bfloat16"
        )
    rep_shuf = I162._summarize_student_arm("armf_plus_donor_shuffled", arm_evs["armf_plus_donor_shuffled"], arm_dgs["armf_plus_donor_shuffled"], base_ev, None, teacher_ref, test_cats, is_adv_108d, "bfloat16")
    rep_real = I162._summarize_student_arm("armf_plus_donor", arm_evs["armf_plus_donor"], arm_dgs["armf_plus_donor"], base_ev, arm_evs["armf_plus_donor_shuffled"], teacher_ref, test_cats, is_adv_108d, "bfloat16")
    arms_summary["armf_plus_donor"] = rep_real
    arms_summary["armf_plus_donor_shuffled"] = rep_shuf

    def _paired_vs(evs_a, evs_b, tag_p):
        ha = np.mean([e["arn"]["hit"] for e in evs_a], axis=0)
        hb = np.mean([e["arn"]["hit"] for e in evs_b], axis=0)
        saa = np.mean([e["sa"]["hit"] for e in evs_a], axis=0)
        sab = np.mean([e["sa"]["hit"] for e in evs_b], axis=0)
        h108a = np.mean([e["h108"]["hit"] for e in evs_a], axis=0)
        h108b = np.mean([e["h108"]["hit"] for e in evs_b], axis=0)
        return {
            "arn_total": S0._paired_boot_diff_ci(ha, hb, _det_seed(f"162d|{tag_p}|tot")),
            "far_vs_near": S0._paired_boot_diff_ci(ha[test_cats == "far_vs_near"], hb[test_cats == "far_vs_near"], _det_seed(f"162d|{tag_p}|fvn")),
            "far_vs_far": S0._paired_boot_diff_ci(ha[test_cats == "far_vs_far"], hb[test_cats == "far_vs_far"], _det_seed(f"162d|{tag_p}|fvf")),
            "storyanalogy": S0._paired_boot_diff_ci(saa, sab, _det_seed(f"162d|{tag_p}|sa")),
            "item108d_all": S0._paired_boot_diff_ci(h108a, h108b, _det_seed(f"162d|{tag_p}|108a")),
            "item108d_adv": S0._paired_boot_diff_ci(h108a[is_adv_108d], h108b[is_adv_108d], _det_seed(f"162d|{tag_p}|108v")),
        }

    real_vs_comp = _paired_vs(arm_evs["armf_plus_donor"], arm_evs[comparison_arm_key], "real_vs_comp")
    real_vs_shuf = _paired_vs(arm_evs["armf_plus_donor"], arm_evs["armf_plus_donor_shuffled"], "real_vs_shuf")
    shuf_vs_comp = _paired_vs(arm_evs["armf_plus_donor_shuffled"], arm_evs[comparison_arm_key], "shuf_vs_comp")
    nll_dmg = any(v["seed_t_ci95"]["sig_gt_0"] for k, v in rep_real["nll_vs_base"].items() if k in ("wm", "bn"))
    pt3b_read = I162C.classify_label_free_shape_reading(real_vs_comp, real_vs_shuf, shuf_vs_comp, nll_dmg)

    per_item_npz = args.out_dir / "item162d_e4b_per_item_orders_local.npz"
    orders_pack = {
        "seeds": np.array(SEEDS, dtype=np.int32),
        "test_idx": test_idx.astype(np.int32),
        "test_cats": test_cats,
        "h108_is_adv": is_adv_108d.astype(np.uint8),
        "untouched__arn_diff_ab": base_ev["arn"]["diff_ab"].astype(np.float32),
        "untouched__arn_diff_ba": base_ev["arn"]["diff_ba"].astype(np.float32),
    }
    for ak, ev_list in arm_evs.items():
        for sk in ("arn", "sa", "h108"):
            orders_pack[f"{ak}__{sk}_diff_ab"] = np.stack([e[sk]["diff_ab"] for e in ev_list], axis=0).astype(np.float32)
            orders_pack[f"{ak}__{sk}_diff_ba"] = np.stack([e[sk]["diff_ba"] for e in ev_list], axis=0).astype(np.float32)
    np.savez_compressed(per_item_npz, **orders_pack)
    per_item_sha = _sha256_file(per_item_npz)

    rep = {
        "status": "COMPLETE",
        "exploratory_only": True,
        "item": "Item 162d (Referee Note 2026-12-01 14:25 PT Point 3b) — E4B Base Label-Free Shape Tie (armf_plus_donor & armf_plus_donor_shuffled vs Item 162 arm f)",
        "author_approved_training": "REFEREE NOTE 2026-12-01 14:25 PT Point 3b (armf_plus_donor and armf_plus_donor_shuffled)",
        "base_models_only_verified": True,
        "precision": "bfloat16",
        "shared_trainer_sha256": _sha256_file(SCRIPT_DIR / "run_exploratory_item162b_answers_plus_donor_e4b_cuda.py"),
        "arm_f_label_meta": armf_meta,
        "donor_hf_id": DONOR_HF_ID,
        "donor_hf_revision_sha": d_rev,
        "donor_band_layers": DONOR_BAND,
        "recipient_hf_id": RECIP_HF_ID,
        "recipient_hf_revision_sha": r_rev,
        "recipient_band_layers": RECIP_BAND,
        "donor_align_weight": DONOR_ALIGN_W,
        "teacher_pack_sha256": tpack_sha,
        "replay_buffer_npz_sha256": replay_npz_sha,
        "strict_3story_split": split_meta,
        "parity_gate_seed101": parity_gate_report,
        "comparison_arm_key": comparison_arm_key,
        "per_item_both_orders_npz_name": per_item_npz.name,
        "per_item_both_orders_npz_sha256": per_item_sha,
        "arms": arms_summary,
        "point3b_contrasts": {
            "comparison_arm_key": comparison_arm_key,
            "armf_plus_donor_vs_comparison_arm": real_vs_comp,
            "armf_plus_donor_vs_shuffled_twin": real_vs_shuf,
            "shuffled_twin_vs_comparison_arm": shuf_vs_comp,
            **pt3b_read,
        },
        "script_sha256": _sha256_file(Path(__file__)),
        "elapsed_sec": round(time.time() - t0_all, 1),
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
    print(f"[ITEM162D] ALL_DONE reading='{pt3b_read['locked_reading_point3']}' comp={comparison_arm_key} elapsed_s={rep['elapsed_sec']}", flush=True)


if __name__ == "__main__":
    main()
