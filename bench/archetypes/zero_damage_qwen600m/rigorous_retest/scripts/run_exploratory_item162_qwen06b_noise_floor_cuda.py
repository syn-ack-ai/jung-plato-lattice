#!/usr/bin/env python3
"""
Exploratory Item 162 Qwen3-0.6B-Base Noise Floor (Referee Note 2026-12-01 16:50 PT Point 4).

Retrains Item 162 arm f (`shuffled_fewshot`) seed 101 on `Qwen/Qwen3-0.6B-Base` (`fp32`, `\n` prefix)
under the EXACT `I162._train_copy_one_seed` code path into a SEPARATE adapter file
(`162_qwen06b_shuffled_fewshot_s101_noise_floor_run2.pt`, never overwriting the saved run-1 file),
and compares run 1 vs run 2 on the 596 ARN test items (1,192 prompts) with full toggle guards:
  - order-averaged hit agreement (`/596`)
  - actual-answers both-orders agreement (`/596`)
  - per-prompt agreement (`/1192`)
  - median / mean / max absolute difference in per-prompt logit margin across 1,192 prompts
  - Frobenius LoRA norms, `kl_on`, and max absolute LoRA weight difference
Prints the exact `PARITY_RESULT(run1_vs_run2)` line so Item 162 and Item 162c results can be read
against the measured `0.6B` run-to-run noise floor.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import run_exploratory_item102_teacher_dose_grid_cuda as I102
import run_exploratory_item142_stageBC_cuda as SBC
import run_exploratory_item148b_replay_kl_base_cuda as I148B
import run_exploratory_item156_working_out_relay_cuda as I156
import run_exploratory_item162_copy_base_teacher_answers_cuda as I162

PARITY_THRESHOLD = 0.95


def _sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def compute_noise_floor_metrics(
    ev1: dict,
    ev2: dict,
    fro1: float,
    fro2: float,
    kl1: float,
    kl2: float,
    max_w_diff: float,
) -> dict:
    """Compute Item 157/162-compatible noise-floor parity metrics on 596 items / 1,192 prompts."""
    hit1 = np.asarray(ev1["hit"], dtype=np.float64)
    hit2 = np.asarray(ev2["hit"], dtype=np.float64)
    ab1 = np.asarray(ev1["diff_ab"], dtype=np.float64)
    ba1 = np.asarray(ev1["diff_ba"], dtype=np.float64)
    ab2 = np.asarray(ev2["diff_ab"], dtype=np.float64)
    ba2 = np.asarray(ev2["diff_ba"], dtype=np.float64)
    n = int(len(hit1))
    assert n == len(hit2) == len(ab1) == len(ba1) == len(ab2) == len(ba2)

    same_hit = (hit1 == hit2)
    same_ab = ((ab1 > 0.0) == (ab2 > 0.0))
    same_ba = ((ba1 > 0.0) == (ba2 > 0.0))
    same_both = same_ab & same_ba

    hit_share = float(same_hit.mean())
    both_share = float(same_both.mean())
    n_prompt_agree = int(same_ab.sum() + same_ba.sum())
    prompt_share = float(n_prompt_agree / (2 * n))

    abs_diff_all = np.concatenate([np.abs(ab1 - ab2), np.abs(ba1 - ba2)])
    med_abs = float(np.median(abs_diff_all))
    mean_abs = float(np.mean(abs_diff_all))
    max_abs = float(np.max(abs_diff_all))

    passed = bool((hit_share >= PARITY_THRESHOLD) and (both_share >= PARITY_THRESHOLD))
    return {
        "n_test_items": n,
        "n_test_prompts": 2 * n,
        "same_order_avg_hit_count": f"{int(same_hit.sum())}/{n}",
        "same_order_avg_hit_share": round(hit_share, 5),
        "same_actual_answers_both_orders_count": f"{int(same_both.sum())}/{n}",
        "same_actual_answers_both_orders_share": round(both_share, 5),
        "same_actual_answers_per_prompt_count": f"{n_prompt_agree}/{2 * n}",
        "same_actual_answers_per_prompt_share": round(prompt_share, 5),
        "per_prompt_abs_margin_diff_median": round(med_abs, 6),
        "per_prompt_abs_margin_diff_mean": round(mean_abs, 6),
        "per_prompt_abs_margin_diff_max": round(max_abs, 6),
        "fro_run1": round(float(fro1), 5),
        "fro_run2": round(float(fro2), 5),
        "kl_on_run1": round(float(kl1), 6),
        "kl_on_run2": round(float(kl2), 6),
        "max_abs_lora_weight_diff": round(float(max_w_diff), 7),
        "parity_threshold": PARITY_THRESHOLD,
        "parity_gate_passed": passed,
    }


def _lora_fro(state: dict) -> float:
    return math.sqrt(
        sum(
            float((v["lora_B"].float() @ v["lora_A"].float()).pow(2).sum().item()) * (float(v["scale"]) ** 2)
            for v in state.values()
        )
    )


def _max_lora_w_diff(st1: dict, st2: dict) -> float:
    mx = 0.0
    for k in st1:
        dw1 = (st1[k]["lora_B"].float() @ st1[k]["lora_A"].float()) * float(st1[k]["scale"])
        dw2 = (st2[k]["lora_B"].float() @ st2[k]["lora_A"].float()) * float(st2[k]["scale"])
        mx = max(mx, float(torch.max(torch.abs(dw1 - dw2)).item()))
    return mx


def _self_test() -> None:
    rng = np.random.default_rng(16206)
    ab1 = rng.normal(0.0, 1.0, size=596)
    ba1 = rng.normal(0.0, 1.0, size=596)
    ev1 = {"diff_ab": ab1, "diff_ba": ba1, "hit": ((0.5 * (ab1 - ba1)) > 0.0).astype(np.float64)}
    m0 = compute_noise_floor_metrics(ev1, ev1, 0.72, 0.72, 0.0001, 0.0001, 0.0)
    assert m0["same_order_avg_hit_share"] == 1.0
    assert m0["same_actual_answers_per_prompt_share"] == 1.0
    assert m0["per_prompt_abs_margin_diff_median"] == 0.0
    assert m0["parity_gate_passed"] is True
    ab2 = ab1.copy()
    ab2[:40] = -ab2[:40]
    ev2 = {"diff_ab": ab2, "diff_ba": ba1, "hit": ((0.5 * (ab2 - ba1)) > 0.0).astype(np.float64)}
    m1 = compute_noise_floor_metrics(ev1, ev2, 0.72, 0.73, 0.0001, 0.00011, 0.002)
    assert m1["same_actual_answers_both_orders_share"] < 0.95
    assert m1["parity_gate_passed"] is False
    print("ITEM162_06B_NOISE_FLOOR_SELF_TEST_OK")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--arn-csv", type=Path, default=None)
    ap.add_argument("--teacher-pack-npz", type=Path, default=None)
    ap.add_argument("--item153-targets-npz", type=Path, default=None)
    ap.add_argument("--exp263-dir", type=Path, default=I102.EXP263_DIR)
    ap.add_argument("--replay-buffer-npz", type=Path, default=None)
    ap.add_argument("--saved-adapter-pt", type=Path, default=None)
    ap.add_argument("--run2-adapter-pt", type=Path, default=None)
    ap.add_argument("--out-json", type=Path, default=None)
    args = ap.parse_args()

    if args.self_test:
        _self_test()
        return

    global torch
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    t0 = time.time()
    assert args.arn_csv and args.teacher_pack_npz and args.replay_buffer_npz and args.saved_adapter_pt and args.run2_adapter_pt and args.out_json
    assert args.saved_adapter_pt.resolve() != args.run2_adapter_pt.resolve(), "Run-2 adapter must be a SEPARATE file!"
    assert args.saved_adapter_pt.exists(), f"Missing saved run-1 adapter: {args.saved_adapter_pt}"

    rows = I162._load_arn_rows_with_proverb(args.arn_csv)
    fit_idx, test_idx, split_meta = I156.build_strict_3story_disjoint_arn_split(rows)
    tpack = dict(np.load(args.teacher_pack_npz, allow_pickle=True))
    tpack_sha = _sha256_file(args.teacher_pack_npz)
    t153_npz = dict(np.load(args.item153_targets_npz, allow_pickle=True)) if args.item153_targets_npz is not None else None

    s1 = I102.s1
    tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B-Base")
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    tok_A = tok.encode(" A", add_special_tokens=False)[-1]
    tok_B = tok.encode(" B", add_special_tokens=False)[-1]
    model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3-0.6B-Base", dtype=torch.float32).to("cuda")
    model.eval()
    dev = next(model.parameters()).device
    rev_sha = str(getattr(model.config, "_commit_hash", "unknown"))
    layers = list(model.model.layers)

    # Exact Item 162 guard_tuple & replay buffer
    dt = np.load(args.exp263_dir / "cache/test_s_frozen_donors_22_30_50.npz", allow_pickle=True)
    d_m_eval = dict(np.load(args.exp263_dir / "cache/targets_myth_epic_31b_gpa_gcca.npz", allow_pickle=True))
    wm_f, wm_o = dt["wm_ev_ids_flat"], dt["wm_ev_ids_off"]
    wm380_seqs = [wm_f[int(wm_o[i]) : int(wm_o[i + 1])].astype(np.int64)[:512].tolist() for i in range(len(wm_o) - 1)]
    hm_f, hm_o = d_m_eval["ev_ids_flat"], d_m_eval["ev_ids_off"]
    hm_set = {tuple(hm_f[int(hm_o[i]) : int(hm_o[i + 1])].astype(np.int64)[:512].tolist()) for i in range(len(hm_o) - 1)}
    wm234_seqs = [s for s in wm380_seqs if tuple(s) in hm_set]
    guard_tuple = s1.capture_unwrapped_guard_logits(model, wm234_seqs, pad_id, dev)
    replay_seqs, prompt_lens, _, replay_meta = I148B._build_or_load_replay_buffer(model, tok, t153_npz, args.replay_buffer_npz, dev)

    def _mk_s_pair(r):
        p_ab = "\n" + SBC.R2_PROMPT_TEMPLATE.format(anchor=r["query"], cand_a=r["analogy"], cand_b=r["distractor"])
        p_ba = "\n" + SBC.R2_PROMPT_TEMPLATE.format(anchor=r["query"], cand_a=r["distractor"], cand_b=r["analogy"])
        return (SBC._encode_native(tok, p_ab), SBC._encode_native(tok, p_ba))

    fit_pairs = [_mk_s_pair(rows[int(i)]) for i in fit_idx.tolist()]
    test_pairs = [_mk_s_pair(rows[int(i)]) for i in test_idx.tolist()]

    pt_armf, armf_meta = I162._build_arm_soft_targets_p_true(
        tpack["fit_p_zero"], tpack["fit_p_fs4"], tpack["fit_margin_zero"], tpack["fit_margin_fs4"],
        tpack["fit_first_is_analogy"].astype(bool), "shuffled_fewshot",
    )

    # 1) Load saved run-1 adapter
    ck1 = torch.load(args.saved_adapter_pt, map_location="cpu", weights_only=False)
    st1, dg1 = ck1["adapter_state"], dict(ck1.get("diag", {}))

    # 2) Train run-2 adapter under EXACT I162._train_copy_one_seed into SEPARATE file
    st2, dg2 = I162._train_copy_one_seed(
        "qwen06b", model, layers, fit_pairs, pt_armf, tok_A, tok_B,
        replay_seqs, prompt_lens, pad_id, dev, seed=101, add_t1bw25=False, shuf_jpl=False, jpl_pack=None,
    )
    args.run2_adapter_pt.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"adapter_state": st2, "diag": dg2}, args.run2_adapter_pt)

    def _eval_state(state: dict, label: str):
        wrappers = s1.attach_lora_wrappers(model, rank=16)
        try:
            b_scales = s1.load_adapter_into_wrappers(wrappers, state, dev)
            tg = s1.verify_lora_toggle_guard(model, wrappers, b_scales, guard_tuple, dev, label=label)
            for wtag, _, _, _, w in wrappers:
                w.scale = b_scales[wtag]
                w.enabled = True
            ev = I162._score_pairs_exact_b1_with_orders(model, test_pairs, tok_A, tok_B, dev, use_bf16=False)
            kl_on = float(tg["all_on_kl_from_base"])
            off_diff = float(tg["all_off_max_abs_diff_vs_unwrapped_fp32"])
        finally:
            s1.detach_lora_wrappers(wrappers)
        return ev, kl_on, off_diff

    ev1, kl1, off1 = _eval_state(st1, "162_06b_nf:armf_s101_run1")
    ev2, kl2, off2 = _eval_state(st2, "162_06b_nf:armf_s101_run2")

    fro1, fro2 = _lora_fro(st1), _lora_fro(st2)
    max_w_diff = _max_lora_w_diff(st1, st2)
    nf = compute_noise_floor_metrics(ev1, ev2, fro1, fro2, kl1, kl2, max_w_diff)

    print(
        f"[ITEM162_06B_NOISE_FLOOR] PARITY_RESULT(run1_vs_run2) pass={nf['parity_gate_passed']} | "
        f"hit_agree={nf['same_order_avg_hit_count']} ({nf['same_order_avg_hit_share']:.4f}) | "
        f"actual_both_orders={nf['same_actual_answers_both_orders_count']} ({nf['same_actual_answers_both_orders_share']:.4f}) | "
        f"per_prompt={nf['same_actual_answers_per_prompt_count']} ({nf['same_actual_answers_per_prompt_share']:.4f}) | "
        f"med_abs_margin_diff={nf['per_prompt_abs_margin_diff_median']:.6f} | "
        f"fro={nf['fro_run1']:.5f}/{nf['fro_run2']:.5f} | kl_on={nf['kl_on_run1']:.6f}/{nf['kl_on_run2']:.6f} | "
        f"max_w_diff={nf['max_abs_lora_weight_diff']:.7f}",
        flush=True,
    )

    rep = {
        "status": "COMPLETE",
        "exploratory_only": True,
        "item": "Item 162 Qwen3-0.6B-Base Noise Floor (Referee Note 2026-12-01 16:50 PT Point 4) — arm f (shuffled_fewshot) s101 run1 vs run2",
        "model_hf_id": "Qwen/Qwen3-0.6B-Base",
        "model_hf_revision_sha": rev_sha,
        "precision": "float32",
        "newline_prefix": True,
        "arm": "shuffled_fewshot",
        "seed": 101,
        "arm_label_meta": armf_meta,
        "saved_run1_adapter_file": args.saved_adapter_pt.name,
        "saved_run1_adapter_sha256": _sha256_file(args.saved_adapter_pt),
        "retrained_run2_adapter_file": args.run2_adapter_pt.name,
        "retrained_run2_adapter_sha256": _sha256_file(args.run2_adapter_pt),
        "teacher_pack_sha256": tpack_sha,
        "replay_buffer_meta": replay_meta,
        "strict_3story_split": split_meta,
        "toggle_guards_off_max_diff": {"run1": off1, "run2": off2},
        "train_diag_run1": dg1,
        "train_diag_run2": dg2,
        "noise_floor_run1_vs_run2": nf,
        "run1_test_arn_total_oa": round(float(ev1["hit"].mean()), 5),
        "run2_test_arn_total_oa": round(float(ev2["hit"].mean()), 5),
        "script_sha256": _sha256_file(Path(__file__)),
        "i162_script_sha256": _sha256_file(SCRIPT_DIR / "run_exploratory_item162_copy_base_teacher_answers_cuda.py"),
        "elapsed_sec": round(time.time() - t0, 1),
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
    print(f"[ITEM162_06B_NOISE_FLOOR] ALL_DONE saved -> {args.out_json.name} elapsed_s={rep['elapsed_sec']}", flush=True)


if __name__ == "__main__":
    main()
