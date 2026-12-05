#!/usr/bin/env python3
"""
Exploratory Item 142 Stage B (Base-Only Conversion per Teacher Rule 2026-11-30 23:07 PT & Referee Note A.1 23:29 PT) —
Student `S2_base` (`meta-llama/Llama-3.1-8B` base ONLY) Trained Toward Base Teacher `T1b` (`google/gemma-4-31B` base)
vs Passage-Shuffled Twin `T1bs` with Frozen Pre-Warmed Heads in BF16, Plus Direct Precision-Matched Scoring.

STATUS: EXPLORATORY_UNREGISTERED (TRAINING APPROVED BY THE AUTHOR FOR THIS BASE ARM ONLY; pre-committed BEFORE
running; enforces TEACHER RULE via hard refusal assert against chat-teacher target pack `85e357c6...`;
`S2_chat` and `S3_chat` removed per Standing Rule & Teacher Rule; zero ARN/StoryAnalogy text stored in
repo/JSON/logs; stdout emits allow-listed `[ITEM142_SB ...]` and `[TOGGLE_GUARD ...]` lines only).

Exact Specification:
  - Student: `S2_base` (`meta-llama/Llama-3.1-8B` base ONLY; raw text with native BOS `id=128000`).
  - Teachers: `T1b` (`T1b_{d}_tr` from Item 153 `targets_item153_base_teachers_256.npz`) & `T1bs` (passage-shuffled twin).
  - Dose & Seeds: `x4 = 240` steps, warmup `32`, seeds `101..103`.
  - Recipe: exact Item 102 `120c` (`freeze_heads_after_prewarm=True`, LoRA rank 16 on `self_attn.o_proj` &
    `mlp.down_proj` across `L2..L(n_layers-1)`, `lr=1.5e-4`, `jpl_w=0.40`, `batch=4`, `4,907` passages,
    depths `30/50/70/85%`, char-offset re-aligned read points vs `32,107`, native BOS, `bf16` + `PAD_GUARD`,
    toggle guard on EVERY run, `fro` and `kl_on` recorded in JSON).
  - Measures (direct BF16 scoring): ARN all 4 partitions (1,095 items, verified `CAT_MAP` CSV loader with
    fail-fast assertions), StoryAnalogy (360), next-word `cv2` NLL (`arm - base`, negative = better) on
    `wm380`, `fl295`, `brand_new`, `code_eval`, `fro`, `kl_on`, and Reading Rule `T1b - T1bs` & `T1b - untouched`.
  - Saves LoRA `.pt` adapters and per-item hit & margin vectors strictly outside git (`--out-dir`).
"""
import argparse
import csv
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import random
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
import run_exploratory_item142_stageBC_cuda as SBC

FORBIDDEN_CHAT_TARGETS_SHA = "85e357c64fdfce9fc5b85f92b96a0a26dab9ef95d41e7db4c27ebd13d273b798"
STUDENT_KEY = "S2_base"
STUDENT_HF_ID = "meta-llama/Llama-3.1-8B"
STAGE_TAG = "ITEM142_SB"
DEPTHS = SBC.DEPTHS
SEEDS = SBC.SEEDS
STEPS_X4 = SBC.STEPS_X4
WARMUP_X4 = SBC.WARMUP_X4
PARTITIONS = SBC.PARTITIONS

CAT_MAP = {
    ("far", "high"): "far_vs_near",
    ("far", "low"): "far_vs_far",
    ("near", "high"): "near_vs_near",
    ("near", "low"): "near_vs_far",
}


def _load_arn_prompts_verified_raw(arn_csv: Path, tok):
    """Exact verified ARN CSV loader (matching load_arn_csv) with fail-fast schema & partition assertions."""
    rows = []
    with arn_csv.open("r", encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            al = r["analogy_level"].strip().lower()
            ds = r["distractor_similarity"].strip().lower()
            cat = CAT_MAP[(al, ds)]
            q = r["query_narrative"].strip()
            c1 = r["first_choice"].strip()
            c2 = r["second_choice"].strip()
            corr = int(str(r["correct_answer"]).strip())
            assert corr in (1, 2), f"Unexpected correct_answer={corr}"
            a_txt, d_txt = (c1, c2) if corr == 1 else (c2, c1)
            assert len(q) > 20 and len(a_txt) > 20 and len(d_txt) > 20, "Malformed/empty ARN text field"
            rows.append({"category": cat, "query": q, "analogy": a_txt, "distractor": d_txt})
    assert len(rows) == 1095, f"Expected 1095 ARN rows, got {len(rows)}"
    cats = np.array([r["category"] for r in rows])
    for p in PARTITIONS:
        cnt = int((cats == p).sum())
        assert cnt > 200, f"Unexpected partition count {p}={cnt}"

    raw_pairs = []
    for r in rows:
        p_ab = SBC.R2_PROMPT_TEMPLATE.format(anchor=r["query"], cand_a=r["analogy"], cand_b=r["distractor"])
        p_ba = SBC.R2_PROMPT_TEMPLATE.format(anchor=r["query"], cand_a=r["distractor"], cand_b=r["analogy"])
        raw_pairs.append((SBC._encode_native(tok, p_ab), SBC._encode_native(tok, p_ba)))
    return cats, raw_pairs


def _train_one_seed_bf16_base_teacher(model, layers, d_model: int, passages: list, t153_npz: dict, arm: str, seed: int, pad_id: int, dev, grad_ckpt: bool):
    """Train S2_base toward base teacher T1b (or passage-shuffled T1bs) in exact Item 102 120c BF16 recipe."""
    assert arm in ("T1b", "T1bs"), f"Only base teacher arms T1b/T1bs allowed, got {arm}"
    proxy_npz = {
        "tr_ids_flat": t153_npz["tr_ids_flat"],
        "tr_ids_off": t153_npz["tr_ids_off"],
        "tr_pts_flat": t153_npz["tr_pts_flat"],
        "tr_pts_off": t153_npz["tr_pts_off"],
    }
    for dep in DEPTHS:
        proxy_npz[f"T1_gemma_{dep}_tr"] = t153_npz[f"T1b_{dep}_tr"]
    arm_alias = "T1" if arm == "T1b" else "T1s"
    wrappers, state, dg = SBC._train_one_seed_bf16(
        model, layers, d_model, passages, proxy_npz, arm_alias, seed, pad_id, dev, grad_ckpt
    )
    dg["arm"] = arm
    dg["teacher_pack_kind"] = "base_teacher_T1b_item153"
    return wrappers, state, dg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--item153-targets-npz", type=Path, required=True, help="Item 153 base-teacher pack (refuses chat 85e357c6)")
    ap.add_argument("--arn-csv", type=Path, required=True)
    ap.add_argument("--storyanalogy-json", type=Path, required=True)
    ap.add_argument("--eval-donors-npz", type=Path, required=True)
    ap.add_argument("--brand-new-jsonl", type=Path, required=True)
    ap.add_argument("--code-npz", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--out-json", type=Path, required=True)
    ap.add_argument("--batch-size-ab", type=int, default=16)
    ap.add_argument("--batch-size-nll", type=int, default=4)
    ap.add_argument("--grad-ckpt", action="store_true")
    args = ap.parse_args()

    t0_all = time.time()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "adapters").mkdir(parents=True, exist_ok=True)
    script_sha = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()

    # TEACHER RULE HARD REFUSAL ASSERT (identical to Item 154 & Item 142 S4)
    t_sha = SBC._sha256_file(args.item153_targets_npz)
    assert t_sha != FORBIDDEN_CHAT_TARGETS_SHA, (
        "TEACHER RULE VIOLATION: chat-teacher target pack 85e357c6 is forbidden for unstarted jobs!"
    )
    t153_npz = dict(np.load(args.item153_targets_npz, allow_pickle=True))
    for dep in DEPTHS:
        assert f"T1b_{dep}_tr" in t153_npz, f"Target pack missing base teacher key T1b_{dep}_tr!"

    hf_token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    if not hf_token and Path("/root/.cache/huggingface/token").exists():
        hf_token = Path("/root/.cache/huggingface/token").read_text(encoding="utf-8").strip()

    tok_ref = AutoTokenizer.from_pretrained(SBC.REF_TOKENIZER_ID, token=hf_token)
    print(f"[{STAGE_TAG}] loading student={STUDENT_KEY} repo={STUDENT_HF_ID} targets_sha={t_sha[:12]} grad_ckpt={args.grad_ckpt}", flush=True)
    model, tok, rev_sha = PB._load_model_bf16(STUDENT_HF_ID, hf_token=hf_token)
    dev = next(model.parameters()).device
    pad_id = int(tok.pad_token_id)
    layers, emb_layer = PB._find_decoder_layers_and_embed(model)
    d_model = int(emb_layer.weight.shape[1])

    ids_p = tok.encode("Answer: Option", add_special_tokens=False)
    ids_pA = tok.encode("Answer: Option A", add_special_tokens=False)
    ids_pB = tok.encode("Answer: Option B", add_special_tokens=False)
    assert len(ids_pA) == len(ids_p) + 1 and len(ids_pB) == len(ids_p) + 1
    tok_A, tok_B = int(ids_pA[-1]), int(ids_pB[-1])

    passages, align_meta = SBC._realign_training_passages_by_char_offset(t153_npz, tok_ref, tok, STUDENT_KEY)
    print(
        f"[{STAGE_TAG}] char_realign matched={align_meta['matched_total_vs_32107']}/32107 "
        f"(exact={align_meta['matched_exact_char_end']}) bos={align_meta['bos_audit']['native_bos_status']}",
        flush=True,
    )

    arn_cats, arn_raw_pairs = _load_arn_prompts_verified_raw(args.arn_csv, tok)
    sa_pairs = SBC._load_storyanalogy_native(args.storyanalogy_json, tok)
    masks = {p: (arn_cats == p) for p in PARTITIONS}

    dt = np.load(args.eval_donors_npz, allow_pickle=True)
    wm_f, wm_o = dt["wm_ev_ids_flat"], dt["wm_ev_ids_off"]
    wm_seqs = [SBC._encode_native(tok, tok_ref.decode(wm_f[int(wm_o[i]) : int(wm_o[i + 1])].astype(np.int64)[:512].tolist()))[:512] for i in range(len(wm_o) - 1)]
    lg_f, lg_o = dt["lg_ev_ids_flat"], dt["lg_ev_ids_off"]
    fl_seqs = [SBC._encode_native(tok, tok_ref.decode(lg_f[int(lg_o[i]) : int(lg_o[i + 1])].astype(np.int64)[:512].tolist()))[:512] for i in range(len(lg_o) - 1)]
    bn_rows = [json.loads(l) for l in args.brand_new_jsonl.read_text(encoding="utf-8").splitlines() if l.strip()]
    bn_seqs = [SBC._encode_native(tok, r["text"])[:512] for r in bn_rows]
    dc = np.load(args.code_npz, allow_pickle=True)
    cf, co = dc["ev_ids_flat"], dc["ev_ids_off"]
    code_seqs = [SBC._encode_native(tok, tok_ref.decode(cf[int(co[i]) : int(co[i + 1])].astype(np.int64)[:512].tolist()))[:512] for i in range(len(co) - 1)]

    eff_bs_ab, pg_ab = SBC._check_pad_guard(model, [p[0] for p in arn_raw_pairs[:20]], pad_id, dev, args.batch_size_ab)
    eff_bs_nll, pg_nll = SBC._check_pad_guard(model, wm_seqs[:20], pad_id, dev, args.batch_size_nll)
    print(f"[{STAGE_TAG}] PAD_GUARD ab={pg_ab} nll={pg_nll}", flush=True)

    guard_seqs = wm_seqs[:4]
    ref_guard_logits = SBC._capture_guard_logits(model, guard_seqs, dev)

    def _eval_all():
        res = {
            "wm380": SBC._eval_nll_bf16(model, wm_seqs, None, pad_id, dev, eff_bs_nll),
            "fl295": SBC._eval_nll_bf16(model, fl_seqs, None, pad_id, dev, eff_bs_nll),
            "brand_new": SBC._eval_nll_bf16(model, bn_seqs, None, pad_id, dev, eff_bs_nll),
            "code_eval": SBC._eval_nll_bf16(model, code_seqs, None, pad_id, dev, eff_bs_nll),
        }
        sm, sh = SBC._eval_ab_bf16(model, sa_pairs, tok_A, tok_B, pad_id, dev, eff_bs_ab)
        rm, rh = SBC._eval_ab_bf16(model, arn_raw_pairs, tok_A, tok_B, pad_id, dev, eff_bs_ab)
        res["storyanalogy"] = {"hit": sh, "margin": sm}
        res["arn_raw"] = {"hit": rh, "margin": rm}
        return res

    base_ev = _eval_all()
    hv0 = base_ev["arn_raw"]["hit"]
    base_ref = {
        "wm380_cv2": base_ev["wm380"]["nll_cv2"],
        "fl295_cv2": base_ev["fl295"]["nll_cv2"],
        "brand_new_cv2": base_ev["brand_new"]["nll_cv2"],
        "code_eval_cv2": base_ev["code_eval"]["nll_cv2"],
        "storyanalogy_acc": round(float(base_ev["storyanalogy"]["hit"].mean()), 5),
        "storyanalogy_margin": round(float(base_ev["storyanalogy"]["margin"].mean()), 5),
        "arn_raw": {
            **{p: round(float(hv0[masks[p]].mean()), 5) for p in PARTITIONS},
            "total": round(float(hv0.mean()), 5),
            "surface_slope": round(float(hv0[masks["near_vs_far"]].mean() - hv0[masks["far_vs_near"]].mean()), 5),
        },
    }
    print(
        f"[{STAGE_TAG}] base {STUDENT_KEY} raw_tot={base_ref['arn_raw']['total']:.4f} "
        f"fvn={base_ref['arn_raw']['far_vs_near']:.4f} slp={base_ref['arn_raw']['surface_slope']:+.4f} "
        f"SA={base_ref['storyanalogy_acc']:.4f} wm380={base_ref['wm380_cv2']:.4f}",
        flush=True,
    )

    hits_cache = {
        "arn_cats": arn_cats,
        "base__sa_hit": base_ev["storyanalogy"]["hit"].astype(np.uint8),
        "base__sa_margin": base_ev["storyanalogy"]["margin"].astype(np.float32),
        "base__arn_raw_hit": hv0.astype(np.uint8),
        "base__arn_raw_margin": base_ev["arn_raw"]["margin"].astype(np.float32),
    }

    arm_evals, arm_diags, arm_summaries = {}, {}, {}
    for arm in ("T1b", "T1bs"):
        arm_evals[arm], arm_diags[arm] = [], []
        for sd in SEEDS:
            wrappers, state, dg = _train_one_seed_bf16_base_teacher(
                model, layers, d_model, passages, t153_npz, arm, sd, pad_id, dev, args.grad_ckpt
            )
            try:
                orig_scales = [float(w.scale) for _, _, _, w in wrappers]
                tg = SBC._verify_toggle_guard(
                    model, wrappers, orig_scales, guard_seqs, ref_guard_logits, dev, label=f"{STAGE_TAG}:{STUDENT_KEY}_{arm}_s{sd}"
                )
                ev = _eval_all()
                dg["kl_on"] = round(float(tg["kl_on"]), 6)
                dg["kl_off"] = round(float(tg["kl_off"]), 6)
                dg["off_max_diff"] = float(tg["off_max_diff"])
                dg["toggle_verified"] = bool(tg["verified"])
                torch.save(state, args.out_dir / "adapters" / f"{STUDENT_KEY}_x4_{arm}_s{sd}.pt")
                (args.out_dir / "adapters" / f"{STUDENT_KEY}_x4_{arm}_s{sd}.json").write_text(json.dumps(dg, indent=2) + "\n", encoding="utf-8")
            finally:
                SBC._detach_lora_layers(wrappers)
                del wrappers, state
                gc.collect()
                torch.cuda.empty_cache()
            arm_evals[arm].append(ev)
            arm_diags[arm].append(dg)

        evs, dgs = arm_evals[arm], arm_diags[arm]
        s_rec = {
            "fro": SBC._seed_t_ci([d["fro"] for d in dgs]),
            "kl_on": SBC._seed_t_ci([d["kl_on"] for d in dgs]),
            "toggle_guards_all_passed": all(bool(d["toggle_verified"]) for d in dgs),
            "per_seed_fro_kl": [{"seed": d["seed"], "fro": d["fro"], "kl_on": d["kl_on"]} for d in dgs],
            "nll_damage_vs_base": {},
        }
        for nkey in ("wm380", "fl295", "brand_new", "code_eval"):
            bs = base_ev[nkey]
            sd_d = [e[nkey]["nll_cv2"] - bs["nll_cv2"] for e in evs]
            mi_d = np.mean([e[nkey]["item_cv2_sum"] - bs["item_cv2_sum"] for e in evs], axis=0)
            s_rec["nll_damage_vs_base"][nkey] = {
                "seed_t_ci": SBC._seed_t_ci(sd_d),
                "passage_boot_ci": SBC._boot_nll_diff_ci(mi_d, bs["item_tok"], SBC._det_seed(f"142sb|{STUDENT_KEY}|{arm}|{nkey}")),
            }
        sa_h = np.stack([e["storyanalogy"]["hit"] for e in evs], axis=0)
        sa_m = np.stack([e["storyanalogy"]["margin"] for e in evs], axis=0)
        hits_cache[f"{arm}__sa_hit"] = sa_h.astype(np.uint8)
        hits_cache[f"{arm}__sa_margin"] = sa_m.astype(np.float32)
        s_rec["storyanalogy"] = {
            "acc_seed_t": SBC._seed_t_ci([float(sa_h[i].mean()) for i in range(len(SEEDS))]),
            "margin_seed_t": SBC._seed_t_ci([float(sa_m[i].mean()) for i in range(len(SEEDS))]),
            "delta_vs_base_item_boot": SBC._paired_boot_diff_ci(sa_h.mean(axis=0), base_ev["storyanalogy"]["hit"], SBC._det_seed(f"142sb|{STUDENT_KEY}|{arm}|sa")),
        }

        h_arr = np.stack([e["arn_raw"]["hit"] for e in evs], axis=0)
        m_arr = np.stack([e["arn_raw"]["margin"] for e in evs], axis=0)
        hits_cache[f"{arm}__arn_raw_hit"] = h_arr.astype(np.uint8)
        hits_cache[f"{arm}__arn_raw_margin"] = m_arr.astype(np.float32)
        mi_h = h_arr.mean(axis=0)
        f_rec = {}
        for pname in PARTITIONS:
            mk = masks[pname]
            sv = [float(h_arr[i, mk].mean()) for i in range(len(SEEDS))]
            f_rec[pname] = {
                "acc_seed_t": SBC._seed_t_ci(sv),
                "delta_vs_base_seed_t": SBC._seed_t_ci([v - float(hv0[mk].mean()) for v in sv]),
                "delta_vs_base_item_boot": SBC._paired_boot_diff_ci(mi_h[mk], hv0[mk], SBC._det_seed(f"142sb|{STUDENT_KEY}|{arm}|raw|{pname}")),
            }
        tv = [float(h_arr[i].mean()) for i in range(len(SEEDS))]
        f_rec["total"] = {
            "acc_seed_t": SBC._seed_t_ci(tv),
            "delta_vs_base_seed_t": SBC._seed_t_ci([v - float(hv0.mean()) for v in tv]),
            "delta_vs_base_item_boot": SBC._paired_boot_diff_ci(mi_h, hv0, SBC._det_seed(f"142sb|{STUDENT_KEY}|{arm}|raw|total")),
        }
        slp_v = [float(h_arr[i, masks["near_vs_far"]].mean() - h_arr[i, masks["far_vs_near"]].mean()) for i in range(len(SEEDS))]
        b_slp = float(hv0[masks["near_vs_far"]].mean() - hv0[masks["far_vs_near"]].mean())
        f_rec["surface_slope"] = {
            "slope_seed_t": SBC._seed_t_ci(slp_v),
            "delta_vs_base_seed_t": SBC._seed_t_ci([v - b_slp for v in slp_v]),
            "delta_vs_base_item_boot": SBC._paired_boot_slope_diff_ci(
                mi_h[masks["near_vs_far"]], hv0[masks["near_vs_far"]],
                mi_h[masks["far_vs_near"]], hv0[masks["far_vs_near"]],
                SBC._det_seed(f"142sb|{STUDENT_KEY}|{arm}|raw|slope"),
            ),
        }
        s_rec["arn_raw"] = f_rec
        arm_summaries[arm] = s_rec

    t1_a = np.stack([e["arn_raw"]["hit"] for e in arm_evals["T1b"]], axis=0)
    t1s_a = np.stack([e["arn_raw"]["hit"] for e in arm_evals["T1bs"]], axis=0)
    st_ci = SBC._seed_t_ci([float(t1_a[i].mean() - t1s_a[i].mean()) for i in range(len(SEEDS))])
    bt_ci = SBC._paired_boot_diff_ci(t1_a.mean(axis=0), t1s_a.mean(axis=0), SBC._det_seed(f"142sb|rr|{STUDENT_KEY}|raw"))
    reading = {
        "arn_raw": {
            "T1b_minus_T1bs_total": {
                "seed_t_ci": st_ci,
                "item_boot_ci": bt_ci,
                "gemma_specific_gain_both_cis_gt_0": bool(st_ci["sig_gt_0"] and bt_ci["sig_gt_0"]),
            },
            "T1b_minus_untouched_total": {
                "seed_t_ci": arm_summaries["T1b"]["arn_raw"]["total"]["delta_vs_base_seed_t"],
                "item_boot_ci": arm_summaries["T1b"]["arn_raw"]["total"]["delta_vs_base_item_boot"],
            },
        }
    }
    rr = reading["arn_raw"]["T1b_minus_T1bs_total"]
    print(
        f"[{STAGE_TAG}] DONE {STUDENT_KEY} | T1b_raw_tot={arm_summaries['T1b']['arn_raw']['total']['acc_seed_t']['mean']:.4f} "
        f"(vs_base={arm_summaries['T1b']['arn_raw']['total']['delta_vs_base_item_boot']['obs']:+.4f}) "
        f"T1b-T1bs={rr['item_boot_ci']['obs']:+.4f} boot={rr['item_boot_ci']['ci95']} "
        f"gemma_gain={rr['gemma_specific_gain_both_cis_gt_0']}",
        flush=True,
    )

    np.savez_compressed(args.out_dir / f"item142_stageB_{STUDENT_KEY}_T1b_hits_local.npz", **hits_cache)
    rep = {
        "status": "COMPLETE",
        "exploratory_only": True,
        "item": "Item 142 Stage B (Base-Only) — S2_base (meta-llama/Llama-3.1-8B, bf16, x4, seeds 101-103, Base Teacher T1b vs T1bs)",
        "sign_convention_nll": "arm_minus_base_cv2_NLL_negative_is_better",
        "zero_arn_text_stored": True,
        "student_key": STUDENT_KEY,
        "hf_id": STUDENT_HF_ID,
        "hf_revision_sha": rev_sha,
        "precision": "bfloat16_base_fp32_lora",
        "teacher_rule_enforced_refused_chat_sha": FORBIDDEN_CHAT_TARGETS_SHA,
        "item153_targets_sha256": t_sha,
        "script_sha256": script_sha,
        "char_offset_realignment": align_meta,
        "pad_guard": {"ab": pg_ab, "nll": pg_nll},
        "base_reference": base_ref,
        "arms": arm_summaries,
        "reading_rule_total": reading,
        "elapsed_sec": round(time.time() - t0_all, 1),
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
    print(f"[{STAGE_TAG}] ALL_DONE student={STUDENT_KEY} out={args.out_json.name} elapsed_s={rep['elapsed_sec']}", flush=True)


if __name__ == "__main__":
    main()
