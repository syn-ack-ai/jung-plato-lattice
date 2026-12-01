#!/usr/bin/env python3
"""
Exploratory Item 162 (Author's Direction Part B, 2026-12-01 07:05 PT) — Copy the Base Teacher's Answers.

STATUS: EXPLORATORY_UNREGISTERED (TRAINING APPROVED BY THE AUTHOR FOR THESE ARMS ONLY;
pre-committed BEFORE running; enforces BASE TEACHER ONLY (`google/gemma-4-31B`, NO chat teacher)
and TEACHER RULE hard refusal assert against chat-teacher pack `85e357c6...`;
queued after Item 161; zero ARN/StoryAnalogy/folktale/generation text stored in repo/JSON/logs).

Exact Specification (Part B1-B7):
  - B1. Teacher: base `google/gemma-4-31B` ONLY (no chat teacher).
  - B2. Students:
        1) `google/gemma-4-E4B` base (`bf16` + `fp32` LoRA, seeds `101..103`, same LoRA placement as S4, PLE & KV untouched)
        2) `Qwen/Qwen3-0.6B-Base` (**`fp32`** per A.5, **`\n` newline prefix** per Item 155, seeds `101..105`, same LoRA placement as Item 160)
  - B3. Training items: the exact `268` ARN fit items of the strict 3-story-disjoint split (`I156.build_strict_3story_disjoint_arn_split`),
        EACH in BOTH orders (`536` prompt instances), **3 passes** (`3` epochs).
        Loss: at the answer position, 2-token cross-entropy matching the target probability over `[tok_A, tok_B]`,
        PLUS the replay-buffer KL anchor (`beta = 1.0`) on untouched student's own continuations.
  - B4. Arms:
        a) `teacher_zero`: base Gemma's zero-shot answers as order-averaged position-debiased soft labels
           (`m_i = 0.5 * ((lg_ab[A]-lg_ab[B]) + (lg_ba[B]-lg_ba[A]))`, `p_true = sigmoid(m_i)`).
        b) `teacher_fewshot`: same using base Gemma's `k = 4` few-shot (`A, B, B, A`, 1 per partition) on each of
           the `268` fit items with solved examples drawn strictly from OTHER fit items of different proverbs & disjoint stories.
        c) `shuffled` (Referee Addition): arm a's labels permuted across items on CSV `first_choice`/`second_choice` order
           (exact format control: identical confidence distribution & order-consistency, ~50% chance alignment with gold).
        d) `gold` (Referee Addition): exact ARN ground-truth answers (`1.0 / 0.0`, ceiling).
        e) `teacher_zero_hard` (Referee Addition 07:25 PT): base Gemma's order-averaged choice as a hard label
           (`p_true = 1.0 if m_i > 0.0 else 0.0`), paired with its matched hard format-control twin `shuffled_hard`
           (arm e's hard labels permuted across items on CSV `first_choice`/`second_choice` order with the same 50% gold assert),
           read against `shuffled_hard` by rule B6.
  - B5. Measures (ALL on items NEVER trained on): `596` ARN test (4 partitions, total, slope, P(A), cd_nvf & cd_all),
        `StoryAnalogy` (`360`), `Item 108d` (`600`: all & lex_adv), next-word `cv2` NLL (`wm380/wm234, fl295/fl_conc, brand_new`,
        plus `code_eval` on Qwen06B), base Gemma's own scores on the identical items, share of `(teacher - student)` gap closed
        per partition & on StoryAnalogy, paired item-bootstrap 95% CIs vs untouched student AND vs matched shuffled twin,
        fit-set label statistics on the `268` fit items (overall & per partition: `mean |p - 0.5|`, share within `0.05` of `0.5`,
        accuracy vs gold for arms a, b, and e), plus toggle guard on every seed.
  - B6. Locked Reading (pre-stated): student rises iff arm a or b beats BOTH untouched student AND arm c on test `far_vs_near`
        or `far_vs_far`, AND on `StoryAnalogy` or `108d` (`all` or `adv`), with 95% CIs > 0 and no next-word NLL damage.
        A rise on near items only is reported as `"surface rule learned"`.
  - B7. Referee Addition (conditional): if arm a or b meets B6, automatically repeat that arm with `T1bw25` shape loss added
        (`jpl_w = 0.40`, `alpha = 0.25, gamma = 0.02`, frozen re-warmed heads from `targets_item153_base_teachers_256.npz`).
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
from transformers import AutoModelForCausalLM, AutoTokenizer

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import extract_partb_108_109_110_111_113b_cuda as PB
import run_exploratory_item102_teacher_dose_grid_cuda as I102
import run_exploratory_item142_s4_e4b_base_cuda as S4
import run_exploratory_item142_stage0_arn_all4_cuda as S0
import run_exploratory_item142_stageBC_cuda as SBC
import run_exploratory_item148b_replay_kl_base_cuda as I148B
import run_exploratory_item150_anchor_swap_comparison_stage_cuda as I150
import run_exploratory_item154_base_teacher_train_cuda as I154
import run_exploratory_item156_working_out_relay_cuda as I156
import run_exploratory_item157_make_it_stick_cuda as I157
import run_exploratory_item159_fewshot_base_models_cuda as I159
import run_exploratory_item161_whitened25_e4b_base_cuda as I161

FORBIDDEN_CHAT_TARGETS_SHA = "85e357c64fdfce9fc5b85f92b96a0a26dab9ef95d41e7db4c27ebd13d273b798"
TEACHER_KEY = "gemma4_31b_base"
TEACHER_HF_ID = "google/gemma-4-31B"
assert "-it" not in TEACHER_HF_ID.lower(), "B1 VIOLATION: base teacher ONLY!"
PARTITIONS = ("far_vs_near", "near_vs_far", "far_vs_far", "near_vs_near")
K4_LABEL_ORDER = ("A", "B", "B", "A")
N_EPOCHS = 3
BETA_KL = 1.0
JPL_W_B7 = 0.40
LR = 1.5e-4
WARMUP_STEPS = 32


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _det_seed(tag: str) -> int:
    return int(hashlib.sha256(tag.encode()).hexdigest()[:8], 16) % (2**31 - 1)


def _sigmoid(x: np.ndarray) -> np.ndarray:
    x64 = np.clip(np.asarray(x, dtype=np.float64), -30.0, 30.0)
    return 1.0 / (1.0 + np.exp(-x64))


def _load_arn_first_choice_is_analogy(arn_csv: Path) -> np.ndarray:
    """Return bool array of length 1095 indicating whether CSV `first_choice` is the true analogy
    (used solely to construct a leak-free shuffled format control in arm c)."""
    flags = []
    with arn_csv.open(encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            ca = str(r["correct_answer"]).strip()
            assert ca in ("1", "2"), f"Unexpected correct_answer: {ca!r}"
            flags.append(ca == "1")
    arr = np.array(flags, dtype=bool)
    assert len(arr) == 1095
    return arr


def _select_fit_k4_examples_for_item(rows: list[dict], fit_idx: np.ndarray, target_row_idx: int) -> list[dict]:
    """Select 4 balanced non-alternating (A, B, B, A) solved examples (1 per partition) for `target_row_idx`
    strictly from OTHER fit items of different proverbs and disjoint stories."""
    tr = rows[target_row_idx]
    forb_prov = tr["proverb"].strip().lower()
    forb_stories = {tr["query"].strip(), tr["analogy"].strip(), tr["distractor"].strip()}
    rng = np.random.default_rng(_det_seed(f"162|k4fit|{target_row_idx}"))
    by_p = {p: [] for p in PARTITIONS}
    for i in fit_idx.tolist():
        if i == target_row_idx:
            continue
        r = rows[int(i)]
        if r["proverb"].strip().lower() == forb_prov:
            continue
        if any(r[k].strip() in forb_stories for k in ("query", "analogy", "distractor")):
            continue
        by_p[r["category"]].append(int(i))
    chosen, used_p = [], set()
    for part, ans_l in zip(PARTITIONS, K4_LABEL_ORDER):
        cands = sorted(by_p[part])
        rng.shuffle(cands)
        pick = next((idx for idx in cands if rows[idx]["proverb"].strip().lower() not in used_p), None)
        assert pick is not None, f"No disjoint k=4 fit example for row {target_row_idx} part {part}"
        r = rows[pick]
        used_p.add(r["proverb"].strip().lower())
        ca, cb = (r["analogy"], r["distractor"]) if ans_l == "A" else (r["distractor"], r["analogy"])
        chosen.append({"row_idx": int(pick), "ans": ans_l, "query": r["query"], "cand_a": ca, "cand_b": cb})
    return chosen


def _compute_fit_label_stats(p_vec: np.ndarray, margin_vec: np.ndarray, fit_cats: np.ndarray) -> dict:
    """Compute Referee 07:25 PT Point 2 label statistics on the 268 fit items (overall & per partition):
    mean |p - 0.5|, share within 0.05 of 0.5, and accuracy vs gold."""
    p64 = np.asarray(p_vec, dtype=np.float64)
    m64 = np.asarray(margin_vec, dtype=np.float64)
    def _one(mask: np.ndarray) -> dict:
        ps, ms = p64[mask], m64[mask]
        ad = np.abs(ps - 0.5)
        return {
            "n": int(mask.sum()),
            "mean_abs_dist_from_0p5": round(float(ad.mean()), 5),
            "share_within_0p05_of_0p5": round(float((ad <= 0.05).mean()), 5),
            "accuracy_vs_gold": round(float((ms > 0.0).mean()), 5),
            "n_exact_zero_margin": int((ms == 0.0).sum()),
        }
    out = {"all_268": _one(np.ones(len(p64), dtype=bool)), "by_partition": {}}
    for part in PARTITIONS:
        out["by_partition"][part] = _one(fit_cats == part)
    return out


def _build_arm_soft_targets_p_true(
    fit_p_zero: np.ndarray,
    fit_p_fs4: np.ndarray,
    fit_margin_zero: np.ndarray,
    fit_margin_fs4: np.ndarray,
    fit_first_is_analogy: np.ndarray,
    arm: str,
) -> tuple[np.ndarray, dict]:
    """Return length-268 array `p_true[i]` = target probability assigned to the true analogy of fit item `i`
    (applied consistently across both orders: order AB -> [p_true, 1-p_true], order BA -> [1-p_true, p_true]).
    Includes 2026-12-01 12:05 PT Author's Direction arms:
      - arm f (`shuffled_fewshot`): arm b's soft labels permuted across items via identical derangement rule
      - arm g (`teacher_fewshot_hard`) & twin (`shuffled_fewshot_hard`): hard labels from arm b + matched derangement."""
    n = len(fit_p_zero)
    if arm == "teacher_zero":
        return fit_p_zero.astype(np.float64), {"arm": arm, "acc_vs_gold": round(float((fit_margin_zero > 0.0).mean()), 5)}
    if arm == "teacher_fewshot":
        return fit_p_fs4.astype(np.float64), {"arm": arm, "acc_vs_gold": round(float((fit_margin_fs4 > 0.0).mean()), 5)}
    if arm == "teacher_zero_hard":
        p_hard = (np.asarray(fit_margin_zero, dtype=np.float64) > 0.0).astype(np.float64)
        return p_hard, {"arm": arm, "hard_labels": True, "acc_vs_gold": round(float(p_hard.mean()), 5)}
    if arm == "teacher_fewshot_hard":
        p_hard = (np.asarray(fit_margin_fs4, dtype=np.float64) > 0.0).astype(np.float64)
        return p_hard, {"arm": arm, "hard_labels": True, "acc_vs_gold": round(float(p_hard.mean()), 5)}
    if arm == "gold":
        return np.ones(n, dtype=np.float64), {"arm": arm, "hard_labels": True, "acc_vs_gold": 1.0}
    shuf_specs = {
        "shuffled": (fit_p_zero.astype(np.float64), 162099, False),
        "shuffled_hard": ((np.asarray(fit_margin_zero, dtype=np.float64) > 0.0).astype(np.float64), 162199, True),
        "shuffled_fewshot": (fit_p_fs4.astype(np.float64), 162299, False),
        "shuffled_fewshot_hard": ((np.asarray(fit_margin_fs4, dtype=np.float64) > 0.0).astype(np.float64), 162399, True),
    }
    if arm in shuf_specs:
        src_p, shuf_seed, is_hard = shuf_specs[arm]
        # Convert p_true into q_first_choice (which is ~50% > 0.5), derange across items, then map back to p_true!
        q_first = np.where(fit_first_is_analogy, src_p, 1.0 - src_p)
        rng = np.random.default_rng(shuf_seed)
        perm = rng.permutation(n)
        for ii in range(n):
            if perm[ii] == ii:
                nxt = (ii + 1) % n
                perm[ii], perm[nxt] = perm[nxt], perm[ii]
        q_shuf = q_first[perm]
        p_true_shuf = np.where(fit_first_is_analogy, q_shuf, 1.0 - q_shuf)
        acc_g = float((p_true_shuf > 0.5).mean())
        assert abs(acc_g - 0.5) < 0.08, f"{arm} format control leaked gold alignment: {acc_g:.4f}"
        return p_true_shuf.astype(np.float64), {
            "arm": arm,
            "hard_labels": bool(is_hard),
            "acc_vs_gold": round(acc_g, 5),
            "mean_conf_orig": round(float(np.abs(src_p - 0.5).mean()), 5),
            "mean_conf_shuf": round(float(np.abs(p_true_shuf - 0.5).mean()), 5),
            "derangement_seed": int(shuf_seed),
            "leak_free_format_control_asserted": True,
        }
    raise ValueError(f"Unknown arm: {arm}")


def _load_arn_rows_with_proverb(arn_csv: Path) -> list[dict]:
    rows = I150._load_arn_rows(arn_csv)
    with arn_csv.open("r", encoding="utf-8-sig", newline="") as f:
        provs = [r["proverb"].strip() for r in csv.DictReader(f)]
    assert len(provs) == len(rows), f"Proverb count mismatch: {len(provs)} vs {len(rows)}"
    for row, pv in zip(rows, provs):
        row["proverb"] = pv
    return rows


def _extract_teacher_pack(args, hf_token: str | None) -> Path:
    """Stage 1: Score base google/gemma-4-31B (NO chat teacher) on:
      - 268 fit items (zero-shot AND k=4 few-shot from disjoint other fit items, both orders -> order-averaged soft labels)
      - 596 test ARN items (zero-shot, both orders)
      - 360 StoryAnalogy items (zero-shot, both orders)
      - 600 Item 108d folktale triplets (zero-shot, both orders)
    Save strictly numerical soft-label + benchmark pack outside git (`--teacher-pack-npz`)."""
    t0 = time.time()
    out_npz = args.teacher_pack_npz
    if out_npz.exists():
        print(f"[ITEM162] teacher pack RESUMED {out_npz.name} sha={_sha256_file(out_npz)[:12]}", flush=True)
        return out_npz

    rows = _load_arn_rows_with_proverb(args.arn_csv)
    fit_idx, test_idx, split_meta = I156.build_strict_3story_disjoint_arn_split(rows)
    first_is_analogy = _load_arn_first_choice_is_analogy(args.arn_csv)

    print(f"[ITEM162] loading BASE teacher {TEACHER_HF_ID} (bf16)...", flush=True)
    model, tok, rev_sha = PB._load_model_bf16(TEACHER_HF_ID, hf_token=hf_token)
    dev = next(model.parameters()).device
    tok_A = tok.encode("Answer: Option A", add_special_tokens=False)[-1]
    tok_B = tok.encode("Answer: Option B", add_special_tokens=False)[-1]

    def _mk_pair(r, pref=""):
        p_ab = pref + SBC.R2_PROMPT_TEMPLATE.format(anchor=r["query"], cand_a=r["analogy"], cand_b=r["distractor"])
        p_ba = pref + SBC.R2_PROMPT_TEMPLATE.format(anchor=r["query"], cand_a=r["distractor"], cand_b=r["analogy"])
        return (SBC._encode_native(tok, p_ab), SBC._encode_native(tok, p_ba))

    # 1) Fit items zero-shot
    fit_pairs_z = [_mk_pair(rows[int(i)]) for i in fit_idx.tolist()]
    sc_fit_z = I159._score_pairs_exact_b1(model, fit_pairs_z, tok_A, tok_B, dev, use_bf16=True)
    fit_p_zero = _sigmoid(sc_fit_z["margin"])

    # 2) Fit items k=4 few-shot (from disjoint other fit items)
    fit_pairs_fs = []
    for i in fit_idx.tolist():
        exs = _select_fit_k4_examples_for_item(rows, fit_idx, int(i))
        pref = "".join(I159._format_example(e["query"], e["cand_a"], e["cand_b"], e["ans"]) for e in exs)
        fit_pairs_fs.append(_mk_pair(rows[int(i)], pref=pref))
    sc_fit_fs = I159._score_pairs_exact_b1(model, fit_pairs_fs, tok_A, tok_B, dev, use_bf16=True)
    fit_p_fs4 = _sigmoid(sc_fit_fs["margin"])

    # 3) Test items zero-shot (596 ARN, 360 SA, 600 Item 108d)
    test_pairs = [_mk_pair(rows[int(i)]) for i in test_idx.tolist()]
    sc_test = I159._score_pairs_exact_b1(model, test_pairs, tok_A, tok_B, dev, use_bf16=True)
    sa_pairs = SBC._load_storyanalogy_native(args.storyanalogy_json, tok)
    sc_sa = I159._score_pairs_exact_b1(model, sa_pairs, tok_A, tok_B, dev, use_bf16=True)
    p108d_pairs, is_adv_108d = I157._load_108d_prompts_native(args.manifest_108d_json, args.aft_json, tok, nl_prefix=False)
    sc_108d = I159._score_pairs_exact_b1(model, p108d_pairs, tok_A, tok_B, dev, use_bf16=True)

    fit_cats = np.array([rows[int(i)]["category"] for i in fit_idx])
    fit_stats_z = _compute_fit_label_stats(fit_p_zero, sc_fit_z["margin"], fit_cats)
    fit_stats_fs = _compute_fit_label_stats(fit_p_fs4, sc_fit_fs["margin"], fit_cats)
    print(f"[ITEM162] FIT_LABEL_STATS teacher_zero   : {json.dumps(fit_stats_z)}", flush=True)
    print(f"[ITEM162] FIT_LABEL_STATS teacher_fewshot: {json.dumps(fit_stats_fs)}", flush=True)

    test_cats = np.array([rows[int(i)]["category"] for i in test_idx])
    print(
        f"[ITEM162] BASE teacher {TEACHER_KEY} (bf16) | fit_z={sc_fit_z['hit'].mean():.4f} fit_fs4={sc_fit_fs['hit'].mean():.4f} | "
        f"test_tot={sc_test['hit'].mean():.4f} fvn={sc_test['hit'][test_cats=='far_vs_near'].mean():.4f} fvf={sc_test['hit'][test_cats=='far_vs_far'].mean():.4f} | "
        f"SA={sc_sa['hit'].mean():.4f} 108d_all={sc_108d['hit'].mean():.4f} 108d_adv={sc_108d['hit'][is_adv_108d].mean():.4f} elapsed_s={time.time()-t0:.1f}",
        flush=True,
    )

    out_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_npz,
        teacher_hf_id=np.array(TEACHER_HF_ID),
        teacher_rev_sha=np.array(rev_sha),
        split_mask_sha256=np.array(split_meta["split_sha256"]),
        fit_idx=fit_idx.astype(np.int32),
        test_idx=test_idx.astype(np.int32),
        fit_first_is_analogy=first_is_analogy[fit_idx].astype(np.uint8),
        fit_margin_zero=sc_fit_z["margin"].astype(np.float32),
        fit_p_zero=fit_p_zero.astype(np.float32),
        fit_margin_fs4=sc_fit_fs["margin"].astype(np.float32),
        fit_p_fs4=fit_p_fs4.astype(np.float32),
        test_arn_hit=sc_test["hit"].astype(np.float32),
        test_arn_cd=sc_test["cd"].astype(np.float32),
        test_arn_pA_ab=np.array(sc_test["pA_ord_ab"]),
        test_arn_pA_ba=np.array(sc_test["pA_ord_ba"]),
        sa_hit=sc_sa["hit"].astype(np.float32),
        h108_hit=sc_108d["hit"].astype(np.float32),
        h108_is_adv=is_adv_108d.astype(np.uint8),
    )
    del model, tok
    gc.collect()
    torch.cuda.empty_cache()
    print(f"[ITEM162] teacher pack SAVED {out_npz.name} sha={_sha256_file(out_npz)[:12]}", flush=True)
    return out_npz


def _gap_closed(student_arm: float, student_base: float, teacher_val: float) -> float | None:
    gap = float(teacher_val - student_base)
    if abs(gap) < 1e-6:
        return None
    return round(float((student_arm - student_base) / gap), 5)


@torch.no_grad()
def _score_pairs_exact_b1_with_orders(model, pairs: list[tuple[list[int], list[int]]], tok_A: int, tok_B: int, dev, use_bf16: bool) -> dict:
    """Exact B=1 forward passes matching `I159._score_pairs_exact_b1`, ALSO returning `same_story`
    (chose the same story in both orders: `(diff_ab > 0) != (diff_ba > 0)`) and `same_story_correct`
    for Referee 2026-12-01 11:55 PT Section B reporting."""
    model.eval()
    n = len(pairs)
    diff_ab = np.empty(n, dtype=np.float64)
    diff_ba = np.empty(n, dtype=np.float64)
    for i, (ids_ab, ids_ba) in enumerate(pairs):
        for j, ids in enumerate((ids_ab, ids_ba)):
            inp = torch.tensor([ids], dtype=torch.long, device=dev)
            if use_bf16:
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    lg = model(input_ids=inp, use_cache=False).logits[0, -1].float()
            else:
                lg = model(input_ids=inp, use_cache=False).logits[0, -1].float()
            d_ab = float(lg[tok_A].item() - lg[tok_B].item())
            if j == 0:
                diff_ab[i] = d_ab
            else:
                diff_ba[i] = d_ab
            del inp
    m_ord1 = diff_ab
    m_ord2 = -diff_ba
    order_avg_margin = 0.5 * (m_ord1 + m_ord2)
    hit = (order_avg_margin > 0.0).astype(np.float64)
    cd_both_right = ((m_ord1 > 0.0) & (m_ord2 > 0.0)).astype(np.float64)
    same_story = ((diff_ab > 0.0) != (diff_ba > 0.0)).astype(np.float64)
    per_prompt_hit = 0.5 * ((diff_ab > 0.0).astype(np.float64) + (diff_ba < 0.0).astype(np.float64))
    pA_ord1 = float((diff_ab > 0.0).mean())
    pA_ord2 = float((diff_ba > 0.0).mean())
    return {
        "hit": hit,
        "margin": order_avg_margin,
        "diff_ab": diff_ab,
        "diff_ba": diff_ba,
        "cd": cd_both_right,
        "same_story": same_story,
        "same_story_correct": cd_both_right,
        "per_prompt_hit": per_prompt_hit,
        "pA_ord_ab": round(pA_ord1, 5),
        "pA_ord_ba": round(pA_ord2, 5),
        "pA_mean": round(0.5 * (pA_ord1 + pA_ord2), 5),
    }


def _summarize_section_D_arn(evs: list[dict], test_cats: np.ndarray) -> dict:
    """Referee 2026-12-01 12:50 PT Section D: for every ARN table (total + 4 partitions), report
    P(A), content-answered share (same story in both orders), and per-prompt accuracy beside order-averaged score."""
    def _one(mask: np.ndarray) -> dict:
        pA_s = [float(0.5 * ((e["arn"]["diff_ab"][mask] > 0.0).mean() + (e["arn"]["diff_ba"][mask] > 0.0).mean())) for e in evs]
        ss_s = [float(e["arn"]["same_story"][mask].mean()) for e in evs]
        pph_s = [float(e["arn"]["per_prompt_hit"][mask].mean()) for e in evs]
        oah_s = [float(e["arn"]["hit"][mask].mean()) for e in evs]
        return {
            "n": int(mask.sum()),
            "pA": round(float(np.mean(pA_s)), 5),
            "content_answered_share": round(float(np.mean(ss_s)), 5),
            "per_prompt_acc": round(float(np.mean(pph_s)), 5),
            "order_avg_acc": round(float(np.mean(oah_s)), 5),
        }
    out = {"total": _one(np.ones(len(test_cats), dtype=bool))}
    for p in PARTITIONS:
        out[p] = _one(test_cats == p)
    return out


def _summarize_content_answered_refB(
    evs: list[dict],
    base_ev: dict | None,
    test_cats: np.ndarray,
    tag: str,
) -> dict:
    """Referee 2026-12-01 11:55 PT Section B: for far_vs_near and far_vs_far, report the share of
    items answered by content (same story chosen in both orders) and accuracy among those items."""
    out = {}
    n_seeds = len(evs)
    for part in ("far_vs_near", "far_vs_far"):
        m = (test_cats == part)
        n_p = int(m.sum())
        ss_seeds = [e["arn"]["same_story"][m].astype(np.float64) for e in evs]
        sc_seeds = [e["arn"]["same_story_correct"][m].astype(np.float64) for e in evs]
        ss_mean_item = np.mean(ss_seeds, axis=0)
        share_per_seed = [float(x.mean()) for x in ss_seeds]
        acc_per_seed = [float(c.sum() / d.sum()) if d.sum() > 0 else float("nan") for c, d in zip(sc_seeds, ss_seeds)]
        valid_acc = [x for x in acc_per_seed if not np.isnan(x)]
        item_c = np.sum(sc_seeds, axis=0)
        item_d = np.sum(ss_seeds, axis=0)
        tot_c, tot_d = int(item_c.sum()), int(item_d.sum())
        # Item-cluster 10k bootstrap for pooled content-answered accuracy
        rng = np.random.default_rng(_det_seed(f"162|refB|{tag}|{part}|acc"))
        idx_b = rng.integers(0, n_p, size=(10000, n_p))
        den_b = item_d[idx_b].sum(axis=1)
        num_b = item_c[idx_b].sum(axis=1)
        ok_b = den_b > 0
        if ok_b.any():
            rat_b = num_b[ok_b] / den_b[ok_b]
            acc_ci = [round(float(np.quantile(rat_b, 0.025)), 5), round(float(np.quantile(rat_b, 0.975)), 5)]
        else:
            acc_ci = [None, None]
        rec = {
            "n_items": n_p,
            "content_answered_share": round(float(np.mean(share_per_seed)), 5),
            "content_answered_share_sd": round(float(np.std(share_per_seed, ddof=1)), 5) if n_seeds > 1 else 0.0,
            "mean_content_answered_count": round(float(tot_d / n_seeds), 2),
            "acc_among_content_answered_pooled": round(float(tot_c / tot_d), 5) if tot_d > 0 else None,
            "acc_among_content_answered_ci95": acc_ci,
            "acc_among_content_answered_seed_mean": round(float(np.mean(valid_acc)), 5) if valid_acc else None,
            "pooled_correct_over_content_answered": f"{tot_c}/{tot_d}",
        }
        if base_ev is not None:
            b_ss = base_ev["arn"]["same_story"][m].astype(np.float64)
            rec["content_answered_share_vs_base"] = S0._paired_boot_diff_ci(ss_mean_item, b_ss, _det_seed(f"162|refB|{tag}|{part}|cd_b"))
        out[part] = rec
    return out


def _eval_student_suite(
    model,
    test_arn_pairs: list,
    sa_pairs: list,
    p108d_pairs: list,
    tok_A: int,
    tok_B: int,
    dev,
    use_bf16: bool,
    nll_eval_fn,
) -> dict:
    sc_arn = _score_pairs_exact_b1_with_orders(model, test_arn_pairs, tok_A, tok_B, dev, use_bf16=use_bf16)
    sc_sa = _score_pairs_exact_b1_with_orders(model, sa_pairs, tok_A, tok_B, dev, use_bf16=use_bf16)
    sc_108 = _score_pairs_exact_b1_with_orders(model, p108d_pairs, tok_A, tok_B, dev, use_bf16=use_bf16)
    nll = nll_eval_fn()
    return {"arn": sc_arn, "sa": sc_sa, "h108": sc_108, "nll": nll}


def _train_copy_one_seed(
    student_kind: str,
    model,
    layers,
    fit_pairs: list[tuple[list[int], list[int]]],
    p_true_vec: np.ndarray,
    tok_A: int,
    tok_B: int,
    replay_seqs: np.ndarray,
    prompt_lens: np.ndarray,
    pad_id: int,
    dev,
    seed: int,
    add_t1bw25: bool = False,
    shuf_jpl: bool = False,
    jpl_pack: dict | None = None,
):
    """Train one seed of Item 162 (`e4b` bf16 or `qwen06b` fp32):
       3 passes over 268 fit items x 2 orders = 536 instances (batch=4 accum -> 402 steps),
       2-token soft-label CE at answer position + replay KL (beta=1.0), plus optional B7 T1bw25 JPL (jpl_w=0.40)."""
    t0 = time.time()
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    use_bf16 = (student_kind == "e4b")

    for p in model.parameters():
        p.requires_grad_(False)
    if student_kind == "e4b":
        wrappers, lora_params = S4._attach_e4b_lora(layers, rank=16)
        def _set_lora(on: bool):
            for _, _, _, w in wrappers:
                w.active_scale = w.scale if on else 0.0
        def _detach():
            S4._detach_e4b_lora(wrappers)
        def _extract_state():
            return {n: {"lora_A": w.lora_A.detach().cpu(), "lora_B": w.lora_B.detach().cpu(), "scale": float(w.scale)} for n, _, _, w in wrappers}
    else:
        p2 = I102.p2
        wrappers, lora_params, orig_scales = [], [], []
        for li in p2.ACTIVE_LAYERS:
            layer = model.model.layers[li]
            for mname, parent, attr in (("o_proj", layer.self_attn, "o_proj"), ("down_proj", layer.mlp, "down_proj")):
                w = p2.ToggleLoRALinear(getattr(parent, attr), r=16, alpha=16.0)
                setattr(parent, attr, w)
                wrappers.append((f"L{li}.{mname}", parent, attr, w))
                lora_params.extend([w.lora_A, w.lora_B])
                orig_scales.append(float(w.scale))
        def _set_lora(on: bool):
            for (_, _, _, w), sc0 in zip(wrappers, orig_scales):
                w.scale = sc0 if on else 0.0
        def _detach():
            for _, parent, attr, w in wrappers:
                setattr(parent, attr, w.base)
        def _extract_state():
            return {n: {"lora_A": w.lora_A.detach().cpu(), "lora_B": w.lora_B.detach().cpu(), "scale": float(sc0)} for (n, _, _, w), sc0 in zip(wrappers, orig_scales)}

    # Optional B7: pre-warm frozen T1bw25 heads (alpha=0.25, gamma=0.02)
    jpl_heads = None
    jpl_tgts = None
    jpl_perm = None
    jpl_cur = 0
    jpl_rng = np.random.default_rng(seed + 44000)
    if add_t1bw25:
        assert jpl_pack is not None
        t153_npz = jpl_pack["t153_npz"]
        jpl_tgts, _ = I154._build_whitened_t1bw_targets(t153_npz, is_shuf=bool(shuf_jpl), seed=seed, alpha=0.25, gamma=0.02)
        d_in = int(model.get_input_embeddings().weight.shape[1])
        jpl_heads = {d: S4.DiscardableHead(d_in=d_in, d_hid=512, d_out=256).to(dev) for d in I102.DEPTHS}
        _set_lora(False)
        depth_to_blk = S4.E4B_DEPTH_TO_BLOCK if student_kind == "e4b" else I102.DEPTH_TO_BLOCK
        tr_seqs, tr_pts, tr_pts_off, pool_j = jpl_pack["tr_seqs"], jpl_pack["tr_pts"], jpl_pack["tr_pts_off"], jpl_pack["train_pass_idx"]
        pw_idx = np.random.default_rng(seed + 888).choice(pool_j, size=min(240, len(pool_j)), replace=False)
        dh_c, dz_c = {d: [] for d in I102.DEPTHS}, {d: [] for d in I102.DEPTHS}
        cap = {}
        hks = [layers[depth_to_blk[d]].register_forward_hook(lambda _m, _i, o, dd=d: cap.__setitem__(dd, (o[0] if isinstance(o, tuple) else o).detach())) for d in I102.DEPTHS]
        try:
            with torch.no_grad():
                for pi in pw_idx.tolist():
                    ids, pts = tr_seqs[pi], tr_pts[pi]
                    if len(ids) < 8 or len(pts) < 3:
                        continue
                    inp = torch.tensor([ids], dtype=torch.long, device=dev)
                    cap.clear()
                    if use_bf16:
                        with torch.autocast("cuda", dtype=torch.bfloat16):
                            PB._forward_hidden_only(model, inp, torch.ones_like(inp))
                    else:
                        model(input_ids=inp, use_cache=False)
                    p0, p1 = int(tr_pts_off[pi]), int(tr_pts_off[pi + 1])
                    for d in I102.DEPTHS:
                        hp = cap[d][0, pts, :].float().cpu()
                        dh_c[d].append(hp[1:] - hp[:-1])
                        zp = torch.from_numpy(jpl_tgts[d][p0:p1])
                        dz_c[d].append(zp[1:] - zp[:-1])
                    del inp
        finally:
            for hk in hks:
                hk.remove()
        for d in I102.DEPTHS:
            Xd, Yd = torch.cat(dh_c[d], 0).to(dev), torch.cat(dz_c[d], 0).to(dev)
            oh = torch.optim.AdamW(jpl_heads[d].parameters(), lr=2.5e-3, weight_decay=0.01)
            for _ in range(250):
                oh.zero_grad(set_to_none=True)
                pr = jpl_heads[d](Xd)
                ls = (1.0 - F.cosine_similarity(pr, Yd, dim=-1).mean()) + F.mse_loss(F.normalize(pr, dim=-1), F.normalize(Yd, dim=-1))
                ls.backward()
                oh.step()
            jpl_heads[d].eval()
            for pm in jpl_heads[d].parameters():
                pm.requires_grad_(False)
            del Xd, Yd, oh
        jpl_perm = jpl_rng.permutation(pool_j)

    # Build 536 (ids, p_A, p_B) training instances across both orders of the 268 fit items
    instances = []
    for i, ((ids_ab, ids_ba), pt) in enumerate(zip(fit_pairs, p_true_vec.tolist())):
        instances.append((ids_ab, float(pt), float(1.0 - pt)))
        instances.append((ids_ba, float(1.0 - pt), float(pt)))
    assert len(instances) == 536

    rng = np.random.default_rng(seed)
    r_rng = np.random.default_rng(seed + 77700)
    r_perm = r_rng.permutation(len(replay_seqs))
    r_cur = 0
    schedule = []
    for _ep in range(N_EPOCHS):
        ep_perm = rng.permutation(len(instances)).tolist()
        schedule.extend(ep_perm)
    n_steps = len(schedule) // 4  # 3 * 536 / 4 = 402 steps

    opt = torch.optim.AdamW(lora_params, lr=LR, weight_decay=0.01, betas=(0.9, 0.95))
    ce0 = ce_end = kl0 = kl_end = None
    try:
        model.train()
        for step in range(n_steps):
            frac = step / max(1, n_steps - 1)
            lr_mul = min(1.0, (step + 1) / float(WARMUP_STEPS)) * (0.15 + 0.85 * 0.5 * (1.0 + math.cos(math.pi * frac)))
            opt.param_groups[0]["lr"] = LR * lr_mul
            opt.zero_grad(set_to_none=True)

            # 1) Answer-position 2-token soft-label CE over 4 instances (B=1 accum for exact PAD safety)
            _set_lora(True)
            step_ce = 0.0
            for bi in range(4):
                ids, pA, pB = instances[schedule[step * 4 + bi]]
                inp = torch.tensor([ids], dtype=torch.long, device=dev)
                if use_bf16:
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        lg_last = model(input_ids=inp, use_cache=False).logits[0, -1, :].float()
                else:
                    lg_last = model(input_ids=inp, use_cache=False).logits[0, -1, :].float()
                two_lg = torch.stack([lg_last[tok_A], lg_last[tok_B]], dim=0)
                lp2 = F.log_softmax(two_lg, dim=0)
                ce_v = -(pA * lp2[0] + pB * lp2[1])
                (ce_v / 4.0).backward()
                step_ce += float(ce_v.item()) / 4.0
                del inp, lg_last, two_lg, lp2, ce_v

            # 2) Replay-buffer KL anchor (beta = 1.0) over 4 untouched continuations (B=1 accum)
            if r_cur + 4 > len(r_perm):
                r_perm, r_cur = r_rng.permutation(len(replay_seqs)), 0
            r_idxs = r_perm[r_cur : r_cur + 4]
            r_cur += 4
            step_kl = 0.0
            for ri in r_idxs.tolist():
                row_np = replay_seqs[ri].astype(np.int64)
                pl = int(prompt_lens[ri])
                valid_len = int(np.sum(row_np != pad_id))
                if valid_len <= pl + 1:
                    continue
                r_inp = torch.tensor([row_np[:valid_len].tolist()], dtype=torch.long, device=dev)
                _set_lora(False)
                with torch.no_grad():
                    if use_bf16:
                        with torch.autocast("cuda", dtype=torch.bfloat16):
                            b_lg = model(input_ids=r_inp, use_cache=False).logits[0, pl - 1 : valid_len - 1, :].float()
                    else:
                        b_lg = model(input_ids=r_inp, use_cache=False).logits[0, pl - 1 : valid_len - 1, :].float()
                    b_logp = F.log_softmax(b_lg, dim=-1)
                    b_p = b_logp.exp()
                del b_lg
                _set_lora(True)
                if use_bf16:
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        a_lg = model(input_ids=r_inp, use_cache=False).logits[0, pl - 1 : valid_len - 1, :].float()
                else:
                    a_lg = model(input_ids=r_inp, use_cache=False).logits[0, pl - 1 : valid_len - 1, :].float()
                a_logp = F.log_softmax(a_lg, dim=-1)
                kl_v = (b_p * (b_logp - a_logp)).sum(dim=-1).mean()
                if step == 0:
                    assert float(kl_v.item()) < 1e-4, f"Expected step-0 KL==0, got {kl_v.item()}"
                (BETA_KL * kl_v / 4.0).backward()
                step_kl += float(kl_v.item()) / 4.0
                del r_inp, b_logp, b_p, a_lg, a_logp, kl_v

            # 3) Optional B7: add T1bw25 shape loss (jpl_w = 0.40) over 4 training passages
            if add_t1bw25:
                depth_to_blk = S4.E4B_DEPTH_TO_BLOCK if student_kind == "e4b" else I102.DEPTH_TO_BLOCK
                tr_seqs, tr_pts, tr_pts_off, pool_j = jpl_pack["tr_seqs"], jpl_pack["tr_pts"], jpl_pack["tr_pts_off"], jpl_pack["train_pass_idx"]
                n_j = 0
                while n_j < 4:
                    if jpl_cur >= len(jpl_perm):
                        jpl_perm, jpl_cur = jpl_rng.permutation(pool_j), 0
                    pi = int(jpl_perm[jpl_cur]); jpl_cur += 1
                    ids, pts = tr_seqs[pi], tr_pts[pi]
                    if len(ids) < 8 or len(pts) < 3:
                        continue
                    inp = torch.tensor([ids], dtype=torch.long, device=dev)
                    p0, p1 = int(tr_pts_off[pi]), int(tr_pts_off[pi + 1])
                    cap = {}
                    hks = [layers[depth_to_blk[d]].register_forward_hook(lambda _m, _i, o, dd=d: cap.__setitem__(dd, o[0] if isinstance(o, tuple) else o)) for d in I102.DEPTHS]
                    try:
                        if use_bf16:
                            with torch.autocast("cuda", dtype=torch.bfloat16):
                                PB._forward_hidden_only(model, inp, torch.ones_like(inp))
                        else:
                            model(input_ids=inp, use_cache=False)
                        j_loss = inp.new_tensor(0.0, dtype=torch.float32)
                        for d in I102.DEPTHS:
                            hp = cap[d][0, pts, :].float()
                            dh = hp[1:] - hp[:-1]
                            zp = torch.from_numpy(jpl_tgts[d][p0:p1]).to(dev)
                            dz = zp[1:] - zp[:-1]
                            pr = jpl_heads[d](dh)
                            j_loss = j_loss + ((1.0 - F.cosine_similarity(pr, dz, dim=-1).mean()) + F.mse_loss(F.normalize(pr, dim=-1), F.normalize(dz, dim=-1))) / 4.0
                        (JPL_W_B7 * j_loss / 4.0).backward()
                    finally:
                        for hk in hks:
                            hk.remove()
                        cap.clear()
                        del inp
                    n_j += 1

            torch.nn.utils.clip_grad_norm_(lora_params, 1.0)
            opt.step()
            if step == 0:
                ce0, kl0 = step_ce, step_kl
            ce_end, kl_end = step_ce, step_kl

        state = _extract_state()
    finally:
        _detach()
        if jpl_heads is not None:
            del jpl_heads
        del opt
        torch.cuda.empty_cache()

    fro = math.sqrt(sum(float((v["lora_B"].float() @ v["lora_A"].float()).pow(2).sum().item()) * (v["scale"] ** 2) for v in state.values()))
    return state, {
        "seed": int(seed), "ce_step0": round(ce0, 6), "ce_final": round(ce_end, 6),
        "kl_step0": round(kl0, 6), "kl_final": round(kl_end, 6), "fro": round(fro, 5),
        "add_t1bw25_B7": bool(add_t1bw25), "elapsed_sec": round(time.time() - t0, 1),
    }


def _summarize_student_arm(
    arm_name: str,
    evs: list[dict],
    dgs: list[dict],
    base_ev: dict,
    shuf_evs: list[dict] | None,
    teacher_ref: dict,
    test_cats: np.ndarray,
    is_adv_108d: np.ndarray,
    prec_str: str,
) -> dict:
    arn_h = np.mean([e["arn"]["hit"] for e in evs], axis=0)
    arn_cd = np.mean([e["arn"]["cd"] for e in evs], axis=0)
    sa_h = np.mean([e["sa"]["hit"] for e in evs], axis=0)
    h108 = np.mean([e["h108"]["hit"] for e in evs], axis=0)

    b_arn = base_ev["arn"]["hit"]
    b_sa = base_ev["sa"]["hit"]
    b_108 = base_ev["h108"]["hit"]

    s_arn = np.mean([e["arn"]["hit"] for e in shuf_evs], axis=0) if shuf_evs is not None else None
    s_sa = np.mean([e["sa"]["hit"] for e in shuf_evs], axis=0) if shuf_evs is not None else None
    s_108 = np.mean([e["h108"]["hit"] for e in shuf_evs], axis=0) if shuf_evs is not None else None

    masks = {p: (test_cats == p) for p in PARTITIONS}
    by_p = {}
    content_answered_refB = _summarize_content_answered_refB(evs, base_ev, test_cats, arm_name)
    for p in PARTITIONS:
        m = masks[p]
        val = float(arn_h[m].mean())
        rec_p = {
            "acc": round(val, 5),
            "vs_base": S0._paired_boot_diff_ci(arn_h[m], b_arn[m], _det_seed(f"162|{arm_name}|{p}|b")),
            "gap_closed_vs_teacher": _gap_closed(val, float(b_arn[m].mean()), teacher_ref["arn_by_partition"][p]),
        }
        if s_arn is not None:
            rec_p["vs_shuffled"] = S0._paired_boot_diff_ci(arn_h[m], s_arn[m], _det_seed(f"162|{arm_name}|{p}|s"))
        if p in ("far_vs_near", "far_vs_far"):
            rec_p["content_answered_refB"] = content_answered_refB[p]
        if p == "far_vs_far":
            # Referee 2026-12-01 11:35 PT Section D + 11:55 PT Section B:
            # Replace "moved toward chance" with "less lure-following" vs "noisier".
            vs_ch = S0._paired_boot_diff_ci(arn_h[m], np.full(int(m.sum()), 0.5, dtype=np.float64), _det_seed(f"162|{arm_name}|fvf|ch05"))
            ci_abs = [round(0.5 + vs_ch["ci95"][0], 5), round(0.5 + vs_ch["ci95"][1], 5)]
            gained = bool(rec_p["vs_base"]["sig_gt_0"])
            cd_fell = bool(content_answered_refB["far_vs_far"]["content_answered_share_vs_base"]["sig_lt_0"])
            if cd_fell and val <= 0.50:
                lbl_ch = "noisier"
            elif cd_fell and val > 0.50:
                lbl_ch = "above_0p50_noisier"
            elif val > 0.50:
                lbl_ch = "above_0p50_ci_gt_0p50" if ci_abs[0] > 0.50 else "above_0p50_ci_includes_0p50"
            elif gained:
                lbl_ch = "less lure-following"
            else:
                lbl_ch = "at_or_below_0p50_no_gain"
            rec_p["vs_chance_0p50"] = {
                "acc": round(val, 5),
                "acc_ci95": ci_abs,
                "ends_above_0p50": bool(val > 0.50),
                "ci95_excludes_0p50_above": bool(ci_abs[0] > 0.50),
                "is_less_lure_following": bool((val <= 0.50) and gained and (not cd_fell)),
                "is_noisier": bool(cd_fell),
                "label": lbl_ch,
            }
            rec_p["teacher_zero_fvf_fit_vs_test_ref"] = "teacher zero-shot far_vs_far: 42/61 (0.68852) fit, 87/168 (0.51786) test (split by 3-story overlap)"
        by_p[p] = rec_p

    nvf_m = masks["near_vs_far"]
    tot_val = float(arn_h.mean())
    sa_val = float(sa_h.mean())
    h108_all_val = float(h108.mean())
    h108_adv_val = float(h108[is_adv_108d].mean())

    nll_vs_base = {}
    for k_n in base_ev["nll"]:
        ds = [float(e["nll"][k_n] - base_ev["nll"][k_n]) for e in evs]
        nll_vs_base[k_n] = {"delta_cv2_mean": round(float(np.mean(ds)), 6), "seed_t_ci95": I102._five_seed_t_ci(ds)}

    out = {
        "precision": prec_str,
        "fro_mean": round(float(np.mean([d["fro"] for d in dgs])), 4),
        "kl_on_mean": round(float(np.mean([d["kl_on"] for d in dgs])), 6),
        "toggle_guards_all_passed": all(d["off_max_diff"] < 1e-4 for d in dgs),
        "section_D_arn_actual_vs_order_avg": _summarize_section_D_arn(evs, test_cats),
        "arn_test_596": {
            "by_partition": by_p,
            "total": {
                "acc": round(tot_val, 5),
                "vs_base": S0._paired_boot_diff_ci(arn_h, b_arn, _det_seed(f"162|{arm_name}|tot|b")),
                "vs_shuffled": (S0._paired_boot_diff_ci(arn_h, s_arn, _det_seed(f"162|{arm_name}|tot|s")) if s_arn is not None else None),
                "gap_closed_vs_teacher": _gap_closed(tot_val, float(b_arn.mean()), teacher_ref["arn_total"]),
            },
            "surface_slope": round(float(by_p["near_vs_far"]["acc"] - by_p["far_vs_near"]["acc"]), 5),
            "pA_mean": round(float(np.mean([e["arn"]["pA_mean"] for e in evs])), 5),
            "cd_nvf_rate": round(float(arn_cd[nvf_m].mean()), 5),
            "cd_nvf_mean_count": round(float(arn_cd[nvf_m].sum()), 2),
            "cd_nvf_total": int(nvf_m.sum()),
            "cd_all_rate": round(float(arn_cd.mean()), 5),
        },
        "storyanalogy_360": {
            "acc": round(sa_val, 5),
            "vs_base": S0._paired_boot_diff_ci(sa_h, b_sa, _det_seed(f"162|{arm_name}|sa|b")),
            "vs_shuffled": (S0._paired_boot_diff_ci(sa_h, s_sa, _det_seed(f"162|{arm_name}|sa|s")) if s_sa is not None else None),
            "gap_closed_vs_teacher": _gap_closed(sa_val, float(b_sa.mean()), teacher_ref["storyanalogy_acc"]),
        },
        "item108d_600": {
            "all_acc": round(h108_all_val, 5),
            "all_vs_base": S0._paired_boot_diff_ci(h108, b_108, _det_seed(f"162|{arm_name}|108a|b")),
            "all_vs_shuffled": (S0._paired_boot_diff_ci(h108, s_108, _det_seed(f"162|{arm_name}|108a|s")) if s_108 is not None else None),
            "adv_acc": round(h108_adv_val, 5),
            "adv_vs_base": S0._paired_boot_diff_ci(h108[is_adv_108d], b_108[is_adv_108d], _det_seed(f"162|{arm_name}|108v|b")),
            "adv_vs_shuffled": (S0._paired_boot_diff_ci(h108[is_adv_108d], s_108[is_adv_108d], _det_seed(f"162|{arm_name}|108v|s")) if s_108 is not None else None),
        },
        "nll_vs_base": nll_vs_base,
    }

    # Evaluate locked Section B6 reading if shuf_evs provided
    if s_arn is not None:
        far_pass = (
            (by_p["far_vs_near"]["vs_base"]["sig_gt_0"] and by_p["far_vs_near"]["vs_shuffled"]["sig_gt_0"])
            or (by_p["far_vs_far"]["vs_base"]["sig_gt_0"] and by_p["far_vs_far"]["vs_shuffled"]["sig_gt_0"])
        )
        near_pass = (
            (by_p["near_vs_far"]["vs_base"]["sig_gt_0"] and by_p["near_vs_far"]["vs_shuffled"]["sig_gt_0"])
            or (by_p["near_vs_near"]["vs_base"]["sig_gt_0"] and by_p["near_vs_near"]["vs_shuffled"]["sig_gt_0"])
        )
        xfer_pass = (
            (out["storyanalogy_360"]["vs_base"]["sig_gt_0"] and out["storyanalogy_360"]["vs_shuffled"]["sig_gt_0"])
            or (out["item108d_600"]["all_vs_base"]["sig_gt_0"] and out["item108d_600"]["all_vs_shuffled"]["sig_gt_0"])
            or (out["item108d_600"]["adv_vs_base"]["sig_gt_0"] and out["item108d_600"]["adv_vs_shuffled"]["sig_gt_0"])
        )
        nll_damaged = any(v["seed_t_ci95"]["sig_gt_0"] for k, v in nll_vs_base.items() if k in ("wm", "wm234", "brand_new", "bn"))
        b6_met = bool(far_pass and xfer_pass and (not nll_damaged))
        if b6_met:
            b6_verdict = "student rises"
        elif near_pass and (not far_pass):
            b6_verdict = "surface rule learned"
        else:
            b6_verdict = "B6 criterion not met"
        out["reading_B6"] = {
            "far_partition_beats_base_and_shuf": bool(far_pass),
            "near_partition_beats_base_and_shuf": bool(near_pass),
            "storyanalogy_or_108d_beats_base_and_shuf": bool(xfer_pass),
            "nll_damage_detected": bool(nll_damaged),
            "B6_criterion_met": b6_met,
            "verdict": b6_verdict,
        }
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["extract_teacher", "train_e4b", "train_qwen06b"], required=True)
    ap.add_argument("--arn-csv", type=Path, required=True)
    ap.add_argument("--storyanalogy-json", type=Path, required=True)
    ap.add_argument("--manifest-108d-json", type=Path, required=True)
    ap.add_argument("--aft-json", type=Path, required=True)
    ap.add_argument("--teacher-pack-npz", type=Path, required=True)
    ap.add_argument("--item153-targets-npz", type=Path, default=None, help="Required if B7 triggers")
    ap.add_argument("--segs-json", type=Path, default=None, help="Required for E4B B7 or E4B replay buffer")
    ap.add_argument("--eval-donors-npz", type=Path, default=None)
    ap.add_argument("--brand-new-jsonl", type=Path, default=None)
    ap.add_argument("--exp263-dir", type=Path, default=I102.EXP263_DIR)
    ap.add_argument("--replay-buffer-npz", type=Path, default=None)
    ap.add_argument("--unconditional-b7-arm-b", action="store_true", help="Referee 2026-12-01 12:50 PT Section C: run B7 on arm b + shuffled-shape-target twin unconditionally")
    ap.add_argument("--out-dir", type=Path, default=None)
    ap.add_argument("--out-json", type=Path, default=None)
    args = ap.parse_args()

    t0_all = time.time()
    hf_token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    if not hf_token and Path("/root/.cache/huggingface/token").exists():
        hf_token = Path("/root/.cache/huggingface/token").read_text(encoding="utf-8").strip()

    if args.mode == "extract_teacher":
        _extract_teacher_pack(args, hf_token)
        return

    assert args.teacher_pack_npz.exists(), f"Run --mode extract_teacher first; missing {args.teacher_pack_npz}"
    tpack = dict(np.load(args.teacher_pack_npz, allow_pickle=True))
    tpack_sha = _sha256_file(args.teacher_pack_npz)
    assert str(tpack["teacher_hf_id"]) == TEACHER_HF_ID

    t153_npz, t153_sha = None, None
    if args.item153_targets_npz is not None and args.item153_targets_npz.exists():
        t153_sha = _sha256_file(args.item153_targets_npz)
        assert t153_sha != FORBIDDEN_CHAT_TARGETS_SHA, "TEACHER RULE VIOLATION: forbidden chat pack 85e357c6!"
        t153_npz = dict(np.load(args.item153_targets_npz, allow_pickle=True))

    rows = _load_arn_rows_with_proverb(args.arn_csv)
    fit_idx, test_idx, split_meta = I156.build_strict_3story_disjoint_arn_split(rows)
    assert split_meta["split_sha256"] == str(tpack["split_mask_sha256"])
    test_cats = np.array([rows[int(i)]["category"] for i in test_idx])
    is_adv_108d = tpack["h108_is_adv"].astype(bool)

    _i159_k0_ref = {
        "total": 0.64597,
        "far_vs_near": 0.54032,
        "near_vs_far": 0.76404,
        "far_vs_far": 0.51786,
        "near_vs_near": 0.75397,
    }
    teacher_ref = {
        "teacher_hf_id": TEACHER_HF_ID,
        "teacher_rev_sha": str(tpack["teacher_rev_sha"]),
        "precision": "bfloat16",
        "arn_by_partition": {p: round(float(tpack["test_arn_hit"][test_cats == p].mean()), 5) for p in PARTITIONS},
        "arn_total": round(float(tpack["test_arn_hit"].mean()), 5),
        "arn_cd_nvf_rate": round(float(tpack["test_arn_cd"][test_cats == "near_vs_far"].mean()), 5),
        "storyanalogy_acc": round(float(tpack["sa_hit"].mean()), 5),
        "item108d_all_acc": round(float(tpack["h108_hit"].mean()), 5),
        "item108d_adv_acc": round(float(tpack["h108_hit"][is_adv_108d].mean()), 5),
    }
    teacher_ref["parity_vs_item159_k0_refC"] = {
        "total": {"item162": teacher_ref["arn_total"], "item159_k0": _i159_k0_ref["total"], "diff": round(teacher_ref["arn_total"] - _i159_k0_ref["total"], 5)},
        **{
            p: {
                "item162": teacher_ref["arn_by_partition"][p],
                "item159_k0": _i159_k0_ref[p],
                "diff": round(teacher_ref["arn_by_partition"][p] - _i159_k0_ref[p], 5),
            }
            for p in PARTITIONS
        },
        "exact_5decimal_match": (
            teacher_ref["arn_total"] == _i159_k0_ref["total"]
            and all(teacher_ref["arn_by_partition"][p] == _i159_k0_ref[p] for p in PARTITIONS)
        ),
    }

    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "adapters").mkdir(parents=True, exist_ok=True)
    student_kind = "e4b" if args.mode == "train_e4b" else "qwen06b"
    seeds = (101, 102, 103) if student_kind == "e4b" else (101, 102, 103, 104, 105)
    prec_str = "bfloat16" if student_kind == "e4b" else "float32"
    nl_pref = (student_kind == "qwen06b")  # B2: Qwen3-0.6B-Base fp32 + newline prefix!
    pref_str = "\n" if nl_pref else ""

    # Load student model, replay buffer, eval suites, & optional B7 jpl_pack
    jpl_pack = None
    if student_kind == "e4b":
        tok_ref = AutoTokenizer.from_pretrained(SBC.REF_TOKENIZER_ID, token=hf_token)
        model, tok, rev_sha = PB._load_model_bf16("google/gemma-4-E4B", hf_token=hf_token)
        dev = next(model.parameters()).device
        pad_id = int(tok.pad_token_id) if tok.pad_token_id is not None else int(tok.eos_token_id)
        layers, _ = PB._find_decoder_layers_and_embed(model)
        tok_A = tok.encode("Answer: Option A", add_special_tokens=False)[-1]
        tok_B = tok.encode("Answer: Option B", add_special_tokens=False)[-1]
        # Realign segs-json for replay buffer & B7
        segs_list = json.loads(args.segs_json.read_text(encoding="utf-8"))["segs"]
        native_req, bos_id, _, _, _ = PB._detect_native_bos_85(tok)
        tr_seqs, tr_pts, pts_off = [], [], [0]
        for segs in segs_list:
            txt = "".join(segs)
            enc = tok(txt, add_special_tokens=False, return_offsets_mapping=True)
            ids = ([int(bos_id)] if (native_req and bos_id is not None) else []) + [int(x) for x in enc["input_ids"]]
            shift = 1 if (native_req and bos_id is not None) else 0
            offs = enc["offset_mapping"]
            pts, acc_c = [], 0
            for sg in segs:
                acc_c += len(sg)
                ti = 0
                for j, (cs, ce) in enumerate(offs):
                    if ce <= acc_c:
                        ti = j
                    elif cs < acc_c:
                        ti = j
                        break
                pts.append(min(len(ids) - 1, ti + shift))
            tr_seqs.append(ids[:512]); tr_pts.append([min(511, p) for p in pts]); pts_off.append(pts_off[-1] + len(pts))
        tr_pts_off = np.array(pts_off, dtype=np.int64)
        replay_seqs, prompt_lens, train_pass_idx, replay_meta = I161._build_or_load_e4b_replay_buffer(model, tok, tr_seqs, args.replay_buffer_npz, dev)
        if t153_npz is not None:
            jpl_pack = {"t153_npz": t153_npz, "tr_seqs": tr_seqs, "tr_pts": tr_pts, "tr_pts_off": tr_pts_off, "train_pass_idx": train_pass_idx}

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
    else:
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

        dt = np.load(args.exp263_dir / "cache/test_s_frozen_donors_22_30_50.npz", allow_pickle=True)
        d_c = dict(np.load(args.exp263_dir.parent / "exp258_code_lattice/targets_qwen600m_code_lattice_30_50_70.npz", allow_pickle=True))
        d_m_eval = dict(np.load(args.exp263_dir / "cache/targets_myth_epic_31b_gpa_gcca.npz", allow_pickle=True))
        wm_f, wm_o = dt["wm_ev_ids_flat"], dt["wm_ev_ids_off"]
        wm_pf, wm_po = dt["wm_ev_pts_flat"], dt["wm_ev_pts_off"]
        wm380_seqs = [wm_f[int(wm_o[i]) : int(wm_o[i + 1])].astype(np.int64)[:512].tolist() for i in range(len(wm_o) - 1)]
        wm380_pts = [np.clip(wm_pf[int(wm_po[i]) : int(wm_po[i + 1])].astype(np.int64), 1, len(wm380_seqs[i]) - 1).tolist() for i in range(len(wm_o) - 1)]
        hm_f, hm_o = d_m_eval["ev_ids_flat"], d_m_eval["ev_ids_off"]
        hm_set = {tuple(hm_f[int(hm_o[i]) : int(hm_o[i + 1])].astype(np.int64)[:512].tolist()) for i in range(len(hm_o) - 1)}
        c234_idx = [i for i, s in enumerate(wm380_seqs) if tuple(s) in hm_set]
        wm234_seqs = [wm380_seqs[i] for i in c234_idx]
        wm234_pts = [wm380_pts[i] for i in c234_idx]
        wm234_slices = {"all_tokens": [np.ones(max(0, (len(sq) - 1) - int(pt[0])), dtype=bool) for sq, pt in zip(wm234_seqs, wm234_pts)]}
        lg_f, lg_o = dt["lg_ev_ids_flat"], dt["lg_ev_ids_off"]
        lg_pf, lg_po = dt["lg_ev_pts_flat"], dt["lg_ev_pts_off"]
        fl295_seqs = [lg_f[int(lg_o[i]) : int(lg_o[i + 1])].astype(np.int64)[:512].tolist() for i in range(len(lg_o) - 1)]
        fl295_pts = [np.clip(lg_pf[int(lg_po[i]) : int(lg_po[i + 1])].astype(np.int64), 1, len(fl295_seqs[i]) - 1).tolist() for i in range(len(lg_o) - 1)]
        fl_conc_masks, _ = I102.c234._build_formal_logic_conclusion_slices(fl295_seqs, fl295_pts, tok)
        fl_slices = {
            "all_tokens": [np.ones(max(0, (len(sq) - 1) - int(pt[0])), dtype=bool) for sq, pt in zip(fl295_seqs, fl295_pts)],
            "conclusion_tokens": fl_conc_masks["conclusion_tokens"],
        }
        bn_rows = [json.loads(l) for l in open(args.exp263_dir / "cache/brand_new_myths.jsonl") if l.strip()]
        bn_seqs = [tok.encode(r["text"], add_special_tokens=False) for r in bn_rows]
        bn_slices = {"all_tokens": [np.ones(len(s) - 1, dtype=bool) for s in bn_seqs]}
        ev_cf, ev_co = d_c["ev_ids_flat"], d_c["ev_ids_off"]
        code_seqs = [ev_cf[int(ev_co[i]) : int(ev_co[i + 1])].astype(np.int64).tolist() for i in range(len(ev_co) - 1)]
        code_slices = {"all_tokens": [np.ones(len(s) - 1, dtype=bool) for s in code_seqs]}
        guard_tuple = s1.capture_unwrapped_guard_logits(model, wm234_seqs, pad_id, dev)
        replay_seqs, prompt_lens, train_pass_idx, replay_meta = I148B._build_or_load_replay_buffer(model, tok, t153_npz, args.replay_buffer_npz, dev)
        if t153_npz is not None:
            ids_f, ids_o = t153_npz["tr_ids_flat"], t153_npz["tr_ids_off"]
            pts_f, pts_o = t153_npz["tr_pts_flat"], t153_npz["tr_pts_off"]
            tr_seqs_q = [ids_f[int(ids_o[i]) : int(ids_o[i + 1])].astype(np.int64)[:512].tolist() for i in range(len(ids_o) - 1)]
            tr_pts_q = [np.clip(pts_f[int(pts_o[i]) : int(pts_o[i + 1])].astype(np.int64), 0, len(tr_seqs_q[i]) - 1).tolist() for i in range(len(ids_o) - 1)]
            jpl_pack = {"t153_npz": t153_npz, "tr_seqs": tr_seqs_q, "tr_pts": tr_pts_q, "tr_pts_off": pts_o, "train_pass_idx": train_pass_idx}
        def _nll_fn():
            return {
                "wm234": I102.eval_nll_slices_fp32(model, wm234_seqs, wm234_pts, wm234_slices, pad_id, dev, 4)["slices"]["all_tokens"]["nll_cv2"],
                "fl_conc": I102.eval_nll_slices_fp32(model, fl295_seqs, fl295_pts, fl_slices, pad_id, dev, 4)["slices"]["conclusion_tokens"]["nll_cv2"],
                "brand_new": I102.eval_nll_slices_fp32(model, bn_seqs, None, bn_slices, pad_id, dev, 4)["slices"]["all_tokens"]["nll_cv2"],
                "code_eval": I102.eval_nll_slices_fp32(model, code_seqs, None, code_slices, pad_id, dev, 4)["slices"]["all_tokens"]["nll_cv2"],
            }

    # Build student prompts (exact newline prefix on Qwen06B per B2!)
    def _mk_s_pair(r):
        p_ab = pref_str + SBC.R2_PROMPT_TEMPLATE.format(anchor=r["query"], cand_a=r["analogy"], cand_b=r["distractor"])
        p_ba = pref_str + SBC.R2_PROMPT_TEMPLATE.format(anchor=r["query"], cand_a=r["distractor"], cand_b=r["analogy"])
        return (SBC._encode_native(tok, p_ab), SBC._encode_native(tok, p_ba))

    fit_pairs = [_mk_s_pair(rows[int(i)]) for i in fit_idx.tolist()]
    test_pairs = [_mk_s_pair(rows[int(i)]) for i in test_idx.tolist()]
    sa_items = I159._load_storyanalogy_items(args.storyanalogy_json)
    sa_pairs = [_mk_s_pair(r) for r in sa_items]
    p108d_pairs, _ = I157._load_108d_prompts_native(args.manifest_108d_json, args.aft_json, tok, nl_prefix=nl_pref)

    base_ev = _eval_student_suite(model, test_pairs, sa_pairs, p108d_pairs, tok_A, tok_B, dev, use_bf16=(student_kind == "e4b"), nll_eval_fn=_nll_fn)
    print(
        f"[ITEM162] BASE {student_kind} ({prec_str}, nl={nl_pref}) | test_tot={base_ev['arn']['hit'].mean():.4f} "
        f"fvn={base_ev['arn']['hit'][test_cats=='far_vs_near'].mean():.4f} fvf={base_ev['arn']['hit'][test_cats=='far_vs_far'].mean():.4f} "
        f"SA={base_ev['sa']['hit'].mean():.4f} 108d_all={base_ev['h108']['hit'].mean():.4f} 108d_adv={base_ev['h108']['hit'][is_adv_108d].mean():.4f}",
        flush=True,
    )

    def _run_arm(arm_key: str, p_true_v: np.ndarray, add_b7: bool = False, shuf_jpl: bool = False):
        evs, dgs = [], []
        for sd in seeds:
            ad_p = args.out_dir / "adapters" / f"162_{student_kind}_{arm_key}_s{sd}.pt"
            if ad_p.exists():
                ck = torch.load(ad_p, map_location="cpu", weights_only=False)
                state, diag = ck["adapter_state"], ck["diag"]
            else:
                state, diag = _train_copy_one_seed(
                    student_kind, model, layers, fit_pairs, p_true_v, tok_A, tok_B,
                    replay_seqs, prompt_lens, pad_id, dev, seed=sd, add_t1bw25=add_b7, shuf_jpl=shuf_jpl, jpl_pack=jpl_pack,
                )
                torch.save({"adapter_state": state, "diag": diag}, ad_p)
            if student_kind == "e4b":
                wrappers, _ = S4._attach_e4b_lora(layers, rank=16)
                try:
                    for name, _, _, w in wrappers:
                        w.lora_A.data.copy_(state[name]["lora_A"].to(dev))
                        w.lora_B.data.copy_(state[name]["lora_B"].to(dev))
                        w.scale = float(state[name]["scale"])
                        w.active_scale = w.scale
                    tg = S4._toggle_guard_bf16(model, wrappers, guard_seqs, base_guard_lp, pad_id, dev, f"162:{arm_key}_s{sd}")
                    for _, _, _, w in wrappers:
                        w.active_scale = w.scale
                    ev_r = _eval_student_suite(model, test_pairs, sa_pairs, p108d_pairs, tok_A, tok_B, dev, use_bf16=True, nll_eval_fn=_nll_fn)
                    diag["kl_on"] = round(float(tg["all_on_kl"]), 6)
                    diag["off_max_diff"] = float(tg["all_off_max_abs_diff"])
                finally:
                    S4._detach_e4b_lora(wrappers)
            else:
                s1 = I102.s1
                wrappers = s1.attach_lora_wrappers(model, rank=16)
                try:
                    b_scales = s1.load_adapter_into_wrappers(wrappers, state, dev)
                    tg = s1.verify_lora_toggle_guard(model, wrappers, b_scales, guard_tuple, dev, label=f"162:{arm_key}_s{sd}")
                    for wtag, _, _, _, w in wrappers:
                        w.scale = b_scales[wtag]
                        w.enabled = True
                    ev_r = _eval_student_suite(model, test_pairs, sa_pairs, p108d_pairs, tok_A, tok_B, dev, use_bf16=False, nll_eval_fn=_nll_fn)
                    diag["kl_on"] = round(float(tg["all_on_kl_from_base"]), 6)
                    diag["off_max_diff"] = float(tg["all_off_max_abs_diff_vs_unwrapped_fp32"])
                finally:
                    s1.detach_lora_wrappers(wrappers)
            evs.append(ev_r); dgs.append(diag)
        return evs, dgs

    fit_cats = np.array([rows[int(i)]["category"] for i in fit_idx])
    fit_label_stats = {
        "teacher_zero": _compute_fit_label_stats(tpack["fit_p_zero"], tpack["fit_margin_zero"], fit_cats),
        "teacher_fewshot": _compute_fit_label_stats(tpack["fit_p_fs4"], tpack["fit_margin_fs4"], fit_cats),
        "teacher_zero_hard": _compute_fit_label_stats(
            (tpack["fit_margin_zero"].astype(np.float64) > 0.0).astype(np.float64),
            tpack["fit_margin_zero"],
            fit_cats,
        ),
        "teacher_fewshot_hard": _compute_fit_label_stats(
            (tpack["fit_margin_fs4"].astype(np.float64) > 0.0).astype(np.float64),
            tpack["fit_margin_fs4"],
            fit_cats,
        ),
    }
    print(f"[ITEM162] FIT_LABEL_STATS_268 teacher_zero   : {json.dumps(fit_label_stats['teacher_zero'])}", flush=True)
    print(f"[ITEM162] FIT_LABEL_STATS_268 teacher_fewshot: {json.dumps(fit_label_stats['teacher_fewshot'])}", flush=True)

    # Run format controls (`shuffled`, `shuffled_hard`, `shuffled_fewshot`, `shuffled_fewshot_hard`) first so all arms
    # compute paired CIs vs their exact matched twin (2026-12-01 12:05 PT Author's Direction: arm f & arm g + twin)
    MATCHED_TWIN = {
        "teacher_zero": "shuffled",
        "teacher_fewshot": "shuffled_fewshot",
        "teacher_zero_hard": "shuffled_hard",
        "teacher_fewshot_hard": "shuffled_fewshot_hard",
        "gold": "shuffled",
        "shuffled": None,
        "shuffled_hard": None,
        "shuffled_fewshot": None,
        "shuffled_fewshot_hard": None,
    }
    arm_order_run = (
        "shuffled",
        "shuffled_hard",
        "shuffled_fewshot",
        "shuffled_fewshot_hard",
        "teacher_zero",
        "teacher_fewshot",
        "teacher_zero_hard",
        "teacher_fewshot_hard",
        "gold",
    )
    arm_order_report = (
        "teacher_zero",
        "teacher_fewshot",
        "shuffled",
        "shuffled_fewshot",
        "gold",
        "teacher_zero_hard",
        "shuffled_hard",
        "teacher_fewshot_hard",
        "shuffled_fewshot_hard",
    )
    arm_evs, arm_dgs, arm_meta = {}, {}, {}
    for arm in arm_order_run:
        pt_v, am = _build_arm_soft_targets_p_true(
            tpack["fit_p_zero"], tpack["fit_p_fs4"], tpack["fit_margin_zero"], tpack["fit_margin_fs4"],
            tpack["fit_first_is_analogy"].astype(bool), arm,
        )
        arm_meta[arm] = am
        evs, dgs = _run_arm(arm, pt_v, add_b7=False)
        arm_evs[arm], arm_dgs[arm] = evs, dgs

    arm_reports = {}
    for arm in arm_order_report:
        twin_key = MATCHED_TWIN[arm]
        twin_evs = arm_evs[twin_key] if twin_key is not None else None
        rep_a = _summarize_student_arm(
            arm, arm_evs[arm], arm_dgs[arm], base_ev, twin_evs,
            teacher_ref, test_cats, is_adv_108d, prec_str,
        )
        rep_a["label_meta"] = arm_meta[arm]
        rep_a["matched_format_control"] = twin_key
        arm_reports[arm] = rep_a
        at = rep_a["arn_test_596"]
        bp = at["by_partition"]
        b6s = rep_a.get("reading_B6", {}).get("verdict", "format_ctrl")
        print(
            f"[ITEM162] {student_kind} {arm:21s} ({prec_str}) | tot={at['total']['acc']:.4f} (fvn={bp['far_vs_near']['acc']:.4f} fvf={bp['far_vs_far']['acc']:.4f} slp={at['surface_slope']:+.4f}) "
            f"SA={rep_a['storyanalogy_360']['acc']:.4f} 108d={rep_a['item108d_600']['all_acc']:.4f}/{rep_a['item108d_600']['adv_acc']:.4f} | B6={b6s}",
            flush=True,
        )

    # Conditional Section B7 + Unconditional Section C (2026-12-01 12:50 PT: arm b + shuffled-shape-target twin)
    b7_reports = {}
    b7_evs_map = {}
    section_C_unconditional_b7 = None
    for arm in ("teacher_zero", "teacher_fewshot", "teacher_zero_hard", "teacher_fewshot_hard"):
        run_uncond_c = bool(args.unconditional_b7_arm_b and arm == "teacher_fewshot")
        if (arm_reports[arm]["reading_B6"]["B6_criterion_met"] or run_uncond_c) and jpl_pack is not None:
            print(f"[ITEM162] B7 RUNNING for {arm} on {student_kind} (uncond_C={run_uncond_c}) -> adding T1bw25 (jpl_w=0.40)", flush=True)
            pt_v, _ = _build_arm_soft_targets_p_true(
                tpack["fit_p_zero"], tpack["fit_p_fs4"], tpack["fit_margin_zero"], tpack["fit_margin_fs4"],
                tpack["fit_first_is_analogy"].astype(bool), arm,
            )
            b7_key = f"{arm}_plus_T1bw25_B7"
            evs_b7, dgs_b7 = _run_arm(b7_key, pt_v, add_b7=True, shuf_jpl=False)
            b7_evs_map[b7_key] = evs_b7
            twin_key = MATCHED_TWIN[arm]
            twin_b7 = arm_evs[twin_key]
            rep_b7 = _summarize_student_arm(b7_key, evs_b7, dgs_b7, base_ev, twin_b7, teacher_ref, test_cats, is_adv_108d, prec_str)
            rep_b7["matched_format_control"] = twin_key
            h_b7 = np.mean([e["arn"]["hit"] for e in evs_b7], axis=0)
            h_a = np.mean([e["arn"]["hit"] for e in arm_evs[arm]], axis=0)
            sa_b7 = np.mean([e["sa"]["hit"] for e in evs_b7], axis=0)
            sa_a = np.mean([e["sa"]["hit"] for e in arm_evs[arm]], axis=0)
            h108_b7 = np.mean([e["h108"]["hit"] for e in evs_b7], axis=0)
            h108_a = np.mean([e["h108"]["hit"] for e in arm_evs[arm]], axis=0)
            rep_b7["vs_copy_only_paired_ci"] = {
                "arn_total": S0._paired_boot_diff_ci(h_b7, h_a, _det_seed(f"162|b7|{arm}|tot")),
                "far_vs_near": S0._paired_boot_diff_ci(h_b7[test_cats == "far_vs_near"], h_a[test_cats == "far_vs_near"], _det_seed(f"162|b7|{arm}|fvn")),
                "far_vs_far": S0._paired_boot_diff_ci(h_b7[test_cats == "far_vs_far"], h_a[test_cats == "far_vs_far"], _det_seed(f"162|b7|{arm}|fvf")),
                "storyanalogy": S0._paired_boot_diff_ci(sa_b7, sa_a, _det_seed(f"162|b7|{arm}|sa")),
                "item108d_all": S0._paired_boot_diff_ci(h108_b7, h108_a, _det_seed(f"162|b7|{arm}|108a")),
                "item108d_adv": S0._paired_boot_diff_ci(h108_b7[is_adv_108d], h108_a[is_adv_108d], _det_seed(f"162|b7|{arm}|108v")),
            }
            b7_reports[b7_key] = rep_b7

            if run_uncond_c:
                sh_key = f"{arm}_plus_T1bw25_shuf_B7"
                print(f"[ITEM162] Section C twin RUNNING: {sh_key} (Item 154 shuffled-target rule on shape loss)", flush=True)
                evs_sh, dgs_sh = _run_arm(sh_key, pt_v, add_b7=True, shuf_jpl=True)
                b7_evs_map[sh_key] = evs_sh
                rep_sh = _summarize_student_arm(sh_key, evs_sh, dgs_sh, base_ev, twin_b7, teacher_ref, test_cats, is_adv_108d, prec_str)
                rep_sh["matched_format_control"] = twin_key
                h_sh = np.mean([e["arn"]["hit"] for e in evs_sh], axis=0)
                sa_sh = np.mean([e["sa"]["hit"] for e in evs_sh], axis=0)
                h108_sh = np.mean([e["h108"]["hit"] for e in evs_sh], axis=0)
                rep_sh["vs_copy_only_paired_ci"] = {
                    "arn_total": S0._paired_boot_diff_ci(h_sh, h_a, _det_seed(f"162|b7sh|{arm}|tot")),
                    "far_vs_near": S0._paired_boot_diff_ci(h_sh[test_cats == "far_vs_near"], h_a[test_cats == "far_vs_near"], _det_seed(f"162|b7sh|{arm}|fvn")),
                    "far_vs_far": S0._paired_boot_diff_ci(h_sh[test_cats == "far_vs_far"], h_a[test_cats == "far_vs_far"], _det_seed(f"162|b7sh|{arm}|fvf")),
                    "storyanalogy": S0._paired_boot_diff_ci(sa_sh, sa_a, _det_seed(f"162|b7sh|{arm}|sa")),
                    "item108d_all": S0._paired_boot_diff_ci(h108_sh, h108_a, _det_seed(f"162|b7sh|{arm}|108a")),
                    "item108d_adv": S0._paired_boot_diff_ci(h108_sh[is_adv_108d], h108_a[is_adv_108d], _det_seed(f"162|b7sh|{arm}|108v")),
                }
                b7_reports[sh_key] = rep_sh
                vs_sh_twin = {
                    "arn_total": S0._paired_boot_diff_ci(h_b7, h_sh, _det_seed("162|secC|tot|sh")),
                    "far_vs_near": S0._paired_boot_diff_ci(h_b7[test_cats == "far_vs_near"], h_sh[test_cats == "far_vs_near"], _det_seed("162|secC|fvn|sh")),
                    "far_vs_far": S0._paired_boot_diff_ci(h_b7[test_cats == "far_vs_far"], h_sh[test_cats == "far_vs_far"], _det_seed("162|secC|fvf|sh")),
                    "storyanalogy": S0._paired_boot_diff_ci(sa_b7, sa_sh, _det_seed("162|secC|sa|sh")),
                    "item108d_all": S0._paired_boot_diff_ci(h108_b7, h108_sh, _det_seed("162|secC|108a|sh")),
                    "item108d_adv": S0._paired_boot_diff_ci(h108_b7[is_adv_108d], h108_sh[is_adv_108d], _det_seed("162|secC|108v|sh")),
                }
                vs_b = rep_b7["vs_copy_only_paired_ci"]
                sh_vs_b = rep_sh["vs_copy_only_paired_ci"]
                far_b7_vs_b = vs_b["far_vs_far"]["sig_gt_0"] or vs_b["far_vs_near"]["sig_gt_0"]
                far_b7_vs_sh = vs_sh_twin["far_vs_far"]["sig_gt_0"] or vs_sh_twin["far_vs_near"]["sig_gt_0"]
                xfer_b7_vs_b = vs_b["storyanalogy"]["sig_gt_0"] or vs_b["item108d_all"]["sig_gt_0"] or vs_b["item108d_adv"]["sig_gt_0"]
                xfer_b7_vs_sh = vs_sh_twin["storyanalogy"]["sig_gt_0"] or vs_sh_twin["item108d_all"]["sig_gt_0"] or vs_sh_twin["item108d_adv"]["sig_gt_0"]
                nll_dmg_b7 = any(v["seed_t_ci95"]["sig_gt_0"] for k, v in rep_b7["nll_vs_base"].items() if k in ("wm", "wm234", "brand_new", "bn"))
                sh_beats_b = (sh_vs_b["far_vs_far"]["sig_gt_0"] or sh_vs_b["far_vs_near"]["sig_gt_0"]) and (
                    sh_vs_b["storyanalogy"]["sig_gt_0"] or sh_vs_b["item108d_all"]["sig_gt_0"] or sh_vs_b["item108d_adv"]["sig_gt_0"]
                )
                if far_b7_vs_b and far_b7_vs_sh and xfer_b7_vs_b and xfer_b7_vs_sh and (not nll_dmg_b7):
                    sec_c_read = "passage shapes help once tied to the answer"
                elif far_b7_vs_b and xfer_b7_vs_b and sh_beats_b and (not (far_b7_vs_sh and xfer_b7_vs_sh)) and (not nll_dmg_b7):
                    sec_c_read = "an extra state loss helps, content does not matter"
                else:
                    sec_c_read = "answers alone do the work"
                section_C_unconditional_b7 = {
                    "b7_arm_key": b7_key,
                    "shuffled_shape_twin_key": sh_key,
                    "comparison_arm_key": arm,
                    "b7_vs_arm_b_paired_ci": vs_b,
                    "b7_vs_shuffled_shape_twin_paired_ci": vs_sh_twin,
                    "shuffled_shape_twin_vs_arm_b_paired_ci": sh_vs_b,
                    "nll_damage_detected_b7": bool(nll_dmg_b7),
                    "locked_reading_section_C": sec_c_read,
                }
                print(f"[ITEM162] SECTION_C_VERDICT ({student_kind}): {sec_c_read}", flush=True)

    # Author's Direction 2026-12-01 12:05 PT Point 4: save EVERY arm's per-item answers in BOTH answer orders outside git
    per_item_orders_npz = args.out_dir / f"item162_{student_kind}_per_item_orders_local.npz"
    orders_pack = {
        "seeds": np.array(seeds, dtype=np.int32),
        "test_idx": test_idx.astype(np.int32),
        "test_cats": test_cats,
        "h108_is_adv": is_adv_108d.astype(np.uint8),
        "untouched__arn_diff_ab": base_ev["arn"]["diff_ab"].astype(np.float32),
        "untouched__arn_diff_ba": base_ev["arn"]["diff_ba"].astype(np.float32),
        "untouched__sa_diff_ab": base_ev["sa"]["diff_ab"].astype(np.float32),
        "untouched__sa_diff_ba": base_ev["sa"]["diff_ba"].astype(np.float32),
        "untouched__h108_diff_ab": base_ev["h108"]["diff_ab"].astype(np.float32),
        "untouched__h108_diff_ba": base_ev["h108"]["diff_ba"].astype(np.float32),
    }
    for ak, ev_list in list(arm_evs.items()) + list(b7_evs_map.items()):
        for suite_k in ("arn", "sa", "h108"):
            orders_pack[f"{ak}__{suite_k}_diff_ab"] = np.stack([e[suite_k]["diff_ab"] for e in ev_list], axis=0).astype(np.float32)
            orders_pack[f"{ak}__{suite_k}_diff_ba"] = np.stack([e[suite_k]["diff_ba"] for e in ev_list], axis=0).astype(np.float32)
    np.savez_compressed(per_item_orders_npz, **orders_pack)
    per_item_orders_sha = _sha256_file(per_item_orders_npz)
    print(f"[ITEM162] saved both-order per-item answers -> {per_item_orders_npz.name} sha={per_item_orders_sha[:12]}", flush=True)

    rep = {
        "status": "COMPLETE",
        "exploratory_only": True,
        "author_approved_training": "AUTHOR'S DIRECTION Part B Item 162 (2026-12-01 07:05 PT + 07:25 PT arm e + 12:05 PT arms f/g & twins) — Copy Base Teacher's Answers",
        "base_teacher_only_verified": True,
        "precision": prec_str,
        "newline_prefix": bool(nl_pref),
        "zero_arn_text_stored": True,
        "script_sha256": _sha256_file(Path(__file__)),
        "student_kind": student_kind,
        "student_hf_revision_sha": rev_sha,
        "teacher_pack_sha256": tpack_sha,
        "item153_targets_sha256": t153_sha,
        "per_item_both_orders_npz_name": per_item_orders_npz.name,
        "per_item_both_orders_npz_sha256": per_item_orders_sha,
        "teacher_zero_far_vs_far_fit_vs_test_note": "Teacher zero-shot far_vs_far accuracy is 42/61 (0.68852) on fit items and 87/168 (0.51786) on test items; the split is strictly by 3-story overlap.",
        "replay_buffer_meta": replay_meta,
        "strict_3story_split": split_meta,
        "fit_label_statistics_268": fit_label_stats,
        "base_teacher_reference_same_items": teacher_ref,
        "untouched_student_reference": {
            "precision": prec_str,
            "arn_by_partition": {p: round(float(base_ev["arn"]["hit"][test_cats == p].mean()), 5) for p in PARTITIONS},
            "arn_total": round(float(base_ev["arn"]["hit"].mean()), 5),
            "arn_surface_slope": round(float(base_ev["arn"]["hit"][test_cats == "near_vs_far"].mean() - base_ev["arn"]["hit"][test_cats == "far_vs_near"].mean()), 5),
            "arn_pA_mean": base_ev["arn"]["pA_mean"],
            "arn_cd_nvf_rate": round(float(base_ev["arn"]["cd"][test_cats == "near_vs_far"].mean()), 5),
            "section_D_arn_actual_vs_order_avg": _summarize_section_D_arn([base_ev], test_cats),
            "content_answered_refB": _summarize_content_answered_refB([base_ev], None, test_cats, "untouched"),
            "storyanalogy_acc": round(float(base_ev["sa"]["hit"].mean()), 5),
            "item108d_all_acc": round(float(base_ev["h108"]["hit"].mean()), 5),
            "item108d_adv_acc": round(float(base_ev["h108"]["hit"][is_adv_108d].mean()), 5),
            "nll_cv2": base_ev["nll"],
        },
        "arms": arm_reports,
        "conditional_B7_with_T1bw25": b7_reports,
        "section_C_unconditional_b7_arm_b": section_C_unconditional_b7,
        "elapsed_sec": round(time.time() - t0_all, 1),
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
    print(f"[ITEM162] ALL_DONE student={student_kind} saved -> {args.out_json.name} elapsed_s={rep['elapsed_sec']}", flush=True)


if __name__ == "__main__":
    main()
