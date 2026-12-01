#!/usr/bin/env python3
"""
Exploratory Item 162c (Referee Note 2026-12-01 14:25 PT Points 1, 2, & 3a — Qwen3-0.6B-Base on dreamer):
  Runs strictly AFTER the current Item 162 follow-up (`ae7ec9f2 --unconditional-b7-arm-b`) finishes:
  1. Point 1 supplement (evaluation only, zero training): scores ALL saved Item 162 `qwen06b` arms + untouched
     on the 268 fit items (`order_avg_acc`, `per_prompt_acc`, `P(A)`, `content_answered_share`) so the unified
     Item 162 report has complete 268-fit-item accuracy alongside all 4 test partitions and paired CIs.
  2. Point 2 Shortcut Check on the Gold Arm (evaluation only, saved adapters):
     - Anchor-swapped test: for each of the 596 test items, replace the query story with the query of another
       test item of a DIFFERENT proverb (one fixed deterministic derangement, seed=1622026, asserted 596/596
       different proverb & different query), keeping the two options and both orders.
     - Score `untouched`, saved `gold` (`s101..105`), and saved `teacher_fewshot` (`s101..105`) against the
       ORIGINAL analogy label (all adapters toggle-guarded).
     - Locked Reading (fixed BEFORE running):
         * "relational" if `gold`'s anchor-swapped accuracy has a 95% CI that includes 0.50 on EVERY partition;
         * "option-only shortcut present" if ANY partition's 95% CI is strictly above 0.50 (reporting size
           beside the normal unswapped score).
  3. Point 3a Shape Through a Label-Free Tie (AUTHOR-APPROVED TRAINING, 2026-12-01 14:25 PT Point 3):
     - `armf_plus_T1bw25`: `I162._train_copy_one_seed` VERBATIM with arm `f` (`shuffled_fewshot`) labels +
       `T1bw25` B7 passage-shape loss (`add_t1bw25=True, shuf_jpl=False, jpl_w=0.40`), seeds `101..105`.
     - `armf_plus_T1bw25_shuf`: identical, with exact Item 154 shuffled-target rule (`shuf_jpl=True`), seeds `101..105`.
     - Comparison arm: saved Item 162 arm `f` (`shuffled_fewshot`) adapters (`s101..105`, toggle-guarded).
     - Missing `--item153-targets-npz` is a HARD ERROR (Point 5 of 13:25 PT).
     - Locked 4-way Reading (fixed BEFORE running, five contrasts vs arm f: `far_vs_far`, `far_vs_near`,
       `storyanalogy`, `item108d_all`, `item108d_adv`):
         * "shape adds content through a label-free tie" iff arm beats BOTH arm f AND its twin on
           (`far_vs_far` OR `far_vs_near`) AND (`storyanalogy` OR `item108d_all` OR `item108d_adv`),
           95% CIs > 0, no next-word NLL damage.
         * "an extra state loss helps, content does not matter" iff arm AND twin both beat arm f on far +
           transfer with no arm-vs-twin separation, no NLL damage.
         * "no added effect shown" ONLY when arm clears 0/5 contrasts against arm f (with 95% CI widths).
         * "mixed, not classified" for any other unmatched pattern, listing every contrast that cleared.

STATUS: EXPLORATORY_UNREGISTERED (AUTHOR-APPROVED TRAINING strictly for Point 3a arms via 2026-12-01 14:25 PT;
base model ONLY; zero ARN text stored in JSON/git; saves per-item both-order answers outside git).
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import run_exploratory_item102_teacher_dose_grid_cuda as I102
import run_exploratory_item142_stage0_arn_all4_cuda as S0
import run_exploratory_item142_stageBC_cuda as SBC
import run_exploratory_item148b_replay_kl_base_cuda as I148B
import run_exploratory_item156_working_out_relay_cuda as I156
import run_exploratory_item157_make_it_stick_cuda as I157
import run_exploratory_item159_fewshot_base_models_cuda as I159
import run_exploratory_item162_copy_base_teacher_answers_cuda as I162

SEEDS = (101, 102, 103, 104, 105)
ANCHOR_SWAP_SEED = 1622026
PARTITIONS = I162.PARTITIONS
FIVE_CONTRASTS = ("far_vs_far", "far_vs_near", "storyanalogy", "item108d_all", "item108d_adv")
ITEM162_SAVED_ARMS = (
    "teacher_zero",
    "teacher_fewshot",
    "shuffled",
    "shuffled_fewshot",
    "gold",
    "teacher_zero_hard",
    "shuffled_hard",
    "teacher_fewshot_hard",
    "shuffled_fewshot_hard",
    "teacher_fewshot_plus_T1bw25_B7",
    "teacher_fewshot_plus_T1bw25_shuf_B7",
)


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _det_seed(tag: str) -> int:
    return int(hashlib.sha256(tag.encode()).hexdigest()[:8], 16) % (2**31 - 1)


def build_diff_proverb_derangement(proverbs: list[str], queries: list[str], seed: int = ANCHOR_SWAP_SEED) -> np.ndarray:
    """Build a deterministic derangement over `n` items where every `i` maps to `j != i` with
    `proverbs[j] != proverbs[i]` and `queries[j] != queries[i]`."""
    n = len(proverbs)
    rng = np.random.default_rng(seed)
    perm = rng.permutation(n).astype(np.int32)

    def _valid(i: int, j: int) -> bool:
        return (i != j) and (proverbs[i] != proverbs[j]) and (queries[i] != queries[j])

    for _round in range(20):
        bad = [i for i in range(n) if not _valid(i, int(perm[i]))]
        if not bad:
            break
        for i in bad:
            for k in rng.permutation(n).tolist():
                if _valid(i, int(perm[k])) and _valid(k, int(perm[i])):
                    perm[i], perm[k] = perm[k], perm[i]
                    break
    for i in range(n):
        j = int(perm[i])
        assert _valid(i, j), f"Failed different-proverb derangement at item {i} -> {j}"
    assert len(set(perm.tolist())) == n, "Derangement is not a bijection!"
    return perm


def classify_anchor_swap_reading(gold_swap_by_part: dict) -> dict:
    """Locked Point 2 Reading (2026-12-01 14:25 PT):
      - 'option-only shortcut present' if ANY partition's 95% CI is strictly above 0.50;
      - 'relational' if EVERY partition's 95% CI includes 0.50;
      - else report exact CIs with 'below_0p50_no_positive_shortcut'."""
    above = [p for p in PARTITIONS if float(gold_swap_by_part[p]["order_avg_ci95"][0]) > 0.50]
    all_inc_05 = all(
        (float(gold_swap_by_part[p]["order_avg_ci95"][0]) <= 0.50 <= float(gold_swap_by_part[p]["order_avg_ci95"][1]))
        for p in PARTITIONS
    )
    if above:
        lbl = "option-only shortcut present"
    elif all_inc_05:
        lbl = "relational"
    else:
        lbl = "below_0p50_no_positive_shortcut"
    return {
        "locked_reading_point2": lbl,
        "partitions_with_ci95_gt_0p50": above,
        "all_partitions_ci95_include_0p50": bool(all_inc_05),
    }


def classify_label_free_shape_reading(real_vs_comp: dict, real_vs_shuf: dict, shuf_vs_comp: dict, nll_dmg: bool) -> dict:
    """Locked Point 3 4-way Reading (2026-12-01 14:25 PT Point 3 + 13:25 PT Point 6)."""
    cleared_vs_comp = [k for k in FIVE_CONTRASTS if bool(real_vs_comp[k]["sig_gt_0"])]
    cleared_vs_shuf = [k for k in FIVE_CONTRASTS if bool(real_vs_shuf[k]["sig_gt_0"])]
    cleared_shuf_vs_comp = [k for k in FIVE_CONTRASTS if bool(shuf_vs_comp[k]["sig_gt_0"])]
    ci95_widths_vs_comp = {
        k: round(float(real_vs_comp[k]["ci95"][1] - real_vs_comp[k]["ci95"][0]), 5) for k in FIVE_CONTRASTS
    }
    ci95_widths_vs_shuf = {
        k: round(float(real_vs_shuf[k]["ci95"][1] - real_vs_shuf[k]["ci95"][0]), 5) for k in FIVE_CONTRASTS
    }
    far_vs_b = bool(real_vs_comp["far_vs_far"]["sig_gt_0"] or real_vs_comp["far_vs_near"]["sig_gt_0"])
    far_vs_s = bool(real_vs_shuf["far_vs_far"]["sig_gt_0"] or real_vs_shuf["far_vs_near"]["sig_gt_0"])
    xfer_vs_b = bool(
        real_vs_comp["storyanalogy"]["sig_gt_0"]
        or real_vs_comp["item108d_all"]["sig_gt_0"]
        or real_vs_comp["item108d_adv"]["sig_gt_0"]
    )
    xfer_vs_s = bool(
        real_vs_shuf["storyanalogy"]["sig_gt_0"]
        or real_vs_shuf["item108d_all"]["sig_gt_0"]
        or real_vs_shuf["item108d_adv"]["sig_gt_0"]
    )
    shuf_beats_b = bool(
        (shuf_vs_comp["far_vs_far"]["sig_gt_0"] or shuf_vs_comp["far_vs_near"]["sig_gt_0"])
        and (
            shuf_vs_comp["storyanalogy"]["sig_gt_0"]
            or shuf_vs_comp["item108d_all"]["sig_gt_0"]
            or shuf_vs_comp["item108d_adv"]["sig_gt_0"]
        )
    )
    if far_vs_b and far_vs_s and xfer_vs_b and xfer_vs_s and (not nll_dmg):
        label = "shape adds content through a label-free tie"
    elif far_vs_b and xfer_vs_b and shuf_beats_b and (not (far_vs_s and xfer_vs_s)) and (not nll_dmg):
        label = "an extra state loss helps, content does not matter"
    elif len(cleared_vs_comp) == 0:
        label = "no added effect shown"
    else:
        label = "mixed, not classified"

    return {
        "locked_reading_point3": label,
        "cleared_contrasts_vs_comparison_arm": cleared_vs_comp,
        "cleared_contrasts_vs_shuffled_twin": cleared_vs_shuf,
        "cleared_contrasts_shuffled_twin_vs_comparison_arm": cleared_shuf_vs_comp,
        "ci95_widths_vs_comparison_arm": ci95_widths_vs_comp,
        "ci95_widths_vs_shuffled_twin": ci95_widths_vs_shuf,
        "nll_damage_detected": bool(nll_dmg),
    }


def _boot_mean_ci95(vec: np.ndarray, seed: int, n_boot: int = 10000) -> list[float]:
    arr = np.asarray(vec, dtype=np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(n_boot, len(arr)))
    m = arr[idx].mean(axis=1)
    return [round(float(np.quantile(m, 0.025)), 5), round(float(np.quantile(m, 0.975)), 5)]


def _summarize_anchor_swap_arm(swap_evs: list[dict], norm_evs: list[dict], test_cats: np.ndarray, tag: str) -> dict:
    oah = np.mean([e["hit"] for e in swap_evs], axis=0)
    pph = np.mean([e["per_prompt_hit"] for e in swap_evs], axis=0)
    ss = np.mean([e["same_story"] for e in swap_evs], axis=0)
    pA_m = float(np.mean([e["pA_mean"] for e in swap_evs]))
    norm_oah = np.mean([e["arn"]["hit"] for e in norm_evs], axis=0)
    norm_pph = np.mean([e["arn"]["per_prompt_hit"] for e in norm_evs], axis=0)

    def _one(mask: np.ndarray, ptag: str) -> dict:
        oa_ci = _boot_mean_ci95(oah[mask], _det_seed(f"162c|sw|{tag}|{ptag}|oa"))
        pp_ci = _boot_mean_ci95(pph[mask], _det_seed(f"162c|sw|{tag}|{ptag}|pp"))
        return {
            "n": int(mask.sum()),
            "pA": round(float(np.mean([0.5 * ((e["diff_ab"][mask] > 0.0).mean() + (e["diff_ba"][mask] > 0.0).mean()) for e in swap_evs])), 5),
            "content_answered_share": round(float(ss[mask].mean()), 5),
            "anchor_swapped_per_prompt_acc": round(float(pph[mask].mean()), 5),
            "anchor_swapped_per_prompt_ci95": pp_ci,
            "anchor_swapped_order_avg_acc": round(float(oah[mask].mean()), 5),
            "order_avg_ci95": oa_ci,
            "anchor_swapped_minus_0p50": round(float(oah[mask].mean() - 0.50), 5),
            "normal_per_prompt_acc": round(float(norm_pph[mask].mean()), 5),
            "normal_order_avg_acc": round(float(norm_oah[mask].mean()), 5),
        }

    by_p = {p: _one(test_cats == p, p) for p in PARTITIONS}
    return {"total": _one(np.ones(len(test_cats), dtype=bool), "total"), "pA_mean": round(pA_m, 5), "by_partition": by_p}


def _self_test_cpu() -> None:
    provs = [f"p{i % 25}" for i in range(100)]
    qs = [f"q{i}" for i in range(100)]
    perm = build_diff_proverb_derangement(provs, qs, seed=ANCHOR_SWAP_SEED)
    assert len(perm) == 100 and all(provs[i] != provs[int(perm[i])] for i in range(100))

    rel = {p: {"order_avg_ci95": [0.43, 0.57]} for p in PARTITIONS}
    assert classify_anchor_swap_reading(rel)["locked_reading_point2"] == "relational"
    sho = dict(rel)
    sho["far_vs_near"] = {"order_avg_ci95": [0.55, 0.72]}
    r_sho = classify_anchor_swap_reading(sho)
    assert r_sho["locked_reading_point2"] == "option-only shortcut present" and r_sho["partitions_with_ci95_gt_0p50"] == ["far_vs_near"]

    def _ci(sig: bool):
        return {"sig_gt_0": sig, "ci95": ([0.02, 0.10] if sig else [-0.04, 0.04])}
    z = {k: _ci(False) for k in FIVE_CONTRASTS}
    win = {k: _ci(k in ("far_vs_far", "storyanalogy")) for k in FIVE_CONTRASTS}
    part = {k: _ci(k == "far_vs_far") for k in FIVE_CONTRASTS}
    assert classify_label_free_shape_reading(win, win, z, False)["locked_reading_point3"] == "shape adds content through a label-free tie"
    assert classify_label_free_shape_reading(win, z, win, False)["locked_reading_point3"] == "an extra state loss helps, content does not matter"
    assert classify_label_free_shape_reading(z, z, z, False)["locked_reading_point3"] == "no added effect shown"
    assert classify_label_free_shape_reading(part, part, z, False)["locked_reading_point3"] == "mixed, not classified"
    print("ITEM162C_CPU_SELF_TEST_OK")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--arn-csv", type=Path, default=None)
    ap.add_argument("--storyanalogy-json", type=Path, default=None)
    ap.add_argument("--manifest-108d-json", type=Path, default=None)
    ap.add_argument("--aft-json", type=Path, default=None)
    ap.add_argument("--teacher-pack-npz", type=Path, default=None)
    ap.add_argument("--item153-targets-npz", type=Path, default=None)
    ap.add_argument("--exp263-dir", type=Path, default=I102.EXP263_DIR)
    ap.add_argument("--replay-buffer-npz", type=Path, default=None)
    ap.add_argument("--item162-adapters-dir", type=Path, default=None)
    ap.add_argument("--out-dir", type=Path, default=None)
    ap.add_argument("--out-json", type=Path, default=None)
    args = ap.parse_args()

    if args.self_test:
        _self_test_cpu()
        return

    # Hard error on missing item153 targets pack (Referee 13:25 PT Point 5)
    assert args.item153_targets_npz is not None and args.item153_targets_npz.exists(), (
        f"HARD ERROR: --item153-targets-npz is required and must exist for Point 3a: {args.item153_targets_npz}"
    )
    t153_sha = _sha256_file(args.item153_targets_npz)
    assert t153_sha != I162.FORBIDDEN_CHAT_TARGETS_SHA, "TEACHER RULE VIOLATION: forbidden chat pack 85e357c6!"
    t153_npz = dict(np.load(args.item153_targets_npz, allow_pickle=True))

    t0_all = time.time()
    tpack = dict(np.load(args.teacher_pack_npz, allow_pickle=True))
    tpack_sha = _sha256_file(args.teacher_pack_npz)
    rows = I162._load_arn_rows_with_proverb(args.arn_csv)
    fit_idx, test_idx, split_meta = I156.build_strict_3story_disjoint_arn_split(rows)
    assert split_meta["split_sha256"] == str(tpack["split_mask_sha256"])
    fit_cats = np.array([rows[int(i)]["category"] for i in fit_idx])
    test_cats = np.array([rows[int(i)]["category"] for i in test_idx])
    is_adv_108d = tpack["h108_is_adv"].astype(bool)

    # Confirm saved arm f, gold, and teacher_fewshot adapters exist from Item 162 follow-up
    for req_arm in ("shuffled_fewshot", "gold", "teacher_fewshot"):
        for sd in SEEDS:
            ap_req = args.item162_adapters_dir / f"162_qwen06b_{req_arm}_s{sd}.pt"
            assert ap_req.exists(), f"Missing saved Item 162 adapter {ap_req}"

    # Load Qwen3-0.6B-Base fp32 + eval suites identically to Item 162 train_qwen06b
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

    def _mk_s_pair(r, anchor_override: str | None = None):
        anc = anchor_override if anchor_override is not None else r["query"]
        p_ab = "\n" + SBC.R2_PROMPT_TEMPLATE.format(anchor=anc, cand_a=r["analogy"], cand_b=r["distractor"])
        p_ba = "\n" + SBC.R2_PROMPT_TEMPLATE.format(anchor=anc, cand_a=r["distractor"], cand_b=r["analogy"])
        return (SBC._encode_native(tok, p_ab), SBC._encode_native(tok, p_ba))

    fit_pairs = [_mk_s_pair(rows[int(i)]) for i in fit_idx.tolist()]
    test_pairs = [_mk_s_pair(rows[int(i)]) for i in test_idx.tolist()]
    sa_items = I159._load_storyanalogy_items(args.storyanalogy_json)
    sa_pairs = [_mk_s_pair(r) for r in sa_items]
    p108d_pairs, _ = I157._load_108d_prompts_native(args.manifest_108d_json, args.aft_json, tok, nl_prefix=True)

    # Point 2 anchor-swapped test pairs (different-proverb derangement, seed=1622026)
    test_provs = [rows[int(i)]["proverb"] for i in test_idx.tolist()]
    test_qs = [rows[int(i)]["query"] for i in test_idx.tolist()]
    swap_perm = build_diff_proverb_derangement(test_provs, test_qs, seed=ANCHOR_SWAP_SEED)
    swap_perm_sha = hashlib.sha256(swap_perm.tobytes()).hexdigest()
    anchor_swapped_test_pairs = [
        _mk_s_pair(rows[int(test_idx[k])], anchor_override=test_qs[int(swap_perm[k])])
        for k in range(len(test_idx))
    ]

    teacher_ref = {
        "teacher_hf_id": I162.TEACHER_HF_ID,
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

    def _with_loaded_adapter(state: dict, label: str, fn):
        wrappers = s1.attach_lora_wrappers(model, rank=16)
        try:
            b_scales = s1.load_adapter_into_wrappers(wrappers, state, dev)
            tg = s1.verify_lora_toggle_guard(model, wrappers, b_scales, guard_tuple, dev, label=label)
            for wtag, _, _, _, w in wrappers:
                w.scale = b_scales[wtag]
                w.enabled = True
            out = fn()
        finally:
            s1.detach_lora_wrappers(wrappers)
        return out, tg

    base_ev = I162._eval_student_suite(model, test_pairs, sa_pairs, p108d_pairs, tok_A, tok_B, dev, use_bf16=False, nll_eval_fn=_nll_fn)
    base_fit_sc = I162._score_pairs_exact_b1_with_orders(model, fit_pairs, tok_A, tok_B, dev, use_bf16=False)
    base_swap_sc = I162._score_pairs_exact_b1_with_orders(model, anchor_swapped_test_pairs, tok_A, tok_B, dev, use_bf16=False)

    # 1) Point 1 Supplement: 268-fit-item accuracy for ALL saved Item 162 arms + untouched
    print("[ITEM162C] Step 1: scoring 268 fit items across untouched + all saved Item 162 arms...", flush=True)
    fit268_report = {
        "untouched": I162._summarize_section_D_arn([{"arn": base_fit_sc}], fit_cats),
    }
    saved_norm_evs = {}
    saved_swap_evs = {"untouched": [base_swap_sc]}
    saved_armf_evs, saved_armf_dgs = [], []

    for ak in ITEM162_SAVED_ARMS:
        if not (args.item162_adapters_dir / f"162_qwen06b_{ak}_s{SEEDS[0]}.pt").exists():
            continue
        fit_list = []
        norm_list = []
        swap_list = []
        dgs_list = []
        need_norm_swap = ak in ("gold", "teacher_fewshot")
        need_full_suite = (ak == "shuffled_fewshot")
        for sd in SEEDS:
            ck = torch.load(args.item162_adapters_dir / f"162_qwen06b_{ak}_s{sd}.pt", map_location="cpu", weights_only=False)
            st, dg = ck["adapter_state"], dict(ck["diag"])

            def _do_eval():
                f_sc = I162._score_pairs_exact_b1_with_orders(model, fit_pairs, tok_A, tok_B, dev, use_bf16=False)
                n_ev = None
                sw_sc = None
                if need_full_suite:
                    n_ev = I162._eval_student_suite(model, test_pairs, sa_pairs, p108d_pairs, tok_A, tok_B, dev, use_bf16=False, nll_eval_fn=_nll_fn)
                elif need_norm_swap:
                    n_ev = {"arn": I162._score_pairs_exact_b1_with_orders(model, test_pairs, tok_A, tok_B, dev, use_bf16=False)}
                if need_norm_swap:
                    sw_sc = I162._score_pairs_exact_b1_with_orders(model, anchor_swapped_test_pairs, tok_A, tok_B, dev, use_bf16=False)
                return f_sc, n_ev, sw_sc

            (f_sc, n_ev, sw_sc), tg = _with_loaded_adapter(st, f"162c:{ak}_s{sd}", _do_eval)
            dg["kl_on"] = round(float(tg["all_on_kl_from_base"]), 6)
            dg["off_max_diff"] = float(tg["all_off_max_abs_diff_vs_unwrapped_fp32"])
            fit_list.append({"arn": f_sc})
            if n_ev is not None:
                norm_list.append(n_ev)
            if sw_sc is not None:
                swap_list.append(sw_sc)
            dgs_list.append(dg)
        fit268_report[ak] = I162._summarize_section_D_arn(fit_list, fit_cats)
        if need_norm_swap:
            saved_norm_evs[ak] = norm_list
            saved_swap_evs[ak] = swap_list
        if need_full_suite:
            saved_armf_evs, saved_armf_dgs = norm_list, dgs_list

    # 2) Point 2 Anchor-Swapped Shortcut Check Summary
    sw_untouched = _summarize_anchor_swap_arm(saved_swap_evs["untouched"], [base_ev], test_cats, "untouched")
    sw_gold = _summarize_anchor_swap_arm(saved_swap_evs["gold"], saved_norm_evs["gold"], test_cats, "gold")
    sw_tfs = _summarize_anchor_swap_arm(saved_swap_evs["teacher_fewshot"], saved_norm_evs["teacher_fewshot"], test_cats, "teacher_fewshot")
    pt2_read = classify_anchor_swap_reading(sw_gold["by_partition"])
    print(
        f"[ITEM162C] POINT2_SHORTCUT_CHECK reading='{pt2_read['locked_reading_point2']}' | "
        f"gold swap tot={sw_gold['total']['anchor_swapped_order_avg_acc']:.4f} "
        f"fvn={sw_gold['by_partition']['far_vs_near']['anchor_swapped_order_avg_acc']:.4f} {sw_gold['by_partition']['far_vs_near']['order_avg_ci95']} "
        f"fvf={sw_gold['by_partition']['far_vs_far']['anchor_swapped_order_avg_acc']:.4f} {sw_gold['by_partition']['far_vs_far']['order_avg_ci95']} "
        f"nvf={sw_gold['by_partition']['near_vs_far']['anchor_swapped_order_avg_acc']:.4f} {sw_gold['by_partition']['near_vs_far']['order_avg_ci95']} "
        f"nvn={sw_gold['by_partition']['near_vs_near']['anchor_swapped_order_avg_acc']:.4f} {sw_gold['by_partition']['near_vs_near']['order_avg_ci95']}",
        flush=True,
    )

    # 3) Point 3a: Shape Through a Label-Free Tie (arm f + T1bw25 B7 & Item-154 shuffled-target twin, seeds 101..105)
    pt_armf, armf_meta = I162._build_arm_soft_targets_p_true(
        tpack["fit_p_zero"], tpack["fit_p_fs4"], tpack["fit_margin_zero"], tpack["fit_margin_fs4"],
        tpack["fit_first_is_analogy"].astype(bool), "shuffled_fewshot",
    )
    print(f"[ITEM162C] Step 3a RUNNING: armf_plus_T1bw25 & armf_plus_T1bw25_shuf (arm f meta={armf_meta})", flush=True)

    arm3a_evs = {"arm_f_ref": saved_armf_evs}
    arm3a_dgs = {"arm_f_ref": saved_armf_dgs}
    for ak, is_sh in (("armf_plus_T1bw25", False), ("armf_plus_T1bw25_shuf", True)):
        evs, dgs, fits = [], [], []
        for sd in SEEDS:
            ad_p = args.out_dir / "adapters" / f"162c_qwen06b_{ak}_s{sd}.pt"
            if ad_p.exists():
                ck = torch.load(ad_p, map_location="cpu", weights_only=False)
                st, dg = ck["adapter_state"], dict(ck["diag"])
            else:
                st, dg = I162._train_copy_one_seed(
                    "qwen06b", model, layers, fit_pairs, pt_armf, tok_A, tok_B,
                    replay_seqs, prompt_lens, pad_id, dev, seed=sd,
                    add_t1bw25=True, shuf_jpl=is_sh, jpl_pack=jpl_pack,
                )
                torch.save({"adapter_state": st, "diag": dg}, ad_p)

            def _ev_one():
                ev_r = I162._eval_student_suite(model, test_pairs, sa_pairs, p108d_pairs, tok_A, tok_B, dev, use_bf16=False, nll_eval_fn=_nll_fn)
                f_sc = I162._score_pairs_exact_b1_with_orders(model, fit_pairs, tok_A, tok_B, dev, use_bf16=False)
                return ev_r, f_sc

            (ev_r, f_sc), tg = _with_loaded_adapter(st, f"162c:{ak}_s{sd}", _ev_one)
            dg["kl_on"] = round(float(tg["all_on_kl_from_base"]), 6)
            dg["off_max_diff"] = float(tg["all_off_max_abs_diff_vs_unwrapped_fp32"])
            evs.append(ev_r)
            dgs.append(dg)
            fits.append({"arn": f_sc})
        arm3a_evs[ak] = evs
        arm3a_dgs[ak] = dgs
        fit268_report[ak] = I162._summarize_section_D_arn(fits, fit_cats)

    rep_armf = I162._summarize_student_arm("arm_f_ref", arm3a_evs["arm_f_ref"], arm3a_dgs["arm_f_ref"], base_ev, None, teacher_ref, test_cats, is_adv_108d, "float32")
    rep_shuf = I162._summarize_student_arm("armf_plus_T1bw25_shuf", arm3a_evs["armf_plus_T1bw25_shuf"], arm3a_dgs["armf_plus_T1bw25_shuf"], base_ev, None, teacher_ref, test_cats, is_adv_108d, "float32")
    rep_real = I162._summarize_student_arm("armf_plus_T1bw25", arm3a_evs["armf_plus_T1bw25"], arm3a_dgs["armf_plus_T1bw25"], base_ev, arm3a_evs["armf_plus_T1bw25_shuf"], teacher_ref, test_cats, is_adv_108d, "float32")

    def _paired_vs(evs_a, evs_b, tag_p):
        ha = np.mean([e["arn"]["hit"] for e in evs_a], axis=0)
        hb = np.mean([e["arn"]["hit"] for e in evs_b], axis=0)
        saa = np.mean([e["sa"]["hit"] for e in evs_a], axis=0)
        sab = np.mean([e["sa"]["hit"] for e in evs_b], axis=0)
        h108a = np.mean([e["h108"]["hit"] for e in evs_a], axis=0)
        h108b = np.mean([e["h108"]["hit"] for e in evs_b], axis=0)
        return {
            "arn_total": S0._paired_boot_diff_ci(ha, hb, _det_seed(f"162c|{tag_p}|tot")),
            "far_vs_near": S0._paired_boot_diff_ci(ha[test_cats == "far_vs_near"], hb[test_cats == "far_vs_near"], _det_seed(f"162c|{tag_p}|fvn")),
            "far_vs_far": S0._paired_boot_diff_ci(ha[test_cats == "far_vs_far"], hb[test_cats == "far_vs_far"], _det_seed(f"162c|{tag_p}|fvf")),
            "storyanalogy": S0._paired_boot_diff_ci(saa, sab, _det_seed(f"162c|{tag_p}|sa")),
            "item108d_all": S0._paired_boot_diff_ci(h108a, h108b, _det_seed(f"162c|{tag_p}|108a")),
            "item108d_adv": S0._paired_boot_diff_ci(h108a[is_adv_108d], h108b[is_adv_108d], _det_seed(f"162c|{tag_p}|108v")),
        }

    real_vs_armf = _paired_vs(arm3a_evs["armf_plus_T1bw25"], arm3a_evs["arm_f_ref"], "real_vs_armf")
    real_vs_shuf = _paired_vs(arm3a_evs["armf_plus_T1bw25"], arm3a_evs["armf_plus_T1bw25_shuf"], "real_vs_shuf")
    shuf_vs_armf = _paired_vs(arm3a_evs["armf_plus_T1bw25_shuf"], arm3a_evs["arm_f_ref"], "shuf_vs_armf")
    nll_dmg = any(v["seed_t_ci95"]["sig_gt_0"] for k, v in rep_real["nll_vs_base"].items() if k in ("wm234", "brand_new"))
    pt3a_read = classify_label_free_shape_reading(real_vs_armf, real_vs_shuf, shuf_vs_armf, nll_dmg)

    # Save per-item both-order answers outside git
    per_item_npz = args.out_dir / "item162c_qwen06b_per_item_orders_local.npz"
    orders_pack = {
        "seeds": np.array(SEEDS, dtype=np.int32),
        "test_idx": test_idx.astype(np.int32),
        "test_cats": test_cats,
        "swap_perm": swap_perm,
        "anchor_swap__untouched_diff_ab": base_swap_sc["diff_ab"].astype(np.float32),
        "anchor_swap__untouched_diff_ba": base_swap_sc["diff_ba"].astype(np.float32),
        "anchor_swap__gold_diff_ab": np.stack([e["diff_ab"] for e in saved_swap_evs["gold"]], axis=0).astype(np.float32),
        "anchor_swap__gold_diff_ba": np.stack([e["diff_ba"] for e in saved_swap_evs["gold"]], axis=0).astype(np.float32),
        "anchor_swap__teacher_fewshot_diff_ab": np.stack([e["diff_ab"] for e in saved_swap_evs["teacher_fewshot"]], axis=0).astype(np.float32),
        "anchor_swap__teacher_fewshot_diff_ba": np.stack([e["diff_ba"] for e in saved_swap_evs["teacher_fewshot"]], axis=0).astype(np.float32),
    }
    for ak, ev_list in arm3a_evs.items():
        for sk in ("arn", "sa", "h108"):
            orders_pack[f"{ak}__{sk}_diff_ab"] = np.stack([e[sk]["diff_ab"] for e in ev_list], axis=0).astype(np.float32)
            orders_pack[f"{ak}__{sk}_diff_ba"] = np.stack([e[sk]["diff_ba"] for e in ev_list], axis=0).astype(np.float32)
    np.savez_compressed(per_item_npz, **orders_pack)
    per_item_sha = _sha256_file(per_item_npz)

    rep = {
        "status": "COMPLETE",
        "exploratory_only": True,
        "item": "Item 162c (Referee Note 2026-12-01 14:25 PT Points 1, 2, & 3a) — Fit-268 Supplement, Gold Anchor-Swapped Shortcut Check, & Qwen3-0.6B-Base Label-Free Shape Tie (arm f + T1bw25)",
        "author_approved_training": "REFEREE NOTE 2026-12-01 14:25 PT Point 3a (armf_plus_T1bw25 and armf_plus_T1bw25_shuf only; Points 1 & 2 evaluation-only on saved adapters)",
        "base_models_only_verified": True,
        "precision": "float32",
        "newline_prefix": True,
        "zero_arn_text_stored": True,
        "student_hf_revision_sha": rev_sha,
        "teacher_pack_sha256": tpack_sha,
        "item153_targets_sha256": t153_sha,
        "replay_buffer_meta": replay_meta,
        "strict_3story_split": split_meta,
        "per_item_both_orders_npz_name": per_item_npz.name,
        "per_item_both_orders_npz_sha256": per_item_sha,
        "teacher_zero_far_vs_far_fit_vs_test_note": "Teacher zero-shot far_vs_far accuracy is 42/61 (0.68852) on fit items and 87/168 (0.51786) on test items; split strictly by 3-story overlap.",
        "point1_fit268_accuracy_all_arms": fit268_report,
        "point2_gold_anchor_swapped_shortcut_check": {
            "derangement_seed": ANCHOR_SWAP_SEED,
            "derangement_sha256": swap_perm_sha,
            "different_proverb_and_query_verified": "596/596",
            "untouched": sw_untouched,
            "gold": sw_gold,
            "teacher_fewshot": sw_tfs,
            **pt2_read,
        },
        "point3a_label_free_shape_tie": {
            "arm_f_label_meta": armf_meta,
            "comparison_arm_key": "arm_f_ref",
            "arms": {
                "arm_f_ref": rep_armf,
                "armf_plus_T1bw25": rep_real,
                "armf_plus_T1bw25_shuf": rep_shuf,
            },
            "contrasts": {
                "armf_plus_T1bw25_vs_arm_f": real_vs_armf,
                "armf_plus_T1bw25_vs_shuffled_twin": real_vs_shuf,
                "shuffled_twin_vs_arm_f": shuf_vs_armf,
                **pt3a_read,
            },
        },
        "script_sha256": _sha256_file(Path(__file__)),
        "elapsed_sec": round(time.time() - t0_all, 1),
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
    print(
        f"[ITEM162C] ALL_DONE pt2='{pt2_read['locked_reading_point2']}' pt3a='{pt3a_read['locked_reading_point3']}' "
        f"elapsed_s={rep['elapsed_sec']}",
        flush=True,
    )


if __name__ == "__main__":
    main()
