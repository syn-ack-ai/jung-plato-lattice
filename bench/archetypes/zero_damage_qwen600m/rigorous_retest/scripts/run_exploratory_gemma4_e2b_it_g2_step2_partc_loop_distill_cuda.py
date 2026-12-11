#!/usr/bin/env python3
"""Phase G2 Step 2 Part C — Arm LOOP_DISTILL (+ CTRL_LOOP_DISTILL) (~10:55 PT Sec 3).

Exploratory, stays out of paper/. Open-book scores only (never report as coding results).
ZERO answer key used anywhere in training (hard invariant `tr_ans is None` asserted).
ZERO raw prompt or reply text stored in JSON, checkpoints, or stdout (counts & hashes only).

Teacher selected automatically by committed Step 0c (03c1834, SHA e2207fff...):
  - Neither LOOP_1TURN (WEAK-6=0.551, NOT_BEST) nor LOOP_QNEAR (WEAK-6=0.640, NOT_BEST)
    read BEST_FORM -> FALLBACK teacher = LOOP_2TURN for non-prose scope items of c67f00ed
    ONLY (scope_V1_A [500] + scope_V2_A [500] = 1,000 items).
  - Target distribution matches registered CONSOLIDATE target verbatim:
    exact fp32 softmax over the 10 bare digit tokens '0'..'9' (final_logit_softcapping=30.0)
    from untouched chat in LOOP_2TURN form; loss = KL(p_teacher_10 || p_student_10).
  - Old behaviour (remaining 8,600 items of BROAD_9600: 3,000 non-prose look-up + 1,000
    cinc_A3 + 3,000 prose c67f00ed + 1,600 ADDED_1600): exact fp32 full-vocab (262,144)
    KL(p_unt || p_cur) at t_read on the same student prompt, plus ordinary+template TOP_K=32
    KL anchor (LAMBDA_KL=1.0, exact bf7e8f3a... pool as CONSOLIDATE).
  - Student prompts: ALL 1,000 distilled scope items are single-pass `primary` form (per
    "The student is the single-pass primary form"); the 8,600 old-behaviour anchor items
    keep CONSOLIDATE's exact 50/50 stratified primary + raw mask so both forms are anchored.
  - Pre-training gate: TEACHER_BUILD_FAULT (do not train!) if Stage 1 cutoff rate > 0.10 OR
    teacher full-vocab non-digit rate > 0.10 (checked overall AND per scope variant).
  - Heads: CHAT_OWN = (L29H1, L27H7, L29H5) vs CTRL_CHAT_OWN = (L29H6, L24H0, L27H0),
    exact 53050c00 settings (STEPS=500, LR=3e-4, GA=2, LK_MB=8, KL_MB=4, LAMBDA_KL=1.0),
    seeds (101, 102, 103), exact same BROAD batch order (SEED_TRAIN_BASE_BROAD + s).
  - Added reading: LOOP_DISTILL_FIXES_SCOPE = yes iff primary scope_V1:py_nocmt >= 0.50 on
    all 3 seeds AND 3-seed mean >= ctrl_mean + 0.10.
  - Stay-out halving bars locked against COMMITTED Step 2 JSON (93b4b8b, SHA 6612d13f...).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import tempfile
import time
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")

import run_exploratory_gap_census_and_teacher_aim_cuda as gc_mod  # noqa: E402
import run_exploratory_gemma4_e2b_it_g1_find_cuda as g1_mod  # noqa: E402
import run_exploratory_gemma4_e2b_it_g2_step0_loop_cuda as s0_mod  # noqa: E402
import run_exploratory_gemma4_e2b_it_g2_step1_stack_cuda as g2s1_mod  # noqa: E402
import run_exploratory_gemma4_e2b_it_g2_step2_train_cuda as old_s2  # noqa: E402
import run_exploratory_gemma4_e2b_it_g2_step2_v0935_cuda as v0935  # noqa: E402
import run_exploratory_gemma4_e2b_it_step0b_and_m2b_qnear_cuda as s0b_mod  # noqa: E402
import run_exploratory_gemma4_e2b_it_step0c_loop_forms_cuda as s0c_mod  # noqa: E402
import run_exploratory_gemma4_e2b_repair_pilot_cuda as gp_mod  # noqa: E402

REV_E2B_IT = g1_mod.REV_E2B_IT
PAD_ID = g1_mod.PAD_ID
BOS_ID = g1_mod.BOS_ID
MAX_NEW_REWRITE = s0b_mod.MAX_NEW_S0B  # 256
EVAL_SCHEMA_VERSION = "g2_step2_partc_loop_distill_v1"

EXPECTED_STEP0C_REPORT_SHA = "e2207fff82e3443cffb0c2504ec3e2f61ec48672f1548a14cfba9bc6e6f54416"
EXPECTED_STEP2_REPORT_SHA = "6612d13fb86b9ba948a580fc04bd5d638ff871f401a3bfab3b60aabf6a90c753"
DISTILL_SCOPE_FTAGS: frozenset[str] = frozenset({"scope_V1_A", "scope_V2_A"})
PARTC_GROUPS: dict[str, tuple[tuple[int, int], ...]] = {
    "LOOP_DISTILL": v0935.CHAT_OWN,
    "CTRL_LOOP_DISTILL": v0935.CTRL_CHAT_OWN,
}


def default_out_dir() -> Path:
    return Path.home() / "systemone" / "saved_livesync_ckpts" / "gemma4_e2b_it_g2_step2_partc_loop_distill"


def default_step2_dir() -> Path:
    return v0935.default_out_dir()


def default_step2_report_path() -> Path:
    return v0935.default_report_path()


def default_step0c_report_path() -> Path:
    return s0c_mod.default_report_path()


def default_report_path() -> Path:
    return (
        SCRIPT_DIR.parent
        / "v4_reasoning_unlock"
        / "exploratory_gemma4_e2b_it_g2_step2_partc_loop_distill_report.json"
    )


def check_teacher_build_fault(
    overall_cut: float,
    overall_nd: float,
    per_ftag_cut: dict[str, float],
    per_ftag_nd: dict[str, float],
) -> tuple[bool, list[str]]:
    reasons: list[str] = []
    if overall_cut > 0.10 + 1e-12:
        reasons.append(f"overall_cutoff={overall_cut:.5f}>0.10")
    if overall_nd > 0.10 + 1e-12:
        reasons.append(f"overall_non_digit={overall_nd:.5f}>0.10")
    for ft, v in sorted(per_ftag_cut.items()):
        if v > 0.10 + 1e-12:
            reasons.append(f"{ft}:cutoff={v:.5f}>0.10")
    for ft, v in sorted(per_ftag_nd.items()):
        if v > 0.10 + 1e-12:
            reasons.append(f"{ft}:non_digit={v:.5f}>0.10")
    return len(reasons) > 0, reasons


def check_loop_distill_fixes_scope(
    arm_sv1_seeds: list[float], ctrl_sv1_seeds: list[float]
) -> dict[str, Any]:
    arm_m = float(np.mean(arm_sv1_seeds))
    ctrl_m = float(np.mean(ctrl_sv1_seeds))
    all3_ge_050 = all(float(x) >= 0.50 - 1e-12 for x in arm_sv1_seeds)
    margin = arm_m - ctrl_m
    margin_ge_010 = margin >= 0.10 - 1e-12
    yes = all3_ge_050 and margin_ge_010
    return {
        "LOOP_DISTILL_FIXES_SCOPE": "yes" if yes else "no",
        "arm_scope_V1_py_nocmt_seeds": [round(float(x), 5) for x in arm_sv1_seeds],
        "arm_scope_V1_py_nocmt_mean": round(arm_m, 5),
        "ctrl_scope_V1_py_nocmt_seeds": [round(float(x), 5) for x in ctrl_sv1_seeds],
        "ctrl_scope_V1_py_nocmt_mean": round(ctrl_m, 5),
        "margin_vs_ctrl_mean": round(margin, 5),
        "all3_ge_050": all3_ge_050,
        "margin_ge_010": margin_ge_010,
    }


def cache_loop2turn_scope_teacher(
    model: Any,
    lm: Any,
    W_lm: Any,
    softcap: float | None,
    gtok: Any,
    broad_items: list[dict[str, Any]],
    scope_indices: list[int],
    d10_tids: list[int],
    cache_path: Path,
    dev: Any,
) -> tuple[Any, dict[str, Any]]:
    """Generate greedy <=256 Stage 1 rewrites for 1,000 non-prose scope items & score LOOP_2TURN.

    Stores counts, SHA-256 hashes, and fp32 [1000, 10] digit softmax probs ONLY — ZERO raw text!
    Diagnostic accuracy is computed post-hoc strictly for reporting and NEVER passed to training.
    """
    import torch
    import torch.nn.functional as F

    exp_prompts_sha = v0935.sha256_str_list([str(broad_items[i]["prompt"]) for i in scope_indices])
    if cache_path.exists():
        pay = torch.load(cache_path, map_location="cpu", weights_only=True)
        if pay.get("scope_prompts_sha256") == exp_prompts_sha and tuple(pay["probs_10"].shape) == (len(scope_indices), 10):
            meta = json.loads(str(pay["meta_json"]))
            print(f"[TEACHER CACHE HIT] {cache_path.name} probs_sha={meta['probs_sha256'][:12]} fault={meta['teacher_build_fault']}", flush=True)
            return pay["probs_10"], meta

    n = len(scope_indices)
    bodies_qlns = [s0b_mod.split_data_and_question_line(str(broad_items[i]["prompt"])) for i in scope_indices]
    s1_ids = [s0c_mod.encode_stage1_prompt(gtok, b) for b, _ in bodies_qlns]

    print(f"[PART C TEACHER S1] Generating greedy <=256 rewrites for {n} scope items (bs=64)...", flush=True)
    t0 = time.time()
    tks, txts, cuts = s0_mod.batch_greedy_with_cutoff(model, gtok, s1_ids, MAX_NEW_REWRITE, 64, dev)
    t_gen = time.time() - t0
    hr = hashlib.sha256()
    for s in txts:
        hr.update(s.encode("utf-8", errors="replace") + b"\x00")
    rewrites_sha = hr.hexdigest()
    print(f"  [S1 OK] cutoffs={sum(cuts)}/{n} mean_len={np.mean([len(x) for x in tks]):.1f} max_len={max(len(x) for x in tks)} ({t_gen:.1f}s)", flush=True)

    l2_ids = [s0c_mod.encode_loop_2turn_plain(gtok, b, rt, q) for (b, q), rt in zip(bodies_qlns, txts)]
    del txts  # never keep raw text longer than needed!
    l2_sha = v0935.sha256_id_lists(l2_ids)

    print(f"[PART C TEACHER S2] Scoring LOOP_2TURN fp32 10-digit softmax probs (bs=32)...", flush=True)
    t1_s = time.time()
    probs = torch.empty((n, 10), dtype=torch.float32)
    order = sorted(range(n), key=lambda k: len(l2_ids[k]))
    d10_t = torch.tensor(d10_tids, dtype=torch.long, device=dev)
    d10_set = set(d10_tids)
    W_d10 = W_lm[d10_t].detach()
    is_digit_top1 = [False] * n
    full_top1 = [0] * n

    with torch.inference_mode():
        for st in range(0, n, 32):
            b_idx = order[st : st + 32]
            seqs = [l2_ids[k] for k in b_idx]
            inp, att = gp_mod.make_padded_batch(seqs, PAD_ID, dev)
            lp = torch.tensor([len(s) - 1 for s in seqs], dtype=torch.long, device=dev)
            hs = lm(input_ids=inp, attention_mask=att, use_cache=False).last_hidden_state
            h_r = hs[torch.arange(len(b_idx), device=dev), lp, :]
            lg_10 = gp_mod.apply_softcap(F.linear(h_r.to(W_d10.dtype), W_d10).float(), softcap)
            pr_10 = F.softmax(lg_10, dim=-1).cpu()
            lg_all = gp_mod.apply_softcap(F.linear(h_r.to(W_lm.dtype), W_lm).float(), softcap)
            top1_all = lg_all.argmax(dim=-1).tolist()
            for j, orig_k in enumerate(b_idx):
                probs[orig_k] = pr_10[j]
                full_top1[orig_k] = int(top1_all[j])
                is_digit_top1[orig_k] = int(top1_all[j]) in d10_set
            del inp, att, lp, hs, h_r, lg_10, pr_10, lg_all

    assert torch.isfinite(probs).all()
    assert float((probs.sum(dim=-1) - 1.0).abs().max().item()) < 1e-5

    d10_pos = {tid: j for j, tid in enumerate(d10_tids)}
    by_ft_n: Counter[str] = Counter()
    by_ft_cut: Counter[str] = Counter()
    by_ft_nd: Counter[str] = Counter()
    by_ft_ok_10: Counter[str] = Counter()
    by_ft_ok_full: Counter[str] = Counter()
    by_ft_len: dict[str, list[int]] = {}
    ent_sum = 0.0
    for k, bi in enumerate(scope_indices):
        ft = str(broad_items[bi]["family_tag"])
        gt_tid = int(broad_items[bi]["ans_tid"])
        by_ft_n[ft] += 1
        by_ft_len.setdefault(ft, []).append(len(tks[k]))
        if cuts[k]:
            by_ft_cut[ft] += 1
        if not is_digit_top1[k]:
            by_ft_nd[ft] += 1
        if int(probs[k].argmax().item()) == d10_pos[gt_tid]:
            by_ft_ok_10[ft] += 1
        if full_top1[k] == gt_tid:
            by_ft_ok_full[ft] += 1
        pk = probs[k].clamp(min=1e-12)
        ent_sum += float(-(pk * pk.log()).sum().item())

    overall_cut = sum(by_ft_cut.values()) / n
    overall_nd = sum(by_ft_nd.values()) / n
    per_ft_cut = {ft: round(by_ft_cut[ft] / by_ft_n[ft], 5) for ft in sorted(by_ft_n)}
    per_ft_nd = {ft: round(by_ft_nd[ft] / by_ft_n[ft], 5) for ft in sorted(by_ft_n)}
    fault, fault_reasons = check_teacher_build_fault(overall_cut, overall_nd, per_ft_cut, per_ft_nd)

    probs_sha = hashlib.sha256(probs.numpy().tobytes()).hexdigest()
    meta = {
        "teacher_form": "loop_2turn",
        "applies_to": "non_prose_scope_of_c67f00ed_only (fallback from Step 0c 03c1834)",
        "n_scope_items": n,
        "counts_by_ftag": dict(sorted(by_ft_n.items())),
        "scope_prompts_sha256": exp_prompts_sha,
        "rewrites_sha256": rewrites_sha,
        "loop2turn_ids_sha256": l2_sha,
        "probs_sha256": probs_sha,
        "n_cutoffs_at_256": int(sum(by_ft_cut.values())),
        "frac_cutoff_overall": round(overall_cut, 5),
        "frac_cutoff_by_ftag": per_ft_cut,
        "n_non_digit_full_vocab": int(sum(by_ft_nd.values())),
        "frac_non_digit_overall": round(overall_nd, 5),
        "frac_non_digit_by_ftag": per_ft_nd,
        "mean_rewrite_len_by_ftag": {ft: round(float(np.mean(by_ft_len[ft])), 2) for ft in sorted(by_ft_len)},
        "max_rewrite_len_by_ftag": {ft: int(max(by_ft_len[ft])) for ft in sorted(by_ft_len)},
        "mean_entropy_nats_10cand": round(ent_sum / n, 5),
        "diagnostic_only_teacher_acc_10cand_overall": round(sum(by_ft_ok_10.values()) / n, 5),
        "diagnostic_only_teacher_acc_10cand_by_ftag": {ft: round(by_ft_ok_10[ft] / by_ft_n[ft], 5) for ft in sorted(by_ft_n)},
        "diagnostic_only_teacher_acc_fullvocab_by_ftag": {ft: round(by_ft_ok_full[ft] / by_ft_n[ft], 5) for ft in sorted(by_ft_n)},
        "teacher_build_fault": fault,
        "teacher_build_fault_reasons": fault_reasons,
        "elapsed_gen_sec": round(t_gen, 2),
        "elapsed_score_sec": round(time.time() - t1_s, 2),
    }
    old_s2.atomic_torch_save(
        cache_path,
        {"scope_prompts_sha256": exp_prompts_sha, "probs_10": probs, "meta_json": json.dumps(meta)},
    )
    print(
        f"  [TEACHER S2 OK] cut={overall_cut:.4f} nd={overall_nd:.4f} "
        f"diag_acc={meta['diagnostic_only_teacher_acc_10cand_by_ftag']} H={meta['mean_entropy_nats_10cand']:.4f} "
        f"fault={fault} ({meta['elapsed_score_sec']:.1f}s)",
        flush=True,
    )
    return probs, meta


def build_partc_report(
    chat_rec: dict[str, Any],
    arm_recs: list[dict[str, Any]],
    ctrl_recs: list[dict[str, Any]],
    teacher_meta: dict[str, Any],
    step2_rep: dict[str, Any],
    student_ids_sha: str,
    step0c_sha: str,
    step2_sha: str,
    startup_diff: float,
    elapsed_sec: float,
) -> dict[str, Any]:
    unt_pri = chat_rec["forms"]["primary"]
    unt_qn = chat_rec["forms"]["q_near"]
    unt_wt2_bos = float(chat_rec["wt2_bos_nll"])
    unt_wt2_raw = float(chat_rec["wt2_raw_nll"])
    unt_aggs = {fm: v0935.compute_aggregates(chat_rec["forms"][fm]) for fm in ("primary", "q_near", "raw", "free")}

    def _summarize_group(gn: str, recs: list[dict[str, Any]]) -> dict[str, Any]:
        heads = PARTC_GROUPS[gn]
        agg_by_form = {}
        for fm in ("primary", "q_near", "raw", "free"):
            s_a = [v0935.compute_aggregates(r["forms"][fm]) for r in recs]
            agg_by_form[fm] = {
                k: {
                    "seeds": [sa[k] for sa in s_a],
                    "mean": round(float(np.mean([sa[k] for sa in s_a])), 6),
                    "gain_vs_chat_alone": round(float(np.mean([sa[k] for sa in s_a])) - unt_aggs[fm][k], 6),
                }
                for k in s_a[0]
            }
        e2_sum = {}
        for ek in ("s3a:table_rows_not_recent:E2", "s3a:table_rows_recent:E2"):
            e2_sum[ek] = {}
            for fm in ("primary", "raw", "q_near"):
                vs = [float(r["e2_tables"][ek][fm]["acc"]) for r in recs]
                uv = float(chat_rec["e2_tables"][ek][fm]["acc"])
                e2_sum[ek][fm] = {"unt": round(uv, 5), "seeds": [round(v, 5) for v in vs], "mean": round(float(np.mean(vs)), 5), "delta": round(float(np.mean(vs)) - uv, 5)}
        db = [float(r["d_wt2_bos_nll"]) for r in recs]
        dr = [float(r["d_wt2_raw_nll"]) for r in recs]
        cid = [float(r["chat_cost_50"]["frac_identical_text"]) for r in recs]
        ckf = [float(r["chat_cost_50"]["mean_kl_first32_full_vocab"]) for r in recs]
        ck32 = [float(r["chat_cost_50"]["mean_kl_first32_top32"]) for r in recs]
        cm_pri = {
            ck: {
                "unt": round(float(unt_pri[ck]["acc"]), 5),
                "mean": round(float(np.mean([float(r["forms"]["primary"][ck]["acc"]) for r in recs])), 5),
                "delta": round(float(np.mean([float(r["forms"]["primary"][ck]["acc"]) for r in recs])) - float(unt_pri[ck]["acc"]), 5),
                "seeds": [round(float(r["forms"]["primary"][ck]["acc"]), 5) for r in recs],
            }
            for ck in unt_pri
        }
        cm_qn = {
            ck: {
                "unt": round(float(unt_qn[ck]["acc"]), 5),
                "mean": round(float(np.mean([float(r["forms"]["q_near"][ck]["acc"]) for r in recs])), 5),
                "delta": round(float(np.mean([float(r["forms"]["q_near"][ck]["acc"]) for r in recs])) - float(unt_qn[ck]["acc"]), 5),
            }
            for ck in unt_qn
        }
        g1h_pool = {}
        for sn in v0935.G1H_AUDIT_CELLS:
            kr = sum(int(r["g1h_primary"][sn]["vs_chat_alone"]["kept_right"]) for r in recs)
            br = sum(int(r["g1h_primary"][sn]["vs_chat_alone"]["broken"]) for r in recs)
            fx = sum(int(r["g1h_primary"][sn]["vs_chat_alone"]["fixed"]) for r in recs)
            sw = sum(int(r["g1h_primary"][sn]["vs_chat_alone"]["still_wrong"]) for r in recs)
            b_to: Counter[str] = Counter()
            f_fr: Counter[str] = Counter()
            for r in recs:
                b_to.update(r["g1h_primary"][sn]["vs_chat_alone"]["broken_added_error_classes"])
                f_fr.update(r["g1h_primary"][sn]["vs_chat_alone"]["fixed_removed_error_classes"])
            g1h_pool[sn] = {"kept_right": kr, "broken": br, "fixed": fx, "still_wrong": sw, "broken_to": dict(sorted(b_to.items())), "fixed_from": dict(sorted(f_fr.items()))}
        return {
            "heads": [f"L{l}H{h}" for l, h in heads],
            "n_params": v0935.head_param_count_gemma(heads),
            "used_answer_key": False,
            "delta_l2_seeds": [round(float(r["delta_l2"]), 5) for r in recs],
            "delta_l2_mean": round(float(np.mean([float(r["delta_l2"]) for r in recs])), 5),
            "delta_sha256s": {f"s{r['seed']}": r["delta_sha256"] for r in recs},
            "dWT2_with_BOS": {"base": round(unt_wt2_bos, 6), "seeds": [round(x, 6) for x in db], "mean": round(float(np.mean(db)), 6), "pct_of_base": round(100.0 * float(np.mean(db)) / unt_wt2_bos, 4)},
            "dWT2_without_BOS_companion": {"base": round(unt_wt2_raw, 6), "seeds": [round(x, 6) for x in dr], "mean": round(float(np.mean(dr)), 6), "pct_of_base": round(100.0 * float(np.mean(dr)) / unt_wt2_raw, 4)},
            "chat_cost_50_mean": {"frac_identical_text_mean": round(float(np.mean(cid)), 5), "frac_identical_text_seeds": [round(x, 5) for x in cid], "mean_kl_first32_full_vocab_mean": round(float(np.mean(ckf)), 6), "mean_kl_first32_full_vocab_seeds": [round(x, 6) for x in ckf], "mean_kl_first32_top32_mean": round(float(np.mean(ck32)), 6)},
            "aggregates_by_form": agg_by_form,
            "e2_tables_no_bar": e2_sum,
            "g1h_transitions_primary": g1h_pool,
            "cell_means_primary": cm_pri,
            "cell_means_q_near": cm_qn,
        }

    gs_arm = _summarize_group("LOOP_DISTILL", arm_recs)
    gs_ctrl = _summarize_group("CTRL_LOOP_DISTILL", ctrl_recs)

    cb_arm = v0935.evaluate_cost_bars(unt_pri, [r["forms"]["primary"] for r in arm_recs], [float(r["d_wt2_bos_nll"]) for r in arm_recs], unt_wt2_bos)
    cb_ctrl = v0935.evaluate_cost_bars(unt_pri, [r["forms"]["primary"] for r in ctrl_recs], [float(r["d_wt2_bos_nll"]) for r in ctrl_recs], unt_wt2_bos)

    w8 = v0935.classify_target_and_verdict(
        unt_aggs["primary"]["WEAK_8"],
        [v0935.compute_aggregates(r["forms"]["primary"])["WEAK_8"] for r in arm_recs],
        [v0935.compute_aggregates(r["forms"]["primary"])["WEAK_8"] for r in ctrl_recs],
        cb_arm["all_cost_bars_pass"],
        cb_arm["distinct_missed_labels"],
    )
    w6 = v0935.classify_target_and_verdict(
        unt_aggs["primary"]["WEAK_6"],
        [v0935.compute_aggregates(r["forms"]["primary"])["WEAK_6"] for r in arm_recs],
        [v0935.compute_aggregates(r["forms"]["primary"])["WEAK_6"] for r in ctrl_recs],
        cb_arm["all_cost_bars_pass"],
        cb_arm["distinct_missed_labels"],
    )
    scope_reading = check_loop_distill_fixes_scope(
        gs_arm["cell_means_primary"]["scope_V1:py_nocmt"]["seeds"],
        gs_ctrl["cell_means_primary"]["scope_V1:py_nocmt"]["seeds"],
    )

    # Compare against committed Step 2 NARROW (93b4b8b)
    nar_sv1 = float(step2_rep["group_summaries"]["NARROW"]["cell_means_primary"]["scope_V1:py_nocmt"]["mean"])
    nar_acA_drop = float(step2_rep["arm_readings"]["NARROW"]["cost_bars"]["stay_out_8"]["per_cell"]["c2:alias_chain:A"]["drop_mean"])
    nar_acB_drop = float(step2_rep["arm_readings"]["NARROW"]["cost_bars"]["stay_out_8"]["per_cell"]["c2:alias_chain:B"]["drop_mean"])
    ld_acA_drop = float(cb_arm["stay_out_8"]["per_cell"]["c2:alias_chain:A"]["drop_mean"])
    ld_acB_drop = float(cb_arm["stay_out_8"]["per_cell"]["c2:alias_chain:B"]["drop_mean"])
    ld_max_stay = float(cb_arm["stay_out_8"]["max_observed_drop_mean"])

    # Strong-teacher 5 & 3 companions
    st5_vals = [v0935.compute_aggregates(r["forms"]["primary"])["STRONG_TEACHER_5"] for r in arm_recs]
    st3_vals = [v0935.compute_aggregates(r["forms"]["primary"])["STRONG_TEACHER_3"] for r in arm_recs]
    st5_hg = unt_aggs["primary"]["STRONG_TEACHER_5"] + 0.5 * (1.0 - unt_aggs["primary"]["STRONG_TEACHER_5"])
    st3_hg = unt_aggs["primary"]["STRONG_TEACHER_3"] + 0.5 * (1.0 - unt_aggs["primary"]["STRONG_TEACHER_3"])

    # Combined 5-arm Step 3 trigger check & Best G2 Result
    all5 = dict(step2_rep["arm_readings"])
    all5["LOOP_DISTILL"] = {"weak_8": w8, "cost_bars": cb_arm}
    met_any = [k for k, v in all5.items() if v["weak_8"]["target_bar_met"]]
    step3_trig = len(met_any) > 0 and all(all5[k]["weak_8"]["label"] == "PARTIAL" for k in met_any)
    repairs = [k for k, v in all5.items() if v["weak_8"]["label"] == "REPAIRS_CHAT"]
    partials = [k for k, v in all5.items() if v["weak_8"]["label"] == "PARTIAL"]
    if repairs:
        best5 = min(repairs, key=lambda k: float(all5[k]["cost_bars"]["dWT2_bos"]["mean"]))
        best5_rule = "REPAIRS_CHAT_lowest_dWT2_bos"
    elif partials:
        best5 = min(partials, key=lambda k: (int(all5[k]["cost_bars"]["n_missed_cost_bars"]), float(all5[k]["cost_bars"]["dWT2_bos"]["mean"])))
        best5_rule = "PARTIAL_fewest_missed_cost_bars_then_lowest_dWT2_bos"
    else:
        best5 = max(all5, key=lambda k: float(all5[k]["weak_8"]["rep_mean"]))
        best5_rule = "highest_mean_WEAK_8"

    kv_nr_drop = round(float(unt_pri["s3a:kv_log_not_recent"]["acc"]) - gs_arm["cell_means_primary"]["s3a:kv_log_not_recent"]["mean"], 5)
    kv_rc_drop = round(float(unt_pri["s3a:kv_log_recent"]["acc"]) - gs_arm["cell_means_primary"]["s3a:kv_log_recent"]["mean"], 5)
    ref_checks = {
        "loop_distill_fixes_scope": {"reading": scope_reading["LOOP_DISTILL_FIXES_SCOPE"], "matched": scope_reading["LOOP_DISTILL_FIXES_SCOPE"] == "yes"},
        "kv_log_drop_le_005_if_best_form_teacher": {
            "condition_met_best_form": False,
            "note": "Fallback LOOP_2TURN (scope-only) applied per Step 0c; kv_log drops reported as companion.",
            "kv_log_nr_drop": kv_nr_drop,
            "kv_log_rc_drop": kv_rc_drop,
            "both_le_005": kv_nr_drop <= 0.05 and kv_rc_drop <= 0.05,
        },
        "loop_distill_beats_narrow_on_scope_V1_py_nocmt": {
            "loop_distill_mean": gs_arm["cell_means_primary"]["scope_V1:py_nocmt"]["mean"],
            "narrow_committed_mean": nar_sv1,
            "matched": gs_arm["cell_means_primary"]["scope_V1:py_nocmt"]["mean"] > nar_sv1,
        },
    }

    pri_w6_g = gs_arm["aggregates_by_form"]["primary"]["WEAK_6"]["gain_vs_chat_alone"]
    qn_w6_g = gs_arm["aggregates_by_form"]["q_near"]["WEAK_6"]["gain_vs_chat_alone"]

    return {
        "status": "OK",
        "experiment": "GEMMA4_E2B_IT_PHASE_G2_STEP2_PARTC_LOOP_DISTILL",
        "authority_ref": "AUTHOR'S NOTE (2026-12-07 ~10:55 PT) Sec 3 (Part C) + ~09:35/~10:10/~10:25/13:11 PT",
        "model_chat": f"google/gemma-4-E2B-it@{REV_E2B_IT}",
        "step0c_ref_commit": "03c183418356c6a26d7bf3de08865b41c40162cb",
        "step0c_ref_report_sha256": step0c_sha,
        "step2_ref_commit": "93b4b8b87ec28cbd5fb27e1473407f81ad13202e",
        "step2_ref_report_sha256": step2_sha,
        "g1f_held_versus_said_restatement": v0935.G1F_HELD_VS_SAID_BLOCK,
        "control_head_exact_ranks_of_280": v0935.load_control_ranks_from_step0b(),
        "student_prompt_design": {
            "distilled_scope_1000": "100% single-pass primary form (scope_V1_A [500] + scope_V2_A [500])",
            "old_behaviour_8600": "CONSOLIDATE's exact 50/50 primary + raw mask (3,000 non-prose look-up + 1,000 cinc_A3 + 3,000 prose c67f00ed + 1,600 ADDED_1600)",
            "student_tokenized_ids_sha256": student_ids_sha,
            "used_answer_key": False,
        },
        "teacher_meta": teacher_meta,
        "startup_bf16_parity_max_abs_diff": round(startup_diff, 8),
        "zero_text_stored": True,
        "script_sha256": old_s2.sha256_file(Path(__file__).resolve()),
        "fp32_readout_note": "Single-token accuracy uses fp32 readout with final_logit_softcapping=30.0 (bs=32, full 10,880-item list).",
        "open_book_disclaimer": "OPEN-BOOK SCORES ONLY: exploratory Gemma-4-E2B-it run, stays out of paper/. Never report as coding results.",
        "verdict_weak_8": w8,
        "verdict_weak_6": w6,
        "loop_distill_fixes_scope_reading": scope_reading,
        "strong_teacher_5": {"base": unt_aggs["primary"]["STRONG_TEACHER_5"], "half_gap_exact": round(st5_hg, 6), "seeds": st5_vals, "mean": round(float(np.mean(st5_vals)), 6), "all3_ge_half_gap": all(x >= st5_hg - 1e-12 for x in st5_vals)},
        "strong_teacher_3": {"base": unt_aggs["primary"]["STRONG_TEACHER_3"], "half_gap_exact": round(st3_hg, 6), "seeds": st3_vals, "mean": round(float(np.mean(st3_vals)), 6), "all3_ge_half_gap": all(x >= st3_hg - 1e-12 for x in st3_vals)},
        "primary_vs_q_near_gains": {
            "WEAK_6_gain_primary": round(pri_w6_g, 6),
            "WEAK_6_gain_q_near": round(qn_w6_g, 6),
            "WEAK_6_diff_pri_minus_qn": round(pri_w6_g - qn_w6_g, 6),
            "WEAK_6_qn_at_least_015_smaller": (pri_w6_g - qn_w6_g) >= 0.15 - 1e-12,
        },
        "vs_committed_narrow_alias_chain_bars": {
            "narrow_alias_chain_A_drop": nar_acA_drop,
            "half_bar_A": round(0.5 * nar_acA_drop, 5),
            "loop_distill_alias_chain_A_drop": ld_acA_drop,
            "A_below_half": ld_acA_drop < 0.5 * nar_acA_drop - 1e-12,
            "narrow_alias_chain_B_drop": nar_acB_drop,
            "half_bar_B": round(0.5 * nar_acB_drop, 5),
            "loop_distill_alias_chain_B_drop": ld_acB_drop,
            "B_below_half": ld_acB_drop < 0.5 * nar_acB_drop - 1e-12,
            "both_A_and_B_below_half": (ld_acA_drop < 0.5 * nar_acA_drop - 1e-12) and (ld_acB_drop < 0.5 * nar_acB_drop - 1e-12),
            "loop_distill_max_stayout_drop": ld_max_stay,
        },
        "cost_bars": cb_arm,
        "control_cost_bars_reference": cb_ctrl,
        "combined_5arm_step3_and_best_g2": {
            "arms_checked": sorted(all5.keys()),
            "arms_meeting_target_bar": met_any,
            "step3_triggered": step3_trig,
            "best_arm": best5,
            "rule": best5_rule,
        },
        "referee_predictions_scorecard": ref_checks,
        "group_summaries": {"LOOP_DISTILL": gs_arm, "CTRL_LOOP_DISTILL": gs_ctrl},
        "elapsed_sec": round(elapsed_sec, 2),
    }


def mode_self_test() -> None:
    import torch
    import torch.nn.functional as F
    from transformers import AutoTokenizer

    t0 = time.time()
    s0c_p = default_step0c_report_path()
    s2_p = default_step2_report_path()
    assert old_s2.sha256_file(s0c_p) == EXPECTED_STEP0C_REPORT_SHA
    assert old_s2.sha256_file(s2_p) == EXPECTED_STEP2_REPORT_SHA
    s0c_rep = json.loads(s0c_p.read_text(encoding="utf-8"))
    assert s0c_rep["part_c_teacher_selection"]["selected_teacher_form"] == "loop_2turn"
    assert s0c_rep["part_c_teacher_selection"]["is_fallback"] is True
    s2_rep = json.loads(s2_p.read_text(encoding="utf-8"))
    assert s2_rep["status"] == "OK_COMPLETE_24"

    # 1. Unit test teacher build fault + LOOP_DISTILL_FIXES_SCOPE
    assert check_teacher_build_fault(0.0, 0.0, {"scope_V1_A": 0.0, "scope_V2_A": 0.0}, {"scope_V1_A": 0.0, "scope_V2_A": 0.0}) == (False, [])
    assert check_teacher_build_fault(0.06, 0.0, {"scope_V1_A": 0.12, "scope_V2_A": 0.0}, {"scope_V1_A": 0.0, "scope_V2_A": 0.0})[0] is True
    assert check_teacher_build_fault(0.0, 0.11, {"scope_V1_A": 0.0}, {"scope_V1_A": 0.11})[0] is True
    assert check_loop_distill_fixes_scope([0.55, 0.60, 0.65], [0.40, 0.42, 0.44])["LOOP_DISTILL_FIXES_SCOPE"] == "yes"
    assert check_loop_distill_fixes_scope([0.49, 0.90, 0.90], [0.20, 0.20, 0.20])["LOOP_DISTILL_FIXES_SCOPE"] == "no"
    assert check_loop_distill_fixes_scope([0.85, 0.85, 0.85], [0.80, 0.80, 0.80])["LOOP_DISTILL_FIXES_SCOPE"] == "no"

    # 2. Verify soft-KL autograd backward under no_grad target
    lg = torch.randn(3, 10, requires_grad=True)
    with torch.no_grad():
        pref = F.softmax(torch.randn(3, 10), dim=-1).detach().clone()
    l_v = F.kl_div(F.log_softmax(lg, dim=-1), pref, reduction="sum")
    l_v.backward()
    assert lg.grad is not None and torch.isfinite(lg.grad).all()

    # 3. Verify exact 1,000 scope split & LOOP_2TURN encoding + student_ids hash
    snap_it = Path.home() / ".cache/huggingface/hub/models--google--gemma-4-E2B-it/snapshots" / REV_E2B_IT
    assert snap_it.exists()
    qtok = AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B-Base", local_files_only=True)
    gtok = AutoTokenizer.from_pretrained(str(snap_it), local_files_only=True)
    records, slice_indices, _, _ = g2s1_mod.build_g1_eval_records(gtok)
    raw_prompts = [gtok.decode(r["ids_raw"][1:], skip_special_tokens=False) for r in records]
    mix = v0935.build_training_mixes(qtok, gtok, raw_prompts)
    scope_indices = [i for i, it in enumerate(mix["broad_items"]) if it["family_tag"] in DISTILL_SCOPE_FTAGS]
    assert len(scope_indices) == 1000
    fc = Counter(mix["broad_items"][i]["family_tag"] for i in scope_indices)
    assert fc == {"scope_V1_A": 500, "scope_V2_A": 500}, fc
    for i in scope_indices:
        b, q = s0b_mod.split_data_and_question_line(str(mix["broad_items"][i]["prompt"]))
        assert len(b) > 0 and len(q) > 0
    scope_set = set(scope_indices)
    stu_ids = [
        g1_mod.encode_primary(gtok, str(it["prompt"])) if i in scope_set else mix["broad_ids"][i]
        for i, it in enumerate(mix["broad_items"])
    ]
    stu_sha = v0935.sha256_id_lists(stu_ids)

    # 4. End-to-end mock build_partc_report + atomic_write_json + atomic_torch_save round-trip
    chat_p = default_step2_dir() / "eval_chat_alone.json"
    assert chat_p.exists(), chat_p
    chat_rec = json.loads(chat_p.read_text(encoding="utf-8"))
    # Construct minimal mock arm/ctrl rec reusing chat_rec + adding vs_chat_alone keys
    mock_g1h = {}
    for sn in v0935.G1H_AUDIT_CELLS:
        mock_g1h[sn] = {
            "summary": chat_rec["g1h_primary"][sn]["summary"],
            "vs_chat_alone": {"kept_right": 100, "broken": 0, "fixed": 0, "still_wrong": 60, "broken_added_error_classes": {}, "fixed_removed_error_classes": {}},
        }
    mk = []
    for s in v0935.SEEDS_3:
        r = dict(chat_rec)
        r["seed"] = s
        r["delta_l2"] = 1.0
        r["delta_sha256"] = "a" * 64
        r["g1h_primary"] = mock_g1h
        mk.append(r)
    mrep = build_partc_report(chat_rec, mk, mk, {"teacher_build_fault": False, "n_scope_items": 1000}, s2_rep, stu_sha, EXPECTED_STEP0C_REPORT_SHA, EXPECTED_STEP2_REPORT_SHA, 0.0, 1.0)
    with tempfile.TemporaryDirectory() as td:
        jp = Path(td) / "r.json"
        tp = Path(td) / "t.pt"
        old_s2.atomic_write_json(jp, mrep)
        old_s2.atomic_torch_save(tp, {"ok": torch.zeros(2)})
        assert json.loads(jp.read_text())["status"] == "OK"
        assert torch.load(tp, map_location="cpu", weights_only=True)["ok"].shape == (2,)

    print(
        json.dumps(
            {
                "status": "SELF_TEST_PASS",
                "script_sha256": old_s2.sha256_file(Path(__file__).resolve()),
                "n_distill_scope": len(scope_indices),
                "n_old_behaviour": len(stu_ids) - len(scope_indices),
                "scope_counts": dict(fc),
                "student_tokenized_ids_sha256": stu_sha,
                "scope_prompts_sha256": v0935.sha256_str_list([str(mix["broad_items"][i]["prompt"]) for i in scope_indices]),
                "elapsed_sec": round(time.time() - t0, 2),
            },
            indent=2,
        ),
        flush=True,
    )


def mode_run(args: argparse.Namespace) -> None:
    import torch
    from transformers import AutoTokenizer

    t_all = time.time()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    assert torch.cuda.is_available(), "CUDA required"

    s0c_p = default_step0c_report_path()
    s2_p = default_step2_report_path()
    s0c_sha = old_s2.sha256_file(s0c_p)
    s2_sha = old_s2.sha256_file(s2_p)
    assert s0c_sha == EXPECTED_STEP0C_REPORT_SHA, s0c_sha
    assert s2_sha == EXPECTED_STEP2_REPORT_SHA, s2_sha
    step2_rep = json.loads(s2_p.read_text(encoding="utf-8"))

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    report_path = Path(args.report_path)

    snap_it = Path.home() / ".cache/huggingface/hub/models--google--gemma-4-E2B-it/snapshots" / REV_E2B_IT
    assert snap_it.exists(), snap_it
    qtok = AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B-Base", local_files_only=True)
    gtok = AutoTokenizer.from_pretrained(str(snap_it), local_files_only=True)

    assert g1_mod.format_spec_hashes() == g2s1_mod.EXPECTED_SPEC_HASHES
    records, slice_indices, all_cls, _ = g2s1_mod.build_g1_eval_records(gtok)
    raw_prompts = [gtok.decode(r["ids_raw"][1:], skip_special_tokens=False) for r in records]
    pri_ids = [r["ids_pri"] for r in records]
    raw_ids = [r["ids_raw"] for r in records]
    fre_ids = [r["ids_fre"] for r in records]
    qn_ids = [s0b_mod.encode_q_near(gtok, rp) for rp in raw_prompts]
    aux = v0935.build_g1h_metas_and_e2_tables(gtok, records, slice_indices, raw_prompts)
    mix = v0935.build_training_mixes(qtok, gtok, raw_prompts)
    d10_tids = mix["d10_tids"]
    d10_set = set(d10_tids)

    scope_indices = [i for i, it in enumerate(mix["broad_items"]) if it["family_tag"] in DISTILL_SCOPE_FTAGS]
    assert len(scope_indices) == 1000
    scope_set = set(scope_indices)
    # Distilled scope items: 100% single-pass primary form; old-behaviour 8,600: CONSOLIDATE's exact 50/50 mask
    stu_ids = [
        g1_mod.encode_primary(gtok, str(it["prompt"])) if i in scope_set else mix["broad_ids"][i]
        for i, it in enumerate(mix["broad_items"])
    ]
    stu_sha = v0935.sha256_id_lists(stu_ids)
    twin_row_for_idx = [-1] * len(mix["broad_items"])
    for row_i, bi in enumerate(scope_indices):
        twin_row_for_idx[bi] = row_i

    chat50_p = v0935.default_chat50_path()
    assert old_s2.sha256_file(chat50_p) == v0935.EXPECTED_CHAT50_SHA
    chat50_reqs = list(json.loads(chat50_p.read_text(encoding="utf-8"))["requests"])
    chat50_ids = [
        gtok.encode(
            gtok.apply_chat_template([{"role": "user", "content": r}], tokenize=False, add_generation_prompt=True, enable_thinking=False),
            add_special_tokens=False,
        )
        for r in chat50_reqs
    ]
    assert all(s[0] == BOS_ID and s[1] != BOS_ID for s in chat50_ids)

    dd = gp_mod.default_data_dir()
    kl_tr_seqs, kl_dv_raw, kl_dv_tpl, _ = old_s2.build_mixed_kl_pool(
        dd / "live_sync_frames_pack.npz",
        qtok,
        gtok,
        gp_mod.KL_POOL_TRAIN_N,
        gp_mod.KL_DEV_N,
        gp_mod.KL_MAX_LEN,
        gp_mod.SEED_KL_SAMPLE,
        v0935.SEED_KL_SPLIT,
        chat50_reqs,
    )
    del qtok

    wt2_lines = json.loads((dd / "wikitext2_raw_test.json").read_text(encoding="utf-8"))
    wt2_all = gtok.encode("\n\n".join(x for x in wt2_lines if str(x).strip()), add_special_tokens=False)
    wt2_raw = [wt2_all[i : i + gp_mod.WT2_SEQ_LEN] for i in range(0, min(len(wt2_all) - gp_mod.WT2_SEQ_LEN, gp_mod.WT2_MAX_CHUNKS * gp_mod.WT2_SEQ_LEN), gp_mod.WT2_SEQ_LEN)]
    wt2_bos = [[BOS_ID] + ch[:-1] for ch in wt2_raw]

    ans_arr = np.asarray([r["ans_tid"] for r in records], dtype=np.int64)
    cmp_arr = np.asarray([r["comp_tid"] for r in records], dtype=np.int64)
    mid_arr = np.asarray([r["mid_tid"] for r in records], dtype=np.int64)

    def _sum_st(t1_arr: np.ndarray) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for sn, idxs in slice_indices.items():
            ix = np.asarray(idxs, dtype=np.int64)
            st_ = t1_arr[ix]
            rec: dict[str, Any] = {
                "acc": round(float((st_ == ans_arr[ix]).mean()), 5),
                "said_comp": round(float((st_ == cmp_arr[ix]).mean()), 5),
                "said_other": round(float(((st_ != ans_arr[ix]) & (st_ != cmp_arr[ix])).mean()), 5),
            }
            if records[idxs[0]]["is_digit"]:
                rec["non_digit"] = round(float(np.mean([int(t) not in d10_set for t in st_])), 5)
            if mid_arr[ix][0] >= 0:
                rec["said_mid"] = round(float((st_ == mid_arr[ix]).mean()), 5)
            out[sn] = rec
        for dt in ("s2a", "s3a", "lk2_fresh", "lk3_fresh"):
            ks = [k for k in slice_indices if k.startswith(f"{dt}:")]
            out[f"{dt}:all_1280"] = {k: round(float(np.mean([out[c][k] for c in ks])), 5) for k in ("acc", "said_comp", "said_other")}
        return out

    def _sum_free(replies: list[str]) -> tuple[dict[str, Any], str]:
        hr = hashlib.sha256()
        for rp in replies:
            hr.update(rp.encode("utf-8", errors="replace") + b"\x00")
        out: dict[str, Any] = {}
        for sn, idxs in slice_indices.items():
            n = len(idxs)
            is_d = records[idxs[0]]["is_digit"]
            ca = cc = cm = cn_ = 0
            for i in idxs:
                rr = records[i]
                tg = g1_mod.score_free_digit(replies[i], rr["ans_str"], rr["comp_str"], rr["mid_str"]) if is_d else g1_mod.score_free_word(replies[i], rr["ans_str"], rr["comp_str"], rr["classes_str"])
                if tg == "ans":
                    ca += 1
                elif tg == "comp":
                    cc += 1
                elif tg == "mid":
                    cm += 1
                elif tg in ("no_number", "no_match"):
                    cn_ += 1
            rec = {"acc": round(ca / n, 5), "said_comp": round(cc / n, 5), "said_other": round((n - ca - cc) / n, 5), "no_parse_rate": round(cn_ / n, 5)}
            if records[idxs[0]]["mid_str"] is not None:
                rec["said_mid"] = round(cm / n, 5)
            out[sn] = rec
        for dt in ("s2a", "s3a", "lk2_fresh", "lk3_fresh"):
            ks = [k for k in slice_indices if k.startswith(f"{dt}:")]
            out[f"{dt}:all_1280"] = {k: round(float(np.mean([out[c][k] for c in ks])), 5) for k in ("acc", "said_comp", "said_other", "no_parse_rate")}
        return out, hr.hexdigest()

    print(f"[MODEL] Loading SINGLE GPU model google/gemma-4-E2B-it@{REV_E2B_IT[:12]}...", flush=True)
    model, lm, _layers, _norm, lm_head, softcap = gc_mod.load_base_model(snap_it, "gemma4")
    for p in model.parameters():
        p.requires_grad_(False)
    model.eval()
    gp_mod.set_gemma_attn_impl(model, "sdpa")
    dev = lm_head.weight.device
    W_lm = lm_head.weight.detach()
    assert softcap is not None and abs(float(softcap) - 30.0) < 1e-6

    with torch.inference_mode():
        tb, tab = gp_mod.make_padded_batch(pri_ids[:4], PAD_ID, dev)
        h_a = lm(input_ids=tb, attention_mask=tab, use_cache=False).last_hidden_state
        h_b = lm(input_ids=tb, attention_mask=tab, use_cache=False).last_hidden_state
        startup_diff = float((h_a - h_b).abs().max().item())
        assert startup_diff == 0.0
        del tb, tab, h_a, h_b

    orig_snap = old_s2.snapshot_q_weights_any_hd(lm, v0935.ALL_TOUCHED_LAYERS)

    # 1. Pre-generate & check LOOP_2TURN scope teacher BEFORE any training!
    teacher_probs_10, t_meta = cache_loop2turn_scope_teacher(
        model, lm, W_lm, softcap, gtok, mix["broad_items"], scope_indices, d10_tids, out_dir / "loop2turn_scope_teacher_probs_10.pt", dev
    )
    old_s2.atomic_write_json(out_dir / "loop2turn_scope_teacher_meta.json", t_meta)
    if t_meta["teacher_build_fault"]:
        print(f"[STOP] TEACHER_BUILD_FAULT: {t_meta['teacher_build_fault_reasons']}", flush=True)
        fault_rep = {"status": "TEACHER_BUILD_FAULT", "teacher_meta": t_meta, "zero_text_stored": True, "script_sha256": old_s2.sha256_file(Path(__file__).resolve())}
        old_s2.atomic_write_json(report_path, fault_rep)
        return

    # 2. Reuse verified Step 2 chat_alone cache & check exact chat50 SHA parity
    chat_rec = json.loads((default_step2_dir() / "eval_chat_alone.json").read_text(encoding="utf-8"))
    t1_p0 = np.load(default_step2_dir() / "preds_chat_alone_pri.npy")
    cc_0, ref_chat_cache = g2s1_mod.eval_chat_cost_50(model, lm, W_lm, softcap, gtok, chat50_ids, dev, None)
    assert cc_0["replies_sha256"] == chat_rec["chat_cost_50"]["replies_sha256"]
    _, base_cls_map = v0935.summarize_g1h_for_preds(t1_p0, slice_indices, aux["g1h_metas"], gtok, None)
    u_wt2_bos = float(chat_rec["wt2_bos_nll"])
    u_wt2_raw = float(chat_rec["wt2_raw_nll"])
    dev_ref_raw = old_s2.build_local_dev_ref_cache(lm, W_lm, softcap, kl_dv_raw, PAD_ID, dev, batch_size=4)
    dev_ref_tpl = old_s2.build_local_dev_ref_cache(lm, W_lm, softcap, kl_dv_tpl, PAD_ID, dev, batch_size=4)

    def _eval_e2() -> dict[str, Any]:
        e2_out: dict[str, Any] = {}
        for ek, ed in aux["e2_cells"].items():
            at = np.asarray(ed["ans_tids"], dtype=np.int64)
            ct = np.asarray(ed["comp_tids"], dtype=np.int64)
            e2_out[ek] = {}
            for fm, ik in (("primary", "ids_pri"), ("raw", "ids_raw"), ("q_near", "ids_q_near")):
                t1, _ = gp_mod.eval_fp32_readout_batched(lm, W_lm, softcap, ed[ik], PAD_ID, d10_tids, batch_size=32)
                e2_out[ek][fm] = {"acc": round(float((t1 == at).mean()), 5), "said_comp": round(float((t1 == ct).mean()), 5), "non_digit": round(float(np.mean([int(x) not in d10_set for x in t1])), 5)}
        return e2_out

    # 3. Train & evaluate LOOP_DISTILL + CTRL_LOOP_DISTILL (6 deltas, ZERO answer key!)
    jobs = [(gn, s) for gn in ("LOOP_DISTILL", "CTRL_LOOP_DISTILL") for s in v0935.SEEDS_3]
    out_recs: dict[str, list[dict[str, Any]]] = {"LOOP_DISTILL": [], "CTRL_LOOP_DISTILL": []}
    for ji, (gn, s) in enumerate(jobs, 1):
        heads = PARTC_GROUPS[gn]
        an = f"{gn}_s{s}"
        dp = out_dir / f"delta_{an}.pt"
        ep = out_dir / f"eval_{an}.json"
        pp = out_dir / f"preds_{an}_pri.npy"

        if dp.exists():
            dsha = old_s2.sha256_file(dp)
            pay = torch.load(dp, map_location="cpu", weights_only=True)
            tmeta = json.loads(str(pay["meta_json"]))
            print(f"[TRAIN SKIP {ji}/6] {an}: cached (sha={dsha[:12]} L2={tmeta['delta_l2']:.4f})", flush=True)
        else:
            print(f"[TRAIN {ji}/6] {an} heads={[f'L{l}H{h}' for l,h in heads]} (1000 scope LOOP_2TURN KL + 8600 old full-vocab KL)...", flush=True)
            tmeta = v0935.train_one_delta(
                an,
                gn,
                s,
                heads,
                "consolidate_soft_kl",
                stu_ids,
                None,  # HARD INVARIANT: ZERO ANSWER KEY!
                twin_row_for_idx,
                teacher_probs_10,
                d10_tids,
                kl_tr_seqs,
                lm,
                W_lm,
                softcap,
                orig_snap,
                dp,
                v0935.SEED_TRAIN_BASE_BROAD + s,
                gp_mod.LAMBDA_KL,
                dev,
            )
            dsha = old_s2.sha256_file(dp)
            print(f"  [SAVED] {dp.name} sha={dsha[:12]} L2={tmeta['delta_l2']:.4f} new_seen={tmeta['n_new_behaviour_passes']} ({tmeta['elapsed_train_sec']:.1f}s)", flush=True)

        loaded = False
        if ep.exists() and pp.exists():
            ec = json.loads(ep.read_text(encoding="utf-8"))
            if ec.get("schema_version") == EVAL_SCHEMA_VERSION and ec.get("delta_sha256") == dsha:
                out_recs[gn].append(ec)
                loaded = True
                print(f"[EVAL SKIP {ji}/6] {an}: cached", flush=True)

        if not loaded:
            te = time.time()
            ai = old_s2.apply_gemma_delta_any_hd(lm, orig_snap, dp)
            iv = old_s2.verify_untargeted_rows_exact_any_hd(lm, orig_snap, list(heads))
            assert iv["untargeted_q_o_and_donor_k_exact_match"] is True, iv
            t1_p, _ = gp_mod.eval_fp32_readout_batched(lm, W_lm, softcap, pri_ids, PAD_ID, all_cls, batch_size=32)
            sc_p = _sum_st(t1_p)
            t1_r, _ = gp_mod.eval_fp32_readout_batched(lm, W_lm, softcap, raw_ids, PAD_ID, all_cls, batch_size=32)
            sc_r = _sum_st(t1_r)
            t1_q, _ = gp_mod.eval_fp32_readout_batched(lm, W_lm, softcap, qn_ids, PAD_ID, all_cls, batch_size=32)
            sc_q = _sum_st(t1_q)
            rep_f = g1_mod.batch_greedy_generate_gemma(model, gtok, fre_ids, max_new_tokens=16, batch_size=64, device=dev)
            sc_f, fre_sha = _sum_free(rep_f)
            del rep_f
            e2_r = _eval_e2()
            w_raw = float(gp_mod.eval_wt2_nll_gemma(lm, W_lm, softcap, wt2_raw, 64))
            w_bos = float(gp_mod.eval_wt2_nll_gemma(lm, W_lm, softcap, wt2_bos, 64))
            dk_r = old_s2.eval_dev_kl_gemma(lm, W_lm, softcap, dev_ref_raw, dev)
            dk_t = old_s2.eval_dev_kl_gemma(lm, W_lm, softcap, dev_ref_tpl, dev)
            cc_r, _ = g2s1_mod.eval_chat_cost_50(model, lm, W_lm, softcap, gtok, chat50_ids, dev, ref_chat_cache)
            g1h_r, _ = v0935.summarize_g1h_for_preds(t1_p, slice_indices, aux["g1h_metas"], gtok, base_cls_map)
            old_s2.restore_q_weights_any_hd(lm, orig_snap)

            tmp_p = out_dir / f"preds_{an}_pri.tmp.npy"
            np.save(tmp_p, t1_p.astype(np.uint32))
            os.replace(tmp_p, pp)
            rec = {
                "schema_version": EVAL_SCHEMA_VERSION,
                "arm": an,
                "group": gn,
                "seed": s,
                "heads": [f"L{l}H{h}" for l, h in heads],
                "delta_l2": tmeta["delta_l2"],
                "delta_sha256": dsha,
                "train_meta": tmeta,
                "apply_info": ai,
                "invariance": iv,
                "wt2_bos_nll": round(w_bos, 6),
                "d_wt2_bos_nll": round(w_bos - u_wt2_bos, 6),
                "wt2_raw_nll": round(w_raw, 6),
                "d_wt2_raw_nll": round(w_raw - u_wt2_raw, 6),
                "dev_kl_raw_bos": round(dk_r, 6),
                "dev_kl_template": round(dk_t, 6),
                "chat_cost_50": cc_r,
                "free_replies_sha256": fre_sha,
                "e2_tables": e2_r,
                "g1h_primary": g1h_r,
                "forms": {"primary": sc_p, "raw": sc_r, "free": sc_f, "q_near": sc_q},
                "elapsed_eval_sec": round(time.time() - te, 2),
            }
            old_s2.atomic_write_json(ep, rec)
            out_recs[gn].append(rec)
            ap = v0935.compute_aggregates(sc_p)
            print(
                f"  [EVAL {ji}/6 OK] {an}: PRI W8={ap['WEAK_8']:.4f} W6={ap['WEAK_6']:.4f} "
                f"sV1={sc_p['scope_V1:py_nocmt']['acc']:.3f} sV2={sc_p['scope_V2:py_nocmt']['acc']:.3f} "
                f"kv={sc_p['s3a:kv_log_not_recent']['acc']:.3f} acA={sc_p['c2:alias_chain:A']['acc']:.3f} "
                f"acB={sc_p['c2:alias_chain:B']['acc']:.3f} | dWT2_bos={rec['d_wt2_bos_nll']:+.5f} "
                f"c50_id={cc_r['frac_identical_text']:.2f} ({rec['elapsed_eval_sec']:.1f}s)",
                flush=True,
            )

    rep = build_partc_report(
        chat_rec,
        out_recs["LOOP_DISTILL"],
        out_recs["CTRL_LOOP_DISTILL"],
        t_meta,
        step2_rep,
        stu_sha,
        s0c_sha,
        s2_sha,
        startup_diff,
        time.time() - t_all,
    )
    old_s2.atomic_write_json(report_path, rep)
    rsha = old_s2.sha256_file(report_path)
    print(f"\n[HEADLINE PART C] W8={rep['verdict_weak_8']['rep_mean']:.5f}({rep['verdict_weak_8']['label']}) W6={rep['verdict_weak_6']['rep_mean']:.5f}({rep['verdict_weak_6']['label']}) FIXES_SCOPE={rep['loop_distill_fixes_scope_reading']['LOOP_DISTILL_FIXES_SCOPE']} ac_bars={rep['vs_committed_narrow_alias_chain_bars']}", flush=True)
    print(f"[DONE] Saved {report_path} ({report_path.stat().st_size} B, SHA={rsha}) in {rep['elapsed_sec']:.1f}s", flush=True)


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("self_test", "run"), default="self_test")
    ap.add_argument("--out-dir", default=str(default_out_dir()))
    ap.add_argument("--report-path", default=str(default_report_path()))
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    if args.mode == "self_test":
        mode_self_test()
    else:
        mode_run(args)


if __name__ == "__main__":
    main()
