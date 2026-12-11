#!/usr/bin/env python3
"""NO_SCOPE causal ablation arm (+ matched CTRL_NO_SCOPE, 6 deltas).

Implements AUTHOR'S NOTE (2026-12-07 15:34 PT) Sec 2(c) + (16:13 PT) Sec 4(a):
  - Exact unprotected NARROW recipe (c67f00ed, 500 steps, 8,000 items, ce_hard,
    LAMBDA_KL=1.0, seeds 101/102/103, rng_seed=20261441..20261443) via
    v0935.train_one_delta verbatim.
  - Removes ALL 2,000 scope items (scope_V1_A/B, scope_V2_A/B) from c67f00ed,
    keeping the exact 6,000 non-scope items (2,000 lk2, 2,000 lk3, 2,000 cinc)
    and replacing the 2,000 removed slots proportionally with fresh, disjoint
    items from the exact same three generators (0 overlap with eval, excl_p1,
    c67f00ed, BROAD_9600, or Test B X_struct):
      * lk2: 80 x 8 = 640 (seed 20262611) -> 2,640 total (33.0%)
      * lk3: 80 x 8 = 640 (seed 20262612) -> 2,640 total (33.0%)
      * cinc: 360 x 2 = 720 (A3 & B, seed 20262613) -> 2,720 total (34.0%)
      * Stratified 50/50 primary/raw mask on replacements (seed 20262614) -> 4,000/4,000.
  - alias_chain and func_arg_binding remain strictly held out.
  - Groups (6 deltas total):
      * NO_SCOPE      : CHAT_OWN      (L29H1, L27H7, L29H5)
      * CTRL_NO_SCOPE : CTRL_CHAT_OWN (L24H0, L27H0, L29H6)
  - Full Step 2 evaluation (sdpa bf16 weights + exact fp32 readout softcap=30.0):
    all 4 prompt forms, dWT2 with & without BOS, chat50 ident & KL, E2, G1(h),
    7-class alias_chain:A/B & 3-class func_arg_binding:A/B breakdowns, AND
    eager-mode original-order alias_chain:A/B line-1 delta_alpha (all 6 seeds).
  - Reading (15:34 PT Sec 2(c)):
      SCOPE_CAUSES iff NO_SCOPE 3-seed mean drops (vs untouched, primary) are ALL < half
      of committed NARROW (93b4b8b):
        alias_chain:A      drop < 0.228125 (0.5 * 0.45625)
        func_arg_binding:A drop < 0.050000 (0.5 * 0.10000)
        func_arg_binding:B drop < 0.225000 (0.5 * 0.45000)
      else SCOPE_NOT_SOLE_CAUSE.
    (Triggers conditional SCOPE_SHUFFLED per 16:13 PT Sec 4(d) iff SCOPE_CAUSES.)

Exploratory open-book scores only (0 paper/ diffs; zero raw prompt/reply text stored).
"""

from __future__ import annotations

import argparse
import gc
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
import run_exploratory_gemma4_e2b_it_alias_line_swap_cuda as sw_mod  # noqa: E402
import run_exploratory_gemma4_e2b_it_g1_find_cuda as g1_mod  # noqa: E402
import run_exploratory_gemma4_e2b_it_g2_step1_stack_cuda as g2s1_mod  # noqa: E402
import run_exploratory_gemma4_e2b_it_g2_step2_train_cuda as old_s2  # noqa: E402
import run_exploratory_gemma4_e2b_it_g2_step2_v0935_cuda as v0935  # noqa: E402
import run_exploratory_gemma4_e2b_it_step0b_and_m2b_qnear_cuda as s0b_mod  # noqa: E402
import run_exploratory_gemma4_e2b_it_step4_m4_testa_cuda as s4_mod  # noqa: E402
import run_exploratory_gemma4_e2b_repair_pilot_cuda as gp_mod  # noqa: E402

REV_E2B_IT = g1_mod.REV_E2B_IT
PAD_ID = g1_mod.PAD_ID
BOS_ID = g1_mod.BOS_ID
EVAL_SCHEMA_VERSION = "gemma4_e2b_it_noscope_v1"

# Fresh disjoint seeds strictly above Test C self_test (20262605)
SEED_NS_LK2 = 20262611
SEED_NS_LK3 = 20262612
SEED_NS_CINC = 20262613
SEED_NS_MASK = 20262614

REPL_LK2_PER_CELL = 80    # x 8 = 640
REPL_LK3_PER_CELL = 80    # x 8 = 640
REPL_CINC_PER_FORM = 360  # x 2 = 720  (640 + 640 + 720 = 2,000 exact)

SCOPE_FTAGS = frozenset({"scope_V1_A", "scope_V1_B", "scope_V2_A", "scope_V2_B"})

EXPECTED_STEP2_SHA = "6612d13fb86b9ba948a580fc04bd5d638ff871f401a3bfab3b60aabf6a90c753"
EXPECTED_PARTC_SHA = "68e749ea7a006227074808a0d3e8479c70258e6b450bfcfc861a956488b757cb"
EXPECTED_TESTC_SHA = "035559f2b4b9365f2c941984f0a90b9a97392723f1cf69355424c721b7cc8c44"

NOSCOPE_GROUPS: dict[str, tuple[tuple[int, int], ...]] = {
    "NO_SCOPE": v0935.CHAT_OWN,
    "CTRL_NO_SCOPE": v0935.CTRL_CHAT_OWN,
}

WORDING_LOCK_1613_ALIAS = (
    "Untouched Gemma-4-E2B-it scores 0.00 on both alias_chain forms when b's line moves after a's; "
    "never describe as general or order-invariant chaining."
)


def default_out_dir() -> Path:
    return Path.home() / "systemone/saved_livesync_ckpts/gemma4_e2b_it_noscope"


def default_v4_dir() -> Path:
    return SCRIPT_DIR.parent / "v4_reasoning_unlock"


def default_report_path() -> Path:
    return default_v4_dir() / "exploratory_gemma4_e2b_it_noscope_report.json"


def build_noscope_8000_mix(
    gtok: Any,
    mix_v0935: dict[str, Any],
    eval_raw_prompts: list[str],
    extra_excl_prompts: set[str] | None = None,
) -> dict[str, Any]:
    """Keep 6,000 non-scope c67f00ed items + add 2,000 fresh disjoint lk2/lk3/cinc items."""
    excl_p1, _ = v0935.sr1_mod.collect_all_eval_prompts()
    nc_items = mix_v0935["nc_items"]
    nc_is_pri = mix_v0935["nc_is_pri"]
    nc_ids = mix_v0935["nc_ids"]
    nc_ans = mix_v0935["nc_ans"]
    d10_tids = [int(x) for x in mix_v0935["d10_tids"]]
    d10_map = {str(d): d10_tids[d] for d in range(10)}

    kept_items: list[dict[str, Any]] = []
    kept_is_pri: list[bool] = []
    kept_ids: list[list[int]] = []
    kept_ans: list[int] = []
    n_removed = 0
    for it, isp, ids, ans in zip(nc_items, nc_is_pri, nc_ids, nc_ans):
        if str(it["family_tag"]) in SCOPE_FTAGS:
            n_removed += 1
            continue
        kept_items.append(it)
        kept_is_pri.append(bool(isp))
        kept_ids.append(ids)
        kept_ans.append(int(ans))
    assert n_removed == 2000 and len(kept_items) == 6000, (n_removed, len(kept_items))
    assert sum(kept_is_pri) == 3000, f"Kept primary count != 3000: {sum(kept_is_pri)}"

    # Verify encoder parity between g1_mod.encode_primary/encode_raw and kept nc_ids on sample
    for idx in (0, 1, 2, 1000, 3000, 5999):
        exp_id = (
            g1_mod.encode_primary(gtok, str(kept_items[idx]["prompt"]))
            if kept_is_pri[idx]
            else g1_mod.encode_raw(gtok, str(kept_items[idx]["prompt"]))
        )
        assert kept_ids[idx] == exp_id, f"Encoder mismatch at kept[{idx}]"

    # Build strict exclusion set (eval + excl_p1 + c67f00ed + BROAD_9600 + optional extra)
    broad_prompts = {str(x["prompt"]) for x in mix_v0935["broad_items"]}
    base_excl = set(excl_p1) | set(eval_raw_prompts) | broad_prompts | {str(x["prompt"]) for x in nc_items}
    if extra_excl_prompts:
        base_excl |= extra_excl_prompts
    seen = set(base_excl)

    def _sample_lk(raw: list[dict[str, Any]], tag: str, k_need: int) -> list[dict[str, Any]]:
        cnt: Counter[tuple[str, bool]] = Counter()
        out_l: list[dict[str, Any]] = []
        for it in raw:
            key = (str(it["layout"]), bool(it["is_recent"]))
            p = str(it["prompt"])
            if cnt[key] >= k_need or p in seen:
                continue
            seen.add(p)
            cnt[key] += 1
            ans_s = str(it["ans_val"])
            assert ans_s in d10_map, ans_s
            out_l.append({
                "source": "noscope_repl",
                "family_tag": f"{tag}_{it['layout']}_{'r' if it['is_recent'] else 'nr'}",
                "group_tag": tag,
                "prompt": p,
                "ans_str": ans_s,
                "ans_tid": d10_map[ans_s],
            })
        assert len(out_l) == 8 * k_need, (tag, len(out_l), dict(cnt))
        return out_l

    lk2_raw = v0935.sr1_mod.rt_mod.base_mod.generate_lookup_dataset(
        seed=SEED_NS_LK2, n_per_cell=REPL_LK2_PER_CELL + 40
    )
    lk3_raw = v0935.sr1_mod.gc_mod.pa_mod.generate_three_assign_dataset(
        seed=SEED_NS_LK3, n_per_cell=REPL_LK3_PER_CELL + 40
    )
    repl_lk2 = _sample_lk(lk2_raw, "lk2", REPL_LK2_PER_CELL)
    repl_lk3 = _sample_lk(lk3_raw, "lk3", REPL_LK3_PER_CELL)

    ci_raw = v0935.sr1_mod.generate_compute_inc_only(
        seed=SEED_NS_CINC, n_per_form=REPL_CINC_PER_FORM, exclude_prompts=seen
    )
    repl_ci: list[dict[str, Any]] = []
    for fm in ("A3", "B"):
        for it in ci_raw[fm]:
            p = str(it["prompt"])
            assert p not in seen
            seen.add(p)
            ans_s = str(it["ans_str"])
            assert ans_s in d10_map, ans_s
            repl_ci.append({
                "source": "noscope_repl",
                "family_tag": f"cinc_{fm}",
                "group_tag": f"cinc_{fm}",
                "prompt": p,
                "ans_str": ans_s,
                "ans_tid": d10_map[ans_s],
            })
    assert len(repl_ci) == 2 * REPL_CINC_PER_FORM

    repl_items = repl_lk2 + repl_lk3 + repl_ci
    assert len(repl_items) == 2000
    repl_prompts = [it["prompt"] for it in repl_items]
    assert len(set(repl_prompts)) == 2000
    assert len(set(repl_prompts) & base_excl) == 0, "Overlap with excluded pool!"

    # Stratified 50/50 primary/raw mask on replacements
    repl_is_pri = [bool(x) for x in old_s2.build_stratified_5050_mask([it["family_tag"] for it in repl_items], SEED_NS_MASK)]
    assert sum(repl_is_pri) == 1000, sum(repl_is_pri)
    repl_ids = [
        g1_mod.encode_primary(gtok, it["prompt"]) if isp else g1_mod.encode_raw(gtok, it["prompt"])
        for it, isp in zip(repl_items, repl_is_pri)
    ]
    repl_ans = [int(it["ans_tid"]) for it in repl_items]

    all_items = kept_items + repl_items
    all_is_pri = kept_is_pri + repl_is_pri
    all_ids = kept_ids + repl_ids
    all_ans = kept_ans + repl_ans
    assert len(all_items) == 8000 and sum(all_is_pri) == 4000
    all_ftags = Counter(str(it["family_tag"]) for it in all_items)
    assert not any("scope" in k for k in all_ftags), dict(all_ftags)
    assert not any("alias_chain" in k or "func_arg_binding" in k for k in all_ftags)
    assert not any("def " in str(it["prompt"]) for it in all_items), "Scope/function def leaked into NO_SCOPE!"

    all_prompts = [str(it["prompt"]) for it in all_items]
    assert len(set(all_prompts) & set(eval_raw_prompts)) == 0
    assert len(set(all_prompts) & set(excl_p1)) == 0

    meta = {
        "n_total": 8000,
        "n_kept_c67f00ed": 6000,
        "n_removed_scope": 2000,
        "n_repl_total": 2000,
        "n_primary": int(sum(all_is_pri)),
        "n_raw": 8000 - int(sum(all_is_pri)),
        "seeds": {"lk2": SEED_NS_LK2, "lk3": SEED_NS_LK3, "cinc": SEED_NS_CINC, "mask": SEED_NS_MASK},
        "repl_counts_by_ftag": dict(sorted(Counter(it["family_tag"] for it in repl_items).items())),
        "total_counts_by_ftag": dict(sorted(all_ftags.items())),
        "group_shares_pct": {
            "lk2": round(100.0 * sum(v for k, v in all_ftags.items() if k.startswith("lk2_")) / 8000.0, 2),
            "lk3": round(100.0 * sum(v for k, v in all_ftags.items() if k.startswith("lk3_")) / 8000.0, 2),
            "cinc": round(100.0 * sum(v for k, v in all_ftags.items() if k.startswith("cinc_")) / 8000.0, 2),
            "scope": 0.0,
        },
        "n_overlaps_eval_and_excl": 0,
        "repl_prompts_sha256": v0935.sha256_str_list(repl_prompts),
        "all_prompts_sha256": v0935.sha256_str_list(all_prompts),
        "all_ids_sha256": v0935.sha256_id_lists(all_ids),
    }
    return {
        "ids": all_ids,
        "ans": all_ans,
        "is_pri": all_is_pri,
        "meta": meta,
        "sample_prompts_for_leak": all_prompts[:5] + repl_prompts[:5],
    }


def classify_scope_causes(
    ns_acA_drop: float,
    ns_fabA_drop: float,
    ns_fabB_drop: float,
    ns_acB_drop: float,
    nar_acA_drop: float,
    nar_fabA_drop: float,
    nar_fabB_drop: float,
    nar_acB_drop: float,
) -> dict[str, Any]:
    """Pre-registered reading rule per 15:34 PT Sec 2(c)."""
    ok_acA = ns_acA_drop < 0.5 * nar_acA_drop - 1e-12
    ok_fabA = ns_fabA_drop < 0.5 * nar_fabA_drop - 1e-12
    ok_fabB = ns_fabB_drop < 0.5 * nar_fabB_drop - 1e-12
    ok_acB = ns_acB_drop < 0.5 * nar_acB_drop - 1e-12
    verdict = "SCOPE_CAUSES" if (ok_acA and ok_fabA and ok_fabB) else "SCOPE_NOT_SOLE_CAUSE"
    return {
        "verdict": verdict,
        "scope_shuffled_triggered_1613pt": bool(verdict == "SCOPE_CAUSES"),
        "referee_pred_1534_SCOPE_CAUSES_matched": bool(verdict == "SCOPE_CAUSES"),
        "required_3_checks": {
            "c2:alias_chain:A": {"noscope_drop": round(ns_acA_drop, 5), "narrow_drop": round(nar_acA_drop, 5), "half_bar": round(0.5 * nar_acA_drop, 6), "below_half": ok_acA},
            "c2:func_arg_binding:A": {"noscope_drop": round(ns_fabA_drop, 5), "narrow_drop": round(nar_fabA_drop, 5), "half_bar": round(0.5 * nar_fabA_drop, 6), "below_half": ok_fabA},
            "c2:func_arg_binding:B": {"noscope_drop": round(ns_fabB_drop, 5), "narrow_drop": round(nar_fabB_drop, 5), "half_bar": round(0.5 * nar_fabB_drop, 6), "below_half": ok_fabB},
        },
        "companion_alias_chain_B": {
            "noscope_drop": round(ns_acB_drop, 5),
            "narrow_drop": round(nar_acB_drop, 5),
            "half_bar": round(0.5 * nar_acB_drop, 6),
            "below_half": ok_acB,
        },
    }


def summarize_group_recs(
    heads: tuple[tuple[int, int], ...],
    recs: list[dict[str, Any]],
    unt_aggs: dict[str, dict[str, float]],
    unt_wt2_bos: float,
    unt_wt2_raw: float,
) -> dict[str, Any]:
    assert len(recs) == 3
    aggs_by_form: dict[str, Any] = {}
    for fm in ("primary", "q_near", "raw", "free"):
        s_a = [v0935.compute_aggregates(r["forms"][fm]) for r in recs]
        aggs_by_form[fm] = {}
        for k in s_a[0]:
            vals = [round(float(sa[k]), 6) for sa in s_a]
            m = float(np.mean(vals))
            aggs_by_form[fm][k] = {
                "base": round(float(unt_aggs[fm][k]), 6),
                "seeds": vals,
                "mean": round(m, 6),
                "std": round(float(np.std(vals, ddof=1)), 6),
                "gain_vs_chat_alone": round(m - float(unt_aggs[fm][k]), 6),
            }

    def _cm(fm: str) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for cn in recs[0]["forms"][fm]:
            vs = [round(float(r["forms"][fm][cn]["acc"]), 5) for r in recs]
            out[cn] = {"seeds": vs, "mean": round(float(np.mean(vs)), 5), "std": round(float(np.std(vs, ddof=1)), 5)}
        return out

    d_bos = [round(float(r["d_wt2_bos_nll"]), 6) for r in recs]
    d_raw = [round(float(r["d_wt2_raw_nll"]), 6) for r in recs]
    c50_id = [round(float(r["chat_cost_50"]["frac_identical_text"]), 5) for r in recs]
    c50_kl = [float(r["chat_cost_50"]["mean_kl_first32_full_vocab"]) for r in recs]
    c50_t32 = [float(r["chat_cost_50"]["mean_kl_first32_top32"]) for r in recs]
    l2s = [round(float(r["delta_l2"]), 5) for r in recs]

    e2_pool: dict[str, Any] = {}
    for ek in recs[0]["e2_tables"]:
        e2_pool[ek] = {
            fm: {
                "seeds": [round(float(r["e2_tables"][ek][fm]["acc"]), 5) for r in recs],
                "mean": round(float(np.mean([float(r["e2_tables"][ek][fm]["acc"]) for r in recs])), 5),
            }
            for fm in ("primary", "raw", "q_near")
        }

    g1h_pool: dict[str, Any] = {}
    for sn in v0935.G1H_AUDIT_CELLS:
        b_to: Counter[str] = Counter()
        f_fr: Counter[str] = Counter()
        for r in recs:
            b_to.update(r["g1h_primary"][sn]["vs_chat_alone"]["broken_added_error_classes"])
            f_fr.update(r["g1h_primary"][sn]["vs_chat_alone"]["fixed_removed_error_classes"])
        g1h_pool[sn] = {
            "pooled_480": {
                k: sum(int(r["g1h_primary"][sn]["vs_chat_alone"][k]) for r in recs)
                for k in ("kept_right", "broken", "fixed", "still_wrong")
            },
            "broken_added_error_classes": dict(b_to),
            "fixed_removed_error_classes": dict(f_fr),
        }

    return {
        "heads": [f"L{l}H{h}" for l, h in heads],
        "n_params": v0935.head_param_count_gemma(heads),
        "mix": "NO_SCOPE_8000 (6000 non-scope c67f00ed + 2000 fresh lk2/lk3/cinc)",
        "objective": "ce_hard",
        "lambda_kl": gp_mod.LAMBDA_KL,
        "used_answer_key": True,
        "delta_l2_seeds": l2s,
        "delta_l2_mean": round(float(np.mean(l2s)), 5),
        "delta_sha256s": {f"s{r['seed']}": r["delta_sha256"] for r in recs},
        "dWT2_with_BOS": {"base": round(unt_wt2_bos, 6), "seeds": d_bos, "mean": round(float(np.mean(d_bos)), 6), "std": round(float(np.std(d_bos, ddof=1)), 6)},
        "dWT2_without_BOS_companion": {"base": round(unt_wt2_raw, 6), "seeds": d_raw, "mean": round(float(np.mean(d_raw)), 6), "std": round(float(np.std(d_raw, ddof=1)), 6)},
        "dev_kl_raw_bos_mean": round(float(np.mean([float(r["dev_kl_raw_bos"]) for r in recs])), 6),
        "dev_kl_template_mean": round(float(np.mean([float(r["dev_kl_template"]) for r in recs])), 6),
        "chat_cost_50_mean": {
            "frac_identical_text_mean": round(float(np.mean(c50_id)), 5),
            "frac_identical_text_seeds": c50_id,
            "mean_kl_first32_full_vocab_mean": round(float(np.mean(c50_kl)), 6),
            "mean_kl_first32_full_vocab_seeds": [round(x, 6) for x in c50_kl],
            "mean_kl_first32_top32_mean": round(float(np.mean(c50_t32)), 6),
        },
        "aggregates_by_form": aggs_by_form,
        "e2_tables_no_bar": e2_pool,
        "g1h_transitions_primary": g1h_pool,
        "cell_means_primary": _cm("primary"),
        "cell_means_q_near": _cm("q_near"),
    }


def build_noscope_report(
    chat_rec: dict[str, Any],
    arm_recs: list[dict[str, Any]],
    ctrl_recs: list[dict[str, Any]],
    step2_rep: dict[str, Any],
    partc_rep: dict[str, Any],
    testc_rep: dict[str, Any],
    mix_meta: dict[str, Any],
    heldout_bd: dict[str, Any],
    eval_ac_line_da: dict[str, Any],
    elapsed_sec: float,
    resid_vram_mb: float,
    script_sha: str,
) -> dict[str, Any]:
    unt_pri = chat_rec["forms"]["primary"]
    unt_wt2_bos = float(chat_rec["wt2_bos_nll"])
    unt_wt2_raw = float(chat_rec["wt2_raw_nll"])
    unt_aggs = {fm: v0935.compute_aggregates(chat_rec["forms"][fm]) for fm in ("primary", "q_near", "raw", "free")}

    gs_arm = summarize_group_recs(NOSCOPE_GROUPS["NO_SCOPE"], arm_recs, unt_aggs, unt_wt2_bos, unt_wt2_raw)
    gs_ctrl = summarize_group_recs(NOSCOPE_GROUPS["CTRL_NO_SCOPE"], ctrl_recs, unt_aggs, unt_wt2_bos, unt_wt2_raw)

    cb_arm = v0935.evaluate_cost_bars(unt_pri, [r["forms"]["primary"] for r in arm_recs], [float(r["d_wt2_bos_nll"]) for r in arm_recs], unt_wt2_bos)
    cb_ctrl = v0935.evaluate_cost_bars(unt_pri, [r["forms"]["primary"] for r in ctrl_recs], [float(r["d_wt2_bos_nll"]) for r in ctrl_recs], unt_wt2_bos)

    w8 = v0935.classify_target_and_verdict(
        unt_aggs["primary"]["WEAK_8"],
        [v0935.compute_aggregates(r["forms"]["primary"])["WEAK_8"] for r in arm_recs],
        [v0935.compute_aggregates(r["forms"]["primary"])["WEAK_8"] for r in ctrl_recs],
        cb_arm["all_cost_bars_pass"], cb_arm["distinct_missed_labels"],
    )
    w6 = v0935.classify_target_and_verdict(
        unt_aggs["primary"]["WEAK_6"],
        [v0935.compute_aggregates(r["forms"]["primary"])["WEAK_6"] for r in arm_recs],
        [v0935.compute_aggregates(r["forms"]["primary"])["WEAK_6"] for r in ctrl_recs],
        cb_arm["all_cost_bars_pass"], cb_arm["distinct_missed_labels"],
    )

    nar_cm = step2_rep["group_summaries"]["NARROW"]["cell_means_primary"]
    def _d(cm: dict[str, Any], cn: str) -> float:
        return float(unt_pri[cn]["acc"]) - float(cm[cn]["mean"])

    scope_reading = classify_scope_causes(
        _d(gs_arm["cell_means_primary"], "c2:alias_chain:A"),
        _d(gs_arm["cell_means_primary"], "c2:func_arg_binding:A"),
        _d(gs_arm["cell_means_primary"], "c2:func_arg_binding:B"),
        _d(gs_arm["cell_means_primary"], "c2:alias_chain:B"),
        _d(nar_cm, "c2:alias_chain:A"),
        _d(nar_cm, "c2:func_arg_binding:A"),
        _d(nar_cm, "c2:func_arg_binding:B"),
        _d(nar_cm, "c2:alias_chain:B"),
    )
    ctrl_scope_reading = classify_scope_causes(
        _d(gs_ctrl["cell_means_primary"], "c2:alias_chain:A"),
        _d(gs_ctrl["cell_means_primary"], "c2:func_arg_binding:A"),
        _d(gs_ctrl["cell_means_primary"], "c2:func_arg_binding:B"),
        _d(gs_ctrl["cell_means_primary"], "c2:alias_chain:B"),
        _d(nar_cm, "c2:alias_chain:A"),
        _d(nar_cm, "c2:func_arg_binding:A"),
        _d(nar_cm, "c2:func_arg_binding:B"),
        _d(nar_cm, "c2:alias_chain:B"),
    )

    # Check WEAK-6 decomposition vs NARROW: scope cells vs kv_log cells
    w6_cells = ("scope_V1:py_nocmt", "scope_V2:py_nocmt", "scope_V2:py_cmt", "scope_V2:prose", "s3a:kv_log_not_recent", "s3a:kv_log_recent")
    w6_decomp = {
        cn: {
            "untouched": round(float(unt_pri[cn]["acc"]), 5),
            "NARROW_mean": round(float(nar_cm[cn]["mean"]), 5),
            "NO_SCOPE_mean": gs_arm["cell_means_primary"][cn]["mean"],
            "NO_SCOPE_minus_NARROW": round(float(gs_arm["cell_means_primary"][cn]["mean"]) - float(nar_cm[cn]["mean"]), 5),
            "CTRL_NO_SCOPE_mean": gs_ctrl["cell_means_primary"][cn]["mean"],
        }
        for cn in w6_cells
    }
    scope_loss = sum(w6_decomp[c]["NARROW_mean"] - w6_decomp[c]["NO_SCOPE_mean"] for c in w6_cells[:4]) / 6.0
    kv_loss = sum(w6_decomp[c]["NARROW_mean"] - w6_decomp[c]["NO_SCOPE_mean"] for c in w6_cells[4:]) / 6.0

    # Two-sided NO_SCOPE - CTRL_NO_SCOPE table
    ts_cells = list(w6_cells) + [
        "c2:alias_chain:A", "c2:alias_chain:B", "c2:func_arg_binding:A", "c2:func_arg_binding:B",
        "c2:list_indexing:A", "c2:list_indexing:B", "c2:pronoun_reference:B", "c2:var_shadowing:A", "c2:var_shadowing:B",
    ]
    two_sided = {
        cn: {
            "arm_mean": gs_arm["cell_means_primary"][cn]["mean"],
            "ctrl_mean": gs_ctrl["cell_means_primary"][cn]["mean"],
            "diff_arm_minus_ctrl": round(float(gs_arm["cell_means_primary"][cn]["mean"]) - float(gs_ctrl["cell_means_primary"][cn]["mean"]), 5),
            "per_seed_diff": [round(a - c, 5) for a, c in zip(gs_arm["cell_means_primary"][cn]["seeds"], gs_ctrl["cell_means_primary"][cn]["seeds"])],
        }
        for cn in ts_cells
    }
    for ak in ("WEAK_8", "WEAK_6"):
        two_sided[ak] = {
            "arm_mean": gs_arm["aggregates_by_form"]["primary"][ak]["mean"],
            "ctrl_mean": gs_ctrl["aggregates_by_form"]["primary"][ak]["mean"],
            "diff_arm_minus_ctrl": round(float(gs_arm["aggregates_by_form"]["primary"][ak]["mean"]) - float(gs_ctrl["aggregates_by_form"]["primary"][ak]["mean"]), 6),
        }
    two_sided["dWT2_with_BOS"] = {"arm_mean": gs_arm["dWT2_with_BOS"]["mean"], "ctrl_mean": gs_ctrl["dWT2_with_BOS"]["mean"], "diff_arm_minus_ctrl": round(gs_arm["dWT2_with_BOS"]["mean"] - gs_ctrl["dWT2_with_BOS"]["mean"], 6)}
    two_sided["dWT2_without_BOS"] = {"arm_mean": gs_arm["dWT2_without_BOS_companion"]["mean"], "ctrl_mean": gs_ctrl["dWT2_without_BOS_companion"]["mean"], "diff_arm_minus_ctrl": round(gs_arm["dWT2_without_BOS_companion"]["mean"] - gs_ctrl["dWT2_without_BOS_companion"]["mean"], 6)}
    two_sided["chat50_ident"] = {"arm_mean": gs_arm["chat_cost_50_mean"]["frac_identical_text_mean"], "ctrl_mean": gs_ctrl["chat_cost_50_mean"]["frac_identical_text_mean"], "diff_arm_minus_ctrl": round(gs_arm["chat_cost_50_mean"]["frac_identical_text_mean"] - gs_ctrl["chat_cost_50_mean"]["frac_identical_text_mean"], 5)}
    two_sided["chat50_kl_full"] = {"arm_mean": gs_arm["chat_cost_50_mean"]["mean_kl_first32_full_vocab_mean"], "ctrl_mean": gs_ctrl["chat_cost_50_mean"]["mean_kl_first32_full_vocab_mean"], "diff_arm_minus_ctrl": round(gs_arm["chat_cost_50_mean"]["mean_kl_first32_full_vocab_mean"] - gs_ctrl["chat_cost_50_mean"]["mean_kl_first32_full_vocab_mean"], 6)}

    def _row(lbl: str, gs: dict[str, Any], cb: dict[str, Any], v8: str) -> dict[str, Any]:
        return {
            "arm": lbl,
            "WEAK_8": gs["aggregates_by_form"]["primary"]["WEAK_8"]["mean"],
            "WEAK_6": gs["aggregates_by_form"]["primary"]["WEAK_6"]["mean"],
            "verdict_W8": v8,
            "scope_V1_py_nocmt": gs["cell_means_primary"]["scope_V1:py_nocmt"]["mean"],
            "scope_V2_py_nocmt": gs["cell_means_primary"]["scope_V2:py_nocmt"]["mean"],
            "kv_log_nr": gs["cell_means_primary"]["s3a:kv_log_not_recent"]["mean"],
            "alias_chain_A": gs["cell_means_primary"]["c2:alias_chain:A"]["mean"],
            "alias_chain_A_drop": round(_d(gs["cell_means_primary"], "c2:alias_chain:A"), 5),
            "alias_chain_B": gs["cell_means_primary"]["c2:alias_chain:B"]["mean"],
            "alias_chain_B_drop": round(_d(gs["cell_means_primary"], "c2:alias_chain:B"), 5),
            "func_arg_binding_A": gs["cell_means_primary"]["c2:func_arg_binding:A"]["mean"],
            "func_arg_binding_B": gs["cell_means_primary"]["c2:func_arg_binding:B"]["mean"],
            "dWT2_with_BOS": gs["dWT2_with_BOS"]["mean"],
            "dWT2_without_BOS": gs["dWT2_without_BOS_companion"]["mean"],
            "chat50_ident": gs["chat_cost_50_mean"]["frac_identical_text_mean"],
            "chat50_kl_full": gs["chat_cost_50_mean"]["mean_kl_first32_full_vocab_mean"],
            "n_missed_cost_bars": int(cb["n_missed_cost_bars"]),
        }

    h2h = [
        _row("NARROW", step2_rep["group_summaries"]["NARROW"], step2_rep["arm_readings"]["NARROW"]["cost_bars"], step2_rep["arm_readings"]["NARROW"]["weak_8"]["label"]),
        _row("LOOP_DISTILL", partc_rep["group_summaries"]["LOOP_DISTILL"], partc_rep["cost_bars"], partc_rep["verdict_weak_8"]["label"]),
        _row("TESTC_KFAC", testc_rep["group_summaries"]["TESTC_KFAC"], testc_rep["cost_bars_arm"], testc_rep["verdict_weak_8"]["label"]),
        _row("NO_SCOPE", gs_arm, cb_arm, w8["label"]),
        _row("CTRL_NO_SCOPE", gs_ctrl, cb_ctrl, "CTRL_REF"),
    ]

    return {
        "status": "OK",
        "experiment": "GEMMA4_E2B_IT_NO_SCOPE_ABLATION_3SEED",
        "authority_ref": "AUTHOR'S NOTE 15:34 PT Sec 2(c) + 16:13 PT Sec 4(a)",
        "model_chat": f"google/gemma-4-E2B-it@{REV_E2B_IT}",
        "upstream_hashes": {
            "step2_report_sha256": EXPECTED_STEP2_SHA,
            "partc_report_sha256": EXPECTED_PARTC_SHA,
            "testc_report_sha256": EXPECTED_TESTC_SHA,
        },
        "mix_meta": mix_meta,
        "scope_causes_reading_arm": scope_reading,
        "scope_causes_reading_ctrl_reference": ctrl_scope_reading,
        "weak6_decomposition_vs_narrow": {
            "per_cell": w6_decomp,
            "weak6_drop_from_scope4": round(scope_loss, 5),
            "weak6_drop_from_kv2": round(kv_loss, 5),
            "referee_pred_mostly_scope_cells_matched": bool(scope_loss > abs(kv_loss) and abs(kv_loss) < 0.05),
        },
        "verdict_weak_8": w8,
        "verdict_weak_6": w6,
        "cost_bars_arm": cb_arm,
        "cost_bars_ctrl_reference": cb_ctrl,
        "two_sided_arm_minus_ctrl_primary": two_sided,
        "heldout_error_breakdowns_primary": heldout_bd,
        "eval_alias_chain_line_delta_alpha_eager": eval_ac_line_da,
        "head_to_head_key_arms_primary": h2h,
        "group_summaries": {"NO_SCOPE": gs_arm, "CTRL_NO_SCOPE": gs_ctrl},
        "wording_lock_1613_alias_chain": WORDING_LOCK_1613_ALIAS,
        "fp32_readout_note": "sdpa bf16 weights + exact fp32 final-logit readout with softcap=30.0.",
        "open_book_disclaimer": "OPEN-BOOK SCORES ONLY: exploratory Gemma-4-E2B-it run, stays out of paper/. Never report as coding results.",
        "zero_text_stored": True,
        "script_sha256": script_sha,
        "post_unload_vram_mb": resid_vram_mb,
        "elapsed_sec": round(elapsed_sec, 2),
    }


def mode_self_test() -> None:
    from transformers import AutoTokenizer

    t0 = time.time()
    print("[self_test] 1. Verifying classify_scope_causes boundary logic...")
    assert classify_scope_causes(0.20, 0.04, 0.20, 0.10, 0.45625, 0.10, 0.45, 0.32083)["verdict"] == "SCOPE_CAUSES"
    assert classify_scope_causes(0.23, 0.04, 0.20, 0.10, 0.45625, 0.10, 0.45, 0.32083)["verdict"] == "SCOPE_NOT_SOLE_CAUSE"
    assert classify_scope_causes(0.10, 0.05, 0.20, 0.10, 0.45625, 0.10, 0.45, 0.32083)["verdict"] == "SCOPE_NOT_SOLE_CAUSE"
    assert classify_scope_causes(0.10, 0.01, 0.225, 0.10, 0.45625, 0.10, 0.45, 0.32083)["verdict"] == "SCOPE_NOT_SOLE_CAUSE"

    print("[self_test] 2. Building real NO_SCOPE 8,000-item mix on CPU & verifying determinism / 0 scope / 0 overlap...")
    snap_it = Path.home() / ".cache/huggingface/hub/models--google--gemma-4-E2B-it/snapshots" / REV_E2B_IT
    qtok = AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B-Base", local_files_only=True)
    gtok = AutoTokenizer.from_pretrained(str(snap_it), local_files_only=True)
    recs, sl, _, _ = g2s1_mod.build_g1_eval_records(gtok)
    raw_p = [gtok.decode(r["ids_raw"][1:], skip_special_tokens=False) for r in recs]
    mv = v0935.build_training_mixes(qtok, gtok, raw_p)
    ns1 = build_noscope_8000_mix(gtok, mv, raw_p)
    ns2 = build_noscope_8000_mix(gtok, mv, raw_p)
    assert ns1["meta"]["all_ids_sha256"] == ns2["meta"]["all_ids_sha256"]
    print(f"  [mix OK] shares={ns1['meta']['group_shares_pct']} all_ids_sha={ns1['meta']['all_ids_sha256'][:16]}...")

    print("[self_test] 3. End-to-end build_noscope_report against committed JSONs + atomic IO...")
    v4 = default_v4_dir()
    s2_p = v4 / "exploratory_gemma4_e2b_it_g2_step2_v0935_report.json"
    pc_p = v4 / "exploratory_gemma4_e2b_it_g2_step2_partc_loop_distill_report.json"
    tc_p = v4 / "exploratory_gemma4_e2b_it_testc_kfac_report.json"
    assert old_s2.sha256_file(s2_p) == EXPECTED_STEP2_SHA
    assert old_s2.sha256_file(pc_p) == EXPECTED_PARTC_SHA
    assert old_s2.sha256_file(tc_p) == EXPECTED_TESTC_SHA
    s2_rep = json.loads(s2_p.read_text(encoding="utf-8"))
    pc_rep = json.loads(pc_p.read_text(encoding="utf-8"))
    tc_rep = json.loads(tc_p.read_text(encoding="utf-8"))
    chat_rec = json.loads((v0935.default_out_dir() / "eval_chat_alone.json").read_text(encoding="utf-8"))
    mock_g1h = {
        sn: {"summary": chat_rec["g1h_primary"][sn]["summary"], "vs_chat_alone": {"kept_right": 100, "broken": 0, "fixed": 0, "still_wrong": 60, "broken_added_error_classes": {}, "fixed_removed_error_classes": {}}}
        for sn in v0935.G1H_AUDIT_CELLS
    }
    mk = []
    for s in v0935.SEEDS_3:
        r = dict(chat_rec)
        r.update({"seed": s, "delta_l2": 5.0, "delta_sha256": "a" * 64, "d_wt2_bos_nll": 0.0, "d_wt2_raw_nll": 0.0, "dev_kl_raw_bos": 0.0, "dev_kl_template": 0.0, "g1h_primary": mock_g1h})
        mk.append(r)
    rep = build_noscope_report(chat_rec, mk, mk, s2_rep, pc_rep, tc_rep, ns1["meta"], {}, {}, 1.0, 8.0, "b" * 64)
    assert rep["scope_causes_reading_arm"]["verdict"] == "SCOPE_CAUSES"  # zero drops on mock untouched
    sw_mod.assert_zero_raw_text_in_json(rep, ns1["sample_prompts_for_leak"])
    with tempfile.TemporaryDirectory() as td:
        jp = Path(td) / "ns.json"
        old_s2.atomic_write_json(jp, rep)
        assert json.loads(jp.read_text())["status"] == "OK"
    print(f"[self_test] ALL CHECKS PASSED in {time.time() - t0:.2f}s")


def mode_run(args: argparse.Namespace) -> None:
    t0 = time.time()
    import torch
    from transformers import AutoTokenizer

    assert torch.cuda.is_available(), "CUDA required"
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    v4 = default_v4_dir()

    s2_p = v4 / "exploratory_gemma4_e2b_it_g2_step2_v0935_report.json"
    pc_p = v4 / "exploratory_gemma4_e2b_it_g2_step2_partc_loop_distill_report.json"
    tc_p = v4 / "exploratory_gemma4_e2b_it_testc_kfac_report.json"
    assert old_s2.sha256_file(s2_p) == EXPECTED_STEP2_SHA
    assert old_s2.sha256_file(pc_p) == EXPECTED_PARTC_SHA
    assert old_s2.sha256_file(tc_p) == EXPECTED_TESTC_SHA
    s2_rep = json.loads(s2_p.read_text(encoding="utf-8"))
    pc_rep = json.loads(pc_p.read_text(encoding="utf-8"))
    tc_rep = json.loads(tc_p.read_text(encoding="utf-8"))

    snap_it = Path.home() / ".cache/huggingface/hub/models--google--gemma-4-E2B-it/snapshots" / REV_E2B_IT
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
    mix_v = v0935.build_training_mixes(qtok, gtok, raw_prompts)
    d10_tids = mix_v["d10_tids"]
    d10_set = set(d10_tids)
    tid_to_digit = {int(tid): str(d) for d, tid in enumerate(d10_tids)}

    ns_mix = build_noscope_8000_mix(gtok, mix_v, raw_prompts)
    tr_ids = ns_mix["ids"]
    tr_ans = ns_mix["ans"]
    print(f"[MIX] NO_SCOPE 8,000 items built (0 scope, 0 eval overlap, sha={ns_mix['meta']['all_ids_sha256'][:16]}...)", flush=True)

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
        dd / "live_sync_frames_pack.npz", qtok, gtok,
        gp_mod.KL_POOL_TRAIN_N, gp_mod.KL_DEV_N, gp_mod.KL_MAX_LEN,
        gp_mod.SEED_KL_SAMPLE, v0935.SEED_KL_SPLIT, chat50_reqs,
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
            rec: dict[str, Any] = {"acc": round(float((st_ == ans_arr[ix]).mean()), 5), "said_comp": round(float((st_ == cmp_arr[ix]).mean()), 5), "said_other": round(float(((st_ != ans_arr[ix]) & (st_ != cmp_arr[ix])).mean()), 5)}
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
                if tg == "ans": ca += 1
                elif tg == "comp": cc += 1
                elif tg == "mid": cm += 1
                elif tg in ("no_number", "no_match"): cn_ += 1
            rec = {"acc": round(ca / n, 5), "said_comp": round(cc / n, 5), "said_other": round((n - ca - cc) / n, 5), "no_parse_rate": round(cn_ / n, 5)}
            if records[idxs[0]]["mid_str"] is not None:
                rec["said_mid"] = round(cm / n, 5)
            out[sn] = rec
        for dt in ("s2a", "s3a", "lk2_fresh", "lk3_fresh"):
            ks = [k for k in slice_indices if k.startswith(f"{dt}:")]
            out[f"{dt}:all_1280"] = {k: round(float(np.mean([out[c][k] for c in ks])), 5) for k in ("acc", "said_comp", "said_other", "no_parse_rate")}
        return out, hr.hexdigest()

    print(f"[MODEL] Loading google/gemma-4-E2B-it@{REV_E2B_IT[:12]}...", flush=True)
    model, lm, layers, _norm, lm_head, softcap = gc_mod.load_base_model(snap_it, "gemma4")
    for p in model.parameters():
        p.requires_grad_(False)
    model.eval()
    gp_mod.set_gemma_attn_impl(model, "sdpa")
    dev = lm_head.weight.device
    W_lm = lm_head.weight.detach()
    assert softcap is not None and abs(float(softcap) - 30.0) < 1e-6
    orig_snap = old_s2.snapshot_q_weights_any_hd(lm, v0935.ALL_TOUCHED_LAYERS)

    step2_dir = v0935.default_out_dir()
    chat_rec = json.loads((step2_dir / "eval_chat_alone.json").read_text(encoding="utf-8"))
    t1_p0 = np.load(step2_dir / "preds_chat_alone_pri.npy").astype(np.int64)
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

    # Train & eval NO_SCOPE + CTRL_NO_SCOPE (6 deltas, exact unprotected NARROW recipe!)
    jobs = [(gn, s) for gn in ("NO_SCOPE", "CTRL_NO_SCOPE") for s in v0935.SEEDS_3]
    out_recs: dict[str, list[dict[str, Any]]] = {"NO_SCOPE": [], "CTRL_NO_SCOPE": []}
    for ji, (gn, s) in enumerate(jobs, 1):
        heads = NOSCOPE_GROUPS[gn]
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
            print(f"[TRAIN {ji}/6] {an} heads={[f'L{l}H{h}' for l,h in heads]} (exact NARROW recipe, 0 scope items)...", flush=True)
            tmeta = v0935.train_one_delta(
                an, gn, s, heads, "ce_hard",
                tr_ids, tr_ans, None, None,
                d10_tids, kl_tr_seqs,
                lm, W_lm, softcap, orig_snap, dp,
                v0935.SEED_TRAIN_BASE_NC + s,
                gp_mod.LAMBDA_KL, dev,
            )
            dsha = old_s2.sha256_file(dp)
            print(f"  [SAVED] {dp.name} sha={dsha[:12]} L2={tmeta['delta_l2']:.4f} ({tmeta['elapsed_train_sec']:.1f}s)", flush=True)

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
                "arm": an, "group": gn, "seed": s,
                "heads": [f"L{l}H{h}" for l, h in heads],
                "delta_l2": tmeta["delta_l2"], "delta_sha256": dsha,
                "train_meta": tmeta, "apply_info": ai, "invariance": iv,
                "wt2_bos_nll": round(w_bos, 6), "d_wt2_bos_nll": round(w_bos - u_wt2_bos, 6),
                "wt2_raw_nll": round(w_raw, 6), "d_wt2_raw_nll": round(w_raw - u_wt2_raw, 6),
                "dev_kl_raw_bos": round(dk_r, 6), "dev_kl_template": round(dk_t, 6),
                "chat_cost_50": cc_r, "free_replies_sha256": fre_sha,
                "e2_tables": e2_r, "g1h_primary": g1h_r,
                "forms": {"primary": sc_p, "raw": sc_r, "free": sc_f, "q_near": sc_q},
                "elapsed_eval_sec": round(time.time() - te, 2),
            }
            old_s2.atomic_write_json(ep, rec)
            out_recs[gn].append(rec)
            ap = v0935.compute_aggregates(sc_p)
            print(
                f"  [EVAL {ji}/6 OK] {an}: W8={ap['WEAK_8']:.4f} W6={ap['WEAK_6']:.4f} "
                f"sV1={sc_p['scope_V1:py_nocmt']['acc']:.3f} sV2={sc_p['scope_V2:py_nocmt']['acc']:.3f} "
                f"kv={sc_p['s3a:kv_log_not_recent']['acc']:.3f} | "
                f"acA={sc_p['c2:alias_chain:A']['acc']:.3f} acB={sc_p['c2:alias_chain:B']['acc']:.3f} "
                f"fabA={sc_p['c2:func_arg_binding:A']['acc']:.3f} fabB={sc_p['c2:func_arg_binding:B']['acc']:.3f} | "
                f"dWT2_bos={rec['d_wt2_bos_nll']:+.5f} c50={cc_r['frac_identical_text']:.2f} ({rec['elapsed_eval_sec']:.1f}s)",
                flush=True,
            )

    # Eager line-1 delta_alpha on Step 2 eval original-order alias_chain:A/B (16:13 PT Sec 4(a))
    print("[EAGER] Computing original-order alias_chain:A/B line-level delta_alpha (all 6 deltas)...", flush=True)
    gp_mod.set_gemma_attn_impl(model, "eager")
    eval_ac_ids = {fm: [pri_ids[i] for i in slice_indices[f"c2:alias_chain:{fm}"]] for fm in ("A", "B")}
    eval_ac_rpos = {
        fm: [
            s4_mod.locate_alias_chain_line_tokens(
                gtok, pri_ids[i], s4_mod.parse_alias_chain(raw_prompts[i], fm, str(records[i]["ans_str"]), str(records[i]["comp_str"]))
            )
            for i in slice_indices[f"c2:alias_chain:{fm}"]
        ]
        for fm in ("A", "B")
    }
    def _ad(cur: dict[str, dict[str, float]], base: dict[str, dict[str, float]]) -> dict[str, dict[str, float]]:
        return {
            "by_role": {k: round(cur["by_role"][k] - base["by_role"][k], 5) for k in sw_mod.ALL_SEM_ROLES},
            "by_slot": {k: round(cur["by_slot"][k] - base["by_slot"][k], 5) for k in ("slot_1", "slot_2", "slot_3", "slot_4")},
        }
    unt_att: dict[str, Any] = {}
    first_chk = True
    old_s2.restore_q_weights_any_hd(lm, orig_snap)
    for gn, hset in NOSCOPE_GROUPS.items():
        unt_att[gn] = {}
        for fm in ("A", "B"):
            unt_att[gn][fm] = sw_mod._extract_eager_att_by_role_and_slot(
                lm, layers, eval_ac_ids[fm], eval_ac_rpos[fm], ("b", "c", "a", "d"), hset, dev,
                batch_size=32, check_softmax_sum=first_chk,
            )
            first_chk = False
    eval_ac_line_da: dict[str, Any] = {"untouched": unt_att, "groups": {}}
    for gn, hset in NOSCOPE_GROUPS.items():
        ps_d: dict[str, Any] = {}
        for s in v0935.SEEDS_3:
            old_s2.apply_gemma_delta_any_hd(lm, orig_snap, out_dir / f"delta_{gn}_s{s}.pt")
            ps_d[f"s{s}"] = {}
            for fm in ("A", "B"):
                ce = sw_mod._extract_eager_att_by_role_and_slot(
                    lm, layers, eval_ac_ids[fm], eval_ac_rpos[fm], ("b", "c", "a", "d"), hset, dev, batch_size=32
                )
                ps_d[f"s{s}"][fm] = {"edited": ce, "delta_alpha_signed": _ad(ce, unt_att[gn][fm])}
        eval_ac_line_da["groups"][gn] = {
            "per_seed": ps_d,
            "mean_delta_by_role": {
                fm: {rk: round(float(np.mean([ps_d[f"s{s}"][fm]["delta_alpha_signed"]["by_role"][rk] for s in v0935.SEEDS_3])), 5) for rk in sw_mod.ALL_SEM_ROLES}
                for fm in ("A", "B")
            },
        }
    old_s2.restore_q_weights_any_hd(lm, orig_snap)

    # Strict GPU unload
    del orig_snap, dev_ref_raw, dev_ref_tpl, ref_chat_cache, W_lm, lm_head, _norm, layers, lm, model
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.synchronize()
    resid_mb = round(torch.cuda.memory_allocated() / (1024.0 * 1024.0), 2)
    assert resid_mb < 128.0, f"Residual VRAM {resid_mb} MB >= 128 MB!"

    heldout_bd: dict[str, Any] = {"alias_chain_7class": {}, "func_arg_binding_3class": {}}
    for fm in ("A", "B"):
        cn_ac = f"c2:alias_chain:{fm}"
        ix_ac = np.asarray(slice_indices[cn_ac], dtype=np.int64)
        pm_ac = [s4_mod.parse_alias_chain(raw_prompts[i], fm, str(records[i]["ans_str"]), str(records[i]["comp_str"])) for i in ix_ac]
        rac: dict[str, Any] = {"untouched": s4_mod.classify_alias_chain_7class(t1_p0[ix_ac], pm_ac, tid_to_digit)}
        for gn in ("NO_SCOPE", "CTRL_NO_SCOPE"):
            ps = [np.load(out_dir / f"preds_{gn}_s{s}_pri.npy").astype(np.int64)[ix_ac] for s in v0935.SEEDS_3]
            per_s = [s4_mod.classify_alias_chain_7class(p, pm_ac, tid_to_digit) for p in ps]
            rac[gn] = {"pooled_480": s4_mod.classify_alias_chain_7class(np.concatenate(ps), pm_ac * 3, tid_to_digit), "per_seed_frac_all": {f"s{v0935.SEEDS_3[k]}": per_s[k]["frac_of_all"] for k in range(3)}}
        heldout_bd["alias_chain_7class"][cn_ac] = rac

        cn_fb = f"c2:func_arg_binding:{fm}"
        ix_fb = np.asarray(slice_indices[cn_fb], dtype=np.int64)
        pm_fb = [s4_mod.parse_func_arg_binding(raw_prompts[i], fm, str(records[i]["ans_str"]), str(records[i]["comp_str"])) for i in ix_fb]
        rfb: dict[str, Any] = {"untouched": s4_mod.classify_func_arg_preds(t1_p0[ix_fb], pm_fb, tid_to_digit)}
        for gn in ("NO_SCOPE", "CTRL_NO_SCOPE"):
            ps = [np.load(out_dir / f"preds_{gn}_s{s}_pri.npy").astype(np.int64)[ix_fb] for s in v0935.SEEDS_3]
            per_s = [s4_mod.classify_func_arg_preds(p, pm_fb, tid_to_digit) for p in ps]
            rfb[gn] = {"pooled_480": s4_mod.classify_func_arg_preds(np.concatenate(ps), pm_fb * 3, tid_to_digit), "per_seed_3class": {f"s{v0935.SEEDS_3[k]}": per_s[k]["rollup_3class_frac_all"] for k in range(3)}}
        heldout_bd["func_arg_binding_3class"][cn_fb] = rfb

    rep = build_noscope_report(
        chat_rec, out_recs["NO_SCOPE"], out_recs["CTRL_NO_SCOPE"],
        s2_rep, pc_rep, tc_rep, ns_mix["meta"], heldout_bd, eval_ac_line_da,
        time.time() - t0, resid_mb, old_s2.sha256_file(Path(__file__).resolve()),
    )
    sw_mod.assert_zero_raw_text_in_json(rep, ns_mix["sample_prompts_for_leak"])
    out_rep = Path(args.report)
    old_s2.atomic_write_json(out_rep, rep)
    rsha = old_s2.sha256_file(out_rep)
    sr = rep["scope_causes_reading_arm"]
    print(f"[DONE] Wrote {out_rep} ({out_rep.stat().st_size} B, sha256={rsha})")
    print(
        f"  VERDICT: {sr['verdict']} (SCOPE_SHUFFLED_TRIGGERED={sr['scope_shuffled_triggered_1613pt']}) | "
        f"acA_drop={sr['required_3_checks']['c2:alias_chain:A']['noscope_drop']:+.5f} "
        f"fabA_drop={sr['required_3_checks']['c2:func_arg_binding:A']['noscope_drop']:+.5f} "
        f"fabB_drop={sr['required_3_checks']['c2:func_arg_binding:B']['noscope_drop']:+.5f} "
        f"acB_drop={sr['companion_alias_chain_B']['noscope_drop']:+.5f}"
    )
    print(
        f"  W8={rep['verdict_weak_8']['rep_mean']:.5f} ({rep['verdict_weak_8']['label']}) | "
        f"W6={rep['verdict_weak_6']['rep_mean']:.5f} ({rep['verdict_weak_6']['label']}) | "
        f"line1_da_A(arm/ctrl)={eval_ac_line_da['groups']['NO_SCOPE']['mean_delta_by_role']['A']['mid_prior_lit_line']:+.5f}/"
        f"{eval_ac_line_da['groups']['CTRL_NO_SCOPE']['mean_delta_by_role']['A']['mid_prior_lit_line']:+.5f}"
    )
    print(f"  post_unload_vram_mb={resid_mb:.2f} elapsed_sec={rep['elapsed_sec']:.2f}")


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="NO_SCOPE ablation arm (+ CTRL_NO_SCOPE, 6 deltas).")
    ap.add_argument("--mode", choices=("self_test", "run"), required=True)
    ap.add_argument("--out-dir", type=str, default=str(default_out_dir()))
    ap.add_argument("--report", type=str, default=str(default_report_path()))
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    if args.mode == "self_test":
        mode_self_test()
    else:
        mode_run(args)


if __name__ == "__main__":
    main()
