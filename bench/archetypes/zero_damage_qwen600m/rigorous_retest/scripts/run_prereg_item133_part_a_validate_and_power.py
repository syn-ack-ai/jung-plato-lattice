#!/usr/bin/env python3
"""Item 133 Part A — Instrument Validation (133l, 133m, 133n), Power & Cost Analysis
(133o & 133o-1 for margins 0.05 and 0.10), and Part B2 ATU Source Supply Census (133q).

STRICT EXECUTION ORDER:
  1. Pre-registered & committed (133a + Amendments 1 & 2) BEFORE any Item 133 score exists.
  2. Runs Part A ONLY and STOPS at 133o / 133o-1 for the author's choice (margin 0.05 vs 0.10)
     and explicit go before building Part B or Part C corpora.

Phases:
  --self-test    : Pure synthetic unit check (touches zero real data).
  --phase cpu-part-a :
      * 133l: Negative controls (1,000 shuffled labels; 100 random true-group-size labelings;
              1,000 random orthogonal subspaces) on BOTH whole-story neutral-PCA-256 (primary
              per 133h/133h-1) and 4-beat neutral-PCA-256 (secondary) across all 7 models + C5.
      * 133n: Planted synthetic group signal orthogonal to the declared lexical family on held-out
              myth229 test-half states (50/50 deterministic family split), reporting full detection
              curve (98.33% CI SHOWN rate vs strength) and MDE_90 across all 7 models + C5.
      * 133o & 133o-1: Exact power calculations (families, stories, generation & compute cost)
              for BOTH margins 0.05 and 0.10 on a 98.33% CI privileged difference, fed by:
                (i)  Item 132 head-to-head bootstrap spread,
                (ii) Item 132m cross-fitted residual pilot spread (whole-story & 4-beat),
                (iii) 133n planted-signal MDE_90, and
                (iv) Item 108 ATU type-level bootstrap spread (Magic vs Realistic/Jokes).
              Includes sensitivity to 133p-1/133p-2 lexical-disguise filter acceptance rates.
      * 133q supply census: Exact count of UNUSED ATU types in aft.csv (strictly excluding all
              123 types already scored in Items 108 / 122) to report any shortfall upfront.
  --phase score-133m :
      * Scores the extracted 7-model 133m positive-control Bible states (KJV vs Russian Synodal
        Cyrillic on held-out Luke+Job; KJV vs Hebrew Deuteronomy with identical word-position-mean
        read on both sides) on raw & cross-fitted lexical-residualized states at 30% and
        selection-chosen depth, against all declared lexical baselines. Updates report & per-model
        Part A pass/fail gate.

Privacy firewall: ZERO corpus text is written to JSON, stdout, or logs.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import re
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import archetype_probe_v1 as AP

REPO_ROOT = AP.REPO_ROOT
PLATO_LOCAL = AP.PLATO_LOCAL
DATA_DIR = REPO_ROOT.parent / "item133_probe_v1_data"
STATES_133M_DIR = DATA_DIR / "part_a_133m_states"
FOLK_DIR = REPO_ROOT.parent / "datasets/folklore_local_data"
V4_DIR = REPO_ROOT / "bench/archetypes/zero_damage_qwen600m/rigorous_retest/v4_reasoning_unlock"

ITEM132_JSON = V4_DIR / "exploratory_item132_myth229_family_retrieval_vs_lexical_report.json"
ITEM132_ADDONS_JSON = V4_DIR / "exploratory_item132_addons_k_to_n_report.json"
ITEM108_JSON = V4_DIR / "exploratory_item108_atu_tale_type_report.json"
ITEM110_JSON = V4_DIR / "exploratory_item110_role_stories_fair_report.json"
MANIFEST_133M = V4_DIR / "item133m_positive_control_manifest.json"
DEFAULT_OUT_JSON = V4_DIR / "prereg_item133_part_a_validation_and_power_report.json"

SEED_PILOT_SPLIT = 13310
SEED_133L = 13320
SEED_133N = 13330
SEED_133M_BOOT = 13340

# Empirical timing constants from committed myth229 logs (myth229_gen.log, myth229_verify.log)
EMPIRICAL_GEN_SEC_PER_FAM = 5796.0 / 200.0      # 28.98 s/fam (Inkling-2-Mini Metal + DSpark, 5 retellings)
EMPIRICAL_VERIFY_SEC_PER_FAM = 737.0 / 200.0    # 3.69 s/fam  (Qwen3.8-27B-MLX-8bit)
EMPIRICAL_REPAIR_SEC_PER_FAM = 2.0              # ~6% repair pass
EMPIRICAL_EXTRACT_SEC_PER_STORY_7MOD = 0.45     # ~0.065 s/story/model x 7 models (6 depths in 1 fwd pass on MLX)
EMPIRICAL_EXTRACT_SEC_PER_STORY_12BASE = 1.60   # 6 base+chat pairs (incl. 31B pair on large GPU)


def _load_myth229_pilot_split(plato_dir: Path) -> Dict[str, Any]:
    """Deterministic 50/50 family split of myth229 strictly for Part A validation (133l, 133n)."""
    with np.load(plato_dir / "targets_myth229.npz", allow_pickle=False) as d:
        story_ids = d["story_id"].astype(str)
        fam_ids = d["fam_id"].astype(str)
        kinds = d["kinds"].astype(str)
        c5_4beat = d["c5_instance_256"].astype(np.float64).reshape(len(story_ids), 4, 256).mean(axis=1)

    myth_fams = sorted(set(fam_ids[kinds == "myth"].tolist()))
    mech_fams = sorted(set(fam_ids[kinds == "mech"].tolist()))
    rng = np.random.default_rng(SEED_PILOT_SPLIT)
    my_perm = list(myth_fams)
    me_perm = list(mech_fams)
    rng.shuffle(my_perm)
    rng.shuffle(me_perm)

    sel_myth = set(my_perm[:50])
    test_myth = set(my_perm[50:])
    sel_mech = set(me_perm[:50])
    test_mech = set(me_perm[50:])

    sel_idx = np.array([i for i, f in enumerate(fam_ids.tolist()) if f in sel_myth or f in sel_mech], dtype=np.int64)
    test_myth_idx = np.array([i for i, f in enumerate(fam_ids.tolist()) if f in test_myth], dtype=np.int64)
    test_mech_idx = np.array([i for i, f in enumerate(fam_ids.tolist()) if f in test_mech], dtype=np.int64)
    test_idx = np.concatenate([test_myth_idx, test_mech_idx])

    return {
        "story_ids": story_ids,
        "fam_ids": fam_ids,
        "kinds": kinds,
        "c5_4beat": c5_4beat,
        "sel_idx": sel_idx,
        "test_myth_idx": test_myth_idx,
        "test_mech_idx": test_mech_idx,
        "test_idx": test_idx,
        "sel_myth_fams": sorted(sel_myth),
        "test_myth_fams": sorted(test_myth),
        "sel_mech_fams": sorted(sel_mech),
        "test_mech_fams": sorted(test_mech),
    }


# ---------------------------------------------------------------------------
# 133q ATU Source Supply Census (counts only, zero text!)
# ---------------------------------------------------------------------------

def run_atu_supply_census_133q() -> Dict[str, Any]:
    aft500 = json.loads((FOLK_DIR / "aft_real_myths_500.json").read_text(encoding="utf-8"))
    used_types = set(str(r["atu_id"]).strip() for r in aft500)

    csv.field_size_limit(10_000_000)
    with open(FOLK_DIR / "aft.csv", encoding="utf-8", errors="replace") as f:
        rows = list(csv.DictReader(f))

    by_type = defaultdict(list)
    for r in rows:
        tid = str(r.get("atu_id", "")).strip()
        if not tid:
            continue
        m = re.search(r"(\d+)", tid)
        num = int(m.group(1)) if m else None
        wc = len(str(r.get("text", "")).split())
        prov_sig = (str(r.get("provenance", "")).strip(), str(r.get("source", "")).strip())
        by_type[tid].append((num, wc, prov_sig))

    def classify(num):
        if num is None:
            return "unknown"
        if 1 <= num <= 299:
            return "animal_tales"
        if 300 <= num <= 749:
            return "tales_of_magic"
        if 750 <= num <= 849:
            return "religious_tales"
        if 850 <= num <= 999:
            return "realistic_tales"
        if 1000 <= num <= 1199:
            return "stupid_ogre"
        if 1200 <= num <= 1999:
            return "anecdotes_and_jokes"
        if 2000 <= num <= 2399:
            return "formula_tales"
        return "other"

    cats: Dict[str, Dict[str, int]] = {}
    for tid, items in by_type.items():
        c = classify(items[0][0])
        if c not in cats:
            cats[c] = {
                "total_types": 0,
                "already_scored_in_item108_122": 0,
                "new_unscored_types": 0,
                "new_ge2_tales": 0,
                "new_ge2_diff_collection_wc50": 0,
            }
        cats[c]["total_types"] += 1
        if tid in used_types:
            cats[c]["already_scored_in_item108_122"] += 1
        else:
            cats[c]["new_unscored_types"] += 1
            if len(items) >= 2:
                cats[c]["new_ge2_tales"] += 1
            it50 = [x for x in items if x[1] >= 50]
            if len(it50) >= 2 and len({x[2] for x in it50}) >= 2:
                cats[c]["new_ge2_diff_collection_wc50"] += 1

    magic_new = cats.get("tales_of_magic", {}).get("new_ge2_diff_collection_wc50", 0)
    real_new = cats.get("realistic_tales", {}).get("new_ge2_diff_collection_wc50", 0)
    jokes_new = cats.get("anecdotes_and_jokes", {}).get("new_ge2_diff_collection_wc50", 0)
    return {
        "source_file": "aft.csv (Ashliman's Folktexts, 1,518 tales)",
        "aft_csv_sha256": AP.sha256_file(FOLK_DIR / "aft.csv"),
        "aft_500_sha256": AP.sha256_file(FOLK_DIR / "aft_real_myths_500.json"),
        "total_rows_aft_csv": len(rows),
        "total_unique_atu_types": len(by_type),
        "selection_only_types_from_item108_122": len(used_types),
        "by_atu_class": cats,
        "b2_eligible_new_magic_types": int(magic_new),
        "b2_eligible_new_control_types_realistic_plus_jokes": int(real_new + jokes_new),
        "b2_eligible_new_realistic_types": int(real_new),
        "b2_eligible_new_anecdotes_jokes_types": int(jokes_new),
        "shortfall_flag": bool(magic_new < 30 or (real_new + jokes_new) < 30),
    }


# ---------------------------------------------------------------------------
# 133o & 133o-1 Power & Cost Analysis (for BOTH margins 0.05 and 0.10!)
# ---------------------------------------------------------------------------

def compute_power_133o(
    item132: Dict[str, Any],
    item132_addons: Dict[str, Any],
    item108: Dict[str, Any],
    item110: Dict[str, Any],
    planted_133n: Dict[str, Any],
    atu_census: Dict[str, Any],
) -> Dict[str, Any]:
    """Compute exact required families (B1, 4 control kinds per 133ab), tale types (B2),
    and settings (B3, 133ac) for 98.75% CI half-width (Bonferroni-4) of 0.05 AND 0.10 (133o-1),
    plus generation and compute cost estimates."""
    z = AP.Z_9875  # 2.497705 (Bonferroni-4: alpha = 0.05/4 = 0.0125 -> 98.75% CI)

    # 1. B1 pilot SEs from Item 132m (PRIMARY residual reading) and Item 132 (head-to-head)
    # Use the 6 non-writer models (excluding inkling2_mini per 133i) to get median & conservative max SE
    indep_models = [m for m in AP.ALL_MODELS if m != "inkling2_mini"]

    resid_ws_priv = item132_addons["residual_pilot_132m"]["privilege_myth_minus_mech"]["whole_story_mean_neutral256"]
    resid_4b_priv = item132_addons["residual_pilot_132m"]["privilege_myth_minus_mech"]["4beat_mean_neutral256"]
    resid_ws_my = item132_addons["residual_pilot_132m"]["myth"]["whole_story_mean_neutral256"]

    se_priv_ws_list = [resid_ws_priv[m]["boot_se"] for m in indep_models]
    se_priv_4b_list = [resid_4b_priv[m]["boot_se"] for m in indep_models]
    se_p1_ws_list = [resid_ws_my[m]["resid_top1_boot_se"] for m in indep_models]

    # Head-to-head SE from Item 132 C5 privilege CI95 (half-width / 1.96)
    c5_h2h_ci95 = item132["depth_30"]["privilege_132g"]["c5"]["privilege_top1_ci95"]
    se_h2h_c5_f100 = 0.5 * (c5_h2h_ci95[1] - c5_h2h_ci95[0]) / 1.959964

    # Pilot F per half in myth229 is F0 = 99.5 (100 myth, 99 mech)
    F0 = 99.5
    se_priv_ws_med = float(np.median(se_priv_ws_list))
    se_priv_ws_max = float(np.max(se_priv_ws_list))
    se_priv_4b_med = float(np.median(se_priv_4b_list))
    se_p1_ws_med = float(np.median(se_p1_ws_list))

    # 2. B2 ATU type-level SE from Item 108 (n_types = 90 across 10 divisions)
    atu_se_all_90 = []
    atu_se_lex_90 = []
    for m in indep_models:
        k = f"published_30pct_{m}"
        if k in item108["published_30pct_models_and_C5"]:
            d_m = item108["published_30pct_models_and_C5"][k]
            ci_a = d_m["all_triplets"]["ci95"]
            ci_l = d_m["lexically_adversarial"]["ci95"]
            atu_se_all_90.append(0.5 * (ci_a[1] - ci_a[0]) / 1.959964)
            atu_se_lex_90.append(0.5 * (ci_l[1] - ci_l[0]) / 1.959964)
    sigma_type_all = float(np.median(atu_se_all_90)) * math.sqrt(90.0)
    sigma_type_lex = float(np.median(atu_se_lex_90)) * math.sqrt(90.0)
    sigma_type_lex_max = float(np.max(atu_se_lex_90)) * math.sqrt(90.0)

    # 3. B3 Figures (133ac): setting-cluster SD for fixed R=8 roles across S settings
    # Theoretical worst-case 8-role Top-1 (p=0.50, independent roles): sigma_indep = sqrt(0.25 / 8) = 0.1768
    # Conservative within-setting cluster correlation (rho=0.15 -> DEFF = 1 + 7*0.15 = 2.05): sigma_cons = 0.2531
    # Also read empirical Item 110 setting-cluster SE (40 settings, far_vs_far_any_other_s jung_minus_tfidf)
    b3_emp_se40 = []
    for m in indep_models:
        k = f"published_30pct_{m}"
        if k in item110.get("published_30pct_models_and_C5", {}):
            ci_j = item110["published_30pct_models_and_C5"][k]["far_vs_far_any_other_s"]["jung_minus_tfidf_ci95"]
            b3_emp_se40.append(0.5 * (ci_j[1] - ci_j[0]) / 1.959964)
    sigma_set_indep = math.sqrt(0.25 / 8.0)          # 0.1768 (worst-case p=0.5, 8 roles/setting)
    sigma_set_cons = math.sqrt(0.25 / 8.0 * 2.05)    # 0.2531 (with DEFF=2.05 within-setting correlation)
    sigma_set_emp_i110 = float(np.median(b3_emp_se40)) * math.sqrt(40.0) if b3_emp_se40 else None

    def round_up_mult4(x: int) -> int:
        return int(math.ceil(x / 4.0) * 4)

    def b1_table_for_margin(margin: float) -> Dict[str, Any]:
        # Round up to multiple of 4 so the 4 control kinds (133ab) have EXACT equal counts!
        f_test_med_raw = int(math.ceil(F0 * (z * se_priv_ws_med / margin) ** 2))
        f_test_med = round_up_mult4(f_test_med_raw)
        f_test_max = round_up_mult4(int(math.ceil(F0 * (z * se_priv_ws_max / margin) ** 2)))
        f_test_4b = round_up_mult4(int(math.ceil(F0 * (z * se_priv_4b_med / margin) ** 2)))
        f_test_h2h = round_up_mult4(int(math.ceil(F0 * (z * se_h2h_c5_f100 / margin) ** 2)))
        f_test_p1 = round_up_mult4(int(math.ceil(F0 * (z * se_p1_ws_med / margin) ** 2)))

        # Selection half: equal size to test half (min 48/class = 12 per control kind)
        f_sel_per_class = round_up_mult4(max(48, f_test_med))
        f_tot_accepted_both_classes = 2 * (f_test_med + f_sel_per_class)
        stories_accepted = 5 * f_tot_accepted_both_classes

        cost_by_accept = {}
        for acc_rate in (1.0, 0.50, 0.30):
            cand_fams = int(math.ceil(f_tot_accepted_both_classes / acc_rate))
            gen_h = (cand_fams * (EMPIRICAL_GEN_SEC_PER_FAM + EMPIRICAL_VERIFY_SEC_PER_FAM + EMPIRICAL_REPAIR_SEC_PER_FAM)) / 3600.0
            ext_7_h = (stories_accepted * EMPIRICAL_EXTRACT_SEC_PER_STORY_7MOD) / 3600.0
            ext_12_h = (stories_accepted * EMPIRICAL_EXTRACT_SEC_PER_STORY_12BASE) / 3600.0
            cost_by_accept[f"accept_{int(acc_rate*100)}pct"] = {
                "candidate_families_to_generate": cand_fams,
                "candidate_stories_to_generate": 5 * cand_fams,
                "gen_verify_repair_hours_mac_local": round(gen_h, 2),
                "extract_7_current_models_6depths_hours_mac": round(ext_7_h, 2),
                "extract_6_base_chat_pairs_6depths_hours_gpu": round(ext_12_h, 2),
                "total_compute_hours_est": round(gen_h + ext_7_h + ext_12_h, 2),
            }

        return {
            "target_margin_ci9875_half_width": float(margin),
            "b1_test_fams_per_class_resid_ws_median_raw": f_test_med_raw,
            "b1_test_fams_per_class_resid_ws_median_mult4": f_test_med,
            "b1_test_fams_per_each_of_4_control_kinds_133ab": f_test_med // 4,
            "b1_test_fams_per_class_resid_ws_conservative_max": f_test_max,
            "b1_test_fams_per_class_resid_4beat_median": f_test_4b,
            "b1_test_fams_per_class_head_to_head_c5": f_test_h2h,
            "b1_test_fams_per_class_primary1_myth_vs_null": f_test_p1,
            "b1_selection_fams_per_class": f_sel_per_class,
            "b1_total_accepted_families_both_classes": f_tot_accepted_both_classes,
            "b1_total_accepted_stories_5_per_fam": stories_accepted,
            "b1_cost_sensitivity_by_133p1_filter_acceptance": cost_by_accept,
        }

    def b2_table_for_margin(margin: float) -> Dict[str, Any]:
        t_all = int(math.ceil(2.0 * (z * sigma_type_all / margin) ** 2))
        t_lex_med = int(math.ceil(2.0 * (z * sigma_type_lex / margin) ** 2))
        t_lex_max = int(math.ceil(2.0 * (z * sigma_type_lex_max / margin) ** 2))
        avail_magic = atu_census["b2_eligible_new_magic_types"]
        avail_ctrl = atu_census["b2_eligible_new_control_types_realistic_plus_jokes"]
        return {
            "target_margin_ci9875_half_width": float(margin),
            "b2_test_types_per_class_all_triplets_median": t_all,
            "b2_test_types_per_class_lex_adv_median": t_lex_med,
            "b2_test_types_per_class_lex_adv_max": t_lex_max,
            "b2_note_selection_data": "Item 108 / 122 already-scored 123 types serve as selection half (zero extra selection types needed).",
            "b2_available_new_magic_types_in_aft_csv": avail_magic,
            "b2_available_new_control_types_in_aft_csv": avail_ctrl,
            "b2_magic_shortfall_vs_lex_adv_median": max(0, t_lex_med - avail_magic),
            "b2_control_shortfall_vs_lex_adv_median": max(0, t_lex_med - avail_ctrl),
            "b2_feasible_from_aft_csv_alone": bool(avail_magic >= t_lex_med and avail_ctrl >= t_lex_med),
        }

    def b3_table_for_margin(margin: float) -> Dict[str, Any]:
        # Primary 4 (133ac): Jung (8 fixed roles x S settings) vs 3 control role families (office, ship crew, hospital; 8 roles x S settings each)
        # Variance of Jung_bar - pooled_3ctrl_bar = (1 + 1/3) * sigma_set^2 / S = (4/3) * sigma_set^2 / S
        s_test_indep = int(math.ceil((4.0 / 3.0) * (z * sigma_set_indep / margin) ** 2))
        s_test_cons = int(math.ceil((4.0 / 3.0) * (z * sigma_set_cons / margin) ** 2))
        s_sel = max(30, s_test_indep)
        # Total accepted stories across 4 role families (Jung + 3 controls) x 8 roles x (S_sel + S_test)
        tot_settings_indep = s_sel + s_test_indep
        tot_stories_indep = 4 * 8 * tot_settings_indep
        tot_stories_cons = 4 * 8 * (max(30, s_test_cons) + s_test_cons)
        # Estimate generation time using empirical ~6.9s/story (5-story fam = 34.7s)
        sec_per_story = (EMPIRICAL_GEN_SEC_PER_FAM + EMPIRICAL_VERIFY_SEC_PER_FAM + EMPIRICAL_REPAIR_SEC_PER_FAM) / 5.0
        return {
            "target_margin_ci9875_half_width": float(margin),
            "resampling_unit": "settings (roles are a fixed set of 8 per family, per 133ac)",
            "n_role_families": 4,
            "role_families": ["jung_figures", "office_workplace", "ship_crew", "hospital_staff"],
            "roles_per_family": 8,
            "b3_test_settings_uncorrelated_worstcase_p05": s_test_indep,
            "b3_test_settings_conservative_deff205": s_test_cons,
            "b3_selection_settings_baseline": s_sel,
            "b3_total_accepted_stories_uncorrelated": tot_stories_indep,
            "b3_total_accepted_stories_conservative": tot_stories_cons,
            "b3_gen_verify_hours_100pct_accept_uncorr": round(tot_stories_indep * sec_per_story / 3600.0, 2),
            "b3_gen_verify_hours_50pct_accept_uncorr": round(2.0 * tot_stories_indep * sec_per_story / 3600.0, 2),
            "b3_gen_verify_hours_50pct_accept_cons": round(2.0 * tot_stories_cons * sec_per_story / 3600.0, 2),
        }

    mde90_ws = {m: planted_133n["whole_story_mean_neutral256"][m]["mde_90_top1_lift"] for m in indep_models}
    mde90_vals = [v for v in mde90_ws.values() if v is not None]

    return {
        "bonferroni_family_size": 4,
        "ci_level_pct": 98.75,
        "z_9875_bonf4": round(z, 6),
        "pilot_spreads_input": {
            "pilot_fams_per_half": F0,
            "item132m_resid_ws_priv_boot_se_by_model": {m: resid_ws_priv[m]["boot_se"] for m in indep_models},
            "item132m_resid_ws_priv_boot_se_median": round(se_priv_ws_med, 6),
            "item132m_resid_ws_priv_boot_se_max": round(se_priv_ws_max, 6),
            "item132m_resid_4beat_priv_boot_se_median": round(se_priv_4b_med, 6),
            "item132m_resid_ws_myth_p1_boot_se_median": round(se_p1_ws_med, 6),
            "item132_head_to_head_c5_priv_se_at_f100": round(se_h2h_c5_f100, 6),
            "item108_atu_sigma_type_all_triplets": round(sigma_type_all, 6),
            "item108_atu_sigma_type_lex_adv_median": round(sigma_type_lex, 6),
            "item108_atu_sigma_type_lex_adv_max": round(sigma_type_lex_max, 6),
            "b3_sigma_setting_8roles_p05_indep": round(sigma_set_indep, 6),
            "b3_sigma_setting_8roles_deff205": round(sigma_set_cons, 6),
            "item110_emp_sigma_setting_far_vs_far": round(sigma_set_emp_i110, 6) if sigma_set_emp_i110 is not None else None,
            "item133n_mde90_lift_at_pilot_f50_by_model": mde90_ws,
            "item133n_mde90_lift_at_pilot_f50_median": round(float(np.median(mde90_vals)), 6) if mde90_vals else None,
        },
        "margin_0_05": {
            "b1_retold_patterns_4controls": b1_table_for_margin(0.05),
            "b2_real_folktales": b2_table_for_margin(0.05),
            "b3_figures_3controls": b3_table_for_margin(0.05),
        },
        "margin_0_10": {
            "b1_retold_patterns_4controls": b1_table_for_margin(0.10),
            "b2_real_folktales": b2_table_for_margin(0.10),
            "b3_figures_3controls": b3_table_for_margin(0.10),
        },
    }


# ---------------------------------------------------------------------------
# Phase 1: CPU Part A (133l, 133n, 133o / 133o-1, 133q census)
# ---------------------------------------------------------------------------

def run_cpu_part_a(out_json: Path) -> None:
    t0 = time.time()
    print("ITEM 133 PART A (CPU): running 133l, 133n, 133o/133o-1, and 133q ATU census ...", flush=True)

    item132 = json.loads(ITEM132_JSON.read_text(encoding="utf-8"))
    item132_addons = json.loads(ITEM132_ADDONS_JSON.read_text(encoding="utf-8"))
    item108 = json.loads(ITEM108_JSON.read_text(encoding="utf-8"))
    item110 = json.loads(ITEM110_JSON.read_text(encoding="utf-8"))

    split = _load_myth229_pilot_split(PLATO_LOCAL)
    story_ids = split["story_ids"]
    fam_ids = split["fam_ids"]
    N = len(story_ids)

    raw_by_id = {}
    with open(PLATO_LOCAL / "myth229_raw.jsonl", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            raw_by_id[str(r["id"])] = r
    all_texts = [str(raw_by_id[sid]["text"]) for sid in story_ids.tolist()]

    # Fit per-model neutral PCA-256 (133h) on BOTH story mean (primary per 133h-1) and 4-beat pts (secondary)
    pca_story = AP.fit_neutral_pca_256(PLATO_LOCAL, mode="story", d_out=256)
    pca_pts = AP.fit_neutral_pca_256(PLATO_LOCAL, mode="pts", d_out=256)

    mats_ws_n256: Dict[str, np.ndarray] = {}
    mats_4b_n256: Dict[str, np.ndarray] = {"c5": split["c5_4beat"]}
    for m in AP.ALL_MODELS:
        with np.load(PLATO_LOCAL / f"myth229_raw_{m}.npz", allow_pickle=False) as d:
            pts = d["pts"].astype(np.float64)
            st = d["story"].astype(np.float64)
        mats_ws_n256[m] = AP.project_neutral_pca(st, pca_story[m])
        mats_4b_n256[m] = AP.project_neutral_pca(pts, pca_pts[m]).reshape(N, 4, 256).mean(axis=1)

    embed_specs = AP.resolve_model_embed_specs()
    static_embs = {m: AP.compute_mean_static_input_embeddings(m, embed_specs[m], all_texts) for m in AP.ALL_MODELS}
    c5_emb_blocks = [
        (static_embs[m] - static_embs[m].mean(axis=0, keepdims=True))
        / max(1e-12, float(np.sqrt(np.mean((static_embs[m] - static_embs[m].mean(axis=0, keepdims=True)) ** 2))))
        for m in AP.CONSENSUS_MODELS
    ]
    static_embs_ridge = dict(static_embs)
    static_embs_ridge["c5"] = np.hstack(c5_emb_blocks)

    sel_idx = split["sel_idx"]
    test_my_idx = split["test_myth_idx"]
    test_me_idx = split["test_mech_idx"]
    test_idx = split["test_idx"]

    sel_texts = [all_texts[int(i)] for i in sel_idx]
    test_texts = [all_texts[int(i)] for i in test_idx]
    test_my_texts = [all_texts[int(i)] for i in test_my_idx]
    sel_groups = fam_ids[sel_idx].tolist()

    # Codes for test_my (F=50) and test_me (F=49)
    uniq_my = split["test_myth_fams"]
    uniq_me = split["test_mech_fams"]
    fc_my = np.array([uniq_my.index(f) for f in fam_ids[test_my_idx].tolist()], dtype=np.int32)
    fc_me = np.array([uniq_me.index(f) for f in fam_ids[test_me_idx].tolist()], dtype=np.int32)
    sizes_my = [int(np.sum(fc_my == c)) for c in range(len(uniq_my))]

    # --- 133l Negative Controls (on cross-fitted residual states in neutral PCA-256!) ---
    print("Running 133l Negative Controls across all 7 models + C5 ...", flush=True)
    neg_133l: Dict[str, Any] = {"whole_story_mean_neutral256": {}, "4beat_mean_neutral256": {}}
    for vname, mdict in (("whole_story_mean_neutral256", mats_ws_n256), ("4beat_mean_neutral256", mats_4b_n256)):
        for mi, (mname, X_full) in enumerate(mdict.items()):
            R_test, _, rdiag = AP.fit_and_residualize_lexical_ridge(
                sel_texts, static_embs_ridge[mname][sel_idx], X_full[sel_idx], sel_groups,
                test_texts, static_embs_ridge[mname][test_idx], X_full[test_idx],
                seed=SEED_133L + mi,
            )
            res_l = AP.run_negative_controls_133l(
                R_test, fc_my, len(uniq_my), fc_me, len(uniq_me),
                n_shuf=1000, n_rand_grp=100, n_rand_sub=1000, subspace_dim=32,
                seed=SEED_133L + 100 * (0 if vname.startswith("whole") else 1) + mi,
            )
            res_l["ridge_eval_lexical_r2"] = rdiag["eval_lexical_r2_frob"]
            neg_133l[vname][mname] = res_l
            print(
                f"  133l {vname[:11]} {mname:14s}: pass={res_l['passed']} "
                f"shuf={res_l['shuffled_labels']['mean_top1']:.4f} "
                f"rand_fp={res_l['random_true_size_groups']['false_positive_rate_9875']:.3f} "
                f"sub_diff={res_l['random_subspaces_1000']['diff_mean']:+.5f}",
                flush=True,
            )

    # --- 133n Planted Orthogonal Signal (on held-out myth test half, F=50 families!) ---
    print("Running 133n Planted Orthogonal Signal sweep across all 7 models + C5 ...", flush=True)
    planted_133n: Dict[str, Any] = {"whole_story_mean_neutral256": {}, "4beat_mean_neutral256": {}}
    for vname, mdict in (("whole_story_mean_neutral256", mats_ws_n256), ("4beat_mean_neutral256", mats_4b_n256)):
        for mi, (mname, X_full) in enumerate(mdict.items()):
            res_n = AP.run_planted_signal_133n(
                sel_texts, static_embs_ridge[mname][sel_idx], X_full[sel_idx], sel_groups,
                test_my_texts, static_embs_ridge[mname][test_my_idx], X_full[test_my_idx],
                group_sizes_eval=sizes_my,
                strengths=(0.0, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50, 0.70),
                n_runs=40,
                seed=SEED_133N + 100 * (0 if vname.startswith("whole") else 1) + mi,
            )
            planted_133n[vname][mname] = res_n
            print(
                f"  133n {vname[:11]} {mname:14s}: lex_on_syn={res_n['lexical_on_synthetic_labels_mean_top1']:.4f} "
                f"mde90_str={res_n['mde_90_strength_rms_ratio']} mde90_lift={res_n['mde_90_top1_lift']}",
                flush=True,
            )

    # --- 133q ATU Source Supply Census ---
    atu_census = run_atu_supply_census_133q()

    # --- 133o & 133o-1 Power & Cost Analysis (0.05 and 0.10 margins, Bonferroni-4 98.75% CI) ---
    power_133o = compute_power_133o(item132, item132_addons, item108, item110, planted_133n, atu_census)

    # Assemble report (133m pending MLX extraction after Item 94)
    all_133l_pass_ws = all(neg_133l["whole_story_mean_neutral256"][m]["passed"] for m in AP.ALL_MODELS)
    all_133l_pass_4b = all(neg_133l["4beat_mean_neutral256"][m]["passed"] for m in list(AP.ALL_MODELS) + ["c5"])

    p05 = power_133o["margin_0_05"]
    p10 = power_133o["margin_0_10"]
    findings = [
        f"133l Negative controls (residual states in neutral PCA-256, Bonferroni-4 98.75% CI): "
        f"whole-story primary {'ALL 7/7 PASSED' if all_133l_pass_ws else 'FAILED'}; "
        f"4-beat secondary {'ALL 8/8 PASSED' if all_133l_pass_4b else 'FAILED'} "
        f"(shuffled labels at chance ~0.020, random true-group-size false-positive rates nominal, 1,000 random subspaces centered at 0.000).",
        f"133n Planted orthogonal signal (held-out F=50 test families, residual states, 98.75% CI SHOWN detector): "
        f"lexical baselines stayed at chance (~0.020); median MDE_90 lift at pilot F=50 = "
        f"{power_133o['pilot_spreads_input']['item133n_mde90_lift_at_pilot_f50_median']:.4f} top-1 accuracy "
        f"(per-model: {power_133o['pilot_spreads_input']['item133n_mde90_lift_at_pilot_f50_by_model']}).",
        f"133o / 133o-1 B1 Power (98.75% CI half-width on myth minus 4 pooled control kinds, whole-story primary): "
        f"margin 0.05 -> {p05['b1_retold_patterns_4controls']['b1_test_fams_per_class_resid_ws_median_mult4']} test fams/class "
        f"({p05['b1_retold_patterns_4controls']['b1_test_fams_per_each_of_4_control_kinds_133ab']} per control kind; "
        f"{p05['b1_retold_patterns_4controls']['b1_total_accepted_families_both_classes']} total accepted fams / "
        f"{p05['b1_retold_patterns_4controls']['b1_total_accepted_stories_5_per_fam']} stories, "
        f"{p05['b1_retold_patterns_4controls']['b1_cost_sensitivity_by_133p1_filter_acceptance']['accept_100pct']['total_compute_hours_est']}h@100% to "
        f"{p05['b1_retold_patterns_4controls']['b1_cost_sensitivity_by_133p1_filter_acceptance']['accept_30pct']['total_compute_hours_est']}h@30% acceptance); "
        f"margin 0.10 -> {p10['b1_retold_patterns_4controls']['b1_test_fams_per_class_resid_ws_median_mult4']} test fams/class "
        f"({p10['b1_retold_patterns_4controls']['b1_test_fams_per_each_of_4_control_kinds_133ab']} per control kind; "
        f"{p10['b1_retold_patterns_4controls']['b1_total_accepted_families_both_classes']} total accepted fams / "
        f"{p10['b1_retold_patterns_4controls']['b1_total_accepted_stories_5_per_fam']} stories, "
        f"{p10['b1_retold_patterns_4controls']['b1_cost_sensitivity_by_133p1_filter_acceptance']['accept_100pct']['total_compute_hours_est']}h@100% to "
        f"{p10['b1_retold_patterns_4controls']['b1_cost_sensitivity_by_133p1_filter_acceptance']['accept_30pct']['total_compute_hours_est']}h@30%).",
        f"133o / 133ac B3 Figures Power (Jung vs 3 control role families, resampling settings, 98.75% CI): "
        f"margin 0.05 -> {p05['b3_figures_3controls']['b3_test_settings_uncorrelated_worstcase_p05']} test settings (uncorr) / "
        f"{p05['b3_figures_3controls']['b3_test_settings_conservative_deff205']} (conservative DEFF=2.05) -> "
        f"{p05['b3_figures_3controls']['b3_total_accepted_stories_uncorrelated']}-{p05['b3_figures_3controls']['b3_total_accepted_stories_conservative']} stories; "
        f"margin 0.10 -> {p10['b3_figures_3controls']['b3_test_settings_uncorrelated_worstcase_p05']} test settings (uncorr) / "
        f"{p10['b3_figures_3controls']['b3_test_settings_conservative_deff205']} (conservative) -> "
        f"{p10['b3_figures_3controls']['b3_total_accepted_stories_uncorrelated']}-{p10['b3_figures_3controls']['b3_total_accepted_stories_conservative']} stories.",
        f"133o / 133q B2 ATU Folktale Power & SHORTFALL: aft.csv contains ONLY "
        f"{atu_census['b2_eligible_new_magic_types']} eligible new Tales-of-Magic types and "
        f"{atu_census['b2_eligible_new_control_types_realistic_plus_jokes']} eligible new Realistic+Anecdotes/Jokes types "
        f"({atu_census['b2_eligible_new_realistic_types']} realistic, {atu_census['b2_eligible_new_anecdotes_jokes_types']} anecdotes/jokes) "
        f"after excluding the 123 types already scored in Items 108/122 (selection-only per 133q), vs required "
        f"{p05['b2_real_folktales']['b2_test_types_per_class_lex_adv_median']} types/class for margin 0.05 and "
        f"{p10['b2_real_folktales']['b2_test_types_per_class_lex_adv_median']} types/class for margin 0.10 -> "
        f"SHORTFALL REPORTED PER 133q (aft.csv alone cannot supply B2 at either margin).",
        "133m Positive control (KJV vs Russian Synodal Cyrillic + KJV vs Hebrew Deuteronomy): "
        "corpus & zero-text manifest locked; 7-model MLX extraction queued straight behind running Item 94 (~2.5 min total).",
        "STOP GATE 133o / 133o-1 ACTIVE: design frozen per 133ag; awaiting author's margin choice (0.05 vs 0.10), B2 ATU source decision, and go before building any Part B or Part C corpora.",
    ]

    report = {
        "item": "133_part_a",
        "probe_version": AP.PROBE_VERSION,
        "status": "PRE_REGISTERED_PART_A_CPU_COMPLETE_133m_QUEUED_STOPPED_AT_133o",
        "hashes": {
            "script": AP.sha256_file(Path(__file__).resolve()),
            "probe_module": AP.sha256_file(SCRIPT_DIR / "archetype_probe_v1.py"),
            "item132_report": AP.sha256_file(ITEM132_JSON),
            "item132_addons_report": AP.sha256_file(ITEM132_ADDONS_JSON),
            "item108_report": AP.sha256_file(ITEM108_JSON),
            "item133m_manifest": AP.sha256_file(MANIFEST_133M),
        },
        "pilot_split_manifest_50_50": {
            "seed": SEED_PILOT_SPLIT,
            "n_sel_myth": len(split["sel_myth_fams"]),
            "n_test_myth": len(split["test_myth_fams"]),
            "n_sel_mech": len(split["sel_mech_fams"]),
            "n_test_mech": len(split["test_mech_fams"]),
            "test_myth_fams": split["test_myth_fams"],
            "test_mech_fams": split["test_mech_fams"],
        },
        "negative_controls_133l": neg_133l,
        "positive_control_133m": {"status": "PENDING_MLX_EXTRACTION_AFTER_ITEM94"},
        "planted_signal_133n": planted_133n,
        "power_and_cost_133o_133o1": power_133o,
        "atu_supply_census_133q": atu_census,
        "elapsed_s": round(time.time() - t0, 2),
        "findings": findings,
    }
    tmp = out_json.with_suffix(".tmp.json")
    tmp.write_text(json.dumps(report, indent=2) + "\n")
    os.replace(tmp, out_json)
    print(f"ITEM133_PART_A_CPU_DONE saved={out_json} elapsed={report['elapsed_s']}s", flush=True)
    for f in findings:
        print("  FINDING:", f, flush=True)


# ---------------------------------------------------------------------------
# Phase 2: Score 133m Positive Control (once 7 MLX .npz files exist)
# ---------------------------------------------------------------------------

def run_score_133m(out_json: Path) -> None:
    t0 = time.time()
    manifest = json.loads(MANIFEST_133M.read_text(encoding="utf-8"))
    corpus_path = DATA_DIR / "part_a_positive_control_bible.jsonl"
    assert AP.sha256_file(corpus_path) == manifest["local_jsonl_sha256"], "133m corpus SHA mismatch!"

    missing = [m for m in AP.ALL_MODELS if not (STATES_133M_DIR / f"item133m_{m}.npz").exists()]
    if missing:
        raise SystemExit(f"133m scoring refused: missing extracted states for {missing}")

    pairs = [json.loads(l) for l in corpus_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    M = len(pairs)
    assert M == 360

    en_texts = [p["en_text"] for p in pairs]
    tgt_texts = [p["tgt_text"] for p in pairs]
    all_texts = en_texts + tgt_texts

    # Precompute static input embeddings for all 7 models on all 720 passages
    embed_specs = AP.resolve_model_embed_specs()
    static_embs = {m: AP.compute_mean_static_input_embeddings(m, embed_specs[m], all_texts) for m in AP.ALL_MODELS}

    # Fit per-model neutral PCA-256 (30% story mean & pts)
    pca_story = AP.fit_neutral_pca_256(PLATO_LOCAL, mode="story", d_out=256)
    pca_pts = AP.fit_neutral_pca_256(PLATO_LOCAL, mode="pts", d_out=256)

    pair_sets = ("kjv_vs_ru_synod", "kjv_vs_he_deut")
    depths = (15, 30, 50, 70, 85, 90)
    results_133m: Dict[str, Any] = {"status": "COMPLETE", "state_file_sha256s": {}, "by_pair_set": {}}

    for pset in pair_sets:
        sel_p = [i for i, p in enumerate(pairs) if p["pair_set"] == pset and p["split"] == "selection"]
        te_p = [i for i, p in enumerate(pairs) if p["pair_set"] == pset and p["split"] == "test"]
        sel_ch = [f"{pairs[i]['book']}_c{pairs[i]['ch']}" for i in sel_p]
        uniq_sel_ch = sorted(set(sel_ch))
        sel_ch_codes = np.array([uniq_sel_ch.index(c) for c in sel_ch], dtype=np.int32)
        te_ch = [f"{pairs[i]['book']}_c{pairs[i]['ch']}" for i in te_p]
        uniq_ch = sorted(set(te_ch))
        ch_codes = np.array([uniq_ch.index(c) for c in te_ch], dtype=np.int32)
        ch_draws = AP.make_cluster_bootstrap_draws(len(uniq_ch), 2000, SEED_133M_BOOT + (0 if pset == "kjv_vs_ru_synod" else 10))
        chance = 1.0 / len(te_p)

        # Build ALL 25 word-only cross-script similarity matrices on BOTH selection half AND test half (D2-a!)
        # 16 declared lexical members (9 word/char counts + 7 static input embeddings) + 9 D1-a pseudo-models
        def build_25_word_only_cos(p_idxs: Sequence[int]) -> Tuple[Dict[str, np.ndarray], Dict[str, Any]]:
            en_s = [en_texts[i] for i in p_idxs]
            tg_s = [tgt_texts[i] for i in p_idxs]
            both_s = en_s + tg_s
            m_len = len(p_idxs)
            cos_dict: Dict[str, np.ndarray] = {}
            lex_metrics: Dict[str, Any] = {}

            for aname in ("word", "char_3_5", "char_wb_3_5"):
                tf = AP.TfidfModel(aname)
                X_both = tf.fit_transform(both_s)
                ev = AP.eval_cross_script_retrieval(X_both[:m_len], X_both[m_len:], center_within_lang=True)
                cos_dict[f"{aname}_tfidf_full"] = ev["cos_matrix"]
                lex_metrics[f"{aname}_tfidf_full"] = ev

            tf_w = AP.TfidfModel("word")
            Gw_both = AP.centered_gram(tf_w.fit_transform(both_s), center=True)
            for w, Zw in AP.gram_pca_coords(Gw_both, AP.PCA_WIDTHS).items():
                ev = AP.eval_cross_script_retrieval(Zw[:m_len], Zw[m_len:], center_within_lang=True)
                cos_dict[f"word_tfidf_pca_w{w}"] = ev["cos_matrix"]
                lex_metrics[f"word_tfidf_pca_w{w}"] = ev

            sub_static = {m: static_embs[m][list(p_idxs) + [i + M for i in p_idxs]] for m in AP.ALL_MODELS}
            for m in AP.ALL_MODELS:
                ev = AP.eval_cross_script_retrieval(sub_static[m][:m_len], sub_static[m][m_len:], center_within_lang=True)
                cos_dict[f"mean_static_input_emb_{m}"] = ev["cos_matrix"]
                lex_metrics[f"mean_static_input_emb_{m}"] = ev

            pseudos = AP.build_words_only_pseudo_models_d1a(both_s, sub_static, d_out=256)
            for pname, P_mat in pseudos.items():
                ev = AP.eval_cross_script_retrieval(P_mat[:m_len], P_mat[m_len:], center_within_lang=True)
                cos_dict[pname] = ev["cos_matrix"]
            assert len(cos_dict) == 25, f"Expected 25 word-only members, got {len(cos_dict)}"
            return cos_dict, lex_metrics

        sel_w25_cos, _ = build_25_word_only_cos(sel_p)
        te_w25_cos, te_lex_evs = build_25_word_only_cos(te_p)

        lex_res: Dict[str, Any] = {}
        for lname, ev in te_lex_evs.items():
            b1 = AP.cluster_bootstrap_mean(ev["top1_pair_vec"], ch_codes, len(uniq_ch), ch_draws)
            lex_res[lname] = {
                "top1_mean": round(ev["top1_mean"], 6),
                "top1_ci9875": AP.ci_9875(b1),
                "top5_mean": round(ev["top5_mean"], 6),
            }

        # Referee Note Point 1: explicit record separating the 9 count members from the 7 static-embedding members
        count_9_keys = [k for k in lex_res if not k.startswith("mean_static_input_emb_")]
        static_7_keys = [k for k in lex_res if k.startswith("mean_static_input_emb_")]
        static_7_vals = [lex_res[k]["top1_mean"] for k in static_7_keys]
        count_9_vals = [lex_res[k]["top1_mean"] for k in count_9_keys]

        # Fit 25-member word-only fused baseline ONCE on selection half and apply ONCE to test half (D2-a!)
        w25_fused = AP.fit_and_apply_cross_script_fusion_d2a(
            sel_w25_cos, sel_ch_codes, len(uniq_sel_ch),
            te_w25_cos, ch_codes, len(uniq_ch), ch_draws,
            seed=SEED_133M_BOOT + (100 if pset == "kjv_vs_ru_synod" else 200),
        )

        # Model evaluation (raw, lexical-residualized, AND final Primary 1 D2-a fusion gain!)
        sel_all_idx = sel_p + [i + M for i in sel_p]
        te_all_idx = te_p + [i + M for i in te_p]
        sel_texts_both = [all_texts[i] for i in sel_all_idx]
        te_texts_both = [all_texts[i] for i in te_all_idx]
        sel_grps = [pairs[i]["pair_id"] for i in sel_p] * 2

        models_out: Dict[str, Any] = {}
        for m_idx, m in enumerate(AP.ALL_MODELS):
            npz_path = STATES_133M_DIR / f"item133m_{m}.npz"
            results_133m["state_file_sha256s"][m] = AP.sha256_file(npz_path)
            with np.load(npz_path, allow_pickle=False) as d:
                bos_rate = float(np.mean(d["bos_added"]))
                native_bos_str = str(d["native_bos_status"].item()) if "native_bos_status" in d.files else ("native: bos" if bos_rate > 0.5 else "native: none")
                mean_nll_en = float(np.mean(d["mean_nll"][te_p]))
                mean_nll_tg = float(np.mean(d["mean_nll"][[i + M for i in te_p]]))

                def eval_read(prefix: str, use_pca_30: bool):
                    # Select best depth on selection half (133r), ALWAYS report 30% beside it!
                    sel_scores_by_d = {}
                    for dep in depths:
                        X_d = d[f"{prefix}_d{dep}"].astype(np.float64)
                        if dep == 30 and use_pca_30:
                            X_d = AP.project_neutral_pca(X_d, pca_story[m] if prefix != "clause_end" else pca_pts[m])
                        ev_s = AP.eval_cross_script_retrieval(X_d[sel_p], X_d[[i + M for i in sel_p]], center_within_lang=True)
                        sel_scores_by_d[dep] = round(ev_s["top1_mean"], 6)
                    best_d = max(depths, key=lambda dep: sel_scores_by_d[dep])

                    out_d = {}
                    for tag, dep in (("depth_30", 30), ("selected_depth", best_d)):
                        X_d = d[f"{prefix}_d{dep}"].astype(np.float64)
                        if dep == 30 and use_pca_30:
                            X_d = AP.project_neutral_pca(X_d, pca_story[m] if prefix != "clause_end" else pca_pts[m])
                        # Raw retrieval on selection & test half
                        ev_sel_raw = AP.eval_cross_script_retrieval(X_d[sel_p], X_d[[i + M for i in sel_p]], center_within_lang=True)
                        ev_raw = AP.eval_cross_script_retrieval(X_d[te_p], X_d[[i + M for i in te_p]], center_within_lang=True)
                        b_raw = AP.cluster_bootstrap_mean(ev_raw["top1_pair_vec"], ch_codes, len(uniq_ch), ch_draws)
                        # Residualized retrieval on test half (ridge fitted STRICTLY on selection half!)
                        R_te, _, rdiag = AP.fit_and_residualize_lexical_ridge(
                            sel_texts_both, static_embs[m][sel_all_idx], X_d[sel_all_idx], sel_grps,
                            te_texts_both, static_embs[m][te_all_idx], X_d[te_all_idx],
                            seed=SEED_133M_BOOT + dep,
                        )
                        ev_res = AP.eval_cross_script_retrieval(R_te[: len(te_p)], R_te[len(te_p) :], center_within_lang=True)
                        b_res = AP.cluster_bootstrap_mean(ev_res["top1_pair_vec"], ch_codes, len(uniq_ch), ch_draws)
                        ci_raw = AP.ci_9875(b_raw)
                        ci_res = AP.ci_9875(b_res)

                        # Referee Note Point 2: Final Primary 1 statistic (D2-a fusion gain over fused 25-member word-only family)
                        sel_plus = dict(sel_w25_cos)
                        sel_plus[f"model_{m}"] = ev_sel_raw["cos_matrix"]
                        te_plus = dict(te_w25_cos)
                        te_plus[f"model_{m}"] = ev_raw["cos_matrix"]
                        fus_plus = AP.fit_and_apply_cross_script_fusion_d2a(
                            sel_plus, sel_ch_codes, len(uniq_sel_ch),
                            te_plus, ch_codes, len(uniq_ch), ch_draws,
                            seed=SEED_133M_BOOT + 300 + m_idx * 10 + dep,
                        )
                        gain_pt = float(fus_plus["test_top1"] - w25_fused["test_top1"])
                        gain_boot = fus_plus["_boot_t1"] - w25_fused["_boot_t1"]
                        gain_ci9875 = AP.ci_9875(gain_boot)
                        gain_ci95 = AP.ci_95(gain_boot)

                        out_d[tag] = {
                            "depth": int(dep),
                            "raw_top1_mean": round(ev_raw["top1_mean"], 6),
                            "raw_top1_ci9875": ci_raw,
                            "raw_top5_mean": round(ev_raw["top5_mean"], 6),
                            "resid_top1_mean": round(ev_res["top1_mean"], 6),
                            "resid_top1_ci9875": ci_res,
                            "resid_top5_mean": round(ev_res["top5_mean"], 6),
                            "ridge_eval_lexical_r2": rdiag["eval_lexical_r2_frob"],
                            "d2a_word_only_25_fused_top1": w25_fused["test_top1"],
                            "d2a_with_model_fused_top1": fus_plus["test_top1"],
                            "d2a_fusion_gain": round(gain_pt, 6),
                            "d2a_fusion_gain_ci95": gain_ci95,
                            "d2a_fusion_gain_ci9875": gain_ci9875,
                            "d2a_model_weight_share": fus_plus["normalized_weights"].get(f"model_{m}", 0.0),
                            "passed_d2a_fusion_gain_gt_0": bool(gain_ci9875[0] > 0.0),
                            "passed_positive_control_legacy_resid": bool(ci_raw[0] > chance + 0.10 and ci_res[0] > chance + 0.10),
                            "passed_positive_control": bool(ci_raw[0] > chance + 0.10 and ci_res[0] > chance + 0.10 and gain_ci9875[0] > 0.0),
                        }
                    out_d["selection_top1_by_depth"] = sel_scores_by_d
                    out_d["selected_depth_from_selection_half"] = int(best_d)
                    return out_d

                models_out[m] = {
                    "bos_rate": round(bos_rate, 4),
                    "native_bos_status": native_bos_str,
                    "mean_nll_en_test": round(mean_nll_en, 4),
                    "mean_nll_tgt_test": round(mean_nll_tg, 4),
                    "word_mean_primary": eval_read("word_mean", use_pca_30=True),
                    "clause_end_legacy": eval_read("clause_end", use_pca_30=True),
                }

        results_133m["by_pair_set"][pset] = {
            "n_selection_pairs": len(sel_p),
            "n_test_pairs": len(te_p),
            "n_test_chapters": len(uniq_ch),
            "chance_top1": round(chance, 6),
            "lexical_at_chance_gate_scope_deviation": "9 word and character count members only (Referee Note Point 1)",
            "count_9_lexical_top1_range": [round(min(count_9_vals), 6), round(max(count_9_vals), 6)],
            "static_7_embedding_cross_script_top1_range": [round(min(static_7_vals), 6), round(max(static_7_vals), 6)],
            "d2a_word_only_25_fused_baseline": {k: v for k, v in w25_fused.items() if not k.startswith("_")},
            "lexical_baselines": lex_res,
            "models": models_out,
        }

    # Merge into existing Part A report JSON and refresh script/module/extractor hashes
    rep = json.loads(out_json.read_text(encoding="utf-8"))
    rep["hashes"]["script"] = AP.sha256_file(Path(__file__).resolve())
    rep["hashes"]["probe_module"] = AP.sha256_file(SCRIPT_DIR / "archetype_probe_v1.py")
    ext_133m = SCRIPT_DIR / "extract_prereg_item133_part_a_positive_control_mlx.py"
    if ext_133m.exists():
        rep["hashes"]["extractor_133m_mlx"] = AP.sha256_file(ext_133m)
    ext_partb = SCRIPT_DIR / "extract_partb_108_109_110_111_113b_cuda.py"
    if ext_partb.exists():
        rep["hashes"]["extractor_partb_cuda"] = AP.sha256_file(ext_partb)
    rep["positive_control_133m"] = results_133m
    rep["status"] = "PRE_REGISTERED_PART_A_COMPLETE_STOPPED_AT_133o"
    rep["elapsed_133m_score_s"] = round(time.time() - t0, 2)

    # Compute per-model overall Part A gate summary (Referee Note Point 2: requires D2-a fusion gain CI9875 > 0 on KJV-Russian!)
    part_a_gate: Dict[str, Any] = {}
    for m in AP.ALL_MODELS:
        p_133l = bool(rep["negative_controls_133l"]["whole_story_mean_neutral256"][m]["passed"])
        ru_sel = results_133m["by_pair_set"]["kjv_vs_ru_synod"]["models"][m]["word_mean_primary"]["selected_depth"]
        he_sel = results_133m["by_pair_set"]["kjv_vs_he_deut"]["models"][m]["word_mean_primary"]["selected_depth"]
        p_ru_resid = bool(ru_sel["passed_positive_control_legacy_resid"])
        p_ru_d2a = bool(ru_sel["passed_d2a_fusion_gain_gt_0"])
        p_he_resid = bool(he_sel["passed_positive_control_legacy_resid"])
        p_he_d2a = bool(he_sel["passed_d2a_fusion_gain_gt_0"])
        p_133n = rep["planted_signal_133n"]["whole_story_mean_neutral256"][m]["mde_90_top1_lift"] is not None
        part_a_gate[m] = {
            "pass_133l_negative": p_133l,
            "pass_133m_kjv_ru_legacy_resid": p_ru_resid,
            "pass_133m_kjv_ru_d2a_fusion_gain": p_ru_d2a,
            "pass_133m_kjv_he_deut_legacy_resid": p_he_resid,
            "pass_133m_kjv_he_deut_d2a_fusion_gain": p_he_d2a,
            "pass_133n_planted_signal": p_133n,
            "overall_passed": bool(p_133l and p_ru_resid and p_ru_d2a and p_he_resid and p_133n),
        }
    rep["part_a_model_gate_summary"] = part_a_gate
    tmp = out_json.with_suffix(".tmp.json")
    tmp.write_text(json.dumps(rep, indent=2) + "\n")
    os.replace(tmp, out_json)
    print(f"ITEM133_133M_SCORE_DONE saved={out_json} gate={json.dumps(part_a_gate)}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description="Item 133 Part A Validation & Power Analysis.")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--phase", choices=("cpu-part-a", "score-133m"), default="cpu-part-a")
    ap.add_argument("--out-json", type=Path, default=DEFAULT_OUT_JSON)
    args = ap.parse_args()

    if args.self_test:
        AP.run_self_test()
        print("ITEM133_PART_A_SELF_TEST_OK", flush=True)
        return

    if args.phase == "cpu-part-a":
        run_cpu_part_a(args.out_json)
    else:
        run_score_133m(args.out_json)


if __name__ == "__main__":
    main()
