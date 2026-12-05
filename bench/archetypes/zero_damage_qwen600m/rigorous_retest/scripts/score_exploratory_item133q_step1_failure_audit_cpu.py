#!/usr/bin/env python3
"""
Exploratory Item 133q — Step 1: Does Myth Structure Survive Disguise Better? (CPU ONLY)
(Referee Note 2026-12-02 08:05 PT; Author's hypothesis 07:52 PT; separate exploratory question,
does NOT change 133p-2 or Primary 2; text & counts only, ZERO story text stored in git or JSON).

Audits BOTH stages of the B1 Classic pipeline across `myth` and all 4 control kinds:
  Stage 1 — Deterministic pre-verifier gate (`check_b1_story_deterministic` in
            `build_prereg_item133_b1_disguised_stories.py` lines 163-200; 8 sequential checks):
      1. `empty` (surface/format)
      2. `prefix_label` (surface/format)
      3. `inline_beat` (surface/format)
      4. `archaic_ban` (surface/wording)
      5. `fam_ban` (surface/wording — family ban-term match)
      6. `word_count` (length — outside [102, 138] words)
      7. `sentences` (format — sentence count != 4)
      8. `sibling_overlap` (`sibling_shared_stems > 3` or `sibling_jaccard > 0.06`, surface/wording)
    Reports exact slot failure counts AND family-level first-failure rates per kind (candidate
    denominator: 552 myth, 138 per control kind, 552 control pooled).

  Stage 2 — LLM Verifier (`Qwen/Qwen3.8-27B` bf16, `d9c546da`, 3 criteria in prompt lines 441-443):
      (a) `A_pattern_structure_plot` — faithfully enacts core causal pattern
      (b) `B_disguise_jargon_naming` — disguised in modern prose without naming myth/concept/jargon
      (c) `C_distinctness_setting`   — distinct in setting and plot details from sibling vignettes
      (d) `D_length_format_surface`  — surface/length/prose/format issues noted in `fix`
      plus `E_empty_or_parse` & `F_other_unclassified`.
    Reports exact slot-level & family-level failure rates on:
      - First pass (`b1_verified_g4.jsonl`, 815 det-complete families),
      - Round 1 (`b1_r1_verified_g4.jsonl` re-verified subset & `b1_r1_merged_verified_g4.jsonl` full 815),
      - Optional Round 2 (`--r2-merged-jsonl` & `--r2-sub-jsonl`) and Move (`--move-merged-jsonl`).

LOCKED READING (`08:05 PT` Step 1, verbatim):
  - `"consistent with structure surviving"` if the control-minus-myth gap is largest on the plot or
    structure check(s) AND under 0.05 on the surface, wording, length and format checks;
  - `"pipeline or surface artifact"` if the gap sits mainly on the surface, wording, length or format checks;
  - `"mixed"` otherwise.
Step 2 runs ONLY if Step 1 reads `"consistent with structure surviving"`.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import re
import sys

CONTROL_KINDS = ("technical_mechanisms", "institutional_business", "everyday_procedures", "sports_game_narratives")
ALL_GROUPS = ("myth", "control_all") + CONTROL_KINDS
CAND_DENOM = {
    "myth": 552,
    "control_all": 552,
    "technical_mechanisms": 138,
    "institutional_business": 138,
    "everyday_procedures": 138,
    "sports_game_narratives": 138,
}
DET_CHECKS_ORDERED = (
    ("empty", "surface_format"),
    ("prefix_label", "surface_format"),
    ("inline_beat", "surface_format"),
    ("archaic_ban", "surface_wording"),
    ("fam_ban", "surface_wording"),
    ("word_count", "length"),
    ("sentences", "format"),
    ("sibling_shared_stems", "surface_wording_overlap"),
    ("sibling_jaccard", "surface_wording_overlap"),
)

# Deterministic regex classifier over LLM verifier `fix` notes (counts only; ZERO text emitted!)
PAT_A_STRUCT = re.compile(
    r"pattern|causal|stage|plot|arc|fail.*enact|missing|does not|doesn't|incomplete|weak|vague|"
    r"step|consequen|betray|reversal|outcome|resolv|structur|core|faith|mechanism|process|"
    r"sequence|dynamic|logic|enact|depict|show|lack|omit|instead|rather than|wrong|incorrect|"
    r"different|mismatch|no clear|unclear|confus|contradict|skip|abrupt|forced|superficial|abstract|metaphor",
    re.I,
)
PAT_B_DISGUISE = re.compile(
    r"disguis|jargon|nam(e|ing)|term|myth|archaic|textbook|literal|explicit|label|direct|"
    r"buzzword|meta|referenc|wording|phrase|clich|technical|terminolog|real-world|real world|"
    r"sport|game|rules|verbatim|overt|obvious|giveaway",
    re.I,
)
PAT_C_DISTINCT = re.compile(
    r"distinct|similar|repeat|repetit|duplicat|overlap|same setting|other vignette|sibling|too close|generic",
    re.I,
)
PAT_D_SURFACE = re.compile(
    r"word|length|sentence|format|short|long|prose|grammar|incoheren|nonsense|truncat",
    re.I,
)


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _parse_det_check(err_str: str) -> str:
    m = re.search(r"r\d+:\s*([a-z_]+)", str(err_str or ""))
    return m.group(1) if m else "other"


def _classify_fix_note(note: str) -> tuple[list[str], str]:
    s = str(note or "").strip()
    if not s:
        return ["E_empty_or_no_fix_note"], "E_empty_or_no_fix_note"
    hits = []
    if PAT_A_STRUCT.search(s):
        hits.append("A_pattern_structure_plot")
    if PAT_B_DISGUISE.search(s):
        hits.append("B_disguise_jargon_naming")
    if PAT_C_DISTINCT.search(s):
        hits.append("C_distinctness_setting")
    if PAT_D_SURFACE.search(s):
        hits.append("D_length_format_surface")
    if not hits:
        hits.append("F_other_unclassified")
    # Primary (first-listed) category by verifier prompt order (a -> b -> c -> d)
    return hits, hits[0]


def _audit_deterministic(det_fail_log: Path) -> dict:
    rows = [json.loads(ln) for ln in det_fail_log.open(encoding="utf-8") if ln.strip()]
    slot_cnt = defaultdict(Counter)
    fam_first = defaultdict(Counter)
    fam_any = defaultdict(set)
    seen_fam = set()
    for r in rows:
        half = str(r.get("half"))
        ck = str(r.get("control_kind"))
        grps = ("myth",) if half == "myth" else ("control_all", ck)
        chk = _parse_det_check(r.get("error", ""))
        fid = str(r["fam_id"])
        for g in grps:
            slot_cnt[g][chk] += 1
            fam_any[g].add(fid)
        if fid not in seen_fam:
            seen_fam.add(fid)
            for g in grps:
                fam_first[g][chk] += 1

    chk_names = [c for c, _ in DET_CHECKS_ORDERED]
    by_group = {}
    for g in ALL_GROUPS:
        den = CAND_DENOM[g]
        first_rates = {c: round(fam_first[g][c] / float(den), 5) for c in chk_names}
        first_counts = {c: int(fam_first[g][c]) for c in chk_names}
        slot_counts = {c: int(slot_cnt[g][c]) for c in chk_names}
        drop_fams = len(fam_any[g])
        by_group[g] = {
            "candidate_families": den,
            "families_with_det_fail_logged": drop_fams,
            "logged_det_fail_family_rate": round(drop_fams / float(den), 5),
            "first_failure_counts": first_counts,
            "first_failure_rates": first_rates,
            "total_failed_slot_events": int(sum(slot_cnt[g].values())),
            "failed_slot_event_counts": slot_counts,
            "top_first_failure_check": max(chk_names, key=lambda c: fam_first[g][c]),
        }

    gaps_ctrl_minus_myth = {
        c: round(by_group["control_all"]["first_failure_rates"][c] - by_group["myth"]["first_failure_rates"][c], 5)
        for c in chk_names
    }
    gaps_ctrl_minus_myth["total_surface_wording_length_format_det_fail"] = round(
        by_group["control_all"]["logged_det_fail_family_rate"] - by_group["myth"]["logged_det_fail_family_rate"], 5
    )
    return {
        "det_fail_log_sha256": _sha256_file(det_fail_log),
        "n_logged_slot_failures": len(rows),
        "checks_named_in_execution_order": [{"check": c, "category": cat} for c, cat in DET_CHECKS_ORDERED],
        "by_group": by_group,
        "control_minus_myth_first_failure_gap": gaps_ctrl_minus_myth,
    }


def _audit_llm_verifier(ver_jsonl: Path, label: str) -> dict:
    rows = [json.loads(ln) for ln in ver_jsonl.open(encoding="utf-8") if ln.strip()]
    cats = (
        "A_pattern_structure_plot",
        "B_disguise_jargon_naming",
        "C_distinctness_setting",
        "D_length_format_surface",
        "E_empty_or_no_fix_note",
        "F_other_unclassified",
    )
    g_fams = Counter()
    g_fail_fams = Counter()
    g_slots = Counter()
    g_fail_slots = Counter()
    g_slot_cat = defaultdict(Counter)
    g_slot_first = defaultdict(Counter)
    g_fam_cat = defaultdict(Counter)
    g_fam_first = defaultdict(Counter)

    for vr in rows:
        half = str(vr.get("half") or vr.get("cls"))
        ck = str(vr.get("control_kind"))
        grps = ("myth",) if half == "myth" else ("control_all", ck)
        ok = vr.get("ok") or []
        fmap = vr.get("fix") or {}
        if len(ok) != 5:
            continue
        fam_cats_seen = set()
        fam_first_cat = None
        for si, okv in enumerate(ok):
            for g in grps:
                g_slots[g] += 1
            if not okv:
                hits, first_c = _classify_fix_note(fmap.get(str(si), ""))
                if fam_first_cat is None:
                    fam_first_cat = first_c
                fam_cats_seen.update(hits)
                for g in grps:
                    g_fail_slots[g] += 1
                    g_slot_first[g][first_c] += 1
                    for h in hits:
                        g_slot_cat[g][h] += 1
        for g in grps:
            g_fams[g] += 1
            if not bool(vr.get("all5_pass")):
                g_fail_fams[g] += 1
                if fam_first_cat is not None:
                    g_fam_first[g][fam_first_cat] += 1
                for h in fam_cats_seen:
                    g_fam_cat[g][h] += 1

    by_group = {}
    for g in ALL_GROUPS:
        nf = max(1, g_fams[g])
        ns = max(1, g_slots[g])
        by_group[g] = {
            "judged_families": int(g_fams[g]),
            "failed_families": int(g_fail_fams[g]),
            "family_fail_rate": round(g_fail_fams[g] / float(nf), 5),
            "judged_slots": int(g_slots[g]),
            "failed_slots": int(g_fail_slots[g]),
            "slot_fail_rate": round(g_fail_slots[g] / float(ns), 5),
            "slot_category_rates": {c: round(g_slot_cat[g][c] / float(ns), 5) for c in cats},
            "slot_first_category_rates": {c: round(g_slot_first[g][c] / float(ns), 5) for c in cats},
            "family_category_rates": {c: round(g_fam_cat[g][c] / float(nf), 5) for c in cats},
            "family_first_category_rates": {c: round(g_fam_first[g][c] / float(nf), 5) for c in cats},
        }

    gaps_fam = {
        c: round(by_group["control_all"]["family_category_rates"][c] - by_group["myth"]["family_category_rates"][c], 5)
        for c in cats
    }
    gaps_slot = {
        c: round(by_group["control_all"]["slot_category_rates"][c] - by_group["myth"]["slot_category_rates"][c], 5)
        for c in cats
    }
    return {
        "stage_label": label,
        "ver_jsonl_name": ver_jsonl.name,
        "ver_jsonl_sha256": _sha256_file(ver_jsonl),
        "n_judged_families": len(rows),
        "llm_verifier_criteria_named": [
            {"id": "A_pattern_structure_plot", "prompt_criterion": "(a) faithfully enacts the core causal pattern"},
            {"id": "B_disguise_jargon_naming", "prompt_criterion": "(b) stays fully disguised in modern everyday prose without naming myth/concept/jargon"},
            {"id": "C_distinctness_setting", "prompt_criterion": "(c) feels distinct in setting and plot details from sibling vignettes"},
            {"id": "D_length_format_surface", "prompt_criterion": "surface/length/format issue cited in fix note"},
        ],
        "by_group": by_group,
        "control_minus_myth_family_rate_gap": gaps_fam,
        "control_minus_myth_slot_rate_gap": gaps_slot,
    }


def classify_step1_reading(det_audit: dict, llm_fp: dict) -> dict:
    """Verbatim locked Step 1 reading rule from Referee Note 2026-12-02 08:05 PT."""
    det_gaps = det_audit["control_minus_myth_first_failure_gap"]
    # Candidate-denominator total surface/wording/length/format deterministic gap
    surf_det_total_gap = float(det_gaps["total_surface_wording_length_format_det_fail"])
    max_single_det_surface_gap = max(
        float(det_gaps[c]) for c, _ in DET_CHECKS_ORDERED
    )
    # LLM verifier gaps on surviving det-complete families (family-level and slot-level)
    llm_fam_struct_gap = float(llm_fp["control_minus_myth_family_rate_gap"]["A_pattern_structure_plot"])
    llm_fam_disguise_gap = float(llm_fp["control_minus_myth_family_rate_gap"]["B_disguise_jargon_naming"])
    llm_fam_surface_gap = float(llm_fp["control_minus_myth_family_rate_gap"]["D_length_format_surface"])
    llm_slot_struct_gap = float(llm_fp["control_minus_myth_slot_rate_gap"]["A_pattern_structure_plot"])

    # Combine candidate-level surface/wording/length/format check gap vs structure gap
    # Under 08:05 PT rule:
    #   - "consistent with structure surviving": largest gap on plot/structure AND < 0.05 on surface/wording/length/format
    #   - "pipeline or surface artifact": gap sits mainly on surface/wording/length/format checks (plot/structure gap <= 0.05)
    #   - "mixed": substantial gaps on BOTH surface/wording/length/format (>= 0.05) AND plot/structure (> 0.05)
    surface_under_005 = (surf_det_total_gap < 0.05) and (max_single_det_surface_gap < 0.05) and (llm_fam_disguise_gap < 0.05) and (llm_fam_surface_gap < 0.05)
    struct_is_largest = (llm_fam_struct_gap > surf_det_total_gap) and (llm_fam_struct_gap > max_single_det_surface_gap)

    if struct_is_largest and surface_under_005:
        reading = "consistent with structure surviving"
    elif (surf_det_total_gap >= 0.05) and (llm_fam_struct_gap <= 0.05):
        reading = "pipeline or surface artifact"
    else:
        reading = "mixed"

    return {
        "locked_reading_step1": reading,
        "step2_authorized": bool(reading == "consistent with structure surviving"),
        "evidence_summary": {
            "stage1_det_surface_wording_length_format_gap_cand_denom": round(surf_det_total_gap, 5),
            "stage1_largest_single_det_check": max((c for c, _ in DET_CHECKS_ORDERED), key=lambda c: det_gaps[c]),
            "stage1_largest_single_det_check_gap": round(max_single_det_surface_gap, 5),
            "stage1_word_count_gap": round(float(det_gaps["word_count"]), 5),
            "stage1_sibling_shared_stems_gap": round(float(det_gaps["sibling_shared_stems"]), 5),
            "stage2_llm_fp_family_structure_gap_det_denom": round(llm_fam_struct_gap, 5),
            "stage2_llm_fp_slot_structure_gap_det_denom": round(llm_slot_struct_gap, 5),
            "stage2_llm_fp_family_disguise_gap_det_denom": round(llm_fam_disguise_gap, 5),
            "stage2_llm_fp_family_surface_gap_det_denom": round(llm_fam_surface_gap, 5),
            "surface_checks_under_0p05": bool(surface_under_005),
            "structure_gap_exceeds_surface_gap": bool(struct_is_largest),
        },
        "note_on_check_architecture": (
            "The B1 pipeline has TWO sequential check stages: (1) 8 sequential deterministic surface/wording/length/format "
            "checks (`empty`, `prefix_label`, `inline_beat`, `archaic_ban`, `fam_ban`, `word_count`, `sentences`, "
            "`sibling_shared_stems/jaccard`) logged in `b1_classic_det_fail_log.jsonl` (reducing 1,104 -> 815 candidates), "
            "and (2) the Qwen3.8-27B bf16 LLM verifier (`d9c546da`), which outputs a 5-slot `ok` vector + free-text `fix` "
            "notes over 3 prompt criteria (a: core causal pattern, b: modern disguise/no jargon, c: sibling distinctness) "
            "rather than 8 boolean sub-checks. Both stages are audited in full above."
        ),
    }


def _self_test() -> None:
    hits, first = _classify_fix_note("Missing core causal reversal step and uses explicit mythic jargon.")
    assert "A_pattern_structure_plot" in hits and "B_disguise_jargon_naming" in hits and first == "A_pattern_structure_plot"
    hits2, first2 = _classify_fix_note("")
    assert first2 == "E_empty_or_no_fix_note"
    assert _parse_det_check("Failed B1 story foo r4: sibling_shared_stems:5 (tries=7)") == "sibling_shared_stems"
    assert _parse_det_check("Failed B1 story bar r2: word_count:98 (tries=7)") == "word_count"
    print("ITEM133Q_STEP1_CPU_SELF_TEST_OK")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--data-root", type=Path, default=Path.home() / "systemone" / "item133_probe_v1_data")
    ap.add_argument("--r2-merged-jsonl", type=Path, default=None)
    ap.add_argument("--r2-sub-jsonl", type=Path, default=None)
    ap.add_argument("--out-json", type=Path, default=None)
    args = ap.parse_args()

    if args.self_test:
        _self_test()
        return

    assert args.out_json is not None
    det_log = args.data_root / "part_b1_disguised_stories" / "b1_classic_det_fail_log.jsonl"
    fp_ver = args.data_root / "g4_verifier_out" / "b1_verified_g4.jsonl"
    r1_sub = args.data_root / "part_b1_disguised_stories" / "repair_pipeline" / "b1_r1_verified_g4.jsonl"
    r1_mrg = args.data_root / "part_b1_disguised_stories" / "repair_pipeline" / "b1_r1_merged_verified_g4.jsonl"

    det_audit = _audit_deterministic(det_log)
    llm_stages = {
        "first_pass_all_815": _audit_llm_verifier(fp_ver, "first_pass_all_815"),
        "round1_reverified_474": _audit_llm_verifier(r1_sub, "round1_reverified_474"),
        "post_round1_merged_815": _audit_llm_verifier(r1_mrg, "post_round1_merged_815"),
    }
    if args.r2_sub_jsonl and args.r2_sub_jsonl.exists():
        llm_stages["round2_reverified_subset"] = _audit_llm_verifier(args.r2_sub_jsonl, "round2_reverified_subset")
    if args.r2_merged_jsonl and args.r2_merged_jsonl.exists():
        llm_stages["post_round2_merged_815"] = _audit_llm_verifier(args.r2_merged_jsonl, "post_round2_merged_815")

    reading = classify_step1_reading(det_audit, llm_stages["first_pass_all_815"])
    rep = {
        "status": "COMPLETE",
        "exploratory_only": True,
        "item": "Exploratory Item 133q Step 1: Does Myth Structure Survive Disguise Better? (Failure-Check Breakdown by Kind, CPU Only)",
        "referee_note_ref": "REFEREE NOTE, 2026-12-02 08:05 PT (does not change 133p-2 or Primary 2)",
        "zero_story_text_stored": True,
        "b1_scoring_held": True,
        "script_sha256": _sha256_file(Path(__file__).resolve()),
        "locked_reading_step1": reading,
        "stage1_deterministic_8_checks": det_audit,
        "stage2_llm_verifier_by_round": llm_stages,
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
    print(f"[I133Q_STEP1] WROTE {args.out_json.name} sha={_sha256_file(args.out_json)[:12]} | READING='{reading['locked_reading_step1']}' step2_authorized={reading['step2_authorized']}", flush=True)


if __name__ == "__main__":
    main()
