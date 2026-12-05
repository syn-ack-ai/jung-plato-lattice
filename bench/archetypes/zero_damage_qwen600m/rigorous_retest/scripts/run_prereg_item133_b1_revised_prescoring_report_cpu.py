#!/usr/bin/env python3
"""
Pre-Registered Item 133 B1 Classic — Revised Post-Move Half Pre-Scoring Report (CPU ONLY).

STATUS: PRE-SCORING TEXT & COUNTS ONLY — ZERO NEURAL FORWARD PASSES; ZERO STORY TEXT STORED;
B1 NEURAL SCORING REMAINS STRICTLY HELD UNTIL AUTHOR REPLIES TO THIS REPORT.

Reports:
  1. Final post-`move` G4-verified counts (`b1_move_merged_verified_g4.jsonl`, `523 / 815` det-complete
     families = `64.17%`), stage-by-stage progression (`First pass -> R1 -> R2 -> move`), provenance
     cohort breakdown (clean first-pass vs pilot-repaired vs R1 vs R2 vs move), and pilot-inclusive
     remaining cap ceilings (`0` families remain repairable under the registered 2-round + 2-move cap).
  2. Pre-registered `133p-2` acceptance-rate gap on BOTH denominators (`candidate 552/half` AND
     `det-complete 456 myth / 359 control`, pooled & unweighted 4-kind mean), per kind (`myth` and
     all 4 control kinds).
  3. Exact registered 25-member fused word-only family retrieval (`5-fold` nested family-grouped CV,
     10k family-cluster bootstrap 95% & 98.75% CIs) + length-only & single-word top-1 cues on the
     `523` accepted B1 families (`323` myth, `200` pooled control, matched-F=200 myth, equal-4x31=124
     control + matched-F=124 myth, and each of the 4 control kinds separately + matched-F myth).
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import sys
import time
from typing import Any, Dict, List, Sequence

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import archetype_probe_v1 as AP
import run_prereg_item133_prescoring_text_report_cpu as P133

CONTROL_KINDS = P133.CONTROL_KINDS
ALL_KINDS = ("myth",) + CONTROL_KINDS
CAND_BY_KIND = {"myth": 552, **{ck: 138 for ck in CONTROL_KINDS}}


def _kind_of(r: Dict[str, Any]) -> str:
    if r.get("half") == "myth" or r.get("cls") == "myth":
        return "myth"
    return str(r.get("control_kind") or "unknown")


def _length_cue_loro_top1(texts: Sequence[str], fam_codes: np.ndarray, F: int, seed: int, n_boot: int = 10000) -> Dict[str, Any]:
    """Length-only LORO family retrieval cue (1D word count -> negative L1 distance to family leave-one-out mean)."""
    wc = np.array([len(t.split()) for t in texts], dtype=np.float64)
    N = len(wc)
    counts = np.bincount(fam_codes, minlength=F).astype(np.float64)
    sums = np.bincount(fam_codes, weights=wc, minlength=F)
    sims = np.empty((N, F), dtype=np.float64)
    for i in range(N):
        fi = int(fam_codes[i])
        means = sums / np.maximum(1.0, counts)
        means[fi] = (sums[fi] - wc[i]) / max(1.0, counts[fi] - 1.0)
        sims[i] = -np.abs(wc[i] - means)
    hits = (np.argmax(sims, axis=1) == fam_codes).astype(np.float64)
    draws = AP.make_cluster_bootstrap_draws(F, n_boot=n_boot, seed=seed)
    b = AP.cluster_bootstrap_mean(hits, fam_codes, F, draws)
    return {
        "top1": round(float(hits.mean()), 5),
        "ci95": [round(float(x), 5) for x in AP.ci_95(b)],
        "ci9875": [round(float(x), 5) for x in AP.ci_9875(b)],
        "mean_words": round(float(wc.mean()), 2),
        "sd_words": round(float(wc.std(ddof=1)), 2) if N > 1 else 0.0,
    }


def _eval_family_group(
    fam_list: List[List[Dict[str, Any]]],
    embed_specs: Dict[str, Dict[str, Any]],
    seed: int,
) -> Dict[str, Any]:
    texts = [s["text"] for grp in fam_list for s in grp]
    fam_codes = np.array([fi for fi, grp in enumerate(fam_list) for _ in grp], dtype=np.int32)
    F = len(fam_list)
    res25 = P133._eval_b1_subset_25member(texts, fam_codes, F, embed_specs, seed=seed)
    len_cue = _length_cue_loro_top1(texts, fam_codes, F, seed=seed + 7)
    jacc = P133._mean_within_group_jaccard([[s["text"] for s in grp] for grp in fam_list])
    res25["length_cue_only"] = len_cue
    res25["within_family_content_stem_jaccard"] = jacc
    return res25


def _self_test() -> None:
    rng = np.random.default_rng(13371)
    fc = np.repeat(np.arange(6), 5).astype(np.int32)
    txts = [" ".join(["w"] * int(10 + 4 * f + rng.integers(0, 2))) for f in fc]
    lc = _length_cue_loro_top1(txts, fc, 6, seed=13371, n_boot=200)
    assert lc["top1"] > 0.50, lc
    print(f"ITEM133_B1_REVISED_PRESCORING_SELF_TEST_OK len_t1={lc['top1']:.4f}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--data-root", type=Path, default=Path.home() / "systemone" / "item133_probe_v1_data")
    ap.add_argument(
        "--out-json",
        type=Path,
        default=SCRIPT_DIR.parent / "v4_reasoning_unlock" / "prereg_item133_b1_revised_postmove_prescoring_report.json",
    )
    args = ap.parse_args()

    if args.self_test:
        _self_test()
        return

    t0 = time.time()
    b1_dir = args.data_root / "part_b1_disguised_stories"
    rp = b1_dir / "repair_pipeline"
    fp_ver_p = args.data_root / "g4_verifier_out" / "b1_verified_g4.jsonl"
    r1_ver_p = rp / "b1_r1_merged_verified_g4.jsonl"
    r2_ver_p = rp / "b1_r2_merged_verified_g4.jsonl"
    mv_ver_p = rp / "b1_move_merged_verified_g4.jsonl"
    mv_only_p = rp / "b1_move_verified_g4.jsonl"
    mv_raw_p = rp / "b1_move_repaired.jsonl"
    mv_sum_p = rp / "b1_move_repair_summary.json"

    for p in (fp_ver_p, r1_ver_p, r2_ver_p, mv_ver_p, mv_only_p, mv_raw_p, mv_sum_p):
        assert p.exists(), f"Missing required file: {p}"

    fp_rows = [json.loads(l) for l in fp_ver_p.read_text(encoding="utf-8").splitlines() if l.strip()]
    r1_rows = [json.loads(l) for l in r1_ver_p.read_text(encoding="utf-8").splitlines() if l.strip()]
    r2_rows = [json.loads(l) for l in r2_ver_p.read_text(encoding="utf-8").splitlines() if l.strip()]
    mv_rows = [json.loads(l) for l in mv_ver_p.read_text(encoding="utf-8").splitlines() if l.strip()]
    stories_all = [json.loads(l) for l in mv_raw_p.read_text(encoding="utf-8").splitlines() if l.strip()]
    mv_sum = json.loads(mv_sum_p.read_text(encoding="utf-8"))
    spend = json.loads((args.data_root / "openrouter_spend_ledger.json").read_text(encoding="utf-8"))
    parity48 = json.loads((args.data_root / "g4_verifier_out" / "verifier_parity48_report.json").read_text(encoding="utf-8"))

    # Stage 1 v2 pilot-repaired family IDs (from b1_verified.jsonl if present)
    pilot_ver_p = b1_dir / "b1_verified.jsonl"
    pilot_fids = set()
    if pilot_ver_p.exists():
        for ln in pilot_ver_p.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                rr = json.loads(ln)
                pilot_fids.add(str(rr.get("fam_id") or rr.get("family_id") or ""))

    fp_pass = {r["fam_id"] for r in fp_rows if r["all5_pass"]}
    r1_pass = {r["fam_id"] for r in r1_rows if r["all5_pass"]}
    r2_pass = {r["fam_id"] for r in r2_rows if r["all5_pass"]}
    mv_pass = {r["fam_id"] for r in mv_rows if r["all5_pass"]}
    assert fp_pass <= r1_pass <= r2_pass <= mv_pass, "Pass sets must be nested monotone!"

    # Provenance cohort counts per kind
    cohorts_by_kind = {k: Counter() for k in ALL_KINDS}
    det_by_kind = Counter()
    pass_by_kind = Counter()
    for r in mv_rows:
        k = _kind_of(r)
        fid = r["fam_id"]
        det_by_kind[k] += 1
        if r["all5_pass"]:
            pass_by_kind[k] += 1
            if fid in fp_pass:
                if fid in pilot_fids:
                    cohorts_by_kind[k]["accepted_fp_pilot_subset"] += 1
                else:
                    cohorts_by_kind[k]["accepted_fp_clean"] += 1
            elif fid in r1_pass:
                cohorts_by_kind[k]["accepted_in_r1"] += 1
            elif fid in r2_pass:
                cohorts_by_kind[k]["accepted_in_r2"] += 1
            else:
                cohorts_by_kind[k]["accepted_in_move"] += 1
        else:
            cohorts_by_kind[k]["still_failing_cap_exhausted"] += 1

    # Stage progression table
    def _stage_stats(rows_s: List[Dict[str, Any]]) -> Dict[str, Any]:
        c_p = Counter(_kind_of(r) for r in rows_s if r["all5_pass"])
        c_d = Counter(_kind_of(r) for r in rows_s)
        mp, md = c_p["myth"], c_d["myth"]
        cp = sum(c_p[k] for k in CONTROL_KINDS)
        cd = sum(c_d[k] for k in CONTROL_KINDS)
        ctrl_unw_det = float(np.mean([c_p[k] / float(c_d[k]) for k in CONTROL_KINDS]))
        return {
            "total_pass": int(mp + cp),
            "total_det": int(md + cd),
            "myth_pass": int(mp),
            "control_pass": int(cp),
            "by_kind_pass": {k: int(c_p[k]) for k in ALL_KINDS},
            "cand_denom_myth_rate": round(mp / 552.0, 5),
            "cand_denom_ctrl_rate": round(cp / 552.0, 5),
            "cand_denom_gap_myth_minus_ctrl": round(mp / 552.0 - cp / 552.0, 5),
            "det_denom_myth_rate": round(mp / float(md), 5),
            "det_denom_ctrl_pooled_rate": round(cp / float(cd), 5),
            "det_denom_gap_pooled": round(mp / float(md) - cp / float(cd), 5),
            "det_denom_ctrl_unweighted_mean_rate": round(ctrl_unw_det, 5),
            "det_denom_gap_unweighted_mean": round(mp / float(md) - ctrl_unw_det, 5),
        }

    progression = {
        "first_pass": _stage_stats(fp_rows),
        "post_r1": _stage_stats(r1_rows),
        "post_r2": _stage_stats(r2_rows),
        "post_move_final": _stage_stats(mv_rows),
    }

    # Detailed post-move 133p-2 per kind + cap ceilings
    mp_f, md_f = pass_by_kind["myth"], det_by_kind["myth"]
    cp_f = sum(pass_by_kind[k] for k in CONTROL_KINDS)
    cd_f = sum(det_by_kind[k] for k in CONTROL_KINDS)
    by_kind_133p2 = {}
    for k in ALL_KINDS:
        p, d, c = pass_by_kind[k], det_by_kind[k], CAND_BY_KIND[k]
        by_kind_133p2[k] = {
            "accepted": int(p),
            "det_complete": int(d),
            "candidates": int(c),
            "rate_over_det": round(p / float(d), 5),
            "rate_over_cand": round(p / float(c), 5),
            "myth_minus_kind_det": round(mp_f / float(md_f) - p / float(d), 5) if k != "myth" else 0.0,
            "myth_minus_kind_cand": round(mp_f / 552.0 - p / float(c), 5) if k != "myth" else 0.0,
            "clears_ge_30_families": bool(p >= 30),
            "remaining_repairable_under_cap": 0,
            "provenance_cohorts": dict(cohorts_by_kind[k]),
        }

    # Group accepted stories by fam_id & kind for 25-member word-only baselines
    stories_by_fid: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for s in stories_all:
        stories_by_fid[str(s["fam_id"])].append(s)

    acc_fams_by_kind: Dict[str, List[List[Dict[str, Any]]]] = {k: [] for k in ALL_KINDS}
    for r in mv_rows:
        if r["all5_pass"]:
            fid = str(r["fam_id"])
            grp = sorted(stories_by_fid[fid], key=lambda x: int(x.get("slot", 0)))
            assert len(grp) == 5, f"{fid}: expected 5 slots, got {len(grp)}"
            acc_fams_by_kind[_kind_of(r)].append(grp)

    embed_specs = AP.resolve_model_embed_specs()
    assert len(embed_specs) == 7
    print(f"[B1_REV_PRESCORE] Computing 25-member word-only baselines on 523 post-move accepted families...", flush=True)

    myth_all = acc_fams_by_kind["myth"]  # 323
    ctrl_all = [g for ck in CONTROL_KINDS for g in acc_fams_by_kind[ck]]  # 200
    rng_m = np.random.default_rng(133523)

    def _sample_myth(n_f: int, tag_seed: int) -> List[List[Dict[str, Any]]]:
        idx = np.sort(np.random.default_rng(tag_seed).choice(len(myth_all), size=n_f, replace=False))
        return [myth_all[int(i)] for i in idx.tolist()]

    min_ck = min(len(acc_fams_by_kind[ck]) for ck in CONTROL_KINDS)  # 31
    ctrl_eq4 = []
    for ci, ck in enumerate(CONTROL_KINDS):
        idx = np.sort(np.random.default_rng(133600 + ci).choice(len(acc_fams_by_kind[ck]), size=min_ck, replace=False))
        ctrl_eq4.extend(acc_fams_by_kind[ck][int(i)] for i in idx.tolist())

    word_baselines: Dict[str, Any] = {}
    word_baselines["myth_all_323"] = _eval_family_group(myth_all, embed_specs, seed=133501)
    word_baselines["control_pooled_200"] = _eval_family_group(ctrl_all, embed_specs, seed=133511)
    word_baselines["myth_matched_F200"] = _eval_family_group(_sample_myth(len(ctrl_all), 133521), embed_specs, seed=133521)
    word_baselines[f"control_equal4x{min_ck}_{4*min_ck}"] = _eval_family_group(ctrl_eq4, embed_specs, seed=133531)
    word_baselines[f"myth_matched_F{4*min_ck}"] = _eval_family_group(_sample_myth(4 * min_ck, 133541), embed_specs, seed=133541)

    per_kind_baselines = {}
    for ci, ck in enumerate(CONTROL_KINDS):
        f_k = len(acc_fams_by_kind[ck])
        per_kind_baselines[ck] = {
            "control_kind": _eval_family_group(acc_fams_by_kind[ck], embed_specs, seed=133550 + ci * 20),
            "myth_matched_same_F": _eval_family_group(_sample_myth(f_k, 133560 + ci * 20), embed_specs, seed=133560 + ci * 20),
        }
        print(
            f"  [B1_REV] {ck:24s} F={f_k:3d}: ctrl_25={per_kind_baselines[ck]['control_kind']['fused_25member_5fold']['top1']:.4f} "
            f"| myth_matchF_25={per_kind_baselines[ck]['myth_matched_same_F']['fused_25member_5fold']['top1']:.4f}",
            flush=True,
        )

    rep = {
        "status": "REVISED_POST_MOVE_PRE_SCORING_REPORT_READY_B1_SCORING_HELD",
        "item": "Item 133 B1 Classic — Revised Post-Move Half Pre-Scoring Report (Final Counts, 133p-2 Both Denominators, Cap Ceilings, & 25-Member Word-Only Baselines)",
        "zero_story_text_stored": True,
        "zero_neural_forward_passes": True,
        "b1_scoring_held_until_author_replies": True,
        "script_sha256": AP.sha256_file(Path(__file__).resolve()),
        "input_hashes": {
            "first_pass_ver_sha256": AP.sha256_file(fp_ver_p),
            "r1_merged_ver_sha256": AP.sha256_file(r1_ver_p),
            "r2_merged_ver_sha256": AP.sha256_file(r2_ver_p),
            "move_only_ver_sha256": AP.sha256_file(mv_only_p),
            "move_merged_ver_sha256": AP.sha256_file(mv_ver_p),
            "move_repaired_stories_sha256": AP.sha256_file(mv_raw_p),
        },
        "verifier_provenance": {
            "verifier_model": "Qwen/Qwen3.8-27B",
            "verifier_script_sha256": str(mv_rows[0].get("script_sha256")),
            "g4_verifier_parity48_agree": f"{parity48['n_agree']}/{parity48['n_stories']}",
            "g4_verifier_parity48_decision": parity48["decision"],
        },
        "openrouter_spend_ledger": spend,
        "governing_133o_target_margin_0p10": {
            "target_accepted_total": 432,
            "target_myth": 216,
            "target_control_total": 216,
            "target_per_control_kind": 54,
            "achieved_myth": int(mp_f),
            "achieved_control_pooled": int(cp_f),
            "achieved_min_control_kind": int(min_ck),
            "achieved_equal4_control_ceiling": int(4 * min_ck),
            "all_4_control_kinds_ge_30": bool(min_ck >= 30),
        },
        "stage_progression_fp_r1_r2_move": progression,
        "post_move_133p2_by_kind_and_cap_ceilings": {
            "rule_133p2_exceeded_cand_denom": bool(abs(mp_f / 552.0 - cp_f / 552.0) > 0.10),
            "rule_133p2_exceeded_det_denom": bool(abs(mp_f / float(md_f) - cp_f / float(cd_f)) > 0.10),
            "total_remaining_repairable_under_cap": 0,
            "cap_exhaustion_note": "Both registered repair rounds (R1, R2) and the registered <=2-move stage are complete; 0 failing families remain repairable under the cap (3 families were skipped in move due to prior pilot round/move exhaustion).",
            "by_kind": by_kind_133p2,
        },
        "word_only_25member_baselines_accepted_523": word_baselines,
        "word_only_25member_baselines_per_control_kind_with_matched_F_myth": per_kind_baselines,
        "move_repair_summary": mv_sum,
        "elapsed_sec": round(time.time() - t0, 2),
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
    print(f"[B1_REV_PRESCORE] DONE saved={args.out_json.name} sha={AP.sha256_file(args.out_json)[:12]} elapsed={rep['elapsed_sec']}s", flush=True)


if __name__ == "__main__":
    main()
