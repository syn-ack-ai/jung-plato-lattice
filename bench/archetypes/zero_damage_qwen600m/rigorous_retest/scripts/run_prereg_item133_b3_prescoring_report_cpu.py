#!/usr/bin/env python3
"""
Pre-Registered Item 133 B3 Role Figures — Full 250-Setting Pre-Scoring Text Report (CPU ONLY).
(Referee Note 2026-12-02 08:00 PT Point 1; ZERO neural forward passes; ZERO story text stored;
B3 neural scoring remains STRICTLY HELD until the author replies to this report.)

Matches the exact layout of `prereg_item133_b1_prescoring_text_report.json` (`8494ae46`):
  - Per kind (`jung_figures`, `benne_sheats_group`, `belbin_team`, `office_workplace`) & per setting (`250` settings):
      * verified groups (`1,000`), all-8 pass counts & rates (`971/1,000 = 97.10%`), per-role pass rates (all 32 roles),
      * settings complete `4/4` (`223/250 = 89.20%`) & per-setting pass-count histogram (`{4, 3, 2, 1, 0}`) + compact
        per-setting pass summary (setting_idx + 4-bit family pass flags, zero story text!).
  - Lexical & length cues separating the 8 role figures WITHOUT the model:
      * Per-role & per-family word-count mean/SD, within-setting content-stem Jaccard,
      * Length-only one-shot cross-setting top-1 accuracy (nearest word count to query, chance `0.125`),
      * Single-feature top-1 word cues (`word_tfidf_full`, `char_3_5_tfidf_full`, `char_wb_3_5_tfidf_full`,
        best static input embedding) — exact B1 layout,
      * Registered 25-member fused 5-fold setting-grouped CV word-only one-shot baselines planned for B3
        (per family + all 32 roles, 10k setting-cluster bootstrap 95% & 98.75% CIs) + `jung_minus_pooled` parity check.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import sys
import time
from typing import Any, Dict, List

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import archetype_probe_v1 as AP
import run_prereg_item133_prescoring_text_report_cpu as P133

B3_FAMILIES = P133.B3_FAMILIES


def _eval_b3_length_and_single_cues(rows: List[Dict[str, Any]], embed_specs: Dict[str, Dict[str, Any]], seed: int, n_boot: int = 10000) -> Dict[str, Any]:
    """Compute length-only cue AND individual single-member word cues (word TF-IDF, char TF-IDF, best static emb)
    under exact one-shot cross-setting top-1 (chance 0.125), plus per-role mean/SD word counts."""
    texts = [r["text"] for r in rows]
    wcounts = np.array([len(t.split()) for t in texts], dtype=np.float64)
    s_codes = np.array([int(r["setting_idx"]) for r in rows], dtype=np.int32)
    r_codes = np.array([int(r["role_idx"]) for r in rows], dtype=np.int32)
    role_names = {int(r["role_idx"]): str(r["role"]) for r in rows}

    meta = AP.build_b3_oneshot_pairs(s_codes, r_codes, n_roles=8)
    S = meta["n_settings"]
    N = meta["n_stories"]
    pq = meta["pair_q"]
    pr = meta["pair_r"]
    boot_draws = AP.make_cluster_bootstrap_draws(S, n_boot=n_boot, seed=seed)

    # 1) Length-only one-shot cue: pick target role with closest word count (-|wc_q - wc_cand|), deterministic tie-break
    wc_q = wcounts[pq][:, None]
    wc_cands = wcounts[meta["tgt_idx"][meta["pair_tj"]]]  # (P, 8)
    len_sim = -np.abs(wc_q - wc_cands)
    len_hits = (np.argmax(len_sim, axis=1) == pr).astype(np.float64)
    len_story_acc = np.bincount(pq, weights=len_hits, minlength=N) / np.maximum(1, np.bincount(pq, minlength=N))
    b_len = AP.cluster_bootstrap_mean(len_story_acc, meta["setting_dense_codes"], S, boot_draws)

    per_role_wc = {}
    for ri in range(8):
        rm = (r_codes == ri)
        per_role_wc[role_names[ri]] = {
            "mean_words": round(float(wcounts[rm].mean()), 2),
            "sd_words": round(float(wcounts[rm].std(ddof=1)), 2) if rm.sum() > 1 else 0.0,
            "length_only_top1": round(float(len_story_acc[rm].mean()), 5),
        }

    # 2) Individual word-only cues from the exact 25-member Gram bank
    grams = P133._build_25_word_grams(texts, embed_specs)

    def _single_gram_top1(G: np.ndarray) -> Dict[str, Any]:
        sc = AP.compute_b3_oneshot_pair_scores(G, meta)
        hits = (np.argmax(sc, axis=1) == pr).astype(np.float64)
        sacc = np.bincount(pq, weights=hits, minlength=N) / np.maximum(1, np.bincount(pq, minlength=N))
        b = AP.cluster_bootstrap_mean(sacc, meta["setting_dense_codes"], S, boot_draws)
        return {
            "oneshot_top1": round(float(sacc.mean()), 5),
            "ci95": [round(float(x), 5) for x in AP.ci_95(b)],
            "ci9875": [round(float(x), 5) for x in AP.ci_9875(b)],
        }

    singles = {}
    for k in ("word_tfidf_full", "char_3_5_tfidf_full", "char_wb_3_5_tfidf_full"):
        singles[k] = _single_gram_top1(grams[k])

    best_st_name, best_st_res = "", {"oneshot_top1": -1.0}
    for k in sorted(grams.keys()):
        if k.startswith("static_emb_"):
            res_k = _single_gram_top1(grams[k])
            if res_k["oneshot_top1"] > best_st_res["oneshot_top1"]:
                best_st_name, best_st_res = k, res_k

    # Also compute max single member across all 25
    best_any_name, best_any_res = "", {"oneshot_top1": -1.0}
    for k in sorted(grams.keys()):
        res_k = _single_gram_top1(grams[k])
        if res_k["oneshot_top1"] > best_any_res["oneshot_top1"]:
            best_any_name, best_any_res = k, res_k

    return {
        "chance": 0.125,
        "length_cue_only": {
            "oneshot_top1": round(float(len_story_acc.mean()), 5),
            "ci95": [round(float(x), 5) for x in AP.ci_95(b_len)],
            "ci9875": [round(float(x), 5) for x in AP.ci_9875(b_len)],
            "role_word_count_range_max_minus_min": round(
                max(v["mean_words"] for v in per_role_wc.values()) - min(v["mean_words"] for v in per_role_wc.values()), 2
            ),
            "by_role_length": per_role_wc,
        },
        "word_tfidf_full": singles["word_tfidf_full"],
        "char_3_5_tfidf_full": singles["char_3_5_tfidf_full"],
        "char_wb_3_5_tfidf_full": singles["char_wb_3_5_tfidf_full"],
        "best_static_emb": {"name": best_st_name, **best_st_res},
        "best_single_member_of_25": {"name": best_any_name, **best_any_res},
    }


def _self_test() -> None:
    assert len(B3_FAMILIES) == 4
    assert callable(P133._eval_b3_family_oneshot_5fold)
    assert callable(P133._build_25_word_grams)
    print("ITEM133_B3_PRESCORING_CPU_SELF_TEST_OK")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--data-root", type=Path, default=Path.home() / "systemone" / "item133_probe_v1_data")
    ap.add_argument("--b3-verified-jsonl", type=Path, default=None)
    ap.add_argument("--out-json", type=Path, default=None)
    args = ap.parse_args()

    if args.self_test:
        _self_test()
        return

    t0 = time.time()
    b3_raw_path = args.data_root / "part_b3_role_figures" / "b3_raw.jsonl"
    b3_g4_path = args.b3_verified_jsonl or (args.data_root / "part_b3_role_figures" / "b3_250_verified_g4.jsonl")
    assert b3_raw_path.exists() and b3_g4_path.exists()
    out_json = args.out_json or (SCRIPT_DIR.parent / "v4_reasoning_unlock" / "prereg_item133_b3_prescoring_text_report.json")

    embed_specs = AP.resolve_model_embed_specs()
    assert len(embed_specs) == 7
    print(f"[B3_PRESCORE] Resolved 7 static embed specs | raw={b3_raw_path.name} ver={b3_g4_path.name}", flush=True)

    b3_rows = [json.loads(l) for l in b3_raw_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    b3_g4 = [json.loads(l) for l in b3_g4_path.read_text(encoding="utf-8").splitlines() if l.strip()]

    b3_g4_pass_keys = {(r["role_family"], int(r["setting_idx"])) for r in b3_g4 if bool(r["all8_pass"])}
    b3_by_fam_set = defaultdict(lambda: defaultdict(list))
    for r in b3_rows:
        b3_by_fam_set[r["role_family"]][int(r["setting_idx"])].append(r)

    # Per-setting 4/4 completeness summary (counts & bitflags only — zero story text!)
    all_setting_indices = sorted({int(r["setting_idx"]) for r in b3_g4})
    per_setting_flags = {}
    pass_count_hist = Counter()
    complete_4of4_settings = []
    for si in all_setting_indices:
        flags = {fam: int((fam, si) in b3_g4_pass_keys) for fam in B3_FAMILIES}
        tot_s = sum(flags.values())
        pass_count_hist[tot_s] += 1
        if tot_s == 4:
            complete_4of4_settings.append(si)
        per_setting_flags[f"s{si:03d}"] = {"n_families_pass": tot_s, **flags}

    # Per-family verifier stats & per-role stats
    b3_ver_stats = {}
    b3_ver_by_role = {}
    b3_by_fam_ver = defaultdict(list)
    b3_text_stats = {}
    for fam in B3_FAMILIES:
        sub_v = [r for r in b3_g4 if r["role_family"] == fam]
        g_ok = sum(1 for r in sub_v if bool(r["all8_pass"]))
        s_ok = sum(sum(int(bool(x)) for x in r["ok"]) for r in sub_v)
        s_tot = sum(len(r["ok"]) for r in sub_v)
        b3_ver_stats[fam] = {
            "g4_verified_grp8_pass": f"{g_ok}/{len(sub_v)}",
            "g4_verified_grp8_rate": round(float(g_ok) / float(max(1, len(sub_v))), 5),
            "g4_verified_story_pass": f"{s_ok}/{s_tot}",
            "g4_verified_story_rate": round(float(s_ok) / float(max(1, s_tot)), 5),
            "clears_ge_090_gate": bool(float(g_ok) / float(max(1, len(sub_v))) >= 0.90),
        }
        r_ok_cnt, r_tot_cnt, r_name_map = defaultdict(int), defaultdict(int), {}
        for _, grp in b3_by_fam_set[fam].items():
            for rr in grp:
                r_name_map[int(rr["role_idx"])] = rr["role"]
        for vr in sub_v:
            for ri, okv in enumerate(vr["ok"]):
                r_tot_cnt[ri] += 1
                r_ok_cnt[ri] += int(bool(okv))
        b3_ver_by_role[fam] = {
            r_name_map.get(ri, f"role_{ri}"): {
                "ver_story_pass": f"{r_ok_cnt[ri]}/{r_tot_cnt[ri]}",
                "ver_story_rate": round(float(r_ok_cnt[ri]) / float(max(1, r_tot_cnt[ri])), 5),
                "accepted_in_all8_groups": int(g_ok),
            }
            for ri in range(8)
        }
        comp_sets = [sorted(v, key=lambda x: int(x["role_idx"])) for s, v in sorted(b3_by_fam_set[fam].items()) if len(v) == 8]
        ver_sets = [sorted(v, key=lambda x: int(x["role_idx"])) for s, v in sorted(b3_by_fam_set[fam].items()) if len(v) == 8 and (fam, s) in b3_g4_pass_keys]
        for grp in ver_sets:
            b3_by_fam_ver[fam].extend(grp)
        wcs = [len(r["text"].split()) for r in b3_by_fam_ver[fam]]
        b3_text_stats[fam] = {
            "det_stories_total": int(sum(len(v) for v in b3_by_fam_set[fam].values())),
            "det_complete_grp8": int(len(comp_sets)),
            "g4_verified_grp8": int(len(ver_sets)),
            "mean_words_verified": round(float(np.mean(wcs)), 2) if wcs else 0.0,
            "sd_words_verified": round(float(np.std(wcs, ddof=1)), 2) if len(wcs) > 1 else 0.0,
            "within_setting_content_stem_jaccard_verified": P133._mean_within_group_jaccard([[r["text"] for r in grp] for grp in ver_sets]),
        }

    # Lexical & length cues + 25-member fused 5-fold word-only baselines per family (on G4-verified groups!)
    print("[B3_PRESCORE] Computing lexical/length cues & 25-member fused word-only baselines (250-setting G4-verified)...", flush=True)
    b3_cues = {}
    b3_oneshot_ver = {}
    for fi, fam in enumerate(B3_FAMILIES):
        b3_cues[fam] = _eval_b3_length_and_single_cues(b3_by_fam_ver[fam], embed_specs, seed=133950 + fi * 20)
        res_v = P133._eval_b3_family_oneshot_5fold(b3_by_fam_ver[fam], embed_specs, seed=133910 + fi * 20)
        b3_oneshot_ver[fam] = res_v
        print(
            f"  B3 {fam:20s}: ver={res_v['n_settings']}/250 | len_only={b3_cues[fam]['length_cue_only']['oneshot_top1']:.4f} "
            f"| word_tfidf={b3_cues[fam]['word_tfidf_full']['oneshot_top1']:.4f} "
            f"| fused_25={res_v['fused_25member_5fold']['oneshot_top1']:.5f}",
            flush=True,
        )

    bj = b3_oneshot_ver["jung_figures"]["_boot_fam"]
    bp = 0.5 * (b3_oneshot_ver["belbin_team"]["_boot_fam"] + b3_oneshot_ver["benne_sheats_group"]["_boot_fam"])
    diff_pt = b3_oneshot_ver["jung_figures"]["fused_25member_5fold"]["oneshot_top1"] - 0.5 * (
        b3_oneshot_ver["belbin_team"]["fused_25member_5fold"]["oneshot_top1"]
        + b3_oneshot_ver["benne_sheats_group"]["fused_25member_5fold"]["oneshot_top1"]
    )
    db = bj - bp
    parity_ver = {
        "jung_top1": b3_oneshot_ver["jung_figures"]["fused_25member_5fold"]["oneshot_top1"],
        "pooled_interpersonal_top1": round(
            0.5 * (
                b3_oneshot_ver["belbin_team"]["fused_25member_5fold"]["oneshot_top1"]
                + b3_oneshot_ver["benne_sheats_group"]["fused_25member_5fold"]["oneshot_top1"]
            ),
            5,
        ),
        "jung_minus_pooled": round(float(diff_pt), 5),
        "ci95": [round(float(x), 5) for x in AP.ci_95(db)],
        "ci9875": [round(float(x), 5) for x in AP.ci_9875(db)],
        "passes_abs_diff_le_005_gate": bool(abs(diff_pt) <= 0.05),
    }
    for fam in B3_FAMILIES:
        b3_oneshot_ver[fam].pop("_boot_fam", None)

    # Also compute complete-4/4-settings-only parity check (223 settings where all 4 families passed!)
    complete_set = set(complete_4of4_settings)
    b3_oneshot_223 = {}
    for fi, fam in enumerate(B3_FAMILIES):
        sub_rows = [r for r in b3_by_fam_ver[fam] if int(r["setting_idx"]) in complete_set]
        res_223 = P133._eval_b3_family_oneshot_5fold(sub_rows, embed_specs, seed=133990 + fi * 20)
        b3_oneshot_223[fam] = {
            "n_settings": res_223["n_settings"],
            "n_stories": res_223["n_stories"],
            "fused_25member_5fold": res_223["fused_25member_5fold"],
        }

    parity48 = json.loads((args.data_root / "g4_verifier_out" / "verifier_parity48_report.json").read_text(encoding="utf-8"))
    spend = json.loads((args.data_root / "openrouter_spend_ledger.json").read_text(encoding="utf-8"))

    rep = {
        "status": "PRE_SCORING_REPORT_READY_SCORING_HELD",
        "item": "Item 133 Pre-Scoring Report (half=b3_250_full) — Text-Only Word/Length Cues, 25-Member Baselines, Per-Kind & Per-Setting Counts",
        "referee_note_ref": "REFEREE NOTE, 2026-12-02 08:00 PT Point 1",
        "date": "2026-12-02",
        "zero_story_text_stored": True,
        "zero_neural_forward_passes": True,
        "b3_scoring_held_until_author_replies": True,
        "script_sha256": AP.sha256_file(Path(__file__).resolve()),
        "verifier_provenance": {
            "verifier_script_sha256": str(b3_g4[0].get("script_sha256")),
            "verifier_model": "Qwen/Qwen3.8-27B",
            "verifier_backend": str(b3_g4[0].get("verifier_backend")),
            "hf_revision_sha": str(b3_g4[0].get("hf_revision_sha")),
            "g4_verifier_parity48_agree": f"{parity48['n_agree']}/{parity48['n_stories']}",
            "g4_verifier_parity48_decision": parity48["decision"],
        },
        "openrouter_spend_ledger": spend,
        "b3_role_figures": {
            "raw_jsonl_sha256": AP.sha256_file(b3_raw_path),
            "verified_jsonl_sha256": AP.sha256_file(b3_g4_path),
            "overall_counts": {
                "n_settings_total": len(all_setting_indices),
                "n_groups_total": len(b3_g4),
                "n_groups_all8_pass": sum(1 for r in b3_g4 if r.get("all8_pass")),
                "all8_pass_rate": round(sum(1 for r in b3_g4 if r.get("all8_pass")) / float(len(b3_g4)), 5),
                "n_settings_complete_4of4": len(complete_4of4_settings),
                "settings_complete_4of4_rate": round(len(complete_4of4_settings) / float(len(all_setting_indices)), 5),
                "settings_pass_count_hist_0_to_4": {str(k): int(pass_count_hist[k]) for k in range(5)},
                "clears_ge_200_complete_settings_target": bool(len(complete_4of4_settings) >= 200),
            },
            "text_and_length_stats_by_family": b3_text_stats,
            "g4_verifier_by_family": b3_ver_stats,
            "g4_verifier_by_role": b3_ver_by_role,
            "lexical_and_length_cues_without_model": b3_cues,
            "oneshot_25member_word_only_g4_verified": b3_oneshot_ver,
            "oneshot_parity_check_g4_verified": parity_ver,
            "oneshot_25member_complete_223_settings_subset": b3_oneshot_223,
            "per_setting_pass_flags_250": per_setting_flags,
            "deviation7_status": "NO_JUNG_VS_CONTROL_VERDICT_IN_V1 (within-family model-beyond-words + descriptive 32-role table only)",
            "neural_scoring_run": False,
        },
        "elapsed_sec": round(time.time() - t0, 2),
    }

    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
    print(f"[B3_PRESCORE] DONE saved={out_json.name} sha={AP.sha256_file(out_json)[:12]} elapsed_s={rep['elapsed_sec']}", flush=True)


if __name__ == "__main__":
    main()
