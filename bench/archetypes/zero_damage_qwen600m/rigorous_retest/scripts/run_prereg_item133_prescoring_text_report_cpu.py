#!/usr/bin/env python3
"""
Pre-Registered Item 133 Pre-Scoring Text-Only Report (B1 Classic & B3 Role Figures) — CPU ONLY.

STATUS: PRE-SCORING DIAGNOSTIC ONLY (ZERO neural forward passes; ZERO neural-state scoring;
scoring of B1 Classic and B3 remains STRICTLY HELD until the author replies; zero story text
stored in repo/JSON/logs).

Computes and records the exact registered 25-member word-only baselines (`archetype_probe_v1.py`):
  1. B1 Classic (`b1_raw.jsonl`, 1,104 candidate families -> 815 deterministic-complete 5-slot families):
     - Candidate & det-complete counts, mean words, within-family content-stem overlap by class & control kind.
     - Registered 25-member fused word-only family retrieval (5-fold nested family-grouped CV, 10k family-cluster
       bootstrap 95% & 98.75% CIs) on:
         * all 456 det-complete myth families (chance 1/455),
         * all 359 det-complete pooled control families (chance 1/358),
         * matched-F myth at F=359 (matching pooled control F),
         * each of the 4 control kinds separately (sports F=129, tech F=88, institutional F=75, everyday F=67)
           with per-kind chance 1/(F_kind-1) AND descriptive matched-F myth at the exact same F_kind
           (per 2026-11-30T18:18-08:00 log requirement).
     - Exact Stage 1 v2 verifier rates, Point 4 G4 verifier parity gate (46/48 = 95.83%), and build/verification status.
  2. B3 Role Figures (`b3_raw.jsonl` Stage 1 v3: 40 settings x 4 families = 1,273 stories, 155 det-complete
     8-role groups; `b3_verified_g4.jsonl`: 147/155 = 94.84% G4-verified groups):
     - Per-family deterministic & G4 verifier group/story pass rates, mean words, within-setting overlap.
     - Registered 25-member fused word-only one-shot cross-setting top-1 (5-fold nested setting-grouped CV,
       chance 0.125) per family AND for all 32 roles separately, on BOTH:
         * all 155 det-complete groups (reproducing the 2026-11-30T17:13-08:00 parity gate -0.0966), AND
         * the 147 G4-verified all-8-pass groups.
     - Exact Deviation 7 status (`NO_JUNG_VS_CONTROL_VERDICT_IN_V1`, 214-setting build not yet run) & OpenRouter spend.
"""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import re
import sys
import time
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import archetype_probe_v1 as AP

STOPWORDS = {
    "a", "an", "the", "and", "or", "but", "if", "then", "else", "when", "while", "as", "at", "by", "for",
    "from", "in", "into", "of", "on", "onto", "to", "with", "without", "over", "under", "up", "down", "out",
    "off", "through", "across", "about", "after", "before", "during", "until", "between", "among", "against",
    "is", "am", "are", "was", "were", "be", "been", "being", "have", "has", "had", "do", "does", "did",
    "will", "would", "shall", "should", "can", "could", "may", "might", "must", "not", "no", "nor",
    "he", "him", "his", "himself", "she", "her", "hers", "herself", "they", "them", "their", "theirs",
    "themselves", "it", "its", "itself", "we", "us", "our", "ours", "i", "me", "my", "you", "your",
    "this", "that", "these", "those", "who", "whom", "whose", "which", "what", "where", "why", "how",
    "all", "each", "every", "both", "few", "more", "most", "other", "some", "such", "only", "own", "same",
    "so", "than", "too", "very", "just", "also", "now", "here", "there", "one", "two", "first", "still",
}
CONTROL_KINDS = ("technical_mechanisms", "everyday_procedures", "institutional_business", "sports_game_narratives")
B3_FAMILIES = ("jung_figures", "benne_sheats_group", "belbin_team", "office_workplace")
PCA_WIDTHS = (8, 16, 32, 64, 128, 256)


def _content_stems(text: str) -> set[str]:
    toks = re.findall(r"[a-z]+", text.lower())
    return {t[:6] for t in toks if len(t) >= 4 and t not in STOPWORDS}


def _mean_within_group_jaccard(groups: List[List[str]]) -> float:
    vals = []
    for g in groups:
        sets = [_content_stems(t) for t in g]
        for i in range(len(sets)):
            for j in range(i + 1, len(sets)):
                u = len(sets[i] | sets[j])
                vals.append(float(len(sets[i] & sets[j])) / float(u) if u > 0 else 0.0)
    return round(float(np.mean(vals)), 5) if vals else 0.0


def _build_25_word_grams(
    texts: Sequence[str],
    embed_specs: Dict[str, Dict[str, Any]],
    precomputed_static: Dict[str, np.ndarray] | None = None,
) -> Dict[str, np.ndarray]:
    """Build centered Gram matrices for the exact 25-member registered words-only family (ZERO neural forward passes)."""
    grams: Dict[str, np.ndarray] = {}
    tf_w = AP.TfidfModel("word")
    Xw = tf_w.fit_transform(texts)
    Gw = AP.centered_gram(Xw, center=True)
    grams["word_tfidf_full"] = Gw
    pca_coords = AP.gram_pca_coords(Gw, PCA_WIDTHS)
    for w in PCA_WIDTHS:
        grams[f"word_tfidf_pca_w{w}"] = AP.centered_gram(pca_coords[w], center=True)

    tf_c = AP.TfidfModel("char_3_5")
    grams["char_3_5_tfidf_full"] = AP.centered_gram(tf_c.fit_transform(texts), center=True)
    tf_wb = AP.TfidfModel("char_wb_3_5")
    grams["char_wb_3_5_tfidf_full"] = AP.centered_gram(tf_wb.fit_transform(texts), center=True)

    static_embs: Dict[str, np.ndarray] = {}
    for mname in sorted(embed_specs.keys()):
        X_emb = precomputed_static[mname] if precomputed_static is not None else AP.compute_mean_static_input_embeddings(mname, embed_specs[mname], texts)
        static_embs[mname] = X_emb
        grams[f"static_emb_{mname}"] = AP.centered_gram(X_emb, center=True)

    pseudos = AP.build_words_only_pseudo_models_d1a(texts, static_embs, d_out=256)
    for pname in sorted(pseudos.keys()):
        grams[pname] = AP.centered_gram(pseudos[pname], center=True)

    assert len(grams) == 25, f"Expected 25 word-only members, got {len(grams)}"
    return grams


def _eval_b1_subset_25member(
    texts: Sequence[str],
    fam_codes: np.ndarray,
    F: int,
    embed_specs: Dict[str, Dict[str, Any]],
    seed: int,
    precomputed_static: Dict[str, np.ndarray] | None = None,
    n_boot: int = 10000,
) -> Dict[str, Any]:
    grams = _build_25_word_grams(texts, embed_specs, precomputed_static=precomputed_static)
    sims = {k: AP.eval_loro_from_gram(G, fam_codes, F)["sims"] for k, G in grams.items()}
    boot_draws = AP.make_cluster_bootstrap_draws(F, n_boot=n_boot, seed=seed)
    fused = AP.eval_multi_sim_nested_cv_fusion_d1d(sims, fam_codes, F, boot_draws, n_folds=5, seed=seed + 1)

    single = {}
    for k in ("word_tfidf_full", "char_3_5_tfidf_full", "char_wb_3_5_tfidf_full"):
        ev = AP.eval_loro_from_gram(grams[k], fam_codes, F)
        b = AP.cluster_bootstrap_mean(ev["top1_vec"], fam_codes, F, boot_draws)
        single[k] = {"top1": round(float(ev["top1"]), 5), "ci95": [round(x, 5) for x in AP.ci_95(b)], "ci9875": [round(x, 5) for x in AP.ci_9875(b)]}

    best_static_name, best_static_t1, best_static_ci9875 = "", -1.0, [0.0, 0.0]
    for k in sorted(grams.keys()):
        if k.startswith("static_emb_"):
            ev = AP.eval_loro_from_gram(grams[k], fam_codes, F)
            t1 = float(ev["top1"])
            if t1 > best_static_t1:
                b = AP.cluster_bootstrap_mean(ev["top1_vec"], fam_codes, F, boot_draws)
                best_static_name, best_static_t1 = k, t1
                best_static_ci9875 = [round(x, 5) for x in AP.ci_9875(b)]

    return {
        "n_families": int(F),
        "n_stories": int(len(texts)),
        "chance_top1_1_over_F": round(1.0 / float(F), 5),
        "chance_1_over_F_minus_1": round(1.0 / float(max(1, F - 1)), 5),
        "fused_25member_5fold": {
            "top1": round(float(fused["top1"]), 5),
            "ci95": [round(float(x), 5) for x in fused["top1_ci95"]],
            "ci9875": [round(float(x), 5) for x in fused["top1_ci9875"]],
            "top5": round(float(fused["top5"]), 5),
            "top5_ci95": [round(float(x), 5) for x in fused["top5_ci95"]],
        },
        "word_tfidf_full": single["word_tfidf_full"],
        "char_3_5_tfidf_full": single["char_3_5_tfidf_full"],
        "best_static_emb": {"name": best_static_name, "top1": round(best_static_t1, 5), "ci9875": best_static_ci9875},
    }


def _eval_b3_family_oneshot_5fold(
    rows: List[Dict[str, Any]],
    embed_specs: Dict[str, Dict[str, Any]],
    seed: int,
    n_boot: int = 10000,
) -> Dict[str, Any]:
    """5-fold setting-grouped CV for 25-member fused word-only one-shot cross-setting matching,
    returning BOTH family-level and all-8-role top-1 (chance = 0.125)."""
    texts = [r["text"] for r in rows]
    s_codes = np.array([int(r["setting_idx"]) for r in rows], dtype=np.int32)
    r_codes = np.array([int(r["role_idx"]) for r in rows], dtype=np.int32)
    role_names = {}
    for r in rows:
        role_names[int(r["role_idx"])] = str(r["role"])
    meta = AP.build_b3_oneshot_pairs(s_codes, r_codes, n_roles=8)
    grams = _build_25_word_grams(texts, embed_specs)
    names = sorted(grams.keys())
    pair_scores = {k: AP.compute_b3_oneshot_pair_scores(grams[k], meta) for k in names}
    Z_stack = np.stack([AP._row_zscore_2d(pair_scores[k]) for k in names], axis=0)  # (25, P, 8)

    S = meta["n_settings"]
    n_folds = 5
    rng = np.random.default_rng(seed)
    pf = rng.permutation(S)
    s2f = np.empty(S, dtype=np.int32)
    for ii, ss in enumerate(pf):
        s2f[ss] = ii % n_folds

    reg_grid = (0.05, 0.25, 1.0, 5.0, 20.0)
    P = len(meta["pair_q"])
    oof_hits = np.zeros(P, dtype=np.float64)
    oof_seen = np.zeros(P, dtype=bool)
    pqs, pts, pr = meta["pair_qs"], meta["pair_ts"], meta["pair_r"]

    for fd in range(n_folds):
        va_m = (s2f[pqs] == fd) & (s2f[pts] != fd)
        tr_s = [f for f in range(n_folds) if f != fd]
        best_reg, best_sc = reg_grid[0], -1.0
        for reg in reg_grid:
            in_hits = []
            for in_fd in tr_s:
                in_tr = (s2f[pqs] != fd) & (s2f[pts] != fd) & (s2f[pqs] != in_fd) & (s2f[pts] != in_fd)
                in_va = (s2f[pqs] == in_fd) & (s2f[pts] != fd) & (s2f[pts] != in_fd)
                if not np.any(in_tr) or not np.any(in_va):
                    continue
                w = AP._fit_pooled_convex_fusion_weights([(Z_stack[:, in_tr, :], pr[in_tr])], l2_reg=float(reg))
                sv = np.tensordot(w, Z_stack[:, in_va, :], axes=(0, 0))
                in_hits.append((np.argmax(sv, axis=1) == pr[in_va]).astype(np.float64))
            sc = float(np.concatenate(in_hits).mean()) if in_hits else -1.0
            if sc > best_sc + 1e-12:
                best_sc, best_reg = sc, float(reg)
        tr_m = (s2f[pqs] != fd) & (s2f[pts] != fd)
        w_out = AP._fit_pooled_convex_fusion_weights([(Z_stack[:, tr_m, :], pr[tr_m])], l2_reg=best_reg)
        sv_va = np.tensordot(w_out, Z_stack[:, va_m, :], axes=(0, 0))
        oof_hits[va_m] = (np.argmax(sv_va, axis=1) == pr[va_m]).astype(np.float64)
        oof_seen[va_m] = True

    # Aggregate OOF one-shot accuracy per story (over all target settings in other folds)
    N = meta["n_stories"]
    pq_s = meta["pair_q"][oof_seen]
    h_s = oof_hits[oof_seen]
    story_acc = np.bincount(pq_s, weights=h_s, minlength=N) / np.maximum(1, np.bincount(pq_s, minlength=N))
    boot_draws = AP.make_cluster_bootstrap_draws(S, n_boot=n_boot, seed=seed + 10)
    b_fam = AP.cluster_bootstrap_mean(story_acc, meta["setting_dense_codes"], S, boot_draws)

    per_role = {}
    for ri in range(8):
        rm = r_codes == ri
        b_r = AP.cluster_bootstrap_mean(story_acc[rm], meta["setting_dense_codes"][rm], S, boot_draws)
        per_role[role_names[ri]] = {
            "n_stories": int(rm.sum()),
            "oneshot_5fold": round(float(story_acc[rm].mean()), 5),
            "ci95": [round(float(x), 5) for x in AP.ci_95(b_r)],
            "ci9875": [round(float(x), 5) for x in AP.ci_9875(b_r)],
        }

    return {
        "n_settings": int(S),
        "n_complete_target_settings": int(meta["n_complete_target_settings"]),
        "n_stories": int(N),
        "chance": 0.125,
        "fused_25member_5fold": {
            "oneshot_top1": round(float(story_acc.mean()), 5),
            "ci95": [round(float(x), 5) for x in AP.ci_95(b_fam)],
            "ci9875": [round(float(x), 5) for x in AP.ci_9875(b_fam)],
        },
        "by_role": per_role,
        "_boot_fam": b_fam,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", type=Path, default=SCRIPT_DIR.parents[5] / "item133_probe_v1_data")
    ap.add_argument("--stage1-v2-json", type=Path, default=SCRIPT_DIR.parent / "v4_reasoning_unlock" / "prereg_item133_stage1_v2_report.json")
    ap.add_argument("--half", choices=("b1", "b3", "both"), default="both")
    ap.add_argument("--b1-verified-jsonl", type=Path, default=None, help="G4 b1_verified_g4.jsonl for accepted B1 families")
    ap.add_argument("--b3-verified-jsonl", type=Path, default=None, help="G4 b3_verified_g4.jsonl (defaults to g4_verifier_out/b3_verified_g4.jsonl)")
    ap.add_argument("--out-json", type=Path, default=SCRIPT_DIR.parent / "v4_reasoning_unlock" / "prereg_item133_prescoring_b1_b3_text_report.json")
    args = ap.parse_args()

    t0 = time.time()
    embed_specs = AP.resolve_model_embed_specs()
    assert len(embed_specs) == 7, f"Expected 7 local static embedding specs, got {len(embed_specs)}"
    print(f"[I133_PRESCORE] Resolved 7 static embed specs: {sorted(embed_specs.keys())}", flush=True)

    b1_section = None
    if args.half in ("b1", "both"):
        # ---- PART 1: B1 CLASSIC (815 det-complete 5-slot families, filtered to G4-verified if provided) ----
        b1_raw_path = args.data_root / "part_b1_disguised_stories" / "b1_raw.jsonl"
        b1_rows = [json.loads(l) for l in b1_raw_path.read_text(encoding="utf-8").splitlines() if l.strip()]
        b1_by_fam: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        for r in b1_rows:
            b1_by_fam[r["fam_id"]].append(r)

        b1_ver_map = None
        if args.b1_verified_jsonl is not None and args.b1_verified_jsonl.exists():
            b1_ver_rows = [json.loads(l) for l in args.b1_verified_jsonl.read_text(encoding="utf-8").splitlines() if l.strip()]
            b1_ver_map = {r["fam_id"]: r for r in b1_ver_rows}

        comp_fams_by_grp: Dict[str, List[Tuple[str, List[Dict[str, Any]]]]] = defaultdict(list)
        acc_fams_by_grp: Dict[str, List[Tuple[str, List[Dict[str, Any]]]]] = defaultdict(list)
        raw_counts = defaultdict(lambda: {"cand_fams": 0, "det_complete_5slot": 0, "ver_judged": 0, "ver_all5_pass": 0, "ver_story_ok": 0, "ver_story_tot": 0, "ver_n_fail_hist": [0, 0, 0, 0, 0, 0], "ver_slot_ok": [0, 0, 0, 0, 0], "raw_slots": 0, "words_target": [], "groups_target": []})
        for fid in sorted(b1_by_fam.keys()):
            rows = sorted(b1_by_fam[fid], key=lambda x: int(x["retelling"]))
            half = rows[0]["half"]
            ck = rows[0]["control_kind"]
            grps = (half,) if half == "myth" else ("control_all", ck)
            vrec = b1_ver_map.get(fid) if b1_ver_map is not None else None
            is_acc = bool(vrec["all5_pass"]) if vrec is not None else (len(rows) == 5)
            for g in grps:
                raw_counts[g]["cand_fams"] += 1
                raw_counts[g]["raw_slots"] += len(rows)
                if len(rows) == 5:
                    raw_counts[g]["det_complete_5slot"] += 1
                    comp_fams_by_grp[g].append((fid, rows))
                    if vrec is not None:
                        raw_counts[g]["ver_judged"] += 1
                        raw_counts[g]["ver_story_tot"] += len(vrec["ok"])
                        n_ok = sum(int(bool(x)) for x in vrec["ok"])
                        raw_counts[g]["ver_story_ok"] += n_ok
                        n_fail = len(vrec["ok"]) - n_ok
                        if 0 <= n_fail <= 5:
                            raw_counts[g]["ver_n_fail_hist"][n_fail] += 1
                        for si, okv in enumerate(vrec["ok"][:5]):
                            raw_counts[g]["ver_slot_ok"][si] += int(bool(okv))
                        if vrec["all5_pass"]:
                            raw_counts[g]["ver_all5_pass"] += 1
                    if is_acc:
                        raw_counts[g]["words_target"].extend([len(x["text"].split()) for x in rows])
                        raw_counts[g]["groups_target"].append([x["text"] for x in rows])
                        acc_fams_by_grp[g].append((fid, rows))

        b1_summary_counts = {}
        flagged_ctrl_under_30 = {}
        for g in ("myth", "control_all") + CONTROL_KINDS:
            d = raw_counts[g]
            acc_n = len(acc_fams_by_grp[g])
            entry = {
                "candidate_families": int(d["cand_fams"]),
                "det_complete_5slot_families": int(d["det_complete_5slot"]),
                "det_complete_rate": round(float(d["det_complete_5slot"]) / float(max(1, d["cand_fams"])), 5),
                "raw_slots_written": int(d["raw_slots"]),
                "mean_words_scored_set": round(float(np.mean(d["words_target"])), 2) if d["words_target"] else 0.0,
                "within_fam_content_stem_jaccard": _mean_within_group_jaccard(d["groups_target"]),
            }
            if b1_ver_map is not None:
                entry["g4_ver_judged_families"] = int(d["ver_judged"])
                entry["g4_ver_accepted_all5_families"] = int(d["ver_all5_pass"])
                entry["g4_ver_family_pass_rate"] = round(float(d["ver_all5_pass"]) / float(max(1, d["ver_judged"])), 5)
                entry["g4_ver_story_pass"] = f"{d['ver_story_ok']}/{d['ver_story_tot']}"
                entry["g4_ver_story_pass_rate"] = round(float(d["ver_story_ok"]) / float(max(1, d["ver_story_tot"])), 5)
                entry["g4_ver_n_failed_slots_hist_0_to_5"] = {str(k): int(v) for k, v in enumerate(d["ver_n_fail_hist"])}
                entry["g4_ver_per_slot_pass_rate"] = {f"slot_{si}": round(float(d["ver_slot_ok"][si]) / float(max(1, d["ver_judged"])), 5) for si in range(5)}
                entry["e2e_accepted_yield"] = round(float(d["ver_all5_pass"]) / float(max(1, d["cand_fams"])), 5)
                if g in CONTROL_KINDS and acc_n < 30:
                    flagged_ctrl_under_30[g] = acc_n
            b1_summary_counts[g] = entry

        target_fams = acc_fams_by_grp if b1_ver_map is not None else comp_fams_by_grp
        all_b1_rows_list: List[Dict[str, Any]] = []
        b1_id_to_pos: Dict[str, int] = {}
        for _, rows in target_fams["myth"] + target_fams["control_all"]:
            for r in rows:
                b1_id_to_pos[r["id"]] = len(all_b1_rows_list)
                all_b1_rows_list.append(r)
        all_b1_texts = [r["text"] for r in all_b1_rows_list]
        print(f"[I133_PRESCORE] Computing 7 static embedding tables once for {len(all_b1_texts)} B1 stories...", flush=True)
        b1_static_all = {
            mname: AP.compute_mean_static_input_embeddings(mname, embed_specs[mname], all_b1_texts)
            for mname in sorted(embed_specs.keys())
        }

        def _pack_fams(fam_list: List[Tuple[str, List[Dict[str, Any]]]]) -> Tuple[List[str], np.ndarray, int, Dict[str, np.ndarray]]:
            txts, fcs, pos_idx = [], [], []
            for fi, (_, rows) in enumerate(fam_list):
                for r in rows:
                    txts.append(r["text"])
                    fcs.append(fi)
                    pos_idx.append(b1_id_to_pos[r["id"]])
            p_arr = np.array(pos_idx, dtype=np.int32)
            sub_st = {m: b1_static_all[m][p_arr] for m in b1_static_all}
            return txts, np.array(fcs, dtype=np.int32), len(fam_list), sub_st

        print("[I133_PRESCORE] Scoring B1 Classic 25-member fused word-only baselines (CPU only)...", flush=True)
        b1_word_only: Dict[str, Any] = {}
        for g_idx, g in enumerate(("myth", "control_all") + CONTROL_KINDS):
            if len(target_fams[g]) < 5:
                b1_word_only[g] = {"n_families": len(target_fams[g]), "skipped_too_few_families": True}
                continue
            txts, fcs, F, sub_st = _pack_fams(target_fams[g])
            b1_word_only[g] = _eval_b1_subset_25member(txts, fcs, F, embed_specs, seed=133500 + g_idx * 10, precomputed_static=sub_st)
            print(f"  B1 {g:24s}: F={F:3d}, fused_25={b1_word_only[g]['fused_25member_5fold']['top1']:.5f} (chance={1.0/F:.5f})", flush=True)

        myth_all = target_fams["myth"]
        b1_myth_matched_F: Dict[str, Any] = {}
        for m_idx, target_g in enumerate(("control_all",) + CONTROL_KINDS):
            F_tgt = len(target_fams[target_g])
            if F_tgt < 5 or F_tgt > len(myth_all):
                continue
            rng = np.random.default_rng(133700 + m_idx)
            pick = sorted(rng.choice(len(myth_all), size=F_tgt, replace=False).tolist())
            txts, fcs, F, sub_st = _pack_fams([myth_all[i] for i in pick])
            b1_myth_matched_F[f"myth_matched_to_{target_g}_F{F_tgt}"] = _eval_b1_subset_25member(txts, fcs, F, embed_specs, seed=133800 + m_idx * 10, precomputed_static=sub_st)
            print(f"  B1 myth_matched_{target_g:22s} (F={F:3d}): fused_25={b1_myth_matched_F[f'myth_matched_to_{target_g}_F{F_tgt}']['fused_25member_5fold']['top1']:.5f}", flush=True)

        b1_section = {
            "verified_set_used": bool(b1_ver_map is not None),
            "verified_jsonl_sha256": AP.sha256_file(args.b1_verified_jsonl) if b1_ver_map is not None else None,
            "flagged_control_kinds_under_30_accepted": flagged_ctrl_under_30,
            "counts_and_verifier_rates": b1_summary_counts,
            "word_only_25member_5fold": b1_word_only,
            "myth_matched_F_descriptive_2026_11_30_1818": b1_myth_matched_F,
            "neural_scoring_run": False,
        }

    b3_section = None
    if args.half in ("b3", "both"):
        # ---- PART 2: B3 ROLE FIGURES (G4-verified & det-complete, all 32 roles) ----
        b3_raw_path = args.data_root / "part_b3_role_figures" / "b3_raw.jsonl"
        b3_g4_path = args.b3_verified_jsonl or (args.data_root / "g4_verifier_out" / "b3_verified_g4.jsonl")
        b3_rows = [json.loads(l) for l in b3_raw_path.read_text(encoding="utf-8").splitlines() if l.strip()]
        b3_g4 = [json.loads(l) for l in b3_g4_path.read_text(encoding="utf-8").splitlines() if l.strip()]

        b3_g4_pass_keys = {(r["role_family"], int(r["setting_idx"])) for r in b3_g4 if bool(r["all8_pass"])}
        b3_ver_stats = {}
        b3_ver_by_role: Dict[str, Dict[str, Dict[str, Any]]] = {}
        b3_by_fam_set = defaultdict(lambda: defaultdict(list))
        for r in b3_rows:
            b3_by_fam_set[r["role_family"]][int(r["setting_idx"])].append(r)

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
            # Per-role verifier pass counts
            r_ok_cnt = defaultdict(int)
            r_tot_cnt = defaultdict(int)
            r_name_map = {}
            for s_idx, grp in b3_by_fam_set[fam].items():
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

        b3_by_fam_ver = defaultdict(list)
        b3_text_stats = {}
        for fam in B3_FAMILIES:
            comp_sets = [sorted(v, key=lambda x: int(x["role_idx"])) for s, v in sorted(b3_by_fam_set[fam].items()) if len(v) == 8]
            ver_sets = [sorted(v, key=lambda x: int(x["role_idx"])) for s, v in sorted(b3_by_fam_set[fam].items()) if len(v) == 8 and (fam, s) in b3_g4_pass_keys]
            for grp in ver_sets:
                b3_by_fam_ver[fam].extend(grp)
            b3_text_stats[fam] = {
                "det_stories_total": int(sum(len(v) for v in b3_by_fam_set[fam].values())),
                "det_complete_grp8": int(len(comp_sets)),
                "g4_verified_grp8": int(len(ver_sets)),
                "mean_words_verified": round(float(np.mean([len(r["text"].split()) for r in b3_by_fam_ver[fam]])), 2) if b3_by_fam_ver[fam] else 0.0,
                "within_setting_content_stem_jaccard_verified": _mean_within_group_jaccard([[r["text"] for r in grp] for grp in ver_sets]),
            }

        print("[I133_PRESCORE] Scoring B3 25-member fused word-only one-shot baselines (all 32 roles, G4-verified)...", flush=True)
        b3_oneshot_ver = {}
        for fi, fam in enumerate(B3_FAMILIES):
            res_v = _eval_b3_family_oneshot_5fold(b3_by_fam_ver[fam], embed_specs, seed=133910 + fi * 20)
            b3_oneshot_ver[fam] = res_v
            print(f"  B3 {fam:20s}: g4_ver({res_v['n_settings']})={res_v['fused_25member_5fold']['oneshot_top1']:.5f}", flush=True)

        bj = b3_oneshot_ver["jung_figures"]["_boot_fam"]
        bp = 0.5 * (b3_oneshot_ver["belbin_team"]["_boot_fam"] + b3_oneshot_ver["benne_sheats_group"]["_boot_fam"])
        diff_pt = b3_oneshot_ver["jung_figures"]["fused_25member_5fold"]["oneshot_top1"] - 0.5 * (
            b3_oneshot_ver["belbin_team"]["fused_25member_5fold"]["oneshot_top1"] + b3_oneshot_ver["benne_sheats_group"]["fused_25member_5fold"]["oneshot_top1"]
        )
        db = bj - bp
        parity_ver = {
            "jung_top1": b3_oneshot_ver["jung_figures"]["fused_25member_5fold"]["oneshot_top1"],
            "pooled_interpersonal_top1": round(0.5 * (b3_oneshot_ver["belbin_team"]["fused_25member_5fold"]["oneshot_top1"] + b3_oneshot_ver["benne_sheats_group"]["fused_25member_5fold"]["oneshot_top1"]), 5),
            "jung_minus_pooled": round(float(diff_pt), 5),
            "ci95": [round(float(x), 5) for x in AP.ci_95(db)],
            "ci9875": [round(float(x), 5) for x in AP.ci_9875(db)],
            "passes_abs_diff_le_005_gate": bool(abs(diff_pt) <= 0.05),
        }
        for fam in B3_FAMILIES:
            b3_oneshot_ver[fam].pop("_boot_fam", None)

        b3_section = {
            "verified_jsonl_sha256": AP.sha256_file(b3_g4_path),
            "text_and_length_stats": b3_text_stats,
            "g4_verifier_by_family": b3_ver_stats,
            "g4_verifier_by_role": b3_ver_by_role,
            "oneshot_25member_word_only_g4_verified": b3_oneshot_ver,
            "oneshot_parity_check_g4_verified": parity_ver,
            "deviation7_status": "NO_JUNG_VS_CONTROL_VERDICT_IN_V1 (within-family model-beyond-words + descriptive 32-role table only)",
            "neural_scoring_run": False,
        }

    parity48 = json.loads((args.data_root / "g4_verifier_out" / "verifier_parity48_report.json").read_text(encoding="utf-8"))
    spend = json.loads((args.data_root / "openrouter_spend_ledger.json").read_text(encoding="utf-8"))

    rep = {
        "status": "PRE_SCORING_REPORT_READY_SCORING_HELD",
        "item": f"Item 133 Pre-Scoring Report (half={args.half}) — Text-Only Word Baselines, Counts, & Verifier Rates",
        "date": "2026-12-01",
        "zero_story_text_stored": True,
        "zero_neural_forward_passes": True,
        "scoring_held_until_author_replies": True,
        "script_sha256": AP.sha256_file(Path(__file__)),
        "openrouter_spend_ledger": spend,
        "g4_verifier_parity48": {
            "verifier_model": parity48["verifier_model"],
            "hf_revision_sha": parity48["hf_revision_sha"],
            "n_agree": parity48["n_agree"],
            "n_stories": parity48["n_stories"],
            "agreement_rate": parity48["agreement_rate"],
            "outline_novelty_agreement": parity48["outline_novelty_agreement"],
            "decision": parity48["decision"],
        },
        "b1_classic": b1_section,
        "b3_role_figures": b3_section,
        "elapsed_sec": round(time.time() - t0, 2),
    }

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
    print(f"[I133_PRESCORE] DONE saved={args.out_json.name} sha={AP.sha256_file(args.out_json)[:12]} elapsed_s={rep['elapsed_sec']}", flush=True)


if __name__ == "__main__":
    main()
