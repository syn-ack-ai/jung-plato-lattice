#!/usr/bin/env python3
"""
Pre-Registered Item 133 B1 Classic — Registered Primary 1 Neural-State Scorer (CPU ONLY).

PRE-COMMITTED STRICTLY BEFORE ANY B1 NEURAL STATE IS EXTRACTED OR READ.
Authority:
  - AUTHOR'S REPLY (2026-12-02 ~16:00 PT), Point 1:
      1. B1: RELEASE Primary 1 (D2-a, myth fusion gain over the 25-member word-only family)
         for scoring EXACTLY as registered.
      2. Primary 2 is recorded as STOPPED at the registered 133p-2 rule (acceptance-rate gap
         > 0.10: +0.22283 candidate, +0.15123 det-complete, all repair caps exhausted).
      3. Any myth-vs-control contrast (e.g., matched F=124 / equal-4x31) may be reported ONLY
         as exploratory and labelled so, beside the per-kind word-only baselines.
  - Item 133 Frozen Design (133a-133ag), Deviation 2 (`D2-a` 25-member word-only family &
    selection->test fusion), `133h` (neutral-corpus PCA-256), `133r` (selection-half depth
    choice + d30 + full 6-depth grid), Standing Rule (base models lead), Exception 6a (`133z`).

Strict Compliance Guarantees:
  1. Primary 1 (`D2-a` Myth Fusion Gain):
       - All 323 accepted post-move myth families (`1,615` stories, 5 per family) deterministically
         split 50/50 (`162` selection / `161` test, seed `133523`), locked by SHA-256 in
         `prereg_item133_b1_locked_523_split_manifest.json` BEFORE any neural extraction.
       - Strictly split-disjoint 25-member word-only family (16 declared lexical members +
         9 D1-a pseudo-models, calling `P133._build_25_word_grams` verbatim).
       - Exact unmodified `AP.fit_and_apply_selection_to_test_fusion_d2a` for `word25_only` and
         `word25_plus_model`, with paired family-clustered 10,000-draw bootstrap 98.75% CIs
         (Bonferroni-4) AND 95% CIs beside them, plus exact-tie share beside every top-1 figure.
  2. Primary 2 (`STOPPED`):
       - `primary2_myth_vs_control_verdict = "STOPPED_AT_133P2_ACCEPTANCE_GAP"` (enforced by
         assertion). No confirmatory Primary 2 claim is computed or emitted.
  3. Exploratory-Only Myth-vs-Control & Per-Kind Section:
       - Explicitly stamped `exploratory_only=True`, `primary2_stopped=True`, `no_primary2_claim=True`.
       - Matched `F=124` (`equal-4x31` control `62 sel / 62 test` vs matched-`F=124` myth
         `62 sel / 62 test`) fusion gains and exploratory difference, reported directly beside
         each control kind's own word-only 25-member baseline and per-kind fusion gain.
  4. Reads, Depths, & Models:
       - Registered `word_mean` primary read + `clause_end` legacy companion reported beside it.
       - All 6 registered depths (`15, 30, 50, 70, 85, 90%`), neutral-corpus PCA-256 (`133h`)
         fitted strictly on Wave B1/B2 `sec41_states_<mkey>.npz` (`tr_{read}_{d}[tr_ok]`).
       - Lead 6 base models + optional 7th `llama31_8b_base` beside them; 6 Exception-6a chat
         twins + optional 7th `llama31_8b` strictly for `133z` base-vs-chat contrast;
         `qwen38_27b` strictly excluded (B1 verifier; same-family Qwen disclosure on Qwen models).
  5. Privacy Firewall: ZERO story text written to JSON, stdout, or logs.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import archetype_probe_v1 as AP
import run_prereg_item133_prescoring_text_report_cpu as P133

CONTROL_KINDS = P133.CONTROL_KINDS
ALL_KINDS = ("myth",) + CONTROL_KINDS
DEPTHS_6 = (15, 30, 50, 70, 85, 90)

LEAD_BASE_6 = (
    "gemma4_31b_base",
    "gemma4_e4b_base",
    "qwen35_9b_base",
    "qwen3_06b_base",
    "mistral7b_base",
    "olmo3_7b_base",
)
OPTIONAL_7TH_BASE = "llama31_8b_base"

EXCEPTION_6A_CHAT_6 = (
    "gemma4_31b",
    "gemma4_e4b",
    "qwen35_9b",
    "qwen3_06b",
    "mistral7b",
    "olmo3_7b",
)
OPTIONAL_7TH_CHAT = "llama31_8b"

PAIRS_133Z_6 = tuple(zip(LEAD_BASE_6, EXCEPTION_6A_CHAT_6))
PAIR_133Z_7TH = (OPTIONAL_7TH_BASE, OPTIONAL_7TH_CHAT)
ALL_14_MODELS = LEAD_BASE_6 + (OPTIONAL_7TH_BASE,) + EXCEPTION_6A_CHAT_6 + (OPTIONAL_7TH_CHAT,)
EXCLUDED_VERIFIER_MODELS = ("qwen38_27b",)

EXPECTED_MV_VER_SHA = "bf226df6caf3ca5137ea6f3660b101983f132ed6dee54dc71c2c59f2057eea15"
EXPECTED_MV_RAW_SHA = "be1b104158ca89c6a7490bbe2b5ae9f65ad22d73737b588468796c0c5af2bf22"
PRIMARY2_STOPPED_VERDICT = "STOPPED_AT_133P2_ACCEPTANCE_GAP"

READ_SPECS = (
    {
        "read_key": "word_mean",
        "report_section": "registered_word_mean_primary",
        "sec41_prefix": "tr_word_mean",
        "b1_prefix": "word_mean_d",
        "is_legacy_companion": False,
        "label": "registered B1 primary whole-story read (word_mean)",
    },
    {
        "read_key": "clause_end",
        "report_section": "legacy_companion_clause_end",
        "sec41_prefix": "tr_clause_end",
        "b1_prefix": "clause_end_d",
        "is_legacy_companion": True,
        "label": "legacy read-position companion (clause_end), same D2-a matching and 25-member baselines",
    },
)

N_BOOT = 10000
SEED_SPLIT = 133523
SEED_BOOT_BASE = 133710
SEED_D2A_BASE = 133860


def _sha256_str_list(vals: Sequence[str]) -> str:
    return hashlib.sha256(json.dumps([str(x) for x in vals]).encode("utf-8")).hexdigest()


def _exact_tie_share(sims: np.ndarray, tol: float = 1e-12) -> float:
    mx = sims.max(axis=1, keepdims=True)
    n_max = np.sum(sims >= mx - tol, axis=1)
    return round(float(np.mean(n_max > 1)), 6)


def _fit_neutral_pca_from_matrix(X: np.ndarray, d_out: int = 256) -> Tuple[np.ndarray, np.ndarray, float]:
    """Exact `133h` neutral-corpus PCA-256 matching `archetype_probe_v1.py::fit_neutral_pca_256`."""
    Xd = np.asarray(X, dtype=np.float64)
    mu = Xd.mean(axis=0, keepdims=True)
    Xc = Xd - mu
    n, p = Xc.shape
    k = min(int(d_out), n - 1, p)
    if p <= n:
        cov = (Xc.T @ Xc) / float(n)
        vals, vecs = np.linalg.eigh(cov)
        idx = np.argsort(vals)[::-1][:k]
        V = vecs[:, idx]
    else:
        _, _, vt = np.linalg.svd(Xc, full_matrices=False)
        V = vt[:k].T
    Z = Xc @ V
    rms = max(1e-12, float(np.sqrt(np.mean(Z ** 2))))
    return mu, V, rms


def _kind_of(r: Dict[str, Any]) -> str:
    if r.get("half") == "myth" or r.get("cls") == "myth" or r.get("class_label") == "myth":
        return "myth"
    return str(r.get("control_kind") or "unknown")


def _split_half_ids(fids: Sequence[str], seed: int) -> Tuple[List[str], List[str]]:
    arr = list(fids)
    n = len(arr)
    rng = np.random.default_rng(seed)
    perm = rng.permutation(n).tolist()
    n_sel = (n + 1) // 2
    sel_idx = sorted(perm[:n_sel])
    test_idx = sorted(perm[n_sel:])
    sel = [arr[i] for i in sel_idx]
    test = [arr[i] for i in test_idx]
    assert len(set(sel) & set(test)) == 0 and len(sel) + len(test) == n
    return sel, test


def lock_manifest_and_extract_jsonl(
    data_root: Path,
    out_extract_jsonl: Path,
    out_manifest_json: Path,
) -> Dict[str, Any]:
    """Build deterministic locked 523-family B1 extraction JSONL (outside git) and zero-text split manifest (in git)."""
    rp = data_root / "part_b1_disguised_stories" / "repair_pipeline"
    mv_ver_p = rp / "b1_move_merged_verified_g4.jsonl"
    mv_raw_p = rp / "b1_move_repaired.jsonl"
    assert mv_ver_p.exists() and mv_raw_p.exists(), f"Missing B1 post-move files in {rp}"

    mv_ver_sha = AP.sha256_file(mv_ver_p)
    mv_raw_sha = AP.sha256_file(mv_raw_p)
    assert mv_ver_sha == EXPECTED_MV_VER_SHA, f"mv_ver SHA mismatch: {mv_ver_sha}"
    assert mv_raw_sha == EXPECTED_MV_RAW_SHA, f"mv_raw SHA mismatch: {mv_raw_sha}"

    mv_rows = [json.loads(ln) for ln in mv_ver_p.read_text(encoding="utf-8").splitlines() if ln.strip()]
    stories_all = [json.loads(ln) for ln in mv_raw_p.read_text(encoding="utf-8").splitlines() if ln.strip()]
    stories_by_fid: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for s in stories_all:
        stories_by_fid[str(s["fam_id"])].append(s)

    acc_fids_by_kind: Dict[str, List[str]] = {k: [] for k in ALL_KINDS}
    for r in mv_rows:
        if r["all5_pass"]:
            acc_fids_by_kind[_kind_of(r)].append(str(r["fam_id"]))

    n_myth = len(acc_fids_by_kind["myth"])
    n_ctrl_by_kind = {ck: len(acc_fids_by_kind[ck]) for ck in CONTROL_KINDS}
    n_ctrl = sum(n_ctrl_by_kind.values())
    assert n_myth == 323 and n_ctrl == 200, (n_myth, n_ctrl_by_kind)

    # Write locked extraction JSONL outside git in canonical kind -> mv_rows order -> slot 0..4
    locked_rows: List[Dict[str, Any]] = []
    for k in ALL_KINDS:
        cls_label = "myth" if k == "myth" else "control"
        for fid in acc_fids_by_kind[k]:
            grp = sorted(stories_by_fid[fid], key=lambda x: int(x.get("retelling", x.get("slot", 0))))
            assert len(grp) == 5, f"{fid}: expected 5 slots, got {len(grp)}"
            for slot_i, s in enumerate(grp):
                slot_num = int(s.get("retelling", s.get("slot", slot_i)))
                locked_rows.append({
                    "story_id": str(s.get("id") or s.get("story_id") or f"{fid}_s{slot_num}"),
                    "family_id": fid,
                    "class_label": cls_label,
                    "control_kind": "" if cls_label == "myth" else k,
                    "setting": str(s.get("setting", "")),
                    "slot": slot_num,
                    "text": str(s["text"]),
                })
    assert len(locked_rows) == 523 * 5

    out_extract_jsonl.parent.mkdir(parents=True, exist_ok=True)
    with out_extract_jsonl.open("w", encoding="utf-8") as wf:
        for r in locked_rows:
            wf.write(json.dumps(r, ensure_ascii=False) + "\n")
    extract_sha = AP.sha256_file(out_extract_jsonl)

    # Primary 1 registered 50/50 split of ALL 323 myth families
    myth_sel_162, myth_test_161 = _split_half_ids(acc_fids_by_kind["myth"], seed=SEED_SPLIT)
    assert len(myth_sel_162) == 162 and len(myth_test_161) == 161

    # Exploratory-only splits: per-kind 50/50, equal-4x31 control (62 sel / 62 test), matched-F124 myth (62 sel / 62 test)
    per_kind_splits: Dict[str, Dict[str, Any]] = {}
    min_ck = min(n_ctrl_by_kind.values())  # 31
    eq4_ctrl_sel: List[str] = []
    eq4_ctrl_test: List[str] = []
    for ci, ck in enumerate(CONTROL_KINDS):
        k_sel, k_test = _split_half_ids(acc_fids_by_kind[ck], seed=SEED_SPLIT + 100 + ci)
        per_kind_splits[ck] = {
            "n_total": len(acc_fids_by_kind[ck]),
            "n_selection": len(k_sel),
            "n_test": len(k_test),
            "selection_fids": k_sel,
            "test_fids": k_test,
            "selection_sha256": _sha256_str_list(k_sel),
            "test_sha256": _sha256_str_list(k_test),
        }
        # Stratified equal-4x31 subsample matching pre-scoring seed 133600+ci
        sub_idx = np.sort(np.random.default_rng(133600 + ci).choice(len(acc_fids_by_kind[ck]), size=min_ck, replace=False))
        sub_fids = [acc_fids_by_kind[ck][int(i)] for i in sub_idx.tolist()]
        s_eq, t_eq = _split_half_ids(sub_fids, seed=SEED_SPLIT + 200 + ci)
        # Ensure exact 62 sel / 62 test across 4 kinds (alternating 16/15 and 15/16)
        if ci % 2 == 1 and len(s_eq) == 16:
            s_eq, t_eq = t_eq, s_eq
        eq4_ctrl_sel.extend(s_eq)
        eq4_ctrl_test.extend(t_eq)
    assert len(eq4_ctrl_sel) == 62 and len(eq4_ctrl_test) == 62

    # Matched F=124 myth subsample matching pre-scoring seed 133541
    m124_idx = np.sort(np.random.default_rng(133541).choice(n_myth, size=4 * min_ck, replace=False))
    m124_fids = [acc_fids_by_kind["myth"][int(i)] for i in m124_idx.tolist()]
    m124_sel, m124_test = _split_half_ids(m124_fids, seed=SEED_SPLIT + 300)
    assert len(m124_sel) == 62 and len(m124_test) == 62

    manifest = {
        "status": "LOCKED_BEFORE_B1_NEURAL_EXTRACTION",
        "item": "Item 133 B1 Classic — Locked 523-Family Selection/Test Split Manifest (Zero Story Text)",
        "authority": "AUTHOR'S REPLY (2026-12-02 ~16:00 PT) Point 1: Primary 1 (D2-a myth fusion gain) RELEASED; Primary 2 STOPPED at 133p-2",
        "zero_story_text_stored": True,
        "script_sha256": AP.sha256_file(Path(__file__).resolve()),
        "primary2_myth_vs_control_verdict": PRIMARY2_STOPPED_VERDICT,
        "primary2_133p2_gaps": {
            "candidate_denom_gap_myth_minus_ctrl": 0.22283,
            "det_complete_denom_gap_myth_minus_ctrl": 0.15123,
            "remaining_repairable_families_under_cap": 0,
        },
        "input_hashes": {
            "b1_move_merged_verified_g4_sha256": mv_ver_sha,
            "b1_move_repaired_stories_sha256": mv_raw_sha,
            "locked_extract_2615_jsonl_name": out_extract_jsonl.name,
            "locked_extract_2615_jsonl_sha256": extract_sha,
        },
        "counts": {
            "n_families_total": 523,
            "n_stories_total": 2615,
            "n_myth_families": n_myth,
            "n_control_families_pooled": n_ctrl,
            "n_control_by_kind": n_ctrl_by_kind,
            "equal4_min_per_kind": min_ck,
        },
        "primary1_registered_myth_split_323": {
            "rule": "deterministic 50/50 family split of all 323 accepted post-move myth families (seed=133523; 162 selection / 161 test)",
            "seed": SEED_SPLIT,
            "n_selection": len(myth_sel_162),
            "n_test": len(myth_test_161),
            "selection_fids": myth_sel_162,
            "test_fids": myth_test_161,
            "selection_sha256": _sha256_str_list(myth_sel_162),
            "test_sha256": _sha256_str_list(myth_test_161),
        },
        "exploratory_only_splits": {
            "exploratory_only": True,
            "primary2_stopped": True,
            "no_primary2_claim": True,
            "equal4x31_control_124": {
                "n_selection": len(eq4_ctrl_sel),
                "n_test": len(eq4_ctrl_test),
                "selection_fids": eq4_ctrl_sel,
                "test_fids": eq4_ctrl_test,
                "selection_sha256": _sha256_str_list(eq4_ctrl_sel),
                "test_sha256": _sha256_str_list(eq4_ctrl_test),
            },
            "matched_F124_myth_124": {
                "n_selection": len(m124_sel),
                "n_test": len(m124_test),
                "selection_fids": m124_sel,
                "test_fids": m124_test,
                "selection_sha256": _sha256_str_list(m124_sel),
                "test_sha256": _sha256_str_list(m124_test),
            },
            "per_control_kind": per_kind_splits,
        },
    }
    out_manifest_json.parent.mkdir(parents=True, exist_ok=True)
    out_manifest_json.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(
        f"[B1_LOCK_MANIFEST] OK extract_sha={extract_sha[:12]} "
        f"myth_sel162={manifest['primary1_registered_myth_split_323']['selection_sha256'][:12]} "
        f"myth_test161={manifest['primary1_registered_myth_split_323']['test_sha256'][:12]} "
        f"manifest={out_manifest_json.name}",
        flush=True,
    )
    return manifest


def _compute_or_load_static_embs(
    texts: Sequence[str],
    stories_sha: str,
    cache_npz: Optional[Path],
) -> Dict[str, np.ndarray]:
    if cache_npz is not None and cache_npz.exists():
        with np.load(cache_npz, allow_pickle=False) as d:
            saved_sha = str(d["stories_sha256"].item())
            assert saved_sha == stories_sha, f"Static emb cache SHA mismatch: {saved_sha} != {stories_sha}"
            out = {k[len("emb_"):]: d[k].astype(np.float64) for k in d.files if k.startswith("emb_")}
            assert len(out) == 7
            return out
    embed_specs = AP.resolve_model_embed_specs()
    assert len(embed_specs) == 7
    out = {}
    for mname in sorted(embed_specs.keys()):
        out[mname] = AP.compute_mean_static_input_embeddings(mname, embed_specs[mname], texts)
    if cache_npz is not None:
        cache_npz.parent.mkdir(parents=True, exist_ok=True)
        pack: Dict[str, Any] = {"stories_sha256": np.array(stories_sha)}
        for mname, arr in out.items():
            pack[f"emb_{mname}"] = arr.astype(np.float32)
        np.savez(cache_npz, **pack)
    return out


def _build_split_group_ctx(
    rows: List[Dict[str, Any]],
    static_embs_all: Dict[str, np.ndarray],
    sel_fids: Sequence[str],
    test_fids: Sequence[str],
    boot_seed: int,
    d2a_seed: int,
    n_boot: int = N_BOOT,
) -> Dict[str, Any]:
    """Build strictly split-disjoint 25-member word-only LORO sims & fitted word-only baseline on a (sel, test) family group."""
    fid_to_rows: Dict[str, List[int]] = defaultdict(list)
    for i, r in enumerate(rows):
        fid_to_rows[str(r["family_id"])].append(i)

    sel_idx: List[int] = []
    sel_fc: List[int] = []
    for fi, fid in enumerate(sel_fids):
        r_is = fid_to_rows[fid]
        assert len(r_is) == 5
        sel_idx.extend(r_is)
        sel_fc.extend([fi] * 5)

    test_idx: List[int] = []
    test_fc: List[int] = []
    for fi, fid in enumerate(test_fids):
        r_is = fid_to_rows[fid]
        assert len(r_is) == 5
        test_idx.extend(r_is)
        test_fc.extend([fi] * 5)

    sel_idx_arr = np.array(sel_idx, dtype=np.int32)
    test_idx_arr = np.array(test_idx, dtype=np.int32)
    sel_fc_arr = np.array(sel_fc, dtype=np.int32)
    test_fc_arr = np.array(test_fc, dtype=np.int32)
    sel_F, test_F = len(sel_fids), len(test_fids)

    embed_specs_dummy = {k: {} for k in sorted(static_embs_all.keys())}
    s_texts = [rows[i]["text"] for i in sel_idx]
    t_texts = [rows[i]["text"] for i in test_idx]
    s_static = {m: arr[sel_idx_arr] for m, arr in static_embs_all.items()}
    t_static = {m: arr[test_idx_arr] for m, arr in static_embs_all.items()}

    s_grams = P133._build_25_word_grams(s_texts, embed_specs_dummy, precomputed_static=s_static)
    t_grams = P133._build_25_word_grams(t_texts, embed_specs_dummy, precomputed_static=t_static)
    s_sims = {k: AP.eval_loro_from_gram(G, sel_fc_arr, sel_F)["sims"] for k, G in s_grams.items()}
    t_sims = {k: AP.eval_loro_from_gram(G, test_fc_arr, test_F)["sims"] for k, G in t_grams.items()}

    test_boot_draws = AP.make_cluster_bootstrap_draws(test_F, n_boot=n_boot, seed=boot_seed)
    word25_d2a = AP.fit_and_apply_selection_to_test_fusion_d2a(
        s_sims, sel_fc_arr, sel_F, t_sims, test_fc_arr, test_F, test_boot_draws, n_cv_folds=5, seed=d2a_seed
    )

    return {
        "sel_idx": sel_idx_arr,
        "test_idx": test_idx_arr,
        "sel_fc": sel_fc_arr,
        "test_fc": test_fc_arr,
        "sel_F": sel_F,
        "test_F": test_F,
        "sel_word_sims": s_sims,
        "test_word_sims": t_sims,
        "test_boot_draws": test_boot_draws,
        "d2a_seed": d2a_seed,
        "word25_d2a": word25_d2a,
        "word25_summary": {
            "n_selection_families": sel_F,
            "n_test_families": test_F,
            "chance_test_top1": round(1.0 / test_F, 6),
            "selected_l2_reg": word25_d2a["selected_l2_reg"],
            "selection_cv_top1": word25_d2a["selection_cv_top1"],
            "test_top1": word25_d2a["test_top1"],
            "test_top1_ci95": word25_d2a["test_top1_ci95"],
            "test_top1_ci9875": word25_d2a["test_top1_ci9875"],
            "test_top5": word25_d2a["test_top5"],
            "word_tfidf_test_tie_share": _exact_tie_share(t_sims["word_tfidf_full"]),
        },
    }


def _score_model_d2a_on_group(
    Z_all: np.ndarray,
    ctx: Dict[str, Any],
    mkey: str,
    run_fusion: bool = True,
) -> Dict[str, Any]:
    """Score standalone LORO + exact D2-a fusion gain over the 25-member word-only baseline on a locked split group."""
    G_sel = AP.centered_gram(Z_all[ctx["sel_idx"]], center=True)
    G_test = AP.centered_gram(Z_all[ctx["test_idx"]], center=True)
    ev_sel = AP.eval_loro_from_gram(G_sel, ctx["sel_fc"], ctx["sel_F"])
    ev_test = AP.eval_loro_from_gram(G_test, ctx["test_fc"], ctx["test_F"])

    b_st = AP.cluster_bootstrap_mean(ev_test["top1_vec"], ctx["test_fc"], ctx["test_F"], ctx["test_boot_draws"])
    out: Dict[str, Any] = {
        "selection_standalone_top1": round(float(ev_sel["top1"]), 6),
        "test_standalone_top1": round(float(ev_test["top1"]), 6),
        "test_standalone_exact_tie_share": _exact_tie_share(ev_test["sims"]),
        "test_standalone_ci95": AP.ci_95(b_st),
        "test_standalone_ci9875": AP.ci_9875(b_st),
        "test_standalone_top5": round(float(ev_test["top5"]), 6),
    }
    if not run_fusion:
        return out

    sel_plus = dict(ctx["sel_word_sims"])
    test_plus = dict(ctx["test_word_sims"])
    sel_plus[f"model_{mkey}"] = ev_sel["sims"]
    test_plus[f"model_{mkey}"] = ev_test["sims"]
    fused = AP.fit_and_apply_selection_to_test_fusion_d2a(
        sel_plus, ctx["sel_fc"], ctx["sel_F"],
        test_plus, ctx["test_fc"], ctx["test_F"],
        ctx["test_boot_draws"], n_cv_folds=5, seed=ctx["d2a_seed"],
    )
    w_base = ctx["word25_d2a"]
    gain_boot = fused["_boot_t1"] - w_base["_boot_t1"]
    gain_pt = float(fused["test_top1"] - w_base["test_top1"])
    ci9875 = AP.ci_9875(gain_boot)
    ci95 = AP.ci_95(gain_boot)
    out.update({
        "word25_test_top1": w_base["test_top1"],
        "fused_word25_plus_model_test_top1": fused["test_top1"],
        "fused_selected_l2_reg": fused["selected_l2_reg"],
        "fused_model_weight_share": fused["normalized_weights"].get(f"model_{mkey}", 0.0),
        "d2a_fusion_gain": round(gain_pt, 6),
        "d2a_fusion_gain_ci95": ci95,
        "d2a_fusion_gain_ci9875": ci9875,
        "d2a_gain_ci9875_gt_0": bool(ci9875[0] > 0.0),
        "_gain_boot": gain_boot,
    })
    return out


def _strip_private(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {k: _strip_private(v) for k, v in obj.items() if not str(k).startswith("_")}
    if isinstance(obj, list):
        return [_strip_private(v) for v in obj]
    return obj


def _aggregate_models(per_model: Dict[str, Dict[str, Any]], keys: Sequence[str], depth_key: str) -> Dict[str, Any]:
    present = [k for k in keys if k in per_model]
    if not present:
        return {"n_models": 0, "models_present": []}
    gains = [float(per_model[k][depth_key]["d2a_fusion_gain"]) for k in present]
    st_t1 = [float(per_model[k][depth_key]["test_standalone_top1"]) for k in present]
    n_pos = sum(1 for k in present if bool(per_model[k][depth_key]["d2a_gain_ci9875_gt_0"]))
    boot_stack = np.stack([per_model[k][depth_key]["_gain_boot"] for k in present], axis=0)
    mean_boot = boot_stack.mean(axis=0)
    return {
        "n_models": len(present),
        "models_present": present,
        "mean_test_standalone_top1": round(float(np.mean(st_t1)), 6),
        "mean_d2a_fusion_gain": round(float(np.mean(gains)), 6),
        "mean_d2a_fusion_gain_ci95": AP.ci_95(mean_boot),
        "mean_d2a_fusion_gain_ci9875": AP.ci_9875(mean_boot),
        "n_models_ci9875_gt_0": int(n_pos),
    }


def _self_test() -> None:
    rng = np.random.default_rng(133911)
    n_sel_f, n_test_f = 16, 16
    sel_fc = np.repeat(np.arange(n_sel_f, dtype=np.int32), 5)
    test_fc = np.repeat(np.arange(n_test_f, dtype=np.int32), 5)
    n_s, n_t = len(sel_fc), len(test_fc)

    # Synthetic noisy 25-member word-only sims
    sel_w = {f"w{i}": rng.normal(0.0, 0.2, size=(n_s, n_sel_f)) for i in range(4)}
    test_w = {f"w{i}": rng.normal(0.0, 0.2, size=(n_t, n_test_f)) for i in range(4)}
    draws = AP.make_cluster_bootstrap_draws(n_test_f, n_boot=300, seed=133912)
    w25 = AP.fit_and_apply_selection_to_test_fusion_d2a(sel_w, sel_fc, n_sel_f, test_w, test_fc, n_test_f, draws, seed=133913)
    ctx = {
        "sel_idx": np.arange(n_s, dtype=np.int32),
        "test_idx": np.arange(n_s, n_s + n_t, dtype=np.int32),
        "sel_fc": sel_fc,
        "test_fc": test_fc,
        "sel_F": n_sel_f,
        "test_F": n_test_f,
        "sel_word_sims": sel_w,
        "test_word_sims": test_w,
        "test_boot_draws": draws,
        "d2a_seed": 133913,
        "word25_d2a": w25,
    }
    # Case 1: planted orthogonal family signal -> clear positive D2-a fusion gain
    protos_s = rng.normal(0.0, 1.0, size=(n_sel_f, 32))
    protos_t = rng.normal(0.0, 1.0, size=(n_test_f, 32))
    Z_sig = np.vstack([protos_s[sel_fc] + rng.normal(0.0, 0.3, (n_s, 32)), protos_t[test_fc] + rng.normal(0.0, 0.3, (n_t, 32))])
    r_sig = _score_model_d2a_on_group(Z_sig, ctx, "planted", run_fusion=True)
    assert r_sig["d2a_fusion_gain"] > 0.35 and r_sig["d2a_gain_ci9875_gt_0"] is True, r_sig

    # Case 2: pure noise -> near-zero fusion gain
    Z_noise = rng.normal(0.0, 1.0, size=(n_s + n_t, 32))
    r_noise = _score_model_d2a_on_group(Z_noise, ctx, "noise", run_fusion=True)
    assert abs(r_noise["d2a_fusion_gain"]) < 0.15, r_noise
    assert PRIMARY2_STOPPED_VERDICT == "STOPPED_AT_133P2_ACCEPTANCE_GAP"
    print(
        f"[ITEM133_B1_SCORER_SELF_TEST] PASS | planted_gain={r_sig['d2a_fusion_gain']:+.4f} "
        f"noise_gain={r_noise['d2a_fusion_gain']:+.4f} primary2={PRIMARY2_STOPPED_VERDICT}",
        flush=True,
    )


def score_b1_neural(args: argparse.Namespace) -> None:
    t0 = time.time()
    manifest = json.loads(args.manifest_json.read_text(encoding="utf-8"))
    assert manifest["primary2_myth_vs_control_verdict"] == PRIMARY2_STOPPED_VERDICT
    stories_sha = AP.sha256_file(args.stories_jsonl)
    assert stories_sha == manifest["input_hashes"]["locked_extract_2615_jsonl_sha256"], "Locked B1 JSONL SHA mismatch!"

    rows = [json.loads(ln) for ln in args.stories_jsonl.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(rows) == 2615
    texts = [r["text"] for r in rows]

    # Verify Primary 1 myth split hashes verbatim
    p1 = manifest["primary1_registered_myth_split_323"]
    assert _sha256_str_list(p1["selection_fids"]) == p1["selection_sha256"]
    assert _sha256_str_list(p1["test_fids"]) == p1["test_sha256"]

    static_embs_all = _compute_or_load_static_embs(texts, stories_sha, args.static_emb_cache)

    print("[B1_SCORE] Building strictly split-disjoint 25-member word-only baselines...", flush=True)
    ctx_primary1 = _build_split_group_ctx(
        rows, static_embs_all, p1["selection_fids"], p1["test_fids"],
        boot_seed=SEED_BOOT_BASE, d2a_seed=SEED_D2A_BASE, n_boot=args.n_boot,
    )
    exp_sp = manifest["exploratory_only_splits"]
    ctx_eq4_ctrl = _build_split_group_ctx(
        rows, static_embs_all, exp_sp["equal4x31_control_124"]["selection_fids"], exp_sp["equal4x31_control_124"]["test_fids"],
        boot_seed=SEED_BOOT_BASE + 100, d2a_seed=SEED_D2A_BASE + 100, n_boot=args.n_boot,
    )
    ctx_m124_myth = _build_split_group_ctx(
        rows, static_embs_all, exp_sp["matched_F124_myth_124"]["selection_fids"], exp_sp["matched_F124_myth_124"]["test_fids"],
        boot_seed=SEED_BOOT_BASE + 200, d2a_seed=SEED_D2A_BASE + 200, n_boot=args.n_boot,
    )
    ctx_per_kind = {}
    for ci, ck in enumerate(CONTROL_KINDS):
        ksp = exp_sp["per_control_kind"][ck]
        ctx_per_kind[ck] = _build_split_group_ctx(
            rows, static_embs_all, ksp["selection_fids"], ksp["test_fids"],
            boot_seed=SEED_BOOT_BASE + 300 + ci * 20, d2a_seed=SEED_D2A_BASE + 300 + ci * 20, n_boot=args.n_boot,
        )

    avail_models: List[str] = []
    for mkey in ALL_14_MODELS:
        if mkey in EXCLUDED_VERIFIER_MODELS:
            continue
        if (args.b1_dir / f"item133_b1_states_{mkey}.npz").exists() and (args.sec41_dir / f"sec41_states_{mkey}.npz").exists():
            avail_models.append(mkey)
    assert avail_models, f"No B1 state files found in {args.b1_dir}"
    print(f"[B1_SCORE] Scoring {len(avail_models)} models: {avail_models}", flush=True)

    sections: Dict[str, Any] = {}
    for rspec in READ_SPECS:
        rkey = rspec["read_key"]
        per_model_p1: Dict[str, Any] = {}
        per_model_exp: Dict[str, Any] = {}

        for mkey in avail_models:
            b1_npz = args.b1_dir / f"item133_b1_states_{mkey}.npz"
            sec_npz = args.sec41_dir / f"sec41_states_{mkey}.npz"
            with np.load(b1_npz, allow_pickle=False) as db1, np.load(sec_npz, allow_pickle=False) as dsec:
                tr_ok = dsec["tr_ok"].astype(bool)
                grid_p1: Dict[str, Any] = {}
                Z_by_d: Dict[int, np.ndarray] = {}
                for d in DEPTHS_6:
                    X_tr = dsec[f"{rspec['sec41_prefix']}_{d}"][tr_ok].astype(np.float64)
                    pca_t = _fit_neutral_pca_from_matrix(X_tr, d_out=256)
                    X_b1 = db1[f"{rspec['b1_prefix']}{d}"].astype(np.float64)
                    Z_b1 = AP.project_neutral_pca(X_b1, pca_t)
                    Z_by_d[d] = Z_b1
                    grid_p1[f"d{d}"] = _score_model_d2a_on_group(Z_b1, ctx_primary1, mkey, run_fusion=True)

            # 133r: single depth d* chosen strictly on selection_162 (highest standalone LORO top-1)
            d_star = max(DEPTHS_6, key=lambda d: grid_p1[f"d{d}"]["selection_standalone_top1"])
            per_model_p1[mkey] = {
                "same_family_verifier_disclosure": bool(mkey.startswith("qwen")),
                "b1_states_npz_sha256": AP.sha256_file(b1_npz),
                "selected_depth_d_star_on_sel162": int(d_star),
                "primary1_at_d_star": grid_p1[f"d{d_star}"],
                "primary1_at_d30": grid_p1["d30"],
                "full_6depth_grid": grid_p1,
            }

            # Exploratory-only matched F=124 (equal-4x31 control vs matched F=124 myth) & per-kind at d*
            Z_star = Z_by_d[d_star]
            r_m124 = _score_model_d2a_on_group(Z_star, ctx_m124_myth, mkey, run_fusion=True)
            r_c124 = _score_model_d2a_on_group(Z_star, ctx_eq4_ctrl, mkey, run_fusion=True)
            diff_boot = r_m124["_gain_boot"] - r_c124["_gain_boot"]
            diff_pt = float(r_m124["d2a_fusion_gain"] - r_c124["d2a_fusion_gain"])
            per_kind_res = {ck: _score_model_d2a_on_group(Z_star, ctx_per_kind[ck], mkey, run_fusion=True) for ck in CONTROL_KINDS}
            per_model_exp[mkey] = {
                "exploratory_only": True,
                "primary2_stopped": True,
                "depth_used_d_star": int(d_star),
                "matched_F124_myth": r_m124,
                "equal4x31_control_124": r_c124,
                "exploratory_diff_myth124_minus_ctrl124_gain": {
                    "point": round(diff_pt, 6),
                    "ci95": AP.ci_95(diff_boot),
                    "ci9875": AP.ci_9875(diff_boot),
                },
                "per_control_kind": per_kind_res,
            }
            print(
                f"  [B1:{rkey}:{mkey}] d*={d_star:2d} | P1 myth323 gain={grid_p1[f'd{d_star}']['d2a_fusion_gain']:+.4f} "
                f"ci9875={grid_p1[f'd{d_star}']['d2a_fusion_gain_ci9875']} (st={grid_p1[f'd{d_star}']['test_standalone_top1']:.4f}) | "
                f"EXP m124-c124={diff_pt:+.4f}",
                flush=True,
            )

        # 133z base-vs-chat pairs (Exception 6a)
        pairs_133z = {}
        for base_k, chat_k in list(PAIRS_133Z_6) + [PAIR_133Z_7TH]:
            if base_k in per_model_p1 and chat_k in per_model_p1:
                b_d = per_model_p1[base_k]["primary1_at_d_star"]
                c_d = per_model_p1[chat_k]["primary1_at_d_star"]
                d_boot = c_d["_gain_boot"] - b_d["_gain_boot"]
                pairs_133z[f"{base_k}_vs_{chat_k}"] = {
                    "base_d_star": per_model_p1[base_k]["selected_depth_d_star_on_sel162"],
                    "chat_d_star": per_model_p1[chat_k]["selected_depth_d_star_on_sel162"],
                    "base_gain": b_d["d2a_fusion_gain"],
                    "chat_gain": c_d["d2a_fusion_gain"],
                    "chat_minus_base_gain": round(float(c_d["d2a_fusion_gain"] - b_d["d2a_fusion_gain"]), 6),
                    "chat_minus_base_ci95": AP.ci_95(d_boot),
                    "chat_minus_base_ci9875": AP.ci_9875(d_boot),
                }

        sections[rspec["report_section"]] = {
            "read_key": rkey,
            "is_legacy_companion": rspec["is_legacy_companion"],
            "label": rspec["label"],
            "primary1_word25_baseline_myth_test161": ctx_primary1["word25_summary"],
            "primary1_aggregates_at_d_star": {
                "lead_base_6": _aggregate_models(per_model_p1, LEAD_BASE_6, "primary1_at_d_star"),
                "lead_base_6_plus_llama7th": _aggregate_models(per_model_p1, LEAD_BASE_6 + (OPTIONAL_7TH_BASE,), "primary1_at_d_star"),
                "exception6a_chat_6": _aggregate_models(per_model_p1, EXCEPTION_6A_CHAT_6, "primary1_at_d_star"),
            },
            "primary1_aggregates_at_d30": {
                "lead_base_6": _aggregate_models(per_model_p1, LEAD_BASE_6, "primary1_at_d30"),
                "lead_base_6_plus_llama7th": _aggregate_models(per_model_p1, LEAD_BASE_6 + (OPTIONAL_7TH_BASE,), "primary1_at_d30"),
            },
            "primary1_per_model": _strip_private(per_model_p1),
            "exception6a_133z_base_vs_chat": pairs_133z,
            "exploratory_only_myth_vs_control_and_per_kind": {
                "exploratory_only": True,
                "primary2_stopped": True,
                "no_primary2_claim": True,
                "word25_baselines_by_group": {
                    "matched_F124_myth_test62": ctx_m124_myth["word25_summary"],
                    "equal4x31_control_test62": ctx_eq4_ctrl["word25_summary"],
                    "per_control_kind": {ck: ctx_per_kind[ck]["word25_summary"] for ck in CONTROL_KINDS},
                },
                "per_model": _strip_private(per_model_exp),
            },
        }

    report = {
        "status": "PREREG_ITEM133_B1_PRIMARY1_SCORED_PRIMARY2_STOPPED",
        "item": "Item 133 B1 Classic — Registered Primary 1 Neural Scoring Report (Primary 2 STOPPED at 133p-2)",
        "authority": "AUTHOR'S REPLY (2026-12-02 ~16:00 PT) Point 1",
        "zero_story_text_stored": True,
        "script_sha256": AP.sha256_file(Path(__file__).resolve()),
        "manifest_sha256": AP.sha256_file(args.manifest_json),
        "locked_extract_jsonl_sha256": stories_sha,
        "excluded_verifier_models": list(EXCLUDED_VERIFIER_MODELS),
        "primary2_myth_vs_control_verdict": PRIMARY2_STOPPED_VERDICT,
        "primary2_133p2_gaps": manifest["primary2_133p2_gaps"],
        "models_scored": avail_models,
        "sections": sections,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    assert report["primary2_myth_vs_control_verdict"] == PRIMARY2_STOPPED_VERDICT
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"[B1_SCORE] DONE_OK json={args.out_json.name} sha={AP.sha256_file(args.out_json)[:12]} elapsed={report['elapsed_sec']}s", flush=True)


def main() -> None:
    repo_root = Path(__file__).resolve().parents[5]
    ap = argparse.ArgumentParser(description="Pre-Registered Item 133 B1 Neural Scorer (Primary 1 released; Primary 2 STOPPED)")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--mode", choices=("lock_manifest", "score"), default="score")
    ap.add_argument("--data-root", type=Path, default=repo_root.parent / "item133_probe_v1_data")
    ap.add_argument(
        "--stories-jsonl",
        type=Path,
        default=repo_root.parent / "item133_probe_v1_data" / "part_b1_disguised_stories" / "b1_523_locked_for_extract.jsonl",
    )
    ap.add_argument(
        "--manifest-json",
        type=Path,
        default=SCRIPT_DIR.parent / "v4_reasoning_unlock" / "prereg_item133_b1_locked_523_split_manifest.json",
    )
    ap.add_argument("--b1-dir", type=Path, default=repo_root.parent / "item133_b1_states")
    ap.add_argument("--sec41-dir", type=Path, default=repo_root.parent / "partb_gpu_states" / "sec41_states")
    ap.add_argument(
        "--static-emb-cache",
        type=Path,
        default=repo_root.parent / "item133_probe_v1_data" / "part_b1_disguised_stories" / "b1_523_static_embs_cache.npz",
    )
    ap.add_argument(
        "--out-json",
        type=Path,
        default=SCRIPT_DIR.parent / "v4_reasoning_unlock" / "prereg_item133_b1_primary1_neural_report.json",
    )
    ap.add_argument("--n-boot", type=int, default=N_BOOT)
    args = ap.parse_args()

    if args.self_test:
        _self_test()
        return
    if args.mode == "lock_manifest":
        lock_manifest_and_extract_jsonl(args.data_root, args.stories_jsonl, args.manifest_json)
        return
    score_b1_neural(args)


if __name__ == "__main__":
    main()
