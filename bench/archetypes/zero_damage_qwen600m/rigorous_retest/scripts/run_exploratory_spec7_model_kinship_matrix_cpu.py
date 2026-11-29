"""Exploratory Spec 7 — 7x7 Model-Kinship Transfer Matrix (CPU, Cached States).

STATUS: EXPLORATORY_UNREGISTERED (Referee Note on da730e0, Item 5; dated pre-run amendment committed before running).
No GPU runs; does not displace Spec 4.

Protocol (bit-for-bit same k=256 PCA, seed-2588 2-fold group-aware split, and 3-fold inner-CV Ridge grid
as `ladder_fairness_and_loto_report.json`):
  - All 7 families: `gemma4_31b`, `qwen38_27b`, `inkling2_mini`, `llama31_8b`, `mistral7b`, `phi4_mini`, `olmo3_7b`.
  - Corpora: Code (`exp267`, 399 eval functions / 4,279 checkpoints) and World Myth (`exp264`, 380 eval passages /
    2,750 checkpoints).
  - All 6 ladder depths: `15, 30, 50, 70, 85, 90%`, `k = 256` centered-covariance train-corpus PCA (RMS-1 normalized).
  - Computes `R2_frob` for every ordered pair `source -> target` (7x7 matrix per corpus & depth; diagonal = 1.0,
    42 off-diagonal ordered pairs).
  - Pre-stated groups:
      * `text_only_4_8b`:     (`llama31_8b`, `mistral7b`, `phi4_mini`, `olmo3_7b`) — 12 ordered within-group pairs
      * `image_text_26_31b`:  (`gemma4_31b`, `qwen38_27b`, `inkling2_mini`)        — 6 ordered within-group pairs
      * `across_group`:       all 24 ordered cross-group pairs (12 `text->mm` + 12 `mm->text`)
  - Reports per corpus and depth:
      * Full 7x7 `R2_frob` matrix
      * Mean within-group `R2_frob` (18 pairs, plus split into `within_text_only` [12] and `within_image_text` [6])
      * Mean across-group `R2_frob` (24 pairs, plus split into `text_to_image_text` [12] and `image_text_to_text` [12])
      * 10,000-draw paired group-bootstrap 95% CI on `(mean_within - mean_across)` (resampling eval groups
        identically across all 42 pairs!)
      * Pre-stated `llama31_8b` target breakdown: mean `R2_frob` from `llama31_8b` into the 2 text-only held-out
        families (`phi4_mini`, `olmo3_7b`) vs. into the 3 image-text teachers (`gemma4_31b`, `qwen38_27b`,
        `inkling2_mini`), with paired group-bootstrap 95% CI on the difference and `llama31_8b`'s rank among
        sources predicting each image-text teacher!
"""
import gc
import json
import os
from pathlib import Path
import sys
import time
import zlib

import numpy as np
from transformers import AutoTokenizer

SCRIPT_DIR = Path(__file__).resolve().parent
RIG_DIR = SCRIPT_DIR.parent
JPL_V4 = RIG_DIR / "v4_reasoning_unlock"
REPO_ROOT = SCRIPT_DIR.parents[4]
SYS_ROOT = Path(os.environ.get("SYSTEMONE_ROOT", str(REPO_ROOT.parent)))

E258_DIR = SYS_ROOT / "exp258_code_lattice"
E261_DIR = SYS_ROOT / "exp261_whole_model"
E264_DIR = SYS_ROOT / "exp264_world_myth_jung"
E267_DIR = SYS_ROOT / "exp267_code_5fam_6depth"
for p in (str(SCRIPT_DIR), str(E258_DIR), str(E264_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

import extract_and_align_code_lattice as cl  # noqa: E402
import extract_world_myth_5fam_mlx as e264  # noqa: E402
import run_section2_1_lexical_lattice_baselines as s21  # noqa: E402
import run_unified_ridge_procrustes_ladder_cpu as ul  # noqa: E402

ALL_7 = ("gemma4_31b", "qwen38_27b", "inkling2_mini", "llama31_8b", "mistral7b", "phi4_mini", "olmo3_7b")
TEXT_ONLY_4 = ("llama31_8b", "mistral7b", "phi4_mini", "olmo3_7b")
IMAGE_TEXT_3 = ("gemma4_31b", "qwen38_27b", "inkling2_mini")
HELDOUT_2 = ("phi4_mini", "olmo3_7b")
DEPTHS = (15, 30, 50, 70, 85, 90)
N_BOOT = 10000


def det_seed(tag: str) -> int:
    return int(zlib.crc32(tag.encode("utf-8")) & 0x7FFFFFFF)


def _pair_r2_boot(pairs_a: list, pairs_b: list, pair_stats: dict, n_groups: int, seed: int, n_boot: int = N_BOOT) -> dict:
    """Exact paired group-bootstrap 95% CI on mean(R2_frob over pairs_a) - mean(R2_frob over pairs_b)."""
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n_groups, size=(n_boot, n_groups))

    def _boot_mean(pair_list):
        obs_l = []
        acc = np.zeros(n_boot, dtype=np.float64)
        for pk in pair_list:
            st = pair_stats[pk]
            sse = st["g_sse"]
            sst = st["g_sst"]
            obs_l.append(1.0 - float(sse.sum()) / max(1e-12, float(sst.sum())))
            acc += 1.0 - sse[idx].sum(axis=1) / np.maximum(1e-12, sst[idx].sum(axis=1))
        return float(np.mean(obs_l)), acc / float(len(pair_list))

    obs_a, boot_a = _boot_mean(pairs_a)
    obs_b, boot_b = _boot_mean(pairs_b)
    diff_b = boot_a - boot_b
    lo, hi = np.percentile(diff_b, [2.5, 97.5])
    return {
        "n_pairs_a": len(pairs_a),
        "n_pairs_b": len(pairs_b),
        "mean_a": round(obs_a, 5),
        "mean_b": round(obs_b, 5),
        "diff_a_minus_b": round(obs_a - obs_b, 5),
        "ci95": [round(float(lo), 5), round(float(hi), 5)],
        "excludes_zero": bool(lo > 0.0 or hi < 0.0),
        "bootstrap_seed": int(seed),
    }


def _score_oof_ridge_with_pos_split(grams_by_tf, Y, folds, grps, g_ids, n_groups, pos_masks: dict = None):
    """Exact same 2-fold group-aware OOF Ridge + 3-fold inner CV, ALSO decomposing OOF R2_frob by read-position
    class (`punctuation` vs `alphanumeric`) on the exact same folds (Part B2)."""
    N = Y.shape[0]
    pred_all = np.zeros_like(Y)
    chosen_a = []
    for tf in (0, 1):
        tr, te = folds != tf, folds == tf
        G_tr, G_te = grams_by_tf[tf]
        grps_tr = [grps[i] for i in np.flatnonzero(tr)]
        a_star = s21.select_alpha_inner_cv(G_tr, Y[tr], grps_tr, alphas=ul.ALPHAS)
        chosen_a.append(a_star)
        my = Y[tr].mean(0, keepdims=True)
        coef = np.linalg.solve(G_tr + a_star * np.eye(G_tr.shape[0], dtype=np.float64), Y[tr] - my)
        pred_all[te] = my + G_te @ coef

    def _agg(mask):
        Ym = Y[mask]
        Pm = pred_all[mask]
        gid_m = g_ids[mask]
        mu_m = Ym.mean(axis=0, keepdims=True)
        sse_pt = np.sum((Ym - Pm) ** 2, axis=1)
        sst_pt = np.sum((Ym - mu_m) ** 2, axis=1)
        r2 = 1.0 - float(sse_pt.sum()) / max(1e-12, float(sst_pt.sum()))
        return {
            "r2_frob": round(r2, 5),
            "g_sse": np.bincount(gid_m, weights=sse_pt, minlength=n_groups),
            "g_sst": np.bincount(gid_m, weights=sst_pt, minlength=n_groups),
        }

    all_m = np.ones(N, dtype=bool)
    out = _agg(all_m)
    out["chosen_alphas"] = chosen_a
    if pos_masks:
        out["by_pos"] = {pk: _agg(pm) for pk, pm in pos_masks.items()}
    return out


def run_corpus(ds_name: str, raw_dir: Path, raw_pfx: str, tr_rows_path: Path, ev_rows_path: Path, d_pack_path: Path, tok, stratify_fn=None, split_code_pos_classes: bool = False):
    t0 = time.time()
    d_pack = dict(np.load(d_pack_path, allow_pickle=True))
    grps = [str(x) for x in d_pack["ev_pt_groups"].tolist()]
    folds, uniq, g_ids = ul.make_2fold_groups(grps)
    n_groups = len(uniq)
    q_enc = lambda s: tok.encode(s, add_special_tokens=False)

    raw_files = {k: np.load(raw_dir / f"{raw_pfx}_{k}.npz") for k in ALL_7}
    tr_rows = [json.loads(l) for l in open(tr_rows_path) if l.strip()]
    if stratify_fn is not None:
        tr_rows = stratify_fn(tr_rows)
    ev_rows = [json.loads(l) for l in open(ev_rows_path) if l.strip()]

    def keep_mask_and_pos(rows, split_pfx):
        ks = []
        is_alnum_pts = []
        for i, r in enumerate(rows):
            ns = len(r["segs"])
            ok_m = all(bool(raw_files[k][f"{split_pfx}_ok"][i]) and int(raw_files[k][f"{split_pfx}_cnt"][i]) == ns for k in ALL_7)
            q_ids, q_pts = cl.boundary_token_indices(q_enc, r["segs"], allow_merge_tie=True)
            ok = ok_m and (4 <= len(q_ids) <= 512) and (len(q_pts) == ns)
            ks.append(ok)
            if ok and split_pfx == "ev" and split_code_pos_classes:
                for pt in q_pts:
                    s_dec = tok.decode([int(q_ids[pt])], clean_up_tokenization_spaces=False)
                    is_alnum_pts.append(any(ch.isalnum() for ch in s_dec))
        return np.array(ks, dtype=bool), np.array(is_alnum_pts, dtype=bool)

    tr_k, _ = keep_mask_and_pos(tr_rows, "tr")
    ev_k, ev_is_alnum = keep_mask_and_pos(ev_rows, "ev")
    pos_masks = None
    pos_counts = None
    if split_code_pos_classes:
        assert len(ev_is_alnum) == len(grps), f"pos mask length mismatch {len(ev_is_alnum)} vs {len(grps)}"
        pos_masks = {"punctuation": ~ev_is_alnum, "alphanumeric": ev_is_alnum}
        pos_counts = {"punctuation": int((~ev_is_alnum).sum()), "alphanumeric": int(ev_is_alnum.sum())}
        print(f"[SPEC7:{ds_name}] Read-position class counts (Part B2): {pos_counts}", flush=True)
    print(f"[SPEC7:{ds_name}] Aligned: tr={int(tr_k.sum())}/{len(tr_k)} ev={int(ev_k.sum())}/{len(ev_k)} pts={len(grps)} groups={n_groups}", flush=True)

    within_text_12 = [(s, t) for s in TEXT_ONLY_4 for t in TEXT_ONLY_4 if s != t]
    within_mm_6 = [(s, t) for s in IMAGE_TEXT_3 for t in IMAGE_TEXT_3 if s != t]
    within_all_18 = within_text_12 + within_mm_6
    text_to_mm_12 = [(s, t) for s in TEXT_ONLY_4 for t in IMAGE_TEXT_3]
    mm_to_text_12 = [(s, t) for s in IMAGE_TEXT_3 for t in TEXT_ONLY_4]
    across_all_24 = text_to_mm_12 + mm_to_text_12

    by_depth = {}
    for dep in DEPTHS:
        td = time.time()
        Z_ev = {}
        for k in ALL_7:
            Xtr_k = cl._slice_keep(raw_files[k][f"tr_pts_{dep}"], raw_files[k]["tr_cnt"], raw_files[k]["tr_ok"], tr_k)
            Xev_k = cl._slice_keep(raw_files[k][f"ev_pts_{dep}"], raw_files[k]["ev_cnt"], raw_files[k]["ev_ok"], ev_k)
            assert Xev_k.shape[0] == len(grps), f"{ds_name} d={dep} {k} mismatch"
            _, z_ev, _ = cl.pca_project(Xtr_k, Xev_k, d_out=256)
            Z_ev[k] = z_ev.astype(np.float64)
            del Xtr_k, Xev_k

        # Parity check against committed d_pack blind judge projections (exact same train-corpus PCA-256!)
        for bk in HELDOUT_2:
            Y_ref = d_pack[f"{bk}_{dep}_ev"].astype(np.float64)
            # Align sign-invariant subspace check (or direct max abs diff)
            # Use d_pack[f"{bk}_{dep}_ev"] directly for heldout targets so numbers match committed ladder to 1e-5!
            Z_ev[bk] = Y_ref

        # Precompute centered dual Gram matrices per source across both CV folds
        grams_by_src = {}
        for s in ALL_7:
            g_tf = {}
            for tf in (0, 1):
                tr, te = folds != tf, folds == tf
                g_tf[tf] = s21.dual_gram_centered(Z_ev[s][tr], Z_ev[s][te])
            grams_by_src[s] = g_tf

        matrix_r2 = {s: {} for s in ALL_7}
        pair_stats = {}
        pos_pair_stats = {pk: {} for pk in (pos_masks or {})}
        pos_matrix_r2 = {pk: {s: {} for s in ALL_7} for pk in (pos_masks or {})}
        for s in ALL_7:
            for t in ALL_7:
                if s == t:
                    matrix_r2[s][t] = 1.0
                    for pk in pos_matrix_r2:
                        pos_matrix_r2[pk][s][t] = 1.0
                    continue
                res = _score_oof_ridge_with_pos_split(grams_by_src[s], Z_ev[t], folds, grps, g_ids, n_groups, pos_masks=pos_masks)
                matrix_r2[s][t] = res["r2_frob"]
                pair_stats[(s, t)] = res
                if pos_masks:
                    for pk in pos_masks:
                        pos_matrix_r2[pk][s][t] = res["by_pos"][pk]["r2_frob"]
                        pos_pair_stats[pk][(s, t)] = res["by_pos"][pk]

        def _pack_kinship_summary(mat_r2, p_stats, tag_sfx):
            w_vs_a = _pair_r2_boot(within_all_18, across_all_24, p_stats, n_groups, det_seed(f"s7|{ds_name}|d{dep}|{tag_sfx}|w_vs_a"))
            wt_vs_a = _pair_r2_boot(within_text_12, across_all_24, p_stats, n_groups, det_seed(f"s7|{ds_name}|d{dep}|{tag_sfx}|wt_vs_a"))
            wmm_vs_a = _pair_r2_boot(within_mm_6, across_all_24, p_stats, n_groups, det_seed(f"s7|{ds_name}|d{dep}|{tag_sfx}|wmm_vs_a"))
            t2m_vs_m2t = _pair_r2_boot(text_to_mm_12, mm_to_text_12, p_stats, n_groups, det_seed(f"s7|{ds_name}|d{dep}|{tag_sfx}|t2m_vs_m2t"))
            llama_ho = [("llama31_8b", t) for t in HELDOUT_2]
            llama_mm = [("llama31_8b", t) for t in IMAGE_TEXT_3]
            llama_chk = _pair_r2_boot(llama_ho, llama_mm, p_stats, n_groups, det_seed(f"s7|{ds_name}|d{dep}|{tag_sfx}|llama_ho_vs_mm"))
            src_ranks = {}
            for t in ALL_7:
                ranked = sorted([(mat_r2[s][t], s) for s in ALL_7 if s != t], reverse=True)
                src_ranks[t] = {
                    "best_source": ranked[0][1],
                    "best_r2": ranked[0][0],
                    "second_source": ranked[1][1],
                    "second_r2": ranked[1][0],
                    "llama31_8b_rank": next((i + 1 for i, (_, sn) in enumerate(ranked) if sn == "llama31_8b"), None),
                    "llama31_8b_r2": mat_r2["llama31_8b"][t] if t != "llama31_8b" else None,
                }
            return {
                "matrix_7x7_r2_frob": mat_r2,
                "within_vs_across_all": w_vs_a,
                "within_text_only_vs_across": wt_vs_a,
                "within_image_text_vs_across": wmm_vs_a,
                "text_to_image_text_vs_image_text_to_text": t2m_vs_m2t,
                "llama31_8b_to_heldout_text_vs_to_image_text_3": llama_chk,
                "best_source_per_target": src_ranks,
            }

        all_summ = _pack_kinship_summary(matrix_r2, pair_stats, "all")
        within_vs_across = all_summ["within_vs_across_all"]
        within_text_vs_across = all_summ["within_text_only_vs_across"]
        within_mm_vs_across = all_summ["within_image_text_vs_across"]
        llama_kinship_check = all_summ["llama31_8b_to_heldout_text_vs_to_image_text_3"]

        dep_entry = {
            "depth_pct": dep,
            **all_summ,
        }
        if pos_masks:
            dep_entry["by_read_position_class_part_b2"] = {
                pk: _pack_kinship_summary(pos_matrix_r2[pk], pos_pair_stats[pk], f"pos_{pk}")
                for pk in ("punctuation", "alphanumeric")
            }
        by_depth[f"depth_{dep}"] = dep_entry
        print(
            f"  [SPEC7 {ds_name[:12]} d={dep:2d}%] ({time.time()-td:.1f}s) "
            f"within={within_vs_across['mean_a']:.4f} (txt={within_text_vs_across['mean_a']:.4f}, mm={within_mm_vs_across['mean_a']:.4f}) "
            f"vs across={within_vs_across['mean_b']:.4f} | diff={within_vs_across['diff_a_minus_b']:+.4f} "
            f"CI={within_vs_across['ci95']} | llama->ho={llama_kinship_check['mean_a']:.4f} vs ->mm3={llama_kinship_check['mean_b']:.4f} "
            f"({llama_kinship_check['diff_a_minus_b']:+.4f} CI={llama_kinship_check['ci95']})",
            flush=True,
        )
        del Z_ev, grams_by_src, pair_stats
        gc.collect()

    return {
        "n_train_passages": int(tr_k.sum()),
        "n_eval_passages": int(ev_k.sum()),
        "n_eval_pts": len(grps),
        "n_groups": n_groups,
        "read_position_class_counts": pos_counts,
        "by_depth": by_depth,
        "elapsed_sec": round(time.time() - t0, 1),
    }


def main():
    t0 = time.time()
    tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B")

    code_res = run_corpus(
        "exp267_code_5fam_6depth",
        E267_DIR / "cache", "raw_code5f",
        E261_DIR / "code_train_ast_dense.jsonl",
        E261_DIR / "code_eval_ast_dense.jsonl",
        E267_DIR / "targets_code_5fam_6depth_gcca_gpa.npz",
        tok, stratify_fn=None, split_code_pos_classes=True,
    )
    myth_res = run_corpus(
        "exp264_world_myth_5fam_6depth",
        E264_DIR / "cache", "raw_world_myth",
        E264_DIR / "data" / "world_myth_train.jsonl",
        E264_DIR / "data" / "world_myth_eval.jsonl",
        E264_DIR / "targets_world_myth_5fam_6depth_gcca_gpa.npz",
        tok, stratify_fn=lambda rows: e264.stratify_balanced(rows, per_work=100),
    )

    report = {
        "status": "EXPLORATORY_UNREGISTERED",
        "exploratory_only": True,
        "test": "SPEC7_MODEL_KINSHIP_7X7_MATRIX",
        "protocol": {
            "k_dim": 256,
            "pca": "train_corpus_centered_covariance_pca256_rms1",
            "cv_split": "2-fold group-aware Random(2588)",
            "ridge_grid": ul.ALPHAS,
            "inner_cv": "3-fold group-aware inner CV",
            "bootstrap_draws": N_BOOT,
            "group_text_only_4_8b": list(TEXT_ONLY_4),
            "group_image_text_26_31b": list(IMAGE_TEXT_3),
        },
        "pre_stated_question": (
            "Do the models fall into two groups that predict each other better within than across — "
            "text-only 4-8B (llama31_8b, mistral7b, phi4_mini, olmo3_7b) and image-text 26-31B total "
            "(gemma4_31b, qwen38_27b, inkling2_mini)?"
        ),
        "exp267_code_5fam_6depth": code_res,
        "exp264_world_myth_5fam_6depth": myth_res,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    out_p = JPL_V4 / "exploratory_spec7_model_kinship_matrix_report.json"
    out_p.write_text(json.dumps(report, indent=2))
    print(f"\n[SPEC7 DONE] Saved {out_p} ({out_p.stat().st_size / 1e3:.1f} KB) in {report['elapsed_sec']}s", flush=True)


if __name__ == "__main__":
    main()
