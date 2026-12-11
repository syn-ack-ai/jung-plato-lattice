"""Exploratory Spec 7c — 7x7 Model-Kinship Transfer Matrix on the Section 4.1 Line-Up (CPU, Cached Spec 8 PUNCT States).

STATUS: EXPLORATORY_UNREGISTERED (Referee Note Part B1; dated pre-run amendment committed BEFORE running).
Runs strictly on clause-end (`PUNCT`) states saved by Spec 8 `--phase extract` — does NOT touch Spec 8's
word-position states or endpoints!

Protocol (identical split & Ridge grid to Spec 7):
  - Line-up (exact Sec. 4.1 seven families):
      * Text-only 4-8B cluster: `llama31_8b`, `mistral7b`, `phi4_mini`, `olmo3_7b`
      * Image-text models: `gemma4_e4b` (small), `qwen35_9b` (small), `inkling2_mini` (looped 26.4B/3.4B)
  - Data: exact Sec. 4.1 `passages.jsonl` (train) & `eval_passages.jsonl` (eval), clause-end (`PUNCT`) states only.
  - Depths: `30, 50, 70, 85%`, `k = 256` train-only PCA, exact `Random(2588)` 2-fold group-aware split (`ul.make_2fold_groups`),
    identical Ridge grid (`ALPHAS = [0.1, 1.0, 10.0, 100.0, 1000.0, 10000.0]`), 10k paired group-bootstrap 95% CIs.
  - Reports at every depth:
      * Full 7x7 ordered `R2_frob` matrix, train `var_retained_256`, best source per target, incoming/outgoing means.
      * Component contrasts side by side: `within_text_only_vs_across`, `within_image_text_vs_across`,
        `small_mm_with_text_only_vs_text_mutual` (directly testing whether `gemma4_e4b` & `qwen35_9b` sit inside the
        text-only cluster), and each individual small image-text model (`gemma4_e4b`, `qwen35_9b`) vs. `text_only_4`
        and vs. `inkling2_mini`.
      * Direct side-by-side comparison of `gemma4_e4b` as target at `70-85%` vs. committed Spec 7 `gemma4_31b`
        as target at `70-85%` (World Myth & Code).
  - Pre-stated questions:
      (a) Do the two small image-text models (`gemma4_e4b`, `qwen35_9b`) sit inside the text-only cluster?
      (b) How does `gemma4_e4b` compare with `gemma4_31b` as a target at 70-85%?
  - Pre-stated reading:
      If (a) is yes, the split is not modality; if `gemma4_e4b` fits and `gemma4_31b` does not, the candidate causes
      are size and the `k = 256` cut (see Spec 7b 4a).
"""
import argparse
import gc
import json
import os
from pathlib import Path
import sys
import time
import zlib

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
RIG_DIR = SCRIPT_DIR.parent
JPL_V4 = RIG_DIR / "v4_reasoning_unlock"
REPO_ROOT = SCRIPT_DIR.parents[4]
SYS_ROOT = Path(os.environ.get("SYSTEMONE_ROOT", str(REPO_ROOT.parent)))
PLATO_DIR = REPO_ROOT / "bench" / "archetypes" / "fluent" / "plato"
E258_DIR = SYS_ROOT / "exp258_code_lattice"
E264_DIR = SYS_ROOT / "exp264_world_myth_jung"

for p in (str(SCRIPT_DIR), str(E258_DIR), str(E264_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

import extract_and_align_code_lattice as cl  # noqa: E402
import run_unified_ridge_procrustes_ladder_cpu as ul  # noqa: E402

ALL_7_SEC41 = ("gemma4_e4b", "qwen35_9b", "inkling2_mini", "llama31_8b", "mistral7b", "phi4_mini", "olmo3_7b")
TEXT_ONLY_4 = ("llama31_8b", "mistral7b", "phi4_mini", "olmo3_7b")
IMAGE_TEXT_3 = ("gemma4_e4b", "qwen35_9b", "inkling2_mini")
SMALL_MM_2 = ("gemma4_e4b", "qwen35_9b")
DEPTHS = (30, 50, 70, 85)
K_DIM = 256
ALPHAS = list(ul.ALPHAS)


def _det_seed(tag: str) -> int:
    return int(zlib.crc32(tag.encode("utf-8")) & 0x7FFFFFFF)


def _slice_p(arr: np.ndarray, cnt: np.ndarray, keep_m: np.ndarray) -> np.ndarray:
    offs = np.concatenate([[0], np.cumsum(cnt)])
    return np.concatenate([arr[offs[i] : offs[i + 1]] for i in range(len(keep_m)) if keep_m[i]], axis=0).astype(np.float64)


def _primal_ridge_2fold_oof(X: np.ndarray, Y: np.ndarray, folds: np.ndarray, grps: list, g_ids: np.ndarray, n_groups: int):
    """Exact 2-fold group-aware OOF primal Ridge + 3-fold inner group CV matching Spec 7."""
    X64 = np.asarray(X, dtype=np.float64)
    Y64 = np.asarray(Y, dtype=np.float64)
    _, D = X64.shape
    I_d = np.eye(D, dtype=np.float64)
    pred_all = np.zeros_like(Y64)
    for tf in (0, 1):
        tr, te = folds != tf, folds == tf
        tr_idx = np.flatnonzero(tr)
        uniq_tr_g = sorted({grps[i] for i in tr_idx})
        g_in_f = {g: (ii % 3) for ii, g in enumerate(uniq_tr_g)}
        in_f = np.array([g_in_f[grps[i]] for i in tr_idx], dtype=np.int32)
        sse_by_a = np.zeros(len(ALPHAS), dtype=np.float64)
        for kf in (0, 1, 2):
            i1 = tr_idx[in_f != kf]
            i2 = tr_idx[in_f == kf]
            if len(i1) == 0 or len(i2) == 0:
                continue
            mx1, my1 = X64[i1].mean(0, keepdims=True), Y64[i1].mean(0, keepdims=True)
            Xc1, Yc1 = X64[i1] - mx1, Y64[i1] - my1
            XtX1, XtY1 = Xc1.T @ Xc1, Xc1.T @ Yc1
            Xv1, Yv1 = X64[i2] - mx1, Y64[i2]
            for ai, a in enumerate(ALPHAS):
                W1 = np.linalg.solve(XtX1 + a * I_d, XtY1)
                sse_by_a[ai] += float(np.sum((Yv1 - (my1 + Xv1 @ W1)) ** 2))
        best_a = ALPHAS[int(np.argmin(sse_by_a))]
        mx, my = X64[tr].mean(0, keepdims=True), Y64[tr].mean(0, keepdims=True)
        Xc, Yc = X64[tr] - mx, Y64[tr] - my
        W = np.linalg.solve(Xc.T @ Xc + best_a * I_d, Xc.T @ Yc)
        pred_all[te] = my + (X64[te] - mx) @ W
    mu_y = Y64.mean(axis=0, keepdims=True)
    sse_pt = np.sum((Y64 - pred_all) ** 2, axis=1)
    sst_pt = np.sum((Y64 - mu_y) ** 2, axis=1)
    r2 = 1.0 - float(sse_pt.sum()) / max(1e-12, float(sst_pt.sum()))
    return {
        "r2_frob": round(r2, 5),
        "g_sse": np.bincount(g_ids, weights=sse_pt, minlength=n_groups),
        "g_sst": np.bincount(g_ids, weights=sst_pt, minlength=n_groups),
    }


def _boot_group_diff(pair_stats: dict, pairs_a: list, pairs_b: list, n_groups: int, seed: int, n_boot: int = 10000):
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n_groups, size=(n_boot, n_groups))

    def _mean_boot(pairs):
        tot = np.zeros(n_boot, dtype=np.float64)
        obs = []
        for s, t in pairs:
            st = pair_stats[(s, t)]
            sse, sst = st["g_sse"], st["g_sst"]
            obs.append(1.0 - float(sse.sum()) / max(1e-12, float(sst.sum())))
            tot += 1.0 - sse[idx].sum(axis=1) / np.maximum(1e-12, sst[idx].sum(axis=1))
        return float(np.mean(obs)), tot / float(len(pairs))

    obs_a, boot_a = _mean_boot(pairs_a)
    obs_b, boot_b = _mean_boot(pairs_b)
    diff = boot_a - boot_b
    lo, hi = np.percentile(diff, [2.5, 97.5])
    return {
        "mean_a": round(obs_a, 5),
        "mean_b": round(obs_b, 5),
        "delta_a_minus_b": round(obs_a - obs_b, 5),
        "ci95": [round(float(lo), 5), round(float(hi), 5)],
        "excludes_zero": bool(lo > 0.0 or hi < 0.0),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache-dir", type=Path, default=SYS_ROOT / "exp_spec8_sec41_word_positions_cache")
    ap.add_argument("--out-json", type=Path, default=JPL_V4 / "exploratory_spec7c_sec41_kinship_matrix_report.json")
    args = ap.parse_args()

    t0 = time.time()
    ev_rows = [json.loads(l) for l in open(PLATO_DIR / "eval_passages.jsonl") if l.strip()]
    raw = {k: np.load(args.cache_dir / f"spec8_raw_{k}.npz") for k in ALL_7_SEC41}
    p_ok_tr = np.logical_and.reduce([raw[k]["tr_p_ok"] for k in ALL_7_SEC41])
    p_ok_ev = np.logical_and.reduce([raw[k]["ev_p_ok"] for k in ALL_7_SEC41])

    ev_grps = []
    for i, r in enumerate(ev_rows):
        if p_ok_ev[i]:
            ns = int(raw["gemma4_e4b"]["ev_p_cnt"][i])
            ev_grps.extend([str(r.get("group_id", r.get("id", f"ev_{i}")))] * ns)
    folds, uniq, g_ids = ul.make_2fold_groups(ev_grps)
    n_groups = len(uniq)
    print(f"[SPEC7C] Sec. 4.1 PUNCT aligned: tr={int(p_ok_tr.sum())}/{len(p_ok_tr)} ev={int(p_ok_ev.sum())}/{len(p_ok_ev)} pts={len(ev_grps)} groups={n_groups}", flush=True)

    pairs_txt = [(s, t) for s in TEXT_ONLY_4 for t in TEXT_ONLY_4 if s != t]
    pairs_mm = [(s, t) for s in IMAGE_TEXT_3 for t in IMAGE_TEXT_3 if s != t]
    pairs_across = [(s, t) for s in TEXT_ONLY_4 for t in IMAGE_TEXT_3] + [(s, t) for s in IMAGE_TEXT_3 for t in TEXT_ONLY_4]
    pairs_within_all = pairs_txt + pairs_mm
    pairs_small_mm_with_txt = (
        [(s, t) for s in SMALL_MM_2 for t in TEXT_ONLY_4]
        + [(s, t) for s in TEXT_ONLY_4 for t in SMALL_MM_2]
    )
    pairs_gemma_e4b_with_txt = [(s, "gemma4_e4b") for s in TEXT_ONLY_4] + [("gemma4_e4b", t) for t in TEXT_ONLY_4]
    pairs_qwen35_with_txt = [(s, "qwen35_9b") for s in TEXT_ONLY_4] + [("qwen35_9b", t) for t in TEXT_ONLY_4]
    pairs_ink_with_txt = [(s, "inkling2_mini") for s in TEXT_ONLY_4] + [("inkling2_mini", t) for t in TEXT_ONLY_4]

    # Load Spec 7 committed gemma4_31b comparison figures if present
    spec7_p = JPL_V4 / "exploratory_spec7_model_kinship_matrix_report.json"
    spec7_ref = json.loads(spec7_p.read_text()) if spec7_p.exists() else None

    by_depth = {}
    for dep in DEPTHS:
        td = time.time()
        Z_ev, var_ret = {}, {}
        for k in ALL_7_SEC41:
            Xtr = _slice_p(raw[k][f"tr_punct_{dep}"], raw[k]["tr_p_cnt"], p_ok_tr)
            Xev = _slice_p(raw[k][f"ev_punct_{dep}"], raw[k]["ev_p_cnt"], p_ok_ev)
            _, zev, ve = cl.pca_project(Xtr, Xev, d_out=K_DIM)
            Z_ev[k] = zev.astype(np.float64)
            var_ret[k] = round(float(ve), 5)
            del Xtr, Xev

        mat = {s: {} for s in ALL_7_SEC41}
        p_stats = {}
        for s in ALL_7_SEC41:
            for t in ALL_7_SEC41:
                if s == t:
                    mat[s][t] = 1.0
                    continue
                st = _primal_ridge_2fold_oof(Z_ev[s], Z_ev[t], folds, ev_grps, g_ids, n_groups)
                mat[s][t] = st["r2_frob"]
                p_stats[(s, t)] = st

        best_src_per_tgt = {}
        in_means, out_means = {}, {}
        for t in ALL_7_SEC41:
            cands = [(mat[s][t], s) for s in ALL_7_SEC41 if s != t]
            cands.sort(reverse=True)
            best_src_per_tgt[t] = {"best_source": cands[0][1], "best_r2": cands[0][0], "min_r2": cands[-1][0], "mean_incoming_r2": round(float(np.mean([v for v, _ in cands])), 5)}
            in_means[t] = best_src_per_tgt[t]["mean_incoming_r2"]
            out_means[t] = round(float(np.mean([mat[t][o] for o in ALL_7_SEC41 if o != t])), 5)

        c_within_vs_across = _boot_group_diff(p_stats, pairs_within_all, pairs_across, n_groups, _det_seed(f"s7c|d{dep}|wa"))
        c_txt_vs_across = _boot_group_diff(p_stats, pairs_txt, pairs_across, n_groups, _det_seed(f"s7c|d{dep}|ta"))
        c_mm_vs_across = _boot_group_diff(p_stats, pairs_mm, pairs_across, n_groups, _det_seed(f"s7c|d{dep}|ma"))
        c_small_mm_vs_txt = _boot_group_diff(p_stats, pairs_small_mm_with_txt, pairs_txt, n_groups, _det_seed(f"s7c|d{dep}|sm-txt"))
        c_gemma_vs_txt = _boot_group_diff(p_stats, pairs_gemma_e4b_with_txt, pairs_txt, n_groups, _det_seed(f"s7c|d{dep}|ge-txt"))
        c_qwen_vs_txt = _boot_group_diff(p_stats, pairs_qwen35_with_txt, pairs_txt, n_groups, _det_seed(f"s7c|d{dep}|qw-txt"))
        c_ink_vs_txt = _boot_group_diff(p_stats, pairs_ink_with_txt, pairs_txt, n_groups, _det_seed(f"s7c|d{dep}|in-txt"))

        gemma_e4b_tgt_from_all = {s: mat[s]["gemma4_e4b"] for s in ALL_7_SEC41 if s != "gemma4_e4b"}
        gemma_comp = None
        if spec7_ref is not None and dep in (30, 50, 70, 85):
            gemma_comp = {}
            for corp_k in ("exp264_world_myth_5fam_6depth", "exp267_code_5fam_6depth"):
                m7 = spec7_ref[corp_k]["by_depth"][f"depth_{dep}"]["matrix_7x7_r2_frob"]
                vals31 = [m7[s]["gemma4_31b"] for s in m7 if s != "gemma4_31b"]
                gemma_comp[corp_k] = {
                    "gemma4_31b_incoming_range": [round(min(vals31), 5), round(max(vals31), 5)],
                    "gemma4_31b_incoming_mean": round(float(np.mean(vals31)), 5),
                }

        by_depth[f"depth_{dep}"] = {
            "depth_pct": dep,
            "train_var_retained_256": var_ret,
            "matrix_7x7_r2_frob": mat,
            "best_source_per_target": best_src_per_tgt,
            "mean_incoming_r2": in_means,
            "mean_outgoing_r2": out_means,
            "contrasts": {
                "within_all_vs_across": c_within_vs_across,
                "within_text_only_vs_across": c_txt_vs_across,
                "within_image_text_vs_across": c_mm_vs_across,
                "small_mm_with_text_vs_text_mutual": c_small_mm_vs_txt,
                "gemma4_e4b_with_text_vs_text_mutual": c_gemma_vs_txt,
                "qwen35_9b_with_text_vs_text_mutual": c_qwen_vs_txt,
                "inkling2_mini_with_text_vs_text_mutual": c_ink_vs_txt,
            },
            "gemma4_e4b_as_target": {
                "incoming_by_source": gemma_e4b_tgt_from_all,
                "incoming_range": [round(min(gemma_e4b_tgt_from_all.values()), 5), round(max(gemma_e4b_tgt_from_all.values()), 5)],
                "incoming_mean": in_means["gemma4_e4b"],
                "spec7_gemma4_31b_reference": gemma_comp,
            },
        }
        print(
            f"  [SPEC7C d={dep:2d}%] ({time.time()-td:.1f}s) txt_mut={c_txt_vs_across['mean_a']:.4f} "
            f"txt_vs_ac={c_txt_vs_across['delta_a_minus_b']:+.4f} mm_vs_ac={c_mm_vs_across['delta_a_minus_b']:+.4f} | "
            f"gemma_e4b_in={in_means['gemma4_e4b']:.4f} (v={var_ret['gemma4_e4b']:.3f}) "
            f"qwen35_in={in_means['qwen35_9b']:.4f} ink_in={in_means['inkling2_mini']:.4f}",
            flush=True,
        )
        del Z_ev
        gc.collect()

    report = {
        "status": "EXPLORATORY_UNREGISTERED",
        "exploratory_only": True,
        "test": "SPEC7C_SEC41_LINEUP_KINSHIP_MATRIX",
        "clause_end_punct_only_does_not_touch_spec8_word_endpoints": True,
        "protocol": {
            "models": list(ALL_7_SEC41),
            "text_only_4": list(TEXT_ONLY_4),
            "image_text_3": list(IMAGE_TEXT_3),
            "small_image_text_2": list(SMALL_MM_2),
            "depths": list(DEPTHS),
            "k_dim": K_DIM,
            "cv_split": "2-fold group-aware Random(2588) matching Spec 7",
            "ridge_grid": ALPHAS,
            "n_train_passages": int(p_ok_tr.sum()),
            "n_eval_passages": int(p_ok_ev.sum()),
            "n_eval_pts": len(ev_grps),
            "n_groups": n_groups,
        },
        "pre_stated_questions": {
            "a": "Do the two small image-text models (gemma4_e4b, qwen35_9b) sit inside the text-only cluster?",
            "b": "How does gemma4_e4b compare with gemma4_31b as a target at 70-85%?",
            "reading": (
                "If (a) is yes, the split is not modality; if gemma4_e4b fits and gemma4_31b does not, "
                "the candidate causes are size and the k = 256 cut (see Spec 7b 4a)."
            ),
        },
        "by_depth": by_depth,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(report, indent=2))
    print(f"\n[SPEC7C DONE] Saved {args.out_json} in {report['elapsed_sec']}s", flush=True)


if __name__ == "__main__":
    main()
