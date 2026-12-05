r"""Exploratory Item 97 (97a–97b) — JPL With an Own-Part Layer ("shared_plus_own") (CPU Only, Cached World Myth States).

STATUS: EXPLORATORY_UNREGISTERED (Referee Note Item 97a–97b; pre-registered BEFORE running;
triggered strictly because Item 96c labelled `gemma4_31b`'s own part `"compact"` at 4/4 depths
of 50–90% at k=1,024; CPU only, cached World Myth 600 train / 380 eval passages, ZERO training,
ZERO passage text, Item 99 dynamic findings hygiene).

Protocol (Referee Note Item 97a–97b):
  - Dataset & frame: Exact Item 96 World Myth Spec 7d subset (`600` train [4,417 pts] / `380` eval
    [2,750 pts]), `inkling2_mini` at rule loop-exit visits (`v5/v17/v29/v41/v47/v47`), depths
    `15 / 30 / 50 / 70 / 85 / 90%`.
  - Common JPL consensus block: `consensus_top256` = 5-teacher GPA consensus (`full5_gpa256`,
    256-d, exact cached output of Item 96).
  - Own-part block (`r` taken from Item 96b/96c):
      * Primary: `r = 256` (the rank at which Item 96c labelled `gemma4_31b`'s `k=1,024` own part
        `"compact"` at 4/4 depths of 50–90%).
      * Secondary compact sensitivity: `r = 64` (from Item 96b rank grid `{16, 64, 256}`).
      * Train-fit centered PCA on `own1024_tr` -> top-`r` PC scores on train & eval.
      * Each block (`consensus_top256` and `own_top_r`) is centered and scaled by its train-only
        per-row RMS norm before concatenation so Ridge regularisation treats both blocks symmetrically.
  - Four targets evaluated per depth & `r`:
      1. `consensus_only`     = `[consensus_top256]` (256-d)
      2. `C_plus_gemma`       = `[consensus_top256 | top-r PCs of gemma4_31b own_part]` (256+r d)
      3. `ctrl_qwen38_own`    = `[consensus_top256 | top-r PCs of qwen38_27b own_part]` (97b control)
      4. `ctrl_gemma_colperm` = `[consensus_top256 | top-r PCs of column-permuted gemma4_31b own_part]` (97b control)
  - Evaluation: For every teacher `t in (gemma4_31b, qwen38_27b, inkling2_mini, llama31_8b, mistral7b)`,
    fit 2-fold passage-grouped CV Ridge (`alpha in [0.1, 1, 10, 100, 1000, 10000, 100000]`) on train
    (`600` passages) and score held-out Frobenius R^2 on eval (`380` passages) with 10,000-draw paired
    passage-bootstrap 95% CIs (both on primary JPL `k=256` teacher targets `Z256[t]` and on `k=1,024`
    teacher targets `Z1024[t]`).
"""
import argparse
import hashlib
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
SYS_ROOT = Path(os.environ.get("SYSTEMONE_ROOT", str(SCRIPT_DIR.parents[4].parent)))
E258_DIR = SYS_ROOT / "exp258_code_lattice"
E264_DIR = SYS_ROOT / "exp264_world_myth_jung"
SPEC7D_CACHE_DIR = SYS_ROOT / "exp_spec7d_inkling48_cache"

for _p in (str(E258_DIR), str(E264_DIR), str(SCRIPT_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import extract_and_align_code_lattice as cl  # noqa: E402
import run_exploratory_spec7d_inkling_48visit_depth_map_mlx_cpu as s7d  # noqa: E402

TEACHERS_5 = ("gemma4_31b", "qwen38_27b", "inkling2_mini", "llama31_8b", "mistral7b")
ALL_DEPTHS = (15, 30, 50, 70, 85, 90)
RULE_VISITS = {15: 5, 30: 17, 50: 29, 70: 41, 85: 47, 90: 47}
R_LIST = (64, 256, 512)  # Item 117c: r = 64, 256, and 512 with exact own-part variance share captured at each r
RIDGE_GRID = (0.1, 1.0, 10.0, 100.0, 1000.0, 10000.0, 100000.0)
ARMS = ("consensus_only", "C_plus_gemma", "ctrl_qwen38_own", "ctrl_gemma_colperm")


def _det_seed(tag: str) -> int:
    return int(zlib.crc32(tag.encode("utf-8")) & 0x7FFFFFFF)


def _col_permute_rows(X: np.ndarray, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    N, D = X.shape
    out = np.empty_like(X)
    for j in range(D):
        out[:, j] = X[rng.permutation(N), j]
    return out


def _top_r_pcs_train_eval(Xtr: np.ndarray, Xev: np.ndarray, r: int):
    mu = Xtr.mean(axis=0, keepdims=True)
    Xc_tr = Xtr - mu
    Xc_ev = Xev - mu
    _, _, Vt = np.linalg.svd(Xc_tr, full_matrices=False)
    V = Vt[:r].T  # (D, r)
    tr_proj = Xc_tr @ V
    ev_proj = Xc_ev @ V
    tot_tr = max(1e-12, float(np.sum(Xc_tr ** 2)))
    tot_ev = max(1e-12, float(np.sum(Xc_ev ** 2)))
    cum_tr = np.cumsum(np.sum(tr_proj ** 2, axis=0)) / tot_tr
    cum_ev = np.cumsum(np.sum(ev_proj ** 2, axis=0)) / tot_ev
    return tr_proj, ev_proj, cum_tr, cum_ev


def _norm_block(Btr: np.ndarray, Bev: np.ndarray):
    mu = Btr.mean(axis=0, keepdims=True)
    C_tr = Btr - mu
    C_ev = Bev - mu
    rms = float(np.sqrt(np.mean(np.sum(C_tr ** 2, axis=1))))
    scale = max(1e-12, rms)
    return C_tr / scale, C_ev / scale


def _fit_ridge_eval_errors(Xtr: np.ndarray, Ytr: np.ndarray, Xev: np.ndarray, Yev: np.ndarray, tr_folds: np.ndarray):
    """Exact 2-fold passage-grouped CV Ridge returning (best_alpha, cv_r2, eval_r2, row_sse_ev, row_sst_ev)."""
    N, P = Xtr.shape
    yc_tr = Ytr - Ytr.mean(axis=0, keepdims=True)
    sst_tr = max(1e-12, float(np.sum(yc_tr ** 2)))

    # Precompute fold SVDs for fast exact Ridge across RIDGE_GRID
    fold_cache = []
    for fv in (0, 1):
        m_tr = tr_folds != fv
        m_va = tr_folds == fv
        mx = Xtr[m_tr].mean(axis=0, keepdims=True)
        my = Ytr[m_tr].mean(axis=0, keepdims=True)
        Xc = Xtr[m_tr] - mx
        Yc = Ytr[m_tr] - my
        U, S, Vt = np.linalg.svd(Xc, full_matrices=False)
        fold_cache.append((m_va, S, U.T @ Yc, (Xtr[m_va] - mx) @ Vt.T, my))

    best_a, best_r2 = RIDGE_GRID[0], -1e9
    for a in RIDGE_GRID:
        oof = np.empty_like(Ytr, dtype=np.float64)
        for m_va, S, UtY, XvV, my in fold_cache:
            shrink = S / (S * S + float(a))
            oof[m_va] = (XvV * shrink[None, :]) @ UtY + my
        r2 = 1.0 - float(np.sum((Ytr - oof) ** 2)) / sst_tr
        if r2 > best_r2:
            best_r2, best_a = r2, a

    mx = Xtr.mean(axis=0, keepdims=True)
    my = Ytr.mean(axis=0, keepdims=True)
    Xc = Xtr - mx
    Yc = Ytr - my
    U, S, Vt = np.linalg.svd(Xc, full_matrices=False)
    shrink = S / (S * S + float(best_a))
    ev_pred = (((Xev - mx) @ Vt.T) * shrink[None, :]) @ (U.T @ Yc) + my

    row_sse = np.sum((Yev - ev_pred) ** 2, axis=1)
    y_ev_mean = Yev.mean(axis=0, keepdims=True)
    row_sst = np.sum((Yev - y_ev_mean) ** 2, axis=1)
    ev_r2 = 1.0 - float(row_sse.sum()) / max(1e-12, float(row_sst.sum()))
    return float(best_a), float(best_r2), float(ev_r2), row_sse, row_sst


def _boot_r2_and_diffs(g_sse_by_arm: dict, g_sst: np.ndarray, seed: int, n_boot: int = 10000) -> dict:
    """10,000-draw paired passage-bootstrap 95% CIs for all 4 arms and key pairwise contrasts."""
    n_g = len(g_sst)
    rng = np.random.default_rng(seed)
    boot_r2 = {a: np.empty(n_boot, dtype=np.float64) for a in ARMS}
    chunk = 1000
    for st in range(0, n_boot, chunk):
        m = min(chunk, n_boot - st)
        idx = rng.integers(0, n_g, size=(m, n_g))
        W = np.zeros((m, n_g), dtype=np.float64)
        np.add.at(W, (np.arange(m)[:, None], idx), 1.0)
        den = np.maximum(1e-12, W @ g_sst)
        for a in ARMS:
            boot_r2[a][st : st + m] = 1.0 - (W @ g_sse_by_arm[a]) / den

    obs_r2 = {a: 1.0 - float(g_sse_by_arm[a].sum()) / max(1e-12, float(g_sst.sum())) for a in ARMS}
    arms_out = {}
    for a in ARMS:
        lo, hi = np.percentile(boot_r2[a], [2.5, 97.5])
        arms_out[a] = {"r2_frob": round(obs_r2[a], 5), "ci95": [round(float(lo), 5), round(float(hi), 5)]}

    contrasts_spec = (
        ("C_plus_gemma_minus_consensus", "C_plus_gemma", "consensus_only"),
        ("C_plus_gemma_minus_qwen38_own", "C_plus_gemma", "ctrl_qwen38_own"),
        ("C_plus_gemma_minus_gemma_colperm", "C_plus_gemma", "ctrl_gemma_colperm"),
        ("ctrl_qwen38_own_minus_consensus", "ctrl_qwen38_own", "consensus_only"),
        ("ctrl_gemma_colperm_minus_consensus", "ctrl_gemma_colperm", "consensus_only"),
    )
    contrasts_out = {}
    for cname, a1, a2 in contrasts_spec:
        diff_obs = obs_r2[a1] - obs_r2[a2]
        diff_b = boot_r2[a1] - boot_r2[a2]
        lo, hi = np.percentile(diff_b, [2.5, 97.5])
        contrasts_out[cname] = {
            "diff": round(float(diff_obs), 5),
            "ci95": [round(float(lo), 5), round(float(hi), 5)],
            "ci95_excludes_zero": bool(lo > 0.0 or hi < 0.0),
            "ci95_strictly_positive": bool(lo > 0.0),
        }
    return {"arms": arms_out, "contrasts": contrasts_out}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--item96-cache-npz",
        type=Path,
        default=SYS_ROOT / "exp_item96_cache/item96_shared_own_wm600_ev380.npz",
    )
    ap.add_argument(
        "--item96-report-json",
        type=Path,
        default=JPL_V4 / "exploratory_item96_shared_plus_own_decomp_report.json",
    )
    ap.add_argument(
        "--out-json",
        type=Path,
        default=JPL_V4 / "exploratory_item97_shared_plus_own_jpl_report.json",
    )
    args = ap.parse_args()
    t0 = time.time()

    # Enforce conditional trigger from Item 96c
    rep96 = json.loads(args.item96_report_json.read_text(encoding="utf-8"))
    label_96c = rep96["prestated_rule_96c"]["gemma4_31b_50_90_overall_label"]
    assert label_96c == "compact", f"Item 97 conditional gate NOT met: Item 96c label = {label_96c!r}"

    c96 = np.load(args.item96_cache_npz)
    tr_folds = c96["tr_folds"].astype(np.int32)
    ev_gids = c96["ev_gids"].astype(np.int32)
    n_ev_groups = int(ev_gids.max()) + 1

    # Also build exact k=1,024 teacher targets Z1024[t] matching Item 96 for secondary target width evaluation
    tr_rows, ev_rows, chosen_tr, ev_aligned, _meta = s7d.build_subset_manifest()
    ink_d = np.load(SPEC7D_CACHE_DIR / "inkling2_mini_48visits_wm600_ev380.npz")
    tr_ok_sub = ink_d["tr_ok"].astype(bool)
    ev_ok_sub = ink_d["ev_ok"].astype(bool)
    tr_keep_full = np.zeros(len(tr_rows), dtype=bool)
    for ii, ridx in enumerate(chosen_tr):
        if tr_ok_sub[ii]:
            tr_keep_full[ridx] = True
    ev_keep_full = np.zeros(len(ev_rows), dtype=bool)
    for ii, ridx in enumerate(ev_aligned):
        if ev_ok_sub[ii]:
            ev_keep_full[ridx] = True
    ink_tr_48 = ink_d["tr_48"]
    ink_ev_48 = ink_d["ev_48"]
    raw_other = {m: np.load(E264_DIR / "cache" / f"raw_world_myth_{m}.npz") for m in TEACHERS_5 if m != "inkling2_mini"}

    Z1024_ink_tr, Z1024_ink_ev = {}, {}
    for v in sorted(set(RULE_VISITS.values())):
        ztr, zev, _ = cl.pca_project(ink_tr_48[v].astype(np.float64), ink_ev_48[v].astype(np.float64), d_out=1024)
        Z1024_ink_tr[v], Z1024_ink_ev[v] = ztr, zev

    print(
        f"[ITEM97] Triggered by Item 96c='{label_96c}' | train_pts={len(tr_folds)} eval_pts={len(ev_gids)} "
        f"eval_passages={n_ev_groups} | r_list={R_LIST} | depths={ALL_DEPTHS}",
        flush=True,
    )

    by_target_width = {"target_k256": {}, "target_k1024": {}}
    for r_own in R_LIST:
        r_key = f"r{r_own}"
        by_target_width["target_k256"][r_key] = {}
        by_target_width["target_k1024"][r_key] = {}

    for dep in ALL_DEPTHS:
        td = time.time()
        dk = f"{dep}pct"
        cons_tr = c96[f"d{dep}__full5_gpa256_tr"].astype(np.float64)
        cons_ev = c96[f"d{dep}__full5_gpa256_ev"].astype(np.float64)
        cons_tr_n, cons_ev_n = _norm_block(cons_tr, cons_ev)

        own_gem_tr = c96[f"d{dep}__own1024_tr__gemma4_31b"].astype(np.float64)
        own_gem_ev = c96[f"d{dep}__own1024_ev__gemma4_31b"].astype(np.float64)
        own_qwn_tr = c96[f"d{dep}__own1024_tr__qwen38_27b"].astype(np.float64)
        own_qwn_ev = c96[f"d{dep}__own1024_ev__qwen38_27b"].astype(np.float64)
        own_prm_tr = _col_permute_rows(own_gem_tr, _det_seed(f"item97|colperm_tr|{dep}"))
        own_prm_ev = _col_permute_rows(own_gem_ev, _det_seed(f"item97|colperm_ev|{dep}"))

        # Load Z256 & Z1024 targets for all 5 teachers
        Y_by_w = {"target_k256": {}, "target_k1024": {}}
        v_ink = RULE_VISITS[dep]
        for t in TEACHERS_5:
            Y_by_w["target_k256"][t] = (
                c96[f"d{dep}__Z256_tr__{t}"].astype(np.float64),
                c96[f"d{dep}__Z256_ev__{t}"].astype(np.float64),
            )
            if t == "inkling2_mini":
                Y_by_w["target_k1024"][t] = (Z1024_ink_tr[v_ink], Z1024_ink_ev[v_ink])
            else:
                Xtr = cl._slice_keep(raw_other[t][f"tr_pts_{dep}"], raw_other[t]["tr_cnt"], raw_other[t]["tr_ok"], tr_keep_full)
                Xev = cl._slice_keep(raw_other[t][f"ev_pts_{dep}"], raw_other[t]["ev_cnt"], raw_other[t]["ev_ok"], ev_keep_full)
                ztr, zev, _ = cl.pca_project(Xtr, Xev, d_out=1024)
                Y_by_w["target_k1024"][t] = (ztr, zev)

        # Precompute top-max_r (512) PCs of each own block once per depth + exact own-part variance captured at r=64/256/512 (Item 117c)
        max_r = max(R_LIST)
        gem_pc_tr, gem_pc_ev, gem_vtr, gem_vev = _top_r_pcs_train_eval(own_gem_tr, own_gem_ev, max_r)
        qwn_pc_tr, qwn_pc_ev, qwn_vtr, qwn_vev = _top_r_pcs_train_eval(own_qwn_tr, own_qwn_ev, max_r)
        prm_pc_tr, prm_pc_ev, prm_vtr, prm_vev = _top_r_pcs_train_eval(own_prm_tr, own_prm_ev, max_r)

        for r_own in R_LIST:
            r_key = f"r{r_own}"
            own_var_cap = {
                "r": int(r_own),
                "gemma4_31b_own_train_var_share": round(float(gem_vtr[r_own - 1]), 5),
                "gemma4_31b_own_eval_var_share": round(float(gem_vev[r_own - 1]), 5),
                "qwen38_27b_own_train_var_share": round(float(qwn_vtr[r_own - 1]), 5),
                "qwen38_27b_own_eval_var_share": round(float(qwn_vev[r_own - 1]), 5),
                "colperm_own_train_var_share": round(float(prm_vtr[r_own - 1]), 5),
                "colperm_own_eval_var_share": round(float(prm_vev[r_own - 1]), 5),
            }
            g_tr_n, g_ev_n = _norm_block(gem_pc_tr[:, :r_own], gem_pc_ev[:, :r_own])
            q_tr_n, q_ev_n = _norm_block(qwn_pc_tr[:, :r_own], qwn_pc_ev[:, :r_own])
            p_tr_n, p_ev_n = _norm_block(prm_pc_tr[:, :r_own], prm_pc_ev[:, :r_own])

            X_arms = {
                "consensus_only": (cons_tr_n, cons_ev_n),
                "C_plus_gemma": (np.concatenate([cons_tr_n, g_tr_n], axis=1), np.concatenate([cons_ev_n, g_ev_n], axis=1)),
                "ctrl_qwen38_own": (np.concatenate([cons_tr_n, q_tr_n], axis=1), np.concatenate([cons_ev_n, q_ev_n], axis=1)),
                "ctrl_gemma_colperm": (np.concatenate([cons_tr_n, p_tr_n], axis=1), np.concatenate([cons_ev_n, p_ev_n], axis=1)),
            }

            for w_key in ("target_k256", "target_k1024"):
                per_t = {}
                for t in TEACHERS_5:
                    Ytr, Yev = Y_by_w[w_key][t]
                    g_sse_by_arm = {}
                    alphas = {}
                    cv_r2s = {}
                    g_sst = None
                    for a in ARMS:
                        Xtr_a, Xev_a = X_arms[a]
                        best_a, cv_r2, _ev_r2, row_sse, row_sst = _fit_ridge_eval_errors(Xtr_a, Ytr, Xev_a, Yev, tr_folds)
                        alphas[a] = best_a
                        cv_r2s[a] = round(cv_r2, 5)
                        g_sse_by_arm[a] = np.bincount(ev_gids, weights=row_sse, minlength=n_ev_groups).astype(np.float64)
                        if g_sst is None:
                            g_sst = np.bincount(ev_gids, weights=row_sst, minlength=n_ev_groups).astype(np.float64)
                    boot_res = _boot_r2_and_diffs(g_sse_by_arm, g_sst, _det_seed(f"item97|{w_key}|{r_key}|{dep}|{t}"))
                    per_t[t] = {
                        "ridge_best_alpha": alphas,
                        "ridge_train_cv_r2": cv_r2s,
                        **boot_res,
                    }
                by_target_width[w_key][r_key][dk] = {
                    "depth_pct": int(dep),
                    "inkling_rule_visit": int(v_ink),
                    "own_part_variance_captured": own_var_cap,
                    "by_teacher": per_t,
                }

        g256 = by_target_width["target_k256"]["r256"][dk]["by_teacher"]["gemma4_31b"]
        q256 = by_target_width["target_k256"]["r256"][dk]["by_teacher"]["qwen38_27b"]
        g1k = by_target_width["target_k1024"]["r256"][dk]["by_teacher"]["gemma4_31b"]
        print(
            f"  [ITEM97 d{dep:02d} r256] k256 gemma: cons={g256['arms']['consensus_only']['r2_frob']:.4f} -> "
            f"C+gem={g256['arms']['C_plus_gemma']['r2_frob']:.4f} (d={g256['contrasts']['C_plus_gemma_minus_consensus']['diff']:+.4f}) | "
            f"ctrl_qwn={g256['arms']['ctrl_qwen38_own']['r2_frob']:.4f} ctrl_prm={g256['arms']['ctrl_gemma_colperm']['r2_frob']:.4f} || "
            f"qwen: cons={q256['arms']['consensus_only']['r2_frob']:.4f} -> C+gem={q256['arms']['C_plus_gemma']['r2_frob']:.4f} || "
            f"k1024 gemma: cons={g1k['arms']['consensus_only']['r2_frob']:.4f} -> C+gem={g1k['arms']['C_plus_gemma']['r2_frob']:.4f} ({time.time()-td:.1f}s)",
            flush=True,
        )

    # Dynamic Item 99 findings from computed values only (+ Item 117c variance shares & by-construction caveat)
    d50_90 = ("50pct", "70pct", "85pct", "90pct")

    def _mean_50_90(blk, teacher, arm):
        return float(np.mean([blk[dk]["by_teacher"][teacher]["arms"][arm]["r2_frob"] for dk in d50_90]))

    def _mean_diff_50_90(blk, teacher, contrast):
        return float(np.mean([blk[dk]["by_teacher"][teacher]["contrasts"][contrast]["diff"] for dk in d50_90]))

    other_teachers = [t for t in TEACHERS_5 if t != "gemma4_31b"]
    findings_dynamic = [
        "Item 117a/117c caveat: Item 96c rule passed as written, but substantively gemma4_31b's own part is BROAD (effective rank 339-470 vs 28-64 shared; rank 256 captures 54-60% of it). Because C_plus_gemma contains gemma4_31b's own directions, its gain on gemma4_31b is partly by construction; ctrl_qwen38_own is the informative comparison."
    ]
    for r_own in R_LIST:
        rk = f"r{r_own}"
        b256 = by_target_width["target_k256"][rk]
        b1k = by_target_width["target_k1024"][rk]
        v_ev_50_90 = float(np.mean([b256[dk]["own_part_variance_captured"]["gemma4_31b_own_eval_var_share"] for dk in d50_90]))
        v_tr_50_90 = float(np.mean([b256[dk]["own_part_variance_captured"]["gemma4_31b_own_train_var_share"] for dk in d50_90]))
        oth256 = {t: round(_mean_diff_50_90(b256, t, "C_plus_gemma_minus_consensus"), 5) for t in other_teachers}
        findings_dynamic.append(
            f"r={r_own} (gemma4_31b own-part var share 50-90% mean: train={v_tr_50_90:.4f}, eval={v_ev_50_90:.4f}): "
            f"target_k256 gemma4_31b 50-90% R^2 {_mean_50_90(b256, 'gemma4_31b', 'consensus_only'):.4f} -> "
            f"C_plus_gemma {_mean_50_90(b256, 'gemma4_31b', 'C_plus_gemma'):.4f} (vs ctrl_qwen38_own {_mean_50_90(b256, 'gemma4_31b', 'ctrl_qwen38_own'):.4f}, "
            f"ctrl_colperm {_mean_50_90(b256, 'gemma4_31b', 'ctrl_gemma_colperm'):.4f}); "
            f"target_k1024 gemma4_31b {_mean_50_90(b1k, 'gemma4_31b', 'consensus_only'):.4f} -> "
            f"C_plus_gemma {_mean_50_90(b1k, 'gemma4_31b', 'C_plus_gemma'):.4f} (vs ctrl_qwen38_own {_mean_50_90(b1k, 'gemma4_31b', 'ctrl_qwen38_own'):.4f}); "
            f"non-gemma k256 deltas: " + ", ".join(f"{t}={oth256[t]:+.4f}" for t in other_teachers) + "."
        )

    report = {
        "status": "COMPLETE",
        "exploratory_only": True,
        "item": "Item 97 (97a-97b) + Item 117c amendment — JPL with an own-part layer ('shared_plus_own': C_plus at r = 64, 256, and 512) vs consensus alone, qwen38_27b own-part control, and column-permuted control (CPU only)",
        "conditional_trigger_from_item96c": {
            "gemma4_31b_50_90_label_96c": "passes 96c as written",
            "substantive_relabel_item117a": "gemma4_31b's own part is BROAD: effective rank 339-470 against 28-64 for the shared part; rank 256 captures 54-60% of it",
            "by_construction_caveat_item117c": "C_plus contains gemma4_31b's own directions, so its gain on gemma4_31b is partly by construction; the qwen38_27b-own-part control is the informative comparison.",
            "gemma4_31b_n_compact_50_90_as_written": rep96["prestated_rule_96c"]["gemma4_31b_n_compact_depths_50_90"],
            "item96_report_sha256": hashlib.sha256(args.item96_report_json.read_bytes()).hexdigest(),
        },
        "dataset": {
            "corpus": "World Myth Spec 7d subset",
            "n_train_passages": 600,
            "n_train_points": int(len(tr_folds)),
            "n_eval_passages": int(n_ev_groups),
            "n_eval_points": int(len(ev_gids)),
            "inkling_rule_visits": {f"{d}pct": int(v) for d, v in RULE_VISITS.items()},
            "zero_passage_text_stored": True,
        },
        "design": {
            "primary_target_width": "target_k256",
            "secondary_target_width": "target_k1024",
            "own_ranks_r_evaluated": list(R_LIST),
            "arms": list(ARMS),
            "block_scaling": "train-only centering + per-row RMS normalization per block before concatenation",
            "ridge_cv": "2-fold passage-grouped CV on 600 train passages over alpha grid [0.1..100000]",
            "bootstrap": "10,000-draw paired passage-bootstrap 95% CIs on 380 eval passages",
        },
        "findings_dynamic_item99": findings_dynamic,
        "by_target_width": by_target_width,
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "elapsed_sec": round(time.time() - t0, 2),
    }

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"[ITEM97 DONE] Saved -> {args.out_json} in {report['elapsed_sec']}s", flush=True)


if __name__ == "__main__":
    main()
