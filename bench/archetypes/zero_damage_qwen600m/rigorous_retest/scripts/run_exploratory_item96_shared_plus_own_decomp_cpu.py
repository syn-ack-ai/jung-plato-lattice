r"""Exploratory Item 96 — Shared-Plus-Own Decomposition of the 5 Teachers (CPU Only, Cached World Myth States, Descriptive).

STATUS: EXPLORATORY_UNREGISTERED (Referee Note Item 96a–96c; pre-registered BEFORE running; CPU only,
cached World Myth 600 train / 380 eval passages, ZERO training, ZERO passage text, Item 99 dynamic findings hygiene).

Protocol (Referee Note Item 96a–96c):
  - Dataset & setup: World Myth Spec 7d subset (`600` train [4,417 read points] / `380` eval [2,750 read points]),
    depths `15, 30, 50, 70, 85, 90%`, `inkling2_mini` at structural rule loop-exit visits (`v5 / v17 / v29 / v41 / v47 / v47`),
    evaluated at BOTH `k = 256` and `k = 1,024`.
  - Decomposition (96a): For each of the 5 teachers `t in (gemma4_31b, qwen38_27b, inkling2_mini, llama31_8b, mistral7b)`
    at depth `d` and width `k`:
      * `shared_part` = leave-one-out 4-teacher GPA consensus Ridge prediction of `Z[t]` (exact Item 65 2-fold group-CV
        Ridge grid `[0.1, 1, 10, 100, 1000, 10000]`: 2-fold OOF prediction on train to prevent in-sample shrinkage bias;
        full-train Ridge fit predicting eval, matching Item 65 `r2_frob` at `k = 256`).
      * `own_part` = `Z[t] - shared_part`.
  - PCA & controls (96b):
      * Fit centered PCA strictly on train-passage `own_part` (`own_tr`), and report the share of held-out `own_ev`
        variance captured at ranks `16 / 64 / 256` + Shannon effective rank (`er_train_pca`, `er_eval_in_train_pcs`,
        `er_eval_own_svd`), with 10,000-draw passage-bootstrap 95% CIs.
      * Beside each: identical metrics for (1) `shared_part` (`shared_tr -> shared_ev`), and (2) `col_permuted_control`
        in which EVERY column of the own-part matrix is permuted independently across rows (exact train-fit -> eval-score
        pipeline, primary deterministic seed + 5-seed mean verification).
  - Pre-stated reading (96c): For `gemma4_31b` at `50-90%` (and same label for all other teachers; evaluated at `k = 1,024`,
    since at `k = 256` rank 256 trivially captures 100% of both own part and permuted control):
      * `"compact"` iff rank `256` captures `>= 0.50` of held-out own-part variance AND beats the column-permuted control
        with a 10,000-draw passage-bootstrap 95% CI strictly excluding `0`;
      * otherwise `"diffuse"`.
  - Saves reusable train/eval own-part and consensus caches outside git (`--cache-out-npz`) for conditional Item 97a.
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

for p in (str(E258_DIR), str(E264_DIR), str(SCRIPT_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

import extract_and_align_code_lattice as cl  # noqa: E402
import run_exploratory_spec7d_inkling_48visit_depth_map_mlx_cpu as s7d  # noqa: E402

TEACHERS_5 = ("gemma4_31b", "qwen38_27b", "inkling2_mini", "llama31_8b", "mistral7b")
ALL_DEPTHS = (15, 30, 50, 70, 85, 90)
PRIMARY_DEPTHS = (50, 70, 85, 90)
RULE_VISITS = {15: 5, 30: 17, 50: 29, 70: 41, 85: 47, 90: 47}
RIDGE_GRID = (0.1, 1.0, 10.0, 100.0, 1000.0, 10000.0)
RANKS_EVAL = (16, 64, 256)
K_LIST = (256, 1024)


def _det_seed(tag: str) -> int:
    return int(zlib.crc32(tag.encode("utf-8")) & 0x7FFFFFFF)


def _shannon_eff_rank_from_vars(var_vec: np.ndarray) -> float:
    v = np.asarray(var_vec, dtype=np.float64)
    v = v[v > 1e-18]
    if v.size == 0:
        return 0.0
    p = v / float(v.sum())
    return float(np.exp(-np.sum(p * np.log(p))))


def _fit_ridge_oof_and_eval(Xtr: np.ndarray, Ytr: np.ndarray, Xev: np.ndarray, Yev: np.ndarray, tr_folds: np.ndarray):
    """Exact Item 65 2-fold group-CV Ridge returning (best_alpha, oof_tr_pred, ev_pred, ev_r2_frob)."""
    best_a, best_r2, best_oof = RIDGE_GRID[0], -1e9, None
    yc_tr = Ytr - Ytr.mean(axis=0, keepdims=True)
    sst_tr = max(1e-12, float(np.sum(yc_tr ** 2)))
    I_k = np.eye(Xtr.shape[1], dtype=np.float64)
    for a in RIDGE_GRID:
        oof = np.empty_like(Ytr, dtype=np.float64)
        for fv in (0, 1):
            m_tr = tr_folds != fv
            m_va = tr_folds == fv
            mx = Xtr[m_tr].mean(axis=0, keepdims=True)
            my = Ytr[m_tr].mean(axis=0, keepdims=True)
            Xc = Xtr[m_tr] - mx
            Yc = Ytr[m_tr] - my
            W = np.linalg.solve(Xc.T @ Xc + float(a) * I_k, Xc.T @ Yc)
            oof[m_va] = (Xtr[m_va] - mx) @ W + my
        r2 = 1.0 - float(np.sum((Ytr - oof) ** 2)) / sst_tr
        if r2 > best_r2:
            best_r2, best_a, best_oof = r2, a, oof

    mx = Xtr.mean(axis=0, keepdims=True)
    my = Ytr.mean(axis=0, keepdims=True)
    Xc = Xtr - mx
    Yc = Ytr - my
    W_full = np.linalg.solve(Xc.T @ Xc + float(best_a) * I_k, Xc.T @ Yc)
    ev_pred = (Xev - mx) @ W_full + my
    yc_ev = Yev - Yev.mean(axis=0, keepdims=True)
    ev_r2 = 1.0 - float(np.sum((Yev - ev_pred) ** 2)) / max(1e-12, float(np.sum(yc_ev ** 2)))
    return float(best_a), best_oof, ev_pred, float(ev_r2), float(best_r2)


def _col_permute_rows(X: np.ndarray, seed: int) -> np.ndarray:
    """Permute every column of X independently across rows."""
    rng = np.random.default_rng(seed)
    N, D = X.shape
    out = np.empty_like(X)
    for j in range(D):
        out[:, j] = X[rng.permutation(N), j]
    return out


def _pca_variance_profile(Xtr: np.ndarray, Xev: np.ndarray, ev_gids: np.ndarray, n_groups: int):
    """Fit centered PCA on Xtr, project centered Xev onto train PCs, and return per-passage
    numerator/denominator arrays for ranks (16, 64, 256) plus effective ranks."""
    mu = Xtr.mean(axis=0, keepdims=True)
    Xc_tr = Xtr - mu
    Xc_ev = Xev - mu
    # SVD on train centered matrix
    _, s_tr, Vt = np.linalg.svd(Xc_tr, full_matrices=False)
    ev_proj = Xc_ev @ Vt.T  # (N_ev, R_full)
    row_tot = np.sum(Xc_ev ** 2, axis=1)
    g_tot = np.bincount(ev_gids, weights=row_tot, minlength=n_groups).astype(np.float64)

    g_num_by_r = {}
    share_by_r = {}
    for r in RANKS_EVAL:
        r_eff = min(int(r), ev_proj.shape[1])
        row_cap = np.sum(ev_proj[:, :r_eff] ** 2, axis=1)
        g_cap = np.bincount(ev_gids, weights=row_cap, minlength=n_groups).astype(np.float64)
        g_num_by_r[r] = g_cap
        share_by_r[r] = float(g_cap.sum()) / max(1e-12, float(g_tot.sum()))

    er_train = _shannon_eff_rank_from_vars(s_tr ** 2)
    er_eval_in_train_pcs = _shannon_eff_rank_from_vars(np.sum(ev_proj ** 2, axis=0))
    _, s_ev, _ = np.linalg.svd(Xc_ev, full_matrices=False)
    er_eval_own_svd = _shannon_eff_rank_from_vars(s_ev ** 2)

    return {
        "mu": mu,
        "Vt": Vt,
        "g_tot": g_tot,
        "g_num_by_r": g_num_by_r,
        "share_by_r": share_by_r,
        "er_train_pca": round(er_train, 2),
        "er_eval_in_train_pcs": round(er_eval_in_train_pcs, 2),
        "er_eval_own_svd": round(er_eval_own_svd, 2),
        "eval_total_fro_energy": round(float(g_tot.sum()), 4),
    }


def _boot_ratio_and_diff(g_num_a, g_den_a, g_num_b, g_den_b, seed: int, n_boot: int = 10000):
    """10,000-draw paired passage-bootstrap 95% CI on share_a, share_b, and (share_a - share_b)."""
    n_g = len(g_num_a)
    obs_a = float(g_num_a.sum()) / max(1e-12, float(g_den_a.sum()))
    obs_b = float(g_num_b.sum()) / max(1e-12, float(g_den_b.sum()))
    obs_d = obs_a - obs_b
    rng = np.random.default_rng(seed)
    va = np.empty(n_boot, dtype=np.float64)
    vb = np.empty(n_boot, dtype=np.float64)
    chunk = 1000
    for st in range(0, n_boot, chunk):
        m = min(chunk, n_boot - st)
        idx = rng.integers(0, n_g, size=(m, n_g))
        W = np.zeros((m, n_g), dtype=np.float64)
        np.add.at(W, (np.arange(m)[:, None], idx), 1.0)
        va[st : st + m] = (W @ g_num_a) / np.maximum(1e-12, W @ g_den_a)
        vb[st : st + m] = (W @ g_num_b) / np.maximum(1e-12, W @ g_den_b)
    vd = va - vb
    lo_a, hi_a = np.percentile(va, [2.5, 97.5])
    lo_b, hi_b = np.percentile(vb, [2.5, 97.5])
    lo_d, hi_d = np.percentile(vd, [2.5, 97.5])
    return {
        "own_share": round(obs_a, 5),
        "own_ci95": [round(float(lo_a), 5), round(float(hi_a), 5)],
        "perm_share": round(obs_b, 5),
        "perm_ci95": [round(float(lo_b), 5), round(float(hi_b), 5)],
        "own_minus_perm": round(obs_d, 5),
        "diff_ci95": [round(float(lo_d), 5), round(float(hi_d), 5)],
        "ci95_excludes_zero": bool(lo_d > 0.0 or hi_d < 0.0),
        "ci95_strictly_positive": bool(lo_d > 0.0),
    }


def _boot_single_share(g_num, g_den, seed: int, n_boot: int = 10000):
    n_g = len(g_num)
    obs = float(g_num.sum()) / max(1e-12, float(g_den.sum()))
    rng = np.random.default_rng(seed)
    vals = np.empty(n_boot, dtype=np.float64)
    chunk = 1000
    for st in range(0, n_boot, chunk):
        m = min(chunk, n_boot - st)
        idx = rng.integers(0, n_g, size=(m, n_g))
        W = np.zeros((m, n_g), dtype=np.float64)
        np.add.at(W, (np.arange(m)[:, None], idx), 1.0)
        vals[st : st + m] = (W @ g_num) / np.maximum(1e-12, W @ g_den)
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return {"share": round(obs, 5), "ci95": [round(float(lo), 5), round(float(hi), 5)]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-json", type=Path, default=JPL_V4 / "exploratory_item96_shared_plus_own_decomp_report.json")
    ap.add_argument(
        "--cache-out-npz",
        type=Path,
        default=SYS_ROOT / "exp_item96_cache/item96_shared_own_wm600_ev380.npz",
        help="Optional local cache (outside git) for conditional Item 97a",
    )
    args = ap.parse_args()
    t0 = time.time()

    tr_rows, ev_rows, chosen_tr, ev_aligned, _meta = s7d.build_subset_manifest()
    ink_d = np.load(SPEC7D_CACHE_DIR / "inkling2_mini_48visits_wm600_ev380.npz")
    assert np.array_equal(ink_d["chosen_tr"], np.array(chosen_tr, dtype=np.int32))
    assert np.array_equal(ink_d["ev_aligned"], np.array(ev_aligned, dtype=np.int32))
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

    tr_grps = [str(tr_rows[i]["id"]) for i in range(len(tr_rows)) if tr_keep_full[i] for _ in range(len(tr_rows[i]["segs"]))]
    ev_grps = [str(ev_rows[i]["id"]) for i in range(len(ev_rows)) if ev_keep_full[i] for _ in range(len(ev_rows[i]["segs"]))]
    uniq_tr = sorted(set(tr_grps))
    rng_f = np.random.default_rng(2588)
    perm = rng_f.permutation(len(uniq_tr))
    g2fold = {uniq_tr[idx]: int(pos % 2) for pos, idx in enumerate(perm)}
    tr_folds = np.array([g2fold[g] for g in tr_grps], dtype=np.int32)

    uniq_ev = sorted(set(ev_grps))
    ev_g2i = {g: i for i, g in enumerate(uniq_ev)}
    ev_gids = np.array([ev_g2i[g] for g in ev_grps], dtype=np.int32)
    n_ev_groups = len(uniq_ev)

    ink_tr_48 = ink_d["tr_48"]
    ink_ev_48 = ink_d["ev_48"]
    assert ink_tr_48.shape[1] == len(tr_grps) and ink_ev_48.shape[1] == len(ev_grps)
    raw_other = {m: np.load(E264_DIR / "cache" / f"raw_world_myth_{m}.npz") for m in TEACHERS_5 if m != "inkling2_mini"}

    print(
        f"[ITEM96] World Myth Spec 7d subset: {len(uniq_tr)} train ({len(tr_grps)} pts) -> "
        f"{n_ev_groups} eval ({len(ev_grps)} pts), k in {K_LIST}, depths={ALL_DEPTHS}",
        flush=True,
    )

    by_k = {}
    cache_arrays = {"tr_folds": tr_folds, "ev_gids": ev_gids}

    for k_dim in K_LIST:
        tk = time.time()
        k_key = f"k{k_dim}"
        Z_ink_tr, Z_ink_ev, var_ink = {}, {}, {}
        for v in sorted(set(RULE_VISITS.values())):
            ztr, zev, ve = cl.pca_project(ink_tr_48[v].astype(np.float64), ink_ev_48[v].astype(np.float64), d_out=k_dim)
            Z_ink_tr[v], Z_ink_ev[v], var_ink[v] = ztr, zev, round(float(ve), 5)

        by_depth = {}
        for dep in ALL_DEPTHS:
            td = time.time()
            v_ink = RULE_VISITS[dep]
            Z_tr = {"inkling2_mini": Z_ink_tr[v_ink]}
            Z_ev = {"inkling2_mini": Z_ink_ev[v_ink]}
            var_kept = {"inkling2_mini": var_ink[v_ink]}
            for m in TEACHERS_5:
                if m == "inkling2_mini":
                    continue
                Xtr = cl._slice_keep(raw_other[m][f"tr_pts_{dep}"], raw_other[m]["tr_cnt"], raw_other[m]["tr_ok"], tr_keep_full)
                Xev = cl._slice_keep(raw_other[m][f"ev_pts_{dep}"], raw_other[m]["ev_cnt"], raw_other[m]["ev_ok"], ev_keep_full)
                ztr, zev, ve = cl.pca_project(Xtr, Xev, d_out=k_dim)
                Z_tr[m], Z_ev[m], var_kept[m] = ztr, zev, round(float(ve), 5)

            if k_dim == 256:
                full5_tr, full5_ev = cl.gpa_consensus([Z_tr[t] for t in TEACHERS_5], [Z_ev[t] for t in TEACHERS_5], n_iters=10)
                cache_arrays[f"d{dep}__full5_gpa256_tr"] = full5_tr.astype(np.float32)
                cache_arrays[f"d{dep}__full5_gpa256_ev"] = full5_ev.astype(np.float32)
                for t in TEACHERS_5:
                    cache_arrays[f"d{dep}__Z256_tr__{t}"] = Z_tr[t].astype(np.float32)
                    cache_arrays[f"d{dep}__Z256_ev__{t}"] = Z_ev[t].astype(np.float32)

            per_teacher = {}
            for t in TEACHERS_5:
                others = [o for o in TEACHERS_5 if o != t]
                loo_tr, loo_ev = cl.gpa_consensus([Z_tr[o] for o in others], [Z_ev[o] for o in others], n_iters=10)
                best_a, shared_tr, shared_ev, ev_r2, tr_cv_r2 = _fit_ridge_oof_and_eval(
                    loo_tr, Z_tr[t], loo_ev, Z_ev[t], tr_folds
                )
                own_tr = Z_tr[t] - shared_tr
                own_ev = Z_ev[t] - shared_ev

                if k_dim == 1024 and t in ("gemma4_31b", "qwen38_27b"):
                    cache_arrays[f"d{dep}__own1024_tr__{t}"] = own_tr.astype(np.float32)
                    cache_arrays[f"d{dep}__own1024_ev__{t}"] = own_ev.astype(np.float32)

                # Primary column-permuted control (every column independently permuted across rows)
                own_tr_perm = _col_permute_rows(own_tr, _det_seed(f"item96|perm_tr|{k_dim}|{dep}|{t}|s0"))
                own_ev_perm = _col_permute_rows(own_ev, _det_seed(f"item96|perm_ev|{k_dim}|{dep}|{t}|s0"))

                prof_own = _pca_variance_profile(own_tr, own_ev, ev_gids, n_ev_groups)
                prof_shd = _pca_variance_profile(shared_tr, shared_ev, ev_gids, n_ev_groups)
                prof_prm = _pca_variance_profile(own_tr_perm, own_ev_perm, ev_gids, n_ev_groups)

                # 5-seed check on permuted control mean share (stability sanity)
                perm5_shares = {r: [prof_prm["share_by_r"][r]] for r in RANKS_EVAL}
                for si in range(1, 5):
                    otr_p = _col_permute_rows(own_tr, _det_seed(f"item96|perm_tr|{k_dim}|{dep}|{t}|s{si}"))
                    oev_p = _col_permute_rows(own_ev, _det_seed(f"item96|perm_ev|{k_dim}|{dep}|{t}|s{si}"))
                    pp_i = _pca_variance_profile(otr_p, oev_p, ev_gids, n_ev_groups)
                    for r in RANKS_EVAL:
                        perm5_shares[r].append(pp_i["share_by_r"][r])

                ranks_block = {}
                for r in RANKS_EVAL:
                    cmp_op = _boot_ratio_and_diff(
                        prof_own["g_num_by_r"][r], prof_own["g_tot"],
                        prof_prm["g_num_by_r"][r], prof_prm["g_tot"],
                        _det_seed(f"item96|boot|{k_dim}|{dep}|{t}|r{r}"),
                    )
                    sh_ci = _boot_single_share(
                        prof_shd["g_num_by_r"][r], prof_shd["g_tot"],
                        _det_seed(f"item96|boot_sh|{k_dim}|{dep}|{t}|r{r}"),
                    )
                    ranks_block[f"r{r}"] = {
                        "own_part": {"share": cmp_op["own_share"], "ci95": cmp_op["own_ci95"]},
                        "shared_part": sh_ci,
                        "col_permuted_control": {
                            "share": cmp_op["perm_share"],
                            "ci95": cmp_op["perm_ci95"],
                            "five_seed_mean_share": round(float(np.mean(perm5_shares[r])), 5),
                        },
                        "own_minus_permuted": {
                            "diff": cmp_op["own_minus_perm"],
                            "ci95": cmp_op["diff_ci95"],
                            "ci95_excludes_zero": cmp_op["ci95_excludes_zero"],
                            "ci95_strictly_positive": cmp_op["ci95_strictly_positive"],
                        },
                    }

                r256_blk = ranks_block["r256"]
                is_compact_cell = bool(
                    (k_dim > 256)
                    and (r256_blk["own_part"]["share"] >= 0.50)
                    and r256_blk["own_minus_permuted"]["ci95_strictly_positive"]
                )
                label_96c = "not_applicable_r256_equals_k" if k_dim == 256 else ("compact" if is_compact_cell else "diffuse")

                tot_ev_e = float(np.sum((Z_ev[t] - Z_ev[t].mean(axis=0, keepdims=True)) ** 2))
                per_teacher[t] = {
                    "target_train_var_kept_at_k": var_kept[t],
                    "loo_ridge_alpha": best_a,
                    "loo_train_cv_r2": round(tr_cv_r2, 5),
                    "loo_eval_r2_frob": round(ev_r2, 5),
                    "eval_own_energy_fraction": round(float(prof_own["eval_total_fro_energy"] / max(1e-12, tot_ev_e)), 5),
                    "effective_rank": {
                        "own_part": {
                            "train_pca": prof_own["er_train_pca"],
                            "eval_in_train_pcs": prof_own["er_eval_in_train_pcs"],
                            "eval_own_svd": prof_own["er_eval_own_svd"],
                        },
                        "shared_part": {
                            "train_pca": prof_shd["er_train_pca"],
                            "eval_in_train_pcs": prof_shd["er_eval_in_train_pcs"],
                            "eval_own_svd": prof_shd["er_eval_own_svd"],
                        },
                        "col_permuted_control": {
                            "train_pca": prof_prm["er_train_pca"],
                            "eval_in_train_pcs": prof_prm["er_eval_in_train_pcs"],
                            "eval_own_svd": prof_prm["er_eval_own_svd"],
                        },
                    },
                    "variance_captured_by_rank": ranks_block,
                    "label_96c": label_96c,
                }
                if t == "gemma4_31b":
                    print(
                        f"  [ITEM96 {k_key} d{dep:2d} gemma4_31b] loo_r2={ev_r2:.4f} | "
                        f"own r16/64/256={ranks_block['r16']['own_part']['share']:.3f}/"
                        f"{ranks_block['r64']['own_part']['share']:.3f}/"
                        f"{ranks_block['r256']['own_part']['share']:.3f} "
                        f"(perm r256={ranks_block['r256']['col_permuted_control']['share']:.3f}, "
                        f"diff={ranks_block['r256']['own_minus_permuted']['diff']:+.4f}) | "
                        f"er_own={prof_own['er_eval_own_svd']:.1f} er_shd={prof_shd['er_eval_own_svd']:.1f} "
                        f"er_prm={prof_prm['er_eval_own_svd']:.1f} -> {label_96c}",
                        flush=True,
                    )

            by_depth[f"{dep}pct"] = {
                "depth_pct": int(dep),
                "inkling_rule_visit": int(v_ink),
                "by_teacher": per_teacher,
                "elapsed_sec": round(time.time() - td, 2),
            }

        # Summarize 96c labels across 50-90% per teacher
        summary_50_90 = {}
        for t in TEACHERS_5:
            labels = {f"{d}pct": by_depth[f"{d}pct"]["by_teacher"][t]["label_96c"] for d in PRIMARY_DEPTHS}
            n_comp = sum(1 for v in labels.values() if v == "compact")
            r256_vals = [by_depth[f"{d}pct"]["by_teacher"][t]["variance_captured_by_rank"]["r256"]["own_part"]["share"] for d in PRIMARY_DEPTHS]
            perm_vals = [by_depth[f"{d}pct"]["by_teacher"][t]["variance_captured_by_rank"]["r256"]["col_permuted_control"]["share"] for d in PRIMARY_DEPTHS]
            er_vals = [by_depth[f"{d}pct"]["by_teacher"][t]["effective_rank"]["own_part"]["eval_own_svd"] for d in PRIMARY_DEPTHS]
            summary_50_90[t] = {
                "labels_50_90": labels,
                "n_compact_50_90": int(n_comp),
                "overall_50_90_label_96c": (
                    "not_applicable_r256_equals_k"
                    if k_dim == 256
                    else ("compact" if n_comp == len(PRIMARY_DEPTHS) else ("mixed" if n_comp > 0 else "diffuse"))
                ),
                "mean_r256_own_share_50_90": round(float(np.mean(r256_vals)), 5),
                "mean_r256_perm_share_50_90": round(float(np.mean(perm_vals)), 5),
                "mean_own_eval_eff_rank_50_90": round(float(np.mean(er_vals)), 2),
            }

        by_k[k_key] = {
            "k_dim": int(k_dim),
            "summary_50_90_96c": summary_50_90,
            "by_depth": by_depth,
            "elapsed_sec": round(time.time() - tk, 2),
        }
        print(f"[ITEM96 {k_key} DONE] elapsed={by_k[k_key]['elapsed_sec']}s", flush=True)

    args.cache_out_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez(args.cache_out_npz, **cache_arrays)

    # Dynamic findings strictly from computed values (Item 99 rule)
    s1024 = by_k["k1024"]["summary_50_90_96c"]
    g_sum = s1024["gemma4_31b"]
    g_d50_90_str = ", ".join(
        f"{d}%={by_k['k1024']['by_depth'][f'{d}pct']['by_teacher']['gemma4_31b']['variance_captured_by_rank']['r256']['own_part']['share']:.3f} "
        f"(vs perm {by_k['k1024']['by_depth'][f'{d}pct']['by_teacher']['gemma4_31b']['variance_captured_by_rank']['r256']['col_permuted_control']['share']:.3f}, "
        f"{by_k['k1024']['by_depth'][f'{d}pct']['by_teacher']['gemma4_31b']['label_96c']})"
        for d in PRIMARY_DEPTHS
    )
    others_str = ", ".join(
        f"{t}={s1024[t]['overall_50_90_label_96c']} ({s1024[t]['n_compact_50_90']}/4, mean r256={s1024[t]['mean_r256_own_share_50_90']:.3f} vs perm {s1024[t]['mean_r256_perm_share_50_90']:.3f})"
        for t in TEACHERS_5 if t != "gemma4_31b"
    )
    gate_97 = bool(g_sum["n_compact_50_90"] > 0)

    report = {
        "status": "COMPLETE",
        "exploratory_only": True,
        "item": "Item 96 (Shared-plus-own decomposition of the 5 teachers on cached World Myth 600 train / 380 eval states at k=256 and k=1,024; CPU only)",
        "dataset": {
            "corpus": "World Myth Spec 7d subset",
            "n_train_passages": int(len(uniq_tr)),
            "n_train_points": int(len(tr_grps)),
            "n_eval_passages": int(n_ev_groups),
            "n_eval_points": int(len(ev_grps)),
            "inkling_rule_visits": {f"{k}pct": int(v) for k, v in RULE_VISITS.items()},
            "zero_passage_text_stored": True,
        },
        "prestated_rule_96c": {
            "criterion": "At k=1,024, compact iff held-out own-part variance captured at rank 256 >= 0.50 AND (own - column-permuted control) 10k passage-bootstrap 95% CI strictly > 0; else diffuse.",
            "gemma4_31b_50_90_overall_label": g_sum["overall_50_90_label_96c"],
            "gemma4_31b_n_compact_depths_50_90": g_sum["n_compact_50_90"],
            "item97a_gate_triggered_any_50_90_compact": gate_97,
            "item97a_gate_triggered_all4_50_90_compact": bool(g_sum["n_compact_50_90"] == 4),
        },
        "findings_dynamic_item99": {
            "summary": (
                f"At k=1,024 on World Myth eval (380 passages, 2,750 pts), gemma4_31b's own part at 50-90% is labelled "
                f"{g_sum['overall_50_90_label_96c']!r} ({g_sum['n_compact_50_90']}/4 depths compact; mean rank-256 variance captured = "
                f"{g_sum['mean_r256_own_share_50_90']:.4f} vs column-permuted control {g_sum['mean_r256_perm_share_50_90']:.4f}; "
                f"mean eval SVD eff. rank = {g_sum['mean_own_eval_eff_rank_50_90']:.1f}): {g_d50_90_str}. "
                f"Other 4 teachers at k=1,024 (50-90%): {others_str}. "
                f"At k=256, rank 256 spans 100% of the 256-d subspace for both own part and permuted control, so 96c is evaluated at k=1,024 while rank 16 and rank 64 are reported at both k=256 and k=1,024."
            ),
        },
        "by_k": by_k,
        "cache_out_basename": args.cache_out_npz.name,
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "elapsed_sec": round(time.time() - t0, 2),
    }

    raw = json.dumps(report, indent=2)
    for bad in ("/Users/", "/home/", "/content/"):
        assert bad not in raw, f"Hygiene violation: {bad}"

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(raw + "\n", encoding="utf-8")
    print(f"[ITEM96 DONE] Saved -> {args.out_json} in {report['elapsed_sec']}s", flush=True)


if __name__ == "__main__":
    main()
