#!/usr/bin/env python3
"""
Exploratory GPU Study — STUDENT SIZE Items 3a & 3b (AUTHOR'S NOTE 2026-12-06 ~09:15 PT):
  - Item 3a (Qwen/Qwen3-8B-Base, rev 49e3418f..., 36L, d=4096, no download):
      Untouched WHAT THE STUDENT ALREADY HAS band read (Procrustes cal_local->Frame(ii) bridge on
      held-out 2,000 passages + 4-fold CV spectral primal Ridge dev_local->eval_local, bands 1-5,
      6-20, 21-64, 65-256, train_local-PCA-ordered Frame(ii) consensus basis) AND external student
      held-out code TEACHER COUNT CHECK (all 4 teachers m=4 and no-Gemma m=3, E(m), E(1)/E(m),
      E(m)/E(inf), ceiling, 2,000-draw passage bootstrap CIs).
      Evaluated at BOTH nominal 30/50/70% layers [11, 18, 25] AND proportional-to-0.6B [6, 19, 29]
      (matching 0.6B's [5, 15, 22] depth fractions 18.5% / 55.6% / 81.5%) in ONE forward pass.
  - Item 3b (Qwen/Qwen3-1.7B-Base, rev ea980cb0..., 28L, d=2048, approved download):
      1) Exact tokenizer equality check against Qwen3-0.6B-Base & Qwen3-8B-Base (151,669 entries).
      2) Same untouched band read + external student code TEACHER COUNT CHECK at BOTH
         matched-0.6B layers [5, 15, 22] (same 28L architecture!) AND nominal 30/50/70% [8, 14, 19],
         plus dev-only z-scored shape MSE comparison for Item 3c layer choice, saving step-0 bridges
         & held-out [5, 15, 22] float16 states to local cache_dir.
      3) Full GAP CENSUS on EXACT identical disjoint splits as 034b9d9 / 95ea212:
         screen_2a (20261245), screen_3a (20261246), census_disc (20261247), census_conf (20261248),
         using tie-free chunked fp32 lm_head, exact per-family K-class said_restricted, FORMAT_GAP,
         all-29-layer cross-form A<->B probe selection on disc, frozen-l* evaluation + 3-perm
         shuffled-label control on conf, and compute_inc bijection audit (func_arg_binding digit
         probe -> compute_inc). Optional descriptive head-aim screen if TEACHER_CLEAN.
      4) Complete 5-model LOCATE FIRST confirm table (COMPUTE / FINE / HELD_NOT_SAID / NOT_HELD /
         UNCLEAR) combining committed Qwen 0.6B/8B + Gemma E2B/E4B (95ea212) with Qwen 1.7B,
         plus 3-size Qwen scaling tables for both band R^2 (including 0.6B Ridge re-scored on
         extended alpha grid) and GAP CENSUS.

Zero prompt/completion text stored. Zero PII. Offline local_files_only=True. bf16, TF32 OFF.
Single model loaded on GPU at a time; unloaded cleanly before CPU PCA/Ridge/TCC or next model.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

import run_exploratory_code_shape_portrait_cpu as port_mod  # noqa: E402
import run_exploratory_gap_census_0900_addons_cuda as gc09_mod  # noqa: E402
import run_exploratory_gap_census_and_teacher_aim_cuda as gc_mod  # noqa: E402
import run_exploratory_live_shape_sync_qwen06b_cuda as sync_mod  # noqa: E402
import run_exploratory_portrait_items124_cpu as i124_mod  # noqa: E402
import run_exploratory_student_already_has_cuda as sah_mod  # noqa: E402
import run_exploratory_teacher_count_check_cpu as tcc_mod  # noqa: E402

DEPTHS = (30, 50, 70)
BANDS = sah_mod.BANDS
PCA_K = 256
N_BOOT = 2000
SEED_BOOT = 20261252

RIDGE_ALPHAS_06B = (1.0, 10.0, 100.0, 1000.0, 10000.0)
RIDGE_ALPHAS_EXT = (1.0, 10.0, 100.0, 1000.0, 10000.0, 100000.0, 1000000.0, 10000000.0)

REV_Q06 = "da87bfb608c14b7cf20ba1ce41287e8de496c0cd"
REV_Q17 = "ea980cb0a6c2ae4b936e82123acc929f1cec04c1"
REV_Q8B = "49e3418fbbbca6ecbdf9608b4d22e5a407081db4"

EXPECTED_PROMPT_SHAS = {
    "screen_2a_20261245": "8449e226d799ef38",
    "screen_3a_20261246": "1b2500bc0192ad39",
    "census_disc_20261247": "a06ea7eff906860d",
    "census_conf_20261248": "07c3add06e68ab54",
}

Q8B_LAYER_SETS = {
    "nominal_30_50_70": (11, 18, 25),
    "proportional_06b": (6, 19, 29),
}
Q17B_LAYER_SETS = {
    "matched_06b": (5, 15, 22),
    "nominal_30_50_70": (8, 14, 19),
}


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def fit_pca_topk_fast(X: np.ndarray, k: int = PCA_K) -> tuple[np.ndarray, np.ndarray, float, np.ndarray]:
    """Exact covariance eigendecomposition PCA (matches sync_mod.fit_pca_256 to ~1e-13 on column span, ~10x faster for D=4096)."""
    Xf = np.asarray(X, dtype=np.float64)
    mu = Xf.mean(axis=0, keepdims=True)
    Xc = Xf - mu
    n, d = Xc.shape
    ke = min(int(k), n, d)
    if d <= n:
        G = Xc.T @ Xc
        G = 0.5 * (G + G.T)
        _, V = np.linalg.eigh(G)
        V = V[:, ::-1][:, :ke].copy()
    else:
        _, _, vt = np.linalg.svd(Xc, full_matrices=False)
        V = vt[:ke].T.copy()
    Z = Xc @ V
    rms = max(1e-12, float(np.sqrt(np.mean(Z ** 2))))
    return mu, V, rms, Z / rms


def fit_eval_ridge_dual_grid(
    H_tr: np.ndarray,
    Y_tr: np.ndarray,
    H_ev: np.ndarray,
    Y_ev: np.ndarray,
    alphas_ext: tuple[float, ...] = RIDGE_ALPHAS_EXT,
    alphas_ref: tuple[float, ...] = RIDGE_ALPHAS_06B,
) -> dict[str, Any]:
    """Exact spectral primal Ridge evaluating BOTH extended and legacy-0.6B alpha grids from ONE eigendecomposition per fold."""
    Xtr = np.asarray(H_tr, dtype=np.float64)
    Xev = np.asarray(H_ev, dtype=np.float64)
    mu_x = Xtr.mean(axis=0, keepdims=True)
    Xtr_c = Xtr - mu_x
    Xev_c = Xev - mu_x
    Yt = np.asarray(Y_tr, dtype=np.float64)
    Ye = np.asarray(Y_ev, dtype=np.float64)
    mu_y = Yt.mean(axis=0, keepdims=True)
    Yt_c = Yt - mu_y
    std_y = Yt_c.std(axis=0, keepdims=True) + 1e-12

    n = Xtr_c.shape[0]
    cuts = np.linspace(0, n, 5, dtype=int)
    cv_scores = {a: [] for a in alphas_ext}
    for fi in range(4):
        s, e = cuts[fi], cuts[fi + 1]
        vm = np.zeros(n, dtype=bool)
        vm[s:e] = True
        Xa, Xv = Xtr_c[~vm], Xtr_c[vm]
        Ya, Yv = Yt_c[~vm], Yt_c[vm]
        G = Xa.T @ Xa
        G = 0.5 * (G + G.T)
        ev, V = np.linalg.eigh(G)
        ev = np.maximum(ev, 0.0)
        XtY = V.T @ (Xa.T @ Ya)
        XvV = Xv @ V
        denom_y = np.maximum(1e-30, np.sum((Yv / std_y) ** 2, axis=0))
        for a in alphas_ext:
            pred = XvV @ (XtY / (ev[:, None] + a))
            r2_f = 1.0 - np.sum(((Yv - pred) / std_y) ** 2, axis=0) / denom_y
            cv_scores[a].append(float(r2_f.mean()))

    best_ext = max(alphas_ext, key=lambda a: float(np.mean(cv_scores[a])))
    best_ref = max(alphas_ref, key=lambda a: float(np.mean(cv_scores[a])))

    G_full = Xtr_c.T @ Xtr_c
    G_full = 0.5 * (G_full + G_full.T)
    ev_f, V_f = np.linalg.eigh(G_full)
    ev_f = np.maximum(ev_f, 0.0)
    XtY_f = V_f.T @ (Xtr_c.T @ Yt_c)
    XevV_f = Xev_c @ V_f

    def _score_alpha(alpha_val: float, grid: tuple[float, ...]) -> dict[str, Any]:
        Y_hat = XevV_f @ (XtY_f / (ev_f[:, None] + alpha_val)) + mu_y
        r2, c2, r = sah_mod.per_dir_r2_and_corr2(Ye, Y_hat)
        return {
            "best_alpha": float(alpha_val),
            "hit_upper_bound": bool(alpha_val == max(grid)),
            "hit_lower_bound": bool(alpha_val == min(grid)),
            "bands": sah_mod.summarize_bands(r2, c2, r),
        }

    return {
        "cv_mean_r2_256_all_alphas": {str(a): round(float(np.mean(vs)), 5) for a, vs in cv_scores.items()},
        "extended_grid": _score_alpha(best_ext, alphas_ext),
        "legacy_06b_grid": _score_alpha(best_ref, alphas_ref),
    }


def enrich_tcc_ratios(res: dict[str, Any], m: int) -> dict[str, Any]:
    """Attach Author's Reply ~08:35 PT Item 1b-d ratios and 'at the line' flag."""
    a = float(res["a"])
    b = float(res["b"])
    e1 = a + b
    em = a + b / float(m)
    e1_over_em = (e1 / em) if em > 1e-12 else None
    em_over_einf = (1.0 + b / (float(m) * a)) if a > 1e-12 else None
    c = res.get("ceiling")
    at_line = False
    line_note = None
    if c is not None and np.isfinite(float(c)):
        cf = float(c)
        if abs(cf - 1.50) <= 0.05:
            at_line = True
            line_note = f"at_the_line_1.50 (diff={cf - 1.50:+.4f})"
        elif abs(cf - 1.15) <= 0.05:
            at_line = True
            line_note = f"at_the_line_1.15 (diff={cf - 1.15:+.4f})"
    out = dict(res)
    out["m_teachers"] = int(m)
    out["E_1"] = round(e1, 5)
    out["E_m"] = round(em, 5)
    out["E_inf"] = round(a, 5)
    out["E1_over_Em"] = round(e1_over_em, 5) if e1_over_em is not None else None
    out["Em_over_Einf"] = round(em_over_einf, 5) if em_over_einf is not None else None
    out["at_the_line"] = bool(at_line)
    out["at_the_line_note"] = line_note
    return out


def classify_locate_first(
    fam: str,
    said: float,
    said_rest: float,
    held: float,
    gap_full: float,
    lo_full: float,
    gap_rest: float,
    lo_rest: float,
) -> dict[str, Any]:
    """
    Exact LOCATE FIRST 5-way confirm rule (AUTHOR'S NOTE 2026-12-06 ~09:15 PT, Item 1):
      - COMPUTE: compute_inc (reported separately as the case where copying is wrong).
      - FINE: said >= 0.90.
      - HELD_NOT_SAID: gap_full >= 0.20 (CI lo > 0) AND gap_restricted >= 0.20 (CI lo > 0).
      - NOT_HELD: said < 0.50 AND |held - said_restricted| <= 0.10.
      - UNCLEAR: anything else.
    """
    if fam == "compute_inc":
        lbl = "COMPUTE"
    elif said >= 0.90:
        lbl = "FINE"
    elif gap_full >= 0.20 and lo_full > 0.0 and gap_rest >= 0.20 and lo_rest > 0.0:
        lbl = "HELD_NOT_SAID"
    elif said < 0.50 and abs(held - said_rest) <= 0.10:
        lbl = "NOT_HELD"
    else:
        lbl = "UNCLEAR"
    return {
        "locate_first_label": lbl,
        "format_gap_flag": bool((gap_full >= 0.20 and lo_full > 0.0) and not (gap_rest >= 0.20 and lo_rest > 0.0)),
        "held_more_than_010_below_rest": bool(said < 0.50 and (held - said_rest) < -0.10),
    }


def eval_band_read_and_tcc_for_model(
    model_tag: str,
    layer_sets: dict[str, tuple[int, int, int]],
    H_cal: dict[int, np.ndarray],
    H_h2k: dict[int, np.ndarray],
    n_dev_pts: int,
    T2_cal: dict[int, np.ndarray],
    T2_h2k: dict[int, np.ndarray],
    P2_h2k: dict[int, np.ndarray],
    f2_mu: dict[int, np.ndarray],
    f2_std: dict[int, np.ndarray],
    cons_mu: dict[int, np.ndarray],
    cons_V: dict[int, np.ndarray],
    teacher_precomp: dict[int, dict[str, Any]],
    ev_offs: np.ndarray,
    seed_base: int,
    save_bridge_dir: Path | None = None,
) -> dict[str, Any]:
    """Compute untouched cal_local->Frame(ii) Procrustes bridge band R^2, dual-grid Ridge R^2, and code TCC."""
    # Deduplicate per-(depth, layer_idx) work if two layer sets share any (d, li) pair (none do here, still clean)
    out: dict[str, Any] = {}
    for ls_name, l_triple in layer_sets.items():
        d_to_l = {d: int(l_triple[i]) for i, d in enumerate(DEPTHS)}
        band_by_d: dict[str, Any] = {}
        tcc_by_d: dict[str, Any] = {}
        bridge_save: dict[str, Any] = {"read_layers": np.array(list(l_triple), dtype=np.int32)}
        dev_z_mse_sum = 0.0

        for d in DEPTHS:
            li = d_to_l[d]
            # 1. Fit exact live_sync step-0 Procrustes bridge strictly on cal_local (2,000 passages)
            mu_c, V_c, rms_c, Z_cal = fit_pca_topk_fast(H_cal[li], PCA_K)
            proc_c = sync_mod.fit_procrustes(Z_cal, T2_cal[d])
            A_c, b_c = sync_mod.compose_bridge_affine((mu_c, V_c, rms_c), proc_c, f2_mu[d], f2_std[d])
            bridge_save[f"mu_s_{d}"] = mu_c.astype(np.float32)
            bridge_save[f"V_s_{d}"] = V_c.astype(np.float32)
            bridge_save[f"rms_s_{d}"] = np.array([rms_c], dtype=np.float64)
            bridge_save[f"bridge_A_{d}"] = A_c.astype(np.float32)
            bridge_save[f"bridge_b_{d}"] = b_c.astype(np.float32)

            # Evaluate bridge on heldout 2,000 (dev+eval), dev 1,000 (for layer selection!), and eval 1,000
            yz_hat, T_hat = sah_mod.apply_saved_bridge_to_frame2_rms(H_h2k[li], A_c, b_c, f2_mu[d], f2_std[d])
            P_hat = (T_hat - cons_mu[d]) @ cons_V[d]
            Tz_true = (T2_h2k[d] - f2_mu[d]) / (f2_std[d] + 1e-6)
            dev_z_mse = float(np.mean((yz_hat[:n_dev_pts] - Tz_true[:n_dev_pts]) ** 2))
            dev_z_mse_sum += dev_z_mse

            r2_2k, c2_2k, r_2k = sah_mod.per_dir_r2_and_corr2(P2_h2k[d], P_hat)
            r2_ev, c2_ev, r_ev = sah_mod.per_dir_r2_and_corr2(P2_h2k[d][n_dev_pts:], P_hat[n_dev_pts:])
            r2_raw, c2_raw, r_raw = sah_mod.per_dir_r2_and_corr2(Tz_true, yz_hat)

            # 2. Exact spectral primal Ridge dev_local (1,000) -> eval_local (1,000) on BOTH alpha grids
            H_dev = H_h2k[li][:n_dev_pts]
            H_ev = H_h2k[li][n_dev_pts:]
            rg = fit_eval_ridge_dual_grid(H_dev, P2_h2k[d][:n_dev_pts], H_ev, P2_h2k[d][n_dev_pts:])

            band_by_d[str(d)] = {
                "layer_idx": li,
                "dev1000_z_shape_mse": round(dev_z_mse, 5),
                "pca_ordered_heldout2000": sah_mod.summarize_bands(r2_2k, c2_2k, r_2k),
                "pca_ordered_eval1000": sah_mod.summarize_bands(r2_ev, c2_ev, r_ev),
                "raw_stored_col_heldout2000": sah_mod.summarize_bands(r2_raw, c2_raw, r_raw),
                "ridge_dev1000_to_eval1000": rg,
            }
            b2k = band_by_d[str(d)]["pca_ordered_heldout2000"]
            rge = rg["extended_grid"]["bands"]
            print(
                f"  [{model_tag} {ls_name:16s} d{d} L{li:02d}] "
                f"br R2: 1-5={b2k['1_5']['mean_r2']:.4f} 6-20={b2k['6_20']['mean_r2']:.4f} "
                f"21-64={b2k['21_64']['mean_r2']:.4f} 65-256={b2k['65_256']['mean_r2']:.4f} | "
                f"ridge(ext a={rg['extended_grid']['best_alpha']:.0e}): "
                f"1-5={rge['1_5']['mean_r2']:.4f} 6-20={rge['6_20']['mean_r2']:.4f} "
                f"21-64={rge['21_64']['mean_r2']:.4f} 65-256={rge['65_256']['mean_r2']:.4f} | "
                f"dev_zMSE={dev_z_mse:.4f}",
                flush=True,
            )

            # 3. External student held-out code TEACHER COUNT CHECK (dev_local fit -> eval_local score)
            mu_sd, V_sd, _, _ = fit_pca_topk_fast(H_dev, PCA_K)
            Xs_dev, _, _ = tcc_mod.center_and_unit_frob((H_dev.astype(np.float64) - mu_sd) @ V_sd)
            Xs_ev, _, _ = tcc_mod.center_and_unit_frob((H_ev.astype(np.float64) - mu_sd) @ V_sd)
            Xs_dev_cal, _, _ = tcc_mod.center_and_unit_frob((H_dev.astype(np.float64) - mu_c) @ V_c)
            Xs_ev_cal, _, _ = tcc_mod.center_and_unit_frob((H_ev.astype(np.float64) - mu_c) @ V_c)

            tp_d = teacher_precomp[d]
            d_tcc = {}
            for lbl in ("all_4_teachers", "no_gemma_3_teachers"):
                info = tp_d[lbl]
                ts = info["teachers"]
                mt = len(ts)
                R_s = tcc_mod.ortho_procrustes(Xs_dev.T @ info["C_dev"])
                Y_ev_full = dict(info["Y_ev_teachers_rot"])
                Y_ev_full[model_tag] = (Xs_ev @ R_s) @ info["V_ts"]
                full_res = enrich_tcc_ratios(
                    tcc_mod.eval_decomposition_and_bootstrap(
                        ts, model_tag, Y_ev_full, ev_offs, n_boot=N_BOOT, seed=seed_base + d * 10 + mt
                    ),
                    mt,
                )
                bands_res = {}
                for bi, (bn, bs, be) in enumerate(BANDS):
                    Yb = {m: Y_ev_full[m][:, bs:be] for m in list(ts) + [model_tag]}
                    bands_res[bn] = enrich_tcc_ratios(
                        tcc_mod.eval_decomposition_and_bootstrap(
                            ts, model_tag, Yb, ev_offs, n_boot=N_BOOT, seed=seed_base + 500 + d * 10 + bi
                        ),
                        mt,
                    )
                R_s_cal = tcc_mod.ortho_procrustes(Xs_dev_cal.T @ info["C_dev"])
                Y_ev_cal = dict(info["Y_ev_teachers_raw"])
                Y_ev_cal[model_tag] = Xs_ev_cal @ R_s_cal
                cal_res = enrich_tcc_ratios(
                    tcc_mod.eval_decomposition_and_bootstrap(
                        ts, model_tag, Y_ev_cal, ev_offs, n_boot=N_BOOT, seed=seed_base + 900 + d * 10 + mt, verify_subset_identity=False
                    ),
                    mt,
                )
                d_tcc[lbl] = {
                    "full_256": full_res,
                    "bands": bands_res,
                    "cal_local_Vs_sensitivity_full256": {
                        "a": cal_res["a"],
                        "b": cal_res["b"],
                        "E_m": cal_res["E_m"],
                        "E1_over_Em": cal_res["E1_over_Em"],
                        "Em_over_Einf": cal_res["Em_over_Einf"],
                        "ceiling": cal_res["ceiling"],
                        "ci95": cal_res["ceiling_boot"]["ci95"],
                        "reading": cal_res["reading"],
                        "at_the_line": cal_res["at_the_line"],
                    },
                }
                print(
                    f"    [TCC {model_tag} {ls_name:16s} d{d} {lbl:19s}] "
                    f"E(m)={full_res['E_m']:.4f} E1/Em={full_res['E1_over_Em']:.3f} Em/Einf={full_res['Em_over_Einf']:.3f} "
                    f"ceil={full_res['ceiling']:.3f} ci95={full_res['ceiling_boot']['ci95']} "
                    f"[{full_res['reading']}{' AT_LINE' if full_res['at_the_line'] else ''}] (cal_Vs={cal_res['ceiling']:.3f})",
                    flush=True,
                )
            tcc_by_d[str(d)] = d_tcc

        # 3-depth mean summary
        mean_br = {
            bn: round(float(np.mean([band_by_d[str(d)]["pca_ordered_heldout2000"][bn]["mean_r2"] for d in DEPTHS])), 5)
            for bn, _, _ in BANDS
        }
        mean_br_c2 = {
            bn: round(float(np.mean([band_by_d[str(d)]["pca_ordered_heldout2000"][bn]["mean_corr2"] for d in DEPTHS])), 5)
            for bn, _, _ in BANDS
        }
        mean_rg_ext = {
            bn: round(float(np.mean([band_by_d[str(d)]["ridge_dev1000_to_eval1000"]["extended_grid"]["bands"][bn]["mean_r2"] for d in DEPTHS])), 5)
            for bn, _, _ in BANDS
        }
        mean_rg_leg = {
            bn: round(float(np.mean([band_by_d[str(d)]["ridge_dev1000_to_eval1000"]["legacy_06b_grid"]["bands"][bn]["mean_r2"] for d in DEPTHS])), 5)
            for bn, _, _ in BANDS
        }

        saved_bridge_meta = None
        if save_bridge_dir is not None:
            ltag = "_".join(str(x) for x in l_triple)
            bp = save_bridge_dir / f"{model_tag}_step0_bridge_{ltag}.npz"
            np.savez_compressed(bp, **bridge_save)
            saved_bridge_meta = {
                "filename": bp.name,
                "bytes": int(bp.stat().st_size),
                "sha256": sha256_file(bp),
            }

        out[ls_name] = {
            "read_layers": {str(d): d_to_l[d] for d in DEPTHS},
            "dev1000_z_shape_mse_sum": round(dev_z_mse_sum, 5),
            "mean_3depth_bridge_r2_heldout2000": mean_br,
            "mean_3depth_bridge_corr2_heldout2000": mean_br_c2,
            "mean_3depth_ridge_r2_extended_grid": mean_rg_ext,
            "mean_3depth_ridge_r2_legacy_06b_grid": mean_rg_leg,
            "scaffold_reading_bridge": "SCAFFOLD_ALREADY_HELD" if mean_br["1_5"] >= 0.80 else "SCAFFOLD_BELOW_080",
            "scaffold_reading_ridge_ext": "SCAFFOLD_ALREADY_HELD" if mean_rg_ext["1_5"] >= 0.80 else "SCAFFOLD_BELOW_080",
            "saved_step0_bridge": saved_bridge_meta,
            "band_read_by_depth": band_by_d,
            "code_tcc_by_depth": tcc_by_d,
        }
    return out


def mode_self_test() -> None:
    t0 = time.time()
    rng = np.random.default_rng(20261252)
    X = rng.normal(size=(500, 96))
    mu1, V1, rms1, Z1 = sync_mod.fit_pca_256(X, 32)
    mu2, V2, rms2, Z2 = fit_pca_topk_fast(X, 32)
    # Column signs can flip; projector V @ V.T and rms must match to ~1e-13!
    proj_err = float(np.max(np.abs(V1 @ V1.T - V2 @ V2.T)))
    rms_err = abs(rms1 - rms2)
    assert proj_err < 1e-12 and rms_err < 1e-12, f"PCA parity fail: proj={proj_err}, rms={rms_err}"

    # Dual-grid Ridge parity against sah_mod.fit_eval_ridge_multi
    Q, _ = np.linalg.qr(rng.normal(size=(96, 256)) if False else rng.normal(size=(96, 64)))
    Y = X @ Q + 0.2 * rng.normal(size=(500, 64))
    # Pad to 256 cols to match summarize_bands indexing
    Yp = np.zeros((500, 256), dtype=np.float64)
    Yp[:, :64] = Y
    Yp[:, 64:] = 0.05 * rng.normal(size=(500, 192))
    rg_ref = sah_mod.fit_eval_ridge_multi(X[:300], Yp[:300], X[300:], Yp[300:], alphas=RIDGE_ALPHAS_06B)
    rg_new = fit_eval_ridge_dual_grid(X[:300], Yp[:300], X[300:], Yp[300:])
    assert rg_ref["best_alpha"] == rg_new["legacy_06b_grid"]["best_alpha"]
    r2_diff = abs(float(rg_ref["r2_vec"].mean()) - rg_new["legacy_06b_grid"]["bands"]["all_256"]["mean_r2"])
    assert r2_diff < 2e-5, f"Ridge diff {r2_diff}"

    # LOCATE FIRST label tests
    assert classify_locate_first("compute_inc", 0.5, 0.5, 0.9, 0.4, 0.3, 0.4, 0.3)["locate_first_label"] == "COMPUTE"
    assert classify_locate_first("list_indexing", 0.91, 0.95, 0.95, 0.04, 0.0, 0.0, 0.0)["locate_first_label"] == "FINE"
    assert classify_locate_first("lookup_2assign", 0.27, 0.27, 0.67, 0.40, 0.32, 0.40, 0.32)["locate_first_label"] == "HELD_NOT_SAID"
    assert classify_locate_first("alias_chain", 0.00, 0.11, 0.12, 0.12, 0.05, 0.01, -0.04)["locate_first_label"] == "NOT_HELD"
    ls_test = classify_locate_first("latest_status", 0.04, 0.43, 0.27, 0.23, 0.16, -0.16, -0.22)
    assert ls_test["locate_first_label"] == "UNCLEAR" and ls_test["format_gap_flag"] and ls_test["held_more_than_010_below_rest"]

    # TCC ratios test
    tr = enrich_tcc_ratios({"a": 0.20, "b": 0.20, "ceiling": 1.52}, m=4)
    assert abs(tr["E_m"] - 0.25) < 1e-9 and abs(tr["E1_over_Em"] - 1.6) < 1e-9 and abs(tr["Em_over_Einf"] - 1.25) < 1e-9 and tr["at_the_line"]

    print(json.dumps({
        "status": "SELF_TEST_PASS",
        "pca_proj_err": proj_err,
        "pca_rms_err": rms_err,
        "ridge_parity_diff": r2_diff,
        "script_sha256": sha256_file(Path(__file__)),
        "elapsed_sec": round(time.time() - t0, 3),
    }))


def mode_run(args: argparse.Namespace) -> None:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    t0 = time.time()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    assert torch.cuda.is_available(), "CUDA required for --mode run"
    gpu_name = torch.cuda.get_device_name(0)

    hf_hub = Path(args.hf_hub_dir)
    pack_p = Path(args.frames_pack)
    cdir = Path(args.cache_dir)
    sdir = Path(args.scaleup_dir)
    v4_dir = Path(args.v4_dir)
    out_p = Path(args.out_json)

    snap_q06 = hf_hub / "models--Qwen--Qwen3-0.6B-Base" / "snapshots" / REV_Q06
    snap_q17 = hf_hub / "models--Qwen--Qwen3-1.7B-Base" / "snapshots" / REV_Q17
    snap_q8b = hf_hub / "models--Qwen--Qwen3-8B-Base" / "snapshots" / REV_Q8B
    for sp in (snap_q06, snap_q17, snap_q8b):
        assert sp.is_dir(), f"Missing local snapshot: {sp}"

    # Verify exact 3-way Qwen3 tokenizer equality (0.6B == 1.7B == 8B)
    print("[INIT] Verifying 3-way Qwen3 tokenizer equality (0.6B == 1.7B == 8B) ...", flush=True)
    tok_06 = AutoTokenizer.from_pretrained(str(snap_q06), local_files_only=True)
    tok_17 = AutoTokenizer.from_pretrained(str(snap_q17), local_files_only=True)
    tok_8b = AutoTokenizer.from_pretrained(str(snap_q8b), local_files_only=True)
    v06, v17, v8b = tok_06.get_vocab(), tok_17.get_vocab(), tok_8b.get_vocab()
    assert v06 == v17 == v8b, f"Qwen3 vocab mismatch! sizes={len(v06)},{len(v17)},{len(v8b)}"
    pad_id = int(tok_17.pad_token_id if tok_17.pad_token_id is not None else tok_17.eos_token_id)
    assert pad_id == int(tok_06.pad_token_id if tok_06.pad_token_id is not None else tok_06.eos_token_id)
    assert pad_id == int(tok_8b.pad_token_id if tok_8b.pad_token_id is not None else tok_8b.eos_token_id)
    print(f"  [TOK OK] Exact 3-way match: {len(v17)} entries, pad_id={pad_id}", flush=True)

    # Load Frame (ii) splits & verify strict disjointness
    print("[INIT] Loading Frame (ii) pack & fitting train_local PCA basis ...", flush=True)
    pack_npz = np.load(pack_p, allow_pickle=False)
    pack = {k: pack_npz[k] for k in ("kept_orig_rows", "train_local", "dev_local", "eval_local", "cal_local", "ids_flat", "ids_off", "pts_flat", "pts_off")}
    train_local = pack["train_local"].astype(np.int64)
    cal_local = pack["cal_local"].astype(np.int64)
    dev_local = pack["dev_local"].astype(np.int64)
    eval_local = pack["eval_local"].astype(np.int64)
    pts_off = pack["pts_off"].astype(np.int64)
    kept_rows = pack["kept_orig_rows"].astype(np.int64)
    n_pts_all = int(pack["pts_flat"].shape[0])

    s_tr, s_cal, s_dev, s_ev = set(train_local.tolist()), set(cal_local.tolist()), set(dev_local.tolist()), set(eval_local.tolist())
    assert len(s_dev & s_ev) == 0 and len(s_tr & s_dev) == 0 and len(s_tr & s_ev) == 0
    assert len(s_cal & s_dev) == 0 and len(s_cal & s_ev) == 0
    held2000_local = np.concatenate([dev_local, eval_local])

    def _chunks(rows: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        chs = [np.arange(pts_off[r], pts_off[r + 1], dtype=np.int64) for r in rows.tolist()]
        idx = np.concatenate(chs)
        offs = np.concatenate([[0], np.cumsum([len(c) for c in chs], dtype=np.int64)])
        return idx, offs

    tr_idx, _ = _chunks(train_local)
    cal_idx, _ = _chunks(cal_local)
    dev_idx, dev_offs = _chunks(dev_local)
    ev_idx, ev_offs = _chunks(eval_local)
    h2k_idx, _ = _chunks(held2000_local)
    n_dev_pts, n_ev_pts = len(dev_idx), len(ev_idx)
    print(f"  [SPLITS OK] train={len(train_local)} ({len(tr_idx)} pts), cal={len(cal_local)} ({len(cal_idx)} pts), dev={len(dev_local)} ({n_dev_pts} pts), eval={len(eval_local)} ({n_ev_pts} pts)", flush=True)

    f2_mu, f2_std, cons_mu, cons_V = {}, {}, {}, {}
    T2_cal, T2_h2k, P2_h2k = {}, {}, {}
    for d in DEPTHS:
        f2_mu[d] = pack_npz[f"frame2_mu_{d}"].astype(np.float64).reshape(1, -1)
        f2_std[d] = pack_npz[f"frame2_std_{d}"].astype(np.float64).reshape(1, -1)
        F2_tr = pack_npz[f"frame2_rms_{d}"][tr_idx].astype(np.float64)
        mu_c = F2_tr.mean(axis=0, keepdims=True)
        _, V_c = i124_mod.cov_top_eigbasis(F2_tr)
        cons_mu[d], cons_V[d] = mu_c, V_c
        T2_cal[d] = pack_npz[f"frame2_rms_{d}"][cal_idx].astype(np.float64)
        T2_h2k[d] = pack_npz[f"frame2_rms_{d}"][h2k_idx].astype(np.float64)
        P2_h2k[d] = (T2_h2k[d] - mu_c) @ V_c
        del F2_tr
    pack_npz.close()

    # Precompute teacher GPA rotations ONCE on train_local (shared across 8B and 1.7B code TCC!)
    print("[INIT] Precomputing teacher orthogonal GPA rotations on train_local (4-fam & no-Gemma 3-fam) ...", flush=True)
    t_paths_code = {
        "gemma4_31b": sdir / "out_big_bf16" / "pca256_gemma4_31b_bf16.npz",
        "olmo3_32b": cdir / "pca256_olmo3_32b_bf16.npz",
        "llama31_8b": sdir / "cache_bf16_2fam" / "pca256_llama31_8b_bf16.npz",
        "mistral7b": sdir / "cache_bf16_2fam" / "pca256_mistral7b_bf16.npz",
    }
    t_npzs = {k: np.load(p, allow_pickle=False) for k, p in t_paths_code.items()}
    code_4 = ["gemma4_31b", "olmo3_32b", "llama31_8b", "mistral7b"]
    code_3 = ["olmo3_32b", "llama31_8b", "mistral7b"]
    teacher_precomp: dict[int, dict[str, Any]] = {}
    for d in DEPTHS:
        X_tr_t, X_dev_t, X_ev_t = {}, {}, {}
        for tn in code_4:
            Z_all = port_mod.slice_teacher_z_compact(t_npzs[tn], d, kept_rows, pts_off, n_pts_all)
            X_tr_t[tn], _, _ = tcc_mod.center_and_unit_frob(Z_all[tr_idx])
            X_dev_t[tn], _, _ = tcc_mod.center_and_unit_frob(Z_all[dev_idx])
            X_ev_t[tn], _, _ = tcc_mod.center_and_unit_frob(Z_all[ev_idx])
            del Z_all
        grams_t = tcc_mod.precompute_gram_blocks(X_tr_t)
        d_info: dict[str, Any] = {}
        for lbl, ts in [("all_4_teachers", code_4), ("no_gemma_3_teachers", code_3)]:
            R_t, _ = tcc_mod.fit_gpa_from_grams(ts, grams_t)
            mt = len(ts)
            cc_ts = np.zeros((256, 256), dtype=np.float64)
            for ti in ts:
                for tj in ts:
                    cc_ts += R_t[ti].T @ grams_t[(ti, tj)] @ R_t[tj]
            cc_ts = 0.5 * (cc_ts + cc_ts.T) / float(mt * mt)
            _, V_ts = np.linalg.eigh(cc_ts)
            V_ts = V_ts[:, ::-1].copy()
            C_dev = sum(X_dev_t[t] @ R_t[t] for t in ts) / float(mt)
            Y_ev_raw = {t: X_ev_t[t] @ R_t[t] for t in ts}
            Y_ev_rot = {t: Y_ev_raw[t] @ V_ts for t in ts}
            d_info[lbl] = {
                "teachers": ts,
                "V_ts": V_ts,
                "C_dev": C_dev,
                "Y_ev_teachers_raw": Y_ev_raw,
                "Y_ev_teachers_rot": Y_ev_rot,
            }
        teacher_precomp[d] = d_info
        del X_tr_t, X_dev_t, X_ev_t, grams_t
    for z in t_npzs.values():
        z.close()

    # Load saved 0.6B reference + re-score 0.6B Ridge on RIDGE_ALPHAS_EXT for fair apple-to-apple comparison!
    sah06_p = v4_dir / "exploratory_student_already_has_report.json"
    sah06_rep = json.loads(sah06_p.read_text())
    q06_states_p = cdir / "qwen06b_base_heldout2000_frame2_states.npz"
    q06_st = np.load(q06_states_p, allow_pickle=False)
    q06_ridge_ext_by_d = {}
    for d in DEPTHS:
        Hd06 = q06_st[f"dev_H_{d}"].astype(np.float64)
        He06 = q06_st[f"eval_H_{d}"].astype(np.float64)
        rg06 = fit_eval_ridge_dual_grid(Hd06, P2_h2k[d][:n_dev_pts], He06, P2_h2k[d][n_dev_pts:])
        # Parity assertion against committed aa5368e Ridge (within fp16 save tolerance < 5e-4)
        ref_r2_65 = float(sah06_rep["item_3a_per_arm_records"]["untouched_step0"][str(d)]["ridge_dev1000_to_eval1000"]["bands"]["65_256"]["mean_r2"])
        got_r2_65 = float(rg06["legacy_06b_grid"]["bands"]["65_256"]["mean_r2"])
        assert abs(ref_r2_65 - got_r2_65) < 5e-4, f"0.6B Ridge parity mismatch d{d}: {got_r2_65} vs {ref_r2_65}"
        q06_ridge_ext_by_d[str(d)] = rg06
        print(
            f"  [0.6B REF Ridge parity OK d{d}] leg_a={rg06['legacy_06b_grid']['best_alpha']:.0e} (65-256={got_r2_65:.4f} vs ref {ref_r2_65:.4f}) | "
            f"ext_a={rg06['extended_grid']['best_alpha']:.0e} (65-256={rg06['extended_grid']['bands']['65_256']['mean_r2']:.4f})",
            flush=True,
        )
    q06_st.close()

    # =========================================================================
    # ITEM 3a: Qwen/Qwen3-8B-Base (36L, d=4096) — GPU extract, UNLOAD, then CPU!
    # =========================================================================
    print(f"\n==================== [ITEM 3a] Qwen/Qwen3-8B-Base (rev={REV_Q8B[:12]}) ====================", flush=True)
    t_8b = time.time()
    q8b_all_layers = sorted({li for tr in Q8B_LAYER_SETS.values() for li in tr})
    torch.cuda.reset_peak_memory_stats()
    m8 = AutoModelForCausalLM.from_pretrained(str(snap_q8b), dtype=torch.bfloat16, local_files_only=True).to("cuda").eval()
    vram_load_8b = torch.cuda.memory_allocated() / 1024 ** 3
    tx = time.time()
    H8_cal = sync_mod._extract_student_states_on_rows(m8, m8.model.layers, pack, cal_local, q8b_all_layers, pad_id, batch_size=args.bs_8b)
    H8_h2k = sync_mod._extract_student_states_on_rows(m8, m8.model.layers, pack, held2000_local, q8b_all_layers, pad_id, batch_size=args.bs_8b)
    torch.cuda.synchronize()
    vram_peak_8b = torch.cuda.max_memory_allocated() / 1024 ** 3
    ext_8b_sec = time.time() - tx
    print(f"  [GPU 8B] Extracted {len(q8b_all_layers)} layers on 4,000 passages in {ext_8b_sec:.1f}s (load={vram_load_8b:.2f} GiB, peak={vram_peak_8b:.2f} GiB)", flush=True)
    del m8
    gc.collect()
    torch.cuda.empty_cache()

    item3a_res = eval_band_read_and_tcc_for_model(
        "qwen3_8b_base",
        Q8B_LAYER_SETS,
        H8_cal,
        H8_h2k,
        n_dev_pts,
        T2_cal,
        T2_h2k,
        P2_h2k,
        f2_mu,
        f2_std,
        cons_mu,
        cons_V,
        teacher_precomp,
        ev_offs,
        seed_base=SEED_BOOT + 10000,
        save_bridge_dir=None,
    )
    del H8_cal, H8_h2k
    gc.collect()
    item3a_sec = time.time() - t_8b
    print(f"  [ITEM 3a DONE] elapsed={item3a_sec:.1f}s", flush=True)

    # =========================================================================
    # ITEM 3b: Qwen/Qwen3-1.7B-Base (28L, d=2048) — Band Read + Full GAP CENSUS!
    # =========================================================================
    print(f"\n==================== [ITEM 3b] Qwen/Qwen3-1.7B-Base (rev={REV_Q17[:12]}) ====================", flush=True)
    t_17 = time.time()

    # Prepare exact census splits & verify SHA-256 match with 034b9d9 BEFORE GPU load!
    s2 = gc_mod.ch_mod.generate_lookup_dataset(seed=gc_mod.SEED_SCREEN_2A, n_per_cell=gc_mod.N_PER_CELL_SCREEN)
    s3 = gc_mod.pa_mod.generate_three_assign_dataset(seed=gc_mod.SEED_SCREEN_3A, n_per_cell=gc_mod.N_PER_CELL_SCREEN)
    cd = gc_mod.generate_census_dataset(seed=gc_mod.SEED_CENSUS_DISC, n_per_form=gc_mod.N_PER_FORM_CENSUS)
    cc = gc_mod.generate_census_dataset(seed=gc_mod.SEED_CENSUS_CONF, n_per_form=gc_mod.N_PER_FORM_CENSUS)
    sha_chk = {
        "screen_2a_20261245": gc_mod.prompts_sha256([it["prompt"] for it in s2]),
        "screen_3a_20261246": gc_mod.prompts_sha256([it["prompt"] for it in s3]),
        "census_disc_20261247": gc_mod.prompts_sha256([it["prompt"] for f in gc_mod.FAMILIES_12 for fm in ("A", "B") for it in cd[f][fm]]),
        "census_conf_20261248": gc_mod.prompts_sha256([it["prompt"] for f in gc_mod.FAMILIES_12 for fm in ("A", "B") for it in cc[f][fm]]),
    }
    for k, exp in EXPECTED_PROMPT_SHAS.items():
        assert sha_chk[k][:len(exp)] == exp, f"Prompt SHA mismatch on {k}: {sha_chk[k]} vs {exp}"
    print(f"  [PROMPT SHA OK] All 4 splits match 034b9d9 bit-for-bit: {sha_chk}", flush=True)

    # All unique class token IDs (exact 1-tok verified)
    all_cls_strs = set(gc_mod.DIGITS_10)
    for fam in gc_mod.FAMILIES_12:
        all_cls_strs.update(cd[fam]["A"][0]["classes_str"])
    all_class_tids = sorted({int(tok_17.encode(cs, add_special_tokens=False)[0]) for cs in all_cls_strs})
    for cs in all_cls_strs:
        assert len(tok_17.encode(cs, add_special_tokens=False)) == 1, f"Non-1-token class: {cs}"
    tid_to_cpos = {tid: i for i, tid in enumerate(all_class_tids)}

    def _pack_split(split_d: dict[str, dict[str, list[dict[str, Any]]]]) -> tuple[list[list[int]], dict[tuple[str, str], tuple[int, int]]]:
        ids: list[list[int]] = []
        sl: dict[tuple[str, str], tuple[int, int]] = {}
        for fam in gc_mod.FAMILIES_12:
            for fm in ("A", "B"):
                s0 = len(ids)
                for it in split_d[fam][fm]:
                    ids.append(tok_17.encode(it["prompt"], add_special_tokens=True))
                sl[(fam, fm)] = (s0, len(ids))
        return ids, sl

    d_ids, d_sl = _pack_split(cd)
    c_ids, c_sl = _pack_split(cc)
    ids_2a = [tok_17.encode(it["prompt"], add_special_tokens=True) for it in s2]
    ids_3a = [tok_17.encode(it["prompt"], add_special_tokens=True) for it in s3]

    # Single GPU load for ALL Qwen3-1.7B-Base forward passes!
    q17_all_layers = sorted({li for tr in Q17B_LAYER_SETS.values() for li in tr})
    torch.cuda.reset_peak_memory_stats()
    m17 = AutoModelForCausalLM.from_pretrained(str(snap_q17), dtype=torch.bfloat16, local_files_only=True).to("cuda").eval()
    vram_load_17 = torch.cuda.memory_allocated() / 1024 ** 3
    layers_17 = m17.model.layers
    norm_17 = m17.model.norm
    lm_head_17 = m17.lm_head
    n_l_17 = len(layers_17)
    d_17 = int(norm_17.weight.shape[0])
    assert n_l_17 == 28 and d_17 == 2048

    # 3b-i: Frame (ii) extraction (6 layers on cal + heldout 2,000)
    tx = time.time()
    H17_cal = sync_mod._extract_student_states_on_rows(m17, layers_17, pack, cal_local, q17_all_layers, pad_id, batch_size=args.bs_17b_code)
    H17_h2k = sync_mod._extract_student_states_on_rows(m17, layers_17, pack, held2000_local, q17_all_layers, pad_id, batch_size=args.bs_17b_code)
    torch.cuda.synchronize()
    ext_17_code_sec = time.time() - tx
    print(f"  [GPU 1.7B code] Extracted {len(q17_all_layers)} layers on 4,000 passages in {ext_17_code_sec:.1f}s", flush=True)

    # 3b-ii: screen_2a & screen_3a (exact tie-free chunked fp32 lm_head!)
    tx = time.time()
    _, t1_2a, clg_2a, tie_2a = gc09_mod.extract_selected_layers_and_family_logits(
        m17, layers_17, norm_17, lm_head_17, None, ids_2a, pad_id, args.bs_17b_census, [], all_class_tids
    )
    _, t1_3a, clg_3a, tie_3a = gc09_mod.extract_selected_layers_and_family_logits(
        m17, layers_17, norm_17, lm_head_17, None, ids_3a, pad_id, args.bs_17b_census, [], all_class_tids
    )

    def _summarize_screen_fp32(items: list[dict[str, Any]], t1: np.ndarray, clg: np.ndarray, ties: np.ndarray, is_three: bool) -> dict[str, Any]:
        d10_pos = np.array([tid_to_cpos[int(tok_17.encode(str(dd), add_special_tokens=False)[0])] for dd in range(10)], dtype=np.int64)
        by_cell: dict[str, list[int]] = {}
        for i, it in enumerate(items):
            key = f"{it['layout']}_{'recent' if it['is_recent'] else 'not_recent'}"
            by_cell.setdefault(key, []).append(i)
        out_cells = {}
        all_lat, all_rest = [], []
        for ck, idxs in sorted(by_cell.items()):
            ia = np.array(idxs, dtype=np.int64)
            ans_t = np.array([int(tok_17.encode(str(items[i]["ans_val"]), add_special_tokens=False)[0]) for i in idxs], dtype=np.int32)
            fst_t = np.array([int(tok_17.encode(str(items[i]["val_first"] if is_three else items[i]["stale_vals"][0]), add_special_tokens=False)[0]) for i in idxs], dtype=np.int32)
            p10 = np.argmax(clg[ia][:, d10_pos], axis=1)
            ans_d = np.array([int(items[i]["ans_val"]) for i in idxs], dtype=np.int64)
            lat = (t1[ia] == ans_t).astype(np.float64)
            fst = (t1[ia] == fst_t).astype(np.float64)
            rst = (p10 == ans_d).astype(np.float64)
            all_lat.append(lat)
            all_rest.append(rst)
            rec = {
                "n": len(idxs),
                "latest_acc": round(float(lat.mean()), 5),
                "latest_restricted_10d": round(float(rst.mean()), 5),
                "first_or_stale_share": round(float(fst.mean()), 5),
                "other_share": round(float(1.0 - lat.mean() - fst.mean()), 5),
                "bf16_tie_rate": round(float(ties[ia].mean()), 5),
            }
            if is_three:
                mid_t = np.array([int(tok_17.encode(str(items[i]["val_mid"]), add_special_tokens=False)[0]) for i in idxs], dtype=np.int32)
                mid = (t1[ia] == mid_t).astype(np.float64)
                rec["second_share"] = round(float(mid.mean()), 5)
                rec["other_share"] = round(float(1.0 - lat.mean() - fst.mean() - mid.mean()), 5)
            out_cells[ck] = rec
        return {
            "n_total": len(items),
            "overall_latest_acc": round(float(np.concatenate(all_lat).mean()), 5),
            "overall_latest_restricted_10d": round(float(np.concatenate(all_rest).mean()), 5),
            "by_cell": out_cells,
        }

    scr2 = _summarize_screen_fp32(s2, t1_2a, clg_2a, tie_2a, is_three=False)
    scr3 = _summarize_screen_fp32(s3, t1_3a, clg_3a, tie_3a, is_three=True)
    py2_lat = scr2["by_cell"]["python_assign_not_recent"]["latest_acc"]
    py3_lat = scr3["by_cell"]["python_assign_not_recent"]["latest_acc"]
    py3_fst = scr3["by_cell"]["python_assign_not_recent"]["first_or_stale_share"]
    scr_reading = gc_mod.decide_teacher_reading(py2_lat, py3_lat, py3_fst)
    print(
        f"  [GPU 1.7B screen] {time.time()-tx:.1f}s | all2a={scr2['overall_latest_acc']:.3f} all3a={scr3['overall_latest_acc']:.3f} | "
        f"py_nr 2a={py2_lat:.3f} 3a={py3_lat:.3f} 3a_first={py3_fst:.3f} [{scr_reading}]",
        flush=True,
    )

    # Optional descriptive head-aim screen ONLY if TEACHER_CLEAN (zero training!)
    head_aim_17 = None
    if scr_reading == "TEACHER_CLEAN":
        print("  [GPU 1.7B] TEACHER_CLEAN -> running descriptive head-aim screen on py_nr 2a/3a ...", flush=True)
        def _screen_py(items_sub: list[dict[str, Any]], is_three: bool) -> dict[str, Any]:
            il, pl, pf = [], [], []
            for it in items_sub:
                sp_l = it["spans"][it["k_ans"]]; cs_l, ce_l = sp_l["val_s"], sp_l["val_e"]
                ids_i, p_l = gc_mod.locate_char_span_token_pos(tok_17, it["prompt"], cs_l, ce_l, str(it["ans_val"]))
                k_f = it["k_first"] if is_three else it["stale_stmt_idxs"][0]
                v_f = str(it["val_first"] if is_three else it["stale_vals"][0])
                sp_f = it["spans"][k_f]; cs_f, ce_f = sp_f["val_s"], sp_f["val_e"]
                _, p_f = gc_mod.locate_char_span_token_pos(tok_17, it["prompt"], cs_f, ce_f, v_f)
                il.append(ids_i); pl.append(p_l); pf.append(p_f)
            ml, mf = gc_mod.qwen3_screen_all_heads_latest_attn(m17, il, pl, pf, pad_id, batch_size=16)
            flat = sorted([(float(ml[l, h]), float(mf[l, h]), l, h) for l in range(ml.shape[0]) for h in range(ml.shape[1])], reverse=True)
            return {
                "n_heads_ge_050": int((ml >= 0.50).sum()),
                "top15_heads": [{"layer": l, "head": h, "attn_latest": round(al, 4), "attn_first": round(af, 4)} for al, af, l, h in flat[:15]],
            }
        py2_items = [it for it in s2 if it["layout"] == "python_assign" and not it["is_recent"]]
        py3_items = [it for it in s3 if it["layout"] == "python_assign" and not it["is_recent"]]
        head_aim_17 = {"py_nr_2a": _screen_py(py2_items, False), "py_nr_3a": _screen_py(py3_items, True)}

    # 3b-iii: ALL 29 layers (0..28) on census_disc (3,840) and census_conf (3,840) with tie-free chunked fp32 lm_head!
    tx = time.time()
    all_29 = list(range(n_l_17 + 1))
    Hd_17, t1d_17, clgd_17, tied_17 = gc09_mod.extract_selected_layers_and_family_logits(
        m17, layers_17, norm_17, lm_head_17, None, d_ids, pad_id, args.bs_17b_census, all_29, all_class_tids
    )
    Hc_17, t1c_17, clgc_17, tiec_17 = gc09_mod.extract_selected_layers_and_family_logits(
        m17, layers_17, norm_17, lm_head_17, None, c_ids, pad_id, args.bs_17b_census, all_29, all_class_tids
    )
    torch.cuda.synchronize()
    vram_peak_17 = torch.cuda.max_memory_allocated() / 1024 ** 3
    ext_17_cen_sec = time.time() - tx
    print(f"  [GPU 1.7B census] Extracted all 29 layers on 7,680 prompts in {ext_17_cen_sec:.1f}s (load={vram_load_17:.2f} GiB, peak={vram_peak_17:.2f} GiB)", flush=True)

    # UNLOAD Qwen3-1.7B-Base completely before CPU analysis!
    del m17, layers_17, norm_17, lm_head_17
    gc.collect()
    torch.cuda.empty_cache()

    # Save untouched Qwen3-1.7B-Base heldout [5, 15, 22] states for Item 3c step-0 vs end verification!
    cdir.mkdir(parents=True, exist_ok=True)
    save_17_p = cdir / "qwen17b_base_heldout2000_frame2_states_5_15_22.npz"
    sd_17: dict[str, Any] = {
        "model_id": np.array("Qwen/Qwen3-1.7B-Base"),
        "revision": np.array(REV_Q17),
        "read_layers": np.array([5, 15, 22], dtype=np.int32),
        "depths": np.array(DEPTHS, dtype=np.int32),
        "dev_local": dev_local.astype(np.int32),
        "eval_local": eval_local.astype(np.int32),
        "dev_offsets": dev_offs.astype(np.int64),
        "eval_offsets": ev_offs.astype(np.int64),
        "n_dev_pts": np.array([n_dev_pts], dtype=np.int64),
        "n_ev_pts": np.array([n_ev_pts], dtype=np.int64),
    }
    for d, li in zip(DEPTHS, (5, 15, 22)):
        dev_f16 = H17_h2k[li][:n_dev_pts].astype(np.float16)
        ev_f16 = H17_h2k[li][n_dev_pts:].astype(np.float16)
        assert np.all(np.isfinite(dev_f16)) and np.all(np.isfinite(ev_f16)), f"fp16 overflow in 1.7B L{li}!"
        sd_17[f"dev_H_{d}"] = dev_f16
        sd_17[f"eval_H_{d}"] = ev_f16
    np.savez_compressed(save_17_p, **sd_17)
    saved_17_meta = {"filename": save_17_p.name, "bytes": int(save_17_p.stat().st_size), "sha256": sha256_file(save_17_p)}
    print(f"  [SAVED 1.7B STATES] {save_17_p.name} ({saved_17_meta['bytes']/1e6:.1f} MB, sha={saved_17_meta['sha256'][:12]})", flush=True)

    # 3b CPU part 1: Band read + code TCC
    item3b_band_res = eval_band_read_and_tcc_for_model(
        "qwen3_17b_base",
        Q17B_LAYER_SETS,
        H17_cal,
        H17_h2k,
        n_dev_pts,
        T2_cal,
        T2_h2k,
        P2_h2k,
        f2_mu,
        f2_std,
        cons_mu,
        cons_V,
        teacher_precomp,
        ev_offs,
        seed_base=SEED_BOOT + 20000,
        save_bridge_dir=cdir,
    )
    del H17_cal, H17_h2k
    gc.collect()

    # 3b CPU part 2: Full 12-family GAP CENSUS (discovery layer sweep 0..28 -> frozen l* on confirm)
    print("\n  [CPU 1.7B GAP CENSUS] Fitting cross-form A<->B probes across all 29 layers (disc) -> frozen l* (conf) ...", flush=True)
    disc_out_17: dict[str, Any] = {}
    conf_out_17: dict[str, Any] = {}
    best_ls_17: dict[str, int] = {}

    for fi, fam in enumerate(gc_mod.FAMILIES_12):
        da0, da1 = d_sl[(fam, "A")]; db0, db1 = d_sl[(fam, "B")]
        sd_d = gc09_mod.score_family_logits(cd[fam]["A"], cd[fam]["B"], t1d_17[da0:da1], t1d_17[db0:db1], clgd_17[da0:da1], clgd_17[db0:db1], tok_17, tid_to_cpos)
        tie_d = float(np.concatenate([tied_17[da0:da1], tied_17[db0:db1]]).mean())
        ya_d = np.array([it["label"] for it in cd[fam]["A"]], dtype=np.int64)
        yb_d = np.array([it["label"] for it in cd[fam]["B"]], dtype=np.int64)

        held_curve_d = []
        hits_d_by_l = []
        for l in range(n_l_17 + 1):
            ha2b, _, _ = gc_mod.fit_eval_svd_logreg_cv(Hd_17[l][da0:da1], ya_d, Hd_17[l][db0:db1], yb_d, seed=gc_mod.SEED_PROBE + fi * 100 + l)
            hb2a, _, _ = gc_mod.fit_eval_svd_logreg_cv(Hd_17[l][db0:db1], yb_d, Hd_17[l][da0:da1], ya_d, seed=gc_mod.SEED_PROBE + fi * 100 + 500 + l)
            hb = np.concatenate([hb2a, ha2b])
            hits_d_by_l.append(hb)
            held_curve_d.append(round(float(hb.mean()), 5))

        fl = int(np.argmax(held_curve_d))
        best_ls_17[fam] = fl
        held_d = hits_d_by_l[fl]
        gf_d = gc_mod.paired_boot_ci(held_d - sd_d["said"], n_boot=N_BOOT, seed=gc09_mod.SEED_BOOT + fi * 10)
        gr_d = gc_mod.paired_boot_ci(held_d - sd_d["rest"], n_boot=N_BOOT, seed=gc09_mod.SEED_BOOT + fi * 10 + 1)
        disc_out_17[fam] = {
            "frozen_best_layer": fl,
            "n_classes": len(cd[fam]["A"][0]["classes_str"]),
            "chance": round(1.0 / len(cd[fam]["A"][0]["classes_str"]), 5),
            "said": round(float(sd_d["said"].mean()), 5),
            "said_A": round(float(sd_d["said_a"].mean()), 5),
            "said_B": round(float(sd_d["said_b"].mean()), 5),
            "said_restricted": round(float(sd_d["rest"].mean()), 5),
            "said_restricted_A": round(float(sd_d["rest_a"].mean()), 5),
            "said_restricted_B": round(float(sd_d["rest_b"].mean()), 5),
            "bf16_class_top1_eq_top2_tie_rate": round(tie_d, 5),
            "format_penalty_rest_minus_full": round(float(sd_d["rest"].mean() - sd_d["said"].mean()), 5),
            "held": round(float(held_d.mean()), 5),
            "held_by_layer_0_to_28": held_curve_d,
            "gap_full": gf_d["mean"],
            "gap_full_ci975": gf_d["ci975"],
            "gap_restricted": gr_d["mean"],
            "gap_restricted_ci975": gr_d["ci975"],
            "disc_label": gc09_mod.classify_gap_0900(gf_d["mean"], gf_d["ci975"][0], gr_d["mean"], gr_d["ci975"][0]),
        }

        # Confirm at strictly frozen discovery best layer fl + 3-perm shuffled-label control
        ca0, ca1 = c_sl[(fam, "A")]; cb0, cb1 = c_sl[(fam, "B")]
        sd_c = gc09_mod.score_family_logits(cc[fam]["A"], cc[fam]["B"], t1c_17[ca0:ca1], t1c_17[cb0:cb1], clgc_17[ca0:ca1], clgc_17[cb0:cb1], tok_17, tid_to_cpos)
        tie_c = float(np.concatenate([tiec_17[ca0:ca1], tiec_17[cb0:cb1]]).mean())
        ya_c = np.array([it["label"] for it in cc[fam]["A"]], dtype=np.int64)
        yb_c = np.array([it["label"] for it in cc[fam]["B"]], dtype=np.int64)
        ha2b_c, _, _ = gc_mod.fit_eval_svd_logreg_cv(Hc_17[fl][ca0:ca1], ya_c, Hc_17[fl][cb0:cb1], yb_c, seed=gc_mod.SEED_PROBE + 2000 + fi * 100 + fl)
        hb2a_c, _, _ = gc_mod.fit_eval_svd_logreg_cv(Hc_17[fl][cb0:cb1], yb_c, Hc_17[fl][ca0:ca1], ya_c, seed=gc_mod.SEED_PROBE + 2000 + fi * 100 + 500 + fl)
        held_c = np.concatenate([hb2a_c, ha2b_c])

        # Shuffled-label control (3 permutations) at frozen fl
        rng_sh = np.random.default_rng(gc_mod.SEED_PROBE + 9000 + fi * 100)
        sh_accs = []
        for si in range(3):
            yas = rng_sh.permutation(ya_c)
            ybs = rng_sh.permutation(yb_c)
            s1_, _, _ = gc_mod.fit_eval_svd_logreg_cv(Hc_17[fl][ca0:ca1], yas, Hc_17[fl][cb0:cb1], yb_c, c_grid=(0.1, 1.0), seed=gc_mod.SEED_PROBE + si)
            s2_, _, _ = gc_mod.fit_eval_svd_logreg_cv(Hc_17[fl][cb0:cb1], ybs, Hc_17[fl][ca0:ca1], ya_c, c_grid=(0.1, 1.0), seed=gc_mod.SEED_PROBE + 10 + si)
            sh_accs.append(float(0.5 * (s1_.mean() + s2_.mean())))

        gf_c = gc_mod.paired_boot_ci(held_c - sd_c["said"], n_boot=N_BOOT, seed=gc09_mod.SEED_BOOT + 500 + fi * 10)
        gr_c = gc_mod.paired_boot_ci(held_c - sd_c["rest"], n_boot=N_BOOT, seed=gc09_mod.SEED_BOOT + 500 + fi * 10 + 1)
        lbl_c = gc09_mod.classify_gap_0900(gf_c["mean"], gf_c["ci975"][0], gr_c["mean"], gr_c["ci975"][0])
        lf_c = classify_locate_first(
            fam, float(sd_c["said"].mean()), float(sd_c["rest"].mean()), float(held_c.mean()),
            gf_c["mean"], gf_c["ci975"][0], gr_c["mean"], gr_c["ci975"][0],
        )

        # Competitor share on confirm
        comp_a = np.array([int(tok_17.encode(it["comp_str"], add_special_tokens=False)[0]) for it in cc[fam]["A"]], dtype=np.int32)
        comp_b = np.array([int(tok_17.encode(it["comp_str"], add_special_tokens=False)[0]) for it in cc[fam]["B"]], dtype=np.int32)
        comp_hit = np.concatenate([(t1c_17[ca0:ca1] == comp_a), (t1c_17[cb0:cb1] == comp_b)]).astype(np.float64)

        extra_c: dict[str, Any] = {}
        if fam == "compute_inc":
            d10_pos = np.array([tid_to_cpos[int(tok_17.encode(str(dd), add_special_tokens=False)[0])] for dd in range(10)], dtype=np.int64)
            p10_a = np.argmax(clgc_17[ca0:ca1][:, d10_pos], axis=1)
            p10_b = np.argmax(clgc_17[cb0:cb1][:, d10_pos], axis=1)
            t10_a = np.array([int(it["ans_str"]) for it in cc[fam]["A"]])
            t10_b = np.array([int(it["ans_str"]) for it in cc[fam]["B"]])
            i10_a = np.array([int(it["comp_str"]) for it in cc[fam]["A"]])
            i10_b = np.array([int(it["comp_str"]) for it in cc[fam]["B"]])
            extra_c["said_restricted_10digits"] = round(float(0.5 * ((p10_a == t10_a).mean() + (p10_b == t10_b).mean())), 5)
            extra_c["copied_init_v_10digits_A"] = round(float((p10_a == i10_a).mean()), 5)
            extra_c["copied_init_v_10digits_B"] = round(float((p10_b == i10_b).mean()), 5)

        conf_out_17[fam] = {
            "frozen_best_layer": fl,
            "n_classes": len(cc[fam]["A"][0]["classes_str"]),
            "said": round(float(sd_c["said"].mean()), 5),
            "said_A": round(float(sd_c["said_a"].mean()), 5),
            "said_B": round(float(sd_c["said_b"].mean()), 5),
            "said_restricted": round(float(sd_c["rest"].mean()), 5),
            "said_restricted_A": round(float(sd_c["rest_a"].mean()), 5),
            "said_restricted_B": round(float(sd_c["rest_b"].mean()), 5),
            "comp_top1_share": round(float(comp_hit.mean()), 5),
            "bf16_class_top1_eq_top2_tie_rate": round(tie_c, 5),
            "format_penalty_rest_minus_full": round(float(sd_c["rest"].mean() - sd_c["said"].mean()), 5),
            "held": round(float(held_c.mean()), 5),
            "held_shuffled_ctrl_3perm": round(float(np.mean(sh_accs)), 5),
            "gap_full": gf_c["mean"],
            "gap_full_ci975": gf_c["ci975"],
            "gap_restricted": gr_c["mean"],
            "gap_restricted_ci975": gr_c["ci975"],
            "confirm_label_0900": lbl_c,
            **lf_c,
            **extra_c,
        }
        print(
            f"  [1.7B CONF] {fam:21s} @L{fl:02d} | said={conf_out_17[fam]['said']:.3f} rest={conf_out_17[fam]['said_restricted']:.3f} "
            f"held={conf_out_17[fam]['held']:.3f} (shuf={conf_out_17[fam]['held_shuffled_ctrl_3perm']:.3f}) | "
            f"gFull={gf_c['mean']:+.3f} gRest={gr_c['mean']:+.3f} | 0900={lbl_c:17s} | LOC={lf_c['locate_first_label']}",
            flush=True,
        )

    # compute_inc bijection audit on Qwen3-1.7B-Base (func_arg_binding digit probe 0..9 -> compute_inc conf)
    li_inc_17 = best_ls_17["compute_inc"]
    bi_17 = {}
    for l_tag, li_chk in [("best_compute_inc_layer", li_inc_17), ("final_layer", n_l_17)]:
        fa0, fa1 = d_sl[("func_arg_binding", "A")]; fb0, fb1 = d_sl[("func_arg_binding", "B")]
        X_f = np.concatenate([Hd_17[li_chk][fa0:fa1], Hd_17[li_chk][fb0:fb1]], axis=0)
        y_f = np.array([int(it["ans_str"]) for it in cd["func_arg_binding"]["A"] + cd["func_arg_binding"]["B"]], dtype=np.int64)
        ia0, ia1 = c_sl[("compute_inc", "A")]; ib0, ib1 = c_sl[("compute_inc", "B")]
        yt_a = np.array([int(it["ans_str"]) for it in cc["compute_inc"]["A"]], dtype=np.int64)
        yt_b = np.array([int(it["ans_str"]) for it in cc["compute_inc"]["B"]], dtype=np.int64)
        yi_a = np.array([int(it["comp_str"]) for it in cc["compute_inc"]["A"]], dtype=np.int64)
        yi_b = np.array([int(it["comp_str"]) for it in cc["compute_inc"]["B"]], dtype=np.int64)
        _, _, pa = gc_mod.fit_eval_svd_logreg_cv(X_f, y_f, Hc_17[li_chk][ia0:ia1], yt_a, seed=gc09_mod.SEED_BOOT + 901)
        _, _, pb = gc_mod.fit_eval_svd_logreg_cv(X_f, y_f, Hc_17[li_chk][ib0:ib1], yt_b, seed=gc09_mod.SEED_BOOT + 901)
        pred_a, pred_b = pa.argmax(axis=1), pb.argmax(axis=1)
        bi_17[f"{l_tag}_L{li_chk}"] = {
            "form_A_python_acc_vs_x_plus_1": round(float((pred_a == yt_a).mean()), 4),
            "form_A_python_acc_vs_init_x": round(float((pred_a == yi_a).mean()), 4),
            "form_B_prose_acc_vs_x_plus_1": round(float((pred_b == yt_b).mean()), 4),
            "form_B_prose_acc_vs_init_x": round(float((pred_b == yi_b).mean()), 4),
            "pooled_acc_vs_x_plus_1": round(float(0.5 * ((pred_a == yt_a).mean() + (pred_b == yt_b).mean())), 4),
            "pooled_acc_vs_init_x": round(float(0.5 * ((pred_a == yi_a).mean() + (pred_b == yi_b).mean())), 4),
        }
    print(f"  [BIJECTION AUDIT qwen17b] {bi_17}", flush=True)
    del Hd_17, Hc_17
    gc.collect()
    item3b_sec = time.time() - t_17

    # =========================================================================
    # Combined 3-size Qwen band scaling & 5-model LOCATE FIRST confirm table!
    # =========================================================================
    q06_br_mean = {
        bn: round(float(np.mean([sah06_rep["item_3a_per_arm_records"]["untouched_step0"][str(d)]["pca_ordered_heldout2000"][bn]["mean_r2"] for d in DEPTHS])), 5)
        for bn, _, _ in BANDS
    }
    q06_rg_leg_mean = {
        bn: round(float(np.mean([q06_ridge_ext_by_d[str(d)]["legacy_06b_grid"]["bands"][bn]["mean_r2"] for d in DEPTHS])), 5)
        for bn, _, _ in BANDS
    }
    q06_rg_ext_mean = {
        bn: round(float(np.mean([q06_ridge_ext_by_d[str(d)]["extended_grid"]["bands"][bn]["mean_r2"] for d in DEPTHS])), 5)
        for bn, _, _ in BANDS
    }
    # Attach enriched 0.6B TCC ratios from committed report
    q06_tcc_ref = {}
    for d in DEPTHS:
        q06_tcc_ref[str(d)] = {}
        for lbl, mt in [("all_4_teachers", 4), ("no_gemma_3_teachers", 3)]:
            q06_tcc_ref[str(d)][lbl] = enrich_tcc_ratios(
                sah06_rep["item_3b_student_heldout_code_tcc"]["by_depth"][str(d)][lbl]["full_256"], mt
            )

    gc09_p = v4_dir / "exploratory_gap_census_0900_addons_report.json"
    gc09_rep = json.loads(gc09_p.read_text())
    locate_first_5models: dict[str, dict[str, Any]] = {}
    model_order = ("qwen06b", "qwen17b", "qwen8b", "gemma_e2b", "gemma_e4b")
    for mk in model_order:
        if mk == "qwen17b":
            cmap = conf_out_17
        else:
            cmap = gc09_rep["item1_restricted_gap_by_model"][mk]["confirm"]
        by_f = {}
        counts: dict[str, int] = {"FINE": 0, "HELD_NOT_SAID": 0, "NOT_HELD": 0, "COMPUTE": 0, "UNCLEAR": 0}
        nominated = []
        not_held_list = []
        for fam in gc_mod.FAMILIES_12:
            r = cmap[fam]
            lf = classify_locate_first(
                fam, float(r["said"]), float(r["said_restricted"]), float(r["held"]),
                float(r["gap_full"]), float(r["gap_full_ci975"][0]),
                float(r["gap_restricted"]), float(r["gap_restricted_ci975"][0]),
            )
            counts[lf["locate_first_label"]] += 1
            if lf["locate_first_label"] == "HELD_NOT_SAID":
                nominated.append(fam)
            if lf["locate_first_label"] == "NOT_HELD":
                not_held_list.append(fam)
            by_f[fam] = {
                "frozen_best_layer": r["frozen_best_layer"],
                "said": r["said"],
                "said_restricted": r["said_restricted"],
                "held": r["held"],
                "gap_full": r["gap_full"],
                "gap_restricted": r["gap_restricted"],
                "confirm_label_0900": r["confirm_label_0900"],
                **lf,
            }
        locate_first_5models[mk] = {
            "label_counts": counts,
            "held_not_said_nominated_for_repair_stack": nominated,
            "not_held_candidates_for_data_or_shape": not_held_list,
            "mean_conf_said": round(float(np.mean([cmap[f]["said"] for f in gc_mod.FAMILIES_12])), 5),
            "mean_conf_said_restricted": round(float(np.mean([cmap[f]["said_restricted"] for f in gc_mod.FAMILIES_12])), 5),
            "mean_conf_held": round(float(np.mean([cmap[f]["held"] for f in gc_mod.FAMILIES_12])), 5),
            "mean_conf_gap_full": round(float(np.mean([cmap[f]["gap_full"] for f in gc_mod.FAMILIES_12])), 5),
            "mean_conf_gap_restricted": round(float(np.mean([cmap[f]["gap_restricted"] for f in gc_mod.FAMILIES_12])), 5),
            "by_family": by_f,
        }

    # Check recommended 1.7B triple for Item 3c (strictly on dev_local z-shape MSE)
    mse_m06 = item3b_band_res["matched_06b"]["dev1000_z_shape_mse_sum"]
    mse_nom = item3b_band_res["nominal_30_50_70"]["dev1000_z_shape_mse_sum"]
    rec_17b_layers = "matched_06b [5,15,22]" if mse_m06 <= mse_nom else "nominal_30_50_70 [8,14,19]"

    rep = {
        "status": "OK",
        "authority_ref": "AUTHOR'S NOTE 2026-12-06 ~09:15 PT (Items 1, 3a, 3b) + ~08:35 PT Item 1b-d TCC ratios",
        "zero_text_stored": True,
        "script_sha256": sha256_file(Path(__file__)),
        "ref_report_sha256": {
            "exploratory_student_already_has_report.json": sha256_file(sah06_p),
            "exploratory_gap_census_0900_addons_report.json": sha256_file(gc09_p),
        },
        "gpu_name": gpu_name,
        "dtype": "bfloat16",
        "tf32_enabled": False,
        "offline_local_files_only": True,
        "approved_download_qwen17b_manifest": {
            "repo_id": "Qwen/Qwen3-1.7B-Base",
            "revision": REV_Q17,
            "n_files": 10,
            "total_bytes": 3452692285,
            "total_gib": 3.216,
            "num_hidden_layers": 28,
            "hidden_size": 2048,
            "num_attention_heads": 16,
            "num_key_value_heads": 8,
            "head_dim": 128,
            "vocab_size": 151936,
            "tokenizer_exact_3way_equal_06b_17b_8b": True,
            "tokenizer_vocab_entries": len(v17),
        },
        "tcc_lineup_comparability_note": (
            "all_4_teachers (m=4) and no_gemma_3_teachers (m=3) use identical row centering, "
            "unit Frobenius normalization, train_local GPA fitting, and dev_local->eval_local "
            "student Procrustes alignment; however, their consensus targets differ in teacher membership "
            "(m=4 includes Gemma-4-31B, m=3 drops it), so E(m) measures distance to each lineup's own consensus."
        ),
        "mandatory_tcc_caveats": {
            "exact_identity_curve": tcc_mod.IDENTITY_STATEMENT,
            "shared_residue_cancellation": tcc_mod.SHARED_RESIDUE_STATEMENT,
            "distance_geometry_only": "Distance geometry only; does not by itself show that more teachers yield a better trained student.",
        },
        "split_sizes": {
            "train_local_passages": len(train_local),
            "train_local_pts": len(tr_idx),
            "cal_local_passages": len(cal_local),
            "cal_local_pts": len(cal_idx),
            "dev_local_passages": len(dev_local),
            "dev_local_pts": n_dev_pts,
            "eval_local_passages": len(eval_local),
            "eval_local_pts": n_ev_pts,
        },
        "qwen_3size_band_summary_3depth_mean": {
            "qwen06b_matched_5_15_22": {
                "bridge_r2": q06_br_mean,
                "ridge_r2_legacy_06b_grid": q06_rg_leg_mean,
                "ridge_r2_extended_grid": q06_rg_ext_mean,
            },
            "qwen17b_matched_5_15_22": {
                "bridge_r2": item3b_band_res["matched_06b"]["mean_3depth_bridge_r2_heldout2000"],
                "ridge_r2_legacy_06b_grid": item3b_band_res["matched_06b"]["mean_3depth_ridge_r2_legacy_06b_grid"],
                "ridge_r2_extended_grid": item3b_band_res["matched_06b"]["mean_3depth_ridge_r2_extended_grid"],
            },
            "qwen17b_nominal_8_14_19": {
                "bridge_r2": item3b_band_res["nominal_30_50_70"]["mean_3depth_bridge_r2_heldout2000"],
                "ridge_r2_legacy_06b_grid": item3b_band_res["nominal_30_50_70"]["mean_3depth_ridge_r2_legacy_06b_grid"],
                "ridge_r2_extended_grid": item3b_band_res["nominal_30_50_70"]["mean_3depth_ridge_r2_extended_grid"],
            },
            "qwen8b_proportional_6_19_29": {
                "bridge_r2": item3a_res["proportional_06b"]["mean_3depth_bridge_r2_heldout2000"],
                "ridge_r2_legacy_06b_grid": item3a_res["proportional_06b"]["mean_3depth_ridge_r2_legacy_06b_grid"],
                "ridge_r2_extended_grid": item3a_res["proportional_06b"]["mean_3depth_ridge_r2_extended_grid"],
            },
            "qwen8b_nominal_11_18_25": {
                "bridge_r2": item3a_res["nominal_30_50_70"]["mean_3depth_bridge_r2_heldout2000"],
                "ridge_r2_legacy_06b_grid": item3a_res["nominal_30_50_70"]["mean_3depth_ridge_r2_legacy_06b_grid"],
                "ridge_r2_extended_grid": item3a_res["nominal_30_50_70"]["mean_3depth_ridge_r2_extended_grid"],
            },
            "dev1000_z_shape_mse_17b_recommendation": rec_17b_layers,
        },
        "qwen06b_ref_ridge_extended_grid": q06_ridge_ext_by_d,
        "qwen06b_ref_code_tcc_enriched": q06_tcc_ref,
        "item_3a_qwen8b": {
            "hf_id": "Qwen/Qwen3-8B-Base",
            "revision": REV_Q8B,
            "n_layers": 36,
            "d_model": 4096,
            "vram_load_gib": round(vram_load_8b, 3),
            "vram_peak_gib": round(vram_peak_8b, 3),
            "gpu_extract_sec": round(ext_8b_sec, 2),
            "total_elapsed_sec": round(item3a_sec, 2),
            "layer_sets": item3a_res,
        },
        "item_3b_qwen17b": {
            "hf_id": "Qwen/Qwen3-1.7B-Base",
            "revision": REV_Q17,
            "n_layers": 28,
            "d_model": 2048,
            "vram_load_gib": round(vram_load_17, 3),
            "vram_peak_gib": round(vram_peak_17, 3),
            "gpu_extract_code_sec": round(ext_17_code_sec, 2),
            "gpu_extract_census_sec": round(ext_17_cen_sec, 2),
            "total_elapsed_sec": round(item3b_sec, 2),
            "saved_heldout2000_states_5_15_22": saved_17_meta,
            "band_read_and_code_tcc": item3b_band_res,
            "prompt_sha256_parity_verified": sha_chk,
            "lookup_screen_2a_20261245": scr2,
            "lookup_screen_3a_20261246": scr3,
            "lookup_screen_reading": scr_reading,
            "optional_head_aim_screen_if_clean": head_aim_17,
            "gap_census_12fam": {
                "mean_disc_gap_full": round(float(np.mean([disc_out_17[f]["gap_full"] for f in gc_mod.FAMILIES_12])), 5),
                "mean_disc_gap_restricted": round(float(np.mean([disc_out_17[f]["gap_restricted"] for f in gc_mod.FAMILIES_12])), 5),
                "mean_conf_gap_full": round(float(np.mean([conf_out_17[f]["gap_full"] for f in gc_mod.FAMILIES_12])), 5),
                "mean_conf_gap_restricted": round(float(np.mean([conf_out_17[f]["gap_restricted"] for f in gc_mod.FAMILIES_12])), 5),
                "discovery": disc_out_17,
                "confirm": conf_out_17,
                "compute_inc_bijection_audit": bi_17,
            },
        },
        "locate_first_5models_confirm": locate_first_5models,
        "elapsed_sec": round(time.time() - t0, 2),
    }

    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(rep, indent=2))
    print(f"\n[DONE] Wrote {out_p.name} ({out_p.stat().st_size/1024:.1f} KB, sha={sha256_file(out_p)[:12]}) in {rep['elapsed_sec']:.1f}s", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("self_test", "run"), required=True)
    ap.add_argument("--hf-hub-dir", default="")
    ap.add_argument("--frames-pack", default="")
    ap.add_argument("--cache-dir", default="")
    ap.add_argument("--scaleup-dir", default="")
    ap.add_argument("--v4-dir", default="")
    ap.add_argument("--out-json", default="")
    ap.add_argument("--bs-8b", type=int, default=4)
    ap.add_argument("--bs-17b-code", type=int, default=16)
    ap.add_argument("--bs-17b-census", type=int, default=32)
    args = ap.parse_args()
    if args.mode == "self_test":
        mode_self_test()
    else:
        for k in ("hf_hub_dir", "frames_pack", "cache_dir", "scaleup_dir", "v4_dir", "out_json"):
            assert getattr(args, k), f"Missing required --{k.replace('_','-')}"
        mode_run(args)


if __name__ == "__main__":
    main()
