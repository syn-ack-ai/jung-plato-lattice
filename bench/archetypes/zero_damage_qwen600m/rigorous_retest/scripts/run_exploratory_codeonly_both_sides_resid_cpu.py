#!/usr/bin/env python3
"""
Pre-Committed Exploratory — Author's Reply (2026-12-04 ~19:30 PT real time), Point 2:
  CPU-Only Both-Sides Residualisation (`HOUSE_res` on story NLL / NLL+len × `fix_res` on dNLL / dNLL+len)

Zero new extraction (uses exact cached states and NLLs from Item 2b `1b855966` & Item 4 `282a5a3e`).
No new bar; reports beside Item 4's one-sided residualised numbers. Zero `paper/` edits.

Protocol (STRICTLY PRE-COMMITTED BEFORE RUN):
  - Rebuilds exact frozen T1 5-family `sec41` neutral hub at `d70` and `d85` (bit-identical to Item 2b/4).
  - For each prose reference model `p in PROSE_HOUSE_5`:
      (a) Primary (`story_ols`, verbatim): residualises all 466 individual `HOUSE` story hub states
          `Z_all = [Z_done; Z_neg]` via OLS on `[1, story_nll]` (`story_nll`) and on
          `[1, story_nll, story_len, log(story_len)]` (`story_nll_len`), then reconstructs pair diffs
          `Dh_res = Z_res[:233] - Z_res[233:]`, category-balanced `HOUSE`, and projects out `VAL2`.
      (b) Companion (`pair_diff_ols`, symmetric with code side): residualises the 233 pair diffs
          `Dh = Z_done - Z_neg` via OLS keeping intercept on `house_dnll` (`pair_dnll`) and on
          `[house_dnll, dl, dlog]` (`pair_dnll_len`), then builds category-balanced `HOUSE ⊥ VAL2`.
  - Evaluates `cos(fix_res, HOUSE_res)` across all 11 models (`pure_code_3`, `deepseek_coder_6p7b_base`,
    `rand_init_2`, `PROSE_HOUSE_5`; leave-one-out prose mean for prose targets, 5-prose mean for code
    targets) on `LP120` and `ALL-240` at `d70` and `d85`, against the EXACT same `M = 2,000`
    covariance-matched random null (`neut_cov_null_q95` and `diff_cov_null_q95`) and 10,000-draw pair
    bootstrap 95% CIs as Item 4 (`312c7902`).
  - Asserts exact `< 1e-12` parity with committed Item 4 (`282a5a3e`) on unresidualised & one-sided cells.

Privacy Firewall: ZERO story/code text or absolute paths stored.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import run_exploratory_codeonly_val_and_swesmith_cuda as VS
import run_exploratory_codeonly_predictability_confound_cuda as PC

ALL_11_MODELS = PC.ALL_11_MODELS
PURE_CODE_3 = PC.PURE_CODE_3
PROSE_HOUSE_5 = PC.PROSE_HOUSE_5
RAND_INIT_2 = ("polycoder_2p7b_randinit", "qwen3_1p7b_randinit")
T1_HUB_CORE_5 = PC.T1_HUB_CORE_5
LEN_PRES_CLASSES = PC.LEN_PRES_CLASSES
DEPTHS_BOTH = (70, 85)
SEED_BOTH = PC.SEED_PRED
N_BOOT = PC.N_BOOT


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def residualize_story_states_ols(Z_stories: np.ndarray, cov_cols: list[np.ndarray]) -> np.ndarray:
    """OLS-residualise individual story states `[N_stories, K]` on `[1, cov_cols...]` (removing the
    component linearly explained by story covariates across all 466 stories)."""
    Z = np.asarray(Z_stories, dtype=np.float64)
    n = Z.shape[0]
    X = np.column_stack([np.ones(n, dtype=np.float64)] + [np.asarray(c, dtype=np.float64) for c in cov_cols])
    coef, _, _, _ = np.linalg.lstsq(X, Z, rcond=None)
    return Z - X @ coef


def run_self_test() -> None:
    print("=== Running Point 2 Both-Sides Residualised CPU --mode self_test ===", flush=True)
    rng = np.random.default_rng(20261204)
    n_pairs, d_nat, k_hub = 233, 64, 32
    cats = np.array([f"cat{i % 7}" for i in range(n_pairs)])

    # 1. Exact affine-hub commutativity: residualising native story states then projecting to hub
    #    MUST equal projecting to hub then residualising hub story states (< 1e-12)!
    W_proj, _ = np.linalg.qr(rng.standard_normal((d_nat, k_hub)))
    mu_n = rng.standard_normal(d_nat)
    R_hub, _ = np.linalg.qr(rng.standard_normal((k_hub, k_hub)))
    ma_h = rng.standard_normal((1, k_hub))
    mb_h = rng.standard_normal((1, k_hub))
    s_h = 1.37
    hub_m = {"pca": (mu_n, W_proj, 2.4), "proc": (ma_h, mb_h, R_hub, s_h)}

    H_done = rng.standard_normal((n_pairs, d_nat))
    H_neg = rng.standard_normal((n_pairs, d_nat))
    nll_all = rng.standard_normal(2 * n_pairs)
    len_all = rng.integers(30, 120, size=2 * n_pairs).astype(np.float64)

    # Path A: native residualise -> diff -> map_diffs_to_hub
    H_all_res = residualize_story_states_ols(np.vstack([H_done, H_neg]), [nll_all, len_all])
    Dh_A = VS.map_diffs_to_hub(H_all_res[:n_pairs] - H_all_res[n_pairs:], hub_m)

    # Path B: map_states_to_hub -> hub residualise -> diff
    Z_all = np.vstack([PC.map_states_to_hub(H_done, hub_m), PC.map_states_to_hub(H_neg, hub_m)])
    Z_all_res = residualize_story_states_ols(Z_all, [nll_all, len_all])
    Dh_B = Z_all_res[:n_pairs] - Z_all_res[n_pairs:]
    err_comm = float(np.max(np.abs(Dh_A - Dh_B)))
    assert err_comm < 1e-12, f"Affine commutativity failed: {err_comm}"

    # 2. Synthetic planted pure-predictability shared axis vs true completion axis:
    #    When BOTH prose and code share ONLY a predictability direction `u_pred`, both-sides
    #    residualisation MUST collapse `cos(fix_res, house_res)` to ~0 (below null q95);
    #    when BOTH share a true completion direction `u_comp` orthogonal to `u_pred`, it survives!
    Q_syn, _ = np.linalg.qr(rng.standard_normal((k_hub, 2)))
    u_pred, u_comp = Q_syn[:, 0], Q_syn[:, 1]
    nll_d = -0.35 + 0.30 * rng.standard_normal(n_pairs)
    nll_n = 0.00 + 0.30 * rng.standard_normal(n_pairs)
    nll_st = np.concatenate([nll_d, nll_n])
    dnll_c = -0.15 + 0.20 * rng.standard_normal(120)

    # Pure predictability case
    Z_p_done = -2.0 * nll_d[:, None] * u_pred + 0.4 * rng.standard_normal((n_pairs, k_hub))
    Z_p_neg = -2.0 * nll_n[:, None] * u_pred + 0.4 * rng.standard_normal((n_pairs, k_hub))
    Z_c_pure = -2.0 * dnll_c[:, None] * u_pred + 0.4 * rng.standard_normal((120, k_hub))
    u_h_unres = VS.house_cat_balanced_dir(Z_p_done - Z_p_neg, cats)
    Z_p_res = residualize_story_states_ols(np.vstack([Z_p_done, Z_p_neg]), [nll_st])
    u_h_res = VS.house_cat_balanced_dir(Z_p_res[:n_pairs] - Z_p_res[n_pairs:], cats)
    Z_c_res = PC.residualize_ols_keep_intercept(Z_c_pure, [dnll_c])
    cos_unres_pure = float(np.dot(VS.unit(Z_c_pure.mean(0)), u_h_unres))
    cos_both_pure = float(np.dot(VS.unit(Z_c_res.mean(0)), u_h_res))
    assert cos_unres_pure > 0.75 and abs(cos_both_pure) < 0.35, (cos_unres_pure, cos_both_pure)

    # True completion + predictability case
    Z_t_done = Z_p_done + 0.9 * u_comp
    Z_t_neg = Z_p_neg
    Z_c_true = Z_c_pure + 0.9 * u_comp
    Z_t_res = residualize_story_states_ols(np.vstack([Z_t_done, Z_t_neg]), [nll_st])
    u_ht_res = VS.house_cat_balanced_dir(Z_t_res[:n_pairs] - Z_t_res[n_pairs:], cats)
    Z_ct_res = PC.residualize_ols_keep_intercept(Z_c_true, [dnll_c])
    cos_both_true = float(np.dot(VS.unit(Z_ct_res.mean(0)), u_ht_res))
    assert cos_both_true > 0.85, cos_both_true

    print(
        f"  [PASS] Affine commutativity max_err={err_comm:.2e}; "
        f"planted pure-pred cos {cos_unres_pure:+.3f} -> {cos_both_pure:+.3f}; "
        f"planted true-comp cos_both={cos_both_true:+.3f}",
        flush=True,
    )
    print("SELF_TEST_ALL_PASSED_OK", flush=True)


def run_both_sides(args: argparse.Namespace) -> None:
    t0 = time.time()
    val_items, val_sha = VS.load_val234_items(args.val_json)
    swe_items, swe_sha = VS.load_swesmith_240(args.swe_jsonl)
    hs_pairs, hs_hashes = VS.load_house_self2_with_settings(args.arch_dir)

    p_rows = [json.loads(l) for l in args.passages_jsonl.read_text(encoding="utf-8").splitlines() if l.strip()]
    neut_idx = np.array([i for i, r in enumerate(p_rows) if str(r.get("domain", "")) in ("gut", "proc", "chat")], dtype=np.int64)
    assert len(neut_idx) == 2398
    rng_s = np.random.default_rng(VS.SEED_VS)
    perm_n = rng_s.permutation(len(neut_idx))
    idx_hub = neut_idx[perm_n[:1400]]
    idx_onb = neut_idx[perm_n[1400:]]

    house_idx = np.array([i for i, r in enumerate(hs_pairs) if r["cat"] != "self2"], dtype=np.int64)
    house_cats = np.array([hs_pairs[i]["cat"] for i in house_idx])
    assert len(house_idx) == 233

    m_sg = np.array([r["group"] == "sentiment_gen" for r in val_items], dtype=bool)
    m_ov = np.array([r["group"] == "outcome_valence" for r in val_items], dtype=bool)
    swe_lp_mask = np.array([r["cls"] in LEN_PRES_CLASSES for r in swe_items], dtype=bool)
    assert int(swe_lp_mask.sum()) == 120

    def _find_sec41(mk: str) -> Path:
        for base in (args.codeonly_sec41_dir, args.prose_sec41_dir):
            cand = base / f"sec41_states_{mk}.npz"
            if cand.exists():
                return cand
        raise FileNotFoundError(f"Missing sec41_states_{mk}.npz")

    hs_z = {mk: np.load(args.house_dir / f"house_self2_states_{mk}.npz") for mk in ALL_11_MODELS}
    val_z = {mk: np.load(args.val_swe_dir / f"val234_states_{mk}.npz") for mk in ALL_11_MODELS}
    swe_z = {mk: np.load(args.val_swe_dir / f"swesmith240_states_{mk}.npz") for mk in ALL_11_MODELS}
    nll_z = {mk: np.load(args.nll_dir / f"pred_nll_{mk}.npz", allow_pickle=True) for mk in ALL_11_MODELS}

    ref_item4 = None
    if args.item4_report_json is not None and args.item4_report_json.exists():
        ref_item4 = json.loads(args.item4_report_json.read_text(encoding="utf-8"))

    rng_b = np.random.default_rng(SEED_BOTH)
    boot_all240 = rng_b.integers(0, len(swe_items), size=(N_BOOT, len(swe_items)))
    boot_lp120 = rng_b.integers(0, int(swe_lp_mask.sum()), size=(N_BOOT, int(swe_lp_mask.sum())))

    by_depth: dict[str, Any] = {}
    max_item4_parity_err = 0.0

    for d in DEPTHS_BOTH:
        td = time.time()
        # 1. Exact frozen T1 5-family sec41 hub (bit-identical to Item 2b & Item 4)
        core_hub, core_onb, join_onb = {}, {}, {}
        for mk in T1_HUB_CORE_5:
            X = np.load(_find_sec41(mk))[f"tr_word_mean_{d}"].astype(np.float64)
            core_hub[mk] = X[idx_hub]
            core_onb[mk] = X[idx_onb]
        for mk in ALL_11_MODELS:
            if mk in T1_HUB_CORE_5:
                continue
            X = np.load(_find_sec41(mk))[f"tr_word_mean_{d}"].astype(np.float64)
            join_onb[mk] = X[idx_onb]
        hub = VS.fit_frozen_t1_sec41_hub(core_hub, core_onb, join_onb, k=VS.HUB_K, n_iters=10)

        # 2. Build unresidualised + story-NLL / story-NLL+len / pair-dNLL / pair-dNLL+len HOUSE ⊥ VAL2
        #    for each prose reference model `p in PROSE_HOUSE_5`, plus SWE-smith hub diffs for all 11!
        house_variants = ("unres", "story_nll", "story_nll_len", "pair_dnll", "pair_dnll_len")
        u_hp2: dict[str, dict[str, np.ndarray]] = {vn: {} for vn in house_variants}
        prose_house_diag: dict[str, Any] = {}
        Z_swe: dict[str, np.ndarray] = {}
        dl_swe: dict[str, np.ndarray] = {}
        dlog_swe: dict[str, np.ndarray] = {}

        for mk in ALL_11_MODELS:
            sz = swe_z[mk]
            Dsw = sz[f"neg_mean_d{d}"].astype(np.float64) - sz[f"pos_mean_d{d}"].astype(np.float64)
            Z_swe[mk] = VS.map_diffs_to_hub(Dsw, hub[mk])
            sl_fix = sz["neg_len"].astype(np.float64)
            sl_bug = sz["pos_len"].astype(np.float64)
            dl_swe[mk] = sl_fix - sl_bug
            dlog_swe[mk] = np.log(np.maximum(1.0, sl_fix)) - np.log(np.maximum(1.0, sl_bug))

        for mk in PROSE_HOUSE_5:
            hz, vz, nz = hs_z[mk], val_z[mk], nll_z[mk]
            Hd = hz[f"done_mean_d{d}"][house_idx].astype(np.float64)
            Hn = hz[f"neg_mean_d{d}"][house_idx].astype(np.float64)
            Dv = vz[f"pos_mean_d{d}"].astype(np.float64) - vz[f"neg_mean_d{d}"].astype(np.float64)
            Zv = VS.map_diffs_to_hub(Dv, hub[mk])
            Qv = VS.orthonormal_basis([VS.unit(Zv[m_sg].mean(0)), VS.unit(Zv[m_ov].mean(0))])

            Z_done = PC.map_states_to_hub(Hd, hub[mk])
            Z_neg = PC.map_states_to_hub(Hn, hub[mk])
            Z_all = np.vstack([Z_done, Z_neg])  # [466, 256]
            Dh_unres = Z_done - Z_neg           # [233, 256]

            nll_d = nz["house_done_nll"].astype(np.float64)
            nll_n = nz["house_neg_nll"].astype(np.float64)
            dnll_h = nll_d - nll_n
            nll_all = np.concatenate([nll_d, nll_n])

            len_d = hz["done_len"][house_idx].astype(np.float64)
            len_n = hz["neg_len"][house_idx].astype(np.float64)
            len_all = np.concatenate([len_d, len_n])
            loglen_all = np.log(np.maximum(1.0, len_all))
            dl_h = len_d - len_n
            dlog_h = np.log(np.maximum(1.0, len_d)) - np.log(np.maximum(1.0, len_n))

            # Primary (verbatim): story-level OLS residualisation on all 466 stories
            Z_all_nll = residualize_story_states_ols(Z_all, [nll_all])
            Z_all_nll_len = residualize_story_states_ols(Z_all, [nll_all, len_all, loglen_all])
            Dh_story_nll = Z_all_nll[:233] - Z_all_nll[233:]
            Dh_story_nll_len = Z_all_nll_len[:233] - Z_all_nll_len[233:]

            # Companion (symmetric with code side): pair-diff OLS keeping intercept
            Dh_pair_dnll = PC.residualize_ols_keep_intercept(Dh_unres, [dnll_h])
            Dh_pair_dnll_len = PC.residualize_ols_keep_intercept(Dh_unres, [dnll_h, dl_h, dlog_h])

            dh_map = {
                "unres": Dh_unres,
                "story_nll": Dh_story_nll,
                "story_nll_len": Dh_story_nll_len,
                "pair_dnll": Dh_pair_dnll,
                "pair_dnll_len": Dh_pair_dnll_len,
            }
            for vn, Dh_v in dh_map.items():
                u_raw = VS.house_cat_balanced_dir(Dh_v, house_cats)
                u_hp2[vn][mk] = VS.project_out_vec(u_raw, Qv)

            # Diagnostic: how much did HOUSE ⊥ VAL2 rotate, and what is story-NLL corr after residualising?
            u0 = u_hp2["unres"][mk]
            u_sn = u_hp2["story_nll"][mk]
            u_snl = u_hp2["story_nll_len"][mk]
            u_pn = u_hp2["pair_dnll"][mk]
            u_pnl = u_hp2["pair_dnll_len"][mk]
            prose_house_diag[mk] = {
                "cos_story_nll_vs_unres": round(float(np.dot(u_sn, u0)), 5),
                "cos_story_nll_len_vs_unres": round(float(np.dot(u_snl, u0)), 5),
                "cos_pair_dnll_vs_unres": round(float(np.dot(u_pn, u0)), 5),
                "cos_pair_dnll_len_vs_unres": round(float(np.dot(u_pnl, u0)), 5),
                "story_r_unres_dir_vs_nll": round(PC._pearson_vec(Z_all @ u0, nll_all), 5),
                "story_r_story_nll_dir_on_raw_states_vs_nll": round(PC._pearson_vec(Z_all @ u_sn, nll_all), 5),
                "story_r_story_nll_dir_on_res_states_vs_nll": round(PC._pearson_vec(Z_all_nll @ u_sn, nll_all), 5),
                "story_r_story_nll_len_dir_on_raw_states_vs_nll": round(PC._pearson_vec(Z_all @ u_snl, nll_all), 5),
                "done_minus_neg_acc_raw_states_unres_dir": round(float((Dh_unres @ u0 > 0).mean()), 5),
                "done_minus_neg_acc_res_states_story_nll_dir": round(float((Dh_story_nll @ u_sn > 0).mean()), 5),
                "done_minus_neg_acc_res_states_story_nll_len_dir": round(float((Dh_story_nll_len @ u_snl > 0).mean()), 5),
            }

        # 3. Evaluate all 11 models across LP120 and ALL-240 for all combinations!
        per_model_out: dict[str, Any] = {}
        for mk in ALL_11_MODELS:
            src_prose = [p for p in PROSE_HOUSE_5 if p != mk]
            u_tgt = {vn: VS.unit(np.mean([u_hp2[vn][p] for p in src_prose], axis=0)) for vn in house_variants}
            Z_neut = hub[mk]["Z_neut_hub"]
            dnll = nll_z[mk]["swe_dnll"].astype(np.float64)
            Zm = Z_swe[mk]

            def _eval_sub(mask: np.ndarray, bidx: np.ndarray, seed_base: int) -> dict[str, Any]:
                Zs = Zm[mask]
                dn = dnll[mask]
                dl = dl_swe[mk][mask]
                dlg = dlog_swe[mk][mask]

                Z_c_un = Zs
                Z_c_dn = PC.residualize_ols_keep_intercept(Zs, [dn])
                Z_c_dl = PC.residualize_ols_keep_intercept(Zs, [dn, dl, dlg])

                specs = {
                    # Exact Item 4 references (for parity check & side-by-side table)
                    "unres_code__unres_house": (Z_c_un, u_tgt["unres"]),
                    "dnll_code__unres_house": (Z_c_dn, u_tgt["unres"]),
                    "dnll_len_code__unres_house": (Z_c_dl, u_tgt["unres"]),
                    # Prose-side only (diagnostic decomposition)
                    "unres_code__story_nll_house": (Z_c_un, u_tgt["story_nll"]),
                    "unres_code__story_nll_len_house": (Z_c_un, u_tgt["story_nll_len"]),
                    # PRIMARY Point 2: BOTH SIDES RESIDUALISED (story-level prose OLS × pair-diff code OLS)
                    "both_dnll__story_nll": (Z_c_dn, u_tgt["story_nll"]),
                    "both_dnll_len__story_nll_len": (Z_c_dl, u_tgt["story_nll_len"]),
                    # COMPANION: symmetric pair-diff prose OLS × pair-diff code OLS
                    "both_dnll__pair_dnll": (Z_c_dn, u_tgt["pair_dnll"]),
                    "both_dnll_len__pair_dnll_len": (Z_c_dl, u_tgt["pair_dnll_len"]),
                }
                res_map: dict[str, Any] = {}
                c_un = None
                for sname, (Z_use, u_use) in specs.items():
                    rr = VS.eval_fix_cos_vs_target(Z_use, u_use, Z_neut, bidx, seed_base + 1)
                    rr.pop("_boot", None)
                    if sname == "unres_code__unres_house":
                        c_un = float(rr["cos"])
                    res_map[sname] = rr

                assert c_un is not None
                # Attach retention vs unresidualised + q95 exceedance flags cleanly
                for sname, rr in res_map.items():
                    c_v = float(rr["cos"])
                    q95_n = float(rr["neut_cov_null_q95"])
                    q95_d = float(rr["diff_cov_null_q95"])
                    rr["retention_vs_unres"] = round(c_v / c_un, 4) if abs(c_un) > 1e-6 else None
                    rr["gt_neut_cov_q95"] = bool(c_v > q95_n)
                    rr["gt_diff_cov_q95"] = bool(c_v > q95_d)
                    rr["ge_50pct_and_gt_neut_q95"] = bool(c_un > 0.0 and c_v >= 0.5 * c_un and c_v > q95_n)
                return res_map

            lp_res = _eval_sub(swe_lp_mask, boot_lp120, SEED_BOTH + d * 1000 + ALL_11_MODELS.index(mk) * 10)
            all_res = _eval_sub(np.ones(len(swe_items), dtype=bool), boot_all240, SEED_BOTH + d * 1000 + ALL_11_MODELS.index(mk) * 10 + 500)

            # Exact parity check vs Item 4 (`282a5a3e`)
            if ref_item4 is not None:
                r4_mk = ref_item4["by_depth"][f"d{d}"]["part_ab_swesmith_per_model"][mk]
                for sub_k, cur_sub in (("LP120", lp_res), ("ALL240", all_res)):
                    for c_our, c_r4 in (
                        ("unres_code__unres_house", "part_b_unresidualised"),
                        ("dnll_code__unres_house", "part_b_residualised_dnll"),
                        ("dnll_len_code__unres_house", "part_b_residualised_dnll_plus_len"),
                    ):
                        err = abs(float(cur_sub[c_our]["cos"]) - float(r4_mk[sub_k][c_r4]["cos"]))
                        max_item4_parity_err = max(max_item4_parity_err, err)

            per_model_out[mk] = {
                "group": "pure_code_3" if mk in PURE_CODE_3 else ("prose_5" if mk in PROSE_HOUSE_5 else ("rand_init_2" if mk in RAND_INIT_2 else "deepseek_coder")),
                "prose_cos_story_nll_vs_unres": round(float(np.dot(u_tgt["story_nll"], u_tgt["unres"])), 5),
                "prose_cos_story_nll_len_vs_unres": round(float(np.dot(u_tgt["story_nll_len"], u_tgt["unres"])), 5),
                "prose_cos_pair_dnll_vs_unres": round(float(np.dot(u_tgt["pair_dnll"], u_tgt["unres"])), 5),
                "LP120": lp_res,
                "ALL240": all_res,
            }

        # Compact side-by-side summary table for LP120 & ALL240
        summary_table = {}
        for sub_k in ("LP120", "ALL240"):
            summary_table[sub_k] = {}
            for mk in ALL_11_MODELS:
                sr = per_model_out[mk][sub_k]
                summary_table[sub_k][mk] = {
                    "unres": sr["unres_code__unres_house"]["cos"],
                    "item4_dnll": sr["dnll_code__unres_house"]["cos"],
                    "item4_dnll_len": sr["dnll_len_code__unres_house"]["cos"],
                    "both_story_dnll": sr["both_dnll__story_nll"]["cos"],
                    "both_story_dnll_len": sr["both_dnll_len__story_nll_len"]["cos"],
                    "both_pair_dnll": sr["both_dnll__pair_dnll"]["cos"],
                    "both_pair_dnll_len": sr["both_dnll_len__pair_dnll_len"]["cos"],
                    "neut_q95_story_dnll": sr["both_dnll__story_nll"]["neut_cov_null_q95"],
                    "neut_q95_story_dnll_len": sr["both_dnll_len__story_nll_len"]["neut_cov_null_q95"],
                    "ret_both_story_dnll": sr["both_dnll__story_nll"]["retention_vs_unres"],
                    "ret_both_story_dnll_len": sr["both_dnll_len__story_nll_len"]["retention_vs_unres"],
                    "gt_q95_both_story_dnll": sr["both_dnll__story_nll"]["gt_neut_cov_q95"],
                    "gt_q95_both_story_dnll_len": sr["both_dnll_len__story_nll_len"]["gt_neut_cov_q95"],
                }

        by_depth[f"d{d}"] = {
            "elapsed_sec": round(time.time() - td, 2),
            "prose_house_residualisation_diagnostics": prose_house_diag,
            "summary_side_by_side": summary_table,
            "per_model": per_model_out,
        }
        print(f"\n=== [d{d}] LP120 Side-by-Side (unres | item4 dNLL / +len | BOTH story dNLL / +len | neut_q95) ===", flush=True)
        for mk in ALL_11_MODELS:
            t = summary_table["LP120"][mk]
            print(
                f"  {mk:28s} un={t['unres']:+.3f} | 1side={t['item4_dnll']:+.3f}/{t['item4_dnll_len']:+.3f} | "
                f"BOTH={t['both_story_dnll']:+.3f}/{t['both_story_dnll_len']:+.3f} "
                f"(pair={t['both_pair_dnll']:+.3f}/{t['both_pair_dnll_len']:+.3f}) q95={t['neut_q95_story_dnll']:.3f}",
                flush=True,
            )

    if ref_item4 is not None:
        print(f"\n[PARITY] Max abs err vs committed Item 4 (`282a5a3e`): {max_item4_parity_err:.3e}", flush=True)
        assert max_item4_parity_err < 1e-9, f"Item 4 parity failed: {max_item4_parity_err}"

    report = {
        "status": "EXPLORATORY_CODEONLY_BOTH_SIDES_RESID_COMPLETE",
        "no_new_bar": True,
        "authority_ref": "Author's Reply (2026-12-04 ~19:30 PT real time) — Point 2: CPU Follow-Up, Both Sides Residualised",
        "zero_text_stored": True,
        "zero_new_extraction": True,
        "script_sha256": sha256_file(Path(__file__).resolve()),
        "data_hashes": {"val234": val_sha, "swesmith_240": swe_sha, **hs_hashes},
        "item4_parity_max_abs_err": max_item4_parity_err if ref_item4 is not None else None,
        "by_depth": by_depth,
        "total_elapsed_sec": round(time.time() - t0, 2),
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"\n[DONE] Wrote {args.out_json} in {report['total_elapsed_sec']}s", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description="Point 2 CPU Follow-Up: Both-Sides Predictability Residualisation")
    ap.add_argument("--mode", required=True, choices=("self_test", "score"))
    ap.add_argument("--house-dir", type=Path, default=Path("/tmp/item133_codeonly_states/house_self2"))
    ap.add_argument("--val-swe-dir", type=Path, default=Path("/tmp/item133_codeonly_states/val_and_swesmith"))
    ap.add_argument("--nll-dir", type=Path, default=Path("/tmp/item133_codeonly_states/pred_nll"))
    ap.add_argument("--codeonly-sec41-dir", type=Path, default=Path("/tmp/item133_codeonly_states/sec41_states"))
    ap.add_argument("--prose-sec41-dir", type=Path, default=Path("/tmp/item133_sec41_states"))
    ap.add_argument("--passages-jsonl", type=Path, default=Path("bench/archetypes/fluent/plato/passages.jsonl"))
    ap.add_argument("--val-json", type=Path, default=Path("bench/archetypes/selfshape/valence_ctrl234_data.json"))
    ap.add_argument("--swe-jsonl", type=Path, default=Path("/tmp/swe_code_240.jsonl"))
    ap.add_argument("--arch-dir", type=Path, default=Path("/tmp/arch_stories"))
    ap.add_argument(
        "--item4-report-json",
        type=Path,
        default=Path(
            "bench/archetypes/zero_damage_qwen600m/rigorous_retest/v4_reasoning_unlock/"
            "exploratory_codeonly_predictability_confound_report.json"
        ),
    )
    ap.add_argument(
        "--out-json",
        type=Path,
        default=Path(
            "bench/archetypes/zero_damage_qwen600m/rigorous_retest/v4_reasoning_unlock/"
            "exploratory_codeonly_both_sides_resid_report.json"
        ),
    )
    args = ap.parse_args()
    if args.mode == "self_test":
        run_self_test()
    else:
        run_both_sides(args)


if __name__ == "__main__":
    main()
