#!/usr/bin/env python3
"""
Exploratory Item 109 — Sec. 4.8.2 (Claim C) Recheck on Published C5 Parity Gate (109a) & Frontier Models Alone (109b-109c).

STATUS: EXPLORATORY_UNREGISTERED (Referee Note Part B Item 109; pre-registered BEFORE running;
CPU analysis only, zero training, zero paper edits, zero folktale text stored, Item 99 dynamic findings hygiene).

Protocol (Referee Note Item 109):
  - Analysis UNCHANGED from published Sec. 4.8.2 (`round7_claim_c_seal.py` & `round4_folklore_audit.py`):
      * Same 7 bases (`Q_jung7_labeled`, `PCA7_jung_unlabeled`, `PCA7_jung_setcent`,
        `Q_fam7_labeled`, `PCA7_fam_unlabeled`, `Q_jobs7_labeled`, `PCA7_jobs_unlabeled`).
      * Same 5 predicted Jung-to-ATU pairings:
          `("Trickster", "01_Animal_Trickster")`, `("Trickster", "11_Jokes_Tricksters")`,
          `("Hero", "02_Supernatural_Adversary")`, `("Wise_Old_Man", "05_Supernatural_Helpers")`,
          `("Shadow", "10_Stupid_Ogre_Devil")` (5,000-draw permutation test `p_perm_upper`).
      * Same `v_dir`, division-stratified whole-ATU-type 2,000-draw bootstrap (percentile & basic CIs),
        fixed-source Holm-7 corrections, and 200-base / 10,000-draw within-setting shuffle null.
  - Item 109a PARITY GATE (MUST PASS FIRST):
      * Published neutral C5 (`n=480`) must reproduce:
          `Q_jung7 = 0.13803`, `PCA7_setcent = 0.15729`, `Q_jobs7 = 0.07300`
        each within `0.002`.
  - Item 109b (`--phase eval-models-109b`, runs ONLY after 109a passes):
      * Evaluates `gemma4_31b` alone and `qwen38_27b` alone at `50 / 70 / 85%` depth,
        at BOTH `top_256` (PCA-256 fitted on the model's neutral/story states) AND `full_width`,
        at BOTH `clause_end` (mean over published clause-end read points per story) AND
        `content_mean` (mean over non-token-0 tokens, plus non-punctuation content-token mean).
  - Item 109c Pre-stated reading (Bonferroni over the 3 depths `50/70/85%`):
      * `"Jungian privilege"` ONLY if ALL FOUR hold at a depth under Bonferroni-3 (`p_bonf = min(1, 3*p) < 0.05` /
        Bonferroni-3 CIs > 0):
          (1) 5 predicted pairings are positive at `p_bonf < 0.05`, AND
          (2) `Q_jung7` strictly exceeds `PCA7_setcent` (under paper's Holm-7 test, Bonferroni-3), AND
          (3) `Q_jung7` strictly exceeds `Q_fam7` (under paper's Holm-7 test, Bonferroni-3), AND
          (4) `Q_jung7` strictly exceeds `Q_jobs7` (under paper's Holm-7 test, Bonferroni-3).
      * Otherwise record verbatim: `"no Jungian privilege in <model> either"`.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import sys
import time

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
RIG_DIR = SCRIPT_DIR.parent
JPL_V4 = RIG_DIR / "v4_reasoning_unlock"
REPO_ROOT = SCRIPT_DIR.parents[4]
SYS_ROOT = Path(os.environ.get("SYSTEMONE_ROOT", str(REPO_ROOT.parent)))
V6_DIR = REPO_ROOT / "scripts" / "v6"
REPO_ARCH = REPO_ROOT / "bench" / "archetypes"

for _p in (str(REPO_ARCH), str(REPO_ARCH / "fluent"), str(V6_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import aft_audit245 as A245  # noqa: E402
import arch_rot229 as AR  # noqa: E402
import named_arch235 as NA235  # noqa: E402
import nonjung_roles237 as NJ237  # noqa: E402
import plato_data as PD  # noqa: E402
import real_myth_basis239 as R239  # noqa: E402
import round7_claim_c_seal as R7  # noqa: E402
import valence_ctrl234 as V234  # noqa: E402

PARITY_TARGETS_109A = {
    "Q_jung7_labeled": 0.13803,
    "PCA7_jung_setcent": 0.15729,
    "Q_jobs7_labeled": 0.07300,
}
PARITY_TOL = 0.002

MAPPED_PAIRS_5 = [
    ("Trickster", "01_Animal_Trickster"),
    ("Trickster", "11_Jokes_Tricksters"),
    ("Hero", "02_Supernatural_Adversary"),
    ("Wise_Old_Man", "05_Supernatural_Helpers"),
    ("Shadow", "10_Stupid_Ogre_Devil"),
]

CPAIRS_7 = [
    ("Q_jung7_minus_PCA7_jung_unlabeled", "Q_jung7_labeled", "PCA7_jung_unlabeled", 24851),
    ("Q_jung7_minus_PCA7_jung_setcent", "Q_jung7_labeled", "PCA7_jung_setcent", 24852),
    ("Q_jung7_minus_Q_fam7", "Q_jung7_labeled", "Q_fam7_labeled", 24853),
    ("Q_jung7_minus_Q_jobs7", "Q_jung7_labeled", "Q_jobs7_labeled", 24854),
    ("Q_fam7_minus_Q_jobs7", "Q_fam7_labeled", "Q_jobs7_labeled", 24855),
    ("PCA7_jung_minus_PCA7_jobs", "PCA7_jung_unlabeled", "PCA7_jobs_unlabeled", 24856),
    ("PCA7_fam_minus_PCA7_jobs", "PCA7_fam_unlabeled", "PCA7_jobs_unlabeled", 24857),
]


def _run_claim_c_block(
    Zj: np.ndarray,
    Zn: np.ndarray,
    Zf: np.ndarray,
    Za_480: np.ndarray,
    y_j: np.ndarray,
    sids_j: np.ndarray,
    y_n: np.ndarray,
    sids_n: np.ndarray,
    y_f: np.ndarray,
    sids_f: np.ndarray,
    y_a480: np.ndarray,
    atu_a480: np.ndarray,
    jung_names: list,
    div2i: dict,
    run_10k_jung_shuf: bool = True,
) -> dict:
    """Exact published Sec. 4.8.2 Claim C evaluation on any representation space (C5 or single model)."""
    bases = {
        "Q_jung7_labeled": R239._centroid_basis_k(Zj, y_j, 8, 7),
        "PCA7_jung_unlabeled": A245._pca_basis_k(Zj, 7),
        "PCA7_jung_setcent": A245._setting_centered_pca_basis_k(Zj, sids_j, 7),
        "Q_fam7_labeled": R239._centroid_basis_k(Zf, y_f, 8, 7),
        "PCA7_fam_unlabeled": A245._pca_basis_k(Zf, 7),
        "Q_jobs7_labeled": R239._centroid_basis_k(Zn, y_n, 8, 7),
        "PCA7_jobs_unlabeled": A245._pca_basis_k(Zn, 7),
    }

    v_dir_by_basis = {
        bname: round(float(R239._eval_basis_capture(Q, Za_480, y_a480, 10)["v_dir"]), 5)
        for bname, Q in bases.items()
    }

    # Exact division-stratified whole-ATU-type 2,000-draw bootstrap + Holm-7
    det = {
        cn: R7._fixed_source_div_stratified_pct_and_basic(bases[ka], bases[kb], Za_480, y_a480, atu_a480, 10, 2000, sd)
        for cn, ka, kb, sd in CPAIRS_7
    }
    holm7_pct = R7._holm({k: v.pop("_p_pct_fp") for k, v in det.items()})
    holm7_basic = R7._holm({k: v.pop("_p_basic_fp") for k, v in det.items()})

    # Exact 5 predicted Jung-to-ATU pairings (5,000-draw permutation test)
    U_a = NA235._ovr_dirs(Za_480 - Za_480.mean(0, keepdims=True), y_a480, 10)
    U_j = NA235._ovr_dirs(Zj - Zj.mean(0, keepdims=True), y_j, 8)
    cos_ja = U_j @ U_a.T
    j2i = {a: i for i, a in enumerate(jung_names)}
    vp = [(j2i[ja], div2i[da], ja, da) for ja, da in MAPPED_PAIRS_5]
    pair_cos = {f"{ja}->{da}": round(float(cos_ja[ji, di]), 5) for ji, di, ja, da in vp}
    d_obs = float(np.mean([cos_ja[ji, di] for ji, di, _, _ in vp]))
    rng_d = np.random.default_rng(24865)
    d_null = np.array([
        float(np.mean([cos_ja[pj[ji], pd_[di]] for ji, di, _, _ in vp]))
        for pj, pd_ in ((rng_d.permutation(8), rng_d.permutation(10)) for _ in range(5000))
    ])
    p_5pair = float((int(np.sum(d_null >= d_obs - 1e-12)) + 1) / 5001)

    # 200-base within-setting shuffle null + Holm-3 across Jung/Fam/Jobs
    def _make_shuf_qs(Z_s, y_s, sids_s, seed_s, m=200):
        r_ = np.random.default_rng(seed_s)
        qs = []
        s_grps = [np.where(sids_s == s)[0] for s in sorted(set(int(x) for x in sids_s))]
        for _ in range(m):
            yp = y_s.copy()
            for ix in s_grps:
                yp[ix] = r_.permutation(yp[ix])
            qs.append(R239._centroid_basis_k(Z_s, yp, 8, 7))
        return qs

    shuf_200 = {}
    pmap_3 = {}
    for nm, Z_s, y_s, sids_s, sd_s, Q_o in (
        ("jung", Zj, y_j, sids_j, 24861, bases["Q_jung7_labeled"]),
        ("fam", Zf, y_f, sids_f, 24862, bases["Q_fam7_labeled"]),
        ("jobs", Zn, y_n, sids_n, 24863, bases["Q_jobs7_labeled"]),
    ):
        vo = float(np.mean(np.sum((U_a @ Q_o) ** 2, axis=1)))
        qs = _make_shuf_qs(Z_s, y_s, sids_s, sd_s, 200)
        vn = np.array([float(np.mean(np.sum((U_a @ q) ** 2, axis=1))) for q in qs])
        pv = float((int(np.sum(vn >= vo - 1e-12)) + 1) / (len(qs) + 1))
        shuf_200[nm] = {"v_dir": round(vo, 5), "null_200_mean": round(float(vn.mean()), 5), "p_nominal": round(pv, 5)}
        pmap_3[nm] = pv

    jung_10k_p = None
    if run_10k_jung_shuf:
        vo_j = float(np.mean(np.sum((U_a @ bases["Q_jung7_labeled"]) ** 2, axis=1)))
        rng_10k = np.random.default_rng(24980)
        s_grps_j = [np.where(sids_j == s)[0] for s in sorted(set(int(x) for x in sids_j))]
        ge = 0
        for _ in range(10000):
            yp = y_j.copy()
            for ix in s_grps_j:
                yp[ix] = rng_10k.permutation(yp[ix])
            q = R239._centroid_basis_k(Zj, yp, 8, 7)
            if float(np.mean(np.sum((U_a @ q) ** 2, axis=1))) >= vo_j - 1e-12:
                ge += 1
        jung_10k_p = round(float((ge + 1) / 10001), 5)

    return {
        "v_dir_by_basis": v_dir_by_basis,
        "fixed_source_holm7": {
            "holm7_percentile": holm7_pct,
            "holm7_basic": holm7_basic,
            "contrasts": det,
        },
        "predicted_5_pairings": {
            "mean_cos": round(d_obs, 5),
            "p_perm_upper": round(p_5pair, 5),
            "per_pair_cos": pair_cos,
        },
        "within_setting_shuffle_null": {
            "per_corpus_200": shuf_200,
            "holm3": R7._holm(pmap_3),
            "jung_10k_p": jung_10k_p,
        },
    }


def _check_109c_cell(blk: dict, bonf_m: int = 3) -> dict:
    """Evaluate Item 109c criteria at one depth with Bonferroni-3 over the 3 depths (50/70/85%)."""
    p5 = float(blk["predicted_5_pairings"]["p_perm_upper"])
    m5 = float(blk["predicted_5_pairings"]["mean_cos"])
    cond_pair = bool(m5 > 0.0 and min(1.0, bonf_m * p5) < 0.05)

    h7 = blk["fixed_source_holm7"]["holm7_percentile"]
    ct = blk["fixed_source_holm7"]["contrasts"]

    def _beats(cname: str) -> bool:
        return bool(ct[cname]["obs_diff"] > 0.0 and min(1.0, bonf_m * float(h7[cname])) < 0.05)

    cond_pca = _beats("Q_jung7_minus_PCA7_jung_setcent")
    cond_fam = _beats("Q_jung7_minus_Q_fam7")
    cond_jobs = _beats("Q_jung7_minus_Q_jobs7")
    passes_all = bool(cond_pair and cond_pca and cond_fam and cond_jobs)
    return {
        "bonferroni_m_depths": bonf_m,
        "cond1_5pairs_pos_bonf_lt_005": cond_pair,
        "cond2_Qjung_gt_PCA7setcent_bonf_lt_005": cond_pca,
        "cond3_Qjung_gt_Qfam7_bonf_lt_005": cond_fam,
        "cond4_Qjung_gt_Qjobs7_bonf_lt_005": cond_jobs,
        "passes_109c_jungian_privilege": passes_all,
    }


def _pca_project_256(X_list: list) -> list:
    """Fit PCA-256 jointly on concatenated story sets (neutral/pooled per model) and project each back."""
    X_all = np.concatenate(X_list, axis=0).astype(np.float64)
    mu = X_all.mean(axis=0, keepdims=True)
    Xc = X_all - mu
    _, _, Vt = np.linalg.svd(Xc, full_matrices=False)
    V = Vt[: min(256, Vt.shape[0])].T
    return [(X.astype(np.float64) - mu) @ V for X in X_list]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", required=True, choices=("parity-gate-109a", "eval-models-109b"))
    ap.add_argument("--folk-dir", type=Path, default=SYS_ROOT / "datasets/folklore_local_data")
    ap.add_argument("--plato-dir", type=Path, default=SYS_ROOT / "bench/archetypes/fluent/plato")
    ap.add_argument("--states-dir", type=Path, default=None, help="Directory with extracted 109b model NPZs")
    ap.add_argument("--out-json", type=Path, default=JPL_V4 / "exploratory_item109_claim_c_recheck_report.json")
    args = ap.parse_args()
    t0 = time.time()

    aft_rows = json.loads((args.folk_dir / "aft_real_myths_500.json").read_text(encoding="utf-8"))
    manifest = json.loads((REPO_ARCH / "selfshape/aft_clean248_manifest.json").read_text(encoding="utf-8"))
    jung_rows = NA235.load_named_arch_data()
    fam_rows = json.loads((REPO_ARCH / "selfshape/family_roles239_data.json").read_text(encoding="utf-8"))
    jobs_rows = NJ237.load_nonjung_data()

    div_names = list(R239.ATU_DIVS)
    div2i = {d: i for i, d in enumerate(div_names)}
    y_a = np.array([div2i[r["division"]] for r in aft_rows], dtype=int)
    atu_a = np.array([str(r["atu_id"]) for r in aft_rows])
    keep480 = np.array([bool(m["included"]) for m in manifest], dtype=bool)
    assert int(keep480.sum()) == 480

    jung_names = list(NA235.ARCHETYPES)
    y_j = np.array([jung_names.index(r["archetype"]) for r in jung_rows], dtype=int)
    sids_j = np.array([int(r["setting_id"]) for r in jung_rows], dtype=int)
    y_n = np.array([NJ237.ROLES.index(r["role"]) for r in jobs_rows], dtype=int)
    sids_n = np.array([int(r["setting_id"]) for r in jobs_rows], dtype=int)
    y_f = np.array([R239.FAM_ROLES.index(r["role"]) for r in fam_rows], dtype=int)
    sids_f = np.array([int(r["setting_id"]) for r in fam_rows], dtype=int)

    # Always run / verify Item 109a parity gate on published neutral C5 FIRST!
    c5_keys, all_keys = list(PD.CONSENSUS_KEYS), list(PD.ALL_KEYS)
    orig_plato = AR.PLATO
    AR.PLATO = args.plato_dir
    try:
        rot_m = AR.fit_neutral_or_full_rotations(pool="story", neutral_only=True, d_plato=256)
    finally:
        AR.PLATO = orig_plato
    pairs_arch = AR.load_arch_pairs()
    house_idx = [i for i, p in enumerate(pairs_arch) if p["cat"] in AR.HOUSE_CATS]
    house_cats = np.array([pairs_arch[i]["cat"] for i in house_idx])

    Zj, Zn, Zf, Za, uh_all, us_all, uo_all = {}, {}, {}, {}, {}, {}, {}
    for k in all_keys:
        Zj[k] = NA235._map_stories(AR._load_npz_dict(args.plato_dir / f"arch235_{k}.npz")["mean"], rot_m, k, frame="to_c5")
        Zn[k] = NA235._map_stories(AR._load_npz_dict(args.plato_dir / f"nj237_{k}.npz")["mean"], rot_m, k, frame="to_c5")
        Zf[k] = NA235._map_stories(AR._load_npz_dict(args.plato_dir / f"fam239_{k}.npz")["mean"], rot_m, k, frame="to_c5")
        Za[k] = NA235._map_stories(AR._load_npz_dict(args.plato_dir / f"aft239_{k}.npz")["mean"], rot_m, k, frame="to_c5")
        a_d = AR._load_npz_dict(args.plato_dir / f"arch229_{k}.npz")
        v_d = AR._load_npz_dict(args.plato_dir / f"val234_{k}.npz")
        _, _, Dh = AR.map_diffs(a_d["done_mean"][house_idx], a_d["neg_mean"][house_idx], rot_m, k, frame="to_c5")
        _, _, Dv = AR.map_diffs(v_d["pos_mean"], v_d["neg_mean"], rot_m, k, frame="to_c5")
        groups = v_d["groups"]
        uh_all[k] = AR.house_dir(Dh, house_cats)
        us_all[k] = AR.unit(Dv[groups == "sentiment_gen"].mean(0))
        uo_all[k] = AR.unit(Dv[groups == "outcome_valence"].mean(0))

    Q3_c5 = V234._orthonormal_basis([
        AR.unit(np.mean([us_all[k] for k in c5_keys], 0)),
        AR.unit(np.mean([uo_all[k] for k in c5_keys], 0)),
        AR.unit(np.mean([uh_all[k] for k in c5_keys], 0)),
    ])
    Zj_c5 = V234._project_out_rows(np.mean([Zj[k] for k in c5_keys], 0), Q3_c5)
    Zn_c5 = V234._project_out_rows(np.mean([Zn[k] for k in c5_keys], 0), Q3_c5)
    Zf_c5 = V234._project_out_rows(np.mean([Zf[k] for k in c5_keys], 0), Q3_c5)
    Za_c5_480 = V234._project_out_rows(np.mean([Za[k] for k in c5_keys], 0), Q3_c5)[keep480]

    c5_res = _run_claim_c_block(
        Zj_c5, Zn_c5, Zf_c5, Za_c5_480,
        y_j, sids_j, y_n, sids_n, y_f, sids_f, y_a[keep480], atu_a[keep480],
        jung_names, div2i, run_10k_jung_shuf=True,
    )
    parity_checks = {}
    all_parity_ok = True
    for bk, expected in PARITY_TARGETS_109A.items():
        got = float(c5_res["v_dir_by_basis"][bk])
        diff = abs(got - expected)
        ok = bool(diff <= PARITY_TOL)
        all_parity_ok &= ok
        parity_checks[bk] = {"expected": expected, "observed": got, "abs_diff": round(diff, 6), "passed": ok}
    print(f"[ITEM109a:PARITY_GATE] passed={all_parity_ok} | {json.dumps(parity_checks)}", flush=True)
    assert all_parity_ok, f"Item 109a PARITY GATE FAILED: {parity_checks}"

    models_109b = {}
    verdicts_109c = {}
    if args.phase == "eval-models-109b":
        assert args.states_dir is not None and args.states_dir.exists(), "Missing --states-dir for 109b"
        val_items = V234._all_items()
        val_groups = np.array([it[0] for it in val_items])
        for mname in ("gemma4_31b", "qwen38_27b"):
            npz_p = args.states_dir / f"item109b_states_{mname}.npz"
            assert npz_p.exists(), f"Missing extracted states for {mname}: {npz_p}"
            dm = np.load(npz_p)
            m_out = {}
            any_priv_perp_q3 = False
            any_priv_raw = False
            for pool_mode in ("clause_end", "content_mean", "mean_excl_tok0"):
                if f"jung__d50__{pool_mode}" not in dm.files:
                    continue
                m_out[pool_mode] = {}
                for q3_mode in ("perp_Q3", "no_Q3_raw"):
                    has_nuis = (f"arch229_done__d50__{pool_mode}" in dm.files and f"val234_pos__d50__{pool_mode}" in dm.files)
                    if q3_mode == "perp_Q3" and not has_nuis:
                        continue
                    m_out[pool_mode][q3_mode] = {}
                    for width_mode in ("full_width", "top_256"):
                        m_out[pool_mode][q3_mode][width_mode] = {}
                        for dep in (50, 70, 85):
                            dk = f"d{dep}"
                            Xj = dm[f"jung__{dk}__{pool_mode}"].astype(np.float64)
                            Xn = dm[f"jobs__{dk}__{pool_mode}"].astype(np.float64)
                            Xf = dm[f"fam__{dk}__{pool_mode}"].astype(np.float64)
                            Xa = dm[f"aft480__{dk}__{pool_mode}"].astype(np.float64)
                            if q3_mode == "perp_Q3":
                                Ad = dm[f"arch229_done__{dk}__{pool_mode}"].astype(np.float64)
                                An = dm[f"arch229_neg__{dk}__{pool_mode}"].astype(np.float64)
                                Vp = dm[f"val234_pos__{dk}__{pool_mode}"].astype(np.float64)
                                Vn = dm[f"val234_neg__{dk}__{pool_mode}"].astype(np.float64)
                                if width_mode == "top_256":
                                    # Fit top-256 PCA on the 4 story corpora, project stories AND nuisance pairs into same 256-dim frame
                                    X_all = np.concatenate([Xj, Xn, Xf, Xa], axis=0)
                                    mu = X_all.mean(axis=0, keepdims=True)
                                    _, _, Vt = np.linalg.svd(X_all - mu, full_matrices=False)
                                    V = Vt[: min(256, Vt.shape[0])].T
                                    Xj, Xn, Xf, Xa = [(X - mu) @ V for X in (Xj, Xn, Xf, Xa)]
                                    Ad, An, Vp, Vn = [(X - mu) @ V for X in (Ad, An, Vp, Vn)]
                                Dh = Ad[house_idx] - An[house_idx]
                                Dv = Vp - Vn
                                uh = AR.house_dir(Dh, house_cats)
                                us = AR.unit(Dv[val_groups == "sentiment_gen"].mean(0))
                                uo = AR.unit(Dv[val_groups == "outcome_valence"].mean(0))
                                Q3_m = V234._orthonormal_basis([us, uo, uh])
                                Xj = V234._project_out_rows(Xj, Q3_m)
                                Xn = V234._project_out_rows(Xn, Q3_m)
                                Xf = V234._project_out_rows(Xf, Q3_m)
                                Xa = V234._project_out_rows(Xa, Q3_m)
                            elif width_mode == "top_256":
                                Xj, Xn, Xf, Xa = _pca_project_256([Xj, Xn, Xf, Xa])
                            blk = _run_claim_c_block(
                                Xj, Xn, Xf, Xa,
                                y_j, sids_j, y_n, sids_n, y_f, sids_f, y_a[keep480], atu_a[keep480],
                                jung_names, div2i, run_10k_jung_shuf=False,
                            )
                            chk = _check_109c_cell(blk, bonf_m=3)
                            blk["check_109c"] = chk
                            if chk["passes_109c_jungian_privilege"]:
                                if q3_mode == "perp_Q3":
                                    any_priv_perp_q3 = True
                                else:
                                    any_priv_raw = True
                            m_out[pool_mode][q3_mode][width_mode][dk] = blk
                            print(
                                f"  [109b {mname:10s} {pool_mode:14s} {q3_mode:9s} {width_mode:10s} {dk}] "
                                f"Qj={blk['v_dir_by_basis']['Q_jung7_labeled']:.5f} "
                                f"PCAsc={blk['v_dir_by_basis']['PCA7_jung_setcent']:.5f} "
                                f"Qfam={blk['v_dir_by_basis']['Q_fam7_labeled']:.5f} "
                                f"Qjob={blk['v_dir_by_basis']['Q_jobs7_labeled']:.5f} "
                                f"5pair={blk['predicted_5_pairings']['mean_cos']:+.4f}(p={blk['predicted_5_pairings']['p_perm_upper']:.4f}) "
                                f"priv={chk['passes_109c_jungian_privilege']}",
                                flush=True,
                            )
            models_109b[mname] = m_out
            verdicts_109c[mname] = {
                "primary_perp_Q3": "Jungian privilege" if any_priv_perp_q3 else f"no Jungian privilege in {mname} either",
                "sensitivity_no_Q3_raw": "Jungian privilege" if any_priv_raw else f"no Jungian privilege in {mname} either",
            }

    findings_dynamic = [
        (
            f"Item 109a Parity Gate PASSED on published neutral C5 (n=480 ATU): "
            f"Q_jung7 = {parity_checks['Q_jung7_labeled']['observed']:.5f} (ref 0.13803, diff {parity_checks['Q_jung7_labeled']['abs_diff']:.5f}), "
            f"PCA7_setcent = {parity_checks['PCA7_jung_setcent']['observed']:.5f} (ref 0.15729, diff {parity_checks['PCA7_jung_setcent']['abs_diff']:.5f}), "
            f"Q_jobs7 = {parity_checks['Q_jobs7_labeled']['observed']:.5f} (ref 0.07300, diff {parity_checks['Q_jobs7_labeled']['abs_diff']:.5f}); "
            f"5 predicted Jung->ATU pairings mean cos = {c5_res['predicted_5_pairings']['mean_cos']:+.5f} (p={c5_res['predicted_5_pairings']['p_perm_upper']:.5f})."
        )
    ]
    for mname, vobj in verdicts_109c.items():
        findings_dynamic.append(
            f'Item 109b/109c {mname} verdict (exact published perp_Q3 pipeline): "{vobj["primary_perp_Q3"]}" '
            f'(no_Q3_raw sensitivity: "{vobj["sensitivity_no_Q3_raw"]}").'
        )

    report = {
        "status": "PARITY_GATE_109A_PASSED_PENDING_109B" if args.phase == "parity-gate-109a" else "COMPLETE",
        "exploratory_only": True,
        "phase": args.phase,
        "item": "Item 109 — Sec. 4.8.2 (Claim C) Recheck (109a Published C5 Parity Gate + 109b-109c gemma4_31b & qwen38_27b Alone)",
        "zero_folktale_text_stored": True,
        "parity_gate_109a": {
            "passed": all_parity_ok,
            "tolerance": PARITY_TOL,
            "checks": parity_checks,
            "published_neutral_c5_full": c5_res,
        },
        "models_109b": models_109b,
        "verdicts_109c": verdicts_109c,
        "findings_dynamic_item99": findings_dynamic,
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "elapsed_sec": round(time.time() - t0, 2),
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"[ITEM109 DONE] phase={args.phase} saved -> {args.out_json} in {report['elapsed_sec']}s", flush=True)


if __name__ == "__main__":
    main()
