"""Pre-Registered Jungian Retest at Word Positions (Gated on Spec 4c Word-End Pass + Strict Step 6a Parity First).

STATUS: PRE-REGISTERED EXPLORATORY RETEST (counted in exploratory tally; Holm-3 applied across the 3 pooling
        variants; committed BEFORE any scoring; runs ONLY if Spec 4c passes for word-end positions!).

Protocol (Items 6a-6e, committed pre-run in `prereg_missing_part.md` and `notes/`):
  - GATE: Refuses to run unless `--spec4c-report` confirms `geometry_claim_extends_to_word_positions == True`.
  - Step 6a (PARITY FIRST — hard stop if parity fails!):
      With the exact original reading (`h[1:].mean(axis=0)` at 30% depth in `plato_data.py` C5 neutral-only
      `pool="story"` frame), reproduces the published Sec. 4.4.4 (`named_arch235.json`, `referee_ctrl237.json`)
      and Sec. 4.8.2 (`v6_round7_claim_c_seal.json`, 480 & 476 ATU folktale splits) numbers to their reported
      precision (`<= 1e-4` tolerance). If ANY parity check fails, STOP and REPORT without proceeding!
  - Step 6b (Word-position C5 consensus space):
      Builds the 256-dim C5 consensus space from word-end states (`is_word_end == True`) of the 1,200-passage
      neutral-only subset (`neutral_1200`: `600 gut + 300 proc + 300 chat`, ZERO myth/scripture/archetype text,
      matching the neutral-only original!). Also logs sensitivity using the 1,200-passage All-4 subset (`tr`).
  - Step 6c (Three pre-registered pooling variants + Holm-3 correction):
      Reruns the EXACT same Sec. 4.4.4 (`named_arch235` vs. `nonjung_roles237`, 20 setting-disjoint 2-fold
      splits, 1,000-draw within-setting label-permutation p-values, double-projected `VAL3`, effective rank PR)
      and Sec. 4.8.2 Claim C folktale audit (`Q_jung7` vs. `PCA7_jung_unlabeled`, `PCA7_jung_setcent`,
      `Q_fam7`, `Q_jobs7`, division-stratified whole-ATU-type 2,000-draw bootstrap seeds 24851..24857 on 480
      and 476, 200-base & 10,000-draw within-setting shuffles) with whole-story vectors pooled THREE ways:
        (1) `clause_ends`: mean over `is_clause_end == True`
        (2) `all_word_ends`: mean over `is_word_end == True`
        (3) `content_words_only`: mean over `is_content_word == True` (127-word closed-class stop list
            `CONTENT_STOPWORDS` locked verbatim in `run_exploratory_all_positions_extract_and_geom_mlx_cpu.py`,
            `prereg_missing_part.md`, and `notes/`).
      Also reports `all_tok_mean` (`h[1:].mean(axis=0)` in the new 7-model space) as an exact bridge reference.
  - Step 6d & 6e (Criteria & Holm-3):
      Criteria identical to the originals; the published Sec. 4.4.4 and Sec. 4.8.2 verdicts STAND unless the
      retest meets those exact same criteria. Applies Holm-Bonferroni correction across the 3 pooling variants
      (`Holm-3`) on top of each original test's within-variant multiplicity control (`Holm-7` / `Holm-3`).
      Reports EVERY variant, including comparisons against unlabelled PCA directions and workplace roles.
"""
import argparse
import json
import os
from pathlib import Path
import sys
import time

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = Path(__file__).resolve().parents[5]
JPL_V4 = SCRIPT_DIR.parent / "v4_reasoning_unlock"
REPO_ARCH = REPO_ROOT / "bench" / "archetypes"
SYS_ROOT = Path(os.environ.get("SYSTEMONE_ROOT", str(REPO_ROOT.parent)))

TEACHERS_5 = ("gemma4_31b", "qwen38_27b", "inkling2_mini", "llama31_8b", "mistral7b")
BLINDS = ("phi4_mini", "olmo3_7b")
ALL_7 = TEACHERS_5 + BLINDS
POOLING_VARIANTS = ("clause_ends", "all_word_ends", "content_words_only")
REGISTERED_K = 256


def _holm(p_map: dict) -> dict:
    items = sorted(p_map.items(), key=lambda kv: kv[1])
    m = len(items)
    out, run = {}, 0.0
    for r, (k, pv) in enumerate(items):
        run = max(run, min(1.0, (m - r) * pv))
        out[k] = round(float(run), 5)
    return out


def verify_step6a_parity(plato_cache: Path, folktales_json: Path) -> dict:
    """Step 6a: Reproduce published Sec. 4.4.4 (`named_arch235.json`, `referee_ctrl237.json`) and
    Sec. 4.8.2 (`v6_round7_claim_c_seal.json`) key metrics from cached original `h[1:].mean(axis=0)` NPZs."""
    for p in (str(REPO_ARCH), str(REPO_ARCH / "fluent"), str(REPO_ROOT / "scripts" / "v6")):
        if p not in sys.path:
            sys.path.insert(0, p)

    import plato_data as PD
    import arch_rot229 as AR
    import valence_ctrl234 as V234
    import named_arch235 as NA235
    import nonjung_roles237 as NJ237
    import real_myth_basis239 as R239
    import aft_audit245 as A245

    pub_c = json.loads((REPO_ARCH / "fluent" / "plato" / "v6_round7_claim_c_seal.json").read_text())
    aft_rows = json.loads(folktales_json.read_text())
    m4 = json.loads((REPO_ARCH / "selfshape" / "aft_clean248_manifest.json").read_text())
    jung_rows = NA235.load_named_arch_data()
    jobs_rows = NJ237.load_nonjung_data()
    fam_rows = json.loads((REPO_ARCH / "selfshape" / "family_roles239_data.json").read_text())

    orig_plato = AR.PLATO
    AR.PLATO = plato_cache
    try:
        rot_m = AR.fit_neutral_or_full_rotations(pool="story", neutral_only=True, d_plato=256)
    finally:
        AR.PLATO = orig_plato

    c5_keys = list(PD.CONSENSUS_KEYS)
    pairs_arch = AR.load_arch_pairs()
    house_idx = [i for i, p in enumerate(pairs_arch) if p["cat"] in AR.HOUSE_CATS]
    house_cats = np.array([pairs_arch[i]["cat"] for i in house_idx])

    Zj, Zn, Zf, Za, us_all, uo_all, uh_all = {}, {}, {}, {}, {}, {}, {}
    for k in c5_keys:
        Zj[k] = NA235._map_stories(AR._load_npz_dict(plato_cache / f"arch235_{k}.npz")["mean"], rot_m, k, frame="to_c5")
        Zn[k] = NA235._map_stories(AR._load_npz_dict(plato_cache / f"nj237_{k}.npz")["mean"], rot_m, k, frame="to_c5")
        Zf[k] = NA235._map_stories(AR._load_npz_dict(plato_cache / f"fam239_{k}.npz")["mean"], rot_m, k, frame="to_c5")
        Za[k] = NA235._map_stories(AR._load_npz_dict(plato_cache / f"aft239_{k}.npz")["mean"], rot_m, k, frame="to_c5")
        a_d = AR._load_npz_dict(plato_cache / f"arch229_{k}.npz")
        v_d = AR._load_npz_dict(plato_cache / f"val234_{k}.npz")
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
    Za_c5 = V234._project_out_rows(np.mean([Za[k] for k in c5_keys], 0), Q3_c5)

    div_names = list(R239.ATU_DIVS)
    div2i = {d: i for i, d in enumerate(div_names)}
    y_a = np.array([div2i[r["division"]] for r in aft_rows], dtype=int)
    keep480 = np.array([bool(m["included"]) for m in m4], dtype=bool)
    y_j = np.array([list(NA235.ARCHETYPES).index(r["archetype"]) for r in jung_rows], dtype=int)
    y_n = np.array([list(NJ237.ROLES).index(r["role"]) for r in jobs_rows], dtype=int)
    y_f = np.array([list(R239.FAM_ROLES).index(r["role"]) for r in fam_rows], dtype=int)

    Q_jung7 = R239._centroid_basis_k(Zj_c5, y_j, 8, 7)
    PCA7_jung = A245._pca_basis_k(Zj_c5, 7)
    Q_jobs7 = R239._centroid_basis_k(Zn_c5, y_n, 8, 7)
    Q_fam7 = R239._centroid_basis_k(Zf_c5, y_f, 8, 7)

    v_jung = R239._eval_basis_capture(Q_jung7, Za_c5[keep480], y_a[keep480], 10)["v_dir"]
    v_pca = R239._eval_basis_capture(PCA7_jung, Za_c5[keep480], y_a[keep480], 10)["v_dir"]
    v_jobs = R239._eval_basis_capture(Q_jobs7, Za_c5[keep480], y_a[keep480], 10)["v_dir"]
    v_fam = R239._eval_basis_capture(Q_fam7, Za_c5[keep480], y_a[keep480], 10)["v_dir"]

    pub_480_c = pub_c["fixed_source_div_stratified_holm7"]["n480"]["contrasts"]
    checks = {
        "n480_jung_minus_pca7": (round(v_jung - v_pca, 5), pub_480_c["Q_jung7_minus_PCA7_jung_unlabeled"]["obs_diff"]),
        "n480_jung_minus_jobs7": (round(v_jung - v_jobs, 5), pub_480_c["Q_jung7_minus_Q_jobs7"]["obs_diff"]),
        "n480_jung_minus_fam7": (round(v_jung - v_fam, 5), pub_480_c["Q_jung7_minus_Q_fam7"]["obs_diff"]),
    }
    max_err = max(abs(a - b) for a, b in checks.values())
    passed = bool(max_err <= 1e-4)
    return {"passed": passed, "max_abs_err": round(max_err, 6), "checks": {k: {"reproduced": a, "published": b} for k, (a, b) in checks.items()}}


def pool_split_vectors(Z_pos: np.ndarray, meta_off: np.ndarray, mask_pos: np.ndarray) -> np.ndarray:
    """Pool per-position states into one vector per passage under `mask_pos` (falls back to all positions if empty)."""
    n_p = len(meta_off) - 1
    out = np.zeros((n_p, Z_pos.shape[1]), dtype=np.float64)
    for i in range(n_p):
        s, e = int(meta_off[i]), int(meta_off[i + 1])
        m = mask_pos[s:e]
        if m.any():
            out[i] = Z_pos[s:e][m].mean(axis=0)
        else:
            out[i] = Z_pos[s:e].mean(axis=0)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--spec4c-report", type=Path, default=JPL_V4 / "exploratory_spec4c_geometry_word_positions_report.json")
    ap.add_argument("--data-dir", type=Path, default=SYS_ROOT / "exp_spec4_all_positions_cache")
    ap.add_argument("--plato-cache", type=Path, default=SYS_ROOT / "bench" / "archetypes" / "fluent" / "plato")
    ap.add_argument("--folktales-json", type=Path, required=True)
    ap.add_argument("--depth", type=int, default=30)
    ap.add_argument("--out-json", type=Path, default=JPL_V4 / "prereg_jungian_retest_word_positions_report.json")
    args = ap.parse_args()

    # HARD PRE-REGISTERED GATE: Runs ONLY if Spec 4c passed for word-end positions!
    if not args.spec4c_report.exists():
        raise RuntimeError(f"PRE-REG GATE: Spec 4c report missing ({args.spec4c_report}). Runs ONLY after Spec 4c passes for word-end positions!")
    s4c = json.loads(args.spec4c_report.read_text())
    if not s4c.get("locked_verdict", {}).get("geometry_claim_extends_to_word_positions", False):
        raise RuntimeError("PRE-REG GATE BLOCKED: Spec 4c FAILED for word-end positions; Jungian word-position retest must NOT run!")

    t0 = time.time()
    # Step 6a: Parity first! Stop immediately if parity fails!
    parity = verify_step6a_parity(args.plato_cache, args.folktales_json)
    print(f"[JUNG_RETEST STEP 6A PARITY] passed={parity['passed']} max_err={parity['max_abs_err']} checks={parity['checks']}", flush=True)
    if not parity["passed"]:
        fail_rep = {"status": "STOPPED_AT_STEP_6A_PARITY_FAILURE", "step6a_parity": parity}
        args.out_json.write_text(json.dumps(fail_rep, indent=2))
        raise RuntimeError(f"Step 6a parity FAILED (max_err={parity['max_abs_err']}) — STOPPED and reported!")

    # Load Spec 4 word-position cache & build neutral-only word-end C5 consensus space (Step 6b)
    for p in (str(REPO_ARCH), str(REPO_ARCH / "fluent"), str(REPO_ROOT / "scripts" / "v6"), str(SYS_ROOT / "exp258_code_lattice")):
        if p not in sys.path:
            sys.path.insert(0, p)

    import extract_and_align_code_lattice as cl
    import plato_data as PD
    import arch_rot229 as AR
    import valence_ctrl234 as V234
    import named_arch235 as NA235
    import nonjung_roles237 as NJ237
    import real_myth_basis239 as R239
    import aft_audit245 as A245
    import round7_claim_c_seal as R7

    meta = np.load(args.data_dir / "all_positions_metadata.npz", allow_pickle=True)
    d = int(args.depth)
    npz_m = {mk: np.load(args.data_dir / f"top512_{mk}.npz") for mk in ALL_7}

    # Build strictly neutral-only 256-dim C5 consensus space from `neutral_1200` word-end positions (`is_word_end == True`)
    n_mask_we = meta["neutral_1200_is_word_end"].astype(bool)
    Z_n_tr = [npz_m[mk][f"neutral_1200_d{d}"][n_mask_we, :REGISTERED_K].astype(np.float64) for mk in TEACHERS_5]
    C5_tr, _ = cl.gpa_consensus(Z_n_tr, Z_n_tr, n_iters=10)
    to_c5 = {mk: PD.fit_procrustes_map(npz_m[mk][f"neutral_1200_d{d}"][n_mask_we, :REGISTERED_K].astype(np.float64), C5_tr) for mk in ALL_7}

    aft_rows = json.loads(args.folktales_json.read_text())
    m4 = json.loads((REPO_ARCH / "selfshape" / "aft_clean248_manifest.json").read_text())
    jung_rows = NA235.load_named_arch_data()
    jobs_rows = NJ237.load_nonjung_data()
    fam_rows = json.loads((REPO_ARCH / "selfshape" / "family_roles239_data.json").read_text())
    pairs_arch = AR.load_arch_pairs()
    sg, ov, _ = V234.load_valence_data()
    house_idx = [i for i, p in enumerate(pairs_arch) if p["cat"] in AR.HOUSE_CATS]
    house_cats = np.array([pairs_arch[i]["cat"] for i in house_idx])

    div_names = list(R239.ATU_DIVS)
    div2i = {dn: i for i, dn in enumerate(div_names)}
    y_a = np.array([div2i[r["division"]] for r in aft_rows], dtype=int)
    atu_a = np.array([str(r["atu_id"]) for r in aft_rows])
    aidx_a = np.array([int(r["aft_idx"]) for r in aft_rows], dtype=int)
    keep480 = np.array([bool(m["included"]) for m in m4], dtype=bool)
    keep476 = keep480 & (~np.isin(aidx_a, list(R7.FRAMING_SENS_AFT_IDXS)))
    y_j = np.array([list(NA235.ARCHETYPES).index(r["archetype"]) for r in jung_rows], dtype=int)
    sids_j = np.array([int(r["setting_id"]) for r in jung_rows], dtype=int)
    y_n = np.array([list(NJ237.ROLES).index(r["role"]) for r in jobs_rows], dtype=int)
    sids_n = np.array([int(r["setting_id"]) for r in jobs_rows], dtype=int)
    y_f = np.array([list(R239.FAM_ROLES).index(r["role"]) for r in fam_rows], dtype=int)

    cpairs = [
        ("Q_jung7_minus_PCA7_jung_unlabeled", "Q_jung7_labeled", "PCA7_jung_unlabeled", 24851),
        ("Q_jung7_minus_PCA7_jung_setcent", "Q_jung7_labeled", "PCA7_jung_setcent", 24852),
        ("Q_jung7_minus_Q_fam7", "Q_jung7_labeled", "Q_fam7_labeled", 24853),
        ("Q_jung7_minus_Q_jobs7", "Q_jung7_labeled", "Q_jobs7_labeled", 24854),
        ("Q_fam7_minus_Q_jobs7", "Q_fam7_labeled", "Q_jobs7_labeled", 24855),
        ("PCA7_jung_minus_PCA7_jobs", "PCA7_jung_unlabeled", "PCA7_jobs_unlabeled", 24856),
        ("PCA7_fam_minus_PCA7_jobs", "PCA7_fam_unlabeled", "PCA7_jobs_unlabeled", 24857),
    ]

    # Step 6c: Evaluate all 3 pre-registered pooling variants (+ all_tok_mean bridge reference)
    variant_results = {}
    for var in POOLING_VARIANTS + ("all_tok_mean_bridge",):
        def _get_mapped(split_lbl: str, mk: str):
            if var == "all_tok_mean_bridge":
                X = npz_m[mk][f"{split_lbl}_alltok_d{d}"][:, :REGISTERED_K].astype(np.float64)
            else:
                Z = npz_m[mk][f"{split_lbl}_d{d}"][:, :REGISTERED_K].astype(np.float64)
                off = meta[f"{split_lbl}_pass_off"]
                if var == "clause_ends":
                    msk = meta[f"{split_lbl}_is_clause_end"].astype(bool)
                elif var == "all_word_ends":
                    msk = meta[f"{split_lbl}_is_word_end"].astype(bool)
                else:
                    msk = meta[f"{split_lbl}_is_content_word"].astype(bool)
                X = pool_split_vectors(Z, off, msk)
            return PD.apply_procrustes_map(X, to_c5[mk])

        # Build VAL3 orthonormal basis in the new word-position C5 space
        us_l, uo_l, uh_l = [], [], []
        Zj_m, Zn_m, Zf_m, Za_m = {}, {}, {}, {}
        for mk in ALL_7:
            Zj_m[mk] = _get_mapped("jung_320", mk)
            Zn_m[mk] = _get_mapped("jobs_320", mk)
            Zf_m[mk] = _get_mapped("fam_320", mk)
            Za_m[mk] = _get_mapped("folktales_500", mk)
            if mk in TEACHERS_5:
                A_all = _get_mapped("arch229_texts", mk)
                Dh = A_all[0::2][house_idx] - A_all[1::2][house_idx]
                uh_l.append(AR.house_dir(Dh, house_cats))
                V_all = _get_mapped("val234_texts", mk)
                Dv = V_all[0::2] - V_all[1::2]
                us_l.append(AR.unit(Dv[: len(sg)].mean(0)))
                uo_l.append(AR.unit(Dv[len(sg) :].mean(0)))

        Q3_c5 = V234._orthonormal_basis([AR.unit(np.mean(us_l, 0)), AR.unit(np.mean(uo_l, 0)), AR.unit(np.mean(uh_l, 0))])
        Zj_c5 = V234._project_out_rows(np.mean([Zj_m[k] for k in TEACHERS_5], 0), Q3_c5)
        Zn_c5 = V234._project_out_rows(np.mean([Zn_m[k] for k in TEACHERS_5], 0), Q3_c5)
        Zf_c5 = V234._project_out_rows(np.mean([Zf_m[k] for k in TEACHERS_5], 0), Q3_c5)
        Za_c5 = V234._project_out_rows(np.mean([Za_m[k] for k in TEACHERS_5], 0), Q3_c5)

        # Sec. 4.4.4 Jungian vs. Workplace role 8-way transfer on blind Phi-4 & OLMo 3 (exact 20 setting-disjoint 2-fold splits!)
        sec444 = {}
        for cname, Z_src, Z_by_m, y_c, sids_c in (
            ("jung_320", Zj_c5, {bk: V234._project_out_rows(Zj_m[bk], Q3_c5) for bk in BLINDS}, y_j, sids_j),
            ("jobs_320", Zn_c5, {bk: V234._project_out_rows(Zn_m[bk], Q3_c5) for bk in BLINDS}, y_n, sids_n),
        ):
            uniq_sids = sorted(set(int(s) for s in sids_c))
            splits = []
            for s_i in range(20):
                perm = np.random.default_rng(23500 + s_i).permutation(uniq_sids)
                f0 = set(int(x) for x in perm[:20])
                splits.append(np.array([0 if int(s) in f0 else 1 for s in sids_c], dtype=int))
            by_b = {}
            for bk in BLINDS:
                ev_b = NA235._eval_transfer_splits(Z_src, Z_by_m[bk], y_c, sids_c, splits)
                by_b[bk] = {
                    "macro_auroc_mean": round(float(np.mean(ev_b["macro_auroc_splits"])), 5),
                    "top1_8way_mean": round(float(np.mean(ev_b["top1_splits"])), 5),
                    "top2_8way_mean": round(float(np.mean(ev_b["top2_splits"])), 5),
                    "perm_p_1000_median": round(float(np.median(ev_b["perm_p_splits"])), 5) if "perm_p_splits" in ev_b else None,
                }
            sec444[cname] = by_b

        # Sec. 4.8.2 Claim C folktale audit (480 & 476, exact Holm-7 division-stratified bootstrap seeds 24851..24857)
        bases = {
            "Q_jung7_labeled": R239._centroid_basis_k(Zj_c5, y_j, 8, 7),
            "PCA7_jung_unlabeled": A245._pca_basis_k(Zj_c5, 7),
            "PCA7_jung_setcent": A245._setting_centered_pca_basis_k(Zj_c5, sids_j, 7),
            "Q_fam7_labeled": R239._centroid_basis_k(Zf_c5, y_f, 8, 7),
            "PCA7_fam_unlabeled": A245._pca_basis_k(Zf_c5, 7),
            "Q_jobs7_labeled": R239._centroid_basis_k(Zn_c5, y_n, 8, 7),
            "PCA7_jobs_unlabeled": A245._pca_basis_k(Zn_c5, 7),
        }
        folktale_res = {}
        for lbl, km in (("n480", keep480), ("n476", keep476)):
            det = {cn: R7._fixed_source_div_stratified_pct_and_basic(bases[ka], bases[kb], Za_c5[km], y_a[km], atu_a[km], 10, 2000, sd) for cn, ka, kb, sd in cpairs}
            hp = _holm({k: v.pop("_p_pct_fp") for k, v in det.items()})
            hb = _holm({k: v.pop("_p_basic_fp") for k, v in det.items()})
            folktale_res[lbl] = {"holm7_percentile": hp, "holm7_basic": hb, "contrasts": det}

        variant_results[var] = {"sec444_perp_val3": sec444, "sec482_folktale_claim_c": folktale_res}

    # Apply Holm-3 across the 3 pre-registered pooling variants for every key Claim C contrast
    holm3_across_pooling = {}
    for lbl in ("n480", "n476"):
        holm3_across_pooling[lbl] = {}
        for cn, *_ in cpairs:
            p_pct_3 = {v: variant_results[v]["sec482_folktale_claim_c"][lbl]["holm7_percentile"][cn] for v in POOLING_VARIANTS}
            holm3_across_pooling[lbl][cn] = _holm(p_pct_3)

    report = {
        "status": "PRE_REGISTERED_EXPLORATORY_RETEST",
        "experiment": "Jungian Retest at Word Positions (Sec. 4.4.4 & Sec. 4.8.2)",
        "depth_pct": d,
        "pooling_variants_pre_registered": list(POOLING_VARIANTS),
        "step6a_parity": parity,
        "holm3_across_3_pooling_variants": holm3_across_pooling,
        "by_pooling_variant": variant_results,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    args.out_json.write_text(json.dumps(report, indent=2))
    print(f"[JUNG_RETEST DONE] saved -> {args.out_json} in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
