#!/usr/bin/env python3
"""
Exploratory Item 116 Supplements (Author Reorientation Direction Section A, 2026-11-30 22:35 PT) —
CPU Scoring on Existing Wave B1/B2 BF16 `sec41_states_*.npz` Files.

STATUS: EXPLORATORY / DESCRIPTIVE SUPPLEMENTS TO REGISTERED ITEM 116 (`94ebdcc`, report `b03a8807`).
THE REGISTERED ITEM 116 VERDICT ("base more alike", `obs_D = +0.23679 [+0.23011, +0.24326]` on the 13
cross-lab pairs, PUNCT `clause_end` read points) IS NOT CHANGED.

Produces:
  - A.1: Side-by-side 3-measure table (`Procrustes top-256`, `Debiased CKA full-width`, `Ridge top-256`) per
    depth (`15/30/50/70/85/90%`), WITH (`13` pairs) and WITHOUT `gemma4_31b` (`9` pairs), plus 10k joint
    400-group CIs on primary `pts` (clause-end) states.
  - A.2 (DESCRIPTIVE SECOND READ): Full Item 116 rerun on `word_mean` states (`tr_word_mean_{d}` /
    `ev_word_mean_{d}`, passage-level 1 vector per passage across the same 3,598 train / 1,000 eval passages
    and 400 groups, exact Sec. 4.1 2-fold domain-stratified group-aware CV `seed=2288`), WITH and WITHOUT
    `gemma4_31b`, plus own-map `116e` and OLMo-3 staging `116f`.
  - A.4 (DESCRIPTIVE FIFTH LAB): Adds `llama31_8b` (`meta`: `llama31_8b_base` / `llama31_8b`, already on
    disk in `all16/`) beside the 13 registered pairs (`+6` new Meta cross-lab pairs = `19` cross-lab pairs
    across 5 labs), reported on BOTH `pts` (clause-end) and `word_mean` reads, WITH (`19` pairs) and WITHOUT
    `gemma4_31b` (`14` pairs), plus the `6` Llama pairs alone and Llama's own-map movement `sim(base, chat)`.
  - A.5: OLMo-3 staging (`Base / SFT / DPO / Instruct` vs other labs' bases) with `Procrustes`, `CKA`, and
    `Ridge` side by side at all 6 depths (`15–90%`), both on `pts` and `word_mean`, with and without Llama base.
"""
import argparse
from collections import defaultdict
import hashlib
import json
import os
from pathlib import Path
import random
import sys
import time

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
RIG_DIR = SCRIPT_DIR.parent
JPL_V4 = RIG_DIR / "v4_reasoning_unlock"
REPO_ROOT = SCRIPT_DIR.parents[4]
SYS_ROOT = Path(os.environ.get("SYSTEMONE_ROOT", str(REPO_ROOT.parent)))
REPO_ARCH = REPO_ROOT / "bench" / "archetypes"

for _p in (str(REPO_ARCH), str(REPO_ARCH / "fluent"), str(SCRIPT_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import plato_data as PD  # noqa: E402
import run_prereg_item116_base_vs_chat_convergence_cpu as I116  # noqa: E402

DEPTHS_6 = I116.DEPTHS_6
PRIMARY_DEPTHS_4 = I116.PRIMARY_DEPTHS_4

FAMILIES_6_REG = list(I116.FAMILIES_116)
FAMILIES_7_WITH_LLAMA = FAMILIES_6_REG + [("llama31_8b", "meta", "llama31_8b_base", "llama31_8b")]


def _run_item116_variant(
    loaded: dict,
    tr_rows: list,
    ev_rows: list,
    families: list,
    read_kind: str,  # "pts" or "word_mean"
    boot_seed: int,
    label: str,
) -> dict:
    """Run exact Item 116 scoring (3 measures, 6 depths, 10k joint 400-group boot, WITH & WITHOUT gemma4_31b)."""
    t0 = time.time()
    used_models = set()
    for _, _, mb, mc in families:
        used_models.add(mb)
        used_models.add(mc)
    for _, mk in I116.OLMO3_STAGES:
        if mk in loaded:
            used_models.add(mk)

    tr_keep = np.ones(len(tr_rows), dtype=bool)
    ev_keep = np.ones(len(ev_rows), dtype=bool)
    for mk in sorted(used_models):
        tr_keep &= loaded[mk]["tr_ok"].astype(bool)
        ev_keep &= loaded[mk]["ev_ok"].astype(bool)

    ev_gids_str, ev_doms = [], []
    if read_kind == "pts":
        for i, r in enumerate(ev_rows):
            if ev_keep[i]:
                ns = int(len(r["segs"]))
                ev_gids_str.extend([str(r["group_id"])] * ns)
                ev_doms.extend([str(r["domain"])] * ns)
    elif read_kind == "word_mean":
        for i, r in enumerate(ev_rows):
            if ev_keep[i]:
                ev_gids_str.append(str(r["group_id"]))
                ev_doms.append(str(r["domain"]))
    else:
        raise ValueError(f"Unknown read_kind={read_kind}")

    folds, gids, ng = I116._make_sec41_folds(ev_gids_str, ev_doms)

    cross_lab_pairs = []
    same_lab_pairs = []
    for i in range(len(families)):
        for j in range(i + 1, len(families)):
            if families[i][1] != families[j][1]:
                cross_lab_pairs.append((families[i], families[j]))
            else:
                same_lab_pairs.append((families[i], families[j]))

    joint_proc_err = {}
    joint_ridge_err = {}
    by_depth = {}
    own_movement = {f[0]: {} for f in families}
    olmo3_staging = {}

    for dep in DEPTHS_6:
        dk = f"d{dep}"
        Z_ev = {}
        X_ev_full = {}
        for mk in sorted(used_models):
            d = loaded[mk]
            if read_kind == "pts":
                Xtr = I116._slice_pts_keep(d[f"tr_pts_{dep}"], d["tr_cnt"], d["tr_ok"], tr_keep)
                Xev = I116._slice_pts_keep(d[f"ev_pts_{dep}"], d["ev_cnt"], d["ev_ok"], ev_keep)
            else:
                Xtr = d[f"tr_word_mean_{dep}"][tr_keep].astype(np.float64)
                Xev = d[f"ev_word_mean_{dep}"][ev_keep].astype(np.float64)
            _, zev, _ = PD.pca_project(Xtr, Xev, d_out=256)
            Z_ev[mk] = zev
            X_ev_full[mk] = Xev

        # Precompute 400 group-mean full-width matrices once per model & depth
        cnt_g = np.bincount(gids, minlength=ng).astype(np.float64)[:, None]
        G_full = {}
        for mk in sorted(used_models):
            G = np.zeros((ng, X_ev_full[mk].shape[1]), dtype=np.float64)
            np.add.at(G, gids, X_ev_full[mk])
            G_full[mk] = G / np.maximum(1.0, cnt_g)

        def _score_pair(m1, m2):
            s12, t2 = I116._procrustes_dir_errors(Z_ev[m1], Z_ev[m2], folds, gids, ng)
            s21, t1 = I116._procrustes_dir_errors(Z_ev[m2], Z_ev[m1], folds, gids, ng)
            r_proc = 0.5 * ((1.0 - s12.sum() / max(1e-12, t2.sum())) + (1.0 - s21.sum() / max(1e-12, t1.sum())))
            rs12, rt2 = I116._ridge_dir_errors(Z_ev[m1], Z_ev[m2], folds, gids, ng)
            rs21, rt1 = I116._ridge_dir_errors(Z_ev[m2], Z_ev[m1], folds, gids, ng)
            r_ridge = 0.5 * ((1.0 - rs12.sum() / max(1e-12, rt2.sum())) + (1.0 - rs21.sum() / max(1e-12, rt1.sum())))
            cka = I116._debiased_linear_cka(G_full[m1], G_full[m2])
            return float(r_proc), float(cka), float(r_ridge), (s12, t2, s21, t1), (rs12, rt2, rs21, rt1)

        cl_out = {}
        sl_out = {}
        for ptype, plist, store in (("cross_lab", cross_lab_pairs, cl_out), ("same_lab", same_lab_pairs, sl_out)):
            for (f1, l1, b1, c1), (f2, l2, b2, c2) in plist:
                pkey = f"{f1}__vs__{f2}"
                pb, ck_b, rb, pe_b, re_b = _score_pair(b1, b2)
                pc, ck_c, rc, pe_c, re_c = _score_pair(c1, c2)
                if ptype == "cross_lab":
                    joint_proc_err[(pkey, dep)] = (pe_b, pe_c)
                    joint_ridge_err[(pkey, dep)] = (re_b, re_c)
                store[pkey] = {
                    "procrustes_top256": {"sim_base": round(pb, 5), "sim_chat": round(pc, 5), "D_base_minus_chat": round(pb - pc, 5)},
                    "debiased_linear_cka_full": {"sim_base": round(ck_b, 5), "sim_chat": round(ck_c, 5), "D_base_minus_chat": round(ck_b - ck_c, 5)},
                    "ridge_top256": {"sim_base": round(rb, 5), "sim_chat": round(rc, 5), "D_base_minus_chat": round(rb - rc, 5)},
                }

        for fam, _, mb, mc in families:
            pr_bc, ck_bc, rg_bc, _, _ = _score_pair(mb, mc)
            own_movement[fam][dk] = {
                "procrustes_top256": round(pr_bc, 5),
                "debiased_linear_cka_full": round(ck_bc, 5),
                "ridge_top256": round(rg_bc, 5),
            }

        other_bases = [(fam, mb) for fam, lab, mb, _ in families if lab != "allenai"]
        stg_d = {}
        for sname, skey in I116.OLMO3_STAGES:
            if skey not in Z_ev:
                continue
            vp_l, vc_l, vr_l = [], [], []
            by_ob = {}
            for ofam, ob_key in other_bases:
                vp, vc, vr, _, _ = _score_pair(skey, ob_key)
                vp_l.append(vp); vc_l.append(vc); vr_l.append(vr)
                by_ob[ofam] = {"procrustes": round(vp, 5), "cka": round(vc, 5), "ridge": round(vr, 5)}
            stg_d[sname] = {
                "mean_procrustes_vs_other_bases": round(float(np.mean(vp_l)), 5),
                "mean_cka_vs_other_bases": round(float(np.mean(vc_l)), 5),
                "mean_ridge_vs_other_bases": round(float(np.mean(vr_l)), 5),
                "by_other_base": by_ob,
            }
        olmo3_staging[dk] = stg_d

        def _agg_subset(pkeys_sub):
            dp = [cl_out[k]["procrustes_top256"]["D_base_minus_chat"] for k in pkeys_sub]
            dc = [cl_out[k]["debiased_linear_cka_full"]["D_base_minus_chat"] for k in pkeys_sub]
            dr = [cl_out[k]["ridge_top256"]["D_base_minus_chat"] for k in pkeys_sub]
            return {
                "n_pairs": len(pkeys_sub),
                "mean_D_procrustes": round(float(np.mean(dp)), 5),
                "n_gt_0_procrustes": int(sum(x > 0 for x in dp)),
                "mean_D_cka": round(float(np.mean(dc)), 5),
                "n_gt_0_cka": int(sum(x > 0 for x in dc)),
                "mean_D_ridge": round(float(np.mean(dr)), 5),
                "n_gt_0_ridge": int(sum(x > 0 for x in dr)),
            }

        all_pkeys = list(cl_out.keys())
        nog31_pkeys = [k for k in all_pkeys if "gemma4_31b" not in k]
        llama_only_pkeys = [k for k in all_pkeys if "llama31_8b" in k]
        by_depth[dk] = {
            "all_cross_lab": _agg_subset(all_pkeys),
            "without_gemma4_31b": _agg_subset(nog31_pkeys),
            "llama31_8b_only": (_agg_subset(llama_only_pkeys) if llama_only_pkeys else None),
            "cross_lab_pairs": cl_out,
            "same_lab_pairs": sl_out,
        }
        a_s = by_depth[dk]["all_cross_lab"]
        n_s = by_depth[dk]["without_gemma4_31b"]
        print(
            f"[116_SUP {label:16s} {dk}] ALL({a_s['n_pairs']}) proc={a_s['mean_D_procrustes']:+.5f}({a_s['n_gt_0_procrustes']}/{a_s['n_pairs']}) "
            f"cka={a_s['mean_D_cka']:+.5f}({a_s['n_gt_0_cka']}/{a_s['n_pairs']}) ridge={a_s['mean_D_ridge']:+.5f} | "
            f"NOg31({n_s['n_pairs']}) proc={n_s['mean_D_procrustes']:+.5f} cka={n_s['mean_D_cka']:+.5f}({n_s['n_gt_0_cka']}/{n_s['n_pairs']}) ridge={n_s['mean_D_ridge']:+.5f}",
            flush=True,
        )

    # 10,000-draw joint 400-group bootstrap for ALL cross-lab AND WITHOUT gemma4_31b (and Llama-only if present)
    all_pkeys = [f"{a[0]}__vs__{b[0]}" for a, b in cross_lab_pairs]
    subsets = {
        "all_cross_lab": all_pkeys,
        "without_gemma4_31b": [k for k in all_pkeys if "gemma4_31b" not in k],
    }
    llama_pkeys = [k for k in all_pkeys if "llama31_8b" in k]
    if llama_pkeys:
        subsets["llama31_8b_only"] = llama_pkeys

    n_boot = 10000
    rng_j = np.random.default_rng(boot_seed)
    boot_store = {
        sn: {
            "prim_proc": np.zeros(n_boot, dtype=np.float64),
            "prim_ridge": np.zeros(n_boot, dtype=np.float64),
            "by_dep_proc": {d: np.zeros(n_boot, dtype=np.float64) for d in DEPTHS_6},
        }
        for sn in subsets
    }

    for st in range(0, n_boot, 1000):
        m = min(1000, n_boot - st)
        idx = rng_j.integers(0, ng, size=(m, ng))
        W = np.zeros((m, ng), dtype=np.float64)
        np.add.at(W, (np.arange(m)[:, None], idx), 1.0)
        for d in DEPTHS_6:
            pair_p = {}
            pair_r = {}
            for pk in all_pkeys:
                (s12b, t2b, s21b, t1b), (s12c, t2c, s21c, t1c) = joint_proc_err[(pk, d)]
                rb = 0.5 * ((1.0 - (W @ s12b) / np.maximum(1e-12, W @ t2b)) + (1.0 - (W @ s21b) / np.maximum(1e-12, W @ t1b)))
                rc = 0.5 * ((1.0 - (W @ s12c) / np.maximum(1e-12, W @ t2c)) + (1.0 - (W @ s21c) / np.maximum(1e-12, W @ t1c)))
                pair_p[pk] = rb - rc
                (rs12b, rt2b, rs21b, rt1b), (rs12c, rt2c, rs21c, rt1c) = joint_ridge_err[(pk, d)]
                rrb = 0.5 * ((1.0 - (W @ rs12b) / np.maximum(1e-12, W @ rt2b)) + (1.0 - (W @ rs21b) / np.maximum(1e-12, W @ rt1b)))
                rrc = 0.5 * ((1.0 - (W @ rs12c) / np.maximum(1e-12, W @ rt2c)) + (1.0 - (W @ rs21c) / np.maximum(1e-12, W @ rt1c)))
                pair_r[pk] = rrb - rrc
            for sn, pks in subsets.items():
                ap = sum(pair_p[k] for k in pks) / float(len(pks))
                ar = sum(pair_r[k] for k in pks) / float(len(pks))
                boot_store[sn]["by_dep_proc"][d][st : st + m] = ap
                if d in PRIMARY_DEPTHS_4:
                    boot_store[sn]["prim_proc"][st : st + m] += ap / 4.0
                    boot_store[sn]["prim_ridge"][st : st + m] += ar / 4.0

    summary_boot = {}
    for sn, pks in subsets.items():
        obs_p = float(np.mean([by_depth[f"d{d}"][sn]["mean_D_procrustes"] for d in PRIMARY_DEPTHS_4]))
        obs_c = float(np.mean([by_depth[f"d{d}"][sn]["mean_D_cka"] for d in PRIMARY_DEPTHS_4]))
        obs_r = float(np.mean([by_depth[f"d{d}"][sn]["mean_D_ridge"] for d in PRIMARY_DEPTHS_4]))
        lp, hp = np.percentile(boot_store[sn]["prim_proc"], [2.5, 97.5])
        lr, hr = np.percentile(boot_store[sn]["prim_ridge"], [2.5, 97.5])
        per_dep = {}
        for d in DEPTHS_6:
            ld, hd = np.percentile(boot_store[sn]["by_dep_proc"][d], [2.5, 97.5])
            per_dep[f"d{d}"] = {
                "mean_D_procrustes": by_depth[f"d{d}"][sn]["mean_D_procrustes"],
                "ci95_procrustes": [round(float(ld), 5), round(float(hd), 5)],
                "mean_D_cka": by_depth[f"d{d}"][sn]["mean_D_cka"],
                "n_gt_0_cka": by_depth[f"d{d}"][sn]["n_gt_0_cka"],
                "mean_D_ridge": by_depth[f"d{d}"][sn]["mean_D_ridge"],
                "n_pairs": len(pks),
            }
        summary_boot[sn] = {
            "n_pairs": len(pks),
            "mean_D_30_50_70_85_procrustes": round(obs_p, 5),
            "ci95_procrustes_10k_joint": [round(float(lp), 5), round(float(hp), 5)],
            "mean_D_30_50_70_85_cka": round(obs_c, 5),
            "mean_D_30_50_70_85_ridge": round(obs_r, 5),
            "ci95_ridge_10k_joint": [round(float(lr), 5), round(float(hr), 5)],
            "per_depth": per_dep,
        }

    return {
        "label": label,
        "read_kind": read_kind,
        "descriptive_only": True,
        "n_families": len(families),
        "n_cross_lab_pairs": len(cross_lab_pairs),
        "n_eval_rows": int(len(ev_gids_str)),
        "n_eval_groups": int(ng),
        "summary_10k_joint_boot": summary_boot,
        "by_depth": by_depth,
        "own_map_movement": own_movement,
        "olmo3_staging_vs_other_bases": olmo3_staging,
        "elapsed_sec": round(time.time() - t0, 2),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--states-dir", type=Path, required=True)
    ap.add_argument("--plato-dir", type=Path, default=SYS_ROOT / "bench/archetypes/fluent/plato")
    ap.add_argument("--out-json", type=Path, default=JPL_V4 / "exploratory_item116_supplements_wordmean_and_llama5lab_report.json")
    args = ap.parse_args()
    t0 = time.time()

    tr_rows = [json.loads(l) for l in open(args.plato_dir / "passages.jsonl", encoding="utf-8") if l.strip()]
    ev_rows = [json.loads(l) for l in open(args.plato_dir / "eval_passages.jsonl", encoding="utf-8") if l.strip()]

    loaded = {}
    for _, _, mb, mc in FAMILIES_7_WITH_LLAMA:
        for mk in (mb, mc):
            p = args.states_dir / f"sec41_states_{mk}.npz"
            if p.exists():
                loaded[mk] = np.load(p)
    for _, mk in I116.OLMO3_STAGES:
        p = args.states_dir / f"sec41_states_{mk}.npz"
        if p.exists() and mk not in loaded:
            loaded[mk] = np.load(p)

    has_llama = ("llama31_8b_base" in loaded) and ("llama31_8b" in loaded)
    print(f"[116_SUP] loaded={len(loaded)} models | has_llama31_8b_pair={has_llama}", flush=True)

    # A.1 check + A.2 word_mean on the 6 registered families (13 cross-lab pairs)
    res_a1_pts13 = _run_item116_variant(loaded, tr_rows, ev_rows, FAMILIES_6_REG, "pts", 1162026, "A1_pts_13pairs")
    res_a2_wm13 = _run_item116_variant(loaded, tr_rows, ev_rows, FAMILIES_6_REG, "word_mean", 1162027, "A2_wordmean_13pairs")

    # A.4 Fifth lab (Llama-3.1-8B, 19 cross-lab pairs) on BOTH pts and word_mean (descriptive only)
    res_a4_pts19 = None
    res_a4_wm19 = None
    if has_llama:
        res_a4_pts19 = _run_item116_variant(loaded, tr_rows, ev_rows, FAMILIES_7_WITH_LLAMA, "pts", 1162028, "A4_pts_19pairs_5lab")
        res_a4_wm19 = _run_item116_variant(loaded, tr_rows, ev_rows, FAMILIES_7_WITH_LLAMA, "word_mean", 1162029, "A4_wordmean_19pairs_5lab")

    report = {
        "status": "COMPLETE",
        "exploratory_only": True,
        "descriptive_only": True,
        "registered_item116_verdict_unchanged": True,
        "registered_item116_reference": {
            "commit": "94ebdcc",
            "report_sha256_prefix": "b03a8807",
            "script_sha256_prefix": "879a4de4",
            "primary_verdict_13_pairs": "base more alike",
            "primary_obs_D_13_pairs": 0.23679,
            "primary_ci95_13_pairs": [0.23011, 0.24326],
        },
        "item": "Item 116 Supplements (Section A.1 3-Measure With/Without gemma4_31b + A.2 word_mean Read + A.4 Llama-3.1-8B 5th Lab + A.5 OLMo CKA)",
        "section_A1_A5_pts_13pairs": res_a1_pts13,
        "section_A2_word_mean_13pairs_descriptive": res_a2_wm13,
        "section_A4_fifth_lab_llama31_8b_pts_19pairs_descriptive": res_a4_pts19,
        "section_A4_fifth_lab_llama31_8b_word_mean_19pairs_descriptive": res_a4_wm19,
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "elapsed_sec": round(time.time() - t0, 2),
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(
        f"[116_SUP DONE] A2 word_mean(13): proc={res_a2_wm13['summary_10k_joint_boot']['all_cross_lab']['mean_D_30_50_70_85_procrustes']:+.5f} "
        f"{res_a2_wm13['summary_10k_joint_boot']['all_cross_lab']['ci95_procrustes_10k_joint']} | "
        f"A4 pts(19): proc={(res_a4_pts19['summary_10k_joint_boot']['all_cross_lab']['mean_D_30_50_70_85_procrustes'] if res_a4_pts19 else 0.0):+.5f} "
        f"{(res_a4_pts19['summary_10k_joint_boot']['all_cross_lab']['ci95_procrustes_10k_joint'] if res_a4_pts19 else [])} "
        f"saved -> {args.out_json} in {report['elapsed_sec']}s",
        flush=True,
    )


if __name__ == "__main__":
    main()
