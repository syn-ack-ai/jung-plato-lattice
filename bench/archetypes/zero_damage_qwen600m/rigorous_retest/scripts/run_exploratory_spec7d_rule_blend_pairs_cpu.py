r"""Item 11b Addendum (CPU, Existing States) — Paired Blend-vs-Blend Group-Bootstrap CIs on Spec 7d WM 600->380 Rule Mapping.

Computes exact 10,000-draw paired group-bootstrap 95% CIs for:
  - `agreement_weighted_gpa` minus `family_only_3` and minus `family_only_2`
  - `two_stage_by_size` minus `family_only_3` and minus `family_only_2`
across all 6 depths (15 / 30 / 50 / 70 / 85 / 90%) under the structural rule mapping (`v5/v17/v29/v41/v47/v47`),
reusing the exact same Spec 7d 600->380 split, PCA, GPA, and Ridge CV functions from
`run_exploratory_spec7d_rule_visit_sensitivity_cpu.py`.
"""
import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
RIG_DIR = SCRIPT_DIR.parent
JPL_V4 = RIG_DIR / "v4_reasoning_unlock"

if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import run_exploratory_spec7d_rule_visit_sensitivity_cpu as s7s  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-json", type=Path, default=JPL_V4 / "exploratory_spec7d_rule_blend_pairs_ci_report.json")
    args = ap.parse_args()

    t0 = time.time()
    tr_rows, ev_rows, chosen_tr, ev_aligned, meta = s7s.s7d.build_subset_manifest()
    ink_d = np.load(s7s.SPEC7D_CACHE_DIR / "inkling2_mini_48visits_wm600_ev380.npz")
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

    ink_tr_48, ink_ev_48 = ink_d["tr_48"], ink_d["ev_48"]
    Z_ink_tr, Z_ink_ev = {}, {}
    for v in sorted(set(s7s.RULE_VISITS.values())):
        ztr, zev, _ = s7s.cl.pca_project(ink_tr_48[v].astype(np.float64), ink_ev_48[v].astype(np.float64), d_out=s7s.K_DIM)
        Z_ink_tr[v], Z_ink_ev[v] = ztr, zev

    raw_other = {m: np.load(s7s.E264_DIR / "cache" / f"raw_world_myth_{m}.npz") for m in s7s.ALL_7 if m != "inkling2_mini"}
    by_depth = {}
    for dep in s7s.ALL_DEPTHS:
        Z_tr, Z_ev = {}, {}
        for m in s7s.ALL_7:
            if m == "inkling2_mini":
                v = s7s.RULE_VISITS[dep]
                Z_tr[m], Z_ev[m] = Z_ink_tr[v], Z_ink_ev[v]
            else:
                Xtr = s7s.cl._slice_keep(raw_other[m][f"tr_pts_{dep}"], raw_other[m]["tr_cnt"], raw_other[m]["tr_ok"], tr_keep_full)
                Xev = s7s.cl._slice_keep(raw_other[m][f"ev_pts_{dep}"], raw_other[m]["ev_cnt"], raw_other[m]["ev_ok"], ev_keep_full)
                Z_tr[m], Z_ev[m], _ = s7s.cl.pca_project(Xtr, Xev, d_out=s7s.K_DIM)

        z5_tr = [Z_tr[t] for t in s7s.TEACHERS_5]
        z5_ev = [Z_ev[t] for t in s7s.TEACHERS_5]
        f2_tr, f2_ev = s7s.cl.gpa_consensus([Z_tr["llama31_8b"], Z_tr["mistral7b"]], [Z_ev["llama31_8b"], Z_ev["mistral7b"]], n_iters=10)
        f3_tr, f3_ev = s7s.cl.gpa_consensus([Z_tr["llama31_8b"], Z_tr["mistral7b"], Z_tr["qwen38_27b"]], [Z_ev["llama31_8b"], Z_ev["mistral7b"], Z_ev["qwen38_27b"]], n_iters=10)
        ts_tr, ts_ev = s7s._weighted_gpa_consensus(z5_tr, z5_ev, [1/6, 1/6, 1/6, 1/4, 1/4], n_iters=10)
        w_ag_dict = s7s._train_agreement_weights({t: Z_tr[t] for t in s7s.TEACHERS_5}, tr_folds)
        ag_tr, ag_ev = s7s._weighted_gpa_consensus(z5_tr, z5_ev, [w_ag_dict[t] for t in s7s.TEACHERS_5], n_iters=10)

        sc = {}
        for nm, ctr, cev in (
            ("family_only_2", f2_tr, f2_ev),
            ("family_only_3", f3_tr, f3_ev),
            ("two_stage_by_size", ts_tr, ts_ev),
            ("agreement_weighted_gpa", ag_tr, ag_ev),
        ):
            sc[nm] = {bk: s7s._fit_ridge_train_eval(ctr, Z_tr[bk], cev, Z_ev[bk], tr_folds, ev_gids, n_ev_groups) for bk in s7s.BLINDS}

        pairs = {}
        for a_nm in ("agreement_weighted_gpa", "two_stage_by_size"):
            for b_nm in ("family_only_3", "family_only_2"):
                pairs[f"{a_nm}_minus_{b_nm}"] = s7s._boot_r2_diff(
                    [sc[a_nm][bk]["g_sse"] for bk in s7s.BLINDS], [sc[a_nm][bk]["g_sst"] for bk in s7s.BLINDS],
                    [sc[b_nm][bk]["g_sse"] for bk in s7s.BLINDS], [sc[b_nm][bk]["g_sst"] for bk in s7s.BLINDS],
                    s7s._det_seed(f"item11b|{dep}|{a_nm}|{b_nm}"),
                )
        by_depth[f"depth_{dep}"] = {"rule_visit": s7s.RULE_VISITS[dep], "paired_contrasts": pairs}
        print(
            f"[ITEM11B d={dep:2d}%] agW-fam3={pairs['agreement_weighted_gpa_minus_family_only_3']['delta_a_minus_b']:+.5f} "
            f"{pairs['agreement_weighted_gpa_minus_family_only_3']['ci95']} | "
            f"agW-fam2={pairs['agreement_weighted_gpa_minus_family_only_2']['delta_a_minus_b']:+.5f} "
            f"{pairs['agreement_weighted_gpa_minus_family_only_2']['ci95']} | "
            f"tsSz-fam3={pairs['two_stage_by_size_minus_family_only_3']['delta_a_minus_b']:+.5f} "
            f"{pairs['two_stage_by_size_minus_family_only_3']['ci95']} | "
            f"tsSz-fam2={pairs['two_stage_by_size_minus_family_only_2']['delta_a_minus_b']:+.5f} "
            f"{pairs['two_stage_by_size_minus_family_only_2']['ci95']}",
            flush=True,
        )

    report = {
        "status": "EXPLORATORY_UNREGISTERED",
        "exploratory_only": True,
        "test": "ITEM_11B_SPEC7D_RULE_BLEND_VS_BLEND_PAIRED_CIS",
        "subset_manifest": meta,
        "rule_mapping": {str(k): v for k, v in s7s.RULE_VISITS.items()},
        "by_depth": by_depth,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(report, indent=2))
    print(f"[ITEM11B DONE] Saved -> {args.out_json} in {report['elapsed_sec']}s", flush=True)


if __name__ == "__main__":
    main()
