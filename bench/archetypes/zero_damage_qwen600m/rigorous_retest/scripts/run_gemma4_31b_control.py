"""Experiment 259b: 4-Scale Gemma 4 Control Test (E2B -> E4B -> 26B-A4B -> strictly blind 31B dense).

Directly tests the user's crisp blind-prediction control:
  Can we predict where strictly held-out `Gemma 4 31B dense` lands in Platonic Python-Coding
  space using `{E2B, E4B, 26B-A4B}`?

Runs 3 rigorous zero-leakage tests at 30%, 50%, and 70% depth on local Mac native MLX:
  1. Disjoint-Interval Velocity Alignment: `cos(G_E4B - G_E2B, G_31B - G_26B)` on held-out
     `code_eval.jsonl` (ZERO shared models between the two intervals -> eliminates the
     shared-middle-term negative autocorrelation of adjacent diffs!).
  2. Strictly Blind Prediction of `Gemma 4 31B dense` (31B NEVER seen during predictor fit):
       - Single scales: `E2B`, `E4B`, `26B-A4B`
       - Forward linear velocity extrapolation (`alpha > 0`):
           * `G_26B + alpha * (G_26B - G_E4B)` (raw & train-fit SVD-32)
           * `G_26B + alpha * (G_E4B - G_E2B)` (zero shared 26B noise term!)
       - Within-family convex scale averaging (`GPA(E2B, E4B, 26B)` and `alpha < 0`)
       - Cross-family 3-model GPA (`GPA(Gemma 26B, Llama 3.1 8B, Mistral 7B)`)
  3. Full 4-Scale Ladder Alignment against Strictly Blind Cross-Family Judges
     (`Phi-4-mini`, `OLMo 3 7B`, and `Qwen3.8-27B`) — checking whether 31B dense climbs
     monotonically or recovers the 50%-depth dip seen in E4B/26B-A4B!
"""
import json
import os
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parent
EXP258 = ROOT.parent / "exp258_code_lattice"
DATA = EXP258 / "data"
CACHE = EXP258 / "cache"

sys.path.insert(0, str(EXP258))
sys.path.insert(0, str(ROOT))
import extract_and_align_code_lattice as cl  # noqa: E402
import run_gemma4_scale_velocity as sv  # noqa: E402

GEMMA31B_MODEL = os.environ.get("GEMMA4_31B_MLX", "mlx-community/gemma-4-31b-it-4bit")
DEPTHS = (30, 50, 70)


def run_4scale_control_analysis():
    from transformers import AutoTokenizer

    train_rows = [json.loads(l) for l in open(DATA / "code_train.jsonl") if l.strip()]
    eval_rows = [json.loads(l) for l in open(DATA / "code_eval.jsonl") if l.strip()]

    all_keys = [
        "gemma4_e2b", "gemma4_e4b", "gemma4_26b", "gemma4_31b",
        "llama31_8b", "mistral7b", "phi4_mini", "olmo3_7b", "qwen38_27b",
    ]
    all_keys = [k for k in all_keys if (CACHE / f"raw_code_{k}.npz").exists()]
    assert "gemma4_31b" in all_keys, "raw_code_gemma4_31b.npz missing!"
    blind_keys = [k for k in ("phi4_mini", "olmo3_7b", "qwen38_27b") if k in all_keys]

    raw = {k: dict(np.load(CACHE / f"raw_code_{k}.npz", allow_pickle=True)) for k in all_keys}
    qtok = AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B")
    q_enc = lambda s: qtok.encode(s, add_special_tokens=False)

    def build_keep(rows, prefix):
        keep, grps = [], []
        for i, r in enumerate(rows):
            ns = len(r["segs"])
            all_ok = all(bool(raw[k][f"{prefix}_ok"][i]) and int(raw[k][f"{prefix}_cnt"][i]) == ns for k in all_keys)
            q_ids, q_pts = cl.boundary_token_indices(q_enc, r["segs"], allow_merge_tie=True)
            ok = all_ok and (4 <= len(q_ids) <= 512) and (len(q_pts) == ns)
            keep.append(ok)
            if ok:
                grps.extend([r["id"]] * ns)
        return np.array(keep, dtype=bool), grps

    tr_keep, _ = build_keep(train_rows, "tr")
    ev_keep, grps_list = build_keep(eval_rows, "ev")
    print(f"[EXP259B] 4-Scale Joint Aligned across {len(all_keys)} models: train={int(tr_keep.sum())}, eval={int(ev_keep.sum())} ({len(grps_list)} pts)", flush=True)

    report = {
        "models": all_keys,
        "gemma4_31b_repo": GEMMA31B_MODEL,
        "blind_judges": blind_keys,
        "n_train_examples": int(tr_keep.sum()),
        "n_eval_examples": int(ev_keep.sum()),
        "n_eval_pts": len(grps_list),
        "by_depth": {},
    }

    for dep in DEPTHS:
        Z_tr, Z_ev = {}, {}
        for k in all_keys:
            X_tr = cl._slice_keep(raw[k][f"tr_pts_{dep}"], raw[k]["tr_cnt"], raw[k]["tr_ok"], tr_keep)
            X_ev = cl._slice_keep(raw[k][f"ev_pts_{dep}"], raw[k]["ev_cnt"], raw[k]["ev_ok"], ev_keep)
            Z_tr[k], Z_ev[k], _ = cl.pca_project(X_tr, X_ev, d_out=256)

        # Anchor strictly in 26B's coordinate frame (ZERO 31B used to construct any predictor!)
        p_2_to_26 = cl.fit_procrustes_map(Z_tr["gemma4_e2b"], Z_tr["gemma4_26b"])
        p_4_to_26 = cl.fit_procrustes_map(Z_tr["gemma4_e4b"], Z_tr["gemma4_26b"])
        G2_tr, G2_ev = cl.apply_procrustes_map(Z_tr["gemma4_e2b"], p_2_to_26), cl.apply_procrustes_map(Z_ev["gemma4_e2b"], p_2_to_26)
        G4_tr, G4_ev = cl.apply_procrustes_map(Z_tr["gemma4_e4b"], p_4_to_26), cl.apply_procrustes_map(Z_ev["gemma4_e4b"], p_4_to_26)
        G26_tr, G26_ev = Z_tr["gemma4_26b"], Z_ev["gemma4_26b"]

        # Map 31B into 26B's frame ONLY for Test 1 disjoint-interval velocity cosine (fit strictly on train!)
        p_31_to_26 = cl.fit_procrustes_map(Z_tr["gemma4_31b"], Z_tr["gemma4_26b"])
        G31_in26_ev = cl.apply_procrustes_map(Z_ev["gemma4_31b"], p_31_to_26)

        # ---- Test 1: Disjoint-Interval Scale Velocity Alignment: cos(G4 - G2, G31 - G26) ----
        d24_ev = G4_ev - G2_ev
        d2631_ev = G31_in26_ev - G26_ev
        cos_disjoint = float(np.sum(d24_ev * d2631_ev) / max(1e-12, np.linalg.norm(d24_ev) * np.linalg.norm(d2631_ev)))
        pt_cos_disj = np.sum(d24_ev * d2631_ev, axis=1) / np.maximum(1e-12, np.linalg.norm(d24_ev, axis=1) * np.linalg.norm(d2631_ev, axis=1))

        # ---- Test 2: Strictly Blind Prediction of Gemma 4 31B dense (eval_oof_2fold against Z_ev['gemma4_31b']) ----
        tgt31 = Z_ev["gemma4_31b"]
        pred31 = {}
        for k in ("gemma4_e2b", "gemma4_e4b", "gemma4_26b", "llama31_8b", "mistral7b"):
            pred31[k] = cl.eval_oof_2fold(Z_ev[k], tgt31, grps_list)

        # 2a. Forward extrapolation using d4->26 (raw & train-fit SVD-32)
        dv426_tr, dv426_ev = G26_tr - G4_tr, G26_ev - G4_ev
        mu426 = dv426_tr.mean(0, keepdims=True)
        _, _, vt426 = np.linalg.svd(dv426_tr - mu426, full_matrices=False)
        P426_32 = vt426[:32].T @ vt426[:32]
        dv426_ev_lr = (dv426_ev - mu426) @ P426_32

        # 2b. Forward extrapolation using DISJOINT step d2->4 added to G26 (zero shared 26B noise term!)
        dv24_tr, dv24_ev = G4_tr - G2_tr, G4_ev - G2_ev
        mu24 = dv24_tr.mean(0, keepdims=True)
        _, _, vt24 = np.linalg.svd(dv24_tr - mu24, full_matrices=False)
        P24_32 = vt24[:32].T @ vt24[:32]
        dv24_ev_lr = (dv24_ev - mu24) @ P24_32

        pred31["extrap_d426_raw"] = {}
        pred31["extrap_d426_svd32"] = {}
        pred31["extrap_d24_disjoint_raw"] = {}
        pred31["extrap_d24_disjoint_svd32"] = {}
        for alpha in (-0.5, -0.25, 0.0, 0.15, 0.30, 0.50, 0.75, 1.0):
            pred31["extrap_d426_raw"][str(alpha)] = cl.eval_oof_2fold(G26_ev + alpha * dv426_ev, tgt31, grps_list)
            pred31["extrap_d426_svd32"][str(alpha)] = cl.eval_oof_2fold(G26_ev + alpha * dv426_ev_lr, tgt31, grps_list)
            pred31["extrap_d24_disjoint_raw"][str(alpha)] = cl.eval_oof_2fold(G26_ev + alpha * dv24_ev, tgt31, grps_list)
            pred31["extrap_d24_disjoint_svd32"][str(alpha)] = cl.eval_oof_2fold(G26_ev + alpha * dv24_ev_lr, tgt31, grps_list)

        # 2c. Within-family GPA consensus of (E2B, E4B, 26B) and (E4B, 26B)
        _, gpa_gemma3_ev = cl.gpa_consensus([Z_tr["gemma4_e2b"], Z_tr["gemma4_e4b"], Z_tr["gemma4_26b"]],
                                            [Z_ev["gemma4_e2b"], Z_ev["gemma4_e4b"], Z_ev["gemma4_26b"]], n_iters=10)
        _, gpa_gemma2_ev = cl.gpa_consensus([Z_tr["gemma4_e4b"], Z_tr["gemma4_26b"]],
                                            [Z_ev["gemma4_e4b"], Z_ev["gemma4_26b"]], n_iters=10)
        # 2d. Cross-family GPA (Gemma 26B + Llama 3.1 8B + Mistral 7B — zero 31B!)
        _, gpa_cross26_ev = cl.gpa_consensus([Z_tr["gemma4_26b"], Z_tr["llama31_8b"], Z_tr["mistral7b"]],
                                             [Z_ev["gemma4_26b"], Z_ev["llama31_8b"], Z_ev["mistral7b"]], n_iters=10)
        # 2e. Cross-family GPA (Gemma 31B + Llama 3.1 8B + Mistral 7B) for Test 3
        _, gpa_cross31_ev = cl.gpa_consensus([Z_tr["gemma4_31b"], Z_tr["llama31_8b"], Z_tr["mistral7b"]],
                                             [Z_ev["gemma4_31b"], Z_ev["llama31_8b"], Z_ev["mistral7b"]], n_iters=10)

        pred31["gpa_gemma_e2b_e4b_26b"] = cl.eval_oof_2fold(gpa_gemma3_ev, tgt31, grps_list)
        pred31["gpa_gemma_e4b_26b"] = cl.eval_oof_2fold(gpa_gemma2_ev, tgt31, grps_list)
        pred31["gpa_cross_26b_llama_mistral"] = cl.eval_oof_2fold(gpa_cross26_ev, tgt31, grps_list)

        # ---- Test 3: Full 4-Scale Ladder vs Blind Cross-Family Judges (Phi-4, OLMo 3, Qwen3.8-27B) ----
        blind_ladder = {}
        cands = [
            ("gemma4_e2b", Z_ev["gemma4_e2b"]),
            ("gemma4_e4b", Z_ev["gemma4_e4b"]),
            ("gemma4_26b", Z_ev["gemma4_26b"]),
            ("gemma4_31b", Z_ev["gemma4_31b"]),
            ("llama31_8b", Z_ev["llama31_8b"]),
            ("mistral7b", Z_ev["mistral7b"]),
            ("gpa_gemma_e2b_e4b_26b", gpa_gemma3_ev),
            ("gpa_cross_26b_llama_mistral", gpa_cross26_ev),
            ("gpa_cross_31b_llama_mistral", gpa_cross31_ev),
        ]
        for cname, arr in cands:
            res = {bk: cl.eval_oof_2fold(arr, Z_ev[bk], grps_list) for bk in blind_keys}
            res["mean_r2_frob"] = round(float(np.mean([res[bk]["r2_frob"] for bk in blind_keys])), 5)
            res["mean_r2_opt"] = round(float(np.mean([res[bk]["r2_opt"] for bk in blind_keys])), 5)
            res["mean_top1"] = round(float(np.mean([res[bk]["top1"] for bk in blind_keys])), 5)
            blind_ladder[cname] = res

        report["by_depth"][f"depth_{dep}"] = {
            "test1_disjoint_velocity_cos": {
                "global_cos_d24_vs_d2631": round(cos_disjoint, 5),
                "mean_pt_cos": round(float(pt_cos_disj.mean()), 5),
                "frac_positive_pt_cos": round(float((pt_cos_disj > 0).mean()), 4),
            },
            "test2_predict_blind_gemma31b": pred31,
            "test3_blind_judges_ladder": blind_ladder,
        }
        print(
            f"[EXP259B] DEPTH {dep}% | T1 cos(d2->4, d26->31)={cos_disjoint:+.4f} (pos={(pt_cos_disj>0).mean():.1%}) | "
            f"T2 Predict 31B r2: E4B={pred31['gemma4_e4b']['r2_frob']:.4f} 26B={pred31['gemma4_26b']['r2_frob']:.4f} "
            f"d426(+0.3)={pred31['extrap_d426_raw']['0.3']['r2_frob']:.4f} d24_disj(+0.3)={pred31['extrap_d24_disjoint_raw']['0.3']['r2_frob']:.4f} "
            f"GPA_G3={pred31['gpa_gemma_e2b_e4b_26b']['r2_frob']:.4f} GPA_Cross26={pred31['gpa_cross_26b_llama_mistral']['r2_frob']:.4f} | "
            f"T3 Blind Mean: E2B={blind_ladder['gemma4_e2b']['mean_r2_frob']:.4f} E4B={blind_ladder['gemma4_e4b']['mean_r2_frob']:.4f} "
            f"26B={blind_ladder['gemma4_26b']['mean_r2_frob']:.4f} 31B={blind_ladder['gemma4_31b']['mean_r2_frob']:.4f} "
            f"GPA_Cross31={blind_ladder['gpa_cross_31b_llama_mistral']['mean_r2_frob']:.4f}",
            flush=True,
        )

    out_p = ROOT / "gemma4_4scale_31b_control_report.json"
    out_p.write_text(json.dumps(report, indent=2))
    print(f"[EXP259B] ALL DONE! Saved {out_p}", flush=True)


def main():
    sv.extract_extra_model("gemma4_31b", GEMMA31B_MODEL)
    run_4scale_control_analysis()


if __name__ == "__main__":
    main()
