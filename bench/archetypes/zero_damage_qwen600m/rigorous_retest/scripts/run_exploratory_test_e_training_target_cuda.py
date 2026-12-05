"""Exploratory Test E (Arms E1 & E2): The Training Target (GPA vs. GCCA, With and Without Target Z-Scoring).

STATUS: EXPLORATORY_UNREGISTERED. Committed prior to execution.
Order: (0) Stage 1 + Tier 1 + Output-KD + ce_plus_jpl/shuf -> (1) Test C -> (2) Test D -> (3) Test B -> (4) Test A -> (5) Test E -> (6) Test F.
HARD GATE: Not before Tier 1; PAUSED if Test C fails its rule. One change per arm (never combine with A, B, D, or F).

Protocol:
  - Common settings: Qwen/Qwen3-0.6B, blocks 2..27 (`o_proj + down_proj`), rank 16, 60 steps, seeds 101..105,
    true and shuffled-target versions, adapters saved unmerged, `verify_lora_toggle_guard` on every load,
    Stage 1 unified table format across all 5 held sets / 13 views (raw T1 & cv2), per-group Frobenius norms
    (G1..G5), evaluated at BOTH `alpha = 1.0` AND per-seed dose `alpha` matching Stage 1 `pure_jpl_all4_mega_4d`
    Frobenius norm. Same-GPU / cross-GPU parity guard enforced.
  - Arms:
      * E1 (`gpa_zscored_true`, `gpa_zscored_shuf`):
          Replaces `myth5_gcca_{dep}_tr` with `myth5_gpa_{dep}_tr` (already stored in
          `targets_all4_myth_bible_torah_logic_5fam_gcca_gpa.npz`) via `jpl_tgts_override`, z-scored
          per depth (`normalize_targets=True`, matching Stage 1).
      * E2 (`gpa_unnorm_true`, `gpa_unnorm_shuf`):
          Exact same `myth5_gpa_{dep}_tr` override with `normalize_targets=False`.
      * NOTE: A weighted-consensus target is explicitly NOT part of Test E; it waits for the pre-registered
        cross-blind confirmatory sets (`Part B`: formal_logic, english_bible, hebrew_torah).
  - Test C Shape-Transfer Evaluation on E1 and E2:
      Runs Test C's fresh 2-fold group-aware 3-map evaluation (states & steps at blocks 8, 14, 19, 23 against
      frozen train-fitted `GPA_5Fam` and `GCCA_5Fam` on `world_myth_eval_380`, with 10k paired group-bootstrap
      CIs) on `base`, `E1 (true, shuf)`, and `E2 (true, shuf)`.

Locked Rule for Test E:
  - E1 or E2 counts as a gain ONLY IF its `true - shuf` on `held_myth` beats Stage 1 standard
    `pure_jpl_all4_mega_4d - pure_shuf_all4_mega_4d` at matched Frobenius norm (paired by seed 101..105,
    95% CI excluding 0) with `wikitext2` and `code_eval` cost not larger.
  - Reports both `alpha = 1.0` and matched-norm evaluations, Test C shape-transfer metrics for E1/E2, and
    nulls in full.
"""
import argparse
import gc
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parent
CACHE = ROOT / "cache"
OUT_DIR = ROOT / "results_phase_a_isolation"
EXP258_DIR = ROOT.parent / "exp258_code_lattice"
EXP257_DIR = ROOT.parent / "exp257_rigorous"
for p in (str(ROOT), str(EXP258_DIR), str(EXP257_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

import eval_rigorous as ev  # noqa: E402
import run_dev_code_cuda as base258  # noqa: E402
import run_exploratory_test_c_shape_transfer_cuda as tc  # noqa: E402
import run_exploratory_test_d_like_for_like_ce_cuda as td_mod  # noqa: E402
import run_phase_a_isolation_stage1_cuda as s1  # noqa: E402
import run_unified_ridge_procrustes_ladder_cpu as ul  # noqa: E402

SEEDS = s1.SEEDS
DEPTHS = (30, 50, 70, 85)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--verify-cross-gpu-parity", action="store_true")
    ap.add_argument("--targets-npz", type=Path, default=CACHE / "test_c_frozen_5fam_eval_targets.npz")
    ap.add_argument("--out-json", type=Path, default=OUT_DIR / "exploratory_test_e_training_target_report.json")
    args = ap.parse_args()

    t0 = time.time()
    s1_rep_path = OUT_DIR / "phase_a_isolation_stage1_report.json"
    s1_ref_path = OUT_DIR / "stage1_ref_cache.json"
    assert s1_rep_path.exists() and s1_ref_path.exists(), "Stage 1 report & ref cache must exist before Test E!"
    assert args.targets_npz.exists(), f"Missing Test C frozen targets NPZ: {args.targets_npz}"
    s1_rep = json.loads(s1_rep_path.read_text())
    s1_ref = json.loads(s1_ref_path.read_text())
    base_res = s1_ref["base"]
    fros_true = s1_ref["fros_true"]

    paths = ev.default_paths()
    dev = torch.device("cuda")
    tok = AutoTokenizer.from_pretrained(s1.MODEL_ID)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    model = AutoModelForCausalLM.from_pretrained(s1.MODEL_ID, dtype=torch.float32).to(dev)
    model.eval()

    d_c = dict(np.load(EXP258_DIR / "targets_qwen600m_code_lattice_30_50_70.npz", allow_pickle=True))
    d_m_eval = dict(np.load(CACHE / "targets_myth_epic_31b_gpa_gcca.npz", allow_pickle=True))
    d_all4 = dict(np.load(CACHE / "targets_all4_myth_bible_torah_logic_5fam_gcca_gpa.npz", allow_pickle=True))
    sets = s1.load_all_5_sets(tok, base258.EXP257_DATA, paths["plato_dir"], d_c, d_m_eval)
    myth_views = s1.build_held_myth_views(tok, sets["held_myth"][0], d_m_eval)
    view_names = [vn for vn, _, _ in myth_views["views"]] + [sn for sn in sets if sn != "held_myth"]
    n_code_tr = len(d_c["tr_ids_off"]) - 1

    gpu_guard = td_mod.verify_same_gpu_or_cross_gpu_parity(
        model, tok, d_all4, sets, myth_views, s1_rep, pad_id, dev, n_code_tr, args.verify_cross_gpu_parity
    )

    # Load myth5_gpa_{dep}_tr from All-4 NPZ (already present!)
    gpa_override = {dep: d_all4[f"myth5_gpa_{dep}_tr"].astype(np.float32) for dep in DEPTHS}

    arms_e = (
        ("e1_gpa_zscored_true", False, True),
        ("e1_gpa_zscored_shuf", True, True),
        ("e2_gpa_unnorm_true", False, False),
        ("e2_gpa_unnorm_shuf", True, False),
    )

    ad_dir = OUT_DIR / "adapters_test_e"
    ad_dir.mkdir(parents=True, exist_ok=True)
    train_diags = {a: [] for a, _, _ in arms_e}
    group_audits = {a: [] for a, _, _ in arms_e}
    tot_fros = {a: [] for a, _, _ in arms_e}

    for sd in SEEDS:
        for aname, shuf_f, norm_f in arms_e:
            pt_p = ad_dir / f"{aname}_s{sd}.pt"
            dg_p = ad_dir / f"{aname}_s{sd}_diag.json"
            if pt_p.exists() and dg_p.exists():
                st = torch.load(pt_p, map_location="cpu", weights_only=True)
                td = json.loads(dg_p.read_text())
                fro_v = s1.adapter_fro(st)
            else:
                st, fro_v, stp, td, dt = s1.train_phase_a_and_save(
                    model, tok, d_all4, sd,
                    jpl_tgts_override=gpa_override,
                    shuffle_geo=shuf_f,
                    normalize_targets=norm_f,
                    steps=60, n_code_tr=n_code_tr, active_depths=DEPTHS,
                )
                td["wall_sec"] = dt; td["fro"] = fro_v
                torch.save(st, pt_p); dg_p.write_text(json.dumps(td, indent=2))
            ga = td_mod.per_group_fro_and_sq_shares(st)
            tot_fros[aname].append(fro_v)
            group_audits[aname].append({"seed": sd, **ga})
            train_diags[aname].append({"seed": sd, **td})
            print(f"[E:TRAIN {aname:22s} s={sd}] fro={fro_v:.5f} L0={td['loss_step0']}->L60={td['loss_step60']}", flush=True)
            del st

    # Evaluate full (alpha=1.0) AND norm-matched (alpha = fro_true[si] / fro_arm[si]) across all 13 views
    guard_tuple = s1.capture_unwrapped_guard_logits(model, sets["held_myth"][0], pad_id, dev)
    wrappers = s1.attach_lora_wrappers(model, rank=16)
    toggle_guards = []

    eval_full = {a: {vn: [] for vn in view_names} for a, _, _ in arms_e}
    eval_nm = {a: {vn: [] for vn in view_names} for a, _, _ in arms_e}
    nm_alphas = {a: [] for a, _, _ in arms_e}

    try:
        for si, sd in enumerate(SEEDS):
            for aname, _, _ in arms_e:
                st = torch.load(ad_dir / f"{aname}_s{sd}.pt", map_location="cpu", weights_only=True)
                b_sc = s1.load_adapter_into_wrappers(wrappers, st, dev)
                toggle_guards.append(s1.verify_lora_toggle_guard(model, wrappers, b_sc, guard_tuple, dev, label=f"E:{aname}_s{sd}"))
                alpha_nm = float(fros_true[si]) / max(1e-9, float(tot_fros[aname][si]))
                nm_alphas[aname].append(round(alpha_nm, 5))
                res = s1.eval_all_views_multi_configs_fp32(
                    model, wrappers, b_sc, sets, myth_views, pad_id, dev,
                    [("full", lambda li: 1.0), ("norm_matched", lambda li, a=alpha_nm: a)],
                    batch_size=4, need_kl=True,
                )
                for vn in view_names:
                    eval_full[aname][vn].append({"seed": sd, **res[vn]["full"]})
                    eval_nm[aname][vn].append({"seed": sd, "alpha": round(alpha_nm, 5), **res[vn]["norm_matched"]})
                print(
                    f"[E:EVAL  {aname:22s} s={sd}] myth full={res['held_myth']['full']['cv2_nll']:.5f} "
                    f"nm(a={alpha_nm:.3f})={res['held_myth']['norm_matched']['cv2_nll']:.5f} "
                    f"wt2_nm={res['wikitext2']['norm_matched']['cv2_nll']:.5f}",
                    flush=True,
                )
                del st

        # Run Test C's fresh 2-fold 3-map shape-transfer evaluation on base, E1 (true/shuf), E2 (true/shuf)!
        c_specs = [("base", [(0, None, 0.0)])]
        for aname, _, _ in arms_e:
            c_specs.append((aname, [(sd, ad_dir / f"{aname}_s{sd}.pt", 1.0) for sd in SEEDS]))
        raw_c, tg_c = tc.evaluate_arms_on_test_c(
            model, wrappers, guard_tuple, pad_id, dev, args.targets_npz, c_specs, s1, ul,
            target_kinds=("gpa5", "gcca5"), eval_sets=("wm",),
        )
        toggle_guards.extend(tg_c)
    finally:
        s1.detach_lora_wrappers(wrappers)
        del model; gc.collect(); torch.cuda.empty_cache()

    c_pairs = [
        ("e1_true_minus_shuf", "e1_gpa_zscored_true", "e1_gpa_zscored_shuf"),
        ("e2_true_minus_shuf", "e2_gpa_unnorm_true", "e2_gpa_unnorm_shuf"),
    ]
    test_c_summary = tc.summarize_test_c(raw_c, c_pairs, s1)
    test_c_verdict_e1 = tc.compute_locked_test_c_verdict(
        test_c_summary, primary_set="world_myth_eval_380", primary_tk="gpa5",
        true_arm="e1_gpa_zscored_true", ts_key="e1_true_minus_shuf",
    )
    test_c_verdict_e2 = tc.compute_locked_test_c_verdict(
        test_c_summary, primary_set="world_myth_eval_380", primary_tk="gpa5",
        true_arm="e2_gpa_unnorm_true", ts_key="e2_true_minus_shuf",
    )

    # --- Locked Rule for Test E (matched norm, paired by seed 101..105 vs Stage 1 pure_jpl - pure_shuf) ---
    s1_true_myth = [r["cv2_nll"] for r in s1_ref["true"]["held_myth"]]
    s1_shuf_myth = [r["cv2_nll"] for r in s1_ref["shuf"]["held_myth"]]
    s1_ts_myth = [t - s for t, s in zip(s1_true_myth, s1_shuf_myth)]
    s1_true_wt2 = [r["cv2_nll"] for r in s1_ref["true"]["wikitext2"]]
    s1_true_code = [r["cv2_nll"] for r in s1_ref["true"]["code_eval"]]

    def _grade_variant(pfx: str):
        t_arm, s_arm = f"{pfx}_true", f"{pfx}_shuf"
        v_ts_myth = [t["cv2_nll"] - s["cv2_nll"] for t, s in zip(eval_nm[t_arm]["held_myth"], eval_nm[s_arm]["held_myth"])]
        # Negative diff_vs_s1 means variant has MORE NEGATIVE (larger gain) true - shuf than Stage 1!
        diff_ts = s1.sample_stats([v - b for v, b in zip(v_ts_myth, s1_ts_myth)])
        wt2_diff = s1.sample_stats([r["cv2_nll"] - b for r, b in zip(eval_nm[t_arm]["wikitext2"], s1_true_wt2)])
        code_diff = s1.sample_stats([r["cv2_nll"] - b for r, b in zip(eval_nm[t_arm]["code_eval"], s1_true_code)])
        beats_myth = bool(diff_ts["ci95_hi"] < 0.0)
        wt2_ok = bool(wt2_diff["mean"] <= 0.0 or wt2_diff["ci95_lo"] <= 0.0)
        code_ok = bool(code_diff["mean"] <= 0.0 or code_diff["ci95_lo"] <= 0.0)
        return {
            "variant_true_minus_shuf_held_myth_nm": s1.sample_stats(v_ts_myth),
            "stage1_true_minus_shuf_held_myth": s1.sample_stats(s1_ts_myth),
            "variant_minus_stage1_true_minus_shuf_nm": diff_ts,
            "variant_minus_stage1_wikitext2_nm": wt2_diff,
            "variant_minus_stage1_code_eval_nm": code_diff,
            "beats_stage1_held_myth_ci_excl_0": beats_myth,
            "wt2_cost_not_larger": wt2_ok,
            "code_cost_not_larger": code_ok,
            "counts_as_gain": bool(beats_myth and wt2_ok and code_ok),
        }

    report = {
        "status": "EXPLORATORY_UNREGISTERED",
        "exploratory_only": True,
        "test": "TEST_E_TRAINING_TARGET_GPA_VS_GCCA",
        "stage1_module_sha256": s1.stage1_module_sha256(),
        "gpu_parity_guard": gpu_guard,
        "elapsed_sec": round(time.time() - t0, 1),
        "toggle_guards_verified_count": len(toggle_guards),
        "all_toggle_guards_passed": all(g["verified"] for g in toggle_guards),
        "norm_matched_alphas": nm_alphas,
        "train_diagnostics": train_diags,
        "per_group_fro_audit": group_audits,
        "locked_verdict": {
            "E1_gpa_zscored": _grade_variant("e1_gpa_zscored"),
            "E2_gpa_unnorm": _grade_variant("e2_gpa_unnorm"),
            "test_c_shape_transfer_verdict_E1_vs_gpa5": test_c_verdict_e1,
            "test_c_shape_transfer_verdict_E2_vs_gpa5": test_c_verdict_e2,
        },
        "main_table_full_alpha1": td_mod.summarize_unified_table(eval_full, base_res, view_names),
        "main_table_norm_matched": td_mod.summarize_unified_table(eval_nm, base_res, view_names),
        "test_c_shape_transfer_results": test_c_summary,
    }
    args.out_json.write_text(json.dumps(report, indent=2))
    print(
        f"[TEST_E DONE] E1_gain={report['locked_verdict']['E1_gpa_zscored']['counts_as_gain']} "
        f"E2_gain={report['locked_verdict']['E2_gpa_unnorm']['counts_as_gain']} | saved -> {args.out_json}",
        flush=True,
    )


if __name__ == "__main__":
    main()
