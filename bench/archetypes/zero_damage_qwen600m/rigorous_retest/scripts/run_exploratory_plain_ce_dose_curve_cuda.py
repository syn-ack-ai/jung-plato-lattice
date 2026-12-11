"""Exploratory Stage 1 Follow-Up (Referee Item 10): Plain-CE Dose Curve from Saved `norm054` Adapters (Evaluation-Only).

STATUS: EXPLORATORY_UNREGISTERED. Committed prior to execution. Queued behind Phase A Tier 1.

Motivation (Referee Item 10):
  Do not claim a better in-domain vs. `wikitext2` trade-off from a single matched point.
  This evaluation-only script takes the ALREADY-SAVED 5-seed Stage 1 `plain_ce_all4_norm054_matched`
  adapters (`results_phase_a_isolation/adapters/plain_ce_all4_norm054_matched_s{101..105}.pt`) and
  scales their LoRA output by `alpha in {0.10, 0.20, 0.25, 0.35, 0.50, 0.75, 1.00, 1.25}` in canonical
  FP32 under `verify_lora_toggle_guard` across all 13 Stage 1 views, producing the full `held_myth`
  gain vs. `wikitext2` cost (and `code_eval`, Frobenius norm, token KL) Pareto curve directly beside
  Stage 1's `pure_jpl_all4_mega_4d` dose curve (`alpha in {0.25, 0.50, 0.75, 1.00, 1.25}`).

Zero additional training; strictly evaluation-only on saved Stage 1 adapters.
"""
import hashlib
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
ADAPTER_DIR = OUT_DIR / "adapters"
EXP258_DIR = ROOT.parent / "exp258_code_lattice"
EXP257_DIR = ROOT.parent / "exp257_rigorous"
for p in (str(ROOT), str(EXP258_DIR), str(EXP257_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

import eval_rigorous as ev  # noqa: E402
import run_dev_code_cuda as base258  # noqa: E402
import run_phase_a_isolation_stage1_cuda as s1  # noqa: E402

SEEDS = s1.SEEDS
CE_DOSE_ALPHAS = (0.10, 0.20, 0.25, 0.35, 0.50, 0.75, 1.00, 1.25)


def main():
    t0 = time.time()
    s1_path = OUT_DIR / "phase_a_isolation_stage1_report.json"
    ref_path = OUT_DIR / "stage1_ref_cache.json"
    assert s1_path.exists() and ref_path.exists(), f"Requires completed Stage 1 report & ref cache in {OUT_DIR}!"
    s1_rep = json.loads(s1_path.read_text())
    ref = json.loads(ref_path.read_text())
    base_res = ref["base"]

    paths = ev.default_paths()
    dev = torch.device("cuda")
    tok = AutoTokenizer.from_pretrained(s1.MODEL_ID)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    model = AutoModelForCausalLM.from_pretrained(s1.MODEL_ID, dtype=torch.float32).to(dev)
    model.eval()

    d_c = dict(np.load(EXP258_DIR / "targets_qwen600m_code_lattice_30_50_70.npz", allow_pickle=True))
    d_m_eval = dict(np.load(CACHE / "targets_myth_epic_31b_gpa_gcca.npz", allow_pickle=True))
    sets = s1.load_all_5_sets(tok, base258.EXP257_DATA, paths["plato_dir"], d_c, d_m_eval)
    myth_views = s1.build_held_myth_views(tok, sets["held_myth"][0], d_m_eval)
    view_names = [vn for vn, _, _ in myth_views["views"]] + [sn for sn in sets if sn != "held_myth"]

    guard_tuple = s1.capture_unwrapped_guard_logits(model, sets["held_myth"][0], pad_id, dev)
    wrappers = s1.attach_lora_wrappers(model, rank=16)
    toggle_guard_res = None

    cfgs = [(f"a{a}", lambda li, alpha=a: alpha) for a in CE_DOSE_ALPHAS]
    ce_fros = []
    ce_runs = {vn: [] for vn in view_names}
    try:
        for sd in SEEDS:
            ap = ADAPTER_DIR / f"plain_ce_all4_norm054_matched_s{sd}.pt"
            assert ap.exists(), f"Missing Stage 1 adapter {ap}!"
            st = torch.load(ap, map_location="cpu", weights_only=True)
            ce_fros.append(s1.adapter_fro(st))
            b_sc = s1.load_adapter_into_wrappers(wrappers, st, dev)
            if toggle_guard_res is None:
                toggle_guard_res = s1.verify_lora_toggle_guard(model, wrappers, b_sc, guard_tuple, dev, label=f"CE_DOSE:s{sd}")
            all_dc = s1.eval_all_views_multi_configs_fp32(
                model, wrappers, b_sc, sets, myth_views, pad_id, dev, cfgs, batch_size=4, need_kl=True
            )
            for vn in view_names:
                ce_runs[vn].append({"seed": sd, "by_alpha": all_dc[vn]})
            print(
                f"[CE_DOSE s={sd}] myth a0.25/0.50/1.00="
                f"{all_dc['held_myth']['a0.25']['cv2_nll']:.5f}/"
                f"{all_dc['held_myth']['a0.5']['cv2_nll']:.5f}/"
                f"{all_dc['held_myth']['a1.0']['cv2_nll']:.5f} | "
                f"wt2 a0.25/0.50/1.00="
                f"{all_dc['wikitext2']['a0.25']['cv2_nll']:.5f}/"
                f"{all_dc['wikitext2']['a0.5']['cv2_nll']:.5f}/"
                f"{all_dc['wikitext2']['a1.0']['cv2_nll']:.5f}",
                flush=True,
            )
            del st
    finally:
        s1.detach_lora_wrappers(wrappers)

    # Summarize per-alpha across all views + Pareto comparison against pure_jpl dose curve
    by_view = {}
    for vn in view_names:
        bs = base_res[vn]
        by_alpha = {}
        for alpha in CE_DOSE_ALPHAS:
            ak = f"a{alpha}"
            rs = [r["by_alpha"][ak] for r in ce_runs[vn]]
            by_alpha[ak] = {
                "alpha": float(alpha),
                "fro": s1.sample_stats([alpha * f for f in ce_fros]),
                "token_kl_from_base": s1.sample_stats([x["token_kl_from_base"] for x in rs]),
                "nll_T1": s1.sample_stats([x["nll_T1"] for x in rs]),
                "cv2_nll": s1.sample_stats([x["cv2_nll"] for x in rs]),
                "delta_base_raw": {
                    "seed_ci": s1.sample_stats([x["nll_T1"] - bs["nll_T1"] for x in rs]),
                    "item_ci": s1.item_boot_nll([x["item_raw_sum"] for x in rs], bs["item_raw_sum"], bs["item_tok"]),
                },
                "delta_base_cv2": {
                    "seed_ci": s1.sample_stats([x["cv2_nll"] - bs["cv2_nll"] for x in rs]),
                    "item_ci": s1.item_boot_nll([x["item_cv2_sum"] for x in rs], bs["item_cv2_sum"], bs["item_tok"]),
                },
            }
        by_view[vn] = by_alpha

    # Build side-by-side Pareto curve (`held_myth` gain vs `wikitext2` cost) + per-seed interpolated CE vs pure_jpl at pure_jpl's exact wt2 cost!
    ce_pareto = []
    for alpha in CE_DOSE_ALPHAS:
        ak = f"a{alpha}"
        dm = by_view["held_myth"][ak]["delta_base_cv2"]["seed_ci"]
        dw = by_view["wikitext2"][ak]["delta_base_cv2"]["seed_ci"]
        dc = by_view["code_eval"][ak]["delta_base_cv2"]["seed_ci"]
        gain = -float(dm["mean"])
        wcost = float(dw["mean"])
        ce_pareto.append({
            "alpha": float(alpha),
            "fro_mean": by_view["held_myth"][ak]["fro"]["mean"],
            "held_myth_kl_mean": by_view["held_myth"][ak]["token_kl_from_base"]["mean"],
            "held_myth_delta_cv2": dm,
            "wikitext2_delta_cv2": dw,
            "code_eval_delta_cv2": dc,
            "myth_gain_per_unit_wt2_cost": round(gain / wcost, 4) if wcost > 1e-9 else None,
        })

    # Per-seed interpolation: at each pure_jpl dose alpha's exact wikitext2 cost, what held_myth delta does scaled plain_ce_norm054 achieve?
    jpl_dose_m = s1_rep["dose_curves_and_matched_comparisons"]["held_myth"]["by_arm_alpha"]["pure_jpl_all4_mega_4d"]
    jpl_dose_w = s1_rep["dose_curves_and_matched_comparisons"]["wikitext2"]["by_arm_alpha"]["pure_jpl_all4_mega_4d"]
    bs_m = float(base_res["held_myth"]["cv2_nll"])
    bs_w = float(base_res["wikitext2"]["cv2_nll"])
    pareto_matched_wt2 = {}
    for j_alpha in s1.DOSE_ALPHAS:
        jak = f"a{j_alpha}"
        j_dm_seeds = jpl_dose_m[jak]["delta_base_cv2"]["values"]
        j_dw_seeds = jpl_dose_w[jak]["delta_base_cv2"]["values"]
        ce_interp_dm = []
        j_minus_ce = []
        for si in range(len(SEEDS)):
            xs_w = [0.0] + [ce_runs["wikitext2"][si]["by_alpha"][f"a{a}"]["cv2_nll"] - bs_w for a in CE_DOSE_ALPHAS]
            ys_m = [0.0] + [ce_runs["held_myth"][si]["by_alpha"][f"a{a}"]["cv2_nll"] - bs_m for a in CE_DOSE_ALPHAS]
            ce_dm_at_jw = s1.interp_curve_at_x(xs_w, ys_m, float(j_dw_seeds[si]))
            ce_interp_dm.append(ce_dm_at_jw)
            j_minus_ce.append(float(j_dm_seeds[si]) - ce_dm_at_jw)
        pareto_matched_wt2[jak] = {
            "pure_jpl_wt2_delta_cv2": s1.sample_stats(j_dw_seeds),
            "pure_jpl_held_myth_delta_cv2": s1.sample_stats(j_dm_seeds),
            "scaled_plain_ce_held_myth_delta_at_same_wt2": s1.sample_stats(ce_interp_dm),
            "pure_jpl_minus_scaled_plain_ce_neg_favors_jpl": s1.sample_stats(j_minus_ce),
        }

    report = {
        "status": "EXPLORATORY_UNREGISTERED",
        "exploratory_only": True,
        "evaluation_only_from_saved_stage1_norm054_adapters": True,
        "stage1_module_sha256": hashlib.sha256(Path(s1.__file__).read_bytes()).hexdigest(),
        "toggle_guard": toggle_guard_res,
        "ce_dose_alphas": list(CE_DOSE_ALPHAS),
        "by_view": by_view,
        "plain_ce_pareto_table": ce_pareto,
        "pure_jpl_vs_scaled_plain_ce_at_matched_wt2": pareto_matched_wt2,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    out_p = OUT_DIR / "exploratory_plain_ce_dose_curve_report.json"
    out_p.write_text(json.dumps(report, separators=(",", ":")))
    print(f"\n[DONE] Wrote {out_p} ({out_p.stat().st_size / 1e6:.2f} MB) in {report['elapsed_sec']}s", flush=True)


if __name__ == "__main__":
    main()
