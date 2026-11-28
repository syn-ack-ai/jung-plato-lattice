"""Phase A Loss-Gain Isolation — Stage 2 Tier 1 (7 One-Ingredient Arms x 5 Seeds, STOP Before Tier 2).

Implements Section 4 Tier 1 of the Phase A Isolation protocol (logged pre-run in `prereg_missing_part.md`):
  Reuses Stage 1's saved `stage1_ref_cache.json` (`base`, `true`, `shuf`, per-seed `fros_true` & `fros_shuf`),
  trains all 7 one-ingredient Tier 1 arms across seeds 101..105 (saving ALL 35 unmerged LoRA adapters in
  `results_phase_a_isolation/adapters/`), evaluates all 5 text sets in canonical FP32 (raw & cv2 temp-scaled,
  exact token KL from base, Frobenius norm, 5-seed t-CI & 10k item bootstrap CI, recovery ratio R_X with 10k
  item bootstrap CI, and the critical `true - single_teacher_best` dual-CI check), emits Section 6 pre-stated
  readings, and STOPS before Tier 2!

Tier 1 Arms (7):
  1. `shuf_global_norm_matched`  — global shuffle trained until Frobenius norm matches `true` on each seed
  2. `true_at_norm_037`          — true arm stopped when Frobenius norm matches `shuf` on each seed
  3. `shuf_within_canon`         — targets permuted strictly within (canon, checkpoint position)
  4. `canon_mean_targets`        — target replaced by mean target of its (canon, checkpoint position)
  5. `passage_residual_targets`  — target minus its (canon, checkpoint position) mean
  6. `single_teacher_best`       — targets = 256-dim PCA of `mistral7b` (#1 blind-r2 single family: 0.52645)
  7. `lexical_targets`           — targets = prefix TF-IDF projected to 256 dims and z-scored
"""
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
DEPTHS = (30, 50, 70, 85)


def build_canon_cell_maps(pt_canon_id, pt_pos_idx):
    cells = {}
    for idx, (c, p) in enumerate(zip(pt_canon_id.tolist(), pt_pos_idx.tolist())):
        cells.setdefault((c, p), []).append(idx)
    return {k: np.asarray(v, dtype=np.int64) for k, v in cells.items()}


def make_canon_mean_and_residual(d_all4, cells):
    cmean, pres = {}, {}
    for dep in DEPTHS:
        A = d_all4[f"myth5_gcca_{dep}_tr"].astype(np.float32)
        M = np.zeros_like(A)
        for idxs in cells.values():
            M[idxs] = A[idxs].mean(axis=0, keepdims=True)
        cmean[dep] = M
        pres[dep] = A - M
    return cmean, pres


def make_shuf_within_canon(d_all4, cells, seed: int):
    out = {}
    for dep in DEPTHS:
        A = d_all4[f"myth5_gcca_{dep}_tr"].astype(np.float32).copy()
        rng = np.random.default_rng(seed + dep + 7000)
        B = np.empty_like(A)
        for idxs in cells.values():
            B[idxs] = A[rng.permutation(idxs)]
        out[dep] = B
    return out


def main():
    t0 = time.time()
    ref_p = OUT_DIR / "stage1_ref_cache.json"
    assert ref_p.exists(), f"Missing Stage 1 ref cache {ref_p} — run Stage 1 first!"
    ref = json.loads(ref_p.read_text())

    paths = ev.default_paths()
    dev = torch.device("cuda")
    tok = AutoTokenizer.from_pretrained(s1.MODEL_ID)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    model = AutoModelForCausalLM.from_pretrained(s1.MODEL_ID, dtype=torch.float32).to(dev)
    model.eval()

    d_c = dict(np.load(EXP258_DIR / "targets_qwen600m_code_lattice_30_50_70.npz", allow_pickle=True))
    d_m_eval = dict(np.load(CACHE / "targets_myth_epic_31b_gpa_gcca.npz", allow_pickle=True))
    d_all4 = dict(np.load(CACHE / "targets_all4_myth_bible_torah_logic_5fam_gcca_gpa.npz", allow_pickle=True))
    aux = dict(np.load(CACHE / "all4_phase_a_isolation_aux.npz", allow_pickle=True))
    sets = s1.load_all_5_sets(tok, base258.EXP257_DATA, paths["plato_dir"], d_c, d_m_eval)

    cells = build_canon_cell_maps(aux["pt_canon_id"], aux["pt_pos_idx"])
    canon_mean_tgts, passage_res_tgts = make_canon_mean_and_residual(d_all4, cells)
    single_best_tgts = {dep: aux[f"single_mistral7b_{dep}_tr"].astype(np.float32) for dep in DEPTHS}
    lexical_tgts = {dep: aux[f"lexical_tfidf256_{dep}_tr"].astype(np.float32) for dep in DEPTHS}

    tier1_arms = (
        "shuf_global_norm_matched",
        "true_at_norm_037",
        "shuf_within_canon",
        "canon_mean_targets",
        "passage_residual_targets",
        "single_teacher_best",
        "lexical_targets",
    )
    fros = {a: [] for a in tier1_arms}
    steps_used = {a: [] for a in tier1_arms}

    n_code_tr = len(d_c["tr_ids_off"]) - 1
    # 1. Train & save all 7 Tier 1 arms x 5 seeds (reuse saved adapters if present!)
    for si, sd in enumerate(SEEDS):
        fro_true_s = float(ref["fros_true"][si])
        fro_shuf_s = float(ref["fros_shuf"][si])
        specs = [
            ("shuf_global_norm_matched", None, True, 60, fro_true_s, 240),
            ("true_at_norm_037", None, False, 60, fro_shuf_s, 60),
            ("shuf_within_canon", make_shuf_within_canon(d_all4, cells, sd), False, 60, None, 60),
            ("canon_mean_targets", canon_mean_tgts, False, 60, None, 60),
            ("passage_residual_targets", passage_res_tgts, False, 60, None, 60),
            ("single_teacher_best", single_best_tgts, False, 60, None, 60),
            ("lexical_targets", lexical_tgts, False, 60, None, 60),
        ]
        for aname, tgts_ovr, shuf_flag, n_steps, stop_f, max_s in specs:
            ap = ADAPTER_DIR / f"{aname}_s{sd}.pt"
            if ap.exists():
                st = torch.load(ap, map_location="cpu", weights_only=True)
                fro_v = s1.adapter_fro(st); hstep = -1; dt = 0.0
            else:
                st, fro_v, hstep, dt = s1.train_phase_a_and_save(
                    model, tok, d_all4, sd,
                    jpl_tgts_override=tgts_ovr, shuffle_geo=shuf_flag,
                    steps=n_steps, stop_fro=stop_f, max_steps=max_s, n_code_tr=n_code_tr,
                )
                torch.save(st, ap)
            fros[aname].append(fro_v); steps_used[aname].append(hstep)
            del st
            print(f"[T1:TRAIN {aname:25s} s={sd}] fro={fro_v:.5f} step={hstep} ({dt:.1f}s)", flush=True)

    # 2. Evaluate all 35 Tier 1 saved adapters across all 5 text sets in canonical FP32 (with exact token KL from base!)
    wrappers = s1.attach_lora_wrappers(model, rank=16)
    arm_runs = {a: {sn: [] for sn in sets} for a in tier1_arms}
    try:
        for sd in SEEDS:
            for aname in tier1_arms:
                st = torch.load(ADAPTER_DIR / f"{aname}_s{sd}.pt", map_location="cpu", weights_only=True)
                b_scales = s1.load_adapter_into_wrappers(wrappers, st, dev)
                parts = []
                for sn, (sq, gr) in sets.items():
                    r = s1.eval_set_multi_configs_fp32(
                        model, wrappers, b_scales, sq, gr, pad_id, dev, [("full", lambda li: 1.0)], batch_size=4, need_kl=True
                    )["full"]
                    arm_runs[aname][sn].append({"seed": sd, **r})
                    parts.append(f"{sn[:4]}={r['cv2_nll']:.5f}")
                print(f"[T1:EVAL  {aname:25s} s={sd}] " + " ".join(parts), flush=True)
                del st
    finally:
        s1.detach_lora_wrappers(wrappers)
        del wrappers; gc.collect(); torch.cuda.empty_cache()

    # 3. Assemble full Tier 1 table (recovery ratio R_X, dual CIs vs base / true / shuf, and Section 6 readings!)
    table_by_set = {}
    for sn in sets:
        bs = ref["base"][sn]
        tr_rs = ref["true"][sn]
        sh_rs = ref["shuf"][sn]
        by_arm = {}
        for aname in tier1_arms:
            rs = arm_runs[aname][sn]
            by_arm[aname] = {
                "fro": s1.sample_stats(fros[aname]),
                "steps_used": steps_used[aname],
                "token_kl_from_base": s1.sample_stats([r["token_kl_from_base"] for r in rs]),
                "nll_T1": s1.sample_stats([r["nll_T1"] for r in rs]),
                "cv2_nll": s1.sample_stats([r["cv2_nll"] for r in rs]),
                "mean_T": round(float(np.mean([0.5 * (r["cv2_T"][0] + r["cv2_T"][1]) for r in rs])), 4),
                "delta_from_base_raw": {
                    "seed_ci": s1.sample_stats([r["nll_T1"] - bs["nll_T1"] for r in rs]),
                    "item_ci": s1.item_boot_nll([r["item_raw_sum"] for r in rs], bs["item_raw_sum"], bs["item_tok"]),
                },
                "delta_from_base_cv2": {
                    "seed_ci": s1.sample_stats([r["cv2_nll"] - bs["cv2_nll"] for r in rs]),
                    "item_ci": s1.item_boot_nll([r["item_cv2_sum"] for r in rs], bs["item_cv2_sum"], bs["item_tok"]),
                },
                "true_minus_arm_raw": {
                    "seed_ci": s1.sample_stats([t["nll_T1"] - r["nll_T1"] for t, r in zip(tr_rs, rs)]),
                    "item_ci": s1.item_boot_nll([t["item_raw_sum"] for t in tr_rs], [r["item_raw_sum"] for r in rs], bs["item_tok"]),
                },
                "true_minus_arm_cv2": {
                    "seed_ci": s1.sample_stats([t["cv2_nll"] - r["cv2_nll"] for t, r in zip(tr_rs, rs)]),
                    "item_ci": s1.item_boot_nll([t["item_cv2_sum"] for t in tr_rs], [r["item_cv2_sum"] for r in rs], bs["item_tok"]),
                },
                "arm_minus_shuf_cv2": {
                    "seed_ci": s1.sample_stats([r["cv2_nll"] - s["cv2_nll"] for r, s in zip(rs, sh_rs)]),
                    "item_ci": s1.item_boot_nll([r["item_cv2_sum"] for r in rs], [s["item_cv2_sum"] for s in sh_rs], bs["item_tok"]),
                },
                "recovery_ratio_cv2": s1.recovery_ratio_boot(
                    [r["item_cv2_sum"] for r in rs], [t["item_cv2_sum"] for t in tr_rs], bs["item_cv2_sum"]
                ),
            }
        table_by_set[sn] = by_arm

    # Evaluate pre-stated Section 6 readings on primary set (`held_myth`) and secondary set (`code_eval`)!
    sec6 = {}
    for sn in ("held_myth", "code_eval", "brand_new_unfamiliar"):
        b = table_by_set[sn]
        r_shuf_nm = b["shuf_global_norm_matched"]["recovery_ratio_cv2"]["R_obs"]
        r_cmean = b["canon_mean_targets"]["recovery_ratio_cv2"]["R_obs"]
        r_shuf_wc = b["shuf_within_canon"]["recovery_ratio_cv2"]["R_obs"]
        r_pres = b["passage_residual_targets"]["recovery_ratio_cv2"]["R_obs"]
        r_lex = b["lexical_targets"]["recovery_ratio_cv2"]["R_obs"]
        r_sing = b["single_teacher_best"]["recovery_ratio_cv2"]["R_obs"]
        tms = b["single_teacher_best"]["true_minus_arm_cv2"]
        true_beats_single_dual_ci = bool(
            tms["seed_ci"]["excludes_zero"] and tms["item_ci"]["excludes_zero"] and tms["seed_ci"]["mean"] < 0.0
        )
        sec6[sn] = {
            "shuf_global_norm_matched_recovers_ge_0.8": bool(r_shuf_nm is not None and r_shuf_nm >= 0.8),
            "canon_mean_recovers_ge_0.8": bool(r_cmean is not None and r_cmean >= 0.8),
            "shuf_within_canon_recovers_ge_0.8": bool(r_shuf_wc is not None and r_shuf_wc >= 0.8),
            "passage_residual_recovers_ge_0.8": bool(r_pres is not None and r_pres >= 0.8),
            "lexical_targets_recovers_ge_0.8": bool(r_lex is not None and r_lex >= 0.8),
            "single_teacher_best_recovers_ge_0.8": bool(r_sing is not None and r_sing >= 0.8),
            "true_beats_single_teacher_best_dual_ci_neg": true_beats_single_dual_ci,
            "R_summary": {
                a: table_by_set[sn][a]["recovery_ratio_cv2"] for a in tier1_arms
            },
        }
        print(
            f"[SEC6:{sn:20s}] R(shuf_nm={r_shuf_nm}, t037={b['true_at_norm_037']['recovery_ratio_cv2']['R_obs']}, "
            f"shuf_wc={r_shuf_wc}, cmean={r_cmean}, pres={r_pres}, single={r_sing}, lex={r_lex}) | "
            f"true_beats_single_dualCI={true_beats_single_dual_ci}",
            flush=True,
        )

    report = {
        "stage": "phase_a_isolation_stage2_tier1",
        "stop_before_tier2_enforced": True,
        "single_teacher_best_family": "mistral7b (highest blind r2 in world_myth_5fam_blind_oof_report.json: 0.52645 across 4 depths)",
        "evaluator_sha256": ev.evaluator_sha256(),
        "seeds": SEEDS,
        "tier1_arms": list(tier1_arms),
        "text_sets": list(sets.keys()),
        "table_by_set": table_by_set,
        "section6_pre_stated_readings": sec6,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    out_p = OUT_DIR / "phase_a_isolation_stage2_tier1_report.json"
    out_p.write_text(json.dumps(report, indent=2))
    print(f"[STAGE 2 TIER 1] ALL DONE in {time.time()-t0:.1f}s! Saved {out_p} — STOPPING FOR REVIEW BEFORE TIER 2!", flush=True)


if __name__ == "__main__":
    main()
