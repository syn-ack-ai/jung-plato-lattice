"""Exploratory Test P — Structural Priming Output Flow Test on ARN (CONDITIONAL on Test R1-rep).

STATUS: EXPLORATORY_UNREGISTERED (Part A1 dated pre-run amendment committed BEFORE running).
STRICT CONDITION GATE: Runs ONLY IF the committed Test R1-rep primary endpoint (`exploratory_test_r1_rep_arn_student_report.json`)
has `primary_endpoint_locked.replicated == True`! Refuses to execute otherwise.

Protocol (Part A1):
  - Evaluation only in canonical FP32; same post-leak-audit ARN triples (`exploratory_test_r1_rep_arn_leak_audit.json`,
    98 clean primary `far_vs_near`, 394 total across all 4 categories; external ARN CSV strictly outside git).
  - Arms: `base`, saved Stage 1 adapters (`pure_jpl_all4_mega_4d`, `pure_shuf_all4_mega_4d`,
    `plain_ce_all4_norm054_matched`, `plain_ce_all4_wt2_matched`, seeds `101..105`), plus post hoc switching
    `only_G1_L2_8` for `pure_jpl` and `pure_shuf`, with mandatory `verify_lora_toggle_guard` on every load.
  - For each triple (query Q, analogy A, distractor N):
      Scores exact mean NLL of Q's tokens ONLY (both `cv2` over `T_GRID` and `raw` T=1.0) under 3 contexts:
        (1) `none`:       Q
        (2) `analogy`:    A + "\\n\\n" + Q
        (3) `distractor`: N + "\\n\\n" + Q
  - Structural Priming Index: `SPI = NLL(Q | N) - NLL(Q | A)`.
      Positive means the structural analogy A helps predict Q more than the surface look-alike distractor N does.
      Base SPI reported with 10,000-draw item-bootstrap 95% CI and MDE.
  - ONE LOCKED PRIMARY ENDPOINT:
      SPI (`cv2` primary; `raw` also reported) on `far_vs_near` (far-analogy vs. near-disanalogy).
      Output flow shown iff `pure_jpl - pure_shuf > 0` AND `pure_jpl - plain_ce_norm054 > 0`, with 10,000-draw
      paired item-bootstrap 95% CIs excluding `0`. Reports MDE.
  - Queue: straight after Test R1-rep on the same GPU ONLY IF R1-rep replicates.
"""
import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

SCRIPT_DIR = Path(__file__).resolve().parent
RIG_DIR = SCRIPT_DIR.parent
JPL_V4 = RIG_DIR / "v4_reasoning_unlock"
EXP263_DIR = SCRIPT_DIR if (SCRIPT_DIR / "cache").exists() else SCRIPT_DIR.parent
for p in (str(SCRIPT_DIR), str(EXP263_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

import run_exploratory_test_r_relational_structure_cuda as tr  # noqa: E402
import run_exploratory_test_r1_rep_arn_cuda_mlx as r1rep  # noqa: E402

MODEL_ID = "Qwen/Qwen3-0.6B"
SEEDS = (101, 102, 103, 104, 105)
ARMS_STAGE1 = (
    "pure_jpl_all4_mega_4d",
    "pure_shuf_all4_mega_4d",
    "plain_ce_all4_norm054_matched",
    "plain_ce_all4_wt2_matched",
)
POSTHOC_ARMS = ("pure_jpl_all4_mega_4d", "pure_shuf_all4_mega_4d")


def _score_query_nll_under_context_fp32(model, prefixes: list, queries: list, tok, pad_id: int, dev, T_grid, batch_size: int = 4):
    """Return exact per-item mean NLL on Q's tokens ONLY (`raw` T=1 and 2-fold `cv2` over T_grid)."""
    n = len(queries)
    nT = len(T_grid)
    item_nll_T = np.zeros((n, nT), dtype=np.float64)
    item_raw_sum = np.zeros(n, dtype=np.float64)
    item_tok = np.zeros(n, dtype=np.int64)

    full_seqs = []
    q_starts = []
    for pref, q in zip(prefixes, queries):
        if pref:
            p_ids = tok.encode(pref + "\n\n", add_special_tokens=False)
            full_ids = tok.encode(pref + "\n\n" + q, add_special_tokens=False)[:768]
            q_st = max(1, min(len(full_ids) - 1, len(p_ids)))
        else:
            full_ids = tok.encode(q, add_special_tokens=False)[:768]
            q_st = 1  # predict tokens 1..L-1 of Q (standard autoregressive NLL)
        full_seqs.append(full_ids)
        q_starts.append(q_st)

    with torch.no_grad():
        for st in range(0, n, batch_size):
            ed = min(n, st + batch_size)
            b_seqs = full_seqs[st:ed]
            b_qst = q_starts[st:ed]
            mx = max(len(s) for s in b_seqs)
            inp = torch.full((len(b_seqs), mx), pad_id, dtype=torch.long, device=dev)
            am = torch.zeros((len(b_seqs), mx), dtype=torch.long, device=dev)
            for bi, s in enumerate(b_seqs):
                inp[bi, : len(s)] = torch.tensor(s, dtype=torch.long, device=dev)
                am[bi, : len(s)] = 1
            logits = model(input_ids=inp, attention_mask=am, use_cache=False).logits.float()
            for bi, (s, qs) in enumerate(zip(b_seqs, b_qst)):
                gi = st + bi
                L = len(s)
                if L <= qs:
                    continue
                # Logit at position t predicts token at t+1 -> positions qs-1 .. L-2 predict tokens qs .. L-1
                sl_l = logits[bi, qs - 1 : L - 1, :]
                sl_t = inp[bi, qs:L]
                item_tok[gi] = int(sl_t.numel())
                item_raw_sum[gi] = F.cross_entropy(sl_l, sl_t, reduction="sum").item()
                for ti, T in enumerate(T_grid):
                    item_nll_T[gi, ti] = F.cross_entropy(sl_l / float(T), sl_t, reduction="sum").item()

    # Exact 2-fold cv2 over items
    cv2_sum = np.zeros(n, dtype=np.float64)
    for f in (0, 1):
        tr_m = (np.arange(n) % 2) != f
        te_m = ~tr_m
        best_ti = int(np.argmin(item_nll_T[tr_m].sum(axis=0)))
        cv2_sum[te_m] = item_nll_T[te_m, best_ti]

    tok_safe = np.maximum(1, item_tok).astype(np.float64)
    return {
        "raw_mean_per_item": item_raw_sum / tok_safe,
        "cv2_mean_per_item": cv2_sum / tok_safe,
        "item_tok": item_tok,
    }


def _eval_model_spi_all_cats(model, clean_by_cat: dict, tok, pad_id: int, dev, T_grid, batch_size: int = 4):
    """Score SPI = NLL(Q | N) - NLL(Q | A) and context NLLs across all 4 clean ARN categories."""
    out = {}
    for cat, lst in clean_by_cat.items():
        qs = [it["query"] for it in lst]
        as_ = [it["analogy"] for it in lst]
        ns = [it["distractor"] for it in lst]
        r_none = _score_query_nll_under_context_fp32(model, [""] * len(lst), qs, tok, pad_id, dev, T_grid, batch_size=batch_size)
        r_ana = _score_query_nll_under_context_fp32(model, as_, qs, tok, pad_id, dev, T_grid, batch_size=batch_size)
        r_dis = _score_query_nll_under_context_fp32(model, ns, qs, tok, pad_id, dev, T_grid, batch_size=batch_size)
        out[cat] = {
            "spi_cv2": r_dis["cv2_mean_per_item"] - r_ana["cv2_mean_per_item"],
            "spi_raw": r_dis["raw_mean_per_item"] - r_ana["raw_mean_per_item"],
            "nll_none_cv2": r_none["cv2_mean_per_item"],
            "nll_analogy_cv2": r_ana["cv2_mean_per_item"],
            "nll_distractor_cv2": r_dis["cv2_mean_per_item"],
            "nll_none_raw": r_none["raw_mean_per_item"],
            "nll_analogy_raw": r_ana["raw_mean_per_item"],
            "nll_distractor_raw": r_dis["raw_mean_per_item"],
        }
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--r1-rep-report", type=Path, required=True, help="Committed Test R1-rep report JSON (MANDATORY CONDITION GATE)")
    ap.add_argument("--arn-csv", type=Path, required=True, help="External path to ARN CSV (kept strictly outside git)")
    ap.add_argument("--all4-texts-jsonl", type=Path, default=EXP263_DIR / "cache" / "all4_train_texts.jsonl")
    ap.add_argument("--adapters-dir", type=Path, default=EXP263_DIR / "results_phase_a_isolation" / "adapters")
    ap.add_argument("--out-json", type=Path, default=JPL_V4 / "exploratory_test_p_structural_priming_report.json")
    ap.add_argument("--batch-size", type=int, default=4)
    args = ap.parse_args()

    t0 = time.time()
    assert args.r1_rep_report.exists(), f"CONDITION GATE FAILED: missing Test R1-rep report: {args.r1_rep_report}"
    r1_rep = json.loads(args.r1_rep_report.read_text())
    if not bool(r1_rep.get("primary_endpoint_locked", {}).get("replicated", False)):
        raise SystemExit(
            "[TEST_P BLOCKED BY CONDITION GATE] Test R1-rep primary endpoint did NOT replicate; "
            "Test P is strictly conditional on R1-rep replication and MUST NOT RUN."
        )

    import run_phase_a_isolation_stage1_cuda as s1

    audit_summary, clean_by_cat = r1rep.run_arn_leak_audit(args.arn_csv, args.all4_texts_jsonl, out_audit_json=None)
    for arm in ARMS_STAGE1:
        for sd in SEEDS:
            assert (args.adapters_dir / f"{arm}_s{sd}.pt").exists(), f"Missing saved adapter {arm}_s{sd}.pt"

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.float32).to(dev)
    model.eval()

    guard_seqs = [tok.encode(it["query"], add_special_tokens=False)[:128] for it in clean_by_cat["far_vs_near"][:4]]
    guard_tuple = s1.capture_unwrapped_guard_logits(model, guard_seqs, pad_id, dev)

    base_res = _eval_model_spi_all_cats(model, clean_by_cat, tok, pad_id, dev, s1.T_GRID, batch_size=args.batch_size)
    print(
        f"[TEST_P:BASE] far_vs_near base SPI_cv2={base_res['far_vs_near']['spi_cv2'].mean():+.5f} "
        f"SPI_raw={base_res['far_vs_near']['spi_raw'].mean():+.5f}",
        flush=True,
    )

    arm_keys = list(ARMS_STAGE1) + ["posthoc_only_G1_pure_jpl", "posthoc_only_G1_pure_shuf"]
    metrics = ("spi_cv2", "spi_raw", "nll_none_cv2", "nll_analogy_cv2", "nll_distractor_cv2", "nll_none_raw", "nll_analogy_raw", "nll_distractor_raw")
    arm_store = {
        cat: {mk: {ak: np.zeros((len(SEEDS), len(lst)), dtype=np.float64) for ak in arm_keys} for mk in metrics}
        for cat, lst in clean_by_cat.items()
    }

    wrappers = s1.attach_lora_wrappers(model, rank=16)
    n_guards = 0
    max_gdiff = 0.0
    try:
        for arm in ARMS_STAGE1:
            for si, sd in enumerate(SEEDS):
                st = torch.load(args.adapters_dir / f"{arm}_s{sd}.pt", map_location="cpu", weights_only=True)
                b_scales = s1.load_adapter_into_wrappers(wrappers, st, dev)
                tg = s1.verify_lora_toggle_guard(model, wrappers, b_scales, guard_tuple, dev, label=f"TEST_P:{arm}_s{sd}")
                n_guards += 1
                max_gdiff = max(max_gdiff, float(tg["all_off_max_abs_diff_vs_unwrapped_fp32"]))

                for tag, _li, _, _, w in wrappers:
                    w.scale = float(b_scales[tag]); w.enabled = True
                res = _eval_model_spi_all_cats(model, clean_by_cat, tok, pad_id, dev, s1.T_GRID, batch_size=args.batch_size)
                for cat in clean_by_cat:
                    for mk in metrics:
                        arm_store[cat][mk][arm][si] = res[cat][mk]

                if arm in POSTHOC_ARMS:
                    ph_key = "posthoc_only_G1_pure_jpl" if arm.startswith("pure_jpl") else "posthoc_only_G1_pure_shuf"
                    for tag, li, _, _, w in wrappers:
                        w.scale = float(b_scales[tag]); w.enabled = bool(2 <= int(li) <= 8)
                    res_g1 = _eval_model_spi_all_cats(model, clean_by_cat, tok, pad_id, dev, s1.T_GRID, batch_size=args.batch_size)
                    for cat in clean_by_cat:
                        for mk in metrics:
                            arm_store[cat][mk][ph_key][si] = res_g1[cat][mk]
                print(f"  [TEST_P DONE] {arm} s{sd} ({time.time()-t0:.1f}s)", flush=True)
    finally:
        s1.detach_lora_wrappers(wrappers)

    by_cat_out = {}
    for ci, cat in enumerate(("far_vs_near", "far_vs_far", "near_vs_near", "near_vs_far")):
        by_cat_out[cat] = {
            mk: r1rep._summarize_arm_contrasts(base_res[cat][mk], arm_store[cat][mk], seed_base=60000 + ci * 2000 + mi * 150)
            for mi, mk in enumerate(metrics)
        }

    # ONE LOCKED PRIMARY ENDPOINT: SPI on far_vs_near (`cv2` primary, `raw` secondary)
    prim_cv2 = by_cat_out["far_vs_near"]["spi_cv2"]
    prim_raw = by_cat_out["far_vs_near"]["spi_raw"]
    flow_cv2 = bool(prim_cv2["pure_jpl_minus_shuf"]["item_boot"]["sig_gt_0"] and prim_cv2["pure_jpl_minus_plain_ce_norm054"]["item_boot"]["sig_gt_0"])
    flow_raw = bool(prim_raw["pure_jpl_minus_shuf"]["item_boot"]["sig_gt_0"] and prim_raw["pure_jpl_minus_plain_ce_norm054"]["item_boot"]["sig_gt_0"])

    report = {
        "status": "EXPLORATORY_UNREGISTERED",
        "exploratory_only": True,
        "test": "TEST_P_STRUCTURAL_PRIMING_ARN",
        "condition_gate_verified_r1_rep_replicated": True,
        "model_id": MODEL_ID,
        "dtype": "float32",
        "gpu_name": gpu_name,
        "toggle_guard_verified_on_every_load": True,
        "n_toggle_guard_checks": n_guards,
        "max_abs_toggle_guard_diff": float(f"{max_gdiff:.3e}"),
        "leak_audit_counts": {k: v for k, v in audit_summary.items() if k != "dropped_triples"},
        "primary_endpoint_locked": {
            "endpoint": "SPI = NLL(Q | N) - NLL(Q | A) on far_vs_near (far-analogy vs near-disanalogy)",
            "n_triples": audit_summary["clean_by_category"]["far_vs_near"],
            "cv2_base_spi": prim_cv2["base"],
            "cv2_pure_jpl_minus_shuf": prim_cv2["pure_jpl_minus_shuf"],
            "cv2_pure_jpl_minus_plain_ce_norm054": prim_cv2["pure_jpl_minus_plain_ce_norm054"],
            "raw_base_spi": prim_raw["base"],
            "raw_pure_jpl_minus_shuf": prim_raw["pure_jpl_minus_shuf"],
            "raw_pure_jpl_minus_plain_ce_norm054": prim_raw["pure_jpl_minus_plain_ce_norm054"],
            "flow_shown_cv2_primary": flow_cv2,
            "flow_shown_raw": flow_raw,
            "verdict": "OUTPUT_FLOW_SHOWN" if flow_cv2 else "NO_OUTPUT_FLOW_CANDIDATE_FOR_TEST_O_AT_REVIEW",
        },
        "by_category": by_cat_out,
        "elapsed_sec": round(time.time() - t0, 1),
    }

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(report, indent=2))
    print(f"\n[TEST_P DONE] verdict={report['primary_endpoint_locked']['verdict']} | saved -> {args.out_json} in {report['elapsed_sec']}s", flush=True)


if __name__ == "__main__":
    main()
