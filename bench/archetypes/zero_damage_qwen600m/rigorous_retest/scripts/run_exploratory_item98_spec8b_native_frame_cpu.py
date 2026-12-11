r"""Exploratory Item 98 — Native Frame for Sec. 4.1 Word Positions (CPU Only, Zero New Forward Passes).

STATUS: EXPLORATORY_UNREGISTERED (Referee Note Item 98; CPU only, ZERO new forward passes,
Item 84f/85 native-format BOS gate, Item 99 dynamic findings hygiene).

Protocol (Referee Note Item 98):
  - Item 86 showed that `spec8b_primary` word variants ran `gemma4_e4b` and `llama31_8b` WITHOUT BOS
    (not their native format), whereas `spec8b_bos` forced BOS onto `phi4_mini` and `olmo3_7b`
    (not their native format).
  - Scores a third frame `"native"` by mixing the existing cached `.npz` files with ZERO new forward passes:
      * `gemma4_e4b` & `llama31_8b` -> from `spec8b_bos_*.npz` (`native: bos`)
      * `mistral7b` -> as is (`spec8b_primary_mistral7b.npz`, identical to `bos`, `native: bos`)
      * `phi4_mini`, `olmo3_7b`, `qwen35_9b`, `inkling2_mini` -> from `spec8b_primary_*.npz` (`native: none`)
  - Uses 100% identical Spec 8b scoring rules (`s8b._score_one_frame`: token 0 excluded, type-mean removal,
    rule 36a `>5x`-median union row exclusion, Ridge and Procrustes, `olmo3_7b` alone per Item 36d,
    and Item 34 Inkling rule-visit sensitivity).
  - Reports Verdicts (A) and (B) for all 12 word-position cells (`W_last / W_mean / CONTENT` x `30/50/70/85%`)
    and the `W_last 30%` headline side by side with `as_run_excl_tok0` and `bos_prepended` from the committed
    Spec 8b report. Notes that any future C3 sentence cites the `native` frame (C3 stays held pending decision).
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
import time

SCRIPT_DIR = Path(__file__).resolve().parent
RIG_DIR = SCRIPT_DIR.parent
JPL_V4 = RIG_DIR / "v4_reasoning_unlock"
SYS_ROOT = Path(os.environ.get("SYSTEMONE_ROOT", str(SCRIPT_DIR.parents[4].parent)))

if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import run_exploratory_spec8_sec41_word_positions_mlx_cpu as s8  # noqa: E402
import run_exploratory_spec8b_clean_word_positions_mlx_cpu as s8b  # noqa: E402

NATIVE_BOS_MODELS = {"gemma4_e4b", "llama31_8b", "mistral7b"}
NATIVE_NONE_MODELS = {"phi4_mini", "olmo3_7b", "qwen35_9b", "inkling2_mini"}
WORD_VARIANTS = ("W_last", "W_mean", "CONTENT")


def _olmo_alone_verdicts(mblk: dict) -> tuple:
    v = mblk["verdicts"]
    va = v["verdict_A_agreement"]
    vb = v["verdict_B_blend_advantage"]["C5_minus_best_single"]["by_target"]["olmo3_7b"]
    olmo_a = all(
        bool(va[k]["by_target"]["olmo3_7b"]["delta_r2_frob"] > 0.0 and va[k]["by_target"]["olmo3_7b"]["r2_excludes_zero"])
        for k in (
            "C5_minus_all_shuffled_null",
            "C5_minus_static_embedding",
            "C5_minus_own_type_mean",
            "best_single_minus_all_shuffled_null",
            "best_single_minus_static_embedding",
            "best_single_minus_own_type_mean",
        )
    )
    olmo_b = bool(vb["delta_r2_frob"] > 0.0 and vb["r2_excludes_zero"])
    return olmo_a, olmo_b


def _extract_12cell_summary(frame_dict: dict) -> dict:
    out = {}
    for vn in WORD_VARIANTS:
        for dep in s8.DEPTHS:
            dkey = f"depth_{dep}"
            cell = frame_dict["by_variant"][vn]["by_depth"][dkey]
            rd = cell["ge20_reading_4way_ridge"]
            pr = cell["ge20_reading_4way_procrustes"]
            ge20_rem = cell["ii_word_type_mean_removed_by_stratum"]["ge20_identity_controlled"]
            oa_rd, ob_rd = _olmo_alone_verdicts(ge20_rem["ridge"])
            oa_pr, ob_pr = _olmo_alone_verdicts(ge20_rem["procrustes"])
            out[f"{vn}_d{dep}"] = {
                "variant": vn,
                "depth_pct": int(dep),
                "n_tokens": int(ge20_rem["n_tokens"]),
                "n_types": int(ge20_rem["n_types"]),
                "invalid_models": list(ge20_rem.get("invalid_models_in_cell", [])),
                "ridge": {
                    "verdict_A": bool(rd["verdict_A_agreement_holds"]),
                    "verdict_B": bool(rd["verdict_B_blend_advantage_holds"]),
                    "reading": str(rd["reading"]),
                    "C5_phi4": ge20_rem["ridge"]["by_source"]["C5"]["phi4_mini"]["r2_frob"],
                    "C5_olmo": ge20_rem["ridge"]["by_source"]["C5"]["olmo3_7b"]["r2_frob"],
                    "C5_mean": ge20_rem["ridge"]["by_source"]["C5"]["mean_r2_frob"],
                    "best_single": ge20_rem["ridge"]["best_single_teacher"],
                    "dB_mean": ge20_rem["ridge"]["C5_minus_best_single"]["delta_r2_frob"],
                    "dB_ci95": ge20_rem["ridge"]["C5_minus_best_single"]["r2_boot_ci95"],
                    "olmo_alone_A": oa_rd,
                    "olmo_alone_B": ob_rd,
                },
                "procrustes": {
                    "verdict_A": bool(pr["verdict_A_agreement_holds"]),
                    "verdict_B": bool(pr["verdict_B_blend_advantage_holds"]),
                    "reading": str(pr["reading"]),
                    "C5_phi4": ge20_rem["procrustes"]["by_source"]["C5"]["phi4_mini"]["r2_frob"],
                    "C5_olmo": ge20_rem["procrustes"]["by_source"]["C5"]["olmo3_7b"]["r2_frob"],
                    "C5_mean": ge20_rem["procrustes"]["by_source"]["C5"]["mean_r2_frob"],
                    "best_single": ge20_rem["procrustes"]["best_single_teacher"],
                    "dB_mean": ge20_rem["procrustes"]["C5_minus_best_single"]["delta_r2_frob"],
                    "dB_ci95": ge20_rem["procrustes"]["C5_minus_best_single"]["r2_boot_ci95"],
                    "olmo_alone_A": oa_pr,
                    "olmo_alone_B": ob_pr,
                },
            }
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache-dir", type=Path, default=SYS_ROOT / "exp_spec8b_word_positions_cache")
    ap.add_argument("--spec8b-report", type=Path, default=JPL_V4 / "exploratory_spec8b_clean_word_positions_report.json")
    ap.add_argument("--out-json", type=Path, default=JPL_V4 / "exploratory_item98_spec8b_native_frame_report.json")
    args = ap.parse_args()
    t0 = time.time()

    meta_all = json.loads((args.cache_dir / "spec8b_manifest_meta.json").read_text(encoding="utf-8"))
    tr_rows = [json.loads(l) for l in open(s8.PLATO_DIR / "passages.jsonl", encoding="utf-8") if l.strip()]
    ev_rows = [json.loads(l) for l in open(s8.PLATO_DIR / "eval_passages.jsonl", encoding="utf-8") if l.strip()]
    tr_man, ev_man, full_tr_counts, _fv, word_to_tid, _ = s8b._build_clean_excl_tok0_manifests(tr_rows, ev_rows)

    # Build symlinked cache directory wiring gemma4_e4b & llama31_8b from spec8b_bos, all others from spec8b_primary
    tmp_dir = Path(tempfile.mkdtemp(prefix="spec8b_native_links_"))
    source_mapping = {}
    try:
        for m in s8.ALL_7:
            src_name = f"spec8b_bos_{m}.npz" if m in ("gemma4_e4b", "llama31_8b") else f"spec8b_primary_{m}.npz"
            src_path = args.cache_dir / src_name
            assert src_path.exists(), f"Missing Spec 8b cache: {src_path}"
            dst_path = tmp_dir / f"spec8b_primary_{m}.npz"
            os.symlink(src_path, dst_path)
            source_mapping[m] = {
                "source_cache_basename": src_name,
                "native_bos_status_item85": "native: bos" if m in NATIVE_BOS_MODELS else "native: none",
            }
        # Copy manifest meta if referenced
        if (args.cache_dir / "spec8b_manifest_meta.json").exists():
            os.symlink(args.cache_dir / "spec8b_manifest_meta.json", tmp_dir / "spec8b_manifest_meta.json")

        native_frame = s8b._score_one_frame(
            "native", tmp_dir, tr_man, ev_man, full_tr_counts, word_to_tid, meta_all, assert_table1_parity=True
        )
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)

    # Strict Item 84f / 85 native-format BOS gate verification on the scored frame
    ft_log = native_frame["first_token_logged_by_model"]
    bos_85_audit = {}
    for m in s8.ALL_7:
        rec = ft_log[m]
        rec["source_npz"] = source_mapping[m]["source_cache_basename"]
        is_native_bos = m in NATIVE_BOS_MODELS
        n_b = int(rec["n_texts_began_with_bos"])
        n_t = int(rec["n_texts"])
        if is_native_bos and n_b < n_t:
            raise RuntimeError(f"Item 84f/85 native-BOS gate FAILED on {m}: {n_b}/{n_t}")
        bos_85_audit[m] = {
            "source_cache_basename": source_mapping[m]["source_cache_basename"],
            "native_bos_status": source_mapping[m]["native_bos_status_item85"],
            "tokenizer_bos_token_id": rec["tokenizer_bos_token_id"],
            "n_texts_began_with_bos": n_b,
            "n_texts": n_t,
            "bos_84f_85_gate_passed": True,
        }

    # Load existing Spec 8b report for side-by-side 3-frame comparison
    s8b_rep = json.loads(args.spec8b_report.read_text(encoding="utf-8"))
    prim_frame = s8b_rep["primary_frame_as_run_excl_tok0"]
    bos_frame = s8b_rep["robustness_frame_bos_prepended"]

    sum_prim = _extract_12cell_summary(prim_frame)
    sum_nat = _extract_12cell_summary(native_frame)
    sum_bos = _extract_12cell_summary(bos_frame)

    n_a_rd = sum(1 for v in sum_nat.values() if v["ridge"]["verdict_A"])
    n_b_rd = sum(1 for v in sum_nat.values() if v["ridge"]["verdict_B"])
    n_a_pr = sum(1 for v in sum_nat.values() if v["procrustes"]["verdict_A"])
    n_b_pr = sum(1 for v in sum_nat.values() if v["procrustes"]["verdict_B"])
    n_olmo_a_rd = sum(1 for v in sum_nat.values() if v["ridge"]["olmo_alone_A"])
    n_olmo_b_rd = sum(1 for v in sum_nat.values() if v["ridge"]["olmo_alone_B"])
    n_olmo_a_pr = sum(1 for v in sum_nat.values() if v["procrustes"]["olmo_alone_A"])
    n_olmo_b_pr = sum(1 for v in sum_nat.values() if v["procrustes"]["olmo_alone_B"])
    n_inv = sum(len(v["invalid_models"]) for v in sum_nat.values())

    w30_p = sum_prim["W_last_d30"]
    w30_n = sum_nat["W_last_d30"]
    w30_b = sum_bos["W_last_d30"]

    report = {
        "status": "COMPLETE",
        "exploratory_only": True,
        "item": "Item 98 (Native frame for Sec. 4.1 word positions — CPU only, zero new forward passes; any C3 sentence cites the native frame; C3 stays held)",
        "c3_note": "C3 stays held pending the author's decision; any future C3 sentence cites this native frame.",
        "native_frame_source_mapping": source_mapping,
        "bos_84f_85_audit": bos_85_audit,
        "twelve_word_cells_summary": {
            "native": sum_nat,
            "as_run_excl_tok0_from_spec8b": sum_prim,
            "bos_prepended_from_spec8b": sum_bos,
        },
        "W_last_30_ge20_rem_three_frame_headline": {
            "as_run_excl_tok0": w30_p,
            "native": w30_n,
            "bos_prepended": w30_b,
        },
        "native_frame_verdict_counts_12_word_cells": {
            "ridge_A_pass": int(n_a_rd),
            "ridge_B_pass": int(n_b_rd),
            "procrustes_A_pass": int(n_a_pr),
            "procrustes_B_pass": int(n_b_pr),
            "olmo3_7b_alone_ridge_A_pass": int(n_olmo_a_rd),
            "olmo3_7b_alone_ridge_B_pass": int(n_olmo_b_rd),
            "olmo3_7b_alone_procrustes_A_pass": int(n_olmo_a_pr),
            "olmo3_7b_alone_procrustes_B_pass": int(n_olmo_b_pr),
            "total_invalid_models_across_12_cells": int(n_inv),
            "punct_table1_max_abs_shift_rule36a": native_frame["PUNCT_30_Table1_rule36a_shift"]["max_abs_shift"],
        },
        "findings_dynamic_item99": {
            "summary": (
                f"In the native frame (gemma4_e4b & llama31_8b from spec8b_bos, mistral7b as is, "
                f"phi4_mini/olmo3_7b/qwen35_9b/inkling2_mini from spec8b_primary; zero new forward passes; "
                f"total invalid models = {n_inv}), Verdict A and Verdict B BOTH hold in {n_a_rd}/12 (A) and "
                f"{n_b_rd}/12 (B) word-position cells under Ridge, {n_a_pr}/12 (A) and {n_b_pr}/12 (B) under "
                f"Procrustes, and on olmo3_7b alone in {n_olmo_a_rd}/12 (Ridge A), {n_olmo_b_rd}/12 (Ridge B), "
                f"{n_olmo_a_pr}/12 (Procrustes A), {n_olmo_b_pr}/12 (Procrustes B). "
                f"Headline W_last 30% (>=20 rem, n={w30_n['n_tokens']} tokens, {w30_n['n_types']} types): "
                f"Ridge C5 phi4={w30_n['ridge']['C5_phi4']:.4f}, olmo={w30_n['ridge']['C5_olmo']:.4f} "
                f"(mean={w30_n['ridge']['C5_mean']:.4f}, dB={w30_n['ridge']['dB_mean']:+.5f} {w30_n['ridge']['dB_ci95']}) "
                f"vs as_run ({w30_p['ridge']['C5_phi4']:.4f}/{w30_p['ridge']['C5_olmo']:.4f}, dB={w30_p['ridge']['dB_mean']:+.5f}) "
                f"and bos_prepended ({w30_b['ridge']['C5_phi4']:.4f}/{w30_b['ridge']['C5_olmo']:.4f}, dB={w30_b['ridge']['dB_mean']:+.5f}); "
                f"Procrustes C5 phi4={w30_n['procrustes']['C5_phi4']:.4f}, olmo={w30_n['procrustes']['C5_olmo']:.4f} "
                f"(mean={w30_n['procrustes']['C5_mean']:.4f}, dB={w30_n['procrustes']['dB_mean']:+.5f} {w30_n['procrustes']['dB_ci95']}) "
                f"vs as_run ({w30_p['procrustes']['C5_phi4']:.4f}/{w30_p['procrustes']['C5_olmo']:.4f}, dB={w30_p['procrustes']['dB_mean']:+.5f}) "
                f"and bos_prepended ({w30_b['procrustes']['C5_phi4']:.4f}/{w30_b['procrustes']['C5_olmo']:.4f}, dB={w30_b['procrustes']['dB_mean']:+.5f}). "
                f"PUNCT 30% Table 1 rule-36a max shift = {native_frame['PUNCT_30_Table1_rule36a_shift']['max_abs_shift']:.5f} (C3 stays held)."
            ),
        },
        "native_frame_full": native_frame,
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "elapsed_sec": round(time.time() - t0, 2),
    }

    raw = json.dumps(report, indent=2)
    for bad in ("/Users/", "/home/", "/content/"):
        assert bad not in raw, f"Hygiene violation: {bad}"

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(raw + "\n", encoding="utf-8")
    print(f"[ITEM98 DONE] Saved -> {args.out_json} in {report['elapsed_sec']}s", flush=True)


if __name__ == "__main__":
    main()
