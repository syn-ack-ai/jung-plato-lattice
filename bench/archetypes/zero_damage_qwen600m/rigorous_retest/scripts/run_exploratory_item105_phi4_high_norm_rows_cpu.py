#!/usr/bin/env python3
"""
Exploratory Item 105 — Phi-4-mini High-Norm PUNCT Rows Audit (CPU Only, Counts & Non-Text Metadata Only).

Protocol (Referee Note Item 105):
  For the Phi-4-mini PUNCT rows above 5x median norm in the Spec 8b primary frame
  (29 train + 1 eval at 30% depth; 27 train + 1 eval at 50% depth; also checking 70% & 85%):
    - exact token id and decoded punctuation class (zero passage text),
    - token position index within the passage,
    - whether it is the first read point of its passage (`read_pt_idx == 0`),
    - number of distinct passages and domain counts,
    - whether the same rows are the outliers across 30% and 50% depths (exact row-index overlap),
    - exact L2 norm ratio to the depth's median norm for each row.
  Enforces Item 99 dynamic findings hygiene and zero passage text storage.
"""
import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import sys
import time

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
RIG_DIR = SCRIPT_DIR.parent
JPL_V4 = RIG_DIR / "v4_reasoning_unlock"
REPO_ROOT = SCRIPT_DIR.parents[4]
SYS_ROOT = Path(os.environ.get("SYSTEMONE_ROOT", str(REPO_ROOT.parent)))
FLUENT_DIR = REPO_ROOT / "bench" / "archetypes" / "fluent"

for _p in (str(SCRIPT_DIR), str(FLUENT_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import plato_data as pd_mod  # noqa: E402
import run_exploratory_spec8_sec41_word_positions_mlx_cpu as s8  # noqa: E402
import run_exploratory_spec8b_clean_word_positions_mlx_cpu as s8b  # noqa: E402

PHI4_MODEL_ID = "mlx-community/Phi-4-mini-instruct-4bit"
ROW_EXCL_MULT = 5.0


def _classify_decoded_token(tok_str: str) -> str:
    s = tok_str.strip()
    if s == "":
        if "\n" in tok_str:
            return "newline_whitespace"
        return "whitespace"
    if s in (".", ".,", ".'", '."', ".)"):
        return f"period({s})"
    if s == ",":
        return "comma(,)"
    if s == ";":
        return "semicolon(;)"
    if s == ":":
        return "colon(:)"
    if s == "!":
        return "exclamation(!)"
    if s == "?":
        return "question(?)"
    if all(not ch.isalnum() for ch in s):
        return f"punct_other({s})"
    if s[-1] in ".,;:!?\"')]}":
        return f"word_plus_punct(end={s[-1]})"
    return "alnum_non_punct"


def _slice_p(arr: np.ndarray, cnt: np.ndarray, ok: np.ndarray, keep: np.ndarray) -> np.ndarray:
    out = []
    cur = 0
    for i in range(len(ok)):
        c = int(cnt[i])
        if ok[i]:
            if keep[i]:
                out.append(arr[cur : cur + c])
            cur += c
    return np.concatenate(out, axis=0).astype(np.float64)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--cache-dir",
        type=Path,
        default=SYS_ROOT / "exp_spec8b_clean_word_positions_cache",
    )
    ap.add_argument(
        "--out-json",
        type=Path,
        default=JPL_V4 / "exploratory_item105_phi4_high_norm_rows_report.json",
    )
    args = ap.parse_args()
    t0 = time.time()

    from transformers import AutoTokenizer

    tr_rows = [json.loads(l) for l in open(s8.PLATO_DIR / "passages.jsonl", encoding="utf-8") if l.strip()]
    ev_rows = [json.loads(l) for l in open(s8.PLATO_DIR / "eval_passages.jsonl", encoding="utf-8") if l.strip()]
    tr_man, ev_man, _full_tr_counts, _fv, _w2t, _ = s8b._build_clean_excl_tok0_manifests(tr_rows, ev_rows)

    raw = {m: np.load(args.cache_dir / f"spec8b_primary_{m}.npz") for m in s8.ALL_7}
    p_ok_tr = np.ones(len(tr_man), dtype=bool)
    p_ok_ev = np.ones(len(ev_man), dtype=bool)
    for m in s8.ALL_7:
        p_ok_tr &= raw[m]["tr_p_ok"].astype(bool)
        p_ok_ev &= raw[m]["ev_p_ok"].astype(bool)

    phi_tok = AutoTokenizer.from_pretrained(PHI4_MODEL_ID)

    def _build_punct_row_meta(man_rows, raw_phi, ok_mask, split_name: str):
        """Reconstruct exact per-row (passage_idx, domain, read_pt_idx, tok_pos, tok_id, decoded_class)
        aligned 1-to-1 with _slice_p(raw['phi4_mini']['{split}_punct_{d}'], ...)."""
        cnt_arr = raw_phi[f"{split_name}_p_cnt"]
        rows_meta = []
        for pi, r in enumerate(man_rows):
            if not ok_mask[pi]:
                continue
            expected_c = int(cnt_arr[pi])
            segs = r["segs"]
            ids, pts = pd_mod.boundary_token_indices(lambda s: pd_mod._text_ids_mlx(phi_tok, s), segs)
            assert len(pts) == expected_c == len(segs), (
                f"Alignment mismatch {split_name} pi={pi}: len(pts)={len(pts)} vs cnt={expected_c} vs segs={len(segs)}"
            )
            for rpi, (pos, seg) in enumerate(zip(pts, segs)):
                tid = int(ids[pos])
                tok_str = phi_tok.decode([tid], skip_special_tokens=False)
                tail_char = seg.rstrip()[-1] if seg.rstrip() else ""
                rows_meta.append({
                    "row_idx": len(rows_meta),
                    "passage_idx": int(pi),
                    "domain": str(r["domain"]),
                    "n_tokens_in_passage": int(len(ids)),
                    "n_read_pts_in_passage": int(expected_c),
                    "read_pt_idx_in_passage": int(rpi),
                    "is_first_read_pt": bool(rpi == 0),
                    "tok_pos_in_passage": int(pos),
                    "tok_id": tid,
                    "decoded_punct_class": _classify_decoded_token(tok_str),
                    "seg_tail_punct_class": _classify_decoded_token(tail_char),
                })
        return rows_meta

    tr_meta = _build_punct_row_meta(tr_man, raw["phi4_mini"], p_ok_tr, "tr")
    ev_meta = _build_punct_row_meta(ev_man, raw["phi4_mini"], p_ok_ev, "ev")
    print(f"[ITEM105] Reconstructed exact PUNCT row meta: train={len(tr_meta)}, eval={len(ev_meta)}", flush=True)

    by_split_depth = {}
    outlier_sets = {}
    for split_name, meta_list, ok_mask in (("train", tr_meta, p_ok_tr), ("eval", ev_meta, p_ok_ev)):
        pfx = "tr" if split_name == "train" else "ev"
        by_split_depth[split_name] = {}
        outlier_sets[split_name] = {}
        for dep in s8.DEPTHS:
            X = _slice_p(
                raw["phi4_mini"][f"{pfx}_punct_{dep}"],
                raw["phi4_mini"][f"{pfx}_p_cnt"],
                raw["phi4_mini"][f"{pfx}_p_ok"],
                ok_mask,
            )
            assert X.shape[0] == len(meta_list)
            norms = np.linalg.norm(X, axis=1)
            med = float(np.median(norms))
            thr = ROW_EXCL_MULT * med
            bad_idxs = np.nonzero(norms > thr)[0].tolist()
            outlier_sets[split_name][dep] = set(bad_idxs)

            rows_out = []
            for ri in sorted(bad_idxs, key=lambda idx: -float(norms[idx])):
                rec = dict(meta_list[ri])
                rec["l2_norm"] = round(float(norms[ri]), 4)
                rec["ratio_to_median"] = round(float(norms[ri] / med), 4)
                rows_out.append(rec)

            distinct_passages = sorted({r["passage_idx"] for r in rows_out})
            n_first_rp = sum(1 for r in rows_out if r["is_first_read_pt"])
            tok_pos_counts = dict(sorted(Counter(r["tok_pos_in_passage"] for r in rows_out).items()))
            tok_id_counts = dict(sorted(Counter(r["tok_id"] for r in rows_out).items()))
            class_counts = dict(sorted(Counter(r["decoded_punct_class"] for r in rows_out).items(), key=lambda kv: (-kv[1], kv[0])))
            dom_counts = dict(sorted(Counter(r["domain"] for r in rows_out).items(), key=lambda kv: (-kv[1], kv[0])))
            rp_idx_counts = dict(sorted(Counter(r["read_pt_idx_in_passage"] for r in rows_out).items()))

            by_split_depth[split_name][f"depth_{dep}"] = {
                "n_total_rows": int(len(norms)),
                "median_norm": round(med, 4),
                "threshold_5x_median": round(thr, 4),
                "n_outliers_gt_5x_median": int(len(bad_idxs)),
                "n_distinct_passages": int(len(distinct_passages)),
                "n_first_read_point_of_passage": int(n_first_rp),
                "frac_first_read_point": round(float(n_first_rp / len(bad_idxs)), 5) if bad_idxs else None,
                "ratio_to_median_min": round(float(min(r["ratio_to_median"] for r in rows_out)), 4) if rows_out else None,
                "ratio_to_median_median": round(float(np.median([r["ratio_to_median"] for r in rows_out])), 4) if rows_out else None,
                "ratio_to_median_max": round(float(max(r["ratio_to_median"] for r in rows_out)), 4) if rows_out else None,
                "by_decoded_punct_class": class_counts,
                "by_tok_id": {str(k): int(v) for k, v in tok_id_counts.items()},
                "by_tok_pos_in_passage": {str(k): int(v) for k, v in tok_pos_counts.items()},
                "by_read_pt_idx_in_passage": {str(k): int(v) for k, v in rp_idx_counts.items()},
                "by_domain": dom_counts,
                "outlier_rows": rows_out,
            }
            print(
                f"  [ITEM105 {split_name:5s} d={dep:2d}%] n_gt5x={len(bad_idxs):2d}/{len(norms)} | "
                f"passages={len(distinct_passages):2d} | first_rp={n_first_rp}/{len(bad_idxs)} | "
                f"pos_hist={tok_pos_counts} | classes={class_counts}",
                flush=True,
            )

    # Exact overlap between 30% and 50% (and all 4 depths)
    overlap = {}
    for split_name in ("train", "eval"):
        s30 = outlier_sets[split_name][30]
        s50 = outlier_sets[split_name][50]
        s70 = outlier_sets[split_name][70]
        s85 = outlier_sets[split_name][85]
        inter = sorted(s30 & s50)
        only30 = sorted(s30 - s50)
        only50 = sorted(s50 - s30)
        union = sorted(s30 | s50)
        overlap[split_name] = {
            "n_d30": len(s30),
            "n_d50": len(s50),
            "n_d70": len(s70),
            "n_d85": len(s85),
            "n_intersection_d30_d50": len(inter),
            "n_union_d30_d50": len(union),
            "jaccard_d30_d50": round(float(len(inter) / max(1, len(union))), 5),
            "d50_subset_of_d30": bool(s50.issubset(s30)),
            "d30_subset_of_d50": bool(s30.issubset(s50)),
            "intersection_row_idxs": inter,
            "only_d30_row_idxs": only30,
            "only_d50_row_idxs": only50,
        }

    tr30 = by_split_depth["train"]["depth_30"]
    ev30 = by_split_depth["eval"]["depth_30"]
    tr50 = by_split_depth["train"]["depth_50"]
    ev50 = by_split_depth["eval"]["depth_50"]
    ov_tr = overlap["train"]
    ov_ev = overlap["eval"]

    findings_dynamic = [
        (
            f"Phi-4-mini PUNCT >5x median counts (primary frame, native no-BOS): "
            f"30% = {tr30['n_outliers_gt_5x_median']} train ({tr30['n_distinct_passages']} distinct passages, "
            f"median norm {tr30['median_norm']}, ratios {tr30['ratio_to_median_min']}x-{tr30['ratio_to_median_max']}x) "
            f"+ {ev30['n_outliers_gt_5x_median']} eval ({ev30['n_distinct_passages']} passage, "
            f"ratio {ev30['ratio_to_median_max']}x); "
            f"50% = {tr50['n_outliers_gt_5x_median']} train ({tr50['n_distinct_passages']} distinct passages, "
            f"ratios {tr50['ratio_to_median_min']}x-{tr50['ratio_to_median_max']}x) "
            f"+ {ev50['n_outliers_gt_5x_median']} eval (ratio {ev50['ratio_to_median_max']}x); "
            f"70% = {ov_tr['n_d70']} train + {ov_ev['n_d70']} eval; 85% = {ov_tr['n_d85']} train + {ov_ev['n_d85']} eval."
        ),
        (
            f"Depth overlap (30% vs 50%): train intersection = {ov_tr['n_intersection_d30_d50']} of "
            f"{ov_tr['n_d30']} (30%) and {ov_tr['n_d50']} (50%), Jaccard = {ov_tr['jaccard_d30_d50']} "
            f"(d50 subset of d30: {ov_tr['d50_subset_of_d30']}); "
            f"eval intersection = {ov_ev['n_intersection_d30_d50']} of {ov_ev['n_d30']} and {ov_ev['n_d50']}."
        ),
        (
            f"Position & first-read-point concentration at 30% train ({tr30['n_outliers_gt_5x_median']} rows): "
            f"{tr30['n_first_read_point_of_passage']}/{tr30['n_outliers_gt_5x_median']} are the first read point "
            f"of their passage; token position histogram = {tr30['by_tok_pos_in_passage']}; "
            f"decoded class counts = {tr30['by_decoded_punct_class']}; domain counts = {tr30['by_domain']}."
        ),
    ]

    report = {
        "status": "COMPLETE",
        "exploratory_only": True,
        "item": "Item 105 — Phi-4-mini High-Norm PUNCT Rows (>5x median) Audit (CPU Only, Counts & Non-Text Metadata)",
        "zero_passage_text_stored": True,
        "source_cache": "spec8b_primary_phi4_mini.npz",
        "threshold_multiplier_over_median": ROW_EXCL_MULT,
        "depth_overlap_30_vs_50": overlap,
        "by_split_and_depth": by_split_depth,
        "findings_dynamic_item99": findings_dynamic,
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "elapsed_sec": round(time.time() - t0, 2),
    }

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"[ITEM105 DONE] Saved -> {args.out_json} in {report['elapsed_sec']}s", flush=True)


if __name__ == "__main__":
    main()
