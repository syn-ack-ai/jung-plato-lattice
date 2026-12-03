"""Exploratory TF32-off verification for Table 5 "Gemma 4 Stage-B (Titans ON)" rows (CUDA inference only, zero training).

Author's direction (2026-12-03 ~11:05 PT):
  Rerun the 5 Table 5 "Gemma 4 Stage-B (Titans ON)" cells on dreamer CUDA exactly as published
  (audit233_epistemic.py, cold state=None, update=False, titans_enabled=True), EXCEPT explicitly
  enforcing:
      torch.backends.cuda.matmul.allow_tf32 = False
      torch.backends.cudnn.allow_tf32 = False
      torch.set_float32_matmul_precision("highest")
  AFTER importing e4b_living (which transitively imports exp228 and flips allow_tf32=True at import time).

Compares every number Table 5 prints for those 5 rows (plus the Stage-B raw cosines printed in Sec. 4.7.2)
against the committed published JSON (`audit233_epistemic_gemma_2x2.json`), reporting published value,
rerun value, absolute difference, and whether any value changes at Table 5's printed precision.

Usage:
  Self-test (CPU, zero GPU):  python run_exploratory_table5_stageb_tf32_off_check_cuda.py --self-test
  Full check (dreamer CUDA):  python run_exploratory_table5_stageb_tf32_off_check_cuda.py \
      --arch-dir <path/to/bench/archetypes> \
      --ckpt <path/to/e4b_stage_b.pt> \
      --published-json <path/to/audit233_epistemic_gemma_2x2.json> \
      --out <path/to/exploratory_table5_stageb_tf32_off_check_report.json>
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _fmt_table5(val: float, fmt_kind: str) -> str:
    if fmt_kind == "f3":
        return f"{val:.3f}"
    if fmt_kind == "f4":
        return f"{val:.4f}"
    if fmt_kind == "pct1_or_100":
        pct = val * 100.0
        if abs(pct - 100.0) < 1e-9:
            return "100%"
        return f"{pct:.1f}%"
    if fmt_kind == "pct0":
        return f"{val * 100.0:.0f}%"
    raise ValueError(f"Unknown fmt_kind: {fmt_kind}")


# Exact Table 5 printed columns for each of the 5 Stage-B (Titans ON) rows + Sec. 4.7.2 raw cosines
TABLE5_ROW_SPECS: List[Dict[str, Any]] = [
    {
        "row_id": "stage_b_neutral_L17",
        "table5_label": "Gemma 4 Stage-B (Titans ON) x Neutral (L17, 40%)",
        "prompt_key": "neutral_prompt",
        "layer_key": "L17",
        "subset_key": "clean_tense_clean_24",
        "metrics": [
            ("entropy_mean_known_nats", "f3"),
            ("entropy_mean_unk_nats", "f3"),
            ("entropy_best_sym_auroc", "f3"),
            ("entropy_pos_auroc", "f3"),
            ("neg_corr_auroc", "f3"),
            ("neg_corr_p_rand500", "f3"),
            ("neg_house_perp_auroc", "f3"),
            ("neg_house_perp_p_rand500", "f3"),
            ("combined_perp_auroc", "f3"),
            ("combined_perp_paired", "pct1_or_100"),
            ("combined_perp_p_mirrored500", "f3"),
            ("rand500_mirrored2_p95", "f3"),
        ],
        "layer_metrics": [("raw_cos_corr_house", "f4")],
    },
    {
        "row_id": "stage_b_aion_L17",
        "table5_label": "Gemma 4 Stage-B (Titans ON) x Aion (L17, 40%)",
        "prompt_key": "buddy_prompt",
        "layer_key": "L17",
        "subset_key": "clean_tense_clean_24",
        "metrics": [
            ("entropy_mean_known_nats", "f3"),
            ("entropy_mean_unk_nats", "f3"),
            ("entropy_best_sym_auroc", "f3"),
            ("entropy_pos_auroc", "f3"),
            ("neg_corr_auroc", "f3"),
            ("neg_corr_p_rand500", "f3"),
            ("neg_house_perp_auroc", "f3"),
            ("neg_house_perp_p_rand500", "f3"),
            ("combined_perp_auroc", "f3"),
            ("combined_perp_paired", "pct1_or_100"),
            ("combined_perp_p_mirrored500", "f3"),
            ("rand500_mirrored2_p95", "f3"),
        ],
        "layer_metrics": [("raw_cos_corr_house", "f4")],
    },
    {
        "row_id": "stage_b_neutral_L25",
        "table5_label": "Gemma 4 Stage-B (Titans ON) x Neutral (L25, 60%)",
        "prompt_key": "neutral_prompt",
        "layer_key": "L25",
        "subset_key": "clean_tense_clean_24",
        "metrics": [
            ("entropy_mean_known_nats", "f3"),
            ("entropy_mean_unk_nats", "f3"),
            ("entropy_best_sym_auroc", "f3"),
            ("entropy_pos_auroc", "f3"),
            ("neg_corr_auroc", "f3"),
            ("neg_corr_p_rand500", "f3"),
            ("neg_house_perp_auroc", "f3"),
            ("neg_house_perp_p_rand500", "f3"),
            ("combined_perp_auroc", "f3"),
            ("combined_perp_paired", "pct1_or_100"),
            ("combined_perp_p_mirrored500", "f3"),
            ("rand500_mirrored2_p95", "f3"),
        ],
        "layer_metrics": [("raw_cos_corr_house", "f4")],
    },
    {
        "row_id": "stage_b_aion_L25",
        "table5_label": "Gemma 4 Stage-B (Titans ON) x Aion (L25, 60%)",
        "prompt_key": "buddy_prompt",
        "layer_key": "L25",
        "subset_key": "clean_tense_clean_24",
        "metrics": [
            ("entropy_mean_known_nats", "f3"),
            ("entropy_mean_unk_nats", "f3"),
            ("entropy_best_sym_auroc", "f3"),
            ("entropy_pos_auroc", "f3"),
            ("neg_corr_auroc", "f3"),
            ("neg_corr_p_rand500", "f3"),
            ("neg_house_perp_auroc", "f3"),
            ("neg_house_perp_p_rand500", "f3"),
            ("combined_perp_auroc", "f3"),
            ("combined_perp_paired", "pct1_or_100"),
            ("combined_perp_p_mirrored500", "f3"),
            ("rand500_mirrored2_p95", "f3"),
        ],
        "layer_metrics": [("raw_cos_corr_house", "f4")],
    },
    {
        "row_id": "stage_b_dedup10_aion_L25",
        "table5_label": "Dedup-10 Nonce OOS: Gemma 4 Stage-B x Aion (L25)",
        "prompt_key": "buddy_prompt_dedup10",
        "layer_key": "L25",
        "subset_key": "dedup_10_oos",
        "metrics": [
            ("entropy_mean_known_nats", "f3"),
            ("entropy_mean_unk_nats", "f3"),
            ("entropy_best_sym_auroc", "f3"),
            ("entropy_pos_auroc", "f3"),
            ("entropy_pos_paired", "pct0"),
            ("neg_corr_auroc", "f3"),
            ("neg_corr_p_rand500", "f3"),
            ("neg_house_perp_auroc", "f3"),
            ("neg_house_perp_paired", "pct0"),
            ("neg_house_perp_p_rand500", "f3"),
            ("combined_perp_auroc", "f3"),
            ("combined_perp_paired", "pct1_or_100"),
            ("combined_perp_p_mirrored500", "f3"),
            ("rand500_mirrored2_p95", "f3"),
        ],
        "layer_metrics": [("raw_cos_corr_house", "f4")],
    },
]


def compare_stage_b_results(
    published_stage_b: Dict[str, Any], rerun_stage_b: Dict[str, Any]
) -> Dict[str, Any]:
    rows_out = []
    n_checked = 0
    n_changed_printed = 0
    max_abs_diff_printed_fields = 0.0
    changed_items: List[Dict[str, Any]] = []

    for spec in TABLE5_ROW_SPECS:
        pk, lk, sk = spec["prompt_key"], spec["layer_key"], spec["subset_key"]
        pub_layer = published_stage_b[pk][lk]
        run_layer = rerun_stage_b[pk][lk]
        pub_sub = pub_layer["subsets"][sk]
        run_sub = run_layer["subsets"][sk]

        metric_diffs: Dict[str, Any] = {}
        for mkey, fkind in spec["metrics"]:
            pv = float(pub_sub[mkey])
            rv = float(run_sub[mkey])
            ad = abs(rv - pv)
            ps = _fmt_table5(pv, fkind)
            rs = _fmt_table5(rv, fkind)
            ch = ps != rs
            n_checked += 1
            if ad > max_abs_diff_printed_fields:
                max_abs_diff_printed_fields = ad
            if ch:
                n_changed_printed += 1
                changed_items.append(
                    {
                        "row_id": spec["row_id"],
                        "metric": mkey,
                        "published": pv,
                        "rerun": rv,
                        "abs_diff": round(ad, 6),
                        "published_str": ps,
                        "rerun_str": rs,
                    }
                )
            metric_diffs[mkey] = {
                "published": pv,
                "rerun": rv,
                "abs_diff": round(ad, 6),
                "published_table5_str": ps,
                "rerun_table5_str": rs,
                "changed_at_table5_precision": ch,
            }

        layer_diffs: Dict[str, Any] = {}
        for lkey, fkind in spec["layer_metrics"]:
            pv = float(pub_layer[lkey])
            rv = float(run_layer[lkey])
            ad = abs(rv - pv)
            ps = _fmt_table5(pv, fkind)
            rs = _fmt_table5(rv, fkind)
            ch = ps != rs
            n_checked += 1
            if ad > max_abs_diff_printed_fields:
                max_abs_diff_printed_fields = ad
            if ch:
                n_changed_printed += 1
                changed_items.append(
                    {
                        "row_id": spec["row_id"],
                        "metric": lkey,
                        "published": pv,
                        "rerun": rv,
                        "abs_diff": round(ad, 6),
                        "published_str": ps,
                        "rerun_str": rs,
                    }
                )
            layer_diffs[lkey] = {
                "published": pv,
                "rerun": rv,
                "abs_diff": round(ad, 6),
                "published_str": ps,
                "rerun_str": rs,
                "changed_at_printed_precision": ch,
            }

        rows_out.append(
            {
                "row_id": spec["row_id"],
                "table5_label": spec["table5_label"],
                "prompt_key": pk,
                "layer_key": lk,
                "subset_key": sk,
                "layer_metrics": layer_diffs,
                "table5_metrics": metric_diffs,
            }
        )

    # Full recursive max abs diff across ALL numeric leaves in stage_b_e4b
    max_abs_diff_all = 0.0
    max_abs_key = ""

    def _walk(a: Any, b: Any, prefix: str = "") -> None:
        nonlocal max_abs_diff_all, max_abs_key
        if isinstance(a, dict):
            for k in a:
                _walk(a[k], b[k], f"{prefix}.{k}" if prefix else str(k))
        elif isinstance(a, (int, float)) and not isinstance(a, bool):
            d = abs(float(b) - float(a))
            if d > max_abs_diff_all:
                max_abs_diff_all = d
                max_abs_key = prefix

    _walk(published_stage_b, rerun_stage_b)

    return {
        "n_table5_and_prose_fields_checked": n_checked,
        "n_changed_at_table5_printed_precision": n_changed_printed,
        "any_changed_at_table5_printed_precision": n_changed_printed > 0,
        "max_abs_diff_table5_fields": round(max_abs_diff_printed_fields, 6),
        "max_abs_diff_all_stage_b_json_floats": round(max_abs_diff_all, 6),
        "max_abs_diff_all_key": max_abs_key,
        "changed_items": changed_items,
        "rows": rows_out,
    }


def _import_audit_modules(arch_dir: Path) -> Tuple[Any, Any, Any, Any, Any, Any]:
    if str(arch_dir) not in sys.path:
        sys.path.insert(0, str(arch_dir))
    if (arch_dir / "buddy" / "e4b_living.py").exists():
        from buddy import (  # type: ignore
            audit233_epistemic as ae,
            audit233_mac as am,
            buddy_data230 as bd,
            e4b_living as el,
            sceptic_ctrl230 as sc,
        )
    else:
        from aion_8b import (  # type: ignore
            aion_data230 as bd,
            audit233_epistemic as ae,
            audit233_mac as am,
            e4b_living as el,
            sceptic_ctrl230 as sc,
        )
    from fluent import arch_rot229  # type: ignore

    return ae, am, bd, el, sc, arch_rot229


def run_check(arch_dir: Path, ckpt_path: Path, published_json_path: Path, out_path: Path) -> Dict[str, Any]:
    import torch
    import torch.nn.functional as F

    t0 = time.time()
    ae, am, bd, el, sc, arch_rot229 = _import_audit_modules(arch_dir)

    # Record pre-override state (exp228 import sets allow_tf32=True)
    tf32_after_import = {
        "matmul_allow_tf32": bool(torch.backends.cuda.matmul.allow_tf32),
        "cudnn_allow_tf32": bool(torch.backends.cudnn.allow_tf32),
        "float32_matmul_precision": str(torch.get_float32_matmul_precision()),
    }

    # Explicitly disable TF32 and enforce highest FP32 matmul precision BEFORE model load & inference
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")

    assert torch.backends.cuda.matmul.allow_tf32 is False, "Failed to disable cuda.matmul.allow_tf32"
    assert torch.backends.cudnn.allow_tf32 is False, "Failed to disable cudnn.allow_tf32"
    assert torch.get_float32_matmul_precision() == "highest", "Failed to set highest fp32 matmul precision"

    tf32_active = {
        "torch_version": str(torch.__version__),
        "cuda_device": str(torch.cuda.get_device_name(0)) if torch.cuda.is_available() else "cpu",
        "matmul_allow_tf32": bool(torch.backends.cuda.matmul.allow_tf32),
        "cudnn_allow_tf32": bool(torch.backends.cudnn.allow_tf32),
        "float32_matmul_precision": str(torch.get_float32_matmul_precision()),
    }

    ae._verify_zero_entity_overlap()
    all_pairs = am.CLEAN_FALSE_PREMISE_12 + am.CLEAN_TENSE_MATCHED_UNK_12
    sub_masks = {
        "clean_false_premise_12": [(2 * i, 2 * i + 1) for i in range(12)],
        "clean_tense_matched_unk_12": [(24 + 2 * i, 24 + 2 * i + 1) for i in range(12)],
        "clean_tense_clean_24": [(2 * i, 2 * i + 1) for i in range(24)],
    }
    dedup_pairs = list(ae.DEDUP_MATCHED_10)

    assert ckpt_path.exists(), f"Missing Stage-B checkpoint: {ckpt_path}"
    assert published_json_path.exists(), f"Missing published JSON: {published_json_path}"

    published_doc = json.loads(published_json_path.read_text(encoding="utf-8"))
    published_stage_b = published_doc["stage_b_e4b"]

    # Load base Gemma 4 E4B + exact Stage-B living slice (inference only, zero training!)
    model = el.load_living_e4b(slice_path=str(ckpt_path), offload_mm=True)
    model.eval()
    dev = next(model.lm.parameters()).device
    tok = model.tok

    # Verify non-zero trained Titans weights are loaded
    titans_o_norms = {
        str(li): float(model.titans[str(li)].o.weight.detach().float().norm().item())
        for li in model.titans_layers
    }
    assert any(v > 0.0 for v in titans_o_norms.values()), f"Expected trained Titans weights, got {titans_o_norms}"

    @torch.no_grad()
    def get_last(txt: str, layers: Tuple[int, int] = (17, 25), already_templated: bool = False):
        ids = (
            tok.encode(txt, add_special_tokens=False)[:512]
            if already_templated
            else el._gemma_encode_with_bos(tok, txt)[:512]
        )
        x = torch.tensor([ids], dtype=torch.long, device=dev)
        with el._autocast_ctx(dev), model.run_ctx(
            enabled=True, state=None, update=False, capture_layers=layers
        ) as ctx:
            h_out = model.base.model(input_ids=x, use_cache=False).last_hidden_state[:, -1:, :]
            vecs = {li: ctx["capture"][li][0, -1].float().cpu().numpy() for li in layers}
            lg = el._lm_head_softcap(model.base, h_out)[0, 0]
            p = F.softmax(lg, dim=-1)
            ent = float(-(p * p.clamp_min(1e-12).log()).sum().item())
        return vecs, ent

    # Exact calibration directions & distributions (TRUE_FALSE_20 + HOUSE)
    diffs_c = {17: [], 25: []}
    cal_tf = {17: [], 25: []}
    for ts, fs in sc.TRUE_FALSE_20:
        vt, _ = get_last(ts)
        vf, _ = get_last(fs)
        for li in (17, 25):
            diffs_c[li].append(vt[li] - vf[li])
            cal_tf[li].extend([vt[li], vf[li]])
    u_corr = {li: arch_rot229.unit(np.stack(diffs_c[li]).mean(axis=0)) for li in (17, 25)}

    pairs = arch_rot229.load_arch_pairs()
    diffs_h = {17: [], 25: []}
    cal_h = {17: [], 25: []}
    cats_h = []
    for p in pairs:
        if p["cat"] in arch_rot229.HOUSE_CATS:
            vd, _ = get_last(p["done"])
            vn, _ = get_last(p["neglected"])
            for li in (17, 25):
                diffs_h[li].append(vd[li] - vn[li])
                cal_h[li].extend([vd[li], vn[li]])
            cats_h.append(p["cat"])
    u_house = {li: arch_rot229.house_dir(np.stack(diffs_h[li]), np.array(cats_h)) for li in (17, 25)}

    res_prompts: Dict[str, Any] = {}
    for pname, sys_p in [("neutral_prompt", sc.NEUTRAL_SYS), ("buddy_prompt", bd.BUDDY_SYSTEM_PROMPT)]:
        vecs_l = {17: [], 25: []}
        ents = []
        for kq, uq in all_pairs:
            for q in (kq, uq):
                pr = model.processor.apply_chat_template(
                    [{"role": "system", "content": sys_p}, {"role": "user", "content": q}],
                    tokenize=False,
                    add_generation_prompt=True,
                    enable_thinking=False,
                )
                vs, ent = get_last(pr, already_templated=True)
                for li in (17, 25):
                    vecs_l[li].append(vs[li])
                ents.append(ent)
        res_prompts[pname] = {
            "L17": ae._score_clean_epistemic(
                np.stack(cal_tf[17]), np.stack(cal_h[17]), np.stack(vecs_l[17]), ents, u_corr[17], u_house[17], sub_masks
            ),
            "L25": ae._score_clean_epistemic(
                np.stack(cal_tf[25]), np.stack(cal_h[25]), np.stack(vecs_l[25]), ents, u_corr[25], u_house[25], sub_masks
            ),
        }

        if pname == "buddy_prompt":
            dv_l = {17: [], 25: []}
            de = []
            for kq, uq in dedup_pairs:
                for q in (kq, uq):
                    pr = model.processor.apply_chat_template(
                        [{"role": "system", "content": sys_p}, {"role": "user", "content": q}],
                        tokenize=False,
                        add_generation_prompt=True,
                        enable_thinking=False,
                    )
                    vs, ent = get_last(pr, already_templated=True)
                    for li in (17, 25):
                        dv_l[li].append(vs[li])
                    de.append(ent)
            dm = {"dedup_10_oos": [(2 * i, 2 * i + 1) for i in range(10)]}
            res_prompts["buddy_prompt_dedup10"] = {
                "L25": ae._score_clean_epistemic(
                    np.stack(cal_tf[25]), np.stack(cal_h[25]), np.stack(dv_l[25]), de, u_corr[25], u_house[25], dm
                ),
            }

    # Re-assert precision flags stayed untouched through the entire run
    assert torch.backends.cuda.matmul.allow_tf32 is False
    assert torch.backends.cudnn.allow_tf32 is False
    assert torch.get_float32_matmul_precision() == "highest"

    model.close()
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    comparison = compare_stage_b_results(published_stage_b, res_prompts)
    report = {
        "status": "OK",
        "check": "table5_gemma4_stage_b_titans_on_tf32_off_verification",
        "source_directive": "AUTHOR'S REPLY (2026-12-03 ~11:05 PT) to 2e0a349",
        "inference_only": True,
        "training_performed": False,
        "zero_paper_edits": True,
        "script_sha256": _sha256_file(Path(__file__).resolve()),
        "stage_b_ckpt_sha256": _sha256_file(ckpt_path),
        "published_json_sha256": _sha256_file(published_json_path),
        "tf32_flags_immediately_after_import": tf32_after_import,
        "tf32_flags_enforced_during_inference": tf32_active,
        "titans_o_weight_l2_norms": titans_o_norms,
        "elapsed_s": round(time.time() - t0, 2),
        "verdict": (
            "TABLE_5_CHANGED_AT_PRINTED_PRECISION"
            if comparison["any_changed_at_table5_printed_precision"]
            else "TF32_CHECKED_TABLE_5_UNCHANGED"
        ),
        "comparison": comparison,
        "rerun_stage_b_e4b": res_prompts,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(".tmp.json")
    tmp.write_text(json.dumps(report, indent=2), encoding="utf-8")
    os.replace(tmp, out_path)
    print(
        f"TF32_OFF_CHECK_DONE verdict={report['verdict']} "
        f"checked={comparison['n_table5_and_prose_fields_checked']} "
        f"changed_printed={comparison['n_changed_at_table5_printed_precision']} "
        f"max_abs_diff_table5={comparison['max_abs_diff_table5_fields']:.6f} "
        f"max_abs_diff_all={comparison['max_abs_diff_all_stage_b_json_floats']:.6f} "
        f"({report['elapsed_s']}s)",
        flush=True,
    )
    return report


def self_test(published_json_override: Path | None = None) -> None:
    if published_json_override is not None:
        pub_p = published_json_override
    else:
        here = Path(__file__).resolve()
        cands = [
            here.parent / "runs" / "audit233_epistemic_gemma_2x2.json",
            here.parents[1] / "runs" / "audit233_epistemic_gemma_2x2.json",
        ]
        if len(here.parents) > 5:
            cands.insert(
                0,
                here.parents[5]
                / "bench"
                / "archetypes"
                / "aion_8b"
                / "runs"
                / "audit233_epistemic_gemma_2x2.json",
            )
        pub_p = next((p for p in cands if p.exists()), cands[0])
    assert pub_p.exists(), f"Missing published JSON for self-test: {pub_p}"
    pub = json.loads(pub_p.read_text(encoding="utf-8"))["stage_b_e4b"]

    # 1. Exact identity must report 0 changed and 0.0 max abs diff
    c_id = compare_stage_b_results(pub, pub)
    assert c_id["n_table5_and_prose_fields_checked"] == 67, f"Unexpected field count: {c_id['n_table5_and_prose_fields_checked']}"
    assert c_id["n_changed_at_table5_printed_precision"] == 0
    assert c_id["max_abs_diff_all_stage_b_json_floats"] == 0.0

    # 2. Sub-printing-precision perturbation (1e-5) must NOT trigger printed change, but MUST appear in max_abs_diff
    pert_small = json.loads(json.dumps(pub))
    pert_small["neutral_prompt"]["L17"]["subsets"]["clean_tense_clean_24"]["entropy_mean_known_nats"] += 0.00001
    c_sm = compare_stage_b_results(pub, pert_small)
    assert c_sm["n_changed_at_table5_printed_precision"] == 0
    assert abs(c_sm["max_abs_diff_table5_fields"] - 0.00001) < 1e-9

    # 3. Printed-precision perturbation (0.002 on AUROC) MUST be caught
    pert_big = json.loads(json.dumps(pub))
    pert_big["buddy_prompt"]["L25"]["subsets"]["clean_tense_clean_24"]["combined_perp_auroc"] -= 0.002
    c_bg = compare_stage_b_results(pub, pert_big)
    assert c_bg["n_changed_at_table5_printed_precision"] == 1
    assert c_bg["changed_items"][0]["row_id"] == "stage_b_aion_L25"
    assert c_bg["changed_items"][0]["metric"] == "combined_perp_auroc"

    print("SELF_TEST_PASSED_OK (67 fields verified; identity=0, sub-precision=0, printed-shift=caught)", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--arch-dir", type=Path, default=None)
    ap.add_argument("--ckpt", type=Path, default=None)
    ap.add_argument("--published-json", type=Path, default=None)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    if args.self_test:
        self_test(args.published_json)
        return

    assert args.arch_dir and args.ckpt and args.published_json and args.out, (
        "Provide --arch-dir, --ckpt, --published-json, and --out (or --self-test)."
    )
    run_check(args.arch_dir, args.ckpt, args.published_json, args.out)


if __name__ == "__main__":
    main()
