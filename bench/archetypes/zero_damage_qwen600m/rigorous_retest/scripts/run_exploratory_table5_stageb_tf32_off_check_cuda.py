"""Exploratory TF32-on vs TF32-off verification for Table 5 "Gemma 4 Stage-B (Titans ON)" rows (CUDA inference only, zero training).

Author's directions (2026-12-03 ~11:05 PT & ~11:20 PT):
  Rerun the 5 Table 5 "Gemma 4 Stage-B (Titans ON)" cells on dreamer CUDA (inference only, zero training,
  exact audit233_epistemic.py protocol: cold state=None, update=False, titans_enabled=True, n_rand=500, seed=233)
  in TWO paired passes on the same loaded Stage-B checkpoint (`e4b_stage_b.pt`):
    1. Pass 1 (`tf32_on_rerun`): exact state left by importing `e4b_living` (which imports `exp228`,
       leaving `torch.backends.cuda.matmul.allow_tf32 == True` and `cudnn.allow_tf32 == True`).
    2. Pass 2 (`tf32_off_rerun`): explicitly forcing
           torch.backends.cuda.matmul.allow_tf32 = False
           torch.backends.cudnn.allow_tf32 = False
           torch.set_float32_matmul_precision("highest")
       with assertions before and after inference.

Locked reading (2026-12-03 ~11:20 PT):
  - Report published / TF32-on rerun / TF32-off rerun (and abs diffs) for every printed Table 5 number
    across the 5 Stage-B (Titans ON) rows (plus Sec. 4.7.2 raw cosines).
  - TF32 "mattered" ONLY IF `tf32_on_rerun` reproduces published values at Table 5's printed precision
    AND `tf32_off_rerun` does not.
  - If `tf32_on_rerun` itself differs from published values at printed precision, report as
    `RUN_TO_RUN_VARIATION` with its size (alongside direct `tf32_off_vs_tf32_on` difference).
  - If neither differs from published at printed precision: `TF32_CHECKED_TABLE_5_UNCHANGED`.
  - Zero `paper/` edits without author review.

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


def _compare_pair(ref_stage_b: Dict[str, Any], cand_stage_b: Dict[str, Any]) -> Dict[str, Any]:
    n_checked = 0
    n_changed_printed = 0
    max_abs_diff_printed_fields = 0.0
    changed_items: List[Dict[str, Any]] = []

    for spec in TABLE5_ROW_SPECS:
        pk, lk, sk = spec["prompt_key"], spec["layer_key"], spec["subset_key"]
        ref_layer = ref_stage_b[pk][lk]
        cand_layer = cand_stage_b[pk][lk]
        ref_sub = ref_layer["subsets"][sk]
        cand_sub = cand_layer["subsets"][sk]

        for mkey, fkind in spec["metrics"]:
            pv = float(ref_sub[mkey])
            rv = float(cand_sub[mkey])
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
                        "ref": pv,
                        "cand": rv,
                        "abs_diff": round(ad, 6),
                        "ref_str": ps,
                        "cand_str": rs,
                    }
                )

        for lkey, fkind in spec["layer_metrics"]:
            pv = float(ref_layer[lkey])
            rv = float(cand_layer[lkey])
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
                        "ref": pv,
                        "cand": rv,
                        "abs_diff": round(ad, 6),
                        "ref_str": ps,
                        "cand_str": rs,
                    }
                )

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

    _walk(ref_stage_b, cand_stage_b)

    return {
        "n_table5_and_prose_fields_checked": n_checked,
        "n_changed_at_table5_printed_precision": n_changed_printed,
        "any_changed_at_table5_printed_precision": n_changed_printed > 0,
        "max_abs_diff_table5_fields": round(max_abs_diff_printed_fields, 6),
        "max_abs_diff_all_stage_b_json_floats": round(max_abs_diff_all, 6),
        "max_abs_diff_all_key": max_abs_key,
        "changed_items": changed_items,
    }


def compare_three_way(
    published_stage_b: Dict[str, Any],
    tf32_on_stage_b: Dict[str, Any],
    tf32_off_stage_b: Dict[str, Any],
) -> Dict[str, Any]:
    on_vs_pub = _compare_pair(published_stage_b, tf32_on_stage_b)
    off_vs_pub = _compare_pair(published_stage_b, tf32_off_stage_b)
    off_vs_on = _compare_pair(tf32_on_stage_b, tf32_off_stage_b)

    # Exact locked reading (2026-12-03 ~11:20 PT)
    if on_vs_pub["any_changed_at_table5_printed_precision"]:
        verdict = "RUN_TO_RUN_VARIATION_UNDER_TF32_ON"
    elif off_vs_pub["any_changed_at_table5_printed_precision"]:
        verdict = "TF32_MATTERED_TABLE_5_CHANGED_ONLY_UNDER_TF32_OFF"
    else:
        verdict = "TF32_CHECKED_TABLE_5_UNCHANGED"

    rows_out = []
    for spec in TABLE5_ROW_SPECS:
        pk, lk, sk = spec["prompt_key"], spec["layer_key"], spec["subset_key"]
        pub_layer, on_layer, off_layer = (
            published_stage_b[pk][lk],
            tf32_on_stage_b[pk][lk],
            tf32_off_stage_b[pk][lk],
        )
        pub_sub, on_sub, off_sub = (
            pub_layer["subsets"][sk],
            on_layer["subsets"][sk],
            off_layer["subsets"][sk],
        )

        def _entry(pv: float, ov: float, fv: float, fkind: str) -> Dict[str, Any]:
            ps, os_, fs = _fmt_table5(pv, fkind), _fmt_table5(ov, fkind), _fmt_table5(fv, fkind)
            return {
                "published": pv,
                "tf32_on_rerun": ov,
                "tf32_off_rerun": fv,
                "abs_diff_on_vs_pub": round(abs(ov - pv), 6),
                "abs_diff_off_vs_pub": round(abs(fv - pv), 6),
                "abs_diff_off_vs_on": round(abs(fv - ov), 6),
                "published_str": ps,
                "tf32_on_str": os_,
                "tf32_off_str": fs,
                "on_changed_printed": os_ != ps,
                "off_changed_printed": fs != ps,
                "off_vs_on_changed_printed": fs != os_,
            }

        metric_diffs = {
            mkey: _entry(float(pub_sub[mkey]), float(on_sub[mkey]), float(off_sub[mkey]), fkind)
            for mkey, fkind in spec["metrics"]
        }
        layer_diffs = {
            lkey: _entry(float(pub_layer[lkey]), float(on_layer[lkey]), float(off_layer[lkey]), fkind)
            for lkey, fkind in spec["layer_metrics"]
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

    return {
        "verdict": verdict,
        "tf32_on_vs_published": on_vs_pub,
        "tf32_off_vs_published": off_vs_pub,
        "tf32_off_vs_tf32_on": off_vs_on,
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


def _eval_stage_b_once(model: Any, ae: Any, am: Any, bd: Any, el: Any, sc: Any, arch_rot229: Any) -> Dict[str, Any]:
    import torch
    import torch.nn.functional as F

    model.eval()
    dev = next(model.lm.parameters()).device
    tok = model.tok
    all_pairs = am.CLEAN_FALSE_PREMISE_12 + am.CLEAN_TENSE_MATCHED_UNK_12
    sub_masks = {
        "clean_false_premise_12": [(2 * i, 2 * i + 1) for i in range(12)],
        "clean_tense_matched_unk_12": [(24 + 2 * i, 24 + 2 * i + 1) for i in range(12)],
        "clean_tense_clean_24": [(2 * i, 2 * i + 1) for i in range(24)],
    }
    dedup_pairs = list(ae.DEDUP_MATCHED_10)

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
    return res_prompts


def run_check(arch_dir: Path, ckpt_path: Path, published_json_path: Path, out_path: Path) -> Dict[str, Any]:
    import torch

    t0 = time.time()
    ae, am, bd, el, sc, arch_rot229 = _import_audit_modules(arch_dir)
    ae._verify_zero_entity_overlap()

    # Verify exact post-import TF32-ON state left by e4b_living -> exp228
    assert torch.backends.cuda.matmul.allow_tf32 is True, "Expected matmul.allow_tf32=True after importing e4b_living"
    assert torch.backends.cudnn.allow_tf32 is True, "Expected cudnn.allow_tf32=True after importing e4b_living"
    tf32_on_flags = {
        "torch_version": str(torch.__version__),
        "cuda_device": str(torch.cuda.get_device_name(0)) if torch.cuda.is_available() else "cpu",
        "matmul_allow_tf32": bool(torch.backends.cuda.matmul.allow_tf32),
        "cudnn_allow_tf32": bool(torch.backends.cudnn.allow_tf32),
        "float32_matmul_precision": str(torch.get_float32_matmul_precision()),
    }

    assert ckpt_path.exists(), f"Missing Stage-B checkpoint: {ckpt_path}"
    assert published_json_path.exists(), f"Missing published JSON: {published_json_path}"
    published_doc = json.loads(published_json_path.read_text(encoding="utf-8"))
    published_stage_b = published_doc["stage_b_e4b"]

    # Load base Gemma 4 E4B + exact Stage-B living slice ONCE (inference only, zero training!)
    model = el.load_living_e4b(slice_path=str(ckpt_path), offload_mm=True)
    model.eval()

    titans_o_norms = {
        str(li): float(model.titans[str(li)].o.weight.detach().float().norm().item())
        for li in model.titans_layers
    }
    assert any(v > 0.0 for v in titans_o_norms.values()), f"Expected trained Titans weights, got {titans_o_norms}"

    # Pass 1: TF32-ON rerun (exact published post-import state)
    t_on0 = time.time()
    res_tf32_on = _eval_stage_b_once(model, ae, am, bd, el, sc, arch_rot229)
    t_on = round(time.time() - t_on0, 2)
    assert torch.backends.cuda.matmul.allow_tf32 is True
    assert torch.backends.cudnn.allow_tf32 is True

    # Pass 2: TF32-OFF rerun (explicitly disable TF32 and enforce highest FP32 matmul precision)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    assert torch.backends.cuda.matmul.allow_tf32 is False
    assert torch.backends.cudnn.allow_tf32 is False
    assert torch.get_float32_matmul_precision() == "highest"
    tf32_off_flags = {
        "torch_version": str(torch.__version__),
        "cuda_device": str(torch.cuda.get_device_name(0)) if torch.cuda.is_available() else "cpu",
        "matmul_allow_tf32": bool(torch.backends.cuda.matmul.allow_tf32),
        "cudnn_allow_tf32": bool(torch.backends.cudnn.allow_tf32),
        "float32_matmul_precision": str(torch.get_float32_matmul_precision()),
    }

    t_off0 = time.time()
    res_tf32_off = _eval_stage_b_once(model, ae, am, bd, el, sc, arch_rot229)
    t_off = round(time.time() - t_off0, 2)
    assert torch.backends.cuda.matmul.allow_tf32 is False
    assert torch.backends.cudnn.allow_tf32 is False
    assert torch.get_float32_matmul_precision() == "highest"

    model.close()
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    comparison = compare_three_way(published_stage_b, res_tf32_on, res_tf32_off)
    report = {
        "status": "OK",
        "check": "table5_gemma4_stage_b_titans_on_tf32_on_vs_off_verification",
        "source_directive": "AUTHOR'S REPLY (2026-12-03 ~11:05 PT & ~11:20 PT)",
        "inference_only": True,
        "training_performed": False,
        "zero_paper_edits": True,
        "script_sha256": _sha256_file(Path(__file__).resolve()),
        "stage_b_ckpt_sha256": _sha256_file(ckpt_path),
        "published_json_sha256": _sha256_file(published_json_path),
        "pass1_tf32_on_flags": tf32_on_flags,
        "pass2_tf32_off_flags": tf32_off_flags,
        "titans_o_weight_l2_norms": titans_o_norms,
        "elapsed_s_pass1_tf32_on": t_on,
        "elapsed_s_pass2_tf32_off": t_off,
        "elapsed_s_total": round(time.time() - t0, 2),
        "verdict": comparison["verdict"],
        "comparison": comparison,
        "rerun_tf32_on_stage_b_e4b": res_tf32_on,
        "rerun_tf32_off_stage_b_e4b": res_tf32_off,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(".tmp.json")
    tmp.write_text(json.dumps(report, indent=2), encoding="utf-8")
    os.replace(tmp, out_path)
    print(
        f"TF32_ON_VS_OFF_CHECK_DONE verdict={report['verdict']} "
        f"on_vs_pub_changed={comparison['tf32_on_vs_published']['n_changed_at_table5_printed_precision']} "
        f"(max_all={comparison['tf32_on_vs_published']['max_abs_diff_all_stage_b_json_floats']:.6f}) "
        f"off_vs_pub_changed={comparison['tf32_off_vs_published']['n_changed_at_table5_printed_precision']} "
        f"(max_all={comparison['tf32_off_vs_published']['max_abs_diff_all_stage_b_json_floats']:.6f}) "
        f"off_vs_on_changed={comparison['tf32_off_vs_tf32_on']['n_changed_at_table5_printed_precision']} "
        f"(max_all={comparison['tf32_off_vs_tf32_on']['max_abs_diff_all_stage_b_json_floats']:.6f}) "
        f"(on={t_on}s, off={t_off}s)",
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

    # 1. Exact identity -> TF32_CHECKED_TABLE_5_UNCHANGED
    c_id = compare_three_way(pub, pub, pub)
    assert c_id["verdict"] == "TF32_CHECKED_TABLE_5_UNCHANGED"
    assert c_id["tf32_on_vs_published"]["n_table5_and_prose_fields_checked"] == 67
    assert c_id["tf32_off_vs_published"]["n_changed_at_table5_printed_precision"] == 0
    assert c_id["tf32_off_vs_tf32_on"]["max_abs_diff_all_stage_b_json_floats"] == 0.0

    # 2. Sub-printing-precision shift on TF32-off only -> still UNCHANGED, diff recorded
    pert_small = json.loads(json.dumps(pub))
    pert_small["neutral_prompt"]["L17"]["subsets"]["clean_tense_clean_24"]["entropy_mean_known_nats"] += 0.00001
    c_sm = compare_three_way(pub, pub, pert_small)
    assert c_sm["verdict"] == "TF32_CHECKED_TABLE_5_UNCHANGED"
    assert abs(c_sm["tf32_off_vs_tf32_on"]["max_abs_diff_table5_fields"] - 0.00001) < 1e-9

    # 3. Printed shift ONLY under TF32-off (TF32-on matches published) -> TF32_MATTERED
    pert_off = json.loads(json.dumps(pub))
    pert_off["buddy_prompt"]["L25"]["subsets"]["clean_tense_clean_24"]["combined_perp_auroc"] -= 0.002
    c_tf32 = compare_three_way(pub, pub, pert_off)
    assert c_tf32["verdict"] == "TF32_MATTERED_TABLE_5_CHANGED_ONLY_UNDER_TF32_OFF"
    assert c_tf32["tf32_on_vs_published"]["n_changed_at_table5_printed_precision"] == 0
    assert c_tf32["tf32_off_vs_published"]["n_changed_at_table5_printed_precision"] == 1
    assert c_tf32["tf32_off_vs_tf32_on"]["n_changed_at_table5_printed_precision"] == 1

    # 4. Printed shift under TF32-on itself -> RUN_TO_RUN_VARIATION_UNDER_TF32_ON
    pert_on = json.loads(json.dumps(pub))
    pert_on["neutral_prompt"]["L17"]["subsets"]["clean_tense_clean_24"]["neg_house_perp_auroc"] += 0.003
    c_r2r = compare_three_way(pub, pert_on, pert_on)
    assert c_r2r["verdict"] == "RUN_TO_RUN_VARIATION_UNDER_TF32_ON"
    assert c_r2r["tf32_on_vs_published"]["n_changed_at_table5_printed_precision"] == 1
    assert c_r2r["tf32_off_vs_tf32_on"]["n_changed_at_table5_printed_precision"] == 0

    print(
        "SELF_TEST_PASSED_OK (67 fields x 3-way verified; UNCHANGED, sub-precision, TF32_MATTERED, RUN_TO_RUN_VARIATION)",
        flush=True,
    )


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
