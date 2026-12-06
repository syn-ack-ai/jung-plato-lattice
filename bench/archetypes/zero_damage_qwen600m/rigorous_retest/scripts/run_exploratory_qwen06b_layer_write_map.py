#!/usr/bin/env python3
"""
"GET IT OUT" Additions — Margin Distribution, Full L16-L27 LAYER WRITE MAP, & Item 7 Map-Named Arms.
Authority: Author's Note (2026-12-05 ~23:55 PT) (paper agent), Items 5, 6, and 7
           (adds to the ~23:35 PT block; ignores any ~23:45 PT block).

Inference only. Untouched Qwen3-0.6B-Base (rev da87bfb608c14b7cf20ba1ce41287e8de496c0cd).
Zero edits to all 7 prior pre-registered scripts (SHA-256 locked in `verify_all_7_parent_shas`).
Zero downloads (--local-files-only). Zero Mac files. Zero paper/ edits. Zero text stored.

Datasets (all strictly drawn from the already verified 17-dataset disjoint suite 20261205..20261221):
  - Item 6 (`--mode margin_dist`):     VBD TEST `seed=20261217` (N=1,280, digest 8eed072a99d4...)
  - Item 5 (`--mode layer_write_map`): VBD TEST `seed=20261217` (N=1,280, digest 8eed072a99d4...)
  - Item 7 (`--mode item7_ko_and_reaim`):
      * GROUP KNOCK-OUT arm(s): fresh unseen `seed=20261220` (N=1,280, digest 3e8f839a517e...)
      * RE-AIM arm(s):          fresh unseen `seed=20261221` (N=1,280, digest 96dbe462f4b3...)

Exact Additive DLA Method (matches HEAD FUNCTION MAP `944d7ac7...`):
  For each block l in L16..L27 (12 blocks), each of ALL 16 attention heads h in 0..15 (192 heads,
  NOT only the fixed 22), AND the block MLP (12 MLPs; 204 components total), at answer position t_read:
      w_{i,l,h}       = z_{i,l,h} @ W_O[l, h]^T      (assert o_proj.bias is None)
      w_{i,l,mlp}     = mlp_l(post_attn_norm(mid))   (exact residual update added by block l MLP)
      dla_final(w_i)  = lm_head((w_i / rms(h_final_i)) * norm.weight)
      dla_margin(w_i) = dla_final(w_i)[latest_i] - dla_final(w_i)[stale_i]
  Additive parity asserted directly against final logits:
      logit_final[d] == dla_final(h_pre16)[d] + sum_{l=16..27}(sum_{h=0..15} dla_final(w_{l,h})[d] + dla_final(w_{l,mlp})[d])
  (Descriptive companion: local-layer-RMS DLA `w_i / rms(h_{i,l+1})` and logit-lens step `ll_margin(st_{l+1}) - ll_margin(st_l)`.)

Pre-Registered Deterministic Selector for Item 7 (locked BEFORE scoring Item 5):
  Rank all 192 attention heads (L16..L27 x H0..15) ascending by mean exact final-RMS additive DLA margin
  (`latest - stale`) on `python_assign_not_recent` (VBD TEST `seed=20261217`, n=160); tie-break `(layer, head)`.
    - PRIMARY `map_top_stale_k5`:       top K=5 heads with `mean < -0.05` logits AND `ci975_bonf[1] < 0.0`
                                        (if 1..4 qualify, take all; if 0 qualify, fall back to locked STALE(5)).
    - SECONDARY `map_all_sig_stale`:    all heads with `mean <= -0.20` logits AND `ci975_bonf[1] < 0.0`
                                        (capped at K=12 most negative).
    - SECONDARY `map_l19_l22_top5`:     top K=5 heads restricted to L19..L22 with `mean < -0.05` AND `ci975_bonf[1] < 0.0`.
    - DESCRIPTIVE `map_top_stale_mlps`: all MLPs in L16..L27 with `mean <= -0.25` AND `ci975_bonf[1] < 0.0`
                                        (tested separately in GROUP KNOCK-OUT if non-empty; MLPs have no attn for RE-AIM).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import warnings
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

import run_exploratory_qwen06b_cold_heads_cuda as base_mod  # noqa: E402
import run_exploratory_qwen06b_cool_uncool as cu_mod  # noqa: E402
import run_exploratory_qwen06b_aimed_dial_part3 as p3_mod  # noqa: E402
import run_exploratory_qwen06b_value_by_depth as vbd_mod  # noqa: E402
import run_exploratory_qwen06b_part4_and_headmap as p4_mod  # noqa: E402
import run_exploratory_qwen06b_headmap_additions as add_mod  # noqa: E402
import run_exploratory_qwen06b_get_it_out as gio_mod  # noqa: E402

EXPECTED_GETOUT_SHA = "4bcd8a9b68e407dadb6eeaa703e5333b0bf50c6c4d99641de964d650b6b9868a"

LAYERS_MAP: tuple[int, ...] = tuple(range(16, 28))  # L16..L27 inclusive (12 blocks)
MARGIN_THRESHOLDS: tuple[float, ...] = (0.0, -1.0, -2.0, -3.0, -4.0, -5.0)
BOOT_SEED_MD = 202612171
BOOT_SEED_LWM = 202612175
BOOT_SEED_I7_KO = 202612207
BOOT_SEED_I7_RA = 202612217
N_CTRL_II_DRAWS = 3
CTRL_II_RNG_BASE = 2026122170

SEL_K_PRIMARY = 5
SEL_MEAN_MAX_PRIMARY = -0.05
SEL_MEAN_MAX_ALL_SIG = -0.20
SEL_CAP_ALL_SIG = 12
SEL_MLP_MEAN_MAX = -0.25


def verify_all_7_parent_shas() -> None:
    gio_mod.verify_all_parent_shas()
    got = base_mod.sha256_file(Path(gio_mod.__file__))
    assert got == EXPECTED_GETOUT_SHA, f"get_it_out SHA mismatch: {got} != {EXPECTED_GETOUT_SHA}"


def head_tag(li: int, hh: int) -> str:
    return f"L{li}H{hh}"


def parse_head_tag(tag: str) -> tuple[int, int]:
    assert tag.startswith("L") and "H" in tag, f"Bad head tag: {tag}"
    a, b = tag[1:].split("H", 1)
    return int(a), int(b)


def p3_class_of(li: int, hh: int) -> str:
    lh = (li, hh)
    if lh in set(p4_mod.LOCKED_P3_LATEST):
        return "LATEST"
    if lh in set(p4_mod.LOCKED_P3_STALE):
        return "STALE"
    if lh in cu_mod.FIXED_22_SET:
        return "OTHER_22"
    if lh in set(cu_mod.GROUP_40_HEADS):
        return "KV_PARTNER"
    return "NON_40"


def select_top_stale_writers(
    head_rows_py_nr: list[dict[str, Any]],
    mlp_rows_py_nr: list[dict[str, Any]],
) -> dict[str, Any]:
    """Deterministic pre-registered selector on python_assign_not_recent final-RMS additive DLA."""
    ordered = sorted(
        head_rows_py_nr,
        key=lambda r: (float(r["dla_margin_final"]["mean"]), int(r["layer"]), int(r["head"])),
    )
    qual_primary = [
        (int(r["layer"]), int(r["head"]))
        for r in ordered
        if float(r["dla_margin_final"]["mean"]) < SEL_MEAN_MAX_PRIMARY
        and float(r["dla_margin_final"]["ci975_bonf"][1]) < 0.0
    ]
    used_fallback = False
    if qual_primary:
        top_k5 = tuple(qual_primary[:SEL_K_PRIMARY])
    else:
        top_k5 = tuple(gio_mod.STALE_5_LOCKED)
        used_fallback = True

    qual_all_sig = [
        (int(r["layer"]), int(r["head"]))
        for r in ordered
        if float(r["dla_margin_final"]["mean"]) <= SEL_MEAN_MAX_ALL_SIG
        and float(r["dla_margin_final"]["ci975_bonf"][1]) < 0.0
    ]
    all_sig = tuple(qual_all_sig[:SEL_CAP_ALL_SIG])

    qual_l19_22 = [
        (int(r["layer"]), int(r["head"]))
        for r in ordered
        if 19 <= int(r["layer"]) <= 22
        and float(r["dla_margin_final"]["mean"]) < SEL_MEAN_MAX_PRIMARY
        and float(r["dla_margin_final"]["ci975_bonf"][1]) < 0.0
    ]
    l19_22_top5 = tuple(qual_l19_22[:SEL_K_PRIMARY]) if qual_l19_22 else top_k5

    mlp_ordered = sorted(
        mlp_rows_py_nr,
        key=lambda r: (float(r["dla_margin_final"]["mean"]), int(r["layer"])),
    )
    stale_mlps = tuple(
        int(r["layer"])
        for r in mlp_ordered
        if float(r["dla_margin_final"]["mean"]) <= SEL_MLP_MEAN_MAX
        and float(r["dla_margin_final"]["ci975_bonf"][1]) < 0.0
    )

    locked_s5 = set(gio_mod.STALE_5_LOCKED)
    return {
        "rule": {
            "slice": "python_assign_not_recent (VBD TEST seed=20261217, n=160)",
            "metric": "mean exact final-RMS additive DLA margin (latest - stale), ascending; tie-break (layer, head)",
            "primary_k5": f"top {SEL_K_PRIMARY} heads with mean < {SEL_MEAN_MAX_PRIMARY} and ci975_bonf[1] < 0 (fallback: locked STALE(5))",
            "secondary_all_sig": f"all heads with mean <= {SEL_MEAN_MAX_ALL_SIG} and ci975_bonf[1] < 0 (cap {SEL_CAP_ALL_SIG})",
            "secondary_l19_l22_top5": f"top {SEL_K_PRIMARY} heads in L19..L22 with mean < {SEL_MEAN_MAX_PRIMARY} and ci975_bonf[1] < 0",
            "descriptive_mlps": f"all MLPs in L16..L27 with mean <= {SEL_MLP_MEAN_MAX} and ci975_bonf[1] < 0",
        },
        "n_qualifying_primary_heads": len(qual_primary),
        "n_qualifying_all_sig_heads": len(qual_all_sig),
        "used_stale5_fallback": used_fallback,
        "map_top_stale_k5": [head_tag(l, h) for l, h in top_k5],
        "map_top_stale_k5_overlap_with_stale5": sorted(head_tag(l, h) for l, h in (set(top_k5) & locked_s5)),
        "map_top_stale_k5_overlap_with_fixed22": sorted(head_tag(l, h) for l, h in (set(top_k5) & cu_mod.FIXED_22_SET)),
        "map_top_stale_k5_same_as_stale5": bool(set(top_k5) == locked_s5),
        "map_all_sig_stale": [head_tag(l, h) for l, h in all_sig],
        "map_all_sig_stale_truncated_at_cap": bool(len(qual_all_sig) > SEL_CAP_ALL_SIG),
        "map_l19_l22_top5": [head_tag(l, h) for l, h in l19_22_top5],
        "map_top_stale_mlps": [f"L{l}_MLP" for l in stale_mlps],
    }


def sample_layer_matched_other_heads(
    target_heads: tuple[tuple[int, int], ...],
    n_draws: int = N_CTRL_II_DRAWS,
    seed_base: int = CTRL_II_RNG_BASE,
) -> tuple[list[tuple[tuple[int, int], ...]], dict[int, str]]:
    """Sample exact layer-matched head counts strictly outside `target_heads` (preferring outside GROUP_40 & FIXED_22)."""
    tset = set(target_heads)
    g40 = set(cu_mod.GROUP_40_HEADS)
    f22 = set(cu_mod.FIXED_22_SET)
    lcounts = dict(sorted(Counter(l for l, _ in target_heads).items()))
    pool_by_l: dict[int, list[int]] = {}
    pool_policy: dict[int, str] = {}
    for li, cnt in lcounts.items():
        p_strict = [h for h in range(cu_mod.N_HEADS) if (li, h) not in tset and (li, h) not in g40 and (li, h) not in f22]
        p_no22 = [h for h in range(cu_mod.N_HEADS) if (li, h) not in tset and (li, h) not in f22]
        p_notgt = [h for h in range(cu_mod.N_HEADS) if (li, h) not in tset]
        if len(p_strict) >= cnt:
            pool_by_l[li] = p_strict
            pool_policy[li] = f"outside_target_and_group40 (pool={len(p_strict)}, need={cnt})"
        elif len(p_no22) >= cnt:
            pool_by_l[li] = p_no22
            pool_policy[li] = f"outside_target_and_fixed22 (pool={len(p_no22)}, need={cnt})"
        else:
            assert len(p_notgt) >= cnt, f"Layer {li} lacks {cnt} non-target heads"
            pool_by_l[li] = p_notgt
            pool_policy[li] = f"outside_target_only (pool={len(p_notgt)}, need={cnt})"

    draws: list[tuple[tuple[int, int], ...]] = []
    for di in range(n_draws):
        rng = np.random.default_rng(seed_base + di)
        chosen: list[tuple[int, int]] = []
        for li, cnt in lcounts.items():
            pick = sorted(int(x) for x in rng.choice(pool_by_l[li], size=cnt, replace=False))
            for h in pick:
                chosen.append((li, h))
        assert len(chosen) == len(target_heads)
        assert set(chosen).isdisjoint(tset)
        draws.append(tuple(chosen))
    return draws, pool_policy


def compute_margin_distribution(margins: np.ndarray, seed: int) -> dict[str, Any]:
    """Per-item margin distribution (latest - stale) with shares > 0, -1, -2, -3, -4, -5 and bootstrap CIs."""
    m = np.asarray(margins, dtype=np.float64)
    n = int(m.shape[0])
    assert n > 0, "Empty margin array"
    thresh_out: dict[str, Any] = {}
    for ti, thr in enumerate(MARGIN_THRESHOLDS):
        lbl = f"gt_{int(thr)}" if thr == int(thr) else f"gt_{thr}"
        ind_gt = (m > thr).astype(np.float64)
        cnt_gt = int(ind_gt.sum())
        cnt_ge = int((m >= thr).sum())
        bc = p3_mod.boot_ci_975(ind_gt, seed=seed + ti * 13)
        thresh_out[lbl] = {
            "threshold_logits": thr,
            "count_gt": cnt_gt,
            "count_ge": cnt_ge,
            "n": n,
            "share_gt": round(cnt_gt / n, 6),
            "ci95": bc["ci95"],
            "ci975_bonf": bc["ci975_bonf"],
        }
    cnt_le_m5 = int((m <= -5.0).sum())
    mb = p3_mod.boot_ci_975(m, seed=seed + 99)
    qs = np.quantile(m, [0.0, 0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95, 1.0])
    bins = [
        ("gt_0", int((m > 0.0).sum())),
        ("neg1_to_0", int(((m > -1.0) & (m <= 0.0)).sum())),
        ("neg2_to_neg1", int(((m > -2.0) & (m <= -1.0)).sum())),
        ("neg3_to_neg2", int(((m > -3.0) & (m <= -2.0)).sum())),
        ("neg4_to_neg3", int(((m > -4.0) & (m <= -3.0)).sum())),
        ("neg5_to_neg4", int(((m > -5.0) & (m <= -4.0)).sum())),
        ("le_neg5", cnt_le_m5),
    ]
    assert sum(c for _, c in bins) == n
    return {
        "n": n,
        "mean_boot": mb,
        "quantiles": {
            k: round(float(v), 5)
            for k, v in zip(("min", "p05", "p10", "p25", "median", "p75", "p90", "p95", "max"), qs)
        },
        "shares_above_threshold": thresh_out,
        "share_le_neg5": {"count": cnt_le_m5, "n": n, "share": round(cnt_le_m5 / n, 6)},
        "exclusive_bins": {k: {"count": c, "share": round(c / n, 6)} for k, c in bins},
    }


def compute_item_stale_digit(
    tok_items: list[dict[str, Any]],
    digit_logits: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (latest_digit, stale_digit, has_stale) arrays; asserts 1 unique stale_val on all not_recent."""
    n = len(tok_items)
    lat_d = np.empty(n, dtype=np.int64)
    stl_d = np.full(n, -1, dtype=np.int64)
    has_s = np.zeros(n, dtype=bool)
    for i, it in enumerate(tok_items):
        lat_d[i] = int(it["ans_val"])
        sv = sorted(set(int(x) for x in it["stale_vals"]))
        if not it["is_recent"]:
            assert len(sv) == 1, f"Expected 1 unique stale_val on not_recent item {i}, got {sv}"
            stl_d[i] = sv[0]
            has_s[i] = True
        elif sv:
            if len(sv) == 1 or digit_logits is None:
                stl_d[i] = int(it["stale_vals"][-1])
            else:
                stl_d[i] = max(sv, key=lambda d: float(digit_logits[i, d]))
            has_s[i] = True
    return lat_d, stl_d, has_s


def build_standard_slices(tok_items: list[dict[str, Any]]) -> list[tuple[str, np.ndarray]]:
    n = len(tok_items)
    is_nr = np.array([not it["is_recent"] for it in tok_items], dtype=bool)
    return [
        ("python_assign_not_recent", np.array([it["layout"] == "python_assign" and (not it["is_recent"]) for it in tok_items], dtype=bool)),
        ("prose_ledger_not_recent", np.array([it["layout"] == "prose_ledger" and (not it["is_recent"]) for it in tok_items], dtype=bool)),
        ("kv_log_not_recent", np.array([it["layout"] == "kv_log" and (not it["is_recent"]) for it in tok_items], dtype=bool)),
        ("table_rows_not_recent", np.array([it["layout"] == "table_rows" and (not it["is_recent"]) for it in tok_items], dtype=bool)),
        ("all_not_recent", is_nr),
        ("all_most_recent", ~is_nr),
        ("all_1280", np.ones(n, dtype=bool)),
    ]


def mode_self_test() -> None:
    t0 = time.time()
    verify_all_7_parent_shas()
    ds = gio_mod.verify_all_17_datasets_disjoint()
    assert len(ds) == 17

    synth_h = [
        {"layer": 19, "head": 5, "dla_margin_final": {"mean": -0.80, "ci975_bonf": [-1.0, -0.6]}},
        {"layer": 21, "head": 3, "dla_margin_final": {"mean": -0.50, "ci975_bonf": [-0.7, -0.3]}},
        {"layer": 21, "head": 1, "dla_margin_final": {"mean": -0.50, "ci975_bonf": [-0.7, -0.3]}},
        {"layer": 22, "head": 7, "dla_margin_final": {"mean": -0.30, "ci975_bonf": [-0.5, -0.1]}},
        {"layer": 24, "head": 0, "dla_margin_final": {"mean": -0.15, "ci975_bonf": [-0.25, -0.05]}},
        {"layer": 20, "head": 9, "dla_margin_final": {"mean": -0.60, "ci975_bonf": [-1.2, +0.02]}},
        {"layer": 18, "head": 2, "dla_margin_final": {"mean": -0.02, "ci975_bonf": [-0.03, -0.01]}},
        {"layer": 20, "head": 14, "dla_margin_final": {"mean": -0.10, "ci975_bonf": [-0.2, -0.01]}},
    ]
    synth_m = [
        {"layer": 19, "dla_margin_final": {"mean": -0.45, "ci975_bonf": [-0.6, -0.3]}},
        {"layer": 21, "dla_margin_final": {"mean": -0.10, "ci975_bonf": [-0.2, -0.01]}},
    ]
    sel = select_top_stale_writers(synth_h, synth_m)
    assert sel["map_top_stale_k5"] == ["L19H5", "L21H1", "L21H3", "L22H7", "L24H0"], sel["map_top_stale_k5"]
    assert sel["map_all_sig_stale"] == ["L19H5", "L21H1", "L21H3", "L22H7"], sel["map_all_sig_stale"]
    assert sel["map_l19_l22_top5"] == ["L19H5", "L21H1", "L21H3", "L22H7", "L20H14"], sel["map_l19_l22_top5"]
    assert sel["map_top_stale_mlps"] == ["L19_MLP"], sel["map_top_stale_mlps"]
    assert sel["used_stale5_fallback"] is False

    sel_fb = select_top_stale_writers(
        [{"layer": 19, "head": 0, "dla_margin_final": {"mean": 0.1, "ci975_bonf": [-0.1, 0.3]}}], []
    )
    assert sel_fb["used_stale5_fallback"] is True
    assert sel_fb["map_top_stale_k5"] == [head_tag(l, h) for l, h in gio_mod.STALE_5_LOCKED]

    tgt = tuple(parse_head_tag(x) for x in sel["map_top_stale_k5"])
    draws, _pol = sample_layer_matched_other_heads(tgt)
    assert len(draws) == N_CTRL_II_DRAWS
    for d in draws:
        assert Counter(l for l, _ in d) == Counter(l for l, _ in tgt)
        assert set(d).isdisjoint(set(tgt))

    md = compute_margin_distribution(np.array([0.5, 0.0, -0.5, -1.0, -1.5, -2.5, -3.5, -5.0, -6.0]), seed=42)
    assert md["shares_above_threshold"]["gt_0"]["count_gt"] == 1
    assert md["shares_above_threshold"]["gt_-1"]["count_gt"] == 3
    assert md["shares_above_threshold"]["gt_-2"]["count_gt"] == 5
    assert md["shares_above_threshold"]["gt_-3"]["count_gt"] == 6
    assert md["share_le_neg5"]["count"] == 2

    # Check 3D gather indexing shape explicitly
    dummy = np.arange(5 * 16 * 10).reshape(5, 16, 10)
    dg = np.array([1, 2, 3, 4, 5])
    got = dummy[np.arange(5), :, dg]
    assert got.shape == (5, 16) and int(got[2, 7]) == int(dummy[2, 7, 3])

    print(
        json.dumps(
            {
                "status": "SELF_TEST_PASS",
                "script_sha256": base_mod.sha256_file(Path(__file__)),
                "parent_scripts_verified": 7,
                "get_it_out_sha256": EXPECTED_GETOUT_SHA,
                "datasets_disjoint": len(ds),
                "total_components_L16_L27": len(LAYERS_MAP) * (cu_mod.N_HEADS + 1),
                "elapsed_sec": round(time.time() - t0, 3),
            }
        ),
        flush=True,
    )


def mode_margin_dist(args: argparse.Namespace) -> None:
    """Item 6 (~23:55 PT): Per-item final margin (latest - stale) distribution on VBD TEST (seed=20261217)."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    verify_all_7_parent_shas()
    script_sha = base_mod.sha256_file(Path(__file__))
    device, dtype, env_meta = cu_mod.setup_device_dtype(args.device, args.dtype, args.cpu_threads)
    t0 = time.time()

    tok = AutoTokenizer.from_pretrained(base_mod.MODEL_ID, local_files_only=args.local_files_only)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    items = base_mod.generate_lookup_dataset(seed=vbd_mod.SEED_VBD_TEST, n_per_cell=vbd_mod.N_PER_CELL_TEST)
    dig = cu_mod.prompts_sha256(items)
    assert dig.startswith("8eed072a99d4"), f"VBD TEST digest mismatch: {dig}"
    tok_items, digit_id_list = base_mod.tokenize_and_locate(items, tok)
    cu_mod.enrich_tok_items(tok_items)
    assert all(pad_id not in it["input_ids"] for it in tok_items)
    assert all(int(it["t_read"]) == len(it["input_ids"]) - 1 for it in tok_items)

    model = AutoModelForCausalLM.from_pretrained(
        base_mod.MODEL_ID, dtype=dtype, attn_implementation="sdpa", local_files_only=args.local_files_only
    ).to(device)
    model.eval()
    ext = gio_mod.extract_tread_digit_logits(model, tok_items, digit_id_list, pad_id, device, batch_size=args.batch_size)
    dlog = ext["digit_logits"]
    lat_d, stl_d, has_s = compute_item_stale_digit(tok_items, dlog)
    n = len(tok_items)
    margins = np.full(n, np.nan, dtype=np.float64)
    for i in range(n):
        if has_s[i]:
            margins[i] = float(dlog[i, lat_d[i]]) - float(dlog[i, stl_d[i]])

    parity_ru = None
    if args.runner_up_json:
        rp = Path(args.runner_up_json)
        ru = json.load(rp.open("r", encoding="utf-8"))
        ru_sha = base_mod.sha256_file(rp)
        py_m = np.array([it["layout"] == "python_assign" and (not it["is_recent"]) for it in tok_items], dtype=bool)
        sp_py = gio_mod.split_9digit_roles(dlog, tok_items, py_m, seed=20261217)
        ref_py = ru["by_slice"]["python_assign_not_recent"]
        parity_ru = {
            "runner_up_json_sha256": ru_sha,
            "py_nr_shares_9d_new": sp_py["shares_9d"],
            "py_nr_shares_9d_ref": ref_py["shares_9d"],
            "py_nr_no_stale_new": sp_py["latest_top_no_stale_boot"]["mean"],
            "py_nr_no_stale_ref": ref_py["latest_top_no_stale_boot"]["mean"],
            "exact_match_shares_9d": bool(sp_py["shares_9d"] == ref_py["shares_9d"]),
            "exact_match_no_stale": bool(
                abs(sp_py["latest_top_no_stale_boot"]["mean"] - ref_py["latest_top_no_stale_boot"]["mean"]) < 1e-9
            ),
        }

    by_slice: dict[str, Any] = {}
    for si, (sn, m) in enumerate(build_standard_slices(tok_items)):
        mv = m & has_s
        sp = gio_mod.split_9digit_roles(dlog, tok_items, m, seed=BOOT_SEED_MD + si * 100)
        entry: dict[str, Any] = {
            "n_total": int(m.sum()),
            "n_with_stale": int(mv.sum()),
            "shares_9d": sp["shares_9d"],
            "latest_top_no_stale": sp["latest_top_no_stale_boot"]["mean"],
            "latest_top_no_stale_ci975": sp["latest_top_no_stale_boot"]["ci975_bonf"],
            "margin_latest_minus_stale": compute_margin_distribution(margins[mv], seed=BOOT_SEED_MD + si * 200 + 1),
        }
        stl_top = np.zeros(n, dtype=bool)
        for gi in np.where(mv)[0]:
            pred = int(np.argmax(dlog[gi, 1:10])) + 1
            if pred in set(int(x) for x in tok_items[gi]["stale_vals"]):
                stl_top[gi] = True
        if int(stl_top.sum()) > 0:
            entry["margin_given_stale_top"] = compute_margin_distribution(margins[stl_top], seed=BOOT_SEED_MD + si * 200 + 50)
        by_slice[sn] = entry
        st = entry["margin_latest_minus_stale"]["shares_above_threshold"]
        q = entry["margin_latest_minus_stale"]["quantiles"]
        print(
            f"  [MARGIN {sn:<25} n={int(mv.sum()):>4}] mean={entry['margin_latest_minus_stale']['mean_boot']['mean']:+.3f} "
            f"med={q['median']:+.3f} | >0:{st['gt_0']['share_gt']:.4f} >-1:{st['gt_-1']['share_gt']:.4f} "
            f">-2:{st['gt_-2']['share_gt']:.4f} >-3:{st['gt_-3']['share_gt']:.4f} "
            f"(cnts {st['gt_0']['count_gt']}/{st['gt_-1']['count_gt']}/{st['gt_-2']['count_gt']}/{st['gt_-3']['count_gt']})",
            flush=True,
        )

    rep = {
        "status": "OK",
        "authority_ref": "Author Note 2026-12-05 ~23:55 PT, Item 6 (RUNNER-UP margin distribution addendum; adds to ~23:35 PT)",
        "zero_text_stored": True,
        "script_sha256": script_sha,
        "parent_get_it_out_sha256": EXPECTED_GETOUT_SHA,
        "dataset": {"name": "vbd_test", "seed": vbd_mod.SEED_VBD_TEST, "n": n, "prompts_sha256": dig},
        "runtime_env": env_meta,
        "runner_up_parity": parity_ru,
        "by_slice": by_slice,
        "elapsed_sec": round(time.time() - t0, 2),
    }
    out_p = Path(args.out_json)
    sha = cu_mod.check_privacy_and_write(rep, out_p)
    py_st = by_slice["python_assign_not_recent"]["margin_latest_minus_stale"]["shares_above_threshold"]
    print(
        f"[MARGIN_DIST DONE] py_nr >-1={py_st['gt_-1']['share_gt']:.4f} >-2={py_st['gt_-2']['share_gt']:.4f} "
        f">-3={py_st['gt_-3']['share_gt']:.4f} | parity={parity_ru['exact_match_no_stale'] if parity_ru else None} "
        f"| elapsed={rep['elapsed_sec']:.1f}s | sha={sha[:12]}",
        flush=True,
    )


def mode_layer_write_map(args: argparse.Namespace) -> None:
    """Item 5 (~23:55 PT): Full L16-L27 LAYER WRITE MAP (all 16 attn heads + MLP = 204 components) on VBD TEST."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    verify_all_7_parent_shas()
    script_sha = base_mod.sha256_file(Path(__file__))
    device, dtype, env_meta = cu_mod.setup_device_dtype(args.device, args.dtype, args.cpu_threads)
    t0 = time.time()

    tok = AutoTokenizer.from_pretrained(base_mod.MODEL_ID, local_files_only=args.local_files_only)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    items = base_mod.generate_lookup_dataset(seed=vbd_mod.SEED_VBD_TEST, n_per_cell=vbd_mod.N_PER_CELL_TEST)
    dig = cu_mod.prompts_sha256(items)
    assert dig.startswith("8eed072a99d4"), f"VBD TEST digest mismatch: {dig}"
    tok_items, digit_id_list = base_mod.tokenize_and_locate(items, tok)
    cu_mod.enrich_tok_items(tok_items)
    n = len(tok_items)
    assert all(pad_id not in it["input_ids"] for it in tok_items)
    assert all(int(it["t_read"]) == len(it["input_ids"]) - 1 for it in tok_items)

    model = AutoModelForCausalLM.from_pretrained(
        base_mod.MODEL_ID, dtype=dtype, attn_implementation="sdpa", local_files_only=args.local_files_only
    ).to(device)
    model.eval()

    head_dim = int(model.config.head_dim)
    n_heads = int(model.config.num_attention_heads)
    assert n_heads == cu_mod.N_HEADS == 16
    assert model.lm_head.bias is None, "Unexpected lm_head bias"
    for li in LAYERS_MAP:
        assert model.model.layers[li].self_attn.o_proj.bias is None, f"Unexpected o_proj bias at L{li}"

    norm_w = model.model.norm.weight.detach().float().to(device)
    norm_eps = float(model.model.norm.variance_epsilon)
    digit_ids_t = torch.tensor(digit_id_list, dtype=torch.long, device=device)
    w_eff_dig = (model.lm_head.weight.detach()[digit_ids_t, :].float() * norm_w.unsqueeze(0)).T.contiguous()
    wo_eff: dict[int, Any] = {}
    for li in LAYERS_MAP:
        wo = model.model.layers[li].self_attn.o_proj.weight.detach().float().to(device)
        wo_h = wo.view(wo.size(0), n_heads, head_dim).permute(1, 2, 0).contiguous()
        wo_eff[li] = torch.einsum("hdk,kc->hdc", wo_h, w_eff_dig).contiguous()

    n_lay = len(LAYERS_MAP)
    raw_pre16 = np.empty((n, 10), dtype=np.float64)
    raw_heads = np.empty((n, n_lay, n_heads, 10), dtype=np.float64)
    raw_mlps = np.empty((n, n_lay, 10), dtype=np.float64)
    raw_post_state = np.empty((n, n_lay + 1, 10), dtype=np.float64)
    rms_state = np.empty((n, n_lay + 1), dtype=np.float64)
    final_logits_d = np.empty((n, 10), dtype=np.float64)

    max_oproj_diff = 0.0
    max_resid_diff = 0.0
    max_folded_diff = 0.0

    order = sorted(range(n), key=lambda i: len(tok_items[i]["input_ids"]))
    cur_idxs: list[int] = []
    cur_tr: Any = None
    batch_attn_out: dict[int, Any] = {}
    batch_mlp_out: dict[int, Any] = {}
    batch_h_pre16: list[Any] = [None]
    batch_h_final: list[Any] = [None]
    check_batch0 = True

    hooks = []

    def _pre16_hk(_mod, _inp, out):
        hs = out[0] if isinstance(out, tuple) else out
        bi = torch.arange(len(cur_idxs), device=hs.device)
        hr = hs[bi, cur_tr, :].float()
        rms = torch.sqrt(hr.pow(2).mean(dim=-1) + norm_eps).double().cpu().numpy()
        proj = torch.matmul(hr, w_eff_dig).double().cpu().numpy()
        if check_batch0:
            batch_h_pre16[0] = hr.detach().clone()
        for j, gi in enumerate(cur_idxs):
            raw_pre16[gi] = proj[j]
            raw_post_state[gi, 0] = proj[j]
            rms_state[gi, 0] = rms[j]

    hooks.append(model.model.layers[LAYERS_MAP[0] - 1].register_forward_hook(_pre16_hk))

    for lpos, li in enumerate(LAYERS_MAP):
        def _mk_oproj(lp: int, layer_i: int):
            def _hk(mod, inp, out):
                nonlocal max_oproj_diff, max_folded_diff
                x = inp[0]
                bi = torch.arange(len(cur_idxs), device=x.device)
                xr = x[bi, cur_tr, :].view(len(cur_idxs), n_heads, head_dim).float()
                hp = torch.einsum("bhd,hdc->bhc", xr, wo_eff[layer_i]).double().cpu().numpy()
                for j, gi in enumerate(cur_idxs):
                    raw_heads[gi, lp] = hp[j]
                if check_batch0:
                    ao = out[bi, cur_tr, :].float()
                    batch_attn_out[layer_i] = ao.detach().clone()
                    wo = mod.weight.detach().float()
                    sum_o = torch.zeros_like(ao)
                    for hh in range(n_heads):
                        sum_o = sum_o + torch.matmul(xr[:, hh, :], wo[:, hh * head_dim : (hh + 1) * head_dim].T)
                    max_oproj_diff = max(max_oproj_diff, float((ao - sum_o).abs().max().item()))
                    ao_proj = torch.matmul(ao, w_eff_dig).double().cpu().numpy()
                    max_folded_diff = max(max_folded_diff, float(np.max(np.abs(ao_proj - hp.sum(axis=1)))))
            return _hk

        def _mk_mlp(lp: int, layer_i: int):
            def _hk(_mod, _inp, out):
                mo_t = out[0] if isinstance(out, tuple) else out
                bi = torch.arange(len(cur_idxs), device=mo_t.device)
                mr = mo_t[bi, cur_tr, :].float()
                if check_batch0:
                    batch_mlp_out[layer_i] = mr.detach().clone()
                mp = torch.matmul(mr, w_eff_dig).double().cpu().numpy()
                for j, gi in enumerate(cur_idxs):
                    raw_mlps[gi, lp] = mp[j]
            return _hk

        def _mk_blk(lp: int, layer_i: int):
            def _hk(_mod, _inp, out):
                hs = out[0] if isinstance(out, tuple) else out
                bi = torch.arange(len(cur_idxs), device=hs.device)
                hr = hs[bi, cur_tr, :].float()
                if check_batch0 and layer_i == LAYERS_MAP[-1]:
                    batch_h_final[0] = hr.detach().clone()
                rms = torch.sqrt(hr.pow(2).mean(dim=-1) + norm_eps).double().cpu().numpy()
                proj = torch.matmul(hr, w_eff_dig).double().cpu().numpy()
                for j, gi in enumerate(cur_idxs):
                    raw_post_state[gi, lp + 1] = proj[j]
                    rms_state[gi, lp + 1] = rms[j]
            return _hk

        hooks.append(model.model.layers[li].self_attn.o_proj.register_forward_hook(_mk_oproj(lpos, li)))
        hooks.append(model.model.layers[li].mlp.register_forward_hook(_mk_mlp(lpos, li)))
        hooks.append(model.model.layers[li].register_forward_hook(_mk_blk(lpos, li)))

    try:
        with torch.inference_mode():
            for s0 in range(0, n, args.batch_size):
                cur_idxs = order[s0 : s0 + args.batch_size]
                bs = len(cur_idxs)
                ml = max(len(tok_items[g]["input_ids"]) for g in cur_idxs)
                inp = torch.full((bs, ml), pad_id, dtype=torch.long, device=device)
                att = torch.zeros((bs, ml), dtype=torch.long, device=device)
                cur_tr = torch.tensor([tok_items[g]["t_read"] for g in cur_idxs], dtype=torch.long, device=device)
                for j, g in enumerate(cur_idxs):
                    ids = tok_items[g]["input_ids"]
                    inp[j, : len(ids)] = torch.tensor(ids, dtype=torch.long, device=device)
                    att[j, : len(ids)] = 1
                lg = model(input_ids=inp, attention_mask=att, use_cache=False).logits
                bi = torch.arange(bs, device=device)
                ld = lg[bi, cur_tr, :][:, digit_ids_t].double().cpu().numpy()
                for j, g in enumerate(cur_idxs):
                    final_logits_d[g] = ld[j]
                if check_batch0:
                    recon = batch_h_pre16[0].clone()
                    for li in LAYERS_MAP:
                        recon = recon + batch_attn_out[li] + batch_mlp_out[li]
                    max_resid_diff = max(max_resid_diff, float((batch_h_final[0] - recon).abs().max().item()))
                    batch_attn_out.clear()
                    batch_mlp_out.clear()
                    batch_h_pre16[0] = None
                    batch_h_final[0] = None
                    check_batch0 = False
                del lg
    finally:
        for h in hooks:
            h.remove()

    final_rms = rms_state[:, -1]
    recon_raw_final = raw_pre16 + raw_heads.sum(axis=(1, 2)) + raw_mlps.sum(axis=1)
    recon_logits_d = recon_raw_final / final_rms[:, None]
    max_logit_parity_diff = float(np.max(np.abs(final_logits_d - recon_logits_d)))
    mean_logit_parity_diff = float(np.mean(np.abs(final_logits_d - recon_logits_d)))

    tol_logit = 5e-4 if args.dtype == "fp32" else 0.15
    tol_resid = 5e-4 if args.dtype == "fp32" else 0.15
    assert max_oproj_diff < tol_resid, f"o_proj parity failed: {max_oproj_diff}"
    assert max_resid_diff < tol_resid, f"residual sum parity failed: {max_resid_diff}"
    assert max_logit_parity_diff < tol_logit, f"additive DLA logit parity failed: {max_logit_parity_diff}"

    lat_d, stl_d, has_s = compute_item_stale_digit(tok_items, final_logits_d.astype(np.float32))
    v_idx = np.where(has_s)[0]
    ar_v = np.arange(len(v_idx))
    true_mrg = np.full(n, np.nan, dtype=np.float64)
    true_mrg[v_idx] = final_logits_d[v_idx, lat_d[v_idx]] - final_logits_d[v_idx, stl_d[v_idx]]

    pre16_mrg_final = np.full(n, np.nan, dtype=np.float64)
    pre16_mrg_final[v_idx] = (raw_pre16[v_idx, lat_d[v_idx]] - raw_pre16[v_idx, stl_d[v_idx]]) / final_rms[v_idx]

    head_mrg_final = np.full((n, n_lay, n_heads), np.nan, dtype=np.float64)
    head_lat_c_final = np.full((n, n_lay, n_heads), np.nan, dtype=np.float64)
    head_stl_c_final = np.full((n, n_lay, n_heads), np.nan, dtype=np.float64)
    head_mrg_local = np.full((n, n_lay, n_heads), np.nan, dtype=np.float64)

    mlp_mrg_final = np.full((n, n_lay), np.nan, dtype=np.float64)
    mlp_lat_c_final = np.full((n, n_lay), np.nan, dtype=np.float64)
    mlp_stl_c_final = np.full((n, n_lay), np.nan, dtype=np.float64)
    mlp_mrg_local = np.full((n, n_lay), np.nan, dtype=np.float64)

    mean9_h = raw_heads[:, :, :, 1:10].mean(axis=3)
    mean9_m = raw_mlps[:, :, 1:10].mean(axis=2)
    for lp in range(n_lay):
        lrms = rms_state[v_idx, lp + 1]
        frms = final_rms[v_idx]
        sub_h = raw_heads[v_idx, lp]  # (nv, 16, 10)
        hl = sub_h[ar_v, :, lat_d[v_idx]]
        hs_ = sub_h[ar_v, :, stl_d[v_idx]]
        assert hl.shape == (len(v_idx), n_heads)
        head_mrg_final[v_idx, lp, :] = (hl - hs_) / frms[:, None]
        head_lat_c_final[v_idx, lp, :] = (hl - mean9_h[v_idx, lp, :]) / frms[:, None]
        head_stl_c_final[v_idx, lp, :] = (hs_ - mean9_h[v_idx, lp, :]) / frms[:, None]
        head_mrg_local[v_idx, lp, :] = (hl - hs_) / lrms[:, None]

        sub_m = raw_mlps[v_idx, lp]  # (nv, 10)
        ml_ = sub_m[ar_v, lat_d[v_idx]]
        ms_ = sub_m[ar_v, stl_d[v_idx]]
        mlp_mrg_final[v_idx, lp] = (ml_ - ms_) / frms
        mlp_lat_c_final[v_idx, lp] = (ml_ - mean9_m[v_idx, lp]) / frms
        mlp_stl_c_final[v_idx, lp] = (ms_ - mean9_m[v_idx, lp]) / frms
        mlp_mrg_local[v_idx, lp] = (ml_ - ms_) / lrms

    recon_mrg = pre16_mrg_final[v_idx] + head_mrg_final[v_idx].sum(axis=(1, 2)) + mlp_mrg_final[v_idx].sum(axis=1)
    max_margin_parity_diff = float(np.max(np.abs(true_mrg[v_idx] - recon_mrg)))
    assert max_margin_parity_diff < tol_logit, f"margin parity diff too large: {max_margin_parity_diff}"

    ll_mrg_state = np.full((n, n_lay + 1), np.nan, dtype=np.float64)
    ll_hit_lat = np.zeros((n, n_lay + 1), dtype=np.float64)
    ll_hit_stl = np.zeros((n, n_lay + 1), dtype=np.float64)
    for si_l in range(n_lay + 1):
        slg = raw_post_state[:, si_l, :] / rms_state[:, si_l : si_l + 1]
        ll_mrg_state[v_idx, si_l] = slg[v_idx, lat_d[v_idx]] - slg[v_idx, stl_d[v_idx]]
        pred9 = np.argmax(slg[:, 1:10], axis=1) + 1
        ll_hit_lat[:, si_l] = (pred9 == lat_d).astype(np.float64)
        ll_hit_stl[v_idx, si_l] = (pred9[v_idx] == stl_d[v_idx]).astype(np.float64)

    print(
        f"[PARITY PASS] o_proj={max_oproj_diff:.2e} folded={max_folded_diff:.2e} resid={max_resid_diff:.2e} "
        f"logit_d={max_logit_parity_diff:.2e} (mean={mean_logit_parity_diff:.2e}) margin={max_margin_parity_diff:.2e}",
        flush=True,
    )

    # Eager attention aim rates (p_latest, p_stale, p_rec, p_tok0) for ALL 192 heads on py_nr & prose_nr
    aim_stats: dict[str, dict[str, dict[str, float]]] = {}
    model.config._attn_implementation = "eager"
    py_prose_slices = [
        ("python_assign_not_recent", [i for i, it in enumerate(tok_items) if it["layout"] == "python_assign" and (not it["is_recent"])]),
        ("prose_ledger_not_recent", [i for i, it in enumerate(tok_items) if it["layout"] == "prose_ledger" and (not it["is_recent"])]),
    ]
    for sn, idxs_all in py_prose_slices:
        p_lat_acc = np.zeros((n_lay, n_heads), dtype=np.float64)
        p_stl_acc = np.zeros((n_lay, n_heads), dtype=np.float64)
        p_rec_acc = np.zeros((n_lay, n_heads), dtype=np.float64)
        p_t0_acc = np.zeros((n_lay, n_heads), dtype=np.float64)
        sub_ord = sorted(idxs_all, key=lambda g: len(tok_items[g]["input_ids"]))
        ebs = min(16, args.batch_size)
        with torch.inference_mode():
            for s0 in range(0, len(sub_ord), ebs):
                b_idx = sub_ord[s0 : s0 + ebs]
                bs = len(b_idx)
                ml = max(len(tok_items[g]["input_ids"]) for g in b_idx)
                inp = torch.full((bs, ml), pad_id, dtype=torch.long, device=device)
                att = torch.zeros((bs, ml), dtype=torch.long, device=device)
                for j, g in enumerate(b_idx):
                    ids = tok_items[g]["input_ids"]
                    inp[j, : len(ids)] = torch.tensor(ids, dtype=torch.long, device=device)
                    att[j, : len(ids)] = 1
                out_e = model(input_ids=inp, attention_mask=att, output_attentions=True, use_cache=False)
                attns = out_e.attentions
                for lp, li in enumerate(LAYERS_MAP):
                    al = attns[li].float()
                    for j, g in enumerate(b_idx):
                        it = tok_items[g]
                        tr = int(it["t_read"])
                        row = al[j, :, tr, :].cpu().numpy()
                        p_lat_acc[lp] += row[:, int(it["pos_prev"])]
                        p_stl_acc[lp] += sum(row[:, int(ps)] for ps in it["pos_stale_set"])
                        if "pos_rec" in it and it["pos_rec"] is not None:
                            p_rec_acc[lp] += row[:, int(it["pos_rec"])]
                        p_t0_acc[lp] += row[:, 0]
                del out_e, attns
        cnt = float(len(idxs_all))
        aim_d: dict[str, dict[str, float]] = {}
        for lp, li in enumerate(LAYERS_MAP):
            for hh in range(n_heads):
                aim_d[head_tag(li, hh)] = {
                    "p_latest": round(float(p_lat_acc[lp, hh] / cnt), 5),
                    "p_stale": round(float(p_stl_acc[lp, hh] / cnt), 5),
                    "p_rec": round(float(p_rec_acc[lp, hh] / cnt), 5),
                    "p_tok0": round(float(p_t0_acc[lp, hh] / cnt), 5),
                }
        aim_stats[sn] = aim_d
    model.config._attn_implementation = "sdpa"

    def _summarize_slice(sn: str, mask: np.ndarray, seed_off: int, keep_full_table: bool) -> dict[str, Any]:
        mv = mask & has_s
        idx = np.where(mv)[0]
        ns = int(len(idx))
        h_rows: list[dict[str, Any]] = []
        m_rows: list[dict[str, Any]] = []
        blk_rows: list[dict[str, Any]] = []
        aim_s = aim_stats.get(sn)

        for lp, li in enumerate(LAYERS_MAP):
            bl_h: list[dict[str, Any]] = []
            for hh in range(n_heads):
                vals = head_mrg_final[idx, lp, hh]
                bc = p3_mod.boot_ci_975(vals, seed=BOOT_SEED_LWM + seed_off + lp * 200 + hh * 7)
                row: dict[str, Any] = {
                    "component": head_tag(li, hh),
                    "kind": "attn_head",
                    "layer": li,
                    "head": hh,
                    "in_fixed_22": bool((li, hh) in cu_mod.FIXED_22_SET),
                    "in_group_40": bool((li, hh) in set(cu_mod.GROUP_40_HEADS)),
                    "p3_class": p3_class_of(li, hh),
                    "dla_margin_final": {
                        "mean": bc["mean"],
                        "sd": bc["sd"],
                        "ci95": bc["ci95"],
                        "ci975_bonf": bc["ci975_bonf"],
                    },
                    "frac_neg": round(float((vals < 0.0).mean()), 4),
                    "dla_lat_c_mean": round(float(head_lat_c_final[idx, lp, hh].mean()), 5),
                    "dla_stl_c_mean": round(float(head_stl_c_final[idx, lp, hh].mean()), 5),
                    "dla_margin_local_rms_mean": round(float(head_mrg_local[idx, lp, hh].mean()), 5),
                }
                if aim_s is not None:
                    row["aim"] = aim_s[head_tag(li, hh)]
                h_rows.append(row)
                bl_h.append(row)

            mvals = mlp_mrg_final[idx, lp]
            mbc = p3_mod.boot_ci_975(mvals, seed=BOOT_SEED_LWM + seed_off + lp * 200 + 180)
            mrow = {
                "component": f"L{li}_MLP",
                "kind": "mlp",
                "layer": li,
                "dla_margin_final": {
                    "mean": mbc["mean"],
                    "sd": mbc["sd"],
                    "ci95": mbc["ci95"],
                    "ci975_bonf": mbc["ci975_bonf"],
                },
                "frac_neg": round(float((mvals < 0.0).mean()), 4),
                "dla_lat_c_mean": round(float(mlp_lat_c_final[idx, lp].mean()), 5),
                "dla_stl_c_mean": round(float(mlp_stl_c_final[idx, lp].mean()), 5),
                "dla_margin_local_rms_mean": round(float(mlp_mrg_local[idx, lp].mean()), 5),
            }
            m_rows.append(mrow)

            attn_sum_v = head_mrg_final[idx, lp, :].sum(axis=1)
            blk_sum_v = attn_sum_v + mvals
            all_17 = bl_h + [mrow]
            s_asc = sorted(all_17, key=lambda r: (r["dla_margin_final"]["mean"], r["component"]))
            s_desc = sorted(all_17, key=lambda r: (-r["dla_margin_final"]["mean"], r["component"]))
            blk_rows.append({
                "layer": li,
                "transition": f"st{li}->st{li+1}",
                "ll_margin_before": round(float(ll_mrg_state[idx, lp].mean()), 5),
                "ll_margin_after": round(float(ll_mrg_state[idx, lp + 1].mean()), 5),
                "ll_margin_step": round(float((ll_mrg_state[idx, lp + 1] - ll_mrg_state[idx, lp]).mean()), 5),
                "ll_latest_after": round(float(ll_hit_lat[idx, lp + 1].mean()), 5),
                "ll_stale_after": round(float(ll_hit_stl[idx, lp + 1].mean()), 5),
                "mean_rms_after": round(float(rms_state[idx, lp + 1].mean()), 4),
                "dla_attn_sum_final_mean": round(float(attn_sum_v.mean()), 5),
                "dla_mlp_final_mean": mrow["dla_margin_final"]["mean"],
                "dla_block_total_final_mean": round(float(blk_sum_v.mean()), 5),
                "dla_attn_sum_local_rms_mean": round(float(head_mrg_local[idx, lp, :].sum(axis=1).mean()), 5),
                "dla_mlp_local_rms_mean": mrow["dla_margin_local_rms_mean"],
                "top5_stale_components": [
                    {
                        "component": r["component"],
                        "mean_final": r["dla_margin_final"]["mean"],
                        "ci975": r["dla_margin_final"]["ci975_bonf"],
                        "mean_local": r["dla_margin_local_rms_mean"],
                        "in_fixed_22": r.get("in_fixed_22", None),
                        "p3_class": r.get("p3_class", "MLP"),
                        "aim": r.get("aim", None),
                    }
                    for r in s_asc[:5]
                ],
                "top5_latest_components": [
                    {
                        "component": r["component"],
                        "mean_final": r["dla_margin_final"]["mean"],
                        "ci975": r["dla_margin_final"]["ci975_bonf"],
                        "mean_local": r["dla_margin_local_rms_mean"],
                        "in_fixed_22": r.get("in_fixed_22", None),
                        "p3_class": r.get("p3_class", "MLP"),
                        "aim": r.get("aim", None),
                    }
                    for r in s_desc[:5]
                ],
            })

        all_204 = h_rows + m_rows
        top_stale_204 = sorted(all_204, key=lambda r: (r["dla_margin_final"]["mean"], r["component"]))[:25]
        top_latest_204 = sorted(all_204, key=lambda r: (-r["dla_margin_final"]["mean"], r["component"]))[:25]
        top_stale_heads = sorted(h_rows, key=lambda r: (r["dla_margin_final"]["mean"], r["layer"], r["head"]))[:25]
        top_latest_heads = sorted(h_rows, key=lambda r: (-r["dla_margin_final"]["mean"], r["layer"], r["head"]))[:25]

        p16_m = float(pre16_mrg_final[idx].mean())
        tot_h = float(head_mrg_final[idx].sum(axis=(1, 2)).mean())
        tot_m = float(mlp_mrg_final[idx].sum(axis=1).mean())
        tot_true = float(true_mrg[idx].mean())
        out_s: dict[str, Any] = {
            "n_with_stale": ns,
            "additive_budget_final_rms": {
                "pre_L16_state16_mean": round(p16_m, 6),
                "L16_L27_all_192_heads_mean": round(tot_h, 6),
                "L16_L27_fixed_22_heads_mean": round(
                    float(sum(r["dla_margin_final"]["mean"] for r in h_rows if r["in_fixed_22"])), 6
                ),
                "L16_L27_non_22_heads_mean": round(
                    float(sum(r["dla_margin_final"]["mean"] for r in h_rows if not r["in_fixed_22"])), 6
                ),
                "L16_L27_all_12_mlps_mean": round(tot_m, 6),
                "reconstructed_final_margin_mean": round(p16_m + tot_h + tot_m, 6),
                "true_final_margin_mean": round(tot_true, 6),
                "abs_closure_err": round(abs((p16_m + tot_h + tot_m) - tot_true), 8),
            },
            "by_block_L16_L27": blk_rows,
            "top25_stale_all_204": top_stale_204,
            "top25_latest_all_204": top_latest_204,
            "top25_stale_heads_192": top_stale_heads,
            "top25_latest_heads_192": top_latest_heads,
        }
        if keep_full_table:
            out_s["all_192_heads"] = h_rows
            out_s["all_12_mlps"] = m_rows
        return out_s

    by_slice: dict[str, Any] = {}
    primary_slices = {"python_assign_not_recent", "prose_ledger_not_recent"}
    for si, (sn, m) in enumerate(build_standard_slices(tok_items)):
        by_slice[sn] = _summarize_slice(sn, m, seed_off=si * 10000, keep_full_table=(sn in primary_slices))

    py_s = by_slice["python_assign_not_recent"]
    pr_s = by_slice["prose_ledger_not_recent"]
    selection = select_top_stale_writers(py_s["all_192_heads"], py_s["all_12_mlps"])

    key_steps = {}
    for li in (19, 20, 21, 22):
        lp = li - 16
        key_steps[f"L{li}"] = {
            "python_assign_not_recent": py_s["by_block_L16_L27"][lp],
            "prose_ledger_not_recent": pr_s["by_block_L16_L27"][lp],
        }

    print("\n=== PYTHON_ASSIGN NOT_RECENT (n=160): L16..L27 BLOCK BUDGET ===", flush=True)
    bgt = py_s["additive_budget_final_rms"]
    print(
        f"  pre16={bgt['pre_L16_state16_mean']:+.4f} + heads192={bgt['L16_L27_all_192_heads_mean']:+.4f} "
        f"(f22={bgt['L16_L27_fixed_22_heads_mean']:+.4f}, non22={bgt['L16_L27_non_22_heads_mean']:+.4f}) "
        f"+ mlps12={bgt['L16_L27_all_12_mlps_mean']:+.4f} = {bgt['reconstructed_final_margin_mean']:+.4f} "
        f"(true={bgt['true_final_margin_mean']:+.4f})",
        flush=True,
    )
    for b in py_s["by_block_L16_L27"]:
        t1, t2 = b["top5_stale_components"][0], b["top5_stale_components"][1]
        tl1 = b["top5_latest_components"][0]
        print(
            f"  L{b['layer']:2d} ({b['transition']:10s}) ll_mrg={b['ll_margin_before']:+.2f}->{b['ll_margin_after']:+.2f} "
            f"(d={b['ll_margin_step']:+.2f}) | dla_fin attn={b['dla_attn_sum_final_mean']:+.3f} mlp={b['dla_mlp_final_mean']:+.3f} "
            f"tot={b['dla_block_total_final_mean']:+.3f} | top_stl: {t1['component']}({t1['mean_final']:+.3f}) "
            f"{t2['component']}({t2['mean_final']:+.3f}) | top_lat: {tl1['component']}({tl1['mean_final']:+.3f})",
            flush=True,
        )
    print("\n=== PROSE_LEDGER NOT_RECENT (n=160): L16..L27 BLOCK BUDGET ===", flush=True)
    for b in pr_s["by_block_L16_L27"]:
        tl1, tl2 = b["top5_latest_components"][0], b["top5_latest_components"][1]
        ts1 = b["top5_stale_components"][0]
        print(
            f"  L{b['layer']:2d} ({b['transition']:10s}) ll_mrg={b['ll_margin_before']:+.2f}->{b['ll_margin_after']:+.2f} "
            f"(d={b['ll_margin_step']:+.2f}) | dla_fin attn={b['dla_attn_sum_final_mean']:+.3f} mlp={b['dla_mlp_final_mean']:+.3f} "
            f"tot={b['dla_block_total_final_mean']:+.3f} | top_lat: {tl1['component']}({tl1['mean_final']:+.3f}) "
            f"{tl2['component']}({tl2['mean_final']:+.3f}) | top_stl: {ts1['component']}({ts1['mean_final']:+.3f})",
            flush=True,
        )
    print("\n=== TOP 12 STALE HEADS (python_assign_not_recent, all 192 heads L16..L27) ===", flush=True)
    for r in py_s["top25_stale_heads_192"][:12]:
        aim = r.get("aim", {})
        print(
            f"  {r['component']:<6} [{r['p3_class']:<10}] fin={r['dla_margin_final']['mean']:+.4f} "
            f"ci975={r['dla_margin_final']['ci975_bonf']} loc={r['dla_margin_local_rms_mean']:+.4f} "
            f"f<0={r['frac_neg']:.2f} | p_lat={aim.get('p_latest', 0):.3f} p_stl={aim.get('p_stale', 0):.3f} p_t0={aim.get('p_tok0', 0):.3f}",
            flush=True,
        )
    print(f"\n[ITEM 7 SELECTION] {json.dumps(selection)}", flush=True)

    rep = {
        "status": "OK",
        "authority_ref": "Author Note 2026-12-05 ~23:55 PT, Item 5 (Full L16-L27 LAYER WRITE MAP; adds to ~23:35 PT)",
        "zero_text_stored": True,
        "script_sha256": script_sha,
        "parent_get_it_out_sha256": EXPECTED_GETOUT_SHA,
        "dataset": {"name": "vbd_test", "seed": vbd_mod.SEED_VBD_TEST, "n": n, "prompts_sha256": dig},
        "runtime_env": env_meta,
        "parity": {
            "max_oproj_head_sum_abs_diff_batch0": max_oproj_diff,
            "max_folded_proj_abs_diff_batch0": max_folded_diff,
            "max_residual_stream_L16_L27_abs_diff_batch0": max_resid_diff,
            "max_additive_dla_digit_logit_abs_diff_all1280": max_logit_parity_diff,
            "mean_additive_dla_digit_logit_abs_diff_all1280": mean_logit_parity_diff,
            "max_additive_dla_margin_abs_diff_all_valid": max_margin_parity_diff,
        },
        "item7_preregistered_selection": selection,
        "named_key_steps_L19_L22": key_steps,
        "by_slice": by_slice,
        "elapsed_sec": round(time.time() - t0, 2),
    }
    out_p = Path(args.out_json)
    sha = cu_mod.check_privacy_and_write(rep, out_p)
    print(f"[LAYER_WRITE_MAP DONE] elapsed={rep['elapsed_sec']:.1f}s | sha={sha[:12]}", flush=True)


def mode_item7_ko_and_reaim(args: argparse.Namespace) -> None:
    """Item 7 (~23:55 PT): Map-named top stale writers added to GROUP KNOCK-OUT (20261220) & RE-AIM (20261221)."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    verify_all_7_parent_shas()
    script_sha = base_mod.sha256_file(Path(__file__))
    assert args.layer_map_json, "Must provide --layer-map-json"
    lmp = Path(args.layer_map_json)
    lwm = json.load(lmp.open("r", encoding="utf-8"))
    lwm_sha = base_mod.sha256_file(lmp)
    sel = lwm["item7_preregistered_selection"]

    top_k5 = tuple(parse_head_tag(x) for x in sel["map_top_stale_k5"])
    all_sig = tuple(parse_head_tag(x) for x in sel["map_all_sig_stale"])
    l19_22_k5 = tuple(parse_head_tag(x) for x in sel["map_l19_l22_top5"])
    stale_mlps = tuple(int(x.split("_")[0][1:]) for x in sel["map_top_stale_mlps"])

    device, dtype, env_meta = cu_mod.setup_device_dtype(args.device, args.dtype, args.cpu_threads)
    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(base_mod.MODEL_ID, local_files_only=args.local_files_only)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id

    # ---------------- PART A: GROUP KNOCK-OUT on unseen seed=20261220 ----------------
    items_ko = base_mod.generate_lookup_dataset(seed=gio_mod.SEED_GETOUT_KO, n_per_cell=gio_mod.N_PER_CELL_KO)
    dig_ko = cu_mod.prompts_sha256(items_ko)
    assert dig_ko.startswith("3e8f839a517e"), f"KO digest mismatch: {dig_ko}"
    tok_ko, digit_id_list = base_mod.tokenize_and_locate(items_ko, tok)
    cu_mod.enrich_tok_items(tok_ko)
    n_ko = len(tok_ko)
    assert all(pad_id not in it["input_ids"] for it in tok_ko)
    assert all(int(it["t_read"]) == len(it["input_ids"]) - 1 for it in tok_ko)

    model = AutoModelForCausalLM.from_pretrained(
        base_mod.MODEL_ID, dtype=dtype, attn_implementation="sdpa", local_files_only=args.local_files_only
    ).to(device)
    model.eval()
    head_dim = int(model.config.head_dim)
    d_model = int(model.config.hidden_size)

    all_need_h = sorted(set(top_k5) | set(all_sig) | set(l19_22_k5))
    all_need_hl = sorted({l for l, _ in all_need_h})
    z_sum = {lh: np.zeros(head_dim, dtype=np.float64) for lh in all_need_h}
    m_sum = {li: np.zeros(d_model, dtype=np.float64) for li in stale_mlps}
    order_ko = sorted(range(n_ko), key=lambda i: len(tok_ko[i]["input_ids"]))
    cur_tr: Any = None
    chks = []
    for li in all_need_hl:
        hl = [h for ll, h in all_need_h if ll == li]
        def _mk_h(layer_i: int, hlist: list[int]):
            def _hk(_m, inp):
                x = inp[0].view(inp[0].size(0), inp[0].size(1), cu_mod.N_HEADS, head_dim).float()
                bi = torch.arange(x.size(0), device=x.device)
                xr = x[bi, cur_tr].cpu().numpy().astype(np.float64)
                for hh in hlist:
                    z_sum[(layer_i, hh)] += xr[:, hh, :].sum(axis=0)
            return _hk
        chks.append(model.model.layers[li].self_attn.o_proj.register_forward_pre_hook(_mk_h(li, hl)))
    for li in stale_mlps:
        def _mk_m(layer_i: int):
            def _hk(_m, _inp, out):
                o = out[0] if isinstance(out, tuple) else out
                bi = torch.arange(o.size(0), device=o.device)
                m_sum[layer_i] += o[bi, cur_tr].float().cpu().numpy().astype(np.float64).sum(axis=0)
            return _hk
        chks.append(model.model.layers[li].mlp.register_forward_hook(_mk_m(li)))
    try:
        with torch.inference_mode():
            for s0 in range(0, n_ko, args.batch_size):
                idxs = order_ko[s0 : s0 + args.batch_size]
                bs = len(idxs)
                ml = max(len(tok_ko[g]["input_ids"]) for g in idxs)
                inp = torch.full((bs, ml), pad_id, dtype=torch.long, device=device)
                att = torch.zeros((bs, ml), dtype=torch.long, device=device)
                cur_tr = torch.tensor([tok_ko[g]["t_read"] for g in idxs], dtype=torch.long, device=device)
                for j, g in enumerate(idxs):
                    ids = tok_ko[g]["input_ids"]
                    inp[j, : len(ids)] = torch.tensor(ids, dtype=torch.long, device=device)
                    att[j, : len(ids)] = 1
                _ = model(input_ids=inp, attention_mask=att, use_cache=False)
    finally:
        for h in chks:
            h.remove()
    mean_h = {lh: (z_sum[lh] / n_ko).astype(np.float32) for lh in all_need_h}
    mean_m = {li: (m_sum[li] / n_ko).astype(np.float32) for li in stale_mlps}

    ko_specs: list[tuple[str, tuple[tuple[int, int], ...], tuple[int, ...], str]] = [
        ("as_is", (), (), "untouched Qwen3-0.6B-Base"),
        ("item7_ko_map_top_stale_k5", top_k5, (), f"PRIMARY Item 7: map_top_stale_k5 ({len(top_k5)} heads) mean-ablated at t_read"),
    ]
    seen_hsets = {frozenset(top_k5)}
    if all_sig and frozenset(all_sig) not in seen_hsets:
        ko_specs.append(("item7_ko_map_all_sig_stale", all_sig, (), f"SECONDARY Item 7: map_all_sig_stale ({len(all_sig)} heads, <=-0.20, CI<0)"))
        seen_hsets.add(frozenset(all_sig))
    if l19_22_k5 and frozenset(l19_22_k5) not in seen_hsets:
        ko_specs.append(("item7_ko_map_l19_l22_top5", l19_22_k5, (), f"SECONDARY Item 7: map_l19_l22_top5 ({len(l19_22_k5)} heads)"))
        seen_hsets.add(frozenset(l19_22_k5))
    if stale_mlps:
        ko_specs.append(("desc_ko_map_stale_mlps_only", (), stale_mlps, f"DESCRIPTIVE: map_top_stale_mlps ({len(stale_mlps)} MLPs) mean-ablated at t_read"))
        ko_specs.append(("desc_ko_map_top_k5_plus_mlps", top_k5, stale_mlps, f"DESCRIPTIVE: map_top_stale_k5 + {len(stale_mlps)} stale MLPs"))

    slices_ko = build_standard_slices(tok_ko)
    ko_arms_out: dict[str, Any] = {}
    base_hits_ko: np.ndarray | None = None
    for ai, (anm, hds, mlps, adesc) in enumerate(ko_specs):
        ts = time.time()
        last_pos: list[Any] = [None]
        khks = []
        if hds or mlps:
            khks.append(model.model.embed_tokens.register_forward_pre_hook(
                lambda _m, inp: last_pos.__setitem__(0, (inp[0] != pad_id).long().sum(dim=1) - 1)
            ))
        by_l: dict[int, list[tuple[int, Any]]] = {}
        for li, hh in hds:
            by_l.setdefault(li, []).append((hh, torch.tensor(mean_h[(li, hh)], dtype=dtype, device=device)))
        for li, hvl in by_l.items():
            def _mk_ko_h(hv_list):
                def _hk(_m, inp):
                    x = inp[0].clone()
                    tr = last_pos[0]
                    bi = torch.arange(x.size(0), device=x.device)
                    for hh, mv in hv_list:
                        x[bi, tr, hh * head_dim : (hh + 1) * head_dim] = mv.view(1, head_dim)
                    return (x,)
                return _hk
            khks.append(model.model.layers[li].self_attn.o_proj.register_forward_pre_hook(_mk_ko_h(hvl)))
        for li in mlps:
            mv_t = torch.tensor(mean_m[li], dtype=dtype, device=device)
            def _mk_ko_m(mt):
                def _hk(_m, _inp, out):
                    if isinstance(out, tuple):
                        o = out[0].clone()
                        tr = last_pos[0]
                        bi = torch.arange(o.size(0), device=o.device)
                        o[bi, tr, :] = mt.view(1, d_model)
                        return (o,) + out[1:]
                    o = out.clone()
                    tr = last_pos[0]
                    bi = torch.arange(o.size(0), device=o.device)
                    o[bi, tr, :] = mt.view(1, d_model)
                    return o
                return _hk
            khks.append(model.model.layers[li].mlp.register_forward_hook(_mk_ko_m(mv_t)))
        try:
            er = vbd_mod.extract_states_and_logit_lens(model, tok_ko, digit_id_list, pad_id, device, batch_size=args.batch_size, compute_logit_lens=True)
            ext_d = gio_mod.extract_tread_digit_logits(model, tok_ko, digit_id_list, pad_id, device, batch_size=args.batch_size)
        finally:
            for h in khks:
                h.remove()

        hits_v = er["out_hit_vocab"].astype(np.float64)
        if anm == "as_is":
            base_hits_ko = hits_v.copy()
        acc_tbl: dict[str, Any] = {}
        ll_tbl: dict[str, Any] = {}
        surge_tbl: dict[str, Any] = {}
        for si, (sn, m) in enumerate(slices_ko):
            sp9 = gio_mod.split_9digit_roles(ext_d["digit_logits"], tok_ko, m, seed=BOOT_SEED_I7_KO + ai * 200 + si * 10)
            rec: dict[str, Any] = {
                "n": int(m.sum()),
                "vocab_top1": round(float(hits_v[m].mean()), 6),
                "non_digit_rate": round(float(er["out_non_digit"][m].mean()), 6),
                "shares_9d": sp9["shares_9d"],
                "latest_top_no_stale": sp9["latest_top_no_stale_boot"]["mean"],
            }
            if anm != "as_is" and base_hits_ko is not None:
                diff_v = hits_v[m] - base_hits_ko[m]
                n10 = int(((hits_v[m] == 1) & (base_hits_ko[m] == 0)).sum())
                n01 = int(((hits_v[m] == 0) & (base_hits_ko[m] == 1)).sum())
                rec["delta_vocab_vs_as_is"] = p3_mod.boot_ci_975(diff_v, seed=BOOT_SEED_I7_KO + ai * 200 + si * 10 + 5)
                rec["paired_win_loss"] = {"win": n10, "loss": n01, "mcnemar_p": round(float(cu_mod.exact_mcnemar_p(n10, n01)), 8)}
            acc_tbl[sn] = rec
            if sn in ("python_assign_not_recent", "prose_ledger_not_recent", "kv_log_not_recent", "table_rows_not_recent", "all_not_recent", "all_1280"):
                ll_l = [round(float(er["ll_hit_latest"][l, m].mean()), 5) for l in range(29)]
                ll_s = [round(float(er["ll_hit_stale"][l, m].mean()), 5) for l in range(29)]
                ll_r = [round(float(er["ll_hit_rec"][l, m].mean()), 5) for l in range(29)]
                ll_mg = [round(float(er["ll_margin_lat_stl"][l, m].mean()), 4) for l in range(29)]
                ll_tbl[sn] = [
                    {"state_idx": l, "after_block": vbd_mod.block_label(l), "ll_latest": ll_l[l], "ll_stale": ll_s[l], "ll_rec": ll_r[l], "ll_margin": ll_mg[l]}
                    for l in range(29)
                ]
                surge_tbl[sn] = add_mod.compute_surge_metrics(ll_l, ll_s, ll_mrg=ll_mg)
        ko_arms_out[anm] = {
            "description": adesc,
            "n_heads": len(hds),
            "heads": [head_tag(l, h) for l, h in hds],
            "n_mlps": len(mlps),
            "mlps": [f"L{l}_MLP" for l in mlps],
            "accuracy_and_split": acc_tbl,
            "surge_by_slice": surge_tbl,
            "logit_lens_0_to_28": ll_tbl,
            "elapsed_sec": round(time.time() - ts, 2),
        }
        sp = surge_tbl["python_assign_not_recent"]
        py_sh = acc_tbl["python_assign_not_recent"]["shares_9d"]
        print(
            f"  [I7-KO {anm:<30} ({len(hds)}h,{len(mlps)}m)] all1280={acc_tbl['all_1280']['vocab_top1']:.4f} "
            f"py_nr={acc_tbl['python_assign_not_recent']['vocab_top1']:.4f}(L={py_sh['latest']:.2f}/S={py_sh['stale']:.2f}/O={py_sh['other']:.2f}) "
            f"prose={acc_tbl['prose_ledger_not_recent']['vocab_top1']:.4f} mr={acc_tbl['all_most_recent']['vocab_top1']:.4f} | "
            f"L19_jump={sp['surge_L19_single_block_ll_stale']:+.3f} pk={sp['peak_L19_L22_ll_stale']:.3f}@st{sp['peak_L19_L22_ll_stale_state']}",
            flush=True,
        )

    # ---------------- PART B: RE-AIM on unseen seed=20261221 ----------------
    items_ra = base_mod.generate_lookup_dataset(seed=gio_mod.SEED_GETOUT_REAIM, n_per_cell=gio_mod.N_PER_CELL_REAIM)
    dig_ra = cu_mod.prompts_sha256(items_ra)
    assert dig_ra.startswith("96dbe462f4b3"), f"REAIM digest mismatch: {dig_ra}"
    tok_ra, digit_id_list_ra = base_mod.tokenize_and_locate(items_ra, tok)
    assert digit_id_list_ra == digit_id_list
    cu_mod.enrich_tok_items(tok_ra)
    n_ra = len(tok_ra)
    digit_ids_t = torch.tensor(digit_id_list, dtype=torch.long, device=device)
    digit_id_set = set(digit_id_list)

    pos_latest = [int(it["pos_prev"]) for it in tok_ra]
    dig_latest = [int(it["ans_val"]) for it in tok_ra]
    pos_stale = [int(it["pos_stale_last"]) for it in tok_ra]
    dig_stale = [int(it["stale_vals"][-1]) for it in tok_ra]
    pos_other: list[int] = []
    dig_other: list[int] = []
    n_non_rec = 0
    n_rec_fb = 0
    rng_o = np.random.default_rng(gio_mod.SEED_GETOUT_REAIM + 99)
    for it in tok_ra:
        bad_d = {int(it["ans_val"])} | set(int(x) for x in it["stale_vals"])
        c_strict, c_any = [], []
        for p, d in zip(it["all_val_pos"], it["all_val_digits"]):
            if int(d) not in bad_d and int(p) != int(it["pos_prev"]) and int(p) not in it["pos_stale_set"]:
                c_any.append((int(p), int(d)))
                if int(d) != int(it["rec_val"]):
                    c_strict.append((int(p), int(d)))
        if c_strict:
            ch = c_strict[int(rng_o.integers(0, len(c_strict)))]
            n_non_rec += 1
        else:
            assert c_any
            ch = c_any[int(rng_o.integers(0, len(c_any)))]
            n_rec_fb += 1
        pos_other.append(ch[0])
        dig_other.append(ch[1])

    order_ra = sorted(range(n_ra), key=lambda i: len(tok_ra[i]["input_ids"]))

    def _run_reaim(heads: tuple[tuple[int, int], ...], tgt_pos: list[int] | None) -> tuple[np.ndarray, np.ndarray]:
        dl = np.empty((n_ra, 10), dtype=np.float32)
        t1_ids = np.empty(n_ra, dtype=np.int32)
        cur_tr_h: list[Any] = [None]
        cur_tp_h: list[Any] = [None]
        ctx = (
            gio_mod.hard_override_tread_attention(model, heads, lambda: cur_tr_h[0], lambda: cur_tp_h[0])
            if (heads and tgt_pos is not None)
            else cu_mod.patch_qwen3_attention(model, b_map={}, mode="eager", device=device, dtype=dtype)
        )
        with ctx:
            with torch.inference_mode():
                for s0 in range(0, n_ra, args.batch_size):
                    idxs = order_ra[s0 : s0 + args.batch_size]
                    bs = len(idxs)
                    ml = max(len(tok_ra[g]["input_ids"]) for g in idxs)
                    inp = torch.full((bs, ml), pad_id, dtype=torch.long, device=device)
                    att = torch.zeros((bs, ml), dtype=torch.long, device=device)
                    cur_tr_h[0] = torch.tensor([tok_ra[g]["t_read"] for g in idxs], dtype=torch.long, device=device)
                    if tgt_pos is not None:
                        cur_tp_h[0] = torch.tensor([tgt_pos[g] for g in idxs], dtype=torch.long, device=device)
                    for j, g in enumerate(idxs):
                        ids = tok_ra[g]["input_ids"]
                        inp[j, : len(ids)] = torch.tensor(ids, dtype=torch.long, device=device)
                        att[j, : len(ids)] = 1
                    lg = model(input_ids=inp, attention_mask=att, use_cache=False).logits[
                        torch.arange(bs, device=device), cur_tr_h[0], :
                    ].float()
                    t1 = lg.argmax(dim=-1).cpu().numpy()
                    db = lg[:, digit_ids_t].cpu().numpy()
                    for j, g in enumerate(idxs):
                        t1_ids[g] = int(t1[j])
                        dl[g] = db[j]
                    del lg
        return dl, t1_ids

    ctrl_draws, ctrl_policy = sample_layer_matched_other_heads(top_k5, n_draws=N_CTRL_II_DRAWS, seed_base=CTRL_II_RNG_BASE)
    ra_specs: list[tuple[str, tuple[tuple[int, int], ...], list[int] | None, list[int] | None, str]] = [
        ("as_is", (), None, None, "untouched Qwen3-0.6B-Base"),
        ("item7_force_latest_map_top_k5", top_k5, pos_latest, dig_latest, f"PRIMARY Item 7: map_top_stale_k5 ({len(top_k5)}h) 100% attn on LATEST at t_read"),
        ("item7_ctrl_i_force_other_map_top_k5", top_k5, pos_other, dig_other, "Control (i): map_top_stale_k5 100% attn on OTHER (neither LATEST nor STALE) value token"),
        ("desc_force_stale_map_top_k5", top_k5, pos_stale, dig_stale, "Descriptive: map_top_stale_k5 100% attn on STALE value token"),
    ]
    for di, dh in enumerate(ctrl_draws):
        ra_specs.append((f"item7_ctrl_ii_force_latest_other_d{di}", dh, pos_latest, dig_latest, f"Control (ii) draw {di}: layer-matched other heads forced to LATEST"))
    ra_specs.append(("desc_ctrl_ii_force_other_d0", ctrl_draws[0], pos_other, dig_other, "Descriptive: Control (ii) draw 0 forced to OTHER"))
    if all_sig and set(all_sig) != set(top_k5):
        ra_specs.append(("desc_force_latest_map_all_sig", all_sig, pos_latest, dig_latest, f"Descriptive: map_all_sig_stale ({len(all_sig)}h) forced to LATEST"))
        ra_specs.append(("desc_ctrl_i_force_other_map_all_sig", all_sig, pos_other, dig_other, f"Descriptive: map_all_sig_stale ({len(all_sig)}h) forced to OTHER"))

    slices_ra = build_standard_slices(tok_ra)
    ans_tok_ids = np.array([digit_id_list[int(it["ans_val"])] for it in tok_ra], dtype=np.int32)
    base_hits_ra: np.ndarray | None = None
    ra_arms_out: dict[str, Any] = {}
    for ai, (anm, hds, tpos, tdig, adesc) in enumerate(ra_specs):
        ts = time.time()
        dl, t1_ids = _run_reaim(hds, tpos)
        vhit = (t1_ids == ans_tok_ids).astype(np.float64)
        nondig = np.array([int(x) not in digit_id_set for x in t1_ids], dtype=np.float64)
        if anm == "as_is":
            base_hits_ra = vhit.copy()
        stbl: dict[str, Any] = {}
        for si, (sn, m) in enumerate(slices_ra):
            sp = gio_mod.split_9digit_roles(dl, tok_ra, m, forced_digits=tdig, seed=BOOT_SEED_I7_RA + ai * 200 + si * 10)
            rec: dict[str, Any] = {
                "n": int(m.sum()),
                "vocab_top1": round(float(vhit[m].mean()), 6),
                "non_digit_rate": round(float(nondig[m].mean()), 6),
                "shares_9d": sp["shares_9d"],
                "forced_digit_top_rate_9d": sp["forced_token_top_boot"]["mean"] if tdig is not None and "forced_token_top_boot" in sp else None,
            }
            if tdig is not None:
                ft_ids = np.array([digit_id_list[tdig[i]] for i in range(n_ra)], dtype=np.int32)
                fvh = (t1_ids[m] == ft_ids[m]).astype(np.float64)
                rec["forced_token_vocab_top1"] = p3_mod.boot_ci_975(fvh, seed=BOOT_SEED_I7_RA + ai * 200 + si * 10 + 3)
            if anm != "as_is" and base_hits_ra is not None:
                n10 = int(((vhit[m] == 1) & (base_hits_ra[m] == 0)).sum())
                n01 = int(((vhit[m] == 0) & (base_hits_ra[m] == 1)).sum())
                rec["delta_vocab_vs_as_is"] = p3_mod.boot_ci_975(vhit[m] - base_hits_ra[m], seed=BOOT_SEED_I7_RA + ai * 200 + si * 10 + 7)
                rec["paired_win_loss"] = {"win": n10, "loss": n01, "mcnemar_p": round(float(cu_mod.exact_mcnemar_p(n10, n01)), 8)}
            stbl[sn] = rec
        ra_arms_out[anm] = {
            "description": adesc,
            "n_heads": len(hds),
            "heads": [head_tag(l, h) for l, h in hds],
            "by_slice": stbl,
            "elapsed_sec": round(time.time() - ts, 2),
        }
        py_r = stbl["python_assign_not_recent"]
        fr = py_r["forced_token_vocab_top1"]["mean"] if "forced_token_vocab_top1" in py_r else float("nan")
        sh = py_r["shares_9d"]
        print(
            f"  [I7-RA {anm:<36} ({len(hds)}h)] all1280={stbl['all_1280']['vocab_top1']:.4f} "
            f"py_nr={py_r['vocab_top1']:.4f}(L={sh['latest']:.2f}/S={sh['stale']:.2f}/O={sh['other']:.2f}) "
            f"forced={fr:.4f} prose={stbl['prose_ledger_not_recent']['vocab_top1']:.4f}",
            flush=True,
        )

    lift_py = float(ra_arms_out["item7_force_latest_map_top_k5"]["by_slice"]["python_assign_not_recent"]["delta_vocab_vs_as_is"]["mean"])
    c1_forced_9d = float(ra_arms_out["item7_ctrl_i_force_other_map_top_k5"]["by_slice"]["python_assign_not_recent"]["forced_digit_top_rate_9d"])
    c1_forced_vocab = float(ra_arms_out["item7_ctrl_i_force_other_map_top_k5"]["by_slice"]["python_assign_not_recent"]["forced_token_vocab_top1"]["mean"])
    verdict_i7_ra = gio_mod.decide_reaim_reading(lift_py, c1_forced_vocab)
    ctrl_ii_lifts = [
        float(ra_arms_out[f"item7_ctrl_ii_force_latest_other_d{di}"]["by_slice"]["python_assign_not_recent"]["delta_vocab_vs_as_is"]["mean"])
        for di in range(N_CTRL_II_DRAWS)
    ]
    reading_all_sig = None
    if "desc_force_latest_map_all_sig" in ra_arms_out:
        l_as = float(ra_arms_out["desc_force_latest_map_all_sig"]["by_slice"]["python_assign_not_recent"]["delta_vocab_vs_as_is"]["mean"])
        f_as = float(ra_arms_out["desc_ctrl_i_force_other_map_all_sig"]["by_slice"]["python_assign_not_recent"]["forced_token_vocab_top1"]["mean"])
        reading_all_sig = {"lift_py_nr": l_as, "ctrl_i_forced_vocab": f_as, "reading": gio_mod.decide_reaim_reading(l_as, f_as)}

    rep = {
        "status": "OK",
        "authority_ref": "Author Note 2026-12-05 ~23:55 PT, Item 7 (Map-named GROUP KNOCK-OUT & RE-AIM arms on unseen 20261220 & 20261221)",
        "zero_text_stored": True,
        "script_sha256": script_sha,
        "parent_get_it_out_sha256": EXPECTED_GETOUT_SHA,
        "source_layer_write_map_sha256": lwm_sha,
        "item7_selection_used": sel,
        "runtime_env": env_meta,
        "group_ko_unseen_20261220": {
            "dataset": {"seed": gio_mod.SEED_GETOUT_KO, "n": n_ko, "prompts_sha256": dig_ko},
            "arms": ko_arms_out,
        },
        "re_aim_unseen_20261221": {
            "dataset": {"seed": gio_mod.SEED_GETOUT_REAIM, "n": n_ra, "prompts_sha256": dig_ra},
            "ctrl_i_targets": {"strict_non_recency": n_non_rec, "recency_fallback": n_rec_fb, "n": n_ra},
            "ctrl_ii_pool_policy": {str(k): v for k, v in ctrl_policy.items()},
            "preregistered_reading_map_top_k5": {
                "verdict": verdict_i7_ra,
                "lift_py_nr_vocab": round(lift_py, 6),
                "ctrl_i_forced_vocab_py_nr": round(c1_forced_vocab, 6),
                "ctrl_i_forced_9d_py_nr": round(c1_forced_9d, 6),
                "ctrl_ii_lifts_py_nr": [round(x, 6) for x in ctrl_ii_lifts],
                "ctrl_ii_mean_lift_py_nr": round(float(np.mean(ctrl_ii_lifts)), 6),
            },
            "descriptive_reading_map_all_sig": reading_all_sig,
            "arms": ra_arms_out,
        },
        "elapsed_sec": round(time.time() - t0, 2),
    }
    out_p = Path(args.out_json)
    sha = cu_mod.check_privacy_and_write(rep, out_p)
    print(
        f"[ITEM7 DONE] re_aim_verdict={verdict_i7_ra} | lift_py_nr={lift_py:+.4f} | ctrl_i_forced={c1_forced_vocab:.4f} "
        f"| ctrl_ii_mean={float(np.mean(ctrl_ii_lifts)):+.4f} | elapsed={rep['elapsed_sec']:.1f}s | sha={sha[:12]}",
        flush=True,
    )


def main() -> None:
    warnings.filterwarnings("ignore", message=".*copying from a non-meta parameter.*")
    ap = argparse.ArgumentParser(description="GET IT OUT Additions: margin_dist, layer_write_map (L16-L27), item7_ko_and_reaim")
    ap.add_argument("--mode", choices=("self_test", "margin_dist", "layer_write_map", "item7_ko_and_reaim"), required=True)
    ap.add_argument("--device", type=str, default="cuda:0")
    ap.add_argument("--dtype", choices=("fp32", "bf16"), default="fp32")
    ap.add_argument("--cpu-threads", type=int, default=14)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--runner-up-json", type=str, default="")
    ap.add_argument("--layer-map-json", type=str, default="")
    ap.add_argument("--out-json", type=str, default="")
    ap.add_argument("--local-files-only", action="store_true")
    args = ap.parse_args()

    if args.mode == "self_test":
        mode_self_test()
    elif args.mode == "margin_dist":
        assert args.out_json, "--out-json required"
        mode_margin_dist(args)
    elif args.mode == "layer_write_map":
        assert args.out_json, "--out-json required"
        mode_layer_write_map(args)
    elif args.mode == "item7_ko_and_reaim":
        assert args.out_json, "--out-json required"
        mode_item7_ko_and_reaim(args)


if __name__ == "__main__":
    main()
