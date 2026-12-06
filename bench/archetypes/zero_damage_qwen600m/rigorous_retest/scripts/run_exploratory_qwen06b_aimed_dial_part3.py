#!/usr/bin/env python3
"""
COOL / UN-COOL Follow-Ups:
  - CONTROL-NO-PARTNER (Part 1 addendum: 22 heads neither selectors nor KV partners, layer-matched, 5 draws)
  - Part 2 descriptive per-head table enricher (per-seed exact & stale aim + fitted per-head b; locked contrasts untouched)
  - PART 3 "AIMED DIAL" (pre-registered inference-only intervention on untouched Qwen3-0.6B-Base)

Authority: Author's Reply (2026-12-05 ~22:05 PT) (paper agent), Points 1-4.

Reuses WITHOUT modifying:
  - `run_exploratory_qwen06b_cold_heads_cuda.py` (`15ab89e6...`)
  - `run_exploratory_qwen06b_cool_uncool.py` (`8e765dc0...`)

Disjoint datasets (0 internal dup & 0 pairwise prompt overlap across ALL 11 sets):
  - Prior / reserved (9 sets): 20261205..20261213
  - Part 3 "AIMED DIAL" fresh sets:
      * 20261214: Part 3 TUNE (N=400; 4 layouts x 2 cond x 50 items)
      * 20261215: Part 3 CONFIRM (N=1,280; 4 layouts x 2 cond x 160 items; scored ONCE)

Part 3 head classes (within the fixed 22 selector-like heads from `a9a921f`, fixed on Part 3 TUNE
`as_is`, ALL `not_recent` items n=200, and written to disk BEFORE CONFIRM):
  - LATEST: aim_exact_pos >= 0.60 AND aim_stale_pos <= 0.30
  - STALE:  aim_stale_pos >= 0.50   (disjoint from LATEST by definition!)
  - All other heads untouched (b = 1.0).

Part 3 arms:
  - SHARPEN-LATEST: b_L in {1.5, 2.0, 3.0}
  - SOFTEN-STALE:   b_S in {0.25, 0.5, 0.75}
  - BOTH:           (b_L*, b_S*) chosen jointly on TUNE by `python_assign not_recent`, ties broken by
                    accuracy over ALL 400 TUNE items (tertiary: py_nr mean digit_prob_ans, then smallest
                    |log(b_L)| + |log(b_S)|)
  - REVERSED:       sharpen STALE by b_L*, soften LATEST by b_S*
  (Descriptive solo-at-joint rows also evaluated on CONFIRM if b_L_solo != b_L* or b_S_solo != b_S*.)

Part 3 primary contrasts (`python_assign not_recent`, n=160, paired by item, clustered by problem,
10,000 bootstrap resamples, Bonferroni **97.5%** two-sided CI `[0.0125, 0.9875]`):
  (5) BOTH minus as_is
  (6) BOTH minus REVERSED
Key secondary (with 95% & 97.5% CI): `all_1280` accuracy, BOTH minus as_is.

Inference only. Zero downloads (--local-files-only). Zero Mac files. Zero paper/ edits.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

import run_exploratory_qwen06b_cold_heads_cuda as base_mod  # noqa: E402
import run_exploratory_qwen06b_cool_uncool as cu_mod  # noqa: E402

EXPECTED_BASE_SHA = "15ab89e64e00267b3f4f61238937e14ca951d93379ab235795e64cab6e9844fe"
EXPECTED_CU_SHA = "8e765dc0d4a7c018aa3921918ed271da2bb17482fb2d0723c1f974c862fb85e2"

GROUP_40_SET: frozenset[tuple[int, int]] = frozenset(cu_mod.GROUP_40_HEADS)
NOPARTNER_SEED_BASE = 202612110

SEED_P3_TUNE = 20261214
N_PER_CELL_P3_TUNE = 50  # 4 x 2 x 50 = 400
SEED_P3_CONFIRM = 20261215
N_PER_CELL_P3_CONFIRM = 160  # 4 x 2 x 160 = 1,280
BOOT_SEED_P3 = 20261215
N_BOOT = 10000

B_L_GRID: tuple[float, ...] = (1.5, 2.0, 3.0)
B_S_GRID: tuple[float, ...] = (0.25, 0.5, 0.75)

LATEST_MIN_EXACT = 0.60
LATEST_MAX_STALE = 0.30
STALE_MIN_STALE = 0.50


def make_control_nopartner_draws(n_draws: int = 5) -> list[tuple[tuple[int, int], ...]]:
    """Layer-matched 22-head random draws excluding BOTH the 22 selectors AND their 18 KV partners."""
    draws: list[tuple[tuple[int, int], ...]] = []
    for d in range(n_draws):
        rng = np.random.default_rng(NOPARTNER_SEED_BASE + d)
        heads: list[tuple[int, int]] = []
        for l, k in cu_mod.SEL_LAYER_COUNTS.items():
            pool = [h for h in range(cu_mod.N_HEADS) if (l, h) not in GROUP_40_SET]
            assert len(pool) >= k, f"Layer {l} no-partner pool too small: {len(pool)} < {k}"
            chosen = sorted(int(x) for x in rng.choice(pool, size=k, replace=False))
            heads.extend((l, h) for h in chosen)
        t = tuple(heads)
        assert len(t) == 22 and len(set(t)) == 22
        assert GROUP_40_SET.isdisjoint(t)
        assert sum(1 for (l, h) in t if (l, h ^ 1) in cu_mod.FIXED_22_SET) == 0
        assert dict(sorted(Counter(l for l, _ in t).items())) == cu_mod.SEL_LAYER_COUNTS
        draws.append(t)
    return draws


def verify_all_11_datasets_disjoint() -> dict[str, Any]:
    """Assert 0 internal duplicates & 0 pairwise prompt overlap across ALL 11 datasets (20261205..20261215)."""
    specs: list[tuple[str, int, int, str | None]] = list(cu_mod.PRIOR_SPECS) + [
        ("cool_p1_tune", cu_mod.SEED_P1_TUNE, cu_mod.N_PER_CELL_P1_TUNE, "43fbcfcaa4d4"),
        ("cool_p1_confirm", cu_mod.SEED_P1_CONFIRM, cu_mod.N_PER_CELL_P1_CONFIRM, "3c27ea93c2df"),
        ("cool_p2_tune", cu_mod.SEED_P2_TUNE, cu_mod.N_PER_CELL_P2_TUNE, "f31a0b3696e6"),
        ("cool_p2_confirm", cu_mod.SEED_P2_CONFIRM, cu_mod.N_PER_CELL_P2_CONFIRM, "4bd61bd80881"),
        ("aimed_p3_tune", SEED_P3_TUNE, N_PER_CELL_P3_TUNE, None),
        ("aimed_p3_confirm", SEED_P3_CONFIRM, N_PER_CELL_P3_CONFIRM, None),
    ]
    sets: dict[str, set[str]] = {}
    info: dict[str, Any] = {}
    for nm, sd, npc, pref in specs:
        its = base_mod.generate_lookup_dataset(seed=sd, n_per_cell=npc)
        dig = cu_mod.prompts_sha256(its)
        if pref is not None:
            assert dig.startswith(pref), f"{nm} digest mismatch: {dig} vs {pref}"
        ps = {it["prompt"] for it in its}
        assert len(ps) == len(its), f"Internal dup in {nm}"
        for pn, prev in sets.items():
            assert len(ps.intersection(prev)) == 0, f"Overlap between {nm} and {pn}"
        sets[nm] = ps
        info[nm] = {"seed": sd, "n": len(its), "n_per_cell": npc, "prompts_sha256": dig}
    return info


def boot_ci_975(arr: np.ndarray, n_boot: int = N_BOOT, seed: int = BOOT_SEED_P3) -> dict[str, Any]:
    """Return both 95% [0.025, 0.975] and Bonferroni 97.5% [0.0125, 0.9875] percentile CIs (2 contrasts)."""
    a = np.asarray(arr, dtype=np.float64)
    n = int(a.shape[0])
    m = float(a.mean())
    sd = float(a.std(ddof=1)) if n > 1 else 0.0
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    bm = a[idx].mean(axis=1)
    lo95, hi95 = float(np.quantile(bm, 0.025)), float(np.quantile(bm, 0.975))
    lo975, hi975 = float(np.quantile(bm, 0.0125)), float(np.quantile(bm, 0.9875))
    return {
        "n": n,
        "n_boot": n_boot,
        "mean": round(m, 6),
        "sd": round(sd, 6),
        "ci95": [round(lo95, 6), round(hi95, 6)],
        "ci95_gt_0": bool(lo95 > 0.0),
        "ci95_lt_0": bool(hi95 < 0.0),
        "ci975_bonf": [round(lo975, 6), round(hi975, 6)],
        "ci975_bonf_gt_0": bool(lo975 > 0.0),
        "ci975_bonf_lt_0": bool(hi975 < 0.0),
    }


def build_p3_contrast(
    arr_a: np.ndarray,
    arr_b: np.ndarray,
    tok_items: list[dict[str, Any]],
    seed_base: int,
    label_a: str,
    label_b: str,
) -> dict[str, Any]:
    is_nr = np.array([not it["is_recent"] for it in tok_items], dtype=bool)
    is_mr = ~is_nr
    out: dict[str, Any] = {"arm_a": label_a, "arm_b": label_b}
    specs = [
        ("python_assign_not_recent_PRIMARY", np.array([it["layout"] == "python_assign" and (not it["is_recent"]) for it in tok_items], dtype=bool), 1),
        ("kv_log_not_recent", np.array([it["layout"] == "kv_log" and (not it["is_recent"]) for it in tok_items], dtype=bool), 2),
        ("prose_ledger_not_recent", np.array([it["layout"] == "prose_ledger" and (not it["is_recent"]) for it in tok_items], dtype=bool), 3),
        ("table_rows_not_recent", np.array([it["layout"] == "table_rows" and (not it["is_recent"]) for it in tok_items], dtype=bool), 4),
        ("all_not_recent", is_nr, 5),
        ("all_most_recent", is_mr, 6),
        ("all_1280_KEY_SECONDARY", np.ones(len(tok_items), dtype=bool), 7),
    ]
    for nm, m, off in specs:
        xa = arr_a[m].astype(np.float64)
        xb = arr_b[m].astype(np.float64)
        n10 = int(np.sum((xa > 0.5) & (xb < 0.5)))
        n01 = int(np.sum((xa < 0.5) & (xb > 0.5)))
        out[nm] = {
            "mean_a": round(float(xa.mean()), 6),
            "mean_b": round(float(xb.mean()), 6),
            "paired_boot": boot_ci_975(xa - xb, seed=seed_base + off),
            "mcnemar_descriptive": {"n10": n10, "n01": n01, "exact_p": round(cu_mod.exact_mcnemar_p(n10, n01), 8)},
        }
    return out


def classify_fixed22_heads(per_head_nr: dict[str, dict[str, Any]]) -> tuple[list[tuple[int, int]], list[tuple[int, int]], list[tuple[int, int]]]:
    """Fixed rule on Part 3 TUNE as_is all_not_recent (n=200): LATEST, STALE, UNTOUCHED."""
    latest: list[tuple[int, int]] = []
    stale: list[tuple[int, int]] = []
    other: list[tuple[int, int]] = []
    for l, h in cu_mod.FIXED_22_SELECTOR_HEADS:
        st = per_head_nr[f"L{l}H{h}"]
        ae = float(st["aim_exact_pos"])
        as_ = float(st["aim_stale_pos"])
        is_l = (ae >= LATEST_MIN_EXACT) and (as_ <= LATEST_MAX_STALE)
        is_s = as_ >= STALE_MIN_STALE
        assert not (is_l and is_s), f"Non-disjoint head L{l}H{h}: {ae}, {as_}"
        if is_l:
            latest.append((l, h))
        elif is_s:
            stale.append((l, h))
        else:
            other.append((l, h))
    return latest, stale, other


def make_dual_b_map(
    latest_heads: list[tuple[int, int]],
    b_l: float,
    stale_heads: list[tuple[int, int]],
    b_s: float,
) -> dict[int, np.ndarray]:
    assert set(latest_heads).isdisjoint(stale_heads)
    hb: dict[tuple[int, int], float] = {}
    if b_l != 1.0:
        for lh in latest_heads:
            hb[lh] = float(b_l)
    if b_s != 1.0:
        for sh in stale_heads:
            hb[sh] = float(b_s)
    return cu_mod.per_head_b_to_b_map(hb)


def select_best_pair(grid_rows: list[dict[str, Any]]) -> tuple[float, float, dict[str, Any]]:
    """Choose (b_L, b_S) by py_nr vocab_top1, ties broken by all_400 vocab_top1 (author's rule)."""
    scored = []
    for r in grid_rows:
        bl, bs = float(r["b_L"]), float(r["b_S"])
        key = (
            float(r["py_nr_vocab_top1"]),
            float(r["all_400_vocab_top1"]),
            float(r["py_nr_digit_prob_ans"]),
            -(abs(math.log(bl)) + abs(math.log(bs))),
        )
        scored.append((key, bl, bs, r))
    scored.sort(key=lambda x: x[0], reverse=True)
    bk, bbl, bbs, br = scored[0]
    ties_py = [(r["b_L"], r["b_S"], r["all_400_vocab_top1"]) for k, _, _, r in scored if abs(k[0] - bk[0]) < 1e-12]
    ties_both = [(r["b_L"], r["b_S"]) for k, _, _, r in scored if abs(k[0] - bk[0]) < 1e-12 and abs(k[1] - bk[1]) < 1e-12]
    return bbl, bbs, {
        "b_L": bbl,
        "b_S": bbs,
        "tie_break_rule": "(py_nr_vocab_top1, all_400_vocab_top1, py_nr_digit_prob_ans, -(|log b_L| + |log b_S|))",
        "selected_py_nr_vocab_top1": round(bk[0], 6),
        "selected_all_400_vocab_top1": round(bk[1], 6),
        "selected_py_nr_digit_prob_ans": round(bk[2], 6),
        "tied_on_py_nr": ties_py,
        "tied_on_py_nr_and_all400": ties_both,
    }


def decide_part3_verdict(c5_gt0_975: bool, c6_gt0_975: bool, all1280_lt0_95: bool) -> str:
    if not c5_gt0_975:
        return "AIMED_DIAL_DOES_NOT_HELP"
    if all1280_lt0_95:
        return "AIMED_DIAL_TRADES_ITEMS"
    if c6_gt0_975:
        return "AIMED_DIAL_HELPS"
    return "AIMED_DIAL_REVERSED_NOT_BEATEN"


def mode_self_test() -> None:
    b_sha = base_mod.sha256_file(Path(base_mod.__file__))
    c_sha = base_mod.sha256_file(Path(cu_mod.__file__))
    assert b_sha == EXPECTED_BASE_SHA, b_sha
    assert c_sha == EXPECTED_CU_SHA, c_sha

    # Check no-partner draws (0 selectors, 0 KV partners, exact layer counts, deterministic)
    np_draws = make_control_nopartner_draws(5)
    assert np_draws == make_control_nopartner_draws(5)
    pool_sizes = {l: len([h for h in range(16) if (l, h) not in GROUP_40_SET]) for l in cu_mod.SEL_LAYERS}
    assert min(pool_sizes.values()) == 8  # L18: 5 selectors across 4 KV groups = 8 Q heads excluded -> 8 left

    # Check ALL 11 datasets disjoint
    ds = verify_all_11_datasets_disjoint()
    assert ds["aimed_p3_tune"]["n"] == 400
    assert ds["aimed_p3_confirm"]["n"] == 1280

    # Check classification disjointness on synthetic table
    fake_ph = {f"L{l}H{h}": {"aim_exact_pos": 0.45, "aim_stale_pos": 0.40} for (l, h) in cu_mod.FIXED_22_SELECTOR_HEADS}
    fake_ph["L18H2"] = {"aim_exact_pos": 0.90, "aim_stale_pos": 0.02}
    fake_ph["L19H5"] = {"aim_exact_pos": 0.35, "aim_stale_pos": 0.65}
    fake_ph["L16H7"] = {"aim_exact_pos": 0.60, "aim_stale_pos": 0.30}
    fake_ph["L20H14"] = {"aim_exact_pos": 0.45, "aim_stale_pos": 0.50}
    lat, stl, oth = classify_fixed22_heads(fake_ph)
    assert set(lat) == {(18, 2), (16, 7)}
    assert set(stl) == {(19, 5), (20, 14)}
    assert len(oth) == 18

    # Check tie-break by all_400
    rows = [
        {"b_L": 1.5, "b_S": 0.5, "py_nr_vocab_top1": 0.40, "all_400_vocab_top1": 0.31, "py_nr_digit_prob_ans": 0.35},
        {"b_L": 2.0, "b_S": 0.5, "py_nr_vocab_top1": 0.40, "all_400_vocab_top1": 0.34, "py_nr_digit_prob_ans": 0.30},
    ]
    bl, bs, _ = select_best_pair(rows)
    assert (bl, bs) == (2.0, 0.5)

    # Verdict logic
    assert decide_part3_verdict(True, True, False) == "AIMED_DIAL_HELPS"
    assert decide_part3_verdict(True, True, True) == "AIMED_DIAL_TRADES_ITEMS"
    assert decide_part3_verdict(True, False, True) == "AIMED_DIAL_TRADES_ITEMS"
    assert decide_part3_verdict(True, False, False) == "AIMED_DIAL_REVERSED_NOT_BEATEN"
    assert decide_part3_verdict(False, True, False) == "AIMED_DIAL_DOES_NOT_HELP"

    # Bootstrap 97.5% wider than 95%
    rng = np.random.default_rng(7)
    bc = boot_ci_975(rng.normal(0.05, 0.2, size=160), seed=7)
    assert bc["ci975_bonf"][0] <= bc["ci95"][0] and bc["ci975_bonf"][1] >= bc["ci95"][1]

    print(
        f"[SELF_TEST PASS] base={b_sha[:12]} cu={c_sha[:12]} | 11 datasets 0 overlap | "
        f"p3_tune={ds['aimed_p3_tune']['prompts_sha256'][:12]} "
        f"p3_conf={ds['aimed_p3_confirm']['prompts_sha256'][:12]} | "
        f"5 no-partner draws (0 selectors, 0 KV partners, min_pool={min(pool_sizes.values())}) | "
        f"classify/tie-break/verdicts OK",
        flush=True,
    )


def mode_part1_ctrl_nopartner(args: argparse.Namespace) -> None:
    """Evaluate CONTROL-NO-PARTNER (5 draws) on Part 1 CONFIRM (seed=20261211) & merge into Part 1 JSON."""
    from transformers import AutoModelForCausalLM, AutoTokenizer

    assert base_mod.sha256_file(Path(base_mod.__file__)) == EXPECTED_BASE_SHA
    assert base_mod.sha256_file(Path(cu_mod.__file__)) == EXPECTED_CU_SHA
    script_sha = base_mod.sha256_file(Path(__file__))
    t0 = time.time()

    p1_path = Path(args.part1_json)
    assert p1_path.exists(), f"Missing Part 1 JSON: {p1_path}"
    report = json.loads(p1_path.read_text(encoding="utf-8"))
    b_star = float(report["part1_tune"]["selection"]["b_star"])
    assert abs(b_star - 0.75) < 1e-9, f"Unexpected b_star: {b_star}"

    device, dtype, env_meta = cu_mod.setup_device_dtype(args.device, args.dtype, args.cpu_threads)
    tok = AutoTokenizer.from_pretrained(base_mod.MODEL_ID, local_files_only=args.local_files_only)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    model = AutoModelForCausalLM.from_pretrained(
        base_mod.MODEL_ID, dtype=dtype, attn_implementation="eager", local_files_only=args.local_files_only
    ).to(device)
    model.eval()

    np_draws = make_control_nopartner_draws(5)
    cache_dir = Path(args.cache_dir) if args.cache_dir else p1_path.parent / "cache"
    cache_dir.mkdir(parents=True, exist_ok=True)

    if args.nll_mode != "only":
        conf_items = base_mod.generate_lookup_dataset(seed=cu_mod.SEED_P1_CONFIRM, n_per_cell=cu_mod.N_PER_CELL_P1_CONFIRM)
        tok_conf, digit_id_list = base_mod.tokenize_and_locate(conf_items, tok)
        cu_mod.enrich_tok_items(tok_conf)
        py_nr_c = np.array([it["layout"] == "python_assign" and (not it["is_recent"]) for it in tok_conf], dtype=bool)
        is_nr_c = np.array([not it["is_recent"] for it in tok_conf], dtype=bool)

        print(f"[P1 CTRL-NO-PARTNER] Confirming bit-exact as_is & cool_bstar ({b_star}) + 5 no-partner draws ({args.device}/{args.dtype})", flush=True)
        r_asis = cu_mod.eval_lookup_intervention(model, tok_conf, digit_id_list, pad_id, {}, device, dtype, batch_size=args.batch_size, capture_attn=False)
        r_cool = cu_mod.eval_lookup_intervention(model, tok_conf, digit_id_list, pad_id, cu_mod.heads_to_b_map(cu_mod.FIXED_22_SELECTOR_HEADS, b_star), device, dtype, batch_size=args.batch_size, capture_attn=False)
        asis_py = float(r_asis["hit_vocab"][py_nr_c].mean())
        cool_py = float(r_cool["hit_vocab"][py_nr_c].mean())
        asis_all = float(r_asis["hit_vocab"].mean())
        cool_all = float(r_cool["hit_vocab"].mean())
        ref_asis_py = float(report["part1_confirm"]["rows"]["as_is"]["by_layout"]["python_assign"]["not_recent"]["vocab_top1"]["mean"])
        ref_cool_py = float(report["part1_confirm"]["rows"]["cool_bstar"]["by_layout"]["python_assign"]["not_recent"]["vocab_top1"]["mean"])
        assert abs(asis_py - ref_asis_py) < 1e-9, f"as_is mismatch: {asis_py} vs {ref_asis_py}"
        assert abs(cool_py - ref_cool_py) < 1e-9, f"cool_bstar mismatch: {cool_py} vs {ref_cool_py}"
        print(f"  [VERIFIED MATCH] as_is py_nr={asis_py:.4f} all={asis_all:.4f} | cool_bstar py_nr={cool_py:.4f} all={cool_all:.4f}", flush=True)

        draw_rows: dict[str, Any] = {}
        draw_hits: list[np.ndarray] = []
        for di, dh in enumerate(np_draws):
            ts = time.time()
            rd = cu_mod.eval_lookup_intervention(model, tok_conf, digit_id_list, pad_id, cu_mod.heads_to_b_map(dh, b_star), device, dtype, batch_size=args.batch_size, capture_attn=True)
            sm = cu_mod.summarize_lookup_row(rd, tok_conf, digit_id_list, boot_seed=cu_mod.BOOT_SEED_P1 + 90000 + di * 200)
            sm["description"] = f"b*={b_star} on layer-matched 22 non-selector, non-KV-partner draw {di} (0 selectors, 0 partners)"
            sm["heads"] = [f"L{l}H{h}" for (l, h) in dh]
            sm["n_kv_partners_of_selectors"] = 0
            sm["elapsed_sec"] = round(time.time() - ts, 2)
            draw_rows[f"control_nopartner_draw{di}"] = sm
            draw_hits.append(rd["hit_vocab"].astype(np.float64))
            print(
                f"  [CTRL-NP draw{di}] py_nr={sm['by_layout']['python_assign']['not_recent']['vocab_top1']['mean']:.4f} "
                f"kv_nr={sm['by_layout']['kv_log']['not_recent']['vocab_top1']['mean']:.4f} "
                f"prose_nr={sm['by_layout']['prose_ledger']['not_recent']['vocab_top1']['mean']:.4f} "
                f"all_nr={sm['overall']['not_recent']['vocab_top1']['mean']:.4f} "
                f"all_1280={sm['overall']['all']['vocab_top1']['mean']:.4f} ({time.time()-ts:.1f}s)",
                flush=True,
            )

        np_mean = np.mean(draw_hits, axis=0)
        c_cool_np = cu_mod.build_p1_contrast(
            r_cool["hit_vocab"], np_mean, tok_conf, cu_mod.BOOT_SEED_P1 + 95000, f"cool(b*={b_star})", "control_nopartner_5draw_mean", False
        )
        c_np_asis = cu_mod.build_p1_contrast(
            np_mean, r_asis["hit_vocab"], tok_conf, cu_mod.BOOT_SEED_P1 + 96000, "control_nopartner_5draw_mean", "as_is", False
        )
        indiv = {
            f"draw{d}": cu_mod.build_p1_contrast(
                r_cool["hit_vocab"], draw_hits[d], tok_conf, cu_mod.BOOT_SEED_P1 + 97000 + d * 100, f"cool(b*={b_star})", f"control_nopartner_draw{d}", True
            )["python_assign_not_recent_PRIMARY"]
            for d in range(5)
        }

        report["author_plain_reading_note"] = (
            "Accepted verdict: WARMING_IMPROVES_LOOKUP_BY_ITSELF_B_LT_1 (Author's Reply 2026-12-05 ~22:05 PT). "
            "Plain reading: sharpening (b > 1) hurts python_assign not_recent monotonically on TUNE (0.28 -> 0.16); "
            "b* = 0.75 gives +5.00 pts on python_assign not_recent (0.2250 -> 0.2750, 98.75% CI [+0.0125, +0.1000]) "
            "with no net change over all 1,280 items (0.3102 vs 0.3094, diff -0.00078); "
            "b = 0.50 costs -8.13 pts on prose_ledger not_recent (0.7125 -> 0.6312, 98.75% CI [-0.14375, -0.02500])."
        )
        report["registered_control_partner_stratification_note"] = (
            "In the 5 pre-registered CONTROL draws (which excluded only the 22 selectors, not their 18 KV partners), "
            "the two draws with 3 KV partners sit below as_is=0.2250 (draw2=0.2125 [3 partners], draw4=0.2000 [3 partners]), "
            "while the three draws with 4-6 KV partners sit near COOL=0.2750 (draw0=0.2687 [6], draw1=0.2562 [4], draw3=0.2750 [4])."
        )
        report["part1_control_nopartner_addendum"] = {
            "authority_ref": "Author's Reply (2026-12-05 ~22:05 PT), Point 2: CONTROL-NO-PARTNER (descriptive addendum; locked Part 1 contrasts unchanged)",
            "script_sha256": script_sha,
            "runtime_env": {**env_meta, "attn_implementation": "eager", "batch_size": args.batch_size},
            "rng_seed_base": NOPARTNER_SEED_BASE,
            "bit_exact_match_as_is_py_nr": asis_py,
            "bit_exact_match_cool_bstar_py_nr": cool_py,
            "per_draw_py_nr": [draw_rows[f"control_nopartner_draw{d}"]["by_layout"]["python_assign"]["not_recent"]["vocab_top1"]["mean"] for d in range(5)],
            "pooled_py_nr": cu_mod.boot_ci_9875(np_mean[py_nr_c], seed=cu_mod.BOOT_SEED_P1 + 94001),
            "pooled_all_nr": cu_mod.boot_ci_9875(np_mean[is_nr_c], seed=cu_mod.BOOT_SEED_P1 + 94002),
            "pooled_all_1280": cu_mod.boot_ci_9875(np_mean, seed=cu_mod.BOOT_SEED_P1 + 94003),
            "contrast_cool_minus_control_nopartner": c_cool_np,
            "contrast_control_nopartner_minus_as_is": c_np_asis,
            "descriptive_cool_minus_each_nopartner_draw": indiv,
            "draws": draw_rows,
            "nll_wt2_and_vault": None,
            "elapsed_sec": round(time.time() - t0, 2),
        }
        sha = cu_mod.check_privacy_and_write(report, p1_path)
        pb = c_cool_np["python_assign_not_recent_PRIMARY"]["paired_boot"]
        print(
            f"[P1 CTRL-NO-PARTNER SAVED] mean_np={c_cool_np['python_assign_not_recent_PRIMARY']['mean_b']:.4f} "
            f"per_draw={report['part1_control_nopartner_addendum']['per_draw_py_nr']} | "
            f"cool-np={pb['mean']:+.5f} ci95={pb['ci95']} ci9875={pb['ci9875_bonf']} | "
            f"elapsed={time.time()-t0:.1f}s | sha={sha[:12]}",
            flush=True,
        )

    if args.nll_mode in ("full", "only"):
        wt2_blocks, vault_seqs = cu_mod.load_wt2_and_vault(tok, Path(args.wikitext2_json), Path(args.vault_jsonl))
        tag_env = f"{args.device.replace(':', '_')}_{args.dtype}"
        as_is_cp = cache_dir / f"p1_nll_{tag_env}_as_is.json"
        if as_is_cp.exists():
            as_is_nll = json.loads(as_is_cp.read_text(encoding="utf-8"))
        else:
            as_is_nll = cu_mod.eval_wt2_and_vault_nll(model, wt2_blocks, vault_seqs, pad_id, {}, device, dtype, batch_size=args.nll_batch_size, attn_mode="sdpa")
            as_is_cp.write_text(json.dumps(as_is_nll), encoding="utf-8")
        np_nlls = {}
        for di, dh in enumerate(np_draws):
            cp = cache_dir / f"p1_nll_{tag_env}_control_nopartner_draw{di}.json"
            if cp.exists():
                rn = json.loads(cp.read_text(encoding="utf-8"))
            else:
                rn = cu_mod.eval_wt2_and_vault_nll(model, wt2_blocks, vault_seqs, pad_id, cu_mod.heads_to_b_map(dh, b_star), device, dtype, batch_size=args.nll_batch_size, attn_mode="sdpa")
                cp.write_text(json.dumps(rn), encoding="utf-8")
            np_nlls[f"control_nopartner_draw{di}"] = {
                "wt2_nll": rn["wt2_nll"],
                "delta_wt2_vs_as_is": round(rn["wt2_nll"] - as_is_nll["wt2_nll"], 6),
                "vault_nll": rn["vault_nll"],
                "delta_vault_vs_as_is": round(rn["vault_nll"] - as_is_nll["vault_nll"], 6),
            }
            print(f"  [P1 NP NLL draw{di}] wt2={rn['wt2_nll']:.5f} vault={rn['vault_nll']:.5f}", flush=True)
        wm = float(np.mean([v["wt2_nll"] for v in np_nlls.values()]))
        vm = float(np.mean([v["vault_nll"] for v in np_nlls.values()]))
        report["part1_control_nopartner_addendum"]["nll_wt2_and_vault"] = {
            "runtime_env": {**env_meta, "attn_implementation": "sdpa", "batch_size": args.nll_batch_size},
            "pooled_wt2_nll_mean": round(wm, 6),
            "pooled_delta_wt2_vs_as_is": round(wm - as_is_nll["wt2_nll"], 6),
            "pooled_vault_nll_mean": round(vm, 6),
            "pooled_delta_vault_vs_as_is": round(vm - as_is_nll["vault_nll"], 6),
            "per_draw": np_nlls,
        }
        sha = cu_mod.check_privacy_and_write(report, p1_path)
        print(f"[P1 CTRL-NO-PARTNER NLL MERGED] sha={sha[:12]}", flush=True)


def mode_part3(args: argparse.Namespace) -> None:
    """PART 3 'AIMED DIAL': pre-registered dual-sign scaling of LATEST vs STALE selector heads."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    assert base_mod.sha256_file(Path(base_mod.__file__)) == EXPECTED_BASE_SHA
    assert base_mod.sha256_file(Path(cu_mod.__file__)) == EXPECTED_CU_SHA
    script_sha = base_mod.sha256_file(Path(__file__))
    t_all = time.time()

    ds_info = verify_all_11_datasets_disjoint()
    device, dtype, env_meta = cu_mod.setup_device_dtype(args.device, args.dtype, args.cpu_threads)
    out_p = Path(args.out_json)
    cache_dir = Path(args.cache_dir) if args.cache_dir else out_p.parent / "cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    classes_p = out_p.parent / "p3_locked_classes_before_confirm.json"

    tok = AutoTokenizer.from_pretrained(base_mod.MODEL_ID, local_files_only=args.local_files_only)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    assert pad_id is not None
    wt2_blocks, vault_seqs = cu_mod.load_wt2_and_vault(tok, Path(args.wikitext2_json), Path(args.vault_jsonl))

    model = AutoModelForCausalLM.from_pretrained(
        base_mod.MODEL_ID, dtype=dtype, attn_implementation="eager", local_files_only=args.local_files_only
    ).to(device)
    model.eval()

    if args.nll_mode == "only":
        assert out_p.exists(), f"--nll-mode only requires existing Part 3 JSON at {out_p}"
        report = json.loads(out_p.read_text(encoding="utf-8"))
        latest_heads = [tuple(int(x) for x in s[1:].split("H")) for s in report["locked_head_classes"]["LATEST"]]
        stale_heads = [tuple(int(x) for x in s[1:].split("H")) for s in report["locked_head_classes"]["STALE"]]
        b_l_solo = float(report["part3_tune"]["selection_sharpen_latest_solo"]["b_L"])
        b_s_solo = float(report["part3_tune"]["selection_soften_stale_solo"]["b_S"])
        b_l_star = float(report["part3_tune"]["selection_both_joint"]["b_L"])
        b_s_star = float(report["part3_tune"]["selection_both_joint"]["b_S"])
        tune_items = base_mod.generate_lookup_dataset(seed=SEED_P3_TUNE, n_per_cell=N_PER_CELL_P3_TUNE)
        tok_tune, _ = base_mod.tokenize_and_locate(tune_items, tok)
        cu_mod.enrich_tok_items(tok_tune)
        nll_parity = cu_mod.run_parity_checks(model, tok_tune, wt2_blocks, vault_seqs, pad_id, device, dtype)
    else:
        tune_items = base_mod.generate_lookup_dataset(seed=SEED_P3_TUNE, n_per_cell=N_PER_CELL_P3_TUNE)
        tok_tune, digit_id_list = base_mod.tokenize_and_locate(tune_items, tok)
        cu_mod.enrich_tok_items(tok_tune)
        py_nr_t = np.array([it["layout"] == "python_assign" and (not it["is_recent"]) for it in tok_tune], dtype=bool)

        conf_items = base_mod.generate_lookup_dataset(seed=SEED_P3_CONFIRM, n_per_cell=N_PER_CELL_P3_CONFIRM)
        tok_conf, digit_id_list_c = base_mod.tokenize_and_locate(conf_items, tok)
        assert digit_id_list == digit_id_list_c
        cu_mod.enrich_tok_items(tok_conf)

        # 1. Parity checks (incl. dual-sign mixed multiplier sibling isolation!)
        parity = cu_mod.run_parity_checks(model, tok_tune, wt2_blocks, vault_seqs, pad_id, device, dtype)
        dual_map_test = make_dual_b_map([(18, 2)], 2.0, [(18, 5)], 0.5)
        assert abs(dual_map_test[18][2] - 2.0) < 1e-12 and abs(dual_map_test[18][5] - 0.5) < 1e-12
        assert abs(dual_map_test[18][3] - 1.0) < 1e-12 and abs(dual_map_test[18][4] - 1.0) < 1e-12

        # 2. Classify fixed 22 heads on Part 3 TUNE (as_is, ALL not_recent items n=200) & write BEFORE CONFIRM!
        print(f"[P3 STEP 1: CLASSIFY] TUNE N={len(tok_tune)} seed={SEED_P3_TUNE} as_is ({args.device}/{args.dtype})", flush=True)
        ts = time.time()
        r_t_asis = cu_mod.eval_lookup_intervention(model, tok_tune, digit_id_list, pad_id, {}, device, dtype, batch_size=args.batch_size)
        sm_t_asis = cu_mod.summarize_lookup_row(r_t_asis, tok_tune, digit_id_list, boot_seed=SEED_P3_TUNE + 10)
        latest_heads, stale_heads, other_heads = classify_fixed22_heads(sm_t_asis["fixed22_per_head_not_recent"])
        assert len(latest_heads) >= 1, "No LATEST heads met criterion on Part 3 TUNE!"
        assert len(stale_heads) >= 1, "No STALE heads met criterion on Part 3 TUNE!"

        locked_cls_rec = {
            "recorded_utc_before_confirm": datetime.now(timezone.utc).isoformat(),
            "tune_seed": SEED_P3_TUNE,
            "tune_n_total": len(tok_tune),
            "tune_n_not_recent": 200,
            "pool": "fixed_22_selector_heads_from_a9a921f_no_reselection",
            "rule": f"LATEST: aim_exact_pos >= {LATEST_MIN_EXACT} AND aim_stale_pos <= {LATEST_MAX_STALE}; STALE: aim_stale_pos >= {STALE_MIN_STALE}; all other heads untouched (b=1.0).",
            "LATEST": [f"L{l}H{h}" for (l, h) in latest_heads],
            "n_LATEST": len(latest_heads),
            "STALE": [f"L{l}H{h}" for (l, h) in stale_heads],
            "n_STALE": len(stale_heads),
            "UNTOUCHED_OF_22": [f"L{l}H{h}" for (l, h) in other_heads],
            "n_UNTOUCHED_OF_22": len(other_heads),
            "tune_as_is_py_nr": round(float(r_t_asis["hit_vocab"][py_nr_t].mean()), 6),
            "tune_as_is_all_400": round(float(r_t_asis["hit_vocab"].mean()), 6),
            "tune_as_is_per_head_all_nr_200": sm_t_asis["fixed22_per_head_not_recent"],
            "tune_as_is_per_head_py_nr_50": sm_t_asis["fixed22_per_head_python_assign_not_recent"],
        }
        cls_sha = cu_mod.check_privacy_and_write(locked_cls_rec, classes_p)
        locked_cls_rec["pre_confirm_file_sha256"] = cls_sha
        print(
            f"  [LOCKED CLASSES sha={cls_sha[:12]} ({time.time()-ts:.1f}s)]\n"
            f"    LATEST ({len(latest_heads)}): {locked_cls_rec['LATEST']}\n"
            f"    STALE  ({len(stale_heads)}): {locked_cls_rec['STALE']}\n"
            f"    OTHER  ({len(other_heads)}): {locked_cls_rec['UNTOUCHED_OF_22']}\n"
            f"    as_is TUNE: py_nr={locked_cls_rec['tune_as_is_py_nr']:.4f} all_400={locked_cls_rec['tune_as_is_all_400']:.4f}",
            flush=True,
        )

        # 3. TUNE sweeps: SHARPEN-LATEST (3), SOFTEN-STALE (3), BOTH (3x3 = 9)
        def _eval_tune(label: str, bl: float, bs: float, bm: dict[int, np.ndarray], soff: int) -> dict[str, Any]:
            t1 = time.time()
            rr = cu_mod.eval_lookup_intervention(model, tok_tune, digit_id_list, pad_id, bm, device, dtype, batch_size=args.batch_size, capture_attn=False)
            py_a = float(rr["hit_vocab"][py_nr_t].mean())
            py_p = float(rr["digit_prob_ans"][py_nr_t].mean())
            all_a = float(rr["hit_vocab"].mean())
            is_nr_t = np.array([not it["is_recent"] for it in tok_tune], dtype=bool)
            pr_nr_t = np.array([it["layout"] == "prose_ledger" and (not it["is_recent"]) for it in tok_tune], dtype=bool)
            kv_nr_t = np.array([it["layout"] == "kv_log" and (not it["is_recent"]) for it in tok_tune], dtype=bool)
            rec = {
                "label": label,
                "b_L": bl,
                "b_S": bs,
                "py_nr_vocab_top1": round(py_a, 6),
                "py_nr_digit_prob_ans": round(py_p, 6),
                "kv_nr_vocab_top1": round(float(rr["hit_vocab"][kv_nr_t].mean()), 6),
                "prose_nr_vocab_top1": round(float(rr["hit_vocab"][pr_nr_t].mean()), 6),
                "all_nr_vocab_top1": round(float(rr["hit_vocab"][is_nr_t].mean()), 6),
                "all_mr_vocab_top1": round(float(rr["hit_vocab"][~is_nr_t].mean()), 6),
                "all_400_vocab_top1": round(all_a, 6),
                "elapsed_sec": round(time.time() - t1, 2),
            }
            print(
                f"  [P3 TUNE {label:<18}] py_nr={py_a:.4f} all400={all_a:.4f} (p_ans={py_p:.4f}) "
                f"kv={rec['kv_nr_vocab_top1']:.4f} prose={rec['prose_nr_vocab_top1']:.4f} ({rec['elapsed_sec']:.1f}s)",
                flush=True,
            )
            return rec

        tune_sl = [_eval_tune(f"SL(bL={bl:g})", bl, 1.0, make_dual_b_map(latest_heads, bl, stale_heads, 1.0), i) for i, bl in enumerate(B_L_GRID)]
        tune_ss = [_eval_tune(f"SS(bS={bs:g})", 1.0, bs, make_dual_b_map(latest_heads, 1.0, stale_heads, bs), 10 + i) for i, bs in enumerate(B_S_GRID)]
        tune_both = []
        gi = 20
        for bl in B_L_GRID:
            for bs in B_S_GRID:
                tune_both.append(_eval_tune(f"BOTH({bl:g},{bs:g})", bl, bs, make_dual_b_map(latest_heads, bl, stale_heads, bs), gi))
                gi += 1

        b_l_solo, _, sel_sl = select_best_pair(tune_sl)
        _, b_s_solo, sel_ss = select_best_pair(tune_ss)
        b_l_star, b_s_star, sel_both = select_best_pair(tune_both)
        print(
            f"[P3 TUNE LOCKED] SL solo b_L={b_l_solo:g} | SS solo b_S={b_s_solo:g} | "
            f"BOTH joint (b_L*={b_l_star:g}, b_S*={b_s_star:g}) "
            f"(py_nr={sel_both['selected_py_nr_vocab_top1']:.4f}, all400={sel_both['selected_all_400_vocab_top1']:.4f}, "
            f"tied_py={sel_both['tied_on_py_nr']})",
            flush=True,
        )

        # 4. CONFIRM (N=1,280, seed=20261215, scored ONCE)
        print(f"[P3 CONFIRM] N={len(tok_conf)} seed={SEED_P3_CONFIRM} ({args.device}/{args.dtype})", flush=True)
        conf_specs: list[tuple[str, dict[int, np.ndarray], str]] = [
            ("as_is", {}, "untouched Qwen3-0.6B-Base (b=1.0)"),
            ("sharpen_latest", make_dual_b_map(latest_heads, b_l_solo, stale_heads, 1.0), f"SHARPEN-LATEST b_L={b_l_solo:g} on {len(latest_heads)} LATEST heads"),
            ("soften_stale", make_dual_b_map(latest_heads, 1.0, stale_heads, b_s_solo), f"SOFTEN-STALE b_S={b_s_solo:g} on {len(stale_heads)} STALE heads"),
            ("both", make_dual_b_map(latest_heads, b_l_star, stale_heads, b_s_star), f"BOTH b_L*={b_l_star:g} on LATEST, b_S*={b_s_star:g} on STALE"),
            ("reversed", make_dual_b_map(stale_heads, b_l_star, latest_heads, b_s_star), f"REVERSED b_L*={b_l_star:g} on STALE, b_S*={b_s_star:g} on LATEST"),
        ]
        if abs(b_l_solo - b_l_star) > 1e-9:
            conf_specs.append(("sharpen_latest_joint_bL_desc", make_dual_b_map(latest_heads, b_l_star, stale_heads, 1.0), f"descriptive SHARPEN-LATEST at joint b_L*={b_l_star:g}"))
        if abs(b_s_solo - b_s_star) > 1e-9:
            conf_specs.append(("soften_stale_joint_bS_desc", make_dual_b_map(latest_heads, 1.0, stale_heads, b_s_star), f"descriptive SOFTEN-STALE at joint b_S*={b_s_star:g}"))

        conf_raw: dict[str, dict[str, Any]] = {}
        conf_summaries: dict[str, Any] = {}
        for ri, (rname, bm, rdesc) in enumerate(conf_specs):
            t1 = time.time()
            rr = cu_mod.eval_lookup_intervention(model, tok_conf, digit_id_list, pad_id, bm, device, dtype, batch_size=args.batch_size, capture_attn=True)
            sm = cu_mod.summarize_lookup_row(rr, tok_conf, digit_id_list, boot_seed=BOOT_SEED_P3 + (ri + 1) * 500)
            sm["description"] = rdesc
            sm["elapsed_sec"] = round(time.time() - t1, 2)
            conf_raw[rname] = rr
            conf_summaries[rname] = sm
            print(
                f"  [P3 CONFIRM {rname:<28}] py_nr={sm['by_layout']['python_assign']['not_recent']['vocab_top1']['mean']:.4f} "
                f"kv_nr={sm['by_layout']['kv_log']['not_recent']['vocab_top1']['mean']:.4f} "
                f"prose_nr={sm['by_layout']['prose_ledger']['not_recent']['vocab_top1']['mean']:.4f} "
                f"all_nr={sm['overall']['not_recent']['vocab_top1']['mean']:.4f} "
                f"all_mr={sm['overall']['most_recent']['vocab_top1']['mean']:.4f} "
                f"all_1280={sm['overall']['all']['vocab_top1']['mean']:.4f} ({sm['elapsed_sec']:.1f}s)",
                flush=True,
            )

        contrasts = {
            "PRIMARY_5_both_minus_as_is": build_p3_contrast(conf_raw["both"]["hit_vocab"], conf_raw["as_is"]["hit_vocab"], tok_conf, BOOT_SEED_P3 + 10000, f"both({b_l_star:g},{b_s_star:g})", "as_is"),
            "PRIMARY_6_both_minus_reversed": build_p3_contrast(conf_raw["both"]["hit_vocab"], conf_raw["reversed"]["hit_vocab"], tok_conf, BOOT_SEED_P3 + 20000, f"both({b_l_star:g},{b_s_star:g})", f"reversed({b_l_star:g},{b_s_star:g})"),
            "secondary_sharpen_latest_minus_as_is": build_p3_contrast(conf_raw["sharpen_latest"]["hit_vocab"], conf_raw["as_is"]["hit_vocab"], tok_conf, BOOT_SEED_P3 + 30000, f"sharpen_latest({b_l_solo:g})", "as_is"),
            "secondary_soften_stale_minus_as_is": build_p3_contrast(conf_raw["soften_stale"]["hit_vocab"], conf_raw["as_is"]["hit_vocab"], tok_conf, BOOT_SEED_P3 + 40000, f"soften_stale({b_s_solo:g})", "as_is"),
            "secondary_reversed_minus_as_is": build_p3_contrast(conf_raw["reversed"]["hit_vocab"], conf_raw["as_is"]["hit_vocab"], tok_conf, BOOT_SEED_P3 + 50000, f"reversed({b_l_star:g},{b_s_star:g})", "as_is"),
            "secondary_both_minus_sharpen_latest": build_p3_contrast(conf_raw["both"]["hit_vocab"], conf_raw["sharpen_latest"]["hit_vocab"], tok_conf, BOOT_SEED_P3 + 60000, f"both({b_l_star:g},{b_s_star:g})", f"sharpen_latest({b_l_solo:g})"),
            "secondary_both_minus_soften_stale": build_p3_contrast(conf_raw["both"]["hit_vocab"], conf_raw["soften_stale"]["hit_vocab"], tok_conf, BOOT_SEED_P3 + 70000, f"both({b_l_star:g},{b_s_star:g})", f"soften_stale({b_s_solo:g})"),
        }
        if "sharpen_latest_joint_bL_desc" in conf_raw:
            contrasts["desc_sharpen_latest_joint_bL_minus_as_is"] = build_p3_contrast(conf_raw["sharpen_latest_joint_bL_desc"]["hit_vocab"], conf_raw["as_is"]["hit_vocab"], tok_conf, BOOT_SEED_P3 + 71000, f"sharpen_latest({b_l_star:g})", "as_is")
        if "soften_stale_joint_bS_desc" in conf_raw:
            contrasts["desc_soften_stale_joint_bS_minus_as_is"] = build_p3_contrast(conf_raw["soften_stale_joint_bS_desc"]["hit_vocab"], conf_raw["as_is"]["hit_vocab"], tok_conf, BOOT_SEED_P3 + 72000, f"soften_stale({b_s_star:g})", "as_is")

        c5_b = contrasts["PRIMARY_5_both_minus_as_is"]["python_assign_not_recent_PRIMARY"]["paired_boot"]
        c6_b = contrasts["PRIMARY_6_both_minus_reversed"]["python_assign_not_recent_PRIMARY"]["paired_boot"]
        all_b = contrasts["PRIMARY_5_both_minus_as_is"]["all_1280_KEY_SECONDARY"]["paired_boot"]
        c5_gt0 = bool(c5_b["ci975_bonf_gt_0"])
        c6_gt0 = bool(c6_b["ci975_bonf_gt_0"])
        all_lt0_95 = bool(all_b["ci95_lt_0"])
        all_lt0_975 = bool(all_b["ci975_bonf_lt_0"])
        verdict = decide_part3_verdict(c5_gt0, c6_gt0, all_lt0_95)

        report = {
            "status": "AIMED_DIAL_PART3_LOOKUP_DONE_NLL_PENDING" if args.nll_mode == "skip" else "AIMED_DIAL_PART3_IN_PROGRESS",
            "authority_ref": "Author's Reply (2026-12-05 ~22:05 PT) (paper agent), Point 4: PART 3 AIMED DIAL",
            "zero_text_stored": True,
            "script_sha256": script_sha,
            "parent_cool_uncool_script_sha256": EXPECTED_CU_SHA,
            "generator_base_script_sha256": EXPECTED_BASE_SHA,
            "lookup_runtime_env": {**env_meta, "attn_implementation": "eager", "batch_size": args.batch_size},
            "parity_checks": parity,
            "datasets_disjoint_all_11": ds_info,
            "locked_head_classes": locked_cls_rec,
            "preregistered_part3_reading": {
                "verdict": verdict,
                "verdict_if_all1280_checked_at_975": decide_part3_verdict(c5_gt0, c6_gt0, all_lt0_975),
                "b_L_star": b_l_star,
                "b_S_star": b_s_star,
                "b_L_solo": b_l_solo,
                "b_S_solo": b_s_solo,
                "contrast_5_both_minus_as_is_py_nr_bonf975_gt_0": c5_gt0,
                "contrast_5_both_minus_as_is_py_nr": c5_b,
                "contrast_6_both_minus_reversed_py_nr_bonf975_gt_0": c6_gt0,
                "contrast_6_both_minus_reversed_py_nr": c6_b,
                "key_secondary_all_1280_both_minus_as_is": all_b,
                "all_1280_ci95_lt_0": all_lt0_95,
                "all_1280_ci975_lt_0": all_lt0_975,
                "bonferroni_note": "2 primary contrasts (5) & (6) -> two-sided 97.5% CI [0.0125, 0.9875], 10,000 paired bootstrap resamples.",
            },
            "part3_tune": {
                "seed": SEED_P3_TUNE,
                "n": len(tok_tune),
                "as_is": {
                    "py_nr_vocab_top1": locked_cls_rec["tune_as_is_py_nr"],
                    "all_400_vocab_top1": locked_cls_rec["tune_as_is_all_400"],
                    "all_nr_vocab_top1": sm_t_asis["overall"]["not_recent"]["vocab_top1"]["mean"],
                    "prose_nr_vocab_top1": sm_t_asis["by_layout"]["prose_ledger"]["not_recent"]["vocab_top1"]["mean"],
                },
                "selection_sharpen_latest_solo": sel_sl,
                "selection_soften_stale_solo": sel_ss,
                "selection_both_joint": sel_both,
                "grid_sharpen_latest": tune_sl,
                "grid_soften_stale": tune_ss,
                "grid_both_3x3": tune_both,
            },
            "part3_confirm": {
                "seed": SEED_P3_CONFIRM,
                "n": len(tok_conf),
                "rows": conf_summaries,
                "contrasts": contrasts,
            },
            "part3_nll_wt2_and_vault": None,
            "lookup_elapsed_sec": round(time.time() - t_all, 2),
        }
        sha_m = cu_mod.check_privacy_and_write(report, out_p)
        print(
            f"[P3 LOOKUP SAVED] verdict={verdict} | BOTH=({b_l_star:g},{b_s_star:g}) | "
            f"C5(both-asis)={c5_b['mean']:+.5f} bonf975={c5_b['ci975_bonf']} | "
            f"C6(both-rev)={c6_b['mean']:+.5f} bonf975={c6_b['ci975_bonf']} | "
            f"all1280={all_b['mean']:+.5f} ci95={all_b['ci95']} | "
            f"elapsed={report['lookup_elapsed_sec']:.1f}s | sha={sha_m[:12]}",
            flush=True,
        )
        nll_parity = parity

    if args.nll_mode in ("full", "only"):
        nll_specs: list[tuple[str, dict[int, np.ndarray]]] = [
            ("as_is", {}),
            ("sharpen_latest", make_dual_b_map(latest_heads, b_l_solo, stale_heads, 1.0)),
            ("soften_stale", make_dual_b_map(latest_heads, 1.0, stale_heads, b_s_solo)),
            ("both", make_dual_b_map(latest_heads, b_l_star, stale_heads, b_s_star)),
            ("reversed", make_dual_b_map(stale_heads, b_l_star, latest_heads, b_s_star)),
        ]
        if abs(b_l_solo - b_l_star) > 1e-9:
            nll_specs.append(("sharpen_latest_joint_bL_desc", make_dual_b_map(latest_heads, b_l_star, stale_heads, 1.0)))
        if abs(b_s_solo - b_s_star) > 1e-9:
            nll_specs.append(("soften_stale_joint_bS_desc", make_dual_b_map(latest_heads, 1.0, stale_heads, b_s_star)))

        tag_env = f"{args.device.replace(':', '_')}_{args.dtype}"
        nll_raw: dict[str, Any] = {}
        t_nll = time.time()
        for rname, bm in nll_specs:
            # Share untouched as_is cache with Part 1 if identical device/dtype!
            cp = (cache_dir / f"p1_nll_{tag_env}_as_is.json") if rname == "as_is" else (cache_dir / f"p3_nll_{tag_env}_{rname}.json")
            if cp.exists():
                nll_raw[rname] = json.loads(cp.read_text(encoding="utf-8"))
                print(f"  [P3 NLL CACHED {rname:<28}] wt2={nll_raw[rname]['wt2_nll']:.5f} vault={nll_raw[rname]['vault_nll']:.5f}", flush=True)
            else:
                rn = cu_mod.eval_wt2_and_vault_nll(model, wt2_blocks, vault_seqs, pad_id, bm, device, dtype, batch_size=args.nll_batch_size, attn_mode="sdpa")
                cp.write_text(json.dumps(rn), encoding="utf-8")
                nll_raw[rname] = rn
                print(f"  [P3 NLL {rname:<28}] wt2={rn['wt2_nll']:.5f} vault={rn['vault_nll']:.5f} ({rn['elapsed_sec']:.1f}s)", flush=True)

        bw = np.array(nll_raw["as_is"]["wt2_blk_nlls"], dtype=np.float64)
        bv = np.array(nll_raw["as_is"]["vault_item_nlls"], dtype=np.float64)
        nll_sum: dict[str, Any] = {}
        for ri, (rname, _) in enumerate(nll_specs):
            rw = np.array(nll_raw[rname]["wt2_blk_nlls"], dtype=np.float64)
            rv = np.array(nll_raw[rname]["vault_item_nlls"], dtype=np.float64)
            e = {
                "wt2_nll": nll_raw[rname]["wt2_nll"],
                "delta_wt2_vs_as_is": round(nll_raw[rname]["wt2_nll"] - nll_raw["as_is"]["wt2_nll"], 6),
                "vault_nll": nll_raw[rname]["vault_nll"],
                "delta_vault_vs_as_is": round(nll_raw[rname]["vault_nll"] - nll_raw["as_is"]["vault_nll"], 6),
                "elapsed_sec": nll_raw[rname]["elapsed_sec"],
            }
            if rname != "as_is":
                e["wt2_block_diff_boot"] = boot_ci_975(rw - bw, seed=BOOT_SEED_P3 + 80000 + ri * 10)
                e["vault_item_diff_boot"] = boot_ci_975(rv - bv, seed=BOOT_SEED_P3 + 80005 + ri * 10)
            nll_sum[rname] = e

        pk_a = round(torch.cuda.max_memory_allocated(device) / (1024 ** 3), 4) if device.type == "cuda" else None
        pk_r = round(torch.cuda.max_memory_reserved(device) / (1024 ** 3), 4) if device.type == "cuda" else None
        report["status"] = "AIMED_DIAL_PART3_COMPLETE"
        report["part3_nll_wt2_and_vault"] = {
            "runtime_env": {
                **env_meta,
                "attn_implementation": "sdpa",
                "batch_size": args.nll_batch_size,
                "peak_cuda_mem_allocated_gib": pk_a,
                "peak_cuda_mem_reserved_gib": pk_r,
                "nll_elapsed_sec": round(time.time() - t_nll, 2),
            },
            "parity_checks": nll_parity,
            "wt2_n_blocks": len(wt2_blocks),
            "wt2_n_tokens": nll_raw["as_is"]["wt2_n_tokens"],
            "vault_n_items": len(vault_seqs),
            "vault_n_tokens": nll_raw["as_is"]["vault_n_tokens"],
            "rows": nll_sum,
        }
        sha_f = cu_mod.check_privacy_and_write(report, out_p)
        print(f"[P3 COMPLETE] sha={sha_f[:12]} | total_nll_sec={time.time()-t_nll:.1f}s", flush=True)


def mode_part2_enrich(args: argparse.Namespace) -> None:
    """Append compact per-head descriptive aim (exact & stale) + fitted per-head b table to Part 2 JSON."""
    p2_p = Path(args.part2_json)
    r = json.loads(p2_p.read_text(encoding="utf-8"))
    rows = r["part2_confirm_per_seed_rows"]
    fit = r["part2_tune_entropy_matching"]["per_seed"]
    table: dict[str, Any] = {}
    for hk in r["fixed_22_selector_heads_from_a9a921f"]:
        a_ex_nr = [rows[f"a_as_is_s{s}"]["fixed22_per_head_not_recent"][hk]["aim_exact_pos"] for s in (101, 102, 103)]
        b_ex_nr = [rows[f"bprime_as_is_s{s}"]["fixed22_per_head_not_recent"][hk]["aim_exact_pos"] for s in (101, 102, 103)]
        a_st_nr = [rows[f"a_as_is_s{s}"]["fixed22_per_head_not_recent"][hk]["aim_stale_pos"] for s in (101, 102, 103)]
        b_st_nr = [rows[f"bprime_as_is_s{s}"]["fixed22_per_head_not_recent"][hk]["aim_stale_pos"] for s in (101, 102, 103)]

        a_ex_py = [rows[f"a_as_is_s{s}"]["fixed22_per_head_python_assign_not_recent"][hk]["aim_exact_pos"] for s in (101, 102, 103)]
        b_ex_py = [rows[f"bprime_as_is_s{s}"]["fixed22_per_head_python_assign_not_recent"][hk]["aim_exact_pos"] for s in (101, 102, 103)]
        a_st_py = [rows[f"a_as_is_s{s}"]["fixed22_per_head_python_assign_not_recent"][hk]["aim_stale_pos"] for s in (101, 102, 103)]
        b_st_py = [rows[f"bprime_as_is_s{s}"]["fixed22_per_head_python_assign_not_recent"][hk]["aim_stale_pos"] for s in (101, 102, 103)]

        a_h_nr = [rows[f"a_as_is_s{s}"]["fixed22_per_head_not_recent"][hk]["h_no0"] for s in (101, 102, 103)]
        b_h_nr = [rows[f"bprime_as_is_s{s}"]["fixed22_per_head_not_recent"][hk]["h_no0"] for s in (101, 102, 103)]
        bcm = [fit[f"s{s}"]["cool_matched_a_to_bprime"]["per_head"][hk]["b"] for s in (101, 102, 103)]
        bum = [fit[f"s{s}"]["uncool_matched_bprime_to_a"]["per_head"][hk]["b"] for s in (101, 102, 103)]
        mbcm = float(np.mean(bcm))
        sharp_tag = "sharpened_by_bprime" if mbcm > 1.05 else ("softened_by_bprime" if mbcm < 0.95 else "near_matched")
        table[hk] = {
            "kv_group": rows["a_as_is_s101"]["fixed22_per_head_not_recent"][hk]["kv_group"],
            "sharpness_tag_from_cool_matched_b": sharp_tag,
            "fitted_b_cool_matched_a_to_bprime_per_seed": bcm,
            "fitted_b_cool_matched_mean": round(mbcm, 5),
            "fitted_b_uncool_matched_bprime_to_a_per_seed": bum,
            "fitted_b_uncool_matched_mean": round(float(np.mean(bum)), 5),
            "confirm_h_no0_nr_a_per_seed": a_h_nr,
            "confirm_h_no0_nr_bprime_per_seed": b_h_nr,
            "confirm_all_nr_640": {
                "aim_exact_a_per_seed": a_ex_nr,
                "aim_exact_a_mean": round(float(np.mean(a_ex_nr)), 5),
                "aim_exact_bprime_per_seed": b_ex_nr,
                "aim_exact_bprime_mean": round(float(np.mean(b_ex_nr)), 5),
                "delta_aim_exact_mean": round(float(np.mean(b_ex_nr) - np.mean(a_ex_nr)), 5),
                "aim_stale_a_per_seed": a_st_nr,
                "aim_stale_a_mean": round(float(np.mean(a_st_nr)), 5),
                "aim_stale_bprime_per_seed": b_st_nr,
                "aim_stale_bprime_mean": round(float(np.mean(b_st_nr)), 5),
                "delta_aim_stale_mean": round(float(np.mean(b_st_nr) - np.mean(a_st_nr)), 5),
            },
            "confirm_py_nr_160": {
                "aim_exact_a_per_seed": a_ex_py,
                "aim_exact_a_mean": round(float(np.mean(a_ex_py)), 5),
                "aim_exact_bprime_per_seed": b_ex_py,
                "aim_exact_bprime_mean": round(float(np.mean(b_ex_py)), 5),
                "delta_aim_exact_mean": round(float(np.mean(b_ex_py) - np.mean(a_ex_py)), 5),
                "aim_stale_a_per_seed": a_st_py,
                "aim_stale_a_mean": round(float(np.mean(a_st_py)), 5),
                "aim_stale_bprime_per_seed": b_st_py,
                "aim_stale_bprime_mean": round(float(np.mean(b_st_py)), 5),
                "delta_aim_stale_mean": round(float(np.mean(b_st_py) - np.mean(a_st_py)), 5),
            },
        }
    r["part2_descriptive_per_head_table_author_pt3"] = {
        "authority_ref": "Author's Reply (2026-12-05 ~22:05 PT), Point 3 (descriptive summary; locked Part 2 contrasts untouched)",
        "enricher_script_sha256": base_mod.sha256_file(Path(__file__)),
        "per_head": table,
    }
    sha = cu_mod.check_privacy_and_write(r, p2_p)
    print(f"[P2 ENRICHED] 22 heads summarized | sha={sha[:12]}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description="CONTROL-NO-PARTNER, Part 2 descriptive table, & PART 3 AIMED DIAL")
    ap.add_argument("--mode", choices=("self_test", "part1_ctrl_nopartner", "part3", "part2_enrich"), required=True)
    ap.add_argument("--device", type=str, default="cpu")
    ap.add_argument("--dtype", choices=("fp32", "bf16"), default="fp32")
    ap.add_argument("--cpu-threads", type=int, default=14)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--nll-batch-size", type=int, default=8)
    ap.add_argument("--nll-mode", choices=("skip", "full", "only"), default="skip")
    ap.add_argument("--cache-dir", type=str, default="")
    ap.add_argument("--wikitext2-json", type=str, default="")
    ap.add_argument("--vault-jsonl", type=str, default="")
    ap.add_argument("--part1-json", type=str, default="")
    ap.add_argument("--part2-json", type=str, default="")
    ap.add_argument("--out-json", type=str, default="")
    ap.add_argument("--local-files-only", action="store_true")
    args = ap.parse_args()
    if args.mode == "self_test":
        mode_self_test()
    elif args.mode == "part1_ctrl_nopartner":
        mode_part1_ctrl_nopartner(args)
    elif args.mode == "part3":
        mode_part3(args)
    elif args.mode == "part2_enrich":
        mode_part2_enrich(args)


if __name__ == "__main__":
    main()
