#!/usr/bin/env python3
"""
Step B Pre-Registered Scorer: Within-Passage Shuffled-Target Placebo & Plain `a` Control.
Authority: Author's Reply (2026-12-05 ~20:05 PT) (PR agent), Point 2 (Path A, Placebo i).

- Reuses the EXACT committed generator in `run_exploratory_qwen06b_cold_heads_cuda.py` (`15ab89e6...`).
- Fresh seed `20261207`: 4 layouts x 2 conditions x 160 items = N = 1,280 items
  (640 `not_recent`, 640 `most_recent`; 160 `python_assign not_recent`).
- Asserts ZERO prompt overlap with BOTH earlier sets:
    * discovery seed `20261205` (N = 320, digest `435f32ebd0daa64d...`)
    * Step A replication seed `20261206` (N = 1,280, digest `29c3d6f1da3b3d10...`)
  and ZERO internal duplicate prompts.
- Uses the FIXED 22 selector-like heads locked from `a9a921f` (NO re-selection).
- Evaluates the 9 freshly trained single-script Step B checkpoints (`a`, `b_prime`,
  `b_prime_shuf_inpass` x seeds `101, 102, 103`), plus `step0` and saved `a_kl` (`s101-103`) refs.
- Evaluates locked placebo validity rule (3-seed mean vault NLL within `+0.02` and WT2 NLL within
  `+0.05` of `b_prime`), plus HumanEval & MBPP paired per-problem bootstrap CIs + exact McNemar.
- Evaluates the TWO pre-registered primary contrasts on `python_assign not_recent` (`n = 160`,
  3 seeds, problem-clustered paired bootstrap with **Bonferroni 97.5% CI** = `[0.0125, 0.9875]`):
    (1) `b_prime - b_prime_shuf_inpass` (placebo)
    (2) `b_prime - a` (no-KL plain CE baseline)
  (95% CIs reported beside 97.5% CIs for completeness; 97.5% governs the locked verdict!)

Inference only. Zero downloads (--local-files-only). Zero Mac files. Zero paper/ edits.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

import run_exploratory_qwen06b_cold_heads_cuda as base_mod  # noqa: E402

SEED_DISC = 20261205
N_DISC = 40
DIGEST_DISC_PREFIX = "435f32ebd0daa64d"

SEED_STEPA = 20261206
N_STEPA = 160
DIGEST_STEPA_PREFIX = "29c3d6f1da3b3d10"

SEED_STEPB = 20261207
N_STEPB = 160  # 4 x 2 x 160 = 1,280 items
BOOT_SEED = 20261207
N_BOOT = 10000
T_CRIT_2_95 = 4.302652729911275
T_CRIT_2_975 = 6.205346909299271  # scipy.stats.t.ppf(0.9875, df=2) exact: sqrt(2*(1/(1-0.975)^2 - 1))? wait verify analytically!

EXPECTED_BASE_SCRIPT_SHA = "15ab89e64e00267b3f4f61238937e14ca951d93379ab235795e64cab6e9844fe"
SEEDS_3 = (101, 102, 103)

PLACEBO_MAX_VAULT_DELTA = 0.02
PLACEBO_MAX_WT2_DELTA = 0.05

FIXED_22_SELECTOR_HEADS: tuple[tuple[int, int], ...] = (
    (19, 5), (20, 14), (18, 2), (19, 9), (19, 13), (22, 7),
    (19, 4), (21, 10), (16, 11), (16, 7), (22, 8), (17, 2),
    (18, 5), (18, 13), (18, 1), (24, 12), (17, 1), (18, 4),
    (15, 6), (23, 1), (13, 15), (24, 7),
)


def t_crit_df2(alpha_two_sided: float) -> float:
    """Exact closed-form Student-t quantile for df=2: CDF(t) = 0.5 + t / (2 * sqrt(2 + t^2))."""
    c = 1.0 - alpha_two_sided  # e.g., 0.95 or 0.975
    return math.sqrt(2.0 * c * c / (1.0 - c * c))


def exact_mcnemar_p(n10: int, n01: int) -> float:
    n = n10 + n01
    if n == 0:
        return 1.0
    k = min(n10, n01)
    tot = sum(math.comb(n, i) for i in range(k + 1))
    return min(1.0, 2.0 * tot * (0.5 ** n))


def boot_ci_dual(arr: np.ndarray, n_boot: int = N_BOOT, seed: int = BOOT_SEED) -> dict[str, Any]:
    """Return both 95% [0.025, 0.975] and Bonferroni 97.5% [0.0125, 0.9875] percentile CIs."""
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


def paired_seed_t_dual(vals: list[float]) -> dict[str, Any]:
    a = np.asarray(vals, dtype=np.float64)
    m = float(a.mean())
    if len(a) != 3:
        return {"n_seeds": len(a), "mean": round(m, 6), "per_seed": [round(float(x), 6) for x in a]}
    sd_v = float(a.std(ddof=1))
    se = sd_v / math.sqrt(3.0)
    t95 = t_crit_df2(0.05)
    t975 = t_crit_df2(0.025)
    return {
        "n_seeds": 3,
        "mean": round(m, 6),
        "sd": round(sd_v, 6),
        "ci95": [round(m - t95 * se, 6), round(m + t95 * se, 6)],
        "ci975_bonf": [round(m - t975 * se, 6), round(m + t975 * se, 6)],
        "ci975_bonf_gt_0": bool((m - t975 * se) > 0.0),
        "per_seed": [round(float(x), 6) for x in a],
    }


def paired_binary_block(
    hits_a: list[np.ndarray],
    hits_b: list[np.ndarray],
    seeds: tuple[int, ...],
    seed_offset: int,
) -> dict[str, Any]:
    per_seed = {}
    diffs = []
    raw_pool = []
    t10 = t01 = 0
    for sd, ha_r, hb_r in zip(seeds, hits_a, hits_b):
        ha = ha_r.astype(np.int32)
        hb = hb_r.astype(np.int32)
        n10 = int(((ha == 1) & (hb == 0)).sum())
        n01 = int(((ha == 0) & (hb == 1)).sum())
        t10 += n10; t01 += n01
        d = (ha - hb).astype(np.float64)
        diffs.append(d)
        raw_pool.append(d)
        bc = boot_ci_dual(d, seed=BOOT_SEED + seed_offset + sd)
        per_seed[f"s{sd}"] = {
            "hits_a": int(ha.sum()),
            "hits_b": int(hb.sum()),
            "n": int(len(ha)),
            "rate_a": round(float(ha.mean()), 5),
            "rate_b": round(float(hb.mean()), 5),
            "diff": bc["mean"],
            "ci95_boot": bc["ci95"],
            "ci975_bonf_boot": bc["ci975_bonf"],
            "discordant_n10": n10,
            "discordant_n01": n01,
            "mcnemar_exact_two_sided_p": round(exact_mcnemar_p(n10, n01), 6),
        }
    d_clust = np.mean(diffs, axis=0)
    b_clust = boot_ci_dual(d_clust, seed=BOOT_SEED + seed_offset)
    st = paired_seed_t_dual([float(x.mean()) for x in diffs])
    d_raw = np.concatenate(raw_pool)
    b_raw = boot_ci_dual(d_raw, seed=BOOT_SEED + seed_offset + 1)
    return {
        "per_seed": per_seed,
        "pooled_primary_problem_clustered_boot": b_clust,
        "seed_paired_t": st,
        "pooled_descriptive_raw_3n": {
            "note": "Descriptive only: treats repeated items across 3 seeds as independent.",
            "n_pairs": int(len(d_raw)),
            "hits_a_total": int(sum(per_seed[f"s{s}"]["hits_a"] for s in seeds)),
            "hits_b_total": int(sum(per_seed[f"s{s}"]["hits_b"] for s in seeds)),
            "diff": b_raw["mean"],
            "ci95_boot": b_raw["ci95"],
            "discordant_n10": t10,
            "discordant_n01": t01,
            "mcnemar_exact_two_sided_p": round(exact_mcnemar_p(t10, t01), 6),
        },
    }


def build_stepb_disjoint_dataset() -> tuple[list[dict[str, Any]], str, str, str]:
    disc = base_mod.generate_lookup_dataset(seed=SEED_DISC, n_per_cell=N_DISC)
    disc_p = [x["prompt"] for x in disc]
    disc_d = hashlib.sha256(json.dumps(disc_p).encode("utf-8")).hexdigest()
    assert disc_d.startswith(DIGEST_DISC_PREFIX), disc_d

    sa = base_mod.generate_lookup_dataset(seed=SEED_STEPA, n_per_cell=N_STEPA)
    sa_p = [x["prompt"] for x in sa]
    sa_d = hashlib.sha256(json.dumps(sa_p).encode("utf-8")).hexdigest()
    assert sa_d.startswith(DIGEST_STEPA_PREFIX), sa_d

    sb = base_mod.generate_lookup_dataset(seed=SEED_STEPB, n_per_cell=N_STEPB)
    sb_p = [x["prompt"] for x in sb]
    assert len(sb) == 1280
    assert len(set(sb_p)) == 1280, "Internal dup in Step B dataset!"
    assert len(set(sb_p).intersection(disc_p)) == 0, "Overlap with discovery seed 20261205!"
    assert len(set(sb_p).intersection(sa_p)) == 0, "Overlap with Step A seed 20261206!"
    sb_d = hashlib.sha256(json.dumps(sb_p).encode("utf-8")).hexdigest()
    return sb, sb_d, disc_d, sa_d


def decide_verdict_placebo_dropped(c2_pass: bool) -> str:
    """Locked verdict under author deviation (2026-12-05 ~21:20 PT): Contrast (1) withdrawn; Contrast (2) alone at 97.5%."""
    return "GAIN_NOT_ONLY_ANCHOR_LOOSENING" if c2_pass else "ANCHOR_LOOSENING"


def decide_verdict(placebo_valid: bool, c1_pass: bool, c2_pass: bool) -> str:
    if not placebo_valid:
        return "PLACEBO_BROKEN" if c2_pass else "PLACEBO_BROKEN__AND__ANCHOR_LOOSENING"
    if c1_pass and c2_pass:
        return "CONSENSUS_CONTENT_AT_RIGHT_POSITIONS_IMPROVES_LOOKUP"
    if (not c1_pass) and c2_pass:
        return "GENERIC_HIDDEN_STATE_PULL"
    return "ANCHOR_LOOSENING"


def mode_self_test() -> None:
    print("=== Running Step B Placebo Scorer --mode self_test (CPU only) ===", flush=True)
    base_sha = base_mod.sha256_file(Path(base_mod.__file__).resolve())
    assert base_sha == EXPECTED_BASE_SCRIPT_SHA, base_sha
    sb1, d1, dd, da = build_stepb_disjoint_dataset()
    sb2, d2, _, _ = build_stepb_disjoint_dataset()
    assert sb1 == sb2 and d1 == d2
    assert abs(t_crit_df2(0.05) - T_CRIT_2_95) < 1e-9
    assert abs(t_crit_df2(0.025) - T_CRIT_2_975) < 1e-6
    assert decide_verdict(True, True, True) == "CONSENSUS_CONTENT_AT_RIGHT_POSITIONS_IMPROVES_LOOKUP"
    assert decide_verdict(True, False, True) == "GENERIC_HIDDEN_STATE_PULL"
    assert decide_verdict(True, True, False) == "ANCHOR_LOOSENING"
    assert decide_verdict(True, False, False) == "ANCHOR_LOOSENING"
    assert decide_verdict(False, True, True) == "PLACEBO_BROKEN"
    assert decide_verdict(False, False, False) == "PLACEBO_BROKEN__AND__ANCHOR_LOOSENING"
    assert decide_verdict_placebo_dropped(True) == "GAIN_NOT_ONLY_ANCHOR_LOOSENING"
    assert decide_verdict_placebo_dropped(False) == "ANCHOR_LOOSENING"
    print(
        f"  [PASS] N=1,280 fresh Step B items (seed={SEED_STEPB}, digest={d1[:16]}), "
        f"0 overlap w/ {SEED_DISC} ({dd[:12]}) & {SEED_STEPA} ({da[:12]}), "
        f"t95={t_crit_df2(0.05):.6f}, t975={t_crit_df2(0.025):.6f}, verdict logic verified",
        flush=True,
    )
    print("SELF_TEST_ALL_PASSED_OK", flush=True)


def mode_run(args: argparse.Namespace) -> None:
    import torch
    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer

    t0 = time.time()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    assert not torch.backends.cuda.matmul.allow_tf32
    assert not torch.backends.cudnn.allow_tf32

    script_sha = base_mod.sha256_file(Path(__file__).resolve())
    base_sha = base_mod.sha256_file(Path(base_mod.__file__).resolve())
    assert base_sha == EXPECTED_BASE_SCRIPT_SHA
    gpu_name = torch.cuda.get_device_name(0)
    torch.cuda.reset_peak_memory_stats()

    print(
        f"=== STEP B PLACEBO SCORER (N=1,280, seed={SEED_STEPB}) | script={script_sha[:12]} "
        f"| gpu={gpu_name} | torch={torch.__version__} | transformers={transformers.__version__} ===",
        flush=True,
    )

    tok = AutoTokenizer.from_pretrained(base_mod.MODEL_ID, local_files_only=args.local_files_only)
    pad_id = tok.eos_token_id if tok.pad_token_id is None else tok.pad_token_id
    assert pad_id is not None

    sb_raw, sb_digest, disc_digest, sa_digest = build_stepb_disjoint_dataset()
    tok_items, digit_id_list = base_mod.tokenize_and_locate(sb_raw, tok)
    is_rec = np.array([it["is_recent"] for it in tok_items], dtype=bool)
    is_nr = ~is_rec
    layouts = np.array([it["layout"] for it in tok_items])
    py_nr = is_nr & (layouts == "python_assign")
    py_in_nr = layouts[is_nr] == "python_assign"
    t_reads_all = [it["t_read"] for it in tok_items]
    t_reads_nr = [it["t_read"] for it in tok_items if not it["is_recent"]]

    vault_seqs_nr, vault_idxs_nr, _ = base_mod.build_matched_reference_seqs(
        t_reads_nr, Path(args.vault_jsonl), None, tok
    )
    assert len(vault_seqs_nr) == 640 and len(set(vault_idxs_nr)) == 640
    print(f"  [DATA] N=1280 (nr=640, mr=640, py_nr=160) | 0 overlap w/ {SEED_DISC} & {SEED_STEPA} | digest={sb_digest[:16]}", flush=True)

    # Load training metric JSONs & per-problem code exec hits for Step B runs
    placebo_dropped = bool(getattr(args, "placebo_dropped", False))
    runs_dir = Path(args.stepb_runs_dir)
    train_metrics: dict[str, dict[int, dict[str, Any]]] = {"a": {}, "b_prime": {}}
    placebo_desc_metrics: dict[int, dict[str, Any]] = {}
    train_vecs: dict[tuple[str, int], Any] = {}
    for arm in ("a", "b_prime"):
        for sd in SEEDS_3:
            jp = runs_dir / f"live_sync_{arm}_s{sd}.json"
            vp = runs_dir / f"live_sync_{arm}_s{sd}_vecs.npz"
            assert jp.exists() and vp.exists(), f"Missing training output: {jp.name} / {vp.name}"
            train_metrics[arm][sd] = json.loads(jp.read_text(encoding="utf-8"))
            train_vecs[(arm, sd)] = np.load(vp)
    if not placebo_dropped:
        train_metrics["b_prime_shuf_inpass"] = {}
        for sd in SEEDS_3:
            jp = runs_dir / f"live_sync_b_prime_shuf_inpass_s{sd}.json"
            vp = runs_dir / f"live_sync_b_prime_shuf_inpass_s{sd}_vecs.npz"
            assert jp.exists() and vp.exists(), f"Missing training output: {jp.name} / {vp.name}"
            train_metrics["b_prime_shuf_inpass"][sd] = json.loads(jp.read_text(encoding="utf-8"))
            train_vecs[("b_prime_shuf_inpass", sd)] = np.load(vp)
    else:
        for sd in SEEDS_3:
            jp = runs_dir / f"live_sync_b_prime_shuf_inpass_s{sd}.json"
            vp = runs_dir / f"live_sync_b_prime_shuf_inpass_s{sd}_vecs.npz"
            if jp.exists() and vp.exists():
                placebo_desc_metrics[sd] = json.loads(jp.read_text(encoding="utf-8"))
                train_vecs[("b_prime_shuf_inpass", sd)] = np.load(vp)

    # Optional a_kl training JSONs & vecs
    akl_dir = Path(args.akl_runs_dir) if args.akl_runs_dir else None
    has_akl_runs = akl_dir is not None and all((akl_dir / f"live_sync_a_kl_s{sd}.json").exists() for sd in SEEDS_3)
    if has_akl_runs and akl_dir is not None:
        train_metrics["a_kl"] = {}
        for sd in SEEDS_3:
            train_metrics["a_kl"][sd] = json.loads((akl_dir / f"live_sync_a_kl_s{sd}.json").read_text(encoding="utf-8"))
            train_vecs[("a_kl", sd)] = np.load(akl_dir / f"live_sync_a_kl_s{sd}_vecs.npz")

    # Compute training summary & LOCKED PLACEBO VALIDITY GATE
    train_arm_summary: dict[str, Any] = {}
    for arm, sd_map in train_metrics.items():
        rs = [sd_map[s] for s in SEEDS_3]
        def _ms(vals: list[float]) -> dict[str, Any]:
            a_v = np.asarray(vals, dtype=np.float64)
            return {"mean": round(float(a_v.mean()), 5), "sd": round(float(a_v.std(ddof=1)), 5), "per_seed": [round(float(x), 5) for x in vals]}
        train_arm_summary[arm] = {
            "vault_nll": _ms([r["fresh_code_vault_nll"] for r in rs]),
            "wikitext2_nll": _ms([r["wikitext2_nll"] for r in rs]),
            "wikitext2_forgetting": _ms([r["wikitext2_forgetting_vs_step0"] for r in rs]),
            "frame_i_wcka": _ms([r["alignment"]["frame_i_mean_wcka"] for r in rs]),
            "frame_ii_wcka": _ms([r["alignment"]["frame_ii_mean_wcka"] for r in rs]),
            "step0_ret_synced_cka": _ms([r["alignment"]["step0_retention_synced_mean_cka"] for r in rs]),
            "humaneval_pass1": _ms([r["code_exec"]["humaneval"]["pass_at_1"] for r in rs]),
            "mbpp_pass1": _ms([r["code_exec"]["mbpp_sanitized"]["pass_at_1"] for r in rs]),
            "peak_alloc_gib": [r.get("peak_cuda_mem_allocated_gib") for r in rs],
            "peak_res_gib": [r.get("peak_cuda_mem_reserved_gib") for r in rs],
            "total_wall_sec": [r.get("total_wall_clock_sec") for r in rs],
        }

    if not placebo_dropped:
        vp_mean = float(np.mean([train_metrics["b_prime_shuf_inpass"][s]["fresh_code_vault_nll"] for s in SEEDS_3]))
        vb_mean = float(np.mean([train_metrics["b_prime"][s]["fresh_code_vault_nll"] for s in SEEDS_3]))
        wp_mean = float(np.mean([train_metrics["b_prime_shuf_inpass"][s]["wikitext2_nll"] for s in SEEDS_3]))
        wb_mean = float(np.mean([train_metrics["b_prime"][s]["wikitext2_nll"] for s in SEEDS_3]))
        dv_placebo = vp_mean - vb_mean
        dw_placebo = wp_mean - wb_mean
        vault_ok = bool(dv_placebo <= PLACEBO_MAX_VAULT_DELTA)
        wt2_ok = bool(dw_placebo <= PLACEBO_MAX_WT2_DELTA)
        placebo_valid = bool(vault_ok and wt2_ok)
        placebo_validity: dict[str, Any] = {
            "rule": f"3-seed mean (placebo - b_prime) vault_nll <= +{PLACEBO_MAX_VAULT_DELTA} AND wikitext2_nll <= +{PLACEBO_MAX_WT2_DELTA}",
            "placebo_valid": placebo_valid,
            "placebo_vault_nll_mean": round(vp_mean, 5),
            "b_prime_vault_nll_mean": round(vb_mean, 5),
            "delta_vault_placebo_minus_b_prime": round(dv_placebo, 5),
            "delta_vault_seed_t": paired_seed_t_dual([
                train_metrics["b_prime_shuf_inpass"][s]["fresh_code_vault_nll"] - train_metrics["b_prime"][s]["fresh_code_vault_nll"]
                for s in SEEDS_3
            ]),
            "vault_within_plus_002": vault_ok,
            "placebo_wt2_nll_mean": round(wp_mean, 5),
            "b_prime_wt2_nll_mean": round(wb_mean, 5),
            "delta_wt2_placebo_minus_b_prime": round(dw_placebo, 5),
            "delta_wt2_seed_t": paired_seed_t_dual([
                train_metrics["b_prime_shuf_inpass"][s]["wikitext2_nll"] - train_metrics["b_prime"][s]["wikitext2_nll"]
                for s in SEEDS_3
            ]),
            "wt2_within_plus_005": wt2_ok,
            "abs_delta_vault": round(abs(dv_placebo), 5),
            "abs_delta_wt2": round(abs(dw_placebo), 5),
        }
    else:
        placebo_valid = False
        dv_placebo = float("nan")
        dw_placebo = float("nan")
        desc_rows: dict[str, Any] = {}
        for sd, r_pl in sorted(placebo_desc_metrics.items()):
            r_bp = train_metrics["b_prime"][sd]
            dv_s = r_pl["fresh_code_vault_nll"] - r_bp["fresh_code_vault_nll"]
            dw_s = r_pl["wikitext2_nll"] - r_bp["wikitext2_nll"]
            if sd == 101:
                dv_placebo, dw_placebo = dv_s, dw_s
            desc_rows[f"s{sd}"] = {
                "placebo_vault_nll": r_pl["fresh_code_vault_nll"],
                "b_prime_vault_nll": r_bp["fresh_code_vault_nll"],
                "delta_vault_placebo_minus_b_prime": round(dv_s, 5),
                "vault_bar": PLACEBO_MAX_VAULT_DELTA,
                "vault_within_plus_002": bool(dv_s <= PLACEBO_MAX_VAULT_DELTA),
                "placebo_wt2_nll": r_pl["wikitext2_nll"],
                "b_prime_wt2_nll": r_bp["wikitext2_nll"],
                "delta_wt2_placebo_minus_b_prime": round(dw_s, 5),
                "wt2_bar": PLACEBO_MAX_WT2_DELTA,
                "wt2_within_plus_005": bool(dw_s <= PLACEBO_MAX_WT2_DELTA),
                "frame_i_wcka": r_pl["alignment"]["frame_i_mean_wcka"],
                "frame_ii_wcka": r_pl["alignment"]["frame_ii_mean_wcka"],
                "step0_ret_synced_cka": r_pl["alignment"]["step0_retention_synced_mean_cka"],
                "humaneval_pass1": r_pl["code_exec"]["humaneval"]["pass_at_1"],
                "mbpp_pass1": r_pl["code_exec"]["mbpp_sanitized"]["pass_at_1"],
                "peak_alloc_gib": r_pl.get("peak_cuda_mem_allocated_gib"),
                "peak_res_gib": r_pl.get("peak_cuda_mem_reserved_gib"),
                "total_wall_sec": r_pl.get("total_wall_clock_sec"),
            }
        placebo_validity = {
            "status": "PLACEBO_DROPPED_BY_AUTHOR_DEVIATION",
            "deviation_from_commit": "404a7c8",
            "authority_ref": "Author's Reply (2026-12-05 ~21:20 PT): placebo DROPPED; s102 stopped mid-run (discarded), s103 skipped; Contrast (1) withdrawn.",
            "rule": f"3-seed mean (placebo - b_prime) vault_nll <= +{PLACEBO_MAX_VAULT_DELTA} AND wikitext2_nll <= +{PLACEBO_MAX_WT2_DELTA}",
            "placebo_valid": False,
            "completed_placebo_seeds_descriptive_only": sorted(placebo_desc_metrics.keys()),
            "descriptive_per_seed": desc_rows,
        }

    # Paired HumanEval/MBPP/vault/WT2 contrasts across Step B arms (preserve original pi index for bit-exact RNG!)
    train_contrasts: dict[str, Any] = {}
    pairs_tr = [("b_prime", "b_prime_shuf_inpass"), ("b_prime", "a"), ("b_prime_shuf_inpass", "a")]
    if has_akl_runs:
        pairs_tr.extend([("b_prime", "a_kl"), ("b_prime_shuf_inpass", "a_kl"), ("a_kl", "a")])
    for pi, (aa, ab) in enumerate(pairs_tr):
        if placebo_dropped and ("b_prime_shuf_inpass" in (aa, ab)):
            continue
        train_contrasts[f"{aa}_minus_{ab}"] = {
            "vault_nll_seed_t": paired_seed_t_dual([train_metrics[aa][s]["fresh_code_vault_nll"] - train_metrics[ab][s]["fresh_code_vault_nll"] for s in SEEDS_3]),
            "wt2_nll_seed_t": paired_seed_t_dual([train_metrics[aa][s]["wikitext2_nll"] - train_metrics[ab][s]["wikitext2_nll"] for s in SEEDS_3]),
            "f2_wcka_seed_t": paired_seed_t_dual([train_metrics[aa][s]["alignment"]["frame_ii_mean_wcka"] - train_metrics[ab][s]["alignment"]["frame_ii_mean_wcka"] for s in SEEDS_3]),
            "ret0_cka_seed_t": paired_seed_t_dual([train_metrics[aa][s]["alignment"]["step0_retention_synced_mean_cka"] - train_metrics[ab][s]["alignment"]["step0_retention_synced_mean_cka"] for s in SEEDS_3]),
            "humaneval_paired": paired_binary_block([train_vecs[(aa, s)]["humaneval_hits"] for s in SEEDS_3], [train_vecs[(ab, s)]["humaneval_hits"] for s in SEEDS_3], SEEDS_3, 20000 + pi * 100),
            "mbpp_paired": paired_binary_block([train_vecs[(aa, s)]["mbpp_sanitized_hits"] for s in SEEDS_3], [train_vecs[(ab, s)]["mbpp_sanitized_hits"] for s in SEEDS_3], SEEDS_3, 20050 + pi * 100),
        }

    # Optional seed-101 parity check vs prior dreamer s101 runs
    s101_parity: dict[str, Any] = {}
    if args.prior_s101_dir:
        pd = Path(args.prior_s101_dir)
        for arm in ("a", "b_prime"):
            oj = pd / f"live_sync_{arm}_s101.json"
            if oj.exists():
                old_r = json.loads(oj.read_text(encoding="utf-8"))
                new_r = train_metrics[arm][101]
                s101_parity[arm] = {
                    "old_vault": old_r["fresh_code_vault_nll"],
                    "new_vault": new_r["fresh_code_vault_nll"],
                    "diff_vault": round(new_r["fresh_code_vault_nll"] - old_r["fresh_code_vault_nll"], 5),
                    "old_wt2": old_r["wikitext2_nll"],
                    "new_wt2": new_r["wikitext2_nll"],
                    "diff_wt2": round(new_r["wikitext2_nll"] - old_r["wikitext2_nll"], 5),
                    "old_f2": old_r["alignment"]["frame_ii_mean_wcka"],
                    "new_f2": new_r["alignment"]["frame_ii_mean_wcka"],
                    "diff_f2": round(new_r["alignment"]["frame_ii_mean_wcka"] - old_r["alignment"]["frame_ii_mean_wcka"], 5),
                    "old_HE": old_r["code_exec"]["humaneval"]["pass_at_1"],
                    "new_HE": new_r["code_exec"]["humaneval"]["pass_at_1"],
                    "old_MBPP": old_r["code_exec"]["mbpp_sanitized"]["pass_at_1"],
                    "new_MBPP": new_r["code_exec"]["mbpp_sanitized"]["pass_at_1"],
                }

    # Score look-up + fixed-22 selector heads across all checkpoints
    model = AutoModelForCausalLM.from_pretrained(
        base_mod.MODEL_ID,
        dtype=torch.bfloat16,
        attn_implementation="eager",
        local_files_only=args.local_files_only,
    ).to("cuda:0")
    model.eval()

    base_rev = "unknown"
    hub_ref = Path.home() / ".cache" / "huggingface" / "hub" / "models--Qwen--Qwen3-0.6B-Base" / "refs" / "main"
    if hub_ref.exists():
        base_rev = hub_ref.read_text(encoding="utf-8").strip()

    sb_ckpt_dir = Path(args.stepb_ckpt_dir)
    akl_ckpt_dir = Path(args.akl_ckpt_dir) if args.akl_ckpt_dir else None

    specs: list[tuple[str, int, Path | None, str]] = [("step0", 0, None, "baseline")]
    for arm in ("b_prime", "a"):
        for sd in SEEDS_3:
            specs.append((arm, sd, sb_ckpt_dir / f"live_sync_{arm}_s{sd}_bf16_state_dict.pt", "step_b_primary"))
    if not placebo_dropped:
        for sd in SEEDS_3:
            specs.append(("b_prime_shuf_inpass", sd, sb_ckpt_dir / f"live_sync_b_prime_shuf_inpass_s{sd}_bf16_state_dict.pt", "step_b_primary"))
    else:
        for sd in sorted(placebo_desc_metrics.keys()):
            cp = sb_ckpt_dir / f"live_sync_b_prime_shuf_inpass_s{sd}_bf16_state_dict.pt"
            if cp.exists():
                specs.append(("b_prime_shuf_inpass", sd, cp, "placebo_dropped_descriptive"))
    if akl_ckpt_dir is not None:
        for sd in SEEDS_3:
            cp = akl_ckpt_dir / f"live_sync_a_kl_s{sd}_bf16_state_dict.pt"
            if cp.exists():
                specs.append(("a_kl", sd, cp, "saved_ref"))

    cache: dict[tuple[str, int], dict[str, np.ndarray]] = {}
    per_ckpt: dict[str, Any] = {}
    for arm, sd, cp, role in specs:
        ts = time.time()
        if cp is not None:
            assert cp.exists(), f"Missing checkpoint: {cp.name}"
            st_dict = torch.load(cp, map_location="cpu", weights_only=True)
            model.load_state_dict(st_dict, strict=True)
            del st_dict
            model.eval()
            cfile = cp.name
        else:
            cfile = "base_hf_cache"

        lk = base_mod.score_model_lookup(model, tok_items, digit_id_list, pad_id, batch_size=args.batch_size)
        vf = base_mod.score_model_ref_entropy(model, vault_seqs_nr, pad_id, batch_size=args.batch_size)

        h_r = lk["h_no0"][is_nr]
        h_v = vf["h_no0"]
        dh_w0 = lk["h_with"][is_nr] - vf["h_with"]
        sel22_hr = np.stack([h_r[:, l, h] for (l, h) in FIXED_22_SELECTOR_HEADS], axis=1)
        sel22_hv = np.stack([h_v[:, l, h] for (l, h) in FIXED_22_SELECTOR_HEADS], axis=1)
        sel22_dh = sel22_hr - sel22_hv
        sel22_dh_w0 = np.stack([dh_w0[:, l, h] for (l, h) in FIXED_22_SELECTOR_HEADS], axis=1)
        sel22_pp = np.stack([lk["p_prev"][is_nr, l, h] for (l, h) in FIXED_22_SELECTOR_HEADS], axis=1)
        sel22_pr = np.stack([lk["p_rec"][is_nr, l, h] for (l, h) in FIXED_22_SELECTOR_HEADS], axis=1)
        sel22_ps = np.stack([lk["p_stale_last"][is_nr, l, h] for (l, h) in FIXED_22_SELECTOR_HEADS], axis=1)

        cache[(arm, sd)] = {
            "hit_vocab": lk["hit_vocab"],
            "hit_digit": lk["hit_digit"],
            "hit_present": lk["hit_present"],
            "sel22_hr": sel22_hr,
            "sel22_hv": sel22_hv,
            "sel22_dh": sel22_dh,
            "sel22_dh_w0": sel22_dh_w0,
            "sel22_pp": sel22_pp,
            "sel22_pr": sel22_pr,
            "sel22_ps": sel22_ps,
            "all448_hr": h_r.mean(axis=(1, 2)),
            "all448_hv": h_v.mean(axis=(1, 2)),
            "all448_dh": (h_r - h_v).mean(axis=(1, 2)),
        }
        acc = base_mod.summarize_accuracy(lk, tok_items)
        py_a = acc["by_layout"]["python_assign"]["not_recent"]["vocab_top1"]["mean"]
        kv_a = acc["by_layout"]["kv_log"]["not_recent"]["vocab_top1"]["mean"]
        pr_a = acc["by_layout"]["prose_ledger"]["not_recent"]["vocab_top1"]["mean"]
        tb_a = acc["by_layout"]["table_rows"]["not_recent"]["vocab_top1"]["mean"]
        kname = "step0" if arm == "step0" else f"{arm}_s{sd}"
        per_ckpt[kname] = {
            "arm": arm,
            "seed": sd,
            "role": role,
            "ckpt_filename": cfile,
            "elapsed_sec": round(time.time() - ts, 2),
            "accuracy": acc,
            "fixed22_nr_all640": {
                "H_no0_read": round(float(sel22_hr.mean()), 5),
                "H_no0_vault": round(float(sel22_hv.mean()), 5),
                "dH_no0_vs_vault": round(float(sel22_dh.mean()), 5),
                "dH_with0_vs_vault": round(float(sel22_dh_w0.mean()), 5),
                "p_prev": round(float(sel22_pp.mean()), 5),
                "p_rec": round(float(sel22_pr.mean()), 5),
                "p_stale_last": round(float(sel22_ps.mean()), 5),
            },
            "fixed22_nr_python160": {
                "H_no0_read": round(float(sel22_hr[py_in_nr].mean()), 5),
                "dH_no0_vs_vault": round(float(sel22_dh[py_in_nr].mean()), 5),
                "p_prev": round(float(sel22_pp[py_in_nr].mean()), 5),
                "p_stale_last": round(float(sel22_ps[py_in_nr].mean()), 5),
            },
        }
        print(
            f"  [{kname:24s}] {time.time()-ts:5.1f}s | py_nr={py_a:.4f} kv_nr={kv_a:.4f} prose={pr_a:.4f} tbl={tb_a:.4f} "
            f"| all_nr={acc['not_recent']['vocab_top1']['mean']:.4f} mr={acc['most_recent']['vocab_top1']['mean']:.4f} "
            f"| sel22 dH={sel22_dh.mean():+.4f} pp={sel22_pp.mean():.4f} (py={sel22_pp[py_in_nr].mean():.4f})",
            flush=True,
        )

    def get_e(arm: str, s: int) -> dict[str, np.ndarray]:
        return cache[("step0", 0)] if arm == "step0" else cache[(arm, s)]

    def build_lookup_contrast(aa: str, ab: str, tag: int) -> dict[str, Any]:
        all_m = np.ones(len(tok_items), dtype=bool)
        scopes = [
            ("python_assign_not_recent_PRIMARY", py_nr),
            ("kv_log_not_recent", is_nr & (layouts == "kv_log")),
            ("all_layouts_not_recent", is_nr),
            ("prose_ledger_not_recent", is_nr & (layouts == "prose_ledger")),
            ("table_rows_not_recent", is_nr & (layouts == "table_rows")),
            ("all_layouts_most_recent", is_rec),
            ("all_1280", all_m),
        ]
        acc_d = {
            sn: paired_binary_block([get_e(aa, s)["hit_vocab"][sm] for s in SEEDS_3], [get_e(ab, s)["hit_vocab"][sm] for s in SEEDS_3], SEEDS_3, tag * 1000 + si * 20)
            for si, (sn, sm) in enumerate(scopes)
        }
        acc_d["python_assign_not_recent_hit_digit"] = paired_binary_block(
            [get_e(aa, s)["hit_digit"][py_nr] for s in SEEDS_3],
            [get_e(ab, s)["hit_digit"][py_nr] for s in SEEDS_3],
            SEEDS_3,
            tag * 1000 + 500,
        )
        sel640, selpy = {}, {}
        for mi, mk in enumerate(("sel22_hr", "sel22_hv", "sel22_dh", "sel22_dh_w0", "sel22_pp", "sel22_pr", "sel22_ps")):
            da = [get_e(aa, s)[mk].mean(axis=1) - get_e(ab, s)[mk].mean(axis=1) for s in SEEDS_3]
            dp = [x[py_in_nr] for x in da]
            sel640[mk] = {"item_boot_clustered": boot_ci_dual(np.mean(da, axis=0), seed=BOOT_SEED + tag * 1000 + 600 + mi), "seed_paired_t": paired_seed_t_dual([float(x.mean()) for x in da])}
            selpy[mk] = {"item_boot_clustered": boot_ci_dual(np.mean(dp, axis=0), seed=BOOT_SEED + tag * 1000 + 650 + mi), "seed_paired_t": paired_seed_t_dual([float(x.mean()) for x in dp])}
        per_h = {}
        n_pp_up = n_hr_cool = n_dh_cool = 0
        for hi_i, (li, hi) in enumerate(FIXED_22_SELECTOR_HEADS):
            b_hr = boot_ci_dual(np.mean([get_e(aa, s)["sel22_hr"][:, hi_i] - get_e(ab, s)["sel22_hr"][:, hi_i] for s in SEEDS_3], axis=0), seed=BOOT_SEED + 800 + hi_i)
            b_dh = boot_ci_dual(np.mean([get_e(aa, s)["sel22_dh"][:, hi_i] - get_e(ab, s)["sel22_dh"][:, hi_i] for s in SEEDS_3], axis=0), seed=BOOT_SEED + 830 + hi_i)
            b_pp = boot_ci_dual(np.mean([get_e(aa, s)["sel22_pp"][:, hi_i] - get_e(ab, s)["sel22_pp"][:, hi_i] for s in SEEDS_3], axis=0), seed=BOOT_SEED + 860 + hi_i)
            b_ppy = boot_ci_dual(np.mean([get_e(aa, s)["sel22_pp"][py_in_nr, hi_i] - get_e(ab, s)["sel22_pp"][py_in_nr, hi_i] for s in SEEDS_3], axis=0), seed=BOOT_SEED + 890 + hi_i)
            if b_pp["ci95_gt_0"]:
                n_pp_up += 1
            if b_hr["ci95_lt_0"]:
                n_hr_cool += 1
            if b_dh["ci95_lt_0"]:
                n_dh_cool += 1
            per_h[f"L{li}H{hi}"] = {"dHr": b_hr, "d_dH": b_dh, "d_pp640": b_pp, "d_pp_py160": b_ppy}
        return {
            "arm_a": aa,
            "arm_b": ab,
            "seeds": list(SEEDS_3),
            "accuracy": acc_d,
            "fixed22_nr_all640": sel640,
            "fixed22_nr_python160": selpy,
            "fixed22_counts_ci95_all640": {"p_prev_up": n_pp_up, "H_read_cooled": n_hr_cool, "dH_vs_vault_cooled": n_dh_cool},
            "all448_nr_all640": {
                k: boot_ci_dual(np.mean([get_e(aa, s)[k] - get_e(ab, s)[k] for s in SEEDS_3], axis=0), seed=BOOT_SEED + tag * 1000 + 720 + ki)
                for ki, k in enumerate(("all448_hr", "all448_hv", "all448_dh"))
            },
            "fixed22_per_head_nr": per_h,
        }

    if not placebo_dropped:
        lk_contrasts: dict[str, Any] = {
            "PRIMARY_1_b_prime_minus_placebo": build_lookup_contrast("b_prime", "b_prime_shuf_inpass", 1),
            "PRIMARY_2_b_prime_minus_a": build_lookup_contrast("b_prime", "a", 2),
            "placebo_minus_a": build_lookup_contrast("b_prime_shuf_inpass", "a", 3),
            "b_prime_minus_step0": build_lookup_contrast("b_prime", "step0", 4),
            "placebo_minus_step0": build_lookup_contrast("b_prime_shuf_inpass", "step0", 5),
            "a_minus_step0": build_lookup_contrast("a", "step0", 6),
        }
        if all(("a_kl", s) in cache for s in SEEDS_3):
            lk_contrasts["b_prime_minus_a_kl_ref"] = build_lookup_contrast("b_prime", "a_kl", 7)
            lk_contrasts["placebo_minus_a_kl_ref"] = build_lookup_contrast("b_prime_shuf_inpass", "a_kl", 8)
            lk_contrasts["a_kl_minus_a_ref"] = build_lookup_contrast("a_kl", "a", 9)

        c1_b: dict[str, Any] | None = lk_contrasts["PRIMARY_1_b_prime_minus_placebo"]["accuracy"]["python_assign_not_recent_PRIMARY"]["pooled_primary_problem_clustered_boot"]
        c2_b = lk_contrasts["PRIMARY_2_b_prime_minus_a"]["accuracy"]["python_assign_not_recent_PRIMARY"]["pooled_primary_problem_clustered_boot"]
        c1_pass: bool | None = bool(c1_b["ci975_bonf_gt_0"])
        c2_pass = bool(c2_b["ci975_bonf_gt_0"])
        verdict = decide_verdict(bool(placebo_valid), c1_pass, c2_pass)
    else:
        # Preserve EXACT tag=2 for PRIMARY_2_b_prime_minus_a so bootstrap draws are bit-identical to c896f028!
        lk_contrasts = {
            "PRIMARY_1_b_prime_minus_placebo": {
                "status": "WITHDRAWN_BY_AUTHOR_DEVIATION",
                "note": "Placebo dropped per Author's Reply (2026-12-05 ~21:20 PT); s102 stopped mid-run (discarded), s103 skipped; s101 kept as descriptive only.",
            },
            "PRIMARY_2_b_prime_minus_a": build_lookup_contrast("b_prime", "a", 2),
            "b_prime_minus_step0": build_lookup_contrast("b_prime", "step0", 4),
            "a_minus_step0": build_lookup_contrast("a", "step0", 6),
        }
        if all(("a_kl", s) in cache for s in SEEDS_3):
            lk_contrasts["b_prime_minus_a_kl_ref"] = build_lookup_contrast("b_prime", "a_kl", 7)
            lk_contrasts["a_kl_minus_a_ref"] = build_lookup_contrast("a_kl", "a", 9)
        for sd in sorted(placebo_desc_metrics.keys()):
            if ("b_prime_shuf_inpass", sd) in cache:
                ep = cache[("b_prime_shuf_inpass", sd)]
                eb = cache[("b_prime", sd)]
                py_m = np.array([it["layout"] == "python_assign" and (not it["is_recent"]) for it in tok_items], dtype=bool)
                lk_contrasts[f"descriptive_s{sd}_b_prime_minus_placebo"] = {
                    "note": "Descriptive single-seed only; Contrast (1) withdrawn.",
                    "py_nr_b_prime": round(float(eb["hit_vocab"][py_m].mean()), 6),
                    "py_nr_placebo": round(float(ep["hit_vocab"][py_m].mean()), 6),
                    "py_nr_diff_boot": boot_ci_dual(eb["hit_vocab"][py_m] - ep["hit_vocab"][py_m], seed=BOOT_SEED + 9100 + sd),
                    "all_nr_diff_boot": boot_ci_dual(eb["hit_vocab"][is_nr] - ep["hit_vocab"][is_nr], seed=BOOT_SEED + 9200 + sd),
                }
        c1_b = None
        c1_pass = None
        c2_b = lk_contrasts["PRIMARY_2_b_prime_minus_a"]["accuracy"]["python_assign_not_recent_PRIMARY"]["pooled_primary_problem_clustered_boot"]
        c2_pass = bool(c2_b["ci975_bonf_gt_0"])
        verdict = decide_verdict_placebo_dropped(c2_pass)

    pk_alloc = torch.cuda.max_memory_allocated() / (1024 ** 3)
    pk_res = torch.cuda.max_memory_reserved() / (1024 ** 3)
    elapsed = time.time() - t0

    report = {
        "status": "STEP_B_CONTRAST2_ONLY_COMPLETE" if placebo_dropped else "STEP_B_PLACEBO_CONTROL_COMPLETE",
        "authority_ref": (
            "Author's Reply (2026-12-05 ~21:20 PT): deviation from 404a7c8 dropping placebo s102-103; Contrast (1) withdrawn; Contrast (2) b_prime - a reported alone at locked 97.5%."
            if placebo_dropped else
            "Author's Reply (2026-12-05 ~20:05 PT) (PR agent), Point 2: Step B Path A, Placebo (i) within-passage derangement"
        ),
        "zero_text_stored": True,
        "placebo_dropped_deviation": placebo_dropped,
        "scorer_script_sha256": script_sha,
        "generator_base_script_sha256": base_sha,
        "train_script_sha256_stepb_ckpts": args.train_script_sha,
        "preregistered_step_b_reading": {
            "verdict": verdict,
            "placebo_valid": placebo_valid,
            "contrast_1_status": "WITHDRAWN_BY_AUTHOR_DEVIATION" if placebo_dropped else ("INTERPRETABLE" if placebo_valid else "NOT_INTERPRETABLE_PLACEBO_BROKEN"),
            "contrast_1_interpretable": False if placebo_dropped else bool(placebo_valid),
            "contrast_1_b_prime_minus_placebo_py_nr_bonf975_gt_0": c1_pass,
            "contrast_1_b_prime_minus_placebo_py_nr": c1_b,
            "contrast_2_b_prime_minus_a_py_nr_bonf975_gt_0": c2_pass,
            "contrast_2_b_prime_minus_a_py_nr": c2_b,
            "consensus_content_claim": "NONE (Contrast 1 withdrawn; Step B makes no claim about consensus content)" if placebo_dropped else "per_locked_reading",
            "rule_note": "Locked Bonferroni 97.5% two-sided problem-clustered paired bootstrap CI [0.0125, 0.9875] over n=160 fresh python_assign not_recent items, 3 seeds {101,102,103}.",
        },
        "placebo_validity_gate": placebo_validity,
        "runtime_env": {
            "gpu_name": gpu_name,
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "dtype": "bfloat16",
            "attn_implementation": "eager",
            "tf32_matmul": False,
            "tf32_cudnn": False,
            "base_model_hf_id": base_mod.MODEL_ID,
            "base_model_revision": base_rev,
            "scorer_peak_cuda_mem_allocated_gib": round(pk_alloc, 4),
            "scorer_peak_cuda_mem_reserved_gib": round(pk_res, 4),
            "scorer_elapsed_sec": round(elapsed, 2),
        },
        "dataset_spec": {
            "fresh_seed": SEED_STEPB,
            "n_total": 1280,
            "n_not_recent": 640,
            "n_most_recent": 640,
            "n_per_layout_x_condition": N_STEPB,
            "layouts": list(base_mod.LAYOUTS),
            "fresh_prompts_sha256": sb_digest,
            "excluded_seeds": [SEED_DISC, SEED_STEPA],
            "excluded_digests": {"s20261205": disc_digest, "s20261206": sa_digest},
            "overlap_with_20261205": 0,
            "overlap_with_20261206": 0,
            "internal_duplicate_prompts": 0,
            "t_read_min": int(min(t_reads_all)),
            "t_read_median": int(np.median(t_reads_all)),
            "t_read_max": int(max(t_reads_all)),
            "matched_vault_nr_count": 640,
            "matched_vault_nr_all_distinct": True,
            "bootstrap_n": N_BOOT,
            "bootstrap_seed": BOOT_SEED,
        },
        "fixed_selector_heads_from_a9a921f_no_reselection": [f"L{l}H{h}" for (l, h) in FIXED_22_SELECTOR_HEADS],
        "seed101_parity_vs_prior_dreamer_runs": s101_parity,
        "training_arm_summaries_3seed": train_arm_summary,
        "training_paired_contrasts": train_contrasts,
        "lookup_per_checkpoint": per_ckpt,
        "lookup_contrasts": lk_contrasts,
    }

    out_txt = json.dumps(report, indent=2) + "\n"
    for bad in ("/Users/", "/home/", "skypanther", "benjamin"):
        assert bad not in out_txt, f"Privacy check failed on {bad!r}"
    assert not re.search(r"hf_[A-Za-z0-9]{16,}", out_txt), "Privacy check failed on HF token"

    out_p = Path(args.out_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(out_txt, encoding="utf-8")
    out_sha = base_mod.sha256_file(out_p)
    print(
        f"[STEP_B_SCORE_DONE] verdict={verdict} | placebo_valid={placebo_valid} "
        f"(dv={dv_placebo:+.5f}, dw={dw_placebo:+.5f}) | C1(bp-pl)={'WITHDRAWN' if c1_b is None else f"{c1_b['mean']:+.5f} bonf975={c1_b['ci975_bonf']}"} "
        f"| C2(bp-a)={c2_b['mean']:+.5f} bonf975={c2_b['ci975_bonf']} | peak={pk_alloc:.3f}/{pk_res:.3f} GiB "
        f"| elapsed={elapsed:.1f}s | sha={out_sha[:12]}",
        flush=True,
    )


def main() -> None:
    ap = argparse.ArgumentParser(description="Step B Placebo Control Scorer (N=1,280 fresh seed 20261207)")
    ap.add_argument("--mode", choices=("self_test", "run"), required=True)
    ap.add_argument("--stepb-ckpt-dir", type=str, default="")
    ap.add_argument("--stepb-runs-dir", type=str, default="")
    ap.add_argument("--akl-ckpt-dir", type=str, default="")
    ap.add_argument("--akl-runs-dir", type=str, default="")
    ap.add_argument("--prior-s101-dir", type=str, default="")
    ap.add_argument("--train-script-sha", type=str, default="")
    ap.add_argument("--vault-jsonl", type=str, default="")
    ap.add_argument("--out-json", type=str, default="exploratory_qwen06b_stepb_placebo_report.json")
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--local-files-only", action="store_true")
    ap.add_argument("--placebo-dropped", action="store_true", help="Author deviation (2026-12-05 ~21:20 PT): score existing placebo seeds descriptively; withdraw Contrast (1); report locked Contrast (2) at 97.5%.")
    args = ap.parse_args()
    if args.mode == "self_test":
        mode_self_test()
    else:
        mode_run(args)


if __name__ == "__main__":
    main()
