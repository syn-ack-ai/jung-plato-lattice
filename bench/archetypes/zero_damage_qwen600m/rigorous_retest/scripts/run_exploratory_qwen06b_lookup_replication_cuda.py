#!/usr/bin/env python3
"""
Step A Pre-Registered Replication: Fresh N=1,280 Entity Look-Up Set (Inference Only).
Authority: Author's Reply (2026-12-05 ~19:10 PT) (PR agent), Point 2.

- Reuses the EXACT committed generator in `run_exploratory_qwen06b_cold_heads_cuda.py`
  (`SHA-256: 15ab89e64e00267b3f4f61238937e14ca951d93379ab235795e64cab6e9844fe`).
- Fresh seed `20261206`: 4 layouts x 2 conditions x 160 items = N = 1,280 items
  (640 `not_recent`, 640 `most_recent`; 160 `python_assign not_recent`).
- Asserts ZERO prompt overlap with the discovery set (`seed = 20261205`, N = 320, digest
  `435f32ebd0daa64d...`) and ZERO internal duplicate prompts.
- Uses the FIXED 22 selector-like heads from `a9a921f` (NO re-selection!).
- Scores all saved checkpoints on dreamer: `step0`, `a_kl` (s101-103), `a_kl_distill` (s101-103),
  `b_prime_distill` (s101-103), `b_prime_lam01` (s101-103), plus single-seed `a`/`b_prime` (s101).
- Matched `vault` reference entropy on 640 STRICTLY DISTINCT `fresh_code_vault_1000.jsonl`
  passages sliced to exact length `t_i + 1` for the 640 `not_recent` items.
- Locked Primary endpoint: `python_assign` `not_recent` accuracy (`vocab_top1`, n = 160),
  `b_prime_distill - a_kl_distill`, 3 seeds {101, 102, 103}, problem-clustered seed-averaged
  paired bootstrap 95% CI strictly > 0 (`REPLICATED` vs `NOT_REPLICATED`).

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

ORIG_SEED = 20261205
ORIG_N_PER_CELL = 40
ORIG_DIGEST_PREFIX = "435f32ebd0daa64d"

FRESH_SEED = 20261206
FRESH_N_PER_CELL = 160  # 4 layouts x 2 conditions x 160 = 1,280 items
BOOT_SEED = 20261206
N_BOOT = 10000
T_CRIT_2 = 4.302652729911275

EXPECTED_BASE_SCRIPT_SHA = "15ab89e64e00267b3f4f61238937e14ca951d93379ab235795e64cab6e9844fe"

# FIXED 22 selector-like heads locked from commit a9a921f (NO re-selection!)
FIXED_22_SELECTOR_HEADS: tuple[tuple[int, int], ...] = (
    (19, 5), (20, 14), (18, 2), (19, 9), (19, 13), (22, 7),
    (19, 4), (21, 10), (16, 11), (16, 7), (22, 8), (17, 2),
    (18, 5), (18, 13), (18, 1), (24, 12), (17, 1), (18, 4),
    (15, 6), (23, 1), (13, 15), (24, 7),
)
FIXED_2_STRONG_HEADS: tuple[tuple[int, int], ...] = ((19, 5), (20, 14))
FIXED_7_CORE_HEADS: tuple[tuple[int, int], ...] = (
    (19, 5), (20, 14), (18, 2), (19, 13), (22, 7), (19, 4), (17, 1),
)


def exact_mcnemar_p(n10: int, n01: int) -> float:
    n = n10 + n01
    if n == 0:
        return 1.0
    k = min(n10, n01)
    tot = sum(math.comb(n, i) for i in range(k + 1))
    return min(1.0, 2.0 * tot * (0.5 ** n))


def boot_ci(arr: np.ndarray, n_boot: int = N_BOOT, seed: int = BOOT_SEED) -> dict[str, Any]:
    a = np.asarray(arr, dtype=np.float64)
    n = int(a.shape[0])
    m = float(a.mean())
    sd = float(a.std(ddof=1)) if n > 1 else 0.0
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    bm = a[idx].mean(axis=1)
    lo = float(np.quantile(bm, 0.025))
    hi = float(np.quantile(bm, 0.975))
    return {
        "n": n,
        "n_boot": n_boot,
        "mean": round(m, 6),
        "sd": round(sd, 6),
        "ci95": [round(lo, 6), round(hi, 6)],
        "ci95_gt_0": bool(lo > 0.0),
        "ci95_lt_0": bool(hi < 0.0),
    }


def paired_seed_t(vals: list[float]) -> dict[str, Any]:
    a = np.asarray(vals, dtype=np.float64)
    m = float(a.mean())
    if len(a) < 2:
        return {"n_seeds": len(a), "mean": round(m, 6), "per_seed": [round(float(x), 6) for x in a]}
    sd_v = float(a.std(ddof=1))
    se = sd_v / math.sqrt(len(a))
    t_c = T_CRIT_2 if len(a) == 3 else 12.706204736432095
    return {
        "n_seeds": len(a),
        "mean": round(m, 6),
        "sd": round(sd_v, 6),
        "ci95": [round(m - t_c * se, 6), round(m + t_c * se, 6)],
        "ci95_gt_0": bool((m - t_c * se) > 0.0),
        "ci95_lt_0": bool((m + t_c * se) < 0.0),
        "per_seed": [round(float(x), 6) for x in a],
    }


def paired_binary_block(
    hits_a_by_seed: list[np.ndarray],
    hits_b_by_seed: list[np.ndarray],
    seeds: tuple[int, ...],
    seed_offset: int,
) -> dict[str, Any]:
    """Per-seed paired boot + exact McNemar, primary problem-clustered pooled boot,
    3-seed paired t-CI, and descriptive raw 3n pooled McNemar."""
    per_seed = {}
    diffs = []
    raw_pool = []
    t11 = t10 = t01 = t00 = 0
    for sd, ha_raw, hb_raw in zip(seeds, hits_a_by_seed, hits_b_by_seed):
        ha = ha_raw.astype(np.int32)
        hb = hb_raw.astype(np.int32)
        n11 = int(((ha == 1) & (hb == 1)).sum())
        n10 = int(((ha == 1) & (hb == 0)).sum())
        n01 = int(((ha == 0) & (hb == 1)).sum())
        n00 = int(((ha == 0) & (hb == 0)).sum())
        t11 += n11; t10 += n10; t01 += n01; t00 += n00
        d = (ha - hb).astype(np.float64)
        diffs.append(d)
        raw_pool.append(d)
        bc = boot_ci(d, seed=BOOT_SEED + seed_offset + sd)
        per_seed[f"s{sd}"] = {
            "hits_a": int(ha.sum()),
            "hits_b": int(hb.sum()),
            "n": int(len(ha)),
            "rate_a": round(float(ha.mean()), 5),
            "rate_b": round(float(hb.mean()), 5),
            "diff": bc["mean"],
            "ci95_boot": bc["ci95"],
            "discordant_n10": n10,
            "discordant_n01": n01,
            "mcnemar_exact_two_sided_p": round(exact_mcnemar_p(n10, n01), 6),
        }
    d_clust = np.mean(diffs, axis=0)
    b_clust = boot_ci(d_clust, seed=BOOT_SEED + seed_offset)
    st = paired_seed_t([float(x.mean()) for x in diffs])
    out: dict[str, Any] = {
        "per_seed": per_seed,
        "pooled_primary_problem_clustered_boot": b_clust,
        "seed_paired_t": st,
    }
    if len(seeds) > 1:
        d_raw = np.concatenate(raw_pool)
        b_raw = boot_ci(d_raw, seed=BOOT_SEED + seed_offset + 1)
        out["pooled_descriptive_raw_kn"] = {
            "note": "Descriptive only: treats repeated items across seeds as independent.",
            "n_pairs": int(len(d_raw)),
            "hits_a_total": int(sum(per_seed[f"s{s}"]["hits_a"] for s in seeds)),
            "hits_b_total": int(sum(per_seed[f"s{s}"]["hits_b"] for s in seeds)),
            "diff": b_raw["mean"],
            "ci95_boot": b_raw["ci95"],
            "discordant_n10": t10,
            "discordant_n01": t01,
            "mcnemar_exact_two_sided_p": round(exact_mcnemar_p(t10, t01), 6),
        }
    return out


def build_fresh_disjoint_dataset() -> tuple[list[dict[str, Any]], str, str]:
    orig = base_mod.generate_lookup_dataset(seed=ORIG_SEED, n_per_cell=ORIG_N_PER_CELL)
    orig_prompts = [x["prompt"] for x in orig]
    orig_digest = hashlib.sha256(json.dumps(orig_prompts).encode("utf-8")).hexdigest()
    assert orig_digest.startswith(ORIG_DIGEST_PREFIX), f"Orig digest mismatch: {orig_digest}"
    orig_set = set(orig_prompts)

    fresh = base_mod.generate_lookup_dataset(seed=FRESH_SEED, n_per_cell=FRESH_N_PER_CELL)
    fresh_prompts = [x["prompt"] for x in fresh]
    assert len(fresh) == 4 * 2 * FRESH_N_PER_CELL == 1280
    assert len(set(fresh_prompts)) == 1280, f"Duplicate prompts inside fresh set: {1280 - len(set(fresh_prompts))}"
    overlap = orig_set.intersection(fresh_prompts)
    assert len(overlap) == 0, f"Found {len(overlap)} overlapping prompt(s) with seed {ORIG_SEED}!"
    fresh_digest = hashlib.sha256(json.dumps(fresh_prompts).encode("utf-8")).hexdigest()
    return fresh, fresh_digest, orig_digest


def mode_self_test() -> None:
    print("=== Running Step A Look-Up Replication --mode self_test (CPU only) ===", flush=True)
    base_sha = base_mod.sha256_file(Path(base_mod.__file__).resolve())
    assert base_sha == EXPECTED_BASE_SCRIPT_SHA, f"Base script SHA changed: {base_sha}"
    fresh1, fd1, od = build_fresh_disjoint_dataset()
    fresh2, fd2, _ = build_fresh_disjoint_dataset()
    assert fresh1 == fresh2 and fd1 == fd2
    assert len(FIXED_22_SELECTOR_HEADS) == 22 and len(set(FIXED_22_SELECTOR_HEADS)) == 22
    assert sum(not x["is_recent"] for x in fresh1) == 640
    assert sum(x["is_recent"] for x in fresh1) == 640
    for ly in base_mod.LAYOUTS:
        assert sum(x["layout"] == ly and not x["is_recent"] for x in fresh1) == 160
        assert sum(x["layout"] == ly and x["is_recent"] for x in fresh1) == 160
    # Exact McNemar sanity: (10, 0) -> 2 * 0.5^10 = 0.001953125; (5, 5) -> 1.0
    assert abs(exact_mcnemar_p(10, 0) - 2.0 * (0.5 ** 10)) < 1e-12
    assert exact_mcnemar_p(5, 5) == 1.0
    print(
        f"  [PASS] N=1,280 fresh items (seed={FRESH_SEED}, digest={fd1[:16]}), "
        f"0 overlap with seed={ORIG_SEED} ({od[:16]}), 0 internal dups, base_sha verified, 22 fixed heads locked",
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
    assert base_sha == EXPECTED_BASE_SCRIPT_SHA, f"Base script SHA changed: {base_sha}"
    gpu_name = torch.cuda.get_device_name(0)
    torch.cuda.reset_peak_memory_stats()

    print(
        f"=== STEP A LOOK-UP REPLICATION (N=1,280) | script={script_sha[:12]} | base={base_sha[:12]} "
        f"| gpu={gpu_name} | torch={torch.__version__} | transformers={transformers.__version__} ===",
        flush=True,
    )

    tok = AutoTokenizer.from_pretrained(base_mod.MODEL_ID, local_files_only=args.local_files_only)
    pad_id = tok.eos_token_id if tok.pad_token_id is None else tok.pad_token_id
    assert pad_id is not None

    fresh_raw, fresh_digest, orig_digest = build_fresh_disjoint_dataset()
    tok_items, digit_id_list = base_mod.tokenize_and_locate(fresh_raw, tok)
    is_rec = np.array([it["is_recent"] for it in tok_items], dtype=bool)
    is_nr = ~is_rec
    layouts = np.array([it["layout"] for it in tok_items])
    py_nr = is_nr & (layouts == "python_assign")
    t_reads_all = [it["t_read"] for it in tok_items]
    t_reads_nr = [it["t_read"] for it in tok_items if not it["is_recent"]]
    assert int(is_nr.sum()) == 640 and int(py_nr.sum()) == 160
    print(
        f"  [DATA] N={len(tok_items)} (nr=640, mr=640, py_nr=160) | 0 overlap w/ seed {ORIG_SEED} "
        f"| t_read={min(t_reads_all)}..{max(t_reads_all)} (med={int(np.median(t_reads_all))}) | digest={fresh_digest[:16]}",
        flush=True,
    )

    # Strictly distinct vault passages matched to exact length t_i + 1 for ALL 640 not_recent items
    vault_seqs_nr, vault_idxs_nr, _ = base_mod.build_matched_reference_seqs(
        t_reads_nr, Path(args.vault_jsonl), None, tok
    )
    assert len(vault_seqs_nr) == 640 and len(set(vault_idxs_nr)) == 640
    assert all(len(s) == t + 1 for s, t in zip(vault_seqs_nr, t_reads_nr))
    print("  [REF] Matched 640 strictly distinct vault passages for all 640 not_recent items", flush=True)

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

    sel22_mask = np.zeros((base_mod.N_LAYERS, base_mod.N_HEADS), dtype=bool)
    for li, hi in FIXED_22_SELECTOR_HEADS:
        sel22_mask[li, hi] = True
    py_in_nr = layouts[is_nr] == "python_assign"
    assert int(py_in_nr.sum()) == 160

    specs: list[tuple[str, int, str]] = [
        ("step0", 0, "baseline"),
        ("a_kl", 101, "required"), ("a_kl", 102, "required"), ("a_kl", 103, "required"),
        ("a_kl_distill", 101, "required"), ("a_kl_distill", 102, "required"), ("a_kl_distill", 103, "required"),
        ("b_prime_distill", 101, "required"), ("b_prime_distill", 102, "required"), ("b_prime_distill", 103, "required"),
        ("b_prime_lam01", 101, "required"), ("b_prime_lam01", 102, "required"), ("b_prime_lam01", 103, "required"),
        ("a", 101, "s101_ref"), ("b_prime", 101, "s101_ref"),
    ]

    ckpt_dir = Path(args.ckpt_dir)
    cache: dict[tuple[str, int], dict[str, np.ndarray]] = {}
    per_ckpt: dict[str, Any] = {}

    for arm, sd, role in specs:
        ts = time.time()
        if arm != "step0":
            cp = ckpt_dir / f"live_sync_{arm}_s{sd}_bf16_state_dict.pt"
            if not cp.exists():
                if role == "required":
                    raise FileNotFoundError(f"Missing required checkpoint: {cp.name}")
                print(f"  [SKIP] {cp.name} missing", flush=True)
                continue
            state = torch.load(cp, map_location="cpu", weights_only=True)
            model.load_state_dict(state, strict=True)
            del state
            model.eval()
            cname_file = cp.name
        else:
            cname_file = "base_hf_cache"

        lk = base_mod.score_model_lookup(model, tok_items, digit_id_list, pad_id, batch_size=args.batch_size)
        vf = base_mod.score_model_ref_entropy(model, vault_seqs_nr, pad_id, batch_size=args.batch_size)

        # Store compact slices for paired CIs (22 fixed heads + summary arrays)
        h_nr_read = lk["h_no0"][is_nr]     # [640, 28, 16]
        h_nr_vault = vf["h_no0"]           # [640, 28, 16]
        dh_nr = h_nr_read - h_nr_vault
        dh_w0_nr = lk["h_with"][is_nr] - vf["h_with"]
        pp_nr = lk["p_prev"][is_nr]
        pr_nr = lk["p_rec"][is_nr]
        ps_nr = lk["p_stale_last"][is_nr]
        p0_nr = lk["p_tok0"][is_nr]

        sel22_h_read = np.stack([h_nr_read[:, li, hi] for (li, hi) in FIXED_22_SELECTOR_HEADS], axis=1)   # [640, 22]
        sel22_h_vault = np.stack([h_nr_vault[:, li, hi] for (li, hi) in FIXED_22_SELECTOR_HEADS], axis=1)
        sel22_dh = sel22_h_read - sel22_h_vault
        sel22_dh_w0 = np.stack([dh_w0_nr[:, li, hi] for (li, hi) in FIXED_22_SELECTOR_HEADS], axis=1)
        sel22_pp = np.stack([pp_nr[:, li, hi] for (li, hi) in FIXED_22_SELECTOR_HEADS], axis=1)
        sel22_pr = np.stack([pr_nr[:, li, hi] for (li, hi) in FIXED_22_SELECTOR_HEADS], axis=1)
        sel22_ps = np.stack([ps_nr[:, li, hi] for (li, hi) in FIXED_22_SELECTOR_HEADS], axis=1)
        sel22_p0 = np.stack([p0_nr[:, li, hi] for (li, hi) in FIXED_22_SELECTOR_HEADS], axis=1)

        cache[(arm, sd)] = {
            "hit_vocab": lk["hit_vocab"],
            "hit_digit": lk["hit_digit"],
            "hit_present": lk["hit_present"],
            "hit_rec_err": lk["hit_rec_err"],
            "hit_stale_err": lk["hit_stale_err"],
            "sel22_h_read": sel22_h_read,
            "sel22_h_vault": sel22_h_vault,
            "sel22_dh": sel22_dh,
            "sel22_dh_w0": sel22_dh_w0,
            "sel22_pp": sel22_pp,
            "sel22_pr": sel22_pr,
            "sel22_ps": sel22_ps,
            "sel22_p0": sel22_p0,
            "all448_h_read": h_nr_read.mean(axis=(1, 2)),
            "all448_h_vault": h_nr_vault.mean(axis=(1, 2)),
            "all448_dh": dh_nr.mean(axis=(1, 2)),
        }

        acc = base_mod.summarize_accuracy(lk, tok_items)
        py_acc = acc["by_layout"]["python_assign"]["not_recent"]["vocab_top1"]["mean"]
        pr_acc = acc["by_layout"]["prose_ledger"]["not_recent"]["vocab_top1"]["mean"]
        kv_acc = acc["by_layout"]["kv_log"]["not_recent"]["vocab_top1"]["mean"]
        tb_acc = acc["by_layout"]["table_rows"]["not_recent"]["vocab_top1"]["mean"]

        key_name = "step0" if arm == "step0" else f"{arm}_s{sd}"
        per_ckpt[key_name] = {
            "arm": arm,
            "seed": sd,
            "role": role,
            "ckpt_filename": cname_file,
            "elapsed_sec": round(time.time() - ts, 2),
            "accuracy": acc,
            "fixed22_selector_nr_all640": {
                "H_no0_read": round(float(sel22_h_read.mean()), 5),
                "H_no0_vault": round(float(sel22_h_vault.mean()), 5),
                "dH_no0_vs_vault": round(float(sel22_dh.mean()), 5),
                "dH_with0_vs_vault": round(float(sel22_dh_w0.mean()), 5),
                "p_prev": round(float(sel22_pp.mean()), 5),
                "p_rec": round(float(sel22_pr.mean()), 5),
                "p_prev_minus_p_rec": round(float((sel22_pp - sel22_pr).mean()), 5),
                "p_stale_last": round(float(sel22_ps.mean()), 5),
                "p_tok0_read": round(float(sel22_p0.mean()), 5),
            },
            "fixed22_selector_nr_python160": {
                "H_no0_read": round(float(sel22_h_read[py_in_nr].mean()), 5),
                "H_no0_vault": round(float(sel22_h_vault[py_in_nr].mean()), 5),
                "dH_no0_vs_vault": round(float(sel22_dh[py_in_nr].mean()), 5),
                "p_prev": round(float(sel22_pp[py_in_nr].mean()), 5),
                "p_rec": round(float(sel22_pr[py_in_nr].mean()), 5),
                "p_stale_last": round(float(sel22_ps[py_in_nr].mean()), 5),
            },
            "all448_nr_all640": {
                "H_no0_read": round(float(h_nr_read.mean()), 5),
                "H_no0_vault": round(float(h_nr_vault.mean()), 5),
                "dH_no0_vs_vault": round(float(dh_nr.mean()), 5),
            },
        }
        print(
            f"  [{key_name:20s}] {time.time()-ts:5.1f}s | py_nr={py_acc:.4f} | all_nr={acc['not_recent']['vocab_top1']['mean']:.4f} "
            f"(prose={pr_acc:.4f} kv={kv_acc:.4f} tbl={tb_acc:.4f}) mr={acc['most_recent']['vocab_top1']['mean']:.4f} "
            f"| sel22 dH={sel22_dh.mean():+.4f} pp={sel22_pp.mean():.4f} (py_pp={sel22_pp[py_in_nr].mean():.4f})",
            flush=True,
        )

    def get_e(arm: str, s: int) -> dict[str, np.ndarray]:
        return cache[("step0", 0)] if arm == "step0" else cache[(arm, s)]

    def build_contrast(arm_a: str, arm_b: str, seeds: tuple[int, ...], tag_idx: int) -> dict[str, Any]:
        c: dict[str, Any] = {"arm_a": arm_a, "arm_b": arm_b, "seeds": list(seeds)}
        all_m = np.ones(len(tok_items), dtype=bool)
        acc_c: dict[str, Any] = {}
        scopes = [
            ("python_assign_not_recent_PRIMARY", py_nr),
            ("all_layouts_not_recent", is_nr),
            ("all_layouts_most_recent", is_rec),
            ("all_1280", all_m),
            ("prose_ledger_not_recent", is_nr & (layouts == "prose_ledger")),
            ("kv_log_not_recent", is_nr & (layouts == "kv_log")),
            ("table_rows_not_recent", is_nr & (layouts == "table_rows")),
            ("python_assign_most_recent", is_rec & (layouts == "python_assign")),
            ("prose_ledger_most_recent", is_rec & (layouts == "prose_ledger")),
            ("kv_log_most_recent", is_rec & (layouts == "kv_log")),
            ("table_rows_most_recent", is_rec & (layouts == "table_rows")),
        ]
        for si, (sname, smask) in enumerate(scopes):
            ha_l = [get_e(arm_a, s)["hit_vocab"][smask] for s in seeds]
            hb_l = [get_e(arm_b, s)["hit_vocab"][smask] for s in seeds]
            acc_c[sname] = paired_binary_block(ha_l, hb_l, seeds, tag_idx * 1000 + si * 20)
        # Also digit_10way & present_kway on primary python_assign_not_recent
        for mkey, off in (("hit_digit", 500), ("hit_present", 550)):
            acc_c[f"python_assign_not_recent_{mkey}"] = paired_binary_block(
                [get_e(arm_a, s)[mkey][py_nr] for s in seeds],
                [get_e(arm_b, s)[mkey][py_nr] for s in seeds],
                seeds,
                tag_idx * 1000 + off,
            )
        c["accuracy"] = acc_c

        # Fixed 22-head selector metrics (all 640 not_recent AND python_assign 160 not_recent)
        sel_all: dict[str, Any] = {}
        sel_py: dict[str, Any] = {}
        for mi, mkey in enumerate(("sel22_h_read", "sel22_h_vault", "sel22_dh", "sel22_dh_w0", "sel22_pp", "sel22_pr", "sel22_ps", "sel22_p0")):
            diffs_all = [get_e(arm_a, s)[mkey].mean(axis=1) - get_e(arm_b, s)[mkey].mean(axis=1) for s in seeds]
            diffs_py = [x[py_in_nr] for x in diffs_all]
            sel_all[mkey] = {
                "item_boot_clustered": boot_ci(np.mean(diffs_all, axis=0), seed=BOOT_SEED + tag_idx * 1000 + 600 + mi),
                "seed_paired_t": paired_seed_t([float(x.mean()) for x in diffs_all]),
            }
            sel_py[mkey] = {
                "item_boot_clustered": boot_ci(np.mean(diffs_py, axis=0), seed=BOOT_SEED + tag_idx * 1000 + 650 + mi),
                "seed_paired_t": paired_seed_t([float(x.mean()) for x in diffs_py]),
            }
        # Margin p_prev - p_rec
        mg_all = [
            (get_e(arm_a, s)["sel22_pp"] - get_e(arm_a, s)["sel22_pr"]).mean(axis=1)
            - (get_e(arm_b, s)["sel22_pp"] - get_e(arm_b, s)["sel22_pr"]).mean(axis=1)
            for s in seeds
        ]
        sel_all["sel22_p_prev_minus_p_rec"] = {
            "item_boot_clustered": boot_ci(np.mean(mg_all, axis=0), seed=BOOT_SEED + tag_idx * 1000 + 690),
            "seed_paired_t": paired_seed_t([float(x.mean()) for x in mg_all]),
        }
        sel_py["sel22_p_prev_minus_p_rec"] = {
            "item_boot_clustered": boot_ci(np.mean([x[py_in_nr] for x in mg_all], axis=0), seed=BOOT_SEED + tag_idx * 1000 + 691),
            "seed_paired_t": paired_seed_t([float(x[py_in_nr].mean()) for x in mg_all]),
        }
        c["fixed22_selector_nr_all640"] = sel_all
        c["fixed22_selector_nr_python160"] = sel_py

        # Strong-2 and Core-7 mean p_prev & H_no0_read checks
        for sub_name, sub_heads in (("strong2_L19H5_L20H14", FIXED_2_STRONG_HEADS), ("core7", FIXED_7_CORE_HEADS)):
            idxs = [FIXED_22_SELECTOR_HEADS.index(h) for h in sub_heads]
            dp = [get_e(arm_a, s)["sel22_pp"][:, idxs].mean(axis=1) - get_e(arm_b, s)["sel22_pp"][:, idxs].mean(axis=1) for s in seeds]
            dhr = [get_e(arm_a, s)["sel22_h_read"][:, idxs].mean(axis=1) - get_e(arm_b, s)["sel22_h_read"][:, idxs].mean(axis=1) for s in seeds]
            c[f"{sub_name}_nr_all640"] = {
                "p_prev": boot_ci(np.mean(dp, axis=0), seed=BOOT_SEED + tag_idx * 1000 + 710),
                "H_no0_read": boot_ci(np.mean(dhr, axis=0), seed=BOOT_SEED + tag_idx * 1000 + 711),
            }

        # All-448 head mean reference
        c["all448_nr_all640"] = {
            k: boot_ci(np.mean([get_e(arm_a, s)[k] - get_e(arm_b, s)[k] for s in seeds], axis=0), seed=BOOT_SEED + tag_idx * 1000 + 720 + ki)
            for ki, k in enumerate(("all448_h_read", "all448_h_vault", "all448_dh"))
        }

        # Per-head delta across all 22 fixed selector heads (all 640 nr)
        per_h = {}
        n_pp_up = n_pp_dn = n_hr_cool = n_hr_warm = n_dh_cool = n_dh_warm = 0
        for hi_idx, (li, hi) in enumerate(FIXED_22_SELECTOR_HEADS):
            d_hr = boot_ci(np.mean([get_e(arm_a, s)["sel22_h_read"][:, hi_idx] - get_e(arm_b, s)["sel22_h_read"][:, hi_idx] for s in seeds], axis=0), seed=BOOT_SEED + 800 + hi_idx)
            d_hv = boot_ci(np.mean([get_e(arm_a, s)["sel22_h_vault"][:, hi_idx] - get_e(arm_b, s)["sel22_h_vault"][:, hi_idx] for s in seeds], axis=0), seed=BOOT_SEED + 830 + hi_idx)
            d_dh = boot_ci(np.mean([get_e(arm_a, s)["sel22_dh"][:, hi_idx] - get_e(arm_b, s)["sel22_dh"][:, hi_idx] for s in seeds], axis=0), seed=BOOT_SEED + 860 + hi_idx)
            d_pp = boot_ci(np.mean([get_e(arm_a, s)["sel22_pp"][:, hi_idx] - get_e(arm_b, s)["sel22_pp"][:, hi_idx] for s in seeds], axis=0), seed=BOOT_SEED + 890 + hi_idx)
            d_pp_py = boot_ci(np.mean([get_e(arm_a, s)["sel22_pp"][py_in_nr, hi_idx] - get_e(arm_b, s)["sel22_pp"][py_in_nr, hi_idx] for s in seeds], axis=0), seed=BOOT_SEED + 920 + hi_idx)
            if d_pp["ci95_gt_0"]:
                n_pp_up += 1
            elif d_pp["ci95_lt_0"]:
                n_pp_dn += 1
            if d_hr["ci95_lt_0"]:
                n_hr_cool += 1
            elif d_hr["ci95_gt_0"]:
                n_hr_warm += 1
            if d_dh["ci95_lt_0"]:
                n_dh_cool += 1
            elif d_dh["ci95_gt_0"]:
                n_dh_warm += 1
            per_h[f"L{li}H{hi}"] = {
                "dH_read": d_hr, "dH_vault": d_hv, "d_dH_no0": d_dh,
                "d_p_prev_all640": d_pp, "d_p_prev_py160": d_pp_py,
            }
        c["fixed22_per_head_counts_nr_all640"] = {
            "p_prev_up_gt0": n_pp_up, "p_prev_down_lt0": n_pp_dn,
            "H_read_cooled_lt0": n_hr_cool, "H_read_warmed_gt0": n_hr_warm,
            "dH_vs_vault_cooled_lt0": n_dh_cool, "dH_vs_vault_warmed_gt0": n_dh_warm,
        }
        c["fixed22_per_head_nr"] = per_h
        return c

    contrasts = {
        "b_prime_distill_minus_a_kl_distill": build_contrast("b_prime_distill", "a_kl_distill", (101, 102, 103), 1),
        "b_prime_lam01_minus_a_kl": build_contrast("b_prime_lam01", "a_kl", (101, 102, 103), 2),
        "a_kl_distill_minus_a_kl": build_contrast("a_kl_distill", "a_kl", (101, 102, 103), 3),
        "a_kl_minus_step0": build_contrast("a_kl", "step0", (101, 102, 103), 4),
        "a_kl_distill_minus_step0": build_contrast("a_kl_distill", "step0", (101, 102, 103), 5),
        "b_prime_distill_minus_step0": build_contrast("b_prime_distill", "step0", (101, 102, 103), 6),
    }
    if ("b_prime", 101) in cache and ("a_kl", 101) in cache:
        contrasts["b_prime_minus_a_kl_s101_ref"] = build_contrast("b_prime", "a_kl", (101,), 7)
    if ("b_prime", 101) in cache and ("a", 101) in cache:
        contrasts["b_prime_minus_a_s101_ref"] = build_contrast("b_prime", "a", (101,), 8)
    if ("a_kl", 101) in cache and ("a", 101) in cache:
        contrasts["a_kl_minus_a_s101_ref"] = build_contrast("a_kl", "a", (101,), 9)

    prim = contrasts["b_prime_distill_minus_a_kl_distill"]["accuracy"]["python_assign_not_recent_PRIMARY"]
    prim_boot = prim["pooled_primary_problem_clustered_boot"]
    sec_all_nr = contrasts["b_prime_distill_minus_a_kl_distill"]["accuracy"]["all_layouts_not_recent"]["pooled_primary_problem_clustered_boot"]
    sec_pp = contrasts["b_prime_distill_minus_a_kl_distill"]["fixed22_selector_nr_all640"]["sel22_pp"]["item_boot_clustered"]
    sec_pp_py = contrasts["b_prime_distill_minus_a_kl_distill"]["fixed22_selector_nr_python160"]["sel22_pp"]["item_boot_clustered"]
    replicated = bool(prim_boot["ci95_gt_0"])
    verdict = "REPLICATED" if replicated else "NOT_REPLICATED"

    pk_alloc = torch.cuda.max_memory_allocated() / (1024 ** 3)
    pk_res = torch.cuda.max_memory_reserved() / (1024 ** 3)
    elapsed = time.time() - t0

    report = {
        "status": "STEP_A_LOOKUP_REPLICATION_COMPLETE",
        "authority_ref": "Author's Reply (2026-12-05 ~19:10 PT) (PR agent), Point 2: Step A look-up replication",
        "zero_text_stored": True,
        "script_sha256": script_sha,
        "generator_base_script_sha256": base_sha,
        "preregistered_step_a_reading": {
            "rule": "REPLICATED iff python_assign not_recent accuracy (vocab_top1, n=160 fresh items disjoint from seed 20261205), b_prime_distill minus a_kl_distill, 3 seeds {101,102,103}, has problem-clustered seed-averaged paired bootstrap 95% CI strictly > 0.",
            "verdict": verdict,
            "bar_met": replicated,
            "proceed_to_step_b_allowed": replicated,
            "primary_python_assign_nr_diff_clustered": prim_boot,
            "primary_python_assign_nr_seed_t": prim["seed_paired_t"],
            "secondary_all_layouts_nr_diff_clustered": sec_all_nr,
            "secondary_fixed22_p_prev_nr_all640": sec_pp,
            "secondary_fixed22_p_prev_nr_python160": sec_pp_py,
        },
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
            "peak_cuda_mem_allocated_gib": round(pk_alloc, 4),
            "peak_cuda_mem_reserved_gib": round(pk_res, 4),
            "total_elapsed_sec": round(elapsed, 2),
        },
        "dataset_spec": {
            "fresh_seed": FRESH_SEED,
            "n_total": 1280,
            "n_not_recent": 640,
            "n_most_recent": 640,
            "n_per_layout_x_condition": FRESH_N_PER_CELL,
            "layouts": list(base_mod.LAYOUTS),
            "fresh_prompts_sha256": fresh_digest,
            "excluded_discovery_seed": ORIG_SEED,
            "excluded_discovery_prompts_sha256": orig_digest,
            "overlap_with_discovery_set": 0,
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
        "per_checkpoint": per_ckpt,
        "contrasts": contrasts,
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
        f"[STEP_A_DONE] verdict={verdict} | primary py_nr={prim_boot['mean']:+.5f} {prim_boot['ci95']} "
        f"| sec all_nr={sec_all_nr['mean']:+.5f} {sec_all_nr['ci95']} "
        f"| sec sel22_pp={sec_pp['mean']:+.5f} {sec_pp['ci95']} "
        f"| peak={pk_alloc:.3f}/{pk_res:.3f} GiB | elapsed={elapsed:.1f}s | sha={out_sha[:12]}",
        flush=True,
    )


def main() -> None:
    ap = argparse.ArgumentParser(description="Step A Fresh N=1,280 Look-Up Replication (inference only)")
    ap.add_argument("--mode", choices=("self_test", "run"), required=True)
    ap.add_argument("--ckpt-dir", type=str, default="")
    ap.add_argument("--vault-jsonl", type=str, default="")
    ap.add_argument("--out-json", type=str, default="exploratory_qwen06b_lookup_replication_report.json")
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--local-files-only", action="store_true")
    args = ap.parse_args()
    if args.mode == "self_test":
        mode_self_test()
    else:
        mode_run(args)


if __name__ == "__main__":
    main()
