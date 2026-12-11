#!/usr/bin/env python3
"""
PART 4 "REVERSED, CONFIRMED" & "HEAD FUNCTION MAP" (Inference Only, Untouched Qwen3-0.6B-Base).
Authority: Author's Reply (2026-12-05 ~23:10 PT) (paper agent), Points 3 & 4.

Reuses WITHOUT modifying:
  - `run_exploratory_qwen06b_cold_heads_cuda.py` (`15ab89e6...`)
  - `run_exploratory_qwen06b_cool_uncool.py` (`8e765dc0...`)
  - `run_exploratory_qwen06b_aimed_dial_part3.py` (`42c8c217...`)

Disjoint datasets (0 internal dup & 0 pairwise prompt overlap across ALL 15 sets 20261205..20261219):
  - `SEED_P4_CONFIRM = 20261218`: Part 4 fresh CONFIRM set, N = 1,280 (4x2x160; scored ONCE)
  - `SEED_HEADMAP    = 20261219`: Head Function Map tuning-type set, N = 400 (4x2x50; descriptive)

PART 4 locked classes & multipliers from Part 3 (`p3_locked_classes_before_confirm.json`, SHA `dc64633d1084`, NO re-tuning):
  - LATEST (5):          L18H2, L16H7, L17H2, L17H1, L18H4  (softened by b_S = 0.25)
  - LATEST_NO_L18H4 (4): L18H2, L16H7, L17H2, L17H1         (excludes token-0 sink L18H4, p_tok0=0.93)
  - STALE (5):           L19H5, L20H14, L22H7, L19H4, L18H5 (sharpened by b_L = 1.50)
  Arms: `as_is`, `reversed`, `soften_latest`, `sharpen_stale`, `soften_latest_no_l18h4`.
  Two primary contrasts at Bonferroni 97.5% `[0.0125, 0.9875]` (REVERSED minus as_is):
    (7) `all_1280` accuracy
    (8) `python_assign not_recent` accuracy (n = 160)
  NLL damage gate: delta_wt2 <= +0.05 AND delta_vault <= +0.02 vs `as_is`.
  Reading: `REVERSED_REPLICATES` iff (7) > 0, (8) > 0, delta_wt2 <= +0.05, and delta_vault <= +0.02.

HEAD FUNCTION MAP (descriptive, all 22 fixed selector heads from `a9a921f`):
  (a) Mean-ablation knock-out (replacing head output with its mean over the set):
        - Primary: answer-position (`t_read`) mean ablation
        - Sensitivity: all-token-position mean ablation
        Reports delta (`ko - as_is`) and head contribution (`as_is - ko`) on accuracy (`all_400`,
        `all_nr`, `py_nr`) and answer-position logit gap (`latest - stale`, plus separate `latest` & `stale`).
  (b) Direct effect through final norm and unembedding:
        - Literal: `lm_head(model.model.norm(w_{i,l,h}))`
        - Linear additive DLA: `lm_head((w_{i,l,h} / rms(h_final_i)) * norm.weight)`
  Classifies each head `HELPER`, `SUPPRESSOR`, or `NEUTRAL` (95% CI on `head_contrib` logit gap `latest - stale`),
  beside its `as_is` aim rate (`exact` & `stale`), `p_tok0`, `p_prev`, `h_no0`, and Part 3 class.

Inference only. Zero downloads (--local-files-only). Zero Mac files. Zero paper/ edits.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

import run_exploratory_qwen06b_cold_heads_cuda as base_mod  # noqa: E402
import run_exploratory_qwen06b_cool_uncool as cu_mod  # noqa: E402
import run_exploratory_qwen06b_aimed_dial_part3 as p3_mod  # noqa: E402

EXPECTED_BASE_SHA = "15ab89e64e00267b3f4f61238937e14ca951d93379ab235795e64cab6e9844fe"
EXPECTED_CU_SHA = "8e765dc0d4a7c018aa3921918ed271da2bb17482fb2d0723c1f974c862fb85e2"
EXPECTED_P3_SHA = "42c8c21779e5157eb20865fb12f81e5b6dc46fe3986a3269f78674264e2ff4de"

SEED_P4_CONFIRM = 20261218
N_PER_CELL_P4 = 160  # 4 x 2 x 160 = 1,280
BOOT_SEED_P4 = 20261218

SEED_HEADMAP = 20261219
N_PER_CELL_HM = 50  # 4 x 2 x 50 = 400
BOOT_SEED_HM = 20261219

# Locked verbatim from Part 3 (`p3_locked_classes_before_confirm.json`, SHA dc64633d1084)
LOCKED_P3_LATEST: tuple[tuple[int, int], ...] = ((18, 2), (16, 7), (17, 2), (17, 1), (18, 4))
LOCKED_P3_LATEST_NO_L18H4: tuple[tuple[int, int], ...] = ((18, 2), (16, 7), (17, 2), (17, 1))
LOCKED_P3_STALE: tuple[tuple[int, int], ...] = ((19, 5), (20, 14), (22, 7), (19, 4), (18, 5))
LOCKED_B_SOFTEN = 0.25
LOCKED_B_SHARPEN = 1.5

MAX_WT2_DAMAGE = 0.05
MAX_VAULT_DAMAGE = 0.02


def verify_all_15_datasets_disjoint() -> dict[str, Any]:
    specs: list[tuple[str, int, int, str | None]] = list(cu_mod.PRIOR_SPECS) + [
        ("cool_p1_tune", cu_mod.SEED_P1_TUNE, cu_mod.N_PER_CELL_P1_TUNE, "43fbcfcaa4d4"),
        ("cool_p1_confirm", cu_mod.SEED_P1_CONFIRM, cu_mod.N_PER_CELL_P1_CONFIRM, "3c27ea93c2df"),
        ("cool_p2_tune", cu_mod.SEED_P2_TUNE, cu_mod.N_PER_CELL_P2_TUNE, "f31a0b3696e6"),
        ("cool_p2_confirm", cu_mod.SEED_P2_CONFIRM, cu_mod.N_PER_CELL_P2_CONFIRM, "4bd61bd80881"),
        ("aimed_p3_tune", p3_mod.SEED_P3_TUNE, p3_mod.N_PER_CELL_P3_TUNE, "c2b1777ea619"),
        ("aimed_p3_confirm", p3_mod.SEED_P3_CONFIRM, p3_mod.N_PER_CELL_P3_CONFIRM, "11f7cbec9386"),
        ("vbd_fit_2000", 20261216, 250, "a257886bda1c"),
        ("vbd_test_1280", 20261217, 160, "8eed072a99d4"),
        ("part4_reversed_confirm", SEED_P4_CONFIRM, N_PER_CELL_P4, None),
        ("head_function_map_400", SEED_HEADMAP, N_PER_CELL_HM, None),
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


def decide_part4_verdict(c7_gt0: bool, c8_gt0: bool, wt2_ok: bool, vault_ok: bool) -> str:
    nll_ok = wt2_ok and vault_ok
    if c7_gt0 and c8_gt0 and nll_ok:
        return "REVERSED_REPLICATES"
    if c7_gt0 and c8_gt0 and not nll_ok:
        return "REVERSED_ACCURACY_ONLY_NLL_DAMAGE"
    if c7_gt0 or c8_gt0:
        return "REVERSED_PARTIAL"
    return "REVERSED_FAILS_TO_REPLICATE"


def classify_head_role(ci95: list[float]) -> str:
    """Given 95% CI on `head_contrib = as_is - knocked_out` (latest - stale logit gap)."""
    if ci95[0] > 0.0:
        return "HELPER"
    if ci95[1] < 0.0:
        return "SUPPRESSOR"
    return "NEUTRAL"


def mode_self_test() -> None:
    assert base_mod.sha256_file(Path(base_mod.__file__)) == EXPECTED_BASE_SHA
    assert base_mod.sha256_file(Path(cu_mod.__file__)) == EXPECTED_CU_SHA
    assert base_mod.sha256_file(Path(p3_mod.__file__)) == EXPECTED_P3_SHA
    assert set(LOCKED_P3_LATEST).isdisjoint(LOCKED_P3_STALE)
    assert set(LOCKED_P3_LATEST_NO_L18H4) == set(LOCKED_P3_LATEST) - {(18, 4)}
    assert set(LOCKED_P3_LATEST).issubset(cu_mod.FIXED_22_SET)
    assert set(LOCKED_P3_STALE).issubset(cu_mod.FIXED_22_SET)

    ds = verify_all_15_datasets_disjoint()
    assert ds["part4_reversed_confirm"]["n"] == 1280
    assert ds["head_function_map_400"]["n"] == 400

    assert decide_part4_verdict(True, True, True, True) == "REVERSED_REPLICATES"
    assert decide_part4_verdict(True, True, False, True) == "REVERSED_ACCURACY_ONLY_NLL_DAMAGE"
    assert decide_part4_verdict(True, True, True, False) == "REVERSED_ACCURACY_ONLY_NLL_DAMAGE"
    assert decide_part4_verdict(True, False, True, True) == "REVERSED_PARTIAL"
    assert decide_part4_verdict(False, True, True, True) == "REVERSED_PARTIAL"
    assert decide_part4_verdict(False, False, True, True) == "REVERSED_FAILS_TO_REPLICATE"

    assert classify_head_role([0.05, 0.20]) == "HELPER"
    assert classify_head_role([-0.30, -0.02]) == "SUPPRESSOR"
    assert classify_head_role([-0.05, 0.08]) == "NEUTRAL"

    print(
        f"[SELF_TEST PASS] 15 datasets 0 overlap | "
        f"p4_conf={ds['part4_reversed_confirm']['prompts_sha256'][:12]} (N=1280) "
        f"headmap={ds['head_function_map_400']['prompts_sha256'][:12]} (N=400) | "
        f"locked classes LATEST(5)/NO_L18H4(4)/STALE(5) b_S={LOCKED_B_SOFTEN} b_L={LOCKED_B_SHARPEN} | verdicts OK",
        flush=True,
    )


def mode_part4(args: argparse.Namespace) -> None:
    """PART 4 'REVERSED, CONFIRMED' on fresh seed 20261218 (N=1,280, scored ONCE) + full WT2/Vault NLL."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    t0 = time.time()
    script_sha = base_mod.sha256_file(Path(__file__))
    assert base_mod.sha256_file(Path(base_mod.__file__)) == EXPECTED_BASE_SHA
    assert base_mod.sha256_file(Path(cu_mod.__file__)) == EXPECTED_CU_SHA
    assert base_mod.sha256_file(Path(p3_mod.__file__)) == EXPECTED_P3_SHA
    ds_info = verify_all_15_datasets_disjoint()

    if args.part3_classes_json:
        cl = json.loads(Path(args.part3_classes_json).read_text(encoding="utf-8"))
        assert cl["LATEST"] == [f"L{l}H{h}" for (l, h) in LOCKED_P3_LATEST], cl["LATEST"]
        assert cl["STALE"] == [f"L{l}H{h}" for (l, h) in LOCKED_P3_STALE], cl["STALE"]

    device, dtype, env_meta = cu_mod.setup_device_dtype(args.device, args.dtype, args.cpu_threads)
    tok = AutoTokenizer.from_pretrained(base_mod.MODEL_ID, local_files_only=args.local_files_only)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    conf_items = base_mod.generate_lookup_dataset(seed=SEED_P4_CONFIRM, n_per_cell=N_PER_CELL_P4)
    tok_conf, digit_id_list = base_mod.tokenize_and_locate(conf_items, tok)
    cu_mod.enrich_tok_items(tok_conf)
    wt2_blocks, vault_seqs = cu_mod.load_wt2_and_vault(tok, Path(args.wikitext2_json), Path(args.vault_jsonl))

    model = AutoModelForCausalLM.from_pretrained(
        base_mod.MODEL_ID, dtype=dtype, attn_implementation="eager", local_files_only=args.local_files_only
    ).to(device)
    model.eval()

    parity = cu_mod.run_parity_checks(model, tok_conf, wt2_blocks, vault_seqs, pad_id, device, dtype)

    arm_specs: list[tuple[str, dict[int, np.ndarray], str]] = [
        ("as_is", {}, "untouched Qwen3-0.6B-Base (b=1.0)"),
        ("reversed", p3_mod.make_dual_b_map(list(LOCKED_P3_STALE), LOCKED_B_SHARPEN, list(LOCKED_P3_LATEST), LOCKED_B_SOFTEN), "REVERSED: b=0.25 on LATEST(5) + b=1.5 on STALE(5)"),
        ("soften_latest", cu_mod.heads_to_b_map(LOCKED_P3_LATEST, LOCKED_B_SOFTEN), "SOFTEN-LATEST alone: b=0.25 on LATEST(5)"),
        ("sharpen_stale", cu_mod.heads_to_b_map(LOCKED_P3_STALE, LOCKED_B_SHARPEN), "SHARPEN-STALE alone: b=1.5 on STALE(5)"),
        ("soften_latest_no_l18h4", cu_mod.heads_to_b_map(LOCKED_P3_LATEST_NO_L18H4, LOCKED_B_SOFTEN), "SOFTEN-LATEST w/o L18H4 sink: b=0.25 on 4 heads (L18H2,L16H7,L17H2,L17H1)"),
    ]

    cache_dir = Path(args.cache_dir) if args.cache_dir else Path(args.out_json).parent / "cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    tag_env = f"{args.device.replace(':', '_')}_{args.dtype}"

    raw_lk: dict[str, dict[str, Any]] = {}
    sum_lk: dict[str, Any] = {}
    raw_nll: dict[str, dict[str, Any]] = {}
    for ri, (aname, bm, adesc) in enumerate(arm_specs):
        ts = time.time()
        rr = cu_mod.eval_lookup_intervention(model, tok_conf, digit_id_list, pad_id, bm, device, dtype, batch_size=args.batch_size, capture_attn=True)
        sm = cu_mod.summarize_lookup_row(rr, tok_conf, digit_id_list, boot_seed=BOOT_SEED_P4 + (ri + 1) * 500)
        sm["description"] = adesc
        raw_lk[aname] = rr

        # Reuse cached as_is or reversed NLL if identical device & dtype!
        if aname == "as_is":
            cp = cache_dir / f"p1_nll_{tag_env}_as_is.json"
        elif aname == "reversed":
            cp = cache_dir / f"p3_nll_{tag_env}_reversed.json"
        else:
            cp = cache_dir / f"p4_nll_{tag_env}_{aname}.json"
        if cp.exists():
            rn = json.loads(cp.read_text(encoding="utf-8"))
        else:
            rn = cu_mod.eval_wt2_and_vault_nll(model, wt2_blocks, vault_seqs, pad_id, bm, device, dtype, batch_size=args.nll_batch_size, attn_mode="sdpa")
            cp.write_text(json.dumps(rn), encoding="utf-8")
        raw_nll[aname] = rn
        sm["wt2_nll"] = rn["wt2_nll"]
        sm["vault_nll"] = rn["vault_nll"]
        sm["elapsed_sec"] = round(time.time() - ts, 2)
        sum_lk[aname] = sm
        print(
            f"  [P4 {aname:<24}] all1280={sm['overall']['all']['vocab_top1']['mean']:.4f} "
            f"py_nr={sm['by_layout']['python_assign']['not_recent']['vocab_top1']['mean']:.4f} "
            f"kv_nr={sm['by_layout']['kv_log']['not_recent']['vocab_top1']['mean']:.4f} "
            f"prose_nr={sm['by_layout']['prose_ledger']['not_recent']['vocab_top1']['mean']:.4f} "
            f"all_mr={sm['overall']['most_recent']['vocab_top1']['mean']:.4f} "
            f"wt2={rn['wt2_nll']:.5f} vault={rn['vault_nll']:.5f} ({sm['elapsed_sec']:.1f}s)",
            flush=True,
        )

    # Contrasts (97.5% Bonferroni CIs for the 2 primary contrasts (7) & (8))
    contrasts = {
        "PRIMARY_reversed_minus_as_is": p3_mod.build_p3_contrast(raw_lk["reversed"]["hit_vocab"], raw_lk["as_is"]["hit_vocab"], tok_conf, BOOT_SEED_P4 + 10000, "reversed", "as_is"),
        "comp_soften_latest_minus_as_is": p3_mod.build_p3_contrast(raw_lk["soften_latest"]["hit_vocab"], raw_lk["as_is"]["hit_vocab"], tok_conf, BOOT_SEED_P4 + 20000, "soften_latest(5h)", "as_is"),
        "comp_sharpen_stale_minus_as_is": p3_mod.build_p3_contrast(raw_lk["sharpen_stale"]["hit_vocab"], raw_lk["as_is"]["hit_vocab"], tok_conf, BOOT_SEED_P4 + 30000, "sharpen_stale(5h)", "as_is"),
        "comp_soften_latest_no_l18h4_minus_as_is": p3_mod.build_p3_contrast(raw_lk["soften_latest_no_l18h4"]["hit_vocab"], raw_lk["as_is"]["hit_vocab"], tok_conf, BOOT_SEED_P4 + 40000, "soften_latest_no_l18h4(4h)", "as_is"),
        "comp_l18h4_effect_sl5_minus_sl4": p3_mod.build_p3_contrast(raw_lk["soften_latest"]["hit_vocab"], raw_lk["soften_latest_no_l18h4"]["hit_vocab"], tok_conf, BOOT_SEED_P4 + 50000, "soften_latest(5h)", "soften_latest_no_l18h4(4h)"),
        "comp_reversed_minus_soften_latest": p3_mod.build_p3_contrast(raw_lk["reversed"]["hit_vocab"], raw_lk["soften_latest"]["hit_vocab"], tok_conf, BOOT_SEED_P4 + 60000, "reversed", "soften_latest(5h)"),
        "comp_reversed_minus_sharpen_stale": p3_mod.build_p3_contrast(raw_lk["reversed"]["hit_vocab"], raw_lk["sharpen_stale"]["hit_vocab"], tok_conf, BOOT_SEED_P4 + 70000, "reversed", "sharpen_stale(5h)"),
    }

    # Additivity / interaction check: (rev - as_is) - [(sl - as_is) + (ss - as_is)]
    py_m = np.array([it["layout"] == "python_assign" and (not it["is_recent"]) for it in tok_conf], dtype=bool)
    inter_vec = (
        raw_lk["reversed"]["hit_vocab"].astype(np.float64)
        - raw_lk["soften_latest"]["hit_vocab"].astype(np.float64)
        - raw_lk["sharpen_stale"]["hit_vocab"].astype(np.float64)
        + raw_lk["as_is"]["hit_vocab"].astype(np.float64)
    )
    interaction = {
        "all_1280": p3_mod.boot_ci_975(inter_vec, seed=BOOT_SEED_P4 + 75001),
        "python_assign_not_recent": p3_mod.boot_ci_975(inter_vec[py_m], seed=BOOT_SEED_P4 + 75002),
    }

    # NLL summary & gate
    bw = np.array(raw_nll["as_is"]["wt2_blk_nlls"], dtype=np.float64)
    bv = np.array(raw_nll["as_is"]["vault_item_nlls"], dtype=np.float64)
    nll_sum: dict[str, Any] = {}
    for ri, (aname, _, _) in enumerate(arm_specs):
        rw = np.array(raw_nll[aname]["wt2_blk_nlls"], dtype=np.float64)
        rv = np.array(raw_nll[aname]["vault_item_nlls"], dtype=np.float64)
        dw = raw_nll[aname]["wt2_nll"] - raw_nll["as_is"]["wt2_nll"]
        dv = raw_nll[aname]["vault_nll"] - raw_nll["as_is"]["vault_nll"]
        e = {
            "wt2_nll": raw_nll[aname]["wt2_nll"],
            "delta_wt2_vs_as_is": round(dw, 6),
            "wt2_within_plus_005": bool(dw <= MAX_WT2_DAMAGE),
            "vault_nll": raw_nll[aname]["vault_nll"],
            "delta_vault_vs_as_is": round(dv, 6),
            "vault_within_plus_002": bool(dv <= MAX_VAULT_DAMAGE),
        }
        if aname != "as_is":
            e["wt2_block_diff_boot"] = p3_mod.boot_ci_975(rw - bw, seed=BOOT_SEED_P4 + 80000 + ri * 10)
            e["vault_item_diff_boot"] = p3_mod.boot_ci_975(rv - bv, seed=BOOT_SEED_P4 + 80005 + ri * 10)
        nll_sum[aname] = e

    c7_b = contrasts["PRIMARY_reversed_minus_as_is"]["all_1280_KEY_SECONDARY"]["paired_boot"]
    c8_b = contrasts["PRIMARY_reversed_minus_as_is"]["python_assign_not_recent_PRIMARY"]["paired_boot"]
    c7_gt0 = bool(c7_b["ci975_bonf_gt_0"])
    c8_gt0 = bool(c8_b["ci975_bonf_gt_0"])
    wt2_ok = bool(nll_sum["reversed"]["wt2_within_plus_005"])
    vault_ok = bool(nll_sum["reversed"]["vault_within_plus_002"])
    verdict = decide_part4_verdict(c7_gt0, c8_gt0, wt2_ok, vault_ok)

    pk_a = round(torch.cuda.max_memory_allocated(device) / (1024 ** 3), 4) if device.type == "cuda" else None
    pk_r = round(torch.cuda.max_memory_reserved(device) / (1024 ** 3), 4) if device.type == "cuda" else None

    report = {
        "status": "PART4_REVERSED_CONFIRMED_COMPLETE",
        "authority_ref": "Author's Reply (2026-12-05 ~23:10 PT) (paper agent), Point 3: PART 4 REVERSED, CONFIRMED",
        "zero_text_stored": True,
        "script_sha256": script_sha,
        "runtime_env": {
            **env_meta,
            "lookup_attn_implementation": "eager",
            "nll_attn_implementation": "sdpa",
            "batch_size": args.batch_size,
            "nll_batch_size": args.nll_batch_size,
            "peak_cuda_mem_allocated_gib": pk_a,
            "peak_cuda_mem_reserved_gib": pk_r,
            "total_elapsed_sec": round(time.time() - t0, 2),
        },
        "parity_checks": parity,
        "datasets_disjoint_all_15": ds_info,
        "locked_from_part3_no_retuning": {
            "source_file_sha256_prefix": "dc64633d1084",
            "LATEST_5": [f"L{l}H{h}" for (l, h) in LOCKED_P3_LATEST],
            "LATEST_NO_L18H4_4": [f"L{l}H{h}" for (l, h) in LOCKED_P3_LATEST_NO_L18H4],
            "STALE_5": [f"L{l}H{h}" for (l, h) in LOCKED_P3_STALE],
            "b_soften_latest": LOCKED_B_SOFTEN,
            "b_sharpen_stale": LOCKED_B_SHARPEN,
        },
        "preregistered_part4_reading": {
            "verdict": verdict,
            "contrast_7_reversed_minus_as_is_all1280_bonf975_gt_0": c7_gt0,
            "contrast_7_reversed_minus_as_is_all1280": c7_b,
            "contrast_8_reversed_minus_as_is_py_nr_bonf975_gt_0": c8_gt0,
            "contrast_8_reversed_minus_as_is_py_nr": c8_b,
            "delta_wt2_reversed_minus_as_is": nll_sum["reversed"]["delta_wt2_vs_as_is"],
            "wt2_within_plus_005": wt2_ok,
            "delta_vault_reversed_minus_as_is": nll_sum["reversed"]["delta_vault_vs_as_is"],
            "vault_within_plus_002": vault_ok,
            "bonferroni_note": "2 primary contrasts (7) & (8) -> two-sided 97.5% CI [0.0125, 0.9875], 10,000 paired bootstrap resamples.",
        },
        "nll_wt2_and_vault": nll_sum,
        "rows": sum_lk,
        "contrasts": contrasts,
        "interaction_rev_minus_additive_sl_plus_ss": interaction,
    }
    sha = cu_mod.check_privacy_and_write(report, Path(args.out_json))
    print(
        f"[P4 DONE] verdict={verdict} | C7(all1280)={c7_b['mean']:+.5f} bonf975={c7_b['ci975_bonf']} | "
        f"C8(py_nr)={c8_b['mean']:+.5f} bonf975={c8_b['ci975_bonf']} | "
        f"d_wt2={nll_sum['reversed']['delta_wt2_vs_as_is']:+.5f} (ok={wt2_ok}) "
        f"d_vault={nll_sum['reversed']['delta_vault_vs_as_is']:+.5f} (ok={vault_ok}) | "
        f"peak={pk_a}/{pk_r} GiB | elapsed={time.time()-t0:.1f}s | sha={sha[:12]}",
        flush=True,
    )


def mode_headmap(args: argparse.Namespace) -> None:
    """HEAD FUNCTION MAP: mean-ablation knock-out + direct norm/unembedding effect for all 22 fixed heads."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    t0 = time.time()
    script_sha = base_mod.sha256_file(Path(__file__))
    assert base_mod.sha256_file(Path(base_mod.__file__)) == EXPECTED_BASE_SHA
    assert base_mod.sha256_file(Path(cu_mod.__file__)) == EXPECTED_CU_SHA
    ds_info = verify_all_15_datasets_disjoint()

    device, dtype, env_meta = cu_mod.setup_device_dtype(args.device, args.dtype, args.cpu_threads)
    tok = AutoTokenizer.from_pretrained(base_mod.MODEL_ID, local_files_only=args.local_files_only)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    items = base_mod.generate_lookup_dataset(seed=SEED_HEADMAP, n_per_cell=N_PER_CELL_HM)
    tok_items, digit_id_list = base_mod.tokenize_and_locate(items, tok)
    cu_mod.enrich_tok_items(tok_items)
    n = len(tok_items)
    order = sorted(range(n), key=lambda i: len(tok_items[i]["input_ids"]))

    model = AutoModelForCausalLM.from_pretrained(
        base_mod.MODEL_ID, dtype=dtype, attn_implementation="eager", local_files_only=args.local_files_only
    ).to(device)
    model.eval()
    for li in cu_mod.SEL_LAYERS:
        assert model.model.layers[li].self_attn.o_proj.bias is None, f"Unexpected o_proj bias at L{li}"

    head_dim = int(model.config.head_dim)
    d_model = int(model.config.hidden_size)
    digit_ids_t = torch.tensor(digit_id_list, dtype=torch.long, device=device)

    # 1. Baseline `as_is` aim rates (using exact cu_mod.eval_lookup_intervention)
    base_lk = cu_mod.eval_lookup_intervention(model, tok_items, digit_id_list, pad_id, {}, device, dtype, batch_size=args.batch_size, capture_attn=True)
    base_sm = cu_mod.summarize_lookup_row(base_lk, tok_items, digit_id_list, boot_seed=BOOT_SEED_HM + 1)

    # 2. Baseline pass capturing pre-o_proj z_h at t_read, all-valid-token sum/count, final pre-norm RMS, and exact logits
    z_read = {lh: np.empty((n, head_dim), dtype=np.float32) for lh in cu_mod.FIXED_22_SELECTOR_HEADS}
    z_alltok_sum = {lh: np.zeros(head_dim, dtype=np.float64) for lh in cu_mod.FIXED_22_SELECTOR_HEADS}
    alltok_cnt = 0
    final_rms = np.empty(n, dtype=np.float32)
    base_hit_v = np.zeros(n, dtype=np.int8)
    base_lg_lat = np.zeros(n, dtype=np.float32)
    base_lg_stl = np.zeros(n, dtype=np.float32)

    cur_idxs: list[int] = []
    cur_treads: Any = None
    cur_lens: list[int] = []
    decomp_max_diff = 0.0
    norm_eps = float(model.model.norm.variance_epsilon)

    hooks = []
    for li in cu_mod.SEL_LAYERS:
        hs_l = [h for (ll, h) in cu_mod.FIXED_22_SELECTOR_HEADS if ll == li]

        def _make_cap(layer_i: int, h_list: list[int]):
            def _pre_hk(mod, inp):
                nonlocal decomp_max_diff
                x = inp[0]  # (bs, L, 16*128)
                bi_ar = torch.arange(len(cur_idxs), device=x.device)
                xr = x[bi_ar, cur_treads, :].view(len(cur_idxs), cu_mod.N_HEADS, head_dim)
                if layer_i == 18 and cur_idxs[0] == order[0]:
                    # Verify additive o_proj decomposition parity!
                    full_o = torch.matmul(x[bi_ar[:2], cur_treads[:2], :].float(), mod.weight.detach().float().T)  # avoid pre-hook self-recursion (o_proj.bias asserted None)
                    sum_o = torch.zeros_like(full_o)
                    for hh in range(cu_mod.N_HEADS):
                        wh = mod.weight[:, hh * head_dim : (hh + 1) * head_dim].float()
                        sum_o = sum_o + torch.matmul(xr[:2, hh, :].float(), wh.T)
                    decomp_max_diff = max(decomp_max_diff, float((full_o - sum_o).abs().max().item()))
                xr_np = xr.float().cpu().numpy()
                for hh in h_list:
                    for bi, gi in enumerate(cur_idxs):
                        z_read[(layer_i, hh)][gi] = xr_np[bi, hh]
                xv = x.view(len(cur_idxs), x.size(1), cu_mod.N_HEADS, head_dim).float()
                for bi, L in enumerate(cur_lens):
                    for hh in h_list:
                        z_alltok_sum[(layer_i, hh)] += xv[bi, :L, hh, :].sum(dim=0).cpu().numpy().astype(np.float64)
            return _pre_hk

        hooks.append(model.model.layers[li].self_attn.o_proj.register_forward_pre_hook(_make_cap(li, hs_l)))

    def _rms_hk(_mod, _inp, out):
        hs = out[0] if isinstance(out, tuple) else out
        bi_ar = torch.arange(len(cur_idxs), device=hs.device)
        hr = hs[bi_ar, cur_treads, :].float()
        rms = torch.sqrt(hr.pow(2).mean(dim=-1) + norm_eps).cpu().numpy()
        for bi, gi in enumerate(cur_idxs):
            final_rms[gi] = rms[bi]

    hooks.append(model.model.layers[-1].register_forward_hook(_rms_hk))

    try:
        model.config._attn_implementation = "sdpa"
        with torch.inference_mode():
            for s0 in range(0, n, args.batch_size):
                cur_idxs = order[s0 : s0 + args.batch_size]
                bs = len(cur_idxs)
                cur_lens = [len(tok_items[gi]["input_ids"]) for gi in cur_idxs]
                alltok_cnt += sum(cur_lens)
                max_l = max(cur_lens)
                inp = torch.full((bs, max_l), pad_id, dtype=torch.long, device=device)
                att = torch.zeros((bs, max_l), dtype=torch.long, device=device)
                cur_treads = torch.tensor([tok_items[gi]["t_read"] for gi in cur_idxs], dtype=torch.long, device=device)
                for bi, gi in enumerate(cur_idxs):
                    L = cur_lens[bi]
                    inp[bi, :L] = torch.tensor(tok_items[gi]["input_ids"], dtype=torch.long, device=device)
                    att[bi, :L] = 1
                out = model(input_ids=inp, attention_mask=att, use_cache=False)
                lg = out.logits[torch.arange(bs, device=device), cur_treads, :].float()
                t1 = lg.argmax(dim=-1).cpu().numpy()
                dlg = lg[:, digit_ids_t].cpu().numpy()
                for bi, gi in enumerate(cur_idxs):
                    it = tok_items[gi]
                    base_hit_v[gi] = int(int(t1[bi]) == digit_id_list[it["ans_val"]])
                    base_lg_lat[gi] = float(dlg[bi, it["ans_val"]])
                    base_lg_stl[gi] = float(max(dlg[bi, sv] for sv in it["stale_vals"]))
                del out, lg
    finally:
        for h in hooks:
            h.remove()

    assert decomp_max_diff < (1e-4 if dtype == torch.float32 else 5e-2), f"o_proj decomp diff={decomp_max_diff}"
    assert int(np.sum(base_hit_v != base_lk["hit_vocab"])) == 0 or dtype != torch.float32
    base_gap = base_lg_lat - base_lg_stl
    print(
        f"[HEADMAP BASE] N={n} all400={base_hit_v.mean():.4f} gap_all={base_gap.mean():+.3f} "
        f"o_proj_decomp_diff={decomp_max_diff:.2e} alltok_cnt={alltok_cnt}",
        flush=True,
    )

    is_nr = np.array([not it["is_recent"] for it in tok_items], dtype=bool)
    py_nr = np.array([it["layout"] == "python_assign" and (not it["is_recent"]) for it in tok_items], dtype=bool)
    pr_nr = np.array([it["layout"] == "prose_ledger" and (not it["is_recent"]) for it in tok_items], dtype=bool)
    kv_nr = np.array([it["layout"] == "kv_log" and (not it["is_recent"]) for it in tok_items], dtype=bool)
    ans_arr = np.array([it["ans_val"] for it in tok_items], dtype=np.int64)
    stl_sets = [it["stale_vals"] for it in tok_items]

    norm_w = model.model.norm.weight.float().to(device)
    lm_w_digits = model.lm_head.weight[digit_ids_t, :].float().to(device)  # (10, d_model)

    def _run_ko(li: int, hh: int, mean_vec: np.ndarray, all_positions: bool) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        mv_t = torch.tensor(mean_vec, dtype=dtype, device=device)
        hs_s = hh * head_dim
        hs_e = (hh + 1) * head_dim
        ko_hit = np.zeros(n, dtype=np.int8)
        ko_lat = np.zeros(n, dtype=np.float32)
        ko_stl = np.zeros(n, dtype=np.float32)
        c_idxs: list[int] = []
        c_tr: Any = None

        def _pre_ko(_mod, inp):
            x = inp[0].clone()
            if all_positions:
                x[:, :, hs_s:hs_e] = mv_t.view(1, 1, head_dim)
            else:
                bi_ar = torch.arange(len(c_idxs), device=x.device)
                x[bi_ar, c_tr, hs_s:hs_e] = mv_t.view(1, head_dim)
            return (x,)

        hk = model.model.layers[li].self_attn.o_proj.register_forward_pre_hook(_pre_ko)
        try:
            with torch.inference_mode():
                for s0 in range(0, n, args.batch_size):
                    c_idxs = order[s0 : s0 + args.batch_size]
                    bs = len(c_idxs)
                    max_l = max(len(tok_items[gi]["input_ids"]) for gi in c_idxs)
                    inp = torch.full((bs, max_l), pad_id, dtype=torch.long, device=device)
                    att = torch.zeros((bs, max_l), dtype=torch.long, device=device)
                    c_tr = torch.tensor([tok_items[gi]["t_read"] for gi in c_idxs], dtype=torch.long, device=device)
                    for bi, gi in enumerate(c_idxs):
                        ids = tok_items[gi]["input_ids"]
                        inp[bi, : len(ids)] = torch.tensor(ids, dtype=torch.long, device=device)
                        att[bi, : len(ids)] = 1
                    lg = model(input_ids=inp, attention_mask=att, use_cache=False).logits[torch.arange(bs, device=device), c_tr, :].float()
                    t1 = lg.argmax(dim=-1).cpu().numpy()
                    dlg = lg[:, digit_ids_t].cpu().numpy()
                    for bi, gi in enumerate(c_idxs):
                        it = tok_items[gi]
                        ko_hit[gi] = int(int(t1[bi]) == digit_id_list[it["ans_val"]])
                        ko_lat[gi] = float(dlg[bi, it["ans_val"]])
                        ko_stl[gi] = float(max(dlg[bi, sv] for sv in it["stale_vals"]))
                    del lg
        finally:
            hk.remove()
        return ko_hit, ko_lat, ko_stl

    p3_lat_s = set(LOCKED_P3_LATEST)
    p3_stl_s = set(LOCKED_P3_STALE)
    per_head: dict[str, Any] = {}
    summary_rows: list[dict[str, Any]] = []

    for hi_i, (li, hh) in enumerate(cu_mod.FIXED_22_SELECTOR_HEADS):
        hk_name = f"L{li}H{hh}"
        p3_cls = "LATEST" if (li, hh) in p3_lat_s else ("STALE" if (li, hh) in p3_stl_s else "OTHER")

        # (a) Mean-ablation knock-outs: answer-position (`t_read`) primary + all-position sensitivity
        mean_read = z_read[(li, hh)].mean(axis=0)
        mean_all = (z_alltok_sum[(li, hh)] / alltok_cnt).astype(np.float32)
        kh_r, kl_r, ks_r = _run_ko(li, hh, mean_read, all_positions=False)
        kh_a, kl_a, ks_a = _run_ko(li, hh, mean_all, all_positions=True)

        # (b) Direct effect: w = z_read @ W_O_h^T -> literal lm_head(norm(w)) AND exact final-RMS additive DLA
        with torch.inference_mode():
            wh = model.model.layers[li].self_attn.o_proj.weight[:, hh * head_dim : (hh + 1) * head_dim].float().to(device)
            zt = torch.tensor(z_read[(li, hh)], dtype=torch.float32, device=device)
            wt = torch.matmul(zt, wh.T)  # (n, d_model)
            w_rms = torch.sqrt(wt.pow(2).mean(dim=-1, keepdim=True) + norm_eps)
            w_norm_lit = (wt / w_rms) * norm_w
            dlg_lit = torch.matmul(w_norm_lit, lm_w_digits.T).cpu().numpy()  # (n, 10)
            frms_t = torch.tensor(final_rms, dtype=torch.float32, device=device).unsqueeze(-1)
            w_dla = (wt / frms_t) * norm_w
            dlg_dla = torch.matmul(w_dla, lm_w_digits.T).cpu().numpy()  # (n, 10)
            w_l2 = wt.norm(dim=-1).cpu().numpy()

        lit_lat = np.array([dlg_lit[i, ans_arr[i]] for i in range(n)], dtype=np.float64)
        lit_stl = np.array([max(dlg_lit[i, s] for s in stl_sets[i]) for i in range(n)], dtype=np.float64)
        lit_gap = lit_lat - lit_stl
        dla_lat = np.array([dlg_dla[i, ans_arr[i]] for i in range(n)], dtype=np.float64)
        dla_stl = np.array([max(dlg_dla[i, s] for s in stl_sets[i]) for i in range(n)], dtype=np.float64)
        dla_gap = dla_lat - dla_stl
        dla_mean_d = dlg_dla[:, 1:].mean(axis=-1).astype(np.float64)

        def _slice_stats(m: np.ndarray, soff: int) -> dict[str, Any]:
            kr_gap = (kl_r - ks_r).astype(np.float64)
            ka_gap = (kl_a - ks_a).astype(np.float64)
            bg = base_gap.astype(np.float64)
            # ko - as_is (change when knocked out) AND head_contrib = as_is - ko (positive => HELPER, negative => SUPPRESSOR)
            acc_ko_r = p3_mod.boot_ci_975(kh_r[m].astype(np.float64) - base_hit_v[m].astype(np.float64), seed=BOOT_SEED_HM + hi_i * 500 + soff + 1)
            gap_ko_r = p3_mod.boot_ci_975(kr_gap[m] - bg[m], seed=BOOT_SEED_HM + hi_i * 500 + soff + 2)
            gap_contrib_r = p3_mod.boot_ci_975(bg[m] - kr_gap[m], seed=BOOT_SEED_HM + hi_i * 500 + soff + 3)
            lat_contrib_r = p3_mod.boot_ci_975(base_lg_lat[m].astype(np.float64) - kl_r[m].astype(np.float64), seed=BOOT_SEED_HM + hi_i * 500 + soff + 4)
            stl_contrib_r = p3_mod.boot_ci_975(base_lg_stl[m].astype(np.float64) - ks_r[m].astype(np.float64), seed=BOOT_SEED_HM + hi_i * 500 + soff + 5)
            acc_ko_a = p3_mod.boot_ci_975(kh_a[m].astype(np.float64) - base_hit_v[m].astype(np.float64), seed=BOOT_SEED_HM + hi_i * 500 + soff + 6)
            gap_contrib_a = p3_mod.boot_ci_975(bg[m] - ka_gap[m], seed=BOOT_SEED_HM + hi_i * 500 + soff + 7)
            lit_g_b = p3_mod.boot_ci_975(lit_gap[m], seed=BOOT_SEED_HM + hi_i * 500 + soff + 8)
            dla_g_b = p3_mod.boot_ci_975(dla_gap[m], seed=BOOT_SEED_HM + hi_i * 500 + soff + 9)
            dla_l_b = p3_mod.boot_ci_975(dla_lat[m] - dla_mean_d[m], seed=BOOT_SEED_HM + hi_i * 500 + soff + 10)
            dla_s_b = p3_mod.boot_ci_975(dla_stl[m] - dla_mean_d[m], seed=BOOT_SEED_HM + hi_i * 500 + soff + 11)
            return {
                "n": int(m.sum()),
                "ko_tread_delta_acc": acc_ko_r,
                "ko_tread_delta_gap_ko_minus_asis": gap_ko_r,
                "head_contrib_tread_gap_asis_minus_ko": gap_contrib_r,
                "head_contrib_tread_latest_logit": lat_contrib_r,
                "head_contrib_tread_stale_logit": stl_contrib_r,
                "role_tread_ci95": classify_head_role(gap_contrib_r["ci95"]),
                "ko_allpos_delta_acc": acc_ko_a,
                "head_contrib_allpos_gap_asis_minus_ko": gap_contrib_a,
                "role_allpos_ci95": classify_head_role(gap_contrib_a["ci95"]),
                "direct_literal_norm_gap_lat_minus_stl": lit_g_b,
                "direct_literal_norm_latest_mean": round(float(lit_lat[m].mean()), 5),
                "direct_literal_norm_stale_mean": round(float(lit_stl[m].mean()), 5),
                "direct_dla_gap_lat_minus_stl": dla_g_b,
                "direct_dla_latest_centered": dla_l_b,
                "direct_dla_stale_centered": dla_s_b,
                "direct_role_dla_ci95": classify_head_role(dla_g_b["ci95"]),
                "indirect_gap_tread_minus_dla_mean": round(float(gap_contrib_r["mean"] - dla_g_b["mean"]), 5),
                "write_l2_norm_mean": round(float(w_l2[m].mean()), 4),
            }

        aim_nr = base_sm["fixed22_per_head_not_recent"][hk_name]
        aim_py = base_sm["fixed22_per_head_python_assign_not_recent"][hk_name]
        st_all = _slice_stats(np.ones(n, dtype=bool), 0)
        st_nr = _slice_stats(is_nr, 50)
        st_py = _slice_stats(py_nr, 100)
        st_pr = _slice_stats(pr_nr, 150)
        st_kv = _slice_stats(kv_nr, 200)

        per_head[hk_name] = {
            "layer": li,
            "head": hh,
            "kv_group": hh // 2,
            "part3_class": p3_cls,
            "as_is_aim_all_nr_200": aim_nr,
            "as_is_aim_py_nr_50": aim_py,
            "all_400": st_all,
            "not_recent_200": st_nr,
            "python_assign_not_recent_50": st_py,
            "prose_ledger_not_recent_50": st_pr,
            "kv_log_not_recent_50": st_kv,
        }
        summary_rows.append({
            "head": hk_name,
            "p3_cls": p3_cls,
            "aim_nr": aim_nr["aim_exact_pos"],
            "stl_nr": aim_nr["aim_stale_pos"],
            "p0_nr": aim_nr["p_tok0"],
            "role_all400": st_all["role_tread_ci95"],
            "role_nr200": st_nr["role_tread_ci95"],
            "role_py50": st_py["role_tread_ci95"],
            "role_allpos_nr200": st_nr["role_allpos_ci95"],
            "direct_role_nr200": st_nr["direct_role_dla_ci95"],
            "contrib_gap_all400": st_all["head_contrib_tread_gap_asis_minus_ko"]["mean"],
            "contrib_gap_nr200": st_nr["head_contrib_tread_gap_asis_minus_ko"]["mean"],
            "contrib_gap_py50": st_py["head_contrib_tread_gap_asis_minus_ko"]["mean"],
            "ko_dacc_all400": st_all["ko_tread_delta_acc"]["mean"],
            "ko_dacc_allpos_400": st_all["ko_allpos_delta_acc"]["mean"],
            "dla_gap_nr200": st_nr["direct_dla_gap_lat_minus_stl"]["mean"],
            "lit_gap_nr200": st_nr["direct_literal_norm_gap_lat_minus_stl"]["mean"],
            "indirect_gap_nr200": st_nr["indirect_gap_tread_minus_dla_mean"],
        })
        print(
            f"  [HM {hk_name:<7} {p3_cls:<6}] aim={aim_nr['aim_exact_pos']:.2f}/{aim_nr['aim_stale_pos']:.2f} p0={aim_nr['p_tok0']:.2f} | "
            f"nr200: tot={st_nr['head_contrib_tread_gap_asis_minus_ko']['mean']:+.3f}({st_nr['role_tread_ci95'][:4]}) "
            f"allpos={st_nr['head_contrib_allpos_gap_asis_minus_ko']['mean']:+.3f}({st_nr['role_allpos_ci95'][:4]}) "
            f"dla={st_nr['direct_dla_gap_lat_minus_stl']['mean']:+.3f}({st_nr['direct_role_dla_ci95'][:4]}) "
            f"lit={st_nr['direct_literal_norm_gap_lat_minus_stl']['mean']:+.2f} | "
            f"py50: tot={st_py['head_contrib_tread_gap_asis_minus_ko']['mean']:+.3f}({st_py['role_tread_ci95'][:4]}) | "
            f"ko_dacc400={st_all['ko_tread_delta_acc']['mean']:+.4f}/{st_all['ko_allpos_delta_acc']['mean']:+.4f}",
            flush=True,
        )

    pk_a = round(torch.cuda.max_memory_allocated(device) / (1024 ** 3), 4) if device.type == "cuda" else None
    pk_r = round(torch.cuda.max_memory_reserved(device) / (1024 ** 3), 4) if device.type == "cuda" else None

    report = {
        "status": "HEAD_FUNCTION_MAP_COMPLETE",
        "authority_ref": "Author's Reply (2026-12-05 ~23:10 PT) (paper agent), Point 4: HEAD FUNCTION MAP (descriptive)",
        "zero_text_stored": True,
        "script_sha256": script_sha,
        "runtime_env": {
            **env_meta,
            "batch_size": args.batch_size,
            "o_proj_additive_decomp_max_abs_diff": round(decomp_max_diff, 8),
            "peak_cuda_mem_allocated_gib": pk_a,
            "peak_cuda_mem_reserved_gib": pk_r,
            "total_elapsed_sec": round(time.time() - t0, 2),
        },
        "sign_convention": "ko_delta = knocked_out - as_is; head_contrib = as_is - knocked_out (positive => HELPER, negative => SUPPRESSOR on logit gap latest - stale; direct DLA positive => writes toward latest, negative => directly suppresses latest / boosts stale).",
        "datasets_disjoint_all_15": ds_info,
        "baseline_summary": {
            "seed": SEED_HEADMAP,
            "n": n,
            "all_400_vocab_top1": round(float(base_hit_v.mean()), 6),
            "not_recent_200_vocab_top1": round(float(base_hit_v[is_nr].mean()), 6),
            "py_nr_50_vocab_top1": round(float(base_hit_v[py_nr].mean()), 6),
            "prose_nr_50_vocab_top1": round(float(base_hit_v[pr_nr].mean()), 6),
            "mean_gap_all_400": round(float(base_gap.mean()), 5),
            "mean_gap_nr_200": round(float(base_gap[is_nr].mean()), 5),
            "mean_gap_py_nr_50": round(float(base_gap[py_nr].mean()), 5),
        },
        "compact_summary_table": summary_rows,
        "per_head_22": per_head,
    }
    sha = cu_mod.check_privacy_and_write(report, Path(args.out_json))
    print(f"[HEADMAP DONE] 22 heads mapped | peak={pk_a}/{pk_r} GiB | elapsed={time.time()-t0:.1f}s | sha={sha[:12]}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description="PART 4 REVERSED CONFIRMED & HEAD FUNCTION MAP")
    ap.add_argument("--mode", choices=("self_test", "part4", "headmap"), required=True)
    ap.add_argument("--device", type=str, default="cuda:0")
    ap.add_argument("--dtype", choices=("fp32", "bf16"), default="fp32")
    ap.add_argument("--cpu-threads", type=int, default=14)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--nll-batch-size", type=int, default=8)
    ap.add_argument("--cache-dir", type=str, default="")
    ap.add_argument("--wikitext2-json", type=str, default="")
    ap.add_argument("--vault-jsonl", type=str, default="")
    ap.add_argument("--part3-classes-json", type=str, default="")
    ap.add_argument("--out-json", type=str, default="")
    ap.add_argument("--local-files-only", action="store_true")
    args = ap.parse_args()
    if args.mode == "self_test":
        mode_self_test()
    elif args.mode == "part4":
        mode_part4(args)
    elif args.mode == "headmap":
        mode_headmap(args)


if __name__ == "__main__":
    main()
