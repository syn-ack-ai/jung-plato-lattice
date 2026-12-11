#!/usr/bin/env python3
"""AUTHOR'S NOTES 2026-12-08 07:10 PT & 07:34 PT: G3-CRUX-V3 Standalone CRUXEval-O Addendum (choice a: "<answer").

Mechanical change ONLY vs G3-CRUX-V2 (bdcfa74 and 50d826d left strictly untouched and asserted unchanged):
  - Same frozen zero-shot template T5_direct_0shot_repr_quotes (SHA 7f4aa04f...; NO wording search).
  - Assistant-turn prefill: "<answer>" appended right after apply_chat_template(..., add_generation_prompt=True,
    enable_thinking=False). Asserted to tokenize cleanly inside the assistant turn (zero BPE merge).
  - Per-row batched greedy decoding (max_new_tokens=512, do_sample=False, enable_thinking=False):
      * Each row stops at its own decoded continuation containing "</answer>" (string match, NOT single token id)
        or at EOS / end_of_turn (EOS_IDS = [1, 106]).
      * NEVER stops the batch when one row finishes; continues until EVERY row is done or hits 512.
      * Cuts each row at its own FIRST "</answer>" inclusive (or before EOS).
  - Extraction: prepend "<answer>" to each row's cut decoded continuation, then call the UNCHANGED
    V2 extractor v2_mod.extract_and_score_crux_v2 (ast.literal_eval ONLY; model output NEVER executed;
    zero raw text stored).
  - Provenance: chosen strictly from untouched-only V2 failure counts on indices 10..799 (95 tag omissions;
    670/679 = 98.7% parsed when <answer> emitted); no edited arm has been run on any CRUX protocol except
    bdcfa74's invalid one.
  - Arms & seeds (exact 07b987a):
      * untouched      (re-measured under V3; NEVER compare against V2's 38.4%!)
      * UNION6_BROAD   (3 seeds: 101, 102, 103; keeps PROVISIONAL_HELPED_NO_MATCHED_CTRL)
      * TESTC_KFAC     (3 seeds: 101, 102, 103; conditional CTRL_TESTC_KFAC 3 seeds)
      * S_HEAD_TOP3    (1 seed: 101)
  - Primary read: 790 non-calibration items (indices 10..799); companion 800 (0..799). Unparseable = wrong.
  - FORMAT_SHIFT flag: any edited arm whose 3-seed mean unparseable rate (single seed for S_HEAD_TOP3)
    differs from untouched by > 0.03 (> 3 pts); companion diff on items parseable in both reported for all
    arms and highlighted for any flagged arm.
  - Validity gate (hard stop, NO V4): if untouched unparseable > 10% (> 79/790) on 790, halt BEFORE any
    edited arm loads, report status = INVALID_V3, and go straight to Item J.
  - Disjoint bootstrap seed: SEED_CRUX_V3_BOOT = 20262731 (CTRL trigger 20263633, 20263634).
  - Blind referee predictions (07:10 PT, on primary 790):
      P1: untouched parseable >= 95% on the 790.
      P2: UNION6_BROAD 3-seed mean diff vs untouched in [+1, +5] pts ([+0.01, +0.05]).
      P3: TESTC_KFAC 3-seed mean diff vs untouched within +/-2 pts ([-0.02, +0.02]).
      P4: no edited arm is flagged FORMAT_SHIFT (3-seed mean rule; 1-seed for S_HEAD_TOP3).
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import platform
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import run_exploratory_gap_census_and_teacher_aim_cuda as gc_mod  # noqa: E402
import run_exploratory_gemma4_e2b_it_g1_find_cuda as g1_mod  # noqa: E402
import run_exploratory_gemma4_e2b_it_g2_step2_train_cuda as old_s2  # noqa: E402
import run_exploratory_gemma4_e2b_it_g3_coding_cuda as g3_mod  # noqa: E402
import run_exploratory_gemma4_e2b_it_g3_crux_v2_cuda as v2_mod  # noqa: E402
import run_exploratory_gemma4_e2b_repair_pilot_cuda as gp_mod  # noqa: E402

REV_E2B_IT = g1_mod.REV_E2B_IT
PAD_ID = int(g1_mod.PAD_ID)
EOS_IDS: tuple[int, ...] = tuple(int(x) for x in g1_mod.EOS_IDS)
ALL_TOUCHED_LAYERS: tuple[int, ...] = (15, 24, 27, 29)
SEEDS_3: tuple[int, int, int] = (101, 102, 103)

CALIB_COUNT = 10  # indices 0..9 (locked at 20cf6e4)
MAX_NEW_TOKENS = 512
GEN_BATCH_SIZE = 64
N_BOOT = 10000
VALIDITY_MAX_UNPARSE_RATE = 0.10  # > 10% unparseable on 790 -> INVALID_V3 (hard stop, no V4)
FORMAT_SHIFT_MAX_ABS_DIFF = 0.03  # > 3 pts abs diff vs untouched -> FORMAT_SHIFT

# Disjoint bootstrap seed locked by 07:10 PT Author's Note
SEED_CRUX_V3_BOOT = 20262731
SEED_CTRL_TRIG_790 = 20263633
SEED_CTRL_TRIG_800 = 20263634

EXPECTED_V2_TMPL_SHA = "7f4aa04f99737a9a03b475ae929e4b9aea2b8a620aeea1ea73c585ba95152119"
EXPECTED_V2_SCRIPT_SHA = "9be42d6977730df75b97872828635a0263c6d83c9cf33f382c83d1f2f95d50f8"
EXPECTED_V2_REPORT_SHA = "38f48218b0b6902c2ee28f602f4d2a37e572a8fe162dd0d7ce260ab8ad72b865"
EXPECTED_G3_BDC_SHA = v2_mod.EXPECTED_G3_BDC_SHA
EXPECTED_UNION6_BROAD_REP_SHA = v2_mod.EXPECTED_UNION6_BROAD_REP_SHA
EXPECTED_TESTC_REP_SHA = v2_mod.EXPECTED_TESTC_REP_SHA
EXPECTED_SHEAD_ARM_REP_SHA = v2_mod.EXPECTED_SHEAD_ARM_REP_SHA

TMPL_BASE_NAME = v2_mod.TMPL_CRUX_V2_NAME
TMPL_BASE = v2_mod.TMPL_CRUX_V2
TMPL_BASE_SHA256 = v2_mod.TMPL_CRUX_V2_SHA256
assert TMPL_BASE_SHA256 == EXPECTED_V2_TMPL_SHA, f"V2 template changed: {TMPL_BASE_SHA256}"

PREFILL_STR = "<answer"  # 07:34 PT choice (a): [236820, 14433], avoids Gemma-4 BPE split on ">"
STOP_STR = "</answer>"
PREFILL_TEMPLATE_SPEC = json.dumps(
    {
        "assistant_prefill": PREFILL_STR,
        "base_template_name": TMPL_BASE_NAME,
        "base_template_sha256": TMPL_BASE_SHA256,
        "enable_thinking": False,
        "stop_string": STOP_STR,
    },
    sort_keys=True,
)
PREFILL_TEMPLATE_SHA256 = hashlib.sha256(PREFILL_TEMPLATE_SPEC.encode("utf-8")).hexdigest()


def default_v4_dir() -> Path:
    return SCRIPT_DIR.parent / "v4_reasoning_unlock"


def default_report_path() -> Path:
    return default_v4_dir() / "exploratory_gemma4_e2b_it_g3_crux_v3_report.json"


def default_out_dir() -> Path:
    return Path.home() / "systemone/saved_livesync_ckpts/gemma4_e2b_it_g3_crux_v3"


def assert_upstream_untouched() -> None:
    v4 = default_v4_dir()
    assert old_s2.sha256_file(SCRIPT_DIR / "run_exploratory_gemma4_e2b_it_g3_crux_v2_cuda.py") == EXPECTED_V2_SCRIPT_SHA
    assert old_s2.sha256_file(v4 / "exploratory_gemma4_e2b_it_g3_coding_report.json") == EXPECTED_G3_BDC_SHA
    assert old_s2.sha256_file(v4 / "exploratory_gemma4_e2b_it_g3_crux_v2_report.json") == EXPECTED_V2_REPORT_SHA
    assert old_s2.sha256_file(v4 / "exploratory_gemma4_e2b_it_union6_broad_report.json") == EXPECTED_UNION6_BROAD_REP_SHA
    assert old_s2.sha256_file(v4 / "exploratory_gemma4_e2b_it_testc_kfac_report.json") == EXPECTED_TESTC_REP_SHA
    assert old_s2.sha256_file(v4 / "exploratory_gemma4_e2b_it_shead_arm_report.json") == EXPECTED_SHEAD_ARM_REP_SHA


def assert_q_row_only_delta(dp: Path) -> list[tuple[int, int]]:
    import torch

    ck = torch.load(dp, map_location="cpu", weights_only=True)
    for k in ck.keys():
        kl = str(k).lower()
        assert "o_proj" not in kl and "delta_o" not in kl, f"Unexpected o_proj key {k!r} in {dp.name}"
    if "deltas" in ck and isinstance(ck["deltas"], dict):
        for dk in ck["deltas"].keys():
            assert "o_proj" not in str(dk).lower(), f"Unexpected o_proj delta {dk!r} in {dp.name}"
    return [(int(h[0]), int(h[1])) for h in ck["heads"]]


def build_prefill_prompts(
    gtok: Any, rows: list[dict[str, Any]]
) -> tuple[list[list[int]], list[int], str]:
    """Encode frozen V2 template + assistant-turn prefill '<answer>' and assert zero BPE merge."""
    prefill_ids = gtok.encode(PREFILL_STR, add_special_tokens=False)
    assert len(prefill_ids) >= 1, "Empty prefill tokenization"
    prompt_ids: list[list[int]] = []
    for i, r in enumerate(rows):
        base_txt = gtok.apply_chat_template(
            [{"role": "user", "content": TMPL_BASE.format(code=r["code"], input=r["input"])}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        full_txt = base_txt + PREFILL_STR
        b_ids = gtok.encode(base_txt, add_special_tokens=False)
        f_ids = gtok.encode(full_txt, add_special_tokens=False)
        assert f_ids == b_ids + prefill_ids, (
            f"Prefill BPE merge at row {i}: tail_base={b_ids[-4:]} prefill={prefill_ids} tail_full={f_ids[-7:]}"
        )
        assert f_ids[0] == gtok.bos_token_id, f"Missing <bos> at row {i}"
        prompt_ids.append(f_ids)
    pids_sha = hashlib.sha256(json.dumps(prompt_ids).encode("utf-8")).hexdigest()
    return prompt_ids, prefill_ids, pids_sha


def slice_row_continuation(
    gen_row_ids: list[int],
    gtok: Any,
    eos_set: set[int] | frozenset[int] = frozenset(EOS_IDS),
    stop_str: str = STOP_STR,
) -> tuple[str, int, int, str]:
    """Cut one row's generated token sequence at its own first EOS or first stop_str inclusive.

    Uses decoded string matching (NOT a single token id). Returns:
      (cut_continuation_str, tok_len, is_truncated_0_or_1, stop_reason)
    """
    toks: list[int] = []
    hit_eos = False
    for t in gen_row_ids:
        ti = int(t)
        if ti in eos_set:
            hit_eos = True
            break
        toks.append(ti)
        dec = gtok.decode(toks, skip_special_tokens=True)
        pos = dec.find(stop_str)
        if pos >= 0:
            return dec[: pos + len(stop_str)], len(toks), 0, "stop_str"
    dec = gtok.decode(toks, skip_special_tokens=True)
    if hit_eos:
        return dec, len(toks), 0, "eos"
    return dec, len(toks), 1, "max_new_tokens"


def extract_and_score_crux_v3(cut_continuation: str, gold_str: str) -> tuple[bool, str, str]:
    """Prepend '<answer' to cut continuation, then call UNCHANGED V2 extractor (ast.literal_eval only)."""
    return v2_mod.extract_and_score_crux_v2(PREFILL_STR + cut_continuation, gold_str)


def make_per_row_stop_criteria(
    batch_size: int,
    prompt_len: int,
    gtok: Any,
    eos_set: set[int] | frozenset[int] = frozenset(EOS_IDS),
    stop_str: str = STOP_STR,
) -> Any:
    """Create a per-row transformers.StoppingCriteria returning a (batch_size,) BoolTensor.

    NEVER stops the whole batch when a single row finishes: each entry is True iff that row
    has emitted an EOS/end_of_turn token OR its decoded continuation contains stop_str.
    """
    import torch
    from transformers import StoppingCriteria

    class _PerRowStopStringCriteria(StoppingCriteria):
        def __init__(self) -> None:
            self.done: list[bool] = [False] * batch_size
            self.stop_step: list[int] = [0] * batch_size
            self.stop_reason: list[str] = ["max_new_tokens"] * batch_size

        def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor, **kwargs: Any) -> torch.BoolTensor:
            cur_len = int(input_ids.shape[1]) - prompt_len
            if cur_len > 0:
                for j in range(batch_size):
                    if self.done[j]:
                        continue
                    last_tok = int(input_ids[j, -1].item())
                    if last_tok in eos_set:
                        self.done[j] = True
                        self.stop_step[j] = cur_len - 1
                        self.stop_reason[j] = "eos"
                        continue
                    toks = input_ids[j, prompt_len:].tolist()
                    dec = gtok.decode(toks, skip_special_tokens=True)
                    if stop_str in dec:
                        self.done[j] = True
                        self.stop_step[j] = cur_len
                        self.stop_reason[j] = "stop_str"
            return torch.tensor(self.done, dtype=torch.bool, device=input_ids.device)

    return _PerRowStopStringCriteria()


def batch_greedy_prefill_per_row_stop(
    model: Any,
    gtok: Any,
    prompt_ids: list[list[int]],
    max_new_tokens: int,
    batch_size: int,
    dev: Any,
    tag: str,
) -> tuple[list[str], np.ndarray, np.ndarray, list[str], str]:
    """Length-sorted left-padded greedy decoding with strict per-row '</answer>' or EOS stopping."""
    import torch
    from transformers import StoppingCriteriaList

    t0 = time.time()
    n = len(prompt_ids)
    order = sorted(range(n), key=lambda i: len(prompt_ids[i]))
    continuations: list[str] = [""] * n
    tok_lens = np.zeros(n, dtype=np.int32)
    is_trunc = np.zeros(n, dtype=np.int8)
    stop_reasons: list[str] = [""] * n
    eos_list = list(EOS_IDS)
    eos_set = frozenset(EOS_IDS)

    with torch.inference_mode():
        for st in range(0, n, batch_size):
            b_idx = order[st : st + batch_size]
            sub = [prompt_ids[i] for i in b_idx]
            mb = len(sub)
            ml = max(len(s) for s in sub)
            inp = torch.full((mb, ml), PAD_ID, dtype=torch.long, device=dev)
            att = torch.zeros((mb, ml), dtype=torch.long, device=dev)
            for j, seq in enumerate(sub):
                L = len(seq)
                inp[j, ml - L :] = torch.tensor(seq, dtype=torch.long, device=dev)
                att[j, ml - L :] = 1

            crit = make_per_row_stop_criteria(mb, ml, gtok, eos_set=eos_set, stop_str=STOP_STR)
            out = model.generate(
                input_ids=inp,
                attention_mask=att,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                temperature=None,
                top_p=None,
                top_k=None,
                eos_token_id=eos_list,
                pad_token_id=PAD_ID,
                stopping_criteria=StoppingCriteriaList([crit]),
                use_cache=True,
            )
            gen = out[:, ml:].cpu().tolist()
            gen_steps = int(out.shape[1]) - ml
            for j, oi in enumerate(b_idx):
                cut_cont, tlen, tr, sr = slice_row_continuation(gen[j], gtok, eos_set=eos_set, stop_str=STOP_STR)
                # Guard: batch MUST NEVER stop early while any row is unfinished!
                if sr == "max_new_tokens":
                    assert gen_steps == max_new_tokens, (
                        f"Batch stopped early at {gen_steps} < {max_new_tokens} while row {oi} unfinished!"
                    )
                else:
                    assert crit.done[j] and crit.stop_reason[j] == sr and crit.stop_step[j] == tlen, (
                        f"Per-row stop mismatch on row {oi}: crit=({crit.done[j]},{crit.stop_reason[j]},{crit.stop_step[j]}) "
                        f"vs slice=({sr},{tlen})"
                    )
                continuations[oi] = cut_cont
                tok_lens[oi] = tlen
                is_trunc[oi] = tr
                stop_reasons[oi] = sr
            del inp, att, out, crit

    h = hashlib.sha256()
    for c in continuations:
        h.update((PREFILL_STR + c).encode("utf-8", errors="replace") + b"\x00")
    sr_counts: dict[str, int] = {}
    for x in stop_reasons:
        sr_counts[x] = sr_counts.get(x, 0) + 1
    print(
        f"    [GEN-V3 {tag}] n={n} max_new={max_new_tokens} tok_mean={tok_lens.mean():.1f} "
        f"med={np.median(tok_lens):.0f} max={tok_lens.max()} trunc={int(is_trunc.sum())}/{n} "
        f"stops={sr_counts} in {time.time() - t0:.1f}s",
        flush=True,
    )
    return continuations, tok_lens, is_trunc, stop_reasons, h.hexdigest()


def summarize_subset_meta_v3(
    ok_arr: np.ndarray,
    parse_arr: np.ndarray,
    trunc_arr: np.ndarray,
    tok_lens: np.ndarray,
    fc_list: list[str],
    ps_list: list[str],
    sr_list: list[str],
    sl: slice,
    not_gt_arr: np.ndarray | None = None,
) -> dict[str, Any]:
    d = v2_mod.summarize_subset_meta(ok_arr, parse_arr, trunc_arr, tok_lens, fc_list, ps_list, sl)
    sc: dict[str, int] = {}
    for x in sr_list[sl]:
        sc[x] = sc.get(x, 0) + 1
    d["stop_reasons"] = sc
    if not_gt_arr is not None:
        ng = not_gt_arr[sl]
        d["n_not_starting_with_gt"] = int(ng.sum())
        d["frac_not_starting_with_gt"] = round(float(ng.mean()), 5)
    return d


def compute_format_shift_arm(
    unt_parse: np.ndarray,
    arm_parse_by_seed: dict[int, np.ndarray],
    arm_trunc_by_seed: dict[int, np.ndarray],
    threshold: float = FORMAT_SHIFT_MAX_ABS_DIFF,
) -> dict[str, Any]:
    """Check 07:10 PT FORMAT_SHIFT rule: |arm mean unparseable rate - unt unparseable rate| > 0.03."""
    unt_unp = float(1.0 - unt_parse.mean())
    per_seed: dict[str, Any] = {}
    unp_vals: list[float] = []
    tr_vals: list[float] = []
    for s in sorted(arm_parse_by_seed.keys()):
        pa = arm_parse_by_seed[s]
        tr = arm_trunc_by_seed[s]
        u = float(1.0 - pa.mean())
        t = float(tr.mean())
        unp_vals.append(u)
        tr_vals.append(t)
        per_seed[f"s{s}"] = {
            "n_unparseable": int((pa == 0).sum()),
            "unparseable_rate": round(u, 5),
            "diff_unparseable_vs_unt": round(u - unt_unp, 5),
            "n_truncated": int(tr.sum()),
            "truncated_rate": round(t, 5),
        }
    mean_unp = float(np.mean(unp_vals))
    mean_tr = float(np.mean(tr_vals))
    diff_unp = mean_unp - unt_unp
    flagged = bool(round(abs(diff_unp), 10) > threshold)
    return {
        "n_seeds": len(unp_vals),
        "untouched_unparseable_rate": round(unt_unp, 5),
        "arm_mean_unparseable_rate": round(mean_unp, 5),
        "diff_mean_unparseable_vs_unt": round(diff_unp, 5),
        "abs_diff_mean_unparseable_vs_unt": round(abs(diff_unp), 5),
        "arm_mean_truncated_rate": round(mean_tr, 5),
        "threshold_abs_diff": threshold,
        "flag_FORMAT_SHIFT": flagged,
        "per_seed": per_seed,
    }


def compute_parseable_in_both(
    unt_ok: np.ndarray,
    unt_parse: np.ndarray,
    arm_ok_by_seed: dict[int, np.ndarray],
    arm_parse_by_seed: dict[int, np.ndarray],
    brng: np.random.Generator,
    n_boot: int = N_BOOT,
) -> dict[str, Any]:
    """Paired accuracy diff on items parseable in BOTH untouched and edited arm (per-seed & intersection)."""
    per_seed: dict[str, Any] = {}
    all_mask = (unt_parse == 1).copy()
    diffs_ps: list[float] = []
    for s in sorted(arm_ok_by_seed.keys()):
        m = (unt_parse == 1) & (arm_parse_by_seed[s] == 1)
        all_mask &= (arm_parse_by_seed[s] == 1)
        nb = int(m.sum())
        if nb > 0:
            bu = unt_ok[m].astype(np.float64)
            be = arm_ok_by_seed[s][m].astype(np.float64)
            dv = be - bu
            ix = brng.integers(0, nb, size=(n_boot, nb))
            bm = dv[ix].mean(axis=1)
            lo, hi = float(np.percentile(bm, 2.5)), float(np.percentile(bm, 97.5))
            d_val = float(dv.mean())
            diffs_ps.append(d_val)
            per_seed[f"s{s}"] = {
                "n_both_parseable": nb,
                "unt_acc": round(float(bu.mean()), 5),
                "edit_acc": round(float(be.mean()), 5),
                "diff": round(d_val, 5),
                "ci95_lo": round(lo, 5),
                "ci95_hi": round(hi, 5),
                "excludes_zero": bool(lo > 0.0 or hi < 0.0),
            }
        else:
            per_seed[f"s{s}"] = {"n_both_parseable": 0}
    n_all = int(all_mask.sum())
    common_all: dict[str, Any] = {"n_common_all_seeds_and_unt": n_all}
    if n_all > 0:
        bu_a = unt_ok[all_mask].astype(np.float64)
        be_a = np.mean([arm_ok_by_seed[s][all_mask].astype(np.float64) for s in sorted(arm_ok_by_seed.keys())], axis=0)
        dv_a = be_a - bu_a
        ix = brng.integers(0, n_all, size=(n_boot, n_all))
        bm = dv_a[ix].mean(axis=1)
        lo, hi = float(np.percentile(bm, 2.5)), float(np.percentile(bm, 97.5))
        common_all.update(
            {
                "unt_acc": round(float(bu_a.mean()), 5),
                "edit_mean_acc": round(float(be_a.mean()), 5),
                "diff": round(float(dv_a.mean()), 5),
                "ci95_lo": round(lo, 5),
                "ci95_hi": round(hi, 5),
                "excludes_zero": bool(lo > 0.0 or hi < 0.0),
            }
        )
    return {
        "mean_of_per_seed_both_parseable_diffs": round(float(np.mean(diffs_ps)), 5) if diffs_ps else None,
        "common_all_seeds_and_unt": common_all,
        "per_seed": per_seed,
    }


def score_referee_0710pt(
    unt_parseable_rate_790: float,
    ub_diff_790: float | None,
    tc_diff_790: float | None,
    flagged_edited_arms: list[str] | None,
    is_valid: bool,
) -> dict[str, Any]:
    """Exact blind 07:10 PT referee predictions P1-P4 (scored on primary 790)."""
    p1_ok = bool(round(float(unt_parseable_rate_790), 8) >= 0.95)
    if not is_valid or ub_diff_790 is None or tc_diff_790 is None or flagged_edited_arms is None:
        return {
            "status": "INVALID_V3_P2_P3_P4_UNSCOREABLE",
            "authority": "AUTHOR'S NOTE 2026-12-08 07:10 PT (replaces 07:08 draft; hard stop, NO V4)",
            "subset": "non_calibration_790 (indices 10..799)",
            "n_matched": int(p1_ok),
            "n_scored": 1,
            "n_total": 4,
            "checks": {
                "P1_untouched_parseable_ge_0p95": {
                    "match": p1_ok,
                    "observed": round(float(unt_parseable_rate_790), 5),
                    "threshold": 0.95,
                },
                "P2_union6_broad_diff_in_p1_to_p5_pts": {
                    "match": None, "status": "UNSCOREABLE_INVALID_V3", "band": [0.01, 0.05]
                },
                "P3_testc_kfac_diff_within_pm2_pts": {
                    "match": None, "status": "UNSCOREABLE_INVALID_V3", "band": [-0.02, 0.02]
                },
                "P4_no_edited_arm_FORMAT_SHIFT": {
                    "match": None, "status": "UNSCOREABLE_INVALID_V3", "threshold_abs_diff": FORMAT_SHIFT_MAX_ABS_DIFF
                },
            },
        }
    du = round(float(ub_diff_790), 8)
    dt = round(float(tc_diff_790), 8)
    p2_ok = bool(0.01 <= du <= 0.05)
    p3_ok = bool(-0.02 <= dt <= 0.02)
    p4_ok = bool(len(flagged_edited_arms) == 0)
    nh = int(p1_ok) + int(p2_ok) + int(p3_ok) + int(p4_ok)
    return {
        "status": "BLIND_BEFORE_PREREG_AND_RUN",
        "authority": "AUTHOR'S NOTE 2026-12-08 07:10 PT (replaces 07:08 draft)",
        "subset": "non_calibration_790 (indices 10..799)",
        "n_matched": nh,
        "n_scored": 4,
        "n_total": 4,
        "overall_match": bool(nh == 4),
        "checks": {
            "P1_untouched_parseable_ge_0p95": {
                "match": p1_ok, "observed": round(float(unt_parseable_rate_790), 5), "threshold": 0.95
            },
            "P2_union6_broad_diff_in_p1_to_p5_pts": {
                "match": p2_ok, "observed_diff": round(float(ub_diff_790), 5), "band": [0.01, 0.05]
            },
            "P3_testc_kfac_diff_within_pm2_pts": {
                "match": p3_ok, "observed_diff": round(float(tc_diff_790), 5), "band": [-0.02, 0.02]
            },
            "P4_no_edited_arm_FORMAT_SHIFT": {
                "match": p4_ok,
                "flagged_arms": list(flagged_edited_arms),
                "threshold_abs_diff": FORMAT_SHIFT_MAX_ABS_DIFF,
            },
        },
    }


def _test_mixed_length_batch_stopping() -> None:
    """Explicit mixed-length 4-row batch self-test verifying per-row stopping NEVER truncates longer rows."""
    import torch
    from transformers import StoppingCriteriaList

    vocab = {
        0: "",           # PAD
        1: "",           # EOS
        106: "",         # end_of_turn
        10: "4",
        11: "2",
        12: "</",
        13: "answer",
        14: ">",
        15: "'hello",
        16: "_world'",
        17: "> trailing </answer>",
        18: "x",
        19: " [1, 2, 3]",
    }

    class _MockTok:
        def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
            return "".join(vocab[int(t)] for t in ids if (not skip_special_tokens or int(t) not in (0, 1, 106)))

    mtok = _MockTok()
    # 4 rows finishing at DIFFERENT steps (max_steps = 8):
    #   Row 0: '4', '2', '</', 'answer', '>'  -> stop_str at step 5 (short!)
    #   Row 1: "'hello", '_world'', 'x', 'x', '</', 'answer', '> trailing </answer>' -> stop_str at step 7 (cut at 1st </answer>!)
    #   Row 2: ' [1, 2, 3]', end_of_turn (106) -> eos at step 2 (tok_len=1)
    #   Row 3: 'x' * 8 -> max_new_tokens at step 8 (truncated=1)
    planned = [
        [10, 11, 12, 13, 14, 18, 18, 18],
        [15, 16, 18, 18, 12, 13, 17, 18],
        [19, 106, 18, 18, 18, 18, 18, 18],
        [18, 18, 18, 18, 18, 18, 18, 18],
    ]
    mb, ml, max_steps = 4, 3, 8
    seqs = torch.full((mb, ml), 99, dtype=torch.long)
    unfinished = torch.ones(mb, dtype=torch.bool)
    crit = make_per_row_stop_criteria(mb, ml, mtok, eos_set=frozenset(EOS_IDS), stop_str=STOP_STR)
    scl = StoppingCriteriaList([crit])

    # Run greedy-style per-row loop mirroring transformers.GenerationMixin._sample
    steps_run = 0
    for step in range(max_steps):
        nxt = torch.tensor(
            [planned[j][step] if unfinished[j] else 0 for j in range(mb)],
            dtype=torch.long,
        ).unsqueeze(1)
        seqs = torch.cat([seqs, nxt], dim=1)
        steps_run += 1
        is_done = scl(seqs, torch.zeros((mb, 20)))
        assert is_done.shape == (mb,) and is_done.dtype == torch.bool
        # Row 2 stops at step 2; batch MUST NOT stop!
        if step == 1:
            assert is_done.tolist() == [False, False, True, False]
        # Row 0 stops at step 5; rows 1 & 3 MUST keep going!
        if step == 4:
            assert is_done.tolist() == [True, False, True, False]
        # Row 1 stops at step 7; row 3 MUST keep going to step 8!
        if step == 6:
            assert is_done.tolist() == [True, True, True, False]
        unfinished = unfinished & ~is_done
        if not bool(unfinished.any()):
            break
    assert steps_run == 8, f"Stopped early at {steps_run}"

    gen = seqs[:, ml:].tolist()
    r0 = slice_row_continuation(gen[0], mtok)
    r1 = slice_row_continuation(gen[1], mtok)
    r2 = slice_row_continuation(gen[2], mtok)
    r3 = slice_row_continuation(gen[3], mtok)
    assert r0 == ("42</answer>", 5, 0, "stop_str"), r0
    assert r1 == ("'hello_world'xx</answer>", 7, 0, "stop_str"), r1
    assert r2 == (" [1, 2, 3]", 1, 0, "eos"), r2
    assert r3 == ("xxxxxxxx", 8, 1, "max_new_tokens"), r3

    # Verify early batch exit ONLY when ALL rows finish before max_steps (drop row 3)
    seqs3 = torch.full((3, ml), 99, dtype=torch.long)
    unf3 = torch.ones(3, dtype=torch.bool)
    c3 = make_per_row_stop_criteria(3, ml, mtok, eos_set=frozenset(EOS_IDS), stop_str=STOP_STR)
    scl3 = StoppingCriteriaList([c3])
    sr3 = 0
    for step in range(max_steps):
        nxt = torch.tensor([planned[j][step] if unf3[j] else 0 for j in range(3)], dtype=torch.long).unsqueeze(1)
        seqs3 = torch.cat([seqs3, nxt], dim=1)
        sr3 += 1
        unf3 = unf3 & ~scl3(seqs3, torch.zeros((3, 20)))
        if not bool(unf3.any()):
            break
    assert sr3 == 7, f"Expected all-done at step 7 (longest finished row), got {sr3}"

    # Verify unchanged V2 extractor after prepending '<answer' (model emits '>' or merged '>', ">'", '>{', etc.)
    assert extract_and_score_crux_v3(">" + r0[0], "42") == (True, "ok", "tag")
    assert extract_and_score_crux_v3(">" + r2[0], "[1, 2, 3]") == (True, "ok", "tag_open")
    assert extract_and_score_crux_v3("></answer>", "0") == (False, "unparseable", "tag_unparseable")
    assert extract_and_score_crux_v3(">''</answer>", "''") == (True, "ok", "tag")
    assert extract_and_score_crux_v3(">1</answer>", "True") == (False, "wrong_value", "tag")
    assert extract_and_score_crux_v3(">(1, 2)</answer>", "[1, 2]") == (False, "wrong_value", "tag")
    assert extract_and_score_crux_v3("oops no gt", "0") == (False, "unparseable", "unparseable")
    ng_test = np.array([0, 1, 0, 0], dtype=np.int8)
    ms_t = summarize_subset_meta_v3(
        np.array([1,0,1,0], dtype=np.int8), np.array([1,0,1,1], dtype=np.int8),
        np.zeros(4, dtype=np.int8), np.array([4,5,6,7]), ["ok","unparseable","ok","wrong_value"],
        ["tag","unparseable","tag","tag"], ["stop_str","eos","stop_str","stop_str"], slice(0,4), ng_test,
    )
    assert ms_t["n_not_starting_with_gt"] == 1 and ms_t["frac_not_starting_with_gt"] == 0.25


def mode_self_test() -> None:
    from transformers import AutoTokenizer

    # 1. Seed disjointness (strictly disjoint from all prior seeds incl. V2 20262730 & J/K/L >= 20262750)
    used = set(range(20262641, 20262731)) | set(range(20263600, 20263633))
    assert {SEED_CRUX_V3_BOOT, SEED_CTRL_TRIG_790, SEED_CTRL_TRIG_800}.isdisjoint(used)

    # 2. Mixed-length per-row batched stopping & first '</answer>' cut self-test
    _test_mixed_length_batch_stopping()

    # 3. Validity gate boundaries (79/790 == 0.10 valid; 80/790 > 0.10 INVALID_V3)
    assert v2_mod.is_valid_untouched_790(79, 790) is True
    assert v2_mod.is_valid_untouched_790(80, 790) is False

    # 4. FORMAT_SHIFT & P1-P4 referee scorer unit checks
    u_pa = np.array([1] * 95 + [0] * 5, dtype=np.int8)  # 0.05 unparseable
    a_ok = np.array([1] * 92 + [0] * 8, dtype=np.int8)  # 0.08 -> diff exactly 0.03 -> NOT flagged (> 0.03)
    a_hi = np.array([1] * 91 + [0] * 9, dtype=np.int8)  # 0.09 -> diff 0.04 > 0.03 -> FLAGGED
    a_lo = np.array([1] * 99 + [0] * 1, dtype=np.int8)  # 0.01 -> diff -0.04 -> FLAGGED (two-sided!)
    z_tr = np.zeros(100, dtype=np.int8)
    assert compute_format_shift_arm(u_pa, {101: a_ok, 102: a_ok, 103: a_ok}, {101: z_tr, 102: z_tr, 103: z_tr})["flag_FORMAT_SHIFT"] is False
    assert compute_format_shift_arm(u_pa, {101: a_hi, 102: a_hi, 103: a_hi}, {101: z_tr, 102: z_tr, 103: z_tr})["flag_FORMAT_SHIFT"] is True
    assert compute_format_shift_arm(u_pa, {101: a_lo}, {101: z_tr})["flag_FORMAT_SHIFT"] is True
    r_all = score_referee_0710pt(0.95, 0.01, -0.02, [], True)
    assert r_all["overall_match"] is True and r_all["n_matched"] == 4
    r_miss = score_referee_0710pt(0.94, 0.06, 0.0, ["UNION6_BROAD"], True)
    assert r_miss["n_matched"] == 1 and r_miss["overall_match"] is False
    r_inv = score_referee_0710pt(0.89, None, None, None, False)
    assert r_inv["status"] == "INVALID_V3_P2_P3_P4_UNSCOREABLE" and r_inv["n_scored"] == 1 and r_inv["n_matched"] == 0

    # 5. Live tokenizer clean-prefill assertion across ALL 800 CRUXEval-O prompts + 800/800 canonical check
    rows, _ = v2_mod.load_cruxeval_rows()
    snap_it = Path.home() / ".cache/huggingface/hub/models--google--gemma-4-E2B-it/snapshots" / REV_E2B_IT
    gtok = AutoTokenizer.from_pretrained(str(snap_it), local_files_only=True)
    pids, pref_ids, pids_sha = build_prefill_prompts(gtok, rows)
    assert len(pids) == 800
    n_ok = sum(1 for r in rows if extract_and_score_crux_v3(f">{r['output']}</answer>", r["output"]) == (True, "ok", "tag"))
    assert n_ok == 800, n_ok

    # 6. Upstream reports (incl. bdcfa74 AND 50d826d!) untouched + all 10 checkpoints Q-row-only
    assert_upstream_untouched()
    dm = v2_mod.resolve_delta_map()
    assert len(dm) == 10
    for dp in dm.values():
        assert dp.is_file(), dp
        assert_q_row_only_delta(dp)

    print(
        f"SELF_TEST_OK: mixed-len batch PASS | 800/800 clean prefill {pref_ids} (no BPE merge) | "
        f"canonical={n_ok}/800 | base_tmpl={TMPL_BASE_SHA256[:12]} prefill_tmpl={PREFILL_TEMPLATE_SHA256[:12]} | "
        f"pids_sha={pids_sha[:12]} | bdcfa74 & 50d826d untouched | 10 Q-row-only ckpts ok."
    )


def mode_calib10() -> None:
    """Pre-commit untouched-only sanity check on calib_10 (indices 0..9). Zero edited arms loaded."""
    import torch
    from transformers import AutoTokenizer

    assert platform.system() == "Linux"
    assert torch.cuda.is_available()
    assert_upstream_untouched()
    rows, ds_sha = v2_mod.load_cruxeval_rows()
    c_rows = rows[:CALIB_COUNT]

    snap_it = Path.home() / ".cache/huggingface/hub/models--google--gemma-4-E2B-it/snapshots" / REV_E2B_IT
    gtok = AutoTokenizer.from_pretrained(str(snap_it), local_files_only=True)
    c_pids, pref_ids, c_sha = build_prefill_prompts(gtok, c_rows)
    print(f"[CALIB10] Prefill '{PREFILL_STR}' ids={pref_ids} decoded={[gtok.decode([t]) for t in pref_ids]} exact_concat=10/10")

    model, lm, _layers, _norm, lm_head, softcap = gc_mod.load_base_model(snap_it, "gemma4")
    for p in model.parameters():
        p.requires_grad_(False)
    model.eval()
    gp_mod.set_gemma_attn_impl(model, "sdpa")
    dev = lm_head.weight.device
    assert abs(float(softcap) - 30.0) < 1e-6

    # Batched (all 10 rows at once -> live mixed-length batch test on real model!)
    conts, tlens, trarr, srs, rsha = batch_greedy_prefill_per_row_stop(
        model, gtok, c_pids, MAX_NEW_TOKENS, batch_size=10, dev=dev, tag="calib10_untouched"
    )
    # Cross-check row 0 & longest row with batch_size=1 to confirm zero cross-row interference!
    longest_i = int(np.argmax(tlens))
    shortest_i = int(np.argmin(tlens))
    for ci in sorted({shortest_i, longest_i}):
        c1, tl1, tr1, sr1, _ = batch_greedy_prefill_per_row_stop(
            model, gtok, [c_pids[ci]], MAX_NEW_TOKENS, batch_size=1, dev=dev, tag=f"bs1_row{ci}"
        )
        print(f"  [BS1 XCHK row={ci}] batch_len={int(tlens[ci])} ({srs[ci]}) vs bs1_len={int(tl1[0])} ({sr1[0]}) exact_str={conts[ci] == c1[0]}")

    del lm_head, _norm, _layers, lm, model
    gc.collect(); torch.cuda.empty_cache(); torch.cuda.synchronize()
    resid_mb = round(torch.cuda.memory_allocated() / (1024.0 * 1024.0), 2)
    assert resid_mb < 128.0, f"Residual VRAM {resid_mb} MB >= 128 MB"

    ok_a = np.zeros(CALIB_COUNT, dtype=np.int8)
    pa_a = np.zeros(CALIB_COUNT, dtype=np.int8)
    fcs: list[str] = []; pss: list[str] = []
    for i, (r, cc) in enumerate(zip(c_rows, conts)):
        good, fc_, ps_ = extract_and_score_crux_v3(cc, r["output"])
        ok_a[i] = 1 if good else 0
        pa_a[i] = 0 if fc_ == "unparseable" else 1
        fcs.append(fc_); pss.append(ps_)
    del conts  # ZERO raw text stored!
    m = summarize_subset_meta_v3(ok_a, pa_a, trarr, tlens, fcs, pss, srs, slice(0, CALIB_COUNT))
    print(f"[CALIB10 SUMMARY] {json.dumps(m, sort_keys=True)}")
    print(f"[CALIB10 SHAS] ds={ds_sha[:12]} base_tmpl={TMPL_BASE_SHA256} prefill_tmpl={PREFILL_TEMPLATE_SHA256} replies={rsha[:12]} resid_mb={resid_mb}")
    assert m["n_parseable"] >= 9 and m["n_truncated"] == 0, f"calib_10 sanity failed: {m}"
    print("CALIB10_SANITY_PASS")


def mode_run(args: argparse.Namespace) -> None:
    import torch
    from transformers import AutoTokenizer

    t0_all = time.time()
    assert platform.system() == "Linux", "G3-CRUX-V3 runs strictly on dreamer Linux."
    assert torch.cuda.is_available()

    rep_path = Path(args.report_path) if args.report_path else default_report_path()
    out_dir = default_out_dir()
    out_dir.mkdir(parents=True, exist_ok=True)
    assert_upstream_untouched()

    rows, ds_sha = v2_mod.load_cruxeval_rows()
    calib_ids_list = [r.get("id", f"idx_{i}") for i, r in enumerate(rows[:CALIB_COUNT])]
    eval_ids_list = [r.get("id", f"idx_{i}") for i, r in enumerate(rows[CALIB_COUNT:], start=CALIB_COUNT)]
    assert len(calib_ids_list) == 10 and len(eval_ids_list) == 790

    snap_it = Path.home() / ".cache/huggingface/hub/models--google--gemma-4-E2B-it/snapshots" / REV_E2B_IT
    gtok = AutoTokenizer.from_pretrained(str(snap_it), local_files_only=True)
    prompt_ids, prefill_ids, prompt_ids_sha = build_prefill_prompts(gtok, rows)
    print(
        f"[PROMPTS-V3] CRUXEval-O n=800 (calib=0..9, primary=10..799) tmpl={TMPL_BASE_NAME} "
        f"base_sha={TMPL_BASE_SHA256[:12]} prefill='{PREFILL_STR}' ids={prefill_ids} "
        f"prefill_tmpl_sha={PREFILL_TEMPLATE_SHA256[:12]} stop='{STOP_STR}'",
        flush=True,
    )

    # Load SINGLE GPU model (untouched FIRST before any edited arm!)
    print(f"[MODEL] Loading google/gemma-4-E2B-it@{REV_E2B_IT[:12]}...", flush=True)
    model, lm, _layers, _norm, lm_head, softcap = gc_mod.load_base_model(snap_it, "gemma4")
    for p in model.parameters():
        p.requires_grad_(False)
    model.eval()
    gp_mod.set_gemma_attn_impl(model, "sdpa")
    dev = lm_head.weight.device
    assert abs(float(softcap) - 30.0) < 1e-6
    orig_snap = old_s2.snapshot_q_weights_any_hd(lm, list(ALL_TOUCHED_LAYERS))

    delta_map = v2_mod.resolve_delta_map()
    delta_shas: dict[str, str] = {}
    ok_vecs: dict[str, dict[int, np.ndarray]] = {}
    parse_vecs: dict[str, dict[int, np.ndarray]] = {}
    trunc_vecs: dict[str, dict[int, np.ndarray]] = {}
    not_gt_vecs: dict[str, dict[int, np.ndarray]] = {}
    meta_790: dict[str, dict[str, Any]] = {}
    meta_800: dict[str, dict[str, Any]] = {}
    meta_10: dict[str, dict[str, Any]] = {}
    replies_shas: dict[str, str] = {}

    sl_10 = slice(0, CALIB_COUNT)
    sl_790 = slice(CALIB_COUNT, 800)
    sl_800 = slice(0, 800)

    def _eval_ckpt(arm: str, seed: int) -> None:
        lbl = arm if arm == "untouched" else f"{arm}_s{seed}"
        old_s2.restore_q_weights_any_hd(lm, orig_snap)
        if arm != "untouched":
            dp = delta_map[(arm, int(seed))]
            delta_shas[lbl] = old_s2.sha256_file(dp)
            hds = assert_q_row_only_delta(dp)
            old_s2.apply_gemma_delta_any_hd(lm, orig_snap, dp)
            iv = old_s2.verify_untargeted_rows_exact_any_hd(lm, orig_snap, hds)
            assert iv["untargeted_q_o_and_donor_k_exact_match"] is True
        conts, tlens, trarr, srs, rsha = batch_greedy_prefill_per_row_stop(
            model, gtok, prompt_ids, MAX_NEW_TOKENS, GEN_BATCH_SIZE, dev, tag=lbl
        )
        old_s2.restore_q_weights_any_hd(lm, orig_snap)
        ok_a = np.zeros(800, dtype=np.int8)
        pa_a = np.zeros(800, dtype=np.int8)
        ng_a = np.zeros(800, dtype=np.int8)
        fcs: list[str] = []; pss: list[str] = []
        for i, (r, cc) in enumerate(zip(rows, conts)):
            ng_a[i] = 0 if cc.startswith(">") else 1
            good, fc_, ps_ = extract_and_score_crux_v3(cc, r["output"])
            ok_a[i] = 1 if good else 0
            pa_a[i] = 0 if fc_ == "unparseable" else 1
            fcs.append(fc_); pss.append(ps_)
        del conts  # ZERO raw text ever stored!
        np.save(out_dir / f"ok_crux_v3_{lbl}.npy", ok_a)
        np.save(out_dir / f"parse_crux_v3_{lbl}.npy", pa_a)
        np.save(out_dir / f"trunc_crux_v3_{lbl}.npy", trarr)
        np.save(out_dir / f"not_gt_crux_v3_{lbl}.npy", ng_a)
        ok_vecs.setdefault(arm, {})[seed] = ok_a
        parse_vecs.setdefault(arm, {})[seed] = pa_a
        trunc_vecs.setdefault(arm, {})[seed] = trarr
        not_gt_vecs.setdefault(arm, {})[seed] = ng_a
        replies_shas[lbl] = rsha
        meta_10[lbl] = summarize_subset_meta_v3(ok_a, pa_a, trarr, tlens, fcs, pss, srs, sl_10, ng_a)
        meta_790[lbl] = summarize_subset_meta_v3(ok_a, pa_a, trarr, tlens, fcs, pss, srs, sl_790, ng_a)
        meta_800[lbl] = summarize_subset_meta_v3(ok_a, pa_a, trarr, tlens, fcs, pss, srs, sl_800, ng_a)
        m7 = meta_790[lbl]
        print(
            f"  [CRUX-V3 {lbl:20s}] 790: acc={m7['acc']:.5f} ({m7['n_pass']}/790) "
            f"parse={m7['parseable_rate']:.4f} ({m7['n_parseable']}/790, unp={m7['n_unparseable']}) "
            f"trunc={m7['n_truncated']}/790 no_gt={m7['n_not_starting_with_gt']}/790 "
            f"| 800: {meta_800[lbl]['acc']:.5f} ({meta_800[lbl]['n_pass']}/800) "
            f"| cal10: p={meta_10[lbl]['n_parseable']}/10 ok={meta_10[lbl]['n_pass']}/10",
            flush=True,
        )

    # 1. Evaluate UNTOUCHED FIRST and enforce strict 07:10 PT validity gate (hard stop, NO V4!)
    print("\n=== [STEP 1] Evaluating UNTOUCHED first (validity gate: unparseable <= 10% on 790; hard stop, NO V4) ===", flush=True)
    _eval_ckpt("untouched", 0)
    u7 = meta_790["untouched"]
    valid_v3 = v2_mod.is_valid_untouched_790(u7["n_unparseable"], 790)

    ctrl_triggered_790 = False
    ctrl_triggered_800 = False
    ctrl_ran = False
    if not valid_v3:
        print(
            f"  [INVALID_V3 TRIGGERED — HARD STOP, NO V4] untouched unparseable on 790 = {u7['n_unparseable']}/790 "
            f"({u7['unparseable_rate']:.4f} > 0.10). Stopping BEFORE loading any edited arm; zero arm diffs read!",
            flush=True,
        )
    else:
        print(
            f"  [VALIDITY GATE PASS] untouched parseable on 790 = {u7['n_parseable']}/790 "
            f"({u7['parseable_rate']:.4f} >= 0.90, unp={u7['unparseable_rate']:.4f} <= 0.10, trunc={u7['n_truncated']}/790).",
            flush=True,
        )
        print("\n=== [STEP 2] Evaluating edited arms (exact 07b987a lineup; all compared inside V3) ===", flush=True)
        for s in SEEDS_3:
            _eval_ckpt("UNION6_BROAD", s)
        for s in SEEDS_3:
            _eval_ckpt("TESTC_KFAC", s)
        _eval_ckpt("S_HEAD_TOP3", 101)

        tc_chk_790 = g3_mod.paired_coding_stats(
            ok_vecs["untouched"][0][sl_790],
            {s: ok_vecs["TESTC_KFAC"][s][sl_790] for s in SEEDS_3},
            np.random.default_rng(SEED_CTRL_TRIG_790), n_boot=N_BOOT,
        )
        tc_chk_800 = g3_mod.paired_coding_stats(
            ok_vecs["untouched"][0][sl_800],
            {s: ok_vecs["TESTC_KFAC"][s][sl_800] for s in SEEDS_3},
            np.random.default_rng(SEED_CTRL_TRIG_800), n_boot=N_BOOT,
        )
        ctrl_triggered_790 = bool(tc_chk_790["ci95_lo"] > 0.0 and tc_chk_790["all_seeds_gt_untouched"])
        ctrl_triggered_800 = bool(tc_chk_800["ci95_lo"] > 0.0 and tc_chk_800["all_seeds_gt_untouched"])
        if ctrl_triggered_790 or ctrl_triggered_800:
            print("  [CTRL TRIGGERED] TESTC_KFAC CI > 0 & 3/3 > unt -> evaluating CTRL_TESTC_KFAC (3 seeds)...", flush=True)
            ctrl_ran = True
            for s in SEEDS_3:
                _eval_ckpt("CTRL_TESTC_KFAC", s)

    # Full GPU unload & < 128 MB residual VRAM assertion
    del orig_snap, lm_head, _norm, _layers, lm, model
    gc.collect(); torch.cuda.empty_cache(); torch.cuda.synchronize()
    resid_mb = round(torch.cuda.memory_allocated() / (1024.0 * 1024.0), 2)
    assert resid_mb < 128.0, f"Residual VRAM {resid_mb} MB >= 128 MB"

    primary_790_cmp: dict[str, Any] | None = None
    companion_800_cmp: dict[str, Any] | None = None
    fmt_shift_790: dict[str, Any] | None = None
    fmt_shift_800: dict[str, Any] | None = None
    parse_both_790: dict[str, Any] | None = None
    parse_both_800: dict[str, Any] | None = None
    flagged_790: list[str] | None = None
    flagged_790_incl_ctrl: list[str] | None = None

    if valid_v3:
        brng = np.random.default_rng(SEED_CRUX_V3_BOOT)

        def _build_split_all(sl: slice) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
            b = ok_vecs["untouched"][0][sl]
            up = parse_vecs["untouched"][0][sl]
            ctrl_st = (
                g3_mod.paired_coding_stats(b, {s: ok_vecs["CTRL_TESTC_KFAC"][s][sl] for s in SEEDS_3}, brng, n_boot=N_BOOT)
                if ctrl_ran else None
            )
            cmps: dict[str, Any] = {}
            fshifts: dict[str, Any] = {}
            pboth: dict[str, Any] = {}
            arms_eval = [("UNION6_BROAD", False), ("TESTC_KFAC", True), ("S_HEAD_TOP3", False)]
            for arm, has_mc in arms_eval:
                seeds_k = sorted(ok_vecs[arm].keys())
                sub_ok = {s: ok_vecs[arm][s][sl] for s in seeds_k}
                sub_pa = {s: parse_vecs[arm][s][sl] for s in seeds_k}
                sub_tr = {s: trunc_vecs[arm][s][sl] for s in seeds_k}
                st = g3_mod.paired_coding_stats(b, sub_ok, brng, n_boot=N_BOOT)
                rd = g3_mod.classify_g3_reading(st, ctrl_st if has_mc else None, has_mc)
                fs = compute_format_shift_arm(up, sub_pa, sub_tr)
                pb = compute_parseable_in_both(b, up, sub_ok, sub_pa, brng, n_boot=N_BOOT)
                cmps[arm] = {
                    "reading": rd,
                    "flag_FORMAT_SHIFT": fs["flag_FORMAT_SHIFT"],
                    "has_matched_control": has_mc,
                    "control_evaluated": bool(ctrl_ran and has_mc),
                    **st,
                }
                fshifts[arm] = fs
                pboth[arm] = pb
            if ctrl_ran and ctrl_st is not None:
                sub_ok = {s: ok_vecs["CTRL_TESTC_KFAC"][s][sl] for s in SEEDS_3}
                sub_pa = {s: parse_vecs["CTRL_TESTC_KFAC"][s][sl] for s in SEEDS_3}
                sub_tr = {s: trunc_vecs["CTRL_TESTC_KFAC"][s][sl] for s in SEEDS_3}
                fs_c = compute_format_shift_arm(up, sub_pa, sub_tr)
                pb_c = compute_parseable_in_both(b, up, sub_ok, sub_pa, brng, n_boot=N_BOOT)
                cmps["CTRL_TESTC_KFAC"] = {
                    "reading": "CONTROL_REFERENCE",
                    "flag_FORMAT_SHIFT": fs_c["flag_FORMAT_SHIFT"],
                    "has_matched_control": False,
                    "control_evaluated": False,
                    **ctrl_st,
                }
                fshifts["CTRL_TESTC_KFAC"] = fs_c
                pboth["CTRL_TESTC_KFAC"] = pb_c
            ub_m = np.mean([ok_vecs["UNION6_BROAD"][s][sl].astype(np.float64) for s in SEEDS_3], axis=0)
            tc_m = np.mean([ok_vecs["TESTC_KFAC"][s][sl].astype(np.float64) for s in SEEDS_3], axis=0)
            dv = ub_m - tc_m
            ix = brng.integers(0, dv.size, size=(N_BOOT, dv.size))
            bm = dv[ix].mean(axis=1)
            lo_u, hi_u = float(np.percentile(bm, 2.5)), float(np.percentile(bm, 97.5))
            cmp_pack = {
                "comparisons_vs_untouched": cmps,
                "companion_UNION6_BROAD_minus_TESTC_KFAC": {
                    "seeds": list(SEEDS_3),
                    "diff": round(float(dv.mean()), 5),
                    "ci95_lo": round(lo_u, 5),
                    "ci95_hi": round(hi_u, 5),
                    "excludes_zero": bool(lo_u > 0.0 or hi_u < 0.0),
                },
            }
            return cmp_pack, fshifts, pboth

        primary_790_cmp, fmt_shift_790, parse_both_790 = _build_split_all(sl_790)
        companion_800_cmp, fmt_shift_800, parse_both_800 = _build_split_all(sl_800)
        flagged_790 = [a for a in ("UNION6_BROAD", "TESTC_KFAC", "S_HEAD_TOP3") if fmt_shift_790[a]["flag_FORMAT_SHIFT"]]
        flagged_790_incl_ctrl = [a for a in fmt_shift_790 if fmt_shift_790[a]["flag_FORMAT_SHIFT"]]
        ub_d = primary_790_cmp["comparisons_vs_untouched"]["UNION6_BROAD"]["diff_mean"]
        tc_d = primary_790_cmp["comparisons_vs_untouched"]["TESTC_KFAC"]["diff_mean"]
        ref_sc = score_referee_0710pt(u7["parseable_rate"], ub_d, tc_d, flagged_790_incl_ctrl, True)
        ref_sc["flagged_core_3_arms"] = flagged_790
        ref_sc["flagged_all_eval_arms"] = flagged_790_incl_ctrl
    else:
        ref_sc = score_referee_0710pt(u7["parseable_rate"], None, None, None, False)

    assert_upstream_untouched()

    report = {
        "status": "OK" if valid_v3 else "INVALID_V3",
        "experiment": "g3_crux_v3_cruxeval_o_prefill",
        "authority_ref": "AUTHOR'S NOTES 2026-12-08 07:10 PT & 07:34 PT (G3-CRUX-V3 choice a prefill '<answer'; bdcfa74 & 50d826d untouched; hard stop NO V4)",
        "model_chat": f"google/gemma-4-E2B-it@{REV_E2B_IT}",
        "disclaimer": (
            "Exploratory coding benchmark check (0 paper/ diffs; safe ast.literal_eval only, model output NEVER executed; "
            "all comparisons inside V3 vs V3 untouched, NEVER vs V2 38.4%; no coding gain claimed unless reading is HELPED with matched control)."
        ),
        "zero_text_stored": True,
        "code_executed": False,
        "arm_differences_read": bool(valid_v3),
        "q_row_only_deltas_asserted": True,
        "provenance_note": (
            "Mechanical prefill change was chosen from untouched-only V2 failure counts on indices 10..799 "
            "(104/790 unparseable: 95 tag omissions, 9 tag_unparseable; 670/679 = 98.7% parsed when <answer> emitted). "
            "Pre-commit fix inside V3 (not a V4; authorized 07:34 PT choice a): literal '<answer>' ([236820, 14433, 236813]) "
            "failed the untouched calib_10 (0..9) sanity check (8/10 parseable; 2 unquoted strings; acc 2/10) because Gemma-4 "
            "BPE merges '>' with the first literal character on 8/10 items (>' 47006, >{ 16770, >( 7170, >[ 36678, >[] 230549). "
            "Unsplit '<answer' ([236820, 14433]; no closing '>') passed 10/10 parseable on calib_10 (10/10 started with '>', "
            "0/10 truncated, acc 4/10). Zero items of 10..799 and zero edited arms were touched before this choice; "
            "no edited arm has been run on any CRUX protocol except bdcfa74's invalid one."
        ),
        "validity_gate": {
            "rule": "untouched unparseable rate <= 0.10 on the 790 non-calibration items (indices 10..799); hard stop, NO V4",
            "passed": bool(valid_v3),
            "untouched_n_parseable_790": u7["n_parseable"],
            "untouched_n_unparseable_790": u7["n_unparseable"],
            "untouched_parseable_rate_790": u7["parseable_rate"],
            "untouched_unparseable_rate_790": u7["unparseable_rate"],
            "untouched_n_truncated_790": u7["n_truncated"],
            "untouched_truncated_rate_790": u7["truncated_rate"],
        },
        "template_and_prefill": {
            "base_template_name": TMPL_BASE_NAME,
            "base_template_sha256": TMPL_BASE_SHA256,
            "assistant_prefill": PREFILL_STR,
            "assistant_prefill_token_ids": prefill_ids,
            "exact_concat_no_bpe_merge_all_800": True,
            "stop_string": STOP_STR,
            "stop_mode": "per_row_decoded_string_match_or_eos_never_stop_batch_early",
            "prefill_template_spec_json": PREFILL_TEMPLATE_SPEC,
            "prefill_template_sha256": PREFILL_TEMPLATE_SHA256,
            "extractor": "prepend '<answer' + unchanged v2_mod.extract_and_score_crux_v2 (ast.literal_eval only)",
            "calib_subset_rule": "indices 0..9 (locked at 20cf6e4)",
            "calib_ids_sha256": hashlib.sha256(json.dumps(calib_ids_list).encode()).hexdigest(),
            "primary_790_ids_sha256": hashlib.sha256(json.dumps(eval_ids_list).encode()).hexdigest(),
        },
        "config": {
            "decoding": "greedy (do_sample=False, chat template enable_thinking=False, add_special_tokens=False)",
            "max_new_tokens": MAX_NEW_TOKENS,
            "batch_size": GEN_BATCH_SIZE,
            "softcap": 30.0,
            "attn_impl": "sdpa",
            "boot_seed": SEED_CRUX_V3_BOOT,
            "n_boot": N_BOOT,
            "format_shift_threshold_abs_diff": FORMAT_SHIFT_MAX_ABS_DIFF,
            "ctrl_trigger_seeds": {"s790": SEED_CTRL_TRIG_790, "s800": SEED_CTRL_TRIG_800},
            "prompt_ids_sha256": prompt_ids_sha,
        },
        "upstream_hashes": {
            "cruxeval_test_jsonl": ds_sha,
            "g3_bdcfa74_report_untouched": EXPECTED_G3_BDC_SHA,
            "g3_crux_v2_script_untouched": EXPECTED_V2_SCRIPT_SHA,
            "g3_crux_v2_report_untouched": EXPECTED_V2_REPORT_SHA,
            "union6_broad_report": EXPECTED_UNION6_BROAD_REP_SHA,
            "testc_kfac_report": EXPECTED_TESTC_REP_SHA,
            "shead_arm_report": EXPECTED_SHEAD_ARM_REP_SHA,
            "deltas": delta_shas,
        },
        "replies_sha256": replies_shas,
        "ctrl_testc_triggered": {"primary_790": ctrl_triggered_790, "companion_800": ctrl_triggered_800, "evaluated": ctrl_ran},
        "referee_scorecard_0710pt": ref_sc,
        "primary_non_calib_790": {
            "per_checkpoint_meta": meta_790,
            "not_starting_with_gt_by_arm": {
                arm: {
                    "per_seed": {("untouched" if s == 0 else f"s{s}"): int(not_gt_vecs[arm][s][sl_790].sum()) for s in sorted(not_gt_vecs[arm])},
                    "total_across_seeds": int(sum(not_gt_vecs[arm][s][sl_790].sum() for s in not_gt_vecs[arm])),
                    "n_items_per_seed": 790,
                }
                for arm in not_gt_vecs
            },
            "format_shift_summary": fmt_shift_790,
            "flagged_FORMAT_SHIFT_arms": flagged_790_incl_ctrl,
            **(primary_790_cmp if primary_790_cmp is not None else {"comparisons_vs_untouched": None}),
            "companion_parseable_in_both": parse_both_790,
            "flagged_arms_parseable_in_both": (
                {a: parse_both_790[a] for a in flagged_790_incl_ctrl}
                if (valid_v3 and parse_both_790 is not None and flagged_790_incl_ctrl is not None)
                else None
            ),
        },
        "companion_full_800": {
            "per_checkpoint_meta": meta_800,
            "not_starting_with_gt_by_arm": {
                arm: {
                    "per_seed": {("untouched" if s == 0 else f"s{s}"): int(not_gt_vecs[arm][s][sl_800].sum()) for s in sorted(not_gt_vecs[arm])},
                    "total_across_seeds": int(sum(not_gt_vecs[arm][s][sl_800].sum() for s in not_gt_vecs[arm])),
                    "n_items_per_seed": 800,
                }
                for arm in not_gt_vecs
            },
            "format_shift_summary": fmt_shift_800,
            **(companion_800_cmp if companion_800_cmp is not None else {"comparisons_vs_untouched": None}),
            "companion_parseable_in_both": parse_both_800,
        },
        "calib_10_sanity_meta": meta_10,
        "post_unload_vram_mb": resid_mb,
        "elapsed_sec": round(time.time() - t0_all, 2),
        "script_sha256": old_s2.sha256_file(Path(__file__)),
    }
    old_s2.atomic_write_json(rep_path, report)
    rep_sha = old_s2.sha256_file(rep_path)
    print(
        f"\n[DONE G3-CRUX-V3] status={report['status']} {rep_path.name} ({rep_path.stat().st_size} B, SHA={rep_sha}) "
        f"in {report['elapsed_sec']:.1f}s | ref0710={ref_sc['n_matched']}/{ref_sc['n_scored']} | post_vram={resid_mb} MB",
        flush=True,
    )


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="G3-CRUX-V3 standalone CRUXEval-O prefill addendum (07:10 PT).")
    ap.add_argument("--mode", choices=("self_test", "calib10", "run"), required=True)
    ap.add_argument("--report-path", default="")
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    if args.mode == "self_test":
        mode_self_test()
    elif args.mode == "calib10":
        mode_calib10()
    else:
        mode_run(args)


if __name__ == "__main__":
    main()
