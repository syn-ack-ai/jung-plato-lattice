#!/usr/bin/env python3
"""AUTHOR'S NOTE 2026-12-08 06:44 PT: G3-CRUX-V2 Standalone CRUXEval-O Addendum.

Re-runs CRUXEval-O cleanly after bdcfa74's CRUXEval-O format floor (95.1% unparseable; bdcfa74
is left strictly untouched and asserted unchanged).

Strict pre-registered protocol (0 paper/ diffs, zero raw text stored, NEVER executes model output):
  - Fixed calibration rule (locked at 20cf6e4 BEFORE any model ran): indices 0..9 (n = 10).
    Calibrated strictly on untouched google/gemma-4-E2B-it (zero edited arms loaded, greedy,
    max_new_tokens = 512, enable_thinking = False): selected T5_direct_0shot_repr_quotes
    (10/10 parseable via exact <answer>...</answer> tag, 0/10 truncated, tok=6/12/24, 10/10 exact
    Python return-type match, 4/10 accuracy on untouched).
  - Primary evaluation read : the 790 non-calibration items (indices 10..799).
  - Companion read          : full 800 items (indices 0..799), plus calib-10 sanity count.
  - Strict validity gate    : untouched evaluated FIRST before any edited arm loads. If untouched
                              unparseable rate > 10% (> 79/790) on the 790, stops immediately,
                              reports status = INVALID_V2, and reads NO arm differences.
  - Safe scoring            : ast.literal_eval ONLY (bool != int, tuple != list, exact recursive
                              literal equality); model output is NEVER executed.
  - Arms & seeds (identical to 07b987a):
      * untouched      (google/gemma-4-E2B-it@4adf15748de9e1a0097b6274cee9c15836c41c37)
      * UNION6_BROAD   (3 seeds: 101, 102, 103; keeps PROVISIONAL_HELPED_NO_MATCHED_CTRL)
      * TESTC_KFAC     (3 seeds: 101, 102, 103; auto-runs CTRL_TESTC_KFAC 3 seeds if CI > 0 & 3/3 > unt)
      * S_HEAD_TOP3    (1 seed: 101)
  - Disjoint bootstrap seed : SEED_CRUX_V2_BOOT = 20262730 (10,000 paired per-problem reps).
  - Blind referee predictions (06:44 PT, scored on primary 790; 21:30 PT +2..+6 NOT carried over):
      P1: untouched parseable >= 90% on the 790.
      P2: UNION6_BROAD 3-seed mean diff vs untouched in [+1, +5] pts ([+0.01, +0.05]).
      P3: TESTC_KFAC 3-seed mean diff vs untouched within +/-2 pts ([-0.02, +0.02]).
"""
from __future__ import annotations

import argparse
import ast
import gc
import hashlib
import json
import math
import platform
import re
import sys
import time
import warnings
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import binomtest

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import run_exploratory_gap_census_and_teacher_aim_cuda as gc_mod  # noqa: E402
import run_exploratory_gemma4_e2b_it_g1_find_cuda as g1_mod  # noqa: E402
import run_exploratory_gemma4_e2b_it_g2_step2_train_cuda as old_s2  # noqa: E402
import run_exploratory_gemma4_e2b_it_g3_coding_cuda as g3_mod  # noqa: E402
import run_exploratory_gemma4_e2b_repair_pilot_cuda as gp_mod  # noqa: E402

REV_E2B_IT = g1_mod.REV_E2B_IT
PAD_ID = int(g1_mod.PAD_ID)
EOS_IDS: tuple[int, ...] = tuple(int(x) for x in g1_mod.EOS_IDS)
ALL_TOUCHED_LAYERS: tuple[int, ...] = (15, 24, 27, 29)
SEEDS_3: tuple[int, int, int] = (101, 102, 103)

CALIB_COUNT = 10  # indices 0..9, locked at 20cf6e4 BEFORE any model ran!
MAX_NEW_TOKENS = 512
GEN_BATCH_SIZE = 64
N_BOOT = 10000
VALIDITY_MAX_UNPARSE_RATE = 0.10  # > 10% unparseable on 790 -> INVALID_V2

# Disjoint bootstrap seed locked by 06:44 PT Author's Note (strictly above 20262721)
SEED_CRUX_V2_BOOT = 20262730
SEED_CTRL_TRIG_790 = 20263631
SEED_CTRL_TRIG_800 = 20263632

EXPECTED_CRUX_SHA = "8368b81047dc5014e4caf5a2f97604eff7644e0ecd7415e3ceeb184bbc2e0c96"
EXPECTED_G3_BDC_SHA = "b8a0edc947f7f55e2b875393bbff05790c808033e148ed0d7798c5ebf16b16ce"
EXPECTED_UNION6_BROAD_REP_SHA = "0ad7ba2824814cd2f7ead46f66c2fa03ebb67687527959117f06d00b95527fba"
EXPECTED_TESTC_REP_SHA = "035559f2b4b9365f2c941984f0a90b9a97392723f1cf69355424c721b7cc8c44"
EXPECTED_SHEAD_ARM_REP_SHA = "42b6c733352c3986ab0ea44b8b07f2b5de7df1dd891db0e690e70e27ea464375"

# Frozen zero-shot template T5_direct_0shot_repr_quotes (calibrated strictly on untouched indices 0..9!)
TMPL_CRUX_V2_NAME = "T5_direct_0shot_repr_quotes"
TMPL_CRUX_V2 = (
    "You are given a Python function and a call to it. Predict the exact Python `repr()` of the return value.\n"
    "ALWAYS wrap strings in quotes (e.g. 'abc' or ''), write lists/tuples/dicts/booleans/None as valid Python literals "
    "(True, False, None, [1, 2], (1, 'a'), {{'k': 1}}).\n"
    "Output ONLY `<answer>LITERAL</answer>` and NOTHING else — no explanation, no step-by-step trace, no markdown fence.\n\n"
    "```python\n{code}\n```\nCall: `f({input})`"
)
TMPL_CRUX_V2_SHA256 = hashlib.sha256(TMPL_CRUX_V2.encode("utf-8")).hexdigest()


def default_v4_dir() -> Path:
    return SCRIPT_DIR.parent / "v4_reasoning_unlock"


def default_report_path() -> Path:
    return default_v4_dir() / "exploratory_gemma4_e2b_it_g3_crux_v2_report.json"


def default_out_dir() -> Path:
    return Path.home() / "systemone/saved_livesync_ckpts/gemma4_e2b_it_g3_crux_v2"


def default_crux_path() -> Path:
    return (
        Path.home()
        / ".cache/huggingface/hub/datasets--cruxeval-org--cruxeval/snapshots"
        / "b96af0450242eb4da433032b90998f25588a5d0f/test.jsonl"
    )


def _try_ast_literal(s: str) -> tuple[bool, Any]:
    s = s.strip()
    if not s or len(s) > 4000:
        return False, None
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", SyntaxWarning)
            v = ast.literal_eval(s)
        return True, v
    except Exception:
        return False, None


def _clean_candidate(s: str) -> str:
    s = s.strip()
    fm = re.match(r"^```(?:python|py)?\s*\n?(.*?)```$", s, flags=re.DOTALL | re.IGNORECASE)
    if fm:
        s = fm.group(1).strip()
    if len(s) >= 2 and s[0] == "`" and s[-1] == "`" and "`" not in s[1:-1]:
        s = s[1:-1].strip()
    am = re.match(r"^(?:assert\s+)?f\s*\(.*\)\s*==\s*(.+)$", s, flags=re.DOTALL)
    if am:
        s = am.group(1).strip()
    return s


def extract_and_score_crux_v2(reply: str, gold_str: str) -> tuple[bool, str, str]:
    """Safe ast.literal_eval-only extractor & exact typed scorer (NEVER executes model output!).

    Returns (is_correct, fail_class in {'ok','wrong_value','unparseable'}, parse_source).
    """
    ok_g, gold_v = _try_ast_literal(gold_str)
    assert ok_g, f"Unparseable gold literal: {gold_str!r}"
    txt = reply.strip()
    if not txt:
        return False, "unparseable", "empty"

    # 1. Exact <answer>...</answer> tag (last match if multiple)
    ms = re.findall(r"<answer>(.*?)</answer>", txt, flags=re.DOTALL | re.IGNORECASE)
    if ms:
        cand = _clean_candidate(ms[-1])
        ok, v = _try_ast_literal(cand)
        if ok:
            good = g3_mod.safe_literal_equal(v, gold_v)
            return good, ("ok" if good else "wrong_value"), "tag"
        lns = [_clean_candidate(x) for x in ms[-1].splitlines() if x.strip()]
        if lns:
            ok, v = _try_ast_literal(lns[-1])
            if ok:
                good = g3_mod.safe_literal_equal(v, gold_v)
                return good, ("ok" if good else "wrong_value"), "tag_last_line"
        return False, "unparseable", "tag_unparseable"

    # 2. Unclosed <answer> tag fallback
    um = re.search(r"<answer>(.*)$", txt, flags=re.DOTALL | re.IGNORECASE)
    if um:
        lns = [_clean_candidate(x) for x in um.group(1).splitlines() if x.strip()]
        if lns:
            ok, v = _try_ast_literal(lns[0])
            if ok:
                good = g3_mod.safe_literal_equal(v, gold_v)
                return good, ("ok" if good else "wrong_value"), "tag_open"

    # 3. Last markdown code fence fallback
    fms = re.findall(r"```(?:python|py)?\s*\n?(.*?)```", txt, flags=re.DOTALL | re.IGNORECASE)
    if fms:
        ok, v = _try_ast_literal(_clean_candidate(fms[-1]))
        if ok:
            good = g3_mod.safe_literal_equal(v, gold_v)
            return good, ("ok" if good else "wrong_value"), "fence"

    # 4. Last inline `assert f(...) == <literal>` fallback
    ams = re.findall(r"assert\s+f\s*\([^\n]*\)\s*==\s*([^\n`]+)", txt)
    if ams:
        ok, v = _try_ast_literal(_clean_candidate(ams[-1]))
        if ok:
            good = g3_mod.safe_literal_equal(v, gold_v)
            return good, ("ok" if good else "wrong_value"), "assert_eq"

    # 5. Last non-empty line fallback (strip optional trailing period / backticks)
    lns = [x.strip() for x in txt.splitlines() if x.strip()]
    if lns:
        ok, v = _try_ast_literal(_clean_candidate(lns[-1].rstrip(".")))
        if ok:
            good = g3_mod.safe_literal_equal(v, gold_v)
            return good, ("ok" if good else "wrong_value"), "last_line"

    return False, "unparseable", "unparseable"


def load_cruxeval_rows() -> tuple[list[dict[str, Any]], str]:
    p = default_crux_path()
    assert p.is_file(), f"Missing offline CRUXEval file: {p}"
    sha = hashlib.sha256(p.read_bytes()).hexdigest()
    assert sha == EXPECTED_CRUX_SHA, f"CRUXEval SHA mismatch: {sha}"
    rows = [json.loads(ln) for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(rows) == 800, len(rows)
    return rows, sha


def is_valid_untouched_790(unparse_count_790: int, n_790: int = 790) -> bool:
    """Strict 06:44 PT gate: invalid if untouched unparseable > 10% on the 790."""
    return (float(unparse_count_790) / float(n_790)) <= VALIDITY_MAX_UNPARSE_RATE + 1e-12


def score_referee_0644pt(
    unt_parseable_rate_790: float,
    ub_diff_790: float | None,
    tc_diff_790: float | None,
    is_valid: bool,
) -> dict[str, Any]:
    """Exact blind 06:44 PT referee predictions P1-P3 (scored on primary 790)."""
    p1_ok = bool(round(float(unt_parseable_rate_790), 8) >= 0.90)
    if not is_valid or ub_diff_790 is None or tc_diff_790 is None:
        return {
            "status": "INVALID_V2_P2_P3_UNSCOREABLE",
            "authority": "AUTHOR'S NOTE 2026-12-08 06:44 PT (locked before run; 21:30 PT +2..+6 NOT carried over)",
            "subset": "non_calibration_790 (indices 10..799)",
            "n_matched": int(p1_ok),
            "n_scored": 1,
            "n_total": 3,
            "checks": {
                "P1_untouched_parseable_ge_0p90": {"match": p1_ok, "observed": round(float(unt_parseable_rate_790), 5), "threshold": 0.90},
                "P2_union6_broad_diff_in_p1_to_p5_pts": {"match": None, "status": "UNSCOREABLE_INVALID_V2", "band": [0.01, 0.05]},
                "P3_testc_kfac_diff_within_pm2_pts": {"match": None, "status": "UNSCOREABLE_INVALID_V2", "band": [-0.02, 0.02]},
            },
        }
    du = round(float(ub_diff_790), 8)
    dt = round(float(tc_diff_790), 8)
    p2_ok = bool(0.01 <= du <= 0.05)
    p3_ok = bool(-0.02 <= dt <= 0.02)
    nh = int(p1_ok) + int(p2_ok) + int(p3_ok)
    return {
        "status": "BLIND_BEFORE_PREREG_AND_RUN",
        "authority": "AUTHOR'S NOTE 2026-12-08 06:44 PT (locked before run; 21:30 PT +2..+6 NOT carried over)",
        "subset": "non_calibration_790 (indices 10..799)",
        "n_matched": nh,
        "n_scored": 3,
        "n_total": 3,
        "overall_match": bool(nh == 3),
        "checks": {
            "P1_untouched_parseable_ge_0p90": {"match": p1_ok, "observed": round(float(unt_parseable_rate_790), 5), "threshold": 0.90},
            "P2_union6_broad_diff_in_p1_to_p5_pts": {"match": p2_ok, "observed_diff": round(float(ub_diff_790), 5), "band": [0.01, 0.05]},
            "P3_testc_kfac_diff_within_pm2_pts": {"match": p3_ok, "observed_diff": round(float(tc_diff_790), 5), "band": [-0.02, 0.02]},
        },
    }


def summarize_subset_meta(
    ok_arr: np.ndarray,
    parse_arr: np.ndarray,
    trunc_arr: np.ndarray,
    tok_lens: np.ndarray,
    fc_list: list[str],
    ps_list: list[str],
    sl: slice,
) -> dict[str, Any]:
    ok_s = ok_arr[sl]; pa_s = parse_arr[sl]; tr_s = trunc_arr[sl]; tl_s = tok_lens[sl]
    n = int(ok_s.size)
    n_pass = int(ok_s.sum())
    n_parse = int(pa_s.sum())
    n_unp = n - n_parse
    n_trunc = int(tr_s.sum())
    fc: dict[str, int] = {}; ps: dict[str, int] = {}
    for x in fc_list[sl]:
        fc[x] = fc.get(x, 0) + 1
    for x in ps_list[sl]:
        ps[x] = ps.get(x, 0) + 1
    return {
        "n": n,
        "acc": round(n_pass / float(n), 5),
        "n_pass": n_pass,
        "parseable_rate": round(n_parse / float(n), 5),
        "n_parseable": n_parse,
        "unparseable_rate": round(n_unp / float(n), 5),
        "n_unparseable": n_unp,
        "acc_given_parseable": round(n_pass / float(max(1, n_parse)), 5),
        "n_truncated": n_trunc,
        "truncated_rate": round(n_trunc / float(n), 5),
        "tok_len_min": int(tl_s.min()),
        "tok_len_med": float(np.median(tl_s)),
        "tok_len_mean": round(float(tl_s.mean()), 2),
        "tok_len_max": int(tl_s.max()),
        "fail_classes": fc,
        "parse_sources": ps,
    }


def batch_greedy_left_pad_with_trunc(
    model: Any,
    gtok: Any,
    prompt_ids: list[list[int]],
    max_new_tokens: int,
    batch_size: int,
    dev: Any,
    tag: str,
) -> tuple[list[str], np.ndarray, np.ndarray, str]:
    """Length-sorted left-padded greedy decoding returning (replies, tok_lens, is_truncated, sha256)."""
    import torch

    t0 = time.time()
    n = len(prompt_ids)
    order = sorted(range(n), key=lambda i: len(prompt_ids[i]))
    replies: list[str] = [""] * n
    tok_lens = np.zeros(n, dtype=np.int32)
    is_trunc = np.zeros(n, dtype=np.int8)
    eos_list = list(EOS_IDS)
    eos_set = set(EOS_IDS)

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
                use_cache=True,
            )
            gen = out[:, ml:].cpu().tolist()
            for j, oi in enumerate(b_idx):
                toks = []
                hit_eos = False
                for t in gen[j]:
                    if int(t) in eos_set:
                        hit_eos = True
                        break
                    toks.append(int(t))
                tok_lens[oi] = len(toks)
                is_trunc[oi] = 0 if hit_eos else 1
                replies[oi] = gtok.decode(toks, skip_special_tokens=True)
            del inp, att, out

    h = hashlib.sha256()
    for rp in replies:
        h.update(rp.encode("utf-8", errors="replace") + b"\x00")
    print(
        f"    [GEN {tag}] n={n} max_new={max_new_tokens} tok_mean={tok_lens.mean():.1f} "
        f"med={np.median(tok_lens):.0f} max={tok_lens.max()} trunc={int(is_trunc.sum())}/{n} in {time.time() - t0:.1f}s",
        flush=True,
    )
    return replies, tok_lens, is_trunc, h.hexdigest()


def resolve_delta_map() -> dict[tuple[str, int], Path]:
    ck = Path.home() / "systemone/saved_livesync_ckpts"
    dm = {("UNION6_BROAD", s): ck / f"gemma4_e2b_it_union6_broad/delta_UNION6_BROAD_s{s}.pt" for s in SEEDS_3}
    dm.update({("TESTC_KFAC", s): ck / f"gemma4_e2b_it_testc_kfac/delta_TESTC_KFAC_s{s}.pt" for s in SEEDS_3})
    dm.update({("CTRL_TESTC_KFAC", s): ck / f"gemma4_e2b_it_testc_kfac/delta_CTRL_TESTC_KFAC_s{s}.pt" for s in SEEDS_3})
    dm[("S_HEAD_TOP3", 101)] = ck / "gemma4_e2b_it_shead_arm/delta_S_HEAD_TOP3_s101.pt"
    return dm


def mode_self_test() -> None:
    # 1. Seed disjointness (strictly above curvature forecast 20262721 & disjoint from 20263600..09)
    used = set(range(20262641, 20262722)) | set(range(20263600, 20263610))
    assert {SEED_CRUX_V2_BOOT, SEED_CTRL_TRIG_790, SEED_CTRL_TRIG_800}.isdisjoint(used)

    # 2. Safe ast.literal_eval extractor checks (never executes code; exact types!)
    assert extract_and_score_crux_v2("<answer>'hi'</answer>", "'hi'") == (True, "ok", "tag")
    assert extract_and_score_crux_v2("<answer>''</answer>", "''") == (True, "ok", "tag")
    assert extract_and_score_crux_v2("<answer>1</answer>", "True") == (False, "wrong_value", "tag")
    assert extract_and_score_crux_v2("<answer>(1, 2)</answer>", "[1, 2]") == (False, "wrong_value", "tag")
    assert extract_and_score_crux_v2("<answer>{'a': [1, False]}</answer>", "{'a': [1, False]}") == (True, "ok", "tag")
    assert extract_and_score_crux_v2("<answer>assert f(3) == 7</answer>", "7") == (True, "ok", "tag")
    assert extract_and_score_crux_v2("<answer>`[1, 2]`</answer>", "[1, 2]") == (True, "ok", "tag")
    assert extract_and_score_crux_v2("<answer>__import__('os').system('echo x')</answer>", "0") == (False, "unparseable", "tag_unparseable")
    assert extract_and_score_crux_v2("<answer>open('/etc/passwd').read()</answer>", "'x'") == (False, "unparseable", "tag_unparseable")
    assert extract_and_score_crux_v2("", "0") == (False, "unparseable", "empty")
    assert extract_and_score_crux_v2("trace\n<answer>42", "42") == (True, "ok", "tag_open")
    assert extract_and_score_crux_v2("```python\n(3, 'a')\n```", "(3, 'a')") == (True, "ok", "fence")

    # 3. Validity gate boundaries (79/790 == 0.10 valid; 80/790 > 0.10 INVALID_V2)
    assert is_valid_untouched_790(79, 790) is True
    assert is_valid_untouched_790(80, 790) is False

    # 4. Blind 06:44 PT referee scorer checks
    r_ok = score_referee_0644pt(0.95, 0.025, -0.015, True)
    assert r_ok["overall_match"] is True and r_ok["n_matched"] == 3
    r_edge = score_referee_0644pt(0.90, 0.01, 0.02, True)
    assert r_edge["overall_match"] is True
    r_miss = score_referee_0644pt(0.92, 0.005, 0.025, True)
    assert r_miss["n_matched"] == 1 and r_miss["overall_match"] is False
    r_inv = score_referee_0644pt(0.89, None, None, False)
    assert r_inv["status"] == "INVALID_V2_P2_P3_UNSCOREABLE" and r_inv["n_scored"] == 1 and r_inv["n_matched"] == 0

    # 5. Canonical 800/800 CRUXEval-O check through extract_and_score_crux_v2
    rows, sha = load_cruxeval_rows()
    n_ok = sum(1 for r in rows if extract_and_score_crux_v2(f"<answer>{r['output']}</answer>", r["output"]) == (True, "ok", "tag"))
    assert n_ok == 800, n_ok
    # Confirm template formats cleanly on all 800 rows (no unescaped braces in template!)
    for r in rows:
        _ = TMPL_CRUX_V2.format(code=r["code"], input=r["input"])

    # 6. Paired stats & PROVISIONAL_HELPED_NO_MATCHED_CTRL reading check via g3_mod
    rng = np.random.default_rng(7)
    b = np.array([1] * 300 + [0] * 490, dtype=np.int8)
    e = b.copy(); e[300:340] = 1
    st = g3_mod.paired_coding_stats(b, {101: e, 102: e, 103: e}, rng, n_boot=500)
    assert g3_mod.classify_g3_reading(st, None, False) == "PROVISIONAL_HELPED_NO_MATCHED_CTRL"
    stc = g3_mod.paired_coding_stats(b, {101: b, 102: b, 103: b}, rng, n_boot=500)
    assert g3_mod.classify_g3_reading(st, stc, True) == "HELPED"

    # 7. Verify untouched upstream reports (incl. bdcfa74!) & all 10 checkpoints exist
    v4 = default_v4_dir()
    assert old_s2.sha256_file(v4 / "exploratory_gemma4_e2b_it_g3_coding_report.json") == EXPECTED_G3_BDC_SHA
    assert old_s2.sha256_file(v4 / "exploratory_gemma4_e2b_it_union6_broad_report.json") == EXPECTED_UNION6_BROAD_REP_SHA
    assert old_s2.sha256_file(v4 / "exploratory_gemma4_e2b_it_testc_kfac_report.json") == EXPECTED_TESTC_REP_SHA
    assert old_s2.sha256_file(v4 / "exploratory_gemma4_e2b_it_shead_arm_report.json") == EXPECTED_SHEAD_ARM_REP_SHA
    dm = resolve_delta_map()
    assert len(dm) == 10
    for dp in dm.values():
        assert dp.is_file(), dp
    print(f"SELF_TEST_OK: all 7 unit checks passed | CRUXEval canonical={n_ok}/800 | tmpl_sha={TMPL_CRUX_V2_SHA256[:16]} | bdcfa74 untouched | 10 ckpts ok.")


def mode_run(args: argparse.Namespace) -> None:
    import torch
    from transformers import AutoTokenizer

    t0_all = time.time()
    assert platform.system() == "Linux", "G3-CRUX-V2 runs strictly on dreamer Linux."
    assert torch.cuda.is_available()

    v4 = default_v4_dir()
    rep_path = Path(args.report_path) if args.report_path else default_report_path()
    out_dir = default_out_dir()
    out_dir.mkdir(parents=True, exist_ok=True)

    # Assert upstream reports incl. bdcfa74 are completely untouched
    assert old_s2.sha256_file(v4 / "exploratory_gemma4_e2b_it_g3_coding_report.json") == EXPECTED_G3_BDC_SHA
    assert old_s2.sha256_file(v4 / "exploratory_gemma4_e2b_it_union6_broad_report.json") == EXPECTED_UNION6_BROAD_REP_SHA
    assert old_s2.sha256_file(v4 / "exploratory_gemma4_e2b_it_testc_kfac_report.json") == EXPECTED_TESTC_REP_SHA
    assert old_s2.sha256_file(v4 / "exploratory_gemma4_e2b_it_shead_arm_report.json") == EXPECTED_SHEAD_ARM_REP_SHA

    rows, ds_sha = load_cruxeval_rows()
    calib_ids_list = [r.get("id", f"idx_{i}") for i, r in enumerate(rows[:CALIB_COUNT])]
    eval_ids_list = [r.get("id", f"idx_{i}") for i, r in enumerate(rows[CALIB_COUNT:], start=CALIB_COUNT)]
    assert len(calib_ids_list) == 10 and len(eval_ids_list) == 790

    snap_it = Path.home() / ".cache/huggingface/hub/models--google--gemma-4-E2B-it/snapshots" / REV_E2B_IT
    gtok = AutoTokenizer.from_pretrained(str(snap_it), local_files_only=True)
    prompt_ids = [
        gtok.encode(
            gtok.apply_chat_template(
                [{"role": "user", "content": TMPL_CRUX_V2.format(code=r["code"], input=r["input"])}],
                tokenize=False, add_generation_prompt=True, enable_thinking=False,
            ),
            add_special_tokens=False,
        )
        for r in rows
    ]
    assert prompt_ids[0][0] == gtok.bos_token_id, "Chat template expected to emit <bos>"
    prompt_ids_sha = hashlib.sha256(json.dumps(prompt_ids).encode("utf-8")).hexdigest()
    print(f"[PROMPTS] CRUXEval-O n=800 (calib=0..9, primary=10..799) tmpl={TMPL_CRUX_V2_NAME} sha={TMPL_CRUX_V2_SHA256[:16]}", flush=True)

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

    delta_map = resolve_delta_map()
    delta_shas: dict[str, str] = {}
    ok_vecs: dict[str, dict[int, np.ndarray]] = {}
    parse_vecs: dict[str, dict[int, np.ndarray]] = {}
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
            ckpt_h = torch.load(dp, map_location="cpu", weights_only=True)["heads"]
            old_s2.apply_gemma_delta_any_hd(lm, orig_snap, dp)
            hds = [(int(h[0]), int(h[1])) for h in ckpt_h]
            iv = old_s2.verify_untargeted_rows_exact_any_hd(lm, orig_snap, hds)
            assert iv["untargeted_q_o_and_donor_k_exact_match"] is True
        reps, tlens, trarr, rsha = batch_greedy_left_pad_with_trunc(
            model, gtok, prompt_ids, MAX_NEW_TOKENS, GEN_BATCH_SIZE, dev, tag=lbl
        )
        old_s2.restore_q_weights_any_hd(lm, orig_snap)
        ok_a = np.zeros(800, dtype=np.int8)
        pa_a = np.zeros(800, dtype=np.int8)
        fcs: list[str] = []; pss: list[str] = []
        for i, (r, rp) in enumerate(zip(rows, reps)):
            good, fc_, ps_ = extract_and_score_crux_v2(rp, r["output"])
            ok_a[i] = 1 if good else 0
            pa_a[i] = 0 if fc_ == "unparseable" else 1
            fcs.append(fc_); pss.append(ps_)
        del reps  # ZERO raw text ever stored!
        np.save(out_dir / f"ok_crux_v2_{lbl}.npy", ok_a)
        np.save(out_dir / f"parse_crux_v2_{lbl}.npy", pa_a)
        np.save(out_dir / f"trunc_crux_v2_{lbl}.npy", trarr)
        ok_vecs.setdefault(arm, {})[seed] = ok_a
        parse_vecs.setdefault(arm, {})[seed] = pa_a
        replies_shas[lbl] = rsha
        meta_10[lbl] = summarize_subset_meta(ok_a, pa_a, trarr, tlens, fcs, pss, sl_10)
        meta_790[lbl] = summarize_subset_meta(ok_a, pa_a, trarr, tlens, fcs, pss, sl_790)
        meta_800[lbl] = summarize_subset_meta(ok_a, pa_a, trarr, tlens, fcs, pss, sl_800)
        m7 = meta_790[lbl]
        print(
            f"  [CRUX-V2 {lbl:20s}] 790: acc={m7['acc']:.5f} ({m7['n_pass']}/790) "
            f"parse={m7['parseable_rate']:.4f} ({m7['n_parseable']}/790, unp={m7['n_unparseable']}) "
            f"trunc={m7['n_truncated']}/790 | 800: {meta_800[lbl]['acc']:.5f} ({meta_800[lbl]['n_pass']}/800) "
            f"| cal10: p={meta_10[lbl]['n_parseable']}/10 ok={meta_10[lbl]['n_pass']}/10",
            flush=True,
        )

    # 1. Evaluate UNTOUCHED FIRST and enforce strict 06:44 PT validity gate!
    print("\n=== [STEP 1] Evaluating UNTOUCHED first (validity gate: unparseable <= 10% on 790) ===", flush=True)
    _eval_ckpt("untouched", 0)
    u7 = meta_790["untouched"]
    valid_v2 = is_valid_untouched_790(u7["n_unparseable"], 790)

    ctrl_triggered_790 = False
    ctrl_triggered_800 = False
    ctrl_ran = False
    if not valid_v2:
        print(
            f"  [INVALID_V2 TRIGGERED] untouched unparseable on 790 = {u7['n_unparseable']}/790 "
            f"({u7['unparseable_rate']:.4f} > 0.10). Stopping BEFORE loading any edited arm; zero arm diffs read!",
            flush=True,
        )
    else:
        print(
            f"  [VALIDITY GATE PASS] untouched parseable on 790 = {u7['n_parseable']}/790 "
            f"({u7['parseable_rate']:.4f} >= 0.90, unp={u7['unparseable_rate']:.4f} <= 0.10, trunc={u7['n_truncated']}/790).",
            flush=True,
        )
        print("\n=== [STEP 2] Evaluating edited arms (exact 07b987a lineup) ===", flush=True)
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

    # Compute locked paired stats ONLY if validity gate passed!
    primary_790_cmp: dict[str, Any] | None = None
    companion_800_cmp: dict[str, Any] | None = None
    companion_parseable_both_790: dict[str, Any] | None = None
    if valid_v2:
        brng = np.random.default_rng(SEED_CRUX_V2_BOOT)

        def _build_split_cmp(sl: slice) -> dict[str, Any]:
            b = ok_vecs["untouched"][0][sl]
            ctrl_st = (
                g3_mod.paired_coding_stats(b, {s: ok_vecs["CTRL_TESTC_KFAC"][s][sl] for s in SEEDS_3}, brng, n_boot=N_BOOT)
                if ctrl_ran else None
            )
            cmps: dict[str, Any] = {}
            for arm, has_mc in (("UNION6_BROAD", False), ("TESTC_KFAC", True), ("S_HEAD_TOP3", False)):
                sub_map = {s: ok_vecs[arm][s][sl] for s in sorted(ok_vecs[arm].keys())}
                st = g3_mod.paired_coding_stats(b, sub_map, brng, n_boot=N_BOOT)
                rd = g3_mod.classify_g3_reading(st, ctrl_st if has_mc else None, has_mc)
                cmps[arm] = {
                    "reading": rd,
                    "has_matched_control": has_mc,
                    "control_evaluated": bool(ctrl_ran and has_mc),
                    **st,
                }
            if ctrl_ran and ctrl_st is not None:
                cmps["CTRL_TESTC_KFAC"] = {"reading": "CONTROL_REFERENCE", "has_matched_control": False, "control_evaluated": False, **ctrl_st}
            # Paired companion: UNION6_BROAD - TESTC_KFAC (3-seed mean per problem)
            ub_m = np.mean([ok_vecs["UNION6_BROAD"][s][sl].astype(np.float64) for s in SEEDS_3], axis=0)
            tc_m = np.mean([ok_vecs["TESTC_KFAC"][s][sl].astype(np.float64) for s in SEEDS_3], axis=0)
            dv = ub_m - tc_m
            ix = brng.integers(0, dv.size, size=(N_BOOT, dv.size))
            bm = dv[ix].mean(axis=1)
            lo_u, hi_u = float(np.percentile(bm, 2.5)), float(np.percentile(bm, 97.5))
            return {
                "comparisons_vs_untouched": cmps,
                "companion_UNION6_BROAD_minus_TESTC_KFAC": {
                    "seeds": list(SEEDS_3),
                    "diff": round(float(dv.mean()), 5),
                    "ci95_lo": round(lo_u, 5),
                    "ci95_hi": round(hi_u, 5),
                    "excludes_zero": bool(lo_u > 0.0 or hi_u < 0.0),
                },
            }

        primary_790_cmp = _build_split_cmp(sl_790)
        companion_800_cmp = _build_split_cmp(sl_800)

        # Descriptive companion: restricted to items parseable on untouched & all 3 seeds of UB & TC (790 subset)
        mask_p = parse_vecs["untouched"][0][sl_790].astype(bool)
        for arm in ("UNION6_BROAD", "TESTC_KFAC"):
            for s in SEEDS_3:
                mask_p = mask_p & parse_vecs[arm][s][sl_790].astype(bool)
        mask_p = mask_p & parse_vecs["S_HEAD_TOP3"][101][sl_790].astype(bool)
        b_mp = ok_vecs["untouched"][0][sl_790][mask_p]
        companion_parseable_both_790 = {
            "n_common_parseable_of_790": int(mask_p.sum()),
            "untouched_acc": round(float(b_mp.mean()), 5) if b_mp.size else None,
            "UNION6_BROAD_3seed_mean_diff": round(float(np.mean([ok_vecs["UNION6_BROAD"][s][sl_790][mask_p].mean() - b_mp.mean() for s in SEEDS_3])), 5) if b_mp.size else None,
            "TESTC_KFAC_3seed_mean_diff": round(float(np.mean([ok_vecs["TESTC_KFAC"][s][sl_790][mask_p].mean() - b_mp.mean() for s in SEEDS_3])), 5) if b_mp.size else None,
            "S_HEAD_TOP3_s101_diff": round(float(ok_vecs["S_HEAD_TOP3"][101][sl_790][mask_p].mean() - b_mp.mean()), 5) if b_mp.size else None,
        }

        ref_sc = score_referee_0644pt(
            u7["parseable_rate"],
            primary_790_cmp["comparisons_vs_untouched"]["UNION6_BROAD"]["diff_mean"],
            primary_790_cmp["comparisons_vs_untouched"]["TESTC_KFAC"]["diff_mean"],
            True,
        )
    else:
        ref_sc = score_referee_0644pt(u7["parseable_rate"], None, None, False)

    # Re-assert bdcfa74 untouched
    assert old_s2.sha256_file(v4 / "exploratory_gemma4_e2b_it_g3_coding_report.json") == EXPECTED_G3_BDC_SHA

    report = {
        "status": "OK" if valid_v2 else "INVALID_V2",
        "experiment": "g3_crux_v2_cruxeval_o",
        "authority_ref": "AUTHOR'S NOTE 2026-12-08 06:44 PT (G3-CRUX-V2 standalone addendum; bdcfa74 untouched)",
        "model_chat": f"google/gemma-4-E2B-it@{REV_E2B_IT}",
        "disclaimer": "Exploratory coding benchmark check (0 paper/ diffs; safe ast.literal_eval only, model output NEVER executed; no coding gain claimed unless reading is HELPED with matched control).",
        "zero_text_stored": True,
        "code_executed": False,
        "arm_differences_read": bool(valid_v2),
        "validity_gate": {
            "rule": "untouched unparseable rate <= 0.10 on the 790 non-calibration items (indices 10..799)",
            "passed": bool(valid_v2),
            "untouched_n_parseable_790": u7["n_parseable"],
            "untouched_n_unparseable_790": u7["n_unparseable"],
            "untouched_parseable_rate_790": u7["parseable_rate"],
            "untouched_unparseable_rate_790": u7["unparseable_rate"],
            "untouched_n_truncated_790": u7["n_truncated"],
        },
        "calibration_provenance": {
            "rule_commit": "20cf6e4 (locked BEFORE any model ran; bdcfa74 item IDs/outcomes NOT consulted)",
            "subset_rule": "indices 0..9 (first 10 rows of test.jsonl)",
            "n_calib": CALIB_COUNT,
            "n_primary_eval": 790,
            "calib_ids_sha256": hashlib.sha256(json.dumps(calib_ids_list).encode()).hexdigest(),
            "primary_790_ids_sha256": hashlib.sha256(json.dumps(eval_ids_list).encode()).hexdigest(),
            "selected_template_name": TMPL_CRUX_V2_NAME,
            "selected_template_sha256": TMPL_CRUX_V2_SHA256,
            "calib_10_untouched_result": "10/10 parseable (srcs={'tag':10}), 0/10 truncated (tok 6/12/24), 10/10 return-type match, 4/10 ok; zero edited arms loaded during calibration.",
        },
        "config": {
            "decoding": "greedy (do_sample=False, chat template enable_thinking=False, add_special_tokens=False)",
            "max_new_tokens": MAX_NEW_TOKENS,
            "batch_size": GEN_BATCH_SIZE,
            "softcap": 30.0,
            "attn_impl": "sdpa",
            "boot_seed": SEED_CRUX_V2_BOOT,
            "n_boot": N_BOOT,
            "ctrl_trigger_seeds": {"s790": SEED_CTRL_TRIG_790, "s800": SEED_CTRL_TRIG_800},
            "prompt_ids_sha256": prompt_ids_sha,
        },
        "upstream_hashes": {
            "cruxeval_test_jsonl": ds_sha,
            "g3_bdcfa74_report_untouched": EXPECTED_G3_BDC_SHA,
            "union6_broad_report": EXPECTED_UNION6_BROAD_REP_SHA,
            "testc_kfac_report": EXPECTED_TESTC_REP_SHA,
            "shead_arm_report": EXPECTED_SHEAD_ARM_REP_SHA,
            "deltas": delta_shas,
        },
        "replies_sha256": replies_shas,
        "ctrl_testc_triggered": {"primary_790": ctrl_triggered_790, "companion_800": ctrl_triggered_800, "evaluated": ctrl_ran},
        "referee_scorecard_0644pt": ref_sc,
        "primary_non_calib_790": {
            "per_checkpoint_meta": meta_790,
            **(primary_790_cmp if primary_790_cmp is not None else {"comparisons_vs_untouched": None}),
            "companion_common_parseable_subset": companion_parseable_both_790,
        },
        "companion_full_800": {
            "per_checkpoint_meta": meta_800,
            **(companion_800_cmp if companion_800_cmp is not None else {"comparisons_vs_untouched": None}),
        },
        "calib_10_sanity_meta": meta_10,
        "post_unload_vram_mb": resid_mb,
        "elapsed_sec": round(time.time() - t0_all, 2),
        "script_sha256": old_s2.sha256_file(Path(__file__)),
    }
    old_s2.atomic_write_json(rep_path, report)
    rep_sha = old_s2.sha256_file(rep_path)
    print(
        f"\n[DONE G3-CRUX-V2] status={report['status']} {rep_path.name} ({rep_path.stat().st_size} B, SHA={rep_sha}) "
        f"in {report['elapsed_sec']:.1f}s | ref0644={ref_sc['n_matched']}/{ref_sc['n_scored']} | post_vram={resid_mb} MB",
        flush=True,
    )


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="G3-CRUX-V2 standalone CRUXEval-O addendum (06:44 PT).")
    ap.add_argument("--mode", choices=("self_test", "run"), required=True)
    ap.add_argument("--report-path", default="")
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    if args.mode == "self_test":
        mode_self_test()
    else:
        mode_run(args)


if __name__ == "__main__":
    main()
