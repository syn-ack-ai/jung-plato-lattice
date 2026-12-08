#!/usr/bin/env python3
"""AUTHOR'S NOTE 2026-12-08 11:58 PT + AMENDMENT 12:15 PT: Item Q3 — Swap Twins with Reasoning + Touch-Count Check.

Forward-only, untouched google/gemma-4-E2B-it ONLY, 0 training, TF32 disabled.
Reuses exact Item Q swap-tracking twins (gen_item_q_swap_twins.py SHA fc971fd3, seed 20262800,
split seed 20262801), all 300 items at k = 3, 5, 7 (900 items total). Zero text stored.

Analyses:
  (a) Reasoning arm (same greedy protocol as Item O2; amended 2026-12-08 12:15 PT):
      - Chat template, enable_thinking=False, question + "\\n\\nThink step by step, then give the answer."
      - Fresh explicit greedy GenerationConfig (do_sample=False, num_beams=1,
        max_new_tokens=768 [PRIMARY], eos_token_id=[1, 106], pad_token_id=0, bos_token_id=2).
        Token 50 (<|tool_response>) is explicitly NOT an EOS/end-of-turn stop token.
      - Primary (768) AND companion (same raw greedy trace cut at [:384] BEFORE stop-token
        stripping -> bitwise equivalent to greedy max_new_tokens=384 for Item O2 comparability;
        one extra forced-answer forward per item).
      - Strip up to first EOS/<turn|> ({1, 106}) and trailing stop/pad IDs ({1, 106, 0}); flag
        truncation (no stop token before cap; assert raw len == cap for 768 when no stop). Also
        log n_stop_at_exact_cap and n_raw_len_hit_cap for both 768 and 384. Truncated traces are
        STILL scored.
      - Append per-item cue "\\nSo at the end, <Name> has the" in the SAME assistant turn
        (token-ID concatenation) and score next-token fp32 softcap=30.0 full-vocab log_softmax
        restricted to the k fixed single-token object tokens (zero-merge verified on 100% of items,
        static + live on BOTH 768 and 384 traces). Uses right-padding indexed at length-1 (zero RoPE
        position shift) plus live batch_size=1 parity check.
      - Log probability mass on the k object tokens (mean/median/min/p05 + trunc split), truncation
        fractions at BOTH 768 and 384 for all 300 items AND for the swapped final == start subset
        (plus final != start and never swapped), length stats, error types, accuracy overall
        (all 300; test 150 beside it) and split by:
          * final != start
          * swapped final == start
          * never swapped (k = 5, 7; n = 0 at k = 3)
        Paired item bootstrap vs exact Item Q no-reasoning output (reusing iq_mod._forward_eval_k
        for bitwise parity with Items Q and Q2).
  (b) Touch-count check (no reasoning, forward only):
      - Per item: touch_count (number of swaps queried person appears in) and last_swap_idx
        (0-based index of their last swap in 0..k-1, or -1 if never swapped; invariant touch_count
        slope vs 1-based).
      - Exact L34 margin m = logit(start) - max_{j != start} logit(j) (post-softcap=30.0 fp32
        logits, invariant to log Z; full subgroup parity verified vs Item Q2 report 11a55f8f).
      - Primary regression: on swapped final != start items, OLS m ~ 1 + touch_count + last_swap_idx;
        report touch_count slope with 10k row-resample bootstrap 95% CI (plus analytical OLS SE).
      - Companions: touch_count-only slope (m ~ 1 + touch_count); same two fits on swapped
        final == start and all swapped items pooled; k = 3 descriptive; per-touch_count cell table.
      - Constant/collinear predictors return status='COLLINEAR_CONSTANT_PREDICTOR'; sparse full-rank
        subsets where >= 5% of bootstrap draws are rank-deficient return status='DEGENERATE_SPARSE_BOOT'
        (still recording OLS point estimates/SE and exact skipped count, without crashing post-GPU).

Labels (per k; PRIMARY at 768 cap; boot_seed = 20262809, 10,000 percentile bootstrap reps):
  - CAP_BOUND: strictly > 20% of all 300 traces hit 768 (exact integer test: n_trunc_768 * 5 > n,
      i.e., > 60 of 300). Companion CAP_BOUND_incl_stop_at_768 also logged.
  - WALL_BROKEN: with reasoning, accuracy on swapped final == start items has 95% percentile
      bootstrap CI lower bound strictly > 1/k (unrounded Clopper-Pearson & Wilson CIs alongside).
      If CAP_BOUND and raw result is False -> reads "not decidable at this cap"; True stands.
  - REASONING_GAIN: reasoning minus no-reasoning accuracy (all 300) >= 0.10 with paired 95% CI
      excluding 0 (lo > 0.0).
      If CAP_BOUND and raw result is False -> reads "not decidable at this cap"; True stands.
  - TOUCH_DOSE (k = 5, 7; descriptive at k = 3): primary touch_count slope (controlling for
      last_swap_idx, swapped final != start) < 0 with 95% bootstrap CI excluding 0 (hi < 0.0).

Blind referee predictions (verbatim 11:58 PT + 12:15 PT amendment):
  Q3-P1: WALL_BROKEN at k=3.
  Q3-P2 (low confidence): no WALL_BROKEN at k=7.  [Scores N/A (not a hit) if k=7 WALL_BROKEN reads
    "not decidable at this cap".]
  Q3-P3 (low confidence): TOUCH_DOSE at k=5 and k=7.

zero_text_stored = True; code_executed = False; exploratory; 0 paper/ diffs.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import os
import platform
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import beta as beta_dist
from scipy.stats import binomtest

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")

import gen_item_q_swap_twins as gen_q  # noqa: E402
import run_exploratory_gap_census_and_teacher_aim_cuda as gc_mod  # noqa: E402
import run_exploratory_gemma4_e2b_it_g1_find_cuda as g1_mod  # noqa: E402
import run_exploratory_gemma4_e2b_it_g2_step2_train_cuda as old_s2  # noqa: E402
import run_exploratory_gemma4_e2b_it_item_q_swap_probe_cuda as iq_mod  # noqa: E402
import run_exploratory_gemma4_e2b_repair_pilot_cuda as gp_mod  # noqa: E402

REV_E2B_IT = g1_mod.REV_E2B_IT
PAD_ID = int(g1_mod.PAD_ID)
EXPECTED_PAD_ID = 0
EXPECTED_EOS_ID = 1
EXPECTED_END_OF_TURN_ID = 106
EXPECTED_BOS_ID = 2

SEED_GEN = 20262800
SEED_SPLIT = 20262801
BOOT_SEED_Q3 = 20262809  # locked by AUTHOR'S NOTE 2026-12-08 11:58 PT
N_BOOT = 10000

MAX_NEW_TOKENS_PRIMARY = 768  # amended 2026-12-08 12:15 PT (was 384)
COMPANION_CAP_TOKENS = 384    # same raw greedy trace cut at [:384] for Item O2 comparability
GEN_BATCH_SIZE = 32
SCORE_BATCH_SIZE = 16
UNDECIDABLE_LABEL = "not decidable at this cap"

USER_REASON_SUFFIX = "\n\nThink step by step, then give the answer."
CUE_TEMPLATE = "\nSo at the end, {name} has the"
TMPL_SPEC_Q3: dict[str, Any] = {
    "user_suffix": USER_REASON_SUFFIX,
    "cue_template": CUE_TEMPLATE,
    "enable_thinking": False,
    "add_generation_prompt": True,
    "decoding": {
        "do_sample": False,
        "num_beams": 1,
        "max_new_tokens_primary": MAX_NEW_TOKENS_PRIMARY,
        "companion_cut_tokens": COMPANION_CAP_TOKENS,
        "eos_token_id": [EXPECTED_EOS_ID, EXPECTED_END_OF_TURN_ID],
    },
    "strip_trailing_ids": [EXPECTED_EOS_ID, EXPECTED_END_OF_TURN_ID, EXPECTED_PAD_ID],
    "cap_bound_rule": "strictly > 20% of all 300 traces hit cap without stop token (n_trunc * 5 > n)",
}
TMPL_SPEC_Q3_JSON = json.dumps(TMPL_SPEC_Q3, sort_keys=True)
TMPL_SPEC_Q3_SHA256 = hashlib.sha256(TMPL_SPEC_Q3_JSON.encode("utf-8")).hexdigest()

EXPECTED_GEN_SHA = "fc971fd3c880cc98ed6d2f34b71addbdf73a05501be57f087994774c971b3959"
EXPECTED_ITEM_Q_SCRIPT_SHA = "c577344251e5e23c05035166d1f160cb8cb5f61037687f59d77348e94f57ce3e"
EXPECTED_ITEM_Q_REPORT_SHA = "3887811ea13ba649c51ff0fba744bd7aa7909f9288b55790f056153f73ab7503"
EXPECTED_ITEM_Q2_REPORT_SHA = "11a55f8f57c7b9557d8bd0b09854b4b4e60082121ccfa0683fe7043e7430a49d"

VERBATIM_REFEREE_PREDS_Q3: dict[str, str] = {
    "Q3-P1": "Q3-P1: WALL_BROKEN at k=3.",
    "Q3-P2": "Q3-P2 (low confidence): no WALL_BROKEN at k=7.",
    "Q3-P3": "Q3-P3 (low confidence): TOUCH_DOSE at k=5 and k=7.",
}


def default_v4_dir() -> Path:
    return SCRIPT_DIR.parent / "v4_reasoning_unlock"


def default_bbh_dir() -> Path:
    return Path.home() / "systemone/saved_livesync_ckpts/bbh_track_pinned"


def default_out_dir() -> Path:
    return Path.home() / "systemone/saved_livesync_ckpts/gemma4_e2b_it_item_q3_twins_cot"


def default_report_path() -> Path:
    return default_v4_dir() / "exploratory_gemma4_e2b_it_item_q3_twins_cot_report.json"


def atomic_savez_compressed(path: Path, **arrays: Any) -> str:
    """Atomically write compressed .npz via sibling temp file + os.replace; return SHA256."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.stem}_", suffix=".npz", dir=str(path.parent))
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        with open(tmp_path, "wb") as f:
            np.savez_compressed(f, **arrays)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_path, path)
    finally:
        if tmp_path.exists():
            tmp_path.unlink()
    return old_s2.sha256_file(path)


def item_touch_stats(item: dict[str, Any]) -> tuple[int, int]:
    """Return (touch_count, last_swap_idx) for the queried person (0-based in 0..k-1, or -1 if never swapped)."""
    qp = int(item["q_open_pos"])
    tc = 0
    last_idx = -1
    for si, (da, db) in enumerate(item["swaps"]):
        if qp == int(da) or qp == int(db):
            tc += 1
            last_idx = si
    return tc, last_idx


def strip_reasoning_tokens(gen_ids: list[int], cap: int) -> tuple[list[int], bool, bool, bool]:
    """Slice raw gen_ids[:cap] up to first EOS/<turn|>, strip trailing stop/pad IDs.

    Returns (r_ids, truncated, has_stop, stop_at_exact_cap):
      - truncated: True iff no stop token in {1, 106} appeared inside gen_ids[:cap] and len(gen_ids[:cap]) >= cap.
      - has_stop: True iff a stop token in {1, 106} appeared inside gen_ids[:cap].
      - stop_at_exact_cap: True iff the FIRST stop token appeared at index cap - 1 (the cap-th token).
    Note: slicing BEFORE stop detection guarantees cap=384 on a 768-token greedy rollout is bitwise
    identical to generating with max_new_tokens=384.
    """
    assert cap >= 1
    window = [int(x) for x in gen_ids[:cap]]
    stop_set = {EXPECTED_EOS_ID, EXPECTED_END_OF_TURN_ID}
    strip_set = {EXPECTED_EOS_ID, EXPECTED_END_OF_TURN_ID, PAD_ID}
    first_stop = None
    for idx, tid in enumerate(window):
        if tid in stop_set:
            first_stop = idx
            break
    if first_stop is not None:
        r_ids = window[:first_stop]
        truncated = False
        has_stop = True
        stop_at_exact_cap = first_stop == (cap - 1)
    else:
        r_ids = window
        truncated = len(window) >= cap
        has_stop = False
        stop_at_exact_cap = False
    while r_ids and r_ids[-1] in strip_set:
        r_ids.pop()
    return r_ids, truncated, has_stop, stop_at_exact_cap


def compute_opt_mass(lsm_k: np.ndarray) -> np.ndarray:
    """Exact log-sum-exp probability mass sum_{j=0}^{k-1} exp(lsm_k[i, j]) from full-vocab log_softmax."""
    arr = np.asarray(lsm_k, dtype=np.float64)
    assert arr.ndim == 2 and arr.shape[1] >= 2 and np.all(np.isfinite(arr))
    mx = np.max(arr, axis=1, keepdims=True)
    mass = np.exp(mx[:, 0] + np.log(np.sum(np.exp(arr - mx), axis=1)))
    assert np.all(np.isfinite(mass)) and np.all(mass >= 0.0) and np.all(mass <= 1.0 + 1e-6)
    return mass


def compute_start_margin(lsm_k: np.ndarray, start_ids: np.ndarray) -> np.ndarray:
    """m_i = logit(start_i) - max_{j != start_i} logit(j); invariant to log Z so exact on full-vocab log_softmax."""
    arr = np.asarray(lsm_k, dtype=np.float64)
    st_arr = np.asarray(start_ids, dtype=np.int64)
    assert arr.ndim == 2 and np.all(np.isfinite(arr))
    n, k = arr.shape
    assert k >= 2 and st_arr.shape == (n,)
    out = np.empty(n, dtype=np.float64)
    for i in range(n):
        st = int(st_arr[i])
        assert 0 <= st < k, (i, st, k)
        row = arr[i]
        best_other = max(float(row[j]) for j in range(k) if j != st)
        out[i] = float(row[st]) - best_other
    return out


def clopper_pearson_ci95_raw(k_ok: int, n: int) -> tuple[float, float]:
    assert 0 <= k_ok <= n and n > 0
    lo = 0.0 if k_ok == 0 else float(beta_dist.ppf(0.025, k_ok, n - k_ok + 1))
    hi = 1.0 if k_ok == n else float(beta_dist.ppf(0.975, k_ok + 1, n - k_ok))
    return lo, hi


def wilson_ci95(k_ok: int, n: int) -> list[float]:
    assert 0 <= k_ok <= n and n > 0
    z = 1.959963984540054
    p = k_ok / float(n)
    denom = 1.0 + z * z / n
    ctr = (p + z * z / (2.0 * n)) / denom
    rad = (z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n)) / denom
    return [round(max(0.0, ctr - rad), 6), round(min(1.0, ctr + rad), 6)]


def boot_mean_ci(vals: np.ndarray, rng: np.random.Generator, n_boot: int = N_BOOT) -> dict[str, Any]:
    v = np.asarray(vals, dtype=np.float64)
    assert v.ndim == 1 and v.size > 0 and np.all(np.isfinite(v))
    n = int(v.size)
    obs = float(v.mean())
    ix = rng.integers(0, n, size=(n_boot, n))
    bm = v[ix].mean(axis=1)
    lo = float(np.percentile(bm, 2.5))
    hi = float(np.percentile(bm, 97.5))
    return {
        "n": n,
        "mean": round(obs, 6),
        "mean_unrounded": obs,
        "ci95": [round(lo, 6), round(hi, 6)],
        "ci95_lo_unrounded": lo,
        "ci95_hi_unrounded": hi,
    }


def paired_boot_diff(
    a: np.ndarray,
    b: np.ndarray,
    rng: np.random.Generator,
    n_boot: int = N_BOOT,
    label_a: str = "cot",
    label_b: str = "noreason",
) -> dict[str, Any]:
    va = np.asarray(a, dtype=np.float64)
    vb = np.asarray(b, dtype=np.float64)
    assert va.shape == vb.shape and va.ndim == 1 and va.size > 0
    assert np.all(np.isfinite(va)) and np.all(np.isfinite(vb))
    assert np.all((va == 0.0) | (va == 1.0)) and np.all((vb == 0.0) | (vb == 1.0)), "Binary inputs required for McNemar"
    n = int(va.size)
    d = va - vb
    obs = float(d.mean())
    ix = rng.integers(0, n, size=(n_boot, n))
    bm = d[ix].mean(axis=1)
    lo = float(np.percentile(bm, 2.5))
    hi = float(np.percentile(bm, 97.5))
    fixed = int(((vb == 0.0) & (va == 1.0)).sum())
    broken = int(((vb == 1.0) & (va == 0.0)).sum())
    nt = fixed + broken
    pval = 1.0 if nt == 0 else float(binomtest(min(fixed, broken), nt, 0.5, alternative="two-sided").pvalue)
    return {
        "n": n,
        f"{label_a}_mean": round(float(va.mean()), 6),
        f"{label_b}_mean": round(float(vb.mean()), 6),
        f"diff_{label_a}_minus_{label_b}": round(obs, 6),
        "diff_unrounded": obs,
        "ci95": [round(lo, 6), round(hi, 6)],
        "ci95_lo_unrounded": lo,
        "ci95_hi_unrounded": hi,
        "excludes_zero": bool(lo > 0.0 or hi < 0.0),
        "mcnemar_fixed": fixed,
        "mcnemar_broken": broken,
        "mcnemar_exact_p": round(pval, 6),
    }


def ols_fit_with_boot(
    y: np.ndarray,
    X_cols: list[tuple[str, np.ndarray]],
    rng: np.random.Generator,
    n_boot: int = N_BOOT,
) -> dict[str, Any]:
    """Exact fp64 OLS with intercept + paired row-resampling bootstrap 95% percentile CI.

    - Constant or rank-deficient / ill-conditioned full design -> status='COLLINEAR_CONSTANT_PREDICTOR'.
    - Full-rank design where < 95% of bootstrap resamples are well-conditioned ->
      status='DEGENERATE_SPARSE_BOOT' (still logs OLS point estimates/SE and conditional CI if
      n_boot_valid > 0, never crashes post-GPU, and never triggers TOUCH_DOSE).
    """
    yv = np.asarray(y, dtype=np.float64)
    n = int(yv.size)
    p = 1 + len(X_cols)
    names = ["intercept"] + [nm for nm, _ in X_cols]
    col_stds = {nm: float(np.std(np.asarray(c, dtype=np.float64))) if n > 0 else 0.0 for nm, c in X_cols}
    if n <= p or any(st < 1e-12 for st in col_stds.values()):
        return {
            "status": "COLLINEAR_CONSTANT_PREDICTOR",
            "n": n,
            "predictors": [nm for nm, _ in X_cols],
            "predictor_stds": {k: round(v, 6) for k, v in col_stds.items()},
            "coefs": None,
        }
    X = np.column_stack([np.ones(n, dtype=np.float64)] + [np.asarray(c, dtype=np.float64) for _, c in X_cols])
    assert np.all(np.isfinite(X)) and np.all(np.isfinite(yv))
    rk = int(np.linalg.matrix_rank(X))
    XtX_full = X.T @ X
    cond_full = float(np.linalg.cond(XtX_full))
    if rk < p or (not math.isfinite(cond_full)) or cond_full > 1e12:
        return {
            "status": "COLLINEAR_CONSTANT_PREDICTOR",
            "n": n,
            "predictors": [nm for nm, _ in X_cols],
            "predictor_stds": {k: round(v, 6) for k, v in col_stds.items()},
            "rank": rk,
            "p": p,
            "cond_xtx": float(f"{cond_full:.3e}") if math.isfinite(cond_full) else None,
            "coefs": None,
        }
    beta, _, _, _ = np.linalg.lstsq(X, yv, rcond=None)
    resid = yv - X @ beta
    tss = float(np.sum((yv - yv.mean()) ** 2))
    rss = float(np.sum(resid ** 2))
    r2 = 1.0 - (rss / tss) if tss > 0.0 else 0.0
    s2 = rss / float(n - p)
    cov = s2 * np.linalg.inv(XtX_full)
    se = np.sqrt(np.maximum(np.diag(cov), 0.0))

    # Row-resampling bootstrap (skip rank-deficient / ill-conditioned resamples & log count)
    boot_betas = np.empty((n_boot, p), dtype=np.float64)
    n_valid = 0
    n_skipped_singular = 0
    ix_all = rng.integers(0, n, size=(n_boot, n))
    for b in range(n_boot):
        ib = ix_all[b]
        Xb = X[ib]
        XtX = Xb.T @ Xb
        c_b = float(np.linalg.cond(XtX))
        if (not math.isfinite(c_b)) or c_b > 1e12:
            n_skipped_singular += 1
            continue
        boot_betas[n_valid] = np.linalg.solve(XtX, Xb.T @ yv[ib])
        n_valid += 1

    is_sparse_boot = n_valid * 20 < n_boot * 19
    status = "DEGENERATE_SPARSE_BOOT" if is_sparse_boot else "OK"
    bb = boot_betas[:n_valid] if n_valid > 0 else None

    coefs_out: dict[str, Any] = {}
    for j, nm in enumerate(names):
        bval = float(beta[j])
        entry: dict[str, Any] = {
            "slope": round(bval, 6),
            "slope_unrounded": bval,
            "ols_se": round(float(se[j]), 6),
        }
        if bb is not None:
            lo = float(np.percentile(bb[:, j], 2.5))
            hi = float(np.percentile(bb[:, j], 97.5))
            entry.update({
                "boot_ci95": [round(lo, 6), round(hi, 6)],
                "boot_ci95_lo_unrounded": lo,
                "boot_ci95_hi_unrounded": hi,
                "excludes_zero": bool(lo > 0.0 or hi < 0.0) if status == "OK" else None,
                "strictly_lt_zero_ci": bool(bval < 0.0 and hi < 0.0) if status == "OK" else False,
            })
        else:
            entry.update({
                "boot_ci95": None,
                "boot_ci95_lo_unrounded": None,
                "boot_ci95_hi_unrounded": None,
                "excludes_zero": None,
                "strictly_lt_zero_ci": False,
            })
        coefs_out[nm] = entry

    out_dict: dict[str, Any] = {
        "status": status,
        "n": n,
        "predictors": [nm for nm, _ in X_cols],
        "predictor_stds": {k: round(v, 6) for k, v in col_stds.items()},
        "cond_xtx": float(f"{cond_full:.3e}"),
        "r2": round(r2, 6),
        "n_boot_requested": n_boot,
        "n_boot_valid": n_valid,
        "n_boot_skipped_singular": n_skipped_singular,
        "boot_ci_conditional_note": (
            "Percentile CI is conditional on non-singular resamples (potential selection bias when skipped > 0)."
            if n_skipped_singular > 0
            else None
        ),
        "coefs": coefs_out,
    }
    return out_dict


def build_reasoning_prompts_and_verify_seams(
    gtok: Any, all_items: dict[int, list[dict[str, Any]]], cand_tids_by_k: dict[int, list[int]]
) -> tuple[dict[int, list[list[int]]], dict[int, list[list[int]]], dict[int, list[str]], dict[str, Any]]:
    """Build chat-template reasoning prompts + per-item cues, verify 100% zero cue/object BPE merge."""
    assert PAD_ID == EXPECTED_PAD_ID, (PAD_ID, EXPECTED_PAD_ID)
    assert int(gtok.eos_token_id) == EXPECTED_EOS_ID
    assert int(gtok.convert_tokens_to_ids("<turn|>")) == EXPECTED_END_OF_TURN_ID
    assert int(gtok.pad_token_id) == PAD_ID
    assert int(gtok.bos_token_id) == EXPECTED_BOS_ID

    prompts_by_k: dict[int, list[list[int]]] = {}
    cues_ids_by_k: dict[int, list[list[int]]] = {}
    cues_str_by_k: dict[int, list[str]] = {}
    audit: dict[str, Any] = {}

    for k in gen_q.K_VALUES:
        cand_strs = [
            gtok.decode([tid], skip_special_tokens=False, clean_up_tokenization_spaces=False)
            for tid in cand_tids_by_k[k]
        ]
        cand_tids = [int(t) for t in cand_tids_by_k[k]]
        assert len(cand_tids) == k and len(set(cand_tids)) == k
        p_list: list[list[int]] = []
        ci_list: list[list[int]] = []
        cs_list: list[str] = []
        n_pc_merge = 0
        for i, it in enumerate(all_items[k]):
            bp = gtok.apply_chat_template(
                [{"role": "user", "content": str(it["user_prompt"]) + USER_REASON_SUFFIX}],
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
            bp_ids = gtok.encode(bp, add_special_tokens=False)
            assert bp_ids[0] == EXPECTED_BOS_ID
            cue_s = CUE_TEMPLATE.format(name=str(it["q_name"]))
            cue_ids = gtok.encode(cue_s, add_special_tokens=False)
            assert len(cue_ids) >= 3, (k, i, cue_ids)
            pc_ids = gtok.encode(bp + cue_s, add_special_tokens=False)
            if pc_ids != bp_ids + cue_ids:
                n_pc_merge += 1
            assert pc_ids[-(len(cue_ids) - 1) :] == cue_ids[1:], (k, i, pc_ids[-len(cue_ids) :], cue_ids)
            for c_str, cid in zip(cand_strs, cand_tids):
                assert gtok.encode(cue_s + c_str, add_special_tokens=False) == cue_ids + [cid], (k, i, cid)
                assert gtok.encode(bp + cue_s + c_str, add_special_tokens=False) == pc_ids + [cid], (k, i, cid)
            p_list.append(bp_ids)
            ci_list.append(cue_ids)
            cs_list.append(cue_s)
        prompts_by_k[k] = p_list
        cues_ids_by_k[k] = ci_list
        cues_str_by_k[k] = cs_list
        audit[str(k)] = {
            "n_items": len(all_items[k]),
            "cand_token_ids": cand_tids,
            "n_static_cue_candidate_merges": 0,
            "n_static_prompt_cue_text_merges_bypassed_by_token_concat": n_pc_merge,
            "prompt_ids_sha256": hashlib.sha256(json.dumps(p_list).encode("utf-8")).hexdigest(),
        }
    return prompts_by_k, cues_ids_by_k, cues_str_by_k, audit


def check_live_seams_q3(
    gtok: Any,
    traces: list[list[int]],
    cues_str: list[str],
    cues_ids: list[list[int]],
    cand_tids: list[int],
) -> dict[str, int]:
    """Verify 0 BPE merges across the cue/object seam on 100% of live traces (in RAM, zero text stored)."""
    cand_strs = [
        gtok.decode([tid], skip_special_tokens=False, clean_up_tokenization_spaces=False)
        for tid in cand_tids
    ]
    n_cc = 0
    n_rc = 0
    n_cue_head_bypassed = 0
    for i, tr in enumerate(traces):
        tail_ids = tr[-8:] if tr else []
        tail_s = (
            gtok.decode(tail_ids, skip_special_tokens=False, clean_up_tokenization_spaces=False)
            if tail_ids
            else ""
        )
        cs = cues_str[i]
        ci = cues_ids[i]
        tc_ids = gtok.encode(tail_s + cs, add_special_tokens=False)
        t_only = gtok.encode(tail_s, add_special_tokens=False) if tail_s else []
        if tc_ids != t_only + ci:
            n_rc += 1
        if tc_ids[-(len(ci) - 1) :] != ci[1:]:
            n_cue_head_bypassed += 1
        # Hard check: final two cue tokens (" has", " the") right at the candidate seam must remain intact.
        assert tc_ids[-2:] == ci[-2:], f"Live cue suffix corrupted at item {i}"
        for c_str, cid in zip(cand_strs, cand_tids):
            if gtok.encode(tail_s + cs + c_str, add_special_tokens=False) != tc_ids + [int(cid)]:
                n_cc += 1
    assert n_cc == 0, f"Live cue/object BPE merge detected: {n_cc}"
    return {
        "n_items_checked": len(traces),
        "n_cue_candidate_seam_merges": n_cc,
        "n_reasoning_cue_text_merges_bypassed_by_token_concat": n_rc,
        "n_cue_head_text_merges_bypassed_by_token_concat": n_cue_head_bypassed,
    }


def generate_greedy_traces_dual_cap(
    model: Any,
    prompt_ids: list[list[int]],
    batch_size: int,
    cap_primary: int,
    cap_companion: int,
    dev: Any,
) -> dict[str, Any]:
    """Batched left-padded greedy generation at cap_primary (768), also slicing raw [:cap_companion] (384).

    Returns in-memory token IDs & numeric flags ONLY (never written to disk).
    """
    import torch
    from transformers import GenerationConfig

    assert cap_companion <= cap_primary and batch_size >= 1
    n = len(prompt_ids)
    order = sorted(range(n), key=lambda i: len(prompt_ids[i]))
    traces_p: list[list[int]] = [[] for _ in range(n)]
    traces_c: list[list[int]] = [[] for _ in range(n)]
    trunc_p = np.zeros(n, dtype=np.int8)
    trunc_c = np.zeros(n, dtype=np.int8)
    stop_exact_p = np.zeros(n, dtype=np.int8)
    stop_exact_c = np.zeros(n, dtype=np.int8)
    rlen_p = np.zeros(n, dtype=np.int32)
    rlen_c = np.zeros(n, dtype=np.int32)

    gcfg = GenerationConfig(
        do_sample=False,
        num_beams=1,
        max_new_tokens=int(cap_primary),
        eos_token_id=[EXPECTED_EOS_ID, EXPECTED_END_OF_TURN_ID],
        pad_token_id=PAD_ID,
        bos_token_id=EXPECTED_BOS_ID,
        use_cache=True,
        return_dict_in_generate=False,
    )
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
            out = model.generate(input_ids=inp, attention_mask=att, generation_config=gcfg)
            gen_only = out[:, ml:].cpu().tolist()
            del inp, att, out
            for j, oi in enumerate(b_idx):
                gj = gen_only[j]
                rp, is_tr_p, has_stop_p, se_p = strip_reasoning_tokens(gj, cap_primary)
                if not has_stop_p:
                    assert len(gj) == cap_primary, f"Early stop without EOS: {len(gj)} < {cap_primary}"
                rc, is_tr_c, has_stop_c, se_c = strip_reasoning_tokens(gj, cap_companion)
                if not has_stop_c:
                    assert len(gj) >= cap_companion, f"Companion early stop without EOS: {len(gj)} < {cap_companion}"
                if not is_tr_c:
                    assert rc == rp, f"Stopped <= {cap_companion} mismatch at item {oi}"
                traces_p[oi] = rp
                traces_c[oi] = rc
                trunc_p[oi] = 1 if is_tr_p else 0
                trunc_c[oi] = 1 if is_tr_c else 0
                stop_exact_p[oi] = 1 if se_p else 0
                stop_exact_c[oi] = 1 if se_c else 0
                rlen_p[oi] = len(rp)
                rlen_c[oi] = len(rc)
    return {
        "primary": {
            "cap": cap_primary,
            "traces": traces_p,
            "trunc": trunc_p,
            "stop_at_exact_cap": stop_exact_p,
            "rlen": rlen_p,
        },
        "companion": {
            "cap": cap_companion,
            "traces": traces_c,
            "trunc": trunc_c,
            "stop_at_exact_cap": stop_exact_c,
            "rlen": rlen_c,
        },
    }


def score_k_objects_batched(
    lm: Any, W_lm_f32: Any, softcap: float, seqs: list[list[int]], cand_tids: list[int], batch_size: int, dev: Any
) -> tuple[np.ndarray, np.ndarray]:
    """Right-padded bf16 forward (zero RoPE shift) + fp32 softcap=30.0 readout + fp32 full-vocab log_softmax."""
    import torch
    import torch.nn.functional as F

    assert batch_size >= 1
    n = len(seqs)
    k = len(cand_tids)
    assert k >= 2
    order = sorted(range(n), key=lambda i: len(seqs[i]))
    raw_k_lsm = np.empty((n, k), dtype=np.float64)
    cand_t = torch.tensor(cand_tids, dtype=torch.long, device=dev)
    with torch.inference_mode():
        for st in range(0, n, batch_size):
            b_idx = order[st : st + batch_size]
            sub = [seqs[i] for i in b_idx]
            mb = len(sub)
            lens = [len(s) for s in sub]
            ml = max(lens)
            inp = torch.full((mb, ml), PAD_ID, dtype=torch.long, device=dev)
            att = torch.zeros((mb, ml), dtype=torch.long, device=dev)
            for j, seq in enumerate(sub):
                L = len(seq)
                assert L >= 1
                inp[j, :L] = torch.tensor(seq, dtype=torch.long, device=dev)
                att[j, :L] = 1
            out = lm(input_ids=inp, attention_mask=att, use_cache=False)
            row_ix = torch.arange(mb, device=dev)
            last_ix = torch.tensor([L - 1 for L in lens], dtype=torch.long, device=dev)
            h_last = out.last_hidden_state[row_ix, last_ix, :].float()
            logits = h_last @ W_lm_f32.t()
            if softcap > 0.0:
                logits = float(softcap) * torch.tanh(logits / float(softcap))
            lsm = F.log_softmax(logits, dim=-1)
            kv = lsm.index_select(1, cand_t).cpu().to(torch.float64).numpy()
            del inp, att, out, row_ix, last_ix, h_last, logits, lsm
            for j, oi in enumerate(b_idx):
                raw_k_lsm[oi] = kv[j]
    assert np.all(np.isfinite(raw_k_lsm))
    opt_mass = compute_opt_mass(raw_k_lsm)
    return raw_k_lsm, opt_mass


def is_cap_bound_exact(n_trunc: int, n_total: int) -> bool:
    """Strictly > 20% using exact integer arithmetic (e.g., 60/300 -> False, 61/300 -> True)."""
    assert 0 <= n_trunc <= n_total and n_total > 0
    return bool(n_trunc * 5 > n_total)


def classify_q3_labels_for_k(
    k: int,
    boot_sw_eq_cot: dict[str, Any],
    cp_lo_unrounded: float,
    boot_gain_all300: dict[str, Any],
    ols_prim: dict[str, Any],
    n_trunc_all: int,
    n_stop_exact_all: int,
    n_total: int,
    cap_tokens: int,
) -> dict[str, Any]:
    """Exact 11:58 PT + 12:15 PT amended per-k labels."""
    chance = 1.0 / float(k)
    cap_bound = is_cap_bound_exact(n_trunc_all, n_total)
    cap_bound_incl_stop = is_cap_bound_exact(n_trunc_all + n_stop_exact_all, n_total)

    wb_raw = bool(float(boot_sw_eq_cot["ci95_lo_unrounded"]) > chance)
    wb_cp_raw = bool(float(cp_lo_unrounded) > chance)
    rg_raw = bool(
        float(boot_gain_all300["diff_unrounded"]) >= 0.10 - 1e-12
        and float(boot_gain_all300["ci95_lo_unrounded"]) > 0.0
    )
    td_obs = bool(
        ols_prim.get("status") == "OK"
        and ols_prim["coefs"]["touch_count"]["strictly_lt_zero_ci"]
    )

    wb_reading: bool | str = True if wb_raw else (UNDECIDABLE_LABEL if cap_bound else False)
    wb_cp_reading: bool | str = True if wb_cp_raw else (UNDECIDABLE_LABEL if cap_bound else False)
    rg_reading: bool | str = True if rg_raw else (UNDECIDABLE_LABEL if cap_bound else False)

    active: list[str] = []
    undecidable: list[str] = []
    if cap_bound:
        active.append("CAP_BOUND")
    if wb_raw:
        active.append("WALL_BROKEN")
    elif cap_bound:
        undecidable.append("WALL_BROKEN")
    if rg_raw:
        active.append("REASONING_GAIN")
    elif cap_bound:
        undecidable.append("REASONING_GAIN")
    if k in (5, 7) and td_obs:
        active.append("TOUCH_DOSE")

    return {
        "k": k,
        "cap_tokens": cap_tokens,
        "chance_1_over_k": round(chance, 6),
        "n_truncated_all": int(n_trunc_all),
        "n_stop_at_exact_cap_all": int(n_stop_exact_all),
        "n_total": int(n_total),
        "truncation_rate_all": round(n_trunc_all / float(n_total), 6),
        "CAP_BOUND": cap_bound,
        "CAP_BOUND_incl_stop_at_exact_cap_companion": cap_bound_incl_stop,
        "active_labels": active,
        "undecidable_labels": undecidable,
        "WALL_BROKEN": wb_reading,
        "WALL_BROKEN_raw_bool": wb_raw,
        "WALL_BROKEN_clopper_pearson_companion": wb_cp_reading,
        "WALL_BROKEN_clopper_pearson_raw_bool": wb_cp_raw,
        "WALL_BROKEN_boot_and_cp_agree": bool(wb_raw == wb_cp_raw),
        "REASONING_GAIN": rg_reading,
        "REASONING_GAIN_raw_bool": rg_raw,
        "TOUCH_DOSE": td_obs if k in (5, 7) else None,
        "TOUCH_DOSE_descriptive_at_k3": td_obs if k == 3 else None,
    }


def score_referee_q3(labels_by_k: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Score blind 11:58 PT predictions with 12:15 PT Q3-P2 N/A amendment."""
    k3_wb = labels_by_k["3"]["WALL_BROKEN"]
    k7_wb = labels_by_k["7"]["WALL_BROKEN"]
    p1_match = bool(k3_wb is True)
    p1_status = "HIT" if p1_match else ("MISS_UNDECIDABLE_AT_CAP" if k3_wb == UNDECIDABLE_LABEL else "MISS")

    if k7_wb == UNDECIDABLE_LABEL:
        p2_match: bool | None = None
        p2_status = "N/A"
    elif k7_wb is False:
        p2_match = True
        p2_status = "HIT"
    elif k7_wb is True:
        p2_match = False
        p2_status = "MISS"
    else:
        raise ValueError(f"Unexpected k=7 WALL_BROKEN value: {k7_wb!r}")

    p3_match = bool(labels_by_k["5"]["TOUCH_DOSE"] is True and labels_by_k["7"]["TOUCH_DOSE"] is True)
    p3_status = "HIT" if p3_match else "MISS"

    checks = {
        "Q3_P1_WALL_BROKEN_at_k3": {
            "verbatim": VERBATIM_REFEREE_PREDS_Q3["Q3-P1"],
            "status": p1_status,
            "match": p1_match,
            "observed_k3_WALL_BROKEN": k3_wb,
            "k3_CAP_BOUND": bool(labels_by_k["3"]["CAP_BOUND"]),
        },
        "Q3_P2_no_WALL_BROKEN_at_k7_low_conf": {
            "verbatim": VERBATIM_REFEREE_PREDS_Q3["Q3-P2"],
            "amendment_1215pt": 'Scores N/A (not a hit) if k=7 WALL_BROKEN reads "not decidable at this cap".',
            "confidence": "low",
            "status": p2_status,
            "match": p2_match,
            "observed_k7_WALL_BROKEN": k7_wb,
            "k7_CAP_BOUND": bool(labels_by_k["7"]["CAP_BOUND"]),
        },
        "Q3_P3_TOUCH_DOSE_at_k5_and_k7_low_conf": {
            "verbatim": VERBATIM_REFEREE_PREDS_Q3["Q3-P3"],
            "confidence": "low",
            "status": p3_status,
            "match": p3_match,
            "observed_k5": bool(labels_by_k["5"]["TOUCH_DOSE"]),
            "observed_k7": bool(labels_by_k["7"]["TOUCH_DOSE"]),
        },
    }
    scored_vals = [v["match"] for v in checks.values() if v["match"] is not None]
    n_matched = sum(int(bool(x)) for x in scored_vals)
    n_scored = len(scored_vals)
    n_na = len(checks) - n_scored
    return {
        "status": "BLIND_BEFORE_PREREG_AND_RUN",
        "authority": "AUTHOR'S NOTE 2026-12-08 11:58 PT + AMENDMENT 12:15 PT Item Q3",
        "n_matched": n_matched,
        "n_scored": n_scored,
        "n_na": n_na,
        "n_total": len(checks),
        "score_str": f"{n_matched}/{n_scored}" + (f" ({n_na} N/A)" if n_na > 0 else ""),
        "overall_match_scored": bool(n_scored > 0 and n_matched == n_scored),
        "overall_match_all3": bool(n_na == 0 and n_matched == 3),
        "checks": checks,
    }


def _summarize_cap_arm(
    k: int,
    cap_tokens: int,
    items: list[dict[str, Any]],
    te_ix: np.ndarray,
    start_all: np.ndarray,
    final_all: np.ndarray,
    eq_all: np.ndarray,
    ne_all: np.ndarray,
    ns_all: np.ndarray,
    sw_eq: np.ndarray,
    pred_nr: np.ndarray,
    ok_nr: np.ndarray,
    m_nr: np.ndarray,
    nr_mass: np.ndarray,
    cot_lsm: np.ndarray,
    cot_mass: np.ndarray,
    tr_arr: np.ndarray,
    se_arr: np.ndarray,
    rl_arr: np.ndarray,
    live_seam: dict[str, int],
    rng: np.random.Generator,
) -> tuple[dict[str, Any], dict[str, Any], float, np.ndarray, np.ndarray]:
    """Compute complete Part (a) block for one truncation cap (768 primary or 384 companion)."""
    n = len(items)
    pred_cot = np.argmax(cot_lsm, axis=1)
    ok_cot = (pred_cot == final_all).astype(np.float64)
    m_cot = compute_start_margin(cot_lsm, start_all)

    def _err_counts(preds: np.ndarray) -> dict[str, int]:
        st_c = mid_c = oth_c = 0
        for i in range(n):
            p = int(preds[i])
            if p == int(final_all[i]):
                continue
            if p == int(start_all[i]):
                st_c += 1
            elif p in items[i]["midway_obj_ids"]:
                mid_c += 1
            else:
                oth_c += 1
        return {"starting": st_c, "mid_way": mid_c, "other": oth_c, "total_errors": st_c + mid_c + oth_c}

    def _trunc_block(mask: np.ndarray) -> dict[str, Any]:
        cnt = int(mask.sum())
        if cnt == 0:
            return {"n": 0, "n_truncated": 0, "truncation_rate": None, "n_stop_at_exact_cap": 0, "n_raw_len_hit_cap": 0, "raw_len_hit_cap_rate": None}
        nt = int(tr_arr[mask].sum())
        nse = int(se_arr[mask].sum())
        nhit = nt + nse
        return {
            "n": cnt,
            "n_truncated": nt,
            "truncation_rate": round(nt / float(cnt), 6),
            "n_stop_at_exact_cap": nse,
            "n_raw_len_hit_cap": nhit,
            "raw_len_hit_cap_rate": round(nhit / float(cnt), 6),
        }

    def _grp_acc_block(mask: np.ndarray) -> tuple[dict[str, Any], dict[str, Any] | None, float | None]:
        cnt = int(mask.sum())
        if cnt == 0:
            return {"n": 0, "cot_acc": None, "noreason_acc": None, "truncation": _trunc_block(mask)}, None, None
        k_ok_c = int(ok_cot[mask].sum())
        k_ok_n = int(ok_nr[mask].sum())
        bm = boot_mean_ci(ok_cot[mask], rng)
        pd = paired_boot_diff(ok_cot[mask], ok_nr[mask], rng, label_a="cot", label_b="noreason")
        cp_lo, cp_hi = clopper_pearson_ci95_raw(k_ok_c, cnt)
        blk = {
            "n": cnt,
            "cot_n_correct": k_ok_c,
            "cot_acc": bm["mean"],
            "cot_boot_ci95": bm["ci95"],
            "cot_clopper_pearson_ci95": [round(cp_lo, 6), round(cp_hi, 6)],
            "cot_wilson_ci95": wilson_ci95(k_ok_c, cnt),
            "cot_frac_pred_start": round(float(np.mean(pred_cot[mask] == start_all[mask])), 6),
            "cot_mean_m": round(float(m_cot[mask].mean()), 5),
            "noreason_n_correct": k_ok_n,
            "noreason_acc": round(k_ok_n / float(cnt), 6),
            "noreason_frac_pred_start": round(float(np.mean(pred_nr[mask] == start_all[mask])), 6),
            "noreason_mean_m": round(float(m_nr[mask].mean()), 5),
            "paired_boot_cot_minus_noreason": pd,
            "truncation": _trunc_block(mask),
        }
        return blk, bm, cp_lo

    all_m = np.ones(n, dtype=bool)
    te_mask = np.zeros(n, dtype=bool)
    te_mask[te_ix] = True
    blk_all, _, _ = _grp_acc_block(all_m)
    blk_ne, _, _ = _grp_acc_block(ne_all)
    blk_sw_eq, bm_sw_eq_raw, cp_lo_sw_eq = _grp_acc_block(sw_eq)
    blk_ns, _, _ = _grp_acc_block(ns_all)
    blk_te, _, _ = _grp_acc_block(te_mask)
    assert bm_sw_eq_raw is not None and cp_lo_sw_eq is not None

    tr_m = tr_arr == 1
    nt_m = ~tr_m
    out_blk = {
        "cap_tokens": cap_tokens,
        "all_n300": blk_all,
        "final_ne_start": blk_ne,
        "swapped_final_eq_start": blk_sw_eq,
        "never_swapped": blk_ns,
        "probe_test_n150_companion": blk_te,
        "cot_error_types_all300": _err_counts(pred_cot),
        "noreason_error_types_all300": _err_counts(pred_nr),
        "prob_mass_on_k_objects": {
            "cot_mean": round(float(cot_mass.mean()), 6),
            "cot_median": round(float(np.median(cot_mass)), 6),
            "cot_p05": round(float(np.percentile(cot_mass, 5)), 6),
            "cot_min": round(float(cot_mass.min()), 6),
            "cot_mean_non_truncated": round(float(cot_mass[nt_m].mean()), 6) if int(nt_m.sum()) > 0 else None,
            "cot_mean_truncated": round(float(cot_mass[tr_m].mean()), 6) if int(tr_m.sum()) > 0 else None,
            "noreason_mean": round(float(nr_mass.mean()), 6),
            "noreason_median": round(float(np.median(nr_mass)), 6),
        },
        "reasoning_generation_stats": {
            "cap_tokens": cap_tokens,
            "all_n300_trunc": _trunc_block(all_m),
            "swapped_final_eq_start_trunc": _trunc_block(sw_eq),
            "final_ne_start_trunc": _trunc_block(ne_all),
            "never_swapped_trunc": _trunc_block(ns_all),
            "n_empty": int((rl_arr == 0).sum()),
            "mean_tokens": round(float(rl_arr.mean()), 2),
            "median_tokens": round(float(np.median(rl_arr)), 2),
            "p95_tokens": round(float(np.percentile(rl_arr, 95)), 2),
            "max_tokens": int(rl_arr.max()),
            "cot_acc_non_truncated": round(float(ok_cot[nt_m].mean()), 6) if int(nt_m.sum()) > 0 else None,
            "cot_acc_truncated": round(float(ok_cot[tr_m].mean()), 6) if int(tr_m.sum()) > 0 else None,
        },
        "live_seam_audit": live_seam,
    }
    return out_blk, bm_sw_eq_raw, cp_lo_sw_eq, ok_cot, m_cot


def mode_self_test() -> None:
    from transformers import AutoTokenizer, GenerationConfig

    assert BOOT_SEED_Q3 == 20262809
    assert PAD_ID == EXPECTED_PAD_ID, (PAD_ID, EXPECTED_PAD_ID)
    assert MAX_NEW_TOKENS_PRIMARY == 768 and COMPANION_CAP_TOKENS == 384
    assert old_s2.sha256_file(SCRIPT_DIR / "gen_item_q_swap_twins.py") == EXPECTED_GEN_SHA
    assert old_s2.sha256_file(SCRIPT_DIR / "run_exploratory_gemma4_e2b_it_item_q_swap_probe_cuda.py") == EXPECTED_ITEM_Q_SCRIPT_SHA
    iq_p = default_v4_dir() / "exploratory_gemma4_e2b_it_item_q_swap_probe_report.json"
    iq2_p = default_v4_dir() / "exploratory_gemma4_e2b_it_item_q2_suppression_report.json"
    assert old_s2.sha256_file(iq_p) == EXPECTED_ITEM_Q_REPORT_SHA
    assert old_s2.sha256_file(iq2_p) == EXPECTED_ITEM_Q2_REPORT_SHA
    iq_rep = json.loads(iq_p.read_text(encoding="utf-8"))
    iq2_rep = json.loads(iq2_p.read_text(encoding="utf-8"))

    # Unit checks: strip_reasoning_tokens (mid-trace EOS + pad, EOS at cap, trunc, trailing pad, empty, token 50 NOT stripped)
    r, tr, hs, se = strip_reasoning_tokens([11, 22, 106, 0, 0], 384)
    assert r == [11, 22] and not tr and hs and not se
    r, tr, hs, se = strip_reasoning_tokens([11] * 383 + [106] + [99] * 10, 384)
    assert len(r) == 383 and not tr and hs and se
    r, tr, hs, se = strip_reasoning_tokens([11] * 384 + [106], 384)
    assert len(r) == 384 and tr and not hs and not se
    r, tr, hs, se = strip_reasoning_tokens([11] * 384 + [106], 768)
    assert len(r) == 384 and not tr and hs and not se
    r, tr, hs, se = strip_reasoning_tokens([11] * 383 + [0], 384)
    assert len(r) == 383 and tr and not hs and not se
    r, tr, hs, se = strip_reasoning_tokens([106, 0], 384)
    assert r == [] and not tr and hs and not se
    r, tr, hs, se = strip_reasoning_tokens([11, 50, 22, 1], 384)
    assert r == [11, 50, 22] and not tr and hs and not se  # token 50 (<|tool_response>) preserved!

    # Unit check: compute_start_margin shift invariance & compute_opt_mass
    base_l = np.array([[-1.0, -2.5, -0.4], [-3.0, -0.2, -1.5]], dtype=np.float64)
    m1 = compute_start_margin(base_l, np.array([0, 2]))
    m2 = compute_start_margin(base_l + 7.25, np.array([0, 2]))
    assert np.allclose(m1, [-0.6, -1.3]) and np.allclose(m1, m2, atol=1e-12)
    assert np.allclose(compute_opt_mass(np.log(np.array([[0.2, 0.3, 0.1]]))), [0.6], atol=1e-12)

    # Unit check: is_cap_bound_exact boundary (60/300 -> False, 61/300 -> True)
    assert is_cap_bound_exact(60, 300) is False
    assert is_cap_bound_exact(61, 300) is True

    # Validate generator, item schemas (incl. midway_obj_ids), Q & Q2 JSON key paths, and ALL 18 real OLS design matrices!
    all_items, gmeta = gen_q.generate_all_twins(SEED_GEN, SEED_SPLIT, gen_q.N_PER_K, gen_q.N_TRAIN, default_bbh_dir())
    tc_dists: dict[int, dict[int, int]] = {}
    grp_counts: dict[int, dict[str, int]] = {}
    ols_design_audit: dict[str, dict[str, Any]] = {}
    rng_t = np.random.default_rng(42)

    for k in gen_q.K_VALUES:
        ks = str(k)
        assert len(all_items[k]) == 300
        assert gmeta["per_k"][ks]["item_list_sha256"] == iq_rep["generator_metadata"]["per_k"][ks]["item_list_sha256"]
        assert gmeta["per_k"][ks]["train_indices"] == iq_rep["generator_metadata"]["per_k"][ks]["train_indices"]
        assert gmeta["per_k"][ks]["test_indices"] == iq_rep["generator_metadata"]["per_k"][ks]["test_indices"]
        # Pre-touch ALL parity keys in Q and Q2 reports
        _ = float(iq_rep["untouched_output_by_k"][ks]["all_n300"]["acc"])
        _ = float(iq_rep["untouched_output_by_k"][ks]["probe_test_n150"]["acc"])
        q2_l34 = iq2_rep["part_a_start_suppression_logit_lens_19_34"][ks]["layers_19_34"]["34"]["all_n300"]
        _ = float(q2_l34["final_eq_start"]["mean"])
        _ = float(q2_l34["final_ne_start"]["mean"])
        _ = float(q2_l34["final_eq_start_swapped"]["mean"])
        if k in (5, 7):
            _ = float(q2_l34["final_eq_start_never_swapped"]["mean"])

        cnts: dict[int, int] = {}
        tcs = []
        lsis = []
        eqs = []
        for it in all_items[k]:
            assert 0 <= int(it["start_obj_id"]) < k
            assert 0 <= int(it["final_obj_id"]) < k
            assert isinstance(it["midway_obj_ids"], (list, tuple, set))
            assert all(isinstance(x, (int, np.integer)) and 0 <= int(x) < k for x in it["midway_obj_ids"])
            assert len(it["swaps"]) == k
            tc, lsi = item_touch_stats(it)
            cnts[tc] = cnts.get(tc, 0) + 1
            tcs.append(tc)
            lsis.append(lsi)
            eqs.append(bool(int(it["final_obj_id"]) == int(it["start_obj_id"])))
            if tc == 0:
                assert lsi == -1 and it["final_eq_start"]
            else:
                assert 0 <= lsi < k
                if it["final_eq_start"]:
                    assert tc >= 2, f"k={k} item {it['idx']} swapped final==start with tc={tc}!"
        tc_dists[k] = dict(sorted(cnts.items()))
        tc_a = np.asarray(tcs, dtype=np.float64)
        lsi_a = np.asarray(lsis, dtype=np.float64)
        eq_a = np.asarray(eqs, dtype=bool)
        sw_a = tc_a >= 1
        sw_ne = (~eq_a) & sw_a
        sw_eq = eq_a & sw_a
        ns_a = tc_a == 0
        assert int(sw_ne.sum()) > 0 and int(sw_eq.sum()) > 0
        grp_counts[k] = {"sw_ne": int(sw_ne.sum()), "sw_eq": int(sw_eq.sum()), "ns": int(ns_a.sum())}

        y_dum = rng_t.standard_normal(300)
        fits_k = {}
        for fnm, msk, cols in [
            ("prim_ne_both", sw_ne, [("touch_count", tc_a[sw_ne]), ("last_swap_idx", lsi_a[sw_ne])]),
            ("ne_tc", sw_ne, [("touch_count", tc_a[sw_ne])]),
            ("eq_both", sw_eq, [("touch_count", tc_a[sw_eq]), ("last_swap_idx", lsi_a[sw_eq])]),
            ("eq_tc", sw_eq, [("touch_count", tc_a[sw_eq])]),
            ("all_both", sw_a, [("touch_count", tc_a[sw_a]), ("last_swap_idx", lsi_a[sw_a])]),
            ("all_tc", sw_a, [("touch_count", tc_a[sw_a])]),
        ]:
            fr = ols_fit_with_boot(y_dum[msk], cols, rng_t, n_boot=2000)
            fits_k[fnm] = (fr["status"], fr.get("n_boot_skipped_singular", 0))
            if k in (5, 7) and fnm == "prim_ne_both":
                assert fr["status"] == "OK", (k, fnm, fr)
        ols_design_audit[ks] = fits_k

    # Check sparse bootstrap returns DEGENERATE_SPARSE_BOOT without raising
    x_sp = np.zeros(40, dtype=np.float64); x_sp[0] = 1.0  # P(miss) = (39/40)^40 ~= 36.3% >> 5%
    f_sp = ols_fit_with_boot(rng_t.standard_normal(40), [("touch_count", x_sp)], rng_t, n_boot=500)
    assert f_sp["status"] == "DEGENERATE_SPARSE_BOOT" and f_sp["coefs"]["touch_count"]["strictly_lt_zero_ci"] is False

    snap_it = Path.home() / ".cache/huggingface/hub/models--google--gemma-4-E2B-it/snapshots" / REV_E2B_IT
    gtok = AutoTokenizer.from_pretrained(str(snap_it), local_files_only=True)
    _, cand_tids_by_k, _ = iq_mod.build_and_verify_tokenized_items(gtok, all_items)
    _, cids_k, cstr_k, raud = build_reasoning_prompts_and_verify_seams(gtok, all_items, cand_tids_by_k)

    # Richer synthetic live seam check (empty, sentence, newlines, colon, trailing space, unicode arrow)
    mock_tr = [
        [],
        gtok.encode("Alice swaps with Bob, so Alice ends with the key.", add_special_tokens=False),
        gtok.encode("Done.\n", add_special_tokens=False),
        gtok.encode("Step 5:\n\n", add_special_tokens=False),
        gtok.encode("Final state: ", add_special_tokens=False),
        gtok.encode("Alice \u2192 key", add_special_tokens=False),
    ]
    for k in gen_q.K_VALUES:
        ls = check_live_seams_q3(gtok, mock_tr, cstr_k[k][: len(mock_tr)], cids_k[k][: len(mock_tr)], cand_tids_by_k[k])
        assert ls["n_cue_candidate_seam_merges"] == 0

    gcfg_t = GenerationConfig(
        do_sample=False,
        num_beams=1,
        max_new_tokens=MAX_NEW_TOKENS_PRIMARY,
        eos_token_id=[EXPECTED_EOS_ID, EXPECTED_END_OF_TURN_ID],
        pad_token_id=PAD_ID,
        bos_token_id=EXPECTED_BOS_ID,
        use_cache=True,
        return_dict_in_generate=False,
    )
    gcfg_t.validate()

    # Exact OLS recovery + collinearity + exact boundary label + CAP_BOUND + Q3-P2 N/A unit tests
    x1 = rng_t.integers(1, 5, size=200).astype(np.float64)
    x2 = rng_t.integers(0, 7, size=200).astype(np.float64)
    y_syn = 1.0 - 2.0 * x1 + 0.5 * x2 + 0.1 * rng_t.standard_normal(200)
    fit_ok = ols_fit_with_boot(y_syn, [("touch_count", x1), ("last_swap_idx", x2)], rng_t, n_boot=300)
    assert fit_ok["status"] == "OK" and abs(fit_ok["coefs"]["touch_count"]["slope"] - (-2.0)) < 0.05
    assert fit_ok["coefs"]["touch_count"]["strictly_lt_zero_ci"] is True
    fit_col = ols_fit_with_boot(y_syn, [("touch_count", np.full(200, 2.0)), ("last_swap_idx", x2)], rng_t, n_boot=100)
    assert fit_col["status"] == "COLLINEAR_CONSTANT_PREDICTOR" and "predictor_stds" in fit_col

    # Exact non-CAP_BOUND boundaries
    l3_edge = classify_q3_labels_for_k(3, {"ci95_lo_unrounded": 1.0 / 3.0}, 1.0 / 3.0, {"diff_unrounded": 29 / 300.0, "ci95_lo_unrounded": 0.01}, fit_ok, 60, 0, 300, 768)
    assert l3_edge["CAP_BOUND"] is False and l3_edge["WALL_BROKEN"] is False and l3_edge["REASONING_GAIN"] is False
    l3_ok = classify_q3_labels_for_k(3, {"ci95_lo_unrounded": 0.40}, 0.39, {"diff_unrounded": 30 / 300.0, "ci95_lo_unrounded": 0.02}, fit_ok, 61, 0, 300, 768)
    assert l3_ok["CAP_BOUND"] is True and l3_ok["WALL_BROKEN"] is True and l3_ok["REASONING_GAIN"] is True  # True stands!
    l5_ok = classify_q3_labels_for_k(5, {"ci95_lo_unrounded": 0.15}, 0.14, {"diff_unrounded": 0.05, "ci95_lo_unrounded": 0.01}, fit_ok, 10, 0, 300, 768)
    l7_dec = classify_q3_labels_for_k(7, {"ci95_lo_unrounded": 0.10}, 0.09, {"diff_unrounded": 0.12, "ci95_lo_unrounded": 0.04}, fit_ok, 60, 0, 300, 768)
    assert score_referee_q3({"3": l3_ok, "5": l5_ok, "7": l7_dec})["score_str"] == "3/3"

    # CAP_BOUND False -> "not decidable at this cap" and Q3-P2 -> N/A (not a hit!)
    l7_undec = classify_q3_labels_for_k(7, {"ci95_lo_unrounded": 0.10}, 0.09, {"diff_unrounded": 0.05, "ci95_lo_unrounded": 0.01}, fit_ok, 61, 0, 300, 768)
    assert l7_undec["CAP_BOUND"] is True and l7_undec["WALL_BROKEN"] == UNDECIDABLE_LABEL and l7_undec["REASONING_GAIN"] == UNDECIDABLE_LABEL
    sc_na = score_referee_q3({"3": l3_ok, "5": l5_ok, "7": l7_undec})
    assert sc_na["n_matched"] == 2 and sc_na["n_scored"] == 2 and sc_na["n_na"] == 1
    assert sc_na["checks"]["Q3_P2_no_WALL_BROKEN_at_k7_low_conf"]["status"] == "N/A"
    assert sc_na["checks"]["Q3_P2_no_WALL_BROKEN_at_k7_low_conf"]["match"] is None

    # Atomic JSON (allow_nan=False) + atomic NPZ tests
    with tempfile.TemporaryDirectory() as td:
        tp = Path(td) / "q3.json"
        payload = {"ok": True, "raud": raud, "fit": fit_ok, "sc_na": sc_na}
        json.dumps(payload, allow_nan=False)
        old_s2.atomic_write_json(tp, payload)
        assert json.loads(tp.read_text(encoding="utf-8"))["ok"] is True
        npzp = Path(td) / "t.npz"
        h_npz = atomic_savez_compressed(npzp, a=np.array([1, 2, 3], dtype=np.int8))
        assert len(h_npz) == 64 and npzp.exists()

    print(
        f"SELF_TEST_OK: Item Q3 (cap={MAX_NEW_TOKENS_PRIMARY}, cut={COMPANION_CAP_TOKENS}) | "
        f"900/900 static + synthetic live zero cue/object merge | tmpl_sha={TMPL_SPEC_Q3_SHA256} | "
        f"groups={grp_counts} | touch_counts={tc_dists} | ols_18_design={ols_design_audit} | boot_seed={BOOT_SEED_Q3}."
    )


def mode_run(args: argparse.Namespace) -> None:
    import torch
    from transformers import AutoTokenizer

    assert int(args.gen_batch_size) >= 1 and int(args.score_batch_size) >= 1
    assert PAD_ID == EXPECTED_PAD_ID, (PAD_ID, EXPECTED_PAD_ID)

    t0_all = time.time()
    assert platform.system() == "Linux"
    assert torch.cuda.is_available()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")

    assert old_s2.sha256_file(SCRIPT_DIR / "gen_item_q_swap_twins.py") == EXPECTED_GEN_SHA
    assert old_s2.sha256_file(SCRIPT_DIR / "run_exploratory_gemma4_e2b_it_item_q_swap_probe_cuda.py") == EXPECTED_ITEM_Q_SCRIPT_SHA
    iq_p = default_v4_dir() / "exploratory_gemma4_e2b_it_item_q_swap_probe_report.json"
    iq2_p = default_v4_dir() / "exploratory_gemma4_e2b_it_item_q2_suppression_report.json"
    assert old_s2.sha256_file(iq_p) == EXPECTED_ITEM_Q_REPORT_SHA
    assert old_s2.sha256_file(iq2_p) == EXPECTED_ITEM_Q2_REPORT_SHA
    iq_rep = json.loads(iq_p.read_text(encoding="utf-8"))
    iq2_rep = json.loads(iq2_p.read_text(encoding="utf-8"))

    out_dir = default_out_dir()
    out_dir.mkdir(parents=True, exist_ok=True)
    rep_path = Path(args.report_path) if args.report_path else default_report_path()

    all_items, gmeta = gen_q.generate_all_twins(SEED_GEN, SEED_SPLIT, gen_q.N_PER_K, gen_q.N_TRAIN, default_bbh_dir())
    for k in gen_q.K_VALUES:
        ks = str(k)
        assert len(all_items[k]) == 300
        assert gmeta["per_k"][ks]["item_list_sha256"] == iq_rep["generator_metadata"]["per_k"][ks]["item_list_sha256"]
        assert gmeta["per_k"][ks]["train_indices"] == iq_rep["generator_metadata"]["per_k"][ks]["train_indices"]
        assert gmeta["per_k"][ks]["test_indices"] == iq_rep["generator_metadata"]["per_k"][ks]["test_indices"]

    snap_it = Path.home() / ".cache/huggingface/hub/models--google--gemma-4-E2B-it/snapshots" / REV_E2B_IT
    gtok = AutoTokenizer.from_pretrained(str(snap_it), local_files_only=True)
    nr_seqs_by_k, cand_tids_by_k, nr_tok_audit = iq_mod.build_and_verify_tokenized_items(gtok, all_items)
    cot_prompts_by_k, cues_ids_by_k, cues_str_by_k, cot_tok_audit = build_reasoning_prompts_and_verify_seams(
        gtok, all_items, cand_tids_by_k
    )

    print(
        f"[MODEL] Loading untouched google/gemma-4-E2B-it@{REV_E2B_IT[:12]} "
        f"(TF32=False, 0 training, primary_cap={MAX_NEW_TOKENS_PRIMARY}, companion_cut={COMPANION_CAP_TOKENS})...",
        flush=True,
    )
    model, lm, layers, _norm, lm_head, softcap = gc_mod.load_base_model(snap_it, "gemma4")
    for p in model.parameters():
        p.requires_grad_(False)
    model.eval()
    gp_mod.set_gemma_attn_impl(model, "sdpa")
    assert getattr(lm_head, "bias", None) is None
    dev = lm_head.weight.device
    W_lm_f32 = lm_head.weight.detach().float()
    sc_val = float(softcap)
    assert abs(sc_val - 30.0) < 1e-6

    nr_lsm_by_k: dict[int, np.ndarray] = {}
    nr_mass_by_k: dict[int, np.ndarray] = {}
    cot768_lsm_by_k: dict[int, np.ndarray] = {}
    cot768_mass_by_k: dict[int, np.ndarray] = {}
    cot768_trunc_by_k: dict[int, np.ndarray] = {}
    cot768_se_by_k: dict[int, np.ndarray] = {}
    cot768_rlen_by_k: dict[int, np.ndarray] = {}
    cot384_lsm_by_k: dict[int, np.ndarray] = {}
    cot384_mass_by_k: dict[int, np.ndarray] = {}
    cot384_trunc_by_k: dict[int, np.ndarray] = {}
    cot384_se_by_k: dict[int, np.ndarray] = {}
    cot384_rlen_by_k: dict[int, np.ndarray] = {}
    live_seam_768_by_k: dict[str, dict[str, int]] = {}
    live_seam_384_by_k: dict[str, dict[str, int]] = {}
    parity_checks: dict[str, Any] = {}
    bs1_cot_parity: dict[str, Any] = {}

    for k in gen_q.K_VALUES:
        ks = str(k)
        items = all_items[k]
        te_ix = np.asarray(gmeta["per_k"][ks]["test_indices"], dtype=np.int64)
        gids = [int(it["final_obj_id"]) for it in items]
        final_all = np.asarray(gids, dtype=np.int64)
        start_all = np.asarray([int(it["start_obj_id"]) for it in items], dtype=np.int64)
        tc_arr = np.asarray([item_touch_stats(it)[0] for it in items], dtype=np.int64)

        # No-reasoning exact baseline reusing iq_mod._forward_eval_k (matches Item Q & Q2 identically)
        ur = iq_mod._forward_eval_k(
            lm, layers, W_lm_f32, sc_val, nr_seqs_by_k[k], cand_tids_by_k[k], gids, dev, capture_residuals=False
        )
        nr_lsm = np.asarray(ur["raw_k_lsm"], dtype=np.float64)
        del ur
        nr_mass = compute_opt_mass(nr_lsm)
        # Repeatability + cross-check our right-padded scorer against iq_mod._forward_eval_k on 8 items
        rp_8, _ = score_k_objects_batched(lm, W_lm_f32, sc_val, nr_seqs_by_k[k][:8], cand_tids_by_k[k], 8, dev)
        rp_8_b, _ = score_k_objects_batched(lm, W_lm_f32, sc_val, nr_seqs_by_k[k][:8], cand_tids_by_k[k], 8, dev)
        assert float(np.max(np.abs(rp_8 - rp_8_b))) == 0.0
        nr_vs_rp_diff = float(np.max(np.abs(rp_8 - nr_lsm[:8])))
        if nr_vs_rp_diff >= 5e-2:
            print(f"  [WARN k={k}] rightpad vs iq_forward 8-item max_abs={nr_vs_rp_diff:.3e}", flush=True)
        assert nr_vs_rp_diff < 0.25, (k, nr_vs_rp_diff)
        del rp_8, rp_8_b

        nr_lsm_by_k[k] = nr_lsm
        nr_mass_by_k[k] = nr_mass

        # Full parity verification against Item Q (all300 + test150) & Item Q2 (all L34 subgroups!)
        pred_nr = np.argmax(nr_lsm, axis=1)
        nr_acc_all = float(np.mean(pred_nr == final_all))
        nr_acc_te = float(np.mean(pred_nr[te_ix] == final_all[te_ix]))
        q_acc_all = float(iq_rep["untouched_output_by_k"][ks]["all_n300"]["acc"])
        q_acc_te = float(iq_rep["untouched_output_by_k"][ks]["probe_test_n150"]["acc"])
        assert abs(nr_acc_all - q_acc_all) < 1e-5, (k, nr_acc_all, q_acc_all)
        assert abs(nr_acc_te - q_acc_te) < 1e-5, (k, nr_acc_te, q_acc_te)

        m_nr = compute_start_margin(nr_lsm, start_all)
        eq_m = final_all == start_all
        ne_m = ~eq_m
        sw_eq_m = eq_m & (tc_arr >= 1)
        ns_eq_m = eq_m & (tc_arr == 0)
        q2_l34 = iq2_rep["part_a_start_suppression_logit_lens_19_34"][ks]["layers_19_34"]["34"]["all_n300"]
        sub_diffs: dict[str, float] = {}
        for skey, smask in [
            ("final_eq_start", eq_m),
            ("final_ne_start", ne_m),
            ("final_eq_start_swapped", sw_eq_m),
        ]:
            ref_v = float(q2_l34[skey]["mean"])
            obs_v = float(m_nr[smask].mean())
            d_v = abs(obs_v - ref_v)
            assert d_v < 2e-4, (k, skey, obs_v, ref_v, d_v)
            sub_diffs[skey] = float(f"{d_v:.3e}")
        if k in (5, 7):
            ref_ns = float(q2_l34["final_eq_start_never_swapped"]["mean"])
            obs_ns = float(m_nr[ns_eq_m].mean())
            d_ns = abs(obs_ns - ref_ns)
            assert d_ns < 2e-4, (k, "final_eq_start_never_swapped", obs_ns, ref_ns, d_ns)
            sub_diffs["final_eq_start_never_swapped"] = float(f"{d_ns:.3e}")

        # Reasoning arm: greedy max_new_tokens=768 + raw [:384] cut (in-RAM token IDs only!)
        tg = time.time()
        dual = generate_greedy_traces_dual_cap(
            model, cot_prompts_by_k[k], int(args.gen_batch_size), MAX_NEW_TOKENS_PRIMARY, COMPANION_CAP_TOKENS, dev
        )
        tr_768 = dual["primary"].pop("traces")
        tr_384 = dual["companion"].pop("traces")
        live_seam_768_by_k[ks] = check_live_seams_q3(gtok, tr_768, cues_str_by_k[k], cues_ids_by_k[k], cand_tids_by_k[k])
        live_seam_384_by_k[ks] = check_live_seams_q3(gtok, tr_384, cues_str_by_k[k], cues_ids_by_k[k], cand_tids_by_k[k])

        full_768 = [cot_prompts_by_k[k][i] + tr_768[i] + cues_ids_by_k[k][i] for i in range(len(items))]
        full_384 = [cot_prompts_by_k[k][i] + tr_384[i] + cues_ids_by_k[k][i] for i in range(len(items))]
        del tr_768, tr_384  # freed immediately; NEVER stored on disk!

        lsm_768, mass_768 = score_k_objects_batched(
            lm, W_lm_f32, sc_val, full_768, cand_tids_by_k[k], int(args.score_batch_size), dev
        )
        lsm_384, mass_384 = score_k_objects_batched(
            lm, W_lm_f32, sc_val, full_384, cand_tids_by_k[k], int(args.score_batch_size), dev
        )

        # Verify batch_size=1 readout parity on 4 mixed-length CoT sequences at k=3
        if k == 3:
            len_ord = sorted(range(len(full_768)), key=lambda i: len(full_768[i]))
            pick = [len_ord[0], len_ord[100], len_ord[200], len_ord[-1]]
            b1_lsm, _ = score_k_objects_batched(lm, W_lm_f32, sc_val, [full_768[i] for i in pick], cand_tids_by_k[k], 1, dev)
            b1_diff = float(np.max(np.abs(b1_lsm - lsm_768[pick])))
            b1_mean_diff = float(np.mean(np.abs(b1_lsm - lsm_768[pick])))
            b1_pred_agree = int(np.sum(np.argmax(b1_lsm, axis=1) == np.argmax(lsm_768[pick], axis=1)))
            if b1_diff >= 5e-2:
                print(f"  [WARN k=3] CoT batched vs bs=1 max_abs={b1_diff:.3e} mean_abs={b1_mean_diff:.3e}", flush=True)
            assert b1_diff < 0.25, f"CoT batched vs bs=1 drift too large: {b1_diff}"
            bs1_cot_parity = {
                "k": 3,
                "n_items": len(pick),
                "seq_lens": [len(full_768[i]) for i in pick],
                "max_abs_lsm_diff": float(f"{b1_diff:.3e}"),
                "mean_abs_lsm_diff": float(f"{b1_mean_diff:.3e}"),
                "argmax_agree": b1_pred_agree,
            }
            del b1_lsm

        # Verify consistency on items that stopped <= 384 (identical sequence in full_768 and full_384)
        nt384 = dual["companion"]["trunc"] == 0
        if int(nt384.sum()) > 0:
            same_seq_diff = float(np.max(np.abs(lsm_768[nt384] - lsm_384[nt384])))
            same_seq_mean = float(np.mean(np.abs(lsm_768[nt384] - lsm_384[nt384])))
            same_seq_agree = int(np.sum(np.argmax(lsm_768[nt384], axis=1) == np.argmax(lsm_384[nt384], axis=1)))
        else:
            same_seq_diff = 0.0
            same_seq_mean = 0.0
            same_seq_agree = 0
        if same_seq_diff >= 5e-2:
            print(f"  [WARN k={k}] 768 vs 384 non-trunc max_abs={same_seq_diff:.3e} mean_abs={same_seq_mean:.3e}", flush=True)
        assert same_seq_diff < 0.25, (k, same_seq_diff)

        del full_768, full_384
        cot768_lsm_by_k[k] = lsm_768
        cot768_mass_by_k[k] = mass_768
        cot768_trunc_by_k[k] = dual["primary"]["trunc"]
        cot768_se_by_k[k] = dual["primary"]["stop_at_exact_cap"]
        cot768_rlen_by_k[k] = dual["primary"]["rlen"]

        cot384_lsm_by_k[k] = lsm_384
        cot384_mass_by_k[k] = mass_384
        cot384_trunc_by_k[k] = dual["companion"]["trunc"]
        cot384_se_by_k[k] = dual["companion"]["stop_at_exact_cap"]
        cot384_rlen_by_k[k] = dual["companion"]["rlen"]
        del dual

        acc_768 = float(np.mean(np.argmax(lsm_768, axis=1) == final_all))
        acc_384 = float(np.mean(np.argmax(lsm_384, axis=1) == final_all))
        parity_checks[f"k{k}"] = {
            "nr_acc_all300": round(nr_acc_all, 6),
            "item_q_acc_all300": q_acc_all,
            "diff_all300_vs_item_q": round(nr_acc_all - q_acc_all, 6),
            "nr_acc_test150": round(nr_acc_te, 6),
            "item_q_acc_test150": q_acc_te,
            "diff_test150_vs_item_q": round(nr_acc_te - q_acc_te, 6),
            "item_q2_L34_margin_max_abs_diffs": sub_diffs,
            "rightpad_vs_iq_forward_8items_max_abs": float(f"{nr_vs_rp_diff:.3e}"),
            "rightpad_repeat_zero_diff": 0.0,
            "same_trace_768_vs_384_non_trunc_max_abs": float(f"{same_seq_diff:.3e}"),
            "same_trace_768_vs_384_non_trunc_mean_abs": float(f"{same_seq_mean:.3e}"),
            "same_trace_768_vs_384_argmax_agree": same_seq_agree,
            "n_non_trunc_384": int(nt384.sum()),
        }
        print(
            f"  [k={k}] nr={nr_acc_all:.4f} (Q={q_acc_all:.4f}) | "
            f"cot384={acc_384:.4f} (tr={cot384_trunc_by_k[k].mean():.3f}) | "
            f"cot768={acc_768:.4f} (tr={cot768_trunc_by_k[k].mean():.3f}, len={cot768_rlen_by_k[k].mean():.1f}, mass={mass_768.mean():.3f}) "
            f"({time.time()-tg:.1f}s)",
            flush=True,
        )

    # Unload GPU cleanly (< 128 MB residual VRAM)
    del W_lm_f32, lm_head, _norm, layers, lm, model
    gc.collect()
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    resid_mb = round(torch.cuda.memory_allocated() / (1024.0 * 1024.0), 2)
    assert resid_mb < 128.0, f"Residual VRAM {resid_mb} MB >= 128 MB"

    # Statistical analysis (boot_seed = 20262809, 10k reps; fixed order: primary 768 -> part_b -> 384 companion)
    rng = np.random.default_rng(BOOT_SEED_Q3)
    part_a_768: dict[str, Any] = {}
    part_a_384: dict[str, Any] = {}
    paired_768_vs_384: dict[str, Any] = {}
    part_b: dict[str, Any] = {}
    labels_768: dict[str, dict[str, Any]] = {}
    labels_384: dict[str, dict[str, Any]] = {}
    saved_npz: dict[str, dict[str, Any]] = {}

    for k in gen_q.K_VALUES:
        ks = str(k)
        items = all_items[k]
        n = len(items)
        te_ix = np.asarray(gmeta["per_k"][ks]["test_indices"], dtype=np.int64)
        start_all = np.asarray([int(it["start_obj_id"]) for it in items], dtype=np.int64)
        final_all = np.asarray([int(it["final_obj_id"]) for it in items], dtype=np.int64)
        tc_lsi = [item_touch_stats(it) for it in items]
        tc_arr = np.asarray([x[0] for x in tc_lsi], dtype=np.int64)
        lsi_arr = np.asarray([x[1] for x in tc_lsi], dtype=np.int64)

        eq_all = final_all == start_all
        ne_all = ~eq_all
        ns_all = tc_arr == 0
        assert np.all(eq_all[ns_all])
        sw_all = tc_arr >= 1
        sw_eq = eq_all & sw_all
        sw_ne = ne_all & sw_all
        assert int(sw_ne.sum()) == int(ne_all.sum()) and int(sw_ne.sum()) > 0
        assert int(ns_all.sum()) + int(sw_eq.sum()) == int(eq_all.sum()) and int(sw_eq.sum()) > 0

        pred_nr = np.argmax(nr_lsm_by_k[k], axis=1)
        ok_nr = (pred_nr == final_all).astype(np.float64)
        m_nr = compute_start_margin(nr_lsm_by_k[k], start_all)

        # Primary 768 block
        blk768, bm_sw_eq_768, cp_lo_768, ok_768, m_768 = _summarize_cap_arm(
            k, MAX_NEW_TOKENS_PRIMARY, items, te_ix, start_all, final_all, eq_all, ne_all, ns_all, sw_eq,
            pred_nr, ok_nr, m_nr, nr_mass_by_k[k],
            cot768_lsm_by_k[k], cot768_mass_by_k[k], cot768_trunc_by_k[k], cot768_se_by_k[k], cot768_rlen_by_k[k],
            live_seam_768_by_k[ks], rng,
        )
        part_a_768[ks] = blk768

        # Part (b): touch_count regressions on no-reasoning L34 margin m
        tc_f = tc_arr.astype(np.float64)
        lsi_f = lsi_arr.astype(np.float64)
        ols_prim = ols_fit_with_boot(m_nr[sw_ne], [("touch_count", tc_f[sw_ne]), ("last_swap_idx", lsi_f[sw_ne])], rng)
        ols_ne_tc = ols_fit_with_boot(m_nr[sw_ne], [("touch_count", tc_f[sw_ne])], rng)
        ols_eq_both = ols_fit_with_boot(m_nr[sw_eq], [("touch_count", tc_f[sw_eq]), ("last_swap_idx", lsi_f[sw_eq])], rng)
        ols_eq_tc = ols_fit_with_boot(m_nr[sw_eq], [("touch_count", tc_f[sw_eq])], rng)
        ols_all_both = ols_fit_with_boot(m_nr[sw_all], [("touch_count", tc_f[sw_all]), ("last_swap_idx", lsi_f[sw_all])], rng)
        ols_all_tc = ols_fit_with_boot(m_nr[sw_all], [("touch_count", tc_f[sw_all])], rng)

        # Companion 384-cut block + paired 768 vs 384 comparison
        blk384, bm_sw_eq_384, cp_lo_384, ok_384, m_384 = _summarize_cap_arm(
            k, COMPANION_CAP_TOKENS, items, te_ix, start_all, final_all, eq_all, ne_all, ns_all, sw_eq,
            pred_nr, ok_nr, m_nr, nr_mass_by_k[k],
            cot384_lsm_by_k[k], cot384_mass_by_k[k], cot384_trunc_by_k[k], cot384_se_by_k[k], cot384_rlen_by_k[k],
            live_seam_384_by_k[ks], rng,
        )
        part_a_384[ks] = blk384
        paired_768_vs_384[ks] = {
            "all_n300": paired_boot_diff(ok_768, ok_384, rng, label_a="cot768", label_b="cot384"),
            "swapped_final_eq_start": paired_boot_diff(ok_768[sw_eq], ok_384[sw_eq], rng, label_a="cot768", label_b="cot384"),
            "final_ne_start": paired_boot_diff(ok_768[ne_all], ok_384[ne_all], rng, label_a="cot768", label_b="cot384"),
        }

        by_tc_table: dict[str, Any] = {}
        for tval in sorted({int(x) for x in tc_arr}):
            tm = tc_arr == tval
            by_tc_table[str(tval)] = {
                "n_all": int(tm.sum()),
                "n_eq_start": int((tm & eq_all).sum()),
                "n_ne_start": int((tm & ne_all).sum()),
                "nr_mean_m_all": round(float(m_nr[tm].mean()), 5),
                "nr_mean_m_ne": round(float(m_nr[tm & ne_all].mean()), 5) if int((tm & ne_all).sum()) > 0 else None,
                "nr_mean_m_eq": round(float(m_nr[tm & eq_all].mean()), 5) if int((tm & eq_all).sum()) > 0 else None,
                "nr_frac_m_gt_0": round(float(np.mean(m_nr[tm] > 0.0)), 5),
                "nr_acc": round(float(ok_nr[tm].mean()), 5),
                "cot384_acc": round(float(ok_384[tm].mean()), 5),
                "cot768_acc": round(float(ok_768[tm].mean()), 5),
            }

        part_b[ks] = {
            "last_swap_idx_convention": "0-based in 0..k-1 (-1 if never swapped; excluded from all OLS fits)",
            "primary_swapped_final_ne_start_tc_plus_last_idx": ols_prim,
            "companion_swapped_final_ne_start_tc_only": ols_ne_tc,
            "companion_swapped_final_eq_start_tc_plus_last_idx": ols_eq_both,
            "companion_swapped_final_eq_start_tc_only": ols_eq_tc,
            "companion_all_swapped_pooled_tc_plus_last_idx": ols_all_both,
            "companion_all_swapped_pooled_tc_only": ols_all_tc,
            "mean_touch_count_by_group": {
                "swapped_final_eq_start": round(float(tc_f[sw_eq].mean()), 4),
                "swapped_final_ne_start": round(float(tc_f[sw_ne].mean()), 4),
                "never_swapped": 0.0 if int(ns_all.sum()) > 0 else None,
            },
            "mean_last_swap_idx_by_group": {
                "swapped_final_eq_start": round(float(lsi_f[sw_eq].mean()), 4),
                "swapped_final_ne_start": round(float(lsi_f[sw_ne].mean()), 4),
            },
            "per_touch_count_table": by_tc_table,
        }

        # Save numeric-only per-item arrays atomically (zero text, zero token IDs!)
        npz_name = f"item_q3_scores_k{k}.npz"
        npz_path = out_dir / npz_name
        npz_sha = atomic_savez_compressed(
            npz_path,
            touch_count=tc_arr,
            last_swap_idx=lsi_arr,
            final_eq_start=eq_all.astype(np.int8),
            ok_nr=ok_nr.astype(np.int8),
            ok_cot768=ok_768.astype(np.int8),
            ok_cot384=ok_384.astype(np.int8),
            margin_nr=m_nr,
            margin_cot768=m_768,
            margin_cot384=m_384,
            trunc_cot768=cot768_trunc_by_k[k],
            trunc_cot384=cot384_trunc_by_k[k],
            stop_exact_cot768=cot768_se_by_k[k],
            stop_exact_cot384=cot384_se_by_k[k],
            rlen_cot768=cot768_rlen_by_k[k],
            rlen_cot384=cot384_rlen_by_k[k],
            opt_mass_nr=nr_mass_by_k[k],
            opt_mass_cot768=cot768_mass_by_k[k],
            opt_mass_cot384=cot384_mass_by_k[k],
        )
        saved_npz[ks] = {"basename": npz_name, "bytes": npz_path.stat().st_size, "sha256": npz_sha}

        lbl768 = classify_q3_labels_for_k(
            k, bm_sw_eq_768, cp_lo_768, blk768["all_n300"]["paired_boot_cot_minus_noreason"], ols_prim,
            int(cot768_trunc_by_k[k].sum()), int(cot768_se_by_k[k].sum()), n, MAX_NEW_TOKENS_PRIMARY,
        )
        lbl384 = classify_q3_labels_for_k(
            k, bm_sw_eq_384, cp_lo_384, blk384["all_n300"]["paired_boot_cot_minus_noreason"], ols_prim,
            int(cot384_trunc_by_k[k].sum()), int(cot384_se_by_k[k].sum()), n, COMPANION_CAP_TOKENS,
        )
        labels_768[ks] = lbl768
        labels_384[ks] = lbl384

        sl_str = (
            f"{ols_prim['coefs']['touch_count']['slope']:+.3f} {ols_prim['coefs']['touch_count']['boot_ci95']}"
            if ols_prim["status"] == "OK"
            else ols_prim["status"]
        )
        sw768 = blk768["swapped_final_eq_start"]
        all768 = blk768["all_n300"]
        print(
            f"  [Q3 k={k} cap=768] active={lbl768['active_labels']} undec={lbl768['undecidable_labels']} | "
            f"all300 {all768['noreason_acc']:.3f}->{all768['cot_acc']:.3f} "
            f"(d={all768['paired_boot_cot_minus_noreason']['diff_cot_minus_noreason']:+.3f}, tr={lbl768['truncation_rate_all']:.3f}) | "
            f"sw_eq(n={sw768['n']}) {sw768['noreason_acc']:.3f}->{sw768['cot_acc']:.3f} "
            f"CI={sw768['cot_boot_ci95']} (1/k={1/k:.3f}, tr={sw768['truncation']['truncation_rate']:.3f}) | "
            f"tc_slope={sl_str}",
            flush=True,
        )

    ref_sc = score_referee_q3(labels_768)

    report = {
        "status": "OK",
        "experiment": "item_q3_swap_twins_reasoning_and_touch_count",
        "authority_ref": "AUTHOR'S NOTE 2026-12-08 11:58 PT + AMENDMENT 12:15 PT Item Q3",
        "model_chat": f"google/gemma-4-E2B-it@{REV_E2B_IT}",
        "disclaimer": (
            "Exploratory forward-only diagnostic on untouched model using exact Item Q non-BBH twins "
            "(0 training, 0 paper/ diffs, zero raw text stored)."
        ),
        "zero_text_stored": True,
        "code_executed": False,
        "allow_tf32": False,
        "seeds": {"seed_gen": SEED_GEN, "seed_split": SEED_SPLIT, "boot_seed_q3": BOOT_SEED_Q3, "n_boot": N_BOOT},
        "last_swap_idx_convention": "0-based in 0..k-1 (-1 if never swapped)",
        "wall_broken_primary_ci": "10,000-rep percentile bootstrap 95% CI (unrounded Clopper-Pearson & Wilson logged alongside)",
        "template_spec": TMPL_SPEC_Q3,
        "template_spec_json": TMPL_SPEC_Q3_JSON,
        "template_spec_sha256": TMPL_SPEC_Q3_SHA256,
        "upstream_hashes": {
            "generator_fc971fd3": EXPECTED_GEN_SHA,
            "item_q_script": EXPECTED_ITEM_Q_SCRIPT_SHA,
            "item_q_report": EXPECTED_ITEM_Q_REPORT_SHA,
            "item_q2_report": EXPECTED_ITEM_Q2_REPORT_SHA,
        },
        "numeric_score_arrays_npz": saved_npz,
        "tokenizer_seam_audit": {"no_reasoning": nr_tok_audit, "reasoning_static": cot_tok_audit},
        "parity_vs_item_q_and_q2": parity_checks,
        "cot_batched_vs_bs1_parity": bs1_cot_parity,
        "labels_by_k": labels_768,
        "labels_by_k_384_companion": labels_384,
        "referee_scorecard_1158pt_amended_1215pt": ref_sc,
        "part_a_reasoning_768_primary": part_a_768,
        "part_a_reasoning_384_cut_companion": part_a_384,
        "part_a_paired_768_minus_384": paired_768_vs_384,
        "part_b_touch_count_regressions": part_b,
        "env": {"python": platform.python_version()},
        "post_unload_vram_mb": resid_mb,
        "elapsed_sec": round(time.time() - t0_all, 2),
        "script_sha256": old_s2.sha256_file(Path(__file__)),
    }
    # Explicit NaN/Inf ban before atomic disk write
    json.dumps(report, allow_nan=False)
    rep_path.parent.mkdir(parents=True, exist_ok=True)
    old_s2.atomic_write_json(rep_path, report)
    rep_sha = old_s2.sha256_file(rep_path)
    print(
        f"\n[DONE ITEM Q3] {rep_path.name} ({rep_path.stat().st_size} B, SHA={rep_sha}) "
        f"in {report['elapsed_sec']:.1f}s | ref={ref_sc['score_str']} | "
        f"post_vram={resid_mb:.2f} MB",
        flush=True,
    )


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="Item Q3: swap twins with reasoning (768 primary + 384 cut) + touch-count check (11:58 + 12:15 PT)."
    )
    ap.add_argument("--mode", choices=("self_test", "run"), required=True)
    ap.add_argument("--gen-batch-size", type=int, default=GEN_BATCH_SIZE)
    ap.add_argument("--score-batch-size", type=int, default=SCORE_BATCH_SIZE)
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
