#!/usr/bin/env python3
"""
Exploratory Pre-Commit — "Shape Down a Size Ladder" (Qwen3-0.6B/1.7B/4B/8B/14B-Base)
Forward Passes Only, Zero Training, bf16, TF32 OFF.

Authority: AUTHOR'S REPLY (2026-12-04 ~11:20 PT), queued strictly AFTER Pillar 3 items on dreamer
(<=8B) and as Item 5 on the existing approved Colab G4 session (14B-Base, after Items 1->2->3->4).
Zero Mac Studio compute jobs. Zero paper/ edits.

Pre-Committed Design (LOCKED BEFORE ANY CAPTURE):
  Models (all ungated, shared 151,936-vocab Qwen3 tokenizer, native bf16, TF32 strictly OFF):
    - qwen3_0p6b_base : Qwen/Qwen3-0.6B-Base (28 layers, d=1024; depths 15/30/50/70/85% -> [4, 8, 14, 19, 23])
    - qwen3_1p7b_base : Qwen/Qwen3-1.7B-Base (28 layers, d=2048; depths 15/30/50/70/85% -> [4, 8, 14, 19, 23])
    - qwen3_4b_base   : Qwen/Qwen3-4B-Base   (36 layers, d=2560; depths 15/30/50/70/85% -> [5, 10, 18, 24, 30])
    - qwen3_8b_base   : Qwen/Qwen3-8B-Base   (36 layers, d=4096; depths 15/30/50/70/85% -> [5, 10, 18, 24, 30])
    - qwen3_14b_base  : Qwen/Qwen3-14B-Base  (40 layers, d=5120; depths 15/30/50/70/85% -> [6, 12, 20, 27, 33])

  Part 1 — Native Ladder:
    - Corpus: repo's existing public `bench/archetypes/fluent/plato/passages.jsonl`
      (SHA-256 `bddc080b0e4c9084f34924135c3af6877584f178f1e6c2c4d33af74a6d160c60`, 3,598 passages).
    - Deterministic 2,000-passage stratified sample: exact 500 per domain (myth, gut, proc, chat),
      seed=20261204; deterministic 1,600 train / 400 held-out test split (400 / 100 per domain),
      seed=20261205.
    - Exact B=1 unpadded forward passes, max_tokens=256 (Qwen3 has bos_token=None, add_bos=False).
    - Captures per passage in the same forward pass:
        (a) `passage_mean` [2000, 5, d]: mean over all passage tokens (primary for Step 1 passage metrics).
        (b) `tok4` [2000, 4, 5, d]: 4 aligned single-token positions at 25/50/75/100% of each passage
            (6,400 train tokens > d_14B=5,120 -> full-rank single-token Ridge translation for Step 2,
            strictly passage-grouped inside the 1,600 train passages).
    - Metrics (float64, fit strictly on 1,600 train, scored on 400 held-out test):
        * Regularized whitened linear CKA on top-k=256 train-fitted PCA eigenspaces (plus k=64, 128
          and unwhitened CKA diagnostics), per depth (15/30/50/70/85%) + full 5x5 cross-depth CKA.
        * Left-out R^2 (both variance-weighted R^2_frob and equal-direction whitened R^2) for each
          smaller model predicting 14B's top-k=256 PCA shape via 5-fold inner-CV Ridge.
        * Shuffled floor: 200 test-row permutations + 10 train-shuffled Ridge refits + 1,000 paired
          bootstrap draws for 95% CIs.

  Part 2 — Edit Down (+1 Running-Value Intervention):
    - Public synthetic two-chain interleaved arithmetic reasoning chains (L=3 per chain, non-alternating
      interleave, 4 fixed few-shot examples, disjoint 2-letter variables from T1c VAR_POOL).
    - Prompt ends strictly at the final step's pre-value space token `" = "` (Qwen3 token `' '`,
      100% constant across all prompts, zero sign/token leakage).
    - Contrast pairs (N_fit=200 pairs, seed=20261210): (x_0, x_1) differ ONLY in the asked chain's
      running value shifted by exact +1 (initial v_0 and intermediate value each +1; all values on
      x_0 strictly in {1..8} with final answer y_0 in {1..7}, so x_1 values are in {2..9} with
      y_1 = y_0 + 1 in {2..8}; 100% single-token positive digits, exact identical token lengths and
      identical distractor chain & final step prefix).
    - Secondary distractor-chain control (N_ctrl=100 pairs, seed=20261215): shift ONLY the unasked
      distractor chain by +1 (asked chain untouched) to verify asked-value specificity.
    - Held-out chains (N_val=100 validation for alpha selection, seed=20261220; N_test=200 locked
      final test chains, seed=20261221; 0 overlap with fit/few-shot; y_gold in {1..7}).
    - Value layer selection (strictly on N_fit=200 pairs, zero held-out look):
        * `d_star` in {15, 30, 50, 70, 85}% maximizing 5-fold CV running-value Ridge R^2 on 14B x_0
          (tie-breaker: highest mean-difference SNR ||mu_delta|| / SE).
        * Lined-up layer for each smaller model m: `argmax_{d' in grid} whitened_CKA_train(m@d', 14B@d_star)`
          computed strictly on Step-1 train passages (matched relative depth `d_star` also reported if distinct).
    - Translation maps (fitted strictly on Step-1 train passage `tok4` 6,400 aligned states via 5-fold
      passage-grouped CV Ridge; `passage_mean` maps also reported as secondary diagnostic):
        * Direct  : v_direct   = delta_h_14B @ W_{14->0.6}
        * Stepwise: v_stepwise = delta_h_14B @ W_{14->8} @ W_{8->4} @ W_{4->1.7} @ W_{1.7->0.6}
        * Ceiling : v_native   = mean(h_0.6B(x_1) - h_0.6B(x_0)) on N_fit=200 pairs at lined-up layer.
        * Random  : K=20 independent isotropic unit vectors in R^1024 (seed=20261230), matched in exact
          L2 norm at every sweep strength.
    - Intervention inside Qwen3-0.6B-Base (at its lined-up layer, added at the final pre-value token
      position only):
        * Strength grid alpha in {0.25, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 8.0} * ||v_native||_2.
        * Best alpha* per method selected strictly on N_val=100; locked evaluation on N_test=200.
        * Metric: `move_plus1_rate` = share of N_test=200 chains where greedy parsed integer answer
          shifts from y_base to y_base + 1 (also reporting baseline-correct subset, -1/0/other/invalid
          rates, and -alpha* sign-flip symmetry check).
    - Locked Author's Reading (2026-12-04 ~11:20 PT, UNCHANGED):
        * "the edit survives the trip down": `rate(translated) >= 2.0 * rate(random_at_same_alpha)` AND
          95% paired-bootstrap CI of `rate(translated) - rate(random_at_same_alpha)` strictly > 0.
        * "stepwise beats direct": 95% CI of `rate(stepwise)` clears `rate(direct)`'s CI
          (`ci95_lo(stepwise) > ci95_hi(direct)` reported alongside paired-difference 95% CI > 0).

  Dated Amendment (AUTHOR'S REPLY 2026-12-04 ~12:15 PT, BEFORE ANY GPU CAPTURE; locked reading unchanged):
    1. Secondary Specificity Controls (reported beside locked isotropic random control at each method's alpha*):
        (a) K=20 covariance-matched random directions in 0.6B drawn from N(0, Sigma) of its own fit-split
            chain states (`fit_x0`) at the lined-up layer, unit-normalized, exact equal norm.
        (b) Translated distractor direction: direct and stepwise maps applied to the 14B mean of the 100
            unasked +1 control pairs (`ctrl_xd1 - ctrl_x0` at 14B's value layer), exact equal norm.
        Report `move_plus1_rate` and `other_move_rate` (= 1 - unchanged - move_plus1) for each.
        Secondary reading: "the edit is specific" iff asked direction's +1 rate exceeds BOTH (a) and (b)
        with paired 95% bootstrap CI strictly > 0.
    2. Secondary Domain-Matched Translator:
        Direct and stepwise Ridge maps also fitted on all target-chain token-aligned positions of the 200
        fit-split `x_0` chains (strictly after constant few-shot prefix, ~18,000 aligned tokens across the
        shared Qwen3 tokenizer, 5-fold chain-grouped CV), with identical intervention, locked readings, and
        specificity controls reported beside the prose-fitted maps.
    3. Author's Prediction (stated before any capture):
        "stepwise will not beat direct for linear maps."
"""
from __future__ import annotations

import argparse
from collections import Counter
import gc
import hashlib
import json
import math
from pathlib import Path
import re
import sys
import time
from typing import Any

import numpy as np

# ---------------------------------------------------------------------------
# Locked Constants & Provenance
# ---------------------------------------------------------------------------
EXPECTED_PASSAGES_SHA256 = "bddc080b0e4c9084f34924135c3af6877584f178f1e6c2c4d33af74a6d160c60"
DEPTH_PCTS = (15, 30, 50, 70, 85)
DOMAINS = ("myth", "gut", "proc", "chat")
N_PER_DOMAIN = 500           # 2,000 total passages
N_TRAIN_PER_DOMAIN = 400     # 1,600 train passages
N_TEST_PER_DOMAIN = 100      #   400 test passages
MAX_PASSAGE_TOKENS = 256
TOK4_FRACS = (0.25, 0.50, 0.75, 1.00)

SEED_PASSAGE_SAMPLE = 20261204
SEED_PASSAGE_SPLIT = 20261205
SEED_SHUFFLE_FLOOR = 20261206
SEED_BOOT_STEP1 = 20261207
SEED_CHAINS_FEWSHOT = 20261209
SEED_CHAINS_FIT = 20261210
SEED_CHAINS_CTRL = 20261215
SEED_CHAINS_VAL = 20261220
SEED_CHAINS_TEST = 20261221
SEED_RANDOM_DIRS = 20261230
SEED_BOOT_STEP2 = 20261231
SEED_COV_RAND_DIRS = 20261232
AUTHOR_PREDICTION_1215PT = "stepwise will not beat direct for linear maps"

TOP_K_PRIMARY = 256
TOP_K_DIAGNOSTICS = (64, 128, 256)
WHITEN_REG_FRAC = 1e-2
RIDGE_ALPHA_MULTS = (1e-3, 1e-2, 1e-1, 1.0, 1e1, 1e2, 1e3)
N_SHUFFLES_TEST = 200
N_SHUFFLES_TRAIN_REFIT = 10
N_BOOT_STEP1 = 1000
N_BOOT_STEP2 = 10000

CHAIN_LENGTH = 3
N_FEWSHOT_CHAINS = 4
N_FIT_PAIRS = 200
N_CTRL_PAIRS = 100
N_VAL_CHAINS = 100
N_TEST_CHAINS = 200
N_RANDOM_DIRS = 20
STRENGTH_SWEEP_ALPHAS = (0.25, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 8.0)

MODEL_SPECS: dict[str, dict[str, Any]] = {
    "qwen3_0p6b_base": {
        "hf_id": "Qwen/Qwen3-0.6B-Base",
        "num_layers": 28,
        "hidden_size": 1024,
        "depth_layers": {15: 4, 30: 8, 50: 14, 70: 19, 85: 23},
        "capture_all_layers_for_fit": True,
        "host": "dreamer",
    },
    "qwen3_1p7b_base": {
        "hf_id": "Qwen/Qwen3-1.7B-Base",
        "num_layers": 28,
        "hidden_size": 2048,
        "depth_layers": {15: 4, 30: 8, 50: 14, 70: 19, 85: 23},
        "capture_all_layers_for_fit": False,
        "host": "dreamer",
    },
    "qwen3_4b_base": {
        "hf_id": "Qwen/Qwen3-4B-Base",
        "num_layers": 36,
        "hidden_size": 2560,
        "depth_layers": {15: 5, 30: 10, 50: 18, 70: 24, 85: 30},
        "capture_all_layers_for_fit": False,
        "host": "dreamer",
    },
    "qwen3_8b_base": {
        "hf_id": "Qwen/Qwen3-8B-Base",
        "num_layers": 36,
        "hidden_size": 4096,
        "depth_layers": {15: 5, 30: 10, 50: 18, 70: 24, 85: 30},
        "capture_all_layers_for_fit": False,
        "host": "dreamer",
    },
    "qwen3_14b_base": {
        "hf_id": "Qwen/Qwen3-14B-Base",
        "num_layers": 40,
        "hidden_size": 5120,
        "depth_layers": {15: 6, 30: 12, 50: 20, 70: 27, 85: 33},
        "capture_all_layers_for_fit": True,
        "host": "colab_g4",
    },
}

LADDER_SMALL_TO_LARGE = (
    "qwen3_0p6b_base",
    "qwen3_1p7b_base",
    "qwen3_4b_base",
    "qwen3_8b_base",
    "qwen3_14b_base",
)
LADDER_DOWN_EDGES = (
    ("qwen3_14b_base", "qwen3_8b_base"),
    ("qwen3_8b_base", "qwen3_4b_base"),
    ("qwen3_4b_base", "qwen3_1p7b_base"),
    ("qwen3_1p7b_base", "qwen3_0p6b_base"),
)

# Same 48 clean 2-letter variable names used in item167_t1c_interleaved_chains.py
VAR_POOL = (
    "ab", "ac", "ae", "af", "ag", "aj", "ak", "ap",
    "aq", "au", "av", "aw", "ax", "ay", "az", "bc",
    "bd", "bf", "bg", "bh", "bj", "bk", "bm", "bn",
    "bp", "br", "bt", "bu", "bv", "bw", "bx", "cb",
    "cf", "cg", "ck", "cm", "cn", "cp", "cr", "ct",
    "cv", "cw", "cx", "cz", "df", "dg", "dk", "dm",
)

INT_PREFIX_RE = re.compile(r"^\s*(-?\d+)")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_json_obj(obj: Any) -> str:
    raw = json.dumps(obj, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


# ---------------------------------------------------------------------------
# Step 1 Corpus Selection (Strictly Deterministic, Hash-Locked)
# ---------------------------------------------------------------------------
def load_locked_passages(passages_path: Path) -> dict[str, Any]:
    file_sha = sha256_file(passages_path)
    if file_sha != EXPECTED_PASSAGES_SHA256:
        raise ValueError(
            f"passages.jsonl SHA-256 mismatch: got {file_sha}, expected {EXPECTED_PASSAGES_SHA256}"
        )
    by_dom: dict[str, list[dict[str, Any]]] = {d: [] for d in DOMAINS}
    with passages_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            dom = str(row["domain"])
            if dom in by_dom:
                by_dom[dom].append({"id": str(row["id"]), "domain": dom, "text": str(row["text"])})

    rng_sample = np.random.default_rng(SEED_PASSAGE_SAMPLE)
    rng_split = np.random.default_rng(SEED_PASSAGE_SPLIT)

    selected: list[dict[str, Any]] = []
    train_idx: list[int] = []
    test_idx: list[int] = []

    for dom in DOMAINS:
        rows_dom = sorted(by_dom[dom], key=lambda r: r["id"])
        assert len(rows_dom) >= N_PER_DOMAIN, f"Domain {dom} has {len(rows_dom)} < {N_PER_DOMAIN}"
        pick = sorted(rng_sample.choice(len(rows_dom), size=N_PER_DOMAIN, replace=False).tolist())
        chosen = [rows_dom[i] for i in pick]
        perm = rng_split.permutation(N_PER_DOMAIN).tolist()
        tr_local = set(perm[:N_TRAIN_PER_DOMAIN])
        base_offset = len(selected)
        for j, r in enumerate(chosen):
            selected.append(r)
            if j in tr_local:
                train_idx.append(base_offset + j)
            else:
                test_idx.append(base_offset + j)

    train_idx = sorted(train_idx)
    test_idx = sorted(test_idx)
    assert len(selected) == 2000
    assert len(train_idx) == 1600 and len(test_idx) == 400
    assert len(set(train_idx) & set(test_idx)) == 0

    ids = [r["id"] for r in selected]
    manifest_hash = sha256_json_obj(
        {
            "passages_sha256": file_sha,
            "selected_ids": ids,
            "train_idx": train_idx,
            "test_idx": test_idx,
        }
    )
    return {
        "passages_sha256": file_sha,
        "manifest_sha256": manifest_hash,
        "passages": selected,
        "train_idx": np.asarray(train_idx, dtype=np.int64),
        "test_idx": np.asarray(test_idx, dtype=np.int64),
    }


def tok4_positions(seq_len: int) -> list[int]:
    assert seq_len >= 1
    return [int(round(q * (seq_len - 1))) for q in TOK4_FRACS]


# ---------------------------------------------------------------------------
# Step 2 Public Interleaved Reasoning Chains (+1 Contrast Generator)
# ---------------------------------------------------------------------------
def _sample_single_digit_chain(
    rng: np.random.Generator,
    length: int,
    max_val: int,
    final_max_val: int,
) -> tuple[int, list[tuple[str, int]], list[int]]:
    """Sample chain of length L where every intermediate value is in [1, max_val]
    and final value is in [1, final_max_val], with non-zero ops in +/- 1..7."""
    for _ in range(500):
        v0 = int(rng.integers(1, max_val + 1))
        vals = [v0]
        ops: list[tuple[str, int]] = []
        cur = v0
        ok = True
        for step in range(1, length):
            hi = final_max_val if step == length - 1 else max_val
            cands = [
                d for d in range(-7, 8)
                if d != 0 and 1 <= cur + d <= hi
            ]
            if not cands:
                ok = False
                break
            d = int(cands[int(rng.integers(0, len(cands)))])
            cur = cur + d
            ops.append(("+" if d > 0 else "-", abs(d)))
            vals.append(cur)
        if ok:
            return v0, ops, vals
    raise RuntimeError("Failed to sample single-digit chain")


def _sample_non_alternating_interleave(rng: np.random.Generator, length: int) -> list[int]:
    """Random order-preserving interleave of [0]*L + [1]*L, rejecting strict alternation,
    AND ensuring the asked chain's final step is the LAST computed step so the pre-value
    prompt ends directly at the asked chain's final `' = '`."""
    base = [0] * length + [1] * length
    alt0 = [0, 1] * length
    alt1 = [1, 0] * length
    for _ in range(1000):
        seq = rng.permutation(base).tolist()
        if seq != alt0 and seq != alt1:
            return seq
    raise RuntimeError("Failed to sample interleave")


def _format_chain_problem(
    vars_c0: list[str],
    v0_c0: int,
    ops_c0: list[tuple[str, int]],
    vals_c0: list[int],
    vars_c1: list[str],
    v0_c1: int,
    ops_c1: list[tuple[str, int]],
    vals_c1: list[int],
    interleave: list[int],
    asked_chain: int,
) -> dict[str, Any]:
    """Build exact problem statement, step-by-step prefix ending at the asked chain's final `' = '`,
    and gold final answer."""
    chains = [
        {"vars": vars_c0, "v0": int(v0_c0), "ops": ops_c0, "vals": [int(v) for v in vals_c0]},
        {"vars": vars_c1, "v0": int(v0_c1), "ops": ops_c1, "vals": [int(v) for v in vals_c1]},
    ]
    cursors = [0, 0]
    stmts: list[str] = []
    computed_lines: list[tuple[int, int, str, int]] = []  # (cid, k, lhs_rhs_prefix, val)
    for cid in interleave:
        ch = chains[cid]
        k = cursors[cid]
        cursors[cid] += 1
        if k == 0:
            stmts.append(f"{ch['vars'][0]} = {ch['v0']}.")
        else:
            op, c = ch["ops"][k - 1]
            lhs = ch["vars"][k]
            prev = ch["vars"][k - 1]
            val = ch["vals"][k]
            stmts.append(f"{lhs} = {prev} {op} {c}.")
            computed_lines.append((cid, k, f"{lhs} = {prev} {op} {c} = ", val))

    # Order the trace so the asked chain's final step is strictly the last computed line.
    # (All earlier computed lines appear in their exact statement order.)
    other_lines = [x for x in computed_lines if not (x[0] == asked_chain and x[1] == len(vars_c0) - 1)]
    final_hits = [x for x in computed_lines if x[0] == asked_chain and x[1] == len(vars_c0) - 1]
    assert len(final_hits) == 1
    final_line = final_hits[0]

    asked_var = chains[asked_chain]["vars"][-1]
    ans = int(final_line[3])
    prefix_lines = [f"{pfx}{val}." for _, _, pfx, val in other_lines]
    body_prefix = (
        f"Problem: {' '.join(stmts)} What is {asked_var}?\n"
        f"Steps:\n"
        + "\n".join(prefix_lines)
        + f"\n{final_line[2]}"
    )
    full_solved = f"{body_prefix}{ans}.\nAnswer: {ans}"
    return {
        "problem_str": f"{' '.join(stmts)} What is {asked_var}?",
        "body_prefix": body_prefix,   # Ends strictly with `' = '` (single space token right before digit!)
        "full_solved": full_solved,
        "answer": ans,
        "asked_chain": int(asked_chain),
        "asked_var": asked_var,
        "asked_vals": list(chains[asked_chain]["vals"]),
        "other_vals": list(chains[1 - asked_chain]["vals"]),
    }


def _generate_unique_chain_records(
    seed: int,
    n_items: int,
    forbidden_problems: set[str],
    shift_mode: str,
) -> list[dict[str, Any]]:
    """
    shift_mode:
      - 'none': single chain record (for few-shot, val, test; asked values in 1..8, final in 1..7)
      - 'asked_plus1': contrast pair (x_0, x_1) where ONLY asked chain shifts by +1
                       (all x_0 asked values in 1..8, final in 1..7 -> all x_1 asked values in 2..9, final in 2..8)
      - 'distractor_plus1': control pair (x_0, x_d1) where ONLY unasked distractor chain shifts by +1
                            (asked chain untouched; all distractor values in 1..8 -> 2..9)
    """
    rng = np.random.default_rng(int(seed))
    out: list[dict[str, Any]] = []
    # Keep final answer roughly balanced over 1..7
    target_answers = [1 + (i % 7) for i in range(n_items)]
    rng.shuffle(target_answers)

    for idx, want_ans in enumerate(target_answers):
        for attempt in range(5000):
            chosen_vars = rng.choice(VAR_POOL, size=2 * CHAIN_LENGTH, replace=False).tolist()
            vars_c0 = chosen_vars[:CHAIN_LENGTH]
            vars_c1 = chosen_vars[CHAIN_LENGTH:]
            asked_chain = int(rng.integers(0, 2))
            interleave = _sample_non_alternating_interleave(rng, CHAIN_LENGTH)

            # Enforce distractor appears between asked chain's step 1 and step 2 at least once
            # so the model must track the variable across an intervening distractor step.
            asked_positions = [p for p, c in enumerate(interleave) if c == asked_chain]
            if asked_positions[2] - asked_positions[1] < 2:
                continue

            v0_a, ops_a, vals_a = _sample_single_digit_chain(rng, CHAIN_LENGTH, max_val=8, final_max_val=7)
            if vals_a[-1] != want_ans:
                continue
            v0_o, ops_o, vals_o = _sample_single_digit_chain(rng, CHAIN_LENGTH, max_val=8, final_max_val=8)

            if asked_chain == 0:
                v0_c0, ops_c0, vals_c0 = v0_a, ops_a, vals_a
                v0_c1, ops_c1, vals_c1 = v0_o, ops_o, vals_o
            else:
                v0_c0, ops_c0, vals_c0 = v0_o, ops_o, vals_o
                v0_c1, ops_c1, vals_c1 = v0_a, ops_a, vals_a

            base_rec = _format_chain_problem(
                vars_c0, v0_c0, ops_c0, vals_c0,
                vars_c1, v0_c1, ops_c1, vals_c1,
                interleave, asked_chain,
            )
            if base_rec["problem_str"] in forbidden_problems:
                continue

            if shift_mode == "none":
                forbidden_problems.add(base_rec["problem_str"])
                out.append({"idx": idx, "base": base_rec})
                break

            if shift_mode == "asked_plus1":
                if asked_chain == 0:
                    s_rec = _format_chain_problem(
                        vars_c0, v0_c0 + 1, ops_c0, [v + 1 for v in vals_c0],
                        vars_c1, v0_c1, ops_c1, vals_c1,
                        interleave, asked_chain,
                    )
                else:
                    s_rec = _format_chain_problem(
                        vars_c0, v0_c0, ops_c0, vals_c0,
                        vars_c1, v0_c1 + 1, ops_c1, [v + 1 for v in vals_c1],
                        interleave, asked_chain,
                    )
                assert s_rec["answer"] == base_rec["answer"] + 1
                assert all(1 <= v <= 8 for v in base_rec["asked_vals"])
                assert all(2 <= v <= 9 for v in s_rec["asked_vals"])
                assert s_rec["other_vals"] == base_rec["other_vals"]
            elif shift_mode == "distractor_plus1":
                if asked_chain == 0:
                    s_rec = _format_chain_problem(
                        vars_c0, v0_c0, ops_c0, vals_c0,
                        vars_c1, v0_c1 + 1, ops_c1, [v + 1 for v in vals_c1],
                        interleave, asked_chain,
                    )
                else:
                    s_rec = _format_chain_problem(
                        vars_c0, v0_c0 + 1, ops_c0, [v + 1 for v in vals_c0],
                        vars_c1, v0_c1, ops_c1, vals_c1,
                        interleave, asked_chain,
                    )
                assert s_rec["answer"] == base_rec["answer"]
                assert s_rec["asked_vals"] == base_rec["asked_vals"]
                assert all(2 <= v <= 9 for v in s_rec["other_vals"])
            else:
                raise ValueError(shift_mode)

            if s_rec["problem_str"] in forbidden_problems:
                continue
            forbidden_problems.add(base_rec["problem_str"])
            forbidden_problems.add(s_rec["problem_str"])
            out.append({"idx": idx, "base": base_rec, "shifted": s_rec})
            break
        else:
            raise RuntimeError(f"Exhausted attempts generating chain idx={idx} mode={shift_mode}")
    return out


def build_locked_chain_suite() -> dict[str, Any]:
    forbidden: set[str] = set()
    fewshot = _generate_unique_chain_records(SEED_CHAINS_FEWSHOT, N_FEWSHOT_CHAINS, forbidden, "none")
    fit_pairs = _generate_unique_chain_records(SEED_CHAINS_FIT, N_FIT_PAIRS, forbidden, "asked_plus1")
    ctrl_pairs = _generate_unique_chain_records(SEED_CHAINS_CTRL, N_CTRL_PAIRS, forbidden, "distractor_plus1")
    val_chains = _generate_unique_chain_records(SEED_CHAINS_VAL, N_VAL_CHAINS, forbidden, "none")
    test_chains = _generate_unique_chain_records(SEED_CHAINS_TEST, N_TEST_CHAINS, forbidden, "none")

    fewshot_block = "\n\n".join(r["base"]["full_solved"] for r in fewshot) + "\n\n"

    def wrap(body_prefix: str) -> str:
        return fewshot_block + body_prefix

    suite_hash = sha256_json_obj(
        {
            "fewshot": [r["base"]["problem_str"] for r in fewshot],
            "fit_base": [r["base"]["problem_str"] for r in fit_pairs],
            "fit_shift": [r["shifted"]["problem_str"] for r in fit_pairs],
            "ctrl_base": [r["base"]["problem_str"] for r in ctrl_pairs],
            "ctrl_shift": [r["shifted"]["problem_str"] for r in ctrl_pairs],
            "val": [r["base"]["problem_str"] for r in val_chains],
            "test": [r["base"]["problem_str"] for r in test_chains],
        }
    )
    return {
        "suite_sha256": suite_hash,
        "fewshot_block": fewshot_block,
        "fit_pairs": fit_pairs,
        "ctrl_pairs": ctrl_pairs,
        "val_chains": val_chains,
        "test_chains": test_chains,
        "wrap": wrap,
    }


# ---------------------------------------------------------------------------
# Float64 Linear Algebra: Whitened CKA, PCA, Ridge CV, Bootstrap
# ---------------------------------------------------------------------------
def fit_top_k_pca(X_tr: np.ndarray, k: int) -> dict[str, np.ndarray]:
    """Exact float64 top-k PCA via primal/dual Gram eigendecomposition (~15x faster than full SVD
    on 6400x5120 while matching eigenvalues and subspaces to < 1e-11)."""
    X = np.asarray(X_tr, dtype=np.float64)
    mu = X.mean(axis=0, keepdims=True)
    Xc = X - mu
    n, d = Xc.shape
    denom = max(1, n - 1)
    if n >= d:
        G = Xc.T @ Xc
        w, V = np.linalg.eigh(G)
        order = np.argsort(w)[::-1]
        w = np.maximum(w[order], 0.0)
        evals_all = w / float(denom)
        k_eff = min(int(k), d)
        comps = V[:, order[:k_eff]].T  # [k_eff, d]
    else:
        G = Xc @ Xc.T
        w, U = np.linalg.eigh(G)
        order = np.argsort(w)[::-1]
        w = np.maximum(w[order], 0.0)
        evals_all = w / float(denom)
        k_eff = min(int(k), n)
        s_top = np.sqrt(np.maximum(w[:k_eff], 0.0))
        U_top = U[:, order[:k_eff]]
        comps = np.zeros((k_eff, d), dtype=np.float64)
        pos = s_top > 1e-12
        if np.any(pos):
            comps[pos] = (U_top[:, pos].T @ Xc) / s_top[pos, None]
    return {
        "mean": mu.squeeze(0),
        "components": comps,          # [k_eff, d]
        "evals": evals_all[:k_eff],   # [k_eff]
        "total_var": float(evals_all.sum()),
        "top_k_var_share": float(evals_all[:k_eff].sum() / max(1e-30, evals_all.sum())),
    }


def slice_pca(pca: dict[str, np.ndarray], k: int) -> dict[str, np.ndarray]:
    k_eff = min(int(k), int(pca["components"].shape[0]))
    ev = pca["evals"][:k_eff]
    return {
        "mean": pca["mean"],
        "components": pca["components"][:k_eff],
        "evals": ev,
        "total_var": float(pca["total_var"]),
        "top_k_var_share": float(ev.sum() / max(1e-30, float(pca["total_var"]))),
    }


def whiten_transform(X: np.ndarray, pca: dict[str, np.ndarray], reg_frac: float = WHITEN_REG_FRAC) -> np.ndarray:
    Xc = np.asarray(X, dtype=np.float64) - pca["mean"][None, :]
    Z = Xc @ pca["components"].T
    ev = pca["evals"]
    eps = float(reg_frac) * float(np.mean(ev))
    inv_sqrt = 1.0 / np.sqrt(np.maximum(ev, 0.0) + max(eps, 1e-12))
    return Z * inv_sqrt[None, :]


def linear_cka_from_mats(A: np.ndarray, B: np.ndarray) -> float:
    Ac = np.asarray(A, dtype=np.float64)
    Bc = np.asarray(B, dtype=np.float64)
    Ac = Ac - Ac.mean(axis=0, keepdims=True)
    Bc = Bc - Bc.mean(axis=0, keepdims=True)
    num = float(np.sum((Ac.T @ Bc) ** 2))
    den = math.sqrt(float(np.sum((Ac.T @ Ac) ** 2)) * float(np.sum((Bc.T @ Bc) ** 2)))
    if den <= 1e-30:
        return 0.0
    return float(num / den)


def whitened_cka_train_test(
    X_tr: np.ndarray,
    Y_tr: np.ndarray,
    X_te: np.ndarray,
    Y_te: np.ndarray,
    k: int = TOP_K_PRIMARY,
    pca_x: dict[str, np.ndarray] | None = None,
    pca_y: dict[str, np.ndarray] | None = None,
) -> dict[str, float]:
    pca_x = slice_pca(pca_x, k) if pca_x is not None else fit_top_k_pca(X_tr, k)
    pca_y = slice_pca(pca_y, k) if pca_y is not None else fit_top_k_pca(Y_tr, k)
    Wx_te = whiten_transform(X_te, pca_x)
    Wy_te = whiten_transform(Y_te, pca_y)
    Wx_tr = whiten_transform(X_tr, pca_x)
    Wy_tr = whiten_transform(Y_tr, pca_y)
    return {
        "whitened_cka_test": linear_cka_from_mats(Wx_te, Wy_te),
        "whitened_cka_train": linear_cka_from_mats(Wx_tr, Wy_tr),
        "unwhitened_cka_test": linear_cka_from_mats(X_te, Y_te),
        "x_topk_var_share": pca_x["top_k_var_share"],
        "y_topk_var_share": pca_y["top_k_var_share"],
    }


def _ridge_fit_dual_or_primal(Xc: np.ndarray, Yc: np.ndarray, lam: float) -> np.ndarray:
    """Solve min_W ||Xc W - Yc||_F^2 + lam ||W||_F^2 in float64 via SVD (reference helper)."""
    U, s, Vt = np.linalg.svd(Xc, full_matrices=False)
    filt = s / (s * s + float(lam))
    return (Vt.T * filt[None, :]) @ (U.T @ Yc)


def sample_cov_matched_units(X_fit: np.ndarray, k: int, seed: int) -> np.ndarray:
    """Draw K independent vectors from N(0, Sigma) of X_fit's empirical covariance, then unit-normalize."""
    X = np.asarray(X_fit, dtype=np.float64)
    n = X.shape[0]
    assert n >= 2
    Xc = X - X.mean(axis=0, keepdims=True)
    _, s, Vt = np.linalg.svd(Xc, full_matrices=False)
    std_comp = s / math.sqrt(float(n - 1))
    rng = np.random.default_rng(int(seed))
    Z = rng.standard_normal((int(k), Vt.shape[0]))
    vecs = (Z * std_comp[None, :]) @ Vt
    norms = np.linalg.norm(vecs, axis=1, keepdims=True)
    assert np.all(norms > 1e-12), "Degenerate covariance draw"
    return vecs / norms


def _gram_decompose_for_ridge(Xtr_c: np.ndarray, Ytr_c: np.ndarray, Xva_c: np.ndarray | None = None):
    """Exact Gram eigendecomposition (primal when n>=d, dual when n<d) matching SVD Ridge to ~1e-12
    while running ~10x faster on large n x d (e.g. 18,000 x 5,120)."""
    n_tr, d = Xtr_c.shape
    if n_tr >= d:
        G = Xtr_c.T @ Xtr_c  # [d, d]
        eigs, V = np.linalg.eigh(G)
        eigs = np.maximum(eigs, 0.0)
        avg_eig = float(np.mean(eigs))
        VtXtY = V.T @ (Xtr_c.T @ Ytr_c)
        Xva_V = (Xva_c @ V) if Xva_c is not None else None
        return ("primal", eigs, avg_eig, V, VtXtY, Xva_V)
    G = Xtr_c @ Xtr_c.T  # [n_tr, n_tr]
    eigs, U = np.linalg.eigh(G)
    eigs = np.maximum(eigs, 0.0)
    avg_eig = float(np.mean(eigs))
    UtY = U.T @ Ytr_c
    Kva_U = ((Xva_c @ Xtr_c.T) @ U) if Xva_c is not None else None
    return ("dual", eigs, avg_eig, U, UtY, Kva_U)


def fit_ridge_cv(
    X_tr: np.ndarray,
    Y_tr: np.ndarray,
    groups: np.ndarray | None = None,
    n_folds: int = 5,
    alpha_mults: tuple[float, ...] = RIDGE_ALPHA_MULTS,
) -> dict[str, Any]:
    """Fit multi-output float64 Ridge with group-aware inner k-fold CV over alpha_mult * avg_eig."""
    X = np.asarray(X_tr, dtype=np.float64)
    Y = np.asarray(Y_tr, dtype=np.float64)
    if Y.ndim == 1:
        Y = Y[:, None]
    n = X.shape[0]
    if groups is None:
        uniq = np.arange(n, dtype=np.int64)
        grp_ids = uniq
    else:
        grp_ids = np.asarray(groups, dtype=np.int64)
        uniq = np.unique(grp_ids)

    # Deterministic round-robin fold assignment on unique groups (zero leakage across tok4 or chain_allpos!)
    fold_of_grp = {int(g): i % n_folds for i, g in enumerate(uniq)}
    fold_arr = np.asarray([fold_of_grp[int(g)] for g in grp_ids], dtype=np.int64)

    # Precompute fold Gram decompositions once -> evaluating all alpha_mults is instant!
    fold_cache = []
    for f in range(n_folds):
        va_m = fold_arr == f
        tr_m = ~va_m
        mu_x = X[tr_m].mean(axis=0, keepdims=True)
        mu_y = Y[tr_m].mean(axis=0, keepdims=True)
        Xtr_c = X[tr_m] - mu_x
        Ytr_c = Y[tr_m] - mu_y
        Xva_c = X[va_m] - mu_x
        Yva_c = Y[va_m] - mu_y
        dec = _gram_decompose_for_ridge(Xtr_c, Ytr_c, Xva_c)
        fold_cache.append((dec, Yva_c))

    best_mult = alpha_mults[0]
    best_mse = float("inf")
    cv_curve = {}
    for mult in alpha_mults:
        sq_err = 0.0
        n_el = 0
        for dec, Yva_c in fold_cache:
            _kind, eigs, avg_eig, _B, rhs, lhs_va = dec
            lam = float(mult) * max(avg_eig, 1e-12)
            inv = 1.0 / (eigs + lam)
            pred = lhs_va @ (inv[:, None] * rhs)
            sq_err += float(np.sum((Yva_c - pred) ** 2))
            n_el += Yva_c.size
        mse = sq_err / max(1, n_el)
        cv_curve[str(mult)] = float(mse)
        if mse < best_mse:
            best_mse = mse
            best_mult = mult

    mu_x = X.mean(axis=0, keepdims=True)
    mu_y = Y.mean(axis=0, keepdims=True)
    Xc = X - mu_x
    Yc = Y - mu_y
    kind, eigs, avg_eig, B, rhs, _ = _gram_decompose_for_ridge(Xc, Yc, None)
    lam_best = float(best_mult) * max(avg_eig, 1e-12)
    inv = 1.0 / (eigs + lam_best)
    if kind == "primal":
        W = (B * inv[None, :]) @ rhs
    else:
        W = Xc.T @ ((B * inv[None, :]) @ rhs)

    # Also compute exact OOF predictions at best_mult (used for 14B running-value layer selection!)
    oof_pred = np.zeros_like(Y)
    for f in range(n_folds):
        va_m = fold_arr == f
        tr_m = ~va_m
        dec, _ = fold_cache[f]
        _kind, eigs_f, avg_eig_f, _B, rhs_f, lhs_va_f = dec
        lam = float(best_mult) * max(avg_eig_f, 1e-12)
        inv_f = 1.0 / (eigs_f + lam)
        oof_pred[va_m] = Y[tr_m].mean(axis=0, keepdims=True) + lhs_va_f @ (inv_f[:, None] * rhs_f)

    return {
        "W": W,
        "mu_x": mu_x.squeeze(0),
        "mu_y": mu_y.squeeze(0),
        "best_alpha_mult": float(best_mult),
        "best_lam": float(lam_best),
        "cv_curve": cv_curve,
        "oof_pred": oof_pred,
    }


def predict_ridge(X: np.ndarray, fit: dict[str, Any]) -> np.ndarray:
    return fit["mu_y"][None, :] + (np.asarray(X, dtype=np.float64) - fit["mu_x"][None, :]) @ fit["W"]


def r2_frob(Y_true: np.ndarray, Y_pred: np.ndarray) -> float:
    Yt = np.asarray(Y_true, dtype=np.float64)
    Yp = np.asarray(Y_pred, dtype=np.float64)
    ss_res = float(np.sum((Yt - Yp) ** 2))
    ss_tot = float(np.sum((Yt - Yt.mean(axis=0, keepdims=True)) ** 2))
    if ss_tot <= 1e-30:
        return 0.0
    return float(1.0 - ss_res / ss_tot)


def r2_equal_dir_whitened(Y_true: np.ndarray, Y_pred: np.ndarray, pca_y: dict[str, np.ndarray]) -> float:
    """Mean R^2 across k equal-weighted (whitened) top-k target directions."""
    ev = pca_y["evals"]
    eps = WHITEN_REG_FRAC * float(np.mean(ev))
    inv_sqrt = 1.0 / np.sqrt(np.maximum(ev, 0.0) + max(eps, 1e-12))
    Yt_w = (np.asarray(Y_true, dtype=np.float64)) * inv_sqrt[None, :]
    Yp_w = (np.asarray(Y_pred, dtype=np.float64)) * inv_sqrt[None, :]
    return r2_frob(Yt_w, Yp_w)


def bootstrap_ci_1d(vals: np.ndarray, n_boot: int, seed: int) -> list[float]:
    arr = np.asarray(vals, dtype=np.float64)
    rng = np.random.default_rng(int(seed))
    n = arr.shape[0]
    idx = rng.integers(0, n, size=(n_boot, n))
    means = arr[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return [float(lo), float(hi)]


NEUTRAL_KL_BUDGET_NATS = 0.05
NEUTRAL_KL_N_PASSAGES = 64
PASSAGE_MEAN_DIAG_FLAG = (
    "includes the position-0 attention sink (Item 155) and a length signal shared by all five same-tokenizer models"
)


def assert_all_float16_finite(arrays: dict[str, Any], tag: str) -> None:
    """Section B.6: Assert every float16 array is strictly finite (no NaN or +/-Inf)."""
    for k, v in arrays.items():
        if isinstance(v, np.ndarray) and v.dtype == np.float16:
            if not np.isfinite(v).all():
                n_bad = int(np.size(v) - np.count_nonzero(np.isfinite(v)))
                raise ValueError(f"[{tag}] Non-finite float16 values in '{k}': {n_bad}/{v.size}")


def compute_pos0_offline_effect(
    pass_mean_d: np.ndarray,
    pass_tok4_d: np.ndarray,
    pass_lens: np.ndarray,
    tr_idx: np.ndarray,
    te_idx: np.ndarray,
) -> dict[str, float]:
    """Section B.3: Quantify the position-0 attention sink + length effect offline from saved
    passage_lens and passage_mean (no GPU). Fits OLS of passage_mean on 1/T (exact theoretical
    weight of h[0] in a full-sequence average) and on [1/T, T, log(T)] strictly on tr_idx,
    and evaluates held-out R^2_frob on te_idx alongside PC1 variance share & |corr(PC1, 1/T)|."""
    Xm = np.asarray(pass_mean_d, dtype=np.float64)  # [N, d]
    Xt4 = np.asarray(pass_tok4_d, dtype=np.float64)  # [N, 4, d]
    L = np.maximum(1.0, np.asarray(pass_lens, dtype=np.float64))
    inv_L = 1.0 / L

    def _ols_r2(feats: np.ndarray, Y: np.ndarray) -> float:
        Xtr = np.column_stack([np.ones(len(tr_idx)), feats[tr_idx]])
        Xte = np.column_stack([np.ones(len(te_idx)), feats[te_idx]])
        coef, _, _, _ = np.linalg.lstsq(Xtr, Y[tr_idx], rcond=None)
        return float(r2_frob(Y[te_idx], Xte @ coef))

    r2_inv_pm = _ols_r2(inv_L[:, None], Xm)
    len_basis = np.column_stack([inv_L, L, np.log(L)])
    r2_len_pm = _ols_r2(len_basis, Xm)

    # Compare against tok4 averaged per passage (never includes pos0)
    Xt4_pmean = Xt4.mean(axis=1)
    r2_inv_t4 = _ols_r2(inv_L[:, None], Xt4_pmean)
    r2_len_t4 = _ols_r2(len_basis, Xt4_pmean)

    def _pc1_stats(Y_tr: np.ndarray, Y_te: np.ndarray) -> tuple[float, float]:
        mu = Y_tr.mean(axis=0, keepdims=True)
        _, S, Vt = np.linalg.svd(Y_tr - mu, full_matrices=False)
        ev = S ** 2
        var1 = float(ev[0] / max(1e-30, ev.sum()))
        pc1_te = (Y_te - mu) @ Vt[0]
        c = float(np.corrcoef(pc1_te, inv_L[te_idx])[0, 1]) if np.std(pc1_te) > 1e-12 and np.std(inv_L[te_idx]) > 1e-12 else 0.0
        return var1, abs(c)

    pm_pc1_var, pm_pc1_corr = _pc1_stats(Xm[tr_idx], Xm[te_idx])
    t4_pc1_var, t4_pc1_corr = _pc1_stats(Xt4_pmean[tr_idx], Xt4_pmean[te_idx])
    return {
        "r2_frob_inv_len_on_passage_mean_test": r2_inv_pm,
        "r2_frob_len_basis_on_passage_mean_test": r2_len_pm,
        "r2_frob_inv_len_on_tok4_mean_test": r2_inv_t4,
        "r2_frob_len_basis_on_tok4_mean_test": r2_len_t4,
        "pc1_var_share_passage_mean_train": pm_pc1_var,
        "pc1_var_share_tok4_mean_train": t4_pc1_var,
        "abs_corr_pc1_with_inv_len_passage_mean_test": pm_pc1_corr,
        "abs_corr_pc1_with_inv_len_tok4_mean_test": t4_pc1_corr,
    }


def paired_ratio_ci_to_native(
    method_arr: np.ndarray,
    native_arr: np.ndarray,
    native_clearly_above_controls: bool,
    n_boot: int,
    seed: int,
) -> dict[str, Any]:
    """Section B.4: Share of native ceiling with paired 95% bootstrap CI when native rate
    clearly exceeds all controls; leaves ratio uninterpreted otherwise."""
    m = np.asarray(method_arr, dtype=np.float64)
    nat = np.asarray(native_arr, dtype=np.float64)
    r_m = float(m.mean())
    r_n = float(nat.mean())
    if (not native_clearly_above_controls) or r_n <= 1e-9:
        return {
            "native_clearly_above_controls": bool(native_clearly_above_controls),
            "share_of_native_point": None,
            "share_of_native_paired_ci95": None,
            "status": "uninterpreted_native_not_clearly_above_controls",
        }
    rng = np.random.default_rng(int(seed))
    idx = rng.integers(0, len(m), size=(n_boot, len(m)))
    m_b = m[idx].mean(axis=1)
    n_b = nat[idx].mean(axis=1)
    valid = n_b > 1e-9
    ratios = m_b[valid] / n_b[valid]
    lo, hi = np.percentile(ratios, [2.5, 97.5]) if len(ratios) else (float("nan"), float("nan"))
    return {
        "native_clearly_above_controls": True,
        "share_of_native_point": float(r_m / r_n),
        "share_of_native_paired_ci95": [float(lo), float(hi)],
        "status": "ok",
    }


def eval_step1_pair_metrics(
    X_tr: np.ndarray,
    Y_tr: np.ndarray,
    X_te: np.ndarray,
    Y_te: np.ndarray,
    k: int,
    seed_offset: int,
    groups_tr: np.ndarray | None = None,
    n_train_refits: int = N_SHUFFLES_TRAIN_REFIT,
    pca_x: dict[str, np.ndarray] | None = None,
    pca_y: dict[str, np.ndarray] | None = None,
) -> dict[str, Any]:
    """Compute whitened CKA, left-out R^2 (frob + whitened), shuffled floor, and 95% bootstrap CIs."""
    pca_x = slice_pca(pca_x, k) if pca_x is not None else fit_top_k_pca(X_tr, k)
    pca_y = slice_pca(pca_y, k) if pca_y is not None else fit_top_k_pca(Y_tr, k)

    Wx_te = whiten_transform(X_te, pca_x)
    Wy_te = whiten_transform(Y_te, pca_y)
    w_cka = linear_cka_from_mats(Wx_te, Wy_te)
    u_cka = linear_cka_from_mats(X_te, Y_te)

    # Project 14B target onto its train-fitted top-k PCA shape
    Z_tr = (np.asarray(Y_tr, dtype=np.float64) - pca_y["mean"][None, :]) @ pca_y["components"].T
    Z_te = (np.asarray(Y_te, dtype=np.float64) - pca_y["mean"][None, :]) @ pca_y["components"].T

    ridge = fit_ridge_cv(X_tr, Z_tr, groups=groups_tr)
    Z_hat = predict_ridge(X_te, ridge)
    r2_f = r2_frob(Z_te, Z_hat)
    r2_w = r2_equal_dir_whitened(Z_te, Z_hat, pca_y)

    # Test-row permutation shuffled floor (200 draws)
    rng_shuf = np.random.default_rng(SEED_SHUFFLE_FLOOR + seed_offset)
    n_te = Z_te.shape[0]
    shuf_wcka = np.empty(N_SHUFFLES_TEST, dtype=np.float64)
    shuf_r2f = np.empty(N_SHUFFLES_TEST, dtype=np.float64)
    shuf_r2w = np.empty(N_SHUFFLES_TEST, dtype=np.float64)
    for s in range(N_SHUFFLES_TEST):
        p = rng_shuf.permutation(n_te)
        shuf_wcka[s] = linear_cka_from_mats(Wx_te, Wy_te[p])
        shuf_r2f[s] = r2_frob(Z_te[p], Z_hat)
        shuf_r2w[s] = r2_equal_dir_whitened(Z_te[p], Z_hat, pca_y)

    # Train-shuffled Ridge refit floor (checks train-fit memorization floor)
    train_shuf_r2f = []
    n_tr = Z_tr.shape[0]
    for _ in range(int(n_train_refits)):
        p = rng_shuf.permutation(n_tr)
        rf = fit_ridge_cv(X_tr, Z_tr[p], groups=groups_tr)
        train_shuf_r2f.append(r2_frob(Z_te, predict_ridge(X_te, rf)))

    # Bootstrap 95% CIs over held-out test rows (1,000 draws)
    rng_boot = np.random.default_rng(SEED_BOOT_STEP1 + seed_offset)
    b_wcka = np.empty(N_BOOT_STEP1, dtype=np.float64)
    b_r2f = np.empty(N_BOOT_STEP1, dtype=np.float64)
    b_r2w = np.empty(N_BOOT_STEP1, dtype=np.float64)
    for b in range(N_BOOT_STEP1):
        idx = rng_boot.integers(0, n_te, size=n_te)
        b_wcka[b] = linear_cka_from_mats(Wx_te[idx], Wy_te[idx])
        b_r2f[b] = r2_frob(Z_te[idx], Z_hat[idx])
        b_r2w[b] = r2_equal_dir_whitened(Z_te[idx], Z_hat[idx], pca_y)

    return {
        "k": int(k),
        "whitened_cka": float(w_cka),
        "whitened_cka_ci95": [float(np.percentile(b_wcka, 2.5)), float(np.percentile(b_wcka, 97.5))],
        "unwhitened_cka": float(u_cka),
        "r2_frob": float(r2_f),
        "r2_frob_ci95": [float(np.percentile(b_r2f, 2.5)), float(np.percentile(b_r2f, 97.5))],
        "r2_whitened": float(r2_w),
        "r2_whitened_ci95": [float(np.percentile(b_r2w, 2.5)), float(np.percentile(b_r2w, 97.5))],
        "ridge_best_alpha_mult": float(ridge["best_alpha_mult"]),
        "x_topk_var_share": float(pca_x["top_k_var_share"]),
        "y_topk_var_share": float(pca_y["top_k_var_share"]),
        "shuffled_floor_test_perm": {
            "n_shuffles": int(N_SHUFFLES_TEST),
            "whitened_cka_mean": float(shuf_wcka.mean()),
            "whitened_cka_p95": float(np.percentile(shuf_wcka, 95)),
            "whitened_cka_p_val": float((np.sum(shuf_wcka >= w_cka) + 1) / (N_SHUFFLES_TEST + 1)),
            "r2_frob_mean": float(shuf_r2f.mean()),
            "r2_frob_p95": float(np.percentile(shuf_r2f, 95)),
            "r2_frob_p_val": float((np.sum(shuf_r2f >= r2_f) + 1) / (N_SHUFFLES_TEST + 1)),
            "r2_whitened_mean": float(shuf_r2w.mean()),
            "r2_whitened_p95": float(np.percentile(shuf_r2w, 95)),
        },
        "shuffled_floor_train_refit_r2_frob_mean": (
            float(np.mean(train_shuf_r2f)) if train_shuf_r2f else None
        ),
    }


# ---------------------------------------------------------------------------
# CUDA Extraction (Exact B=1 Unpadded, bf16, TF32 OFF)
# ---------------------------------------------------------------------------
def _configure_cuda_strict():
    import torch
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    assert torch.backends.cuda.matmul.allow_tf32 is False
    assert torch.backends.cudnn.allow_tf32 is False


def _load_qwen3_bf16(hf_id: str, local_only: bool = False):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(hf_id, local_files_only=local_only)
    model = AutoModelForCausalLM.from_pretrained(
        hf_id,
        torch_dtype=torch.bfloat16,
        device_map="cuda:0",
        local_files_only=local_only,
    )
    model.eval()
    return tok, model


def extract_single_model(
    model_key: str,
    passages_bundle: dict[str, Any],
    chain_suite: dict[str, Any],
    out_dir: Path,
    local_only: bool = False,
) -> Path:
    import torch

    _configure_cuda_strict()
    spec = MODEL_SPECS[model_key]
    out_npz = out_dir / f"{model_key}_states.npz"
    out_prov = out_dir / f"{model_key}_provenance.json"
    if out_npz.exists() and out_prov.exists():
        print(f"[SKIP] {model_key} already extracted: {out_npz}")
        return out_npz

    t0 = time.time()
    print(f"\n=== Extracting {model_key} ({spec['hf_id']}, bf16, TF32 OFF) ===")
    tok, model = _load_qwen3_bf16(spec["hf_id"], local_only=local_only)

    cfg_layers = int(model.config.num_hidden_layers)
    cfg_hidden = int(model.config.hidden_size)
    assert cfg_layers == spec["num_layers"], f"layer mismatch {cfg_layers} != {spec['num_layers']}"
    assert cfg_hidden == spec["hidden_size"], f"hidden mismatch {cfg_hidden} != {spec['hidden_size']}"

    # Verify Qwen3 digit tokenization invariant BEFORE any forward pass
    space_id = tok.encode(" ", add_special_tokens=False)
    assert len(space_id) == 1, f"Expected single space token, got {space_id}"
    for d in range(10):
        did = tok.encode(str(d), add_special_tokens=False)
        assert len(did) == 1, f"Digit {d} not single token: {did}"

    depth_layers = [spec["depth_layers"][p] for p in DEPTH_PCTS]
    n_pass = len(passages_bundle["passages"])
    pass_mean = np.empty((n_pass, len(DEPTH_PCTS), cfg_hidden), dtype=np.float16)
    pass_tok4 = np.empty((n_pass, len(TOK4_FRACS), len(DEPTH_PCTS), cfg_hidden), dtype=np.float16)
    pass_lens = np.empty((n_pass,), dtype=np.int32)

    # Register forward hooks on transformer blocks (0-indexed block outputs -> zero overhead vs output_hidden_states)
    layers_mod = model.model.layers
    active_layers: list[int] = list(depth_layers)
    captured: dict[int, Any] = {}

    def make_hook(li: int):
        def _hook(_mod, _inp, out):
            h = out[0] if isinstance(out, tuple) else out
            captured[li] = h.detach()
        return _hook

    handles = [layers_mod[li].register_forward_hook(make_hook(li)) for li in active_layers]
    t_p0 = time.time()
    with torch.inference_mode():
        for i, row in enumerate(passages_bundle["passages"]):
            ids = tok.encode(row["text"], add_special_tokens=True)[:MAX_PASSAGE_TOKENS]
            assert len(ids) >= 1
            pass_lens[i] = len(ids)
            pos4 = tok4_positions(len(ids))
            inp = torch.tensor([ids], dtype=torch.long, device="cuda:0")
            captured.clear()
            _ = model(input_ids=inp, use_cache=False)
            for di, li in enumerate(depth_layers):
                h = captured[li][0]  # [T, d] bf16
                pass_mean[i, di] = h.float().mean(dim=0).cpu().numpy().astype(np.float16)
                pass_tok4[i, :, di] = h[pos4].float().cpu().numpy().astype(np.float16)
            if (i + 1) % 400 == 0 or (i + 1) == n_pass:
                print(f"  [{model_key}] passages {i + 1}/{n_pass} ({time.time() - t_p0:.1f}s)", flush=True)
    for hh in handles:
        hh.remove()

    # Step 2 contrast pairs capture (final pre-value space token `' '`)
    fit_layers = list(range(cfg_layers)) if spec["capture_all_layers_for_fit"] else list(depth_layers)
    handles = [layers_mod[li].register_forward_hook(make_hook(li)) for li in fit_layers]
    wrap = chain_suite["wrap"]
    fit_pairs = chain_suite["fit_pairs"]
    ctrl_pairs = chain_suite["ctrl_pairs"]

    fit_x0 = np.empty((len(fit_pairs), len(fit_layers), cfg_hidden), dtype=np.float16)
    fit_x1 = np.empty((len(fit_pairs), len(fit_layers), cfg_hidden), dtype=np.float16)
    fit_y0 = np.empty((len(fit_pairs),), dtype=np.int32)
    fit_y1 = np.empty((len(fit_pairs),), dtype=np.int32)
    ctrl_x0 = np.empty((len(ctrl_pairs), len(depth_layers), cfg_hidden), dtype=np.float16)
    ctrl_xd1 = np.empty((len(ctrl_pairs), len(depth_layers), cfg_hidden), dtype=np.float16)

    # Secondary domain-matched translator (2026-12-04 ~12:15 PT amendment):
    # capture all target-chain token-aligned positions of fit_x0 (strictly after constant few-shot prefix).
    fewshot_ids = tok.encode(chain_suite["fewshot_block"], add_special_tokens=True)
    fewshot_len = len(fewshot_ids)
    chain_allpos_chunks: list[np.ndarray] = []
    chain_allpos_grp_chunks: list[np.ndarray] = []
    chain_allpos_tok_hasher = hashlib.sha256()

    t_c0 = time.time()
    with torch.inference_mode():
        for i, pair in enumerate(fit_pairs):
            p0 = wrap(pair["base"]["body_prefix"])
            p1 = wrap(pair["shifted"]["body_prefix"])
            ids0 = tok.encode(p0, add_special_tokens=True)
            ids1 = tok.encode(p1, add_special_tokens=True)
            assert len(ids0) == len(ids1), f"Pair {i} length mismatch: {len(ids0)} != {len(ids1)}"
            assert ids0[:fewshot_len] == fewshot_ids, f"Pair {i} fewshot prefix boundary drift"
            assert ids0[-1] == space_id[0] and ids1[-1] == space_id[0], "Last token must be exact single space"
            fit_y0[i] = int(pair["base"]["answer"])
            fit_y1[i] = int(pair["shifted"]["answer"])
            for is_x0, arr, ids in ((True, fit_x0, ids0), (False, fit_x1, ids1)):
                inp = torch.tensor([ids], dtype=torch.long, device="cuda:0")
                captured.clear()
                _ = model(input_ids=inp, use_cache=False)
                for lpos, li in enumerate(fit_layers):
                    arr[i, lpos] = captured[li][0, -1].float().cpu().numpy().astype(np.float16)
                if is_x0:
                    body_ids = ids[fewshot_len:]
                    n_body = len(body_ids)
                    assert n_body >= 1
                    chain_allpos_tok_hasher.update(np.asarray(body_ids, dtype=np.int32).tobytes())
                    chunk = np.empty((n_body, len(depth_layers), cfg_hidden), dtype=np.float16)
                    for di, li in enumerate(depth_layers):
                        chunk[:, di, :] = captured[li][0, fewshot_len:, :].float().cpu().numpy().astype(np.float16)
                    chain_allpos_chunks.append(chunk)
                    chain_allpos_grp_chunks.append(np.full((n_body,), i, dtype=np.int32))

        for i, pair in enumerate(ctrl_pairs):
            p0 = wrap(pair["base"]["body_prefix"])
            pd1 = wrap(pair["shifted"]["body_prefix"])
            ids0 = tok.encode(p0, add_special_tokens=True)
            ids1 = tok.encode(pd1, add_special_tokens=True)
            assert len(ids0) == len(ids1)
            assert ids0[-1] == space_id[0] and ids1[-1] == space_id[0]
            for arr, ids in ((ctrl_x0, ids0), (ctrl_xd1, ids1)):
                inp = torch.tensor([ids], dtype=torch.long, device="cuda:0")
                captured.clear()
                _ = model(input_ids=inp, use_cache=False)
                for di, li in enumerate(depth_layers):
                    arr[i, di] = captured[li][0, -1].float().cpu().numpy().astype(np.float16)

    for hh in handles:
        hh.remove()
    fit_chain_allpos = np.concatenate(chain_allpos_chunks, axis=0)
    fit_chain_allpos_groups = np.concatenate(chain_allpos_grp_chunks, axis=0)
    fit_chain_allpos_tok_sha256 = chain_allpos_tok_hasher.hexdigest()
    print(
        f"  [{model_key}] chains extracted ({time.time() - t_c0:.1f}s; "
        f"chain_allpos={fit_chain_allpos.shape})",
        flush=True,
    )

    # Save states (Section B.6: assert all saved float16 arrays are strictly finite)
    save_pack = dict(
        passage_mean=pass_mean,
        passage_tok4=pass_tok4,
        passage_lens=pass_lens,
        depth_pcts=np.asarray(DEPTH_PCTS, dtype=np.int32),
        depth_layers=np.asarray(depth_layers, dtype=np.int32),
        fit_layers=np.asarray(fit_layers, dtype=np.int32),
        fit_x0=fit_x0,
        fit_x1=fit_x1,
        fit_y0=fit_y0,
        fit_y1=fit_y1,
        ctrl_x0=ctrl_x0,
        ctrl_xd1=ctrl_xd1,
        fit_chain_allpos=fit_chain_allpos,
        fit_chain_allpos_groups=fit_chain_allpos_groups,
    )
    assert_all_float16_finite(save_pack, f"extract:{model_key}")
    out_dir.mkdir(parents=True, exist_ok=True)
    np.savez(out_npz, **save_pack)
    elapsed = time.time() - t0
    prov = {
        "model_key": model_key,
        "hf_id": spec["hf_id"],
        "revision": getattr(model.config, "_commit_hash", None),
        "dtype": "bfloat16",
        "tf32_matmul": False,
        "tf32_cudnn": False,
        "num_layers": cfg_layers,
        "hidden_size": cfg_hidden,
        "depth_layers": {str(p): spec["depth_layers"][p] for p in DEPTH_PCTS},
        "fit_layers_captured": fit_layers,
        "passages_sha256": passages_bundle["passages_sha256"],
        "passage_manifest_sha256": passages_bundle["manifest_sha256"],
        "chain_suite_sha256": chain_suite["suite_sha256"],
        "fit_chain_allpos_n_tokens": int(fit_chain_allpos.shape[0]),
        "fit_chain_allpos_tok_sha256": fit_chain_allpos_tok_sha256,
        "npz_sha256": sha256_file(out_npz),
        "npz_bytes": int(out_npz.stat().st_size),
        "elapsed_sec": round(elapsed, 2),
        "torch_version": torch.__version__,
        "cuda_device": torch.cuda.get_device_name(0),
    }
    out_prov.write_text(json.dumps(prov, indent=2) + "\n", encoding="utf-8")
    print(f"  [{model_key}] DONE in {elapsed:.1f}s -> {out_npz} ({prov['npz_bytes']/1e6:.1f} MB)")

    del model
    gc.collect()
    torch.cuda.empty_cache()
    return out_npz


# ---------------------------------------------------------------------------
# Step 2 Intervention on Qwen3-0.6B-Base
# ---------------------------------------------------------------------------
def _parse_int_from_gen(text: str) -> int | None:
    m = INT_PREFIX_RE.match(text)
    if not m:
        return None
    try:
        return int(m.group(1))
    except ValueError:
        return None


def _run_0p6b_greedy_batch_edit(
    model,
    tok,
    prompt_ids_list: list[list[int]],
    layer_idx: int,
    edit_vec_cuda,  # torch.Tensor [d] bf16 or None
) -> dict[str, Any]:
    """Run exact B=1 unpadded greedy decoding (up to 3 new tokens) with optional edit vector
    added ONLY at the prompt's final pre-value token position at `layer_idx`."""
    import torch

    layers_mod = model.model.layers
    step_flag = [False]

    def _add_hook(_mod, _inp, out):
        if edit_vec_cuda is None or not step_flag[0]:
            return out
        if isinstance(out, tuple):
            h = out[0].clone()
            h[:, -1, :] = h[:, -1, :] + edit_vec_cuda
            return (h,) + out[1:]
        h = out.clone()
        h[:, -1, :] = h[:, -1, :] + edit_vec_cuda
        return h

    handle = layers_mod[layer_idx].register_forward_hook(_add_hook)
    preds: list[int | None] = []
    digit_ids = [tok.encode(str(d), add_special_tokens=False)[0] for d in range(10)]
    first_tok_logits_digits = np.empty((len(prompt_ids_list), 10), dtype=np.float32)

    try:
        with torch.inference_mode():
            for idx, ids in enumerate(prompt_ids_list):
                cur = torch.tensor([ids], dtype=torch.long, device="cuda:0")
                gen_ids: list[int] = []
                # Step 0: full prompt with edit at final pre-value token
                step_flag[0] = True
                out0 = model(input_ids=cur, use_cache=True)
                step_flag[0] = False
                logits0 = out0.logits[0, -1].float()
                first_tok_logits_digits[idx] = logits0[digit_ids].cpu().numpy()
                nxt = int(torch.argmax(logits0).item())
                gen_ids.append(nxt)
                past = out0.past_key_values

                # Decode 2 more tokens (catches 2-digit numbers like '10' vs single digit '1.')
                for _ in range(2):
                    s = tok.decode(gen_ids, skip_special_tokens=False)
                    if "." in s or "\n" in s:
                        break
                    inp_n = torch.tensor([[nxt]], dtype=torch.long, device="cuda:0")
                    out_n = model(input_ids=inp_n, past_key_values=past, use_cache=True)
                    nxt = int(torch.argmax(out_n.logits[0, -1]).item())
                    gen_ids.append(nxt)
                    past = out_n.past_key_values

                gen_str = tok.decode(gen_ids, skip_special_tokens=False)
                preds.append(_parse_int_from_gen(gen_str))
    finally:
        handle.remove()

    return {
        "preds": preds,
        "first_tok_logits_digits": first_tok_logits_digits,
    }


def _preds_to_i32(preds: list[int | None]) -> np.ndarray:
    return np.asarray([-999 if p is None else int(p) for p in preds], dtype=np.int32)


def _measure_neutral_kl_budget_dose(
    model: Any,
    neutral_ids_list: list[list[int]],
    base_logprobs_list: list[Any],
    edit_layer: int,
    u_vec: np.ndarray,
    r_nat: float,
    alphas: tuple[float, ...],
    kl_budget_nats: float = NEUTRAL_KL_BUDGET_NATS,
) -> dict[str, Any]:
    """Section B.4 secondary dose rule (Sadeghi & Becker style — zero recipient task labels):
    Measures mean next-token KL(p_base || p_edit) at the final token of neutral prose passages
    across `alphas` and picks the largest alpha with mean KL <= `kl_budget_nats` (fallback: smallest alpha)."""
    import torch
    import torch.nn.functional as F

    kl_by_alpha: dict[str, float] = {}
    for alpha in alphas:
        vec = torch.tensor(u_vec * (float(alpha) * r_nat), dtype=torch.bfloat16, device="cuda:0")
        target_block = model.model.layers[edit_layer]

        def _hook(_mod, _inp, out):
            if isinstance(out, tuple):
                h = out[0].clone()
                h[:, -1, :] = h[:, -1, :] + vec
                return (h,) + out[1:]
            h = out.clone()
            h[:, -1, :] = h[:, -1, :] + vec
            return h

        handle = target_block.register_forward_hook(_hook)
        kls = []
        try:
            with torch.inference_mode():
                for ids, lp_base in zip(neutral_ids_list, base_logprobs_list):
                    inp = torch.tensor([ids], dtype=torch.long, device="cuda:0")
                    out = model(input_ids=inp, use_cache=False)
                    lp_edit = F.log_softmax(out.logits[0, -1].float(), dim=-1)
                    kl = float(torch.sum(torch.exp(lp_base) * (lp_base - lp_edit)).item())
                    kls.append(max(0.0, kl))
        finally:
            handle.remove()
        kl_by_alpha[str(alpha)] = float(np.mean(kls))

    feasible = [a for a in alphas if kl_by_alpha[str(a)] <= kl_budget_nats]
    chosen = float(max(feasible)) if feasible else float(min(alphas))
    return {
        "kl_budget_nats": float(kl_budget_nats),
        "n_neutral_passages": int(len(neutral_ids_list)),
        "chosen_alpha": chosen,
        "chosen_alpha_within_budget": bool(len(feasible) > 0),
        "mean_kl_by_alpha": kl_by_alpha,
    }


def _score_edit_outcomes(
    base_preds: list[int | None],
    edit_preds: list[int | None],
    gold_vals: list[int],
    target_delta: int = 1,
) -> dict[str, Any]:
    n = len(base_preds)
    move_target = np.zeros(n, dtype=np.float64)
    move_opp = np.zeros(n, dtype=np.float64)
    move_zero = np.zeros(n, dtype=np.float64)
    move_other = np.zeros(n, dtype=np.float64)
    invalid_edit = np.zeros(n, dtype=np.float64)
    base_correct_mask = np.zeros(n, dtype=bool)

    for i, (yb, ye, yg) in enumerate(zip(base_preds, edit_preds, gold_vals)):
        if yb == yg:
            base_correct_mask[i] = True
        if ye is None:
            invalid_edit[i] = 1.0
            continue
        if yb is None:
            move_other[i] = 1.0
            continue
        diff = ye - yb
        if diff == target_delta:
            move_target[i] = 1.0
        elif diff == -target_delta:
            move_opp[i] = 1.0
        elif diff == 0:
            move_zero[i] = 1.0
        else:
            move_other[i] = 1.0

    other_move = move_opp + move_other + invalid_edit
    bc_rate = float(move_target[base_correct_mask].mean()) if base_correct_mask.any() else 0.0
    return {
        "n": int(n),
        "move_target_arr": move_target,
        "other_move_arr": other_move,
        "move_target_rate": float(move_target.mean()),
        "other_move_rate": float(other_move.mean()),
        "move_opp_rate": float(move_opp.mean()),
        "unchanged_rate": float(move_zero.mean()),
        "other_int_rate": float(move_other.mean()),
        "invalid_rate": float(invalid_edit.mean()),
        "baseline_correct_count": int(base_correct_mask.sum()),
        "move_target_rate_on_base_correct": bc_rate,
    }


def analyze_and_intervene(
    passages_bundle: dict[str, Any],
    chain_suite: dict[str, Any],
    cache_dir: Path,
    out_report: Path,
    local_only: bool = False,
) -> dict[str, Any]:
    import torch

    t0 = time.time()
    print("\n=== Loading all 5 Qwen3-Base extracted caches ===")
    states: dict[str, dict[str, np.ndarray]] = {}
    provs: dict[str, dict[str, Any]] = {}
    for mk in LADDER_SMALL_TO_LARGE:
        npz_p = cache_dir / f"{mk}_states.npz"
        prov_p = cache_dir / f"{mk}_provenance.json"
        if not npz_p.exists() or not prov_p.exists():
            raise FileNotFoundError(f"Missing extracted cache for {mk}: {npz_p}")
        data = np.load(npz_p)
        states[mk] = {k: data[k] for k in data.files}
        assert_all_float16_finite(states[mk], f"load:{mk}")  # Section B.6
        provs[mk] = json.loads(prov_p.read_text(encoding="utf-8"))
        assert provs[mk]["passage_manifest_sha256"] == passages_bundle["manifest_sha256"]
        assert provs[mk]["chain_suite_sha256"] == chain_suite["suite_sha256"]
        # Verify tok4 never touches position 0 on any passage
        min_len = int(np.min(states[mk]["passage_lens"]))
        assert min(tok4_positions(min_len)) >= 1, f"{mk} min_len={min_len} hit pos0 in tok4!"

    tr_idx = passages_bundle["train_idx"]
    te_idx = passages_bundle["test_idx"]
    tok4_groups_tr = np.repeat(np.arange(len(tr_idx), dtype=np.int64), len(TOK4_FRACS))

    # -----------------------------------------------------------------------
    # PART 1: Native Ladder (Section B.1/B.2/B.3: tok4 PRIMARY; passage_mean
    # diagnostic flagged for pos0 sink + shared length; offline pos0 effect)
    # -----------------------------------------------------------------------
    print("\n=== Part 1: Native Ladder (tok4 PRIMARY; whitened CKA & left-out R^2 vs 14B) ===", flush=True)
    step1_tok4_primary: dict[str, Any] = {}
    step1_passage_mean_diag: dict[str, Any] = {}
    cross_depth_cka_train: dict[str, list[list[float]]] = {}
    cross_depth_cka_test: dict[str, list[list[float]]] = {}
    cross_depth_cka_pmean_diag_train: dict[str, list[list[float]]] = {}
    cross_depth_cka_pmean_diag_test: dict[str, list[list[float]]] = {}
    pos0_offline_effect: dict[str, dict[str, dict[str, float]]] = {}

    Y14_pm = states["qwen3_14b_base"]["passage_mean"].astype(np.float64)   # [2000, 5, 5120]
    Y14_t4 = states["qwen3_14b_base"]["passage_tok4"].astype(np.float64)   # [2000, 4, 5, 5120]

    # Section B.3: Offline position-0 effect for ALL 5 models (including 14B)
    for mk in LADDER_SMALL_TO_LARGE:
        Xm_pm_all = states[mk]["passage_mean"].astype(np.float64)
        Xm_t4_all = states[mk]["passage_tok4"].astype(np.float64)
        L_all = states[mk]["passage_lens"]
        pos0_offline_effect[mk] = {
            f"d{pct}": compute_pos0_offline_effect(Xm_pm_all[:, di, :], Xm_t4_all[:, :, di, :], L_all, tr_idx, te_idx)
            for di, pct in enumerate(DEPTH_PCTS)
        }
        d50_eff = pos0_offline_effect[mk]["d50"]
        print(
            f"  [Pos0 Offline B.3] {mk:16s} d50: passage_mean R2(1/T)={d50_eff['r2_frob_inv_len_on_passage_mean_test']:.4f} "
            f"PC1={d50_eff['pc1_var_share_passage_mean_train']:.3f} |corr(PC1,1/T)|={d50_eff['abs_corr_pc1_with_inv_len_passage_mean_test']:.3f} | "
            f"tok4 PC1={d50_eff['pc1_var_share_tok4_mean_train']:.3f}",
            flush=True,
        )

    # Precompute 14B top-512 PCAs ONCE per depth (reused losslessly across all 4 models & all k in {64..512})
    max_k_pca = max(TOP_K_PRIMARY, max(TOP_K_DIAGNOSTICS))
    pca_14_t4 = [
        fit_top_k_pca(Y14_t4[tr_idx, :, di, :].reshape(-1, Y14_t4.shape[-1]), max_k_pca)
        for di in range(len(DEPTH_PCTS))
    ]
    pca_14_pm = [
        fit_top_k_pca(Y14_pm[tr_idx, di], max_k_pca)
        for di in range(len(DEPTH_PCTS))
    ]

    for mi, mk in enumerate(LADDER_SMALL_TO_LARGE[:-1]):
        Xm_pm = states[mk]["passage_mean"].astype(np.float64)
        Xm_t4 = states[mk]["passage_tok4"].astype(np.float64)
        step1_tok4_primary[mk] = {}
        step1_passage_mean_diag[mk] = {}

        # Precompute this model's top-512 PCAs ONCE per depth (reused losslessly across 5x5 CKA & k diagnostics)
        pca_m_t4 = [
            fit_top_k_pca(Xm_t4[tr_idx, :, di, :].reshape(-1, Xm_t4.shape[-1]), max_k_pca)
            for di in range(len(DEPTH_PCTS))
        ]
        pca_m_pm = [
            fit_top_k_pca(Xm_pm[tr_idx, di], max_k_pca)
            for di in range(len(DEPTH_PCTS))
        ]

        # Section B.2: 5x5 cross-depth whitened CKA matrix strictly on tok4 (never pos0!)
        mat_tr = np.zeros((len(DEPTH_PCTS), len(DEPTH_PCTS)), dtype=np.float64)
        mat_te = np.zeros((len(DEPTH_PCTS), len(DEPTH_PCTS)), dtype=np.float64)
        mat_pm_tr = np.zeros((len(DEPTH_PCTS), len(DEPTH_PCTS)), dtype=np.float64)
        mat_pm_te = np.zeros((len(DEPTH_PCTS), len(DEPTH_PCTS)), dtype=np.float64)
        for di_m in range(len(DEPTH_PCTS)):
            Xm_t4_tr_d = Xm_t4[tr_idx, :, di_m, :].reshape(-1, Xm_t4.shape[-1])
            Xm_t4_te_d = Xm_t4[te_idx, :, di_m, :].reshape(-1, Xm_t4.shape[-1])
            for di_14 in range(len(DEPTH_PCTS)):
                Y14_t4_tr_d = Y14_t4[tr_idx, :, di_14, :].reshape(-1, Y14_t4.shape[-1])
                Y14_t4_te_d = Y14_t4[te_idx, :, di_14, :].reshape(-1, Y14_t4.shape[-1])
                res_t4_c = whitened_cka_train_test(
                    Xm_t4_tr_d, Y14_t4_tr_d, Xm_t4_te_d, Y14_t4_te_d, k=TOP_K_PRIMARY,
                    pca_x=pca_m_t4[di_m], pca_y=pca_14_t4[di_14],
                )
                mat_tr[di_m, di_14] = res_t4_c["whitened_cka_train"]
                mat_te[di_m, di_14] = res_t4_c["whitened_cka_test"]
                res_pm_c = whitened_cka_train_test(
                    Xm_pm[tr_idx, di_m], Y14_pm[tr_idx, di_14],
                    Xm_pm[te_idx, di_m], Y14_pm[te_idx, di_14],
                    k=TOP_K_PRIMARY,
                    pca_x=pca_m_pm[di_m], pca_y=pca_14_pm[di_14],
                )
                mat_pm_tr[di_m, di_14] = res_pm_c["whitened_cka_train"]
                mat_pm_te[di_m, di_14] = res_pm_c["whitened_cka_test"]
        cross_depth_cka_train[mk] = [[round(float(x), 6) for x in row] for row in mat_tr]
        cross_depth_cka_test[mk] = [[round(float(x), 6) for x in row] for row in mat_te]
        cross_depth_cka_pmean_diag_train[mk] = [[round(float(x), 6) for x in row] for row in mat_pm_tr]
        cross_depth_cka_pmean_diag_test[mk] = [[round(float(x), 6) for x in row] for row in mat_pm_te]

        for di, pct in enumerate(DEPTH_PCTS):
            dk = f"d{pct}"
            # Primary (Section B.1): tok4 aligned single-token states (25/50/75/100%, never pos0)
            X_t4_tr = Xm_t4[tr_idx, :, di, :].reshape(-1, Xm_t4.shape[-1])
            Y_t4_tr = Y14_t4[tr_idx, :, di, :].reshape(-1, Y14_t4.shape[-1])
            X_t4_te = Xm_t4[te_idx, :, di, :].reshape(-1, Xm_t4.shape[-1])
            Y_t4_te = Y14_t4[te_idx, :, di, :].reshape(-1, Y14_t4.shape[-1])
            res_primary = eval_step1_pair_metrics(
                X_t4_tr, Y_t4_tr, X_t4_te, Y_t4_te,
                k=TOP_K_PRIMARY,
                seed_offset=mi * 100 + di * 10,
                groups_tr=tok4_groups_tr,
                n_train_refits=3,
                pca_x=pca_m_t4[di],
                pca_y=pca_14_t4[di],
            )
            diag_ks = {}
            for kd in TOP_K_DIAGNOSTICS:
                if kd == TOP_K_PRIMARY:
                    continue
                rk = eval_step1_pair_metrics(
                    X_t4_tr, Y_t4_tr, X_t4_te, Y_t4_te,
                    k=kd,
                    seed_offset=mi * 100 + di * 10 + kd,
                    groups_tr=tok4_groups_tr,
                    n_train_refits=0,
                    pca_x=pca_m_t4[di],
                    pca_y=pca_14_t4[di],
                )
                diag_ks[f"k{kd}"] = {
                    "whitened_cka": rk["whitened_cka"],
                    "r2_frob": rk["r2_frob"],
                    "r2_whitened": rk["r2_whitened"],
                    "y_topk_var_share": rk["y_topk_var_share"],
                }
            res_primary["other_k_diagnostics"] = diag_ks
            step1_tok4_primary[mk][dk] = res_primary

            # Diagnostic only (Section B.1): passage_mean (flagged for pos0 sink + shared length)
            res_pm = eval_step1_pair_metrics(
                Xm_pm[tr_idx, di], Y14_pm[tr_idx, di],
                Xm_pm[te_idx, di], Y14_pm[te_idx, di],
                k=TOP_K_PRIMARY,
                seed_offset=5000 + mi * 100 + di * 10,
                n_train_refits=0,
                pca_x=pca_m_pm[di],
                pca_y=pca_14_pm[di],
            )
            step1_passage_mean_diag[mk][dk] = {
                "diagnostic_flag": PASSAGE_MEAN_DIAG_FLAG,
                "whitened_cka": res_pm["whitened_cka"],
                "r2_frob": res_pm["r2_frob"],
                "r2_whitened": res_pm["r2_whitened"],
                "shuffled_wcka_mean": res_pm["shuffled_floor_test_perm"]["whitened_cka_mean"],
                "shuffled_r2f_mean": res_pm["shuffled_floor_test_perm"]["r2_frob_mean"],
            }
            print(
                f"  [Step1:tok4] {mk:16s} {dk}: wCKA={res_primary['whitened_cka']:.4f} "
                f"(shuf {res_primary['shuffled_floor_test_perm']['whitened_cka_mean']:.4f})  "
                f"R2_frob={res_primary['r2_frob']:.4f}  R2_w={res_primary['r2_whitened']:.4f}  "
                f"(pmean_diag wCKA={res_pm['whitened_cka']:.4f})",
                flush=True,
            )

    # -----------------------------------------------------------------------
    # PART 2A: Select 14B Value Layer & Lined-Up Layers (Strictly on Fit Split)
    # -----------------------------------------------------------------------
    print("\n=== Part 2A: Selecting 14B Value Layer & Fitting Direct/Stepwise Translators ===", flush=True)
    s14 = states["qwen3_14b_base"]
    s06 = states["qwen3_0p6b_base"]
    y0_fit = s14["fit_y0"].astype(np.float64)
    fit_layers_14 = s14["fit_layers"].tolist()
    fit_layers_06 = s06["fit_layers"].tolist()
    l14_to_pos = {li: idx for idx, li in enumerate(fit_layers_14)}
    l06_to_pos = {li: idx for idx, li in enumerate(fit_layers_06)}

    # Full-layer diagnostic running-value curve on 14B and 0.6B
    def _scan_value_curve(st_dict: dict[str, np.ndarray], layers_list: list[int]) -> list[dict[str, Any]]:
        rows = []
        y0 = st_dict["fit_y0"].astype(np.float64)
        for lpos, li in enumerate(layers_list):
            x0 = st_dict["fit_x0"][:, lpos, :].astype(np.float64)
            x1 = st_dict["fit_x1"][:, lpos, :].astype(np.float64)
            rf = fit_ridge_cv(x0, y0)
            r2_val = r2_frob(y0[:, None], rf["oof_pred"])
            diffs = x1 - x0
            mu_d = diffs.mean(axis=0)
            # Paired SNR: mean projection along unit mu_d divided by SE across 200 pairs
            u = mu_d / max(1e-12, float(np.linalg.norm(mu_d)))
            proj = diffs @ u
            snr = float(proj.mean() / max(1e-12, float(proj.std(ddof=1) / math.sqrt(len(proj)))))
            rows.append({
                "layer": int(li),
                "cv_r2_running_val": float(r2_val),
                "diff_l2_norm": float(np.linalg.norm(mu_d)),
                "diff_snr": float(snr),
            })
        return rows

    curve_14b = _scan_value_curve(s14, fit_layers_14)
    curve_06b = _scan_value_curve(s06, fit_layers_06)

    # Select 14B value layer among the 5 Step-1 grid depths {15, 30, 50, 70, 85}%
    grid_14_metrics = []
    for di, pct in enumerate(DEPTH_PCTS):
        li = MODEL_SPECS["qwen3_14b_base"]["depth_layers"][pct]
        rec = next(r for r in curve_14b if r["layer"] == li)
        # Also compute distractor-chain control cosine & norm ratio at this depth
        c_diffs = s14["ctrl_xd1"][:, di, :].astype(np.float64) - s14["ctrl_x0"][:, di, :].astype(np.float64)
        c_mu = c_diffs.mean(axis=0)
        lpos = l14_to_pos[li]
        a_mu = (s14["fit_x1"][:, lpos, :].astype(np.float64) - s14["fit_x0"][:, lpos, :].astype(np.float64)).mean(axis=0)
        cos_ac = float(np.dot(a_mu, c_mu) / max(1e-12, np.linalg.norm(a_mu) * np.linalg.norm(c_mu)))
        grid_14_metrics.append({
            "depth_pct": int(pct),
            "depth_idx": int(di),
            "layer": int(li),
            "cv_r2_running_val": rec["cv_r2_running_val"],
            "diff_l2_norm": rec["diff_l2_norm"],
            "diff_snr": rec["diff_snr"],
            "distractor_ctrl_diff_l2": float(np.linalg.norm(c_mu)),
            "asked_vs_distractor_cos": cos_ac,
        })

    best_14_grid = max(grid_14_metrics, key=lambda r: (round(r["cv_r2_running_val"], 6), r["diff_snr"]))
    d_star_idx = best_14_grid["depth_idx"]
    d_star_pct = best_14_grid["depth_pct"]
    layer_14_star = best_14_grid["layer"]
    print(
        f"  [14B Value Layer Selected] d{d_star_pct}% (L{layer_14_star}): "
        f"CV R^2={best_14_grid['cv_r2_running_val']:.4f}, SNR={best_14_grid['diff_snr']:.2f}, "
        f"asked_vs_distractor_cos={best_14_grid['asked_vs_distractor_cos']:.4f}",
        flush=True,
    )

    # Lined-up depth per smaller model via Step-1 train whitened CKA to 14B@d_star
    lined_up_depth_idx: dict[str, int] = {"qwen3_14b_base": d_star_idx}
    lined_up_info: dict[str, Any] = {}
    for mk in LADDER_SMALL_TO_LARGE[:-1]:
        col_tr = [cross_depth_cka_train[mk][r][d_star_idx] for r in range(len(DEPTH_PCTS))]
        best_di = int(np.argmax(col_tr))
        lined_up_depth_idx[mk] = best_di
        pct_m = DEPTH_PCTS[best_di]
        lined_up_info[mk] = {
            "cka_aligned_depth_pct": int(pct_m),
            "cka_aligned_layer": int(MODEL_SPECS[mk]["depth_layers"][pct_m]),
            "matches_14b_relative_depth": bool(best_di == d_star_idx),
            "train_wcka_to_14b_dstar_by_depth": {f"d{p}": float(col_tr[i]) for i, p in enumerate(DEPTH_PCTS)},
        }
        print(
            f"  [Lined-Up Layer] {mk:16s} -> d{pct_m}% (L{MODEL_SPECS[mk]['depth_layers'][pct_m]}), "
            f"matches_rel={best_di == d_star_idx}",
            flush=True,
        )

    # Extract raw +1 difference vectors in 14B (at d_star) and native 0.6B (at its lined-up layer)
    lpos_14_star = l14_to_pos[layer_14_star]
    delta_14b = (
        s14["fit_x1"][:, lpos_14_star, :].astype(np.float64)
        - s14["fit_x0"][:, lpos_14_star, :].astype(np.float64)
    ).mean(axis=0)
    # 14B mean of the 100 unasked +1 distractor control pairs at d_star (Amendment 2026-12-04 ~12:15 PT)
    delta_14b_distractor = (
        s14["ctrl_xd1"][:, d_star_idx, :].astype(np.float64)
        - s14["ctrl_x0"][:, d_star_idx, :].astype(np.float64)
    ).mean(axis=0)

    di_06 = lined_up_depth_idx["qwen3_0p6b_base"]
    pct_06 = DEPTH_PCTS[di_06]
    layer_06_star = MODEL_SPECS["qwen3_0p6b_base"]["depth_layers"][pct_06]
    lpos_06_star = l06_to_pos[layer_06_star]
    fit_x0_06_star = s06["fit_x0"][:, lpos_06_star, :].astype(np.float64)
    delta_06b_native = (
        s06["fit_x1"][:, lpos_06_star, :].astype(np.float64)
        - fit_x0_06_star
    ).mean(axis=0)
    delta_06b_distractor_native = (
        s06["ctrl_xd1"][:, di_06, :].astype(np.float64)
        - s06["ctrl_x0"][:, di_06, :].astype(np.float64)
    ).mean(axis=0)
    r_nat = float(np.linalg.norm(delta_06b_native))

    # Assert shared-tokenizer alignment of fit_chain_allpos across all 5 models
    ref_chain_tok_sha = provs["qwen3_14b_base"]["fit_chain_allpos_tok_sha256"]
    for mk in LADDER_SMALL_TO_LARGE:
        assert provs[mk]["fit_chain_allpos_tok_sha256"] == ref_chain_tok_sha, (
            f"chain_allpos tokenizer mismatch on {mk}"
        )

    # Fit Direct (14 -> 0.6) and Stepwise (14 -> 8 -> 4 -> 1.7 -> 0.6) Ridge maps
    # on Step-1 prose (tok4 primary, passage_mean diagnostic) AND on domain-matched fit chains (chain_allpos secondary).
    def _fit_translators(rep_kind: str) -> dict[str, Any]:
        def get_tr_te(mk: str):
            di_m = lined_up_depth_idx[mk]
            if rep_kind == "tok4":
                arr = states[mk]["passage_tok4"].astype(np.float64)
                Xtr = arr[tr_idx, :, di_m, :].reshape(-1, arr.shape[-1])
                Xte = arr[te_idx, :, di_m, :].reshape(-1, arr.shape[-1])
                return Xtr, Xte, tok4_groups_tr
            if rep_kind == "chain_allpos":
                arr = states[mk]["fit_chain_allpos"].astype(np.float64)
                grps = states[mk]["fit_chain_allpos_groups"].astype(np.int64)
                # All 200 fit chains' aligned target-chain positions (5-fold chain-grouped CV);
                # evaluate out-of-domain generalization on Step-1 test tok4 for comparison!
                te_arr = states[mk]["passage_tok4"].astype(np.float64)
                Xte = te_arr[te_idx, :, di_m, :].reshape(-1, te_arr.shape[-1])
                return arr[:, di_m, :], Xte, grps
            arr = states[mk]["passage_mean"].astype(np.float64)
            return arr[tr_idx, di_m], arr[te_idx, di_m], None

        X14_tr, X14_te, g_tr = get_tr_te("qwen3_14b_base")
        X06_tr, X06_te, _ = get_tr_te("qwen3_0p6b_base")
        fit_dir = fit_ridge_cv(X14_tr, X06_tr, groups=g_tr)
        v_dir = delta_14b @ fit_dir["W"]
        v_dist_dir = delta_14b_distractor @ fit_dir["W"]
        r2_dir_te = r2_frob(X06_te, predict_ridge(X14_te, fit_dir))
        r2_dir_oof = r2_frob(X06_tr, fit_dir["oof_pred"])

        W_comp = None
        edge_stats = {}
        cur_te = X14_te
        for src, dst in LADDER_DOWN_EDGES:
            Xs_tr, Xs_te, g_s = get_tr_te(src)
            Xd_tr, Xd_te, _ = get_tr_te(dst)
            f_edge = fit_ridge_cv(Xs_tr, Xd_tr, groups=g_s)
            edge_r2_direct = r2_frob(Xd_te, predict_ridge(Xs_te, f_edge))
            edge_r2_oof = r2_frob(Xd_tr, f_edge["oof_pred"])
            cur_te = predict_ridge(cur_te, f_edge)
            W_comp = f_edge["W"] if W_comp is None else (W_comp @ f_edge["W"])
            edge_stats[f"{src}_to_{dst}"] = {
                "best_alpha_mult": float(f_edge["best_alpha_mult"]),
                "cv_oof_r2_frob": float(edge_r2_oof),
                "step1_test_r2_frob": float(edge_r2_direct),
            }
        v_step = delta_14b @ W_comp
        v_dist_step = delta_14b_distractor @ W_comp
        r2_step_te = r2_frob(X06_te, cur_te)

        def cos(a, b):
            return float(np.dot(a, b) / max(1e-12, np.linalg.norm(a) * np.linalg.norm(b)))

        return {
            "v_direct": v_dir,
            "v_stepwise": v_step,
            "v_distractor_direct": v_dist_dir,
            "v_distractor_stepwise": v_dist_step,
            "diagnostics": {
                "rep_kind": rep_kind,
                "n_train_rows": int(X14_tr.shape[0]),
                "direct_best_alpha_mult": float(fit_dir["best_alpha_mult"]),
                "direct_cv_oof_r2_frob": float(r2_dir_oof),
                "direct_step1_test_r2_frob": float(r2_dir_te),
                "stepwise_step1_test_r2_frob": float(r2_step_te),
                "edge_stats": edge_stats,
                "raw_l2_direct": float(np.linalg.norm(v_dir)),
                "raw_l2_stepwise": float(np.linalg.norm(v_step)),
                "raw_l2_distractor_direct": float(np.linalg.norm(v_dist_dir)),
                "raw_l2_distractor_stepwise": float(np.linalg.norm(v_dist_step)),
                "raw_l2_native_0p6b": float(r_nat),
                "cos_direct_vs_native": cos(v_dir, delta_06b_native),
                "cos_stepwise_vs_native": cos(v_step, delta_06b_native),
                "cos_direct_vs_stepwise": cos(v_dir, v_step),
                "cos_direct_vs_distractor_direct": cos(v_dir, v_dist_dir),
                "cos_stepwise_vs_distractor_stepwise": cos(v_step, v_dist_step),
            },
        }

    trans_tok4 = _fit_translators("tok4")
    trans_chain = _fit_translators("chain_allpos")
    trans_pmean = _fit_translators("passage_mean")
    print(
        f"  [Translator tok4]  cos(dir,nat)={trans_tok4['diagnostics']['cos_direct_vs_native']:.4f}, "
        f"cos(step,nat)={trans_tok4['diagnostics']['cos_stepwise_vs_native']:.4f}, "
        f"cos(dir,step)={trans_tok4['diagnostics']['cos_direct_vs_stepwise']:.4f}",
        flush=True,
    )
    print(
        f"  [Translator chain] cos(dir,nat)={trans_chain['diagnostics']['cos_direct_vs_native']:.4f}, "
        f"cos(step,nat)={trans_chain['diagnostics']['cos_stepwise_vs_native']:.4f}, "
        f"cos(dir,step)={trans_chain['diagnostics']['cos_direct_vs_stepwise']:.4f}",
        flush=True,
    )
    print(
        f"  [Translator pmean] cos(dir,nat)={trans_pmean['diagnostics']['cos_direct_vs_native']:.4f}, "
        f"cos(step,nat)={trans_pmean['diagnostics']['cos_stepwise_vs_native']:.4f}",
        flush=True,
    )

    # -----------------------------------------------------------------------
    # PART 2B: Causal Intervention Sweep in Qwen3-0.6B-Base (Val -> Locked Test)
    # -----------------------------------------------------------------------
    print(f"\n=== Part 2B: Causal Edit Sweep in Qwen3-0.6B-Base at L{layer_06_star} (d{pct_06}%) ===", flush=True)
    _configure_cuda_strict()
    tok, model_06 = _load_qwen3_bf16(MODEL_SPECS["qwen3_0p6b_base"]["hf_id"], local_only=local_only)
    wrap = chain_suite["wrap"]
    val_ids = [tok.encode(wrap(r["base"]["body_prefix"]), add_special_tokens=True) for r in chain_suite["val_chains"]]
    val_gold = [int(r["base"]["answer"]) for r in chain_suite["val_chains"]]
    test_ids = [tok.encode(wrap(r["base"]["body_prefix"]), add_special_tokens=True) for r in chain_suite["test_chains"]]
    test_gold = [int(r["base"]["answer"]) for r in chain_suite["test_chains"]]

    base_val = _run_0p6b_greedy_batch_edit(model_06, tok, val_ids, layer_06_star, None)
    base_test = _run_0p6b_greedy_batch_edit(model_06, tok, test_ids, layer_06_star, None)
    val_acc = float(np.mean([p == g for p, g in zip(base_val["preds"], val_gold)]))
    test_acc = float(np.mean([p == g for p, g in zip(base_test["preds"], test_gold)]))
    val_valid = float(np.mean([p is not None for p in base_val["preds"]]))
    test_valid = float(np.mean([p is not None for p in base_test["preds"]]))
    print(
        f"  [0.6B Baseline] val_acc={val_acc:.3f} (valid={val_valid:.3f}), "
        f"test_acc={test_acc:.3f} (valid={test_valid:.3f})",
        flush=True,
    )

    def _unit(v: np.ndarray) -> np.ndarray:
        return v / max(1e-12, float(np.linalg.norm(v)))

    # Fixed 20 isotropic random unit vectors in R^1024 (primary locked random control)
    rng_rand = np.random.default_rng(SEED_RANDOM_DIRS)
    rand_units = rng_rand.standard_normal((N_RANDOM_DIRS, MODEL_SPECS["qwen3_0p6b_base"]["hidden_size"]))
    rand_units = rand_units / np.linalg.norm(rand_units, axis=1, keepdims=True)

    # Secondary Control 1(a): K=20 covariance-matched random unit vectors in 0.6B drawn from N(0, Sigma)
    # of its own fit-split chain states (`fit_x0`) at the lined-up layer (Amendment 2026-12-04 ~12:15 PT).
    cov_rand_units = sample_cov_matched_units(fit_x0_06_star, N_RANDOM_DIRS, SEED_COV_RAND_DIRS)

    methods = {
        "direct_tok4": _unit(trans_tok4["v_direct"]),
        "stepwise_tok4": _unit(trans_tok4["v_stepwise"]),
        "direct_chain_secondary": _unit(trans_chain["v_direct"]),
        "stepwise_chain_secondary": _unit(trans_chain["v_stepwise"]),
        "native_0p6b_ceiling": _unit(delta_06b_native),
        "direct_pmean_diag": _unit(trans_pmean["v_direct"]),
        "stepwise_pmean_diag": _unit(trans_pmean["v_stepwise"]),
    }

    # Secondary Control 1(b): matched translated distractor unit vector for each method
    distractor_units = {
        "direct_tok4": _unit(trans_tok4["v_distractor_direct"]),
        "stepwise_tok4": _unit(trans_tok4["v_distractor_stepwise"]),
        "direct_chain_secondary": _unit(trans_chain["v_distractor_direct"]),
        "stepwise_chain_secondary": _unit(trans_chain["v_distractor_stepwise"]),
        "native_0p6b_ceiling": _unit(delta_06b_distractor_native),
        "direct_pmean_diag": _unit(trans_pmean["v_distractor_direct"]),
        "stepwise_pmean_diag": _unit(trans_pmean["v_distractor_stepwise"]),
    }

    def _run_sweep_for_unit(
        u_vec: np.ndarray,
        prompt_ids,
        base_preds,
        gold_vals,
        target_delta: int = 1,
        edit_layer: int | None = None,
        scale_r: float | None = None,
    ):
        el = layer_06_star if edit_layer is None else int(edit_layer)
        sr = r_nat if scale_r is None else float(scale_r)
        sweep = {}
        for alpha in STRENGTH_SWEEP_ALPHAS:
            vec = torch.tensor(u_vec * (float(alpha) * sr), dtype=torch.bfloat16, device="cuda:0")
            res = _run_0p6b_greedy_batch_edit(model_06, tok, prompt_ids, el, vec)
            sc = _score_edit_outcomes(base_preds, res["preds"], gold_vals, target_delta=target_delta)
            sc["_preds"] = res["preds"]
            sc["_logits"] = res["first_tok_logits_digits"]
            sweep[str(alpha)] = sc
        return sweep

    def _eval_k20_bank_at_alpha(
        unit_bank: np.ndarray,
        alpha: float,
        seed_off: int,
        edit_layer: int | None = None,
        scale_r: float | None = None,
    ) -> dict[str, Any]:
        el = layer_06_star if edit_layer is None else int(edit_layer)
        sr = r_nat if scale_r is None else float(scale_r)
        per_dir_plus1 = []
        per_dir_other = []
        per_dir_rates = []
        per_dir_opp = []
        per_dir_unch = []
        per_dir_inv = []
        per_dir_preds = []
        per_dir_logits = []
        for k_idx in range(unit_bank.shape[0]):
            vec = torch.tensor(unit_bank[k_idx] * (float(alpha) * sr), dtype=torch.bfloat16, device="cuda:0")
            res = _run_0p6b_greedy_batch_edit(model_06, tok, test_ids, el, vec)
            sc = _score_edit_outcomes(base_test["preds"], res["preds"], test_gold, target_delta=1)
            per_dir_plus1.append(sc["move_target_arr"])
            per_dir_other.append(sc["other_move_arr"])
            per_dir_rates.append(sc["move_target_rate"])
            per_dir_opp.append(sc["move_opp_rate"])
            per_dir_unch.append(sc["unchanged_rate"])
            per_dir_inv.append(sc["invalid_rate"])
            per_dir_preds.append(_preds_to_i32(res["preds"]))
            per_dir_logits.append(res["first_tok_logits_digits"])
        stack_plus1 = np.stack(per_dir_plus1, axis=0)
        mean_plus1 = np.mean(stack_plus1, axis=0)
        mean_other = np.mean(np.stack(per_dir_other, axis=0), axis=0)
        return {
            "per_item_plus1": mean_plus1,
            "per_dir_plus1": stack_plus1.astype(np.float32),
            "per_dir_preds": np.stack(per_dir_preds, axis=0),
            "per_dir_logits": np.stack(per_dir_logits, axis=0).astype(np.float32),
            "summary": {
                "move_plus1_rate_mean": float(mean_plus1.mean()),
                "move_plus1_rate_ci95_items": bootstrap_ci_1d(mean_plus1, N_BOOT_STEP2, SEED_BOOT_STEP2 + seed_off),
                "move_plus1_rate_sd_across_20dirs": float(np.std(per_dir_rates, ddof=1)),
                "other_move_rate_mean": float(mean_other.mean()),
                "move_minus1_rate_mean": float(np.mean(per_dir_opp)),
                "unchanged_rate_mean": float(np.mean(per_dir_unch)),
                "invalid_rate_mean": float(np.mean(per_dir_inv)),
            },
        }

    # Section B.5: Collect complete per-item numeric cache (ZERO text!) for paired hub-vs-direct CIs
    per_item_cache: dict[str, np.ndarray] = {
        "test_gold": np.asarray(test_gold, dtype=np.int32),
        "val_gold": np.asarray(val_gold, dtype=np.int32),
        "base_test_preds": _preds_to_i32(base_test["preds"]),
        "base_test_logits_digits": base_test["first_tok_logits_digits"].astype(np.float32),
        "base_val_preds": _preds_to_i32(base_val["preds"]),
        "base_val_logits_digits": base_val["first_tok_logits_digits"].astype(np.float32),
    }

    # Evaluate locked isotropic random equal-norm baseline across ALL alphas on test
    print("  Evaluating 20 isotropic random equal-norm directions across strength sweep...", flush=True)
    rand_test_by_alpha: dict[str, np.ndarray] = {}
    rand_test_summary: dict[str, dict[str, Any]] = {}
    for alpha in STRENGTH_SWEEP_ALPHAS:
        ev_r = _eval_k20_bank_at_alpha(rand_units, float(alpha), int(alpha * 100))
        a_tag = str(alpha).replace(".", "p")
        rand_test_by_alpha[str(alpha)] = ev_r["per_item_plus1"]
        rand_test_summary[str(alpha)] = ev_r["summary"]
        per_item_cache[f"iso_rand_a{a_tag}_per_item_plus1"] = ev_r["per_item_plus1"].astype(np.float32)
        per_item_cache[f"iso_rand_a{a_tag}_per_dir_preds"] = ev_r["per_dir_preds"]
        per_item_cache[f"iso_rand_a{a_tag}_per_dir_logits"] = ev_r["per_dir_logits"]

    # Cache covariance-matched K=20 evaluations lazily per unique selected alpha*
    cov_rand_cache: dict[str, dict[str, Any]] = {}

    # Section B.4: Precompute base next-token logprobs on N=64 held-out Step-1 neutral prose passages
    # for the secondary neutral-text side-effect budget dose (KL <= 0.05 nats; zero task labels!)
    import torch.nn.functional as F
    neut_pass_ids = [
        tok.encode(passages_bundle["passages"][int(idx)]["text"], add_special_tokens=True)[:MAX_PASSAGE_TOKENS]
        for idx in te_idx[:NEUTRAL_KL_N_PASSAGES]
    ]
    neut_base_logprobs = []
    with torch.inference_mode():
        for ids in neut_pass_ids:
            inp = torch.tensor([ids], dtype=torch.long, device="cuda:0")
            out_n = model_06(input_ids=inp, use_cache=False)
            neut_base_logprobs.append(F.log_softmax(out_n.logits[0, -1].float(), dim=-1))

    # Evaluate each method on val (to lock alpha*) and on locked test (full sweep + selected alpha* + specificity controls)
    method_results: dict[str, Any] = {}
    test_arr_at_star: dict[str, np.ndarray] = {}
    alpha_star_map: dict[str, float] = {}
    neutral_budget_results: dict[str, Any] = {}

    for m_idx, (mname, u_vec) in enumerate(methods.items()):
        val_sw = _run_sweep_for_unit(u_vec, val_ids, base_val["preds"], val_gold, target_delta=1)
        # Lock alpha* strictly on N_val=100 (tie-breaker: smallest alpha)
        best_alpha = max(
            STRENGTH_SWEEP_ALPHAS,
            key=lambda a: (round(val_sw[str(a)]["move_target_rate"], 6), -float(a)),
        )
        alpha_star_map[mname] = float(best_alpha)
        test_sw = _run_sweep_for_unit(u_vec, test_ids, base_test["preds"], test_gold, target_delta=1)

        # Sign-flip (-alpha*) symmetry check on locked test chains (does -v move answer by -1?)
        neg_vec = torch.tensor((-u_vec) * (float(best_alpha) * r_nat), dtype=torch.bfloat16, device="cuda:0")
        neg_res = _run_0p6b_greedy_batch_edit(model_06, tok, test_ids, layer_06_star, neg_vec)
        neg_sc = _score_edit_outcomes(base_test["preds"], neg_res["preds"], test_gold, target_delta=-1)

        # Secondary Specificity Control 1(a): K=20 covariance-matched random directions at best_alpha
        a_key = str(best_alpha)
        if a_key not in cov_rand_cache:
            print(f"  Evaluating K=20 covariance-matched random directions at alpha*={best_alpha}...", flush=True)
            cov_rand_cache[a_key] = _eval_k20_bank_at_alpha(
                cov_rand_units, float(best_alpha), 50000 + int(best_alpha * 100)
            )
            a_tag = a_key.replace(".", "p")
            per_item_cache[f"cov_rand_a{a_tag}_per_item_plus1"] = cov_rand_cache[a_key]["per_item_plus1"].astype(np.float32)
            per_item_cache[f"cov_rand_a{a_tag}_per_dir_preds"] = cov_rand_cache[a_key]["per_dir_preds"]
            per_item_cache[f"cov_rand_a{a_tag}_per_dir_logits"] = cov_rand_cache[a_key]["per_dir_logits"]
        cov_r_arr = cov_rand_cache[a_key]["per_item_plus1"]
        cov_r_sum = cov_rand_cache[a_key]["summary"]

        # Secondary Specificity Control 1(b): translated distractor direction at best_alpha
        dist_u = distractor_units[mname]
        dist_vec = torch.tensor(dist_u * (float(best_alpha) * r_nat), dtype=torch.bfloat16, device="cuda:0")
        dist_res = _run_0p6b_greedy_batch_edit(model_06, tok, test_ids, layer_06_star, dist_vec)
        dist_sc = _score_edit_outcomes(base_test["preds"], dist_res["preds"], test_gold, target_delta=1)
        dist_arr = dist_sc["move_target_arr"]

        arr_star = test_sw[a_key]["move_target_arr"]
        rand_star = rand_test_by_alpha[a_key]
        test_arr_at_star[mname] = arr_star

        # Section B.5: Store per-item predictions, digit logits, & control arrays for this method
        per_item_cache[f"method_{mname}_star_preds"] = _preds_to_i32(test_sw[a_key]["_preds"])
        per_item_cache[f"method_{mname}_star_logits"] = test_sw[a_key]["_logits"].astype(np.float32)
        per_item_cache[f"method_{mname}_star_plus1"] = arr_star.astype(np.float32)
        per_item_cache[f"method_{mname}_neg_preds"] = _preds_to_i32(neg_res["preds"])
        per_item_cache[f"method_{mname}_neg_logits"] = neg_res["first_tok_logits_digits"].astype(np.float32)
        per_item_cache[f"method_{mname}_dist_preds"] = _preds_to_i32(dist_res["preds"])
        per_item_cache[f"method_{mname}_dist_logits"] = dist_res["first_tok_logits_digits"].astype(np.float32)
        per_item_cache[f"method_{mname}_dist_plus1"] = dist_arr.astype(np.float32)

        # Section B.4: Secondary dose fixed by neutral-text side-effect budget (KL <= 0.05 nats)
        nb_info = _measure_neutral_kl_budget_dose(
            model_06, neut_pass_ids, neut_base_logprobs, layer_06_star, u_vec, r_nat, STRENGTH_SWEEP_ALPHAS,
        )
        nb_a_key = str(nb_info["chosen_alpha"])
        nb_arr = test_sw[nb_a_key]["move_target_arr"]
        nb_rand = rand_test_by_alpha[nb_a_key]
        if nb_a_key not in cov_rand_cache:
            cov_rand_cache[nb_a_key] = _eval_k20_bank_at_alpha(
                cov_rand_units, float(nb_info["chosen_alpha"]), 55000 + int(float(nb_info["chosen_alpha"]) * 100)
            )
            a_tag = nb_a_key.replace(".", "p")
            per_item_cache[f"cov_rand_a{a_tag}_per_item_plus1"] = cov_rand_cache[nb_a_key]["per_item_plus1"].astype(np.float32)
            per_item_cache[f"cov_rand_a{a_tag}_per_dir_preds"] = cov_rand_cache[nb_a_key]["per_dir_preds"]
            per_item_cache[f"cov_rand_a{a_tag}_per_dir_logits"] = cov_rand_cache[nb_a_key]["per_dir_logits"]
        nb_dist_vec = torch.tensor(dist_u * (float(nb_info["chosen_alpha"]) * r_nat), dtype=torch.bfloat16, device="cuda:0")
        nb_dist_res = _run_0p6b_greedy_batch_edit(model_06, tok, test_ids, layer_06_star, nb_dist_vec)
        nb_dist_sc = _score_edit_outcomes(base_test["preds"], nb_dist_res["preds"], test_gold, target_delta=1)
        nb_rate = float(nb_arr.mean())
        nb_ci_diff = bootstrap_ci_1d(nb_arr - nb_rand, N_BOOT_STEP2, SEED_BOOT_STEP2 + 12000 + m_idx)
        nb_ci_cov = bootstrap_ci_1d(nb_arr - cov_rand_cache[nb_a_key]["per_item_plus1"], N_BOOT_STEP2, SEED_BOOT_STEP2 + 13000 + m_idx)
        nb_ci_dist = bootstrap_ci_1d(nb_arr - nb_dist_sc["move_target_arr"], N_BOOT_STEP2, SEED_BOOT_STEP2 + 14000 + m_idx)
        neutral_budget_results[mname] = {
            **nb_info,
            "test_move_plus1_rate": nb_rate,
            "test_move_plus1_ci95": bootstrap_ci_1d(nb_arr, N_BOOT_STEP2, SEED_BOOT_STEP2 + 11000 + m_idx),
            "test_other_move_rate": float(test_sw[nb_a_key]["other_move_rate"]),
            "random_equal_norm_rate": float(nb_rand.mean()),
            "diff_minus_random_ci95": nb_ci_diff,
            "cov_rand_rate": float(cov_rand_cache[nb_a_key]["summary"]["move_plus1_rate_mean"]),
            "diff_minus_cov_rand_ci95": nb_ci_cov,
            "distractor_rate": float(nb_dist_sc["move_target_rate"]),
            "diff_minus_distractor_ci95": nb_ci_dist,
            "survives_trip_down_at_neutral_budget": bool((nb_rate >= 2.0 * float(nb_rand.mean())) and (nb_ci_diff[0] > 0.0)),
        }
        per_item_cache[f"method_{mname}_neutbudget_preds"] = _preds_to_i32(test_sw[nb_a_key]["_preds"])
        per_item_cache[f"method_{mname}_neutbudget_logits"] = test_sw[nb_a_key]["_logits"].astype(np.float32)
        per_item_cache[f"method_{mname}_neutbudget_plus1"] = nb_arr.astype(np.float32)

        rate_m = float(arr_star.mean())
        rate_r = float(rand_star.mean())
        ci_m = bootstrap_ci_1d(arr_star, N_BOOT_STEP2, SEED_BOOT_STEP2 + 1000 + m_idx)
        ci_diff = bootstrap_ci_1d(arr_star - rand_star, N_BOOT_STEP2, SEED_BOOT_STEP2 + 2000 + m_idx)
        ci_diff_2x = bootstrap_ci_1d(arr_star - 2.0 * rand_star, N_BOOT_STEP2, SEED_BOOT_STEP2 + 3000 + m_idx)
        ratio_vs_rand = float(rate_m / rate_r) if rate_r > 0 else (float("inf") if rate_m > 0 else 0.0)
        survives = bool((rate_m >= 2.0 * rate_r) and (ci_diff[0] > 0.0))

        # Specificity paired CIs & secondary reading
        ci_minus_cov = bootstrap_ci_1d(arr_star - cov_r_arr, N_BOOT_STEP2, SEED_BOOT_STEP2 + 4000 + m_idx)
        ci_minus_dist = bootstrap_ci_1d(arr_star - dist_arr, N_BOOT_STEP2, SEED_BOOT_STEP2 + 5000 + m_idx)
        ci_dist = bootstrap_ci_1d(dist_arr, N_BOOT_STEP2, SEED_BOOT_STEP2 + 6000 + m_idx)
        exceeds_cov = bool(ci_minus_cov[0] > 0.0)
        exceeds_dist = bool(ci_minus_dist[0] > 0.0)
        edit_is_specific = bool(exceeds_cov and exceeds_dist)

        method_results[mname] = {
            "val_selected_alpha": float(best_alpha),
            "val_selected_rate": float(val_sw[a_key]["move_target_rate"]),
            "test_at_selected_alpha": {
                "move_plus1_rate": rate_m,
                "move_plus1_ci95": ci_m,
                "other_move_rate": float(test_sw[a_key]["other_move_rate"]),
                "random_equal_norm_rate": rate_r,
                "random_equal_norm_other_move_rate": float(rand_test_summary[a_key]["other_move_rate_mean"]),
                "ratio_vs_random": None if math.isinf(ratio_vs_rand) else ratio_vs_rand,
                "ratio_is_inf_zero_random": bool(math.isinf(ratio_vs_rand)),
                "diff_minus_random": float(rate_m - rate_r),
                "diff_minus_random_ci95": ci_diff,
                "diff_minus_2x_random_ci95": ci_diff_2x,
                "move_plus1_rate_on_base_correct": float(test_sw[a_key]["move_target_rate_on_base_correct"]),
                "move_minus1_rate": float(test_sw[a_key]["move_opp_rate"]),
                "unchanged_rate": float(test_sw[a_key]["unchanged_rate"]),
                "other_int_rate": float(test_sw[a_key]["other_int_rate"]),
                "invalid_rate": float(test_sw[a_key]["invalid_rate"]),
                "survives_trip_down_verdict": survives,
            },
            "secondary_specificity_controls_at_selected_alpha": {
                "cov_matched_rand_20": {
                    **cov_r_sum,
                    "asked_minus_cov_rand": float(rate_m - cov_r_sum["move_plus1_rate_mean"]),
                    "asked_minus_cov_rand_paired_ci95": ci_minus_cov,
                    "exceeds_with_ci_gt_0": exceeds_cov,
                },
                "translated_distractor": {
                    "move_plus1_rate": float(dist_sc["move_target_rate"]),
                    "move_plus1_ci95": ci_dist,
                    "other_move_rate": float(dist_sc["other_move_rate"]),
                    "move_minus1_rate": float(dist_sc["move_opp_rate"]),
                    "unchanged_rate": float(dist_sc["unchanged_rate"]),
                    "other_int_rate": float(dist_sc["other_int_rate"]),
                    "invalid_rate": float(dist_sc["invalid_rate"]),
                    "asked_minus_distractor": float(rate_m - dist_sc["move_target_rate"]),
                    "asked_minus_distractor_paired_ci95": ci_minus_dist,
                    "exceeds_with_ci_gt_0": exceeds_dist,
                },
                "edit_is_specific_secondary_verdict": edit_is_specific,
            },
            "secondary_neutral_kl_budget_dose": neutral_budget_results[mname],
            "sign_flip_neg_alpha_check": {
                "neg_alpha": float(-best_alpha),
                "move_minus1_rate": float(neg_sc["move_target_rate"]),
                "move_plus1_rate": float(neg_sc["move_opp_rate"]),
                "other_move_rate": float(neg_sc["other_move_rate"]),
                "unchanged_rate": float(neg_sc["unchanged_rate"]),
                "invalid_rate": float(neg_sc["invalid_rate"]),
            },
            "val_sweep_rates": {str(a): float(val_sw[str(a)]["move_target_rate"]) for a in STRENGTH_SWEEP_ALPHAS},
            "test_sweep": {
                str(a): {
                    "move_plus1_rate": float(test_sw[str(a)]["move_target_rate"]),
                    "other_move_rate": float(test_sw[str(a)]["other_move_rate"]),
                    "move_minus1_rate": float(test_sw[str(a)]["move_opp_rate"]),
                    "unchanged_rate": float(test_sw[str(a)]["unchanged_rate"]),
                    "invalid_rate": float(test_sw[str(a)]["invalid_rate"]),
                }
                for a in STRENGTH_SWEEP_ALPHAS
            },
        }
        print(
            f"  [Test {mname:24s}] a*={best_alpha:4.2f} +1={rate_m:.3f} {ci_m} "
            f"isoR={rate_r:.3f} covR={cov_r_sum['move_plus1_rate_mean']:.3f} "
            f"dist={dist_sc['move_target_rate']:.3f} surv={survives} spec={edit_is_specific} | "
            f"neutKL a={nb_info['chosen_alpha']} +1={nb_rate:.3f}",
            flush=True,
        )

    # Section B.4: Share of native ceiling with paired 95% CI (only when native clearly exceeds all 3 controls!)
    nat_res = method_results["native_0p6b_ceiling"]
    native_clears_controls = bool(
        nat_res["test_at_selected_alpha"]["diff_minus_random_ci95"][0] > 0.0
        and nat_res["secondary_specificity_controls_at_selected_alpha"]["edit_is_specific_secondary_verdict"]
    )
    nat_arr = test_arr_at_star["native_0p6b_ceiling"]
    for m_idx, mname in enumerate(methods):
        method_results[mname]["share_of_native_ceiling_secondary"] = paired_ratio_ci_to_native(
            test_arr_at_star[mname], nat_arr, native_clears_controls, N_BOOT_STEP2, SEED_BOOT_STEP2 + 16000 + m_idx,
        )

    # Section B.4: Secondary write layer chosen by validation transfer across all 5 grid depths of 0.6B
    print("\n=== Part 2C (Section B.4): Secondary Write Layer Chosen by Validation Transfer ===", flush=True)
    val_transfer_layer_scan: dict[str, Any] = {}
    X14_t4_tr = states["qwen3_14b_base"]["passage_tok4"].astype(np.float64)[tr_idx, :, d_star_idx, :].reshape(-1, 5120)
    cand_fits: dict[int, dict[str, Any]] = {}
    for di_c, pct_c in enumerate(DEPTH_PCTS):
        li_c = MODEL_SPECS["qwen3_0p6b_base"]["depth_layers"][pct_c]
        lpos_c = l06_to_pos[li_c]
        x0_c = s06["fit_x0"][:, lpos_c, :].astype(np.float64)
        nat_c = (s06["fit_x1"][:, lpos_c, :].astype(np.float64) - x0_c).mean(axis=0)
        r_nat_c = float(np.linalg.norm(nat_c))
        X06_t4_tr_c = states["qwen3_0p6b_base"]["passage_tok4"].astype(np.float64)[tr_idx, :, di_c, :].reshape(-1, 1024)
        fit_dir_c = fit_ridge_cv(X14_t4_tr, X06_t4_tr_c, groups=tok4_groups_tr)
        v_dir_c = delta_14b @ fit_dir_c["W"]
        v_dist_c = delta_14b_distractor @ fit_dir_c["W"]
        val_sw_c = _run_sweep_for_unit(_unit(v_dir_c), val_ids, base_val["preds"], val_gold, target_delta=1, edit_layer=li_c, scale_r=r_nat_c)
        best_a_c = max(STRENGTH_SWEEP_ALPHAS, key=lambda a: (round(val_sw_c[str(a)]["move_target_rate"], 6), -float(a)))
        best_r_c = float(val_sw_c[str(best_a_c)]["move_target_rate"])
        val_transfer_layer_scan[f"d{pct_c}"] = {
            "depth_pct": int(pct_c),
            "layer": int(li_c),
            "val_best_alpha": float(best_a_c),
            "val_best_move_plus1_rate": best_r_c,
            "r_nat_layer": r_nat_c,
        }
        cand_fits[di_c] = {
            "pct": int(pct_c), "layer": int(li_c), "r_nat": r_nat_c, "x0": x0_c,
            "nat_u": _unit(nat_c), "dir_u": _unit(v_dir_c), "dist_u": _unit(v_dist_c),
            "val_best_alpha": float(best_a_c), "val_best_rate": best_r_c,
        }
        print(f"  [ValTransfer Scan] 0.6B d{pct_c}% (L{li_c}): val +1={best_r_c:.3f} at a={best_a_c}", flush=True)

    di_vt = max(range(len(DEPTH_PCTS)), key=lambda i: (round(cand_fits[i]["val_best_rate"], 6), -i))
    cf_vt = cand_fits[di_vt]
    if di_vt == di_06:
        val_transfer_secondary = {
            "selected_depth_pct": cf_vt["pct"],
            "selected_layer": cf_vt["layer"],
            "matches_tok4_cka_primary_layer": True,
            "layer_scan": val_transfer_layer_scan,
            "note": "Val-transfer selected the exact same write layer as tok4 CKA primary; see primary method_results['direct_tok4'].",
            "direct_tok4_test_move_plus1_rate": method_results["direct_tok4"]["test_at_selected_alpha"]["move_plus1_rate"],
            "direct_tok4_survives": method_results["direct_tok4"]["test_at_selected_alpha"]["survives_trip_down_verdict"],
            "direct_tok4_specific": method_results["direct_tok4"]["secondary_specificity_controls_at_selected_alpha"]["edit_is_specific_secondary_verdict"],
        }
    else:
        li_vt, r_vt, a_vt = cf_vt["layer"], cf_vt["r_nat"], cf_vt["val_best_alpha"]
        vec_vt = torch.tensor(cf_vt["dir_u"] * (a_vt * r_vt), dtype=torch.bfloat16, device="cuda:0")
        res_vt = _run_0p6b_greedy_batch_edit(model_06, tok, test_ids, li_vt, vec_vt)
        sc_vt = _score_edit_outcomes(base_test["preds"], res_vt["preds"], test_gold, target_delta=1)
        arr_vt = sc_vt["move_target_arr"]
        ev_iso_vt = _eval_k20_bank_at_alpha(rand_units, a_vt, 71000, edit_layer=li_vt, scale_r=r_vt)
        cov_u_vt = sample_cov_matched_units(cf_vt["x0"], N_RANDOM_DIRS, SEED_COV_RAND_DIRS + di_vt + 1)
        ev_cov_vt = _eval_k20_bank_at_alpha(cov_u_vt, a_vt, 72000, edit_layer=li_vt, scale_r=r_vt)
        dist_res_vt = _run_0p6b_greedy_batch_edit(model_06, tok, test_ids, li_vt, torch.tensor(cf_vt["dist_u"] * (a_vt * r_vt), dtype=torch.bfloat16, device="cuda:0"))
        dist_sc_vt = _score_edit_outcomes(base_test["preds"], dist_res_vt["preds"], test_gold, target_delta=1)
        # Native ceiling at val-transfer layer
        val_nat_vt = _run_sweep_for_unit(cf_vt["nat_u"], val_ids, base_val["preds"], val_gold, target_delta=1, edit_layer=li_vt, scale_r=r_vt)
        a_nat_vt = max(STRENGTH_SWEEP_ALPHAS, key=lambda a: (round(val_nat_vt[str(a)]["move_target_rate"], 6), -float(a)))
        nat_res_vt = _run_0p6b_greedy_batch_edit(model_06, tok, test_ids, li_vt, torch.tensor(cf_vt["nat_u"] * (float(a_nat_vt) * r_vt), dtype=torch.bfloat16, device="cuda:0"))
        nat_sc_vt = _score_edit_outcomes(base_test["preds"], nat_res_vt["preds"], test_gold, target_delta=1)

        ci_iso_vt = bootstrap_ci_1d(arr_vt - ev_iso_vt["per_item_plus1"], N_BOOT_STEP2, SEED_BOOT_STEP2 + 73000)
        ci_cov_vt = bootstrap_ci_1d(arr_vt - ev_cov_vt["per_item_plus1"], N_BOOT_STEP2, SEED_BOOT_STEP2 + 74000)
        ci_dist_vt = bootstrap_ci_1d(arr_vt - dist_sc_vt["move_target_arr"], N_BOOT_STEP2, SEED_BOOT_STEP2 + 75000)
        per_item_cache["valtransfer_dir_preds"] = _preds_to_i32(res_vt["preds"])
        per_item_cache["valtransfer_dir_logits"] = res_vt["first_tok_logits_digits"].astype(np.float32)
        per_item_cache["valtransfer_dir_plus1"] = arr_vt.astype(np.float32)
        per_item_cache["valtransfer_nat_preds"] = _preds_to_i32(nat_res_vt["preds"])
        per_item_cache["valtransfer_nat_logits"] = nat_res_vt["first_tok_logits_digits"].astype(np.float32)
        per_item_cache["valtransfer_iso_plus1"] = ev_iso_vt["per_item_plus1"].astype(np.float32)
        per_item_cache["valtransfer_cov_plus1"] = ev_cov_vt["per_item_plus1"].astype(np.float32)
        per_item_cache["valtransfer_dist_plus1"] = dist_sc_vt["move_target_arr"].astype(np.float32)
        val_transfer_secondary = {
            "selected_depth_pct": cf_vt["pct"],
            "selected_layer": cf_vt["layer"],
            "matches_tok4_cka_primary_layer": False,
            "layer_scan": val_transfer_layer_scan,
            "val_selected_alpha": float(a_vt),
            "direct_tok4_test_move_plus1_rate": float(arr_vt.mean()),
            "direct_tok4_test_ci95": bootstrap_ci_1d(arr_vt, N_BOOT_STEP2, SEED_BOOT_STEP2 + 76000),
            "iso_rand_rate": float(ev_iso_vt["summary"]["move_plus1_rate_mean"]),
            "diff_minus_iso_rand_ci95": ci_iso_vt,
            "cov_rand_rate": float(ev_cov_vt["summary"]["move_plus1_rate_mean"]),
            "diff_minus_cov_rand_ci95": ci_cov_vt,
            "distractor_rate": float(dist_sc_vt["move_target_rate"]),
            "diff_minus_distractor_ci95": ci_dist_vt,
            "native_ceiling_rate_at_vt_layer": float(nat_sc_vt["move_target_rate"]),
            "direct_tok4_survives": bool((float(arr_vt.mean()) >= 2.0 * float(ev_iso_vt["summary"]["move_plus1_rate_mean"])) and (ci_iso_vt[0] > 0.0)),
            "direct_tok4_specific": bool((ci_cov_vt[0] > 0.0) and (ci_dist_vt[0] > 0.0)),
        }

    del model_06
    gc.collect()
    torch.cuda.empty_cache()

    # Save complete per-item numeric cache (Section B.5)
    per_item_npz = out_report.with_name(out_report.stem + "_per_item_cache.npz")
    per_item_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez(per_item_npz, **per_item_cache)
    per_item_npz_sha = sha256_file(per_item_npz)
    print(f"  [Per-Item Cache B.5] Saved {per_item_npz.name} ({len(per_item_cache)} arrays, sha={per_item_npz_sha[:12]})", flush=True)

    def _pair_reading(dir_key: str, step_key: str, seed_off: int) -> dict[str, Any]:
        d_s = method_results[dir_key]["test_at_selected_alpha"]
        s_s = method_results[step_key]["test_at_selected_alpha"]
        d_sp = method_results[dir_key]["secondary_specificity_controls_at_selected_alpha"]
        s_sp = method_results[step_key]["secondary_specificity_controls_at_selected_alpha"]
        paired_diff = test_arr_at_star[step_key] - test_arr_at_star[dir_key]
        ci_diff = bootstrap_ci_1d(paired_diff, N_BOOT_STEP2, SEED_BOOT_STEP2 + seed_off)
        return {
            "direct_survives_trip_down": bool(d_s["survives_trip_down_verdict"]),
            "stepwise_survives_trip_down": bool(s_s["survives_trip_down_verdict"]),
            "direct_edit_is_specific_secondary": bool(d_sp["edit_is_specific_secondary_verdict"]),
            "stepwise_edit_is_specific_secondary": bool(s_sp["edit_is_specific_secondary_verdict"]),
            "direct_share_of_native_secondary": method_results[dir_key]["share_of_native_ceiling_secondary"],
            "stepwise_share_of_native_secondary": method_results[step_key]["share_of_native_ceiling_secondary"],
            "stepwise_beats_direct_non_overlapping_ci": bool(s_s["move_plus1_ci95"][0] > d_s["move_plus1_ci95"][1]),
            "stepwise_beats_direct_paired_diff_ci_gt_0": bool(ci_diff[0] > 0.0),
            "stepwise_minus_direct_point": float(s_s["move_plus1_rate"] - d_s["move_plus1_rate"]),
            "stepwise_minus_direct_paired_ci95": ci_diff,
        }

    locked_readings = {
        **_pair_reading("direct_tok4", "stepwise_tok4", 9000),
        "native_0p6b_ceiling_rate": float(
            method_results["native_0p6b_ceiling"]["test_at_selected_alpha"]["move_plus1_rate"]
        ),
        "native_0p6b_clearly_above_controls": native_clears_controls,
        "domain_matched_chain_secondary": _pair_reading("direct_chain_secondary", "stepwise_chain_secondary", 9500),
        "val_transfer_write_layer_secondary": val_transfer_secondary,
        "author_prediction_2026_12_04_1215pt": AUTHOR_PREDICTION_1215PT,
    }

    report = {
        "status": "EXPLORATORY_QWEN3_SIZE_LADDER_COMPLETE",
        "authority_ref": "AUTHOR'S REPLY (2026-12-04 ~11:20 PT) + Amendment (12:15 PT) + Section B Analysis-Only Amendment (15:50 PT)",
        "zero_training": True,
        "zero_passage_or_chain_text_stored": True,
        "script_sha256": sha256_file(Path(__file__).resolve()),
        "per_item_cache_npz_name": per_item_npz.name,
        "per_item_cache_npz_sha256": per_item_npz_sha,
        "passages_sha256": passages_bundle["passages_sha256"],
        "passage_manifest_sha256": passages_bundle["manifest_sha256"],
        "chain_suite_sha256": chain_suite["suite_sha256"],
        "models_provenance": provs,
        "part1_native_ladder": {
            "primary_representation": "tok4 (25/50/75/100% positions, never position 0)",
            "primary_tok4": step1_tok4_primary,
            "diagnostic_passage_mean_flag": PASSAGE_MEAN_DIAG_FLAG,
            "diagnostic_passage_mean": step1_passage_mean_diag,
            "pos0_offline_effect_by_model_and_depth": pos0_offline_effect,
            "cross_depth_whitened_cka_tok4_train": cross_depth_cka_train,
            "cross_depth_whitened_cka_tok4_test": cross_depth_cka_test,
            "cross_depth_whitened_cka_passage_mean_diag_train": cross_depth_cka_pmean_diag_train,
            "cross_depth_whitened_cka_passage_mean_diag_test": cross_depth_cka_pmean_diag_test,
        },
        "part2_edit_down": {
            "selected_14b_value_layer": best_14_grid,
            "grid_14b_value_candidates": grid_14_metrics,
            "full_layer_curve_14b": curve_14b,
            "full_layer_curve_0p6b": curve_06b,
            "lined_up_layers_from_tok4_cka": lined_up_info,
            "intervention_layer_0p6b": {"depth_pct": int(pct_06), "layer": int(layer_06_star), "selection_source": "tok4_whitened_cka_train"},
            "val_transfer_secondary_write_layer": val_transfer_secondary,
            "translators": {
                "tok4_prose_primary": trans_tok4["diagnostics"],
                "chain_allpos_domain_matched_secondary": trans_chain["diagnostics"],
                "passage_mean_prose_diagnostic": trans_pmean["diagnostics"],
            },
            "baseline_0p6b": {
                "val_n": int(N_VAL_CHAINS),
                "val_accuracy": val_acc,
                "val_valid_int_rate": val_valid,
                "test_n": int(N_TEST_CHAINS),
                "test_accuracy": test_acc,
                "test_valid_int_rate": test_valid,
            },
            "random_equal_norm_sweep": rand_test_summary,
            "cov_matched_random_evaluated_alphas": {k: v["summary"] for k, v in cov_rand_cache.items()},
            "methods": method_results,
            "locked_readings": locked_readings,
        },
        "elapsed_sec": round(time.time() - t0, 2),
    }

    out_report.parent.mkdir(parents=True, exist_ok=True)
    out_report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"\n=== Report written: {out_report} ({report['elapsed_sec']}s) ===")
    print("LOCKED READINGS:", json.dumps(locked_readings, indent=2))
    return report


# ---------------------------------------------------------------------------
# Pure-CPU Synthetic Self-Test (Verifies All Logic Before Any GPU Capture)
# ---------------------------------------------------------------------------
def run_self_test(passages_path: Path) -> None:
    print("=== Running --mode self_test (CPU only, zero GPU) ===")
    # 1. Verify passage selection & determinism
    pb1 = load_locked_passages(passages_path)
    pb2 = load_locked_passages(passages_path)
    assert pb1["manifest_sha256"] == pb2["manifest_sha256"]
    dom_counts = Counter(r["domain"] for r in pb1["passages"])
    assert dom_counts == {d: 500 for d in DOMAINS}, f"Bad domain counts: {dom_counts}"
    tr_dom = Counter(pb1["passages"][i]["domain"] for i in pb1["train_idx"])
    te_dom = Counter(pb1["passages"][i]["domain"] for i in pb1["test_idx"])
    assert tr_dom == {d: 400 for d in DOMAINS} and te_dom == {d: 100 for d in DOMAINS}
    print(f"  [PASS] 2,000 passages locked (500x4, 1600/400 split), manifest_sha256={pb1['manifest_sha256'][:16]}...")

    # 2. Verify chain contrast generator & zero leakage across splits
    cs1 = build_locked_chain_suite()
    cs2 = build_locked_chain_suite()
    assert cs1["suite_sha256"] == cs2["suite_sha256"]
    assert len(cs1["fit_pairs"]) == N_FIT_PAIRS
    assert len(cs1["ctrl_pairs"]) == N_CTRL_PAIRS
    assert len(cs1["val_chains"]) == N_VAL_CHAINS
    assert len(cs1["test_chains"]) == N_TEST_CHAINS

    all_probs = []
    for p in cs1["fit_pairs"]:
        b, s = p["base"], p["shifted"]
        assert s["answer"] == b["answer"] + 1
        assert 1 <= b["answer"] <= 7 and 2 <= s["answer"] <= 8
        assert b["body_prefix"].endswith(" = ") and s["body_prefix"].endswith(" = ")
        assert len(b["body_prefix"]) == len(s["body_prefix"])
        # Final line must be 100% character-identical
        assert b["body_prefix"].splitlines()[-1] == s["body_prefix"].splitlines()[-1]
        all_probs.extend([b["problem_str"], s["problem_str"]])
    for p in cs1["ctrl_pairs"]:
        b, s = p["base"], p["shifted"]
        assert s["answer"] == b["answer"]
        assert b["body_prefix"].splitlines()[-1] == s["body_prefix"].splitlines()[-1]
        all_probs.extend([b["problem_str"], s["problem_str"]])
    for r in cs1["val_chains"] + cs1["test_chains"]:
        assert 1 <= r["base"]["answer"] <= 7
        assert r["base"]["body_prefix"].endswith(" = ")
        all_probs.append(r["base"]["problem_str"])
    assert len(all_probs) == len(set(all_probs)), "Duplicate chain across splits!"
    print(f"  [PASS] Chain suite locked (200 fit + 100 ctrl + 100 val + 200 test, 0 overlap), sha={cs1['suite_sha256'][:16]}...")

    # 3. Synthetic 5-stage ladder check: whitened CKA, left-out R^2, shuffled floor, direct & stepwise edit transfer
    rng = np.random.default_rng(42)
    n_tr, n_te, k_lat = 300, 120, 24
    Z_tr = rng.standard_normal((n_tr, k_lat))
    Z_te = rng.standard_normal((n_te, k_lat))
    dims = [16, 24, 32, 48, 64]
    embs = []
    X_tr_list, X_te_list = [], []
    for d in dims:
        Q, _ = np.linalg.qr(rng.standard_normal((max(d, k_lat), k_lat)))
        E = Q[:d, :].T if d >= k_lat else rng.standard_normal((k_lat, d)) / math.sqrt(d)
        if d >= k_lat:
            # Make E shape [k_lat, d] with orthonormal rows
            E = Q[:d, :].T
        embs.append(E)
        X_tr_list.append(Z_tr @ E + 0.05 * rng.standard_normal((n_tr, d)))
        X_te_list.append(Z_te @ E + 0.05 * rng.standard_normal((n_te, d)))

    # Step 1 metrics on synthetic 48 -> 64
    res = eval_step1_pair_metrics(X_tr_list[3], X_tr_list[4], X_te_list[3], X_te_list[4], k=16, seed_offset=0)
    assert res["whitened_cka"] > 0.90, f"Low synth wCKA: {res['whitened_cka']}"
    assert res["r2_frob"] > 0.90, f"Low synth R2: {res['r2_frob']}"
    assert res["shuffled_floor_test_perm"]["r2_frob_mean"] < 0.05
    assert res["shuffled_floor_test_perm"]["whitened_cka_mean"] < 0.25

    # Step 2 direct vs stepwise translation of a latent direction u_lat
    u_lat = rng.standard_normal(k_lat)
    u_lat /= np.linalg.norm(u_lat)
    delta_top = u_lat @ embs[-1]
    delta_bot_true = u_lat @ embs[1]  # index 1 has d=24 == k_lat

    fit_dir = fit_ridge_cv(X_tr_list[4], X_tr_list[1])
    v_dir = delta_top @ fit_dir["W"]
    W_comp = None
    for a, b in ((4, 3), (3, 2), (2, 1)):
        fe = fit_ridge_cv(X_tr_list[a], X_tr_list[b])
        W_comp = fe["W"] if W_comp is None else (W_comp @ fe["W"])
    v_step = delta_top @ W_comp

    cos_dir = float(np.dot(v_dir, delta_bot_true) / (np.linalg.norm(v_dir) * np.linalg.norm(delta_bot_true)))
    cos_step = float(np.dot(v_step, delta_bot_true) / (np.linalg.norm(v_step) * np.linalg.norm(delta_bot_true)))
    assert cos_dir > 0.95 and cos_step > 0.95, f"Translator failed: dir={cos_dir}, step={cos_step}"
    print(f"  [PASS] Synthetic ladder & direct/stepwise translation verified (wCKA={res['whitened_cka']:.3f}, cos_dir={cos_dir:.4f}, cos_step={cos_step:.4f})")

    # 4. Verify Gram eigh Ridge AND Gram eigh PCA parity vs reference SVD on BOTH primal (n>=d) and dual (n<d)
    for tag, (nn, dd) in (("primal_n_ge_d", (120, 40)), ("dual_n_lt_d", (40, 120))):
        Xs = rng.standard_normal((nn, dd))
        Ys = rng.standard_normal((nn, 12))
        grps = np.repeat(np.arange(20, dtype=np.int64), nn // 20)
        rf = fit_ridge_cv(Xs, Ys, groups=grps)
        W_ref = _ridge_fit_dual_or_primal(Xs - Xs.mean(0, keepdims=True), Ys - Ys.mean(0, keepdims=True), rf["best_lam"])
        err = float(np.max(np.abs(rf["W"] - W_ref)))
        assert err < 1e-10, f"Gram vs SVD mismatch ({tag}): {err}"
        pca_g = fit_top_k_pca(Xs, 12)
        Xc = Xs - Xs.mean(0, keepdims=True)
        _, S_ref, Vt_ref = np.linalg.svd(Xc, full_matrices=False)
        ev_ref = (S_ref ** 2) / max(1, nn - 1)
        assert float(np.max(np.abs(pca_g["evals"] - ev_ref[:12]))) < 1e-11
        proj_diff = float(np.max(np.abs(pca_g["components"].T @ pca_g["components"] - Vt_ref[:12].T @ Vt_ref[:12])))
        assert proj_diff < 1e-10, f"PCA subspace mismatch ({tag}): {proj_diff}"
    print("  [PASS] Gram eigh Ridge & PCA exact parity vs SVD verified (primal & dual, max_abs_diff < 1e-10)")

    # 5. Verify covariance-matched random unit sampling stays inside empirical covariance subspace
    Q_sub, _ = np.linalg.qr(rng.standard_normal((64, 10)))
    X_lowrank = rng.standard_normal((50, 10)) @ Q_sub.T
    cov_u = sample_cov_matched_units(X_lowrank, k=20, seed=SEED_COV_RAND_DIRS)
    assert cov_u.shape == (20, 64)
    assert float(np.max(np.abs(np.linalg.norm(cov_u, axis=1) - 1.0))) < 1e-12
    proj_back = (cov_u @ Q_sub) @ Q_sub.T
    orth_resid = float(np.max(np.linalg.norm(cov_u - proj_back, axis=1)))
    assert orth_resid < 1e-12, f"Cov-matched draw leaked out of subspace: {orth_resid}"
    print(f"  [PASS] Covariance-matched K=20 unit sampling verified (orth_resid={orth_resid:.2e})")

    # 6. Verify Section B.3 (offline pos0 effect), B.4 (paired native ceiling ratio), & B.6 (float16 finiteness)
    L_s = rng.integers(30, 220, size=200).astype(np.int32)
    h0_spike = np.zeros(32, dtype=np.float64); h0_spike[0] = 6500.0
    pm_s = (1.0 / L_s[:, None]) * h0_spike[None, :] + rng.standard_normal((200, 32))
    t4_s = rng.standard_normal((200, 4, 32))
    eff_s = compute_pos0_offline_effect(pm_s, t4_s, L_s, np.arange(150), np.arange(150, 200))
    assert eff_s["r2_frob_inv_len_on_passage_mean_test"] > 0.90 and eff_s["abs_corr_pc1_with_inv_len_passage_mean_test"] > 0.95
    assert eff_s["r2_frob_inv_len_on_tok4_mean_test"] < 0.20

    r_ok = paired_ratio_ci_to_native(np.array([1]*60 + [0]*40), np.array([1]*80 + [0]*20), True, 1000, 7)
    assert r_ok["status"] == "ok" and abs(r_ok["share_of_native_point"] - 0.75) < 1e-6
    r_bad = paired_ratio_ci_to_native(np.array([1]*10 + [0]*90), np.array([1]*10 + [0]*90), False, 1000, 7)
    assert r_bad["share_of_native_point"] is None

    assert_all_float16_finite({"ok": np.ones((4, 4), dtype=np.float16)}, "selftest_ok")
    caught_inf = False
    try:
        assert_all_float16_finite({"bad": np.array([1.0, np.inf], dtype=np.float16)}, "selftest_bad")
    except ValueError:
        caught_inf = True
    assert caught_inf, "assert_all_float16_finite failed to catch inf!"
    print("  [PASS] Section B.3 (pos0 offline R2(1/T)), B.4 (paired native ceiling ratio), & B.6 (fp16 finite guard) verified")
    print("SELF_TEST_ALL_PASSED_OK")


def main() -> None:
    ap = argparse.ArgumentParser(description="Exploratory Qwen3 Size Ladder (Forward Passes Only, bf16, TF32 OFF)")
    ap.add_argument("--mode", required=True, choices=("self_test", "extract", "analyze_and_intervene"))
    ap.add_argument(
        "--passages-path",
        type=Path,
        default=Path(__file__).resolve().parents[3] / "fluent/plato/passages.jsonl",
    )
    ap.add_argument("--cache-dir", type=Path, default=Path("./cache_qwen3_size_ladder"))
    ap.add_argument("--out-report", type=Path, default=Path("./exploratory_qwen3_size_ladder_report.json"))
    ap.add_argument("--models", type=str, default=",".join(LADDER_SMALL_TO_LARGE[:4]))
    ap.add_argument("--local-files-only", action="store_true")
    args = ap.parse_args()

    if args.mode == "self_test":
        run_self_test(args.passages_path)
        return

    passages_bundle = load_locked_passages(args.passages_path)
    chain_suite = build_locked_chain_suite()
    print(f"Script SHA-256  : {sha256_file(Path(__file__).resolve())}")
    print(f"Passages SHA-256: {passages_bundle['passages_sha256']}")
    print(f"Manifest SHA-256: {passages_bundle['manifest_sha256']}")
    print(f"Chains   SHA-256: {chain_suite['suite_sha256']}")

    if args.mode == "extract":
        model_keys = [m.strip() for m in args.models.split(",") if m.strip()]
        for mk in model_keys:
            if mk not in MODEL_SPECS:
                raise ValueError(f"Unknown model key: {mk}. Valid: {list(MODEL_SPECS)}")
        for mk in model_keys:
            extract_single_model(
                mk,
                passages_bundle,
                chain_suite,
                args.cache_dir,
                local_only=args.local_files_only,
            )
    elif args.mode == "analyze_and_intervene":
        analyze_and_intervene(
            passages_bundle,
            chain_suite,
            args.cache_dir,
            args.out_report,
            local_only=args.local_files_only,
        )


if __name__ == "__main__":
    main()
