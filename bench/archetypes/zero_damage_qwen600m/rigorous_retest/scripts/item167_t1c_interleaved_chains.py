#!/usr/bin/env python3
"""
Exploratory Item 167 (Referee Correction 2026-12-02 16:15 PT) — T1c Two Interleaved Chains
Generator, Prompts, Trace Verifier, Shortcut Audit (1,000/length), Token-to-Step Mapper,
and Statement-Swap Builder.

STATUS: EXPLORATORY_UNREGISTERED (generated synthetic benchmark; commit generator and seeds ONLY;
NEVER commit generated task text or activations to git).

Why T1c replaces T1 (Referee Correction 16:15 PT):
  Single-chain T1 is solvable by summing every number written, and a probe reads that running sum
  from the lowest layers even in a 0%-accuracy model. T1c mixes TWO disjoint chains of length L
  in a random order-preserving interleave (rejecting strict alternation), breaking both the
  sum-all-numbers shortcut and the strict-alternation parity shortcut.

Specification:
  - Two chains of L statements each, with 2L disjoint alphabetic variable names drawn from a
    uniform 48-name single-token 2-letter lowercase pool (zero digits, zero English stop words).
  - Per-chain rule: first statement sets a single-digit integer (-9..9); each later statement uses
    the previous variable of ITS OWN chain, + or - a digit 1..9.
  - Answers for BOTH chains spread evenly over [-5L, +5L], with NO asked answer > 6.0% (asserted).
  - Merge the two chains via a uniform random order-preserving interleave that rejects strict
    alternation ([0,1,0,1,...] and [1,0,1,0,...]). Question asks the last variable of one chain
    chosen uniformly at random.
  - Fit lengths per chain: 2, 3, 4 (1,000 problems: 334 / 333 / 333).
  - Test lengths per chain: 2, 3, 4, 6, 8, 12, 16 (100 per length, disjoint seeds).
  - Trace format (one line per computed step, in the order written):
      "bm = ak + 4 = 7." ... "Answer: 5"
    (counting strictly the 2nd statement onward of each chain: 2*(L-1) computed lines + Answer).
  - Two shortcut values stored for every problem:
      (i)  `shortcut_sum_all`: sum of every number written (= sum of both chain answers)
      (ii) `shortcut_parity`: sum over the asked chain's statement positions under strict alternation
           (statements sharing parity `m % 2 == asked_last_pos % 2`).
    A model "uses a shortcut" iff its rate of giving a shortcut value is >= 3x the rate at which
    that shortcut value equals the true answer AND it gave that shortcut value at least 5 times
    at that length (Referee Note 2026-12-02 20:25 PT Point 4, recorded BEFORE R2 runs).
"""
from __future__ import annotations

from collections import Counter
import hashlib
import re
from typing import Any

import numpy as np

# Committed deterministic seeds (disjoint across few-shot, fit, test, swap, and 1k/len audit)
SEED_FEWSHOT = 167000
SEED_FIT = 167100
SEED_TEST_BASE = 167200      # + L
SEED_AUDIT_1K_BASE = 167500  # + L (1,000 problems per length pre-run shortcut check)
SEED_SWAP_BASE = 167900      # + L

FIT_LENGTHS = (2, 3, 4)
FIT_COUNTS = {2: 334, 3: 333, 4: 333}  # sums to 1,000
TEST_LENGTHS = (2, 3, 4, 6, 8, 12, 16)
TEST_COUNT_PER_LENGTH = 100
FEWSHOT_LENGTHS = (2, 3, 3, 4)
MAX_ANSWER_FREQ = 0.06
SHORTCUT_USAGE_RATIO_THRESHOLD = 3.0
SHORTCUT_MIN_COUNT = 5  # Referee Note 2026-12-02 20:25 PT Point 4 (pre-R2)

# 48 unambiguous 2-letter lowercase alphabetic names (verified single-token in Gemma-4, zero digits/stop-words; supports L <= 24)
VAR_POOL = (
    "ab", "ac", "ae", "af", "ag", "aj", "ak", "ap",
    "aq", "au", "av", "aw", "ax", "ay", "az", "bc",
    "bd", "bf", "bg", "bh", "bj", "bk", "bm", "bn",
    "bp", "br", "bt", "bu", "bv", "bw", "bx", "cb",
    "cf", "cg", "ck", "cm", "cn", "cp", "cr", "ct",
    "cv", "cw", "cx", "cz", "df", "dg", "dk", "dm",
)

STEP_LINE_RE = re.compile(
    r"^\s*([a-z]{2})\s*=\s*([a-z]{2})\s*([+-])\s*(\d+)\s*=\s*(-?\d+)\s*\.?\s*$"
)
ANS_LINE_RE = re.compile(r"^\s*Answer\s*:\s*(-?\d+)\b")
INT_RE = re.compile(r"(-?\d+)")


def _sample_bridge_chain(rng: np.random.Generator, length: int, target: int) -> tuple[int, list[tuple[str, int]], list[int]]:
    """Sample a valid single chain of length L with v_0 in [-9, 9], deltas in {-9..-1, +1..+9},
    and final value == target."""
    assert length >= 2
    max_rem_after_v0 = 9 * (length - 1)
    lo0 = max(-9, target - max_rem_after_v0)
    hi0 = min(9, target + max_rem_after_v0)
    valid_v0 = [v for v in range(lo0, hi0 + 1) if (length > 2 or v != target)]
    assert valid_v0, f"Unreachable target={target} for length={length}"
    v0 = int(valid_v0[int(rng.integers(0, len(valid_v0)))])

    vals = [v0]
    ops: list[tuple[str, int]] = []
    cur = v0
    for step_idx in range(1, length):
        steps_left_after = length - 1 - step_idx
        rem_after = 9 * steps_left_after
        valid_deltas = [
            d
            for d in (-9, -8, -7, -6, -5, -4, -3, -2, -1, 1, 2, 3, 4, 5, 6, 7, 8, 9)
            if abs(target - (cur + d)) <= rem_after and (steps_left_after != 1 or (cur + d) != target)
        ]
        assert valid_deltas
        d = int(valid_deltas[int(rng.integers(0, len(valid_deltas)))])
        op = "+" if d > 0 else "-"
        c = abs(d)
        cur = cur + d
        ops.append((op, c))
        vals.append(cur)

    assert vals[-1] == target
    return v0, ops, vals


def _sample_random_interleave(rng: np.random.Generator, length: int) -> list[int]:
    """Sample a random order-preserving interleave of [0]*L + [1]*L, rejecting strict alternation."""
    base = [0] * length + [1] * length
    alt0 = [0, 1] * length
    alt1 = [1, 0] * length
    for _ in range(500):
        seq = rng.permutation(base).tolist()
        if seq != alt0 and seq != alt1:
            return seq
    raise RuntimeError(f"Failed to sample non-alternating interleave for L={length}")


def _build_t1c_item_from_parts(
    item_id: str,
    split_tag: str,
    length: int,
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
    """Assemble full T1c problem, exact trace, step metadata, and BOTH shortcut values."""
    assert len(vars_c0) == length and len(vars_c1) == length
    assert len(set(vars_c0) | set(vars_c1)) == 2 * length
    assert len(interleave) == 2 * length and sum(interleave) == length
    assert asked_chain in (0, 1)

    chains = [
        {"vars": vars_c0, "v0": v0_c0, "ops": ops_c0, "vals": vals_c0},
        {"vars": vars_c1, "v0": v0_c1, "ops": ops_c1, "vals": vals_c1},
    ]
    cursors = [0, 0]
    stmts: list[str] = []
    stmt_signed_nums: list[int] = []
    stmt_chain_ids: list[int] = []
    computed_steps: list[dict[str, Any]] = []
    trace_lines: list[str] = []
    asked_last_pos = -1

    for pos_m, cid in enumerate(interleave):
        ch = chains[cid]
        k = cursors[cid]
        cursors[cid] += 1
        if k == 0:
            stmts.append(f"{ch['vars'][0]} = {ch['v0']}.")
            stmt_signed_nums.append(int(ch["v0"]))
        else:
            op, c = ch["ops"][k - 1]
            val = int(ch["vals"][k])
            lhs = ch["vars"][k]
            prev = ch["vars"][k - 1]
            stmts.append(f"{lhs} = {prev} {op} {c}.")
            stmt_signed_nums.append(int(c) if op == "+" else -int(c))
            trace_lines.append(f"{lhs} = {prev} {op} {c} = {val}.")
            computed_steps.append(
                {
                    "trace_line_idx": len(trace_lines) - 1,
                    "stmt_pos": pos_m,
                    "chain_id": int(cid),
                    "is_asked_chain": bool(cid == asked_chain),
                    "chain_step_idx": int(k),  # 1..L-1 (1 == 2nd statement of its chain!)
                    "lhs": lhs,
                    "prev": prev,
                    "op": op,
                    "const": int(c),
                    "val": val,
                }
            )
        stmt_chain_ids.append(int(cid))
        if cid == asked_chain and k == length - 1:
            asked_last_pos = pos_m

    assert cursors == [length, length] and asked_last_pos >= 0
    asked_ch = chains[asked_chain]
    other_ch = chains[1 - asked_chain]
    true_ans = int(asked_ch["vals"][-1])
    other_ans = int(other_ch["vals"][-1])
    asked_var = asked_ch["vars"][-1]

    # Shortcut (i): sum of every number written (= sum of both chain answers)
    shortcut_sum_all = int(sum(stmt_signed_nums))
    assert shortcut_sum_all == true_ans + other_ans

    # Shortcut (ii): sum taken over the asked chain's statement positions under strict alternation (parity rule)
    parity = asked_last_pos % 2
    shortcut_parity = int(sum(stmt_signed_nums[m] for m in range(2 * length) if (m % 2) == parity))

    # Locate the asked chain's second statement (chain_step_idx == 1, is_asked_chain == True)
    asked_stmt2_hits = [st["trace_line_idx"] for st in computed_steps if st["is_asked_chain"] and st["chain_step_idx"] == 1]
    assert len(asked_stmt2_hits) == 1
    asked_stmt2_trace_idx = int(asked_stmt2_hits[0])

    statements_str = " ".join(stmts)
    question_str = f"What is {asked_var}?"
    problem_str = f"{statements_str} {question_str}"
    trace_lines.append(f"Answer: {true_ans}")
    gold_trace_str = "\n".join(trace_lines)

    return {
        "id": item_id,
        "split": split_tag,
        "length": int(length),
        "asked_chain": int(asked_chain),
        "asked_var": asked_var,
        "chains": chains,
        "interleave": interleave,
        "asked_last_pos": int(asked_last_pos),
        "asked_stmt2_trace_idx": asked_stmt2_trace_idx,
        "asked_stmt2_val": int(asked_ch["vals"][1]),
        "computed_steps": computed_steps,
        "answer": true_ans,
        "other_answer": other_ans,
        "shortcut_sum_all": shortcut_sum_all,
        "shortcut_parity": shortcut_parity,
        "statements": statements_str,
        "question": question_str,
        "problem": problem_str,
        "gold_trace": gold_trace_str,
    }


def _generate_length_bucket(
    length: int,
    n_items: int,
    seed: int,
    split_tag: str,
    forbidden_problems: set[str],
    enforce_freq_cap: bool = True,
) -> list[dict[str, Any]]:
    """Generate `n_items` unique T1c problems of per-chain length `length` with answers evenly over [-5L, 5L]."""
    rng = np.random.default_rng(int(seed))
    ans_space = list(range(-5 * length, 5 * length + 1))

    def _stratified_targets(n: int) -> list[int]:
        out: list[int] = []
        while len(out) < n:
            out.extend(rng.permutation(ans_space).tolist())
        out = out[:n]
        rng.shuffle(out)
        return out

    targets_asked = _stratified_targets(n_items)
    targets_other = _stratified_targets(n_items)
    asked_chains = ([0] * (n_items // 2)) + ([1] * (n_items - n_items // 2))
    rng.shuffle(asked_chains)

    items: list[dict[str, Any]] = []
    seen_local: set[str] = set()
    for idx in range(n_items):
        ac = int(asked_chains[idx])
        t0 = int(targets_asked[idx] if ac == 0 else targets_other[idx])
        t1 = int(targets_other[idx] if ac == 0 else targets_asked[idx])
        for _attempt in range(200):
            v_idx = rng.choice(len(VAR_POOL), size=2 * length, replace=False)
            vars_c0 = [VAR_POOL[int(i)] for i in v_idx[:length]]
            vars_c1 = [VAR_POOL[int(i)] for i in v_idx[length:]]
            v0_0, ops_0, vals_0 = _sample_bridge_chain(rng, length, t0)
            v0_1, ops_1, vals_1 = _sample_bridge_chain(rng, length, t1)
            inter = _sample_random_interleave(rng, length)
            it = _build_t1c_item_from_parts(
                f"{split_tag}_L{length}_{idx:04d}", split_tag, length,
                vars_c0, v0_0, ops_0, vals_0,
                vars_c1, v0_1, ops_1, vals_1,
                inter, ac,
            )
            if it["problem"] not in forbidden_problems and it["problem"] not in seen_local:
                seen_local.add(it["problem"])
                items.append(it)
                break
        else:
            raise RuntimeError(f"Failed to sample unique T1c problem at L={length}, idx={idx}")

    if enforce_freq_cap:
        cnt = Counter(it["answer"] for it in items)
        max_f = max(cnt.values()) / float(len(items))
        assert max_f <= MAX_ANSWER_FREQ + 1e-12, f"Answer freq cap violated on {split_tag} L={length}: {max_f:.4f}"
        assert min(cnt.keys()) >= -5 * length and max(cnt.keys()) <= 5 * length
    return items


def audit_shortcuts_1000_per_length() -> dict[str, Any]:
    """Mandatory pre-run check (Referee Correction 16:15 PT): check on 1,000 T1c problems per length
    how often shortcut (i) sum_all and shortcut (ii) parity equal the true answer."""
    out = {}
    for L in TEST_LENGTHS:
        items = _generate_length_bucket(L, 1000, SEED_AUDIT_1K_BASE + L, f"audit1k_L{L}", set(), enforce_freq_cap=True)
        n = len(items)
        s1_eq = sum(1 for it in items if it["shortcut_sum_all"] == it["answer"])
        s2_eq = sum(1 for it in items if it["shortcut_parity"] == it["answer"])
        cnt = Counter(it["answer"] for it in items)
        out[f"L{L}"] = {
            "n_problems": n,
            "max_answer_freq": round(max(cnt.values()) / float(n), 5),
            "shortcut_sum_all_correct_rate": round(s1_eq / float(n), 5),
            "shortcut_parity_correct_rate": round(s2_eq / float(n), 5),
            "shortcut_sum_all_3x_threshold": round(SHORTCUT_USAGE_RATIO_THRESHOLD * s1_eq / float(n), 5),
            "shortcut_parity_3x_threshold": round(SHORTCUT_USAGE_RATIO_THRESHOLD * s2_eq / float(n), 5),
        }
    return out


def compute_shortcut_metrics(preds: list[int | None], items: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute both shortcut match rates and the exact >= 3x AND >= 5 count 'uses a shortcut' flags
    (16:15 PT rule + 20:25 PT Point 4 minimum count >= 5, recorded before R2 runs)."""
    n = len(items)
    assert len(preds) == n and n > 0
    s1_true_n = sum(1 for it in items if it["shortcut_sum_all"] == it["answer"])
    s2_true_n = sum(1 for it in items if it["shortcut_parity"] == it["answer"])
    s1_pred_n = sum(1 for p, it in zip(preds, items) if p is not None and p == it["shortcut_sum_all"])
    s2_pred_n = sum(1 for p, it in zip(preds, items) if p is not None and p == it["shortcut_parity"])
    # Also track wrong-only shortcut hits (pred == shortcut AND pred != true_answer) for clarity
    s1_wrong_n = sum(1 for p, it in zip(preds, items) if p is not None and p == it["shortcut_sum_all"] and p != it["answer"])
    s2_wrong_n = sum(1 for p, it in zip(preds, items) if p is not None and p == it["shortcut_parity"] and p != it["answer"])
    s1_true = s1_true_n / float(n)
    s2_true = s2_true_n / float(n)
    s1_pred = s1_pred_n / float(n)
    s2_pred = s2_pred_n / float(n)
    s1_wrong = s1_wrong_n / float(n)
    s2_wrong = s2_wrong_n / float(n)
    # Uses shortcut iff pred rate >= 3x true rate AND count >= SHORTCUT_MIN_COUNT (5) at this length
    uses_s1 = bool((s1_pred >= SHORTCUT_USAGE_RATIO_THRESHOLD * s1_true) and (s1_pred_n >= SHORTCUT_MIN_COUNT))
    uses_s2 = bool((s2_pred >= SHORTCUT_USAGE_RATIO_THRESHOLD * s2_true) and (s2_pred_n >= SHORTCUT_MIN_COUNT))
    return {
        "shortcut_min_count_rule": int(SHORTCUT_MIN_COUNT),
        "shortcut_sum_all_true_rate": round(s1_true, 5),
        "shortcut_sum_all_pred_count": int(s1_pred_n),
        "shortcut_sum_all_pred_rate": round(s1_pred, 5),
        "shortcut_sum_all_wrong_pred_rate": round(s1_wrong, 5),
        "uses_shortcut_sum_all": uses_s1,
        "shortcut_parity_true_rate": round(s2_true, 5),
        "shortcut_parity_pred_count": int(s2_pred_n),
        "shortcut_parity_pred_rate": round(s2_pred, 5),
        "shortcut_parity_wrong_pred_rate": round(s2_wrong, 5),
        "uses_shortcut_parity": uses_s2,
        "uses_any_shortcut": bool(uses_s1 or uses_s2),
    }


def generate_item167_t1c_datasets() -> dict[str, Any]:
    """Deterministically generate T1c few-shot (4), fit (1,000), test (7x100=700), and statement-swaps."""
    used_problems: set[str] = set()

    # 1) 4-shot fit-length examples (L = 2, 3, 3, 4; 2 asking chain 0, 2 asking chain 1)
    rng_fs = np.random.default_rng(SEED_FEWSHOT)
    fewshot: list[dict[str, Any]] = []
    fs_specs = [(2, 7, -4, 0), (3, -6, 9, 1), (3, 11, -3, 0), (4, -8, 12, 1)]
    for idx, (L, t0, t1, ac) in enumerate(fs_specs):
        v_idx = rng_fs.choice(len(VAR_POOL), size=2 * L, replace=False)
        vc0 = [VAR_POOL[int(i)] for i in v_idx[:L]]
        vc1 = [VAR_POOL[int(i)] for i in v_idx[L:]]
        v0_0, ops_0, vals_0 = _sample_bridge_chain(rng_fs, L, t0)
        v0_1, ops_1, vals_1 = _sample_bridge_chain(rng_fs, L, t1)
        inter = _sample_random_interleave(rng_fs, L)
        it = _build_t1c_item_from_parts(
            f"fewshot_{idx}", "fewshot", L, vc0, v0_0, ops_0, vals_0, vc1, v0_1, ops_1, vals_1, inter, ac
        )
        used_problems.add(it["problem"])
        fewshot.append(it)

    # 2) Fit set: 1,000 problems across L in (2, 3, 4)
    fit_items: list[dict[str, Any]] = []
    for L in FIT_LENGTHS:
        bucket = _generate_length_bucket(L, FIT_COUNTS[L], SEED_FIT + L, "fit", used_problems, enforce_freq_cap=True)
        for it in bucket:
            used_problems.add(it["problem"])
        fit_items.extend(bucket)
    rng_fo = np.random.default_rng(SEED_FIT)
    fit_items = [fit_items[i] for i in rng_fo.permutation(len(fit_items)).tolist()]
    fit_cnt = Counter(it["answer"] for it in fit_items)
    fit_max_freq = max(fit_cnt.values()) / float(len(fit_items))
    assert len(fit_items) == 1000 and fit_max_freq <= MAX_ANSWER_FREQ + 1e-12

    # 3) Test set: 100 problems per length for L in (2, 3, 4, 6, 8, 12, 16)
    test_by_len: dict[int, list[dict[str, Any]]] = {}
    test_items: list[dict[str, Any]] = []
    for L in TEST_LENGTHS:
        bucket = _generate_length_bucket(L, TEST_COUNT_PER_LENGTH, SEED_TEST_BASE + L, "test", used_problems, enforce_freq_cap=True)
        for it in bucket:
            used_problems.add(it["problem"])
        test_by_len[L] = bucket
        test_items.extend(bucket)

    # 4) Statement-swap controls per test length (same length L, answer-disjoint, preserving exact question)
    swap_by_len: dict[int, list[dict[str, Any]]] = {}
    for L in TEST_LENGTHS:
        bucket = test_by_len[L]
        n = len(bucket)
        rng_sw = np.random.default_rng(SEED_SWAP_BASE + L)
        perm = None
        for _ in range(500):
            cand = rng_sw.permutation(n).tolist()
            if all(cand[i] != i and bucket[cand[i]]["answer"] != bucket[i]["answer"] for i in range(n)):
                perm = cand
                break
        assert perm is not None

        sw_list = []
        for i, orig in enumerate(bucket):
            donor = bucket[perm[i]]
            target_q_var = orig["asked_var"]
            dc = donor["asked_chain"]
            vc0 = list(donor["chains"][0]["vars"])
            vc1 = list(donor["chains"][1]["vars"])
            # Bijectively rename donor's variables so donor's asked chain ends with target_q_var
            all_v = vc0 + vc1
            last_slot = (L - 1) if dc == 0 else (2 * L - 1)
            old_last = all_v[last_slot]
            if target_q_var != old_last:
                if target_q_var in all_v:
                    hit = all_v.index(target_q_var)
                    all_v[hit], all_v[last_slot] = old_last, target_q_var
                else:
                    all_v[last_slot] = target_q_var
            vc0_new, vc1_new = all_v[:L], all_v[L:]
            sw_it = _build_t1c_item_from_parts(
                f"swap_{orig['id']}", "swap", L,
                vc0_new, donor["chains"][0]["v0"], donor["chains"][0]["ops"], donor["chains"][0]["vals"],
                vc1_new, donor["chains"][1]["v0"], donor["chains"][1]["ops"], donor["chains"][1]["vals"],
                list(donor["interleave"]), dc,
            )
            assert sw_it["question"] == orig["question"]
            assert sw_it["answer"] == donor["answer"] and sw_it["answer"] != orig["answer"]
            sw_it["orig_id"] = orig["id"]
            sw_it["donor_id"] = donor["id"]
            sw_it["orig_answer"] = int(orig["answer"])
            sw_it["swapped_answer"] = int(donor["answer"])
            sw_list.append(sw_it)
        swap_by_len[L] = sw_list

    # Disjointness & integrity summary (counts & hashes ONLY; zero task text!)
    fs_set = {x["problem"] for x in fewshot}
    fit_set = {x["problem"] for x in fit_items}
    test_set = {x["problem"] for x in test_items}
    assert len(fs_set & fit_set) == 0 and len(fs_set & test_set) == 0 and len(fit_set & test_set) == 0

    def _hash_items(xs: list[dict[str, Any]]) -> str:
        h = hashlib.sha256()
        for it in xs:
            h.update((it["id"] + "|" + it["problem"] + "|" + it["gold_trace"] + "\n").encode("utf-8"))
        return h.hexdigest()

    per_len_stats = {}
    for split_name, grp in [("fit", {L: [x for x in fit_items if x["length"] == L] for L in FIT_LENGTHS}), ("test", test_by_len)]:
        per_len_stats[split_name] = {}
        for L, xs in grp.items():
            cnt = Counter(x["answer"] for x in xs)
            s1_eq = sum(1 for x in xs if x["shortcut_sum_all"] == x["answer"]) / float(len(xs))
            s2_eq = sum(1 for x in xs if x["shortcut_parity"] == x["answer"]) / float(len(xs))
            per_len_stats[split_name][f"L{L}"] = {
                "n": len(xs),
                "min_ans": int(min(cnt.keys())),
                "max_ans": int(max(cnt.keys())),
                "n_unique_ans": len(cnt),
                "max_ans_freq": round(max(cnt.values()) / float(len(xs)), 5),
                "shortcut_sum_all_correct_rate": round(s1_eq, 5),
                "shortcut_parity_correct_rate": round(s2_eq, 5),
            }

    manifest = {
        "task": "T1c_two_interleaved_chains",
        "seeds": {
            "fewshot": SEED_FEWSHOT,
            "fit": SEED_FIT,
            "test_base": SEED_TEST_BASE,
            "swap_base": SEED_SWAP_BASE,
            "audit_1k_base": SEED_AUDIT_1K_BASE,
        },
        "n_var_pool": len(VAR_POOL),
        "n_fewshot": len(fewshot),
        "n_fit": len(fit_items),
        "n_test": len(test_items),
        "fit_lengths": list(FIT_LENGTHS),
        "test_lengths": list(TEST_LENGTHS),
        "fit_overall_max_ans_freq": round(fit_max_freq, 5),
        "per_length_stats": per_len_stats,
        "sha256": {
            "fewshot": _hash_items(fewshot),
            "fit": _hash_items(fit_items),
            "test": _hash_items(test_items),
            "swap": _hash_items([x for L in TEST_LENGTHS for x in swap_by_len[L]]),
        },
        "zero_overlap_verified": True,
    }
    return {
        "fewshot": fewshot,
        "fit": fit_items,
        "test": test_items,
        "test_by_len": test_by_len,
        "swap_by_len": swap_by_len,
        "manifest": manifest,
    }


def build_trace_prompt(problem_str: str, fewshot: list[dict[str, Any]]) -> str:
    blocks = [f"Problem: {ex['problem']}\n{ex['gold_trace']}" for ex in fewshot]
    blocks.append(f"Problem: {problem_str}\n")
    return "\n\n".join(blocks)


def build_direct_prompt(problem_str: str, fewshot: list[dict[str, Any]]) -> str:
    blocks = [f"Problem: {ex['problem']}\nAnswer: {ex['answer']}" for ex in fewshot]
    blocks.append(f"Problem: {problem_str}\nAnswer:")
    return "\n\n".join(blocks)


def parse_direct_answer(gen_text: str) -> int | None:
    first_line = gen_text.split("\n", 1)[0].strip()
    m = INT_RE.match(first_line)
    if m is None:
        return None
    try:
        return int(m.group(1))
    except ValueError:
        return None


def truncate_trace_at_answer(raw_gen: str) -> str:
    kept_lines: list[str] = []
    for line in raw_gen.splitlines():
        s = line.strip()
        if not s:
            if kept_lines:
                break
            continue
        if s.startswith("Problem:"):
            break
        m_ans = ANS_LINE_RE.match(line)
        if m_ans is not None:
            kept_lines.append(f"Answer: {int(m_ans.group(1))}")
            break
        kept_lines.append(s)
    return "\n".join(kept_lines)


def verify_trace_and_extract_spans(raw_gen: str, item: dict[str, Any]) -> dict[str, Any]:
    """Strictly verify every computed step line (2*(L-1) lines in exact interleaved order) AND Answer line."""
    clean = truncate_trace_at_answer(raw_gen)
    lines = clean.split("\n") if clean else []
    pred_ans: int | None = None
    ans_line_idx = -1
    for li, ln in enumerate(lines):
        m = ANS_LINE_RE.match(ln)
        if m is not None:
            pred_ans = int(m.group(1))
            ans_line_idx = li
            break

    final_correct = pred_ans is not None and pred_ans == int(item["answer"])
    comp_steps = item["computed_steps"]
    expected_steps = len(comp_steps)  # 2 * (L - 1)

    all_steps_ok = final_correct and (ans_line_idx == expected_steps)
    step_val_spans: list[tuple[int, int, int, int, int, int]] = []  # (vs, ve, val, trace_line_idx, chain_id, chain_step_idx)
    line_spans: list[tuple[int, int, int]] = []

    if all_steps_ok:
        offset = 0
        for li, ln in enumerate(lines):
            ln_start = offset
            ln_end = offset + len(ln)
            offset = ln_end + 1
            if li < expected_steps:
                m = STEP_LINE_RE.match(ln)
                if m is None:
                    all_steps_ok = False
                    break
                lhs, prev_v, op_s, c_s, val_s = m.group(1), m.group(2), m.group(3), m.group(4), m.group(5)
                exp = comp_steps[li]
                if not (
                    lhs == exp["lhs"]
                    and prev_v == exp["prev"]
                    and op_s == exp["op"]
                    and int(c_s) == int(exp["const"])
                    and int(val_s) == int(exp["val"])
                ):
                    all_steps_ok = False
                    break
                vs = ln_start + m.start(5)
                ve = ln_start + m.end(5)
                assert clean[vs:ve] == val_s
                step_val_spans.append((vs, ve, int(exp["val"]), li + 1, int(exp["chain_id"]), int(exp["chain_step_idx"])))
                line_spans.append((ln_start, ln_end, li + 1))
            else:
                line_spans.append((ln_start, ln_end, expected_steps + 1))

    if not all_steps_ok:
        step_val_spans = []
        line_spans = []

    return {
        "clean_trace": clean,
        "pred_answer": pred_ans,
        "final_correct": bool(final_correct),
        "all_steps_and_final_correct": bool(all_steps_ok),
        "step_val_char_spans": step_val_spans,
        "line_char_spans": line_spans,
    }


def align_trace_tokens_to_steps(
    tok,
    prompt_text: str,
    clean_trace: str,
    step_val_char_spans: list[tuple[int, int, int, int, int, int]],
    line_char_spans: list[tuple[int, int, int]],
) -> dict[str, Any]:
    """Tokenize `prompt_text + clean_trace` with single native BOS and map trace tokens & computed step-end tokens."""
    full_text = prompt_text + clean_trace
    trace_char0 = len(prompt_text)
    enc = tok(full_text, add_special_tokens=False, return_offsets_mapping=True)
    raw_ids = list(enc["input_ids"])
    offs = list(enc["offset_mapping"])

    bos_id = tok.bos_token_id
    if bos_id is not None and (not raw_ids or raw_ids[0] != int(bos_id)):
        full_ids = [int(bos_id)] + raw_ids
        tok_shift = 1
    else:
        full_ids = raw_ids
        tok_shift = 0

    trace_tok_indices: list[int] = []
    trace_tok_steps: list[int] = []
    for ti, (cs, ce) in enumerate(offs):
        if ce > trace_char0:
            trace_tok_indices.append(ti + tok_shift)
            rel_pos = max(0, ce - 1 - trace_char0)
            st_id = 0
            for ls, le, sid in line_char_spans:
                if ls <= rel_pos < le:
                    st_id = sid
                    break
            trace_tok_steps.append(int(st_id))

    step_end_tok_indices: list[int] = []
    step_running_vals: list[int] = []
    step_numbers: list[int] = []
    step_chain_ids: list[int] = []
    step_chain_step_idxs: list[int] = []
    for vs, ve, rval, snum, cid, cstep in step_val_char_spans:
        abs_vs = trace_char0 + vs
        abs_ve = trace_char0 + ve
        hit_toks = [ti + tok_shift for ti, (cs, ce) in enumerate(offs) if ce > abs_vs and cs < abs_ve]
        assert hit_toks
        step_end_tok_indices.append(int(hit_toks[-1]))
        step_running_vals.append(int(rval))
        step_numbers.append(int(snum))
        step_chain_ids.append(int(cid))
        step_chain_step_idxs.append(int(cstep))

    assert len(trace_tok_indices) >= len(step_end_tok_indices) >= 2
    assert set(step_end_tok_indices).issubset(set(trace_tok_indices))
    return {
        "full_ids": full_ids,
        "trace_tok_indices": trace_tok_indices,
        "trace_tok_steps": trace_tok_steps,
        "step_end_tok_indices": step_end_tok_indices,
        "step_running_vals": step_running_vals,
        "step_numbers": step_numbers,
        "step_chain_ids": step_chain_ids,
        "step_chain_step_idxs": step_chain_step_idxs,
    }


def _self_test() -> None:
    ds = generate_item167_t1c_datasets()
    m = ds["manifest"]
    assert m["n_fewshot"] == 4 and m["n_fit"] == 1000 and m["n_test"] == 700
    assert m["fit_overall_max_ans_freq"] <= MAX_ANSWER_FREQ and m["zero_overlap_verified"] is True

    # Verify every single gold trace passes strict verification & corrupting one step fails
    for it in ds["fewshot"] + ds["fit"] + ds["test"]:
        v = verify_trace_and_extract_spans(it["gold_trace"] + "\n\nProblem: dummy", it)
        assert v["final_correct"] and v["all_steps_and_final_correct"]
        assert len(v["step_val_char_spans"]) == 2 * (it["length"] - 1)
        # Ensure non-alternating interleave
        L = it["length"]
        assert it["interleave"] != [0, 1] * L and it["interleave"] != [1, 0] * L
        # Corrupt step 0
        lines = it["gold_trace"].split("\n")
        st0 = it["computed_steps"][0]
        lines[0] = f"{st0['lhs']} = {st0['prev']} {st0['op']} {st0['const']} = {st0['val'] + 1}."
        vb = verify_trace_and_extract_spans("\n".join(lines), it)
        assert vb["final_correct"] is True and vb["all_steps_and_final_correct"] is False

    # Verify statement-swap controls
    for L in TEST_LENGTHS:
        for o, s in zip(ds["test_by_len"][L], ds["swap_by_len"][L]):
            assert o["question"] == s["question"] and o["answer"] != s["swapped_answer"] and s["orig_answer"] == o["answer"]

    # Verify shortcut usage detector (>= 3x rule AND >= 5 count rule, 20:25 PT Point 4)
    t4 = ds["test_by_len"][4]
    sc_true = compute_shortcut_metrics([it["answer"] for it in t4], t4)
    assert sc_true["uses_any_shortcut"] is False
    sc_s1 = compute_shortcut_metrics([it["shortcut_sum_all"] for it in t4], t4)
    assert sc_s1["uses_shortcut_sum_all"] is True and sc_s1["shortcut_sum_all_pred_count"] == len(t4)
    sc_s2 = compute_shortcut_metrics([it["shortcut_parity"] for it in t4], t4)
    assert sc_s2["uses_shortcut_parity"] is True and sc_s2["shortcut_parity_pred_count"] == len(t4)
    # Noise guard: 3 hits at L=16 (where shortcut_sum_all_true_rate == 0.0) must NOT trigger flag (< 5 min count)
    t16 = ds["test_by_len"][16]
    preds_noise3 = [it["shortcut_sum_all"] if i < 3 else 999999 for i, it in enumerate(t16)]
    sc_n3 = compute_shortcut_metrics(preds_noise3, t16)
    assert sc_n3["shortcut_sum_all_pred_count"] == 3 and sc_n3["uses_shortcut_sum_all"] is False
    preds_hit5 = [it["shortcut_sum_all"] if i < 5 else 999999 for i, it in enumerate(t16)]
    sc_h5 = compute_shortcut_metrics(preds_hit5, t16)
    assert sc_h5["shortcut_sum_all_pred_count"] == 5 and sc_h5["uses_shortcut_sum_all"] is True
    # Confirm bit-identical fit/test dataset hashes preserved
    assert m["sha256"]["fit"][:12] == "8e5c115035e9" and m["sha256"]["test"][:12] == "421089211ebf"

    # Run mandatory 1,000-problems-per-length shortcut coincidence audit!
    audit_1k = audit_shortcuts_1000_per_length()
    for L in TEST_LENGTHS:
        row = audit_1k[f"L{L}"]
        assert row["max_answer_freq"] <= MAX_ANSWER_FREQ
        assert row["shortcut_sum_all_correct_rate"] < 0.08
        assert row["shortcut_parity_correct_rate"] < 0.12

    print(
        f"[ITEM167_T1C_SELF_TEST] PASS | fit=1000 (max_freq={m['fit_overall_max_ans_freq']:.4f}) "
        f"| fit_sha={m['sha256']['fit'][:12]} test_sha={m['sha256']['test'][:12]}"
    )
    print("[ITEM167_T1C_AUDIT_1000_PER_LEN]")
    for L in TEST_LENGTHS:
        r = audit_1k[f"L{L}"]
        print(
            f"  L={L:2d}: max_freq={r['max_answer_freq']:.4f} | "
            f"sum_all_eq_true={r['shortcut_sum_all_correct_rate']:.4f} (3x={r['shortcut_sum_all_3x_threshold']:.4f}) | "
            f"parity_eq_true={r['shortcut_parity_correct_rate']:.4f} (3x={r['shortcut_parity_3x_threshold']:.4f})"
        )


if __name__ == "__main__":
    _self_test()
