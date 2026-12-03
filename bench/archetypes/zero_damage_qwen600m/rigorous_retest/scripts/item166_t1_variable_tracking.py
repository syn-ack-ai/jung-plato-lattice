#!/usr/bin/env python3
"""
Exploratory Item 166 (Referee Note 2026-12-02 15:55 PT) — T1 Variable Tracking Generator,
Prompts, Trace Verifier, Token-to-Step Mapper, and Statement-Swap Builder.

STATUS: EXPLORATORY_UNREGISTERED (generated synthetic benchmark; commit generator and seeds ONLY;
NEVER commit generated task text or activations to git).

Specification:
  - Chain of L assignments: e.g. "k = 3. b = k + 4. x = b - 2. What is x?"
  - Each statement after the initial value uses the previous variable, + or - a single-digit
    constant (1..9). Initial value is a single-digit integer (-9..9).
  - Answers spread evenly over [-5L, +5L], with NO answer more common than 6.0% (asserted).
  - Fit lengths: 2, 3, 4 (1,000 problems total: 334 / 333 / 333).
  - Test lengths: 2, 3, 4, 6, 8, 12, 16 (100 problems per length, disjoint seeds).
  - Trace format (one line per step): "b = k + 4 = 7." ... "Answer: 5".
  - Statement-swap control: for each test problem i of length L, uses the statements of a
    deranged other problem j of the same length L (with gold(j) != gold(i)), bijectively
    renaming variables so the final assigned variable matches problem i's queried variable
    (preserving the exact question "What is <v_last(i)>?").
"""
from __future__ import annotations

from collections import Counter
import hashlib
import json
import re
from typing import Any

import numpy as np

# Committed deterministic seeds (disjoint across few-shot, fit, test lengths, and swap)
SEED_FEWSHOT = 166000
SEED_FIT = 166100
SEED_TEST_BASE = 166200   # seed for test length L is SEED_TEST_BASE + L
SEED_SWAP_BASE = 166900   # seed for swap derangement at length L is SEED_SWAP_BASE + L

FIT_LENGTHS = (2, 3, 4)
FIT_COUNTS = {2: 334, 3: 333, 4: 333}  # sums to 1,000
TEST_LENGTHS = (2, 3, 4, 6, 8, 12, 16)
TEST_COUNT_PER_LENGTH = 100
FEWSHOT_LENGTHS = (2, 3, 3, 4)
MAX_ANSWER_FREQ = 0.06

# 24 unambiguous lowercase single-letter variable names (omits 'l' and 'o'; supports L <= 24)
VAR_POOL = tuple("abcdefghijkmnpqrstuvwxyz")

STEP_LINE_RE = re.compile(
    r"^\s*([a-z])\s*=\s*([a-z])\s*([+-])\s*(\d+)\s*=\s*(-?\d+)\s*\.?\s*$"
)
ANS_LINE_RE = re.compile(r"^\s*Answer\s*:\s*(-?\d+)\b")
INT_RE = re.compile(r"(-?\d+)")


def _sample_bridge_chain(rng: np.random.Generator, length: int, target: int) -> tuple[int, list[tuple[str, int]], list[int]]:
    """Sample a random valid chain of length L with v_0 in [-9, 9], deltas in {-9..-1, +1..+9},
    and final value v_{L-1} == target, uniformly over reachable single-digit moves at each step."""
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
        assert valid_deltas, f"No valid delta at step={step_idx}, cur={cur}, target={target}, L={length}"
        d = int(valid_deltas[int(rng.integers(0, len(valid_deltas)))])
        op = "+" if d > 0 else "-"
        c = abs(d)
        cur = cur + d
        ops.append((op, c))
        vals.append(cur)

    assert vals[-1] == target
    return v0, ops, vals


def _format_problem_and_trace(
    var_names: list[str],
    v0: int,
    ops: list[tuple[str, int]],
    vals: list[int],
) -> tuple[str, str, str, str]:
    """Return (statements_str, question_str, problem_str, gold_trace_str)."""
    L = len(var_names)
    assert len(ops) == L - 1 and len(vals) == L
    stmts = [f"{var_names[0]} = {v0}."]
    trace_lines = []
    for k in range(1, L):
        op, c = ops[k - 1]
        stmts.append(f"{var_names[k]} = {var_names[k - 1]} {op} {c}.")
        trace_lines.append(f"{var_names[k]} = {var_names[k - 1]} {op} {c} = {vals[k]}.")
    statements_str = " ".join(stmts)
    question_str = f"What is {var_names[-1]}?"
    problem_str = f"{statements_str} {question_str}"
    trace_lines.append(f"Answer: {vals[-1]}")
    gold_trace_str = "\n".join(trace_lines)
    return statements_str, question_str, problem_str, gold_trace_str


def _generate_length_bucket(
    length: int,
    n_items: int,
    seed: int,
    split_tag: str,
    forbidden_problems: set[str],
    enforce_freq_cap: bool = True,
) -> list[dict[str, Any]]:
    """Generate `n_items` unique problems of length `length` with answers evenly spread over [-5L, +5L]."""
    rng = np.random.default_rng(int(seed))
    ans_space = list(range(-5 * length, 5 * length + 1))
    # Stratified cycle across [-5L, +5L] so answers are evenly spread and max_freq <= 6%
    targets: list[int] = []
    while len(targets) < n_items:
        perm = rng.permutation(ans_space).tolist()
        targets.extend(perm)
    targets = targets[:n_items]
    rng.shuffle(targets)

    items: list[dict[str, Any]] = []
    seen_local: set[str] = set()
    for idx, tgt in enumerate(targets):
        for _attempt in range(200):
            var_idx = rng.choice(len(VAR_POOL), size=length, replace=False)
            vnames = [VAR_POOL[int(i)] for i in var_idx]
            v0, ops, vals = _sample_bridge_chain(rng, length, int(tgt))
            stmts_s, q_s, prob_s, trace_s = _format_problem_and_trace(vnames, v0, ops, vals)
            if prob_s not in forbidden_problems and prob_s not in seen_local:
                seen_local.add(prob_s)
                items.append(
                    {
                        "id": f"{split_tag}_L{length}_{idx:04d}",
                        "split": split_tag,
                        "length": int(length),
                        "vars": vnames,
                        "v0": int(v0),
                        "ops": ops,
                        "vals": vals,
                        "answer": int(vals[-1]),
                        "statements": stmts_s,
                        "question": q_s,
                        "problem": prob_s,
                        "gold_trace": trace_s,
                    }
                )
                break
        else:
            raise RuntimeError(f"Failed to sample unique problem for L={length}, idx={idx}")

    if enforce_freq_cap:
        cnt = Counter(it["answer"] for it in items)
        max_f = max(cnt.values()) / float(len(items))
        assert max_f <= MAX_ANSWER_FREQ + 1e-12, (
            f"Answer frequency cap violated on {split_tag} L={length}: max_freq={max_f:.4f} > {MAX_ANSWER_FREQ}"
        )
        assert min(cnt.keys()) >= -5 * length and max(cnt.keys()) <= 5 * length
    return items


def generate_item166_datasets() -> dict[str, Any]:
    """Deterministically generate few-shot (4), fit (1,000), test (7x100=700), and test statement-swaps."""
    used_problems: set[str] = set()

    # 1) 4-shot fit-length examples (L = 2, 3, 3, 4)
    rng_fs = np.random.default_rng(SEED_FEWSHOT)
    fewshot: list[dict[str, Any]] = []
    fs_targets = [7, 5, -6, 11]
    for idx, (L, tgt) in enumerate(zip(FEWSHOT_LENGTHS, fs_targets)):
        var_idx = rng_fs.choice(len(VAR_POOL), size=L, replace=False)
        vnames = [VAR_POOL[int(i)] for i in var_idx]
        v0, ops, vals = _sample_bridge_chain(rng_fs, L, tgt)
        stmts_s, q_s, prob_s, trace_s = _format_problem_and_trace(vnames, v0, ops, vals)
        used_problems.add(prob_s)
        fewshot.append(
            {
                "id": f"fewshot_{idx}",
                "split": "fewshot",
                "length": int(L),
                "vars": vnames,
                "v0": int(v0),
                "ops": ops,
                "vals": vals,
                "answer": int(vals[-1]),
                "statements": stmts_s,
                "question": q_s,
                "problem": prob_s,
                "gold_trace": trace_s,
            }
        )

    # 2) Fit set: 1,000 problems across L in (2, 3, 4)
    fit_items: list[dict[str, Any]] = []
    for L in FIT_LENGTHS:
        bucket = _generate_length_bucket(L, FIT_COUNTS[L], SEED_FIT + L, "fit", used_problems, enforce_freq_cap=True)
        for it in bucket:
            used_problems.add(it["problem"])
        fit_items.extend(bucket)
    # Deterministic interleave order for fit_items
    rng_fit_ord = np.random.default_rng(SEED_FIT)
    fit_perm = rng_fit_ord.permutation(len(fit_items)).tolist()
    fit_items = [fit_items[i] for i in fit_perm]
    fit_cnt = Counter(it["answer"] for it in fit_items)
    fit_max_freq = max(fit_cnt.values()) / float(len(fit_items))
    assert len(fit_items) == 1000
    assert fit_max_freq <= MAX_ANSWER_FREQ + 1e-12, f"Fit overall max_freq={fit_max_freq:.4f}"

    # 3) Test set: 100 problems per length for L in (2, 3, 4, 6, 8, 12, 16)
    test_by_len: dict[int, list[dict[str, Any]]] = {}
    test_items: list[dict[str, Any]] = []
    for L in TEST_LENGTHS:
        bucket = _generate_length_bucket(
            L, TEST_COUNT_PER_LENGTH, SEED_TEST_BASE + L, "test", used_problems, enforce_freq_cap=True
        )
        for it in bucket:
            used_problems.add(it["problem"])
        test_by_len[L] = bucket
        test_items.extend(bucket)

    # 4) Statement-swap controls (same length L, gold(j) != gold(i), preserving exact question "What is <v_last(i)>?")
    swap_by_len: dict[int, list[dict[str, Any]]] = {}
    for L in TEST_LENGTHS:
        bucket = test_by_len[L]
        n = len(bucket)
        rng_sw = np.random.default_rng(SEED_SWAP_BASE + L)
        # Find derangement where perm[i] != i and answer[perm[i]] != answer[i]
        perm = None
        for _ in range(500):
            cand = rng_sw.permutation(n).tolist()
            if all(cand[i] != i and bucket[cand[i]]["answer"] != bucket[i]["answer"] for i in range(n)):
                perm = cand
                break
        assert perm is not None, f"Failed to construct answer-disjoint swap derangement for L={L}"

        sw_list = []
        for i, orig in enumerate(bucket):
            donor = bucket[perm[i]]
            target_q_var = orig["vars"][-1]
            # Bijectively rename donor's variables so donor's last var == target_q_var
            d_vars = list(donor["vars"])
            old_last = d_vars[-1]
            if target_q_var != old_last:
                if target_q_var in d_vars:
                    k_hit = d_vars.index(target_q_var)
                    d_vars[k_hit], d_vars[-1] = old_last, target_q_var
                else:
                    d_vars[-1] = target_q_var
            assert len(set(d_vars)) == L and d_vars[-1] == target_q_var
            stmts_s, q_s, prob_s, trace_s = _format_problem_and_trace(d_vars, donor["v0"], donor["ops"], donor["vals"])
            assert q_s == orig["question"]
            assert donor["answer"] != orig["answer"]
            sw_list.append(
                {
                    "id": f"swap_{orig['id']}",
                    "orig_id": orig["id"],
                    "donor_id": donor["id"],
                    "length": int(L),
                    "vars": d_vars,
                    "v0": int(donor["v0"]),
                    "ops": donor["ops"],
                    "vals": donor["vals"],
                    "orig_answer": int(orig["answer"]),
                    "swapped_answer": int(donor["answer"]),
                    "statements": stmts_s,
                    "question": q_s,
                    "problem": prob_s,
                    "gold_trace": trace_s,
                }
            )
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
            per_len_stats[split_name][f"L{L}"] = {
                "n": len(xs),
                "min_ans": int(min(cnt.keys())),
                "max_ans": int(max(cnt.keys())),
                "n_unique_ans": len(cnt),
                "max_ans_freq": round(max(cnt.values()) / float(len(xs)), 5),
            }

    manifest = {
        "task": "T1_variable_tracking",
        "seeds": {
            "fewshot": SEED_FEWSHOT,
            "fit": SEED_FIT,
            "test_base": SEED_TEST_BASE,
            "swap_base": SEED_SWAP_BASE,
        },
        "n_fewshot": len(fewshot),
        "n_fit": len(fit_items),
        "n_test": len(test_items),
        "fit_lengths": list(FIT_LENGTHS),
        "test_lengths": list(TEST_LENGTHS),
        "fit_overall_max_ans_freq": round(fit_max_freq, 5),
        "per_length_answer_distribution": per_len_stats,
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
    """4-shot raw base-model prompt eliciting the exact one-line-per-step trace ending in 'Answer: <int>'."""
    blocks = [f"Problem: {ex['problem']}\n{ex['gold_trace']}" for ex in fewshot]
    blocks.append(f"Problem: {problem_str}\n")
    return "\n\n".join(blocks)


def build_direct_prompt(problem_str: str, fewshot: list[dict[str, Any]]) -> str:
    """4-shot raw base-model direct-answer prompt (NO trace) ending at 'Answer:'."""
    blocks = [f"Problem: {ex['problem']}\nAnswer: {ex['answer']}" for ex in fewshot]
    blocks.append(f"Problem: {problem_str}\nAnswer:")
    return "\n\n".join(blocks)


def parse_direct_answer(gen_text: str) -> int | None:
    """Parse first integer on the first line of direct-answer generation."""
    first_line = gen_text.split("\n", 1)[0].strip()
    m = INT_RE.match(first_line)
    if m is None:
        return None
    try:
        return int(m.group(1))
    except ValueError:
        return None


def truncate_trace_at_answer(raw_gen: str) -> str:
    """Truncate raw base-model continuation cleanly at the end of the first 'Answer: <int>' line
    (or before any next 'Problem:' header)."""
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
    """Strictly verify a generated worked trace against ground-truth `item`.
    Returns:
      - `clean_trace`: trace truncated cleanly through the Answer line
      - `pred_answer`: parsed integer after 'Answer:' (or None)
      - `final_correct`: bool (pred_answer == item['answer'])
      - `all_steps_and_final_correct`: bool (every step line matches var/op/const/value AND final_correct)
      - `step_val_char_spans`: list of (char_start, char_end, running_val, step_idx) in `clean_trace` for each
        step line k=1..L-1 (ONLY populated when all_steps_and_final_correct is True; else empty)
      - `line_char_spans`: list of (char_start, char_end, step_idx) covering each line in `clean_trace`
        (step_idx = 1..L-1 for step lines, L for Answer line).
    """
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
    L = int(item["length"])
    expected_steps = L - 1

    # Check every step line strictly
    all_steps_ok = final_correct and (ans_line_idx == expected_steps)
    step_val_spans: list[tuple[int, int, int, int]] = []
    line_spans: list[tuple[int, int, int]] = []

    if all_steps_ok:
        offset = 0
        for li, ln in enumerate(lines):
            ln_start = offset
            ln_end = offset + len(ln)
            offset = ln_end + 1  # +1 for '\n'
            if li < expected_steps:
                m = STEP_LINE_RE.match(ln)
                if m is None:
                    all_steps_ok = False
                    break
                lhs, prev_v, op_s, c_s, val_s = m.group(1), m.group(2), m.group(3), m.group(4), m.group(5)
                exp_lhs = item["vars"][li + 1]
                exp_prev = item["vars"][li]
                exp_op, exp_c = item["ops"][li]
                exp_val = int(item["vals"][li + 1])
                if not (lhs == exp_lhs and prev_v == exp_prev and op_s == exp_op and int(c_s) == int(exp_c) and int(val_s) == exp_val):
                    all_steps_ok = False
                    break
                vs = ln_start + m.start(5)
                ve = ln_start + m.end(5)
                assert clean[vs:ve] == val_s
                step_val_spans.append((vs, ve, exp_val, li + 1))
                line_spans.append((ln_start, ln_end, li + 1))
            else:
                line_spans.append((ln_start, ln_end, L))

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
    step_val_char_spans: list[tuple[int, int, int, int]],
    line_char_spans: list[tuple[int, int, int]],
) -> dict[str, Any]:
    """Tokenize `prompt_text + clean_trace` with native single BOS (no extra special tokens) and return:
      - `full_ids`: list[int]
      - `trace_tok_indices`: list[int] (indices into `full_ids` belonging strictly to `clean_trace`)
      - `trace_tok_steps`: list[int] (step index 1..L-1 for step lines, L for Answer line, 0 for newline/sep)
      - `step_end_tok_indices`: list[int] (for each step k=1..L-1, the exact last token index in `full_ids`
        that writes that step's value `<val>`)
      - `step_running_vals`: list[int] (ground-truth running integer value at each step k=1..L-1)
      - `step_numbers`: list[int] (1..L-1)
    """
    full_text = prompt_text + clean_trace
    trace_char0 = len(prompt_text)

    enc = tok(full_text, add_special_tokens=False, return_offsets_mapping=True)
    raw_ids = list(enc["input_ids"])
    offs = list(enc["offset_mapping"])

    # Prepend single native BOS if model uses one (Gemma-4 uses bos_token_id=2)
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
            full_ti = ti + tok_shift
            trace_tok_indices.append(full_ti)
            # Determine which line/step this token belongs to (using midpoint / end inside trace)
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
    for vs, ve, rval, snum in step_val_char_spans:
        abs_vs = trace_char0 + vs
        abs_ve = trace_char0 + ve
        hit_toks = [ti + tok_shift for ti, (cs, ce) in enumerate(offs) if ce > abs_vs and cs < abs_ve]
        assert hit_toks, f"Failed to locate value token for step {snum} span ({abs_vs},{abs_ve})"
        step_end_tok_indices.append(int(hit_toks[-1]))
        step_running_vals.append(int(rval))
        step_numbers.append(int(snum))

    assert len(trace_tok_indices) >= len(step_end_tok_indices) >= 1
    assert set(step_end_tok_indices).issubset(set(trace_tok_indices))
    return {
        "full_ids": full_ids,
        "trace_tok_indices": trace_tok_indices,
        "trace_tok_steps": trace_tok_steps,
        "step_end_tok_indices": step_end_tok_indices,
        "step_running_vals": step_running_vals,
        "step_numbers": step_numbers,
    }


def _self_test() -> None:
    ds = generate_item166_datasets()
    m = ds["manifest"]
    assert m["n_fewshot"] == 4
    assert m["n_fit"] == 1000
    assert m["n_test"] == 700
    assert m["fit_overall_max_ans_freq"] <= MAX_ANSWER_FREQ
    assert m["zero_overlap_verified"] is True

    # Verify every single gold trace passes strict step-by-step verification
    for it in ds["fewshot"] + ds["fit"] + ds["test"]:
        v = verify_trace_and_extract_spans(it["gold_trace"] + "\n\nProblem: dummy", it)
        assert v["final_correct"] and v["all_steps_and_final_correct"]
        assert len(v["step_val_char_spans"]) == it["length"] - 1
        # Corrupt one intermediate step -> must fail all_steps_and_final_correct even if final answer stays right
        lines = it["gold_trace"].split("\n")
        bad_val = it["vals"][1] + 1
        op0, c0 = it["ops"][0]
        lines[0] = f"{it['vars'][1]} = {it['vars'][0]} {op0} {c0} = {bad_val}."
        v_bad = verify_trace_and_extract_spans("\n".join(lines), it)
        assert v_bad["final_correct"] is True
        assert v_bad["all_steps_and_final_correct"] is False

    # Verify statement-swap controls
    for L in TEST_LENGTHS:
        origs = ds["test_by_len"][L]
        swaps = ds["swap_by_len"][L]
        assert len(origs) == len(swaps) == TEST_COUNT_PER_LENGTH
        for o, s in zip(origs, swaps):
            assert o["question"] == s["question"]
            assert o["answer"] != s["swapped_answer"]
            assert s["orig_answer"] == o["answer"]
            assert o["statements"] != s["statements"]

    # Verify direct-answer parser
    assert parse_direct_answer(" -14\nProblem: ...") == -14
    assert parse_direct_answer("7") == 7
    assert parse_direct_answer("not a number") is None

    # Determinism check
    ds2 = generate_item166_datasets()
    assert ds["manifest"]["sha256"] == ds2["manifest"]["sha256"]

    print(
        f"[ITEM166_T1_SELF_TEST] PASS | fit={m['n_fit']} (max_freq={m['fit_overall_max_ans_freq']:.4f}) "
        f"| test={m['n_test']} | fit_sha={m['sha256']['fit'][:12]} test_sha={m['sha256']['test'][:12]}"
    )


if __name__ == "__main__":
    _self_test()
