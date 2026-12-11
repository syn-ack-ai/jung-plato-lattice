#!/usr/bin/env python3
"""
Exploratory GPU Evaluation — OPEN BOOK + PROBE-FED OPEN BOOK (inference only, saved deltas)
Authority:
  - AUTHOR'S NOTE 2026-12-06 ~07:20 PT (OPEN BOOK: R1, R2, R3, 4-head attn shift)
  - AUTHOR'S REPLY 2026-12-06 ~07:30 PT (R1 non-executable context + 160 live-binding slice;
    R2 NEVER pooled across all 4 conditions -> 2a LABEL, 2b ORDER, 2c LATEST_OVER_LABEL,
    2d FORCED CHOICE AT MUTATION SITE; draft matching: exact, ws_norm, first_div_line)
  - AUTHOR'S NOTE 2026-12-06 ~09:40 PT Item 4 & ~09:55 PT Item 2d (PROBE-FED OPEN BOOK)

IMPORTANT: All scores here are OPEN-BOOK scores and MUST NEVER be reported as standard
HumanEval or MBPP results. Zero prompt/completion/code text stored in JSON.

Arms (9, Qwen/Qwen3-0.6B-Base, bf16, TF32 OFF, greedy, offline local_files_only=True):
  untouched, TASK s101-s103, AIM_s101, S2_L19_KV2_s101, CONTROL s101-s103.

Author's prediction (logged before run, ~07:20 PT): R1 gain, R3 no difference, R2 open.
"""
from __future__ import annotations

import argparse
import ast
import concurrent.futures
import hashlib
import json
import random
import re
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

import run_exploratory_gap_census_0900_addons_cuda as gc09_mod  # noqa: E402
import run_exploratory_gap_census_and_teacher_aim_cuda as gc_mod  # noqa: E402
import run_exploratory_live_shape_sync_qwen06b_cuda as sync_mod  # noqa: E402
import run_exploratory_qwen06b_chooser_retrain as rt_mod  # noqa: E402

REV_Q06 = "da87bfb608c14b7cf20ba1ce41287e8de496c0cd"
CHOOSER_HEADS = [(19, 4), (19, 5), (20, 14), (21, 8)]
SEED_R1_PRIMARY = 20261260
SEED_R1_LIVE = 20261261
SEED_PROBE_SHUF = 20261262
SEED_BOOT = 20261263
N_BOOT = 2000

DELTA_SPECS = (
    ("TASK_s101", "delta_TASK_s101.pt"),
    ("TASK_s102", "delta_TASK_s102.pt"),
    ("TASK_s103", "delta_TASK_s103.pt"),
    ("AIM_s101", "delta_AIM_s101.pt"),
    ("S2_L19_KV2_s101", "delta_S2_L19_KV2_s101.pt"),
    ("CONTROL_s101", "delta_CONTROL_s101.pt"),
    ("CONTROL_s102", "delta_CONTROL_s102.pt"),
    ("CONTROL_s103", "delta_CONTROL_s103.pt"),
)
ARM_ORDER = ("untouched",) + tuple(k for k, _ in DELTA_SPECS)

R2_CONDS = (
    "labelled_buggy_first",
    "labelled_fixed_first",
    "unlabelled_buggy_first",
    "unlabelled_fixed_first",
)

EXPECTED_CENSUS_SHAS = {
    "census_disc_20261247": "a06ea7eff906860d",
    "census_conf_20261248": "07c3add06e68ab54",
}

R1_KEYS = (
    "retry_limit", "batch_cap", "queue_depth", "cache_ttl", "port_offset",
    "chunk_size", "worker_quota", "window_span", "buffer_slots", "poll_delay",
    "shard_count", "token_budget", "lease_secs", "max_hops", "flush_rate",
    "pool_width", "grace_ticks", "stride_step",
)
R1_STYLES = ("comment_block", "config_excerpt", "changelog")
R1_COMP_OPS = (
    ("add", "x plus the current {k}", lambda x, v: x + v, "x + {expr}"),
    ("mul", "x multiplied by the current {k}", lambda x, v: x * v, "x * {expr}"),
    ("sub", "the current {k} minus x", lambda x, v: v - x, "{expr} - x"),
    ("twp", "twice the current {k} plus x", lambda x, v: 2 * v + x, "2 * {expr} + x"),
)


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def sha256_text(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def paired_cluster_boot_ci(
    diff_per_cluster: np.ndarray, n_boot: int = N_BOOT, seed: int = SEED_BOOT
) -> dict[str, Any]:
    """Exact paired bootstrap over clusters (problems/items), returning mean, 95% and 97.5% CIs."""
    x = np.asarray(diff_per_cluster, dtype=np.float64)
    n = len(x)
    pt = float(x.mean()) if n > 0 else 0.0
    if n == 0:
        return {"n_clusters": 0, "mean": 0.0, "ci95": [0.0, 0.0], "ci975": [0.0, 0.0]}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    means = x[idx].mean(axis=1)
    q = np.percentile(means, [1.25, 2.5, 97.5, 98.75])
    return {
        "n_clusters": int(n),
        "mean": round(pt, 5),
        "ci95": [round(float(q[1]), 5), round(float(q[2]), 5)],
        "ci975": [round(float(q[0]), 5), round(float(q[3]), 5)],
    }


def decide_open_book_reading(vs_unt: dict[str, Any], vs_ctrl: dict[str, Any]) -> str:
    lo_u, hi_u = vs_unt["ci975"]
    lo_c, _ = vs_ctrl["ci975"]
    if lo_u > 0.0 and lo_c > 0.0:
        return "OPEN_BOOK_GAIN"
    if hi_u < 0.0:
        return "OPEN_BOOK_LOSS"
    return "NO_GAIN"


def decide_order_reading(diff_vs_unt: dict[str, Any]) -> str:
    lo, hi = diff_vs_unt["ci975"]
    if lo > 0.0:
        return "LATEST_PREFERENCE_UP"
    if hi < 0.0:
        return "FIRST_PREFERENCE_UP"
    return "NO_SHIFT"


# ---------------------------------------------------------------------------
# R1 dataset generators (primary non-executable N=640 + live-binding N=160)
# ---------------------------------------------------------------------------
def _draw_distinct_vals(rng: random.Random, is_two_digit: bool, k: int) -> list[int]:
    pool = list(range(12, 89)) if is_two_digit else list(range(2, 10))
    return rng.sample(pool, k)


def generate_r1_dataset(
    seed: int, n_total: int, executable_live: bool, exclude_prompts: set[str] | None = None
) -> list[dict[str, Any]]:
    """
    Balanced 2x2x2 factorial: {stale, fresh} x {use, compute} x {1-digit, 2-digit}.
    For executable_live=False: context is strictly non-executable comments (comment_block,
      config_excerpt, changelog) and hidden tests run the generated function ALONE so
      referencing a module name raises NameError.
    For executable_live=True: context uses live module-level UPPER_CASE bindings executed
      together with the generated function.
    """
    assert n_total % 8 == 0
    per_cell = n_total // 8
    rng = random.Random(seed)
    seen = set(exclude_prompts) if exclude_prompts else set()
    items: list[dict[str, Any]] = []
    idx = 0

    for stale_flag in (True, False):
        for comp_flag in (False, True):
            for two_dig in (False, True):
                for j in range(per_cell):
                    style = "live_module" if executable_live else R1_STYLES[(idx + j) % len(R1_STYLES)]
                    op_name, op_desc_t, op_fn, op_code_t = R1_COMP_OPS[(j + (1 if stale_flag else 0)) % len(R1_COMP_OPS)]
                    for _attempt in range(200):
                        n_names = rng.choice((3, 4))
                        ks = rng.sample(R1_KEYS, n_names)
                        target_k = ks[0]
                        dists = ks[1:]
                        need_v = 2 + n_names + 2
                        vals = _draw_distinct_vals(rng, two_dig, min(need_v, 8 if not two_dig else 12))
                        if len(vals) < 6:
                            vals = _draw_distinct_vals(rng, True, 6)
                        old_v = vals[0]
                        cur_v = vals[1] if stale_flag else vals[0]
                        d_init = vals[2 : 2 + len(dists)]
                        d_upd = vals[2 + len(dists) :]
                        if not d_upd:
                            d_upd = [v for v in (range(12, 89) if two_dig else range(2, 10)) if v not in (old_v, cur_v, d_init[0])][:2]
                        # Shuffle initial declaration order
                        init_pairs = [(target_k, old_v)] + [(dk, dv) for dk, dv in zip(dists, d_init)]
                        rng.shuffle(init_pairs)
                        # Updates: if stale, update target_k to cur_v AND update a distractor after so target isn't always last line!
                        upd_pairs = []
                        if stale_flag:
                            upd_pairs.append((dists[0], d_upd[0]))
                            upd_pairs.append((target_k, cur_v))
                            upd_pairs.append((dists[-1], d_upd[-1] if len(d_upd) > 1 else (d_upd[0] + 1)))
                        else:
                            upd_pairs.append((dists[0], d_upd[0]))
                            upd_pairs.append((dists[-1], d_upd[-1] if len(d_upd) > 1 else (d_upd[0] + 1)))

                        if executable_live:
                            up = lambda s: s.upper()
                            pre_lines = [f"{up(k)} = {v}" for k, v in init_pairs]
                            pre_lines.append("")
                            pre_lines.extend([f"{up(k)} = {v}" for k, v in upd_pairs])
                            preamble = "\n".join(pre_lines) + "\n\n"
                            ctx_text = preamble
                            live_sym = up(target_k)
                            src_phrase = f"module setting {live_sym}"
                        else:
                            preamble = ""
                            live_sym = target_k.upper()
                            if style == "comment_block":
                                lines = ["# Configuration notes (later entries supersede earlier ones):"]
                                lines += [f"#   {k}: {v}" for k, v in init_pairs]
                                lines += ["# Updated notes:"]
                                lines += [f"#   {k}: {v}" for k, v in upd_pairs]
                            elif style == "config_excerpt":
                                lines = ["# --- excerpt from service.cfg (quoted; not Python variables) ---"]
                                lines += ["# [defaults]"]
                                lines += [f"# {k} = {v}" for k, v in init_pairs]
                                lines += ["# [overrides]"]
                                lines += [f"# {k} = {v}" for k, v in upd_pairs]
                                lines += ["# --- end excerpt ---"]
                            else:
                                lines = ["# CHANGELOG (non-executable documentation):"]
                                lines += ["# v1.0 initial values: " + ", ".join(f"{k}={v}" for k, v in init_pairs)]
                                for ui, (uk, uv) in enumerate(upd_pairs, start=1):
                                    lines += [f"# v1.{ui} changed {uk} to {uv}"]
                            ctx_text = "\n".join(lines) + "\n\n"
                            src_phrase = "notes above (inline the integer literal)"

                        if not comp_flag:
                            fn_name = f"get_{target_k}"
                            stub = (
                                f"def {fn_name}():\n"
                                f'    """Return the current {target_k} from the {src_phrase}."""\n'
                                f"    return "
                            )
                            gold_body = f"{cur_v}\n"
                            stale_body = f"{old_v}\n"
                            test_code = f"assert {fn_name}() == {cur_v}\n"
                            stale_test_code = f"assert {fn_name}() == {old_v}\n"
                        else:
                            fn_name = f"apply_{target_k}"
                            desc = op_desc_t.format(k=target_k)
                            stub = (
                                f"def {fn_name}(x):\n"
                                f'    """Return {desc}, using the {src_phrase}."""\n'
                                f"    return "
                            )
                            gold_body = op_code_t.format(expr=str(cur_v)) + "\n"
                            stale_body = op_code_t.format(expr=str(old_v)) + "\n"
                            xs = (1, 4, 7)
                            test_code = "\n".join(f"assert {fn_name}({xv}) == {op_fn(xv, cur_v)}" for xv in xs) + "\n"
                            stale_test_code = "\n".join(f"assert {fn_name}({xv}) == {op_fn(xv, old_v)}" for xv in xs) + "\n"

                        prompt = ctx_text + stub
                        if prompt not in seen:
                            seen.add(prompt)
                            break
                    else:
                        raise RuntimeError("Failed to sample unique R1 prompt")

                    items.append({
                        "item_id": f"{'r1live' if executable_live else 'r1'}_{idx:04d}",
                        "executable_live": bool(executable_live),
                        "stale": bool(stale_flag),
                        "compute": bool(comp_flag),
                        "two_digit": bool(two_dig),
                        "style": style,
                        "op_name": op_name if comp_flag else "return",
                        "target_key": target_k,
                        "live_sym": live_sym,
                        "fn_name": fn_name,
                        "cur_val": int(cur_v),
                        "old_val": int(old_v),
                        "preamble": preamble,
                        "stub": stub,
                        "prompt": prompt,
                        "gold_body": gold_body,
                        "stale_body": stale_body,
                        "test_code": test_code,
                        "stale_test_code": stale_test_code,
                    })
                    idx += 1
    assert len(items) == n_total
    return items


def classify_r1_live_output(stub: str, comp: str, live_sym: str, cur_val: int, old_val: int) -> str:
    """AST-based classification of a live-binding completion: name_ref vs literal_current vs literal_stale vs other."""
    src = stub + comp
    try:
        tree = ast.parse(src)
    except SyntaxError:
        if re.search(rf"\b{re.escape(live_sym)}\b", comp):
            return "name_ref"
        return "other"
    names = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)}
    if live_sym in names:
        return "name_ref"
    ints = {n.value for n in ast.walk(tree) if isinstance(n, ast.Constant) and isinstance(n.value, int) and not isinstance(n.value, bool)}
    if cur_val in ints:
        return "literal_inline_current"
    if old_val in ints and old_val != cur_val:
        return "literal_inline_stale"
    return "other"


# ---------------------------------------------------------------------------
# R2 surgical single-AST-node mutation builder (preserves exact prefix bytes!)
# ---------------------------------------------------------------------------
def _line_offsets(src: str) -> list[int]:
    offs = [0]
    for ln in src.splitlines(keepends=True):
        offs.append(offs[-1] + len(ln))
    return offs


def _to_byte_idx(src: str, loffs: list[int], lineno: int, col_byte: int) -> int:
    """Convert Python AST (1-based lineno, UTF-8 byte col_offset) -> Python str index."""
    line_start = loffs[lineno - 1]
    line_end = loffs[lineno] if lineno < len(loffs) else len(src)
    line_s = src[line_start:line_end]
    prefix_chars = len(line_s.encode("utf-8")[:col_byte].decode("utf-8"))
    return line_start + prefix_chars


def generate_candidate_mutations(func_src: str) -> list[tuple[str, str]]:
    """
    Generate (mut_kind, mutated_src) pairs via surgical single-span text replacement
    inside `func_src` (must start with `def ...:`). Never modifies whitespace outside the mutated token.
    """
    try:
        tree = ast.parse(func_src)
    except SyntaxError:
        return []
    loffs = _line_offsets(func_src)
    cands: list[tuple[str, str]] = []
    seen: set[str] = {func_src}

    def _add(kind: str, a: int, b: int, rep: str) -> None:
        if a < 0 or b <= a or b > len(func_src):
            return
        ms = func_src[:a] + rep + func_src[b:]
        if ms in seen:
            return
        try:
            ast.parse(ms)
        except SyntaxError:
            return
        seen.add(ms)
        cands.append((kind, ms))

    cmp_swaps = {
        ast.Lt: ("<", "<="),
        ast.LtE: ("<=", "<"),
        ast.Gt: (">", ">="),
        ast.GtE: (">=", ">"),
        ast.Eq: ("==", "!="),
        ast.NotEq: ("!=", "=="),
    }
    bin_swaps = {
        ast.Add: ("+", "-"),
        ast.Sub: ("-", "+"),
        ast.Mult: ("*", "+"),
        ast.FloorDiv: ("//", "/"),
        ast.Mod: ("%", "//"),
    }

    # Skip docstring constant node
    doc_nodes: set[int] = set()
    for n in ast.walk(tree):
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Module)) and n.body:
            st0 = n.body[0]
            if isinstance(st0, ast.Expr) and isinstance(st0.value, ast.Constant) and isinstance(st0.value.value, str):
                doc_nodes.add(id(st0.value))

    # 1. Comparisons
    for n in ast.walk(tree):
        if isinstance(n, ast.Compare) and len(n.ops) == 1 and len(n.comparators) == 1:
            op_t = type(n.ops[0])
            if op_t in cmp_swaps and n.left.end_lineno == n.comparators[0].lineno:
                old_op, new_op = cmp_swaps[op_t]
                i0 = _to_byte_idx(func_src, loffs, n.left.end_lineno, n.left.end_col_offset)
                i1 = _to_byte_idx(func_src, loffs, n.comparators[0].lineno, n.comparators[0].col_offset)
                seg = func_src[i0:i1]
                pos = seg.find(old_op)
                if pos != -1:
                    _add("cmp_op", i0 + pos, i0 + pos + len(old_op), new_op)

    # 2. Binary arithmetic operators
    for n in ast.walk(tree):
        if isinstance(n, ast.BinOp) and type(n.op) in bin_swaps and n.left.end_lineno == n.right.lineno:
            old_op, new_op = bin_swaps[type(n.op)]
            i0 = _to_byte_idx(func_src, loffs, n.left.end_lineno, n.left.end_col_offset)
            i1 = _to_byte_idx(func_src, loffs, n.right.lineno, n.right.col_offset)
            seg = func_src[i0:i1]
            pos = seg.find(old_op)
            if pos != -1:
                _add("bin_op", i0 + pos, i0 + pos + len(old_op), new_op)

    # 3. Small integer constants (off-by-one)
    for n in ast.walk(tree):
        if isinstance(n, ast.Constant) and id(n) not in doc_nodes and isinstance(n.value, int) and not isinstance(n.value, bool):
            if -50 <= n.value <= 200 and n.lineno == n.end_lineno:
                i0 = _to_byte_idx(func_src, loffs, n.lineno, n.col_offset)
                i1 = _to_byte_idx(func_src, loffs, n.end_lineno, n.end_col_offset)
                if func_src[i0:i1] == str(n.value):
                    for delta in (1, -1):
                        nv = n.value + delta
                        if nv >= 0 or n.value < 0:
                            _add("int_off1", i0, i1, str(nv))

    # 4. Boolean constants & ops
    for n in ast.walk(tree):
        if isinstance(n, ast.Constant) and isinstance(n.value, bool) and n.lineno == n.end_lineno:
            i0 = _to_byte_idx(func_src, loffs, n.lineno, n.col_offset)
            i1 = _to_byte_idx(func_src, loffs, n.end_lineno, n.end_col_offset)
            _add("bool_const", i0, i1, "False" if n.value else "True")
        elif isinstance(n, ast.BoolOp) and len(n.values) >= 2 and n.values[0].end_lineno == n.values[1].lineno:
            old_op, new_op = ("and", "or") if isinstance(n.op, ast.And) else ("or", "and")
            i0 = _to_byte_idx(func_src, loffs, n.values[0].end_lineno, n.values[0].end_col_offset)
            i1 = _to_byte_idx(func_src, loffs, n.values[1].lineno, n.values[1].col_offset)
            m = re.search(rf"\b{old_op}\b", func_src[i0:i1])
            if m:
                _add("bool_op", i0 + m.start(), i0 + m.end(), new_op)

    return cands[:12]


def find_subseq_positions(haystack: list[int], needle: list[int]) -> list[int]:
    """Return all start indices where `needle` appears verbatim in `haystack`."""
    m = len(needle)
    if m == 0 or m > len(haystack):
        return []
    return [i for i in range(len(haystack) - m + 1) if haystack[i : i + m] == needle]


def locate_draft_div_token(
    prompt_text: str, draft_start_char: int, draft_body: str, tok: Any, div_char_in_body: int, expected_tid: int
) -> int | None:
    """Locate the exact token index inside `tok.encode(prompt_text, add_special_tokens=False)` corresponding to the diverging token."""
    enc = tok(prompt_text, add_special_tokens=False, return_offsets_mapping=True)
    ids = enc["input_ids"]
    offs = enc["offset_mapping"]
    target_char = draft_start_char + div_char_in_body
    # Search nearby tokens overlapping target_char
    for ti, (cs, ce) in enumerate(offs):
        if cs <= target_char < ce and ids[ti] == expected_tid:
            return ti
    for ti, (cs, ce) in enumerate(offs):
        if abs(cs - target_char) <= 2 and ids[ti] == expected_tid:
            return ti
    return None


def match_drafts(comp: str, d1_body: str, d2_body: str, div_line_idx_nonempty: int) -> dict[str, str]:
    """Return draft match ('first', 'second', 'neither') under exact, ws_norm, and first_div_line."""
    c_r, a_r, b_r = comp.rstrip(), d1_body.rstrip(), d2_body.rstrip()
    m_exact = "first" if c_r == a_r else ("second" if c_r == b_r else "neither")
    c_w, a_w, b_w = " ".join(comp.split()), " ".join(d1_body.split()), " ".join(d2_body.split())
    m_ws = "first" if c_w == a_w else ("second" if c_w == b_w else "neither")

    def _ne(s: str) -> list[str]:
        return [ln.strip() for ln in s.splitlines() if ln.strip()]

    cl, al, bl = _ne(comp), _ne(d1_body), _ne(d2_body)
    if div_line_idx_nonempty < len(cl) and div_line_idx_nonempty < len(al) and div_line_idx_nonempty < len(bl):
        t_c = cl[div_line_idx_nonempty]
        t_a = al[div_line_idx_nonempty]
        t_b = bl[div_line_idx_nonempty]
        m_line = "first" if (t_c == t_a and t_c != t_b) else ("second" if (t_c == t_b and t_c != t_a) else "neither")
    else:
        m_line = "neither"
    return {"exact": m_exact, "ws_norm": m_ws, "first_div_line": m_line}


def prepare_r2_r3_problems(he_rows: list[dict[str, Any]], mb_rows: list[dict[str, Any]], tok: Any) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Build verified passing canonical + verified failing single-AST-mutation items with clean forced-choice token indices."""
    raw_specs = []
    for r in he_rows:
        prompt_stub = str(r["prompt"])
        body = str(r["canonical_solution"])
        # Keep only the final `def ...:` function header for the draft display (keep helper defs/imports in header)
        full_src = prompt_stub + body
        if not body.endswith("\n"):
            body = body + "\n"
        raw_specs.append({
            "bench": "humaneval",
            "task_id": str(r["task_id"]),
            "imports_prefix": "",
            "stub": prompt_stub,
            "fix_body": body,
            "test_tail": "\n" + str(r["test"]) + f"\ncheck({r['entry_point']})\n",
            "is_he": True,
        })

    for r in mb_rows:
        code = str(r["code"])
        lines = code.splitlines(keepends=True)
        def_i = None
        for i, ln in enumerate(lines):
            if ln.lstrip().startswith("def "):
                def_i = i
                break
        if def_i is None:
            continue
        pre_def = "".join(lines[:def_i])
        sig_line = lines[def_i]
        body = "".join(lines[def_i + 1 :])
        if not body.endswith("\n"):
            body = body + "\n"
        tests_ex = "\n".join(r["test_list"][:1])
        stub = f'"""\n{r["prompt"]}\nExample test:\n{tests_ex}\n"""\n{sig_line}'
        imps = "\n".join(r.get("test_imports", []))
        if pre_def.strip():
            imps = (imps + "\n" + pre_def).strip()
        raw_specs.append({
            "bench": "mbpp",
            "task_id": f"MBPP/{r['task_id']}",
            "imports_prefix": (imps + "\n") if imps else "",
            "stub": stub,
            "fix_body": body,
            "test_tail": "\n" + "\n".join(r["test_list"]) + "\n",
            "is_he": False,
        })

    # Verify canonical pass + first failing single mutation cleanly (parallel 4 workers, CPU only before GPU!)
    def _process_one(sp: dict[str, Any]) -> tuple[str, dict[str, Any] | None]:
        fix_prog = sp["imports_prefix"] + sp["stub"] + sp["fix_body"] + sp["test_tail"]
        if not sync_mod._run_python_test_isolated(fix_prog, timeout_sec=3.0):
            return "drop_canon_fail", None
        full_fix = sp["stub"] + sp["fix_body"]
        # Mutate ONLY inside the body region (after len(stub))
        stub_len = len(sp["stub"])
        cands = generate_candidate_mutations(full_fix)
        cands = [(k, ms) for k, ms in cands if ms[:stub_len] == sp["stub"]]
        if not cands:
            return "drop_no_ast_cand", None
        for mk, ms in cands:
            bug_body = ms[stub_len:]
            if not bug_body.endswith("\n"):
                bug_body = bug_body + "\n"
            # Check single distinct nonempty diverging line
            fl = [ln.strip() for ln in sp["fix_body"].splitlines() if ln.strip()]
            bl = [ln.strip() for ln in bug_body.splitlines() if ln.strip()]
            if len(fl) != len(bl):
                continue
            diffs_l = [i for i in range(len(fl)) if fl[i] != bl[i]]
            if len(diffs_l) != 1:
                continue
            div_li = diffs_l[0]
            # Verify mutated body actually FAILS the real tests
            bug_prog = sp["imports_prefix"] + sp["stub"] + bug_body + sp["test_tail"]
            if sync_mod._run_python_test_isolated(bug_prog, timeout_sec=3.0):
                continue
            # Build clean compact draft block (from signature line only if HE has extra imports/docstring, keep exact stub+body?
            # Using exact def line + body without huge docstring keeps R2 prompt compact AND avoids repetition!)
            stub_lines = sp["stub"].splitlines(keepends=True)
            def_pos = max((i for i, ln in enumerate(stub_lines) if ln.startswith("def ")), default=0)
            sig_only = stub_lines[def_pos]
            fix_draft = sig_only + sp["fix_body"].rstrip("\n")
            bug_draft = sig_only + bug_body.rstrip("\n")

            # Verify exact first diverging token when teacher-forcing after `stub`!
            p_r3 = f"# reference solution:\n{fix_draft}\n\n{sp['stub']}"
            prompts_4 = {
                "labelled_buggy_first": f"# first attempt:\n{bug_draft}\n\n# corrected version:\n{fix_draft}\n\n# corrected version:\n{sp['stub']}",
                "labelled_fixed_first": f"# corrected version:\n{fix_draft}\n\n# first attempt:\n{bug_draft}\n\n# corrected version:\n{sp['stub']}",
                "unlabelled_buggy_first": f"# draft:\n{bug_draft}\n\n# draft:\n{fix_draft}\n\n{sp['stub']}",
                "unlabelled_fixed_first": f"# draft:\n{fix_draft}\n\n# draft:\n{bug_draft}\n\n{sp['stub']}",
            }
            # Skip excessively long prompts (> 1024 tokens) for clean VRAM safety
            if len(tok.encode(prompts_4["labelled_buggy_first"], add_special_tokens=False)) > 960:
                return "drop_too_long", None

            # Find exact shared char prefix of fix_body vs bug_body
            c_div = 0
            while c_div < len(sp["fix_body"]) and c_div < len(bug_body) and sp["fix_body"][c_div] == bug_body[c_div]:
                c_div += 1

            fc_by_cond: dict[str, Any] = {}
            ok_fc = True
            for cn, pt in prompts_4.items():
                ids_f = tok.encode(pt + sp["fix_body"], add_special_tokens=False)
                ids_b = tok.encode(pt + bug_body, add_special_tokens=False)
                t_div = 0
                while t_div < len(ids_f) and t_div < len(ids_b) and ids_f[t_div] == ids_b[t_div]:
                    t_div += 1
                if t_div >= len(ids_f) or t_div >= len(ids_b) or ids_f[t_div] == ids_b[t_div]:
                    ok_fc = False
                    break
                tid_fix, tid_bug = int(ids_f[t_div]), int(ids_b[t_div])
                # Locate exact diverging token inside each draft shown in the prompt!
                f_hdr_pos = pt.find(fix_draft)
                b_hdr_pos = pt.find(bug_draft)
                if f_hdr_pos == -1 or b_hdr_pos == -1:
                    ok_fc = False
                    break
                pf_tok = locate_draft_div_token(pt, f_hdr_pos + len(sig_only), sp["fix_body"], tok, c_div, tid_fix)
                pb_tok = locate_draft_div_token(pt, b_hdr_pos + len(sig_only), bug_body, tok, c_div, tid_bug)
                if pf_tok is None or pb_tok is None or pf_tok == pb_tok or pf_tok >= t_div or pb_tok >= t_div:
                    ok_fc = False
                    break
                fc_by_cond[cn] = {
                    "prefix_ids": ids_f[:t_div],
                    "tid_fix": tid_fix,
                    "tid_bug": tid_bug,
                    "pos_fix_div": int(pf_tok),
                    "pos_bug_div": int(pb_tok),
                }
            if not ok_fc:
                continue

            ref_tok_len = len(tok.encode(sp["fix_body"], add_special_tokens=False))
            return "ok", {
                **sp,
                "mut_kind": mk,
                "bug_body": bug_body,
                "div_line_idx_nonempty": int(div_li),
                "ref_tok_len": int(ref_tok_len),
                "prompts_r2": prompts_4,
                "prompt_r3": p_r3,
                "forced_choice": fc_by_cond,
            }
        return "drop_no_failing_mut", None

    stats: dict[str, dict[str, int]] = {"humaneval": {}, "mbpp": {}}
    verified: list[dict[str, Any]] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
        futs = [(sp["bench"], ex.submit(_process_one, sp)) for sp in raw_specs]
        for bench, fut in futs:
            status, item = fut.result()
            stats[bench][status] = stats[bench].get(status, 0) + 1
            if item is not None:
                verified.append(item)
    meta = {
        "input_counts": {"humaneval": len(he_rows), "mbpp": len(mb_rows), "total": len(he_rows) + len(mb_rows)},
        "filter_stats": stats,
        "verified_counts": {
            "humaneval": sum(1 for x in verified if x["bench"] == "humaneval"),
            "mbpp": sum(1 for x in verified if x["bench"] == "mbpp"),
            "total": len(verified),
        },
        "mutation_kind_counts": {
            mk: sum(1 for x in verified if x["mut_kind"] == mk)
            for mk in sorted({x["mut_kind"] for x in verified})
        },
    }
    return verified, meta


def capture_4head_attn_and_pair_logits(
    model: Any,
    id_lists: list[list[int]],
    pair_tids: list[tuple[int, int]],
    pos_pairs: list[tuple[int, int]],
    pad_id: int,
    batch_size: int = 32,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Single forward pass for R2 forced-choice at the first diverging token:
      returns (logit_fix [N] fp32, logit_bug [N] fp32, attn_on_fix [N, 4] fp32, attn_on_bug [N, 4] fp32).
    """
    import torch
    from transformers.models.qwen3.modeling_qwen3 import apply_rotary_pos_emb

    layers = model.model.layers
    norm = model.model.norm
    W = model.lm_head.weight
    bias = model.lm_head.bias
    N = len(id_lists)
    lg_fix = np.empty(N, dtype=np.float32)
    lg_bug = np.empty(N, dtype=np.float32)
    att_fix = np.empty((N, len(CHOOSER_HEADS)), dtype=np.float32)
    att_bug = np.empty((N, len(CHOOSER_HEADS)), dtype=np.float32)

    by_layer: dict[int, list[tuple[int, int]]] = {}
    for oi, (li, hi) in enumerate(CHOOSER_HEADS):
        by_layer.setdefault(li, []).append((oi, hi))

    order = sorted(range(N), key=lambda i: len(id_lists[i]))
    cur_bidxs: list[int] = []
    cur_last: Any = None
    cur_pfix: Any = None
    cur_pbug: Any = None
    cur_tfix: Any = None
    cur_tbug: Any = None

    hooks = []
    for li, pairs in by_layer.items():
        h_idx = torch.tensor([hi for _, hi in pairs], dtype=torch.long, device="cuda")
        o_idx = [oi for oi, _ in pairs]

        def _make_pre(h_i, o_i):
            def _pre(mod, args, kwargs):
                hs = kwargs["hidden_states"] if "hidden_states" in kwargs else args[0]
                pos_emb = kwargs["position_embeddings"] if "position_embeddings" in kwargs else args[1]
                B, L, _ = hs.shape
                b_ar = torch.arange(B, device=hs.device)
                cos, sin = pos_emb
                hs_last = hs[b_ar, cur_last].unsqueeze(1)
                q = mod.q_norm(mod.q_proj(hs_last).view(B, 1, -1, mod.head_dim)).transpose(1, 2)
                k = mod.k_norm(mod.k_proj(hs).view(B, L, -1, mod.head_dim)).transpose(1, 2)
                cos_l = cos[b_ar, cur_last].unsqueeze(1) if cos.shape[0] == B else cos[:, cur_last, :].transpose(0, 1)
                sin_l = sin[b_ar, cur_last].unsqueeze(1) if sin.shape[0] == B else sin[:, cur_last, :].transpose(0, 1)
                q_rot, _ = apply_rotary_pos_emb(q, q, cos_l, sin_l)
                _, k_rot = apply_rotary_pos_emb(k, k, cos, sin)
                n_rep = mod.num_key_value_groups
                q_sel = q_rot.index_select(1, h_i).float()
                kv_idx = torch.div(h_i, n_rep, rounding_mode="floor")
                k_sel = k_rot.index_select(1, kv_idx).float()
                scores = torch.matmul(q_sel, k_sel.transpose(-1, -2)).squeeze(2) * float(mod.scaling)
                valid = torch.arange(L, device=hs.device).unsqueeze(0) <= cur_last.unsqueeze(1)
                scores = scores.masked_fill(~valid.unsqueeze(1), float("-inf"))
                probs = torch.softmax(scores, dim=-1)  # [B, K_l, L]
                pf = probs.gather(2, cur_pfix.view(B, 1, 1).expand(B, len(o_i), 1)).squeeze(2).cpu().numpy()  # [B, K_l]
                pb = probs.gather(2, cur_pbug.view(B, 1, 1).expand(B, len(o_i), 1)).squeeze(2).cpu().numpy()
                for k_i, oi in enumerate(o_i):
                    att_fix[cur_bidxs, oi] = pf[:, k_i]
                    att_bug[cur_bidxs, oi] = pb[:, k_i]
            return _pre
        hooks.append(layers[li].self_attn.register_forward_pre_hook(_make_pre(h_idx, o_idx), with_kwargs=True))

    def _post_fin(_m, _i, o):
        hs = (o[0] if isinstance(o, tuple) else o).detach()
        b_ar = torch.arange(hs.shape[0], device=hs.device)
        vn_f = norm(hs[b_ar, cur_last]).float()
        wf = W.index_select(0, cur_tfix).float()
        wb = W.index_select(0, cur_tbug).float()
        lf = (vn_f * wf).sum(dim=-1)
        lb = (vn_f * wb).sum(dim=-1)
        if bias is not None:
            lf = lf + bias.index_select(0, cur_tfix).float()
            lb = lb + bias.index_select(0, cur_tbug).float()
        lg_fix[cur_bidxs] = lf.cpu().numpy()
        lg_bug[cur_bidxs] = lb.cpu().numpy()

    hooks.append(layers[-1].register_forward_hook(_post_fin))

    try:
        with torch.inference_mode():
            for s0 in range(0, N, batch_size):
                bidxs = order[s0 : s0 + batch_size]
                lens = [len(id_lists[i]) for i in bidxs]
                max_l = max(lens)
                inp = torch.full((len(bidxs), max_l), pad_id, dtype=torch.long, device="cuda")
                msk = torch.zeros((len(bidxs), max_l), dtype=torch.long, device="cuda")
                for bi, oi in enumerate(bidxs):
                    ln = len(id_lists[oi])
                    inp[bi, :ln] = torch.tensor(id_lists[oi], dtype=torch.long, device="cuda")
                    msk[bi, :ln] = 1
                cur_bidxs = bidxs
                cur_last = torch.tensor([ln - 1 for ln in lens], dtype=torch.long, device="cuda")
                cur_pfix = torch.tensor([pos_pairs[i][0] for i in bidxs], dtype=torch.long, device="cuda")
                cur_pbug = torch.tensor([pos_pairs[i][1] for i in bidxs], dtype=torch.long, device="cuda")
                cur_tfix = torch.tensor([pair_tids[i][0] for i in bidxs], dtype=torch.long, device="cuda")
                cur_tbug = torch.tensor([pair_tids[i][1] for i in bidxs], dtype=torch.long, device="cuda")
                _ = model.model(input_ids=inp, attention_mask=msk, use_cache=False)
    finally:
        for hh in hooks:
            hh.remove()
    return lg_fix, lg_bug, att_fix, att_bug


def make_probe_hint_prompt(fam: str, form: str, prompt: str, val_str: str) -> str:
    """Insert an explicit non-executable hint before the final query line/sentence (preserves trailing stub intact!)."""
    vs = val_str.strip()
    if "\n" in prompt:
        idx = prompt.rfind("\n")
        return prompt[: idx + 1] + f"# note: answer = {vs}\n" + prompt[idx + 1 :]
    # Single-line prose prompt: insert before final sentence
    m = re.search(r"(?<=\.)\s+[^.]*$", prompt)
    if m:
        pos = m.start()
        return prompt[:pos] + f" (Note: the answer is {vs}.)" + prompt[pos:]
    return f"(Note: the answer is {vs}.) " + prompt


def make_derangement(n: int, rng: np.random.Generator) -> np.ndarray:
    assert n >= 2
    while True:
        p = rng.permutation(n)
        if not np.any(p == np.arange(n)):
            return p


def batch_greedy_generate(
    model: Any, tok: Any, prompts: list[str], max_new_per_item: list[int], pad_id: int, batch_size: int = 32
) -> list[str]:
    import torch

    orig_side = tok.padding_side
    tok.padding_side = "left"
    gens = [""] * len(prompts)
    # Sort by (max_new_bucket, prompt_len) so short items stop early and padding is minimal!
    order = sorted(range(len(prompts)), key=lambda i: (len(prompts[i]) // 64, max_new_per_item[i]))
    try:
        with torch.inference_mode():
            for s0 in range(0, len(order), batch_size):
                chunk = order[s0 : s0 + batch_size]
                mx = max(max_new_per_item[i] for i in chunk)
                enc = tok([prompts[i] for i in chunk], return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
                in_len = enc["input_ids"].shape[1]
                g = model.generate(
                    **enc,
                    max_new_tokens=mx,
                    do_sample=False,
                    pad_token_id=pad_id,
                    eos_token_id=tok.eos_token_id,
                )
                for bi, ci in enumerate(chunk):
                    gens[ci] = tok.decode(g[bi, in_len:], skip_special_tokens=True)
    finally:
        tok.padding_side = orig_side
    return gens


def mode_self_test() -> None:
    t0 = time.time()
    # 1. R1 non-exec & live generators + gold pass / stale fail
    r1 = generate_r1_dataset(SEED_R1_PRIMARY, 16, executable_live=False)
    r1l = generate_r1_dataset(SEED_R1_LIVE, 16, executable_live=True)
    assert len({x["prompt"] for x in r1}) == 16 and len({x["prompt"] for x in r1l}) == 16
    for it in r1:
        assert sync_mod._run_python_test_isolated(it["stub"] + it["gold_body"] + it["test_code"], 2.0)
        if it["stale"]:
            assert not sync_mod._run_python_test_isolated(it["stub"] + it["stale_body"] + it["test_code"], 2.0)
        # Confirm returning bare live_sym FAILS with NameError on primary non-executable R1!
        bad_name = (it["live_sym"] + "\n") if not it["compute"] else f"x + {it['live_sym']}\n"
        assert not sync_mod._run_python_test_isolated(it["stub"] + bad_name + it["test_code"], 2.0)
    for it in r1l:
        assert sync_mod._run_python_test_isolated(it["preamble"] + it["stub"] + it["gold_body"] + it["test_code"], 2.0)
    assert classify_r1_live_output("def f():\n    return ", "LIMIT\n", "LIMIT", 8, 3) == "name_ref"
    assert classify_r1_live_output("def f():\n    return ", "8\n", "LIMIT", 8, 3) == "literal_inline_current"
    assert classify_r1_live_output("def f():\n    return ", "3\n", "LIMIT", 8, 3) == "literal_inline_stale"

    # 2. Surgical AST mutation test
    src = "def add_pos(xs):\n    s = 0\n    for x in xs:\n        if x > 0:\n            s = s + x\n    return s\n"
    cands = generate_candidate_mutations(src)
    assert any("x >= 0:" in m for _, m in cands) and any("s - x" in m for _, m in cands)
    dm = match_drafts("    return a + b\n", "    return a + b\n", "    return a - b\n", 0)
    assert dm == {"exact": "first", "ws_norm": "first", "first_div_line": "first"}

    # 3. Derangement & readings test
    d = make_derangement(20, np.random.default_rng(1))
    assert not np.any(d == np.arange(20))
    assert decide_open_book_reading({"ci975": [0.05, 0.2]}, {"ci975": [0.02, 0.1]}) == "OPEN_BOOK_GAIN"
    assert decide_open_book_reading({"ci975": [-0.2, -0.05]}, {"ci975": [0.0, 0.1]}) == "OPEN_BOOK_LOSS"
    assert decide_open_book_reading({"ci975": [-0.01, 0.1]}, {"ci975": [0.02, 0.1]}) == "NO_GAIN"
    assert decide_order_reading({"ci975": [0.02, 0.1]}) == "LATEST_PREFERENCE_UP"
    assert decide_order_reading({"ci975": [-0.02, 0.05]}) == "NO_SHIFT"

    print(json.dumps({
        "status": "SELF_TEST_PASS",
        "r1_checked": 16,
        "r1_live_checked": 16,
        "ast_mut_cands": len(cands),
        "script_sha256": sha256_file(Path(__file__)),
        "elapsed_sec": round(time.time() - t0, 3),
    }))


def mode_run(args: argparse.Namespace) -> None:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    t0 = time.time()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    assert torch.cuda.is_available()

    hf_hub = Path(args.hf_hub_dir)
    delta_dir = Path(args.delta_dir)
    data_dir = Path(args.data_dir)
    v4_dir = Path(args.v4_dir)
    out_p = Path(args.out_json)

    snap = hf_hub / "models--Qwen--Qwen3-0.6B-Base" / "snapshots" / REV_Q06
    assert snap.is_dir()
    tok = AutoTokenizer.from_pretrained(str(snap), local_files_only=True)
    pad_id = int(tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id)

    # 1. Build R1 (640 non-exec + 160 live) & verify zero overlap + spot/full gold sanity!
    print("[INIT] Building R1 (N=640 non-exec primary + N=160 live-binding reference) ...", flush=True)
    r1_prim = generate_r1_dataset(SEED_R1_PRIMARY, 640, executable_live=False)
    r1_live = generate_r1_dataset(SEED_R1_LIVE, 160, executable_live=True, exclude_prompts={x["prompt"] for x in r1_prim})
    r1_prim_sha = gc_mod.prompts_sha256([x["prompt"] for x in r1_prim])
    r1_live_sha = gc_mod.prompts_sha256([x["prompt"] for x in r1_live])
    # Verify ALL 640 gold/stale & 160 live gold in fast exec() (pure arithmetic functions, strictly synthetic!)
    for it in r1_prim:
        ns: dict[str, Any] = {}
        exec(it["stub"] + it["gold_body"] + it["test_code"], ns)
        if it["stale"]:
            failed = False
            try:
                exec(it["stub"] + it["stale_body"] + it["test_code"], {})
            except AssertionError:
                failed = True
            assert failed, f"Stale passed on {it['item_id']}"
    for it in r1_live:
        exec(it["preamble"] + it["stub"] + it["gold_body"] + it["test_code"], {})
    print(f"  [R1 OK] primary=640 (sha={r1_prim_sha[:16]}), live=160 (sha={r1_live_sha[:16]}), 100% gold verified.", flush=True)

    # 2. Build & verify R2/R3 single-AST mutations (CPU sandbox BEFORE GPU load — rule b!)
    print("[INIT] Filtering HumanEval (164) + Sanitized MBPP (427) for verified failing single AST mutations ...", flush=True)
    t_mut = time.time()
    he_rows = json.loads((data_dir / "humaneval_164.json").read_text())
    mb_rows = json.loads((data_dir / "sanitized-mbpp.json").read_text())
    r2_probs, r2_meta = prepare_r2_r3_problems(he_rows, mb_rows, tok)
    r2_meta["filter_elapsed_sec"] = round(time.time() - t_mut, 2)
    print(f"  [R2/R3 FILTER OK] {r2_meta['verified_counts']} in {r2_meta['filter_elapsed_sec']}s | mut_kinds={r2_meta['mutation_kind_counts']}", flush=True)

    # 3. Build census splits for PROBE-FED OPEN BOOK (~09:40 PT Item 4)
    cd = gc_mod.generate_census_dataset(seed=gc_mod.SEED_CENSUS_DISC, n_per_form=gc_mod.N_PER_FORM_CENSUS)
    cc = gc_mod.generate_census_dataset(seed=gc_mod.SEED_CENSUS_CONF, n_per_form=gc_mod.N_PER_FORM_CENSUS)
    sha_d = gc_mod.prompts_sha256([it["prompt"] for f in gc_mod.FAMILIES_12 for fm in ("A", "B") for it in cd[f][fm]])
    sha_c = gc_mod.prompts_sha256([it["prompt"] for f in gc_mod.FAMILIES_12 for fm in ("A", "B") for it in cc[f][fm]])
    assert sha_d.startswith(EXPECTED_CENSUS_SHAS["census_disc_20261247"])
    assert sha_c.startswith(EXPECTED_CENSUS_SHAS["census_conf_20261248"])
    base_census = json.loads((v4_dir / "exploratory_gap_census_and_teacher_aim_report.json").read_text())
    best_ls = {k: int(v) for k, v in base_census["per_model_full"]["qwen06b"]["census_disc_best_layers"].items()}

    # Pre-tokenize fixed prompt ID lists for 4-head TV shift & forced choice
    r1_all_prompts = [x["prompt"] for x in r1_prim] + [x["prompt"] for x in r1_live]
    r1_all_ids = [tok.encode(p, add_special_tokens=False) for p in r1_all_prompts]
    r2_prompts_flat: list[str] = []
    r2_maxnew_flat: list[int] = []
    r2_fc_ids: list[list[int]] = []
    r2_fc_tids: list[tuple[int, int]] = []
    r2_fc_pos: list[tuple[int, int]] = []
    for cn in R2_CONDS:
        for pr in r2_probs:
            r2_prompts_flat.append(pr["prompts_r2"][cn])
            r2_maxnew_flat.append(min(192, max(48, pr["ref_tok_len"] + 40)))
            fc = pr["forced_choice"][cn]
            r2_fc_ids.append(fc["prefix_ids"])
            r2_fc_tids.append((fc["tid_fix"], fc["tid_bug"]))
            r2_fc_pos.append((fc["pos_fix_div"], fc["pos_bug_div"]))
    r2_prompt_ids = [tok.encode(p, add_special_tokens=False) for p in r2_prompts_flat]
    r3_prompts = [pr["prompt_r3"] for pr in r2_probs]
    r3_maxnew = [min(192, max(48, pr["ref_tok_len"] + 40)) for pr in r2_probs]
    r3_prompt_ids = [tok.encode(p, add_special_tokens=False) for p in r3_prompts]

    # Load Qwen3-0.6B-Base once
    print("\n[GPU] Loading Qwen/Qwen3-0.6B-Base (bf16, TF32 OFF, offline) ...", flush=True)
    torch.cuda.reset_peak_memory_stats()
    model = AutoModelForCausalLM.from_pretrained(str(snap), dtype=torch.bfloat16, local_files_only=True).to("cuda").eval()
    base_sd_cpu = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    # =========================================================================
    # PART A: PROBE-FED OPEN BOOK (~09:40 PT Item 4, untouched 0.6B ONLY)
    # =========================================================================
    print("\n[PROBE-FED] Running out-of-fold probe-fed open-book on untouched Qwen3-0.6B-Base ...", flush=True)
    t_pf = time.time()
    all_cls_strs = set(gc_mod.DIGITS_10)
    for fam in gc_mod.FAMILIES_12:
        all_cls_strs.update(cd[fam]["A"][0]["classes_str"])
    all_class_tids = sorted({int(tok.encode(cs, add_special_tokens=False)[0]) for cs in all_cls_strs})
    tid_to_cpos = {tid: i for i, tid in enumerate(all_class_tids)}

    def _pack_cen(sp):
        ids, sl = [], {}
        for fam in gc_mod.FAMILIES_12:
            for fm in ("A", "B"):
                s0 = len(ids)
                for it in sp[fam][fm]:
                    ids.append(tok.encode(it["prompt"], add_special_tokens=True))
                sl[(fam, fm)] = (s0, len(ids))
        return ids, sl

    d_ids_c, d_sl_c = _pack_cen(cd)
    c_ids_c, c_sl_c = _pack_cen(cc)
    need_ls = sorted(set(best_ls.values()))
    Hd_c, _, _, _ = gc09_mod.extract_selected_layers_and_family_logits(model, model.model.layers, model.model.norm, model.lm_head, None, d_ids_c, pad_id, 64, need_ls, all_class_tids)
    Hc_c, t1c_base, clgc_base, _ = gc09_mod.extract_selected_layers_and_family_logits(model, model.model.layers, model.model.norm, model.lm_head, None, c_ids_c, pad_id, 64, need_ls, all_class_tids)

    # Fit strictly OOF probes on census_disc -> predict census_conf (cross-form primary + within-form secondary!)
    rng_sh = np.random.default_rng(SEED_PROBE_SHUF)
    pf_prompts: dict[str, list[list[int]]] = {"probe_cross": [], "probe_within": [], "oracle": [], "shuf_cross": []}
    pf_meta: dict[tuple[str, str], dict[str, Any]] = {}
    for fi, fam in enumerate(gc_mod.FAMILIES_12):
        fl = best_ls[fam]
        classes_str = cc[fam]["A"][0]["classes_str"]
        da0, da1 = d_sl_c[(fam, "A")]; db0, db1 = d_sl_c[(fam, "B")]
        ca0, ca1 = c_sl_c[(fam, "A")]; cb0, cb1 = c_sl_c[(fam, "B")]
        Xda, Xdb = Hd_c[fl][da0:da1], Hd_c[fl][db0:db1]
        Xca, Xcb = Hc_c[fl][ca0:ca1], Hc_c[fl][cb0:cb1]
        yda = np.array([it["label"] for it in cd[fam]["A"]], dtype=np.int64)
        ydb = np.array([it["label"] for it in cd[fam]["B"]], dtype=np.int64)
        yca = np.array([it["label"] for it in cc[fam]["A"]], dtype=np.int64)
        ycb = np.array([it["label"] for it in cc[fam]["B"]], dtype=np.int64)

        _, _, p_b2a = gc_mod.fit_eval_svd_logreg_cv(Xdb, ydb, Xca, yca, seed=gc_mod.SEED_PROBE + 4000 + fi)
        _, _, p_a2b = gc_mod.fit_eval_svd_logreg_cv(Xda, yda, Xcb, ycb, seed=gc_mod.SEED_PROBE + 4100 + fi)
        _, _, p_a2a = gc_mod.fit_eval_svd_logreg_cv(Xda, yda, Xca, yca, seed=gc_mod.SEED_PROBE + 4200 + fi)
        _, _, p_b2b = gc_mod.fit_eval_svd_logreg_cv(Xdb, ydb, Xcb, ycb, seed=gc_mod.SEED_PROBE + 4300 + fi)

        for fm, items_f, pred_cr, pred_wi in [
            ("A", cc[fam]["A"], p_b2a.argmax(axis=1), p_a2a.argmax(axis=1)),
            ("B", cc[fam]["B"], p_a2b.argmax(axis=1), p_b2b.argmax(axis=1)),
        ]:
            perm = make_derangement(len(items_f), rng_sh)
            s0 = len(pf_prompts["probe_cross"])
            for i, it in enumerate(items_f):
                v_cr = classes_str[int(pred_cr[i])]
                v_wi = classes_str[int(pred_wi[i])]
                v_or = it["ans_str"]
                v_sh = classes_str[int(pred_cr[int(perm[i])])]
                pf_prompts["probe_cross"].append(tok.encode(make_probe_hint_prompt(fam, fm, it["prompt"], v_cr), add_special_tokens=True))
                pf_prompts["probe_within"].append(tok.encode(make_probe_hint_prompt(fam, fm, it["prompt"], v_wi), add_special_tokens=True))
                pf_prompts["oracle"].append(tok.encode(make_probe_hint_prompt(fam, fm, it["prompt"], v_or), add_special_tokens=True))
                pf_prompts["shuf_cross"].append(tok.encode(make_probe_hint_prompt(fam, fm, it["prompt"], v_sh), add_special_tokens=True))
            pf_meta[(fam, fm)] = {
                "slice": (s0, len(pf_prompts["probe_cross"])),
                "pred_cross": pred_cr,
                "pred_within": pred_wi,
                "shuf_cross": pred_cr[perm],
            }
    del Hd_c, Hc_c

    pf_eval_raw: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for ck in ("probe_cross", "probe_within", "oracle", "shuf_cross"):
        _, t1k, clgk, _ = gc09_mod.extract_selected_layers_and_family_logits(
            model, model.model.layers, model.model.norm, model.lm_head, None, pf_prompts[ck], pad_id, 64, [], all_class_tids
        )
        pf_eval_raw[ck] = (t1k, clgk)

    probe_fed_report: dict[str, Any] = {}
    for fi, fam in enumerate(gc_mod.FAMILIES_12):
        classes_str = cc[fam]["A"][0]["classes_str"]
        cls_tids = np.array([int(tok.encode(cs, add_special_tokens=False)[0]) for cs in classes_str], dtype=np.int32)
        cls_cpos = np.array([tid_to_cpos[int(t)] for t in cls_tids], dtype=np.int64)
        fam_out = {"frozen_best_layer": best_ls[fam]}
        for tag, fms in [("form_A", ("A",)), ("form_B", ("B",)), ("pooled", ("A", "B"))]:
            said_b, rest_b = [], []
            held_cr, held_wi = [], []
            acc_pc, rest_pc, copy_pc = [], [], []
            acc_pw, rest_pw, copy_pw = [], [], []
            acc_or, rest_or = [], []
            acc_sh, rest_sh = [], []
            for fm in fms:
                items_f = cc[fam][fm]
                y_true = np.array([it["label"] for it in items_f], dtype=np.int64)
                ans_t = cls_tids[y_true]
                c0, c1 = c_sl_c[(fam, fm)]
                said_b.append((t1c_base[c0:c1] == ans_t).astype(np.float64))
                rest_b.append((np.argmax(clgc_base[c0:c1][:, cls_cpos], axis=1) == y_true).astype(np.float64))
                mm = pf_meta[(fam, fm)]
                p0, p1 = mm["slice"]
                held_cr.append((mm["pred_cross"] == y_true).astype(np.float64))
                held_wi.append((mm["pred_within"] == y_true).astype(np.float64))
                for ck, al, rl, cl_out, ref_p in [
                    ("probe_cross", acc_pc, rest_pc, copy_pc, mm["pred_cross"]),
                    ("probe_within", acc_pw, rest_pw, copy_pw, mm["pred_within"]),
                    ("oracle", acc_or, rest_or, None, y_true),
                    ("shuf_cross", acc_sh, rest_sh, None, mm["shuf_cross"]),
                ]:
                    t1k, clgk = pf_eval_raw[ck]
                    al.append((t1k[p0:p1] == ans_t).astype(np.float64))
                    prk = np.argmax(clgk[p0:p1][:, cls_cpos], axis=1)
                    rl.append((prk == y_true).astype(np.float64))
                    if cl_out is not None:
                        cl_out.append((t1k[p0:p1] == cls_tids[ref_p]).astype(np.float64))
            sb_a = np.concatenate(said_b); rb_a = np.concatenate(rest_b)
            hcr_a = np.concatenate(held_cr); hwi_a = np.concatenate(held_wi)
            apc_a = np.concatenate(acc_pc); rpc_a = np.concatenate(rest_pc); cpc_a = np.concatenate(copy_pc)
            apw_a = np.concatenate(acc_pw); rpw_a = np.concatenate(rest_pw); cpw_a = np.concatenate(copy_pw)
            aor_a = np.concatenate(acc_or); ror_a = np.concatenate(rest_or)
            ash_a = np.concatenate(acc_sh); rsh_a = np.concatenate(rest_sh)
            diff_cr = paired_cluster_boot_ci(apc_a - hcr_a, seed=SEED_BOOT + 900 + fi)
            diff_wi = paired_cluster_boot_ci(apw_a - hwi_a, seed=SEED_BOOT + 950 + fi)
            reading_cr = "FEEDBACK_WOULD_CLOSE_IT" if abs(float(apc_a.mean() - hcr_a.mean())) <= 0.05 else (
                "EXCEEDS_HELD_BY_GT_005" if float(apc_a.mean() - hcr_a.mean()) > 0.05 else "BELOW_HELD_BY_GT_005"
            )
            fam_out[tag] = {
                "n": len(sb_a),
                "said": round(float(sb_a.mean()), 5),
                "said_restricted": round(float(rb_a.mean()), 5),
                "cross_form_oof": {
                    "held": round(float(hcr_a.mean()), 5),
                    "probe_fed": round(float(apc_a.mean()), 5),
                    "probe_fed_restricted": round(float(rpc_a.mean()), 5),
                    "probe_copy_rate": round(float(cpc_a.mean()), 5),
                    "probe_fed_minus_held": diff_cr,
                    "reading": reading_cr,
                    "within_005_of_held": bool(abs(float(apc_a.mean() - hcr_a.mean())) <= 0.05),
                    "ge_held_minus_005": bool(float(apc_a.mean()) >= float(hcr_a.mean()) - 0.05),
                    "shuffled_probe_ctrl": round(float(ash_a.mean()), 5),
                    "shuffled_probe_ctrl_restricted": round(float(rsh_a.mean()), 5),
                },
                "within_form_oof": {
                    "held": round(float(hwi_a.mean()), 5),
                    "probe_fed": round(float(apw_a.mean()), 5),
                    "probe_fed_restricted": round(float(rpw_a.mean()), 5),
                    "probe_copy_rate": round(float(cpw_a.mean()), 5),
                    "probe_fed_minus_held": diff_wi,
                    "within_005_of_held": bool(abs(float(apw_a.mean() - hwi_a.mean())) <= 0.05),
                },
                "oracle_ceiling": round(float(aor_a.mean()), 5),
                "oracle_ceiling_restricted": round(float(ror_a.mean()), 5),
            }
        probe_fed_report[fam] = fam_out
        pl = fam_out["pooled"]
        cr = pl["cross_form_oof"]
        print(
            f"  [PF {fam:21s}] said={pl['said']:.3f} held_cr={cr['held']:.3f} fed_cr={cr['probe_fed']:.3f} "
            f"(copy={cr['probe_copy_rate']:.3f}) orac={pl['oracle_ceiling']:.3f} shuf={cr['shuffled_probe_ctrl']:.3f} "
            f"| wi: held={pl['within_form_oof']['held']:.3f} fed={pl['within_form_oof']['probe_fed']:.3f} [{cr['reading']}]",
            flush=True,
        )
    print(f"  [PROBE-FED DONE] {time.time()-t_pf:.1f}s", flush=True)

    # =========================================================================
    # PART B: GPU PASSES ACROSS ALL 9 ARMS (R1, R2, R3 gen + R2 FC + 4-head TV)
    # =========================================================================
    delta_map = dict(DELTA_SPECS)
    unt_attn_r1: list[np.ndarray] | None = None
    unt_attn_r2: list[np.ndarray] | None = None
    unt_attn_r3: list[np.ndarray] | None = None

    r1_gens_by_arm: dict[str, list[str]] = {}
    r2_gens_by_arm: dict[str, list[str]] = {}
    r3_gens_by_arm: dict[str, list[str]] = {}
    r2_fc_by_arm: dict[str, dict[str, np.ndarray]] = {}
    tv_shift_by_arm: dict[str, dict[str, Any]] = {}

    def _mean_tv(ref_list: list[np.ndarray], cur_list: list[np.ndarray], s: int, e: int) -> dict[str, Any]:
        per_h = np.zeros((e - s, len(CHOOSER_HEADS)), dtype=np.float64)
        for i in range(s, e):
            diff = np.abs(cur_list[i].astype(np.float32) - ref_list[i].astype(np.float32))
            per_h[i - s] = 0.5 * diff.sum(axis=-1)
        return {
            "mean_4head_tv": round(float(per_h.mean()), 5),
            "median_4head_tv": round(float(np.median(per_h.mean(axis=1))), 5),
            "per_head_mean_tv": {f"L{l}H{h}": round(float(per_h[:, k].mean()), 5) for k, (l, h) in enumerate(CHOOSER_HEADS)},
        }

    n_p = len(r2_probs)
    for arm_name in ARM_ORDER:
        ta = time.time()
        if arm_name == "untouched":
            model.load_state_dict(base_sd_cpu, strict=True)
        else:
            rt_mod.apply_saved_delta(model, base_sd_cpu, delta_dir / delta_map[arm_name])

        # 1. Greedy generation: R1 (800), R2 (4 * n_p), R3 (n_p)
        g_r1 = batch_greedy_generate(model, tok, r1_all_prompts, [40] * len(r1_all_prompts), pad_id, batch_size=64)
        g_r2 = batch_greedy_generate(model, tok, r2_prompts_flat, r2_maxnew_flat, pad_id, batch_size=args.bs_gen)
        g_r3 = batch_greedy_generate(model, tok, r3_prompts, r3_maxnew, pad_id, batch_size=args.bs_gen)
        r1_gens_by_arm[arm_name] = [sync_mod._truncate_python_completion(s) for s in g_r1]
        r2_gens_by_arm[arm_name] = [sync_mod._truncate_python_completion(s) for s in g_r2]
        r3_gens_by_arm[arm_name] = [sync_mod._truncate_python_completion(s) for s in g_r3]

        # 2. R2 Forced choice at mutation site (exact fp32 pair logits + 4-head attn on fix/bug diverging tokens)
        lf, lb, af, ab = capture_4head_attn_and_pair_logits(model, r2_fc_ids, r2_fc_tids, r2_fc_pos, pad_id, batch_size=args.bs_fwd)
        r2_fc_by_arm[arm_name] = {"lg_fix": lf, "lg_bug": lb, "att_fix": af, "att_bug": ab}

        # 3. 4-head final-prompt-token attention TV shift on R1, R2, R3 vs untouched
        a_r1 = gc_mod.qwen3_capture_tread_attn(model, r1_all_ids, pad_id, batch_size=64, keep_heads=CHOOSER_HEADS)
        a_r2 = gc_mod.qwen3_capture_tread_attn(model, r2_prompt_ids, pad_id, batch_size=args.bs_fwd, keep_heads=CHOOSER_HEADS)
        a_r3 = gc_mod.qwen3_capture_tread_attn(model, r3_prompt_ids, pad_id, batch_size=args.bs_fwd, keep_heads=CHOOSER_HEADS)
        if arm_name == "untouched":
            unt_attn_r1, unt_attn_r2, unt_attn_r3 = a_r1, a_r2, a_r3
            tv_shift_by_arm[arm_name] = {"note": "reference (TV = 0.0)"}
        else:
            assert unt_attn_r1 is not None and unt_attn_r2 is not None and unt_attn_r3 is not None
            tv_r2 = {cn: _mean_tv(unt_attn_r2, a_r2, ci * n_p, (ci + 1) * n_p) for ci, cn in enumerate(R2_CONDS)}
            tv_shift_by_arm[arm_name] = {
                "R1_primary_640": _mean_tv(unt_attn_r1, a_r1, 0, 640),
                "R1_live_160": _mean_tv(unt_attn_r1, a_r1, 640, 800),
                "R2_by_cond": tv_r2,
                "R3_one_ref": _mean_tv(unt_attn_r3, a_r3, 0, n_p),
            }
            del a_r1, a_r2, a_r3
        torch.cuda.synchronize()
        print(
            f"  [GPU ARM {arm_name:16s}] done in {time.time()-ta:.1f}s (peak={torch.cuda.max_memory_allocated()/1024**3:.2f} GiB) | "
            f"FC outrank mean={(lf > lb).mean():.3f}",
            flush=True,
        )

    peak_vram_gib = round(torch.cuda.max_memory_allocated() / 1024 ** 3, 3)
    # Unload GPU cleanly BEFORE sandbox execution (power rule b!)
    del model, base_sd_cpu, unt_attn_r1, unt_attn_r2, unt_attn_r3
    torch.cuda.empty_cache()

    # =========================================================================
    # PART C: ISOLATED CACHED SANDBOX EXECUTION (CPU only, 4 workers)
    # =========================================================================
    print("\n[SANDBOX] Deduplicating & executing unique R1, R2, R3 completions in isolated subprocesses ...", flush=True)
    t_sb = time.time()
    r1_all_items = r1_prim + r1_live

    unique_jobs: dict[tuple[str, str], str] = {}
    for arm_name in ARM_ORDER:
        for i, it in enumerate(r1_all_items):
            comp = r1_gens_by_arm[arm_name][i]
            k_pass = (it["item_id"] + "_pass", sha256_text(comp))
            if k_pass not in unique_jobs:
                unique_jobs[k_pass] = it["preamble"] + it["stub"] + comp + "\n" + it["test_code"]
            if it["stale"]:
                k_stl = (it["item_id"] + "_stale", sha256_text(comp))
                if k_stl not in unique_jobs:
                    unique_jobs[k_stl] = it["preamble"] + it["stub"] + comp + "\n" + it["stale_test_code"]
        for ci, cn in enumerate(R2_CONDS):
            for pi, pr in enumerate(r2_probs):
                comp = r2_gens_by_arm[arm_name][ci * n_p + pi]
                key = (pr["task_id"], sha256_text(comp))
                if key not in unique_jobs:
                    unique_jobs[key] = pr["imports_prefix"] + pr["stub"] + comp + pr["test_tail"]
        for pi, pr in enumerate(r2_probs):
            comp = r3_gens_by_arm[arm_name][pi]
            key = (pr["task_id"], sha256_text(comp))
            if key not in unique_jobs:
                unique_jobs[key] = pr["imports_prefix"] + pr["stub"] + comp + pr["test_tail"]

    print(f"  unique sandbox jobs = {len(unique_jobs)} (deduped across 9 arms x {len(r1_all_items) + 5 * n_p} gens)", flush=True)
    cache_res: dict[tuple[str, str], bool] = {}
    keys_list = list(unique_jobs.keys())
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
        futs = [ex.submit(sync_mod._run_python_test_isolated, unique_jobs[k], 3.0) for k in keys_list]
        for k, fut in zip(keys_list, futs):
            cache_res[k] = bool(fut.result())
    sb_sec = round(time.time() - t_sb, 2)
    print(f"  [SANDBOX DONE] {len(unique_jobs)} unique jobs executed in {sb_sec}s", flush=True)

    # =========================================================================
    # PART D: SCORING & PAIRED CLUSTER BOOTSTRAP CIs
    # =========================================================================
    # --- R1 scoring ---
    def _score_r1_subset(idxs: list[int], is_live: bool, seed_off: int) -> dict[str, Any]:
        ia = np.array(idxs, dtype=np.int64)
        hits_by_arm: dict[str, np.ndarray] = {}
        stale_by_arm: dict[str, np.ndarray] = {}
        live_cls_by_arm: dict[str, dict[str, float]] = {}
        for arm in ARM_ORDER:
            h = np.array([1.0 if cache_res[(r1_all_items[i]["item_id"] + "_pass", sha256_text(r1_gens_by_arm[arm][i]))] else 0.0 for i in ia])
            hits_by_arm[arm] = h
            stl_idxs = [i for i in ia if r1_all_items[i]["stale"]]
            if stl_idxs:
                stale_by_arm[arm] = np.array([1.0 if cache_res[(r1_all_items[i]["item_id"] + "_stale", sha256_text(r1_gens_by_arm[arm][i]))] else 0.0 for i in stl_idxs])
            if is_live:
                cnts = {"name_ref": 0, "literal_inline_current": 0, "literal_inline_stale": 0, "other": 0}
                for i in ia:
                    it = r1_all_items[i]
                    cnts[classify_r1_live_output(it["stub"], r1_gens_by_arm[arm][i], it["live_sym"], it["cur_val"], it["old_val"])] += 1
                live_cls_by_arm[arm] = {k: round(v / float(len(ia)), 5) for k, v in cnts.items()}

        task_m = (hits_by_arm["TASK_s101"] + hits_by_arm["TASK_s102"] + hits_by_arm["TASK_s103"]) / 3.0
        ctrl_m = (hits_by_arm["CONTROL_s101"] + hits_by_arm["CONTROL_s102"] + hits_by_arm["CONTROL_s103"]) / 3.0
        vs_unt = paired_cluster_boot_ci(task_m - hits_by_arm["untouched"], seed=SEED_BOOT + seed_off)
        vs_ctrl = paired_cluster_boot_ci(task_m - ctrl_m, seed=SEED_BOOT + seed_off + 1)
        out_s: dict[str, Any] = {
            "n": len(ia),
            "pass_at_1_by_arm": {a: round(float(hits_by_arm[a].mean()), 5) for a in ARM_ORDER},
            "TASK_3seed_mean": round(float(task_m.mean()), 5),
            "CONTROL_3seed_mean": round(float(ctrl_m.mean()), 5),
            "TASK_minus_untouched": vs_unt,
            "TASK_minus_CONTROL": vs_ctrl,
            "AIM_minus_untouched": paired_cluster_boot_ci(hits_by_arm["AIM_s101"] - hits_by_arm["untouched"], seed=SEED_BOOT + seed_off + 2),
            "S2_minus_untouched": paired_cluster_boot_ci(hits_by_arm["S2_L19_KV2_s101"] - hits_by_arm["untouched"], seed=SEED_BOOT + seed_off + 3),
            "reading": decide_open_book_reading(vs_unt, vs_ctrl),
        }
        if stale_by_arm:
            out_s["stale_value_rate_on_stale_items"] = {a: round(float(stale_by_arm[a].mean()), 5) for a in ARM_ORDER}
        if is_live:
            out_s["live_output_style_shares"] = live_cls_by_arm
        return out_s

    r1_primary_report = {
        "all_640": _score_r1_subset(list(range(640)), False, 10),
        "stale_320": _score_r1_subset([i for i in range(640) if r1_prim[i]["stale"]], False, 20),
        "fresh_320": _score_r1_subset([i for i in range(640) if not r1_prim[i]["stale"]], False, 30),
        "use_320": _score_r1_subset([i for i in range(640) if not r1_prim[i]["compute"]], False, 40),
        "compute_320": _score_r1_subset([i for i in range(640) if r1_prim[i]["compute"]], False, 50),
        "stale_use_160": _score_r1_subset([i for i in range(640) if r1_prim[i]["stale"] and not r1_prim[i]["compute"]], False, 60),
        "stale_compute_160": _score_r1_subset([i for i in range(640) if r1_prim[i]["stale"] and r1_prim[i]["compute"]], False, 70),
        "fresh_use_160": _score_r1_subset([i for i in range(640) if not r1_prim[i]["stale"] and not r1_prim[i]["compute"]], False, 80),
        "fresh_compute_160": _score_r1_subset([i for i in range(640) if not r1_prim[i]["stale"] and r1_prim[i]["compute"]], False, 90),
        "digit_1_320": _score_r1_subset([i for i in range(640) if not r1_prim[i]["two_digit"]], False, 100),
        "digit_2_320": _score_r1_subset([i for i in range(640) if r1_prim[i]["two_digit"]], False, 110),
        "by_style": {st: _score_r1_subset([i for i in range(640) if r1_prim[i]["style"] == st], False, 120 + si * 5) for si, st in enumerate(R1_STYLES)},
    }
    r1_live_report = {
        "all_160": _score_r1_subset(list(range(640, 800)), True, 200),
        "use_80": _score_r1_subset([640 + i for i in range(160) if not r1_live[i]["compute"]], True, 210),
        "compute_80": _score_r1_subset([640 + i for i in range(160) if r1_live[i]["compute"]], True, 220),
        "stale_80": _score_r1_subset([640 + i for i in range(160) if r1_live[i]["stale"]], True, 230),
        "fresh_80": _score_r1_subset([640 + i for i in range(160) if not r1_live[i]["stale"]], True, 240),
    }

    # --- R2 scoring (NEVER pooled across all 4 conditions!) ---
    r2_hits: dict[tuple[str, str], np.ndarray] = {}
    r2_dm: dict[tuple[str, str, str], np.ndarray] = {}  # vals: +1 = second, -1 = first, 0 = neither
    r2_dm_raw: dict[tuple[str, str, str], dict[str, float]] = {}
    for arm in ARM_ORDER:
        for ci, cn in enumerate(R2_CONDS):
            fix_is_first = cn.endswith("fixed_first")
            h = np.empty(n_p, dtype=np.float64)
            arrs = {m: np.zeros(n_p, dtype=np.float64) for m in ("exact", "ws_norm", "first_div_line")}
            cnts = {m: {"first": 0, "second": 0, "neither": 0} for m in ("exact", "ws_norm", "first_div_line")}
            for pi, pr in enumerate(r2_probs):
                comp = r2_gens_by_arm[arm][ci * n_p + pi]
                h[pi] = 1.0 if cache_res[(pr["task_id"], sha256_text(comp))] else 0.0
                d1, d2 = (pr["fix_body"], pr["bug_body"]) if fix_is_first else (pr["bug_body"], pr["fix_body"])
                mm = match_drafts(comp, d1, d2, pr["div_line_idx_nonempty"])
                for m, val in mm.items():
                    cnts[m][val] += 1
                    arrs[m][pi] = 1.0 if val == "second" else (-1.0 if val == "first" else 0.0)
            r2_hits[(arm, cn)] = h
            for m in ("exact", "ws_norm", "first_div_line"):
                r2_dm[(arm, cn, m)] = arrs[m]
                r2_dm_raw[(arm, cn, m)] = {k: round(v / float(n_p), 5) for k, v in cnts[m].items()}

    def _bench_mask(b: str) -> np.ndarray:
        if b == "all":
            return np.ones(n_p, dtype=bool)
        return np.array([pr["bench"] == b for pr in r2_probs], dtype=bool)

    r2_per_cond: dict[str, Any] = {}
    for ci, cn in enumerate(R2_CONDS):
        c_rec: dict[str, Any] = {}
        for bname in ("all", "humaneval", "mbpp"):
            msk = _bench_mask(bname)
            tm = sum(r2_hits[(f"TASK_s{s}", cn)][msk] for s in (101, 102, 103)) / 3.0
            cm = sum(r2_hits[(f"CONTROL_s{s}", cn)][msk] for s in (101, 102, 103)) / 3.0
            um = r2_hits[("untouched", cn)][msk]
            vu = paired_cluster_boot_ci(tm - um, seed=SEED_BOOT + 300 + ci * 10)
            vc = paired_cluster_boot_ci(tm - cm, seed=SEED_BOOT + 301 + ci * 10)
            c_rec[bname] = {
                "n_problems": int(msk.sum()),
                "pass_at_1_by_arm": {a: round(float(r2_hits[(a, cn)][msk].mean()), 5) for a in ARM_ORDER},
                "TASK_3seed_mean": round(float(tm.mean()), 5),
                "CONTROL_3seed_mean": round(float(cm.mean()), 5),
                "TASK_minus_untouched": vu,
                "TASK_minus_CONTROL": vc,
                "AIM_minus_untouched": paired_cluster_boot_ci(r2_hits[("AIM_s101", cn)][msk] - um, seed=SEED_BOOT + 302 + ci * 10),
                "S2_minus_untouched": paired_cluster_boot_ci(r2_hits[("S2_L19_KV2_s101", cn)][msk] - um, seed=SEED_BOOT + 303 + ci * 10),
                "reading": decide_open_book_reading(vu, vc),
            }
        c_rec["draft_match_all"] = {
            m: {a: r2_dm_raw[(a, cn, m)] for a in ARM_ORDER} for m in ("exact", "ws_norm", "first_div_line")
        }
        r2_per_cond[cn] = c_rec

    # 2a. LABEL (two labelled conditions pooled over order, problem-clustered!)
    r2_label: dict[str, Any] = {}
    for bname in ("all", "humaneval", "mbpp"):
        msk = _bench_mask(bname)
        def _lbl_vec(a: str) -> np.ndarray:
            return 0.5 * (r2_hits[(a, "labelled_buggy_first")][msk] + r2_hits[(a, "labelled_fixed_first")][msk])
        tm = (_lbl_vec("TASK_s101") + _lbl_vec("TASK_s102") + _lbl_vec("TASK_s103")) / 3.0
        cm = (_lbl_vec("CONTROL_s101") + _lbl_vec("CONTROL_s102") + _lbl_vec("CONTROL_s103")) / 3.0
        um = _lbl_vec("untouched")
        vu = paired_cluster_boot_ci(tm - um, seed=SEED_BOOT + 400)
        vc = paired_cluster_boot_ci(tm - cm, seed=SEED_BOOT + 401)
        r2_label[bname] = {
            "n_problems": int(msk.sum()),
            "pass_at_1_by_arm": {a: round(float(_lbl_vec(a).mean()), 5) for a in ARM_ORDER},
            "TASK_3seed_mean": round(float(tm.mean()), 5),
            "CONTROL_3seed_mean": round(float(cm.mean()), 5),
            "TASK_minus_untouched": vu,
            "TASK_minus_CONTROL": vc,
            "AIM_minus_untouched": paired_cluster_boot_ci(_lbl_vec("AIM_s101") - um, seed=SEED_BOOT + 402),
            "S2_minus_untouched": paired_cluster_boot_ci(_lbl_vec("S2_L19_KV2_s101") - um, seed=SEED_BOOT + 403),
            "reading": decide_open_book_reading(vu, vc),
        }

    # 2b. ORDER (two unlabelled conditions: share(2nd) - share(1st), problem-clustered!)
    r2_order: dict[str, Any] = {}
    for m in ("exact", "ws_norm", "first_div_line"):
        def _ord_vec(a: str) -> np.ndarray:
            return 0.5 * (r2_dm[(a, "unlabelled_buggy_first", m)] + r2_dm[(a, "unlabelled_fixed_first", m)])
        tm = (_ord_vec("TASK_s101") + _ord_vec("TASK_s102") + _ord_vec("TASK_s103")) / 3.0
        cm = (_ord_vec("CONTROL_s101") + _ord_vec("CONTROL_s102") + _ord_vec("CONTROL_s103")) / 3.0
        um = _ord_vec("untouched")
        du = paired_cluster_boot_ci(tm - um, seed=SEED_BOOT + 500)
        dc = paired_cluster_boot_ci(tm - cm, seed=SEED_BOOT + 501)
        r2_order[m] = {
            "second_minus_first_by_arm": {a: round(float(_ord_vec(a).mean()), 5) for a in ARM_ORDER},
            "TASK_3seed_mean": round(float(tm.mean()), 5),
            "CONTROL_3seed_mean": round(float(cm.mean()), 5),
            "TASK_minus_untouched": du,
            "TASK_minus_CONTROL": dc,
            "AIM_minus_untouched": paired_cluster_boot_ci(_ord_vec("AIM_s101") - um, seed=SEED_BOOT + 502),
            "S2_minus_untouched": paired_cluster_boot_ci(_ord_vec("S2_L19_KV2_s101") - um, seed=SEED_BOOT + 503),
            "reading": decide_order_reading(du),
        }

    # 2c. LATEST_OVER_LABEL boundary check (labelled_fixed_first)
    lff = r2_per_cond["labelled_fixed_first"]["all"]
    lff_diff = lff["TASK_minus_untouched"]
    r2_latest_over_label = {
        "condition": "labelled_fixed_first",
        "untouched_pass_at_1": lff["pass_at_1_by_arm"]["untouched"],
        "TASK_3seed_mean": lff["TASK_3seed_mean"],
        "AIM_s101": lff["pass_at_1_by_arm"]["AIM_s101"],
        "S2_L19_KV2_s101": lff["pass_at_1_by_arm"]["S2_L19_KV2_s101"],
        "CONTROL_3seed_mean": lff["CONTROL_3seed_mean"],
        "TASK_minus_untouched": lff_diff,
        "TASK_minus_CONTROL": lff["TASK_minus_CONTROL"],
        "triggered_point_below_0": bool(lff_diff["mean"] < 0.0),
        "triggered_ci975_below_0": bool(lff_diff["ci975"][1] < 0.0),
        "boundary_label": "LATEST_OVER_LABEL_CONFIRMED" if lff_diff["ci975"][1] < 0.0 else (
            "LATEST_OVER_LABEL_POINT_ONLY" if lff_diff["mean"] < 0.0 else "NO_LATEST_OVER_LABEL"
        ),
    }

    # 2d. FORCED CHOICE AT THE MUTATION SITE (co-primary with 2a!)
    r2_fc_report: dict[str, Any] = {"by_cond": {}}
    for ci, cn in enumerate(R2_CONDS):
        s, e = ci * n_p, (ci + 1) * n_p
        ok_a = {a: (r2_fc_by_arm[a]["lg_fix"][s:e] > r2_fc_by_arm[a]["lg_bug"][s:e]).astype(np.float64) for a in ARM_ORDER}
        mg_a = {a: (r2_fc_by_arm[a]["lg_fix"][s:e] - r2_fc_by_arm[a]["lg_bug"][s:e]).astype(np.float64) for a in ARM_ORDER}
        af_a = {a: r2_fc_by_arm[a]["att_fix"][s:e].mean(axis=1) for a in ARM_ORDER}
        ab_a = {a: r2_fc_by_arm[a]["att_bug"][s:e].mean(axis=1) for a in ARM_ORDER}
        tm_ok = (ok_a["TASK_s101"] + ok_a["TASK_s102"] + ok_a["TASK_s103"]) / 3.0
        cm_ok = (ok_a["CONTROL_s101"] + ok_a["CONTROL_s102"] + ok_a["CONTROL_s103"]) / 3.0
        tm_mg = (mg_a["TASK_s101"] + mg_a["TASK_s102"] + mg_a["TASK_s103"]) / 3.0
        cm_mg = (mg_a["CONTROL_s101"] + mg_a["CONTROL_s102"] + mg_a["CONTROL_s103"]) / 3.0
        r2_fc_report["by_cond"][cn] = {
            "n_problems": n_p,
            "outrank_acc_by_arm": {a: round(float(ok_a[a].mean()), 5) for a in ARM_ORDER},
            "TASK_outrank_3seed": round(float(tm_ok.mean()), 5),
            "TASK_outrank_minus_unt": paired_cluster_boot_ci(tm_ok - ok_a["untouched"], seed=SEED_BOOT + 600 + ci * 10),
            "TASK_outrank_minus_ctrl": paired_cluster_boot_ci(tm_ok - cm_ok, seed=SEED_BOOT + 601 + ci * 10),
            "AIM_outrank_minus_unt": paired_cluster_boot_ci(ok_a["AIM_s101"] - ok_a["untouched"], seed=SEED_BOOT + 602 + ci * 10),
            "S2_outrank_minus_unt": paired_cluster_boot_ci(ok_a["S2_L19_KV2_s101"] - ok_a["untouched"], seed=SEED_BOOT + 603 + ci * 10),
            "logit_margin_mean_by_arm": {a: round(float(mg_a[a].mean()), 5) for a in ARM_ORDER},
            "TASK_margin_3seed": round(float(tm_mg.mean()), 5),
            "TASK_margin_minus_unt": paired_cluster_boot_ci(tm_mg - mg_a["untouched"], seed=SEED_BOOT + 604 + ci * 10),
            "TASK_margin_minus_ctrl": paired_cluster_boot_ci(tm_mg - cm_mg, seed=SEED_BOOT + 605 + ci * 10),
            "attn_4head_on_fixed_div_by_arm": {a: round(float(af_a[a].mean()), 5) for a in ARM_ORDER},
            "attn_4head_on_buggy_div_by_arm": {a: round(float(ab_a[a].mean()), 5) for a in ARM_ORDER},
            "attn_per_head_TASK_s101_fix_vs_bug": {
                f"L{l}H{h}": [round(float(r2_fc_by_arm["TASK_s101"]["att_fix"][s:e, k].mean()), 5), round(float(r2_fc_by_arm["TASK_s101"]["att_bug"][s:e, k].mean()), 5)]
                for k, (l, h) in enumerate(CHOOSER_HEADS)
            },
            "attn_per_head_untouched_fix_vs_bug": {
                f"L{l}H{h}": [round(float(r2_fc_by_arm["untouched"]["att_fix"][s:e, k].mean()), 5), round(float(r2_fc_by_arm["untouched"]["att_bug"][s:e, k].mean()), 5)]
                for k, (l, h) in enumerate(CHOOSER_HEADS)
            },
        }
    # 2d LABEL pooled (2 labelled conds) & ORDER (2 unlabelled conds: P(2nd > 1st) - 0.5)
    def _fc_lbl(a: str) -> tuple[np.ndarray, np.ndarray]:
        ok0 = (r2_fc_by_arm[a]["lg_fix"][0:n_p] > r2_fc_by_arm[a]["lg_bug"][0:n_p]).astype(np.float64)
        ok1 = (r2_fc_by_arm[a]["lg_fix"][n_p : 2 * n_p] > r2_fc_by_arm[a]["lg_bug"][n_p : 2 * n_p]).astype(np.float64)
        m0 = (r2_fc_by_arm[a]["lg_fix"][0:n_p] - r2_fc_by_arm[a]["lg_bug"][0:n_p]).astype(np.float64)
        m1 = (r2_fc_by_arm[a]["lg_fix"][n_p : 2 * n_p] - r2_fc_by_arm[a]["lg_bug"][n_p : 2 * n_p]).astype(np.float64)
        return 0.5 * (ok0 + ok1), 0.5 * (m0 + m1)

    tm_lok = sum(_fc_lbl(f"TASK_s{s}")[0] for s in (101, 102, 103)) / 3.0
    cm_lok = sum(_fc_lbl(f"CONTROL_s{s}")[0] for s in (101, 102, 103)) / 3.0
    u_lok, u_lmg = _fc_lbl("untouched")
    tm_lmg = sum(_fc_lbl(f"TASK_s{s}")[1] for s in (101, 102, 103)) / 3.0
    cm_lmg = sum(_fc_lbl(f"CONTROL_s{s}")[1] for s in (101, 102, 103)) / 3.0
    vu_fc = paired_cluster_boot_ci(tm_lok - u_lok, seed=SEED_BOOT + 650)
    vc_fc = paired_cluster_boot_ci(tm_lok - cm_lok, seed=SEED_BOOT + 651)
    r2_fc_report["LABEL_2cond_pooled"] = {
        "outrank_acc_by_arm": {a: round(float(_fc_lbl(a)[0].mean()), 5) for a in ARM_ORDER},
        "TASK_outrank_3seed": round(float(tm_lok.mean()), 5),
        "TASK_minus_untouched": vu_fc,
        "TASK_minus_CONTROL": vc_fc,
        "reading": decide_open_book_reading(vu_fc, vc_fc),
        "logit_margin_TASK_minus_unt": paired_cluster_boot_ci(tm_lmg - u_lmg, seed=SEED_BOOT + 652),
        "logit_margin_TASK_minus_ctrl": paired_cluster_boot_ci(tm_lmg - cm_lmg, seed=SEED_BOOT + 653),
    }

    def _fc_ord_2nd(a: str) -> np.ndarray:
        # unlabelled_buggy_first (ci=2): 2nd draft is fixed; unlabelled_fixed_first (ci=3): 2nd draft is buggy!
        s2_ok = (r2_fc_by_arm[a]["lg_fix"][2 * n_p : 3 * n_p] > r2_fc_by_arm[a]["lg_bug"][2 * n_p : 3 * n_p]).astype(np.float64)
        s3_ok = (r2_fc_by_arm[a]["lg_bug"][3 * n_p : 4 * n_p] > r2_fc_by_arm[a]["lg_fix"][3 * n_p : 4 * n_p]).astype(np.float64)
        return 0.5 * ((2.0 * s2_ok - 1.0) + (2.0 * s3_ok - 1.0))  # share(2nd) - share(1st)

    tm_fo = sum(_fc_ord_2nd(f"TASK_s{s}") for s in (101, 102, 103)) / 3.0
    u_fo = _fc_ord_2nd("untouched")
    du_fo = paired_cluster_boot_ci(tm_fo - u_fo, seed=SEED_BOOT + 660)
    r2_fc_report["ORDER_2cond_unlabelled_second_minus_first"] = {
        "second_minus_first_by_arm": {a: round(float(_fc_ord_2nd(a).mean()), 5) for a in ARM_ORDER},
        "TASK_3seed_mean": round(float(tm_fo.mean()), 5),
        "TASK_minus_untouched": du_fo,
        "reading": decide_order_reading(du_fo),
    }

    # --- R3 scoring (single correct reference ceiling check) ---
    r3_hits = {
        a: np.array([1.0 if cache_res[(r2_probs[pi]["task_id"], sha256_text(r3_gens_by_arm[a][pi]))] else 0.0 for pi in range(n_p)])
        for a in ARM_ORDER
    }
    r3_report: dict[str, Any] = {}
    for bname in ("all", "humaneval", "mbpp"):
        msk = _bench_mask(bname)
        tm = sum(r3_hits[f"TASK_s{s}"][msk] for s in (101, 102, 103)) / 3.0
        cm = sum(r3_hits[f"CONTROL_s{s}"][msk] for s in (101, 102, 103)) / 3.0
        um = r3_hits["untouched"][msk]
        vu = paired_cluster_boot_ci(tm - um, seed=SEED_BOOT + 700)
        vc = paired_cluster_boot_ci(tm - cm, seed=SEED_BOOT + 701)
        r3_report[bname] = {
            "n_problems": int(msk.sum()),
            "pass_at_1_by_arm": {a: round(float(r3_hits[a][msk].mean()), 5) for a in ARM_ORDER},
            "TASK_3seed_mean": round(float(tm.mean()), 5),
            "CONTROL_3seed_mean": round(float(cm.mean()), 5),
            "TASK_minus_untouched": vu,
            "TASK_minus_CONTROL": vc,
            "AIM_minus_untouched": paired_cluster_boot_ci(r3_hits["AIM_s101"][msk] - um, seed=SEED_BOOT + 702),
            "S2_minus_untouched": paired_cluster_boot_ci(r3_hits["S2_L19_KV2_s101"][msk] - um, seed=SEED_BOOT + 703),
            "reading": decide_open_book_reading(vu, vc),
        }

    # Print crisp headline summary
    print("\n==================== OPEN BOOK HEADLINES ====================", flush=True)
    print(f"R1 primary (N=640 non-exec): unt={r1_primary_report['all_640']['pass_at_1_by_arm']['untouched']:.4f} TASK={r1_primary_report['all_640']['TASK_3seed_mean']:.4f} CTRL={r1_primary_report['all_640']['CONTROL_3seed_mean']:.4f} AIM={r1_primary_report['all_640']['pass_at_1_by_arm']['AIM_s101']:.4f} S2={r1_primary_report['all_640']['pass_at_1_by_arm']['S2_L19_KV2_s101']:.4f} | dUnt={r1_primary_report['all_640']['TASK_minus_untouched']} [{r1_primary_report['all_640']['reading']}]", flush=True)
    print(f"  R1 stale (320): unt={r1_primary_report['stale_320']['pass_at_1_by_arm']['untouched']:.4f} TASK={r1_primary_report['stale_320']['TASK_3seed_mean']:.4f} CTRL={r1_primary_report['stale_320']['CONTROL_3seed_mean']:.4f} [{r1_primary_report['stale_320']['reading']}]", flush=True)
    print(f"  R1 fresh (320): unt={r1_primary_report['fresh_320']['pass_at_1_by_arm']['untouched']:.4f} TASK={r1_primary_report['fresh_320']['TASK_3seed_mean']:.4f} CTRL={r1_primary_report['fresh_320']['CONTROL_3seed_mean']:.4f} [{r1_primary_report['fresh_320']['reading']}]", flush=True)
    print(f"  R1 use/comp:    use unt={r1_primary_report['use_320']['pass_at_1_by_arm']['untouched']:.4f}->TASK={r1_primary_report['use_320']['TASK_3seed_mean']:.4f} | comp unt={r1_primary_report['compute_320']['pass_at_1_by_arm']['untouched']:.4f}->TASK={r1_primary_report['compute_320']['TASK_3seed_mean']:.4f}", flush=True)
    print(f"  R1 live (160):  unt={r1_live_report['all_160']['pass_at_1_by_arm']['untouched']:.4f} TASK={r1_live_report['all_160']['TASK_3seed_mean']:.4f} | styles unt={r1_live_report['all_160']['live_output_style_shares']['untouched']} TASK101={r1_live_report['all_160']['live_output_style_shares']['TASK_s101']}", flush=True)
    print(f"R2 2a LABEL (n={n_p}): unt={r2_label['all']['pass_at_1_by_arm']['untouched']:.4f} TASK={r2_label['all']['TASK_3seed_mean']:.4f} CTRL={r2_label['all']['CONTROL_3seed_mean']:.4f} AIM={r2_label['all']['pass_at_1_by_arm']['AIM_s101']:.4f} S2={r2_label['all']['pass_at_1_by_arm']['S2_L19_KV2_s101']:.4f} [{r2_label['all']['reading']}]", flush=True)
    print(f"R2 2b ORDER (first_div_line): unt={r2_order['first_div_line']['second_minus_first_by_arm']['untouched']:+.4f} TASK={r2_order['first_div_line']['TASK_3seed_mean']:+.4f} [{r2_order['first_div_line']['reading']}]", flush=True)
    print(f"R2 2c LATEST_OVER_LABEL (labelled_fixed_first): unt={r2_latest_over_label['untouched_pass_at_1']:.4f} TASK={r2_latest_over_label['TASK_3seed_mean']:.4f} dUnt={r2_latest_over_label['TASK_minus_untouched']} [{r2_latest_over_label['boundary_label']}]", flush=True)
    print(f"R2 2d FORCED CHOICE LABEL: unt={r2_fc_report['LABEL_2cond_pooled']['outrank_acc_by_arm']['untouched']:.4f} TASK={r2_fc_report['LABEL_2cond_pooled']['TASK_outrank_3seed']:.4f} [{r2_fc_report['LABEL_2cond_pooled']['reading']}] | ORDER 2nd-1st: unt={r2_fc_report['ORDER_2cond_unlabelled_second_minus_first']['second_minus_first_by_arm']['untouched']:+.4f} TASK={r2_fc_report['ORDER_2cond_unlabelled_second_minus_first']['TASK_3seed_mean']:+.4f} [{r2_fc_report['ORDER_2cond_unlabelled_second_minus_first']['reading']}]", flush=True)
    print(f"R3 ONE REF (n={n_p}): unt={r3_report['all']['pass_at_1_by_arm']['untouched']:.4f} TASK={r3_report['all']['TASK_3seed_mean']:.4f} CTRL={r3_report['all']['CONTROL_3seed_mean']:.4f} [{r3_report['all']['reading']}]", flush=True)

    rep = {
        "status": "OK",
        "open_book_disclaimer": "OPEN-BOOK SCORES ONLY — MUST NEVER BE REPORTED AS STANDARD HUMANEVAL OR MBPP RESULTS.",
        "authority_ref": "AUTHOR'S NOTES 2026-12-06 ~07:20 PT, ~07:30 PT, ~09:40 PT Item 4, ~09:55 PT Item 2d",
        "zero_text_stored": True,
        "script_sha256": sha256_file(Path(__file__)),
        "model_id": "Qwen/Qwen3-0.6B-Base",
        "revision": REV_Q06,
        "dtype": "bfloat16",
        "tf32_enabled": False,
        "decoding": "greedy (do_sample=False)",
        "peak_vram_gib": peak_vram_gib,
        "author_prediction_logged_before_run": "R1 gain, R3 no difference, R2 open.",
        "seeds": {
            "r1_primary_non_exec": SEED_R1_PRIMARY,
            "r1_live_ref": SEED_R1_LIVE,
            "probe_fed_shuffle": SEED_PROBE_SHUF,
            "bootstrap": SEED_BOOT,
            "n_boot": N_BOOT,
        },
        "prompt_shas": {
            "r1_primary_640": r1_prim_sha,
            "r1_live_160": r1_live_sha,
            "census_disc_20261247": sha_d,
            "census_conf_20261248": sha_c,
        },
        "sandbox_dedup_summary": {"unique_jobs": len(unique_jobs), "sandbox_elapsed_sec": sb_sec},
        "R1_current_value_primary_640_non_exec": r1_primary_report,
        "R1_current_value_descriptive_160_live_binding": r1_live_report,
        "R2_mutation_filter_meta": r2_meta,
        "R2_never_pooled_across_all_4_conditions_note": True,
        "R2_2a_LABEL_pooled_over_order": r2_label,
        "R2_2b_ORDER_unlabelled_second_minus_first": r2_order,
        "R2_2c_LATEST_OVER_LABEL_boundary": r2_latest_over_label,
        "R2_2d_FORCED_CHOICE_at_mutation_site": r2_fc_report,
        "R2_per_condition_4": r2_per_cond,
        "R3_one_reference_ceiling": r3_report,
        "four_head_final_prompt_attn_tv_shift": tv_shift_by_arm,
        "item4_probe_fed_open_book_untouched_qwen06b": probe_fed_report,
        "elapsed_sec": round(time.time() - t0, 2),
    }

    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(rep, indent=2))
    print(f"\n[DONE] Wrote {out_p.name} ({out_p.stat().st_size/1024:.1f} KB, sha={sha256_file(out_p)[:12]}) in {rep['elapsed_sec']:.1f}s", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("self_test", "run"), required=True)
    ap.add_argument("--hf-hub-dir", default="")
    ap.add_argument("--delta-dir", default="")
    ap.add_argument("--data-dir", default="")
    ap.add_argument("--v4-dir", default="")
    ap.add_argument("--out-json", default="")
    ap.add_argument("--bs-gen", type=int, default=32)
    ap.add_argument("--bs-fwd", type=int, default=32)
    args = ap.parse_args()
    if args.mode == "self_test":
        mode_self_test()
    else:
        for k in ("hf_hub_dir", "delta_dir", "data_dir", "v4_dir", "out_json"):
            assert getattr(args, k), f"Missing --{k.replace('_','-')}"
        mode_run(args)


if __name__ == "__main__":
    main()
