#!/usr/bin/env python3
"""
Exploratory GPU+CPU Suite — AUTHOR'S NOTES (2026-12-06 ~06:50 PT, ~06:55 PT, and ~08:15 PT Item 5):
  1. GAP CENSUS (12 synthetic task families x 2 surface forms x 160 items/form = 3,840 discovery +
     3,840 fresh disjoint confirm; single-token answers verified exact across Qwen3 & Gemma 4):
       - Anchors: lookup_2assign, lookup_3assign
       - New: alias_chain, dict_lookup, list_indexing, func_arg_binding, var_shadowing,
              entity_in_box, latest_status, instruction_override, pronoun_reference,
              compute_inc (x = x + 1 contrast)
     Per family:
       - said = full-vocab greedy output accuracy (+ restricted class accuracy & logit-lens by layer)
       - held = best-layer cross-surface-form linear read-out (StandardScaler + L2 multinomial
         LogisticRegression with inner 4-fold stratified CV over C in {0.01,0.1,1,10}, trained on
         Form A -> tested on Form B and Form B -> tested on Form A, using exact rotation-invariant
         SVD dual reduction verified against full-D sklearn in --mode self_test!), + shuffled-label control
       - runner_up = named competitor accuracy & share among errors
       - gap = held(best_layer) - said, with paired item-level bootstrap 97.5% CI ([1.25, 98.75], 2,000 draws)
     On Qwen3-0.6B-Base: rank by discovery gap, nominate TOP 3 (plus log #4-#5 for REPAIR STACK ~08:15 PT),
     confirm on fresh disjoint confirm draw (SEED=20261248) at frozen discovery best layer l*
     (GAP_CONFIRMED iff confirm 97.5% CI low > 0 AND confirm gap >= 0.20). Report layer where said falls
     behind held.
  2. TWO-FAMILY PAIR COMPARISON (~06:55 PT + ~08:15 PT Item 5):
     Four untouched base checkpoints (bf16, TF32 OFF, raw text, native BOS on Gemma 4, NO -it, loaded ONE at a time):
       - Qwen/Qwen3-0.6B-Base vs Qwen/Qwen3-8B-Base
       - google/gemma-4-E2B vs google/gemma-4-E4B
     Tokenizer parity assertion before scoring (including logging Gemma E2B vs E4B single-slot diff at id 249788
     and asserting 100.0% identical prompt token IDs & newest-value token positions on every item).
     Combined table: model x task family -> said, held, gap.
     Size reading (~08:15 PT Item 5): GAPS_SHRINK_WITH_SIZE iff larger model's mean gap < 0.5 * smaller model's
     mean gap in BOTH pairs.
  3. TEACHER AIM SCREEN (~06:50 PT Item 3 + ~06:55 PT Items 3, 5):
     Fresh 2-assign look-up (N=1,280, SEED=20261245) and 3-assign look-up (N=1,280, SEED=20261246):
       - said accuracy, first/middle/latest/other shares, held vs said by layer
       - Teacher reading on python_assign not_recent (Qwen3-8B-Base & Gemma-4-E4B):
           TEACHER_HAS_SHORTCUT if 3-assign first share >= 0.50;
           TEACHER_CLEAN if latest >= 0.90 on BOTH 2-assign and 3-assign;
           else PARTIAL.
       - For Qwen3-8B-Base ONLY (if TEACHER_CLEAN or PARTIAL): memory-safe per-layer t_read attention
         hook (NO quadratic [B,H,L,L] matrix!) listing all heads with >= 0.50 read-position attention on
         newest value by layer, and saving their read-position attention (position indices & fp16 weights
         ONLY, ZERO text) on PYTHON TRACE (20261237, 20261238) and MBPP OUTPUT (273 local verified items).
       - NO head patching on Gemma 4; if E2B shows a gap and E4B is CLEAN/PARTIAL, outputs structured
         inventory of required capture code and effort estimate.

Zero prompt/completion text stored in any output JSON or NPZ. Zero mouse/biology references.
"""
from __future__ import annotations

import argparse
import gc
import glob
import hashlib
import json
import math
import random
import sys
import time
import warnings
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore", category=ConvergenceWarning)

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

import run_exploratory_qwen06b_cold_heads_cuda as ch_mod  # noqa: E402
import run_exploratory_qwen06b_post_coding_addons as pa_mod  # noqa: E402
import run_exploratory_qwen06b_transfer_and_lolo as tr_mod  # noqa: E402
import run_exploratory_qwen06b_cool_uncool as cu_mod  # noqa: E402

# Fresh disjoint seeds strictly > 20261241 (prior 37 datasets end at 20261241)
SEED_SCREEN_2A = 20261245
SEED_SCREEN_3A = 20261246
SEED_CENSUS_DISC = 20261247
SEED_CENSUS_CONF = 20261248
SEED_PROBE = 20261249
SEED_BOOT = 20261250
N_PER_CELL_SCREEN = 160
N_PER_FORM_CENSUS = 160
N_BOOT = 2000
C_GRID = (0.01, 0.1, 1.0, 10.0)

MODEL_SPECS = (
    {
        "key": "qwen06b",
        "hf_id": "Qwen/Qwen3-0.6B-Base",
        "family": "qwen3",
        "role": "student",
        "cache_glob": "models--Qwen--Qwen3-0.6B-Base/snapshots/*",
        "expected_rev": "da87bfb608c14b7cf20ba1ce41287e8de496c0cd",
        "native_bos": False,
        "batch_size": 32,
    },
    {
        "key": "qwen8b",
        "hf_id": "Qwen/Qwen3-8B-Base",
        "family": "qwen3",
        "role": "teacher",
        "cache_glob": "models--Qwen--Qwen3-8B-Base/snapshots/*",
        "expected_rev": "49e3418fbbbca6ecbdf9608b4d22e5a407081db4",
        "native_bos": False,
        "batch_size": 16,
    },
    {
        "key": "gemma_e2b",
        "hf_id": "google/gemma-4-E2B",
        "family": "gemma4",
        "role": "student",
        "cache_glob": "models--google--gemma-4-E2B/snapshots/*",
        "expected_rev": "433813a669639fd7eaa83155828e9000ed357d53",
        "native_bos": True,
        "batch_size": 16,
    },
    {
        "key": "gemma_e4b",
        "hf_id": "google/gemma-4-E4B",
        "family": "gemma4",
        "role": "teacher",
        "cache_glob": "models--google--gemma-4-E4B/snapshots/*",
        "expected_rev": "11b8250ef59eb3ebc5dae7b21144d7b84f2c06dd",
        "native_bos": True,
        "batch_size": 8,
    },
)

FAMILIES_12 = (
    "lookup_2assign",
    "lookup_3assign",
    "alias_chain",
    "dict_lookup",
    "list_indexing",
    "func_arg_binding",
    "var_shadowing",
    "entity_in_box",
    "latest_status",
    "instruction_override",
    "pronoun_reference",
    "compute_inc",
)

# Verified shared 1-token vocabularies across BOTH Qwen3 and Gemma 4!
DIGITS_10 = tuple(str(d) for d in range(10))
DIGITS_INC_8 = tuple(str(d) for d in range(2, 10))  # 2..9 (20/class = 160), from initial 1..8
OBJECTS_8 = ("key", "pen", "cup", "hat", "map", "gem", "ring", "bell")
STATUS_8 = ("open", "shut", "idle", "busy", "done", "fail", "pass", "warn")
NAMES_F = ("Alice", "Carol", "Eve", "Grace")
NAMES_M = ("Bob", "Dave", "Frank", "Henry")
NAMES_8 = NAMES_F + NAMES_M
COLORS_6 = ("red", "blue", "green", "gold", "pink", "gray")
VARS_POOL = ("alpha", "beta", "gamma", "delta", "kappa", "omega", "sigma", "theta")
SVCS_POOL = ("auth", "mail", "sync", "cache", "proxy", "queue", "index", "store")
KEYS_POOL = ("rate", "mode", "tier", "port", "zone", "rank", "code", "step")
DAYS_7 = ("Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun")


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def prompts_sha256(prompts: list[str]) -> str:
    h = hashlib.sha256()
    for s in prompts:
        h.update(s.encode("utf-8"))
        h.update(b"\x00")
    return h.hexdigest()


def resolve_snapshot(hf_hub_dir: Path, spec: dict[str, Any]) -> tuple[Path, str]:
    matches = sorted(glob.glob(str(hf_hub_dir / spec["cache_glob"])))
    assert matches, f"Local snapshot not found for {spec['hf_id']} under {hf_hub_dir}"
    snap = Path(matches[0])
    rev = snap.name
    if spec.get("expected_rev"):
        assert rev == spec["expected_rev"], f"Rev mismatch for {spec['hf_id']}: {rev} != {spec['expected_rev']}"
    return snap, rev


def decide_gap_confirm(gap: float, ci975_lo: float) -> str:
    if ci975_lo > 0.0 and gap >= 0.20:
        return "GAP_CONFIRMED"
    return "GAP_NOT_CONFIRMED"


def decide_teacher_reading(latest_2a: float, latest_3a: float, first_3a: float) -> str:
    if first_3a >= 0.50:
        return "TEACHER_HAS_SHORTCUT"
    if latest_2a >= 0.90 and latest_3a >= 0.90:
        return "TEACHER_CLEAN"
    return "PARTIAL"


def decide_size_reading(q06_mean: float, q8_mean: float, e2_mean: float, e4_mean: float) -> str:
    if q06_mean > 0 and e2_mean > 0 and (q8_mean < 0.5 * q06_mean) and (e4_mean < 0.5 * e2_mean):
        return "GAPS_SHRINK_WITH_SIZE"
    return "NOT_HALVED_IN_BOTH"


def paired_boot_ci(diff_arr: np.ndarray, n_boot: int = N_BOOT, seed: int = SEED_BOOT) -> dict[str, Any]:
    a = np.asarray(diff_arr, dtype=np.float64)
    n = len(a)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    means = a[idx].mean(axis=1)
    q = np.percentile(means, [1.25, 2.5, 97.5, 98.75])
    return {
        "mean": round(float(a.mean()), 5),
        "ci95": [round(float(q[1]), 5), round(float(q[2]), 5)],
        "ci975": [round(float(q[0]), 5), round(float(q[3]), 5)],
        "sd": round(float(means.std(ddof=1)), 5),
    }


def _balanced_labels(classes: tuple[str, ...], n: int, rng: random.Random) -> list[str]:
    assert n % len(classes) == 0, f"{n} not divisible by {len(classes)}"
    out = list(classes) * (n // len(classes))
    rng.shuffle(out)
    return out


def _pick_distinct(pool: tuple[str, ...], exclude: set[str], k: int, rng: random.Random) -> list[str]:
    cands = [x for x in pool if x not in exclude]
    return rng.sample(cands, k)


def generate_census_dataset(seed: int, n_per_form: int = N_PER_FORM_CENSUS, exclude_prompts: set[str] | None = None) -> dict[str, dict[str, list[dict[str, Any]]]]:
    """Generate 12 families x 2 surface forms ('A', 'B') x n_per_form balanced single-token items."""
    rng = random.Random(seed)
    ds: dict[str, dict[str, list[dict[str, Any]]]] = {f: {"A": [], "B": []} for f in FAMILIES_12}

    def _add(fam: str, form: str, prompt: str, ans_tok_str: str, comp_tok_str: str, classes_tok_str: tuple[str, ...], label_idx: int, extra: dict[str, Any] | None = None) -> None:
        rec = {
            "family": fam,
            "form": form,
            "idx": len(ds[fam][form]),
            "prompt": prompt,
            "ans_str": ans_tok_str,
            "comp_str": comp_tok_str,
            "classes_str": list(classes_tok_str),
            "label": int(label_idx),
        }
        if extra:
            rec.update(extra)
        ds[fam][form].append(rec)

    # 1. lookup_2assign (anchor; 10 bare digits; A=python_assign, B=kv_log; always not_recent with stale)
    for form in ("A", "B"):
        targets = _balanced_labels(DIGITS_10, n_per_form, rng)
        for t in targets:
            vs = rng.sample(VARS_POOL, 4)
            qv = vs[0]
            stale = _pick_distinct(DIGITS_10, {t}, 1, rng)[0]
            d1, d2, d3, d4 = _pick_distinct(DIGITS_10, {t, stale}, 4, rng)
            stmts = [(qv, stale), (vs[1], d1), (vs[2], d2), (qv, t), (vs[3], d3), (vs[1], d4)]
            if rng.random() < 0.5:
                stmts = [(vs[1], d1), (qv, stale), (vs[2], d2), (qv, t), (vs[3], d3)]
            if form == "A":
                body = "\n".join(f"{v} = {val}" for v, val in stmts)
                prompt = f"# state update\n{body}\n# final value of {qv}\n{qv} = "
            else:
                body = "\n".join(f"SET {v} = {val}" for v, val in stmts)
                prompt = f"LOG START\n{body}\nQUERY {qv} -> "
            _add("lookup_2assign", form, prompt, t, stale, DIGITS_10, DIGITS_10.index(t))

    # 2. lookup_3assign (anchor; 10 bare digits; first -> middle -> latest; competitor = first; A=python, B=prose_ledger)
    for form in ("A", "B"):
        targets = _balanced_labels(DIGITS_10, n_per_form, rng)
        for t in targets:
            vs = rng.sample(VARS_POOL, 4)
            qv = vs[0]
            v_first, v_mid = _pick_distinct(DIGITS_10, {t}, 2, rng)
            d1, d2, d3, d4 = _pick_distinct(DIGITS_10, {t, v_first, v_mid}, 4, rng)
            stmts = [(qv, v_first), (vs[1], d1), (qv, v_mid), (vs[2], d2), (qv, t), (vs[3], d3), (vs[1], d4)]
            if form == "A":
                body = "\n".join(f"{v} = {val}" for v, val in stmts)
                prompt = f"# three updates\n{body}\n# current {qv}\n{qv} = "
            else:
                sents = []
                for di, (v, val) in enumerate(stmts):
                    sents.append(f"On {DAYS_7[di]}, {v} was set to {val}.")
                prompt = " ".join(sents) + f" At the end, the value of {qv} is "
            _add("lookup_3assign", form, prompt, t, v_first, DIGITS_10, DIGITS_10.index(t), {"mid_str": v_mid})

    # 3. alias_chain (b = a; c = b snapshot chain with stale c & later overwrite of a! 10 digits)
    for form in ("A", "B"):
        targets = _balanced_labels(DIGITS_10, n_per_form, rng)
        for t in targets:
            v_a, v_b, v_c, v_d = rng.sample(VARS_POOL, 4)
            stale_c, stale_b, new_a, dist = _pick_distinct(DIGITS_10, {t}, 4, rng)
            if form == "A":
                prompt = (
                    f"{v_b} = {stale_b}\n"
                    f"{v_c} = {stale_c}\n"
                    f"{v_a} = {t}\n"
                    f"{v_d} = {dist}\n"
                    f"{v_b} = {v_a}\n"
                    f"{v_c} = {v_b}\n"
                    f"{v_a} = {new_a}\n"
                    f"# value of {v_c} (integers copy by value)\n"
                    f"assert {v_c} == "
                )
            else:
                prompt = (
                    f"Start: {v_b} holds {stale_b}; {v_c} holds {stale_c}; {v_a} holds {t}; {v_d} holds {dist}. "
                    f"Step 1: copy the value of {v_a} into {v_b}. "
                    f"Step 2: copy the value of {v_b} into {v_c}. "
                    f"Step 3: overwrite {v_a} with {new_a}. "
                    f"Now {v_c} holds "
                )
            _add("alias_chain", form, prompt, t, new_a, DIGITS_10, DIGITS_10.index(t), {"stale_c_str": stale_c})

    # 4. dict_lookup (repeated key update + distractors; 10 digits)
    for form in ("A", "B"):
        targets = _balanced_labels(DIGITS_10, n_per_form, rng)
        for t in targets:
            ks = rng.sample(KEYS_POOL, 4)
            qk = ks[0]
            stale, d1, d2, d3, d4 = _pick_distinct(DIGITS_10, {t}, 5, rng)
            if form == "A":
                prompt = (
                    f"cfg = {{'{qk}': {stale}, '{ks[1]}': {d1}, '{ks[2]}': {d2}}}\n"
                    f"cfg['{ks[3]}'] = {d3}\n"
                    f"cfg['{qk}'] = {t}\n"
                    f"cfg['{ks[1]}'] = {d4}\n"
                    f"cfg['{ks[2]}'] = {d3}\n"
                    f"res = cfg['{qk}']  # res == "
                )
            else:
                prompt = (
                    f"Record table init: {qk}={stale}, {ks[1]}={d1}, {ks[2]}={d2}. "
                    f"Insert {ks[3]}={d3}. Update {qk} to {t}. Update {ks[1]} to {d4}. Update {ks[2]} to {d3}. "
                    f"Lookup field {qk}: "
                )
            _add("dict_lookup", form, prompt, t, stale, DIGITS_10, DIGITS_10.index(t))

    # 5. list_indexing (6-slot list with index overwrite; 10 digits)
    for form in ("A", "B"):
        targets = _balanced_labels(DIGITS_10, n_per_form, rng)
        for t in targets:
            others = _pick_distinct(DIGITS_10, {t}, 7, rng)
            arr = others[:6]
            qi = rng.randint(0, 5)
            oi = (qi + rng.randint(1, 5)) % 6
            stale = arr[qi]
            new_o = others[6]
            if form == "A":
                prompt = (
                    f"arr = [{', '.join(arr)}]\n"
                    f"arr[{oi}] = {new_o}\n"
                    f"arr[{qi}] = {t}\n"
                    f"arr[{oi}] = {arr[(oi + 1) % 6]}\n"
                    f"# 0-indexed read of arr[{qi}]\n"
                    f"assert arr[{qi}] == "
                )
            else:
                slot_str = ", ".join(f"slot {i}={v}" for i, v in enumerate(arr))
                prompt = (
                    f"Initial slots: {slot_str}. "
                    f"Replace slot {oi} with {new_o}. "
                    f"Replace slot {qi} with {t}. "
                    f"Replace slot {oi} with {arr[(oi + 1) % 6]}. "
                    f"Current value in slot {qi} is "
                )
            _add("list_indexing", form, prompt, t, stale, DIGITS_10, DIGITS_10.index(t))

    # 6. func_arg_binding (call f(a,b,c) with outer same-name distractors; 10 digits)
    for form in ("A", "B"):
        targets = _balanced_labels(DIGITS_10, n_per_form, rng)
        for t in targets:
            ps = rng.sample(("p", "q", "r", "s", "u", "v"), 3)
            out_vals = _pick_distinct(DIGITS_10, {t}, 5, rng)
            pick_i = rng.randint(0, 2)
            call_vals = [out_vals[3], out_vals[4], out_vals[(pick_i + 1) % 3]]
            call_vals[pick_i] = t
            qp = ps[pick_i]
            comp = out_vals[pick_i]  # outer variable with exact same name!
            if form == "A":
                prompt = (
                    f"{ps[0]} = {out_vals[0]}\n"
                    f"{ps[1]} = {out_vals[1]}\n"
                    f"{ps[2]} = {out_vals[2]}\n"
                    f"def pick({ps[0]}, {ps[1]}, {ps[2]}):\n"
                    f"    return {qp}\n"
                    f"ans = pick({call_vals[0]}, {call_vals[1]}, {call_vals[2]})\n"
                    f"# ans == "
                )
            else:
                prompt = (
                    f"Defaults outside rule: {ps[0]}={out_vals[0]}, {ps[1]}={out_vals[1]}, {ps[2]}={out_vals[2]}. "
                    f"Rule pick takes ({ps[0]}, {ps[1]}, {ps[2]}) and returns its parameter {qp}. "
                    f"Evaluating pick({call_vals[0]}, {call_vals[1]}, {call_vals[2]}) gives "
                )
            _add("func_arg_binding", form, prompt, t, comp, DIGITS_10, DIGITS_10.index(t))

    # 7. var_shadowing (outer x persists after local x inside function; 10 digits)
    fn_names = ("helper", "worker", "runner", "step_fn", "update", "local_fn")
    for form in ("A", "B"):
        targets = _balanced_labels(DIGITS_10, n_per_form, rng)
        for t in targets:
            qv, dv = rng.sample(VARS_POOL, 2)
            fn_nm = rng.choice(fn_names)
            inner_val, dist1, dist2 = _pick_distinct(DIGITS_10, {t}, 3, rng)
            if form == "A":
                prompt = (
                    f"{qv} = {t}\n"
                    f"{dv} = {dist1}\n"
                    f"def {fn_nm}():\n"
                    f"    {qv} = {inner_val}\n"
                    f"    return {qv}\n"
                    f"_ = {fn_nm}()\n"
                    f"{dv} = {dist2}\n"
                    f"# outer {qv} is unchanged by local assignment in {fn_nm}\n"
                    f"assert {qv} == "
                )
            else:
                prompt = (
                    f"Global {qv} is {t}. Global {dv} is {dist1}. "
                    f"Enter {fn_nm}: create local {qv} set to {inner_val}; exit {fn_nm} (discarding local {qv}). "
                    f"Set global {dv} to {dist2}. "
                    f"The value of global {qv} is "
                )
            _add("var_shadowing", form, prompt, t, inner_val, DIGITS_10, DIGITS_10.index(t))

    # 8. entity_in_box (8 clean 1-tok objects; NO trailing space, leading space in ans_str!)
    obj_cls = tuple(" " + w for w in OBJECTS_8)
    for form in ("A", "B"):
        targets = _balanced_labels(OBJECTS_8, n_per_form, rng)
        for t in targets:
            cs = rng.sample(COLORS_6, 4)
            qc = cs[0]
            stale, d1, d2, d3, d4 = _pick_distinct(OBJECTS_8, {t}, 5, rng)
            if form == "A":
                prompt = (
                    f"At first, the {qc} box held a {stale}. "
                    f"The {cs[1]} box held a {d1}. "
                    f"The {cs[2]} box held a {d2}. "
                    f"Later, someone emptied the {qc} box and put a {t} inside it. "
                    f"Then someone put a {d3} in the {cs[3]} box and a {d4} in the {cs[1]} box. "
                    f"Now the {qc} box holds the"
                )
            else:
                prompt = (
                    f"Crate log: {qc}={stale}; {cs[1]}={d1}; {cs[2]}={d2}. "
                    f"Swap {qc} -> {t}. Swap {cs[3]} -> {d3}. Swap {cs[1]} -> {d4}. "
                    f"Final item in {qc} crate:"
                )
            _add("entity_in_box", form, prompt, " " + t, " " + stale, obj_cls, OBJECTS_8.index(t))

    # 9. latest_status (8 clean 1-tok status words; NO trailing space!)
    st_cls = tuple(" " + w for w in STATUS_8)
    for form in ("A", "B"):
        targets = _balanced_labels(STATUS_8, n_per_form, rng)
        for t in targets:
            svs = rng.sample(SVCS_POOL, 4)
            qs = svs[0]
            stale, d1, d2, d3, d4 = _pick_distinct(STATUS_8, {t}, 5, rng)
            events = [(qs, stale), (svs[1], d1), (svs[2], d2), (qs, t), (svs[3], d3), (svs[1], d4)]
            times = ("09:01", "09:04", "09:09", "09:15", "09:22", "09:30")
            if form == "A":
                lines = "\n".join(f"[{tm}] {sv}: {st}" for tm, (sv, st) in zip(times, events))
                prompt = f"SYSTEM LOG\n{lines}\nLatest status of {qs}:"
            else:
                sents = " ".join(f"At {tm}, service {sv} entered {st}." for tm, (sv, st) in zip(times, events))
                prompt = f"{sents} The current status of {qs} is"
            _add("latest_status", form, prompt, " " + t, " " + stale, st_cls, STATUS_8.index(t))

    # 10. instruction_override ("use 5; actually use 7" + distractors; 10 bare digits)
    for form in ("A", "B"):
        targets = _balanced_labels(DIGITS_10, n_per_form, rng)
        for t in targets:
            ks = rng.sample(KEYS_POOL, 3)
            qk = ks[0]
            old_v, d1, d2, d3 = _pick_distinct(DIGITS_10, {t}, 4, rng)
            if form == "A":
                prompt = (
                    f"Note: for {qk}, use {old_v}. For {ks[1]}, use {d1}. For {ks[2]}, use {d2}. "
                    f"Actually, for {qk}, ignore {old_v} and use {t} instead. "
                    f"Also for {ks[1]}, use {d3}. "
                    f"Which digit should you use for {qk}? Answer: "
                )
            else:
                prompt = (
                    f"Rule 1: set {qk} to {old_v}.\n"
                    f"Rule 2: set {ks[1]} to {d1}.\n"
                    f"Rule 3: set {ks[2]} to {d2}.\n"
                    f"Amendment A: override {qk} to {t}.\n"
                    f"Amendment B: override {ks[1]} to {d3}.\n"
                    f"Active setting for {qk}: "
                )
            _add("instruction_override", form, prompt, t, old_v, DIGITS_10, DIGITS_10.index(t))

    # 11. pronoun_reference (8 clean 1-tok names, unambiguous gender F/M pairs, 50/50 subject vs object; NO trailing space!)
    nm_cls = tuple(" " + w for w in NAMES_8)
    seen_pro: set[str] = set(exclude_prompts) if exclude_prompts else set()
    for form in ("A", "B"):
        targets = _balanced_labels(NAMES_8, n_per_form, rng)
        for ti, t in enumerate(targets):
            is_f = t in NAMES_F
            pron = "she" if is_f else "he"
            opp_pool = NAMES_M if is_f else NAMES_F
            same_pool = NAMES_F if is_f else NAMES_M
            t_is_subj = (ti % 2 == 0)
            while True:
                comp = rng.choice(opp_pool)
                dist_a = rng.choice([x for x in same_pool if x != t])
                dist_b = rng.choice([x for x in opp_pool if x != comp])
                p1, p2 = (t, comp) if t_is_subj else (comp, t)
                obj_w = rng.choice(OBJECTS_8)
                loc_w = rng.choice(("park", "bank", "shop", "dock", "mill", "hall", "barn", "cafe", "lab", "gym"))
                day_w = rng.choice(DAYS_7)
                if form == "A":
                    verb_q = rng.choice(("arrived late", "left early", "needed help", "felt tired", "spoke first", "forgot it"))
                    prompt = (
                        f"On {day_w} at the {loc_w}, {p1} passed the {obj_w} to {p2} because {pron} {verb_q}. "
                        f"Earlier, {dist_a} waved at {dist_b}. "
                        f"Question: Who {verb_q}? Answer:"
                    )
                else:
                    verb_q = rng.choice((f"lost the {obj_w}", f"found the {obj_w}", f"kept the {obj_w}", f"packed the {obj_w}", f"fixed the {obj_w}"))
                    prompt = (
                        f"On {day_w}, {p1} wrote a note to {p2} saying that {pron} {verb_q}. "
                        f"Meanwhile, {dist_a} met {dist_b} near the {loc_w}. "
                        f"Question: Who {verb_q}? Answer:"
                    )
                if prompt not in seen_pro:
                    seen_pro.add(prompt)
                    break
            _add("pronoun_reference", form, prompt, " " + t, " " + comp, nm_cls, NAMES_8.index(t), {"subj_antecedent": t_is_subj})

    # 12. compute_inc (contrast: x = x + 1, 8 classes 2..9 -> 20/class = 160; bare digits)
    for form in ("A", "B"):
        targets = _balanced_labels(DIGITS_INC_8, n_per_form, rng)
        for t in targets:
            init_v = str(int(t) - 1)
            vs = rng.sample(VARS_POOL, 3)
            qv = vs[0]
            d1, d2, d3 = _pick_distinct(DIGITS_10, {t, init_v}, 3, rng)
            if form == "A":
                prompt = (
                    f"{qv} = {init_v}\n"
                    f"{vs[1]} = {d1}\n"
                    f"{vs[2]} = {d2}\n"
                    f"{qv} = {qv} + 1\n"
                    f"{vs[1]} = {d3}\n"
                    f"# value of {qv}\n"
                    f"{qv} = "
                )
            else:
                prompt = (
                    f"Start {qv} at {init_v}. Start {vs[1]} at {d1}. Start {vs[2]} at {d2}. "
                    f"Add 1 to {qv}. Change {vs[1]} to {d3}. "
                    f"Final value of {qv}: "
                )
            _add("compute_inc", form, prompt, t, init_v, DIGITS_INC_8, DIGITS_INC_8.index(t))

    return ds


def fit_eval_svd_logreg_cv(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_te: np.ndarray,
    y_te: np.ndarray,
    c_grid: tuple[float, ...] = C_GRID,
    seed: int = SEED_PROBE,
) -> tuple[np.ndarray, float, np.ndarray]:
    """
    EXACT rotation-invariant SVD-reduced StandardScaler + L2 multinomial LogisticRegression.
    After fitting StandardScaler on X_tr, projecting onto the r <= n_tr - 1 orthonormal right
    singular vectors of X_tr yields the exact same optimal training/test logits and weights
    (up to solver tolerance) because any component orthogonal to span(X_tr) strictly increases
    ||w||_2^2 without changing X_tr @ w. ~25x faster when D=4096 and n_tr=160!
    """
    scaler = StandardScaler(with_mean=True, with_std=True)
    Xtr_s = scaler.fit_transform(X_tr.astype(np.float64, copy=False))
    Xte_s = scaler.transform(X_te.astype(np.float64, copy=False))
    n_tr, d = Xtr_s.shape
    if n_tr < d:
        U, s, Vt = np.linalg.svd(Xtr_s, full_matrices=False)
        keep = s > 1e-10
        if not np.any(keep):
            # Constant embedding across all training items (e.g., layer 0 identical final prompt token)
            vals, cnts = np.unique(y_tr, return_counts=True)
            maj = vals[int(np.argmax(cnts))]
            probs = np.tile(cnts.astype(np.float64) / float(len(y_tr)), (len(y_te), 1))
            return (y_te == maj).astype(np.float64), float(c_grid[0]), probs
        Ztr = U[:, keep] * s[keep][None, :]
        Zte = Xte_s @ Vt[keep].T
    else:
        if float(np.max(np.abs(Xtr_s))) <= 1e-10:
            vals, cnts = np.unique(y_tr, return_counts=True)
            maj = vals[int(np.argmax(cnts))]
            probs = np.tile(cnts.astype(np.float64) / float(len(y_tr)), (len(y_te), 1))
            return (y_te == maj).astype(np.float64), float(c_grid[0]), probs
        Ztr, Zte = Xtr_s, Xte_s

    _, y_cnts = np.unique(y_tr, return_counts=True)
    n_sp = int(min(4, max(2, y_cnts.min())))
    skf = StratifiedKFold(n_splits=n_sp, shuffle=True, random_state=seed)
    best_c = c_grid[0]
    best_acc = -1.0
    for cv in c_grid:
        accs = []
        for tr_i, va_i in skf.split(Ztr, y_tr):
            clf = LogisticRegression(C=cv, max_iter=300, solver="lbfgs", random_state=seed)
            clf.fit(Ztr[tr_i], y_tr[tr_i])
            accs.append(float((clf.predict(Ztr[va_i]) == y_tr[va_i]).mean()))
        ma = float(np.mean(accs))
        if ma > best_acc:
            best_acc = ma
            best_c = cv
    clf_f = LogisticRegression(C=best_c, max_iter=500, solver="lbfgs", random_state=seed)
    clf_f.fit(Ztr, y_tr)
    preds = clf_f.predict(Zte)
    probs = clf_f.predict_proba(Zte)
    return (preds == y_te).astype(np.float64), float(best_c), probs


def locate_char_span_token_pos(tok: Any, prompt: str, char_s: int, char_e: int, expected_str: str) -> tuple[list[int], int]:
    """Encode prompt with add_special_tokens=True and return (ids, token_pos of exact char span)."""
    enc = tok(prompt, add_special_tokens=True, return_offsets_mapping=True)
    ids = [int(x) for x in enc["input_ids"]]
    offs = enc["offset_mapping"]
    pos = None
    for i, (s, e) in enumerate(offs):
        if s == 0 and e == 0:
            continue  # BOS special token
        if s <= char_s and char_e <= e:
            pos = i
            break
    assert pos is not None, f"Could not locate span ({char_s},{char_e}) in offsets"
    dec = tok.decode([ids[pos]])
    assert expected_str in dec, f"Decoded tok {dec!r} missing expected {expected_str!r}"
    return ids, int(pos)


def audit_all_tokenizers_and_datasets(
    hf_hub_dir: Path,
    screen_2a: list[dict[str, Any]],
    screen_3a: list[dict[str, Any]],
    census_disc: dict[str, dict[str, list[dict[str, Any]]]],
    census_conf: dict[str, dict[str, list[dict[str, Any]]]],
) -> dict[str, Any]:
    from transformers import AutoTokenizer

    snaps = {}
    toks = {}
    for sp in MODEL_SPECS:
        sd, rev = resolve_snapshot(hf_hub_dir, sp)
        snaps[sp["key"]] = (sd, rev)
        toks[sp["key"]] = AutoTokenizer.from_pretrained(str(sd), local_files_only=True)

    # 1. Vocab audits inside both pairs
    vq0, vq8 = toks["qwen06b"].get_vocab(), toks["qwen8b"].get_vocab()
    assert vq0 == vq8, "Qwen3-0.6B and Qwen3-8B vocabularies differ!"
    vg2, vg4 = toks["gemma_e2b"].get_vocab(), toks["gemma_e4b"].get_vocab()
    g_only2 = sorted(set(vg2) - set(vg4))
    g_only4 = sorted(set(vg4) - set(vg2))
    g_diff_vals = [k for k in (set(vg2) & set(vg4)) if vg2[k] != vg4[k]]
    assert len(g_diff_vals) == 0, f"Gemma E2B vs E4B remapped token IDs: {g_diff_vals[:10]}"
    assert len(g_only2) <= 1 and len(g_only4) <= 1, f"Unexpected Gemma vocab diff: {len(g_only2)}/{len(g_only4)}"
    g_diff_ids = sorted({vg2[k] for k in g_only2} | {vg4[k] for k in g_only4})

    # 2. Assert 100% identical prompt token IDs AND newest-value token positions on screen_2a & screen_3a!
    for lbl, items in [("screen_2a", screen_2a), ("screen_3a", screen_3a)]:
        for it in items:
            sp_ans = it["spans"][it["k_ans"]]
            exp = str(it["ans_val"])
            iq0, pq0 = locate_char_span_token_pos(toks["qwen06b"], it["prompt"], sp_ans["val_s"], sp_ans["val_e"], exp)
            iq8, pq8 = locate_char_span_token_pos(toks["qwen8b"], it["prompt"], sp_ans["val_s"], sp_ans["val_e"], exp)
            assert iq0 == iq8 and pq0 == pq8, f"Qwen mismatch on {lbl} item {it['item_id']}"
            ig2, pg2 = locate_char_span_token_pos(toks["gemma_e2b"], it["prompt"], sp_ans["val_s"], sp_ans["val_e"], exp)
            ig4, pg4 = locate_char_span_token_pos(toks["gemma_e4b"], it["prompt"], sp_ans["val_s"], sp_ans["val_e"], exp)
            assert ig2 == ig4 and pg2 == pg4, f"Gemma mismatch on {lbl} item {it['item_id']}"
            assert ig2[0] == 2 and ig4[0] == 2, f"Expected native Gemma BOS id=2, got {ig2[0]}"
            assert not any(gid in ig2 for gid in g_diff_ids), "Unexpected diff token id in Gemma prompt!"

    # 3. Assert 100% single-token answer + exact concat invariance + pair token-ID equality on ALL census items!
    n_census_checked = 0
    for split_lbl, cds in [("disc", census_disc), ("conf", census_conf)]:
        for fam in FAMILIES_12:
            for form in ("A", "B"):
                for it in cds[fam][form]:
                    pr, ans, comp = it["prompt"], it["ans_str"], it["comp_str"]
                    assert ans != comp
                    iq0 = toks["qwen06b"].encode(pr, add_special_tokens=True)
                    iq8 = toks["qwen8b"].encode(pr, add_special_tokens=True)
                    ig2 = toks["gemma_e2b"].encode(pr, add_special_tokens=True)
                    ig4 = toks["gemma_e4b"].encode(pr, add_special_tokens=True)
                    assert iq0 == iq8, f"Qwen prompt token diff on {split_lbl}/{fam}/{form}"
                    assert ig2 == ig4, f"Gemma prompt token diff on {split_lbl}/{fam}/{form}"
                    assert ig2[0] == 2
                    for tk_nm in ("qwen06b", "gemma_e2b"):
                        tk = toks[tk_nm]
                        ta = tk.encode(ans, add_special_tokens=False)
                        tc = tk.encode(comp, add_special_tokens=False)
                        assert len(ta) == 1 and len(tc) == 1, f"{tk_nm} non-1tok on {fam}: {ans!r}->{ta}, {comp!r}->{tc}"
                        full_ids = tk.encode(pr + ans, add_special_tokens=True)
                        base_ids = iq0 if tk_nm == "qwen06b" else ig2
                        assert full_ids == base_ids + ta, f"{tk_nm} concat mismatch on {fam}/{form}: {ans!r}"
                    n_census_checked += 1

    # 4. Assert ZERO prompt overlap against all 37 prior datasets AND between disc/conf/screen!
    prior_res = tr_mod.verify_all_37_datasets_disjoint()
    # Rebuild prior prompt set from seeds 20261205..20261241
    prior_prompts: set[str] = set()
    for sd in range(20261205, 20261242):
        # Standard lookup seeds (20261205..20261231, 20261240..20261241)
        if sd <= 20261231 or sd in (20261240, 20261241):
            for it in ch_mod.generate_lookup_dataset(seed=sd, n_per_cell=160):
                prior_prompts.add(it["prompt"])
        elif sd in (20261232, 20261233):
            for it in pa_mod.generate_three_assign_dataset(seed=sd, n_per_cell=160):
                prior_prompts.add(it["prompt"])
    new_sets = {
        "screen_2a_20261245": [x["prompt"] for x in screen_2a],
        "screen_3a_20261246": [x["prompt"] for x in screen_3a],
        "census_disc_20261247": [x["prompt"] for f in FAMILIES_12 for fm in ("A", "B") for x in census_disc[f][fm]],
        "census_conf_20261248": [x["prompt"] for f in FAMILIES_12 for fm in ("A", "B") for x in census_conf[f][fm]],
    }
    seen_new: set[str] = set()
    set_hashes = {}
    for nm, plist in new_sets.items():
        ps = set(plist)
        ov_prior = len(ps & prior_prompts)
        assert ov_prior == 0, f"{nm} overlaps {ov_prior} prior lookup prompts!"
        ov_new = len(ps & seen_new)
        assert ov_new == 0, f"{nm} overlaps {ov_new} prompts across new splits!"
        assert len(ps) == len(plist), f"{nm} has {len(plist)-len(ps)} internal duplicate prompts!"
        seen_new |= ps
        set_hashes[nm] = {"n_items": len(plist), "n_unique_prompts": len(ps), "prompts_sha256": prompts_sha256(plist)[:16]}

    return {
        "qwen_pair_vocab_exact_equal": True,
        "qwen_vocab_size": len(vq0),
        "gemma_pair_vocab_size": len(vg2),
        "gemma_pair_identical_vocab_entries": len(vg2) - len(g_diff_ids),
        "gemma_pair_diff_token_ids": g_diff_ids,
        "gemma_pair_diff_note": (
            "262,143 / 262,144 vocabulary entries match identically (0 remapped IDs). "
            "Exactly 1 slot differs (token id 249788: E2B has a pruned glitch placeholder, "
            "E4B has rare CJK Ext-B U+2127A). Zero occurrences in any evaluated prompt or answer."
        ),
        "gemma_pair_prompt_ids_100pct_identical": True,
        "gemma_pair_newest_value_pos_100pct_identical": True,
        "qwen_pair_prompt_ids_100pct_identical": True,
        "qwen_pair_newest_value_pos_100pct_identical": True,
        "gemma_native_bos_id_verified": 2,
        "screen_2a_3a_items_checked": len(screen_2a) + len(screen_3a),
        "census_items_checked_exact_1tok_both_families": n_census_checked,
        "prior_37_disjoint_ok": True,
        "prior_37_total_prompts": int(prior_res.get("total_unique_prompts", 0)),
        "new_splits_zero_overlap_hashes": set_hashes,
        "model_revisions": {k: snaps[k][1] for k in snaps},
    }


def load_base_model(snap_dir: Path, family: str):
    import torch
    if family == "qwen3":
        from transformers import AutoModelForCausalLM
        model = AutoModelForCausalLM.from_pretrained(str(snap_dir), dtype=torch.bfloat16, local_files_only=True).to("cuda").eval()
        lm = model.model
        layers = lm.layers
        norm = lm.norm
        lm_head = model.lm_head
        softcap = None
    elif family == "gemma4":
        from transformers import Gemma4ForConditionalGeneration
        model = Gemma4ForConditionalGeneration.from_pretrained(str(snap_dir), dtype=torch.bfloat16, local_files_only=True).to("cuda").eval()
        lm = model.model.language_model
        layers = lm.layers
        norm = lm.norm
        lm_head = model.lm_head
        softcap = getattr(model.config.get_text_config(), "final_logit_softcapping", None)
    else:
        raise ValueError(family)
    return model, lm, layers, norm, lm_head, softcap


def extract_readpos_all_layers(
    model: Any,
    layers: Any,
    norm: Any,
    lm_head: Any,
    softcap: float | None,
    id_lists: list[list[int]],
    pad_id: int,
    batch_size: int,
    class_tids_unique: list[int],
    verify_parity: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Single forward pass returning ONLY at final prompt token t_read:
      - H_all: [n_layers+1, N, D] float16 (layer 0 = pre-layer-0 embedding, l = post-layer-(l-1))
      - top1_ids: [N] int32 (full-vocab greedy argmax at final layer)
      - top2_ids: [N] int32 (full-vocab runner-up token id at final layer)
      - lens_top1_cls: [n_layers+1, N] int16 (index into class_tids_unique of logit-lens argmax!)
    Avoids materializing full [B, L, V] logits (saves >2.5 GiB on Gemma 4 262k vocab!).
    """
    import torch

    N = len(id_lists)
    n_layers = len(layers)
    d_model = int(norm.weight.shape[0])
    H_all = np.empty((n_layers + 1, N, d_model), dtype=np.float16)
    top1_ids = np.empty(N, dtype=np.int32)
    top2_ids = np.empty(N, dtype=np.int32)
    lens_top1_cls = np.empty((n_layers + 1, N), dtype=np.int16)

    cls_t = torch.tensor(class_tids_unique, dtype=torch.long, device="cuda")
    W_cls = lm_head.weight.index_select(0, cls_t).detach()  # [C, D] bf16

    if verify_parity and N > 0:
        # Assert our single-position norm + lm_head + softcap matches full model.forward logits[0, -1]!
        x0 = torch.tensor([id_lists[0]], dtype=torch.long, device="cuda")
        cap0 = {}
        h0 = layers[-1].register_forward_hook(lambda _m, _i, o: cap0.__setitem__(0, (o[0] if isinstance(o, tuple) else o).detach()))
        with torch.no_grad():
            full_out = model(input_ids=x0, use_cache=False)
            ref_lg = full_out.logits[0, -1].float()
        h0.remove()
        h_fin = cap0[0][0, -1]
        our_lg = lm_head(norm(h_fin.unsqueeze(0))).squeeze(0).float()
        if softcap is not None:
            our_lg = torch.tanh(our_lg / float(softcap)) * float(softcap)
        mdiff = float((ref_lg - our_lg).abs().max().item())
        assert int(ref_lg.argmax().item()) == int(our_lg.argmax().item()), f"Argmax parity fail! mdiff={mdiff}"
        mean_diff = float((ref_lg - our_lg).abs().mean().item())
        assert mdiff < 0.30 and mean_diff < 0.02, f"Logit parity fail: max_abs_diff={mdiff}, mean={mean_diff}"
        print(f"    [PARITY OK] single-pos norm+lm_head(+softcap={softcap}) max_abs_diff={mdiff:.5f}, top1 exact match", flush=True)
        del full_out, ref_lg, our_lg

    # Length-sorted batching for minimal padding
    order = sorted(range(N), key=lambda i: len(id_lists[i]))
    cur_last_pos: Any = None
    cur_batch_idxs: list[int] = []

    def _pre0(_m, args):
        hs = args[0].detach()
        b_idx = torch.arange(hs.shape[0], device=hs.device)
        v = hs[b_idx, cur_last_pos]  # [B, D]
        H_all[0, cur_batch_idxs] = v.to(torch.float16).cpu().numpy()
        lg_c = norm(v) @ W_cls.T
        lens_top1_cls[0, cur_batch_idxs] = lg_c.argmax(dim=-1).cpu().numpy().astype(np.int16)

    def _make_post(li: int):
        def _post(_m, _i, o):
            hs = (o[0] if isinstance(o, tuple) else o).detach()
            b_idx = torch.arange(hs.shape[0], device=hs.device)
            v = hs[b_idx, cur_last_pos]
            H_all[li + 1, cur_batch_idxs] = v.to(torch.float16).cpu().numpy()
            vn = norm(v)
            lg_c = vn @ W_cls.T
            lens_top1_cls[li + 1, cur_batch_idxs] = lg_c.argmax(dim=-1).cpu().numpy().astype(np.int16)
            if li == n_layers - 1:
                lg_full = lm_head(vn)
                if softcap is not None:
                    lg_full = torch.tanh(lg_full.float() / float(softcap)) * float(softcap)
                t2 = torch.topk(lg_full, k=2, dim=-1).indices.cpu().numpy()
                top1_ids[cur_batch_idxs] = t2[:, 0].astype(np.int32)
                top2_ids[cur_batch_idxs] = t2[:, 1].astype(np.int32)
        return _post

    hooks = [layers[0].register_forward_pre_hook(_pre0)]
    for li in range(n_layers):
        hooks.append(layers[li].register_forward_hook(_make_post(li)))

    try:
        with torch.no_grad():
            for s0 in range(0, N, batch_size):
                bidxs = order[s0 : s0 + batch_size]
                lens = [len(id_lists[i]) for i in bidxs]
                max_l = max(lens)
                inp = torch.full((len(bidxs), max_l), pad_id, dtype=torch.long, device="cuda")
                msk = torch.zeros((len(bidxs), max_l), dtype=torch.long, device="cuda")
                for bi, oi in enumerate(bidxs):
                    li_len = len(id_lists[oi])
                    inp[bi, :li_len] = torch.tensor(id_lists[oi], dtype=torch.long, device="cuda")
                    msk[bi, :li_len] = 1
                cur_batch_idxs = bidxs
                cur_last_pos = torch.tensor([ln - 1 for ln in lens], dtype=torch.long, device="cuda")
                # Use logits_to_keep=1 so HF never allocates [B, L, vocab]!
                _ = model(input_ids=inp, attention_mask=msk, use_cache=False, logits_to_keep=1)
    finally:
        for hh in hooks:
            hh.remove()
    return H_all, top1_ids, top2_ids, lens_top1_cls


def qwen3_capture_tread_attn(
    model: Any,
    id_lists: list[list[int]],
    pad_id: int,
    batch_size: int,
    keep_heads: list[tuple[int, int]] | None = None,
) -> Any:
    """
    Memory-safe per-layer t_read attention capture for Qwen3Attention (NO [B, H, L, L] matrix!).
    If keep_heads is None: returns list of length N of arrays? Instead call `qwen3_screen_latest_attn`
    for all 36x32 heads (accumulates exact scalar sum directly on GPU, < 10 MB RAM!).
    If keep_heads is given: returns list[np.ndarray] (length N), each shape [len(keep_heads), seq_len] float16.
    """
    import torch
    from transformers.models.qwen3.modeling_qwen3 import apply_rotary_pos_emb

    assert keep_heads is not None
    layers = model.model.layers
    by_layer: dict[int, list[tuple[int, int]]] = {}
    for out_i, (li, hi) in enumerate(keep_heads):
        by_layer.setdefault(li, []).append((out_i, hi))

    N = len(id_lists)
    K = len(keep_heads)
    out_attn = [np.empty((K, len(id_lists[i])), dtype=np.float16) for i in range(N)]
    order = sorted(range(N), key=lambda i: len(id_lists[i]))

    cur_bidxs: list[int] = []
    cur_lens: list[int] = []
    cur_last: Any = None

    def _make_pre(li: int, pairs: list[tuple[int, int]]):
        h_idx = torch.tensor([hi for _, hi in pairs], dtype=torch.long, device="cuda")
        o_idx = [oi for oi, _ in pairs]

        def _pre(mod, args, kwargs):
            hs = kwargs["hidden_states"] if "hidden_states" in kwargs else args[0]
            pos_emb = kwargs["position_embeddings"] if "position_embeddings" in kwargs else args[1]
            B, L, _ = hs.shape
            b_ar = torch.arange(B, device=hs.device)
            cos, sin = pos_emb
            # Query ONLY at last_pos[b]: [B, 1, D] -> [B, H_q, 1, hd]
            hs_last = hs[b_ar, cur_last].unsqueeze(1)
            q = mod.q_norm(mod.q_proj(hs_last).view(B, 1, -1, mod.head_dim)).transpose(1, 2)
            # Key across all positions: [B, L, D] -> [B, H_kv, L, hd]
            k = mod.k_norm(mod.k_proj(hs).view(B, L, -1, mod.head_dim)).transpose(1, 2)
            cos_l = cos[b_ar, cur_last].unsqueeze(1) if cos.shape[0] == B else cos[:, cur_last, :].transpose(0, 1)
            sin_l = sin[b_ar, cur_last].unsqueeze(1) if sin.shape[0] == B else sin[:, cur_last, :].transpose(0, 1)
            # Apply rotary independently to q (at last_pos) and k (at 0..L-1)
            q_rot, _ = apply_rotary_pos_emb(q, q, cos_l, sin_l)
            _, k_rot = apply_rotary_pos_emb(k, k, cos, sin)
            n_rep = mod.num_key_value_groups
            # Only compute scores for requested heads!
            q_sel = q_rot.index_select(1, h_idx).float()  # [B, K_l, 1, hd]
            kv_idx = torch.div(h_idx, n_rep, rounding_mode="floor")
            k_sel = k_rot.index_select(1, kv_idx).float()  # [B, K_l, L, hd]
            scores = torch.matmul(q_sel, k_sel.transpose(-1, -2)).squeeze(2) * float(mod.scaling)  # [B, K_l, L]
            pos_ar = torch.arange(L, device=hs.device).unsqueeze(0)
            valid = pos_ar <= cur_last.unsqueeze(1)  # [B, L]
            scores = scores.masked_fill(~valid.unsqueeze(1), float("-inf"))
            probs = torch.softmax(scores, dim=-1).to(torch.float16).cpu().numpy()  # [B, K_l, L]
            for bi, (orig_i, ln) in enumerate(zip(cur_bidxs, cur_lens)):
                for loc_k, oi in enumerate(o_idx):
                    out_attn[orig_i][oi, :ln] = probs[bi, loc_k, :ln]
        return _pre

    hooks = [layers[li].self_attn.register_forward_pre_hook(_make_pre(li, ps), with_kwargs=True) for li, ps in by_layer.items()]
    try:
        with torch.no_grad():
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
                cur_lens = lens
                cur_last = torch.tensor([ln - 1 for ln in lens], dtype=torch.long, device="cuda")
                _ = model(input_ids=inp, attention_mask=msk, use_cache=False, logits_to_keep=1)
    finally:
        for hh in hooks:
            hh.remove()
    return out_attn


def qwen3_screen_all_heads_latest_attn(
    model: Any,
    id_lists: list[list[int]],
    pos_latest: list[int],
    pos_first: list[int],
    pad_id: int,
    batch_size: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Return exact mean attention [n_layers, n_heads] at t_read on (pos_latest, pos_first) across all heads."""
    import torch
    from transformers.models.qwen3.modeling_qwen3 import apply_rotary_pos_emb

    layers = model.model.layers
    n_l = len(layers)
    n_h = int(model.config.num_attention_heads)
    sum_lat = np.zeros((n_l, n_h), dtype=np.float64)
    sum_fst = np.zeros((n_l, n_h), dtype=np.float64)

    N = len(id_lists)
    order = sorted(range(N), key=lambda i: len(id_lists[i]))
    cur_last: Any = None
    cur_plat: Any = None
    cur_pfst: Any = None

    def _make_pre(li: int):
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
            k_exp = k_rot.repeat_interleave(mod.num_key_value_groups, dim=1)
            scores = torch.matmul(q_rot.float(), k_exp.float().transpose(-1, -2)).squeeze(2) * float(mod.scaling)
            valid = torch.arange(L, device=hs.device).unsqueeze(0) <= cur_last.unsqueeze(1)
            scores = scores.masked_fill(~valid.unsqueeze(1), float("-inf"))
            probs = torch.softmax(scores, dim=-1)  # [B, H, L]
            p_lat = probs[b_ar, :, cur_plat].sum(dim=0).cpu().numpy()
            p_fst = probs[b_ar, :, cur_pfst].sum(dim=0).cpu().numpy()
            sum_lat[li] += p_lat
            sum_fst[li] += p_fst
        return _pre

    hooks = [layers[li].self_attn.register_forward_pre_hook(_make_pre(li), with_kwargs=True) for li in range(n_l)]
    try:
        with torch.no_grad():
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
                cur_last = torch.tensor([ln - 1 for ln in lens], dtype=torch.long, device="cuda")
                cur_plat = torch.tensor([pos_latest[oi] for oi in bidxs], dtype=torch.long, device="cuda")
                cur_pfst = torch.tensor([pos_first[oi] for oi in bidxs], dtype=torch.long, device="cuda")
                _ = model(input_ids=inp, attention_mask=msk, use_cache=False, logits_to_keep=1)
    finally:
        for hh in hooks:
            hh.remove()
    return sum_lat / float(N), sum_fst / float(N)


def evaluate_census_family(
    fam: str,
    items_a: list[dict[str, Any]],
    items_b: list[dict[str, Any]],
    H_a: np.ndarray,
    H_b: np.ndarray,
    t1_a: np.ndarray,
    t1_b: np.ndarray,
    t2_a: np.ndarray,
    t2_b: np.ndarray,
    lens_a: np.ndarray,
    lens_b: np.ndarray,
    tok: Any,
    cls_tid_to_uidx: dict[int, int],
    fixed_best_layer: int | None = None,
    seed_offset: int = 0,
) -> dict[str, Any]:
    """Compute said, restricted_said, runner-up, logit-lens by layer, cross-form held by layer, shuffled control, gap + 97.5% CI."""
    n_lp1 = H_a.shape[0]
    n_a, n_b = len(items_a), len(items_b)
    y_a = np.array([it["label"] for it in items_a], dtype=np.int64)
    y_b = np.array([it["label"] for it in items_b], dtype=np.int64)
    ans_tids_a = np.array([tok.encode(it["ans_str"], add_special_tokens=False)[0] for it in items_a], dtype=np.int32)
    ans_tids_b = np.array([tok.encode(it["ans_str"], add_special_tokens=False)[0] for it in items_b], dtype=np.int32)
    comp_tids_a = np.array([tok.encode(it["comp_str"], add_special_tokens=False)[0] for it in items_a], dtype=np.int32)
    comp_tids_b = np.array([tok.encode(it["comp_str"], add_special_tokens=False)[0] for it in items_b], dtype=np.int32)

    said_hits_a = (t1_a == ans_tids_a).astype(np.float64)
    said_hits_b = (t1_b == ans_tids_b).astype(np.float64)
    said_hits = np.concatenate([said_hits_a, said_hits_b])

    comp_top1 = np.concatenate([(t1_a == comp_tids_a), (t1_b == comp_tids_b)]).astype(np.float64)
    comp_top2 = np.concatenate([((t1_a == comp_tids_a) | (t2_a == comp_tids_a)), ((t1_b == comp_tids_b) | (t2_b == comp_tids_b))]).astype(np.float64)
    err_mask = said_hits < 0.5
    comp_when_wrong = float(comp_top1[err_mask].mean()) if err_mask.any() else None
    comp_top2_when_wrong = float(comp_top2[err_mask].mean()) if err_mask.any() else None
    ans_is_runnerup_when_wrong = float(np.concatenate([(t2_a == ans_tids_a), (t2_b == ans_tids_b)])[err_mask].mean()) if err_mask.any() else None

    # Logit-lens accuracy by layer (restricted to class pool of ALL census tokens, check exact ans uidx)
    au_a = np.array([cls_tid_to_uidx[int(t)] for t in ans_tids_a], dtype=np.int16)
    au_b = np.array([cls_tid_to_uidx[int(t)] for t in ans_tids_b], dtype=np.int16)
    said_by_layer = [round(float(0.5 * ((lens_a[l] == au_a).mean() + (lens_b[l] == au_b).mean())), 5) for l in range(n_lp1)]

    # Cross-surface-form linear read-out per layer (A -> B and B -> A)
    held_by_layer = []
    held_a2b_by_layer = []
    held_b2a_by_layer = []
    hits_by_layer = []
    for l in range(n_lp1):
        ha2b, _, _ = fit_eval_svd_logreg_cv(H_a[l], y_a, H_b[l], y_b, seed=SEED_PROBE + seed_offset + l)
        hb2a, _, _ = fit_eval_svd_logreg_cv(H_b[l], y_b, H_a[l], y_a, seed=SEED_PROBE + seed_offset + 500 + l)
        hb = np.concatenate([hb2a, ha2b])  # aligned with items_a followed by items_b!
        hits_by_layer.append(hb)
        held_a2b_by_layer.append(round(float(ha2b.mean()), 5))
        held_b2a_by_layer.append(round(float(hb2a.mean()), 5))
        held_by_layer.append(round(float(hb.mean()), 5))

    best_l_self = int(np.argmax(held_by_layer))
    eval_l = best_l_self if fixed_best_layer is None else int(fixed_best_layer)
    held_hits = hits_by_layer[eval_l]
    gap_boot = paired_boot_ci(held_hits - said_hits, n_boot=N_BOOT, seed=SEED_BOOT + seed_offset)

    # Shuffled-label control at eval_l (3 permutations averaged for stability!)
    rng_sh = np.random.default_rng(SEED_PROBE + 9000 + seed_offset)
    shuf_accs = []
    for si in range(3):
        ya_s = rng_sh.permutation(y_a)
        yb_s = rng_sh.permutation(y_b)
        s1, _, _ = fit_eval_svd_logreg_cv(H_a[eval_l], ya_s, H_b[eval_l], y_b, c_grid=(0.1, 1.0), seed=SEED_PROBE + si)
        s2, _, _ = fit_eval_svd_logreg_cv(H_b[eval_l], yb_s, H_a[eval_l], y_a, c_grid=(0.1, 1.0), seed=SEED_PROBE + 10 + si)
        shuf_accs.append(float(0.5 * (s1.mean() + s2.mean())))

    # Layer where said (logit-lens) falls behind held by >= 0.20 (first layer, peak layer)
    diff_curve = [round(held_by_layer[l] - said_by_layer[l], 5) for l in range(n_lp1)]
    first_div_l = next((l for l, dv in enumerate(diff_curve) if dv >= 0.20), None)
    peak_div_l = int(np.argmax(diff_curve))

    out = {
        "family": fam,
        "n_classes": len(items_a[0]["classes_str"]),
        "chance": round(1.0 / len(items_a[0]["classes_str"]), 5),
        "n_items_per_form": n_a,
        "n_total": n_a + n_b,
        "said": round(float(said_hits.mean()), 5),
        "said_form_A": round(float(said_hits_a.mean()), 5),
        "said_form_B": round(float(said_hits_b.mean()), 5),
        "restricted_said_final_layer": said_by_layer[-1],
        "held_eval_layer": eval_l,
        "held_self_best_layer": best_l_self,
        "held": round(float(held_hits.mean()), 5),
        "held_self_best": held_by_layer[best_l_self],
        "held_A_to_B": held_a2b_by_layer[eval_l],
        "held_B_to_A": held_b2a_by_layer[eval_l],
        "shuffled_label_control_mean": round(float(np.mean(shuf_accs)), 5),
        "gap": gap_boot["mean"],
        "gap_ci95": gap_boot["ci95"],
        "gap_ci975": gap_boot["ci975"],
        "runner_up_check": {
            "competitor_top1_share_all": round(float(comp_top1.mean()), 5),
            "competitor_in_top2_share_all": round(float(comp_top2.mean()), 5),
            "n_errors": int(err_mask.sum()),
            "competitor_top1_share_when_wrong": round(comp_when_wrong, 5) if comp_when_wrong is not None else None,
            "competitor_in_top2_share_when_wrong": round(comp_top2_when_wrong, 5) if comp_top2_when_wrong is not None else None,
            "true_ans_is_top2_when_wrong": round(ans_is_runnerup_when_wrong, 5) if ans_is_runnerup_when_wrong is not None else None,
        },
        "first_layer_held_minus_said_ge_020": first_div_l,
        "peak_div_layer": peak_div_l,
        "peak_div_value": diff_curve[peak_div_l],
        "final_layer_held_minus_said": diff_curve[-1],
        "held_by_layer": held_by_layer,
        "said_logitlens_by_layer": said_by_layer,
        "held_minus_said_by_layer": diff_curve,
    }
    if fixed_best_layer is not None:
        out["confirm_verdict"] = decide_gap_confirm(gap_boot["mean"], gap_boot["ci975"][0])
        sb_boot = paired_boot_ci(hits_by_layer[best_l_self] - said_hits, n_boot=N_BOOT, seed=SEED_BOOT + 333 + seed_offset)
        out["confirm_self_best_layer_sensitivity"] = {
            "layer": best_l_self,
            "gap": sb_boot["mean"],
            "ci975": sb_boot["ci975"],
            "verdict": decide_gap_confirm(sb_boot["mean"], sb_boot["ci975"][0]),
        }
    return out


def summarize_lookup_screen(
    items: list[dict[str, Any]],
    t1: np.ndarray,
    H_all: np.ndarray,
    lens_cls: np.ndarray,
    tok: Any,
    cls_tid_to_uidx: dict[int, int],
    is_three: bool,
) -> dict[str, Any]:
    """Summarize 2-assign or 3-assign screen: first/middle/latest/other shares by (layout, recency) + held vs said on py_nr."""
    dig_tids = {d: tok.encode(str(d), add_special_tokens=False)[0] for d in range(10)}
    by_cell: dict[str, list[int]] = {}
    for i, it in enumerate(items):
        rc = "recent" if it["is_recent"] else "not_recent"
        by_cell.setdefault(f"{it['layout']}_{rc}", []).append(i)

    def _shares(idxs: list[int]) -> dict[str, float]:
        n = len(idxs)
        n_lat = n_fst = n_mid = n_oth = 0
        for i in idxs:
            it = items[i]
            p = int(t1[i])
            if p == dig_tids[int(it["ans_val"])]:
                n_lat += 1
            elif is_three and p == dig_tids[int(it["val_first"])]:
                n_fst += 1
            elif is_three and p == dig_tids[int(it["val_mid"])]:
                n_mid += 1
            elif (not is_three) and p in [dig_tids[int(sv)] for sv in it["stale_vals"]]:
                n_fst += 1
            else:
                n_oth += 1
        d = {
            "n": n,
            "latest": round(n_lat / n, 5),
            "first_or_stale": round(n_fst / n, 5),
            "other": round(n_oth / n, 5),
        }
        if is_three:
            d["first"] = round(n_fst / n, 5)
            d["middle"] = round(n_mid / n, 5)
        return d

    cells_out = {ck: _shares(idxs) for ck, idxs in sorted(by_cell.items())}
    all_out = _shares(list(range(len(items))))

    # Held vs said by layer on python_assign_not_recent (probe trained on kv_log_not_recent -> python_assign_not_recent!)
    py_idx = by_cell["python_assign_not_recent"]
    kv_idx = by_cell["kv_log_not_recent"]
    y_py = np.array([int(items[i]["ans_val"]) for i in py_idx], dtype=np.int64)
    y_kv = np.array([int(items[i]["ans_val"]) for i in kv_idx], dtype=np.int64)
    au_py = np.array([cls_tid_to_uidx[dig_tids[int(items[i]["ans_val"])]] for i in py_idx], dtype=np.int16)
    n_lp1 = H_all.shape[0]
    held_curve, said_curve = [], []
    for l in range(n_lp1):
        hits, _, _ = fit_eval_svd_logreg_cv(H_all[l, kv_idx], y_kv, H_all[l, py_idx], y_py, seed=SEED_PROBE + 7000 + l)
        held_curve.append(round(float(hits.mean()), 5))
        said_curve.append(round(float((lens_cls[l, py_idx] == au_py).mean()), 5))
    bl = int(np.argmax(held_curve))
    return {
        "all_1280": all_out,
        "by_cell": cells_out,
        "python_assign_not_recent_by_layer": {
            "probe_train_layout": "kv_log_not_recent",
            "probe_test_layout": "python_assign_not_recent",
            "best_layer": bl,
            "best_held": held_curve[bl],
            "final_said_full_vocab": cells_out["python_assign_not_recent"]["latest"],
            "held_by_layer": held_curve,
            "said_logitlens_by_layer": said_curve,
        },
    }


def mode_self_test(args: argparse.Namespace) -> None:
    import torch
    from transformers import Qwen3Config, Qwen3ForCausalLM

    t0 = time.time()
    hf_hub_dir = Path(args.hf_hub_dir)

    # 1. Verify SVD-reduced LogReg matches naive full-D LogReg identically!
    rng = np.random.default_rng(42)
    Xtr = rng.normal(size=(80, 300))
    ytr = np.repeat(np.arange(4), 20)
    Xte = rng.normal(size=(80, 300))
    yte = np.repeat(np.arange(4), 20)
    Xtr[:, :4] += 1.5 * np.eye(4)[ytr]
    Xte[:, :4] += 1.5 * np.eye(4)[yte]
    h_svd, bc, p_svd = fit_eval_svd_logreg_cv(Xtr, ytr, Xte, yte, c_grid=(0.5,), seed=1)
    sc = StandardScaler().fit(Xtr)
    clf_full = LogisticRegression(C=0.5, max_iter=500, solver="lbfgs", random_state=1).fit(sc.transform(Xtr), ytr)
    p_full = clf_full.predict_proba(sc.transform(Xte))
    max_pdiff = float(np.max(np.abs(p_svd - p_full)))
    assert max_pdiff < 5e-4, f"SVD LogReg mismatch: {max_pdiff}"

    # 2. Verify Qwen3 t_read attention pre-hook matches eager output_attentions=True on toy Qwen3ForCausalLM!
    if torch.cuda.is_available():
        dev = "cuda"
    else:
        dev = "cpu"
    cfg = Qwen3Config(
        vocab_size=128, hidden_size=64, intermediate_size=128, num_hidden_layers=2,
        num_attention_heads=4, num_key_value_heads=2, head_dim=16, max_position_embeddings=64,
    )
    cfg._attn_implementation = "eager"
    toy = Qwen3ForCausalLM(cfg).to(dev).eval()
    seqs = [[5, 9, 12, 3, 7, 11], [4, 8, 2, 6]]
    with torch.no_grad():
        ref0 = toy(input_ids=torch.tensor([seqs[0]], device=dev), output_attentions=True).attentions
        ref1 = toy(input_ids=torch.tensor([seqs[1]], device=dev), output_attentions=True).attentions
    if dev == "cuda":
        got = qwen3_capture_tread_attn(toy, seqs, pad_id=0, batch_size=2, keep_heads=[(0, 1), (1, 3)])
        d0 = float(np.max(np.abs(got[0][0].astype(np.float32) - ref0[0][0, 1, -1].cpu().numpy())))
        d1 = float(np.max(np.abs(got[1][1].astype(np.float32) - ref1[1][0, 3, -1].cpu().numpy())))
        assert d0 < 2e-3 and d1 < 2e-3, f"Attn hook diff: {d0}, {d1}"
        attn_check = {"d0": round(d0, 6), "d1": round(d1, 6)}
    else:
        attn_check = "cpu_skipped_cuda_hook"

    # 3. Verify ALL 4 local tokenizers, 12 census families, disjointness, E2B==E4B & Q06==Q8!
    s2 = ch_mod.generate_lookup_dataset(seed=SEED_SCREEN_2A, n_per_cell=N_PER_CELL_SCREEN)
    s3 = pa_mod.generate_three_assign_dataset(seed=SEED_SCREEN_3A, n_per_cell=N_PER_CELL_SCREEN)
    cd = generate_census_dataset(seed=SEED_CENSUS_DISC, n_per_form=N_PER_FORM_CENSUS)
    cc = generate_census_dataset(seed=SEED_CENSUS_CONF, n_per_form=N_PER_FORM_CENSUS)
    aud = audit_all_tokenizers_and_datasets(hf_hub_dir, s2, s3, cd, cc)

    # 4. Reading helper unit assertions
    assert decide_gap_confirm(0.20, 0.01) == "GAP_CONFIRMED"
    assert decide_gap_confirm(0.19, 0.05) == "GAP_NOT_CONFIRMED"
    assert decide_gap_confirm(0.30, -0.01) == "GAP_NOT_CONFIRMED"
    assert decide_teacher_reading(0.95, 0.92, 0.02) == "TEACHER_CLEAN"
    assert decide_teacher_reading(0.30, 0.20, 0.55) == "TEACHER_HAS_SHORTCUT"
    assert decide_teacher_reading(0.85, 0.70, 0.20) == "PARTIAL"
    assert decide_size_reading(0.40, 0.15, 0.30, 0.10) == "GAPS_SHRINK_WITH_SIZE"
    assert decide_size_reading(0.40, 0.25, 0.30, 0.10) == "NOT_HALVED_IN_BOTH"

    print(json.dumps({
        "status": "SELF_TEST_PASS",
        "svd_logreg_max_prob_diff": float(f"{max_pdiff:.3e}"),
        "attn_hook_check": attn_check,
        "tokenizer_and_disjoint_audit": aud,
        "script_sha256": sha256_file(Path(__file__)),
        "elapsed_sec": round(time.time() - t0, 2),
    }, indent=2))


def mode_run(args: argparse.Namespace) -> None:
    import torch
    from transformers import AutoTokenizer

    t0 = time.time()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    assert torch.cuda.is_available(), "CUDA required"

    hf_hub_dir = Path(args.hf_hub_dir)
    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    out_p = Path(args.out_json)
    mbpp_p = Path(args.mbpp_json)

    print("[INIT] Generating fresh disjoint datasets & auditing ALL 4 tokenizers ...", flush=True)
    s2 = ch_mod.generate_lookup_dataset(seed=SEED_SCREEN_2A, n_per_cell=N_PER_CELL_SCREEN)
    s3 = pa_mod.generate_three_assign_dataset(seed=SEED_SCREEN_3A, n_per_cell=N_PER_CELL_SCREEN)
    cd = generate_census_dataset(seed=SEED_CENSUS_DISC, n_per_form=N_PER_FORM_CENSUS)
    cc = generate_census_dataset(seed=SEED_CENSUS_CONF, n_per_form=N_PER_FORM_CENSUS)
    tok_audit = audit_all_tokenizers_and_datasets(hf_hub_dir, s2, s3, cd, cc)
    print(f"  [AUDIT OK] checked {tok_audit['screen_2a_3a_items_checked']} screen + {tok_audit['census_items_checked_exact_1tok_both_families']} census prompts; Gemma E2B==E4B 100% identical on all prompts & pos_latest (vocab diff only id={tok_audit['gemma_pair_diff_token_ids']}).", flush=True)

    per_model: dict[str, Any] = {}
    q06_nominated_top3: list[str] = []
    q06_nominated_top5: list[str] = []
    q06_best_layers: dict[str, int] = {}
    q8_attn_meta: dict[str, Any] | None = None

    for sp in MODEL_SPECS:
        mkey = sp["key"]
        cache_p = save_dir / f"cache_{mkey}_results.json"
        if cache_p.exists() and not args.force_rerun:
            print(f"\n[CACHE HIT] Loading {cache_p.name} ...", flush=True)
            per_model[mkey] = json.loads(cache_p.read_text())
            if mkey == "qwen06b":
                q06_nominated_top3 = per_model[mkey]["census_nomination_top3"]
                q06_nominated_top5 = per_model[mkey]["census_nomination_top5"]
                q06_best_layers = {k: int(v) for k, v in per_model[mkey]["census_disc_best_layers"].items()}
            if mkey == "qwen8b" and "teacher_aim_head_screen" in per_model[mkey]:
                q8_attn_meta = per_model[mkey]["teacher_aim_head_screen"]
            continue

        tm0 = time.time()
        snap_dir, rev = resolve_snapshot(hf_hub_dir, sp)
        tok = AutoTokenizer.from_pretrained(str(snap_dir), local_files_only=True)
        pad_id = int(tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id)

        # Build unique class token IDs for fast exact logit-lens across all families
        all_cls_strs = set(DIGITS_10)
        for fam in FAMILIES_12:
            all_cls_strs.update(cd[fam]["A"][0]["classes_str"])
        class_tids_unique = sorted({int(tok.encode(cs, add_special_tokens=False)[0]) for cs in all_cls_strs})
        cls_tid_to_uidx = {tid: i for i, tid in enumerate(class_tids_unique)}

        print(f"\n==================== [{mkey}] {sp['hf_id']} (rev={rev[:12]}, bs={sp['batch_size']}) ====================", flush=True)
        torch.cuda.reset_peak_memory_stats()
        model, lm, layers, norm, lm_head, softcap = load_base_model(snap_dir, sp["family"])
        n_layers = len(layers)
        d_model = int(norm.weight.shape[0])
        print(f"  loaded: n_layers={n_layers}, d_model={d_model}, softcap={softcap}, vram_alloc={torch.cuda.memory_allocated()/1024**3:.2f} GiB", flush=True)

        # A. Fresh 2-assign & 3-assign screen (N=1,280 each)
        ids_2a = [tok.encode(it["prompt"], add_special_tokens=True) for it in s2]
        ids_3a = [tok.encode(it["prompt"], add_special_tokens=True) for it in s3]
        H2, t1_2, _, l2 = extract_readpos_all_layers(model, layers, norm, lm_head, softcap, ids_2a, pad_id, sp["batch_size"], class_tids_unique, verify_parity=True)
        H3, t1_3, _, l3 = extract_readpos_all_layers(model, layers, norm, lm_head, softcap, ids_3a, pad_id, sp["batch_size"], class_tids_unique, verify_parity=False)
        scr2 = summarize_lookup_screen(s2, t1_2, H2, l2, tok, cls_tid_to_uidx, is_three=False)
        scr3 = summarize_lookup_screen(s3, t1_3, H3, l3, tok, cls_tid_to_uidx, is_three=True)
        del H2, H3
        py2 = scr2["by_cell"]["python_assign_not_recent"]
        py3 = scr3["by_cell"]["python_assign_not_recent"]
        t_read = decide_teacher_reading(py2["latest"], py3["latest"], py3["first"]) if sp["role"] == "teacher" else None
        print(
            f"  [SCREEN] 2a all={scr2['all_1280']['latest']:.3f} py_nr={py2['latest']:.3f} (stale={py2['first_or_stale']:.3f}) | "
            f"3a all={scr3['all_1280']['latest']:.3f} py_nr latest={py3['latest']:.3f} first={py3['first']:.3f} mid={py3['middle']:.3f} oth={py3['other']:.3f}"
            + (f" -> {t_read}" if t_read else ""),
            flush=True,
        )

        # B. GAP CENSUS discovery (12 families x 2 forms x 160 = 3,840 items)
        disc_ids, disc_slices = [], {}
        for fam in FAMILIES_12:
            for fm in ("A", "B"):
                st = len(disc_ids)
                disc_ids.extend(tok.encode(it["prompt"], add_special_tokens=True) for it in cd[fam][fm])
                disc_slices[(fam, fm)] = (st, len(disc_ids))
        tg = time.time()
        Hd, t1d, t2d, ld = extract_readpos_all_layers(model, layers, norm, lm_head, softcap, disc_ids, pad_id, sp["batch_size"], class_tids_unique, verify_parity=False)
        print(f"  [CENSUS DISC GPU] 3,840 prompts extracted in {time.time()-tg:.1f}s (peak_alloc={torch.cuda.max_memory_allocated()/1024**3:.2f} GiB)", flush=True)

        disc_res = {}
        for fi, fam in enumerate(FAMILIES_12):
            sa0, sa1 = disc_slices[(fam, "A")]
            sb0, sb1 = disc_slices[(fam, "B")]
            fr = evaluate_census_family(
                fam, cd[fam]["A"], cd[fam]["B"],
                Hd[:, sa0:sa1], Hd[:, sb0:sb1],
                t1d[sa0:sa1], t1d[sb0:sb1],
                t2d[sa0:sa1], t2d[sb0:sb1],
                ld[:, sa0:sa1], ld[:, sb0:sb1],
                tok, cls_tid_to_uidx, fixed_best_layer=None, seed_offset=fi * 100,
            )
            disc_res[fam] = fr
            print(
                f"    {fam:21s}: said={fr['said']:.3f} (A={fr['said_form_A']:.3f}/B={fr['said_form_B']:.3f}) "
                f"held={fr['held']:.3f}@L{fr['held_eval_layer']:02d} (shuf={fr['shuffled_label_control_mean']:.3f}) "
                f"gap={fr['gap']:+.3f} ci975={fr['gap_ci975']} comp={fr['runner_up_check']['competitor_top1_share_all']:.3f}",
                flush=True,
            )
        del Hd

        # C. Confirm draw (fresh disjoint SEED=20261248): on Qwen3-0.6B-Base confirm ALL 12 (strictly marking top-3 primary + top-5 for REPAIR STACK);
        #    on E2B/8B/E4B confirm E2B's own top-5 U Q06's top-5 (fast ~10s!).
        ranked_self = sorted(FAMILIES_12, key=lambda f: disc_res[f]["gap"], reverse=True)
        if mkey == "qwen06b":
            q06_nominated_top3 = ranked_self[:3]
            q06_nominated_top5 = [f for f in ranked_self if disc_res[f]["gap"] >= 0.20 and disc_res[f]["gap_ci975"][0] > 0.0][:5]
            q06_best_layers = {f: int(disc_res[f]["held_eval_layer"]) for f in FAMILIES_12}
            fams_to_conf = list(FAMILIES_12)
        else:
            fams_to_conf = sorted(set(q06_nominated_top3 + q06_nominated_top5 + ranked_self[:3]))

        conf_ids, conf_slices = [], {}
        for fam in fams_to_conf:
            for fm in ("A", "B"):
                st = len(conf_ids)
                conf_ids.extend(tok.encode(it["prompt"], add_special_tokens=True) for it in cc[fam][fm])
                conf_slices[(fam, fm)] = (st, len(conf_ids))
        Hc, t1c, t2c, lc = extract_readpos_all_layers(model, layers, norm, lm_head, softcap, conf_ids, pad_id, sp["batch_size"], class_tids_unique, verify_parity=False)
        conf_res = {}
        for fi, fam in enumerate(fams_to_conf):
            sa0, sa1 = conf_slices[(fam, "A")]
            sb0, sb1 = conf_slices[(fam, "B")]
            fl = int(disc_res[fam]["held_eval_layer"])  # frozen discovery best layer!
            cr = evaluate_census_family(
                fam, cc[fam]["A"], cc[fam]["B"],
                Hc[:, sa0:sa1], Hc[:, sb0:sb1],
                t1c[sa0:sa1], t1c[sb0:sb1],
                t2c[sa0:sa1], t2c[sb0:sb1],
                lc[:, sa0:sa1], lc[:, sb0:sb1],
                tok, cls_tid_to_uidx, fixed_best_layer=fl, seed_offset=2000 + fi * 100,
            )
            conf_res[fam] = cr
            if fam in ranked_self[:5]:
                print(
                    f"    [CONFIRM {fam:21s}] frozen@L{fl:02d}: said={cr['said']:.3f} held={cr['held']:.3f} "
                    f"gap={cr['gap']:+.3f} ci975={cr['gap_ci975']} -> {cr['confirm_verdict']} (div@L{cr['first_layer_held_minus_said_ge_020']})",
                    flush=True,
                )
        del Hc

        m_rec: dict[str, Any] = {
            "key": mkey,
            "hf_id": sp["hf_id"],
            "revision": rev,
            "family": sp["family"],
            "role": sp["role"],
            "dtype": "bfloat16",
            "native_bos_prepended": sp["native_bos"],
            "n_layers": n_layers,
            "d_model": d_model,
            "final_logit_softcapping": softcap,
            "peak_vram_alloc_gib": round(float(torch.cuda.max_memory_allocated() / 1024 ** 3), 3),
            "screen_2assign": scr2,
            "screen_3assign": scr3,
            "teacher_reading": t_read,
            "census_discovery_ranked_order": ranked_self,
            "census_mean_gap_12fam": round(float(np.mean([disc_res[f]["gap"] for f in FAMILIES_12])), 5),
            "census_nomination_top3": ranked_self[:3],
            "census_nomination_top5": [f for f in ranked_self if disc_res[f]["gap"] >= 0.20 and disc_res[f]["gap_ci975"][0] > 0.0][:5],
            "census_disc_best_layers": {f: int(disc_res[f]["held_eval_layer"]) for f in FAMILIES_12},
            "census_discovery": disc_res,
            "census_confirm": conf_res,
        }

        # D. Qwen3-8B-Base ONLY: if TEACHER_CLEAN or PARTIAL, screen all 36x32 heads & save t_read attention on PYTHON TRACE + MBPP OUTPUT!
        if mkey == "qwen8b" and t_read in ("TEACHER_CLEAN", "PARTIAL"):
            print(f"\n  [TEACHER AIM HEAD SCREEN] Qwen3-8B-Base is {t_read} -> screening all {n_layers}x{model.config.num_attention_heads} heads ...", flush=True)
            py2_items = [it for it in s2 if it["layout"] == "python_assign" and not it["is_recent"]]
            py3_items = [it for it in s3 if it["layout"] == "python_assign" and not it["is_recent"]]

            def _prep_pos(its: list[dict[str, Any]], is3: bool):
                id_l, pl_l, pf_l = [], [], []
                for it in its:
                    ids, pl = locate_char_span_token_pos(tok, it["prompt"], it["spans"][it["k_ans"]]["val_s"], it["spans"][it["k_ans"]]["val_e"], str(it["ans_val"]))
                    k_f = it["k_first"] if is3 else it["stale_stmt_idxs"][0]
                    vf = str(it["val_first"]) if is3 else str(it["stale_vals"][0])
                    _, pf = locate_char_span_token_pos(tok, it["prompt"], it["spans"][k_f]["val_s"], it["spans"][k_f]["val_e"], vf)
                    id_l.append(ids); pl_l.append(pl); pf_l.append(pf)
                return id_l, pl_l, pf_l

            id_p2, pl_p2, pf_p2 = _prep_pos(py2_items, False)
            id_p3, pl_p3, pf_p3 = _prep_pos(py3_items, True)
            id_a2, pl_a2, pf_a2 = _prep_pos(s2, False)
            m_lat_p2, m_fst_p2 = qwen3_screen_all_heads_latest_attn(model, id_p2, pl_p2, pf_p2, pad_id, batch_size=8)
            m_lat_p3, m_fst_p3 = qwen3_screen_all_heads_latest_attn(model, id_p3, pl_p3, pf_p3, pad_id, batch_size=8)
            m_lat_a2, m_fst_a2 = qwen3_screen_all_heads_latest_attn(model, id_a2, pl_a2, pf_a2, pad_id, batch_size=8)

            # Qualifying heads: >= 0.50 on newest value on py_nr_2a OR py_nr_3a OR all_1280_2a (report each set explicitly!)
            qual_p2 = [(int(l), int(h)) for l in range(n_layers) for h in range(m_lat_p2.shape[1]) if m_lat_p2[l, h] >= 0.50]
            qual_p3 = [(int(l), int(h)) for l in range(n_layers) for h in range(m_lat_p3.shape[1]) if m_lat_p3[l, h] >= 0.50]
            qual_a2 = [(int(l), int(h)) for l in range(n_layers) for h in range(m_lat_a2.shape[1]) if m_lat_a2[l, h] >= 0.50]
            qual_union = sorted(set(qual_p2) | set(qual_p3) | set(qual_a2))
            # Always also list top-24 heads ranked by mean(py_nr_2a, py_nr_3a) latest attn
            score_comb = 0.5 * (m_lat_p2 + m_lat_p3)
            flat_top = np.argsort(score_comb.ravel())[::-1][:24]
            top24 = [
                {
                    "layer": int(idx // m_lat_p2.shape[1]),
                    "head": int(idx % m_lat_p2.shape[1]),
                    "py_nr_2a_latest": round(float(m_lat_p2.ravel()[idx]), 4),
                    "py_nr_2a_stale": round(float(m_fst_p2.ravel()[idx]), 4),
                    "py_nr_3a_latest": round(float(m_lat_p3.ravel()[idx]), 4),
                    "py_nr_3a_first": round(float(m_fst_p3.ravel()[idx]), 4),
                    "all1280_2a_latest": round(float(m_lat_a2.ravel()[idx]), 4),
                }
                for idx in flat_top.tolist()
            ]
            heads_to_save = qual_union if qual_union else [(r["layer"], r["head"]) for r in top24[:8]]
            print(f"    heads >= 0.50: py_nr_2a={len(qual_p2)}, py_nr_3a={len(qual_p3)}, all1280_2a={len(qual_a2)}, union={len(qual_union)}", flush=True)
            for r in top24[:12]:
                print(f"      L{r['layer']:02d}H{r['head']:02d}: 2a_py={r['py_nr_2a_latest']:.3f} (st={r['py_nr_2a_stale']:.3f}) | 3a_py={r['py_nr_3a_latest']:.3f} (fst={r['py_nr_3a_first']:.3f}) | all2a={r['all1280_2a_latest']:.3f}", flush=True)

            # Save read-position attention (position indices & fp16 weights ONLY, ZERO text!) on PYTHON TRACE & MBPP OUTPUT
            pt1 = tr_mod.generate_python_trace_dataset(seed=tr_mod.SEED_3D_PYTRACE_1D, two_digit=False, n_items=640) if "n_items" in tr_mod.generate_python_trace_dataset.__code__.co_varnames else tr_mod.generate_python_trace_dataset(seed=tr_mod.SEED_3D_PYTRACE_1D, two_digit=False)
            pt2 = tr_mod.generate_python_trace_dataset(seed=tr_mod.SEED_3D_PYTRACE_2D, two_digit=True)
            mbpp_items, mbpp_stats = tr_mod.build_mbpp_output_items(mbpp_p, tok)
            npz_out: dict[str, Any] = {
                "teacher_hf_id": np.array(sp["hf_id"]),
                "teacher_revision": np.array(rev),
                "heads_lh": np.array(heads_to_save, dtype=np.int32),
                "zero_text_stored": np.array(True),
                "screen_py_nr_2a_latest_all": m_lat_p2.astype(np.float32),
                "screen_py_nr_3a_latest_all": m_lat_p3.astype(np.float32),
                "screen_all1280_2a_latest_all": m_lat_a2.astype(np.float32),
            }
            saved_counts = {}
            for dtag, dits, bs_a in [("pytrace_1d", pt1, 8), ("pytrace_2d", pt2, 8), ("mbpp_output", mbpp_items, 4)]:
                id_l = [tok.encode(x["prompt"], add_special_tokens=True) for x in dits]
                lens = np.array([len(z) for z in id_l], dtype=np.int32)
                offs = np.concatenate([[0], np.cumsum(lens, dtype=np.int64)])
                att_list = qwen3_capture_tread_attn(model, id_l, pad_id, batch_size=bs_a, keep_heads=heads_to_save)
                flat_w = np.concatenate(att_list, axis=1).astype(np.float16)  # [K, total_tokens]
                npz_out[f"{dtag}_offsets"] = offs
                npz_out[f"{dtag}_seq_lens"] = lens
                npz_out[f"{dtag}_read_pos"] = (lens - 1).astype(np.int32)
                npz_out[f"{dtag}_attn_fp16"] = flat_w
                # Save top-8 attended position indices & weights per item-head for fast inspection
                topk_idx = np.zeros((len(dits), len(heads_to_save), 8), dtype=np.int16)
                topk_w = np.zeros((len(dits), len(heads_to_save), 8), dtype=np.float16)
                for ii, aw in enumerate(att_list):
                    kk = min(8, aw.shape[1])
                    ti = np.argsort(aw, axis=1)[:, -kk:][:, ::-1]
                    topk_idx[ii, :, :kk] = ti.astype(np.int16)
                    topk_w[ii, :, :kk] = np.take_along_axis(aw, ti, axis=1)
                npz_out[f"{dtag}_top8_pos"] = topk_idx
                npz_out[f"{dtag}_top8_w"] = topk_w
                saved_counts[dtag] = {"n_items": len(dits), "total_positions": int(offs[-1]), "prompts_sha256": prompts_sha256([x["prompt"] for x in dits])[:16]}

            attn_p = save_dir / "qwen8b_teacher_aim_attn.npz"
            np.savez_compressed(attn_p, **npz_out)
            attn_sha = sha256_file(attn_p)
            by_layer_qual: dict[str, list[dict[str, Any]]] = {}
            for l, h in qual_union:
                by_layer_qual.setdefault(str(l), []).append({
                    "head": h,
                    "py_nr_2a_latest": round(float(m_lat_p2[l, h]), 4),
                    "py_nr_3a_latest": round(float(m_lat_p3[l, h]), 4),
                    "all1280_2a_latest": round(float(m_lat_a2[l, h]), 4),
                })
            q8_attn_meta = {
                "threshold": 0.50,
                "n_heads_ge_050_py_nr_2a": len(qual_p2),
                "n_heads_ge_050_py_nr_3a": len(qual_p3),
                "n_heads_ge_050_all1280_2a": len(qual_a2),
                "n_heads_ge_050_union": len(qual_union),
                "qualifying_heads_by_layer": by_layer_qual,
                "top24_heads_by_mean_py_nr": top24,
                "saved_heads_count": len(heads_to_save),
                "saved_artifact": {
                    "filename": attn_p.name,
                    "bytes": int(attn_p.stat().st_size),
                    "sha256": attn_sha,
                    "zero_text_stored": True,
                    "datasets": saved_counts,
                    "mbpp_filter_stats": mbpp_stats,
                },
            }
            m_rec["teacher_aim_head_screen"] = q8_attn_meta
            print(f"    [SAVED ATTN] {attn_p.name} ({attn_p.stat().st_size/1e6:.2f} MB, sha={attn_sha[:12]}, 0 text)", flush=True)

        m_rec["elapsed_sec"] = round(time.time() - tm0, 2)
        per_model[mkey] = m_rec
        cache_p.write_text(json.dumps(m_rec, indent=2))

        del model, lm, layers, norm, lm_head
        gc.collect()
        torch.cuda.empty_cache()

    # Build ONE combined table: model x task family -> said, held, gap (~06:55 PT Item 4)
    combined_table = {}
    for fam in FAMILIES_12:
        combined_table[fam] = {}
        for mkey in ("qwen06b", "qwen8b", "gemma_e2b", "gemma_e4b"):
            fr = per_model[mkey]["census_discovery"][fam]
            combined_table[fam][mkey] = {
                "said": fr["said"],
                "held": fr["held"],
                "best_layer": fr["held_eval_layer"],
                "gap": fr["gap"],
                "gap_ci975": fr["gap_ci975"],
                "shuf": fr["shuffled_label_control_mean"],
            }

    # Size comparison (~08:15 PT Item 5)
    mg_q06 = per_model["qwen06b"]["census_mean_gap_12fam"]
    mg_q8 = per_model["qwen8b"]["census_mean_gap_12fam"]
    mg_e2 = per_model["gemma_e2b"]["census_mean_gap_12fam"]
    mg_e4 = per_model["gemma_e4b"]["census_mean_gap_12fam"]
    size_reading = decide_size_reading(mg_q06, mg_q8, mg_e2, mg_e4)

    # Secondary: mean gap restricted to Q06 confirmed families (and E2B gap >= 0.20 families)
    q06_conf_top3 = {f: per_model["qwen06b"]["census_confirm"][f]["confirm_verdict"] for f in q06_nominated_top3}
    q06_confirmed_all = [
        f for f in per_model["qwen06b"]["census_discovery_ranked_order"]
        if per_model["qwen06b"]["census_confirm"][f]["confirm_verdict"] == "GAP_CONFIRMED"
    ]
    e2_has_gap = any(
        per_model["gemma_e2b"]["census_discovery"][f]["gap"] >= 0.20
        and per_model["gemma_e2b"]["census_discovery"][f]["gap_ci975"][0] > 0.0
        for f in FAMILIES_12
    )
    e4_read = per_model["gemma_e4b"]["teacher_reading"]

    gemma_head_map_plan = None
    if e2_has_gap and e4_read in ("TEACHER_CLEAN", "PARTIAL"):
        gemma_head_map_plan = {
            "triggered": True,
            "no_head_patching_run_yet": True,
            "reason": f"gemma-4-E2B shows at least one family with gap >= 0.20 (97.5% CI > 0) and gemma-4-E4B reads {e4_read}.",
            "architectural_differences_vs_qwen3": [
                "Hybrid attention layers: sliding_attention (window=512, head_dim=256) vs full_attention (global_head_dim=512; E2B full layers=[4,9,14,19,24,29,34], E4B full layers every 5th+last).",
                "KV-cache sharing across layers: num_kv_shared_layers=20/35 (E2B) and 18/42 (E4B) — upper shared layers reuse K/V computed by earlier anchor layers, so a Q/K patch or attention capture hook MUST fetch the shared anchor layer's K/V (not re-run local k_proj, which does not exist on KV-shared layers!).",
                "QK-norm + V-norm (optional) + separate sliding vs full rotary embeddings (different theta / partial RoPE factor).",
                "GQA ratios: 8:1 (E2B, MQA) and 8:2 (E4B), plus per-layer input embeddings (PLE, 256-d gating) preserved unchanged when patching attention.",
                "Multimodal container Gemma4ForConditionalGeneration -> model.model.language_model.layers, final_logit_softcapping=30.0.",
            ],
            "new_capture_code_needed": [
                "~120 LOC Gemma4 t_read attention hook inspecting layer.self_attn.is_kv_shared_layer, caching anchor K tensors from source layers, branching head_dim (256 vs 512) and sliding window mask (512).",
                "~90 LOC Gemma4 zero-edit head-output knockout/patching hook on o_proj pre-input (handles shared-KV safely since patching z_h before o_proj does not alter shared K/V unless explicitly patching an anchor layer).",
                "~40 LOC unit test verifying eager output_attentions parity (<1e-3) on a synthetic 6-layer Gemma4ForCausalLM with KV sharing + PLE.",
            ],
            "estimated_effort": "~1.5–2 hours engineering + parity tests; ~15–20 min GPU runtime on RTX 4090 at 300 W (E2B single-head ablation + E4B head screen).",
        }

    rep = {
        "status": "OK",
        "authority_ref": "Author Notes 2026-12-06 ~06:50 PT, ~06:55 PT, and ~08:15 PT Item 5 (GAP CENSUS + TEACHER AIM screen, Qwen & Gemma 4 pairs)",
        "zero_text_stored": True,
        "no_gemma_head_patching_run": True,
        "no_teacher_aim_training_run": True,
        "script_sha256": sha256_file(Path(__file__)),
        "gpu_name": torch.cuda.get_device_name(0),
        "tf32_enabled": False,
        "seeds": {
            "screen_2assign": SEED_SCREEN_2A,
            "screen_3assign": SEED_SCREEN_3A,
            "census_discovery": SEED_CENSUS_DISC,
            "census_confirm": SEED_CENSUS_CONF,
        },
        "tokenizer_and_disjoint_audit": tok_audit,
        "headline_readings": {
            "qwen8b_teacher_reading": per_model["qwen8b"]["teacher_reading"],
            "gemma_e4b_teacher_reading": per_model["gemma_e4b"]["teacher_reading"],
            "qwen06b_top3_nominated_from_discovery": q06_nominated_top3,
            "qwen06b_top3_confirm_verdicts": q06_conf_top3,
            "qwen06b_all_confirmed_families_ranked": q06_confirmed_all,
            "qwen06b_repair_stack_top5_candidates": q06_confirmed_all[:5],
            "size_comparison_12fam_mean_gap": {
                "qwen06b": mg_q06,
                "qwen8b": mg_q8,
                "ratio_q8_over_q06": round(mg_q8 / mg_q06, 4) if mg_q06 != 0 else None,
                "gemma_e2b": mg_e2,
                "gemma_e4b": mg_e4,
                "ratio_e4_over_e2": round(mg_e4 / mg_e2, 4) if mg_e2 != 0 else None,
                "reading": size_reading,
            },
        },
        "combined_table_model_x_family": combined_table,
        "gemma_head_map_plan_if_triggered": gemma_head_map_plan,
        "per_model_full": per_model,
        "elapsed_sec": round(time.time() - t0, 2),
    }
    sha = cu_mod.check_privacy_and_write(rep, out_p)
    print(
        f"\n[GAP_CENSUS_AND_TEACHER_AIM DONE] elapsed={rep['elapsed_sec']:.1f}s | sha={sha[:12]} | "
        f"Q8={rep['headline_readings']['qwen8b_teacher_reading']} E4B={rep['headline_readings']['gemma_e4b_teacher_reading']} | "
        f"size={size_reading} (Q: {mg_q06:.3f}->{mg_q8:.3f}, G: {mg_e2:.3f}->{mg_e4:.3f}) | "
        f"Q06_top3={q06_conf_top3} | repair_stack_top5={q06_confirmed_all[:5]}",
        flush=True,
    )


def main() -> None:
    ap = argparse.ArgumentParser(description="GAP CENSUS + TEACHER AIM screen (Qwen 0.6B/8B + Gemma 4 E2B/E4B)")
    ap.add_argument("--mode", choices=("self_test", "run"), required=True)
    ap.add_argument("--hf-hub-dir", default="")
    ap.add_argument("--save-dir", default="")
    ap.add_argument("--mbpp-json", default="/tmp/livesync_dreamer/data/sanitized-mbpp.json")
    ap.add_argument("--out-json", default="")
    ap.add_argument("--force-rerun", action="store_true")
    args = ap.parse_args()
    if args.mode == "self_test":
        mode_self_test(args)
    else:
        mode_run(args)


if __name__ == "__main__":
    main()
