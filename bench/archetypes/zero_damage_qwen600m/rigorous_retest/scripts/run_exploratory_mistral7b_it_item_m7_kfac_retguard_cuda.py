#!/usr/bin/env python3
"""Item M7-KFAC-RetGuard: Disjoint Curvature-Only Function-Return Guard in K-FAC (Mistral-7B, M7_WOV7).

Hypothesis directly motivated by Iter 4 (Item M7-S3-Bal, 363d794):
  - Iter 4 decisively falsified the outer-scope frequency bias hypothesis: balancing Mix A scope
    training to exact 50/50 inner/outer and 50/50 return presence produced EXACT 0.0000 change on
    primary V:S3_scope_return (0.6250 -> 0.6250) while dipping alias_chain:B (-3.1 pp).
  - Why? None of the 14 curvature-guarded X_struct cells evaluates a function's return value, so
    the Fisher subspace governing "read the returned value from a called function" sits unguarded
    in the nullspace of F_mix.
  - Test: Keep Mix A training data BIT-FOR-BIT UNCHANGED (ZERO task training on return values!) and
    keep kfac_m7_wov7_bigchat_1024.pt (b6492f6d9e99) BIT-FOR-BIT UNCHANGED, adding ONE separate
    additive true-Fisher curvature guard term:
        L_kfac = mu_kfac * F_mix(dQ) + mu_ret * F_ret(dQ)
    where F_ret is accumulated (MC=2, answer position only) on 160 synthetic function-return prompts
    that are 100% disjoint in variable names, function names, query syntax (ZERO `assert`, ZERO `==`),
    AND Python function-body structures (4 distinct bodies: inner-distractor shadow, direct literal
    return, distinct local var return, default-arg shadow — none isomorphic to V:S3_scope_return!).
  - Separate additive Kronecker penalty avoids cross-term dilution (A_ret x G_chat) and cleanly
    tests whether curvature protection alone transfers out-of-surface to held-out V:S3_scope_return!
  - Supports both full-rank M7_WOV7 (--rank 0, default LR=1.5e-4) and rank-r factored Q-row
    (--rank r > 0), plus multi-seed (--seed 101/102/103) and configurable --mu-ret (default 250.0,
    matching X_struct's effective unmixed weight 0.353535^2 * 2000 = 250.0).

Safety invariants:
  - 300 W GPU cap, TF32=False, zero_text_stored=True, 0 paper/ edits, privacy-clean JSON (no hostnames).
  - Pre-train untouched accuracy gate (>= 0.90 pri & raw, mean P(29473) < 0.01, top1_29473 == 0.0).
  - Pre-train nullspace audit of F_ret on saved Iter 1 M7_WOV7@1000 delta + unit-norm probe delta.
  - Exact 0.0 pre-train zero-delta & grad-ckpt parity; exact 0.000e+00 Phase B fp32 ZERO_CONTROL;
    <128 MB residual VRAM check.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import keyword
import math
import os
import platform
import random
import re
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np

os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("TOKENIZERS_OFFLINE", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import run_exploratory_gap_census_and_teacher_aim_cuda as gc_mod  # noqa: E402
import run_exploratory_gemma4_e2b_it_audit_b_and_item_v_cuda as abv_mod  # noqa: E402
import run_exploratory_gemma4_e2b_it_g2_step2_train_cuda as old_s2  # noqa: E402
import run_exploratory_gemma4_e2b_it_item_kv14_frozen_key_alignment_cuda as kv14_mod  # noqa: E402
import run_exploratory_gemma4_e2b_it_item_w3s_small_dolly64_kfac_cuda as w3s_mod  # noqa: E402
import run_exploratory_gemma4_e2b_it_item_w_varied_surface_cuda as w_mod  # noqa: E402
import run_exploratory_mistral7b_it_item_m7_g1_gap_census_cuda as m7g1  # noqa: E402
import run_exploratory_mistral7b_it_item_m7_g2_3seed_option_a_cuda as opt_a  # noqa: E402
import run_exploratory_mistral7b_it_item_m7_g2_pilot_lr15_cuda as m7lr15  # noqa: E402
import run_exploratory_mistral7b_it_item_m7_g2_pilot_s101_wov7_cuda as m7p  # noqa: E402
import run_exploratory_mistral7b_it_item_m7_lora_r8_qrow_cuda as m7lora  # noqa: E402
import run_exploratory_mistral7b_it_item_m7_s3_bal_5050_cuda as m7bal  # noqa: E402


# ---------------------------------------------------------------------------
# Pinned Constants & 100% Disjoint Synthetic Function-Return Curvature Pools
# ---------------------------------------------------------------------------
SEED_RETGUARD_GEN = 20263011
SEED_RETGUARD_MC = 20263012
N_RETGUARD_ITEMS = 160  # 4 templates x 40 items (20 pri_space + 20 raw; 20 before + 20 after)
RETGUARD_MC_SAMPLES = m7p.KFAC_MC_SAMPLES  # 2

DEFAULT_MU_KFAC = m7lr15.LR15_MU  # 2000.0
DEFAULT_MU_RET = 250.0  # Matches X_struct's effective unmixed weight 0.353535^2 * 2000 = 250.0
DEFAULT_STEPS = m7lr15.LR15_STEPS  # 1000
EARLY_STEP = m7lr15.LR15_EARLY_STEP  # 500
WARMUP_STEPS = m7lr15.LR15_WARMUP  # 30
COSINE_MIN_MULT = m7lr15.LR15_COSINE_MIN_MULT  # 0.1
EXPECTED_KFAC_SHA_PREFIX = m7lr15.EXPECTED_KFAC_SHA_PREFIX  # "b6492f6d9e99"

# 100% disjoint from EXISTING_*, V_*, W_*, gc_mod.*, reserved words, and Python keywords!
RETGUARD_VARS: tuple[str, ...] = (
    "comet", "glyph", "nexus", "plinth", "prism", "quill",
    "rover", "shard", "spire", "vortex", "wedge", "zenith",
)
RETGUARD_FUNCS: tuple[str, ...] = (
    "emit_val", "fetch_num", "get_code", "grab_idx",
    "load_key", "pull_tag", "read_pin", "yield_id",
)
RETGUARD_OUT_VARS: tuple[str, ...] = ("res", "got", "arg_p")
RETGUARD_TEMPLATES: tuple[str, ...] = (
    "ret_val_res",     # Inner-distractor shadow + `res = <fn>()\n# Value of res: `
    "ret_print_out",   # Direct literal return + `print(<fn>())  # output: `
    "ret_eval_to",     # Distinct inner local var return + `# <fn>() evaluates to `
    "ret_got_digit",   # Default-arg shadow return + `got = <fn>()\n# Returned digit: `
)


def format_float_tag(prefix: str, val: float) -> str:
    return f"{prefix}{val:.2e}".replace("+", "").replace("-", "m").replace(".", "p")


def retguard_cache_dir() -> Path:
    return Path.home() / "systemone" / "saved_livesync_ckpts" / "mistral7b_it_item_m7_kfac_retguard"


def retguard_kfac_cache_path() -> Path:
    return retguard_cache_dir() / "kfac_retguard_160_m7_wov7.pt"


def run_ckpt_dir(rank: int, mu_ret: float, lr_peak: float, seed: int) -> Path:
    mr_tag = f"mr{int(round(mu_ret))}" if abs(mu_ret - round(mu_ret)) < 1e-6 else format_float_tag("mr", mu_ret)
    lr_tag = m7lora.format_lr_tag(lr_peak)
    r_tag = f"r{rank}" if rank > 0 else "full"
    return retguard_cache_dir() / f"m7_wov7_{r_tag}_{mr_tag}_{lr_tag}_s{seed}"


def default_report_path(rank: int, mu_ret: float, lr_peak: float, seed: int) -> Path:
    mr_tag = f"mr{int(round(mu_ret))}" if abs(mu_ret - round(mu_ret)) < 1e-6 else format_float_tag("mr", mu_ret)
    lr_tag = m7lora.format_lr_tag(lr_peak)
    r_tag = f"r{rank}" if rank > 0 else "full"
    return (
        SCRIPT_DIR.parent
        / "v4_reasoning_unlock"
        / f"exploratory_mistral7b_it_item_m7_kfac_retguard_{r_tag}_{mr_tag}_{lr_tag}_s{seed}_report.json"
    )


# ---------------------------------------------------------------------------
# Disjoint Synthetic Function-Return Curvature Pool Builder
# ---------------------------------------------------------------------------
def assert_retguard_pool_disjointness() -> dict[str, Any]:
    """Assert strict case-insensitive disjointness from ALL existing, Item V, Item W, and gc_mod pools."""
    all_forbidden_pools: dict[str, tuple[str, ...]] = {
        "EXISTING_ENTITY_POOL_24": abv_mod.EXISTING_ENTITY_POOL_24,
        "EXISTING_VARS_POOL_8": abv_mod.EXISTING_VARS_POOL_8,
        "EXISTING_SCOPE_FUNCS": abv_mod.EXISTING_SCOPE_FUNCS,
        "V_NAMES_MAIN": abv_mod.V_NAMES_MAIN,
        "V_NAMES_T2": abv_mod.V_NAMES_T2,
        "V_VARS": abv_mod.V_VARS,
        "V_FUNCS": abv_mod.V_FUNCS,
        "V_INNER_FUNCS": abv_mod.V_INNER_FUNCS,
        "V_T1_ROWS": abv_mod.V_T1_ROWS,
        "V_T3_ROWS": abv_mod.V_T3_ROWS,
        "W_ENTITIES": w_mod.W_ENTITIES,
        "W_VARS": w_mod.W_VARS,
        "W_BOX_VARS": w_mod.W_BOX_VARS,
        "W_DICT_KEYS": w_mod.W_DICT_KEYS,
        "W_FUNCS": w_mod.W_FUNCS,
        "W_SIB_FUNCS": w_mod.W_SIB_FUNCS,
        "W_ROW_LABELS": w_mod.W_ROW_LABELS,
        "W_TIME_TAGS": w_mod.W_TIME_TAGS,
        "W_SENT_ORDS": w_mod.W_SENT_ORDS,
        "RESERVED_WORDS": ("now", "day", "entity", "value", "Log", "Query", "Start"),
    }
    for attr in ("KEYS_POOL", "SVCS_POOL", "NAMES_8", "VARS_POOL", "OBJECTS_8", "COLORS_6", "DAYS_7", "STATUS_8"):
        if hasattr(gc_mod, attr):
            all_forbidden_pools[f"GC_{attr}"] = tuple(getattr(gc_mod, attr))

    forbidden_low = {str(s).lower() for tup in all_forbidden_pools.values() for s in tup}
    our_syms = list(RETGUARD_VARS) + list(RETGUARD_FUNCS) + list(RETGUARD_OUT_VARS)
    assert len(set(s.lower() for s in our_syms)) == len(our_syms), "Internal duplicate in RETGUARD symbols"
    for sym in our_syms:
        assert sym.isidentifier() and not keyword.iskeyword(sym), f"Invalid Python identifier: {sym}"
        assert sym.lower() not in forbidden_low, f"RETGUARD symbol overlaps forbidden pool: {sym}"
    return {
        "n_vars": len(RETGUARD_VARS),
        "n_funcs": len(RETGUARD_FUNCS),
        "n_out_vars": len(RETGUARD_OUT_VARS),
        "n_forbidden_symbols_checked": len(forbidden_low),
        "disjoint_ok": True,
    }


def _verify_python_return_exec(code_lines: list[str], fn: str, expected_digit: int) -> None:
    """Restricted Python exec() audit confirming every generated snippet returns the exact gold digit."""
    ns: dict[str, Any] = {}
    safe_builtins = {"print": lambda *a, **k: None}
    exec("\n".join(code_lines), {"__builtins__": safe_builtins}, ns)
    got = ns[fn]()
    assert got == expected_digit, f"Python exec mismatch for {fn}(): got {got}, expected {expected_digit}"


def build_retguard_160_pool(mtok: Any, tok_info: dict[str, Any]) -> dict[str, Any]:
    """Generate 160 disjoint synthetic function-return prompts (4 distinct Python bodies, 0 assert/==)."""
    disj_audit = assert_retguard_pool_disjointness()
    rng = random.Random(SEED_RETGUARD_GEN)
    d10 = tok_info["d10_tids"]
    sp_tid = int(tok_info["space_29473_tid"])
    bos_id = int(tok_info["bos_id"])

    seen_raw: set[str] = set()
    seqs: list[list[int]] = []
    gold_tids: list[int] = []
    comp_digits: list[int] = []
    forms: list[str] = []
    templates: list[str] = []

    n_per_tmpl = N_RETGUARD_ITEMS // len(RETGUARD_TEMPLATES)
    assert n_per_tmpl * len(RETGUARD_TEMPLATES) == N_RETGUARD_ITEMS and n_per_tmpl % 4 == 0

    for tmpl in RETGUARD_TEMPLATES:
        for i in range(n_per_tmpl):
            order = "before" if (i % 2 == 0) else "after"
            form = "pri_space" if ((i // 2) % 2 == 0) else "raw"
            while True:
                v_q, v_d = rng.sample(list(RETGUARD_VARS), 2)
                fn = rng.choice(RETGUARD_FUNCS)
                d_out, d_d1, d_in, d_d2 = rng.sample(list(range(1, 10)), 4)

                # Four genuinely distinct Python bodies (NONE isomorphic to V:S3_scope_return's 6-line body!)
                if tmpl == "ret_val_res":
                    # Body A: inner distractor assignment inside function, single outer assignment
                    def_blk = [f"def {fn}():", f"    {v_d} = {d_d1}", f"    {v_q} = {d_in}", f"    return {v_q}"]
                    outer_blk = [f"{v_q} = {d_out}"]
                    tail = [f"res = {fn}()", "# Value of res: "]
                elif tmpl == "ret_print_out":
                    # Body B: direct literal return (zero inner assignment), outer var + distractor
                    def_blk = [f"def {fn}():", f"    return {d_in}"]
                    outer_blk = [f"{v_q} = {d_out}", f"{v_d} = {d_d1}"]
                    tail = [f"print({fn}())  # output: "]
                elif tmpl == "ret_eval_to":
                    # Body C: distinct local variable returned while unrelated outer var sits outside
                    def_blk = [f"def {fn}():", f"    {v_d} = {d_in}", f"    return {v_d}"]
                    outer_blk = [f"{v_q} = {d_out}", f"{v_q} = {d_d2}"]
                    tail = [f"# {fn}() evaluates to "]
                else:
                    assert tmpl == "ret_got_digit"
                    # Body D: default-arg parameter + shadowed assignment + return
                    def_blk = [f"def {fn}(arg_p={d_d1}):", f"    {v_q} = {d_in}", f"    return {v_q}"]
                    outer_blk = [f"{v_q} = {d_out}"]
                    tail = [f"got = {fn}()", "# Returned digit: "]

                code_lines = (outer_blk + def_blk) if order == "before" else (def_blk + outer_blk)
                lines = code_lines + tail
                rp = "\n".join(lines)
                assert "assert" not in rp.lower() and "==" not in rp, "Syntax must stay disjoint from V:S3!"
                if rp not in seen_raw:
                    seen_raw.add(rp)
                    break

            _verify_python_return_exec(code_lines, fn, d_in)

            rendered = m7g1.render_mistral_forms(mtok, rp)
            txt, ids = rendered[form]
            add_sp = (form == "raw")
            if ids[0] != bos_id:
                ids = [bos_id] + list(ids)
            assert ids[0] == bos_id and ids[-1] == sp_tid, (tmpl, form, ids[:2], ids[-2:])
            for dig in range(0, 10):
                enc_cat = mtok.encode(txt + str(dig), add_special_tokens=add_sp)
                if enc_cat[0] != bos_id:
                    enc_cat = [bos_id] + list(enc_cat)
                assert enc_cat == ids + [d10[dig]], f"SP concat parity failed on {tmpl}/{form} digit {dig}"

            seqs.append(ids)
            gold_tids.append(int(d10[d_in]))
            comp_digits.append(d_out)
            forms.append(form)
            templates.append(tmpl)

    assert len(seqs) == N_RETGUARD_ITEMS
    assert sum(1 for f in forms if f == "pri_space") == N_RETGUARD_ITEMS // 2
    assert sum(1 for f in forms if f == "raw") == N_RETGUARD_ITEMS // 2

    # Hash ONLY token IDs & metadata (zero text stored anywhere in JSON!)
    h_ids = hashlib.sha256()
    for s, g, c, fm, tm in zip(seqs, gold_tids, comp_digits, forms, templates):
        h_ids.update(f"{fm}|{tm}|{g}|{c}|".encode("utf-8"))
        h_ids.update(np.asarray(s, dtype=np.int32).tobytes())
    pool_sha = h_ids.hexdigest()

    return {
        "seqs": seqs,
        "gold_tids": gold_tids,
        "comp_digits": comp_digits,
        "forms": forms,
        "templates": templates,
        "raw_prompts_set": seen_raw,
        "pool_sha256": pool_sha,
        "disjointness_audit": disj_audit,
    }


def _canonicalize_retguard_prompt(text: str) -> str:
    """Canonicalize ALL known entity/var/func/out-var identifiers and digits for template-overlap auditing."""
    all_vars = (
        set(abv_mod.EXISTING_VARS_POOL_8) | set(abv_mod.V_VARS)
        | set(w_mod.W_VARS) | set(w_mod.W_BOX_VARS)
        | set(RETGUARD_VARS) | set(RETGUARD_OUT_VARS)
    )
    all_fns = (
        set(abv_mod.EXISTING_SCOPE_FUNCS) | set(abv_mod.V_FUNCS) | set(abv_mod.V_INNER_FUNCS)
        | set(w_mod.W_FUNCS) | set(w_mod.W_SIB_FUNCS) | set(RETGUARD_FUNCS)
    )
    p_var = re.compile(r"\b(" + "|".join(map(re.escape, sorted(all_vars, key=len, reverse=True))) + r")\b")
    p_fn = re.compile(r"\b(" + "|".join(map(re.escape, sorted(all_fns, key=len, reverse=True))) + r")\b")
    s = p_fn.sub("<FN>", text)
    s = p_var.sub("<VAR>", s)
    s = re.sub(r"\b[0-9]\b", "<D>", s)
    return s


def verify_zero_overlap_with_eval_and_xstruct(ret_pool: dict[str, Any], cpu: dict[str, Any]) -> dict[str, Any]:
    """Assert zero token-ID overlap with eval/X_struct/Mix A AND zero raw/canonical overlap with Item V."""
    # 1. Exact token-sequence overlap against ALL eval records (every form), X_struct, and Mix A
    eval_seq_set: set[tuple[int, ...]] = set()
    for r in cpu["records"]:
        for k in ("ids_pri_space", "ids_raw", "ids_pri_colon", "ids_free"):
            v = r.get(k)
            if v is not None:
                eval_seq_set.add(tuple(v))
    ret_seq_set = {tuple(s) for s in ret_pool["seqs"]}
    xs_seq_set = {tuple(s) for s in cpu["xs_ids"]}
    tr_seq_set = {tuple(s) for s in cpu["tr_ids"]}
    assert len(ret_seq_set & eval_seq_set) == 0, "Token sequence overlap with eval records!"
    assert len(ret_seq_set & xs_seq_set) == 0, "Token sequence overlap with X_struct!"
    assert len(ret_seq_set & tr_seq_set) == 0, "Token sequence overlap with training Mix A!"

    # 2. Exact raw-string & canonicalized-template overlap against ALL Item V items (including V:S3!)
    v_items = abv_mod.generate_item_v_dataset(abv_mod.SEED_V_GEN, abv_mod.N_PER_CELL)
    v_raws = {str(it["raw_prompt"]) for it in v_items}
    v_canon = {_canonicalize_retguard_prompt(rp) for rp in v_raws}
    ret_raws = ret_pool["raw_prompts_set"]
    ret_canon = {_canonicalize_retguard_prompt(rp) for rp in ret_raws}
    assert len(ret_raws & v_raws) == 0, "Exact raw prompt overlap with Item V!"
    assert len(ret_canon & v_canon) == 0, "Canonicalized template overlap with Item V!"
    n_ret_canon = len(ret_canon)
    del v_items, v_raws, v_canon, ret_canon

    # Drop raw_prompts_set immediately so no prompt text remains resident in memory
    del ret_pool["raw_prompts_set"]

    return {
        "eval_seq_overlap": 0,
        "xstruct_seq_overlap": 0,
        "train_seq_overlap": 0,
        "item_v_raw_overlap": 0,
        "item_v_canonical_template_overlap": 0,
        "n_distinct_canonical_templates": n_ret_canon,
        "n_retguard_items": len(ret_pool["seqs"]),
        "n_pri_space": sum(1 for f in ret_pool["forms"] if f == "pri_space"),
        "n_raw": sum(1 for f in ret_pool["forms"] if f == "raw"),
        "pool_sha256": ret_pool["pool_sha256"],
    }


# ---------------------------------------------------------------------------
# Fast Single-Position Scoring on RETGUARD_160 (Untouched Gate & Post-Edit Check)
# ---------------------------------------------------------------------------
def eval_retguard_160(
    lm: Any,
    W_lm: Any,
    ret_pool: dict[str, Any],
    tok_info: dict[str, Any],
    dev: Any,
    batch_size: int = 16,
) -> dict[str, Any]:
    import torch
    import torch.nn.functional as F

    seqs = ret_pool["seqs"]
    g_tids = ret_pool["gold_tids"]
    c_digs = ret_pool["comp_digits"]
    forms = ret_pool["forms"]
    tmpls = ret_pool["templates"]
    d10 = tok_info["d10_tids"]
    sp_tid = int(tok_info["space_29473_tid"])

    n = len(seqs)
    hits_top1 = np.zeros(n, dtype=np.int32)
    hits_outer = np.zeros(n, dtype=np.int32)
    hits_sp = np.zeros(n, dtype=np.int32)
    p_sp_arr = np.zeros(n, dtype=np.float64)
    p_gold_arr = np.zeros(n, dtype=np.float64)

    with torch.inference_mode():
        for st in range(0, n, batch_size):
            ed = min(n, st + batch_size)
            b_seqs = seqs[st:ed]
            h_pre, cos, sin, ok_4d, lp = m7p._mistral_prefix_to_layer(lm, b_seqs, m7p.START_LAYER_M7, dev)
            h_out = m7p._mistral_forward_from_layer(lm, h_pre, cos, sin, ok_4d, m7p.START_LAYER_M7, use_checkpoint=False)
            hr = h_out[torch.arange(len(b_seqs), device=dev), lp, :]
            lg = F.linear(hr.to(W_lm.dtype), W_lm).float()
            pr = F.softmax(lg, dim=-1)
            top1 = lg.argmax(dim=-1).cpu().tolist()
            for j in range(len(b_seqs)):
                idx = st + j
                t1 = int(top1[j])
                hits_top1[idx] = 1 if t1 == int(g_tids[idx]) else 0
                hits_outer[idx] = 1 if t1 == int(d10[c_digs[idx]]) else 0
                hits_sp[idx] = 1 if t1 == sp_tid else 0
                p_sp_arr[idx] = float(pr[j, sp_tid].item())
                p_gold_arr[idx] = float(pr[j, int(g_tids[idx])].item())
            del h_pre, cos, sin, ok_4d, lp, h_out, hr, lg, pr

    pri_mask = np.array([f == "pri_space" for f in forms], dtype=bool)
    raw_mask = ~pri_mask
    by_template: dict[str, dict[str, Any]] = {}
    for tm in RETGUARD_TEMPLATES:
        tm_m = np.array([t == tm for t in tmpls], dtype=bool)
        by_template[tm] = {
            "acc_pri": round(float(hits_top1[tm_m & pri_mask].mean()), 6),
            "acc_raw": round(float(hits_top1[tm_m & raw_mask].mean()), 6),
            "mean_p_29473": float(f"{float(p_sp_arr[tm_m].mean()):.4e}"),
            "top1_29473_rate": round(float(hits_sp[tm_m].mean()), 6),
        }

    return {
        "n_total": n,
        "acc_all_top1": round(float(hits_top1.mean()), 6),
        "acc_pri_top1": round(float(hits_top1[pri_mask].mean()), 6),
        "acc_raw_top1": round(float(hits_top1[raw_mask].mean()), 6),
        "outer_err_pri": round(float(hits_outer[pri_mask].mean()), 6),
        "outer_err_raw": round(float(hits_outer[raw_mask].mean()), 6),
        "mean_p_gold_pri": round(float(p_gold_arr[pri_mask].mean()), 6),
        "mean_p_gold_raw": round(float(p_gold_arr[raw_mask].mean()), 6),
        "mean_p_29473_pri": float(f"{float(p_sp_arr[pri_mask].mean()):.4e}"),
        "mean_p_29473_raw": float(f"{float(p_sp_arr[raw_mask].mean()):.4e}"),
        "max_p_29473": float(f"{float(p_sp_arr.max()):.4e}"),
        "top1_29473_rate": round(float(hits_sp.mean()), 6),
        "by_template": by_template,
    }


# ---------------------------------------------------------------------------
# Build or Load Cached F_ret (A_ret, G_ret) + Pre-Train Nullspace Audit
# ---------------------------------------------------------------------------
def build_or_load_retguard_kfac(
    lm: Any,
    W_lm: Any,
    ret_pool: dict[str, Any],
    untouched_ret_stats: dict[str, Any],
    dev: Any,
) -> tuple[dict[int, Any], dict[tuple[int, int], Any], dict[str, Any], str]:
    import torch

    cache_path = retguard_kfac_cache_path()
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    if cache_path.is_file():
        pl = torch.load(cache_path, map_location="cpu", weights_only=False)
        # Never silently overwrite an existing cache on metadata mismatch — fail loudly!
        assert pl.get("pool_sha256") == ret_pool["pool_sha256"], (pl.get("pool_sha256"), ret_pool["pool_sha256"])
        assert int(pl.get("pos_cnt", -1)) == N_RETGUARD_ITEMS, pl.get("pos_cnt")
        assert int(pl.get("draw_cnt", -1)) == N_RETGUARD_ITEMS * RETGUARD_MC_SAMPLES, pl.get("draw_cnt")
        assert int(pl.get("seed_retguard_mc", -1)) == SEED_RETGUARD_MC, pl.get("seed_retguard_mc")
        assert pl.get("model_revision") == m7g1.EXPECTED_REV_MISTRAL, pl.get("model_revision")
        assert tuple((int(x[0]), int(x[1])) for x in pl["heads"]) == m7p.M7_WOV7_HEADS
        assert tuple(int(x) for x in pl["layers"]) == m7p.M7_WOV7_LAYERS
        A_ret = {int(k): v.float().cpu() for k, v in pl["A_ret"].items()}
        G_ret = {(int(k[0]), int(k[1])): v.float().cpu() for k, v in pl["G_ret"].items()}
        sha = old_s2.sha256_file(cache_path)
        meta = dict(pl["meta"])
        meta["loaded_from_cache"] = True
        return A_ret, G_ret, meta, sha

    print(
        f"[M7-KFAC-RetGuard] Accumulating true-Fisher F_ret on {N_RETGUARD_ITEMS} disjoint return prompts "
        f"(MC={RETGUARD_MC_SAMPLES})...",
        flush=True,
    )
    t_kf0 = time.time()
    gen_kf = torch.Generator(device=dev).manual_seed(SEED_RETGUARD_MC)

    def _sel_last(_st: int, b_seqs: list[list[int]]) -> tuple[list[int], list[int]]:
        return list(range(len(b_seqs))), [len(s) - 1 for s in b_seqs]

    A_f64, G_f64, pos_cnt, draw_cnt = m7p.accumulate_mistral_kfac_part(
        lm, W_lm, ret_pool["seqs"], _sel_last,
        m7p.M7_WOV7_HEADS, m7p.M7_WOV7_LAYERS, m7p.START_LAYER_M7,
        RETGUARD_MC_SAMPLES, gen_kf, dev, batch_size=8,
    )
    assert pos_cnt == N_RETGUARD_ITEMS and draw_cnt == N_RETGUARD_ITEMS * RETGUARD_MC_SAMPLES

    # Verify finiteness, positive trace, and PSD symmetry
    a_traces: dict[str, float] = {}
    g_traces: dict[str, float] = {}
    g_min_eigs: dict[str, float] = {}
    for li in m7p.M7_WOV7_LAYERS:
        assert torch.isfinite(A_f64[li]).all(), f"Non-finite A_ret at L{li}"
        tr_a = float(torch.trace(A_f64[li]).item())
        assert tr_a > 0.0, f"Non-positive trace A_ret at L{li}: {tr_a}"
        a_traces[f"L{li}"] = round(tr_a, 4)
    for (li, hi) in m7p.M7_WOV7_HEADS:
        hn = f"L{li}H{hi}"
        assert torch.isfinite(G_f64[(li, hi)]).all(), f"Non-finite G_ret at {hn}"
        eigs = torch.linalg.eigvalsh(G_f64[(li, hi)])
        me = float(eigs[0].item())
        tr_g = float(torch.trace(G_f64[(li, hi)]).item())
        assert me >= -1e-10 and tr_g > 0.0, f"Invalid G_ret on {hn}: min_eig={me}, trace={tr_g}"
        g_traces[hn] = float(f"{tr_g:.6e}")
        g_min_eigs[hn] = float(f"{me:.3e}")

    A_ret_f32 = {li: A_f64[li].to(torch.float32).cpu() for li in m7p.M7_WOV7_LAYERS}
    G_ret_f32 = {lh: G_f64[lh].to(torch.float32).cpu() for lh in m7p.M7_WOV7_HEADS}
    meta = {
        "loaded_from_cache": False,
        "pos_cnt": pos_cnt,
        "draw_cnt": draw_cnt,
        "mc_samples": RETGUARD_MC_SAMPLES,
        "seed_retguard_gen": SEED_RETGUARD_GEN,
        "seed_retguard_mc": SEED_RETGUARD_MC,
        "pool_sha256": ret_pool["pool_sha256"],
        "untouched_retguard_stats": untouched_ret_stats,
        "A_trace_by_layer": a_traces,
        "G_trace_by_head": g_traces,
        "G_min_eig_by_head": g_min_eigs,
        "build_elapsed_sec": round(time.time() - t_kf0, 2),
    }
    old_s2.atomic_torch_save(
        cache_path,
        {
            "pool_sha256": ret_pool["pool_sha256"],
            "pos_cnt": pos_cnt,
            "draw_cnt": draw_cnt,
            "seed_retguard_mc": SEED_RETGUARD_MC,
            "model_revision": m7g1.EXPECTED_REV_MISTRAL,
            "heads": [[l, h] for (l, h) in m7p.M7_WOV7_HEADS],
            "layers": list(m7p.M7_WOV7_LAYERS),
            "A_ret": A_ret_f32,
            "G_ret": G_ret_f32,
            "meta": meta,
        },
    )
    sha = old_s2.sha256_file(cache_path)
    del A_f64, G_f64
    return A_ret_f32, G_ret_f32, meta, sha


def eval_ret_kfac_cpu(
    dq_map: dict[tuple[int, int], Any],
    A_ret_cpu_f32: dict[int, Any],
    G_ret_cpu_f32: dict[tuple[int, int], Any],
    heads: tuple[tuple[int, int], ...],
) -> tuple[float, dict[str, float]]:
    import torch

    with torch.no_grad():
        tot = 0.0
        per_h: dict[str, float] = {}
        for (li, hi) in heads:
            dt = dq_map[(li, hi)].detach().cpu().float()
            val = float(m7p.kfac_quad_penalty(dt, G_ret_cpu_f32[(li, hi)], A_ret_cpu_f32[li]).item())
            tot += val
            per_h[f"L{li}H{hi}"] = float(f"{val:.6e}")
    return float(f"{tot:.6e}"), per_h


def run_nullspace_intrusion_audit(
    A_mix_cpu_f32: dict[int, Any],
    G_mix_cpu_f32: dict[tuple[int, int], Any],
    A_parts_cpu_f32: dict[str, dict[int, Any]],
    G_parts_cpu_f32: dict[str, dict[tuple[int, int], Any]],
    A_ret_cpu_f32: dict[int, Any],
    G_ret_cpu_f32: dict[tuple[int, int], Any],
    mu_ret: float,
) -> dict[str, Any]:
    """Compare F_ret vs F_xstruct/F_chat on (a) step-0 unit-norm probe AND (b) saved Iter 1 M7_WOV7@1000 delta!"""
    import torch

    rng_pr = np.random.default_rng(m7p.SEED_M7_PROBE)
    probe_dq: dict[tuple[int, int], Any] = {}
    for lh in m7p.M7_WOV7_HEADS:
        z = rng_pr.standard_normal((m7g1.MISTRAL_HEAD_DIM, m7g1.MISTRAL_HIDDEN_SIZE))
        z = z / np.linalg.norm(z) / math.sqrt(float(len(m7p.M7_WOV7_HEADS)))
        probe_dq[lh] = torch.tensor(z, dtype=torch.float32)

    pr_bd = m7p.eval_kfac_breakdown(probe_dq, A_mix_cpu_f32, G_mix_cpu_f32, A_parts_cpu_f32, G_parts_cpu_f32, m7p.M7_WOV7_HEADS)
    pr_ret, pr_ret_h = eval_ret_kfac_cpu(probe_dq, A_ret_cpu_f32, G_ret_cpu_f32, m7p.M7_WOV7_HEADS)

    out: dict[str, Any] = {
        "unit_probe_delta": {
            "fp_mix": pr_bd["fpen_mixed_total"],
            "fp_xstruct_raw": pr_bd["fpen_by_part_raw"]["xstruct"],
            "fp_chat_raw": pr_bd["fpen_by_part_raw"]["chat"],
            "fp_ret_raw": pr_ret,
            "ratio_ret_to_xstruct_raw": round(pr_ret / max(1e-30, float(pr_bd["fpen_by_part_raw"]["xstruct"])), 4),
            "ratio_mu_ret_to_mu_mix": round((mu_ret * pr_ret) / max(1e-30, DEFAULT_MU_KFAC * float(pr_bd["fpen_mixed_total"])), 4),
            "per_head_fp_ret_raw": pr_ret_h,
        }
    }

    # Check saved Iter 1 full-rank M7_WOV7@1000 (1468ad5) in m7p.default_ckpt_dir()!
    iter1_ckpt = m7p.default_ckpt_dir() / "m7_wov7_s101_lr15_step1000.pt"
    if iter1_ckpt.is_file():
        dq_it1 = m7lr15.load_saved_dq_ckpt(iter1_ckpt, m7p.M7_WOV7_HEADS)
        it1_bd = m7p.eval_kfac_breakdown(dq_it1, A_mix_cpu_f32, G_mix_cpu_f32, A_parts_cpu_f32, G_parts_cpu_f32, m7p.M7_WOV7_HEADS)
        it1_ret, it1_ret_h = eval_ret_kfac_cpu(dq_it1, A_ret_cpu_f32, G_ret_cpu_f32, m7p.M7_WOV7_HEADS)
        out["iter1_unguarded_m7_wov7_step1000"] = {
            "ckpt_sha256": old_s2.sha256_file(iter1_ckpt),
            "fp_mix": it1_bd["fpen_mixed_total"],
            "fp_xstruct_raw": it1_bd["fpen_by_part_raw"]["xstruct"],
            "fp_chat_raw": it1_bd["fpen_by_part_raw"]["chat"],
            "fp_ret_raw": it1_ret,
            "ratio_ret_to_xstruct_raw": round(it1_ret / max(1e-30, float(it1_bd["fpen_by_part_raw"]["xstruct"])), 4),
            "mu_ret_times_fp_ret": round(mu_ret * it1_ret, 5),
            "per_head_fp_ret_raw": it1_ret_h,
        }
    return out


# ---------------------------------------------------------------------------
# Dedicated Resume Check & Training (Supports rank == 0 full-rank OR rank > 0)
# ---------------------------------------------------------------------------
def try_resume_retguard_ckpts(
    ckpt_500_path: Path,
    ckpt_1000_path: Path,
    heads: tuple[tuple[int, int], ...],
    seed: int,
    rng_seed: int,
    arm_tag: str,
    rank: int,
    lr_peak: float,
    mu_kfac: float,
    mu_ret: float,
    base_kfac_sha: str,
    retguard_kfac_sha: str,
) -> tuple[dict[tuple[int, int], Any], dict[tuple[int, int], Any], dict[str, Any]] | None:
    import torch

    if not (ckpt_500_path.is_file() and ckpt_1000_path.is_file()):
        return None
    loaded = []
    for p, exp_step in ((ckpt_500_path, EARLY_STEP), (ckpt_1000_path, DEFAULT_STEPS)):
        pl = torch.load(p, map_location="cpu", weights_only=False)
        assert pl.get("arm") == arm_tag, (pl.get("arm"), arm_tag)
        assert int(pl.get("seed", -1)) == int(seed), (pl.get("seed"), seed)
        assert int(pl.get("rng_seed", -1)) == int(rng_seed), (pl.get("rng_seed"), rng_seed)
        assert int(pl.get("step", -1)) == int(exp_step), (pl.get("step"), exp_step)
        assert int(pl.get("rank", -1)) == int(rank), (pl.get("rank"), rank)
        assert abs(float(pl.get("lr_peak", -1.0)) - float(lr_peak)) <= 1e-12
        assert abs(float(pl.get("mu_kfac", -1.0)) - float(mu_kfac)) <= 1e-12
        assert abs(float(pl.get("mu_ret", -1.0)) - float(mu_ret)) <= 1e-12
        assert pl.get("base_kfac_sha256") == base_kfac_sha
        assert pl.get("retguard_kfac_sha256") == retguard_kfac_sha
        got_heads = tuple((int(x[0]), int(x[1])) for x in pl["heads"])
        assert got_heads == tuple(heads)
        dq = {(l, h): pl["dq"][f"{l}:{h}"].detach().cpu().float().clone() for (l, h) in heads}
        for lh, mat in dq.items():
            assert tuple(mat.shape) == (m7g1.MISTRAL_HEAD_DIM, m7g1.MISTRAL_HIDDEN_SIZE), (lh, mat.shape)
        loaded.append((dq, pl))
    dq_500, _ = loaded[0]
    dq_1000, pl1000 = loaded[1]
    if rank > 0:
        m7lora.verify_exact_rank_le_r(dq_500, rank)
        m7lora.verify_exact_rank_le_r(dq_1000, rank)
    expected_params = (
        len(heads) * (m7g1.MISTRAL_HEAD_DIM * rank + rank * m7g1.MISTRAL_HIDDEN_SIZE)
        if rank > 0
        else m7p.EXPECTED_M7_WOV7_PARAMS
    )
    info = {
        "arm": arm_tag,
        "seed": seed,
        "rng_seed": rng_seed,
        "rank": rank,
        "n_trainable_params": expected_params,
        "lr_peak": lr_peak,
        "mu_kfac": mu_kfac,
        "mu_ret": mu_ret,
        "resumed_from_verified_ckpts": True,
        "step500_ckpt_sha256": old_s2.sha256_file(ckpt_500_path),
        "step1000_ckpt_sha256": old_s2.sha256_file(ckpt_1000_path),
        "history": list(pl1000.get("history", [])),
    }
    return dq_500, dq_1000, info


def train_one_seed_retguard(
    lm: Any,
    W_lm: Any,
    heads: tuple[tuple[int, int], ...],
    layers: tuple[int, ...],
    rank: int,
    lr_peak: float,
    mu_kfac: float,
    mu_ret: float,
    A_mix_cpu_f32: dict[int, Any],
    G_mix_cpu_f32: dict[tuple[int, int], Any],
    A_parts_cpu_f32: dict[str, dict[int, Any]],
    G_parts_cpu_f32: dict[str, dict[tuple[int, int], Any]],
    A_ret_cpu_f32: dict[int, Any],
    G_ret_cpu_f32: dict[tuple[int, int], Any],
    base_kfac_sha: str,
    retguard_kfac_sha: str,
    tr_ids: list[list[int]],
    tr_ans: list[int],
    seed: int,
    rng_seed: int,
    ckpt_500_path: Path,
    ckpt_1000_path: Path,
    arm_tag: str,
    dev: Any,
) -> tuple[dict[tuple[int, int], Any], dict[tuple[int, int], Any], dict[str, Any]]:
    import torch
    import torch.nn.functional as F

    A_mix_gpu = {li: A_mix_cpu_f32[li].to(dev) for li in layers}
    G_mix_gpu = {lh: G_mix_cpu_f32[lh].to(dev) for lh in heads}
    A_ret_gpu = {li: A_ret_cpu_f32[li].to(dev) for li in layers}
    G_ret_gpu = {lh: G_ret_cpu_f32[lh].to(dev) for lh in heads}

    n_tr = len(tr_ids)
    torch.manual_seed(rng_seed)
    rng = np.random.default_rng(rng_seed)
    lk_perm = rng.permutation(n_tr)
    lk_ptr = 0

    train_hist: list[dict[str, Any]] = []
    dq_500: dict[tuple[int, int], Any] = {}
    dq_1000: dict[tuple[int, int], Any] = {}
    t_tr0 = time.time()
    torch.cuda.reset_peak_memory_stats(dev)

    patch_cm = (
        m7lora.sparse_mistral_qrow_lowrank_patch(lm, heads, rank, init_seed=rng_seed + m7lora.SEED_LORA_INIT_OFFSET, dev=dev)
        if rank > 0
        else m7p.sparse_mistral_qrow_patch(lm, heads, dev)
    )
    expected_params = (
        len(heads) * (m7g1.MISTRAL_HEAD_DIM * rank + rank * m7g1.MISTRAL_HIDDEN_SIZE)
        if rank > 0
        else m7p.EXPECTED_M7_WOV7_PARAMS
    )

    with patch_cm as sp:
        n_params = sum(int(p.numel()) for p in sp["params"])
        assert n_params == expected_params, (n_params, expected_params)

        def _get_dq_gpu() -> dict[tuple[int, int], Any]:
            return sp["materialize_dq"]() if rank > 0 else sp["dq"]

        # 1. Exact 0.0 zero-delta gate
        h_p0, cos0, sin0, ok0, lp0 = m7p._mistral_prefix_to_layer(lm, tr_ids[:2], m7p.START_LAYER_M7, dev)
        with torch.inference_mode():
            sp["enabled"] = False
            o0 = m7p._mistral_forward_from_layer(lm, h_p0, cos0, sin0, ok0, m7p.START_LAYER_M7, use_checkpoint=False)
            sp["enabled"] = True
            o1 = m7p._mistral_forward_from_layer(lm, h_p0, cos0, sin0, ok0, m7p.START_LAYER_M7, use_checkpoint=False)
            assert float((o1 - o0).abs().max().item()) == 0.0

        # 2. Gradient-checkpointing parity on ALL trainable params
        if rank > 0:
            with torch.no_grad():
                for pB in sp["B"].values():
                    pB.fill_(1e-3)
        ans0 = torch.tensor(tr_ans[:2], dtype=torch.long, device=dev)
        o_nc = m7p._mistral_forward_from_layer(lm, h_p0, cos0, sin0, ok0, m7p.START_LAYER_M7, use_checkpoint=False)
        l_nc = F.cross_entropy(F.linear(o_nc[torch.arange(2, device=dev), lp0, :].to(W_lm.dtype), W_lm).float(), ans0)
        g_nc = torch.autograd.grad(l_nc, sp["params"])
        o_ck = m7p._mistral_forward_from_layer(lm, h_p0, cos0, sin0, ok0, m7p.START_LAYER_M7, use_checkpoint=True)
        l_ck = F.cross_entropy(F.linear(o_ck[torch.arange(2, device=dev), lp0, :].to(W_lm.dtype), W_lm).float(), ans0)
        g_ck = torch.autograd.grad(l_ck, sp["params"])
        max_gdiff = max(float((a - b).abs().max().item()) for a, b in zip(g_nc, g_ck))
        assert all(float(g.abs().max().item()) > 0.0 for g in g_ck) and max_gdiff <= 1e-4, max_gdiff
        if rank > 0:
            with torch.no_grad():
                for pB in sp["B"].values():
                    pB.zero_()
        del h_p0, cos0, sin0, ok0, lp0, o0, o1, ans0, o_nc, l_nc, g_nc, o_ck, l_ck, g_ck

        opt = torch.optim.AdamW(sp["params"], lr=lr_peak, weight_decay=m7p.PILOT_WEIGHT_DECAY)
        for step in range(1, DEFAULT_STEPS + 1):
            cur_lr = m7lr15.cosine_lr_custom(step, DEFAULT_STEPS, lr_peak, WARMUP_STEPS, COSINE_MIN_MULT)
            for pg in opt.param_groups:
                pg["lr"] = cur_lr
            opt.zero_grad(set_to_none=True)
            s_ce = 0.0
            for _ga in range(m7p.PILOT_GRAD_ACCUM):
                if lk_ptr + m7p.PILOT_LOOKUP_MB > n_tr:
                    lk_perm = rng.permutation(n_tr)
                    lk_ptr = 0
                b_ix = lk_perm[lk_ptr : lk_ptr + m7p.PILOT_LOOKUP_MB]
                lk_ptr += m7p.PILOT_LOOKUP_MB
                b_seqs = [tr_ids[int(j)] for j in b_ix]
                b_ans = torch.tensor([tr_ans[int(j)] for j in b_ix], dtype=torch.long, device=dev)
                h_pre, cos, sin, ok_4d, lp = m7p._mistral_prefix_to_layer(lm, b_seqs, m7p.START_LAYER_M7, dev)
                h_out = m7p._mistral_forward_from_layer(lm, h_pre, cos, sin, ok_4d, m7p.START_LAYER_M7, use_checkpoint=True)
                logits = F.linear(h_out[torch.arange(len(b_seqs), device=dev), lp, :].to(W_lm.dtype), W_lm).float()
                ce = F.cross_entropy(logits, b_ans)
                (ce / float(m7p.PILOT_GRAD_ACCUM)).backward()
                s_ce += float(ce.item()) / float(m7p.PILOT_GRAD_ACCUM)
                del h_pre, cos, sin, ok_4d, lp, h_out, logits, ce

            # Additive curvature penalty: mu_kfac * F_mix + mu_ret * F_ret (zero cross-term dilution!)
            dq_cur = _get_dq_gpu()
            fpen_mix = torch.zeros((), dtype=torch.float32, device=dev)
            fpen_ret = torch.zeros((), dtype=torch.float32, device=dev)
            for (li, hi) in heads:
                fpen_mix = fpen_mix + m7p.kfac_quad_penalty(dq_cur[(li, hi)], G_mix_gpu[(li, hi)], A_mix_gpu[li])
                if mu_ret > 0.0:
                    fpen_ret = fpen_ret + m7p.kfac_quad_penalty(dq_cur[(li, hi)], G_ret_gpu[(li, hi)], A_ret_gpu[li])
            fpen_mix_pre = float(fpen_mix.item())
            fpen_ret_pre = float(fpen_ret.item())
            (float(mu_kfac) * fpen_mix + float(mu_ret) * fpen_ret).backward()
            del dq_cur, fpen_mix, fpen_ret
            gnorm = float(torch.nn.utils.clip_grad_norm_(sp["params"], m7p.PILOT_GRAD_CLIP).item())
            assert math.isfinite(s_ce) and math.isfinite(fpen_mix_pre) and math.isfinite(fpen_ret_pre) and math.isfinite(gnorm)
            opt.step()

            if step in (1, 50, 100, 250, 500, 700, 1000):
                with torch.no_grad():
                    dq_now = _get_dq_gpu()
                    dq_snap = {lh: dq_now[lh].detach().cpu().float() for lh in heads}
                bd = m7p.eval_kfac_breakdown(dq_snap, A_mix_cpu_f32, G_mix_cpu_f32, A_parts_cpu_f32, G_parts_cpu_f32, heads)
                fp_ret_post, _ = eval_ret_kfac_cpu(dq_snap, A_ret_cpu_f32, G_ret_cpu_f32, heads)
                row = {
                    "step": step,
                    "lr": round(cur_lr, 8),
                    "loss_ce": round(s_ce, 5),
                    "mu_mix_fpen_pre": round(float(mu_kfac) * fpen_mix_pre, 5),
                    "mu_ret_fpen_pre": round(float(mu_ret) * fpen_ret_pre, 5),
                    "fp_mix": float(f"{float(bd['fpen_mixed_total']):.6e}"),
                    "fp_ret_raw": fp_ret_post,
                    "fp_xstruct_raw": float(f"{float(bd['fpen_by_part_raw']['xstruct']):.6e}"),
                    "fp_chat_raw": float(f"{float(bd['fpen_by_part_raw']['chat']):.6e}"),
                    "fp_wt2_raw": float(f"{float(bd['fpen_by_part_raw']['wt2']):.6e}"),
                    "dq_l2": round(float(bd["delta_l2"]), 5),
                    "gnorm_raw": round(gnorm, 4),
                }
                train_hist.append(row)
                print(
                    f"    [{arm_tag} s{seed} step {step:4d}] ce={s_ce:.4f} mu_mix={row['mu_mix_fpen_pre']:.4f} "
                    f"mu_ret={row['mu_ret_fpen_pre']:.4f} fp_ret={fp_ret_post:.2e} ||dQ||={bd['delta_l2']:.3f} gnorm={gnorm:.1f}",
                    flush=True,
                )

            if step == EARLY_STEP:
                with torch.no_grad():
                    dq_now = _get_dq_gpu()
                    dq_500 = {lh: dq_now[lh].detach().cpu().float().clone() for lh in heads}
                old_s2.atomic_torch_save(
                    ckpt_500_path,
                    {
                        "arm": arm_tag, "seed": seed, "rng_seed": rng_seed, "step": EARLY_STEP,
                        "rank": rank, "lr_peak": lr_peak, "mu_kfac": mu_kfac, "mu_ret": mu_ret,
                        "base_kfac_sha256": base_kfac_sha, "retguard_kfac_sha256": retguard_kfac_sha,
                        "heads": [[l, h] for (l, h) in heads],
                        "dq": {f"{l}:{h}": v for (l, h), v in dq_500.items()},
                    },
                )
            elif step == DEFAULT_STEPS:
                with torch.no_grad():
                    dq_now = _get_dq_gpu()
                    dq_1000 = {lh: dq_now[lh].detach().cpu().float().clone() for lh in heads}
                    pl_1000: dict[str, Any] = {
                        "arm": arm_tag, "seed": seed, "rng_seed": rng_seed, "step": DEFAULT_STEPS,
                        "rank": rank, "lr_peak": lr_peak, "mu_kfac": mu_kfac, "mu_ret": mu_ret,
                        "base_kfac_sha256": base_kfac_sha, "retguard_kfac_sha256": retguard_kfac_sha,
                        "heads": [[l, h] for (l, h) in heads],
                        "dq": {f"{l}:{h}": v for (l, h), v in dq_1000.items()},
                        "history": train_hist,
                    }
                    if rank > 0:
                        pl_1000["B"] = {f"{l}:{h}": sp["B"][(l, h)].detach().cpu().float().clone() for (l, h) in heads}
                        pl_1000["A"] = {f"{l}:{h}": sp["A"][(l, h)].detach().cpu().float().clone() for (l, h) in heads}
                old_s2.atomic_torch_save(ckpt_1000_path, pl_1000)
        del opt

    del A_mix_gpu, G_mix_gpu, A_ret_gpu, G_ret_gpu, sp
    gc.collect()
    torch.cuda.empty_cache()
    peak_gb = round(float(torch.cuda.max_memory_allocated(dev)) / (1024.0 ** 3), 2)
    if rank > 0:
        m7lora.verify_exact_rank_le_r(dq_500, rank)
        m7lora.verify_exact_rank_le_r(dq_1000, rank)
    info = {
        "arm": arm_tag, "seed": seed, "rng_seed": rng_seed, "rank": rank,
        "n_trainable_params": expected_params,
        "lr_peak": lr_peak, "mu_kfac": mu_kfac, "mu_ret": mu_ret,
        "resumed_from_verified_ckpts": False,
        "grad_ckpt_max_diff": float(f"{max_gdiff:.3e}"),
        "train_elapsed_sec": round(time.time() - t_tr0, 2),
        "train_peak_vram_gb": peak_gb,
        "step500_ckpt_sha256": old_s2.sha256_file(ckpt_500_path),
        "step1000_ckpt_sha256": old_s2.sha256_file(ckpt_1000_path),
        "history": train_hist,
    }
    return dq_500, dq_1000, info


# ---------------------------------------------------------------------------
# CPU Self-Test (--mode self_test)
# ---------------------------------------------------------------------------
def run_self_test(rank: int, mu_ret: float, lr_peak: float, seed: int, report_path: Path) -> None:
    import torch
    from transformers import AutoTokenizer

    assert 0 <= rank <= m7g1.MISTRAL_HEAD_DIM and seed in opt_a.TRAIN_RNG_BY_SEED
    assert math.isfinite(mu_ret) and mu_ret >= 0.0 and math.isfinite(lr_peak) and lr_peak > 0.0
    assert "paper" not in report_path.resolve().parts, "HARD_BLOCK: zero paper/ writes allowed!"
    kv14_mod._assert_no_privacy_leak(Path(__file__).read_text(encoding="utf-8"), "self_script")
    w3s_mod.assert_gpu_power_cap_le_300w(300.01)

    # 1. Pool disjointness + Python exec() + tokenizer SP concat parity + zero eval/X_struct/train/Item-V overlap
    snap = m7g1.mistral_snapshot_dir()
    mtok = AutoTokenizer.from_pretrained(str(snap), local_files_only=True)
    tok_info = m7g1.verify_mistral_tokenizer_hygiene(mtok)
    ret_pool = build_retguard_160_pool(mtok, tok_info)
    cpu = m7p.build_all_option_c_cpu_inputs(mtok, tok_info)
    ov = verify_zero_overlap_with_eval_and_xstruct(ret_pool, cpu)
    assert ov["eval_seq_overlap"] == 0 and ov["xstruct_seq_overlap"] == 0 and ov["train_seq_overlap"] == 0
    assert ov["item_v_raw_overlap"] == 0 and ov["item_v_canonical_template_overlap"] == 0
    assert "raw_prompts_set" not in ret_pool

    # 2. Exact additive K-FAC autograd parity for BOTH full-rank dW AND factored B @ A!
    hd, d_small, r_t = 16, 24, 4
    Gm = torch.randn((hd, hd)) * 0.05; Gm = 0.5 * (Gm + Gm.t())
    Am = torch.randn((d_small, d_small)) * 0.05; Am = 0.5 * (Am + Am.t())
    Gr = torch.randn((hd, hd)) * 0.05; Gr = 0.5 * (Gr + Gr.t())
    Ar = torch.randn((d_small, d_small)) * 0.05; Ar = 0.5 * (Ar + Ar.t())
    dW = torch.nn.Parameter(torch.randn((hd, d_small)) * 0.1)
    loss_a = 2000.0 * m7p.kfac_quad_penalty(dW, Gm, Am) + mu_ret * m7p.kfac_quad_penalty(dW, Gr, Ar)
    (gW,) = torch.autograd.grad(loss_a, (dW,))
    exp_gW = 2000.0 * (Gm @ dW.detach() @ Am) + mu_ret * (Gr @ dW.detach() @ Ar)
    assert float((gW - exp_gW).abs().max().item()) <= 1e-3

    Bp = torch.nn.Parameter(torch.randn((hd, r_t)) * 0.1)
    Ap = torch.nn.Parameter(torch.randn((r_t, d_small)) * 0.1)
    dBA = torch.matmul(Bp, Ap)
    loss_ba = 2000.0 * m7p.kfac_quad_penalty(dBA, Gm, Am) + mu_ret * m7p.kfac_quad_penalty(dBA, Gr, Ar)
    gB, gA = torch.autograd.grad(loss_ba, (Bp, Ap))
    d_det = dBA.detach()
    exp_g_d = 2000.0 * (Gm @ d_det @ Am) + mu_ret * (Gr @ d_det @ Ar)
    assert float((gB - exp_g_d @ Ap.detach().t()).abs().max().item()) <= 1e-3
    assert float((gA - Bp.detach().t() @ exp_g_d).abs().max().item()) <= 1e-3

    # 3. Cached base K-FAC + live run_nullspace_intrusion_audit() + upstream report keys
    kfac_path = m7p.default_ckpt_dir() / "kfac_m7_wov7_bigchat_1024.pt"
    kfac_sha = old_s2.sha256_file(kfac_path)
    assert kfac_path.is_file() and kfac_sha.startswith(EXPECTED_KFAC_SHA_PREFIX)
    kf = torch.load(kfac_path, map_location="cpu", weights_only=False)
    A_mix_c = {int(k): v.float() for k, v in kf["A_mix"].items()}
    G_mix_c = {(int(k[0]), int(k[1])): v.float() for k, v in kf["G_mix"].items()}
    A_parts_c = {pk: {int(k): v.float() for k, v in pv.items()} for pk, pv in kf["A_parts"].items()}
    G_parts_c = {pk: {(int(k[0]), int(k[1])): v.float() for k, v in pv.items()} for pk, pv in kf["G_parts"].items()}
    audit_st = run_nullspace_intrusion_audit(
        A_mix_c, G_mix_c, A_parts_c, G_parts_c,
        A_parts_c["xstruct"], G_parts_c["xstruct"], mu_ret,
    )
    assert "unit_probe_delta" in audit_st and "iter1_unguarded_m7_wov7_step1000" in audit_st
    del kf, A_mix_c, G_mix_c, A_parts_c, G_parts_c

    ref_lr15 = json.loads(m7lr15.default_report_path().read_text(encoding="utf-8"))
    kl_blk = ref_lr15["fp32_stream_kl_evals"]["M7_WOV7_lr15_step1000"]
    assert float(kl_blk["chat50_fp32"]["kl_full_32"]) > 0.0 and float(kl_blk["kd_fresh_fp32"]["kl_full_32"]) > 0.0
    ref_3e4 = json.loads(m7p.default_report_path().read_text(encoding="utf-8"))
    assert len(str(ref_3e4["datasets_and_kfac"]["kd_fresh_gen_stats"]["replies_tok_ids_sha256"])) == 64

    # 4. Dedicated resume guard (accepts exact match, rejects mismatched mu_ret / sha / base_sha / shape)
    synth_dq = {lh: torch.zeros((m7g1.MISTRAL_HEAD_DIM, m7g1.MISTRAL_HIDDEN_SIZE), dtype=torch.float32) for lh in m7p.M7_WOV7_HEADS}
    with tempfile.TemporaryDirectory() as td:
        p5, p10 = Path(td) / "s500.pt", Path(td) / "s1000.pt"
        for tp, stp in ((p5, EARLY_STEP), (p10, DEFAULT_STEPS)):
            torch.save(
                {
                    "arm": "TEST", "seed": seed, "rng_seed": opt_a.TRAIN_RNG_BY_SEED[seed], "step": stp,
                    "rank": rank, "lr_peak": lr_peak, "mu_kfac": DEFAULT_MU_KFAC, "mu_ret": mu_ret,
                    "base_kfac_sha256": kfac_sha, "retguard_kfac_sha256": "abc123",
                    "heads": [[l, h] for (l, h) in m7p.M7_WOV7_HEADS],
                    "dq": {f"{l}:{h}": synth_dq[(l, h)] for (l, h) in m7p.M7_WOV7_HEADS}, "history": [],
                },
                tp,
            )
        ok_r = try_resume_retguard_ckpts(
            p5, p10, m7p.M7_WOV7_HEADS, seed, opt_a.TRAIN_RNG_BY_SEED[seed], "TEST",
            rank, lr_peak, DEFAULT_MU_KFAC, mu_ret, kfac_sha, "abc123",
        )
        assert ok_r is not None and ok_r[2]["n_trainable_params"] > 0
        for bad_mr, bad_bsha, bad_rsha in ((mu_ret + 10.0, kfac_sha, "abc123"), (mu_ret, "bad", "abc123"), (mu_ret, kfac_sha, "wrong")):
            caught = False
            try:
                try_resume_retguard_ckpts(
                    p5, p10, m7p.M7_WOV7_HEADS, seed, opt_a.TRAIN_RNG_BY_SEED[seed], "TEST",
                    rank, lr_peak, DEFAULT_MU_KFAC, bad_mr, bad_bsha, bad_rsha,
                )
            except AssertionError:
                caught = True
            assert caught

    print(
        f"SELF_TEST_OK: Item M7-KFAC-RetGuard (rank={rank}, mu_ret={mu_ret}, lr={lr_peak:.1e}, s{seed}) | "
        f"RETGUARD_160 disjoint (0 eval/X_struct/train/Item-V raw+canon overlap, 4 bodies exec-verified, "
        f"160/160 SP parity, sha={ret_pool['pool_sha256'][:12]}) | full+lowrank K-FAC autograd, nullspace audit & "
        f"resume guard verified | power<=300W | privacy clean.",
        flush=True,
    )


# ---------------------------------------------------------------------------
# Main Run (--mode run)
# ---------------------------------------------------------------------------
def run_all(rank: int, mu_ret: float, lr_peak: float, seed: int, report_path: Path) -> None:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    t0 = time.time()
    assert 0 <= rank <= m7g1.MISTRAL_HEAD_DIM and seed in opt_a.TRAIN_RNG_BY_SEED
    assert math.isfinite(mu_ret) and mu_ret >= 0.0 and math.isfinite(lr_peak) and lr_peak > 0.0
    assert platform.system() == "Linux" and torch.cuda.is_available()
    assert "paper" not in report_path.resolve().parts, "HARD_BLOCK: zero paper/ writes allowed!"
    pwr_cap = w3s_mod.assert_gpu_power_cap_le_300w(300.01)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    assert not torch.backends.cuda.matmul.allow_tf32 and not torch.backends.cudnn.allow_tf32

    kfac_path = m7p.default_ckpt_dir() / "kfac_m7_wov7_bigchat_1024.pt"
    kfac_sha = old_s2.sha256_file(kfac_path)
    assert kfac_sha.startswith(EXPECTED_KFAC_SHA_PREFIX)
    kf_payload = torch.load(kfac_path, map_location="cpu", weights_only=False)
    A_mix_cpu_f32 = {int(k): v.float().cpu() for k, v in kf_payload["A_mix"].items()}
    G_mix_cpu_f32 = {(int(k[0]), int(k[1])): v.float().cpu() for k, v in kf_payload["G_mix"].items()}
    A_parts_cpu_f32 = {pk: {int(k): v.float().cpu() for k, v in pv.items()} for pk, pv in kf_payload["A_parts"].items()}
    G_parts_cpu_f32 = {pk: {(int(k[0]), int(k[1])): v.float().cpu() for k, v in pv.items()} for pk, pv in kf_payload["G_parts"].items()}

    ref_3e4 = json.loads(m7p.default_report_path().read_text(encoding="utf-8"))
    ref_lr15 = json.loads(m7lr15.default_report_path().read_text(encoding="utf-8"))

    snap = m7g1.mistral_snapshot_dir()
    mtok = AutoTokenizer.from_pretrained(str(snap), local_files_only=True)
    tok_info = m7g1.verify_mistral_tokenizer_hygiene(mtok)

    print("[M7-KFAC-RetGuard] Building CPU datasets + RETGUARD_160 disjoint curvature pool...", flush=True)
    cpu = m7p.build_all_option_c_cpu_inputs(mtok, tok_info)
    ret_pool = build_retguard_160_pool(mtok, tok_info)
    ov_audit = verify_zero_overlap_with_eval_and_xstruct(ret_pool, cpu)
    pri_eval_idxs = [i for c in m7p.EVAL_PRI_CELLS for i in cpu["slice_indices"][c]]
    raw_eval_idxs = [i for c in m7p.EVAL_RAW_CELLS for i in cpu["slice_indices"][c]]

    print(f"[M7-KFAC-RetGuard] Loading {m7g1.MODEL_ID_MISTRAL} (bf16, sdpa, pwr_cap={pwr_cap:.1f}W)...", flush=True)
    dev = torch.device("cuda")
    model = AutoModelForCausalLM.from_pretrained(
        str(snap), dtype=torch.bfloat16, local_files_only=True, attn_implementation="sdpa"
    ).to(dev)
    for p in model.parameters():
        p.requires_grad_(False)
    del p
    model.eval()
    lm = model.model
    W_lm = model.lm_head.weight.detach()
    hd = m7g1.MISTRAL_HEAD_DIM
    orig_q_slices = {
        (li, hi): lm.layers[li].self_attn.q_proj.weight.detach()[hi * hd : (hi + 1) * hd, :].cpu().clone()
        for (li, hi) in m7p.M7_WOV7_HEADS
    }

    # Gate 1: Verify untouched Mistral-7B solves RETGUARD_160 cleanly (>=0.90 pri & raw, mean P(29473)<0.01, top1_29473==0)
    ret_eval_base = eval_retguard_160(lm, W_lm, ret_pool, tok_info, dev)
    print(
        f"[M7-KFAC-RetGuard] Untouched RETGUARD_160: pri={ret_eval_base['acc_pri_top1']:.4f} "
        f"raw={ret_eval_base['acc_raw_top1']:.4f} mean_p29473=(pri:{ret_eval_base['mean_p_29473_pri']:.2e}, "
        f"raw:{ret_eval_base['mean_p_29473_raw']:.2e}) top1_29473={ret_eval_base['top1_29473_rate']:.4f}",
        flush=True,
    )
    assert ret_eval_base["acc_pri_top1"] >= 0.90 and ret_eval_base["acc_raw_top1"] >= 0.90, ret_eval_base
    assert float(ret_eval_base["mean_p_29473_pri"]) < 0.01 and float(ret_eval_base["mean_p_29473_raw"]) < 0.01, ret_eval_base
    assert float(ret_eval_base["top1_29473_rate"]) == 0.0, ret_eval_base

    # Build/load cached F_ret and run pre-train nullspace intrusion audit!
    A_ret_cpu_f32, G_ret_cpu_f32, ret_kfac_meta, ret_kfac_sha = build_or_load_retguard_kfac(
        lm, W_lm, ret_pool, ret_eval_base, dev
    )
    nullspace_audit = run_nullspace_intrusion_audit(
        A_mix_cpu_f32, G_mix_cpu_f32, A_parts_cpu_f32, G_parts_cpu_f32,
        A_ret_cpu_f32, G_ret_cpu_f32, mu_ret,
    )
    print(f"[M7-KFAC-RetGuard] Pre-train F_ret audit: {json.dumps(nullspace_audit, allow_nan=False)}", flush=True)

    chat50_reps, chat50_rep_sha, _ = m7p.batch_greedy_generate_mistral(model, cpu["chat50_ids"], 48, 10, dev)
    assert chat50_rep_sha == m7p.EXPECTED_M7_CHAT50_SHA
    kd_reps, kd_rep_sha, _ = m7p.batch_greedy_generate_mistral(model, cpu["kd_fresh_ids"], 48, 20, dev)
    assert kd_rep_sha == ref_3e4["datasets_and_kfac"]["kd_fresh_gen_stats"]["replies_tok_ids_sha256"]
    chat50_full = [p + r for p, r in zip(cpu["chat50_ids"], chat50_reps)]
    chat50_plens = [len(p) for p in cpu["chat50_ids"]]
    kd_full = [p + r for p, r in zip(cpu["kd_fresh_ids"], kd_reps)]
    kd_plens = [len(p) for p in cpu["kd_fresh_ids"]]

    r_tag = f"R{rank}" if rank > 0 else "FULL"
    mr_tag = f"MR{int(round(mu_ret))}" if abs(mu_ret - round(mu_ret)) < 1e-6 else format_float_tag("MR", mu_ret).upper()
    lr_tag = m7lora.format_lr_tag(lr_peak).upper()
    arm_tag = f"M7_WOV7_RETGUARD_{r_tag}_{mr_tag}_{lr_tag}"
    ckpt_dir = run_ckpt_dir(rank, mu_ret, lr_peak, seed)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    p500 = ckpt_dir / f"m7_wov7_retguard_s{seed}_step500.pt"
    p1000 = ckpt_dir / f"m7_wov7_retguard_s{seed}_step1000.pt"
    rng_seed = opt_a.TRAIN_RNG_BY_SEED[seed]

    resumed = try_resume_retguard_ckpts(
        p500, p1000, m7p.M7_WOV7_HEADS, seed, rng_seed, arm_tag,
        rank, lr_peak, DEFAULT_MU_KFAC, mu_ret, kfac_sha, ret_kfac_sha,
    )
    if resumed is not None:
        dq_500, dq_1000, tr_info = resumed
        print("[M7-KFAC-RetGuard] Resumed verified checkpoints!", flush=True)
    else:
        assert not p500.exists() and not p1000.exists(), f"Refusing overwrite: {p500.exists()}/{p1000.exists()}"
        dq_500, dq_1000, tr_info = train_one_seed_retguard(
            lm, W_lm, m7p.M7_WOV7_HEADS, m7p.M7_WOV7_LAYERS, rank, lr_peak, DEFAULT_MU_KFAC, mu_ret,
            A_mix_cpu_f32, G_mix_cpu_f32, A_parts_cpu_f32, G_parts_cpu_f32,
            A_ret_cpu_f32, G_ret_cpu_f32, kfac_sha, ret_kfac_sha,
            cpu["tr_ids"], cpu["tr_ans"], seed, rng_seed, p500, p1000, arm_tag, dev,
        )

    print("[M7-KFAC-RetGuard] Evaluating UNTOUCHED, step 500, and step 1,000 (bf16)...", flush=True)
    m7p.apply_or_restore_mistral_q_deltas(lm, orig_q_slices, None)
    ev_base, _, _ = opt_a.eval_bf16_arm_with_hits(
        model, lm, W_lm, cpu["records"], pri_eval_idxs, raw_eval_idxs,
        cpu["wt2_eval_raw"], cpu["wt2_eval_bos"], cpu["chat50_ids"], chat50_reps, tok_info, dev,
    )
    assert ev_base["bf16_greedy_chat50"]["n_identical_of_50"] == 50

    m7p.apply_or_restore_mistral_q_deltas(lm, orig_q_slices, dq_500)
    ev_500, _, _ = opt_a.eval_bf16_arm_with_hits(
        model, lm, W_lm, cpu["records"], pri_eval_idxs, raw_eval_idxs,
        cpu["wt2_eval_raw"], cpu["wt2_eval_bos"], cpu["chat50_ids"], chat50_reps, tok_info, dev,
    )
    ret_eval_500 = eval_retguard_160(lm, W_lm, ret_pool, tok_info, dev)

    m7p.apply_or_restore_mistral_q_deltas(lm, orig_q_slices, dq_1000)
    ev_1000, _, _ = opt_a.eval_bf16_arm_with_hits(
        model, lm, W_lm, cpu["records"], pri_eval_idxs, raw_eval_idxs,
        cpu["wt2_eval_raw"], cpu["wt2_eval_bos"], cpu["chat50_ids"], chat50_reps, tok_info, dev,
    )
    ret_eval_1000 = eval_retguard_160(lm, W_lm, ret_pool, tok_info, dev)

    m7p.apply_or_restore_mistral_q_deltas(lm, orig_q_slices, None)
    for (li, hi), orig_s in orig_q_slices.items():
        cur_s = lm.layers[li].self_attn.q_proj.weight.detach()[hi * hd : (hi + 1) * hd, :].cpu()
        assert torch.equal(cur_s, orig_s), f"Pre-PhaseB restore mismatch at L{li}H{hi}"

    stayout_500 = m7bal.compute_stayout_bars(ev_base["cost_families_12_pri"], ev_500["cost_families_12_pri"])
    stayout_1000 = m7bal.compute_stayout_bars(ev_base["cost_families_12_pri"], ev_1000["cost_families_12_pri"])

    print("[M7-KFAC-RetGuard] Phase B: Layer-streamed exact IEEE fp32 KL on chat50 & OASST2 KD fresh...", flush=True)
    model_cpu = model.to("cpu")
    del model, lm, W_lm, cpu
    gc.collect()
    torch.cuda.empty_cache()

    lm_cpu = model_cpu.model
    W_lm_cpu = model_cpu.lm_head.weight.detach()
    chat50_ctx = m7p.build_fp32_stream_context(lm_cpu, chat50_full, chat50_plens, m7p.START_LAYER_M7, dev, batch_size=10)
    kd_ctx = m7p.build_fp32_stream_context(lm_cpu, kd_full, kd_plens, m7p.START_LAYER_M7, dev, batch_size=10)

    kl_c50_z = m7p.eval_fp32_stream_kl(lm_cpu, W_lm_cpu, chat50_ctx, None, dev)
    kl_kd_z = m7p.eval_fp32_stream_kl(lm_cpu, W_lm_cpu, kd_ctx, None, dev)
    assert kl_c50_z["kl_full_32"] == 0.0 and kl_c50_z["tf_id48_identical_rate"] == 1.0
    assert kl_kd_z["kl_full_32"] == 0.0 and kl_kd_z["tf_id48_identical_rate"] == 1.0

    kl_c50_500 = m7p.eval_fp32_stream_kl(lm_cpu, W_lm_cpu, chat50_ctx, dq_500, dev)
    kl_c50_1000 = m7p.eval_fp32_stream_kl(lm_cpu, W_lm_cpu, chat50_ctx, dq_1000, dev)
    kl_kd_500 = m7p.eval_fp32_stream_kl(lm_cpu, W_lm_cpu, kd_ctx, dq_500, dev)
    kl_kd_1000 = m7p.eval_fp32_stream_kl(lm_cpu, W_lm_cpu, kd_ctx, dq_1000, dev)

    del model_cpu, lm_cpu, W_lm_cpu, chat50_ctx, kd_ctx
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.synchronize()
    res_mb = round(torch.cuda.memory_allocated(dev) / (1024.0 ** 2), 2)
    assert res_mb < 128.0

    ref1_kl = float(ref_lr15["fp32_stream_kl_evals"]["M7_WOV7_lr15_step1000"]["chat50_fp32"]["kl_full_32"])
    ref1_kd = float(ref_lr15["fp32_stream_kl_evals"]["M7_WOV7_lr15_step1000"]["kd_fresh_fp32"]["kl_full_32"])
    c50_kl = float(kl_c50_1000["kl_full_32"])
    kd_kl = float(kl_kd_1000["kl_full_32"])
    w8 = float(ev_1000["pri_aggregates"]["WEAK8_top1"])
    v7 = float(ev_1000["pri_aggregates"]["V_ALL_7_top1"])
    vs3 = float(ev_1000["key_cells_pri"]["V:S3_scope_return"])
    vs3_raw = float(ev_1000["key_cells_raw"]["V:S3_scope_return"])

    report = {
        "schema": "exploratory_mistral7b_it_item_m7_kfac_retguard_v1",
        "experiment": f"Item M7-KFAC-RetGuard ({arm_tag}, s{seed})",
        "model_id": m7g1.MODEL_ID_MISTRAL,
        "model_revision": m7g1.EXPECTED_REV_MISTRAL,
        "zero_text_stored": True,
        "hardware_and_safety": {
            "gpu_power_cap_w": pwr_cap,
            "tf32_enabled": False,
            "residual_vram_mb_post_unload": res_mb,
            "total_elapsed_sec": round(time.time() - t0, 2),
        },
        "config": {
            "arm_tag": arm_tag,
            "heads": [f"L{l}H{h}" for l, h in m7p.M7_WOV7_HEADS],
            "rank": rank,
            "mix": "mix_a_unchanged_zero_return_task_training",
            "base_kfac_sha256": kfac_sha,
            "retguard_kfac_sha256": ret_kfac_sha,
            "lr_peak": lr_peak,
            "mu_kfac": DEFAULT_MU_KFAC,
            "mu_ret": mu_ret,
            "steps": DEFAULT_STEPS,
            "seed": seed,
            "ckpt_500_sha256": old_s2.sha256_file(p500),
            "ckpt_1000_sha256": old_s2.sha256_file(p1000),
        },
        "retguard_pool_and_kfac": {
            "disjointness_audit": ret_pool["disjointness_audit"],
            "zero_overlap_audit": ov_audit,
            "kfac_meta": ret_kfac_meta,
            "pre_train_nullspace_intrusion_audit": nullspace_audit,
        },
        "train_info": tr_info,
        "bf16_evals": {"UNTOUCHED": ev_base, "STEP500": ev_500, "STEP1000": ev_1000},
        "retguard_160_evals": {"UNTOUCHED": ret_eval_base, "STEP500": ret_eval_500, "STEP1000": ret_eval_1000},
        "stayout_bars": {"STEP500": stayout_500, "STEP1000": stayout_1000},
        "fp32_stream_kl_evals": {
            "chat50": {"ZERO_CONTROL": kl_c50_z, "STEP500": kl_c50_500, "STEP1000": kl_c50_1000},
            "kd_fresh_oasst2": {"ZERO_CONTROL": kl_kd_z, "STEP500": kl_kd_500, "STEP1000": kl_kd_1000},
        },
        "ratios_vs_iter1_fullrank_s101": {
            "chat50_kl_ratio": round(c50_kl / ref1_kl, 4),
            "kd_fresh_kl_ratio": round(kd_kl / ref1_kd, 4),
        },
        "script_sha256": old_s2.sha256_file(Path(__file__)),
    }

    txt = json.dumps(report, indent=2, allow_nan=False)
    kv14_mod._assert_no_privacy_leak(txt, "m7_retguard_report_json")
    report_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_p = report_path.with_suffix(report_path.suffix + ".tmp")
    tmp_p.write_text(txt + "\n", encoding="utf-8")
    os.replace(tmp_p, report_path)
    rep_sha = old_s2.sha256_file(report_path)
    print(
        f"[M7-KFAC-RetGuard DONE in {time.time()-t0:.1f}s] WEAK8={w8:.4f} V7={v7:.4f} S3_pri={vs3:.4f} S3_raw={vs3_raw:.4f} | "
        f"missed_c2={stayout_1000['n_missed']} | chat50_kl32={c50_kl:.3e} ({c50_kl/ref1_kl:.3f}x it1) | "
        f"report={report_path.name} (sha={rep_sha[:12]})",
        flush=True,
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("self_test", "run"), required=True)
    ap.add_argument("--rank", type=int, default=0, help="0 = full-rank M7_WOV7; >0 = rank-r factored Q-row")
    ap.add_argument("--mu-ret", type=float, default=DEFAULT_MU_RET)
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--seed", type=int, default=101, choices=opt_a.SEEDS)
    ap.add_argument("--report-path", type=Path, default=None)
    args = ap.parse_args()
    lr_peak = float(args.lr) if args.lr is not None else (m7lora.DEFAULT_LR_LORA if args.rank > 0 else m7lr15.LR15_PEAK)
    rp = args.report_path if args.report_path is not None else default_report_path(args.rank, args.mu_ret, lr_peak, args.seed)
    if args.mode == "self_test":
        run_self_test(args.rank, args.mu_ret, lr_peak, args.seed, rp)
    else:
        run_all(args.rank, args.mu_ret, lr_peak, args.seed, rp)


if __name__ == "__main__":
    main()
