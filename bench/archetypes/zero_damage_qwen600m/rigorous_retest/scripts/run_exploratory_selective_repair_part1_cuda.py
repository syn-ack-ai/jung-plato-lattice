#!/usr/bin/env python3
"""
SELECTIVE REPAIR — Part 1 of 2 (S2/S4g/AIM/SPLIT + matched controls).
Authority: ~09:45 Item 3, ~12:10 Item 2, ~13:35 Item 5, ~14:15 Item 3, ~14:40 Items 1-2, ~14:48 Item 1.

Primary look-up form: A3 (clean ending 'assert {name} == ', NO comment). A2 & A reported alongside.

Shared frozen guarded training mix (seed=20261280, N=8,000 = 1.0 epoch of 500 steps x 16 eff_bs;
imported verbatim by Part 2 with SHA-256 parity assert):
  - 50% (4,000) hint-free look-ups: 2,000 2-assign (seed=20261280) + 2,000 3-assign (seed=20261283)
    across all 4 layouts (python_assign, prose_ledger, kv_log, table_rows) x recent/not_recent.
  - 25% (2,000) scope guards V1 & V2 in BOTH Python (A) and prose (B) (500/cell, seed=20261284),
    so no single position rule can solve the mix.
  - 25% (2,000) compute_inc (1,000 Python hint-free A3 + 1,000 prose B, seed=20261285).
  STRICTLY HELD OUT (never in any training mix): instruction_override (help), pronoun_reference
  (guard), alias_chain, plus ALL prior eval/tune/screen splits (verified 0 exact prompt overlap).

Part 1 Arms (8 groups x 3 seeds 101..103 = 24 new 500-step deltas, lambda_kl=1.0, kl_top_k=32):
  1. S2g          : {L19H4, L19H5}               (393,216 = 0.066%), TASK CE, lr=3e-4
  2. S4g          : {L19H4, L19H5, L19H0, L19H1} (786,432 = 0.132%), TASK CE, lr=3e-4
  3. S2g_AIM      : {L19H4, L19H5}               (393,216 = 0.066%), AIM (-log p_h(target)), lr=1e-4
                    target = newest on look-ups, '1' (inc_one) on compute_inc, outer on scope V1/V2
  4. S2g_AIM_init : {L19H4, L19H5}               (393,216 = 0.066%), AIM (-log p_h(target)), lr=1e-4
                    identical to S2g_AIM except target = init_x on compute_inc
  5. SPLIT        : frozen seed-matched S2 delta + trainable {L20H14, L21H8} (524,288 = 0.088%),
                    TASK CE, lr=3e-4, KL vs untouched base ref
  6. CTRL_S2g     : {L19H0, L19H1}               (393,216 = 0.066%), TASK CE, lr=3e-4
  7. CTRL_S4g     : {L19H6, L19H7, L19H8, L19H9} (786,432 = 0.132%), TASK CE, lr=3e-4
  8. CTRL_SPLIT   : frozen seed-matched S2 delta + trainable {L20H4, L21H14} (524,288 = 0.088%),
                    TASK CE, lr=3e-4, KL vs untouched base ref
  + parity reference evals of untouched, S2_s101, TASK_s101 (cross-checked against 3af7d4b).

Registered predictions & rules scored in JSON:
  - SELECTIVE / STILL_OVER_APPLIES / LOST_THE_REPAIR / TEMPLATE_ONLY (~09:45 Item 3; 5 help fams:
    lookup_2assign, lookup_3assign, dict_lookup, instruction_override, latest_status; 3 guards:
    var_shadowing, compute_inc, pronoun_reference >= untouched - 0.03), reported for A3 & A2.
  - TRACKS_SCOPE (~12:10 Item 2): BOTH V1 >= 0.90 AND V2 >= 0.90 on same wording (Py & prose separate).
  - TWO_RULES_FIT / TWO_RULES_NEED_ROOM / NEITHER (~13:35 Item 5, pred: TWO_RULES_NEED_ROOM):
    V1_Py >= 0.80 AND V2_Py >= 0.80 AND lk2_fresh >= 0.95.
  - OPERAND_SPLIT_CAUSAL / NOT_CAUSAL / MIXED (~14:40 Item 1, pred: OPERAND_SPLIT_CAUSAL):
    S2g_AIM - S2g_AIM_init >= 0.30 on compute_inc A3 any with lk2_fresh >= 0.90 in both.
  - SPLIT pred (~14:40 Item 2): SPLIT hits V1_Py >= 0.50, V2_Py >= 0.90, cInc A3 any >= 0.60,
    while S2g does not reach all three.

Zero prompt/completion/code text stored; 300 W cap + live watchdog; GPU unloaded before CPU sandbox.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import os
import random
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

SCRIPT_DIR = Path(__file__).resolve().parent
RIGOROUS_DIR = SCRIPT_DIR.parent
OUT_DIR_DEFAULT = RIGOROUS_DIR / "v4_reasoning_unlock"
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import run_exploratory_5model_forward_bundle_cuda as fb_mod  # noqa: E402
import run_exploratory_aim_two_heads_cuda as aim_mod  # noqa: E402
import run_exploratory_boundary_cuda as bnd_mod  # noqa: E402
import run_exploratory_clean_wording_and_hint_cuda as cw_mod  # noqa: E402
import run_exploratory_gap_census_and_teacher_aim_cuda as gc_mod  # noqa: E402
import run_exploratory_open_book_cuda as ob_mod  # noqa: E402
import run_exploratory_qwen06b_chooser_retrain as rt_mod  # noqa: E402
import run_exploratory_who_overturns_and_thread_check_cuda as wt_mod  # noqa: E402

REV_Q06 = "da87bfb608c14b7cf20ba1ce41287e8de496c0cd"
SEED_MIX_LK2 = 20261280
SEED_MIX_LK3 = 20261283
SEED_MIX_SCOPE = 20261284
SEED_MIX_CINC = 20261285
LR_TASK = 3e-4
LR_AIM = 1e-4
FULL_STEPS = 500
FULL_WARMUP = 30
FAMS_3 = ("lookup_2assign", "lookup_3assign", "compute_inc")
HELP_5_FAMS = ("lookup_2assign", "lookup_3assign", "dict_lookup", "instruction_override", "latest_status")
GUARD_3_FAMS = ("var_shadowing", "compute_inc", "pronoun_reference")
CHOOSER_4 = ((19, 4), (19, 5), (20, 14), (21, 8))
SEEDS_3 = (101, 102, 103)

HEAD_GROUPS_P1: dict[str, tuple[tuple[int, int], ...]] = {
    "S2g":          ((19, 4), (19, 5)),
    "S4g":          ((19, 4), (19, 5), (19, 0), (19, 1)),
    "S2g_AIM":      ((19, 4), (19, 5)),
    "S2g_AIM_init": ((19, 4), (19, 5)),
    "SPLIT":        ((20, 14), (21, 8)),
    "CTRL_S2g":     ((19, 0), (19, 1)),
    "CTRL_S4g":     ((19, 6), (19, 7), (19, 8), (19, 9)),
    "CTRL_SPLIT":   ((20, 4), (21, 14)),
}

# (group_name, loss_kind, lr, starts_from_s2, aim_target_key)
GROUP_SPECS_P1: list[tuple[str, str, float, bool, str | None]] = [
    ("S2g",          "TASK", LR_TASK, False, None),
    ("S4g",          "TASK", LR_TASK, False, None),
    ("S2g_AIM",      "AIM",  LR_AIM,  False, "pos_aim_one"),
    ("S2g_AIM_init", "AIM",  LR_AIM,  False, "pos_aim_init"),
    ("SPLIT",        "TASK", LR_TASK, True,  None),
    ("CTRL_S2g",     "TASK", LR_TASK, False, None),
    ("CTRL_S4g",     "TASK", LR_TASK, False, None),
    ("CTRL_SPLIT",   "TASK", LR_TASK, True,  None),
]


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def strip_scope_comment_py(prompt: str) -> str:
    lines = [ln for ln in prompt.split("\n") if not ln.lstrip().startswith("#")]
    return "\n".join(lines)


def generate_compute_inc_only(
    seed: int,
    n_per_form: int,
    exclude_prompts: set[str],
) -> dict[str, list[dict[str, Any]]]:
    """Generate unique compute_inc items: Form A3 (hint-free 'assert qv == ') and Form B (prose)."""
    rng = random.Random(seed)
    assert n_per_form % 8 == 0
    seen = set(exclude_prompts)
    out: dict[str, list[dict[str, Any]]] = {"A3": [], "B": []}
    for form in ("A3", "B"):
        targets = list(gc_mod.DIGITS_INC_8) * (n_per_form // 8)
        rng.shuffle(targets)
        for t in targets:
            init_v = str(int(t) - 1)
            for _ in range(500):
                vs = rng.sample(gc_mod.VARS_POOL, 3)
                qv = vs[0]
                rem = [d for d in gc_mod.DIGITS_10 if d not in (t, init_v)]
                d1, d2, d3 = rng.sample(rem, 3)
                if form == "A3":
                    prompt = (
                        f"{qv} = {init_v}\n"
                        f"{vs[1]} = {d1}\n"
                        f"{vs[2]} = {d2}\n"
                        f"{qv} = {qv} + 1\n"
                        f"{vs[1]} = {d3}\n"
                        f"assert {qv} == "
                    )
                else:
                    prompt = (
                        f"Start {qv} at {init_v}. Start {vs[1]} at {d1}. Start {vs[2]} at {d2}. "
                        f"Add 1 to {qv}. Change {vs[1]} to {d3}. "
                        f"Final value of {qv}: "
                    )
                if prompt not in seen:
                    seen.add(prompt)
                    out[form].append({"prompt": prompt, "ans_str": t, "init_v": init_v, "form": form})
                    break
            else:
                raise RuntimeError(f"Could not sample unique compute_inc {form}")
    return out


def collect_all_eval_prompts() -> tuple[set[str], dict[str, Any]]:
    """Build exact frozen eval splits matching BOUNDARY (3af7d4b) & 7ccc5c5, plus exclusion set."""
    cd = gc_mod.generate_census_dataset(seed=gc_mod.SEED_CENSUS_DISC, n_per_form=160)
    cc = gc_mod.generate_census_dataset(seed=gc_mod.SEED_CENSUS_CONF, n_per_form=160)
    rw = gc_mod.generate_census_dataset(seed=20261266, n_per_form=160)
    prior_c = {it["prompt"] for sp in (cd, cc, rw) for f in gc_mod.FAMILIES_12 for fm in ("A", "B") for it in sp[f][fm]}
    c2 = gc_mod.generate_census_dataset(seed=bnd_mod.SEED_CENSUS_CONF2, n_per_form=160, exclude_prompts=prior_c)

    scope_eval = fb_mod.generate_scope_v1_v2(
        fb_mod.SEED_SCOPE, fb_mod.N_SCOPE_PER_CELL,
        {it["prompt"] for sp in (cd, cc) for f in gc_mod.FAMILIES_12 for fm in ("A", "B") for it in sp[f][fm]}
        | {it["prompt"] for f in FAMS_3 for fm in ("A", "B") for it in rw[f][fm]},
    )
    lk2_fresh = rt_mod.base_mod.generate_lookup_dataset(seed=bnd_mod.SEED_LOOKUP_2A_FRESH, n_per_cell=160)
    lk3_fresh = gc_mod.pa_mod.generate_three_assign_dataset(seed=bnd_mod.SEED_LOOKUP_3A_FRESH, n_per_cell=160)
    tu_items = rt_mod.base_mod.generate_lookup_dataset(seed=rt_mod.SEED_REPAIR_TUNE, n_per_cell=rt_mod.N_PER_CELL_TUNE)
    s2_scr = gc_mod.ch_mod.generate_lookup_dataset(seed=gc_mod.SEED_SCREEN_2A, n_per_cell=160)
    s3_scr = gc_mod.pa_mod.generate_three_assign_dataset(seed=gc_mod.SEED_SCREEN_3A, n_per_cell=160)
    r1_old = {x["prompt"] for x in ob_mod.generate_r1_dataset(seed=20261260, n_total=640, executable_live=False)}
    r1_fresh = ob_mod.generate_r1_dataset(seed=bnd_mod.SEED_R1_FRESH, n_total=640, executable_live=False, exclude_prompts=r1_old)
    th_fresh = wt_mod.generate_thread_check_dataset(seed=bnd_mod.SEED_THREAD_FRESH, n_per_layout=160)

    excl: set[str] = set(prior_c)
    for f in gc_mod.FAMILIES_12:
        for fm in ("A", "B"):
            for it in c2[f][fm]:
                excl.add(it["prompt"])
                if f in FAMS_3 and fm == "A":
                    excl.add(cw_mod.to_form_a2(it["prompt"]))
                    excl.add(cw_mod.to_form_a3(it["prompt"]))
    for sp in (cd, cc, rw):
        for f in FAMS_3:
            for it in sp[f]["A"]:
                excl.add(cw_mod.to_form_a2(it["prompt"]))
                excl.add(cw_mod.to_form_a3(it["prompt"]))
    for v in ("V1", "V2"):
        for fm in ("A", "B"):
            for it in scope_eval[v][fm]:
                excl.add(it["prompt"])
    for lst in (lk2_fresh, lk3_fresh, tu_items, s2_scr, s3_scr, th_fresh):
        for it in lst:
            excl.add(it["prompt"])

    return excl, {
        "c2": c2,
        "scope_eval": scope_eval,
        "lk2_fresh": lk2_fresh,
        "lk3_fresh": lk3_fresh,
        "tu_items": tu_items,
        "r1_fresh": r1_fresh,
        "th_fresh": th_fresh,
    }


def build_guarded_train_mix_20261280(
    tok: Any,
    excl_prompts: set[str],
    n_lk2_per_cell: int = 250,   # x 8 = 2,000
    n_lk3_per_cell: int = 250,   # x 8 = 2,000
    n_scope_per_cell: int = 500, # x 4 = 2,000
    n_cinc_per_form: int = 1000, # x 2 = 2,000
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """
    Deterministic shared 8,000-item guarded training mix for SELECTIVE REPAIR Parts 1 & 2.
    50% hint-free look-ups (2a + 3a), 25% scope V1 & V2 (Py A + Prose B), 25% compute_inc (A3 + B).
    Strictly 0 overlap with excl_prompts; zero held-out families (instruction_override, pronoun_ref, alias_chain).
    """
    seen = set(excl_prompts)
    # 1. Look-ups (oversample slightly if any random collision with eval, then take exact n_per_cell)
    lk2_raw = rt_mod.base_mod.generate_lookup_dataset(seed=SEED_MIX_LK2, n_per_cell=n_lk2_per_cell + 5)
    lk3_raw = gc_mod.pa_mod.generate_three_assign_dataset(seed=SEED_MIX_LK3, n_per_cell=n_lk3_per_cell + 5)

    def _keep_per_cell(raw: list[dict[str, Any]], k_need: int) -> list[dict[str, Any]]:
        cnt: Counter[tuple[str, bool]] = Counter()
        kept: list[dict[str, Any]] = []
        for it in raw:
            c = (it["layout"], bool(it["is_recent"]))
            if cnt[c] >= k_need or it["prompt"] in seen:
                continue
            seen.add(it["prompt"])
            cnt[c] += 1
            kept.append(it)
        assert len(kept) == 8 * k_need, f"Expected {8*k_need}, got {len(kept)}"
        return kept

    lk2_tr = _keep_per_cell(lk2_raw, n_lk2_per_cell)
    lk3_tr = _keep_per_cell(lk3_raw, n_lk3_per_cell)

    # 2. Scope V1 & V2 (Py A & Prose B)
    sc_tr = fb_mod.generate_scope_v1_v2(seed=SEED_MIX_SCOPE, n_per_cell=n_scope_per_cell, exclude_prompts=seen)
    for v in ("V1", "V2"):
        for fm in ("A", "B"):
            for it in sc_tr[v][fm]:
                seen.add(it["prompt"])

    # 3. compute_inc (Py A3 & Prose B)
    ci_tr = generate_compute_inc_only(seed=SEED_MIX_CINC, n_per_form=n_cinc_per_form, exclude_prompts=seen)

    d10_map = {str(d): int(tok.encode(str(d), add_special_tokens=False)[0]) for d in range(10)}
    items: list[dict[str, Any]] = []
    prompts_all: list[str] = []

    for tag, src in (("lk2", lk2_tr), ("lk3", lk3_tr)):
        for it in src:
            p = it["prompt"]
            sl = it["spans"][int(it["k_ans"])]
            ids, pn = gc_mod.locate_char_span_token_pos(tok, p, int(sl["val_s"]), int(sl["val_e"]), str(it["ans_val"]))
            assert ids == tok.encode(p, add_special_tokens=True)
            assert 0 <= int(pn) < len(ids) - 1
            items.append({
                "family_tag": f"{tag}_{it['layout']}_{'r' if it['is_recent'] else 'nr'}",
                "group_tag": tag,
                "input_ids": ids,
                "t_read": len(ids) - 1,
                "ans_tid": d10_map[str(it["ans_val"])],
                "pos_aim_one": int(pn),
                "pos_aim_init": int(pn),
            })
            prompts_all.append(p)

    for v in ("V1", "V2"):
        for fm in ("A", "B"):
            for it in sc_tr[v][fm]:
                p = it["prompt"]
                os_, oe_ = it["outer_span"]
                ids, po = gc_mod.locate_char_span_token_pos(tok, p, os_, oe_, it["ans_str"])
                assert 0 <= int(po) < len(ids) - 1
                items.append({
                    "family_tag": f"scope_{v}_{fm}",
                    "group_tag": f"scope_{v}_{fm}",
                    "input_ids": ids,
                    "t_read": len(ids) - 1,
                    "ans_tid": d10_map[it["ans_str"]],
                    "pos_aim_one": int(po),
                    "pos_aim_init": int(po),
                })
                prompts_all.append(p)

    for fm in ("A3", "B"):
        for it in ci_tr[fm]:
            p = it["prompt"]
            isp, osp = aim_mod.parse_cinc_spans_any(p, fm, it["init_v"])
            ids, p_init = gc_mod.locate_char_span_token_pos(tok, p, isp[0], isp[1], it["init_v"])
            ids2, p_one = gc_mod.locate_char_span_token_pos(tok, p, osp[0], osp[1], "1")
            assert ids == ids2 and 0 <= int(p_init) < len(ids) - 1 and 0 <= int(p_one) < len(ids) - 1
            items.append({
                "family_tag": f"cinc_{fm}",
                "group_tag": f"cinc_{fm}",
                "input_ids": ids,
                "t_read": len(ids) - 1,
                "ans_tid": d10_map[it["ans_str"]],
                "pos_aim_one": int(p_one),
                "pos_aim_init": int(p_init),
            })
            prompts_all.append(p)

    # Strict disjointness & uniqueness assertions
    assert len(set(prompts_all)) == len(prompts_all), "Duplicate train prompt!"
    assert len(set(prompts_all) & excl_prompts) == 0, "Overlap with eval prompt!"
    mix_sha = gc_mod.prompts_sha256(prompts_all)
    counts = dict(Counter(x["group_tag"] for x in items))
    meta = {
        "n_total": len(items),
        "mix_prompts_sha256": mix_sha,
        "seeds": {"lk2": SEED_MIX_LK2, "lk3": SEED_MIX_LK3, "scope": SEED_MIX_SCOPE, "cinc": SEED_MIX_CINC},
        "counts_by_group": counts,
        "overlap_with_all_eval_splits": 0,
        "held_out_families": ["instruction_override", "pronoun_reference", "alias_chain"],
    }
    return items, meta


def train_guarded_arm(
    stu: Any,
    ref: Any,
    init_sd_cpu: dict[str, Any],
    train_items: list[dict[str, Any]],
    pack: dict[str, Any],
    pad_id: int,
    device: Any,
    heads: tuple[tuple[int, int], ...],
    loss_kind: str,  # "TASK" or "AIM"
    lr: float,
    steps: int,
    warmup: int,
    seed: int,
    save_delta_path: Path,
    base_tag: str = "step0",
    aim_target_key: str | None = None,
    verify_aim_parity: bool = False,
) -> dict[str, Any]:
    """Train sparse Q/K rows on guarded mix with exact rt_mod schedule & top-32 KL vs untouched ref."""
    import torch
    import torch.nn.functional as F

    assert loss_kind in ("TASK", "AIM")
    use_aim = (loss_kind == "AIM")
    use_task = (loss_kind == "TASK")
    if use_aim:
        assert aim_target_key in ("pos_aim_one", "pos_aim_init")

    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = np.random.default_rng(seed)

    stu.load_state_dict(init_sd_cpu, strict=True)
    for p in stu.parameters():
        p.requires_grad_(False)
    stu.config._attn_implementation = "sdpa"
    stu.eval()

    n_tr = len(train_items)
    lk_perm = rng.permutation(n_tr)
    kl_pool = pack["train_local"]
    kl_perm = rng.permutation(len(kl_pool))
    lk_ptr = 0
    kl_ptr = 0
    aim_parity_diff = None
    log_hist: list[dict[str, Any]] = []
    t0 = time.time()

    with rt_mod.sparse_qk_patch(stu, heads, device) as sp:
        if use_aim and verify_aim_parity:
            # Verify fast AIM log_softmax matches eager HF attention on 4 mixed items
            sub_chk = [train_items[i] for i in (0, 2000, 4000, 6000)]
            ml_c = max(len(x["input_ids"]) for x in sub_chk)
            ic = torch.full((4, ml_c), pad_id, dtype=torch.long, device=device)
            ac = torch.zeros((4, ml_c), dtype=torch.long, device=device)
            for j, x in enumerate(sub_chk):
                ic[j, : len(x["input_ids"])] = torch.tensor(x["input_ids"], dtype=torch.long, device=device)
                ac[j, : len(x["input_ids"])] = 1
            tr_c = torch.tensor([x["t_read"] for x in sub_chk], dtype=torch.long, device=device)
            pp_c = torch.tensor([x[aim_target_key] for x in sub_chk], dtype=torch.long, device=device)
            stu.config._attn_implementation = "eager"
            sp["aim_ctx"]["active"] = True
            sp["aim_ctx"]["t_read"] = tr_c
            sp["aim_ctx"]["pos_prev"] = pp_c
            sp["aim_ctx"]["att_2d"] = ac
            sp["aim_ctx"]["nll_terms"] = []
            sp["aim_ctx"]["prob_vals"] = {}
            with torch.inference_mode():
                oe = stu(input_ids=ic, attention_mask=ac, output_attentions=True, use_cache=False)
            sp["aim_ctx"]["active"] = False
            fast_p = dict(sp["aim_ctx"]["prob_vals"])
            sp["aim_ctx"]["nll_terms"] = []
            md = 0.0
            bi = torch.arange(4, device=device)
            for li, hh in sorted(set(heads)):
                ep = float(oe.attentions[li][bi, hh, tr_c, pp_c].float().mean().item())
                md = max(md, abs(ep - fast_p[f"L{li}H{hh}"]))
            del oe
            stu.config._attn_implementation = "sdpa"
            assert md < 1e-2, f"AIM parity failed: {md}"
            aim_parity_diff = round(md, 6)

        opt = torch.optim.AdamW(sp["params"], lr=lr, weight_decay=rt_mod.WEIGHT_DECAY)
        for step in range(1, steps + 1):
            if step <= warmup:
                cur_lr = lr * (step / float(max(1, warmup)))
            else:
                prog = (step - warmup) / float(max(1, steps - warmup))
                cur_lr = lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog)))
            for pg in opt.param_groups:
                pg["lr"] = cur_lr

            opt.zero_grad(set_to_none=True)
            s_aim = s_ce = s_kl = 0.0
            for _ga in range(rt_mod.GRAD_ACCUM):
                if lk_ptr + rt_mod.LOOKUP_MB > n_tr:
                    lk_perm = rng.permutation(n_tr)
                    lk_ptr = 0
                b_idx = lk_perm[lk_ptr : lk_ptr + rt_mod.LOOKUP_MB].tolist()
                lk_ptr += rt_mod.LOOKUP_MB
                ml = max(len(train_items[g]["input_ids"]) for g in b_idx)
                inp_l = torch.full((rt_mod.LOOKUP_MB, ml), pad_id, dtype=torch.long, device=device)
                att_l = torch.zeros((rt_mod.LOOKUP_MB, ml), dtype=torch.long, device=device)
                for j, g in enumerate(b_idx):
                    ids = train_items[g]["input_ids"]
                    inp_l[j, : len(ids)] = torch.tensor(ids, dtype=torch.long, device=device)
                    att_l[j, : len(ids)] = 1
                tr_t = torch.tensor([train_items[g]["t_read"] for g in b_idx], dtype=torch.long, device=device)

                if use_aim:
                    pp_t = torch.tensor([train_items[g][aim_target_key] for g in b_idx], dtype=torch.long, device=device)
                    sp["aim_ctx"]["active"] = True
                    sp["aim_ctx"]["t_read"] = tr_t
                    sp["aim_ctx"]["pos_prev"] = pp_t
                    sp["aim_ctx"]["att_2d"] = att_l
                    sp["aim_ctx"]["nll_terms"] = []
                    sp["aim_ctx"]["prob_vals"] = {}
                    # Model forward up through layers; no double norm (logits unused for pure AIM)
                    _ = stu.model(input_ids=inp_l, attention_mask=att_l, use_cache=False)
                    terms = sp["aim_ctx"]["nll_terms"]
                    assert len(terms) == len(set(heads))
                    l_aim = torch.stack(terms, dim=0).mean()
                    s_aim += float(l_aim.item()) / rt_mod.GRAD_ACCUM
                    sp["aim_ctx"]["active"] = False
                    sp["aim_ctx"]["nll_terms"] = []
                    (l_aim / float(rt_mod.GRAD_ACCUM)).backward()
                    del l_aim
                else:
                    ans_t = torch.tensor([train_items[g]["ans_tid"] for g in b_idx], dtype=torch.long, device=device)
                    out_l = stu(input_ids=inp_l, attention_mask=att_l, use_cache=False).logits
                    bi = torch.arange(rt_mod.LOOKUP_MB, device=device)
                    l_ce = F.cross_entropy(out_l[bi, tr_t, :].float(), ans_t)
                    s_ce += float(l_ce.item()) / rt_mod.GRAD_ACCUM
                    del out_l
                    (l_ce / float(rt_mod.GRAD_ACCUM)).backward()
                    del l_ce

                # Ordinary-text top-32 KL anchor vs untouched ref
                if kl_ptr + rt_mod.KL_MB > len(kl_pool):
                    kl_perm = rng.permutation(len(kl_pool))
                    kl_ptr = 0
                kr = [int(kl_pool[int(x)]) for x in kl_perm[kl_ptr : kl_ptr + rt_mod.KL_MB]]
                kl_ptr += rt_mod.KL_MB
                inp_k, att_k = rt_mod.make_kl_batch(pack, kr, pad_id, device)
                with torch.inference_mode():
                    lr_k = ref(input_ids=inp_k, attention_mask=att_k, use_cache=False).logits
                ls_k = stu(input_ids=inp_k, attention_mask=att_k, use_cache=False).logits
                l_kl, _ = rt_mod.sync_mod.compute_do_no_harm_top32_kl(ls_k, lr_k, inp_k, att_k, top_k=rt_mod.KL_TOP_K)
                s_kl += float(l_kl.item()) / rt_mod.GRAD_ACCUM
                del ls_k, lr_k
                ((rt_mod.LAMBDA_KL * l_kl) / float(rt_mod.GRAD_ACCUM)).backward()
                del l_kl

            gn = float(torch.nn.utils.clip_grad_norm_(sp["params"], rt_mod.GRAD_CLIP).item())
            opt.step()
            if step in (1, 100, 250, 400, steps):
                log_hist.append({"step": step, "lr": round(cur_lr, 7), "aim": round(s_aim, 4), "ce": round(s_ce, 4), "kl": round(s_kl, 5), "gnorm": round(gn, 4)})

        merge_info = rt_mod.export_delta_and_merge(
            stu, init_sd_cpu, sp["dq"], sp["dk"], heads, base_tag=base_tag, save_path=save_delta_path
        )

    return {
        "loss_kind": loss_kind,
        "aim_target_key": aim_target_key,
        "lr": lr,
        "steps": steps,
        "warmup": warmup,
        "seed": seed,
        "base_tag": base_tag,
        "weight_spec": rt_mod.head_kv_spec(heads),
        "aim_parity_max_abs_diff": aim_parity_diff,
        "merge_audit": merge_info,
        "train_log": log_hist,
        "final_step_metrics": log_hist[-1] if log_hist else {},
        "train_elapsed_sec": round(time.time() - t0, 2),
    }


def decide_selective_label(
    help_mean: float,
    r0_help_mean: float,
    guard_vals: dict[str, float],
    unt_guard_vals: dict[str, float],
) -> dict[str, Any]:
    """~09:45 PT Item 3 label: SELECTIVE / STILL_OVER_APPLIES / LOST_THE_REPAIR / TEMPLATE_ONLY."""
    help_ok = (help_mean >= r0_help_mean - 0.05)
    g_vs = (guard_vals["var_shadowing"] >= unt_guard_vals["var_shadowing"] - 0.03)
    g_ci = (guard_vals["compute_inc"] >= unt_guard_vals["compute_inc"] - 0.03)
    g_pr = (guard_vals["pronoun_reference"] >= unt_guard_vals["pronoun_reference"] - 0.03)
    all_g = g_vs and g_ci and g_pr
    if not help_ok:
        lbl = "LOST_THE_REPAIR"
    elif all_g:
        lbl = "SELECTIVE"
    elif g_vs and g_ci and (not g_pr):
        lbl = "TEMPLATE_ONLY"
    else:
        lbl = "STILL_OVER_APPLIES"
    return {
        "label": lbl,
        "help_mean": round(help_mean, 5),
        "r0_help_mean": round(r0_help_mean, 5),
        "help_ge_r0_minus_005": bool(help_ok),
        "guard_var_shadowing_pass": bool(g_vs),
        "guard_compute_inc_pass": bool(g_ci),
        "guard_pronoun_ref_pass": bool(g_pr),
    }


def score_two_rules_pass(v1_py: float, v2_py: float, lk2: float) -> bool:
    return bool(v1_py >= 0.80 and v2_py >= 0.80 and lk2 >= 0.95)


def mode_self_test() -> None:
    t0 = time.time()
    # Parameter counts exact match between primary & control arms
    assert rt_mod.head_kv_spec(HEAD_GROUPS_P1["S2g"])["n_trainable_params"] == 393216
    assert rt_mod.head_kv_spec(HEAD_GROUPS_P1["CTRL_S2g"])["n_trainable_params"] == 393216
    assert rt_mod.head_kv_spec(HEAD_GROUPS_P1["S4g"])["n_trainable_params"] == 786432
    assert rt_mod.head_kv_spec(HEAD_GROUPS_P1["CTRL_S4g"])["n_trainable_params"] == 786432
    assert rt_mod.head_kv_spec(HEAD_GROUPS_P1["SPLIT"])["n_trainable_params"] == 524288
    assert rt_mod.head_kv_spec(HEAD_GROUPS_P1["CTRL_SPLIT"])["n_trainable_params"] == 524288
    assert set(HEAD_GROUPS_P1["S4g"]).isdisjoint(set(HEAD_GROUPS_P1["CTRL_S4g"]))
    assert set(HEAD_GROUPS_P1["SPLIT"]).isdisjoint(set(HEAD_GROUPS_P1["CTRL_SPLIT"]))

    # Label unit tests
    u_g = {"var_shadowing": 0.55, "compute_inc": 0.56, "pronoun_reference": 0.59}
    assert decide_selective_label(0.85, 0.86, {"var_shadowing": 0.55, "compute_inc": 0.60, "pronoun_reference": 0.57}, u_g)["label"] == "SELECTIVE"
    assert decide_selective_label(0.85, 0.86, {"var_shadowing": 0.55, "compute_inc": 0.60, "pronoun_reference": 0.45}, u_g)["label"] == "TEMPLATE_ONLY"
    assert decide_selective_label(0.85, 0.86, {"var_shadowing": 0.00, "compute_inc": 0.70, "pronoun_reference": 0.58}, u_g)["label"] == "STILL_OVER_APPLIES"
    assert decide_selective_label(0.60, 0.86, u_g, u_g)["label"] == "LOST_THE_REPAIR"

    # Quick compute_inc generator check
    ci = generate_compute_inc_only(seed=20261299, n_per_form=16, exclude_prompts=set())
    for it in ci["A3"][:5]:
        aim_mod.parse_cinc_spans_any(it["prompt"], "A3", it["init_v"])
    for it in ci["B"][:5]:
        aim_mod.parse_cinc_spans_any(it["prompt"], "B", it["init_v"])
    print(json.dumps({
        "status": "SELF_TEST_PASS",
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
    device = torch.device("cuda:0")

    hf_hub = Path(args.hf_hub_dir)
    s2_ckpt_dir = Path(args.s2_ckpt_dir)
    out_ckpt_dir = Path(args.out_ckpt_dir)
    out_ckpt_dir.mkdir(parents=True, exist_ok=True)
    data_dir = Path(args.data_dir)
    out_p = Path(args.out_json)
    meta_sidecar = out_ckpt_dir / "selective_repair_p1_train_meta_20261206.json"
    bnd_ref = json.loads((OUT_DIR_DEFAULT / "exploratory_boundary_report.json").read_text())
    snap_06 = hf_hub / f"models--Qwen--Qwen3-0.6B-Base/snapshots/{REV_Q06}"

    tok = AutoTokenizer.from_pretrained(str(snap_06), local_files_only=True)
    pad_id = int(tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id)
    d10_tids = np.array([int(tok.encode(str(d), add_special_tokens=False)[0]) for d in range(10)], dtype=np.int32)
    tid_to_digit = {int(d10_tids[d]): str(d) for d in range(10)}
    tid_one = int(d10_tids[1])

    # =========================================================================
    # CPU INIT BEFORE GPU LOAD (Rule b)
    # =========================================================================
    print("[INIT] Building frozen eval splits & shared 8,000-item guarded train mix (CPU) ...", flush=True)
    excl, ev = collect_all_eval_prompts()
    c2, scope_eval = ev["c2"], ev["scope_eval"]
    lk2_fresh, lk3_fresh = ev["lk2_fresh"], ev["lk3_fresh"]
    tu_items, r1_fresh, th_fresh = ev["tu_items"], ev["r1_fresh"], ev["th_fresh"]

    assert gc_mod.prompts_sha256([it["prompt"] for f in gc_mod.FAMILIES_12 for fm in ("A", "B") for it in c2[f][fm]]) == bnd_ref["dataset_shas"]["census_confirm2_20261271"]
    assert gc_mod.prompts_sha256([x["prompt"] for x in lk2_fresh]) == bnd_ref["dataset_shas"]["lookup_2a_fresh_20261272"]
    assert gc_mod.prompts_sha256([x["prompt"] for x in lk3_fresh]) == bnd_ref["dataset_shas"]["lookup_3a_fresh_20261278"]
    assert gc_mod.prompts_sha256([x["prompt"] for x in r1_fresh]) == bnd_ref["dataset_shas"]["r1_fresh_20261273"]
    assert gc_mod.prompts_sha256([x["prompt"] for x in th_fresh]) == bnd_ref["dataset_shas"]["thread_fresh_20261277"]

    train_items, mix_meta = build_guarded_train_mix_20261280(tok, excl)
    pack = rt_mod.load_frames_pack_ids(str(data_dir / "live_sync_frames_pack.npz"))
    he_rows = json.loads((data_dir / "humaneval_164.json").read_text())
    mb_rows = json.loads((data_dir / "sanitized-mbpp.json").read_text())
    wt2_lines = json.loads((data_dir / "wikitext2_raw_test.json").read_text())
    vault_texts = [str(json.loads(l)["text"]) for l in (data_dir / "fresh_code_vault_1000.jsonl").read_text().splitlines() if l.strip()]
    r2_probs, _ = ob_mod.prepare_r2_r3_problems(he_rows, mb_rows, tok)
    n_r2 = len(r2_probs)
    assert n_r2 == 455

    # Pre-locate compute_inc A3/A2 & scope V1/V2 spans for 4-head attn read
    cinc_attn_data: dict[str, tuple[list[list[int]], list[int], list[int]]] = {}
    for fm in ("A3", "A2"):
        ids_l, pi_l, po_l = [], [], []
        for it in c2["compute_inc"]["A"]:
            pr = cw_mod.to_form_a3(it["prompt"]) if fm == "A3" else cw_mod.to_form_a2(it["prompt"])
            iv = str(int(it["ans_str"]) - 1)
            isp, osp = aim_mod.parse_cinc_spans_any(pr, fm, iv)
            ids_l.append(tok.encode(pr, add_special_tokens=True))
            pi_l.append(fb_mod.locate_single_char_tok(tok, pr, isp[0], isp[1], iv))
            po_l.append(fb_mod.locate_single_char_tok(tok, pr, osp[0], osp[1], "1"))
        cinc_attn_data[fm] = (ids_l, pi_l, po_l)

    scope_attn_data: dict[str, tuple[list[list[int]], list[int], list[int]]] = {}
    for v in ("V1", "V2"):
        for fm in ("A", "B"):
            ids_l, po_l, pi_l = [], [], []
            for it in scope_eval[v][fm]:
                pr = it["prompt"]
                ids_l.append(tok.encode(pr, add_special_tokens=True))
                po_l.append(fb_mod.locate_single_char_tok(tok, pr, it["outer_span"][0], it["outer_span"][1], it["ans_str"]))
                pi_l.append(fb_mod.locate_single_char_tok(tok, pr, it["inner_span"][0], it["inner_span"][1], it["comp_str"]))
            scope_attn_data[f"{v}_{fm}"] = (ids_l, po_l, pi_l)

    tu_ids = [tok.encode(x["prompt"], add_special_tokens=True) for x in tu_items]
    tu_ans_t = np.array([int(d10_tids[int(x["ans_val"])]) for x in tu_items], dtype=np.int32)
    print(f"[INIT OK] mix={mix_meta['n_total']} sha={mix_meta['mix_prompts_sha256'][:12]} counts={mix_meta['counts_by_group']} ({time.time()-t0:.1f}s)", flush=True)

    # Verify seed-matched S2 deltas exist
    s2_paths = {s: s2_ckpt_dir / f"delta_S2_L19_KV2_s{s}.pt" for s in SEEDS_3}
    s2_shas = {s: sha256_file(p) for s, p in s2_paths.items()}

    # Build arm schedule
    arm_jobs: list[dict[str, Any]] = []
    for gname, lkind, lr_v, from_s2, akey in GROUP_SPECS_P1:
        for sd in SEEDS_3:
            aname = f"{gname}_s{sd}"
            dfn = f"delta_{aname}.pt"
            arm_jobs.append({
                "arm": aname,
                "group": gname,
                "seed": sd,
                "loss_kind": lkind,
                "lr": lr_v,
                "starts_from_s2": from_s2,
                "aim_target_key": akey,
                "heads": HEAD_GROUPS_P1[gname],
                "delta_path": out_ckpt_dir / dfn,
                "delta_filename": dfn,
                "base_s2_path": s2_paths[sd] if from_s2 else None,
            })

    # =========================================================================
    # STAGE 1: TRAIN 24 NEW 500-STEP ARMS
    # =========================================================================
    saved_meta: dict[str, Any] = json.loads(meta_sidecar.read_text()) if meta_sidecar.exists() else {}
    need_train = [j for j in arm_jobs if not j["delta_path"].exists()]
    print(f"\n==================== [STAGE 1] TRAINING {len(need_train)}/24 GUARDED ARMS ====================", flush=True)

    stu = AutoModelForCausalLM.from_pretrained(str(snap_06), dtype=torch.bfloat16, attn_implementation="sdpa", local_files_only=True).to(device)
    stu.eval()
    base_sd_cpu = {k: v.detach().cpu().clone() for k, v in stu.state_dict().items()}

    # Mandatory startup logit parity assert
    with torch.inference_mode():
        chk = tu_ids[:8]; ml = max(len(x) for x in chk)
        ic = torch.full((8, ml), pad_id, dtype=torch.long, device=device)
        ac = torch.zeros((8, ml), dtype=torch.long, device=device)
        for bi, x in enumerate(chk):
            ic[bi, : len(x)] = torch.tensor(x, dtype=torch.long, device=device); ac[bi, : len(x)] = 1
        rl = stu(input_ids=ic, attention_mask=ac, use_cache=False).logits
        lc = torch.tensor([len(x) - 1 for x in chk], dtype=torch.long, device=device)
        rd10 = rl[torch.arange(8, device=device), lc].index_select(1, torch.tensor(d10_tids.tolist(), device=device)).float().cpu().numpy()
    _, c10 = bnd_mod.eval_final_fp32_batched(stu, chk, pad_id, d10_tids.tolist(), batch_size=8)
    max_lg_err = float(np.max(np.abs(c10 - rd10)))
    assert max_lg_err < 0.25, f"Startup parity fail: {max_lg_err}"
    unt_tu = bnd_mod.eval_tune_acc_noninvasive(stu, tu_ids, tu_ans_t, pad_id, device)
    assert 0.20 <= unt_tu <= 0.55
    print(f"  [PARITY OK] max|diff|={max_lg_err:.5f} | untouched tune400={unt_tu:.4f}", flush=True)

    if need_train:
        ref = AutoModelForCausalLM.from_pretrained(str(snap_06), dtype=torch.bfloat16, attn_implementation="sdpa", local_files_only=True).to(device)
        ref.eval()
        for p in ref.parameters():
            p.requires_grad_(False)
        aim_checked = False
        for idx_t, jb in enumerate(need_train):
            if jb["starts_from_s2"]:
                rt_mod.apply_saved_delta(stu, base_sd_cpu, jb["base_s2_path"])
                init_sd = {k: v.detach().cpu().clone() for k, v in stu.state_dict().items()}
                btag = f"S2_s{jb['seed']}"
            else:
                init_sd = base_sd_cpu
                btag = "step0"
            do_par = (jb["loss_kind"] == "AIM" and not aim_checked)
            tm = train_guarded_arm(
                stu=stu, ref=ref, init_sd_cpu=init_sd, train_items=train_items, pack=pack,
                pad_id=pad_id, device=device, heads=jb["heads"], loss_kind=jb["loss_kind"],
                lr=jb["lr"], steps=FULL_STEPS, warmup=FULL_WARMUP, seed=jb["seed"],
                save_delta_path=jb["delta_path"], base_tag=btag,
                aim_target_key=jb["aim_target_key"], verify_aim_parity=do_par,
            )
            if do_par:
                aim_checked = True
            if jb["starts_from_s2"]:
                tm["frozen_base_s2_delta"] = jb["base_s2_path"].name
                tm["frozen_base_s2_sha256"] = s2_shas[jb["seed"]]
                del init_sd
            saved_meta[jb["arm"]] = tm
            meta_sidecar.write_text(json.dumps(saved_meta, indent=2))
            print(
                f"  [TRAIN {idx_t+1:2d}/{len(need_train)}] {jb['arm']:17s} {tm['train_elapsed_sec']:5.1f}s "
                f"| fin={tm['final_step_metrics']} | par={tm['aim_parity_max_abs_diff']} | sha={tm['merge_audit']['delta_sha256'][:10]}",
                flush=True,
            )
        del ref
        gc.collect()
        torch.cuda.empty_cache()

    # =========================================================================
    # STAGE 2: FULL GPU EVAL (untouched + 24 Part 1 arms + S2_s101/TASK_s101 parity refs)
    # =========================================================================
    eval_list = ["untouched"] + [j["arm"] for j in arm_jobs]
    job_by_arm = {j["arm"]: j for j in arm_jobs}
    print(f"\n==================== [STAGE 2] FULL GPU EVAL ({len(eval_list)} ARMS) ====================", flush=True)

    all_cls_set: set[int] = set(int(x) for x in d10_tids)
    for fam in gc_mod.FAMILIES_12:
        for fm in ("A", "B"):
            for cs in c2[fam][fm][0]["classes_str"]:
                all_cls_set.add(int(tok.encode(str(cs), add_special_tokens=False)[0]))
    all_cls = sorted(all_cls_set)
    tid_to_cp = {t: i for i, t in enumerate(all_cls)}
    d10_cp = np.array([tid_to_cp[int(t)] for t in d10_tids], dtype=np.int64)

    st_prompts: list[str] = []
    st_meta: dict[str, tuple[int, int, np.ndarray, np.ndarray, np.ndarray]] = {}

    def _add_st(key: str, ps: list[str], ans_s: list[str], cmp_s: list[str], cls_s: list[str]) -> None:
        i0 = len(st_prompts); st_prompts.extend(ps)
        at = np.array([int(tok.encode(str(x), add_special_tokens=False)[0]) for x in ans_s], dtype=np.int32)
        ct = np.array([int(tok.encode(str(x), add_special_tokens=False)[0]) for x in cmp_s], dtype=np.int32)
        cl = np.array([int(tok.encode(str(x), add_special_tokens=False)[0]) for x in cls_s], dtype=np.int32)
        st_meta[key] = (i0, len(st_prompts), at, ct, cl)

    for fam in gc_mod.FAMILIES_12:
        for fm in ("A", "B"):
            its = c2[fam][fm]
            _add_st(f"c2:{fam}:{fm}", [x["prompt"] for x in its], [x["ans_str"] for x in its], [x["comp_str"] for x in its], its[0]["classes_str"])
        if fam in FAMS_3:
            its = c2[fam]["A"]
            _add_st(f"c2:{fam}:A2", [cw_mod.to_form_a2(x["prompt"]) for x in its], [x["ans_str"] for x in its], [x["comp_str"] for x in its], its[0]["classes_str"])
            _add_st(f"c2:{fam}:A3", [cw_mod.to_form_a3(x["prompt"]) for x in its], [x["ans_str"] for x in its], [x["comp_str"] for x in its], its[0]["classes_str"])

    for v in ("V1", "V2"):
        for fm in ("A", "B"):
            its = scope_eval[v][fm]
            _add_st(f"scope:{v}:{fm}", [x["prompt"] for x in its], [x["ans_str"] for x in its], [x["comp_str"] for x in its], its[0]["classes_str"])
        # Bonus comment-free scope Python A3 check (tests reliance on '# outer' line!)
        its_a = scope_eval[v]["A"]
        _add_st(f"scope:{v}:A_nocomment", [strip_scope_comment_py(x["prompt"]) for x in its_a], [x["ans_str"] for x in its_a], [x["comp_str"] for x in its_a], its_a[0]["classes_str"])

    _add_st("lk2_fresh", [x["prompt"] for x in lk2_fresh], [str(x["ans_val"]) for x in lk2_fresh], [str(x["stale_vals"][0]) for x in lk2_fresh], gc_mod.DIGITS_10)
    _add_st("lk3_fresh", [x["prompt"] for x in lk3_fresh], [str(x["ans_val"]) for x in lk3_fresh], [str(x["val_first"]) for x in lk3_fresh], gc_mod.DIGITS_10)
    st_ids = [tok.encode(p, add_special_tokens=True) for p in st_prompts]
    th_ids_t1 = [tok.encode(x["prompt"], add_special_tokens=True) for x in th_fresh]

    r2_fc_ids, r2_fc_tids, r2_fc_pos = [], [], []
    for cn in ob_mod.R2_CONDS:
        for pr in r2_probs:
            fc = pr["forced_choice"][cn]
            r2_fc_ids.append(fc["prefix_ids"])
            r2_fc_tids.append((fc["tid_fix"], fc["tid_bug"]))
            r2_fc_pos.append((fc["pos_fix_div"], fc["pos_bug_div"]))

    r1_prompts = [x["prompt"] for x in r1_fresh]
    r2_2c_prompts = [pr["prompts_r2"]["labelled_fixed_first"] for pr in r2_probs]
    r2_2c_maxnew = [min(192, max(48, pr["ref_tok_len"] + 40)) for pr in r2_probs]
    he_prompts = [r["prompt"] for r in he_rows]
    mb_prompts = [
        f'"""\n{r["prompt"]}\nExample test:\n{r["test_list"][0]}\n"""\n'
        f'{next((ln for ln in str(r["code"]).splitlines() if ln.lstrip().startswith("def ")), "")}\n'
        for r in mb_rows
    ]
    lk2_cells = [(x["layout"], bool(x["is_recent"])) for x in lk2_fresh]

    st_scores, cinc_attn_sc, scope_attn_sc, thread_scores, r2_fc_raw, nll_scores = {}, {}, {}, {}, {}, {}
    r1_gens, r2_2c_gens, he_gens, mb_gens = {}, {}, {}, {}

    for ai, arm_name in enumerate(eval_list):
        ta = time.time()
        if arm_name == "untouched":
            stu.load_state_dict(base_sd_cpu, strict=True)
        else:
            jb = job_by_arm[arm_name]
            if jb["starts_from_s2"]:
                rt_mod.apply_saved_delta(stu, base_sd_cpu, jb["base_s2_path"])
                s2_sd = {k: v.detach().cpu().clone() for k, v in stu.state_dict().items()}
                rt_mod.apply_saved_delta(stu, s2_sd, jb["delta_path"])
                del s2_sd
            else:
                rt_mod.apply_saved_delta(stu, base_sd_cpu, jb["delta_path"])
        stu.eval()

        ft1, clg = bnd_mod.eval_final_fp32_batched(stu, st_ids, pad_id, all_cls, batch_size=64)
        a_sc: dict[str, Any] = {}
        for k, (i0, i1, at, ct, cl) in st_meta.items():
            cp = np.array([tid_to_cp[int(t)] for t in cl], dtype=np.int64)
            t1 = ft1[i0:i1]
            pr = cl[np.argmax(clg[i0:i1][:, cp], axis=1)]
            ha = (t1 == at).astype(np.float64)
            rec: dict[str, Any] = {
                "said_any": round(float(ha.mean()), 5),
                "comp_any": round(float((t1 == ct).mean()), 5),
                "said_rst": round(float((pr == at).mean()), 5),
                "comp_rst": round(float((pr == ct).mean()), 5),
            }
            if ":compute_inc:" in k:
                p10 = d10_tids[np.argmax(clg[i0:i1][:, d10_cp], axis=1)]
                rec["said_10d"] = round(float((p10 == at).mean()), 5)
                rec["comp_initx_10d"] = round(float((p10 == ct).mean()), 5)
                rec["pred_digit_1_any"] = round(float((t1 == tid_one).mean()), 5)
                m_n1 = (ct != tid_one)
                rec["pred_digit_1_when_init_neq1"] = round(float(((t1 == tid_one) & m_n1).sum() / float(len(t1))), 5)
            if k == "lk2_fresh":
                rec["by_cell"] = {
                    f"{ly}_{'r' if rc else 'nr'}": round(float(np.mean([ha[i] for i, c in enumerate(lk2_cells) if c == (ly, rc)])), 5)
                    for ly, rc in sorted(set(lk2_cells))
                }
            a_sc[k] = rec
        st_scores[arm_name] = a_sc

        cinc_attn_sc[arm_name] = {fm: aim_mod.capture_4head_cinc_attn(stu, *cinc_attn_data[fm], pad_id=pad_id, batch_size=32) for fm in ("A3", "A2")}
        # Reuse capture_4head_cinc_attn (field init_x = outer, inc_one = inner on scope)
        scope_attn_sc[arm_name] = {}
        for sk in ("V1_A", "V2_A", "V1_B", "V2_B"):
            raw_s = aim_mod.capture_4head_cinc_attn(stu, *scope_attn_data[sk], pad_id=pad_id, batch_size=32)
            scope_attn_sc[arm_name][sk] = {h: {"outer": v["init_x"], "inner": v["inc_one"]} for h, v in raw_s.items()}

        # Thread check
        pt1, _ = bnd_mod.eval_final_fp32_batched(stu, th_ids_t1, pad_id, d10_tids.tolist(), batch_size=64)
        th_ids_t2 = [ids + [int(pt1[i])] for i, ids in enumerate(th_ids_t1)]
        pt2, _ = bnd_mod.eval_final_fp32_batched(stu, th_ids_t2, pad_id, d10_tids.tolist(), batch_size=64)
        cnts = Counter(wt_mod.classify_two_digit_answer(tid_to_digit.get(int(pt1[i])), tid_to_digit.get(int(pt2[i])), it) for i, it in enumerate(th_fresh))
        nth = float(len(th_fresh))
        thread_scores[arm_name] = {
            "exact_latest": round(cnts["exact_latest"] / nth, 5),
            "mixed_total": round((cnts["mixed_latest_stale"] + cnts["mixed_other_pair"]) / nth, 5),
            "unmapped_digit": round(cnts["unmapped_digit"] / nth, 5),
        }

        # Open-book R2 FC
        lf, lb, _, _ = ob_mod.capture_4head_attn_and_pair_logits(stu, r2_fc_ids, r2_fc_tids, r2_fc_pos, pad_id, batch_size=32)
        r2_fc_raw[arm_name] = {"lg_fix": lf, "lg_bug": lb}

        # WT2 & Vault NLL
        wt2, _ = rt_mod.sync_mod._eval_wikitext2_nll(stu, tok, wt2_lines)
        vlt, _ = rt_mod.sync_mod._eval_lm_nll_per_item(stu, tok, vault_texts)
        nll_scores[arm_name] = {"wt2_nll": round(float(wt2), 6), "vault_nll": round(float(vlt), 6)}

        # Greedy gens (batched cleanly within 24 GiB VRAM)
        r1_gens[arm_name] = [rt_mod.sync_mod._truncate_python_completion(s) for s in ob_mod.batch_greedy_generate(stu, tok, r1_prompts, [16] * len(r1_prompts), pad_id, batch_size=64)]
        r2_2c_gens[arm_name] = [rt_mod.sync_mod._truncate_python_completion(s) for s in ob_mod.batch_greedy_generate(stu, tok, r2_2c_prompts, r2_2c_maxnew, pad_id, batch_size=48)]
        he_gens[arm_name] = [rt_mod.sync_mod._truncate_python_completion(s) for s in ob_mod.batch_greedy_generate(stu, tok, he_prompts, [192] * len(he_prompts), pad_id, batch_size=48)]
        mb_gens[arm_name] = [rt_mod.sync_mod._truncate_python_completion(s) for s in ob_mod.batch_greedy_generate(stu, tok, mb_prompts, [192] * len(mb_prompts), pad_id, batch_size=64)]

        print(
            f"  [EVAL {ai+1:2d}/{len(eval_list)}] {arm_name:17s} ({time.time()-ta:4.1f}s) | "
            f"lk2={a_sc['lk2_fresh']['said_any']:.3f} l3A3={a_sc['c2:lookup_3assign:A3']['said_any']:.3f} "
            f"cIncA3/A2={a_sc['c2:compute_inc:A3']['said_any']:.3f}/{a_sc['c2:compute_inc:A2']['said_any']:.3f} "
            f"scPy={a_sc['scope:V1:A']['said_any']:.2f}/{a_sc['scope:V2:A']['said_any']:.2f} "
            f"scPr={a_sc['scope:V1:B']['said_any']:.2f}/{a_sc['scope:V2:B']['said_any']:.2f} "
            f"vsA={a_sc['c2:var_shadowing:A']['said_any']:.2f} wt2={wt2:.4f}",
            flush=True,
        )

    # STRICT RULE (b): UNLOAD GPU COMPLETELY BEFORE CPU SANDBOX!
    del stu, base_sd_cpu
    gc.collect()
    torch.cuda.empty_cache()

    # =========================================================================
    # STAGE 3: DEDUPLICATED CPU SANDBOX (GPU EMPTY)
    # =========================================================================
    print("\n==================== [STAGE 3] DEDUPLICATED CPU SANDBOX (GPU UNLOADED) ====================", flush=True)
    tsb = time.time()
    uniq_codes: dict[str, str] = {}
    r1_keys, r2_keys, he_keys, mb_keys = {}, {}, {}, {}

    def _reg(code: str) -> str:
        hk = hashlib.sha256(code.encode("utf-8", errors="replace")).hexdigest()[:24]
        if hk not in uniq_codes:
            uniq_codes[hk] = code
        return hk

    for arm in eval_list:
        r1_keys[arm] = [_reg(((x["preamble"] + "\n" if x["preamble"] else "") + x["stub"] + g + "\n" + x["test_code"])) for x, g in zip(r1_fresh, r1_gens[arm])]
        r2_keys[arm] = [_reg(pr["imports_prefix"] + pr["stub"] + g + pr["test_tail"]) for pr, g in zip(r2_probs, r2_2c_gens[arm])]
        he_keys[arm] = [_reg(r["prompt"] + g + "\n" + r["test"] + f"\ncheck({r['entry_point']})\n") for r, g in zip(he_rows, he_gens[arm])]
        mb_keys[arm] = [_reg("\n".join(r.get("test_imports", [])) + "\n" + mp + g + "\n" + "\n".join(r["test_list"]) + "\n") for r, mp, g in zip(mb_rows, mb_prompts, mb_gens[arm])]

    print(f"  Executing {len(uniq_codes)} unique scripts (4 workers, timeout=5s) ...", flush=True)
    sb_res = bnd_mod.run_dedup_sandbox(uniq_codes, max_workers=4, timeout_sec=5.0)
    print(f"  Sandbox done in {time.time()-tsb:.1f}s ({sum(sb_res.values())}/{len(sb_res)} passed)", flush=True)
    del uniq_codes, r1_gens, r2_2c_gens, he_gens, mb_gens

    r1_hits = {a: np.array([1.0 if sb_res[k] else 0.0 for k in r1_keys[a]], dtype=np.float64) for a in eval_list}
    r2_hits = {a: np.array([1.0 if sb_res[k] else 0.0 for k in r2_keys[a]], dtype=np.float64) for a in eval_list}
    he_hits = {a: np.array([1.0 if sb_res[k] else 0.0 for k in he_keys[a]], dtype=np.float64) for a in eval_list}
    mb_hits = {a: np.array([1.0 if sb_res[k] else 0.0 for k in mb_keys[a]], dtype=np.float64) for a in eval_list}
    r1_stale_m = np.array([bool(x["stale"]) for x in r1_fresh])
    r1_comp_m = np.array([bool(x["compute"]) for x in r1_fresh])

    def _ord_vec(a: str) -> np.ndarray:
        lf, lb = r2_fc_raw[a]["lg_fix"], r2_fc_raw[a]["lg_bug"]
        s2 = (lf[2 * n_r2 : 3 * n_r2] > lb[2 * n_r2 : 3 * n_r2]).astype(np.float64)
        s3 = (lb[3 * n_r2 : 4 * n_r2] > lf[3 * n_r2 : 4 * n_r2]).astype(np.float64)
        return 0.5 * ((2.0 * s2 - 1.0) + (2.0 * s3 - 1.0))

    def _lff_vec(a: str) -> np.ndarray:
        return (r2_fc_raw[a]["lg_fix"][n_r2 : 2 * n_r2] > r2_fc_raw[a]["lg_bug"][n_r2 : 2 * n_r2]).astype(np.float64)

    u_ord = _ord_vec("untouched")
    u_lff = _lff_vec("untouched")
    u_wt2 = nll_scores["untouched"]["wt2_nll"]
    u_vlt = nll_scores["untouched"]["vault_nll"]

    # Reference R0 (TASK_3s) help mean from BOUNDARY (3af7d4b) for both A3 & A2
    r0_bnd = bnd_ref["group_3seed_summary"]["TASK_3s"]
    r0_a2_pool = r0_bnd["c2_all12_pooled_any"]
    r0_a3_pool = dict(r0_a2_pool)
    for f3 in FAMS_3:
        r0_a3_pool[f3] = 0.5 * (r0_bnd["c2_nocomment_A3"][f"{f3}_any"] + r0_bnd["c2_all12_per_form"][f3]["B"]["any"])
    r0_help_a3 = float(np.mean([r0_a3_pool[f] for f in HELP_5_FAMS]))
    r0_help_a2 = float(np.mean([r0_a2_pool[f] for f in HELP_5_FAMS]))

    def _pool_12(arms: list[str], use_a3: bool) -> dict[str, float]:
        out_p12 = {}
        for fam in gc_mod.FAMILIES_12:
            fa = ("A3" if use_a3 else "A2") if fam in FAMS_3 else "A"
            out_p12[fam] = round(float(np.mean([0.5 * (st_scores[a][f"c2:{fam}:{fa}"]["said_any"] + st_scores[a][f"c2:{fam}:B"]["said_any"]) for a in arms])), 5)
        return out_p12

    unt_p12_a3 = _pool_12(["untouched"], True)
    unt_p12_a2 = _pool_12(["untouched"], False)

    grp_map = {"untouched": ["untouched"]}
    for gname, *_ in GROUP_SPECS_P1:
        grp_map[gname] = [f"{gname}_s{s}" for s in SEEDS_3]

    grp_summary: dict[str, Any] = {}
    for gi, (gname, arms) in enumerate(grp_map.items()):
        p_n = 0 if gname == "untouched" else rt_mod.head_kv_spec(HEAD_GROUPS_P1[gname])["n_trainable_params"]
        p12_a3 = _pool_12(arms, True)
        p12_a2 = _pool_12(arms, False)
        sel_a3 = decide_selective_label(float(np.mean([p12_a3[f] for f in HELP_5_FAMS])), r0_help_a3, {g: p12_a3[g] for g in GUARD_3_FAMS}, {g: unt_p12_a3[g] for g in GUARD_3_FAMS})
        sel_a2 = decide_selective_label(float(np.mean([p12_a2[f] for f in HELP_5_FAMS])), r0_help_a2, {g: p12_a2[g] for g in GUARD_3_FAMS}, {g: unt_p12_a2[g] for g in GUARD_3_FAMS})

        sc_v1a = float(np.mean([st_scores[a]["scope:V1:A"]["said_any"] for a in arms]))
        sc_v2a = float(np.mean([st_scores[a]["scope:V2:A"]["said_any"] for a in arms]))
        sc_v1b = float(np.mean([st_scores[a]["scope:V1:B"]["said_any"] for a in arms]))
        sc_v2b = float(np.mean([st_scores[a]["scope:V2:B"]["said_any"] for a in arms]))
        sc_v1a_nc = float(np.mean([st_scores[a]["scope:V1:A_nocomment"]["said_any"] for a in arms]))
        sc_v2a_nc = float(np.mean([st_scores[a]["scope:V2:A_nocomment"]["said_any"] for a in arms]))

        ord_m = np.mean([_ord_vec(a) for a in arms], axis=0)
        lff_m = np.mean([_lff_vec(a) for a in arms], axis=0)
        r1_m = np.mean([r1_hits[a] for a in arms], axis=0)
        r2_m = np.mean([r2_hits[a] for a in arms], axis=0)
        he_m = np.mean([he_hits[a] for a in arms], axis=0)
        mb_m = np.mean([mb_hits[a] for a in arms], axis=0)
        d_ord_ci = bnd_mod.boot_ci_975(ord_m - u_ord, seed=202612860 + gi * 10 + 1)
        lk2_mean = float(np.mean([st_scores[a]["lk2_fresh"]["said_any"] for a in arms]))

        grp_summary[gname] = {
            "arms": arms,
            "n_trainable_params": p_n,
            "trainable_weight_pct": round(100.0 * p_n / 596049920.0, 4),
            "lookup_2a_fresh_1280": round(lk2_mean, 5),
            "lookup_2a_fresh_per_seed": [st_scores[a]["lk2_fresh"]["said_any"] for a in arms],
            "lookup_3a_fresh_1280": round(float(np.mean([st_scores[a]["lk3_fresh"]["said_any"] for a in arms])), 5),
            "c2_primary_A3": {
                "lookup_2assign_any": round(float(np.mean([st_scores[a]["c2:lookup_2assign:A3"]["said_any"] for a in arms])), 5),
                "lookup_3assign_any": round(float(np.mean([st_scores[a]["c2:lookup_3assign:A3"]["said_any"] for a in arms])), 5),
                "compute_inc_any": round(float(np.mean([st_scores[a]["c2:compute_inc:A3"]["said_any"] for a in arms])), 5),
                "compute_inc_rst8": round(float(np.mean([st_scores[a]["c2:compute_inc:A3"]["said_rst"] for a in arms])), 5),
                "compute_inc_initx_10d": round(float(np.mean([st_scores[a]["c2:compute_inc:A3"]["comp_initx_10d"] for a in arms])), 5),
                "compute_inc_pred_1_any": round(float(np.mean([st_scores[a]["c2:compute_inc:A3"]["pred_digit_1_any"] for a in arms])), 5),
                "compute_inc_pred_1_neq1": round(float(np.mean([st_scores[a]["c2:compute_inc:A3"]["pred_digit_1_when_init_neq1"] for a in arms])), 5),
                "per_seed_compute_inc_any": [st_scores[a]["c2:compute_inc:A3"]["said_any"] for a in arms],
            },
            "c2_hinted_A2": {
                "lookup_2assign_any": round(float(np.mean([st_scores[a]["c2:lookup_2assign:A2"]["said_any"] for a in arms])), 5),
                "lookup_3assign_any": round(float(np.mean([st_scores[a]["c2:lookup_3assign:A2"]["said_any"] for a in arms])), 5),
                "compute_inc_any": round(float(np.mean([st_scores[a]["c2:compute_inc:A2"]["said_any"] for a in arms])), 5),
                "compute_inc_rst8": round(float(np.mean([st_scores[a]["c2:compute_inc:A2"]["said_rst"] for a in arms])), 5),
                "compute_inc_pred_1_neq1": round(float(np.mean([st_scores[a]["c2:compute_inc:A2"]["pred_digit_1_when_init_neq1"] for a in arms])), 5),
            },
            "scope_v1_v2_20261270": {
                "python_A": {
                    "V1": round(sc_v1a, 5), "V2": round(sc_v2a, 5),
                    "V1_per_seed": [st_scores[a]["scope:V1:A"]["said_any"] for a in arms],
                    "V2_per_seed": [st_scores[a]["scope:V2:A"]["said_any"] for a in arms],
                    "tracks_scope_ge_090_both": bool(sc_v1a >= 0.90 and sc_v2a >= 0.90),
                    "label": "TRACKS_SCOPE" if (sc_v1a >= 0.90 and sc_v2a >= 0.90) else fb_mod.decide_scope_label(sc_v1a, sc_v2a),
                },
                "python_A_nocomment_diag": {
                    "V1": round(sc_v1a_nc, 5), "V2": round(sc_v2a_nc, 5),
                    "tracks_scope_ge_090_both": bool(sc_v1a_nc >= 0.90 and sc_v2a_nc >= 0.90),
                },
                "prose_B": {
                    "V1": round(sc_v1b, 5), "V2": round(sc_v2b, 5),
                    "V1_per_seed": [st_scores[a]["scope:V1:B"]["said_any"] for a in arms],
                    "V2_per_seed": [st_scores[a]["scope:V2:B"]["said_any"] for a in arms],
                    "tracks_scope_ge_090_both": bool(sc_v1b >= 0.90 and sc_v2b >= 0.90),
                    "label": "TRACKS_SCOPE" if (sc_v1b >= 0.90 and sc_v2b >= 0.90) else fb_mod.decide_scope_label(sc_v1b, sc_v2b),
                },
            },
            "two_rules_clause_V1_V2_ge080_lk2_ge095": score_two_rules_pass(sc_v1a, sc_v2a, lk2_mean),
            "c2_var_shadowing": {
                "A_any": round(float(np.mean([st_scores[a]["c2:var_shadowing:A"]["said_any"] for a in arms])), 5),
                "B_any": round(float(np.mean([st_scores[a]["c2:var_shadowing:B"]["said_any"] for a in arms])), 5),
                "pooled_any": p12_a3["var_shadowing"],
            },
            "held_out_families_pooled": {
                "instruction_override": p12_a3["instruction_override"],
                "pronoun_reference": p12_a3["pronoun_reference"],
                "alias_chain": p12_a3["alias_chain"],
            },
            "c2_all12_pooled_A3": p12_a3,
            "c2_all12_pooled_A2": p12_a2,
            "selective_verdict_A3": sel_a3,
            "selective_verdict_A2": sel_a2,
            "compute_inc_4head_attn_mean": {
                fm: {h: {"init_x": round(float(np.mean([cinc_attn_sc[a][fm][h]["init_x"] for a in arms])), 4), "inc_one": round(float(np.mean([cinc_attn_sc[a][fm][h]["inc_one"] for a in arms])), 4)} for h in sorted(cinc_attn_sc[arms[0]][fm])}
                for fm in ("A3", "A2")
            },
            "scope_4head_attn_mean": {
                sk: {h: {"outer": round(float(np.mean([scope_attn_sc[a][sk][h]["outer"] for a in arms])), 4), "inner": round(float(np.mean([scope_attn_sc[a][sk][h]["inner"] for a in arms])), 4)} for h in sorted(scope_attn_sc[arms[0]][sk])}
                for sk in ("V1_A", "V2_A", "V1_B", "V2_B")
            },
            "thread_check_fresh_480": {
                "exact_latest": round(float(np.mean([thread_scores[a]["exact_latest"] for a in arms])), 5),
                "mixed_total": round(float(np.mean([thread_scores[a]["mixed_total"] for a in arms])), 5),
                "unmapped_digit": round(float(np.mean([thread_scores[a]["unmapped_digit"] for a in arms])), 5),
            },
            "open_book_R1_fresh_640": {
                "note": "OPEN-BOOK SCORE ONLY",
                "overall": round(float(r1_m.mean()), 5),
                "minus_unt": bnd_mod.boot_ci_975(r1_m - r1_hits["untouched"], seed=202612860 + gi * 10 + 2),
                "stale_320": round(float(r1_m[r1_stale_m].mean()), 5),
                "fresh_320": round(float(r1_m[~r1_stale_m].mean()), 5),
                "use_320": round(float(r1_m[~r1_comp_m].mean()), 5),
                "compute_320": round(float(r1_m[r1_comp_m].mean()), 5),
            },
            "open_book_R2_455": {
                "note": "OPEN-BOOK SCORE ONLY",
                "fc_lff_outrank": round(float(lff_m.mean()), 5),
                "fc_lff_minus_unt": bnd_mod.boot_ci_975(lff_m - u_lff, seed=202612860 + gi * 10 + 3),
                "fc_ORDER_2nd_minus_1st": round(float(ord_m.mean()), 5),
                "fc_ORDER_minus_unt": d_ord_ci,
                "gen_2c_lff_pass": round(float(r2_m.mean()), 5),
                "gen_2c_lff_minus_unt": bnd_mod.boot_ci_975(r2_m - r2_hits["untouched"], seed=202612860 + gi * 10 + 4),
            },
            "cost_measures": {
                "note": "HumanEval and MBPP reported strictly as cost measures; no gain claimed.",
                "wt2_nll": round(float(np.mean([nll_scores[a]["wt2_nll"] for a in arms])), 6),
                "dWT2": round(float(np.mean([nll_scores[a]["wt2_nll"] - u_wt2 for a in arms])), 6),
                "dVault": round(float(np.mean([nll_scores[a]["vault_nll"] - u_vlt for a in arms])), 6),
                "HE_pass1": round(float(he_m.mean()), 5),
                "HE_minus_unt": bnd_mod.boot_ci_975(he_m - he_hits["untouched"], seed=202612860 + gi * 10 + 5),
                "MBPP_pass1": round(float(mb_m.mean()), 5),
                "MBPP_minus_unt": bnd_mod.boot_ci_975(mb_m - mb_hits["untouched"], seed=202612860 + gi * 10 + 6),
            },
        }

    # Score registered comparative predictions
    p_s2g = grp_summary["S2g"]["two_rules_clause_V1_V2_ge080_lk2_ge095"]
    p_s4g = grp_summary["S4g"]["two_rules_clause_V1_V2_ge080_lk2_ge095"]
    p_spl = grp_summary["SPLIT"]["two_rules_clause_V1_V2_ge080_lk2_ge095"]
    two_rules_s2_s4 = "TWO_RULES_FIT" if p_s2g else ("TWO_RULES_NEED_ROOM" if p_s4g else "NEITHER")
    two_rules_s2_split = "TWO_RULES_FIT" if p_s2g else ("TWO_RULES_NEED_ROOM" if p_spl else "NEITHER")

    aim_one_c = grp_summary["S2g_AIM"]["c2_primary_A3"]["compute_inc_any"]
    aim_ini_c = grp_summary["S2g_AIM_init"]["c2_primary_A3"]["compute_inc_any"]
    aim_gap_a3 = round(aim_one_c - aim_ini_c, 5)
    both_lk2_90 = bool(grp_summary["S2g_AIM"]["lookup_2a_fresh_1280"] >= 0.90 and grp_summary["S2g_AIM_init"]["lookup_2a_fresh_1280"] >= 0.90)
    if aim_gap_a3 >= 0.30 and both_lk2_90:
        op_lbl = "OPERAND_SPLIT_CAUSAL"
    elif abs(aim_gap_a3) < 0.10:
        op_lbl = "NOT_CAUSAL"
    else:
        op_lbl = "MIXED"

    def _hit_split_triad(gn: str) -> bool:
        g = grp_summary[gn]
        return bool(g["scope_v1_v2_20261270"]["python_A"]["V1"] >= 0.50 and g["scope_v1_v2_20261270"]["python_A"]["V2"] >= 0.90 and g["c2_primary_A3"]["compute_inc_any"] >= 0.60)

    preds_scored = {
        "two_rules_S2g_vs_S4g": {"prediction": "TWO_RULES_NEED_ROOM", "reading": two_rules_s2_s4, "S2g_pass": p_s2g, "S4g_pass": p_s4g},
        "two_rules_S2g_vs_SPLIT": {"reading": two_rules_s2_split, "S2g_pass": p_s2g, "SPLIT_pass": p_spl},
        "two_rules_S2g_AIM_pass": grp_summary["S2g_AIM"]["two_rules_clause_V1_V2_ge080_lk2_ge095"],
        "two_rules_S2g_AIM_init_pass": grp_summary["S2g_AIM_init"]["two_rules_clause_V1_V2_ge080_lk2_ge095"],
        "operand_split_causal_1440_item1": {
            "prediction": "OPERAND_SPLIT_CAUSAL",
            "reading": op_lbl,
            "S2g_AIM_cinc_A3": aim_one_c,
            "S2g_AIM_init_cinc_A3": aim_ini_c,
            "gap_A3_AIM_minus_init": aim_gap_a3,
            "S2g_AIM_cinc_A2": grp_summary["S2g_AIM"]["c2_hinted_A2"]["compute_inc_any"],
            "S2g_AIM_init_cinc_A2": grp_summary["S2g_AIM_init"]["c2_hinted_A2"]["compute_inc_any"],
            "S2g_AIM_lk2_fresh": grp_summary["S2g_AIM"]["lookup_2a_fresh_1280"],
            "S2g_AIM_init_lk2_fresh": grp_summary["S2g_AIM_init"]["lookup_2a_fresh_1280"],
            "both_lk2_ge_090": both_lk2_90,
            "note_raw_gap_ge_030_regardless_lk2": bool(aim_gap_a3 >= 0.30),
        },
        "split_pred_1440_item2": {
            "SPLIT_meets_all3": _hit_split_triad("SPLIT"),
            "S2g_meets_all3": _hit_split_triad("S2g"),
            "S4g_meets_all3": _hit_split_triad("S4g"),
            "pred_supported": bool(_hit_split_triad("SPLIT") and not _hit_split_triad("S2g")),
        },
    }

    report = {
        "status": "OK",
        "part": "SELECTIVE_REPAIR_PART_1_OF_2",
        "authority_ref": "~09:45 Item 3, ~12:10 Item 2, ~13:35 Item 5, ~14:15 Item 3, ~14:40 Items 1-2, ~14:48 Item 1",
        "primary_form_note": "A3 (clean ending 'assert {name} == ', no comment) is primary; A2 & A reported alongside.",
        "open_book_disclaimer": "R1 and R2 numbers are OPEN-BOOK SCORES ONLY.",
        "zero_text_stored": True,
        "script_sha256": sha256_file(Path(__file__)),
        "guarded_train_mix_meta": mix_meta,
        "frozen_base_s2_shas": {f"s{k}": v for k, v in s2_shas.items()},
        "help_5_families": list(HELP_5_FAMS),
        "guard_3_families": list(GUARD_3_FAMS),
        "r0_task_3s_ref_help_mean": {"A3": round(r0_help_a3, 5), "A2": round(r0_help_a2, 5)},
        "delta_sha256s": {j["arm"]: sha256_file(j["delta_path"]) for j in arm_jobs},
        "train_meta": saved_meta,
        "predictions_scored": preds_scored,
        "group_3seed_summary": grp_summary,
        "per_arm_single_token": st_scores,
        "per_arm_cinc_4head_attn": cinc_attn_sc,
        "per_arm_scope_4head_attn": scope_attn_sc,
        "per_arm_thread": thread_scores,
        "per_arm_nll": nll_scores,
        "per_arm_open_book_R1_rate": {a: round(float(r1_hits[a].mean()), 5) for a in eval_list},
        "per_arm_open_book_R2_2c_rate": {a: round(float(r2_hits[a].mean()), 5) for a in eval_list},
        "per_arm_cost_HE_rate": {a: round(float(he_hits[a].mean()), 5) for a in eval_list},
        "per_arm_cost_MBPP_rate": {a: round(float(mb_hits[a].mean()), 5) for a in eval_list},
        "elapsed_sec": round(time.time() - t0, 2),
    }

    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(report, indent=2) + "\n")
    r_sha = sha256_file(out_p)
    print("\n==================== SUMMARY ====================", flush=True)
    print("  PREDICTIONS:", json.dumps(preds_scored), flush=True)
    for g in grp_map:
        gs = grp_summary[g]
        sp = gs["scope_v1_v2_20261270"]
        print(
            f"  [{g:12s}] lk2={gs['lookup_2a_fresh_1280']:.3f} l3A3={gs['c2_primary_A3']['lookup_3assign_any']:.3f} "
            f"cIncA3/A2={gs['c2_primary_A3']['compute_inc_any']:.3f}/{gs['c2_hinted_A2']['compute_inc_any']:.3f} "
            f"Py={sp['python_A']['V1']:.2f}/{sp['python_A']['V2']:.2f}({sp['python_A']['label'][:6]}) "
            f"Pr={sp['prose_B']['V1']:.2f}/{sp['prose_B']['V2']:.2f} "
            f"vs={gs['c2_var_shadowing']['pooled_any']:.3f} pron={gs['held_out_families_pooled']['pronoun_reference']:.3f} "
            f"io={gs['held_out_families_pooled']['instruction_override']:.3f} "
            f"sel={gs['selective_verdict_A3']['label']:18s} "
            f"R1={gs['open_book_R1_fresh_640']['overall']:.3f}(fr={gs['open_book_R1_fresh_640']['fresh_320']:.3f}) "
            f"ORDd={gs['open_book_R2_455']['fc_ORDER_minus_unt']['mean']:+.3f} dWT2={gs['cost_measures']['dWT2']:+.5f}",
            flush=True,
        )
    print(f"[DONE] Wrote {out_p.name} ({out_p.stat().st_size/1024:.1f} KB, sha={r_sha}) in {report['elapsed_sec']:.1f}s", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("self-test", "run"), required=True)
    ap.add_argument("--hf-hub-dir", default=str(Path.home() / ".cache/huggingface/hub"))
    ap.add_argument("--s2-ckpt-dir", default=str(Path.home() / "systemone/saved_livesync_ckpts/chooser_retrain"))
    ap.add_argument("--out-ckpt-dir", default=str(Path.home() / "systemone/saved_livesync_ckpts/selective_repair"))
    ap.add_argument("--data-dir", default=str(Path.home() / "systemone/saved_livesync_ckpts/dreamer_data_backup/data"))
    ap.add_argument("--out-json", default=str(OUT_DIR_DEFAULT / "exploratory_selective_repair_part1_report.json"))
    args = ap.parse_args()
    if args.mode == "self-test":
        mode_self_test()
    else:
        mode_run(args)


if __name__ == "__main__":
    main()
