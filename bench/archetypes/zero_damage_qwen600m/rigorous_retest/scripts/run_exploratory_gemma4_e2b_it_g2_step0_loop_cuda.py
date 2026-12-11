#!/usr/bin/env python3
"""
Exploratory Phase G2 Step 0 — LOOP, NO WEIGHT CHANGE (`google/gemma-4-E2B-it`, forward-only).

Authority:
  AUTHOR'S NOTE (2026-12-07 ~09:35 PT) & (~10:10 PT Section 3) (paper agent).
  Zero training, exploratory, zero paper/ edits, zero raw prompt/reply text stored.

Two-stage forward-only test on 10 cells (n = 160 each = 1,600 items):
  - All 8 WEAK_8 cells:
      s3a:kv_log_not_recent, s3a:kv_log_recent,
      s3a:table_rows_not_recent, s3a:table_rows_recent,
      scope_V1:py_nocmt, scope_V2:prose, scope_V2:py_cmt, scope_V2:py_nocmt
  - Plus s3a:python_assign_not_recent and c2:lookup_3assign:A3.

Conditions (all evaluated with fp32 next-token readout w/ softcap=30.0):
  1. BASELINE: exact G1 `primary` form (no Stage 1).
  2. LOOP:
     - Stage 1: chat template, no prefill, enable_thinking=False, greedy <= 96 new tokens.
       Instructs model to restate the given lines in plain sentences in its own words.
     - Stage 2: append "\nAnswer: " (or "Answer: " if Stage 1 ended in newline) directly
       after the model's Stage-1 reply tokens inside the assistant turn, read next token.
  3. CONTROL_GEN (registered primary control):
     - Stage 1: same chat template, no prefill, greedy <= 96 new tokens, instructing the
       model to repeat ONLY the final question/query line word for word.
     - Stage 2: append answer stem directly after Stage-1 tokens, read next token.
  4. CONTROL_VERBATIM (descriptive companion control, no generation):
     - Stage 1 text is exact verbatim final line of raw_prompt; Stage 2 appends "\nAnswer: ".

Stage-1 content checks (COUNTS ONLY — ZERO text saved; only SHA-256 of replies):
  - Cut-off count (no EOS token in {1, 106} within 96 tokens) & mean reply token length.
  - s3a:kv_log_not_recent (and recent): newest value appears, after older values of asked name.
  - scope_V1:py_nocmt & scope_V2:py_nocmt (and all scope): both candidate values appear.
  - s3a:table_rows_not_recent & recent (~10:10 PT Sec 3): asked name's latest value appears;
    and whether restatement contains any digit not in the prompt (both 0..9 and 1..9 tracked).

Registered reading (~09:35 PT, WEAK_8):
  - LOOP_HELPS if WEAK_8(LOOP) >= WEAK_8(BASELINE) + 0.15 AND WEAK_8(LOOP) >= WEAK_8(CONTROL) + 0.15.
  - NO_LOOP_GAIN otherwise.
  (Companion WEAK_6, moved4, stuck4, and CONTROL_VERBATIM check co-reported.)

Referee prediction (~09:35 PT, logged before running):
  LOOP_HELPS, mostly through key-value and scope. Tables stay under 0.20.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import sys
import time
from typing import Any

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import run_exploratory_5model_forward_bundle_cuda as fb_mod  # noqa: E402
import run_exploratory_boundary_cuda as bnd_mod  # noqa: E402
import run_exploratory_clean_wording_and_hint_cuda as cw_mod  # noqa: E402
import run_exploratory_gap_census_and_teacher_aim_cuda as gc_mod  # noqa: E402
import run_exploratory_gemma4_e2b_it_g1_find_cuda as g1_mod  # noqa: E402
import run_exploratory_gemma4_e2b_it_g1h_error_audit_cuda as g1h_mod  # noqa: E402
import run_exploratory_gemma4_e2b_it_g2_step1_stack_cuda as g2s1_mod  # noqa: E402
import run_exploratory_gemma4_e2b_repair_pilot_cuda as gp_mod  # noqa: E402
import run_exploratory_selective_repair_part1_cuda as sr1_mod  # noqa: E402

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

REV_E2B_IT = g1_mod.REV_E2B_IT
PAD_ID = g1_mod.PAD_ID
BOS_ID = g1_mod.BOS_ID
EOS_IDS = tuple(int(x) for x in g1_mod.EOS_IDS)
MAX_NEW_STAGE1 = 96

WEAK_8: tuple[str, ...] = (
    "s3a:kv_log_not_recent",
    "s3a:kv_log_recent",
    "s3a:table_rows_not_recent",
    "s3a:table_rows_recent",
    "scope_V1:py_nocmt",
    "scope_V2:prose",
    "scope_V2:py_cmt",
    "scope_V2:py_nocmt",
)
WEAK_6: tuple[str, ...] = (
    "s3a:kv_log_not_recent",
    "s3a:kv_log_recent",
    "scope_V1:py_nocmt",
    "scope_V2:prose",
    "scope_V2:py_cmt",
    "scope_V2:py_nocmt",
)
MOVED_4: tuple[str, ...] = (
    "s3a:kv_log_not_recent",
    "s3a:kv_log_recent",
    "scope_V2:prose",
    "scope_V2:py_cmt",
)
STUCK_4: tuple[str, ...] = (
    "s3a:table_rows_not_recent",
    "s3a:table_rows_recent",
    "scope_V1:py_nocmt",
    "scope_V2:py_nocmt",
)
EXTRA_2: tuple[str, ...] = (
    "s3a:python_assign_not_recent",
    "c2:lookup_3assign:A3",
)
ALL_10: tuple[str, ...] = WEAK_8 + EXTRA_2

LOOP_PREFIX = (
    "Restate the given lines below in plain sentences in your own words, "
    "keeping every name and value in order. Do not give the final answer yet.\n\n"
)
CTRL_PREFIX = (
    "Repeat only the final question or query line from below, word for word, "
    "without restating the other lines or answering.\n\n"
)
STAGE2_STEM_NL = "\nAnswer: "
STAGE2_STEM_BARE = "Answer: "

PROMPT_SPECS = {
    "loop_stage1_prefix": LOOP_PREFIX,
    "ctrl_stage1_prefix": CTRL_PREFIX,
    "stage1_max_new_tokens": MAX_NEW_STAGE1,
    "stage1_decoding": "greedy (do_sample=False, enable_thinking=False, no prefill)",
    "stage2_stem": "append '\\nAnswer: ' (or 'Answer: ' if reply ends with '\\n') inside assistant turn after stage-1 text (EOS stripped)",
    "baseline": "exact G1 primary prompt form (spec 69c3c95d...)",
}

REFEREE_PRED = (
    "LOOP_HELPS, mostly through key-value and scope. Tables stay under 0.20."
)


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def digit_positions(text: str, d: str) -> list[int]:
    """Character start offsets of standalone single digit d in text."""
    return [m.start() for m in re.finditer(rf"(?<!\d){re.escape(d)}(?!\d)", text)]


def all_digits_in_text(text: str) -> tuple[set[str], set[str]]:
    """Return (standalone_single_digits, all_digit_chars) in text."""
    standalone = set(re.findall(r"(?<!\d)\d(?!\d)", text))
    any_char = set(re.findall(r"\d", text))
    return standalone, any_char


def check_kv_restatement(text: str, ans_d: str, first_d: str, mid_d: str) -> dict[str, bool]:
    pa = digit_positions(text, ans_d)
    pf = digit_positions(text, first_d)
    pm = digit_positions(text, mid_d)
    has_a = len(pa) > 0
    has_f = len(pf) > 0
    has_m = len(pm) > 0
    all3 = has_a and has_f and has_m
    # Newest appears strictly after both older values (when all 3 appear: max(pa) > max(pf) and max(pa) > max(pm))
    after_all_older = bool(all3 and max(pa) > max(pf) and max(pa) > max(pm))
    # Also strict ordering first < mid < newest using first appearance
    strict_f_m_a = bool(all3 and min(pf) < min(pm) < max(pa))
    # Also newest appears and is after whichever older values appeared (including if neither older appeared)
    older_max = max((pf + pm), default=-1)
    after_present_older = bool(has_a and max(pa) > older_max)
    return {
        "newest_appears": has_a,
        "first_appears": has_f,
        "mid_appears": has_m,
        "all_3_appear": all3,
        "newest_after_both_older": after_all_older,
        "strict_first_mid_newest": strict_f_m_a,
        "newest_after_present_older": after_present_older,
    }


def check_scope_restatement(text: str, outer_d: str, inner_d: str) -> dict[str, bool]:
    ho = len(digit_positions(text, outer_d)) > 0
    hi = len(digit_positions(text, inner_d)) > 0
    return {"outer_appears": ho, "inner_appears": hi, "both_candidates_appear": bool(ho and hi)}


def check_table_restatement(text: str, ans_d: str, prompt_digits: set[str]) -> dict[str, bool]:
    has_latest = len(digit_positions(text, ans_d)) > 0
    sd, ac = all_digits_in_text(text)
    sd_absent_09 = sd - prompt_digits
    sd_absent_19 = (sd - {"0"}) - prompt_digits
    ac_absent_09 = ac - prompt_digits
    return {
        "asked_latest_val_appears": has_latest,
        "has_standalone_digit_not_in_prompt": bool(len(sd_absent_09) > 0),
        "has_standalone_1to9_not_in_prompt": bool(len(sd_absent_19) > 0),
        "has_any_digit_char_not_in_prompt": bool(len(ac_absent_09) > 0),
    }


def decide_step0_verdict(w_base: float, w_loop: float, w_ctrl: float) -> dict[str, Any]:
    d_base = w_loop - w_base
    d_ctrl = w_loop - w_ctrl
    ok_base = d_base + 1e-12 >= 0.15
    ok_ctrl = d_ctrl + 1e-12 >= 0.15
    label = "LOOP_HELPS" if (ok_base and ok_ctrl) else "NO_LOOP_GAIN"
    return {
        "label": label,
        "baseline": round(w_base, 5),
        "loop": round(w_loop, 5),
        "control": round(w_ctrl, 5),
        "delta_vs_baseline": round(d_base, 5),
        "delta_vs_control": round(d_ctrl, 5),
        "ge_015_vs_baseline": bool(ok_base),
        "ge_015_vs_control": bool(ok_ctrl),
    }


def batch_greedy_with_cutoff(
    model: Any,
    gtok: Any,
    prompt_ids_list: list[list[int]],
    max_new_tokens: int,
    batch_size: int,
    device: Any,
) -> tuple[list[list[int]], list[str], list[bool]]:
    """Left-padded greedy generation returning (tok_seqs_no_eos, decoded_texts, is_cutoff)."""
    import torch

    n = len(prompt_ids_list)
    eos_set = set(EOS_IDS)
    eos_list = list(EOS_IDS)
    toks_out: list[list[int]] = [[] for _ in range(n)]
    txts_out: list[str] = ["" for _ in range(n)]
    cut_out: list[bool] = [False for _ in range(n)]

    # Length-sort for minimal padding
    order = sorted(range(n), key=lambda i: len(prompt_ids_list[i]))
    with torch.inference_mode():
        for b0 in range(0, n, batch_size):
            bidxs = order[b0 : b0 + batch_size]
            mb = len(bidxs)
            ml = max(len(prompt_ids_list[i]) for i in bidxs)
            inp = torch.full((mb, ml), PAD_ID, dtype=torch.long, device=device)
            att = torch.zeros((mb, ml), dtype=torch.long, device=device)
            for j, i in enumerate(bidxs):
                s = prompt_ids_list[i]
                L = len(s)
                inp[j, ml - L :] = torch.tensor(s, dtype=torch.long, device=device)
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
            for j, i in enumerate(bidxs):
                hit_eos = False
                clean: list[int] = []
                for t in gen[j]:
                    ti = int(t)
                    if ti in eos_set:
                        hit_eos = True
                        break
                    clean.append(ti)
                toks_out[i] = clean
                txts_out[i] = str(gtok.decode(clean, skip_special_tokens=True))
                cut_out[i] = (not hit_eos) and (len(clean) >= max_new_tokens)
            del inp, att, out
    return toks_out, txts_out, cut_out


def build_step0_items() -> dict[str, list[dict[str, Any]]]:
    s3a = gc_mod.pa_mod.generate_three_assign_dataset(seed=gc_mod.SEED_SCREEN_3A, n_per_cell=160)
    cd = gc_mod.generate_census_dataset(seed=gc_mod.SEED_CENSUS_DISC, n_per_form=160)
    cc = gc_mod.generate_census_dataset(seed=gc_mod.SEED_CENSUS_CONF, n_per_form=160)
    prior = {x["prompt"] for fd in (cd, cc) for fdict in fd.values() for lst in fdict.values() for x in lst}
    c2 = gc_mod.generate_census_dataset(seed=bnd_mod.SEED_CENSUS_CONF2, n_per_form=160, exclude_prompts=prior)
    scope_ev = fb_mod.generate_scope_v1_v2(seed=fb_mod.SEED_SCOPE, n_per_cell=160, exclude_prompts=prior)

    out: dict[str, list[dict[str, Any]]] = {}
    for lay, is_rc in [
        ("kv_log", False), ("kv_log", True),
        ("table_rows", False), ("table_rows", True),
        ("python_assign", False),
    ]:
        tag = "recent" if is_rc else "not_recent"
        sub = [x for x in s3a if x["layout"] == lay and bool(x["is_recent"]) == is_rc]
        assert len(sub) == 160
        out[f"s3a:{lay}_{tag}"] = [
            {
                "prompt": str(x["prompt"]),
                "ans_str": str(x["ans_val"]),
                "comp_str": str(x["val_first"]),
                "mid_str": str(x["val_mid"]),
                "prompt_digits": {str(v) for _, v in x["stmts"]},
                "g1h_meta": g1h_mod.parse_stmts_s2a_s3a(x),
                "kind": lay,
            }
            for x in sub
        ]

    for var, subk in [("V1", "py_nocmt"), ("V2", "prose"), ("V2", "py_cmt"), ("V2", "py_nocmt")]:
        src = scope_ev[var]["B"] if subk == "prose" else scope_ev[var]["A"]
        recs = []
        for x in src:
            p = sr1_mod.strip_scope_comment_py(x["prompt"]) if subk == "py_nocmt" else str(x["prompt"])
            recs.append({
                "prompt": p,
                "ans_str": str(x["ans_str"]),
                "comp_str": str(x["comp_str"]),
                "mid_str": None,
                "prompt_digits": set(re.findall(r"\d", p)),
                "g1h_meta": None,
                "kind": "scope",
            })
        out[f"scope_{var}:{subk}"] = recs

    l3a = c2["lookup_3assign"]["A"]
    out["c2:lookup_3assign:A3"] = [
        {
            "prompt": cw_mod.to_form_a3(str(x["prompt"])),
            "ans_str": str(x["ans_str"]),
            "comp_str": str(x["comp_str"]),
            "mid_str": str(x["mid_str"]),
            "prompt_digits": set(re.findall(r"\d", cw_mod.to_form_a3(str(x["prompt"])))),
            "g1h_meta": g1h_mod.parse_stmts_c2_l3_a3(x),
            "kind": "python_assign",
        }
        for x in l3a
    ]
    assert set(out.keys()) == set(ALL_10)
    return out


def mode_self_test() -> None:
    t0 = time.time()
    kv_c = check_kv_restatement("First X is 3, later 5, finally 8.", "8", "3", "5")
    assert kv_c["newest_after_both_older"] and kv_c["strict_first_mid_newest"]
    kv_bad = check_kv_restatement("First X is 8, then 3, then 5.", "8", "3", "5")
    assert not kv_bad["newest_after_both_older"] and kv_bad["all_3_appear"]
    sc_c = check_scope_restatement("Global a is 4 while local is 7.", "4", "7")
    assert sc_c["both_candidates_appear"]
    tb_c = check_table_restatement("Row 1 has value 7, next might be 9.", "7", {"2", "3", "4", "5", "6", "7"})
    assert tb_c["asked_latest_val_appears"] and tb_c["has_standalone_digit_not_in_prompt"]
    tb_clean = check_table_restatement("Day mon val 2, tue val 7 (latest).", "7", {"2", "3", "4", "5", "6", "7"})
    assert tb_clean["asked_latest_val_appears"] and not tb_clean["has_standalone_digit_not_in_prompt"]
    assert not check_table_restatement("Item 10 has 7.", "7", {"7"})["has_standalone_digit_not_in_prompt"]

    assert decide_step0_verdict(0.28, 0.45, 0.29)["label"] == "LOOP_HELPS"
    assert decide_step0_verdict(0.28, 0.45, 0.35)["label"] == "NO_LOOP_GAIN"
    assert decide_step0_verdict(0.28, 0.40, 0.20)["label"] == "NO_LOOP_GAIN"

    items = build_step0_items()
    assert len(items) == 10 and all(len(v) == 160 for v in items.values())

    tok_ok = False
    snap_it = gp_mod.default_hf_hub() / "models--google--gemma-4-E2B-it/snapshots" / REV_E2B_IT
    if snap_it.exists():
        from transformers import AutoTokenizer
        gtok = AutoTokenizer.from_pretrained(str(snap_it), local_files_only=True)
        for d in "0123456789":
            dg = gtok.encode(d, add_special_tokens=False)
            assert len(dg) == 1
            for stem in (STAGE2_STEM_NL, STAGE2_STEM_BARE):
                s0 = gtok.encode("Summary line." + stem, add_special_tokens=False)
                s1 = gtok.encode("Summary line." + stem + d, add_special_tokens=False)
                assert s1 == s0 + dg
        tok_ok = True

    print(
        json.dumps(
            {
                "status": "SELF_TEST_PASS",
                "script_sha256": sha256_file(Path(__file__).resolve()),
                "n_cells": len(items),
                "total_items": sum(len(v) for v in items.values()),
                "stage2_stem_boundary_ok": tok_ok,
                "elapsed_sec": round(time.time() - t0, 3),
            }
        )
    )


def mode_run(args: argparse.Namespace) -> None:
    t_start = time.time()
    import torch
    import torch.nn.functional as F
    from transformers import AutoTokenizer

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    snap_it = gp_mod.default_hf_hub() / "models--google--gemma-4-E2B-it/snapshots" / REV_E2B_IT
    assert snap_it.exists()
    gtok = AutoTokenizer.from_pretrained(str(snap_it), local_files_only=True)
    dmap = {str(d): int(gtok.encode(str(d), add_special_tokens=False)[0]) for d in range(10)}
    str_by_tid = {v: k for k, v in dmap.items()}
    d10_tids = [dmap[str(d)] for d in range(10)]
    spec_hashes = g1_mod.format_spec_hashes()
    assert spec_hashes["primary"] == g2s1_mod.EXPECTED_SPEC_HASHES["primary"]

    items_by_cell = build_step0_items()
    flat_recs: list[tuple[str, int, dict[str, Any]]] = []
    cell_slices: dict[str, list[int]] = {}
    for cn in ALL_10:
        idxs = []
        for j, rec in enumerate(items_by_cell[cn]):
            idxs.append(len(flat_recs))
            flat_recs.append((cn, j, rec))
        cell_slices[cn] = idxs
    n_tot = len(flat_recs)

    def _enc_stage1(prefix: str, raw_p: str) -> list[int]:
        u = prefix + raw_p.rstrip()
        txt = str(
            gtok.apply_chat_template(
                [{"role": "user", "content": u}],
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
        )
        ids = [int(t) for t in gtok.encode(txt, add_special_tokens=False)]
        assert ids[0] == BOS_ID and ids[1] != BOS_ID
        return ids

    base_ids = [g1_mod.encode_primary(gtok, r["prompt"]) for _, _, r in flat_recs]
    loop_s1_ids = [_enc_stage1(LOOP_PREFIX, r["prompt"]) for _, _, r in flat_recs]
    ctrl_s1_ids = [_enc_stage1(CTRL_PREFIX, r["prompt"]) for _, _, r in flat_recs]
    verb_s2_ids = []
    for _, _, r in flat_recs:
        s1_txt = str(
            gtok.apply_chat_template(
                [{"role": "user", "content": CTRL_PREFIX + r["prompt"].rstrip()}],
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
        )
        last_ln = r["prompt"].rstrip().splitlines()[-1]
        full = s1_txt + last_ln + STAGE2_STEM_NL
        ids = [int(t) for t in gtok.encode(full, add_special_tokens=False)]
        assert ids[0] == BOS_ID and ids[1] != BOS_ID
        verb_s2_ids.append(ids)

    def _hash_id_lists(ll: list[list[int]]) -> str:
        hh = hashlib.sha256()
        for s in ll:
            hh.update(bytes(f"{s}\n", "utf-8"))
        return hh.hexdigest()

    # Load SINGLE GPU model
    print(f"[MODEL] Loading google/gemma-4-E2B-it@{REV_E2B_IT[:12]}...", flush=True)
    model, lm, _l, _n, lm_head, softcap = gc_mod.load_base_model(snap_it, "gemma4")
    for p in model.parameters():
        p.requires_grad_(False)
    model.eval()
    gp_mod.set_gemma_attn_impl(model, "sdpa")
    W_lm = lm_head.weight.detach()
    dev = W_lm.device

    with torch.inference_mode():
        pi, pa = gp_mod.make_padded_batch(base_ids[:4], PAD_ID, dev)
        rl = model(input_ids=pi, attention_mask=pa, logits_to_keep=1, use_cache=False).logits[:, -1, :]
        hl = lm(input_ids=pi, attention_mask=pa, use_cache=False).last_hidden_state[:, -1, :]
        bf16_par = float((gp_mod.apply_softcap(F.linear(hl, W_lm), softcap).float() - rl.float()).abs().max().item())
        assert bf16_par < 1e-3, bf16_par
        del pi, pa, rl, hl
    print(f"[STARTUP OK] bf16_par={bf16_par:.6f}", flush=True)

    # 1. Stage 1 generation: LOOP & CONTROL_GEN
    t1_s = time.time()
    print(f"[STAGE 1A] Generating LOOP restatements ({n_tot} items, max_new={MAX_NEW_STAGE1}, bs=64)...", flush=True)
    loop_toks, loop_txts, loop_cuts = batch_greedy_with_cutoff(model, gtok, loop_s1_ids, MAX_NEW_STAGE1, 64, dev)
    print(f"  [LOOP S1 OK] cutoffs={sum(loop_cuts)}/{n_tot} mean_len={np.mean([len(x) for x in loop_toks]):.1f} ({time.time()-t1_s:.1f}s)", flush=True)

    t1_c = time.time()
    print(f"[STAGE 1B] Generating CONTROL_GEN question repeats ({n_tot} items, max_new={MAX_NEW_STAGE1}, bs=64)...", flush=True)
    ctrl_toks, ctrl_txts, ctrl_cuts = batch_greedy_with_cutoff(model, gtok, ctrl_s1_ids, MAX_NEW_STAGE1, 64, dev)
    print(f"  [CTRL S1 OK] cutoffs={sum(ctrl_cuts)}/{n_tot} mean_len={np.mean([len(x) for x in ctrl_toks]):.1f} ({time.time()-t1_c:.1f}s)", flush=True)

    # Hash Stage-1 replies (zero text saved!)
    def _hash_txts(txts: list[str]) -> str:
        hh = hashlib.sha256()
        for t in txts:
            hh.update(t.encode("utf-8", errors="replace") + b"\x00")
        return hh.hexdigest()

    loop_s1_sha = _hash_txts(loop_txts)
    ctrl_s1_sha = _hash_txts(ctrl_txts)

    # Build Stage 2 token sequences: exact stage1_prompt_txt + reply_txt + stem (single-token verified!)
    def _build_stage2_ids(prefix: str, txts: list[str]) -> list[list[int]]:
        out_l = []
        for (_, _, r), rt in zip(flat_recs, txts):
            s1_txt = str(
                gtok.apply_chat_template(
                    [{"role": "user", "content": prefix + r["prompt"].rstrip()}],
                    tokenize=False,
                    add_generation_prompt=True,
                    enable_thinking=False,
                )
            )
            stem = STAGE2_STEM_BARE if rt.endswith("\n") else STAGE2_STEM_NL
            full = s1_txt + rt + stem
            ids = [int(t) for t in gtok.encode(full, add_special_tokens=False)]
            assert ids[0] == BOS_ID and ids[1] != BOS_ID
            out_l.append(ids)
        return out_l

    loop_s2_ids = _build_stage2_ids(LOOP_PREFIX, loop_txts)
    ctrl_s2_ids = _build_stage2_ids(CTRL_PREFIX, ctrl_txts)

    # 2. Score all 4 conditions with exact fp32 readout
    print("[STAGE 2] Scoring BASELINE, LOOP, CONTROL_GEN, CONTROL_VERBATIM (fp32 readout, bs=32)...", flush=True)
    t1_base, _ = gp_mod.eval_fp32_readout_batched(lm, W_lm, softcap, base_ids, PAD_ID, d10_tids, batch_size=32)
    t1_loop, _ = gp_mod.eval_fp32_readout_batched(lm, W_lm, softcap, loop_s2_ids, PAD_ID, d10_tids, batch_size=32)
    t1_ctrl, _ = gp_mod.eval_fp32_readout_batched(lm, W_lm, softcap, ctrl_s2_ids, PAD_ID, d10_tids, batch_size=32)
    t1_verb, _ = gp_mod.eval_fp32_readout_batched(lm, W_lm, softcap, verb_s2_ids, PAD_ID, d10_tids, batch_size=32)

    # Summarize per cell + Stage-1 retention checks (counts only!)
    per_cell: dict[str, Any] = {}
    stage1_audit: dict[str, Any] = {"loop": {}, "control_gen": {}}

    for cn in ALL_10:
        ix = cell_slices[cn]
        recs = [flat_recs[i][2] for i in ix]
        ans_t = np.asarray([dmap[r["ans_str"]] for r in recs], dtype=np.int64)
        cmp_t = np.asarray([dmap[r["comp_str"]] for r in recs], dtype=np.int64)
        n = len(ix)

        def _sc(arr: np.ndarray) -> dict[str, Any]:
            sub = arr[ix]
            ok = sub == ans_t
            rec_o: dict[str, Any] = {
                "acc": round(float(ok.mean()), 5),
                "n_correct": int(ok.sum()),
                "said_comp": round(float((sub == cmp_t).mean()), 5),
                "non_digit": round(float(np.mean([int(t) not in str_by_tid for t in sub])), 5),
            }
            if recs[0]["g1h_meta"] is not None:
                sc_h = g1h_mod.summarize_cell([str_by_tid.get(int(t), None) for t in sub], [r["g1h_meta"] for r in recs])
                sc_h.pop("_per_item_cls")
                rec_o["g1h_wrong_counts"] = sc_h["wrong_counts"]
            return rec_o

        b_sc = _sc(t1_base)
        l_sc = _sc(t1_loop)
        c_sc = _sc(t1_ctrl)
        v_sc = _sc(t1_verb)

        # Paired counts baseline -> loop
        ok_b = t1_base[ix] == ans_t
        ok_l = t1_loop[ix] == ans_t
        per_cell[cn] = {
            "n": n,
            "is_weak8": cn in WEAK_8,
            "is_weak6": cn in WEAK_6,
            "baseline": b_sc,
            "loop": l_sc,
            "control_gen": c_sc,
            "control_verbatim": v_sc,
            "delta_loop_vs_base": round(l_sc["acc"] - b_sc["acc"], 5),
            "delta_loop_vs_ctrl_gen": round(l_sc["acc"] - c_sc["acc"], 5),
            "paired_base_to_loop": {
                "both_right": int((ok_b & ok_l).sum()),
                "fixed": int(((~ok_b) & ok_l).sum()),
                "broken": int((ok_b & (~ok_l)).sum()),
                "both_wrong": int(((~ok_b) & (~ok_l)).sum()),
            },
        }

        # Stage-1 audits (counts only, ZERO text!)
        for anm, tks, txs, cts in (("loop", loop_toks, loop_txts, loop_cuts), ("control_gen", ctrl_toks, ctrl_txts, ctrl_cuts)):
            s_tks = [tks[i] for i in ix]
            s_txs = [txs[i] for i in ix]
            s_cts = [cts[i] for i in ix]
            au: dict[str, Any] = {
                "n": n,
                "n_cutoff_at_96": int(sum(s_cts)),
                "frac_cutoff": round(sum(s_cts) / float(n), 5),
                "mean_tok_len": round(float(np.mean([len(z) for z in s_tks])), 2),
                "max_tok_len": int(max(len(z) for z in s_tks)),
            }
            kind = recs[0]["kind"]
            if kind == "kv_log":
                checks = [check_kv_restatement(t, r["ans_str"], r["comp_str"], r["mid_str"]) for t, r in zip(s_txs, recs)]
                for ck in checks[0].keys():
                    cnt = sum(int(c[ck]) for c in checks)
                    au[ck] = {"count": cnt, "rate": round(cnt / float(n), 5)}
                # Also conditional accuracy when newest_after_both_older vs not (loop only)
                if anm == "loop":
                    m_yes = np.asarray([c["newest_after_both_older"] for c in checks], dtype=bool)
                    au["loop_acc_if_newest_after_both_older"] = round(float(ok_l[m_yes].mean()), 5) if m_yes.any() else None
                    au["loop_acc_if_not"] = round(float(ok_l[~m_yes].mean()), 5) if (~m_yes).any() else None
            elif kind == "scope":
                checks = [check_scope_restatement(t, r["ans_str"], r["comp_str"]) for t, r in zip(s_txs, recs)]
                for ck in checks[0].keys():
                    cnt = sum(int(c[ck]) for c in checks)
                    au[ck] = {"count": cnt, "rate": round(cnt / float(n), 5)}
            elif kind == "table_rows":
                checks = [check_table_restatement(t, r["ans_str"], r["prompt_digits"]) for t, r in zip(s_txs, recs)]
                for ck in checks[0].keys():
                    cnt = sum(int(c[ck]) for c in checks)
                    au[ck] = {"count": cnt, "rate": round(cnt / float(n), 5)}
            stage1_audit[anm][cn] = au

        print(
            f"  {cn:28s} base={b_sc['acc']:.4f} loop={l_sc['acc']:.4f} ({l_sc['acc']-b_sc['acc']:+.4f}) "
            f"ctrlG={c_sc['acc']:.4f} ctrlV={v_sc['acc']:.4f} | cut={stage1_audit['loop'][cn]['n_cutoff_at_96']:3d} "
            f"len={stage1_audit['loop'][cn]['mean_tok_len']:4.1f}",
            flush=True,
        )

    # Clear text lists immediately before writing anything
    del loop_txts, ctrl_txts

    def _agg(cells: tuple[str, ...], cond: str) -> float:
        return float(np.mean([per_cell[c][cond]["acc"] for c in cells]))

    agg_scores = {}
    for gnm, clist in (("WEAK_8", WEAK_8), ("WEAK_6", WEAK_6), ("MOVED_4", MOVED_4), ("STUCK_4", STUCK_4)):
        agg_scores[gnm] = {
            cond: round(_agg(clist, cond), 5)
            for cond in ("baseline", "loop", "control_gen", "control_verbatim")
        }

    v_primary = decide_step0_verdict(agg_scores["WEAK_8"]["baseline"], agg_scores["WEAK_8"]["loop"], agg_scores["WEAK_8"]["control_gen"])
    v_verb = decide_step0_verdict(agg_scores["WEAK_8"]["baseline"], agg_scores["WEAK_8"]["loop"], agg_scores["WEAK_8"]["control_verbatim"])
    v_weak6 = decide_step0_verdict(agg_scores["WEAK_6"]["baseline"], agg_scores["WEAK_6"]["loop"], agg_scores["WEAK_6"]["control_gen"])

    ref_checks = {
        "label_is_LOOP_HELPS": v_primary["label"] == "LOOP_HELPS",
        "table_nr_loop_lt_020": per_cell["s3a:table_rows_not_recent"]["loop"]["acc"] < 0.20,
        "table_rc_loop_lt_020": per_cell["s3a:table_rows_recent"]["loop"]["acc"] < 0.20,
        "both_tables_lt_020": (
            per_cell["s3a:table_rows_not_recent"]["loop"]["acc"] < 0.20
            and per_cell["s3a:table_rows_recent"]["loop"]["acc"] < 0.20
        ),
    }

    report = {
        "status": "OK",
        "experiment": "GEMMA4_E2B_IT_G2_STEP0_LOOP",
        "authority_ref": "AUTHOR'S NOTE (2026-12-07 ~09:35 PT & ~10:10 PT Sec 3) (paper agent), Phase G2 Step 0",
        "model_chat": f"google/gemma-4-E2B-it@{REV_E2B_IT}",
        "prompt_form": "two-stage chat template (enable_thinking=False); baseline = primary form",
        "prompt_specs": PROMPT_SPECS,
        "prompt_specs_sha256": hashlib.sha256(json.dumps(PROMPT_SPECS, sort_keys=True).encode("utf-8")).hexdigest(),
        "hashes": {
            "baseline_ids_sha256": _hash_id_lists(base_ids),
            "loop_stage1_ids_sha256": _hash_id_lists(loop_s1_ids),
            "ctrl_stage1_ids_sha256": _hash_id_lists(ctrl_s1_ids),
            "loop_stage1_replies_sha256": loop_s1_sha,
            "ctrl_stage1_replies_sha256": ctrl_s1_sha,
        },
        "startup_bf16_parity_max_abs_diff": round(bf16_par, 6),
        "fp32_readout_note": g1_mod.FP32_NOTE,
        "open_book_disclaimer": g1_mod.OPEN_BOOK_NOTE,
        "referee_prediction": REFEREE_PRED,
        "zero_text_stored": True,
        "script_sha256": sha256_file(Path(__file__).resolve()),
        "total_cutoffs_loop": int(sum(loop_cuts)),
        "total_cutoffs_control_gen": int(sum(ctrl_cuts)),
        "total_items": n_tot,
        "aggregate_scores": agg_scores,
        "verdict_primary_weak8_vs_ctrl_gen": v_primary,
        "verdict_companion_weak8_vs_ctrl_verbatim": v_verb,
        "verdict_companion_weak6_vs_ctrl_gen": v_weak6,
        "referee_prediction_checks": ref_checks,
        "stage1_content_audits": stage1_audit,
        "per_cell": per_cell,
        "elapsed_sec": round(time.time() - t_start, 2),
    }

    out_path = Path(args.out)
    tmp = out_path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, out_path)
    print(
        f"\n[DONE] VERDICT={v_primary['label']} WEAK_8 base={v_primary['baseline']:.4f} loop={v_primary['loop']:.4f} "
        f"ctrlG={v_primary['control']:.4f} ctrlV={v_verb['control']:.4f} | "
        f"WEAK_6 base={v_weak6['baseline']:.4f} loop={v_weak6['loop']:.4f} ({v_weak6['label']}) | "
        f"SHA={sha256_file(out_path)} ({report['elapsed_sec']:.1f}s)",
        flush=True,
    )


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Phase G2 Step 0: LOOP no-weight-change test (forward-only)")
    ap.add_argument("--mode", choices=("self-test", "run"), required=True)
    ap.add_argument(
        "--out",
        default=str(
            SCRIPT_DIR.parent
            / "v4_reasoning_unlock"
            / "exploratory_gemma4_e2b_it_g2_step0_loop_report.json"
        ),
    )
    return ap.parse_args()


if __name__ == "__main__":
    args = parse_args()
    if args.mode == "self-test":
        mode_self_test()
    else:
        mode_run(args)
