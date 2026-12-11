#!/usr/bin/env python3
"""
Exploratory Phase G2 Step 0b (Two-Turn LOOP Rebuild) + M2b Pair #4 (Q_NEAR -> primary).

Authority:
  AUTHOR'S NOTE (2026-12-07 ~10:25 PT) (paper agent), Sections 3 and 6 (forward-only).
  Zero training, exploratory, zero paper/ edits, zero raw prompt/reply text stored.

Part A — STEP 0b: THE LOOP AS IT SHOULD HAVE BEEN BUILT (`n = 160` x `10` cells = `1,600` items):
  - Stage 1: chat template, no prefill, enable_thinking=False, greedy <= 256 new tokens.
    User turn holds the data lines and asks ONLY for them rewritten as concise plain sentences,
    with no introduction or preamble. NO mention of the answer, and NO "do not answer".
  - Stage 2: a NEW user turn: "Now answer: " + original question line; then assistant turn
    with the usual prefilled answer stem ("Answer: ").
  - Baselines (same 1,600 items):
      * PRIMARY: exact G1 `primary` form (spec 69c3c95d...).
      * Q_NEAR : exact `CONTROL_VERBATIM` form from Step 0 (4227ac4).
  - Control (CTRL_2TURN): exact same two-turn structure (user1, assistant1, user2 + "Answer: "),
    with Stage 1's assistant1 text set by hand to the original question line, verbatim.
  - Registered readings (~10:25 PT Sec 3, headline WEAK-6):
      * Checked cells for BUILD_FAULT (8 cells; original 2 table cells excluded from BUILD_FAULT):
          WEAK-6 (6) + s3a:python_assign_not_recent + c2:lookup_3assign:A3.
      * BUILD_FAULT if non_digit > 0.10 OR cutoff_rate > 0.10 in ANY of those 8 cells
        (then nothing else is read).
      * Otherwise LOOP_ADDS if WEAK_6(LOOP) >= WEAK_6(Q_NEAR) + 0.10 AND
        WEAK_6(LOOP) >= WEAK_6(CTRL_2TURN) + 0.10.
      * NO_EXTRA_FROM_LOOP otherwise.
    Referee prediction (~10:25 PT): NO_EXTRA_FROM_LOOP; scope_V1:py_nocmt stays under 0.10.

Part B — M2b Pair #4 (`~10:25 PT` Sec 6):
  - Q_NEAR -> primary on c2:lookup_3assign:A3 (split items where Q_NEAR right & primary wrong).
  - Swap at answer position (t_read) ONLY, at depths [10, 14, 19, 23, 26, 28].
  - Controls: different item of same cell (both right-form Q_NEAR donor ctR AND wrong-form
    primary donor ctW, derangement SEED=20261335).

Part C — Exact G1(d) primary & G1(f) pooled-scope attention ranks of the 4 locked Step 2 control
  heads (L29H6, L24H0, L27H0, L24H4) for reporting alongside Step 2 (~10:25 PT Sec 5).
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
import run_exploratory_gap_census_and_teacher_aim_cuda as gc_mod  # noqa: E402
import run_exploratory_gemma4_e2b_it_g1_find_cuda as g1_mod  # noqa: E402
import run_exploratory_gemma4_e2b_it_g1f_weak_cells_cuda as g1f_mod  # noqa: E402
import run_exploratory_gemma4_e2b_it_g1g_map_checks_cuda as g1g_mod  # noqa: E402
import run_exploratory_gemma4_e2b_it_g1h_error_audit_cuda as g1h_mod  # noqa: E402
import run_exploratory_gemma4_e2b_it_g2_step0_loop_cuda as s0_mod  # noqa: E402
import run_exploratory_gemma4_e2b_repair_pilot_cuda as gp_mod  # noqa: E402
import run_exploratory_selective_repair_part1_cuda as sr1_mod  # noqa: E402

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

REV_E2B_IT = g1_mod.REV_E2B_IT
PAD_ID = g1_mod.PAD_ID
BOS_ID = g1_mod.BOS_ID
MAX_NEW_S0B = 256
SEED_M2B_QNEAR_DERANG = 20261335  # fresh disjoint (last used: 20261334 in M3)

WEAK_8 = s0_mod.WEAK_8
WEAK_6 = s0_mod.WEAK_6
MOVED_4 = s0_mod.MOVED_4
STUCK_4 = s0_mod.STUCK_4
EXTRA_2 = s0_mod.EXTRA_2
ALL_10 = s0_mod.ALL_10
BUILD_FAULT_CELLS: tuple[str, ...] = WEAK_6 + EXTRA_2  # 8 cells (original 2 table cells excluded)
PATCH_DEPTHS: tuple[int, ...] = (10, 14, 19, 23, 26, 28)
STEP2_CTRL_HEADS: tuple[tuple[int, int], ...] = ((29, 6), (24, 0), (27, 0), (24, 4))

# Strictly NO mention of "answer" and NO "do not answer" (~10:25 PT Sec 3)!
S0B_STAGE1_PREFIX = (
    "Rewrite the lines below as concise plain sentences, keeping every name and value in order. "
    "No introduction or preamble.\n\n"
)
S0B_STAGE2_USER_PREFIX = "Now answer: "
S0B_STEM = "Answer: "

SPECS = {
    "stage1_prefix": S0B_STAGE1_PREFIX,
    "stage1_max_new_tokens": MAX_NEW_S0B,
    "stage1_decoding": "greedy (do_sample=False, enable_thinking=False, no prefill)",
    "stage2_user_turn": "'Now answer: ' + original_question_line",
    "stage2_assistant_prefill": S0B_STEM,
    "q_near_rule": "exact Step 0 CONTROL_VERBATIM (user=CTRL_PREFIX+raw.rstrip(), assistant=last_line+'\\nAnswer: ')",
    "ctrl_2turn_rule": "same two-turn structure as LOOP, with Stage 1 assistant text set verbatim to original_question_line",
}

REFEREE_PRED = (
    "NO_EXTRA_FROM_LOOP. Restating helps about as much as moving the question near the answer, "
    "and scope_V1:py_nocmt stays under 0.10."
)


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def split_data_and_question_line(raw_prompt: str) -> tuple[str, str]:
    """Split a prompt into (data_lines, orig_question_line).

    Handles multi-line prompts (kv_log, table_rows, python_assign, scope Python) cleanly
    by splitting off the final line, AND single-line prose (scope_V2:prose) by splitting
    off the trailing sentence 'The value of global <v> is'.
    """
    rp = raw_prompt.rstrip()
    lines = rp.splitlines()
    if len(lines) >= 2:
        return "\n".join(lines[:-1]), lines[-1]
    # Single-line prose (e.g. scope_V2:prose)
    m = re.search(r"^(.*\.)\s+(The value of global [A-Za-z_]\w* is|Now the value of [A-Za-z_]\w* is|Final value of [A-Za-z_]\w*:)$", rp)
    assert m is not None, f"Could not split single-line prose prompt (len={len(rp)})!"
    return m.group(1), m.group(2)


def encode_q_near(gtok: Any, raw_prompt: str) -> list[int]:
    """Exact Step 0 (4227ac4) CONTROL_VERBATIM Q_NEAR encoding (reusable in Step 2!)."""
    s1_txt = str(
        gtok.apply_chat_template(
            [{"role": "user", "content": s0_mod.CTRL_PREFIX + raw_prompt.rstrip()}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
    )
    last_ln = raw_prompt.rstrip().splitlines()[-1]
    stem = s0_mod.STAGE2_STEM_NL if raw_prompt.endswith(" ") else "\nAnswer:"
    full = s1_txt + last_ln + stem
    ids = [int(t) for t in gtok.encode(full, add_special_tokens=False)]
    assert ids[0] == BOS_ID and ids[1] != BOS_ID
    return ids


def decide_step0b_verdict(
    per_cell: dict[str, Any],
    cut_rates: dict[str, float],
    w6_loop: float,
    w6_qnear: float,
    w6_ctrl: float,
) -> dict[str, Any]:
    """Exact ~10:25 PT Section 3 reading rule."""
    faults = []
    for cn in BUILD_FAULT_CELLS:
        nd = float(per_cell[cn]["loop"]["non_digit"])
        cr = float(cut_rates[cn])
        if nd > 0.10 + 1e-12:
            faults.append(f"{cn}:non_digit={nd:.4f}>0.10")
        if cr > 0.10 + 1e-12:
            faults.append(f"{cn}:cutoff={cr:.4f}>0.10")
    if faults:
        return {
            "label": "BUILD_FAULT",
            "build_fault_reasons": faults,
            "weak6_loop": round(w6_loop, 5),
            "weak6_q_near": round(w6_qnear, 5),
            "weak6_ctrl_2turn": round(w6_ctrl, 5),
        }
    d_qn = w6_loop - w6_qnear
    d_ct = w6_loop - w6_ctrl
    ok_qn = d_qn + 1e-12 >= 0.10
    ok_ct = d_ct + 1e-12 >= 0.10
    label = "LOOP_ADDS" if (ok_qn and ok_ct) else "NO_EXTRA_FROM_LOOP"
    return {
        "label": label,
        "build_fault_reasons": [],
        "weak6_loop": round(w6_loop, 5),
        "weak6_q_near": round(w6_qnear, 5),
        "weak6_ctrl_2turn": round(w6_ctrl, 5),
        "delta_vs_q_near": round(d_qn, 5),
        "delta_vs_ctrl_2turn": round(d_ct, 5),
        "ge_010_vs_q_near": bool(ok_qn),
        "ge_010_vs_ctrl_2turn": bool(ok_ct),
    }


def mode_self_test() -> None:
    t0 = time.time()
    # Verify Stage 1 prefix has ZERO mention of "answer"
    assert "answer" not in S0B_STAGE1_PREFIX.lower()
    assert "do not" not in S0B_STAGE1_PREFIX.lower()

    # Verify split on all 10 x 160 real items
    items = s0_mod.build_step0_items()
    for cn, lst in items.items():
        for r in lst:
            body, qln = split_data_and_question_line(r["prompt"])
            assert len(body) >= 10 and len(qln) >= 3

    # Verdict boundary tests
    ok_pc = {c: {"loop": {"non_digit": 0.0}} for c in BUILD_FAULT_CELLS}
    ok_cr = {c: 0.0 for c in BUILD_FAULT_CELLS}
    assert decide_step0b_verdict(ok_pc, ok_cr, 0.85, 0.70, 0.72)["label"] == "LOOP_ADDS"
    assert decide_step0b_verdict(ok_pc, ok_cr, 0.78, 0.70, 0.72)["label"] == "NO_EXTRA_FROM_LOOP"
    bad_pc = dict(ok_pc); bad_pc["scope_V1:py_nocmt"] = {"loop": {"non_digit": 0.11}}
    assert decide_step0b_verdict(bad_pc, ok_cr, 0.99, 0.50, 0.50)["label"] == "BUILD_FAULT"
    bad_cr = dict(ok_cr); bad_cr["s3a:kv_log_not_recent"] = 0.10625
    assert decide_step0b_verdict(ok_pc, bad_cr, 0.99, 0.50, 0.50)["label"] == "BUILD_FAULT"

    # Two-turn template + single-token digit check
    tok_ok = False
    snap = gp_mod.default_hf_hub() / "models--google--gemma-4-E2B-it/snapshots" / REV_E2B_IT
    if snap.exists():
        from transformers import AutoTokenizer
        gtok = AutoTokenizer.from_pretrained(str(snap), local_files_only=True)
        t2 = str(gtok.apply_chat_template(
            [
                {"role": "user", "content": S0B_STAGE1_PREFIX + "a = 1"},
                {"role": "assistant", "content": "a is set to 1."},
                {"role": "user", "content": S0B_STAGE2_USER_PREFIX + "assert a =="},
            ],
            tokenize=False, add_generation_prompt=True, enable_thinking=False,
        )) + S0B_STEM
        ids = gtok.encode(t2, add_special_tokens=False)
        assert ids[0] == BOS_ID and ids[1] != BOS_ID
        for d in "0123456789":
            dg = gtok.encode(d, add_special_tokens=False)
            assert gtok.encode(t2 + d, add_special_tokens=False) == ids + dg
        tok_ok = True

    print(
        json.dumps(
            {
                "status": "SELF_TEST_PASS",
                "script_sha256": sha256_file(Path(__file__).resolve()),
                "seed_m2b_qnear": SEED_M2B_QNEAR_DERANG,
                "max_new_stage1": MAX_NEW_S0B,
                "build_fault_cells_count": len(BUILD_FAULT_CELLS),
                "two_turn_boundary_ok": tok_ok,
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

    items_by_cell = s0_mod.build_step0_items()
    flat_recs: list[tuple[str, int, dict[str, Any], str, str]] = []
    cell_slices: dict[str, list[int]] = {}
    for cn in ALL_10:
        ix = []
        for j, rec in enumerate(items_by_cell[cn]):
            body, qln = split_data_and_question_line(rec["prompt"])
            ix.append(len(flat_recs))
            flat_recs.append((cn, j, rec, body, qln))
        cell_slices[cn] = ix
    n_tot = len(flat_recs)

    def _enc_s1(body: str) -> list[int]:
        txt = str(
            gtok.apply_chat_template(
                [{"role": "user", "content": S0B_STAGE1_PREFIX + body}],
                tokenize=False, add_generation_prompt=True, enable_thinking=False,
            )
        )
        ids = [int(t) for t in gtok.encode(txt, add_special_tokens=False)]
        assert ids[0] == BOS_ID and ids[1] != BOS_ID
        return ids

    def _enc_s2(body: str, asst_reply: str, qln: str) -> list[int]:
        txt = str(
            gtok.apply_chat_template(
                [
                    {"role": "user", "content": S0B_STAGE1_PREFIX + body},
                    {"role": "assistant", "content": asst_reply},
                    {"role": "user", "content": S0B_STAGE2_USER_PREFIX + qln},
                ],
                tokenize=False, add_generation_prompt=True, enable_thinking=False,
            )
        ) + S0B_STEM
        ids = [int(t) for t in gtok.encode(txt, add_special_tokens=False)]
        assert ids[0] == BOS_ID and ids[1] != BOS_ID
        return ids

    pri_ids = [g1_mod.encode_primary(gtok, r["prompt"]) for _, _, r, _, _ in flat_recs]
    qnear_ids = [encode_q_near(gtok, r["prompt"]) for _, _, r, _, _ in flat_recs]
    s1_ids = [_enc_s1(body) for _, _, _, body, _ in flat_recs]
    ctrl_2t_ids = [_enc_s2(body, qln, qln) for _, _, _, body, qln in flat_recs]

    # Load SINGLE GPU model
    print(f"[MODEL] Loading google/gemma-4-E2B-it@{REV_E2B_IT[:12]}...", flush=True)
    model, lm, layers, _norm, lm_head, softcap = gc_mod.load_base_model(snap_it, "gemma4")
    for p in model.parameters():
        p.requires_grad_(False)
    model.eval()
    gp_mod.set_gemma_attn_impl(model, "sdpa")
    W_lm = lm_head.weight.detach()
    dev = W_lm.device

    with torch.inference_mode():
        pi, pa = gp_mod.make_padded_batch(pri_ids[:4], PAD_ID, dev)
        rl = model(input_ids=pi, attention_mask=pa, logits_to_keep=1, use_cache=False).logits[:, -1, :]
        hl = lm(input_ids=pi, attention_mask=pa, use_cache=False).last_hidden_state[:, -1, :]
        bf16_par = float((gp_mod.apply_softcap(F.linear(hl, W_lm), softcap).float() - rl.float()).abs().max().item())
        assert bf16_par < 1e-3, bf16_par
        del pi, pa, rl, hl

    # --- PART A: STEP 0b ---
    t_g = time.time()
    print(f"\n[STEP 0b Stage 1] Generating concise restatements ({n_tot} items, max_new={MAX_NEW_S0B}, bs=64)...", flush=True)
    s1_toks, s1_txts, s1_cuts = s0_mod.batch_greedy_with_cutoff(model, gtok, s1_ids, MAX_NEW_S0B, 64, dev)
    print(f"  [S1 OK] cutoffs={sum(s1_cuts)}/{n_tot} mean_len={np.mean([len(x) for x in s1_toks]):.1f} max_len={max(len(x) for x in s1_toks)} ({time.time()-t_g:.1f}s)", flush=True)

    hh_rep = hashlib.sha256()
    for t in s1_txts:
        hh_rep.update(t.encode("utf-8", errors="replace") + b"\x00")
    s1_replies_sha = hh_rep.hexdigest()

    loop_2t_ids = [_enc_s2(body, rt, qln) for (_, _, _, body, qln), rt in zip(flat_recs, s1_txts)]

    print("[STEP 0b Stage 2] Scoring PRIMARY, Q_NEAR, CTRL_2TURN, LOOP_2TURN (fp32 readout, bs=32)...", flush=True)
    t1_pri, _ = gp_mod.eval_fp32_readout_batched(lm, W_lm, softcap, pri_ids, PAD_ID, d10_tids, batch_size=32)
    t1_qn, _ = gp_mod.eval_fp32_readout_batched(lm, W_lm, softcap, qnear_ids, PAD_ID, d10_tids, batch_size=32)
    t1_c2, _ = gp_mod.eval_fp32_readout_batched(lm, W_lm, softcap, ctrl_2t_ids, PAD_ID, d10_tids, batch_size=32)
    t1_l2, _ = gp_mod.eval_fp32_readout_batched(lm, W_lm, softcap, loop_2t_ids, PAD_ID, d10_tids, batch_size=32)

    per_cell: dict[str, Any] = {}
    s1_audit: dict[str, Any] = {}
    cut_rates: dict[str, float] = {}
    for cn in ALL_10:
        ix = cell_slices[cn]
        recs = [flat_recs[i][2] for i in ix]
        ans_t = np.asarray([dmap[r["ans_str"]] for r in recs], dtype=np.int64)
        cmp_t = np.asarray([dmap[r["comp_str"]] for r in recs], dtype=np.int64)
        n = len(ix)

        def _sc(arr: np.ndarray) -> dict[str, Any]:
            sub = arr[ix]
            ok = sub == ans_t
            o: dict[str, Any] = {
                "acc": round(float(ok.mean()), 5),
                "n_correct": int(ok.sum()),
                "said_comp": round(float((sub == cmp_t).mean()), 5),
                "non_digit": round(float(np.mean([int(t) not in str_by_tid for t in sub])), 5),
            }
            if recs[0]["g1h_meta"] is not None:
                sh = g1h_mod.summarize_cell([str_by_tid.get(int(t), None) for t in sub], [r["g1h_meta"] for r in recs])
                sh.pop("_per_item_cls")
                o["g1h_wrong_counts"] = sh["wrong_counts"]
            return o

        p_sc, q_sc, c_sc, l_sc = _sc(t1_pri), _sc(t1_qn), _sc(t1_c2), _sc(t1_l2)
        per_cell[cn] = {
            "n": n,
            "is_weak6": cn in WEAK_6,
            "is_weak8": cn in WEAK_8,
            "counts_for_build_fault": cn in BUILD_FAULT_CELLS,
            "primary": p_sc,
            "q_near": q_sc,
            "ctrl_2turn": c_sc,
            "loop": l_sc,
            "delta_loop_vs_primary": round(l_sc["acc"] - p_sc["acc"], 5),
            "delta_loop_vs_q_near": round(l_sc["acc"] - q_sc["acc"], 5),
            "delta_loop_vs_ctrl_2turn": round(l_sc["acc"] - c_sc["acc"], 5),
        }

        stks = [s1_toks[i] for i in ix]
        stxs = [s1_txts[i] for i in ix]
        scts = [s1_cuts[i] for i in ix]
        cr = sum(scts) / float(n)
        cut_rates[cn] = cr
        au: dict[str, Any] = {
            "n": n,
            "n_cutoff_at_256": int(sum(scts)),
            "frac_cutoff": round(cr, 5),
            "mean_tok_len": round(float(np.mean([len(z) for z in stks])), 2),
            "max_tok_len": int(max(len(z) for z in stks)),
        }
        kind = recs[0]["kind"]
        if kind == "kv_log":
            cks = [s0_mod.check_kv_restatement(t, r["ans_str"], r["comp_str"], r["mid_str"]) for t, r in zip(stxs, recs)]
            for ck in cks[0]:
                cnt = sum(int(c[ck]) for c in cks)
                au[ck] = {"count": cnt, "rate": round(cnt / float(n), 5)}
        elif kind == "scope":
            cks = [s0_mod.check_scope_restatement(t, r["ans_str"], r["comp_str"]) for t, r in zip(stxs, recs)]
            for ck in cks[0]:
                cnt = sum(int(c[ck]) for c in cks)
                au[ck] = {"count": cnt, "rate": round(cnt / float(n), 5)}
        elif kind == "table_rows":
            cks = [s0_mod.check_table_restatement(t, r["ans_str"], r["prompt_digits"]) for t, r in zip(stxs, recs)]
            for ck in cks[0]:
                cnt = sum(int(c[ck]) for c in cks)
                au[ck] = {"count": cnt, "rate": round(cnt / float(n), 5)}
        s1_audit[cn] = au
        print(
            f"  {cn:28s} pri={p_sc['acc']:.4f} qn={q_sc['acc']:.4f} c2t={c_sc['acc']:.4f} "
            f"loop={l_sc['acc']:.4f}(nd={l_sc['non_digit']:.3f}) | cut={au['n_cutoff_at_256']:2d} len={au['mean_tok_len']:5.1f}",
            flush=True,
        )
    del s1_txts

    agg = {
        gnm: {
            cond: round(float(np.mean([per_cell[c][cond]["acc"] for c in clist])), 5)
            for cond in ("primary", "q_near", "ctrl_2turn", "loop")
        }
        for gnm, clist in (("WEAK_6", WEAK_6), ("WEAK_8", WEAK_8), ("MOVED_4", MOVED_4), ("STUCK_4", STUCK_4))
    }
    verdict = decide_step0b_verdict(per_cell, cut_rates, agg["WEAK_6"]["loop"], agg["WEAK_6"]["q_near"], agg["WEAK_6"]["ctrl_2turn"])
    ref_s0b = {
        "label_is_NO_EXTRA_FROM_LOOP": verdict["label"] == "NO_EXTRA_FROM_LOOP",
        "scope_v1_py_nocmt_loop_acc": per_cell["scope_V1:py_nocmt"]["loop"]["acc"],
        "scope_v1_py_nocmt_lt_010": per_cell["scope_V1:py_nocmt"]["loop"]["acc"] < 0.10,
    }
    print(f"  [STEP 0b VERDICT] {verdict}", flush=True)

    # --- PART B: M2b Pair #4 — Q_NEAR -> primary on c2:lookup_3assign:A3 (t_read only) ---
    print("\n[M2b Pair #4] Q_NEAR -> primary on c2:lookup_3assign:A3 (t_read only)...", flush=True)
    ix_l3 = cell_slices["c2:lookup_3assign:A3"]
    l3_recs = [flat_recs[i][2] for i in ix_l3]
    l3_ans_t_all = np.asarray([dmap[r["ans_str"]] for r in l3_recs], dtype=np.int64)
    l3_pri_all = [pri_ids[i] for i in ix_l3]
    l3_qn_all = [qnear_ids[i] for i in ix_l3]
    t1_l3_p = t1_pri[ix_l3]
    t1_l3_q = t1_qn[ix_l3]
    split_i = [j for j in range(160) if (t1_l3_q[j] == l3_ans_t_all[j]) and (t1_l3_p[j] != l3_ans_t_all[j])]
    M = len(split_i)
    s_ids = [l3_qn_all[j] for j in split_i]
    d_ids = [l3_pri_all[j] for j in split_i]
    ans_t = l3_ans_t_all[split_i]
    ans_ints = [int(l3_recs[j]["ans_str"]) for j in split_i]
    der = g1g_mod.make_derangement(M, ans_ints, SEED_M2B_QNEAR_DERANG)
    s_apos = [[len(s) - 1] for s in s_ids]
    d_apos = [[len(s) - 1] for s in d_ids]

    s_ah = g1g_mod.capture_residuals_at_depths(lm, layers, s_ids, PATCH_DEPTHS, s_apos, dev)
    d_ah = g1g_mod.capture_residuals_at_depths(lm, layers, d_ids, PATCH_DEPTHS, d_apos, dev)
    # Self-identity check
    t1_si = g1g_mod.eval_patched_top1(lm, layers, W_lm, softcap, d_ids[:8], 19, d_apos[:8], d_ah[19][:8], dev, batch_size=8)
    assert np.array_equal(t1_si, t1_l3_p[split_i[:8]])

    m2b_qn_depths: dict[str, Any] = {}
    for dp in PATCH_DEPTHS:
        sw = float((g1g_mod.eval_patched_top1(lm, layers, W_lm, softcap, d_ids, dp, d_apos, s_ah[dp], dev) == ans_t).mean())
        ct_r = float((g1g_mod.eval_patched_top1(lm, layers, W_lm, softcap, d_ids, dp, d_apos, [s_ah[dp][der[k]] for k in range(M)], dev) == ans_t).mean())
        ct_w = float((g1g_mod.eval_patched_top1(lm, layers, W_lm, softcap, d_ids, dp, d_apos, [d_ah[dp][der[k]] for k in range(M)], dev) == ans_t).mean())
        m2b_qn_depths[f"L{dp}"] = {
            "swap_turn": round(sw, 5),
            "ctrl_diff_item_q_near": round(ct_r, 5),
            "ctrl_diff_item_primary": round(ct_w, 5),
            "net_vs_q_near_ctrl": round(sw - ct_r, 5),
            "net_vs_primary_ctrl": round(sw - ct_w, 5),
        }
        print(f"  L{dp:2d}: sw={sw:.4f} ctR(qnear)={ct_r:.4f} ctW(pri)={ct_w:.4f} | net_vs_ctW={sw-ct_w:+.4f}", flush=True)

    # --- PART C: Exact G1(d) primary & G1(f) scope attention ranks of locked Step 2 control heads ---
    print("\n[CTRL RANKS] Capturing exact G1(d) primary & G1(f) scope ranks for Step 2 controls...", flush=True)
    s2a = gc_mod.ch_mod.generate_lookup_dataset(seed=gc_mod.SEED_SCREEN_2A, n_per_cell=160)
    s3a = gc_mod.pa_mod.generate_three_assign_dataset(seed=gc_mod.SEED_SCREEN_3A, n_per_cell=160)
    cd = gc_mod.generate_census_dataset(seed=gc_mod.SEED_CENSUS_DISC, n_per_form=160)
    cc = gc_mod.generate_census_dataset(seed=gc_mod.SEED_CENSUS_CONF, n_per_form=160)
    prior = {x["prompt"] for fd in (cd, cc) for fdict in fd.values() for lst in fdict.values() for x in lst}
    scope_ev = fb_mod.generate_scope_v1_v2(seed=fb_mod.SEED_SCOPE, n_per_cell=160, exclude_prompts=prior)

    s2_py = [x for x in s2a if x["layout"] == "python_assign" and not x["is_recent"]]
    s3_py = [x for x in s3a if x["layout"] == "python_assign" and not x["is_recent"]]
    scr_map: dict[str, np.ndarray] = {}
    for tag, lst, is3 in (("g1d_pri_s2a_py", s2_py, False), ("g1d_pri_s3a_py", s3_py, True)):
        ids_p = [g1_mod.encode_primary(gtok, x["prompt"]) for x in lst]
        pn = [g1f_mod.locate_in_primary(gtok, x["prompt"], x["spans"][x["k_ans"]]["val_s"], x["spans"][x["k_ans"]]["val_e"], dmap[str(x["ans_val"])]) for x in lst]
        pf = [g1f_mod.locate_in_primary(gtok, x["prompt"], x["spans"][x["k_first"] if is3 else x["stale_stmt_idxs"][0]]["val_s"], x["spans"][x["k_first"] if is3 else x["stale_stmt_idxs"][0]]["val_e"], dmap[str(x["val_first"] if is3 else x["stale_vals"][0])]) for x in lst]
        pm = [g1f_mod.locate_in_primary(gtok, x["prompt"], x["spans"][x["k_mid"]]["val_s"], x["spans"][x["k_mid"]]["val_e"], dmap[str(x["val_mid"])]) for x in lst] if is3 else None
        scr_map[tag] = g1_mod.run_full_280head_screen(model, lm, ids_p, pn, pf, pm, dev, batch_size=8)["either"]
    scr_map["g1d_pri_pooled_py"] = 0.5 * (scr_map["g1d_pri_s2a_py"] + scr_map["g1d_pri_s3a_py"])

    for var in ("V1", "V2"):
        ia = scope_ev[var]["A"]
        pnc = [sr1_mod.strip_scope_comment_py(x["prompt"]) for x in ia]
        ids_s = [g1_mod.encode_primary(gtok, p) for p in pnc]
        pr = [g1f_mod.locate_in_primary(gtok, p, x["outer_span"][0], x["outer_span"][1], dmap[x["ans_str"]]) for x, p in zip(ia, pnc)]
        pw = [g1f_mod.locate_in_primary(gtok, p, x["inner_span"][0], x["inner_span"][1], dmap[x["comp_str"]]) for x, p in zip(ia, pnc)]
        scr_map[f"g1f_pri_scope_{var}"] = g1_mod.run_full_280head_screen(model, lm, ids_s, pr, pw, None, dev, batch_size=8)["either"]
    scr_map["g1f_pri_scope_pooled"] = 0.5 * (scr_map["g1f_pri_scope_V1"] + scr_map["g1f_pri_scope_V2"])

    kv_nr = [x for x in s3a if x["layout"] == "kv_log" and not x["is_recent"]]
    ids_kv = [g1_mod.encode_primary(gtok, x["prompt"]) for x in kv_nr]
    scr_map["g1f_pri_kv_log_nr"] = g1_mod.run_full_280head_screen(
        model, lm, ids_kv,
        [g1f_mod.locate_in_primary(gtok, x["prompt"], x["spans"][x["k_ans"]]["val_s"], x["spans"][x["k_ans"]]["val_e"], dmap[str(x["ans_val"])]) for x in kv_nr],
        [g1f_mod.locate_in_primary(gtok, x["prompt"], x["spans"][x["k_first"]]["val_s"], x["spans"][x["k_first"]]["val_e"], dmap[str(x["val_first"])]) for x in kv_nr],
        [g1f_mod.locate_in_primary(gtok, x["prompt"], x["spans"][x["k_mid"]]["val_s"], x["spans"][x["k_mid"]]["val_e"], dmap[str(x["val_mid"])]) for x in kv_nr],
        dev, batch_size=8,
    )["either"]

    # Read raw pooled_py ranks from committed 90d936b M1 report
    m1_rep = json.loads((SCRIPT_DIR.parent / "v4_reasoning_unlock" / "exploratory_gemma4_e2b_it_g1g_map_checks_report.json").read_text())
    ctrl_ranks: dict[str, Any] = {}
    for li, hi in STEP2_CTRL_HEADS:
        hnm = f"L{li}H{hi}"
        rw_raw = m1_rep["M1_home_and_chat_change"]["part_c_base_vs_chat_raw_lookback"]["pooled_py"]["heads"][hnm]["chat_raw"]
        ctrl_ranks[hnm] = {
            "g1d_raw_pooled_py": {"rank": rw_raw["rank"], "either": rw_raw["either"]},
            **{
                sk: {
                    "rank": g1f_mod.compute_exact_rank(mat, li, hi),
                    "either": round(float(mat[li, hi]), 5),
                }
                for sk, mat in scr_map.items()
            },
        }
        print(
            f"  {hnm}: g1d_pri_pool=#{ctrl_ranks[hnm]['g1d_pri_pooled_py']['rank']} ({ctrl_ranks[hnm]['g1d_pri_pooled_py']['either']:.4f}) | "
            f"g1d_raw_pool=#{rw_raw['rank']} ({rw_raw['either']:.4f}) | "
            f"g1f_scope_pool=#{ctrl_ranks[hnm]['g1f_pri_scope_pooled']['rank']} ({ctrl_ranks[hnm]['g1f_pri_scope_pooled']['either']:.4f}) | "
            f"g1f_kv=#{ctrl_ranks[hnm]['g1f_pri_kv_log_nr']['rank']} ({ctrl_ranks[hnm]['g1f_pri_kv_log_nr']['either']:.4f})",
            flush=True,
        )

    report = {
        "status": "OK",
        "experiment": "GEMMA4_E2B_IT_STEP0B_AND_M2B_QNEAR",
        "authority_ref": "AUTHOR'S NOTE (2026-12-07 ~10:25 PT) (paper agent), Secs 3, 5, 6 (forward-only)",
        "model_chat": f"google/gemma-4-E2B-it@{REV_E2B_IT}",
        "specs": SPECS,
        "specs_sha256": hashlib.sha256(json.dumps(SPECS, sort_keys=True).encode("utf-8")).hexdigest(),
        "stage1_replies_sha256": s1_replies_sha,
        "startup_bf16_parity_max_abs_diff": round(bf16_par, 6),
        "fp32_readout_note": g1_mod.FP32_NOTE,
        "open_book_disclaimer": g1_mod.OPEN_BOOK_NOTE,
        "zero_text_stored": True,
        "script_sha256": sha256_file(Path(__file__).resolve()),
        "step0b_loop_rebuild": {
            "referee_prediction": REFEREE_PRED,
            "total_cutoffs_at_256": int(sum(s1_cuts)),
            "total_items": n_tot,
            "build_fault_checked_cells": list(BUILD_FAULT_CELLS),
            "aggregate_scores": agg,
            "verdict": verdict,
            "referee_prediction_checks": ref_s0b,
            "stage1_content_audits": s1_audit,
            "per_cell": per_cell,
        },
        "m2b_pair4_q_near_to_primary": {
            "cell": "c2:lookup_3assign:A3",
            "direction": "Q_NEAR -> primary (answer_pos t_read only)",
            "seed_derang": SEED_M2B_QNEAR_DERANG,
            "q_near_acc_all160": round(float((t1_l3_q == l3_ans_t_all).mean()), 5),
            "primary_acc_all160": round(float((t1_l3_p == l3_ans_t_all).mean()), 5),
            "n_split": M,
            "self_identity_L19_exact": True,
            "by_depth": m2b_qn_depths,
        },
        "step2_locked_control_heads_exact_ranks_of_280": ctrl_ranks,
        "elapsed_sec": round(time.time() - t_start, 2),
    }

    out_path = Path(args.out)
    tmp = out_path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, out_path)
    print(f"\n[DONE] Saved {out_path} ({out_path.stat().st_size} B, SHA={sha256_file(out_path)}) in {report['elapsed_sec']:.1f}s", flush=True)


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Phase G2 Step 0b (two-turn loop) + M2b pair #4 (Q_NEAR -> primary)")
    ap.add_argument("--mode", choices=("self-test", "run"), required=True)
    ap.add_argument(
        "--out",
        default=str(
            SCRIPT_DIR.parent
            / "v4_reasoning_unlock"
            / "exploratory_gemma4_e2b_it_step0b_and_m2b_qnear_report.json"
        ),
    )
    return ap.parse_args()


if __name__ == "__main__":
    args = parse_args()
    if args.mode == "self-test":
        mode_self_test()
    else:
        mode_run(args)
