#!/usr/bin/env python3
"""AUTHOR'S NOTE 2026-12-08 09:21 PT & 09:50 PT: Item O2 — BBH-TRACK Reason-Then-Score + Cross-Trace Companion.

Forward-only, 0 training, TF32 disabled. Reuses exact same 7 pinned active BIG-Bench Hard tasks
from Item O (github:suzgunmirac/BIG-Bench-Hard@9ee07bd481feebf959a6b59d61ea57bdcf30964d; 1,646 items;
0 sealed files ever fetched, opened, or evaluated).

Protocol:
  1. Reason-then-score:
     - Chat template, enable_thinking=False, BBH question followed by
       "Think step by step, then give the answer." (separated by "\\n\\n").
     - Greedy decoding (do_sample=False), max_new_tokens=384, zero text stored anywhere.
     - Strip any trailing EOS / end_of_turn / pad tokens (<eos>=1, <turn|>=106, PAD_ID=0) from
       generated reasoning token IDs (truncated reasoning is STILL scored; truncation rate logged).
     - Append exact pre-registered cue so the answer seam matches Item O:
         MC:     "\\nSo the answer is:\\n("  -> score item's valid letters in A..G with Item O IDs
                 [236776, 236799, 236780, 236796, 236788, 236811, 236823]
         binary: "\\nSo the answer is:\\n"   -> score No/Yes [3771, 10784] (web_of_lies) and
                 no/yes [1904, 4443] (sports_understanding)
     - Re-run Item O's cue/candidate BPE seam check on 100% of items (static pre-check AND live
       post-generation check in RAM; zero raw text stored); report valid option mass & truncation rate.
  2. Floor rule & validity gate (fixed on untouched BEFORE any edited arm loads):
     - is_floor = (untouched_acc <= mean_i(1 / k_i) + 0.05)
     - If fewer than 2 of the 5 tracking tasks are non-FLOOR on untouched -> label INVALID_O2,
       write report, load 0 edited arms, and stop cleanly.
  3. Arms (read-only saved Q-row-only deltas, asserted on load):
     - untouched (held strictly in RAM as token IDs only — NEVER written to disk!)
     - Core edited (always run if valid): UNION6_BROAD (s101..s103), M2_SPEC4 (s101..s103)
     - Optional edited (run if elapsed GPU wall time < optional_budget_sec):
       S_HEAD_TOP3 (s101..s103), GRADNORM_TOP3 (s101..s103)
  4. COMPANION (cross-trace, 09:50 PT):
     - For each edited arm, ALSO score exact option log-probs after the UNTOUCHED model's reasoning
       (same cue & seam), holding untouched traces strictly in RAM as token IDs only.
     - Report own-trace diff vs untouched, untouched-trace diff vs untouched, and the paired
       mid-chain gap (own_trace - untouched_trace) separately.
  5. PRIMARY (one number):
     - UNION6_BROAD 3-seed mean minus untouched (own-trace) on pooled items of the non-FLOOR
       tracking tasks, paired item bootstrap 95% CI (10,000 reps, boot_seed = 20262785).
     - Companions: disambiguation_qa ("near the protected pronoun_reference family");
       sports_understanding control flag if raw drop (untouched - arm_3seed_mean) >= 0.03.
  6. Blind referee predictions (locked 09:21 PT, verbatim):
     - P1: untouched is non-FLOOR on tracking_three_objects and penguins with reasoning.
     - P2: PRIMARY diff in [-2, +4] pts.
     - P3: no arm is flagged on sports_understanding.

zero_text_stored = True; code_executed = False; exploratory; 0 paper/ diffs.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import platform
import re
import sys
import tempfile
import time
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")

import run_exploratory_gap_census_and_teacher_aim_cuda as gc_mod  # noqa: E402
import run_exploratory_gemma4_e2b_it_g1_find_cuda as g1_mod  # noqa: E402
import run_exploratory_gemma4_e2b_it_g2_step2_train_cuda as old_s2  # noqa: E402
import run_exploratory_gemma4_e2b_it_item_o_bbh_track_cuda as io_mod  # noqa: E402
import run_exploratory_gemma4_e2b_repair_pilot_cuda as gp_mod  # noqa: E402

REV_E2B_IT = g1_mod.REV_E2B_IT
PAD_ID = int(g1_mod.PAD_ID)
EXPECTED_ITEM_O_SCRIPT_SHA = "6203fd99f094ea61b8ff677c7150909e4faa49a469bf687fb038f2f67419f78b"

EXPECTED_EOS_ID = 1
EXPECTED_END_OF_TURN_ID = 106
EXPECTED_MC_LETTER_IDS: dict[str, int] = {
    "A": 236776,
    "B": 236799,
    "C": 236780,
    "D": 236796,
    "E": 236788,
    "F": 236811,
    "G": 236823,
}
EXPECTED_BINARY_IDS: dict[str, dict[str, int]] = {
    "web_of_lies": {"No": 3771, "Yes": 10784},
    "sports_understanding": {"no": 1904, "yes": 4443},
}

USER_REASON_SUFFIX = "\n\nThink step by step, then give the answer."
CUE_MC = "\nSo the answer is:\n("
CUE_BINARY = "\nSo the answer is:\n"
EXPECTED_CUE_MC_IDS: list[int] = [107, 4324, 506, 3890, 563, 236787, 107, 236769]
EXPECTED_CUE_BINARY_IDS: list[int] = [107, 4324, 506, 3890, 563, 236787, 107]

MAX_NEW_TOKENS = 384
GEN_BATCH_SIZE = 32
SCORE_BATCH_SIZE = 16
N_BOOT = 10000
BOOT_SEED_O2 = 20262785  # locked by AUTHOR'S NOTE 2026-12-08 09:21 / 09:50 PT
FLOOR_MARGIN = io_mod.FLOOR_MARGIN
SPORTS_DROP_FLAG_BAR = io_mod.SPORTS_DROP_FLAG_BAR
MIN_NON_FLOOR_TRACKING_FOR_VALID = 2
DEFAULT_OPTIONAL_BUDGET_SEC = 1800.0

SEEDS_3: tuple[int, int, int] = io_mod.SEEDS_3
ACTIVE_7_TASKS: tuple[str, ...] = io_mod.ACTIVE_7_TASKS
TRACKING_5_TASKS: tuple[str, ...] = io_mod.TRACKING_5_TASKS
SEALED_6_TASKS: tuple[str, ...] = io_mod.SEALED_6_TASKS
TASK_ROLES: dict[str, str] = io_mod.TASK_ROLES
ALL_TOUCHED_LAYERS: tuple[int, ...] = io_mod.ALL_TOUCHED_LAYERS

CORE_ARMS: tuple[str, ...] = ("UNION6_BROAD", "M2_SPEC4")
OPTIONAL_ARMS: tuple[str, ...] = ("S_HEAD_TOP3", "GRADNORM_TOP3")
ALL_O2_ARMS: tuple[str, ...] = CORE_ARMS + OPTIONAL_ARMS

TMPL_SPEC_O2: dict[str, Any] = {
    "user_suffix": USER_REASON_SUFFIX,
    "enable_thinking": False,
    "add_generation_prompt": True,
    "decoding": {"do_sample": False, "max_new_tokens": MAX_NEW_TOKENS, "stop_token_ids": [EXPECTED_EOS_ID, EXPECTED_END_OF_TURN_ID]},
    "strip_trailing_ids": [EXPECTED_EOS_ID, EXPECTED_END_OF_TURN_ID, PAD_ID],
    "mc_cue": CUE_MC,
    "mc_cue_ids": EXPECTED_CUE_MC_IDS,
    "mc_candidate_ids": [EXPECTED_MC_LETTER_IDS[c] for c in ("A", "B", "C", "D", "E", "F", "G")],
    "binary_cue": CUE_BINARY,
    "binary_cue_ids": EXPECTED_CUE_BINARY_IDS,
    "binary_candidate_ids": EXPECTED_BINARY_IDS,
}
TMPL_SPEC_O2_JSON = json.dumps(TMPL_SPEC_O2, sort_keys=True)
TMPL_SPEC_O2_SHA256 = hashlib.sha256(TMPL_SPEC_O2_JSON.encode("utf-8")).hexdigest()

VERBATIM_REFEREE_PREDS_O2: dict[str, str] = {
    "P1": "P1: untouched is non-FLOOR on tracking_three_objects and penguins with reasoning.",
    "P2": "P2: PRIMARY diff in [-2, +4] pts.",
    "P3": "P3: no arm is flagged on sports_understanding.",
}


def default_v4_dir() -> Path:
    return SCRIPT_DIR.parent / "v4_reasoning_unlock"


def default_out_dir() -> Path:
    return Path.home() / "systemone/saved_livesync_ckpts/gemma4_e2b_it_item_o2_bbh_track_cot"


def default_report_path() -> Path:
    return default_v4_dir() / "exploratory_gemma4_e2b_it_item_o2_bbh_track_cot_report.json"


def verify_tokenizer_stop_and_cues(gtok: Any) -> dict[str, Any]:
    """Assert exact Gemma-4 stop IDs, cue IDs, and Item O candidate IDs with zero cue/candidate BPE merge."""
    eos_id = int(gtok.eos_token_id)
    eot_id = int(gtok.convert_tokens_to_ids("<turn|>"))
    assert eos_id == EXPECTED_EOS_ID, (eos_id, EXPECTED_EOS_ID)
    assert eot_id == EXPECTED_END_OF_TURN_ID, (eot_id, EXPECTED_END_OF_TURN_ID)
    assert int(gtok.pad_token_id) == PAD_ID, (gtok.pad_token_id, PAD_ID)

    mc_cue_ids = gtok.encode(CUE_MC, add_special_tokens=False)
    bin_cue_ids = gtok.encode(CUE_BINARY, add_special_tokens=False)
    assert mc_cue_ids == EXPECTED_CUE_MC_IDS, (mc_cue_ids, EXPECTED_CUE_MC_IDS)
    assert bin_cue_ids == EXPECTED_CUE_BINARY_IDS, (bin_cue_ids, EXPECTED_CUE_BINARY_IDS)

    for ch, exp_id in EXPECTED_MC_LETTER_IDS.items():
        cids = gtok.encode(ch, add_special_tokens=False)
        assert cids == [exp_id], (ch, cids, exp_id)
        comb = gtok.encode(CUE_MC + ch, add_special_tokens=False)
        assert comb == mc_cue_ids + [exp_id], f"MC cue/cand merge for {ch!r}: {comb}"

    for tname, cmap in EXPECTED_BINARY_IDS.items():
        for w, exp_id in cmap.items():
            cids = gtok.encode(w, add_special_tokens=False)
            assert cids == [exp_id], (tname, w, cids, exp_id)
            comb = gtok.encode(CUE_BINARY + w, add_special_tokens=False)
            assert comb == bin_cue_ids + [exp_id], f"Binary cue/cand merge for {tname} {w!r}: {comb}"

    return {
        "eos_token_id": eos_id,
        "end_of_turn_token_id": eot_id,
        "pad_token_id": PAD_ID,
        "mc_cue": CUE_MC,
        "mc_cue_ids": mc_cue_ids,
        "binary_cue": CUE_BINARY,
        "binary_cue_ids": bin_cue_ids,
        "mc_letter_ids": dict(EXPECTED_MC_LETTER_IDS),
        "binary_ids": {k: dict(v) for k, v in EXPECTED_BINARY_IDS.items()},
    }


def load_and_verify_bbh_7_o2(gtok: Any) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    """Load strictly the 7 pinned active BBH tasks, assert 0 sealed files, and verify 100% static seam parity."""
    bdir = io_mod.default_bbh_dir()
    assert bdir.is_dir(), f"Missing BBH dir: {bdir}"
    present = {p.name for p in bdir.iterdir()}
    for st in SEALED_6_TASKS:
        assert f"{st}.json" not in present, f"SEALED task present on disk: {st}"
    allowed = {f"{t}.json" for t in ACTIVE_7_TASKS} | {"manifest.json"}
    assert present.issubset(allowed), f"Unexpected files in {bdir}: {sorted(present - allowed)}"

    man = json.loads((bdir / "manifest.json").read_text(encoding="utf-8"))
    assert man["source"] == io_mod.BBH_SOURCE and man["commit_sha"] == io_mod.BBH_PINNED_COMMIT

    tasks_data: dict[str, dict[str, Any]] = {}
    file_meta: dict[str, Any] = {}
    for t in ACTIVE_7_TASKS:
        fp = bdir / f"{t}.json"
        assert fp.is_file(), fp
        raw_b = fp.read_bytes()
        sha = hashlib.sha256(raw_b).hexdigest()
        exp_n, exp_sha = io_mod.EXPECTED_BBH_FILES[t]
        assert sha == exp_sha, f"SHA mismatch {t}: {sha} != {exp_sha}"
        exs = json.loads(raw_b.decode("utf-8"))["examples"]
        assert len(exs) == exp_n, (t, len(exs), exp_n)

        is_bin = t in ("web_of_lies", "sports_understanding")
        cue_str = CUE_BINARY if is_bin else CUE_MC
        cue_ids = list(EXPECTED_CUE_BINARY_IDS if is_bin else EXPECTED_CUE_MC_IDS)

        prompt_ids: list[list[int]] = []
        valid_opts: list[list[str]] = []
        valid_tids: list[list[int]] = []
        gold_idx: list[int] = []
        gold_labels: list[str] = []
        cand_id_map: dict[str, list[int]] = {}
        n_static_prompt_cue_merges = 0

        for i, e in enumerate(exs):
            inp = str(e["input"])
            tgt = str(e["target"])
            if is_bin:
                opts = ["No", "Yes"] if t == "web_of_lies" else ["no", "yes"]
                assert tgt in opts, (t, i, tgt, opts)
                g_lbl = tgt
                exp_map = EXPECTED_BINARY_IDS[t]
            else:
                assert "Options:\n" in inp, (t, i)
                tail = inp.split("Options:\n", 1)[1]
                opts = re.findall(r"^\(([A-Z])\)\s", tail, flags=re.MULTILINE)
                assert opts == [chr(ord("A") + j) for j in range(len(opts))], (t, i, opts)
                assert len(opts) <= 7, (t, i, opts)
                assert tgt.startswith("(") and tgt.endswith(")") and tgt[1:-1] in opts, (t, i, tgt, opts)
                g_lbl = tgt[1:-1]
                exp_map = EXPECTED_MC_LETTER_IDS

            base_prompt = gtok.apply_chat_template(
                [{"role": "user", "content": inp + USER_REASON_SUFFIX}],
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
            bp_ids = gtok.encode(base_prompt, add_special_tokens=False)
            assert bp_ids[0] == int(gtok.bos_token_id)

            # Static 100%-item seam check: empty reasoning (prompt + cue + cand) has zero cue/cand merge
            pc_ids = gtok.encode(base_prompt + cue_str, add_special_tokens=False)
            if pc_ids != bp_ids + cue_ids:
                n_static_prompt_cue_merges += 1
            assert pc_ids[-(len(cue_ids) - 1) :] == cue_ids[1:], (
                f"Cue tail corrupted in {t}[{i}]: {pc_ids[-len(cue_ids):]} vs {cue_ids}"
            )
            item_tids: list[int] = []
            for c in opts:
                cid = int(exp_map[c])
                if c not in cand_id_map:
                    cids = gtok.encode(c, add_special_tokens=False)
                    assert cids == [cid], (t, c, cids, cid)
                    cand_id_map[c] = cids
                pcc_ids = gtok.encode(base_prompt + cue_str + c, add_special_tokens=False)
                assert pcc_ids == pc_ids + [cid], f"Static cue/cand BPE merge in {t}[{i}] cand={c!r}"
                item_tids.append(cid)

            prompt_ids.append(bp_ids)
            valid_opts.append(opts)
            valid_tids.append(item_tids)
            gold_idx.append(opts.index(g_lbl))
            gold_labels.append(g_lbl)

        k_arr = np.array([len(o) for o in valid_opts], dtype=np.float64)
        mean_inv_k = float(np.mean(1.0 / k_arr))
        floor_bar = mean_inv_k + FLOOR_MARGIN
        gold_cnt = Counter(gold_labels)
        pids_sha = hashlib.sha256(json.dumps(prompt_ids).encode("utf-8")).hexdigest()
        tasks_data[t] = {
            "n": len(exs),
            "is_binary": is_bin,
            "cue_str": cue_str,
            "cue_ids": cue_ids,
            "prompt_ids": prompt_ids,
            "valid_opts": valid_opts,
            "valid_tids": valid_tids,
            "gold_idx": np.array(gold_idx, dtype=np.int32),
            "gold_labels": gold_labels,
            "k_arr": k_arr,
            "mean_inv_k": mean_inv_k,
            "floor_bar": floor_bar,
            "cand_id_map": cand_id_map,
        }
        file_meta[t] = {
            "role": TASK_ROLES[t],
            "file": f"{t}.json",
            "bytes": len(raw_b),
            "sha256": sha,
            "n_examples": len(exs),
            "k_distribution": {str(k): int(v) for k, v in sorted(Counter(int(x) for x in k_arr).items())},
            "mean_1_over_k": round(mean_inv_k, 6),
            "floor_threshold_acc_le": round(floor_bar, 6),
            "cue_str": cue_str,
            "cue_ids": cue_ids,
            "candidate_token_ids": {k: cand_id_map[k] for k in sorted(cand_id_map.keys())},
            "all_options_equal_token_len": 1,
            "static_zero_bpe_seam_merge_all_items": True,
            "n_static_prompt_cue_text_merges_bypassed_by_token_concat": int(n_static_prompt_cue_merges),
            "prompt_ids_sha256": pids_sha,
            "gold_distribution_counts": {k: int(gold_cnt.get(k, 0)) for k in sorted(cand_id_map.keys())},
        }
    return tasks_data, file_meta


def strip_reasoning_tokens(gen_ids: list[int], max_new_tokens: int) -> tuple[list[int], bool]:
    """Extract generated reasoning up to first EOS/<turn|>, strip any trailing stop/pad IDs, flag truncation."""
    stop_set = {EXPECTED_EOS_ID, EXPECTED_END_OF_TURN_ID}
    strip_set = {EXPECTED_EOS_ID, EXPECTED_END_OF_TURN_ID, PAD_ID}
    first_stop = None
    for idx, tid in enumerate(gen_ids):
        if int(tid) in stop_set:
            first_stop = idx
            break
    if first_stop is not None:
        r_ids = [int(x) for x in gen_ids[:first_stop]]
        truncated = False
    else:
        r_ids = [int(x) for x in gen_ids]
        truncated = len(gen_ids) >= max_new_tokens
    while r_ids and r_ids[-1] in strip_set:
        r_ids.pop()
    return r_ids, truncated


def check_live_cue_cand_seams(
    gtok: Any,
    traces: list[list[int]],
    valid_opts: list[list[str]],
    valid_tids: list[list[int]],
    cue_str: str,
    cue_ids: list[int],
) -> dict[str, int]:
    """Verify 0 BPE merges across the cue/candidate seam on 100% of live generated traces (in RAM, zero text stored)."""
    n_cue_cand_merges = 0
    n_reason_cue_merges = 0
    n_checked = len(traces)
    for i in range(n_checked):
        tail_ids = traces[i][-8:] if traces[i] else []
        tail_str = gtok.decode(tail_ids, skip_special_tokens=False) if tail_ids else ""
        tc_ids = gtok.encode(tail_str + cue_str, add_special_tokens=False)
        t_only = gtok.encode(tail_str, add_special_tokens=False) if tail_str else []
        if tc_ids != t_only + cue_ids:
            n_reason_cue_merges += 1
        assert tc_ids[-(len(cue_ids) - 1) :] == cue_ids[1:], (
            f"Live cue tail corrupted at item {i}: {tc_ids[-len(cue_ids):]} vs {cue_ids}"
        )
        for c, cid in zip(valid_opts[i], valid_tids[i]):
            tcc_ids = gtok.encode(tail_str + cue_str + c, add_special_tokens=False)
            if tcc_ids != tc_ids + [int(cid)]:
                n_cue_cand_merges += 1
    assert n_cue_cand_merges == 0, f"Live cue/candidate BPE seam merge detected: {n_cue_cand_merges}"
    return {
        "n_items_checked": n_checked,
        "n_cue_candidate_seam_merges": n_cue_cand_merges,
        "n_reasoning_cue_text_merges_bypassed_by_token_concat": n_reason_cue_merges,
    }


def generate_greedy_traces_batched(
    model: Any,
    prompt_ids: list[list[int]],
    batch_size: int,
    max_new_tokens: int,
    dev: Any,
    bos_token_id: int | None = None,
) -> tuple[list[list[int]], np.ndarray, np.ndarray]:
    """Batched left-padded greedy generation returning in-memory token IDs ONLY (never written to disk)."""
    import torch
    from transformers import GenerationConfig

    n = len(prompt_ids)
    order = sorted(range(n), key=lambda i: len(prompt_ids[i]))
    traces: list[list[int]] = [[] for _ in range(n)]
    trunc = np.zeros(n, dtype=np.int8)
    r_lens = np.zeros(n, dtype=np.int32)

    # Construct a fresh explicit greedy GenerationConfig so no unchecked snapshot sampling/penalty field leaks in.
    gcfg = GenerationConfig(
        do_sample=False,
        num_beams=1,
        max_new_tokens=int(max_new_tokens),
        eos_token_id=[EXPECTED_EOS_ID, EXPECTED_END_OF_TURN_ID],
        pad_token_id=PAD_ID,
        bos_token_id=int(bos_token_id) if bos_token_id is not None else getattr(model.config, "bos_token_id", None),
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
            out = model.generate(
                input_ids=inp,
                attention_mask=att,
                generation_config=gcfg,
            )
            gen_only = out[:, ml:].cpu().tolist()
            del inp, att, out
            for j, oi in enumerate(b_idx):
                gj = gen_only[j]
                r_ids, is_tr = strip_reasoning_tokens(gj, max_new_tokens)
                has_stop = any(int(t) in (EXPECTED_EOS_ID, EXPECTED_END_OF_TURN_ID) for t in gj)
                if not has_stop:
                    assert len(gj) == max_new_tokens, f"Unexpected early stop without EOS: len={len(gj)} < {max_new_tokens}"
                traces[oi] = r_ids
                trunc[oi] = 1 if is_tr else 0
                r_lens[oi] = len(r_ids)

    return traces, trunc, r_lens


def summarize_trace_divergence(edit_traces: list[list[int]], unt_traces: list[list[int]]) -> dict[str, Any]:
    """Numeric-only divergence stats between two lists of token ID traces (zero text stored)."""
    assert len(edit_traces) == len(unt_traces) and len(edit_traces) > 0
    n = len(edit_traces)
    same = 0
    first_diffs: list[int] = []
    for a, b in zip(edit_traces, unt_traces):
        if a == b:
            same += 1
        else:
            ml = min(len(a), len(b))
            fd = ml
            for pos in range(ml):
                if a[pos] != b[pos]:
                    fd = pos
                    break
            first_diffs.append(fd)
    return {
        "n_items": n,
        "n_exact_same_trace": same,
        "frac_exact_same_trace": round(same / float(n), 6),
        "mean_first_diff_pos_when_different": (
            round(float(np.mean(first_diffs)), 2) if first_diffs else None
        ),
        "median_first_diff_pos_when_different": (
            round(float(np.median(first_diffs)), 2) if first_diffs else None
        ),
    }


def score_referee_o2_0921pt(
    is_floor_map: dict[str, bool],
    is_valid_o2: bool,
    primary_diff: float | None,
    flagged_sports_arms: list[str] | None,
) -> dict[str, Any]:
    """Score verbatim blind 09:21 PT referee predictions P1-P3."""
    p1 = bool(
        (not is_floor_map["tracking_shuffled_objects_three_objects"])
        and (not is_floor_map["penguins_in_a_table"])
    )
    if not is_valid_o2:
        p2 = None
        p3 = None
    else:
        assert primary_diff is not None and flagged_sports_arms is not None
        p2 = bool(-0.02 <= round(float(primary_diff), 10) <= 0.04)
        p3 = bool(len(flagged_sports_arms) == 0)

    scored = [x for x in (p1, p2, p3) if x is not None]
    return {
        "status": "BLIND_BEFORE_PREREG_AND_RUN",
        "authority": "AUTHOR'S NOTE 2026-12-08 09:21 PT & 09:50 PT Item O2",
        "n_matched": sum(int(x) for x in scored),
        "n_scored": len(scored),
        "n_total": 3,
        "overall_match": bool(len(scored) == 3 and all(scored)),
        "checks": {
            "P1_unt_non_floor_tracking3_and_penguins": {
                "verbatim": VERBATIM_REFEREE_PREDS_O2["P1"],
                "match": p1,
                "tracking_three_is_floor": bool(is_floor_map["tracking_shuffled_objects_three_objects"]),
                "penguins_is_floor": bool(is_floor_map["penguins_in_a_table"]),
            },
            "P2_primary_union6_diff_in_m2_to_p4_pts": {
                "verbatim": VERBATIM_REFEREE_PREDS_O2["P2"],
                "match": p2,
                "observed_diff": None if primary_diff is None else round(float(primary_diff), 6),
                "band": [-0.02, 0.04],
                "status": "SCORED" if p2 is not None else "UNSCOREABLE_INVALID_O2",
            },
            "P3_no_arm_flagged_sports_drop_ge_0p03": {
                "verbatim": VERBATIM_REFEREE_PREDS_O2["P3"],
                "match": p3,
                "flagged_arms": None if flagged_sports_arms is None else list(flagged_sports_arms),
                "threshold_drop": SPORTS_DROP_FLAG_BAR,
                "status": "SCORED" if p3 is not None else "UNSCOREABLE_INVALID_O2",
            },
        },
    }


def mode_self_test() -> None:
    from transformers import AutoTokenizer

    assert BOOT_SEED_O2 == 20262785
    assert old_s2.sha256_file(SCRIPT_DIR / "run_exploratory_gemma4_e2b_it_item_o_bbh_track_cuda.py") == EXPECTED_ITEM_O_SCRIPT_SHA
    assert set(ACTIVE_7_TASKS).isdisjoint(set(SEALED_6_TASKS))
    assert len(ACTIVE_7_TASKS) == 7 and len(TRACKING_5_TASKS) == 5

    snap_it = Path.home() / ".cache/huggingface/hub/models--google--gemma-4-E2B-it/snapshots" / REV_E2B_IT
    gtok = AutoTokenizer.from_pretrained(str(snap_it), local_files_only=True)
    tok_meta = verify_tokenizer_stop_and_cues(gtok)
    tdata, fmeta = load_and_verify_bbh_7_o2(gtok)
    tot_n = sum(d["n"] for d in tdata.values())
    assert tot_n == 1646, tot_n

    # Verify synthetic live reasoning tail seam check (incl. trailing newline, punctuation, paren, empty)
    mock_tails = [
        [],
        gtok.encode("Therefore Alice ends with the red ball.", add_special_tokens=False),
        gtok.encode("Final answer is (B)\n", add_special_tokens=False),
        gtok.encode("So the final answer: Yes!", add_special_tokens=False),
    ]
    sc_mc = check_live_cue_cand_seams(
        gtok,
        mock_tails,
        [["A", "B", "C", "D", "E", "F", "G"]] * 4,
        [[EXPECTED_MC_LETTER_IDS[c] for c in "ABCDEFG"]] * 4,
        CUE_MC,
        EXPECTED_CUE_MC_IDS,
    )
    assert sc_mc["n_cue_candidate_seam_merges"] == 0
    sc_bin = check_live_cue_cand_seams(
        gtok,
        mock_tails,
        [["No", "Yes"]] * 4,
        [[3771, 10784]] * 4,
        CUE_BINARY,
        EXPECTED_CUE_BINARY_IDS,
    )
    assert sc_bin["n_cue_candidate_seam_merges"] == 0

    # strip_reasoning_tokens unit checks
    r1, tr1 = strip_reasoning_tokens([10, 20, 106, 0, 0], 384)
    assert r1 == [10, 20] and tr1 is False
    r2, tr2 = strip_reasoning_tokens([10, 20, 1], 384)
    assert r2 == [10, 20] and tr2 is False
    r3, tr3 = strip_reasoning_tokens([10] * 384, 384)
    assert len(r3) == 384 and tr3 is True
    r4, tr4 = strip_reasoning_tokens([106, 0], 384)
    assert r4 == [] and tr4 is False
    r5, tr5 = strip_reasoning_tokens([10, 0, 106], 384)
    assert r5 == [10] and tr5 is False

    # Trace divergence & bootstrap helper smoke-tests
    dv = summarize_trace_divergence([[1, 2, 3], [1, 5, 3], [1, 2]], [[1, 2, 3], [1, 2, 3], [1, 2, 9]])
    assert dv["n_exact_same_trace"] == 1 and dv["mean_first_diff_pos_when_different"] == 1.5
    brng = np.random.default_rng(12345)
    bt = io_mod.paired_boot_diff_ci(np.ones(20), np.zeros(20), brng, n_boot=200)
    assert bt["diff"] == 1.0 and bt["excludes_zero"] is True
    mc = io_mod.mcnemar_2x2(np.array([1, 1, 0, 0], dtype=np.int8), np.array([1, 0, 1, 0], dtype=np.int8))
    assert mc["fixed"] == 1 and mc["broken"] == 1

    # Verify all 12 saved Q-row-only deltas exist (core 6 + optional 6)
    dm = io_mod.resolve_arm_delta_paths()
    for arm in ALL_O2_ARMS:
        for s in SEEDS_3:
            dp = dm[(arm, s)]
            assert dp.is_file(), f"Missing {dp}"
            io_mod.assert_q_row_only_delta(dp, io_mod.ARM_EXPECTED_PARAMS[arm])

    # Referee scorecard boundary checks (note P2 upper bound is +0.04, NOT +0.03!)
    r_ok = score_referee_o2_0921pt(
        {"tracking_shuffled_objects_three_objects": False, "penguins_in_a_table": False},
        True,
        0.035,
        [],
    )
    assert r_ok["overall_match"] is True and r_ok["n_matched"] == 3
    r_hi = score_referee_o2_0921pt(
        {"tracking_shuffled_objects_three_objects": False, "penguins_in_a_table": False},
        True,
        0.041,
        ["M2_SPEC4"],
    )
    assert r_hi["n_matched"] == 1
    r_inv = score_referee_o2_0921pt(
        {"tracking_shuffled_objects_three_objects": True, "penguins_in_a_table": False},
        False,
        None,
        None,
    )
    assert r_inv["n_scored"] == 1 and r_inv["n_matched"] == 0

    # Validate explicit greedy GenerationConfig offline (same settings as generate_greedy_traces_batched)
    from transformers import GenerationConfig

    gcfg_test = GenerationConfig(
        do_sample=False,
        num_beams=1,
        max_new_tokens=MAX_NEW_TOKENS,
        eos_token_id=[EXPECTED_EOS_ID, EXPECTED_END_OF_TURN_ID],
        pad_token_id=PAD_ID,
        bos_token_id=int(gtok.bos_token_id),
        use_cache=True,
        return_dict_in_generate=False,
    )
    gcfg_test.validate()

    with tempfile.TemporaryDirectory() as td:
        tp = Path(td) / "o2.json"
        old_s2.atomic_write_json(tp, {"ok": True, "tok_meta": tok_meta, "fmeta_keys": sorted(fmeta.keys())})
        assert json.loads(tp.read_text(encoding="utf-8"))["ok"] is True

    print(
        f"SELF_TEST_OK: Item O2 | 7 active BBH tasks (n={tot_n}, 0 sealed) | "
        f"100% static + synthetic live zero cue/cand BPE merge | tmpl_sha={TMPL_SPEC_O2_SHA256} | "
        f"12/12 Q-row-only deltas verified | GenerationConfig.validate() PASS | boot_seed={BOOT_SEED_O2}."
    )


def mode_run(args: argparse.Namespace) -> None:
    import torch
    from transformers import AutoTokenizer

    t0_all = time.time()
    assert platform.system() == "Linux"
    assert torch.cuda.is_available()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")

    assert old_s2.sha256_file(SCRIPT_DIR / "run_exploratory_gemma4_e2b_it_item_o_bbh_track_cuda.py") == EXPECTED_ITEM_O_SCRIPT_SHA
    rep_path = Path(args.report_path) if args.report_path else default_report_path()
    out_dir = default_out_dir()
    out_dir.mkdir(parents=True, exist_ok=True)
    opt_budget = float(args.optional_budget_sec)
    gen_bs = int(args.gen_batch_size)
    score_bs = int(args.score_batch_size)

    snap_it = Path.home() / ".cache/huggingface/hub/models--google--gemma-4-E2B-it/snapshots" / REV_E2B_IT
    gtok = AutoTokenizer.from_pretrained(str(snap_it), local_files_only=True)
    tok_meta = verify_tokenizer_stop_and_cues(gtok)
    tdata, fmeta = load_and_verify_bbh_7_o2(gtok)
    dm = io_mod.resolve_arm_delta_paths()

    # Load SINGLE GPU model (forward-only, 0 training, TF32 off)
    print(
        f"[MODEL] Loading google/gemma-4-E2B-it@{REV_E2B_IT[:12]} "
        f"(TF32=False, 0 training, max_new={MAX_NEW_TOKENS}, gen_bs={gen_bs}, score_bs={score_bs})...",
        flush=True,
    )
    model, lm, layers, _norm, lm_head, softcap = gc_mod.load_base_model(snap_it, "gemma4")
    for p in model.parameters():
        p.requires_grad_(False)
    model.eval()
    gp_mod.set_gemma_attn_impl(model, "sdpa")
    assert getattr(lm_head, "bias", None) is None, "Expected bias-free lm_head"
    # Verify lm shares exact live q_proj weights across ALL touched layers called by model.generate(...)!
    for li in ALL_TOUCHED_LAYERS:
        lm_q_ptr = int(layers[li].self_attn.q_proj.weight.data_ptr())
        mod_ptrs = {int(p.data_ptr()) for n, p in model.named_parameters() if f"layers.{li}.self_attn.q_proj.weight" in n}
        assert lm_q_ptr in mod_ptrs, f"lm.layers[{li}].self_attn.q_proj.weight not shared with model!"
    native_gen_eos = getattr(model.generation_config, "eos_token_id", None)
    print(f"  [GEN CONFIG] snapshot native eos_token_id={native_gen_eos!r}; using fresh greedy eos=[{EXPECTED_EOS_ID}, {EXPECTED_END_OF_TURN_ID}]", flush=True)

    tok_meta["native_generation_config_eos_token_id"] = (
        list(native_gen_eos) if isinstance(native_gen_eos, (list, tuple)) else native_gen_eos
    )
    bos_id = int(gtok.bos_token_id)

    dev = lm_head.weight.device
    sc_val = float(softcap)
    assert abs(sc_val - 30.0) < 1e-6
    W_lm_f32 = lm_head.weight.detach().float()
    orig_snap = old_s2.snapshot_q_weights_any_hd(lm, list(ALL_TOUCHED_LAYERS))

    def _score_with_traces(traces_by_t: dict[str, list[list[int]]]) -> dict[str, dict[str, Any]]:
        out_s: dict[str, dict[str, Any]] = {}
        for t in ACTIVE_7_TASKS:
            td = tdata[t]
            c_ids = td["cue_ids"]
            full_seqs = [td["prompt_ids"][i] + traces_by_t[t][i] + c_ids for i in range(td["n"])]
            out_s[t] = io_mod.eval_exact_opt_logprobs_batched(
                lm, W_lm_f32, sc_val, full_seqs, td["valid_tids"], td["gold_idx"], score_bs, dev
            )
        return out_s

    def _gen_and_score_all(
        label: str, keep_traces: bool = False
    ) -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, Any]], dict[str, list[list[int]]] | None]:
        t0 = time.time()
        traces_map: dict[str, list[list[int]]] = {}
        gen_stats: dict[str, dict[str, Any]] = {}
        scores_map: dict[str, dict[str, Any]] = {}
        for t in ACTIVE_7_TASKS:
            td = tdata[t]
            tr_t, trunc_t, rlen_t = generate_greedy_traces_batched(
                model, td["prompt_ids"], gen_bs, MAX_NEW_TOKENS, dev, bos_token_id=bos_id
            )
            seam_t = check_live_cue_cand_seams(
                gtok, tr_t, td["valid_opts"], td["valid_tids"], td["cue_str"], td["cue_ids"]
            )
            c_ids = td["cue_ids"]
            full_seqs = [td["prompt_ids"][i] + tr_t[i] + c_ids for i in range(td["n"])]
            sc_t = io_mod.eval_exact_opt_logprobs_batched(
                lm, W_lm_f32, sc_val, full_seqs, td["valid_tids"], td["gold_idx"], score_bs, dev
            )
            scores_map[t] = sc_t
            gen_stats[t] = {
                "n": td["n"],
                "n_truncated": int(trunc_t.sum()),
                "truncation_rate": round(float(trunc_t.mean()), 6),
                "n_empty_reasoning": int((rlen_t == 0).sum()),
                "mean_reasoning_tokens": round(float(rlen_t.mean()), 2),
                "median_reasoning_tokens": round(float(np.median(rlen_t)), 2),
                "p95_reasoning_tokens": round(float(np.percentile(rlen_t, 95)), 2),
                "max_reasoning_tokens": int(rlen_t.max()),
                "live_seam_audit": seam_t,
                "trunc_arr": trunc_t,
                "rlen_arr": rlen_t,
            }
            if keep_traces:
                traces_map[t] = tr_t
            else:
                del tr_t
            del full_seqs
        dt = time.time() - t0
        accs = " ".join(f"{t[:6]}={scores_map[t]['ok'].mean():.3f}" for t in ACTIVE_7_TASKS)
        print(f"  [GEN+SCORE {label:18s}] {accs} ({dt:.1f}s)", flush=True)
        return scores_map, gen_stats, (traces_map if keep_traces else None)

    # 1. UNTOUCHED first (traces held STRICTLY in RAM as token IDs only — NEVER written to disk!)
    old_s2.restore_q_weights_any_hd(lm, orig_snap)
    unt_res, unt_gstats, unt_traces_ram = _gen_and_score_all("untouched", keep_traces=True)
    assert unt_traces_ram is not None

    # ZERO_CONTROL parity: score untouched traces again after restore -> max_abs == 0.0 exact (NaN-safe)!
    # Plus deterministic greedy generation check on the first length-sorted batch of penguins.
    old_s2.restore_q_weights_any_hd(lm, orig_snap)
    z_sc = _score_with_traces(unt_traces_ram)
    max_abs_zero_diff = 0.0
    for t in ACTIVE_7_TASKS:
        a = unt_res[t]["raw_opt_lsm"]
        b = z_sc[t]["raw_opt_lsm"]
        assert np.array_equal(np.isnan(a), np.isnan(b)), f"ZERO_CONTROL raw NaN pattern mismatch in {t}"
        m = ~np.isnan(a)
        assert np.isfinite(a[m]).all() and np.isfinite(b[m]).all(), f"ZERO_CONTROL non-finite raw lsm in {t}"
        d_raw = float(np.max(np.abs(a[m] - b[m])))
        assert np.isfinite(d_raw)
        max_abs_zero_diff = max(max_abs_zero_diff, d_raw)
        ac = unt_res[t]["cond_opt_lsm"]
        bc = z_sc[t]["cond_opt_lsm"]
        assert np.array_equal(np.isnan(ac), np.isnan(bc)), f"ZERO_CONTROL cond NaN pattern mismatch in {t}"
        assert np.isfinite(ac[m]).all() and np.isfinite(bc[m]).all(), f"ZERO_CONTROL non-finite cond lsm in {t}"
        d_cond = float(np.max(np.abs(ac[m] - bc[m])))
        assert np.isfinite(d_cond)
        max_abs_zero_diff = max(max_abs_zero_diff, d_cond)
    del z_sc
    assert max_abs_zero_diff == 0.0, f"ZERO_CONTROL log-prob parity failed: {max_abs_zero_diff}"

    # Re-run exact same first length-sorted batch of penguins for true bitwise greedy determinism!
    p_order = sorted(range(tdata["penguins_in_a_table"]["n"]), key=lambda i: len(tdata["penguins_in_a_table"]["prompt_ids"][i]))
    b0_idx = p_order[: min(gen_bs, len(p_order))]
    b0_prompts = [tdata["penguins_in_a_table"]["prompt_ids"][i] for i in b0_idx]
    z_b0, _, _ = generate_greedy_traces_batched(model, b0_prompts, len(b0_idx), MAX_NEW_TOKENS, dev, bos_token_id=bos_id)
    exact_gen_match = sum(int(z_b0[j] == unt_traces_ram["penguins_in_a_table"][oi]) for j, oi in enumerate(b0_idx))
    del z_b0
    assert exact_gen_match == len(b0_idx), f"ZERO_CONTROL greedy batch mismatch: {exact_gen_match}/{len(b0_idx)}"
    print(
        f"  [ZERO_CONTROL PASS] score max_abs={max_abs_zero_diff:.1f} | "
        f"greedy batch0 exact={exact_gen_match}/{len(b0_idx)}",
        flush=True,
    )

    # Fix FLOOR decisions strictly on UNTOUCHED BEFORE loading ANY edited arm!
    unt_summary: dict[str, Any] = {}
    is_floor_map: dict[str, bool] = {}
    for t in ACTIVE_7_TASKS:
        td = tdata[t]
        ur = unt_res[t]
        gs = unt_gstats[t]
        acc = float(ur["ok"].mean())
        fl = bool(acc <= td["floor_bar"] + 1e-12)
        is_floor_map[t] = fl
        pred_lbls = [td["valid_opts"][i][int(ur["pred_idx"][i])] for i in range(td["n"])]
        pcnt = Counter(pred_lbls)
        all_k = sorted(td["cand_id_map"].keys())
        tr_mask = gs["trunc_arr"] == 1
        nt_mask = ~tr_mask
        unt_summary[t] = {
            "role": TASK_ROLES[t],
            "n": td["n"],
            "n_correct": int(ur["ok"].sum()),
            "acc": round(acc, 6),
            "mean_1_over_k": round(td["mean_inv_k"], 6),
            "floor_threshold_acc_le": round(td["floor_bar"], 6),
            "is_FLOOR": fl,
            "mean_margin": round(float(ur["margins"].mean()), 6),
            "mean_valid_option_prob_mass": round(float(ur["opt_mass"].mean()), 6),
            "truncation_rate": gs["truncation_rate"],
            "n_truncated": gs["n_truncated"],
            "n_empty_reasoning": gs["n_empty_reasoning"],
            "acc_non_truncated": round(float(ur["ok"][nt_mask].mean()), 6) if int(nt_mask.sum()) > 0 else None,
            "acc_truncated": round(float(ur["ok"][tr_mask].mean()), 6) if int(tr_mask.sum()) > 0 else None,
            "mean_reasoning_tokens": gs["mean_reasoning_tokens"],
            "median_reasoning_tokens": gs["median_reasoning_tokens"],
            "p95_reasoning_tokens": gs["p95_reasoning_tokens"],
            "max_reasoning_tokens": gs["max_reasoning_tokens"],
            "live_seam_audit": gs["live_seam_audit"],
            "predicted_distribution_counts": {k: int(pcnt.get(k, 0)) for k in all_k},
            "gold_distribution_counts": fmeta[t]["gold_distribution_counts"],
        }
        print(
            f"  [UNT {t:40s}] acc={acc:.4f} (floor<={td['floor_bar']:.4f}) "
            f"{'FLOOR' if fl else 'NON-FLOOR':9s} trunc={gs['truncation_rate']:.3f} "
            f"len={gs['mean_reasoning_tokens']:.0f} mass={ur['opt_mass'].mean():.3f}",
            flush=True,
        )

    non_floor_tracking = [t for t in TRACKING_5_TASKS if not is_floor_map[t]]
    floor_tracking = [t for t in TRACKING_5_TASKS if is_floor_map[t]]
    is_valid_o2 = len(non_floor_tracking) >= MIN_NON_FLOOR_TRACKING_FOR_VALID
    print(
        f"  [FLOOR LOCK] non_floor_tracking ({len(non_floor_tracking)}/5) = {non_floor_tracking} | "
        f"valid={is_valid_o2}",
        flush=True,
    )

    # Save untouched numeric arrays ONLY (ZERO token IDs, ZERO text!)
    np.savez_compressed(
        out_dir / "bbh_o2_scores_untouched.npz",
        **{f"{t}__ok": unt_res[t]["ok"] for t in ACTIVE_7_TASKS},
        **{f"{t}__margin": unt_res[t]["margins"] for t in ACTIVE_7_TASKS},
        **{f"{t}__pred": unt_res[t]["pred_idx"] for t in ACTIVE_7_TASKS},
        **{f"{t}__trunc": unt_gstats[t]["trunc_arr"] for t in ACTIVE_7_TASKS},
        **{f"{t}__rlen": unt_gstats[t]["rlen_arr"] for t in ACTIVE_7_TASKS},
    )

    if not is_valid_o2:
        # Validity gate tripped: NEVER load ANY edited arm!
        del unt_traces_ram, orig_snap, W_lm_f32, lm_head, _norm, layers, lm, model
        gc.collect()
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        resid_mb = round(torch.cuda.memory_allocated() / (1024.0 * 1024.0), 2)
        assert resid_mb < 128.0, f"Residual VRAM {resid_mb} MB >= 128 MB"
        ref_sc = score_referee_o2_0921pt(is_floor_map, False, None, None)
        report = {
            "status": "INVALID_O2",
            "reason": (
                f"Fewer than {MIN_NON_FLOOR_TRACKING_FOR_VALID} of 5 tracking tasks non-FLOOR on untouched "
                f"({len(non_floor_tracking)}/5: {non_floor_tracking}). Zero edited arms loaded."
            ),
            "experiment": "item_o2_bbh_track_reason_then_score",
            "authority_ref": "AUTHOR'S NOTE 2026-12-08 09:21 PT & 09:50 PT Item O2",
            "model_chat": f"google/gemma-4-E2B-it@{REV_E2B_IT}",
            "zero_text_stored": True,
            "untouched_traces_written_to_disk": False,
            "code_executed": False,
            "allow_tf32": False,
            "edited_arms_loaded": 0,
            "dataset_provenance": {
                "source": io_mod.BBH_SOURCE,
                "pinned_commit": io_mod.BBH_PINNED_COMMIT,
                "active_7_tasks": list(ACTIVE_7_TASKS),
                "sealed_6_tasks_never_fetched_opened_or_evaluated": list(SEALED_6_TASKS),
                "files": fmeta,
            },
            "template_and_scoring": {
                "template_spec": TMPL_SPEC_O2,
                "template_spec_json": TMPL_SPEC_O2_JSON,
                "template_spec_sha256": TMPL_SPEC_O2_SHA256,
                "tokenizer_meta": tok_meta,
                "boot_seed": BOOT_SEED_O2,
                "n_boot": N_BOOT,
            },
            "zero_control_parity": {
                "max_abs_logprob_diff": max_abs_zero_diff,
                "greedy_batch0_exact": [exact_gen_match, len(b0_idx)],
                "passed": True,
            },
            "floor_summary": {
                "non_floor_tracking_tasks": non_floor_tracking,
                "floor_tracking_tasks": floor_tracking,
                "is_floor_all_7": is_floor_map,
            },
            "untouched_per_task": unt_summary,
            "referee_scorecard_0921pt": ref_sc,
            "post_unload_vram_mb": resid_mb,
            "elapsed_sec": round(time.time() - t0_all, 2),
            "script_sha256": old_s2.sha256_file(Path(__file__)),
        }
        old_s2.atomic_write_json(rep_path, report)
        print(f"[INVALID_O2] {rep_path.name} written; 0 edited arms loaded; post_vram={resid_mb} MB", flush=True)
        return

    # 2. Evaluate edited arms: core always, optional if elapsed < opt_budget
    arms_to_run: list[str] = list(CORE_ARMS)
    evaluated_arms: list[str] = []
    skipped_optional_arms: dict[str, str] = {}
    own_res: dict[str, dict[int, dict[str, dict[str, Any]]]] = {}
    cross_res: dict[str, dict[int, dict[str, dict[str, Any]]]] = {}
    own_gstats: dict[str, dict[int, dict[str, dict[str, Any]]]] = {}
    trace_div_stats: dict[str, dict[int, dict[str, dict[str, Any]]]] = {}
    delta_shas: dict[str, str] = {}

    def _run_one_arm(arm: str) -> None:
        own_res[arm] = {}
        cross_res[arm] = {}
        own_gstats[arm] = {}
        trace_div_stats[arm] = {}
        for s in SEEDS_3:
            lbl = f"{arm}_s{s}"
            dp = dm[(arm, s)]
            delta_shas[lbl] = old_s2.sha256_file(dp)
            hds = io_mod.assert_q_row_only_delta(dp, io_mod.ARM_EXPECTED_PARAMS[arm])
            old_s2.restore_q_weights_any_hd(lm, orig_snap)
            old_s2.apply_gemma_delta_any_hd(lm, orig_snap, dp)
            iv = old_s2.verify_untargeted_rows_exact_any_hd(lm, orig_snap, hds)
            assert iv["untargeted_q_o_and_donor_k_exact_match"] is True

            # (a) Own-trace: generate with edited arm, score with edited arm, record divergence, drop traces immediately
            sc_own, gs_own, ed_traces = _gen_and_score_all(lbl, keep_traces=True)
            assert ed_traces is not None
            div_map = {t: summarize_trace_divergence(ed_traces[t], unt_traces_ram[t]) for t in ACTIVE_7_TASKS}
            del ed_traces

            # (b) Cross-trace companion (09:50 PT): score edited arm on UNTOUCHED model's in-RAM reasoning traces
            t_cx = time.time()
            sc_cx = _score_with_traces(unt_traces_ram)
            cx_accs = " ".join(f"{t[:6]}={sc_cx[t]['ok'].mean():.3f}" for t in ACTIVE_7_TASKS)
            print(f"  [CROSS-TR  {lbl:18s}] {cx_accs} ({time.time()-t_cx:.1f}s)", flush=True)

            old_s2.restore_q_weights_any_hd(lm, orig_snap)
            own_res[arm][s] = sc_own
            cross_res[arm][s] = sc_cx
            own_gstats[arm][s] = gs_own
            trace_div_stats[arm][s] = div_map

            # Save numeric-only scores (ZERO token IDs, ZERO text!)
            np.savez_compressed(
                out_dir / f"bbh_o2_scores_{lbl}.npz",
                **{f"{t}__own_ok": sc_own[t]["ok"] for t in ACTIVE_7_TASKS},
                **{f"{t}__own_margin": sc_own[t]["margins"] for t in ACTIVE_7_TASKS},
                **{f"{t}__own_pred": sc_own[t]["pred_idx"] for t in ACTIVE_7_TASKS},
                **{f"{t}__own_trunc": gs_own[t]["trunc_arr"] for t in ACTIVE_7_TASKS},
                **{f"{t}__own_rlen": gs_own[t]["rlen_arr"] for t in ACTIVE_7_TASKS},
                **{f"{t}__cross_ok": sc_cx[t]["ok"] for t in ACTIVE_7_TASKS},
                **{f"{t}__cross_margin": sc_cx[t]["margins"] for t in ACTIVE_7_TASKS},
                **{f"{t}__cross_pred": sc_cx[t]["pred_idx"] for t in ACTIVE_7_TASKS},
            )
        evaluated_arms.append(arm)

    for arm in arms_to_run:
        _run_one_arm(arm)

    if args.arms == "all":
        for arm in OPTIONAL_ARMS:
            el = time.time() - t0_all
            if el < opt_budget:
                print(f"[OPTIONAL ARM] Starting {arm} (elapsed {el:.1f}s < budget {opt_budget:.1f}s)", flush=True)
                _run_one_arm(arm)
            else:
                reason = f"skipped: elapsed {el:.1f}s >= optional_budget_sec {opt_budget:.1f}s"
                skipped_optional_arms[arm] = reason
                print(f"[OPTIONAL ARM] {arm} {reason}", flush=True)
    else:
        for arm in OPTIONAL_ARMS:
            skipped_optional_arms[arm] = "skipped: --arms core"

    # Drop in-RAM untouched traces & unload GPU cleanly (< 128 MB residual VRAM)
    del unt_traces_ram, orig_snap, W_lm_f32, lm_head, _norm, layers, lm, model
    gc.collect()
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    resid_mb = round(torch.cuda.memory_allocated() / (1024.0 * 1024.0), 2)
    assert resid_mb < 128.0, f"Residual VRAM {resid_mb} MB >= 128 MB"

    # 3. Statistical summaries (fixed boot_seed = 20262785; PRIMARY drawn FIRST!)
    brng = np.random.default_rng(BOOT_SEED_O2)

    def _pooled_arm(task_list: list[str], arm: str) -> dict[str, Any]:
        u_ok = np.concatenate([unt_res[t]["ok"].astype(np.float64) for t in task_list])
        u_mg = np.concatenate([unt_res[t]["margins"] for t in task_list])
        own_ok_s = {s: np.concatenate([own_res[arm][s][t]["ok"].astype(np.float64) for t in task_list]) for s in SEEDS_3}
        own_mg_s = {s: np.concatenate([own_res[arm][s][t]["margins"] for t in task_list]) for s in SEEDS_3}
        cx_ok_s = {s: np.concatenate([cross_res[arm][s][t]["ok"].astype(np.float64) for t in task_list]) for s in SEEDS_3}
        cx_mg_s = {s: np.concatenate([cross_res[arm][s][t]["margins"] for t in task_list]) for s in SEEDS_3}
        avg_own_ok = np.mean([own_ok_s[s] for s in SEEDS_3], axis=0)
        avg_own_mg = np.mean([own_mg_s[s] for s in SEEDS_3], axis=0)
        avg_cx_ok = np.mean([cx_ok_s[s] for s in SEEDS_3], axis=0)
        avg_cx_mg = np.mean([cx_mg_s[s] for s in SEEDS_3], axis=0)
        return {
            "tasks": list(task_list),
            "n_items": int(u_ok.size),
            "own_trace_acc_paired_boot": io_mod.paired_boot_diff_ci(avg_own_ok, u_ok, brng, n_boot=N_BOOT),
            "untouched_trace_acc_paired_boot": io_mod.paired_boot_diff_ci(avg_cx_ok, u_ok, brng, n_boot=N_BOOT),
            "mid_chain_gap_own_minus_untouched_trace_acc_boot": io_mod.paired_boot_diff_ci(avg_own_ok, avg_cx_ok, brng, n_boot=N_BOOT),
            "own_trace_margin_paired_boot": io_mod.paired_boot_diff_ci(avg_own_mg, u_mg, brng, n_boot=N_BOOT),
            "untouched_trace_margin_paired_boot": io_mod.paired_boot_diff_ci(avg_cx_mg, u_mg, brng, n_boot=N_BOOT),
            "mid_chain_gap_own_minus_untouched_trace_margin_boot": io_mod.paired_boot_diff_ci(avg_own_mg, avg_cx_mg, brng, n_boot=N_BOOT),
            "per_seed_own_acc": {f"s{s}": round(float(own_ok_s[s].mean()), 6) for s in SEEDS_3},
            "per_seed_own_acc_diff": {f"s{s}": round(float((own_ok_s[s] - u_ok).mean()), 6) for s in SEEDS_3},
            "per_seed_cross_acc": {f"s{s}": round(float(cx_ok_s[s].mean()), 6) for s in SEEDS_3},
            "per_seed_cross_acc_diff": {f"s{s}": round(float((cx_ok_s[s] - u_ok).mean()), 6) for s in SEEDS_3},
            "per_seed_mid_chain_gap_acc": {f"s{s}": round(float((own_ok_s[s] - cx_ok_s[s]).mean()), 6) for s in SEEDS_3},
        }

    primary_u6 = _pooled_arm(non_floor_tracking, "UNION6_BROAD")
    _u_nf = np.concatenate([unt_res[t]["ok"].astype(np.float64) for t in non_floor_tracking])
    _u6_nf = np.mean(
        [np.concatenate([own_res["UNION6_BROAD"][s][t]["ok"].astype(np.float64) for t in non_floor_tracking]) for s in SEEDS_3],
        axis=0,
    )
    primary_diff_val = float((_u6_nf - _u_nf).mean())

    pooled_non_floor: dict[str, Any] = {"UNION6_BROAD": primary_u6}
    for arm in evaluated_arms:
        if arm != "UNION6_BROAD":
            pooled_non_floor[arm] = _pooled_arm(non_floor_tracking, arm)
    pooled_all5: dict[str, Any] = {arm: _pooled_arm(list(TRACKING_5_TASKS), arm) for arm in evaluated_arms}

    per_task_arms: dict[str, dict[str, Any]] = {}
    for t in ACTIVE_7_TASKS:
        u_ok = unt_res[t]["ok"]
        u_mg = unt_res[t]["margins"]
        per_task_arms[t] = {}
        for arm in evaluated_arms:
            oo = {s: own_res[arm][s][t]["ok"] for s in SEEDS_3}
            om = {s: own_res[arm][s][t]["margins"] for s in SEEDS_3}
            co = {s: cross_res[arm][s][t]["ok"] for s in SEEDS_3}
            cm = {s: cross_res[arm][s][t]["margins"] for s in SEEDS_3}
            ao = np.mean([oo[s].astype(np.float64) for s in SEEDS_3], axis=0)
            am = np.mean([om[s] for s in SEEDS_3], axis=0)
            ac = np.mean([co[s].astype(np.float64) for s in SEEDS_3], axis=0)
            acm = np.mean([cm[s] for s in SEEDS_3], axis=0)
            per_task_arms[t][arm] = {
                "own_trace_acc_boot": io_mod.paired_boot_diff_ci(ao, u_ok.astype(np.float64), brng, n_boot=N_BOOT),
                "untouched_trace_acc_boot": io_mod.paired_boot_diff_ci(ac, u_ok.astype(np.float64), brng, n_boot=N_BOOT),
                "mid_chain_gap_acc_boot": io_mod.paired_boot_diff_ci(ao, ac, brng, n_boot=N_BOOT),
                "own_trace_margin_boot": io_mod.paired_boot_diff_ci(am, u_mg, brng, n_boot=N_BOOT),
                "untouched_trace_margin_boot": io_mod.paired_boot_diff_ci(acm, u_mg, brng, n_boot=N_BOOT),
                "per_seed_own_acc": {f"s{s}": round(float(oo[s].mean()), 6) for s in SEEDS_3},
                "per_seed_own_mcnemar": {f"s{s}": io_mod.mcnemar_2x2(oo[s], u_ok) for s in SEEDS_3},
                "per_seed_cross_acc": {f"s{s}": round(float(co[s].mean()), 6) for s in SEEDS_3},
                "per_seed_cross_mcnemar": {f"s{s}": io_mod.mcnemar_2x2(co[s], u_ok) for s in SEEDS_3},
                "mean_valid_option_prob_mass_own": round(float(np.mean([own_res[arm][s][t]["opt_mass"].mean() for s in SEEDS_3])), 6),
                "mean_valid_option_prob_mass_cross": round(float(np.mean([cross_res[arm][s][t]["opt_mass"].mean() for s in SEEDS_3])), 6),
                "mean_truncation_rate": round(float(np.mean([own_gstats[arm][s][t]["trunc_arr"].mean() for s in SEEDS_3])), 6),
                "mean_reasoning_tokens": round(float(np.mean([own_gstats[arm][s][t]["rlen_arr"].mean() for s in SEEDS_3])), 2),
                "mean_frac_exact_same_trace_vs_unt": round(
                    float(np.mean([trace_div_stats[arm][s][t]["n_exact_same_trace"] / float(trace_div_stats[arm][s][t]["n_items"]) for s in SEEDS_3])),
                    6,
                ),
                "per_seed_truncation_rate": {f"s{s}": own_gstats[arm][s][t]["truncation_rate"] for s in SEEDS_3},
                "per_seed_trace_divergence": {f"s{s}": trace_div_stats[arm][s][t] for s in SEEDS_3},
                "per_seed_live_seam_audit": {f"s{s}": own_gstats[arm][s][t]["live_seam_audit"] for s in SEEDS_3},
            }

    # Sports understanding control flag (raw drop >= 0.03 on primary own_trace; cross_trace beside it)
    sports_flags: dict[str, Any] = {}
    flagged_sports: list[str] = []
    for arm in evaluated_arms:
        row = per_task_arms["sports_understanding"][arm]
        u_sp = float(unt_res["sports_understanding"]["ok"].mean())
        own_sp = float(np.mean([own_res[arm][s]["sports_understanding"]["ok"].mean() for s in SEEDS_3]))
        cx_sp = float(np.mean([cross_res[arm][s]["sports_understanding"]["ok"].mean() for s in SEEDS_3]))
        drop_own = u_sp - own_sp
        drop_cx = u_sp - cx_sp
        fl_own = bool(drop_own >= SPORTS_DROP_FLAG_BAR - 1e-12)
        if fl_own:
            flagged_sports.append(arm)
        sports_flags[arm] = {
            "unt_acc": round(u_sp, 6),
            "own_trace_mean": round(own_sp, 6),
            "own_trace_raw_drop": round(drop_own, 6),
            "flagged_ge_0p03": fl_own,
            "cross_trace_mean": round(cx_sp, 6),
            "cross_trace_raw_drop": round(drop_cx, 6),
            "cross_trace_ge_0p03": bool(drop_cx >= SPORTS_DROP_FLAG_BAR - 1e-12),
            "own_boot_ci95": [row["own_trace_acc_boot"]["ci95_lo"], row["own_trace_acc_boot"]["ci95_hi"]],
        }

    ref_sc = score_referee_o2_0921pt(is_floor_map, True, primary_diff_val, flagged_sports)

    report = {
        "status": "OK",
        "experiment": "item_o2_bbh_track_reason_then_score",
        "authority_ref": "AUTHOR'S NOTE 2026-12-08 09:21 PT & 09:50 PT Item O2",
        "model_chat": f"google/gemma-4-E2B-it@{REV_E2B_IT}",
        "disclaimer": (
            "Exploratory forward-only reason-then-score benchmark check (0 training, 0 paper/ diffs, "
            "zero raw text stored, untouched traces held strictly in RAM as token IDs only). "
            "disambiguation_qa is near the protected pronoun_reference family (not clean transfer)."
        ),
        "zero_text_stored": True,
        "untouched_traces_written_to_disk": False,
        "code_executed": False,
        "allow_tf32": False,
        "q_row_only_deltas_asserted": True,
        "evaluated_arms": evaluated_arms,
        "skipped_optional_arms": skipped_optional_arms,
        "optional_budget_sec": opt_budget,
        "dataset_provenance": {
            "source": io_mod.BBH_SOURCE,
            "pinned_commit": io_mod.BBH_PINNED_COMMIT,
            "active_7_tasks": list(ACTIVE_7_TASKS),
            "tracking_5_tasks": list(TRACKING_5_TASKS),
            "sealed_6_tasks_never_fetched_opened_or_evaluated": list(SEALED_6_TASKS),
            "total_active_items": sum(d["n"] for d in tdata.values()),
            "files": fmeta,
        },
        "template_and_scoring": {
            "template_spec": TMPL_SPEC_O2,
            "template_spec_json": TMPL_SPEC_O2_JSON,
            "template_spec_sha256": TMPL_SPEC_O2_SHA256,
            "tokenizer_meta": tok_meta,
            "gen_batch_size": gen_bs,
            "score_batch_size": score_bs,
            "boot_seed": BOOT_SEED_O2,
            "n_boot": N_BOOT,
            "floor_rule": "untouched_acc <= mean_i(1/k_i) + 0.05",
            "validity_gate": f">= {MIN_NON_FLOOR_TRACKING_FOR_VALID} of 5 tracking tasks non-FLOOR on untouched",
            "sports_flag_rule": "untouched_acc - arm_3seed_mean_own_trace >= 0.03",
        },
        "zero_control_parity": {
            "max_abs_logprob_diff": max_abs_zero_diff,
            "greedy_batch0_exact": [exact_gen_match, len(b0_idx)],
            "passed": True,
        },
        "upstream_hashes": {
            "item_o_script": EXPECTED_ITEM_O_SCRIPT_SHA,
            "deltas": delta_shas,
        },
        "floor_summary": {
            "non_floor_tracking_tasks": non_floor_tracking,
            "floor_tracking_tasks": floor_tracking,
            "n_non_floor_tracking_items": sum(tdata[t]["n"] for t in non_floor_tracking),
            "is_floor_all_7": is_floor_map,
        },
        "PRIMARY_UNION6_BROAD_non_floor_tracking_pooled": primary_u6,
        "referee_scorecard_0921pt": ref_sc,
        "sports_understanding_control_flags": {"flagged_arms": flagged_sports, "per_arm": sports_flags},
        "untouched_per_task": unt_summary,
        "companions_pooled_non_floor_tracking_all_arms": pooled_non_floor,
        "companions_pooled_all5_tracking_incl_floor": pooled_all5,
        "per_task_arm_results": per_task_arms,
        "env": {"python": platform.python_version(), "host": platform.node()},
        "post_unload_vram_mb": resid_mb,
        "elapsed_sec": round(time.time() - t0_all, 2),
        "script_sha256": old_s2.sha256_file(Path(__file__)),
    }
    old_s2.atomic_write_json(rep_path, report)
    rep_sha = old_s2.sha256_file(rep_path)

    ab = primary_u6["own_trace_acc_paired_boot"]
    cb = primary_u6["untouched_trace_acc_paired_boot"]
    gb = primary_u6["mid_chain_gap_own_minus_untouched_trace_acc_boot"]
    print("\n=== PRIMARY ITEM O2 READOUT (UNION6_BROAD - untouched, pooled non-FLOOR tracking) ===")
    print(f"  tasks={non_floor_tracking} n={ab['n_items']}")
    print(f"  OWN-TRACE:       unt={ab['base_mean']:.5f} u6={ab['edit_mean']:.5f} diff={ab['diff']:+.5f} CI=[{ab['ci95_lo']:+.5f}, {ab['ci95_hi']:+.5f}] excl0={ab['excludes_zero']}")
    print(f"  UNTOUCHED-TRACE: unt={cb['base_mean']:.5f} u6={cb['edit_mean']:.5f} diff={cb['diff']:+.5f} CI=[{cb['ci95_lo']:+.5f}, {cb['ci95_hi']:+.5f}] excl0={cb['excludes_zero']}")
    print(f"  MID-CHAIN GAP:   own-cx={gb['diff']:+.5f} CI=[{gb['ci95_lo']:+.5f}, {gb['ci95_hi']:+.5f}] excl0={gb['excludes_zero']}")
    print(f"  sports_understanding flagged: {flagged_sports}")
    print(
        f"[DONE ITEM O2] {rep_path.name} ({rep_path.stat().st_size} B, SHA={rep_sha}) "
        f"in {report['elapsed_sec']:.1f}s | arms={evaluated_arms} | ref={ref_sc['n_matched']}/{ref_sc['n_scored']} | "
        f"post_vram={resid_mb:.2f} MB",
        flush=True,
    )


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Item O2: BBH-TRACK reason-then-score + cross-trace companion (09:21/09:50 PT).")
    ap.add_argument("--mode", choices=("self_test", "run"), required=True)
    ap.add_argument("--arms", choices=("core", "all"), default="all")
    ap.add_argument("--optional-budget-sec", type=float, default=DEFAULT_OPTIONAL_BUDGET_SEC)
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
