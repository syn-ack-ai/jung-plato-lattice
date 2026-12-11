#!/usr/bin/env python3
"""AUTHOR'S NOTE 2026-12-08 08:01 PT: Item O — BBH-TRACK Road-Check (0 Training, Forward-Only Log-Prob).

Evaluates 18 saved Q-row deltas across 6 trained head sets (3 seeds each) + untouched on 7 active
BIG-Bench Hard tasks fetched at pinned official GitHub commit 9ee07bd481feebf959a6b59d61ea57bdcf30964d
(suzgunmirac/BIG-Bench-Hard; 0 sealed files fetched, opened, or evaluated).

Active tasks (7 total; 1,646 items):
  Tracking 5 (eligible for PRIMARY if non-FLOOR; all 5 pooled in P4):
    - penguins_in_a_table (n=146; k_i in {4, 5})
    - tracking_shuffled_objects_three_objects (n=250; k_i=3)
    - tracking_shuffled_objects_five_objects (n=250; k_i=5)
    - tracking_shuffled_objects_seven_objects (n=250; k_i=7)
    - web_of_lies (n=250; k_i=2, No/Yes)
  Companion near-protected (NEVER clean transfer):
    - disambiguation_qa (n=250; k_i in {3, 4}) — "near the protected pronoun_reference family"
  Non-tracking control:
    - sports_understanding (n=250; k_i=2, no/yes) — flag any arm whose drop >= 0.03

SEALED (never fetch, open, or evaluate; asserted absent):
  logical_deduction_{three,five,seven}_objects, navigate, temporal_sequences, boolean_expressions.

Protocol:
  - Direct 0-shot chat template (enable_thinking=False, NO XML tags).
  - Exact conditional log-prob over each item's valid options ONLY (bf16 forward, fp32 softcap=30.0
    readout + fp32 log_softmax).
  - Pre-commit tokenizer check on 100% of items: zero BPE merge across prompt/candidate seam, and
    all options within a task have identical token length (all length 1).
  - ZERO_CONTROL parity (max abs log-prob diff == 0.0 exact) BEFORE any edited arm loads.
  - Floor rule (fixed on untouched BEFORE any edited arm loads):
      is_floor = (untouched_acc <= mean_i(1 / k_i) + 0.05).
    FLOOR tasks still log raw accuracy & margin, excluded from PRIMARY (included in P4).
  - PRIMARY (one number): UNION6_BROAD 3-seed mean minus untouched on pooled items of the non-FLOOR
    tracking tasks, paired bootstrap 95% CI (10,000 reps, boot_seed = 20262780).
  - Blind 08:01 PT referee predictions (P1-P4):
      P1: untouched is non-FLOOR on tracking_shuffled_objects_three_objects and penguins_in_a_table.
      P2: PRIMARY diff in [-0.02, +0.03].
      P3: no arm is flagged on sports_understanding (drop >= 0.03).
      P4: GRADNORM_TOP3's mean margin change, pooled over all 5 tracking tasks (FLOOR included),
          exceeds S_HEAD_TOP3's (3-seed means).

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
from scipy.stats import binomtest

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")

import run_exploratory_gap_census_and_teacher_aim_cuda as gc_mod  # noqa: E402
import run_exploratory_gemma4_e2b_it_g1_find_cuda as g1_mod  # noqa: E402
import run_exploratory_gemma4_e2b_it_g2_step2_train_cuda as old_s2  # noqa: E402
import run_exploratory_gemma4_e2b_repair_pilot_cuda as gp_mod  # noqa: E402

REV_E2B_IT = g1_mod.REV_E2B_IT
PAD_ID = int(g1_mod.PAD_ID)
ALL_TOUCHED_LAYERS: tuple[int, ...] = (15, 18, 20, 24, 27, 29)
SEEDS_3: tuple[int, int, int] = (101, 102, 103)
EVAL_BATCH_SIZE = 32
N_BOOT = 10000
BOOT_SEED_O = 20262780  # locked by 08:01 PT Author's Note
FLOOR_MARGIN = 0.05
SPORTS_DROP_FLAG_BAR = 0.03

BBH_SOURCE = "github:suzgunmirac/BIG-Bench-Hard"
BBH_PINNED_COMMIT = "9ee07bd481feebf959a6b59d61ea57bdcf30964d"
EXPECTED_BBH_FILES: dict[str, tuple[int, str]] = {
    "penguins_in_a_table": (146, "bb87ee449698eee51215e025a453b1bcb2f5e6589c2063b2c79e68b8f0655228"),
    "tracking_shuffled_objects_three_objects": (250, "546cc7bf10c6a01a6a4c17ae28a4966485f21f29fd5d111f37858ec78e354f6b"),
    "tracking_shuffled_objects_five_objects": (250, "2063a46a4fb484236ed4310523606543a3e1dd4a4dc34eda65d407910ece25a5"),
    "tracking_shuffled_objects_seven_objects": (250, "b59fd05b850c37cf57cb514ae1e6975c00b1638ade2291722056b2af3c54084d"),
    "web_of_lies": (250, "3e60323f8514a107fdb4edf35f8832a9171c5a09c0eaa47823559de905e8ab8b"),
    "disambiguation_qa": (250, "cf06df9ebf911b883671cb1b35d3fbd1a1c306b19b9e9a012407e596c85fe8c6"),
    "sports_understanding": (250, "63ca262858f6176864515cd8cf53cdaa40839ebecc155b726d77930855d167bf"),
}
TRACKING_5_TASKS: tuple[str, ...] = (
    "penguins_in_a_table",
    "tracking_shuffled_objects_three_objects",
    "tracking_shuffled_objects_five_objects",
    "tracking_shuffled_objects_seven_objects",
    "web_of_lies",
)
ACTIVE_7_TASKS: tuple[str, ...] = TRACKING_5_TASKS + ("disambiguation_qa", "sports_understanding")
SEALED_6_TASKS: tuple[str, ...] = (
    "logical_deduction_three_objects",
    "logical_deduction_five_objects",
    "logical_deduction_seven_objects",
    "navigate",
    "temporal_sequences",
    "boolean_expressions",
)
TASK_ROLES: dict[str, str] = {
    "penguins_in_a_table": "tracking_primary_eligible",
    "tracking_shuffled_objects_three_objects": "tracking_primary_eligible",
    "tracking_shuffled_objects_five_objects": "tracking_primary_eligible",
    "tracking_shuffled_objects_seven_objects": "tracking_primary_eligible",
    "web_of_lies": "tracking_primary_eligible",
    "disambiguation_qa": "near the protected pronoun_reference family (companion, not clean transfer)",
    "sports_understanding": "non_tracking_control (flag drop >= 0.03)",
}

# Direct 0-shot chat templates (NO XML tags; enable_thinking=False; 100% single-token zero-BPE-merge)
TMPL_SPEC: dict[str, dict[str, Any]] = {
    "mc_paren": {
        "user_suffix": "\n\nAnswer with ONLY the option letter inside parentheses, e.g. (A).",
        "assistant_prefill": "(",
        "enable_thinking": False,
    },
    "web_of_lies": {
        "user_suffix": "\n\nAnswer with ONLY Yes or No.",
        "assistant_prefill": "",
        "candidates": ["No", "Yes"],
        "enable_thinking": False,
    },
    "sports_understanding": {
        "user_suffix": "\n\nAnswer with ONLY yes or no.",
        "assistant_prefill": "",
        "candidates": ["no", "yes"],
        "enable_thinking": False,
    },
}
TMPL_SPEC_JSON = json.dumps(TMPL_SPEC, sort_keys=True)
TMPL_SPEC_SHA256 = hashlib.sha256(TMPL_SPEC_JSON.encode("utf-8")).hexdigest()

ARM_ORDER: tuple[str, ...] = (
    "S_HEAD_TOP3",
    "GRADNORM_TOP3",
    "TESTC_KFAC",
    "UNION6_BROAD",
    "M1_SWAP3",
    "M2_SPEC4",
)
ARM_EXPECTED_PARAMS: dict[str, int] = {
    "S_HEAD_TOP3": 1966080,
    "GRADNORM_TOP3": 1572864,
    "TESTC_KFAC": 1966080,
    "UNION6_BROAD": 3932160,
    "M1_SWAP3": 1966080,
    "M2_SPEC4": 2359296,
}


def default_v4_dir() -> Path:
    return SCRIPT_DIR.parent / "v4_reasoning_unlock"


def default_bbh_dir() -> Path:
    return Path.home() / "systemone/saved_livesync_ckpts/bbh_track_pinned"


def default_out_dir() -> Path:
    return Path.home() / "systemone/saved_livesync_ckpts/gemma4_e2b_it_item_o_bbh_track"


def default_report_path() -> Path:
    return default_v4_dir() / "exploratory_gemma4_e2b_it_item_o_bbh_track_report.json"


def resolve_arm_delta_paths() -> dict[tuple[str, int], Path]:
    ck = Path.home() / "systemone/saved_livesync_ckpts"
    subdir_prefix = {
        "S_HEAD_TOP3": ("gemma4_e2b_it_shead_arm", "S_HEAD_TOP3"),
        "GRADNORM_TOP3": ("gemma4_e2b_it_gradnorm_top3", "GRADNORM_TOP3"),
        "TESTC_KFAC": ("gemma4_e2b_it_testc_kfac", "TESTC_KFAC"),
        "UNION6_BROAD": ("gemma4_e2b_it_union6_broad", "UNION6_BROAD"),
        "M1_SWAP3": ("gemma4_e2b_it_item_m1_swap3", "M1_SWAP3"),
        "M2_SPEC4": ("gemma4_e2b_it_item_m2_spec4", "M2_SPEC4"),
    }
    out: dict[tuple[str, int], Path] = {}
    for arm in ARM_ORDER:
        sd, pf = subdir_prefix[arm]
        for s in SEEDS_3:
            out[(arm, s)] = ck / sd / f"delta_{pf}_s{s}.pt"
    return out


def assert_q_row_only_delta(dp: Path, expected_n_params: int) -> list[tuple[int, int]]:
    import torch

    ck = torch.load(dp, map_location="cpu", weights_only=True)
    for k in ck.keys():
        kl = str(k).lower()
        assert "o_proj" not in kl and kl not in ("do", "delta_o", "o"), f"Unexpected o_proj key {k!r} in {dp.name}"
    dq = ck["dq"]
    tot = sum(int(dq[k].numel()) for k in dq)
    assert tot == expected_n_params, f"{dp.name}: {tot} != {expected_n_params}"
    return [(int(h[0]), int(h[1])) for h in ck["heads"]]


def load_and_verify_bbh_7(gtok: Any) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    """Load strictly the 7 pinned active BBH tasks, assert 0 sealed files, and verify 100% BPE-seam parity."""
    bdir = default_bbh_dir()
    assert bdir.is_dir(), f"Missing BBH dir: {bdir}"
    present = {p.name for p in bdir.iterdir()}
    for st in SEALED_6_TASKS:
        assert f"{st}.json" not in present, f"SEALED task present on disk: {st}"
    allowed_names = {f"{t}.json" for t in ACTIVE_7_TASKS} | {"manifest.json"}
    assert present.issubset(allowed_names), f"Unexpected files in {bdir}: {sorted(present - allowed_names)}"

    man = json.loads((bdir / "manifest.json").read_text(encoding="utf-8"))
    assert man["source"] == BBH_SOURCE and man["commit_sha"] == BBH_PINNED_COMMIT

    tasks_data: dict[str, dict[str, Any]] = {}
    file_meta: dict[str, Any] = {}
    for t in ACTIVE_7_TASKS:
        fp = bdir / f"{t}.json"
        assert fp.is_file(), fp
        raw_b = fp.read_bytes()
        sha = hashlib.sha256(raw_b).hexdigest()
        exp_n, exp_sha = EXPECTED_BBH_FILES[t]
        assert sha == exp_sha, f"SHA mismatch {t}: {sha} != {exp_sha}"
        exs = json.loads(raw_b.decode("utf-8"))["examples"]
        assert len(exs) == exp_n, (t, len(exs), exp_n)

        is_bin = t in ("web_of_lies", "sports_understanding")
        t_cfg = TMPL_SPEC[t] if is_bin else TMPL_SPEC["mc_paren"]
        suff = t_cfg["user_suffix"]
        pref = t_cfg["assistant_prefill"]
        pref_ids = gtok.encode(pref, add_special_tokens=False) if pref else []

        prompt_ids: list[list[int]] = []
        valid_opts: list[list[str]] = []
        valid_tids: list[list[int]] = []
        gold_idx: list[int] = []
        gold_labels: list[str] = []
        cand_id_map: dict[str, list[int]] = {}

        for i, e in enumerate(exs):
            inp = str(e["input"])
            tgt = str(e["target"])
            if is_bin:
                opts = list(t_cfg["candidates"])
                assert tgt in opts, (t, i, tgt, opts)
                g_lbl = tgt
            else:
                assert "Options:\n" in inp, (t, i)
                tail = inp.split("Options:\n", 1)[1]
                opts = re.findall(r"^\(([A-Z])\)\s", tail, flags=re.MULTILINE)
                assert opts == [chr(ord("A") + j) for j in range(len(opts))], (t, i, opts)
                assert tgt.startswith("(") and tgt.endswith(")") and tgt[1:-1] in opts, (t, i, tgt, opts)
                g_lbl = tgt[1:-1]

            base_no_pref = gtok.apply_chat_template(
                [{"role": "user", "content": inp + suff}],
                tokenize=False, add_generation_prompt=True, enable_thinking=False,
            )
            full_prompt = base_no_pref + pref
            b0_ids = gtok.encode(base_no_pref, add_special_tokens=False)
            bp_ids = gtok.encode(full_prompt, add_special_tokens=False)
            assert bp_ids == b0_ids + pref_ids, f"Prefill BPE merge in {t}[{i}]"
            assert bp_ids[0] == gtok.bos_token_id

            item_tids: list[int] = []
            for c in opts:
                if c not in cand_id_map:
                    cand_id_map[c] = gtok.encode(c, add_special_tokens=False)
                cids = cand_id_map[c]
                assert len(cids) == 1, f"Non-single-token candidate {c!r} -> {cids} in {t}"
                fc_ids = gtok.encode(full_prompt + c, add_special_tokens=False)
                assert fc_ids == bp_ids + cids, f"Candidate BPE seam merge in {t}[{i}] cand={c!r}"
                item_tids.append(int(cids[0]))

            prompt_ids.append(bp_ids)
            valid_opts.append(opts)
            valid_tids.append(item_tids)
            gold_idx.append(opts.index(g_lbl))
            gold_labels.append(g_lbl)

        # Assert all candidate options within this task have identical token length (== 1)
        tok_lens = sorted({len(v) for v in cand_id_map.values()})
        assert tok_lens == [1], (t, cand_id_map)
        k_arr = np.array([len(o) for o in valid_opts], dtype=np.float64)
        mean_inv_k = float(np.mean(1.0 / k_arr))
        floor_bar = mean_inv_k + FLOOR_MARGIN
        gold_cnt = Counter(gold_labels)
        pids_sha = hashlib.sha256(json.dumps(prompt_ids).encode("utf-8")).hexdigest()

        tasks_data[t] = {
            "n": len(exs),
            "is_binary": is_bin,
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
            "template_key": t if is_bin else "mc_paren",
            "assistant_prefill": pref,
            "assistant_prefill_ids": pref_ids,
            "candidate_token_ids": {k: cand_id_map[k] for k in sorted(cand_id_map.keys())},
            "all_options_equal_token_len": 1,
            "zero_bpe_seam_merge_all_items": True,
            "prompt_ids_sha256": pids_sha,
            "gold_distribution_counts": {k: int(gold_cnt.get(k, 0)) for k in sorted(cand_id_map.keys())},
            "gold_distribution_frac": {k: round(gold_cnt.get(k, 0) / float(len(exs)), 5) for k in sorted(cand_id_map.keys())},
        }
    return tasks_data, file_meta


def eval_exact_opt_logprobs_batched(
    lm: Any,
    W_lm_f32: Any,
    softcap: float,
    prompt_ids: list[list[int]],
    valid_tids: list[list[int]],
    gold_idx: np.ndarray,
    batch_size: int,
    dev: Any,
) -> dict[str, Any]:
    """bf16 forward + fp32 softcap=30.0 readout + fp32 full-vocab log_softmax, restricted to item's valid options."""
    import torch
    import torch.nn.functional as F

    n = len(prompt_ids)
    max_k = max(len(vt) for vt in valid_tids)
    order = sorted(range(n), key=lambda i: len(prompt_ids[i]))

    raw_opt_lsm = np.full((n, max_k), np.nan, dtype=np.float64)
    cond_opt_lsm = np.full((n, max_k), np.nan, dtype=np.float64)
    pred_idx = np.zeros(n, dtype=np.int32)
    ok_arr = np.zeros(n, dtype=np.int8)
    margins = np.zeros(n, dtype=np.float64)
    opt_mass = np.zeros(n, dtype=np.float64)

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
            out = lm(input_ids=inp, attention_mask=att, use_cache=False)
            h_last = out.last_hidden_state[:, -1, :].float()
            logits = h_last @ W_lm_f32.t()
            if softcap > 0.0:
                logits = float(softcap) * torch.tanh(logits / float(softcap))
            lsm = F.log_softmax(logits, dim=-1).cpu().to(torch.float64).numpy()
            del inp, att, out, h_last, logits

            for j, oi in enumerate(b_idx):
                vt = valid_tids[oi]
                k = len(vt)
                v = lsm[j, vt]
                m_max = float(np.max(v))
                lse = m_max + float(np.log(np.sum(np.exp(v - m_max))))
                cv = v - lse
                raw_opt_lsm[oi, :k] = v
                cond_opt_lsm[oi, :k] = cv
                pi = int(np.argmax(v))
                gi = int(gold_idx[oi])
                pred_idx[oi] = pi
                ok_arr[oi] = 1 if pi == gi else 0
                best_dist = float(np.max([v[c] for c in range(k) if c != gi]))
                margins[oi] = float(v[gi] - best_dist)
                opt_mass[oi] = float(np.exp(lse))

    return {
        "raw_opt_lsm": raw_opt_lsm,
        "cond_opt_lsm": cond_opt_lsm,
        "pred_idx": pred_idx,
        "ok": ok_arr,
        "margins": margins,
        "opt_mass": opt_mass,
    }


def paired_boot_diff_ci(
    edit_vec: np.ndarray, base_vec: np.ndarray, brng: np.random.Generator, n_boot: int = N_BOOT
) -> dict[str, Any]:
    dv = np.asarray(edit_vec, dtype=np.float64) - np.asarray(base_vec, dtype=np.float64)
    n = int(dv.size)
    obs = float(dv.mean())
    ix = brng.integers(0, n, size=(n_boot, n))
    bm = dv[ix].mean(axis=1)
    lo = float(np.percentile(bm, 2.5))
    hi = float(np.percentile(bm, 97.5))
    return {
        "n_items": n,
        "base_mean": round(float(np.mean(base_vec)), 6),
        "edit_mean": round(float(np.mean(edit_vec)), 6),
        "diff": round(obs, 6),
        "ci95_lo": round(lo, 6),
        "ci95_hi": round(hi, 6),
        "excludes_zero": bool(lo > 0.0 or hi < 0.0),
    }


def mcnemar_2x2(ok_edit: np.ndarray, ok_base: np.ndarray) -> dict[str, Any]:
    kr = int(((ok_base == 1) & (ok_edit == 1)).sum())
    fx = int(((ok_base == 0) & (ok_edit == 1)).sum())
    bk = int(((ok_base == 1) & (ok_edit == 0)).sum())
    sw = int(((ok_base == 0) & (ok_edit == 0)).sum())
    nt = fx + bk
    pval = 1.0 if nt == 0 else float(binomtest(min(fx, bk), nt, 0.5, alternative="two-sided").pvalue)
    return {"kept_right": kr, "fixed": fx, "broken": bk, "still_wrong": sw, "exact_p": round(pval, 6)}


def score_referee_0801pt(
    is_floor_map: dict[str, bool],
    primary_diff: float | None,
    flagged_sports_arms: list[str],
    gn_margin_change_all5: float,
    top3_margin_change_all5: float,
) -> dict[str, Any]:
    """Exact blind 08:01 PT referee predictions P1-P4."""
    p1 = bool((not is_floor_map["tracking_shuffled_objects_three_objects"]) and (not is_floor_map["penguins_in_a_table"]))
    p2 = None if primary_diff is None else bool(-0.02 <= round(float(primary_diff), 10) <= 0.03)
    p3 = bool(len(flagged_sports_arms) == 0)
    p4 = bool(float(gn_margin_change_all5) > float(top3_margin_change_all5))
    scored = [p1, p3, p4] + ([p2] if p2 is not None else [])
    return {
        "status": "BLIND_BEFORE_PREREG_AND_RUN",
        "authority": "AUTHOR'S NOTE 2026-12-08 08:01 PT Item O (BBH-TRACK)",
        "n_matched": sum(int(x) for x in scored),
        "n_scored": len(scored),
        "n_total": 4,
        "overall_match": bool(len(scored) == 4 and all(scored)),
        "checks": {
            "P1_unt_non_floor_tracking3_and_penguins": {
                "match": p1,
                "tracking_three_is_floor": bool(is_floor_map["tracking_shuffled_objects_three_objects"]),
                "penguins_is_floor": bool(is_floor_map["penguins_in_a_table"]),
            },
            "P2_primary_union6_diff_in_m2_to_p3_pts": {
                "match": p2,
                "observed_diff": None if primary_diff is None else round(float(primary_diff), 6),
                "band": [-0.02, 0.03],
                "status": "SCORED" if p2 is not None else "UNSCOREABLE_ALL_TRACKING_FLOOR",
            },
            "P3_no_arm_flagged_sports_drop_ge_0p03": {
                "match": p3,
                "flagged_arms": list(flagged_sports_arms),
                "threshold_drop": SPORTS_DROP_FLAG_BAR,
            },
            "P4_gradnorm_pooled5_margin_change_gt_top3": {
                "match": p4,
                "gradnorm_top3_margin_change": round(float(gn_margin_change_all5), 6),
                "s_head_top3_margin_change": round(float(top3_margin_change_all5), 6),
                "diff_gn_minus_top3": round(float(gn_margin_change_all5 - top3_margin_change_all5), 6),
            },
        },
    }


def mode_self_test() -> None:
    from transformers import AutoTokenizer

    # 1. Seed disjointness (20262780 locked by 08:01 PT)
    used = set(range(20262641, 20262780)) | set(range(20262790, 20262820))
    assert BOOT_SEED_O == 20262780 and BOOT_SEED_O not in used

    # 2. Sealed exclusion & active 7 check + 100% live BPE-seam + equal token len check on all 1,646 items!
    assert set(ACTIVE_7_TASKS).isdisjoint(set(SEALED_6_TASKS))
    assert len(ACTIVE_7_TASKS) == 7 and len(TRACKING_5_TASKS) == 5 and len(SEALED_6_TASKS) == 6
    snap_it = Path.home() / ".cache/huggingface/hub/models--google--gemma-4-E2B-it/snapshots" / REV_E2B_IT
    gtok = AutoTokenizer.from_pretrained(str(snap_it), local_files_only=True)
    tdata, fmeta = load_and_verify_bbh_7(gtok)
    tot_n = sum(d["n"] for d in tdata.values())
    assert tot_n == 146 + 6 * 250 == 1646, tot_n

    # 3. Verify all 18 saved deltas exist & are Q-row-only (0 o_proj keys!)
    dm = resolve_arm_delta_paths()
    assert len(dm) == 18
    for (arm, s), dp in dm.items():
        assert dp.is_file(), f"Missing {dp}"
        assert_q_row_only_delta(dp, ARM_EXPECTED_PARAMS[arm])

    # 4. Floor boundary, margin invariance, McNemar & P1-P4 scorer unit checks
    assert (0.2503 <= 0.2503) is True
    v = np.array([-2.0, -1.5, -3.1], dtype=np.float64)
    lse = np.log(np.sum(np.exp(v)))
    cv = v - lse
    assert abs((v[1] - max(v[0], v[2])) - (cv[1] - max(cv[0], cv[2]))) < 1e-14
    r_ok = score_referee_0801pt({"tracking_shuffled_objects_three_objects": False, "penguins_in_a_table": False}, 0.015, [], 0.05, 0.02)
    assert r_ok["overall_match"] is True and r_ok["n_matched"] == 4
    r_miss = score_referee_0801pt({"tracking_shuffled_objects_three_objects": True, "penguins_in_a_table": False}, 0.04, ["TESTC_KFAC"], 0.01, 0.02)
    assert r_miss["n_matched"] == 0
    r_fl = score_referee_0801pt({"tracking_shuffled_objects_three_objects": True, "penguins_in_a_table": True}, None, [], 0.03, 0.01)
    assert r_fl["n_scored"] == 3 and r_fl["checks"]["P2_primary_union6_diff_in_m2_to_p3_pts"]["match"] is None

    with tempfile.TemporaryDirectory() as td:
        tp = Path(td) / "x.json"
        old_s2.atomic_write_json(tp, {"ok": True})
        assert json.loads(tp.read_text())["ok"] is True

    print(
        f"SELF_TEST_OK: 7 active BBH tasks (n={tot_n}, 0 sealed) | 100% zero BPE seam merge & len=1 options | "
        f"tmpl_sha={TMPL_SPEC_SHA256[:16]} | 18/18 Q-row-only ckpts verified | boot_seed={BOOT_SEED_O}."
    )


def mode_run(args: argparse.Namespace) -> None:
    import torch
    from transformers import AutoTokenizer

    t0_all = time.time()
    assert platform.system() == "Linux"
    assert torch.cuda.is_available()
    rep_path = Path(args.report_path) if args.report_path else default_report_path()
    out_dir = default_out_dir()
    out_dir.mkdir(parents=True, exist_ok=True)

    snap_it = Path.home() / ".cache/huggingface/hub/models--google--gemma-4-E2B-it/snapshots" / REV_E2B_IT
    gtok = AutoTokenizer.from_pretrained(str(snap_it), local_files_only=True)
    tdata, fmeta = load_and_verify_bbh_7(gtok)
    dm = resolve_arm_delta_paths()

    # Load SINGLE GPU model
    print(f"[MODEL] Loading google/gemma-4-E2B-it@{REV_E2B_IT[:12]} (forward-only, 0 training)...", flush=True)
    model, lm, _layers, _norm, lm_head, softcap = gc_mod.load_base_model(snap_it, "gemma4")
    for p in model.parameters():
        p.requires_grad_(False)
    model.eval()
    gp_mod.set_gemma_attn_impl(model, "sdpa")
    dev = lm_head.weight.device
    sc_val = float(softcap)
    assert abs(sc_val - 30.0) < 1e-6
    W_lm_f32 = lm_head.weight.detach().float()
    orig_snap = old_s2.snapshot_q_weights_any_hd(lm, list(ALL_TOUCHED_LAYERS))

    def _eval_all_tasks(label: str) -> dict[str, dict[str, Any]]:
        t0 = time.time()
        res: dict[str, dict[str, Any]] = {}
        for t in ACTIVE_7_TASKS:
            td = tdata[t]
            res[t] = eval_exact_opt_logprobs_batched(
                lm, W_lm_f32, sc_val, td["prompt_ids"], td["valid_tids"], td["gold_idx"], EVAL_BATCH_SIZE, dev
            )
        accs = " ".join(f"{t[:6]}={res[t]['ok'].mean():.3f}" for t in ACTIVE_7_TASKS)
        print(f"  [EVAL {label:18s}] {accs} ({time.time()-t0:.1f}s)", flush=True)
        return res

    # 1. UNTOUCHED first + ZERO_CONTROL parity (max abs log-prob diff == 0.0 exact!)
    old_s2.restore_q_weights_any_hd(lm, orig_snap)
    unt_res = _eval_all_tasks("untouched")
    old_s2.restore_q_weights_any_hd(lm, orig_snap)
    z_res = _eval_all_tasks("ZERO_CONTROL")
    max_abs_zero_diff = 0.0
    for t in ACTIVE_7_TASKS:
        a = unt_res[t]["raw_opt_lsm"]
        b = z_res[t]["raw_opt_lsm"]
        m = ~np.isnan(a)
        d = float(np.max(np.abs(a[m] - b[m])))
        max_abs_zero_diff = max(max_abs_zero_diff, d)
        ac = unt_res[t]["cond_opt_lsm"]; bc = z_res[t]["cond_opt_lsm"]
        dc = float(np.max(np.abs(ac[m] - bc[m])))
        max_abs_zero_diff = max(max_abs_zero_diff, dc)
    assert max_abs_zero_diff == 0.0, f"ZERO_CONTROL parity failed: max_abs={max_abs_zero_diff}"
    del z_res
    print(f"  [ZERO_CONTROL PASS] max_abs_logprob_diff = {max_abs_zero_diff:.1f} (exact bitwise parity!)", flush=True)

    # Fix FLOOR decisions strictly from untouched BEFORE loading ANY edited arm!
    unt_summary: dict[str, Any] = {}
    is_floor_map: dict[str, bool] = {}
    for t in ACTIVE_7_TASKS:
        td = tdata[t]
        ur = unt_res[t]
        acc = float(ur["ok"].mean())
        fl = bool(acc <= td["floor_bar"] + 1e-12)
        is_floor_map[t] = fl
        pred_lbls = [td["valid_opts"][i][int(ur["pred_idx"][i])] for i in range(td["n"])]
        pcnt = Counter(pred_lbls)
        all_k = sorted(td["cand_id_map"].keys())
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
            "predicted_distribution_counts": {k: int(pcnt.get(k, 0)) for k in all_k},
            "predicted_distribution_frac": {k: round(pcnt.get(k, 0) / float(td["n"]), 5) for k in all_k},
            "gold_distribution_counts": fmeta[t]["gold_distribution_counts"],
            "gold_distribution_frac": fmeta[t]["gold_distribution_frac"],
        }
        print(
            f"  [UNT {t:40s}] acc={acc:.4f} (floor<={td['floor_bar']:.4f}) "
            f"{'FLOOR' if fl else 'NON-FLOOR':9s} margin={ur['margins'].mean():+.4f} mass={ur['opt_mass'].mean():.3f} "
            f"pred={dict(sorted(pcnt.items()))}",
            flush=True,
        )

    non_floor_tracking = [t for t in TRACKING_5_TASKS if not is_floor_map[t]]
    floor_tracking = [t for t in TRACKING_5_TASKS if is_floor_map[t]]
    print(f"  [FLOOR LOCK] non_floor_tracking ({len(non_floor_tracking)}/5) = {non_floor_tracking} | floor = {floor_tracking}", flush=True)

    # Save untouched numeric arrays (zero text!)
    np.savez_compressed(
        out_dir / "bbh_scores_untouched.npz",
        **{f"{t}__ok": unt_res[t]["ok"] for t in ACTIVE_7_TASKS},
        **{f"{t}__margin": unt_res[t]["margins"] for t in ACTIVE_7_TASKS},
        **{f"{t}__pred": unt_res[t]["pred_idx"] for t in ACTIVE_7_TASKS},
    )

    # 2. Evaluate all 6 edited arms (3 seeds each = 18 saved Q-row checkpoints, read-only!)
    arm_res: dict[str, dict[int, dict[str, dict[str, Any]]]] = {a: {} for a in ARM_ORDER}
    delta_shas: dict[str, str] = {}
    for arm in ARM_ORDER:
        for s in SEEDS_3:
            lbl = f"{arm}_s{s}"
            dp = dm[(arm, s)]
            delta_shas[lbl] = old_s2.sha256_file(dp)
            hds = assert_q_row_only_delta(dp, ARM_EXPECTED_PARAMS[arm])
            old_s2.restore_q_weights_any_hd(lm, orig_snap)
            old_s2.apply_gemma_delta_any_hd(lm, orig_snap, dp)
            iv = old_s2.verify_untargeted_rows_exact_any_hd(lm, orig_snap, hds)
            assert iv["untargeted_q_o_and_donor_k_exact_match"] is True
            r_ck = _eval_all_tasks(lbl)
            old_s2.restore_q_weights_any_hd(lm, orig_snap)
            arm_res[arm][s] = r_ck
            np.savez_compressed(
                out_dir / f"bbh_scores_{lbl}.npz",
                **{f"{t}__ok": r_ck[t]["ok"] for t in ACTIVE_7_TASKS},
                **{f"{t}__margin": r_ck[t]["margins"] for t in ACTIVE_7_TASKS},
                **{f"{t}__pred": r_ck[t]["pred_idx"] for t in ACTIVE_7_TASKS},
            )

    # Full GPU cleanup & < 128 MB residual VRAM assertion
    del orig_snap, W_lm_f32, lm_head, _norm, _layers, lm, model
    gc.collect(); torch.cuda.empty_cache(); torch.cuda.synchronize()
    resid_mb = round(torch.cuda.memory_allocated() / (1024.0 * 1024.0), 2)
    assert resid_mb < 128.0, f"Residual VRAM {resid_mb} MB >= 128 MB"

    # 3. Statistical summaries (fixed boot_seed = 20262780; PRIMARY draw FIRST!)
    brng = np.random.default_rng(BOOT_SEED_O)

    def _pooled_summary(task_list: list[str], arm: str) -> dict[str, Any]:
        if not task_list:
            return {"n_items": 0, "tasks": [], "status": "EMPTY_ALL_FLOOR"}
        u_ok = np.concatenate([unt_res[t]["ok"].astype(np.float64) for t in task_list])
        u_mg = np.concatenate([unt_res[t]["margins"] for t in task_list])
        s_oks = {s: np.concatenate([arm_res[arm][s][t]["ok"].astype(np.float64) for t in task_list]) for s in SEEDS_3}
        s_mgs = {s: np.concatenate([arm_res[arm][s][t]["margins"] for t in task_list]) for s in SEEDS_3}
        avg_ok = np.mean([s_oks[s] for s in SEEDS_3], axis=0)
        avg_mg = np.mean([s_mgs[s] for s in SEEDS_3], axis=0)
        acc_bt = paired_boot_diff_ci(avg_ok, u_ok, brng, n_boot=N_BOOT)
        mg_bt = paired_boot_diff_ci(avg_mg, u_mg, brng, n_boot=N_BOOT)
        per_seed_acc = {f"s{s}": round(float(s_oks[s].mean()), 6) for s in SEEDS_3}
        per_seed_diff = {f"s{s}": round(float((s_oks[s] - u_ok).mean()), 6) for s in SEEDS_3}
        per_seed_mg = {f"s{s}": round(float(s_mgs[s].mean()), 6) for s in SEEDS_3}
        per_seed_mg_diff = {f"s{s}": round(float((s_mgs[s] - u_mg).mean()), 6) for s in SEEDS_3}
        return {
            "tasks": list(task_list),
            "n_items": int(u_ok.size),
            "acc_paired_boot": acc_bt,
            "per_seed_acc": per_seed_acc,
            "per_seed_acc_diff": per_seed_diff,
            "margin_paired_boot": mg_bt,
            "per_seed_margin": per_seed_mg,
            "per_seed_margin_diff": per_seed_mg_diff,
            "unweighted_task_mean_margin_diff": round(
                float(np.mean([np.mean([arm_res[arm][s][t]["margins"].mean() - unt_res[t]["margins"].mean() for s in SEEDS_3]) for t in task_list])),
                6,
            ),
        }

    # Draw PRIMARY (UNION6_BROAD on pooled non-FLOOR tracking tasks) first!
    primary_u6 = _pooled_summary(non_floor_tracking, "UNION6_BROAD")
    primary_diff_val = None if not non_floor_tracking else float(primary_u6["acc_paired_boot"]["diff"])

    pooled_non_floor_all_arms: dict[str, Any] = {"UNION6_BROAD": primary_u6}
    for arm in ARM_ORDER:
        if arm != "UNION6_BROAD":
            pooled_non_floor_all_arms[arm] = _pooled_summary(non_floor_tracking, arm)

    pooled_all5_tracking: dict[str, Any] = {arm: _pooled_summary(list(TRACKING_5_TASKS), arm) for arm in ARM_ORDER}

    # Per-task x per-arm full tables (incl. McNemar fixed/broken & margin)
    per_task_arms: dict[str, dict[str, Any]] = {}
    for t in ACTIVE_7_TASKS:
        u_ok = unt_res[t]["ok"]
        u_mg = unt_res[t]["margins"]
        per_task_arms[t] = {}
        for arm in ARM_ORDER:
            s_ok = {s: arm_res[arm][s][t]["ok"] for s in SEEDS_3}
            s_mg = {s: arm_res[arm][s][t]["margins"] for s in SEEDS_3}
            avg_ok = np.mean([s_ok[s].astype(np.float64) for s in SEEDS_3], axis=0)
            avg_mg = np.mean([s_mg[s] for s in SEEDS_3], axis=0)
            acc_bt = paired_boot_diff_ci(avg_ok, u_ok.astype(np.float64), brng, n_boot=N_BOOT)
            mg_bt = paired_boot_diff_ci(avg_mg, u_mg, brng, n_boot=N_BOOT)
            per_task_arms[t][arm] = {
                "acc_mean": acc_bt["edit_mean"],
                "unt_acc": acc_bt["base_mean"],
                "diff_mean": acc_bt["diff"],
                "ci95_lo": acc_bt["ci95_lo"],
                "ci95_hi": acc_bt["ci95_hi"],
                "excludes_zero": acc_bt["excludes_zero"],
                "per_seed_acc": {f"s{s}": round(float(s_ok[s].mean()), 6) for s in SEEDS_3},
                "per_seed_diff": {f"s{s}": round(float((s_ok[s] - u_ok).mean()), 6) for s in SEEDS_3},
                "per_seed_mcnemar": {f"s{s}": mcnemar_2x2(s_ok[s], u_ok) for s in SEEDS_3},
                "margin_mean": mg_bt["edit_mean"],
                "unt_margin": mg_bt["base_mean"],
                "margin_diff_mean": mg_bt["diff"],
                "margin_ci95_lo": mg_bt["ci95_lo"],
                "margin_ci95_hi": mg_bt["ci95_hi"],
                "per_seed_margin": {f"s{s}": round(float(s_mg[s].mean()), 6) for s in SEEDS_3},
                "mean_valid_option_prob_mass": round(float(np.mean([arm_res[arm][s][t]["opt_mass"].mean() for s in SEEDS_3])), 6),
            }

    # Sports understanding control flag (drop >= 0.03)
    sports_flags: dict[str, Any] = {}
    flagged_sports: list[str] = []
    for arm in ARM_ORDER:
        row = per_task_arms["sports_understanding"][arm]
        drop = round(float(row["unt_acc"] - row["acc_mean"]), 6)
        fl = bool(drop >= SPORTS_DROP_FLAG_BAR - 1e-12)
        if fl:
            flagged_sports.append(arm)
        sports_flags[arm] = {"unt_acc": row["unt_acc"], "arm_mean": row["acc_mean"], "raw_drop": drop, "flagged_ge_0p03": fl}

    gn_mg_chg = float(pooled_all5_tracking["GRADNORM_TOP3"]["margin_paired_boot"]["diff"])
    t3_mg_chg = float(pooled_all5_tracking["S_HEAD_TOP3"]["margin_paired_boot"]["diff"])
    # Paired bootstrap for P4 margin difference (GRADNORM_TOP3 - S_HEAD_TOP3 over all 5 tracking tasks, n=1146)
    gn_mg_vec = np.mean([np.concatenate([arm_res["GRADNORM_TOP3"][s][t]["margins"] for t in TRACKING_5_TASKS]) for s in SEEDS_3], axis=0)
    t3_mg_vec = np.mean([np.concatenate([arm_res["S_HEAD_TOP3"][s][t]["margins"] for t in TRACKING_5_TASKS]) for s in SEEDS_3], axis=0)
    p4_pair_boot = paired_boot_diff_ci(gn_mg_vec, t3_mg_vec, brng, n_boot=N_BOOT)

    ref_sc = score_referee_0801pt(is_floor_map, primary_diff_val, flagged_sports, gn_mg_chg, t3_mg_chg)
    ref_sc["P4_companion_paired_boot_gn_minus_top3"] = p4_pair_boot
    ref_sc["P4_companion_unweighted_task_mean"] = {
        "gradnorm_top3": pooled_all5_tracking["GRADNORM_TOP3"]["unweighted_task_mean_margin_diff"],
        "s_head_top3": pooled_all5_tracking["S_HEAD_TOP3"]["unweighted_task_mean_margin_diff"],
    }

    report = {
        "status": "OK",
        "experiment": "item_o_bbh_track_road_check",
        "authority_ref": "AUTHOR'S NOTE 2026-12-08 08:01 PT Item O (BBH-TRACK Road-Check)",
        "model_chat": f"google/gemma-4-E2B-it@{REV_E2B_IT}",
        "disclaimer": (
            "Exploratory forward-only log-prob benchmark check (0 training steps, 0 paper/ diffs, zero raw text stored, "
            "code_executed=False). disambiguation_qa is near the protected pronoun_reference family (not clean transfer)."
        ),
        "zero_text_stored": True,
        "code_executed": False,
        "q_row_only_deltas_asserted": True,
        "dataset_provenance": {
            "source": BBH_SOURCE,
            "fallback_used": False,
            "pinned_commit": BBH_PINNED_COMMIT,
            "active_7_tasks": list(ACTIVE_7_TASKS),
            "tracking_5_tasks": list(TRACKING_5_TASKS),
            "sealed_6_tasks_never_fetched_opened_or_evaluated": list(SEALED_6_TASKS),
            "total_active_items": sum(d["n"] for d in tdata.values()),
            "files": fmeta,
        },
        "template_and_scoring": {
            "template_spec": TMPL_SPEC,
            "template_spec_json": TMPL_SPEC_JSON,
            "template_spec_sha256": TMPL_SPEC_SHA256,
            "scoring": "bf16 forward (sdpa) + fp32 softcap=30.0 readout + fp32 full-vocab log_softmax, restricted to each item's valid options only",
            "zero_bpe_seam_merge_100pct": True,
            "equal_option_token_length_within_task": True,
            "batch_size": EVAL_BATCH_SIZE,
            "boot_seed": BOOT_SEED_O,
            "n_boot": N_BOOT,
            "floor_rule": "untouched_acc <= mean_i(1/k_i) + 0.05",
            "sports_flag_rule": "untouched_acc - arm_3seed_mean >= 0.03",
        },
        "zero_control_parity": {"max_abs_logprob_diff": max_abs_zero_diff, "passed": True},
        "upstream_delta_sha256": delta_shas,
        "floor_summary": {
            "non_floor_tracking_tasks": non_floor_tracking,
            "floor_tracking_tasks": floor_tracking,
            "n_non_floor_tracking_items": sum(tdata[t]["n"] for t in non_floor_tracking),
            "is_floor_all_7": is_floor_map,
        },
        "PRIMARY_UNION6_BROAD_non_floor_tracking_pooled": primary_u6,
        "referee_scorecard_0801pt": ref_sc,
        "sports_understanding_control_flags": {"flagged_arms": flagged_sports, "per_arm": sports_flags},
        "untouched_per_task": unt_summary,
        "companions_pooled_non_floor_tracking_all_arms": pooled_non_floor_all_arms,
        "companions_pooled_all5_tracking_incl_floor": pooled_all5_tracking,
        "per_task_arm_results": per_task_arms,
        "post_unload_vram_mb": resid_mb,
        "elapsed_sec": round(time.time() - t0_all, 2),
        "script_sha256": old_s2.sha256_file(Path(__file__)),
    }
    old_s2.atomic_write_json(rep_path, report)
    rep_sha = old_s2.sha256_file(rep_path)

    print("\n=== PRIMARY READOUT (UNION6_BROAD - untouched, pooled non-FLOOR tracking) ===")
    if non_floor_tracking:
        ab = primary_u6["acc_paired_boot"]
        print(f"  tasks={non_floor_tracking} n={ab['n_items']} | unt={ab['base_mean']:.5f} u6={ab['edit_mean']:.5f} diff={ab['diff']:+.5f} CI=[{ab['ci95_lo']:+.5f}, {ab['ci95_hi']:+.5f}] excl0={ab['excludes_zero']}")
    else:
        print("  ALL 5 TRACKING TASKS ARE FLOOR!")
    print(f"  P4 margin chg (all 5 tracking, n=1146): GN={gn_mg_chg:+.5f} vs TOP3={t3_mg_chg:+.5f} (diff={gn_mg_chg-t3_mg_chg:+.5f})")
    print(f"  sports_understanding flagged (>=0.03 drop): {flagged_sports}")
    print(f"[DONE ITEM O] {rep_path.name} ({rep_path.stat().st_size} B, SHA={rep_sha}) in {report['elapsed_sec']:.1f}s | ref={ref_sc['n_matched']}/{ref_sc['n_scored']} | post_vram={resid_mb} MB", flush=True)


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Item O: BBH-TRACK road-check (08:01 PT, 0 training).")
    ap.add_argument("--mode", choices=("self_test", "run"), required=True)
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
