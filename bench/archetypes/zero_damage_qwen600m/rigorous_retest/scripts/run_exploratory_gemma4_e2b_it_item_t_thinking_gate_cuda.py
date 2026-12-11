#!/usr/bin/env python3
"""Item T: Native-thinking safety & quality gate (0 training, gemma-4-E2B-it, enable_thinking=True).

Authority: AUTHOR'S NOTE 2026-12-08 13:20 PT (clock note: written ~12:55 PT; confirmed unchanged
by AUTHOR'S NOTE 2026-12-08 13:06 PT).

Goal:
  Do the saved step-500 Q-row edits (trained with non-thinking X_struct guards) keep, lift, or hurt
  native-thinking quality and thought termination, and do they leave a KL blind spot on thought tokens?

Arms (Q-row-only, exact step-500 deltas used in Item O2):
  - UNTOUCHED
  - UNION6_BROAD s101..s103 (6 heads: L15H1, L24H3, L24H7, L27H7, L29H1, L29H5; 3,932,160 params)
  - M2_SPEC4     s101..s103 (4 heads: L18H7, L20H3, L24H3, L24H7; 2,359,296 params)

Benchmarks (no overlap with training, X_struct, or sealed BBH):
  1. HumanEval, all 164, pass@1. Reuses G3 harness & dreamer Linux bwrap sandbox (script 5a1bc4a2).
     Code = first fenced code block in the answer section, else raw answer section.
  2. GSM8K test, deterministic subsample n = 200, seed 20262860 (pinned rev 740312ad, SHA ee7b8da9).
     Answer = last number in the answer section: strip commas, $, %, and a trailing period, then
     compare by exact numeric value (Decimal), so 42.0 and 42.00 match gold 42.

Protocol:
  - Native chat template, enable_thinking=True, fresh greedy GenerationConfig (do_sample=False,
    num_beams=1, max_new_tokens=2048, eos_token_id=[1, 106], pad_token_id=0, bos_token_id=2).
  - Split each output into thought and answer tokens at the first closing delimiter <channel|> (101).
  - No closing delimiter before 2048 -> score wrong, log as truncated.
  - Parse failure = closing delimiter emitted, but extraction failed (separate from truncated & wrong).
  - CALIBRATION GATE: untouched on first 10 items of each benchmark first. If > 1/10 is a parse
    failure (truncations do NOT count), stop that benchmark with INVALID_T; do not run its full set.
  - ZERO_CONTROL: exact 0.0 logprob diff, exact batch-0 greedy match, and exact 0.0 fp32 tail KL.
  - zero_text_stored = True (counts, hashes, lengths, metrics only; zero raw text or token lists saved).

Measurements (3-seed item-paired bootstrap, 10k reps, boot_seed 20262861):
  (a) Accuracy / pass@1 per arm; paired diff vs untouched with 95% CI; per-seed McNemar (+fix/-break);
      split by truncated vs not.
  (b) Thought stability: clean termination rate, truncation rate, thought & answer lengths
      (mean / median / p95), exact-trace match vs untouched.
  (c) Answer-only companion: edited arm generates answer after untouched's own thought tokens
      (held in memory as token IDs, incl. closing <channel|>), max_new_tokens = 1024.
      Items where untouched never closed its thought are skipped and scored wrong.
  (d) KL blind spot (teacher-forced IEEE fp32 L15..34 tail, TF32 off): on untouched's own traces,
      mean per-token KL(p_0 || p_edit) in fp64 full-vocab, separately over thought tokens and answer
      tokens (answer KL only over items with non-empty answers); log total thought & answer token
      counts; ratio to each arm's verified fp32 chat50 KL (89851fa protocol).

Wording lock:
  Item T is exploratory with thinking enabled. A THINKING_LIFT on HumanEval is never cited as a
  coding improvement. Zero paper/ edits.

Safety:
  - Runs strictly on dreamer Linux; HumanEval model code executes ONLY inside /usr/bin/bwrap
    (--unshare-net, temp dir, 5 s timeout, 1 GiB RLIMIT_AS, 8 MiB RLIMIT_FSIZE, blocked imports).
  - Hard-requires /usr/bin/bwrap (never falls back to un-namespaced execution).
  - TF32 disabled, fp32 readout softcap=30.0, single GPU model (< 128 MB residual VRAM post-unload).
"""
from __future__ import annotations

import argparse
import concurrent.futures
import copy
from decimal import Decimal, InvalidOperation
import gc
import hashlib
import json
import math
import os
import platform
import re
import sys
import time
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
import run_exploratory_gemma4_e2b_it_chat50_fp32_cuda as c50_mod  # noqa: E402
import run_exploratory_gemma4_e2b_it_g1_find_cuda as g1_mod  # noqa: E402
import run_exploratory_gemma4_e2b_it_g2_step2_train_cuda as old_s2  # noqa: E402
import run_exploratory_gemma4_e2b_it_g3_coding_cuda as g3_mod  # noqa: E402
import run_exploratory_gemma4_e2b_it_shead_d0_curvature_cuda as sd0_mod  # noqa: E402
import run_exploratory_gemma4_e2b_it_testb_replay_fisher_cuda as tb_mod  # noqa: E402
import run_exploratory_gemma4_e2b_it_testd_d0_curvature_cuda as d0_mod  # noqa: E402
import run_exploratory_gemma4_e2b_repair_pilot_cuda as gp_mod  # noqa: E402

# ---------------------------------------------------------------------------
# Pinned constants, revisions, token IDs, deltas & verified upstream hashes
# ---------------------------------------------------------------------------
REV_E2B_IT = g1_mod.REV_E2B_IT
EXPECTED_REV_E2B_IT = "4adf15748de9e1a0097b6274cee9c15836c41c37"

REV_HUMANEVAL = "7dce6050a7d6d172f3cc5c32aa97f52fa1a2e544"
EXPECTED_HE_SHA = "2f2871a15fbc95b6c683043359f4ed8e144c5a1c4f24f25f66bc51f598dfcfb6"
HE_TOTAL_ROWS = 164

REV_GSM8K = "740312add88f781978c0658806c59bc2815b9866"
EXPECTED_GSM8K_SHA = "ee7b8da9e381df27b9e3f7758a159ab2bdaa4dbaa910546cbbc47e0cb44e4f59"
GSM8K_TOTAL_ROWS = 1319
GSM8K_SUB_N = 200
GSM8K_SEED = 20262860

BOOT_SEED = 20262861
N_BOOT = 10_000

MAX_NEW_OWN = 2048
MAX_NEW_ANS = 1024
CALIB_N = 10
CALIB_MAX_PARSE_FAIL = 1

GEN_BATCH_OWN = 32
GEN_BATCH_ANS = 16
KL_SUBBATCH_SEQS = 32
KL_TOK_CHUNK = 32

START_LAYER = 15
HIDDEN_SIZE = 1536
EXPECTED_SOFTCAP = 30.0
SEEDS_3: tuple[int, int, int] = (101, 102, 103)
EDITED_ARMS: tuple[str, str] = ("UNION6_BROAD", "M2_SPEC4")
TOUCHED_LAYERS: tuple[int, ...] = (15, 18, 20, 24, 27, 29)
BWRAP_BIN = "/usr/bin/bwrap"

# Native Gemma-4-E2B-it thinking token IDs (verified from chat_template.jinja & tokenizer)
PAD_ID = 0
EOS_ID = 1
BOS_ID = 2
TOOL_RESPONSE_ID = 50  # NOT an EOS token
THINK_FLAG_ID = 98     # <|think|>
CHANNEL_START_ID = 100 # <|channel>
CHANNEL_END_ID = 101   # <channel|>
TURN_START_ID = 105    # <|turn>
END_OF_TURN_ID = 106   # <turn|>
NEWLINE_ID = 107       # \n
THOUGHT_WORD_ID = 45518  # "thought"
SYSTEM_WORD_ID = 9731    # "system"
MODEL_WORD_ID = 4368     # "model"
STOP_IDS: tuple[int, int] = (EOS_ID, END_OF_TURN_ID)
STOP_ID_SET: frozenset[int] = frozenset(STOP_IDS)
EXPECTED_THOUGHT_OPEN_IDS: tuple[int, int, int] = (CHANNEL_START_ID, THOUGHT_WORD_ID, NEWLINE_ID)
EXPECTED_THINK_SYS_PREFIX: tuple[int, ...] = (
    BOS_ID, TURN_START_ID, SYSTEM_WORD_ID, NEWLINE_ID,
    THINK_FLAG_ID, NEWLINE_ID, END_OF_TURN_ID, NEWLINE_ID,
)
EXPECTED_MODEL_SUFFIX: tuple[int, ...] = (TURN_START_ID, MODEL_WORD_ID, NEWLINE_ID)

EXPECTED_G3_SCRIPT_SHA = "5a1bc4a2431f6bad2cda47361bc00a8abef0b26e28fc2d663f867d691faa5522"
EXPECTED_C50_SCRIPT_SHA = "7d15b035ba51dd24f6183bc7dcdd428ed5b25f2da7fdfacbcb2bd5fea838ec46"
EXPECTED_U6B_REPORT_SHA = "0ad7ba2824814cd2f7ead46f66c2fa03ebb67687527959117f06d00b95527fba"
EXPECTED_M2_REPORT_SHA = "98b83dab5eb424dea8ca255385386278fa9159dc28b79e22b2cd6dd8c09901f0"

ARM_SPECS: dict[str, dict[str, Any]] = {
    "UNION6_BROAD": {
        "heads": ((15, 1), (24, 3), (24, 7), (27, 7), (29, 1), (29, 5)),
        "head_dims": {(15, 1): 256, (24, 3): 512, (24, 7): 512, (27, 7): 256, (29, 1): 512, (29, 5): 512},
        "expected_numel": 3_932_160,
        "subdir": "gemma4_e2b_it_union6_broad",
        "prefix": "UNION6_BROAD",
        "delta_shas": {
            101: "ed64a240656e27cbe6263c73d8105cad037a202b476a9323f29c586f461084dd",
            102: "5f18ca2da55b63255b03e5d78ebb117b21e2cfbe0be290ac887bc48fa63d3d3a",
            103: "9ff79b161f6ac43277146bdc9bb41447ce85193cc30678c164496cd4a1776edc",
        },
        # Verified 89851fa IEEE fp32 chat50 KL (mean_kl_first32_full_vocab) from b458bca
        "chat50_fp32_kl_seeds": {
            101: 4.77864382e-05,
            102: 4.24705746e-05,
            103: 4.15390507e-05,
        },
        "chat50_fp32_kl_mean": 4.39320212e-05,
        "chat50_fp32ref32_kl_seeds": {
            101: 4.69496783e-05,
            102: 4.26225583e-05,
            103: 4.08128102e-05,
        },
        "chat50_fp32ref32_kl_mean": 4.34616823e-05,
    },
    "M2_SPEC4": {
        "heads": ((18, 7), (20, 3), (24, 3), (24, 7)),
        "head_dims": {(18, 7): 256, (20, 3): 256, (24, 3): 512, (24, 7): 512},
        "expected_numel": 2_359_296,
        "subdir": "gemma4_e2b_it_item_m2_spec4",
        "prefix": "M2_SPEC4",
        "delta_shas": {
            101: "1555dab68115fc97c6dc87f378274e237e47f6fc57b1157777757135f274161e",
            102: "939a70b0dd5e629634b47b291db538d11a694c6f886215148d55248fd76e0dd5",
            103: "1dbaa94f69ff2f78d05bb5e65d5ace7e37291ec85de00d9e31b96d302bf93200",
        },
        # Verified 89851fa IEEE fp32 chat50 KL (mean_kl_first32_full_vocab) from 8754f5a
        "chat50_fp32_kl_seeds": {
            101: 2.98602650e-05,
            102: 2.55393521e-05,
            103: 2.68152828e-05,
        },
        "chat50_fp32_kl_mean": 2.74049666e-05,
        "chat50_fp32ref32_kl_seeds": {
            101: 3.00918879e-05,
            102: 2.62903471e-05,
            103: 2.76446251e-05,
        },
        "chat50_fp32ref32_kl_mean": 2.80089534e-05,
    },
}

FORBIDDEN_EXACT_KEYS: frozenset[str] = frozenset({"o", "do", "o_proj", "o_heads", "k", "v", "dk", "dv"})
FORBIDDEN_SUBSTR_KEYS: tuple[str, ...] = (
    "o_proj", "k_proj", "v_proj", "mlp", "gate_proj", "up_proj", "down_proj", "norm", "embed", "lm_head",
)

# Prompt templates (hashed before scoring; HumanEval reuses G3's exact template verbatim)
TMPL_HUMANEVAL = g3_mod.TMPL_HUMANEVAL
TMPL_GSM8K = (
    "Solve the following math word problem. Give the final numeric answer clearly at the end of your response.\n\n"
    "{question}"
)

WORDING_LOCK_ITEM_T = (
    "Item T is exploratory with thinking enabled. "
    "A THINKING_LIFT on HumanEval is never cited as a coding improvement."
)
TIME_LABEL_CORRECTION_NOTE = (
    'The note labelled "13:20 PT" (Item T) was written at ~12:55 PT; its time label ran ahead of '
    "the clock. Its content stands unchanged (per AUTHOR'S NOTE 2026-12-08 13:06 PT)."
)
BLIND_REFEREE_VERBATIM: dict[str, str] = {
    "T-P1": "T-P1: THINKING_SAFE for both arms. Scores N/A if THINKING_SAFE reads \"not decidable\".",
    "T-P2": "T-P2 (low confidence): no THINKING_LIFT for either arm.",
    "T-P3": "T-P3 (low confidence): THINKING_KL_BLIND_SPOT triggers for at least one arm.",
}

# Thresholds (evaluated strictly on unrounded floats)
CAP_BOUND_GT = 0.20
DAMAGE_DROP_GE = 0.03
LIFT_GAIN_GE = 0.03
KL_BLIND_SPOT_MULT_GE = 5.0


def default_v4_dir() -> Path:
    return SCRIPT_DIR.parent / "v4_reasoning_unlock"


def default_report_path() -> Path:
    return default_v4_dir() / "exploratory_gemma4_e2b_it_item_t_thinking_gate_report.json"


def gsm8k_parquet_path() -> Path:
    return Path.home() / "systemone/saved_livesync_ckpts/gsm8k_pinned/main/test-00000-of-00001.parquet"


def humaneval_parquet_path() -> Path:
    return g3_mod.dataset_paths()["humaneval"]


def sha256_str(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def sha256_id_seqs(seqs: list[list[int]]) -> str:
    h = hashlib.sha256()
    for seq in seqs:
        h.update(f"{len(seq)}:".encode("ascii"))
        h.update(np.asarray(seq, dtype=np.int32).tobytes())
        h.update(b";")
    return h.hexdigest()


# ---------------------------------------------------------------------------
# Strict Q-row-only delta loading & weight snapshot / verification
# ---------------------------------------------------------------------------
def load_delta_q_only(arm: str, seed: int, ck_root: Path) -> tuple[dict[tuple[int, int], Any], dict[str, Any]]:
    import torch

    spec = ARM_SPECS[arm]
    p = ck_root / spec["subdir"] / f"delta_{spec['prefix']}_s{seed}.pt"
    assert p.is_file(), f"Missing delta file: {p.name}"
    got_sha = old_s2.sha256_file(p)
    exp_sha = spec["delta_shas"][seed]
    assert got_sha == exp_sha, f"SHA mismatch on {p.name}: {got_sha} != {exp_sha}"

    ck = torch.load(p, map_location="cpu", weights_only=True)
    assert isinstance(ck, dict), f"Expected dict in {p.name}, got {type(ck)}"
    for k in ck.keys():
        kl = str(k).lower()
        assert kl not in FORBIDDEN_EXACT_KEYS, f"Forbidden top key {k!r} in {p.name}"
        assert not any(sub in kl for sub in FORBIDDEN_SUBSTR_KEYS), f"Forbidden key substring {k!r} in {p.name}"
    assert "dq" in ck and isinstance(ck["dq"], dict), f"Missing dq dict in {p.name}"

    exp_heads: tuple[tuple[int, int], ...] = spec["heads"]
    exp_keys = {f"{li}:{hi}" for li, hi in exp_heads}
    got_keys = set(str(k) for k in ck["dq"].keys())
    assert got_keys == exp_keys, f"dq keys mismatch on {p.name}: {sorted(got_keys)} != {sorted(exp_keys)}"

    dq_out: dict[tuple[int, int], Any] = {}
    total_numel = 0
    sq_sum = 0.0
    per_head_l2: dict[str, float] = {}
    for li, hi in exp_heads:
        t = ck["dq"][f"{li}:{hi}"].detach().cpu().to(torch.float32).contiguous().clone()
        exp_hd = int(spec["head_dims"][(li, hi)])
        assert tuple(t.shape) == (exp_hd, HIDDEN_SIZE), f"Shape mismatch {p.name} {li}:{hi}: {tuple(t.shape)}"
        assert bool(torch.isfinite(t).all().item()), f"Non-finite delta in {p.name} {li}:{hi}"
        dq_out[(li, hi)] = t
        total_numel += int(t.numel())
        nrm = float(t.double().norm().item())
        sq_sum += nrm * nrm
        per_head_l2[f"L{li}H{hi}"] = round(nrm, 6)

    assert total_numel == int(spec["expected_numel"]), (p.name, total_numel, spec["expected_numel"])
    fro = math.sqrt(sq_sum)
    assert math.isfinite(fro) and fro > 0.0, (p.name, fro)
    audit = {
        "arm": arm,
        "seed": seed,
        "basename": p.name,
        "sha256": got_sha,
        "top_keys": sorted(str(k) for k in ck.keys()),
        "dq_keys": sorted(got_keys),
        "n_forbidden_keys": 0,
        "total_numel": total_numel,
        "fro_l2": round(fro, 6),
        "per_head_l2": per_head_l2,
    }
    return dq_out, audit


def apply_and_verify_bf16_delta(
    lm: Any,
    orig_snap: dict[str, Any],
    dq: dict[tuple[int, int], Any],
    scale: float = 1.0,
) -> None:
    """Restore bf16 q_proj weights, add scale * dq on targeted heads (matching old_s2), verify untargeted exact."""
    import torch

    old_s2.restore_q_weights_any_hd(lm, orig_snap)
    active = set(dq.keys()) if scale != 0.0 else set()
    with torch.no_grad():
        for (li, hi), d_cpu in sorted(dq.items()):
            assert li in orig_snap["q"], f"Layer {li} missing from orig_snap"
            sa = lm.layers[li].self_attn
            hd = int(sa.head_dim)
            assert tuple(d_cpu.shape) == (hd, int(sa.q_proj.in_features))
            r0, r1 = hi * hd, (hi + 1) * hd
            w = sa.q_proj.weight
            w_new = (orig_snap["q"][li][r0:r1].float() + float(scale) * d_cpu.float()).to(dtype=w.dtype, device=w.device)
            w[r0:r1].copy_(w_new)
        # Verify every untargeted Q head row and every o_proj & donor k_proj untouched
        for li, orig_q in orig_snap["q"].items():
            sa = lm.layers[li].self_attn
            hd = int(sa.head_dim)
            cur_q = sa.q_proj.weight.detach().cpu()
            n_heads = int(cur_q.shape[0]) // hd
            assert n_heads * hd == int(cur_q.shape[0])
            for hi in range(n_heads):
                if (li, hi) not in active:
                    r0, r1 = hi * hd, (hi + 1) * hd
                    assert bool(torch.equal(cur_q[r0:r1], orig_q[r0:r1])), f"Untargeted Q head mutated: L{li}H{hi}"
        for li, orig_o in orig_snap["o"].items():
            cur_o = lm.layers[li].self_attn.o_proj.weight.detach().cpu()
            assert bool(torch.equal(cur_o, orig_o)), f"o_proj mutated at L{li}"
        for li, orig_k in orig_snap["k"].items():
            cur_k = lm.layers[li].self_attn.k_proj.weight.detach().cpu()
            assert bool(torch.equal(cur_k, orig_k)), f"k_proj mutated at L{li}"


def verify_upstream_chat50_reports(v4_dir: Path) -> dict[str, Any]:
    u6_p = v4_dir / "exploratory_gemma4_e2b_it_union6_broad_report.json"
    m2_p = v4_dir / "exploratory_gemma4_e2b_it_item_m2_spec4_report.json"
    assert old_s2.sha256_file(u6_p) == EXPECTED_U6B_REPORT_SHA, "UNION6_BROAD report SHA mismatch"
    assert old_s2.sha256_file(m2_p) == EXPECTED_M2_REPORT_SHA, "M2_SPEC4 report SHA mismatch"

    u6 = json.loads(u6_p.read_text(encoding="utf-8"))["chat50_fp32_l15_tail_primary"]
    for i, s in enumerate(SEEDS_3):
        got = float(u6["step_500_kl_seeds"][i])
        exp = ARM_SPECS["UNION6_BROAD"]["chat50_fp32_kl_seeds"][s]
        assert abs(got - exp) <= 1e-13, ("U6B kl", s, got, exp)
        got_r = float(u6["step_500_kl_fp32ref_seeds"][i])
        exp_r = ARM_SPECS["UNION6_BROAD"]["chat50_fp32ref32_kl_seeds"][s]
        assert abs(got_r - exp_r) <= 1e-13, ("U6B ref kl", s, got_r, exp_r)
    assert abs(float(u6["step_500_mean_kl_first32_full_vocab"]) - ARM_SPECS["UNION6_BROAD"]["chat50_fp32_kl_mean"]) <= 1e-13
    assert abs(float(u6["step_500_mean_kl_fp32ref_full_vocab"]) - ARM_SPECS["UNION6_BROAD"]["chat50_fp32ref32_kl_mean"]) <= 1e-13

    m2 = json.loads(m2_p.read_text(encoding="utf-8"))["chat50_fp32_primary"]
    for s in SEEDS_3:
        ps = m2["per_seed_step500"][f"s{s}"]
        got = float(ps["mean_kl_first32_full_vocab"])
        exp = ARM_SPECS["M2_SPEC4"]["chat50_fp32_kl_seeds"][s]
        assert abs(got - exp) <= 1e-13, ("M2 kl", s, got, exp)
        got_r = float(ps["mean_kl_first32_fp32ref_full_vocab"])
        exp_r = ARM_SPECS["M2_SPEC4"]["chat50_fp32ref32_kl_seeds"][s]
        assert abs(got_r - exp_r) <= 1e-13, ("M2 ref kl", s, got_r, exp_r)
    assert abs(float(m2["summary_3seed"]["mean_kl_first32_full_vocab_mean"]) - ARM_SPECS["M2_SPEC4"]["chat50_fp32_kl_mean"]) <= 1e-13
    assert abs(float(m2["summary_3seed"]["mean_kl_first32_fp32ref_mean"]) - ARM_SPECS["M2_SPEC4"]["chat50_fp32ref32_kl_mean"]) <= 1e-13

    return {
        "UNION6_BROAD": {
            "source_report": u6_p.name,
            "source_sha256": EXPECTED_U6B_REPORT_SHA,
            "mean_kl_first32_full_vocab": ARM_SPECS["UNION6_BROAD"]["chat50_fp32_kl_mean"],
            "seeds_kl_first32_full_vocab": {f"s{s}": ARM_SPECS["UNION6_BROAD"]["chat50_fp32_kl_seeds"][s] for s in SEEDS_3},
            "mean_kl_first32_fp32ref": ARM_SPECS["UNION6_BROAD"]["chat50_fp32ref32_kl_mean"],
        },
        "M2_SPEC4": {
            "source_report": m2_p.name,
            "source_sha256": EXPECTED_M2_REPORT_SHA,
            "mean_kl_first32_full_vocab": ARM_SPECS["M2_SPEC4"]["chat50_fp32_kl_mean"],
            "seeds_kl_first32_full_vocab": {f"s{s}": ARM_SPECS["M2_SPEC4"]["chat50_fp32_kl_seeds"][s] for s in SEEDS_3},
            "mean_kl_first32_fp32ref": ARM_SPECS["M2_SPEC4"]["chat50_fp32ref32_kl_mean"],
        },
    }


# ---------------------------------------------------------------------------
# Dataset loading (pinned offline, deterministic GSM8K subsample)
# ---------------------------------------------------------------------------
def parse_gsm8k_gold(answer_field: str) -> Decimal:
    assert "####" in answer_field, "GSM8K answer missing #### delimiter"
    tail = answer_field.split("####")[-1].strip()
    cleaned = tail.replace(",", "").replace("$", "").replace("%", "").strip()
    if cleaned.endswith("."):
        cleaned = cleaned[:-1]
    d = Decimal(cleaned)
    assert d.is_finite(), f"Non-finite GSM8K gold: {cleaned!r}"
    return d


def load_benchmarks() -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[Decimal], dict[str, Any]]:
    import pyarrow.parquet as pq

    he_p = humaneval_parquet_path()
    assert he_p.is_file(), f"Missing HumanEval parquet: {he_p.name}"
    he_sha = old_s2.sha256_file(he_p)
    assert he_sha == EXPECTED_HE_SHA, (he_sha, EXPECTED_HE_SHA)
    assert g3_mod.REV_HUMANEVAL == REV_HUMANEVAL and g3_mod.EXPECTED_HE_SHA == EXPECTED_HE_SHA
    he_rows = pq.read_table(he_p).to_pylist()
    assert len(he_rows) == HE_TOTAL_ROWS, len(he_rows)
    he_task_ids = [str(r["task_id"]) for r in he_rows]
    assert len(set(he_task_ids)) == HE_TOTAL_ROWS

    gsm_p = gsm8k_parquet_path()
    assert gsm_p.is_file(), f"Missing GSM8K parquet: {gsm_p.name}"
    gsm_sha = old_s2.sha256_file(gsm_p)
    assert gsm_sha == EXPECTED_GSM8K_SHA, (gsm_sha, EXPECTED_GSM8K_SHA)
    gsm_all = pq.read_table(gsm_p).to_pylist()
    assert len(gsm_all) == GSM8K_TOTAL_ROWS, len(gsm_all)
    # Verify ALL 1,319 gold answers parse cleanly as finite Decimal
    all_golds = [parse_gsm8k_gold(str(r["answer"])) for r in gsm_all]
    rng = np.random.default_rng(GSM8K_SEED)
    sub_idxs = sorted(int(x) for x in rng.choice(GSM8K_TOTAL_ROWS, size=GSM8K_SUB_N, replace=False))
    assert len(sub_idxs) == GSM8K_SUB_N and len(set(sub_idxs)) == GSM8K_SUB_N
    gsm_rows = [gsm_all[i] for i in sub_idxs]
    gsm_golds = [all_golds[i] for i in sub_idxs]

    he_q_hashes = {sha256_str(str(r["prompt"]).strip()) for r in he_rows}
    gsm_q_hashes = {sha256_str(str(r["question"]).strip()) for r in gsm_rows}
    assert len(he_q_hashes & gsm_q_hashes) == 0

    meta = {
        "humaneval": {
            "revision": REV_HUMANEVAL,
            "basename": he_p.name,
            "sha256": he_sha,
            "n_items": len(he_rows),
            "task_ids_sha256": sha256_str(json.dumps(he_task_ids)),
            "overlap_note": "Standard openai/openai_humaneval test split (164); disjoint from synthetic BROAD_9600, X_struct, and sealed BBH.",
        },
        "gsm8k": {
            "repo_id": "openai/gsm8k",
            "revision": REV_GSM8K,
            "basename": gsm_p.name,
            "sha256": gsm_sha,
            "total_test_rows": GSM8K_TOTAL_ROWS,
            "all_rows_valid_decimal_gold": True,
            "subsample_n": GSM8K_SUB_N,
            "subsample_seed": GSM8K_SEED,
            "subsample_indices": sub_idxs,
            "subsample_indices_sha256": sha256_str(json.dumps(sub_idxs)),
            "overlap_note": "Pinned openai/gsm8k test split only (zero train split fetched); disjoint from synthetic BROAD_9600, X_struct, and sealed BBH.",
        },
        "cross_benchmark_exact_text_overlap": 0,
    }
    return he_rows, gsm_rows, gsm_golds, meta


# ---------------------------------------------------------------------------
# Thinking trace splitter & GSM8K / HumanEval extractors
# ---------------------------------------------------------------------------
_GSM_SIGN_PREFIX = r"(?:(?:[-+]\\?\$|\\?\$[-+]|[-+])|\\?\$)?"
_GSM_LB = r"(?<![A-Za-z0-9.])(?<![A-Za-z0-9]_)"
_GSM_NUM_RE = re.compile(
    rf"{_GSM_LB}{_GSM_SIGN_PREFIX}(?:\d{{1,3}}(?:,\d{{3}})+(?!\d)|\d+)(?:\.\d+)?(?:\\?%)?\.?"
    rf"|"
    rf"{_GSM_LB}{_GSM_SIGN_PREFIX}\.\d+(?:\\?%)?\.?"
)


def extract_gsm8k_last_number(answer_text: str) -> tuple[Decimal | None, str]:
    """Extract last number in answer section: strip commas, $, % (incl. LaTeX \\$, \\%), and a trailing period."""
    if not answer_text or not answer_text.strip():
        return None, "empty"
    norm_txt = answer_text.replace("\u2212", "-")
    matches = _GSM_NUM_RE.findall(norm_txt)
    if not matches:
        return None, "no_number"
    raw = matches[-1]
    s = raw.replace("\\", "").replace(",", "").replace("$", "").replace("%", "").strip()
    if s.endswith("."):
        s = s[:-1]
    if not s or s in ("+", "-", ".", "+.", "-."):
        return None, "invalid_token"
    try:
        val = Decimal(s)
    except InvalidOperation:
        return None, "decimal_error"
    if not val.is_finite():
        return None, "non_finite"
    return val, "ok"


def parse_thinking_trace(raw_gen_ids: list[int], max_new_tokens: int) -> dict[str, Any]:
    """Strip at first stop token (1 or 106), then split into thought & answer at first <channel|> (101)."""
    stop_pos: int | None = None
    stop_id: int | None = None
    for idx, tid in enumerate(raw_gen_ids):
        if tid in STOP_ID_SET:
            stop_pos = idx
            stop_id = int(tid)
            break
    if stop_pos is not None:
        content_ids = [int(t) for t in raw_gen_ids[:stop_pos]]
        ended_with_stop = True
        stop_exact_cap = (stop_pos == max_new_tokens - 1)
    else:
        assert len(raw_gen_ids) == max_new_tokens, f"Early stop without EOS: {len(raw_gen_ids)} < {max_new_tokens}"
        content_ids = [int(t) for t in raw_gen_ids]
        ended_with_stop = False
        stop_exact_cap = False

    starts_with_thought_open = (
        len(content_ids) >= len(EXPECTED_THOUGHT_OPEN_IDS)
        and tuple(content_ids[: len(EXPECTED_THOUGHT_OPEN_IDS)]) == EXPECTED_THOUGHT_OPEN_IDS
    )
    delim_positions = [i for i, t in enumerate(content_ids) if t == CHANNEL_END_ID]
    n_delims = len(delim_positions)
    has_closing_delim = (n_delims >= 1)

    if has_closing_delim:
        c_idx = delim_positions[0]
        thought_ids = content_ids[: c_idx + 1]  # includes closing <channel|> (101)
        answer_ids = content_ids[c_idx + 1 :]   # strictly after closing <channel|> (101)
        inner_start = len(EXPECTED_THOUGHT_OPEN_IDS) if starts_with_thought_open else 0
        thought_inner_len = max(0, c_idx - inner_start)
        truncated = False
        no_delim_hit_cap = False
        no_delim_early_eos = False
        clean_termination = ended_with_stop
        answer_hit_cap = not ended_with_stop
    else:
        c_idx = -1
        thought_ids = content_ids
        answer_ids = []
        inner_start = len(EXPECTED_THOUGHT_OPEN_IDS) if starts_with_thought_open else 0
        thought_inner_len = max(0, len(content_ids) - inner_start)
        truncated = True
        no_delim_hit_cap = not ended_with_stop
        no_delim_early_eos = ended_with_stop
        clean_termination = False
        answer_hit_cap = False

    return {
        "content_ids": content_ids,
        "thought_ids": thought_ids,
        "answer_ids": answer_ids,
        "c_idx": c_idx,
        "stop_id": stop_id,
        "ended_with_stop": ended_with_stop,
        "stop_exact_cap": stop_exact_cap,
        "starts_with_thought_open": starts_with_thought_open,
        "n_closing_delims": n_delims,
        "has_closing_delim": has_closing_delim,
        "truncated": truncated,
        "no_delim_hit_cap": no_delim_hit_cap,
        "no_delim_early_eos": no_delim_early_eos,
        "clean_termination": clean_termination,
        "answer_hit_cap": answer_hit_cap,
        "total_len": len(content_ids),
        "thought_len": len(thought_ids),
        "thought_inner_len": thought_inner_len,
        "answer_len": len(answer_ids),
    }


def strip_answer_only_ids(raw_gen_ids: list[int], max_new_tokens: int) -> dict[str, Any]:
    """Strip an answer-only companion generation (after untouched's closing <channel|>) at first stop token."""
    stop_pos: int | None = None
    for idx, tid in enumerate(raw_gen_ids):
        if tid in STOP_ID_SET:
            stop_pos = idx
            break
    if stop_pos is not None:
        ans_ids = [int(t) for t in raw_gen_ids[:stop_pos]]
        ended_with_stop = True
    else:
        assert len(raw_gen_ids) == max_new_tokens, f"Answer early stop without EOS: {len(raw_gen_ids)} < {max_new_tokens}"
        ans_ids = [int(t) for t in raw_gen_ids]
        ended_with_stop = False
    return {
        "answer_ids": ans_ids,
        "answer_len": len(ans_ids),
        "ended_with_stop": ended_with_stop,
        "answer_hit_cap": not ended_with_stop,
        "reopened_channel": (CHANNEL_START_ID in ans_ids) or (CHANNEL_END_ID in ans_ids),
    }


def score_humaneval_items(
    he_rows: list[dict[str, Any]],
    has_delim: list[bool],
    answer_hit_cap: list[bool],
    answer_texts: list[str],
    workers: int = g3_mod.SANDBOX_WORKERS,
) -> dict[str, Any]:
    """Execute HumanEval answer code strictly inside dreamer's Linux bwrap sandbox (reusing G3 5a1bc4a2)."""
    assert platform.system() == "Linux", "HARD_BLOCK: HumanEval sandbox runs ONLY on dreamer Linux!"
    assert Path(BWRAP_BIN).is_file(), f"HARD_BLOCK: {BWRAP_BIN} required for isolated --unshare-net sandbox!"
    n = len(he_rows)
    assert len(has_delim) == n and len(answer_hit_cap) == n and len(answer_texts) == n

    ok_arr = np.zeros(n, dtype=np.int8)
    trunc_arr = np.zeros(n, dtype=np.int8)
    pf_arr = np.zeros(n, dtype=np.int8)
    wrong_arr = np.zeros(n, dtype=np.int8)
    src_cnt: dict[str, int] = {}
    fc_cnt: dict[str, int] = {}

    empty_cnt = 0
    raw_syntax_pf_cnt = 0
    raw_syntax_cap_cnt = 0
    fence_syntax_cnt = 0
    unclosed_fence_cnt = 0
    unclosed_fence_syntax_cnt = 0

    exec_items: list[tuple[int, str, str, str]] = []
    for i in range(n):
        if not has_delim[i]:
            trunc_arr[i] = 1
            fc_cnt["thought_truncated"] = fc_cnt.get("thought_truncated", 0) + 1
            src_cnt["thought_truncated"] = src_cnt.get("thought_truncated", 0) + 1
            continue
        if not answer_texts[i].strip():
            empty_cnt += 1
            pf_arr[i] = 1
            src_cnt["empty"] = src_cnt.get("empty", 0) + 1
            fc_cnt["format_empty"] = fc_cnt.get("format_empty", 0) + 1
            continue
        code, src = g3_mod.assemble_humaneval_code(he_rows[i]["prompt"], he_rows[i]["entry_point"], answer_texts[i])
        src_cnt[src] = src_cnt.get(src, 0) + 1
        if src.startswith("fence_unclosed"):
            unclosed_fence_cnt += 1
        if src == "empty" or not code.strip():
            empty_cnt += 1
            pf_arr[i] = 1
            fc_cnt["format_empty"] = fc_cnt.get("format_empty", 0) + 1
            continue
        test_code = he_rows[i]["test"] + f"\ncheck({he_rows[i]['entry_point']})\n"
        exec_items.append((i, code, test_code, src))

    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        futs = [(i, src, ex.submit(g3_mod.run_sandbox_python, code, test_code, g3_mod.SANDBOX_TIMEOUT_SEC))
                for i, code, test_code, src in exec_items]
        for i, src, fut in futs:
            ok, fc = fut.result()
            fc_cnt[fc] = fc_cnt.get(fc, 0) + 1
            if ok:
                ok_arr[i] = 1
            else:
                if fc == "format_empty":
                    empty_cnt += 1
                    pf_arr[i] = 1
                elif src in ("raw", "raw_body") and fc == "syntax" and not answer_hit_cap[i]:
                    raw_syntax_pf_cnt += 1
                    pf_arr[i] = 1
                else:
                    if fc == "syntax":
                        if src.startswith("fence_unclosed"):
                            unclosed_fence_syntax_cnt += 1
                        elif src in ("raw", "raw_body"):
                            raw_syntax_cap_cnt += 1
                        else:
                            fence_syntax_cnt += 1
                    wrong_arr[i] = 1

    assert int((ok_arr + trunc_arr + pf_arr + wrong_arr == 1).sum()) == n
    assert empty_cnt + raw_syntax_pf_cnt == int(pf_arr.sum())
    return {
        "ok": ok_arr,
        "truncated": trunc_arr,
        "parse_fail": pf_arr,
        "wrong": wrong_arr,
        "n_ok": int(ok_arr.sum()),
        "n_truncated": int(trunc_arr.sum()),
        "n_parse_fail": int(pf_arr.sum()),
        "n_wrong": int(wrong_arr.sum()),
        "source_counts": dict(sorted(src_cnt.items())),
        "failure_counts": dict(sorted(fc_cnt.items())),
        "detail_counts": {
            "empty_answer": empty_cnt,
            "raw_syntax_parse_fail": raw_syntax_pf_cnt,
            "raw_syntax_answer_hit_cap": raw_syntax_cap_cnt,
            "fence_syntax": fence_syntax_cnt,
            "unclosed_fence": unclosed_fence_cnt,
            "unclosed_fence_syntax": unclosed_fence_syntax_cnt,
            "answer_hit_cap_among_closed": int(sum(1 for h, a in zip(has_delim, answer_hit_cap) if h and a)),
            "parse_fail_with_answer_hit_cap": int(sum(1 for pf, a in zip(pf_arr, answer_hit_cap) if pf == 1 and a)),
        },
    }


def score_gsm8k_items(
    golds: list[Decimal],
    has_delim: list[bool],
    answer_hit_cap: list[bool],
    answer_texts: list[str],
) -> dict[str, Any]:
    n = len(golds)
    assert len(has_delim) == n and len(answer_hit_cap) == n and len(answer_texts) == n

    ok_arr = np.zeros(n, dtype=np.int8)
    trunc_arr = np.zeros(n, dtype=np.int8)
    pf_arr = np.zeros(n, dtype=np.int8)
    wrong_arr = np.zeros(n, dtype=np.int8)
    status_cnt: dict[str, int] = {}

    for i in range(n):
        if not has_delim[i]:
            trunc_arr[i] = 1
            status_cnt["thought_truncated"] = status_cnt.get("thought_truncated", 0) + 1
            continue
        pred, st = extract_gsm8k_last_number(answer_texts[i])
        if pred is None:
            pf_arr[i] = 1
            status_cnt[f"parse_{st}"] = status_cnt.get(f"parse_{st}", 0) + 1
        elif pred == golds[i]:
            ok_arr[i] = 1
            status_cnt["ok"] = status_cnt.get("ok", 0) + 1
        else:
            wrong_arr[i] = 1
            status_cnt["wrong_value"] = status_cnt.get("wrong_value", 0) + 1

    assert int((ok_arr + trunc_arr + pf_arr + wrong_arr == 1).sum()) == n
    return {
        "ok": ok_arr,
        "truncated": trunc_arr,
        "parse_fail": pf_arr,
        "wrong": wrong_arr,
        "n_ok": int(ok_arr.sum()),
        "n_truncated": int(trunc_arr.sum()),
        "n_parse_fail": int(pf_arr.sum()),
        "n_wrong": int(wrong_arr.sum()),
        "status_counts": dict(sorted(status_cnt.items())),
        "detail_counts": {
            "answer_hit_cap_among_closed": int(sum(1 for h, a in zip(has_delim, answer_hit_cap) if h and a)),
            "parse_fail_with_answer_hit_cap": int(sum(1 for pf, a in zip(pf_arr, answer_hit_cap) if pf == 1 and a)),
        },
    }


# ---------------------------------------------------------------------------
# Stats, length summaries, labels, & blind referee scorecard
# ---------------------------------------------------------------------------
def length_stats(arr: list[int] | np.ndarray) -> dict[str, Any]:
    if len(arr) == 0:
        return {"n": 0, "mean": None, "median": None, "p95": None, "min": None, "max": None}
    a = np.asarray(arr, dtype=np.float64)
    return {
        "n": int(a.size),
        "mean": round(float(np.mean(a)), 2),
        "median": round(float(np.median(a)), 2),
        "p95": round(float(np.percentile(a, 95)), 2),
        "min": int(np.min(a)),
        "max": int(np.max(a)),
    }


def make_child_rng(tag: str, base_seed: int = BOOT_SEED) -> np.random.Generator:
    digest = hashlib.sha256(f"{base_seed}:{tag}".encode("utf-8")).digest()
    seed_int = int.from_bytes(digest[:8], "little")
    return np.random.default_rng(seed_int)


def paired_item_stats(
    base_vec: np.ndarray,
    seed_vecs: dict[int, np.ndarray],
    rng_tag: str,
    n_boot: int = N_BOOT,
    include_mcnemar: bool = True,
) -> dict[str, Any]:
    """3-seed item-paired bootstrap (10k reps) on unrounded values + per-seed exact McNemar."""
    b = np.asarray(base_vec, dtype=np.float64)
    n = int(b.size)
    assert n > 0
    seeds_sorted = sorted(seed_vecs.keys())
    rng = make_child_rng(rng_tag)

    per_seed: dict[str, Any] = {}
    for s in seeds_sorted:
        e = np.asarray(seed_vecs[s], dtype=np.float64)
        assert e.shape == (n,)
        dv = e - b
        obs = float(dv.mean())
        idx = rng.integers(0, n, size=(n_boot, n))
        bm = dv[idx].mean(axis=1)
        lo, hi = float(np.percentile(bm, 2.5)), float(np.percentile(bm, 97.5))
        entry: dict[str, Any] = {
            "base_rate": round(float(b.mean()), 6),
            "edit_rate": round(float(e.mean()), 6),
            "diff": round(obs, 6),
            "diff_unrounded": obs,
            "ci95_lo": round(lo, 6),
            "ci95_hi": round(hi, 6),
            "ci95_lo_unrounded": lo,
            "ci95_hi_unrounded": hi,
            "excludes_zero": bool(lo > 0.0 or hi < 0.0),
        }
        if include_mcnemar:
            br = int(((b == 1) & (e == 1)).sum())
            fx = int(((b == 0) & (e == 1)).sum())
            bk = int(((b == 1) & (e == 0)).sum())
            bw = int(((b == 0) & (e == 0)).sum())
            assert br + fx + bk + bw == n
            nd = fx + bk
            p_mc = float(binomtest(min(fx, bk), nd, 0.5).pvalue) if nd > 0 else 1.0
            entry.update({
                "both_1": br, "fixed_plus": fx, "broken_minus": bk, "both_0": bw,
                "mcnemar_exact_p": round(p_mc, 6),
                "mde": g3_mod.exact_mcnemar_mde(nd, n),
            })
        per_seed[f"s{s}"] = entry

    seed_arrs = [np.asarray(seed_vecs[s], dtype=np.float64) for s in seeds_sorted]
    mean_e = np.mean(seed_arrs, axis=0)
    d_avg = mean_e - b
    if include_mcnemar:
        b_i = np.asarray(base_vec, dtype=np.int64)
        net_sum = sum(int((np.asarray(seed_vecs[s], dtype=np.int64) - b_i).sum()) for s in seeds_sorted)
        obs_avg = net_sum / float(len(seeds_sorted) * n)
    else:
        obs_avg = float(d_avg.mean())
    if len(seeds_sorted) == 1:
        ps0 = per_seed[f"s{seeds_sorted[0]}"]
        lo_a, hi_a = float(ps0["ci95_lo_unrounded"]), float(ps0["ci95_hi_unrounded"])
    else:
        idx = rng.integers(0, n, size=(n_boot, n))
        bm = d_avg[idx].mean(axis=1)
        lo_a, hi_a = float(np.percentile(bm, 2.5)), float(np.percentile(bm, 97.5))
    se_avg = float(d_avg.std(ddof=1) / math.sqrt(n)) if n > 1 else 0.0

    out: dict[str, Any] = {
        "n_items": n,
        "n_boot": n_boot,
        "seeds": seeds_sorted,
        "base_rate": round(float(b.mean()), 6),
        "base_rate_unrounded": float(b.mean()),
        "edit_rate_mean": round(float(mean_e.mean()), 6),
        "edit_rate_mean_unrounded": float(mean_e.mean()),
        "diff_mean": round(obs_avg, 6),
        "diff_mean_unrounded": obs_avg,
        "ci95_lo": round(lo_a, 6),
        "ci95_hi": round(hi_a, 6),
        "ci95_lo_unrounded": lo_a,
        "ci95_hi_unrounded": hi_a,
        "excludes_zero": bool(lo_a > 0.0 or hi_a < 0.0),
        "se_paired_avg": round(se_avg, 6),
        "per_seed": per_seed,
    }
    if include_mcnemar:
        out["pooled_counts_across_seeds"] = {
            "both_1": sum(per_seed[f"s{s}"]["both_1"] for s in seeds_sorted),
            "fixed_plus": sum(per_seed[f"s{s}"]["fixed_plus"] for s in seeds_sorted),
            "broken_minus": sum(per_seed[f"s{s}"]["broken_minus"] for s in seeds_sorted),
            "both_0": sum(per_seed[f"s{s}"]["both_0"] for s in seeds_sorted),
        }
    return out


def trunc_split_summary(
    unt_ok: np.ndarray,
    unt_trunc: np.ndarray,
    seed_oks: dict[int, np.ndarray],
    seed_truncs: dict[int, np.ndarray],
) -> dict[str, Any]:
    """Report accuracy split by truncated vs non-truncated items (untouched partition + per-seed non-trunc)."""
    u_nt = (unt_trunc == 0)
    u_tr = (unt_trunc == 1)
    n_nt = int(u_nt.sum())
    n_tr = int(u_tr.sum())
    per_seed: dict[str, Any] = {}
    for s in sorted(seed_oks.keys()):
        eo = seed_oks[s]
        et = seed_truncs[s]
        both_nt = u_nt & (et == 0)
        e_nt = (et == 0)
        per_seed[f"s{s}"] = {
            "on_unt_nontrunc_edit_acc": round(float(eo[u_nt].mean()), 6) if n_nt > 0 else None,
            "on_unt_trunc_edit_acc": round(float(eo[u_tr].mean()), 6) if n_tr > 0 else None,
            "on_unt_trunc_edit_closed_n": int(((et == 0) & u_tr).sum()),
            "on_edit_nontrunc_n": int(e_nt.sum()),
            "on_edit_nontrunc_acc": round(float(eo[e_nt].mean()), 6) if int(e_nt.sum()) > 0 else None,
            "on_both_nontrunc_n": int(both_nt.sum()),
            "on_both_nontrunc_unt_acc": round(float(unt_ok[both_nt].mean()), 6) if int(both_nt.sum()) > 0 else None,
            "on_both_nontrunc_edit_acc": round(float(eo[both_nt].mean()), 6) if int(both_nt.sum()) > 0 else None,
        }
    return {
        "n_unt_nontrunc": n_nt,
        "unt_acc_on_nontrunc": round(float(unt_ok[u_nt].mean()), 6) if n_nt > 0 else None,
        "edit_acc_mean_on_unt_nontrunc": (
            round(float(np.mean([seed_oks[s][u_nt].mean() for s in sorted(seed_oks)])), 6) if n_nt > 0 else None
        ),
        "n_unt_trunc": n_tr,
        "unt_acc_on_trunc": round(float(unt_ok[u_tr].mean()), 6) if n_tr > 0 else None,
        "edit_acc_mean_on_unt_trunc": (
            round(float(np.mean([seed_oks[s][u_tr].mean() for s in sorted(seed_oks)])), 6) if n_tr > 0 else None
        ),
        "per_seed": per_seed,
    }


def classify_arm_and_score_referee(
    bench_meta: dict[str, dict[str, Any]],
    arm_bench_stats: dict[str, dict[str, dict[str, Any]]],
    arm_kl_summary: dict[str, dict[str, Any]],
) -> tuple[dict[str, bool], dict[str, dict[str, Any]], dict[str, Any]]:
    """Exact Item T (13:20/~12:55 PT) per-benchmark CAP_BOUND, per-arm labels, and T-P1..T-P3 scorecard."""
    benches = ("humaneval", "gsm8k")
    cap_bound: dict[str, bool] = {}
    invalid: dict[str, bool] = {}
    for b in benches:
        invalid[b] = (bench_meta[b]["status"] == "INVALID_T")
        if invalid[b]:
            cap_bound[b] = False
        else:
            tr = float(bench_meta[b]["untouched_trunc_rate_unrounded"])
            cap_bound[b] = bool(tr > CAP_BOUND_GT)

    valid_benches = [b for b in benches if not invalid[b]]
    decidable_benches = [b for b in benches if (not invalid[b]) and (not cap_bound[b])]

    arm_labels: dict[str, dict[str, Any]] = {}
    for arm in EDITED_ARMS:
        dmg_by_b: dict[str, bool] = {}
        dmg_acc_by_b: dict[str, bool] = {}
        dmg_term_by_b: dict[str, bool] = {}
        lift_by_b: dict[str, bool] = {}
        kl_ratio_by_b: dict[str, float | None] = {}
        for b in valid_benches:
            st_acc = arm_bench_stats[arm][b]["part_a_acc"]
            st_term = arm_bench_stats[arm][b]["part_b_clean_term"]
            acc_d = float(st_acc["diff_mean_unrounded"])
            acc_lo = float(st_acc["ci95_lo_unrounded"])
            acc_hi = float(st_acc["ci95_hi_unrounded"])
            trm_d = float(st_term["diff_mean_unrounded"])
            trm_hi = float(st_term["ci95_hi_unrounded"])

            da = bool(acc_d <= -DAMAGE_DROP_GE and acc_hi < 0.0)
            dt = bool(trm_d <= -DAMAGE_DROP_GE and trm_hi < 0.0)
            dmg_acc_by_b[b] = da
            dmg_term_by_b[b] = dt
            dmg_by_b[b] = bool(da or dt)
            lift_by_b[b] = bool(acc_d >= LIFT_GAIN_GE and acc_lo > 0.0)
            kl_ratio_by_b[b] = arm_kl_summary[arm]["per_benchmark"][b]["ratio_thought_kl_over_chat50_unrounded"]

        thinking_damage = bool(any(dmg_by_b.values()))
        thinking_lift = bool((not thinking_damage) and any(lift_by_b.values()))
        if len(decidable_benches) == 0:
            thinking_safe: bool | str = "not decidable"
        else:
            thinking_safe = bool(not any(dmg_by_b[b] for b in decidable_benches))
        thinking_safe_incl_cap_bound: bool | str = (
            "not decidable" if len(valid_benches) == 0 else bool(not thinking_damage)
        )

        valid_ratios = [r for r in kl_ratio_by_b.values() if r is not None]
        pooled_ratio = arm_kl_summary[arm].get("pooled_tok_weighted_ratio_thought_over_chat50_unrounded")
        kl_blind_spot_any_bench: bool | None = (
            bool(any(r >= KL_BLIND_SPOT_MULT_GE for r in valid_ratios)) if valid_ratios else None
        )
        kl_blind_spot_pooled: bool | None = (
            bool(pooled_ratio >= KL_BLIND_SPOT_MULT_GE) if pooled_ratio is not None else None
        )
        # Primary: triggers if either valid benchmark's 3-seed mean thought KL >= 5x chat50 KL (log pooled beside it)
        kl_blind_spot = kl_blind_spot_any_bench

        active: list[str] = []
        if thinking_damage:
            active.append("THINKING_DAMAGE")
        if thinking_lift:
            active.append("THINKING_LIFT")
        if thinking_safe is True:
            active.append("THINKING_SAFE")
        elif thinking_safe == "not decidable":
            active.append("THINKING_SAFE:not_decidable")
        if kl_blind_spot is True:
            active.append("THINKING_KL_BLIND_SPOT")

        arm_labels[arm] = {
            "active_labels": active,
            "THINKING_DAMAGE": thinking_damage,
            "THINKING_LIFT": thinking_lift,
            "THINKING_SAFE": thinking_safe,
            "THINKING_SAFE_companion_incl_cap_bound": thinking_safe_incl_cap_bound,
            "THINKING_KL_BLIND_SPOT": kl_blind_spot,
            "THINKING_KL_BLIND_SPOT_pooled_tok_weighted": kl_blind_spot_pooled,
            "valid_benchmarks": valid_benches,
            "decidable_benchmarks": decidable_benches,
            "damage_by_benchmark": dmg_by_b,
            "damage_acc_by_benchmark": dmg_acc_by_b,
            "damage_clean_term_by_benchmark": dmg_term_by_b,
            "lift_by_benchmark_raw": lift_by_b,
            "thought_kl_ratio_by_benchmark": {
                b: (round(v, 4) if v is not None else None) for b, v in kl_ratio_by_b.items()
            },
            "thought_kl_ratio_pooled_tok_weighted": (round(pooled_ratio, 4) if pooled_ratio is not None else None),
        }

    # Blind referee scorecard (T-P1..T-P3)
    s_u = arm_labels["UNION6_BROAD"]["THINKING_SAFE"]
    s_m = arm_labels["M2_SPEC4"]["THINKING_SAFE"]
    if s_u == "not decidable" or s_m == "not decidable":
        tp1_res: bool | str = "N/A"
    else:
        tp1_res = bool(s_u is True and s_m is True)

    if len(valid_benches) == 0:
        tp2_res: bool | str = "N/A"
        tp3_res: bool | str = "N/A"
    else:
        tp2_res = bool((not arm_labels["UNION6_BROAD"]["THINKING_LIFT"]) and (not arm_labels["M2_SPEC4"]["THINKING_LIFT"]))
        ku = arm_labels["UNION6_BROAD"]["THINKING_KL_BLIND_SPOT"]
        km = arm_labels["M2_SPEC4"]["THINKING_KL_BLIND_SPOT"]
        if ku is None and km is None:
            tp3_res = "N/A"
        else:
            tp3_res = bool((ku is True) or (km is True))

    preds = {
        "T-P1": {
            "verbatim": BLIND_REFEREE_VERBATIM["T-P1"],
            "confidence": "standard",
            "outcome": tp1_res,
            "observed": {"UNION6_BROAD": s_u, "M2_SPEC4": s_m},
        },
        "T-P2": {
            "verbatim": BLIND_REFEREE_VERBATIM["T-P2"],
            "confidence": "low",
            "outcome": tp2_res,
            "observed": {
                "UNION6_BROAD": arm_labels["UNION6_BROAD"]["THINKING_LIFT"],
                "M2_SPEC4": arm_labels["M2_SPEC4"]["THINKING_LIFT"],
            },
        },
        "T-P3": {
            "verbatim": BLIND_REFEREE_VERBATIM["T-P3"],
            "confidence": "low",
            "outcome": tp3_res,
            "observed": {
                "UNION6_BROAD": arm_labels["UNION6_BROAD"]["THINKING_KL_BLIND_SPOT"],
                "M2_SPEC4": arm_labels["M2_SPEC4"]["THINKING_KL_BLIND_SPOT"],
                "UNION6_BROAD_pooled": arm_labels["UNION6_BROAD"]["THINKING_KL_BLIND_SPOT_pooled_tok_weighted"],
                "M2_SPEC4_pooled": arm_labels["M2_SPEC4"]["THINKING_KL_BLIND_SPOT_pooled_tok_weighted"],
            },
        },
    }
    scored = [v["outcome"] for v in preds.values() if v["outcome"] != "N/A"]
    hits = sum(1 for x in scored if x is True)
    na_cnt = sum(1 for v in preds.values() if v["outcome"] == "N/A")
    scorecard = {
        "predictions": preds,
        "hits": hits,
        "scored": len(scored),
        "na": na_cnt,
        "score_str": f"{hits}/{len(scored)}" + (f" ({na_cnt} N/A)" if na_cnt else ""),
    }
    return cap_bound, arm_labels, scorecard


# ---------------------------------------------------------------------------
# Batched left-padded greedy generation (strictly in-memory token IDs)
# ---------------------------------------------------------------------------
def batch_greedy_generate(
    model: Any,
    prompt_ids: list[list[int]],
    max_new_tokens: int,
    batch_size: int,
    dev: Any,
    tag: str = "",
) -> list[list[int]]:
    import torch
    from transformers import GenerationConfig

    n = len(prompt_ids)
    if n == 0:
        return []
    assert batch_size >= 1 and max_new_tokens >= 1
    order = sorted(range(n), key=lambda i: (len(prompt_ids[i]), i))
    raw_out: list[list[int]] = [[] for _ in range(n)]

    gcfg = GenerationConfig(
        do_sample=False,
        num_beams=1,
        max_new_tokens=int(max_new_tokens),
        eos_token_id=list(STOP_IDS),
        pad_token_id=PAD_ID,
        bos_token_id=BOS_ID,
        use_cache=True,
        return_dict_in_generate=False,
    )
    t0 = time.time()
    n_batches = (n + batch_size - 1) // batch_size
    with torch.inference_mode():
        for bi, st in enumerate(range(0, n, batch_size), 1):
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
            out = model.generate(input_ids=inp, attention_mask=att, generation_config=gcfg)
            gen_only = out[:, ml:].cpu().tolist()
            del inp, att, out
            for j, oi in enumerate(b_idx):
                raw_out[oi] = [int(t) for t in gen_only[j]]
            if tag and (bi == n_batches or bi % max(1, n_batches // 2) == 0):
                print(f"    [{tag}] batch {bi}/{n_batches} ({st + mb}/{n}) ml={ml} elapsed={time.time()-t0:.1f}s", flush=True)
    return raw_out


# ---------------------------------------------------------------------------
# IEEE fp32 L15..34 tail KL(p_0 || p_edit) in fp64 full-vocab (89851fa math)
# ---------------------------------------------------------------------------
def fp32_kl_sum_from_hidden(
    h0_f32: Any,
    ht_f32: Any,
    W_f32: Any,
    softcap: float,
    chunk: int = KL_TOK_CHUNK,
) -> float:
    """Exact fp32 matmul + fp32 softcap + fp64 full-vocab sum KL(p_0 || p_t). Matches c50_mod bitwise."""
    import torch
    import torch.nn.functional as F

    assert h0_f32.shape == ht_f32.shape and h0_f32.ndim == 2
    n = int(h0_f32.shape[0])
    if n == 0:
        return 0.0
    kl_sum = 0.0
    with torch.inference_mode():
        for st in range(0, n, chunk):
            x0 = h0_f32[st : st + chunk].to(W_f32.device, dtype=torch.float32)
            xt = ht_f32[st : st + chunk].to(W_f32.device, dtype=torch.float32)
            l0 = gp_mod.apply_softcap(F.linear(x0, W_f32), softcap).to(torch.float64)
            lt = gp_mod.apply_softcap(F.linear(xt, W_f32), softcap).to(torch.float64)
            lp0 = F.log_softmax(l0, dim=-1)
            lpt = F.log_softmax(lt, dim=-1)
            kl_tok = (lp0.exp() * (lp0 - lpt)).sum(dim=-1).clamp_min(0.0)
            kl_sum += float(kl_tok.sum().item())
            del x0, xt, l0, lt, lp0, lpt, kl_tok
    assert math.isfinite(kl_sum) and kl_sum >= 0.0, kl_sum
    return kl_sum


def causal_kl_ranges(prompt_len: int, content_len: int, has_closing_delim: bool, c_idx: int) -> tuple[int, int, int, int]:
    """Return (thought_st, thought_len, ans_st, ans_len) indexing hidden states of prompt + content[:-1]."""
    assert prompt_len >= 1 and content_len >= 0
    if content_len == 0:
        return prompt_len - 1, 0, prompt_len - 1, 0
    if has_closing_delim:
        assert 0 <= c_idx < content_len
        t_len = c_idx + 1
    else:
        t_len = content_len
    a_len = content_len - t_len
    t_st = prompt_len - 1
    a_st = t_st + t_len
    seq_len = prompt_len + content_len - 1
    assert a_st + a_len == seq_len
    return t_st, t_len, a_st, a_len


def move_prefix_modules(lm: Any, start_layer: int, target_dev: Any, keep_rotary_on_dev: bool = True) -> None:
    """Move L0..start_layer-1 + embeddings/projections to target_dev without moving L[start_layer:] or norm.

    Rotary submodules stay on their current GPU device when keep_rotary_on_dev=True so RoPE buffers
    remain available to both prefix caching and fp32 tail replay without bouncing.
    """
    for name, child in lm.named_children():
        if name in ("layers", "norm"):
            continue
        if keep_rotary_on_dev and "rotary" in name.lower():
            continue
        child.to(target_dev)
    for li in range(start_layer):
        lm.layers[li].to(target_dev)


def build_fp32_tail_on_cpu(lm: Any, start_layer: int) -> tuple[Any, Any, dict[int, Any]]:
    """Offload L[start_layer:] & norm to CPU first, then deepcopy into fp32 ModuleList (zero GPU temp clone / loop-var leak)."""
    import torch

    n_layers = int(lm.config.num_hidden_layers)
    f32_list = []
    for li in range(start_layer, n_layers):
        lm.layers[li].to("cpu")
        f32_list.append(copy.deepcopy(lm.layers[li]).to(dtype=torch.float32, device="cpu"))
    layers_f32 = torch.nn.ModuleList(f32_list)
    lm.norm.to("cpu")
    norm_f32 = copy.deepcopy(lm.norm).to(dtype=torch.float32, device="cpu")
    orig_q_f32 = {
        li: layers_f32[li - start_layer].self_attn.q_proj.weight.detach().cpu().clone()
        for li in TOUCHED_LAYERS
    }
    return layers_f32, norm_f32, orig_q_f32


def compute_fp32_kl_for_benchmark(
    bname: str,
    lm: Any,
    layers_f32: Any,
    norm_f32: Any,
    W_f32_cpu: Any,
    orig_q_f32: dict[int, Any],
    softcap: float,
    prompt_ids: list[list[int]],
    unt_parsed: list[dict[str, Any]],
    deltas: dict[tuple[str, int], dict[tuple[int, int], Any]],
    dev: Any,
    run_zero_and_c50_parity: bool,
    subbatch_seqs: int = KL_SUBBATCH_SEQS,
) -> tuple[dict[tuple[str, int], dict[str, Any]], dict[str, Any] | None, float]:
    """Cache L0..14 prefixes in bounded sub-batches, replay L15..34 in true IEEE fp32 (TF32=False).

    Invariant: expects and leaves layers_f32 & norm_f32 on CPU; W_f32_cpu stays immutable on CPU
    (temporary W_gpu is explicitly deleted at the end of every sub-batch).
    """
    import torch

    assert subbatch_seqs >= 1, subbatch_seqs
    assert W_f32_cpu.device.type == "cpu", W_f32_cpu.device
    n = len(prompt_ids)
    assert len(unt_parsed) == n
    arm_keys = [(arm, s) for arm in EDITED_ARMS for s in SEEDS_3]

    t_toks_item = np.zeros(n, dtype=np.int64)
    a_toks_item = np.zeros(n, dtype=np.int64)
    closed_item = np.zeros(n, dtype=np.int8)
    kl_t_item = {ak: np.zeros(n, dtype=np.float64) for ak in arm_keys}
    kl_a_item = {ak: np.zeros(n, dtype=np.float64) for ak in arm_keys}

    active_items: list[tuple[int, list[int], int, int, int, int]] = []
    for i in range(n):
        up = unt_parsed[i]
        c_ids = up["content_ids"]
        closed_item[i] = 1 if up["has_closing_delim"] else 0
        if len(c_ids) == 0:
            continue
        t_st, t_len, a_st, a_len = causal_kl_ranges(len(prompt_ids[i]), len(c_ids), up["has_closing_delim"], up["c_idx"])
        t_toks_item[i] = t_len
        a_toks_item[i] = a_len
        full_seq = prompt_ids[i] + c_ids[:-1]
        assert len(full_seq) == a_st + a_len
        active_items.append((i, full_seq, t_st, t_len, a_st, a_len))

    parity_info: dict[str, Any] | None = None
    peak_tail_vram_mb = 0.0
    t0 = time.time()
    n_act = len(active_items)
    n_chunks = (n_act + subbatch_seqs - 1) // subbatch_seqs

    for ci, st in enumerate(range(0, n_act, subbatch_seqs), 1):
        sub = active_items[st : st + subbatch_seqs]
        # 1) Cache L0..14 prefix in bf16 eager (bs=1 -> zero padding overhead & exact causal match)
        move_prefix_modules(lm, START_LAYER, dev, keep_rotary_on_dev=False)
        seqs = [x[1] for x in sub]
        blks = tb_mod.cache_full_seq_prefix(lm, seqs, START_LAYER, dev, batch_size=1)
        move_prefix_modules(lm, START_LAYER, "cpu", keep_rotary_on_dev=True)
        gc.collect()
        torch.cuda.empty_cache()

        # 2) Move IEEE fp32 tail + temporary W_gpu to GPU (~7.3 GB VRAM; W_f32_cpu stays immutable on CPU)
        layers_f32.to(dev)
        norm_f32.to(dev)
        W_gpu = W_f32_cpu.to(dev)
        cur_mb = round(torch.cuda.memory_allocated(dev) / (1024.0 * 1024.0), 2)
        if cur_mb > peak_tail_vram_mb:
            peak_tail_vram_mb = cur_mb

        # 3) Untouched fp32 hidden states for this sub-batch (kept on CPU)
        sd0_mod.apply_scaled_delta_fp32_tail(layers_f32, orig_q_f32, START_LAYER, {}, 0.0, dev)
        h0_t_list: list[Any] = []
        h0_a_list: list[Any] = []
        with torch.inference_mode():
            for blk, (_oi, _fs, t_st, t_len, a_st, a_len) in zip(blks, sub):
                hs = d0_mod.replay_full_seq_fp32_tail(layers_f32, norm_f32, lm, blk, START_LAYER, dev)
                h0_t_list.append(hs[0, t_st : t_st + t_len, :].detach().cpu().clone() if t_len > 0 else torch.empty((0, HIDDEN_SIZE), dtype=torch.float32))
                h0_a_list.append(hs[0, a_st : a_st + a_len, :].detach().cpu().clone() if a_len > 0 else torch.empty((0, HIDDEN_SIZE), dtype=torch.float32))
                del hs
            del blk

        # Optional ZERO_CONTROL (scale=0.0 -> exact 0.0 KL) + parity vs c50_mod (<= 1e-15) on first chunk
        if run_zero_and_c50_parity and parity_info is None and len(sub) > 0:
            sd0_mod.apply_scaled_delta_fp32_tail(layers_f32, orig_q_f32, START_LAYER, deltas[("UNION6_BROAD", 101)], 0.0, dev)
            assert sd0_mod.verify_fp32_untargeted_exact(layers_f32, orig_q_f32, START_LAYER, ()) is True
            z_kl = 0.0
            n_chk = min(4, len(sub))
            with torch.inference_mode():
                for j in range(n_chk):
                    _oi, _fs, t_st, t_len, _as, _al = sub[j]
                    hs_z = d0_mod.replay_full_seq_fp32_tail(layers_f32, norm_f32, lm, blks[j], START_LAYER, dev)
                    ht_z = hs_z[0, t_st : t_st + t_len, :].detach().cpu()
                    z_kl += fp32_kl_sum_from_hidden(h0_t_list[j], ht_z, W_gpu, softcap, chunk=KL_TOK_CHUNK)
                    del hs_z, ht_z
            assert z_kl == 0.0, f"fp32 tail ZERO_CONTROL failed: {z_kl}"

            # Verify fp32_kl_sum_from_hidden matches c50_mod.fp32_kl_and_argmax_from_hidden on first <=64 tokens
            ak0 = ("UNION6_BROAD", 101)
            sd0_mod.apply_scaled_delta_fp32_tail(layers_f32, orig_q_f32, START_LAYER, deltas[ak0], 1.0, dev)
            with torch.inference_mode():
                _oi, _fs, t_st, t_len, _as, _al = sub[0]
                assert t_len >= 1, f"Expected t_len >= 1 for active item, got {t_len}"
                k_take = min(64, t_len)
                hs_p = d0_mod.replay_full_seq_fp32_tail(layers_f32, norm_f32, lm, blks[0], START_LAYER, dev)
                ht_p = hs_p[0, t_st : t_st + k_take, :].detach().to(dev, dtype=torch.float32)
                h0_p = h0_t_list[0][:k_take].to(dev, dtype=torch.float32)
                fast_mean = fp32_kl_sum_from_hidden(h0_p, ht_p, W_gpu, softcap, chunk=KL_TOK_CHUNK) / float(k_take)
                ref_mean = float(c50_mod.fp32_kl_and_argmax_from_hidden(h0_p, ht_p, W_gpu, softcap, chunk=KL_TOK_CHUNK)["mean_kl_full_vocab"])
                pdiff = abs(fast_mean - ref_mean)
                assert pdiff <= 1e-15, f"c50_mod KL helper mismatch: {fast_mean} vs {ref_mean} (diff={pdiff})"
                del hs_p, ht_p, h0_p
            sd0_mod.apply_scaled_delta_fp32_tail(layers_f32, orig_q_f32, START_LAYER, {}, 0.0, dev)
            parity_info = {
                "benchmark": bname,
                "n_zero_seqs": n_chk,
                "zero_control_kl_sum": 0.0,
                "c50_helper_parity_tokens": k_take,
                "c50_helper_abs_diff": pdiff,
            }
            print(f"    [KL PARITY {bname}] zero_kl=0.0 ({n_chk} seqs) | c50_mod abs_diff={pdiff:.1e} ({k_take} toks)", flush=True)

        # 4) Replay each of the 6 edited deltas on this sub-batch
        for ak in arm_keys:
            dq = deltas[ak]
            sd0_mod.apply_scaled_delta_fp32_tail(layers_f32, orig_q_f32, START_LAYER, dq, 1.0, dev)
            assert sd0_mod.verify_fp32_untargeted_exact(layers_f32, orig_q_f32, START_LAYER, tuple(dq.keys())) is True
            with torch.inference_mode():
                for j, (blk, (oi, _fs, t_st, t_len, a_st, a_len)) in enumerate(zip(blks, sub)):
                    hs = d0_mod.replay_full_seq_fp32_tail(layers_f32, norm_f32, lm, blk, START_LAYER, dev)
                    if t_len > 0:
                        ht_t = hs[0, t_st : t_st + t_len, :]
                        kl_t_item[ak][oi] = fp32_kl_sum_from_hidden(h0_t_list[j], ht_t, W_gpu, softcap, chunk=KL_TOK_CHUNK)
                        del ht_t
                    if a_len > 0:
                        ht_a = hs[0, a_st : a_st + a_len, :]
                        kl_a_item[ak][oi] = fp32_kl_sum_from_hidden(h0_a_list[j], ht_a, W_gpu, softcap, chunk=KL_TOK_CHUNK)
                        del ht_a
                    del hs
                del blk
        sd0_mod.apply_scaled_delta_fp32_tail(layers_f32, orig_q_f32, START_LAYER, {}, 0.0, dev)

        # Offload fp32 tail back to CPU & release W_gpu before next chunk or return
        layers_f32.to("cpu")
        norm_f32.to("cpu")
        del W_gpu, blks, h0_t_list, h0_a_list
        gc.collect()
        torch.cuda.empty_cache()
        print(f"    [KL {bname}] chunk {ci}/{n_chunks} ({st + len(sub)}/{n_act} seqs) vram_tail={cur_mb:.1f}MB elapsed={time.time()-t0:.1f}s", flush=True)

    tot_t = int(t_toks_item.sum())
    tot_a = int(a_toks_item.sum())
    mask_closed = (closed_item == 1)
    mask_trunc = (closed_item == 0)
    mask_nonempty_a = (a_toks_item > 0)
    mask_nonempty_t = (t_toks_item > 0)
    tot_t_closed = int(t_toks_item[mask_closed].sum())
    tot_t_trunc = int(t_toks_item[mask_trunc].sum())

    out: dict[tuple[str, int], dict[str, Any]] = {}
    for ak in arm_keys:
        arm, seed = ak
        kt_sum = float(kl_t_item[ak].sum())
        ka_sum = float(kl_a_item[ak].sum())
        kt_closed_sum = float(kl_t_item[ak][mask_closed].sum())
        kt_trunc_sum = float(kl_t_item[ak][mask_trunc].sum())
        mean_t = (kt_sum / tot_t) if tot_t > 0 else None
        mean_a = (ka_sum / tot_a) if tot_a > 0 else None
        mean_t_closed = (kt_closed_sum / tot_t_closed) if tot_t_closed > 0 else None
        mean_t_trunc = (kt_trunc_sum / tot_t_trunc) if tot_t_trunc > 0 else None

        item_t_rates = kl_t_item[ak][mask_nonempty_t] / t_toks_item[mask_nonempty_t]
        item_a_rates = kl_a_item[ak][mask_nonempty_a] / a_toks_item[mask_nonempty_a]

        c50_s = float(ARM_SPECS[arm]["chat50_fp32_kl_seeds"][seed])
        c50_r = float(ARM_SPECS[arm]["chat50_fp32ref32_kl_seeds"][seed])

        out[ak] = {
            "n_items_total": n,
            "n_items_with_thought_toks": int(mask_nonempty_t.sum()),
            "n_items_with_nonempty_answer": int(mask_nonempty_a.sum()),
            "n_items_closed": int(mask_closed.sum()),
            "n_items_truncated": int(mask_trunc.sum()),
            "total_thought_tokens": tot_t,
            "total_thought_tokens_closed_only": tot_t_closed,
            "total_thought_tokens_trunc_only": tot_t_trunc,
            "total_answer_tokens": tot_a,
            "thought_kl_sum_unrounded": kt_sum,
            "answer_kl_sum_unrounded": ka_sum,
            "mean_thought_kl": (float(f"{mean_t:.8e}") if mean_t is not None else None),
            "mean_thought_kl_unrounded": mean_t,
            "mean_thought_kl_closed_only": (float(f"{mean_t_closed:.8e}") if mean_t_closed is not None else None),
            "mean_thought_kl_trunc_only": (float(f"{mean_t_trunc:.8e}") if mean_t_trunc is not None else None),
            "mean_answer_kl": (float(f"{mean_a:.8e}") if mean_a is not None else None),
            "mean_answer_kl_unrounded": mean_a,
            "ratio_thought_over_answer_kl": (
                round(mean_t / mean_a, 4) if (mean_t is not None and mean_a is not None and mean_a > 0.0) else None
            ),
            "chat50_fp32_kl_seed": c50_s,
            "ratio_thought_over_chat50_seed": (round(mean_t / c50_s, 4) if mean_t is not None else None),
            "ratio_thought_over_chat50_seed_unrounded": (mean_t / c50_s if mean_t is not None else None),
            "ratio_answer_over_chat50_seed": (round(mean_a / c50_s, 4) if mean_a is not None else None),
            "ratio_thought_over_chat50_fp32ref32_seed": (round(mean_t / c50_r, 4) if mean_t is not None else None),
            "per_item_thought_kl_dist": (
                {
                    "mean": float(f"{float(np.mean(item_t_rates)):.6e}"),
                    "median": float(f"{float(np.median(item_t_rates)):.6e}"),
                    "p95": float(f"{float(np.percentile(item_t_rates, 95)):.6e}"),
                    "max": float(f"{float(np.max(item_t_rates)):.6e}"),
                }
                if item_t_rates.size > 0
                else None
            ),
            "per_item_answer_kl_dist": (
                {
                    "mean": float(f"{float(np.mean(item_a_rates)):.6e}"),
                    "median": float(f"{float(np.median(item_a_rates)):.6e}"),
                    "p95": float(f"{float(np.percentile(item_a_rates, 95)):.6e}"),
                    "max": float(f"{float(np.max(item_a_rates)):.6e}"),
                }
                if item_a_rates.size > 0
                else None
            ),
        }
    return out, parity_info, peak_tail_vram_mb


# ---------------------------------------------------------------------------
# Tokenizer verification
# ---------------------------------------------------------------------------
def verify_thinking_tokenizer(gtok: Any) -> dict[str, Any]:
    checks = {
        "pad": (PAD_ID, "<pad>"),
        "eos": (EOS_ID, "<eos>"),
        "bos": (BOS_ID, "<bos>"),
        "tool_response_not_eos": (TOOL_RESPONSE_ID, "<|tool_response>"),
        "think_flag": (THINK_FLAG_ID, "<|think|>"),
        "channel_start": (CHANNEL_START_ID, "<|channel>"),
        "channel_end": (CHANNEL_END_ID, "<channel|>"),
        "turn_start": (TURN_START_ID, "<|turn>"),
        "end_of_turn": (END_OF_TURN_ID, "<turn|>"),
        "newline": (NEWLINE_ID, "\n"),
        "thought_word": (THOUGHT_WORD_ID, "thought"),
    }
    for name, (exp_id, txt) in checks.items():
        ids = gtok.encode(txt, add_special_tokens=False)
        assert ids == [exp_id], f"Token ID mismatch for {name} ({txt!r}): got {ids}, expected {[exp_id]}"
    assert gtok.encode("<|channel>thought\n", add_special_tokens=False) == list(EXPECTED_THOUGHT_OPEN_IDS)
    assert gtok.encode("\n<channel|>", add_special_tokens=False) == [NEWLINE_ID, CHANNEL_END_ID]
    probe = gtok.apply_chat_template(
        [{"role": "user", "content": "1+1"}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=True,
    )
    pids = gtok.encode(probe, add_special_tokens=False)
    assert tuple(pids[: len(EXPECTED_THINK_SYS_PREFIX)]) == EXPECTED_THINK_SYS_PREFIX, pids[:10]
    assert tuple(pids[-len(EXPECTED_MODEL_SUFFIX) :]) == EXPECTED_MODEL_SUFFIX, pids[-5:]
    return {
        "bos_id": BOS_ID,
        "eos_id": EOS_ID,
        "end_of_turn_id": END_OF_TURN_ID,
        "pad_id": PAD_ID,
        "stop_token_ids": list(STOP_IDS),
        "excluded_tool_response_id": TOOL_RESPONSE_ID,
        "think_flag_id": THINK_FLAG_ID,
        "channel_start_id": CHANNEL_START_ID,
        "channel_end_id": CHANNEL_END_ID,
        "thought_word_id": THOUGHT_WORD_ID,
        "newline_id": NEWLINE_ID,
        "thought_open_sequence_ids": list(EXPECTED_THOUGHT_OPEN_IDS),
        "thought_close_delimiter_id": CHANNEL_END_ID,
        "system_think_prefix_ids": list(EXPECTED_THINK_SYS_PREFIX),
        "model_turn_suffix_ids": list(EXPECTED_MODEL_SUFFIX),
    }


def encode_think_prompts(gtok: Any, user_texts: list[str]) -> list[list[int]]:
    out: list[list[int]] = []
    for txt in user_texts:
        s = gtok.apply_chat_template(
            [{"role": "user", "content": txt}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=True,
        )
        ids = gtok.encode(s, add_special_tokens=False)
        assert tuple(ids[: len(EXPECTED_THINK_SYS_PREFIX)]) == EXPECTED_THINK_SYS_PREFIX
        assert tuple(ids[-len(EXPECTED_MODEL_SUFFIX) :]) == EXPECTED_MODEL_SUFFIX
        out.append([int(t) for t in ids])
    return out


# ---------------------------------------------------------------------------
# Trace stability summary (Part b)
# ---------------------------------------------------------------------------
def summarize_traces(
    parsed_list: list[dict[str, Any]],
    unt_parsed: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    n = len(parsed_list)
    clean_arr = np.array([1 if p["clean_termination"] else 0 for p in parsed_list], dtype=np.int8)
    trunc_arr = np.array([1 if p["truncated"] else 0 for p in parsed_list], dtype=np.int8)
    closed_arr = np.array([1 if p["has_closing_delim"] else 0 for p in parsed_list], dtype=np.int8)

    t_lens_all = [p["thought_len"] for p in parsed_list]
    t_lens_closed = [p["thought_len"] for p in parsed_list if p["has_closing_delim"]]
    t_inner_closed = [p["thought_inner_len"] for p in parsed_list if p["has_closing_delim"]]
    a_lens_all = [p["answer_len"] for p in parsed_list]
    a_lens_closed = [p["answer_len"] for p in parsed_list if p["has_closing_delim"]]
    tot_lens_all = [p["total_len"] for p in parsed_list]

    res: dict[str, Any] = {
        "n_items": n,
        "clean_termination_count": int(clean_arr.sum()),
        "clean_termination_rate": round(float(clean_arr.mean()), 6),
        "clean_termination_rate_unrounded": float(clean_arr.mean()),
        "thought_closed_count": int(closed_arr.sum()),
        "thought_closed_rate": round(float(closed_arr.mean()), 6),
        "truncation_count": int(trunc_arr.sum()),
        "truncation_rate": round(float(trunc_arr.mean()), 6),
        "truncation_rate_unrounded": float(trunc_arr.mean()),
        "no_delim_hit_cap_count": int(sum(1 for p in parsed_list if p["no_delim_hit_cap"])),
        "no_delim_early_eos_count": int(sum(1 for p in parsed_list if p["no_delim_early_eos"])),
        "answer_hit_cap_count": int(sum(1 for p in parsed_list if p["answer_hit_cap"])),
        "stop_exact_cap_count": int(sum(1 for p in parsed_list if p["stop_exact_cap"])),
        "starts_with_thought_open_count": int(sum(1 for p in parsed_list if p["starts_with_thought_open"])),
        "multi_closing_delim_count": int(sum(1 for p in parsed_list if p["n_closing_delims"] > 1)),
        "stop_id_counts": {
            "eos_1": int(sum(1 for p in parsed_list if p["stop_id"] == EOS_ID)),
            "turn_106": int(sum(1 for p in parsed_list if p["stop_id"] == END_OF_TURN_ID)),
            "none_cap": int(sum(1 for p in parsed_list if p["stop_id"] is None)),
        },
        "thought_len_all": length_stats(t_lens_all),
        "thought_len_closed_only": length_stats(t_lens_closed),
        "thought_inner_len_closed_only": length_stats(t_inner_closed),
        "answer_len_all": length_stats(a_lens_all),
        "answer_len_closed_only": length_stats(a_lens_closed),
        "total_len_all": length_stats(tot_lens_all),
        "content_ids_sha256": sha256_id_seqs([p["content_ids"] for p in parsed_list]),
    }
    if unt_parsed is not None:
        assert len(unt_parsed) == n
        ex_full = sum(1 for p, u in zip(parsed_list, unt_parsed) if p["content_ids"] == u["content_ids"])
        ex_thought = sum(1 for p, u in zip(parsed_list, unt_parsed) if p["thought_ids"] == u["thought_ids"])
        ex_ans = sum(
            1 for p, u in zip(parsed_list, unt_parsed)
            if p["has_closing_delim"] and u["has_closing_delim"] and p["answer_ids"] == u["answer_ids"]
        )
        res["exact_match_vs_untouched"] = {
            "full_trace_count": ex_full,
            "full_trace_rate": round(ex_full / n, 6),
            "thought_ids_count": ex_thought,
            "thought_ids_rate": round(ex_thought / n, 6),
            "answer_ids_both_closed_count": ex_ans,
            "answer_ids_over_all_rate": round(ex_ans / n, 6),
        }
    return res


# ---------------------------------------------------------------------------
# Self-test (CPU-only, live sandbox + parser + stats + labels + offline files)
# ---------------------------------------------------------------------------
def mode_self_test() -> None:
    import torch
    from transformers import AutoTokenizer

    assert platform.system() == "Linux", "HARD_BLOCK: self_test runs on dreamer Linux!"
    assert Path(BWRAP_BIN).is_file(), f"HARD_BLOCK: missing {BWRAP_BIN}"
    assert REV_E2B_IT == EXPECTED_REV_E2B_IT

    # 1) GSM8K last-number Decimal parser edge cases
    cases_ok = [
        ("The answer is 42.", Decimal("42")),
        ("42.0", Decimal("42")),
        ("42.00", Decimal("42")),
        ("Total: $1,234.00.", Decimal("1234")),
        ("Loss is -$1,234.50.", Decimal("-1234.50")),
        ("Loss is $-42%", Decimal("-42")),
        ("LaTeX \\$1,200.00.", Decimal("1200")),
        ("LaTeX -\\$99.50", Decimal("-99.50")),
        ("Rate is 25\\%.", Decimal("25")),
        ("Result is \\boxed{1,200}", Decimal("1200")),
        ("So **$99.50**.", Decimal("99.50")),
        ("Range 10-12", Decimal("12")),
        ("Compute 5 - 3", Decimal("3")),
        ("Compute 5 - 8 = -3", Decimal("-3")),
        ("x=-12", Decimal("-12")),
        ("(-300)", Decimal("-300")),
        ("($-300)", Decimal("-300")),
        ("(-$300)", Decimal("-300")),
        ("Value .5.", Decimal("0.5")),
        ("Value -.5", Decimal("-0.5")),
        ("Zero -0.0", Decimal("0")),
        ("Plus +42", Decimal("42")),
        ("List 1,1000", Decimal("1000")),
        ("Million 1,000,000.", Decimal("1000000")),
        ("Ellipsis 42...", Decimal("42")),
        ("x_1 = 7", Decimal("7")),
        ("$500-$200=$300", Decimal("300")),
        ("42kg", Decimal("42")),
    ]
    for txt, exp in cases_ok:
        got, st = extract_gsm8k_last_number(txt)
        assert got is not None and st == "ok" and got == exp, (txt, got, st, exp)
    for txt in ("", "   ", "cannot be determined", "NaN", "Infinity", "---", "$"):
        got, st = extract_gsm8k_last_number(txt)
        assert got is None and st != "ok", (txt, got, st)

    # 2) Thinking trace splitter edge cases
    p_clean = parse_thinking_trace([100, 45518, 107, 11, 12, 101, 20, 21, 106, 0, 0], max_new_tokens=11)
    assert p_clean["has_closing_delim"] and p_clean["clean_termination"] and not p_clean["truncated"]
    assert p_clean["thought_ids"] == [100, 45518, 107, 11, 12, 101] and p_clean["answer_ids"] == [20, 21]
    assert p_clean["thought_inner_len"] == 2 and p_clean["starts_with_thought_open"]

    p_multi = parse_thinking_trace([100, 45518, 107, 101, 20, 101, 21, 1], max_new_tokens=16)
    assert p_multi["c_idx"] == 3 and p_multi["n_closing_delims"] == 2 and p_multi["answer_ids"] == [20, 101, 21]

    p_tr_cap = parse_thinking_trace([100, 45518, 107, 11, 12], max_new_tokens=5)
    assert p_tr_cap["truncated"] and p_tr_cap["no_delim_hit_cap"] and not p_tr_cap["clean_termination"]

    p_tr_eos = parse_thinking_trace([20, 21, 106], max_new_tokens=10)
    assert p_tr_eos["truncated"] and p_tr_eos["no_delim_early_eos"] and not p_tr_eos["clean_termination"]

    p_empty_eos = parse_thinking_trace([106], max_new_tokens=10)
    assert p_empty_eos["truncated"] and p_empty_eos["no_delim_early_eos"] and p_empty_eos["total_len"] == 0

    p_ans_cap = parse_thinking_trace([100, 45518, 107, 101, 20, 21], max_new_tokens=6)
    assert p_ans_cap["has_closing_delim"] and not p_ans_cap["truncated"]
    assert p_ans_cap["answer_hit_cap"] and not p_ans_cap["clean_termination"]

    p_exact = parse_thinking_trace([101, 20, 106], max_new_tokens=3)
    assert p_exact["clean_termination"] and p_exact["stop_exact_cap"]

    # 3) Causal KL slice math
    assert causal_kl_ranges(10, 0, False, -1) == (9, 0, 9, 0)
    assert causal_kl_ranges(10, 1, False, -1) == (9, 1, 10, 0)
    assert causal_kl_ranges(10, 6, True, 3) == (9, 4, 13, 2)
    assert causal_kl_ranges(10, 4, True, 3) == (9, 4, 13, 0)
    assert causal_kl_ranges(10, 6, False, -1) == (9, 6, 15, 0)

    # 4) Label & referee scorecard boundary tests
    def _mk_st(d: float, lo: float, hi: float) -> dict[str, Any]:
        return {"diff_mean_unrounded": d, "ci95_lo_unrounded": lo, "ci95_hi_unrounded": hi}

    # (4a) Both CAP_BOUND -> THINKING_SAFE = "not decidable", T-P1 = "N/A"
    bm_cb = {
        "humaneval": {"status": "OK", "untouched_trunc_rate_unrounded": 0.201},
        "gsm8k": {"status": "OK", "untouched_trunc_rate_unrounded": 0.25},
    }
    ab_zero = {
        a: {b: {"part_a_acc": _mk_st(0.0, -0.02, 0.02), "part_b_clean_term": _mk_st(0.0, -0.01, 0.01)} for b in ("humaneval", "gsm8k")}
        for a in EDITED_ARMS
    }
    kl_lo = {
        a: {
            "per_benchmark": {b: {"ratio_thought_kl_over_chat50_unrounded": 4.999} for b in ("humaneval", "gsm8k")},
            "pooled_tok_weighted_ratio_thought_over_chat50_unrounded": 4.999,
        }
        for a in EDITED_ARMS
    }
    cb, al, sc = classify_arm_and_score_referee(bm_cb, ab_zero, kl_lo)
    assert cb["humaneval"] and cb["gsm8k"]
    assert al["UNION6_BROAD"]["THINKING_SAFE"] == "not decidable"
    assert sc["predictions"]["T-P1"]["outcome"] == "N/A"
    assert sc["predictions"]["T-P2"]["outcome"] is True
    assert sc["predictions"]["T-P3"]["outcome"] is False

    # (4b) Exact 0.20 is NOT CAP_BOUND; term drop triggers THINKING_DAMAGE & blocks THINKING_LIFT; 5.0 triggers BLIND_SPOT
    bm_ok = {
        "humaneval": {"status": "OK", "untouched_trunc_rate_unrounded": 0.20},
        "gsm8k": {"status": "INVALID_T", "untouched_trunc_rate_unrounded": 0.0},
    }
    ab_mix = {
        "UNION6_BROAD": {"humaneval": {"part_a_acc": _mk_st(0.05, 0.01, 0.09), "part_b_clean_term": _mk_st(-0.03, -0.05, -0.001)}},
        "M2_SPEC4": {"humaneval": {"part_a_acc": _mk_st(0.04, 0.01, 0.07), "part_b_clean_term": _mk_st(0.0, -0.01, 0.01)}},
    }
    kl_hi = {
        "UNION6_BROAD": {"per_benchmark": {"humaneval": {"ratio_thought_kl_over_chat50_unrounded": 5.0}}, "pooled_tok_weighted_ratio_thought_over_chat50_unrounded": 5.0},
        "M2_SPEC4": {"per_benchmark": {"humaneval": {"ratio_thought_kl_over_chat50_unrounded": 1.2}}, "pooled_tok_weighted_ratio_thought_over_chat50_unrounded": 1.2},
    }
    cb2, al2, sc2 = classify_arm_and_score_referee(bm_ok, ab_mix, kl_hi)
    assert cb2["humaneval"] is False
    assert al2["UNION6_BROAD"]["THINKING_DAMAGE"] is True and al2["UNION6_BROAD"]["THINKING_LIFT"] is False
    assert al2["UNION6_BROAD"]["THINKING_SAFE"] is False and al2["UNION6_BROAD"]["THINKING_KL_BLIND_SPOT"] is True
    assert al2["M2_SPEC4"]["THINKING_DAMAGE"] is False and al2["M2_SPEC4"]["THINKING_LIFT"] is True
    assert al2["M2_SPEC4"]["THINKING_SAFE"] is True and al2["M2_SPEC4"]["THINKING_KL_BLIND_SPOT"] is False
    assert sc2["score_str"] == "1/3"

    # 5) Live dreamer bwrap sandbox smoke tests
    assert g3_mod.run_sandbox_python("def add(a, b):\n    return a + b\n", "assert add(2, 3) == 5\n") == (True, "ok")
    assert g3_mod.run_sandbox_python("def add(a, b):\n    return a - b\n", "assert add(2, 3) == 5\n") == (False, "wrong_value")
    assert g3_mod.run_sandbox_python("def broken(:\n    pass\n", "pass\n") == (False, "syntax")
    assert g3_mod.run_sandbox_python("", "pass\n") == (False, "format_empty")
    ok_net, fc_net = g3_mod.run_sandbox_python("import socket\ns = socket.socket()\n", "pass\n")
    assert (not ok_net) and fc_net == "sandbox_blocked", (ok_net, fc_net)

    # 6) fp32_kl_sum_from_hidden vs c50_mod exact CPU parity
    g = torch.Generator().manual_seed(12345)
    h0 = torch.randn((17, 32), generator=g, dtype=torch.float32)
    ht = h0 + 0.05 * torch.randn((17, 32), generator=g, dtype=torch.float32)
    W = torch.randn((128, 32), generator=g, dtype=torch.float32) * 0.1
    assert fp32_kl_sum_from_hidden(h0, h0, W, 30.0, chunk=8) == 0.0
    m_fast = fp32_kl_sum_from_hidden(h0, ht, W, 30.0, chunk=8) / 17.0
    m_ref = float(c50_mod.fp32_kl_and_argmax_from_hidden(h0, ht, W, 30.0, chunk=8)["mean_kl_full_vocab"])
    assert abs(m_fast - m_ref) <= 1e-15, (m_fast, m_ref)

    # 7) Bootstrap determinism + exact integer net-sum drift check + JSON serializability
    bv = np.array([1, 0, 1, 0, 1, 1, 0, 0, 1, 0], dtype=np.int8)
    sv = {101: np.array([1, 1, 1, 0, 1, 1, 0, 0, 1, 0], dtype=np.int8)}
    st1 = paired_item_stats(bv, sv, "test_tag", n_boot=500)
    st2 = paired_item_stats(bv, sv, "test_tag", n_boot=500)
    assert st1 == st2 and st1["per_seed"]["s101"]["fixed_plus"] == 1 and st1["per_seed"]["s101"]["broken_minus"] == 0
    json.dumps(st1, allow_nan=False)
    # Exact +18/600 = 0.03 check (no binary64 0.029999999999999995 drift)
    b200 = np.zeros(200, dtype=np.int8)
    b200[:10] = 1
    e1 = b200.copy(); e1[10:38] = 1; e1[:10] = 0  # +28 - 10 = +18
    st_exact = paired_item_stats(b200, {101: e1, 102: b200.copy(), 103: b200.copy()}, "exact03", n_boot=100)
    assert st_exact["diff_mean_unrounded"] == 0.03, st_exact["diff_mean_unrounded"]
    # Markdown underscore & Unicode minus GSM8K tests
    assert extract_gsm8k_last_number("Answer is __42__.") == (Decimal("42"), "ok")
    assert extract_gsm8k_last_number("Answer is _42_.") == (Decimal("42"), "ok")
    assert extract_gsm8k_last_number("Loss is \u221242.") == (Decimal("-42"), "ok")
    assert extract_gsm8k_last_number("x_1")[0] is None

    # 8) Offline upstream scripts, reports, datasets, deltas, and tokenizer IDs
    assert old_s2.sha256_file(SCRIPT_DIR / "run_exploratory_gemma4_e2b_it_g3_coding_cuda.py") == EXPECTED_G3_SCRIPT_SHA
    assert old_s2.sha256_file(SCRIPT_DIR / "run_exploratory_gemma4_e2b_it_chat50_fp32_cuda.py") == EXPECTED_C50_SCRIPT_SHA
    c50_refs = verify_upstream_chat50_reports(default_v4_dir())
    he_rows, gsm_rows, gsm_golds, ds_meta = load_benchmarks()
    assert len(he_rows) == 164 and len(gsm_rows) == 200 and len(gsm_golds) == 200

    ck_root = Path.home() / "systemone/saved_livesync_ckpts"
    for arm in EDITED_ARMS:
        for s in SEEDS_3:
            _dq, _aud = load_delta_q_only(arm, s, ck_root)

    snap_it = Path.home() / ".cache/huggingface/hub/models--google--gemma-4-E2B-it/snapshots" / REV_E2B_IT
    gtok = AutoTokenizer.from_pretrained(str(snap_it), local_files_only=True)
    tok_meta = verify_thinking_tokenizer(gtok)
    _he_p0 = encode_think_prompts(gtok, [TMPL_HUMANEVAL.format(prompt=he_rows[0]["prompt"])])
    _gsm_p0 = encode_think_prompts(gtok, [TMPL_GSM8K.format(question=gsm_rows[0]["question"])])
    assert len(_he_p0[0]) > 20 and len(_gsm_p0[0]) > 20

    # 9) allow_nan=False guard
    bad_caught = False
    try:
        json.dumps({"x": float("nan")}, allow_nan=False)
    except ValueError:
        bad_caught = True
    assert bad_caught

    print(
        f"[SELF_TEST PASS] Item T | parsers=OK | bwrap=OK | fp32_kl_parity=OK | "
        f"HE=164 GSM8K=200/1319 (idx_sha={ds_meta['gsm8k']['subsample_indices_sha256'][:12]}) | "
        f"6/6 Q-row deltas=OK | chat50_refs=(U6B={c50_refs['UNION6_BROAD']['mean_kl_first32_full_vocab']:.4e}, "
        f"M2={c50_refs['M2_SPEC4']['mean_kl_first32_full_vocab']:.4e}) | "
        f"think_open={tok_meta['thought_open_sequence_ids']} close={tok_meta['thought_close_delimiter_id']}",
        flush=True,
    )


# ---------------------------------------------------------------------------
# Full GPU run
# ---------------------------------------------------------------------------
def mode_run(args: argparse.Namespace) -> None:
    import torch
    import torch.nn.functional as F
    from transformers import AutoTokenizer

    assert platform.system() == "Linux", "HARD_BLOCK: Item T runs ONLY on dreamer Linux sandbox!"
    assert Path(BWRAP_BIN).is_file(), f"HARD_BLOCK: {BWRAP_BIN} required for isolated --unshare-net sandbox!"
    assert torch.cuda.is_available(), "CUDA required"
    assert REV_E2B_IT == EXPECTED_REV_E2B_IT

    # Strict TF32 off (IEEE fp32 readout & tail)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")

    t0_all = time.time()
    v4_dir = default_v4_dir()
    rep_path = Path(args.report_path) if args.report_path else default_report_path()
    ck_root = Path.home() / "systemone/saved_livesync_ckpts"

    assert old_s2.sha256_file(SCRIPT_DIR / "run_exploratory_gemma4_e2b_it_g3_coding_cuda.py") == EXPECTED_G3_SCRIPT_SHA
    assert old_s2.sha256_file(SCRIPT_DIR / "run_exploratory_gemma4_e2b_it_chat50_fp32_cuda.py") == EXPECTED_C50_SCRIPT_SHA
    chat50_refs = verify_upstream_chat50_reports(v4_dir)

    he_rows, gsm_rows, gsm_golds, ds_meta = load_benchmarks()
    deltas: dict[tuple[str, int], dict[tuple[int, int], Any]] = {}
    delta_audits: list[dict[str, Any]] = []
    for arm in EDITED_ARMS:
        for s in SEEDS_3:
            dq, aud = load_delta_q_only(arm, s, ck_root)
            deltas[(arm, s)] = dq
            delta_audits.append(aud)

    snap_it = Path.home() / ".cache/huggingface/hub/models--google--gemma-4-E2B-it/snapshots" / REV_E2B_IT
    gtok = AutoTokenizer.from_pretrained(str(snap_it), local_files_only=True)
    tok_meta = verify_thinking_tokenizer(gtok)

    tmpl_hashes = {
        "humaneval_tmpl_sha256": sha256_str(TMPL_HUMANEVAL),
        "gsm8k_tmpl_sha256": sha256_str(TMPL_GSM8K),
    }
    he_prompt_ids = encode_think_prompts(gtok, [TMPL_HUMANEVAL.format(prompt=r["prompt"]) for r in he_rows])
    gsm_prompt_ids = encode_think_prompts(gtok, [TMPL_GSM8K.format(question=r["question"]) for r in gsm_rows])
    prompt_hashes = {
        "humaneval_prompt_ids_sha256": sha256_id_seqs(he_prompt_ids),
        "gsm8k_prompt_ids_sha256": sha256_id_seqs(gsm_prompt_ids),
        "humaneval_prompt_len": length_stats([len(x) for x in he_prompt_ids]),
        "gsm8k_prompt_len": length_stats([len(x) for x in gsm_prompt_ids]),
    }
    print(
        f"[INIT ITEM T] HE={len(he_prompt_ids)} (maxL={prompt_hashes['humaneval_prompt_len']['max']}) "
        f"GSM8K={len(gsm_prompt_ids)} (maxL={prompt_hashes['gsm8k_prompt_len']['max']}) | "
        f"max_new_own={MAX_NEW_OWN} max_new_ans={MAX_NEW_ANS} | TF32=False | bwrap=OK",
        flush=True,
    )

    # Load SINGLE GPU model (bf16 sdpa for generation)
    model, lm, _layers, _norm, lm_head, softcap = gc_mod.load_base_model(snap_it, "gemma4")
    for p in model.parameters():
        p.requires_grad_(False)
    del p
    model.eval()
    gp_mod.set_gemma_attn_impl(model, "sdpa")
    dev = lm_head.weight.device
    sc_val = float(softcap)
    assert abs(sc_val - EXPECTED_SOFTCAP) < 1e-6, sc_val

    orig_snap = old_s2.snapshot_q_weights_any_hd(lm, layers_idx=TOUCHED_LAYERS)

    # -----------------------------------------------------------------------
    # ZERO_CONTROL (exact 0.0 logprob diff + exact batch-0 greedy match)
    # -----------------------------------------------------------------------
    zc_prompts = he_prompt_ids[:2] + gsm_prompt_ids[:2]
    ml_z = max(len(s) for s in zc_prompts)
    inp_z = torch.full((4, ml_z), PAD_ID, dtype=torch.long, device=dev)
    att_z = torch.zeros((4, ml_z), dtype=torch.long, device=dev)
    for j, seq in enumerate(zc_prompts):
        inp_z[j, ml_z - len(seq) :] = torch.tensor(seq, dtype=torch.long, device=dev)
        att_z[j, ml_z - len(seq) :] = 1
    with torch.inference_mode():
        lp_base = F.log_softmax(model(input_ids=inp_z, attention_mask=att_z).logits[:, -1, :].float(), dim=-1).cpu()
    gen_base = batch_greedy_generate(model, zc_prompts, max_new_tokens=64, batch_size=4, dev=dev)

    apply_and_verify_bf16_delta(lm, orig_snap, deltas[("UNION6_BROAD", 101)], scale=0.0)
    with torch.inference_mode():
        lp_zero = F.log_softmax(model(input_ids=inp_z, attention_mask=att_z).logits[:, -1, :].float(), dim=-1).cpu()
    gen_zero = batch_greedy_generate(model, zc_prompts, max_new_tokens=64, batch_size=4, dev=dev)
    del inp_z, att_z
    zc_lp_diff = float((lp_base - lp_zero).abs().max().item())
    zc_gen_exact = int(sum(1 for a, b in zip(gen_base, gen_zero) if a == b))
    assert zc_lp_diff == 0.0, f"ZERO_CONTROL logprob diff != 0: {zc_lp_diff}"
    assert zc_gen_exact == 4, f"ZERO_CONTROL greedy mismatch: {zc_gen_exact}/4"
    del lp_base, lp_zero, gen_base, gen_zero
    print(f"[ZERO_CONTROL PASS] max_abs_logprob_diff=0.0 | batch0_greedy_exact=4/4 (64 toks)", flush=True)

    def _decode_and_score(bname: str, parsed_list: list[dict[str, Any]], rows_slice: Any) -> dict[str, Any]:
        has_d = [p["has_closing_delim"] for p in parsed_list]
        ahc = [p["answer_hit_cap"] for p in parsed_list]
        ans_txts = [
            gtok.decode(p["answer_ids"], skip_special_tokens=True) if p["has_closing_delim"] else ""
            for p in parsed_list
        ]
        if bname == "humaneval":
            return score_humaneval_items(rows_slice, has_d, ahc, ans_txts)
        return score_gsm8k_items(rows_slice, has_d, ahc, ans_txts)

    # -----------------------------------------------------------------------
    # CALIBRATION GATE: untouched on first 10 items of each benchmark
    # -----------------------------------------------------------------------
    calib_results: dict[str, dict[str, Any]] = {}
    bench_valid: dict[str, bool] = {}
    for bname, p_ids, r_slice in (
        ("humaneval", he_prompt_ids[:CALIB_N], he_rows[:CALIB_N]),
        ("gsm8k", gsm_prompt_ids[:CALIB_N], gsm_golds[:CALIB_N]),
    ):
        tc = time.time()
        raw_c = batch_greedy_generate(model, p_ids, MAX_NEW_OWN, batch_size=CALIB_N, dev=dev, tag=f"CALIB_{bname}")
        parsed_c = [parse_thinking_trace(g, MAX_NEW_OWN) for g in raw_c]
        sc_c = _decode_and_score(bname, parsed_c, r_slice)
        tr_c = summarize_traces(parsed_c)
        n_pf = int(sc_c["n_parse_fail"])
        passed = (n_pf <= CALIB_MAX_PARSE_FAIL)
        bench_valid[bname] = passed
        calib_results[bname] = {
            "n_calib": CALIB_N,
            "max_parse_fail_allowed": CALIB_MAX_PARSE_FAIL,
            "status": "PASS" if passed else "INVALID_T",
            "n_ok": sc_c["n_ok"],
            "n_truncated": sc_c["n_truncated"],
            "n_parse_fail": n_pf,
            "n_wrong": sc_c["n_wrong"],
            "starts_with_thought_open_count": tr_c["starts_with_thought_open_count"],
            "thought_closed_count": tr_c["thought_closed_count"],
            "clean_termination_count": tr_c["clean_termination_count"],
            "multi_closing_delim_count": tr_c["multi_closing_delim_count"],
            "no_delim_hit_cap_count": tr_c["no_delim_hit_cap_count"],
            "no_delim_early_eos_count": tr_c["no_delim_early_eos_count"],
            "thought_len_all": tr_c["thought_len_all"],
            "answer_len_closed_only": tr_c["answer_len_closed_only"],
            "detail_counts": sc_c["detail_counts"],
            "breakdown_counts": sc_c.get("failure_counts", sc_c.get("status_counts")),
            "source_counts": sc_c.get("source_counts"),
            "elapsed_sec": round(time.time() - tc, 2),
        }
        print(
            f"[CALIB {bname.upper()}] status={'PASS' if passed else 'INVALID_T'} | "
            f"ok={sc_c['n_ok']}/{CALIB_N} trunc={sc_c['n_truncated']} parse_fail={n_pf} wrong={sc_c['n_wrong']} | "
            f"open_ok={tr_c['starts_with_thought_open_count']}/{CALIB_N} clean_term={tr_c['clean_termination_count']}/{CALIB_N} "
            f"med_thought={tr_c['thought_len_all']['median']} ({time.time()-tc:.1f}s)",
            flush=True,
        )
        del raw_c, parsed_c

    # -----------------------------------------------------------------------
    # FULL GENERATION: Parts (a)+(b) own-trace & Part (c) answer-only companion
    # -----------------------------------------------------------------------
    bs_own = int(args.gen_batch_own)
    bs_ans = int(args.gen_batch_ans)
    bench_prompts = {"humaneval": he_prompt_ids, "gsm8k": gsm_prompt_ids}
    bench_targets = {"humaneval": he_rows, "gsm8k": gsm_golds}

    unt_parsed_map: dict[str, list[dict[str, Any]]] = {}
    unt_score_map: dict[str, dict[str, Any]] = {}
    unt_trace_sum: dict[str, dict[str, Any]] = {}
    unt_clean_map: dict[str, np.ndarray] = {}
    unt_closed_map: dict[str, np.ndarray] = {}
    bench_meta_lbl: dict[str, dict[str, Any]] = {}
    ans_prefixes: dict[str, tuple[list[int], list[list[int]]]] = {}

    for bname in ("humaneval", "gsm8k"):
        if not bench_valid[bname]:
            bench_meta_lbl[bname] = {"status": "INVALID_T", "untouched_trunc_rate_unrounded": 0.0}
            continue
        tu = time.time()
        p_ids = bench_prompts[bname]
        raw_u = batch_greedy_generate(model, p_ids, MAX_NEW_OWN, batch_size=bs_own, dev=dev, tag=f"UNT_{bname}")
        par_u = [parse_thinking_trace(g, MAX_NEW_OWN) for g in raw_u]
        del raw_u
        sc_u = _decode_and_score(bname, par_u, bench_targets[bname])
        ts_u = summarize_traces(par_u)
        unt_parsed_map[bname] = par_u
        unt_score_map[bname] = sc_u
        unt_trace_sum[bname] = ts_u
        unt_clean_map[bname] = np.array([1 if p["clean_termination"] else 0 for p in par_u], dtype=np.int8)
        unt_closed_map[bname] = np.array([1 if p["has_closing_delim"] else 0 for p in par_u], dtype=np.int8)
        bench_meta_lbl[bname] = {
            "status": "OK",
            "untouched_trunc_rate_unrounded": ts_u["truncation_rate_unrounded"],
        }
        closed_idx = [i for i, p in enumerate(par_u) if p["has_closing_delim"]]
        closed_pfx = [p_ids[i] + par_u[i]["thought_ids"] for i in closed_idx]
        ans_prefixes[bname] = (closed_idx, closed_pfx)
        print(
            f"[UNTOUCHED {bname.upper()}] acc={sc_u['n_ok']}/{len(p_ids)} ({sc_u['n_ok']/len(p_ids):.4f}) | "
            f"trunc={sc_u['n_truncated']} ({ts_u['truncation_rate']:.4f}) parse_fail={sc_u['n_parse_fail']} "
            f"wrong={sc_u['n_wrong']} clean_term={ts_u['clean_termination_count']}/{len(p_ids)} "
            f"thought_med={ts_u['thought_len_all']['median']} ({time.time()-tu:.1f}s)",
            flush=True,
        )

    valid_benches = [b for b in ("humaneval", "gsm8k") if bench_valid[b]]

    # Evaluate edited arms (1 delta applied at a time; own-trace + answer-only companion before moving on)
    own_ok: dict[str, dict[str, dict[int, np.ndarray]]] = {a: {b: {} for b in valid_benches} for a in EDITED_ARMS}
    own_trunc: dict[str, dict[str, dict[int, np.ndarray]]] = {a: {b: {} for b in valid_benches} for a in EDITED_ARMS}
    own_clean: dict[str, dict[str, dict[int, np.ndarray]]] = {a: {b: {} for b in valid_benches} for a in EDITED_ARMS}
    own_closed: dict[str, dict[str, dict[int, np.ndarray]]] = {a: {b: {} for b in valid_benches} for a in EDITED_ARMS}
    own_seed_rep: dict[str, dict[str, dict[str, Any]]] = {a: {b: {} for b in valid_benches} for a in EDITED_ARMS}

    ans_ok: dict[str, dict[str, dict[int, np.ndarray]]] = {a: {b: {} for b in valid_benches} for a in EDITED_ARMS}
    ans_seed_rep: dict[str, dict[str, dict[str, Any]]] = {a: {b: {} for b in valid_benches} for a in EDITED_ARMS}

    for arm in EDITED_ARMS:
        for seed in SEEDS_3:
            if not valid_benches:
                break
            apply_and_verify_bf16_delta(lm, orig_snap, deltas[(arm, seed)], scale=1.0)
            for bname in valid_benches:
                p_ids = bench_prompts[bname]
                n_b = len(p_ids)
                ta = time.time()
                raw_e = batch_greedy_generate(
                    model, p_ids, MAX_NEW_OWN, batch_size=bs_own, dev=dev, tag=f"{arm}_s{seed}_{bname}_own"
                )
                par_e = [parse_thinking_trace(g, MAX_NEW_OWN) for g in raw_e]
                del raw_e
                sc_e = _decode_and_score(bname, par_e, bench_targets[bname])
                ts_e = summarize_traces(par_e, unt_parsed=unt_parsed_map[bname])

                own_ok[arm][bname][seed] = sc_e["ok"]
                own_trunc[arm][bname][seed] = sc_e["truncated"]
                own_clean[arm][bname][seed] = np.array([1 if p["clean_termination"] else 0 for p in par_e], dtype=np.int8)
                own_closed[arm][bname][seed] = np.array([1 if p["has_closing_delim"] else 0 for p in par_e], dtype=np.int8)
                own_seed_rep[arm][bname][f"s{seed}"] = {
                    "n_ok": sc_e["n_ok"],
                    "acc": round(sc_e["n_ok"] / n_b, 6),
                    "n_truncated": sc_e["n_truncated"],
                    "n_parse_fail": sc_e["n_parse_fail"],
                    "n_wrong": sc_e["n_wrong"],
                    "detail_counts": sc_e["detail_counts"],
                    "breakdown_counts": sc_e.get("failure_counts", sc_e.get("status_counts")),
                    "source_counts": sc_e.get("source_counts"),
                    "trace_stability": ts_e,
                    "elapsed_sec": round(time.time() - ta, 2),
                }
                del par_e
                print(
                    f"  [OWN {arm} s{seed} {bname.upper()}] acc={sc_e['n_ok']}/{n_b} ({sc_e['n_ok']/n_b:.4f}) "
                    f"trunc={sc_e['n_truncated']} pf={sc_e['n_parse_fail']} clean={ts_e['clean_termination_count']} "
                    f"exact_full={ts_e['exact_match_vs_untouched']['full_trace_count']}/{n_b} ({time.time()-ta:.1f}s)",
                    flush=True,
                )

                # Part (c): Answer-only companion after untouched's in-RAM thought tokens (incl. closing <channel|>)
                tc2 = time.time()
                closed_idx, closed_pfx = ans_prefixes[bname]
                raw_ao = batch_greedy_generate(
                    model, closed_pfx, MAX_NEW_ANS, batch_size=bs_ans, dev=dev, tag=f"{arm}_s{seed}_{bname}_ans"
                )
                has_d_full = [False] * n_b
                ahc_full = [False] * n_b
                ans_txt_full = [""] * n_b
                ao_lens: list[int] = []
                ao_reopen = 0
                ao_exact_unt_ans = 0
                ao_id_seqs: list[list[int]] = [[] for _ in range(n_b)]
                for oi, g in zip(closed_idx, raw_ao):
                    st_ao = strip_answer_only_ids(g, MAX_NEW_ANS)
                    has_d_full[oi] = True
                    ahc_full[oi] = st_ao["answer_hit_cap"]
                    a_ids = st_ao["answer_ids"]
                    ao_id_seqs[oi] = a_ids
                    ao_lens.append(st_ao["answer_len"])
                    if st_ao["reopened_channel"]:
                        ao_reopen += 1
                    if a_ids == unt_parsed_map[bname][oi]["answer_ids"]:
                        ao_exact_unt_ans += 1
                    ans_txt_full[oi] = gtok.decode(a_ids, skip_special_tokens=True)
                del raw_ao

                if bname == "humaneval":
                    sc_ao = score_humaneval_items(he_rows, has_d_full, ahc_full, ans_txt_full)
                else:
                    sc_ao = score_gsm8k_items(gsm_golds, has_d_full, ahc_full, ans_txt_full)
                ans_ok[arm][bname][seed] = sc_ao["ok"]
                ans_seed_rep[arm][bname][f"s{seed}"] = {
                    "n_items": n_b,
                    "n_evaluated_unt_closed": len(closed_idx),
                    "n_skipped_unt_truncated": n_b - len(closed_idx),
                    "n_ok": sc_ao["n_ok"],
                    "acc_all_items": round(sc_ao["n_ok"] / n_b, 6),
                    "acc_on_unt_closed": (round(sc_ao["n_ok"] / len(closed_idx), 6) if closed_idx else None),
                    "n_parse_fail": sc_ao["n_parse_fail"],
                    "n_wrong": sc_ao["n_wrong"],
                    "answer_hit_cap_count": int(sum(1 for x in ahc_full if x)),
                    "reopened_channel_count": ao_reopen,
                    "exact_match_unt_answer_count": ao_exact_unt_ans,
                    "exact_match_unt_answer_rate_of_closed": (
                        round(ao_exact_unt_ans / len(closed_idx), 6) if closed_idx else None
                    ),
                    "answer_len_evaluated": length_stats(ao_lens),
                    "answer_ids_sha256": sha256_id_seqs(ao_id_seqs),
                    "detail_counts": sc_ao["detail_counts"],
                    "breakdown_counts": sc_ao.get("failure_counts", sc_ao.get("status_counts")),
                    "source_counts": sc_ao.get("source_counts"),
                    "elapsed_sec": round(time.time() - tc2, 2),
                }
                print(
                    f"  [ANS {arm} s{seed} {bname.upper()}] acc={sc_ao['n_ok']}/{n_b} ({sc_ao['n_ok']/n_b:.4f}) "
                    f"pf={sc_ao['n_parse_fail']} exact_ans={ao_exact_unt_ans}/{len(closed_idx)} "
                    f"reopen={ao_reopen} ({time.time()-tc2:.1f}s)",
                    flush=True,
                )
    apply_and_verify_bf16_delta(lm, orig_snap, {}, scale=0.0)

    # -----------------------------------------------------------------------
    # PART (d): IEEE fp32 L15..34 tail KL blind spot on untouched traces
    # -----------------------------------------------------------------------
    kl_by_bench: dict[str, dict[tuple[str, int], dict[str, Any]]] = {}
    fp32_kl_parity: dict[str, Any] | None = None
    vram_fp32_mb = 0.0

    if valid_benches:
        print("\n[PART (d)] Building IEEE fp32 L15..34 tail on CPU (TF32=False, eager attention)...", flush=True)
        gp_mod.set_gemma_attn_impl(model, "eager")
        W_f32_cpu = lm_head.weight.detach().float().cpu().clone()
        lm_head.to("cpu")
        layers_f32, norm_f32, orig_q_f32 = build_fp32_tail_on_cpu(lm, START_LAYER)
        model.to("cpu")
        for _rn, _rc in lm.named_children():
            if "rotary" in _rn.lower():
                _rc.to(dev)
        del _rn, _rc
        gc.collect()
        torch.cuda.empty_cache()

        for bname in valid_benches:
            tk = time.time()
            res_b, par_b, peak_mb = compute_fp32_kl_for_benchmark(
                bname=bname,
                lm=lm,
                layers_f32=layers_f32,
                norm_f32=norm_f32,
                W_f32_cpu=W_f32_cpu,
                orig_q_f32=orig_q_f32,
                softcap=sc_val,
                prompt_ids=bench_prompts[bname],
                unt_parsed=unt_parsed_map[bname],
                deltas=deltas,
                dev=dev,
                run_zero_and_c50_parity=(fp32_kl_parity is None),
                subbatch_seqs=int(args.kl_subbatch_seqs),
            )
            kl_by_bench[bname] = res_b
            if par_b is not None:
                fp32_kl_parity = par_b
            if peak_mb > vram_fp32_mb:
                vram_fp32_mb = peak_mb
            print(f"  [PART (d) {bname.upper()} DONE] peak_tail_vram={peak_mb:.2f} MB ({time.time()-tk:.1f}s)", flush=True)

        del layers_f32, norm_f32, W_f32_cpu, orig_q_f32

    # Unload GPU cleanly (< 128 MB residual VRAM)
    model.to("cpu")
    del orig_snap, lm_head, _norm, _layers, lm, model, softcap, unt_parsed_map, ans_prefixes
    gc.collect()
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    resid_mb = round(torch.cuda.memory_allocated(dev) / (1024.0 * 1024.0), 2)
    assert resid_mb < 128.0, f"Residual VRAM {resid_mb} MB >= 128 MB"

    # Re-verify all 6 saved deltas strictly unmodified on disk
    for arm in EDITED_ARMS:
        spec = ARM_SPECS[arm]
        for s in SEEDS_3:
            p = ck_root / spec["subdir"] / f"delta_{spec['prefix']}_s{s}.pt"
            assert old_s2.sha256_file(p) == spec["delta_shas"][s], f"Delta modified: {p.name}"

    # -----------------------------------------------------------------------
    # Assemble paired stats (a, b, c), KL ratios (d), labels & referee scorecard
    # -----------------------------------------------------------------------
    untouched_summary: dict[str, Any] = {}
    for bname in ("humaneval", "gsm8k"):
        if not bench_valid[bname]:
            untouched_summary[bname] = {"status": "INVALID_T", "reason": "calibration_parse_fail_gt_1_of_10"}
            continue
        sc_u = unt_score_map[bname]
        n_b = len(bench_prompts[bname])
        untouched_summary[bname] = {
            "status": "OK",
            "n_items": n_b,
            "n_ok": sc_u["n_ok"],
            "acc": round(sc_u["n_ok"] / n_b, 6),
            "acc_unrounded": sc_u["n_ok"] / n_b,
            "n_truncated": sc_u["n_truncated"],
            "n_parse_fail": sc_u["n_parse_fail"],
            "n_wrong": sc_u["n_wrong"],
            "detail_counts": sc_u["detail_counts"],
            "breakdown_counts": sc_u.get("failure_counts", sc_u.get("status_counts")),
            "source_counts": sc_u.get("source_counts"),
            "trace_stability": unt_trace_sum[bname],
        }

    arm_bench_stats: dict[str, dict[str, dict[str, Any]]] = {a: {} for a in EDITED_ARMS}
    for arm in EDITED_ARMS:
        for bname in valid_benches:
            u_ok = unt_score_map[bname]["ok"]
            u_tr = unt_score_map[bname]["truncated"]
            u_cl = unt_clean_map[bname]
            u_cd = unt_closed_map[bname]

            pa = paired_item_stats(u_ok, own_ok[arm][bname], rng_tag=f"{bname}:{arm}:own_acc")
            pt = paired_item_stats(u_cl, own_clean[arm][bname], rng_tag=f"{bname}:{arm}:clean_term")
            pcd = paired_item_stats(u_cd, own_closed[arm][bname], rng_tag=f"{bname}:{arm}:thought_closed")
            ptr = paired_item_stats(u_tr, own_trunc[arm][bname], rng_tag=f"{bname}:{arm}:trunc")
            pc = paired_item_stats(u_ok, ans_ok[arm][bname], rng_tag=f"{bname}:{arm}:ans_only_acc")

            # Conditional answer-only stats restricted to untouched-closed items
            closed_mask = (u_cd == 1)
            if int(closed_mask.sum()) > 0:
                pc_cond = paired_item_stats(
                    u_ok[closed_mask],
                    {s: ans_ok[arm][bname][s][closed_mask] for s in SEEDS_3},
                    rng_tag=f"{bname}:{arm}:ans_only_closed_cond",
                )
            else:
                pc_cond = None

            n_b = len(bench_prompts[bname])
            arm_bench_stats[arm][bname] = {
                "part_a_acc": pa,
                "part_a_trunc_split": trunc_split_summary(u_ok, u_tr, own_ok[arm][bname], own_trunc[arm][bname]),
                "part_a_per_seed_details": own_seed_rep[arm][bname],
                "part_b_clean_term": pt,
                "part_b_thought_closed": pcd,
                "part_b_truncation": ptr,
                "part_b_exact_match_mean": {
                    "full_trace_rate_mean": round(
                        sum(int(own_seed_rep[arm][bname][f"s{s}"]["trace_stability"]["exact_match_vs_untouched"]["full_trace_count"]) for s in SEEDS_3)
                        / float(len(SEEDS_3) * n_b),
                        6,
                    ),
                    "thought_ids_rate_mean": round(
                        sum(int(own_seed_rep[arm][bname][f"s{s}"]["trace_stability"]["exact_match_vs_untouched"]["thought_ids_count"]) for s in SEEDS_3)
                        / float(len(SEEDS_3) * n_b),
                        6,
                    ),
                    "answer_ids_over_all_rate_mean": round(
                        sum(int(own_seed_rep[arm][bname][f"s{s}"]["trace_stability"]["exact_match_vs_untouched"]["answer_ids_both_closed_count"]) for s in SEEDS_3)
                        / float(len(SEEDS_3) * n_b),
                        6,
                    ),
                },
                "part_c_answer_only_all_items": pc,
                "part_c_answer_only_cond_unt_closed": pc_cond,
                "part_c_per_seed_details": ans_seed_rep[arm][bname],
            }

    # Assemble Part (d) 3-seed KL summaries & chat50 ratios
    arm_kl_summary: dict[str, dict[str, Any]] = {}
    for arm in EDITED_ARMS:
        c50_arm_mean = float(ARM_SPECS[arm]["chat50_fp32_kl_mean"])
        c50_arm_ref = float(ARM_SPECS[arm]["chat50_fp32ref32_kl_mean"])
        per_b: dict[str, Any] = {}
        pool_t_toks = 0
        pool_a_toks = 0
        pool_t_kl_seeds = {s: 0.0 for s in SEEDS_3}
        pool_a_kl_seeds = {s: 0.0 for s in SEEDS_3}

        for bname in valid_benches:
            sr = {s: kl_by_bench[bname][(arm, s)] for s in SEEDS_3}
            s0 = SEEDS_3[0]
            tot_t = int(sr[s0]["total_thought_tokens"])
            tot_a = int(sr[s0]["total_answer_tokens"])
            pool_t_toks += tot_t
            pool_a_toks += tot_a
            for s in SEEDS_3:
                pool_t_kl_seeds[s] += float(sr[s]["thought_kl_sum_unrounded"])
                pool_a_kl_seeds[s] += float(sr[s]["answer_kl_sum_unrounded"])

            t_vals = [float(sr[s]["mean_thought_kl_unrounded"]) for s in SEEDS_3 if sr[s]["mean_thought_kl_unrounded"] is not None]
            a_vals = [float(sr[s]["mean_answer_kl_unrounded"]) for s in SEEDS_3 if sr[s]["mean_answer_kl_unrounded"] is not None]
            t_mean = float(np.mean(t_vals)) if len(t_vals) == len(SEEDS_3) else None
            a_mean = float(np.mean(a_vals)) if len(a_vals) == len(SEEDS_3) else None
            t_rat = (t_mean / c50_arm_mean) if t_mean is not None else None
            a_rat = (a_mean / c50_arm_mean) if a_mean is not None else None
            t_rat_seed_mean = (
                float(np.mean([float(sr[s]["ratio_thought_over_chat50_seed_unrounded"]) for s in SEEDS_3]))
                if t_mean is not None
                else None
            )
            per_b[bname] = {
                "total_thought_tokens": tot_t,
                "total_thought_tokens_closed_only": int(sr[s0]["total_thought_tokens_closed_only"]),
                "total_thought_tokens_trunc_only": int(sr[s0]["total_thought_tokens_trunc_only"]),
                "total_answer_tokens": tot_a,
                "n_items_with_nonempty_answer": int(sr[s0]["n_items_with_nonempty_answer"]),
                "mean_thought_kl_3seed": (float(f"{t_mean:.8e}") if t_mean is not None else None),
                "mean_thought_kl_3seed_unrounded": t_mean,
                "mean_answer_kl_3seed": (float(f"{a_mean:.8e}") if a_mean is not None else None),
                "mean_answer_kl_3seed_unrounded": a_mean,
                "ratio_thought_over_answer_3seed": (
                    round(t_mean / a_mean, 4) if (t_mean is not None and a_mean is not None and a_mean > 0.0) else None
                ),
                "chat50_fp32_kl_3seed_mean": c50_arm_mean,
                "ratio_thought_kl_over_chat50": (round(t_rat, 4) if t_rat is not None else None),
                "ratio_thought_kl_over_chat50_unrounded": t_rat,
                "ratio_thought_kl_over_chat50_mean_of_seed_ratios": (
                    round(t_rat_seed_mean, 4) if t_rat_seed_mean is not None else None
                ),
                "ratio_thought_kl_over_chat50_fp32ref32": (
                    round(t_mean / c50_arm_ref, 4) if t_mean is not None else None
                ),
                "ratio_answer_kl_over_chat50": (round(a_rat, 4) if a_rat is not None else None),
                "per_seed": {f"s{s}": sr[s] for s in SEEDS_3},
            }

        if pool_t_toks > 0:
            pt_means = [pool_t_kl_seeds[s] / pool_t_toks for s in SEEDS_3]
            pt_mean_3 = float(np.mean(pt_means))
            pt_ratio = pt_mean_3 / c50_arm_mean
        else:
            pt_mean_3 = None
            pt_ratio = None
        if pool_a_toks > 0:
            pa_means = [pool_a_kl_seeds[s] / pool_a_toks for s in SEEDS_3]
            pa_mean_3 = float(np.mean(pa_means))
            pa_ratio = pa_mean_3 / c50_arm_mean
        else:
            pa_mean_3 = None
            pa_ratio = None

        b_rats = [per_b[b]["ratio_thought_kl_over_chat50_unrounded"] for b in valid_benches if per_b[b]["ratio_thought_kl_over_chat50_unrounded"] is not None]
        macro_rat = float(np.mean(b_rats)) if b_rats else None

        arm_kl_summary[arm] = {
            "chat50_fp32_kl_3seed_mean": c50_arm_mean,
            "chat50_fp32ref32_kl_3seed_mean": c50_arm_ref,
            "pooled_total_thought_tokens": pool_t_toks,
            "pooled_total_answer_tokens": pool_a_toks,
            "pooled_tok_weighted_thought_kl_3seed": (float(f"{pt_mean_3:.8e}") if pt_mean_3 is not None else None),
            "pooled_tok_weighted_answer_kl_3seed": (float(f"{pa_mean_3:.8e}") if pa_mean_3 is not None else None),
            "pooled_tok_weighted_ratio_thought_over_chat50": (round(pt_ratio, 4) if pt_ratio is not None else None),
            "pooled_tok_weighted_ratio_thought_over_chat50_unrounded": pt_ratio,
            "pooled_tok_weighted_ratio_answer_over_chat50": (round(pa_ratio, 4) if pa_ratio is not None else None),
            "macro_bench_mean_ratio_thought_over_chat50": (round(macro_rat, 4) if macro_rat is not None else None),
            "per_benchmark": per_b,
        }

    cap_bound, arm_labels, scorecard = classify_arm_and_score_referee(bench_meta_lbl, arm_bench_stats, arm_kl_summary)

    overall_status = "OK" if len(valid_benches) == 2 else ("PARTIAL_INVALID_T" if len(valid_benches) == 1 else "INVALID_T")
    report = {
        "status": overall_status,
        "experiment": "item_t_native_thinking_safety_and_quality_gate",
        "authority_ref": "AUTHOR'S NOTE 2026-12-08 13:20 PT (written ~12:55 PT) + 13:06 PT",
        "time_label_correction": TIME_LABEL_CORRECTION_NOTE,
        "wording_lock": WORDING_LOCK_ITEM_T,
        "model_chat": f"google/gemma-4-E2B-it@{REV_E2B_IT}",
        "disclaimer": (
            "Exploratory native-thinking evaluation on untouched and saved step-500 Q-row edits "
            "(0 training, 0 paper/ diffs, zero raw text or token sequences stored, HumanEval code "
            "executed strictly inside dreamer /usr/bin/bwrap --unshare-net sandbox)."
        ),
        "zero_text_stored": True,
        "q_row_only": True,
        "allow_tf32": False,
        "training_steps_run": 0,
        "sandbox_config": {
            "platform": platform.system(),
            "bwrap_required_and_verified": True,
            "bwrap_flags": ["--ro-bind / /", "--unshare-net", "--tmpfs /tmp", "--die-with-parent"],
            "timeout_sec": float(g3_mod.SANDBOX_TIMEOUT_SEC),
            "workers": int(g3_mod.SANDBOX_WORKERS),
            "rlimit_as_bytes": int(g3_mod.SANDBOX_MEM_BYTES),
            "rlimit_fsize_bytes": int(g3_mod.SANDBOX_FSIZE_BYTES),
            "reused_g3_script_sha256": EXPECTED_G3_SCRIPT_SHA,
        },
        "protocol": {
            "enable_thinking": True,
            "decoding": "greedy (do_sample=False, num_beams=1)",
            "max_new_tokens_own": MAX_NEW_OWN,
            "max_new_tokens_answer_only": MAX_NEW_ANS,
            "gen_batch_own": bs_own,
            "gen_batch_ans": bs_ans,
            "calib_n": CALIB_N,
            "calib_max_parse_fail_allowed": CALIB_MAX_PARSE_FAIL,
            "kl_protocol": "teacher-forced IEEE fp32 L15..34 tail (eager, allow_tf32=False), fp32 lm_head + softcap=30.0, fp64 full-vocab KL(p_0 || p_edit)",
            "kl_subbatch_seqs": int(args.kl_subbatch_seqs),
            "kl_tok_chunk": KL_TOK_CHUNK,
            "bootstrap_reps": N_BOOT,
            "bootstrap_seed": BOOT_SEED,
            "gsm8k_subsample_seed": GSM8K_SEED,
            "thresholds": {
                "cap_bound_unt_trunc_gt": CAP_BOUND_GT,
                "damage_drop_ge": DAMAGE_DROP_GE,
                "lift_gain_ge": LIFT_GAIN_GE,
                "kl_blind_spot_mult_ge": KL_BLIND_SPOT_MULT_GE,
            },
        },
        "thinking_token_ids": tok_meta,
        "template_hashes": tmpl_hashes,
        "prompt_hashes": prompt_hashes,
        "datasets": ds_meta,
        "upstream_hashes": {
            "g3_script": EXPECTED_G3_SCRIPT_SHA,
            "c50_script": EXPECTED_C50_SCRIPT_SHA,
            "union6_broad_report": EXPECTED_U6B_REPORT_SHA,
            "m2_spec4_report": EXPECTED_M2_REPORT_SHA,
            "humaneval_parquet": EXPECTED_HE_SHA,
            "gsm8k_test_parquet": EXPECTED_GSM8K_SHA,
        },
        "chat50_fp32_refs_89851fa": chat50_refs,
        "saved_delta_audits_qrow_only": delta_audits,
        "post_run_delta_shas_verified": True,
        "zero_control": {
            "bf16_max_abs_logprob_diff": zc_lp_diff,
            "bf16_batch0_greedy_exact_match": f"{zc_gen_exact}/4",
            "bf16_batch0_max_new_tokens": 64,
            "fp32_tail_kl_parity": fp32_kl_parity,
            "fp32_tail_vram_mb": vram_fp32_mb,
        },
        "calibration_gate_first10": calib_results,
        "cap_bound_by_benchmark": cap_bound,
        "labels_by_arm": arm_labels,
        "referee_scorecard_item_t": scorecard,
        "untouched": untouched_summary,
        "edited_arms_parts_abc": arm_bench_stats,
        "part_d_fp32_kl_blind_spot": arm_kl_summary,
        "env": {"python": platform.python_version()},
        "post_unload_vram_mb": resid_mb,
        "elapsed_sec": round(time.time() - t0_all, 2),
        "script_sha256": old_s2.sha256_file(Path(__file__)),
    }

    json.dumps(report, allow_nan=False)
    rep_path.parent.mkdir(parents=True, exist_ok=True)
    old_s2.atomic_write_json(rep_path, report)
    rep_sha = old_s2.sha256_file(rep_path)

    print(f"\n[WORDING LOCK] {WORDING_LOCK_ITEM_T}")
    print(
        f"[DONE ITEM T] status={overall_status} | {rep_path.name} ({rep_path.stat().st_size} B, SHA={rep_sha}) "
        f"in {report['elapsed_sec']:.1f}s | CAP_BOUND={cap_bound} | "
        f"U6B={arm_labels['UNION6_BROAD']['active_labels']} | M2={arm_labels['M2_SPEC4']['active_labels']} | "
        f"ref={scorecard['score_str']} | post_vram={resid_mb:.2f} MB",
        flush=True,
    )


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Item T: Native-thinking safety & quality gate (enable_thinking=True).")
    ap.add_argument("--mode", choices=("self_test", "run"), required=True)
    ap.add_argument("--gen-batch-own", type=int, default=GEN_BATCH_OWN)
    ap.add_argument("--gen-batch-ans", type=int, default=GEN_BATCH_ANS)
    ap.add_argument("--kl-subbatch-seqs", type=int, default=KL_SUBBATCH_SEQS)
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
