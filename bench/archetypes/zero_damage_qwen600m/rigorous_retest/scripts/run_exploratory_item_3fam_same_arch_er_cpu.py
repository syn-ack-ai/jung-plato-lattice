#!/usr/bin/env python3
"""
Zero-GPU CPU spectral audit: Same-architecture Effective Rank (ER) vs. K-FAC guard count.

Audits 24 saved, SHA-256-verified step-1,000 Q-row delta checkpoints across all three
model families (Gemma-4-E2B-it UNION6, Qwen/Qwen3-8B-Base Q8_WOV8, Mistral-7B-Instruct-v0.3 M7_WOV7):
  (A) Complete 12-checkpoint s101 dose-response ladder (0 vs. 1 vs. 2 extra additive K-FAC guards);
  (B) Complete 3-seed (s101..s103) matched 0-extra vs. flagship-guarded comparison across all 3 families;
  (C) Exact cross-check parity against exploratory_item_3fam_svd_capstone_report.json (9f153af).

Strictly zero GPU (CUDA disabled before torch import), zero prompt text stored,
portable checkpoint root (JPL_CKPT_ROOT or ~/systemone/saved_livesync_ckpts), and
full dynamic privacy/path-leak firewall (zero personal identifiers embedded in source).
"""
from __future__ import annotations

import os

os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
# Strictly enforce zero-GPU execution before importing torch.
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import argparse
import getpass
import hashlib
import json
import math
import re
import socket
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch


SCRIPT_DIR = Path(__file__).resolve().parent
V4_DIR = SCRIPT_DIR.parent / "v4_reasoning_unlock"
DEFAULT_REPORT_PATH = V4_DIR / "exploratory_item_3fam_same_arch_er_cpu_report.json"
CAPSTONE_REPORT_PATH = V4_DIR / "exploratory_item_3fam_svd_capstone_report.json"

SEEDS_3 = (101, 102, 103)

FAMILY_SPECS: dict[str, dict[str, Any]] = {
    "gemma4_e2b_it": {
        "model_id": "google/gemma-4-E2B-it",
        "head_set": "UNION6",
        "heads": ["15:1", "24:3", "24:7", "27:7", "29:1", "29:5"],
        "expected_shapes": {
            "15:1": (256, 1536),
            "24:3": (512, 1536),
            "24:7": (512, 1536),
            "27:7": (256, 1536),
            "29:1": (512, 1536),
            "29:5": (512, 1536),
        },
        "lr_and_mix": "LR=3e-4, VARIED_9600_ITEM_W, 1000 steps",
    },
    "qwen3_8b_base": {
        "model_id": "Qwen/Qwen3-8B-Base",
        "head_set": "Q8_WOV8",
        "heads": ["28:16", "29:15", "29:6", "29:17", "32:10", "33:22", "33:28", "33:8"],
        "expected_shapes": {
            h: (128, 4096)
            for h in ["28:16", "29:15", "29:6", "29:17", "32:10", "33:22", "33:28", "33:8"]
        },
        "lr_and_mix": "LR=1.5e-4, raw Mix A, 1000 steps",
    },
    "mistral7b_it": {
        "model_id": "mistralai/Mistral-7B-Instruct-v0.3",
        "head_set": "M7_WOV7",
        "heads": ["18:0", "19:8", "19:9", "20:28", "21:7", "24:6", "30:26"],
        "expected_shapes": {
            h: (128, 4096)
            for h in ["18:0", "19:8", "19:9", "20:28", "21:7", "24:6", "30:26"]
        },
        "lr_and_mix": "LR=1.5e-4, Mix A, 1000 steps",
    },
}

# Portable checkpoint registry relative to ckpt_root.
# Every checkpoint's exact 64-char SHA-256 is verified against the exact ref_sha_path
# inside its linked committed JSON report (and for all 9 flagship entries, ALSO against Capstone).
CKPT_ENTRIES: list[dict[str, Any]] = [
    # --- Gemma-4-E2B-it (UNION6) ---
    {
        "id": "gemma_0extra_w3_s101",
        "family": "gemma4_e2b_it",
        "arm": "0_extra_W3",
        "n_extra_guards": 0,
        "guard_desc": "base F_w3 only (W3@1000)",
        "seed": 101,
        "in_s101_ladder": True,
        "three_seed_group": "0_extra",
        "rel_ckpt": "gemma4_e2b_it_item_w3_bigchat/delta_UNION6_VARIED_W3_s101.pt",
        "ref_report": "exploratory_gemma4_e2b_it_item_w3_bigchat_kfac_report.json",
        "ref_sha_path": ("saved_deltas_sha256", "step1000", "s101"),
    },
    {
        "id": "gemma_0extra_w3_s102",
        "family": "gemma4_e2b_it",
        "arm": "0_extra_W3",
        "n_extra_guards": 0,
        "guard_desc": "base F_w3 only (W3@1000)",
        "seed": 102,
        "in_s101_ladder": False,
        "three_seed_group": "0_extra",
        "rel_ckpt": "gemma4_e2b_it_item_w3_bigchat/delta_UNION6_VARIED_W3_s102.pt",
        "ref_report": "exploratory_gemma4_e2b_it_item_w3_bigchat_kfac_report.json",
        "ref_sha_path": ("saved_deltas_sha256", "step1000", "s102"),
    },
    {
        "id": "gemma_0extra_w3_s103",
        "family": "gemma4_e2b_it",
        "arm": "0_extra_W3",
        "n_extra_guards": 0,
        "guard_desc": "base F_w3 only (W3@1000)",
        "seed": 103,
        "in_s101_ladder": False,
        "three_seed_group": "0_extra",
        "rel_ckpt": "gemma4_e2b_it_item_w3_bigchat/delta_UNION6_VARIED_W3_s103.pt",
        "ref_report": "exploratory_gemma4_e2b_it_item_w3_bigchat_kfac_report.json",
        "ref_sha_path": ("saved_deltas_sha256", "step1000", "s103"),
    },
    {
        "id": "gemma_1extra_mr50_s101",
        "family": "gemma4_e2b_it",
        "arm": "1_extra_RetGuard_mr50",
        "n_extra_guards": 1,
        "guard_desc": "F_w3 + 50*F_ret",
        "seed": 101,
        "in_s101_ladder": True,
        "three_seed_group": None,
        "rel_ckpt": "gemma4_e2b_it_item_w3_retguard/gemma_u6_mr50_lr3p00em04_s101/step1000.pt",
        "ref_report": "exploratory_gemma4_e2b_it_item_w3_retguard_mr50_lr3p00em04_s101_report.json",
        "ref_sha_path": ("config", "ckpt_1000_sha256"),
    },
    {
        "id": "gemma_1extra_mr100_s101",
        "family": "gemma4_e2b_it",
        "arm": "1_extra_RetGuard_mr100",
        "n_extra_guards": 1,
        "guard_desc": "F_w3 + 100*F_ret (flagship)",
        "seed": 101,
        "in_s101_ladder": True,
        "three_seed_group": "flagship_guarded",
        "rel_ckpt": "gemma4_e2b_it_item_w3_retguard/gemma_u6_mr100_lr3p00em04_s101/step1000.pt",
        "ref_report": "exploratory_gemma4_e2b_it_item_w3_retguard_mr100_lr3p00em04_s101_report.json",
        "ref_sha_path": ("config", "ckpt_1000_sha256"),
    },
    {
        "id": "gemma_1extra_mr100_s102",
        "family": "gemma4_e2b_it",
        "arm": "1_extra_RetGuard_mr100",
        "n_extra_guards": 1,
        "guard_desc": "F_w3 + 100*F_ret (flagship)",
        "seed": 102,
        "in_s101_ladder": False,
        "three_seed_group": "flagship_guarded",
        "rel_ckpt": "gemma4_e2b_it_item_w3_retguard/gemma_u6_mr100_lr3p00em04_s102/step1000.pt",
        "ref_report": "exploratory_gemma4_e2b_it_item_w3_retguard_mr100_lr3p00em04_s102_report.json",
        "ref_sha_path": ("config", "ckpt_1000_sha256"),
    },
    {
        "id": "gemma_1extra_mr100_s103",
        "family": "gemma4_e2b_it",
        "arm": "1_extra_RetGuard_mr100",
        "n_extra_guards": 1,
        "guard_desc": "F_w3 + 100*F_ret (flagship)",
        "seed": 103,
        "in_s101_ladder": False,
        "three_seed_group": "flagship_guarded",
        "rel_ckpt": "gemma4_e2b_it_item_w3_retguard/gemma_u6_mr100_lr3p00em04_s103/step1000.pt",
        "ref_report": "exploratory_gemma4_e2b_it_item_w3_retguard_mr100_lr3p00em04_s103_report.json",
        "ref_sha_path": ("config", "ckpt_1000_sha256"),
    },
    {
        "id": "gemma_1extra_mr250_s101",
        "family": "gemma4_e2b_it",
        "arm": "1_extra_RetGuard_mr250",
        "n_extra_guards": 1,
        "guard_desc": "F_w3 + 250*F_ret",
        "seed": 101,
        "in_s101_ladder": True,
        "three_seed_group": None,
        "rel_ckpt": "gemma4_e2b_it_item_w3_retguard/gemma_u6_mr250_lr3p00em04_s101/step1000.pt",
        "ref_report": "exploratory_gemma4_e2b_it_item_w3_retguard_mr250_lr3p00em04_s101_report.json",
        "ref_sha_path": ("config", "ckpt_1000_sha256"),
    },
    # --- Qwen/Qwen3-8B-Base (Q8_WOV8) ---
    {
        "id": "qwen3_0extra_wov8_s101",
        "family": "qwen3_8b_base",
        "arm": "0_extra_Q8_WOV8",
        "n_extra_guards": 0,
        "guard_desc": "base F_mix only (Q8_WOV8@1000)",
        "seed": 101,
        "in_s101_ladder": True,
        "three_seed_group": "0_extra",
        "rel_ckpt": "qwen3_8b_base_item_q8_g2_lr1p50em04_mu2000/q8_wov8_s101_step1000.pt",
        "ref_report": "exploratory_qwen3_8b_base_item_q8_g2_3seed_lr1p50em04_mu2000_report.json",
        "ref_sha_path": ("train_infos", "Q8_WOV8_s101", "step1000_ckpt_sha256"),
    },
    {
        "id": "qwen3_0extra_wov8_s102",
        "family": "qwen3_8b_base",
        "arm": "0_extra_Q8_WOV8",
        "n_extra_guards": 0,
        "guard_desc": "base F_mix only (Q8_WOV8@1000)",
        "seed": 102,
        "in_s101_ladder": False,
        "three_seed_group": "0_extra",
        "rel_ckpt": "qwen3_8b_base_item_q8_g2_lr1p50em04_mu2000/q8_wov8_s102_step1000.pt",
        "ref_report": "exploratory_qwen3_8b_base_item_q8_g2_3seed_lr1p50em04_mu2000_report.json",
        "ref_sha_path": ("train_infos", "Q8_WOV8_s102", "step1000_ckpt_sha256"),
    },
    {
        "id": "qwen3_0extra_wov8_s103",
        "family": "qwen3_8b_base",
        "arm": "0_extra_Q8_WOV8",
        "n_extra_guards": 0,
        "guard_desc": "base F_mix only (Q8_WOV8@1000)",
        "seed": 103,
        "in_s101_ladder": False,
        "three_seed_group": "0_extra",
        "rel_ckpt": "qwen3_8b_base_item_q8_g2_lr1p50em04_mu2000/q8_wov8_s103_step1000.pt",
        "ref_report": "exploratory_qwen3_8b_base_item_q8_g2_3seed_lr1p50em04_mu2000_report.json",
        "ref_sha_path": ("train_infos", "Q8_WOV8_s103", "step1000_ckpt_sha256"),
    },
    {
        "id": "qwen3_1extra_mr50_s101",
        "family": "qwen3_8b_base",
        "arm": "1_extra_RetGuard_mr50",
        "n_extra_guards": 1,
        "guard_desc": "F_mix + 50*F_ret",
        "seed": 101,
        "in_s101_ladder": True,
        "three_seed_group": None,
        "rel_ckpt": "qwen3_8b_base_item_q8_retguard/q8_wov8_mr50_lr1p50em04_s101/step1000.pt",
        "ref_report": "exploratory_qwen3_8b_base_item_q8_retguard_mr50_lr1p50em04_s101_report.json",
        "ref_sha_path": ("config", "ckpt_1000_sha256"),
    },
    {
        "id": "qwen3_1extra_mr250_s101",
        "family": "qwen3_8b_base",
        "arm": "1_extra_RetGuard_mr250",
        "n_extra_guards": 1,
        "guard_desc": "F_mix + 250*F_ret (flagship)",
        "seed": 101,
        "in_s101_ladder": True,
        "three_seed_group": "flagship_guarded",
        "rel_ckpt": "qwen3_8b_base_item_q8_retguard/q8_wov8_mr250_lr1p50em04_s101/step1000.pt",
        "ref_report": "exploratory_qwen3_8b_base_item_q8_retguard_mr250_lr1p50em04_s101_report.json",
        "ref_sha_path": ("config", "ckpt_1000_sha256"),
    },
    {
        "id": "qwen3_1extra_mr250_s102",
        "family": "qwen3_8b_base",
        "arm": "1_extra_RetGuard_mr250",
        "n_extra_guards": 1,
        "guard_desc": "F_mix + 250*F_ret (flagship)",
        "seed": 102,
        "in_s101_ladder": False,
        "three_seed_group": "flagship_guarded",
        "rel_ckpt": "qwen3_8b_base_item_q8_retguard/q8_wov8_mr250_lr1p50em04_s102/step1000.pt",
        "ref_report": "exploratory_qwen3_8b_base_item_q8_retguard_mr250_lr1p50em04_s102_report.json",
        "ref_sha_path": ("config", "ckpt_1000_sha256"),
    },
    {
        "id": "qwen3_1extra_mr250_s103",
        "family": "qwen3_8b_base",
        "arm": "1_extra_RetGuard_mr250",
        "n_extra_guards": 1,
        "guard_desc": "F_mix + 250*F_ret (flagship)",
        "seed": 103,
        "in_s101_ladder": False,
        "three_seed_group": "flagship_guarded",
        "rel_ckpt": "qwen3_8b_base_item_q8_retguard/q8_wov8_mr250_lr1p50em04_s103/step1000.pt",
        "ref_report": "exploratory_qwen3_8b_base_item_q8_retguard_mr250_lr1p50em04_s103_report.json",
        "ref_sha_path": ("config", "ckpt_1000_sha256"),
    },
    # --- Mistral-7B-Instruct-v0.3 (M7_WOV7) ---
    {
        "id": "mistral_0extra_wov7_s101",
        "family": "mistral7b_it",
        "arm": "0_extra_M7_WOV7",
        "n_extra_guards": 0,
        "guard_desc": "base F_mix only (M7_WOV7@1000)",
        "seed": 101,
        "in_s101_ladder": True,
        "three_seed_group": "0_extra",
        "rel_ckpt": "mistral7b_it_item_m7_g2_pilot/m7_wov7_s101_lr15_step1000.pt",
        "ref_report": "exploratory_mistral7b_it_item_m7_g2_3seed_option_a_report.json",
        "ref_sha_path": ("training_metadata", "M7_WOV7", "s101", "step1000_ckpt_sha256"),
    },
    {
        "id": "mistral_0extra_wov7_s102",
        "family": "mistral7b_it",
        "arm": "0_extra_M7_WOV7",
        "n_extra_guards": 0,
        "guard_desc": "base F_mix only (M7_WOV7@1000)",
        "seed": 102,
        "in_s101_ladder": False,
        "three_seed_group": "0_extra",
        "rel_ckpt": "mistral7b_it_item_m7_g2_3seed/m7_wov7_s102_lr15_step1000.pt",
        "ref_report": "exploratory_mistral7b_it_item_m7_g2_3seed_option_a_report.json",
        "ref_sha_path": ("training_metadata", "M7_WOV7", "s102", "step1000_ckpt_sha256"),
    },
    {
        "id": "mistral_0extra_wov7_s103",
        "family": "mistral7b_it",
        "arm": "0_extra_M7_WOV7",
        "n_extra_guards": 0,
        "guard_desc": "base F_mix only (M7_WOV7@1000)",
        "seed": 103,
        "in_s101_ladder": False,
        "three_seed_group": "0_extra",
        "rel_ckpt": "mistral7b_it_item_m7_g2_3seed/m7_wov7_s103_lr15_step1000.pt",
        "ref_report": "exploratory_mistral7b_it_item_m7_g2_3seed_option_a_report.json",
        "ref_sha_path": ("training_metadata", "M7_WOV7", "s103", "step1000_ckpt_sha256"),
    },
    {
        "id": "mistral_1extra_mr50_s101",
        "family": "mistral7b_it",
        "arm": "1_extra_RetGuard_mr50",
        "n_extra_guards": 1,
        "guard_desc": "F_mix + 50*F_ret",
        "seed": 101,
        "in_s101_ladder": True,
        "three_seed_group": None,
        "rel_ckpt": "mistral7b_it_item_m7_kfac_retguard/m7_wov7_full_mr50_lr1p50em04_s101/m7_wov7_retguard_s101_step1000.pt",
        "ref_report": "exploratory_mistral7b_it_item_m7_kfac_retguard_full_mr50_lr1p50em04_s101_report.json",
        "ref_sha_path": ("config", "ckpt_1000_sha256"),
    },
    {
        "id": "mistral_1extra_mr250_s101",
        "family": "mistral7b_it",
        "arm": "1_extra_RetGuard_mr250",
        "n_extra_guards": 1,
        "guard_desc": "F_mix + 250*F_ret",
        "seed": 101,
        "in_s101_ladder": True,
        "three_seed_group": None,
        "rel_ckpt": "mistral7b_it_item_m7_kfac_retguard/m7_wov7_full_mr250_lr1p50em04_s101/m7_wov7_retguard_s101_step1000.pt",
        "ref_report": "exploratory_mistral7b_it_item_m7_kfac_retguard_full_mr250_lr1p50em04_s101_report.json",
        "ref_sha_path": ("config", "ckpt_1000_sha256"),
    },
    {
        "id": "mistral_2extra_mr50_mg100_s101",
        "family": "mistral7b_it",
        "arm": "2_extra_CodeMathRet_mr50_mg100",
        "n_extra_guards": 2,
        "guard_desc": "F_mix + 50*F_ret + 100*F_gsm (flagship)",
        "seed": 101,
        "in_s101_ladder": True,
        "three_seed_group": "flagship_guarded",
        "rel_ckpt": "mistral7b_it_item_m7_kfac_codemathret/m7_wov7_mr50_mg100_lr1p50em04_s101/step1000.pt",
        "ref_report": "exploratory_mistral7b_it_item_m7_kfac_codemathret_mr50_mg100_lr1p50em04_s101_report.json",
        "ref_sha_path": ("config", "ckpt_1000_sha256"),
    },
    {
        "id": "mistral_2extra_mr50_mg100_s102",
        "family": "mistral7b_it",
        "arm": "2_extra_CodeMathRet_mr50_mg100",
        "n_extra_guards": 2,
        "guard_desc": "F_mix + 50*F_ret + 100*F_gsm (flagship)",
        "seed": 102,
        "in_s101_ladder": False,
        "three_seed_group": "flagship_guarded",
        "rel_ckpt": "mistral7b_it_item_m7_kfac_codemathret/m7_wov7_mr50_mg100_lr1p50em04_s102/step1000.pt",
        "ref_report": "exploratory_mistral7b_it_item_m7_kfac_codemathret_mr50_mg100_lr1p50em04_s102_report.json",
        "ref_sha_path": ("config", "ckpt_1000_sha256"),
    },
    {
        "id": "mistral_2extra_mr50_mg100_s103",
        "family": "mistral7b_it",
        "arm": "2_extra_CodeMathRet_mr50_mg100",
        "n_extra_guards": 2,
        "guard_desc": "F_mix + 50*F_ret + 100*F_gsm (flagship)",
        "seed": 103,
        "in_s101_ladder": False,
        "three_seed_group": "flagship_guarded",
        "rel_ckpt": "mistral7b_it_item_m7_kfac_codemathret/m7_wov7_mr50_mg100_lr1p50em04_s103/step1000.pt",
        "ref_report": "exploratory_mistral7b_it_item_m7_kfac_codemathret_mr50_mg100_lr1p50em04_s103_report.json",
        "ref_sha_path": ("config", "ckpt_1000_sha256"),
    },
    {
        "id": "mistral_2extra_mr50_mg250_s101",
        "family": "mistral7b_it",
        "arm": "2_extra_CodeMathRet_mr50_mg250",
        "n_extra_guards": 2,
        "guard_desc": "F_mix + 50*F_ret + 250*F_gsm",
        "seed": 101,
        "in_s101_ladder": True,
        "three_seed_group": None,
        "rel_ckpt": "mistral7b_it_item_m7_kfac_codemathret/m7_wov7_mr50_mg250_lr1p50em04_s101/step1000.pt",
        "ref_report": "exploratory_mistral7b_it_item_m7_kfac_codemathret_mr50_mg250_lr1p50em04_s101_report.json",
        "ref_sha_path": ("config", "ckpt_1000_sha256"),
    },
]


def default_ckpt_root() -> Path:
    env = os.environ.get("JPL_CKPT_ROOT", "").strip()
    if env:
        return Path(env)
    return Path.home() / "systemone" / "saved_livesync_ckpts"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def lookup_nested_sha64(doc: dict[str, Any], key_path: tuple[str, ...]) -> str:
    cur: Any = doc
    for k in key_path:
        if not isinstance(cur, dict) or k not in cur:
            raise KeyError(f"Missing key {k!r} along {key_path}")
        cur = cur[k]
    if not isinstance(cur, str) or len(cur) != 64 or not all(c in "0123456789abcdef" for c in cur.lower()):
        raise AssertionError(f"Expected 64-char hex SHA at {key_path}, got {cur!r}")
    return cur.lower()


def extract_dq_dict(ckpt_obj: Any, expected_shapes: dict[str, tuple[int, int]]) -> dict[str, torch.Tensor]:
    if not isinstance(ckpt_obj, dict):
        raise ValueError(f"Expected dict checkpoint, got {type(ckpt_obj)}")
    raw_dq = ckpt_obj.get("dq", ckpt_obj.get("delta_q", ckpt_obj.get("deltas", ckpt_obj)))
    if not isinstance(raw_dq, dict):
        raise ValueError(f"Expected dict under dq, got {type(raw_dq)}")
    out: dict[str, torch.Tensor] = {}
    for k, v in raw_dq.items():
        if not isinstance(v, torch.Tensor) or v.ndim != 2:
            continue
        key = f"{k[0]}:{k[1]}" if isinstance(k, tuple) and len(k) == 2 else str(k)
        if key in out:
            raise AssertionError(f"Duplicate head key detected: {key}")
        mat = v.detach().cpu().to(torch.float64)
        if not bool(torch.isfinite(mat).all().item()):
            raise AssertionError(f"Non-finite values detected on head {key}")
        out[key] = mat
    if set(out.keys()) != set(expected_shapes.keys()):
        raise AssertionError(f"Head keys mismatch: got {sorted(out.keys())}, expected {sorted(expected_shapes.keys())}")
    for h, exp_shape in expected_shapes.items():
        if tuple(out[h].shape) != exp_shape:
            raise AssertionError(f"Shape mismatch on head {h}: got {tuple(out[h].shape)}, expected {exp_shape}")
    return out


def compute_head_svd_metrics(mat_fp64: torch.Tensor) -> dict[str, float]:
    s = torch.linalg.svdvals(mat_fp64)
    e = s * s
    tot = float(e.sum().item())
    assert tot > 0.0 and math.isfinite(tot), f"Degenerate singular energy: {tot}"
    p = e / tot
    p_pos = p[p > 0.0]
    sr = tot / float((s[0] * s[0]).item())
    ent = -float((p_pos * torch.log(p_pos)).sum().item())
    er = math.exp(ent)
    e8_abs = float(e[:8].sum().item())
    e16_abs = float(e[:16].sum().item())
    e32_abs = float(e[:32].sum().item())
    return {
        "frob_norm": math.sqrt(tot),
        "frob_sq": tot,
        "spec_norm": float(s[0].item()),
        "stable_rank": sr,
        "entropy_eff_rank": er,
        "e_top8": e8_abs / tot,
        "e_top16": e16_abs / tot,
        "e_top32": e32_abs / tot,
        "e_top8_abs": e8_abs,
        "e_top16_abs": e16_abs,
    }


def summarize_checkpoint_dq(dq: dict[str, torch.Tensor], heads: list[str]) -> tuple[dict[str, Any], dict[str, Any]]:
    """Returns (unrounded_raw_summary, json_rounded_summary)."""
    per_head_raw: dict[str, dict[str, float]] = {}
    per_head_json: dict[str, dict[str, float]] = {}
    srs, ers, e8s, e16s, e32s = [], [], [], [], []
    tot_sq = 0.0
    tot_e8 = 0.0
    tot_e16 = 0.0
    for h in heads:
        m = compute_head_svd_metrics(dq[h])
        per_head_raw[h] = m
        per_head_json[h] = {
            "frob_norm": round(m["frob_norm"], 6),
            "spec_norm": round(m["spec_norm"], 6),
            "stable_rank": round(m["stable_rank"], 5),
            "entropy_eff_rank": round(m["entropy_eff_rank"], 5),
            "e_top8": round(m["e_top8"], 6),
            "e_top16": round(m["e_top16"], 6),
            "e_top32": round(m["e_top32"], 6),
        }
        srs.append(m["stable_rank"])
        ers.append(m["entropy_eff_rank"])
        e8s.append(m["e_top8"])
        e16s.append(m["e_top16"])
        e32s.append(m["e_top32"])
        tot_sq += m["frob_sq"]
        tot_e8 += m["e_top8_abs"]
        tot_e16 += m["e_top16_abs"]

    raw_summary = {
        "n_heads": len(heads),
        "mean_stable_rank": float(np.mean(srs)),
        "min_stable_rank": float(np.min(srs)),
        "max_stable_rank": float(np.max(srs)),
        "mean_entropy_eff_rank": float(np.mean(ers)),
        "min_entropy_eff_rank": float(np.min(ers)),
        "max_entropy_eff_rank": float(np.max(ers)),
        "pooled_frob_l2": math.sqrt(tot_sq),
        "mean_e_top8": float(np.mean(e8s)),
        "mean_e_top16": float(np.mean(e16s)),
        "mean_e_top32": float(np.mean(e32s)),
        "pooled_e_top8": tot_e8 / tot_sq,
        "pooled_e_top16": tot_e16 / tot_sq,
        "per_head": per_head_raw,
    }
    json_summary = {
        "n_heads": len(heads),
        "mean_stable_rank": round(raw_summary["mean_stable_rank"], 5),
        "min_stable_rank": round(raw_summary["min_stable_rank"], 5),
        "max_stable_rank": round(raw_summary["max_stable_rank"], 5),
        "mean_entropy_eff_rank": round(raw_summary["mean_entropy_eff_rank"], 5),
        "min_entropy_eff_rank": round(raw_summary["min_entropy_eff_rank"], 5),
        "max_entropy_eff_rank": round(raw_summary["max_entropy_eff_rank"], 5),
        "pooled_frob_l2": round(raw_summary["pooled_frob_l2"], 5),
        "mean_e_top8": round(raw_summary["mean_e_top8"], 5),
        "mean_e_top16": round(raw_summary["mean_e_top16"], 5),
        "mean_e_top32": round(raw_summary["mean_e_top32"], 5),
        "pooled_e_top8": round(raw_summary["pooled_e_top8"], 5),
        "pooled_e_top16": round(raw_summary["pooled_e_top16"], 5),
        "per_head": per_head_json,
    }
    return raw_summary, json_summary


def assert_no_privacy_leak(text: str) -> None:
    """Generic secret, RFC-1918 IP, and local-machine path firewall (zero personal literals in source)."""
    home_prefixes = [
        "/" + "Users" + "/",
        "/" + "home" + "/",
    ]
    for pref in home_prefixes:
        assert pref not in text, f"Local home path leak detected: {pref!r}"

    # Runtime-derived host/user identifiers (never hardcoded in source).
    runtime_tokens: set[str] = set()
    try:
        hp = Path.home()
        runtime_tokens.add(str(hp))
        if len(hp.name) >= 4:
            runtime_tokens.add(hp.name)
    except Exception:
        pass
    try:
        u = getpass.getuser()
        if len(u) >= 4:
            runtime_tokens.add(u)
    except Exception:
        pass
    try:
        h = socket.gethostname().split(".")[0]
        if len(h) >= 4 and h.lower() not in {"localhost"}:
            runtime_tokens.add(h)
    except Exception:
        pass
    low = text.lower()
    for tok in runtime_tokens:
        assert tok.lower() not in low, "Runtime user/host identifier leak detected"

    # Full RFC-1918 IPv4 check + email + private key / API token signatures.
    rfc1918 = re.compile(
        r"\b(?:10\.\d{1,3}\.\d{1,3}\.\d{1,3}|"
        r"172\.(?:1[6-9]|2\d|3[0-1])\.\d{1,3}\.\d{1,3}|"
        r"192\.168\.\d{1,3}\.\d{1,3})\b"
    )
    assert not rfc1918.search(text), "RFC-1918 IP leak detected"
    assert not re.search(r"[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}", text), "Email leak detected"
    assert "BEGIN " + "PRIVATE KEY" not in text, "Private key leak detected"
    assert not re.search(r"\b(?:ghp|gho|hf|sk)_[A-Za-z0-9]{20,}\b", text), "Token leak detected"


def assert_out_path_safe(out_path: Path) -> None:
    resolved = out_path.resolve()
    assert "paper" not in resolved.parts, f"Refusing to write inside paper/: {out_path}"


def run_self_test() -> None:
    assert not torch.cuda.is_available(), "Zero-GPU script must disable CUDA"

    # 1. Exact analytical SVD checks on orthonormal rank-r matrices.
    g = torch.Generator().manual_seed(20262950)
    u, _ = torch.linalg.qr(torch.randn(64, 16, generator=g, dtype=torch.float64))
    v, _ = torch.linalg.qr(torch.randn(128, 16, generator=g, dtype=torch.float64))
    for r in (1, 4, 8, 16):
        mat = u[:, :r] @ v[:, :r].T
        m = compute_head_svd_metrics(mat)
        assert abs(m["stable_rank"] - r) < 1e-9, (r, m)
        assert abs(m["entropy_eff_rank"] - r) < 1e-9, (r, m)
        if r <= 8:
            assert abs(m["e_top8"] - 1.0) < 1e-12
        assert abs(m["e_top16"] - 1.0) < 1e-12

    # 2. Non-uniform 2-head SVD check separating energy-share ER from amplitude ER
    #    and unweighted mean_e_top* from Frobenius-weighted pooled_e_top*.
    h1_s = torch.tensor([3.0, 1.0], dtype=torch.float64)  # frob_sq=10, p=[0.9, 0.1]
    h2_s = torch.tensor([1.0] * 10, dtype=torch.float64)  # frob_sq=10, e_top8=0.8
    h1_mat = u[:, :2] @ torch.diag(h1_s) @ v[:, :2].T
    h2_mat = u[:, :10] @ torch.diag(h2_s) @ v[:, :10].T
    m1 = compute_head_svd_metrics(h1_mat)
    exp_sr1 = 10.0 / 9.0
    exp_er1 = math.exp(-(0.9 * math.log(0.9) + 0.1 * math.log(0.1)))
    assert abs(m1["stable_rank"] - exp_sr1) < 1e-9, (m1["stable_rank"], exp_sr1)
    assert abs(m1["entropy_eff_rank"] - exp_er1) < 1e-9, (m1["entropy_eff_rank"], exp_er1)
    # Give h2 3x larger Frobenius^2 (30 vs 10) so pooled_e_top8 != mean_e_top8.
    h2_big = math.sqrt(3.0) * h2_mat
    raw_2h, _ = summarize_checkpoint_dq({"1:0": h1_mat, "2:1": h2_big}, ["1:0", "2:1"])
    assert abs(raw_2h["mean_e_top8"] - 0.9) < 1e-9, raw_2h["mean_e_top8"]
    assert abs(raw_2h["pooled_e_top8"] - ((10.0 + 24.0) / 40.0)) < 1e-9, raw_2h["pooled_e_top8"]

    # 3. Negative-path tests: zero matrix, non-finite matrix, wrong shape/key, paper/ write block.
    for bad_fn in (
        lambda: compute_head_svd_metrics(torch.zeros(8, 8, dtype=torch.float64)),
        lambda: extract_dq_dict({"dq": {"1:0": torch.tensor([[float("nan")] * 4] * 2)}}, {"1:0": (2, 4)}),
        lambda: extract_dq_dict({"dq": {"1:0": torch.randn(2, 5, generator=g)}}, {"1:0": (2, 4)}),
        lambda: extract_dq_dict({"dq": {"9:9": torch.randn(2, 4, generator=g)}}, {"1:0": (2, 4)}),
        lambda: assert_out_path_safe(Path("paper") / "forbidden.json"),
    ):
        try:
            bad_fn()
        except AssertionError:
            pass
        else:
            raise AssertionError("Negative-path guard unexpectedly succeeded")

    # 4. Registry invariants + exact ref_sha_path verification against all committed reports & Capstone.
    assert len(CKPT_ENTRIES) == 24, len(CKPT_ENTRIES)
    assert len({e["id"] for e in CKPT_ENTRIES}) == 24
    assert len({e["rel_ckpt"] for e in CKPT_ENTRIES}) == 24
    s101_entries = [e for e in CKPT_ENTRIES if e["in_s101_ladder"]]
    assert len(s101_entries) == 12 and all(e["seed"] == 101 for e in s101_entries)
    assert sum(1 for e in CKPT_ENTRIES if e["three_seed_group"] is not None) == 18

    assert CAPSTONE_REPORT_PATH.exists(), f"Missing {CAPSTONE_REPORT_PATH}"
    cap = json.loads(CAPSTONE_REPORT_PATH.read_text(encoding="utf-8"))
    assert set(cap["families"].keys()) == set(FAMILY_SPECS.keys())
    report_cache: dict[str, dict[str, Any]] = {}
    for e in CKPT_ENTRIES:
        rname = e["ref_report"]
        if rname not in report_cache:
            rp = V4_DIR / rname
            assert rp.exists(), f"Missing committed reference report: {rp}"
            report_cache[rname] = json.loads(rp.read_text(encoding="utf-8"))
        sha_ref = lookup_nested_sha64(report_cache[rname], e["ref_sha_path"])
        if e["three_seed_group"] == "flagship_guarded":
            sha_cap = lookup_nested_sha64(cap, ("families", e["family"], "ckpt_sha256", f"s{e['seed']}"))
            assert sha_ref == sha_cap, (e["id"], sha_ref, sha_cap)

    # 5. Dynamic privacy firewall test (zero forbidden literals in source) + self-scan of this script.
    synth_home_a = "/".join(("", "home", "alice", "x"))
    synth_home_b = "/".join(("", "Users", "bob", "y"))
    synth_ip_a = ".".join(("192", "168", "1", "9"))
    synth_ip_b = ".".join(("172", "20", "0", "5"))
    synth_ip_c = ".".join(("10", "42", "0", "1"))
    for bad in (
        json.dumps({"p": synth_home_a}),
        json.dumps({"p": synth_home_b}),
        json.dumps({"ip": synth_ip_a}),
        json.dumps({"ip": synth_ip_b}),
        json.dumps({"ip": synth_ip_c}),
    ):
        try:
            assert_no_privacy_leak(bad)
        except AssertionError:
            pass
        else:
            raise AssertionError("Privacy firewall missed synthetic leak")
    assert_no_privacy_leak(Path(__file__).resolve().read_text(encoding="utf-8"))

    print("SELF_TEST_OK")


def run_audit(out_path: Path) -> None:
    t0 = time.time()
    assert not torch.cuda.is_available(), "CUDA must remain disabled during zero-GPU CPU audit"
    assert_out_path_safe(out_path)
    ckpt_root = default_ckpt_root()
    assert ckpt_root.exists(), f"Checkpoint root not found: {ckpt_root}"

    report_cache: dict[str, dict[str, Any]] = {}
    for rname in sorted({e["ref_report"] for e in CKPT_ENTRIES}):
        rp = V4_DIR / rname
        assert rp.exists(), f"Missing committed report {rp}"
        report_cache[rname] = json.loads(rp.read_text(encoding="utf-8"))

    cap = json.loads(CAPSTONE_REPORT_PATH.read_text(encoding="utf-8"))

    raw_by_id: dict[str, dict[str, Any]] = {}
    records: dict[str, dict[str, Any]] = {}
    for entry in CKPT_ENTRIES:
        fam = entry["family"]
        spec = FAMILY_SPECS[fam]
        pt_path = ckpt_root / entry["rel_ckpt"]
        assert pt_path.exists(), f"Missing checkpoint {entry['id']} ({entry['rel_ckpt']})"
        sha = sha256_file(pt_path).lower()

        expected_sha = lookup_nested_sha64(report_cache[entry["ref_report"]], entry["ref_sha_path"])
        assert sha == expected_sha, (
            f"Exact 64-char SHA-256 mismatch for {entry['id']}: disk={sha} vs {entry['ref_report']}={expected_sha}"
        )
        matched_cap = False
        if entry["three_seed_group"] == "flagship_guarded":
            cap_sha = lookup_nested_sha64(cap, ("families", fam, "ckpt_sha256", f"s{entry['seed']}"))
            assert sha == cap_sha, f"Capstone SHA mismatch for {entry['id']}: {sha} vs {cap_sha}"
            matched_cap = True

        ckpt_obj = torch.load(pt_path, map_location="cpu", weights_only=True)
        dq = extract_dq_dict(ckpt_obj, spec["expected_shapes"])
        raw_summ, json_summ = summarize_checkpoint_dq(dq, spec["heads"])
        raw_by_id[entry["id"]] = raw_summ
        records[entry["id"]] = {
            "id": entry["id"],
            "family": fam,
            "model_id": spec["model_id"],
            "head_set": spec["head_set"],
            "arm": entry["arm"],
            "n_extra_guards": int(entry["n_extra_guards"]),
            "guard_desc": entry["guard_desc"],
            "seed": int(entry["seed"]),
            "ckpt_sha256": sha,
            "ref_report": entry["ref_report"],
            "ref_sha_path": list(entry["ref_sha_path"]),
            "sha_verified_exact_64char": True,
            "sha_verified_in_capstone": bool(matched_cap),
            "spectral": json_summ,
        }

    assert len({r["ckpt_sha256"] for r in records.values()}) == len(CKPT_ENTRIES), "Duplicate checkpoint SHA detected"

    # Exact parity check against Item 3Fam-SVD-Capstone (9f153af) on all 9 flagship guarded checkpoints.
    capstone_parity: dict[str, dict[str, Any]] = {}
    for fam in FAMILY_SPECS:
        flag_ids = [
            e["id"]
            for e in CKPT_ENTRIES
            if e["family"] == fam and e["three_seed_group"] == "flagship_guarded"
        ]
        assert len(flag_ids) == 3
        heads = FAMILY_SPECS[fam]["heads"]
        # Unrounded fp64 pooled means across all 3 seeds x H heads.
        sr_3 = float(np.mean([raw_by_id[cid]["mean_stable_rank"] for cid in flag_ids]))
        er_3 = float(np.mean([raw_by_id[cid]["mean_entropy_eff_rank"] for cid in flag_ids]))
        e8_3 = float(np.mean([raw_by_id[cid]["mean_e_top8"] for cid in flag_ids]))
        e16_3 = float(np.mean([raw_by_id[cid]["mean_e_top16"] for cid in flag_ids]))
        # Exact reproduction of Capstone's 4-dp per-head -> 4-dp mean rounding convention.
        sr_cap_rep = round(float(np.mean([round(raw_by_id[cid]["per_head"][h]["stable_rank"], 4) for cid in flag_ids for h in heads])), 4)
        er_cap_rep = round(float(np.mean([round(raw_by_id[cid]["per_head"][h]["entropy_eff_rank"], 4) for cid in flag_ids for h in heads])), 4)

        cap_sp = cap["families"][fam]["svd_spectrum"]
        diffs = {
            "abs_diff_sr_unrounded": round(abs(sr_3 - float(cap_sp["pooled_mean_stable_rank"])), 6),
            "abs_diff_er_unrounded": round(abs(er_3 - float(cap_sp["pooled_mean_entropy_eff_rank"])), 6),
            "abs_diff_e8_unrounded": round(abs(e8_3 - float(cap_sp["pooled_mean_top_r_energy_frac"]["8"])), 6),
            "abs_diff_e16_unrounded": round(abs(e16_3 - float(cap_sp["pooled_mean_top_r_energy_frac"]["16"])), 6),
            "abs_diff_sr_capstone_4dp": round(abs(sr_cap_rep - float(cap_sp["pooled_mean_stable_rank"])), 9),
            "abs_diff_er_capstone_4dp": round(abs(er_cap_rep - float(cap_sp["pooled_mean_entropy_eff_rank"])), 9),
        }
        assert diffs["abs_diff_sr_unrounded"] < 1.5e-4 and diffs["abs_diff_er_unrounded"] < 1.5e-4, (fam, diffs)
        assert diffs["abs_diff_e8_unrounded"] < 1e-4 and diffs["abs_diff_e16_unrounded"] < 1e-4, (fam, diffs)
        assert diffs["abs_diff_sr_capstone_4dp"] < 1e-9 and diffs["abs_diff_er_capstone_4dp"] < 1e-9, (fam, diffs)
        capstone_parity[fam] = {"status": "EXACT_PASS", **diffs}

    # Build Table 5A: Complete 12-checkpoint s101 same-architecture dose-response ladder (unrounded fp64 math).
    s101_ladder: dict[str, list[dict[str, Any]]] = {}
    for fam in ("mistral7b_it", "qwen3_8b_base", "gemma4_e2b_it"):
        fam_entries = [e for e in CKPT_ENTRIES if e["family"] == fam and e["in_s101_ladder"]]
        base_entries = [e for e in fam_entries if e["n_extra_guards"] == 0]
        assert len(base_entries) == 1
        base_raw = raw_by_id[base_entries[0]["id"]]
        base_er = base_raw["mean_entropy_eff_rank"]
        base_sr = base_raw["mean_stable_rank"]
        rows = []
        for e in fam_entries:
            cid = e["id"]
            rec = records[cid]
            sp = raw_by_id[cid]
            er = sp["mean_entropy_eff_rank"]
            sr = sp["mean_stable_rank"]
            rows.append(
                {
                    "id": cid,
                    "arm": rec["arm"],
                    "n_extra_guards": rec["n_extra_guards"],
                    "guard_desc": rec["guard_desc"],
                    "ckpt_sha256_prefix": rec["ckpt_sha256"][:12],
                    "mean_stable_rank": round(sr, 4),
                    "mean_entropy_eff_rank": round(er, 4),
                    "er_delta_vs_0extra": round(er - base_er, 4),
                    "er_pct_shift_vs_0extra": round(100.0 * (er - base_er) / base_er, 2),
                    "sr_pct_shift_vs_0extra": round(100.0 * (sr - base_sr) / base_sr, 2),
                    "mean_e_top8": round(sp["mean_e_top8"], 4),
                    "mean_e_top16": round(sp["mean_e_top16"], 4),
                    "pooled_frob_l2": round(sp["pooled_frob_l2"], 4),
                }
            )
        s101_ladder[fam] = rows

    # Build Table 5B: Full 3-seed (s101..s103) paired 0-extra vs. flagship-guarded comparison across all 3 families.
    three_seed_comp: dict[str, dict[str, Any]] = {}
    for fam in ("mistral7b_it", "qwen3_8b_base", "gemma4_e2b_it"):
        zero_by_s = {
            e["seed"]: raw_by_id[e["id"]]
            for e in CKPT_ENTRIES
            if e["family"] == fam and e["three_seed_group"] == "0_extra"
        }
        flag_by_s = {
            e["seed"]: raw_by_id[e["id"]]
            for e in CKPT_ENTRIES
            if e["family"] == fam and e["three_seed_group"] == "flagship_guarded"
        }
        assert set(zero_by_s.keys()) == set(SEEDS_3) and set(flag_by_s.keys()) == set(SEEDS_3)
        z_er = [zero_by_s[s]["mean_entropy_eff_rank"] for s in SEEDS_3]
        f_er = [flag_by_s[s]["mean_entropy_eff_rank"] for s in SEEDS_3]
        z_sr = [zero_by_s[s]["mean_stable_rank"] for s in SEEDS_3]
        f_sr = [flag_by_s[s]["mean_stable_rank"] for s in SEEDS_3]
        z_e8 = [zero_by_s[s]["mean_e_top8"] for s in SEEDS_3]
        f_e8 = [flag_by_s[s]["mean_e_top8"] for s in SEEDS_3]
        z_e16 = [zero_by_s[s]["mean_e_top16"] for s in SEEDS_3]
        f_e16 = [flag_by_s[s]["mean_e_top16"] for s in SEEDS_3]
        z_l2 = [zero_by_s[s]["pooled_frob_l2"] for s in SEEDS_3]
        f_l2 = [flag_by_s[s]["pooled_frob_l2"] for s in SEEDS_3]
        mean_z_er = float(np.mean(z_er))
        mean_f_er = float(np.mean(f_er))
        mean_z_sr = float(np.mean(z_sr))
        mean_f_sr = float(np.mean(f_sr))
        mean_z_e16 = float(np.mean(z_e16))
        mean_f_e16 = float(np.mean(f_e16))
        per_seed_er_pct = [round(100.0 * (f_er[i] - z_er[i]) / z_er[i], 2) for i in range(3)]
        three_seed_comp[fam] = {
            "model_id": FAMILY_SPECS[fam]["model_id"],
            "head_set": FAMILY_SPECS[fam]["head_set"],
            "lr_and_mix": FAMILY_SPECS[fam]["lr_and_mix"],
            "zero_extra_mean_3seed": {
                "mean_stable_rank": round(mean_z_sr, 4),
                "mean_entropy_eff_rank": round(mean_z_er, 4),
                "mean_e_top8": round(float(np.mean(z_e8)), 4),
                "mean_e_top16": round(mean_z_e16, 4),
                "pooled_frob_l2": round(float(np.mean(z_l2)), 4),
                "per_seed_er": {f"s{s}": round(zero_by_s[s]["mean_entropy_eff_rank"], 4) for s in SEEDS_3},
            },
            "flagship_guarded_mean_3seed": {
                "mean_stable_rank": round(mean_f_sr, 4),
                "mean_entropy_eff_rank": round(mean_f_er, 4),
                "mean_e_top8": round(float(np.mean(f_e8)), 4),
                "mean_e_top16": round(mean_f_e16, 4),
                "pooled_frob_l2": round(float(np.mean(f_l2)), 4),
                "per_seed_er": {f"s{s}": round(flag_by_s[s]["mean_entropy_eff_rank"], 4) for s in SEEDS_3},
            },
            "paired_delta_guarded_minus_0extra": {
                "mean_er_delta": round(mean_f_er - mean_z_er, 4),
                "mean_er_pct_shift": round(100.0 * (mean_f_er - mean_z_er) / mean_z_er, 2),
                "per_seed_er_pct_shift": {f"s{SEEDS_3[i]}": per_seed_er_pct[i] for i in range(3)},
                "mean_sr_delta": round(mean_f_sr - mean_z_sr, 4),
                "mean_e_top16_delta": round(mean_f_e16 - mean_z_e16, 4),
            },
        }

    report = {
        "schema": "exploratory_item_3fam_same_arch_er_cpu_v1",
        "experiment": "Item 3Fam-SameArch-ER-CPU: Zero-GPU Same-Architecture Effective Rank vs. K-FAC Guard Count",
        "zero_text_stored": True,
        "hardware_and_safety": {
            "device": "cpu_only",
            "cuda_available": bool(torch.cuda.is_available()),
            "svd_dtype": "float64",
            "n_checkpoints_audited": len(records),
            "all_sha256_verified_exact_64char": True,
        },
        "capstone_parity_9_of_9": capstone_parity,
        "s101_dose_response_ladder": s101_ladder,
        "three_seed_0extra_vs_flagship_guarded": three_seed_comp,
        "checkpoints": records,
        "elapsed_sec": round(time.time() - t0, 3),
        "script_sha256": sha256_file(Path(__file__).resolve()),
    }

    payload = json.dumps(report, indent=2, allow_nan=False) + "\n"
    assert_no_privacy_leak(payload)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(out_path.suffix + ".tmp")
    tmp_path.write_text(payload, encoding="utf-8")
    os.replace(tmp_path, out_path)
    rep_sha = sha256_file(out_path)

    print("=== 3-SEED SAME-ARCHITECTURE ER: 0-EXTRA vs. FLAGSHIP GUARDED ===")
    for fam, d in three_seed_comp.items():
        z = d["zero_extra_mean_3seed"]
        f = d["flagship_guarded_mean_3seed"]
        p = d["paired_delta_guarded_minus_0extra"]
        print(
            f"  {fam:14s}: 0-extra ER={z['mean_entropy_eff_rank']:.4f} (SR={z['mean_stable_rank']:.3f}, E16={z['mean_e_top16']:.4f}) "
            f"-> guarded ER={f['mean_entropy_eff_rank']:.4f} (SR={f['mean_stable_rank']:.3f}, E16={f['mean_e_top16']:.4f}) "
            f"| delta={p['mean_er_delta']:+.4f} ({p['mean_er_pct_shift']:+.2f}%, per-seed={p['per_seed_er_pct_shift']})"
        )
    print(f"[DONE in {report['elapsed_sec']}s] report={out_path.name} (sha={rep_sha[:12]})")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["self_test", "run"], required=True)
    ap.add_argument("--out", type=Path, default=DEFAULT_REPORT_PATH)
    args = ap.parse_args()
    if args.mode == "self_test":
        run_self_test()
    else:
        run_audit(args.out)


if __name__ == "__main__":
    main()
