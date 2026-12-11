#!/usr/bin/env python3
"""Shared-Load Orchestrator for `partb1` Blackwell G4 (`07:25 PT` Section 5 Steps 2 & 3):
Loads `google/gemma-4-31B` (`62.55 GB` bf16) ONCE, runs:
  (Step 2) `run_exploratory_item164_step1_redo_cuda.py` (Item 164 Step 1 Redo, R0..R3 + >20% empty stop gate)
  (Step 3) `run_exploratory_item165_stageA_second_pass_cuda.py` (Item 165 Stage A Second Pass, amended per Section 6:
           reuses the exact loaded `Gemma-31B` for extraction, frees it, then extracts Llama/Mistral/Qwen3 and
           computes Rows 1, 1p, 2, 3a, 3b, 3d, 3e_ridge, 4, 5, 7, and Entry 30b fitted forecast mixture).
"""
from __future__ import annotations

import argparse
import gc
import os
from pathlib import Path
import sys
import time

import torch

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import extract_partb_108_109_110_111_113b_cuda as PB
import run_exploratory_item164_step1_redo_cuda as I164R
import run_exploratory_item165_stageA_second_pass_cuda as I165S2


def _self_test() -> None:
    I164R.run_self_test()
    I165S2._self_test_cpu()
    assert callable(I164R.run_redo_core)
    assert callable(I165S2.run_second_pass_core)
    assert callable(PB._load_model_bf16)
    print("SHARED_31B_ORCHESTRATOR_SELF_TEST_OK")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--arn-csv", type=Path, default=None)
    ap.add_argument("--out164-npz", type=Path, default=None)
    ap.add_argument("--out164-json", type=Path, default=None)
    ap.add_argument("--gen-batch-size", type=int, default=16)
    ap.add_argument("--segs-json", type=Path, default=None)
    ap.add_argument("--work165-dir", type=Path, default=None)
    ap.add_argument("--out165-json", type=Path, default=None)
    ap.add_argument("--batch165-size", type=int, default=8)
    ap.add_argument("--codec-steps", type=int, default=1200)
    args = ap.parse_args()

    if args.self_test:
        _self_test()
        return

    for k in ("arn_csv", "out164_npz", "out164_json", "segs_json", "work165_dir", "out165_json"):
        assert getattr(args, k) is not None, f"Missing required --{k.replace('_', '-')}"

    t0 = time.time()
    hf_token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    print(f"[SHARED_31B] Loading {I164R.TEACHER_HF_ID} ONCE in bfloat16 for Item 164 Redo + Item 165 Second Pass...", flush=True)
    model, tok, rev_sha = PB._load_model_bf16(I164R.TEACHER_HF_ID, hf_token=hf_token)
    print(f"[SHARED_31B] Loaded rev={rev_sha[:12]} in {time.time()-t0:.1f}s", flush=True)

    print("[SHARED_31B] === STEP 2: Item 164 Step 1 REDONE ===", flush=True)
    rep164 = I164R.run_redo_core(
        arn_csv=args.arn_csv,
        out_npz=args.out164_npz,
        out_json=args.out164_json,
        gen_batch_size=args.gen_batch_size,
        preloaded=(model, tok, rev_sha),
    )
    print(f"[SHARED_31B] STEP 2 DONE status={rep164['status']}", flush=True)
    gc.collect()
    torch.cuda.empty_cache()

    print("[SHARED_31B] === STEP 3: Item 165 Stage A Second Pass (Amended Section 6, reusing loaded 31B) ===", flush=True)
    gemma_box = [model, tok, rev_sha]
    del model, tok  # drop parent frame refs so I165S2 frees all 62.5 GB VRAM right after Gemma extraction!
    rep165 = I165S2.run_second_pass_core(
        segs_json=args.segs_json,
        work_dir=args.work165_dir,
        out_json=args.out165_json,
        batch_size=args.batch165_size,
        codec_steps=args.codec_steps,
        preloaded_gemma_box=gemma_box,
    )
    print(f"[SHARED_31B] STEP 3 DONE status={rep165['status']} total_elapsed={time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
