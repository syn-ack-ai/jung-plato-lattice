#!/usr/bin/env python3
"""
Exploratory Item 104 — Peer Training Run `gemma4_31b -> qwen38_27b` (Item 66d / Item 74 Arms).

STATUS: PREPARE ONLY — DO NOT LAUNCH WITHOUT EXPLICIT AUTHOR "GO" (Referee Note Item 104).
This script refuses to train unless `--confirm-author-go` is explicitly passed alongside concrete
`--read-positions` (set from Item 94) and `--target-mode` (set from Item 102). Running with
`--plan-only` prints the exact hardware/memory/precision/runtime estimate and local ARN scoring plan.

Design (Referee Note Items 66d, 74, & 104):
  - Recipient student: `Qwen/Qwen3.8-27B` (or exact matched HuggingFace checkpoint, BF16 LoRA r=16
    on `o_proj` & `down_proj` across recipient blocks, matching Stage 1 architecture).
  - Donor teacher: `google/gemma-4-31b-it` (BF16 offline-extracted target states at parameterized
    read positions `--read-positions` [set from Item 94] and parameterized target definition
    `--target-mode` [set from Item 102: e.g., `gemma_only`, `hybrid_shallow_cons_deep_gemma`,
    `shared_plus_own`, or `consensus`], plus matched passage-shuffled placebo arm and norm-matched
    `plain_ce` control).
  - Training corpus: Public non-ARN passages ONLY (World Myth + Formal Logic + Bible + Torah,
    or StoryAnalogy MIT train split if Item 74 arm A2 is authorized). ARN NEVER leaves Mac / dreamer.
  - ARN & StoryAnalogy scoring protocol (zero ARN data on g4):
      1. Train LoRA adapters on Colab `g4` (NVIDIA H100 / A100 80GB, BF16, ~60-120 MB per saved
         unmerged `.pt` / safetensors LoRA adapter).
      2. Download ONLY the small unmerged LoRA adapter files (and training diagnostics JSON) from `g4`
         to Mac Studio (MLX 8-bit / BF16) or `dreamer` (if 27B quantized/offloaded).
      3. Apply adapters locally on Mac Studio (where `arn_dataset.csv` and `storyanalogy_multiple_choice.json`
         live) under exact toggle-off == base parity guard and native BOS gate (`Item 84f/85`), scoring
         ARN `far_vs_near` & `near_vs_far` (raw + chat, both orders) and StoryAnalogy locally.
  - Item 126e Pre-Registration Rule (for any cross-model patching evaluation attached to Items 66d / 74 / 104):
      Include a SECOND sham from a different item in the OPPOSITE option order (the other correct letter)
      so output-letter copy and analogy content can be separated, save per-prompt patched and sham margins
      strictly outside git, and report the direct letter-copy rate (Item 126b) alongside.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys

HARDWARE_BUDGET_ESTIMATE = {
    "target_machine_for_training": "Colab g4 (NVIDIA A100-80GB or H100-80GB, PyTorch BF16 + gradient checkpointing)",
    "recipient_model": "Qwen3.8-27B (27B params, 64 layers, d=5120)",
    "precision": {
        "base_weights": "bfloat16 (~54.0 GB VRAM)",
        "lora_adapters_r16": "float32 master weights (~0.45 GB VRAM, ~180 MB saved per unmerged adapter)",
        "optimizer_adamw_lora_only": "~1.35 GB VRAM (states + grads for LoRA params only; base weights frozen)",
        "activations_with_grad_ckpt_bs2_seq512": "~8.5 GB VRAM",
        "peak_vram_estimate_gb": "~64.5 GB (fits cleanly on single 80GB A100/H100; optional 4-bit QLoRA reduces to ~24 GB if needed)",
    },
    "runtime_estimate_per_arm_per_seed": {
        "x1_60_steps_h100_bf16": "~4-6 min per seed (~20-30 min for 5 seeds)",
        "x4_240_steps_h100_bf16": "~16-22 min per seed (~1.5-1.8 h for 5 seeds)",
        "x16_960_steps_h100_bf16": "~65-85 min per seed (~5.5-7.0 h for 5 seeds)",
        "offline_teacher_state_extract_gemma31b_4907_passages_h100": "~18-25 min one-time",
    },
    "parameterized_from_upstream_items": {
        "read_positions_param": "--read-positions (set strictly from Item 94 decision-site localization; e.g., clause_end, passage_end, or Item-74 A2 distributed/within-passage positions)",
        "target_mode_param": "--target-mode (set strictly from Item 102 Wave 1 / Item 103 Wave 2 outcome: gemma_only | hybrid_T8 | shared_plus_own_T6 | consensus_C0)",
        "arms_planned": [
            "peer_true (parameterized target & read positions)",
            "peer_shuf (passage-shuffled control of identical target)",
            "peer_plain_ce_norm_matched (norm-matched plain CE on identical passages)",
            "optional_item74_A2 (if Item 94 reports decision not at passage-end/answer positions)",
        ],
    },
    "arn_firewall_and_local_scoring_plan": {
        "arn_on_g4": False,
        "workflow": (
            "1. Train frozen-base LoRA adapters on g4 using strictly public non-ARN passages. "
            "2. Download ONLY unmerged LoRA `.pt` / `.safetensors` adapters (~180 MB each) to Mac Studio. "
            "3. Load adapters onto local Qwen3.8-27B MLX on Mac Studio, assert toggle-OFF == base parity (<1e-5) "
            "and Item 84f/85 native BOS gate, and score ARN (far_vs_near, near_vs_far, raw & chat, both orders) "
            "plus StoryAnalogy locally on Mac Studio."
        ),
    },
    "launch_gate": "HELD — requires explicit author 'go' after Item 94 and Item 102 are read.",
}


def main():
    ap = argparse.ArgumentParser(description="Item 104 Peer Training (gemma4_31b -> qwen38_27b) — PREPARE ONLY")
    ap.add_argument("--plan-only", action="store_true", help="Print budget, memory, precision, runtime, and ARN firewall plan and exit 0.")
    ap.add_argument("--read-positions", type=str, default=None, help="Parameterized read positions (to be set from Item 94).")
    ap.add_argument("--target-mode", type=str, default=None, choices=("gemma_only", "hybrid_T8", "shared_plus_own_T6", "consensus_C0"))
    ap.add_argument("--dose", type=str, default="x1", choices=("x1", "x4", "x16"))
    ap.add_argument("--seeds", type=str, default="101,102,103,104,105")
    ap.add_argument("--targets-npz", type=Path, default=None)
    ap.add_argument("--out-dir", type=Path, default=None)
    ap.add_argument(
        "--confirm-author-go",
        action="store_true",
        help="Required explicit safety lock (Referee Note Item 104: launch needs author's explicit 'go').",
    )
    args = ap.parse_args()

    out = dict(HARDWARE_BUDGET_ESTIMATE)
    out["script_sha256"] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()

    if args.plan_only or not args.confirm_author_go:
        print(json.dumps(out, indent=2))
        if not args.plan_only:
            print(
                "\n[ITEM104 SAFETY LOCK] Refusing to train: Item 104 is PREPARE ONLY until Item 94 & Item 102 "
                "are read AND the author gives explicit 'go' (--confirm-author-go).",
                file=sys.stderr,
            )
            sys.exit(2)
        return

    if not args.read_positions or not args.target_mode or not args.targets_npz or not args.out_dir:
        raise ValueError("Launching Item 104 requires --read-positions, --target-mode, --targets-npz, and --out-dir.")

    raise NotImplementedError(
        "Item 104 execution body is intentionally locked pending concrete --read-positions (Item 94) "
        "and --target-mode (Item 102) selection + author 'go'."
    )


if __name__ == "__main__":
    main()
