#!/usr/bin/env python3
"""
Pre-Committed Exploratory LR-Matched KD Control for Pillar 3 Scale-Up
(Author's Reply 2026-12-03 ~15:48 PT, Point 3; Deviation 3).

STATUS: EXPLORATORY_TRAINING_APPROVED (PRE-COMMITTED STRICTLY BEFORE RUNNING).
Zero edits to frozen `run_scaleup_pillar3_cuda.py` or `score_scaleup_vault.py`, and zero
overwrites of registered `scaleup_*.json` outputs.

Motivation:
  At equalized `val_500` tuning (`scaleup_val500_tuning.json`), `kd_plus_consensus` selected
  `lr = 0.00075`, whereas `qwen8b_logit_kd` and `kd_plus_within_pos_shuffled` selected
  `lr = 0.0015` (and exhibited higher cross-seed variance at `S = 5k..10k`). To isolate the
  scaffold effect from the learning-rate difference, this script trains:
    - `qwen8b_logit_kd` at `lr = 0.00075`, `S = 5,000`, seeds `101..105`
    - `kd_plus_within_pos_shuffled` at `lr = 0.00075`, `S = 5,000`, seeds `101..105`
  using the exact `alpha` (`0.5`), `temp` (`1.0`), RNG seeding, chunked KD, and FP32 vault
  evaluations (`fresh_code_vault_1000`, `code_eval_399`) of `run_scaleup_pillar3_cuda.py`.

Locked Reading (Referee's; Author can strike):
  `"the kd_plus_consensus gain is not an LR artifact"` ONLY IF `kd_plus_consensus`
  (`S = 5,000`, `lr = 0.00075`, seeds `101..105`) beats BOTH LR-matched arms
  (`qwen8b_logit_kd @ lr=0.00075` and `kd_plus_within_pos_shuffled @ lr=0.00075`)
  by `<= -0.05` nats on `fresh_code_vault_1000` (`best_val_ckpt`, with `final_ckpt` and
  `code_eval_399` reported alongside) with the paired 5-seed 95% `t`-CI (`df = 4`)
  strictly below `0`.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
import time
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import score_scaleup_vault as sv

TARGET_LR = 0.00075
TARGET_STEPS = 5000
SEEDS = [101, 102, 103, 104, 105]
CONTROL_ARMS = ["qwen8b_logit_kd", "kd_plus_within_pos_shuffled"]
LOCKED_MARGIN_NATS = -0.05
LOCKED_VERDICT_PASS = "the kd_plus_consensus gain is not an LR artifact"
LOCKED_VERDICT_FAIL = "NOT_MET_LR_ARTIFACT_NOT_RULED_OUT"


def _sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def _summarize_runs(runs: List[Dict[str, Any]]) -> Dict[str, Any]:
    out: Dict[str, Any] = {"n_seeds": len(runs)}
    for ckpt in ("best_val_ckpt", "final_ckpt"):
        if ckpt not in runs[0]:
            continue
        out[ckpt] = {}
        for split in ("fresh_code_vault_1000", "code_eval_399"):
            if split in runs[0][ckpt] and runs[0][ckpt][split] is not None:
                vals = np.array([float(r[ckpt][split]["nll"]) for r in runs], dtype=np.float64)
                out[ckpt][split] = {
                    "mean": round(float(vals.mean()), 6),
                    "sd": round(float(vals.std(ddof=1)), 6) if len(vals) > 1 else 0.0,
                    "per_seed": [round(float(x), 6) for x in vals.tolist()],
                }
    if "train_gpu_sec" in runs[0]:
        ts = np.array([float(r["train_gpu_sec"]) for r in runs], dtype=np.float64)
        out["mean_train_gpu_sec"] = round(float(ts.mean()), 2)
    return out


def _evaluate_locked_reading(
    c_vs_kd: Dict[str, Any],
    c_vs_kd_shuf: Dict[str, Any],
    margin_nats: float = LOCKED_MARGIN_NATS,
) -> Dict[str, Any]:
    beats_kd_margin = bool(float(c_vs_kd["diff_mean"]) <= float(margin_nats))
    beats_kd_tci = bool(float(c_vs_kd["seed_ci95"][1]) < 0.0)
    beats_shuf_margin = bool(float(c_vs_kd_shuf["diff_mean"]) <= float(margin_nats))
    beats_shuf_tci = bool(float(c_vs_kd_shuf["seed_ci95"][1]) < 0.0)
    passed = bool(beats_kd_margin and beats_kd_tci and beats_shuf_margin and beats_shuf_tci)
    return {
        "margin_threshold_nats": float(margin_nats),
        "beats_lr_matched_qwen8b_logit_kd_margin": beats_kd_margin,
        "beats_lr_matched_qwen8b_logit_kd_tci95_lt_0": beats_kd_tci,
        "beats_lr_matched_kd_plus_within_pos_shuffled_margin": beats_shuf_margin,
        "beats_lr_matched_kd_plus_within_pos_shuffled_tci95_lt_0": beats_shuf_tci,
        "passes_locked_reading": passed,
        "verdict": LOCKED_VERDICT_PASS if passed else LOCKED_VERDICT_FAIL,
    }


def _load_runs(results_dir: Path, prefix: str, arm: str, seeds: Sequence[int]) -> Optional[List[Dict[str, Any]]]:
    runs = []
    for sd in seeds:
        p = results_dir / f"{prefix}_{arm}_S{TARGET_STEPS}_s{sd}.json"
        if not p.exists():
            return None
        runs.append(json.loads(p.read_text(encoding="utf-8")))
    return runs


def run_readout(results_dir: Path, out_json: Path, seeds: Sequence[int] = SEEDS) -> Dict[str, Any]:
    t0 = time.time()
    kdc_runs = _load_runs(results_dir, "scaleup", "kd_plus_consensus", seeds)
    kd_lr075 = _load_runs(results_dir, "exploratory_lr00075", "qwen8b_logit_kd", seeds)
    kds_lr075 = _load_runs(results_dir, "exploratory_lr00075", "kd_plus_within_pos_shuffled", seeds)
    kd_orig15 = _load_runs(results_dir, "scaleup", "qwen8b_logit_kd", seeds)
    kds_orig15 = _load_runs(results_dir, "scaleup", "kd_plus_within_pos_shuffled", seeds)
    assert kdc_runs is not None, f"Missing scaleup_kd_plus_consensus_S{TARGET_STEPS}_s*.json in {results_dir}"
    assert kd_lr075 is not None, f"Missing exploratory_lr00075_qwen8b_logit_kd_S{TARGET_STEPS}_s*.json in {results_dir}"
    assert kds_lr075 is not None, f"Missing exploratory_lr00075_kd_plus_within_pos_shuffled_S{TARGET_STEPS}_s*.json in {results_dir}"

    contrasts: Dict[str, Any] = {}
    verdicts: Dict[str, Any] = {}
    for ci, ckpt in enumerate(("best_val_ckpt", "final_ckpt")):
        contrasts[ckpt] = {}
        verdicts[ckpt] = {}
        for si, split in enumerate(("fresh_code_vault_1000", "code_eval_399")):
            bseed = 5075 + ci * 100 + si * 20
            sa = [r[ckpt][split] for r in kdc_runs]
            sb_kd = [r[ckpt][split] for r in kd_lr075]
            sb_kds = [r[ckpt][split] for r in kds_lr075]
            c_kd = sv.paired_contrast_dual_ci(sa, sb_kd, n_boot=10000, boot_seed=bseed + 1)
            c_kd["contrast"] = "kd_plus_consensus(lr=0.00075) - qwen8b_logit_kd(lr=0.00075)"
            c_kds = sv.paired_contrast_dual_ci(sa, sb_kds, n_boot=10000, boot_seed=bseed + 2)
            c_kds["contrast"] = "kd_plus_consensus(lr=0.00075) - kd_plus_within_pos_shuffled(lr=0.00075)"
            entry: Dict[str, Any] = {
                "kd_plus_consensus_minus_lr00075_qwen8b_logit_kd": c_kd,
                "kd_plus_consensus_minus_lr00075_kd_plus_within_pos_shuffled": c_kds,
            }
            if kd_orig15 is not None:
                c_orig_kd = sv.paired_contrast_dual_ci(sb_kd, [r[ckpt][split] for r in kd_orig15], n_boot=10000, boot_seed=bseed + 3)
                c_orig_kd["contrast"] = "qwen8b_logit_kd(lr=0.00075) - qwen8b_logit_kd(lr=0.0015)"
                entry["lr_effect_qwen8b_logit_kd_00075_minus_0015"] = c_orig_kd
            if kds_orig15 is not None:
                c_orig_kds = sv.paired_contrast_dual_ci(sb_kds, [r[ckpt][split] for r in kds_orig15], n_boot=10000, boot_seed=bseed + 4)
                c_orig_kds["contrast"] = "kd_plus_within_pos_shuffled(lr=0.00075) - kd_plus_within_pos_shuffled(lr=0.0015)"
                entry["lr_effect_kd_plus_within_pos_shuffled_00075_minus_0015"] = c_orig_kds
            contrasts[ckpt][split] = entry
            verdicts[ckpt][split] = _evaluate_locked_reading(c_kd, c_kds)

    rep = {
        "status": "COMPLETE",
        "item": "Exploratory Pillar 3 LR-Matched KD Control (lr=0.00075, S=5000, 5 seeds)",
        "source_directive": "AUTHOR'S REPLY (2026-12-03 ~15:48 PT) Point 3; Deviation 3",
        "zero_code_text_stored": True,
        "lr": TARGET_LR,
        "steps": TARGET_STEPS,
        "seeds": list(seeds),
        "script_sha256": _sha256_file(Path(__file__).resolve()),
        "score_scaleup_vault_sha256": _sha256_file(Path(sv.__file__).resolve()),
        "arm_summaries": {
            "kd_plus_consensus_lr00075_registered": _summarize_runs(kdc_runs),
            "qwen8b_logit_kd_lr00075_control": _summarize_runs(kd_lr075),
            "kd_plus_within_pos_shuffled_lr00075_control": _summarize_runs(kds_lr075),
            "qwen8b_logit_kd_lr0015_registered": _summarize_runs(kd_orig15) if kd_orig15 is not None else None,
            "kd_plus_within_pos_shuffled_lr0015_registered": _summarize_runs(kds_orig15) if kds_orig15 is not None else None,
        },
        "paired_contrasts": contrasts,
        "locked_reading_verdicts": verdicts,
        "primary_verdict": verdicts["best_val_ckpt"]["fresh_code_vault_1000"],
        "elapsed_sec": round(time.time() - t0, 2),
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
    pv = rep["primary_verdict"]
    print(
        f"[LR00075_KD_READOUT] DONE verdict={pv['verdict']} | "
        f"vs_kd={contrasts['best_val_ckpt']['fresh_code_vault_1000']['kd_plus_consensus_minus_lr00075_qwen8b_logit_kd']['diff_mean']:+.5f} "
        f"vs_kd_shuf={contrasts['best_val_ckpt']['fresh_code_vault_1000']['kd_plus_consensus_minus_lr00075_kd_plus_within_pos_shuffled']['diff_mean']:+.5f} "
        f"saved={out_json.name} sha={_sha256_file(out_json)[:12]}",
        flush=True,
    )
    return rep


def run_control_gpu(p3_dir: Path, seeds: Sequence[int], out_json: Optional[Path]) -> None:
    import torch
    from transformers import AutoTokenizer

    if str(p3_dir) not in sys.path:
        sys.path.insert(0, str(p3_dir))
    import run_scaleup_pillar3_cuda as P3

    data_dir = p3_dir / "data"
    results_dir = p3_dir / "results_scaleup_base"
    sv.verify_split_hashes(data_dir, data_dir / "scaleup_split_hashes.json")

    tuning = json.loads((results_dir / "scaleup_val500_tuning.json").read_text(encoding="utf-8"))
    hp_ref = tuning["frozen_best"]["kd_plus_consensus"]
    assert abs(float(hp_ref["lr"]) - TARGET_LR) < 1e-12, f"Expected kd_plus_consensus lr={TARGET_LR}, got {hp_ref['lr']}"
    kd_alpha = float(hp_ref.get("alpha", 0.5))
    kd_temp = float(hp_ref.get("temp", 1.0))

    pack_path = p3_dir / "targets_scaleup_48k_base_gpa_and_llama.npz"
    pack = dict(np.load(pack_path, allow_pickle=True))
    P3._assert_base_teacher_pack(pack)
    kd_dir = p3_dir / "qwen8b_top64_cache_base"
    P3._assert_allowed_kd_cache(kd_dir)
    kd_store = P3.Qwen8BTop64Store(kd_dir)

    tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B", local_files_only=True)
    dev = torch.device("cuda")
    val_seqs = P3.unpack_ragged(pack["val_ids_flat"], pack["val_ids_off"])
    vault_seqs = P3.unpack_ragged(pack["vault_ids_flat"], pack["vault_ids_off"])
    d_c = dict(np.load(P3.EXP258_DIR / "targets_qwen600m_code_lattice_30_50_70.npz", allow_pickle=True))
    code399_seqs = P3.unpack_ragged(d_c["ev_ids_flat"], d_c["ev_ids_off"])

    print(
        f"[LR00075_KD_CTRL] START arms={CONTROL_ARMS} S={TARGET_STEPS} seeds={list(seeds)} "
        f"lr={TARGET_LR} alpha={kd_alpha} T={kd_temp}",
        flush=True,
    )
    for arm in CONTROL_ARMS:
        for sd in seeds:
            out_f = results_dir / f"exploratory_lr00075_{arm}_S{TARGET_STEPS}_s{sd}.json"
            if out_f.exists():
                print(f"[LR00075_KD_CTRL] SKIP existing {out_f.name}", flush=True)
                continue
            r = P3.train_single_run(
                arm, int(sd), TARGET_STEPS, TARGET_LR, pack, val_seqs, tok, dev,
                kd_store=kd_store,
                kd_alpha=kd_alpha,
                kd_temp=kd_temp,
                eval_vault_seqs=vault_seqs,
                eval_code399_seqs=code399_seqs,
                eval_wt2=False,
                save_ckpt_prefix=None,
            )
            r["reported_arm"] = f"exploratory_lr00075_{arm}"
            r["base_arm"] = arm
            r["nominal_steps"] = TARGET_STEPS
            r["lr_matched_control"] = True
            r["source_directive"] = "AUTHOR'S REPLY (2026-12-03 ~15:48 PT) Point 3; Deviation 3"
            out_f.write_text(json.dumps(r))
            print(
                f"[LR00075:{arm}] S={TARGET_STEPS} s={sd} lr={TARGET_LR} | "
                f"vault1000(best)={r['best_val_ckpt']['fresh_code_vault_1000']['nll']:.5f} "
                f"final={r['final_ckpt']['fresh_code_vault_1000']['nll']:.5f} | "
                f"code399={r['best_val_ckpt']['code_eval_399']['nll']:.5f} | t={r['train_gpu_sec']:.1f}s",
                flush=True,
            )
    if out_json is not None and list(seeds) == SEEDS:
        run_readout(results_dir, out_json, seeds=SEEDS)
    print("[LR00075_KD_CTRL] ALL_DONE", flush=True)


def _self_test() -> None:
    rng = np.random.default_rng(1548)
    n_items = 40
    tok_v = [50] * n_items

    def mk_runs(base_nll: float, seed_sd: float = 0.005):
        out = []
        for _ in range(5):
            shift = float(rng.normal(0.0, seed_sd))
            per = (base_nll + shift + rng.normal(0.0, 0.03, n_items)) * 50.0
            out.append({
                "nll": float(per.sum() / (50 * n_items)),
                "n_items": n_items,
                "total_tokens": 50 * n_items,
                "per_item_nll_sum": per.tolist(),
                "per_item_tokens": tok_v,
            })
        return out

    # Branch 1: beats both by <= -0.05 with tight CI < 0 -> PASS
    c_pass_1 = sv.paired_contrast_dual_ci(mk_runs(2.30), mk_runs(2.39), n_boot=300, boot_seed=15481)
    c_pass_2 = sv.paired_contrast_dual_ci(mk_runs(2.30), mk_runs(2.38), n_boot=300, boot_seed=15482)
    v_pass = _evaluate_locked_reading(c_pass_1, c_pass_2)
    assert v_pass["passes_locked_reading"] is True and v_pass["verdict"] == LOCKED_VERDICT_PASS, v_pass

    # Branch 2: beats both with CI < 0, but margin is only -0.03 (above -0.05) -> FAIL
    c_small_1 = sv.paired_contrast_dual_ci(mk_runs(2.30), mk_runs(2.33), n_boot=300, boot_seed=15483)
    c_small_2 = sv.paired_contrast_dual_ci(mk_runs(2.30), mk_runs(2.38), n_boot=300, boot_seed=15484)
    v_small = _evaluate_locked_reading(c_small_1, c_small_2)
    assert v_small["passes_locked_reading"] is False and v_small["verdict"] == LOCKED_VERDICT_FAIL, v_small

    # Branch 3: mean <= -0.05, but huge seed variance makes 95% t-CI cross 0 -> FAIL
    c_noisy_1 = sv.paired_contrast_dual_ci(mk_runs(2.30, seed_sd=0.01), mk_runs(2.36, seed_sd=0.25), n_boot=300, boot_seed=15485)
    c_noisy_2 = sv.paired_contrast_dual_ci(mk_runs(2.30), mk_runs(2.39), n_boot=300, boot_seed=15486)
    v_noisy = _evaluate_locked_reading(c_noisy_1, c_noisy_2)
    assert v_noisy["passes_locked_reading"] is False, v_noisy

    print(
        f"PILLAR3_LR00075_KD_CTRL_SELF_TEST_OK "
        f"pass_branch={v_pass['passes_locked_reading']} "
        f"small_margin_branch={v_small['passes_locked_reading']} "
        f"noisy_ci_branch={v_noisy['passes_locked_reading']}",
        flush=True,
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--mode", choices=("run_control", "readout"), default="run_control")
    ap.add_argument("--p3-dir", type=Path, default=Path.home() / "systemone" / "bench" / "archetypes" / "exp268_pillar3_scaleup")
    ap.add_argument("--results-dir", type=Path, default=None)
    ap.add_argument(
        "--out-json",
        type=Path,
        default=SCRIPT_DIR.parent / "v4_reasoning_unlock" / "exploratory_pillar3_lr00075_kd_control_report.json",
    )
    ap.add_argument("--seeds", type=str, default=",".join(str(x) for x in SEEDS))
    args = ap.parse_args()

    if args.self_test:
        _self_test()
        return

    seeds = [int(x) for x in args.seeds.split(",") if x.strip()]
    if args.mode == "readout":
        res_dir = args.results_dir or (args.p3_dir / "results_scaleup_base")
        run_readout(res_dir, args.out_json, seeds=seeds)
    else:
        run_control_gpu(args.p3_dir, seeds, args.out_json)


if __name__ == "__main__":
    main()
