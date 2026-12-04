#!/usr/bin/env python3
"""
Pre-Committed Exploratory KD Best-LR Screen (`lr = 0.0004`, `S = 5,000`)
(Author's Reply 2026-12-04 ~06:42 PT, Point 3; Deviation 4).

STATUS: EXPLORATORY_TRAINING_APPROVED (PRE-COMMITTED STRICTLY BEFORE RUNNING).
Zero edits to frozen `run_scaleup_pillar3_cuda.py` or `score_scaleup_vault.py`, and zero
overwrites of registered `scaleup_*.json` or `exploratory_lr00075_*.json` outputs.

Protocol (exact 06:42 PT Point 3 specification):
  1. Screen `qwen8b_logit_kd` and `kd_plus_within_pos_shuffled` at `lr = 0.0004`, `S = 5,000`,
     seeds `101..102` (4 runs, `alpha = 0.5, T = 1.0`, identical evals).
  2. Compare each arm's 2-seed (`s101..102`) mean on `fresh_code_vault_1000` (`best_val_ckpt`)
     against its paired 2-seed (`s101..102`) mean at `lr = 0.00075` (`exploratory_lr00075_*_S5000_s{101,102}.json`).
  3. If EITHER arm strictly beats (lower mean NLL than) its `lr = 0.00075` 2-seed result:
       - Automatically run seeds `103..105` for BOTH arms at `lr = 0.0004` (full 5 seeds `101..105`),
       - Select each control arm's OWN best LR across `{0.0015, 0.00075, 0.0004}` by 5-seed mean
         on `fresh_code_vault_1000` (`best_val_ckpt`),
       - Redo the locked contrast (`kd_plus_consensus` vs. each control's best LR: passes
         `"the kd_plus_consensus gain is not an LR artifact"` ONLY IF `diff_mean <= -0.05` nats
         AND paired 5-seed 95% `t`-CI `< 0` against BOTH controls at their own best LRs).
  4. If NEITHER arm beats its `lr = 0.00075` 2-seed result, stop cleanly after the 4-run screen
     and report the 2-seed screen table (confirming `lr = 0.00075` remains each control's best LR).
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import score_scaleup_vault as sv

SCREEN_LR = 0.0004
TARGET_STEPS = 5000
SCREEN_SEEDS = [101, 102]
ALL_SEEDS = [101, 102, 103, 104, 105]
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


def _load_runs(results_dir: Path, prefix: str, arm: str, seeds: Sequence[int]) -> Optional[List[Dict[str, Any]]]:
    runs = []
    for sd in seeds:
        p = results_dir / f"{prefix}_{arm}_S{TARGET_STEPS}_s{sd}.json"
        if not p.exists():
            return None
        runs.append(json.loads(p.read_text(encoding="utf-8")))
    return runs


def _mean_nll(runs: List[Dict[str, Any]], ckpt: str = "best_val_ckpt", split: str = "fresh_code_vault_1000") -> float:
    return float(np.mean([float(r[ckpt][split]["nll"]) for r in runs]))


def _summarize(runs: List[Dict[str, Any]]) -> Dict[str, Any]:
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
        out["mean_train_gpu_sec"] = round(float(np.mean([float(r["train_gpu_sec"]) for r in runs])), 2)
    return out


def _evaluate_locked_reading(c_vs_kd: Dict[str, Any], c_vs_shuf: Dict[str, Any]) -> Dict[str, Any]:
    b1m = bool(float(c_vs_kd["diff_mean"]) <= LOCKED_MARGIN_NATS)
    b1c = bool(float(c_vs_kd["seed_ci95"][1]) < 0.0)
    b2m = bool(float(c_vs_shuf["diff_mean"]) <= LOCKED_MARGIN_NATS)
    b2c = bool(float(c_vs_shuf["seed_ci95"][1]) < 0.0)
    passed = bool(b1m and b1c and b2m and b2c)
    return {
        "margin_threshold_nats": LOCKED_MARGIN_NATS,
        "beats_best_lr_qwen8b_logit_kd_margin": b1m,
        "beats_best_lr_qwen8b_logit_kd_tci95_lt_0": b1c,
        "beats_best_lr_kd_plus_within_pos_shuffled_margin": b2m,
        "beats_best_lr_kd_plus_within_pos_shuffled_tci95_lt_0": b2c,
        "passes_locked_reading": passed,
        "verdict": LOCKED_VERDICT_PASS if passed else LOCKED_VERDICT_FAIL,
    }


def _select_best_lr_runs(
    candidates: Dict[str, List[Dict[str, Any]]],
    ckpt: str = "best_val_ckpt",
    split: str = "fresh_code_vault_1000",
) -> Tuple[str, List[Dict[str, Any]]]:
    best_k = min(candidates.keys(), key=lambda k: _mean_nll(candidates[k], ckpt, split))
    return best_k, candidates[best_k]


def _should_expand_to_5_seeds(screen_0004_by_arm: Dict[str, List[Dict[str, Any]]], ref_00075_by_arm: Dict[str, List[Dict[str, Any]]]) -> Tuple[bool, Dict[str, Any]]:
    details: Dict[str, Any] = {}
    any_beat = False
    for arm in CONTROL_ARMS:
        m4 = _mean_nll(screen_0004_by_arm[arm], "best_val_ckpt", "fresh_code_vault_1000")
        m75 = _mean_nll(ref_00075_by_arm[arm], "best_val_ckpt", "fresh_code_vault_1000")
        beats = bool(m4 < m75)
        any_beat = any_beat or beats
        details[arm] = {
            "screen_seeds": list(SCREEN_SEEDS),
            "lr0004_vault1000_mean": round(m4, 6),
            "lr00075_vault1000_mean": round(m75, 6),
            "diff_0004_minus_00075": round(m4 - m75, 6),
            "lr0004_beats_lr00075": beats,
            "lr0004_code399_mean": round(_mean_nll(screen_0004_by_arm[arm], "best_val_ckpt", "code_eval_399"), 6),
            "lr00075_code399_mean": round(_mean_nll(ref_00075_by_arm[arm], "best_val_ckpt", "code_eval_399"), 6),
        }
    return any_beat, details


def run_readout(results_dir: Path, out_json: Path) -> Dict[str, Any]:
    t0 = time.time()
    kdc_5 = _load_runs(results_dir, "scaleup", "kd_plus_consensus", ALL_SEEDS)
    assert kdc_5 is not None, "Missing scaleup_kd_plus_consensus_S5000_s101..105"

    scr_0004 = {arm: _load_runs(results_dir, "exploratory_lr0004", arm, SCREEN_SEEDS) for arm in CONTROL_ARMS}
    ref_00075_scr = {arm: _load_runs(results_dir, "exploratory_lr00075", arm, SCREEN_SEEDS) for arm in CONTROL_ARMS}
    assert all(v is not None for v in scr_0004.values()), "Missing lr=0.0004 screen seeds 101..102"
    assert all(v is not None for v in ref_00075_scr.values()), "Missing lr=0.00075 reference seeds 101..102"

    expanded_triggered, screen_summary = _should_expand_to_5_seeds(scr_0004, ref_00075_scr)

    full_0004 = {arm: _load_runs(results_dir, "exploratory_lr0004", arm, ALL_SEEDS) for arm in CONTROL_ARMS}
    full_00075 = {arm: _load_runs(results_dir, "exploratory_lr00075", arm, ALL_SEEDS) for arm in CONTROL_ARMS}
    full_0015 = {arm: _load_runs(results_dir, "scaleup", arm, ALL_SEEDS) for arm in CONTROL_ARMS}
    assert all(v is not None for v in full_00075.values()) and all(v is not None for v in full_0015.values())

    best_lr_choice: Dict[str, str] = {}
    best_runs_by_arm: Dict[str, List[Dict[str, Any]]] = {}
    for arm in CONTROL_ARMS:
        cands: Dict[str, List[Dict[str, Any]]] = {
            "lr0015": full_0015[arm],
            "lr00075": full_00075[arm],
        }
        if full_0004[arm] is not None:
            cands["lr0004"] = full_0004[arm]
        bk, br = _select_best_lr_runs(cands, "best_val_ckpt", "fresh_code_vault_1000")
        best_lr_choice[arm] = bk
        best_runs_by_arm[arm] = br

    contrasts: Dict[str, Any] = {}
    verdicts: Dict[str, Any] = {}
    for ci, ckpt in enumerate(("best_val_ckpt", "final_ckpt")):
        contrasts[ckpt] = {}
        verdicts[ckpt] = {}
        for si, split in enumerate(("fresh_code_vault_1000", "code_eval_399")):
            bs = 7004 + ci * 100 + si * 20
            sa = [r[ckpt][split] for r in kdc_5]
            sb_kd = [r[ckpt][split] for r in best_runs_by_arm["qwen8b_logit_kd"]]
            sb_sh = [r[ckpt][split] for r in best_runs_by_arm["kd_plus_within_pos_shuffled"]]
            c_kd = sv.paired_contrast_dual_ci(sa, sb_kd, n_boot=10000, boot_seed=bs + 1)
            c_kd["contrast"] = f"kd_plus_consensus(lr00075) - qwen8b_logit_kd({best_lr_choice['qwen8b_logit_kd']})"
            c_sh = sv.paired_contrast_dual_ci(sa, sb_sh, n_boot=10000, boot_seed=bs + 2)
            c_sh["contrast"] = f"kd_plus_consensus(lr00075) - kd_plus_within_pos_shuffled({best_lr_choice['kd_plus_within_pos_shuffled']})"
            entry: Dict[str, Any] = {
                "kd_plus_consensus_minus_best_lr_qwen8b_logit_kd": c_kd,
                "kd_plus_consensus_minus_best_lr_kd_plus_within_pos_shuffled": c_sh,
            }
            if full_0004["qwen8b_logit_kd"] is not None:
                c_4_75_kd = sv.paired_contrast_dual_ci(
                    [r[ckpt][split] for r in full_0004["qwen8b_logit_kd"]],
                    [r[ckpt][split] for r in full_00075["qwen8b_logit_kd"]],
                    n_boot=10000, boot_seed=bs + 3,
                )
                c_4_75_kd["contrast"] = "qwen8b_logit_kd(lr0004) - qwen8b_logit_kd(lr00075)"
                entry["lr_effect_qwen8b_logit_kd_0004_minus_00075"] = c_4_75_kd
            if full_0004["kd_plus_within_pos_shuffled"] is not None:
                c_4_75_sh = sv.paired_contrast_dual_ci(
                    [r[ckpt][split] for r in full_0004["kd_plus_within_pos_shuffled"]],
                    [r[ckpt][split] for r in full_00075["kd_plus_within_pos_shuffled"]],
                    n_boot=10000, boot_seed=bs + 4,
                )
                c_4_75_sh["contrast"] = "kd_plus_within_pos_shuffled(lr0004) - kd_plus_within_pos_shuffled(lr00075)"
                entry["lr_effect_kd_plus_within_pos_shuffled_0004_minus_00075"] = c_4_75_sh
            contrasts[ckpt][split] = entry
            verdicts[ckpt][split] = _evaluate_locked_reading(c_kd, c_sh)

    rep = {
        "status": "COMPLETE",
        "item": "Exploratory Pillar 3 KD Best-LR Screen (lr=0.0004, S=5000, seeds 101-102 screen -> conditional 5 seeds)",
        "source_directive": "AUTHOR'S REPLY (2026-12-04 ~06:42 PT) Point 3; Deviation 4",
        "zero_code_text_stored": True,
        "screen_lr": SCREEN_LR,
        "steps": TARGET_STEPS,
        "script_sha256": _sha256_file(Path(__file__).resolve()),
        "score_scaleup_vault_sha256": _sha256_file(Path(sv.__file__).resolve()),
        "screen_triggered_5seed_expansion": expanded_triggered,
        "screen_2seed_summary": screen_summary,
        "full_5seed_lr0004_available": {arm: bool(full_0004[arm] is not None) for arm in CONTROL_ARMS},
        "best_lr_per_control_arm_on_vault1000": best_lr_choice,
        "arm_summaries_5seed": {
            "kd_plus_consensus_lr00075": _summarize(kdc_5),
            "qwen8b_logit_kd_lr00075": _summarize(full_00075["qwen8b_logit_kd"]),
            "kd_plus_within_pos_shuffled_lr00075": _summarize(full_00075["kd_plus_within_pos_shuffled"]),
            "qwen8b_logit_kd_lr0004": _summarize(full_0004["qwen8b_logit_kd"]) if full_0004["qwen8b_logit_kd"] is not None else None,
            "kd_plus_within_pos_shuffled_lr0004": _summarize(full_0004["kd_plus_within_pos_shuffled"]) if full_0004["kd_plus_within_pos_shuffled"] is not None else None,
        },
        "paired_contrasts_against_best_lr": contrasts,
        "locked_reading_verdicts": verdicts,
        "primary_verdict": verdicts["best_val_ckpt"]["fresh_code_vault_1000"],
        "elapsed_sec": round(time.time() - t0, 2),
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
    pv = rep["primary_verdict"]
    print(
        f"[KD_LR0004_READOUT] DONE expanded={expanded_triggered} best_lrs={best_lr_choice} "
        f"verdict={pv['verdict']} saved={out_json.name} sha={_sha256_file(out_json)[:12]}",
        flush=True,
    )
    return rep


def run_screen_gpu(p3_dir: Path, out_json: Optional[Path]) -> None:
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
    kd_alpha = float(hp_ref.get("alpha", 0.5))
    kd_temp = float(hp_ref.get("temp", 1.0))

    pack = dict(np.load(p3_dir / "targets_scaleup_48k_base_gpa_and_llama.npz", allow_pickle=True))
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

    def _run_seeds(seed_list: Sequence[int]) -> None:
        for arm in CONTROL_ARMS:
            for sd in seed_list:
                out_f = results_dir / f"exploratory_lr0004_{arm}_S{TARGET_STEPS}_s{sd}.json"
                if out_f.exists():
                    print(f"[LR0004_SCREEN] SKIP existing {out_f.name}", flush=True)
                    continue
                r = P3.train_single_run(
                    arm, int(sd), TARGET_STEPS, SCREEN_LR, pack, val_seqs, tok, dev,
                    kd_store=kd_store,
                    kd_alpha=kd_alpha,
                    kd_temp=kd_temp,
                    eval_vault_seqs=vault_seqs,
                    eval_code399_seqs=code399_seqs,
                    eval_wt2=False,
                    save_ckpt_prefix=None,
                )
                r["reported_arm"] = f"exploratory_lr0004_{arm}"
                r["base_arm"] = arm
                r["nominal_steps"] = TARGET_STEPS
                r["lr_screen_control"] = True
                r["source_directive"] = "AUTHOR'S REPLY (2026-12-04 ~06:42 PT) Point 3; Deviation 4"
                out_f.write_text(json.dumps(r))
                print(
                    f"[LR0004:{arm}] S={TARGET_STEPS} s={sd} lr={SCREEN_LR} | "
                    f"vault1000={r['best_val_ckpt']['fresh_code_vault_1000']['nll']:.5f} "
                    f"code399={r['best_val_ckpt']['code_eval_399']['nll']:.5f} | t={r['train_gpu_sec']:.1f}s",
                    flush=True,
                )

    print(f"[LR0004_SCREEN] Phase 1: 2-seed screen {SCREEN_SEEDS} at lr={SCREEN_LR}, S={TARGET_STEPS}", flush=True)
    _run_seeds(SCREEN_SEEDS)

    scr_0004 = {arm: _load_runs(results_dir, "exploratory_lr0004", arm, SCREEN_SEEDS) for arm in CONTROL_ARMS}
    ref_00075 = {arm: _load_runs(results_dir, "exploratory_lr00075", arm, SCREEN_SEEDS) for arm in CONTROL_ARMS}
    expand, details = _should_expand_to_5_seeds(scr_0004, ref_00075)
    print(f"[LR0004_SCREEN] Decision expand_to_5_seeds={expand} details={json.dumps(details)}", flush=True)
    if expand:
        print("[LR0004_SCREEN] Phase 2: expanding to seeds [103, 104, 105] for both control arms...", flush=True)
        _run_seeds([103, 104, 105])
    if out_json is not None:
        run_readout(results_dir, out_json)
    print("[LR0004_SCREEN] ALL_DONE", flush=True)


def _self_test() -> None:
    def mk_stub(nll: float):
        return [{"best_val_ckpt": {"fresh_code_vault_1000": {"nll": nll}, "code_eval_399": {"nll": nll + 1.0}}}] * 2

    exp_y, _ = _should_expand_to_5_seeds(
        {"qwen8b_logit_kd": mk_stub(2.65), "kd_plus_within_pos_shuffled": mk_stub(2.75)},
        {"qwen8b_logit_kd": mk_stub(2.75), "kd_plus_within_pos_shuffled": mk_stub(2.70)},
    )
    exp_n, _ = _should_expand_to_5_seeds(
        {"qwen8b_logit_kd": mk_stub(2.80), "kd_plus_within_pos_shuffled": mk_stub(2.75)},
        {"qwen8b_logit_kd": mk_stub(2.75), "kd_plus_within_pos_shuffled": mk_stub(2.70)},
    )
    assert exp_y is True and exp_n is False
    bk, _ = _select_best_lr_runs({"lr0015": mk_stub(3.02), "lr00075": mk_stub(2.75), "lr0004": mk_stub(2.60)})
    assert bk == "lr0004"
    print(f"PILLAR3_KD_LR0004_SCREEN_SELF_TEST_OK expand_yes={exp_y} expand_no={exp_n} best_lr={bk}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--mode", choices=("run_screen", "readout"), default="run_screen")
    ap.add_argument("--p3-dir", type=Path, default=Path.home() / "systemone" / "bench" / "archetypes" / "exp268_pillar3_scaleup")
    ap.add_argument("--results-dir", type=Path, default=None)
    ap.add_argument(
        "--out-json",
        type=Path,
        default=SCRIPT_DIR.parent / "v4_reasoning_unlock" / "exploratory_pillar3_kd_lr0004_screen_report.json",
    )
    args = ap.parse_args()

    if args.self_test:
        _self_test()
        return

    if args.mode == "readout":
        res_dir = args.results_dir or (args.p3_dir / "results_scaleup_base")
        run_readout(res_dir, args.out_json)
    else:
        run_screen_gpu(args.p3_dir, args.out_json)


if __name__ == "__main__":
    main()
