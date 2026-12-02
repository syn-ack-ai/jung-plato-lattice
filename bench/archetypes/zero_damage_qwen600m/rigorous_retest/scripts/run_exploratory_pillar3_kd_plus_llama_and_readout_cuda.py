#!/usr/bin/env python3
"""
Pre-Committed Companion for Pillar 3 Scale-Up — Referee Note 2026-12-02 10:55 PT (Points 1 & 2).

PRE-COMMITTED STRICTLY BEFORE RUNNING `kd_plus_llama` OR READING VAULT AGGREGATES.
Zero edits to running `run_scaleup_pillar3_cuda.py` (`6d82f6e8`) or frozen `score_scaleup_vault.py`.

Modes:
  1. `--mode readout` (CPU-only, zero GPU):
       Reads per-(arm, S, seed) JSONs produced by `run_scaleup_pillar3_cuda.py` (and `kd_plus_llama`
       if present) plus `scaleup_val500_tuning.json`, and emits a single verified vault readout JSON
       containing:
         - `val500_tuning_set_values_no_reading`: explicitly labelled tuning-set values (no reading drawn).
         - `referee_1055pt_point1_ordered_readout` (per budget, paired 5-seed t-CI df=4 AND 10,000-draw
           paired item-level bootstrap 95% CI via frozen `score_scaleup_vault.paired_contrast_dual_ci`):
             (1a) `true_consensus_3fam` minus `matched_shuf_within_position` (content part of the shape)
             (1b) `llama_only_teacher` minus `true_consensus_3fam` (best single teacher vs consensus)
             (1c) `kd_plus_consensus` minus `kd_plus_within_pos_shuffled`, AND
                  `kd_plus_consensus` minus `qwen8b_logit_kd`
         - `registered_pillar3_verdicts`: exact Tier 1-3 + secondary verdicts at 20k via
           `score_scaleup_vault.classify_20k_verdict`, plus per-budget arm summary tables on
           `fresh_code_vault_1000` (best-val & final), `code_eval_399`, and `WikiText-2`.
         - `followup_kd_plus_llama_point2` (if `scaleup_kd_plus_llama_S*_s*.json` exist):
           `kd_plus_llama` minus `kd_plus_consensus`, minus `kd_plus_within_pos_shuffled`,
           minus `qwen8b_logit_kd`, and minus `llama_only_teacher`.

  2. `--mode run_kd_plus_llama` (CUDA GPU, runs strictly AFTER the registered vault grid if not struck):
       Trains follow-up arm `kd_plus_llama` (Llama-3.1-8B base shape + Qwen3-8B-Base top-64 logit KD)
       using the EXACT frozen hyperparameters of `kd_plus_consensus` from `scaleup_val500_tuning.json`
       (`lr`, `alpha`, `temp`), 5 paired seeds (`101..105`), across the vault budgets, calling
       `run_scaleup_pillar3_cuda.train_single_run` verbatim so RNG, chunked KD, and FP32 vault scoring
       are bit-for-bit identical to `kd_plus_consensus` with only the target shape swapped from `gpa3`
       to `llama`.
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

SEEDS = [101, 102, 103, 104, 105]
STEP_BUDGETS = [1000, 2000, 5000, 10000, 20000]
CORE_ARMS = [
    "ce_only",
    "true_consensus_3fam",
    "matched_shuf_within_position",
    "matched_shuf_global",
    "llama_only_teacher",
    "qwen8b_logit_kd",
    "kd_plus_consensus",
    "kd_plus_within_pos_shuffled",
    "ce_cm_train",
]


def _sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def _load_arm_runs(results_dir: Path, arm: str, budget: int, seeds: Sequence[int] = SEEDS) -> Optional[List[Dict[str, Any]]]:
    runs = []
    for sd in seeds:
        p = results_dir / f"scaleup_{arm}_S{budget}_s{sd}.json"
        if not p.exists():
            return None
        runs.append(json.loads(p.read_text(encoding="utf-8")))
    return runs


def _extract_split_runs(runs: List[Dict[str, Any]], ckpt_key: str, split_key: str) -> List[Dict[str, Any]]:
    return [r[ckpt_key][split_key] for r in runs]


def _summarize_arm_budget(runs: List[Dict[str, Any]]) -> Dict[str, Any]:
    out: Dict[str, Any] = {"n_seeds": len(runs)}
    for ckpt in ("best_val_ckpt", "final_ckpt"):
        if ckpt not in runs[0]:
            continue
        out[ckpt] = {}
        for split in ("fresh_code_vault_1000", "code_eval_399", "wikitext2_canonical"):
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


def _pair_contrast(
    results_dir: Path,
    arm_a: str,
    arm_b: str,
    budget: int,
    ckpt_key: str = "best_val_ckpt",
    split_key: str = "fresh_code_vault_1000",
    boot_seed: int = 2680,
) -> Optional[Dict[str, Any]]:
    ra = _load_arm_runs(results_dir, arm_a, budget)
    rb = _load_arm_runs(results_dir, arm_b, budget)
    if ra is None or rb is None:
        return None
    sa = _extract_split_runs(ra, ckpt_key, split_key)
    sb = _extract_split_runs(rb, ckpt_key, split_key)
    res = sv.paired_contrast_dual_ci(sa, sb, n_boot=10000, boot_seed=boot_seed)
    res["contrast"] = f"{arm_a} - {arm_b}"
    res["budget"] = int(budget)
    res["ckpt"] = ckpt_key
    res["split"] = split_key
    res["sign_note"] = "negative = arm_a has lower (better) NLL than arm_b"
    return res


def run_readout(results_dir: Path, tuning_json: Path, out_json: Path, budgets: Sequence[int]) -> Dict[str, Any]:
    t0 = time.time()
    tuning = json.loads(tuning_json.read_text(encoding="utf-8"))

    # Explicitly label val500 numbers as tuning-set values (NO reading drawn!)
    val500_labelled = {
        "label": "TUNING_SET_VALUES_ONLY_NO_READING_DRAWN (fresh_code_val_500, S=1000, seed=101)",
        "tuning_json_sha256": _sha256_file(tuning_json),
        "overhead_ratio_true_over_ce": tuning.get("overhead_ratio_true_over_ce"),
        "frozen_best_on_val500": tuning.get("frozen_best", {}),
    }

    point1_by_budget: Dict[str, Any] = {}
    arm_summaries_by_budget: Dict[str, Any] = {}
    followup_kdl_by_budget: Dict[str, Any] = {}

    for bi, S in enumerate(budgets):
        sk = f"S{S}"
        arm_summaries_by_budget[sk] = {}
        for arm in CORE_ARMS + ["kd_plus_llama", "ce_cm_total"]:
            runs = _load_arm_runs(results_dir, arm, S)
            if runs is not None:
                arm_summaries_by_budget[sk][arm] = _summarize_arm_budget(runs)

        # Referee Note 10:55 PT Point 1 — exact requested order (a, b, c) on primary vault1000 (best_val & final)
        # plus cross-source code_eval_399 beside it
        p1: Dict[str, Any] = {}
        for ckpt in ("best_val_ckpt", "final_ckpt"):
            base_seed = 2680 + bi * 100 + (0 if ckpt == "best_val_ckpt" else 50)
            p1[ckpt] = {
                "1a_content_part_true_consensus_minus_matched_shuf_within_position": {
                    "vault1000": _pair_contrast(results_dir, "true_consensus_3fam", "matched_shuf_within_position", S, ckpt, "fresh_code_vault_1000", base_seed + 1),
                    "code399": _pair_contrast(results_dir, "true_consensus_3fam", "matched_shuf_within_position", S, ckpt, "code_eval_399", base_seed + 2),
                },
                "1b_single_teacher_llama_minus_true_consensus_3fam": {
                    "vault1000": _pair_contrast(results_dir, "llama_only_teacher", "true_consensus_3fam", S, ckpt, "fresh_code_vault_1000", base_seed + 3),
                    "code399": _pair_contrast(results_dir, "llama_only_teacher", "true_consensus_3fam", S, ckpt, "code_eval_399", base_seed + 4),
                },
                "1c_kd_plus_consensus_minus_kd_plus_within_pos_shuffled": {
                    "vault1000": _pair_contrast(results_dir, "kd_plus_consensus", "kd_plus_within_pos_shuffled", S, ckpt, "fresh_code_vault_1000", base_seed + 5),
                    "code399": _pair_contrast(results_dir, "kd_plus_consensus", "kd_plus_within_pos_shuffled", S, ckpt, "code_eval_399", base_seed + 6),
                },
                "1c_kd_plus_consensus_minus_qwen8b_logit_kd": {
                    "vault1000": _pair_contrast(results_dir, "kd_plus_consensus", "qwen8b_logit_kd", S, ckpt, "fresh_code_vault_1000", base_seed + 7),
                    "code399": _pair_contrast(results_dir, "kd_plus_consensus", "qwen8b_logit_kd", S, ckpt, "code_eval_399", base_seed + 8),
                },
                "registered_companion_true_consensus_minus_ce_only": {
                    "vault1000": _pair_contrast(results_dir, "true_consensus_3fam", "ce_only", S, ckpt, "fresh_code_vault_1000", base_seed + 9),
                    "code399": _pair_contrast(results_dir, "true_consensus_3fam", "ce_only", S, ckpt, "code_eval_399", base_seed + 10),
                },
                "registered_companion_true_consensus_minus_ce_cm_train": {
                    "vault1000": _pair_contrast(results_dir, "true_consensus_3fam", "ce_cm_train", S, ckpt, "fresh_code_vault_1000", base_seed + 11),
                    "code399": _pair_contrast(results_dir, "true_consensus_3fam", "ce_cm_train", S, ckpt, "code_eval_399", base_seed + 12),
                },
            }
        point1_by_budget[sk] = p1

        # Point 2 follow-up arm `kd_plus_llama` contrasts if present
        if _load_arm_runs(results_dir, "kd_plus_llama", S) is not None:
            followup_kdl_by_budget[sk] = {}
            for ckpt in ("best_val_ckpt", "final_ckpt"):
                bseed = 3680 + bi * 100 + (0 if ckpt == "best_val_ckpt" else 50)
                followup_kdl_by_budget[sk][ckpt] = {
                    "kd_plus_llama_minus_kd_plus_consensus": {
                        "vault1000": _pair_contrast(results_dir, "kd_plus_llama", "kd_plus_consensus", S, ckpt, "fresh_code_vault_1000", bseed + 1),
                        "code399": _pair_contrast(results_dir, "kd_plus_llama", "kd_plus_consensus", S, ckpt, "code_eval_399", bseed + 2),
                    },
                    "kd_plus_llama_minus_kd_plus_within_pos_shuffled": {
                        "vault1000": _pair_contrast(results_dir, "kd_plus_llama", "kd_plus_within_pos_shuffled", S, ckpt, "fresh_code_vault_1000", bseed + 3),
                        "code399": _pair_contrast(results_dir, "kd_plus_llama", "kd_plus_within_pos_shuffled", S, ckpt, "code_eval_399", bseed + 4),
                    },
                    "kd_plus_llama_minus_qwen8b_logit_kd": {
                        "vault1000": _pair_contrast(results_dir, "kd_plus_llama", "qwen8b_logit_kd", S, ckpt, "fresh_code_vault_1000", bseed + 5),
                        "code399": _pair_contrast(results_dir, "kd_plus_llama", "qwen8b_logit_kd", S, ckpt, "code_eval_399", bseed + 6),
                    },
                    "kd_plus_llama_minus_llama_only_teacher": {
                        "vault1000": _pair_contrast(results_dir, "kd_plus_llama", "llama_only_teacher", S, ckpt, "fresh_code_vault_1000", bseed + 7),
                        "code399": _pair_contrast(results_dir, "kd_plus_llama", "llama_only_teacher", S, ckpt, "code_eval_399", bseed + 8),
                    },
                }

    # Registered 20k verdict (if S=20000 complete)
    reg_20k_verdicts: Dict[str, Any] = {}
    if 20000 in budgets:
        for ckpt in ("best_val_ckpt", "final_ckpt"):
            c_ce = _pair_contrast(results_dir, "true_consensus_3fam", "ce_only", 20000, ckpt, "fresh_code_vault_1000", 4681)
            c_ps = _pair_contrast(results_dir, "true_consensus_3fam", "matched_shuf_within_position", 20000, ckpt, "fresh_code_vault_1000", 4682)
            c_cm = _pair_contrast(results_dir, "true_consensus_3fam", "ce_cm_train", 20000, ckpt, "fresh_code_vault_1000", 4683)
            c_ll = _pair_contrast(results_dir, "true_consensus_3fam", "llama_only_teacher", 20000, ckpt, "fresh_code_vault_1000", 4684)
            c_kd = _pair_contrast(results_dir, "true_consensus_3fam", "qwen8b_logit_kd", 20000, ckpt, "fresh_code_vault_1000", 4685)
            c_kdc_kd = _pair_contrast(results_dir, "kd_plus_consensus", "qwen8b_logit_kd", 20000, ckpt, "fresh_code_vault_1000", 4686)
            c_kdc_kds = _pair_contrast(results_dir, "kd_plus_consensus", "kd_plus_within_pos_shuffled", 20000, ckpt, "fresh_code_vault_1000", 4687)
            c_cm_tot = _pair_contrast(results_dir, "true_consensus_3fam", "ce_cm_total", 20000, ckpt, "fresh_code_vault_1000", 4688)
            if all(x is not None for x in (c_ce, c_ps, c_cm, c_ll, c_kd)):
                v = sv.classify_20k_verdict(c_ce, c_ps, c_cm, c_ll, c_kd, c_kdc_kd, c_kdc_kds)
                v["true_consensus_minus_ce_cm_total"] = c_cm_tot
                reg_20k_verdicts[ckpt] = v

    rep = {
        "status": "COMPLETE",
        "item": "Pillar 3 Scale-Up Vault Readout (Registered Readings + Referee Note 2026-12-02 10:55 PT Point 1 & Point 2)",
        "referee_note_ref": "REFEREE NOTE, 2026-12-02 10:55 PT (Points 1 & 2)",
        "zero_code_text_stored": True,
        "script_sha256": _sha256_file(Path(__file__).resolve()),
        "score_scaleup_vault_sha256": _sha256_file(Path(sv.__file__).resolve()),
        "val500_tuning_set_values_no_reading": val500_labelled,
        "referee_1055pt_point1_ordered_readout_by_budget": point1_by_budget,
        "registered_20k_verdicts": reg_20k_verdicts,
        "followup_kd_plus_llama_point2_by_budget": followup_kdl_by_budget,
        "arm_summaries_by_budget": arm_summaries_by_budget,
        "elapsed_sec": round(time.time() - t0, 2),
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
    print(f"[PILLAR3_READOUT] DONE saved={out_json.name} sha={_sha256_file(out_json)[:12]} elapsed={rep['elapsed_sec']}s", flush=True)
    return rep


def run_kd_plus_llama_gpu(p3_dir: Path, budgets: Sequence[int], seeds: Sequence[int]) -> None:
    """Point 2: Follow-up arm `kd_plus_llama` (Llama base shape + Qwen3-8B-Base logit KD) with exact
    frozen hyperparameters of `kd_plus_consensus` from `scaleup_val500_tuning.json`."""
    import torch
    from transformers import AutoTokenizer
    if str(p3_dir) not in sys.path:
        sys.path.insert(0, str(p3_dir))
    import run_scaleup_pillar3_cuda as P3

    data_dir = p3_dir / "data"
    results_dir = p3_dir / "results_scaleup_base"
    hashes_json = data_dir / "scaleup_split_hashes.json"
    sv.verify_split_hashes(data_dir, hashes_json)

    tuning_p = results_dir / "scaleup_val500_tuning.json"
    tuning = json.loads(tuning_p.read_text(encoding="utf-8"))
    hp = tuning["frozen_best"]["kd_plus_consensus"]
    lr = float(hp["lr"])
    kd_alpha = float(hp.get("alpha", 0.5))
    kd_temp = float(hp.get("temp", 1.0))

    pack_path = data_dir / "targets_scaleup_48k_base_gpa_and_llama.npz"
    raw_pack = dict(np.load(pack_path, allow_pickle=True))
    P3._assert_base_teacher_pack(raw_pack)
    kd_dir = data_dir / "kd_qwen3_8b_base_top64"
    P3._assert_allowed_kd_cache(kd_dir)
    kd_store = P3.Qwen8BTop64Store(kd_dir)

    # Swap `gpa3_{dep}_tr` -> `llama_{dep}_tr` so `P3.train_single_run("kd_plus_consensus", ...)`
    # executes bit-identical RNG, chunked KD, and FP32 vault scoring on Llama's shape!
    pack_llama = dict(raw_pack)
    for dep in P3.DEPTHS:
        assert f"llama_{dep}_tr" in raw_pack, f"Missing llama_{dep}_tr in teacher pack!"
        pack_llama[f"gpa3_{dep}_tr"] = raw_pack[f"llama_{dep}_tr"]

    tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B-Base", local_files_only=True)
    dev = torch.device("cuda")
    val_seqs = [json.loads(ln)["ids"] for ln in (data_dir / "fresh_code_val_500.jsonl").read_text().splitlines() if ln.strip()]
    vault_seqs = [json.loads(ln)["ids"] for ln in (data_dir / "fresh_code_vault_1000.jsonl").read_text().splitlines() if ln.strip()]
    code399_raw = json.loads((p3_dir.parent / "exp258_code_lattice" / "code_eval_399.json").read_text())
    code399_seqs = [tok.encode(x["code"], add_special_tokens=False)[:1024] for x in code399_raw]

    print(
        f"[KD_PLUS_LLAMA] START budgets={list(budgets)} seeds={list(seeds)} "
        f"frozen_hp_from_kd_plus_consensus(lr={lr}, alpha={kd_alpha}, T={kd_temp})",
        flush=True,
    )
    for S in budgets:
        for sd in seeds:
            out_f = results_dir / f"scaleup_kd_plus_llama_S{S}_s{sd}.json"
            if out_f.exists():
                print(f"[KD_PLUS_LLAMA] SKIP existing {out_f.name}", flush=True)
                continue
            r = P3.train_single_run(
                "kd_plus_consensus", sd, int(S), lr, pack_llama, val_seqs, tok, dev,
                kd_store=kd_store,
                kd_alpha=kd_alpha,
                kd_temp=kd_temp,
                eval_vault_seqs=vault_seqs,
                eval_code399_seqs=code399_seqs,
                eval_wt2=(int(S) in (1000, 20000)),
                save_ckpt_prefix=None,
            )
            r["arm"] = "kd_plus_llama"
            r["reported_arm"] = "kd_plus_llama"
            r["nominal_steps"] = int(S)
            r["scaffold_source"] = "llama_only_teacher (meta-llama/Llama-3.1-8B base; frozen kd_plus_consensus hyperparams)"
            r["referee_note_ref"] = "REFEREE NOTE 2026-12-02 10:55 PT Point 2"
            out_f.write_text(json.dumps(r))
            print(
                f"[GRID:kd_plus_llama] S={S:5d} s={sd} | "
                f"vault1000(best)={r['best_val_ckpt']['fresh_code_vault_1000']['nll']:.5f} "
                f"final={r['final_ckpt']['fresh_code_vault_1000']['nll']:.5f} | "
                f"code399={r['best_val_ckpt']['code_eval_399']['nll']:.5f} | t={r['train_gpu_sec']:.1f}s",
                flush=True,
            )
    print("[KD_PLUS_LLAMA] ALL_DONE", flush=True)


def _self_test() -> None:
    """Pure synthetic self-test (ZERO real vault files touched)."""
    rng = np.random.default_rng(1055)
    n_items = 40
    tok_v = [50] * n_items
    def mk_runs(base_nll: float):
        out = []
        for s in range(5):
            per = (base_nll + rng.normal(0, 0.05, n_items)) * 50.0
            out.append({
                "nll": float(per.sum() / (50 * n_items)),
                "n_items": n_items,
                "total_tokens": 50 * n_items,
                "per_item_nll_sum": per.tolist(),
                "per_item_tokens": tok_v,
            })
        return out
    c = sv.paired_contrast_dual_ci(mk_runs(3.80), mk_runs(4.00), n_boot=500, boot_seed=1055)
    assert c["diff_mean"] < -0.15 and c["dual_ci95_strictly_negative"] is True, c
    print(f"PILLAR3_1055PT_COMPANION_SELF_TEST_OK diff={c['diff_mean']:+.4f} seed_ci={c['seed_ci95']}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--mode", choices=("readout", "run_kd_plus_llama"), default="readout")
    ap.add_argument("--p3-dir", type=Path, default=Path.home() / "systemone" / "bench" / "archetypes" / "exp268_pillar3_scaleup")
    ap.add_argument("--results-dir", type=Path, default=None)
    ap.add_argument("--tuning-json", type=Path, default=None)
    ap.add_argument("--out-json", type=Path, default=SCRIPT_DIR.parent / "v4_reasoning_unlock" / "prereg_pillar3_scaleup_vault_readout_1055pt.json")
    ap.add_argument("--steps-list", type=str, default=",".join(str(x) for x in STEP_BUDGETS))
    ap.add_argument("--seeds", type=str, default=",".join(str(x) for x in SEEDS))
    args = ap.parse_args()

    if args.self_test:
        _self_test()
        return

    budgets = [int(x) for x in args.steps_list.split(",") if x.strip()]
    seeds = [int(x) for x in args.seeds.split(",") if x.strip()]
    if args.mode == "readout":
        res_dir = args.results_dir or (args.p3_dir / "results_scaleup_base")
        tun_json = args.tuning_json or (res_dir / "scaleup_val500_tuning.json")
        run_readout(res_dir, tun_json, args.out_json, budgets)
    else:
        run_kd_plus_llama_gpu(args.p3_dir, budgets, seeds)


if __name__ == "__main__":
    main()
