#!/usr/bin/env python3
"""
Pre-Committed Exploratory LR Robustness Check for Pillar 3 Tier 1 Headline
(Author's Reply 2026-12-04 ~06:42 PT, Point 2; Deviation 4).

STATUS: EXPLORATORY_TRAINING_APPROVED (PRE-COMMITTED STRICTLY BEFORE RUNNING).
Zero edits to frozen `run_scaleup_pillar3_cuda.py` or `score_scaleup_vault.py`, and zero
overwrites of registered `scaleup_*.json` outputs.

Default scope (explicitly authorized in 06:42 PT Point 2):
  - `ce_only` and `true_consensus_3fam` at `lr = 0.00075`, `S = 20,000`, seeds `101..105`,
    with the exact same evals (`fresh_code_vault_1000`, `code_eval_399`, `wikitext2_canonical`).
Optional flag `--include-shuf-and-cm` (only if explicitly authorized by author):
  - Also runs `matched_shuf_within_position` (`S = 20,000`) and `ce_cm_train` (`20,982` steps)
    at `lr = 0.00075`, seeds `101..105`, so all four arms in the three registered Tier 1 contrasts
    are evaluated at `lr = 0.00075`.

Readout reports:
  - Paired 5-seed dual-CI contrasts (5-seed 95% `t`-CI `df=4` + 10,000-draw paired item-bootstrap 95% CI)
    for all three registered Tier 1 contrasts at `lr = 0.00075` (using `lr = 0.00075` controls when
    present, and always reporting `true_consensus_3fam(0.00075)` vs. registered `lr = 0.0015`
    `matched_shuf_within_position` and `ce_cm_train` alongside), plus LR-effect contrasts
    (`0.00075 - 0.0015`) for each arm, on both `fresh_code_vault_1000` and `code_eval_399`.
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
TARGET_STEPS = 20000
SEEDS = [101, 102, 103, 104, 105]
DEFAULT_ARMS = ["ce_only", "true_consensus_3fam"]
OPTIONAL_EXTRA_ARMS = ["matched_shuf_within_position", "ce_cm_train"]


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


def _summarize(runs: List[Dict[str, Any]]) -> Dict[str, Any]:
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
        out["mean_train_gpu_sec"] = round(float(np.mean([float(r["train_gpu_sec"]) for r in runs])), 2)
    return out


def _contrast(ra: List[Dict[str, Any]], rb: List[Dict[str, Any]], ckpt: str, split: str, label: str, bseed: int) -> Dict[str, Any]:
    sa = [r[ckpt][split] for r in ra]
    sb = [r[ckpt][split] for r in rb]
    c = sv.paired_contrast_dual_ci(sa, sb, n_boot=10000, boot_seed=bseed)
    c["contrast"] = label
    c["per_seed_diffs"] = [round(float(x["nll"] - y["nll"]), 6) for x, y in zip(sa, sb)]
    return c


def _classify_tier_only(c_ce: Dict[str, Any], c_ps: Dict[str, Any], c_cm: Dict[str, Any]) -> str:
    dummy = {"diff_mean": 0.0, "dual_ci95_strictly_negative": False, "dual_ci95_strictly_positive": False}
    return str(sv.classify_20k_verdict(c_ce, c_ps, c_cm, dummy, dummy)["primary_tier_20k"])


def run_readout(results_dir: Path, out_json: Path, seeds: Sequence[int] = SEEDS) -> Dict[str, Any]:
    t0 = time.time()
    ce_075 = _load_runs(results_dir, "exploratory_lr00075", "ce_only", seeds)
    tc_075 = _load_runs(results_dir, "exploratory_lr00075", "true_consensus_3fam", seeds)
    sh_075 = _load_runs(results_dir, "exploratory_lr00075", "matched_shuf_within_position", seeds)
    cm_075 = _load_runs(results_dir, "exploratory_lr00075", "ce_cm_train", seeds)

    ce_reg = _load_runs(results_dir, "scaleup", "ce_only", seeds)
    tc_reg = _load_runs(results_dir, "scaleup", "true_consensus_3fam", seeds)
    sh_reg = _load_runs(results_dir, "scaleup", "matched_shuf_within_position", seeds)
    cm_reg = _load_runs(results_dir, "scaleup", "ce_cm_train", seeds)

    assert ce_075 is not None and tc_075 is not None, "Missing lr=0.00075 ce_only or true_consensus_3fam 20k runs"
    assert ce_reg is not None and tc_reg is not None and sh_reg is not None and cm_reg is not None, "Missing registered 20k runs"

    contrasts: Dict[str, Any] = {}
    tier_checks: Dict[str, Any] = {}
    for ci, ckpt in enumerate(("best_val_ckpt", "final_ckpt")):
        contrasts[ckpt] = {}
        tier_checks[ckpt] = {}
        for si, split in enumerate(("fresh_code_vault_1000", "code_eval_399")):
            bs = 6075 + ci * 100 + si * 20
            c_ce = _contrast(tc_075, ce_075, ckpt, split, "true_consensus_3fam(0.00075) - ce_only(0.00075)", bs + 1)
            c_sh_reg = _contrast(tc_075, sh_reg, ckpt, split, "true_consensus_3fam(0.00075) - matched_shuf_within_pos(reg 0.0015)", bs + 2)
            c_cm_reg = _contrast(tc_075, cm_reg, ckpt, split, "true_consensus_3fam(0.00075) - ce_cm_train(reg 0.0015)", bs + 3)
            c_lr_ce = _contrast(ce_075, ce_reg, ckpt, split, "ce_only(0.00075) - ce_only(0.0015)", bs + 4)
            c_lr_tc = _contrast(tc_075, tc_reg, ckpt, split, "true_consensus_3fam(0.00075) - true_consensus_3fam(0.0015)", bs + 5)

            block: Dict[str, Any] = {
                "true_consensus_00075_minus_ce_only_00075": c_ce,
                "true_consensus_00075_minus_matched_shuf_within_pos_reg0015": c_sh_reg,
                "true_consensus_00075_minus_ce_cm_train_reg0015": c_cm_reg,
                "lr_effect_ce_only_00075_minus_0015": c_lr_ce,
                "lr_effect_true_consensus_00075_minus_0015": c_lr_tc,
            }
            if sh_075 is not None:
                c_sh_075 = _contrast(tc_075, sh_075, ckpt, split, "true_consensus_3fam(0.00075) - matched_shuf_within_pos(0.00075)", bs + 6)
                block["true_consensus_00075_minus_matched_shuf_within_pos_00075"] = c_sh_075
                block["lr_effect_matched_shuf_within_pos_00075_minus_0015"] = _contrast(
                    sh_075, sh_reg, ckpt, split, "matched_shuf_within_pos(0.00075) - matched_shuf_within_pos(0.0015)", bs + 7
                )
            else:
                c_sh_075 = None
            if cm_075 is not None:
                c_cm_075 = _contrast(tc_075, cm_075, ckpt, split, "true_consensus_3fam(0.00075) - ce_cm_train(0.00075)", bs + 8)
                block["true_consensus_00075_minus_ce_cm_train_00075"] = c_cm_075
                block["lr_effect_ce_cm_train_00075_minus_0015"] = _contrast(
                    cm_075, cm_reg, ckpt, split, "ce_cm_train(0.00075) - ce_cm_train(0.0015)", bs + 9
                )
            else:
                c_cm_075 = None

            contrasts[ckpt][split] = block
            tc_entry: Dict[str, Any] = {
                "tier_using_ce00075_and_reg0015_shuf_cm": _classify_tier_only(c_ce, c_sh_reg, c_cm_reg),
                "all_4_arms_at_00075_present": bool(c_sh_075 is not None and c_cm_075 is not None),
            }
            if c_sh_075 is not None and c_cm_075 is not None:
                tc_entry["tier_all_4_arms_at_00075"] = _classify_tier_only(c_ce, c_sh_075, c_cm_075)
            tier_checks[ckpt][split] = tc_entry

    rep = {
        "status": "COMPLETE",
        "item": "Exploratory Pillar 3 Tier-1 LR Robustness Check (lr=0.00075, S=20000, 5 seeds)",
        "source_directive": "AUTHOR'S REPLY (2026-12-04 ~06:42 PT) Point 2; Deviation 4",
        "zero_code_text_stored": True,
        "lr": TARGET_LR,
        "steps": TARGET_STEPS,
        "seeds": list(seeds),
        "script_sha256": _sha256_file(Path(__file__).resolve()),
        "score_scaleup_vault_sha256": _sha256_file(Path(sv.__file__).resolve()),
        "arm_summaries": {
            "ce_only_lr00075": _summarize(ce_075),
            "true_consensus_3fam_lr00075": _summarize(tc_075),
            "matched_shuf_within_position_lr00075": _summarize(sh_075) if sh_075 is not None else None,
            "ce_cm_train_lr00075": _summarize(cm_075) if cm_075 is not None else None,
            "ce_only_reg0015": _summarize(ce_reg),
            "true_consensus_3fam_reg0015": _summarize(tc_reg),
            "matched_shuf_within_position_reg0015": _summarize(sh_reg),
            "ce_cm_train_reg0015": _summarize(cm_reg),
        },
        "paired_contrasts": contrasts,
        "tier_checks": tier_checks,
        "elapsed_sec": round(time.time() - t0, 2),
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
    c0 = contrasts["best_val_ckpt"]["fresh_code_vault_1000"]["true_consensus_00075_minus_ce_only_00075"]
    print(
        f"[TIER1_LR00075_READOUT] DONE tc-ce(0.00075)={c0['diff_mean']:+.5f} "
        f"tCI={c0['seed_ci95']} dual_neg={c0['dual_ci95_strictly_negative']} "
        f"saved={out_json.name} sha={_sha256_file(out_json)[:12]}",
        flush=True,
    )
    return rep


def run_gpu(p3_dir: Path, seeds: Sequence[int], include_shuf_and_cm: bool, out_json: Optional[Path]) -> None:
    import torch
    from transformers import AutoTokenizer

    if str(p3_dir) not in sys.path:
        sys.path.insert(0, str(p3_dir))
    import run_scaleup_pillar3_cuda as P3

    data_dir = p3_dir / "data"
    results_dir = p3_dir / "results_scaleup_base"
    sv.verify_split_hashes(data_dir, data_dir / "scaleup_split_hashes.json")

    tuning = json.loads((results_dir / "scaleup_val500_tuning.json").read_text(encoding="utf-8"))
    ratio_r = float(tuning["overhead_ratio_true_over_ce"])

    pack = dict(np.load(p3_dir / "targets_scaleup_48k_base_gpa_and_llama.npz", allow_pickle=True))
    P3._assert_base_teacher_pack(pack)

    tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B", local_files_only=True)
    dev = torch.device("cuda")
    val_seqs = P3.unpack_ragged(pack["val_ids_flat"], pack["val_ids_off"])
    vault_seqs = P3.unpack_ragged(pack["vault_ids_flat"], pack["vault_ids_off"])
    d_c = dict(np.load(P3.EXP258_DIR / "targets_qwen600m_code_lattice_30_50_70.npz", allow_pickle=True))
    code399_seqs = P3.unpack_ragged(d_c["ev_ids_flat"], d_c["ev_ids_off"])

    arms = list(DEFAULT_ARMS) + (list(OPTIONAL_EXTRA_ARMS) if include_shuf_and_cm else [])
    print(f"[TIER1_LR00075] START arms={arms} S={TARGET_STEPS} seeds={list(seeds)} lr={TARGET_LR} ratio_r={ratio_r}", flush=True)
    for arm in arms:
        actual_arm = "ce_only" if arm == "ce_cm_train" else arm
        actual_steps = int(round(TARGET_STEPS * max(1.0, ratio_r))) if arm == "ce_cm_train" else TARGET_STEPS
        for sd in seeds:
            out_f = results_dir / f"exploratory_lr00075_{arm}_S{TARGET_STEPS}_s{sd}.json"
            if out_f.exists():
                print(f"[TIER1_LR00075] SKIP existing {out_f.name}", flush=True)
                continue
            r = P3.train_single_run(
                actual_arm, int(sd), actual_steps, TARGET_LR, pack, val_seqs, tok, dev,
                kd_store=None,
                eval_vault_seqs=vault_seqs,
                eval_code399_seqs=code399_seqs,
                eval_wt2=True,
                save_ckpt_prefix=None,
            )
            r["reported_arm"] = f"exploratory_lr00075_{arm}"
            r["base_arm"] = arm
            r["nominal_steps"] = TARGET_STEPS
            r["lr_robustness_check"] = True
            r["source_directive"] = "AUTHOR'S REPLY (2026-12-04 ~06:42 PT) Point 2; Deviation 4"
            out_f.write_text(json.dumps(r))
            print(
                f"[TIER1_LR00075:{arm}] S={TARGET_STEPS} (act={actual_steps}) s={sd} lr={TARGET_LR} | "
                f"vault1000={r['best_val_ckpt']['fresh_code_vault_1000']['nll']:.5f} "
                f"code399={r['best_val_ckpt']['code_eval_399']['nll']:.5f} "
                f"wt2={r['best_val_ckpt']['wikitext2_canonical']['nll']:.5f} | t={r['train_gpu_sec']:.1f}s",
                flush=True,
            )
    if out_json is not None and list(seeds) == SEEDS:
        run_readout(results_dir, out_json, seeds=SEEDS)
    print("[TIER1_LR00075] ALL_DONE", flush=True)


def _self_test() -> None:
    rng = np.random.default_rng(6422)
    n_items = 40
    tok_v = [50] * n_items

    def mk(base: float):
        out = []
        for _ in range(5):
            per = (base + rng.normal(0.0, 0.01) + rng.normal(0.0, 0.03, n_items)) * 50.0
            out.append({"best_val_ckpt": {"fresh_code_vault_1000": {
                "nll": float(per.sum() / (50 * n_items)), "n_items": n_items, "total_tokens": 50 * n_items,
                "per_item_nll_sum": per.tolist(), "per_item_tokens": tok_v,
            }}})
        return out

    c_ce = _contrast(mk(1.95), mk(2.05), "best_val_ckpt", "fresh_code_vault_1000", "tc-ce", 1)
    c_ps = _contrast(mk(1.95), mk(2.02), "best_val_ckpt", "fresh_code_vault_1000", "tc-ps", 2)
    c_cm = _contrast(mk(1.95), mk(2.01), "best_val_ckpt", "fresh_code_vault_1000", "tc-cm", 3)
    t1 = _classify_tier_only(c_ce, c_ps, c_cm)
    assert t1.startswith("Tier 1"), t1
    c_t3 = _contrast(mk(2.04), mk(2.05), "best_val_ckpt", "fresh_code_vault_1000", "tc-ce", 4)
    t3 = _classify_tier_only(c_t3, c_ps, c_cm)
    assert t3.startswith("Tier 3"), t3
    print(f"PILLAR3_TIER1_LR00075_SELF_TEST_OK tier1='{t1}' tier3='{t3}'", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--mode", choices=("run", "readout"), default="run")
    ap.add_argument("--include-shuf-and-cm", action="store_true", help="Also run matched_shuf_within_position & ce_cm_train at lr=0.00075")
    ap.add_argument("--p3-dir", type=Path, default=Path.home() / "systemone" / "bench" / "archetypes" / "exp268_pillar3_scaleup")
    ap.add_argument("--results-dir", type=Path, default=None)
    ap.add_argument(
        "--out-json",
        type=Path,
        default=SCRIPT_DIR.parent / "v4_reasoning_unlock" / "exploratory_pillar3_tier1_lr00075_robustness_report.json",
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
        run_gpu(args.p3_dir, seeds, args.include_shuf_and_cm, args.out_json)


if __name__ == "__main__":
    main()
