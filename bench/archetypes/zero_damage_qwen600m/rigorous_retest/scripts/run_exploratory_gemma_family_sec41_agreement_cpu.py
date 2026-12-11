#!/usr/bin/env python3
"""
Exploratory Gemma-Family Check on Sec. 4.1 bf16 Base Agreement (CPU Only, Cached States)
========================================================================================

Authority: Author's Reply (2026-12-04 ~18:45 PT) Point 2 (exploratory; zero paper/ edits).

Adds `gemma4_e4b_base` to the `sec41` `bf16` base agreement table (exact same `3,598` train /
`1,000` held-out neutral passages, top-256 PCA at RMS 1, 10-round equal-weight GPA, depths
`30/50/70/85%`, and 10k passage-bootstrap 95% CIs as `83047532` / `0b97b5b`), and reports:
  1. `gemma4_e4b_base` vs. `gemma4_31b_base` pairwise agreement in the 6-model GPA frame;
  2. Each Gemma's agreement with the four small base families (`qwen35_9b_base`,
     `llama31_8b_base`, `mistral7b_base`, `olmo3_7b_base`) — reporting BOTH:
       - each Gemma's median pairwise agreement across the 4 small families (PRIMARY for Reading),
       - each Gemma's agreement with the mean of the 4 small families (COMPANION), and
       - all 6 models' `vs_mean_of_others` plus the 4 small families' own median `vs_others` &
         median pairwise agreement.

Locked Reading (Author's 2026-12-04 ~18:45 PT, verbatim):
  `"Gemma family signature"` if `E4B-31B` pairwise agreement exceeds BOTH Gemmas' agreement
  with the small median by `>= 0.05`.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

import run_exploratory_bf16_big_vs_small_agreement_cpu as BA

SEED_GF = 202612049
DEPTHS_SEC41 = (30, 50, 70, 85)
N_BOOT = 10000
GEMMA_PAIR = ("gemma4_e4b_base", "gemma4_31b_base")
SMALL_4 = ("qwen35_9b_base", "llama31_8b_base", "mistral7b_base", "olmo3_7b_base")
ALL_6 = GEMMA_PAIR + SMALL_4


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def _ci95(arr: np.ndarray) -> list[float]:
    return [round(float(np.quantile(arr, 0.025)), 5), round(float(np.quantile(arr, 0.975)), 5)]


def evaluate_gemma_family_at_depth(
    aligned_ev: dict[str, np.ndarray],
    gemma_pair: tuple[str, str],
    small_keys: tuple[str, ...],
    ev_gids: np.ndarray,
    n_groups: int,
    boot_idx: np.ndarray,
) -> dict[str, Any]:
    g_e4b, g_31b = gemma_pair
    all_keys = list(gemma_pair) + list(small_keys)

    # 1. Standard vs_mean_of_others for all 6 models (tinyarch agreement)
    vs_others: dict[str, Any] = {}
    vs_others_boot: dict[str, np.ndarray] = {}
    for mk in all_keys:
        others = [o for o in all_keys if o != mk]
        mean_o = np.mean([aligned_ev[o] for o in others], axis=0)
        m = BA.agreement_metrics_exact(aligned_ev[mk], mean_o)
        rb = BA._passage_bootstrap_per_dir_r(aligned_ev[mk], mean_o, ev_gids, n_groups, boot_idx)
        vs_others_boot[mk] = rb
        vs_others[mk] = {**m, "per_dir_pearson_r_ci95": _ci95(rb)}

    # 2. All pairwise agreements in the shared 6-model GPA frame
    pairwise: dict[str, Any] = {}
    pairwise_boot: dict[tuple[str, str], np.ndarray] = {}
    for i, m1 in enumerate(all_keys):
        for m2 in all_keys[i + 1 :]:
            m = BA.agreement_metrics_exact(aligned_ev[m1], aligned_ev[m2])
            rb = BA._passage_bootstrap_per_dir_r(aligned_ev[m1], aligned_ev[m2], ev_gids, n_groups, boot_idx)
            pairwise_boot[(m1, m2)] = rb
            pairwise_boot[(m2, m1)] = rb
            pairwise[f"{m1}__vs__{m2}"] = {**m, "per_dir_pearson_r_ci95": _ci95(rb)}

    # 3. Each Gemma vs the 4 small families:
    #    (a) median of its 4 pairwise agreements with the 4 small families (PRIMARY)
    #    (b) agreement with the mean of the 4 small families (COMPANION)
    small_mean_ev = np.mean([aligned_ev[s] for s in small_keys], axis=0)
    gemma_vs_small: dict[str, Any] = {}
    gemma_med_pw_small_obs: dict[str, float] = {}
    gemma_med_pw_small_boot: dict[str, np.ndarray] = {}
    gemma_vs_sm_mean_obs: dict[str, float] = {}
    gemma_vs_sm_mean_boot: dict[str, np.ndarray] = {}

    for gk in gemma_pair:
        per_s_obs = {}
        per_s_boots = []
        for sk in small_keys:
            m = BA.agreement_metrics_exact(aligned_ev[gk], aligned_ev[sk])
            rb = pairwise_boot[(gk, sk)]
            per_s_obs[sk] = round(m["per_dir_pearson_r"], 5)
            per_s_boots.append(rb)
        med_obs = float(np.median(list(per_s_obs.values())))
        med_boot = np.median(np.stack(per_s_boots, axis=0), axis=0)
        gemma_med_pw_small_obs[gk] = med_obs
        gemma_med_pw_small_boot[gk] = med_boot

        mm = BA.agreement_metrics_exact(aligned_ev[gk], small_mean_ev)
        mb = BA._passage_bootstrap_per_dir_r(aligned_ev[gk], small_mean_ev, ev_gids, n_groups, boot_idx)
        gemma_vs_sm_mean_obs[gk] = mm["per_dir_pearson_r"]
        gemma_vs_sm_mean_boot[gk] = mb

        gemma_vs_small[gk] = {
            "pairwise_vs_each_small4": per_s_obs,
            "median_pairwise_vs_small4_r": round(med_obs, 5),
            "median_pairwise_vs_small4_ci95": _ci95(med_boot),
            "vs_small4_mean": {**mm, "per_dir_pearson_r_ci95": _ci95(mb)},
        }

    # 4. Small-4 reference medians (vs_others & internal pairwise)
    sm_vs_o_med_obs = float(np.median([vs_others[s]["per_dir_pearson_r"] for s in small_keys]))
    sm_vs_o_med_boot = np.median(np.stack([vs_others_boot[s] for s in small_keys], axis=0), axis=0)
    sm_pw_list_obs, sm_pw_list_boot = [], []
    for i, s1 in enumerate(small_keys):
        for s2 in small_keys[i + 1 :]:
            sm_pw_list_obs.append(pairwise[f"{s1}__vs__{s2}"]["per_dir_pearson_r"])
            sm_pw_list_boot.append(pairwise_boot[(s1, s2)])
    sm_pw_med_obs = float(np.median(sm_pw_list_obs))
    sm_pw_med_boot = np.median(np.stack(sm_pw_list_boot, axis=0), axis=0)

    # 5. Locked Reading ("Gemma family signature"):
    #    E4B-31B pairwise exceeds BOTH Gemmas' agreement with the small median by >= 0.05!
    e4b_31b_obs = pairwise[f"{g_e4b}__vs__{g_31b}"]["per_dir_pearson_r"]
    e4b_31b_boot = pairwise_boot[(g_e4b, g_31b)]

    max_gemma_med_pw_obs = max(gemma_med_pw_small_obs[g_e4b], gemma_med_pw_small_obs[g_31b])
    max_gemma_med_pw_boot = np.maximum(gemma_med_pw_small_boot[g_e4b], gemma_med_pw_small_boot[g_31b])
    margin_vs_med_pw_obs = e4b_31b_obs - max_gemma_med_pw_obs
    margin_vs_med_pw_boot = e4b_31b_boot - max_gemma_med_pw_boot

    # Companion check against each Gemma's agreement with the small4 MEAN (stricter, since averaging reduces noise)
    max_gemma_sm_mean_obs = max(gemma_vs_sm_mean_obs[g_e4b], gemma_vs_sm_mean_obs[g_31b])
    max_gemma_sm_mean_boot = np.maximum(gemma_vs_sm_mean_boot[g_e4b], gemma_vs_sm_mean_boot[g_31b])
    margin_vs_sm_mean_obs = e4b_31b_obs - max_gemma_sm_mean_obs
    margin_vs_sm_mean_boot = e4b_31b_boot - max_gemma_sm_mean_boot

    return {
        "vs_mean_of_others_6models": vs_others,
        "pairwise_in_6model_gpa_frame": pairwise,
        "gemma_vs_small4": gemma_vs_small,
        "small4_reference": {
            "small4_median_vs_others_r": round(sm_vs_o_med_obs, 5),
            "small4_median_vs_others_ci95": _ci95(sm_vs_o_med_boot),
            "small4_internal_median_pairwise_r": round(sm_pw_med_obs, 5),
            "small4_internal_median_pairwise_ci95": _ci95(sm_pw_med_boot),
        },
        "reading_gemma_family_signature": {
            "e4b_vs_31b_pairwise_r": round(e4b_31b_obs, 5),
            "e4b_vs_31b_pairwise_ci95": _ci95(e4b_31b_boot),
            "e4b_median_pairwise_vs_small4_r": round(gemma_med_pw_small_obs[g_e4b], 5),
            "g31b_median_pairwise_vs_small4_r": round(gemma_med_pw_small_obs[g_31b], 5),
            "PRIMARY_margin_vs_max_gemma_small_median_pw": round(margin_vs_med_pw_obs, 5),
            "PRIMARY_margin_ci95": _ci95(margin_vs_med_pw_boot),
            "PRIMARY_clears_005_point": bool(margin_vs_med_pw_obs >= 0.05),
            "PRIMARY_clears_005_ci95_lower_gt_0": bool(
                margin_vs_med_pw_obs >= 0.05 and float(np.quantile(margin_vs_med_pw_boot, 0.025)) > 0.0
            ),
            "COMPANION_e4b_vs_small4_mean_r": round(gemma_vs_sm_mean_obs[g_e4b], 5),
            "COMPANION_g31b_vs_small4_mean_r": round(gemma_vs_sm_mean_obs[g_31b], 5),
            "COMPANION_margin_vs_max_gemma_small4_mean": round(margin_vs_sm_mean_obs, 5),
            "COMPANION_margin_ci95": _ci95(margin_vs_sm_mean_boot),
            "COMPANION_clears_005_point": bool(margin_vs_sm_mean_obs >= 0.05),
        },
    }


def run_analysis(args: argparse.Namespace) -> None:
    t0 = time.time()
    sec41_dir: Path = args.sec41_dir
    models_meta = {}
    for mk in ALL_6:
        npz_p = sec41_dir / f"sec41_states_{mk}.npz"
        assert npz_p.exists(), f"Missing cached sec41 state: {npz_p}"
        meta_p = sec41_dir / f"meta_b2_{mk}.json"
        m_info = json.loads(meta_p.read_text(encoding="utf-8")) if meta_p.exists() else {}
        models_meta[mk] = {
            "role": "gemma" if mk in GEMMA_PAIR else "small4",
            "npz_sha256": sha256_file(npz_p),
            "model_id": m_info.get("model_id") or m_info.get("hf_id"),
            "precision": m_info.get("precision") or "bf16",
        }

    rng = np.random.default_rng(SEED_GF)
    boot_s41 = rng.integers(0, 1000, size=(N_BOOT, 1000))
    gids_s41 = np.arange(1000, dtype=np.int32)
    tr_m = np.arange(4598) < 3598
    ev_m = ~tr_m

    by_depth: dict[str, Any] = {}
    print(f"[GEMMA_FAM] Running 6-model Sec. 4.1 bf16 base agreement (E4B + 31B + 4 smalls, 30/50/70/85%)...", flush=True)
    for d in DEPTHS_SEC41:
        td = time.time()
        Z_s41 = {}
        for mk in ALL_6:
            z = np.load(sec41_dir / f"sec41_states_{mk}.npz")
            Xtr = z[f"tr_word_mean_{d}"].astype(np.float64)
            Xev = z[f"ev_word_mean_{d}"].astype(np.float64)
            assert Xtr.shape[0] == 3598 and Xev.shape[0] == 1000, (mk, d, Xtr.shape, Xev.shape)
            mu = Xtr.mean(0, keepdims=True)
            Xc = Xtr - mu
            vals, vecs = np.linalg.eigh((Xc.T @ Xc) / float(len(Xtr)))
            V = vecs[:, np.argsort(vals)[::-1][:256]]
            Z_s41[mk] = np.vstack([(Xtr - mu) @ V, (Xev - mu) @ V])
        _, al_ev = BA.fit_gpa_train_transform_eval(Z_s41, tr_m, ev_m)
        res_d = evaluate_gemma_family_at_depth(al_ev, GEMMA_PAIR, SMALL_4, gids_s41, 1000, boot_s41)
        by_depth[f"d{d}"] = res_d
        rg = res_d["reading_gemma_family_signature"]
        print(
            f"  [d{d}] E4B-31B={rg['e4b_vs_31b_pairwise_r']:.4f} | "
            f"E4B_medSm={rg['e4b_median_pairwise_vs_small4_r']:.4f} "
            f"31B_medSm={rg['g31b_median_pairwise_vs_small4_r']:.4f} | "
            f"margin_medPW={rg['PRIMARY_margin_vs_max_gemma_small_median_pw']:+.4f} "
            f"CI={rg['PRIMARY_margin_ci95']} (>=0.05:{rg['PRIMARY_clears_005_point']}) | "
            f"margin_smMean={rg['COMPANION_margin_vs_max_gemma_small4_mean']:+.4f} ({time.time()-td:.1f}s)",
            flush=True,
        )

    n_clear_all4 = sum(int(by_depth[f"d{d}"]["reading_gemma_family_signature"]["PRIMARY_clears_005_point"]) for d in DEPTHS_SEC41)
    n_clear_50_85 = sum(int(by_depth[f"d{d}"]["reading_gemma_family_signature"]["PRIMARY_clears_005_point"]) for d in (50, 70, 85))
    n_clear_mean_50_85 = sum(int(by_depth[f"d{d}"]["reading_gemma_family_signature"]["COMPANION_clears_005_point"]) for d in (50, 70, 85))

    report = {
        "status": "EXPLORATORY_GEMMA_FAMILY_SEC41_AGREEMENT_COMPLETE",
        "authority_ref": "Author's Reply (2026-12-04 ~18:45 PT) Point 2 — CPU Only, Cached Sec. 4.1 bf16 Base States",
        "zero_text_stored": True,
        "script_sha256": sha256_file(Path(__file__).resolve()),
        "locked_reading": "'Gemma family signature' if E4B-31B pairwise exceeds both Gemmas' agreement with the small median by >= 0.05.",
        "models_meta": models_meta,
        "split_counts": {"n_train_passages": 3598, "n_heldout_passages": 1000, "top_k": 256, "gpa_rounds": 10},
        "headline_verdict": {
            "depths_clearing_005_of_4_30_85_vs_small_median_pw": f"{n_clear_all4}/4",
            "depths_clearing_005_of_3_50_85_vs_small_median_pw": f"{n_clear_50_85}/3",
            "depths_clearing_005_of_3_50_85_vs_small_mean": f"{n_clear_mean_50_85}/3",
            "gemma_family_signature_50_85_PRIMARY": "MET" if n_clear_50_85 == 3 else ("PARTIAL" if n_clear_50_85 > 0 else "NOT_MET"),
        },
        "by_depth": by_depth,
        "elapsed_sec": round(time.time() - t0, 2),
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"\n[GEMMA_FAM_DONE] {args.out_json.name} sha={sha256_file(args.out_json)[:12]} elapsed={report['elapsed_sec']}s", flush=True)


def run_self_test() -> None:
    print("=== Running Gemma-Family Sec. 4.1 Agreement --mode self_test (CPU only) ===")
    rng = np.random.default_rng(SEED_GF)
    N, k = 300, 16
    tr_m = np.arange(N) < 200
    ev_m = ~tr_m
    gids = np.arange(100, dtype=np.int32)
    boot_i = rng.integers(0, 100, size=(200, 100))

    Z_comm = rng.standard_normal((N, 8))
    Z_gemma = rng.standard_normal((N, 8))
    Z_by_m = {}
    for mk in ("g_e4b", "g_31b"):
        Q, _ = np.linalg.qr(rng.standard_normal((k, k)))
        Z_by_m[mk] = np.hstack([Z_comm * 1.2, Z_gemma * 1.6]) @ Q.T + rng.standard_normal((N, k)) * 0.1
    for mk in ("s1", "s2", "s3", "s4"):
        Q, _ = np.linalg.qr(rng.standard_normal((k, k)))
        Z_by_m[mk] = np.hstack([Z_comm * 1.6, rng.standard_normal((N, 8)) * 0.6]) @ Q.T + rng.standard_normal((N, k)) * 0.1

    _, al_ev = BA.fit_gpa_train_transform_eval(Z_by_m, tr_m, ev_m)
    res = evaluate_gemma_family_at_depth(al_ev, ("g_e4b", "g_31b"), ("s1", "s2", "s3", "s4"), gids, 100, boot_i)
    rg = res["reading_gemma_family_signature"]
    assert rg["PRIMARY_clears_005_ci95_lower_gt_0"], rg
    print(f"  [PASS] Planted Gemma-family signature detected (E4B-31B={rg['e4b_vs_31b_pairwise_r']:.4f} vs medSm={rg['e4b_median_pairwise_vs_small4_r']:.4f}/{rg['g31b_median_pairwise_vs_small4_r']:.4f}, margin={rg['PRIMARY_margin_vs_max_gemma_small_median_pw']:+.4f})")
    print("SELF_TEST_ALL_PASSED_OK")


def main() -> None:
    ap = argparse.ArgumentParser(description="Exploratory Gemma-Family Check on Sec. 4.1 bf16 Base Agreement (CPU Only)")
    ap.add_argument("--mode", required=True, choices=("self_test", "run"))
    ap.add_argument("--sec41-dir", type=Path, default=Path("/tmp/sec41_states"))
    ap.add_argument("--out-json", type=Path, default=Path("/tmp/exploratory_gemma_family_sec41_agreement_report.json"))
    args = ap.parse_args()
    if args.mode == "self_test":
        run_self_test()
    else:
        run_analysis(args)


if __name__ == "__main__":
    main()
