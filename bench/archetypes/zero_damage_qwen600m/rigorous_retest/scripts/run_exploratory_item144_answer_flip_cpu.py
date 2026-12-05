#!/usr/bin/env python3
"""
Exploratory Item 144 (Author Addition 2, 2026-11-30 19:43 PT) — Answer-Flip Analysis (CPU-Only).

STATUS: EXPLORATORY_UNREGISTERED (Pre-committed BEFORE running; CPU-only on Stage 0 per-item vectors
and saved ARN census teacher choices; zero ARN text stored in repo/JSON/logs; stdout emits allow-listed
`[ITEM144 ...]` lines only).

Question:
  From the Item 142 Stage 0 per-item vectors (`raw` format, 1,095 items), among ARN items where a trained
  student's choice differs from the untouched student's (`a_{s,i} != b_i`), what share moved toward
  `gemma4_31b`'s choice (`a_{s,i} == g_i`) and what share moved toward `qwen38_27b`'s choice (`a_{s,i} == q_i`)?
  Arms: `T1`, `T1s`, `T2`, `T2s` at `x4` and `x16`, `raw` format, with 10k item-bootstrap 95% CIs
  (resampling the 1,095 items with replacement so cross-seed item correlation is preserved).

Teacher-choice provenance check (verified before scoring):
  - Census file `arn_skill_census_ckpt_v2.json` (`cond1_zero_shot_raw`) uses the exact same `R2_PROMPT_TEMPLATE`,
    both option orders (`AB` & `BA`) averaged, exact 1,095 ARN items in identical ID order `1..1095`, and native
    BOS (`gemma4_31b began_with_bos=True id=2`, `qwen38_27b began_with_bos=False native: none`).
  - Quantization note recorded explicitly: census teacher choices were computed on Mac MLX (`gemma4_31b` 4-bit,
    `qwen38_27b` 8-bit) with 4 exact zero-margin ties on Gemma and 40 on Qwen3.8; both all-1095 and
    zero-tie-excluded sensitivities are reported, along with the disagreement subset (`gemma != qwen38`),
    direction toward the true analogy (`a == 1`), chance baseline (`P(teacher != base)`), and per-partition slices.
"""
import argparse
import hashlib
import json
from pathlib import Path
import time
import zlib

import numpy as np

ARMS = ("T1", "T1s", "T2", "T2s")
DOSES = ("x4", "x16")
PARTITIONS = ("far_vs_near", "near_vs_far", "far_vs_far", "near_vs_near")


def _det_seed(tag: str) -> int:
    return int(zlib.crc32(tag.encode("utf-8")) & 0x7FFFFFFF)


def _sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def _boot_ratio_ci(num_i: np.ndarray, den_i: np.ndarray, seed: int, n_boot: int = 10000) -> dict:
    """Item-cluster bootstrap 95% CI for pooled ratio sum_i num_i / sum_i den_i across seeds."""
    nv = np.asarray(num_i, dtype=np.float64)
    dv = np.asarray(den_i, dtype=np.float64)
    n = len(nv)
    tot_den = float(dv.sum())
    if tot_den <= 0.0:
        return {"obs": None, "ci95": [None, None], "den_total": 0.0, "num_total": 0.0}
    obs = float(nv.sum() / tot_den)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    ns = nv[idx].sum(axis=1)
    ds = dv[idx].sum(axis=1)
    valid = ds > 0.0
    if not np.any(valid):
        return {"obs": round(obs, 5), "ci95": [None, None], "den_total": round(tot_den, 2), "num_total": round(float(nv.sum()), 2)}
    boots = ns[valid] / ds[valid]
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return {
        "obs": round(obs, 5),
        "ci95": [round(float(lo), 5), round(float(hi), 5)],
        "den_total_across_seeds": round(tot_den, 2),
        "num_total_across_seeds": round(float(nv.sum()), 2),
    }


def _boot_diff_of_ratios_ci(num1_i: np.ndarray, num2_i: np.ndarray, den_i: np.ndarray, seed: int, n_boot: int = 10000) -> dict:
    n1 = np.asarray(num1_i, dtype=np.float64)
    n2 = np.asarray(num2_i, dtype=np.float64)
    dv = np.asarray(den_i, dtype=np.float64)
    tot_den = float(dv.sum())
    if tot_den <= 0.0:
        return {"obs": None, "ci95": [None, None], "excludes_zero": False}
    obs = float((n1.sum() - n2.sum()) / tot_den)
    rng = np.random.default_rng(seed)
    n = len(dv)
    idx = rng.integers(0, n, size=(n_boot, n))
    ds = dv[idx].sum(axis=1)
    valid = ds > 0.0
    boots = (n1[idx].sum(axis=1)[valid] - n2[idx].sum(axis=1)[valid]) / ds[valid]
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return {
        "obs": round(obs, 5),
        "ci95": [round(float(lo), 5), round(float(hi), 5)],
        "excludes_zero": bool(lo > 0.0 or hi < 0.0),
        "sig_gt_0": bool(lo > 0.0),
        "sig_lt_0": bool(hi < 0.0),
    }


def _analyze_slice(
    arm_h: np.ndarray,
    base_h: np.ndarray,
    g_h: np.ndarray,
    q_h: np.ndarray,
    mask: np.ndarray,
    g_nz: np.ndarray,
    q_nz: np.ndarray,
    seed_tag: str,
) -> dict:
    """arm_h: (S, N) uint8; base_h, g_h, q_h: (N,) uint8; mask: (N,) bool."""
    ah = arm_h[:, mask]
    bh = base_h[mask][None, :]
    gh = g_h[mask][None, :]
    qh = q_h[mask][None, :]
    gnz = g_nz[mask]
    qnz = q_nz[mask]
    n_seeds, n_items = ah.shape

    flips = (ah != bh)  # (S, n_items)
    flip_cnt_i = flips.sum(axis=0).astype(np.float64)  # per-item count across seeds
    to_g_i = (flips & (ah == gh)).sum(axis=0).astype(np.float64)
    to_q_i = (flips & (ah == qh)).sum(axis=0).astype(np.float64)
    to_correct_i = (flips & (ah == 1)).sum(axis=0).astype(np.float64)

    # Disagreement subset where Gemma != Qwen3.8
    dis_mask = (g_h[mask] != q_h[mask])
    dis_flip_i = (flips & dis_mask[None, :]).sum(axis=0).astype(np.float64)
    dis_to_g_i = (flips & dis_mask[None, :] & (ah == gh)).sum(axis=0).astype(np.float64)

    # Non-zero-teacher-margin sensitivity
    nz_both = gnz & qnz
    nz_flip_i = (flips & nz_both[None, :]).sum(axis=0).astype(np.float64)
    nz_to_g_i = (flips & nz_both[None, :] & (ah == gh)).sum(axis=0).astype(np.float64)
    nz_to_q_i = (flips & nz_both[None, :] & (ah == qh)).sum(axis=0).astype(np.float64)

    per_seed = []
    for s in range(n_seeds):
        nf = int(flips[s].sum())
        per_seed.append({
            "n_flips": nf,
            "share_toward_gemma": round(float((flips[s] & (ah[s] == g_h[mask])).sum() / nf), 5) if nf else None,
            "share_toward_qwen38": round(float((flips[s] & (ah[s] == q_h[mask])).sum() / nf), 5) if nf else None,
            "share_toward_correct": round(float((flips[s] & (ah[s] == 1)).sum() / nf), 5) if nf else None,
        })

    # Chance reference: if a random subset of items flipped from base, what share would match teacher?
    # Note: on any flip, a == t iff t != base!
    chance_g = float((g_h[mask] != base_h[mask]).mean())
    chance_q = float((q_h[mask] != base_h[mask]).mean())
    chance_correct = float((base_h[mask] == 0).mean())

    return {
        "n_items_in_slice": int(n_items),
        "mean_flips_per_seed": round(float(flips.sum() / n_seeds), 2),
        "flip_rate_mean": round(float(flips.mean()), 5),
        "n_items_flipped_any_seed": int((flip_cnt_i > 0).sum()),
        "n_items_flipped_majority_seeds": int((flip_cnt_i >= (n_seeds / 2.0)).sum()),
        "chance_baseline_if_random_flip": {
            "toward_gemma_P_g_ne_base": round(chance_g, 5),
            "toward_qwen38_P_q_ne_base": round(chance_q, 5),
            "toward_correct_P_base_wrong": round(chance_correct, 5),
        },
        "share_toward_gemma": _boot_ratio_ci(to_g_i, flip_cnt_i, _det_seed(f"144|{seed_tag}|g")),
        "share_toward_qwen38": _boot_ratio_ci(to_q_i, flip_cnt_i, _det_seed(f"144|{seed_tag}|q")),
        "diff_gemma_minus_qwen38": _boot_diff_of_ratios_ci(to_g_i, to_q_i, flip_cnt_i, _det_seed(f"144|{seed_tag}|g_minus_q")),
        "share_toward_correct": _boot_ratio_ci(to_correct_i, flip_cnt_i, _det_seed(f"144|{seed_tag}|corr")),
        "teacher_disagreement_subset": {
            "n_disagree_items_in_slice": int(dis_mask.sum()),
            "mean_flips_on_disagree_per_seed": round(float(dis_flip_i.sum() / n_seeds), 2),
            "share_toward_gemma_given_g_ne_q": _boot_ratio_ci(dis_to_g_i, dis_flip_i, _det_seed(f"144|{seed_tag}|dis_g")),
        },
        "sensitivity_nonzero_teacher_margin": {
            "n_items_both_teachers_nonzero": int(nz_both.sum()),
            "share_toward_gemma": _boot_ratio_ci(nz_to_g_i, nz_flip_i, _det_seed(f"144|{seed_tag}|nz_g")),
            "share_toward_qwen38": _boot_ratio_ci(nz_to_q_i, nz_flip_i, _det_seed(f"144|{seed_tag}|nz_q")),
            "diff_gemma_minus_qwen38": _boot_diff_of_ratios_ci(nz_to_g_i, nz_to_q_i, nz_flip_i, _det_seed(f"144|{seed_tag}|nz_diff")),
        },
        "per_seed": per_seed,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage0-hits-npz", type=Path, required=True)
    ap.add_argument("--census-ckpt-json", type=Path, required=True)
    ap.add_argument("--out-json", type=Path, required=True)
    args = ap.parse_args()

    t0 = time.time()
    script_sha = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    stage0_sha = _sha256_file(args.stage0_hits_npz)
    census_sha = _sha256_file(args.census_ckpt_json)

    z = np.load(args.stage0_hits_npz, allow_pickle=True)
    arn_cats = z["arn_cats"]
    base_h = z["base__arn_raw_hit"].astype(np.uint8)
    n_items = len(base_h)
    assert n_items == 1095, f"Expected 1,095 ARN items, got {n_items}"

    census = json.loads(args.census_ckpt_json.read_text(encoding="utf-8"))
    g_raw = census["gemma4_31b"]["cond1_zero_shot_raw"]
    q_raw = census["qwen38_27b"]["cond1_zero_shot_raw"]
    s_raw = census["student_qwen06b"]["cond1_zero_shot_raw"]
    assert len(g_raw["hits"]) == n_items and len(q_raw["hits"]) == n_items
    expected_arn_ids = [str(i) for i in range(1, 1097) if i != 753]
    assert [str(x) for x in g_raw["ids"]] == [str(x) for x in q_raw["ids"]] == [str(x) for x in s_raw["ids"]] == expected_arn_ids

    g_h = np.array([1 if float(x) > 0.5 else 0 for x in g_raw["hits"]], dtype=np.uint8)
    q_h = np.array([1 if float(x) > 0.5 else 0 for x in q_raw["hits"]], dtype=np.uint8)
    g_m = np.array(g_raw["margins"], dtype=np.float64)
    q_m = np.array(q_raw["margins"], dtype=np.float64)
    g_nz = (g_m != 0.0)
    q_nz = (q_m != 0.0)

    # Sanity check: compare base FP32 Stage 0 student vs census MLX student agreement
    s_h = np.array([1 if float(x) > 0.5 else 0 for x in s_raw["hits"]], dtype=np.uint8)
    base_vs_census_agree = float((base_h == s_h).mean())
    base_vs_g_agree = float((base_h == g_h).mean())
    base_vs_q_agree = float((base_h == q_h).mean())
    g_vs_q_agree = float((g_h == q_h).mean())

    all_mask = np.ones(n_items, dtype=bool)
    part_masks = {p: (arn_cats == p) for p in PARTITIONS}

    passes_out = {}
    for ptag in ("120c_frozen", "120d_trainable"):
        p_out = {}
        for dose in DOSES:
            p_out[dose] = {}
            for arm in ARMS:
                key = f"{ptag}__{dose}__{arm}__arn_raw_hit"
                if key not in z:
                    continue
                arm_h = z[key].astype(np.uint8)
                rec = {
                    "all_1095": _analyze_slice(arm_h, base_h, g_h, q_h, all_mask, g_nz, q_nz, f"{ptag}|{dose}|{arm}|all"),
                    "by_partition": {
                        p: _analyze_slice(arm_h, base_h, g_h, q_h, part_masks[p], g_nz, q_nz, f"{ptag}|{dose}|{arm}|{p}")
                        for p in PARTITIONS
                    },
                }
                p_out[dose][arm] = rec
                a = rec["all_1095"]
                print(
                    f"[ITEM144] {ptag} {dose} {arm} | flips/seed={a['mean_flips_per_seed']:.1f} | "
                    f"->gemma={a['share_toward_gemma']['obs']} {a['share_toward_gemma']['ci95']} "
                    f"(chance={a['chance_baseline_if_random_flip']['toward_gemma_P_g_ne_base']:.4f}) | "
                    f"->qwen38={a['share_toward_qwen38']['obs']} {a['share_toward_qwen38']['ci95']} "
                    f"(chance={a['chance_baseline_if_random_flip']['toward_qwen38_P_q_ne_base']:.4f}) | "
                    f"g-q={a['diff_gemma_minus_qwen38']['obs']} {a['diff_gemma_minus_qwen38']['ci95']} | "
                    f"disagree->g={a['teacher_disagreement_subset']['share_toward_gemma_given_g_ne_q']['obs']}",
                    flush=True,
                )
        passes_out[ptag] = p_out

    rep = {
        "status": "COMPLETE",
        "exploratory_only": True,
        "item": "Item 144 (Addition 2) — ARN Answer-Flip Analysis Toward gemma4_31b vs qwen38_27b (Raw Format, x4 & x16)",
        "zero_arn_text_stored": True,
        "script_sha256": script_sha,
        "stage0_hits_npz_sha256": stage0_sha,
        "census_ckpt_json_sha256": census_sha,
        "teacher_choice_provenance": {
            "source": "saved_local_census_ckpt_v2_cond1_zero_shot_raw",
            "prompt_and_option_order_match_item102": True,
            "prompt_template": "R2_PROMPT_TEMPLATE (exact match, order-averaged AB & BA)",
            "item_id_alignment_1_to_1095": True,
            "gemma4_31b_native_bos_verified": bool(g_raw.get("began_with_bos", False)),
            "qwen38_27b_native_bos_verified": bool(not q_raw.get("began_with_bos", True)),
            "gemma4_31b_quantization_note": "Mac MLX 4-bit (census); 4 exact zero-margin ties out of 1,095",
            "qwen38_27b_quantization_note": "Mac MLX 8-bit (census); 40 exact zero-margin ties out of 1,095",
            "base_student_fp32_vs_census_mlx_agreement": round(base_vs_census_agree, 5),
            "base_vs_gemma_agreement": round(base_vs_g_agree, 5),
            "base_vs_qwen38_agreement": round(base_vs_q_agree, 5),
            "gemma_vs_qwen38_agreement": round(g_vs_q_agree, 5),
            "gemma_acc_all1095": round(float(g_h.mean()), 5),
            "qwen38_acc_all1095": round(float(q_h.mean()), 5),
            "base_student_acc_all1095": round(float(base_h.mean()), 5),
        },
        "passes": passes_out,
        "elapsed_sec": round(time.time() - t0, 2),
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
    print(f"[ITEM144] ALL_DONE out={args.out_json.name} elapsed_s={rep['elapsed_sec']}", flush=True)


if __name__ == "__main__":
    main()
