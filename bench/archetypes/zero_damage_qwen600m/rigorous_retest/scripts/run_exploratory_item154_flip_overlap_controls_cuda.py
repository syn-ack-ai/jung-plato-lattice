#!/usr/bin/env python3
"""Exploratory Item 154 Flip-Overlap Controls (Referee Note 2026-12-01 09:06 PT, Section B.1 & B.2).

Zero training. Runs ONE fp32 forward pass of untouched `Qwen/Qwen3-0.6B-Base` (both orders) on ARN
to obtain exact per-item absolute margins, verifies 1,095/1,095 identity against `base__arn_raw_hit`
in `item154_hits_local.npz` (`9e4f6588...`), and computes:
  - B.1: Reverse-direction flip overlap (flips AWAY from surface: fvn gained, nvf lost, fvf gained, nvn lost)
  - B.2: 5-bin margin-matched expected overlap and 10,000-draw within-bin permutation p-value
         for BOTH toward-surface AND away-from-surface flips (`T1b x1` & `T1b x4` vs `plain_ce x8`).

Counts and hashes only; ZERO ARN text stored.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import sys
import time

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import run_exploratory_item102_teacher_dose_grid_cuda as I102
import run_exploratory_item142_stageA_s1_cuda as SA

PARTITIONS = ("far_vs_near", "near_vs_far", "far_vs_far", "near_vs_near")


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _det_seed(tag: str) -> int:
    return int(hashlib.sha256(tag.encode()).hexdigest()[:8], 16) % (2**31 - 1)


def _hypergeom_upper_p(N: int, nA: int, nB: int, obs: int) -> float:
    if N <= 0 or nA == 0 or nB == 0:
        return 1.0
    p = 0.0
    denom = math.comb(N, nB)
    for k in range(obs, min(nA, nB) + 1):
        if N - nA >= nB - k:
            p += (math.comb(nA, k) * math.comb(N - nA, nB - k)) / denom
    return float(min(1.0, p))


def _analyze_cell(
    name_a: str,
    mat_a: np.ndarray,
    name_b: str,
    mat_b: np.ndarray,
    base_hit: np.ndarray,
    abs_margin: np.ndarray,
    cats: np.ndarray,
    part: str,
    direction: str,
    n_bins: int = 5,
    n_perm: int = 10000,
) -> dict:
    pm = (cats == part)
    if direction == "lost":
        elig = pm & (base_hit > 0.5)
        fa = (mat_a[:, elig].mean(0) < 0.5)  # >= 3/5 seeds flipped 1->0
        fb = (mat_b[:, elig].mean(0) < 0.5)
    elif direction == "gained":
        elig = pm & (base_hit < 0.5)
        fa = (mat_a[:, elig].mean(0) > 0.5)  # >= 3/5 seeds flipped 0->1
        fb = (mat_b[:, elig].mean(0) > 0.5)
    else:
        raise ValueError(direction)

    N = int(elig.sum())
    nA = int(fa.sum())
    nB = int(fb.sum())
    obs = int((fa & fb).sum())
    exp_unif = (nA * nB / N) if N > 0 else 0.0
    ratio_unif = (obs / exp_unif) if exp_unif > 0 else None
    p_unif = _hypergeom_upper_p(N, nA, nB, obs)

    # B.2: Split eligible items into 5 equal-size bins by untouched |margin|
    am_e = abs_margin[elig]
    order = np.argsort(am_e, kind="mergesort")
    bin_indices = np.array_split(order, n_bins)

    exp_5bin = 0.0
    bin_details = []
    rng = np.random.default_rng(_det_seed(f"154_ctrl|{name_a}|{name_b}|{part}|{direction}"))
    perm_totals = np.zeros(n_perm, dtype=np.int32)

    for bi, idxs in enumerate(bin_indices):
        nb = int(len(idxs))
        fa_b = fa[idxs]
        fb_b = fb[idxs]
        nAb = int(fa_b.sum())
        nBb = int(fb_b.sum())
        ob_b = int((fa_b & fb_b).sum())
        eb = (nAb * nBb / nb) if nb > 0 else 0.0
        exp_5bin += eb
        bin_details.append({
            "bin": bi,
            "n_elig": nb,
            "abs_margin_min": round(float(am_e[idxs].min()), 5) if nb > 0 else None,
            "abs_margin_max": round(float(am_e[idxs].max()), 5) if nb > 0 else None,
            "nA": nAb,
            "nB": nBb,
            "obs": ob_b,
            "exp": round(eb, 4),
        })
        if nAb > 0 and nBb > 0:
            # Exact within-bin hypergeometric draw (mathematically identical to shuffling fb_b inside bin b!)
            perm_totals += rng.hypergeometric(ngood=nAb, nbad=nb - nAb, nsample=nBb, size=n_perm)

    ratio_5bin = (obs / exp_5bin) if exp_5bin > 0 else None
    p_perm_exact_tail = float(np.mean(perm_totals >= obs))
    p_perm_plus1 = float((1 + int(np.sum(perm_totals >= obs))) / (n_perm + 1))

    return {
        "partition": part,
        "direction": direction,
        "n_elig": N,
        "n_A": nA,
        "n_B": nB,
        "obs_overlap": obs,
        "pct_of_A_in_B": round(100.0 * obs / nA, 2) if nA > 0 else None,
        "uniform_chance": {
            "expected": round(exp_unif, 4),
            "ratio": round(ratio_unif, 4) if ratio_unif is not None else None,
            "hypergeom_p": float(f"{p_unif:.4e}"),
        },
        "margin_matched_5bin": {
            "expected": round(exp_5bin, 4),
            "ratio": round(ratio_5bin, 4) if ratio_5bin is not None else None,
            "perm_p_10k_ge_obs": round(p_perm_exact_tail, 5),
            "perm_p_10k_plus1": round(p_perm_plus1, 5),
            "perm_mean_check": round(float(perm_totals.mean()), 4),
            "bins": bin_details,
        },
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp263-dir", type=Path, default=I102.EXP263_DIR)
    ap.add_argument("--hits-npz", type=Path, required=True)
    ap.add_argument("--out-json", type=Path, required=True)
    ap.add_argument("--batch-size-ab", type=int, default=16)
    args = ap.parse_args()

    t0 = time.time()
    hits_sha = _sha256_file(args.hits_npz)
    d = dict(np.load(args.hits_npz, allow_pickle=True))
    cats = np.array([str(x) for x in d["arn_cats"]])
    base_hit_saved = d["base__arn_raw_hit"].astype(np.float64)

    # One fp32 forward pass of untouched Qwen/Qwen3-0.6B-Base (both orders) for exact per-item |margin|
    hf_id = "Qwen/Qwen3-0.6B-Base"
    tok = AutoTokenizer.from_pretrained(hf_id)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    tok_A = tok.encode(" A", add_special_tokens=False)[-1]
    tok_B = tok.encode(" B", add_special_tokens=False)[-1]
    arn_csv = args.exp263_dir / "cache/arn_dataset.csv"
    arn_cats_check, arn_raw_pairs, _ = SA._load_arn_raw_and_optional_chat(arn_csv, tok, include_chat=False)
    assert np.array_equal(cats, arn_cats_check), "ARN category order mismatch!"

    dev = torch.device("cuda")
    model = AutoModelForCausalLM.from_pretrained(hf_id, dtype=torch.float32).to(dev)
    model.eval()
    rev_sha = str(getattr(model.config, "_commit_hash", "unknown"))
    _, base_margin, base_hit_live = I102.eval_ab_prompts_fp32(
        model, arn_raw_pairs, tok_A, tok_B, pad_id, dev, args.batch_size_ab
    )
    n_match = int(np.sum(np.isclose(base_hit_live, base_hit_saved, atol=1e-6)))
    assert n_match == 1095, f"Base hit mismatch vs saved hits cache: {n_match}/1095"
    abs_margin = np.abs(base_margin.astype(np.float64))
    print(
        f"[154_CTRL] Verified 1095/1095 exact base_hit parity vs {args.hits_npz.name} (sha={hits_sha[:12]}), "
        f"median |margin|={float(np.median(abs_margin)):.4f}",
        flush=True,
    )

    t1b_x1 = d["x1_T1b_sc1.0__arn_raw_hit"].astype(np.float64)
    t1b_x4 = d["x4_T1b_sc1.0__arn_raw_hit"].astype(np.float64)
    ce_x8 = d["x8_plain_ce_sc1.0__arn_raw_hit"].astype(np.float64)

    toward_specs = [
        ("far_vs_near", "lost"),
        ("near_vs_far", "gained"),
        ("far_vs_far", "lost"),
        ("near_vs_near", "gained"),
    ]
    away_specs = [
        ("far_vs_near", "gained"),
        ("near_vs_far", "lost"),
        ("far_vs_far", "gained"),
        ("near_vs_near", "lost"),
    ]

    results = {"toward_surface": {}, "away_from_surface_B1": {}}
    for grp_name, specs in (("toward_surface", toward_specs), ("away_from_surface_B1", away_specs)):
        print(f"\n=== {grp_name} ===", flush=True)
        for tname, tmat in (("T1b_x1", t1b_x1), ("T1b_x4", t1b_x4)):
            key_c = f"{tname}_vs_plain_ce_x8"
            results[grp_name][key_c] = []
            for part, direc in specs:
                rec = _analyze_cell(tname, tmat, "plain_ce_x8", ce_x8, base_hit_saved, abs_margin, cats, part, direc)
                results[grp_name][key_c].append(rec)
                u = rec["uniform_chance"]
                m = rec["margin_matched_5bin"]
                print(
                    f"  {key_c:22s} | {part:12s} {direc:6s} (N={rec['n_elig']:3d}) | "
                    f"|A|={rec['n_A']:2d} |B|={rec['n_B']:2d} obs={rec['obs_overlap']:2d} | "
                    f"unif={u['expected']:5.2f} ({u['ratio']}x p={u['hypergeom_p']:.2e}) | "
                    f"5bin={m['expected']:5.2f} ({m['ratio']}x perm_p={m['perm_p_10k_ge_obs']:.5f})",
                    flush=True,
                )

    out = {
        "status": "COMPLETE",
        "exploratory_only": True,
        "zero_training": True,
        "zero_arn_text_stored": True,
        "referee_note_ref": "REFEREE NOTE 2026-12-01 09:06 PT Section B.1 & B.2",
        "script_sha256": _sha256_file(Path(__file__)),
        "hits_npz_sha256": hits_sha,
        "model_hf_id": hf_id,
        "model_hf_revision_sha": rev_sha,
        "precision": "float32",
        "base_hit_parity_vs_saved_cache": f"{n_match}/1095",
        "n_margin_bins": 5,
        "n_permutations": 10000,
        "results": results,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"[154_CTRL] DONE saved -> {args.out_json.name} ({out['elapsed_sec']}s)", flush=True)


if __name__ == "__main__":
    main()
