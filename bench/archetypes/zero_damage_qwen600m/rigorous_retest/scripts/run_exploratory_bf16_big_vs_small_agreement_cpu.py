#!/usr/bin/env python3
"""
Pre-Committed Exploratory CPU Diagnostic — Big-vs-Small & Big-vs-Big BF16 Agreement
on Pillar 3 Code Text (Author's Reply 2026-12-04 ~16:40 PT; CPU Only, No Training).

STATUS: EXPLORATORY_CPU_ONLY (PRE-COMMITTED STRICTLY BEFORE RUNNING; REPORTED BEFORE LIVE-SYNC).
Zero GPU, zero training, zero `paper/` edits, zero code text stored.

Exact Protocol (Author's Reply 2026-12-04 ~16:40 PT):
  - Data: Clean `bf16` base teacher top-256 PCA states on the exact same Pillar 3 code rows
    (`scaleup_train_48000.jsonl`, matched depths `30%, 50%, 70%`; note `85%` was not extracted in
    `1ee204fc`/`2e70f63c`, so the `50-85%` reading is evaluated on `50%` & `70%` on Pillar 3 code,
    with a zero-cost `sec41_states` `bf16` base sensitivity table at `30/50/70/85%` reported
    alongside for `gemma4_31b_base` vs. 4 small base teachers).
  - Models on Pillar 3 code (`bf16` base checkpoints):
      * Big (~30B): `gemma4_31b_bf16` (`google/gemma-4-31B`, Item 3A),
                    `olmo3_32b_bf16`  (`allenai/Olmo-3-1125-32B`, Item 3B)
      * Small (7B-8B, available on exact same rows):
                    `llama31_8b_bf16` (`meta-llama/Llama-3.1-8B`, `2fam_bf16`),
                    `mistral7b_bf16`  (`mistralai/Mistral-7B-v0.3`, `2fam_bf16`)
  - Split: Strictly disjoint train / held-out split of shared valid code rows (`80%` train rows
    fit RMS-1 normalization + 10-round equal-weight GPA rotations; `20%` held-out rows evaluate
    ALL agreement scores with 10,000-draw passage-clustered bootstrap 95% CIs!).
  - Metrics (all in the shared GPA-rotated top-256 frame on strictly held-out rows):
      1. Agreement score (tinyarch style): each model's GPA-rotated state vs. the mean of the
         other models, computed PER DIRECTION (`j = 0..255`) and averaged across all 256
         directions:
           - Primary: `per_dir_pearson_r` (mean per-direction Pearson correlation = mean centered
             column cosine across the 256 GPA axes)
           - Companions reported side-by-side: `per_dir_r2` (mean per-direction R^2), `frob_r2`
             (global Frobenius R^2), and `per_point_cos` (mean row cosine).
      2. Big-vs-big:
           - Pairwise agreement of `gemma4_31b_bf16` with `olmo3_32b_bf16` (both GPA-rotated into
             the exact same frame)
           - Each big model's agreement with the small-teacher mean (`mean(llama31_8b, mistral7b)`)
           - Median pairwise agreement among the small teachers (plus all pairwise entries!).
      3. Outlier-muted sensitivity: also reports `gemma4_31b_bf16` & `olmo3_32b_bf16` using their
         `z256_muted10` coordinates beside raw `z256`.
  - Author's Pre-Stated Readings (verbatim, 2026-12-04 ~16:40 PT):
      * Reading 1 (`"Gemma's outlier status is the quantized path"`):
          triggered iff `bf16` Gemma's agreement (vs. mean of others) is within `0.05` of the
          small teachers' median agreement at `50-85%` (i.e. `small_median - gemma <= 0.05` at
          `50%` & `70%` on Pillar 3 code, checked alongside `50/70/85%` on `sec41` bf16 base).
      * Reading 2 (`"big models share their own organization"`):
          triggered iff Gemma-OLMo pairwise agreement exceeds BOTH big models' agreement with the
          small-teacher mean by at least `0.05` (`pair(G, O) - max(ag(G, small_mean), ag(O, small_mean)) >= 0.05`).
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import time
from typing import Any

import numpy as np

DEPTHS_CODE = (30, 50, 70)
DEPTHS_SEC41 = (30, 50, 70, 85)
GPA_ROUNDS = 10
N_BOOT = 10000
SEED_AG = 202612046


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def rms_normalize(X: np.ndarray, tr_mask: np.ndarray) -> np.ndarray:
    Xd = np.asarray(X, dtype=np.float64)
    mu = Xd[tr_mask].mean(axis=0, keepdims=True)
    Xc = Xd - mu
    rms = max(1e-12, float(np.sqrt(np.mean((Xd[tr_mask] - mu) ** 2))))
    return Xc / rms


def fit_procrustes(A: np.ndarray, B: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    A = np.asarray(A, dtype=np.float64)
    B = np.asarray(B, dtype=np.float64)
    ma = A.mean(axis=0, keepdims=True)
    mb = B.mean(axis=0, keepdims=True)
    Ac, Bc = A - ma, B - mb
    U, _, Vt = np.linalg.svd(Bc.T @ Ac, full_matrices=False)
    R = U @ Vt
    s = float(np.linalg.norm(Bc, "fro") / max(1e-12, np.linalg.norm(Ac @ R.T, "fro")))
    return ma, mb, R, s


def apply_procrustes(A: np.ndarray, params: tuple[np.ndarray, np.ndarray, np.ndarray, float]) -> np.ndarray:
    ma, mb, R, s = params
    return mb + s * ((np.asarray(A, dtype=np.float64) - ma) @ R.T)


def fit_gpa_train_transform_eval(
    Z_by_m: dict[str, np.ndarray], tr_mask: np.ndarray, ev_mask: np.ndarray, n_rounds: int = GPA_ROUNDS
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Fit 10-round equal-weight GPA strictly on train rows, apply frozen rotations to held-out eval rows."""
    keys = sorted(Z_by_m.keys())
    Z_tr = {k: rms_normalize(Z_by_m[k], tr_mask)[tr_mask] for k in keys}
    Z_ev = {k: rms_normalize(Z_by_m[k], tr_mask)[ev_mask] for k in keys}

    C = Z_tr[keys[0]].copy()
    for _ in range(n_rounds):
        al = [apply_procrustes(Z_tr[k], fit_procrustes(Z_tr[k], C)) for k in keys]
        C = np.mean(al, axis=0)
        C = C - C.mean(axis=0, keepdims=True)
        C = C / max(1e-12, float(np.sqrt(np.mean(C ** 2))))
    maps = {k: fit_procrustes(Z_tr[k], C) for k in keys}
    al_tr = {k: apply_procrustes(Z_tr[k], maps[k]) for k in keys}
    al_ev = {k: apply_procrustes(Z_ev[k], maps[k]) for k in keys}
    return al_tr, al_ev


def agreement_metrics_exact(A: np.ndarray, B: np.ndarray) -> dict[str, float]:
    """Per-direction Pearson r (primary, tinyarch agreement), per-direction R^2, global Fro R^2, and row cos."""
    A = np.asarray(A, dtype=np.float64)
    B = np.asarray(B, dtype=np.float64)
    Ac = A - A.mean(axis=0, keepdims=True)
    Bc = B - B.mean(axis=0, keepdims=True)

    # Per-direction Pearson r across the K=256 GPA-aligned coordinates
    num_j = np.sum(Ac * Bc, axis=0)
    den_j = np.maximum(1e-12, np.sqrt(np.sum(Ac ** 2, axis=0) * np.sum(Bc ** 2, axis=0)))
    r_j = num_j / den_j
    per_dir_r = float(np.mean(r_j))

    # Per-direction R^2 (B predicting A)
    sse_j = np.sum((A - B) ** 2, axis=0)
    sst_j = np.maximum(1e-12, np.sum(Ac ** 2, axis=0))
    per_dir_r2 = float(np.mean(1.0 - sse_j / sst_j))

    # Global Frobenius R^2
    frob_r2 = float(1.0 - np.sum((A - B) ** 2) / max(1e-12, float(np.sum(Ac ** 2))))

    # Mean per-point cosine
    row_cos = float(np.mean(
        np.sum(Ac * Bc, axis=1) / np.maximum(1e-12, np.linalg.norm(Ac, axis=1) * np.linalg.norm(Bc, axis=1))
    ))
    return {
        "per_dir_pearson_r": round(per_dir_r, 5),
        "per_dir_r2": round(per_dir_r2, 5),
        "frob_r2": round(frob_r2, 5),
        "per_point_cos": round(row_cos, 5),
    }


def _passage_bootstrap_per_dir_r(
    A: np.ndarray, B: np.ndarray, row_gids: np.ndarray, n_groups: int, boot_idx: np.ndarray
) -> np.ndarray:
    """Fast exact passage-clustered bootstrap of `per_dir_pearson_r` via sufficient statistics per passage!
    For each passage g, accumulate sum(A), sum(B), sum(A^2), sum(B^2), sum(A*B), count n_g (O(N*K) once),
    then evaluate 10,000 resamples by matrix multiplication in ~0.3s!"""
    K = A.shape[1]
    n_g = np.bincount(row_gids, minlength=n_groups).astype(np.float64)  # [G]
    # Group sums [G, K]
    sA = np.zeros((n_groups, K), dtype=np.float64)
    sB = np.zeros((n_groups, K), dtype=np.float64)
    sA2 = np.zeros((n_groups, K), dtype=np.float64)
    sB2 = np.zeros((n_groups, K), dtype=np.float64)
    sAB = np.zeros((n_groups, K), dtype=np.float64)
    np.add.at(sA, row_gids, A)
    np.add.at(sB, row_gids, B)
    np.add.at(sA2, row_gids, A * A)
    np.add.at(sB2, row_gids, B * B)
    np.add.at(sAB, row_gids, A * B)

    n_boot = boot_idx.shape[0]
    out = np.empty(n_boot, dtype=np.float64)
    chunk = 500
    for st in range(0, n_boot, chunk):
        m = min(chunk, n_boot - st)
        idx = boot_idx[st : st + m]  # [m, G]
        W = np.zeros((m, n_groups), dtype=np.float64)
        np.add.at(W, (np.arange(m)[:, None], idx), 1.0)
        Nb = (W @ n_g)[:, None]  # [m, 1]
        SA = W @ sA
        SB = W @ sB
        SA2 = W @ sA2
        SB2 = W @ sB2
        SAB = W @ sAB
        cov = SAB - (SA * SB) / np.maximum(1.0, Nb)
        vA = np.maximum(1e-12, SA2 - (SA * SA) / np.maximum(1.0, Nb))
        vB = np.maximum(1e-12, SB2 - (SB * SB) / np.maximum(1.0, Nb))
        out[st : st + m] = np.mean(cov / np.sqrt(vA * vB), axis=1)
    return out


def _ci95(arr: np.ndarray) -> list[float]:
    return [round(float(np.quantile(arr, 0.025)), 5), round(float(np.quantile(arr, 0.975)), 5)]


def evaluate_panel_at_depth(
    al_ev: dict[str, np.ndarray],
    big_keys: list[str],
    small_keys: list[str],
    row_gids: np.ndarray,
    n_groups: int,
    boot_idx: np.ndarray,
) -> dict[str, Any]:
    all_keys = big_keys + small_keys
    # 1. Each model vs. mean of all OTHER models (tinyarch agreement score)
    vs_others: dict[str, Any] = {}
    vs_others_boot: dict[str, np.ndarray] = {}
    for mk in all_keys:
        others_mean = np.mean([al_ev[o] for o in all_keys if o != mk], axis=0)
        m = agreement_metrics_exact(al_ev[mk], others_mean)
        b_r = _passage_bootstrap_per_dir_r(al_ev[mk], others_mean, row_gids, n_groups, boot_idx)
        vs_others_boot[mk] = b_r
        vs_others[mk] = {**m, "per_dir_pearson_r_ci95": _ci95(b_r)}

    # 2. Full pairwise matrix in the same GPA frame
    pairwise: dict[str, Any] = {}
    pairwise_boot: dict[tuple[str, str], np.ndarray] = {}
    for i, m1 in enumerate(all_keys):
        for j in range(i + 1, len(all_keys)):
            m2 = all_keys[j]
            m = agreement_metrics_exact(al_ev[m1], al_ev[m2])
            b_r = _passage_bootstrap_per_dir_r(al_ev[m1], al_ev[m2], row_gids, n_groups, boot_idx)
            pairwise[f"{m1}__vs__{m2}"] = {**m, "per_dir_pearson_r_ci95": _ci95(b_r)}
            pairwise_boot[(m1, m2)] = b_r

    # 3. Big-vs-big, each big vs small-teacher mean, and small-teacher medians!
    small_mean = np.mean([al_ev[s] for s in small_keys], axis=0)
    big_vs_small_mean: dict[str, Any] = {}
    big_vs_small_boot: dict[str, np.ndarray] = {}
    for bk in big_keys:
        m = agreement_metrics_exact(al_ev[bk], small_mean)
        b_r = _passage_bootstrap_per_dir_r(al_ev[bk], small_mean, row_gids, n_groups, boot_idx)
        big_vs_small_boot[bk] = b_r
        big_vs_small_mean[bk] = {**m, "per_dir_pearson_r_ci95": _ci95(b_r)}

    small_pair_boots = [pairwise_boot[(small_keys[i], small_keys[j])] for i in range(len(small_keys)) for j in range(i + 1, len(small_keys))]
    small_pair_med_obs = float(np.median([pairwise[f"{small_keys[i]}__vs__{small_keys[j]}"]["per_dir_pearson_r"] for i in range(len(small_keys)) for j in range(i + 1, len(small_keys))]))
    small_pair_med_boot = np.median(np.stack(small_pair_boots, axis=0), axis=0)

    small_vs_others_med_obs = float(np.median([vs_others[s]["per_dir_pearson_r"] for s in small_keys]))
    small_vs_others_med_boot = np.median(np.stack([vs_others_boot[s] for s in small_keys], axis=0), axis=0)

    # Reading 1: "Gemma's outlier status is the quantized path" if bf16 Gemma's agreement is within 0.05 of small teachers' median
    gemma_k = big_keys[0]
    gap_small_minus_gemma_obs = small_vs_others_med_obs - vs_others[gemma_k]["per_dir_pearson_r"]
    gap_small_minus_gemma_boot = small_vs_others_med_boot - vs_others_boot[gemma_k]
    r1_within_005 = bool(abs(gap_small_minus_gemma_obs) <= 0.05 or gap_small_minus_gemma_obs <= 0.05)

    # Reading 2: "big models share their own organization" if Gemma-OLMo pairwise exceeds BOTH big models' agreement with small-teacher mean by >= 0.05
    r2_block: dict[str, Any] = {"available": False}
    if len(big_keys) >= 2:
        b1, b2 = big_keys[0], big_keys[1]
        pair_bb_obs = pairwise[f"{b1}__vs__{b2}"]["per_dir_pearson_r"]
        pair_bb_boot = pairwise_boot[(b1, b2)]
        max_bs_obs = max(big_vs_small_mean[b1]["per_dir_pearson_r"], big_vs_small_mean[b2]["per_dir_pearson_r"])
        max_bs_boot = np.maximum(big_vs_small_boot[b1], big_vs_small_boot[b2])
        margin_obs = pair_bb_obs - max_bs_obs
        margin_boot = pair_bb_boot - max_bs_boot
        r2_block = {
            "available": True,
            "big_pair_key": f"{b1}__vs__{b2}",
            "big_vs_big_r": round(pair_bb_obs, 5),
            "big_vs_big_ci95": _ci95(pair_bb_boot),
            "max_big_vs_small_mean_r": round(max_bs_obs, 5),
            "big_vs_big_minus_max_big_vs_small_mean": round(margin_obs, 5),
            "margin_ci95": _ci95(margin_boot),
            "clears_005_point": bool(margin_obs >= 0.05),
            "clears_005_ci95_lower_gt_0": bool(margin_obs >= 0.05 and float(np.quantile(margin_boot, 0.025)) > 0.0),
        }

    return {
        "vs_mean_of_others": vs_others,
        "pairwise_in_gpa_frame": pairwise,
        "big_vs_small_teacher_mean": big_vs_small_mean,
        "small_teachers_median_vs_others": {
            "per_dir_pearson_r": round(small_vs_others_med_obs, 5),
            "ci95": _ci95(small_vs_others_med_boot),
        },
        "small_teachers_median_pairwise": {
            "n_small_pairs": len(small_pair_boots),
            "per_dir_pearson_r": round(small_pair_med_obs, 5),
            "ci95": _ci95(small_pair_med_boot),
        },
        "reading1_gemma_vs_small_median": {
            "gemma_vs_others_r": vs_others[gemma_k]["per_dir_pearson_r"],
            "small_median_vs_others_r": round(small_vs_others_med_obs, 5),
            "small_median_minus_gemma": round(gap_small_minus_gemma_obs, 5),
            "diff_ci95": _ci95(gap_small_minus_gemma_boot),
            "within_005": r1_within_005,
        },
        "reading2_big_vs_big": r2_block,
    }


def run_analysis(args: argparse.Namespace) -> None:
    t0 = time.time()
    big_specs = []
    for kv in args.big_npzs.split(","):
        if not kv.strip():
            continue
        name, path = kv.split("=", 1)
        big_specs.append((name.strip(), Path(path.strip())))
    small_specs = []
    for kv in args.small_npzs.split(","):
        if not kv.strip():
            continue
        name, path = kv.split("=", 1)
        small_specs.append((name.strip(), Path(path.strip())))

    all_specs = big_specs + small_specs
    big_keys = [k for k, _ in big_specs]
    small_keys = [k for k, _ in small_specs]

    loaded = {}
    meta_models = {}
    for mk, fp in all_specs:
        assert fp.exists(), f"Missing NPZ: {fp}"
        z = np.load(fp, allow_pickle=True)
        mid = str(z["model_id"])
        prec = str(z["precision"])
        assert prec == "bf16", f"Refused non-bf16 state: {mk} ({prec})"
        low = mid.lower()
        assert "instruct" not in low and "-it" not in low and "chat" not in low, f"Refused non-base: {mid}"
        rev = str(z["hf_revision_sha"]) if "hf_revision_sha" in z.files else str(z["observed_snapshot_sha"])
        loaded[mk] = {
            "row_ok": z["row_ok"].astype(bool),
            "row_cnt": z["row_cnt"].astype(np.int32),
            "has_muted10": f"z256_muted10_{DEPTHS_CODE[0]}" in z.files,
            "z": {d: z[f"z256_{d}"] for d in DEPTHS_CODE},
            "z_muted10": {d: z[f"z256_muted10_{d}"] for d in DEPTHS_CODE} if f"z256_muted10_{DEPTHS_CODE[0]}" in z.files else None,
        }
        meta_models[mk] = {
            "role": "big" if mk in big_keys else "small",
            "model_id": mid,
            "revision": rev,
            "precision": prec,
            "npz_sha256": sha256_file(fp),
            "n_ok_rows": int(z["row_ok"].sum()),
        }

    # Exact intersection of valid rows & identical checkpoint counts across all loaded models
    n_rows_tot = len(loaded[all_specs[0][0]]["row_ok"])
    keep = np.ones(n_rows_tot, dtype=bool)
    ref_cnt = loaded[all_specs[0][0]]["row_cnt"]
    for mk in loaded:
        keep &= loaded[mk]["row_ok"] & (loaded[mk]["row_cnt"] == ref_cnt)
    kept_rows = np.flatnonzero(keep)
    n_kept = len(kept_rows)
    assert n_kept > 5000, f"Too few shared valid rows: {n_kept}"

    # Deterministic 80% train / 20% held-out row split (strictly disjoint by passage/function!)
    rng = np.random.default_rng(SEED_AG)
    perm = rng.permutation(n_kept)
    n_ev_rows = int(round(0.20 * n_kept))
    ev_row_set = set(kept_rows[perm[:n_ev_rows]].tolist())

    # Slice aligned compact arrays + build train/eval point masks & eval passage group IDs
    tr_mask_l, ev_mask_l, ev_gids_l = [], [], []
    ev_gid_counter = 0
    for r in kept_rows.tolist():
        cnt = int(ref_cnt[r])
        if r in ev_row_set:
            tr_mask_l.extend([False] * cnt)
            ev_mask_l.extend([True] * cnt)
            ev_gids_l.extend([ev_gid_counter] * cnt)
            ev_gid_counter += 1
        else:
            tr_mask_l.extend([True] * cnt)
            ev_mask_l.extend([False] * cnt)
    tr_mask = np.array(tr_mask_l, dtype=bool)
    ev_mask = np.array(ev_mask_l, dtype=bool)
    ev_gids = np.array(ev_gids_l, dtype=np.int32)
    n_ev_groups = ev_gid_counter
    boot_idx = rng.integers(0, n_ev_groups, size=(N_BOOT, n_ev_groups))

    def _slice_compact(mk: str, d: int, use_muted: bool = False) -> np.ndarray:
        ok = loaded[mk]["row_ok"]
        cnt = loaded[mk]["row_cnt"]
        arr = loaded[mk]["z_muted10"][d] if (use_muted and loaded[mk]["z_muted10"] is not None) else loaded[mk]["z"][d]
        offs = np.zeros(len(ok) + 1, dtype=np.int64)
        offs[1:] = np.cumsum(np.where(ok, cnt, 0))
        parts = [arr[offs[r] : offs[r + 1]] for r in kept_rows.tolist()]
        return np.concatenate(parts, axis=0).astype(np.float64)

    print(
        f"[BF16_AGREE] Pillar 3 code shared rows={n_kept} (train={n_kept-n_ev_groups}, heldout={n_ev_groups} fns / {int(ev_mask.sum())} pts) | "
        f"big={big_keys} small={small_keys}",
        flush=True,
    )

    code_raw_by_d: dict[str, Any] = {}
    code_muted_by_d: dict[str, Any] = {}
    for d in DEPTHS_CODE:
        td = time.time()
        Z_raw = {mk: _slice_compact(mk, d, use_muted=False) for mk in loaded}
        _, al_ev_raw = fit_gpa_train_transform_eval(Z_raw, tr_mask, ev_mask)
        res_raw = evaluate_panel_at_depth(al_ev_raw, big_keys, small_keys, ev_gids, n_ev_groups, boot_idx)
        code_raw_by_d[f"d{d}"] = res_raw

        # Muted-10 sensitivity (uses z256_muted10 for big models where available)
        Z_mut = {mk: _slice_compact(mk, d, use_muted=True) for mk in loaded}
        _, al_ev_mut = fit_gpa_train_transform_eval(Z_mut, tr_mask, ev_mask)
        res_mut = evaluate_panel_at_depth(al_ev_mut, big_keys, small_keys, ev_gids, n_ev_groups, boot_idx)
        code_muted_by_d[f"d{d}"] = res_mut

        r1 = res_raw["reading1_gemma_vs_small_median"]
        r2 = res_raw["reading2_big_vs_big"]
        r2_s = f"G-O={r2['big_vs_big_r']:.4f} vs max_big_sm={r2['max_big_vs_small_mean_r']:.4f} (diff={r2['big_vs_big_minus_max_big_vs_small_mean']:+.4f})" if r2["available"] else "N/A"
        print(
            f"  [CODE:d{d}] Gemma={r1['gemma_vs_others_r']:.4f} smallMed={r1['small_median_vs_others_r']:.4f} "
            f"(gap={r1['small_median_minus_gemma']:+.4f}, <=0.05:{r1['within_005']}) | {r2_s} ({time.time()-td:.1f}s)",
            flush=True,
        )

    # Optional zero-cost Sec 4.1 bf16 base companion (exact 30/50/70/85% coverage for Gemma 31B vs 4 small bases!)
    sec41_companion: dict[str, Any] = {}
    if args.sec41_dir is not None and args.sec41_dir.exists():
        s41_big = ["gemma4_31b_base"]
        s41_small = ["qwen35_9b_base", "llama31_8b_base", "mistral7b_base", "olmo3_7b_base"]
        if all((args.sec41_dir / f"sec41_states_{m}.npz").exists() for m in s41_big + s41_small):
            print("\n[BF16_AGREE] Running Sec 4.1 bf16 base companion (30/50/70/85%, Gemma-31B vs 4 small bases)...", flush=True)
            boot_s41 = rng.integers(0, 1000, size=(N_BOOT, 1000))
            gids_s41 = np.arange(1000, dtype=np.int32)
            for d in DEPTHS_SEC41:
                Z_s41 = {}
                for mk in s41_big + s41_small:
                    z = np.load(args.sec41_dir / f"sec41_states_{mk}.npz")
                    Xtr = z[f"tr_word_mean_{d}"].astype(np.float64)
                    Xev = z[f"ev_word_mean_{d}"].astype(np.float64)
                    mu = Xtr.mean(0, keepdims=True)
                    Xc = Xtr - mu
                    vals, vecs = np.linalg.eigh((Xc.T @ Xc) / float(len(Xtr)))
                    V = vecs[:, np.argsort(vals)[::-1][:256]]
                    Z_s41[mk] = np.vstack([(Xtr - mu) @ V, (Xev - mu) @ V])
                tr_m = np.arange(4598) < 3598
                ev_m = ~tr_m
                _, al_ev_s = fit_gpa_train_transform_eval(Z_s41, tr_m, ev_m)
                sec41_companion[f"d{d}"] = evaluate_panel_at_depth(al_ev_s, s41_big, s41_small, gids_s41, 1000, boot_s41)
                r1s = sec41_companion[f"d{d}"]["reading1_gemma_vs_small_median"]
                print(
                    f"  [SEC41:d{d}] Gemma31B={r1s['gemma_vs_others_r']:.4f} small4Med={r1s['small_median_vs_others_r']:.4f} "
                    f"(gap={r1s['small_median_minus_gemma']:+.4f}, <=0.05:{r1s['within_005']})",
                    flush=True,
                )

    # Headline readings summary (Author's Reply 2026-12-04 ~17:05 PT Item 1 amendment, strictly before running):
    #   - Reading 1 ("Gemma's outlier status is the quantized path"): PRIMARY = Sec 4.1 bf16 base companion
    #     (bf16 Gemma 31B base vs the 4 small base families Qwen3.5-9B, Llama-3.1-8B, Mistral-7B, OLMo-3-7B, 50-85%);
    #     SECONDARY = Pillar 3 code rows (50-70%, noting the 2-model small group Llama-8B + Mistral-7B).
    #   - Reading 2 ("big models share their own organization"): PRIMARY = Pillar 3 code rows (Gemma-31B vs OLMo-32B,
    #     the only place both big models are bf16).
    r1_sec41_50_70_85 = bool(
        sec41_companion
        and all(sec41_companion[f"d{d}"]["reading1_gemma_vs_small_median"]["within_005"] for d in (50, 70, 85))
    )
    r1_code_50_70 = all(code_raw_by_d[f"d{d}"]["reading1_gemma_vs_small_median"]["within_005"] for d in (50, 70))
    r2_code_any_50_70 = any(
        code_raw_by_d[f"d{d}"]["reading2_big_vs_big"].get("clears_005_point", False) for d in (50, 70)
    )
    r2_code_all_50_70 = all(
        code_raw_by_d[f"d{d}"]["reading2_big_vs_big"].get("clears_005_point", False) for d in (50, 70)
    )

    report = {
        "status": "EXPLORATORY_BF16_BIG_VS_SMALL_AGREEMENT_COMPLETE",
        "authority_ref": "Author's Reply (2026-12-04 ~16:40 PT, amended ~17:05 PT Item 1 before running) — CPU Only, No Training, Reported Before Live-Sync",
        "zero_text_stored": True,
        "script_sha256": sha256_file(Path(__file__).resolve()),
        "reading_structure_note": (
            "Per 17:05 PT Item 1: Reading 1 ('Gemma outlier is quantized path') is judged PRIMARILY on the Sec 4.1 bf16 base table "
            "(Gemma-31B base vs 4 small base families at 50-85%); the Pillar 3 code-row table is SECONDARY for Reading 1 (only 2 small models, "
            "Llama-3.1-8B + Mistral-7B, an unusually similar pair) and PRIMARY for Reading 2 ('big models share their own organization': "
            "Gemma-31B vs OLMo-32B at 50-70%, the only place both big models are bf16)."
        ),
        "depth_note": "Pillar 3 code bf16 captures (1ee204fc, 2e70f63c) cover depths 30%, 50%, 70%; primary Reading 1 sec41 bf16 base table covers 30%, 50%, 70%, 85%.",
        "models_meta": meta_models,
        "code_split_counts": {"n_shared_rows": int(n_kept), "n_train_rows": int(n_kept - n_ev_groups), "n_heldout_rows": int(n_ev_groups), "n_heldout_pts": int(ev_mask.sum())},
        "headline_verdicts": {
            "reading1_PRIMARY_sec41_bf16_50_70_85_gemma_outlier_is_quantized_path": ("MET" if r1_sec41_50_70_85 else "NOT_MET") if sec41_companion else None,
            "reading1_SECONDARY_code_2small_50_70": "MET" if r1_code_50_70 else "NOT_MET",
            "reading2_PRIMARY_code_big_vs_big_50_70": "MET" if r2_code_all_50_70 else ("PARTIAL_ONE_DEPTH" if r2_code_any_50_70 else "NOT_MET"),
        },
        "sec41_bf16_base_PRIMARY_reading1_30_50_70_85": sec41_companion,
        "pillar3_code_bf16_raw_z256": code_raw_by_d,
        "pillar3_code_bf16_muted10_sensitivity": code_muted_by_d,
        "elapsed_sec": round(time.time() - t0, 2),
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"\n[BF16_AGREE_DONE] {args.out_json.name} sha={sha256_file(args.out_json)[:12]} elapsed={report['elapsed_sec']}s", flush=True)


def run_self_test() -> None:
    print("=== Running BF16 Big-vs-Small Agreement --mode self_test (CPU only) ===")
    rng = np.random.default_rng(SEED_AG)
    n_g, pts_per_g, k = 100, 4, 16
    N = n_g * pts_per_g
    tr_m = np.arange(N) < int(0.8 * N)
    ev_m = ~tr_m
    gids = np.repeat(np.arange(20, dtype=np.int32), pts_per_g)
    boot_i = rng.integers(0, 20, size=(200, 20))

    # Plant two big models sharing an extra "big" factor + two small models sharing common factor
    Z_comm = rng.standard_normal((N, 8))
    Z_big_extra = rng.standard_normal((N, 8))
    Z_by_m = {}
    for mk, is_big in (("big1", True), ("big2", True), ("sm1", False), ("sm2", False)):
        Q, _ = np.linalg.qr(rng.standard_normal((k, k)))
        if is_big:
            Z = np.hstack([Z_comm * 1.5, Z_big_extra * 1.5]) @ Q.T + rng.standard_normal((N, k)) * 0.1
        else:
            Z = np.hstack([Z_comm * 1.5, rng.standard_normal((N, 8)) * 0.8]) @ Q.T + rng.standard_normal((N, k)) * 0.1
        Z_by_m[mk] = Z
    _, al_ev = fit_gpa_train_transform_eval(Z_by_m, tr_m, ev_m)
    res = evaluate_panel_at_depth(al_ev, ["big1", "big2"], ["sm1", "sm2"], gids, 20, boot_i)
    assert res["reading2_big_vs_big"]["clears_005_point"], res["reading2_big_vs_big"]
    # Verify fast group-sufficient-stats bootstrap matches direct pearson r on full eval
    obs_exact = agreement_metrics_exact(al_ev["big1"], al_ev["big2"])["per_dir_pearson_r"]
    full_idx = np.tile(np.arange(20), (2, 1))
    obs_boot_identity = float(_passage_bootstrap_per_dir_r(al_ev["big1"], al_ev["big2"], gids, 20, full_idx)[0])
    assert abs(obs_exact - obs_boot_identity) < 1e-4, (obs_exact, obs_boot_identity)
    print(f"  [PASS] Planted big-vs-big detected (G-O={res['reading2_big_vs_big']['big_vs_big_r']:.4f} vs max_bs={res['reading2_big_vs_big']['max_big_vs_small_mean_r']:.4f}) & exact bootstrap parity verified")
    print("SELF_TEST_ALL_PASSED_OK")


def main() -> None:
    ap = argparse.ArgumentParser(description="Exploratory CPU-Only BF16 Big-vs-Small & Big-vs-Big Agreement on Pillar 3 Code")
    ap.add_argument("--mode", required=True, choices=("self_test", "run"))
    ap.add_argument("--big-npzs", type=str, default="")
    ap.add_argument("--small-npzs", type=str, default="")
    ap.add_argument("--sec41-dir", type=Path, default=None)
    ap.add_argument("--out-json", type=Path, default=Path("/tmp/exploratory_bf16_big_vs_small_agreement_report.json"))
    args = ap.parse_args()
    if args.mode == "self_test":
        run_self_test()
    else:
        run_analysis(args)


if __name__ == "__main__":
    main()
