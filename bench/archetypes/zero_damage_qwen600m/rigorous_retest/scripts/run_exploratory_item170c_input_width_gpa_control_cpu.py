#!/usr/bin/env python3
"""
Exploratory Item 170c (Author's Reply 2026-12-03 ~09:30 PT to fd0740e, Point 2):
Input-Width Control V0'(k) for Matched-Width V0 GPA vs V3 SRM on Section 4.1 Cached States
(CPU-Only, Low-RAM Block Streaming, ZERO Training, ZERO paper/ Edits).

STATUS: EXPLORATORY_UNREGISTERED (pre-committed BEFORE running; ZERO paper/ edits; ZERO corpus text).

Motivation:
  Item 170b matches output width k in {256, 384, 512} between V0(k) and V3(k), but V3(k) reads
  v_in = k + 128 PCs per family while V0(k) reads k PCs. Item 170c closes that input-width gap by
  adding V0'(k):
    - V0'(k): 10-round GPA on each remaining family's v_in = k + 128 training PCs, then project the
      resulting consensus onto its own top-k PCs fit strictly on training rows ONLY
      (`pd_mod.pca_project(C_tr, C_ev, d_out=k)` — zero eval leakage, train-RMS normalized).
  Evaluated on identical Section 4.1 data, Random(2288) 2-fold group split, 31 leave-one-family-out
  cells, fixed target k_target = 256, mismatched-passage control, and 10,000-draw paired
  passage-grouped bootstrap 95% CIs across k in {256, 384, 512}.

Locked Reading (Author's Reply 2026-12-03 ~09:30 PT Point 2):
  - "SRM's generative model beats GPA" holds ONLY IF V3(k) beats BOTH V0(k) AND V0'(k) by > 0.01
    ridge R2_frob with 95% CI excluding 0 in >= 16/31 cells at equal k.
  - Also report V0'(k) - V0(k) (the effect of the extra +128 input PCs alone) with 95% CIs.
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

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parents[4]
FLUENT_DIR = REPO_ROOT / "bench" / "archetypes" / "fluent"
for _p in (str(SCRIPT_DIR), str(FLUENT_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import plato_data as pd_mod  # noqa: E402
import run_exploratory_item169_sec41_frame_and_stretch_cpu as i169  # noqa: E402
import run_exploratory_item170_sec41_advanced_gpa_cpu as i170  # noqa: E402
import run_exploratory_item170b_matched_width_srm_gpa_cpu as i170b  # noqa: E402

K_TARGET = 256
MATCHED_KS = (256, 384, 512)
MAX_V_IN = max(MATCHED_KS) + 128  # 640
N_BOOT = i169.N_BOOT


def _sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def build_v0_prime_gpa(
    Y_in_tr_list: list[np.ndarray],
    Y_in_ev_list: list[np.ndarray],
    k_out: int,
    n_iters: int = 10,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """V0'(k): 10-round GPA on v_in = k + 128 inputs, then project the consensus onto its own
    top-k PCs fit strictly on training rows ONLY (zero eval leakage, train-RMS normalized)."""
    v_in = int(Y_in_tr_list[0].shape[1])
    assert v_in > k_out, f"Expected v_in > k_out, got v_in={v_in}, k_out={k_out}"
    C_tr, C_ev, _ = i170.build_v0_gpa(Y_in_tr_list, Y_in_ev_list, n_iters=n_iters)
    P_tr, P_ev, var_kept = pd_mod.pca_project(C_tr, C_ev, d_out=k_out)
    return P_tr, P_ev, {
        "k_out": int(k_out),
        "v_in": v_in,
        "consensus_top_k_train_var_kept": round(float(var_kept), 6),
    }


def classify_item170c_locked_readings(blocks: dict[str, Any]) -> dict[str, Any]:
    """Evaluate Author's Reply 2026-12-03 ~09:30 PT Point 2 locked reading across all 31 cells."""
    all_cells = []
    for bname, bd in blocks.items():
        for tname, td in bd["leave_one_family_out"].items():
            all_cells.append((bname, tname, td))
    n_cells = len(all_cells)
    assert n_cells == 31, f"Expected 31 cells, got {n_cells}"

    per_k = {}
    srm_beats_both_any_k = False
    for k in MATCHED_KS:
        k_v3_v0 = f"V3_minus_V0_k{k}"
        k_v3_v0p = f"V3_minus_V0prime_k{k}"
        k_v0p_v0 = f"V0prime_minus_V0_k{k}"

        d_v3_v0, d_v3_v0p, d_v0p_v0 = [], [], []
        p_v3_v0, p_v3_v0p, p_v0p_v0 = [], [], []
        c_v3_v0, c_v3_v0p, c_v0p_v0 = [], [], []

        n_v3_gt_v0 = 0
        n_v3_gt_v0p = 0
        n_v3_gt_both = 0
        n_v0p_gt_v0_001 = 0
        n_v0p_gt_v0_pos = 0

        for _, _, td in all_cells:
            r1 = td["paired_boot_10k"][k_v3_v0]["ridge"]
            r2 = td["paired_boot_10k"][k_v3_v0p]["ridge"]
            r3 = td["paired_boot_10k"][k_v0p_v0]["ridge"]
            d_v3_v0.append(float(r1["diff"]))
            d_v3_v0p.append(float(r2["diff"]))
            d_v0p_v0.append(float(r3["diff"]))

            p_v3_v0.append(float(td["paired_boot_10k"][k_v3_v0]["procrustes"]["diff"]))
            p_v3_v0p.append(float(td["paired_boot_10k"][k_v3_v0p]["procrustes"]["diff"]))
            p_v0p_v0.append(float(td["paired_boot_10k"][k_v0p_v0]["procrustes"]["diff"]))

            c0 = float(td["frames"][f"V0_gpa_k{k}"]["ridge"]["raw_cka"])
            c0p = float(td["frames"][f"V0prime_gpa_k{k}"]["ridge"]["raw_cka"])
            c3 = float(td["frames"][f"V3_srm_k{k}"]["ridge"]["raw_cka"])
            c_v3_v0.append(c3 - c0)
            c_v3_v0p.append(c3 - c0p)
            c_v0p_v0.append(c0p - c0)

            ok1 = (float(r1["diff"]) > 0.01) and (float(r1["ci95"][0]) > 0.0)
            ok2 = (float(r2["diff"]) > 0.01) and (float(r2["ci95"][0]) > 0.0)
            if ok1:
                n_v3_gt_v0 += 1
            if ok2:
                n_v3_gt_v0p += 1
            if ok1 and ok2:
                n_v3_gt_both += 1
            if float(r3["diff"]) > 0.01 and float(r3["ci95"][0]) > 0.0:
                n_v0p_gt_v0_001 += 1
            if float(r3["diff"]) > 0.0 and float(r3["ci95"][0]) > 0.0:
                n_v0p_gt_v0_pos += 1

        meets_k = (n_v3_gt_both * 2 >= n_cells)
        if meets_k:
            srm_beats_both_any_k = True

        def _sum(arr: list[float]) -> dict[str, float]:
            return {
                "mean": round(float(np.mean(arr)), 5),
                "median": round(float(np.median(arr)), 5),
                "min": round(float(np.min(arr)), 5),
                "max": round(float(np.max(arr)), 5),
            }

        per_k[f"k{k}"] = {
            "k": k,
            "v_in": k + 128,
            "n_cells_total": n_cells,
            "n_cells_V3_gt_V0_by_gt_0p01_ci_excl_0": int(n_v3_gt_v0),
            "n_cells_V3_gt_V0prime_by_gt_0p01_ci_excl_0": int(n_v3_gt_v0p),
            "n_cells_V3_gt_BOTH_V0_and_V0prime_by_gt_0p01_ci_excl_0": int(n_v3_gt_both),
            "n_cells_V0prime_gt_V0_by_gt_0p01_ci_excl_0": int(n_v0p_gt_v0_001),
            "n_cells_V0prime_gt_V0_ci_excl_0": int(n_v0p_gt_v0_pos),
            "V3_minus_V0_ridge": _sum(d_v3_v0),
            "V3_minus_V0prime_ridge": _sum(d_v3_v0p),
            "V0prime_minus_V0_ridge": _sum(d_v0p_v0),
            "V3_minus_V0_procrustes": _sum(p_v3_v0),
            "V3_minus_V0prime_procrustes": _sum(p_v3_v0p),
            "V0prime_minus_V0_procrustes": _sum(p_v0p_v0),
            "V3_minus_V0_raw_cka": _sum(c_v3_v0),
            "V3_minus_V0prime_raw_cka": _sum(c_v3_v0p),
            "V0prime_minus_V0_raw_cka": _sum(c_v0p_v0),
            "reading_at_k": "SRM's generative model beats GPA" if meets_k else "NOT_MET",
        }

    return {
        "overall_reading_srm_vs_gpa_equal_k_and_input": (
            "SRM's generative model beats GPA"
            if srm_beats_both_any_k
            else "NOT_MET (V3 does NOT beat both V0 and V0' by >0.01 in >=16/31 cells at equal k)"
        ),
        "per_k": per_k,
    }


def _self_test() -> None:
    rng = np.random.default_rng(170301)
    N_tr, N_ev, v_in, k_out = 300, 100, 32, 16
    Z_tr = rng.normal(size=(N_tr, k_out)) * np.linspace(2.0, 0.8, k_out)
    Z_ev = rng.normal(size=(N_ev, k_out)) * np.linspace(2.0, 0.8, k_out)
    # Embed k_out latent dims + extra noisy dims in v_in-dim views
    Ws = [np.linalg.qr(rng.normal(size=(v_in, v_in)))[0] for _ in range(4)]
    X_tr = [np.hstack([Z_tr, 0.25 * rng.normal(size=(N_tr, v_in - k_out))]) @ Ws[m].T for m in range(4)]
    X_ev = [np.hstack([Z_ev, 0.25 * rng.normal(size=(N_ev, v_in - k_out))]) @ Ws[m].T for m in range(4)]

    p_tr, p_ev, meta = build_v0_prime_gpa(X_tr, X_ev, k_out=k_out, n_iters=10)
    assert p_tr.shape == (N_tr, k_out) and p_ev.shape == (N_ev, k_out)
    cka = i169.linear_cka_float64(p_ev, Z_ev)
    assert cka > 0.99, f"V0' self-test failed: CKA={cka}"
    print(f"[ITEM170C_SELF_TEST] PASS | V0' shape={p_ev.shape} var_kept={meta['consensus_top_k_train_var_kept']:.4f} CKA={cka:.4f}")


def main() -> None:
    ap = argparse.ArgumentParser(description="Item 170c: Input-width control V0'(k) for matched-width V0 GPA vs V3 SRM.")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument(
        "--item170b-json",
        type=Path,
        default=SCRIPT_DIR.parent / "v4_reasoning_unlock" / "exploratory_item170b_matched_width_srm_gpa_report.json",
    )
    ap.add_argument(
        "--out-json",
        type=Path,
        default=SCRIPT_DIR.parent / "v4_reasoning_unlock" / "exploratory_item170c_input_width_gpa_control_report.json",
    )
    args = ap.parse_args()

    if args.self_test:
        _self_test()
        return

    t0 = time.time()
    ref170b = json.loads(args.item170b_json.read_text(encoding="utf-8")) if args.item170b_json.exists() else None
    ref170b_sha = _sha256_file(args.item170b_json) if args.item170b_json.exists() else None

    print("[ITEM170C] Streaming cached Section 4.1 blocks one depth at a time (low-RAM CPU-only, k_max=640)...", flush=True)
    eval_meta, block_iter = i170b.iter_sec41_blocks_streaming(k_max=MAX_V_IN)
    ev_pt_groups, ev_pt_domains, ret_mask, folds, g_ids, n_groups = eval_meta
    mismatch_perm = i169._make_mismatched_group_row_perm(folds, g_ids, seed=169777)

    blocks_out: dict[str, Any] = {}
    max_parity_diff_vs_170b = 0.0

    for bname, depth_pct, all_models, Z_big_tr, Z_big_ev, meta_d in block_iter:
        tb = time.time()
        n_tr = int(Z_big_tr[all_models[0]].shape[0])
        n_ev = int(Z_big_ev[all_models[0]].shape[0])
        print(f"\n[ITEM170C] === BLOCK {bname} (depth={depth_pct}%, models={len(all_models)}, n_tr={n_tr}, n_ev={n_ev}) ===", flush=True)

        Y256_ev: dict[str, np.ndarray] = {}
        for m in all_models:
            _, Y256_ev[m] = i170b._slice_rms_norm(Z_big_tr[m], Z_big_ev[m], K_TARGET)

        lofo_out: dict[str, Any] = {}
        for t in all_models:
            tc = time.time()
            rem = [m for m in all_models if m != t]

            ev_map: dict[str, dict[str, Any]] = {}
            v0p_meta: dict[str, Any] = {}
            v3_meta: dict[str, Any] = {}

            for k in MATCHED_KS:
                # V0(k): 10-round GPA on k inputs
                rem_tr_k, rem_ev_k = [], []
                for m in rem:
                    zt, ze = i170b._slice_rms_norm(Z_big_tr[m], Z_big_ev[m], k)
                    rem_tr_k.append(zt)
                    rem_ev_k.append(ze)
                _, v0_ev_k, _ = i170.build_v0_gpa(rem_tr_k, rem_ev_k, n_iters=10)
                ev_map[f"V0_gpa_k{k}"] = i169.eval_candidate_on_target_3readouts(
                    v0_ev_k, Y256_ev[t], ev_pt_groups, folds, g_ids, n_groups, mismatch_perm
                )

                # Shared v_in = k + 128 inputs for BOTH V0'(k) and V3(k)
                v_in = k + 128
                rem_tr_in, rem_ev_in = [], []
                for m in rem:
                    zt, ze = i170b._slice_rms_norm(Z_big_tr[m], Z_big_ev[m], v_in)
                    rem_tr_in.append(zt)
                    rem_ev_in.append(ze)

                # V0'(k): 10-round GPA on v_in = k + 128 inputs -> top-k train PCA of consensus
                _, v0p_ev_k, m0p = build_v0_prime_gpa(rem_tr_in, rem_ev_in, k_out=k, n_iters=10)
                ev_map[f"V0prime_gpa_k{k}"] = i169.eval_candidate_on_target_3readouts(
                    v0p_ev_k, Y256_ev[t], ev_pt_groups, folds, g_ids, n_groups, mismatch_perm
                )
                v0p_meta[f"k{k}"] = m0p

                # V3(k): SRM on identical v_in = k + 128 inputs
                _, v3_ev_k, m3 = i170b.build_v3_srm_fixed_k(rem_tr_in, rem_ev_in, k=k)
                ev_map[f"V3_srm_k{k}"] = i169.eval_candidate_on_target_3readouts(
                    v3_ev_k, Y256_ev[t], ev_pt_groups, folds, g_ids, n_groups, mismatch_perm
                )
                v3_meta[f"k{k}"] = m3

                # Parity check against committed Item 170b if present
                if ref170b is not None:
                    rc = ref170b["blocks"][bname]["leave_one_family_out"][t]["frames"]
                    for fk in (f"V0_gpa_k{k}", f"V3_srm_k{k}"):
                        d_p = abs(float(ev_map[fk]["ridge"]["r2_frob"]) - float(rc[fk]["ridge"]["r2_frob"]))
                        max_parity_diff_vs_170b = max(max_parity_diff_vs_170b, d_p)
                        assert d_p <= 1e-4, f"Parity mismatch vs 170b {bname}/{t}/{fk}: {d_p}"

            # Paired 10k passage-group bootstrap contrasts
            paired: dict[str, dict[str, Any]] = {}
            for k in MATCHED_KS:
                for cname, fa, fb in (
                    (f"V3_minus_V0_k{k}", f"V3_srm_k{k}", f"V0_gpa_k{k}"),
                    (f"V3_minus_V0prime_k{k}", f"V3_srm_k{k}", f"V0prime_gpa_k{k}"),
                    (f"V0prime_minus_V0_k{k}", f"V0prime_gpa_k{k}", f"V0_gpa_k{k}"),
                ):
                    paired[cname] = {
                        mode: i169.paired_group_boot_r2_diff(
                            ev_map[fa][mode], ev_map[fb][mode], i169._det_seed(f"170c|{bname}|{t}|{cname}|{mode}")
                        )
                        for mode in ("procrustes", "whitened_procrustes", "ridge")
                    }
            for k in (384, 512):
                cname = f"V0prime_k{k}_minus_V0prime_k256"
                paired[cname] = {
                    mode: i169.paired_group_boot_r2_diff(
                        ev_map[f"V0prime_gpa_k{k}"][mode], ev_map["V0prime_gpa_k256"][mode], i169._det_seed(f"170c|{bname}|{t}|{cname}|{mode}")
                    )
                    for mode in ("procrustes", "whitened_procrustes", "ridge")
                }

            lofo_out[t] = {
                "left_out_family": t,
                "remaining_families": rem,
                "frames": {
                    fk: {m: i169._strip_private(ev_map[fk][m]) for m in ("procrustes", "whitened_procrustes", "ridge")}
                    for fk in ev_map.keys()
                },
                "paired_boot_10k": paired,
                "V0prime_meta": v0p_meta,
                "V3_srm_meta": v3_meta,
                "elapsed_s": round(time.time() - tc, 1),
            }
            print(
                f"  [ITEM170C {bname:7s} tgt={t:13s} ({time.time()-tc:4.1f}s)] "
                f"k256: V3-V0={paired['V3_minus_V0_k256']['ridge']['diff']:+.4f} V3-V0'={paired['V3_minus_V0prime_k256']['ridge']['diff']:+.4f} V0'-V0={paired['V0prime_minus_V0_k256']['ridge']['diff']:+.4f} | "
                f"k384: V3-V0'={paired['V3_minus_V0prime_k384']['ridge']['diff']:+.4f} V0'-V0={paired['V0prime_minus_V0_k384']['ridge']['diff']:+.4f} | "
                f"k512: V3-V0'={paired['V3_minus_V0prime_k512']['ridge']['diff']:+.4f} V0'-V0={paired['V0prime_minus_V0_k512']['ridge']['diff']:+.4f}",
                flush=True,
            )

        blocks_out[bname] = {
            "depth_pct": depth_pct,
            "n_train_rows": n_tr,
            "n_eval_rows": n_ev,
            "n_eval_groups": int(n_groups),
            "models": all_models,
            "layer_meta": meta_d,
            "leave_one_family_out": lofo_out,
            "elapsed_s": round(time.time() - tb, 1),
        }

    readings = classify_item170c_locked_readings(blocks_out)
    report = {
        "status": "EXPLORATORY_UNREGISTERED",
        "item": "item170c_sec41_input_width_gpa_control_v0prime",
        "source_directive": "AUTHOR'S REPLY (2026-12-03 ~09:30 PT) to fd0740e, Point 2 (CPU-only; ZERO training; ZERO paper/ edits)",
        "student_training_performed": False,
        "zero_paper_edits": True,
        "zero_corpus_text_stored": True,
        "script_sha256": _sha256_file(Path(__file__).resolve()),
        "item170b_reference_sha256": ref170b_sha,
        "parity_vs_item170b_max_abs_diff": round(float(max_parity_diff_vs_170b), 8),
        "settings": {
            "k_target_fixed": K_TARGET,
            "matched_ks": list(MATCHED_KS),
            "v_in_rule": "k + 128 (384, 512, 640) identical for BOTH V0'(k) and V3(k)",
            "v0prime_construction": "10-round GPA on v_in = k + 128 inputs, then project consensus onto its own top-k PCs fit strictly on training rows ONLY",
            "eval_fold_seed": 2288,
            "n_bootstrap_draws": N_BOOT,
        },
        "locked_readings": readings,
        "blocks": blocks_out,
        "elapsed_s": round(time.time() - t0, 1),
    }

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    out_sha = _sha256_file(args.out_json)
    print(
        f"\n[ITEM170C] DONE_OK json={args.out_json.name} sha={out_sha[:12]} "
        f"parity_170b={max_parity_diff_vs_170b:.8f} reading='{readings['overall_reading_srm_vs_gpa_equal_k_and_input']}' "
        f"elapsed_s={report['elapsed_s']}",
        flush=True,
    )


if __name__ == "__main__":
    main()
