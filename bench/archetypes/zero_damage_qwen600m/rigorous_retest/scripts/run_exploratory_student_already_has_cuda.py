#!/usr/bin/env python3
"""
Exploratory GPU+CPU Analysis — AUTHOR'S REPLY (2026-12-06 ~08:05 PT), Item 3:
WHAT THE STUDENT ALREADY HAS (zero training; saved Step B checkpoints & bridges):
  - Runs bf16 (TF32 OFF, 300 W cap, local_files_only=True) forward pass of:
      * untouched Qwen/Qwen3-0.6B-Base (SAVES exact hidden states on 2,000 held-out Frame (ii)
        code passages = dev_local [1,000] + eval_local [1,000] to dreamer disk!)
      * arm a (s101, s102, s103) from saved step_b_placebo/ checkpoints & post_f2_bridge
      * arm b_prime (s101, s102, s103) from saved step_b_placebo/ checkpoints & post_f2_bridge
        (plus train_last_bridge diagnostic)
      * optional descriptive placebo: b_prime_shuf_inpass (s101) if present
  - Item 3a: Held-out R^2 (plus r^2 and dev->eval Ridge R^2 diagnostic) of the student-to-frame
    map per PCA-ordered Frame (ii) consensus direction (V_cons fitted strictly on train_local
    43,807 passages), averaged in bands 1-5, 6-20, 21-64, 65-256 at depths 30, 50, 70
    (read_layers = [5, 15, 22]). Also reports raw stored column order sensitivity.
    Readings (descriptive, primary = saved Procrustes bridge R^2 on 2,000 held-out passages):
      * SCAFFOLD_ALREADY_HELD if untouched student band 1-5 R^2 >= 0.80.
      * TAIL_FORCED if 3-seed mean b_prime raises band 65-256 R^2 by >= 0.10 over arm a
        while |b_prime - a| on band 1-5 < 0.02.
  - Item 3b: With the saved untouched Qwen3-0.6B-Base states on the 2,000 held-out passages,
    runs TEACHER COUNT CHECK with Qwen3-0.6B-Base held out on CODE (4-fam and 3-fam no-Gemma,
    full PCA-256 AND bands 1-5, 6-20, 21-64, 65-256; teacher GPA fitted on train_local 43,807
    passages, student PCA-256 + Procrustes fitted strictly on dev_local 1,000 passages, scored
    strictly on eval_local 1,000 passages = 7,640 pts with 2,000-draw passage bootstrap!).
    Also logs sensitivity using cal_local-fitted step0_bridge V_s.

Zero prompt/completion text stored. Zero mouse/biology references.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

import run_exploratory_live_shape_sync_qwen06b_cuda as sync_mod  # noqa: E402
import run_exploratory_code_shape_portrait_cpu as port_mod  # noqa: E402
import run_exploratory_teacher_count_check_cpu as tcc_mod  # noqa: E402
import run_exploratory_portrait_items124_cpu as i124_mod  # noqa: E402
import run_exploratory_qwen06b_cool_uncool as cu_mod  # noqa: E402

MODEL_ID = "Qwen/Qwen3-0.6B-Base"
DEPTHS = (30, 50, 70)
BANDS = (
    ("1_5", 0, 5),
    ("6_20", 5, 20),
    ("21_64", 20, 64),
    ("65_256", 64, 256),
)
SEEDS_3 = (101, 102, 103)
SEED_BOOT = 20261244
N_BOOT = 2000
RIDGE_ALPHAS = (1.0, 10.0, 100.0, 1000.0, 10000.0)


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def decide_3a_readings(unt_b15: float, diff_b65_256: float, diff_b15: float) -> dict[str, Any]:
    return {
        "scaffold_reading": "SCAFFOLD_ALREADY_HELD" if unt_b15 >= 0.80 else "SCAFFOLD_BELOW_080",
        "tail_reading": "TAIL_FORCED" if (diff_b65_256 >= 0.10 and abs(diff_b15) < 0.02) else "NOT_TAIL_FORCED",
        "untouched_band_1_5_r2": round(float(unt_b15), 5),
        "b_prime_minus_a_band_1_5_r2": round(float(diff_b15), 5),
        "b_prime_minus_a_band_65_256_r2": round(float(diff_b65_256), 5),
    }


def per_dir_r2_and_corr2(Y_true: np.ndarray, Y_pred: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return exact per-direction (R^2, Pearson r^2, Pearson r) for [N, K] matrices."""
    Yt = Y_true.astype(np.float64, copy=False)
    Yp = Y_pred.astype(np.float64, copy=False)
    mu_t = Yt.mean(axis=0, keepdims=True)
    tc = Yt - mu_t
    ss_tot = np.sum(tc * tc, axis=0)
    ss_res = np.sum((Yt - Yp) ** 2, axis=0)
    r2 = np.where(ss_tot > 1e-30, 1.0 - ss_res / ss_tot, 0.0)
    pc = Yp - Yp.mean(axis=0, keepdims=True)
    num = np.sum(tc * pc, axis=0)
    den = np.sqrt(ss_tot * np.sum(pc * pc, axis=0))
    r = np.where(den > 1e-30, num / den, 0.0)
    return r2, r * r, r


def fit_eval_ridge_multi(
    H_tr: np.ndarray, Y_tr: np.ndarray, H_ev: np.ndarray, Y_ev: np.ndarray, alphas: tuple[float, ...] = RIDGE_ALPHAS
) -> dict[str, Any]:
    """Exact spectral primal Ridge (H_tr is [~7600, 1024]) picking single best alpha via 4-fold block CV on H_tr."""
    Xtr = H_tr.astype(np.float64)
    Xev = H_ev.astype(np.float64)
    mu_x = Xtr.mean(axis=0, keepdims=True)
    Xtr_c = Xtr - mu_x
    Xev_c = Xev - mu_x
    Yt = Y_tr.astype(np.float64)
    Ye = Y_ev.astype(np.float64)
    mu_y = Yt.mean(axis=0, keepdims=True)
    Yt_c = Yt - mu_y

    # Standardize target columns ONLY for alpha selection so all 256 dirs weigh equally in CV
    std_y = Yt_c.std(axis=0, keepdims=True) + 1e-12
    n = Xtr_c.shape[0]
    cuts = np.linspace(0, n, 5, dtype=int)
    cv_scores = {a: [] for a in alphas}
    for fi in range(4):
        s, e = cuts[fi], cuts[fi + 1]
        vm = np.zeros(n, dtype=bool)
        vm[s:e] = True
        Xa, Xv = Xtr_c[~vm], Xtr_c[vm]
        Ya, Yv = Yt_c[~vm], Yt_c[vm]
        G = Xa.T @ Xa
        ev, V = np.linalg.eigh(G)
        ev = np.maximum(ev, 0.0)
        XtY = V.T @ (Xa.T @ Ya)
        XvV = Xv @ V
        for a in alphas:
            pred = XvV @ (XtY / (ev[:, None] + a))
            r2_f = 1.0 - np.sum(((Yv - pred) / std_y) ** 2, axis=0) / np.maximum(1e-30, np.sum((Yv / std_y) ** 2, axis=0))
            cv_scores[a].append(float(r2_f.mean()))
    best_a = max(alphas, key=lambda a: float(np.mean(cv_scores[a])))

    G_full = Xtr_c.T @ Xtr_c
    ev, V = np.linalg.eigh(G_full)
    ev = np.maximum(ev, 0.0)
    W = V @ ((V.T @ (Xtr_c.T @ Yt_c)) / (ev[:, None] + best_a))
    Y_hat = Xev_c @ W + mu_y
    r2, c2, r = per_dir_r2_and_corr2(Ye, Y_hat)
    return {
        "best_alpha": float(best_a),
        "cv_mean_r2_256": {str(a): round(float(np.mean(vs)), 5) for a, vs in cv_scores.items()},
        "r2_vec": r2,
        "corr2_vec": c2,
        "r_vec": r,
    }


def summarize_bands(r2: np.ndarray, c2: np.ndarray, r: np.ndarray) -> dict[str, Any]:
    out: dict[str, Any] = {
        "all_256": {
            "mean_r2": round(float(r2.mean()), 5),
            "median_r2": round(float(np.median(r2)), 5),
            "mean_corr2": round(float(c2.mean()), 5),
            "mean_r": round(float(r.mean()), 5),
            "frac_r2_gt_0": round(float((r2 > 0.0).mean()), 4),
        }
    }
    for bname, s, e in BANDS:
        out[bname] = {
            "mean_r2": round(float(r2[s:e].mean()), 5),
            "min_r2": round(float(r2[s:e].min()), 5),
            "max_r2": round(float(r2[s:e].max()), 5),
            "mean_corr2": round(float(c2[s:e].mean()), 5),
            "mean_r": round(float(r[s:e].mean()), 5),
            "frac_r2_gt_0": round(float((r2[s:e] > 0.0).mean()), 4),
        }
    return out


def passage_bootstrap_band_diff_r2(
    P_true: np.ndarray,
    P_pred_bp_seeds: list[np.ndarray],
    P_pred_a_seeds: list[np.ndarray],
    passage_offsets: np.ndarray,
    n_boot: int = N_BOOT,
    seed: int = SEED_BOOT,
) -> dict[str, Any]:
    """Passage-clustered bootstrap of 3-seed mean (b_prime R^2 - a R^2) averaged per band."""
    n_pass = len(passage_offsets) - 1
    starts = passage_offsets[:-1]
    mu_t = P_true.mean(axis=0, keepdims=True)
    ss_tot_p = np.add.reduceat((P_true - mu_t) ** 2, starts, axis=0)  # [n_pass, 256]
    ss_bp_p = sum(np.add.reduceat((P_true - Yp) ** 2, starts, axis=0) for Yp in P_pred_bp_seeds) / float(len(P_pred_bp_seeds))
    ss_a_p = sum(np.add.reduceat((P_true - Yp) ** 2, starts, axis=0) for Yp in P_pred_a_seeds) / float(len(P_pred_a_seeds))

    # Point estimate (exact match to average of per-seed R^2 because ss_tot is identical across seeds!)
    tot_full = np.maximum(1e-30, ss_tot_p.sum(axis=0))
    diff_dir_full = (ss_a_p.sum(axis=0) - ss_bp_p.sum(axis=0)) / tot_full  # R2_bp - R2_a per dir!

    rng = np.random.default_rng(seed)
    res_b = {bn: np.empty(n_boot, dtype=np.float64) for bn, _, _ in BANDS}
    res_all = np.empty(n_boot, dtype=np.float64)
    chunk = 250
    for s0 in range(0, n_boot, chunk):
        s1 = min(n_boot, s0 + chunk)
        w = rng.multinomial(n_pass, np.full(n_pass, 1.0 / n_pass), size=(s1 - s0)).astype(np.float64)
        tot_b = np.maximum(1e-30, w @ ss_tot_p)
        num_b = w @ (ss_a_p - ss_bp_p)
        d_b = num_b / tot_b  # [chunk, 256]
        res_all[s0:s1] = d_b.mean(axis=1)
        for bn, bs, be in BANDS:
            res_b[bn][s0:s1] = d_b[:, bs:be].mean(axis=1)

    def _ci(pt: float, arr: np.ndarray) -> dict[str, Any]:
        q = np.percentile(arr, [1.25, 2.5, 97.5, 98.75])
        return {
            "diff": round(float(pt), 5),
            "ci95": [round(float(q[1]), 5), round(float(q[2]), 5)],
            "ci975": [round(float(q[0]), 5), round(float(q[3]), 5)],
        }

    out = {"all_256": _ci(float(diff_dir_full.mean()), res_all)}
    for bn, bs, be in BANDS:
        out[bn] = _ci(float(diff_dir_full[bs:be].mean()), res_b[bn])
    return out


def apply_saved_bridge_to_frame2_rms(
    H: np.ndarray, A: np.ndarray, b: np.ndarray, m2: np.ndarray, s2: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Map native student H [N, D] -> (y_hat_z [N, 256], T_hat_rms [N, 256])."""
    y_hat_z = H.astype(np.float64) @ A.astype(np.float64) + b.astype(np.float64).reshape(1, -1)
    T_hat = y_hat_z * (s2.astype(np.float64).reshape(1, -1) + 1e-6) + m2.astype(np.float64).reshape(1, -1)
    return y_hat_z, T_hat


def mode_self_test() -> None:
    t0 = time.time()
    rng = np.random.default_rng(2026)
    N, D, K = 400, 64, 32
    H = rng.normal(size=(N, D))
    Q, _ = np.linalg.qr(rng.normal(size=(D, K)))
    T = H @ Q + 0.1 * rng.normal(size=(N, K))
    m2 = T.mean(axis=0, keepdims=True)
    s2 = T.std(axis=0, keepdims=True)
    # Test bridge roundtrip
    A = Q / (s2 + 1e-6)
    b = (-m2 / (s2 + 1e-6)).reshape(-1)
    yz, Th = apply_saved_bridge_to_frame2_rms(H, A, b, m2, s2)
    assert float(np.max(np.abs(Th - H @ Q))) < 1e-12
    r2, c2, r = per_dir_r2_and_corr2(T, Th)
    assert float(r2.mean()) > 0.98
    # Test Ridge solver
    rg = fit_eval_ridge_multi(H[:250], T[:250], H[250:], T[250:], alphas=(0.1, 1.0, 10.0))
    assert float(rg["r2_vec"].mean()) > 0.97
    # Test readings
    assert decide_3a_readings(0.85, 0.15, 0.01)["scaffold_reading"] == "SCAFFOLD_ALREADY_HELD"
    assert decide_3a_readings(0.85, 0.15, 0.01)["tail_reading"] == "TAIL_FORCED"
    assert decide_3a_readings(0.79, 0.15, 0.03)["scaffold_reading"] == "SCAFFOLD_BELOW_080"
    assert decide_3a_readings(0.79, 0.15, 0.03)["tail_reading"] == "NOT_TAIL_FORCED"
    print(json.dumps({
        "status": "SELF_TEST_PASS",
        "bridge_r2": round(float(r2.mean()), 5),
        "ridge_r2": round(float(rg["r2_vec"].mean()), 5),
        "script_sha256": sha256_file(Path(__file__)),
        "elapsed_sec": round(time.time() - t0, 3),
    }))


def mode_run(args: argparse.Namespace) -> None:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    t0 = time.time()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    assert torch.cuda.is_available(), "CUDA required for --mode run"

    pack_p = Path(args.frames_pack)
    ckpt_dir = Path(args.ckpt_dir)
    cdir = Path(args.cache_dir)
    sdir = Path(args.scaleup_dir)
    out_p = Path(args.out_json)
    save_states_p = Path(args.save_student_states)

    pack_npz = np.load(pack_p, allow_pickle=False)
    pack = {k: pack_npz[k] for k in ("kept_orig_rows", "train_local", "dev_local", "eval_local", "cal_local", "ids_flat", "ids_off", "pts_flat", "pts_off")}
    train_local = pack["train_local"].astype(np.int64)
    dev_local = pack["dev_local"].astype(np.int64)
    eval_local = pack["eval_local"].astype(np.int64)
    cal_local = pack["cal_local"].astype(np.int64)
    pts_off = pack["pts_off"].astype(np.int64)
    kept_rows = pack["kept_orig_rows"].astype(np.int64)
    n_pts_all = int(pack["pts_flat"].shape[0])

    # Strict disjointness assertions!
    s_tr, s_dev, s_ev, s_cal = set(train_local.tolist()), set(dev_local.tolist()), set(eval_local.tolist()), set(cal_local.tolist())
    assert len(s_dev & s_ev) == 0, "dev_local overlaps eval_local!"
    assert len(s_tr & s_dev) == 0, "train_local overlaps dev_local!"
    assert len(s_tr & s_ev) == 0, "train_local overlaps eval_local!"
    assert len(s_cal & s_dev) == 0 and len(s_cal & s_ev) == 0, "cal_local overlaps held-out dev/eval!"
    held2000_local = np.concatenate([dev_local, eval_local])
    print(f"[DISJOINT OK] train={len(train_local)}, cal={len(cal_local)}, dev={len(dev_local)}, eval={len(eval_local)} -> heldout={len(held2000_local)}", flush=True)

    def _chunks(rows: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        chs = [np.arange(pts_off[r], pts_off[r + 1], dtype=np.int64) for r in rows.tolist()]
        idx = np.concatenate(chs)
        offs = np.concatenate([[0], np.cumsum([len(c) for c in chs], dtype=np.int64)])
        return idx, offs

    tr_idx, _ = _chunks(train_local)
    dev_idx, dev_offs = _chunks(dev_local)
    ev_idx, ev_offs = _chunks(eval_local)
    h2k_idx, h2k_offs = _chunks(held2000_local)
    n_dev_pts = len(dev_idx)
    n_ev_pts = len(ev_idx)
    assert len(h2k_idx) == n_dev_pts + n_ev_pts
    print(f"  read pts: train={len(tr_idx)}, dev={n_dev_pts}, eval={n_ev_pts}, held2000={len(h2k_idx)}", flush=True)

    # Fit Frame (ii) exact descending-variance PCA basis (mu_c, V_c) strictly on train_local
    s0_br = np.load(ckpt_dir / "live_sync_step0_bridge.npz", allow_pickle=False)
    sel_layers = [int(x) for x in s0_br["read_layers"].tolist()]
    depth_to_layer = {d: sel_layers[i] for i, d in enumerate(DEPTHS)}
    print(f"  read_layers={depth_to_layer}", flush=True)

    f2_mu, f2_std, cons_mu, cons_V, cons_ev = {}, {}, {}, {}, {}
    T2_h2k, P2_h2k = {}, {}
    for d in DEPTHS:
        f2_mu[d] = pack_npz[f"frame2_mu_{d}"].astype(np.float64).reshape(1, -1)
        f2_std[d] = pack_npz[f"frame2_std_{d}"].astype(np.float64).reshape(1, -1)
        F2_tr = pack_npz[f"frame2_rms_{d}"][tr_idx].astype(np.float64)
        mu_c = F2_tr.mean(axis=0, keepdims=True)
        ev_c, V_c = i124_mod.cov_top_eigbasis(F2_tr)
        cons_mu[d], cons_V[d], cons_ev[d] = mu_c, V_c, ev_c
        T2_h2k[d] = pack_npz[f"frame2_rms_{d}"][h2k_idx].astype(np.float64)
        P2_h2k[d] = (T2_h2k[d] - mu_c) @ V_c
        del F2_tr
    pack_npz.close()

    # Load tokenizer & base untouched Qwen3-0.6B-Base (local_files_only=True, bf16)
    print(f"\n[GPU] Loading {MODEL_ID} (bf16, TF32 OFF, local_files_only=True) ...", flush=True)
    tok = AutoTokenizer.from_pretrained(MODEL_ID, local_files_only=True)
    pad_id = int(tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id)
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.bfloat16, local_files_only=True).to("cuda").eval()
    layers = model.model.layers

    def _extract_model_h2k(tag: str) -> dict[int, np.ndarray]:
        tx = time.time()
        with torch.no_grad():
            H_map = sync_mod._extract_student_states_on_rows(model, layers, pack, held2000_local, sel_layers, pad_id, batch_size=16)
        torch.cuda.synchronize()
        print(f"  extracted {tag:28s}: {len(h2k_idx)} pts in {time.time()-tx:.1f}s (peak_alloc={torch.cuda.max_memory_allocated()/1024**3:.2f} GiB)", flush=True)
        return {d: H_map[depth_to_layer[d]] for d in DEPTHS}

    def _eval_arm_bridge(H_d: dict[int, np.ndarray], br_npz: Any, prefix: str, run_ridge: bool = True) -> tuple[dict[str, Any], dict[int, np.ndarray]]:
        by_d = {}
        P_hat_map = {}
        for d in DEPTHS:
            A = br_npz[f"{prefix}bridge_A_{d}"]
            b = br_npz[f"{prefix}bridge_b_{d}"]
            yz_hat, T_hat = apply_saved_bridge_to_frame2_rms(H_d[d], A, b, f2_mu[d], f2_std[d])
            P_hat = (T_hat - cons_mu[d]) @ cons_V[d]
            P_hat_map[d] = P_hat
            # Primary: PCA-ordered consensus directions on all 2,000 held-out passages
            r2_2k, c2_2k, r_2k = per_dir_r2_and_corr2(P2_h2k[d], P_hat)
            # Split eval_local (1,000 passages) cross-check
            r2_ev, c2_ev, r_ev = per_dir_r2_and_corr2(P2_h2k[d][n_dev_pts:], P_hat[n_dev_pts:])
            # Raw stored z-scored Frame (ii) column order cross-check
            Tz_true = (T2_h2k[d] - f2_mu[d]) / (f2_std[d] + 1e-6)
            r2_raw, c2_raw, r_raw = per_dir_r2_and_corr2(Tz_true, yz_hat)
            rec_d: dict[str, Any] = {
                "pca_ordered_heldout2000": summarize_bands(r2_2k, c2_2k, r_2k),
                "pca_ordered_eval1000": summarize_bands(r2_ev, c2_ev, r_ev),
                "raw_stored_col_heldout2000": summarize_bands(r2_raw, c2_raw, r_raw),
                "per_dir_r2_heldout2000": [round(float(x), 5) for x in r2_2k.tolist()],
                "per_dir_corr2_heldout2000": [round(float(x), 5) for x in c2_2k.tolist()],
            }
            if run_ridge:
                rg = fit_eval_ridge_multi(
                    H_d[d][:n_dev_pts], P2_h2k[d][:n_dev_pts], H_d[d][n_dev_pts:], P2_h2k[d][n_dev_pts:]
                )
                rec_d["ridge_dev1000_to_eval1000"] = {
                    "best_alpha": rg["best_alpha"],
                    "cv_mean_r2_256": rg["cv_mean_r2_256"],
                    "bands": summarize_bands(rg["r2_vec"], rg["corr2_vec"], rg["r_vec"]),
                }
            by_d[str(d)] = rec_d
        return by_d, P_hat_map

    # 1. Untouched Qwen3-0.6B-Base + SAVE states to dreamer disk!
    torch.cuda.reset_peak_memory_stats()
    H_unt = _extract_model_h2k("untouched_step0")
    save_states_p.parent.mkdir(parents=True, exist_ok=True)
    save_dict: dict[str, Any] = {
        "model_id": np.array(MODEL_ID),
        "read_layers": np.array(sel_layers, dtype=np.int32),
        "depths": np.array(DEPTHS, dtype=np.int32),
        "dev_local": dev_local.astype(np.int32),
        "eval_local": eval_local.astype(np.int32),
        "dev_offsets": dev_offs.astype(np.int64),
        "eval_offsets": ev_offs.astype(np.int64),
        "n_dev_pts": np.array([n_dev_pts], dtype=np.int64),
        "n_ev_pts": np.array([n_ev_pts], dtype=np.int64),
    }
    for d in DEPTHS:
        save_dict[f"dev_H_{d}"] = H_unt[d][:n_dev_pts].astype(np.float16)
        save_dict[f"eval_H_{d}"] = H_unt[d][n_dev_pts:].astype(np.float16)
    np.savez_compressed(save_states_p, **save_dict)
    saved_sha = sha256_file(save_states_p)
    saved_bytes = int(save_states_p.stat().st_size)
    print(f"  [SAVED STUDENT STATES] {save_states_p.name} ({saved_bytes/1e6:.1f} MB, sha={saved_sha[:12]})", flush=True)

    arm_results: dict[str, Any] = {}
    arm_results["untouched_step0"] = _eval_arm_bridge(H_unt, s0_br, prefix="", run_ridge=True)[0]
    for d in DEPTHS:
        b = arm_results["untouched_step0"][str(d)]["pca_ordered_heldout2000"]
        rg = arm_results["untouched_step0"][str(d)]["ridge_dev1000_to_eval1000"]["bands"]
        print(
            f"  [3a untouched d{d}] bridge R2: 1-5={b['1_5']['mean_r2']:.4f} 6-20={b['6_20']['mean_r2']:.4f} 21-64={b['21_64']['mean_r2']:.4f} 65-256={b['65_256']['mean_r2']:.4f} | "
            f"corr2: 1-5={b['1_5']['mean_corr2']:.4f} 65-256={b['65_256']['mean_corr2']:.4f} | "
            f"ridge R2: 1-5={rg['1_5']['mean_r2']:.4f} 6-20={rg['6_20']['mean_r2']:.4f} 21-64={rg['21_64']['mean_r2']:.4f} 65-256={rg['65_256']['mean_r2']:.4f}",
            flush=True,
        )

    # 2. Arms a (s101..s103) and b_prime (s101..s103), plus optional b_prime_shuf_inpass (s101)
    P_hat_a: dict[int, list[np.ndarray]] = {d: [] for d in DEPTHS}
    P_hat_bp: dict[int, list[np.ndarray]] = {d: [] for d in DEPTHS}
    P_hat_bp_tlast: dict[int, list[np.ndarray]] = {d: [] for d in DEPTHS}

    for arm_name in ("a", "b_prime"):
        for sd in SEEDS_3:
            tag = f"{arm_name}_s{sd}"
            pt_p = ckpt_dir / f"live_sync_{arm_name}_s{sd}_bf16_state_dict.pt"
            br_p = ckpt_dir / f"live_sync_{arm_name}_s{sd}_bridge.npz"
            assert pt_p.exists() and br_p.exists(), f"Missing {pt_p} or {br_p}"
            st = torch.load(pt_p, map_location="cpu", weights_only=True)
            model.load_state_dict(st, strict=True)
            del st
            H_cur = _extract_model_h2k(tag)
            br = np.load(br_p, allow_pickle=False)
            res_post, pm_post = _eval_arm_bridge(H_cur, br, prefix="post_f2_", run_ridge=True)
            arm_results[tag] = res_post
            if arm_name == "a":
                for d in DEPTHS:
                    P_hat_a[d].append(pm_post[d])
            else:
                for d in DEPTHS:
                    P_hat_bp[d].append(pm_post[d])
                res_tl, pm_tl = _eval_arm_bridge(H_cur, br, prefix="train_last_", run_ridge=False)
                arm_results[f"{tag}_train_last_bridge"] = res_tl
                for d in DEPTHS:
                    P_hat_bp_tlast[d].append(pm_tl[d])
            br.close()
            del H_cur

    shuf_pt = ckpt_dir / "live_sync_b_prime_shuf_inpass_s101_bf16_state_dict.pt"
    shuf_br = ckpt_dir / "live_sync_b_prime_shuf_inpass_s101_bridge.npz"
    if shuf_pt.exists() and shuf_br.exists():
        st = torch.load(shuf_pt, map_location="cpu", weights_only=True)
        model.load_state_dict(st, strict=True)
        del st
        H_sh = _extract_model_h2k("b_prime_shuf_inpass_s101")
        br = np.load(shuf_br, allow_pickle=False)
        arm_results["b_prime_shuf_inpass_s101_desc"] = _eval_arm_bridge(H_sh, br, prefix="post_f2_", run_ridge=True)[0]
        br.close()
        del H_sh

    # Free GPU memory immediately before CPU Item 3b TCC!
    del model, layers
    torch.cuda.empty_cache()

    # Aggregate 3-seed summaries + passage-clustered bootstrap for b_prime - a
    summary_3a: dict[str, Any] = {"by_depth": {}}
    unt_15_all, diff_15_all, diff_65_all = [], [], []
    unt_15_rg_all, diff_15_rg_all, diff_65_rg_all = [], [], []
    for d in DEPTHS:
        ds = str(d)
        boot_post = passage_bootstrap_band_diff_r2(P2_h2k[d], P_hat_bp[d], P_hat_a[d], h2k_offs, n_boot=N_BOOT, seed=SEED_BOOT + d)
        boot_tl = passage_bootstrap_band_diff_r2(P2_h2k[d], P_hat_bp_tlast[d], P_hat_a[d], h2k_offs, n_boot=N_BOOT, seed=SEED_BOOT + 500 + d)
        means_tbl = {}
        for bn in ("1_5", "6_20", "21_64", "65_256", "all_256"):
            u_r2 = arm_results["untouched_step0"][ds]["pca_ordered_heldout2000"][bn]["mean_r2"]
            u_c2 = arm_results["untouched_step0"][ds]["pca_ordered_heldout2000"][bn]["mean_corr2"]
            u_rg = arm_results["untouched_step0"][ds]["ridge_dev1000_to_eval1000"]["bands"][bn]["mean_r2"]
            a_r2 = float(np.mean([arm_results[f"a_s{s}"][ds]["pca_ordered_heldout2000"][bn]["mean_r2"] for s in SEEDS_3]))
            a_c2 = float(np.mean([arm_results[f"a_s{s}"][ds]["pca_ordered_heldout2000"][bn]["mean_corr2"] for s in SEEDS_3]))
            a_rg = float(np.mean([arm_results[f"a_s{s}"][ds]["ridge_dev1000_to_eval1000"]["bands"][bn]["mean_r2"] for s in SEEDS_3]))
            bp_r2 = float(np.mean([arm_results[f"b_prime_s{s}"][ds]["pca_ordered_heldout2000"][bn]["mean_r2"] for s in SEEDS_3]))
            bp_c2 = float(np.mean([arm_results[f"b_prime_s{s}"][ds]["pca_ordered_heldout2000"][bn]["mean_corr2"] for s in SEEDS_3]))
            bp_rg = float(np.mean([arm_results[f"b_prime_s{s}"][ds]["ridge_dev1000_to_eval1000"]["bands"][bn]["mean_r2"] for s in SEEDS_3]))
            bpt_r2 = float(np.mean([arm_results[f"b_prime_s{s}_train_last_bridge"][ds]["pca_ordered_heldout2000"][bn]["mean_r2"] for s in SEEDS_3]))
            means_tbl[bn] = {
                "untouched_bridge_r2": round(u_r2, 5),
                "a_3seed_bridge_r2": round(a_r2, 5),
                "b_prime_3seed_post_bridge_r2": round(bp_r2, 5),
                "b_prime_3seed_train_last_bridge_r2": round(bpt_r2, 5),
                "b_prime_minus_a_post_bridge_boot": boot_post[bn],
                "b_prime_minus_a_train_last_boot": boot_tl[bn],
                "untouched_bridge_corr2": round(u_c2, 5),
                "a_3seed_bridge_corr2": round(a_c2, 5),
                "b_prime_3seed_bridge_corr2": round(bp_c2, 5),
                "b_prime_minus_a_corr2": round(bp_c2 - a_c2, 5),
                "untouched_ridge_r2": round(u_rg, 5),
                "a_3seed_ridge_r2": round(a_rg, 5),
                "b_prime_3seed_ridge_r2": round(bp_rg, 5),
                "b_prime_minus_a_ridge_r2": round(bp_rg - a_rg, 5),
            }
        rd_post = decide_3a_readings(
            means_tbl["1_5"]["untouched_bridge_r2"],
            means_tbl["65_256"]["b_prime_minus_a_post_bridge_boot"]["diff"],
            means_tbl["1_5"]["b_prime_minus_a_post_bridge_boot"]["diff"],
        )
        rd_rg = decide_3a_readings(
            means_tbl["1_5"]["untouched_ridge_r2"],
            means_tbl["65_256"]["b_prime_minus_a_ridge_r2"],
            means_tbl["1_5"]["b_prime_minus_a_ridge_r2"],
        )
        unt_15_all.append(means_tbl["1_5"]["untouched_bridge_r2"])
        diff_15_all.append(means_tbl["1_5"]["b_prime_minus_a_post_bridge_boot"]["diff"])
        diff_65_all.append(means_tbl["65_256"]["b_prime_minus_a_post_bridge_boot"]["diff"])
        unt_15_rg_all.append(means_tbl["1_5"]["untouched_ridge_r2"])
        diff_15_rg_all.append(means_tbl["1_5"]["b_prime_minus_a_ridge_r2"])
        diff_65_rg_all.append(means_tbl["65_256"]["b_prime_minus_a_ridge_r2"])
        summary_3a["by_depth"][ds] = {
            "bands": means_tbl,
            "reading_primary_post_bridge": rd_post,
            "reading_diagnostic_ridge": rd_rg,
        }
        print(
            f"\n  [3a SUMMARY d{d}] post-bridge R2 (unt / a / b' / b'-a):"
            f"\n    1-5   : {means_tbl['1_5']['untouched_bridge_r2']:.4f} / {means_tbl['1_5']['a_3seed_bridge_r2']:.4f} / {means_tbl['1_5']['b_prime_3seed_post_bridge_r2']:.4f} / {means_tbl['1_5']['b_prime_minus_a_post_bridge_boot']['diff']:+.4f} {means_tbl['1_5']['b_prime_minus_a_post_bridge_boot']['ci95']}"
            f"\n    6-20  : {means_tbl['6_20']['untouched_bridge_r2']:.4f} / {means_tbl['6_20']['a_3seed_bridge_r2']:.4f} / {means_tbl['6_20']['b_prime_3seed_post_bridge_r2']:.4f} / {means_tbl['6_20']['b_prime_minus_a_post_bridge_boot']['diff']:+.4f} {means_tbl['6_20']['b_prime_minus_a_post_bridge_boot']['ci95']}"
            f"\n    21-64 : {means_tbl['21_64']['untouched_bridge_r2']:.4f} / {means_tbl['21_64']['a_3seed_bridge_r2']:.4f} / {means_tbl['21_64']['b_prime_3seed_post_bridge_r2']:.4f} / {means_tbl['21_64']['b_prime_minus_a_post_bridge_boot']['diff']:+.4f} {means_tbl['21_64']['b_prime_minus_a_post_bridge_boot']['ci95']}"
            f"\n    65-256: {means_tbl['65_256']['untouched_bridge_r2']:.4f} / {means_tbl['65_256']['a_3seed_bridge_r2']:.4f} / {means_tbl['65_256']['b_prime_3seed_post_bridge_r2']:.4f} / {means_tbl['65_256']['b_prime_minus_a_post_bridge_boot']['diff']:+.4f} {means_tbl['65_256']['b_prime_minus_a_post_bridge_boot']['ci95']}"
            f"\n    RIDGE R2 (unt / a / b' / b'-a): 1-5={means_tbl['1_5']['untouched_ridge_r2']:.4f}/{means_tbl['1_5']['a_3seed_ridge_r2']:.4f}/{means_tbl['1_5']['b_prime_3seed_ridge_r2']:.4f}({means_tbl['1_5']['b_prime_minus_a_ridge_r2']:+.4f}) | "
            f"6-20={means_tbl['6_20']['untouched_ridge_r2']:.4f}/{means_tbl['6_20']['a_3seed_ridge_r2']:.4f}/{means_tbl['6_20']['b_prime_3seed_ridge_r2']:.4f}({means_tbl['6_20']['b_prime_minus_a_ridge_r2']:+.4f}) | "
            f"21-64={means_tbl['21_64']['untouched_ridge_r2']:.4f}/{means_tbl['21_64']['a_3seed_ridge_r2']:.4f}/{means_tbl['21_64']['b_prime_3seed_ridge_r2']:.4f}({means_tbl['21_64']['b_prime_minus_a_ridge_r2']:+.4f}) | "
            f"65-256={means_tbl['65_256']['untouched_ridge_r2']:.4f}/{means_tbl['65_256']['a_3seed_ridge_r2']:.4f}/{means_tbl['65_256']['b_prime_3seed_ridge_r2']:.4f}({means_tbl['65_256']['b_prime_minus_a_ridge_r2']:+.4f})"
            f"\n    reading_bridge={rd_post['scaffold_reading']} / {rd_post['tail_reading']} | reading_ridge={rd_rg['scaffold_reading']} / {rd_rg['tail_reading']}",
            flush=True,
        )

    summary_3a["mean_3depth_reading_primary_post_bridge"] = decide_3a_readings(
        float(np.mean(unt_15_all)), float(np.mean(diff_65_all)), float(np.mean(diff_15_all))
    )
    summary_3a["mean_3depth_reading_diagnostic_ridge"] = decide_3a_readings(
        float(np.mean(unt_15_rg_all)), float(np.mean(diff_65_rg_all)), float(np.mean(diff_15_rg_all))
    )

    # =========================================================================
    # ITEM 3b: TEACHER COUNT CHECK WITH UNTOUCHED Qwen3-0.6B-Base HELD OUT ON CODE!
    # =========================================================================
    print("\n[3b] TEACHER COUNT CHECK — Qwen3-0.6B-Base HELD OUT ON CODE (zero leakage: dev_local fit -> eval_local score) ...", flush=True)
    t_paths_code = {
        "gemma4_31b": sdir / "out_big_bf16" / "pca256_gemma4_31b_bf16.npz",
        "olmo3_32b": cdir / "pca256_olmo3_32b_bf16.npz",
        "llama31_8b": sdir / "cache_bf16_2fam" / "pca256_llama31_8b_bf16.npz",
        "mistral7b": sdir / "cache_bf16_2fam" / "pca256_mistral7b_bf16.npz",
    }
    t_npzs = {k: np.load(p, allow_pickle=False) for k, p in t_paths_code.items()}
    code_4 = ["gemma4_31b", "olmo3_32b", "llama31_8b", "mistral7b"]
    code_3 = ["olmo3_32b", "llama31_8b", "mistral7b"]

    item3b: dict[str, Any] = {
        "protocol": (
            "Teacher orthogonal GPA rotations fitted strictly on train_local (43,807 passages = 333,435 pts). "
            "Student (untouched Qwen3-0.6B-Base) PCA-256 and orthogonal Procrustes rotation to teacher consensus "
            "fitted strictly on dev_local (1,000 passages). All D_ij, a, b, a-b, ceiling, and 2,000-draw passage "
            "bootstrap CIs evaluated strictly on eval_local (1,000 passages = 7,640 pts). "
            "Sensitivity with cal_local-fitted step0_bridge V_s also reported."
        ),
        "mandatory_method_caveats": {
            "exact_identity_curve": tcc_mod.IDENTITY_STATEMENT,
            "shared_residue_cancellation": tcc_mod.SHARED_RESIDUE_STATEMENT,
        },
        "by_depth": {},
    }

    for d in DEPTHS:
        X_tr_t, X_dev_t, X_ev_t = {}, {}, {}
        for tn in code_4:
            Z_all = port_mod.slice_teacher_z_compact(t_npzs[tn], d, kept_rows, pts_off, n_pts_all)
            X_tr_t[tn], _, _ = tcc_mod.center_and_unit_frob(Z_all[tr_idx])
            X_dev_t[tn], _, _ = tcc_mod.center_and_unit_frob(Z_all[dev_idx])
            X_ev_t[tn], _, _ = tcc_mod.center_and_unit_frob(Z_all[ev_idx])
            del Z_all
        grams_t = tcc_mod.precompute_gram_blocks(X_tr_t)

        # Student PCA-256 fitted strictly on dev_local (1,000 passages)
        H_dev = H_unt[d][:n_dev_pts].astype(np.float64)
        H_ev = H_unt[d][n_dev_pts:].astype(np.float64)
        mu_sd, _, V_sd, _ = port_mod.svd_eig_full(H_dev, top_k=256)
        Xs_dev, _, _ = tcc_mod.center_and_unit_frob((H_dev - mu_sd) @ V_sd[:, :256])
        Xs_ev, _, _ = tcc_mod.center_and_unit_frob((H_ev - mu_sd) @ V_sd[:, :256])

        # Sensitivity: cal_local-fitted V_s from saved live_sync_step0_bridge.npz
        mu_sc = s0_br[f"mu_s_{d}"].astype(np.float64)
        V_sc = s0_br[f"V_s_{d}"].astype(np.float64)
        Xs_dev_cal, _, _ = tcc_mod.center_and_unit_frob((H_dev - mu_sc) @ V_sc)
        Xs_ev_cal, _, _ = tcc_mod.center_and_unit_frob((H_ev - mu_sc) @ V_sc)

        d_out = {}
        for lbl, ts in [("all_4_teachers", code_4), ("no_gemma_3_teachers", code_3)]:
            R_t, _ = tcc_mod.fit_gpa_from_grams(ts, grams_t)
            # Train-fitted consensus PCA basis V_ts for bands
            mt = len(ts)
            cc_ts = np.zeros((256, 256), dtype=np.float64)
            for ti in ts:
                for tj in ts:
                    cc_ts += R_t[ti].T @ grams_t[(ti, tj)] @ R_t[tj]
            cc_ts /= float(mt * mt)
            cc_ts = 0.5 * (cc_ts + cc_ts.T)
            _, V_ts = np.linalg.eigh(cc_ts)
            V_ts = V_ts[:, ::-1]

            C_dev = sum(X_dev_t[t] @ R_t[t] for t in ts) / float(mt)
            R_s = tcc_mod.ortho_procrustes(Xs_dev.T @ C_dev)
            Y_ev_full = {t: (X_ev_t[t] @ R_t[t]) @ V_ts for t in ts}
            Y_ev_full["qwen3_06b_base"] = (Xs_ev @ R_s) @ V_ts
            full_res = tcc_mod.eval_decomposition_and_bootstrap(
                ts, "qwen3_06b_base", Y_ev_full, ev_offs, n_boot=N_BOOT, seed=SEED_BOOT + 1000 + d * 10 + mt
            )
            bands_res = {}
            for bi, (bn, bs, be) in enumerate(BANDS):
                Yb = {m: Y_ev_full[m][:, bs:be] for m in list(ts) + ["qwen3_06b_base"]}
                bands_res[bn] = tcc_mod.eval_decomposition_and_bootstrap(
                    ts, "qwen3_06b_base", Yb, ev_offs, n_boot=N_BOOT, seed=SEED_BOOT + 2000 + d * 10 + bi
                )
            # cal_local sensitivity (full-256)
            R_s_cal = tcc_mod.ortho_procrustes(Xs_dev_cal.T @ C_dev)
            Y_ev_cal = {t: X_ev_t[t] @ R_t[t] for t in ts}
            Y_ev_cal["qwen3_06b_base"] = Xs_ev_cal @ R_s_cal
            cal_res = tcc_mod.eval_decomposition_and_bootstrap(
                ts, "qwen3_06b_base", Y_ev_cal, ev_offs, n_boot=N_BOOT, seed=SEED_BOOT + 3000 + d * 10 + mt, verify_subset_identity=False
            )
            d_out[lbl] = {
                "full_256": full_res,
                "bands": bands_res,
                "cal_local_Vs_sensitivity_full256": {
                    "a": cal_res["a"],
                    "b": cal_res["b"],
                    "a_minus_b": cal_res["a_minus_b"],
                    "ceiling": cal_res["ceiling"],
                    "ci95": cal_res["ceiling_boot"]["ci95"],
                    "reading": cal_res["reading"],
                },
            }
            print(
                f"  [3b CODE d{d} {lbl:19s}] full256: a={full_res['a']:.4f} b={full_res['b']:.4f} a-b={full_res['a_minus_b']:+.4f} "
                f"ceil={full_res['ceiling']} ci95={full_res['ceiling_boot']['ci95']} [{full_res['reading']}] (cal_Vs={cal_res['ceiling']}) | "
                f"bands: 1-5={bands_res['1_5']['ceiling']} 6-20={bands_res['6_20']['ceiling']} 21-64={bands_res['21_64']['ceiling']} 65-256={bands_res['65_256']['ceiling']}",
                flush=True,
            )
        item3b["by_depth"][str(d)] = d_out
        del X_tr_t, X_dev_t, X_ev_t, grams_t

    for z in t_npzs.values():
        z.close()
    s0_br.close()

    rep = {
        "status": "OK",
        "authority_ref": "Author Reply 2026-12-06 ~08:05 PT, Item 3 (WHAT THE STUDENT ALREADY HAS: 3a band R^2 + 3b Qwen3-0.6B-Base held-out code TEACHER COUNT CHECK)",
        "zero_text_stored": True,
        "script_sha256": sha256_file(Path(__file__)),
        "model_id": MODEL_ID,
        "dtype": "bfloat16",
        "tf32_enabled": False,
        "gpu_name": torch.cuda.get_device_name(0),
        "read_layers": depth_to_layer,
        "split_sizes": {
            "train_local_passages": int(len(train_local)),
            "cal_local_passages": int(len(cal_local)),
            "dev_local_passages": int(len(dev_local)),
            "eval_local_passages": int(len(eval_local)),
            "heldout_total_passages": int(len(held2000_local)),
            "dev_read_pts": int(n_dev_pts),
            "eval_read_pts": int(n_ev_pts),
            "heldout_total_read_pts": int(len(h2k_idx)),
            "all_splits_disjoint": True,
        },
        "saved_student_states_artifact": {
            "filename": save_states_p.name,
            "bytes": saved_bytes,
            "sha256": saved_sha,
            "stored_dtype": "float16",
            "location_note": "Persisted on dreamer local disk (zero Mac, zero Hugging Face).",
        },
        "item_3a_summary": summary_3a,
        "item_3a_per_arm_records": arm_results,
        "item_3b_student_heldout_code_tcc": item3b,
        "elapsed_sec": round(time.time() - t0, 2),
    }
    sha = cu_mod.check_privacy_and_write(rep, out_p)
    print(f"\n[ITEM_3 DONE] elapsed={rep['elapsed_sec']:.1f}s | sha={sha[:12]} | 3a_bridge={summary_3a['mean_3depth_reading_primary_post_bridge']} | 3a_ridge={summary_3a['mean_3depth_reading_diagnostic_ridge']}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description="Item 3: WHAT THE STUDENT ALREADY HAS (3a band R^2 + 3b student held-out code TCC)")
    ap.add_argument("--mode", choices=("self_test", "run"), required=True)
    ap.add_argument("--frames-pack", default="/tmp/livesync_dreamer/data/live_sync_frames_pack.npz")
    ap.add_argument("--ckpt-dir", default="")
    ap.add_argument("--cache-dir", default="")
    ap.add_argument("--scaleup-dir", default="")
    ap.add_argument("--save-student-states", default="")
    ap.add_argument("--out-json", default="")
    args = ap.parse_args()
    if args.mode == "self_test":
        mode_self_test()
    else:
        mode_run(args)


if __name__ == "__main__":
    main()
