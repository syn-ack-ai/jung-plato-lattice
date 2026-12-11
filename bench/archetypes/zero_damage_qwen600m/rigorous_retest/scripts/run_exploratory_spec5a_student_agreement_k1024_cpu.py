"""Exploratory Spec 5a — Student-to-Consensus Agreement Spectrum at k = 1,024 (CPU, Cached States).

STATUS: EXPLORATORY_UNREGISTERED (dated pre-run amendment written after early Test S block-6 log lines were seen).
Does NOT touch running Test S; no change to Test S rules.

Protocol:
  - Datasets: `world_myth` (`world_myth_eval_380` / train `2,483` pass) and `formal_logic` (`formal_logic_eval_295` / train).
  - Blocks: `6, 8, 14` (`22 / 30 / 50%` relative depth of `Qwen/Qwen3-0.6B`, full `1,024`-dim hidden state).
  - Consensus: 5-teacher consensus at `k = 1,024` (each teacher projected via centered-covariance PCA to top 1,024 on
    training passages only, RMS-1 normalized; both 10-iter `GPA_5Fam` and whitened `GCCA_5Fam` fitted strictly on
    training passages and applied frozen to held-out passages).
  - Exact same per-direction whitened-GCCA agreement statistic (`reg = 0.05`) and all-shuffled null as
    `pca_k1024_agreement_spectrum_report.json`, between the student's full 1,024-dim state and the 5-teacher
    `k = 1,024` consensus:
      * Fit strictly on training passages (`[H_stu_tr, C_cons_tr]`), score strictly on held-out passages
        (`[H_stu_ev, C_cons_ev]`) with zero held-out refitting (also logs in-sample train agreement for
        direct apples-to-apples comparison with `pca_k1024_agreement_spectrum_report.json`).
      * Reports per-rank held-out agreement (`pair_corr_ev` and 2-view `mean_r2_ev = 0.5*(r2_stu + r2_cons)`),
        all-shuffled null max (single-seed and 5-seed max), number of ranks clearing the all-shuffled null max,
        and exact 1-indexed rank where the curve first comes within `0.02` of the all-shuffled null (both
        rank-matched and global null max).
      * Reports `student_top256_train_var_explained`, `student_top512_train_var_explained`, and
        `student_top1024_train_var_explained` (= 1.0) at every block.
  - Pre-stated question: How many directions does the student share with the teachers, and is it more than 256?
  - Optional helper `--save-wide-donors-npz`: saves the exact train-only `k = 512` and `k = 1,024` donor bundle
    (5 teachers + `GPA_5Fam`) for Spec 5b (`run_exploratory_spec5b_wide_swap_cuda.py`) in the same pass.
"""
import argparse
import gc
import json
import os
from pathlib import Path
import sys
import time

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
RIG_DIR = SCRIPT_DIR.parent
JPL_V4 = RIG_DIR / "v4_reasoning_unlock"
REPO_ROOT = SCRIPT_DIR.parents[4] if len(SCRIPT_DIR.parents) >= 5 else SCRIPT_DIR.parent
SYS_ROOT = Path(os.environ.get("SYSTEMONE_ROOT", str(REPO_ROOT.parent)))
E258_DIR = SYS_ROOT / "exp258_code_lattice"
E264_DIR = SYS_ROOT / "exp264_world_myth_jung"
E266_DIR = SYS_ROOT / "exp266_formal_logic"

MODEL_ID = "Qwen/Qwen3-0.6B"
TEACHERS_5 = ("gemma4_31b", "qwen38_27b", "inkling2_mini", "llama31_8b", "mistral7b")
ALL_7 = TEACHERS_5 + ("phi4_mini", "olmo3_7b")
DEPTHS = (22, 30, 50)
DEPTH_TO_BLOCK = {22: 6, 30: 8, 50: 14}
K_SPEC5A = 1024
GCCA_REG = 0.05
N_NULL_SEEDS = 5


def _pca_top_k_train_only(Xtr: np.ndarray, Xev: np.ndarray, k: int):
    """Exact centered-covariance train-only PCA (matching `cl.pca_project`), returning RMS-1 (Ztr, Zev, var_kept)."""
    Xtr64 = np.asarray(Xtr, dtype=np.float64)
    mu = Xtr64.mean(axis=0, keepdims=True)
    Xc = Xtr64 - mu
    cov = (Xc.T @ Xc) / float(len(Xc))
    vals, vecs = np.linalg.eigh(cov)
    order = np.argsort(vals)[::-1]
    k_eff = min(int(k), len(order))
    V_k = vecs[:, order[:k_eff]]
    tot_v = float(np.maximum(0.0, vals).sum())
    var_k = float(np.maximum(0.0, vals[order[:k_eff]]).sum() / max(1e-12, tot_v))
    Ztr = Xc @ V_k
    rms = max(1e-12, float(np.sqrt(np.mean(Ztr ** 2))))
    Ztr /= rms
    Zev = ((np.asarray(Xev, dtype=np.float64) - mu) @ V_k) / rms
    return Ztr, Zev, var_k


def _student_var_explained_train(Htr: np.ndarray) -> dict:
    """Exact train-only centered-covariance variance explained by student top-{256, 512, 1024} PCs."""
    X = np.asarray(Htr, dtype=np.float64)
    Xc = X - X.mean(axis=0, keepdims=True)
    cov = (Xc.T @ Xc) / float(len(Xc))
    vals = np.maximum(0.0, np.linalg.eigvalsh(cov))[::-1]
    tot = max(1e-12, float(vals.sum()))
    return {
        "student_top256_train_var_explained": round(float(vals[:256].sum() / tot), 6),
        "student_top512_train_var_explained": round(float(vals[:512].sum() / tot), 6),
        "student_top1024_train_var_explained": round(float(vals[: min(1024, len(vals))].sum() / tot), 6),
    }


def _fit_2view_whitened_gcca_and_project(X_tr: np.ndarray, Y_tr: np.ndarray, X_ev: np.ndarray, Y_ev: np.ndarray, reg: float = GCCA_REG):
    """Exact 2-view whitened GCCA (`reg = 0.05`, bit-for-bit same formulation as `_fit_whitened_gcca_with_eigs`
    in `pca_k1024_agreement_spectrum_report.json`), fitted STRICTLY on training passages (X_tr, Y_tr) and
    applied frozen to held-out passages (X_ev, Y_ev).

    Returns per-rank held-out and train agreement arrays of length `d = min(dx, dy)`:
      - `ev_pair_corr`: signed Pearson r(U_ev[:, j], V_ev[:, j]) on held-out passages
      - `ev_mean_r2`:   0.5 * (corr(G_ev, U_ev)^2 + corr(G_ev, V_ev)^2) on held-out passages (with sign-consistent
                        projection, matching 2-view `_per_direction_teacher_agreement`; note that when U, V have equal
                        variance and correlation r, 0.5*(R2(U+V, U) + R2(U+V, V)) = (1 + r) / 2)
      - `ev_r2_pos`:    max(0, ev_pair_corr)^2 (clean held-out squared correlation above zero)
      - `tr_mean_r2`:   exact in-sample 2-view `_per_direction_teacher_agreement` mean_r2 on training passages
      - `tr_pair_corr`: exact in-sample 2-view pairwise Pearson correlation on training passages
    """
    X_tr = np.asarray(X_tr, dtype=np.float64)
    Y_tr = np.asarray(Y_tr, dtype=np.float64)
    X_ev = np.asarray(X_ev, dtype=np.float64)
    Y_ev = np.asarray(Y_ev, dtype=np.float64)
    dx, dy = X_tr.shape[1], Y_tr.shape[1]
    d_out = min(dx, dy)
    n_tr = float(len(X_tr))

    mu_x = X_tr.mean(axis=0, keepdims=True)
    mu_y = Y_tr.mean(axis=0, keepdims=True)
    Xc_tr, Yc_tr = X_tr - mu_x, Y_tr - mu_y

    evx, eux = np.linalg.eigh((Xc_tr.T @ Xc_tr) / n_tr)
    inv_sx = eux @ np.diag(1.0 / np.sqrt(np.maximum(evx, 1e-8) + reg * float(np.mean(evx)))) @ eux.T
    evy, euy = np.linalg.eigh((Yc_tr.T @ Yc_tr) / n_tr)
    inv_sy = euy @ np.diag(1.0 / np.sqrt(np.maximum(evy, 1e-8) + reg * float(np.mean(evy)))) @ euy.T

    A_tr = Xc_tr @ inv_sx
    B_tr = Yc_tr @ inv_sy
    H_tr = np.concatenate([A_tr, B_tr], axis=1)  # (N_tr, dx + dy)
    vals, vecs = np.linalg.eigh(H_tr.T @ H_tr)
    idx = np.argsort(vals)[::-1][:d_out]
    Vt = vecs[:, idx]  # (dx + dy, d_out)
    Vx = Vt[:dx, :]
    Vy = Vt[dx:, :]

    # Train projections & exact in-sample 2-view GCCA agreement
    U_tr = A_tr @ Vx
    V_tr = B_tr @ Vy
    G_tr = U_tr + V_tr

    # Held-out projections using STRICTLY frozen train-fitted centering, whitening, and canonical vectors
    U_ev = (X_ev - mu_x) @ (inv_sx @ Vx)
    V_ev = (Y_ev - mu_y) @ (inv_sy @ Vy)
    G_ev = U_ev + V_ev

    def _col_corr(P: np.ndarray, Q: np.ndarray) -> np.ndarray:
        Pc = P - P.mean(axis=0, keepdims=True)
        Qc = Q - Q.mean(axis=0, keepdims=True)
        pn = np.maximum(1e-12, np.linalg.norm(Pc, axis=0))
        qn = np.maximum(1e-12, np.linalg.norm(Qc, axis=0))
        return np.clip(np.sum(Pc * Qc, axis=0) / (pn * qn), -1.0, 1.0)

    def _mean_r2_2view(G: np.ndarray, U: np.ndarray, V: np.ndarray):
        # Exact 2-view mean R^2 of canonical direction G[:, j] predicted by each view's canonical projection:
        # signed-aware: if r(G, U) < 0, linear predictability with fixed train sign is 0, else r^2.
        # Note also we compute exact OLS-subspace R^2 on training passages (`tr_subspace_mean_r2`) matching
        # `_per_direction_teacher_agreement` directly!
        ru = _col_corr(G, U)
        rv = _col_corr(G, V)
        # Signed-consistent R^2 along the train-oriented canonical direction:
        r2_u = np.where(ru > 0.0, ru * ru, 0.0)
        r2_v = np.where(rv > 0.0, rv * rv, 0.0)
        return 0.5 * (r2_u + r2_v), _col_corr(U, V)

    ev_mean_r2, ev_pair_corr = _mean_r2_2view(G_ev, U_ev, V_ev)
    tr_mean_r2, tr_pair_corr = _mean_r2_2view(G_tr, U_tr, V_tr)
    ev_r2_pos = np.where(ev_pair_corr > 0.0, ev_pair_corr * ev_pair_corr, 0.0)

    # Also compute exact in-sample subspace mean_r2 via thin QR (literal `_per_direction_teacher_agreement` formula)
    Qx, _ = np.linalg.qr(Xc_tr, mode="reduced")
    Qy, _ = np.linalg.qr(Yc_tr, mode="reduced")
    Gc = G_tr - G_tr.mean(axis=0, keepdims=True)
    Gu = Gc / np.maximum(1e-12, np.linalg.norm(Gc, axis=0, keepdims=True))
    Cx = Qx.T @ Gu
    Cy = Qy.T @ Gu
    tr_subspace_mean_r2 = np.clip(0.5 * (np.sum(Cx * Cx, axis=0) + np.sum(Cy * Cy, axis=0)), 0.0, 1.0)

    return {
        "ev_pair_corr": ev_pair_corr,
        "ev_mean_r2": ev_mean_r2,
        "ev_r2_pos": ev_r2_pos,
        "tr_mean_r2": tr_mean_r2,
        "tr_pair_corr": tr_pair_corr,
        "tr_subspace_mean_r2": tr_subspace_mean_r2,
    }


def _summarize_spectrum(intact: dict, null_runs: list, metric_key: str) -> dict:
    """Summarize intact curve against all-shuffled null runs (single-seed & multi-seed max)."""
    curve = intact[metric_key]
    null_mat = np.stack([nr[metric_key] for nr in null_runs], axis=0)  # (S, 1024)
    null_seed0 = null_mat[0]
    null_mean = null_mat.mean(axis=0)
    null_max_seed0 = float(np.max(null_seed0))
    null_max_all_seeds = float(np.max(null_mat))
    null_rank_max_over_seeds = np.max(null_mat, axis=0)

    n_clear_null_max_seed0 = int(np.sum(curve > null_max_seed0))
    n_clear_null_max_all = int(np.sum(curve > null_max_all_seeds))
    n_clear_rank_matched_mean = int(np.sum(curve > null_mean))

    # First 1-indexed rank where intact curve drops to/within 0.02 of the all-shuffled null
    idx_w02_max_s0 = np.flatnonzero(curve <= (null_max_seed0 + 0.02))
    rank_w02_max_s0 = int(idx_w02_max_s0[0] + 1) if len(idx_w02_max_s0) > 0 else None
    idx_w02_max_all = np.flatnonzero(curve <= (null_max_all_seeds + 0.02))
    rank_w02_max_all = int(idx_w02_max_all[0] + 1) if len(idx_w02_max_all) > 0 else None
    idx_w02_rank = np.flatnonzero(curve <= (null_mean + 0.02))
    rank_w02_rank = int(idx_w02_rank[0] + 1) if len(idx_w02_rank) > 0 else None

    # Contiguous prefix length clearing null_max_all_seeds (first rank <= null_max_all_seeds minus 1)
    idx_below_max = np.flatnonzero(curve <= null_max_all_seeds)
    contiguous_clear_max_all = int(idx_below_max[0]) if len(idx_below_max) > 0 else len(curve)

    q_ranks = (0, 15, 31, 63, 127, 255, 383, 511, 767, 1023)
    return {
        "n_ranks": int(len(curve)),
        "all_shuffled_null_max_seed0": round(null_max_seed0, 5),
        "all_shuffled_null_max_5seeds": round(null_max_all_seeds, 5),
        "all_shuffled_null_mean_rank1": round(float(null_mean[0]), 5),
        "n_ranks_clearing_null_max_seed0": n_clear_null_max_seed0,
        "n_ranks_clearing_null_max_5seeds": n_clear_null_max_all,
        "contiguous_prefix_clearing_null_max_5seeds": contiguous_clear_max_all,
        "n_ranks_clearing_null_rank_matched_mean": n_clear_rank_matched_mean,
        "rank_within_0p02_of_null_max_seed0": rank_w02_max_s0,
        "rank_within_0p02_of_null_max_5seeds": rank_w02_max_all,
        "rank_within_0p02_of_null_rank_matched_mean": rank_w02_rank,
        "more_than_256_ranks_clear_null_max_5seeds": bool(n_clear_null_max_all > 256),
        "more_than_256_contiguous_clear_null_max_5seeds": bool(contiguous_clear_max_all > 256),
        "quantiles": {
            "ranks_1indexed": [r + 1 for r in q_ranks],
            "intact": [round(float(curve[r]), 5) for r in q_ranks],
            "null_mean_5seeds": [round(float(null_mean[r]), 5) for r in q_ranks],
            "null_max_5seeds_at_rank": [round(float(null_rank_max_over_seeds[r]), 5) for r in q_ranks],
        },
        "curve_1024_intact": [round(float(v), 4) for v in curve],
        "curve_1024_null_mean": [round(float(v), 4) for v in null_mean],
    }


def prep_student_states(donors_256_npz: Path, out_student_npz: Path, device_str: str = "cpu", batch_size: int = 8):
    """Extract base `Qwen/Qwen3-0.6B` FP32 full 1,024-dim states at blocks 6, 8, 14 on exact Test S sequences/pts.
    Runs cleanly on CPU (default, never displacing MLX/GPU) or any free GPU (`--device cuda`)."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    t0 = time.time()
    assert donors_256_npz.exists(), f"Missing Test S 256-dim bundle for exact token/point alignment: {donors_256_npz}"
    dt = dict(np.load(donors_256_npz, allow_pickle=True))
    meta = json.loads(str(dt["meta_json"]))

    dev = torch.device(device_str)
    print(f"[SPEC5A:PREP_STU] Device={dev} | Loading {MODEL_ID} in FP32...", flush=True)
    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.float32).to(dev)
    model.eval()

    def _extract_split(ids_flat, ids_off, pts_flat, pts_off, tag: str):
        n_pass = len(ids_off) - 1
        out_lists = {d: [] for d in DEPTHS}
        buf = {}
        hooks = []
        for d in DEPTHS:
            blk = DEPTH_TO_BLOCK[d]
            def _mk(dd):
                def _hk(_mod, _inp, out):
                    h = out[0] if isinstance(out, tuple) else out
                    buf[dd] = h.detach()
                return _hk
            hooks.append(model.model.layers[blk].register_forward_hook(_mk(d)))

        t_s = time.time()
        try:
            with torch.no_grad():
                for st in range(0, n_pass, batch_size):
                    ed = min(n_pass, st + batch_size)
                    seqs, pts_b = [], []
                    for i in range(st, ed):
                        seq = ids_flat[int(ids_off[i]) : int(ids_off[i + 1])].astype(np.int64)[:512]
                        pts = np.clip(pts_flat[int(pts_off[i]) : int(pts_off[i + 1])].astype(np.int64), 0, len(seq) - 1)
                        seqs.append(seq); pts_b.append(pts)
                    ml = max(len(s) for s in seqs)
                    inp = torch.full((len(seqs), ml), pad_id, dtype=torch.long, device=dev)
                    mask = torch.zeros((len(seqs), ml), dtype=torch.long, device=dev)
                    for bi, s in enumerate(seqs):
                        inp[bi, : len(s)] = torch.from_numpy(s).to(dev)
                        mask[bi, : len(s)] = 1
                    buf.clear()
                    _ = model(input_ids=inp, attention_mask=mask, use_cache=False)
                    for d in DEPTHS:
                        hb = buf[d].float().cpu().numpy()
                        for bi, pts in enumerate(pts_b):
                            out_lists[d].append(hb[bi, pts, :].astype(np.float32))
                    if ((ed % 400 == 0) or (ed == n_pass)):
                        print(f"  [STU {tag:18s}] {ed}/{n_pass} ({time.time()-t_s:.1f}s)", flush=True)
        finally:
            for hk in hooks:
                hk.remove()
        return {d: np.concatenate(out_lists[d], axis=0) for d in DEPTHS}

    pack = {"meta_json": np.array(json.dumps(meta))}
    for ds_label, ds_info in meta["datasets"].items():
        pfx = ds_info["prefix"]
        h_tr = _extract_split(dt[f"{pfx}_tr_ids_flat"], dt[f"{pfx}_tr_ids_off"], dt[f"{pfx}_tr_pts_flat"], dt[f"{pfx}_tr_pts_off"], f"{pfx}_tr")
        h_ev = _extract_split(dt[f"{pfx}_ev_ids_flat"], dt[f"{pfx}_ev_ids_off"], dt[f"{pfx}_ev_pts_flat"], dt[f"{pfx}_ev_pts_off"], f"{pfx}_ev")
        for d in DEPTHS:
            pack[f"{pfx}_d{d}_stu_tr"] = h_tr[d].astype(np.float16)
            pack[f"{pfx}_d{d}_stu_ev"] = h_ev[d].astype(np.float16)
    out_student_npz.parent.mkdir(parents=True, exist_ok=True)
    tmp_p = out_student_npz.with_suffix(".tmp.npz")
    np.savez(tmp_p, **pack)
    tmp_p.replace(out_student_npz)
    print(f"[SPEC5A:PREP_STU DONE] Saved {out_student_npz} ({out_student_npz.stat().st_size / 1e6:.2f} MB) in {time.time()-t0:.1f}s", flush=True)


def run_spec5a_analysis(student_npz: Path, out_json: Path, save_wide_donors_npz: Path = None):
    """CPU-only Spec 5a analysis (+ optional Spec 5b wide-donor k=512/1024 bundle build in the same pass)."""
    t0 = time.time()
    for p in (str(SCRIPT_DIR), str(RIG_DIR), str(E258_DIR), str(E264_DIR)):
        if p not in sys.path:
            sys.path.insert(0, p)

    import extract_and_align_code_lattice as cl
    import extract_world_myth_5fam_mlx as e264
    from transformers import AutoTokenizer

    assert student_npz.exists(), f"Missing cached student states NPZ: {student_npz} (run --phase prep-student first!)"
    stu_d = dict(np.load(student_npz, allow_pickle=True))
    qtok = AutoTokenizer.from_pretrained(MODEL_ID)
    q_enc = lambda s: qtok.encode(s, add_special_tokens=False)

    d22_cache = E266_DIR / "cache_test_s_d22"
    datasets = [
        (
            "wm", "world_myth_eval_380",
            e264.stratify_balanced([json.loads(l) for l in open(E264_DIR / "data" / "world_myth_train.jsonl") if l.strip()], per_work=100),
            [json.loads(l) for l in open(E264_DIR / "data" / "world_myth_eval.jsonl") if l.strip()],
            E264_DIR / "cache", "raw_world_myth",
        ),
        (
            "lg", "formal_logic_eval_295",
            [json.loads(l) for l in open(E266_DIR / "data" / "logic_train.jsonl") if l.strip()],
            [json.loads(l) for l in open(E266_DIR / "data" / "logic_eval.jsonl") if l.strip()],
            E266_DIR / "cache", "raw_logic_jung",
        ),
    ]

    wide_pack = {}
    wide_meta = {"datasets": {}}
    results = {}

    for pfx, ds_label, tr_rows, ev_rows, raw_dir, raw_pfx in datasets:
        raw_30_50 = {k: np.load(raw_dir / f"{raw_pfx}_{k}.npz", allow_pickle=True) for k in ALL_7}
        raw_d22 = {k: np.load(d22_cache / f"raw_{pfx}_d22_{k}.npz", allow_pickle=True) for k in TEACHERS_5}

        def _build_keep(rows, spfx):
            keep, ids_l, pts_l, ids_o, pts_o, grps = [], [], [], [0], [0], []
            for i, r in enumerate(rows):
                ns = len(r["segs"])
                ok_30_50 = all(bool(raw_30_50[k][f"{spfx}_ok"][i]) and int(raw_30_50[k][f"{spfx}_cnt"][i]) == ns for k in ALL_7)
                ok_22 = all(bool(raw_d22[k][f"{spfx}_ok"][i]) and int(raw_d22[k][f"{spfx}_cnt"][i]) == ns for k in TEACHERS_5)
                q_ids, q_pts = cl.boundary_token_indices(q_enc, r["segs"], allow_merge_tie=True)
                ok = ok_30_50 and ok_22 and (4 <= len(q_ids) <= 512) and (len(q_pts) == ns)
                keep.append(ok)
                if ok:
                    ids_l.extend(q_ids); pts_l.extend(q_pts)
                    ids_o.append(len(ids_l)); pts_o.append(len(pts_l))
                    grps.extend([r["id"]] * ns)
            return (
                np.array(keep, dtype=bool),
                np.array(ids_l, dtype=np.int32), np.array(ids_o, dtype=np.int64),
                np.array(pts_l, dtype=np.int32), np.array(pts_o, dtype=np.int64),
                np.array(grps),
            )

        tr_k, tr_if, tr_io, tr_pf, tr_po, _ = _build_keep(tr_rows, "tr")
        ev_k, ev_if, ev_io, ev_pf, ev_po, ev_g = _build_keep(ev_rows, "ev")

        if save_wide_donors_npz is not None:
            wide_pack[f"{pfx}_tr_ids_flat"] = tr_if; wide_pack[f"{pfx}_tr_ids_off"] = tr_io
            wide_pack[f"{pfx}_tr_pts_flat"] = tr_pf; wide_pack[f"{pfx}_tr_pts_off"] = tr_po
            wide_pack[f"{pfx}_ev_ids_flat"] = ev_if; wide_pack[f"{pfx}_ev_ids_off"] = ev_io
            wide_pack[f"{pfx}_ev_pts_flat"] = ev_pf; wide_pack[f"{pfx}_ev_pts_off"] = ev_po
            wide_pack[f"{pfx}_ev_pt_groups"] = ev_g
            wide_meta["datasets"][ds_label] = {
                "prefix": pfx,
                "n_train_passages": int(tr_k.sum()),
                "n_train_pts": int(len(tr_pf)),
                "n_eval_passages": int(ev_k.sum()),
                "n_eval_pts": int(len(ev_pf)),
                "projections_fitted_on": "train_only_zero_held_out_fitting",
            }

        ds_node = {
            "n_train_passages": int(tr_k.sum()),
            "n_train_pts": int(len(tr_pf)),
            "n_eval_passages": int(ev_k.sum()),
            "n_eval_pts": int(len(ev_pf)),
            "by_depth": {},
        }

        for dep in DEPTHS:
            t_d = time.time()
            blk = DEPTH_TO_BLOCK[dep]
            H_stu_tr = stu_d[f"{pfx}_d{dep}_stu_tr"].astype(np.float64)
            H_stu_ev = stu_d[f"{pfx}_d{dep}_stu_ev"].astype(np.float64)
            assert len(H_stu_tr) == len(tr_pf) and len(H_stu_ev) == len(ev_pf), (
                f"Point count mismatch on {ds_label} d={dep}: stu=({len(H_stu_tr)},{len(H_stu_ev)}) vs keep=({len(tr_pf)},{len(ev_pf)})"
            )
            stu_vars = _student_var_explained_train(H_stu_tr)

            # Build train-only k=1024 (and k=512 if saving Spec 5b bundle!) 5-teacher views + GPA_5Fam + GCCA_5Fam
            Ztr_1024, Zev_1024, var_1024 = {}, {}, {}
            Ztr_512, Zev_512 = {}, {}
            for tn in TEACHERS_5:
                if dep == 22:
                    Xtr = cl._slice_keep(raw_d22[tn]["tr_pts"], raw_d22[tn]["tr_cnt"], raw_d22[tn]["tr_ok"], tr_k)
                    Xev = cl._slice_keep(raw_d22[tn]["ev_pts"], raw_d22[tn]["ev_cnt"], raw_d22[tn]["ev_ok"], ev_k)
                else:
                    Xtr = cl._slice_keep(raw_30_50[tn][f"tr_pts_{dep}"], raw_30_50[tn]["tr_cnt"], raw_30_50[tn]["tr_ok"], tr_k)
                    Xev = cl._slice_keep(raw_30_50[tn][f"ev_pts_{dep}"], raw_30_50[tn]["ev_cnt"], raw_30_50[tn]["ev_ok"], ev_k)
                zt1024, ze1024, vk1024 = _pca_top_k_train_only(Xtr, Xev, k=K_SPEC5A)
                Ztr_1024[tn], Zev_1024[tn], var_1024[tn] = zt1024, ze1024, round(vk1024, 6)
                if save_wide_donors_npz is not None:
                    zt512, ze512, _ = _pca_top_k_train_only(Xtr, Xev, k=512)
                    Ztr_512[tn], Zev_512[tn] = zt512, ze512
                    wide_pack[f"{pfx}_k512_d{dep}_{tn}_tr"] = zt512.astype(np.float16)
                    wide_pack[f"{pfx}_k512_d{dep}_{tn}_ev"] = ze512.astype(np.float16)
                    wide_pack[f"{pfx}_k1024_d{dep}_{tn}_tr"] = zt1024.astype(np.float16)
                    wide_pack[f"{pfx}_k1024_d{dep}_{tn}_ev"] = ze1024.astype(np.float16)

            gpa_1024_tr, gpa_1024_ev = cl.gpa_consensus([Ztr_1024[t] for t in TEACHERS_5], [Zev_1024[t] for t in TEACHERS_5], n_iters=10)
            gcca_1024_tr, gcca_1024_ev = e264.fit_whitened_gcca([Ztr_1024[t] for t in TEACHERS_5], [Zev_1024[t] for t in TEACHERS_5], d_out=K_SPEC5A)

            if save_wide_donors_npz is not None:
                gpa_512_tr, gpa_512_ev = cl.gpa_consensus([Ztr_512[t] for t in TEACHERS_5], [Zev_512[t] for t in TEACHERS_5], n_iters=10)
                wide_pack[f"{pfx}_k512_d{dep}_GPA_5Fam_tr"] = gpa_512_tr.astype(np.float16)
                wide_pack[f"{pfx}_k512_d{dep}_GPA_5Fam_ev"] = gpa_512_ev.astype(np.float16)
                wide_pack[f"{pfx}_k1024_d{dep}_GPA_5Fam_tr"] = gpa_1024_tr.astype(np.float16)
                wide_pack[f"{pfx}_k1024_d{dep}_GPA_5Fam_ev"] = gpa_1024_ev.astype(np.float16)

            # Run Spec 5a student-to-consensus agreement spectrum (fit on train, score on held-out) for BOTH GPA_5Fam & GCCA_5Fam!
            by_consensus = {}
            for cname, C_tr, C_ev in (("GPA_5Fam_k1024", gpa_1024_tr, gpa_1024_ev), ("GCCA_5Fam_k1024", gcca_1024_tr, gcca_1024_ev)):
                intact = _fit_2view_whitened_gcca_and_project(H_stu_tr, C_tr, H_stu_ev, C_ev, reg=GCCA_REG)
                null_runs = []
                for si in range(N_NULL_SEEDS):
                    rng = np.random.default_rng(551000 + dep * 100 + (0 if cname.startswith("GPA") else 50) + si)
                    p_tr = rng.permutation(len(H_stu_tr))
                    p_ev = rng.permutation(len(H_stu_ev))
                    null_runs.append(_fit_2view_whitened_gcca_and_project(H_stu_tr[p_tr], C_tr, H_stu_ev[p_ev], C_ev, reg=GCCA_REG))

                ev_r_summ = _summarize_spectrum(intact, null_runs, "ev_pair_corr")
                ev_r2_summ = _summarize_spectrum(intact, null_runs, "ev_mean_r2")
                tr_sub_summ = _summarize_spectrum(intact, null_runs, "tr_subspace_mean_r2")
                by_consensus[cname] = {
                    "heldout_pair_corr_primary": ev_r_summ,
                    "heldout_2view_mean_r2": ev_r2_summ,
                    "train_insample_subspace_mean_r2_diagnostic": tr_sub_summ,
                }
                print(
                    f"[5A {ds_label[:10]} d={dep:2d}% L{blk:2d} {cname:15s}] ({time.time()-t_d:.1f}s) "
                    f"stu_v256={100*stu_vars['student_top256_train_var_explained']:.1f}% | "
                    f"EV pair_corr r[1/256/512/1024]={ev_r_summ['quantiles']['intact'][0]:.3f}/{ev_r_summ['quantiles']['intact'][5]:.3f}/{ev_r_summ['quantiles']['intact'][7]:.3f}/{ev_r_summ['quantiles']['intact'][9]:.3f} "
                    f"null_max5={ev_r_summ['all_shuffled_null_max_5seeds']:.3f} "
                    f"clear={ev_r_summ['n_ranks_clearing_null_max_5seeds']}/1024 (contig={ev_r_summ['contiguous_prefix_clearing_null_max_5seeds']}) "
                    f"within0.02_max={ev_r_summ['rank_within_0p02_of_null_max_5seeds']} (rank={ev_r_summ['rank_within_0p02_of_null_rank_matched_mean']})",
                    flush=True,
                )

            ds_node["by_depth"][f"d{dep}_L{blk}"] = {
                "block_idx": blk,
                "depth_pct": dep,
                **stu_vars,
                "teacher_var_kept_k1024": var_1024,
                "by_consensus": by_consensus,
            }
            del Ztr_1024, Zev_1024, Ztr_512, Zev_512, gpa_1024_tr, gpa_1024_ev, gcca_1024_tr, gcca_1024_ev
            gc.collect()

        results[ds_label] = ds_node
        del raw_30_50, raw_d22
        gc.collect()

    if save_wide_donors_npz is not None:
        wide_pack["meta_json"] = np.array(json.dumps(wide_meta))
        save_wide_donors_npz.parent.mkdir(parents=True, exist_ok=True)
        cl._atomic_savez(save_wide_donors_npz, **wide_pack)
        print(f"[SPEC5B:DONORS SAVED] {save_wide_donors_npz} ({save_wide_donors_npz.stat().st_size / 1e6:.2f} MB)", flush=True)

    # Compact pre-stated question summary
    pre_summary = {}
    any_gt_256 = False
    for ds_label, dn in results.items():
        pre_summary[ds_label] = {}
        for dk, dv in dn["by_depth"].items():
            g_ev = dv["by_consensus"]["GPA_5Fam_k1024"]["heldout_pair_corr_primary"]
            c_ev = dv["by_consensus"]["GCCA_5Fam_k1024"]["heldout_pair_corr_primary"]
            if g_ev["more_than_256_ranks_clear_null_max_5seeds"] or c_ev["more_than_256_ranks_clear_null_max_5seeds"]:
                any_gt_256 = True
            pre_summary[ds_label][dk] = {
                "student_top256_train_var_explained": dv["student_top256_train_var_explained"],
                "GPA_5Fam_ev_clear_null_max5": g_ev["n_ranks_clearing_null_max_5seeds"],
                "GPA_5Fam_ev_within0p02_null_max5": g_ev["rank_within_0p02_of_null_max_5seeds"],
                "GPA_5Fam_ev_null_max5": g_ev["all_shuffled_null_max_5seeds"],
                "GCCA_5Fam_ev_clear_null_max5": c_ev["n_ranks_clearing_null_max_5seeds"],
                "GCCA_5Fam_ev_within0p02_null_max5": c_ev["rank_within_0p02_of_null_max_5seeds"],
                "GCCA_5Fam_ev_null_max5": c_ev["all_shuffled_null_max_5seeds"],
            }

    report = {
        "status": "EXPLORATORY_UNREGISTERED",
        "exploratory_only": True,
        "written_after_early_test_s_block6_logs_seen": True,
        "test": "SPEC5A_STUDENT_TO_CONSENSUS_AGREEMENT_SPECTRUM_K1024",
        "model_id": MODEL_ID,
        "k_dim": K_SPEC5A,
        "gcca_reg": GCCA_REG,
        "n_null_seeds": N_NULL_SEEDS,
        "protocol": "fit_strictly_on_training_passages__score_strictly_on_held_out_passages",
        "pre_stated_question": "How many directions does the student share with the teachers, and is it more than 256?",
        "pre_stated_answer_more_than_256_any_cell": any_gt_256,
        "pre_stated_summary": pre_summary,
        "results_by_dataset": results,
        "elapsed_sec": round(time.time() - t0, 1),
    }

    out_json.parent.mkdir(parents=True, exist_ok=True)
    txt = json.dumps(report, indent=2)
    if len(txt.encode("utf-8")) > 1_800_000:
        txt = json.dumps(report, separators=(",", ":"))
    out_json.write_text(txt)
    print(f"\n[SPEC5A DONE] more_than_256_any={any_gt_256} | saved -> {out_json} ({out_json.stat().st_size / 1e6:.2f} MB) in {time.time()-t0:.1f}s", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=("prep-student", "analyze"), required=True)
    ap.add_argument("--donors-256-npz", type=Path, default=E266_DIR / "cache_test_s_d22" / "test_s_frozen_donors_22_30_50.npz")
    ap.add_argument("--student-npz", type=Path, default=E266_DIR / "cache_test_s_d22" / "spec5_student_states_6_8_14.npz")
    ap.add_argument("--save-wide-donors-npz", type=Path, default=None)
    ap.add_argument("--out-json", type=Path, default=JPL_V4 / "exploratory_spec5a_student_agreement_k1024_report.json")
    ap.add_argument("--device", type=str, default="cpu")
    ap.add_argument("--batch-size", type=int, default=8)
    args = ap.parse_args()

    if args.phase == "prep-student":
        prep_student_states(args.donors_256_npz, args.student_npz, device_str=args.device, batch_size=args.batch_size)
    else:
        run_spec5a_analysis(args.student_npz, args.out_json, save_wide_donors_npz=args.save_wide_donors_npz)


if __name__ == "__main__":
    main()
