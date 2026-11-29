"""Exploratory Test S (Swap Ceiling, Modelled on Cheng et al. Plato's Key): Can the Base Student Read Rotated Teacher States?

STATUS: EXPLORATORY_UNREGISTERED. Committed prior to execution.
Evaluation ONLY: base `Qwen/Qwen3-0.6B`, NO adapters, exact FP32. Uses ZERO Stage 1 outputs (may run now on RTX 3080 Ti).

Protocol:
  - Datasets (held-out scoring ONLY; ALL projections and maps fitted strictly on training passages ONLY):
      1. `world_myth_eval_380`: 2,483 World Myth train passages (18,317 read pts) -> 380 held-out Odyssey + Phantastes
         passages (2,750 read pts).
      2. `formal_logic_eval_295`: 813 Formal Logic train passages -> 295 held-out Carroll + Spinoza passages (1,983 read pts).
      NEVER fit PCA, GPA, GCCA, Procrustes, or Ridge on held-out text.
  - Donors (7 per dataset x depth):
      Each of the 5 teachers separately (`gemma4_31b`, `qwen38_27b`, `inkling2_mini`, `llama31_8b`, `mistral7b`),
      plus `GPA_5Fam` and `GCCA_5Fam` (all 256-dim, fitted strictly on training passages only).
  - Student layers:
      Blocks 6, 8, and 14 of `Qwen/Qwen3-0.6B` (22%, 30%, 50% depth).
  - Closed-form maps (fitted strictly on training passages ONLY):
      - Primary: Orthogonal Procrustes + one global Frobenius scale (donor 256-dim -> student top-256 PCA subspace at block b).
      - Secondary: Primal Ridge regression (3-fold group-aware inner CV on training passages only).
  - Subspace-preserving patch at EVERY read position of a held-out passage (residual outside top-256 kept intact):
      Let u = (h - mu_S) V_S, h_perp = (h - mu_S) - u V_S^T.
      h_patch(alpha) = mu_S + ((1 - alpha) * u + alpha * u_donor) V_S^T + h_perp, for alpha in {0.25, 0.5, 1.0}.
      Run remaining blocks b+1..27 -> RMSNorm -> lm_head in exact FP32.
  - Controls:
      (a) `no_patch`: unmodified base student.
      (b) `self_swap_parity`: project student's own h onto V_S and put back `mu_S + u V_S^T + h_perp` (asserted to match
          `no_patch` to FP32 float precision).
      (c) `shuffled_donor`: mapped donor state drawn from a DIFFERENT held-out passage (exact cross-passage derangement).
      (d) `mean_state`: replace subspace component with training mean u = 0 at alpha in {0.25, 0.5, 1.0}.
  - Metrics:
      `cv2` (2-fold item-parity scalar temperature scaling) and `raw` (T=1) NLL over ALL tokens strictly after the first
      read position (`t >= pts[0]`, predicting `ids[t+1]`), reporting `patched - no_patch` and `true_donor - shuffled_donor`
      with 10,000-draw paired group-bootstrap 95% CIs, PLUS breakdown by signed distance to nearest read position using exact
      Test A1 bins (`d=0`, `d=+1`, `-4..-1`, `+2..+4`, `5<=|d|<=8`, `|d|>8`).

Locked Rule:
  - A donor's state is usable at block b iff `true_donor - no_patch < 0` AND `true_donor - shuffled_donor < 0`
    (10k paired group-bootstrap 95% CI excluding 0, evaluated on primary `cv2` NLL; `raw` reported alongside) at some alpha.
  - Ceiling = largest such usable gain for `GPA_5Fam` (and `GCCA_5Fam`) and for the best single teacher.
  - If NO donor is usable at ANY block (6, 8, 14), report that the student cannot read rotated teacher states at clause ends,
    and treat that as a bound on Tests A, B, E, and F alongside Test C. Report all nulls in full.

Two clean CLI phases:
  - `--phase prep-donors` (Mac M5 Max MLX + CPU): extracts depth 22% across the 5 teachers on world_myth & formal_logic
    (train + eval), combines with cached 30% & 50% raw NPZs, fits train-only 256-dim PCA, GPA_5Fam, and GCCA_5Fam,
    and writes compact frozen donor bundle `test_s_frozen_donors_22_30_50.npz` (syncable to CUDA host).
  - `--phase eval` (CUDA FP32 on RTX 3080 Ti or RTX 4090): runs base Qwen3-0.6B student PCA/Procrustes/Ridge fitting on
    training passages only, verifies self-swap parity to float precision, runs all patches/controls/alphas/A1-bins, and
    writes `exploratory_test_s_swap_ceiling_report.json`.
"""
import argparse
import gc
import json
import math
import os
from pathlib import Path
import sys
import time

import numpy as np

_PARENTS = Path(__file__).resolve().parents
REPO_ROOT = _PARENTS[5] if len(_PARENTS) > 5 else _PARENTS[-1]
SYS_ROOT = Path(os.environ.get("SYSTEMONE_ROOT", str(REPO_ROOT.parent)))
SCRIPT_DIR = Path(__file__).resolve().parent

MODEL_ID = "Qwen/Qwen3-0.6B"
DEPTHS = (22, 30, 50)
DEPTH_TO_BLOCK = {22: 6, 30: 8, 50: 14}
TEACHERS_5 = ("gemma4_31b", "qwen38_27b", "inkling2_mini", "llama31_8b", "mistral7b")
DONOR_NAMES = TEACHERS_5 + ("GPA_5Fam", "GCCA_5Fam")
SHARED_ONLY_MS = (16, 64)
ALPHAS = (0.25, 0.5, 1.0)
RIDGE_ALPHAS = (0.1, 1.0, 10.0, 100.0, 1000.0, 10000.0, 100000.0)
T_GRID = [round(0.80 + 0.02 * i, 2) for i in range(31)]  # 0.80 .. 1.40
T1_IDX = T_GRID.index(1.0)
A1_BINS = (
    ("d_0", lambda d: d == 0),
    ("d_plus1", lambda d: d == 1),
    ("d_minus4_to_minus1", lambda d: -4 <= d <= -1),
    ("d_plus2_to_plus4", lambda d: 2 <= d <= 4),
    ("d_abs_5_to_8", lambda d: 5 <= abs(d) <= 8),
    ("d_abs_gt_8", lambda d: abs(d) > 8),
)


def _extract_depth22_mlx_for_rows(key: str, tr_rows: list, ev_rows: list, out_npz: Path, e264, cl):
    """Extract exact depth-22% logical visit hidden states on (tr_rows, ev_rows) for one MLX teacher."""
    if out_npz.exists():
        d = np.load(out_npz)
        if int(d["n_tr"]) == len(tr_rows) and int(d["n_ev"]) == len(ev_rows):
            print(f"[TEST_S:D22] Verified cache {out_npz.name} (tr={d['tr_pts'].shape}, ev={d['ev_pts'].shape}), skipping.", flush=True)
            return dict(d)

    import mlx.core as mx
    from mlx_lm import load as mlx_load

    mx.set_cache_limit(2 << 30)
    model_path = e264.MODEL_SPECS[key]
    t0 = time.time()
    print(f"[TEST_S:D22] Loading {key} ({model_path})...", flush=True)
    model, tok = mlx_load(model_path)
    layers, n_visits = e264.find_layers_and_visits(model)
    tgt_visit = max(1, min(n_visits - 2, int(round(0.22 * (n_visits - 1)))))
    print(f"[TEST_S:D22] {key}: physical_L={len(layers)}, visits={n_visits}, visit_22pct={tgt_visit}", flush=True)

    enc = lambda s: cl._text_ids_mlx(tok, s)
    visit_ctr = [0]
    rec_buf = {}
    layer_ids = {id(blk) for blk in layers}
    patched_cls = {}
    for blk in layers:
        cls = type(blk)
        if cls not in patched_cls:
            orig_fn = cls.__call__
            patched_cls[cls] = orig_fn

            def make_hook(orig):
                def hooked(self, *a, **kw):
                    out = orig(self, *a, **kw)
                    if id(self) in layer_ids:
                        vi = visit_ctr[0]
                        visit_ctr[0] = vi + 1
                        if vi == tgt_visit:
                            h = out[0] if isinstance(out, tuple) else out
                            rec_buf[22] = h[0]
                    return out
                return hooked

            cls.__call__ = make_hook(orig_fn)

    def _run(rows, tag):
        pts_list, cnts, oks = [], [], []
        for idx, r in enumerate(rows):
            ids, pts = cl.boundary_token_indices(enc, r["segs"], allow_merge_tie=True)
            good = (4 <= len(ids) <= 512 and len(pts) == len(r["segs"]))
            if not good:
                cnts.append(0); oks.append(False)
                continue
            visit_ctr[0] = 0
            rec_buf.clear()
            _ = model(mx.array([ids], dtype=mx.int32))
            v = rec_buf[22].astype(mx.float32)[mx.array(pts, dtype=mx.int32)]
            mx.eval(v)
            pts_list.append(np.asarray(v, dtype=np.float16))
            cnts.append(len(pts)); oks.append(True)
            if (idx + 1) % 500 == 0 or (idx + 1) == len(rows):
                print(f"  [{key:14s} {tag}] {idx+1}/{len(rows)} ok={sum(oks)} ({time.time()-t0:.1f}s)", flush=True)
        return np.concatenate(pts_list, axis=0), np.array(cnts, dtype=np.int32), np.array(oks, dtype=bool)

    try:
        tr_pts, tr_cnt, tr_ok = _run(tr_rows, "tr")
        ev_pts, ev_cnt, ev_ok = _run(ev_rows, "ev")
    finally:
        for cls, orig_fn in patched_cls.items():
            cls.__call__ = orig_fn
        del model, tok
        gc.collect()
        mx.clear_cache()

    out_npz.parent.mkdir(parents=True, exist_ok=True)
    save_d = dict(
        tr_pts=tr_pts, tr_cnt=tr_cnt, tr_ok=tr_ok,
        ev_pts=ev_pts, ev_cnt=ev_cnt, ev_ok=ev_ok,
        n_tr=np.int32(len(tr_rows)), n_ev=np.int32(len(ev_rows)),
        tgt_visit=np.int32(tgt_visit), n_visits=np.int32(n_visits),
    )
    cl._atomic_savez(out_npz, **save_d)
    print(f"[TEST_S:D22] SAVED {out_npz.name} in {time.time()-t0:.1f}s", flush=True)
    return save_d


def prep_frozen_donors(out_npz: Path):
    """Mac M5 Max phase: extract 22% + reuse cached 30%/50% for world_myth & formal_logic, fit train-only 256-dim PCA/GPA/GCCA."""
    e258_dir = SYS_ROOT / "exp258_code_lattice"
    e264_dir = SYS_ROOT / "exp264_world_myth_jung"
    e266_dir = SYS_ROOT / "exp266_formal_logic"
    for p in (str(SCRIPT_DIR), str(SCRIPT_DIR.parent), str(e258_dir), str(e264_dir)):
        if p not in sys.path:
            sys.path.insert(0, p)

    import extract_and_align_code_lattice as cl
    import extract_world_myth_5fam_mlx as e264
    from transformers import AutoTokenizer

    qtok = AutoTokenizer.from_pretrained(MODEL_ID)
    q_enc = lambda s: qtok.encode(s, add_special_tokens=False)

    d22_cache = e266_dir / "cache_test_s_d22"
    d22_cache.mkdir(parents=True, exist_ok=True)

    datasets = [
        (
            "wm", "world_myth_eval_380",
            e264.stratify_balanced([json.loads(l) for l in open(e264_dir / "data" / "world_myth_train.jsonl") if l.strip()], per_work=100),
            [json.loads(l) for l in open(e264_dir / "data" / "world_myth_eval.jsonl") if l.strip()],
            e264_dir / "cache", "raw_world_myth",
        ),
        (
            "lg", "formal_logic_eval_295",
            [json.loads(l) for l in open(e266_dir / "data" / "logic_train.jsonl") if l.strip()],
            [json.loads(l) for l in open(e266_dir / "data" / "logic_eval.jsonl") if l.strip()],
            e266_dir / "cache", "raw_logic_jung",
        ),
    ]

    # Step 1: Extract depth 22% across all 5 teachers (1 model loaded in RAM at a time, both datasets per model load?
    # Even simpler: extract wm and lg per teacher with caching so each teacher is saved atomically!)
    raw_d22 = {"wm": {}, "lg": {}}
    for k in TEACHERS_5:
        for pfx, _, tr_rows, ev_rows, _, _ in datasets:
            raw_d22[pfx][k] = _extract_depth22_mlx_for_rows(k, tr_rows, ev_rows, d22_cache / f"raw_{pfx}_d22_{k}.npz", e264, cl)

    # Step 2: Align and build train-only 256-dim PCA, GPA_5Fam, and GCCA_5Fam for depths 22, 30, 50%
    pack = {}
    meta = {"datasets": {}}
    all_7 = TEACHERS_5 + ("phi4_mini", "olmo3_7b")

    for pfx, ds_label, tr_rows, ev_rows, raw_dir, raw_pfx in datasets:
        raw_30_50 = {k: np.load(raw_dir / f"{raw_pfx}_{k}.npz", allow_pickle=True) for k in all_7}

        def _build_keep(rows, spfx):
            keep, ids_l, pts_l, ids_o, pts_o, grps = [], [], [], [0], [0], []
            for i, r in enumerate(rows):
                ns = len(r["segs"])
                ok_30_50 = all(bool(raw_30_50[k][f"{spfx}_ok"][i]) and int(raw_30_50[k][f"{spfx}_cnt"][i]) == ns for k in all_7)
                ok_22 = all(bool(raw_d22[pfx][k][f"{spfx}_ok"][i]) and int(raw_d22[pfx][k][f"{spfx}_cnt"][i]) == ns for k in TEACHERS_5)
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
        pack[f"{pfx}_tr_ids_flat"] = tr_if; pack[f"{pfx}_tr_ids_off"] = tr_io
        pack[f"{pfx}_tr_pts_flat"] = tr_pf; pack[f"{pfx}_tr_pts_off"] = tr_po
        pack[f"{pfx}_ev_ids_flat"] = ev_if; pack[f"{pfx}_ev_ids_off"] = ev_io
        pack[f"{pfx}_ev_pts_flat"] = ev_pf; pack[f"{pfx}_ev_pts_off"] = ev_po
        pack[f"{pfx}_ev_pt_groups"] = ev_g

        for dep in DEPTHS:
            Ztr, Zev = {}, {}
            for k in TEACHERS_5:
                if dep == 22:
                    Xtr = cl._slice_keep(raw_d22[pfx][k]["tr_pts"], raw_d22[pfx][k]["tr_cnt"], raw_d22[pfx][k]["tr_ok"], tr_k)
                    Xev = cl._slice_keep(raw_d22[pfx][k]["ev_pts"], raw_d22[pfx][k]["ev_cnt"], raw_d22[pfx][k]["ev_ok"], ev_k)
                else:
                    Xtr = cl._slice_keep(raw_30_50[k][f"tr_pts_{dep}"], raw_30_50[k]["tr_cnt"], raw_30_50[k]["tr_ok"], tr_k)
                    Xev = cl._slice_keep(raw_30_50[k][f"ev_pts_{dep}"], raw_30_50[k]["ev_cnt"], raw_30_50[k]["ev_ok"], ev_k)
                Ztr[k], Zev[k], v_exp = cl.pca_project(Xtr, Xev, d_out=256)
                # Store fp16 to keep transfer bundle compact (~65 MB total for both datasets x 3 depths x 7 donors!)
                pack[f"{pfx}_d{dep}_{k}_tr"] = Ztr[k].astype(np.float16)
                pack[f"{pfx}_d{dep}_{k}_ev"] = Zev[k].astype(np.float16)

            gpa_tr, gpa_ev = cl.gpa_consensus([Ztr[k] for k in TEACHERS_5], [Zev[k] for k in TEACHERS_5], n_iters=10)
            gcca_tr, gcca_ev = e264.fit_whitened_gcca([Ztr[k] for k in TEACHERS_5], [Zev[k] for k in TEACHERS_5], d_out=256)
            pack[f"{pfx}_d{dep}_GPA_5Fam_tr"] = gpa_tr.astype(np.float16)
            pack[f"{pfx}_d{dep}_GPA_5Fam_ev"] = gpa_ev.astype(np.float16)
            pack[f"{pfx}_d{dep}_GCCA_5Fam_tr"] = gcca_tr.astype(np.float16)
            pack[f"{pfx}_d{dep}_GCCA_5Fam_ev"] = gcca_ev.astype(np.float16)
            print(f"[PREP {ds_label:22s} d={dep:2d}%] tr={len(gpa_tr)} pts ({int(tr_k.sum())} pass) | ev={len(gpa_ev)} pts ({int(ev_k.sum())} pass)", flush=True)

        meta["datasets"][ds_label] = {
            "prefix": pfx,
            "n_train_passages": int(tr_k.sum()),
            "n_train_pts": int(len(tr_pf)),
            "n_eval_passages": int(ev_k.sum()),
            "n_eval_pts": int(len(ev_pf)),
            "projections_fitted_on": "train_only_zero_held_out_fitting",
        }

    pack["meta_json"] = np.array(json.dumps(meta))
    out_npz.parent.mkdir(parents=True, exist_ok=True)
    cl._atomic_savez(out_npz, **pack)
    print(f"[PREP DONE] Saved {out_npz} ({out_npz.stat().st_size / 1e6:.2f} MB)", flush=True)


def fit_procrustes_donor_to_student(Z_tr: np.ndarray, U_tr: np.ndarray, Z_ev: np.ndarray):
    """Primary map (Plato's Key / Cheng et al.): Orthogonal Procrustes + one global Frobenius scale,
    fitted STRICTLY on training passages only (Z_tr -> U_tr)."""
    Z_tr = np.asarray(Z_tr, dtype=np.float64)
    U_tr = np.asarray(U_tr, dtype=np.float64)
    Z_ev = np.asarray(Z_ev, dtype=np.float64)
    mz = Z_tr.mean(axis=0, keepdims=True)
    mu = U_tr.mean(axis=0, keepdims=True)
    Zc, Uc = Z_tr - mz, U_tr - mu
    A, _, Bt = np.linalg.svd(Zc.T @ Uc, full_matrices=False)
    R = A @ Bt
    rot_tr = Zc @ R
    s = float(np.linalg.norm(Uc, "fro") / max(1e-12, np.linalg.norm(rot_tr, "fro")))
    U_tr_hat = mu + s * rot_tr
    U_ev_hat = mu + s * ((Z_ev - mz) @ R)
    return U_tr_hat.astype(np.float32), U_ev_hat.astype(np.float32), {"scale": round(s, 6)}


def fit_ridge_donor_to_student(Z_tr: np.ndarray, U_tr: np.ndarray, Z_ev: np.ndarray, tr_pts_off: np.ndarray):
    """Secondary map: Primal Ridge with 3-fold passage-grouped inner CV strictly on training passages."""
    Z_tr = np.asarray(Z_tr, dtype=np.float64)
    U_tr = np.asarray(U_tr, dtype=np.float64)
    Z_ev = np.asarray(Z_ev, dtype=np.float64)
    n_pass = len(tr_pts_off) - 1
    folds = np.empty(len(Z_tr), dtype=np.int32)
    for pi in range(n_pass):
        folds[int(tr_pts_off[pi]) : int(tr_pts_off[pi + 1])] = pi % 3

    best_a, best_mse = RIDGE_ALPHAS[0], float("inf")
    I_d = np.eye(Z_tr.shape[1], dtype=np.float64)
    for a in RIDGE_ALPHAS:
        sse = 0.0
        for f in (0, 1, 2):
            tr_m, va_m = folds != f, folds == f
            mz = Z_tr[tr_m].mean(axis=0, keepdims=True)
            mu = U_tr[tr_m].mean(axis=0, keepdims=True)
            Zc = Z_tr[tr_m] - mz
            Uc = U_tr[tr_m] - mu
            W = np.linalg.solve(Zc.T @ Zc + a * I_d, Zc.T @ Uc)
            pred = mu + (Z_tr[va_m] - mz) @ W
            sse += float(np.sum((U_tr[va_m] - pred) ** 2))
        if sse < best_mse:
            best_mse = sse
            best_a = a

    mz = Z_tr.mean(axis=0, keepdims=True)
    mu = U_tr.mean(axis=0, keepdims=True)
    Zc, Uc = Z_tr - mz, U_tr - mu
    W = np.linalg.solve(Zc.T @ Zc + best_a * I_d, Zc.T @ Uc)
    U_tr_hat = mu + Zc @ W
    U_ev_hat = mu + (Z_ev - mz) @ W
    return U_tr_hat.astype(np.float32), U_ev_hat.astype(np.float32), {"alpha_cv3": best_a}


def fit_cca_student_loading_basis(U_tr: np.ndarray, Z_tr: np.ndarray, m_list=SHARED_ONLY_MS, reg: float = 1e-4):
    """Fit regularized CCA strictly on training passages between student top-256 subspace `U_tr` and donor 256-dim
    space `Z_tr`. Returns orthonormal bases `Q_m` (256, m) spanning the student's top-m canonical loading directions
    `P_m = Sigma_UU @ W_U[:, :m]` (activation-space signal directions, norm-preserving `||Q_m Q_m^T||_2 = 1`, leaving
    every orthogonal direction bit-for-bit untouched) plus top-64 training canonical correlations."""
    U = np.asarray(U_tr, dtype=np.float64)
    Z = np.asarray(Z_tr, dtype=np.float64)
    N = float(len(U))
    Uc = U - U.mean(axis=0, keepdims=True)
    Zc = Z - Z.mean(axis=0, keepdims=True)
    Suu = (Uc.T @ Uc) / N
    Szz = (Zc.T @ Zc) / N
    Suz = (Uc.T @ Zc) / N
    eps_u = reg * float(np.trace(Suu)) / float(Suu.shape[0])
    eps_z = reg * float(np.trace(Szz)) / float(Szz.shape[0])
    eu_v, eu_q = np.linalg.eigh(Suu + eps_u * np.eye(Suu.shape[0]))
    ez_v, ez_q = np.linalg.eigh(Szz + eps_z * np.eye(Szz.shape[0]))
    inv_su = eu_q @ np.diag(1.0 / np.sqrt(np.maximum(eu_v, 1e-12))) @ eu_q.T
    inv_sz = ez_q @ np.diag(1.0 / np.sqrt(np.maximum(ez_v, 1e-12))) @ ez_q.T
    K = inv_su @ Suz @ inv_sz
    A, svals, _ = np.linalg.svd(K, full_matrices=False)
    W_u = inv_su @ A                 # (256, 256) canonical weights
    P_u = (Suu @ W_u)                # (256, 256) student activation-space canonical loading directions
    Q_by_m = {}
    for m in m_list:
        Qm, _ = np.linalg.qr(P_u[:, :m], mode="reduced")  # (256, m) exact orthonormal basis
        Q_by_m[m] = Qm.astype(np.float32)
    top_corrs = [round(float(x), 5) for x in np.clip(svals[: max(m_list)], 0.0, 1.0)]
    return Q_by_m, top_corrs


def select_best_single_teacher_train_cv3(raw_z_tr: dict, U_tr: np.ndarray, tr_pts_off: np.ndarray, map_key: str):
    """Select the best single teacher STRICTLY ON TRAINING PASSAGES ONLY (zero held-out text access!)
    via 3-fold passage-grouped cross-validated donor -> student top-256 subspace R^2_frob under `map_key`."""
    n_pass = len(tr_pts_off) - 1
    folds = np.empty(len(U_tr), dtype=np.int32)
    for pi in range(n_pass):
        folds[int(tr_pts_off[pi]) : int(tr_pts_off[pi + 1])] = pi % 3
    U64 = np.asarray(U_tr, dtype=np.float64)
    sst = float(np.sum((U64 - U64.mean(axis=0, keepdims=True)) ** 2))
    I_d = np.eye(U64.shape[1], dtype=np.float64)

    cv_r2_by_t = {}
    for tn in TEACHERS_5:
        Z = np.asarray(raw_z_tr[tn], dtype=np.float64)
        pred_all = np.zeros_like(U64)
        for f in (0, 1, 2):
            tr_m, va_m = folds != f, folds == f
            mz = Z[tr_m].mean(axis=0, keepdims=True)
            mu = U64[tr_m].mean(axis=0, keepdims=True)
            Zc, Uc = Z[tr_m] - mz, U64[tr_m] - mu
            if map_key == "procrustes_primary":
                A, _, Bt = np.linalg.svd(Zc.T @ Uc, full_matrices=False)
                R = A @ Bt
                rot = Zc @ R
                s = float(np.linalg.norm(Uc, "fro") / max(1e-12, np.linalg.norm(rot, "fro")))
                pred_all[va_m] = mu + s * ((Z[va_m] - mz) @ R)
            else:
                # Inner alpha on fold (fixed mid-grid or quick 2-split? Use exact primal solve with best alpha on inner half)
                best_a, best_e = RIDGE_ALPHAS[0], float("inf")
                tr_idx = np.flatnonzero(tr_m)
                half = len(tr_idx) // 2
                i1, i2 = tr_idx[:half], tr_idx[half:]
                mz1, mu1 = Z[i1].mean(0, keepdims=True), U64[i1].mean(0, keepdims=True)
                Zc1, Uc1 = Z[i1] - mz1, U64[i1] - mu1
                ZtZ1, ZtU1 = Zc1.T @ Zc1, Zc1.T @ Uc1
                for a in RIDGE_ALPHAS:
                    W1 = np.linalg.solve(ZtZ1 + a * I_d, ZtU1)
                    e = float(np.sum((U64[i2] - (mu1 + (Z[i2] - mz1) @ W1)) ** 2))
                    if e < best_e:
                        best_e = e; best_a = a
                W = np.linalg.solve(Zc.T @ Zc + best_a * I_d, Zc.T @ Uc)
                pred_all[va_m] = mu + (Z[va_m] - mz) @ W
        sse = float(np.sum((U64 - pred_all) ** 2))
        cv_r2_by_t[tn] = round(1.0 - sse / max(1e-12, sst), 5)
    best_t = max(TEACHERS_5, key=lambda t: cv_r2_by_t[t])
    return best_t, cv_r2_by_t


def make_cross_passage_derangement(pts_off: np.ndarray, seed: int) -> np.ndarray:
    """Deterministic permutation `perm` of read points guaranteeing EVERY read point comes from a DIFFERENT passage."""
    n_pass = len(pts_off) - 1
    N = int(pts_off[-1])
    pass_id = np.empty(N, dtype=np.int32)
    for pi in range(n_pass):
        pass_id[int(pts_off[pi]) : int(pts_off[pi + 1])] = pi
    rng = np.random.default_rng(seed)
    # Derange passage order first (shift by random offset in 1..n_pass-1), then sample a random read point from that other passage!
    p_perm = rng.permutation(n_pass)
    # Ensure p_perm[i] != i for all i via single cyclic shift on a random permutation
    cy = np.roll(p_perm, 1)
    other_pass = np.empty(n_pass, dtype=np.int32)
    other_pass[p_perm] = cy
    perm = np.empty(N, dtype=np.int64)
    for pi in range(n_pass):
        a, b = int(pts_off[pi]), int(pts_off[pi + 1])
        op = int(other_pass[pi])
        oa, ob = int(pts_off[op]), int(pts_off[op + 1])
        # Pick read points from the other passage (wrap/sample if lengths differ)
        op_pts = np.arange(oa, ob, dtype=np.int64)
        for j, idx in enumerate(range(a, b)):
            perm[idx] = op_pts[(j + int(rng.integers(0, len(op_pts)))) % len(op_pts)]
    assert np.all(pass_id[perm] != pass_id), "Shuffled donor leaked same-passage state!"
    return perm


def compute_signed_distances_for_passage(seq_len: int, pts: np.ndarray):
    """For every scored target token predicting `ids[t+1]` with `t >= pts[0]`, compute signed distance
    `d = (t + 1) - nearest_pt` (exact Test A1 convention: d=0 is a read-position token, d=+1 is the first token after it)."""
    pts_arr = np.asarray(pts, dtype=np.int32)
    t_start = int(pts_arr[0])
    target_positions = np.arange(t_start + 1, seq_len, dtype=np.int32)  # predicting ids[pos] from lg[pos - 1]
    if len(target_positions) == 0:
        return np.array([], dtype=np.int32)
    diffs = target_positions[:, None] - pts_arr[None, :]  # (L_sc, n_pts)
    # Closest read position by |d|; tie-break preferring smaller signed distance (exact A1 convention)
    best_j = np.argmin(np.abs(diffs), axis=1)
    return diffs[np.arange(len(target_positions)), best_j]


def paired_group_boot_nll_diff(a_sums, b_sums, tok_counts, n_boot=10000, seed=2026):
    """Exact 10k paired group-bootstrap 95% CI for mean token NLL difference `(A - B)` across passage groups."""
    A = np.asarray(a_sums, dtype=np.float64)
    B = np.asarray(b_sums, dtype=np.float64)
    T = np.asarray(tok_counts, dtype=np.float64)
    valid = T > 0
    d = (A - B)[valid]
    Tv = T[valid]
    G = len(Tv)
    obs = float(d.sum() / max(1.0, Tv.sum()))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, G, size=(n_boot, G))
    boots = d[idx].sum(axis=1) / np.maximum(1.0, Tv[idx].sum(axis=1))
    lo, hi = np.percentile(boots, [2.5, 97.5])
    p = min(1.0, 2.0 * min(float(np.mean(boots <= 0.0)), float(np.mean(boots >= 0.0))))
    return {
        "n_groups": int(G),
        "n_tokens": int(Tv.sum()),
        "diff": round(obs, 6),
        "ci95": [round(float(lo), 6), round(float(hi), 6)],
        "boot_p": round(max(p, 1.0 / n_boot), 5),
        "excludes_zero": bool(lo > 0.0 or hi < 0.0),
        "sig_improves_lt_0": bool(hi < 0.0),
    }


def extract_student_states_fp32(model, ids_flat, ids_off, pts_flat, pts_off, pad_id, dev, batch_size=8):
    """Extract exact FP32 base student hidden states at blocks 6, 8, 14 for all read positions."""
    import torch

    model.eval()
    n_pass = len(ids_off) - 1
    out_by_d = {dep: [] for dep in DEPTHS}
    cap = {}
    hks = [
        model.model.layers[DEPTH_TO_BLOCK[dep]].register_forward_hook(
            lambda _m, _i, out, idx=DEPTH_TO_BLOCK[dep]: cap.__setitem__(idx, out[0] if isinstance(out, tuple) else out)
        )
        for dep in DEPTHS
    ]
    try:
        with torch.no_grad():
            for s0 in range(0, n_pass, batch_size):
                s1 = min(n_pass, s0 + batch_size)
                b_ids, b_pts = [], []
                for pi in range(s0, s1):
                    ids = ids_flat[int(ids_off[pi]) : int(ids_off[pi + 1])].astype(np.int64)[:512]
                    pts = np.clip(pts_flat[int(pts_off[pi]) : int(pts_off[pi + 1])].astype(np.int64), 0, len(ids) - 1)
                    b_ids.append(ids); b_pts.append(pts)
                ml = max(len(x) for x in b_ids)
                inp = torch.full((len(b_ids), ml), pad_id, dtype=torch.long, device=dev)
                att = torch.zeros((len(b_ids), ml), dtype=torch.long, device=dev)
                for bi, ids in enumerate(b_ids):
                    inp[bi, : len(ids)] = torch.from_numpy(ids).to(dev)
                    att[bi, : len(ids)] = 1
                cap.clear()
                _ = model.model(input_ids=inp, attention_mask=att, use_cache=False)
                for dep in DEPTHS:
                    li = DEPTH_TO_BLOCK[dep]
                    for bi, pts in enumerate(b_pts):
                        out_by_d[dep].append(cap[li][bi, pts, :].float().cpu().numpy())
                del inp, att
                cap.clear()
    finally:
        for hk in hks:
            hk.remove()
    if dev.type == "cuda":
        torch.cuda.empty_cache()
    return {dep: np.concatenate(out_by_d[dep], axis=0) for dep in DEPTHS}


def eval_patched_dataset_fp32(
    model,
    ev_seqs: list,
    ev_pts_list: list,
    ev_pts_off: np.ndarray,
    ev_dists_list: list,
    pad_id: int,
    dev,
    block_idx: int,
    mu_S_t,
    V_S_t,
    patch_mode: str,
    u_donor_ev: np.ndarray = None,
    alpha: float = 1.0,
    Q_sub: np.ndarray = None,
    batch_size: int = 8,
):
    """Exact FP32 forward pass on all held-out passages with optional subspace-preserving read-position patch at `block_idx`.
    `patch_mode` in {'no_patch', 'self_swap_parity', 'donor', 'mean_state'}.
    When `Q_sub` (256, m) is provided (`shared_only` CCA variant), ONLY the student's components inside
    `span(V_S @ Q_sub)` are moved toward the mapped donor; every orthogonal component is untouched!
    Scores ALL tokens strictly after the first read position (`t >= pts[0]`, predicting `ids[t+1]`), returning:
      - per-item NLL grid over T_GRID (for exact cv2 + raw T=1)
      - per-item x per-A1-bin raw & cv2 NLL sums and token counts
      - optionally max logit sample for parity verification.
    """
    import torch

    model.eval()
    n_items = len(ev_seqs)
    nT = len(T_GRID)
    nB = len(A1_BINS)
    item_nll = np.zeros((n_items, nT), dtype=np.float64)
    item_tok = np.zeros(n_items, dtype=np.int64)
    bin_nll_grid = np.zeros((nB, n_items, nT), dtype=np.float64)
    bin_tok = np.zeros((nB, n_items), dtype=np.int64)
    sample_logits = None

    u_donor_t = torch.from_numpy(u_donor_ev).to(dev, dtype=torch.float32) if u_donor_ev is not None else None
    Q_sub_t = torch.from_numpy(Q_sub).to(dev, dtype=torch.float32) if Q_sub is not None else None
    cur_batch_meta = {}

    def _hook(_mod, _inp, out):
        if patch_mode == "no_patch":
            return out
        is_tup = isinstance(out, tuple)
        h_all = out[0] if is_tup else out
        h_mod = h_all.clone()
        for bi, (pi, pts) in enumerate(cur_batch_meta["items"]):
            p0 = int(ev_pts_off[pi])
            pts_t = torch.tensor(pts, dtype=torch.long, device=dev)
            h_p = h_mod[bi, pts_t, :]  # (m, 1024) FP32
            h_c = h_p - mu_S_t
            u_s = h_c @ V_S_t          # (m, 256)
            h_par = u_s @ V_S_t.T      # (m, 1024)
            h_perp = h_c - h_par       # exact orthogonal residual outside top-256
            if patch_mode == "self_swap_parity":
                # Explicitly reconstruct from projected subspace + residual (must match no_patch to float precision!)
                h_new = mu_S_t + h_par + h_perp
            elif patch_mode == "mean_state":
                u_new = (1.0 - alpha) * u_s
                h_new = mu_S_t + (u_new @ V_S_t.T) + h_perp
            elif patch_mode == "donor":
                u_d = u_donor_t[p0 : p0 + len(pts)]
                if Q_sub_t is not None:
                    # Variant "shared_only": move ONLY along student's top-m CCA loading subspace span(Q_m)
                    delta_sub = ((u_d - u_s) @ Q_sub_t) @ Q_sub_t.T
                    u_new = u_s + alpha * delta_sub
                else:
                    u_new = (1.0 - alpha) * u_s + alpha * u_d
                h_new = mu_S_t + (u_new @ V_S_t.T) + h_perp
            else:
                raise ValueError(patch_mode)
            h_mod[bi, pts_t, :] = h_new
        return (h_mod,) + out[1:] if is_tup else h_mod

    hk = model.model.layers[block_idx].register_forward_hook(_hook) if patch_mode != "no_patch" else None
    try:
        with torch.no_grad():
            for s0 in range(0, n_items, batch_size):
                s1 = min(n_items, s0 + batch_size)
                b_pis = list(range(s0, s1))
                b_seqs = [ev_seqs[pi] for pi in b_pis]
                b_pts = [ev_pts_list[pi] for pi in b_pis]
                cur_batch_meta["items"] = list(zip(b_pis, b_pts))
                ml = max(len(x) for x in b_seqs)
                inp = torch.full((len(b_pis), ml), pad_id, dtype=torch.long, device=dev)
                att = torch.zeros((len(b_pis), ml), dtype=torch.long, device=dev)
                for bi, ids in enumerate(b_seqs):
                    inp[bi, : len(ids)] = torch.tensor(ids, dtype=torch.long, device=dev)
                    att[bi, : len(ids)] = 1
                lg_b = model(input_ids=inp, attention_mask=att, use_cache=False).logits
                if s0 == 0:
                    sample_logits = lg_b[:2, : min(64, ml), :].float().detach().cpu().numpy()
                for bi, pi in enumerate(b_pis):
                    ids = b_seqs[pi]
                    t0 = int(b_pts[bi][0])
                    L_sc = (len(ids) - 1) - t0
                    if L_sc <= 0:
                        continue
                    item_tok[pi] = L_sc
                    lg = lg_b[bi, t0 : len(ids) - 1, :].float()  # predicts ids[t0+1 .. len(ids)-1]
                    tgt = inp[bi, t0 + 1 : len(ids)]
                    tgt_lg = lg.gather(1, tgt.unsqueeze(1)).squeeze(1)
                    dists = ev_dists_list[pi]
                    bin_masks = [torch.from_numpy(np.array([fn(int(d)) for d in dists], dtype=bool)).to(dev) for _, fn in A1_BINS]
                    for b_i, bm in enumerate(bin_masks):
                        bin_tok[b_i, pi] = int(bm.sum().item())
                    for ti, T in enumerate(T_GRID):
                        invT = 1.0 / T
                        nv = torch.logsumexp(lg * invT, dim=-1) - tgt_lg * invT
                        item_nll[pi, ti] = float(nv.sum().item())
                        for b_i, bm in enumerate(bin_masks):
                            if bin_tok[b_i, pi] > 0:
                                bin_nll_grid[b_i, pi, ti] = float(nv[bm].sum().item())
                del lg_b, inp, att
    finally:
        if hk is not None:
            hk.remove()
    if dev.type == "cuda":
        torch.cuda.empty_cache()

    # Exact 2-fold item-parity scalar temperature scaling (matching Stage 1 identically!)
    folds = np.array([i % 2 for i in range(n_items)], dtype=np.int32)
    tot_tok = int(item_tok.sum())
    cv2_T = []
    item_cv2 = np.zeros(n_items, dtype=np.float64)
    bin_cv2 = np.zeros((nB, n_items), dtype=np.float64)
    for f in (0, 1):
        tr_m, te_m = folds != f, folds == f
        ti = int(np.argmin(item_nll[tr_m].sum(axis=0) / max(1, int(item_tok[tr_m].sum()))))
        cv2_T.append(T_GRID[ti])
        item_cv2[te_m] = item_nll[te_m, ti]
        bin_cv2[:, te_m] = bin_nll_grid[:, te_m, ti]

    return {
        "nll_T1": round(float(item_nll[:, T1_IDX].sum() / max(1, tot_tok)), 6),
        "cv2_nll": round(float(item_cv2.sum() / max(1, tot_tok)), 6),
        "cv2_T": cv2_T,
        "n_items": int(n_items),
        "n_tokens": int(tot_tok),
        "item_raw_sum": item_nll[:, T1_IDX],
        "item_cv2_sum": item_cv2,
        "item_tok": item_tok,
        "bin_raw_sum": bin_nll_grid[:, :, T1_IDX],
        "bin_cv2_sum": bin_cv2,
        "bin_tok": bin_tok,
        "sample_logits": sample_logits,
    }


def summarize_against_baselines(cur_res: dict, base_res: dict, shuf_res: dict = None, seed: int = 2026):
    """Build exact overall + A1-distance-bin summary for `cur - no_patch` and (optionally) `cur - shuf_donor`."""
    out = {
        "nll_T1": cur_res["nll_T1"],
        "cv2_nll": cur_res["cv2_nll"],
        "cv2_T": cur_res["cv2_T"],
        "minus_no_patch_cv2": paired_group_boot_nll_diff(cur_res["item_cv2_sum"], base_res["item_cv2_sum"], base_res["item_tok"], seed=seed),
        "minus_no_patch_raw": paired_group_boot_nll_diff(cur_res["item_raw_sum"], base_res["item_raw_sum"], base_res["item_tok"], seed=seed + 1),
        "by_a1_bin_minus_no_patch_cv2": {},
    }
    for bi, (bname, _) in enumerate(A1_BINS):
        out["by_a1_bin_minus_no_patch_cv2"][bname] = paired_group_boot_nll_diff(
            cur_res["bin_cv2_sum"][bi], base_res["bin_cv2_sum"][bi], base_res["bin_tok"][bi], seed=seed + 10 + bi
        )
    if shuf_res is not None:
        out["minus_shuf_cv2"] = paired_group_boot_nll_diff(cur_res["item_cv2_sum"], shuf_res["item_cv2_sum"], base_res["item_tok"], seed=seed + 100)
        out["minus_shuf_raw"] = paired_group_boot_nll_diff(cur_res["item_raw_sum"], shuf_res["item_raw_sum"], base_res["item_tok"], seed=seed + 101)
        out["by_a1_bin_minus_shuf_cv2"] = {}
        for bi, (bname, _) in enumerate(A1_BINS):
            out["by_a1_bin_minus_shuf_cv2"][bname] = paired_group_boot_nll_diff(
                cur_res["bin_cv2_sum"][bi], shuf_res["bin_cv2_sum"][bi], base_res["bin_tok"][bi], seed=seed + 110 + bi
            )
    return out


def run_eval_cuda(donors_npz: Path, out_json: Path, batch_size: int = 8):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    t0 = time.time()
    assert donors_npz.exists(), f"Missing frozen donor bundle: {donors_npz} (run --phase prep-donors first!)"
    dt = dict(np.load(donors_npz, allow_pickle=True))
    meta = json.loads(str(dt["meta_json"]))

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    print(f"[TEST_S:EVAL] Device={dev} ({gpu_name}) | Loading base {MODEL_ID} in exact FP32 (NO adapters)...", flush=True)

    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.float32).to(dev)
    model.eval()

    results_by_dataset = {}
    any_usable_full_procrustes = False
    any_usable_full_ridge = False
    any_usable_shared_procrustes = False
    any_usable_shared_ridge = False
    shared_only_better_any = False

    for ds_label, ds_info in meta["datasets"].items():
        pfx = ds_info["prefix"]
        tr_if, tr_io = dt[f"{pfx}_tr_ids_flat"], dt[f"{pfx}_tr_ids_off"]
        tr_pf, tr_po = dt[f"{pfx}_tr_pts_flat"], dt[f"{pfx}_tr_pts_off"]
        ev_if, ev_io = dt[f"{pfx}_ev_ids_flat"], dt[f"{pfx}_ev_ids_off"]
        ev_pf, ev_po = dt[f"{pfx}_ev_pts_flat"], dt[f"{pfx}_ev_pts_off"]

        n_tr = len(tr_io) - 1
        n_ev = len(ev_io) - 1
        ev_seqs = [ev_if[int(ev_io[i]) : int(ev_io[i + 1])].astype(np.int64)[:512].tolist() for i in range(n_ev)]
        ev_pts_list = [
            np.clip(ev_pf[int(ev_po[i]) : int(ev_po[i + 1])].astype(np.int64), 0, len(ev_seqs[i]) - 1).tolist()
            for i in range(n_ev)
        ]
        ev_dists_list = [compute_signed_distances_for_passage(len(ev_seqs[i]), ev_pts_list[i]) for i in range(n_ev)]

        # Internal training-passage validation split (pi % 8 == 0, ~12.5% of training passages, ZERO held-out access!)
        # Used ONLY to choose `best_single_teacher` by actual out-of-fold patch gain on training passages (Item 6).
        tr_val_pass_idx = [pi for pi in range(n_tr) if (pi % 8 == 0)]
        tr_fit_pass_idx = [pi for pi in range(n_tr) if (pi % 8 != 0)]
        tr_val_seqs = [tr_if[int(tr_io[pi]) : int(tr_io[pi + 1])].astype(np.int64)[:512].tolist() for pi in tr_val_pass_idx]
        tr_val_pts_list = [
            np.clip(tr_pf[int(tr_po[pi]) : int(tr_po[pi + 1])].astype(np.int64), 0, len(tr_val_seqs[k]) - 1).tolist()
            for k, pi in enumerate(tr_val_pass_idx)
        ]
        tr_val_dists_list = [compute_signed_distances_for_passage(len(tr_val_seqs[k]), tr_val_pts_list[k]) for k in range(len(tr_val_seqs))]
        tr_val_po = np.zeros(len(tr_val_pass_idx) + 1, dtype=np.int64)
        for k, pts in enumerate(tr_val_pts_list):
            tr_val_po[k + 1] = tr_val_po[k] + len(pts)
        tr_fit_po = np.zeros(len(tr_fit_pass_idx) + 1, dtype=np.int64)
        tr_fit_pt_mask = np.zeros(int(tr_po[-1]), dtype=bool)
        tr_val_pt_mask = np.zeros(int(tr_po[-1]), dtype=bool)
        for k, pi in enumerate(tr_fit_pass_idx):
            s0, s1 = int(tr_po[pi]), int(tr_po[pi + 1])
            tr_fit_pt_mask[s0:s1] = True
            tr_fit_po[k + 1] = tr_fit_po[k] + (s1 - s0)
        for pi in tr_val_pass_idx:
            tr_val_pt_mask[int(tr_po[pi]) : int(tr_po[pi + 1])] = True

        # 1. Extract base student FP32 states on TRAIN passages (for fitting PCA & maps) and EVAL passages (for R^2 diagnostic only!)
        print(f"\n[TEST_S:{ds_label}] Extracting base student states (train={n_tr} [fit={len(tr_fit_pass_idx)}, tr_val={len(tr_val_pass_idx)}], eval={n_ev})...", flush=True)
        H_tr = extract_student_states_fp32(model, tr_if, tr_io, tr_pf, tr_po, pad_id, dev, batch_size=batch_size)
        H_ev = extract_student_states_fp32(model, ev_if, ev_io, ev_pf, ev_po, pad_id, dev, batch_size=batch_size)

        # 2. Control (a): no_patch baseline on held-out eval AND on internal tr_val (identical across blocks)
        no_patch = eval_patched_dataset_fp32(
            model, ev_seqs, ev_pts_list, ev_po, ev_dists_list, pad_id, dev,
            block_idx=DEPTH_TO_BLOCK[30], mu_S_t=None, V_S_t=None, patch_mode="no_patch", batch_size=batch_size,
        )
        tr_val_no_patch = eval_patched_dataset_fp32(
            model, tr_val_seqs, tr_val_pts_list, tr_val_po, tr_val_dists_list, pad_id, dev,
            block_idx=DEPTH_TO_BLOCK[30], mu_S_t=None, V_S_t=None, patch_mode="no_patch", batch_size=batch_size,
        )
        print(
            f"[TEST_S:{ds_label}] Control (a) no_patch: raw={no_patch['nll_T1']:.6f} cv2={no_patch['cv2_nll']:.6f} tok={no_patch['n_tokens']} | "
            f"tr_val_no_patch cv2={tr_val_no_patch['cv2_nll']:.6f}",
            flush=True,
        )

        ds_out = {
            "n_train_passages": ds_info["n_train_passages"],
            "n_train_pts": ds_info["n_train_pts"],
            "n_eval_passages": ds_info["n_eval_passages"],
            "n_eval_pts": ds_info["n_eval_pts"],
            "n_scored_tokens_after_first_read": no_patch["n_tokens"],
            "wikitext2_cost": "not_applicable__no_5fam_teacher_read_states_for_wikitext2",
            "control_a_no_patch": {"nll_T1": no_patch["nll_T1"], "cv2_nll": no_patch["cv2_nll"], "cv2_T": no_patch["cv2_T"]},
            "by_depth": {},
        }

        for dep in DEPTHS:
            blk = DEPTH_TO_BLOCK[dep]
            # Fit student top-256 PCA subspace STRICTLY on training passages ONLY!
            Ht = H_tr[dep].astype(np.float64)
            mu_S = Ht.mean(axis=0, keepdims=True)  # (1, 1024)
            Hc = Ht - mu_S
            cov = (Hc.T @ Hc) / float(len(Hc))
            vals, vecs = np.linalg.eigh(cov)
            idx = np.argsort(vals)[::-1][:256]
            V_S = vecs[:, idx]  # (1024, 256)
            stu_var_256 = float(vals[idx].sum() / max(1e-12, float(np.maximum(0.0, vals).sum())))
            U_tr = Hc @ V_S  # (N_tr, 256)
            U_ev_true = (H_ev[dep].astype(np.float64) - mu_S) @ V_S  # diagnostic only, NEVER fitted on!

            mu_S_t = torch.from_numpy(mu_S[0]).to(dev, dtype=torch.float32)
            V_S_t = torch.from_numpy(V_S).to(dev, dtype=torch.float32)

            # Control (b): self-swap parity (MUST match no_patch to FP32 float precision!)
            parity = eval_patched_dataset_fp32(
                model, ev_seqs, ev_pts_list, ev_po, ev_dists_list, pad_id, dev,
                block_idx=blk, mu_S_t=mu_S_t, V_S_t=V_S_t, patch_mode="self_swap_parity", batch_size=batch_size,
            )
            max_logit_diff = float(np.max(np.abs(parity["sample_logits"] - no_patch["sample_logits"])))
            nll_diff_raw = abs(parity["nll_T1"] - no_patch["nll_T1"])
            nll_diff_cv2 = abs(parity["cv2_nll"] - no_patch["cv2_nll"])
            print(
                f"[TEST_S:{ds_label} d={dep}% L{blk}] Control (b) self-swap parity: "
                f"max_logit_diff={max_logit_diff:.2e} | raw_diff={nll_diff_raw:.2e} cv2_diff={nll_diff_cv2:.2e}",
                flush=True,
            )
            assert max_logit_diff < 1e-4 and nll_diff_raw < 1e-5, f"Self-swap parity FAILED at L{blk}!"

            # Control (d): mean_state at alpha in {0.25, 0.5, 1.0}
            mean_ctrl = {}
            for a in ALPHAS:
                mr = eval_patched_dataset_fp32(
                    model, ev_seqs, ev_pts_list, ev_po, ev_dists_list, pad_id, dev,
                    block_idx=blk, mu_S_t=mu_S_t, V_S_t=V_S_t, patch_mode="mean_state", alpha=a, batch_size=batch_size,
                )
                mean_ctrl[f"alpha_{a}"] = summarize_against_baselines(mr, no_patch, seed=4000 + blk * 10)

            # Cross-passage derangement for Control (c) shuffled_donor (shared cleanly across donors at this block!)
            shuf_perm = make_cross_passage_derangement(ev_po, seed=202600 + blk)

            dep_node = {
                "block_idx": blk,
                "student_top256_train_var_explained": round(stu_var_256, 6),
                "control_b_self_swap_parity": {
                    "verified": True,
                    "max_abs_logit_diff": float(f"{max_logit_diff:.3e}"),
                    "abs_raw_nll_diff": float(f"{nll_diff_raw:.3e}"),
                    "abs_cv2_nll_diff": float(f"{nll_diff_cv2:.3e}"),
                },
                "control_d_mean_state": mean_ctrl,
                "train_selected_best_single_teacher": {},
                "primary_comparison_gpa_minus_train_best_single": {"procrustes_primary": {}, "ridge_secondary": {}},
                "by_map": {"procrustes_primary": {}, "ridge_secondary": {}},
                "shared_only_cca_variant": {"procrustes_primary": {}, "ridge_secondary": {}},
            }

            sst_ev = float(np.sum((U_ev_true - U_ev_true.mean(axis=0, keepdims=True)) ** 2))

            # Pre-fit maps for all 7 donors + build `mapped_mean_5` (average of the 5 individually mapped teachers!)
            mapped_by_map = {"procrustes_primary": {}, "ridge_secondary": {}}
            raw_z_tr = {}
            for dname in DONOR_NAMES:
                Z_tr = dt[f"{pfx}_d{dep}_{dname}_tr"].astype(np.float64)
                Z_ev = dt[f"{pfx}_d{dep}_{dname}_ev"].astype(np.float64)
                raw_z_tr[dname] = Z_tr
                u_tr_p, u_ev_p, info_p = fit_procrustes_donor_to_student(Z_tr, U_tr, Z_ev)
                u_tr_r, u_ev_r, info_r = fit_ridge_donor_to_student(Z_tr, U_tr, Z_ev, tr_po)
                mapped_by_map["procrustes_primary"][dname] = (u_tr_p, u_ev_p, info_p, Z_tr)
                mapped_by_map["ridge_secondary"][dname] = (u_tr_r, u_ev_r, info_r, Z_tr)

            for map_key in ("procrustes_primary", "ridge_secondary"):
                mm_tr = np.mean([mapped_by_map[map_key][tn][0].astype(np.float64) for tn in TEACHERS_5], axis=0).astype(np.float32)
                mm_ev = np.mean([mapped_by_map[map_key][tn][1].astype(np.float64) for tn in TEACHERS_5], axis=0).astype(np.float32)
                mapped_by_map[map_key]["mapped_mean_5"] = (mm_tr, mm_ev, {"mean_of": list(TEACHERS_5)}, mm_tr.astype(np.float64))

            all_full_donors = DONOR_NAMES + ("mapped_mean_5",)

            for map_key in ("procrustes_primary", "ridge_secondary"):
                full_item_cv2_cache = {}
                full_item_raw_cache = {}
                for dname in all_full_donors:
                    _, U_hat, map_info, _ = mapped_by_map[map_key][dname]
                    r2_ev = 1.0 - float(np.sum((U_ev_true - U_hat.astype(np.float64)) ** 2)) / max(1e-12, sst_ev)
                    U_hat_shuf = U_hat[shuf_perm]

                    by_alpha = {}
                    usable_alphas_cv2 = []
                    best_usable_gain_cv2 = 0.0
                    full_item_cv2_cache[dname] = {}
                    full_item_raw_cache[dname] = {}
                    for ai, a in enumerate(ALPHAS):
                        r_true = eval_patched_dataset_fp32(
                            model, ev_seqs, ev_pts_list, ev_po, ev_dists_list, pad_id, dev,
                            block_idx=blk, mu_S_t=mu_S_t, V_S_t=V_S_t, patch_mode="donor",
                            u_donor_ev=U_hat, alpha=a, batch_size=batch_size,
                        )
                        r_shuf = eval_patched_dataset_fp32(
                            model, ev_seqs, ev_pts_list, ev_po, ev_dists_list, pad_id, dev,
                            block_idx=blk, mu_S_t=mu_S_t, V_S_t=V_S_t, patch_mode="donor",
                            u_donor_ev=U_hat_shuf, alpha=a, batch_size=batch_size,
                        )
                        full_item_cv2_cache[dname][a] = r_true["item_cv2_sum"]
                        full_item_raw_cache[dname][a] = r_true["item_raw_sum"]
                        sm = summarize_against_baselines(r_true, no_patch, r_shuf, seed=5000 + blk * 100 + ai * 10)
                        sm["shuffled_donor_minus_no_patch_cv2"] = paired_group_boot_nll_diff(
                            r_shuf["item_cv2_sum"], no_patch["item_cv2_sum"], no_patch["item_tok"], seed=6000 + blk * 100 + ai * 10
                        )
                        usable_here = bool(
                            sm["minus_no_patch_cv2"]["sig_improves_lt_0"]
                            and sm["minus_shuf_cv2"]["sig_improves_lt_0"]
                        )
                        sm["usable_at_alpha_cv2"] = usable_here
                        sm["usable_at_alpha_raw"] = bool(
                            sm["minus_no_patch_raw"]["sig_improves_lt_0"]
                            and sm["minus_shuf_raw"]["sig_improves_lt_0"]
                        )
                        if usable_here:
                            usable_alphas_cv2.append(a)
                            best_usable_gain_cv2 = max(best_usable_gain_cv2, -sm["minus_no_patch_cv2"]["diff"])
                        by_alpha[f"alpha_{a}"] = sm

                    is_usable = bool(usable_alphas_cv2)
                    if is_usable and map_key == "procrustes_primary":
                        any_usable_full_procrustes = True
                    if is_usable and map_key == "ridge_secondary":
                        any_usable_full_ridge = True

                    dep_node["by_map"][map_key][dname] = {
                        "map_fit_info": map_info,
                        "heldout_donor_to_student_subspace_r2_frob": round(r2_ev, 5),
                        "usable_at_some_alpha_cv2": is_usable,
                        "usable_alphas_cv2": usable_alphas_cv2,
                        "max_usable_gain_cv2": round(best_usable_gain_cv2, 6),
                        "by_alpha": by_alpha,
                    }
                    a1_node = by_alpha["alpha_1.0"]
                    a25_node = by_alpha["alpha_0.25"]
                    print(
                        f"  [{ds_label[:10]} L{blk:2d} {map_key[:4]} FULL  {dname:14s}] sub_r2={r2_ev:+.3f} | "
                        f"a=0.25: vs_base={a25_node['minus_no_patch_cv2']['diff']:+.5f} vs_shuf={a25_node['minus_shuf_cv2']['diff']:+.5f} | "
                        f"a=1.0: vs_base={a1_node['minus_no_patch_cv2']['diff']:+.5f} vs_shuf={a1_node['minus_shuf_cv2']['diff']:+.5f} | "
                        f"usable={is_usable}",
                        flush=True,
                    )

                # --- Select best single teacher STRICTLY ON TRAINING PASSAGES ONLY (Item 6, zero held-out access!) ---
                # Primary selector: actual out-of-fold patch gain (`patched_cv2 - tr_val_no_patch_cv2`) on internal
                # training-validation passages (`pi % 8 == 0`), with student PCA + maps fitted strictly on `pi % 8 != 0`.
                Ht_fit = Ht[tr_fit_pt_mask]
                mu_S_fit = Ht_fit.mean(axis=0, keepdims=True)
                Hc_fit = Ht_fit - mu_S_fit
                vals_f, vecs_f = np.linalg.eigh((Hc_fit.T @ Hc_fit) / float(len(Hc_fit)))
                V_S_fit = vecs_f[:, np.argsort(vals_f)[::-1][:256]]
                U_fit = Hc_fit @ V_S_fit
                mu_S_fit_t = torch.from_numpy(mu_S_fit[0]).to(dev, dtype=torch.float32)
                V_S_fit_t = torch.from_numpy(V_S_fit).to(dev, dtype=torch.float32)

                tr_val_delta_by_t = {}
                tr_val_best_by_t = {}
                for tn in TEACHERS_5:
                    Zt_f = raw_z_tr[tn][tr_fit_pt_mask]
                    Zt_v = raw_z_tr[tn][tr_val_pt_mask]
                    if map_key == "procrustes_primary":
                        _, u_val_hat, _ = fit_procrustes_donor_to_student(Zt_f, U_fit, Zt_v)
                    else:
                        _, u_val_hat, _ = fit_ridge_donor_to_student(Zt_f, U_fit, Zt_v, tr_fit_po)
                    tr_val_delta_by_t[tn] = {}
                    for a in ALPHAS:
                        rv = eval_patched_dataset_fp32(
                            model, tr_val_seqs, tr_val_pts_list, tr_val_po, tr_val_dists_list, pad_id, dev,
                            block_idx=blk, mu_S_t=mu_S_fit_t, V_S_t=V_S_fit_t, patch_mode="donor",
                            u_donor_ev=u_val_hat, alpha=a, batch_size=batch_size,
                        )
                        tr_val_delta_by_t[tn][f"alpha_{a}"] = round(float(rv["cv2_nll"] - tr_val_no_patch["cv2_nll"]), 6)
                    tr_val_best_by_t[tn] = min(tr_val_delta_by_t[tn].values())

                best_single_t = min(TEACHERS_5, key=lambda t: tr_val_best_by_t[t])
                best_single_r2_t, train_cv3_r2_by_t = select_best_single_teacher_train_cv3(raw_z_tr, U_tr, tr_po, map_key)
                dep_node["train_selected_best_single_teacher"][map_key] = {
                    "selected_teacher": best_single_t,
                    "selection_rule": "min_oof_train_val_patch_delta_cv2_strictly_on_training_passages_only",
                    "n_tr_fit_passages": len(tr_fit_pass_idx),
                    "n_tr_val_passages": len(tr_val_pass_idx),
                    "train_val_min_patch_delta_cv2_by_teacher": tr_val_best_by_t,
                    "train_val_patch_delta_cv2_by_teacher_alpha": tr_val_delta_by_t,
                    "secondary_diagnostic_train_cv3_r2_best_teacher": best_single_r2_t,
                    "secondary_diagnostic_train_cv3_r2_by_teacher": train_cv3_r2_by_t,
                }
                print(
                    f"  [{ds_label[:10]} L{blk:2d} {map_key[:4]} TR_SEL] best_single={best_single_t} "
                    f"(tr_val_delta={tr_val_best_by_t[best_single_t]:+.5f}; r2_best={best_single_r2_t})",
                    flush=True,
                )

                # --- Primary comparison (full-256): GPA_5Fam patch gain minus train-selected best_single_teacher patch gain ---
                # Note: in NLL space, (GPA_5Fam - best_single) < 0 means GPA_5Fam has LARGER loss reduction (higher patch gain)!
                prim_full = {}
                for ai, a in enumerate(ALPHAS):
                    prim_full[f"alpha_{a}"] = {
                        "gpa5_minus_train_best_single_cv2": paired_group_boot_nll_diff(
                            full_item_cv2_cache["GPA_5Fam"][a], full_item_cv2_cache[best_single_t][a], no_patch["item_tok"],
                            seed=9100 + blk * 100 + ai * 10,
                        ),
                        "gpa5_minus_train_best_single_raw": paired_group_boot_nll_diff(
                            full_item_raw_cache["GPA_5Fam"][a], full_item_raw_cache[best_single_t][a], no_patch["item_tok"],
                            seed=9150 + blk * 100 + ai * 10,
                        ),
                        "mapped_mean_5_minus_train_best_single_cv2": paired_group_boot_nll_diff(
                            full_item_cv2_cache["mapped_mean_5"][a], full_item_cv2_cache[best_single_t][a], no_patch["item_tok"],
                            seed=9200 + blk * 100 + ai * 10,
                        ),
                        "mapped_mean_5_minus_gpa5_cv2": paired_group_boot_nll_diff(
                            full_item_cv2_cache["mapped_mean_5"][a], full_item_cv2_cache["GPA_5Fam"][a], no_patch["item_tok"],
                            seed=9250 + blk * 100 + ai * 10,
                        ),
                        "gcca5_minus_train_best_single_cv2": paired_group_boot_nll_diff(
                            full_item_cv2_cache["GCCA_5Fam"][a], full_item_cv2_cache[best_single_t][a], no_patch["item_tok"],
                            seed=9300 + blk * 100 + ai * 10,
                        ),
                    }
                dep_node["primary_comparison_gpa_minus_train_best_single"][map_key]["full_256"] = prim_full

                # --- Variant "shared_only" (CCA top-m canonical loading directions, m in {16, 64}) ---
                # Donors: GPA_5Fam, mapped_mean_5, and train-selected best single teacher!
                shared_donors = [
                    ("GPA_5Fam", "GPA_5Fam"),
                    ("mapped_mean_5", "mapped_mean_5"),
                    ("train_best_single", best_single_t),
                ]
                shared_item_cv2_cache = {m_val: {} for m_val in SHARED_ONLY_MS}
                shared_item_raw_cache = {m_val: {} for m_val in SHARED_ONLY_MS}
                for sh_key, dname in shared_donors:
                    _, U_hat, _, Z_tr_cca = mapped_by_map[map_key][dname]
                    U_hat_shuf = U_hat[shuf_perm]
                    Q_by_m, top_cc = fit_cca_student_loading_basis(U_tr, Z_tr_cca, m_list=SHARED_ONLY_MS)
                    sh_donor_node = {
                        "donor_name": dname,
                        "cca_train_top_corrs_1_16_32_64": [top_cc[0], top_cc[15], top_cc[31], top_cc[63]],
                        "by_m": {},
                    }
                    for m_val in SHARED_ONLY_MS:
                        Qm = Q_by_m[m_val]
                        by_alpha_m = {}
                        usable_m = []
                        best_gain_m = 0.0
                        better_than_full_any_alpha = False
                        shared_item_cv2_cache[m_val][sh_key] = {}
                        shared_item_raw_cache[m_val][sh_key] = {}
                        for ai, a in enumerate(ALPHAS):
                            r_true = eval_patched_dataset_fp32(
                                model, ev_seqs, ev_pts_list, ev_po, ev_dists_list, pad_id, dev,
                                block_idx=blk, mu_S_t=mu_S_t, V_S_t=V_S_t, patch_mode="donor",
                                u_donor_ev=U_hat, alpha=a, Q_sub=Qm, batch_size=batch_size,
                            )
                            r_shuf = eval_patched_dataset_fp32(
                                model, ev_seqs, ev_pts_list, ev_po, ev_dists_list, pad_id, dev,
                                block_idx=blk, mu_S_t=mu_S_t, V_S_t=V_S_t, patch_mode="donor",
                                u_donor_ev=U_hat_shuf, alpha=a, Q_sub=Qm, batch_size=batch_size,
                            )
                            shared_item_cv2_cache[m_val][sh_key][a] = r_true["item_cv2_sum"]
                            shared_item_raw_cache[m_val][sh_key][a] = r_true["item_raw_sum"]
                            sm = summarize_against_baselines(r_true, no_patch, r_shuf, seed=7000 + blk * 100 + m_val + ai * 10)
                            # Exact paired comparison at the SAME alpha: shared_only - full_256 (negative favours shared_only!)
                            vs_full_cv2 = paired_group_boot_nll_diff(
                                r_true["item_cv2_sum"], full_item_cv2_cache[dname][a], no_patch["item_tok"],
                                seed=8000 + blk * 100 + m_val + ai * 10,
                            )
                            vs_full_raw = paired_group_boot_nll_diff(
                                r_true["item_raw_sum"], full_item_raw_cache[dname][a], no_patch["item_tok"],
                                seed=8100 + blk * 100 + m_val + ai * 10,
                            )
                            sm["shared_minus_full256_cv2"] = vs_full_cv2
                            sm["shared_minus_full256_raw"] = vs_full_raw
                            sm["full256_minus_no_patch_cv2_ref"] = dep_node["by_map"][map_key][dname]["by_alpha"][f"alpha_{a}"]["minus_no_patch_cv2"]
                            usable_here = bool(
                                sm["minus_no_patch_cv2"]["sig_improves_lt_0"]
                                and sm["minus_shuf_cv2"]["sig_improves_lt_0"]
                            )
                            full_usable_here = bool(dep_node["by_map"][map_key][dname]["by_alpha"][f"alpha_{a}"]["usable_at_alpha_cv2"])
                            # Pre-stated reading: shared_only is better form if usable AND (paired CI vs full includes 0 or favours shared_only),
                            # OR if shared_only is usable where full_256 is not!
                            better_here = bool(usable_here and ((vs_full_cv2["ci95"][0] <= 0.0) or (not full_usable_here)))
                            sm["usable_at_alpha_cv2"] = usable_here
                            sm["shared_only_is_better_form_at_alpha"] = better_here
                            if usable_here:
                                usable_m.append(a)
                                best_gain_m = max(best_gain_m, -sm["minus_no_patch_cv2"]["diff"])
                            if better_here:
                                better_than_full_any_alpha = True
                                shared_only_better_any = True
                            by_alpha_m[f"alpha_{a}"] = sm

                        if usable_m and map_key == "procrustes_primary":
                            any_usable_shared_procrustes = True
                        if usable_m and map_key == "ridge_secondary":
                            any_usable_shared_ridge = True

                        sh_donor_node["by_m"][f"m_{m_val}"] = {
                            "usable_at_some_alpha_cv2": bool(usable_m),
                            "usable_alphas_cv2": usable_m,
                            "max_usable_gain_cv2": round(best_gain_m, 6),
                            "shared_only_is_better_form": better_than_full_any_alpha,
                            "by_alpha": by_alpha_m,
                        }
                        a1_s = by_alpha_m["alpha_1.0"]
                        a25_s = by_alpha_m["alpha_0.25"]
                        print(
                            f"  [{ds_label[:10]} L{blk:2d} {map_key[:4]} CCA{m_val:2d} {dname:14s}] "
                            f"a=0.25: vs_base={a25_s['minus_no_patch_cv2']['diff']:+.5f} vs_shuf={a25_s['minus_shuf_cv2']['diff']:+.5f} "
                            f"vs_full={a25_s['shared_minus_full256_cv2']['diff']:+.5f} | "
                            f"a=1.0: vs_base={a1_s['minus_no_patch_cv2']['diff']:+.5f} vs_shuf={a1_s['minus_shuf_cv2']['diff']:+.5f} "
                            f"vs_full={a1_s['shared_minus_full256_cv2']['diff']:+.5f} | usable={bool(usable_m)} better={better_than_full_any_alpha}",
                            flush=True,
                        )
                    dep_node["shared_only_cca_variant"][map_key][sh_key] = sh_donor_node

                # Primary comparison inside shared_only (m=16, 64): GPA_5Fam - train_best_single & mapped_mean_5 - train_best_single!
                for m_val in SHARED_ONLY_MS:
                    dep_node["primary_comparison_gpa_minus_train_best_single"][map_key][f"shared_only_m{m_val}"] = {
                        f"alpha_{a}": {
                            "gpa5_minus_train_best_single_cv2": paired_group_boot_nll_diff(
                                shared_item_cv2_cache[m_val]["GPA_5Fam"][a], shared_item_cv2_cache[m_val]["train_best_single"][a],
                                no_patch["item_tok"], seed=9400 + blk * 100 + m_val + ai * 10,
                            ),
                            "gpa5_minus_train_best_single_raw": paired_group_boot_nll_diff(
                                shared_item_raw_cache[m_val]["GPA_5Fam"][a], shared_item_raw_cache[m_val]["train_best_single"][a],
                                no_patch["item_tok"], seed=9450 + blk * 100 + m_val + ai * 10,
                            ),
                            "mapped_mean_5_minus_train_best_single_cv2": paired_group_boot_nll_diff(
                                shared_item_cv2_cache[m_val]["mapped_mean_5"][a], shared_item_cv2_cache[m_val]["train_best_single"][a],
                                no_patch["item_tok"], seed=9500 + blk * 100 + m_val + ai * 10,
                            ),
                            "mapped_mean_5_minus_gpa5_cv2": paired_group_boot_nll_diff(
                                shared_item_cv2_cache[m_val]["mapped_mean_5"][a], shared_item_cv2_cache[m_val]["GPA_5Fam"][a],
                                no_patch["item_tok"], seed=9550 + blk * 100 + m_val + ai * 10,
                            ),
                        }
                        for ai, a in enumerate(ALPHAS)
                    }

            ds_out["by_depth"][f"d{dep}_L{blk}"] = dep_node
        results_by_dataset[ds_label] = ds_out

    # Compute locked Test S ceilings & verdict (covering BOTH full-256 AND shared_only CCA!)
    ceilings = {}
    for ds_label, ds_out in results_by_dataset.items():
        ceilings[ds_label] = {}
        for map_key in ("procrustes_primary", "ridge_secondary"):
            gpa_best = 0.0; gcca_best = 0.0; mm5_best = 0.0; single_best = 0.0; single_best_name = None
            gpa_where = None; gcca_where = None; mm5_where = None; single_where = None
            sh_best = 0.0; sh_where = None
            for dk, dn in ds_out["by_depth"].items():
                mp = dn["by_map"][map_key]
                if mp["GPA_5Fam"]["max_usable_gain_cv2"] > gpa_best:
                    gpa_best = mp["GPA_5Fam"]["max_usable_gain_cv2"]; gpa_where = dk
                if mp["GCCA_5Fam"]["max_usable_gain_cv2"] > gcca_best:
                    gcca_best = mp["GCCA_5Fam"]["max_usable_gain_cv2"]; gcca_where = dk
                if mp["mapped_mean_5"]["max_usable_gain_cv2"] > mm5_best:
                    mm5_best = mp["mapped_mean_5"]["max_usable_gain_cv2"]; mm5_where = dk
                for tn in TEACHERS_5:
                    if mp[tn]["max_usable_gain_cv2"] > single_best:
                        single_best = mp[tn]["max_usable_gain_cv2"]
                        single_best_name = tn; single_where = dk
                for shk, shn in dn["shared_only_cca_variant"][map_key].items():
                    for mk, mn in shn["by_m"].items():
                        if mn["max_usable_gain_cv2"] > sh_best:
                            sh_best = mn["max_usable_gain_cv2"]; sh_where = f"{dk}:{shk}:{mk}"
            ceilings[ds_label][map_key] = {
                "GPA_5Fam_full256_ceiling_cv2": round(gpa_best, 6), "GPA_5Fam_best_block": gpa_where,
                "GCCA_5Fam_full256_ceiling_cv2": round(gcca_best, 6), "GCCA_5Fam_best_block": gcca_where,
                "mapped_mean_5_full256_ceiling_cv2": round(mm5_best, 6), "mapped_mean_5_best_block": mm5_where,
                "heldout_descriptive_best_single_full256_ceiling_cv2": round(single_best, 6),
                "heldout_descriptive_best_single_name": single_best_name, "heldout_descriptive_best_single_block": single_where,
                "shared_only_cca_ceiling_cv2": round(sh_best, 6), "shared_only_cca_best": sh_where,
                "primary_comparison_gpa5_minus_train_best_single_by_block": {
                    dk: {
                        "train_selected_best_single": dn["train_selected_best_single_teacher"][map_key]["selected_teacher"],
                        "full_256": {
                            ak: av["gpa5_minus_train_best_single_cv2"]
                            for ak, av in dn["primary_comparison_gpa_minus_train_best_single"][map_key]["full_256"].items()
                        },
                        "shared_only_m16": {
                            ak: av["gpa5_minus_train_best_single_cv2"]
                            for ak, av in dn["primary_comparison_gpa_minus_train_best_single"][map_key]["shared_only_m16"].items()
                        },
                        "shared_only_m64": {
                            ak: av["gpa5_minus_train_best_single_cv2"]
                            for ak, av in dn["primary_comparison_gpa_minus_train_best_single"][map_key]["shared_only_m64"].items()
                        },
                    }
                    for dk, dn in ds_out["by_depth"].items()
                },
            }

    any_usable_any = bool(
        any_usable_full_procrustes or any_usable_full_ridge or any_usable_shared_procrustes or any_usable_shared_ridge
    )
    verdict = {
        "any_donor_usable_full256_procrustes": any_usable_full_procrustes,
        "any_donor_usable_full256_ridge": any_usable_full_ridge,
        "any_donor_usable_shared_only_procrustes": any_usable_shared_procrustes,
        "any_donor_usable_shared_only_ridge": any_usable_shared_ridge,
        "any_donor_usable_any_variant": any_usable_any,
        "shared_only_is_better_form_any": shared_only_better_any,
        "ceilings_by_dataset": ceilings,
        "interpretation": (
            "USABLE_SWAP_CEILING_DETECTED"
            if any_usable_any
            else "NO_DONOR_USABLE_AT_ANY_BLOCK__STUDENT_CANNOT_READ_ROTATED_TEACHER_STATES_AT_CLAUSE_ENDS__BOUND_ON_TESTS_A_B_E_F"
        ),
    }

    report = {
        "status": "EXPLORATORY_UNREGISTERED",
        "exploratory_only": True,
        "test": "TEST_S_SWAP_CEILING_PLATOS_KEY",
        "model_id": MODEL_ID,
        "dtype": "float32",
        "adapters": "none_base_model_only",
        "gpu_name": gpu_name,
        "elapsed_sec": round(time.time() - t0, 1),
        "locked_verdict": verdict,
        "results_by_dataset": results_by_dataset,
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    txt = json.dumps(report, indent=2)
    if len(txt.encode("utf-8")) > 1_800_000:
        txt = json.dumps(report, separators=(",", ":"))
    out_json.write_text(txt)
    print(f"\n[TEST_S DONE] verdict={verdict['interpretation']} | saved -> {out_json} ({out_json.stat().st_size / 1e6:.2f} MB)", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=("prep-donors", "eval"), required=True)
    ap.add_argument("--donors-npz", type=Path, default=SCRIPT_DIR / "cache" / "test_s_frozen_donors_22_30_50.npz")
    ap.add_argument("--out-json", type=Path, default=SCRIPT_DIR / "results_phase_a_isolation" / "exploratory_test_s_swap_ceiling_report.json")
    ap.add_argument("--batch-size", type=int, default=8)
    args = ap.parse_args()

    if args.phase == "prep-donors":
        prep_frozen_donors(args.donors_npz)
    else:
        run_eval_cuda(args.donors_npz, args.out_json, batch_size=args.batch_size)


if __name__ == "__main__":
    main()
