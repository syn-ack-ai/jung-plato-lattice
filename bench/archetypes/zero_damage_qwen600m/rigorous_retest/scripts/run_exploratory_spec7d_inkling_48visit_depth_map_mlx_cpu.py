"""Exploratory Spec 7d (Part B2) — Inkling 2 Mini 48-Visit Depth-Mapping Check (Mac MLX Extract + CPU Score).

STATUS: EXPLORATORY_UNREGISTERED (Referee Note Part B2; dated pre-run amendment committed BEFORE running).
Queue: `--phase extract` on Mac MLX AFTER Spec 8 extraction finishes; `--phase score` on CPU immediately after.

Recorded Depth Mapping Used So Far (6 prelude [0..5] + 12 x 3 loop [6..41] + 6 post [42..47] = 48 logical visits):
  depth d -> logical visit `round(d * 47)`:
    15% -> visit  7
    30% -> visit 14
    50% -> visit 24
    70% -> visit 33
    85% -> visit 40
    90% -> visit 42

Protocol (Part B2):
  - `--phase extract` (Mac MLX):
      * Deterministic seeded subset of `600` world-myth training passages (from the aligned `exp264` stratified
        training set, `seed = 202648`, passage IDs & SHA-256 logged) AND all `380` aligned evaluation passages
        (`exp264/data/world_myth_eval.jsonl`).
      * Extract `inkling2_mini` (`mlx-community/Inkling-2-Mini-4bit`) at ALL `48` logical visits (`0..47`),
        clause-end positions (exact `cl.boundary_token_indices` matching `exp264`), asserting `visit_ctr == 48`.
  - `--phase score` (CPU):
      * Load cached `llama31_8b` and `mistral7b` clause-end states from `exp264/cache/raw_world_myth_{model}.npz`
        sliced strictly to the EXACT same 600 training passages and 380 evaluation passages at all 6 ladder depths
        (`15, 30, 50, 70, 85, 90%`).
      * Fit `k = 256` train-only PCA on the 600 training passages for every Inkling visit `v in 0..47` and every
        depth of `llama31_8b` and `mistral7b`.
      * Fit Ridge (penalty chosen by 3-fold passage-grouped CV inside the 600 training passages) on the 600 training
        passages and score strictly on the 380 evaluation passages (`R2_frob`, with 10k passage-bootstrap 95% CIs):
          - Every `(family_depth, inkling_visit)` in BOTH directions (`inkling -> family` and `family -> inkling`).
          - Exact `llama31_8b <-> mistral7b` mutual `R2_frob` at every depth under the IDENTICAL train-subset-fit ->
            eval-score protocol for direct apples-to-apples comparison!
  - Pre-stated questions:
      (a) At each family depth, which Inkling visit matches best, and does it differ from the visit used so far
          (`7 / 14 / 24 / 33 / 40 / 42`)?
      (b) At its best-matching visit, is Inkling within `0.05` R2 of the family's mutual agreement
          (`llama31_8b <-> mistral7b`)?
  - Pre-stated reading:
      If (b) is yes, Inkling's outlier status in Spec 7 is a depth-mapping artefact and the ladders are re-reported
      with the matched visits as a labelled sensitivity. If no, the looped model differs at every depth.
"""
import argparse
import gc
import hashlib
import json
import os
from pathlib import Path
import random
import sys
import time
import zlib

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
RIG_DIR = SCRIPT_DIR.parent
JPL_V4 = RIG_DIR / "v4_reasoning_unlock"
REPO_ROOT = SCRIPT_DIR.parents[4]
SYS_ROOT = Path(os.environ.get("SYSTEMONE_ROOT", str(REPO_ROOT.parent)))
E258_DIR = SYS_ROOT / "exp258_code_lattice"
E264_DIR = SYS_ROOT / "exp264_world_myth_jung"

for p in (str(SCRIPT_DIR), str(E258_DIR), str(E264_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

import extract_and_align_code_lattice as cl  # noqa: E402
import extract_world_myth_5fam_mlx as e264  # noqa: E402
import run_unified_ridge_procrustes_ladder_cpu as ul  # noqa: E402

DEPTHS = (15, 30, 50, 70, 85, 90)
PRIOR_INKLING_VISIT = {15: 7, 30: 14, 50: 24, 70: 33, 85: 40, 90: 42}
N_VISITS = 48
K_DIM = 256
N_TRAIN_SUBSET = 600
SUBSET_SEED = 202648
ALPHAS = list(ul.ALPHAS)
INKLING_PATH = os.environ.get("INKLING2_MLX", "mlx-community/Inkling-2-Mini-4bit")
REF_MODELS = ("llama31_8b", "mistral7b")


def _det_seed(tag: str) -> int:
    return int(zlib.crc32(tag.encode("utf-8")) & 0x7FFFFFFF)


def build_subset_manifest():
    """Select exact deterministic 600-passage World Myth training subset (aligned across llama31, mistral7b, inkling2_mini)
    and exact aligned 380-passage evaluation set, returning indices and SHA-256 digests."""
    tr_rows = e264.stratify_balanced(
        [json.loads(l) for l in open(E264_DIR / "data" / "world_myth_train.jsonl") if l.strip()],
        per_work=100,
    )
    ev_rows = [json.loads(l) for l in open(E264_DIR / "data" / "world_myth_eval.jsonl") if l.strip()]
    raw_ref = {k: np.load(E264_DIR / "cache" / f"raw_world_myth_{k}.npz") for k in ("llama31_8b", "mistral7b", "inkling2_mini")}

    def _aligned_indices(rows, spfx):
        idxs = []
        for i, r in enumerate(rows):
            ns = len(r["segs"])
            if all(bool(raw_ref[k][f"{spfx}_ok"][i]) and int(raw_ref[k][f"{spfx}_cnt"][i]) == ns for k in raw_ref):
                idxs.append(i)
        return idxs

    tr_aligned = _aligned_indices(tr_rows, "tr")
    ev_aligned = _aligned_indices(ev_rows, "ev")
    rng = random.Random(SUBSET_SEED)
    chosen_tr = sorted(rng.sample(tr_aligned, min(N_TRAIN_SUBSET, len(tr_aligned))))

    tr_ids = [str(tr_rows[i]["id"]) for i in chosen_tr]
    ev_ids = [str(ev_rows[i]["id"]) for i in ev_aligned]
    meta = {
        "seed": SUBSET_SEED,
        "n_train_requested": N_TRAIN_SUBSET,
        "n_train_selected": len(chosen_tr),
        "n_eval_selected": len(ev_aligned),
        "train_ids_sha256": hashlib.sha256("\n".join(tr_ids).encode("utf-8")).hexdigest(),
        "eval_ids_sha256": hashlib.sha256("\n".join(ev_ids).encode("utf-8")).hexdigest(),
    }
    return tr_rows, ev_rows, chosen_tr, ev_aligned, meta


def extract_inkling_48_visits_mlx(cache_dir: Path):
    """Mac MLX extraction of ALL 48 logical visits of Inkling 2 Mini on 600 WM train + 380 WM eval passages."""
    import mlx.core as mx
    from mlx_lm import load as mlx_load

    t0 = time.time()
    cache_dir.mkdir(parents=True, exist_ok=True)
    out_npz = cache_dir / "inkling2_mini_48visits_wm600_ev380.npz"
    tr_rows, ev_rows, chosen_tr, ev_aligned, meta = build_subset_manifest()
    (cache_dir / "inkling48_manifest_meta.json").write_text(json.dumps(meta, indent=2))
    print(
        f"[SPEC7D:EXTRACT] WM subset tr={meta['n_train_selected']} (sha={meta['train_ids_sha256'][:16]}) "
        f"ev={meta['n_eval_selected']} (sha={meta['eval_ids_sha256'][:16]})",
        flush=True,
    )
    if out_npz.exists():
        print(f"[SPEC7D:EXTRACT] Cache exists: {out_npz} — skipping MLX pass.", flush=True)
        return

    mx.set_cache_limit(2 << 30)
    print(f"[SPEC7D:EXTRACT] Loading {INKLING_PATH}...", flush=True)
    model, tok = mlx_load(INKLING_PATH)
    layers, n_visits = e264.find_layers_and_visits(model)
    assert n_visits == N_VISITS, f"Expected {N_VISITS} logical visits on Inkling 2 Mini, got {n_visits}"
    print(f"[SPEC7D:EXTRACT] physical_L={len(layers)}, logical_visits={n_visits}", flush=True)

    rec_buf = {}
    visit_ctr = [0]
    layer_ids = {id(blk) for blk in layers}
    patched = {}
    for blk in layers:
        cls = type(blk)
        if cls not in patched:
            orig = cls.__call__
            patched[cls] = orig

            def make_hook(orig_fn):
                def hooked(self, *a, **k):
                    out = orig_fn(self, *a, **k)
                    if id(self) in layer_ids:
                        vi = visit_ctr[0]
                        visit_ctr[0] = vi + 1
                        h = out[0] if isinstance(out, tuple) else out
                        rec_buf[vi] = h[0]
                    return out
                return hooked

            cls.__call__ = make_hook(orig)

    enc_fn = lambda s: cl._text_ids_mlx(tok, s)

    def _run_indices(rows, indices, tag):
        pts_by_v = {v: [] for v in range(N_VISITS)}
        ok_flags, cnts = [], []
        ts = time.time()
        for ii, ridx in enumerate(indices):
            r = rows[ridx]
            full_ids, pt_idxs = cl.boundary_token_indices(enc_fn, r["segs"])
            good = (4 <= len(full_ids) <= 512 and len(pt_idxs) == len(r["segs"]))
            if not good:
                ok_flags.append(False)
                cnts.append(0)
                continue
            rec_buf.clear()
            visit_ctr[0] = 0
            _ = model(mx.array([full_ids], dtype=mx.int32))
            if ii == 0 and tag == "tr":
                assert visit_ctr[0] == N_VISITS, f"Expected {N_VISITS} visits, got {visit_ctr[0]}"
                print(f"  [SPEC7D HOOK OK] visits={visit_ctr[0]}, hidden_dim={rec_buf[0].shape[-1]}", flush=True)
            arr_idx = mx.array(pt_idxs)
            arrs = [rec_buf[v].astype(mx.float32)[arr_idx] for v in range(N_VISITS)]
            mx.eval(*arrs)
            finite = True
            np_arrs = []
            for a in arrs:
                na = np.asarray(a, dtype=np.float32)
                if not np.isfinite(na).all():
                    finite = False
                    break
                np_arrs.append(na.astype(np.float16))
            rec_buf.clear()
            if not finite:
                ok_flags.append(False)
                cnts.append(0)
                continue
            for v in range(N_VISITS):
                pts_by_v[v].append(np_arrs[v])
            ok_flags.append(True)
            cnts.append(len(pt_idxs))
            if (ii + 1) % 100 == 0 or (ii + 1) == len(indices):
                print(f"  [SPEC7D {tag}] {ii+1}/{len(indices)} ok={sum(ok_flags)} ({time.time()-ts:.1f}s)", flush=True)
        stacked = np.stack([np.concatenate(pts_by_v[v], axis=0) for v in range(N_VISITS)], axis=0)  # (48, N_pts, D)
        return stacked, np.array(ok_flags, dtype=bool), np.array(cnts, dtype=np.int32)

    try:
        tr_48, tr_ok, tr_cnt = _run_indices(tr_rows, chosen_tr, "tr")
        ev_48, ev_ok, ev_cnt = _run_indices(ev_rows, ev_aligned, "ev")
    finally:
        for cls, orig in patched.items():
            cls.__call__ = orig
        del model, tok
        mx.clear_cache()
        gc.collect()

    tmp_p = out_npz.with_suffix(".tmp.npz")
    np.savez(
        tmp_p,
        tr_48=tr_48, tr_ok=tr_ok, tr_cnt=tr_cnt, chosen_tr=np.array(chosen_tr, dtype=np.int32),
        ev_48=ev_48, ev_ok=ev_ok, ev_cnt=ev_cnt, ev_aligned=np.array(ev_aligned, dtype=np.int32),
    )
    tmp_p.replace(out_npz)
    print(f"[SPEC7D:EXTRACT DONE] Saved {out_npz} ({out_npz.stat().st_size / 1e6:.1f} MB) in {time.time()-t0:.1f}s", flush=True)


def _fit_ridge_train_score_eval(X_tr: np.ndarray, Y_tr: np.ndarray, X_ev: np.ndarray, Y_ev: np.ndarray, tr_grps: list, ev_gids: np.ndarray, n_ev_groups: int):
    """Fit primal Ridge strictly on the 600 training passages (3-fold passage-grouped inner CV for alpha)
    and score strictly on the 380 evaluation passages, returning R2_frob & per-eval-group (g_sse, g_sst)."""
    Xtr = np.asarray(X_tr, dtype=np.float64)
    Ytr = np.asarray(Y_tr, dtype=np.float64)
    Xev = np.asarray(X_ev, dtype=np.float64)
    Yev = np.asarray(Y_ev, dtype=np.float64)
    _, D = Xtr.shape
    I_d = np.eye(D, dtype=np.float64)

    uniq_g = sorted(set(tr_grps))
    g_f = {g: (i % 3) for i, g in enumerate(uniq_g)}
    in_f = np.array([g_f[g] for g in tr_grps], dtype=np.int32)
    sse_by_a = np.zeros(len(ALPHAS), dtype=np.float64)
    for kf in (0, 1, 2):
        m1 = in_f != kf
        m2 = in_f == kf
        mx1, my1 = Xtr[m1].mean(0, keepdims=True), Ytr[m1].mean(0, keepdims=True)
        Xc1, Yc1 = Xtr[m1] - mx1, Ytr[m1] - my1
        XtX1, XtY1 = Xc1.T @ Xc1, Xc1.T @ Yc1
        Xv1, Yv1 = Xtr[m2] - mx1, Ytr[m2]
        for ai, a in enumerate(ALPHAS):
            W1 = np.linalg.solve(XtX1 + a * I_d, XtY1)
            sse_by_a[ai] += float(np.sum((Yv1 - (my1 + Xv1 @ W1)) ** 2))
    best_a = ALPHAS[int(np.argmin(sse_by_a))]
    mx, my = Xtr.mean(0, keepdims=True), Ytr.mean(0, keepdims=True)
    Xc, Yc = Xtr - mx, Ytr - my
    W = np.linalg.solve(Xc.T @ Xc + best_a * I_d, Xc.T @ Yc)
    pred = my + (Xev - mx) @ W

    mu_y = Yev.mean(0, keepdims=True)
    sse_pt = np.sum((Yev - pred) ** 2, axis=1)
    sst_pt = np.sum((Yev - mu_y) ** 2, axis=1)
    r2 = 1.0 - float(sse_pt.sum()) / max(1e-12, float(sst_pt.sum()))
    return {
        "r2_frob": round(r2, 5),
        "chosen_alpha": best_a,
        "g_sse": np.bincount(ev_gids, weights=sse_pt, minlength=n_ev_groups),
        "g_sst": np.bincount(ev_gids, weights=sst_pt, minlength=n_ev_groups),
    }


def _boot_diff_r2(stat_a: dict, stat_b: dict, n_groups: int, seed: int, n_boot: int = 10000):
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n_groups, size=(n_boot, n_groups))
    r2_a = 1.0 - stat_a["g_sse"][idx].sum(axis=1) / np.maximum(1e-12, stat_a["g_sst"][idx].sum(axis=1))
    r2_b = 1.0 - stat_b["g_sse"][idx].sum(axis=1) / np.maximum(1e-12, stat_b["g_sst"][idx].sum(axis=1))
    diff = r2_a - r2_b
    lo, hi = np.percentile(diff, [2.5, 97.5])
    obs = stat_a["r2_frob"] - stat_b["r2_frob"]
    return {
        "delta_r2_frob": round(float(obs), 5),
        "ci95": [round(float(lo), 5), round(float(hi), 5)],
        "excludes_zero": bool(lo > 0.0 or hi < 0.0),
    }


def score_inkling_48_visits_cpu(cache_dir: Path, out_json: Path):
    """CPU scoring of all 48 Inkling visits against all 6 ladder depths of llama31_8b and mistral7b (both directions)."""
    t0 = time.time()
    tr_rows, ev_rows, chosen_tr, ev_aligned, meta = build_subset_manifest()
    ink_d = np.load(cache_dir / "inkling2_mini_48visits_wm600_ev380.npz")
    assert np.array_equal(ink_d["chosen_tr"], np.array(chosen_tr, dtype=np.int32))
    assert np.array_equal(ink_d["ev_aligned"], np.array(ev_aligned, dtype=np.int32))
    tr_ok_sub = ink_d["tr_ok"].astype(bool)
    ev_ok_sub = ink_d["ev_ok"].astype(bool)

    tr_keep_full = np.zeros(len(tr_rows), dtype=bool)
    for ii, ridx in enumerate(chosen_tr):
        if tr_ok_sub[ii]:
            tr_keep_full[ridx] = True
    ev_keep_full = np.zeros(len(ev_rows), dtype=bool)
    for ii, ridx in enumerate(ev_aligned):
        if ev_ok_sub[ii]:
            ev_keep_full[ridx] = True

    tr_grps = []
    for i in range(len(tr_rows)):
        if tr_keep_full[i]:
            tr_grps.extend([str(tr_rows[i]["id"])] * len(tr_rows[i]["segs"]))
    ev_grps = []
    for i in range(len(ev_rows)):
        if ev_keep_full[i]:
            ev_grps.extend([str(ev_rows[i]["id"])] * len(ev_rows[i]["segs"]))
    uniq_ev_g = sorted(set(ev_grps))
    ev_g2i = {g: i for i, g in enumerate(uniq_ev_g)}
    ev_gids = np.array([ev_g2i[g] for g in ev_grps], dtype=np.int32)
    n_ev_groups = len(uniq_ev_g)

    # Slice Inkling 48 visits (only kept passages) and fit train-only k=256 PCA for every visit 0..47
    ink_tr_all = ink_d["tr_48"]
    ink_ev_all = ink_d["ev_48"]
    assert ink_tr_all.shape[1] == len(tr_grps) and ink_ev_all.shape[1] == len(ev_grps), (
        f"Point count mismatch: ink_tr={ink_tr_all.shape} vs {len(tr_grps)}, ink_ev={ink_ev_all.shape} vs {len(ev_grps)}"
    )
    print(f"[SPEC7D:SCORE] Aligned points: tr={len(tr_grps)} ({int(tr_keep_full.sum())} pass), ev={len(ev_grps)} ({n_ev_groups} pass)", flush=True)

    Z_ink_tr, Z_ink_ev, var_ink = {}, {}, {}
    for v in range(N_VISITS):
        ztr, zev, ve = cl.pca_project(ink_tr_all[v].astype(np.float64), ink_ev_all[v].astype(np.float64), d_out=K_DIM)
        Z_ink_tr[v], Z_ink_ev[v], var_ink[v] = ztr, zev, round(float(ve), 5)

    raw_ref = {m: np.load(E264_DIR / "cache" / f"raw_world_myth_{m}.npz") for m in REF_MODELS}
    Z_ref_tr = {m: {} for m in REF_MODELS}
    Z_ref_ev = {m: {} for m in REF_MODELS}
    var_ref = {m: {} for m in REF_MODELS}
    for m in REF_MODELS:
        for dep in DEPTHS:
            Xtr = cl._slice_keep(raw_ref[m][f"tr_pts_{dep}"], raw_ref[m]["tr_cnt"], raw_ref[m]["tr_ok"], tr_keep_full)
            Xev = cl._slice_keep(raw_ref[m][f"ev_pts_{dep}"], raw_ref[m]["ev_cnt"], raw_ref[m]["ev_ok"], ev_keep_full)
            ztr, zev, ve = cl.pca_project(Xtr, Xev, d_out=K_DIM)
            Z_ref_tr[m][dep], Z_ref_ev[m][dep], var_ref[m][dep] = ztr, zev, round(float(ve), 5)

    by_depth = {}
    for dep in DEPTHS:
        td = time.time()
        # Family mutual agreement (llama31_8b <-> mistral7b) under IDENTICAL train-600 -> eval-380 protocol!
        st_l2m = _fit_ridge_train_score_eval(Z_ref_tr["llama31_8b"][dep], Z_ref_tr["mistral7b"][dep], Z_ref_ev["llama31_8b"][dep], Z_ref_ev["mistral7b"][dep], tr_grps, ev_gids, n_ev_groups)
        st_m2l = _fit_ridge_train_score_eval(Z_ref_tr["mistral7b"][dep], Z_ref_tr["llama31_8b"][dep], Z_ref_ev["mistral7b"][dep], Z_ref_ev["llama31_8b"][dep], tr_grps, ev_gids, n_ev_groups)
        fam_mut = round(0.5 * (st_l2m["r2_frob"] + st_m2l["r2_frob"]), 5)

        prior_v = PRIOR_INKLING_VISIT[dep]
        by_ref = {}
        for m in REF_MODELS:
            ink_to_m_curve, m_to_ink_curve, sym_curve = [], [], []
            stats_i2m, stats_m2i = {}, {}
            for v in range(N_VISITS):
                s_i2m = _fit_ridge_train_score_eval(Z_ink_tr[v], Z_ref_tr[m][dep], Z_ink_ev[v], Z_ref_ev[m][dep], tr_grps, ev_gids, n_ev_groups)
                s_m2i = _fit_ridge_train_score_eval(Z_ref_tr[m][dep], Z_ink_tr[v], Z_ref_ev[m][dep], Z_ink_ev[v], tr_grps, ev_gids, n_ev_groups)
                stats_i2m[v] = s_i2m
                stats_m2i[v] = s_m2i
                ink_to_m_curve.append(s_i2m["r2_frob"])
                m_to_ink_curve.append(s_m2i["r2_frob"])
                sym_curve.append(round(0.5 * (s_i2m["r2_frob"] + s_m2i["r2_frob"]), 5))

            best_v_i2m = int(np.argmax(ink_to_m_curve))
            best_v_m2i = int(np.argmax(m_to_ink_curve))
            best_v_sym = int(np.argmax(sym_curve))
            # Compare against family mutual baseline in each direction (`other_ref -> m` for `ink -> m`, `m -> other_ref` for `m -> ink`)
            ref_in_st = st_m2l if m == "llama31_8b" else st_l2m
            ref_out_st = st_l2m if m == "llama31_8b" else st_m2l

            by_ref[m] = {
                "prior_used_visit": prior_v,
                "prior_visit_r2": {
                    "inkling_to_ref": ink_to_m_curve[prior_v],
                    "ref_to_inkling": m_to_ink_curve[prior_v],
                    "symmetric_mean": sym_curve[prior_v],
                },
                "best_visit_inkling_to_ref": {
                    "visit": best_v_i2m,
                    "r2_frob": ink_to_m_curve[best_v_i2m],
                    "differs_from_prior": bool(best_v_i2m != prior_v),
                    "gain_over_prior_visit": _boot_diff_r2(stats_i2m[best_v_i2m], stats_i2m[prior_v], n_ev_groups, _det_seed(f"s7d|d{dep}|{m}|i2m-pr")),
                    "minus_family_peer_to_ref": _boot_diff_r2(stats_i2m[best_v_i2m], ref_in_st, n_ev_groups, _det_seed(f"s7d|d{dep}|{m}|i2m-fam")),
                    "within_0p05_of_family_mutual": bool(ink_to_m_curve[best_v_i2m] >= fam_mut - 0.05),
                },
                "best_visit_ref_to_inkling": {
                    "visit": best_v_m2i,
                    "r2_frob": m_to_ink_curve[best_v_m2i],
                    "differs_from_prior": bool(best_v_m2i != prior_v),
                    "gain_over_prior_visit": _boot_diff_r2(stats_m2i[best_v_m2i], stats_m2i[prior_v], n_ev_groups, _det_seed(f"s7d|d{dep}|{m}|m2i-pr")),
                    "minus_ref_to_family_peer": _boot_diff_r2(stats_m2i[best_v_m2i], ref_out_st, n_ev_groups, _det_seed(f"s7d|d{dep}|{m}|m2i-fam")),
                    "within_0p05_of_family_mutual": bool(m_to_ink_curve[best_v_m2i] >= fam_mut - 0.05),
                },
                "best_visit_symmetric": {
                    "visit": best_v_sym,
                    "r2_frob": sym_curve[best_v_sym],
                    "differs_from_prior": bool(best_v_sym != prior_v),
                    "gap_vs_family_mutual": round(sym_curve[best_v_sym] - fam_mut, 5),
                    "within_0p05_of_family_mutual": bool(sym_curve[best_v_sym] >= fam_mut - 0.05),
                },
                "curve_48_inkling_to_ref": ink_to_m_curve,
                "curve_48_ref_to_inkling": m_to_ink_curve,
                "curve_48_symmetric_mean": sym_curve,
            }

        by_depth[f"depth_{dep}"] = {
            "depth_pct": dep,
            "prior_inkling_visit": prior_v,
            "family_mutual_agreement": {
                "llama31_to_mistral": st_l2m["r2_frob"],
                "mistral_to_llama31": st_m2l["r2_frob"],
                "mean_mutual_r2": fam_mut,
            },
            "by_ref_model": by_ref,
        }
        ll = by_ref["llama31_8b"]
        mi = by_ref["mistral7b"]
        print(
            f"  [SPEC7D d={dep:2d}%] ({time.time()-td:.1f}s) fam_mut={fam_mut:.4f} (prior v={prior_v:2d}) | "
            f"llama: best_i2m=v{ll['best_visit_inkling_to_ref']['visit']:02d}({ll['best_visit_inkling_to_ref']['r2_frob']:.4f}) "
            f"best_m2i=v{ll['best_visit_ref_to_inkling']['visit']:02d}({ll['best_visit_ref_to_inkling']['r2_frob']:.4f}) "
            f"sym=v{ll['best_visit_symmetric']['visit']:02d}({ll['best_visit_symmetric']['r2_frob']:.4f}) | "
            f"mistral: sym=v{mi['best_visit_symmetric']['visit']:02d}({mi['best_visit_symmetric']['r2_frob']:.4f})",
            flush=True,
        )

    report = {
        "status": "EXPLORATORY_UNREGISTERED",
        "exploratory_only": True,
        "test": "SPEC7D_INKLING_48_VISIT_DEPTH_MAPPING_CHECK",
        "recorded_prior_depth_mapping": {
            "formula": "round(d * 47) of 48 logical visits (6 prelude [0..5] + 12 x 3 loop [6..41] + 6 post [42..47])",
            "by_depth_pct": {str(d): v for d, v in PRIOR_INKLING_VISIT.items()},
        },
        "subset_manifest": meta,
        "protocol": {
            "k_dim": K_DIM,
            "n_visits": N_VISITS,
            "depths": list(DEPTHS),
            "ref_models": list(REF_MODELS),
            "ridge_grid": ALPHAS,
            "fit_on_train_600_score_on_eval_380": True,
            "n_train_pts": len(tr_grps),
            "n_eval_pts": len(ev_grps),
            "n_eval_passages": n_ev_groups,
        },
        "train_var_retained_256": {
            "inkling2_mini_by_visit": {str(v): var_ink[v] for v in range(N_VISITS)},
            "ref_models_by_depth": {m: {str(d): var_ref[m][d] for d in DEPTHS} for m in REF_MODELS},
        },
        "pre_stated_questions": {
            "a": "At each family depth, which Inkling visit matches best, and does it differ from the visit used so far (7/14/24/33/40/42)?",
            "b": "At its best-matching visit, is Inkling within 0.05 R2 of the family's mutual agreement (llama31_8b <-> mistral7b)?",
            "reading": (
                "If (b) is yes, Inkling's outlier status in Spec 7 is a depth-mapping artefact and the ladders are "
                "re-reported with the matched visits as a labelled sensitivity. If no, the looped model differs at every depth."
            ),
        },
        "by_depth": by_depth,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report, indent=2))
    print(f"\n[SPEC7D DONE] Saved {out_json} in {report['elapsed_sec']}s", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=("extract", "score"), required=True)
    ap.add_argument("--cache-dir", type=Path, default=SYS_ROOT / "exp_spec7d_inkling48_cache")
    ap.add_argument("--out-json", type=Path, default=JPL_V4 / "exploratory_spec7d_inkling_48visit_depth_map_report.json")
    args = ap.parse_args()
    if args.phase == "extract":
        extract_inkling_48_visits_mlx(args.cache_dir)
    else:
        score_inkling_48_visits_cpu(args.cache_dir, args.out_json)


if __name__ == "__main__":
    main()
