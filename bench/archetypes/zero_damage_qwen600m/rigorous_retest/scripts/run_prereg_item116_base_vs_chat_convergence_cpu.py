#!/usr/bin/env python3
"""
Pre-Registered Item 116 — Convergence Before vs. After Post-Training (PRIMARY, CPU Scoring).

STATUS: PRIMARY PRE-REGISTERED COMPARISON (Referee Note Item 116; committed BEFORE any Wave B1/B2 GPU
states exist or are scored; forward passes ONLY, single stack & precision = PyTorch 2.15.0 + transformers
5.22.2 BF16 CUDA, exact Sec. 4.1 passages & PUNCT read points, raw text input, native BOS per Item 84f/85,
zero training, zero paper edits).

Author's Pre-Stated Hypothesis (Item 116a, two-sided):
  - Hypothesis: Cross-lab models are MORE similar as base checkpoints than as chat-tuned checkpoints (D > 0).
  - Stated alternative: Post-training toward a shared assistant role makes them MORE similar (D < 0).

Protocol (Item 116b-116h):
  - Models (116b): Every family in Item 111a that has both versions (`gemma4_31b`, `gemma4_e4b` [Google];
    `qwen35_9b`, `qwen3_06b` [Alibaba/Qwen]; `mistral7b` [Mistral]; `olmo3_7b` [AllenAI]).
    Cross-lab pairs ONLY enter the primary test (`13` cross-lab pairs across the 4 labs); same-lab pairs
    (`gemma4_31b vs gemma4_e4b`, `qwen35_9b vs qwen3_06b`) are reported separately.
  - Measure per pair (i, j) and depth d in {15, 30, 50, 70, 85, 90}% (116c):
      `D_ij(d) = sim(base_i, base_j) - sim(chat_i, chat_j)`
      * PRIMARY sim: held-out Procrustes R^2_frob in each model's train-fitted top-256, averaged over BOTH
        directions `(i->j, j->i)`, exact Sec. 4.1 2-fold domain-stratified group-aware CV (`seed=2288`).
      * SECONDARY sim 1: Debiased linear CKA at FULL WIDTH (Song et al. 2012 / Kornblith et al. 2019
        unbiased HSIC estimator, zero fitted map!).
      * SECONDARY sim 2: Held-out 2-fold Ridge R^2_frob in top-256, averaged over both directions.
  - PRIMARY Statistic (116d):
      * Mean `D` over all cross-lab pairs, averaged over the 4 primary depths `30 / 50 / 70 / 85%`, with
        a 10,000-draw bootstrap that resamples the 400 Sec. 4.1 passage groups JOINTLY for all pairs!
      * Verdict: `"base more alike"` if 95% CI > 0, `"chat more alike"` if 95% CI < 0, else `"no difference"`.
      * Also reports count of cross-lab pairs with `D > 0`, full `15–90%` depth profile, and any sign change
        between mid (`30–50%`) and late (`85–90%`) depth.
  - Own-map movement (116e): For each family, `sim(base, chat)` by depth under all 3 measures.
  - Staging (116f): `allenai/Olmo-3-1025-7B` (Base), `Olmo-3-7B-Instruct-SFT`, `Olmo-3-7B-Instruct-DPO`,
    and `Olmo-3-7B-Instruct`, each vs. the other labs' BASE models, by depth.
  - Link to Item 113b (116g): Attaches base `gemma-4-31B` Item 65 & Item 52c summary when `--item113b-report`
    is present.
  - Secondary Size Ladders (116h, if states present): Gemma 4 (`E2B/E4B/12B/26B-A4B/31B`) & Qwen3.5
    (`0.8B/2B/4B/9B/35B-A3B`) cross-lab `D` vs. model size.
"""
import argparse
from collections import defaultdict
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
REPO_ARCH = REPO_ROOT / "bench" / "archetypes"

for _p in (str(REPO_ARCH), str(REPO_ARCH / "fluent"), str(SCRIPT_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import plato_data as PD  # noqa: E402

DEPTHS_6 = (15, 30, 50, 70, 85, 90)
PRIMARY_DEPTHS_4 = (30, 50, 70, 85)
RIDGE_GRID = (0.1, 1.0, 10.0, 100.0, 1000.0, 10000.0)

FAMILIES_116 = (
    ("gemma4_31b", "google", "gemma4_31b_base", "gemma4_31b"),
    ("gemma4_e4b", "google", "gemma4_e4b_base", "gemma4_e4b"),
    ("qwen35_9b",  "qwen",   "qwen35_9b_base",  "qwen35_9b"),
    ("qwen3_06b",  "qwen",   "qwen3_06b_base",  "qwen3_06b"),
    ("mistral7b",  "mistral","mistral7b_base",  "mistral7b"),
    ("olmo3_7b",   "allenai","olmo3_7b_base",   "olmo3_7b"),
)

OLMO3_STAGES = (
    ("olmo3_base", "olmo3_7b_base"),
    ("olmo3_sft",  "olmo3_7b_sft"),
    ("olmo3_dpo",  "olmo3_7b_dpo"),
    ("olmo3_inst", "olmo3_7b"),
)


def _det_seed(tag: str) -> int:
    return int(zlib.crc32(tag.encode("utf-8")) & 0x7FFFFFFF)


def _slice_pts_keep(pts: np.ndarray, cnts: np.ndarray, ok: np.ndarray, keep_mask: np.ndarray) -> np.ndarray:
    out = []
    pos = 0
    for i in range(len(ok)):
        if ok[i]:
            c = int(cnts[i])
            if keep_mask[i]:
                out.append(pts[pos : pos + c])
            pos += c
    return np.concatenate(out, axis=0).astype(np.float64)


def _make_sec41_folds(group_ids: list, domains: list):
    dom_groups = defaultdict(list)
    seen_g = set()
    for g, d in zip(group_ids, domains):
        if g not in seen_g:
            seen_g.add(g)
            dom_groups[d].append(g)
    g_fold = {}
    rng = random.Random(2288)
    for d in sorted(dom_groups):
        gs = list(dom_groups[d])
        rng.shuffle(gs)
        half = len(gs) // 2
        for i, g in enumerate(gs):
            g_fold[g] = 0 if i < half else 1
    folds = np.array([g_fold[g] for g in group_ids], dtype=np.int32)
    uniq_g = sorted(set(group_ids))
    g2i = {g: i for i, g in enumerate(uniq_g)}
    gids = np.array([g2i[g] for g in group_ids], dtype=np.int32)
    return folds, gids, len(uniq_g)


def _procrustes_dir_errors(src_ev: np.ndarray, tgt_ev: np.ndarray, folds: np.ndarray, gids: np.ndarray, ng: int):
    pred = np.empty_like(tgt_ev, dtype=np.float64)
    for tf in (0, 1):
        mt, me = folds != tf, folds == tf
        p = PD.fit_procrustes_map(src_ev[mt], tgt_ev[mt])
        pred[me] = PD.apply_procrustes_map(src_ev[me], p)
    mu = tgt_ev.mean(axis=0, keepdims=True)
    g_sse = np.bincount(gids, weights=np.sum((tgt_ev - pred) ** 2, axis=1), minlength=ng).astype(np.float64)
    g_sst = np.bincount(gids, weights=np.sum((tgt_ev - mu) ** 2, axis=1), minlength=ng).astype(np.float64)
    return g_sse, g_sst


def _ridge_dir_errors(src_ev: np.ndarray, tgt_ev: np.ndarray, folds: np.ndarray, gids: np.ndarray, ng: int):
    """2-fold group-aware Ridge (alpha chosen on train fold via inner split) returning per-group (g_sse, g_sst)."""
    pred = np.empty_like(tgt_ev, dtype=np.float64)
    for tf in (0, 1):
        mt, me = folds != tf, folds == tf
        Xtr, Ytr = src_ev[mt], tgt_ev[mt]
        mx, my = Xtr.mean(0, keepdims=True), Ytr.mean(0, keepdims=True)
        Xc, Yc = Xtr - mx, Ytr - my
        # Inner 2-fold on train fold for alpha selection
        n_tr = len(Xtr)
        h = n_tr // 2
        best_a, best_r2 = 100.0, -1e9
        for a in RIDGE_GRID:
            W_i = np.linalg.solve(Xc[:h].T @ Xc[:h] + float(a) * np.eye(Xc.shape[1]), Xc[:h].T @ Yc[:h])
            pr_v = Xc[h:] @ W_i
            r2_v = 1.0 - float(np.sum((Yc[h:] - pr_v) ** 2)) / max(1e-12, float(np.sum(Yc[h:] ** 2)))
            if r2_v > best_r2:
                best_r2, best_a = r2_v, a
        W = np.linalg.solve(Xc.T @ Xc + float(best_a) * np.eye(Xc.shape[1]), Xc.T @ Yc)
        pred[me] = (src_ev[me] - mx) @ W + my
    mu = tgt_ev.mean(axis=0, keepdims=True)
    g_sse = np.bincount(gids, weights=np.sum((tgt_ev - pred) ** 2, axis=1), minlength=ng).astype(np.float64)
    g_sst = np.bincount(gids, weights=np.sum((tgt_ev - mu) ** 2, axis=1), minlength=ng).astype(np.float64)
    return g_sse, g_sst


def _debiased_hsic_from_gram(K: np.ndarray, L: np.ndarray) -> float:
    """Exact Song et al. (2012) / Kornblith et al. (2019) unbiased HSIC estimator from zero-diagonal Gram matrices."""
    n = K.shape[0]
    if n < 4:
        return 0.0
    Kt = K.copy()
    Lt = L.copy()
    np.fill_diagonal(Kt, 0.0)
    np.fill_diagonal(Lt, 0.0)
    t1 = float(np.sum(Kt * Lt))
    t2 = float(Kt.sum() * Lt.sum()) / float((n - 1) * (n - 2))
    t3 = 2.0 * float(np.dot(Kt.sum(axis=1), Lt.sum(axis=1))) / float(n - 2)
    return (t1 + t2 - t3) / float(n * (n - 3))


def _debiased_linear_cka(X: np.ndarray, Y: np.ndarray) -> float:
    """Debiased linear CKA at full width (no fitted map), computed on group-averaged or full eval matrices."""
    Xc = X.astype(np.float64) - X.mean(axis=0, keepdims=True)
    Yc = Y.astype(np.float64) - Y.mean(axis=0, keepdims=True)
    K = Xc @ Xc.T
    L = Yc @ Yc.T
    h_xy = _debiased_hsic_from_gram(K, L)
    h_xx = _debiased_hsic_from_gram(K, K)
    h_yy = _debiased_hsic_from_gram(L, L)
    den = np.sqrt(max(1e-18, h_xx * h_yy))
    return float(h_xy / den)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--states-dir", type=Path, required=True, help="Directory with BF16 sec41_states_*.npz")
    ap.add_argument("--plato-dir", type=Path, default=SYS_ROOT / "bench/archetypes/fluent/plato")
    ap.add_argument("--item113b-report", type=Path, default=JPL_V4 / "exploratory_item113b_base_gemma_shape_report.json")
    ap.add_argument("--out-json", type=Path, default=JPL_V4 / "prereg_item116_base_vs_chat_convergence_report.json")
    args = ap.parse_args()
    t0 = time.time()

    tr_rows = [json.loads(l) for l in open(args.plato_dir / "passages.jsonl", encoding="utf-8") if l.strip()]
    ev_rows = [json.loads(l) for l in open(args.plato_dir / "eval_passages.jsonl", encoding="utf-8") if l.strip()]

    avail_fams = []
    loaded = {}
    for fam, lab, mb, mc in FAMILIES_116:
        pb = args.states_dir / f"sec41_states_{mb}.npz"
        pc = args.states_dir / f"sec41_states_{mc}.npz"
        if pb.exists() and pc.exists():
            avail_fams.append((fam, lab, mb, mc))
            loaded[mb] = np.load(pb)
            loaded[mc] = np.load(pc)
    for _, mk in OLMO3_STAGES:
        pk = args.states_dir / f"sec41_states_{mk}.npz"
        if pk.exists() and mk not in loaded:
            loaded[mk] = np.load(pk)

    assert len(avail_fams) >= 2, f"Need >=2 base/chat families in {args.states_dir}, found {len(avail_fams)}"

    # Joint common intersection mask across all loaded Sec 4.1 models
    tr_keep = np.ones(len(tr_rows), dtype=bool)
    ev_keep = np.ones(len(ev_rows), dtype=bool)
    for mk, d in loaded.items():
        tr_keep &= d["tr_ok"].astype(bool)
        ev_keep &= d["ev_ok"].astype(bool)

    ev_gids_str, ev_doms = [], []
    for i, r in enumerate(ev_rows):
        if ev_keep[i]:
            ns = int(len(r["segs"]))
            ev_gids_str.extend([str(r["group_id"])] * ns)
            ev_doms.extend([str(r["domain"])] * ns)
    folds, gids, ng = _make_sec41_folds(ev_gids_str, ev_doms)

    cross_lab_pairs = []
    same_lab_pairs = []
    for i in range(len(avail_fams)):
        for j in range(i + 1, len(avail_fams)):
            if avail_fams[i][1] != avail_fams[j][1]:
                cross_lab_pairs.append((avail_fams[i], avail_fams[j]))
            else:
                same_lab_pairs.append((avail_fams[i], avail_fams[j]))

    # Store per-group SSE/SST for every cross-lab pair & depth so we can run the exact 10k JOINT group bootstrap!
    joint_proc_err = {}  # (pair_key, dep) -> (sse_b12, sst_b2, sse_b21, sst_b1, sse_c12, sst_c2, sse_c21, sst_c1)
    joint_ridge_err = {}
    by_depth = {}
    own_movement_116e = {f[0]: {} for f in avail_fams}
    olmo3_staging_116f = {}

    for dep in DEPTHS_6:
        dk = f"d{dep}"
        Z_ev = {}
        X_ev_full = {}
        for mk, d in loaded.items():
            Xtr = _slice_pts_keep(d[f"tr_pts_{dep}"], d["tr_cnt"], d["tr_ok"], tr_keep)
            Xev = _slice_pts_keep(d[f"ev_pts_{dep}"], d["ev_cnt"], d["ev_ok"], ev_keep)
            _, zev, _ = PD.pca_project(Xtr, Xev, d_out=256)
            Z_ev[mk] = zev
            X_ev_full[mk] = Xev

        def _score_pair_3measures(m1, m2):
            s12, t2 = _procrustes_dir_errors(Z_ev[m1], Z_ev[m2], folds, gids, ng)
            s21, t1 = _procrustes_dir_errors(Z_ev[m2], Z_ev[m1], folds, gids, ng)
            r_proc = 0.5 * ((1.0 - s12.sum() / max(1e-12, t2.sum())) + (1.0 - s21.sum() / max(1e-12, t1.sum())))

            rs12, rt2 = _ridge_dir_errors(Z_ev[m1], Z_ev[m2], folds, gids, ng)
            rs21, rt1 = _ridge_dir_errors(Z_ev[m2], Z_ev[m1], folds, gids, ng)
            r_ridge = 0.5 * ((1.0 - rs12.sum() / max(1e-12, rt2.sum())) + (1.0 - rs21.sum() / max(1e-12, rt1.sum())))

            # Debiased linear CKA at full width on the 400 group-mean vectors (exact 400x400 Gram matrix!)
            G1 = np.zeros((ng, X_ev_full[m1].shape[1]), dtype=np.float64)
            G2 = np.zeros((ng, X_ev_full[m2].shape[1]), dtype=np.float64)
            cnt_g = np.bincount(gids, minlength=ng).astype(np.float64)[:, None]
            np.add.at(G1, gids, X_ev_full[m1])
            np.add.at(G2, gids, X_ev_full[m2])
            cka = _debiased_linear_cka(G1 / np.maximum(1.0, cnt_g), G2 / np.maximum(1.0, cnt_g))
            return float(r_proc), float(cka), float(r_ridge), (s12, t2, s21, t1), (rs12, rt2, rs21, rt1)

        cl_out = {}
        sl_out = {}
        for ptype, plist, store in (("cross_lab", cross_lab_pairs, cl_out), ("same_lab", same_lab_pairs, sl_out)):
            for (f1, l1, b1, c1), (f2, l2, b2, c2) in plist:
                pkey = f"{f1}__vs__{f2}"
                pb, ck_b, rb, pe_b, re_b = _score_pair_3measures(b1, b2)
                pc, ck_c, rc, pe_c, re_c = _score_pair_3measures(c1, c2)
                if ptype == "cross_lab":
                    joint_proc_err[(pkey, dep)] = (pe_b, pe_c)
                    joint_ridge_err[(pkey, dep)] = (re_b, re_c)
                store[pkey] = {
                    "procrustes_top256": {"sim_base": round(pb, 5), "sim_chat": round(pc, 5), "D_base_minus_chat": round(pb - pc, 5)},
                    "debiased_linear_cka_full": {"sim_base": round(ck_b, 5), "sim_chat": round(ck_c, 5), "D_base_minus_chat": round(ck_b - ck_c, 5)},
                    "ridge_top256": {"sim_base": round(rb, 5), "sim_chat": round(rc, 5), "D_base_minus_chat": round(rb - rc, 5)},
                }

        # Own-map movement (116e): sim(base, chat)
        for fam, _, mb, mc in avail_fams:
            pr_bc, ck_bc, rg_bc, _, _ = _score_pair_3measures(mb, mc)
            own_movement_116e[fam][dk] = {
                "procrustes_top256": round(pr_bc, 5),
                "debiased_linear_cka_full": round(ck_bc, 5),
                "ridge_top256": round(rg_bc, 5),
            }

        # OLMo-3 staging (116f): Base, SFT, DPO, Instruct vs other labs' BASE models
        other_bases = [(fam, mb) for fam, lab, mb, _ in avail_fams if lab != "allenai"]
        stg_d = {}
        for sname, skey in OLMO3_STAGES:
            if skey not in Z_ev:
                continue
            vals_p, vals_c, vals_r = [], [], []
            by_ob = {}
            for ofam, ob_key in other_bases:
                vp, vc, vr, _, _ = _score_pair_3measures(skey, ob_key)
                vals_p.append(vp); vals_c.append(vc); vals_r.append(vr)
                by_ob[ofam] = {"procrustes": round(vp, 5), "cka": round(vc, 5), "ridge": round(vr, 5)}
            stg_d[sname] = {
                "mean_procrustes_vs_other_bases": round(float(np.mean(vals_p)), 5),
                "mean_cka_vs_other_bases": round(float(np.mean(vals_c)), 5),
                "mean_ridge_vs_other_bases": round(float(np.mean(vals_r)), 5),
                "by_other_base": by_ob,
            }
        olmo3_staging_116f[dk] = stg_d

        # Per-depth cross-lab summaries
        d_p = [v["procrustes_top256"]["D_base_minus_chat"] for v in cl_out.values()]
        d_c = [v["debiased_linear_cka_full"]["D_base_minus_chat"] for v in cl_out.values()]
        d_r = [v["ridge_top256"]["D_base_minus_chat"] for v in cl_out.values()]
        by_depth[dk] = {
            "n_cross_lab_pairs": len(cl_out),
            "mean_D_procrustes": round(float(np.mean(d_p)), 5),
            "n_pairs_D_gt_0_procrustes": int(sum(x > 0 for x in d_p)),
            "mean_D_cka": round(float(np.mean(d_c)), 5),
            "n_pairs_D_gt_0_cka": int(sum(x > 0 for x in d_c)),
            "mean_D_ridge": round(float(np.mean(d_r)), 5),
            "cross_lab_pairs": cl_out,
            "same_lab_pairs": sl_out,
        }
        print(f"  [116 {dk}] cross-lab mean D: proc={np.mean(d_p):+.5f} ({sum(x>0 for x in d_p)}/{len(d_p)} >0) | cka={np.mean(d_c):+.5f} | ridge={np.mean(d_r):+.5f}", flush=True)

    # ---- PRIMARY 116d: 10,000-draw JOINT 400-group bootstrap of mean D over cross-lab pairs & 30/50/70/85% ----
    rng_j = np.random.default_rng(1162026)
    n_boot = 10000
    boot_D_primary = np.zeros(n_boot, dtype=np.float64)
    boot_D_ridge = np.zeros(n_boot, dtype=np.float64)
    boot_D_by_dep = {d: np.zeros(n_boot, dtype=np.float64) for d in DEPTHS_6}

    pkeys_cl = [f"{a[0]}__vs__{b[0]}" for a, b in cross_lab_pairs]
    for st in range(0, n_boot, 1000):
        m = min(1000, n_boot - st)
        idx = rng_j.integers(0, ng, size=(m, ng))
        W = np.zeros((m, ng), dtype=np.float64)
        np.add.at(W, (np.arange(m)[:, None], idx), 1.0)
        for d in DEPTHS_6:
            acc_p = np.zeros(m, dtype=np.float64)
            acc_r = np.zeros(m, dtype=np.float64)
            for pk in pkeys_cl:
                (s12b, t2b, s21b, t1b), (s12c, t2c, s21c, t1c) = joint_proc_err[(pk, d)]
                rb = 0.5 * ((1.0 - (W @ s12b) / np.maximum(1e-12, W @ t2b)) + (1.0 - (W @ s21b) / np.maximum(1e-12, W @ t1b)))
                rc = 0.5 * ((1.0 - (W @ s12c) / np.maximum(1e-12, W @ t2c)) + (1.0 - (W @ s21c) / np.maximum(1e-12, W @ t1c)))
                acc_p += (rb - rc)
                (rs12b, rt2b, rs21b, rt1b), (rs12c, rt2c, rs21c, rt1c) = joint_ridge_err[(pk, d)]
                rrb = 0.5 * ((1.0 - (W @ rs12b) / np.maximum(1e-12, W @ rt2b)) + (1.0 - (W @ rs21b) / np.maximum(1e-12, W @ rt1b)))
                rrc = 0.5 * ((1.0 - (W @ rs12c) / np.maximum(1e-12, W @ rt2c)) + (1.0 - (W @ rs21c) / np.maximum(1e-12, W @ rt1c)))
                acc_r += (rrb - rrc)
            acc_p /= float(len(pkeys_cl))
            acc_r /= float(len(pkeys_cl))
            boot_D_by_dep[d][st : st + m] = acc_p
            if d in PRIMARY_DEPTHS_4:
                boot_D_primary[st : st + m] += acc_p / 4.0
                boot_D_ridge[st : st + m] += acc_r / 4.0

    obs_D_prim = float(np.mean([by_depth[f"d{d}"]["mean_D_procrustes"] for d in PRIMARY_DEPTHS_4]))
    lo_p, hi_p = np.percentile(boot_D_primary, [2.5, 97.5])
    if lo_p > 0.0:
        verdict_116d = "base more alike"
    elif hi_p < 0.0:
        verdict_116d = "chat more alike"
    else:
        verdict_116d = "no difference"

    obs_D_rid = float(np.mean([by_depth[f"d{d}"]["mean_D_ridge"] for d in PRIMARY_DEPTHS_4]))
    lo_r, hi_r = np.percentile(boot_D_ridge, [2.5, 97.5])
    depth_cis = {}
    for d in DEPTHS_6:
        ld, hd = np.percentile(boot_D_by_dep[d], [2.5, 97.5])
        depth_cis[f"d{d}"] = {"mean_D": by_depth[f"d{d}"]["mean_D_procrustes"], "ci95": [round(float(ld), 5), round(float(hd), 5)]}

    mid_sign = float(np.mean([by_depth["d30"]["mean_D_procrustes"], by_depth["d50"]["mean_D_procrustes"]]))
    late_sign = float(np.mean([by_depth["d85"]["mean_D_procrustes"], by_depth["d90"]["mean_D_procrustes"]]))
    sign_change_mid_to_late = bool((mid_sign > 0) != (late_sign > 0))

    link_113b = None
    if args.item113b_report.exists():
        r113 = json.loads(args.item113b_report.read_text(encoding="utf-8"))
        link_113b = r113.get("base_gemma4_31b", {}).get("summary_50_90")

    findings = [
        (
            f"Item 116d PRIMARY (mean D = sim(base)-sim(chat) across {len(pkeys_cl)} cross-lab pairs, averaged over 30/50/70/85%, "
            f"Procrustes top-256, 10k joint 400-group boot): obs = {obs_D_prim:+.5f}, 95% CI [{lo_p:+.5f}, {hi_p:+.5f}] -> "
            f'verdict = "{verdict_116d}" (Ridge secondary: {obs_D_rid:+.5f} [{lo_r:+.5f}, {hi_r:+.5f}]; '
            f"mid 30-50%={mid_sign:+.5f}, late 85-90%={late_sign:+.5f}, sign_change={sign_change_mid_to_late})."
        )
    ]

    report = {
        "status": "COMPLETE",
        "primary_preregistered": True,
        "item": "Item 116 — Convergence Before vs. After Post-Training (PRIMARY Cross-Lab D_ij, Own-Map Movement, OLMo-3 Staging)",
        "stack_and_precision": "PyTorch 2.15.0 + transformers 5.22.2 BF16 CUDA, raw text input, native BOS (Item 84f/85)",
        "n_families": len(avail_fams),
        "n_cross_lab_pairs": len(cross_lab_pairs),
        "n_same_lab_pairs": len(same_lab_pairs),
        "n_eval_groups": int(ng),
        "primary_116d": {
            "mean_D_30_50_70_85_procrustes": round(obs_D_prim, 5),
            "ci95_joint_10k_boot": [round(float(lo_p), 5), round(float(hi_p), 5)],
            "verdict": verdict_116d,
            "secondary_mean_D_30_50_70_85_ridge": round(obs_D_rid, 5),
            "secondary_ci95_ridge": [round(float(lo_r), 5), round(float(hi_r), 5)],
            "per_depth_procrustes_joint_boot": depth_cis,
            "mid_30_50_mean_D": round(mid_sign, 5),
            "late_85_90_mean_D": round(late_sign, 5),
            "sign_change_mid_to_late": sign_change_mid_to_late,
        },
        "by_depth_116c": by_depth,
        "own_map_movement_116e": own_movement_116e,
        "olmo3_staging_vs_other_bases_116f": olmo3_staging_116f,
        "link_to_item113b_116g": link_113b,
        "findings_dynamic_item99": findings,
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "elapsed_sec": round(time.time() - t0, 2),
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"[ITEM116 DONE] obs_D={obs_D_prim:+.5f} [{lo_p:+.5f}, {hi_p:+.5f}] verdict={verdict_116d!r} saved -> {args.out_json} in {report['elapsed_sec']}s", flush=True)


if __name__ == "__main__":
    main()
