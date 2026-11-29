"""Exploratory Spec 7b — Truncation Check for Outliers (k=512, 1024) + Student Row/Column Kinship Matrix (CPU).

STATUS: EXPLORATORY_UNREGISTERED (Referee note on f8c68cc & 9d751fa, Item 4; dated pre-run amendment committed
BEFORE running; CPU-only on cached states; queued after Spec 4c and before Spec 6).

Two parts:
  4a. Truncation check for the outliers (`gemma4_31b`, `inkling2_mini`):
      - Repeats the full 7x7 Ridge R2_frob kinship matrix at `k in {256, 512, 1024}` (256 included for exact
        parity with Spec 7) at depths `30, 70, 90%`, on BOTH corpora (`exp267_code` & `exp264_world_myth`),
        exact same `seed-2588` 2-fold group-aware CV and primal Ridge alpha grid.
      - Reports `within_text_only_vs_across`, `within_image_text_vs_across` (side by side), `gemma4_31b` &
        `inkling2_mini` incoming/outgoing mean R2 & ranges, and train-PCA variance retained at each `k`.
      - Pre-stated question: Does `gemma4_31b`'s outlier status shrink as `k` grows, i.e., is it a `k = 256`
        truncation artefact?
  4b. Student row and column (`Qwen3-0.6B` blocks `6, 8, 14` vs. 5 teachers at depths `22, 30, 50%`):
      - On `world_myth` (`2,750` eval pts) and `formal_logic` (`1,983` eval pts) using cached states from
        Spec 5a / Test S (`spec5_student_states_6_8_14.npz` + `raw_*_d22_*` / `raw_world_myth_*` / `raw_logic_jung_*`).
      - Computes the full 6x6 matrix (student + 5 teachers), highlighting the student ROW (`student -> teacher`)
        and student COLUMN (`teacher -> student`) at `k = 256` (primary, matching Spec 7) and `k = 512, 1024`.
      - Pre-stated question: Which teachers does the student resemble most, and are `gemma4_31b` and
        `inkling2_mini` outliers for the student too?
"""
import gc
import json
import os
from pathlib import Path
import sys
import time
import zlib

import numpy as np
from transformers import AutoTokenizer

SCRIPT_DIR = Path(__file__).resolve().parent
RIG_DIR = SCRIPT_DIR.parent
JPL_V4 = RIG_DIR / "v4_reasoning_unlock"
REPO_ROOT = SCRIPT_DIR.parents[4]
SYS_ROOT = Path(os.environ.get("SYSTEMONE_ROOT", str(REPO_ROOT.parent)))
E258_DIR = SYS_ROOT / "exp258_code_lattice"
E261_DIR = SYS_ROOT / "exp261_whole_model"
E264_DIR = SYS_ROOT / "exp264_world_myth_jung"
E266_DIR = SYS_ROOT / "exp266_formal_logic"
E267_DIR = SYS_ROOT / "exp267_code_5fam_6depth"

for p in (str(SCRIPT_DIR), str(E258_DIR), str(E264_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

import extract_and_align_code_lattice as cl  # noqa: E402
import extract_world_myth_5fam_mlx as e264  # noqa: E402
import run_unified_ridge_procrustes_ladder_cpu as ul  # noqa: E402

ALL_7 = ("gemma4_31b", "qwen38_27b", "inkling2_mini", "llama31_8b", "mistral7b", "phi4_mini", "olmo3_7b")
TEACHERS_5 = ("gemma4_31b", "qwen38_27b", "inkling2_mini", "llama31_8b", "mistral7b")
TEXT_ONLY_4 = ("llama31_8b", "mistral7b", "phi4_mini", "olmo3_7b")
IMAGE_TEXT_3 = ("gemma4_31b", "qwen38_27b", "inkling2_mini")
DEPTHS_4A = (30, 70, 90)
KS_4A = (256, 512, 1024)
DEPTHS_4B = (22, 30, 50)
DEPTH_TO_BLOCK = {22: 6, 30: 8, 50: 14}
KS_4B = (256, 512, 1024)
ALPHAS = list(ul.ALPHAS)


def det_seed(tag: str) -> int:
    return int(zlib.crc32(tag.encode("utf-8")) & 0x7FFFFFFF)


def _primal_ridge_2fold_oof(X: np.ndarray, Y: np.ndarray, folds: np.ndarray, grps: list, g_ids: np.ndarray, n_groups: int) -> dict:
    """Exact primal Ridge 2-fold OOF with 3-fold group-aware inner CV (mathematically identical to dual Gram Ridge)."""
    X64 = np.asarray(X, dtype=np.float64)
    Y64 = np.asarray(Y, dtype=np.float64)
    _, D = X64.shape
    I_d = np.eye(D, dtype=np.float64)
    pred_all = np.zeros_like(Y64)
    for tf in (0, 1):
        tr, te = folds != tf, folds == tf
        tr_idx = np.flatnonzero(tr)
        uniq_tr_g = sorted({grps[i] for i in tr_idx})
        g_in_f = {g: (ii % 3) for ii, g in enumerate(uniq_tr_g)}
        in_f = np.array([g_in_f[grps[i]] for i in tr_idx], dtype=np.int32)
        sse_by_a = np.zeros(len(ALPHAS), dtype=np.float64)
        for kf in (0, 1, 2):
            i1 = tr_idx[in_f != kf]
            i2 = tr_idx[in_f == kf]
            if len(i1) == 0 or len(i2) == 0:
                continue
            mx1, my1 = X64[i1].mean(0, keepdims=True), Y64[i1].mean(0, keepdims=True)
            Xc1, Yc1 = X64[i1] - mx1, Y64[i1] - my1
            XtX1, XtY1 = Xc1.T @ Xc1, Xc1.T @ Yc1
            Xv1, Yv1 = X64[i2] - mx1, Y64[i2]
            for ai, a in enumerate(ALPHAS):
                W1 = np.linalg.solve(XtX1 + float(a) * I_d, XtY1)
                sse_by_a[ai] += float(np.sum((Yv1 - (my1 + Xv1 @ W1)) ** 2))
        best_a = ALPHAS[int(np.argmin(sse_by_a))]
        mx, my = X64[tr].mean(0, keepdims=True), Y64[tr].mean(0, keepdims=True)
        Xc, Yc = X64[tr] - mx, Y64[tr] - my
        W = np.linalg.solve(Xc.T @ Xc + float(best_a) * I_d, Xc.T @ Yc)
        pred_all[te] = my + (X64[te] - mx) @ W

    mu_y = Y64.mean(0, keepdims=True)
    sse_pt = np.sum((Y64 - pred_all) ** 2, axis=1)
    sst_pt = np.sum((Y64 - mu_y) ** 2, axis=1)
    r2 = 1.0 - float(sse_pt.sum()) / max(1e-12, float(sst_pt.sum()))
    g_sse = np.bincount(g_ids, weights=sse_pt, minlength=n_groups)
    g_sst = np.bincount(g_ids, weights=sst_pt, minlength=n_groups)
    return {"r2_frob": round(r2, 5), "g_sse": g_sse, "g_sst": g_sst}


def _pair_r2_boot(pairs_a: list, pairs_b: list, pair_stats: dict, n_groups: int, seed: int, n_boot: int = 10000) -> dict:
    """Exact 10k paired group-bootstrap 95% CI on mean(R2_pairs_a) - mean(R2_pairs_b)."""
    obs_a = float(np.mean([pair_stats[p]["r2_frob"] for p in pairs_a]))
    obs_b = float(np.mean([pair_stats[p]["r2_frob"] for p in pairs_b]))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n_groups, size=(n_boot, n_groups))

    def _boot_mean(plist):
        acc = np.zeros(n_boot, dtype=np.float64)
        for p in plist:
            sse = pair_stats[p]["g_sse"][idx].sum(axis=1)
            sst = np.maximum(1e-12, pair_stats[p]["g_sst"][idx].sum(axis=1))
            acc += (1.0 - sse / sst)
        return acc / float(len(plist))

    diffs = _boot_mean(pairs_a) - _boot_mean(pairs_b)
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return {
        "n_pairs_a": len(pairs_a),
        "n_pairs_b": len(pairs_b),
        "mean_a": round(obs_a, 5),
        "mean_b": round(obs_b, 5),
        "diff_a_minus_b": round(obs_a - obs_b, 5),
        "ci95": [round(float(lo), 5), round(float(hi), 5)],
        "excludes_zero": bool(lo > 0.0 or hi < 0.0),
    }


def _pca_multi_k(Xtr: np.ndarray, Xev: np.ndarray, ks: tuple):
    """Single eigen-decomposition returning RMS-normalized PCA projections & train variance retained for all `k in ks`."""
    Xtr64 = np.asarray(Xtr, dtype=np.float64)
    Xev64 = np.asarray(Xev, dtype=np.float64)
    mu = Xtr64.mean(axis=0, keepdims=True)
    Xc = Xtr64 - mu
    Xev_c = Xev64 - mu
    cov = (Xc.T @ Xc) / float(len(Xc))
    vals, vecs = np.linalg.eigh(cov)
    order = np.argsort(vals)[::-1]
    vals = np.maximum(0.0, vals[order])
    vecs = vecs[:, order]
    tot_v = max(1e-12, float(vals.sum()))
    z_by_k = {}
    var_by_k = {}
    for k in ks:
        kk = min(int(k), vecs.shape[1])
        V = vecs[:, :kk]
        Ztr = Xc @ V
        rms = max(1e-12, float(np.sqrt(np.mean(Ztr ** 2))))
        z_by_k[k] = (Xev_c @ V) / rms
        var_by_k[k] = round(float(vals[:kk].sum() / tot_v), 5)
    return z_by_k, var_by_k


def run_part_4a(tok):
    """Item 4a: 7x7 kinship matrix at k = 256, 512, 1024 at depths 30, 70, 90% on Code and World Myth."""
    q_enc = lambda s: tok.encode(s, add_special_tokens=False)
    within_text_12 = [(s, t) for s in TEXT_ONLY_4 for t in TEXT_ONLY_4 if s != t]
    within_mm_6 = [(s, t) for s in IMAGE_TEXT_3 for t in IMAGE_TEXT_3 if s != t]
    across_all_24 = [(s, t) for s in TEXT_ONLY_4 for t in IMAGE_TEXT_3] + [(s, t) for s in IMAGE_TEXT_3 for t in TEXT_ONLY_4]

    out_4a = {}
    corpora = [
        (
            "exp267_code_5fam_6depth", E267_DIR / "cache", "raw_code5f",
            E261_DIR / "code_train_ast_dense.jsonl", E261_DIR / "code_eval_ast_dense.jsonl",
            E267_DIR / "targets_code_5fam_6depth_gcca_gpa.npz", None,
        ),
        (
            "exp264_world_myth_5fam_6depth", E264_DIR / "cache", "raw_world_myth",
            E264_DIR / "data" / "world_myth_train.jsonl", E264_DIR / "data" / "world_myth_eval.jsonl",
            E264_DIR / "targets_world_myth_5fam_gcca_gpa.npz",
            lambda rs: e264.stratify_balanced(rs, per_work=100),
        ),
    ]
    for ds_name, raw_dir, raw_pfx, tr_p, ev_p, d_pack_p, strat_fn in corpora:
        t0 = time.time()
        d_pack = dict(np.load(d_pack_p, allow_pickle=True))
        grps = [str(x) for x in d_pack["ev_pt_groups"].tolist()]
        folds, uniq, g_ids = ul.make_2fold_groups(grps)
        n_groups = len(uniq)
        raw_files = {k: np.load(raw_dir / f"{raw_pfx}_{k}.npz") for k in ALL_7}
        tr_rows = [json.loads(l) for l in open(tr_p) if l.strip()]
        if strat_fn is not None:
            tr_rows = strat_fn(tr_rows)
        ev_rows = [json.loads(l) for l in open(ev_p) if l.strip()]

        def _keep(rows, spfx):
            ks = []
            for i, r in enumerate(rows):
                ns = len(r["segs"])
                ok_m = all(bool(raw_files[k][f"{spfx}_ok"][i]) and int(raw_files[k][f"{spfx}_cnt"][i]) == ns for k in ALL_7)
                q_ids, q_pts = cl.boundary_token_indices(q_enc, r["segs"], allow_merge_tie=True)
                ks.append(ok_m and (4 <= len(q_ids) <= 512) and (len(q_pts) == ns))
            return np.array(ks, dtype=bool)

        tr_k = _keep(tr_rows, "tr")
        ev_k = _keep(ev_rows, "ev")
        by_depth = {}
        for dep in DEPTHS_4A:
            td = time.time()
            z_all = {k_dim: {} for k_dim in KS_4A}
            var_all = {k_dim: {} for k_dim in KS_4A}
            for m in ALL_7:
                Xtr = cl._slice_keep(raw_files[m][f"tr_pts_{dep}"], raw_files[m]["tr_cnt"], raw_files[m]["tr_ok"], tr_k)
                Xev = cl._slice_keep(raw_files[m][f"ev_pts_{dep}"], raw_files[m]["ev_cnt"], raw_files[m]["ev_ok"], ev_k)
                zm, vm = _pca_multi_k(Xtr, Xev, KS_4A)
                for k_dim in KS_4A:
                    z_all[k_dim][m] = zm[k_dim]
                    var_all[k_dim][m] = vm[k_dim]

            by_k = {}
            for k_dim in KS_4A:
                tk = time.time()
                mat = {s: {} for s in ALL_7}
                p_stats = {}
                for s in ALL_7:
                    for t in ALL_7:
                        if s == t:
                            mat[s][t] = 1.0
                            continue
                        res = _primal_ridge_2fold_oof(z_all[k_dim][s], z_all[k_dim][t], folds, grps, g_ids, n_groups)
                        mat[s][t] = res["r2_frob"]
                        p_stats[(s, t)] = res

                wt_vs_a = _pair_r2_boot(within_text_12, across_all_24, p_stats, n_groups, det_seed(f"s7b|{ds_name}|d{dep}|k{k_dim}|wt"))
                wmm_vs_a = _pair_r2_boot(within_mm_6, across_all_24, p_stats, n_groups, det_seed(f"s7b|{ds_name}|d{dep}|k{k_dim}|wmm"))
                outlier_summary = {}
                for om in ("gemma4_31b", "inkling2_mini", "qwen38_27b"):
                    inc = [mat[s][om] for s in ALL_7 if s != om]
                    outg = [mat[om][t] for t in ALL_7 if t != om]
                    outlier_summary[om] = {
                        "incoming_as_target_mean": round(float(np.mean(inc)), 5),
                        "incoming_as_target_range": [round(min(inc), 5), round(max(inc), 5)],
                        "outgoing_as_source_mean": round(float(np.mean(outg)), 5),
                        "outgoing_as_source_range": [round(min(outg), 5), round(max(outg), 5)],
                        "train_var_retained": var_all[k_dim][om],
                    }
                by_k[f"k_{k_dim}"] = {
                    "k": k_dim,
                    "train_var_retained": var_all[k_dim],
                    "matrix_7x7_r2_frob": mat,
                    "within_text_only_vs_across": wt_vs_a,
                    "within_image_text_vs_across": wmm_vs_a,
                    "outlier_summary": outlier_summary,
                }
                g_in = outlier_summary["gemma4_31b"]["incoming_as_target_range"]
                i_in = outlier_summary["inkling2_mini"]["incoming_as_target_range"]
                print(
                    f"  [SPEC7B:4A {ds_name[:12]} d={dep:2d}% k={k_dim:4d}] ({time.time()-tk:.1f}s) "
                    f"txt_vs_a={wt_vs_a['diff_a_minus_b']:+.4f} mm_vs_a={wmm_vs_a['diff_a_minus_b']:+.4f} | "
                    f"gemma_in={g_in} (v={var_all[k_dim]['gemma4_31b']:.3f}) ink_in={i_in}",
                    flush=True,
                )
            by_depth[f"depth_{dep}"] = by_k
            gc.collect()
        out_4a[ds_name] = {"n_eval_pts": len(grps), "n_groups": n_groups, "by_depth": by_depth, "elapsed_sec": round(time.time() - t0, 1)}
    return out_4a


def run_part_4b(tok):
    """Item 4b: Qwen3-0.6B student (blocks 6, 8, 14) row & column vs. 5 teachers (depths 22, 30, 50%) on
    world_myth and formal_logic at k = 256, 512, 1024."""
    q_enc = lambda s: tok.encode(s, add_special_tokens=False)
    d22_cache = E266_DIR / "cache_test_s_d22"
    stu_d = dict(np.load(d22_cache / "spec5_student_states_6_8_14.npz", allow_pickle=True))
    models_6 = ("student_qwen06b",) + TEACHERS_5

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

    out_4b = {}
    for pfx, ds_label, tr_rows, ev_rows, raw_dir, raw_pfx in datasets:
        t0 = time.time()
        raw_30_50 = {k: np.load(raw_dir / f"{raw_pfx}_{k}.npz", allow_pickle=True) for k in ALL_7}
        raw_d22 = {k: np.load(d22_cache / f"raw_{pfx}_d22_{k}.npz", allow_pickle=True) for k in TEACHERS_5}

        def _keep(rows, spfx):
            ks, grps = [], []
            for i, r in enumerate(rows):
                ns = len(r["segs"])
                ok_30_50 = all(bool(raw_30_50[k][f"{spfx}_ok"][i]) and int(raw_30_50[k][f"{spfx}_cnt"][i]) == ns for k in ALL_7)
                ok_22 = all(bool(raw_d22[k][f"{spfx}_ok"][i]) and int(raw_d22[k][f"{spfx}_cnt"][i]) == ns for k in TEACHERS_5)
                q_ids, q_pts = cl.boundary_token_indices(q_enc, r["segs"], allow_merge_tie=True)
                ok = ok_30_50 and ok_22 and (4 <= len(q_ids) <= 512) and (len(q_pts) == ns)
                ks.append(ok)
                if ok:
                    grps.extend([str(r["id"])] * ns)
            return np.array(ks, dtype=bool), grps

        tr_k, _ = _keep(tr_rows, "tr")
        ev_k, ev_grps = _keep(ev_rows, "ev")
        folds, uniq, g_ids = ul.make_2fold_groups(ev_grps)
        n_groups = len(uniq)

        by_depth = {}
        for dep in DEPTHS_4B:
            blk = DEPTH_TO_BLOCK[dep]
            H_stu_tr = stu_d[f"{pfx}_d{dep}_stu_tr"].astype(np.float64)
            H_stu_ev = stu_d[f"{pfx}_d{dep}_stu_ev"].astype(np.float64)
            assert len(H_stu_ev) == len(ev_grps)

            z_all = {k_dim: {} for k_dim in KS_4B}
            var_all = {k_dim: {} for k_dim in KS_4B}
            zm_s, vm_s = _pca_multi_k(H_stu_tr, H_stu_ev, KS_4B)
            for k_dim in KS_4B:
                z_all[k_dim]["student_qwen06b"] = zm_s[k_dim]
                var_all[k_dim]["student_qwen06b"] = vm_s[k_dim]
            for tn in TEACHERS_5:
                if dep == 22:
                    Xtr = cl._slice_keep(raw_d22[tn]["tr_pts"], raw_d22[tn]["tr_cnt"], raw_d22[tn]["tr_ok"], tr_k)
                    Xev = cl._slice_keep(raw_d22[tn]["ev_pts"], raw_d22[tn]["ev_cnt"], raw_d22[tn]["ev_ok"], ev_k)
                else:
                    Xtr = cl._slice_keep(raw_30_50[tn][f"tr_pts_{dep}"], raw_30_50[tn]["tr_cnt"], raw_30_50[tn]["tr_ok"], tr_k)
                    Xev = cl._slice_keep(raw_30_50[tn][f"ev_pts_{dep}"], raw_30_50[tn]["ev_cnt"], raw_30_50[tn]["ev_ok"], ev_k)
                zm_t, vm_t = _pca_multi_k(Xtr, Xev, KS_4B)
                for k_dim in KS_4B:
                    z_all[k_dim][tn] = zm_t[k_dim]
                    var_all[k_dim][tn] = vm_t[k_dim]

            by_k = {}
            for k_dim in KS_4B:
                tk = time.time()
                mat = {s: {} for s in models_6}
                p_stats = {}
                for s in models_6:
                    for t in models_6:
                        if s == t:
                            mat[s][t] = 1.0
                            continue
                        res = _primal_ridge_2fold_oof(z_all[k_dim][s], z_all[k_dim][t], folds, ev_grps, g_ids, n_groups)
                        mat[s][t] = res["r2_frob"]
                        p_stats[(s, t)] = res

                stu_as_src = {tn: mat["student_qwen06b"][tn] for tn in TEACHERS_5}
                stu_as_tgt = {tn: mat[tn]["student_qwen06b"] for tn in TEACHERS_5}
                stu_sym = {tn: round(0.5 * (stu_as_src[tn] + stu_as_tgt[tn]), 5) for tn in TEACHERS_5}
                ranked_src = sorted(TEACHERS_5, key=lambda tn: stu_as_src[tn], reverse=True)
                ranked_tgt = sorted(TEACHERS_5, key=lambda tn: stu_as_tgt[tn], reverse=True)

                # Paired bootstrap: text-only+qwen38 (or text-only 2: llama31, mistral7b) vs outliers (gemma4_31b, inkling2_mini)
                p_txt_tgt = [(tn, "student_qwen06b") for tn in ("llama31_8b", "mistral7b")]
                p_out_tgt = [(tn, "student_qwen06b") for tn in ("gemma4_31b", "inkling2_mini")]
                p_txt_src = [("student_qwen06b", tn) for tn in ("llama31_8b", "mistral7b")]
                p_out_src = [("student_qwen06b", tn) for tn in ("gemma4_31b", "inkling2_mini")]

                by_k[f"k_{k_dim}"] = {
                    "k": k_dim,
                    "train_var_retained": var_all[k_dim],
                    "matrix_6x6_r2_frob": mat,
                    "student_row_as_source_to_teachers": stu_as_src,
                    "student_col_as_target_from_teachers": stu_as_tgt,
                    "student_symmetric_mean_r2": stu_sym,
                    "rank_student_as_source": ranked_src,
                    "rank_student_as_target": ranked_tgt,
                    "text2_vs_outliers_predicting_student": _pair_r2_boot(p_txt_tgt, p_out_tgt, p_stats, n_groups, det_seed(f"s7b4b|{pfx}|d{dep}|k{k_dim}|to_stu")),
                    "student_predicting_text2_vs_outliers": _pair_r2_boot(p_txt_src, p_out_src, p_stats, n_groups, det_seed(f"s7b4b|{pfx}|d{dep}|k{k_dim}|from_stu")),
                }
                print(
                    f"  [SPEC7B:4B {pfx} d={dep:2d}% L{blk:2d} k={k_dim:4d}] ({time.time()-tk:.1f}s) "
                    f"T->stu={stu_as_tgt} | stu->T={stu_as_src}",
                    flush=True,
                )
            by_depth[f"d{dep}_L{blk}"] = by_k
            gc.collect()
        out_4b[ds_label] = {"n_eval_pts": len(ev_grps), "n_groups": n_groups, "by_depth": by_depth, "elapsed_sec": round(time.time() - t0, 1)}
    return out_4b


def augment_reporting_inplace(out_p: Path):
    """Additive reporting-only pass (Referee notes b04d94b & 081dd26; zero score changes, parity-asserted):
      - Part 4a: gemma4_31b relative incoming deficit vs other 6 targets + rank among 7 targets.
      - Part 4b: all 10 pairwise teacher-to-student 10k paired group-bootstrap 95% CIs + per-target
        student rank (1..5) and `R2(student -> T) - mean(other 4 teachers -> T)`.
    """
    from itertools import combinations
    d = json.loads(out_p.read_text())

    # 1. Part 4a relative deficit & rank
    p4a = d["part_4a_truncation_check_7x7_k256_512_1024"]
    for corp in ("exp267_code_5fam_6depth", "exp264_world_myth_5fam_6depth"):
        for dep in (30, 70, 90):
            for k_dim in (256, 512, 1024):
                node = p4a[corp]["by_depth"][f"depth_{dep}"][f"k_{k_dim}"]
                mat = node["matrix_7x7_r2_frob"]
                models = list(mat.keys())
                in_means = {t: float(np.mean([mat[s][t] for s in models if s != t])) for t in models}
                ranked = sorted(models, key=lambda t: in_means[t], reverse=True)
                g_in = in_means["gemma4_31b"]
                oth6 = float(np.mean([in_means[t] for t in models if t != "gemma4_31b"]))
                node["gemma4_31b_relative_incoming_report"] = {
                    "gemma4_31b_mean_incoming_r2": round(g_in, 5),
                    "other_6_targets_mean_incoming_r2": round(oth6, 5),
                    "relative_deficit_gemma_minus_other6": round(g_in - oth6, 5),
                    "rank_among_7_targets": int(ranked.index("gemma4_31b") + 1),
                    "all_7_targets_mean_incoming_r2": {t: round(in_means[t], 5) for t in ranked},
                }

    # 2. Part 4b pairwise teacher->student CIs & student-as-source per-target rank/diff
    tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B")
    q_enc = lambda s: tok.encode(s, add_special_tokens=False)
    d22_cache = E266_DIR / "cache_test_s_d22"
    stu_d = dict(np.load(d22_cache / "spec5_student_states_6_8_14.npz", allow_pickle=True))
    p4b = d["part_4b_student_row_and_col_6x6"]
    for ds_label, pfx, raw_dir, raw_pfx, tr_p, ev_p, strat_fn in (
        (
            "world_myth_eval_380", "wm",
            E264_DIR / "cache", "raw_world_myth",
            E264_DIR / "data" / "world_myth_train.jsonl",
            E264_DIR / "data" / "world_myth_eval.jsonl",
            lambda rows: e264.stratify_balanced(rows, per_work=100),
        ),
        (
            "formal_logic_eval_295", "lg",
            E266_DIR / "cache", "raw_logic_jung",
            E266_DIR / "data" / "logic_train.jsonl",
            E266_DIR / "data" / "logic_eval.jsonl",
            None,
        ),
    ):
        tr_rows = [json.loads(l) for l in open(tr_p) if l.strip()]
        if strat_fn is not None:
            tr_rows = strat_fn(tr_rows)
        ev_rows = [json.loads(l) for l in open(ev_p) if l.strip()]
        raw_30_50 = {k: np.load(raw_dir / f"{raw_pfx}_{k}.npz", allow_pickle=True) for k in ALL_7}
        raw_d22 = {k: np.load(d22_cache / f"raw_{pfx}_d22_{k}.npz", allow_pickle=True) for k in TEACHERS_5}

        def _keep(rows, spfx):
            ks, grps = [], []
            for i, r in enumerate(rows):
                ns = len(r["segs"])
                ok_30_50 = all(bool(raw_30_50[k][f"{spfx}_ok"][i]) and int(raw_30_50[k][f"{spfx}_cnt"][i]) == ns for k in ALL_7)
                ok_22 = all(bool(raw_d22[k][f"{spfx}_ok"][i]) and int(raw_d22[k][f"{spfx}_cnt"][i]) == ns for k in TEACHERS_5)
                q_ids, q_pts = cl.boundary_token_indices(q_enc, r["segs"], allow_merge_tie=True)
                ok = ok_30_50 and ok_22 and (4 <= len(q_ids) <= 512) and (len(q_pts) == ns)
                ks.append(ok)
                if ok:
                    grps.extend([str(r["id"])] * ns)
            return np.array(ks, dtype=bool), grps

        tr_k, _ = _keep(tr_rows, "tr")
        ev_k, ev_grps = _keep(ev_rows, "ev")
        folds, uniq, g_ids = ul.make_2fold_groups(ev_grps)
        n_groups = len(uniq)

        for dep in DEPTHS_4B:
            blk = DEPTH_TO_BLOCK[dep]
            H_stu_tr = stu_d[f"{pfx}_d{dep}_stu_tr"].astype(np.float64)
            H_stu_ev = stu_d[f"{pfx}_d{dep}_stu_ev"].astype(np.float64)
            zm_s, _ = _pca_multi_k(H_stu_tr, H_stu_ev, KS_4B)
            z_t = {k_dim: {} for k_dim in KS_4B}
            for tn in TEACHERS_5:
                if dep == 22:
                    Xtr = cl._slice_keep(raw_d22[tn]["tr_pts"], raw_d22[tn]["tr_cnt"], raw_d22[tn]["tr_ok"], tr_k)
                    Xev = cl._slice_keep(raw_d22[tn]["ev_pts"], raw_d22[tn]["ev_cnt"], raw_d22[tn]["ev_ok"], ev_k)
                else:
                    Xtr = cl._slice_keep(raw_30_50[tn][f"tr_pts_{dep}"], raw_30_50[tn]["tr_cnt"], raw_30_50[tn]["tr_ok"], tr_k)
                    Xev = cl._slice_keep(raw_30_50[tn][f"ev_pts_{dep}"], raw_30_50[tn]["ev_cnt"], raw_30_50[tn]["ev_ok"], ev_k)
                zm_t, _ = _pca_multi_k(Xtr, Xev, KS_4B)
                for k_dim in KS_4B:
                    z_t[k_dim][tn] = zm_t[k_dim]

            for k_dim in KS_4B:
                node = p4b[ds_label]["by_depth"][f"d{dep}_L{blk}"][f"k_{k_dim}"]
                mat = node["matrix_6x6_r2_frob"]
                p_stats = {}
                for tn in TEACHERS_5:
                    res = _primal_ridge_2fold_oof(z_t[k_dim][tn], zm_s[k_dim], folds, ev_grps, g_ids, n_groups)
                    assert abs(res["r2_frob"] - mat[tn]["student_qwen06b"]) <= 1e-5, (
                        f"Parity mismatch {ds_label} d{dep} k{k_dim} {tn}: {res['r2_frob']} vs {mat[tn]['student_qwen06b']}"
                    )
                    p_stats[(tn, "student_qwen06b")] = res

                # All 10 pairwise teacher differences predicting student (ranked highest -> lowest)
                ranked_t = sorted(TEACHERS_5, key=lambda tn: mat[tn]["student_qwen06b"], reverse=True)
                pairwise = {}
                for t1, t2 in combinations(ranked_t, 2):
                    pairwise[f"{t1}_minus_{t2}"] = _pair_r2_boot(
                        [(t1, "student_qwen06b")],
                        [(t2, "student_qwen06b")],
                        p_stats, n_groups,
                        det_seed(f"s7b4b_pw|{pfx}|d{dep}|k{k_dim}|{t1}-{t2}"),
                    )
                top_lead = pairwise[f"{ranked_t[0]}_minus_{ranked_t[1]}"]
                node["pairwise_teacher_to_student_ci95"] = {
                    "ranked_teachers": ranked_t,
                    "top_teacher": ranked_t[0],
                    "second_teacher": ranked_t[1],
                    "top_minus_second": top_lead,
                    "top_strictly_ahead_of_second_ci_excl_0": bool(top_lead["excludes_zero"] and top_lead["diff_a_minus_b"] > 0.0),
                    "all_10_pairs": pairwise,
                }

                # Student as source: per-target rank among 5 sources (4 other teachers + student) & diff vs mean of other 4 teachers
                per_tgt_src = {}
                for tn in TEACHERS_5:
                    oth4 = [mat[s][tn] for s in TEACHERS_5 if s != tn]
                    sv = mat["student_qwen06b"][tn]
                    all5 = sorted(oth4 + [sv], reverse=True)
                    per_tgt_src[tn] = {
                        "student_r2_frob": sv,
                        "mean_other_4_teachers_r2_frob": round(float(np.mean(oth4)), 5),
                        "student_minus_mean_other_4": round(sv - float(np.mean(oth4)), 5),
                        "student_rank_among_5_sources": int(all5.index(sv) + 1),
                    }
                node["student_as_source_per_target_rank_and_diff"] = per_tgt_src

    out_p.write_text(json.dumps(d, indent=2))
    print(f"[SPEC7B:AUGMENT DONE] Updated reporting fields in {out_p}", flush=True)


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--augment-reporting", action="store_true")
    args = ap.parse_args()
    out_p = JPL_V4 / "exploratory_spec7b_kinship_k512_k1024_and_student_report.json"
    if args.augment_reporting:
        augment_reporting_inplace(out_p)
        return
    t0 = time.time()
    tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B")
    res_4a = run_part_4a(tok)
    res_4b = run_part_4b(tok)
    report = {
        "status": "EXPLORATORY_UNREGISTERED",
        "exploratory_only": True,
        "test": "SPEC7B_KINSHIP_K512_K1024_AND_STUDENT_MATRIX",
        "pre_stated_questions": {
            "4a": "Does gemma4_31b's outlier status shrink as k grows (256 -> 512 -> 1024), i.e., is it a k = 256 truncation artefact?",
            "4b": "Which teachers does Qwen3-0.6B resemble most (as source and as target), and are gemma4_31b and inkling2_mini outliers for the student too?",
        },
        "part_4a_truncation_check_7x7_k256_512_1024": res_4a,
        "part_4b_student_row_and_col_6x6": res_4b,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    out_p.write_text(json.dumps(report, indent=2))
    augment_reporting_inplace(out_p)
    print(f"\n[SPEC7B DONE] Saved -> {out_p} in {report['elapsed_sec']}s", flush=True)


if __name__ == "__main__":
    main()
