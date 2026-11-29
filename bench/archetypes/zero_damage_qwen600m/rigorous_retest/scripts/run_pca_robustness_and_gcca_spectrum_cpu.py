"""Reviewer PCA Robustness Suite (CPU-Only, Cached Activations) & All-4 GCCA Per-Direction Agreement Spectrum.

Registered value remains STRICTLY `k = 256`; nothing in this script may be used to re-select `k`.
Every tested `k` in {32, 64, 128, 256, 512} is reported in full. Description only for Item 4; no new training arm.

Implements all four computational reviewer items on cached raw activations:
  1. Variance table (training split ONLY):
       For every model (consensus teachers + both held-out families Phi-4-mini & OLMo 3 7B) across:
         - Sec. 4.1 line-ups: 30% full (C5, 7 models), 30% / 50% / 70% / 85% neutral fixed line-up (C4, 6 models)
         - World Myth 5-fam ladder (exp264, 7 models x 6 depths: 15/30/50/70/85/90%)
         - Code 5-fam ladder (exp267, 7 models x 6 depths: 15/30/50/70/85/90%)
       Reports centered-covariance PCA (no per-dimension standardization) variance kept at
       k = 32, 64, 128, 256, 512 (exact `pca_project` 3rd return value), plus exact # components
       needed to reach 90% and 95% variance.
  2. Eigenvalue spectra + Figure 10:
       Saves full sorted eigenvalues normalized by their sum (lambda_i / sum_j lambda_j) per model at
       30% and 50% depth (`pca_eigenvalue_spectra_30_50.json`), and renders publication-grade Figure 10
       (`paper/figures/fig10_pca_eigenvalue_spectra.{png,pdf}` + `paper/arxiv/figures/fig10_pca_eigenvalue_spectra.pdf`).
  3. Sensitivity of main result (`k = 32, 64, 128, 256, 512`):
       Reruns Sec. 4.1 (`C5 at 30%` on 20,339 train / 3,192 eval; fixed neutral `C4 at 30%` and `C4 at 50%`
       on 2,398 neutral train / 3,192 eval) under ALL THREE maps (`procrustes`, `procrustes_per_axis_scale`,
       `ridge`) with exact `Random(2288)` 2-fold domain-stratified group split and 10k paired group-bootstrap
       95% CIs (`consensus - best single teacher` and `consensus - fixed mistral7b`).
  4. Training target agreement spectrum (All-4 GCCA at 30/50/70/85%):
       For all 256 GCCA directions, computes exact 5-teacher per-direction agreement (5-teacher mean
       canonical R^2, min-teacher R^2, mean pairwise correlation across all 10 teacher pairs, and
       normalized MAXVAR eigenvalue), beside the exact same quantities when one teacher's rows are
       shuffled (averaged and max over all 5 choices of shuffled teacher, plus the shuffled teacher's own
       max chance R^2 and an all-5-shuffled pure-null GCCA floor). Reports exact count of directions
       clearing each shuffled baseline.
"""
import argparse
from collections import defaultdict
import json
import os
from pathlib import Path
import random
import shutil
import sys
import time

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[5]
RIG_DIR = Path(__file__).resolve().parent.parent
JPL_V4 = RIG_DIR / "v4_reasoning_unlock"
SYS_ROOT = Path(os.environ.get("SYSTEMONE_ROOT", str(REPO_ROOT.parent)))
PLATO_DIR = SYS_ROOT / "bench" / "archetypes" / "fluent" / "plato"
D50_DIR = PLATO_DIR / "depth50_distill"
D70_85_DIR = PLATO_DIR / "depth70_85_sec41"
E258_DIR = SYS_ROOT / "exp258_code_lattice"
E261_DIR = SYS_ROOT / "exp261_whole_model"
E264_DIR = SYS_ROOT / "exp264_world_myth_jung"
E265_DIR = SYS_ROOT / "exp265_torah_bible_myth"
E266_DIR = SYS_ROOT / "exp266_formal_logic"
E267_DIR = SYS_ROOT / "exp267_code_5fam_6depth"

FLUENT_DIR = REPO_ROOT / "bench" / "archetypes" / "fluent"
SCRIPTS_DIR = Path(__file__).resolve().parent
for p in (str(FLUENT_DIR), str(SCRIPTS_DIR), str(RIG_DIR), str(E264_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

import extract_and_align_code_lattice as cl  # noqa: E402
import extract_world_myth_5fam_mlx as e264  # noqa: E402
import plato_data as pd_mod  # noqa: E402
import run_unified_ridge_procrustes_ladder_cpu as ul  # noqa: E402

K_LIST = (32, 64, 128, 256, 512)
DEPTHS_6 = (15, 30, 50, 70, 85, 90)
DEPTHS_4 = (30, 50, 70, 85)
TEACHERS_5 = ("gemma4_31b", "qwen38_27b", "inkling2_mini", "llama31_8b", "mistral7b")
BLINDS = ("phi4_mini", "olmo3_7b")
ALL_7_5FAM = TEACHERS_5 + BLINDS
SEC41_C5 = ("gemma4_e4b", "qwen35_9b", "llama31_8b", "mistral7b", "inkling2_mini")
SEC41_C4 = ("gemma4_e4b", "qwen35_9b", "llama31_8b", "mistral7b")
SEC41_ALL7 = SEC41_C5 + BLINDS
SEC41_ALL6 = SEC41_C4 + BLINDS


def compute_cov_spectrum_train_only(X_tr: np.ndarray, extra_meta: dict = None):
    """Exact centered-covariance eigendecomposition on X_tr ONLY (zero per-dim standardization).
    Matches `pca_project` bit-for-bit; returns summary dict + full sorted normalized eigenvalues."""
    X = np.asarray(X_tr, dtype=np.float64)
    n_pts, dim = X.shape
    Xc = X - X.mean(axis=0, keepdims=True)
    cov = (Xc.T @ Xc) / float(n_pts)
    vals = np.linalg.eigvalsh(cov)
    vals = np.maximum(0.0, vals[::-1])  # descending
    tot = float(vals.sum())
    norm_eigs = vals / max(1e-12, tot)
    cdf = np.cumsum(norm_eigs)

    var_kept = {str(k): round(float(cdf[min(k, dim) - 1]), 6) for k in K_LIST}
    n90 = int(np.searchsorted(cdf, 0.90) + 1)
    n95 = int(np.searchsorted(cdf, 0.95) + 1)
    pr = float((tot ** 2) / max(1e-12, float(np.sum(vals ** 2))))

    summary = {
        "n_train_pts": int(n_pts),
        "native_dim": int(dim),
        "var_kept": var_kept,
        "n_comp_90pct": min(n90, int(dim)),
        "n_comp_95pct": min(n95, int(dim)),
        "top1_share": round(float(norm_eigs[0]), 6),
        "top10_share": round(float(cdf[min(10, dim) - 1]), 6),
        "participation_ratio": round(pr, 2),
    }
    if extra_meta:
        summary.update(extra_meta)
    # Compact 4-sig-fig normalized spectrum (keeps full-spectrum JSON cleanly < 1.5 MB)
    norm_compact = [float(f"{v:.4e}") for v in norm_eigs]
    return summary, norm_compact


def load_sec41_aligned_raw():
    """Load exact Sec. 4.1 train & eval raw matrices for 30% full (7 models) and 30/50/70/85% neutral (6 models)."""
    train_rows = [json.loads(l) for l in open(PLATO_DIR / "passages.jsonl")]
    eval_rows = [json.loads(l) for l in open(PLATO_DIR / "eval_passages.jsonl")]
    tk = pd_mod.load_bpe8k()
    bpe_enc = lambda s: tk.encode(s).ids

    ref50 = np.load(D50_DIR / "raw50_gemma4_e4b.npz")
    neut_idx = ref50["tr_neut_idx"].astype(np.int32)
    neut_set = set(int(i) for i in neut_idx.tolist())

    raw30 = {k: {f: d[f] for f in d.files} for k, d in ((kk, np.load(PLATO_DIR / f"raw_{kk}.npz")) for kk in SEC41_ALL7)}

    # 1. 30% full-corpus alignment (all 7 models -> 20,339 train / 3,192 eval)
    tr30_full_m = {k: [] for k in SEC41_ALL7}
    for r_i, r in enumerate(train_rows):
        ns = len(r["segs"])
        b_ids, b_pts = pd_mod.boundary_token_indices(bpe_enc, r["segs"])
        ok = (
            2 <= len(b_ids) <= 512 and len(b_pts) == ns
            and all(bool(raw30[k]["tr_ok"][r_i]) and int(raw30[k]["tr_cnt"][r_i]) == ns for k in SEC41_ALL7)
        )
        for k in SEC41_ALL7:
            tr30_full_m[k].extend([ok] * int(raw30[k]["tr_cnt"][r_i]))

    ev30_full_m = {k: [] for k in SEC41_ALL7}
    ev_pt_groups, ev_pt_domains, ev_pt_ret_mask = [], [], []
    for r_i, r in enumerate(eval_rows):
        ns = len(r["segs"])
        b_ids, b_pts = pd_mod.boundary_token_indices(bpe_enc, r["segs"])
        ok = (
            2 <= len(b_ids) <= 512 and len(b_pts) == ns
            and all(bool(raw30[k]["ev_ok"][r_i]) and int(raw30[k]["ev_cnt"][r_i]) == ns for k in SEC41_ALL7)
        )
        for k in SEC41_ALL7:
            ev30_full_m[k].extend([ok] * int(raw30[k]["ev_cnt"][r_i]))
        if ok:
            is_ret = (r.get("role", "") != "foil")
            for _ in range(ns):
                ev_pt_groups.append(r.get("group_id", ""))
                ev_pt_domains.append(r.get("domain", ""))
                ev_pt_ret_mask.append(is_ret)
    assert len(ev_pt_groups) == 3192

    # Exact Random(2288) domain-stratified 2-fold group split
    dom_groups = defaultdict(list)
    seen_g = set()
    for g, dm in zip(ev_pt_groups, ev_pt_domains):
        if g not in seen_g:
            seen_g.add(g); dom_groups[dm].append(g)
    g_fold = {}
    rng = random.Random(2288)
    for dm in sorted(dom_groups):
        gs = list(dom_groups[dm]); rng.shuffle(gs)
        half = len(gs) // 2
        for i, g in enumerate(gs):
            g_fold[g] = 0 if i < half else 1
    folds = np.array([g_fold[g] for g in ev_pt_groups], dtype=np.int32)
    uniq_g = sorted(set(ev_pt_groups))
    g_to_idx = {g: i for i, g in enumerate(uniq_g)}
    g_ids = np.array([g_to_idx[g] for g in ev_pt_groups], dtype=np.int32)
    n_groups = len(uniq_g)
    ret_mask = np.asarray(ev_pt_ret_mask, dtype=bool)

    X30_full_tr = {k: raw30[k]["tr_pts"][np.array(tr30_full_m[k], dtype=bool)].astype(np.float64) for k in SEC41_ALL7}
    X30_full_ev = {k: raw30[k]["ev_pts"][np.array(ev30_full_m[k], dtype=bool)].astype(np.float64) for k in SEC41_ALL7}
    meta30 = {k: {"layer_idx": int(raw30[k]["layer_idx"]), "num_layers": int(raw30[k]["num_layers"])} for k in SEC41_ALL7}

    # 2. 30% neutral fixed-lineup (6 models, 2,398 neutral passages)
    tr30_neut_m = {k: [] for k in SEC41_ALL6}
    for r_i, r in enumerate(train_rows):
        in_neut = (r_i in neut_set)
        ns = len(r["segs"])
        b_ids, b_pts = pd_mod.boundary_token_indices(bpe_enc, r["segs"])
        ok = (
            in_neut and 2 <= len(b_ids) <= 512 and len(b_pts) == ns
            and all(bool(raw30[k]["tr_ok"][r_i]) and int(raw30[k]["tr_cnt"][r_i]) == ns for k in SEC41_ALL6)
        )
        for k in SEC41_ALL6:
            tr30_neut_m[k].extend([ok] * int(raw30[k]["tr_cnt"][r_i]))
    X30_neut_tr = {k: raw30[k]["tr_pts"][np.array(tr30_neut_m[k], dtype=bool)].astype(np.float64) for k in SEC41_ALL6}
    X30_neut_ev = {k: X30_full_ev[k] for k in SEC41_ALL6}

    # 3. 50%, 70%, 85% neutral fixed-lineup (6 models)
    def _load_neut_depth(d_dir: Path, pfx: str):
        raw_d = {k: np.load(d_dir / f"{pfx}_{k}.npz") for k in SEC41_ALL6}
        n_tr = len(raw_d["mistral7b"]["tr_ok"])
        tr_keep = {k: [] for k in SEC41_ALL6}
        for i in range(n_tr):
            c0 = int(raw_d["mistral7b"]["tr_cnt"][i])
            ok = all(bool(raw_d[k]["tr_ok"][i]) and int(raw_d[k]["tr_cnt"][i]) == c0 for k in SEC41_ALL6)
            for k in SEC41_ALL6:
                tr_keep[k].extend([ok] * int(raw_d[k]["tr_cnt"][i]))
        ev_keep = {k: [] for k in SEC41_ALL6}
        for r_i, r in enumerate(eval_rows):
            ns = len(r["segs"])
            b_ids, b_pts = pd_mod.boundary_token_indices(bpe_enc, r["segs"])
            ok = (
                2 <= len(b_ids) <= 512 and len(b_pts) == ns
                and all(bool(raw_d[k]["ev_ok"][r_i]) and int(raw_d[k]["ev_cnt"][r_i]) == ns for k in SEC41_ALL6)
            )
            for k in SEC41_ALL6:
                ev_keep[k].extend([ok] * int(raw_d[k]["ev_cnt"][r_i]))
        Xtr = {k: raw_d[k]["tr_pts"][np.array(tr_keep[k], dtype=bool)].astype(np.float64) for k in SEC41_ALL6}
        Xev = {k: raw_d[k]["ev_pts"][np.array(ev_keep[k], dtype=bool)].astype(np.float64) for k in SEC41_ALL6}
        md = {k: {"layer_idx": int(raw_d[k]["layer_idx"]), "num_layers": int(raw_d[k]["num_layers"])} for k in SEC41_ALL6}
        return Xtr, Xev, md

    X50_tr, X50_ev, meta50 = _load_neut_depth(D50_DIR, "raw50")
    X70_tr, X70_ev, meta70 = _load_neut_depth(D70_85_DIR, "raw70")
    X85_tr, X85_ev, meta85 = _load_neut_depth(D70_85_DIR, "raw85")

    return {
        "30_full": (X30_full_tr, X30_full_ev, meta30),
        "30_neut": (X30_neut_tr, X30_neut_ev, {k: meta30[k] for k in SEC41_ALL6}),
        "50_neut": (X50_tr, X50_ev, meta50),
        "70_neut": (X70_tr, X70_ev, meta70),
        "85_neut": (X85_tr, X85_ev, meta85),
        "eval_meta": (ev_pt_groups, ev_pt_domains, ret_mask, folds, g_ids, n_groups),
    }


def load_5fam_train_keep(raw_dir: Path, pfx: str, tr_rows_path: Path, tok, stratify_fn=None):
    """Exact training keep-mask for exp264 World Myth or exp267 Code 5-fam 6-depth ladders."""
    q_enc = lambda s: tok.encode(s, add_special_tokens=False)
    raw = {k: np.load(raw_dir / f"{pfx}_{k}.npz", allow_pickle=True) for k in ALL_7_5FAM}
    tr_rows = [json.loads(l) for l in open(tr_rows_path) if l.strip()]
    if stratify_fn is not None:
        tr_rows = stratify_fn(tr_rows)
    ks = []
    for i, r in enumerate(tr_rows):
        ns = len(r["segs"])
        ok_m = all(bool(raw[k]["tr_ok"][i]) and int(raw[k]["tr_cnt"][i]) == ns for k in ALL_7_5FAM)
        q_ids, q_pts = cl.boundary_token_indices(q_enc, r["segs"], allow_merge_tie=True)
        ks.append(ok_m and (4 <= len(q_ids) <= 512) and (len(q_pts) == ns))
    return raw, np.array(ks, dtype=bool)


def run_item1_and_item2(sec41_data: dict, tok):
    """Compute Item 1 (full variance table across all line-ups & depths) and Item 2 (30% & 50% spectra)."""
    variance_table = {"sec4_1": {}, "world_myth_5fam_6depth": {}, "code_5fam_6depth": {}}
    spectra_30_50 = {"sec4_1": {}, "world_myth_5fam_6depth": {}, "code_5fam_6depth": {}}

    # A. Sec. 4.1 line-ups
    for tag, (Xtr_d, _, meta_d) in (
        ("30pct_full_C5", sec41_data["30_full"]),
        ("30pct_neutral_C4", sec41_data["30_neut"]),
        ("50pct_neutral_C4", sec41_data["50_neut"]),
        ("70pct_neutral_C4", sec41_data["70_neut"]),
        ("85pct_neutral_C4", sec41_data["85_neut"]),
    ):
        variance_table["sec4_1"][tag] = {}
        for k, Xtr in Xtr_d.items():
            summ, spec = compute_cov_spectrum_train_only(Xtr, meta_d.get(k))
            variance_table["sec4_1"][tag][k] = summ
            if tag in ("30pct_full_C5", "50pct_neutral_C4"):
                spectra_30_50["sec4_1"].setdefault(tag, {})[k] = spec
            print(
                f"[VAR sec4_1 {tag:18s} {k:14s}] D={summ['native_dim']:4d} "
                f"k32/64/128/256/512="
                + "/".join(f"{100*summ['var_kept'][str(kv)]:4.1f}%" for kv in K_LIST)
                + f" | n90={summ['n_comp_90pct']:4d} n95={summ['n_comp_95pct']:4d}",
                flush=True,
            )

    # Verify Table 1 parity on sec41 30pct_full_C5 at k=256 (Phi-4 ~75.4%, OLMo 3 ~54.7%)
    assert abs(variance_table["sec4_1"]["30pct_full_C5"]["phi4_mini"]["var_kept"]["256"] - 0.754) < 0.002
    assert abs(variance_table["sec4_1"]["30pct_full_C5"]["olmo3_7b"]["var_kept"]["256"] - 0.547) < 0.002

    # B. World Myth & Code 5-fam 6-depth ladders
    for cname, raw_dir, pfx, tr_p, sfn in (
        ("world_myth_5fam_6depth", E264_DIR / "cache", "raw_world_myth", E264_DIR / "data" / "world_myth_train.jsonl", lambda rs: e264.stratify_balanced(rs, per_work=100)),
        ("code_5fam_6depth", E267_DIR / "cache", "raw_code5f", E261_DIR / "code_train_ast_dense.jsonl", None),
    ):
        raw, tr_k = load_5fam_train_keep(raw_dir, pfx, tr_p, tok, stratify_fn=sfn)
        for dep in DEPTHS_6:
            dk = f"depth_{dep}"
            variance_table[cname][dk] = {}
            for k in ALL_7_5FAM:
                Xtr = cl._slice_keep(raw[k][f"tr_pts_{dep}"], raw[k]["tr_cnt"], raw[k]["tr_ok"], tr_k)
                md = {"layer_idx": int(raw[k][f"visit_{dep}"]), "num_layers": int(raw[k]["num_layers"])}
                summ, spec = compute_cov_spectrum_train_only(Xtr, md)
                variance_table[cname][dk][k] = summ
                if dep in (30, 50):
                    spectra_30_50[cname].setdefault(dk, {})[k] = spec
                print(
                    f"[VAR {cname:22s} d={dep:2d}% {k:14s}] D={summ['native_dim']:4d} "
                    f"k256={100*summ['var_kept']['256']:4.1f}% k512={100*summ['var_kept']['512']:4.1f}% "
                    f"n90={summ['n_comp_90pct']:4d} n95={summ['n_comp_95pct']:4d}",
                    flush=True,
                )
        del raw

    return variance_table, spectra_30_50


def run_item3_k_sensitivity(sec41_data: dict):
    """Item 3: Sec. 4.1 sensitivity across k = 32, 64, 128, 256, 512 (C5 at 30%, C4 at 30% & 50%)."""
    ev_pt_groups, ev_pt_domains, ret_mask, folds, g_ids, n_groups = sec41_data["eval_meta"]
    configs = (
        ("C5_depth_30", sec41_data["30_full"][0], sec41_data["30_full"][1], list(SEC41_C5), "C5"),
        ("C4_depth_30_neutral", sec41_data["30_neut"][0], sec41_data["30_neut"][1], list(SEC41_C4), "C4"),
        ("C4_depth_50_neutral", sec41_data["50_neut"][0], sec41_data["50_neut"][1], list(SEC41_C4), "C4"),
    )
    out = {"registered_k": 256, "used_to_reselect_k": False, "k_values": list(K_LIST), "by_lineup": {}}

    for cfg_name, Xtr_d, Xev_d, t_keys, cons_name in configs:
        all_k = t_keys + list(BLINDS)
        # Pre-compute full train-only PCA bases ONCE per model (slice top-k identically to pca_project!)
        pca_cache = {}
        for mk in all_k:
            Xtr = Xtr_d[mk]
            Xev = Xev_d[mk]
            mu = Xtr.mean(axis=0, keepdims=True)
            Xc = Xtr - mu
            cov = (Xc.T @ Xc) / float(len(Xc))
            vals, vecs = np.linalg.eigh(cov)
            order = np.argsort(vals)[::-1]
            max_k = max(K_LIST)
            V_max = vecs[:, order[:max_k]]
            Ztr_max = Xc @ V_max
            Zev_max = (Xev - mu) @ V_max
            tot_v = float(np.maximum(0.0, vals).sum())
            pca_cache[mk] = (Ztr_max, Zev_max, vals[order[:max_k]], tot_v)

        by_k = {}
        compact_summary = {}
        for kv in K_LIST:
            Y_tr, Y_ev, var_k = {}, {}, {}
            for mk in all_k:
                Ztr_m, Zev_m, v_ord, tot_v = pca_cache[mk]
                Ztr_k = Ztr_m[:, :kv]
                Zev_k = Zev_m[:, :kv]
                rms = float(np.sqrt(np.mean(Ztr_k ** 2)))
                Y_tr[mk] = Ztr_k / max(1e-12, rms)
                Y_ev[mk] = Zev_k / max(1e-12, rms)
                var_k[mk] = round(float(v_ord[:kv].sum() / max(1e-12, tot_v)), 6)

            _, C_ev, _, _, _ = pd_mod.generalized_procrustes_consensus(
                [Y_tr[mk] for mk in t_keys], [Y_ev[mk] for mk in t_keys], n_iters=10
            )
            cands = [(mk, Y_ev[mk]) for mk in t_keys] + [(cons_name, C_ev)]
            blk = ul._eval_sec41_depth_block(
                f"{cfg_name}_k{kv}", cands, {bk: Y_ev[bk] for bk in BLINDS},
                [(cons_name, t_keys)],
                ev_pt_groups, ev_pt_domains, ret_mask, folds, g_ids, n_groups, pd_mod, fixed_ref_teacher="mistral7b",
            )
            by_k[f"k_{kv}"] = {"var_kept": var_k, "eval_block": blk}

            # Compact table: consensus - best_single (rule a) and consensus - mistral7b (rule b) across all 3 maps
            row = {}
            for mode in ("procrustes", "procrustes_per_axis_scale", "ridge"):
                row[mode] = {}
                for bk in BLINDS:
                    best_t = max(t_keys, key=lambda kk: blk[mode][kk][bk]["r2_frob"])
                    row[mode][bk] = {
                        "cons_r2_frob": blk[mode][cons_name][bk]["r2_frob"],
                        "best_single_teacher": best_t,
                        "best_single_r2_frob": blk[mode][best_t][bk]["r2_frob"],
                        "minus_best_single_r2_frob": blk["paired_boot_10k_consensus_minus_single_teacher"][f"{cons_name}_minus_{best_t}"][mode][bk]["r2_frob"],
                        "minus_mistral7b_r2_frob": blk["paired_boot_10k_consensus_minus_single_teacher"][f"{cons_name}_minus_mistral7b"][mode][bk]["r2_frob"],
                    }
            compact_summary[f"k_{kv}"] = row
            print(
                f"[ITEM3 {cfg_name:20s} k={kv:3d}] "
                f"Phi4 PROC={row['procrustes']['phi4_mini']['minus_best_single_r2_frob']['diff']:+.4f} "
                f"PAS={row['procrustes_per_axis_scale']['phi4_mini']['minus_best_single_r2_frob']['diff']:+.4f} "
                f"RIDGE={row['ridge']['phi4_mini']['minus_best_single_r2_frob']['diff']:+.4f} | "
                f"OLMo PROC={row['procrustes']['olmo3_7b']['minus_best_single_r2_frob']['diff']:+.4f} "
                f"PAS={row['procrustes_per_axis_scale']['olmo3_7b']['minus_best_single_r2_frob']['diff']:+.4f} "
                f"RIDGE={row['ridge']['olmo3_7b']['minus_best_single_r2_frob']['diff']:+.4f}",
                flush=True,
            )

        out["by_lineup"][cfg_name] = {
            "consensus_name": cons_name,
            "teachers": t_keys,
            "compact_summary_by_k": compact_summary,
            "full_by_k": by_k,
        }
    return out


def _per_direction_teacher_agreement(G_tr: np.ndarray, Q_views: list):
    """Given GCCA canonical variates `G_tr` (N, d) and orthonormal bases `Q_views` [(N, 256) x K] of centered views:
    Returns exact per-direction:
      - per_teacher_r2: (K, d) squared canonical correlation of direction j with teacher m's 256-dim subspace
      - mean_r2: (d,) 5-teacher mean canonical R^2
      - min_teacher_r2: (d,) worst-teacher canonical R^2
      - mean_r: (d,) 5-teacher mean canonical correlation sqrt(R^2)
      - mean_pair_corr: (d,) mean pairwise Pearson correlation across all K*(K-1)/2 teacher projections on direction j
    """
    K = len(Q_views)
    N, d = G_tr.shape
    Gc = G_tr - G_tr.mean(axis=0, keepdims=True)
    gn = np.maximum(1e-12, np.linalg.norm(Gc, axis=0, keepdims=True))
    Gu = Gc / gn  # (N, d) unit-norm columns

    # Project Gu onto each teacher's orthonormal basis: C_m = Q_m^T @ Gu  (256, d)
    # Then R^2_{m, j} = ||C_m[:, j]||_2^2 and projected vector P_m[:, j] = Q_m @ C_m[:, j] (centered since Q_m cols centered).
    C_list = [Q.T @ Gu for Q in Q_views]  # K x (256, d)
    r2_mat = np.stack([np.sum(C * C, axis=0) for C in C_list], axis=0)  # (K, d)
    r2_mat = np.clip(r2_mat, 0.0, 1.0)
    mean_r2 = r2_mat.mean(axis=0)
    min_r2 = r2_mat.min(axis=0)
    mean_r = np.sqrt(r2_mat).mean(axis=0)

    # Exact pairwise Pearson correlation between teacher projections P_a[:, j] and P_b[:, j]:
    # <P_a[:, j], P_b[:, j]> = (Q_a C_a[:, j])^T (Q_b C_b[:, j]) = C_a[:, j]^T (Q_a^T Q_b) C_b[:, j]
    pair_sum = np.zeros(d, dtype=np.float64)
    n_pairs = 0
    for a in range(K):
        na = np.sqrt(np.maximum(1e-12, r2_mat[a]))
        for b in range(a + 1, K):
            nb = np.sqrt(np.maximum(1e-12, r2_mat[b]))
            M_ab = Q_views[a].T @ Q_views[b]  # (256, 256)
            dots = np.sum(C_list[a] * (M_ab @ C_list[b]), axis=0)  # (d,)
            pair_sum += dots / (na * nb)
            n_pairs += 1
    mean_pair_corr = pair_sum / float(n_pairs)
    return {
        "per_teacher_r2": r2_mat,
        "mean_r2": mean_r2,
        "min_teacher_r2": min_r2,
        "mean_r": mean_r,
        "mean_pair_corr": mean_pair_corr,
    }


def _fit_whitened_gcca_with_eigs(views_tr: list, d_out: int = 256, reg: float = 0.05):
    """Exact copy of `e264.fit_whitened_gcca` on training views, also returning top `d_out` eigenvalues."""
    proj_tr = []
    for Xtr in views_tr:
        mu = Xtr.mean(0, keepdims=True)
        Ac = Xtr - mu
        ev, eu = np.linalg.eigh((Ac.T @ Ac) / len(Ac))
        inv_s = eu @ np.diag(1.0 / np.sqrt(np.maximum(ev, 1e-8) + reg * np.mean(ev))) @ eu.T
        proj_tr.append(Ac @ inv_s)
    H_tr = np.concatenate(proj_tr, axis=1)
    cov = H_tr.T @ H_tr
    vals, vecs = np.linalg.eigh(cov)
    idx = np.argsort(vals)[::-1][:d_out]
    Vt_top = vecs[:, idx]
    G_tr = H_tr @ Vt_top
    rms = max(1e-12, float(np.sqrt(np.mean(G_tr ** 2))))
    return G_tr / rms, vals[idx] / (float(len(views_tr[0])) * float(len(views_tr)))


def run_item4_all4_gcca_agreement(tok, allow_partial: bool = False):
    """Item 4: Per-direction 5-teacher agreement across all 256 All-4 GCCA directions at 30/50/70/85%
    beside one-teacher-row-shuffled baseline (averaged & max across all 5 teachers) + all-5-shuffled null."""
    q_enc = lambda s: tok.encode(s, add_special_tokens=False)

    # Check whether all 4 sub-corpora raw caches exist (World Myth + English Bible + Hebrew Torah + Formal Logic)
    has_tb = all((E265_DIR / "cache" / f"raw_torah_bible_{k}.npz").exists() for k in ALL_7_5FAM)
    if not has_tb and not allow_partial:
        raise FileNotFoundError(
            f"Missing raw_torah_bible_*.npz in {E265_DIR / 'cache'}. Restore via `extract_torah_bible_5fam_mlx.py` "
            "(or pass --allow-partial-all4 for cached World Myth + Formal Logic subset only)."
        )

    def _keep_mask(rows, raw_dict, pfx):
        ks = []
        for i, r in enumerate(rows):
            ns = len(r["segs"])
            ok_m = all(bool(raw_dict[k][f"{pfx}_ok"][i]) and int(raw_dict[k][f"{pfx}_cnt"][i]) == ns for k in ALL_7_5FAM)
            q_ids, q_pts = cl.boundary_token_indices(q_enc, r["segs"], allow_merge_tie=True)
            ks.append(ok_m and (4 <= len(q_ids) <= 512) and (len(q_pts) == ns))
        return np.array(ks, dtype=bool)

    raw_wm = {k: np.load(E264_DIR / "cache" / f"raw_world_myth_{k}.npz", allow_pickle=True) for k in ALL_7_5FAM}
    wm_tr_rows = e264.stratify_balanced([json.loads(l) for l in open(E264_DIR / "data" / "world_myth_train.jsonl") if l.strip()], per_work=100)
    k_wm_tr = _keep_mask(wm_tr_rows, raw_wm, "tr")

    raw_lg = {k: np.load(E266_DIR / "cache" / f"raw_logic_jung_{k}.npz", allow_pickle=True) for k in ALL_7_5FAM}
    lg_tr_rows = [json.loads(l) for l in open(E266_DIR / "data" / "logic_train.jsonl") if l.strip()]
    k_lg_tr = _keep_mask(lg_tr_rows, raw_lg, "tr")

    raw_tb, k_en_tr, k_he_tr = None, None, None
    if has_tb:
        raw_tb = {k: np.load(E265_DIR / "cache" / f"raw_torah_bible_{k}.npz", allow_pickle=True) for k in ALL_7_5FAM}
        en_tr_rows = [json.loads(l) for l in open(E265_DIR / "data" / "bible_en_train.jsonl") if l.strip()]
        he_tr_rows = [json.loads(l) for l in open(E265_DIR / "data" / "torah_he_train.jsonl") if l.strip()]
        k_en_tr = _keep_mask(en_tr_rows, raw_tb, "en_tr")
        k_he_tr = _keep_mask(he_tr_rows, raw_tb, "he_tr")

    ref_all4 = np.load(E266_DIR / "targets_all4_myth_bible_torah_logic_5fam_gcca_gpa.npz", allow_pickle=True) if has_tb else None

    out = {
        "description": (
            "Description only (no new training arm). Per-direction 5-teacher agreement across all 256 "
            "whitened-GCCA canonical directions of the All-4 training target at 30/50/70/85% depth, "
            "compared against one-teacher-row-shuffled GCCA refits (across all 5 choices of shuffled teacher) "
            "and an all-5-shuffled pure-null GCCA refit."
        ),
        "full_all4_exact": bool(has_tb),
        "subcorpora_included": (
            ["world_myth", "bible_en", "torah_he", "formal_logic"] if has_tb
            else ["world_myth", "formal_logic"]
        ),
        "teachers_5": list(TEACHERS_5),
        "by_depth": {},
    }

    for dep in DEPTHS_4:
        Ztr = {}
        for k in TEACHERS_5:
            parts = [cl._slice_keep(raw_wm[k][f"tr_pts_{dep}"], raw_wm[k]["tr_cnt"], raw_wm[k]["tr_ok"], k_wm_tr)]
            if has_tb:
                parts.append(cl._slice_keep(raw_tb[k][f"en_tr_pts_{dep}"], raw_tb[k]["en_tr_cnt"], raw_tb[k]["en_tr_ok"], k_en_tr))
                parts.append(cl._slice_keep(raw_tb[k][f"he_tr_pts_{dep}"], raw_tb[k]["he_tr_cnt"], raw_tb[k]["he_tr_ok"], k_he_tr))
            parts.append(cl._slice_keep(raw_lg[k][f"tr_pts_{dep}"], raw_lg[k]["tr_cnt"], raw_lg[k]["tr_ok"], k_lg_tr))
            Xtr = np.concatenate(parts, axis=0).astype(np.float64)
            Z_k, _, _ = cl.pca_project(Xtr, Xtr[:4], d_out=256)
            Ztr[k] = Z_k

        views = [Ztr[k] for k in TEACHERS_5]
        N = views[0].shape[0]
        # Precompute orthonormal column bases Q_m (N, 256) of centered views via thin QR
        Q_intact = []
        for V in views:
            Vc = V - V.mean(axis=0, keepdims=True)
            Q, _ = np.linalg.qr(Vc, mode="reduced")
            Q_intact.append(Q)

        G_intact, eig_intact = _fit_whitened_gcca_with_eigs(views, d_out=256, reg=0.05)
        parity_err = None
        if ref_all4 is not None:
            ref_g = ref_all4[f"myth5_gcca_{dep}_tr"].astype(np.float64)
            # Match up to column sign flip
            col_cos = np.abs(np.sum(G_intact * ref_g, axis=0) / np.maximum(1e-12, np.linalg.norm(G_intact, axis=0) * np.linalg.norm(ref_g, axis=0)))
            parity_err = round(float(1.0 - col_cos.min()), 6)
            assert parity_err < 1e-3, f"All-4 GCCA parity mismatch at d={dep}%: min_cos={col_cos.min()}"

        ag_intact = _per_direction_teacher_agreement(G_intact, Q_intact)

        # One-teacher row-shuffled GCCA baseline (loop over ALL 5 choices of shuffled teacher m*)
        shuf1_mean_r2_list = []
        shuf1_pair_list = []
        shuf1_eig_list = []
        shuf1_shuf_teacher_r2_list = []
        shuf1_by_teacher = {}
        for m_idx, m_name in enumerate(TEACHERS_5):
            perm = np.random.default_rng(202600 + dep * 10 + m_idx).permutation(N)
            views_s = [views[i][perm] if i == m_idx else views[i] for i in range(5)]
            Q_s = [Q_intact[i][perm] if i == m_idx else Q_intact[i] for i in range(5)]
            G_s, eig_s = _fit_whitened_gcca_with_eigs(views_s, d_out=256, reg=0.05)
            ag_s = _per_direction_teacher_agreement(G_s, Q_s)
            shuf1_mean_r2_list.append(ag_s["mean_r2"])
            shuf1_pair_list.append(ag_s["mean_pair_corr"])
            shuf1_eig_list.append(eig_s)
            shuf1_shuf_teacher_r2_list.append(ag_s["per_teacher_r2"][m_idx])
            shuf1_by_teacher[m_name] = {
                "n_intact_gt_shuf1_mean_r2": int(np.sum(ag_intact["mean_r2"] > ag_s["mean_r2"])),
                "n_intact_gt_shuf1_pair_corr": int(np.sum(ag_intact["mean_pair_corr"] > ag_s["mean_pair_corr"])),
                "max_shuffled_teacher_own_r2": round(float(ag_s["per_teacher_r2"][m_idx].max()), 5),
                "mean_shuffled_teacher_own_r2": round(float(ag_s["per_teacher_r2"][m_idx].mean()), 5),
                "n_intact_min_teacher_gt_shuf_own_max": int(np.sum(ag_intact["min_teacher_r2"] > float(ag_s["per_teacher_r2"][m_idx].max()))),
            }

        shuf1_mean_r2_avg = np.mean(shuf1_mean_r2_list, axis=0)
        shuf1_mean_r2_max = np.max(shuf1_mean_r2_list, axis=0)
        shuf1_pair_avg = np.mean(shuf1_pair_list, axis=0)
        shuf1_pair_max = np.max(shuf1_pair_list, axis=0)
        shuf1_eig_avg = np.mean(shuf1_eig_list, axis=0)
        shuf1_own_max_overall = float(np.max(shuf1_shuf_teacher_r2_list))
        shuf1_own_rank_avg = np.mean(shuf1_shuf_teacher_r2_list, axis=0)

        # All-5 independently shuffled pure-null GCCA floor
        views_null5, Q_null5 = [], []
        for m_idx in range(5):
            perm = np.random.default_rng(909000 + dep * 10 + m_idx).permutation(N)
            views_null5.append(views[m_idx][perm])
            Q_null5.append(Q_intact[m_idx][perm])
        G_n5, eig_n5 = _fit_whitened_gcca_with_eigs(views_null5, d_out=256, reg=0.05)
        ag_n5 = _per_direction_teacher_agreement(G_n5, Q_null5)

        n_clear_rank_avg = int(np.sum(ag_intact["mean_r2"] > shuf1_mean_r2_avg))
        n_clear_rank_all5 = int(np.sum(ag_intact["mean_r2"] > shuf1_mean_r2_max))
        n_clear_pair_avg = int(np.sum(ag_intact["mean_pair_corr"] > shuf1_pair_avg))
        n_clear_pair_all5 = int(np.sum(ag_intact["mean_pair_corr"] > shuf1_pair_max))
        n_clear_min_vs_shuf_own_max = int(np.sum(ag_intact["min_teacher_r2"] > shuf1_own_max_overall))
        n_clear_mean_vs_null5_max = int(np.sum(ag_intact["mean_r2"] > float(ag_n5["mean_r2"].max())))

        print(
            f"[ITEM4 All4 d={dep:2d}% N={N}] parity_err={parity_err} | "
            f"mean_r2[0/63/127/255]={ag_intact['mean_r2'][0]:.3f}/{ag_intact['mean_r2'][63]:.3f}/"
            f"{ag_intact['mean_r2'][127]:.3f}/{ag_intact['mean_r2'][255]:.3f} | "
            f"clear 1-shuf_avg={n_clear_rank_avg}/256 (all5={n_clear_rank_all5}/256) | "
            f"clear pair_avg={n_clear_pair_avg}/256 | "
            f"all5_teachers>shuf_own_max={n_clear_min_vs_shuf_own_max}/256 | "
            f"clear null5_max={n_clear_mean_vs_null5_max}/256 (null5_max={ag_n5['mean_r2'].max():.4f})",
            flush=True,
        )

        out["by_depth"][f"depth_{dep}"] = {
            "n_train_pts": int(N),
            "all4_target_parity_max_1_minus_cos": parity_err,
            "counts_clearing_shuffled_baselines": {
                "n_clear_1teacher_shuf_rank_avg_mean_r2": n_clear_rank_avg,
                "n_clear_1teacher_shuf_rank_all5_mean_r2": n_clear_rank_all5,
                "n_clear_1teacher_shuf_rank_avg_pair_corr": n_clear_pair_avg,
                "n_clear_1teacher_shuf_rank_all5_pair_corr": n_clear_pair_all5,
                "n_all5_teachers_individually_gt_max_shuffled_teacher_r2": n_clear_min_vs_shuf_own_max,
                "n_clear_all5_shuffled_null_max_mean_r2": n_clear_mean_vs_null5_max,
            },
            "summary_quantiles": {
                "intact_mean_r2_dir_1_32_64_128_256": [round(float(ag_intact["mean_r2"][i]), 5) for i in (0, 31, 63, 127, 255)],
                "shuf1_avg_mean_r2_dir_1_32_64_128_256": [round(float(shuf1_mean_r2_avg[i]), 5) for i in (0, 31, 63, 127, 255)],
                "intact_pair_corr_dir_1_32_64_128_256": [round(float(ag_intact["mean_pair_corr"][i]), 5) for i in (0, 31, 63, 127, 255)],
                "shuf1_avg_pair_corr_dir_1_32_64_128_256": [round(float(shuf1_pair_avg[i]), 5) for i in (0, 31, 63, 127, 255)],
                "intact_min_teacher_r2_dir_1_32_64_128_256": [round(float(ag_intact["min_teacher_r2"][i]), 5) for i in (0, 31, 63, 127, 255)],
                "shuf1_shuffled_teacher_own_r2_max_over_256": round(shuf1_own_max_overall, 5),
                "null5_all_shuffled_mean_r2_max_over_256": round(float(ag_n5["mean_r2"].max()), 5),
                "null5_all_shuffled_pair_corr_max_over_256": round(float(ag_n5["mean_pair_corr"].max()), 5),
            },
            "by_shuffled_teacher": shuf1_by_teacher,
            "all_256_directions": {
                "intact_mean_r2": [round(float(x), 5) for x in ag_intact["mean_r2"]],
                "shuf1_avg_mean_r2": [round(float(x), 5) for x in shuf1_mean_r2_avg],
                "shuf1_max_mean_r2": [round(float(x), 5) for x in shuf1_mean_r2_max],
                "intact_min_teacher_r2": [round(float(x), 5) for x in ag_intact["min_teacher_r2"]],
                "shuf1_shuffled_teacher_own_r2_avg": [round(float(x), 5) for x in shuf1_own_rank_avg],
                "intact_mean_pair_corr": [round(float(x), 5) for x in ag_intact["mean_pair_corr"]],
                "shuf1_avg_mean_pair_corr": [round(float(x), 5) for x in shuf1_pair_avg],
                "intact_norm_eig": [round(float(x), 5) for x in eig_intact],
                "shuf1_avg_norm_eig": [round(float(x), 5) for x in shuf1_eig_avg],
                "null5_mean_r2": [round(float(x), 5) for x in ag_n5["mean_r2"]],
            },
        }
    return out


def make_figure10_eigenvalue_spectra(spectra_30_50: dict):
    """Render Figure 10: Normalized PCA Eigenvalue Spectra & Cumulative Variance at 30% and 50% Depth."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 8.5,
        "axes.titlesize": 9.5,
        "axes.labelsize": 8.5,
        "legend.fontsize": 6.8,
        "xtick.labelsize": 7.8,
        "ytick.labelsize": 7.8,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })

    palette = {
        "gemma4_e4b": "#1f77b4",
        "gemma4_31b": "#1f77b4",
        "qwen35_9b": "#2ca02c",
        "qwen38_27b": "#2ca02c",
        "llama31_8b": "#d62728",
        "mistral7b": "#9467bd",
        "inkling2_mini": "#8c564b",
        "phi4_mini": "#ff7f0e",
        "olmo3_7b": "#17becf",
    }
    labels = {
        "gemma4_e4b": "Gemma 4 E4B",
        "gemma4_31b": "Gemma 4 31B",
        "qwen35_9b": "Qwen3.5 9B",
        "qwen38_27b": "Qwen3.8 27B",
        "llama31_8b": "Llama 3.1 8B",
        "mistral7b": "Mistral 7B",
        "inkling2_mini": "Inkling 2 Mini",
        "phi4_mini": "Phi-4-mini (blind)",
        "olmo3_7b": "OLMo 3 7B (blind)",
    }

    cols = [
        ("Sec. 4.1 Mixed Prose", spectra_30_50["sec4_1"]["30pct_full_C5"], spectra_30_50["sec4_1"]["50pct_neutral_C4"]),
        ("World Myth (5-Fam Ladder)", spectra_30_50["world_myth_5fam_6depth"]["depth_30"], spectra_30_50["world_myth_5fam_6depth"]["depth_50"]),
        ("Code (5-Fam Ladder)", spectra_30_50["code_5fam_6depth"]["depth_30"], spectra_30_50["code_5fam_6depth"]["depth_50"]),
    ]

    fig, axes = plt.subplots(2, 3, figsize=(11.5, 5.8), dpi=300, sharex="col")
    for ci, (title, s30, s50) in enumerate(cols):
        ax_top = axes[0, ci]
        ax_bot = axes[1, ci]
        for mk, arr30 in s30.items():
            y30 = np.asarray(arr30, dtype=np.float64)
            xs = np.arange(1, len(y30) + 1)
            c = palette.get(mk, "#333333")
            lbl = labels.get(mk, mk)
            ax_top.loglog(xs, np.maximum(y30, 1e-9), color=c, lw=1.2, alpha=0.9, label=lbl)
            ax_bot.semilogx(xs, 100.0 * np.cumsum(y30), color=c, lw=1.2, alpha=0.9)
            if mk in s50:
                y50 = np.asarray(s50[mk], dtype=np.float64)
                xs50 = np.arange(1, len(y50) + 1)
                ax_top.loglog(xs50, np.maximum(y50, 1e-9), color=c, lw=1.0, ls="--", alpha=0.65)
                ax_bot.semilogx(xs50, 100.0 * np.cumsum(y50), color=c, lw=1.0, ls="--", alpha=0.65)

        for ax in (ax_top, ax_bot):
            ax.axvline(256, color="#222222", ls=":", lw=1.0, alpha=0.85)
            ax.grid(True, which="major", ls=":", alpha=0.35)
        ax_top.set_title(title, fontweight="bold")
        ax_top.set_ylim(1e-6, 0.35)
        ax_bot.axhline(90.0, color="#666666", ls="-.", lw=0.8, alpha=0.7)
        ax_bot.axhline(95.0, color="#999999", ls=":", lw=0.8, alpha=0.7)
        ax_bot.set_ylim(0, 102)
        ax_bot.set_xlim(1, 6000)
        ax_bot.set_xlabel("Principal component rank $i$ (log scale)")
        if ci == 0:
            ax_top.set_ylabel("Normalized eigenvalue $\\lambda_i / \\Sigma_j \\lambda_j$")
            ax_bot.set_ylabel("Cumulative variance explained (%)")
        ax_top.text(280, 0.14, "$k=256$", fontsize=7.2, color="#222222")
        ax_bot.text(280, 12.0, "$k=256$", fontsize=7.2, color="#222222")
        if ci == 2:
            ax_bot.text(1.3, 91.2, "90%", fontsize=6.8, color="#555555")
            ax_bot.text(1.3, 96.2, "95%", fontsize=6.8, color="#666666")
        ax_top.legend(loc="lower left", frameon=True, framealpha=0.88, ncol=1, handlelength=1.4, borderpad=0.3)

    fig.suptitle(
        "Centered-Covariance PCA Eigenvalue Spectra & Cumulative Variance (Solid: 30% Depth; Dashed: 50% Depth; Training Split Only)",
        fontsize=10.2, fontweight="bold", y=0.985,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.96])

    fig_dir = REPO_ROOT / "paper" / "figures"
    arxiv_fig_dir = REPO_ROOT / "paper" / "arxiv" / "figures"
    png_p = fig_dir / "fig10_pca_eigenvalue_spectra.png"
    pdf_p = fig_dir / "fig10_pca_eigenvalue_spectra.pdf"
    arxiv_pdf_p = arxiv_fig_dir / "fig10_pca_eigenvalue_spectra.pdf"
    fig.savefig(png_p, dpi=300)
    fig.savefig(pdf_p)
    plt.close(fig)
    shutil.copy2(pdf_p, arxiv_pdf_p)
    print(f"[FIG10] Saved {png_p}, {pdf_p}, and {arxiv_pdf_p}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=("all", "core", "item4-only"), default="all")
    ap.add_argument("--allow-partial-all4", action="store_true")
    args = ap.parse_args()

    t0 = time.time()
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B")

    rep_p = JPL_V4 / "pca_robustness_and_gcca_spectrum_report.json"
    spec_p = JPL_V4 / "pca_eigenvalue_spectra_30_50.json"
    report = json.loads(rep_p.read_text()) if (args.phase == "item4-only" and rep_p.exists()) else {
        "description": (
            "Reviewer PCA Robustness Suite (CPU-only, cached activations). k = 256 remains the registered "
            "value; nothing here is used to re-select k. Covers (1) training-split-only variance tables across "
            "all Sec. 4.1, World Myth, and Code line-ups and depths, (2) 30%/50% normalized eigenvalue spectra "
            "& Figure 10, (3) Sec. 4.1 sensitivity across k in {32, 64, 128, 256, 512} under all three maps, "
            "and (4) All-4 GCCA 256-direction teacher agreement vs. one-teacher-row-shuffled baseline."
        ),
        "registered_k": 256,
        "used_to_reselect_k": False,
        "pca_method_specification": (
            "Eigen-decomposition of the sample covariance matrix of centered activations (Xc^T Xc / N) "
            "with NO per-dimension standardization; the correlation-matrix eigenvalue-one rule does not apply."
        ),
    }

    if args.phase in ("all", "core"):
        sec41_data = load_sec41_aligned_raw()
        var_tbl, spec_30_50 = run_item1_and_item2(sec41_data, tok)
        spec_payload = {
            "description": "Full sorted eigenvalues normalized by their sum (lambda_i / sum_j lambda_j), fitted strictly on training split only, at 30% and 50% depth.",
            "spectra_30_50": spec_30_50,
        }
        spec_p.write_text(json.dumps(spec_payload, separators=(",", ":")))
        print(f"[ITEM2] Saved {spec_p} ({spec_p.stat().st_size / 1e6:.2f} MB)", flush=True)
        make_figure10_eigenvalue_spectra(spec_30_50)

        report["item1_variance_table"] = var_tbl
        report["item2_eigenvalue_spectra_file"] = spec_p.name
        rep_p.write_text(json.dumps(report, separators=(",", ":")))

        sens = run_item3_k_sensitivity(sec41_data)
        report["item3_sec41_k_sensitivity"] = sens

    if args.phase in ("all", "item4-only"):
        report["item4_all4_gcca_agreement"] = run_item4_all4_gcca_agreement(tok, allow_partial=args.allow_partial_all4)

    report["elapsed_sec"] = round(time.time() - t0, 1)
    # Compact JSON if indented size would exceed 1.8 MB (staying strictly < 2 MB repo limit)
    txt = json.dumps(report, indent=2)
    if len(txt.encode("utf-8")) > 1_800_000:
        txt = json.dumps(report, separators=(",", ":"))
    rep_p.write_text(txt)
    print(f"[PCA_ROBUSTNESS DONE] ({args.phase}) in {time.time() - t0:.1f}s -> {rep_p} ({rep_p.stat().st_size / 1e6:.2f} MB)", flush=True)


if __name__ == "__main__":
    main()
