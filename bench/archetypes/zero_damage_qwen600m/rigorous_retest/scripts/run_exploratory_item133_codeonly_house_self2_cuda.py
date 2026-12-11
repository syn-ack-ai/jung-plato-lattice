#!/usr/bin/env python3
"""
Exploratory Pre-Commit — Section 8.1 Code-Only Falsifier Add-On: HOUSE / SELF2
Completion Geometry (Split-Half Stability & Zero-Shot Neutral-Text Rotation Transfer).

Authority: Author's Reply (2026-12-04 ~15:35 PT) Item 2.
Pre-committed STRICTLY BEFORE any HOUSE/SELF2 capture. Zero training. Zero Mac jobs. Zero paper/ edits.

Scientific Scope & Locked Reading (stated strictly before any capture):
  Tests whether models trained strictly on source code (same 7-model battery, bf16, TF32 OFF)
  carry the completion/resolution axis (HOUSE/SELF2: done minus neglected, 312 paired stories
  across 7 HOUSE categories [233 pairs] + SELF2 [79 pairs]) even if social role geometry is absent.
  Per model and per depth (15/30/50/70/85/90%), reports:
    (a) HOUSE & SELF2 split-half stability (stratified 2-fold cross-story cosine, 200 random
        stratified split-half cosine mean/SD, 2-fold out-of-sample pair accuracy, and
        fold-local length-residualized pair accuracy) vs. `rand_init_2` (paired 10k bootstrap
        95% & 98.75% CIs).
    (b) Zero-shot transfer of HOUSE & SELF2 from a 5-family prose base consensus
        (`gemma4_e4b_base`, `mistral7b_base`, `olmo3_7b_base`, `llama31_8b_base`, `qwen3_1p7b_base`;
        leave-one-out 4-family when scoring `qwen3_1p7b_base`) under the strictly neutral-text
        PCA-256 + GPA orthogonal Procrustes rotation fitted ONLY on the 2,398 non-myth passages
        (`gut + proc + chat`, ZERO `myth` passages) of `passages.jsonl` (`bddc080b`).
        Evaluated via strictly disjoint 2-fold cross-story CV (fit direction on fold A of prose
        models -> score unseen fold B in target model, raw and fold-local length-residualized)
        plus cross-set `HOUSE -> SELF2` zero-shot transfer, against `rand_init_2` (paired 10k
        bootstrap 95% & 98.75% CIs).
  Locked Reading (`2026-12-04 ~15:35 PT`, verbatim):
    `"completion is structural, roles are social"` iff `pure_code_3` clears `rand_init_2` on
    HOUSE (paired 98.75% CI > 0) while failing the locked role-geometry falsifier (on deciding
    B3 `clause_end` `jung_figures`). Evaluated transparently for both (a) split-half HOUSE
    stability, (b) zero-shot HOUSE transfer from prose, and their conjunction (both raw and
    length-residualized beside each other so length deltas cannot masquerade as completion).
  Privacy Firewall: ZERO story text written to JSON, stdout, or logs.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import time
from typing import Any

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import run_exploratory_item133_codeonly_falsifier_cuda as CF

HOUSE_CATS = ("duty", "craft", "diagnosis", "order", "healing", "self", "perfection")
ALL_CATS = HOUSE_CATS + ("self2",)
NEUTRAL_DOMAINS = ("gut", "proc", "chat")
DEPTHS_6 = (15, 30, 50, 70, 85, 90)
MAX_LEN_CAP = 1024
N_BOOT = 10000
SEED_BOOT = 202612041

# Extra 4 prose base families whose bf16 sec41_states_<mk>.npz already exist from Wave B2
# Joined with `qwen3_1p7b_base` (already in the 7-model battery) -> 5-family prose base consensus!
PROSE_EXTRA_4_SPECS: dict[str, dict[str, Any]] = {
    "gemma4_e4b_base": {
        "hf_id": "google/gemma-4-E4B",
        "group": "prose_base_source",
        "trust_remote_code": False,
        "random_init_seed": None,
        "corpus_note": "Prose base source model (Gemma 4 family; Wave B2 sec41_states already on disk)",
    },
    "mistral7b_base": {
        "hf_id": "mistralai/Mistral-7B-v0.3",
        "group": "prose_base_source",
        "trust_remote_code": False,
        "random_init_seed": None,
        "corpus_note": "Prose base source model (Mistral family; Wave B2 sec41_states already on disk)",
    },
    "olmo3_7b_base": {
        "hf_id": "allenai/Olmo-3-1025-7B",
        "group": "prose_base_source",
        "trust_remote_code": False,
        "random_init_seed": None,
        "corpus_note": "Prose base source model (OLMo 3 family; Wave B2 sec41_states already on disk)",
    },
    "llama31_8b_base": {
        "hf_id": "meta-llama/Llama-3.1-8B",
        "group": "prose_base_source",
        "trust_remote_code": False,
        "random_init_seed": None,
        "corpus_note": "Prose base source model (Llama 3.1 family; Wave B2 sec41_states already on disk)",
    },
}

ALL_11_SPECS: dict[str, dict[str, Any]] = {**CF.MODEL_SPECS, **PROSE_EXTRA_4_SPECS}
ALL_11_MODELS = tuple(ALL_11_SPECS.keys())
PROSE_SOURCE_5 = ("gemma4_e4b_base", "mistral7b_base", "olmo3_7b_base", "llama31_8b_base", "qwen3_1p7b_base")


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def unit(v: np.ndarray) -> np.ndarray:
    v = np.asarray(v, dtype=np.float64)
    return v / max(1e-12, float(np.linalg.norm(v)))


def ci_quantile(arr: np.ndarray, alpha: float) -> list[float]:
    return [
        round(float(np.quantile(arr, alpha / 2.0)), 6),
        round(float(np.quantile(arr, 1.0 - alpha / 2.0)), 6),
    ]


def ci95(arr: np.ndarray) -> list[float]:
    return ci_quantile(arr, 0.05)


def ci9875(arr: np.ndarray) -> list[float]:
    return ci_quantile(arr, 0.0125)


def load_house_self2_pairs(arch_dir: Path) -> tuple[list[dict[str, Any]], dict[str, str]]:
    """Load exact 312 paired stories (233 HOUSE + 79 SELF2) matching arch_rot229.load_arch_pairs."""
    sources = [
        (arch_dir / "archstory" / "stories.json", ("duty", "craft", "diagnosis", "order", "healing")),
        (arch_dir / "selfshape" / "pairs" / "stories.json", ("self", "perfection")),
        (arch_dir / "selfshape" / "pairs2" / "stories.json", ("self2",)),
    ]
    pairs: list[dict[str, Any]] = []
    hashes: dict[str, str] = {}
    for path, cats in sources:
        assert path.exists(), f"Missing HOUSE/SELF2 source: {path}"
        hashes[str(path.relative_to(arch_dir))] = sha256_file(path)
        data = json.loads(path.read_text(encoding="utf-8"))
        for cat in cats:
            rows = data[cat]
            for idx, r in enumerate(rows):
                done = str(r["done"]).strip()
                neg = str(r["neglected"]).strip()
                assert done and neg, f"Empty story in {cat}[{idx}]"
                pairs.append({
                    "id": f"{cat}_{idx:03d}",
                    "cat": cat,
                    "done": done,
                    "neglected": neg,
                })
    n_house = sum(1 for p in pairs if p["cat"] in HOUSE_CATS)
    n_self2 = sum(1 for p in pairs if p["cat"] == "self2")
    assert len(pairs) == 312 and n_house == 233 and n_self2 == 79, (len(pairs), n_house, n_self2)
    return pairs, hashes


def fit_pca_256(X_tr: np.ndarray, d_out: int = 256) -> tuple[np.ndarray, np.ndarray, float, np.ndarray]:
    Xd = np.asarray(X_tr, dtype=np.float64)
    mu = Xd.mean(axis=0, keepdims=True)
    Xc = Xd - mu
    n, p = Xc.shape
    k = min(int(d_out), n - 1, p)
    if p <= n:
        cov = (Xc.T @ Xc) / float(n)
        vals, vecs = np.linalg.eigh(cov)
        V = vecs[:, np.argsort(vals)[::-1][:k]]
    else:
        _, _, vt = np.linalg.svd(Xc, full_matrices=False)
        V = vt[:k].T
    Z = Xc @ V
    rms = max(1e-12, float(np.sqrt(np.mean(Z ** 2))))
    return mu, V, rms, Z / rms


def apply_pca(X: np.ndarray, mu: np.ndarray, V: np.ndarray, rms: float) -> np.ndarray:
    return ((np.asarray(X, dtype=np.float64) - mu) @ V) / rms


def fit_procrustes_map(A: np.ndarray, B: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Exact Plato's Key closed-form Orthogonal Procrustes + global Frobenius scale mapping A -> B."""
    A = np.asarray(A, dtype=np.float64)
    B = np.asarray(B, dtype=np.float64)
    mu_a = A.mean(axis=0, keepdims=True)
    mu_b = B.mean(axis=0, keepdims=True)
    Ac = A - mu_a
    Bc = B - mu_b
    U, _, Vt = np.linalg.svd(Bc.T @ Ac, full_matrices=False)
    R = U @ Vt
    s = float(np.linalg.norm(Bc, "fro") / max(1e-12, np.linalg.norm(Ac @ R.T, "fro")))
    return mu_a, mu_b, R, s


def apply_procrustes_map(A: np.ndarray, params: tuple[np.ndarray, np.ndarray, np.ndarray, float]) -> np.ndarray:
    mu_a, mu_b, R, s = params
    return mu_b + s * ((np.asarray(A, dtype=np.float64) - mu_a) @ R.T)


def fit_gpa_consensus(Z_list: list[np.ndarray], n_iters: int = 10) -> np.ndarray:
    C = Z_list[0].copy()
    for _ in range(n_iters):
        aligned = [apply_procrustes_map(Z, fit_procrustes_map(Z, C)) for Z in Z_list]
        C = np.mean(aligned, axis=0)
        C = C - C.mean(axis=0, keepdims=True)
        C = C / max(1e-12, float(np.sqrt(np.mean(C ** 2))))
    aligned = [apply_procrustes_map(Z, fit_procrustes_map(Z, C)) for Z in Z_list]
    raw = np.mean(aligned, axis=0)
    raw = raw - raw.mean(axis=0, keepdims=True)
    return raw / max(1e-12, float(np.sqrt(np.mean(raw ** 2))))


def house_dir(diffs: np.ndarray, cats: np.ndarray) -> np.ndarray:
    ds = [unit(diffs[cats == c].mean(axis=0)) for c in HOUSE_CATS]
    return unit(np.mean(ds, axis=0))


def make_stratified_2fold(cats: np.ndarray) -> np.ndarray:
    folds = np.zeros(len(cats), dtype=np.int32)
    for c in sorted(set(cats.tolist())):
        idx = np.flatnonzero(cats == c)
        folds[idx[1::2]] = 1
    return folds


def fit_length_ols(diffs: np.ndarray, d_len: np.ndarray, n_len: np.ndarray) -> np.ndarray:
    dl = np.asarray(d_len, dtype=np.float64)
    nl = np.asarray(n_len, dtype=np.float64)
    X = np.column_stack([np.ones(len(dl)), dl - nl, np.log(np.maximum(1.0, dl)) - np.log(np.maximum(1.0, nl))])
    coef, _, _, _ = np.linalg.lstsq(X, diffs, rcond=None)
    return coef[1:]


def apply_length_ols(diffs: np.ndarray, d_len: np.ndarray, n_len: np.ndarray, beta_len: np.ndarray) -> np.ndarray:
    dl = np.asarray(d_len, dtype=np.float64)
    nl = np.asarray(n_len, dtype=np.float64)
    X_len = np.column_stack([dl - nl, np.log(np.maximum(1.0, dl)) - np.log(np.maximum(1.0, nl))])
    return diffs - (X_len @ beta_len)


def eval_split_half_stability(
    diffs: np.ndarray,
    d_len: np.ndarray,
    n_len: np.ndarray,
    cats: np.ndarray,
    boot_idx: np.ndarray,
    is_house: bool = True,
    n_rand_splits: int = 200,
    seed: int = 20261204,
) -> dict[str, Any]:
    """Within-model split-half stability (raw & fold-local length-residualized)."""
    folds = make_stratified_2fold(cats)
    m0, m1 = (folds == 0), (folds == 1)

    def _dir(D: np.ndarray, m: np.ndarray) -> np.ndarray:
        return house_dir(D[m], cats[m]) if is_house else unit(D[m].mean(axis=0))

    # Deterministic 2-fold raw
    v0, v1 = _dir(diffs, m0), _dir(diffs, m1)
    cos_det = float(v0 @ v1)
    scores_raw = np.zeros(len(diffs), dtype=np.float64)
    scores_raw[m1] = diffs[m1] @ v0
    scores_raw[m0] = diffs[m0] @ v1
    hits_raw = (scores_raw > 0.0).astype(np.float64)
    boot_raw = hits_raw[boot_idx].mean(axis=1)

    # Fold-local length-residualized 2-fold (zero test-fold OLS leakage)
    scores_lr = np.zeros(len(diffs), dtype=np.float64)
    v_lr = []
    for te_f in (0, 1):
        m_tr = (folds != te_f)
        m_te = (folds == te_f)
        beta = fit_length_ols(diffs[m_tr], d_len[m_tr], n_len[m_tr])
        D_tr_lr = apply_length_ols(diffs[m_tr], d_len[m_tr], n_len[m_tr], beta)
        D_te_lr = apply_length_ols(diffs[m_te], d_len[m_te], n_len[m_te], beta)
        vt = house_dir(D_tr_lr, cats[m_tr]) if is_house else unit(D_tr_lr.mean(axis=0))
        v_lr.append(vt)
        scores_lr[m_te] = D_te_lr @ vt
    cos_det_lr = float(v_lr[0] @ v_lr[1])
    hits_lr = (scores_lr > 0.0).astype(np.float64)
    boot_lr = hits_lr[boot_idx].mean(axis=1)

    # 200 random stratified 50/50 split-halves for cosine stability
    rng = np.random.default_rng(seed)
    cat_indices = {c: np.flatnonzero(cats == c) for c in (HOUSE_CATS if is_house else ("self2",))}
    rand_cos = np.empty(n_rand_splits, dtype=np.float64)
    for r_i in range(n_rand_splits):
        ma = np.zeros(len(diffs), dtype=bool)
        for c, idxs in cat_indices.items():
            perm = rng.permutation(idxs)
            ma[perm[: len(idxs) // 2]] = True
        mb = ~ma
        rand_cos[r_i] = float(_dir(diffs, ma) @ _dir(diffs, mb))

    return {
        "split_half_cos_det": round(cos_det, 6),
        "split_half_cos_rand200_mean": round(float(np.mean(rand_cos)), 6),
        "split_half_cos_rand200_sd": round(float(np.std(rand_cos, ddof=1)), 6),
        "split_half_cos_det_lenres": round(cos_det_lr, 6),
        "pair_acc_raw": round(float(hits_raw.mean()), 6),
        "pair_acc_raw_ci95": ci95(boot_raw),
        "pair_acc_raw_ci9875": ci9875(boot_raw),
        "pair_acc_lenres": round(float(hits_lr.mean()), 6),
        "pair_acc_lenres_ci95": ci95(boot_lr),
        "pair_acc_lenres_ci9875": ci9875(boot_lr),
        "_boot_raw": boot_raw,
        "_boot_lenres": boot_lr,
    }


def eval_zero_shot_transfer(
    src_diffs_list: list[np.ndarray],
    src_lens_list: list[tuple[np.ndarray, np.ndarray]],
    tgt_diffs: np.ndarray,
    tgt_d_len: np.ndarray,
    tgt_n_len: np.ndarray,
    cats: np.ndarray,
    boot_idx: np.ndarray,
    is_house: bool = True,
) -> dict[str, Any]:
    """Strictly disjoint 2-fold zero-shot transfer from prose source ensemble -> target model
    in the shared neutral-text GPA consensus frame (raw & fold-local length-residualized)."""
    folds = make_stratified_2fold(cats)
    scores_raw = np.zeros(len(tgt_diffs), dtype=np.float64)
    scores_lr = np.zeros(len(tgt_diffs), dtype=np.float64)
    cos_raw_folds, cos_lr_folds = [], []

    for te_f in (0, 1):
        m_tr = (folds != te_f)
        m_te = (folds == te_f)
        # Raw transfer
        s_vecs = [house_dir(sd[m_tr], cats[m_tr]) if is_house else unit(sd[m_tr].mean(axis=0)) for sd in src_diffs_list]
        v_src = unit(np.mean(s_vecs, axis=0))
        v_tgt_te = house_dir(tgt_diffs[m_te], cats[m_te]) if is_house else unit(tgt_diffs[m_te].mean(axis=0))
        cos_raw_folds.append(float(v_src @ v_tgt_te))
        scores_raw[m_te] = tgt_diffs[m_te] @ v_src

        # Length-residualized transfer (fold-local OLS on both source & target)
        s_vecs_lr = []
        for sd, (sdl, snl) in zip(src_diffs_list, src_lens_list):
            b_s = fit_length_ols(sd[m_tr], sdl[m_tr], snl[m_tr])
            sd_lr = apply_length_ols(sd[m_tr], sdl[m_tr], snl[m_tr], b_s)
            s_vecs_lr.append(house_dir(sd_lr, cats[m_tr]) if is_house else unit(sd_lr.mean(axis=0)))
        v_src_lr = unit(np.mean(s_vecs_lr, axis=0))
        b_t = fit_length_ols(tgt_diffs[m_tr], tgt_d_len[m_tr], tgt_n_len[m_tr])
        tgt_te_lr = apply_length_ols(tgt_diffs[m_te], tgt_d_len[m_te], tgt_n_len[m_te], b_t)
        v_tgt_te_lr = house_dir(tgt_te_lr, cats[m_te]) if is_house else unit(tgt_te_lr.mean(axis=0))
        cos_lr_folds.append(float(v_src_lr @ v_tgt_te_lr))
        scores_lr[m_te] = tgt_te_lr @ v_src_lr

    hits_raw = (scores_raw > 0.0).astype(np.float64)
    hits_lr = (scores_lr > 0.0).astype(np.float64)
    boot_raw = hits_raw[boot_idx].mean(axis=1)
    boot_lr = hits_lr[boot_idx].mean(axis=1)

    return {
        "zero_shot_cos_raw": round(float(np.mean(cos_raw_folds)), 6),
        "zero_shot_cos_lenres": round(float(np.mean(cos_lr_folds)), 6),
        "pair_acc_raw": round(float(hits_raw.mean()), 6),
        "pair_acc_raw_ci95": ci95(boot_raw),
        "pair_acc_raw_ci9875": ci9875(boot_raw),
        "pair_acc_lenres": round(float(hits_lr.mean()), 6),
        "pair_acc_lenres_ci95": ci95(boot_lr),
        "pair_acc_lenres_ci9875": ci9875(boot_lr),
        "_boot_raw": boot_raw,
        "_boot_lenres": boot_lr,
    }


def _evaluate_completion_structural_reading(
    pure_code_stab_boots: list[np.ndarray],
    rand_init_stab_boots: list[np.ndarray],
    pure_code_stab_pts: list[float],
    rand_init_stab_pts: list[float],
    pure_code_xfer_boots: list[np.ndarray],
    rand_init_xfer_boots: list[np.ndarray],
    pure_code_xfer_pts: list[float],
    rand_init_xfer_pts: list[float],
    role_falsifier_triggered: bool | None,
) -> dict[str, Any]:
    """Locked Reading (`2026-12-04 ~15:35 PT`):
    'completion is structural, roles are social' iff pure_code_3 clears rand_init_2 on HOUSE
    (paired 98.75% CI > 0) while failing the locked role-geometry falsifier."""
    def _contrast(pc_pts, ri_pts, pc_bs, ri_bs):
        pc_m = float(np.mean(pc_pts))
        ri_m = float(np.mean(ri_pts))
        d_b = np.mean(np.stack(pc_bs, axis=0), axis=0) - np.mean(np.stack(ri_bs, axis=0), axis=0)
        c95, c9875 = ci95(d_b), ci9875(d_b)
        return {
            "pure_code_3_mean": round(pc_m, 6),
            "rand_init_2_mean": round(ri_m, 6),
            "pure_code_minus_rand_init": round(pc_m - ri_m, 6),
            "ci95": c95,
            "ci9875": c9875,
            "clears_rand_init_ci9875": bool(c9875[0] > 0.0),
            "clears_rand_init_ci95": bool(c95[0] > 0.0),
        }

    c_stab = _contrast(pure_code_stab_pts, rand_init_stab_pts, pure_code_stab_boots, rand_init_stab_boots)
    c_xfer = _contrast(pure_code_xfer_pts, rand_init_xfer_pts, pure_code_xfer_boots, rand_init_xfer_boots)
    clears_both = bool(c_stab["clears_rand_init_ci9875"] and c_xfer["clears_rand_init_ci9875"])
    clears_either = bool(c_stab["clears_rand_init_ci9875"] or c_xfer["clears_rand_init_ci9875"])
    roles_failed = (role_falsifier_triggered is False)

    if role_falsifier_triggered is None:
        reading_both = "PENDING_ROLE_FALSIFIER_SCORE"
        reading_xfer = "PENDING_ROLE_FALSIFIER_SCORE"
    else:
        reading_both = (
            "COMPLETION_IS_STRUCTURAL_ROLES_ARE_SOCIAL"
            if (clears_both and roles_failed)
            else "NOT_MET"
        )
        reading_xfer = (
            "COMPLETION_IS_STRUCTURAL_ROLES_ARE_SOCIAL"
            if (c_xfer["clears_rand_init_ci9875"] and roles_failed)
            else "NOT_MET"
        )

    return {
        "house_split_half_vs_rand_init_2": c_stab,
        "house_zero_shot_transfer_vs_rand_init_2": c_xfer,
        "clears_rand_init_on_both_stability_and_transfer_ci9875": clears_both,
        "clears_rand_init_on_either_ci9875": clears_either,
        "locked_role_falsifier_triggered": role_falsifier_triggered,
        "reading_strict_both": reading_both,
        "reading_zero_shot_transfer": reading_xfer,
    }


def extract_house_self2(args: argparse.Namespace) -> None:
    import torch
    import extract_partb_108_109_110_111_113b_cuda as PB

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")

    pairs, src_hashes = load_house_self2_pairs(args.arch_dir)
    done_texts = [p["done"] for p in pairs]
    neg_texts = [p["neglected"] for p in pairs]
    cats = np.array([p["cat"] for p in pairs])
    ids = np.array([p["id"] for p in pairs])

    hf_token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    sync_dir: Path | None = args.sync_dir

    model_keys = [m.strip() for m in args.models.split(",") if m.strip()]
    for mk in model_keys:
        assert mk in ALL_11_SPECS, f"Unknown model: {mk}"

    t0_all = time.time()
    summary_p = out_dir / "house_self2_extract_summary.json"
    if sync_dir is not None and (sync_dir / summary_p.name).exists():
        summary = json.loads((sync_dir / summary_p.name).read_text(encoding="utf-8"))
    else:
        summary = {
            "script_sha256": sha256_file(Path(__file__).resolve()),
            "gpu_name": torch.cuda.get_device_name(0),
            "torch_version": torch.__version__,
            "tf32_matmul": False,
            "tf32_cudnn": False,
            "source_hashes": src_hashes,
            "n_pairs": len(pairs),
            "n_house": int(sum(1 for p in pairs if p["cat"] in HOUSE_CATS)),
            "n_self2": int(sum(1 for p in pairs if p["cat"] == "self2")),
            "models": {},
        }

    for idx_m, mk in enumerate(model_keys):
        spec = ALL_11_SPECS[mk]
        f_out = out_dir / f"house_self2_states_{mk}.npz"
        if sync_dir is not None and (sync_dir / f_out.name).exists() and mk in summary.get("models", {}):
            print(f"[SKIP] {mk} already complete in sync dir", flush=True)
            continue

        tm0 = time.time()
        print(f"\n=== [HOUSE:{mk}] Loading {spec['hf_id']} (group={spec['group']}, rand_seed={spec['random_init_seed']}) ===", flush=True)
        model = tok = layers = emb_layer = None
        try:
            model, tok, rev_sha = CF._load_model_bf16_any(spec, hf_token)
            layers, emb_layer = CF.find_decoder_layers_and_embed_any(model)
            max_pos = int(
                getattr(model.config, "max_position_embeddings", None)
                or getattr(model.config, "n_positions", None)
                or MAX_LEN_CAP
            )
            eff_max_len = min(MAX_LEN_CAP, max_pos)

            seqs_d, d_lens, d_emb, d_mean, d_last, d_word, d_clause, d2li = PB._extract_corpus_6depth(
                model, tok, layers, emb_layer, done_texts, DEPTHS_6, batch_size=args.batch_size, max_len=eff_max_len,
            )
            seqs_n, n_lens, n_emb, n_mean, n_last, n_word, n_clause, _ = PB._extract_corpus_6depth(
                model, tok, layers, emb_layer, neg_texts, DEPTHS_6, batch_size=args.batch_size, max_len=eff_max_len,
            )
            bos_audit = PB._check_native_bos_84f_85(mk, tok, seqs_d + seqs_n)

            pack: dict[str, Any] = {
                "cats": cats,
                "ids": ids,
                "done_len": d_lens,
                "neg_len": n_lens,
                "done_emb_mean": d_emb.astype(np.float16),
                "neg_emb_mean": n_emb.astype(np.float16),
            }
            for d in DEPTHS_6:
                pack[f"done_mean_d{d}"] = d_mean[d].astype(np.float16)
                pack[f"neg_mean_d{d}"] = n_mean[d].astype(np.float16)
                pack[f"done_word_d{d}"] = d_word[d].astype(np.float16)
                pack[f"neg_word_d{d}"] = n_word[d].astype(np.float16)
                pack[f"done_clause_d{d}"] = d_clause[d].astype(np.float16)
                pack[f"neg_clause_d{d}"] = n_clause[d].astype(np.float16)
                pack[f"done_last_d{d}"] = d_last[d].astype(np.float16)
                pack[f"neg_last_d{d}"] = n_last[d].astype(np.float16)
            np.savez(f_out, **pack)
            rec = {
                "model_key": mk,
                "hf_id": spec["hf_id"],
                "group": spec["group"],
                "hf_revision_sha": rev_sha,
                "bos_audit": bos_audit,
                "n_layers": len(layers),
                "d_model": int(emb_layer.weight.shape[1]),
                "depth_to_layer_idx": {str(k): int(v) for k, v in d2li.items()},
                "npz_sha256": sha256_file(f_out),
                "elapsed_sec": round(time.time() - tm0, 2),
            }
            summary["models"][mk] = rec
            print(f"  [HOUSE:{mk}] DONE ({rec['elapsed_sec']}s, {f_out.stat().st_size/1e6:.2f} MB, bos={bos_audit['native_bos_status']})", flush=True)
            if sync_dir is not None:
                CF._sync_file(f_out, sync_dir)
                f_out.unlink(missing_ok=True)
        finally:
            model = tok = layers = emb_layer = None
            gc.collect()
            torch.cuda.empty_cache()
            if args.clear_cache and spec["random_init_seed"] is None:
                rem_repos = {ALL_11_SPECS[rm]["hf_id"] for rm in model_keys[idx_m + 1 :]}
                if spec["hf_id"] not in rem_repos:
                    CF._clear_hf_cache_repo(spec["hf_id"])

        summary["total_elapsed_sec"] = round(time.time() - t0_all, 2)
        summary["total_gpu_hours"] = round(summary["total_elapsed_sec"] / 3600.0, 4)
        summary_p.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        if sync_dir is not None:
            CF._sync_file(summary_p, sync_dir)

    flag_p = out_dir / "HOUSE_SELF2_EXTRACT_COMPLETE.flag"
    flag_p.write_text("OK\n", encoding="utf-8")
    if sync_dir is not None:
        CF._sync_file(flag_p, sync_dir)
    print(f"\n[HOUSE_SELF2_EXTRACT_DONE] total_gpu_hours={summary['total_gpu_hours']:.4f}", flush=True)


def _strip_private(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {k: _strip_private(v) for k, v in obj.items() if not str(k).startswith("_")}
    if isinstance(obj, list):
        return [_strip_private(v) for v in obj]
    return obj


def score_house_self2_cpu(args: argparse.Namespace) -> None:
    t0 = time.time()
    pass_sha = sha256_file(args.passages_jsonl)
    assert pass_sha == CF.EXPECTED_PASSAGES_SHA256
    pass_rows = [json.loads(l) for l in args.passages_jsonl.read_text(encoding="utf-8").splitlines() if l.strip()]
    assert len(pass_rows) == 3598
    neutral_mask = np.array([r["domain"] in NEUTRAL_DOMAINS for r in pass_rows], dtype=bool)
    assert int(neutral_mask.sum()) == 2398, f"Expected 2398 neutral passages, got {int(neutral_mask.sum())}"

    # Check optional role-falsifier report to evaluate the locked combined reading
    role_triggered: bool | None = None
    role_report_sha: str | None = None
    if args.role_report_json is not None and args.role_report_json.exists():
        rr = json.loads(args.role_report_json.read_text(encoding="utf-8"))
        role_report_sha = sha256_file(args.role_report_json)
        dec = rr.get("locked_falsifier_readings", {}).get("deciding_primary_reads", {}).get("b3_registered_clause_end_jung_figures")
        if isinstance(dec, dict) and "falsifier_triggered" in dec:
            role_triggered = bool(dec["falsifier_triggered"])

    def _find_sec41(mk: str) -> Path:
        for d in (args.codeonly_sec41_dir, args.prose_sec41_dir):
            p = d / f"sec41_states_{mk}.npz"
            if p.exists():
                return p
        raise FileNotFoundError(f"sec41_states_{mk}.npz not found in {args.codeonly_sec41_dir} or {args.prose_sec41_dir}")

    # Verify all 11 HOUSE/SELF2 NPZs exist
    avail_11 = [m for m in ALL_11_MODELS if (args.house_states_dir / f"house_self2_states_{m}.npz").exists()]
    prose_src = [m for m in PROSE_SOURCE_5 if m in avail_11]
    target_7 = [m for m in CF.ALL_7_MODELS if m in avail_11]
    assert len(prose_src) >= 2 and len(target_7) == 7, (prose_src, target_7)
    print(f"[HOUSE_SCORE] prose_sources={prose_src} | targets={target_7} | role_falsifier_triggered={role_triggered}", flush=True)

    # Shared pair-bootstrap index matrices (exact paired bootstrap across models!)
    rng_b = np.random.default_rng(SEED_BOOT)
    boot_house = rng_b.integers(0, 233, size=(args.n_boot, 233))
    boot_self2 = rng_b.integers(0, 79, size=(args.n_boot, 79))

    # Score across primary `mean` (`mean_excl_tok0`, matching arch_rot229) and companion `word` (`word_mean`)
    pool_specs = (
        ("mean_excl_tok0", "tr_story", "done_mean_d", "neg_mean_d"),
        ("word_mean", "tr_word_mean", "done_word_d", "neg_word_d"),
    )
    results_by_pool: dict[str, Any] = {}
    locked_readings_by_pool: dict[str, Any] = {}

    for pool_name, s41_pref, d_pref, n_pref in pool_specs:
        by_depth: dict[str, Any] = {}
        readings_by_depth: dict[str, Any] = {}

        for d in DEPTHS_6:
            # 1. Fit strictly neutral-text PCA-256 on 2,398 non-myth passages for all 11 models
            pca_params: dict[str, tuple[np.ndarray, np.ndarray, float]] = {}
            Z_neut: dict[str, np.ndarray] = {}
            for mk in avail_11:
                with np.load(_find_sec41(mk), allow_pickle=False) as ds:
                    ok = ds["tr_ok"].astype(bool) & neutral_mask
                    assert int(ok.sum()) == 2398, f"{mk} ok={int(ok.sum())}"
                    X_n = ds[f"{s41_pref}_{d}"][ok].astype(np.float64)
                mu, V, rms, Z = fit_pca_256(X_n, d_out=256)
                pca_params[mk] = (mu, V, rms)
                Z_neut[mk] = Z

            # 2. Fit GPA consensus frame strictly on prose source models' neutral passages
            C_full = fit_gpa_consensus([Z_neut[m] for m in prose_src], n_iters=10)
            rot_to_full = {mk: fit_procrustes_map(Z_neut[mk], C_full) for mk in avail_11}
            # Leave-one-out prose frame when scoring qwen3_1p7b_base (zero self-transfer)
            prose_no_q17 = [m for m in prose_src if m != "qwen3_1p7b_base"]
            C_no_q17 = fit_gpa_consensus([Z_neut[m] for m in prose_no_q17], n_iters=10)
            rot_to_no_q17 = {mk: fit_procrustes_map(Z_neut[mk], C_no_q17) for mk in avail_11}

            # 3. Project HOUSE & SELF2 diffs into neutral PCA-256 (within-model) and GPA frame (zero-shot)
            diffs_pca_h, diffs_pca_s = {}, {}
            diffs_cfull_h, diffs_cfull_s = {}, {}
            diffs_cnoq_h, diffs_cnoq_s = {}, {}
            lens_h, lens_s = {}, {}
            house_cats = None
            self2_cats = None

            for mk in avail_11:
                with np.load(args.house_states_dir / f"house_self2_states_{mk}.npz", allow_pickle=False) as dh:
                    cats_all = dh["cats"].astype(str)
                    h_idx = np.array([c in HOUSE_CATS for c in cats_all], dtype=bool)
                    s_idx = (cats_all == "self2")
                    if house_cats is None:
                        house_cats = cats_all[h_idx]
                        self2_cats = cats_all[s_idx]
                    dl = dh["done_len"].astype(np.float64)
                    nl = dh["neg_len"].astype(np.float64)
                    lens_h[mk] = (dl[h_idx], nl[h_idx])
                    lens_s[mk] = (dl[s_idx], nl[s_idx])

                    Xd = dh[f"{d_pref}{d}"].astype(np.float64)
                    Xn = dh[f"{n_pref}{d}"].astype(np.float64)
                    mu, V, rms = pca_params[mk]
                    Zd, Zn = apply_pca(Xd, mu, V, rms), apply_pca(Xn, mu, V, rms)
                    diffs_pca_h[mk] = Zd[h_idx] - Zn[h_idx]
                    diffs_pca_s[mk] = Zd[s_idx] - Zn[s_idx]

                    Cf_d = apply_procrustes_map(Zd, rot_to_full[mk])
                    Cf_n = apply_procrustes_map(Zn, rot_to_full[mk])
                    diffs_cfull_h[mk] = Cf_d[h_idx] - Cf_n[h_idx]
                    diffs_cfull_s[mk] = Cf_d[s_idx] - Cf_n[s_idx]

                    Cq_d = apply_procrustes_map(Zd, rot_to_no_q17[mk])
                    Cq_n = apply_procrustes_map(Zn, rot_to_no_q17[mk])
                    diffs_cnoq_h[mk] = Cq_d[h_idx] - Cq_n[h_idx]
                    diffs_cnoq_s[mk] = Cq_d[s_idx] - Cq_n[s_idx]

            assert house_cats is not None and self2_cats is not None
            per_m_raw: dict[str, Any] = {}
            for mk in target_7:
                # (a) Split-half stability in model's own neutral-PCA-256 frame
                st_h = eval_split_half_stability(diffs_pca_h[mk], lens_h[mk][0], lens_h[mk][1], house_cats, boot_house, is_house=True, seed=SEED_BOOT + d)
                st_s = eval_split_half_stability(diffs_pca_s[mk], lens_s[mk][0], lens_s[mk][1], self2_cats, boot_self2, is_house=False, seed=SEED_BOOT + d + 1000)

                # (b) Zero-shot transfer from prose source ensemble under neutral-text rotation
                if mk == "qwen3_1p7b_base":
                    src_h = [diffs_cnoq_h[s] for s in prose_no_q17]
                    src_s = [diffs_cnoq_s[s] for s in prose_no_q17]
                    src_lh = [lens_h[s] for s in prose_no_q17]
                    src_ls = [lens_s[s] for s in prose_no_q17]
                    tgt_h, tgt_s = diffs_cnoq_h[mk], diffs_cnoq_s[mk]
                else:
                    src_h = [diffs_cfull_h[s] for s in prose_src]
                    src_s = [diffs_cfull_s[s] for s in prose_src]
                    src_lh = [lens_h[s] for s in prose_src]
                    src_ls = [lens_s[s] for s in prose_src]
                    tgt_h, tgt_s = diffs_cfull_h[mk], diffs_cfull_s[mk]

                xf_h = eval_zero_shot_transfer(src_h, src_lh, tgt_h, lens_h[mk][0], lens_h[mk][1], house_cats, boot_house, is_house=True)
                xf_s = eval_zero_shot_transfer(src_s, src_ls, tgt_s, lens_s[mk][0], lens_s[mk][1], self2_cats, boot_self2, is_house=False)

                # Cross-set HOUSE -> SELF2 zero-shot transfer (prose full HOUSE dir -> target SELF2)
                v_prose_house = unit(np.mean([house_dir(sd, house_cats) for sd in src_h], axis=0))
                h2s_hits = ((tgt_s @ v_prose_house) > 0.0).astype(np.float64)
                h2s_boot = h2s_hits[boot_self2].mean(axis=1)
                h2s = {
                    "pair_acc_raw": round(float(h2s_hits.mean()), 6),
                    "pair_acc_raw_ci95": ci95(h2s_boot),
                    "pair_acc_raw_ci9875": ci9875(h2s_boot),
                    "cos_raw": round(float(v_prose_house @ unit(tgt_s.mean(axis=0))), 6),
                    "_boot_raw": h2s_boot,
                }

                per_m_raw[mk] = {
                    "group": CF.MODEL_SPECS[mk]["group"],
                    "split_half_house": st_h,
                    "split_half_self2": st_s,
                    "zero_shot_house_from_prose": xf_h,
                    "zero_shot_self2_from_prose": xf_s,
                    "zero_shot_house_to_self2_from_prose": h2s,
                }

            # Evaluate locked reading at this depth (raw & length-residualized)
            read_raw = _evaluate_completion_structural_reading(
                pure_code_stab_boots=[per_m_raw[m]["split_half_house"]["_boot_raw"] for m in CF.PURE_CODE_3],
                rand_init_stab_boots=[per_m_raw[m]["split_half_house"]["_boot_raw"] for m in CF.RAND_INIT_2],
                pure_code_stab_pts=[per_m_raw[m]["split_half_house"]["pair_acc_raw"] for m in CF.PURE_CODE_3],
                rand_init_stab_pts=[per_m_raw[m]["split_half_house"]["pair_acc_raw"] for m in CF.RAND_INIT_2],
                pure_code_xfer_boots=[per_m_raw[m]["zero_shot_house_from_prose"]["_boot_raw"] for m in CF.PURE_CODE_3],
                rand_init_xfer_boots=[per_m_raw[m]["zero_shot_house_from_prose"]["_boot_raw"] for m in CF.RAND_INIT_2],
                pure_code_xfer_pts=[per_m_raw[m]["zero_shot_house_from_prose"]["pair_acc_raw"] for m in CF.PURE_CODE_3],
                rand_init_xfer_pts=[per_m_raw[m]["zero_shot_house_from_prose"]["pair_acc_raw"] for m in CF.RAND_INIT_2],
                role_falsifier_triggered=role_triggered,
            )
            read_lr = _evaluate_completion_structural_reading(
                pure_code_stab_boots=[per_m_raw[m]["split_half_house"]["_boot_lenres"] for m in CF.PURE_CODE_3],
                rand_init_stab_boots=[per_m_raw[m]["split_half_house"]["_boot_lenres"] for m in CF.RAND_INIT_2],
                pure_code_stab_pts=[per_m_raw[m]["split_half_house"]["pair_acc_lenres"] for m in CF.PURE_CODE_3],
                rand_init_stab_pts=[per_m_raw[m]["split_half_house"]["pair_acc_lenres"] for m in CF.RAND_INIT_2],
                pure_code_xfer_boots=[per_m_raw[m]["zero_shot_house_from_prose"]["_boot_lenres"] for m in CF.PURE_CODE_3],
                rand_init_xfer_boots=[per_m_raw[m]["zero_shot_house_from_prose"]["_boot_lenres"] for m in CF.RAND_INIT_2],
                pure_code_xfer_pts=[per_m_raw[m]["zero_shot_house_from_prose"]["pair_acc_lenres"] for m in CF.PURE_CODE_3],
                rand_init_xfer_pts=[per_m_raw[m]["zero_shot_house_from_prose"]["pair_acc_lenres"] for m in CF.RAND_INIT_2],
                role_falsifier_triggered=role_triggered,
            )
            readings_by_depth[f"d{d}"] = {"raw": read_raw, "length_residualized": read_lr}
            by_depth[f"d{d}"] = {
                "locked_reading": readings_by_depth[f"d{d}"],
                "per_model": _strip_private(per_m_raw),
            }
            print(
                f"  [HOUSE:{pool_name}:d{d:2d}] stab pc={read_raw['house_split_half_vs_rand_init_2']['pure_code_3_mean']:.3f} "
                f"ri={read_raw['house_split_half_vs_rand_init_2']['rand_init_2_mean']:.3f} | "
                f"xfer pc={read_raw['house_zero_shot_transfer_vs_rand_init_2']['pure_code_3_mean']:.3f} "
                f"ri={read_raw['house_zero_shot_transfer_vs_rand_init_2']['rand_init_2_mean']:.3f} "
                f"(lr={read_lr['house_zero_shot_transfer_vs_rand_init_2']['pure_code_3_mean']:.3f}) | "
                f"q17b xfer={per_m_raw['qwen3_1p7b_base']['zero_shot_house_from_prose']['pair_acc_raw']:.3f}",
                flush=True,
            )

        results_by_pool[pool_name] = by_depth
        locked_readings_by_pool[pool_name] = readings_by_depth

    report = {
        "status": "EXPLORATORY_ITEM133_CODEONLY_HOUSE_SELF2_COMPLETE",
        "authority_ref": "Author's Reply (2026-12-04 ~15:35 PT) Item 2 — HOUSE/SELF2 Code-Only Falsifier Add-On",
        "zero_story_text_stored": True,
        "script_sha256": sha256_file(Path(__file__).resolve()),
        "role_falsifier_report_sha256": role_report_sha,
        "locked_role_falsifier_triggered": role_triggered,
        "prose_source_models": prose_src,
        "target_battery_models": target_7,
        "neutral_rotation_domains": list(NEUTRAL_DOMAINS),
        "n_neutral_passages": 2398,
        "locked_readings_by_pool_and_depth": locked_readings_by_pool,
        "results_by_pool": results_by_pool,
        "elapsed_sec": round(time.time() - t0, 2),
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"\n[HOUSE_SELF2_SCORE_DONE] {args.out_json.name} sha={sha256_file(args.out_json)[:12]} elapsed={report['elapsed_sec']}s", flush=True)


def run_self_test() -> None:
    print("=== Running --mode self_test (CPU only, zero GPU) ===")
    rng = np.random.default_rng(202612042)
    # 1. Verify exact Procrustes orthogonal recovery on synthetic rotated spaces
    A = rng.normal(0.0, 1.0, (400, 32))
    Q, _ = np.linalg.qr(rng.normal(0.0, 1.0, (32, 32)))
    B = 2.5 * (A @ Q.T) + rng.normal(0.0, 0.01, (400, 32))
    params = fit_procrustes_map(A, B)
    B_hat = apply_procrustes_map(A, params)
    rel_err = float(np.linalg.norm(B - B_hat) / np.linalg.norm(B))
    assert rel_err < 0.02, f"Procrustes recovery err too high: {rel_err}"

    # 2. Verify split-half stability + zero-shot transfer on planted signal vs pure noise
    cats = np.array([c for c in HOUSE_CATS for _ in range(30)])
    n_p = len(cats)
    boot_i = rng.integers(0, n_p, size=(1000, n_p))
    v_true = unit(rng.normal(0.0, 1.0, 32))
    dl = rng.integers(40, 80, size=n_p).astype(np.float64)
    nl = rng.integers(40, 80, size=n_p).astype(np.float64)
    D_sig = np.outer(np.ones(n_p), v_true) * 1.2 + rng.normal(0.0, 0.5, (n_p, 32))
    D_src = np.outer(np.ones(n_p), v_true) * 1.2 + rng.normal(0.0, 0.5, (n_p, 32))
    D_rnd = rng.normal(0.0, 0.5, (n_p, 32))

    st_sig = eval_split_half_stability(D_sig, dl, nl, cats, boot_i, is_house=True, n_rand_splits=20, seed=1)
    st_rnd = eval_split_half_stability(D_rnd, dl, nl, cats, boot_i, is_house=True, n_rand_splits=20, seed=2)
    xf_sig = eval_zero_shot_transfer([D_src], [(dl, nl)], D_sig, dl, nl, cats, boot_i, is_house=True)
    xf_rnd = eval_zero_shot_transfer([D_src], [(dl, nl)], D_rnd, dl, nl, cats, boot_i, is_house=True)
    assert st_sig["pair_acc_raw"] > 0.90 and abs(st_rnd["pair_acc_raw"] - 0.5) < 0.15
    assert xf_sig["pair_acc_raw"] > 0.90 and abs(xf_rnd["pair_acc_raw"] - 0.5) < 0.15

    # 3. Verify locked reading ("completion is structural, roles are social")
    r_yes = _evaluate_completion_structural_reading(
        [st_sig["_boot_raw"]] * 3, [st_rnd["_boot_raw"]] * 2, [st_sig["pair_acc_raw"]] * 3, [st_rnd["pair_acc_raw"]] * 2,
        [xf_sig["_boot_raw"]] * 3, [xf_rnd["_boot_raw"]] * 2, [xf_sig["pair_acc_raw"]] * 3, [xf_rnd["pair_acc_raw"]] * 2,
        role_falsifier_triggered=False,
    )
    assert r_yes["reading_strict_both"] == "COMPLETION_IS_STRUCTURAL_ROLES_ARE_SOCIAL"
    r_no_roles = _evaluate_completion_structural_reading(
        [st_sig["_boot_raw"]] * 3, [st_rnd["_boot_raw"]] * 2, [st_sig["pair_acc_raw"]] * 3, [st_rnd["pair_acc_raw"]] * 2,
        [xf_sig["_boot_raw"]] * 3, [xf_rnd["_boot_raw"]] * 2, [xf_sig["pair_acc_raw"]] * 3, [xf_rnd["pair_acc_raw"]] * 2,
        role_falsifier_triggered=True,
    )
    assert r_no_roles["reading_strict_both"] == "NOT_MET"
    r_no_house = _evaluate_completion_structural_reading(
        [st_rnd["_boot_raw"]] * 3, [st_rnd["_boot_raw"]] * 2, [st_rnd["pair_acc_raw"]] * 3, [st_rnd["pair_acc_raw"]] * 2,
        [xf_rnd["_boot_raw"]] * 3, [xf_rnd["_boot_raw"]] * 2, [xf_rnd["pair_acc_raw"]] * 3, [xf_rnd["pair_acc_raw"]] * 2,
        role_falsifier_triggered=False,
    )
    assert r_no_house["reading_strict_both"] == "NOT_MET"

    # 4. Verify HOUSE/SELF2 story files exist and match 312 = 233 + 79 if run from repo
    arch_dir = SCRIPT_DIR.parents[3]
    if (arch_dir / "selfshape" / "pairs" / "stories.json").exists():
        pairs, _ = load_house_self2_pairs(arch_dir)
        assert len(pairs) == 312
    print("  [PASS] Procrustes recovery, split-half stability, zero-shot transfer, & locked reading verified")
    print("SELF_TEST_ALL_PASSED_OK")


def main() -> None:
    repo_arch = SCRIPT_DIR.parents[3]
    ap = argparse.ArgumentParser(description="Exploratory Section 8.1 Code-Only Add-On: HOUSE/SELF2 Stability & Neutral-Rotation Transfer")
    ap.add_argument("--mode", required=True, choices=("self_test", "extract", "score"))
    ap.add_argument("--models", type=str, default=",".join(ALL_11_MODELS))
    ap.add_argument("--arch-dir", type=Path, default=repo_arch)
    ap.add_argument("--passages-jsonl", type=Path, default=repo_arch / "fluent" / "plato" / "passages.jsonl")
    ap.add_argument("--out-dir", type=Path, default=Path("/tmp/house_self2_out"))
    ap.add_argument("--sync-dir", type=Path, default=None)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--clear-cache", action="store_true")
    # Score args
    ap.add_argument("--house-states-dir", type=Path, default=Path("/tmp/item133_codeonly_states/house_self2"))
    ap.add_argument("--codeonly-sec41-dir", type=Path, default=Path("/tmp/item133_codeonly_states/sec41_states"))
    ap.add_argument("--prose-sec41-dir", type=Path, default=Path.home() / "systemone" / "partb_gpu_states" / "sec41_states")
    ap.add_argument("--role-report-json", type=Path, default=SCRIPT_DIR.parent / "v4_reasoning_unlock" / "exploratory_item133_codeonly_falsifier_report.json")
    ap.add_argument("--n-boot", type=int, default=N_BOOT)
    ap.add_argument("--out-json", type=Path, default=SCRIPT_DIR.parent / "v4_reasoning_unlock" / "exploratory_item133_codeonly_house_self2_report.json")
    args = ap.parse_args()

    if args.mode == "self_test":
        run_self_test()
    elif args.mode == "extract":
        extract_house_self2(args)
    else:
        score_house_self2_cpu(args)


if __name__ == "__main__":
    main()
