#!/usr/bin/env python3
"""
Pre-Committed Exploratory — Author's Reply (2026-12-04 ~18:45 PT real time), Item 4 Follow-Up:
  Predictability Confound Check on SWE-smith 240 (`ALL-240` & `LP120`) and Prose `HOUSE ⊥ VAL`.

Tests whether the cross-domain alignment between code-only models' SWE-smith fix direction
(`fixed - buggy`) and prose models' valence-orthogonal completion axis (`HOUSE ⊥ VAL`) in the
frozen T1 `sec41` hub is merely a shared token-predictability (surprisal / NLL) axis.

For each SWE-smith pair (`240` pairs, `fixed = before`, `buggy = after`, polarity verified in
`eval_rigorous.py:650-651` and `run_exploratory_codeonly_val_and_swesmith_cuda.py:751-754`) and
each of the 11 models (`pure_code_3`, `deepseek_coder_6p7b_base`, `rand_init_2`, `PROSE_HOUSE_5`):
  - Exact mean per-token causal NLL (`bf16`, TF32 OFF, native BOS, strict `B = 1` unpadded,
    `fp32` logits/loss over predicted tokens `1..L-1`) of `fixed` and `buggy` (`dNLL = fixed - buggy`).
  - (a) Correlation (`Pearson r`, `Spearman rho`, 10k bootstrap 95% CI) across pairs between each
        pair's projection onto prose consensus `HOUSE ⊥ VAL` in the frozen T1 hub and `dNLL`.
  - (b) `cos(fix, HOUSE ⊥ VAL)` on `LP120` (primary) and `ALL-240` after OLS residualising the
        pair differences on `dNLL` (and on `dNLL + length` `[dl, dlog]`), evaluated against the
        exact same `M = 2,000` covariance-matched random null (`neut_cov_null_q95` & `diff_cov_null_q95`),
        plus companion diagnostics (non-parametric `dNLL >= 0` subset & zero-intercept projection).
  - (c) On the prose side (`233` HOUSE pairs = `466` stories, `PROSE_HOUSE_5`), story-level (`466`,
        plus within-`done` & within-`neglected`) and pair-difference (`233`) correlations between
        `HOUSE ⊥ VAL` projection and mean per-token story NLL.

Locked Reading (Author's Reply 2026-12-04 ~18:45 PT real time, verbatim):
  `"the completion axis is not just predictability"` iff (b) keeps at least half (`>= 50%`) of
  the unresidualised `LP120` cosine AND stays above the null's `q95` for each `pure_code_3` model
  (`codeparrot_1p5b`, `santacoder_1p1b`, `polycoder_2p7b`).

STATUS: EXPLORATORY_PRECOMMITTED_STRICTLY_BEFORE_RUN.
Forward passes only (`bf16`, TF32 OFF, native BOS, zero training, zero `paper/` edits).
Privacy Firewall: ZERO story text, ZERO code text, ZERO absolute paths stored.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import run_exploratory_codeonly_val_and_swesmith_cuda as VS
import run_exploratory_item133_codeonly_falsifier_cuda as CF

DEPTHS_EVAL = (50, 70, 85)
HEADLINE_DEPTHS = (70, 85)
MAX_LEN = 1024
N_BOOT = 10000
SEED_PRED = 202612049

ALL_11_MODELS = VS.ALL_11_MODELS
ALL_11_SPECS = VS.ALL_11_SPECS
T1_HUB_CORE_5 = VS.T1_HUB_CORE_5
PROSE_HOUSE_5 = VS.PROSE_HOUSE_5
PURE_CODE_3 = ("codeparrot_1p5b", "santacoder_1p1b", "polycoder_2p7b")
LEN_PRES_CLASSES = ("func_pm_ctrl_shuffle", "func_pm_ctrl_invert_if", "func_pm_op_change", "func_pm_op_swap")


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def map_states_to_hub(X_native: np.ndarray, hub_entry: dict[str, Any]) -> np.ndarray:
    """Exact affine state map consistent with `VS.map_diffs_to_hub`:
    `map_states_to_hub(A) - map_states_to_hub(B) == map_diffs_to_hub(A - B)`."""
    mu, V, rms = hub_entry["pca"]
    Z_pca = ((np.asarray(X_native, dtype=np.float64) - mu) @ V) / rms
    return VS.apply_procrustes(Z_pca, hub_entry["proc"])


def residualize_ols_keep_intercept(Z: np.ndarray, covariates: list[np.ndarray]) -> np.ndarray:
    """OLS residualisation of pair-difference matrix `Z [N, k]` on `covariates`, preserving the
    intercept `c[0]` (the expected pair difference at covariate = 0). Matches Item 2b's exact
    length-residualisation convention (`run_exploratory_codeonly_val_and_swesmith_cuda.py:978-980`)."""
    Z = np.asarray(Z, dtype=np.float64)
    n = Z.shape[0]
    cols = [np.ones(n, dtype=np.float64)] + [np.asarray(c, dtype=np.float64) for c in covariates]
    X = np.stack(cols, axis=1)
    coef, _, _, _ = np.linalg.lstsq(X, Z, rcond=None)
    cov_contrib = X[:, 1:] @ coef[1:, :]
    return Z - cov_contrib


def residualize_zero_intercept(Z: np.ndarray, x: np.ndarray) -> np.ndarray:
    """Harsh diagnostic: project out raw covariate vector `x` WITHOUT intercept (`x^T Z_res == 0`)."""
    Z = np.asarray(Z, dtype=np.float64)
    x = np.asarray(x, dtype=np.float64)
    denom = float(np.dot(x, x))
    if denom < 1e-12:
        return Z.copy()
    beta = (x @ Z) / denom
    return Z - np.outer(x, beta)


def _pearson_vec(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    ac = a - a.mean()
    bc = b - b.mean()
    den = float(np.linalg.norm(ac) * np.linalg.norm(bc))
    if den < 1e-12:
        return 0.0
    return float(np.dot(ac, bc) / den)


def _rank_avg_ties(a: np.ndarray) -> np.ndarray:
    """Exact average-tie ranks (pure numpy, zero scipy dependency)."""
    a = np.asarray(a, dtype=np.float64)
    n = len(a)
    order = np.argsort(a, kind="mergesort")
    ranks = np.empty(n, dtype=np.float64)
    sorted_a = a[order]
    i = 0
    while i < n:
        j = i + 1
        while j < n and sorted_a[j] == sorted_a[i]:
            j += 1
        avg_rank = 0.5 * (i + j - 1) + 1.0
        ranks[order[i:j]] = avg_rank
        i = j
    return ranks


def _spearman_vec(a: np.ndarray, b: np.ndarray) -> float:
    return _pearson_vec(_rank_avg_ties(a), _rank_avg_ties(b))


def corr_with_boot_ci(
    x: np.ndarray, y: np.ndarray, boot_idx: np.ndarray, is_pair_cluster: bool = False
) -> dict[str, Any]:
    """Pearson r & Spearman rho with exact 95% bootstrap CI (pair-clustered if `is_pair_cluster`)."""
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    r_obs = _pearson_vec(x, y)
    rho_obs = _spearman_vec(x, y)

    # Vectorized bootstrap for Pearson r
    n_b = boot_idx.shape[0]
    r_boot = np.empty(n_b, dtype=np.float64)
    if is_pair_cluster:
        n_p = len(x) // 2
        x0, x1 = x[:n_p], x[n_p:]
        y0, y1 = y[:n_p], y[n_p:]
        for st in range(0, n_b, 1000):
            sl = boot_idx[st : st + 1000]
            xb = np.concatenate([x0[sl], x1[sl]], axis=1)
            yb = np.concatenate([y0[sl], y1[sl]], axis=1)
            xc = xb - xb.mean(axis=1, keepdims=True)
            yc = yb - yb.mean(axis=1, keepdims=True)
            den = np.linalg.norm(xc, axis=1) * np.linalg.norm(yc, axis=1)
            r_boot[st : st + len(sl)] = np.sum(xc * yc, axis=1) / np.maximum(1e-12, den)
    else:
        for st in range(0, n_b, 1000):
            sl = boot_idx[st : st + 1000]
            xb = x[sl]
            yb = y[sl]
            xc = xb - xb.mean(axis=1, keepdims=True)
            yc = yb - yb.mean(axis=1, keepdims=True)
            den = np.linalg.norm(xc, axis=1) * np.linalg.norm(yc, axis=1)
            r_boot[st : st + len(sl)] = np.sum(xc * yc, axis=1) / np.maximum(1e-12, den)

    # 1,000-draw bootstrap for Spearman rho (fast pure-numpy rank correlation)
    n_sp = min(1000, n_b)
    rho_boot = np.empty(n_sp, dtype=np.float64)
    for bi in range(n_sp):
        sl = boot_idx[bi]
        if is_pair_cluster:
            n_p = len(x) // 2
            xb = np.concatenate([x[:n_p][sl], x[n_p:][sl]])
            yb = np.concatenate([y[:n_p][sl], y[n_p:][sl]])
        else:
            xb, yb = x[sl], y[sl]
        rho_boot[bi] = _spearman_vec(xb, yb)

    return {
        "n": int(len(x)),
        "pearson_r": round(r_obs, 5),
        "pearson_r_ci95": VS.ci95(r_boot),
        "spearman_rho": round(rho_obs, 5),
        "spearman_rho_ci95": VS.ci95(rho_boot),
    }


def _compute_text_nlls_b1(model, tok, PB: Any, texts: list[str], max_len: int = MAX_LEN) -> dict[str, np.ndarray]:
    """Exact strict B=1 unpadded mean per-token causal NLL (`bf16` weights, `fp32` logits/loss,
    TF32 OFF, Item 84f/85 native BOS). Zero padding drift!"""
    import torch
    import torch.nn.functional as F

    n = len(texts)
    mean_nll = np.zeros(n, dtype=np.float64)
    n_pred_tok = np.zeros(n, dtype=np.int32)
    n_bytes = np.zeros(n, dtype=np.int32)
    with torch.inference_mode():
        for i, txt in enumerate(texts):
            ids = PB._encode_native_raw(tok, txt, max_len=max_len)
            assert len(ids) >= 2, f"Sequence len < 2 at idx={i}"
            inp = torch.tensor([ids], dtype=torch.long, device="cuda:0")
            logits = model(input_ids=inp, use_cache=False).logits[0, :-1, :].float()
            targets = inp[0, 1:]
            loss_val = float(F.cross_entropy(logits, targets, reduction="mean").item())
            assert np.isfinite(loss_val), f"Non-finite NLL at idx={i}"
            mean_nll[i] = loss_val
            n_pred_tok[i] = len(ids) - 1
            n_bytes[i] = len(txt.encode("utf-8"))
    bpb = (mean_nll * n_pred_tok) / (np.maximum(1, n_bytes) * np.log(2.0))
    return {
        "mean_nll": mean_nll,
        "n_pred_tok": n_pred_tok,
        "n_bytes": n_bytes,
        "bpb": bpb,
    }


def run_extract_nll(args: argparse.Namespace) -> None:
    import torch
    import extract_partb_108_109_110_111_113b_cuda as PB

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")

    out_dir: Path = args.nll_out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    hf_token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")

    swe_items, swe_sha = VS.load_swesmith_240(args.swe_jsonl)
    hs_pairs, hs_hashes = VS.load_house_self2_with_settings(args.arch_dir)
    house_pairs = [r for r in hs_pairs if r["cat"] != "self2"]
    assert len(house_pairs) == 233

    # Exact polarity verified from eval_rigorous.py:650-651 & Item 2b:
    # `before` = fixed working code, `after` = SWE-smith mutated buggy code!
    swe_fixed_texts = [r["before"] for r in swe_items]
    swe_buggy_texts = [r["after"] for r in swe_items]
    house_done_texts = [r["done"] for r in house_pairs]
    house_neg_texts = [r["neglected"] for r in house_pairs]

    models = [m.strip() for m in args.models.split(",") if m.strip()] if args.models else list(ALL_11_MODELS)
    t0_all = time.time()

    for mk in models:
        spec = ALL_11_SPECS[mk]
        is_prose = mk in PROSE_HOUSE_5
        out_p = out_dir / f"pred_nll_{mk}.npz"
        if out_p.exists():
            print(f"[SKIP] {mk} NLL cache exists ({out_p.name})", flush=True)
            continue

        t0 = time.time()
        print(f"\n=== [EXTRACT_NLL:{mk}] {spec['hf_id']} (rand={spec['random_init_seed']}, prose_house={is_prose}) ===", flush=True)
        model = tok = None
        try:
            model, tok, rev = CF._load_model_bf16_any(spec, hf_token)
            res_fix = _compute_text_nlls_b1(model, tok, PB, swe_fixed_texts, max_len=MAX_LEN)
            res_bug = _compute_text_nlls_b1(model, tok, PB, swe_buggy_texts, max_len=MAX_LEN)
            dnll_swe = res_fix["mean_nll"] - res_bug["mean_nll"]

            pack: dict[str, Any] = {
                "swe_fixed_nll": res_fix["mean_nll"],
                "swe_buggy_nll": res_bug["mean_nll"],
                "swe_dnll": dnll_swe,
                "swe_fixed_ntok": res_fix["n_pred_tok"],
                "swe_buggy_ntok": res_bug["n_pred_tok"],
                "swe_fixed_bpb": res_fix["bpb"],
                "swe_buggy_bpb": res_bug["bpb"],
                "meta_json": json.dumps({
                    "model_key": mk,
                    "hf_id": spec["hf_id"],
                    "rev": rev,
                    "random_init_seed": spec["random_init_seed"],
                    "swe_sha256": swe_sha,
                    "house_hashes": hs_hashes,
                    "has_house_nll": is_prose,
                    "elapsed_sec": round(time.time() - t0, 2),
                }),
            }
            if is_prose:
                res_hd = _compute_text_nlls_b1(model, tok, PB, house_done_texts, max_len=MAX_LEN)
                res_hn = _compute_text_nlls_b1(model, tok, PB, house_neg_texts, max_len=MAX_LEN)
                pack["house_done_nll"] = res_hd["mean_nll"]
                pack["house_neg_nll"] = res_hn["mean_nll"]
                pack["house_dnll"] = res_hd["mean_nll"] - res_hn["mean_nll"]
                pack["house_done_ntok"] = res_hd["n_pred_tok"]
                pack["house_neg_ntok"] = res_hn["n_pred_tok"]

            np.savez_compressed(out_p, **pack)
            msg = f"  [DONE:{mk}] swe_fix={res_fix['mean_nll'].mean():.4f} swe_bug={res_bug['mean_nll'].mean():.4f} dNLL={dnll_swe.mean():+.4f} (frac<0={float((dnll_swe<0).mean()):.3f})"
            if is_prose:
                hd = pack["house_done_nll"]
                hn = pack["house_neg_nll"]
                msg += f" | house_done={hd.mean():.4f} neg={hn.mean():.4f} dNLL={(hd-hn).mean():+.4f}"
            print(msg + f" ({time.time()-t0:.1f}s)", flush=True)
        finally:
            model = tok = None
            gc.collect()
            torch.cuda.empty_cache()

    print(f"\n[EXTRACT_NLL_ALL_DONE] total={time.time()-t0_all:.1f}s", flush=True)


def run_score(args: argparse.Namespace) -> None:
    t0 = time.time()
    val_items, val_sha = VS.load_val234_items(args.val_json)
    swe_items, swe_sha = VS.load_swesmith_240(args.swe_jsonl)
    hs_pairs, hs_hashes = VS.load_house_self2_with_settings(args.arch_dir)

    p_rows = [json.loads(l) for l in args.passages_jsonl.read_text(encoding="utf-8").splitlines() if l.strip()]
    neut_idx = np.array([i for i, r in enumerate(p_rows) if str(r.get("domain", "")) in ("gut", "proc", "chat")], dtype=np.int64)
    assert len(neut_idx) == 2398
    rng_s = np.random.default_rng(VS.SEED_VS)
    perm_n = rng_s.permutation(len(neut_idx))
    idx_hub = neut_idx[perm_n[:1400]]
    idx_onb = neut_idx[perm_n[1400:]]

    house_idx = np.array([i for i, r in enumerate(hs_pairs) if r["cat"] != "self2"], dtype=np.int64)
    house_cats = np.array([hs_pairs[i]["cat"] for i in house_idx])
    assert len(house_idx) == 233

    m_sg = np.array([r["group"] == "sentiment_gen" for r in val_items], dtype=bool)
    m_ov = np.array([r["group"] == "outcome_valence" for r in val_items], dtype=bool)
    swe_lp_mask = np.array([r["cls"] in LEN_PRES_CLASSES for r in swe_items], dtype=bool)
    assert int(swe_lp_mask.sum()) == 120

    def _find_sec41(mk: str) -> Path:
        for base in (args.codeonly_sec41_dir, args.prose_sec41_dir):
            cand = base / f"sec41_states_{mk}.npz"
            if cand.exists():
                return cand
        raise FileNotFoundError(f"Missing sec41_states_{mk}.npz")

    hs_z = {mk: np.load(args.house_dir / f"house_self2_states_{mk}.npz") for mk in ALL_11_MODELS}
    val_z = {mk: np.load(args.val_swe_dir / f"val234_states_{mk}.npz") for mk in ALL_11_MODELS}
    swe_z = {mk: np.load(args.val_swe_dir / f"swesmith240_states_{mk}.npz") for mk in ALL_11_MODELS}
    nll_z = {mk: np.load(args.nll_out_dir / f"pred_nll_{mk}.npz", allow_pickle=True) for mk in ALL_11_MODELS}

    # Exact parity check against committed Item 2b report if provided
    ref_2b = None
    if args.item2b_report_json is not None and args.item2b_report_json.exists():
        ref_2b = json.loads(args.item2b_report_json.read_text(encoding="utf-8"))

    rng_b = np.random.default_rng(SEED_PRED)
    boot_all240 = rng_b.integers(0, len(swe_items), size=(N_BOOT, len(swe_items)))
    boot_lp120 = rng_b.integers(0, int(swe_lp_mask.sum()), size=(N_BOOT, int(swe_lp_mask.sum())))
    boot_house233 = rng_b.integers(0, len(house_idx), size=(N_BOOT, len(house_idx)))

    by_depth: dict[str, Any] = {}
    max_parity_err = 0.0

    for d in DEPTHS_EVAL:
        td = time.time()
        # 1. Rebuild exact frozen T1 5-family sec41 hub at depth d (bit-identical to Item 2b!)
        core_hub, core_onb, join_onb = {}, {}, {}
        for mk in T1_HUB_CORE_5:
            X = np.load(_find_sec41(mk))[f"tr_word_mean_{d}"].astype(np.float64)
            core_hub[mk] = X[idx_hub]
            core_onb[mk] = X[idx_onb]
        for mk in ALL_11_MODELS:
            if mk in T1_HUB_CORE_5:
                continue
            X = np.load(_find_sec41(mk))[f"tr_word_mean_{d}"].astype(np.float64)
            join_onb[mk] = X[idx_onb]
        hub = VS.fit_frozen_t1_sec41_hub(core_hub, core_onb, join_onb, k=VS.HUB_K, n_iters=10)

        # 2. Compute exact HOUSE ⊥ VAL direction per model + SWE-smith hub pair diffs
        u_house_p2: dict[str, np.ndarray] = {}
        Z_swe: dict[str, np.ndarray] = {}
        dl_swe: dict[str, np.ndarray] = {}
        dlog_swe: dict[str, np.ndarray] = {}
        Z_h_done: dict[str, np.ndarray] = {}
        Z_h_neg: dict[str, np.ndarray] = {}

        for mk in ALL_11_MODELS:
            hz, vz, sz = hs_z[mk], val_z[mk], swe_z[mk]
            Hd = hz[f"done_mean_d{d}"][house_idx].astype(np.float64)
            Hn = hz[f"neg_mean_d{d}"][house_idx].astype(np.float64)
            Dh = Hd - Hn
            Dv = vz[f"pos_mean_d{d}"].astype(np.float64) - vz[f"neg_mean_d{d}"].astype(np.float64)
            Dsw = sz[f"neg_mean_d{d}"].astype(np.float64) - sz[f"pos_mean_d{d}"].astype(np.float64)

            Zh = VS.map_diffs_to_hub(Dh, hub[mk])
            Zv = VS.map_diffs_to_hub(Dv, hub[mk])
            Qv = VS.orthonormal_basis([VS.unit(Zv[m_sg].mean(0)), VS.unit(Zv[m_ov].mean(0))])
            u_raw = VS.house_cat_balanced_dir(Zh, house_cats)
            u_house_p2[mk] = VS.project_out_vec(u_raw, Qv)
            Z_swe[mk] = VS.map_diffs_to_hub(Dsw, hub[mk])

            if mk in PROSE_HOUSE_5:
                Z_h_done[mk] = map_states_to_hub(Hd, hub[mk])
                Z_h_neg[mk] = map_states_to_hub(Hn, hub[mk])

            sl_fix = sz["neg_len"].astype(np.float64)
            sl_bug = sz["pos_len"].astype(np.float64)
            dl_swe[mk] = sl_fix - sl_bug
            dlog_swe[mk] = np.log(np.maximum(1.0, sl_fix)) - np.log(np.maximum(1.0, sl_bug))

        # 3. Parts (a) & (b) on SWE-smith 240 (`LP120` primary & `ALL-240`) across all 11 models
        per_model_swe: dict[str, Any] = {}
        for mk in ALL_11_MODELS:
            src_prose = [p for p in PROSE_HOUSE_5 if p != mk]
            u_prose_hp2 = VS.unit(np.mean([u_house_p2[p] for p in src_prose], axis=0))
            Z_neut = hub[mk]["Z_neut_hub"]

            dnll = nll_z[mk]["swe_dnll"].astype(np.float64)
            nll_fix = nll_z[mk]["swe_fixed_nll"].astype(np.float64)
            nll_bug = nll_z[mk]["swe_buggy_nll"].astype(np.float64)
            Zm = Z_swe[mk]

            def _eval_subset(mask: np.ndarray, bidx: np.ndarray, seed_base: int) -> dict[str, Any]:
                Zs = Zm[mask]
                dn = dnll[mask]
                dl = dl_swe[mk][mask]
                dlg = dlog_swe[mk][mask]

                proj = Zs @ u_prose_hp2
                part_a = corr_with_boot_ci(proj, dn, bidx, is_pair_cluster=False)

                # Unresidualised & OLS residualised (`dNLL`, and `dNLL + length`)
                Z_res_dn = residualize_ols_keep_intercept(Zs, [dn])
                Z_res_dn_len = residualize_ols_keep_intercept(Zs, [dn, dl, dlg])
                Z_res_zint = residualize_zero_intercept(Zs, dn)

                r_unres = VS.eval_fix_cos_vs_target(Zs, u_prose_hp2, Z_neut, bidx, seed_base + 1)
                r_dn = VS.eval_fix_cos_vs_target(Z_res_dn, u_prose_hp2, Z_neut, bidx, seed_base + 1)
                r_dn_len = VS.eval_fix_cos_vs_target(Z_res_dn_len, u_prose_hp2, Z_neut, bidx, seed_base + 1)
                r_zint = VS.eval_fix_cos_vs_target(Z_res_zint, u_prose_hp2, Z_neut, bidx, seed_base + 1)
                for rr in (r_unres, r_dn, r_dn_len, r_zint):
                    rr.pop("_boot", None)

                # Non-parametric diagnostic: subset where fixed is NOT more predictable than buggy (`dNLL >= 0`)
                m_ge0 = dn >= 0.0
                n_ge0 = int(m_ge0.sum())
                diag_ge0: dict[str, Any] = {"n_pairs_dnll_ge_0": n_ge0}
                if n_ge0 >= 10:
                    b_ge0 = np.random.default_rng(seed_base + 77).integers(0, n_ge0, size=(2000, n_ge0))
                    r_ge0 = VS.eval_fix_cos_vs_target(Zs[m_ge0], u_prose_hp2, Z_neut, b_ge0, seed_base + 1)
                    r_ge0.pop("_boot", None)
                    diag_ge0["alignment"] = r_ge0

                c_un = float(r_unres["cos"])
                c_dn = float(r_dn["cos"])
                c_dl = float(r_dn_len["cos"])
                q95_neut = float(r_dn["neut_cov_null_q95"])
                q95_diff_dn = float(r_dn["diff_cov_null_q95"])
                q95_diff_dl = float(r_dn_len["diff_cov_null_q95"])

                ret_dn = round(c_dn / c_un, 4) if abs(c_un) > 1e-6 else None
                ret_dl = round(c_dl / c_un, 4) if abs(c_un) > 1e-6 else None

                passes_dn_neut = bool(c_un > 0.0 and c_dn >= 0.5 * c_un and c_dn > q95_neut)
                passes_dl_neut = bool(c_un > 0.0 and c_dl >= 0.5 * c_un and c_dl > q95_neut)
                passes_dn_diff = bool(c_un > 0.0 and c_dn >= 0.5 * c_un and c_dn > q95_diff_dn)
                passes_dl_diff = bool(c_un > 0.0 and c_dl >= 0.5 * c_un and c_dl > q95_diff_dl)

                return {
                    "n_pairs": int(mask.sum()),
                    "dnll_stats": {
                        "fixed_nll_mean": round(float(nll_fix[mask].mean()), 5),
                        "buggy_nll_mean": round(float(nll_bug[mask].mean()), 5),
                        "dnll_mean": round(float(dn.mean()), 5),
                        "dnll_sd": round(float(dn.std()), 5),
                        "dnll_median": round(float(np.median(dn)), 5),
                        "frac_fixed_lower_nll": round(float((dn < 0.0).mean()), 5),
                        "n_dnll_ge_0": n_ge0,
                    },
                    "part_a_corr_proj_vs_dnll": part_a,
                    "part_b_unresidualised": r_unres,
                    "part_b_residualised_dnll": r_dn,
                    "part_b_residualised_dnll_plus_len": r_dn_len,
                    "retention_res_dnll_over_unres": ret_dn,
                    "retention_res_dnll_plus_len_over_unres": ret_dl,
                    "passes_model_bar_dnll_neut_q95": passes_dn_neut,
                    "passes_model_bar_dnll_plus_len_neut_q95": passes_dl_neut,
                    "passes_model_bar_dnll_diff_q95": passes_dn_diff,
                    "passes_model_bar_dnll_plus_len_diff_q95": passes_dl_diff,
                    "diag_zero_intercept_proj_out_dnll": r_zint,
                    "diag_nonparametric_dnll_ge_0_subset": diag_ge0,
                }

            res_lp = _eval_subset(swe_lp_mask, boot_lp120, SEED_PRED + d * 100 + 10)
            res_all = _eval_subset(np.ones(len(swe_items), dtype=bool), boot_all240, SEED_PRED + d * 100 + 50)

            if ref_2b is not None and f"d{d}" in ref_2b.get("item2b_swesmith_240_by_depth", {}):
                ref_lp = ref_2b["item2b_swesmith_240_by_depth"][f"d{d}"]["per_model"][mk]["hub_alignment_with_prose"]["PRIMARY_cos_with_prose_HOUSE_perp_VAL_lenpres120"]["cos"]
                err = abs(float(res_lp["part_b_unresidualised"]["cos"]) - float(ref_lp))
                max_parity_err = max(max_parity_err, err)

            per_model_swe[mk] = {
                "group": ALL_11_SPECS[mk]["group"],
                "LP120": res_lp,
                "ALL240": res_all,
            }

        # 4. Part (c): Prose-side story-level & pair-difference NLL vs HOUSE ⊥ VAL for PROSE_HOUSE_5
        per_model_prose_c: dict[str, Any] = {}
        for mk in PROSE_HOUSE_5:
            src_prose = [p for p in PROSE_HOUSE_5 if p != mk]
            u_loo = VS.unit(np.mean([u_house_p2[p] for p in src_prose], axis=0))
            u_own = u_house_p2[mk]

            nll_d = nll_z[mk]["house_done_nll"].astype(np.float64)
            nll_n = nll_z[mk]["house_neg_nll"].astype(np.float64)
            dnll_h = nll_d - nll_n
            nll_all = np.concatenate([nll_d, nll_n])

            Zd = Z_h_done[mk]
            Zn = Z_h_neg[mk]
            Zdiff = Zd - Zn
            Zall = np.concatenate([Zd, Zn], axis=0)

            p_own_all = Zall @ u_own
            p_loo_all = Zall @ u_loo
            p_own_diff = Zdiff @ u_own
            p_loo_diff = Zdiff @ u_loo

            # Check how much of prose HOUSE ⊥ VAL survives residualising pair diffs on dNLL
            Zdiff_res_dn = residualize_ols_keep_intercept(Zdiff, [dnll_h])
            u_res_h = VS.house_cat_balanced_dir(Zdiff_res_dn, house_cats)
            cos_h_surv = float(np.dot(u_res_h, u_own))

            per_model_prose_c[mk] = {
                "house_nll_stats": {
                    "done_nll_mean": round(float(nll_d.mean()), 5),
                    "neglected_nll_mean": round(float(nll_n.mean()), 5),
                    "dnll_done_minus_neg_mean": round(float(dnll_h.mean()), 5),
                    "dnll_sd": round(float(dnll_h.std()), 5),
                    "frac_done_lower_nll": round(float((dnll_h < 0.0).mean()), 5),
                },
                "story_level_466_own_HOUSE_perp_VAL": corr_with_boot_ci(p_own_all, nll_all, boot_house233, is_pair_cluster=True),
                "story_level_466_loo_prose_HOUSE_perp_VAL": corr_with_boot_ci(p_loo_all, nll_all, boot_house233, is_pair_cluster=True),
                "within_done_233_own": corr_with_boot_ci(Zd @ u_own, nll_d, boot_house233, is_pair_cluster=False),
                "within_neglected_233_own": corr_with_boot_ci(Zn @ u_own, nll_n, boot_house233, is_pair_cluster=False),
                "pair_diff_233_own_HOUSE_perp_VAL_vs_dnll": corr_with_boot_ci(p_own_diff, dnll_h, boot_house233, is_pair_cluster=False),
                "pair_diff_233_loo_prose_HOUSE_perp_VAL_vs_dnll": corr_with_boot_ci(p_loo_diff, dnll_h, boot_house233, is_pair_cluster=False),
                "cos_house_dir_after_dnll_res_with_own_unres": round(cos_h_surv, 5),
            }

        # 5. Locked Reading Verdict at depth d (each pure_code_3 model keeps >= 50% of unres LP120 cos AND > null q95)
        pc3_dn_neut = all(per_model_swe[m]["LP120"]["passes_model_bar_dnll_neut_q95"] for m in PURE_CODE_3)
        pc3_dl_neut = all(per_model_swe[m]["LP120"]["passes_model_bar_dnll_plus_len_neut_q95"] for m in PURE_CODE_3)
        pc3_dn_diff = all(per_model_swe[m]["LP120"]["passes_model_bar_dnll_diff_q95"] for m in PURE_CODE_3)
        pc3_dl_diff = all(per_model_swe[m]["LP120"]["passes_model_bar_dnll_plus_len_diff_q95"] for m in PURE_CODE_3)

        by_depth[f"d{d}"] = {
            "locked_reading_verdict": {
                "all_3_pure_code_3_pass_dnll_neut_q95": pc3_dn_neut,
                "all_3_pure_code_3_pass_dnll_plus_len_neut_q95": pc3_dl_neut,
                "all_3_pure_code_3_pass_dnll_diff_q95": pc3_dn_diff,
                "all_3_pure_code_3_pass_dnll_plus_len_diff_q95": pc3_dl_diff,
                "reading_met_both_dnll_and_dnll_len_neut_q95": bool(pc3_dn_neut and pc3_dl_neut),
                "per_pure_code_3_summary_LP120": {
                    m: {
                        "r_proj_dnll": per_model_swe[m]["LP120"]["part_a_corr_proj_vs_dnll"]["pearson_r"],
                        "cos_unres": per_model_swe[m]["LP120"]["part_b_unresidualised"]["cos"],
                        "cos_res_dnll": per_model_swe[m]["LP120"]["part_b_residualised_dnll"]["cos"],
                        "cos_res_dnll_len": per_model_swe[m]["LP120"]["part_b_residualised_dnll_plus_len"]["cos"],
                        "null_q95_neut": per_model_swe[m]["LP120"]["part_b_residualised_dnll"]["neut_cov_null_q95"],
                        "ret_dnll": per_model_swe[m]["LP120"]["retention_res_dnll_over_unres"],
                        "ret_dnll_len": per_model_swe[m]["LP120"]["retention_res_dnll_plus_len_over_unres"],
                        "pass_dnll": per_model_swe[m]["LP120"]["passes_model_bar_dnll_neut_q95"],
                        "pass_dnll_len": per_model_swe[m]["LP120"]["passes_model_bar_dnll_plus_len_neut_q95"],
                    }
                    for m in PURE_CODE_3
                },
            },
            "part_ab_swesmith_per_model": per_model_swe,
            "part_c_prose_house_per_model": per_model_prose_c,
        }
        print(
            f"[d{d:02d}] pure_code_3 LP120 verdict: dnll={pc3_dn_neut}, dnll+len={pc3_dl_neut} "
            + " | ".join(
                f"{m[:5]}: un={per_model_swe[m]['LP120']['part_b_unresidualised']['cos']:+.3f}"
                f"->dn={per_model_swe[m]['LP120']['part_b_residualised_dnll']['cos']:+.3f}"
                f"/dl={per_model_swe[m]['LP120']['part_b_residualised_dnll_plus_len']['cos']:+.3f}"
                f"(q95={per_model_swe[m]['LP120']['part_b_residualised_dnll']['neut_cov_null_q95']:.3f},"
                f"r={per_model_swe[m]['LP120']['part_a_corr_proj_vs_dnll']['pearson_r']:+.2f})"
                for m in PURE_CODE_3
            )
            + f" ({time.time()-td:.1f}s)",
            flush=True,
        )

    if ref_2b is not None:
        assert max_parity_err < 2e-4, f"Unresidualised Item 2b parity mismatch: {max_parity_err}"
        print(f"[PARITY] Exact match with committed Item 2b unresidualised LP120 verified (max_abs_err={max_parity_err:.2e})", flush=True)

    headline_any = any(by_depth[f"d{d}"]["locked_reading_verdict"]["reading_met_both_dnll_and_dnll_len_neut_q95"] for d in HEADLINE_DEPTHS)
    headline_d85 = by_depth["d85"]["locked_reading_verdict"]["reading_met_both_dnll_and_dnll_len_neut_q95"]
    headline_d70 = by_depth["d70"]["locked_reading_verdict"]["reading_met_both_dnll_and_dnll_len_neut_q95"]

    report = {
        "status": "EXPLORATORY_CODEONLY_PREDICTABILITY_CONFOUND_COMPLETE",
        "authority_ref": "Author's Reply (2026-12-04 ~18:45 PT real time) — Item 4 Follow-Up: Predictability Confound",
        "zero_text_stored": True,
        "script_sha256": sha256_file(Path(__file__).resolve()),
        "data_hashes": {"val234": val_sha, "swesmith_240": swe_sha, **hs_hashes},
        "item2b_unres_parity_max_abs_err": round(max_parity_err, 7) if ref_2b is not None else None,
        "locked_reading_definition": (
            "'the completion axis is not just predictability' iff (b) keeps >= 50% of the unresidualised "
            "LP120 cosine AND stays above the covariance-matched random null's q95 for each pure_code_3 model."
        ),
        "headline_verdicts": {
            "d70_completion_axis_not_just_predictability": "MET" if headline_d70 else "NOT_MET",
            "d85_completion_axis_not_just_predictability": "MET" if headline_d85 else "NOT_MET",
            "any_headline_depth_d70_or_d85_met": "MET" if headline_any else "NOT_MET",
        },
        "by_depth": by_depth,
        "elapsed_sec": round(time.time() - t0, 2),
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"\n[SCORE_DONE] {args.out_json.name} sha={sha256_file(args.out_json)[:12]} verdicts={report['headline_verdicts']} elapsed={report['elapsed_sec']}s", flush=True)


def run_self_test(args: argparse.Namespace) -> None:
    print("=== Running Predictability Confound Follow-Up --mode self_test (CPU only) ===")
    rng = np.random.default_rng(SEED_PRED)

    # 1. Exact affine consistency between map_states_to_hub and VS.map_diffs_to_hub
    N_c, D, k = 300, 96, 64
    Xc = rng.standard_normal((N_c, D))
    mu, V, rms, Z = VS.fit_pca_rms1(Xc, k)
    proc = VS.fit_procrustes(Z, rng.standard_normal((N_c, k)))
    h_ent = {"pca": (mu, V, rms), "proc": proc}
    A = rng.standard_normal((30, D))
    B = rng.standard_normal((30, D))
    err_aff = float(np.max(np.abs((map_states_to_hub(A, h_ent) - map_states_to_hub(B, h_ent)) - VS.map_diffs_to_hub(A - B, h_ent))))
    assert err_aff < 1e-12, f"Affine hub consistency failed: {err_aff}"
    print(f"  [PASS] Exact affine hub state-vs-diff parity verified (max_err={err_aff:.2e})")

    # 2. Planted Pure-Predictability Confound MUST FAIL locked reading after OLS dNLL residualisation!
    N = 120
    u_house = VS.unit(rng.standard_normal(k))
    Z_neut = rng.standard_normal((400, k))
    bidx = rng.integers(0, N, size=(1000, N))
    dnll = -0.35 + 0.25 * rng.standard_normal(N)  # fixed is on average more predictable (dNLL < 0)
    # Entire signal is proportional to (-dnll) along u_house -> ZERO true intercept c_0!
    Z_conf = np.outer(-dnll, 2.0 * u_house) + 0.35 * rng.standard_normal((N, k))
    r_conf_a = corr_with_boot_ci(Z_conf @ u_house, dnll, bidx)
    r_conf_un = VS.eval_fix_cos_vs_target(Z_conf, u_house, Z_neut, bidx, 101)
    r_conf_res = VS.eval_fix_cos_vs_target(residualize_ols_keep_intercept(Z_conf, [dnll]), u_house, Z_neut, bidx, 101)
    assert r_conf_a["pearson_r"] < -0.75 and r_conf_un["cos"] > 0.85, (r_conf_a, r_conf_un)
    assert r_conf_res["cos"] < 0.5 * r_conf_un["cos"] and r_conf_res["cos"] < r_conf_res["neut_cov_null_q95"], (r_conf_un["cos"], r_conf_res["cos"], r_conf_res["neut_cov_null_q95"])
    print(f"  [PASS] Pure-predictability confound caught: r={r_conf_a['pearson_r']:+.3f}, cos {r_conf_un['cos']:+.3f} -> {r_conf_res['cos']:+.3f} (< q95={r_conf_res['neut_cov_null_q95']:.3f})")

    # 3. Planted Structural Completion + Predictability MUST PASS locked reading after OLS dNLL+len residualisation!
    dl = rng.standard_normal(N)
    u_orth = VS.project_out_vec(rng.standard_normal(k), VS.orthonormal_basis([u_house]))
    Z_true = 1.2 * u_house[None, :] + np.outer(-dnll, 0.8 * u_house + 0.5 * u_orth) + np.outer(dl, 0.4 * u_orth) + 0.35 * rng.standard_normal((N, k))
    r_tr_un = VS.eval_fix_cos_vs_target(Z_true, u_house, Z_neut, bidx, 102)
    r_tr_res = VS.eval_fix_cos_vs_target(residualize_ols_keep_intercept(Z_true, [dnll, dl]), u_house, Z_neut, bidx, 102)
    assert r_tr_res["cos"] >= 0.5 * r_tr_un["cos"] and r_tr_res["cos"] > r_tr_res["neut_cov_null_q95"], (r_tr_un["cos"], r_tr_res["cos"])
    print(f"  [PASS] True structural completion survives dNLL+len residualisation: cos {r_tr_un['cos']:+.3f} -> {r_tr_res['cos']:+.3f} (> q95={r_tr_res['neut_cov_null_q95']:.3f})")

    # 4. Real benchmark loader check if present
    if args.swe_jsonl is not None and args.swe_jsonl.exists():
        si, _ = VS.load_swesmith_240(args.swe_jsonl)
        assert len(si) == 240 and sum(1 for r in si if r["cls"] in LEN_PRES_CLASSES) == 120
        print("  [PASS] Real swe_code_240.jsonl verified (240 pairs, 120 LP120)")
    print("SELF_TEST_ALL_PASSED_OK")


def main() -> None:
    ap = argparse.ArgumentParser(description="Code-Only Item 4 Follow-Up: Predictability Confound on SWE-smith 240 & Prose HOUSE")
    ap.add_argument("--mode", required=True, choices=("self_test", "extract_nll", "score"))
    ap.add_argument("--val-json", type=Path, default=Path("bench/archetypes/selfshape/valence_ctrl234_data.json"))
    ap.add_argument("--swe-jsonl", type=Path, default=Path("bench/archetypes/exp256_q600/swe_code_240.jsonl"))
    ap.add_argument("--arch-dir", type=Path, default=Path("bench/archetypes"))
    ap.add_argument("--passages-jsonl", type=Path, default=Path("/tmp/passages.jsonl"))
    ap.add_argument("--house-dir", type=Path, default=Path("/tmp/item133_codeonly_states/house_self2"))
    ap.add_argument("--val-swe-dir", type=Path, default=Path("/tmp/item133_codeonly_states/val_and_swesmith"))
    ap.add_argument("--codeonly-sec41-dir", type=Path, default=Path("/tmp/item133_codeonly_states/sec41_states"))
    ap.add_argument("--prose-sec41-dir", type=Path, default=Path("/tmp/sec41_states"))
    ap.add_argument("--nll-out-dir", type=Path, default=Path("/tmp/item133_codeonly_states/pred_nll"))
    ap.add_argument("--item2b-report-json", type=Path, default=None)
    ap.add_argument("--models", type=str, default="")
    ap.add_argument("--out-json", type=Path, default=Path("/tmp/exploratory_codeonly_predictability_confound_report.json"))
    args = ap.parse_args()
    if args.mode == "self_test":
        run_self_test(args)
    elif args.mode == "extract_nll":
        run_extract_nll(args)
    else:
        run_score(args)


if __name__ == "__main__":
    main()
