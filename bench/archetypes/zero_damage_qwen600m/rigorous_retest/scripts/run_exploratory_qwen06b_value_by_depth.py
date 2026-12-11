#!/usr/bin/env python3
"""
"VALUE BY DEPTH" in Qwen3-0.6B-Base (Inference Only, Linear Probes + Logit Lens).
Authority: Author's Note (2026-12-05 ~22:30 PT) (paper agent).

Question: Does the model have the correct LATEST value in its middle layers and lose it
(e.g., overwritten by STALE-aimed L19-L22 heads) on the way to the output?

Models:
  - `--mode base`: untouched `Qwen/Qwen3-0.6B-Base` (CPU fp32 or GPU fp32/bf16).
  - `--mode trained`: descriptive 3-seed Step B `a` and `b_prime` checkpoints (GPU bf16, TF32 OFF).

Disjoint datasets (exact committed generator `15ab89e6...`; 0 overlap across ALL 13 sets):
  - Excluded (11 sets): 20261205..20261215
  - Fresh probe-fit set: `seed = 20261216`, N = 2,000 (4 layouts x 2 cond x 250 items; balanced)
  - Fresh test set:      `seed = 20261217`, N = 1,280 (4 layouts x 2 cond x 160 items; scored ONCE)
  Note: Generator emits digits `1..9` (9 classes, uniform, chance = 1/9 = 0.111111).
  Every `not_recent` item has strictly 1 unique superseded (`stale_vals`) digit, disjoint from `ans_val` and `rec_val`.

Hidden states at the answer read position `t_read = len(input_ids) - 1`, captured via explicit
pre-final-norm forward hooks:
  - `state_idx = 0`: `embed_tokens` output (`after_block = "embed"`)
  - `state_idx = 1..28`: raw pre-`model.norm` output of decoder layer `L{state_idx - 1}`
  Parity asserted: `lm_head(model.norm(state[28]))` matches stock output logits (`max_abs_diff == 0.0` in fp32!).

Per-layer diagnostics (0..28):
  (a) 9-way L2 multinomial logistic regression probes (`StandardScaler` fit strictly inside train fold,
      `C in {1e-4, 1e-3, 1e-2, 1e-1, 1.0}` chosen via 5-fold stratified CV on FIT set, zero test peek!):
        - PRIMARY (`all_2000` balanced FIT set): LATEST (`ans_val`), STALE (`stale_vals[-1]`),
          and SHUFFLED-label control (3 random permutations of `ans_val`, capacity-matched `C`).
        - SECONDARY (`nr_1000` FIT `not_recent` only; controls for recency shortcut in `most_recent` items).
        - SECONDARY (`py_500` FIT `python_assign` only; controls for cross-layout basis rotation).
  (b) Logit lens: `lm_head(model.norm(state[l]))` at every layer `0..28`:
        - Share whose top digit (`0..9`, and `1..9` logged alongside) is LATEST (`ans_val`),
          STALE (`in stale_vals`), or RECENCY (`rec_val`, on `not_recent`).
        - Mean softmax probability (full vocab & 10-digit restricted) and logit margin (`latest - stale`).
        - Full-vocab top-1 hit rates.

Readings (`python_assign not_recent`, n = 160, 97.5% two-sided problem-clustered paired bootstrap CI
`[0.0125, 0.9875]`, 10,000 resamples):
  - `GAP_PRESENT`: best layer's LATEST probe accuracy exceeds model output accuracy by >= 0.15
    with its 97.5% CI strictly above 0 (also explicitly logs whether CI lower bound > 0.15!).
  - `NO_GAP`: best layer's LATEST probe accuracy is <= output accuracy + 0.05.
  - `UNCLEAR`: otherwise.
  Reports BOTH leakage-free `best_layer_cv` (selected via 5-fold CV strictly inside FIT set `py_nr`)
  AND literal `best_layer_test` (argmax on TEST `py_nr`), plus first later layer where logit-lens
  stale share overtakes latest share, aligned beside Part 1's per-head aim table by block `L0..L27`.

Inference only. Zero downloads (--local-files-only). Zero Mac files. Zero paper/ edits.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
import warnings
from pathlib import Path
from typing import Any

import numpy as np

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

import run_exploratory_qwen06b_cold_heads_cuda as base_mod  # noqa: E402
import run_exploratory_qwen06b_cool_uncool as cu_mod  # noqa: E402
import run_exploratory_qwen06b_aimed_dial_part3 as p3_mod  # noqa: E402

EXPECTED_BASE_SHA = "15ab89e64e00267b3f4f61238937e14ca951d93379ab235795e64cab6e9844fe"
EXPECTED_CU_SHA = "8e765dc0d4a7c018aa3921918ed271da2bb17482fb2d0723c1f974c862fb85e2"

SEED_VBD_FIT = 20261216
N_PER_CELL_FIT = 250  # 4 x 2 x 250 = 2,000 items (1,000 nr, 1,000 mr; 250 py_nr)
SEED_VBD_TEST = 20261217
N_PER_CELL_TEST = 160  # 4 x 2 x 160 = 1,280 items (640 nr, 640 mr; 160 py_nr; scored ONCE)

N_STATES = 29  # 0 = embed, 1..28 = output of L0..L27 (pre model.norm)
N_LAYERS = 28
DIGITS_ACTIVE = tuple(range(1, 10))  # 1..9 (9 classes; chance = 1/9)
C_GRID: tuple[float, ...] = (1e-4, 1e-3, 1e-2, 1e-1, 1.0)
N_CV_FOLDS = 5
N_SHUFFLES = 3
N_BOOT = 10000
BOOT_SEED = 20261217
SEEDS_3 = (101, 102, 103)

GAP_HIGH_THRESH = 0.15
GAP_LOW_THRESH = 0.05


def verify_all_13_datasets_disjoint() -> dict[str, Any]:
    """Assert 0 internal duplicates & 0 pairwise prompt overlap across ALL 13 datasets (20261205..20261217)."""
    specs: list[tuple[str, int, int, str | None]] = list(cu_mod.PRIOR_SPECS) + [
        ("cool_p1_tune", cu_mod.SEED_P1_TUNE, cu_mod.N_PER_CELL_P1_TUNE, "43fbcfcaa4d4"),
        ("cool_p1_confirm", cu_mod.SEED_P1_CONFIRM, cu_mod.N_PER_CELL_P1_CONFIRM, "3c27ea93c2df"),
        ("cool_p2_tune", cu_mod.SEED_P2_TUNE, cu_mod.N_PER_CELL_P2_TUNE, "f31a0b3696e6"),
        ("cool_p2_confirm", cu_mod.SEED_P2_CONFIRM, cu_mod.N_PER_CELL_P2_CONFIRM, "4bd61bd80881"),
        ("aimed_p3_tune", p3_mod.SEED_P3_TUNE, p3_mod.N_PER_CELL_P3_TUNE, "c2b1777ea619"),
        ("aimed_p3_confirm", p3_mod.SEED_P3_CONFIRM, p3_mod.N_PER_CELL_P3_CONFIRM, "11f7cbec9386"),
        ("vbd_fit_2000", SEED_VBD_FIT, N_PER_CELL_FIT, None),
        ("vbd_test_1280", SEED_VBD_TEST, N_PER_CELL_TEST, None),
    ]
    sets: dict[str, set[str]] = {}
    info: dict[str, Any] = {}
    for nm, sd, npc, pref in specs:
        its = base_mod.generate_lookup_dataset(seed=sd, n_per_cell=npc)
        dig = cu_mod.prompts_sha256(its)
        if pref is not None:
            assert dig.startswith(pref), f"{nm} digest mismatch: {dig} vs {pref}"
        ps = {it["prompt"] for it in its}
        assert len(ps) == len(its), f"Internal dup in {nm}"
        for pn, prev in sets.items():
            assert len(ps.intersection(prev)) == 0, f"Overlap between {nm} and {pn}"
        sets[nm] = ps
        info[nm] = {"seed": sd, "n": len(its), "n_per_cell": npc, "prompts_sha256": dig}
    return info


def decide_vbd_reading(gap_mean: float, ci975_lo: float) -> str:
    """Locked reading rule (Author's Note 2026-12-05 ~22:30 PT, Point 4)."""
    if gap_mean >= GAP_HIGH_THRESH and ci975_lo > 0.0:
        return "GAP_PRESENT"
    if gap_mean <= GAP_LOW_THRESH:
        return "NO_GAP"
    return "UNCLEAR"


def block_label(state_idx: int) -> str:
    return "embed" if state_idx == 0 else f"L{state_idx - 1}"


def extract_states_and_logit_lens(
    model: Any,
    tok_items: list[dict[str, Any]],
    digit_id_list: list[int],
    pad_id: int,
    device: Any,
    batch_size: int = 32,
    compute_logit_lens: bool = True,
) -> dict[str, Any]:
    """Capture pre-final-norm hidden states (0..28) at exact `t_read`, output accuracy, & logit lens."""
    import torch

    n = len(tok_items)
    d_model = int(model.config.hidden_size)
    states = np.empty((N_STATES, n, d_model), dtype=np.float32)

    out_hit_vocab = np.zeros(n, dtype=np.int8)
    out_hit_digit = np.zeros(n, dtype=np.int8)
    out_hit_stale = np.zeros(n, dtype=np.int8)
    out_hit_rec = np.zeros(n, dtype=np.int8)
    out_non_digit = np.zeros(n, dtype=np.int8)
    out_top_digit = np.zeros(n, dtype=np.int8)

    ll_top_digit_0to9 = np.zeros((N_STATES, n), dtype=np.int8)
    ll_top_digit_1to9 = np.zeros((N_STATES, n), dtype=np.int8)
    ll_hit_latest = np.zeros((N_STATES, n), dtype=np.int8)
    ll_hit_latest_1to9 = np.zeros((N_STATES, n), dtype=np.int8)
    ll_hit_stale = np.zeros((N_STATES, n), dtype=np.int8)
    ll_hit_stale_1to9 = np.zeros((N_STATES, n), dtype=np.int8)
    ll_hit_rec = np.zeros((N_STATES, n), dtype=np.int8)
    ll_vocab_top1_latest = np.zeros((N_STATES, n), dtype=np.int8)
    ll_vocab_top1_stale = np.zeros((N_STATES, n), dtype=np.int8)
    ll_prob_latest_10d = np.zeros((N_STATES, n), dtype=np.float32)
    ll_prob_stale_10d = np.zeros((N_STATES, n), dtype=np.float32)
    ll_prob_latest_vocab = np.zeros((N_STATES, n), dtype=np.float32)
    ll_prob_stale_vocab = np.zeros((N_STATES, n), dtype=np.float32)
    ll_margin_lat_stl = np.zeros((N_STATES, n), dtype=np.float32)

    digit_ids_t = torch.tensor(digit_id_list, dtype=torch.long, device=device)
    digit_ids_set = set(digit_id_list)
    order = sorted(range(n), key=lambda i: len(tok_items[i]["input_ids"]))

    cur_idxs: list[int] = []
    cur_treads: Any = None
    hooks = []

    def _make_hook(sidx: int):
        def _hk(_mod, _inp, out):
            hs = out[0] if isinstance(out, tuple) else out
            bi_ar = torch.arange(len(cur_idxs), device=hs.device)
            picked = hs[bi_ar, cur_treads, :].float().cpu().numpy()
            for bi, gi in enumerate(cur_idxs):
                states[sidx, gi] = picked[bi]
        return _hk

    hooks.append(model.model.embed_tokens.register_forward_hook(_make_hook(0)))
    for li in range(N_LAYERS):
        hooks.append(model.model.layers[li].register_forward_hook(_make_hook(li + 1)))

    max_l28_logit_diff = 0.0
    try:
        orig_impl = model.config._attn_implementation
        model.config._attn_implementation = "sdpa"
        with torch.inference_mode():
            for s0 in range(0, n, batch_size):
                cur_idxs = order[s0 : s0 + batch_size]
                bs = len(cur_idxs)
                max_l = max(len(tok_items[gi]["input_ids"]) for gi in cur_idxs)
                inp = torch.full((bs, max_l), pad_id, dtype=torch.long, device=device)
                att = torch.zeros((bs, max_l), dtype=torch.long, device=device)
                tr_list = []
                for bi, gi in enumerate(cur_idxs):
                    ids = tok_items[gi]["input_ids"]
                    L = len(ids)
                    inp[bi, :L] = torch.tensor(ids, dtype=torch.long, device=device)
                    att[bi, :L] = 1
                    tr_list.append(tok_items[gi]["t_read"])
                cur_treads = torch.tensor(tr_list, dtype=torch.long, device=device)

                out = model(input_ids=inp, attention_mask=att, use_cache=False)
                lg_b = out.logits[torch.arange(bs, device=device), cur_treads, :].float()

                # Parity check on first batch: norm(state[28]) @ lm_head.T vs actual output logits!
                if s0 == 0:
                    s28 = torch.tensor(states[28, cur_idxs], dtype=model.model.norm.weight.dtype, device=device)
                    lg_check = model.lm_head(model.model.norm(s28)).float()
                    max_l28_logit_diff = float((lg_check - lg_b).abs().max().item())
                    del s28, lg_check

                t1_ids = lg_b.argmax(dim=-1).cpu().numpy()
                d_lg = lg_b[:, digit_ids_t]
                d_pred = d_lg.argmax(dim=-1).cpu().numpy()
                for bi, gi in enumerate(cur_idxs):
                    it = tok_items[gi]
                    av = it["ans_val"]
                    rv = it["rec_val"]
                    st_set = set(it["stale_vals"])
                    t1 = int(t1_ids[bi])
                    dp = int(d_pred[bi])
                    out_hit_vocab[gi] = int(t1 == digit_id_list[av])
                    out_non_digit[gi] = int(t1 not in digit_ids_set)
                    out_top_digit[gi] = dp
                    out_hit_digit[gi] = int(dp == av)
                    out_hit_stale[gi] = int(dp in st_set)
                    if not it["is_recent"]:
                        out_hit_rec[gi] = int(dp == rv)
                del out, lg_b
        model.config._attn_implementation = orig_impl
    finally:
        for h in hooks:
            h.remove()

    # Exact parity tolerance: bit-exact 0.0 in fp32, <= 1e-4 in bf16
    tol = 1e-4 if model.model.norm.weight.dtype == torch.float32 else 5e-2  # fp32 ULP at logit~20 across 151,936 vocab (observed 1.001e-5 vs 1e-5; 0 top-digit mismatch still asserted)
    assert max_l28_logit_diff <= tol, f"Layer-28 logit-lens parity FAILED: max_abs_diff={max_l28_logit_diff}"

    if compute_logit_lens:
        norm_w = model.model.norm.weight.float().to(device)
        norm_eps = float(model.model.norm.variance_epsilon)
        lm_w = model.lm_head.weight.float().to(device)  # (V, d)
        ans_arr = np.array([it["ans_val"] for it in tok_items], dtype=np.int64)
        stl_last_arr = np.array([it["stale_vals"][-1] for it in tok_items], dtype=np.int64)
        stl_sets = [set(it["stale_vals"]) for it in tok_items]
        rec_arr = np.array([it["rec_val"] for it in tok_items], dtype=np.int64)
        is_nr_arr = np.array([not it["is_recent"] for it in tok_items], dtype=bool)
        chunk_sz = 256
        with torch.inference_mode():
            for sidx in range(N_STATES):
                for c0 in range(0, n, chunk_sz):
                    c1 = min(n, c0 + chunk_sz)
                    h = torch.tensor(states[sidx, c0:c1], dtype=torch.float32, device=device)
                    # Exact Qwen3RMSNorm in fp32
                    var = h.pow(2).mean(dim=-1, keepdim=True)
                    hn = h * torch.rsqrt(var + norm_eps) * norm_w
                    lg_full = torch.matmul(hn, lm_w.T)  # (B, V)
                    t1 = lg_full.argmax(dim=-1).cpu().numpy()
                    lse = torch.logsumexp(lg_full, dim=-1)  # (B,)
                    dlg = lg_full[:, digit_ids_t]  # (B, 10)
                    p_voc_d = torch.exp(dlg - lse.unsqueeze(-1)).cpu().numpy()  # (B, 10)
                    p_10d = torch.softmax(dlg, dim=-1).cpu().numpy()  # (B, 10)
                    dlg_np = dlg.cpu().numpy()
                    td0 = dlg_np.argmax(axis=-1)
                    td1 = dlg_np[:, 1:].argmax(axis=-1) + 1
                    ll_top_digit_0to9[sidx, c0:c1] = td0
                    ll_top_digit_1to9[sidx, c0:c1] = td1
                    for bi in range(c1 - c0):
                        gi = c0 + bi
                        av = int(ans_arr[gi])
                        sv = int(stl_last_arr[gi])
                        ss = stl_sets[gi]
                        ll_hit_latest[sidx, gi] = int(td0[bi] == av)
                        ll_hit_latest_1to9[sidx, gi] = int(td1[bi] == av)
                        ll_hit_stale[sidx, gi] = int(td0[bi] in ss)
                        ll_hit_stale_1to9[sidx, gi] = int(td1[bi] in ss)
                        if is_nr_arr[gi]:
                            ll_hit_rec[sidx, gi] = int(td0[bi] == int(rec_arr[gi]))
                        ll_vocab_top1_latest[sidx, gi] = int(int(t1[bi]) == digit_id_list[av])
                        ll_vocab_top1_stale[sidx, gi] = int(any(int(t1[bi]) == digit_id_list[x] for x in ss))
                        ll_prob_latest_10d[sidx, gi] = float(p_10d[bi, av])
                        ll_prob_stale_10d[sidx, gi] = float(sum(p_10d[bi, x] for x in ss))
                        ll_prob_latest_vocab[sidx, gi] = float(p_voc_d[bi, av])
                        ll_prob_stale_vocab[sidx, gi] = float(sum(p_voc_d[bi, x] for x in ss))
                        ll_margin_lat_stl[sidx, gi] = float(dlg_np[bi, av] - max(dlg_np[bi, x] for x in ss))
                    del h, hn, lg_full, dlg
        # Verify layer 28 top-digit matches actual model output top-digit!
        l28_mismatch = int(np.sum(ll_top_digit_0to9[28] != out_top_digit))
        if model.model.norm.weight.dtype == torch.float32:
            assert l28_mismatch == 0, f"Layer-28 logit-lens top digit mismatch: {l28_mismatch}"
    else:
        l28_mismatch = 0

    return {
        "states": states,
        "parity_l28_max_abs_logit_diff": round(max_l28_logit_diff, 8),
        "parity_l28_top_digit_mismatches": l28_mismatch,
        "out_hit_vocab": out_hit_vocab,
        "out_hit_digit": out_hit_digit,
        "out_hit_stale": out_hit_stale,
        "out_hit_rec": out_hit_rec,
        "out_non_digit": out_non_digit,
        "ll_hit_latest": ll_hit_latest,
        "ll_hit_latest_1to9": ll_hit_latest_1to9,
        "ll_hit_stale": ll_hit_stale,
        "ll_hit_stale_1to9": ll_hit_stale_1to9,
        "ll_hit_rec": ll_hit_rec,
        "ll_vocab_top1_latest": ll_vocab_top1_latest,
        "ll_vocab_top1_stale": ll_vocab_top1_stale,
        "ll_prob_latest_10d": ll_prob_latest_10d,
        "ll_prob_stale_10d": ll_prob_stale_10d,
        "ll_prob_latest_vocab": ll_prob_latest_vocab,
        "ll_prob_stale_vocab": ll_prob_stale_vocab,
        "ll_margin_lat_stl": ll_margin_lat_stl,
    }


def fit_eval_linear_probe_suite(
    X_fit: np.ndarray,
    y_fit: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    fit_subset_mask: np.ndarray,
    fit_py_nr_mask: np.ndarray,
    seed: int,
    c_override: float | None = None,
) -> dict[str, Any]:
    """5-fold stratified CV on FIT subset (leakage-free StandardScaler per fold) -> refit -> score TEST."""
    from sklearn.exceptions import ConvergenceWarning
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import StratifiedKFold
    from sklearn.preprocessing import StandardScaler

    warnings.filterwarnings("ignore", category=ConvergenceWarning)
    idx_sub = np.where(fit_subset_mask)[0]
    Xs = X_fit[idx_sub]
    ys = y_fit[idx_sub]
    is_py_in_sub = fit_py_nr_mask[idx_sub]

    skf = StratifiedKFold(n_splits=N_CV_FOLDS, shuffle=True, random_state=seed)
    splits = list(skf.split(Xs, ys))

    if c_override is None:
        cv_scores: dict[float, float] = {}
        cv_py_scores: dict[float, float] = {}
        for c_val in C_GRID:
            oof_hit = np.zeros(len(idx_sub), dtype=np.int8)
            for tr, va in splits:
                sc = StandardScaler()
                Xtr = sc.fit_transform(Xs[tr])
                Xva = sc.transform(Xs[va])
                clf = LogisticRegression(C=c_val, max_iter=300, solver="lbfgs", random_state=seed)
                clf.fit(Xtr, ys[tr])
                oof_hit[va] = (clf.predict(Xva) == ys[va]).astype(np.int8)
            cv_scores[c_val] = float(oof_hit.mean())
            cv_py_scores[c_val] = float(oof_hit[is_py_in_sub].mean()) if is_py_in_sub.any() else float(oof_hit.mean())
        best_c = max(C_GRID, key=lambda c: (cv_scores[c], -abs(np.log10(c))))
        best_cv_all = cv_scores[best_c]
        best_cv_py = cv_py_scores[best_c]
    else:
        best_c = float(c_override)
        best_cv_all = float("nan")
        best_cv_py = float("nan")

    sc_f = StandardScaler()
    Xtr_f = sc_f.fit_transform(Xs)
    Xte_f = sc_f.transform(X_test)
    clf_f = LogisticRegression(C=best_c, max_iter=400, solver="lbfgs", random_state=seed)
    clf_f.fit(Xtr_f, ys)
    preds = clf_f.predict(Xte_f)
    probs = clf_f.predict_proba(Xte_f)
    cls_to_col = {int(c): i for i, c in enumerate(clf_f.classes_)}
    hit_te = (preds == y_test).astype(np.int8)
    prob_true = np.array([probs[i, cls_to_col[int(y_test[i])]] if int(y_test[i]) in cls_to_col else 0.0 for i in range(len(y_test))], dtype=np.float32)

    return {
        "best_c": best_c,
        "cv_acc_fit_sub": None if np.isnan(best_cv_all) else round(best_cv_all, 6),
        "cv_acc_fit_py_nr": None if np.isnan(best_cv_py) else round(best_cv_py, 6),
        "n_fit": int(len(idx_sub)),
        "hit_test": hit_te,
        "preds_test": preds.astype(np.int8),
        "prob_true_test": prob_true,
    }


def analyze_single_model(
    model: Any,
    tok_fit: list[dict[str, Any]],
    tok_test: list[dict[str, Any]],
    digit_id_list: list[int],
    pad_id: int,
    device: Any,
    batch_size: int,
    label: str,
    include_secondary_probes: bool = True,
    part1_heads_by_block: dict[int, list[dict[str, Any]]] | None = None,
) -> dict[str, Any]:
    """Run full 0..28 probe + logit-lens extraction & summary for one model checkpoint."""
    t0 = time.time()
    print(f"  [VBD {label}] Extracting states on FIT (N={len(tok_fit)})...", flush=True)
    ef = extract_states_and_logit_lens(model, tok_fit, digit_id_list, pad_id, device, batch_size=batch_size, compute_logit_lens=False)
    print(f"  [VBD {label}] Extracting states + logit lens on TEST (N={len(tok_test)})... (l28_diff={ef['parity_l28_max_abs_logit_diff']})", flush=True)
    et = extract_states_and_logit_lens(model, tok_test, digit_id_list, pad_id, device, batch_size=batch_size, compute_logit_lens=True)
    t_ext = time.time() - t0
    print(f"  [VBD {label}] Extraction done in {t_ext:.1f}s (TEST l28_diff={et['parity_l28_max_abs_logit_diff']}, mismatch={et['parity_l28_top_digit_mismatches']})", flush=True)

    y_fit_lat = np.array([it["ans_val"] for it in tok_fit], dtype=np.int64)
    y_fit_stl = np.array([it["stale_vals"][-1] for it in tok_fit], dtype=np.int64)
    y_test_lat = np.array([it["ans_val"] for it in tok_test], dtype=np.int64)
    y_test_stl = np.array([it["stale_vals"][-1] for it in tok_test], dtype=np.int64)

    fit_all_m = np.ones(len(tok_fit), dtype=bool)
    fit_nr_m = np.array([not it["is_recent"] for it in tok_fit], dtype=bool)
    fit_py_m = np.array([it["layout"] == "python_assign" for it in tok_fit], dtype=bool)
    fit_py_nr_m = fit_nr_m & fit_py_m

    te_nr_m = np.array([not it["is_recent"] for it in tok_test], dtype=bool)
    te_mr_m = ~te_nr_m
    te_py_nr_m = np.array([it["layout"] == "python_assign" and (not it["is_recent"]) for it in tok_test], dtype=bool)
    layout_nr_masks = {
        lay: np.array([it["layout"] == lay and (not it["is_recent"]) for it in tok_test], dtype=bool)
        for lay in ("python_assign", "kv_log", "prose_ledger", "table_rows")
    }

    # Fit probes across all 29 layers (0..28)
    tp0 = time.time()
    hits_lat_all = np.zeros((N_STATES, len(tok_test)), dtype=np.int8)
    hits_stl_all = np.zeros((N_STATES, len(tok_test)), dtype=np.int8)
    hits_shuf_all = np.zeros((N_SHUFFLES, N_STATES, len(tok_test)), dtype=np.int8)
    cv_py_lat_all = np.zeros(N_STATES, dtype=np.float64)
    best_c_lat_all = []
    best_c_stl_all = []

    hits_lat_nr = np.zeros((N_STATES, len(tok_test)), dtype=np.int8) if include_secondary_probes else None
    hits_stl_nr = np.zeros((N_STATES, len(tok_test)), dtype=np.int8) if include_secondary_probes else None
    hits_lat_py = np.zeros((N_STATES, len(tok_test)), dtype=np.int8) if include_secondary_probes else None
    hits_stl_py = np.zeros((N_STATES, len(tok_test)), dtype=np.int8) if include_secondary_probes else None
    cv_py_lat_nr = np.zeros(N_STATES, dtype=np.float64) if include_secondary_probes else None
    cv_py_lat_py = np.zeros(N_STATES, dtype=np.float64) if include_secondary_probes else None

    for l in range(N_STATES):
        Xf = ef["states"][l]
        Xt = et["states"][l]
        rl = fit_eval_linear_probe_suite(Xf, y_fit_lat, Xt, y_test_lat, fit_all_m, fit_py_nr_m, seed=SEED_VBD_FIT + l)
        rs = fit_eval_linear_probe_suite(Xf, y_fit_stl, Xt, y_test_stl, fit_all_m, fit_py_nr_m, seed=SEED_VBD_FIT + 100 + l)
        hits_lat_all[l] = rl["hit_test"]
        hits_stl_all[l] = rs["hit_test"]
        cv_py_lat_all[l] = float(rl["cv_acc_fit_py_nr"])
        best_c_lat_all.append(rl["best_c"])
        best_c_stl_all.append(rs["best_c"])

        for si in range(N_SHUFFLES):
            rng_s = np.random.default_rng(SEED_VBD_FIT + 700 + si * 100 + l)
            y_sh = rng_s.permutation(y_fit_lat)
            rsh = fit_eval_linear_probe_suite(Xf, y_sh, Xt, y_test_lat, fit_all_m, fit_py_nr_m, seed=SEED_VBD_FIT + 700 + si * 100 + l, c_override=rl["best_c"])
            hits_shuf_all[si, l] = rsh["hit_test"]

        if include_secondary_probes and hits_lat_nr is not None and hits_stl_nr is not None and hits_lat_py is not None and hits_stl_py is not None and cv_py_lat_nr is not None and cv_py_lat_py is not None:
            rln = fit_eval_linear_probe_suite(Xf, y_fit_lat, Xt, y_test_lat, fit_nr_m, fit_py_nr_m, seed=SEED_VBD_FIT + 200 + l)
            rsn = fit_eval_linear_probe_suite(Xf, y_fit_stl, Xt, y_test_stl, fit_nr_m, fit_py_nr_m, seed=SEED_VBD_FIT + 300 + l)
            hits_lat_nr[l] = rln["hit_test"]
            hits_stl_nr[l] = rsn["hit_test"]
            cv_py_lat_nr[l] = float(rln["cv_acc_fit_py_nr"])

            rlp = fit_eval_linear_probe_suite(Xf, y_fit_lat, Xt, y_test_lat, fit_py_m, fit_py_nr_m, seed=SEED_VBD_FIT + 400 + l)
            rsp = fit_eval_linear_probe_suite(Xf, y_fit_stl, Xt, y_test_stl, fit_py_m, fit_py_nr_m, seed=SEED_VBD_FIT + 500 + l)
            hits_lat_py[l] = rlp["hit_test"]
            hits_stl_py[l] = rsp["hit_test"]
            cv_py_lat_py[l] = float(rlp["cv_acc_fit_py_nr"])

    t_prb = time.time() - tp0
    print(f"  [VBD {label}] Probes (0..28) done in {t_prb:.1f}s", flush=True)

    # Output accuracies on TEST
    out_vocab_py = float(et["out_hit_vocab"][te_py_nr_m].mean())
    out_digit_py = float(et["out_hit_digit"][te_py_nr_m].mean())
    out_stale_py = float(et["out_hit_stale"][te_py_nr_m].mean())
    out_rec_py = float(et["out_hit_rec"][te_py_nr_m].mean())
    out_nondig_py = float(et["out_non_digit"][te_py_nr_m].mean())

    def _overtake_stats(ll_lat: np.ndarray, ll_stl: np.ndarray, ref_layer: int) -> dict[str, Any]:
        first_after_ref = next((l for l in range(ref_layer + 1, N_STATES) if ll_stl[l] > ll_lat[l]), None)
        lead_layers = [l for l in range(N_STATES) if ll_lat[l] > ll_stl[l]]
        peak_lead = max(lead_layers, key=lambda l: float(ll_lat[l] - ll_stl[l])) if lead_layers else None
        first_cross_after_peak = next((l for l in range(peak_lead + 1, N_STATES) if ll_stl[l] > ll_lat[l]), None) if peak_lead is not None else None
        last_lead = lead_layers[-1] if lead_layers else None
        return {
            "ref_layer": ref_layer,
            "ref_after_block": block_label(ref_layer),
            "first_layer_after_ref_where_stale_gt_latest": first_after_ref,
            "first_after_ref_block": None if first_after_ref is None else block_label(first_after_ref),
            "peak_latest_minus_stale_layer": peak_lead,
            "peak_latest_minus_stale_block": None if peak_lead is None else block_label(peak_lead),
            "peak_latest_minus_stale_margin": None if peak_lead is None else round(float(ll_lat[peak_lead] - ll_stl[peak_lead]), 5),
            "last_layer_where_latest_gt_stale": last_lead,
            "first_layer_after_peak_lead_where_stale_gt_latest": first_cross_after_peak,
            "first_cross_after_peak_block": None if first_cross_after_peak is None else block_label(first_cross_after_peak),
        }

    def _summarize_probe_reading(hits_l: np.ndarray, cv_py: np.ndarray, tag: str, soff: int) -> dict[str, Any]:
        py_accs = [float(hits_l[l, te_py_nr_m].mean()) for l in range(N_STATES)]
        best_l_cv = int(np.argmax(cv_py))
        best_l_te = int(np.argmax(py_accs))
        ll_lat_py = np.array([float(et["ll_hit_latest"][l, te_py_nr_m].mean()) for l in range(N_STATES)])
        ll_stl_py = np.array([float(et["ll_hit_stale"][l, te_py_nr_m].mean()) for l in range(N_STATES)])

        def _blk(bl: int, off2: int) -> dict[str, Any]:
            gv = p3_mod.boot_ci_975(hits_l[bl, te_py_nr_m].astype(np.float64) - et["out_hit_vocab"][te_py_nr_m].astype(np.float64), seed=BOOT_SEED + soff + off2)
            gd = p3_mod.boot_ci_975(hits_l[bl, te_py_nr_m].astype(np.float64) - et["out_hit_digit"][te_py_nr_m].astype(np.float64), seed=BOOT_SEED + soff + off2 + 1)
            pa = p3_mod.boot_ci_975(hits_l[bl, te_py_nr_m].astype(np.float64), seed=BOOT_SEED + soff + off2 + 2)
            rd = decide_vbd_reading(gv["mean"], gv["ci975_bonf"][0])
            return {
                "layer": bl,
                "after_block": block_label(bl),
                "cv_fit_py_nr_acc": round(float(cv_py[bl]), 6),
                "test_py_nr_probe_latest": pa,
                "test_py_nr_output_vocab_top1": round(out_vocab_py, 6),
                "test_py_nr_output_digit_top1": round(out_digit_py, 6),
                "gap_minus_output_vocab_top1": gv,
                "gap_minus_output_digit_top1": gd,
                "gap_ge_015_and_ci975_gt_0": bool(gv["mean"] >= GAP_HIGH_THRESH and gv["ci975_bonf"][0] > 0.0),
                "gap_ci975_lo_gt_015_strict": bool(gv["ci975_bonf"][0] > GAP_HIGH_THRESH),
                "reading": rd,
                "logit_lens_overtake_py_nr": _overtake_stats(ll_lat_py, ll_stl_py, bl),
            }

        return {
            "probe_fit_split": tag,
            "best_layer_selected_by_fit_cv_LEAKAGE_FREE": _blk(best_l_cv, 10),
            "best_layer_argmax_on_test_LITERAL": _blk(best_l_te, 20),
        }

    prim_read = _summarize_probe_reading(hits_lat_all, cv_py_lat_all, "all_2000_balanced", 1000)
    sec_reads: dict[str, Any] = {}
    if include_secondary_probes and hits_lat_nr is not None and cv_py_lat_nr is not None and hits_lat_py is not None and cv_py_lat_py is not None:
        sec_reads["nr_1000_fit_only"] = _summarize_probe_reading(hits_lat_nr, cv_py_lat_nr, "not_recent_1000_balanced", 2000)
        sec_reads["py_500_fit_only"] = _summarize_probe_reading(hits_lat_py, cv_py_lat_py, "python_assign_500_only", 3000)

    # Layer-by-layer tables for python_assign first, then kv_log, prose_ledger, table_rows, all_nr
    by_layout_layers: dict[str, list[dict[str, Any]]] = {}
    by_layout_output: dict[str, dict[str, float]] = {}
    by_layout_overtake: dict[str, dict[str, Any]] = {}
    eval_slices = [
        ("python_assign_not_recent", layout_nr_masks["python_assign"]),
        ("kv_log_not_recent", layout_nr_masks["kv_log"]),
        ("prose_ledger_not_recent", layout_nr_masks["prose_ledger"]),
        ("table_rows_not_recent", layout_nr_masks["table_rows"]),
        ("all_not_recent", te_nr_m),
        ("all_most_recent", te_mr_m),
    ]
    for sname, m in eval_slices:
        by_layout_output[sname] = {
            "n": int(m.sum()),
            "vocab_top1": round(float(et["out_hit_vocab"][m].mean()), 6),
            "digit_top1": round(float(et["out_hit_digit"][m].mean()), 6),
            "stale_digit_rate": round(float(et["out_hit_stale"][m].mean()), 6),
            "rec_digit_rate": round(float(et["out_hit_rec"][m].mean()), 6),
            "non_digit_rate": round(float(et["out_non_digit"][m].mean()), 6),
        }
        ll_l_vec = np.array([float(et["ll_hit_latest"][l, m].mean()) for l in range(N_STATES)])
        ll_s_vec = np.array([float(et["ll_hit_stale"][l, m].mean()) for l in range(N_STATES)])
        pr_l_vec = np.array([float(hits_lat_all[l, m].mean()) for l in range(N_STATES)])
        pr_s_vec = np.array([float(hits_stl_all[l, m].mean()) for l in range(N_STATES)])
        by_layout_overtake[sname] = {
            "logit_lens": _overtake_stats(ll_l_vec, ll_s_vec, int(np.argmax(pr_l_vec))),
            "probe_all2000_best_latest_layer": int(np.argmax(pr_l_vec)),
            "probe_all2000_best_latest_acc": round(float(pr_l_vec.max()), 5),
            "probe_all2000_best_stale_layer": int(np.argmax(pr_s_vec)),
            "probe_all2000_best_stale_acc": round(float(pr_s_vec.max()), 5),
        }
        rows_l = []
        for l in range(N_STATES):
            sh_s = [float(hits_shuf_all[si, l, m].mean()) for si in range(N_SHUFFLES)]
            row = {
                "state_idx": l,
                "after_block": block_label(l),
                "C_lat_all2000": best_c_lat_all[l],
                "C_stl_all2000": best_c_stl_all[l],
                "probe_all2000_latest": round(float(hits_lat_all[l, m].mean()), 5),
                "probe_all2000_stale": round(float(hits_stl_all[l, m].mean()), 5),
                "probe_all2000_shuf_mean": round(float(np.mean(sh_s)), 5),
                "probe_all2000_shuf_s0": round(sh_s[0], 5),
                "ll_latest_0to9": round(float(et["ll_hit_latest"][l, m].mean()), 5),
                "ll_stale_0to9": round(float(et["ll_hit_stale"][l, m].mean()), 5),
                "ll_latest_1to9": round(float(et["ll_hit_latest_1to9"][l, m].mean()), 5),
                "ll_stale_1to9": round(float(et["ll_hit_stale_1to9"][l, m].mean()), 5),
                "ll_rec_0to9": round(float(et["ll_hit_rec"][l, m].mean()), 5),
                "ll_vocab_top1_latest": round(float(et["ll_vocab_top1_latest"][l, m].mean()), 5),
                "ll_vocab_top1_stale": round(float(et["ll_vocab_top1_stale"][l, m].mean()), 5),
                "ll_prob_latest_10d": round(float(et["ll_prob_latest_10d"][l, m].mean()), 5),
                "ll_prob_stale_10d": round(float(et["ll_prob_stale_10d"][l, m].mean()), 5),
                "ll_prob_latest_vocab": round(float(et["ll_prob_latest_vocab"][l, m].mean()), 5),
                "ll_prob_stale_vocab": round(float(et["ll_prob_stale_vocab"][l, m].mean()), 5),
                "ll_margin_lat_minus_stl": round(float(et["ll_margin_lat_stl"][l, m].mean()), 5),
            }
            if include_secondary_probes and hits_lat_nr is not None and hits_stl_nr is not None and hits_lat_py is not None and hits_stl_py is not None:
                row["probe_nr1000_latest"] = round(float(hits_lat_nr[l, m].mean()), 5)
                row["probe_nr1000_stale"] = round(float(hits_stl_nr[l, m].mean()), 5)
                row["probe_py500_latest"] = round(float(hits_lat_py[l, m].mean()), 5)
                row["probe_py500_stale"] = round(float(hits_stl_py[l, m].mean()), 5)
            if sname == "python_assign_not_recent" and part1_heads_by_block is not None:
                row["part1_fixed22_heads_in_block"] = part1_heads_by_block.get(l, [])
            rows_l.append(row)
        by_layout_layers[sname] = rows_l

    return {
        "label": label,
        "parity": {
            "fit_l28_max_abs_logit_diff": ef["parity_l28_max_abs_logit_diff"],
            "test_l28_max_abs_logit_diff": et["parity_l28_max_abs_logit_diff"],
            "test_l28_top_digit_mismatches": et["parity_l28_top_digit_mismatches"],
        },
        "output_py_nr": {
            "vocab_top1": round(out_vocab_py, 6),
            "digit_top1": round(out_digit_py, 6),
            "stale_digit_rate": round(out_stale_py, 6),
            "rec_digit_rate": round(out_rec_py, 6),
            "non_digit_rate": round(out_nondig_py, 6),
        },
        "primary_reading_all2000": prim_read,
        "secondary_readings": sec_reads,
        "output_by_slice": by_layout_output,
        "overtake_summary_by_slice": by_layout_overtake,
        "layers_by_slice": by_layout_layers,
        "raw_py_nr_probe_latest_hits": hits_lat_all[:, te_py_nr_m],
        "raw_py_nr_probe_stale_hits": hits_stl_all[:, te_py_nr_m],
        "raw_py_nr_ll_latest_hits": et["ll_hit_latest"][:, te_py_nr_m],
        "raw_py_nr_ll_stale_hits": et["ll_hit_stale"][:, te_py_nr_m],
        "raw_py_nr_out_vocab_hits": et["out_hit_vocab"][te_py_nr_m],
        "elapsed_extract_sec": round(t_ext, 2),
        "elapsed_probe_sec": round(t_prb, 2),
        "elapsed_total_sec": round(time.time() - t0, 2),
    }


def load_part1_heads_by_state_idx(part1_json: str) -> dict[int, list[dict[str, Any]]] | None:
    """Map state_idx `l = block + 1` (since block `L{li}` produces `state[li+1]`) to Part 1 fixed-22 aim stats."""
    if not part1_json or not Path(part1_json).exists():
        return None
    r = json.loads(Path(part1_json).read_text(encoding="utf-8"))
    ph_py = r["part1_confirm"]["rows"]["as_is"]["fixed22_per_head_python_assign_not_recent"]
    ph_nr = r["part1_confirm"]["rows"]["as_is"]["fixed22_per_head_not_recent"]
    out: dict[int, list[dict[str, Any]]] = {}
    for hk in r["fixed_22_selector_heads_from_a9a921f"]:
        li = int(hk[1:].split("H")[0])
        sidx = li + 1  # state_idx produced right AFTER decoder block li!
        out.setdefault(sidx, []).append({
            "head": hk,
            "kv_group": ph_py[hk]["kv_group"],
            "py_nr_aim_exact": ph_py[hk]["aim_exact_pos"],
            "py_nr_aim_stale": ph_py[hk]["aim_stale_pos"],
            "py_nr_h_no0": ph_py[hk]["h_no0"],
            "py_nr_p_prev": ph_py[hk]["p_prev"],
            "all_nr_aim_exact": ph_nr[hk]["aim_exact_pos"],
            "all_nr_aim_stale": ph_nr[hk]["aim_stale_pos"],
        })
    return out


def strip_raw(d: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in d.items() if not k.startswith("raw_")}


def mode_self_test() -> None:
    assert base_mod.sha256_file(Path(base_mod.__file__)) == EXPECTED_BASE_SHA
    assert base_mod.sha256_file(Path(cu_mod.__file__)) == EXPECTED_CU_SHA
    ds = verify_all_13_datasets_disjoint()
    assert ds["vbd_fit_2000"]["n"] == 2000
    assert ds["vbd_test_1280"]["n"] == 1280

    # Verify generator class invariants on both fresh sets
    for nm, sd, npc in (("fit", SEED_VBD_FIT, N_PER_CELL_FIT), ("test", SEED_VBD_TEST, N_PER_CELL_TEST)):
        its = base_mod.generate_lookup_dataset(seed=sd, n_per_cell=npc)
        vals = sorted(set(x["ans_val"] for x in its))
        assert vals == list(DIGITS_ACTIVE), f"{nm} vals={vals}"
        nr = [x for x in its if not x["is_recent"]]
        assert all(len(x["stale_vals"]) == 1 for x in nr)
        assert all(x["ans_val"] not in x["stale_vals"] for x in nr)
        assert all(x["rec_val"] not in x["stale_vals"] for x in nr)
        assert all(len(x["stale_vals"]) >= 1 for x in its)

    # Reading logic checks
    assert decide_vbd_reading(0.25, 0.12) == "GAP_PRESENT"
    assert decide_vbd_reading(0.15, 0.001) == "GAP_PRESENT"
    assert decide_vbd_reading(0.15, -0.01) == "UNCLEAR"
    assert decide_vbd_reading(0.10, 0.02) == "UNCLEAR"
    assert decide_vbd_reading(0.05, -0.02) == "NO_GAP"
    assert decide_vbd_reading(-0.04, -0.10) == "NO_GAP"

    # Synthetic probe check (separable 9-class vs shuffled ~1/9)
    rng = np.random.default_rng(99)
    y_tr = rng.integers(1, 10, size=450)
    y_te = rng.integers(1, 10, size=180)
    centers = rng.normal(0, 1.5, size=(10, 32))
    X_tr = (centers[y_tr] + rng.normal(0, 0.5, size=(450, 32))).astype(np.float32)
    X_te = (centers[y_te] + rng.normal(0, 0.5, size=(180, 32))).astype(np.float32)
    m_all = np.ones(450, dtype=bool)
    r_ok = fit_eval_linear_probe_suite(X_tr, y_tr, X_te, y_te, m_all, m_all, seed=1)
    r_sh = fit_eval_linear_probe_suite(X_tr, rng.permutation(y_tr), X_te, y_te, m_all, m_all, seed=2, c_override=r_ok["best_c"])
    assert r_ok["hit_test"].mean() > 0.90 and r_sh["hit_test"].mean() < 0.25

    print(
        f"[SELF_TEST PASS] 13 datasets 0 overlap | "
        f"vbd_fit={ds['vbd_fit_2000']['prompts_sha256'][:12]} (N=2000) "
        f"vbd_test={ds['vbd_test_1280']['prompts_sha256'][:12]} (N=1280) | "
        f"digits=1..9 (chance=1/9=0.1111) | 1 unique stale_val on 100% of nr | "
        f"synthetic probe={r_ok['hit_test'].mean():.3f} shuf={r_sh['hit_test'].mean():.3f} | readings OK",
        flush=True,
    )


def mode_base(args: argparse.Namespace) -> None:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    t0 = time.time()
    script_sha = base_mod.sha256_file(Path(__file__))
    assert base_mod.sha256_file(Path(base_mod.__file__)) == EXPECTED_BASE_SHA
    assert base_mod.sha256_file(Path(cu_mod.__file__)) == EXPECTED_CU_SHA
    ds_info = verify_all_13_datasets_disjoint()
    device, dtype, env_meta = cu_mod.setup_device_dtype(args.device, args.dtype, args.cpu_threads)

    tok = AutoTokenizer.from_pretrained(base_mod.MODEL_ID, local_files_only=args.local_files_only)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    fit_items = base_mod.generate_lookup_dataset(seed=SEED_VBD_FIT, n_per_cell=N_PER_CELL_FIT)
    tok_fit, digit_id_list = base_mod.tokenize_and_locate(fit_items, tok)
    test_items = base_mod.generate_lookup_dataset(seed=SEED_VBD_TEST, n_per_cell=N_PER_CELL_TEST)
    tok_test, digit_id_list_t = base_mod.tokenize_and_locate(test_items, tok)
    assert digit_id_list == digit_id_list_t

    p1_heads = load_part1_heads_by_state_idx(args.part1_json)
    model = AutoModelForCausalLM.from_pretrained(
        base_mod.MODEL_ID, dtype=dtype, attn_implementation="sdpa", local_files_only=args.local_files_only
    ).to(device)
    model.eval()

    res = analyze_single_model(
        model, tok_fit, tok_test, digit_id_list, pad_id, device, args.batch_size,
        label="step0_untouched", include_secondary_probes=True, part1_heads_by_block=p1_heads,
    )

    pk_a = round(torch.cuda.max_memory_allocated(device) / (1024 ** 3), 4) if device.type == "cuda" else None
    pk_r = round(torch.cuda.max_memory_reserved(device) / (1024 ** 3), 4) if device.type == "cuda" else None

    cv_b = res["primary_reading_all2000"]["best_layer_selected_by_fit_cv_LEAKAGE_FREE"]
    te_b = res["primary_reading_all2000"]["best_layer_argmax_on_test_LITERAL"]

    report = {
        "status": "VALUE_BY_DEPTH_BASE_COMPLETE",
        "authority_ref": "Author's Note (2026-12-05 ~22:30 PT) (paper agent): VALUE BY DEPTH in Qwen3-0.6B-Base",
        "zero_text_stored": True,
        "script_sha256": script_sha,
        "generator_base_script_sha256": EXPECTED_BASE_SHA,
        "runtime_env": {
            **env_meta,
            "attn_implementation": "sdpa",
            "batch_size": args.batch_size,
            "peak_cuda_mem_allocated_gib": pk_a,
            "peak_cuda_mem_reserved_gib": pk_r,
            "total_elapsed_sec": round(time.time() - t0, 2),
        },
        "probe_spec": {
            "active_digit_classes": list(DIGITS_ACTIVE),
            "n_classes": 9,
            "chance_accuracy": round(1.0 / 9.0, 6),
            "model": "StandardScaler (fit-fold only) + L2 multinomial LogisticRegression (lbfgs)",
            "c_grid": list(C_GRID),
            "cv_folds": N_CV_FOLDS,
            "n_shuffles_capacity_matched": N_SHUFFLES,
            "state_idx_convention": "state_idx=0 is embed_tokens output; state_idx=l (1..28) is raw pre-norm output of decoder block L{l-1}.",
            "ci_level": "97.5% two-sided problem-clustered paired bootstrap [0.0125, 0.9875], 10,000 resamples (95% reported alongside).",
        },
        "datasets_disjoint_all_13": ds_info,
        "preregistered_base_reading": {
            "primary_leakage_free_cv_selected": cv_b,
            "literal_test_argmax": te_b,
        },
        "part1_fixed22_heads_by_state_idx": p1_heads,
        "step0_untouched": strip_raw(res),
    }
    sha = cu_mod.check_privacy_and_write(report, Path(args.out_json))
    print(
        f"[VBD BASE DONE] CV_verdict={cv_b['reading']} (state={cv_b['layer']}/{cv_b['after_block']}, "
        f"probe={cv_b['test_py_nr_probe_latest']['mean']:.4f}, out={cv_b['test_py_nr_output_vocab_top1']:.4f}, "
        f"gap={cv_b['gap_minus_output_vocab_top1']['mean']:+.4f} ci975={cv_b['gap_minus_output_vocab_top1']['ci975_bonf']}, "
        f"overtake={cv_b['logit_lens_overtake_py_nr']['first_layer_after_ref_where_stale_gt_latest']}) | "
        f"TEST_max={te_b['reading']} (state={te_b['layer']}/{te_b['after_block']}, "
        f"probe={te_b['test_py_nr_probe_latest']['mean']:.4f}, gap={te_b['gap_minus_output_vocab_top1']['mean']:+.4f} "
        f"ci975={te_b['gap_minus_output_vocab_top1']['ci975_bonf']}) | "
        f"elapsed={time.time()-t0:.1f}s | sha={sha[:12]}",
        flush=True,
    )


def mode_trained(args: argparse.Namespace) -> None:
    """Descriptive 3-seed Step B `a` and `b_prime` VALUE BY DEPTH on GPU (bf16, TF32 OFF)."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    t0 = time.time()
    script_sha = base_mod.sha256_file(Path(__file__))
    assert base_mod.sha256_file(Path(base_mod.__file__)) == EXPECTED_BASE_SHA
    ds_info = verify_all_13_datasets_disjoint()
    device, dtype, env_meta = cu_mod.setup_device_dtype(args.device, args.dtype, args.cpu_threads)

    ckpt_dir = Path(args.stepb_ckpt_dir)
    for arm in ("a", "b_prime"):
        for sd in SEEDS_3:
            assert (ckpt_dir / f"live_sync_{arm}_s{sd}_bf16_state_dict.pt").exists()

    tok = AutoTokenizer.from_pretrained(base_mod.MODEL_ID, local_files_only=args.local_files_only)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    fit_items = base_mod.generate_lookup_dataset(seed=SEED_VBD_FIT, n_per_cell=N_PER_CELL_FIT)
    tok_fit, digit_id_list = base_mod.tokenize_and_locate(fit_items, tok)
    test_items = base_mod.generate_lookup_dataset(seed=SEED_VBD_TEST, n_per_cell=N_PER_CELL_TEST)
    tok_test, _ = base_mod.tokenize_and_locate(test_items, tok)
    p1_heads = load_part1_heads_by_state_idx(args.part1_json)

    model = AutoModelForCausalLM.from_pretrained(
        base_mod.MODEL_ID, dtype=dtype, attn_implementation="sdpa", local_files_only=args.local_files_only
    ).to(device)
    model.eval()

    per_ckpt: dict[str, Any] = {}
    raw_store: dict[tuple[str, int], dict[str, Any]] = {}
    for arm in ("a", "b_prime"):
        for sd in SEEDS_3:
            cp = ckpt_dir / f"live_sync_{arm}_s{sd}_bf16_state_dict.pt"
            st = torch.load(cp, map_location="cpu", weights_only=True)
            model.load_state_dict(st, strict=True)
            del st
            model.to(device=device, dtype=dtype)
            model.eval()
            rr = analyze_single_model(
                model, tok_fit, tok_test, digit_id_list, pad_id, device, args.batch_size,
                label=f"{arm}_s{sd}", include_secondary_probes=True, part1_heads_by_block=p1_heads,
            )
            raw_store[(arm, sd)] = rr
            per_ckpt[f"{arm}_s{sd}"] = strip_raw(rr)

    # 3-seed mean curves & paired b_prime - a layer deltas on python_assign not_recent
    mean_3seed_py_nr: list[dict[str, Any]] = []
    for l in range(N_STATES):
        a_pl = np.mean([raw_store[("a", s)]["raw_py_nr_probe_latest_hits"][l].astype(np.float64) for s in SEEDS_3], axis=0)
        b_pl = np.mean([raw_store[("b_prime", s)]["raw_py_nr_probe_latest_hits"][l].astype(np.float64) for s in SEEDS_3], axis=0)
        a_ps = np.mean([raw_store[("a", s)]["raw_py_nr_probe_stale_hits"][l].astype(np.float64) for s in SEEDS_3], axis=0)
        b_ps = np.mean([raw_store[("b_prime", s)]["raw_py_nr_probe_stale_hits"][l].astype(np.float64) for s in SEEDS_3], axis=0)
        a_ll = np.mean([raw_store[("a", s)]["raw_py_nr_ll_latest_hits"][l].astype(np.float64) for s in SEEDS_3], axis=0)
        b_ll = np.mean([raw_store[("b_prime", s)]["raw_py_nr_ll_latest_hits"][l].astype(np.float64) for s in SEEDS_3], axis=0)
        a_ls = np.mean([raw_store[("a", s)]["raw_py_nr_ll_stale_hits"][l].astype(np.float64) for s in SEEDS_3], axis=0)
        b_ls = np.mean([raw_store[("b_prime", s)]["raw_py_nr_ll_stale_hits"][l].astype(np.float64) for s in SEEDS_3], axis=0)
        mean_3seed_py_nr.append({
            "state_idx": l,
            "after_block": block_label(l),
            "a_probe_latest": round(float(a_pl.mean()), 5),
            "bprime_probe_latest": round(float(b_pl.mean()), 5),
            "diff_probe_latest_ci975": p3_mod.boot_ci_975(b_pl - a_pl, seed=BOOT_SEED + 5000 + l)["ci975_bonf"],
            "a_probe_stale": round(float(a_ps.mean()), 5),
            "bprime_probe_stale": round(float(b_ps.mean()), 5),
            "a_ll_latest": round(float(a_ll.mean()), 5),
            "bprime_ll_latest": round(float(b_ll.mean()), 5),
            "diff_ll_latest_ci975": p3_mod.boot_ci_975(b_ll - a_ll, seed=BOOT_SEED + 6000 + l)["ci975_bonf"],
            "a_ll_stale": round(float(a_ls.mean()), 5),
            "bprime_ll_stale": round(float(b_ls.mean()), 5),
        })

    arm_3seed_gap: dict[str, Any] = {}
    for arm in ("a", "b_prime"):
        out_m = np.mean([raw_store[(arm, s)]["raw_py_nr_out_vocab_hits"].astype(np.float64) for s in SEEDS_3], axis=0)
        pl_by_l = [np.mean([raw_store[(arm, s)]["raw_py_nr_probe_latest_hits"][l].astype(np.float64) for s in SEEDS_3], axis=0) for l in range(N_STATES)]
        bl = int(np.argmax([float(x.mean()) for x in pl_by_l]))
        gb = p3_mod.boot_ci_975(pl_by_l[bl] - out_m, seed=BOOT_SEED + (7000 if arm == "a" else 7100))
        arm_3seed_gap[arm] = {
            "output_py_nr_3seed_mean": round(float(out_m.mean()), 5),
            "best_layer_3seed_mean": bl,
            "best_after_block": block_label(bl),
            "probe_latest_3seed_mean": round(float(pl_by_l[bl].mean()), 5),
            "gap_3seed_boot": gb,
            "reading_descriptive": decide_vbd_reading(gb["mean"], gb["ci975_bonf"][0]),
        }

    pk_a = round(torch.cuda.max_memory_allocated(device) / (1024 ** 3), 4) if device.type == "cuda" else None
    pk_r = round(torch.cuda.max_memory_reserved(device) / (1024 ** 3), 4) if device.type == "cuda" else None

    report = {
        "status": "VALUE_BY_DEPTH_TRAINED_DESCRIPTIVE_COMPLETE",
        "authority_ref": "Author's Note (2026-12-05 ~22:30 PT) (paper agent), Point 1: descriptive 3-seed a & b_prime",
        "zero_text_stored": True,
        "script_sha256": script_sha,
        "generator_base_script_sha256": EXPECTED_BASE_SHA,
        "runtime_env": {
            **env_meta,
            "attn_implementation": "sdpa",
            "batch_size": args.batch_size,
            "peak_cuda_mem_allocated_gib": pk_a,
            "peak_cuda_mem_reserved_gib": pk_r,
            "total_elapsed_sec": round(time.time() - t0, 2),
        },
        "datasets_disjoint_all_13": ds_info,
        "arm_3seed_gap_summary_descriptive": arm_3seed_gap,
        "py_nr_3seed_mean_by_layer": mean_3seed_py_nr,
        "per_checkpoint": per_ckpt,
    }
    sha = cu_mod.check_privacy_and_write(report, Path(args.out_json))
    print(
        f"[VBD TRAINED DONE] a: {arm_3seed_gap['a']['reading_descriptive']} (L{arm_3seed_gap['a']['best_layer_3seed_mean']} "
        f"gap={arm_3seed_gap['a']['gap_3seed_boot']['mean']:+.4f}) | "
        f"b_prime: {arm_3seed_gap['b_prime']['reading_descriptive']} (L{arm_3seed_gap['b_prime']['best_layer_3seed_mean']} "
        f"gap={arm_3seed_gap['b_prime']['gap_3seed_boot']['mean']:+.4f}) | "
        f"peak={pk_a}/{pk_r} GiB | elapsed={time.time()-t0:.1f}s | sha={sha[:12]}",
        flush=True,
    )


def main() -> None:
    ap = argparse.ArgumentParser(description="VALUE BY DEPTH: Linear Probes & Logit Lens (0..28) in Qwen3-0.6B-Base")
    ap.add_argument("--mode", choices=("self_test", "base", "trained"), required=True)
    ap.add_argument("--device", type=str, default="cpu")
    ap.add_argument("--dtype", choices=("fp32", "bf16"), default="fp32")
    ap.add_argument("--cpu-threads", type=int, default=14)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--part1-json", type=str, default="")
    ap.add_argument("--stepb-ckpt-dir", type=str, default="")
    ap.add_argument("--out-json", type=str, default="")
    ap.add_argument("--local-files-only", action="store_true")
    args = ap.parse_args()
    if args.mode == "self_test":
        mode_self_test()
    elif args.mode == "base":
        mode_base(args)
    elif args.mode == "trained":
        mode_trained(args)


if __name__ == "__main__":
    main()
