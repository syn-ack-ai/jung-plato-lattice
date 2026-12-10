#!/usr/bin/env python3
"""Item M7-G1b: Mistral-7B-Instruct-v0.3 W_OV Digit-Copy Census, Causal KO/Force-Gold Screen,
s3a:table_rows Paradox Forensics, V:T1 Causal Binding Depth (L8..L28), & L12..L24 SVD PR.

Forward-only diagnostic (~4.5-6 min on RTX 4090, 0 training, TF32=False, 300 W cap,
zero_text_stored=True, 0 paper/ diffs) resolving three key questions before Item M7-G2:
  1. Exact ALL-1,024-head frozen W_OV digit-copy polarity (at pos_gold & pos_gold_end) PLUS
     exact end-to-end causal KO & FORCE_GOLD interventions across 17 candidate heads (M7_CHOOSE6 +
     L20H28/L24H6/L20H31/L18H0/L17H26 + dampers L19H10/L30H24/26/28/29/30) and candidate head sets,
     including collateral KO audit on stay-out cost cells (alias_chain:B, compute_inc:A, V:S3).
  2. Solve the s3a:table_rows paradox (h_ans OOF 0.80-0.85 at L20-L31 vs Logit-Lens 0.14 & spoken
     0.006-0.013): exact wrong-answer identity (gold/mid/comp/other/last/not_in_prompt + 0..9 pred
     histogram), gold-digit rank among d10, W_probe vs W_unemb cosine & subspace decomposition,
     negated-logit test, and OOF constant-digit-bias subtraction test.
  3. V:T1 causal binding depth (L8..L28 at pos_gold_end = <nm>, causally downstream of <dv>, vs
     causally blind pos_gold) AND exact kv14_mod.pca_effective_rank_64 (PR) at L12..L24 across
     single cells and pooled 3-format lookup (apples-to-apples with Gemma L14 & tinyarch Block-3).

Modes:
  --mode self_test : CPU unit tests (W_probe vs W_unemb alignment & negated/bias-offset tests,
                     table wrong-identity forensics, rank/PR math, span & prompt-digit set checks,
                     power cap <= 300 W, privacy clean).
  --mode run       : Full GPU diagnostic + report write.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import platform
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import run_exploratory_gemma4_e2b_it_g2_step2_train_cuda as old_s2  # noqa: E402
import run_exploratory_gemma4_e2b_it_item_kv14_frozen_key_alignment_cuda as kv14_mod  # noqa: E402
import run_exploratory_gemma4_e2b_it_item_w3s_small_dolly64_kfac_cuda as w3s_mod  # noqa: E402
import run_exploratory_mistral7b_it_item_m7_g1_gap_census_cuda as m7g1  # noqa: E402


# ---------------------------------------------------------------------------
# Pinned Constants & Candidate Heads
# ---------------------------------------------------------------------------
FORK_LAYER = 16  # Cache input to L16 (after L15); all 17 candidate heads sit in L17..L30 (>= L16)

BIND_LAYERS_VT12: tuple[int, ...] = (8, 12, 16, 18, 20, 22, 24, 26, 28)
PR_LAYERS: tuple[int, ...] = (12, 16, 18, 20, 24)
PARADOX_LAYERS: tuple[int, ...] = (20, 24, 28, 31)

CANDIDATE_HEADS_17: tuple[tuple[int, int], ...] = (
    # M7_CHOOSE6 (top attention choosers from M7-G1)
    (18, 3),
    (19, 8),
    (19, 9),
    (20, 17),
    (21, 9),
    (22, 6),
    # Top +DLA & raw-scope choosers omitted from M7_CHOOSE6
    (20, 28),
    (24, 6),
    (20, 31),
    (18, 0),
    (17, 26),
    # Dampers & late +DLA writers
    (19, 10),
    (30, 24),
    (30, 26),
    (30, 28),
    (30, 29),
    (30, 30),
)

CANDIDATE_SETS_NAMED: dict[str, tuple[tuple[int, int], ...]] = {
    "M7_CHOOSE6": ((18, 3), (19, 8), (19, 9), (20, 17), (21, 9), (22, 6)),
    "M7_CHOOSE6_PLUS_DLA2": ((18, 3), (19, 8), (19, 9), (20, 17), (21, 9), (22, 6), (20, 28), (24, 6)),
    "M7_DLA_SWAPPED6": ((18, 3), (19, 8), (19, 9), (20, 28), (24, 6), (20, 31)),
    "M7_DLA_PLUS_L18H0_7": ((18, 3), (18, 0), (19, 8), (19, 9), (20, 28), (24, 6), (20, 31)),
}

STAYOUT_KO_CELLS: tuple[str, ...] = (
    "c2:alias_chain:B",
    "c2:compute_inc:A",
    "V:S3_scope_return",
)

PARADOX_CELLS_PRI: tuple[str, ...] = (
    "s3a:table_rows_not_recent",
    "s3a:table_rows_recent",
    "s3a:kv_log_not_recent",
    "V:T1_table_near",
    "V:T2_table_markdown",
    "scope_V1:py_nocmt",
)

PR_SINGLE_CELLS: tuple[str, ...] = (
    "V:T2_table_markdown",
    "V:T1_table_near",
    "s3a:table_rows_not_recent",
    "scope_V1:py_nocmt",
    "V:S1_scope_shapes",
)


def default_report_path() -> Path:
    return (
        SCRIPT_DIR.parent
        / "v4_reasoning_unlock"
        / "exploratory_mistral7b_it_item_m7_g1b_wov_ko_paradox_report.json"
    )


def head_name(l: int, h: int) -> str:
    return f"L{l}H{h}"


# ---------------------------------------------------------------------------
# Prompt-Digit Metadata Helper (Zero Text Retained)
# ---------------------------------------------------------------------------
def build_prompt_digit_sets(
    records: list[dict[str, Any]],
    diag_indices: dict[str, list[int]],
    d10_tids: list[int],
) -> dict[int, dict[str, Any]]:
    """Extract exact prompt-digit set and last-value digit for each diagnostic item using token IDs only.

    Uses `ids_pri_space` excluding `pos_chat_prefix`/`pos_chat_suffix` (zero chat wrapper, zero prompt
    text retained). Computes `last_val_digit` universally by maximum token position across all value spans.
    """
    tid_to_digit = {int(tid): d for d, tid in enumerate(d10_tids)}
    out: dict[int, dict[str, Any]] = {}
    for cell in m7g1.DIAG_CELLS_8:
        for ri in diag_indices[cell]:
            r = records[ri]
            sp = r["span_pri"]
            ids_pri = r["ids_pri_space"]
            # Digits present in the task prompt (exclude chat prefix & suffix using span_pri bounds)
            pref_set = set(sp["pos_chat_prefix"])
            suff_set = set(sp["pos_chat_suffix"])
            prompt_digits: list[int] = []
            for ti, tid in enumerate(ids_pri):
                if ti in pref_set or ti in suff_set:
                    continue
                if int(tid) in tid_to_digit:
                    prompt_digits.append(tid_to_digit[int(tid)])
            # Exact last value digit universally by maximum token position across all value spans!
            val_pos_dig: list[tuple[int, int]] = [
                (int(sp["pos_gold"]), int(r["ans_digit"])),
                (int(sp["pos_comp"]), int(r["comp_digit"])),
            ]
            if int(sp["pos_mid"]) >= 0:
                val_pos_dig.append((int(sp["pos_mid"]), int(r["mid_digit"])))
            for ti in list(sp["pos_other_last"]) + list(sp["pos_other_rest"]):
                val_pos_dig.append((int(ti), tid_to_digit[int(ids_pri[ti])]))
            last_val_digit = max(val_pos_dig, key=lambda x: x[0])[1]
            # Value digits on other rows (excluding row indices in V:T1/V:T2 by using parsed span positions!)
            val_digits_in_table = {int(r["ans_digit"]), int(r["comp_digit"])}
            if int(r["mid_digit"]) >= 0:
                val_digits_in_table.add(int(r["mid_digit"]))
            other_val_digits: set[int] = set()
            for ti in list(sp["pos_other_last"]) + list(sp["pos_other_rest"]):
                d = tid_to_digit[int(ids_pri[ti])]
                other_val_digits.add(d)
                val_digits_in_table.add(d)
            out[ri] = {
                "all_prompt_digits": sorted(set(prompt_digits)),
                "val_digits_in_table": sorted(val_digits_in_table),
                "other_val_digits": sorted(other_val_digits),
                "last_val_digit": int(last_val_digit),
            }
    return out


# ---------------------------------------------------------------------------
# Paradox Forensics & W_probe vs W_unemb Geometry Helpers
# ---------------------------------------------------------------------------
def analyze_wrong_answer_identity(
    records: list[dict[str, Any]],
    item_idxs: list[int],
    pred_top1: np.ndarray,
    d10_logits: np.ndarray,
    d10_tids: list[int],
    pdig_meta: dict[int, dict[str, Any]],
) -> dict[str, Any]:
    """Exact wrong-answer identity breakdown + gold-digit rank among the 10 digits."""
    tid_to_d = {int(tid): d for d, tid in enumerate(d10_tids)}
    N = len(item_idxs)
    pred_hist = [0] * 10
    n_non_digit = 0

    c_gold = 0
    c_mid = 0
    c_comp = 0
    c_other_val = 0
    c_last_val = 0
    c_not_in_val_table = 0
    c_not_in_prompt = 0
    n_wrong = 0

    gold_ranks = np.zeros(N, dtype=np.int64)
    comp_ranks = np.zeros(N, dtype=np.int64)
    mid_ranks: list[int] = []
    # Also test negated logits (-d10_logits) and centered logits (subtract mean logit per digit across cell)
    neg_ok = 0

    for k, ri in enumerate(item_idxs):
        r = records[ri]
        ans_d = int(r["ans_digit"])
        cmp_d = int(r["comp_digit"])
        mid_d = int(r["mid_digit"])
        pm = pdig_meta[ri]
        pt = int(pred_top1[k])
        pd = tid_to_d.get(pt, -1)
        if pd >= 0:
            pred_hist[pd] += 1
        else:
            n_non_digit += 1

        if pd == ans_d:
            c_gold += 1
        else:
            n_wrong += 1
            if mid_d >= 0 and pd == mid_d:
                c_mid += 1
            elif pd == cmp_d:
                c_comp += 1
            elif pd in pm["other_val_digits"]:
                c_other_val += 1
            if pd == pm["last_val_digit"]:
                c_last_val += 1
            if pd >= 0 and pd not in pm["val_digits_in_table"]:
                c_not_in_val_table += 1
            if pd >= 0 and pd not in pm["all_prompt_digits"]:
                c_not_in_prompt += 1

        # Rank 1 = highest logit, 10 = lowest logit
        lg = d10_logits[k]
        order = np.argsort(-lg)
        rank_of = {int(d): rk + 1 for rk, d in enumerate(order)}
        gold_ranks[k] = rank_of[ans_d]
        comp_ranks[k] = rank_of[cmp_d]
        if mid_d >= 0:
            mid_ranks.append(rank_of[mid_d])
        if int(np.argmin(lg)) == ans_d:
            neg_ok += 1

    # Strict OOF constant-digit-bias subtraction (subtract training-fold mean d10 logit vector!)
    ans_arr = np.asarray([records[ri]["ans_digit"] for ri in item_idxs], dtype=np.int64)
    m0 = m7g1._make_seeded_stratified_half_mask(ans_arr, seed=20262951)
    bias_sub_preds = np.full(N, -1, dtype=np.int64)
    for tr_m in (m0, ~m0):
        te_m = ~tr_m
        mu_lg = d10_logits[tr_m].mean(axis=0, keepdims=True)
        bias_sub_preds[te_m] = np.argmax(d10_logits[te_m] - mu_lg, axis=-1)
    oof_bias_sub_acc = float(np.mean(bias_sub_preds == ans_arr))

    # Strict OOF negated-centered logit accuracy (what if gold is suppressed relative to mean?)
    neg_bias_sub_preds = np.full(N, -1, dtype=np.int64)
    for tr_m in (m0, ~m0):
        te_m = ~tr_m
        mu_lg = d10_logits[tr_m].mean(axis=0, keepdims=True)
        neg_bias_sub_preds[te_m] = np.argmin(d10_logits[te_m] - mu_lg, axis=-1)
    oof_neg_bias_sub_acc = float(np.mean(neg_bias_sub_preds == ans_arr))

    # Mean logit of gold, comp, mid, other-in-table, and absent-from-table digits
    gold_lgs, comp_lgs, mid_lgs, other_lgs, absent_lgs = [], [], [], [], []
    for k, ri in enumerate(item_idxs):
        r = records[ri]
        pm = pdig_meta[ri]
        lg = d10_logits[k]
        ans_d, cmp_d, mid_d = int(r["ans_digit"]), int(r["comp_digit"]), int(r["mid_digit"])
        gold_lgs.append(float(lg[ans_d]))
        comp_lgs.append(float(lg[cmp_d]))
        if mid_d >= 0:
            mid_lgs.append(float(lg[mid_d]))
        # Exclude gold/comp/mid digits from other_row_val mean logit so repeated digits on 8-10 row tables don't contaminate!
        gcm_set = {ans_d, cmp_d} if mid_d < 0 else {ans_d, cmp_d, mid_d}
        for d in pm["other_val_digits"]:
            if d not in gcm_set:
                other_lgs.append(float(lg[d]))
        val_set = set(pm["val_digits_in_table"])
        for d in range(1, 10):
            if d not in val_set:
                absent_lgs.append(float(lg[d]))

    denom_w = max(1, n_wrong)
    return {
        "n": N,
        "acc_top1": round(c_gold / N, 6),
        "n_wrong": n_wrong,
        "n_non_digit_top1": n_non_digit,
        "pred_digit_histogram_0_to_9": pred_hist,
        # Note: eq_mid, eq_comp, eq_other_row_val, not_in_val_table are mutually exclusive (sum to 1 - non_digit_rate);
        # eq_last_row_val and not_in_any_prompt_digit are overlapping companion rates.
        "wrong_breakdown_frac_of_wrong": {
            "eq_mid": round(c_mid / denom_w, 5),
            "eq_comp": round(c_comp / denom_w, 5),
            "eq_other_row_val": round(c_other_val / denom_w, 5),
            "eq_last_row_val": round(c_last_val / denom_w, 5),
            "not_in_val_table": round(c_not_in_val_table / denom_w, 5),
            "not_in_any_prompt_digit": round(c_not_in_prompt / denom_w, 5),
        },
        "gold_rank_among_d10": {
            "mean_rank_1best_10worst": round(float(np.mean(gold_ranks)), 3),
            "median_rank": round(float(np.median(gold_ranks)), 2),
            "frac_rank_ge_8": round(float(np.mean(gold_ranks >= 8)), 4),
            "frac_rank_ge_9": round(float(np.mean(gold_ranks >= 9)), 4),
            "comp_mean_rank": round(float(np.mean(comp_ranks)), 3),
            "mid_mean_rank": round(float(np.mean(mid_ranks)), 3) if mid_ranks else None,
        },
        "mean_d10_logits_by_role": {
            "gold": round(float(np.mean(gold_lgs)), 4),
            "comp": round(float(np.mean(comp_lgs)), 4),
            "mid": round(float(np.mean(mid_lgs)), 4) if mid_lgs else None,
            "other_row_val": round(float(np.mean(other_lgs)), 4) if other_lgs else None,
            "absent_digit_1_to_9": round(float(np.mean(absent_lgs)), 4) if absent_lgs else None,
        },
        "diagnostic_transforms_d10_acc": {
            "raw_argmax": round(float(np.mean(np.argmax(d10_logits, axis=-1) == ans_arr)), 5),
            "raw_argmin_negated": round(neg_ok / N, 5),
            "oof_subtract_const_digit_bias": round(oof_bias_sub_acc, 5),
            "oof_negated_after_const_bias": round(oof_neg_bias_sub_acc, 5),
        },
    }


def probe_vs_unembedding_geometry(
    X: np.ndarray,
    y: np.ndarray,
    W_unemb_eff: np.ndarray,
    alphas: tuple[float, ...] = (1.0, 10.0, 100.0, 1000.0),
    split_seed: int = 20262953,
) -> dict[str, Any]:
    """Compare strict-OOF primal ridge probe weights W_probe (10, D) against effective unembedding
    W_unemb_eff = W_lm[d10] * fnorm_w (10, D).

    Tests three concrete hypotheses for why h_ans OOF = 0.85 while logit-lens = 0.01-0.14:
      (a) Sign-inversion / anti-copy: diag_cos(W_probe[d], W_unemb_eff[d]) < 0
      (b) Orthogonal subspace: ||P_{unemb} W_probe||^2 / ||W_probe||^2 ~ 0 & OOF acc inside span(W_unemb) drops
      (c) Positive alignment masked by distractor/bias: diag_cos > 0 & OOF acc inside span(W_unemb) stays high
    """
    X64 = np.asarray(X, dtype=np.float64)
    y_i = np.asarray(y, dtype=np.int64)
    Wu = np.asarray(W_unemb_eff, dtype=np.float64)  # (10, D)
    assert Wu.shape == (10, X64.shape[1])

    # Orthonormal basis of span(W_unemb_eff) (10-dim subspace of R^4096)
    _, _, Vt_u = np.linalg.svd(Wu, full_matrices=False)
    Q_u = Vt_u.T  # (D, 10), columns orthonormal
    present_digits = sorted(set(int(d) for d in y_i))
    # Center Wu symmetrically over the exact same `present_digits` as W_pres_c!
    Wu_pres = Wu[present_digits]
    Wu_pres_c = Wu_pres - Wu_pres.mean(axis=0, keepdims=True)
    Wu_pres_n = Wu_pres_c / np.maximum(1e-12, np.linalg.norm(Wu_pres_c, axis=1, keepdims=True))

    m0 = m7g1._make_seeded_stratified_half_mask(y_i, seed=split_seed)
    N = len(y_i)
    preds_full = np.full(N, -1, dtype=np.int64)
    preds_in_u = np.full(N, -1, dtype=np.int64)
    preds_orth_u = np.full(N, -1, dtype=np.int64)

    diag_cos_list: list[float] = []
    offdiag_cos_list: list[float] = []
    energy_in_u_list: list[float] = []

    def _fit_primal(Xtr: np.ndarray, ytr: np.ndarray, alpha: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        mu_x = Xtr.mean(axis=0, keepdims=True)
        Xc = Xtr - mu_x
        Y_oh = np.zeros((len(ytr), 10), dtype=np.float64)
        Y_oh[np.arange(len(ytr)), ytr] = 1.0
        mu_y = Y_oh.mean(axis=0, keepdims=True)
        K = Xc @ Xc.T
        K[np.diag_indices_from(K)] += float(alpha)
        dual = np.linalg.solve(K, Y_oh - mu_y)  # (N_tr, 10)
        W = dual.T @ Xc  # (10, D) exact primal ridge weights!
        return W, mu_x, mu_y

    for fi, tr_m in enumerate((m0, ~m0)):
        te_m = ~tr_m
        Xtr, ytr = X64[tr_m], y_i[tr_m]
        Xte = X64[te_m]
        in_m = m7g1._make_seeded_stratified_half_mask(ytr, seed=split_seed + 100 + fi)
        best_a, best_acc = alphas[0], -1.0
        for a in alphas:
            Wa, mux_a, muy_a = _fit_primal(Xtr[in_m], ytr[in_m], a)
            sc = (Xtr[~in_m] - mux_a) @ Wa.T + muy_a
            acc = float(np.mean(np.argmax(sc, axis=-1) == ytr[~in_m]))
            if acc > best_acc:
                best_acc = acc
                best_a = a
        W, mu_x, mu_y = _fit_primal(Xtr, ytr, best_a)
        preds_full[te_m] = np.argmax((Xte - mu_x) @ W.T + mu_y, axis=-1)

        # Compare W_probe vs W_unemb_eff symmetrically centered on present digits
        W_pres = W[present_digits]
        W_pres_c = W_pres - W_pres.mean(axis=0, keepdims=True)
        W_pres_n = W_pres_c / np.maximum(1e-12, np.linalg.norm(W_pres_c, axis=1, keepdims=True))
        C_mat = W_pres_n @ Wu_pres_n.T  # (K, K)
        K_p = len(present_digits)
        diag_cos_list.append(float(np.mean(np.diag(C_mat))))
        off_m = ~np.eye(K_p, dtype=bool)
        offdiag_cos_list.append(float(np.mean(C_mat[off_m])))

        # Fraction of W_probe energy lying inside the 10-dim unembedding span Q_u
        proj_u = (W_pres_c @ Q_u) @ Q_u.T
        e_in = float(np.sum(proj_u * proj_u) / max(1e-12, float(np.sum(W_pres_c * W_pres_c))))
        energy_in_u_list.append(e_in)

        # Restricted OOF probe purely inside span(W_unemb) (10 dims!) with inner CV alpha selection
        Xtr_u = Xtr @ Q_u
        Xte_u = Xte @ Q_u
        best_au, best_accu = 1e-2, -1.0
        for au in (1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0, 1000.0):
            Wu_p, mux_u, muy_u = _fit_primal(Xtr_u[in_m], ytr[in_m], au)
            accu = float(np.mean(np.argmax((Xtr_u[~in_m] - mux_u) @ Wu_p.T + muy_u, axis=-1) == ytr[~in_m]))
            if accu > best_accu:
                best_accu = accu
                best_au = au
        Wu_p, mux_u, muy_u = _fit_primal(Xtr_u, ytr, best_au)
        preds_in_u[te_m] = np.argmax((Xte_u - mux_u) @ Wu_p.T + muy_u, axis=-1)

        # Restricted OOF probe purely orthogonal to span(W_unemb) with its own inner CV alpha selection!
        Xtr_o = Xtr - Xtr_u @ Q_u.T
        Xte_o = Xte - Xte_u @ Q_u.T
        best_ao, best_acco = alphas[0], -1.0
        for ao in alphas:
            Wo_i, mux_oi, muy_oi = _fit_primal(Xtr_o[in_m], ytr[in_m], ao)
            acco = float(np.mean(np.argmax((Xtr_o[~in_m] - mux_oi) @ Wo_i.T + muy_oi, axis=-1) == ytr[~in_m]))
            if acco > best_acco:
                best_acco = acco
                best_ao = ao
        Wo_p, mux_o, muy_o = _fit_primal(Xtr_o, ytr, best_ao)
        preds_orth_u[te_m] = np.argmax((Xte_o - mux_o) @ Wo_p.T + muy_o, axis=-1)

    return {
        "n": N,
        "oof_acc_full_4096d": round(float(np.mean(preds_full == y_i)), 5),
        "oof_acc_inside_unemb_10d": round(float(np.mean(preds_in_u == y_i)), 5),
        "oof_acc_orthogonal_to_unemb": round(float(np.mean(preds_orth_u == y_i)), 5),
        "wprobe_vs_wunemb_diag_cos": round(float(np.mean(diag_cos_list)), 5),
        "wprobe_vs_wunemb_offdiag_cos": round(float(np.mean(offdiag_cos_list)), 5),
        "wprobe_energy_frac_in_unemb_10d": round(float(np.mean(energy_in_u_list)), 5),
    }


# ---------------------------------------------------------------------------
# GPU Pass A: ALL-1,024-Head Frozen W_OV Census + L8..L28 Binding / PR / Paradox Captures
# ---------------------------------------------------------------------------
def run_wov_and_capture_pass(
    lm: Any,
    W_lm: Any,
    records: list[dict[str, Any]],
    item_idxs: list[int],
    ids_key: str,
    span_key: str,
    d10_tids: list[int],
    dev: Any,
    batch_size: int = 16,
    capture_bind_layers: tuple[int, ...] = BIND_LAYERS_VT12,
    capture_paradox_layers: tuple[int, ...] = PARADOX_LAYERS,
) -> dict[str, Any]:
    """Single streaming SDPA pass computing:
      - ALL 1,024 heads' frozen W_OV digit-copy logits at pos_gold AND pos_gold_end (normalized by rms_final)
      - Final top-1 predictions & d10 logits (plus L20/L24/L28/L31 logit-lens d10 logits & h_ans states)
      - Source token states at capture_bind_layers (L8..L28) for V:T1/V:T2 binding & PR!
    """
    import torch
    import torch.nn.functional as F
    from transformers.models.mistral.modeling_mistral import apply_rotary_pos_emb, repeat_kv

    layers = lm.layers
    n_layers = len(layers)
    D = int(lm.config.hidden_size)
    n_q = int(lm.config.num_attention_heads)
    n_kv = int(lm.config.num_key_value_heads)
    hd = D // n_q
    n_rep = n_q // n_kv

    d10_t = torch.tensor(d10_tids, dtype=torch.long, device=dev)
    W_d10_f32 = W_lm[d10_t].detach().float()
    fnorm = lm.norm
    fnorm_w_f32 = fnorm.weight.detach().float()
    fnorm_eps = float(fnorm.variance_epsilon)
    W_d10_weighted_t = (W_d10_f32 * fnorm_w_f32.unsqueeze(0)).t().contiguous()  # (D, 10)

    N = len(item_idxs)
    # Output buffers on CPU
    # W_OV per-head summaries (N, 32, 32) float32 -> 4 arrays x 1280 x 1024 x 4B = ~20 MB CPU!
    wov_gold_logit = np.zeros((N, n_layers, n_q), dtype=np.float32)
    wov_gold_margin_mean = np.zeros((N, n_layers, n_q), dtype=np.float32)
    wov_gold_margin_comp = np.zeros((N, n_layers, n_q), dtype=np.float32)
    wov_gold_top1_ok = np.zeros((N, n_layers, n_q), dtype=np.uint8)

    wov_end_logit = np.zeros((N, n_layers, n_q), dtype=np.float32)
    wov_end_margin_mean = np.zeros((N, n_layers, n_q), dtype=np.float32)
    wov_end_margin_comp = np.zeros((N, n_layers, n_q), dtype=np.float32)
    wov_end_top1_ok = np.zeros((N, n_layers, n_q), dtype=np.uint8)

    final_top1 = np.zeros(N, dtype=np.int64)
    final_d10_logits = np.zeros((N, 10), dtype=np.float32)
    ll_d10_by_layer = {l: np.zeros((N, 10), dtype=np.float32) for l in capture_paradox_layers}
    h_ans_by_layer = {l: np.zeros((N, D), dtype=np.float32) for l in sorted(set(capture_bind_layers) | set(capture_paradox_layers))}

    # Capture source tokens only for items that need binding / PR (all items in item_idxs for simplicity if N <= 1280)
    # 9 layers x 1280 x 4096 x 2B fp16 = ~94 MB CPU per slot -> store only needed cells/layers!
    # We'll capture bind layers for V:T1 & V:T2 (320 items) and PR_LAYERS for all PR_SINGLE_CELLS (800 items)!
    vt12_local = [k for k, ri in enumerate(item_idxs) if records[ri]["slice"] in ("V:T1_table_near", "V:T2_table_markdown")]
    vt12_map = {k: idx for idx, k in enumerate(vt12_local)}
    pr_local = [k for k, ri in enumerate(item_idxs) if records[ri]["slice"] in PR_SINGLE_CELLS]
    pr_map = {k: idx for idx, k in enumerate(pr_local)}

    vt12_src = {
        l: {
            slot: np.zeros((len(vt12_local), D), dtype=np.float32)
            for slot in ("gold", "comp", "mid", "gold_end", "comp_end", "mid_end", "other_last_end")
        }
        for l in capture_bind_layers
    }
    pr_src = {
        l: {
            slot: np.zeros((len(pr_local), D), dtype=np.float32)
            for slot in ("gold", "gold_end")
        }
        for l in PR_LAYERS
    }

    bind_set = set(capture_bind_layers)
    pr_set = set(PR_LAYERS)
    paradox_set = set(capture_paradox_layers)
    h_ans_need = bind_set | paradox_set

    ans_d_all = np.asarray([records[ri]["ans_digit"] for ri in item_idxs], dtype=np.int64)
    cmp_d_all = np.asarray([records[ri]["comp_digit"] for ri in item_idxs], dtype=np.int64)

    order = sorted(range(N), key=lambda k: len(records[item_idxs[k]][ids_key]))
    with torch.inference_mode():
        for st in range(0, N, batch_size):
            b_pos = order[st : st + batch_size]
            B = len(b_pos)
            seqs = [records[item_idxs[k]][ids_key] for k in b_pos]
            spans = [records[item_idxs[k]][span_key] for k in b_pos]
            L_max = max(len(s) for s in seqs)

            inp = torch.full((B, L_max), m7g1.MISTRAL_PAD_ID, dtype=torch.long, device=dev)
            att_1d = torch.zeros((B, L_max), dtype=torch.bool, device=dev)
            lp_list = [len(s) - 1 for s in seqs]
            for j, s in enumerate(seqs):
                lj = len(s)
                inp[j, :lj] = torch.tensor(s, dtype=torch.long)
                att_1d[j, :lj] = True
            lp_t = torch.tensor(lp_list, dtype=torch.long, device=dev)
            pg_t = torch.tensor([sp["pos_gold"] for sp in spans], dtype=torch.long, device=dev)
            pe_t = torch.tensor([sp["pos_gold_end"] for sp in spans], dtype=torch.long, device=dev)
            bar = torch.arange(B, device=dev)

            q_i = torch.arange(L_max, device=dev)[None, None, :, None]
            k_i = torch.arange(L_max, device=dev)[None, None, None, :]
            ok_4d = (k_i <= q_i) & att_1d[:, None, None, :]
            pos_ids = torch.arange(L_max, device=dev).unsqueeze(0)

            h = lm.embed_tokens(inp)
            cos, sin = lm.rotary_emb(h, pos_ids)

            b_wov_g_pre = torch.zeros((B, n_layers, n_q, 10), dtype=torch.float32, device=dev)
            b_wov_e_pre = torch.zeros((B, n_layers, n_q, 10), dtype=torch.float32, device=dev)

            for l in range(n_layers):
                layer = layers[l]
                sa = layer.self_attn
                residual = h
                h_norm = layer.input_layernorm(h)

                q_all = sa.q_proj(h_norm).view(B, L_max, n_q, hd).transpose(1, 2)
                k_all = sa.k_proj(h_norm).view(B, L_max, n_kv, hd).transpose(1, 2)
                v_all = sa.v_proj(h_norm).view(B, L_max, n_kv, hd).transpose(1, 2)
                q_all, k_all = apply_rotary_pos_emb(q_all, k_all, cos, sin)

                # Exact frozen W_OV digit-copy logits if each head (l, h) attended 100% to pos_gold / pos_gold_end!
                v_g = v_all[bar, :, pg_t, :].float().repeat_interleave(n_rep, dim=1)  # (B, 32, 128)
                v_e = v_all[bar, :, pe_t, :].float().repeat_interleave(n_rep, dim=1)  # (B, 32, 128)
                W_o_f32 = sa.o_proj.weight.detach().float()
                W_o_d10 = torch.matmul(W_o_f32.t(), W_d10_weighted_t).view(n_q, hd, 10)  # (32, 128, 10)
                b_wov_g_pre[:, l] = torch.einsum("bhd,hdk->bhk", v_g, W_o_d10)
                b_wov_e_pre[:, l] = torch.einsum("bhd,hdk->bhk", v_e, W_o_d10)

                k_exp = repeat_kv(k_all, n_rep)
                v_exp = repeat_kv(v_all, n_rep)
                attn_out = F.scaled_dot_product_attention(
                    q_all, k_exp, v_exp, attn_mask=ok_4d, dropout_p=0.0, scale=float(sa.scaling)
                )
                delta_attn = sa.o_proj(attn_out.transpose(1, 2).reshape(B, L_max, D).contiguous())
                h = residual + delta_attn
                del q_all, k_all, v_all, k_exp, v_exp, attn_out, delta_attn, v_g, v_e, W_o_f32, W_o_d10

                residual = h
                h = residual + layer.mlp(layer.post_attention_layernorm(h))

                if l in h_ans_need:
                    ha_l = h[bar, lp_t, :]
                    ha_l_np = ha_l.float().cpu().numpy()
                    for j, k in enumerate(b_pos):
                        h_ans_by_layer[l][k] = ha_l_np[j]
                    if l in paradox_set:
                        lgl = F.linear(fnorm(ha_l), W_lm).float()[:, d10_t].cpu().numpy()
                        for j, k in enumerate(b_pos):
                            ll_d10_by_layer[l][k] = lgl[j]

                if (l in bind_set) or (l in pr_set):
                    need_any = any((k in vt12_map and l in bind_set) or (k in pr_map and l in pr_set) for k in b_pos)
                    if need_any:
                        h_cpu = h.float().cpu().numpy()
                        for j, k in enumerate(b_pos):
                            sp = spans[j]
                            if l in bind_set and k in vt12_map:
                                vi = vt12_map[k]
                                vt12_src[l]["gold"][vi] = h_cpu[j, sp["pos_gold"]]
                                vt12_src[l]["comp"][vi] = h_cpu[j, sp["pos_comp"]]
                                vt12_src[l]["mid"][vi] = h_cpu[j, sp["pos_mid"]]
                                vt12_src[l]["gold_end"][vi] = h_cpu[j, sp["pos_gold_end"]]
                                vt12_src[l]["comp_end"][vi] = h_cpu[j, sp["pos_comp_end"]]
                                vt12_src[l]["mid_end"][vi] = h_cpu[j, sp["pos_mid_end"]]
                                if sp["pos_other_last_end"]:
                                    vt12_src[l]["other_last_end"][vi] = h_cpu[j, sp["pos_other_last_end"][0]]
                            if l in pr_set and k in pr_map:
                                pi = pr_map[k]
                                pr_src[l]["gold"][pi] = h_cpu[j, sp["pos_gold"]]
                                pr_src[l]["gold_end"][pi] = h_cpu[j, sp["pos_gold_end"]]
                        del h_cpu

            # Final logits & RMS_f normalization of W_OV!
            h_f = h[bar, lp_t, :]
            rms_f = torch.sqrt(h_f.float().pow(2).mean(dim=-1, keepdim=True) + fnorm_eps)  # (B, 1)
            lg_f = F.linear(fnorm(h_f), W_lm).float()
            t1_f = lg_f.argmax(dim=-1).cpu().numpy()
            d10_f = lg_f[:, d10_t].cpu().numpy()

            b_wov_g = (b_wov_g_pre / rms_f[:, None, None, :]).cpu().numpy()  # (B, 32, 32, 10)
            b_wov_e = (b_wov_e_pre / rms_f[:, None, None, :]).cpu().numpy()

            for j, k in enumerate(b_pos):
                final_top1[k] = int(t1_f[j])
                final_d10_logits[k] = d10_f[j]
                ad = int(ans_d_all[k])
                cd = int(cmp_d_all[k])
                wg = b_wov_g[j]  # (32, 32, 10)
                we = b_wov_e[j]
                lg_g = wg[:, :, ad]
                lg_c = wg[:, :, cd]
                other_mean_g = (wg.sum(axis=-1) - lg_g) / 9.0
                wov_gold_logit[k] = lg_g
                wov_gold_margin_mean[k] = lg_g - other_mean_g
                wov_gold_margin_comp[k] = lg_g - lg_c
                wov_gold_top1_ok[k] = (np.argmax(wg, axis=-1) == ad).astype(np.uint8)

                le_g = we[:, :, ad]
                le_c = we[:, :, cd]
                other_mean_e = (we.sum(axis=-1) - le_g) / 9.0
                wov_end_logit[k] = le_g
                wov_end_margin_mean[k] = le_g - other_mean_e
                wov_end_margin_comp[k] = le_g - le_c
                wov_end_top1_ok[k] = (np.argmax(we, axis=-1) == ad).astype(np.uint8)

            del inp, att_1d, lp_t, pg_t, pe_t, bar, ok_4d, pos_ids, h, cos, sin
            del b_wov_g_pre, b_wov_e_pre, h_f, rms_f, lg_f

    del d10_t, W_d10_f32, fnorm_w_f32, W_d10_weighted_t
    return {
        "final_top1": final_top1,
        "final_d10_logits": final_d10_logits,
        "ll_d10_by_layer": ll_d10_by_layer,
        "h_ans_by_layer": h_ans_by_layer,
        "vt12_local": vt12_local,
        "vt12_src": vt12_src,
        "pr_local": pr_local,
        "pr_src": pr_src,
        "wov_gold": {
            "logit": wov_gold_logit,
            "margin_mean": wov_gold_margin_mean,
            "margin_comp": wov_gold_margin_comp,
            "top1_ok": wov_gold_top1_ok,
        },
        "wov_end": {
            "logit": wov_end_logit,
            "margin_mean": wov_end_margin_mean,
            "margin_comp": wov_end_margin_comp,
            "top1_ok": wov_end_top1_ok,
        },
    }


def summarize_wov_slice(
    wov_dict: dict[str, np.ndarray],
    local_idxs: np.ndarray,
    cand_heads: tuple[tuple[int, int], ...] = CANDIDATE_HEADS_17,
) -> dict[str, Any]:
    """Summarize ALL-1,024-head W_OV digit-copy metrics on `local_idxs`."""
    lg = wov_dict["logit"][local_idxs].mean(axis=0)  # (32, 32)
    mm = wov_dict["margin_mean"][local_idxs].mean(axis=0)
    mc = wov_dict["margin_comp"][local_idxs].mean(axis=0)
    t1 = wov_dict["top1_ok"][local_idxs].mean(axis=0)

    def _row(l: int, h: int) -> dict[str, Any]:
        return {
            "head": head_name(l, h),
            "layer": l,
            "h_idx": h,
            "wov_gold_logit": round(float(lg[l, h]), 4),
            "wov_margin_vs_other9mean": round(float(mm[l, h]), 4),
            "wov_margin_vs_comp": round(float(mc[l, h]), 4),
            "wov_top1_is_gold_rate": round(float(t1[l, h]), 4),
        }

    all_rows = [_row(l, h) for l in range(m7g1.MISTRAL_N_LAYERS) for h in range(m7g1.MISTRAL_N_Q_HEADS)]
    top15_pos = sorted(all_rows, key=lambda x: x["wov_margin_vs_other9mean"], reverse=True)[:15]
    top10_neg = sorted(all_rows, key=lambda x: x["wov_margin_vs_other9mean"])[:10]
    cand_rows = [_row(l, h) for (l, h) in cand_heads]
    return {
        "candidates_17": cand_rows,
        "top15_positive_copiers_all1024": top15_pos,
        "top10_negative_anticopiers_all1024": top10_neg,
    }


# ---------------------------------------------------------------------------
# GPU Pass B: Per-Batch L16 Fork for Exact Causal KO & FORCE_GOLD Interventions
# ---------------------------------------------------------------------------
def run_forked_causal_interventions(
    lm: Any,
    W_lm: Any,
    records: list[dict[str, Any]],
    item_idxs: list[int],
    ids_key: str,
    span_key: str | None,
    interventions: dict[str, list[tuple[int, int, str]]],
    d10_tids: list[int],
    dev: Any,
    batch_size: int = 32,
    fork_layer: int = FORK_LAYER,
) -> dict[str, Any]:
    """Run exact end-to-end causal head interventions forked from `fork_layer` (L16) per batch!

    Each intervention spec is a list of `(layer, head, mode)` tuples with `layer >= fork_layer` and
    `mode in {"ko", "force_gold", "force_gold_end"}`. Always includes `"BASELINE"` to verify exact
    parity against full forward pass.
    """
    import torch
    import torch.nn.functional as F
    from transformers.models.mistral.modeling_mistral import apply_rotary_pos_emb, repeat_kv

    layers = lm.layers
    n_layers = len(layers)
    D = int(lm.config.hidden_size)
    n_q = int(lm.config.num_attention_heads)
    n_kv = int(lm.config.num_key_value_heads)
    hd = D // n_q
    n_rep = n_q // n_kv
    fnorm = lm.norm

    # Verify every intervention layer >= fork_layer and no duplicate head ops inside one intervention
    for iname, ops in interventions.items():
        assert len({(l, h) for (l, h, _) in ops}) == len(ops), f"Duplicate head op in {iname}: {ops}"
        for (l, h, mode) in ops:
            assert fork_layer <= l < n_layers, (iname, l, fork_layer)
            assert 0 <= h < n_q
            assert mode in ("ko", "force_gold", "force_gold_end")

    all_names = ["BASELINE"] + list(interventions.keys())
    N = len(item_idxs)

    # Store top1 prediction & gold-minus-comp margin (for digit cells) per intervention
    pred_top1 = {nm: np.zeros(N, dtype=np.int64) for nm in all_names}
    gold_margin = {nm: np.zeros(N, dtype=np.float32) for nm in all_names}

    ans_tids = np.asarray([records[ri]["ans_tid"] for ri in item_idxs], dtype=np.int64)
    cmp_tids = np.asarray([records[ri]["comp_tid"] for ri in item_idxs], dtype=np.int64)

    order = sorted(range(N), key=lambda k: len(records[item_idxs[k]][ids_key]))
    with torch.inference_mode():
        for st in range(0, N, batch_size):
            b_pos = order[st : st + batch_size]
            B = len(b_pos)
            seqs = [records[item_idxs[k]][ids_key] for k in b_pos]
            L_max = max(len(s) for s in seqs)

            inp = torch.full((B, L_max), m7g1.MISTRAL_PAD_ID, dtype=torch.long, device=dev)
            att_1d = torch.zeros((B, L_max), dtype=torch.bool, device=dev)
            lp_list = [len(s) - 1 for s in seqs]
            for j, s in enumerate(seqs):
                lj = len(s)
                inp[j, :lj] = torch.tensor(s, dtype=torch.long)
                att_1d[j, :lj] = True
            lp_t = torch.tensor(lp_list, dtype=torch.long, device=dev)
            bar = torch.arange(B, device=dev)

            pg_t = None
            pe_t = None
            if span_key is not None:
                spans = [records[item_idxs[k]][span_key] for k in b_pos]
                pg_t = torch.tensor([sp["pos_gold"] for sp in spans], dtype=torch.long, device=dev)
                pe_t = torch.tensor([sp["pos_gold_end"] for sp in spans], dtype=torch.long, device=dev)

            q_i = torch.arange(L_max, device=dev)[None, None, :, None]
            k_i = torch.arange(L_max, device=dev)[None, None, None, :]
            ok_4d = (k_i <= q_i) & att_1d[:, None, None, :]
            pos_ids = torch.arange(L_max, device=dev).unsqueeze(0)

            # 1. Shared prefix L0..fork_layer-1 (run ONCE per batch!)
            h_pref = lm.embed_tokens(inp)
            cos, sin = lm.rotary_emb(h_pref, pos_ids)
            for l in range(fork_layer):
                layer = layers[l]
                sa = layer.self_attn
                res = h_pref
                hn = layer.input_layernorm(h_pref)
                q_a = sa.q_proj(hn).view(B, L_max, n_q, hd).transpose(1, 2)
                k_a = sa.k_proj(hn).view(B, L_max, n_kv, hd).transpose(1, 2)
                v_a = sa.v_proj(hn).view(B, L_max, n_kv, hd).transpose(1, 2)
                q_a, k_a = apply_rotary_pos_emb(q_a, k_a, cos, sin)
                ao = F.scaled_dot_product_attention(
                    q_a, repeat_kv(k_a, n_rep), repeat_kv(v_a, n_rep),
                    attn_mask=ok_4d, dropout_p=0.0, scale=float(sa.scaling),
                )
                h_pref = res + sa.o_proj(ao.transpose(1, 2).reshape(B, L_max, D).contiguous())
                h_pref = h_pref + layer.mlp(layer.post_attention_layernorm(h_pref))
                del res, hn, q_a, k_a, v_a, ao

            # 2. Fork each intervention from h_pref through L16..L31!
            ans_b = torch.tensor([ans_tids[k] for k in b_pos], dtype=torch.long, device=dev)
            cmp_b = torch.tensor([max(0, int(cmp_tids[k])) for k in b_pos], dtype=torch.long, device=dev)
            has_cmp_b = np.asarray([int(cmp_tids[k]) >= 0 for k in b_pos], dtype=bool)

            for nm in all_names:
                ops = interventions.get(nm, [])
                ops_by_l: dict[int, list[tuple[int, str]]] = {}
                for (l_op, h_op, m_op) in ops:
                    ops_by_l.setdefault(l_op, []).append((h_op, m_op))

                h = h_pref
                for l in range(fork_layer, n_layers):
                    layer = layers[l]
                    sa = layer.self_attn
                    res = h
                    hn = layer.input_layernorm(h)
                    q_a = sa.q_proj(hn).view(B, L_max, n_q, hd).transpose(1, 2)
                    k_a = sa.k_proj(hn).view(B, L_max, n_kv, hd).transpose(1, 2)
                    v_a = sa.v_proj(hn).view(B, L_max, n_kv, hd).transpose(1, 2)
                    q_a, k_a = apply_rotary_pos_emb(q_a, k_a, cos, sin)
                    v_exp = repeat_kv(v_a, n_rep)
                    ao = F.scaled_dot_product_attention(
                        q_a, repeat_kv(k_a, n_rep), v_exp,
                        attn_mask=ok_4d, dropout_p=0.0, scale=float(sa.scaling),
                    )
                    if l in ops_by_l:
                        ao = ao.clone()
                        for (h_op, m_op) in ops_by_l[l]:
                            if m_op == "ko":
                                ao[bar, h_op, lp_t, :] = 0.0
                            elif m_op == "force_gold":
                                assert pg_t is not None
                                ao[bar, h_op, lp_t, :] = v_exp[bar, h_op, pg_t, :]
                            elif m_op == "force_gold_end":
                                assert pe_t is not None
                                ao[bar, h_op, lp_t, :] = v_exp[bar, h_op, pe_t, :]
                    h = res + sa.o_proj(ao.transpose(1, 2).reshape(B, L_max, D).contiguous())
                    h = h + layer.mlp(layer.post_attention_layernorm(h))
                    del res, hn, q_a, k_a, v_a, v_exp, ao

                lg = F.linear(fnorm(h[bar, lp_t, :]), W_lm).float()
                t1_b = lg.argmax(dim=-1).cpu().numpy()
                mg_b = (lg[bar, ans_b] - lg[bar, cmp_b]).cpu().numpy()
                for j, k in enumerate(b_pos):
                    pred_top1[nm][k] = int(t1_b[j])
                    gold_margin[nm][k] = float(mg_b[j]) if has_cmp_b[j] else float("nan")
                del lg, h

            del inp, att_1d, lp_t, bar, ok_4d, pos_ids, h_pref, cos, sin, ans_b, cmp_b
            if pg_t is not None:
                del pg_t, pe_t

    return {"pred_top1": pred_top1, "gold_margin": gold_margin}


def summarize_causal_table(
    res: dict[str, Any],
    records: list[dict[str, Any]],
    item_idxs: list[int],
    groups: dict[str, list[int]],
) -> dict[str, Any]:
    """Summarize accuracy and delta-vs-BASELINE for every intervention across every cell/group."""
    ans_tids = np.asarray([records[ri]["ans_tid"] for ri in item_idxs], dtype=np.int64)
    base_p = res["pred_top1"]["BASELINE"]
    base_m = res["gold_margin"]["BASELINE"]
    base_ok = (base_p == ans_tids).astype(np.float64)

    out: dict[str, Any] = {}
    for nm, p_arr in res["pred_top1"].items():
        ok_arr = (p_arr == ans_tids).astype(np.float64)
        m_arr = res["gold_margin"][nm]
        row: dict[str, Any] = {}
        for gname, loc in groups.items():
            ix = np.asarray(loc, dtype=np.int64)
            acc = float(np.mean(ok_arr[ix]))
            b_acc = float(np.mean(base_ok[ix]))
            mg = float(np.nanmean(m_arr[ix])) if bool(np.any(np.isfinite(m_arr[ix]))) else float("nan")
            b_mg = float(np.nanmean(base_m[ix])) if bool(np.any(np.isfinite(base_m[ix]))) else float("nan")
            row[gname] = {
                "acc": round(acc, 5),
                "delta_acc": round(acc - b_acc, 5),
                "margin": round(mg, 4) if np.isfinite(mg) else None,
                "delta_margin": round(mg - b_mg, 4) if (np.isfinite(mg) and np.isfinite(b_mg)) else None,
            }
        out[nm] = row
    return out


# ---------------------------------------------------------------------------
# Unit Tests (--mode self_test, CPU-only)
# ---------------------------------------------------------------------------
def _unit_test_paradox_and_geometry() -> None:
    rng = np.random.default_rng(20262950)
    N, D = 160, 64
    probs_9 = np.array([0.0, 0.15, 0.14, 0.13, 0.12, 0.11, 0.10, 0.09, 0.08, 0.08])
    y = rng.choice(10, size=N, p=probs_9)
    Wu = rng.standard_normal((10, D))
    Wu /= np.linalg.norm(Wu, axis=1, keepdims=True)

    # Case 1: Sign-inverted / anti-copied signal (-Wu[y]) -> diag_cos < -0.5, inside_10d high, raw argmax ~0!
    X_neg = -3.0 * Wu[y] + rng.standard_normal((N, D)) * 0.4
    g_neg = probe_vs_unembedding_geometry(X_neg, y, Wu)
    assert g_neg["oof_acc_full_4096d"] >= 0.90, g_neg
    assert g_neg["oof_acc_inside_unemb_10d"] >= 0.90, g_neg
    assert g_neg["wprobe_vs_wunemb_diag_cos"] <= -0.50, g_neg

    # Case 2: Purely orthogonal subspace (zero projection onto span(Wu)!) -> diag_cos ~ 0, inside_10d ~ chance!
    _, _, Vt = np.linalg.svd(Wu, full_matrices=False)
    Q_u = Vt.T
    P_orth = np.eye(D) - Q_u @ Q_u.T
    protos_orth = (rng.standard_normal((10, D)) @ P_orth) * 2.5
    X_orth = protos_orth[y] + (rng.standard_normal((N, D)) @ P_orth) * 0.3
    g_orth = probe_vs_unembedding_geometry(X_orth, y, Wu)
    assert g_orth["oof_acc_full_4096d"] >= 0.90, g_orth
    assert g_orth["oof_acc_orthogonal_to_unemb"] >= 0.90, g_orth
    assert g_orth["oof_acc_inside_unemb_10d"] <= 0.25, g_orth
    assert abs(g_orth["wprobe_vs_wunemb_diag_cos"]) <= 0.20, g_orth
    assert g_orth["wprobe_energy_frac_in_unemb_10d"] <= 0.02, g_orth

    # Case 3: Positive alignment (+Wu[y]) -> diag_cos > +0.5, inside_10d high!
    X_pos = 3.0 * Wu[y] + rng.standard_normal((N, D)) * 0.4
    g_pos = probe_vs_unembedding_geometry(X_pos, y, Wu)
    assert g_pos["oof_acc_inside_unemb_10d"] >= 0.90 and g_pos["wprobe_vs_wunemb_diag_cos"] >= 0.50, g_pos

    # Case 4: Wrong-answer forensics + OOF bias subtraction & argmin test
    d10_tids = list(range(100, 110))
    dummy_recs = []
    dummy_pdig = {}
    lg_anti = np.zeros((N, 10), dtype=np.float32)
    pred_t1 = np.zeros(N, dtype=np.int64)
    for i in range(N):
        ad = int(y[i])
        cd = (ad % 9) + 1
        md = ((ad + 1) % 9) + 1
        dummy_recs.append({"ans_digit": ad, "comp_digit": cd, "mid_digit": md, "is_recent": True})
        dummy_pdig[i] = {
            "all_prompt_digits": [ad, cd, md],
            "val_digits_in_table": [ad, cd, md],
            "other_val_digits": [],
            "last_val_digit": ad,
        }
        # Anti-copy: gold has lowest logit (-5.0), absent digit has highest (+2.0)
        lg_anti[i] = 0.0
        lg_anti[i, ad] = -5.0
        absent_d = [d for d in range(1, 10) if d not in (ad, cd, md)][0]
        lg_anti[i, absent_d] = 2.0
        pred_t1[i] = d10_tids[absent_d]
    wf = analyze_wrong_answer_identity(dummy_recs, list(range(N)), pred_t1, lg_anti, d10_tids, dummy_pdig)
    assert wf["acc_top1"] == 0.0 and wf["wrong_breakdown_frac_of_wrong"]["not_in_val_table"] == 1.0, wf
    assert wf["gold_rank_among_d10"]["mean_rank_1best_10worst"] == 10.0, wf
    assert wf["diagnostic_transforms_d10_acc"]["raw_argmin_negated"] == 1.0, wf

    # Case 5: Verify m7g1.oof_bilinear_query_to_source_match cand_names contract used in Part 4!
    H_a = rng.standard_normal((N, D))
    Q_m, _ = np.linalg.qr(rng.standard_normal((D, D)))
    u_r = rng.standard_normal(D)
    u_r /= np.linalg.norm(u_r)
    H_g = H_a @ Q_m + 3.0 * u_r[None, :] + rng.standard_normal((N, D)) * 0.2
    H_c = H_a @ Q_m - 3.0 * u_r[None, :] + rng.standard_normal((N, D)) * 0.2
    H_m = H_a @ Q_m + rng.standard_normal((N, D)) * 0.2
    H_o = rng.standard_normal((N, D))
    st_test = [f"s{i % 4}" for i in range(N)]
    r3 = m7g1.oof_bilinear_query_to_source_match(H_a, [H_g, H_c, H_m], ["gold", "comp", "mid"], strata=st_test, pca_k=16)
    r4 = m7g1.oof_bilinear_query_to_source_match(
        H_a[:80], [H_g[:80], H_c[:80], H_m[:80], H_o[:80]], ["gold", "comp", "mid", "other_last"], strata=st_test[:80], pca_k=16
    )
    assert r3["oof_pick_gold_acc"] >= 0.85 and r4["oof_pick_gold_acc"] >= 0.85, (r3, r4)


def run_self_test() -> None:
    from transformers import AutoTokenizer

    _unit_test_paradox_and_geometry()
    w3s_mod.assert_gpu_power_cap_le_300w(300.01)

    snap = m7g1.mistral_snapshot_dir()
    mtok = AutoTokenizer.from_pretrained(str(snap), local_files_only=True)
    tok_info = m7g1.verify_mistral_tokenizer_hygiene(mtok)
    records, slice_indices, diag_indices, _ = m7g1.build_all_mistral_census_records(mtok, tok_info)

    # Verify prompt-digit metadata builds cleanly on all 1,280 diagnostic items
    pdig_meta = build_prompt_digit_sets(records, diag_indices, tok_info["d10_tids"])
    assert len(pdig_meta) == 1280
    # On V:T1 and V:T2, verify row_end != pos_gold on 100% of items, and other_last_end exists on 80/160 not_recent items
    for c in ("V:T1_table_near", "V:T2_table_markdown"):
        n_end_ne = sum(1 for ri in diag_indices[c] if records[ri]["span_pri"]["pos_gold_end"] != records[ri]["span_pri"]["pos_gold"])
        n_ol_end = sum(1 for ri in diag_indices[c] if len(records[ri]["span_pri"]["pos_other_last_end"]) > 0)
        assert n_end_ne == 160 and n_ol_end == 80, (c, n_end_ne, n_ol_end)
    for c in STAYOUT_KO_CELLS:
        assert c in slice_indices and len(slice_indices[c]) == 160

    # Verify all candidate heads >= FORK_LAYER
    for (l, h) in CANDIDATE_HEADS_17:
        assert FORK_LAYER <= l < m7g1.MISTRAL_N_LAYERS and 0 <= h < m7g1.MISTRAL_N_Q_HEADS

    rep_path = default_report_path()
    assert "paper" not in rep_path.resolve().parts, "HARD_BLOCK: zero paper/ writes allowed!"
    kv14_mod._assert_no_privacy_leak(Path(__file__).read_text(encoding="utf-8"), "self_script")
    print(
        f"SELF_TEST_OK: Item M7-G1b | 17 candidate heads (>= L{FORK_LAYER}) | "
        f"1,280 diag prompt-digit sets + V:T1/T2 row-end spans verified | "
        f"paradox geometry & wrong-identity unit tests passed | power cap <= 300 W | privacy clean.",
        flush=True,
    )


# ---------------------------------------------------------------------------
# Main GPU Run (~4.5-6 min on RTX 4090)
# ---------------------------------------------------------------------------
def run_all() -> None:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    t0 = time.time()
    assert platform.system() == "Linux", "HARD_BLOCK: runs on Linux CUDA host!"
    assert torch.cuda.is_available()
    pwr_cap = w3s_mod.assert_gpu_power_cap_le_300w(300.01)

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    assert not torch.backends.cuda.matmul.allow_tf32
    assert not torch.backends.cudnn.allow_tf32

    rep_path = default_report_path()
    assert "paper" not in rep_path.resolve().parts, "HARD_BLOCK: zero paper/ writes allowed!"
    rep_path.parent.mkdir(parents=True, exist_ok=True)

    snap = m7g1.mistral_snapshot_dir()
    mtok = AutoTokenizer.from_pretrained(str(snap), local_files_only=True)
    tok_info = m7g1.verify_mistral_tokenizer_hygiene(mtok)
    d10_tids = list(tok_info["d10_tids"])

    print("[M7-G1b] Building M7-G1 census records & prompt-digit metadata...", flush=True)
    records, slice_indices, diag_indices, _ = m7g1.build_all_mistral_census_records(mtok, tok_info)
    pdig_meta = build_prompt_digit_sets(records, diag_indices, d10_tids)

    diag_flat: list[int] = []
    diag_groups: dict[str, list[int]] = {}
    for c_i, c in enumerate(m7g1.DIAG_CELLS_8):
        diag_groups[c] = list(range(c_i * 160, (c_i + 1) * 160))
        diag_flat.extend(diag_indices[c])
    diag_groups["tables_4cells"] = list(range(0, 4 * 160))
    diag_groups["lookup_6cells"] = list(range(0, 6 * 160))
    diag_groups["scope_2cells"] = list(range(6 * 160, 8 * 160))
    diag_groups["table_rows_2"] = list(range(2 * 160, 4 * 160))
    assert len(diag_flat) == 1280

    vt12_flat = diag_indices["V:T1_table_near"] + diag_indices["V:T2_table_markdown"]
    vt12_groups = {"V:T1_table_near": list(range(0, 160)), "V:T2_table_markdown": list(range(160, 320))}

    stayout_flat: list[int] = []
    stayout_groups: dict[str, list[int]] = {}
    for ci, c in enumerate(STAYOUT_KO_CELLS):
        stayout_groups[c] = list(range(ci * 160, (ci + 1) * 160))
        stayout_flat.extend(slice_indices[c])

    # Positive controls on raw form (table_rows_recent + scope_V1:py_nocmt)
    raw_ctrl_flat = diag_indices["s3a:table_rows_recent"] + diag_indices["scope_V1:py_nocmt"]

    print(f"[M7-G1b] Loading {m7g1.MODEL_ID_MISTRAL}@{m7g1.EXPECTED_REV_MISTRAL[:12]} (bf16, sdpa, pwr_cap={pwr_cap:.1f}W)...", flush=True)
    dev = torch.device("cuda")
    model = AutoModelForCausalLM.from_pretrained(
        str(snap), dtype=torch.bfloat16, local_files_only=True, attn_implementation="sdpa"
    ).to(dev)
    for p in model.parameters():
        p.requires_grad_(False)
    del p
    model.eval()
    lm = model.model
    W_lm = model.lm_head.weight.detach()
    d10_t = torch.tensor(d10_tids, dtype=torch.long, device=dev)
    W_unemb_eff_np = (W_lm[d10_t].detach().float() * lm.norm.weight.detach().float().unsqueeze(0)).cpu().numpy()  # (10, 4096)
    del d10_t

    # ---- PART 1 + 3 + 4 GPU PASS: ALL-1,024-head W_OV + L8..L28 binding + PR + paradox states ----
    t1 = time.time()
    print("[M7-G1b] Pass A: ALL-1,024-head frozen W_OV digit-copy census + L8..L28/PR/paradox captures (1,280 pri_space)...", flush=True)
    pass_pri = run_wov_and_capture_pass(
        lm, W_lm, records, diag_flat, "ids_pri_space", "span_pri", d10_tids, dev, batch_size=16
    )
    print(f"  [Pass A pri OK in {time.time()-t1:.1f}s] peak_vram={torch.cuda.max_memory_allocated()/(1024**3):.2f} GB", flush=True)

    # Raw positive control capture (320 items: table_rows_recent + scope_V1)
    pass_raw_ctrl = run_wov_and_capture_pass(
        lm, W_lm, records, raw_ctrl_flat, "ids_raw", "span_raw", d10_tids, dev, batch_size=16,
        capture_bind_layers=(), capture_paradox_layers=PARADOX_LAYERS,
    )

    # ---- PART 2 GPU PASS: Exact Causal KO & FORCE_GOLD Interventions (Forked from L16) ----
    t2 = time.time()
    print("[M7-G1b] Pass B1: 17 single-head KO + 17 single-head FORCE_GOLD + 6 joint/damper sets on DIAG_CELLS_8 (1,280 items)...", flush=True)
    interventions_diag: dict[str, list[tuple[int, int, str]]] = {}
    for (l, h) in CANDIDATE_HEADS_17:
        interventions_diag[f"KO_{head_name(l, h)}"] = [(l, h, "ko")]
        interventions_diag[f"FG_{head_name(l, h)}"] = [(l, h, "force_gold")]
    for sname, hlist in CANDIDATE_SETS_NAMED.items():
        interventions_diag[f"FG_SET_{sname}"] = [(l, h, "force_gold") for (l, h) in hlist]
    interventions_diag["FG_M7_CHOOSE6_PLUS_KO_L19H10"] = (
        [(l, h, "force_gold") for (l, h) in CANDIDATE_SETS_NAMED["M7_CHOOSE6"]] + [(19, 10, "ko")]
    )
    interventions_diag["FG_DLA_SWAPPED6_PLUS_KO_L19H10"] = (
        [(l, h, "force_gold") for (l, h) in CANDIDATE_SETS_NAMED["M7_DLA_SWAPPED6"]] + [(19, 10, "ko")]
    )
    # Also dynamically add top-6 W_OV pos_gold positive copiers in L16..L31 discovered in Pass A!
    top6_wov_l16 = [
        (x["layer"], x["h_idx"])
        for x in sorted(
            [
                {"layer": l, "h_idx": h, "m": float(pass_pri["wov_gold"]["margin_mean"][diag_groups["lookup_6cells"], l, h].mean())}
                for l in range(FORK_LAYER, m7g1.MISTRAL_N_LAYERS)
                for h in range(m7g1.MISTRAL_N_Q_HEADS)
            ],
            key=lambda z: z["m"],
            reverse=True,
        )[:6]
    ]
    interventions_diag["FG_SET_TOP6_WOV_L16_31"] = [(l, h, "force_gold") for (l, h) in top6_wov_l16]
    # Also test top-6 W_OV restricted to Choose band L18..L24!
    top6_wov_l18_24 = [
        (x["layer"], x["h_idx"])
        for x in sorted(
            [
                {"layer": l, "h_idx": h, "m": float(pass_pri["wov_gold"]["margin_mean"][diag_groups["lookup_6cells"], l, h].mean())}
                for l in range(18, 25)
                for h in range(m7g1.MISTRAL_N_Q_HEADS)
            ],
            key=lambda z: z["m"],
            reverse=True,
        )[:6]
    ]
    interventions_diag["FG_SET_TOP6_WOV_L18_24"] = [(l, h, "force_gold") for (l, h) in top6_wov_l18_24]
    # Include any newly discovered top6_wov_l18_24 heads as single-head FG too if not already in CANDIDATE_HEADS_17
    for (l, h) in top6_wov_l18_24:
        k_fg = f"FG_{head_name(l, h)}"
        if k_fg not in interventions_diag:
            interventions_diag[k_fg] = [(l, h, "force_gold")]
            interventions_diag[f"KO_{head_name(l, h)}"] = [(l, h, "ko")]

    causal_diag_raw = run_forked_causal_interventions(
        lm, W_lm, records, diag_flat, "ids_pri_space", "span_pri", interventions_diag, d10_tids, dev, batch_size=32
    )
    # Parity check: forked BASELINE vs Pass A final_top1 (note bs=32 vs bs=16 can differ on rare tie; check agreement!)
    base_agree_diag = int(np.sum(causal_diag_raw["pred_top1"]["BASELINE"] == pass_pri["final_top1"]))
    assert base_agree_diag >= 1272, f"Forked BASELINE vs Pass A disagree: {base_agree_diag}/1280"
    print(f"  [Pass B1 OK in {time.time()-t2:.1f}s] BASELINE vs Pass A agree={base_agree_diag}/1280", flush=True)

    # Pass B2: FORCE_GOLD_END on V:T1 & V:T2 (320 items — testing row-end vs value-token copy!)
    t3 = time.time()
    interventions_vt12_end: dict[str, list[tuple[int, int, str]]] = {}
    for (l, h) in CANDIDATE_HEADS_17:
        interventions_vt12_end[f"FG_END_{head_name(l, h)}"] = [(l, h, "force_gold_end")]
    for sname, hlist in CANDIDATE_SETS_NAMED.items():
        interventions_vt12_end[f"FG_END_SET_{sname}"] = [(l, h, "force_gold_end") for (l, h) in hlist]
    causal_vt12_end_raw = run_forked_causal_interventions(
        lm, W_lm, records, vt12_flat, "ids_pri_space", "span_pri", interventions_vt12_end, d10_tids, dev, batch_size=32
    )

    # Pass B3: Single-head KO collateral audit on stay-out cost cells (alias_chain:B, compute_inc:A, V:S3 = 480 items!)
    interventions_stayout: dict[str, list[tuple[int, int, str]]] = {}
    ko_heads_all = sorted(set(CANDIDATE_HEADS_17) | set(top6_wov_l18_24))
    for (l, h) in ko_heads_all:
        interventions_stayout[f"KO_{head_name(l, h)}"] = [(l, h, "ko")]
    causal_stayout_raw = run_forked_causal_interventions(
        lm, W_lm, records, stayout_flat, "ids_pri_space", None, interventions_stayout, d10_tids, dev, batch_size=32
    )
    peak_vram_gb = round(float(torch.cuda.max_memory_allocated() / (1024.0**3)), 2)
    print(f"  [Pass B2+B3 OK in {time.time()-t3:.1f}s] peak_vram={peak_vram_gb:.2f} GB", flush=True)

    # Unload GPU model before CPU probes & SVD!
    del model, lm, W_lm
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.synchronize()
    post_vram_mb = round(float(torch.cuda.memory_allocated() / (1024.0 * 1024.0)), 2)
    assert post_vram_mb < 128.0, f"Post-unload VRAM leak: {post_vram_mb} MB"

    # ---- CPU ANALYSIS ----
    print("[M7-G1b] Running CPU analysis: W_OV summaries, causal tables, paradox forensics, V:T1 binding, & SVD PR...", flush=True)

    # 1. W_OV Digit-Copy Census (pos_gold & pos_gold_end)
    part1_wov = {
        "top6_wov_discovered_L16_31_lookup6": [head_name(l, h) for (l, h) in top6_wov_l16],
        "top6_wov_discovered_L18_24_lookup6": [head_name(l, h) for (l, h) in top6_wov_l18_24],
        "pos_gold_by_group": {
            g: summarize_wov_slice(pass_pri["wov_gold"], np.asarray(diag_groups[g], dtype=np.int64))
            for g in ("lookup_6cells", "tables_4cells", "table_rows_2", "scope_2cells", "V:T1_table_near", "V:T2_table_markdown")
        },
        "pos_gold_end_by_group": {
            g: summarize_wov_slice(pass_pri["wov_end"], np.asarray(diag_groups[g], dtype=np.int64))
            for g in ("V:T1_table_near", "V:T2_table_markdown")
        },
    }

    # 2. Causal KO & FORCE_GOLD Summaries
    part2_causal = {
        "diag_8cells": summarize_causal_table(causal_diag_raw, records, diag_flat, diag_groups),
        "vt12_force_gold_end": summarize_causal_table(causal_vt12_end_raw, records, vt12_flat, vt12_groups),
        "stayout_ko_collateral": summarize_causal_table(causal_stayout_raw, records, stayout_flat, stayout_groups),
    }

    # 3. Paradox Forensics & W_probe vs W_unemb Geometry
    part3_paradox: dict[str, Any] = {"pri_space": {}, "raw_controls": {}}
    for cell in PARADOX_CELLS_PRI:
        loc = diag_groups[cell]
        ix_global = [diag_flat[k] for k in loc]
        loc_np = np.asarray(loc, dtype=np.int64)
        ans_d = np.asarray([records[ri]["ans_digit"] for ri in ix_global], dtype=np.int64)
        wf = analyze_wrong_answer_identity(
            records, ix_global, pass_pri["final_top1"][loc_np], pass_pri["final_d10_logits"][loc_np], d10_tids, pdig_meta
        )
        # Also track gold mean rank across L20, L24, L28, L31
        rank_by_l = {}
        geom_by_l = {}
        for l in PARADOX_LAYERS:
            lg_l = pass_pri["ll_d10_by_layer"][l][loc_np]
            rks = []
            for k_i in range(len(loc)):
                ord_d = np.argsort(-lg_l[k_i])
                rks.append(int(np.where(ord_d == ans_d[k_i])[0][0]) + 1)
            rank_by_l[f"L{l}"] = {
                "gold_mean_rank": round(float(np.mean(rks)), 3),
                "d10_argmax_acc": round(float(np.mean(np.argmax(lg_l, axis=-1) == ans_d)), 5),
                "d10_argmin_acc": round(float(np.mean(np.argmin(lg_l, axis=-1) == ans_d)), 5),
            }
            geom_by_l[f"L{l}"] = probe_vs_unembedding_geometry(pass_pri["h_ans_by_layer"][l][loc_np], ans_d, W_unemb_eff_np)
        part3_paradox["pri_space"][cell] = {
            "wrong_identity_and_ranks": wf,
            "logit_lens_ranks_by_layer": rank_by_l,
            "wprobe_vs_wunemb_by_layer": geom_by_l,
        }

    # Raw positive controls (table_rows_recent raw, scope_V1 raw)
    for ci, cell in enumerate(("s3a:table_rows_recent", "scope_V1:py_nocmt")):
        loc_np = np.arange(ci * 160, (ci + 1) * 160, dtype=np.int64)
        ix_global = [raw_ctrl_flat[k] for k in loc_np]
        ans_d = np.asarray([records[ri]["ans_digit"] for ri in ix_global], dtype=np.int64)
        wf_r = analyze_wrong_answer_identity(
            records, ix_global, pass_raw_ctrl["final_top1"][loc_np], pass_raw_ctrl["final_d10_logits"][loc_np], d10_tids, pdig_meta
        )
        geom_r = {
            f"L{l}": probe_vs_unembedding_geometry(pass_raw_ctrl["h_ans_by_layer"][l][loc_np], ans_d, W_unemb_eff_np)
            for l in PARADOX_LAYERS
        }
        part3_paradox["raw_controls"][cell] = {"wrong_identity_and_ranks": wf_r, "wprobe_vs_wunemb_by_layer": geom_r}

    # 4. V:T1 & V:T2 Causal Binding Depth across L8..L28 (at pos_gold_end vs causally blind pos_gold)
    vt12_local = pass_pri["vt12_local"]
    part4_binding: dict[str, Any] = {
        "m7_g1_site_confirmation": (
            "Confirmed: M7-G1 L16 gold_vs_comp_role = 0.994 on V:T1_table_near was measured at pos_gold "
            "(<dv> digit token, which precedes <nm> in 'R5 | <dv> | <nm>' and is causally blind to <nm>, "
            "so it reflects row-position/recency rather than value-to-name binding). Below measures both "
            "pos_gold (<dv>) and pos_gold_end (<nm> in V:T1, '|' in V:T2) across L8..L28."
        ),
        "cells": {},
    }
    for cell in ("V:T1_table_near", "V:T2_table_markdown"):
        v_pos = np.asarray([idx for idx, k in enumerate(vt12_local) if records[diag_flat[k]]["slice"] == cell], dtype=np.int64)
        diag_k = np.asarray([vt12_local[idx] for idx in v_pos], dtype=np.int64)
        assert len(v_pos) == 160
        ans_d = np.asarray([records[diag_flat[k]]["ans_digit"] for k in diag_k], dtype=np.int64)
        strata_c = [f"{records[diag_flat[k]]['subtag']}|L{records[diag_flat[k]]['n_lines']}" for k in diag_k]
        ol_mask = np.asarray([len(records[diag_flat[k]]["span_pri"]["pos_other_last_end"]) > 0 for k in diag_k], dtype=bool)
        assert int(np.sum(ol_mask)) == 80
        strata_ol = [strata_c[j] for j in range(160) if ol_mask[j]]

        by_l: dict[str, Any] = {}
        for l in BIND_LAYERS_VT12:
            src_l = pass_pri["vt12_src"][l]
            ha_l = pass_pri["h_ans_by_layer"][l][diag_k]
            ge = src_l["gold_end"][v_pos]
            ce = src_l["comp_end"][v_pos]
            me = src_l["mid_end"][v_pos]
            ole = src_l["other_last_end"][v_pos[ol_mask]]
            by_l[f"L{l}"] = {
                "val_at_pos_gold": m7g1.oof_multiclass_ridge_probe(src_l["gold"][v_pos], ans_d, n_classes=10)["oof_acc"],
                "val_at_pos_gold_end": m7g1.oof_multiclass_ridge_probe(ge, ans_d, n_classes=10)["oof_acc"],
                "gold_end_gt_comp_end": m7g1.oof_binary_gold_vs_comp_probe(ge, ce, strata=strata_c),
                "bilinear_q_to_end_3w": m7g1.oof_bilinear_query_to_source_match(
                    ha_l, [ge, ce, me], ["gold", "comp", "mid"], strata=strata_c, pca_k=32
                ),
                "bilinear_q_to_end_4w_nr": m7g1.oof_bilinear_query_to_source_match(
                    ha_l[ol_mask], [ge[ol_mask], ce[ol_mask], me[ol_mask], ole],
                    ["gold", "comp", "mid", "other_last"], strata=strata_ol, pca_k=32
                ),
            }
        part4_binding["cells"][cell] = by_l

    # 5. Exact SVD Effective Rank (PR via kv14_mod.pca_effective_rank_64) at L12..L24 (for Mouse!)
    pr_local = pass_pri["pr_local"]
    part5_pr: dict[str, Any] = {"state_space": "post_mlp_residual_h_4096d", "by_cell": {}, "pooled_3fmt_lookup": {}}
    for cell in PR_SINGLE_CELLS:
        p_pos = np.asarray([idx for idx, k in enumerate(pr_local) if records[diag_flat[k]]["slice"] == cell], dtype=np.int64)
        diag_k = np.asarray([pr_local[idx] for idx in p_pos], dtype=np.int64)
        assert len(p_pos) == 160
        part5_pr["by_cell"][cell] = {}
        for l in PR_LAYERS:
            part5_pr["by_cell"][cell][f"L{l}"] = {
                "pos_gold": kv14_mod.pca_effective_rank_64(pass_pri["pr_src"][l]["gold"][p_pos]),
                "pos_gold_end": kv14_mod.pca_effective_rank_64(pass_pri["pr_src"][l]["gold_end"][p_pos]),
                "h_ans": kv14_mod.pca_effective_rank_64(pass_pri["h_ans_by_layer"][l][diag_k]),
            }
    # Pooled 3-format lookup (V:T2 + V:T1 + s3a:table_rows_not_recent = 480 items, matching Gemma KV14 & tinyarch!)
    p_3fmt = np.asarray(
        [idx for idx, k in enumerate(pr_local) if records[diag_flat[k]]["slice"] in ("V:T2_table_markdown", "V:T1_table_near", "s3a:table_rows_not_recent")],
        dtype=np.int64,
    )
    dk_3fmt = np.asarray([pr_local[idx] for idx in p_3fmt], dtype=np.int64)
    assert len(p_3fmt) == 480
    for l in PR_LAYERS:
        part5_pr["pooled_3fmt_lookup"][f"L{l}"] = {
            "pos_gold": kv14_mod.pca_effective_rank_64(pass_pri["pr_src"][l]["gold"][p_3fmt]),
            "pos_gold_end": kv14_mod.pca_effective_rank_64(pass_pri["pr_src"][l]["gold_end"][p_3fmt]),
            "h_ans": kv14_mod.pca_effective_rank_64(pass_pri["h_ans_by_layer"][l][dk_3fmt]),
        }

    # Print concise executive console summary
    print("\n=== [M7-G1b SUMMARY] ===", flush=True)
    print("  Top-6 W_OV copiers (L16..31):", part1_wov["top6_wov_discovered_L16_31_lookup6"])
    print("  Top-6 W_OV copiers (L18..24):", part1_wov["top6_wov_discovered_L18_24_lookup6"])
    for nm in (
        "BASELINE", "FG_SET_M7_CHOOSE6", "FG_SET_M7_CHOOSE6_PLUS_DLA2", "FG_SET_M7_DLA_SWAPPED6",
        "FG_SET_TOP6_WOV_L18_24", "FG_SET_TOP6_WOV_L16_31", "KO_L19H10", "FG_M7_CHOOSE6_PLUS_KO_L19H10",
    ):
        row = part2_causal["diag_8cells"][nm]
        print(
            f"  {nm:30s}: tbl2={row['table_rows_2']['acc']:.3f} T1={row['V:T1_table_near']['acc']:.3f} "
            f"T2={row['V:T2_table_markdown']['acc']:.3f} sv1={row['scope_V1:py_nocmt']['acc']:.3f} "
            f"S1={row['V:S1_scope_shapes']['acc']:.3f}",
            flush=True,
        )
    for cell in ("s3a:table_rows_not_recent", "s3a:table_rows_recent"):
        p3 = part3_paradox["pri_space"][cell]
        g24 = p3["wprobe_vs_wunemb_by_layer"]["L24"]
        wf = p3["wrong_identity_and_ranks"]
        print(
            f"  PARADOX {cell:25s}: gold_rk={wf['gold_rank_among_d10']['mean_rank_1best_10worst']:.2f} "
            f"not_in_tbl={wf['wrong_breakdown_frac_of_wrong']['not_in_val_table']:.3f} "
            f"argmin={wf['diagnostic_transforms_d10_acc']['raw_argmin_negated']:.3f} "
            f"bias_sub={wf['diagnostic_transforms_d10_acc']['oof_subtract_const_digit_bias']:.3f} | "
            f"L24 diag_cos={g24['wprobe_vs_wunemb_diag_cos']:+.3f} in10d={g24['oof_acc_inside_unemb_10d']:.3f} "
            f"orth={g24['oof_acc_orthogonal_to_unemb']:.3f}",
            flush=True,
        )
    vt1_curve = " ".join(f"L{l}:{part4_binding['cells']['V:T1_table_near'][f'L{l}']['val_at_pos_gold_end']:.2f}" for l in BIND_LAYERS_VT12)
    print(f"  V:T1 val@pos_gold_end (L8..L28): {vt1_curve}", flush=True)
    pr_3f = " ".join(f"L{l}:{part5_pr['pooled_3fmt_lookup'][f'L{l}']['pos_gold']['pr_all']:.1f}/{part5_pr['pooled_3fmt_lookup'][f'L{l}']['pos_gold_end']['pr_all']:.1f}" for l in PR_LAYERS)
    print(f"  3-fmt pooled PR (gold/end):      {pr_3f}", flush=True)

    elapsed = round(time.time() - t0, 2)
    report: dict[str, Any] = {
        "status": "COMPLETE",
        "schema_version": "item_m7_g1b_v1",
        "experiment": "item_m7_g1b_mistral7b_it_wov_ko_paradox",
        "model_id": m7g1.MODEL_ID_MISTRAL,
        "model_revision": m7g1.EXPECTED_REV_MISTRAL,
        "zero_text_stored": True,
        "allow_tf32": False,
        "gpu_power_cap_watts_verified": pwr_cap,
        "peak_vram_gb": peak_vram_gb,
        "post_unload_vram_mb": post_vram_mb,
        "fork_baseline_agree_of_1280": base_agree_diag,
        "part1_wov_digit_copy_census_1024": part1_wov,
        "part2_causal_ko_and_force_gold": part2_causal,
        "part3_table_rows_paradox_forensics": part3_paradox,
        "part4_vt1_vt2_causal_binding_L8_28": part4_binding,
        "part5_svd_effective_rank_pr_L12_24": part5_pr,
        "elapsed_sec": elapsed,
        "script_sha256": old_s2.sha256_file(Path(__file__)),
    }

    txt = json.dumps(report, indent=2, sort_keys=False, allow_nan=False)
    kv14_mod._assert_no_privacy_leak(txt, "m7_g1b_report_json")
    rep_path.write_text(txt + "\n", encoding="utf-8")
    rep_sha = old_s2.sha256_file(rep_path)
    print(
        f"[M7-G1b] DONE in {elapsed:.1f}s | peak_vram={peak_vram_gb:.2f} GB | post_vram={post_vram_mb:.2f} MB | "
        f"report={rep_path.name} ({len(txt)} B, sha={rep_sha[:12]})",
        flush=True,
    )


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Item M7-G1b: Mistral-7B W_OV copy polarity, causal KO/FG, paradox & V:T1 binding.")
    ap.add_argument("--mode", choices=("self_test", "run"), required=True)
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    if args.mode == "self_test":
        run_self_test()
    else:
        run_all()


if __name__ == "__main__":
    main()
