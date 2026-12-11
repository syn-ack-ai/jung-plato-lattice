#!/usr/bin/env python3
"""WHAT THE RELAY READS — Held-out check, attention maps, hand re-aim, & value-line probes.

Authority: AUTHOR'S NOTE (2026-12-07 ~07:45 PT) Item 2 (Qwen3-0.6B-Base, forward-only).
- Fresh set of 160 matched twins from a new disjoint seed SEED_FRESH = 20261324
  (verified 0 overlap with Item 2A SEED_2A = 20261321; exact same render_prose/render_code,
  exact lengths 41 prose / 32 code).
- Relay heads (never called choosers or dampers, per lock 2a):
    RELAY_4 = (L17H1, L16H0, L18H7, L17H9)
    TOP_8   = (L17H1, L16H0, L18H7, L17H9, L15H11, L15H1, L17H0, L16H4)
    Same 5 random-4 sets as bf0ef2f (SEED_WCI_RAND = 20261323).
- (a) Held-out check (NO re-ranking): band L9-L18, top_4, top_8, and the 5 random-4 sets
      on fresh twins (answer_pos; primary prose->code d_said_newest; code->prose companion).
      T = d_said_newest(top_4) on fresh twins.
- (b) Where they look: unpatched eager attention shares at answer_pos on both twins for
      each relay head, L18H2, and the 5 random-4 sets (exact full partitions summing to 1.0:
      newest-value line stmt_3, older-value line(s) stmt_0 & stmt_0+1+2, question line,
      everything else; plus per-stmt 0..4, token_0 sink share, and per-role inside stmt_3/0).
- (c) Re-aim by hand on code twin only (exact eager softmax probability surgery via
      ALL_ATTENTION_FUNCTIONS, 0.0 ULP self-identity parity asserted): for RELAY_4 at
      answer_pos, move attention so stmt_3 gets the item-matched prose twin's stmt_3 share,
      taking extra from older-value lines first (primary: stmt_0 -> stmt_1+2 -> stmt_4 ->
      question; proportional inside stmt_3; delta < 0 returned to stmt_0). Same move on
      the 5 random-4 sets (plus solo relay heads & companion drain/shape checks).
- (d) Is the newest line marked: strictly AFTER unloading GPU (power rule b), fit CPU
      LogisticRegression(C=1.0) probes at value-line positions at L8, L12, L16 across
      roles (value [primary], line_end, name, link, 4-role mean pool) for:
        - q_new_vs_q_old: stmt_3 (1) vs stmt_0 (0) [balanced 160 vs 160]
        - updated_vs_initial: stmt_3,4 (1) vs stmt_0,1,2 (0) [causally accessible!]
        - stmt3_vs_all4: stmt_3 (1) vs stmt_0,1,2,4 (0) [AUROC, bal_acc, 5-way argmax]
        - stmt3_vs_stmt4: stmt_3 (1) vs stmt_4 (0) [causal/position sanity check]
      Within-wording 5-fold item-grouped CV, cross-wording prose->code & code->prose
      (raw train-scaler AND mean-centered-per-domain companion), plus 20 shuffled-label
      controls (SEED_PROBE_SHUF = 20261325).

Registered readings (using T = d_said_newest(top_4) from (a)):
  - CARRIES_DIFFERENT: (c) recovers < 0.25 * T (whatever (b) shows).
  - LOOKS_ELSEWHERE:   in (b) >= 3 of 4 relay heads give stmt_3 >= 0.15 less attention
                       on code than on prose, AND (c) recovers >= 0.50 * T.
  - MIXED otherwise.

Exploratory, forward-only, zero paper/ edits, zero raw text stored in JSON.
Single-token accuracy uses the fp32 read-out, which matches fp64 on 400 of 400 items;
the bf16 read-out matches on 379 (bs=32).
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import random
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import run_exploratory_gap_census_and_teacher_aim_cuda as gc_mod  # noqa: E402
import run_exploratory_key_or_query_cuda as kq_mod  # noqa: E402

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

REV_Q06 = kq_mod.REV_Q06
SEED_2A = kq_mod.SEED_2A  # 20261321 (only for disjointness assertion)
SEED_FRESH = 20261324     # fresh disjoint twin seed (>= 20261324)
SEED_PROBE_SHUF = 20261325
N_PAIRS = 160
N_SHUF = 20
BATCH_SIZE = 32

V4_DIR = SCRIPT_DIR.parent / "v4_reasoning_unlock"
OUT_JSON = V4_DIR / "exploratory_what_the_relay_reads_report.json"
WCI_JSON = V4_DIR / "exploratory_who_carries_it_report.json"

# Fixed from bf0ef2fa without re-ranking
RELAY_4: tuple[tuple[int, int], ...] = ((17, 1), (16, 0), (18, 7), (17, 9))
TOP_8: tuple[tuple[int, int], ...] = (
    (17, 1), (16, 0), (18, 7), (17, 9),
    (15, 11), (15, 1), (17, 0), (16, 4),
)
# Reverse c->p companion sets fixed from bf0ef2fa
TOP_4_C2P: tuple[tuple[int, int], ...] = ((13, 7), (17, 1), (16, 8), (18, 7))
TOP_8_C2P: tuple[tuple[int, int], ...] = (
    (13, 7), (17, 1), (16, 8), (18, 7),
    (18, 15), (17, 9), (13, 11), (17, 8),
)
RAND_4_SETS: tuple[tuple[tuple[int, int], ...], ...] = (
    ((13, 3), (14, 7), (16, 4), (17, 0)),
    ((13, 10), (15, 12), (16, 0), (17, 15)),
    ((14, 3), (14, 12), (15, 7), (17, 2)),
    ((14, 0), (15, 2), (15, 14), (17, 9)),
    ((14, 0), (14, 13), (17, 10), (18, 13)),
)
EXTRA_HEAD_L18H2 = (18, 2)

# Exact token partitions (verified sum == len)
PROSE_STMTS = {
    0: [0, 1, 2, 3, 4, 5],              # Initially {q} is {vf}.  (older-value line of q)
    1: [6, 7, 8, 9, 10, 11],            # Initially {n1} is {vd1}.
    2: [12, 13, 14, 15, 16, 17],        # Initially {n2} is {vd2}.
    3: [18, 19, 20, 21, 22, 23, 24, 25],  # Later {q} is updated to {vn}. (newest-value line of q)
    4: [26, 27, 28, 29, 30, 31, 32, 33],  # Later {n1} is updated to {vr}.
}
PROSE_Q = [34, 35, 36, 37, 38, 39, 40]  # ' The current value of {q} is '

CODE_STMTS = {
    0: [0, 1, 2, 3, 4],       # {q} = {vf}\n  (older-value line of q)
    1: [5, 6, 7, 8, 9],       # {n1} = {vd1}\n
    2: [10, 11, 12, 13, 14],  # {n2} = {vd2}\n
    3: [15, 16, 17, 18, 19],  # {q} = {vn}\n  (newest-value line of q)
    4: [20, 21, 22, 23, 24],  # {n1} = {vr}\n
}
CODE_Q = [25, 26, 27, 28, 29, 30, 31]

PROBE_LAYERS = (8, 12, 16)

FP32_NOTE = (
    "Single-token accuracy uses the fp32 read-out, which matches fp64 on 400 of 400 items; "
    "the bf16 read-out matches on 379 (bs=32)."
)
OPEN_BOOK_NOTE = (
    "OPEN-BOOK SCORES ONLY: closed-context single-token accuracy on 160 fresh Item 2A-style twin pairs "
    "(seed 20261324). Twin swaps also carry item-specific content, not only a wording difference."
)
REFEREE_PRED = (
    "(a) top_4 >= +0.55 on fresh twins; (b) attn gap >= 0.15 on >= 3 of 4 relay heads; "
    "(c) recovers < 0.50 * T -> MIXED or CARRIES_DIFFERENT; "
    "(d) newest line readable on prose at L12, prose read-out does worse on code."
)


def sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def fmt_h(li: int, hi: int) -> str:
    return f"L{li}H{hi}"


def reaim_row_np(
    p: np.ndarray,
    target_new_share: float,
    new_idxs: list[int],
    drain_tiers: list[list[int]],
    return_idxs: list[int],
    increase_only: bool = False,
    target_new_shape: np.ndarray | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Re-aim single fp64 probability vector p[0..L-1] so sum(p[new_idxs]) == target_new_share.

    Drains extra mass sequentially through drain_tiers (proportionally inside each tier).
    If delta < 0 and not increase_only, scales new_idxs down and returns |delta| to return_idxs.
    """
    q = np.array(p, dtype=np.float64, copy=True)
    q = np.maximum(q, 0.0)
    q /= q.sum()
    tgt = float(np.clip(target_new_share, 0.0, 1.0))
    cur = float(q[new_idxs].sum())
    delta = tgt - cur
    meta = {
        "delta": delta,
        "increased": False,
        "decreased": False,
        "tier_used": -1,
        "used_fallback_uniform_new": False,
    }
    if abs(delta) < 1e-12:
        return q, meta
    if delta > 0.0:
        meta["increased"] = True
        rem = delta
        for ti, tidxs in enumerate(drain_tiers):
            if rem <= 1e-12:
                break
            avail = float(q[tidxs].sum())
            if avail <= 1e-15:
                continue
            take = min(avail, rem)
            q[tidxs] *= (avail - take) / avail
            rem -= take
            meta["tier_used"] = ti
        # Guard tiny float residual across any remaining non-new tokens
        if rem > 1e-9:
            other_mask = np.ones(len(q), dtype=bool)
            other_mask[new_idxs] = False
            av_o = float(q[other_mask].sum())
            if av_o > 1e-15:
                tk = min(av_o, rem)
                q[other_mask] *= (av_o - tk) / av_o
                rem -= tk
        actual_tgt = cur + (delta - max(0.0, rem))
        if target_new_shape is not None and float(target_new_shape.sum()) > 1e-12:
            shp = target_new_shape / float(target_new_shape.sum())
            q[new_idxs] = actual_tgt * shp
        elif cur > 1e-10:
            q[new_idxs] *= actual_tgt / cur
        else:
            q[new_idxs] = actual_tgt / float(len(new_idxs))
            meta["used_fallback_uniform_new"] = True
    else:
        if increase_only:
            return q, meta
        meta["decreased"] = True
        give = -delta
        if target_new_shape is not None and float(target_new_shape.sum()) > 1e-12:
            shp = target_new_shape / float(target_new_shape.sum())
            q[new_idxs] = tgt * shp
        elif cur > 1e-12:
            q[new_idxs] *= tgt / cur
        else:
            q[new_idxs] = 0.0
        r_sum = float(q[return_idxs].sum())
        if r_sum > 1e-10:
            q[return_idxs] *= (r_sum + give) / r_sum
        else:
            q[return_idxs] += give / float(len(return_idxs))

    q = np.maximum(q, 0.0)
    q /= q.sum()
    return q, meta


def decide_relay_reads_verdict(
    T_top4_fresh: float,
    head_gaps_prose_minus_code: dict[str, float],
    reaim_delta: float,
) -> dict[str, Any]:
    n_gap_ge_015 = sum(1 for v in head_gaps_prose_minus_code.values() if v >= 0.15)
    if T_top4_fresh <= 1e-9:
        label = "UNTESTABLE_T_LE_0"
        frac = None
    else:
        frac = reaim_delta / T_top4_fresh
        if reaim_delta < 0.25 * T_top4_fresh:
            label = "CARRIES_DIFFERENT"
        elif n_gap_ge_015 >= 3 and reaim_delta >= 0.50 * T_top4_fresh:
            label = "LOOKS_ELSEWHERE"
        else:
            label = "MIXED"
    return {
        "label": label,
        "T_top4_fresh_d_said_newest": round(float(T_top4_fresh), 5),
        "reaim_d_said_newest": round(float(reaim_delta), 5),
        "reaim_frac_of_T": round(float(frac), 5) if frac is not None else None,
        "n_relay_heads_gap_ge_015": int(n_gap_ge_015),
        "head_gaps_stmt3_prose_minus_code": {k: round(float(v), 5) for k, v in head_gaps_prose_minus_code.items()},
        "worse_diagnostic": bool(reaim_delta < -0.05),
        "referee_prediction": REFEREE_PRED,
        "referee_prediction_checks": {
            "a_top4_fresh_ge_055": bool(T_top4_fresh >= 0.55),
            "b_at_least_3_heads_gap_ge_015": bool(n_gap_ge_015 >= 3),
            "c_recovers_under_half_T": bool(T_top4_fresh > 0 and reaim_delta < 0.50 * T_top4_fresh),
            "label_mixed_or_carries_different": bool(label in ("MIXED", "CARRIES_DIFFERENT")),
        },
    }


def mode_self_test() -> None:
    # Verify exact partition coverage
    ps = sorted(i for lst in list(PROSE_STMTS.values()) + [PROSE_Q] for i in lst)
    cs = sorted(i for lst in list(CODE_STMTS.values()) + [CODE_Q] for i in lst)
    assert ps == list(range(41)) and cs == list(range(32))

    # Re-aim unit tests
    p = np.zeros(32, dtype=np.float64)
    p[0:5] = [0.20, 0.05, 0.05, 0.15, 0.05]   # stmt_0 = 0.50
    p[5:10] = 0.02                             # stmt_1 = 0.10
    p[15:20] = [0.02, 0.01, 0.01, 0.05, 0.01] # stmt_3 = 0.10
    p[25:32] = 0.30 / 7.0                      # Q = 0.30
    tiers = [CODE_STMTS[0], CODE_STMTS[1] + CODE_STMTS[2], CODE_STMTS[4], CODE_Q]

    # Case 1: increase within stmt_0 budget (0.10 -> 0.45, delta=+0.35 <= 0.50)
    q1, m1 = reaim_row_np(p, 0.45, CODE_STMTS[3], tiers, CODE_STMTS[0])
    assert abs(q1.sum() - 1.0) < 1e-12
    assert abs(q1[CODE_STMTS[3]].sum() - 0.45) < 1e-10
    assert abs(q1[CODE_STMTS[0]].sum() - 0.15) < 1e-10
    assert abs(q1[CODE_STMTS[1]].sum() - 0.10) < 1e-10
    assert m1["tier_used"] == 0

    # Case 2: increase spilling stmt_0 -> stmt_1+2 -> Q (0.10 -> 0.80, delta=+0.70)
    q2, m2 = reaim_row_np(p, 0.80, CODE_STMTS[3], tiers, CODE_STMTS[0])
    assert abs(q2.sum() - 1.0) < 1e-12
    assert abs(q2[CODE_STMTS[3]].sum() - 0.80) < 1e-10
    assert q2[CODE_STMTS[0]].sum() < 1e-12 and q2[CODE_STMTS[1]].sum() < 1e-12
    assert abs(q2[CODE_Q].sum() - 0.20) < 1e-10
    assert m2["tier_used"] == 3

    # Case 3: decrease (0.10 -> 0.04) returns +0.06 to stmt_0
    q3, m3 = reaim_row_np(p, 0.04, CODE_STMTS[3], tiers, CODE_STMTS[0])
    assert abs(q3[CODE_STMTS[3]].sum() - 0.04) < 1e-10
    assert abs(q3[CODE_STMTS[0]].sum() - 0.56) < 1e-10
    assert m3["decreased"] is True

    # Case 4: increase_only leaves delta < 0 untouched
    q4, _ = reaim_row_np(p, 0.04, CODE_STMTS[3], tiers, CODE_STMTS[0], increase_only=True)
    assert np.allclose(q4, p, atol=1e-12)

    # Verdict logic tests
    g_hi = {"a": 0.20, "b": 0.18, "c": 0.15, "d": 0.05}
    g_lo = {"a": 0.20, "b": 0.18, "c": 0.10, "d": 0.05}
    assert decide_relay_reads_verdict(0.60, g_hi, 0.35)["label"] == "LOOKS_ELSEWHERE"
    assert decide_relay_reads_verdict(0.60, g_hi, 0.14)["label"] == "CARRIES_DIFFERENT"
    assert decide_relay_reads_verdict(0.60, g_lo, 0.10)["label"] == "CARRIES_DIFFERENT"
    assert decide_relay_reads_verdict(0.60, g_hi, 0.20)["label"] == "MIXED"
    assert decide_relay_reads_verdict(0.60, g_lo, 0.40)["label"] == "MIXED"
    assert decide_relay_reads_verdict(0.0, g_hi, 0.0)["label"] == "UNTESTABLE_T_LE_0"

    # Match WCI report heads if present
    if WCI_JSON.exists():
        w = json.loads(WCI_JSON.read_text())
        assert w["results"]["answer_pos"]["prose_into_code"]["groups"]["top_4"]["heads"] == [fmt_h(*h) for h in RELAY_4]
        assert w["results"]["answer_pos"]["prose_into_code"]["groups"]["top_8"]["heads"] == [fmt_h(*h) for h in TOP_8]
        assert w["random_head_sets_L13_L18"]["rand_4"] == [[fmt_h(*h) for h in s] for s in RAND_4_SETS]

    print("SELF_TEST_PASS")


def run_probe_suite(
    h_prose: dict[int, np.ndarray],
    h_code: dict[int, np.ndarray],
) -> dict[str, Any]:
    """Run CPU LogisticRegression probes on value-line residuals (GPU already unloaded!)."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import balanced_accuracy_score, roc_auc_score
    from sklearn.model_selection import GroupKFold
    from sklearn.preprocessing import StandardScaler

    # h_prose[li]: [N, 41, 1024] float32; h_code[li]: [N, 32, 1024] float32
    def _extract_role(h: np.ndarray, roles_dict: dict[str, list[int]], role: str) -> np.ndarray:
        # returns [N, 5, 1024]
        if role == "mean_4roles":
            parts = [h[:, roles_dict[rk], :] for rk in ("name", "link", "value", "line_end")]
            return np.mean(parts, axis=0)
        return h[:, roles_dict[role], :]

    def _fit_score_pair(
        X_tr: np.ndarray, y_tr: np.ndarray,
        X_te: np.ndarray, y_te: np.ndarray,
        center_domain: bool = False,
    ) -> tuple[float, float, np.ndarray]:
        if center_domain:
            sc_tr = StandardScaler().fit(X_tr)
            sc_te = StandardScaler().fit(X_te)
            Xtr_s = sc_tr.transform(X_tr)
            Xte_s = sc_te.transform(X_te)
        else:
            sc = StandardScaler().fit(X_tr)
            Xtr_s = sc.transform(X_tr)
            Xte_s = sc.transform(X_te)
        clf = LogisticRegression(C=1.0, max_iter=1000, solver="lbfgs")
        clf.fit(Xtr_s, y_tr)
        prob = clf.predict_proba(Xte_s)[:, 1]
        pred = (prob >= 0.5).astype(np.int64)
        bacc = float(balanced_accuracy_score(y_te, pred))
        auc = float(roc_auc_score(y_te, prob))
        return bacc, auc, prob

    def _cv_within(X_all: np.ndarray, y_all: np.ndarray, groups: np.ndarray) -> tuple[float, float, np.ndarray]:
        gkf = GroupKFold(n_splits=5)
        oof = np.empty(len(y_all), dtype=np.float64)
        for tr_i, te_i in gkf.split(X_all, y_all, groups):
            _, _, pr = _fit_score_pair(X_all[tr_i], y_all[tr_i], X_all[te_i], y_all[te_i], center_domain=False)
            oof[te_i] = pr
        pred = (oof >= 0.5).astype(np.int64)
        return float(balanced_accuracy_score(y_all, pred)), float(roc_auc_score(y_all, oof)), oof

    rng = np.random.default_rng(SEED_PROBE_SHUF)
    # Pre-generate 20 per-item permutations for clean shuffled-label controls
    shuf_2 = [rng.integers(0, 2, size=N_PAIRS) for _ in range(N_SHUF)]
    shuf_5 = [np.array([rng.permutation(5) for _ in range(N_PAIRS)]) for _ in range(N_SHUF)]

    roles = ("value", "line_end", "name", "link", "mean_4roles")
    tasks = {
        "q_new_vs_q_old": {"stmts": [0, 3], "pos_stmts": {3}, "note": "Queried entity stmt_3 (newest) vs stmt_0 (older); balanced 50/50. Confounds repeat-write with position 3 vs 0."},
        "updated_vs_initial": {"stmts": [0, 1, 2, 3, 4], "pos_stmts": {3, 4}, "note": "Causally accessible repeat-entity update (stmt_3,4) vs initial write (stmt_0,1,2); balance 2/5 vs 3/5."},
        "stmt3_vs_all4": {"stmts": [0, 1, 2, 3, 4], "pos_stmts": {3}, "note": "stmt_3 vs {0,1,2,4}; also reports 5-way per-item argmax accuracy."},
        "stmt3_vs_stmt4": {"stmts": [3, 4], "pos_stmts": {3}, "note": "Causal sanity check: both are updated lines before question line (cannot see which entity will be queried; only distinguishes slot 3 vs 4)."},
    }

    out: dict[str, Any] = {
        "causal_note": (
            "Value lines (stmt 0..4) precede the question line under causal attention, so probes at L8/L12/L16 "
            "cannot read which entity will later be queried; they read update-vs-initial / position cues. "
            "Both train-domain-standardized (raw transfer) and per-domain-standardized (direction-only transfer) "
            "are reported."
        ),
        "n_items": N_PAIRS,
        "cv_folds": 5,
        "n_shuffles": N_SHUF,
        "seed_shuf": SEED_PROBE_SHUF,
        "by_layer": {},
    }

    for li in PROBE_LAYERS:
        l_out: dict[str, Any] = {}
        for role in roles:
            rp = _extract_role(h_prose[li], kq_mod.PROSE_ROLES, role)  # [N, 5, 1024]
            rc = _extract_role(h_code[li], kq_mod.CODE_ROLES, role)    # [N, 5, 1024]
            r_out: dict[str, Any] = {}
            for tnm, tspec in tasks.items():
                st_list = tspec["stmts"]
                K = len(st_list)
                Xp = rp[:, st_list, :].reshape(N_PAIRS * K, -1)
                Xc = rc[:, st_list, :].reshape(N_PAIRS * K, -1)
                y_1 = np.array([1 if s in tspec["pos_stmts"] else 0 for s in st_list], dtype=np.int64)
                y = np.tile(y_1, N_PAIRS)
                grp = np.repeat(np.arange(N_PAIRS, dtype=np.int64), K)

                p2p_b, p2p_a, p2p_oof = _cv_within(Xp, y, grp)
                c2c_b, c2c_a, c2c_oof = _cv_within(Xc, y, grp)
                p2c_b, p2c_a, p2c_pr = _fit_score_pair(Xp, y, Xc, y, center_domain=False)
                c2p_b, c2p_a, c2p_pr = _fit_score_pair(Xc, y, Xp, y, center_domain=False)
                p2c_cb, p2c_ca, p2c_cpr = _fit_score_pair(Xp, y, Xc, y, center_domain=True)
                c2p_cb, c2p_ca, c2p_cpr = _fit_score_pair(Xc, y, Xp, y, center_domain=True)

                rec: dict[str, Any] = {
                    "prose_cv_bal_acc": round(p2p_b, 5), "prose_cv_auc": round(p2p_a, 5),
                    "code_cv_bal_acc": round(c2c_b, 5), "code_cv_auc": round(c2c_a, 5),
                    "prose_to_code_bal_acc": round(p2c_b, 5), "prose_to_code_auc": round(p2c_a, 5),
                    "code_to_prose_bal_acc": round(c2p_b, 5), "code_to_prose_auc": round(c2p_a, 5),
                    "prose_to_code_centered_bal_acc": round(p2c_cb, 5), "prose_to_code_centered_auc": round(p2c_ca, 5),
                    "code_to_prose_centered_bal_acc": round(c2p_cb, 5), "code_to_prose_centered_auc": round(c2p_ca, 5),
                }
                if tnm == "stmt3_vs_all4":
                    pos_i = st_list.index(3)
                    rec["argmax5_prose_cv"] = round(float((p2p_oof.reshape(N_PAIRS, 5).argmax(axis=1) == pos_i).mean()), 5)
                    rec["argmax5_code_cv"] = round(float((c2c_oof.reshape(N_PAIRS, 5).argmax(axis=1) == pos_i).mean()), 5)
                    rec["argmax5_prose_to_code"] = round(float((p2c_pr.reshape(N_PAIRS, 5).argmax(axis=1) == pos_i).mean()), 5)
                    rec["argmax5_code_to_prose"] = round(float((c2p_pr.reshape(N_PAIRS, 5).argmax(axis=1) == pos_i).mean()), 5)
                    rec["argmax5_prose_to_code_centered"] = round(float((p2c_cpr.reshape(N_PAIRS, 5).argmax(axis=1) == pos_i).mean()), 5)
                    rec["argmax5_code_to_prose_centered"] = round(float((c2p_cpr.reshape(N_PAIRS, 5).argmax(axis=1) == pos_i).mean()), 5)

                # Shuffled-label controls (run on primary roles value, line_end, mean_4roles, & all tasks)
                if role in ("value", "line_end", "mean_4roles"):
                    sb_p2c, sa_p2c, sb_c2p, sa_c2p = [], [], [], []
                    sb_p_cv, sb_c_cv = [], []
                    for si in range(N_SHUF):
                        if K == 2:
                            fl = shuf_2[si]
                            ys = np.stack([fl, 1 - fl], axis=1).ravel()
                        else:
                            pm = shuf_5[si]
                            ys = y_1[pm].ravel()
                        b1, a1, _ = _fit_score_pair(Xp, ys, Xc, ys, center_domain=False)
                        b2, a2, _ = _fit_score_pair(Xc, ys, Xp, ys, center_domain=False)
                        sb_p2c.append(b1); sa_p2c.append(a1)
                        sb_c2p.append(b2); sa_c2p.append(a2)
                        if si < 5:
                            bp, _, _ = _cv_within(Xp, ys, grp)
                            bc, _, _ = _cv_within(Xc, ys, grp)
                            sb_p_cv.append(bp); sb_c_cv.append(bc)
                    rec["shuf_ctrl"] = {
                        "p2c_bal_acc_mean": round(float(np.mean(sb_p2c)), 5),
                        "p2c_bal_acc_max": round(float(np.max(sb_p2c)), 5),
                        "p2c_auc_mean": round(float(np.mean(sa_p2c)), 5),
                        "p2c_auc_max": round(float(np.max(sa_p2c)), 5),
                        "c2p_bal_acc_mean": round(float(np.mean(sb_c2p)), 5),
                        "c2p_bal_acc_max": round(float(np.max(sb_c2p)), 5),
                        "c2p_auc_mean": round(float(np.mean(sa_c2p)), 5),
                        "c2p_auc_max": round(float(np.max(sa_c2p)), 5),
                        "prose_cv5_bal_acc_mean": round(float(np.mean(sb_p_cv)), 5),
                        "code_cv5_bal_acc_mean": round(float(np.mean(sb_c_cv)), 5),
                    }
                r_out[tnm] = rec
            l_out[role] = r_out
        out["by_layer"][f"L{li}"] = l_out
    return out


def mode_run(args: argparse.Namespace) -> None:
    t0 = time.time()
    import torch
    import torch.nn as nn
    from transformers import AutoTokenizer
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
    import transformers.models.qwen3.modeling_qwen3 as q3_mod
    from transformers.models.qwen3.modeling_qwen3 import repeat_kv

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    script_sha = sha256_file(Path(__file__).resolve())
    hf_hub = Path(args.hf_hub)
    snap = hf_hub / "models--Qwen--Qwen3-0.6B-Base" / "snapshots" / REV_Q06
    assert snap.exists(), f"Missing snapshot: {snap}"
    tok = AutoTokenizer.from_pretrained(str(snap), local_files_only=True)
    d10_tids = [int(tok.encode(str(d), add_special_tokens=False)[0]) for d in range(10)]
    d10_set = set(d10_tids)

    # Verify exact match to bf0ef2fa fixed head lists
    wci_ref = json.loads(WCI_JSON.read_text())
    assert wci_ref["results"]["answer_pos"]["prose_into_code"]["groups"]["top_4"]["heads"] == [fmt_h(*h) for h in RELAY_4]
    assert wci_ref["results"]["answer_pos"]["prose_into_code"]["groups"]["top_8"]["heads"] == [fmt_h(*h) for h in TOP_8]
    assert wci_ref["random_head_sets_L13_L18"]["rand_4"] == [[fmt_h(*h) for h in s] for s in RAND_4_SETS]

    # Build FRESH 160 matched twins & assert 0 overlap with Item 2A (SEED_2A=20261321)
    old_pairs = kq_mod.generate_pairs(SEED_2A, N_PAIRS)
    old_prose = {kq_mod.render_prose(x["q"], x["n1"], x["n2"], x["vf"], x["vd1"], x["vd2"], x["vn"], x["vr"]) for x in old_pairs}
    old_code = {kq_mod.render_code(x["q"], x["n1"], x["n2"], x["vf"], x["vd1"], x["vd2"], x["vn"], x["vr"]) for x in old_pairs}

    pairs = kq_mod.generate_pairs(SEED_FRESH, N_PAIRS)
    pr_ids, cd_ids = [], []
    vn_arr = np.array([int(x["vn"]) for x in pairs], dtype=np.int64)
    vf_arr = np.array([int(x["vf"]) for x in pairs], dtype=np.int64)
    ph = hashlib.sha256()
    new_prose_s, new_code_s = set(), set()
    for x in pairs:
        pp = kq_mod.render_prose(x["q"], x["n1"], x["n2"], x["vf"], x["vd1"], x["vd2"], x["vn"], x["vr"])
        pc = kq_mod.render_code(x["q"], x["n1"], x["n2"], x["vf"], x["vd1"], x["vd2"], x["vn"], x["vr"])
        new_prose_s.add(pp); new_code_s.add(pc)
        ph.update((pp + "\0" + pc + "\n").encode("utf-8"))
        ip = tok.encode(pp, add_special_tokens=True)
        ic = tok.encode(pc, add_special_tokens=True)
        assert len(ip) == 41 and len(ic) == 32, (len(ip), len(ic))
        assert ip[35:41] == ic[26:32]
        assert ip[kq_mod.PROSE_ROLES["value"][3]] == d10_tids[x["vn"]]
        assert ic[kq_mod.CODE_ROLES["value"][3]] == d10_tids[x["vn"]]
        assert ip[kq_mod.PROSE_ROLES["value"][0]] == d10_tids[x["vf"]]
        assert ic[kq_mod.CODE_ROLES["value"][0]] == d10_tids[x["vf"]]
        pr_ids.append(ip); cd_ids.append(ic)
    assert len(new_prose_s) == N_PAIRS and len(new_code_s) == N_PAIRS
    assert new_prose_s.isdisjoint(old_prose) and new_code_s.isdisjoint(old_code)
    prompts_sha = ph.hexdigest()
    print(f"[FRESH DATA OK] n={N_PAIRS} seed={SEED_FRESH} sha={prompts_sha[:16]}... overlap_with_2A=0", flush=True)

    # Load Qwen3-0.6B-Base ONCE
    model, lm, layers, norm, lm_head, _ = gc_mod.load_base_model(snap, "qwen3")
    del norm
    model.eval()
    model.config._attn_implementation = "eager"
    lm.config._attn_implementation = "eager"
    dev = lm_head.weight.device
    W_lm = lm_head.weight.detach()
    W_lm_f = W_lm.float()
    d10_t = torch.tensor(d10_tids, dtype=torch.long, device=dev)
    W_d10_f = W_lm_f.index_select(0, d10_t)
    hd = int(layers[18].self_attn.head_dim)
    assert hd == 128
    for li in range(19):
        assert layers[li].self_attn.o_proj.bias is None

    t_pr = torch.tensor(pr_ids, dtype=torch.long, device=dev)
    t_cd = torch.tensor(cd_ids, dtype=torch.long, device=dev)

    POS_NEW_PR = kq_mod.PROSE_ROLES["value"][3]  # 24
    POS_FST_PR = kq_mod.PROSE_ROLES["value"][0]  # 4
    POS_NEW_CD = kq_mod.CODE_ROLES["value"][3]   # 18
    POS_FST_CD = kq_mod.CODE_ROLES["value"][0]   # 3

    # Startup exact bf16 parity check
    with torch.inference_mode():
        rl = model(input_ids=t_cd[:4], use_cache=False).logits[:, -1, :]
        hl = lm(input_ids=t_cd[:4], use_cache=False).last_hidden_state[:, -1, :]
        bf16_max = float((rl - hl @ W_lm.T).abs().max().item())
        assert bf16_max < 1e-3, bf16_max
    print(f"[STARTUP PARITY OK] bf16_max={bf16_max:.6f}", flush=True)

    # Collect all heads whose unpatched attention maps we want at answer_pos
    inspect_heads = sorted(set(RELAY_4) | {EXTRA_HEAD_L18H2} | {h for s in RAND_4_SETS for h in s})
    inspect_by_l: dict[int, list[int]] = {}
    for li, hi in inspect_heads:
        inspect_by_l.setdefault(li, []).append(hi)

    # Capture unpatched donor z[L9..L18] at answer_pos, L18 output at answer_pos,
    # attention rows at answer_pos for inspect_heads, AND residual states at L8, L12, L16 for Part (d)!
    def capture_full_unpatched(inp_t: Any, seq_len: int) -> dict[str, Any]:
        z_ans = {li: torch.empty((N_PAIRS, 16, hd), dtype=torch.bfloat16, device=dev) for li in range(9, 19)}
        h18_ans = torch.empty((N_PAIRS, 1024), dtype=torch.bfloat16, device=dev)
        att_rows = {h: np.empty((N_PAIRS, seq_len), dtype=np.float32) for h in inspect_heads}
        h_probe = {li: np.empty((N_PAIRS, seq_len, 1024), dtype=np.float32) for li in PROBE_LAYERS}
        b_sl = [0, 0]
        hks = []

        for li in range(9, 19):
            def _mk_z(lidx: int):
                def _pre(_m: Any, args: tuple[Any, ...]) -> None:
                    z = args[0]
                    z_ans[lidx][b_sl[0]:b_sl[1]] = z[:, -1, :].view(z.shape[0], 16, hd).detach()
                return _pre
            hks.append(layers[li].self_attn.o_proj.register_forward_pre_hook(_mk_z(li)))

        def _cap_h18(_m: Any, _a: Any, out: Any) -> None:
            hs = out[0] if isinstance(out, tuple) else out
            h18_ans[b_sl[0]:b_sl[1]] = hs[:, -1, :].detach()
        hks.append(layers[18].register_forward_hook(_cap_h18))

        for li in PROBE_LAYERS:
            def _mk_hp(lidx: int):
                def _hk(_m: Any, _a: Any, out: Any) -> None:
                    hs = out[0] if isinstance(out, tuple) else out
                    h_probe[lidx][b_sl[0]:b_sl[1]] = hs.float().cpu().numpy()
                return _hk
            hks.append(layers[li].register_forward_hook(_mk_hp(li)))

        for li, hlist in inspect_by_l.items():
            ht = tuple(hlist)
            def _mk_att(lidx: int, h_tup: tuple[int, ...]):
                def _hk(_m: Any, _a: Any, ret: Any) -> None:
                    aw = ret[1][:, :, -1, :].float().cpu().numpy()  # [B, 16, L]
                    for hh in h_tup:
                        att_rows[(lidx, hh)][b_sl[0]:b_sl[1]] = aw[:, hh, :]
                return _hk
            hks.append(layers[li].self_attn.register_forward_hook(_mk_att(li, ht)))

        try:
            with torch.inference_mode():
                for b0 in range(0, N_PAIRS, BATCH_SIZE):
                    b1 = min(b0 + BATCH_SIZE, N_PAIRS)
                    b_sl[0], b_sl[1] = b0, b1
                    _ = lm(input_ids=inp_t[b0:b1], use_cache=False, output_attentions=True)
        finally:
            for hk in hks:
                hk.remove()
        return {"z_ans": z_ans, "h18_ans": h18_ans, "att_rows": att_rows, "h_probe": h_probe}

    print("[CAPTURE] Running unpatched prose & code passes (z, att_rows, L8/L12/L16 probes)...", flush=True)
    cap_pr = capture_full_unpatched(t_pr, 41)
    cap_cd = capture_full_unpatched(t_cd, 32)

    def score_preds(
        preds: np.ndarray,
        margins: np.ndarray,
        h5_new: np.ndarray,
        h5_fst: np.ndarray,
        base_ref: dict[str, float] | None = None,
    ) -> dict[str, float]:
        vn_tids = np.array([d10_tids[v] for v in vn_arr], dtype=np.int64)
        vf_tids = np.array([d10_tids[v] for v in vf_arr], dtype=np.int64)
        is_n = (preds == vn_tids)
        is_f = (preds == vf_tids)
        is_dig = np.array([int(p) in d10_set for p in preds], dtype=bool)
        sn = float(is_n.mean())
        sf = float(is_f.mean())
        nd = float((~is_dig).mean())
        so = float((is_dig & (~is_n) & (~is_f)).mean())
        mg = float(margins.mean())
        an_m = float(h5_new.mean())
        af_m = float(h5_fst.mean())
        rec = {
            "said_newest": round(sn, 5),
            "said_first": round(sf, 5),
            "said_other": round(so, 5),
            "non_digit": round(nd, 5),
            "margin_new_minus_first": round(mg, 5),
            "L19H5_att_newest": round(an_m, 5),
            "L19H5_att_first": round(af_m, 5),
            "L19H5_att_other": round(max(0.0, 1.0 - an_m - af_m), 5),
        }
        if base_ref is not None:
            rec["d_said_newest"] = round(sn - base_ref["said_newest"], 5)
            rec["d_said_first"] = round(sf - base_ref["said_first"], 5)
            rec["d_margin"] = round(mg - base_ref["margin_new_minus_first"], 5)
            rec["d_L19H5_att_newest"] = round(an_m - base_ref["L19H5_att_newest"], 5)
            rec["d_L19H5_att_first"] = round(af_m - base_ref["L19H5_att_first"], 5)
        return rec

    def eval_z_patch(
        rec_t: Any, pos_new: int, pos_fst: int,
        donor_z: dict[int, Any] | None = None,
        heads: list[tuple[int, int]] | tuple[tuple[int, int], ...] | None = None,
        donor_h18: Any | None = None,
        base_ref: dict[str, float] | None = None,
    ) -> dict[str, float]:
        preds = np.empty((N_PAIRS,), dtype=np.int64)
        margins = np.empty((N_PAIRS,), dtype=np.float64)
        h5_new = np.empty((N_PAIRS,), dtype=np.float64)
        h5_fst = np.empty((N_PAIRS,), dtype=np.float64)
        b_sl = [0, 0]
        hks = []
        if donor_z is not None and heads:
            hbl: dict[int, list[int]] = {}
            for li, hi in heads:
                hbl.setdefault(li, []).append(hi)
            for li, hlist in hbl.items():
                ht = tuple(hlist)
                def _mk_p(lidx: int, h_tup: tuple[int, ...]):
                    def _pre(_m: Any, args: tuple[Any, ...]) -> tuple[Any, ...]:
                        z = args[0].clone()
                        dz = donor_z[lidx][b_sl[0]:b_sl[1]]
                        for hh in h_tup:
                            z[:, -1, hh * hd : (hh + 1) * hd] = dz[:, hh, :]
                        return (z,) + args[1:]
                    return _pre
                hks.append(layers[li].self_attn.o_proj.register_forward_pre_hook(_mk_p(li, ht)))
        if donor_h18 is not None:
            def _sw(_m: Any, _a: Any, out: Any) -> Any:
                if isinstance(out, tuple):
                    hs = out[0].clone()
                    hs[:, -1, :] = donor_h18[b_sl[0]:b_sl[1]]
                    return (hs,) + out[1:]
                hs = out.clone()
                hs[:, -1, :] = donor_h18[b_sl[0]:b_sl[1]]
                return hs
            hks.append(layers[18].register_forward_hook(_sw))

        def _l19(_m: Any, _a: Any, ret: Any) -> None:
            a5 = ret[1][:, 5, -1, :].float()
            h5_new[b_sl[0]:b_sl[1]] = a5[:, pos_new].cpu().numpy()
            h5_fst[b_sl[0]:b_sl[1]] = a5[:, pos_fst].cpu().numpy()
        hks.append(layers[19].self_attn.register_forward_hook(_l19))

        try:
            with torch.inference_mode():
                for b0 in range(0, N_PAIRS, BATCH_SIZE):
                    b1 = min(b0 + BATCH_SIZE, N_PAIRS)
                    b_sl[0], b_sl[1] = b0, b1
                    hout = lm(input_ids=rec_t[b0:b1], use_cache=False, output_attentions=True).last_hidden_state
                    hr = hout[:, -1, :].float()
                    preds[b0:b1] = (hr @ W_lm_f.T).argmax(dim=-1).cpu().numpy()
                    lg10 = (hr @ W_d10_f.T).cpu().numpy()
                    ar = np.arange(b1 - b0)
                    margins[b0:b1] = lg10[ar, vn_arr[b0:b1]] - lg10[ar, vf_arr[b0:b1]]
        finally:
            for hk in hks:
                hk.remove()
        return score_preds(preds, margins, h5_new, h5_fst, base_ref)

    # =========================================================================
    # (a) HELD-OUT CHECK ON FRESH 160 TWINS (ZERO RE-RANKING)
    # =========================================================================
    print("\n=== [PART (a)] HELD-OUT CHECK ON FRESH 160 TWINS ===", flush=True)
    base_cd = eval_z_patch(t_cd, POS_NEW_CD, POS_FST_CD)
    base_pr = eval_z_patch(t_pr, POS_NEW_PR, POS_FST_PR)
    l18_p2c = eval_z_patch(t_cd, POS_NEW_CD, POS_FST_CD, donor_h18=cap_pr["h18_ans"], base_ref=base_cd)
    l18_c2p = eval_z_patch(t_pr, POS_NEW_PR, POS_FST_PR, donor_h18=cap_cd["h18_ans"], base_ref=base_pr)

    all_l9_18 = [(li, hi) for li in range(9, 19) for hi in range(16)]
    all_l17_18 = [(li, hi) for li in (17, 18) for hi in range(16)]

    a_p2c = {
        "band_L9_L18": eval_z_patch(t_cd, POS_NEW_CD, POS_FST_CD, cap_pr["z_ans"], all_l9_18, base_ref=base_cd),
        "band_L17_L18": eval_z_patch(t_cd, POS_NEW_CD, POS_FST_CD, cap_pr["z_ans"], all_l17_18, base_ref=base_cd),
        "top_4_relay": {"heads": [fmt_h(*h) for h in RELAY_4], **eval_z_patch(t_cd, POS_NEW_CD, POS_FST_CD, cap_pr["z_ans"], RELAY_4, base_ref=base_cd)},
        "top_8": {"heads": [fmt_h(*h) for h in TOP_8], **eval_z_patch(t_cd, POS_NEW_CD, POS_FST_CD, cap_pr["z_ans"], TOP_8, base_ref=base_cd)},
        "L18H2_solo": eval_z_patch(t_cd, POS_NEW_CD, POS_FST_CD, cap_pr["z_ans"], [EXTRA_HEAD_L18H2], base_ref=base_cd),
        "solo_relay_heads": {
            fmt_h(*h): eval_z_patch(t_cd, POS_NEW_CD, POS_FST_CD, cap_pr["z_ans"], [h], base_ref=base_cd)
            for h in RELAY_4
        },
        "rand_4_sets": [
            {"set_idx": si, "heads": [fmt_h(*h) for h in s], **eval_z_patch(t_cd, POS_NEW_CD, POS_FST_CD, cap_pr["z_ans"], s, base_ref=base_cd)}
            for si, s in enumerate(RAND_4_SETS)
        ],
    }
    r4_vals = [r["d_said_newest"] for r in a_p2c["rand_4_sets"]]
    a_p2c["rand_4_summary"] = {
        "mean_d_said_newest": round(float(np.mean(r4_vals)), 5),
        "min_d_said_newest": round(float(np.min(r4_vals)), 5),
        "max_d_said_newest": round(float(np.max(r4_vals)), 5),
    }

    a_c2p = {
        "band_L9_L18": eval_z_patch(t_pr, POS_NEW_PR, POS_FST_PR, cap_cd["z_ans"], all_l9_18, base_ref=base_pr),
        "top_4_c2p": {"heads": [fmt_h(*h) for h in TOP_4_C2P], **eval_z_patch(t_pr, POS_NEW_PR, POS_FST_PR, cap_cd["z_ans"], TOP_4_C2P, base_ref=base_pr)},
        "top_8_c2p": {"heads": [fmt_h(*h) for h in TOP_8_C2P], **eval_z_patch(t_pr, POS_NEW_PR, POS_FST_PR, cap_cd["z_ans"], TOP_8_C2P, base_ref=base_pr)},
        "relay_4_in_c2p": {"heads": [fmt_h(*h) for h in RELAY_4], **eval_z_patch(t_pr, POS_NEW_PR, POS_FST_PR, cap_cd["z_ans"], RELAY_4, base_ref=base_pr)},
        "rand_4_sets": [
            {"set_idx": si, "heads": [fmt_h(*h) for h in s], **eval_z_patch(t_pr, POS_NEW_PR, POS_FST_PR, cap_cd["z_ans"], s, base_ref=base_pr)}
            for si, s in enumerate(RAND_4_SETS)
        ],
    }

    T_fresh = float(a_p2c["top_4_relay"]["d_said_newest"])
    b_l918 = float(a_p2c["band_L9_L18"]["d_said_newest"])
    print(
        f"  [BASE] code sn={base_cd['said_newest']:.4f} mg={base_cd['margin_new_minus_first']:+.3f} | "
        f"prose sn={base_pr['said_newest']:.4f} mg={base_pr['margin_new_minus_first']:+.3f}",
        flush=True,
    )
    print(
        f"  [HELD-OUT p->c] L18_res={l18_p2c['d_said_newest']:+.4f} L9-18={b_l918:+.4f} "
        f"top4(T)={T_fresh:+.4f} ({T_fresh/b_l918*100:.1f}% of band) "
        f"top8={a_p2c['top_8']['d_said_newest']:+.4f} "
        f"rand4={a_p2c['rand_4_summary']['mean_d_said_newest']:+.4f} "
        f"[max {a_p2c['rand_4_summary']['max_d_said_newest']:+.4f}]",
        flush=True,
    )

    # =========================================================================
    # (b) WHERE THEY LOOK AT ANSWER_POS (EXACT PARTITIONS SUMMING TO 1.0)
    # =========================================================================
    print("\n=== [PART (b)] ATTENTION BREAKDOWN AT ANSWER_POS ===", flush=True)

    def summarize_head_attn(aw_p: np.ndarray, aw_c: np.ndarray) -> dict[str, Any]:
        # aw_p: [160, 41], aw_c: [160, 32]
        def _one(aw: np.ndarray, stmts: dict[int, list[int]], q_pos: list[int], roles: dict[str, list[int]], is_prose: bool) -> dict[str, Any]:
            assert np.allclose(aw.sum(axis=1), 1.0, atol=2e-2), float(np.abs(aw.sum(axis=1) - 1.0).max())
            s_vals = {k: float(aw[:, idxs].sum(axis=1).mean()) for k, idxs in stmts.items()}
            q_val = float(aw[:, q_pos].sum(axis=1).mean())
            tok0 = float(aw[:, 0].mean())
            # Role shares inside stmt_3 (newest of q) and stmt_0 (older of q)
            s3_roles = {rk: round(float(aw[:, roles[rk][3]].mean()), 5) for rk in ("name", "link", "pre_val_space", "value", "line_end")}
            s0_roles = {rk: round(float(aw[:, roles[rk][0]].mean()), 5) for rk in ("name", "link", "pre_val_space", "value", "line_end")}
            if is_prose:
                s3_roles["kw_Later"] = round(float(aw[:, 18].mean()), 5)
                s3_roles["kw_is"] = round(float(aw[:, 20].mean()), 5)
                s3_roles["kw_updated"] = round(float(aw[:, 21].mean()), 5)
                s0_roles["kw_Initially"] = round(float(aw[:, 0].mean()), 5)
            return {
                # 4-bucket partition A (chronological older lines stmt_0+1+2 vs distractor update stmt_4)
                "newest_value_line_stmt3": round(s_vals[3], 5),
                "older_value_lines_stmt012": round(s_vals[0] + s_vals[1] + s_vals[2], 5),
                "question_line": round(q_val, 5),
                "everything_else_stmt4": round(s_vals[4], 5),
                # 4-bucket partition B (queried entity older stmt_0 vs all 3 distractor lines stmt_1+2+4)
                "older_q_line_stmt0": round(s_vals[0], 5),
                "distractor_lines_stmt124": round(s_vals[1] + s_vals[2] + s_vals[4], 5),
                # Individual statements + tok_0 sink share
                "by_stmt": {f"stmt_{k}": round(s_vals[k], 5) for k in range(5)},
                "bf16_row_sum_max_err": round(float(np.abs(aw.sum(axis=1) - 1.0).max()), 6),
                "tok_0_share": round(tok0, 5),
                "stmt0_excl_tok0": round(s_vals[0] - tok0, 5),
                "stmt3_roles": s3_roles,
                "stmt0_roles": s0_roles,
            }
        rp = _one(aw_p, PROSE_STMTS, PROSE_Q, kq_mod.PROSE_ROLES, True)
        rc = _one(aw_c, CODE_STMTS, CODE_Q, kq_mod.CODE_ROLES, False)
        s3_p_vec = aw_p[:, PROSE_STMTS[3]].sum(axis=1)
        s3_c_vec = aw_c[:, CODE_STMTS[3]].sum(axis=1)
        gap_vec = s3_p_vec - s3_c_vec
        return {
            "prose": rp,
            "code": rc,
            "gap_stmt3_prose_minus_code": round(float(gap_vec.mean()), 5),
            "gap_stmt3_std": round(float(gap_vec.std()), 5),
            "frac_items_prose_gt_code_stmt3": round(float((gap_vec > 0).mean()), 5),
            "gap_stmt3_value_tok_prose_minus_code": round(rp["stmt3_roles"]["value"] - rc["stmt3_roles"]["value"], 5),
            "gap_stmt0_prose_minus_code": round(rp["older_q_line_stmt0"] - rc["older_q_line_stmt0"], 5),
            "gap_stmt012_prose_minus_code": round(rp["older_value_lines_stmt012"] - rc["older_value_lines_stmt012"], 5),
            "gap_question_prose_minus_code": round(rp["question_line"] - rc["question_line"], 5),
        }

    b_relay = {fmt_h(*h): summarize_head_attn(cap_pr["att_rows"][h], cap_cd["att_rows"][h]) for h in RELAY_4}
    b_l18h2 = summarize_head_attn(cap_pr["att_rows"][EXTRA_HEAD_L18H2], cap_cd["att_rows"][EXTRA_HEAD_L18H2])
    b_rand_sets = []
    for si, shs in enumerate(RAND_4_SETS):
        per_h = {fmt_h(*h): summarize_head_attn(cap_pr["att_rows"][h], cap_cd["att_rows"][h]) for h in shs}
        mean_rec = {}
        for side in ("prose", "code"):
            mean_rec[side] = {
                k: round(float(np.mean([per_h[fmt_h(*h)][side][k] for h in shs])), 5)
                for k in ("newest_value_line_stmt3", "older_value_lines_stmt012", "older_q_line_stmt0", "distractor_lines_stmt124", "question_line", "everything_else_stmt4", "tok_0_share")
            }
        mean_rec["gap_stmt3_prose_minus_code"] = round(float(np.mean([per_h[fmt_h(*h)]["gap_stmt3_prose_minus_code"] for h in shs])), 5)
        b_rand_sets.append({"set_idx": si, "heads": [fmt_h(*h) for h in shs], "mean_of_4": mean_rec, "per_head": per_h})

    for hn, rv in b_relay.items():
        print(
            f"  [{hn:6s}] prose s3={rv['prose']['newest_value_line_stmt3']:.3f} s0={rv['prose']['older_q_line_stmt0']:.3f} "
            f"s012={rv['prose']['older_value_lines_stmt012']:.3f} Q={rv['prose']['question_line']:.3f} s4={rv['prose']['everything_else_stmt4']:.3f} | "
            f"code s3={rv['code']['newest_value_line_stmt3']:.3f} s0={rv['code']['older_q_line_stmt0']:.3f} "
            f"s012={rv['code']['older_value_lines_stmt012']:.3f} Q={rv['code']['question_line']:.3f} s4={rv['code']['everything_else_stmt4']:.3f} | "
            f"gap_s3={rv['gap_stmt3_prose_minus_code']:+.3f} (val_gap={rv['gap_stmt3_value_tok_prose_minus_code']:+.3f})",
            flush=True,
        )
    print(
        f"  [L18H2 ] prose s3={b_l18h2['prose']['newest_value_line_stmt3']:.3f} code s3={b_l18h2['code']['newest_value_line_stmt3']:.3f} "
        f"gap_s3={b_l18h2['gap_stmt3_prose_minus_code']:+.3f}",
        flush=True,
    )

    # =========================================================================
    # (c) RE-AIM BY HAND ON CODE TWIN (EXACT EAGER ATTENTION PROBABILITY SURGERY)
    # =========================================================================
    print("\n=== [PART (c)] HAND RE-AIM ON CODE TWIN ===", flush=True)
    reaim_state: dict[str, Any] = {
        "active": False,
        "by_layer": {},
        "b0": 0,
        "b1": 0,
        "targets_s3": {},       # (li, hi) -> np.ndarray [160]
        "target_shapes": None,  # optional (li, hi) -> np.ndarray [160, 5]
        "drain_tiers": [],
        "return_idxs": CODE_STMTS[0],
        "increase_only": False,
        "stats": None,
        "identity_check": False,
    }

    def _wtr_reaim_attn_forward(
        module: nn.Module,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        attention_mask: torch.Tensor | None,
        scaling: float,
        dropout: float = 0.0,
        **kwargs: Any,
    ):
        key_states = repeat_kv(key, module.num_key_value_groups)
        value_states = repeat_kv(value, module.num_key_value_groups)
        attn_weights = torch.matmul(query, key_states.transpose(2, 3)) * scaling
        if attention_mask is not None:
            attn_weights = attn_weights + attention_mask
        aw_f32 = nn.functional.softmax(attn_weights, dim=-1, dtype=torch.float32)

        li = int(module.layer_idx)
        if reaim_state["active"] and (li in reaim_state["by_layer"]) and (not reaim_state["identity_check"]):
            b0, b1 = reaim_state["b0"], reaim_state["b1"]
            aw_f32 = aw_f32.clone()
            for hi in reaim_state["by_layer"][li]:
                rows_np = aw_f32[:, hi, -1, :].detach().cpu().numpy()  # [B, 32]
                tgts = reaim_state["targets_s3"][(li, hi)][b0:b1]
                shps = (
                    reaim_state["target_shapes"][(li, hi)][b0:b1]
                    if reaim_state["target_shapes"] is not None
                    else None
                )
                new_rows = np.empty_like(rows_np, dtype=np.float32)
                st_h = reaim_state["stats"].setdefault(
                    fmt_h(li, hi),
                    {"n_inc": 0, "n_dec": 0, "tier_counts": [0, 0, 0, 0], "n_fb_unif": 0, "max_s3_err": 0.0, "sum_abs_delta": 0.0, "sum_delta": 0.0},
                )
                for bi in range(b1 - b0):
                    nr, mm = reaim_row_np(
                        rows_np[bi],
                        float(tgts[bi]),
                        CODE_STMTS[3],
                        reaim_state["drain_tiers"],
                        reaim_state["return_idxs"],
                        increase_only=reaim_state["increase_only"],
                        target_new_shape=(shps[bi] if shps is not None else None),
                    )
                    new_rows[bi] = nr.astype(np.float32)
                    if mm["increased"]:
                        st_h["n_inc"] += 1
                        if 0 <= mm["tier_used"] < 4:
                            st_h["tier_counts"][mm["tier_used"]] += 1
                    elif mm["decreased"]:
                        st_h["n_dec"] += 1
                    if mm["used_fallback_uniform_new"]:
                        st_h["n_fb_unif"] += 1
                    st_h["sum_abs_delta"] += abs(mm["delta"])
                    st_h["sum_delta"] += mm["delta"]
                    if not (reaim_state["increase_only"] and mm["delta"] < 0):
                        err = abs(float(nr[CODE_STMTS[3]].sum()) - float(tgts[bi]))
                        if err > st_h["max_s3_err"]:
                            st_h["max_s3_err"] = err
                aw_f32[:, hi, -1, :] = torch.from_numpy(new_rows).to(device=aw_f32.device, dtype=torch.float32)

        attn_weights = aw_f32.to(query.dtype)
        attn_weights = nn.functional.dropout(attn_weights, p=dropout, training=module.training)
        attn_output = torch.matmul(attn_weights, value_states)
        attn_output = attn_output.transpose(1, 2).contiguous()
        return attn_output, attn_weights

    # Precompute item-matched target stmt_3 shares & aligned 5-role prose shapes
    targets_s3 = {h: cap_pr["att_rows"][h][:, PROSE_STMTS[3]].sum(axis=1).astype(np.float64) for h in inspect_heads}
    p_s3_role_idxs = [kq_mod.PROSE_ROLES[rk][3] for rk in ("name", "link", "pre_val_space", "value", "line_end")]
    shapes_s3_role = {h: cap_pr["att_rows"][h][:, p_s3_role_idxs].astype(np.float64) for h in inspect_heads}

    def run_reaim_code(
        heads: tuple[tuple[int, int], ...] | list[tuple[int, int]],
        drain_tiers: list[list[int]],
        increase_only: bool = False,
        use_role_shape: bool = False,
        identity_check: bool = False,
    ) -> dict[str, Any]:
        hbl: dict[int, list[int]] = {}
        for li, hi in heads:
            hbl.setdefault(li, []).append(hi)
        reaim_state["active"] = True
        reaim_state["by_layer"] = hbl
        reaim_state["targets_s3"] = targets_s3
        reaim_state["target_shapes"] = shapes_s3_role if use_role_shape else None
        reaim_state["drain_tiers"] = drain_tiers
        reaim_state["return_idxs"] = CODE_STMTS[0]
        reaim_state["increase_only"] = increase_only
        reaim_state["stats"] = {}
        reaim_state["identity_check"] = identity_check

        preds = np.empty((N_PAIRS,), dtype=np.int64)
        margins = np.empty((N_PAIRS,), dtype=np.float64)
        h5_new = np.empty((N_PAIRS,), dtype=np.float64)
        h5_fst = np.empty((N_PAIRS,), dtype=np.float64)

        def _l19(_m: Any, _a: Any, ret: Any) -> None:
            b0, b1 = reaim_state["b0"], reaim_state["b1"]
            a5 = ret[1][:, 5, -1, :].float()
            h5_new[b0:b1] = a5[:, POS_NEW_CD].cpu().numpy()
            h5_fst[b0:b1] = a5[:, POS_FST_CD].cpu().numpy()

        orig_q3_eager = q3_mod.eager_attention_forward
        had_reg_eager = "eager" in ALL_ATTENTION_FUNCTIONS
        orig_reg_eager = ALL_ATTENTION_FUNCTIONS.get("eager")
        q3_mod.eager_attention_forward = _wtr_reaim_attn_forward
        ALL_ATTENTION_FUNCTIONS["eager"] = _wtr_reaim_attn_forward
        model.config._attn_implementation = "eager"
        lm.config._attn_implementation = "eager"
        hk = layers[19].self_attn.register_forward_hook(_l19)
        try:
            with torch.inference_mode():
                for b0 in range(0, N_PAIRS, BATCH_SIZE):
                    b1 = min(b0 + BATCH_SIZE, N_PAIRS)
                    reaim_state["b0"], reaim_state["b1"] = b0, b1
                    hout = lm(input_ids=t_cd[b0:b1], use_cache=False, output_attentions=True).last_hidden_state
                    hr = hout[:, -1, :].float()
                    preds[b0:b1] = (hr @ W_lm_f.T).argmax(dim=-1).cpu().numpy()
                    lg10 = (hr @ W_d10_f.T).cpu().numpy()
                    ar = np.arange(b1 - b0)
                    margins[b0:b1] = lg10[ar, vn_arr[b0:b1]] - lg10[ar, vf_arr[b0:b1]]
        finally:
            hk.remove()
            reaim_state["active"] = False
            q3_mod.eager_attention_forward = orig_q3_eager
            if had_reg_eager:
                ALL_ATTENTION_FUNCTIONS["eager"] = orig_reg_eager
            else:
                ALL_ATTENTION_FUNCTIONS.pop("eager", None)

        sc = score_preds(preds, margins, h5_new, h5_fst, base_cd)
        sc["frac_of_T"] = round(sc["d_said_newest"] / T_fresh, 5) if T_fresh > 1e-9 else None
        st_clean = {}
        for hk_n, sv in reaim_state["stats"].items():
            st_clean[hk_n] = {
                "n_inc": sv["n_inc"],
                "n_dec": sv["n_dec"],
                "tier_counts": sv["tier_counts"],
                "n_fallback_uniform_new": sv["n_fb_unif"],
                "mean_delta": round(sv["sum_delta"] / N_PAIRS, 5),
                "mean_abs_delta": round(sv["sum_abs_delta"] / N_PAIRS, 5),
                "max_stmt3_share_err": round(sv["max_s3_err"], 8),
            }
        return {"heads": [fmt_h(*h) for h in heads], **sc, "reaim_surgery_stats": st_clean}

    tiers_primary = [CODE_STMTS[0], CODE_STMTS[1] + CODE_STMTS[2], CODE_STMTS[4], CODE_Q]
    tiers_012_joint = [CODE_STMTS[0] + CODE_STMTS[1] + CODE_STMTS[2], CODE_STMTS[4], CODE_Q]
    tiers_skip_tok0 = [CODE_STMTS[0][1:] + CODE_STMTS[1] + CODE_STMTS[2], [0], CODE_STMTS[4], CODE_Q]

    # Assert exact 0.0 ULP self-identity of custom attention interface
    id_chk = run_reaim_code(RELAY_4, tiers_primary, identity_check=True)
    assert id_chk["d_said_newest"] == 0.0 and abs(id_chk["d_margin"]) < 1e-6, id_chk
    print(f"  [REAIM INTERFACE PARITY OK] id_dsn={id_chk['d_said_newest']} id_dmg={id_chk['d_margin']}", flush=True)

    c_primary = run_reaim_code(RELAY_4, tiers_primary, increase_only=False, use_role_shape=False)
    c_rand4 = [
        {"set_idx": si, **run_reaim_code(s, tiers_primary, increase_only=False, use_role_shape=False)}
        for si, s in enumerate(RAND_4_SETS)
    ]
    c_rand4_d = [r["d_said_newest"] for r in c_rand4]
    c_solo = {fmt_h(*h): run_reaim_code([h], tiers_primary) for h in RELAY_4}
    c_companions = {
        "increase_only": run_reaim_code(RELAY_4, tiers_primary, increase_only=True, use_role_shape=False),
        "drain_stmt012_joint": run_reaim_code(RELAY_4, tiers_012_joint, increase_only=False, use_role_shape=False),
        "drain_skip_tok0_first": run_reaim_code(RELAY_4, tiers_skip_tok0, increase_only=False, use_role_shape=False),
        "role_matched_shape_inside_stmt3": run_reaim_code(RELAY_4, tiers_primary, increase_only=False, use_role_shape=True),
    }

    print(
        f"  [REAIM PRIMARY] d_sn={c_primary['d_said_newest']:+.4f} (sn={c_primary['said_newest']:.4f}, "
        f"so={c_primary['said_other']:.4f}, frac_T={c_primary['frac_of_T']}, "
        f"dmg={c_primary['d_margin']:+.3f}, H5={c_primary['L19H5_att_newest']:.3f}/{c_primary['L19H5_att_first']:.3f}) | "
        f"rand4 mean={np.mean(c_rand4_d):+.4f} [max {np.max(c_rand4_d):+.4f}]",
        flush=True,
    )
    for cnm, cv in c_companions.items():
        print(f"    companion[{cnm:31s}]: d_sn={cv['d_said_newest']:+.4f} (frac_T={cv['frac_of_T']}) dmg={cv['d_margin']:+.3f} so={cv['said_other']:.4f} H5={cv['L19H5_att_newest']:.3f}/{cv['L19H5_att_first']:.3f}", flush=True)

    # Extract probe arrays and STRICTLY UNLOAD GPU BEFORE CPU PROBES (power rule b)!
    h_prose_np = cap_pr["h_probe"]
    h_code_np = cap_cd["h_probe"]
    del cap_pr, cap_cd, model, lm, layers, lm_head, W_lm, W_lm_f, W_d10_f, t_pr, t_cd, d10_t
    gc.collect()
    torch.cuda.empty_cache()
    print("[GPU UNLOADED] Running CPU linear probes (Part d)...", flush=True)

    # =========================================================================
    # (d) LINEAR VALUE-LINE PROBES AT L8, L12, L16 (CPU ONLY)
    # =========================================================================
    td = time.time()
    part_d = run_probe_suite(h_prose_np, h_code_np)
    print(f"[PART (d) PROBES OK] ({time.time() - td:.1f}s)", flush=True)
    for lk in ("L8", "L12", "L16"):
        pv = part_d["by_layer"][lk]["value"]
        for tnm in ("q_new_vs_q_old", "updated_vs_initial", "stmt3_vs_all4", "stmt3_vs_stmt4"):
            r = pv[tnm]
            sh = r.get("shuf_ctrl", {})
            print(
                f"  [{lk} value | {tnm:18s}] p_cv={r['prose_cv_bal_acc']:.3f} c_cv={r['code_cv_bal_acc']:.3f} | "
                f"p->c={r['prose_to_code_bal_acc']:.3f}(auc={r['prose_to_code_auc']:.3f},ctr={r['prose_to_code_centered_bal_acc']:.3f}) | "
                f"c->p={r['code_to_prose_bal_acc']:.3f}(auc={r['code_to_prose_auc']:.3f},ctr={r['code_to_prose_centered_bal_acc']:.3f}) | "
                f"shuf_p2c={sh.get('p2c_bal_acc_mean', 0):.3f}[max {sh.get('p2c_bal_acc_max', 0):.3f}]",
                flush=True,
            )

    gaps_dict = {fmt_h(*h): b_relay[fmt_h(*h)]["gap_stmt3_prose_minus_code"] for h in RELAY_4}
    verdict = decide_relay_reads_verdict(T_fresh, gaps_dict, float(c_primary["d_said_newest"]))
    print(f"\n>>> [ITEM 2 VERDICT]: {verdict['label']} | T={T_fresh:+.4f} reaim={c_primary['d_said_newest']:+.4f} (frac={verdict['reaim_frac_of_T']}) gaps>=0.15: {verdict['n_relay_heads_gap_ge_015']}/4", flush=True)

    report = {
        "status": "OK",
        "experiment": "WHAT_THE_RELAY_READS",
        "authority_ref": "AUTHOR'S NOTE (2026-12-07 ~07:45 PT) Item 2",
        "model": f"Qwen/Qwen3-0.6B-Base@{REV_Q06}",
        "fp32_readout_note": FP32_NOTE,
        "open_book_disclaimer": OPEN_BOOK_NOTE,
        "zero_text_stored": True,
        "script_sha256": script_sha,
        "prompts_sha256_fresh": prompts_sha,
        "seeds": {"SEED_FRESH": SEED_FRESH, "SEED_2A_EXCLUDED": SEED_2A, "SEED_WCI_RAND_REUSED": 20261323, "SEED_PROBE_SHUF": SEED_PROBE_SHUF},
        "overlap_with_2A": 0,
        "n_pairs": N_PAIRS,
        "startup_bf16_parity_max_abs_diff": bf16_max,
        "reaim_interface_self_identity": id_chk,
        "fixed_heads_from_bf0ef2fa": {
            "relay_4": [fmt_h(*h) for h in RELAY_4],
            "top_8": [fmt_h(*h) for h in TOP_8],
            "rand_4_sets": [[fmt_h(*h) for h in s] for s in RAND_4_SETS],
            "extra_L18H2": "L18H2",
        },
        "token_partitions": {
            "prose_stmts": {str(k): v for k, v in PROSE_STMTS.items()},
            "prose_question": PROSE_Q,
            "code_stmts": {str(k): v for k, v in CODE_STMTS.items()},
            "code_question": CODE_Q,
        },
        "baselines_fresh": {"code_R3": base_cd, "prose_R0": base_pr},
        "anchors_L18_ans_res_swap_fresh": {"prose_into_code": l18_p2c, "code_into_prose": l18_c2p},
        "primary_verdict": verdict,
        "part_a_held_out_check": {"prose_into_code": a_p2c, "code_into_prose": a_c2p},
        "part_b_where_they_look": {
            "relay_4": b_relay,
            "L18H2": b_l18h2,
            "rand_4_sets": b_rand_sets,
        },
        "part_c_reaim_by_hand_code": {
            "primary_drain_order": ["stmt_0 (q older)", "stmt_1+stmt_2 (other older)", "stmt_4 (distractor update)", "question_line"],
            "relay_4_primary": c_primary,
            "rand_4_primary_summary": {
                "mean_d_said_newest": round(float(np.mean(c_rand4_d)), 5),
                "min_d_said_newest": round(float(np.min(c_rand4_d)), 5),
                "max_d_said_newest": round(float(np.max(c_rand4_d)), 5),
            },
            "rand_4_primary_sets": c_rand4,
            "relay_4_solo": c_solo,
            "companion_variants_relay_4": c_companions,
        },
        "part_d_value_line_probes": part_d,
        "elapsed_sec": round(time.time() - t0, 2),
    }

    out_p = Path(args.out_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(report, indent=2) + "\n")
    osha = sha256_file(out_p)
    print(f"[WROTE] {out_p.name} bytes={out_p.stat().st_size} sha256={osha} elapsed={report['elapsed_sec']}s", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description="WHAT THE RELAY READS (Qwen3-0.6B-Base)")
    ap.add_argument("--mode", choices=("self-test", "run"), required=True)
    ap.add_argument("--hf-hub", default=str(kq_mod.default_hf_hub()))
    ap.add_argument("--out-json", default=str(OUT_JSON))
    args = ap.parse_args()
    if args.mode == "self-test":
        mode_self_test()
    else:
        mode_run(args)


if __name__ == "__main__":
    main()
