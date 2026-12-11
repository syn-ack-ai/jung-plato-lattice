#!/usr/bin/env python3
"""
COOL / UN-COOL Pre-Registered Causal Head-Sharpness Intervention (Inference Only).
Authority: Author's Reply (2026-12-05 ~21:20 PT), Point 3 (COOL / UN-COOL).

Heads: fixed 22 selector-like heads locked from `a9a921f` (NO re-selection).
Intervention: multiply target heads' pre-softmax attention scores by `b` at EVERY position
(strictly BEFORE adding the causal/padding mask, leaving `-inf` masked positions untouched
and leaving `K`/`V` untouched across GQA 2:1 sibling heads unless explicitly included in GROUP).

Parity checks (run BEFORE any scoring):
  - `b = 1.0` reproduces stock unmodified logits bit-for-bit (`max_abs_diff == 0.0` in eager).
  - `b = 3.0` on `L13H15` leaves GQA partner `L13H14` bit-exact (`0.0`) while cooling `L13H15`.
  - `GROUP` scales both `L13H14` and `L13H15`.
  - Eager explicit pre-softmax score scaling matches SDPA post-RoPE query scaling.
  - Length-bucketed right-padded lookup & batched NLL match strict `bs = 1` unpadded passes.

Disjoint datasets (reusing exact committed generator `15ab89e6...`; 0 overlap across ALL 9 sets):
  - Prior / reserved excluded:
      * 20261205 (N=320, discovery `435f32ebd0daa64d...`)
      * 20261206 (N=1,280, Step A `29c3d6f1da3b3d10...`)
      * 20261207 (N=1,280, Step B `d5f949a669342ca2...`)
      * 20261208 (N=320, reserved IMPRINT FIRST trajectory)
      * 20261209 (N=1,280, reserved IMPRINT FIRST final)
  - COOL / UN-COOL fresh sets:
      * 20261210: Part 1 TUNE (N=400; 4 layouts x 2 cond x 50 items)
      * 20261211: Part 1 CONFIRM (N=1,280; 4 layouts x 2 cond x 160 items; scored ONCE)
      * 20261212: Part 2 TUNE (N=400; 4 layouts x 2 cond x 50 items; per-head entropy matching)
      * 20261213: Part 2 CONFIRM (N=1,280; 4 layouts x 2 cond x 160 items; scored ONCE)

Primary endpoint (both parts): `python_assign` `not_recent` `vocab_top1` accuracy (`n=160` per
CONFIRM set), paired by item, clustered by problem, seeds averaged in Part 2.
Four primary contrasts across Parts 1 & 2 -> Bonferroni **98.75%** two-sided CIs `[0.00625, 0.99375]`:
  (1) Part 1: COOL(b*) minus as_is
  (2) Part 1: COOL(b*) minus CONTROL (mean of 5 layer-matched non-selector draws per item)
  (3) Part 2: COOL-MATCHED(a) minus a
  (4) Part 2: b_prime minus UNCOOL-MATCHED(b_prime)

Inference only. Zero downloads (--local-files-only). Zero Mac files. Zero paper/ edits.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import sys
import time
import types
from collections import Counter
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Callable

import numpy as np

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

import run_exploratory_qwen06b_cold_heads_cuda as base_mod  # noqa: E402

EXPECTED_BASE_SCRIPT_SHA = "15ab89e64e00267b3f4f61238937e14ca951d93379ab235795e64cab6e9844fe"

# All prior/reserved seeds verified disjoint
PRIOR_SPECS: tuple[tuple[str, int, int, str | None], ...] = (
    ("discovery_a9a921f", 20261205, 40, "435f32ebd0daa64d"),
    ("step_a_d1ed16a", 20261206, 160, "29c3d6f1da3b3d10"),
    ("step_b_404a7c8", 20261207, 160, "d5f949a669342ca2"),
    ("reserved_imprint_traj", 20261208, 40, None),
    ("reserved_imprint_final", 20261209, 160, None),
)

SEED_P1_TUNE = 20261210
N_PER_CELL_P1_TUNE = 50  # 4 x 2 x 50 = 400
SEED_P1_CONFIRM = 20261211
N_PER_CELL_P1_CONFIRM = 160  # 4 x 2 x 160 = 1,280
SEED_P2_TUNE = 20261212
N_PER_CELL_P2_TUNE = 50  # 4 x 2 x 50 = 400
SEED_P2_CONFIRM = 20261213
N_PER_CELL_P2_CONFIRM = 160  # 4 x 2 x 160 = 1,280

TUNE_B_CANDIDATES: tuple[float, ...] = (0.5, 0.75, 1.5, 2.0, 3.0, 4.0, 8.0)
TUNE_B_CURVE_ALL: tuple[float, ...] = (0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 4.0, 8.0)
WARM_B = 0.5
N_CONTROL_DRAWS = 5
CONTROL_SEED_BASE = 20261210

BISECT_B_LO = 0.01
BISECT_B_HI = 20.0
BISECT_ITERS = 60

N_BOOT = 10000
BOOT_SEED_P1 = 20261211
BOOT_SEED_P2 = 20261213
SEEDS_3 = (101, 102, 103)

N_LAYERS = 28
N_HEADS = 16
N_KV_HEADS = 8
GQA_GROUP_SIZE = 2  # repeat_kv repeats [0,0,1,1,...,7,7] -> partner of h is h ^ 1

FIXED_22_SELECTOR_HEADS: tuple[tuple[int, int], ...] = (
    (19, 5), (20, 14), (18, 2), (19, 9), (19, 13), (22, 7),
    (19, 4), (21, 10), (16, 11), (16, 7), (22, 8), (17, 2),
    (18, 5), (18, 13), (18, 1), (24, 12), (17, 1), (18, 4),
    (15, 6), (23, 1), (13, 15), (24, 7),
)
FIXED_22_SET: frozenset[tuple[int, int]] = frozenset(FIXED_22_SELECTOR_HEADS)
SEL_LAYERS: tuple[int, ...] = tuple(sorted({l for l, _ in FIXED_22_SELECTOR_HEADS}))
SEL_LAYER_TO_IDX: dict[int, int] = {l: i for i, l in enumerate(SEL_LAYERS)}
SEL_LAYER_COUNTS: dict[int, int] = dict(sorted(Counter(l for l, _ in FIXED_22_SELECTOR_HEADS).items()))
KV_GROUPS_20: tuple[tuple[int, int], ...] = tuple(sorted({(l, h // GQA_GROUP_SIZE) for l, h in FIXED_22_SELECTOR_HEADS}))
GROUP_40_HEADS: tuple[tuple[int, int], ...] = tuple(
    sorted({(l, x) for (l, h) in FIXED_22_SELECTOR_HEADS for x in (h, h ^ 1)})
)


def make_control_draws(n_draws: int = N_CONTROL_DRAWS) -> list[tuple[tuple[int, int], ...]]:
    """Deterministic layer-matched random non-selector head sets (22 heads each)."""
    draws: list[tuple[tuple[int, int], ...]] = []
    for d in range(n_draws):
        rng = np.random.default_rng(CONTROL_SEED_BASE + d)
        heads: list[tuple[int, int]] = []
        for l, k in SEL_LAYER_COUNTS.items():
            pool = [h for h in range(N_HEADS) if (l, h) not in FIXED_22_SET]
            assert len(pool) >= k, f"Layer {l} pool too small: {len(pool)} < {k}"
            chosen = sorted(int(x) for x in rng.choice(pool, size=k, replace=False))
            heads.extend((l, h) for h in chosen)
        t = tuple(heads)
        assert len(t) == 22 and len(set(t)) == 22
        assert FIXED_22_SET.isdisjoint(t)
        assert dict(sorted(Counter(l for l, _ in t).items())) == SEL_LAYER_COUNTS
        draws.append(t)
    return draws


def heads_to_b_map(heads: tuple[tuple[int, int], ...] | list[tuple[int, int]], b_val: float) -> dict[int, np.ndarray]:
    """Build per-layer float64 multiplier vectors of length N_HEADS (1.0 everywhere except target heads)."""
    by_l: dict[int, np.ndarray] = {}
    for l, h in heads:
        if l not in by_l:
            by_l[l] = np.ones(N_HEADS, dtype=np.float64)
        by_l[l][h] = float(b_val)
    return by_l


def per_head_b_to_b_map(head_b: dict[tuple[int, int], float]) -> dict[int, np.ndarray]:
    by_l: dict[int, np.ndarray] = {}
    for (l, h), bv in head_b.items():
        if l not in by_l:
            by_l[l] = np.ones(N_HEADS, dtype=np.float64)
        by_l[l][h] = float(bv)
    return by_l


def prompts_sha256(items: list[dict[str, Any]]) -> str:
    return hashlib.sha256(json.dumps([it["prompt"] for it in items]).encode("utf-8")).hexdigest()


def verify_all_datasets_disjoint() -> dict[str, Any]:
    """Generate and assert 0 internal dup & 0 pairwise prompt overlap across all 9 datasets."""
    sets: dict[str, set[str]] = {}
    info: dict[str, Any] = {}
    all_specs: list[tuple[str, int, int, str | None]] = list(PRIOR_SPECS) + [
        ("cool_p1_tune", SEED_P1_TUNE, N_PER_CELL_P1_TUNE, None),
        ("cool_p1_confirm", SEED_P1_CONFIRM, N_PER_CELL_P1_CONFIRM, None),
        ("cool_p2_tune", SEED_P2_TUNE, N_PER_CELL_P2_TUNE, None),
        ("cool_p2_confirm", SEED_P2_CONFIRM, N_PER_CELL_P2_CONFIRM, None),
    ]
    for name, seed, npc, exp_pref in all_specs:
        items = base_mod.generate_lookup_dataset(seed=seed, n_per_cell=npc)
        dig = prompts_sha256(items)
        if exp_pref is not None:
            assert dig.startswith(exp_pref), f"{name} digest mismatch: {dig} vs {exp_pref}"
        pset = {it["prompt"] for it in items}
        assert len(pset) == len(items), f"Internal duplicate in {name}: {len(pset)} vs {len(items)}"
        for prev_name, prev_set in sets.items():
            ov = len(pset.intersection(prev_set))
            assert ov == 0, f"Prompt overlap between {name} and {prev_name}: {ov}"
        sets[name] = pset
        info[name] = {"seed": seed, "n": len(items), "n_per_cell": npc, "prompts_sha256": dig}
    return info


def t_crit_df2(alpha_two_sided: float) -> float:
    """Exact closed-form two-sided Student-t quantile for df=2."""
    c = 1.0 - alpha_two_sided
    return math.sqrt(2.0 * c * c / (1.0 - c * c))


def exact_mcnemar_p(n10: int, n01: int) -> float:
    n = n10 + n01
    if n == 0:
        return 1.0
    k = min(n10, n01)
    tot = sum(math.comb(n, i) for i in range(k + 1))
    return min(1.0, 2.0 * tot * (0.5 ** n))


def boot_ci_9875(arr: np.ndarray, n_boot: int = N_BOOT, seed: int = BOOT_SEED_P1) -> dict[str, Any]:
    """Return both 95% [0.025, 0.975] and Bonferroni 98.75% [0.00625, 0.99375] percentile CIs (4 contrasts)."""
    a = np.asarray(arr, dtype=np.float64)
    n = int(a.shape[0])
    m = float(a.mean())
    sd = float(a.std(ddof=1)) if n > 1 else 0.0
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    bm = a[idx].mean(axis=1)
    lo95, hi95 = float(np.quantile(bm, 0.025)), float(np.quantile(bm, 0.975))
    lo9875, hi9875 = float(np.quantile(bm, 0.00625)), float(np.quantile(bm, 0.99375))
    return {
        "n": n,
        "n_boot": n_boot,
        "mean": round(m, 6),
        "sd": round(sd, 6),
        "ci95": [round(lo95, 6), round(hi95, 6)],
        "ci95_gt_0": bool(lo95 > 0.0),
        "ci95_lt_0": bool(hi95 < 0.0),
        "ci9875_bonf": [round(lo9875, 6), round(hi9875, 6)],
        "ci9875_bonf_gt_0": bool(lo9875 > 0.0),
        "ci9875_bonf_lt_0": bool(hi9875 < 0.0),
    }


def paired_seed_t_9875(vals: list[float]) -> dict[str, Any]:
    a = np.asarray(vals, dtype=np.float64)
    m = float(a.mean())
    if len(a) != 3:
        return {"n_seeds": len(a), "mean": round(m, 6), "per_seed": [round(float(x), 6) for x in a]}
    sd = float(a.std(ddof=1))
    se = sd / math.sqrt(3.0)
    t95 = t_crit_df2(0.05)
    t9875 = t_crit_df2(0.0125)
    return {
        "n_seeds": 3,
        "mean": round(m, 6),
        "sd": round(sd, 6),
        "se": round(se, 6),
        "per_seed": [round(float(x), 6) for x in a],
        "ci95_t": [round(m - t95 * se, 6), round(m + t95 * se, 6)],
        "ci9875_bonf_t": [round(m - t9875 * se, 6), round(m + t9875 * se, 6)],
        "ci9875_bonf_t_gt_0": bool((m - t9875 * se) > 0.0),
    }


def entropy_tail_fp64(score_tails: list[np.ndarray], b: float) -> float:
    """Mean Shannon entropy (nats) of softmax(b * s[1:ti+1]) across items (fp64, overflow-safe)."""
    tot = 0.0
    for s in score_tails:
        z = b * s
        z = z - float(np.max(z))
        e = np.exp(z)
        p = e / float(np.sum(e))
        tot += float(-np.sum(np.where(p > 1e-300, p * np.log(np.maximum(p, 1e-300)), 0.0)))
    return tot / max(1, len(score_tails))


def solve_b_for_target_entropy(
    score_tails: list[np.ndarray],
    target_h: float,
    b_lo: float = BISECT_B_LO,
    b_hi: float = BISECT_B_HI,
    n_iters: int = BISECT_ITERS,
) -> dict[str, Any]:
    """Exact 1D log-space bisection since mean H_no0(b) is monotone decreasing in b > 0."""
    h_lo_b = entropy_tail_fp64(score_tails, b_lo)  # highest entropy (warmest)
    h_hi_b = entropy_tail_fp64(score_tails, b_hi)  # lowest entropy (coldest)
    h_at_1 = entropy_tail_fp64(score_tails, 1.0)
    if target_h >= h_lo_b:
        return {"b": b_lo, "clamped": "lo", "h_at_1": h_at_1, "h_target": target_h, "h_pred": h_lo_b, "resid": h_lo_b - target_h}
    if target_h <= h_hi_b:
        return {"b": b_hi, "clamped": "hi", "h_at_1": h_at_1, "h_target": target_h, "h_pred": h_hi_b, "resid": h_hi_b - target_h}
    lo_l, hi_l = math.log(b_lo), math.log(b_hi)
    for _ in range(n_iters):
        mid_l = 0.5 * (lo_l + hi_l)
        hm = entropy_tail_fp64(score_tails, math.exp(mid_l))
        if hm > target_h:
            lo_l = mid_l  # too warm -> raise b
        else:
            hi_l = mid_l  # too cold -> lower b
    b_star = math.exp(0.5 * (lo_l + hi_l))
    h_pred = entropy_tail_fp64(score_tails, b_star)
    return {"b": b_star, "clamped": None, "h_at_1": h_at_1, "h_target": target_h, "h_pred": h_pred, "resid": h_pred - target_h}


def select_b_star(tune_rows: dict[str, dict[str, Any]], candidates: tuple[float, ...] = TUNE_B_CANDIDATES) -> tuple[float, dict[str, Any]]:
    """Pre-registered deterministic selector: (py_nr vocab_top1, py_nr mean digit_prob_ans, -abs(log(b)))."""
    scored: list[tuple[tuple[float, float, float], float]] = []
    for bv in candidates:
        row = tune_rows[b_key(bv)]
        key = (
            float(row["py_nr_vocab_top1"]),
            float(row["py_nr_digit_prob_ans"]),
            -abs(math.log(bv)),
        )
        scored.append((key, bv))
    scored.sort(key=lambda x: x[0], reverse=True)
    best_key, best_b = scored[0]
    ties_top1 = [bv for k, bv in scored if abs(k[0] - best_key[0]) < 1e-12]
    return best_b, {
        "b_star": best_b,
        "b_star_is_cooling_gt_1": bool(best_b > 1.0),
        "candidates": list(candidates),
        "tie_break_rule": "(py_nr_vocab_top1_exact, py_nr_mean_digit_prob_ans, -abs(log(b)))",
        "tied_on_top1_acc": ties_top1,
        "selected_py_nr_vocab_top1": round(best_key[0], 6),
        "selected_py_nr_digit_prob_ans": round(best_key[1], 6),
    }


def decide_part1_verdict(c1_gt0: bool, c2_gt0: bool, b_star: float) -> str:
    if c1_gt0 and c2_gt0:
        return "SHARPENING_IMPROVES_LOOKUP_BY_ITSELF" if b_star > 1.0 else "WARMING_IMPROVES_LOOKUP_BY_ITSELF_B_LT_1"
    if c1_gt0 and not c2_gt0:
        return "NON_SPECIFIC_SCALING_CONTROL_NOT_BEATEN"
    return "SHARPENING_DOES_NOT_IMPROVE_LOOKUP"


def decide_part2_verdict(c3_gt0: bool, c4_gt0: bool, cm_in_bp_ci95: bool) -> str:
    if c3_gt0 and c4_gt0 and cm_in_bp_ci95:
        return "TRAINED_GAIN_RUNS_THROUGH_SHARPNESS"
    if c3_gt0 and c4_gt0:
        return "PARTIAL_SHARPNESS_MEDIATION"
    if (not c3_gt0) and (not c4_gt0):
        return "TRAINING_CHANGED_AIM_NOT_ONLY_SHARPNESS"
    return "MIXED_PART2_MEDIATION"


def b_key(bv: float) -> str:
    return f"b_{bv:g}".replace(".", "p")


def enrich_tok_items(tok_items: list[dict[str, Any]]) -> None:
    """Attach sorted unique all_val_pos and digit value at each statement position."""
    for it in tok_items:
        vp = sorted(set([it["pos_prev"], it["pos_rec"]] + list(it["pos_stale"]) + list(it["pos_other_val"])))
        assert len(vp) == it["k_stmts"], f"Expected {it['k_stmts']} value positions, got {len(vp)}"
        assert it["pos_prev"] in vp
        it["all_val_pos"] = vp
        it["pos_stale_set"] = set(it["pos_stale"])
        it["all_val_digits"] = list(it["all_vals"])


def compute_error_types(
    top1_ids: np.ndarray,
    d_preds: np.ndarray,
    tok_items: list[dict[str, Any]],
    digit_id_list: list[int],
    mask: np.ndarray,
) -> dict[str, Any]:
    """Mutually exclusive exhaustive vocab_top1 error breakdown + legacy digit_top1 error rates."""
    id_to_digit = {tid: d for d, tid in enumerate(digit_id_list)}
    idxs = np.where(mask)[0]
    n = int(len(idxs))
    counts = {
        "correct": 0,
        "stale_only": 0,
        "rec_only": 0,
        "stale_and_rec_overlap": 0,
        "other_present": 0,
        "absent_digit": 0,
        "non_digit": 0,
    }
    d_corr = d_stale = d_rec = d_other_pres = d_abs = 0
    for gi in idxs:
        it = tok_items[int(gi)]
        ans_v = it["ans_val"]
        rec_v = it["rec_val"]
        stale_s = set(it["stale_vals"])
        all_s = set(it["all_vals"])
        is_rec = bool(it["is_recent"])

        tid = int(top1_ids[gi])
        if tid not in id_to_digit:
            counts["non_digit"] += 1
        else:
            pv = id_to_digit[tid]
            if pv == ans_v:
                counts["correct"] += 1
            else:
                in_st = pv in stale_s
                in_rc = (not is_rec) and (pv == rec_v)
                if in_st and in_rc:
                    counts["stale_and_rec_overlap"] += 1
                elif in_st:
                    counts["stale_only"] += 1
                elif in_rc:
                    counts["rec_only"] += 1
                elif pv in all_s:
                    counts["other_present"] += 1
                else:
                    counts["absent_digit"] += 1

        dp = int(d_preds[gi])
        if dp == ans_v:
            d_corr += 1
        else:
            if dp in stale_s:
                d_stale += 1
            if (not is_rec) and (dp == rec_v):
                d_rec += 1
            if dp in all_s and dp not in stale_s and not ((not is_rec) and dp == rec_v):
                d_other_pres += 1
            if dp not in all_s:
                d_abs += 1

    assert sum(counts.values()) == n, f"Bucket sum mismatch: {counts} vs {n}"
    rates = {k: round(v / max(1, n), 6) for k, v in counts.items()}
    return {
        "n": n,
        "vocab_top1_counts": counts,
        "vocab_top1_rates": rates,
        "vocab_top1_rates_sum": round(sum(v / max(1, n) for v in counts.values()), 9),
        "digit_top1_rates": {
            "correct": round(d_corr / max(1, n), 6),
            "stale_err_incl_overlap": round(d_stale / max(1, n), 6),
            "rec_err_incl_overlap": round(d_rec / max(1, n), 6),
            "other_present_err": round(d_other_pres / max(1, n), 6),
            "absent_digit_err": round(d_abs / max(1, n), 6),
        },
    }


@contextmanager
def patch_qwen3_attention(
    model: Any,
    b_map: dict[int, np.ndarray],
    mode: str = "eager",
    capture_cb: Callable[[int, Any, Any], None] | None = None,
    capture_layers: set[int] | None = None,
    capture_raw_scores_cb: Callable[[int, Any], None] | None = None,
    raw_score_layers: set[int] | None = None,
    device: Any = None,
    dtype: Any = None,
):
    """Context manager wrapping `self_attn.forward` on ONLY scaled/captured layers (weights untouched)."""
    import torch
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
    from transformers.models.qwen3.modeling_qwen3 import apply_rotary_pos_emb, repeat_kv

    target_layers = set(b_map.keys())
    if capture_layers:
        target_layers |= capture_layers
    if raw_score_layers:
        target_layers |= raw_score_layers

    b_tensors: dict[int, Any] = {}
    for li, vec in b_map.items():
        t = torch.tensor(vec, dtype=dtype if dtype is not None else torch.float32, device=device).view(1, N_HEADS, 1, 1)
        b_tensors[li] = t

    saved: list[tuple[Any, Any]] = []
    layers = model.model.layers

    def _make_eager_fwd(li: int):
        b_t = b_tensors.get(li)
        want_cap = capture_cb is not None and capture_layers is not None and li in capture_layers
        want_raw = capture_raw_scores_cb is not None and raw_score_layers is not None and li in raw_score_layers

        def _fwd(self, hidden_states, position_embeddings, attention_mask, past_key_values=None, **kwargs):
            input_shape = hidden_states.shape[:-1]
            hidden_shape = (*input_shape, -1, self.head_dim)
            query_states = self.q_norm(self.q_proj(hidden_states).view(hidden_shape)).transpose(1, 2)
            key_states = self.k_norm(self.k_proj(hidden_states).view(hidden_shape)).transpose(1, 2)
            value_states = self.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)

            cos, sin = position_embeddings
            query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos, sin)

            if past_key_values is not None:
                key_states, value_states = past_key_values.update(key_states, value_states, self.layer_idx)

            k_rep = repeat_kv(key_states, self.num_key_value_groups)
            v_rep = repeat_kv(value_states, self.num_key_value_groups)

            scores = torch.matmul(query_states, k_rep.transpose(2, 3)) * self.scaling
            if want_raw:
                capture_raw_scores_cb(li, scores)
            if b_t is not None:
                scores = scores * b_t
            scores_pre_mask = scores
            if attention_mask is not None:
                scores_masked = scores + attention_mask
            else:
                scores_masked = scores
            attn_probs = torch.nn.functional.softmax(scores_masked, dim=-1, dtype=torch.float32).to(query_states.dtype)
            if want_cap:
                capture_cb(li, scores_pre_mask, attn_probs)
            attn_output = torch.matmul(attn_probs, v_rep)
            attn_output = attn_output.transpose(1, 2).contiguous()
            attn_output = attn_output.reshape(*input_shape, -1).contiguous()
            attn_output = self.o_proj(attn_output)
            return attn_output, None

        return _fwd

    def _make_sdpa_fwd(li: int):
        b_t = b_tensors.get(li)
        sdpa_iface = ALL_ATTENTION_FUNCTIONS["sdpa"]

        def _fwd(self, hidden_states, position_embeddings, attention_mask, past_key_values=None, **kwargs):
            input_shape = hidden_states.shape[:-1]
            hidden_shape = (*input_shape, -1, self.head_dim)
            query_states = self.q_norm(self.q_proj(hidden_states).view(hidden_shape)).transpose(1, 2)
            key_states = self.k_norm(self.k_proj(hidden_states).view(hidden_shape)).transpose(1, 2)
            value_states = self.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)

            cos, sin = position_embeddings
            query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos, sin)

            if past_key_values is not None:
                key_states, value_states = past_key_values.update(key_states, value_states, self.layer_idx)

            # Algebraically exact: ((b_h * Q_h) @ K_h^T) * scaling == b_h * ((Q_h @ K_h^T) * scaling); K/V untouched!
            if b_t is not None:
                query_states = query_states * b_t

            attn_output, attn_weights = sdpa_iface(
                self,
                query_states,
                key_states,
                value_states,
                attention_mask,
                dropout=0.0,
                scaling=self.scaling,
                sliding_window=self.sliding_window,
                **kwargs,
            )
            attn_output = attn_output.reshape(*input_shape, -1).contiguous()
            attn_output = self.o_proj(attn_output)
            return attn_output, attn_weights

        return _fwd

    orig_impl = model.config._attn_implementation
    try:
        model.config._attn_implementation = mode
        for li in sorted(target_layers):
            attn = layers[li].self_attn
            saved.append((attn, attn.forward))
            fn = _make_eager_fwd(li) if mode == "eager" else _make_sdpa_fwd(li)
            attn.forward = types.MethodType(fn, attn)
        yield
    finally:
        for attn, orig_f in saved:
            attn.forward = orig_f
        model.config._attn_implementation = orig_impl


def eval_lookup_intervention(
    model: Any,
    tok_items: list[dict[str, Any]],
    digit_id_list: list[int],
    pad_id: int,
    b_map: dict[int, np.ndarray],
    device: Any,
    dtype: Any,
    batch_size: int = 32,
    capture_attn: bool = True,
) -> dict[str, Any]:
    """Length-bucketed right-padded eager inference extracting accuracy, error logits, & SEL_LAYERS stats."""
    import torch

    n = len(tok_items)
    n_sl = len(SEL_LAYERS)
    hit_vocab = np.zeros(n, dtype=np.int8)
    hit_digit = np.zeros(n, dtype=np.int8)
    hit_present = np.zeros(n, dtype=np.int8)
    top1_ids = np.zeros(n, dtype=np.int32)
    d_preds = np.zeros(n, dtype=np.int8)
    digit_prob_ans = np.zeros(n, dtype=np.float32)
    vocab_prob_digits_sum = np.zeros(n, dtype=np.float32)
    logit_margin_ans_rec = np.zeros(n, dtype=np.float32)

    h_no0 = np.zeros((n, n_sl, N_HEADS), dtype=np.float32)
    h_no0_stable = np.zeros((n, n_sl, N_HEADS), dtype=np.float32)
    h_with0 = np.zeros((n, n_sl, N_HEADS), dtype=np.float32)
    p_tok0 = np.zeros((n, n_sl, N_HEADS), dtype=np.float32)
    p_prev = np.zeros((n, n_sl, N_HEADS), dtype=np.float32)
    p_rec = np.zeros((n, n_sl, N_HEADS), dtype=np.float32)
    p_stale_last = np.zeros((n, n_sl, N_HEADS), dtype=np.float32)
    p_stale_sum = np.zeros((n, n_sl, N_HEADS), dtype=np.float32)
    p_prev_no0 = np.zeros((n, n_sl, N_HEADS), dtype=np.float32)
    aim_exact_pos = np.zeros((n, n_sl, N_HEADS), dtype=np.int8)
    aim_val_match = np.zeros((n, n_sl, N_HEADS), dtype=np.int8)
    aim_stale_pos = np.zeros((n, n_sl, N_HEADS), dtype=np.int8)
    aim_rec_pos = np.zeros((n, n_sl, N_HEADS), dtype=np.int8)
    aim_all_no0_pos = np.zeros((n, n_sl, N_HEADS), dtype=np.int8)
    aim_prob_underflow_ties = 0
    aim_score_ties = 0

    order = sorted(range(n), key=lambda i: len(tok_items[i]["input_ids"]))
    digit_ids_t = torch.tensor(digit_id_list, dtype=torch.long, device=device)
    eps = 1e-12

    cur_batch_idxs: list[int] = []
    checked_sum = False

    def _cap_cb(li: int, scores_pre: Any, probs: Any) -> None:
        nonlocal checked_sum, aim_prob_underflow_ties, aim_score_ties
        sli = SEL_LAYER_TO_IDX[li]
        for bi, gi in enumerate(cur_batch_idxs):
            it = tok_items[gi]
            ti = it["t_read"]
            p_row = probs[bi, :, ti, : ti + 1].float().cpu().numpy()  # (16, ti+1)
            s_row = scores_pre[bi, :, ti, : ti + 1].float().cpu().numpy().astype(np.float64)
            rsum = p_row.sum(axis=-1, keepdims=True)
            if not checked_sum:
                assert float(np.max(np.abs(rsum - 1.0))) < 5e-3, f"Bad attn sum: {rsum.min()}..{rsum.max()}"
                checked_sum = True
            p_row = p_row / np.maximum(rsum, eps)
            hw = -np.sum(p_row * np.log(np.maximum(p_row, eps)), axis=-1)
            p0 = p_row[:, 0]
            tail = p_row[:, 1:]
            tsum = tail.sum(axis=-1, keepdims=True)
            q = np.where(tsum > eps, tail / np.maximum(tsum, eps), 0.0)
            hn = -np.sum(np.where(q > eps, q * np.log(np.maximum(q, eps)), 0.0), axis=-1)

            # Overflow/underflow-safe fp64 tail entropy directly from pre-softmax scores
            st = s_row[:, 1:]
            st_m = st - st.max(axis=-1, keepdims=True)
            se = np.exp(st_m)
            sq = se / se.sum(axis=-1, keepdims=True)
            hn_st = -np.sum(np.where(sq > 1e-300, sq * np.log(np.maximum(sq, 1e-300)), 0.0), axis=-1)

            pp = it["pos_prev"]
            pr = it["pos_rec"]
            h_with0[gi, sli] = hw
            h_no0[gi, sli] = hn
            h_no0_stable[gi, sli] = hn_st
            p_tok0[gi, sli] = p0
            p_prev[gi, sli] = p_row[:, pp]
            p_rec[gi, sli] = p_row[:, pr]
            p_stale_last[gi, sli] = p_row[:, it["pos_stale_last"]]
            p_stale_sum[gi, sli] = p_row[:, it["pos_stale"]].sum(axis=-1)
            p_prev_no0[gi, sli] = q[:, pp - 1]

            # Per-head aim rate over statement value token positions
            avp = it["all_val_pos"]
            avd = it["all_val_digits"]
            sv = s_row[:, avp]  # (16, k_stmts)
            pv = p_row[:, avp]
            s_max = sv.max(axis=-1, keepdims=True)
            s_is_max = sv == s_max
            s_tie = s_is_max.sum(axis=-1) > 1
            if np.any(s_tie):
                aim_score_ties += int(s_tie.sum())
            p_max = pv.max(axis=-1, keepdims=True)
            if np.any((pv == p_max).sum(axis=-1) > 1):
                aim_prob_underflow_ties += int(((pv == p_max).sum(axis=-1) > 1).sum())

            arg_v = sv.argmax(axis=-1)  # (16,)
            ans_v = it["ans_val"]
            st_set = it["pos_stale_set"]
            is_rec_item = bool(it["is_recent"])
            for hh in range(N_HEADS):
                if s_tie[hh]:
                    continue
                chosen_pos = avp[int(arg_v[hh])]
                chosen_dig = avd[int(arg_v[hh])]
                if chosen_pos == pp:
                    aim_exact_pos[gi, sli, hh] = 1
                if chosen_dig == ans_v:
                    aim_val_match[gi, sli, hh] = 1
                if chosen_pos in st_set:
                    aim_stale_pos[gi, sli, hh] = 1
                if (not is_rec_item) and (chosen_pos == pr):
                    aim_rec_pos[gi, sli, hh] = 1

            # Strict argmax over ALL non-token-0 positions
            all_no0_arg = st.argmax(axis=-1) + 1
            all_no0_tie = (st == st.max(axis=-1, keepdims=True)).sum(axis=-1) > 1
            aim_all_no0_pos[gi, sli] = ((all_no0_arg == pp) & (~all_no0_tie)).astype(np.int8)

    cap_layers_set = set(SEL_LAYERS) if capture_attn else None
    with patch_qwen3_attention(
        model,
        b_map=b_map,
        mode="eager",
        capture_cb=_cap_cb if capture_attn else None,
        capture_layers=cap_layers_set,
        device=device,
        dtype=dtype,
    ):
        with torch.inference_mode():
            for s0 in range(0, n, batch_size):
                cur_batch_idxs = order[s0 : s0 + batch_size]
                bs = len(cur_batch_idxs)
                max_l = max(len(tok_items[gi]["input_ids"]) for gi in cur_batch_idxs)
                inp = torch.full((bs, max_l), pad_id, dtype=torch.long, device=device)
                att = torch.zeros((bs, max_l), dtype=torch.long, device=device)
                for bi, gi in enumerate(cur_batch_idxs):
                    ids = tok_items[gi]["input_ids"]
                    L = len(ids)
                    inp[bi, :L] = torch.tensor(ids, dtype=torch.long, device=device)
                    att[bi, :L] = 1
                out = model(input_ids=inp, attention_mask=att, use_cache=False, output_attentions=False)
                logits = out.logits
                for bi, gi in enumerate(cur_batch_idxs):
                    it = tok_items[gi]
                    ti = it["t_read"]
                    lg = logits[bi, ti, :].float()
                    t1 = int(lg.argmax().item())
                    top1_ids[gi] = t1
                    ans_v = it["ans_val"]
                    rec_v = it["rec_val"]
                    hit_vocab[gi] = int(t1 == digit_id_list[ans_v])
                    probs = torch.softmax(lg, dim=-1)
                    vocab_prob_digits_sum[gi] = float(probs[digit_ids_t].sum().item())
                    digit_prob_ans[gi] = float(probs[digit_id_list[ans_v]].item())
                    dp = int(lg[digit_ids_t].argmax().item())
                    d_preds[gi] = dp
                    hit_digit[gi] = int(dp == ans_v)
                    pv_list = it["all_vals"]
                    plg = [float(lg[digit_id_list[v]].item()) for v in pv_list]
                    hit_present[gi] = int(pv_list[int(np.argmax(plg))] == ans_v)
                    logit_margin_ans_rec[gi] = float(lg[digit_id_list[ans_v]].item() - lg[digit_id_list[rec_v]].item())
                del out, logits

    return {
        "hit_vocab": hit_vocab,
        "hit_digit": hit_digit,
        "hit_present": hit_present,
        "top1_ids": top1_ids,
        "d_preds": d_preds,
        "digit_prob_ans": digit_prob_ans,
        "vocab_prob_digits_sum": vocab_prob_digits_sum,
        "logit_margin_ans_rec": logit_margin_ans_rec,
        "h_no0": h_no0,
        "h_no0_stable": h_no0_stable,
        "h_with0": h_with0,
        "p_tok0": p_tok0,
        "p_prev": p_prev,
        "p_rec": p_rec,
        "p_stale_last": p_stale_last,
        "p_stale_sum": p_stale_sum,
        "p_prev_no0": p_prev_no0,
        "aim_exact_pos": aim_exact_pos,
        "aim_val_match": aim_val_match,
        "aim_stale_pos": aim_stale_pos,
        "aim_rec_pos": aim_rec_pos,
        "aim_all_no0_pos": aim_all_no0_pos,
        "aim_prob_underflow_ties": aim_prob_underflow_ties,
        "aim_score_ties": aim_score_ties,
    }


def summarize_lookup_row(
    res: dict[str, Any],
    tok_items: list[dict[str, Any]],
    digit_id_list: list[int],
    boot_seed: int,
) -> dict[str, Any]:
    """Full summary: all layouts, error types, fixed-22 selector stats, per-head aim rates, 20 KV-group means."""
    is_nr = np.array([not it["is_recent"] for it in tok_items], dtype=bool)
    is_mr = ~is_nr
    py_nr = np.array([it["layout"] == "python_assign" and (not it["is_recent"]) for it in tok_items], dtype=bool)

    def _acc_cell(mask: np.ndarray, sd_off: int) -> dict[str, Any]:
        return {
            "n": int(mask.sum()),
            "vocab_top1": boot_ci_9875(res["hit_vocab"][mask], seed=boot_seed + sd_off),
            "digit_top1_mean": round(float(res["hit_digit"][mask].mean()), 6),
            "present_top1_mean": round(float(res["hit_present"][mask].mean()), 6),
            "digit_prob_ans_mean": round(float(res["digit_prob_ans"][mask].mean()), 6),
            "vocab_prob_digits_sum_mean": round(float(res["vocab_prob_digits_sum"][mask].mean()), 6),
            "logit_margin_ans_rec_mean": round(float(res["logit_margin_ans_rec"][mask].mean()), 6),
        }

    by_layout: dict[str, Any] = {}
    err_by_layout_nr: dict[str, Any] = {}
    for li_idx, lay in enumerate(base_mod.LAYOUTS):
        ml = np.array([it["layout"] == lay for it in tok_items], dtype=bool)
        by_layout[lay] = {
            "all": _acc_cell(ml, 10 + li_idx * 10),
            "not_recent": _acc_cell(ml & is_nr, 11 + li_idx * 10),
            "most_recent": _acc_cell(ml & is_mr, 12 + li_idx * 10),
        }
        err_by_layout_nr[lay] = compute_error_types(res["top1_ids"], res["d_preds"], tok_items, digit_id_list, ml & is_nr)

    overall = {
        "all": _acc_cell(np.ones(len(tok_items), dtype=bool), 1),
        "not_recent": _acc_cell(is_nr, 2),
        "most_recent": _acc_cell(is_mr, 3),
    }

    def _head_stats(mask: np.ndarray, l: int, h: int) -> dict[str, float]:
        sli = SEL_LAYER_TO_IDX[l]
        return {
            "h_no0": round(float(res["h_no0"][mask, sli, h].mean()), 5),
            "h_no0_stable": round(float(res["h_no0_stable"][mask, sli, h].mean()), 5),
            "h_with0": round(float(res["h_with0"][mask, sli, h].mean()), 5),
            "p_tok0": round(float(res["p_tok0"][mask, sli, h].mean()), 5),
            "p_prev": round(float(res["p_prev"][mask, sli, h].mean()), 5),
            "p_prev_no0": round(float(res["p_prev_no0"][mask, sli, h].mean()), 5),
            "p_rec": round(float(res["p_rec"][mask, sli, h].mean()), 5),
            "p_stale_last": round(float(res["p_stale_last"][mask, sli, h].mean()), 5),
            "p_stale_sum": round(float(res["p_stale_sum"][mask, sli, h].mean()), 5),
            "aim_exact_pos": round(float(res["aim_exact_pos"][mask, sli, h].mean()), 5),
            "aim_val_match": round(float(res["aim_val_match"][mask, sli, h].mean()), 5),
            "aim_stale_pos": round(float(res["aim_stale_pos"][mask, sli, h].mean()), 5),
            "aim_rec_pos": round(float(res["aim_rec_pos"][mask, sli, h].mean()), 5),
            "aim_all_no0_pos": round(float(res["aim_all_no0_pos"][mask, sli, h].mean()), 5),
        }

    per_head_nr: dict[str, Any] = {}
    per_head_py_nr: dict[str, Any] = {}
    for l, h in FIXED_22_SELECTOR_HEADS:
        per_head_nr[f"L{l}H{h}"] = {"kv_group": h // GQA_GROUP_SIZE, **_head_stats(is_nr, l, h)}
        per_head_py_nr[f"L{l}H{h}"] = {"kv_group": h // GQA_GROUP_SIZE, **_head_stats(py_nr, l, h)}

    def _mean_dict(dicts: list[dict[str, Any]]) -> dict[str, float]:
        keys = [k for k in dicts[0].keys() if k != "kv_group"]
        return {k: round(float(np.mean([d[k] for d in dicts])), 5) for k in keys}

    kv_groups_nr: dict[str, Any] = {}
    kv_groups_py_nr: dict[str, Any] = {}
    sel_grp_nr_list = []
    both_grp_nr_list = []
    sel_grp_py_list = []
    both_grp_py_list = []
    for l, kv in KV_GROUPS_20:
        h0, h1 = kv * 2, kv * 2 + 1
        sel_hs = [h for h in (h0, h1) if (l, h) in FIXED_22_SET]
        part_hs = [h for h in (h0, h1) if (l, h) not in FIXED_22_SET]
        s_nr = _mean_dict([_head_stats(is_nr, l, h) for h in sel_hs])
        b_nr = _mean_dict([_head_stats(is_nr, l, h) for h in (h0, h1)])
        p_nr = _head_stats(is_nr, l, part_hs[0]) if part_hs else None
        s_py = _mean_dict([_head_stats(py_nr, l, h) for h in sel_hs])
        b_py = _mean_dict([_head_stats(py_nr, l, h) for h in (h0, h1)])
        p_py = _head_stats(py_nr, l, part_hs[0]) if part_hs else None
        sel_grp_nr_list.append(s_nr)
        both_grp_nr_list.append(b_nr)
        sel_grp_py_list.append(s_py)
        both_grp_py_list.append(b_py)
        gk = f"L{l}_kv{kv}"
        kv_groups_nr[gk] = {"selector_heads": sel_hs, "partner_heads": part_hs, "selector_mean": s_nr, "partner": p_nr, "group_2head_mean": b_nr}
        kv_groups_py_nr[gk] = {"selector_heads": sel_hs, "partner_heads": part_hs, "selector_mean": s_py, "partner": p_py, "group_2head_mean": b_py}

    return {
        "overall": overall,
        "by_layout": by_layout,
        "error_types_not_recent_all": compute_error_types(res["top1_ids"], res["d_preds"], tok_items, digit_id_list, is_nr),
        "error_types_not_recent_by_layout": err_by_layout_nr,
        "fixed22_mean_not_recent": _mean_dict(list(per_head_nr.values())),
        "fixed22_mean_python_assign_not_recent": _mean_dict(list(per_head_py_nr.values())),
        "kv20_selector_group_mean_not_recent": _mean_dict(sel_grp_nr_list),
        "kv20_2head_group_mean_not_recent": _mean_dict(both_grp_nr_list),
        "kv20_selector_group_mean_python_assign_not_recent": _mean_dict(sel_grp_py_list),
        "kv20_2head_group_mean_python_assign_not_recent": _mean_dict(both_grp_py_list),
        "fixed22_per_head_not_recent": per_head_nr,
        "fixed22_per_head_python_assign_not_recent": per_head_py_nr,
        "kv20_groups_not_recent": kv_groups_nr,
        "kv20_groups_python_assign_not_recent": kv_groups_py_nr,
        "aim_prob_underflow_ties": int(res["aim_prob_underflow_ties"]),
        "aim_score_ties": int(res["aim_score_ties"]),
    }


def eval_wt2_and_vault_nll(
    model: Any,
    wt2_blocks: list[list[int]],
    vault_seqs: list[list[int]],
    pad_id: int,
    b_map: dict[int, np.ndarray],
    device: Any,
    dtype: Any,
    batch_size: int = 8,
    attn_mode: str = "sdpa",
) -> dict[str, Any]:
    """Exact token-weighted fp32 NLL on WikiText-2 (583x512) and fresh_code_vault_1000 (<=512)."""
    import torch
    import torch.nn.functional as F

    t0 = time.time()
    n_wt2 = len(wt2_blocks)
    wt2_blk_nlls = np.zeros(n_wt2, dtype=np.float64)
    wt2_tot_loss = 0.0
    wt2_tot_toks = 0

    n_v = len(vault_seqs)
    v_item_nlls = np.zeros(n_v, dtype=np.float64)
    v_tot_loss = 0.0
    v_tot_toks = 0
    v_order = sorted(range(n_v), key=lambda i: len(vault_seqs[i]))

    with patch_qwen3_attention(model, b_map=b_map, mode=attn_mode, device=device, dtype=dtype):
        with torch.inference_mode():
            # WikiText-2: exact 512-token non-overlapping blocks, zero padding
            for s0 in range(0, n_wt2, batch_size):
                chunk = wt2_blocks[s0 : s0 + batch_size]
                inp = torch.tensor(chunk, dtype=torch.long, device=device)
                lg = model(input_ids=inp, use_cache=False).logits[:, :-1, :].float()
                tgt = inp[:, 1:]
                ce = F.cross_entropy(lg.reshape(-1, lg.size(-1)), tgt.reshape(-1), reduction="none").view(tgt.shape)
                sums = ce.sum(dim=1).cpu().numpy()
                nt = int(tgt.size(1))
                for bi in range(len(chunk)):
                    wt2_blk_nlls[s0 + bi] = float(sums[bi]) / nt
                    wt2_tot_loss += float(sums[bi])
                    wt2_tot_toks += nt
                del inp, lg, ce

            # Held-out code vault: length-bucketed right-padded causal batches (masking pad tokens out of loss)
            for s0 in range(0, n_v, batch_size):
                idxs = v_order[s0 : s0 + batch_size]
                bs = len(idxs)
                max_l = max(len(vault_seqs[gi]) for gi in idxs)
                inp = torch.full((bs, max_l), pad_id, dtype=torch.long, device=device)
                att = torch.zeros((bs, max_l), dtype=torch.long, device=device)
                for bi, gi in enumerate(idxs):
                    seq = vault_seqs[gi]
                    L = len(seq)
                    inp[bi, :L] = torch.tensor(seq, dtype=torch.long, device=device)
                    att[bi, :L] = 1
                lg = model(input_ids=inp, attention_mask=att, use_cache=False).logits[:, :-1, :].float()
                tgt = inp[:, 1:]
                for bi, gi in enumerate(idxs):
                    L = len(vault_seqs[gi])
                    nt = L - 1
                    ce = F.cross_entropy(lg[bi, :nt, :], tgt[bi, :nt], reduction="sum")
                    sv = float(ce.item())
                    v_item_nlls[gi] = sv / nt
                    v_tot_loss += sv
                    v_tot_toks += nt
                del inp, att, lg

    return {
        "wt2_nll": round(wt2_tot_loss / max(1, wt2_tot_toks), 6),
        "wt2_n_blocks": n_wt2,
        "wt2_n_tokens": wt2_tot_toks,
        "wt2_blk_nlls": wt2_blk_nlls.tolist(),
        "vault_nll": round(v_tot_loss / max(1, v_tot_toks), 6),
        "vault_n_items": n_v,
        "vault_n_tokens": v_tot_toks,
        "vault_item_nlls": v_item_nlls.tolist(),
        "elapsed_sec": round(time.time() - t0, 2),
        "device": str(device),
        "dtype": str(dtype).replace("torch.", ""),
        "attn_mode": attn_mode,
        "batch_size": batch_size,
    }


def load_wt2_and_vault(tok: Any, wt2_path: Path, vault_path: Path, max_len: int = 512) -> tuple[list[list[int]], list[list[int]]]:
    wt2_raw = json.loads(wt2_path.read_text(encoding="utf-8"))
    wt2_lines = wt2_raw if isinstance(wt2_raw, list) else wt2_raw["lines"]
    all_ids = tok.encode("\n".join(wt2_lines), add_special_tokens=False)
    n_blk = len(all_ids) // max_len
    wt2_blocks = [all_ids[i * max_len : (i + 1) * max_len] for i in range(n_blk)]

    vault_seqs: list[list[int]] = []
    with vault_path.open("r", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            ids = tok.encode(r["text"], add_special_tokens=False)[:max_len]
            if len(ids) >= 2:
                vault_seqs.append(ids)
    return wt2_blocks, vault_seqs


def run_parity_checks(
    model: Any,
    tok_items: list[dict[str, Any]],
    wt2_blocks: list[list[int]],
    vault_seqs: list[list[int]],
    pad_id: int,
    device: Any,
    dtype: Any,
) -> dict[str, Any]:
    """Mandatory pre-scoring parity checks: b=1 bit-exact, GQA isolation, eager==SDPA, batch==bs1."""
    import torch
    import torch.nn.functional as F

    is_fp32 = dtype == torch.float32
    sample = tok_items[:4]
    max_l = max(len(x["input_ids"]) for x in sample)
    inp = torch.full((4, max_l), pad_id, dtype=torch.long, device=device)
    att = torch.zeros((4, max_l), dtype=torch.long, device=device)
    for i, x in enumerate(sample):
        L = len(x["input_ids"])
        inp[i, :L] = torch.tensor(x["input_ids"], dtype=torch.long, device=device)
        att[i, :L] = 1

    with torch.inference_mode():
        model.config._attn_implementation = "eager"
        stock_lg = model(input_ids=inp, attention_mask=att, use_cache=False).logits.float()

        # 1. b = 1.0 on all 22 fixed selector heads -> MUST be bit-exact 0.0!
        b1_map = heads_to_b_map(FIXED_22_SELECTOR_HEADS, 1.0)
        with patch_qwen3_attention(model, b_map=b1_map, mode="eager", device=device, dtype=dtype):
            b1_lg = model(input_ids=inp, attention_mask=att, use_cache=False).logits.float()
        b1_diff = float((stock_lg - b1_lg).abs().max().item())
        assert b1_diff == 0.0, f"b=1.0 parity FAILED: max_abs_diff={b1_diff}"

        # 2. GQA sibling non-leakage on earliest selector layer L13 (H15 scaled, H14 partner untouched)
        probs_stock_13: list[Any] = []
        probs_h15_13: list[Any] = []
        probs_grp_13: list[Any] = []
        with patch_qwen3_attention(
            model, b_map={}, mode="eager",
            capture_cb=lambda li, sc, pr: probs_stock_13.append(pr.float().cpu()),
            capture_layers={13}, device=device, dtype=dtype,
        ):
            _ = model(input_ids=inp, attention_mask=att, use_cache=False)
        with patch_qwen3_attention(
            model, b_map=heads_to_b_map([(13, 15)], 3.0), mode="eager",
            capture_cb=lambda li, sc, pr: probs_h15_13.append(pr.float().cpu()),
            capture_layers={13}, device=device, dtype=dtype,
        ):
            _ = model(input_ids=inp, attention_mask=att, use_cache=False)
        with patch_qwen3_attention(
            model, b_map=heads_to_b_map([(13, 14), (13, 15)], 3.0), mode="eager",
            capture_cb=lambda li, sc, pr: probs_grp_13.append(pr.float().cpu()),
            capture_layers={13}, device=device, dtype=dtype,
        ):
            _ = model(input_ids=inp, attention_mask=att, use_cache=False)

        sib_diff = float((probs_stock_13[0][:, 14] - probs_h15_13[0][:, 14]).abs().max().item())
        tgt_diff = float((probs_stock_13[0][:, 15] - probs_h15_13[0][:, 15]).abs().max().item())
        grp_sib_diff = float((probs_stock_13[0][:, 14] - probs_grp_13[0][:, 14]).abs().max().item())
        assert sib_diff == 0.0, f"GQA sibling leaked! diff={sib_diff}"
        assert tgt_diff > 1e-2, f"Target head didn't change! diff={tgt_diff}"
        assert grp_sib_diff > 1e-2, f"GROUP didn't scale partner! diff={grp_sib_diff}"

        # 3. Eager explicit score scaling vs SDPA post-RoPE query scaling (b=3.0 on all 22 heads)
        b3_map = heads_to_b_map(FIXED_22_SELECTOR_HEADS, 3.0)
        with patch_qwen3_attention(model, b_map=b3_map, mode="eager", device=device, dtype=dtype):
            lg_e3 = model(input_ids=inp, attention_mask=att, use_cache=False).logits.float()
        with patch_qwen3_attention(model, b_map=b3_map, mode="sdpa", device=device, dtype=dtype):
            lg_s3 = model(input_ids=inp, attention_mask=att, use_cache=False).logits.float()
        read_diffs = [float((lg_e3[i, sample[i]["t_read"]] - lg_s3[i, sample[i]["t_read"]]).abs().max().item()) for i in range(4)]
        mean_read_diffs = [float((lg_e3[i, sample[i]["t_read"]] - lg_s3[i, sample[i]["t_read"]]).abs().mean().item()) for i in range(4)]
        es_max = max(read_diffs)
        es_mean = float(np.mean(mean_read_diffs))
        assert es_max < (2e-4 if is_fp32 else 0.5), f"Eager vs SDPA max diff too high: {es_max}"
        assert es_mean < (5e-5 if is_fp32 else 0.05), f"Eager vs SDPA mean diff too high: {es_mean}"

        # 4. Batched right-padded vs strict bs=1 unpadded logits
        pad_max = 0.0
        pad_mean_list = []
        with patch_qwen3_attention(model, b_map=b3_map, mode="eager", device=device, dtype=dtype):
            for i, x in enumerate(sample):
                one = torch.tensor([x["input_ids"]], dtype=torch.long, device=device)
                lg1 = model(input_ids=one, use_cache=False).logits[0, x["t_read"]].float()
                d = (lg1 - lg_e3[i, x["t_read"]]).abs()
                pad_max = max(pad_max, float(d.max().item()))
                pad_mean_list.append(float(d.mean().item()))
        pad_mean = float(np.mean(pad_mean_list))
        assert pad_mean < (5e-5 if is_fp32 else 0.05), f"Padded vs bs=1 mean diff too high: {pad_mean}"

        # 5. Batched SDPA NLL vs strict bs=1 eager NLL on 2 WT2 blocks + 4 vault passages
        nll_sub = eval_wt2_and_vault_nll(model, wt2_blocks[:2], vault_seqs[:4], pad_id, b3_map, device, dtype, batch_size=4, attn_mode="sdpa")
        with patch_qwen3_attention(model, b_map=b3_map, mode="eager", device=device, dtype=dtype):
            wt_s, wt_t = 0.0, 0
            for blk in wt2_blocks[:2]:
                one = torch.tensor([blk], dtype=torch.long, device=device)
                lg = model(input_ids=one, use_cache=False).logits[0, :-1].float()
                wt_s += float(F.cross_entropy(lg, one[0, 1:], reduction="sum").item())
                wt_t += len(blk) - 1
            vs_s, vs_t = 0.0, 0
            for seq in vault_seqs[:4]:
                one = torch.tensor([seq], dtype=torch.long, device=device)
                lg = model(input_ids=one, use_cache=False).logits[0, :-1].float()
                vs_s += float(F.cross_entropy(lg, one[0, 1:], reduction="sum").item())
                vs_t += len(seq) - 1
        wt_ref = wt_s / wt_t
        vs_ref = vs_s / vs_t
        wt_nll_diff = abs(nll_sub["wt2_nll"] - wt_ref)
        vs_nll_diff = abs(nll_sub["vault_nll"] - vs_ref)
        assert wt_nll_diff < (1e-4 if is_fp32 else 1e-2), f"WT2 NLL parity failed: {wt_nll_diff}"
        assert vs_nll_diff < (1e-4 if is_fp32 else 1e-2), f"Vault NLL parity failed: {vs_nll_diff}"

    res = {
        "status": "PASS",
        "device": str(device),
        "dtype": str(dtype).replace("torch.", ""),
        "b_eq_1_max_abs_logit_diff_vs_stock": b1_diff,
        "gqa_l13h14_sibling_max_abs_attn_diff_when_h15_b3": sib_diff,
        "gqa_l13h15_target_max_abs_attn_diff_b3": round(tgt_diff, 6),
        "gqa_group_l13h14_max_abs_attn_diff_b3": round(grp_sib_diff, 6),
        "eager_vs_sdpa_b3_read_logit_max_abs_diff": round(es_max, 7),
        "eager_vs_sdpa_b3_read_logit_mean_abs_diff": round(es_mean, 7),
        "right_pad_vs_bs1_b3_read_logit_max_abs_diff": round(pad_max, 7),
        "right_pad_vs_bs1_b3_read_logit_mean_abs_diff": round(pad_mean, 7),
        "nll_batched_sdpa_vs_bs1_eager_wt2_abs_diff": round(wt_nll_diff, 7),
        "nll_batched_sdpa_vs_bs1_eager_vault_abs_diff": round(vs_nll_diff, 7),
    }
    print(f"[PARITY PASS] {json.dumps(res)}", flush=True)
    return res


def fit_per_head_b_sequential(
    model: Any,
    tok_items_nr: list[dict[str, Any]],
    target_h_no0: dict[tuple[int, int], float],
    pad_id: int,
    device: Any,
    dtype: Any,
    batch_size: int = 32,
) -> tuple[dict[tuple[int, int], float], dict[str, Any]]:
    """Exact sequential layer-by-layer (L13 -> L24) bisection matching target mean H_no0 on not_recent TUNE items."""
    import torch

    n = len(tok_items_nr)
    order = sorted(range(n), key=lambda i: len(tok_items_nr[i]["input_ids"]))
    fitted_b: dict[tuple[int, int], float] = {}
    fit_details: dict[str, Any] = {}

    for li in SEL_LAYERS:
        layer_heads = sorted(h for (ll, h) in FIXED_22_SELECTOR_HEADS if ll == li)
        raw_tails: dict[int, list[np.ndarray]] = {h: [np.empty(0)] * n for h in layer_heads}
        cur_idxs: list[int] = []

        def _raw_cb(layer_i: int, scores_pre: Any) -> None:
            for bi, gi in enumerate(cur_idxs):
                ti = tok_items_nr[gi]["t_read"]
                sr = scores_pre[bi, :, ti, 1 : ti + 1].float().cpu().numpy().astype(np.float64)
                for hh in layer_heads:
                    raw_tails[hh][gi] = sr[hh]

        cur_map = per_head_b_to_b_map(fitted_b)
        with patch_qwen3_attention(
            model,
            b_map=cur_map,
            mode="eager",
            capture_raw_scores_cb=_raw_cb,
            raw_score_layers={li},
            device=device,
            dtype=dtype,
        ):
            with torch.inference_mode():
                for s0 in range(0, n, batch_size):
                    cur_idxs = order[s0 : s0 + batch_size]
                    bs = len(cur_idxs)
                    max_l = max(len(tok_items_nr[gi]["input_ids"]) for gi in cur_idxs)
                    inp = torch.full((bs, max_l), pad_id, dtype=torch.long, device=device)
                    att = torch.zeros((bs, max_l), dtype=torch.long, device=device)
                    for bi, gi in enumerate(cur_idxs):
                        ids = tok_items_nr[gi]["input_ids"]
                        L = len(ids)
                        inp[bi, :L] = torch.tensor(ids, dtype=torch.long, device=device)
                        att[bi, :L] = 1
                    _ = model(input_ids=inp, attention_mask=att, use_cache=False, output_attentions=False)

        for hh in layer_heads:
            sol = solve_b_for_target_entropy(raw_tails[hh], target_h_no0[(li, hh)])
            fitted_b[(li, hh)] = float(sol["b"])
            fit_details[f"L{li}H{hh}"] = {
                "b": round(float(sol["b"]), 6),
                "clamped": sol["clamped"],
                "h_before_this_layer_scale": round(float(sol["h_at_1"]), 6),
                "h_target": round(float(sol["h_target"]), 6),
                "h_pred_fp64": round(float(sol["h_pred"]), 6),
                "pred_resid": round(float(sol["resid"]), 7),
            }

    return fitted_b, fit_details


def build_p1_contrast(
    arr_a: np.ndarray,
    arr_b: np.ndarray,
    tok_items: list[dict[str, Any]],
    seed_base: int,
    label_a: str,
    label_b: str,
    is_binary_b: bool = True,
) -> dict[str, Any]:
    is_nr = np.array([not it["is_recent"] for it in tok_items], dtype=bool)
    is_mr = ~is_nr
    out: dict[str, Any] = {"arm_a": label_a, "arm_b": label_b}
    specs = [
        ("python_assign_not_recent_PRIMARY", np.array([it["layout"] == "python_assign" and (not it["is_recent"]) for it in tok_items], dtype=bool), 1),
        ("kv_log_not_recent", np.array([it["layout"] == "kv_log" and (not it["is_recent"]) for it in tok_items], dtype=bool), 2),
        ("prose_ledger_not_recent", np.array([it["layout"] == "prose_ledger" and (not it["is_recent"]) for it in tok_items], dtype=bool), 3),
        ("table_rows_not_recent", np.array([it["layout"] == "table_rows" and (not it["is_recent"]) for it in tok_items], dtype=bool), 4),
        ("all_not_recent", is_nr, 5),
        ("all_most_recent", is_mr, 6),
        ("all_1280", np.ones(len(tok_items), dtype=bool), 7),
    ]
    for name, m, off in specs:
        xa = arr_a[m].astype(np.float64)
        xb = arr_b[m].astype(np.float64)
        rec: dict[str, Any] = {
            "mean_a": round(float(xa.mean()), 6),
            "mean_b": round(float(xb.mean()), 6),
            "paired_boot": boot_ci_9875(xa - xb, seed=seed_base + off),
        }
        if is_binary_b:
            n10 = int(np.sum((xa > 0.5) & (xb < 0.5)))
            n01 = int(np.sum((xa < 0.5) & (xb > 0.5)))
            rec["mcnemar_descriptive"] = {"n10": n10, "n01": n01, "exact_p": round(exact_mcnemar_p(n10, n01), 8)}
        out[name] = rec
    return out


def build_p2_contrast(
    hits_a: dict[int, np.ndarray],
    hits_b: dict[int, np.ndarray],
    tok_items: list[dict[str, Any]],
    seed_base: int,
    label_a: str,
    label_b: str,
) -> dict[str, Any]:
    """3-seed problem-clustered paired bootstrap (seeds averaged per problem first!) + 3-seed paired t."""
    is_nr = np.array([not it["is_recent"] for it in tok_items], dtype=bool)
    is_mr = ~is_nr
    out: dict[str, Any] = {"arm_a": label_a, "arm_b": label_b, "seeds": list(SEEDS_3)}
    specs = [
        ("python_assign_not_recent_PRIMARY", np.array([it["layout"] == "python_assign" and (not it["is_recent"]) for it in tok_items], dtype=bool), 1),
        ("kv_log_not_recent", np.array([it["layout"] == "kv_log" and (not it["is_recent"]) for it in tok_items], dtype=bool), 2),
        ("prose_ledger_not_recent", np.array([it["layout"] == "prose_ledger" and (not it["is_recent"]) for it in tok_items], dtype=bool), 3),
        ("table_rows_not_recent", np.array([it["layout"] == "table_rows" and (not it["is_recent"]) for it in tok_items], dtype=bool), 4),
        ("all_not_recent", is_nr, 5),
        ("all_most_recent", is_mr, 6),
        ("all_1280", np.ones(len(tok_items), dtype=bool), 7),
    ]
    for name, m, off in specs:
        per_s_diffs = [hits_a[s][m].astype(np.float64) - hits_b[s][m].astype(np.float64) for s in SEEDS_3]
        prob_mean_diff = np.mean(per_s_diffs, axis=0)
        mean_a_s = [float(hits_a[s][m].mean()) for s in SEEDS_3]
        mean_b_s = [float(hits_b[s][m].mean()) for s in SEEDS_3]
        n10_tot = sum(int(np.sum((hits_a[s][m] == 1) & (hits_b[s][m] == 0))) for s in SEEDS_3)
        n01_tot = sum(int(np.sum((hits_a[s][m] == 0) & (hits_b[s][m] == 1))) for s in SEEDS_3)
        out[name] = {
            "mean_a_3seed": round(float(np.mean(mean_a_s)), 6),
            "mean_a_per_seed": [round(x, 6) for x in mean_a_s],
            "mean_b_3seed": round(float(np.mean(mean_b_s)), 6),
            "mean_b_per_seed": [round(x, 6) for x in mean_b_s],
            "pooled_primary_problem_clustered_boot": boot_ci_9875(prob_mean_diff, seed=seed_base + off),
            "seed_paired_t": paired_seed_t_9875([float(d.mean()) for d in per_s_diffs]),
            "per_seed_paired_boot": {
                f"s{s}": boot_ci_9875(per_s_diffs[si], seed=seed_base + 50 * (si + 1) + off)
                for si, s in enumerate(SEEDS_3)
            },
            "raw_3n_mcnemar_descriptive_only": {
                "n10": n10_tot,
                "n01": n01_tot,
                "exact_p": round(exact_mcnemar_p(n10_tot, n01_tot), 8),
            },
        }
    return out


def check_privacy_and_write(report: dict[str, Any], out_p: Path) -> str:
    txt = json.dumps(report, indent=2) + "\n"
    for bad in ("/Users/", "/home/", "skypanther", "benjamin"):
        assert bad not in txt, f"Privacy check failed on {bad!r}"
    assert not re.search(r"hf_[A-Za-z0-9]{16,}", txt), "Privacy check failed on HF token"
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(txt, encoding="utf-8")
    return base_mod.sha256_file(out_p)


def setup_device_dtype(device_str: str, dtype_str: str, cpu_threads: int) -> tuple[Any, Any, dict[str, Any]]:
    import torch
    import transformers

    if device_str == "cpu":
        torch.set_num_threads(cpu_threads)
        device = torch.device("cpu")
        hw = f"CPU ({cpu_threads} threads)"
        tf32_m = None
        tf32_c = None
    else:
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        assert not torch.backends.cuda.matmul.allow_tf32
        assert not torch.backends.cudnn.allow_tf32
        device = torch.device(device_str)
        hw = torch.cuda.get_device_name(device)
        tf32_m = False
        tf32_c = False

    dtype = torch.float32 if dtype_str == "fp32" else torch.bfloat16
    base_rev = "unknown"
    hub_ref = Path.home() / ".cache" / "huggingface" / "hub" / "models--Qwen--Qwen3-0.6B-Base" / "refs" / "main"
    if hub_ref.exists():
        base_rev = hub_ref.read_text(encoding="utf-8").strip()

    meta = {
        "hardware": hw,
        "device": str(device),
        "dtype": dtype_str,
        "tf32_matmul": tf32_m,
        "tf32_cudnn": tf32_c,
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "base_model_hf_id": base_mod.MODEL_ID,
        "base_model_revision": base_rev,
    }
    return device, dtype, meta


def mode_self_test() -> None:
    base_sha = base_mod.sha256_file(Path(base_mod.__file__))
    assert base_sha == EXPECTED_BASE_SCRIPT_SHA, f"Base SHA mismatch: {base_sha}"
    assert len(FIXED_22_SELECTOR_HEADS) == 22 and len(FIXED_22_SET) == 22
    assert len(KV_GROUPS_20) == 20, len(KV_GROUPS_20)
    assert len(GROUP_40_HEADS) == 40, len(GROUP_40_HEADS)
    assert sum(SEL_LAYER_COUNTS.values()) == 22

    draws = make_control_draws()
    assert len(draws) == 5
    partner_counts = [sum(1 for (l, h) in d if (l, h ^ 1) in FIXED_22_SET) for d in draws]
    # Determinism check
    assert draws == make_control_draws()

    # Disjointness across ALL 9 datasets
    ds_info = verify_all_datasets_disjoint()
    assert ds_info["cool_p1_tune"]["n"] == 400
    assert ds_info["cool_p1_confirm"]["n"] == 1280
    assert ds_info["cool_p2_tune"]["n"] == 400
    assert ds_info["cool_p2_confirm"]["n"] == 1280

    # Student-t df=2 exact check
    t95 = t_crit_df2(0.05)
    t9875 = t_crit_df2(0.0125)
    assert abs(t95 - 4.302652729911275) < 1e-9
    cdf_t9875 = 0.5 + t9875 / (2.0 * math.sqrt(2.0 + t9875 * t9875))
    assert abs(cdf_t9875 - 0.99375) < 1e-12

    # Bisection synthetic accuracy check
    rng = np.random.default_rng(12345)
    tails = [rng.normal(size=rng.integers(20, 55)) for _ in range(100)]
    for true_b in (0.25, 0.72, 1.0, 1.43, 3.7, 9.5):
        th = entropy_tail_fp64(tails, true_b)
        sol = solve_b_for_target_entropy(tails, th)
        assert sol["clamped"] is None and abs(sol["b"] - true_b) < 1e-6 and abs(sol["resid"]) < 1e-9

    # b* tie-breaker check
    fake_tune = {b_key(b): {"py_nr_vocab_top1": 0.2, "py_nr_digit_prob_ans": 0.1} for b in TUNE_B_CANDIDATES}
    fake_tune[b_key(2.0)] = {"py_nr_vocab_top1": 0.3, "py_nr_digit_prob_ans": 0.25}
    fake_tune[b_key(4.0)] = {"py_nr_vocab_top1": 0.3, "py_nr_digit_prob_ans": 0.25}
    bs_sel, _ = select_b_star(fake_tune)
    assert bs_sel == 2.0, bs_sel  # smaller |log(b)| wins exact tie
    fake_tune[b_key(4.0)]["py_nr_digit_prob_ans"] = 0.28
    bs_sel2, _ = select_b_star(fake_tune)
    assert bs_sel2 == 4.0, bs_sel2

    # Verdict logic
    assert decide_part1_verdict(True, True, 2.0) == "SHARPENING_IMPROVES_LOOKUP_BY_ITSELF"
    assert decide_part1_verdict(True, True, 0.5) == "WARMING_IMPROVES_LOOKUP_BY_ITSELF_B_LT_1"
    assert decide_part1_verdict(True, False, 2.0) == "NON_SPECIFIC_SCALING_CONTROL_NOT_BEATEN"
    assert decide_part1_verdict(False, True, 2.0) == "SHARPENING_DOES_NOT_IMPROVE_LOOKUP"
    assert decide_part2_verdict(True, True, True) == "TRAINED_GAIN_RUNS_THROUGH_SHARPNESS"
    assert decide_part2_verdict(True, True, False) == "PARTIAL_SHARPNESS_MEDIATION"
    assert decide_part2_verdict(False, False, False) == "TRAINING_CHANGED_AIM_NOT_ONLY_SHARPNESS"
    assert decide_part2_verdict(True, False, False) == "MIXED_PART2_MEDIATION"

    # Bootstrap 98.75% wider than 95%
    bc = boot_ci_9875(rng.normal(0.1, 0.3, size=160), seed=42)
    assert bc["ci9875_bonf"][0] <= bc["ci95"][0] and bc["ci9875_bonf"][1] >= bc["ci95"][1]

    print(
        f"[SELF_TEST PASS] base_sha={base_sha[:12]} | 9 datasets 0 overlap | "
        f"p1_tune={ds_info['cool_p1_tune']['prompts_sha256'][:12]} "
        f"p1_conf={ds_info['cool_p1_confirm']['prompts_sha256'][:12]} "
        f"p2_tune={ds_info['cool_p2_tune']['prompts_sha256'][:12]} "
        f"p2_conf={ds_info['cool_p2_confirm']['prompts_sha256'][:12]} | "
        f"22 heads / 20 KV groups / 40 GROUP heads | 5 control draws partner_cnts={partner_counts} | "
        f"t9875_df2={t9875:.6f} | bisection/tie-break/verdicts OK",
        flush=True,
    )


def mode_parity_test(args: argparse.Namespace) -> None:
    from transformers import AutoModelForCausalLM, AutoTokenizer

    device, dtype, meta = setup_device_dtype(args.device, args.dtype, args.cpu_threads)
    tok = AutoTokenizer.from_pretrained(base_mod.MODEL_ID, local_files_only=args.local_files_only)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    model = AutoModelForCausalLM.from_pretrained(base_mod.MODEL_ID, dtype=dtype, attn_implementation="eager", local_files_only=args.local_files_only).to(device)
    model.eval()
    items = base_mod.generate_lookup_dataset(seed=SEED_P1_TUNE, n_per_cell=2)
    tok_items, _ = base_mod.tokenize_and_locate(items, tok)
    enrich_tok_items(tok_items)
    wt2_blocks, vault_seqs = load_wt2_and_vault(tok, Path(args.wikitext2_json), Path(args.vault_jsonl))
    run_parity_checks(model, tok_items, wt2_blocks, vault_seqs, pad_id, device, dtype)
    print(f"[PARITY_TEST_DONE] env={meta}", flush=True)


def mode_part1(args: argparse.Namespace) -> None:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    t_all = time.time()
    script_sha = base_mod.sha256_file(Path(__file__))
    base_sha = base_mod.sha256_file(Path(base_mod.__file__))
    assert base_sha == EXPECTED_BASE_SCRIPT_SHA
    ds_info = verify_all_datasets_disjoint()
    device, dtype, env_meta = setup_device_dtype(args.device, args.dtype, args.cpu_threads)
    out_p = Path(args.out_json)
    cache_dir = Path(args.cache_dir) if args.cache_dir else out_p.parent / "cool_uncool_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)

    tok = AutoTokenizer.from_pretrained(base_mod.MODEL_ID, local_files_only=args.local_files_only)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    assert pad_id is not None

    wt2_blocks, vault_seqs = load_wt2_and_vault(tok, Path(args.wikitext2_json), Path(args.vault_jsonl))
    model = AutoModelForCausalLM.from_pretrained(
        base_mod.MODEL_ID, dtype=dtype, attn_implementation="eager", local_files_only=args.local_files_only
    ).to(device)
    model.eval()

    control_draws = make_control_draws()

    if args.nll_mode == "only":
        assert out_p.exists(), f"--nll-mode only requires existing Part 1 JSON at {out_p}"
        report = json.loads(out_p.read_text(encoding="utf-8"))
        b_star = float(report["part1_tune"]["selection"]["b_star"])
        tune_items = base_mod.generate_lookup_dataset(seed=SEED_P1_TUNE, n_per_cell=N_PER_CELL_P1_TUNE)
        tok_tune, _ = base_mod.tokenize_and_locate(tune_items, tok)
        enrich_tok_items(tok_tune)
        nll_parity = run_parity_checks(model, tok_tune, wt2_blocks, vault_seqs, pad_id, device, dtype)
    else:
        tune_items = base_mod.generate_lookup_dataset(seed=SEED_P1_TUNE, n_per_cell=N_PER_CELL_P1_TUNE)
        tok_tune, digit_id_list = base_mod.tokenize_and_locate(tune_items, tok)
        enrich_tok_items(tok_tune)

        conf_items = base_mod.generate_lookup_dataset(seed=SEED_P1_CONFIRM, n_per_cell=N_PER_CELL_P1_CONFIRM)
        tok_conf, digit_id_list_c = base_mod.tokenize_and_locate(conf_items, tok)
        assert digit_id_list == digit_id_list_c
        enrich_tok_items(tok_conf)

        # 1. Parity check BEFORE scoring
        parity = run_parity_checks(model, tok_tune, wt2_blocks, vault_seqs, pad_id, device, dtype)

        # 2. TUNE (N=400, seed=20261210): full b curve
        print(f"[P1 TUNE] N={len(tok_tune)} seed={SEED_P1_TUNE} b_curve={TUNE_B_CURVE_ALL} ({args.device}/{args.dtype})", flush=True)
        tune_rows: dict[str, Any] = {}
        py_nr_t = np.array([it["layout"] == "python_assign" and (not it["is_recent"]) for it in tok_tune], dtype=bool)
        for bi_idx, bv in enumerate(TUNE_B_CURVE_ALL):
            ts = time.time()
            bm = {} if bv == 1.0 else heads_to_b_map(FIXED_22_SELECTOR_HEADS, bv)
            r = eval_lookup_intervention(model, tok_tune, digit_id_list, pad_id, bm, device, dtype, batch_size=args.batch_size)
            sm = summarize_lookup_row(r, tok_tune, digit_id_list, boot_seed=SEED_P1_TUNE + bi_idx * 200)
            py_acc = float(r["hit_vocab"][py_nr_t].mean())
            py_prob = float(r["digit_prob_ans"][py_nr_t].mean())
            tune_rows[b_key(bv)] = {
                "b": bv,
                "is_candidate": bv in TUNE_B_CANDIDATES,
                "py_nr_vocab_top1": round(py_acc, 6),
                "py_nr_digit_prob_ans": round(py_prob, 6),
                "kv_nr_vocab_top1": sm["by_layout"]["kv_log"]["not_recent"]["vocab_top1"]["mean"],
                "prose_nr_vocab_top1": sm["by_layout"]["prose_ledger"]["not_recent"]["vocab_top1"]["mean"],
                "table_nr_vocab_top1": sm["by_layout"]["table_rows"]["not_recent"]["vocab_top1"]["mean"],
                "all_nr_vocab_top1": sm["overall"]["not_recent"]["vocab_top1"]["mean"],
                "all_mr_vocab_top1": sm["overall"]["most_recent"]["vocab_top1"]["mean"],
                "all_400_vocab_top1": sm["overall"]["all"]["vocab_top1"]["mean"],
                "fixed22_mean_not_recent": sm["fixed22_mean_not_recent"],
                "fixed22_mean_python_assign_not_recent": sm["fixed22_mean_python_assign_not_recent"],
                "error_types_py_nr": sm["error_types_not_recent_by_layout"]["python_assign"]["vocab_top1_rates"],
                "error_types_all_nr": sm["error_types_not_recent_all"]["vocab_top1_rates"],
                "elapsed_sec": round(time.time() - ts, 2),
            }
            print(
                f"  [TUNE b={bv:<4g}] py_nr={py_acc:.4f} (p_ans={py_prob:.4f}) "
                f"kv_nr={tune_rows[b_key(bv)]['kv_nr_vocab_top1']:.4f} "
                f"prose_nr={tune_rows[b_key(bv)]['prose_nr_vocab_top1']:.4f} "
                f"all_nr={tune_rows[b_key(bv)]['all_nr_vocab_top1']:.4f} "
                f"f22_H={sm['fixed22_mean_not_recent']['h_no0']:.3f} "
                f"f22_pp={sm['fixed22_mean_not_recent']['p_prev']:.3f} "
                f"f22_aim={sm['fixed22_mean_not_recent']['aim_exact_pos']:.3f} ({time.time()-ts:.1f}s)",
                flush=True,
            )

        b_star, sel_meta = select_b_star(tune_rows, TUNE_B_CANDIDATES)
        b_star_gt1, sel_meta_gt1 = select_b_star(tune_rows, (1.5, 2.0, 3.0, 4.0, 8.0))
        sel_meta["descriptive_best_cooling_gt1"] = sel_meta_gt1
        print(f"[P1 TUNE LOCKED] b*={b_star} (py_nr={sel_meta['selected_py_nr_vocab_top1']:.4f}, tied={sel_meta['tied_on_top1_acc']})", flush=True)

        # 3. CONFIRM (N=1,280, seed=20261211, scored ONCE)
        print(f"[P1 CONFIRM] N={len(tok_conf)} seed={SEED_P1_CONFIRM} b*={b_star} ({args.device}/{args.dtype})", flush=True)
        conf_specs: list[tuple[str, dict[int, np.ndarray], str]] = [
            ("as_is", {}, "untouched Qwen3-0.6B-Base (b=1.0)"),
            ("cool_bstar", heads_to_b_map(FIXED_22_SELECTOR_HEADS, b_star), f"b*={b_star} on fixed 22 selector heads"),
            ("warm_0p5", heads_to_b_map(FIXED_22_SELECTOR_HEADS, WARM_B), f"b={WARM_B} on fixed 22 selector heads"),
            ("group_bstar", heads_to_b_map(GROUP_40_HEADS, b_star), f"b*={b_star} on fixed 22 + 18 KV partners (40 Q heads, 20 KV groups)"),
        ]
        for di, dh in enumerate(control_draws):
            conf_specs.append((f"control_draw{di}", heads_to_b_map(dh, b_star), f"b*={b_star} on layer-matched random non-selector draw {di}"))

        conf_raw: dict[str, dict[str, Any]] = {}
        conf_summaries: dict[str, Any] = {}
        for ri, (rname, bm, rdesc) in enumerate(conf_specs):
            ts = time.time()
            rr = eval_lookup_intervention(model, tok_conf, digit_id_list, pad_id, bm, device, dtype, batch_size=args.batch_size)
            sm = summarize_lookup_row(rr, tok_conf, digit_id_list, boot_seed=BOOT_SEED_P1 + (ri + 1) * 500)
            sm["description"] = rdesc
            sm["elapsed_sec"] = round(time.time() - ts, 2)
            conf_raw[rname] = rr
            conf_summaries[rname] = sm
            print(
                f"  [CONFIRM {rname:<14}] py_nr={sm['by_layout']['python_assign']['not_recent']['vocab_top1']['mean']:.4f} "
                f"kv_nr={sm['by_layout']['kv_log']['not_recent']['vocab_top1']['mean']:.4f} "
                f"prose_nr={sm['by_layout']['prose_ledger']['not_recent']['vocab_top1']['mean']:.4f} "
                f"all_nr={sm['overall']['not_recent']['vocab_top1']['mean']:.4f} "
                f"f22_H={sm['fixed22_mean_not_recent']['h_no0']:.3f} "
                f"f22_pp={sm['fixed22_mean_not_recent']['p_prev']:.3f} "
                f"f22_aim={sm['fixed22_mean_not_recent']['aim_exact_pos']:.3f} "
                f"({time.time()-ts:.1f}s)",
                flush=True,
            )

        # Pooled CONTROL mean per item across the 5 layer-matched draws
        ctrl_hit_mean = np.mean([conf_raw[f"control_draw{d}"]["hit_vocab"].astype(np.float64) for d in range(N_CONTROL_DRAWS)], axis=0)
        py_nr_c = np.array([it["layout"] == "python_assign" and (not it["is_recent"]) for it in tok_conf], dtype=bool)
        is_nr_c = np.array([not it["is_recent"] for it in tok_conf], dtype=bool)
        conf_summaries["control_5draw_pooled"] = {
            "description": f"Item-wise mean of {N_CONTROL_DRAWS} layer-matched random 22 non-selector head draws at b*={b_star}",
            "per_draw_py_nr": [conf_summaries[f"control_draw{d}"]["by_layout"]["python_assign"]["not_recent"]["vocab_top1"]["mean"] for d in range(N_CONTROL_DRAWS)],
            "py_nr_vocab_top1": boot_ci_9875(ctrl_hit_mean[py_nr_c], seed=BOOT_SEED_P1 + 7001),
            "all_nr_vocab_top1": boot_ci_9875(ctrl_hit_mean[is_nr_c], seed=BOOT_SEED_P1 + 7002),
            "all_1280_vocab_top1": boot_ci_9875(ctrl_hit_mean, seed=BOOT_SEED_P1 + 7003),
            "by_layout_not_recent_mean": {
                lay: round(float(np.mean([conf_summaries[f"control_draw{d}"]["by_layout"][lay]["not_recent"]["vocab_top1"]["mean"] for d in range(N_CONTROL_DRAWS)])), 6)
                for lay in base_mod.LAYOUTS
            },
            "draws_heads": {
                f"draw{d}": {
                    "heads": [f"L{l}H{h}" for (l, h) in control_draws[d]],
                    "n_kv_partners_of_selectors": sum(1 for (l, h) in control_draws[d] if (l, h ^ 1) in FIXED_22_SET),
                }
                for d in range(N_CONTROL_DRAWS)
            },
        }

        contrasts = {
            "PRIMARY_1_cool_minus_as_is": build_p1_contrast(
                conf_raw["cool_bstar"]["hit_vocab"], conf_raw["as_is"]["hit_vocab"], tok_conf, BOOT_SEED_P1 + 10000, f"cool(b*={b_star})", "as_is", True
            ),
            "PRIMARY_2_cool_minus_control": build_p1_contrast(
                conf_raw["cool_bstar"]["hit_vocab"], ctrl_hit_mean, tok_conf, BOOT_SEED_P1 + 20000, f"cool(b*={b_star})", "control_5draw_mean", False
            ),
            "secondary_warm_minus_as_is": build_p1_contrast(
                conf_raw["warm_0p5"]["hit_vocab"], conf_raw["as_is"]["hit_vocab"], tok_conf, BOOT_SEED_P1 + 30000, "warm(b=0.5)", "as_is", True
            ),
            "secondary_group_minus_as_is": build_p1_contrast(
                conf_raw["group_bstar"]["hit_vocab"], conf_raw["as_is"]["hit_vocab"], tok_conf, BOOT_SEED_P1 + 40000, f"group_40h(b*={b_star})", "as_is", True
            ),
            "secondary_group_minus_cool": build_p1_contrast(
                conf_raw["group_bstar"]["hit_vocab"], conf_raw["cool_bstar"]["hit_vocab"], tok_conf, BOOT_SEED_P1 + 50000, f"group_40h(b*={b_star})", f"cool_22h(b*={b_star})", True
            ),
            "descriptive_cool_minus_each_control_draw": {
                f"draw{d}": build_p1_contrast(
                    conf_raw["cool_bstar"]["hit_vocab"], conf_raw[f"control_draw{d}"]["hit_vocab"], tok_conf, BOOT_SEED_P1 + 60000 + d * 100, f"cool(b*={b_star})", f"control_draw{d}", True
                )["python_assign_not_recent_PRIMARY"]
                for d in range(N_CONTROL_DRAWS)
            },
        }

        c1_b = contrasts["PRIMARY_1_cool_minus_as_is"]["python_assign_not_recent_PRIMARY"]["paired_boot"]
        c2_b = contrasts["PRIMARY_2_cool_minus_control"]["python_assign_not_recent_PRIMARY"]["paired_boot"]
        c1_gt0 = bool(c1_b["ci9875_bonf_gt_0"])
        c2_gt0 = bool(c2_b["ci9875_bonf_gt_0"])
        p1_verdict = decide_part1_verdict(c1_gt0, c2_gt0, b_star)

        report = {
            "status": "COOL_UNCOOL_PART1_LOOKUP_DONE_NLL_PENDING" if args.nll_mode == "skip" else "COOL_UNCOOL_PART1_IN_PROGRESS",
            "authority_ref": "Author's Reply (2026-12-05 ~21:20 PT), Point 3: COOL / UN-COOL Part 1 (untouched Qwen3-0.6B-Base)",
            "zero_text_stored": True,
            "script_sha256": script_sha,
            "generator_base_script_sha256": base_sha,
            "lookup_runtime_env": {**env_meta, "attn_implementation": "eager", "batch_size": args.batch_size},
            "parity_checks": parity,
            "datasets_disjoint_all_9": ds_info,
            "fixed_22_selector_heads_from_a9a921f": [f"L{l}H{h}" for (l, h) in FIXED_22_SELECTOR_HEADS],
            "group_40_heads": [f"L{l}H{h}" for (l, h) in GROUP_40_HEADS],
            "kv_groups_20": [f"L{l}_kv{kv}" for (l, kv) in KV_GROUPS_20],
            "preregistered_part1_reading": {
                "verdict": p1_verdict,
                "b_star": b_star,
                "contrast_1_cool_minus_as_is_py_nr_bonf9875_gt_0": c1_gt0,
                "contrast_1_cool_minus_as_is_py_nr": c1_b,
                "contrast_2_cool_minus_control_py_nr_bonf9875_gt_0": c2_gt0,
                "contrast_2_cool_minus_control_py_nr": c2_b,
                "as_is_fixed22_mean_aim_exact_pos_all_nr": conf_summaries["as_is"]["fixed22_mean_not_recent"]["aim_exact_pos"],
                "as_is_fixed22_mean_aim_exact_pos_py_nr": conf_summaries["as_is"]["fixed22_mean_python_assign_not_recent"]["aim_exact_pos"],
                "as_is_fixed22_mean_aim_stale_pos_py_nr": conf_summaries["as_is"]["fixed22_mean_python_assign_not_recent"]["aim_stale_pos"],
                "as_is_fixed22_mean_aim_rec_pos_py_nr": conf_summaries["as_is"]["fixed22_mean_python_assign_not_recent"]["aim_rec_pos"],
                "bonferroni_note": "4 primary contrasts across Parts 1 & 2 -> two-sided 98.75% CI [0.00625, 0.99375], 10,000 paired bootstrap resamples.",
            },
            "part1_tune": {"seed": SEED_P1_TUNE, "n": len(tok_tune), "selection": sel_meta, "b_curve": tune_rows},
            "part1_confirm": {"seed": SEED_P1_CONFIRM, "n": len(tok_conf), "rows": conf_summaries, "contrasts": contrasts},
            "part1_nll_wt2_and_vault": None,
            "lookup_elapsed_sec": round(time.time() - t_all, 2),
        }
        sha_mid = check_privacy_and_write(report, out_p)
        print(
            f"[P1 LOOKUP SAVED] verdict={p1_verdict} | b*={b_star} | "
            f"C1(cool-asis)={c1_b['mean']:+.5f} bonf9875={c1_b['ci9875_bonf']} | "
            f"C2(cool-ctrl)={c2_b['mean']:+.5f} bonf9875={c2_b['ci9875_bonf']} | "
            f"elapsed={report['lookup_elapsed_sec']:.1f}s | sha={sha_mid[:12]}",
            flush=True,
        )
        nll_parity = parity

    if args.nll_mode in ("full", "only"):
        nll_specs: list[tuple[str, dict[int, np.ndarray]]] = [
            ("as_is", {}),
            ("cool_bstar", heads_to_b_map(FIXED_22_SELECTOR_HEADS, b_star)),
            ("warm_0p5", heads_to_b_map(FIXED_22_SELECTOR_HEADS, WARM_B)),
            ("group_bstar", heads_to_b_map(GROUP_40_HEADS, b_star)),
        ]
        for di, dh in enumerate(control_draws):
            nll_specs.append((f"control_draw{di}", heads_to_b_map(dh, b_star)))

        tag_env = f"{args.device.replace(':', '_')}_{args.dtype}"
        nll_raw: dict[str, dict[str, Any]] = {}
        cross_device_checks: dict[str, Any] = {}
        t_nll = time.time()
        for rname, bm in nll_specs:
            cp = cache_dir / f"p1_nll_{tag_env}_{rname}.json"
            if cp.exists() and not args.overwrite_nll_cache:
                nll_raw[rname] = json.loads(cp.read_text(encoding="utf-8"))
                print(f"  [P1 NLL CACHED {rname:<14}] wt2={nll_raw[rname]['wt2_nll']:.5f} vault={nll_raw[rname]['vault_nll']:.5f}", flush=True)
            else:
                res_n = eval_wt2_and_vault_nll(
                    model, wt2_blocks, vault_seqs, pad_id, bm, device, dtype, batch_size=args.nll_batch_size, attn_mode="sdpa"
                )
                cp.write_text(json.dumps(res_n), encoding="utf-8")
                nll_raw[rname] = res_n
                print(
                    f"  [P1 NLL {rname:<14}] wt2={res_n['wt2_nll']:.5f} vault={res_n['vault_nll']:.5f} "
                    f"({res_n['elapsed_sec']:.1f}s, {tag_env})",
                    flush=True,
                )
            # If running on CUDA fp32 and a prior CPU fp32 cache exists, log cross-device parity!
            if args.device != "cpu" and args.dtype == "fp32":
                cpu_cp = cache_dir / f"p1_nll_cpu_fp32_{rname}.json"
                if cpu_cp.exists():
                    cr = json.loads(cpu_cp.read_text(encoding="utf-8"))
                    cross_device_checks[rname] = {
                        "cpu_wt2": cr["wt2_nll"],
                        "gpu_wt2": nll_raw[rname]["wt2_nll"],
                        "abs_diff_wt2": round(abs(cr["wt2_nll"] - nll_raw[rname]["wt2_nll"]), 7),
                        "cpu_vault": cr["vault_nll"],
                        "gpu_vault": nll_raw[rname]["vault_nll"],
                        "abs_diff_vault": round(abs(cr["vault_nll"] - nll_raw[rname]["vault_nll"]), 7),
                    }

        base_wt = np.array(nll_raw["as_is"]["wt2_blk_nlls"], dtype=np.float64)
        base_va = np.array(nll_raw["as_is"]["vault_item_nlls"], dtype=np.float64)
        nll_summary: dict[str, Any] = {}
        for ri, (rname, _) in enumerate(nll_specs):
            rw = np.array(nll_raw[rname]["wt2_blk_nlls"], dtype=np.float64)
            rv = np.array(nll_raw[rname]["vault_item_nlls"], dtype=np.float64)
            entry = {
                "wt2_nll": nll_raw[rname]["wt2_nll"],
                "delta_wt2_vs_as_is": round(nll_raw[rname]["wt2_nll"] - nll_raw["as_is"]["wt2_nll"], 6),
                "vault_nll": nll_raw[rname]["vault_nll"],
                "delta_vault_vs_as_is": round(nll_raw[rname]["vault_nll"] - nll_raw["as_is"]["vault_nll"], 6),
                "elapsed_sec": nll_raw[rname]["elapsed_sec"],
            }
            if rname != "as_is":
                entry["wt2_block_diff_boot"] = boot_ci_9875(rw - base_wt, seed=BOOT_SEED_P1 + 80000 + ri * 10)
                entry["vault_item_diff_boot"] = boot_ci_9875(rv - base_va, seed=BOOT_SEED_P1 + 80005 + ri * 10)
            nll_summary[rname] = entry

        ctrl_wt_m = float(np.mean([nll_raw[f"control_draw{d}"]["wt2_nll"] for d in range(N_CONTROL_DRAWS)]))
        ctrl_va_m = float(np.mean([nll_raw[f"control_draw{d}"]["vault_nll"] for d in range(N_CONTROL_DRAWS)]))
        nll_summary["control_5draw_pooled"] = {
            "wt2_nll_mean": round(ctrl_wt_m, 6),
            "delta_wt2_vs_as_is": round(ctrl_wt_m - nll_raw["as_is"]["wt2_nll"], 6),
            "vault_nll_mean": round(ctrl_va_m, 6),
            "delta_vault_vs_as_is": round(ctrl_va_m - nll_raw["as_is"]["vault_nll"], 6),
        }

        pk_a = round(torch.cuda.max_memory_allocated(device) / (1024 ** 3), 4) if device.type == "cuda" else None
        pk_r = round(torch.cuda.max_memory_reserved(device) / (1024 ** 3), 4) if device.type == "cuda" else None
        report["status"] = "COOL_UNCOOL_PART1_COMPLETE"
        report["part1_nll_wt2_and_vault"] = {
            "runtime_env": {
                **env_meta,
                "attn_implementation": "sdpa",
                "batch_size": args.nll_batch_size,
                "peak_cuda_mem_allocated_gib": pk_a,
                "peak_cuda_mem_reserved_gib": pk_r,
                "nll_elapsed_sec": round(time.time() - t_nll, 2),
            },
            "parity_checks": nll_parity,
            "wt2_n_blocks": len(wt2_blocks),
            "wt2_n_tokens": nll_raw["as_is"]["wt2_n_tokens"],
            "vault_n_items": len(vault_seqs),
            "vault_n_tokens": nll_raw["as_is"]["vault_n_tokens"],
            "rows": nll_summary,
            "cross_device_cpu_vs_gpu_fp32_parity": cross_device_checks if cross_device_checks else None,
        }
        sha_fin = check_privacy_and_write(report, out_p)
        print(f"[P1 COMPLETE] sha={sha_fin[:12]} | total_nll_sec={time.time()-t_nll:.1f}s", flush=True)


def mode_part2(args: argparse.Namespace) -> None:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    t_all = time.time()
    script_sha = base_mod.sha256_file(Path(__file__))
    base_sha = base_mod.sha256_file(Path(base_mod.__file__))
    assert base_sha == EXPECTED_BASE_SCRIPT_SHA
    ds_info = verify_all_datasets_disjoint()
    device, dtype, env_meta = setup_device_dtype(args.device, args.dtype, args.cpu_threads)

    p1_report = None
    if args.part1_json:
        p1_report = json.loads(Path(args.part1_json).read_text(encoding="utf-8"))
        b_star = float(p1_report["part1_tune"]["selection"]["b_star"])
    else:
        assert args.b_star is not None, "Provide --part1-json or --b-star"
        b_star = float(args.b_star)

    ckpt_dir = Path(args.stepb_ckpt_dir)
    for arm in ("a", "b_prime"):
        for sd in SEEDS_3:
            cp = ckpt_dir / f"live_sync_{arm}_s{sd}_bf16_state_dict.pt"
            assert cp.exists(), f"Missing Step B checkpoint: {cp.name}"

    tok = AutoTokenizer.from_pretrained(base_mod.MODEL_ID, local_files_only=args.local_files_only)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    assert pad_id is not None

    tune_items = base_mod.generate_lookup_dataset(seed=SEED_P2_TUNE, n_per_cell=N_PER_CELL_P2_TUNE)
    tok_tune, digit_id_list = base_mod.tokenize_and_locate(tune_items, tok)
    enrich_tok_items(tok_tune)
    tok_tune_nr = [it for it in tok_tune if not it["is_recent"]]
    assert len(tok_tune_nr) == 200
    py_in_tnr = np.array([it["layout"] == "python_assign" for it in tok_tune_nr], dtype=bool)

    conf_items = base_mod.generate_lookup_dataset(seed=SEED_P2_CONFIRM, n_per_cell=N_PER_CELL_P2_CONFIRM)
    tok_conf, digit_id_list_c = base_mod.tokenize_and_locate(conf_items, tok)
    assert digit_id_list == digit_id_list_c
    enrich_tok_items(tok_conf)
    is_nr_c = np.array([not it["is_recent"] for it in tok_conf], dtype=bool)
    py_nr_c = np.array([it["layout"] == "python_assign" and (not it["is_recent"]) for it in tok_conf], dtype=bool)

    wt2_blocks, vault_seqs = load_wt2_and_vault(tok, Path(args.wikitext2_json), Path(args.vault_jsonl))
    model = AutoModelForCausalLM.from_pretrained(
        base_mod.MODEL_ID, dtype=dtype, attn_implementation="eager", local_files_only=args.local_files_only
    ).to(device)
    model.eval()

    def _load_ckpt(arm: str, sd: int) -> str:
        cp = ckpt_dir / f"live_sync_{arm}_s{sd}_bf16_state_dict.pt"
        st = torch.load(cp, map_location="cpu", weights_only=True)
        model.load_state_dict(st, strict=True)
        del st
        model.to(device=device, dtype=dtype)
        model.eval()
        return cp.name

    parity_a101 = None
    bstar_map = heads_to_b_map(FIXED_22_SELECTOR_HEADS, b_star)

    row_names = ("a_as_is", "a_cool_bstar", "a_cool_matched", "bprime_as_is", "bprime_cool_bstar", "bprime_uncool_matched")
    hits: dict[str, dict[int, np.ndarray]] = {rn: {} for rn in row_names}
    per_head_aim_py: dict[str, dict[int, np.ndarray]] = {rn: {} for rn in row_names}
    per_head_aim_nr: dict[str, dict[int, np.ndarray]] = {rn: {} for rn in row_names}
    per_head_h_nr: dict[str, dict[int, np.ndarray]] = {rn: {} for rn in row_names}
    per_head_pp_nr: dict[str, dict[int, np.ndarray]] = {rn: {} for rn in row_names}
    nll_per_seed: dict[str, dict[int, dict[str, Any]]] = {rn: {} for rn in row_names}
    confirm_per_seed: dict[str, Any] = {}
    fitting_per_seed: dict[str, Any] = {}

    for sd in SEEDS_3:
        print(f"\n=== [P2 SEED {sd}] Fitting per-head entropy matching on TUNE (N_nr=200, seed={SEED_P2_TUNE}) ===", flush=True)
        # 1. Measure b_prime untouched H_no0 on TUNE_nr
        _load_ckpt("b_prime", sd)
        tb = eval_lookup_intervention(model, tok_tune_nr, digit_id_list, pad_id, {}, device, dtype, batch_size=args.batch_size)
        h_target_bp = {(l, h): float(tb["h_no0_stable"][:, SEL_LAYER_TO_IDX[l], h].mean()) for (l, h) in FIXED_22_SELECTOR_HEADS}
        h_target_bp_py = {(l, h): float(tb["h_no0_stable"][py_in_tnr, SEL_LAYER_TO_IDX[l], h].mean()) for (l, h) in FIXED_22_SELECTOR_HEADS}

        # 2. Measure a untouched H_no0 on TUNE_nr, run parity on s101, fit COOL-MATCHED(a -> b_prime)
        _load_ckpt("a", sd)
        if sd == 101:
            parity_a101 = run_parity_checks(model, tok_tune_nr, wt2_blocks, vault_seqs, pad_id, device, dtype)
        ta = eval_lookup_intervention(model, tok_tune_nr, digit_id_list, pad_id, {}, device, dtype, batch_size=args.batch_size)
        h_target_a = {(l, h): float(ta["h_no0_stable"][:, SEL_LAYER_TO_IDX[l], h].mean()) for (l, h) in FIXED_22_SELECTOR_HEADS}
        h_target_a_py = {(l, h): float(ta["h_no0_stable"][py_in_tnr, SEL_LAYER_TO_IDX[l], h].mean()) for (l, h) in FIXED_22_SELECTOR_HEADS}

        b_cm, det_cm = fit_per_head_b_sequential(model, tok_tune_nr, h_target_bp, pad_id, device, dtype, batch_size=args.batch_size)
        # Verify simultaneous match on TUNE_nr
        ta_cm = eval_lookup_intervention(model, tok_tune_nr, digit_id_list, pad_id, per_head_b_to_b_map(b_cm), device, dtype, batch_size=args.batch_size)
        resids_cm_st = []
        resids_cm_raw = []
        for (l, h) in FIXED_22_SELECTOR_HEADS:
            sli = SEL_LAYER_TO_IDX[l]
            ach_st = float(ta_cm["h_no0_stable"][:, sli, h].mean())
            ach_raw = float(ta_cm["h_no0"][:, sli, h].mean())
            tgt_raw = float(tb["h_no0"][:, sli, h].mean())
            r_st = ach_st - h_target_bp[(l, h)]
            r_raw = ach_raw - tgt_raw
            resids_cm_st.append(abs(r_st))
            resids_cm_raw.append(abs(r_raw))
            det_cm[f"L{l}H{h}"]["simultaneous_achieved_h_no0_stable"] = round(ach_st, 6)
            det_cm[f"L{l}H{h}"]["simultaneous_resid_stable"] = round(r_st, 6)
            det_cm[f"L{l}H{h}"]["simultaneous_achieved_h_no0_raw"] = round(ach_raw, 6)
            det_cm[f"L{l}H{h}"]["simultaneous_resid_raw"] = round(r_raw, 6)
            det_cm[f"L{l}H{h}"]["py_nr_target_h"] = round(h_target_bp_py[(l, h)], 5)
            det_cm[f"L{l}H{h}"]["py_nr_achieved_h"] = round(float(ta_cm["h_no0_stable"][py_in_tnr, sli, h].mean()), 5)

        print(
            f"  [FIT COOL-MATCHED s{sd}] n(b>1)={sum(1 for v in b_cm.values() if v > 1.0)}/22 "
            f"b_range=[{min(b_cm.values()):.3f}, {max(b_cm.values()):.3f}] "
            f"max_abs_resid_stable={max(resids_cm_st):.6f} max_abs_resid_raw={max(resids_cm_raw):.6f}",
            flush=True,
        )

        # Score the 3 `a` rows on CONFIRM + NLL while `a:s{sd}` is loaded
        for rname, bm in (("a_as_is", {}), ("a_cool_bstar", bstar_map), ("a_cool_matched", per_head_b_to_b_map(b_cm))):
            ts = time.time()
            rr = eval_lookup_intervention(model, tok_conf, digit_id_list, pad_id, bm, device, dtype, batch_size=args.batch_size)
            sm = summarize_lookup_row(rr, tok_conf, digit_id_list, boot_seed=BOOT_SEED_P2 + sd * 100 + row_names.index(rname) * 10)
            nl = eval_wt2_and_vault_nll(model, wt2_blocks, vault_seqs, pad_id, bm, device, dtype, batch_size=args.nll_batch_size, attn_mode="sdpa")
            hits[rname][sd] = rr["hit_vocab"]
            per_head_aim_nr[rname][sd] = np.stack([rr["aim_exact_pos"][is_nr_c, SEL_LAYER_TO_IDX[l], h] for (l, h) in FIXED_22_SELECTOR_HEADS], axis=1)
            per_head_aim_py[rname][sd] = np.stack([rr["aim_exact_pos"][py_nr_c, SEL_LAYER_TO_IDX[l], h] for (l, h) in FIXED_22_SELECTOR_HEADS], axis=1)
            per_head_h_nr[rname][sd] = np.stack([rr["h_no0"][is_nr_c, SEL_LAYER_TO_IDX[l], h] for (l, h) in FIXED_22_SELECTOR_HEADS], axis=1)
            per_head_pp_nr[rname][sd] = np.stack([rr["p_prev"][is_nr_c, SEL_LAYER_TO_IDX[l], h] for (l, h) in FIXED_22_SELECTOR_HEADS], axis=1)
            nll_per_seed[rname][sd] = {"wt2_nll": nl["wt2_nll"], "vault_nll": nl["vault_nll"], "wt2_blk_nlls": nl["wt2_blk_nlls"], "vault_item_nlls": nl["vault_item_nlls"]}
            sm["wt2_nll"] = nl["wt2_nll"]
            sm["vault_nll"] = nl["vault_nll"]
            sm["elapsed_sec"] = round(time.time() - ts, 2)
            confirm_per_seed[f"{rname}_s{sd}"] = sm
            print(
                f"  [P2 CONFIRM {rname:<21} s{sd}] py_nr={sm['by_layout']['python_assign']['not_recent']['vocab_top1']['mean']:.4f} "
                f"kv_nr={sm['by_layout']['kv_log']['not_recent']['vocab_top1']['mean']:.4f} "
                f"all_nr={sm['overall']['not_recent']['vocab_top1']['mean']:.4f} "
                f"f22_H={sm['fixed22_mean_not_recent']['h_no0']:.3f} f22_aim={sm['fixed22_mean_not_recent']['aim_exact_pos']:.3f} "
                f"wt2={nl['wt2_nll']:.5f} vault={nl['vault_nll']:.5f} ({time.time()-ts:.1f}s)",
                flush=True,
            )

        # 3. Reload b_prime:s{sd}, fit UNCOOL-MATCHED(b_prime -> a), verify simultaneous match, score 3 `b_prime` rows
        _load_ckpt("b_prime", sd)
        b_um, det_um = fit_per_head_b_sequential(model, tok_tune_nr, h_target_a, pad_id, device, dtype, batch_size=args.batch_size)
        tb_um = eval_lookup_intervention(model, tok_tune_nr, digit_id_list, pad_id, per_head_b_to_b_map(b_um), device, dtype, batch_size=args.batch_size)
        resids_um_st = []
        resids_um_raw = []
        for (l, h) in FIXED_22_SELECTOR_HEADS:
            sli = SEL_LAYER_TO_IDX[l]
            ach_st = float(tb_um["h_no0_stable"][:, sli, h].mean())
            ach_raw = float(tb_um["h_no0"][:, sli, h].mean())
            tgt_raw = float(ta["h_no0"][:, sli, h].mean())
            r_st = ach_st - h_target_a[(l, h)]
            r_raw = ach_raw - tgt_raw
            resids_um_st.append(abs(r_st))
            resids_um_raw.append(abs(r_raw))
            det_um[f"L{l}H{h}"]["simultaneous_achieved_h_no0_stable"] = round(ach_st, 6)
            det_um[f"L{l}H{h}"]["simultaneous_resid_stable"] = round(r_st, 6)
            det_um[f"L{l}H{h}"]["simultaneous_achieved_h_no0_raw"] = round(ach_raw, 6)
            det_um[f"L{l}H{h}"]["simultaneous_resid_raw"] = round(r_raw, 6)
            det_um[f"L{l}H{h}"]["py_nr_target_h"] = round(h_target_a_py[(l, h)], 5)
            det_um[f"L{l}H{h}"]["py_nr_achieved_h"] = round(float(tb_um["h_no0_stable"][py_in_tnr, sli, h].mean()), 5)

        print(
            f"  [FIT UNCOOL-MATCHED s{sd}] n(b<1)={sum(1 for v in b_um.values() if v < 1.0)}/22 "
            f"b_range=[{min(b_um.values()):.3f}, {max(b_um.values()):.3f}] "
            f"max_abs_resid_stable={max(resids_um_st):.6f} max_abs_resid_raw={max(resids_um_raw):.6f}",
            flush=True,
        )

        fitting_per_seed[f"s{sd}"] = {
            "cool_matched_a_to_bprime": {
                "n_b_gt_1": sum(1 for v in b_cm.values() if v > 1.0),
                "n_b_lt_1": sum(1 for v in b_cm.values() if v < 1.0),
                "n_clamped": sum(1 for d in det_cm.values() if d["clamped"] is not None),
                "b_min": round(min(b_cm.values()), 6),
                "b_median": round(float(np.median(list(b_cm.values()))), 6),
                "b_max": round(max(b_cm.values()), 6),
                "max_abs_resid_stable_nats": round(max(resids_cm_st), 6),
                "mean_abs_resid_stable_nats": round(float(np.mean(resids_cm_st)), 6),
                "max_abs_resid_raw_nats": round(max(resids_cm_raw), 6),
                "per_head": det_cm,
            },
            "uncool_matched_bprime_to_a": {
                "n_b_lt_1": sum(1 for v in b_um.values() if v < 1.0),
                "n_b_gt_1": sum(1 for v in b_um.values() if v > 1.0),
                "n_clamped": sum(1 for d in det_um.values() if d["clamped"] is not None),
                "b_min": round(min(b_um.values()), 6),
                "b_median": round(float(np.median(list(b_um.values()))), 6),
                "b_max": round(max(b_um.values()), 6),
                "max_abs_resid_stable_nats": round(max(resids_um_st), 6),
                "mean_abs_resid_stable_nats": round(float(np.mean(resids_um_st)), 6),
                "max_abs_resid_raw_nats": round(max(resids_um_raw), 6),
                "per_head": det_um,
            },
        }

        for rname, bm in (("bprime_as_is", {}), ("bprime_cool_bstar", bstar_map), ("bprime_uncool_matched", per_head_b_to_b_map(b_um))):
            ts = time.time()
            rr = eval_lookup_intervention(model, tok_conf, digit_id_list, pad_id, bm, device, dtype, batch_size=args.batch_size)
            sm = summarize_lookup_row(rr, tok_conf, digit_id_list, boot_seed=BOOT_SEED_P2 + sd * 100 + row_names.index(rname) * 10)
            nl = eval_wt2_and_vault_nll(model, wt2_blocks, vault_seqs, pad_id, bm, device, dtype, batch_size=args.nll_batch_size, attn_mode="sdpa")
            hits[rname][sd] = rr["hit_vocab"]
            per_head_aim_nr[rname][sd] = np.stack([rr["aim_exact_pos"][is_nr_c, SEL_LAYER_TO_IDX[l], h] for (l, h) in FIXED_22_SELECTOR_HEADS], axis=1)
            per_head_aim_py[rname][sd] = np.stack([rr["aim_exact_pos"][py_nr_c, SEL_LAYER_TO_IDX[l], h] for (l, h) in FIXED_22_SELECTOR_HEADS], axis=1)
            per_head_h_nr[rname][sd] = np.stack([rr["h_no0"][is_nr_c, SEL_LAYER_TO_IDX[l], h] for (l, h) in FIXED_22_SELECTOR_HEADS], axis=1)
            per_head_pp_nr[rname][sd] = np.stack([rr["p_prev"][is_nr_c, SEL_LAYER_TO_IDX[l], h] for (l, h) in FIXED_22_SELECTOR_HEADS], axis=1)
            nll_per_seed[rname][sd] = {"wt2_nll": nl["wt2_nll"], "vault_nll": nl["vault_nll"], "wt2_blk_nlls": nl["wt2_blk_nlls"], "vault_item_nlls": nl["vault_item_nlls"]}
            sm["wt2_nll"] = nl["wt2_nll"]
            sm["vault_nll"] = nl["vault_nll"]
            sm["elapsed_sec"] = round(time.time() - ts, 2)
            confirm_per_seed[f"{rname}_s{sd}"] = sm
            print(
                f"  [P2 CONFIRM {rname:<21} s{sd}] py_nr={sm['by_layout']['python_assign']['not_recent']['vocab_top1']['mean']:.4f} "
                f"kv_nr={sm['by_layout']['kv_log']['not_recent']['vocab_top1']['mean']:.4f} "
                f"all_nr={sm['overall']['not_recent']['vocab_top1']['mean']:.4f} "
                f"f22_H={sm['fixed22_mean_not_recent']['h_no0']:.3f} f22_aim={sm['fixed22_mean_not_recent']['aim_exact_pos']:.3f} "
                f"wt2={nl['wt2_nll']:.5f} vault={nl['vault_nll']:.5f} ({time.time()-ts:.1f}s)",
                flush=True,
            )

    # 3-seed row summaries (problem-clustered CI per row)
    row_3seed: dict[str, Any] = {}
    for ri, rn in enumerate(row_names):
        py_pm = np.mean([hits[rn][s][py_nr_c].astype(np.float64) for s in SEEDS_3], axis=0)
        nr_pm = np.mean([hits[rn][s][is_nr_c].astype(np.float64) for s in SEEDS_3], axis=0)
        row_3seed[rn] = {
            "python_assign_not_recent": boot_ci_9875(py_pm, seed=BOOT_SEED_P2 + 5000 + ri * 10),
            "python_assign_not_recent_per_seed": [round(float(hits[rn][s][py_nr_c].mean()), 6) for s in SEEDS_3],
            "all_not_recent": boot_ci_9875(nr_pm, seed=BOOT_SEED_P2 + 5005 + ri * 10),
            "by_layout_not_recent_mean": {
                lay: round(float(np.mean([confirm_per_seed[f"{rn}_s{s}"]["by_layout"][lay]["not_recent"]["vocab_top1"]["mean"] for s in SEEDS_3])), 6)
                for lay in base_mod.LAYOUTS
            },
            "by_layout_most_recent_mean": {
                lay: round(float(np.mean([confirm_per_seed[f"{rn}_s{s}"]["by_layout"][lay]["most_recent"]["vocab_top1"]["mean"] for s in SEEDS_3])), 6)
                for lay in base_mod.LAYOUTS
            },
            "error_types_py_nr_3seed_mean": {
                k: round(float(np.mean([confirm_per_seed[f"{rn}_s{s}"]["error_types_not_recent_by_layout"]["python_assign"]["vocab_top1_rates"][k] for s in SEEDS_3])), 6)
                for k in confirm_per_seed[f"{rn}_s101"]["error_types_not_recent_by_layout"]["python_assign"]["vocab_top1_rates"]
            },
            "error_types_all_nr_3seed_mean": {
                k: round(float(np.mean([confirm_per_seed[f"{rn}_s{s}"]["error_types_not_recent_all"]["vocab_top1_rates"][k] for s in SEEDS_3])), 6)
                for k in confirm_per_seed[f"{rn}_s101"]["error_types_not_recent_all"]["vocab_top1_rates"]
            },
            "fixed22_mean_not_recent_3seed": {
                k: round(float(np.mean([confirm_per_seed[f"{rn}_s{s}"]["fixed22_mean_not_recent"][k] for s in SEEDS_3])), 5)
                for k in confirm_per_seed[f"{rn}_s101"]["fixed22_mean_not_recent"]
            },
            "fixed22_mean_py_nr_3seed": {
                k: round(float(np.mean([confirm_per_seed[f"{rn}_s{s}"]["fixed22_mean_python_assign_not_recent"][k] for s in SEEDS_3])), 5)
                for k in confirm_per_seed[f"{rn}_s101"]["fixed22_mean_python_assign_not_recent"]
            },
            "kv20_selector_group_mean_nr_3seed": {
                k: round(float(np.mean([confirm_per_seed[f"{rn}_s{s}"]["kv20_selector_group_mean_not_recent"][k] for s in SEEDS_3])), 5)
                for k in confirm_per_seed[f"{rn}_s101"]["kv20_selector_group_mean_not_recent"]
            },
            "kv20_2head_group_mean_nr_3seed": {
                k: round(float(np.mean([confirm_per_seed[f"{rn}_s{s}"]["kv20_2head_group_mean_not_recent"][k] for s in SEEDS_3])), 5)
                for k in confirm_per_seed[f"{rn}_s101"]["kv20_2head_group_mean_not_recent"]
            },
            "wt2_nll_mean": round(float(np.mean([nll_per_seed[rn][s]["wt2_nll"] for s in SEEDS_3])), 6),
            "wt2_nll_per_seed": [nll_per_seed[rn][s]["wt2_nll"] for s in SEEDS_3],
            "vault_nll_mean": round(float(np.mean([nll_per_seed[rn][s]["vault_nll"] for s in SEEDS_3])), 6),
            "vault_nll_per_seed": [nll_per_seed[rn][s]["vault_nll"] for s in SEEDS_3],
        }

    # Contrasts (3) & (4) primary + secondary
    p2_contrasts = {
        "PRIMARY_3_cool_matched_a_minus_a": build_p2_contrast(hits["a_cool_matched"], hits["a_as_is"], tok_conf, BOOT_SEED_P2 + 30000, "cool_matched(a)", "a_as_is"),
        "PRIMARY_4_bprime_minus_uncool_matched_bprime": build_p2_contrast(hits["bprime_as_is"], hits["bprime_uncool_matched"], tok_conf, BOOT_SEED_P2 + 40000, "bprime_as_is", "uncool_matched(bprime)"),
        "secondary_bprime_minus_a_on_p2_confirm": build_p2_contrast(hits["bprime_as_is"], hits["a_as_is"], tok_conf, BOOT_SEED_P2 + 50000, "bprime_as_is", "a_as_is"),
        "secondary_bprime_minus_cool_matched_a": build_p2_contrast(hits["bprime_as_is"], hits["a_cool_matched"], tok_conf, BOOT_SEED_P2 + 60000, "bprime_as_is", "cool_matched(a)"),
        "secondary_a_cool_bstar_minus_a": build_p2_contrast(hits["a_cool_bstar"], hits["a_as_is"], tok_conf, BOOT_SEED_P2 + 70000, f"a_cool(b*={b_star})", "a_as_is"),
        "secondary_bprime_cool_bstar_minus_bprime": build_p2_contrast(hits["bprime_cool_bstar"], hits["bprime_as_is"], tok_conf, BOOT_SEED_P2 + 80000, f"bprime_cool(b*={b_star})", "bprime_as_is"),
        "secondary_uncool_matched_bprime_minus_a": build_p2_contrast(hits["bprime_uncool_matched"], hits["a_as_is"], tok_conf, BOOT_SEED_P2 + 90000, "uncool_matched(bprime)", "a_as_is"),
    }

    # NLL paired deltas
    nll_deltas = {}
    for nm, ra, rb in (
        ("a_cool_matched_minus_a", "a_cool_matched", "a_as_is"),
        ("a_cool_bstar_minus_a", "a_cool_bstar", "a_as_is"),
        ("bprime_uncool_matched_minus_bprime", "bprime_uncool_matched", "bprime_as_is"),
        ("bprime_cool_bstar_minus_bprime", "bprime_cool_bstar", "bprime_as_is"),
        ("bprime_minus_a", "bprime_as_is", "a_as_is"),
    ):
        nll_deltas[nm] = {
            "delta_wt2_seed_t": paired_seed_t_9875([nll_per_seed[ra][s]["wt2_nll"] - nll_per_seed[rb][s]["wt2_nll"] for s in SEEDS_3]),
            "delta_vault_seed_t": paired_seed_t_9875([nll_per_seed[ra][s]["vault_nll"] - nll_per_seed[rb][s]["vault_nll"] for s in SEEDS_3]),
        }

    # Per-head aim-rate & entropy delta: b_prime vs a (3-seed pooled problem-clustered)
    bp_vs_a_heads: dict[str, Any] = {}
    for hi, (l, h) in enumerate(FIXED_22_SELECTOR_HEADS):
        da_nr = np.mean([per_head_aim_nr["bprime_as_is"][s][:, hi].astype(np.float64) - per_head_aim_nr["a_as_is"][s][:, hi].astype(np.float64) for s in SEEDS_3], axis=0)
        da_py = np.mean([per_head_aim_py["bprime_as_is"][s][:, hi].astype(np.float64) - per_head_aim_py["a_as_is"][s][:, hi].astype(np.float64) for s in SEEDS_3], axis=0)
        dh_nr = np.mean([per_head_h_nr["bprime_as_is"][s][:, hi] - per_head_h_nr["a_as_is"][s][:, hi] for s in SEEDS_3], axis=0)
        dp_nr = np.mean([per_head_pp_nr["bprime_as_is"][s][:, hi] - per_head_pp_nr["a_as_is"][s][:, hi] for s in SEEDS_3], axis=0)
        bp_vs_a_heads[f"L{l}H{h}"] = {
            "aim_nr_a": round(float(np.mean([per_head_aim_nr["a_as_is"][s][:, hi].mean() for s in SEEDS_3])), 5),
            "aim_nr_bprime": round(float(np.mean([per_head_aim_nr["bprime_as_is"][s][:, hi].mean() for s in SEEDS_3])), 5),
            "delta_aim_nr": boot_ci_9875(da_nr, seed=BOOT_SEED_P2 + 95000 + hi),
            "aim_py_a": round(float(np.mean([per_head_aim_py["a_as_is"][s][:, hi].mean() for s in SEEDS_3])), 5),
            "aim_py_bprime": round(float(np.mean([per_head_aim_py["bprime_as_is"][s][:, hi].mean() for s in SEEDS_3])), 5),
            "delta_aim_py": boot_ci_9875(da_py, seed=BOOT_SEED_P2 + 95100 + hi),
            "delta_h_no0_nr": boot_ci_9875(dh_nr, seed=BOOT_SEED_P2 + 95200 + hi),
            "delta_p_prev_nr": boot_ci_9875(dp_nr, seed=BOOT_SEED_P2 + 95300 + hi),
        }

    c3_b = p2_contrasts["PRIMARY_3_cool_matched_a_minus_a"]["python_assign_not_recent_PRIMARY"]["pooled_primary_problem_clustered_boot"]
    c4_b = p2_contrasts["PRIMARY_4_bprime_minus_uncool_matched_bprime"]["python_assign_not_recent_PRIMARY"]["pooled_primary_problem_clustered_boot"]
    c3_gt0 = bool(c3_b["ci9875_bonf_gt_0"])
    c4_gt0 = bool(c4_b["ci9875_bonf_gt_0"])
    cm_mean = float(row_3seed["a_cool_matched"]["python_assign_not_recent"]["mean"])
    bp_ci95 = row_3seed["bprime_as_is"]["python_assign_not_recent"]["ci95"]
    bp_ci9875 = row_3seed["bprime_as_is"]["python_assign_not_recent"]["ci9875_bonf"]
    cm_in_bp95 = bool(bp_ci95[0] <= cm_mean <= bp_ci95[1])
    cm_in_bp9875 = bool(bp_ci9875[0] <= cm_mean <= bp_ci9875[1])
    p2_verdict = decide_part2_verdict(c3_gt0, c4_gt0, cm_in_bp95)

    pk_a = round(torch.cuda.max_memory_allocated(device) / (1024 ** 3), 4) if device.type == "cuda" else None
    pk_r = round(torch.cuda.max_memory_reserved(device) / (1024 ** 3), 4) if device.type == "cuda" else None

    report = {
        "status": "COOL_UNCOOL_PART2_COMPLETE",
        "authority_ref": "Author's Reply (2026-12-05 ~21:20 PT), Point 3: COOL / UN-COOL Part 2 (Step B a & b_prime, 3 seeds)",
        "zero_text_stored": True,
        "script_sha256": script_sha,
        "generator_base_script_sha256": base_sha,
        "part1_b_star_used": b_star,
        "part1_verdict_ref": p1_report["preregistered_part1_reading"]["verdict"] if p1_report else None,
        "runtime_env": {
            **env_meta,
            "lookup_attn_implementation": "eager",
            "nll_attn_implementation": "sdpa",
            "lookup_batch_size": args.batch_size,
            "nll_batch_size": args.nll_batch_size,
            "peak_cuda_mem_allocated_gib": pk_a,
            "peak_cuda_mem_reserved_gib": pk_r,
            "total_elapsed_sec": round(time.time() - t_all, 2),
        },
        "parity_checks_a_s101": parity_a101,
        "datasets_disjoint_all_9": ds_info,
        "fixed_22_selector_heads_from_a9a921f": [f"L{l}H{h}" for (l, h) in FIXED_22_SELECTOR_HEADS],
        "preregistered_part2_reading": {
            "verdict": p2_verdict,
            "contrast_3_cool_matched_a_minus_a_bonf9875_gt_0": c3_gt0,
            "contrast_3_cool_matched_a_minus_a": c3_b,
            "contrast_4_bprime_minus_uncool_matched_bprime_bonf9875_gt_0": c4_gt0,
            "contrast_4_bprime_minus_uncool_matched_bprime": c4_b,
            "cool_matched_a_py_nr_mean": cm_mean,
            "bprime_py_nr_ci95": bp_ci95,
            "bprime_py_nr_ci9875": bp_ci9875,
            "cool_matched_a_inside_bprime_ci95": cm_in_bp95,
            "cool_matched_a_inside_bprime_ci9875": cm_in_bp9875,
            "bonferroni_note": "4 primary contrasts across Parts 1 & 2 -> two-sided 98.75% CI [0.00625, 0.99375], 10,000 problem-clustered paired bootstrap resamples (seeds averaged per problem).",
        },
        "part2_tune_entropy_matching": {
            "seed": SEED_P2_TUNE,
            "n_total": len(tok_tune),
            "n_not_recent_fitted": len(tok_tune_nr),
            "method": "Exact sequential layer-by-layer (L13->L24) log-space bisection (60 iters, b in [0.01, 20.0]) on fp64 token-0-removed answer-position entropy.",
            "per_seed": fitting_per_seed,
        },
        "part2_confirm_3seed_summary": row_3seed,
        "part2_confirm_contrasts": p2_contrasts,
        "part2_nll_paired_deltas": nll_deltas,
        "part2_bprime_minus_a_per_head_aim_and_entropy": bp_vs_a_heads,
        "part2_confirm_per_seed_rows": confirm_per_seed,
    }
    sha_fin = check_privacy_and_write(report, Path(args.out_json))
    print(
        f"[P2 COMPLETE] verdict={p2_verdict} | "
        f"C3(cm_a-a)={c3_b['mean']:+.5f} bonf9875={c3_b['ci9875_bonf']} | "
        f"C4(bp-um_bp)={c4_b['mean']:+.5f} bonf9875={c4_b['ci9875_bonf']} | "
        f"cm_in_bp95={cm_in_bp95} | peak={pk_a}/{pk_r} GiB | elapsed={time.time()-t_all:.1f}s | sha={sha_fin[:12]}",
        flush=True,
    )


def main() -> None:
    ap = argparse.ArgumentParser(description="COOL / UN-COOL Causal Head-Sharpness Intervention (Qwen3-0.6B-Base)")
    ap.add_argument("--mode", choices=("self_test", "parity_test", "part1", "part2"), required=True)
    ap.add_argument("--device", type=str, default="cpu", help="cpu or cuda:0")
    ap.add_argument("--dtype", choices=("fp32", "bf16"), default="fp32")
    ap.add_argument("--cpu-threads", type=int, default=16)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--nll-batch-size", type=int, default=8)
    ap.add_argument("--nll-mode", choices=("skip", "full", "only"), default="skip")
    ap.add_argument("--overwrite-nll-cache", action="store_true")
    ap.add_argument("--cache-dir", type=str, default="")
    ap.add_argument("--wikitext2-json", type=str, default="")
    ap.add_argument("--vault-jsonl", type=str, default="")
    ap.add_argument("--stepb-ckpt-dir", type=str, default="")
    ap.add_argument("--part1-json", type=str, default="")
    ap.add_argument("--b-star", type=float, default=None)
    ap.add_argument("--out-json", type=str, default="")
    ap.add_argument("--local-files-only", action="store_true")
    args = ap.parse_args()
    if args.mode == "self_test":
        mode_self_test()
    elif args.mode == "parity_test":
        mode_parity_test(args)
    elif args.mode == "part1":
        mode_part1(args)
    elif args.mode == "part2":
        mode_part2(args)


if __name__ == "__main__":
    main()
