#!/usr/bin/env python3
"""
Post-CODING-CHECK Inference-Only Add-Ons (3a, 3b, 3c, 3d) — Pre-Registered Before Scoring.
Authority: Author's Note (2026-12-06 ~02:50 PT) (paper agent), Item 3.

Four sequential inference-only add-ons (bf16, TF32 OFF, 300 W rules, run after CODING CHECK):
  3a. SPLIT THE EIGHT (seed=20261229, N=1,280):
      All-position ordinary-text mean (pre-saved a2_switchoff_means.pt) for:
        G1 = [L17H1, L17H2, L18H1, L18H2]
        G2 = [L19H4]
        G3 = [L21H10, L22H7, L22H8]
      (plus as_is & full a2_allpos_ordmean on the same fresh items).
      Reports standard slices + all 8 layout x recency cells, shares_9d, other split,
      L19H5 & L20H14 (+ L19H4, L21H8, L19H3) p_latest/p_stale, and st19 -> st20 -> st23 margins.
  3b. WHAT IS "OTHER" (seed=20261230, N=1,280):
      On as_is and a2_allpos_ordmean, splits "other" answers into:
        (i) value of a different variable/key/row in the prompt (non-recency + incl-recency),
        (ii) digit absent from the prompt ({1..9} minus all_vals),
      per layout and condition (descriptive; zero_or_nondigit also recorded for vocab_top1).
  3c. STACK (seed=20261231, N=1,280):
      Applies a2_allpos_ordmean (a2_switchoff_means.pt) on top of repaired best_arm s101.
      Locked reading on all_1280, paired (repaired + a2) - repaired, 97.5% CI:
        STACKS (lo > 0) | CLASH (hi < 0) | NO_STACK (interval includes 0).
      Reports shares_9d, other split, and Step B bf16 WT2/vault NLL costs.
      Also includes two clearly labeled secondary descriptive checks:
        - repaired + a2 with ordinary-text mean re-captured on repaired s101
        - repaired + a2 excluding L19H4 (7 heads; since L19H4 is trained in S4).
  3d. WHICH OLD VALUE WINS (seed=20261232, N=1,280, 4 layouts x 2 conditions x 160/cell):
      New 3-assignment items where queried variable is assigned EXACTLY 3 times
      (first < middle < latest = k_ans, non-adjacent, distinct values in 1..9, k_stmts in {6,7}).
      Untouched model: reports first / middle / latest / other shares (vocab_top1 & forced_9d),
      conditional first/(first+middle) with 97.5% CI, digit logit margins, and chooser attention
      on first / middle / latest. Descriptive.

Zero downloads (--local-files-only). Zero Mac files. Zero paper/ edits. Zero text stored.
All 28 datasets (20261205..20261232, 36,280 items) verified 0 internal dup & 0 pairwise prompt overlap.
"""

from __future__ import annotations

import argparse
import json
import math
import random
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
import run_exploratory_qwen06b_layer_write_map as lwm_mod  # noqa: E402
import run_exploratory_qwen06b_get_it_out as gio_mod  # noqa: E402
import run_exploratory_qwen06b_chooser_retrain as rt_mod  # noqa: E402
import run_exploratory_qwen06b_final_confirm_and_cool_chooser as fc_mod  # noqa: E402
sync_mod = rt_mod.sync_mod

EXPECTED_RT_SHA = "fd6a575a18ddb528360f3aa3044f24c018f552ed0070149715b2844ae015c793"
EXPECTED_FC_SHA = "f1200464fd69e49f421a0f2e9a1989caee0fb706b7e6087590c06f8d90f567cb"

SEED_SPLIT_EIGHT = 20261229       # N = 1,280 (4x2x160)
SEED_WHAT_IS_OTHER = 20261230     # N = 1,280 (4x2x160)
SEED_STACK = 20261231             # N = 1,280 (4x2x160)
SEED_WHICH_OLD = 20261232         # N = 1,280 (4x2x160, 3-assignment items)
N_PER_CELL = 160

G1_EARLY: tuple[tuple[int, int], ...] = ((17, 1), (17, 2), (18, 1), (18, 2))
G2_L19H4: tuple[tuple[int, int], ...] = ((19, 4),)
G3_LATE: tuple[tuple[int, int], ...] = ((21, 10), (22, 7), (22, 8))
A2_NO_L19H4: tuple[tuple[int, int], ...] = G1_EARLY + G3_LATE

BOOT_SEED_3A = 202612291
BOOT_SEED_3B = 202612301
BOOT_SEED_3C = 202612311
BOOT_SEED_3D = 202612321


def verify_parent_shas() -> None:
    fc_mod.verify_parent_sha()
    got_rt = base_mod.sha256_file(Path(rt_mod.__file__))
    got_fc = base_mod.sha256_file(Path(fc_mod.__file__))
    assert got_rt == EXPECTED_RT_SHA, f"chooser_retrain SHA mismatch: {got_rt} != {EXPECTED_RT_SHA}"
    assert got_fc == EXPECTED_FC_SHA, f"final_confirm SHA mismatch: {got_fc} != {EXPECTED_FC_SHA}"


def exact_binom_two_sided(k: int, n: int) -> float:
    """Exact two-sided binomial p-value for H0: p = 0.5."""
    if n <= 0:
        return 1.0
    m = min(k, n - k)
    p = sum(math.comb(n, i) for i in range(m + 1)) * (2.0 ** (-n)) * 2.0
    return float(min(1.0, p))


def decide_stack_reading(ci975_lo: float, ci975_hi: float) -> str:
    """Locked Item 3c (~02:50 PT) reading on all_1280, paired (repaired + a2) - repaired, 97.5% CI."""
    if ci975_lo > 0.0:
        return "STACKS"
    if ci975_hi < 0.0:
        return "CLASH"
    return "NO_STACK"


def generate_three_assign_dataset(seed: int = SEED_WHICH_OLD, n_per_cell: int = N_PER_CELL) -> list[dict[str, Any]]:
    """Generate deterministic balanced items where queried variable is assigned EXACTLY 3 times."""
    rng = random.Random(seed)
    items: list[dict[str, Any]] = []
    item_id = 0

    for layout in base_mod.LAYOUTS:
        for is_recent in (False, True):
            for c_idx in range(n_per_cell):
                k_stmts = (6, 7)[c_idx % 2]
                if is_recent:
                    lag = 0
                else:
                    lag = 1 if k_stmts == 6 else (1, 2)[(c_idx // 2) % 2]
                k_ans = k_stmts - 1 - lag
                assert k_ans >= 4, f"Need k_ans>=4 for 3 non-adjacent assignments, got k={k_stmts} lag={lag}"

                valid_pairs = [
                    (f_i, m_i)
                    for f_i in range(0, k_ans - 3)
                    for m_i in range(f_i + 2, k_ans - 1)
                ]
                assert valid_pairs, f"No valid (first, mid) pairs for k_ans={k_ans}"

                ents3 = rng.sample(base_mod.ENTITY_POOL, 3)
                q_ent, d1, d2 = ents3[0], ents3[1], ents3[2]

                seq_ents: list[str] | None = None
                k_first = -1
                k_mid = -1
                for _ in range(500):
                    fi, mi = rng.choice(valid_pairs)
                    arr: list[str | None] = [None] * k_stmts
                    arr[fi] = q_ent
                    arr[mi] = q_ent
                    arr[k_ans] = q_ent
                    ok = True
                    for t in range(k_stmts):
                        if arr[t] is not None:
                            if t > 0 and arr[t] == arr[t - 1]:
                                ok = False
                                break
                            continue
                        prev_e = arr[t - 1] if t > 0 else None
                        next_e = arr[t + 1] if (t + 1 < k_stmts and arr[t + 1] is not None) else None
                        opts = [e for e in (d1, d2) if e != prev_e and e != next_e]
                        if not opts:
                            ok = False
                            break
                        arr[t] = rng.choice(opts)
                    if not ok or any(x is None for x in arr):
                        continue
                    final_arr = [str(x) for x in arr]
                    if any(final_arr[t] == final_arr[t - 1] for t in range(1, k_stmts)):
                        continue
                    if set(final_arr) != {q_ent, d1, d2}:
                        continue
                    q_pos = [t for t, x in enumerate(final_arr) if x == q_ent]
                    if q_pos != [fi, mi, k_ans]:
                        continue
                    seq_ents = final_arr
                    k_first, k_mid = fi, mi
                    break
                assert seq_ents is not None, f"Failed 3-assign construction at item {item_id}"

                vals = rng.sample(range(1, 10), k_stmts)
                stmts = list(zip(seq_ents, vals))
                prompt, spans, qes = base_mod.render_item_with_spans(layout, stmts, q_ent)

                stale_stmt_idxs = [k_first, k_mid]
                other_stmt_idxs = [
                    t for t in range(k_stmts)
                    if t not in (k_first, k_mid, k_ans, k_stmts - 1)
                ]
                val_first = int(vals[k_first])
                val_mid = int(vals[k_mid])
                ans_val = int(vals[k_ans])
                rec_val = int(vals[-1])
                assert len({val_first, val_mid, ans_val}) == 3
                if is_recent:
                    assert ans_val == rec_val and k_ans == k_stmts - 1
                else:
                    assert ans_val != rec_val and rec_val not in (val_first, val_mid)

                items.append({
                    "item_id": item_id,
                    "layout": layout,
                    "is_recent": bool(is_recent),
                    "k_stmts": int(k_stmts),
                    "lag": int(lag),
                    "k_first": int(k_first),
                    "k_mid": int(k_mid),
                    "k_ans": int(k_ans),
                    "stale_stmt_idxs": stale_stmt_idxs,
                    "other_stmt_idxs": other_stmt_idxs,
                    "query_ent": q_ent,
                    "val_first": val_first,
                    "val_mid": val_mid,
                    "ans_val": ans_val,
                    "rec_val": rec_val,
                    "stale_vals": [val_first, val_mid],
                    "all_vals": [int(v) for v in vals],
                    "stmts": [(e, int(v)) for e, v in stmts],
                    "prompt": prompt,
                    "spans": spans,
                    "q_ent_span": qes,
                })
                item_id += 1
    return items


def verify_all_28_datasets_disjoint() -> dict[str, Any]:
    prior = fc_mod.verify_all_24_datasets_disjoint()
    seen: dict[str, set[str]] = {}
    for nm, meta in prior.items():
        its = base_mod.generate_lookup_dataset(seed=int(meta["seed"]), n_per_cell=int(meta["n_per_cell"]))
        seen[nm] = {it["prompt"] for it in its}
    out = dict(prior)
    for nm, sd, is_3a in [
        ("split_the_eight", SEED_SPLIT_EIGHT, False),
        ("what_is_other", SEED_WHAT_IS_OTHER, False),
        ("stack_repaired_a2", SEED_STACK, False),
        ("which_old_value_wins_3assign", SEED_WHICH_OLD, True),
    ]:
        its = generate_three_assign_dataset(sd, N_PER_CELL) if is_3a else base_mod.generate_lookup_dataset(sd, N_PER_CELL)
        ps = {it["prompt"] for it in its}
        assert len(ps) == len(its) == 8 * N_PER_CELL, f"Internal dup in {nm}"
        for pn, prev in seen.items():
            assert len(ps.intersection(prev)) == 0, f"Overlap between {nm} and {pn}"
        seen[nm] = ps
        out[nm] = {"seed": sd, "n": len(its), "n_per_cell": N_PER_CELL, "prompts_sha256": cu_mod.prompts_sha256(its)}
    return out


def build_all_cells_and_slices(tok_items: list[dict[str, Any]]) -> list[tuple[str, np.ndarray]]:
    n = len(tok_items)
    out: list[tuple[str, np.ndarray]] = []
    for lay in base_mod.LAYOUTS:
        for cond, is_rec in [("not_recent", False), ("most_recent", True)]:
            m = np.array([it["layout"] == lay and bool(it["is_recent"]) == is_rec for it in tok_items], dtype=bool)
            out.append((f"{lay}_{cond}", m))
    out.append(("all_not_recent", np.array([not bool(it["is_recent"]) for it in tok_items], dtype=bool)))
    out.append(("all_most_recent", np.array([bool(it["is_recent"]) for it in tok_items], dtype=bool)))
    out.append(("all_1280", np.ones(n, dtype=bool)))
    return out


def decompose_other_answers(
    dlog: np.ndarray,
    top1_ids: np.ndarray,
    digit_id_list: list[int],
    raw_items: list[dict[str, Any]],
    mask: np.ndarray,
) -> dict[str, Any]:
    """Exact partition of forced-9d (1..9) and vocab top-1 answers, splitting 'other' into (i) diff-var vs (ii) absent."""
    idxs = np.where(mask)[0]
    nn = len(idxs)
    assert nn > 0
    id_to_dig = {int(tid): d for d, tid in enumerate(digit_id_list)}

    c9 = {
        "latest": 0, "stale": 0, "recency": 0,
        "other_i_diff_var_nonrec": 0,
        "other_i_first_stmt_t0": 0,
        "other_i_diff_var_latest": 0,
        "other_i_diff_var_stale": 0,
        "other_ii_absent_from_prompt": 0,
    }
    cv = {
        "latest": 0, "stale": 0, "recency": 0,
        "other_i_diff_var_nonrec": 0,
        "other_ii_absent_from_prompt": 0,
        "digit_zero": 0,
        "non_digit": 0,
    }
    for g in idxs:
        it = raw_items[int(g)]
        ans_v = int(it["ans_val"])
        stl_s = set(int(x) for x in it["stale_vals"])
        rec_v = int(it["rec_val"])
        is_rec = bool(it["is_recent"])
        all_s = set(int(x) for x in it["all_vals"])
        stmts = it["stmts"]
        last_pos_by_ent: dict[str, int] = {}
        for ti, (ee, _vv) in enumerate(stmts):
            last_pos_by_ent[ee] = ti
        val_to_idx = {int(vv): ti for ti, (_ee, vv) in enumerate(stmts)}

        other_var_nonrec = {int(stmts[k][1]) for k in it["other_stmt_idxs"]}
        expected_other_var = all_s - {ans_v} - stl_s - (set() if is_rec else {rec_v})
        assert other_var_nonrec == expected_other_var, f"Partition mismatch at item {g}"
        absent_s = set(range(1, 10)) - all_s

        # Forced 9-digit (1..9) top-1
        d9 = int(np.argmax(dlog[int(g), 1:10])) + 1
        if d9 == ans_v:
            c9["latest"] += 1
        elif d9 in stl_s:
            c9["stale"] += 1
        elif (not is_rec) and d9 == rec_v:
            c9["recency"] += 1
        elif d9 in other_var_nonrec:
            c9["other_i_diff_var_nonrec"] += 1
            ti = val_to_idx[d9]
            if ti == 0:
                c9["other_i_first_stmt_t0"] += 1
            ent_d9 = stmts[ti][0]
            if ti == last_pos_by_ent[ent_d9]:
                c9["other_i_diff_var_latest"] += 1
            else:
                c9["other_i_diff_var_stale"] += 1
        elif d9 in absent_s:
            c9["other_ii_absent_from_prompt"] += 1
        else:
            raise AssertionError(f"Unclassified digit {d9} at item {g}")

        # Full vocab top-1
        tid = int(top1_ids[int(g)])
        if tid not in id_to_dig:
            cv["non_digit"] += 1
        else:
            dv = id_to_dig[tid]
            if dv == 0:
                cv["digit_zero"] += 1
            elif dv == ans_v:
                cv["latest"] += 1
            elif dv in stl_s:
                cv["stale"] += 1
            elif (not is_rec) and dv == rec_v:
                cv["recency"] += 1
            elif dv in other_var_nonrec:
                cv["other_i_diff_var_nonrec"] += 1
            else:
                cv["other_ii_absent_from_prompt"] += 1

    oth9 = c9["other_i_diff_var_nonrec"] + c9["other_ii_absent_from_prompt"]
    assert c9["latest"] + c9["stale"] + c9["recency"] + oth9 == nn
    assert c9["other_i_diff_var_latest"] + c9["other_i_diff_var_stale"] == c9["other_i_diff_var_nonrec"]
    assert sum(cv.values()) == nn

    def _sh(k: int) -> float:
        return round(float(k) / nn, 6)

    diff_var_incl_rec = c9["recency"] + c9["other_i_diff_var_nonrec"]
    return {
        "n": nn,
        "forced_9d_counts": {
            "latest": c9["latest"],
            "stale": c9["stale"],
            "recency": c9["recency"],
            "other_total": oth9,
            "other_i_diff_var_nonrec": c9["other_i_diff_var_nonrec"],
            "other_ii_absent_from_prompt": c9["other_ii_absent_from_prompt"],
            "diff_var_incl_recency": diff_var_incl_rec,
            "other_i_sub_first_stmt_t0": c9["other_i_first_stmt_t0"],
            "other_i_sub_diff_var_latest": c9["other_i_diff_var_latest"],
            "other_i_sub_diff_var_stale": c9["other_i_diff_var_stale"],
        },
        "forced_9d_shares": {
            "latest": _sh(c9["latest"]),
            "stale": _sh(c9["stale"]),
            "recency": _sh(c9["recency"]),
            "other_total": _sh(oth9),
            "other_i_diff_var_nonrec": _sh(c9["other_i_diff_var_nonrec"]),
            "other_ii_absent_from_prompt": _sh(c9["other_ii_absent_from_prompt"]),
            "diff_var_incl_recency": _sh(diff_var_incl_rec),
            "other_i_sub_first_stmt_t0": _sh(c9["other_i_first_stmt_t0"]),
            "other_i_sub_diff_var_latest": _sh(c9["other_i_diff_var_latest"]),
            "other_i_sub_diff_var_stale": _sh(c9["other_i_diff_var_stale"]),
        },
        "within_other_9d_cond_shares": {
            "n_other": oth9,
            "p_i_diff_var_nonrec": round(c9["other_i_diff_var_nonrec"] / oth9, 6) if oth9 > 0 else None,
            "p_ii_absent_from_prompt": round(c9["other_ii_absent_from_prompt"] / oth9, 6) if oth9 > 0 else None,
        },
        "vocab_top1_counts": cv,
        "vocab_top1_shares": {k: _sh(v) for k, v in cv.items()},
    }


def capture_ord_means_for_heads(
    model: Any,
    heads: tuple[tuple[int, int], ...],
    pack: dict[str, Any],
    pad_id: int,
    device: Any,
    n_passages: int = 256,
    batch_size: int = 8,
) -> tuple[dict[tuple[int, int], Any], int]:
    """Capture all-position mean pre-o_proj activations over the first 256 train_local ordinary-text passages."""
    import torch

    head_list = sorted(set(heads))
    layers = sorted({l for l, _ in head_list})
    s_all = {lh: np.zeros(rt_mod.HEAD_DIM, dtype=np.float64) for lh in head_list}
    cnt_all = 0
    cur_lens: list[int] = []
    hks = []
    for li in layers:
        hl = [h for ll, h in head_list if ll == li]
        def _mk(layer_i: int, hlist: list[int]):
            def _hk(_m, inp):
                x = inp[0].view(inp[0].size(0), inp[0].size(1), rt_mod.N_Q_HEADS, rt_mod.HEAD_DIM).float()
                for j, L in enumerate(cur_lens):
                    for hh in hlist:
                        s_all[(layer_i, hh)] += x[j, :L, hh].sum(dim=0).cpu().numpy().astype(np.float64)
            return _hk
        hks.append(model.model.layers[li].self_attn.o_proj.register_forward_pre_hook(_mk(li, hl)))
    rng_m = np.random.default_rng(rt_mod.SEED_SWITCHOFF_ALLPOS + 7)
    row_idxs = [int(pack["train_local"][int(i)]) for i in rng_m.choice(len(pack["train_local"]), size=min(n_passages, len(pack["train_local"])), replace=False)]
    try:
        with torch.inference_mode():
            for s0 in range(0, len(row_idxs), batch_size):
                sub = row_idxs[s0 : s0 + batch_size]
                inp, att = rt_mod.make_kl_batch(pack, sub, pad_id, device)
                cur_lens = [int(att[j].sum().item()) for j in range(len(sub))]
                cnt_all += sum(cur_lens)
                _ = model(input_ids=inp, attention_mask=att, use_cache=False)
    finally:
        for h in hks:
            h.remove()
    return {lh: torch.from_numpy((s_all[lh] / cnt_all).astype(np.float32)) for lh in head_list}, cnt_all


def mode_self_test() -> None:
    t0 = time.time()
    verify_parent_shas()
    # Partition check: G1 U G2 U G3 == A2_SUPPRESSORS_8, pairwise disjoint
    s1, s2, s3 = set(G1_EARLY), set(G2_L19H4), set(G3_LATE)
    assert s1.isdisjoint(s2) and s1.isdisjoint(s3) and s2.isdisjoint(s3)
    assert (s1 | s2 | s3) == set(rt_mod.A2_SUPPRESSORS_8)
    assert len(s1) == 4 and len(s2) == 1 and len(s3) == 3

    # Reading checks
    assert decide_stack_reading(0.01, 0.05) == "STACKS"
    assert decide_stack_reading(-0.02, 0.03) == "NO_STACK"
    assert decide_stack_reading(0.0, 0.03) == "NO_STACK"
    assert decide_stack_reading(-0.05, -0.01) == "CLASH"

    # 3-assignment generator invariants
    its3 = generate_three_assign_dataset(SEED_WHICH_OLD, N_PER_CELL)
    assert len(its3) == 8 * N_PER_CELL
    for it in its3:
        qp = [t for t, (e, _v) in enumerate(it["stmts"]) if e == it["query_ent"]]
        assert qp == [it["k_first"], it["k_mid"], it["k_ans"]]
        assert it["k_mid"] - it["k_first"] >= 2 and it["k_ans"] - it["k_mid"] >= 2
        assert len(set(it["all_vals"])) == it["k_stmts"]
        assert all(1 <= v <= 9 for v in it["all_vals"])

    # Disjointness across all 28 datasets (36,280 prompts!)
    ds = verify_all_28_datasets_disjoint()
    assert len(ds) == 28

    print(json.dumps({
        "status": "SELF_TEST_PASS",
        "script_sha256": base_mod.sha256_file(Path(__file__)),
        "expected_rt_sha256": EXPECTED_RT_SHA,
        "expected_fc_sha256": EXPECTED_FC_SHA,
        "datasets_disjoint": len(ds),
        "total_prompts_disjoint": sum(int(v["n"]) for v in ds.values()),
        "digests": {
            k: ds[k]["prompts_sha256"][:12]
            for k in ("split_the_eight", "what_is_other", "stack_repaired_a2", "which_old_value_wins_3assign")
        },
        "elapsed_sec": round(time.time() - t0, 3),
    }), flush=True)


def run_all_addons(args: argparse.Namespace) -> None:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    verify_parent_shas()
    script_sha = base_mod.sha256_file(Path(__file__))
    device, dtype, env = cu_mod.setup_device_dtype("cuda:0", "bf16", args.cpu_threads)
    t_all = time.time()

    ckpt_dir = Path(args.ckpt_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    means_p = ckpt_dir / "a2_switchoff_means.pt"
    assert means_p.exists(), f"Missing {means_p}"
    means_sha = base_mod.sha256_file(means_p)
    ord_means = torch.load(means_p, map_location="cpu", weights_only=True)["ord_text_allpos_means_fp32"]

    r1_p = Path(args.confirm1_json)
    r1 = json.load(r1_p.open("r", encoding="utf-8"))
    best_key = r1["best_arm_1seed"]["arm_key"]
    best_delta_p = ckpt_dir / f"delta_{best_key}.pt"
    assert best_delta_p.exists(), f"Missing {best_delta_p}"

    tok = AutoTokenizer.from_pretrained(base_mod.MODEL_ID, local_files_only=args.local_files_only)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    bench = rt_mod.load_eval_benchmarks(args)
    pack = rt_mod.load_frames_pack_ids(args.frames_pack)

    model = AutoModelForCausalLM.from_pretrained(
        base_mod.MODEL_ID, dtype=dtype, attn_implementation="sdpa", local_files_only=args.local_files_only
    ).to(device)
    model.eval()
    base_sd_cpu = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    def _eval_other_and_cells(raw_its, tok_its, digit_id_list, base_hits_arr, boot_base):
        ext = gio_mod.extract_tread_digit_logits(model, tok_its, digit_id_list, pad_id, device, batch_size=args.batch_size)
        dlog = ext["digit_logits"]
        t1 = ext["top1_ids"]
        ans_ids = np.array([digit_id_list[int(it["ans_val"])] for it in tok_its], dtype=np.int32)
        vh = (t1 == ans_ids).astype(np.float64)
        cells = build_all_cells_and_slices(tok_its)
        ctbl = {}
        for ci, (cn, cm) in enumerate(cells):
            dec = decompose_other_answers(dlog, t1, digit_id_list, raw_its, cm)
            if base_hits_arr is not None:
                n10 = int(((vh[cm] == 1) & (base_hits_arr[cm] == 0)).sum())
                n01 = int(((vh[cm] == 0) & (base_hits_arr[cm] == 1)).sum())
                dec["delta_vocab_vs_base"] = p3_mod.boot_ci_975(vh[cm] - base_hits_arr[cm], seed=boot_base + ci * 17)
                dec["paired_win_loss"] = {"win": n10, "loss": n01, "mcnemar_p": round(float(cu_mod.exact_mcnemar_p(n10, n01)), 8)}
            ctbl[cn] = dec
        return ctbl, vh

    def _extract_st19_20_23(ll_tbl: dict[str, Any]) -> dict[str, Any]:
        out_m = {}
        for sn, rows in ll_tbl.items():
            r19, r20, r23, r28 = rows[19], rows[20], rows[23], rows[28]
            out_m[sn] = {
                "st19": {"after_block": r19["after_block"], "ll_margin": r19["ll_margin"], "ll_latest": r19["ll_latest"], "ll_stale": r19["ll_stale"]},
                "st20": {"after_block": r20["after_block"], "ll_margin": r20["ll_margin"], "ll_latest": r20["ll_latest"], "ll_stale": r20["ll_stale"]},
                "st23": {"after_block": r23["after_block"], "ll_margin": r23["ll_margin"], "ll_latest": r23["ll_latest"], "ll_stale": r23["ll_stale"]},
                "st28": {"after_block": r28["after_block"], "ll_margin": r28["ll_margin"], "ll_latest": r28["ll_latest"], "ll_stale": r28["ll_stale"]},
                "step_19_to_20_margin": round(float(r20["ll_margin"] - r19["ll_margin"]), 4),
                "step_20_to_23_margin": round(float(r23["ll_margin"] - r20["ll_margin"]), 4),
                "step_19_to_23_margin": round(float(r23["ll_margin"] - r19["ll_margin"]), 4),
            }
        return out_m

    # =========================================================================
    # 3a. SPLIT THE EIGHT (seed=20261229, N=1,280)
    # =========================================================================
    t0 = time.time()
    print(f"\n=== [3a] SPLIT THE EIGHT (seed={SEED_SPLIT_EIGHT}, N=1280, bf16) ===", flush=True)
    raw_3a = base_mod.generate_lookup_dataset(seed=SEED_SPLIT_EIGHT, n_per_cell=N_PER_CELL)
    dig_3a = cu_mod.prompts_sha256(raw_3a)
    tok_3a, d_ids = base_mod.tokenize_and_locate(raw_3a, tok)
    cu_mod.enrich_tok_items(tok_3a)

    arms_3a_spec = [
        ("as_is", ()),
        ("G1_L17H1_L17H2_L18H1_L18H2", G1_EARLY),
        ("G2_L19H4", G2_L19H4),
        ("G3_L21H10_L22H7_L22H8", G3_LATE),
        ("a2_allpos_ordmean_full8", rt_mod.A2_SUPPRESSORS_8),
    ]
    arms_3a = {}
    base_h_3a = None
    for ai, (anm, hlist) in enumerate(arms_3a_spec):
        if len(hlist) == 0:
            ev, vh = rt_mod.eval_lookup_full(model, tok_3a, d_ids, pad_id, device, batch_size=args.batch_size, boot_seed=BOOT_SEED_3A, with_lens_and_aim=True)
            ctbl, vh2 = _eval_other_and_cells(raw_3a, tok_3a, d_ids, None, BOOT_SEED_3A + 4000)
            assert np.array_equal(vh, vh2)
            base_h_3a = vh.copy()
        else:
            with rt_mod.mean_ablate_o_proj(model, hlist, ord_means, True, None, device, dtype):
                ev, vh = rt_mod.eval_lookup_full(
                    model, tok_3a, d_ids, pad_id, device, batch_size=args.batch_size,
                    base_hits=base_h_3a, boot_seed=BOOT_SEED_3A + ai * 500, with_lens_and_aim=True,
                )
                ctbl, vh2 = _eval_other_and_cells(raw_3a, tok_3a, d_ids, base_h_3a, BOOT_SEED_3A + 4000 + ai * 500)
                assert np.array_equal(vh, vh2)
        st_m = _extract_st19_20_23(ev["logit_lens_0_to_28"])
        arms_3a[anm] = {
            "heads": [f"L{l}H{h}" for l, h in hlist],
            "n_heads": len(hlist),
            "by_slice": ev["by_slice"],
            "all_cells_other_decomp": ctbl,
            "chooser_attention": ev["chooser_attention"],
            "st19_20_23_margins": st_m,
            "surge_by_slice": ev["surge_by_slice"],
            "logit_lens_0_to_28": ev["logit_lens_0_to_28"],
        }
        bs = ev["by_slice"]
        ca_py = ev["chooser_attention"]["python_assign_not_recent"]
        m_py = st_m["python_assign_not_recent"]
        m_pr = st_m["prose_ledger_not_recent"]
        print(
            f"  [{anm:<28}] all={bs['all_1280']['vocab_top1']:.4f} (oth={bs['all_1280']['shares_9d']['other']:.3f}) | "
            f"py={bs['python_assign_not_recent']['vocab_top1']:.4f} pr={bs['prose_ledger_not_recent']['vocab_top1']:.4f} "
            f"tbl={bs['table_rows_not_recent']['vocab_top1']:.4f} (oth={bs['table_rows_not_recent']['shares_9d']['other']:.3f}) | "
            f"py H5={ca_py['L19H5']['p_latest']:.3f}/{ca_py['L19H5']['p_stale']:.3f} H14={ca_py['L20H14']['p_latest']:.3f}/{ca_py['L20H14']['p_stale']:.3f} | "
            f"py st19/20/23={m_py['st19']['ll_margin']:+.2f}/{m_py['st20']['ll_margin']:+.2f}/{m_py['st23']['ll_margin']:+.2f} | "
            f"pr st19/20/23={m_pr['st19']['ll_margin']:+.2f}/{m_pr['st20']['ll_margin']:+.2f}/{m_pr['st23']['ll_margin']:+.2f}",
            flush=True,
        )

    rep_3a = {
        "status": "OK",
        "authority_ref": "Author Note 2026-12-06 ~02:50 PT, Item 3a (SPLIT THE EIGHT: G1/G2/G3 all-pos ordmean)",
        "zero_text_stored": True,
        "script_sha256": script_sha,
        "means_file_sha256": means_sha,
        "dataset": {"name": "split_the_eight", "seed": SEED_SPLIT_EIGHT, "n": len(tok_3a), "prompts_sha256": dig_3a},
        "groups": {
            "G1": [f"L{l}H{h}" for l, h in G1_EARLY],
            "G2": [f"L{l}H{h}" for l, h in G2_L19H4],
            "G3": [f"L{l}H{h}" for l, h in G3_LATE],
        },
        "arms": arms_3a,
        "runtime_env": env,
        "elapsed_sec": round(time.time() - t0, 2),
    }
    sha_3a = cu_mod.check_privacy_and_write(rep_3a, out_dir / "exploratory_qwen06b_addon_3a_split_eight_report.json")
    print(f"[3a DONE] sha={sha_3a[:12]} elapsed={rep_3a['elapsed_sec']:.1f}s", flush=True)

    # =========================================================================
    # 3b. WHAT IS "OTHER" (fresh seed=20261230, N=1,280)
    # =========================================================================
    t0 = time.time()
    print(f"\n=== [3b] WHAT IS 'OTHER' (seed={SEED_WHAT_IS_OTHER}, N=1280, bf16) ===", flush=True)
    raw_3b = base_mod.generate_lookup_dataset(seed=SEED_WHAT_IS_OTHER, n_per_cell=N_PER_CELL)
    dig_3b = cu_mod.prompts_sha256(raw_3b)
    tok_3b, d_ids_b = base_mod.tokenize_and_locate(raw_3b, tok)
    cu_mod.enrich_tok_items(tok_3b)

    ctbl_base_3b, vh_base_3b = _eval_other_and_cells(raw_3b, tok_3b, d_ids_b, None, BOOT_SEED_3B)
    with rt_mod.mean_ablate_o_proj(model, rt_mod.A2_SUPPRESSORS_8, ord_means, True, None, device, dtype):
        ctbl_a2_3b, vh_a2_3b = _eval_other_and_cells(raw_3b, tok_3b, d_ids_b, vh_base_3b, BOOT_SEED_3B + 1000)

    for tag, ct in [("as_is", ctbl_base_3b), ("a2_allpos_ordmean", ctbl_a2_3b)]:
        print(f"  -- {tag} (seed={SEED_WHAT_IS_OTHER}) --", flush=True)
        for cn in [
            "all_1280", "all_not_recent", "all_most_recent",
            "python_assign_not_recent", "python_assign_most_recent",
            "prose_ledger_not_recent", "prose_ledger_most_recent",
            "kv_log_not_recent", "kv_log_most_recent",
            "table_rows_not_recent", "table_rows_most_recent",
        ]:
            s = ct[cn]["forced_9d_shares"]
            c = ct[cn]["forced_9d_counts"]
            print(
                f"    {cn:<26} L={s['latest']:.3f} S={s['stale']:.3f} R={s['recency']:.3f} | "
                f"OTH={s['other_total']:.3f} ({c['other_total']:3d}) = "
                f"(i)diffVar={s['other_i_diff_var_nonrec']:.3f} ({c['other_i_diff_var_nonrec']:3d}, t0={c['other_i_sub_first_stmt_t0']:3d}) + "
                f"(ii)absent={s['other_ii_absent_from_prompt']:.3f} ({c['other_ii_absent_from_prompt']:3d}) | "
                f"diffVar+R={s['diff_var_incl_recency']:.3f}",
                flush=True,
            )

    rep_3b = {
        "status": "OK",
        "authority_ref": "Author Note 2026-12-06 ~02:50 PT, Item 3b (WHAT IS 'OTHER': diff-var vs absent from prompt, descriptive)",
        "zero_text_stored": True,
        "script_sha256": script_sha,
        "means_file_sha256": means_sha,
        "dataset": {"name": "what_is_other", "seed": SEED_WHAT_IS_OTHER, "n": len(tok_3b), "prompts_sha256": dig_3b},
        "definition_note": (
            "forced_9d partitions {1..9} into latest + stale + recency + other_total == 1.0 exactly, "
            "where other_total == (i) other_i_diff_var_nonrec + (ii) other_ii_absent_from_prompt. "
            "diff_var_incl_recency = recency + other_i_diff_var_nonrec includes the final-statement distractor on not_recent items."
        ),
        "arms": {
            "as_is": {"by_cell": ctbl_base_3b},
            "a2_allpos_ordmean": {
                "heads": [f"L{l}H{h}" for l, h in rt_mod.A2_SUPPRESSORS_8],
                "by_cell": ctbl_a2_3b,
            },
        },
        "runtime_env": env,
        "elapsed_sec": round(time.time() - t0, 2),
    }
    sha_3b = cu_mod.check_privacy_and_write(rep_3b, out_dir / "exploratory_qwen06b_addon_3b_what_is_other_report.json")
    print(f"[3b DONE] sha={sha_3b[:12]} elapsed={rep_3b['elapsed_sec']:.1f}s", flush=True)

    # =========================================================================
    # 3c. STACK (fresh seed=20261231, N=1,280)
    # =========================================================================
    t0 = time.time()
    print(f"\n=== [3c] STACK (repaired {best_key} + a2_allpos_ordmean, seed={SEED_STACK}, N=1280, bf16) ===", flush=True)
    raw_3c = base_mod.generate_lookup_dataset(seed=SEED_STACK, n_per_cell=N_PER_CELL)
    dig_3c = cu_mod.prompts_sha256(raw_3c)
    tok_3c, d_ids_c = base_mod.tokenize_and_locate(raw_3c, tok)
    cu_mod.enrich_tok_items(tok_3c)

    def _eval_stack_arm(tag: str, ref_unt: np.ndarray | None, ref_rep: np.ndarray | None, seed_off: int, is_nll: bool = True):
        ev, vh = rt_mod.eval_lookup_full(
            model, tok_3c, d_ids_c, pad_id, device, batch_size=args.batch_size,
            base_hits=ref_unt, boot_seed=BOOT_SEED_3C + seed_off, with_lens_and_aim=False,
        )
        ctbl, vh2 = _eval_other_and_cells(raw_3c, tok_3c, d_ids_c, ref_rep, BOOT_SEED_3C + 8000 + seed_off)
        assert np.array_equal(vh, vh2)
        wt2_v = vlt_v = None
        if is_nll:
            wt2_v, _ = sync_mod._eval_wikitext2_nll(model, tok, bench["wt2_lines"])
            vlt_v, _ = sync_mod._eval_lm_nll_per_item(model, tok, bench["vault_texts"])
        out_r: dict[str, Any] = {
            "by_slice": ev["by_slice"],
            "all_cells_other_decomp_vs_repaired": ctbl,
            "wt2_nll_bf16": round(float(wt2_v), 6) if wt2_v is not None else None,
            "vault_nll_bf16": round(float(vlt_v), 6) if vlt_v is not None else None,
        }
        if ref_rep is not None:
            slices_c = lwm_mod.build_standard_slices(tok_3c)
            vs_rep = {}
            for si, (sn, m) in enumerate(slices_c):
                n10 = int(((vh[m] == 1) & (ref_rep[m] == 0)).sum())
                n01 = int(((vh[m] == 0) & (ref_rep[m] == 1)).sum())
                vs_rep[sn] = {
                    "delta_boot": p3_mod.boot_ci_975(vh[m] - ref_rep[m], seed=BOOT_SEED_3C + 15000 + seed_off + si * 11),
                    "win": n10, "loss": n01,
                    "mcnemar_p": round(float(cu_mod.exact_mcnemar_p(n10, n01)), 8),
                }
            out_r["paired_vs_repaired"] = vs_rep
        return out_r, vh

    # Untouched
    model.load_state_dict(base_sd_cpu, strict=True)
    st_unt, vh_unt = _eval_stack_arm("untouched_step0", None, None, 0)
    with rt_mod.mean_ablate_o_proj(model, rt_mod.A2_SUPPRESSORS_8, ord_means, True, None, device, dtype):
        st_unt_a2, vh_unt_a2 = _eval_stack_arm("untouched_plus_a2_ordmean", vh_unt, None, 200)

    # Repaired best arm s101
    dm_best = rt_mod.apply_saved_delta(model, base_sd_cpu, best_delta_p)
    st_rep, vh_rep = _eval_stack_arm(f"repaired_{best_key}", vh_unt, None, 400)
    # Primary STACK: exact pre-saved a2_allpos_ordmean on top of repaired s101
    with rt_mod.mean_ablate_o_proj(model, rt_mod.A2_SUPPRESSORS_8, ord_means, True, None, device, dtype):
        st_stack_prim, vh_sp = _eval_stack_arm("repaired_plus_a2_ordmean_primary", vh_unt, vh_rep, 600)

    # Secondary descriptive: (1) ordmean re-captured on repaired s101; (2) a2 minus L19H4 (7 heads)
    rep_ord_means, rep_ord_toks = capture_ord_means_for_heads(model, rt_mod.A2_SUPPRESSORS_8, pack, pad_id, device, n_passages=256)
    with rt_mod.mean_ablate_o_proj(model, rt_mod.A2_SUPPRESSORS_8, rep_ord_means, True, None, device, dtype):
        st_stack_repm, _ = _eval_stack_arm("repaired_plus_a2_repaired_ordmean_desc", vh_unt, vh_rep, 800)
    with rt_mod.mean_ablate_o_proj(model, A2_NO_L19H4, ord_means, True, None, device, dtype):
        st_stack_no4, _ = _eval_stack_arm("repaired_plus_a2_no_L19H4_desc", vh_unt, vh_rep, 1000)

    w_u, v_u = st_unt["wt2_nll_bf16"], st_unt["vault_nll_bf16"]
    w_r, v_r = st_rep["wt2_nll_bf16"], st_rep["vault_nll_bf16"]
    stack_arms = {
        "untouched_step0": st_unt,
        "untouched_plus_a2_ordmean": st_unt_a2,
        "repaired_best_s101": st_rep,
        "repaired_plus_a2_ordmean_primary": st_stack_prim,
        "repaired_plus_a2_repaired_ordmean_desc": st_stack_repm,
        "repaired_plus_a2_no_L19H4_desc": st_stack_no4,
    }
    for anm, ar in stack_arms.items():
        ar["delta_nll_vs_untouched"] = {
            "wt2": round(ar["wt2_nll_bf16"] - w_u, 6),
            "vault": round(ar["vault_nll_bf16"] - v_u, 6),
        }
        ar["delta_nll_vs_repaired"] = {
            "wt2": round(ar["wt2_nll_bf16"] - w_r, 6),
            "vault": round(ar["vault_nll_bf16"] - v_r, 6),
        }
        bs = ar["by_slice"]
        vsr = ar.get("paired_vs_repaired", {}).get("all_1280")
        vstr = f" | vs_rep={vsr['delta_boot']['mean']:+.4f} {vsr['delta_boot']['ci975_bonf']} (w/l={vsr['win']}/{vsr['loss']})" if vsr else ""
        print(
            f"  [{anm:<38}] all={bs['all_1280']['vocab_top1']:.4f} py={bs['python_assign_not_recent']['vocab_top1']:.4f} "
            f"tbl={bs['table_rows_not_recent']['vocab_top1']:.4f} pr={bs['prose_ledger_not_recent']['vocab_top1']:.4f} "
            f"| dW_u={ar['delta_nll_vs_untouched']['wt2']:+.5f} dV_u={ar['delta_nll_vs_untouched']['vault']:+.5f}{vstr}",
            flush=True,
        )

    prim_all = st_stack_prim["paired_vs_repaired"]["all_1280"]
    stack_verdict = decide_stack_reading(prim_all["delta_boot"]["ci975_bonf"][0], prim_all["delta_boot"]["ci975_bonf"][1])
    rep_3c = {
        "status": "OK",
        "authority_ref": "Author Note 2026-12-06 ~02:50 PT, Item 3c (STACK: a2_allpos_ordmean on top of repaired best s101)",
        "zero_text_stored": True,
        "script_sha256": script_sha,
        "means_file_sha256": means_sha,
        "repaired_arm_key": best_key,
        "repaired_delta_meta": dm_best,
        "repaired_ordmean_toks_desc": rep_ord_toks,
        "dataset": {"name": "stack_repaired_a2", "seed": SEED_STACK, "n": len(tok_3c), "prompts_sha256": dig_3c},
        "preregistered_reading": {
            "verdict": stack_verdict,
            "primary_slice": "all_1280",
            "primary_contrast": "repaired_plus_a2_ordmean_primary - repaired_best_s101",
            "all_1280_paired": prim_all,
            "repaired_all_1280": st_rep["by_slice"]["all_1280"]["vocab_top1"],
            "stacked_all_1280": st_stack_prim["by_slice"]["all_1280"]["vocab_top1"],
            "note_overlap_head": "L19H4 is present in both S4 (retrained) and a2 (8-head switch-off).",
        },
        "arms": stack_arms,
        "runtime_env": env,
        "elapsed_sec": round(time.time() - t0, 2),
    }
    sha_3c = cu_mod.check_privacy_and_write(rep_3c, out_dir / "exploratory_qwen06b_addon_3c_stack_report.json")
    print(f"[3c DONE] verdict={stack_verdict} | sha={sha_3c[:12]} elapsed={rep_3c['elapsed_sec']:.1f}s", flush=True)

    # =========================================================================
    # 3d. WHICH OLD VALUE WINS (fresh seed=20261232, N=1,280, 3-assignment items, untouched)
    # =========================================================================
    t0 = time.time()
    print(f"\n=== [3d] WHICH OLD VALUE WINS (3-assign, seed={SEED_WHICH_OLD}, N=1280, untouched bf16) ===", flush=True)
    model.load_state_dict(base_sd_cpu, strict=True)
    raw_3d = generate_three_assign_dataset(seed=SEED_WHICH_OLD, n_per_cell=N_PER_CELL)
    dig_3d = cu_mod.prompts_sha256(raw_3d)
    tok_3d, d_ids_d = base_mod.tokenize_and_locate(raw_3d, tok)
    cu_mod.enrich_tok_items(tok_3d)
    n3 = len(tok_3d)
    assert n3 == 8 * N_PER_CELL

    # Eager single pass to collect digit logits, vocab top-1, AND chooser attention on first / middle / latest
    digit_ids_t = torch.tensor(d_ids_d, dtype=torch.long, device=device)
    id_to_dig = {int(tid): d for d, tid in enumerate(d_ids_d)}
    dlog3 = np.empty((n3, 10), dtype=np.float32)
    t1_3 = np.empty(n3, dtype=np.int32)
    mon = rt_mod.MONITOR_HEADS
    att_f = {f"L{l}H{h}": np.zeros(n3, dtype=np.float64) for l, h in mon}
    att_m = {f"L{l}H{h}": np.zeros(n3, dtype=np.float64) for l, h in mon}
    att_l = {f"L{l}H{h}": np.zeros(n3, dtype=np.float64) for l, h in mon}
    att_0 = {f"L{l}H{h}": np.zeros(n3, dtype=np.float64) for l, h in mon}

    orig_impl = model.config._attn_implementation
    model.config._attn_implementation = "eager"
    order3 = sorted(range(n3), key=lambda i: len(tok_3d[i]["input_ids"]))
    try:
        with torch.inference_mode():
            for s0 in range(0, n3, args.batch_size):
                ix = order3[s0 : s0 + args.batch_size]
                bs_ = len(ix)
                ml = max(len(tok_3d[g]["input_ids"]) for g in ix)
                inp = torch.full((bs_, ml), pad_id, dtype=torch.long, device=device)
                att = torch.zeros((bs_, ml), dtype=torch.long, device=device)
                tr_l = [int(tok_3d[g]["t_read"]) for g in ix]
                for j, g in enumerate(ix):
                    ids = tok_3d[g]["input_ids"]
                    inp[j, : len(ids)] = torch.tensor(ids, dtype=torch.long, device=device)
                    att[j, : len(ids)] = 1
                out_e = model(input_ids=inp, attention_mask=att, output_attentions=True, use_cache=False)
                tr_t = torch.tensor(tr_l, dtype=torch.long, device=device)
                lg = out_e.logits[torch.arange(bs_, device=device), tr_t, :].float()
                t1_b = lg.argmax(dim=-1).cpu().numpy()
                db_b = lg[:, digit_ids_t].cpu().numpy()
                for j, g in enumerate(ix):
                    t1_3[g] = int(t1_b[j])
                    dlog3[g] = db_b[j]
                for l, h in mon:
                    ht = f"L{l}H{h}"
                    al = out_e.attentions[l][:, h, :, :].float()
                    for j, g in enumerate(ix):
                        it_t = tok_3d[g]
                        it_r = raw_3d[g]
                        row = al[j, tr_l[j], :].cpu().numpy()
                        vp = it_t["all_val_pos"]
                        pf = int(vp[int(it_r["k_first"])])
                        pm = int(vp[int(it_r["k_mid"])])
                        pl = int(vp[int(it_r["k_ans"])])
                        assert pl == int(it_t["pos_prev"])
                        assert [pf, pm] == [int(x) for x in it_t["pos_stale"]] and pf < pm < pl
                        att_f[ht][g] = float(row[pf])
                        att_m[ht][g] = float(row[pm])
                        att_l[ht][g] = float(row[pl])
                        att_0[ht][g] = float(row[0])
                del out_e, lg
    finally:
        model.config._attn_implementation = orig_impl

    def _summarize_3d(mask: np.ndarray, bseed: int) -> dict[str, Any]:
        idxs = np.where(mask)[0]
        nn = len(idxs)
        is_f9 = np.zeros(nn, dtype=np.float64)
        is_m9 = np.zeros(nn, dtype=np.float64)
        is_l9 = np.zeros(nn, dtype=np.float64)
        c9 = {"first": 0, "middle": 0, "latest": 0, "recency": 0, "other_var_nonrec": 0, "absent": 0}
        cv = {"first": 0, "middle": 0, "latest": 0, "recency": 0, "other_var_nonrec": 0, "absent": 0, "digit_zero": 0, "non_digit": 0}
        lf_v, lm_v, ll_v = [], [], []
        for ii, g in enumerate(idxs):
            it = raw_3d[int(g)]
            vf, vm, vl, vr = int(it["val_first"]), int(it["val_mid"]), int(it["ans_val"]), int(it["rec_val"])
            is_rec = bool(it["is_recent"])
            ov = {int(it["stmts"][k][1]) for k in it["other_stmt_idxs"]}
            lf_v.append(float(dlog3[int(g), vf]))
            lm_v.append(float(dlog3[int(g), vm]))
            ll_v.append(float(dlog3[int(g), vl]))
            d9 = int(np.argmax(dlog3[int(g), 1:10])) + 1
            if d9 == vf:
                c9["first"] += 1; is_f9[ii] = 1.0
            elif d9 == vm:
                c9["middle"] += 1; is_m9[ii] = 1.0
            elif d9 == vl:
                c9["latest"] += 1; is_l9[ii] = 1.0
            elif (not is_rec) and d9 == vr:
                c9["recency"] += 1
            elif d9 in ov:
                c9["other_var_nonrec"] += 1
            else:
                c9["absent"] += 1
            tid = int(t1_3[int(g)])
            if tid not in id_to_dig:
                cv["non_digit"] += 1
            else:
                dv = id_to_dig[tid]
                if dv == 0:
                    cv["digit_zero"] += 1
                elif dv == vf:
                    cv["first"] += 1
                elif dv == vm:
                    cv["middle"] += 1
                elif dv == vl:
                    cv["latest"] += 1
                elif (not is_rec) and dv == vr:
                    cv["recency"] += 1
                elif dv in ov:
                    cv["other_var_nonrec"] += 1
                else:
                    cv["absent"] += 1
        assert sum(c9.values()) == nn and sum(cv.values()) == nn
        oth9_all = c9["recency"] + c9["other_var_nonrec"] + c9["absent"]
        othv_all = cv["recency"] + cv["other_var_nonrec"] + cv["absent"] + cv["digit_zero"] + cv["non_digit"]
        n_old = c9["first"] + c9["middle"]
        old_arr = np.array([1.0] * c9["first"] + [0.0] * c9["middle"], dtype=np.float64)
        cond_f = p3_mod.boot_ci_975(old_arr, seed=bseed + 3) if n_old > 0 else None
        return {
            "n": nn,
            "four_way_shares_9d": {
                "first": round(c9["first"] / nn, 6),
                "middle": round(c9["middle"] / nn, 6),
                "latest": round(c9["latest"] / nn, 6),
                "other_all": round(oth9_all / nn, 6),
            },
            "four_way_shares_vocab": {
                "first": round(cv["first"] / nn, 6),
                "middle": round(cv["middle"] / nn, 6),
                "latest": round(cv["latest"] / nn, 6),
                "other_all": round(othv_all / nn, 6),
            },
            "detailed_counts_9d": c9,
            "detailed_shares_9d": {k: round(v / nn, 6) for k, v in c9.items()},
            "detailed_counts_vocab": cv,
            "first_minus_middle_9d_boot": p3_mod.boot_ci_975(is_f9 - is_m9, seed=bseed + 1),
            "among_old_values_9d": {
                "n_old": n_old,
                "n_first": c9["first"],
                "n_middle": c9["middle"],
                "share_first_boot": cond_f,
                "share_middle": round(c9["middle"] / n_old, 6) if n_old > 0 else None,
                "exact_binom_p_vs_half": round(exact_binom_two_sided(c9["first"], n_old), 8),
            },
            "mean_logit_margins": {
                "latest_minus_first": round(float(np.mean(np.array(ll_v) - np.array(lf_v))), 4),
                "latest_minus_middle": round(float(np.mean(np.array(ll_v) - np.array(lm_v))), 4),
                "first_minus_middle": round(float(np.mean(np.array(lf_v) - np.array(lm_v))), 4),
            },
            "chooser_attention": {
                f"L{l}H{h}": {
                    "p_first": round(float(att_f[f"L{l}H{h}"][idxs].mean()), 5),
                    "p_middle": round(float(att_m[f"L{l}H{h}"][idxs].mean()), 5),
                    "p_latest": round(float(att_l[f"L{l}H{h}"][idxs].mean()), 5),
                    "p_tok0": round(float(att_0[f"L{l}H{h}"][idxs].mean()), 5),
                }
                for l, h in mon
            },
        }

    by_cell_3d = {}
    for ci, (cn, cm) in enumerate(build_all_cells_and_slices(tok_3d)):
        by_cell_3d[cn] = _summarize_3d(cm, BOOT_SEED_3D + ci * 31)
        s4 = by_cell_3d[cn]["four_way_shares_9d"]
        ao = by_cell_3d[cn]["among_old_values_9d"]
        h5 = by_cell_3d[cn]["chooser_attention"]["L19H5"]
        h14 = by_cell_3d[cn]["chooser_attention"]["L20H14"]
        sf = f"{ao['share_first_boot']['mean']:.3f}" if ao["share_first_boot"] else "n/a  "
        print(
            f"  {cn:<26} 1st={s4['first']:.3f} mid={s4['middle']:.3f} lat={s4['latest']:.3f} oth={s4['other_all']:.3f} | "
            f"1st/(1st+mid)={sf} ({ao['n_first']:3d}/{ao['n_old']:3d}, p={ao['exact_binom_p_vs_half']:.2g}) | "
            f"H5={h5['p_first']:.2f}/{h5['p_middle']:.2f}/{h5['p_latest']:.2f} H14={h14['p_first']:.2f}/{h14['p_middle']:.2f}/{h14['p_latest']:.2f}",
            flush=True,
        )

    by_k_3d = {}
    for kk in (6, 7):
        mk = np.array([int(it["k_stmts"]) == kk and (not bool(it["is_recent"])) and it["layout"] == "python_assign" for it in raw_3d], dtype=bool)
        by_k_3d[f"python_nr_k{kk}"] = _summarize_3d(mk, BOOT_SEED_3D + 5000 + kk * 17)
        ma = np.array([int(it["k_stmts"]) == kk and (not bool(it["is_recent"])) for it in raw_3d], dtype=bool)
        by_k_3d[f"all_nr_k{kk}"] = _summarize_3d(ma, BOOT_SEED_3D + 6000 + kk * 17)

    rep_3d = {
        "status": "OK",
        "authority_ref": "Author Note 2026-12-06 ~02:50 PT, Item 3d (WHICH OLD VALUE WINS: 3-assignment items, untouched, descriptive)",
        "zero_text_stored": True,
        "script_sha256": script_sha,
        "dataset": {
            "name": "which_old_value_wins_3assign",
            "seed": SEED_WHICH_OLD,
            "n": n3,
            "n_per_cell": N_PER_CELL,
            "k_stmts_values": [6, 7],
            "prompts_sha256": dig_3d,
        },
        "by_cell": by_cell_3d,
        "by_k_stmts_not_recent": by_k_3d,
        "runtime_env": env,
        "elapsed_sec": round(time.time() - t0, 2),
    }
    sha_3d = cu_mod.check_privacy_and_write(rep_3d, out_dir / "exploratory_qwen06b_addon_3d_which_old_value_wins_report.json")
    print(f"[3d DONE] sha={sha_3d[:12]} elapsed={rep_3d['elapsed_sec']:.1f}s | ALL_ADDONS_ELAPSED={time.time()-t_all:.1f}s", flush=True)


def main() -> None:
    warnings.filterwarnings("ignore", message=".*copying from a non-meta parameter.*")
    ap = argparse.ArgumentParser(description="Post-CODING-CHECK Add-Ons 3a/3b/3c/3d")
    ap.add_argument("--mode", choices=("self_test", "run_all"), required=True)
    ap.add_argument("--cpu-threads", type=int, default=4)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--frames-pack", type=str, default="/tmp/livesync_dreamer/data/live_sync_frames_pack.npz")
    ap.add_argument("--wikitext2-json", type=str, default="/tmp/livesync_dreamer/data/wikitext2_raw_test.json")
    ap.add_argument("--vault-jsonl", type=str, default="/tmp/livesync_dreamer/data/fresh_code_vault_1000.jsonl")
    ap.add_argument("--humaneval-json", type=str, default="/tmp/livesync_dreamer/data/humaneval_164.json")
    ap.add_argument("--mbpp-json", type=str, default="/tmp/livesync_dreamer/data/sanitized-mbpp.json")
    ap.add_argument("--ckpt-dir", type=str, default="")
    ap.add_argument("--confirm1-json", type=str, default="")
    ap.add_argument("--out-dir", type=str, default="")
    ap.add_argument("--local-files-only", action="store_true")
    args = ap.parse_args()
    if args.mode == "self_test":
        mode_self_test()
    elif args.mode == "run_all":
        run_all_addons(args)


if __name__ == "__main__":
    main()
