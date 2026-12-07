#!/usr/bin/env python3
"""
Exploratory Phase G1(i) — HOW THE MODEL READS THE TABLE (`google/gemma-4-E2B-it` & `-Base` ref).

Authority:
  AUTHOR'S NOTE (2026-12-07 ~10:10 PT) (paper agent), Phase G1(i) (forward-only).
  Zero training, exploratory, zero paper/ edits, zero raw prompt/reply text stored.

Part (i): Exact chance class-5 (digit not in prompt) rate on s3a:table_rows_not_recent
  and s3a:table_rows_recent (n=160 each; uniform 1..9 and uniform 0..9, overall and by
  k_stmts in {6, 7}), beside the observed G1(h) rate + exact binomial p-values.

Part (ii): Same 160 items per cell, bit-identical table header & rows, only last line changes:
  - E0: "now | <name> | "                           (as now)
  - E1: "latest | <name> | "                        (row label 'now' -> 'latest')
  - E2: "Latest value of <name>: "                  (last row removed; line placed in its spot)
  - E3: "In the table above, what is the most recent value of <name>? " (plain question)
  Placement (exact ~10:10 PT rule):
    * primary: ending sits where E0's last row sits inside the user turn (raw_prompt.rstrip());
      assistant turn & prefilled answer stem ("Answer: ") are bit-identical across E0..E3.
    * raw: ending is the last text before the answer token, with single trailing space matching
      G1(b)'s spacing rule (Gemma-4 digit tokens do not absorb a leading space).
      (Descriptive raw companion `E3_raw_stem` appending "\nAnswer: " also logged with no bar.)
  Strictly ONE GPU model loaded at a time:
    1. google/gemma-4-E2B-it@4adf1574 (primary + raw) -> unloaded cleanly
    2. google/gemma-4-E2B@433813a6    (raw reference)

Registered Readings (primary form, untouched chat):
  - TABLE_READ_AS_NEW_ROW: at least one of E1..E3 lifts primary acc >= 0.50 on BOTH cells,
    AND on both cells class-5 answers are < 0.15 of all items (OR < 0.30 of wrong when >= 10 wrong).
  - TABLE_FAULT_REAL: every ending stays < 0.20 on BOTH cells in primary form.
  - MIXED otherwise.

Referee prediction (~10:10 PT, logged before running):
  TABLE_READ_AS_NEW_ROW, observed class-5 rate far above chance (~0.22..0.33 from 1..9), E3 best.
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
from scipy import stats

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import run_exploratory_gap_census_and_teacher_aim_cuda as gc_mod  # noqa: E402
import run_exploratory_gemma4_e2b_it_g1_find_cuda as g1_mod  # noqa: E402
import run_exploratory_gemma4_e2b_it_g1h_error_audit_cuda as g1h_mod  # noqa: E402
import run_exploratory_gemma4_e2b_it_g2_step1_stack_cuda as g2s1_mod  # noqa: E402
import run_exploratory_gemma4_e2b_repair_pilot_cuda as gp_mod  # noqa: E402

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

REV_E2B_IT = g1_mod.REV_E2B_IT
REV_E2B_BASE = gp_mod.GEMMA_E2B_REV
PAD_ID = g1_mod.PAD_ID
BOS_ID = g1_mod.BOS_ID

ENDINGS_REG: tuple[str, ...] = ("E0", "E1", "E2", "E3")
CELLS: tuple[str, ...] = ("s3a:table_rows_not_recent", "s3a:table_rows_recent")

ENDING_SPECS: dict[str, str] = {
    "E0": "now | <name> | ",
    "E1": "latest | <name> | ",
    "E2": "Latest value of <name>: ",
    "E3": "In the table above, what is the most recent value of <name>? ",
    "E3_raw_stem": "In the table above, what is the most recent value of <name>?\nAnswer: ",
}

REFEREE_PRED = (
    "TABLE_READ_AS_NEW_ROW, with the observed class-5 rate far above chance "
    "(chance about 0.22 to 0.33 from 1 to 9), and E3 the best ending."
)


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def replace_table_ending(orig_prompt: str, query_ent: str, ending_key: str) -> str:
    """Replace only the final line `now | <name> | ` of a table_rows prompt."""
    old_tail = f"now | {query_ent} | "
    assert orig_prompt.endswith(old_tail), "Unexpected table_rows prompt ending!"
    body = orig_prompt[: -len(old_tail)]
    assert body.startswith("day | entity | value\n") and body.endswith("\n")
    new_tail = ENDING_SPECS[ending_key].replace("<name>", query_ent)
    return body + new_tail


def c5_clause_ok(cell_res: dict[str, Any]) -> dict[str, Any]:
    """~10:10 PT class-5 clause: c5/N < 0.15 OR (n_wrong >= 10 and c5/n_wrong < 0.30)."""
    n = int(cell_res["n_items"])
    nw = int(cell_res["n_wrong"])
    c5 = int(cell_res["wrong_counts"]["c5_digit_not_in_prompt"])
    frac_all = c5 / float(n)
    frac_wrong = (c5 / float(nw)) if nw > 0 else 0.0
    lt_015_all = frac_all < 0.15 - 1e-12
    lt_030_wrong = (nw >= 10) and (frac_wrong < 0.30 - 1e-12)
    return {
        "c5_count": c5,
        "n_items": n,
        "n_wrong": nw,
        "c5_frac_of_all": round(frac_all, 5),
        "c5_frac_of_wrong": round(frac_wrong, 5),
        "lt_015_of_all": bool(lt_015_all),
        "lt_030_of_wrong_if_ge10": bool(lt_030_wrong),
        "clause_pass": bool(lt_015_all or lt_030_wrong),
    }


def decide_g1i_verdict(pri_by_ending: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Apply fixed ~10:10 PT reading rules on untouched chat (primary form)."""
    per_e: dict[str, Any] = {}
    passing_e13: list[str] = []
    all_lt_020_all4 = True
    all_lt_020_e13 = True
    for ek in ENDINGS_REG:
        r_nr = pri_by_ending[ek]["s3a:table_rows_not_recent"]
        r_rc = pri_by_ending[ek]["s3a:table_rows_recent"]
        a_nr, a_rc = float(r_nr["acc"]), float(r_rc["acc"])
        c5_nr, c5_rc = c5_clause_ok(r_nr), c5_clause_ok(r_rc)
        both_ge_050 = (a_nr >= 0.50 - 1e-12) and (a_rc >= 0.50 - 1e-12)
        both_c5_ok = c5_nr["clause_pass"] and c5_rc["clause_pass"]
        both_lt_020 = (a_nr < 0.20 - 1e-12) and (a_rc < 0.20 - 1e-12)
        if not both_lt_020:
            all_lt_020_all4 = False
            if ek != "E0":
                all_lt_020_e13 = False
        passes_new_row = bool(both_ge_050 and both_c5_ok)
        if ek != "E0" and passes_new_row:
            passing_e13.append(ek)
        per_e[ek] = {
            "acc_not_recent": round(a_nr, 5),
            "acc_recent": round(a_rc, 5),
            "acc_mean": round(0.5 * (a_nr + a_rc), 5),
            "both_ge_050": bool(both_ge_050),
            "both_lt_020": bool(both_lt_020),
            "c5_not_recent": c5_nr,
            "c5_recent": c5_rc,
            "passes_new_row_rule": passes_new_row,
        }

    if passing_e13:
        label = "TABLE_READ_AS_NEW_ROW"
    elif all_lt_020_all4:
        label = "TABLE_FAULT_REAL"
    else:
        label = "MIXED"

    best_e13 = max(("E1", "E2", "E3"), key=lambda e: (per_e[e]["acc_mean"], -per_e[e]["c5_not_recent"]["c5_frac_of_all"]))
    return {
        "label": label,
        "passing_endings_E1_to_E3": passing_e13,
        "all_endings_E0_to_E3_lt_020": bool(all_lt_020_all4),
        "all_endings_E1_to_E3_lt_020": bool(all_lt_020_e13),
        "best_ending_E1_to_E3": best_e13,
        "best_ending_mean_primary_acc": per_e[best_e13]["acc_mean"],
        "per_ending": per_e,
        "referee_checks": {
            "label_is_TABLE_READ_AS_NEW_ROW": label == "TABLE_READ_AS_NEW_ROW",
            "best_ending_is_E3": best_e13 == "E3",
        },
    }


def compute_part_i_chance(items: list[dict[str, Any]], obs_c5_count: int) -> dict[str, Any]:
    """Exact chance rate of class-5 (digit not in prompt) under uniform 1..9 and 0..9."""
    n = len(items)
    d19 = set("123456789")
    d09 = set("0123456789")
    abs19, abs09 = [], []
    by_k: dict[int, list[float]] = {}
    for x in items:
        present = {str(v) for _, v in x["stmts"]}
        assert "0" not in present and len(present) == int(x["k_stmts"])
        r19 = len(d19 - present) / 9.0
        r09 = len(d09 - present) / 10.0
        abs19.append(r19)
        abs09.append(r09)
        by_k.setdefault(int(x["k_stmts"]), []).append(r19)
    m19 = float(np.mean(abs19))
    m09 = float(np.mean(abs09))
    obs_rate = obs_c5_count / float(n)
    p19 = float(stats.binomtest(obs_c5_count, n, p=m19, alternative="greater").pvalue)
    p09 = float(stats.binomtest(obs_c5_count, n, p=m09, alternative="greater").pvalue)
    return {
        "n_items": n,
        "by_k_stmts": {
            str(k): {
                "n": len(vs),
                "n_absent_of_1_to_9": 9 - k,
                "chance_1_to_9": round((9 - k) / 9.0, 5),
                "chance_0_to_9": round((10 - k) / 10.0, 5),
            }
            for k, vs in sorted(by_k.items())
        },
        "mean_chance_c5_uniform_1_to_9": round(m19, 5),
        "mean_chance_c5_uniform_0_to_9": round(m09, 5),
        "observed_g1h_c5_count": obs_c5_count,
        "observed_g1h_c5_rate_of_all": round(obs_rate, 5),
        "ratio_obs_over_chance_1_to_9": round(obs_rate / m19, 3),
        "ratio_obs_over_chance_0_to_9": round(obs_rate / m09, 3),
        "binom_p_vs_1_to_9": f"{p19:.3e}",
        "binom_p_vs_0_to_9": f"{p09:.3e}",
    }


def mode_self_test() -> None:
    t0 = time.time()
    s3a = gc_mod.pa_mod.generate_three_assign_dataset(seed=gc_mod.SEED_SCREEN_3A, n_per_cell=160)
    tb_nr = [x for x in s3a if x["layout"] == "table_rows" and not x["is_recent"]]
    tb_rc = [x for x in s3a if x["layout"] == "table_rows" and x["is_recent"]]
    assert len(tb_nr) == 160 and len(tb_rc) == 160

    # Test part (i) chance math
    ch = compute_part_i_chance(tb_nr, 148)
    assert abs(ch["mean_chance_c5_uniform_1_to_9"] - (2.5 / 9.0)) < 1e-4
    assert abs(ch["mean_chance_c5_uniform_0_to_9"] - 0.35) < 1e-4

    # Test ending replacements & identical body
    for x in (tb_nr[0], tb_rc[0]):
        p0 = replace_table_ending(x["prompt"], x["query_ent"], "E0")
        assert p0 == x["prompt"]
        for ek in ("E1", "E2", "E3", "E3_raw_stem"):
            pe = replace_table_ending(x["prompt"], x["query_ent"], ek)
            assert pe.splitlines()[:-1] == p0.splitlines()[:-1] or ek == "E3_raw_stem"

    # Test verdict rules (including <0.15 of all items when accuracy = 0.98 and 3/3 wrong are c5!)
    def _mk(acc: float, c5: int) -> dict[str, Any]:
        nc = int(round(acc * 160))
        return {"n_items": 160, "n_wrong": 160 - nc, "acc": nc / 160.0, "wrong_counts": {"c5_digit_not_in_prompt": c5}}
    v_new = decide_g1i_verdict({
        "E0": {"s3a:table_rows_not_recent": _mk(0.0, 148), "s3a:table_rows_recent": _mk(0.0, 141)},
        "E1": {"s3a:table_rows_not_recent": _mk(0.1, 100), "s3a:table_rows_recent": _mk(0.1, 100)},
        "E2": {"s3a:table_rows_not_recent": _mk(0.6, 15), "s3a:table_rows_recent": _mk(0.7, 10)},
        "E3": {"s3a:table_rows_not_recent": _mk(0.975, 4), "s3a:table_rows_recent": _mk(0.9875, 2)},
    })
    assert v_new["label"] == "TABLE_READ_AS_NEW_ROW" and v_new["best_ending_E1_to_E3"] == "E3"
    v_real = decide_g1i_verdict({e: {"s3a:table_rows_not_recent": _mk(0.05, 130), "s3a:table_rows_recent": _mk(0.1, 120)} for e in ENDINGS_REG})
    assert v_real["label"] == "TABLE_FAULT_REAL"
    v_mix = decide_g1i_verdict({
        **{e: {"s3a:table_rows_not_recent": _mk(0.0, 148), "s3a:table_rows_recent": _mk(0.0, 141)} for e in ("E0", "E1", "E2")},
        "E3": {"s3a:table_rows_not_recent": _mk(0.40, 20), "s3a:table_rows_recent": _mk(0.60, 10)},
    })
    assert v_mix["label"] == "MIXED"

    # Verify single-token boundary & identical assistant turn stem on all 160 items for chat & base tokenizers
    tok_checked = False
    snap_it = gp_mod.default_hf_hub() / "models--google--gemma-4-E2B-it/snapshots" / REV_E2B_IT
    if snap_it.exists():
        from transformers import AutoTokenizer
        gtok = AutoTokenizer.from_pretrained(str(snap_it), local_files_only=True)
        dmap = {str(d): int(gtok.encode(str(d), add_special_tokens=False)[0]) for d in range(10)}
        stem_suffix = "<|turn>model\nAnswer: "
        for x in tb_nr[:10] + tb_rc[:10]:
            a = str(x["ans_val"]); ag = dmap[a]
            for ek in ENDINGS_REG:
                rp = replace_table_ending(x["prompt"], x["query_ent"], ek)
                tp = g1_mod.render_primary_text(gtok, rp)
                assert tp.endswith(stem_suffix), f"Stem mismatch on {ek}"
                ip = gtok.encode(tp, add_special_tokens=False)
                assert gtok.encode(tp + a, add_special_tokens=False) == ip + [ag]
                ir = g1_mod.encode_raw(gtok, rp)
                assert g1_mod.encode_raw(gtok, rp + a) == ir + [ag]
        tok_checked = True

    print(
        json.dumps(
            {
                "status": "SELF_TEST_PASS",
                "script_sha256": sha256_file(Path(__file__).resolve()),
                "chance_1_to_9": ch["mean_chance_c5_uniform_1_to_9"],
                "chance_0_to_9": ch["mean_chance_c5_uniform_0_to_9"],
                "tokenizer_boundaries_checked": tok_checked,
                "elapsed_sec": round(time.time() - t0, 3),
            }
        )
    )


def mode_run(args: argparse.Namespace) -> None:
    t_start = time.time()
    import torch
    import torch.nn.functional as F
    from transformers import AutoTokenizer

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    snap_it = gp_mod.default_hf_hub() / "models--google--gemma-4-E2B-it/snapshots" / REV_E2B_IT
    snap_base = gp_mod.default_hf_hub() / "models--google--gemma-4-E2B/snapshots" / REV_E2B_BASE
    assert snap_it.exists() and snap_base.exists()

    gtok_it = AutoTokenizer.from_pretrained(str(snap_it), local_files_only=True)
    gtok_base = AutoTokenizer.from_pretrained(str(snap_base), local_files_only=True)
    dmap = {str(d): int(gtok_it.encode(str(d), add_special_tokens=False)[0]) for d in range(10)}
    dmap_b = {str(d): int(gtok_base.encode(str(d), add_special_tokens=False)[0]) for d in range(10)}
    assert dmap == dmap_b
    str_by_tid = {v: k for k, v in dmap.items()}
    d10_tids = [dmap[str(d)] for d in range(10)]

    spec_hashes = g1_mod.format_spec_hashes()
    assert spec_hashes["primary"] == g2s1_mod.EXPECTED_SPEC_HASHES["primary"]
    assert spec_hashes["raw"] == g2s1_mod.EXPECTED_SPEC_HASHES["raw"]

    # Load exact G1(h) stored report for part (i) observed counts
    g1h_path = SCRIPT_DIR.parent / "v4_reasoning_unlock" / "exploratory_gemma4_e2b_it_g1h_error_audit_report.json"
    g1h_rep = json.loads(g1h_path.read_text(encoding="utf-8"))

    s3a = gc_mod.pa_mod.generate_three_assign_dataset(seed=gc_mod.SEED_SCREEN_3A, n_per_cell=160)
    raw_items = {
        "s3a:table_rows_not_recent": [x for x in s3a if x["layout"] == "table_rows" and not x["is_recent"]],
        "s3a:table_rows_recent": [x for x in s3a if x["layout"] == "table_rows" and x["is_recent"]],
    }

    part_i = {
        cn: compute_part_i_chance(
            raw_items[cn],
            int(g1h_rep["untouched_chat_primary"][cn]["wrong_counts"]["c5_digit_not_in_prompt"]),
        )
        for cn in CELLS
    }
    print("[PART (i) CHANCE RATES]", json.dumps(part_i), flush=True)

    # Pre-build & verify 100% single-token boundaries across all 160 items x all endings x both forms
    endings_all = ("E0", "E1", "E2", "E3", "E3_raw_stem")
    metas_by_ec: dict[str, dict[str, list[dict[str, Any]]]] = {}
    ids_pri: dict[str, dict[str, list[list[int]]]] = {}
    ids_raw: dict[str, dict[str, list[list[int]]]] = {}
    tok_hashes: dict[str, str] = {}
    stem_suffix = "<|turn>model\nAnswer: "

    for ek in endings_all:
        metas_by_ec[ek] = {}
        ids_pri[ek] = {}
        ids_raw[ek] = {}
        for cn in CELLS:
            ms, ip_l, ir_l = [], [], []
            hh_p, hh_r = hashlib.sha256(), hashlib.sha256()
            for x in raw_items[cn]:
                new_p = replace_table_ending(x["prompt"], x["query_ent"], ek)
                xm = dict(x)
                xm["prompt"] = new_p
                m = g1h_mod.parse_stmts_s2a_s3a(xm)
                ms.append(m)
                a = str(x["ans_val"]); ag = dmap[a]
                if ek in ENDINGS_REG:
                    tp = g1_mod.render_primary_text(gtok_it, new_p)
                    assert tp.endswith(stem_suffix)
                    ip = [int(t) for t in gtok_it.encode(tp, add_special_tokens=False)]
                    assert ip[0] == BOS_ID and ip[1] != BOS_ID
                    assert [int(t) for t in gtok_it.encode(tp + a, add_special_tokens=False)] == ip + [ag]
                    ip_l.append(ip)
                    hh_p.update(bytes(f"{ek}|{cn}|{ip}|{a}\n", "utf-8"))
                ir = g1_mod.encode_raw(gtok_it, new_p)
                ir_b = g1_mod.encode_raw(gtok_base, new_p)
                assert ir == ir_b, f"Chat vs Base raw token mismatch on {ek} {cn}!"
                assert g1_mod.encode_raw(gtok_it, new_p + a) == ir + [ag]
                ir_l.append(ir)
                hh_r.update(bytes(f"{ek}|{cn}|{ir}|{a}\n", "utf-8"))
            metas_by_ec[ek][cn] = ms
            if ek in ENDINGS_REG:
                ids_pri[ek][cn] = ip_l
                tok_hashes[f"primary:{ek}:{cn}"] = hh_p.hexdigest()
            ids_raw[ek][cn] = ir_l
            tok_hashes[f"raw:{ek}:{cn}"] = hh_r.hexdigest()
    print("[BOUNDARY OK] 100% single-token digit boundaries verified for all endings (chat==base raw IDs)!", flush=True)

    def _score_bundle(lm: Any, W_lm: Any, softcap: float | None, seq_map: dict[str, dict[str, list[list[int]]]], eks: tuple[str, ...], tag: str) -> dict[str, dict[str, Any]]:
        out: dict[str, dict[str, Any]] = {}
        for ek in eks:
            out[ek] = {}
            for cn in CELLS:
                t1, clg = gp_mod.eval_fp32_readout_batched(lm, W_lm, softcap, seq_map[ek][cn], PAD_ID, d10_tids, batch_size=32)
                preds = [str_by_tid.get(int(t), None) for t in t1]
                sc = g1h_mod.summarize_cell(preds, metas_by_ec[ek][cn])
                sc.pop("_per_item_cls")
                # Also break down c5 rate by k_stmts (6 vs 7)
                c5_k6 = c5_k7 = 0
                n_k6 = n_k7 = 0
                for pd, m in zip(preds, metas_by_ec[ek][cn]):
                    k = len(m["stmts"])
                    is_c5 = (g1h_mod.classify_prediction(pd, m)["cls"] == "c5_digit_not_in_prompt")
                    if k == 6:
                        n_k6 += 1; c5_k6 += int(is_c5)
                    else:
                        n_k7 += 1; c5_k7 += int(is_c5)
                sc["c5_by_k_stmts"] = {
                    "6": {"n": n_k6, "c5": c5_k6, "rate": round(c5_k6 / max(1, n_k6), 5)},
                    "7": {"n": n_k7, "c5": c5_k7, "rate": round(c5_k7 / max(1, n_k7), 5)},
                }
                if sc["wrong_counts"]["c6_non_digit_token"] > 0:
                    bd = np.argmax(clg, axis=-1).tolist()
                    sc_d10 = g1h_mod.summarize_cell([str_by_tid[d10_tids[j]] for j in bd], metas_by_ec[ek][cn])
                    sc_d10.pop("_per_item_cls")
                    sc["restricted_d10_acc"] = sc_d10["acc"]
                    sc["restricted_d10_wrong_counts"] = sc_d10["wrong_counts"]
                    nd_hist: dict[str, int] = {}
                    for t in t1:
                        if int(t) not in str_by_tid:
                            nd_hist[str(int(t))] = nd_hist.get(str(int(t)), 0) + 1
                    sc["non_digit_top1_token_id_counts"] = dict(sorted(nd_hist.items(), key=lambda kv: -kv[1])[:8])
                out[ek][cn] = sc
                wc = sc["wrong_counts"]
                print(
                    f"  [{tag:8s}] {ek:11s} {cn:26s} acc={sc['acc']:.5f} (w={sc['n_wrong']:3d}) | "
                    f"c1={wc['c1_last_line_other_name']:3d} c2={wc['c2_earlier_line_other_name']:3d} "
                    f"c3={wc['c3_older_val_asked_name']:3d} c5={wc['c5_digit_not_in_prompt']:3d} "
                    f"nonD={wc['c6_non_digit_token']:3d}",
                    flush=True,
                )
        return out

    # Model 1: untouched google/gemma-4-E2B-it (primary + raw)
    print(f"\n[MODEL 1/2] Loading google/gemma-4-E2B-it@{REV_E2B_IT[:12]}...", flush=True)
    m_it, lm_it, _l, _n, h_it, sc_it = gc_mod.load_base_model(snap_it, "gemma4")
    for p in m_it.parameters():
        p.requires_grad_(False)
    m_it.eval()
    gp_mod.set_gemma_attn_impl(m_it, "sdpa")
    W_it = h_it.weight.detach()
    dev = W_it.device
    with torch.inference_mode():
        pi, pa = gp_mod.make_padded_batch(ids_pri["E0"][CELLS[0]][:4], PAD_ID, dev)
        rl = m_it(input_ids=pi, attention_mask=pa, logits_to_keep=1, use_cache=False).logits[:, -1, :]
        hl = lm_it(input_ids=pi, attention_mask=pa, use_cache=False).last_hidden_state[:, -1, :]
        par_it = float((gp_mod.apply_softcap(F.linear(hl, W_it), sc_it).float() - rl.float()).abs().max().item())
        assert par_it < 1e-3, par_it
        del pi, pa, rl, hl

    chat_pri = _score_bundle(lm_it, W_it, sc_it, ids_pri, ENDINGS_REG, "chat_pri")
    chat_raw = _score_bundle(lm_it, W_it, sc_it, ids_raw, endings_all, "chat_raw")

    # Strict GPU unload before loading -Base!
    del m_it, lm_it, _l, _n, h_it, W_it
    gc.collect()
    torch.cuda.empty_cache()
    assert torch.cuda.memory_allocated() < 128 * 1024 * 1024, f"GPU model not unloaded: {torch.cuda.memory_allocated()}"
    print(f"[UNLOADED chat model cleanly: {torch.cuda.memory_allocated()/1e6:.2f} MB residual allocator]", flush=True)

    # Model 2: untouched google/gemma-4-E2B (-Base, raw reference)
    print(f"\n[MODEL 2/2] Loading google/gemma-4-E2B@{REV_E2B_BASE[:12]} (-Base ref)...", flush=True)
    m_b, lm_b, _lb, _nb, h_b, sc_b = gc_mod.load_base_model(snap_base, "gemma4")
    for p in m_b.parameters():
        p.requires_grad_(False)
    m_b.eval()
    gp_mod.set_gemma_attn_impl(m_b, "sdpa")
    W_b = h_b.weight.detach()
    dev_b = W_b.device
    with torch.inference_mode():
        pi, pa = gp_mod.make_padded_batch(ids_raw["E0"][CELLS[0]][:4], PAD_ID, dev_b)
        rl = m_b(input_ids=pi, attention_mask=pa, logits_to_keep=1, use_cache=False).logits[:, -1, :]
        hl = lm_b(input_ids=pi, attention_mask=pa, use_cache=False).last_hidden_state[:, -1, :]
        par_b = float((gp_mod.apply_softcap(F.linear(hl, W_b), sc_b).float() - rl.float()).abs().max().item())
        assert par_b < 1e-3, par_b
        del pi, pa, rl, hl

    base_raw = _score_bundle(lm_b, W_b, sc_b, ids_raw, endings_all, "base_raw")
    del m_b, lm_b, _lb, _nb, h_b, W_b
    gc.collect()
    torch.cuda.empty_cache()

    verdict = decide_g1i_verdict(chat_pri)

    report = {
        "status": "OK",
        "experiment": "GEMMA4_E2B_IT_G1I_HOW_MODEL_READS_TABLE",
        "authority_ref": "AUTHOR'S NOTE (2026-12-07 ~10:10 PT) (paper agent), Phase G1(i) (forward-only)",
        "model_chat": f"google/gemma-4-E2B-it@{REV_E2B_IT}",
        "model_base_ref": f"google/gemma-4-E2B@{REV_E2B_BASE}",
        "g1h_report_ref_sha256": sha256_file(g1h_path),
        "ending_specs_sha256": hashlib.sha256(json.dumps(ENDING_SPECS, sort_keys=True).encode("utf-8")).hexdigest(),
        "ending_placement_note": (
            "primary: ending replaces E0's last row inside user turn (rstrip); assistant turn & "
            "prefilled stem ('Answer: ') are bit-identical across E0..E3. "
            "raw: ending is last text before answer token with single trailing space matching G1(b)."
        ),
        "prompt_format_spec_sha256s": {k: spec_hashes[k] for k in ("primary", "raw")},
        "tokenized_sha256s": tok_hashes,
        "single_tok_boundary_pass_rate": 1.0,
        "chat_base_raw_ids_identical": True,
        "startup_bf16_parity": {"chat": round(par_it, 6), "base": round(par_b, 6)},
        "fp32_readout_note": g1_mod.FP32_NOTE,
        "open_book_disclaimer": g1_mod.OPEN_BOOK_NOTE,
        "referee_prediction": REFEREE_PRED,
        "zero_text_stored": True,
        "script_sha256": sha256_file(Path(__file__).resolve()),
        "part_i_chance_class5": part_i,
        "verdict_primary_chat": verdict,
        "part_ii_chat_primary": chat_pri,
        "part_ii_chat_raw": chat_raw,
        "part_ii_base_raw": base_raw,
        "elapsed_sec": round(time.time() - t_start, 2),
    }

    out_path = Path(args.out)
    tmp = out_path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, out_path)
    print(f"\n[DONE] VERDICT={verdict['label']} best={verdict['best_ending_E1_to_E3']} ({verdict['best_ending_mean_primary_acc']:.5f}) "
          f"Saved {out_path} ({out_path.stat().st_size} B, SHA={sha256_file(out_path)}) in {report['elapsed_sec']:.1f}s", flush=True)


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Phase G1(i): How the model reads the table (forward-only)")
    ap.add_argument("--mode", choices=("self-test", "run"), required=True)
    ap.add_argument(
        "--out",
        default=str(
            SCRIPT_DIR.parent
            / "v4_reasoning_unlock"
            / "exploratory_gemma4_e2b_it_g1i_table_endings_report.json"
        ),
    )
    return ap.parse_args()


if __name__ == "__main__":
    args = parse_args()
    if args.mode == "self-test":
        mode_self_test()
    else:
        mode_run(args)
