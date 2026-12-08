#!/usr/bin/env python3
"""Queue C (forward-only): dWT2 without-BOS position split + Test C paired bootstrap CIs.

Implements AUTHOR'S NOTE (2026-12-07 17:00 PT) Queue C & Fix #1:
  1. Exact fp32 softcap=30.0 next-token NLL (streaming logsumexp identical to
     gp_mod.eval_wt2_nll_gemma) on WT2_MAX_CHUNKS=32 x WT2_SEQ_LEN=512 (511 predicted
     positions per chunk: k = 1..511 where k=1 predicts token 1 from token 0).
     Splits dWT2 WITHOUT BOS (and WITH BOS companion) into:
       - pos_1_first     : k == 1         (1 / 511 of tokens; 32 total)
       - pos_2_15_early  : 2 <= k <= 15   (14 / 511 of tokens; 448 total)
       - pos_16_plus_late: 16 <= k <= 511 (496 / 511 of tokens; 15,872 total)
     plus fine sub-buckets (1, 2..3, 4..7, 8..15, 16..31, 32..63, 64..127, 128..255, 256..511),
     reporting BOTH raw bucket mean dNLL AND weighted contribution to overall dWT2
     (asserting exact identity sum(weighted) == overall_dWT2 and exact parity < 2e-5 vs
     committed Test C / Step 2 JSONs!).
     Models scored (no training):
       - untouched
       - TESTC_KFAC s101, s102, s103 (primary per Queue C)
       - CTRL_TESTC_KFAC s101, s102, s103 (companion)
       - NARROW s101, s102, s103 (companion)
       - NOPEN_KL0_s101 (companion)
     Reading:
       - MOSTLY_16_PLUS_LOST_BOS_SINK: pos_16_plus weighted share > 50% of total dWT2_raw
       - MOSTLY_FIRST_EARLY_MISSING_STARTS: (pos_1 + pos_2_15) weighted share > 50%
       - (Also reports mean raw per-token dNLL per bucket for full clarity!)
       Referee guess (17:00 PT Queue C): mostly 16+.

  2. Paired per-item bootstrap 95% CIs (N_BOOT=10,000, SEED_BOOT_C=20262621) for
     TESTC_KFAC (and CTRL_TESTC_KFAC) vs untouched on primary original-order alias_chain:A
     across BOTH item sets (17:00 PT Fix #1):
       - Set 1: Step 2 eval (n=160; 0.550 -> 0.63333 TESTC, 0.70833 CTRL) + ac:B, fab:A, fab:B
       - Set 2: Fresh 7332827 orig_order (n=160; 0.4875 -> 0.62083 TESTC, 0.58333 CTRL) + ac:B
     Also logs exact q_near ac:A/B & fab:A/B reference values from committed Test C JSON.

Exploratory open-book scores only (0 paper/ diffs; zero raw prompt/reply text stored).
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")

import run_exploratory_gap_census_and_teacher_aim_cuda as gc_mod  # noqa: E402
import run_exploratory_gemma4_e2b_it_alias_line_swap_cuda as sw_mod  # noqa: E402
import run_exploratory_gemma4_e2b_it_g1_find_cuda as g1_mod  # noqa: E402
import run_exploratory_gemma4_e2b_it_g2_step1_stack_cuda as g2s1_mod  # noqa: E402
import run_exploratory_gemma4_e2b_it_g2_step2_train_cuda as old_s2  # noqa: E402
import run_exploratory_gemma4_e2b_it_g2_step2_v0935_cuda as v0935  # noqa: E402
import run_exploratory_gemma4_e2b_it_nopen_kl0_cuda as np_mod  # noqa: E402
import run_exploratory_gemma4_e2b_it_testc_kfac_cuda as tc_mod  # noqa: E402
import run_exploratory_gemma4_e2b_repair_pilot_cuda as gp_mod  # noqa: E402

REV_E2B_IT = g1_mod.REV_E2B_IT
PAD_ID = g1_mod.PAD_ID
BOS_ID = g1_mod.BOS_ID

# Fresh disjoint seed strictly above NO_SCOPE (20262614)
SEED_BOOT_C = 20262621
N_BOOT = 10000

EXPECTED_STEP2_SHA = "6612d13fb86b9ba948a580fc04bd5d638ff871f401a3bfab3b60aabf6a90c753"
EXPECTED_TESTC_SHA = "035559f2b4b9365f2c941984f0a90b9a97392723f1cf69355424c721b7cc8c44"
EXPECTED_SWAP_SHA = "07cc5716f900b95aae639a7b1901474bbaca10a3d8aa036d3a7cca833b4f5e49"
EXPECTED_NOPEN_SHA = "994af079d91dd55b427ebf5c876725abcd517d1c2c6769ca38f5c4e85ecc8a45"

# 1-indexed predicted token position k (0-indexed index k-1 inside per-chunk array of len 511)
COARSE_BUCKETS: tuple[tuple[str, int, int], ...] = (
    ("pos_1_first", 1, 1),
    ("pos_2_15_early", 2, 15),
    ("pos_16_plus_late", 16, 511),
)
FINE_BUCKETS: tuple[tuple[str, int, int], ...] = (
    ("pos_1", 1, 1),
    ("pos_2_3", 2, 3),
    ("pos_4_7", 4, 7),
    ("pos_8_15", 8, 15),
    ("pos_16_31", 16, 31),
    ("pos_32_63", 32, 63),
    ("pos_64_127", 64, 127),
    ("pos_128_255", 128, 255),
    ("pos_256_511", 256, 511),
)


def default_report_path() -> Path:
    return (
        SCRIPT_DIR.parent
        / "v4_reasoning_unlock"
        / "exploratory_gemma4_e2b_it_wt2_pos_split_and_boot_report.json"
    )


def summarize_pos_buckets(
    nll_edit: np.ndarray,
    nll_base: np.ndarray,
    buckets: tuple[tuple[str, int, int], ...],
) -> dict[str, Any]:
    """Exact bucket decomposition of shape (n_chunks, T) NLL arrays (T = 511)."""
    assert nll_edit.shape == nll_base.shape and nll_edit.ndim == 2
    n_ch, T = nll_edit.shape
    diff = (nll_edit - nll_base).astype(np.float64)
    tot_base = float(nll_base.astype(np.float64).mean())
    tot_edit = float(nll_edit.astype(np.float64).mean())
    tot_diff = float(diff.mean())
    out: dict[str, Any] = {}
    w_sum = 0.0
    tok_cov = 0
    for nm, k_lo, k_hi in buckets:
        assert 1 <= k_lo <= k_hi <= T
        sl_b = nll_base[:, k_lo - 1 : k_hi].astype(np.float64)
        sl_e = nll_edit[:, k_lo - 1 : k_hi].astype(np.float64)
        sl_d = diff[:, k_lo - 1 : k_hi]
        cnt_pos = k_hi - k_lo + 1
        weight = cnt_pos / float(T)
        mean_d = float(sl_d.mean())
        w_contrib = weight * mean_d
        w_sum += w_contrib
        tok_cov += cnt_pos
        pct_share = (100.0 * w_contrib / tot_diff) if abs(tot_diff) > 1e-12 else 0.0
        # Per-chunk mean diff std for error bar
        ch_means = sl_d.mean(axis=1)
        out[nm] = {
            "k_range_1idx": [k_lo, k_hi],
            "n_pos_per_chunk": cnt_pos,
            "n_tokens_total": int(n_ch * cnt_pos),
            "token_weight": round(weight, 6),
            "base_mean_nll": round(float(sl_b.mean()), 6),
            "edit_mean_nll": round(float(sl_e.mean()), 6),
            "raw_mean_dnll": round(mean_d, 6),
            "chunk_se_dnll": round(float(ch_means.std(ddof=1) / np.sqrt(n_ch)), 6) if n_ch > 1 else 0.0,
            "weighted_contrib_to_total_dnll": round(w_contrib, 6),
            "share_of_total_dnll_pct": round(pct_share, 2),
        }
    assert tok_cov == T, (tok_cov, T)
    assert abs(w_sum - tot_diff) < 1e-9, (w_sum, tot_diff)
    return {
        "overall_base_nll": round(tot_base, 6),
        "overall_edit_nll": round(tot_edit, 6),
        "overall_dnll": round(tot_diff, 6),
        "weighted_sum_check_err": float(f"{abs(w_sum - tot_diff):.2e}"),
        "buckets": out,
    }


def classify_wt2_pos_reading(coarse: dict[str, Any]) -> dict[str, Any]:
    """Queue C reading rule: first/early vs 16+ weighted share of dWT2 without BOS."""
    b = coarse["buckets"]
    tot = float(coarse["overall_dnll"])
    w_first = float(b["pos_1_first"]["weighted_contrib_to_total_dnll"])
    w_early = float(b["pos_2_15_early"]["weighted_contrib_to_total_dnll"])
    w_late = float(b["pos_16_plus_late"]["weighted_contrib_to_total_dnll"])
    fe_pct = (100.0 * (w_first + w_early) / tot) if abs(tot) > 1e-12 else 0.0
    late_pct = (100.0 * w_late / tot) if abs(tot) > 1e-12 else 0.0
    if tot > 0.0 and late_pct > 50.0:
        verdict = "MOSTLY_16_PLUS_LOST_BOS_SINK"
    elif tot > 0.0 and fe_pct > 50.0:
        verdict = "MOSTLY_FIRST_EARLY_MISSING_STARTS"
    else:
        verdict = "MIXED_OR_NONPOSITIVE"
    return {
        "verdict": verdict,
        "referee_guess_1700_mostly_16plus_matched": bool(verdict == "MOSTLY_16_PLUS_LOST_BOS_SINK"),
        "overall_dnll": round(tot, 6),
        "first_plus_early_weighted_contrib": round(w_first + w_early, 6),
        "first_plus_early_share_pct": round(fe_pct, 2),
        "late_16plus_weighted_contrib": round(w_late, 6),
        "late_16plus_share_pct": round(late_pct, 2),
        "raw_mean_dnll_by_bucket": {
            "pos_1_first": b["pos_1_first"]["raw_mean_dnll"],
            "pos_2_15_early": b["pos_2_15_early"]["raw_mean_dnll"],
            "pos_16_plus_late": b["pos_16_plus_late"]["raw_mean_dnll"],
        },
    }


def paired_item_boot(
    ok_edit: np.ndarray,
    ok_base: np.ndarray,
    rng: np.random.Generator,
    n_boot: int = N_BOOT,
) -> dict[str, Any]:
    """Paired per-item bootstrap 95% CI + McNemar 2x2 counts (for binary or seed-averaged arrays)."""
    a = np.asarray(ok_edit, dtype=np.float64)
    b = np.asarray(ok_base, dtype=np.float64)
    assert a.shape == b.shape and a.ndim == 1
    n = len(a)
    diff = a - b
    idx = rng.integers(0, n, size=(n_boot, n))
    means = diff[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    out: dict[str, Any] = {
        "n_items": int(n),
        "base_acc": round(float(b.mean()), 5),
        "edit_acc": round(float(a.mean()), 5),
        "diff_edit_minus_base": round(float(diff.mean()), 5),
        "ci95_lo": round(float(lo), 5),
        "ci95_hi": round(float(hi), 5),
        "excludes_zero": bool(lo > 0.0 or hi < 0.0),
        "p_boot_two_sided_approx": round(float(2.0 * min((means <= 0.0).mean(), (means >= 0.0).mean())), 5),
    }
    if np.all(np.isin(a, [0.0, 1.0])) and np.all(np.isin(b, [0.0, 1.0])):
        from scipy.stats import binomtest
        fixed = int(((b == 0.0) & (a == 1.0)).sum())
        broken = int(((b == 1.0) & (a == 0.0)).sum())
        kept = int(((b == 1.0) & (a == 1.0)).sum())
        sw = int(((b == 0.0) & (a == 0.0)).sum())
        p_mc = float(binomtest(fixed, fixed + broken, 0.5).pvalue) if (fixed + broken) > 0 else 1.0
        out["mcnemar_2x2"] = {"kept_right": kept, "fixed": fixed, "broken": broken, "still_wrong": sw, "exact_p": round(p_mc, 6)}
    return out


def eval_wt2_per_pos_nll_gemma(
    lm: Any,
    W_lm: Any,
    softcap: float,
    wt2_chunks: list[list[int]],
    t_chunk: int = 64,
) -> np.ndarray:
    """Per-position exact fp32 softcapped NLL, mathematically identical to gp_mod.eval_wt2_nll_gemma."""
    import torch
    import torch.nn.functional as F

    V = int(W_lm.shape[0])
    dev = W_lm.device
    n_ch = len(wt2_chunks)
    T = len(wt2_chunks[0]) - 1
    out = np.empty((n_ch, T), dtype=np.float64)
    with torch.inference_mode():
        for ci, ch in enumerate(wt2_chunks):
            assert len(ch) == T + 1
            inp = torch.tensor([ch], dtype=torch.long, device=dev)
            h = lm(input_ids=inp, use_cache=False).last_hidden_state[0, :-1, :].float()
            tgt = inp[0, 1:]
            for t0 in range(0, T, t_chunk):
                t1 = min(T, t0 + t_chunk)
                hc = h[t0:t1]
                tc_ids = tgt[t0:t1]
                lse = None
                tgt_lg = torch.empty((t1 - t0,), dtype=torch.float32, device=dev)
                for v0 in range(0, V, gp_mod.VOCAB_CHUNK):
                    v1 = min(V, v0 + gp_mod.VOCAB_CHUNK)
                    zc = gp_mod.apply_softcap(F.linear(hc, W_lm[v0:v1].float()), softcap)
                    clse = torch.logsumexp(zc, dim=-1)
                    lse = clse if lse is None else torch.logaddexp(lse, clse)
                    in_c = (tc_ids >= v0) & (tc_ids < v1)
                    if in_c.any():
                        ri = torch.nonzero(in_c, as_tuple=False).squeeze(-1)
                        tgt_lg[ri] = zc[ri, tc_ids[ri] - v0]
                out[ci, t0:t1] = (lse - tgt_lg).detach().cpu().numpy().astype(np.float64)
    return out


def mode_self_test() -> None:
    t0 = time.time()
    rng = np.random.default_rng(SEED_BOOT_C)
    base = np.full((32, 511), 5.0, dtype=np.float64)
    # Case 1: cost purely at pos 1..15
    ed_early = base.copy()
    ed_early[:, :15] += 0.5
    c1 = summarize_pos_buckets(ed_early, base, COARSE_BUCKETS)
    assert classify_wt2_pos_reading(c1)["verdict"] == "MOSTLY_FIRST_EARLY_MISSING_STARTS"
    # Case 2: uniform cost across 16+
    ed_late = base.copy()
    ed_late[:, 15:] += 0.015
    c2 = summarize_pos_buckets(ed_late, base, COARSE_BUCKETS)
    assert classify_wt2_pos_reading(c2)["verdict"] == "MOSTLY_16_PLUS_LOST_BOS_SINK"
    _ = summarize_pos_buckets(ed_late, base, FINE_BUCKETS)

    # Bootstrap & McNemar sanity
    b0 = np.array([1]*80 + [0]*80, dtype=np.float64)
    e0 = np.array([1]*75 + [0]*5 + [1]*25 + [0]*55, dtype=np.float64)
    pb = paired_item_boot(e0, b0, rng, n_boot=2000)
    assert abs(pb["diff_edit_minus_base"] - 0.125) < 1e-6 and pb["excludes_zero"]
    assert pb["mcnemar_2x2"]["fixed"] == 25 and pb["mcnemar_2x2"]["broken"] == 5

    # Upstream SHAs & atomic IO
    v4 = SCRIPT_DIR.parent / "v4_reasoning_unlock"
    assert old_s2.sha256_file(v4 / "exploratory_gemma4_e2b_it_g2_step2_v0935_report.json") == EXPECTED_STEP2_SHA
    assert old_s2.sha256_file(v4 / "exploratory_gemma4_e2b_it_testc_kfac_report.json") == EXPECTED_TESTC_SHA
    assert old_s2.sha256_file(v4 / "exploratory_gemma4_e2b_it_alias_line_swap_report.json") == EXPECTED_SWAP_SHA
    assert old_s2.sha256_file(v4 / "exploratory_gemma4_e2b_it_nopen_kl0_s101_report.json") == EXPECTED_NOPEN_SHA
    with tempfile.TemporaryDirectory() as td:
        tp = Path(td) / "c.json"
        old_s2.atomic_write_json(tp, {"status": "OK", "c2": c2})
        assert json.loads(tp.read_text())["status"] == "OK"
    print(f"[self_test] ALL CHECKS PASSED in {time.time() - t0:.2f}s")


def mode_run(args: argparse.Namespace) -> None:
    t0 = time.time()
    import torch
    from transformers import AutoTokenizer

    assert torch.cuda.is_available()
    v4 = SCRIPT_DIR.parent / "v4_reasoning_unlock"
    s2_rep = json.loads((v4 / "exploratory_gemma4_e2b_it_g2_step2_v0935_report.json").read_text())
    tc_rep = json.loads((v4 / "exploratory_gemma4_e2b_it_testc_kfac_report.json").read_text())
    sw_rep = json.loads((v4 / "exploratory_gemma4_e2b_it_alias_line_swap_report.json").read_text())
    np_rep = json.loads((v4 / "exploratory_gemma4_e2b_it_nopen_kl0_s101_report.json").read_text())
    assert old_s2.sha256_file(v4 / "exploratory_gemma4_e2b_it_g2_step2_v0935_report.json") == EXPECTED_STEP2_SHA
    assert old_s2.sha256_file(v4 / "exploratory_gemma4_e2b_it_testc_kfac_report.json") == EXPECTED_TESTC_SHA
    assert old_s2.sha256_file(v4 / "exploratory_gemma4_e2b_it_alias_line_swap_report.json") == EXPECTED_SWAP_SHA
    assert old_s2.sha256_file(v4 / "exploratory_gemma4_e2b_it_nopen_kl0_s101_report.json") == EXPECTED_NOPEN_SHA

    snap_it = Path.home() / ".cache/huggingface/hub/models--google--gemma-4-E2B-it/snapshots" / REV_E2B_IT
    gtok = AutoTokenizer.from_pretrained(str(snap_it), local_files_only=True)
    d10_tids = [int(gtok.encode(str(d), add_special_tokens=False)[0]) for d in range(10)]

    # Build exact WT2 test chunks (identical to Step 2 / Test C / NOPEN_KL0)
    dd = gp_mod.default_data_dir()
    wt2_lines = json.loads((dd / "wikitext2_raw_test.json").read_text(encoding="utf-8"))
    wt2_all = gtok.encode("\n\n".join(x for x in wt2_lines if str(x).strip()), add_special_tokens=False)
    wt2_raw = [
        wt2_all[i : i + gp_mod.WT2_SEQ_LEN]
        for i in range(0, min(len(wt2_all) - gp_mod.WT2_SEQ_LEN, gp_mod.WT2_MAX_CHUNKS * gp_mod.WT2_SEQ_LEN), gp_mod.WT2_SEQ_LEN)
    ]
    wt2_bos = [[BOS_ID] + ch[:-1] for ch in wt2_raw]
    assert len(wt2_raw) == 32 and len(wt2_raw[0]) == 512

    # Build fresh 7332827 orig_order A & B prompts (assert exact SHA parity!)
    records, slice_indices, _, _ = g2s1_mod.build_g1_eval_records(gtok)
    raw_prompts = [gtok.decode(r["ids_raw"][1:], skip_special_tokens=False) for r in records]
    excl_ac = {raw_prompts[ri] for cn in ("c2:alias_chain:A", "c2:alias_chain:B") for ri in slice_indices[cn]}
    sw_base = sw_mod.generate_fresh_base_tuples(sw_mod.SEED_SWAP, sw_mod.N_PER_FORM, exclude_raw_prompts=excl_ac)
    sw_orig_ids: dict[str, list[list[int]]] = {}
    sw_orig_ans: dict[str, np.ndarray] = {}
    for fm in ("A", "B"):
        rlist = [sw_mod.render_variant(it, ("b", "c", "a", "d")) for it in sw_base[fm]]
        plist = [r["raw_prompt"] for r in rlist]
        assert sw_mod.hash_prompt_list(plist) == sw_rep["variant_prompt_list_sha256"][f"{fm}:orig_order"]
        sw_orig_ids[fm] = [g1_mod.encode_primary(gtok, p) for p in plist]
        sw_orig_ans[fm] = np.asarray([d10_tids[int(r["t"])] for r in rlist], dtype=np.int64)

    s2_dir = v0935.default_out_dir()
    tc_dir = tc_mod.default_out_dir()
    np_dir = np_mod.default_out_dir()
    chat_rec = json.loads((s2_dir / "eval_chat_alone.json").read_text())

    # Load SINGLE GPU model (forward-only!)
    model, lm, _layers, _norm, lm_head, softcap = gc_mod.load_base_model(snap_it, "gemma4")
    for p in model.parameters():
        p.requires_grad_(False)
    model.eval()
    gp_mod.set_gemma_attn_impl(model, "sdpa")
    W_lm = lm_head.weight.detach()
    sc_val = float(softcap)
    assert abs(sc_val - 30.0) < 1e-6
    orig_snap = old_s2.snapshot_q_weights_any_hd(lm, v0935.ALL_TOUCHED_LAYERS)

    print("[GPU] Scoring per-position WT2 NLL (raw + BOS) & 7332827 orig_order...", flush=True)
    old_s2.restore_q_weights_any_hd(lm, orig_snap)
    base_raw = eval_wt2_per_pos_nll_gemma(lm, W_lm, sc_val, wt2_raw, 64)
    base_bos = eval_wt2_per_pos_nll_gemma(lm, W_lm, sc_val, wt2_bos, 64)
    assert abs(float(base_raw.mean()) - float(chat_rec["wt2_raw_nll"])) < 2e-5, (base_raw.mean(), chat_rec["wt2_raw_nll"])
    assert abs(float(base_bos.mean()) - float(chat_rec["wt2_bos_nll"])) < 2e-5, (base_bos.mean(), chat_rec["wt2_bos_nll"])
    print(f"  [untouched parity OK] raw={base_raw.mean():.6f} (ref {chat_rec['wt2_raw_nll']}) bos={base_bos.mean():.6f} (ref {chat_rec['wt2_bos_nll']})", flush=True)

    sw_ok: dict[str, dict[str, np.ndarray]] = {"untouched": {}}
    for fm in ("A", "B"):
        t1, _ = gp_mod.eval_fp32_readout_batched(lm, W_lm, sc_val, sw_orig_ids[fm], PAD_ID, d10_tids, batch_size=32)
        sw_ok["untouched"][fm] = (t1 == sw_orig_ans[fm]).astype(np.float64)

    delta_specs = (
        [("TESTC_KFAC", s, tc_dir / f"delta_TESTC_KFAC_s{s}.pt", True) for s in v0935.SEEDS_3]
        + [("CTRL_TESTC_KFAC", s, tc_dir / f"delta_CTRL_TESTC_KFAC_s{s}.pt", True) for s in v0935.SEEDS_3]
        + [("NARROW", s, s2_dir / f"delta_NARROW_s{s}.pt", False) for s in v0935.SEEDS_3]
        + [("NOPEN_KL0", 101, np_dir / "delta_NOPEN_KL0_s101.pt", False)]
    )
    raw_arrs: dict[str, list[np.ndarray]] = {}
    bos_arrs: dict[str, list[np.ndarray]] = {}
    per_seed_split: dict[str, Any] = {}

    for gn, s, dp, score_sw in delta_specs:
        assert dp.exists(), dp
        old_s2.apply_gemma_delta_any_hd(lm, orig_snap, dp)
        er = eval_wt2_per_pos_nll_gemma(lm, W_lm, sc_val, wt2_raw, 64)
        eb = eval_wt2_per_pos_nll_gemma(lm, W_lm, sc_val, wt2_bos, 64)
        raw_arrs.setdefault(gn, []).append(er)
        bos_arrs.setdefault(gn, []).append(eb)
        cr = summarize_pos_buckets(er, base_raw, COARSE_BUCKETS)
        fr = summarize_pos_buckets(er, base_raw, FINE_BUCKETS)
        cb = summarize_pos_buckets(eb, base_bos, COARSE_BUCKETS)
        # Verify exact parity with committed JSONs
        if gn in ("TESTC_KFAC", "CTRL_TESTC_KFAC"):
            si = v0935.SEEDS_3.index(s)
            ref_dr = float(tc_rep["group_summaries"][gn]["dWT2_without_BOS_companion"]["seeds"][si])
            assert abs(cr["overall_dnll"] - ref_dr) < 2e-5, (gn, s, cr["overall_dnll"], ref_dr)
        elif gn == "NOPEN_KL0":
            assert abs(cr["overall_dnll"] - float(np_rep["d_wt2_raw_nll"])) < 2e-5
        per_seed_split[f"{gn}_s{s}"] = {"without_bos_coarse": cr, "without_bos_fine": fr, "with_bos_coarse": cb}
        print(
            f"  [{gn}_s{s:3d}] dWT2_raw={cr['overall_dnll']:+.6f} "
            f"(p1={cr['buckets']['pos_1_first']['raw_mean_dnll']:+.4f}[{cr['buckets']['pos_1_first']['share_of_total_dnll_pct']:+.1f}%], "
            f"p2_15={cr['buckets']['pos_2_15_early']['raw_mean_dnll']:+.4f}[{cr['buckets']['pos_2_15_early']['share_of_total_dnll_pct']:+.1f}%], "
            f"p16+={cr['buckets']['pos_16_plus_late']['raw_mean_dnll']:+.4f}[{cr['buckets']['pos_16_plus_late']['share_of_total_dnll_pct']:+.1f}%]) | "
            f"dWT2_bos={cb['overall_dnll']:+.6f}",
            flush=True,
        )
        if score_sw:
            sw_ok[f"{gn}_s{s}"] = {}
            for fm in ("A", "B"):
                t1, _ = gp_mod.eval_fp32_readout_batched(lm, W_lm, sc_val, sw_orig_ids[fm], PAD_ID, d10_tids, batch_size=32)
                sw_ok[f"{gn}_s{s}"][fm] = (t1 == sw_orig_ans[fm]).astype(np.float64)
                ref_c1 = float(tc_rep["line_order_swap_5variants_7332827"]["sdpa_7class_by_form"][f"c2:alias_chain:{fm}"][gn]["orig_order"]["per_seed_frac_all"][f"s{s}"]["c1_correct_chain_end"])
                assert abs(float(sw_ok[f"{gn}_s{s}"][fm].mean()) - ref_c1) < 1e-5, (gn, s, fm, sw_ok[f"{gn}_s{s}"][fm].mean(), ref_c1)
    old_s2.restore_q_weights_any_hd(lm, orig_snap)

    del orig_snap, W_lm, lm_head, _norm, _layers, lm, model
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.synchronize()
    resid_mb = round(torch.cuda.memory_allocated() / (1024.0 * 1024.0), 2)
    assert resid_mb < 128.0, f"Residual VRAM {resid_mb} MB"

    # Group mean position splits (mean across seeds per position -> exact mean decomposition)
    group_splits: dict[str, Any] = {}
    for gn in ("TESTC_KFAC", "CTRL_TESTC_KFAC", "NARROW", "NOPEN_KL0"):
        mr = np.mean(raw_arrs[gn], axis=0)
        mb = np.mean(bos_arrs[gn], axis=0)
        cr = summarize_pos_buckets(mr, base_raw, COARSE_BUCKETS)
        fr = summarize_pos_buckets(mr, base_raw, FINE_BUCKETS)
        cb = summarize_pos_buckets(mb, base_bos, COARSE_BUCKETS)
        fb = summarize_pos_buckets(mb, base_bos, FINE_BUCKETS)
        group_splits[gn] = {
            "n_seeds": len(raw_arrs[gn]),
            "without_bos_coarse": cr,
            "without_bos_fine": fr,
            "without_bos_reading": classify_wt2_pos_reading(cr),
            "with_bos_coarse": cb,
            "with_bos_fine": fb,
        }

    # Paired per-item bootstrap 95% CIs on BOTH item sets (17:00 PT Fix #1)
    brng = np.random.default_rng(SEED_BOOT_C)
    p0_eval = np.load(s2_dir / "preds_chat_alone_pri.npy").astype(np.int64)
    ans_eval = np.asarray([int(r["ans_tid"]) for r in records], dtype=np.int64)
    boot_eval: dict[str, Any] = {}
    for cn in ("c2:alias_chain:A", "c2:alias_chain:B", "c2:func_arg_binding:A", "c2:func_arg_binding:B"):
        ix = np.asarray(slice_indices[cn], dtype=np.int64)
        ok_u = (p0_eval[ix] == ans_eval[ix]).astype(np.float64)
        boot_eval[cn] = {}
        for gn in ("TESTC_KFAC", "CTRL_TESTC_KFAC"):
            s_oks = [(np.load(tc_dir / f"preds_{gn}_s{s}_pri.npy").astype(np.int64)[ix] == ans_eval[ix]).astype(np.float64) for s in v0935.SEEDS_3]
            boot_eval[cn][gn] = {
                "seed_avg_per_item_n160": paired_item_boot(np.mean(s_oks, axis=0), ok_u, brng),
                "per_seed": {f"s{v0935.SEEDS_3[k]}": paired_item_boot(s_oks[k], ok_u, brng) for k in range(3)},
            }

    boot_swap_orig: dict[str, Any] = {}
    for fm in ("A", "B"):
        cn = f"c2:alias_chain:{fm}"
        ok_u = sw_ok["untouched"][fm]
        boot_swap_orig[cn] = {}
        for gn in ("TESTC_KFAC", "CTRL_TESTC_KFAC"):
            s_oks = [sw_ok[f"{gn}_s{s}"][fm] for s in v0935.SEEDS_3]
            boot_swap_orig[cn][gn] = {
                "seed_avg_per_item_n160": paired_item_boot(np.mean(s_oks, axis=0), ok_u, brng),
                "per_seed": {f"s{v0935.SEEDS_3[k]}": paired_item_boot(s_oks[k], ok_u, brng) for k in range(3)},
            }

    # Exact q_near reference table from committed JSONs
    q_near_ref = {
        cn: {
            "untouched": chat_rec["forms"]["q_near"][cn]["acc"],
            "TESTC_KFAC_mean": tc_rep["group_summaries"]["TESTC_KFAC"]["cell_means_q_near"][cn]["mean"],
            "TESTC_KFAC_seeds": tc_rep["group_summaries"]["TESTC_KFAC"]["cell_means_q_near"][cn]["seeds"],
            "CTRL_TESTC_KFAC_mean": tc_rep["group_summaries"]["CTRL_TESTC_KFAC"]["cell_means_q_near"][cn]["mean"],
            "NARROW_mean": s2_rep["group_summaries"]["NARROW"]["cell_means_q_near"][cn]["mean"],
        }
        for cn in ("c2:alias_chain:A", "c2:alias_chain:B", "c2:func_arg_binding:A", "c2:func_arg_binding:B")
    }

    report: dict[str, Any] = {
        "status": "OK",
        "experiment": "GEMMA4_E2B_IT_WT2_POS_SPLIT_AND_TESTC_PAIRED_BOOT",
        "authority_ref": "AUTHOR'S NOTE 2026-12-07 17:00 PT Queue C + Fix #1",
        "model_chat": f"google/gemma-4-E2B-it@{REV_E2B_IT}",
        "upstream_hashes": {
            "step2_report_sha256": EXPECTED_STEP2_SHA,
            "testc_report_sha256": EXPECTED_TESTC_SHA,
            "swap_report_sha256": EXPECTED_SWAP_SHA,
            "nopen_kl0_report_sha256": EXPECTED_NOPEN_SHA,
        },
        "wt2_spec": {"n_chunks": 32, "seq_len": 512, "n_pred_pos_per_chunk": 511, "n_tokens_total": 32 * 511, "exact_parity_lt_2e5_verified": True},
        "primary_reading_testc_without_bos": group_splits["TESTC_KFAC"]["without_bos_reading"],
        "group_position_splits": group_splits,
        "per_seed_position_splits": per_seed_split,
        "testc_paired_item_bootstrap_1700pt_fix1": {
            "seed": SEED_BOOT_C,
            "n_boot": N_BOOT,
            "step2_eval_primary_orig_order": boot_eval,
            "fresh_7332827_primary_orig_order": boot_swap_orig,
            "q_near_reference_no_lift": q_near_ref,
        },
        "open_book_disclaimer": "OPEN-BOOK SCORES ONLY: exploratory Gemma-4-E2B-it run, stays out of paper/. Never report as coding results.",
        "zero_text_stored": True,
        "script_sha256": old_s2.sha256_file(Path(__file__).resolve()),
        "post_unload_vram_mb": resid_mb,
        "elapsed_sec": round(time.time() - t0, 2),
    }
    out_p = Path(args.report)
    old_s2.atomic_write_json(out_p, report)
    rd = report["primary_reading_testc_without_bos"]
    print(f"[DONE] Wrote {out_p} ({out_p.stat().st_size} B, sha256={old_s2.sha256_file(out_p)})")
    print(f"  TESTC dWT2 w/o BOS VERDICT: {rd['verdict']} (referee_16plus={rd['referee_guess_1700_mostly_16plus_matched']}) | early={rd['first_plus_early_share_pct']}% late16+={rd['late_16plus_share_pct']}% | raw={rd['raw_mean_dnll_by_bucket']}")
    print(f"  BOOT ac:A Step2={boot_eval['c2:alias_chain:A']['TESTC_KFAC']['seed_avg_per_item_n160']} | Swap7332827={boot_swap_orig['c2:alias_chain:A']['TESTC_KFAC']['seed_avg_per_item_n160']}")
    print(f"  post_unload_vram_mb={resid_mb:.2f} elapsed_sec={report['elapsed_sec']:.2f}")


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Queue C: WT2 without-BOS position split + Test C paired bootstrap.")
    ap.add_argument("--mode", choices=("self_test", "run"), required=True)
    ap.add_argument("--report", type=str, default=str(default_report_path()))
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    if args.mode == "self_test":
        mode_self_test()
    else:
        mode_run(args)


if __name__ == "__main__":
    main()
