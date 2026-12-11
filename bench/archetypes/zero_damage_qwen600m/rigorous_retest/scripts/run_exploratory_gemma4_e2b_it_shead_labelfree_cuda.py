#!/usr/bin/env python3
"""Queue G (20:02 PT): Label-Free S_head Control (L_freq & strictly label-free L_unif).

Implements AUTHOR'S NOTE 2026-12-07 20:02 PT item G:
  - Forward/backward ONLY, ZERO training, ZERO held-out items evaluated.
  - Exact same 8,000 c67f00ed prompts, exact same B2(iv) Fisher denominator
    (SEED_TB_FISHER_L15_MC = 20262506, M = 1, n_pos_A = 1048, n_guard_used = 280), lam = 0.01.
  - Three step-0 task-gradient losses accumulated over all 8,000 prompts:
      1. L_real(x, y) = -log p(y | x)  [parity reference vs 6acbea6 and e22679d]
      2. L_freq(x)    = -sum_{c in V_f} w_f(c) * log p(c | x)
         [PRIMARY: exact expectation of within-family random permutation using family f's
          empirical answer frequencies w_f(c) in c67f00ed; zero per-item answer labels]
      3. L_unif(x)    = -(1 / |V_f|) * sum_{c in V_f} log p(c | x)
         [SIDE COLUMN: strictly label-free uniform weights over each family's valid answer set V_f]
  - Reports Spearman rho vs real S_head (and numerator rho ||grad||_F^2) over all 160 heads,
    full-attention (32), and sliding-attention (128); cross-correlation with committed e22679d
    deranged S_shuf; S/numer ratio sign-test vs real; and ranks of TOP3 (L24H7, L24H3, L15H1),
    MED3, LAYER_LOW3, GRADNORM_TOP3, and CHAT_OWN.
  - Scores blind 20:02 PT referee prediction (locked at 9bbb08c):
      rho >= 0.80 vs real S_head AND >= 2 of 3 TOP3 heads in top 10.

Exploratory open-book diagnostic only (0 paper/ diffs; zero raw prompt/reply text stored).
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import os
import sys
import tempfile
import time
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import binomtest, spearmanr

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")

import run_exploratory_gap_census_and_teacher_aim_cuda as gc_mod  # noqa: E402
import run_exploratory_gemma4_e2b_it_g1_find_cuda as g1_mod  # noqa: E402
import run_exploratory_gemma4_e2b_it_g2_step0_loop_cuda as s0_mod  # noqa: E402
import run_exploratory_gemma4_e2b_it_g2_step1_stack_cuda as g2s1_mod  # noqa: E402
import run_exploratory_gemma4_e2b_it_g2_step2_train_cuda as old_s2  # noqa: E402
import run_exploratory_gemma4_e2b_it_g2_step2_v0935_cuda as v0935  # noqa: E402
import run_exploratory_gemma4_e2b_it_testb_replay_fisher_cuda as tb_mod  # noqa: E402
import run_exploratory_gemma4_e2b_repair_pilot_cuda as gp_mod  # noqa: E402

REV_E2B_IT = g1_mod.REV_E2B_IT
LAM = 0.01

EXPECTED_TESTB_BLIND_SHA = "e2d7960c763834832f0d6f8d6d8f03852dcabd825b5c0f58e5cbce27517a196d"
EXPECTED_SHEAD_SHA = "42b6c733352c3986ab0ea44b8b07f2b5de7df1dd891db0e690e70e27ea464375"
EXPECTED_SHUFFLE_SHA = "a009d338c872259e7cc675c18f2d6ce9de08b03bdf00051f6fd0668929c01885"
EXPECTED_XSTRUCT_FULL_SHA = "4244700dc2c0a7ed56424ded9e292c3bc9649cbc8312350564316ae64e2014f3"
EXPECTED_WT2_FISH_SHA = "15d6303f6eb5744d8099368f89a1b7a5439c3dded75c8002a9833f139b1de024"
EXPECTED_CHAT_FISH_SHA = "1912eb84f48a2641dc2fc6bfafe4c0d320cd56782b50ee7af93a0e253200ec60"

TRACKED_GROUPS: dict[str, tuple[str, ...]] = {
    "TOP3": ("L24H7", "L24H3", "L15H1"),
    "MED3": ("L24H1", "L29H3", "L21H0"),
    "LAYER_LOW3": ("L24H5", "L24H6", "L15H0"),
    "GRADNORM_TOP3": ("L24H7", "L20H3", "L18H7"),
    "CHAT_OWN": ("L27H7", "L29H1", "L29H5"),
}


def default_v4_dir() -> Path:
    return SCRIPT_DIR.parent / "v4_reasoning_unlock"


def default_report_path() -> Path:
    return default_v4_dir() / "exploratory_gemma4_e2b_it_shead_labelfree_report.json"


def build_family_distributions(
    ftags: list[str],
    ans_ids: list[int],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
    """Build padded per-item (V_f token ids, empirical freq weights, uniform weights) arrays."""
    assert len(ftags) == len(ans_ids) and len(ftags) > 0
    by_fam: dict[str, Counter[int]] = {}
    for ft, a in zip(ftags, ans_ids):
        by_fam.setdefault(ft, Counter())[int(a)] += 1

    fam_names = sorted(by_fam.keys())
    k_max = max(len(c) for c in by_fam.values())
    fam_meta: dict[str, Any] = {}
    fam_pack: dict[str, tuple[list[int], list[float], list[float]]] = {}

    for ft in fam_names:
        cnt = by_fam[ft]
        n_f = int(sum(cnt.values()))
        toks = sorted(cnt.keys())
        k_f = len(toks)
        w_freq = [cnt[t] / n_f for t in toks]
        w_unif = [1.0 / k_f for _ in toks]
        assert abs(sum(w_freq) - 1.0) < 1e-12
        assert abs(sum(w_unif) - 1.0) < 1e-12
        h_freq = -sum(w * math.log(w) for w in w_freq if w > 0.0)
        h_unif = math.log(k_f)
        max_dev = max(abs(wf - wu) for wf, wu in zip(w_freq, w_unif))
        fam_meta[ft] = {
            "n": n_f,
            "k_distinct": k_f,
            "token_ids": toks,
            "freq_min": round(min(w_freq), 6),
            "freq_max": round(max(w_freq), 6),
            "unif_weight": round(1.0 / k_f, 6),
            "max_abs_dev_freq_vs_unif": round(max_dev, 6),
            "entropy_freq_nats": round(h_freq, 6),
            "entropy_unif_nats": round(h_unif, 6),
        }
        pad = k_max - k_f
        fam_pack[ft] = (toks + [0] * pad, w_freq + [0.0] * pad, w_unif + [0.0] * pad)

    n_tot = len(ftags)
    v_ids = np.zeros((n_tot, k_max), dtype=np.int64)
    w_fr = np.zeros((n_tot, k_max), dtype=np.float32)
    w_un = np.zeros((n_tot, k_max), dtype=np.float32)
    for i, ft in enumerate(ftags):
        tk, wf, wu = fam_pack[ft]
        v_ids[i] = tk
        w_fr[i] = wf
        w_un[i] = wu

    audit = {
        "n_total": n_tot,
        "n_families": len(fam_names),
        "k_max": k_max,
        "freq_table_sha256": hashlib.sha256(json.dumps(fam_meta, sort_keys=True).encode("utf-8")).hexdigest(),
        "max_abs_dev_freq_vs_unif_global": round(max(m["max_abs_dev_freq_vs_unif"] for m in fam_meta.values()), 6),
        "per_family": fam_meta,
    }
    return v_ids, w_fr, w_un, audit


def soft_ce_loss_sum(logits: Any, v_ids_b: Any, weights_b: Any) -> Any:
    """Exact sum_b (-sum_{c in V_f} w_b(c) * log p(c | x_b)) in fp32."""
    import torch.nn.functional as F

    lp = F.log_softmax(logits, dim=-1)
    gathered = lp.gather(1, v_ids_b)
    return -(weights_b * gathered).sum()


def score_b2iv_pair(grad_f64: Any, eig_g: Any, q_g: Any, eig_a: Any, q_a: Any, lam: float) -> tuple[float, float]:
    """Return (S_head, numer = ||grad||_F^2) using exact B2(iv) formula."""
    m = q_g.T @ grad_f64 @ q_a
    m2 = m * m
    denom = (np.maximum(eig_g, 0.0)[:, None] + lam) * (np.maximum(eig_a, 0.0)[None, :] + lam)
    return float((m2 / denom).sum()), float(m2.sum())


def rank_desc(vals: dict[str, float]) -> dict[str, int]:
    """1-based descending rank map (deterministic tie-break by head name)."""
    order = sorted(vals.keys(), key=lambda h: (-vals[h], h))
    return {h: i + 1 for i, h in enumerate(order)}


def _sp(x: list[float], y: list[float]) -> dict[str, Any]:
    r = spearmanr(x, y)
    return {"rho": round(float(r.statistic), 6), "pvalue": float(f"{float(r.pvalue):.4e}"), "n": len(x)}


def sign_test_s_over_numer(
    rows: list[dict[str, Any]],
    col_s: str,
    col_num: str,
) -> dict[str, Any]:
    """Compare S/numer alignment of real targets vs alternative loss (all heads & top-20 by S_real)."""
    ratios = []
    gt = 0
    top20_gt = 0
    for r in rows:
        sr = r["S_real"] / r["numer_real_fro2"]
        sa = r[col_s] / r[col_num]
        ratios.append(sr / sa)
        if sr > sa:
            gt += 1
            if r["rank_S_real"] <= 20:
                top20_gt += 1
    n = len(rows)
    z = (gt - 0.5 * n) / math.sqrt(0.25 * n)
    bt = binomtest(gt, n, 0.5, alternative="two-sided")
    return {
        "n_real_gt_alt": gt,
        "n_total": n,
        "frac_real_gt_alt": round(gt / n, 6),
        "median_ratio_real_over_alt": round(float(np.median(ratios)), 6),
        "iqr_ratio": [round(float(np.percentile(ratios, 25)), 6), round(float(np.percentile(ratios, 75)), 6)],
        "sign_test_z": round(z, 4),
        "sign_test_pvalue": float(f"{float(bt.pvalue):.4e}"),
        "top20_S_real_gt_alt": top20_gt,
    }


def score_referee_g(
    rho_freq: float,
    top3_ranks_freq: dict[str, int],
    rho_unif: float,
    top3_ranks_unif: dict[str, int],
) -> dict[str, Any]:
    """Score blind 20:02 PT referee prediction for G (locked at 9bbb08c)."""
    nf = sum(1 for v in top3_ranks_freq.values() if v <= 10)
    nu = sum(1 for v in top3_ranks_unif.values() if v <= 10)
    ok_rho_f = bool(rho_freq >= 0.80)
    ok_t10_f = bool(nf >= 2)
    ok_rho_u = bool(rho_unif >= 0.80)
    ok_t10_u = bool(nu >= 2)
    return {
        "status": "BLIND_BEFORE_PREREG_AND_RUN",
        "authority": "AUTHOR'S NOTE 2026-12-07 20:02 PT item G (locked at 9bbb08c)",
        "primary_L_freq": {
            "overall_match": bool(ok_rho_f and ok_t10_f),
            "rho_ge_0p80": {"match": ok_rho_f, "rho_all160": round(rho_freq, 6)},
            "at_least_2_of_3_TOP3_in_top10": {"match": ok_t10_f, "n_in_top10": nf, "ranks": top3_ranks_freq},
        },
        "side_column_L_unif_strictly_labelfree": {
            "overall_match": bool(ok_rho_u and ok_t10_u),
            "rho_ge_0p80": {"match": ok_rho_u, "rho_all160": round(rho_unif, 6)},
            "at_least_2_of_3_TOP3_in_top10": {"match": ok_t10_u, "n_in_top10": nu, "ranks": top3_ranks_unif},
        },
    }


def summarize_subset(rows: list[dict[str, Any]], has_shuf: bool) -> dict[str, Any]:
    sr = [r["S_real"] for r in rows]
    sf = [r["S_freq"] for r in rows]
    su = [r["S_unif"] for r in rows]
    nr = [r["numer_real_fro2"] for r in rows]
    nf = [r["numer_freq_fro2"] for r in rows]
    nu = [r["numer_unif_fro2"] for r in rows]
    out: dict[str, Any] = {
        "S_real_vs_S_freq": _sp(sr, sf),
        "S_real_vs_S_unif": _sp(sr, su),
        "S_freq_vs_S_unif": _sp(sf, su),
        "numer_real_vs_numer_freq": _sp(nr, nf),
        "numer_real_vs_numer_unif": _sp(nr, nu),
        "numer_freq_vs_numer_unif": _sp(nf, nu),
        "S_freq_vs_numer_freq": _sp(sf, nf),
        "S_unif_vs_numer_unif": _sp(su, nu),
        "grad_cos_real_vs_freq_mean": round(float(np.mean([r["grad_cos_real_vs_freq"] for r in rows])), 6),
        "grad_cos_real_vs_freq_median": round(float(np.median([r["grad_cos_real_vs_freq"] for r in rows])), 6),
        "grad_cos_real_vs_unif_mean": round(float(np.mean([r["grad_cos_real_vs_unif"] for r in rows])), 6),
        "grad_cos_real_vs_unif_median": round(float(np.median([r["grad_cos_real_vs_unif"] for r in rows])), 6),
        "grad_cos_freq_vs_unif_mean": round(float(np.mean([r["grad_cos_freq_vs_unif"] for r in rows])), 6),
    }
    if has_shuf:
        ss = [r["S_shuf_e22679d"] for r in rows]
        ns = [r["numer_shuf_e22679d"] for r in rows]
        out["S_freq_vs_S_shuf_e22679d"] = _sp(sf, ss)
        out["S_unif_vs_S_shuf_e22679d"] = _sp(su, ss)
        out["numer_freq_vs_numer_shuf_e22679d"] = _sp(nf, ns)
        out["numer_unif_vs_numer_shuf_e22679d"] = _sp(nu, ns)
    return out


def mode_self_test() -> None:
    """Zero-GPU unit tests: soft CE gradient identity, empirical freq vs exact permutation mean, scorer, SHAs."""
    import torch
    import torch.nn.functional as F

    # 1. Exact equivalence of soft_ce_loss_sum to weighted sum of F.cross_entropy (both value & gradient)
    torch.manual_seed(42)
    lg = torch.randn(5, 32, dtype=torch.float32, requires_grad=True)
    ftags = ["fA", "fA", "fA", "fB", "fB"]
    ans = [3, 3, 7, 1, 9]
    v_ids, w_fr, w_un, audit = build_family_distributions(ftags, ans)
    assert audit["n_families"] == 2 and audit["k_max"] == 2
    assert abs(audit["per_family"]["fA"]["freq_max"] - 2.0 / 3.0) < 1e-6

    loss_soft = soft_ce_loss_sum(lg, torch.from_numpy(v_ids), torch.from_numpy(w_fr))
    loss_soft.backward()
    g_soft = lg.grad.detach().clone()

    # Brute-force expectation over independent sampling from family empirical distribution
    lg2 = lg.detach().clone().requires_grad_(True)
    loss_exp = torch.zeros((), dtype=torch.float32)
    for i in range(3):
        loss_exp = loss_exp + (2.0 / 3.0) * F.cross_entropy(lg2[i : i + 1], torch.tensor([3]))
        loss_exp = loss_exp + (1.0 / 3.0) * F.cross_entropy(lg2[i : i + 1], torch.tensor([7]))
    for i in (3, 4):
        loss_exp = loss_exp + 0.5 * F.cross_entropy(lg2[i : i + 1], torch.tensor([1]))
        loss_exp = loss_exp + 0.5 * F.cross_entropy(lg2[i : i + 1], torch.tensor([9]))
    loss_exp.backward()
    assert abs(float(loss_soft.item() - loss_exp.item())) < 1e-5
    assert float((g_soft - lg2.grad).abs().max().item()) < 1e-6

    # 2. Variable |V_f| padding safety (zero weight on padded column)
    ftags2 = ["a", "a", "a", "b", "b"]
    ans2 = [2, 4, 6, 1, 5]
    v2, wf2, wu2, au2 = build_family_distributions(ftags2, ans2)
    assert au2["k_max"] == 3 and wf2[3, 2] == 0.0 and wu2[3, 2] == 0.0
    assert np.allclose(wf2.sum(axis=1), 1.0) and np.allclose(wu2.sum(axis=1), 1.0)

    # 3. Referee G scorer
    sc1 = score_referee_g(0.85, {"L24H7": 1, "L24H3": 9, "L15H1": 15}, 0.82, {"L24H7": 1, "L24H3": 12, "L15H1": 20})
    assert sc1["primary_L_freq"]["overall_match"] is True
    assert sc1["side_column_L_unif_strictly_labelfree"]["overall_match"] is False

    # 4. Upstream SHA locks
    v4 = default_v4_dir()
    assert old_s2.sha256_file(v4 / "exploratory_gemma4_e2b_it_testb_frozen_blind_report.json") == EXPECTED_TESTB_BLIND_SHA
    assert old_s2.sha256_file(v4 / "exploratory_gemma4_e2b_it_shead_arm_report.json") == EXPECTED_SHEAD_SHA
    assert old_s2.sha256_file(v4 / "exploratory_gemma4_e2b_it_shead_shuffle_ctrl_report.json") == EXPECTED_SHUFFLE_SHA

    with tempfile.TemporaryDirectory() as td:
        tp = Path(td) / "g.json"
        old_s2.atomic_write_json(tp, {"ok": True, "audit": audit})
        assert json.loads(tp.read_text(encoding="utf-8"))["ok"] is True

    print("SELF_TEST_OK: all 4 unit checks passed (soft CE grad identity, padding, scorer, upstream SHAs).")


def mode_run(args: argparse.Namespace) -> None:
    import torch
    import torch.nn.functional as F
    from transformers import AutoTokenizer

    t0 = time.time()
    assert torch.cuda.is_available()
    v4 = default_v4_dir()
    tb_p = v4 / "exploratory_gemma4_e2b_it_testb_frozen_blind_report.json"
    sh_p = v4 / "exploratory_gemma4_e2b_it_shead_shuffle_ctrl_report.json"
    assert old_s2.sha256_file(tb_p) == EXPECTED_TESTB_BLIND_SHA
    assert old_s2.sha256_file(v4 / "exploratory_gemma4_e2b_it_shead_arm_report.json") == EXPECTED_SHEAD_SHA
    assert old_s2.sha256_file(sh_p) == EXPECTED_SHUFFLE_SHA
    ref_l01 = json.loads(tb_p.read_text(encoding="utf-8"))["b2_iv_head_ranking_L15_34"]["by_lambda"]["lam_0.01"]
    shuf_by_h = {r["head"]: r for r in json.loads(sh_p.read_text(encoding="utf-8"))["all_160_heads"]}

    snap_it = Path.home() / ".cache/huggingface/hub/models--google--gemma-4-E2B-it/snapshots" / REV_E2B_IT
    qtok = AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B-Base", local_files_only=True)
    gtok = AutoTokenizer.from_pretrained(str(snap_it), local_files_only=True)
    recs, _, _, _ = g2s1_mod.build_g1_eval_records(gtok)
    raw_p = [gtok.decode(r["ids_raw"][1:], skip_special_tokens=False) for r in recs]
    mix = v0935.build_training_mixes(qtok, gtok, raw_p)
    nc_ids = mix["nc_ids"]
    nc_items = mix["nc_items"]
    nc_ans_real = [int(x) for x in mix["nc_ans"]]
    nc_ftags = [str(it["family_tag"]) for it in nc_items]
    assert len(nc_ids) == len(nc_ans_real) == len(nc_ftags) == 8000
    nc_ids_sha = v0935.sha256_id_lists(nc_ids)

    v_ids_np, w_fr_np, w_un_np, dist_audit = build_family_distributions(nc_ftags, nc_ans_real)
    print(
        f"[DIST OK] n=8000 families={dist_audit['n_families']} k_max={dist_audit['k_max']} "
        f"max_dev_freq_vs_unif={dist_audit['max_abs_dev_freq_vs_unif_global']:.6f}",
        flush=True,
    )

    chat50_reqs = list(json.loads(v0935.default_chat50_path().read_text(encoding="utf-8"))["requests"])
    wt_fish, _, cf_prompts, _, pool_hashes = tb_mod.build_disjoint_wt2_and_chat_prompts(qtok, gtok, chat50_reqs)
    assert pool_hashes["wt2_fisher_sha256"] == EXPECTED_WT2_FISH_SHA
    assert pool_hashes["chat_fisher_prompts_sha256"] == EXPECTED_CHAT_FISH_SHA
    xs_ids, _, _ = tb_mod.build_fresh_xstruct_nontest(gtok, set(raw_p))
    assert v0935.sha256_id_lists(xs_ids) == EXPECTED_XSTRUCT_FULL_SHA
    del recs, raw_p, mix, nc_items, qtok

    # Load SINGLE GPU model (ZERO held-out items evaluated!)
    model, lm, layers, _norm, lm_head, softcap = gc_mod.load_base_model(snap_it, "gemma4")
    for p in model.parameters():
        p.requires_grad_(False)
    model.eval()
    dev = lm_head.weight.device
    W_lm = lm_head.weight.detach()
    sc_val = float(softcap)
    assert abs(sc_val - 30.0) < 1e-6

    gp_mod.set_gemma_attn_impl(model, "sdpa")
    cf_tks, _, _ = s0_mod.batch_greedy_with_cutoff(model, gtok, cf_prompts, tb_mod.CHAT_FISHER_MAX_NEW, 32, dev)
    cf_full = [p + r for p, r in zip(cf_prompts, cf_tks)]
    cf_plens = [len(p) for p in cf_prompts]
    del cf_tks
    gp_mod.set_gemma_attn_impl(model, "eager")

    # 1. Exact B2(iv) L15..L34 Fisher denominator (shared across real, L_freq, L_unif!)
    l15_layers = list(range(15, 35))
    b15_wtf = tb_mod.cache_full_seq_prefix(lm, wt_fish[:32], 15, dev, batch_size=8)
    b15_chf = tb_mod.cache_full_seq_prefix(lm, cf_full[:32], 15, dev, batch_size=8)
    c15_g = tb_mod.cache_single_token_prefix(lm, xs_ids[:280], 15, dev, batch_size=64)
    A15, G15, fm15 = tb_mod.accumulate_true_fisher_kfac(
        lm, W_lm, sc_val, 15, l15_layers, b15_wtf, b15_chf, cf_plens[:32], c15_g,
        mc_samples=1, seed=tb_mod.SEED_TB_FISHER_L15_MC, dev=dev,
        wt2_pos_per=12, chat_pos_per=12, guard_max_n=280,
    )
    assert int(fm15["n_pos_A"]) == 1048 and int(fm15["n_guard_used"]) == 280, fm15
    del b15_wtf, b15_chf, c15_g, wt_fish, cf_prompts, cf_full, xs_ids
    gc.collect()
    torch.cuda.empty_cache()

    # 2. Stream L_real, L_freq, and L_unif gradients over exact same cached L0..L14 prefix!
    t_real = torch.tensor(nc_ans_real, dtype=torch.long)
    t_vids = torch.from_numpy(v_ids_np)
    t_wfr = torch.from_numpy(w_fr_np)
    t_wun = torch.from_numpy(w_un_np)
    D = int(lm.config.hidden_size)
    g_real = {(li, hi): torch.zeros((int(layers[li].self_attn.head_dim), D), dtype=torch.float64) for li in l15_layers for hi in range(tb_mod.N_Q_HEADS)}
    g_freq = {(li, hi): torch.zeros((int(layers[li].self_attn.head_dim), D), dtype=torch.float64) for li in l15_layers for hi in range(tb_mod.N_Q_HEADS)}
    g_unif = {(li, hi): torch.zeros((int(layers[li].self_attn.head_dim), D), dtype=torch.float64) for li in l15_layers for hi in range(tb_mod.N_Q_HEADS)}

    loss_tot = {"real": 0.0, "freq": 0.0, "unif": 0.0}
    n_tot = len(nc_ids)

    for ch0 in range(0, n_tot, 1000):
        ch1 = min(n_tot, ch0 + 1000)
        c15_tr = tb_mod.cache_single_token_prefix(lm, nc_ids[ch0:ch1], 15, dev, batch_size=64)
        gl: dict[int, Any] = {}
        xc: dict[int, Any] = {}
        hks = []
        for li in l15_layers:
            def _mk(layer_i: int):
                def _post(_m, args, out):
                    xc[layer_i] = args[0][:, 0, :].detach().to(torch.float64)
                    dl = torch.zeros_like(out, dtype=torch.float32, requires_grad=True)
                    gl[layer_i] = dl
                    return out + dl.to(out.dtype)
                return _post
            hks.append(layers[li].self_attn.q_proj.register_forward_hook(_mk(li)))
        try:
            for st in range(0, ch1 - ch0, 64):
                ed = min(ch1 - ch0, st + 64)
                ix = list(range(st, ed))
                g0, g1 = ch0 + st, ch0 + ed
                vb = t_vids[g0:g1].to(dev)
                for mode_k, g_acc in (("real", g_real), ("freq", g_freq), ("unif", g_unif)):
                    gl.clear()
                    xc.clear()
                    hr = tb_mod.replay_single_token_batch(lm, c15_tr, ix, dev)
                    lg = gp_mod.apply_softcap(F.linear(hr.to(W_lm.dtype), W_lm).float(), sc_val)
                    if mode_k == "real":
                        loss = F.cross_entropy(lg, t_real[g0:g1].to(dev), reduction="sum")
                    elif mode_k == "freq":
                        loss = soft_ce_loss_sum(lg, vb, t_wfr[g0:g1].to(dev))
                    else:
                        loss = soft_ce_loss_sum(lg, vb, t_wun[g0:g1].to(dev))
                    loss_tot[mode_k] += float(loss.item())
                    loss.backward()
                    for li in l15_layers:
                        hd = int(layers[li].self_attn.head_dim)
                        dy = gl[li].grad[:, 0, :].detach().to(torch.float64)
                        x = xc[li]
                        gw = (dy.T @ x).cpu()
                        for hi in range(tb_mod.N_Q_HEADS):
                            g_acc[(li, hi)].add_(gw[hi * hd : (hi + 1) * hd])
                        del dy, gw
                    del hr, lg, loss
                del vb
        finally:
            for h in hks:
                h.remove()
        del c15_tr
        print(f"  [GRAD] processed {ch1}/{n_tot} prompts ({time.time() - t0:.1f}s)", flush=True)

    # Normalize by N=8000 (exact B2(iv) convention) and capture layer types before GPU unload
    inv_n = 1.0 / float(n_tot)
    layer_types = {li: str(lm.config.layer_types[li]) for li in l15_layers}
    head_dims = {li: int(layers[li].self_attn.head_dim) for li in l15_layers}
    A_np = {li: A15[li].detach().to(torch.float64).cpu().numpy() for li in l15_layers}
    G_np = {(li, hi): G15[(li, hi)].detach().to(torch.float64).cpu().numpy() for li in l15_layers for hi in range(tb_mod.N_Q_HEADS)}

    # Unload GPU model & assert < 128 MB residual VRAM
    del A15, G15, W_lm, lm_head, _norm, layers, lm, model
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.synchronize()
    resid_mb = round(torch.cuda.memory_allocated() / (1024.0 * 1024.0), 2)
    assert resid_mb < 128.0, f"Residual VRAM {resid_mb} MB >= 128 MB"

    # 3. Exact float64 eigendecomposition & B2(iv) scoring across all 160 heads
    eig_a_map = {}
    for li in l15_layers:
        Am = 0.5 * (A_np[li] + A_np[li].T)
        ea, Qa = np.linalg.eigh(Am)
        eig_a_map[li] = (ea, Qa, float(np.trace(Am)))

    def _cos(u: np.ndarray, v: np.ndarray) -> float:
        nu = float(np.linalg.norm(u))
        nv = float(np.linalg.norm(v))
        return float((u * v).sum() / (nu * nv)) if (nu > 0.0 and nv > 0.0) else 0.0

    rows: list[dict[str, Any]] = []
    for li in l15_layers:
        ea, Qa, tr_a = eig_a_map[li]
        lt = layer_types[li]
        hd = head_dims[li]
        for hi in range(tb_mod.N_Q_HEADS):
            hname = f"L{li}H{hi}"
            Gm = 0.5 * (G_np[(li, hi)] + G_np[(li, hi)].T)
            eg, Qg = np.linalg.eigh(Gm)
            tr_g = float(np.trace(Gm))
            gr = g_real[(li, hi)].numpy() * inv_n
            gf = g_freq[(li, hi)].numpy() * inv_n
            gu = g_unif[(li, hi)].numpy() * inv_n
            s_r, n_r = score_b2iv_pair(gr, eg, Qg, ea, Qa, LAM)
            s_f, n_f = score_b2iv_pair(gf, eg, Qg, ea, Qa, LAM)
            s_u, n_u = score_b2iv_pair(gu, eg, Qg, ea, Qa, LAM)
            sh_r = shuf_by_h[hname]
            rows.append({
                "head": hname,
                "layer": li,
                "h": hi,
                "type": lt,
                "head_dim": hd,
                "n_params": hd * D,
                "S_real": round(s_r, 6),
                "S_freq": round(s_f, 6),
                "S_unif": round(s_u, 6),
                "S_shuf_e22679d": float(sh_r["S_shuf"]),
                "numer_real_fro2": float(f"{n_r:.9g}"),
                "numer_freq_fro2": float(f"{n_f:.9g}"),
                "numer_unif_fro2": float(f"{n_u:.9g}"),
                "numer_shuf_e22679d": float(sh_r["numer_shuf_fro2"]),
                "s_over_numer_real": round(s_r / n_r, 6),
                "s_over_numer_freq": round(s_f / n_f, 6),
                "s_over_numer_unif": round(s_u / n_u, 6),
                "grad_cos_real_vs_freq": round(_cos(gr, gf), 6),
                "grad_cos_real_vs_unif": round(_cos(gr, gu), 6),
                "grad_cos_freq_vs_unif": round(_cos(gf, gu), 6),
                "denom_curv_trace_trG_trA": float(f"{tr_g * tr_a:.9g}"),
            })

    # Assign descending 1-based ranks
    rk_sr = rank_desc({r["head"]: r["S_real"] for r in rows})
    rk_sf = rank_desc({r["head"]: r["S_freq"] for r in rows})
    rk_su = rank_desc({r["head"]: r["S_unif"] for r in rows})
    rk_nr = rank_desc({r["head"]: r["numer_real_fro2"] for r in rows})
    rk_nf = rank_desc({r["head"]: r["numer_freq_fro2"] for r in rows})
    rk_nu = rank_desc({r["head"]: r["numer_unif_fro2"] for r in rows})
    for r in rows:
        h = r["head"]
        r["rank_S_real"] = rk_sr[h]
        r["rank_S_freq"] = rk_sf[h]
        r["rank_S_unif"] = rk_su[h]
        r["rank_S_shuf_e22679d"] = int(shuf_by_h[h]["rank_S_shuf"])
        r["rank_numer_real"] = rk_nr[h]
        r["rank_numer_freq"] = rk_nf[h]
        r["rank_numer_unif"] = rk_nu[h]

    # Exact parity vs 6acbea6 top-15 AND e22679d all-160 S_real
    by_h = {r["head"]: r for r in rows}
    ref_top15 = ref_l01["top15"] if isinstance(ref_l01, dict) and "top15" in ref_l01 else ref_l01[:15]
    max_t15_diff = 0.0
    exact_order = True
    for i, item in enumerate(ref_top15, 1):
        hn = item["head"] if "head" in item else f"L{item['layer']}H{item['h']}"
        sv = float(item["S_head"] if "S_head" in item else item["S"])
        diff = abs(by_h[hn]["S_real"] - sv)
        max_t15_diff = max(max_t15_diff, diff)
        if by_h[hn]["rank_S_real"] != i:
            exact_order = False
    max_e22_diff = max(abs(r["S_real"] - float(shuf_by_h[r["head"]]["S_real"])) for r in rows)
    assert exact_order and max_t15_diff < 1e-4 and max_e22_diff < 1e-4, (exact_order, max_t15_diff, max_e22_diff)

    rows_sorted = sorted(rows, key=lambda r: r["rank_S_real"])
    rows_full = [r for r in rows_sorted if r["type"] == "full_attention"]
    rows_slid = [r for r in rows_sorted if r["type"] == "sliding_attention"]
    assert len(rows_full) == 32 and len(rows_slid) == 128

    corrs = {
        "all_160": summarize_subset(rows_sorted, has_shuf=True),
        "full_attention_32": summarize_subset(rows_full, has_shuf=True),
        "sliding_attention_128": summarize_subset(rows_slid, has_shuf=True),
    }

    s_over_num = {
        "real_vs_freq": sign_test_s_over_numer(rows_sorted, "S_freq", "numer_freq_fro2"),
        "real_vs_unif": sign_test_s_over_numer(rows_sorted, "S_unif", "numer_unif_fro2"),
        "real_vs_shuf_e22679d_ref": sign_test_s_over_numer(rows_sorted, "S_shuf_e22679d", "numer_shuf_e22679d"),
    }

    tracked = {
        grp: {h: by_h[h] for h in hlist}
        for grp, hlist in TRACKED_GROUPS.items()
    }
    top15_freq = [
        {"rank_freq": r["rank_S_freq"], "head": r["head"], "type": r["type"], "S_freq": r["S_freq"], "rank_real": r["rank_S_real"], "rank_unif": r["rank_S_unif"], "grad_cos_real_vs_freq": r["grad_cos_real_vs_freq"]}
        for r in sorted(rows, key=lambda x: x["rank_S_freq"])[:15]
    ]
    top15_unif = [
        {"rank_unif": r["rank_S_unif"], "head": r["head"], "type": r["type"], "S_unif": r["S_unif"], "rank_real": r["rank_S_real"], "rank_freq": r["rank_S_freq"], "grad_cos_real_vs_unif": r["grad_cos_real_vs_unif"]}
        for r in sorted(rows, key=lambda x: x["rank_S_unif"])[:15]
    ]

    referee = score_referee_g(
        corrs["all_160"]["S_real_vs_S_freq"]["rho"],
        {h: by_h[h]["rank_S_freq"] for h in TRACKED_GROUPS["TOP3"]},
        corrs["all_160"]["S_real_vs_S_unif"]["rho"],
        {h: by_h[h]["rank_S_unif"] for h in TRACKED_GROUPS["TOP3"]},
    )

    elapsed = round(time.time() - t0, 2)
    report = {
        "status": "OK",
        "experiment": "shead_labelfree_control_queue_g",
        "authority_ref": "AUTHOR'S NOTE 2026-12-07 20:02 PT item G (blind pred locked at 9bbb08c)",
        "model_chat": f"google/gemma-4-E2B-it@{REV_E2B_IT}",
        "open_book_disclaimer": "Exploratory open-book diagnostic only (0 paper/ diffs; not a coding benchmark).",
        "zero_text_stored": True,
        "heldout_items_read": 0,
        "training_steps_run": 0,
        "formula": {
            "L_real": "-log p(y_i | x_i)",
            "L_freq": "-sum_{c in V_f} w_f(c) * log p(c | x_i), w_f(c) = empirical frequency in c67f00ed family f (exact expectation of within-family random permutation)",
            "L_unif": "-(1 / |V_f|) * sum_{c in V_f} log p(c | x_i) (strictly label-free uniform weights over valid family answer token set V_f)",
            "full_S_head": "sum_{i,j} M_{ij}^2 / ((e_{G,i} + lam) * (e_{A,j} + lam)), M = Q_G^T grad Q_A, lam = 0.01, e clamped >= 0",
            "numerator_alone": "sum_{i,j} M_{ij}^2 = ||grad||_F^2",
        },
        "mean_step0_loss": {k: round(v / n_tot, 6) for k, v in loss_tot.items()},
        "upstream_hashes": {
            "testb_blind": EXPECTED_TESTB_BLIND_SHA,
            "shead_arm": EXPECTED_SHEAD_SHA,
            "shead_shuffle_ctrl": EXPECTED_SHUFFLE_SHA,
            "c67f00ed_nc_ids": nc_ids_sha,
            "x_struct_nontest": EXPECTED_XSTRUCT_FULL_SHA,
            "pool_hashes": pool_hashes,
        },
        "parity": {
            "top15_exact_order_vs_6acbea6": exact_order,
            "max_top15_S_diff_vs_6acbea6": round(max_t15_diff, 8),
            "max_all160_S_diff_vs_e22679d": round(max_e22_diff, 8),
            "fisher_meta_L15": fm15,
            "fisher_seed": int(tb_mod.SEED_TB_FISHER_L15_MC),
        },
        "family_distribution_audit": dist_audit,
        "spearman_correlations": corrs,
        "s_over_numer_alignment_sign_tests": s_over_num,
        "tracked_head_ranks": tracked,
        "top15_L_freq": top15_freq,
        "top15_L_unif": top15_unif,
        "referee_prediction_scorecard_2002pt_g": referee,
        "all_160_heads": rows_sorted,
        "post_unload_vram_mb": resid_mb,
        "elapsed_sec": elapsed,
        "script_sha256": old_s2.sha256_file(Path(__file__).resolve()),
    }
    out_p = Path(args.report_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    old_s2.atomic_write_json(out_p, report)
    rsha = old_s2.sha256_file(out_p)
    print(
        f"[DONE] {out_p.name} ({out_p.stat().st_size} B, SHA={rsha}) in {elapsed:.1f}s | "
        f"rho_freq={corrs['all_160']['S_real_vs_S_freq']['rho']} rho_unif={corrs['all_160']['S_real_vs_S_unif']['rho']} | "
        f"num_freq={corrs['all_160']['numer_real_vs_numer_freq']['rho']} num_unif={corrs['all_160']['numer_real_vs_numer_unif']['rho']} | "
        f"TOP3_freq={referee['primary_L_freq']['at_least_2_of_3_TOP3_in_top10']['ranks']} | "
        f"TOP3_unif={referee['side_column_L_unif_strictly_labelfree']['at_least_2_of_3_TOP3_in_top10']['ranks']} | "
        f"post_vram={resid_mb} MB",
        flush=True,
    )


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Queue G (20:02 PT): Label-free S_head control (L_freq & L_unif).")
    ap.add_argument("--mode", choices=("self_test", "run"), required=True)
    ap.add_argument("--report-path", default=str(default_report_path()))
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    if args.mode == "self_test":
        mode_self_test()
    else:
        mode_run(args)


if __name__ == "__main__":
    main()
