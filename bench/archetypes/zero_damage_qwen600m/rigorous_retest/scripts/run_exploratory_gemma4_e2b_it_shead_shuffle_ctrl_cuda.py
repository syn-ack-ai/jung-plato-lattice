#!/usr/bin/env python3
"""19:44 PT Control: B2(iv) S_head(lam=0.01) with WITHIN-FAMILY DERANGED answer targets.

Forward/backward ONLY (~45 s GPU, zero training, zero held-out items evaluated).
Exact B2(iv) formula:
    S_head(lam) = sum_{i,j} M_{ij}^2 / ((e_{G,i} + lam) * (e_{A,j} + lam)),
    where M = Q_G^T @ grad @ Q_A, grad = (1/N) sum_n dL_CE(x_n, y_n) / dW_Q^(h),
    G = Q_G diag(e_G) Q_G^T, A = Q_A diag(e_A) Q_A^T (e_G, e_A clamped >= 0), lam = 0.01.
Exact numerator-alone term (task gradient, orthogonal invariance):
    numer = sum_{i,j} M_{ij}^2 = ||grad||_F^2.
Denominator-alone terms (protection curvature as B2(iv) uses it, no grad):
    denom_inv_trace = sum_{i,j} 1 / ((e_{G,i} + lam) * (e_{A,j} + lam))
                    = Tr((G + lam I)^-1) * Tr((A + lam I)^-1)
    denom_curv_trace = Tr(G) * Tr(A)  (and raw mean/median of (e_{G,i}+lam)(e_{A,j}+lam)).
    (Note: because full_attention has 512*1536 entries and sliding has 256*1536 entries,
    we report rho across all 160 heads AND within full (32) and sliding (128) separately,
    plus parameter-normalized denom_inv_mean = denom_inv_trace / (hd * D).)

Scores blind 19:44 PT referee predictions G1, G2, G3 (committed at 8daf287).
Exploratory open-book control only (0 paper/ diffs; zero raw prompt/reply text stored).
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
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import spearmanr

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")

import run_exploratory_gap_census_and_teacher_aim_cuda as gc_mod  # noqa: E402
import run_exploratory_gemma4_e2b_it_alias_line_swap_cuda as sw_mod  # noqa: E402
import run_exploratory_gemma4_e2b_it_g1_find_cuda as g1_mod  # noqa: E402
import run_exploratory_gemma4_e2b_it_g2_step0_loop_cuda as s0_mod  # noqa: E402
import run_exploratory_gemma4_e2b_it_g2_step1_stack_cuda as g2s1_mod  # noqa: E402
import run_exploratory_gemma4_e2b_it_g2_step2_train_cuda as old_s2  # noqa: E402
import run_exploratory_gemma4_e2b_it_g2_step2_v0935_cuda as v0935  # noqa: E402
import run_exploratory_gemma4_e2b_it_testb_replay_fisher_cuda as tb_mod  # noqa: E402
import run_exploratory_gemma4_e2b_repair_pilot_cuda as gp_mod  # noqa: E402

REV_E2B_IT = g1_mod.REV_E2B_IT
LAM = 0.01
# Strictly above S_HEAD_ARM (20262642)
SEED_DERANGE = 20262645

TOP3_NAMES = ("L24H7", "L24H3", "L15H1")
MED3_NAMES = ("L24H1", "L29H3", "L21H0")
EXPECTED_TESTB_BLIND_SHA = "e2d7960c763834832f0d6f8d6d8f03852dcabd825b5c0f58e5cbce27517a196d"
EXPECTED_SHEAD_SHA = "42b6c733352c3986ab0ea44b8b07f2b5de7df1dd891db0e690e70e27ea464375"
EXPECTED_XSTRUCT_FULL_SHA = "4244700dc2c0a7ed56424ded9e292c3bc9649cbc8312350564316ae64e2014f3"
EXPECTED_WT2_FISH_SHA = "15d6303f6eb5744d8099368f89a1b7a5439c3dded75c8002a9833f139b1de024"
EXPECTED_CHAT_FISH_SHA = "1912eb84f48a2641dc2fc6bfafe4c0d320cd56782b50ee7af93a0e253200ec60"


def default_v4_dir() -> Path:
    return SCRIPT_DIR.parent / "v4_reasoning_unlock"


def default_report_path() -> Path:
    return default_v4_dir() / "exploratory_gemma4_e2b_it_shead_shuffle_ctrl_report.json"


def within_family_value_derange(
    family_tags: list[str],
    ans_tids: list[int],
    seed: int,
) -> tuple[list[int], dict[str, Any]]:
    """Deterministic within-family multiset derangement: ans_shuf[i] != ans_tids[i] for ALL i."""
    assert len(family_tags) == len(ans_tids)
    rng = np.random.default_rng(seed)
    by_f: dict[str, list[int]] = defaultdict(list)
    for idx, ft in enumerate(family_tags):
        by_f[ft].append(idx)
    out = list(ans_tids)
    fam_audit: dict[str, dict[str, int]] = {}
    for ft in sorted(by_f):
        idxs = by_f[ft]
        orig = [int(ans_tids[i]) for i in idxs]
        cnt = Counter(orig)
        n = len(orig)
        assert len(cnt) >= 2 and max(cnt.values()) * 2 <= n, f"Cannot value-derange {ft}: {cnt}"
        # Sattolo/random shuffle + swap repair guaranteeing exact multiset & 0 fixed values
        cand = list(orig)
        perm = rng.permutation(n).tolist()
        cand = [orig[p] for p in perm]
        fixed = [k for k in range(n) if cand[k] == orig[k]]
        for k in fixed:
            if cand[k] != orig[k]:
                continue
            # Pick random j such that cand[j] != orig[k] and cand[k] != orig[j]
            choices = [j for j in range(n) if j != k and cand[j] != orig[k] and cand[k] != orig[j]]
            assert choices, f"No valid swap in {ft} at {k}"
            j = int(choices[int(rng.integers(0, len(choices)))])
            cand[k], cand[j] = cand[j], cand[k]
        assert Counter(cand) == cnt
        assert all(cand[k] != orig[k] for k in range(n))
        for k, gi in enumerate(idxs):
            out[gi] = cand[k]
        fam_audit[ft] = {"n": n, "n_distinct_ans": len(cnt), "n_unchanged": 0}
    n_eq = sum(1 for a, b in zip(ans_tids, out) if a == b)
    assert n_eq == 0, n_eq
    h = hashlib.sha256(",".join(str(x) for x in out).encode("ascii")).hexdigest()
    return out, {"n_total": len(out), "n_families": len(by_f), "n_unchanged_total": 0, "seed": seed, "shuf_ans_sha256": h, "per_family": fam_audit}


def _sp(a: list[float], b: list[float]) -> dict[str, Any]:
    res = spearmanr(a, b)
    rho = float(res.statistic)
    pv = float(res.pvalue)
    return {"rho": round(rho, 6), "pvalue": float(f"{pv:.4e}"), "n": len(a)}


def score_referee_g1_g3(
    rho_full_all: float,
    rho_numer_all: float,
    shuf_full_ranks_top3: dict[str, int],
    shuf_numer_ranks_top3: dict[str, int],
) -> dict[str, Any]:
    g1 = rho_numer_all < 0.5
    n_top10_full = sum(1 for rk in shuf_full_ranks_top3.values() if rk <= 10)
    n_top10_numer = sum(1 for rk in shuf_numer_ranks_top3.values() if rk <= 10)
    g2 = n_top10_full <= 1
    g3 = rho_full_all > rho_numer_all
    preds = {
        "G1_numer_rho_all160_lt_0p5": {"match": bool(g1), "rho_numer_all160": round(rho_numer_all, 6)},
        "G2_at_most_1_of_TOP3_in_shuf_full_top10": {
            "match": bool(g2),
            "n_TOP3_in_shuf_full_top10": n_top10_full,
            "shuf_full_ranks_TOP3": shuf_full_ranks_top3,
            "n_TOP3_in_shuf_numer_top10": n_top10_numer,
            "shuf_numer_ranks_TOP3": shuf_numer_ranks_top3,
        },
        "G3_full_rho_gt_numer_rho": {"match": bool(g3), "rho_full_all160": round(rho_full_all, 6), "rho_numer_all160": round(rho_numer_all, 6), "diff": round(rho_full_all - rho_numer_all, 6)},
    }
    return {
        "status": "BLIND_BEFORE_PREREG_AND_RUN",
        "authority": "AUTHOR'S NOTE 2026-12-07 19:44 PT (locked at 8daf287)",
        "n_matched": sum(1 for v in preds.values() if v["match"]),
        "n_total": 3,
        "predictions": preds,
    }


def mode_self_test() -> None:
    t0 = time.time()
    # 1. Derangement unit test (incl. heavily imbalanced binary case max_freq = n/2)
    ft = ["a"] * 10 + ["b"] * 20
    ans = [1] * 5 + [2] * 5 + [i % 4 for i in range(20)]
    sh, au = within_family_value_derange(ft, ans, SEED_DERANGE)
    assert au["n_unchanged_total"] == 0 and Counter(sh[:10]) == Counter(ans[:10]) and Counter(sh[10:]) == Counter(ans[10:])
    sh2, _ = within_family_value_derange(ft, ans, SEED_DERANGE)
    assert sh == sh2  # deterministic

    # 2. Orthogonal invariance check: sum M^2 == ||grad||_F^2
    rng = np.random.default_rng(7)
    G = rng.standard_normal((6, 6)); G = G @ G.T
    A = rng.standard_normal((8, 8)); A = A @ A.T
    gr = rng.standard_normal((6, 8))
    eg, Qg = np.linalg.eigh(G)
    ea, Qa = np.linalg.eigh(A)
    M = Qg.T @ gr @ Qa
    assert abs((M * M).sum() - (gr * gr).sum()) < 1e-11
    inv_tr = (1.0 / (np.maximum(eg, 0.0)[:, None] + LAM) / (np.maximum(ea, 0.0)[None, :] + LAM)).sum()
    inv_tr2 = (1.0 / (np.maximum(eg, 0.0) + LAM)).sum() * (1.0 / (np.maximum(ea, 0.0) + LAM)).sum()
    assert abs(inv_tr - inv_tr2) / inv_tr < 1e-12

    # 3. Referee G1-G3 unit test
    assert score_referee_g1_g3(0.75, 0.35, {"L24H7": 4, "L24H3": 19, "L15H1": 40}, {"L24H7": 20, "L24H3": 50, "L15H1": 80})["n_matched"] == 3
    assert score_referee_g1_g3(0.45, 0.55, {"L24H7": 1, "L24H3": 2, "L15H1": 40}, {"L24H7": 1, "L24H3": 2, "L15H1": 3})["n_matched"] == 0

    # 4. Upstream SHA locks
    v4 = default_v4_dir()
    assert old_s2.sha256_file(v4 / "exploratory_gemma4_e2b_it_testb_frozen_blind_report.json") == EXPECTED_TESTB_BLIND_SHA
    assert old_s2.sha256_file(v4 / "exploratory_gemma4_e2b_it_shead_arm_report.json") == EXPECTED_SHEAD_SHA
    with tempfile.TemporaryDirectory() as td:
        tp = Path(td) / "g.json"
        old_s2.atomic_write_json(tp, {"status": "OK", "sha": au["shuf_ans_sha256"]})
        assert json.loads(tp.read_text())["status"] == "OK"
    print(f"[self_test] ALL CHECKS PASSED in {time.time() - t0:.2f}s")


def mode_run(args: argparse.Namespace) -> None:
    t0 = time.time()
    import torch
    import torch.nn.functional as F
    from transformers import AutoTokenizer

    assert torch.cuda.is_available()
    v4 = default_v4_dir()
    tb_p = v4 / "exploratory_gemma4_e2b_it_testb_frozen_blind_report.json"
    assert old_s2.sha256_file(tb_p) == EXPECTED_TESTB_BLIND_SHA
    assert old_s2.sha256_file(v4 / "exploratory_gemma4_e2b_it_shead_arm_report.json") == EXPECTED_SHEAD_SHA
    ref_l01 = json.loads(tb_p.read_text(encoding="utf-8"))["b2_iv_head_ranking_L15_34"]["by_lambda"]["lam_0.01"]

    snap_it = Path.home() / ".cache/huggingface/hub/models--google--gemma-4-E2B-it/snapshots" / REV_E2B_IT
    qtok = AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B-Base", local_files_only=True)
    gtok = AutoTokenizer.from_pretrained(str(snap_it), local_files_only=True)
    recs, _, _, _ = g2s1_mod.build_g1_eval_records(gtok)
    raw_p = [gtok.decode(r["ids_raw"][1:], skip_special_tokens=False) for r in recs]
    leak_probe = raw_p[:5]
    mix = v0935.build_training_mixes(qtok, gtok, raw_p)
    nc_ids = mix["nc_ids"]
    nc_items = mix["nc_items"]
    nc_ans_real = [int(x) for x in mix["nc_ans"]]
    nc_ftags = [str(it["family_tag"]) for it in nc_items]
    assert len(nc_ids) == len(nc_ans_real) == len(nc_ftags) == 8000
    nc_ids_sha = v0935.sha256_id_lists(nc_ids)
    nc_ans_shuf, derange_audit = within_family_value_derange(nc_ftags, nc_ans_real, SEED_DERANGE)
    print(f"[DERANGE OK] n=8000 families={derange_audit['n_families']} unchanged=0 sha={derange_audit['shuf_ans_sha256'][:16]}...", flush=True)

    chat50_reqs = list(json.loads(v0935.default_chat50_path().read_text(encoding="utf-8"))["requests"])
    wt_fish, _, cf_prompts, _, pool_hashes = tb_mod.build_disjoint_wt2_and_chat_prompts(qtok, gtok, chat50_reqs)
    assert pool_hashes["wt2_fisher_sha256"] == EXPECTED_WT2_FISH_SHA
    assert pool_hashes["chat_fisher_prompts_sha256"] == EXPECTED_CHAT_FISH_SHA
    xs_ids, _, _ = tb_mod.build_fresh_xstruct_nontest(gtok, set(raw_p))
    assert v0935.sha256_id_lists(xs_ids) == EXPECTED_XSTRUCT_FULL_SHA
    del recs, raw_p, mix, nc_items, qtok

    # Load SINGLE GPU model (zero held-out items evaluated!)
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

    # 1. Exact B2(iv) L15..L34 Fisher denominator (shared between real and shuffled!)
    l15_layers = list(range(15, 35))
    b15_wtf = tb_mod.cache_full_seq_prefix(lm, wt_fish[:32], 15, dev, batch_size=8)
    b15_chf = tb_mod.cache_full_seq_prefix(lm, cf_full[:32], 15, dev, batch_size=8)
    c15_g = tb_mod.cache_single_token_prefix(lm, xs_ids[:280], 15, dev, batch_size=64)
    A15, G15, fm15 = tb_mod.accumulate_true_fisher_kfac(
        lm, W_lm, sc_val, 15, l15_layers, b15_wtf, b15_chf, cf_plens[:32], c15_g,
        mc_samples=1, seed=tb_mod.SEED_TB_FISHER_L15_MC, dev=dev, wt2_pos_per=12, chat_pos_per=12, guard_max_n=280,
    )
    del b15_wtf, b15_chf, c15_g, wt_fish, cf_prompts, cf_full, xs_ids
    gc.collect(); torch.cuda.empty_cache()

    # 2. Stream BOTH real and deranged step-0 gradients over exact same cached L0..L14 prefix!
    t_real = torch.tensor(nc_ans_real, dtype=torch.long)
    t_shuf = torch.tensor(nc_ans_shuf, dtype=torch.long)
    D = int(lm.config.hidden_size)
    g_real = {(li, hi): torch.zeros((int(layers[li].self_attn.head_dim), D), dtype=torch.float64) for li in l15_layers for hi in range(tb_mod.N_Q_HEADS)}
    g_shuf = {(li, hi): torch.zeros((int(layers[li].self_attn.head_dim), D), dtype=torch.float64) for li in l15_layers for hi in range(tb_mod.N_Q_HEADS)}

    for ch0 in range(0, len(nc_ids), 1000):
        ch1 = min(len(nc_ids), ch0 + 1000)
        c15_tr = tb_mod.cache_single_token_prefix(lm, nc_ids[ch0:ch1], 15, dev, batch_size=64)
        gl: dict[int, Any] = {}; xc: dict[int, Any] = {}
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
                ix = list(range(st, min(ch1 - ch0, st + 64)))
                for tgt_all, g_acc in ((t_real, g_real), (t_shuf, g_shuf)):
                    gl.clear(); xc.clear()
                    hr = tb_mod.replay_single_token_batch(lm, c15_tr, ix, dev)
                    lg = gp_mod.apply_softcap(F.linear(hr.to(W_lm.dtype), W_lm).float(), sc_val)
                    F.cross_entropy(lg, tgt_all[ch0 + st : ch0 + st + len(ix)].to(dev), reduction="sum").backward()
                    for li in l15_layers:
                        hd = int(layers[li].self_attn.head_dim)
                        gg = gl[li].grad.detach()[:, 0, :].view(len(ix), tb_mod.N_Q_HEADS, hd).to(torch.float64)
                        xli = xc[li]
                        for hi in range(tb_mod.N_Q_HEADS):
                            g_acc[(li, hi)] += (gg[:, hi, :].T @ xli).cpu()
                    del hr, lg
        finally:
            for hk in hks:
                hk.remove()
        del c15_tr

    n_inv = 1.0 / float(len(nc_ids))
    rows: list[dict[str, Any]] = []
    for li in l15_layers:
        ea, Qa = torch.linalg.eigh(A15[li].double())
        eac = ea.clamp(min=0.0)
        tr_a = float(eac.sum().item())
        inv_a_sum = float((1.0 / (eac + LAM)).sum().item())
        lt = str(lm.config.layer_types[li])
        hd = int(layers[li].self_attn.head_dim)
        for hi in range(tb_mod.N_Q_HEADS):
            eg, Qg = torch.linalg.eigh(G15[(li, hi)].double())
            egc = eg.clamp(min=0.0)
            tr_g = float(egc.sum().item())
            inv_g_sum = float((1.0 / (egc + LAM)).sum().item())
            denom_mat = (egc[:, None] + LAM) * (eac[None, :] + LAM)

            gr = g_real[(li, hi)] * n_inv
            gs = g_shuf[(li, hi)] * n_inv
            Mr = Qg.T @ gr @ Qa
            Ms = Qg.T @ gs @ Qa
            s_real = float(((Mr * Mr) / denom_mat).sum().item())
            s_shuf = float(((Ms * Ms) / denom_mat).sum().item())
            num_real = float((gr * gr).sum().item())
            num_shuf = float((gs * gs).sum().item())
            cos_grad = float((gr * gs).sum().item() / max(math.sqrt(num_real * num_shuf), 1e-30))
            inv_tr = inv_g_sum * inv_a_sum
            rows.append({
                "head": f"L{li}H{hi}", "layer": li, "h": hi, "type": lt, "head_dim": hd, "n_params": hd * D,
                "S_real": round(s_real, 6), "S_shuf": round(s_shuf, 6),
                "numer_real_fro2": float(f"{num_real:.8e}"), "numer_shuf_fro2": float(f"{num_shuf:.8e}"),
                "grad_cosine_real_vs_shuf": round(cos_grad, 6),
                "denom_inv_trace": float(f"{inv_tr:.8e}"),
                "denom_inv_mean_per_param": float(f"{inv_tr / float(hd * D):.8e}"),
                "denom_curv_trace_trG_trA": float(f"{tr_g * tr_a:.8e}"),
                "tr_G": float(f"{tr_g:.8e}"), "tr_A": float(f"{tr_a:.8e}"),
            })

    # Unload GPU cleanly & assert < 128 MB
    del A15, G15, g_real, g_shuf, W_lm, lm_head, _norm, layers, lm, model
    gc.collect(); torch.cuda.empty_cache(); torch.cuda.synchronize()
    resid_mb = round(torch.cuda.memory_allocated() / (1024.0 * 1024.0), 2)
    assert resid_mb < 128.0, f"Residual VRAM {resid_mb} MB"

    # Compute ranks for real/shuf full S_head and numerator alone
    def _add_rank(key: str, rkey: str) -> dict[str, int]:
        sr = sorted(rows, key=lambda r: -float(r[key]))
        rm = {}
        for i, rr in enumerate(sr, 1):
            rr[rkey] = i
            rm[rr["head"]] = i
        return rm

    rk_sr = _add_rank("S_real", "rank_S_real")
    rk_ss = _add_rank("S_shuf", "rank_S_shuf")
    rk_nr = _add_rank("numer_real_fro2", "rank_numer_real")
    rk_ns = _add_rank("numer_shuf_fro2", "rank_numer_shuf")
    _add_rank("denom_inv_trace", "rank_denom_inv_trace")

    # Verify exact parity with committed 6acbea6!
    top15_real = sorted(rows, key=lambda r: r["rank_S_real"])[:15]
    assert [r["head"] for r in top15_real] == [r["head"] for r in ref_l01["top15"]]
    max_top15_diff = max(abs(top15_real[i]["S_real"] - ref_l01["top15"][i]["S_head"]) for i in range(15))
    assert max_top15_diff < 1e-4, max_top15_diff

    def _corrs(sub: list[dict[str, Any]]) -> dict[str, Any]:
        sr = [float(r["S_real"]) for r in sub]
        ss = [float(r["S_shuf"]) for r in sub]
        nr = [float(r["numer_real_fro2"]) for r in sub]
        ns = [float(r["numer_shuf_fro2"]) for r in sub]
        di = [float(r["denom_inv_trace"]) for r in sub]
        dm = [float(r["denom_inv_mean_per_param"]) for r in sub]
        dc = [float(r["denom_curv_trace_trG_trA"]) for r in sub]
        return {
            "S_real_vs_S_shuf": _sp(sr, ss),
            "numer_real_vs_numer_shuf": _sp(nr, ns),
            "S_real_vs_numer_real": _sp(sr, nr),
            "S_shuf_vs_numer_shuf": _sp(ss, ns),
            "S_real_vs_denom_inv_trace": _sp(sr, di),
            "S_real_vs_denom_inv_mean_per_param": _sp(sr, dm),
            "S_real_vs_denom_curv_trace_trG_trA": _sp(sr, dc),
            "S_shuf_vs_denom_inv_trace": _sp(ss, di),
            "mean_grad_cosine_real_vs_shuf": round(float(np.mean([r["grad_cosine_real_vs_shuf"] for r in sub])), 6),
            "median_grad_cosine_real_vs_shuf": round(float(np.median([r["grad_cosine_real_vs_shuf"] for r in sub])), 6),
        }

    corrs = {
        "all_160": _corrs(rows),
        "full_attention_32": _corrs([r for r in rows if r["type"] == "full_attention"]),
        "sliding_attention_128": _corrs([r for r in rows if r["type"] == "sliding_attention"]),
    }

    by_h = {r["head"]: r for r in rows}
    tracked = {
        "TOP3": {h: {k: by_h[h][k] for k in ("type", "S_real", "rank_S_real", "S_shuf", "rank_S_shuf", "numer_real_fro2", "rank_numer_real", "numer_shuf_fro2", "rank_numer_shuf", "rank_denom_inv_trace", "grad_cosine_real_vs_shuf")} for h in TOP3_NAMES},
        "MED3": {h: {k: by_h[h][k] for k in ("type", "S_real", "rank_S_real", "S_shuf", "rank_S_shuf", "numer_real_fro2", "rank_numer_real", "numer_shuf_fro2", "rank_numer_shuf", "rank_denom_inv_trace", "grad_cosine_real_vs_shuf")} for h in MED3_NAMES},
        "CHAT_OWN": {h: {"rank_S_real": rk_sr[h], "rank_S_shuf": rk_ss[h], "rank_numer_real": rk_nr[h], "rank_numer_shuf": rk_ns[h], "grad_cos": by_h[h]["grad_cosine_real_vs_shuf"]} for h in ("L27H7", "L29H1", "L29H5")},
    }
    ref_sc = score_referee_g1_g3(
        corrs["all_160"]["S_real_vs_S_shuf"]["rho"],
        corrs["all_160"]["numer_real_vs_numer_shuf"]["rho"],
        {h: rk_ss[h] for h in TOP3_NAMES},
        {h: rk_ns[h] for h in TOP3_NAMES},
    )

    shuf_top15_full = [{"rank_S_shuf": r["rank_S_shuf"], "head": r["head"], "type": r["type"], "S_shuf": r["S_shuf"], "rank_S_real": r["rank_S_real"], "rank_numer_shuf": r["rank_numer_shuf"], "grad_cos": r["grad_cosine_real_vs_shuf"]} for r in sorted(rows, key=lambda x: x["rank_S_shuf"])[:15]]
    real_top15_numer = [{"rank_numer_real": r["rank_numer_real"], "head": r["head"], "type": r["type"], "numer_real_fro2": r["numer_real_fro2"], "rank_S_real": r["rank_S_real"], "rank_numer_shuf": r["rank_numer_shuf"]} for r in sorted(rows, key=lambda x: x["rank_numer_real"])[:15]]

    report: dict[str, Any] = {
        "status": "OK",
        "experiment": "GEMMA4_E2B_IT_S_HEAD_SHUFFLED_TARGET_CONTROL",
        "authority_ref": "AUTHOR'S NOTE 2026-12-07 19:44 PT (locked at 8daf287)",
        "model_chat": f"google/gemma-4-E2B-it@{REV_E2B_IT}",
        "heldout_items_read": 0,
        "training_steps_run": 0,
        "formula": {
            "full_S_head": "sum_{i,j} M_{ij}^2 / ((e_{G,i} + lam) * (e_{A,j} + lam)), M = Q_G^T grad Q_A, lam = 0.01, e clamped >= 0",
            "numerator_alone": "sum_{i,j} M_{ij}^2 = ||grad||_F^2 (orthogonal invariance of Frobenius norm)",
            "denominator_inv_trace": "sum_{i,j} 1 / ((e_{G,i} + lam) * (e_{A,j} + lam)) = Tr((G + lam I)^-1) * Tr((A + lam I)^-1)",
            "denominator_curv_trace": "Tr(G) * Tr(A)",
        },
        "upstream_hashes": {"testb_blind": EXPECTED_TESTB_BLIND_SHA, "shead_arm": EXPECTED_SHEAD_SHA, "c67f00ed_nc_ids": nc_ids_sha, "pool_hashes": pool_hashes},
        "parity_vs_6acbea6": {"top15_exact_order": True, "max_top15_S_diff": round(max_top15_diff, 8), "fisher_meta_L15": fm15},
        "derangement_audit": derange_audit,
        "spearman_correlations": corrs,
        "tracked_head_ranks": tracked,
        "top15_shuffled_full_S_head": shuf_top15_full,
        "top15_real_numerator_alone": real_top15_numer,
        "referee_predictions_scorecard_1944pt_g1_g3": ref_sc,
        "all_160_heads": sorted(rows, key=lambda r: r["rank_S_real"]),
        "open_book_disclaimer": "OPEN-BOOK CONTROL ONLY: zero training, zero held-out items evaluated; stays out of paper/.",
        "zero_text_stored": True,
        "script_sha256": old_s2.sha256_file(Path(__file__).resolve()),
        "post_unload_vram_mb": resid_mb,
        "elapsed_sec": round(time.time() - t0, 2),
    }
    sw_mod.assert_zero_raw_text_in_json(report, leak_probe)
    out_p = Path(args.report)
    old_s2.atomic_write_json(out_p, report)
    print(f"[DONE] Wrote {out_p} ({out_p.stat().st_size} B, sha256={old_s2.sha256_file(out_p)})")
    print(f"  ALL-160 rho: S_full={corrs['all_160']['S_real_vs_S_shuf']['rho']:.4f} | numer={corrs['all_160']['numer_real_vs_numer_shuf']['rho']:.4f} | S_real vs denom_inv={corrs['all_160']['S_real_vs_denom_inv_trace']['rho']:.4f} (per_param={corrs['all_160']['S_real_vs_denom_inv_mean_per_param']['rho']:.4f}) | trG*trA={corrs['all_160']['S_real_vs_denom_curv_trace_trG_trA']['rho']:.4f}")
    print(f"  FULL-32 rho: S_full={corrs['full_attention_32']['S_real_vs_S_shuf']['rho']:.4f} | numer={corrs['full_attention_32']['numer_real_vs_numer_shuf']['rho']:.4f} | SLID-128: S_full={corrs['sliding_attention_128']['S_real_vs_S_shuf']['rho']:.4f} | numer={corrs['sliding_attention_128']['numer_real_vs_numer_shuf']['rho']:.4f}")
    print(f"  TOP3 shuf full ranks={ {h: rk_ss[h] for h in TOP3_NAMES} } | numer shuf={ {h: rk_ns[h] for h in TOP3_NAMES} } | numer real={ {h: rk_nr[h] for h in TOP3_NAMES} }")
    print(f"  MED3 shuf full ranks={ {h: rk_ss[h] for h in MED3_NAMES} } | numer shuf={ {h: rk_ns[h] for h in MED3_NAMES} } | G={ref_sc['n_matched']}/3 | VRAM={resid_mb:.2f}MB | {report['elapsed_sec']:.1f}s")


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="19:44 PT: S_head within-family deranged-target control.")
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
