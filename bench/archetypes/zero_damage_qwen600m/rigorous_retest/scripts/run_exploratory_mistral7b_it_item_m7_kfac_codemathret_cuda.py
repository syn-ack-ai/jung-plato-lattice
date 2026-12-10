#!/usr/bin/env python3
"""Item M7-KFAC-CodeMathRet: Additive Multi-Domain Curvature Guard (F_base + F_ret + F_gsm_train)
on Mistral-7B-Instruct-v0.3 (M7_WOV7, Mix A unchanged, ZERO math/code/return task training).

Scientific Motivation:
  1. Iter 7 (Item M7-T, a63706e) showed 3-seed M7_WOV7@1000 causes 0% accuracy damage on
     HumanEval-164 (-0.20 pp ns) and GSM8K-200 (+0.33 pp ns), YET exposed a hidden exact fp32 KL
     blind spot: 3.170e-4 (6.25x chat50) on HumanEval and 6.468e-4 (12.74x chat50) on GSM8K.
  2. Iter 8 & Iter 10 (Item M7-KFAC-RetGuard, 98f391d / b54a066) proved unguarded M7_WOV7 intruded
     594x preferentially into the unguarded F_ret subspace, and adding mu_ret=50.0 (0.98% random-
     probe overhead, ZERO return training) lifted V:S3 +22.5/+27.5 pp, cleared 0/30 missed c2:
     stay-out bars, hit new Mistral high V_ALL_7=0.8089, and lowered OASST2 KD to 0.953x.
  3. Test here: Keep Mix A training data BIT-FOR-BIT UNCHANGED and keep kfac_m7_wov7_bigchat_1024.pt
     (b6492f6d9e99) + kfac_retguard_160_m7_wov7.pt BIT-FOR-BIT UNCHANGED, adding ONE new additive
     true-Fisher curvature term F_gsm built from 256 greedy untouched Mistral replies on the
     Author-approved openai/gsm8k@740312ad TRAIN split (100% disjoint from GSM8K test, HumanEval,
     Mix A, X_struct, Dolly-1024, RETGUARD_160, chat50, KD fresh, and all 51 eval cells!):
         L_kfac = mu_kfac * F_mix(dQ) + mu_ret * F_ret(dQ) + mu_gsm * F_gsm(dQ)

Questions answered in ONE clean pass:
  (A) Pre-train nullspace intrusion audit on F_gsm for unit-norm random probe vs saved unguarded
      M7_WOV7@1000 vs saved RetGuard mu50@1000 & mu250@1000.
  (B) Exact Phase B IEEE fp32 KL on ALL response tokens of untouched GSM8K-200 & HumanEval-164
      comparing ZERO_CONTROL, saved unguarded M7_WOV7@1000, saved RetGuard mu50@1000,
      CodeMathRet@500, and CodeMathRet@1000 side-by-side on the exact same untouched traces!
  (C) Does additive F_gsm + F_ret collapse the 12.74x GSM8K (and cross-domain 6.25x HumanEval)
      KL blind spot while preserving V_ALL_7 >= 0.808, WEAK-8 >= 0.88, V:S3 >= 0.85, 0/30 missed
      c2: stay-out bars, and 0% real-world accuracy loss on HumanEval-164 (bwrap) & GSM8K-200?

Safety invariants:
  - 300 W GPU cap, TF32=False, zero_text_stored=True, 0 paper/ edits, privacy-clean JSON.
  - Hard-requires Linux /usr/bin/bwrap for HumanEval execution; 10-item calibration gate on both
    real-world benchmarks; exact 0.0 pre-train zero-delta & grad-ckpt parity; exact 0.000e+00
    Phase B fp32 ZERO_CONTROL across all 4 suites; <128 MB residual VRAM post-unload.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import os
import platform
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np

os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("TOKENIZERS_OFFLINE", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import run_exploratory_gemma4_e2b_it_g2_step2_train_cuda as old_s2  # noqa: E402
import run_exploratory_gemma4_e2b_it_item_kv14_frozen_key_alignment_cuda as kv14_mod  # noqa: E402
import run_exploratory_gemma4_e2b_it_item_t_thinking_gate_cuda as item_t  # noqa: E402
import run_exploratory_gemma4_e2b_it_item_u_thinkguard_cuda as item_u  # noqa: E402
import run_exploratory_gemma4_e2b_it_item_w3_bigchat_kfac_cuda as w3_mod  # noqa: E402
import run_exploratory_gemma4_e2b_it_item_w3s_small_dolly64_kfac_cuda as w3s_mod  # noqa: E402
import run_exploratory_mistral7b_it_item_m7_g1_gap_census_cuda as m7g1  # noqa: E402
import run_exploratory_mistral7b_it_item_m7_g2_3seed_option_a_cuda as opt_a  # noqa: E402
import run_exploratory_mistral7b_it_item_m7_g2_pilot_lr15_cuda as m7lr15  # noqa: E402
import run_exploratory_mistral7b_it_item_m7_g2_pilot_s101_wov7_cuda as m7p  # noqa: E402
import run_exploratory_mistral7b_it_item_m7_kfac_retguard_cuda as m7rg  # noqa: E402
import run_exploratory_mistral7b_it_item_m7_s3_bal_5050_cuda as m7bal  # noqa: E402
import run_exploratory_mistral7b_it_item_m7_t_real_bench_gate_cuda as m7t  # noqa: E402


# ---------------------------------------------------------------------------
# Pinned Constants & Cache Paths
# ---------------------------------------------------------------------------
SEED_M7_GSM_TRAIN = 20263041
SEED_M7_GSM_MC = 20263042
SEED_M7_CMR_PROBE = 20263043
BOOT_SEED_CMR = 20263044

N_GSM_TRAIN = 256
GSM_TRAIN_MAX_NEW = 256
GSM_KFAC_POS_PER = w3_mod.CHAT_W3_POS_PER  # 16 evenly spaced reply positions per prompt
GSM_KFAC_MC_SAMPLES = m7p.KFAC_MC_SAMPLES  # 2

DEFAULT_MU_KFAC = m7rg.DEFAULT_MU_KFAC  # 2000.0
DEFAULT_MU_RET = 50.0  # Verified Iter 10 sweet spot (0/30 missed c2: bars, V_ALL_7=0.8089)
DEFAULT_MU_GSM = 250.0  # ~0.5x Dolly-chat unmixed weight (0.4965^2 * 2000 = 493)
DEFAULT_LR = m7lr15.LR15_PEAK  # 1.5e-4
DEFAULT_STEPS = m7rg.DEFAULT_STEPS  # 1000
EARLY_STEP = m7rg.EARLY_STEP  # 500
WARMUP_STEPS = m7rg.WARMUP_STEPS  # 30
COSINE_MIN_MULT = m7rg.COSINE_MIN_MULT  # 0.1
EXPECTED_KFAC_SHA_PREFIX = m7rg.EXPECTED_KFAC_SHA_PREFIX  # "b6492f6d9e99"


def format_mu_tag(prefix: str, val: float) -> str:
    if abs(val - round(val)) < 1e-9:
        return f"{prefix}{int(round(val))}"
    return m7rg.format_float_tag(prefix, val)


def cmr_cache_dir() -> Path:
    return Path.home() / "systemone" / "saved_livesync_ckpts" / "mistral7b_it_item_m7_kfac_codemathret"


def gsm_kfac_cache_path() -> Path:
    return cmr_cache_dir() / "kfac_gsmtrain256_m7_wov7.pt"


def run_ckpt_dir(mu_ret: float, mu_gsm: float, lr_peak: float, seed: int) -> Path:
    tag = (
        f"m7_wov7_{format_mu_tag('mr', mu_ret)}_{format_mu_tag('mg', mu_gsm)}_"
        f"{m7rg.format_float_tag('lr', lr_peak)}_s{seed}"
    )
    return cmr_cache_dir() / tag


def default_report_path(mu_ret: float, mu_gsm: float, lr_peak: float, seed: int) -> Path:
    tag = (
        f"{format_mu_tag('mr', mu_ret)}_{format_mu_tag('mg', mu_gsm)}_"
        f"{m7rg.format_float_tag('lr', lr_peak)}_s{seed}"
    )
    return (
        SCRIPT_DIR.parent
        / "v4_reasoning_unlock"
        / f"exploratory_mistral7b_it_item_m7_kfac_codemathret_{tag}_report.json"
    )


def _grams12(s: str) -> set[tuple[str, ...]]:
    toks = item_u._norm_text(s).split()
    if len(toks) < 12:
        return set()
    return {tuple(toks[i : i + 12]) for i in range(len(toks) - 11)}


# ---------------------------------------------------------------------------
# Zero-Leakage GSM8K Train-256 Loader & Multi-Surface Disjointness Verifier
# ---------------------------------------------------------------------------
def load_gsm8k_train_256_and_verify_disjoint(
    mtok: Any,
    he_rows: list[dict[str, Any]],
    cpu: dict[str, Any],
    ret_pool: dict[str, Any],
) -> tuple[list[list[int]], dict[str, Any]]:
    """Sample N=256 GSM8K TRAIN questions (pinned rev 740312ad) & assert 0 overlap with ALL eval/test pools."""
    import pyarrow.parquet as pq

    tr_p = item_u.gsm8k_train_parquet_path()
    te_p = item_u.gsm8k_test_parquet_path()
    assert tr_p.is_file() and te_p.is_file(), f"Missing pinned GSM8K parquet(s): {tr_p}, {te_p}"
    tr_sha = old_s2.sha256_file(tr_p)
    te_sha = old_s2.sha256_file(te_p)
    assert tr_sha == item_u.EXPECTED_GSM8K_TRAIN_SHA, (tr_sha, item_u.EXPECTED_GSM8K_TRAIN_SHA)
    assert te_sha == item_u.EXPECTED_GSM8K_TEST_SHA, (te_sha, item_u.EXPECTED_GSM8K_TEST_SHA)

    tr_all = pq.read_table(tr_p).to_pylist()
    te_all = pq.read_table(te_p).to_pylist()
    assert len(tr_all) == item_u.EXPECTED_GSM8K_TRAIN_ROWS, len(tr_all)
    assert len(te_all) == item_u.EXPECTED_GSM8K_TEST_ROWS, len(te_all)

    tr_qs = [str(r["question"]) for r in tr_all]
    te_qs = [str(r["question"]) for r in te_all]
    tr_norm_all = {item_u._norm_text(q) for q in tr_qs}
    te_norm_all = {item_u._norm_text(q) for q in te_qs}
    assert len(tr_norm_all & te_norm_all) == 0, "GSM8K full train/test normalized overlap!"

    # Filter out any GSM8K-train row sharing a normalized match or 12-gram with ANY of the 1,319 GSM8K-test rows
    # or 164 HumanEval prompts BEFORE deterministic sampling -> guarantees strict 0 overlap on every metric!
    te_g12: set[tuple[str, ...]] = set()
    for q in te_qs:
        te_g12.update(_grams12(q))
    he_norm = {item_u._norm_text(str(r["prompt"])) for r in he_rows}
    he_g12: set[tuple[str, ...]] = set()
    for r in he_rows:
        he_g12.update(_grams12(str(r["prompt"])))

    # Also decode chat50 / kd_fresh / dolly_prompt_ids to check normalized text disjointness beyond wrappers
    dolly_ids = cpu["dolly_prompt_ids"]
    other_norm: set[str] = set()
    for seq_pool in (cpu["chat50_ids"], cpu["kd_fresh_ids"], dolly_ids):
        for s in seq_pool:
            other_norm.add(item_u._norm_text(mtok.decode(s, skip_special_tokens=True)))
    # Check active BBH JSONs if present (never touch sealed BBH)
    bbh_norm: set[str] = set()
    bbh_checked = 0
    bbh_dir = Path.home() / "systemone" / "saved_livesync_ckpts" / "bbh_active_pinned"
    if bbh_dir.is_dir():
        for jp in sorted(bbh_dir.glob("*.json")):
            obj = json.loads(jp.read_text(encoding="utf-8"))
            exs = obj.get("examples", []) if isinstance(obj, dict) else []
            for e in exs:
                if isinstance(e, dict) and "input" in e:
                    bbh_norm.add(item_u._norm_text(str(e["input"])))
                    bbh_checked += 1

    eligible_idxs: list[int] = []
    for idx_i, q in enumerate(tr_qs):
        qn = item_u._norm_text(q)
        if qn in te_norm_all or qn in he_norm or qn in other_norm or qn in bbh_norm:
            continue
        qg12 = _grams12(q)
        if (qg12 & te_g12) or (qg12 & he_g12):
            continue
        eligible_idxs.append(idx_i)
    assert len(eligible_idxs) >= N_GSM_TRAIN * 10, f"Too few eligible GSM8K-train rows: {len(eligible_idxs)}"

    rng = np.random.default_rng(SEED_M7_GSM_TRAIN)
    chosen_pos = sorted(int(x) for x in rng.choice(len(eligible_idxs), size=N_GSM_TRAIN, replace=False))
    idxs = [eligible_idxs[p] for p in chosen_pos]
    assert len(idxs) == N_GSM_TRAIN and len(set(idxs)) == N_GSM_TRAIN
    sub_qs = [tr_qs[i] for i in idxs]
    sub_norm = {item_u._norm_text(q) for q in sub_qs}
    assert len(sub_norm) == N_GSM_TRAIN, "Duplicate normalized question in GSM8K-train-256 sample!"

    sub_g12: set[tuple[str, ...]] = set()
    for q in sub_qs:
        sub_g12.update(_grams12(q))

    assert len(sub_norm & te_norm_all) == 0, "Normalized overlap with GSM8K test!"
    assert len(sub_norm & he_norm) == 0, "Normalized overlap with HumanEval!"
    assert len(sub_norm & other_norm) == 0, "Normalized overlap with chat50/KD/Dolly!"
    assert len(sub_norm & bbh_norm) == 0, "Normalized overlap with active BBH!"
    n_g12_te = len(sub_g12 & te_g12)
    n_g12_he = len(sub_g12 & he_g12)
    assert n_g12_he == 0, f"12-gram overlap with HumanEval: {n_g12_he}"
    assert n_g12_te == 0, f"12-gram overlap with GSM8K test: {n_g12_te}"

    # Encode in native Mistral [INST]...[/INST] using exact Item T / M7-T GSM8K user template
    user_prompts = [item_t.TMPL_GSM8K.format(question=q) for q in sub_qs]
    prompt_ids = m7t.encode_mistral_chat_prompts(mtok, user_prompts)
    assert len(prompt_ids) == N_GSM_TRAIN and all(len(p) >= 8 for p in prompt_ids)

    # Exact token-sequence disjointness vs Mix A, X_struct, Dolly-1024, all eval records, RETGUARD_160, chat50, KD fresh
    gsm_set = {tuple(p) for p in prompt_ids}
    assert len(gsm_set) == N_GSM_TRAIN
    eval_set: set[tuple[int, ...]] = set()
    for r in cpu["records"]:
        for k in ("ids_pri_space", "ids_raw", "ids_pri_colon", "ids_free"):
            v = r.get(k)
            if v is not None:
                eval_set.add(tuple(v))
    assert len(gsm_set & eval_set) == 0, "Token sequence overlap with synthetic eval!"
    assert len(gsm_set & {tuple(s) for s in cpu["tr_ids"]}) == 0, "Overlap with Mix A!"
    assert len(gsm_set & {tuple(s) for s in cpu["xs_ids"]}) == 0, "Overlap with X_struct!"
    assert len(gsm_set & {tuple(s) for s in dolly_ids}) == 0, "Overlap with Dolly-1024!"
    assert len(gsm_set & {tuple(s) for s in cpu["chat50_ids"]}) == 0, "Overlap with chat50!"
    assert len(gsm_set & {tuple(s) for s in cpu["kd_fresh_ids"]}) == 0, "Overlap with KD fresh!"
    assert len(gsm_set & {tuple(s) for s in ret_pool["seqs"]}) == 0, "Overlap with RETGUARD_160!"

    # Hash prompt_ids + indices before dropping all raw text from RAM
    h_ids = hashlib.sha256()
    for p in prompt_ids:
        h_ids.update((",".join(str(x) for x in p) + "\n").encode("utf-8"))
    meta = {
        "repo_id": "openai/gsm8k",
        "revision": item_u.EXPECTED_GSM8K_REV,
        "train_sha256": tr_sha,
        "test_sha256_checked_only": te_sha,
        "eligible_train_rows": len(eligible_idxs),
        "filtered_train_rows": len(tr_qs) - len(eligible_idxs),
        "sample_n": N_GSM_TRAIN,
        "sample_seed": SEED_M7_GSM_TRAIN,
        "sample_indices_sha256": hashlib.sha256(json.dumps(idxs).encode("utf-8")).hexdigest(),
        "prompt_ids_sha256": h_ids.hexdigest(),
        "overlap_train_vs_test_norm": 0,
        "overlap_sample_vs_humaneval_norm": 0,
        "overlap_sample_vs_humaneval_12gram": n_g12_he,
        "overlap_sample_vs_full_gsm8k_test_12gram": n_g12_te,
        "overlap_sample_vs_chat_kd_dolly_norm": 0,
        "active_bbh_examples_checked": bbh_checked,
        "overlap_sample_vs_all_token_pools": 0,
    }
    del tr_all, te_all, tr_qs, te_qs, sub_qs, user_prompts, tr_norm_all, te_norm_all, sub_norm
    del te_g12, he_norm, he_g12, sub_g12, other_norm, bbh_norm, eval_set, gsm_set
    return prompt_ids, meta


# ---------------------------------------------------------------------------
# Build or Load Cached True-Fisher F_gsm on M7_WOV7
# ---------------------------------------------------------------------------
def build_or_load_gsm_train_kfac(
    model: Any,
    lm: Any,
    W_lm: Any,
    gsm_prompt_ids: list[list[int]],
    gsm_meta: dict[str, Any],
    dev: Any,
) -> tuple[dict[int, Any], dict[tuple[int, int], Any], dict[str, Any], str]:
    import torch

    cache_path = gsm_kfac_cache_path()
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    if cache_path.is_file():
        pl = torch.load(cache_path, map_location="cpu", weights_only=False)
        assert pl.get("prompt_ids_sha256") == gsm_meta["prompt_ids_sha256"], (
            pl.get("prompt_ids_sha256"), gsm_meta["prompt_ids_sha256"]
        )
        assert pl.get("sample_indices_sha256") == gsm_meta["sample_indices_sha256"]
        assert pl.get("train_sha256") == gsm_meta["train_sha256"]
        assert int(pl.get("max_new_tokens", -1)) == GSM_TRAIN_MAX_NEW
        assert int(pl.get("pos_per_prompt", -1)) == GSM_KFAC_POS_PER
        assert int(pl.get("mc_samples", -1)) == GSM_KFAC_MC_SAMPLES
        assert int(pl.get("seed_gsm_mc", -1)) == SEED_M7_GSM_MC
        assert int(pl.get("pos_cnt", -1)) >= N_GSM_TRAIN * 10
        assert int(pl.get("draw_cnt", -1)) == int(pl.get("pos_cnt", -1)) * GSM_KFAC_MC_SAMPLES
        assert pl.get("model_revision") == m7g1.EXPECTED_REV_MISTRAL
        assert tuple((int(x[0]), int(x[1])) for x in pl["heads"]) == m7p.M7_WOV7_HEADS
        assert tuple(int(x) for x in pl["layers"]) == m7p.M7_WOV7_LAYERS
        A_gsm = {int(k): v.float().cpu() for k, v in pl["A_gsm"].items()}
        G_gsm = {(int(k[0]), int(k[1])): v.float().cpu() for k, v in pl["G_gsm"].items()}
        for li in m7p.M7_WOV7_LAYERS:
            assert A_gsm[li].shape == (m7g1.MISTRAL_HIDDEN_SIZE, m7g1.MISTRAL_HIDDEN_SIZE) and torch.isfinite(A_gsm[li]).all()
        for lh in m7p.M7_WOV7_HEADS:
            assert G_gsm[lh].shape == (m7g1.MISTRAL_HEAD_DIM, m7g1.MISTRAL_HEAD_DIM) and torch.isfinite(G_gsm[lh]).all()
        sha = old_s2.sha256_file(cache_path)
        meta = dict(pl["meta"])
        meta["loaded_from_cache"] = True
        return A_gsm, G_gsm, meta, sha

    print(
        f"[M7-CodeMathRet] Generating greedy untouched Mistral replies on {N_GSM_TRAIN} GSM8K-train prompts "
        f"(max_new={GSM_TRAIN_MAX_NEW}) for true-Fisher F_gsm...",
        flush=True,
    )
    t_kf0 = time.time()
    g_tr = m7t.generate_mistral_greedy_sorted(model, gsm_prompt_ids, GSM_TRAIN_MAX_NEW, batch_size=16, dev=dev)
    assert g_tr["total_tokens"] >= N_GSM_TRAIN * 20, f"Unexpectedly tiny GSM8K train replies: {g_tr['total_tokens']}"
    assert all(len(r) >= 1 for r in g_tr["replies"]), "Empty GSM8K-train reply encountered!"

    # Match m7p._sel_dolly_sorted & m7t.build_fp32_all_resp_context symmetrically:
    # For s = p + r (no EOS appended, len = pl + R), lo = pl - 1 predicts r[0] and hi_p = len(s) - 2 predicts r[R-1].
    full_seqs = [p + r for p, r in zip(gsm_prompt_ids, g_tr["replies"])]
    plens = [len(p) for p in gsm_prompt_ids]
    order = sorted(range(len(full_seqs)), key=lambda i: (len(full_seqs[i]), i))
    seqs_sorted = [full_seqs[i] for i in order]
    plens_sorted = [plens[i] for i in order]

    def _sel_gsm_sorted(st: int, b_seqs: list[list[int]]) -> tuple[list[int], list[int]]:
        sb, sp = [], []
        for j, s in enumerate(b_seqs):
            pl = plens_sorted[st + j]
            lo, hi_p = max(1, pl - 1), len(s) - 2
            if hi_p >= lo:
                k_take = min(GSM_KFAC_POS_PER, hi_p - lo + 1)
                pts = sorted(set(np.linspace(lo, hi_p, k_take, dtype=int).tolist()))
                for pt in pts:
                    sb.append(j)
                    sp.append(int(pt))
        return sb, sp

    gen_kf = torch.Generator(device=dev).manual_seed(SEED_M7_GSM_MC)
    A_f64, G_f64, pos_cnt, draw_cnt = m7p.accumulate_mistral_kfac_part(
        lm, W_lm, seqs_sorted, _sel_gsm_sorted,
        m7p.M7_WOV7_HEADS, m7p.M7_WOV7_LAYERS, m7p.START_LAYER_M7,
        GSM_KFAC_MC_SAMPLES, gen_kf, dev, batch_size=2,
    )
    assert pos_cnt >= N_GSM_TRAIN * 10 and draw_cnt == pos_cnt * GSM_KFAC_MC_SAMPLES, (pos_cnt, draw_cnt)

    a_traces: dict[str, float] = {}
    g_traces: dict[str, float] = {}
    g_min_eigs: dict[str, float] = {}
    for li in m7p.M7_WOV7_LAYERS:
        assert torch.isfinite(A_f64[li]).all(), f"Non-finite A_gsm at L{li}"
        tr_a = float(torch.trace(A_f64[li]).item())
        assert tr_a > 0.0, f"Non-positive trace A_gsm at L{li}: {tr_a}"
        a_traces[f"L{li}"] = round(tr_a, 4)
    for (li, hi) in m7p.M7_WOV7_HEADS:
        hn = f"L{li}H{hi}"
        assert torch.isfinite(G_f64[(li, hi)]).all(), f"Non-finite G_gsm at {hn}"
        eigs = torch.linalg.eigvalsh(G_f64[(li, hi)])
        me = float(eigs[0].item())
        tr_g = float(torch.trace(G_f64[(li, hi)]).item())
        assert me >= -1e-10 and tr_g > 0.0, f"Invalid G_gsm on {hn}: min_eig={me}, trace={tr_g}"
        g_traces[hn] = float(f"{tr_g:.6e}")
        g_min_eigs[hn] = float(f"{me:.3e}")

    A_gsm_f32 = {li: A_f64[li].to(torch.float32).cpu() for li in m7p.M7_WOV7_LAYERS}
    G_gsm_f32 = {lh: G_f64[lh].to(torch.float32).cpu() for lh in m7p.M7_WOV7_HEADS}
    meta = {
        "loaded_from_cache": False,
        "pos_cnt": pos_cnt,
        "draw_cnt": draw_cnt,
        "mc_samples": GSM_KFAC_MC_SAMPLES,
        "max_new_tokens": GSM_TRAIN_MAX_NEW,
        "pos_per_prompt": GSM_KFAC_POS_PER,
        "seed_gsm_train": SEED_M7_GSM_TRAIN,
        "seed_gsm_mc": SEED_M7_GSM_MC,
        "prompt_ids_sha256": gsm_meta["prompt_ids_sha256"],
        "replies_sha256": g_tr["replies_sha256"],
        "replies_total_tokens": g_tr["total_tokens"],
        "replies_n_eos": g_tr["n_eos"],
        "replies_n_hit_cap": g_tr["n_hit_cap"],
        "replies_len_stats": g_tr["len_stats"],
        "A_trace_by_layer": a_traces,
        "G_trace_by_head": g_traces,
        "G_min_eig_by_head": g_min_eigs,
        "build_elapsed_sec": round(time.time() - t_kf0, 2),
    }
    old_s2.atomic_torch_save(
        cache_path,
        {
            "prompt_ids_sha256": gsm_meta["prompt_ids_sha256"],
            "sample_indices_sha256": gsm_meta["sample_indices_sha256"],
            "train_sha256": gsm_meta["train_sha256"],
            "replies_sha256": g_tr["replies_sha256"],
            "pos_cnt": pos_cnt,
            "draw_cnt": draw_cnt,
            "mc_samples": GSM_KFAC_MC_SAMPLES,
            "max_new_tokens": GSM_TRAIN_MAX_NEW,
            "pos_per_prompt": GSM_KFAC_POS_PER,
            "seed_gsm_mc": SEED_M7_GSM_MC,
            "model_revision": m7g1.EXPECTED_REV_MISTRAL,
            "heads": [[l, h] for (l, h) in m7p.M7_WOV7_HEADS],
            "layers": list(m7p.M7_WOV7_LAYERS),
            "A_gsm": A_gsm_f32,
            "G_gsm": G_gsm_f32,
            "meta": meta,
        },
    )
    sha = old_s2.sha256_file(cache_path)
    del A_f64, G_f64, g_tr, full_seqs, seqs_sorted
    return A_gsm_f32, G_gsm_f32, meta, sha


# ---------------------------------------------------------------------------
# Pre-Train Nullspace Intrusion Audit on F_gsm (and F_ret)
# ---------------------------------------------------------------------------
def run_gsm_nullspace_intrusion_audit(
    A_mix_cpu_f32: dict[int, Any],
    G_mix_cpu_f32: dict[tuple[int, int], Any],
    A_parts_cpu_f32: dict[str, dict[int, Any]],
    G_parts_cpu_f32: dict[str, dict[tuple[int, int], Any]],
    A_ret_cpu_f32: dict[int, Any],
    G_ret_cpu_f32: dict[tuple[int, int], Any],
    A_gsm_cpu_f32: dict[int, Any],
    G_gsm_cpu_f32: dict[tuple[int, int], Any],
    mu_kfac: float,
    mu_ret: float,
    mu_gsm: float,
    saved_deltas: dict[str, dict[tuple[int, int], Any]],
) -> dict[str, Any]:
    import torch

    g_pr = torch.Generator(device="cpu").manual_seed(SEED_M7_CMR_PROBE)
    raw_probe = {
        lh: torch.randn((m7g1.MISTRAL_HEAD_DIM, m7g1.MISTRAL_HIDDEN_SIZE), generator=g_pr, dtype=torch.float32)
        for lh in m7p.M7_WOV7_HEADS
    }
    nrm = math.sqrt(sum(float(v.pow(2).sum().item()) for v in raw_probe.values()))
    unit_probe = {lh: v / nrm for lh, v in raw_probe.items()}

    def _score_one(dq_map: dict[tuple[int, int], Any]) -> tuple[dict[str, Any], float, float]:
        bd = m7p.eval_kfac_breakdown(
            dq_map, A_mix_cpu_f32, G_mix_cpu_f32, A_parts_cpu_f32, G_parts_cpu_f32, m7p.M7_WOV7_HEADS
        )
        fp_mix = float(bd["fpen_mixed_total"])
        fp_xs = float(bd["fpen_by_part_raw"]["xstruct"])
        fp_ch = float(bd["fpen_by_part_raw"]["chat"])
        fp_ret, _ = m7rg.eval_ret_kfac_cpu(dq_map, A_ret_cpu_f32, G_ret_cpu_f32, m7p.M7_WOV7_HEADS)
        fp_gsm, fp_gsm_by_h = m7rg.eval_ret_kfac_cpu(dq_map, A_gsm_cpu_f32, G_gsm_cpu_f32, m7p.M7_WOV7_HEADS)
        r_gsm_xs = fp_gsm / max(fp_xs, 1e-30)
        r_gsm_ch = fp_gsm / max(fp_ch, 1e-30)
        r_ret_xs = fp_ret / max(fp_xs, 1e-30)
        rec = {
            "delta_l2": round(float(bd["delta_l2"]), 5),
            "fp_mix": float(f"{fp_mix:.6e}"),
            "fp_xstruct": float(f"{fp_xs:.6e}"),
            "fp_chat": float(f"{fp_ch:.6e}"),
            "fp_ret": fp_ret,
            "fp_gsm": fp_gsm,
            "fp_gsm_by_head": fp_gsm_by_h,
            "ratio_gsm_over_xstruct": float(f"{r_gsm_xs:.6e}"),
            "ratio_gsm_over_chat": float(f"{r_gsm_ch:.6e}"),
            "ratio_ret_over_xstruct": float(f"{r_ret_xs:.6e}"),
            "weighted_mu_gsm_over_mu_mix": float(f"{(mu_gsm * fp_gsm) / max(mu_kfac * fp_mix, 1e-30):.6e}"),
            "weighted_mu_ret_over_mu_mix": float(f"{(mu_ret * fp_ret) / max(mu_kfac * fp_mix, 1e-30):.6e}"),
        }
        return rec, r_gsm_xs, r_gsm_ch

    probe_s, pr_xs, pr_ch = _score_one(unit_probe)
    out: dict[str, Any] = {"unit_norm_random_probe": probe_s}
    for name, dq in saved_deltas.items():
        sc, sc_xs, sc_ch = _score_one(dq)
        sc["intrusion_mult_gsm_vs_xstruct"] = round(sc_xs / max(pr_xs, 1e-30), 2)
        sc["intrusion_mult_gsm_vs_chat"] = round(sc_ch / max(pr_ch, 1e-30), 2)
        out[name] = sc
    return out


# ---------------------------------------------------------------------------
# Checkpoint Resume Guard & Additive 3-Term K-FAC Trainer
# ---------------------------------------------------------------------------
def try_resume_cmr_ckpts(
    ckpt_500_path: Path,
    ckpt_1000_path: Path,
    heads: tuple[tuple[int, int], ...],
    seed: int,
    rng_seed: int,
    arm_tag: str,
    lr_peak: float,
    mu_kfac: float,
    mu_ret: float,
    mu_gsm: float,
    base_kfac_sha: str,
    ret_kfac_sha: str,
    gsm_kfac_sha: str,
) -> tuple[dict[tuple[int, int], Any], dict[tuple[int, int], Any], dict[str, Any]] | None:
    import torch

    if not (ckpt_500_path.is_file() and ckpt_1000_path.is_file()):
        return None
    p5 = torch.load(ckpt_500_path, map_location="cpu", weights_only=False)
    p10 = torch.load(ckpt_1000_path, map_location="cpu", weights_only=False)
    for pl, exp_step in ((p5, EARLY_STEP), (p10, DEFAULT_STEPS)):
        assert pl.get("arm") == arm_tag
        assert int(pl.get("seed", -1)) == seed
        assert int(pl.get("rng_seed", -1)) == rng_seed
        assert int(pl.get("step", -1)) == exp_step
        assert abs(float(pl.get("lr_peak", -1.0)) - lr_peak) < 1e-12
        assert abs(float(pl.get("mu_kfac", -1.0)) - mu_kfac) < 1e-9
        assert abs(float(pl.get("mu_ret", -1.0)) - mu_ret) < 1e-9
        assert abs(float(pl.get("mu_gsm", -1.0)) - mu_gsm) < 1e-9
        assert pl.get("base_kfac_sha256") == base_kfac_sha
        assert pl.get("retguard_kfac_sha256") == ret_kfac_sha
        assert pl.get("gsm_kfac_sha256") == gsm_kfac_sha
        assert tuple((int(x[0]), int(x[1])) for x in pl["heads"]) == heads
    dq5 = {(li, hi): p5["dq"][f"{li}:{hi}"].float().cpu() for (li, hi) in heads}
    dq10 = {(li, hi): p10["dq"][f"{li}:{hi}"].float().cpu() for (li, hi) in heads}
    for dq_m in (dq5, dq10):
        for lh in heads:
            assert dq_m[lh].shape == (m7g1.MISTRAL_HEAD_DIM, m7g1.MISTRAL_HIDDEN_SIZE) and torch.isfinite(dq_m[lh]).all()
    info = {
        "arm": arm_tag, "seed": seed, "rng_seed": rng_seed,
        "n_trainable_params": m7p.EXPECTED_M7_WOV7_PARAMS,
        "lr_peak": lr_peak, "mu_kfac": mu_kfac, "mu_ret": mu_ret, "mu_gsm": mu_gsm,
        "resumed_from_verified_ckpts": True,
        "step500_ckpt_sha256": old_s2.sha256_file(ckpt_500_path),
        "step1000_ckpt_sha256": old_s2.sha256_file(ckpt_1000_path),
        "history": p10.get("history", []),
    }
    return dq5, dq10, info


def train_one_seed_codemathret(
    lm: Any,
    W_lm: Any,
    heads: tuple[tuple[int, int], ...],
    layers: tuple[int, ...],
    lr_peak: float,
    mu_kfac: float,
    mu_ret: float,
    mu_gsm: float,
    A_mix_cpu_f32: dict[int, Any],
    G_mix_cpu_f32: dict[tuple[int, int], Any],
    A_parts_cpu_f32: dict[str, dict[int, Any]],
    G_parts_cpu_f32: dict[str, dict[tuple[int, int], Any]],
    A_ret_cpu_f32: dict[int, Any],
    G_ret_cpu_f32: dict[tuple[int, int], Any],
    A_gsm_cpu_f32: dict[int, Any],
    G_gsm_cpu_f32: dict[tuple[int, int], Any],
    base_kfac_sha: str,
    ret_kfac_sha: str,
    gsm_kfac_sha: str,
    tr_ids: list[list[int]],
    tr_ans: list[int],
    seed: int,
    rng_seed: int,
    ckpt_500_path: Path,
    ckpt_1000_path: Path,
    arm_tag: str,
    dev: Any,
) -> tuple[dict[tuple[int, int], Any], dict[tuple[int, int], Any], dict[str, Any]]:
    import torch
    import torch.nn.functional as F

    A_mix_gpu = {li: A_mix_cpu_f32[li].to(dev) for li in layers}
    G_mix_gpu = {lh: G_mix_cpu_f32[lh].to(dev) for lh in heads}
    A_ret_gpu = {li: A_ret_cpu_f32[li].to(dev) for li in layers}
    G_ret_gpu = {lh: G_ret_cpu_f32[lh].to(dev) for lh in heads}
    A_gsm_gpu = {li: A_gsm_cpu_f32[li].to(dev) for li in layers}
    G_gsm_gpu = {lh: G_gsm_cpu_f32[lh].to(dev) for lh in heads}

    n_tr = len(tr_ids)
    torch.manual_seed(rng_seed)
    rng = np.random.default_rng(rng_seed)
    lk_perm = rng.permutation(n_tr)
    lk_ptr = 0

    train_hist: list[dict[str, Any]] = []
    dq_500: dict[tuple[int, int], Any] = {}
    dq_1000: dict[tuple[int, int], Any] = {}
    t_tr0 = time.time()
    torch.cuda.reset_peak_memory_stats(dev)

    with m7p.sparse_mistral_qrow_patch(lm, heads, dev) as sp:
        n_params = sum(int(p.numel()) for p in sp["params"])
        assert n_params == m7p.EXPECTED_M7_WOV7_PARAMS, (n_params, m7p.EXPECTED_M7_WOV7_PARAMS)

        # 1. Exact 0.0 zero-delta gate
        h_p0, cos0, sin0, ok0, lp0 = m7p._mistral_prefix_to_layer(lm, tr_ids[:2], m7p.START_LAYER_M7, dev)
        with torch.inference_mode():
            sp["enabled"] = False
            o0 = m7p._mistral_forward_from_layer(lm, h_p0, cos0, sin0, ok0, m7p.START_LAYER_M7, use_checkpoint=False)
            sp["enabled"] = True
            o1 = m7p._mistral_forward_from_layer(lm, h_p0, cos0, sin0, ok0, m7p.START_LAYER_M7, use_checkpoint=False)
            assert float((o1 - o0).abs().max().item()) == 0.0

        # 2. Gradient-checkpointing parity on ALL 7 heads
        ans0 = torch.tensor(tr_ans[:2], dtype=torch.long, device=dev)
        o_nc = m7p._mistral_forward_from_layer(lm, h_p0, cos0, sin0, ok0, m7p.START_LAYER_M7, use_checkpoint=False)
        l_nc = F.cross_entropy(F.linear(o_nc[torch.arange(2, device=dev), lp0, :].to(W_lm.dtype), W_lm).float(), ans0)
        g_nc = torch.autograd.grad(l_nc, sp["params"])
        o_ck = m7p._mistral_forward_from_layer(lm, h_p0, cos0, sin0, ok0, m7p.START_LAYER_M7, use_checkpoint=True)
        l_ck = F.cross_entropy(F.linear(o_ck[torch.arange(2, device=dev), lp0, :].to(W_lm.dtype), W_lm).float(), ans0)
        g_ck = torch.autograd.grad(l_ck, sp["params"])
        max_gdiff = max(float((a - b).abs().max().item()) for a, b in zip(g_nc, g_ck))
        assert all(float(g.abs().max().item()) > 0.0 for g in g_ck) and max_gdiff <= 1e-4, max_gdiff
        del h_p0, cos0, sin0, ok0, lp0, o0, o1, ans0, o_nc, l_nc, g_nc, o_ck, l_ck, g_ck

        opt = torch.optim.AdamW(sp["params"], lr=lr_peak, weight_decay=m7p.PILOT_WEIGHT_DECAY)
        for step in range(1, DEFAULT_STEPS + 1):
            cur_lr = m7lr15.cosine_lr_custom(step, DEFAULT_STEPS, lr_peak, WARMUP_STEPS, COSINE_MIN_MULT)
            for pg in opt.param_groups:
                pg["lr"] = cur_lr
            opt.zero_grad(set_to_none=True)
            s_ce = 0.0
            for _ga in range(m7p.PILOT_GRAD_ACCUM):
                if lk_ptr + m7p.PILOT_LOOKUP_MB > n_tr:
                    lk_perm = rng.permutation(n_tr)
                    lk_ptr = 0
                b_ix = lk_perm[lk_ptr : lk_ptr + m7p.PILOT_LOOKUP_MB]
                lk_ptr += m7p.PILOT_LOOKUP_MB
                b_seqs = [tr_ids[int(j)] for j in b_ix]
                b_ans = torch.tensor([tr_ans[int(j)] for j in b_ix], dtype=torch.long, device=dev)
                h_pre, cos_b, sin_b, ok_b, lp_b = m7p._mistral_prefix_to_layer(lm, b_seqs, m7p.START_LAYER_M7, dev)
                h_fin = m7p._mistral_forward_from_layer(lm, h_pre, cos_b, sin_b, ok_b, m7p.START_LAYER_M7, use_checkpoint=True)
                lgt = F.linear(h_fin[torch.arange(len(b_seqs), device=dev), lp_b, :].to(W_lm.dtype), W_lm).float()
                loss_ce = F.cross_entropy(lgt, b_ans) / float(m7p.PILOT_GRAD_ACCUM)
                loss_ce.backward()
                s_ce += float(loss_ce.item())
                del h_pre, cos_b, sin_b, ok_b, lp_b, h_fin, lgt, loss_ce

            # Additive 3-term true-Fisher K-FAC penalty: mu_kfac * F_mix + mu_ret * F_ret + mu_gsm * F_gsm
            dq_gpu = sp["dq"]
            fp_mix_t = torch.zeros((), dtype=torch.float32, device=dev)
            fp_ret_t = torch.zeros((), dtype=torch.float32, device=dev)
            fp_gsm_t = torch.zeros((), dtype=torch.float32, device=dev)
            for (li, hi) in heads:
                dt = dq_gpu[(li, hi)]
                fp_mix_t = fp_mix_t + m7p.kfac_quad_penalty(dt, G_mix_gpu[(li, hi)], A_mix_gpu[li])
                fp_ret_t = fp_ret_t + m7p.kfac_quad_penalty(dt, G_ret_gpu[(li, hi)], A_ret_gpu[li])
                fp_gsm_t = fp_gsm_t + m7p.kfac_quad_penalty(dt, G_gsm_gpu[(li, hi)], A_gsm_gpu[li])
            fpen_mix_pre = float(fp_mix_t.item())
            fpen_ret_pre = float(fp_ret_t.item())
            fpen_gsm_pre = float(fp_gsm_t.item())
            loss_pen = (
                (float(mu_kfac) * fp_mix_t)
                + (float(mu_ret) * fp_ret_t)
                + (float(mu_gsm) * fp_gsm_t)
            )
            loss_pen.backward()
            del fp_mix_t, fp_ret_t, fp_gsm_t, loss_pen

            gnorm = float(torch.nn.utils.clip_grad_norm_(sp["params"], m7p.PILOT_GRAD_CLIP).item())
            assert (
                math.isfinite(s_ce)
                and math.isfinite(fpen_mix_pre)
                and math.isfinite(fpen_ret_pre)
                and math.isfinite(fpen_gsm_pre)
                and math.isfinite(gnorm)
            )
            opt.step()

            if step in (1, 50, 100, 250, 500, 700, 1000):
                with torch.no_grad():
                    dq_snap = {lh: sp["dq"][lh].detach().cpu().float() for lh in heads}
                bd = m7p.eval_kfac_breakdown(dq_snap, A_mix_cpu_f32, G_mix_cpu_f32, A_parts_cpu_f32, G_parts_cpu_f32, heads)
                fp_ret_post, _ = m7rg.eval_ret_kfac_cpu(dq_snap, A_ret_cpu_f32, G_ret_cpu_f32, heads)
                fp_gsm_post, _ = m7rg.eval_ret_kfac_cpu(dq_snap, A_gsm_cpu_f32, G_gsm_cpu_f32, heads)
                row = {
                    "step": step,
                    "lr": round(cur_lr, 8),
                    "loss_ce": round(s_ce, 5),
                    "mu_mix_fpen_pre": round(float(mu_kfac) * fpen_mix_pre, 5),
                    "mu_ret_fpen_pre": round(float(mu_ret) * fpen_ret_pre, 5),
                    "mu_gsm_fpen_pre": round(float(mu_gsm) * fpen_gsm_pre, 5),
                    "fp_mix": float(f"{float(bd['fpen_mixed_total']):.6e}"),
                    "fp_ret_raw": fp_ret_post,
                    "fp_gsm_raw": fp_gsm_post,
                    "fp_xstruct_raw": float(f"{float(bd['fpen_by_part_raw']['xstruct']):.6e}"),
                    "fp_chat_raw": float(f"{float(bd['fpen_by_part_raw']['chat']):.6e}"),
                    "fp_wt2_raw": float(f"{float(bd['fpen_by_part_raw']['wt2']):.6e}"),
                    "dq_l2": round(float(bd["delta_l2"]), 5),
                    "gnorm_raw": round(gnorm, 4),
                }
                train_hist.append(row)
                print(
                    f"    [{arm_tag} s{seed} step {step:4d}] ce={s_ce:.4f} mu_mix={row['mu_mix_fpen_pre']:.3f} "
                    f"mu_ret={row['mu_ret_fpen_pre']:.3f} mu_gsm={row['mu_gsm_fpen_pre']:.3f} "
                    f"fp_gsm={fp_gsm_post:.2e} ||dQ||={bd['delta_l2']:.3f} gnorm={gnorm:.1f}",
                    flush=True,
                )

            if step == EARLY_STEP:
                with torch.no_grad():
                    dq_500 = {lh: sp["dq"][lh].detach().cpu().float().clone() for lh in heads}
                old_s2.atomic_torch_save(
                    ckpt_500_path,
                    {
                        "arm": arm_tag, "seed": seed, "rng_seed": rng_seed, "step": EARLY_STEP,
                        "lr_peak": lr_peak, "mu_kfac": mu_kfac, "mu_ret": mu_ret, "mu_gsm": mu_gsm,
                        "base_kfac_sha256": base_kfac_sha, "retguard_kfac_sha256": ret_kfac_sha,
                        "gsm_kfac_sha256": gsm_kfac_sha,
                        "heads": [[l, h] for (l, h) in heads],
                        "dq": {f"{l}:{h}": v for (l, h), v in dq_500.items()},
                    },
                )
            elif step == DEFAULT_STEPS:
                with torch.no_grad():
                    dq_1000 = {lh: sp["dq"][lh].detach().cpu().float().clone() for lh in heads}
                old_s2.atomic_torch_save(
                    ckpt_1000_path,
                    {
                        "arm": arm_tag, "seed": seed, "rng_seed": rng_seed, "step": DEFAULT_STEPS,
                        "lr_peak": lr_peak, "mu_kfac": mu_kfac, "mu_ret": mu_ret, "mu_gsm": mu_gsm,
                        "base_kfac_sha256": base_kfac_sha, "retguard_kfac_sha256": ret_kfac_sha,
                        "gsm_kfac_sha256": gsm_kfac_sha,
                        "heads": [[l, h] for (l, h) in heads],
                        "dq": {f"{l}:{h}": v for (l, h), v in dq_1000.items()},
                        "history": train_hist,
                    },
                )
        del opt

    del A_mix_gpu, G_mix_gpu, A_ret_gpu, G_ret_gpu, A_gsm_gpu, G_gsm_gpu, sp
    gc.collect()
    torch.cuda.empty_cache()
    peak_gb = round(float(torch.cuda.max_memory_allocated(dev)) / (1024.0 ** 3), 2)
    info = {
        "arm": arm_tag, "seed": seed, "rng_seed": rng_seed,
        "n_trainable_params": m7p.EXPECTED_M7_WOV7_PARAMS,
        "lr_peak": lr_peak, "mu_kfac": mu_kfac, "mu_ret": mu_ret, "mu_gsm": mu_gsm,
        "resumed_from_verified_ckpts": False,
        "grad_ckpt_max_diff": float(f"{max_gdiff:.3e}"),
        "train_elapsed_sec": round(time.time() - t_tr0, 2),
        "train_peak_vram_gb": peak_gb,
        "step500_ckpt_sha256": old_s2.sha256_file(ckpt_500_path),
        "step1000_ckpt_sha256": old_s2.sha256_file(ckpt_1000_path),
        "history": train_hist,
    }
    return dq_500, dq_1000, info


# ---------------------------------------------------------------------------
# CPU Self-Test (--mode self_test)
# ---------------------------------------------------------------------------
def run_self_test(mu_ret: float, mu_gsm: float, lr_peak: float, seed: int, report_path: Path) -> None:
    import subprocess
    import torch
    from transformers import AutoTokenizer

    assert seed in opt_a.TRAIN_RNG_BY_SEED
    assert math.isfinite(mu_ret) and mu_ret >= 0.0 and math.isfinite(mu_gsm) and mu_gsm >= 0.0
    assert math.isfinite(lr_peak) and lr_peak > 0.0
    assert "paper" not in report_path.resolve().parts, "HARD_BLOCK: zero paper/ writes allowed!"
    assert Path(m7t.BWRAP_BIN).is_file() and os.access(m7t.BWRAP_BIN, os.X_OK), f"Missing {m7t.BWRAP_BIN}"
    if platform.system() == "Linux":
        pwr_cap = w3s_mod.assert_gpu_power_cap_le_300w(300.01)
        assert pwr_cap <= 300.01
        bw = subprocess.run(
            [m7t.BWRAP_BIN, "--ro-bind", "/", "/", "--unshare-net", "--", "python3", "-c", "print(42)"],
            capture_output=True, text=True, timeout=10, check=False,
        )
        assert bw.returncode == 0 and bw.stdout.strip() == "42", (bw.returncode, bw.stdout, bw.stderr)

    kfac_path = m7p.default_ckpt_dir() / "kfac_m7_wov7_bigchat_1024.pt"
    ret_kfac_path = m7rg.retguard_kfac_cache_path()
    p_unguarded = m7p.default_ckpt_dir() / "m7_wov7_s101_lr15_step1000.pt"
    p_mr50 = m7rg.run_ckpt_dir(0, 50.0, 1.5e-4, 101) / "m7_wov7_retguard_s101_step1000.pt"
    assert kfac_path.is_file() and old_s2.sha256_file(kfac_path).startswith(EXPECTED_KFAC_SHA_PREFIX)
    assert ret_kfac_path.is_file(), f"Missing cached F_ret: {ret_kfac_path}"
    assert p_unguarded.is_file(), f"Missing unguarded s101 ckpt: {p_unguarded}"
    assert p_mr50.is_file(), f"Missing Iter 10 mu_ret=50 ckpt: {p_mr50}"
    assert m7p.default_report_path().is_file() and m7lr15.default_report_path().is_file()
    ref_3e4 = json.loads(m7p.default_report_path().read_text(encoding="utf-8"))
    ref_lr15 = json.loads(m7lr15.default_report_path().read_text(encoding="utf-8"))
    assert "replies_tok_ids_sha256" in ref_3e4["datasets_and_kfac"]["kd_fresh_gen_stats"]
    assert "kl_full_32" in ref_lr15["fp32_stream_kl_evals"]["M7_WOV7_lr15_step1000"]["chat50_fp32"]

    snap = m7g1.mistral_snapshot_dir()
    mtok = AutoTokenizer.from_pretrained(str(snap), local_files_only=True)
    tok_info = m7g1.verify_mistral_tokenizer_hygiene(mtok)

    he_rows, gsm_rows, gsm_golds, _bmeta = item_t.load_benchmarks()
    assert len(he_rows) == 164 and len(gsm_rows) == 200 and len(gsm_golds) == 200
    cpu = m7p.build_all_option_c_cpu_inputs(mtok, tok_info)
    ret_pool = m7rg.build_retguard_160_pool(mtok, tok_info)
    ov_ret = m7rg.verify_zero_overlap_with_eval_and_xstruct(ret_pool, cpu)
    assert ov_ret["eval_seq_overlap"] == 0

    gsm_tr_ids, gsm_meta = load_gsm8k_train_256_and_verify_disjoint(mtok, he_rows, cpu, ret_pool)
    assert len(gsm_tr_ids) == N_GSM_TRAIN and gsm_meta["overlap_sample_vs_all_token_pools"] == 0
    assert gsm_meta["overlap_sample_vs_full_gsm8k_test_12gram"] == 0

    # Unit-test analytic 3-term additive K-FAC autograd parity: grad(0.5 * sum_k mu_k <dW, G_k dW A_k>) == sum_k mu_k G_k dW A_k
    rng = torch.Generator().manual_seed(77)
    hd, hs = m7g1.MISTRAL_HEAD_DIM, m7g1.MISTRAL_HIDDEN_SIZE
    dq = torch.randn(hd, hs, generator=rng, dtype=torch.float32, requires_grad=True)
    mats = []
    for _ in range(3):
        M = torch.randn(hd, 8, generator=rng, dtype=torch.float32)
        N = torch.randn(hs, 8, generator=rng, dtype=torch.float32)
        mats.append((M @ M.T, N @ N.T))
    loss3 = (
        DEFAULT_MU_KFAC * m7p.kfac_quad_penalty(dq, mats[0][0], mats[0][1])
        + max(1.0, mu_ret) * m7p.kfac_quad_penalty(dq, mats[1][0], mats[1][1])
        + max(1.0, mu_gsm) * m7p.kfac_quad_penalty(dq, mats[2][0], mats[2][1])
    )
    g_auto = torch.autograd.grad(loss3, dq)[0]
    with torch.no_grad():
        g_ana = (
            DEFAULT_MU_KFAC * (mats[0][0] @ dq @ mats[0][1])
            + max(1.0, mu_ret) * (mats[1][0] @ dq @ mats[1][1])
            + max(1.0, mu_gsm) * (mats[2][0] @ dq @ mats[2][1])
        )
        rel_err = float((g_auto - g_ana).abs().max().item() / max(float(g_ana.abs().max().item()), 1e-12))
    assert rel_err < 1e-5, f"3-term K-FAC autograd mismatch: {rel_err}"

    arm_tag = f"M7_WOV7_{format_mu_tag('mr', mu_ret)}_{format_mu_tag('mg', mu_gsm)}"
    synth_dq = {lh: torch.zeros((hd, hs), dtype=torch.float32) for lh in m7p.M7_WOV7_HEADS}
    with tempfile.TemporaryDirectory() as td:
        p5, p10 = Path(td) / "s500.pt", Path(td) / "s1000.pt"
        for tp, stp in ((p5, EARLY_STEP), (p10, DEFAULT_STEPS)):
            torch.save(
                {
                    "arm": arm_tag, "seed": seed, "rng_seed": opt_a.TRAIN_RNG_BY_SEED[seed], "step": stp,
                    "lr_peak": lr_peak, "mu_kfac": DEFAULT_MU_KFAC, "mu_ret": mu_ret, "mu_gsm": mu_gsm,
                    "base_kfac_sha256": "bsha", "retguard_kfac_sha256": "rsha", "gsm_kfac_sha256": "gsha",
                    "heads": [[l, h] for (l, h) in m7p.M7_WOV7_HEADS],
                    "dq": {f"{l}:{h}": synth_dq[(l, h)] for (l, h) in m7p.M7_WOV7_HEADS},
                    "history": [],
                },
                tp,
            )
        assert try_resume_cmr_ckpts(
            p5, p10, m7p.M7_WOV7_HEADS, seed, opt_a.TRAIN_RNG_BY_SEED[seed], arm_tag,
            lr_peak, DEFAULT_MU_KFAC, mu_ret, mu_gsm, "bsha", "rsha", "gsha"
        ) is not None
        for bad_args in (
            (mu_gsm + 1.0, "bsha", "rsha", "gsha"),
            (mu_gsm, "bad_b", "rsha", "gsha"),
            (mu_gsm, "bsha", "bad_r", "gsha"),
            (mu_gsm, "bsha", "rsha", "bad_g"),
        ):
            caught = False
            try:
                try_resume_cmr_ckpts(
                    p5, p10, m7p.M7_WOV7_HEADS, seed, opt_a.TRAIN_RNG_BY_SEED[seed], arm_tag,
                    lr_peak, DEFAULT_MU_KFAC, mu_ret, bad_args[0], bad_args[1], bad_args[2], bad_args[3]
                )
            except AssertionError:
                caught = True
            assert caught, f"Resume guard missed mismatch: {bad_args}"

    kv14_mod._assert_no_privacy_leak(Path(__file__).read_text(encoding="utf-8"), "cmr_self_script")
    kv14_mod._assert_no_privacy_leak(json.dumps({"gsm_meta": gsm_meta, "ov_ret": ov_ret}), "cmr_self_test")
    print(
        f"SELF_TEST_OK: Item M7-KFAC-CodeMathRet ({arm_tag}, s{seed}, lr={lr_peak:.1e}) | "
        f"256 GSM8K-train disjoint (0 norm/HE/test-12g/pool overlap), 160 RETGUARD disjoint, "
        f"bwrap OK, 3-term K-FAC autograd ({rel_err:.2e}) + resume guard verified | privacy clean.",
        flush=True,
    )


# ---------------------------------------------------------------------------
# Main Run (--mode run)
# ---------------------------------------------------------------------------
def run_all(
    mu_ret: float,
    mu_gsm: float,
    lr_peak: float,
    seed: int,
    skip_edited_real_eval: bool,
    report_path: Path,
) -> None:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    t0 = time.time()
    assert seed in opt_a.TRAIN_RNG_BY_SEED
    assert math.isfinite(mu_ret) and mu_ret >= 0.0 and math.isfinite(mu_gsm) and mu_gsm >= 0.0
    assert math.isfinite(lr_peak) and lr_peak > 0.0
    assert platform.system() == "Linux" and torch.cuda.is_available()
    assert "paper" not in report_path.resolve().parts, "HARD_BLOCK: zero paper/ writes allowed!"
    if not skip_edited_real_eval:
        assert Path(m7t.BWRAP_BIN).is_file() and os.access(m7t.BWRAP_BIN, os.X_OK), f"Missing {m7t.BWRAP_BIN}"

    pwr_cap = w3s_mod.assert_gpu_power_cap_le_300w(300.01)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    assert not torch.backends.cuda.matmul.allow_tf32 and not torch.backends.cudnn.allow_tf32

    # Load frozen base K-FAC (b6492f6d9e99) & saved comparison deltas (exact filenames verified!)
    kfac_path = m7p.default_ckpt_dir() / "kfac_m7_wov7_bigchat_1024.pt"
    kfac_sha = old_s2.sha256_file(kfac_path)
    assert kfac_sha.startswith(EXPECTED_KFAC_SHA_PREFIX)
    kf_payload = torch.load(kfac_path, map_location="cpu", weights_only=False)
    A_mix_cpu_f32 = {int(k): v.float().cpu() for k, v in kf_payload["A_mix"].items()}
    G_mix_cpu_f32 = {(int(k[0]), int(k[1])): v.float().cpu() for k, v in kf_payload["G_mix"].items()}
    A_parts_cpu_f32 = {pk: {int(k): v.float().cpu() for k, v in pv.items()} for pk, pv in kf_payload["A_parts"].items()}
    G_parts_cpu_f32 = {pk: {(int(k[0]), int(k[1])): v.float().cpu() for k, v in pv.items()} for pk, pv in kf_payload["G_parts"].items()}

    dq_unguarded_s101 = m7lr15.load_saved_dq_ckpt(
        m7p.default_ckpt_dir() / "m7_wov7_s101_lr15_step1000.pt", m7p.M7_WOV7_HEADS
    )
    dq_mr50_s101 = m7lr15.load_saved_dq_ckpt(
        m7rg.run_ckpt_dir(0, 50.0, 1.5e-4, 101) / "m7_wov7_retguard_s101_step1000.pt", m7p.M7_WOV7_HEADS
    )
    saved_deltas_audit: dict[str, dict[tuple[int, int], Any]] = {
        "unguarded_m7_wov7_s101_step1000": dq_unguarded_s101,
        "retguard_mr50_s101_step1000": dq_mr50_s101,
    }
    p_mr250 = m7rg.run_ckpt_dir(0, 250.0, 1.5e-4, 101) / "m7_wov7_retguard_s101_step1000.pt"
    if p_mr250.is_file():
        saved_deltas_audit["retguard_mr250_s101_step1000"] = m7lr15.load_saved_dq_ckpt(p_mr250, m7p.M7_WOV7_HEADS)

    ref_3e4 = json.loads(m7p.default_report_path().read_text(encoding="utf-8"))
    ref_lr15 = json.loads(m7lr15.default_report_path().read_text(encoding="utf-8"))

    snap = m7g1.mistral_snapshot_dir()
    mtok = AutoTokenizer.from_pretrained(str(snap), local_files_only=True)
    tok_info = m7g1.verify_mistral_tokenizer_hygiene(mtok)

    print("[M7-CodeMathRet] Building CPU datasets + RETGUARD_160 + GSM8K-train-256 + M7-T benchmarks...", flush=True)
    he_rows, gsm_rows, gsm_golds, bench_meta = item_t.load_benchmarks()
    assert len(he_rows) == 164 and len(gsm_rows) == 200 and len(gsm_golds) == 200
    he_prompt_ids = m7t.encode_mistral_chat_prompts(
        mtok, [item_t.TMPL_HUMANEVAL.format(prompt=str(r["prompt"])) for r in he_rows]
    )
    gsm_test_ids = m7t.encode_mistral_chat_prompts(
        mtok, [item_t.TMPL_GSM8K.format(question=str(r["question"])) for r in gsm_rows]
    )

    cpu = m7p.build_all_option_c_cpu_inputs(mtok, tok_info)
    ret_pool = m7rg.build_retguard_160_pool(mtok, tok_info)
    ov_ret = m7rg.verify_zero_overlap_with_eval_and_xstruct(ret_pool, cpu)
    gsm_tr_ids, gsm_tr_meta = load_gsm8k_train_256_and_verify_disjoint(mtok, he_rows, cpu, ret_pool)
    pri_eval_idxs = [i for c in m7p.EVAL_PRI_CELLS for i in cpu["slice_indices"][c]]
    raw_eval_idxs = [i for c in m7p.EVAL_RAW_CELLS for i in cpu["slice_indices"][c]]

    print(f"[M7-CodeMathRet] Loading {m7g1.MODEL_ID_MISTRAL} (bf16, sdpa, pwr_cap={pwr_cap:.1f}W)...", flush=True)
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
    hd = m7g1.MISTRAL_HEAD_DIM
    orig_q_slices = {
        (li, hi): lm.layers[li].self_attn.q_proj.weight.detach()[hi * hd : (hi + 1) * hd, :].cpu().clone()
        for (li, hi) in m7p.M7_WOV7_HEADS
    }

    # Load cached F_ret & build/load cached F_gsm
    ret_eval_base = m7rg.eval_retguard_160(lm, W_lm, ret_pool, tok_info, dev)
    assert ret_eval_base["acc_pri_top1"] >= 0.90 and ret_eval_base["acc_raw_top1"] >= 0.90, ret_eval_base
    assert float(ret_eval_base["mean_p_29473_pri"]) < 0.01 and float(ret_eval_base["mean_p_29473_raw"]) < 0.01, ret_eval_base
    assert float(ret_eval_base["top1_29473_rate"]) == 0.0, ret_eval_base
    A_ret_cpu_f32, G_ret_cpu_f32, ret_kfac_meta, ret_kfac_sha = m7rg.build_or_load_retguard_kfac(
        lm, W_lm, ret_pool, ret_eval_base, dev
    )
    A_gsm_cpu_f32, G_gsm_cpu_f32, gsm_kfac_meta, gsm_kfac_sha = build_or_load_gsm_train_kfac(
        model, lm, W_lm, gsm_tr_ids, gsm_tr_meta, dev
    )

    # Pre-train nullspace intrusion audit on F_gsm!
    nullspace_audit = run_gsm_nullspace_intrusion_audit(
        A_mix_cpu_f32, G_mix_cpu_f32, A_parts_cpu_f32, G_parts_cpu_f32,
        A_ret_cpu_f32, G_ret_cpu_f32, A_gsm_cpu_f32, G_gsm_cpu_f32,
        DEFAULT_MU_KFAC, mu_ret, mu_gsm, saved_deltas_audit,
    )
    print(f"[M7-CodeMathRet] Pre-train F_gsm audit: {json.dumps(nullspace_audit, allow_nan=False)}", flush=True)

    # Reference greedy replies for chat50, OASST2 KD fresh, HumanEval-164, & GSM8K-200 (untouched!)
    chat50_reps, chat50_rep_sha, _ = m7p.batch_greedy_generate_mistral(model, cpu["chat50_ids"], 48, 10, dev)
    assert chat50_rep_sha == m7p.EXPECTED_M7_CHAT50_SHA
    kd_reps, kd_rep_sha, _ = m7p.batch_greedy_generate_mistral(model, cpu["kd_fresh_ids"], 48, 20, dev)
    assert kd_rep_sha == ref_3e4["datasets_and_kfac"]["kd_fresh_gen_stats"]["replies_tok_ids_sha256"]
    chat50_full = [p + r for p, r in zip(cpu["chat50_ids"], chat50_reps)]
    chat50_plens = [len(p) for p in cpu["chat50_ids"]]
    kd_full = [p + r for p, r in zip(cpu["kd_fresh_ids"], kd_reps)]
    kd_plens = [len(p) for p in cpu["kd_fresh_ids"]]

    # 10-item CALIBRATION GATE on UNTOUCHED before full HumanEval-164 / GSM8K-200 generation
    calib_audit: dict[str, Any] = {}
    if not skip_edited_real_eval:
        for bnm, pids in (("humaneval", he_prompt_ids), ("gsm8k", gsm_test_ids)):
            c_gen = m7t.generate_mistral_greedy_sorted(
                model, pids[:m7t.CALIB_N], m7t.MAX_NEW_TOKENS, min(m7t.GEN_BATCH_SIZE, m7t.CALIB_N), dev
            )
            c_txts = [mtok.decode(r, skip_special_tokens=True) for r in c_gen["replies"]]
            if bnm == "humaneval":
                c_sc = item_t.score_humaneval_items(he_rows[:m7t.CALIB_N], [True] * m7t.CALIB_N, c_gen["hit_cap"], c_txts)
            else:
                c_sc = item_t.score_gsm8k_items(gsm_golds[:m7t.CALIB_N], [True] * m7t.CALIB_N, c_gen["hit_cap"], c_txts)
            del c_txts
            pf = int(c_sc["n_parse_fail"])
            calib_audit[bnm] = {"n": m7t.CALIB_N, "n_ok": int(c_sc["n_ok"]), "n_parse_fail": pf, "n_hit_cap": int(c_gen["n_hit_cap"])}
            assert pf <= m7t.CALIB_MAX_PARSE_FAIL, f"CALIBRATION GATE FAILED on {bnm}: parse_fail={pf} > {m7t.CALIB_MAX_PARSE_FAIL}"

    print("[M7-CodeMathRet] Generating untouched HumanEval-164 & GSM8K-200 reference traces...", flush=True)
    he_u_gen = m7t.generate_mistral_greedy_sorted(model, he_prompt_ids, m7t.MAX_NEW_TOKENS, m7t.GEN_BATCH_SIZE, dev)
    gsm_u_gen = m7t.generate_mistral_greedy_sorted(model, gsm_test_ids, m7t.MAX_NEW_TOKENS, m7t.GEN_BATCH_SIZE, dev)
    he_u_total_tok = int(he_u_gen["total_tokens"])
    gsm_u_total_tok = int(gsm_u_gen["total_tokens"])
    he_full_seqs = [p + r for p, r in zip(he_prompt_ids, he_u_gen["replies"])]
    he_plens = [len(p) for p in he_prompt_ids]
    gsm_full_seqs = [p + r for p, r in zip(gsm_test_ids, gsm_u_gen["replies"])]
    gsm_plens = [len(p) for p in gsm_test_ids]

    real_bench_untouched: dict[str, Any] = {}
    he_u_ok = gsm_u_ok = None
    if not skip_edited_real_eval:
        he_u_txts = [mtok.decode(r, skip_special_tokens=True) for r in he_u_gen["replies"]]
        he_u_sc = item_t.score_humaneval_items(he_rows, [True] * len(he_rows), he_u_gen["hit_cap"], he_u_txts)
        del he_u_txts
        gsm_u_txts = [mtok.decode(r, skip_special_tokens=True) for r in gsm_u_gen["replies"]]
        gsm_u_sc = item_t.score_gsm8k_items(gsm_golds, [True] * len(gsm_rows), gsm_u_gen["hit_cap"], gsm_u_txts)
        del gsm_u_txts
        he_u_ok = he_u_sc["ok"]
        gsm_u_ok = gsm_u_sc["ok"]
        real_bench_untouched = {
            "calibration_gate": calib_audit,
            "humaneval": {
                "n_ok": int(he_u_sc["n_ok"]), "acc": round(float(he_u_sc["n_ok"]) / len(he_rows), 6),
                "n_parse_fail": int(he_u_sc["n_parse_fail"]), "n_hit_cap": int(he_u_gen["n_hit_cap"]),
                "total_tokens": he_u_total_tok, "replies_sha256": he_u_gen["replies_sha256"],
            },
            "gsm8k": {
                "n_ok": int(gsm_u_sc["n_ok"]), "acc": round(float(gsm_u_sc["n_ok"]) / len(gsm_rows), 6),
                "n_parse_fail": int(gsm_u_sc["n_parse_fail"]), "n_hit_cap": int(gsm_u_gen["n_hit_cap"]),
                "total_tokens": gsm_u_total_tok, "replies_sha256": gsm_u_gen["replies_sha256"],
            },
        }
        print(
            f"[M7-CodeMathRet] Untouched M7-T: HE={real_bench_untouched['humaneval']['acc']:.4f} "
            f"({he_u_sc['n_ok']}/164, tok={he_u_total_tok}) | "
            f"GSM8K={real_bench_untouched['gsm8k']['acc']:.4f} ({gsm_u_sc['n_ok']}/200, tok={gsm_u_total_tok})",
            flush=True,
        )

    # Untouched 51-cell bf16 baseline (opt_a.eval_bf16_arm_with_hits matches m7rg.py & includes list_indexing:B!)
    ev_base, _, _ = opt_a.eval_bf16_arm_with_hits(
        model, lm, W_lm, cpu["records"], pri_eval_idxs, raw_eval_idxs,
        cpu["wt2_eval_raw"], cpu["wt2_eval_bos"], cpu["chat50_ids"], chat50_reps, tok_info, dev,
    )
    assert int(ev_base["bf16_greedy_chat50"]["n_identical_of_50"]) == 50, ev_base["bf16_greedy_chat50"]

    # Train (or resume verified) additive 3-term K-FAC
    arm_tag = f"M7_WOV7_{format_mu_tag('mr', mu_ret)}_{format_mu_tag('mg', mu_gsm)}"
    cdir = run_ckpt_dir(mu_ret, mu_gsm, lr_peak, seed)
    cdir.mkdir(parents=True, exist_ok=True)
    p500, p1000 = cdir / "step500.pt", cdir / "step1000.pt"
    rng_seed = opt_a.TRAIN_RNG_BY_SEED[seed]

    resumed = try_resume_cmr_ckpts(
        p500, p1000, m7p.M7_WOV7_HEADS, seed, rng_seed, arm_tag,
        lr_peak, DEFAULT_MU_KFAC, mu_ret, mu_gsm, kfac_sha, ret_kfac_sha, gsm_kfac_sha,
    )
    if resumed is not None:
        print(f"[M7-CodeMathRet] Resuming verified checkpoints from {cdir.name}...", flush=True)
        dq_500, dq_1000, tr_info = resumed
    else:
        assert not p500.exists() and not p1000.exists(), (
            f"Refusing to overwrite partial checkpoint state: p500={p500.exists()}, p1000={p1000.exists()}"
        )
        print(
            f"[M7-CodeMathRet] Training {arm_tag} s{seed} (lr={lr_peak:.1e}, mu={DEFAULT_MU_KFAC}, "
            f"mu_ret={mu_ret}, mu_gsm={mu_gsm})...",
            flush=True,
        )
        dq_500, dq_1000, tr_info = train_one_seed_codemathret(
            lm, W_lm, m7p.M7_WOV7_HEADS, m7p.M7_WOV7_LAYERS, lr_peak, DEFAULT_MU_KFAC, mu_ret, mu_gsm,
            A_mix_cpu_f32, G_mix_cpu_f32, A_parts_cpu_f32, G_parts_cpu_f32,
            A_ret_cpu_f32, G_ret_cpu_f32, A_gsm_cpu_f32, G_gsm_cpu_f32,
            kfac_sha, ret_kfac_sha, gsm_kfac_sha, cpu["tr_ids"], cpu["tr_ans"],
            seed, rng_seed, p500, p1000, arm_tag, dev,
        )

    # Full bf16 evals (STEP500 & STEP1000) + real-world HumanEval-164 & GSM8K-200 accuracy at STEP1000
    m7p.apply_or_restore_mistral_q_deltas(lm, orig_q_slices, dq_500)
    ev_500, _, _ = opt_a.eval_bf16_arm_with_hits(
        model, lm, W_lm, cpu["records"], pri_eval_idxs, raw_eval_idxs,
        cpu["wt2_eval_raw"], cpu["wt2_eval_bos"], cpu["chat50_ids"], chat50_reps, tok_info, dev,
    )
    ret_eval_500 = m7rg.eval_retguard_160(lm, W_lm, ret_pool, tok_info, dev)
    stayout_500 = m7bal.compute_stayout_bars(ev_base["cost_families_12_pri"], ev_500["cost_families_12_pri"])

    m7p.apply_or_restore_mistral_q_deltas(lm, orig_q_slices, dq_1000)
    ev_1000, _, _ = opt_a.eval_bf16_arm_with_hits(
        model, lm, W_lm, cpu["records"], pri_eval_idxs, raw_eval_idxs,
        cpu["wt2_eval_raw"], cpu["wt2_eval_bos"], cpu["chat50_ids"], chat50_reps, tok_info, dev,
    )
    ret_eval_1000 = m7rg.eval_retguard_160(lm, W_lm, ret_pool, tok_info, dev)
    stayout_1000 = m7bal.compute_stayout_bars(ev_base["cost_families_12_pri"], ev_1000["cost_families_12_pri"])

    real_bench_step1000: dict[str, Any] = {}
    if not skip_edited_real_eval:
        print("[M7-CodeMathRet] Scoring STEP1000 on real-world HumanEval-164 (bwrap) & GSM8K-200...", flush=True)
        he_e_gen = m7t.generate_mistral_greedy_sorted(model, he_prompt_ids, m7t.MAX_NEW_TOKENS, m7t.GEN_BATCH_SIZE, dev)
        he_e_txts = [mtok.decode(r, skip_special_tokens=True) for r in he_e_gen["replies"]]
        he_e_sc = item_t.score_humaneval_items(he_rows, [True] * len(he_rows), he_e_gen["hit_cap"], he_e_txts)
        del he_e_txts

        gsm_e_gen = m7t.generate_mistral_greedy_sorted(model, gsm_test_ids, m7t.MAX_NEW_TOKENS, m7t.GEN_BATCH_SIZE, dev)
        gsm_e_txts = [mtok.decode(r, skip_special_tokens=True) for r in gsm_e_gen["replies"]]
        gsm_e_sc = item_t.score_gsm8k_items(gsm_golds, [True] * len(gsm_rows), gsm_e_gen["hit_cap"], gsm_e_txts)
        del gsm_e_txts

        he_exact = sum(1 for a, b in zip(he_u_gen["replies"], he_e_gen["replies"]) if a == b)
        gsm_exact = sum(1 for a, b in zip(gsm_u_gen["replies"], gsm_e_gen["replies"]) if a == b)
        real_bench_step1000 = {
            "humaneval": {
                "n_ok": int(he_e_sc["n_ok"]), "acc": round(float(he_e_sc["n_ok"]) / len(he_rows), 6),
                "n_parse_fail": int(he_e_sc["n_parse_fail"]), "n_hit_cap": int(he_e_gen["n_hit_cap"]),
                "exact_trace_match_rate": round(he_exact / len(he_rows), 5),
                "replies_sha256": he_e_gen["replies_sha256"],
                "paired_vs_untouched": opt_a.paired_item_bootstrap_diff(
                    he_e_sc["ok"].astype(np.float64)[None, :], he_u_ok.astype(np.float64)[None, :], BOOT_SEED_CMR
                ),
            },
            "gsm8k": {
                "n_ok": int(gsm_e_sc["n_ok"]), "acc": round(float(gsm_e_sc["n_ok"]) / len(gsm_rows), 6),
                "n_parse_fail": int(gsm_e_sc["n_parse_fail"]), "n_hit_cap": int(gsm_e_gen["n_hit_cap"]),
                "exact_trace_match_rate": round(gsm_exact / len(gsm_rows), 5),
                "replies_sha256": gsm_e_gen["replies_sha256"],
                "paired_vs_untouched": opt_a.paired_item_bootstrap_diff(
                    gsm_e_sc["ok"].astype(np.float64)[None, :], gsm_u_ok.astype(np.float64)[None, :], BOOT_SEED_CMR + 1
                ),
            },
        }
        del he_e_gen, gsm_e_gen

    # Restore exact untouched weights & verify before moving model to CPU for Phase B fp32 streaming!
    m7p.apply_or_restore_mistral_q_deltas(lm, orig_q_slices, None)
    for (li, hi), orig_s in orig_q_slices.items():
        cur_s = lm.layers[li].self_attn.q_proj.weight.detach()[hi * hd : (hi + 1) * hd, :].cpu()
        assert torch.equal(cur_s, orig_s), f"Restore mismatch at L{li}H{hi}"

    # Phase B: Exact IEEE fp32 KL on ALL 4 suites (chat50, OASST2 KD, GSM8K-200 ALL tok, HumanEval-164 ALL tok)!
    print("[M7-CodeMathRet] Phase B: Exact IEEE fp32 KL on chat50, OASST2 KD, GSM8K-200, & HumanEval-164...", flush=True)
    model_cpu = model.to("cpu")
    del model, lm, W_lm, cpu, he_u_gen, gsm_u_gen
    gc.collect()
    torch.cuda.empty_cache()

    lm_cpu = model_cpu.model
    W_lm_cpu = model_cpu.lm_head.weight.detach()
    zero_dq = {lh: torch.zeros_like(t) for lh, t in dq_1000.items()}

    chat50_ctx = m7p.build_fp32_stream_context(lm_cpu, chat50_full, chat50_plens, m7p.START_LAYER_M7, dev, batch_size=10)
    kd_ctx = m7p.build_fp32_stream_context(lm_cpu, kd_full, kd_plens, m7p.START_LAYER_M7, dev, batch_size=10)

    kl_c50_z = m7p.eval_fp32_stream_kl(lm_cpu, W_lm_cpu, chat50_ctx, zero_dq, dev)
    kl_kd_z = m7p.eval_fp32_stream_kl(lm_cpu, W_lm_cpu, kd_ctx, zero_dq, dev)
    assert kl_c50_z["kl_full_32"] == 0.0 and kl_c50_z["tf_id48_identical_rate"] == 1.0
    assert kl_kd_z["kl_full_32"] == 0.0 and kl_kd_z["tf_id48_identical_rate"] == 1.0

    kl_c50_500 = m7p.eval_fp32_stream_kl(lm_cpu, W_lm_cpu, chat50_ctx, dq_500, dev)
    kl_c50_1000 = m7p.eval_fp32_stream_kl(lm_cpu, W_lm_cpu, chat50_ctx, dq_1000, dev)
    kl_kd_500 = m7p.eval_fp32_stream_kl(lm_cpu, W_lm_cpu, kd_ctx, dq_500, dev)
    kl_kd_1000 = m7p.eval_fp32_stream_kl(lm_cpu, W_lm_cpu, kd_ctx, dq_1000, dev)
    del chat50_ctx, kd_ctx
    gc.collect()
    torch.cuda.empty_cache()

    # Exact ALL-response-token IEEE fp32 KL on GSM8K-200 & HumanEval-164 across ALL 5 arms on identical untouched traces!
    real_fp32_kl: dict[str, Any] = {}
    arms_real_kl: list[tuple[str, dict[tuple[int, int], Any]]] = [
        ("ZERO_CONTROL", zero_dq),
        ("unguarded_m7_wov7_s101_step1000", dq_unguarded_s101),
        ("retguard_mr50_s101_step1000", dq_mr50_s101),
        ("codemathret_step500", dq_500),
        ("codemathret_step1000", dq_1000),
    ]
    for bname, fseqs, fplens, exp_toks in (
        ("gsm8k_200_all_resp", gsm_full_seqs, gsm_plens, gsm_u_total_tok),
        ("humaneval_164_all_resp", he_full_seqs, he_plens, he_u_total_tok),
    ):
        ctx_r = m7t.build_fp32_all_resp_context(lm_cpu, fseqs, fplens, m7p.START_LAYER_M7, dev, batch_size=4)
        assert ctx_r["n_tokens"] == exp_toks, (bname, ctx_r["n_tokens"], exp_toks)
        res_b: dict[str, Any] = {"n_response_tokens": ctx_r["n_tokens"]}
        for anm, adq in arms_real_kl:
            evk = m7t.eval_fp32_all_resp_kl(lm_cpu, W_lm_cpu, ctx_r, adq, dev)
            if anm == "ZERO_CONTROL":
                assert evk["mean_kl_full_vocab"] == 0.0 and evk["tf_argmax_match_rate"] == 1.0, evk
            res_b[anm] = evk
        u_kl = float(res_b["unguarded_m7_wov7_s101_step1000"]["mean_kl_full_vocab"])
        mr_kl = float(res_b["retguard_mr50_s101_step1000"]["mean_kl_full_vocab"])
        cm_kl = float(res_b["codemathret_step1000"]["mean_kl_full_vocab"])
        c50_1000 = float(kl_c50_1000["kl_full_32"])
        res_b["ratios"] = {
            "retguard_mr50_over_unguarded": round(mr_kl / max(u_kl, 1e-30), 4),
            "codemathret_over_unguarded": round(cm_kl / max(u_kl, 1e-30), 4),
            "codemathret_over_retguard_mr50": round(cm_kl / max(mr_kl, 1e-30), 4),
            "codemathret_over_chat50_kl32": round(cm_kl / max(c50_1000, 1e-30), 4),
        }
        real_fp32_kl[bname] = res_b
        del ctx_r
        gc.collect()
        torch.cuda.empty_cache()

    del model_cpu, lm_cpu, W_lm_cpu
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.synchronize()
    res_mb = round(torch.cuda.memory_allocated(dev) / (1024.0 ** 2), 2)
    assert res_mb < 128.0

    ref1_kl = float(ref_lr15["fp32_stream_kl_evals"]["M7_WOV7_lr15_step1000"]["chat50_fp32"]["kl_full_32"])
    ref1_kd = float(ref_lr15["fp32_stream_kl_evals"]["M7_WOV7_lr15_step1000"]["kd_fresh_fp32"]["kl_full_32"])
    c50_kl = float(kl_c50_1000["kl_full_32"])
    kd_kl = float(kl_kd_1000["kl_full_32"])

    report = {
        "schema": "exploratory_mistral7b_it_item_m7_kfac_codemathret_v1",
        "experiment": f"Item M7-KFAC-CodeMathRet ({arm_tag}, s{seed})",
        "model_id": m7g1.MODEL_ID_MISTRAL,
        "model_revision": m7g1.EXPECTED_REV_MISTRAL,
        "zero_text_stored": True,
        "hardware_and_safety": {
            "gpu_power_cap_w": pwr_cap,
            "tf32_enabled": False,
            "residual_vram_mb_post_unload": res_mb,
            "total_elapsed_sec": round(time.time() - t0, 2),
        },
        "config": {
            "arm_tag": arm_tag,
            "heads": [f"L{l}H{h}" for l, h in m7p.M7_WOV7_HEADS],
            "mix": "mix_a_unchanged_zero_math_code_return_task_training",
            "base_kfac_sha256": kfac_sha,
            "retguard_kfac_sha256": ret_kfac_sha,
            "gsm_kfac_sha256": gsm_kfac_sha,
            "lr_peak": lr_peak,
            "mu_kfac": DEFAULT_MU_KFAC,
            "mu_ret": mu_ret,
            "mu_gsm": mu_gsm,
            "steps": DEFAULT_STEPS,
            "seed": seed,
            "skip_edited_real_eval": skip_edited_real_eval,
            "ckpt_500_sha256": old_s2.sha256_file(p500),
            "ckpt_1000_sha256": old_s2.sha256_file(p1000),
        },
        "curvature_pools_and_audits": {
            "retguard_zero_overlap": ov_ret,
            "gsm_train_disjointness": gsm_tr_meta,
            "gsm_kfac_meta": gsm_kfac_meta,
            "ret_kfac_meta": ret_kfac_meta,
            "pre_train_nullspace_intrusion_audit": nullspace_audit,
            "m7_t_bench_meta": bench_meta,
        },
        "train_info": tr_info,
        "bf16_evals": {"UNTOUCHED": ev_base, "STEP500": ev_500, "STEP1000": ev_1000},
        "retguard_160_evals": {"UNTOUCHED": ret_eval_base, "STEP500": ret_eval_500, "STEP1000": ret_eval_1000},
        "stayout_bars": {"STEP500": stayout_500, "STEP1000": stayout_1000},
        "real_bench_accuracy": {"UNTOUCHED": real_bench_untouched, "STEP1000": real_bench_step1000},
        "fp32_stream_kl_evals": {
            "chat50": {"ZERO_CONTROL": kl_c50_z, "STEP500": kl_c50_500, "STEP1000": kl_c50_1000},
            "kd_fresh_oasst2": {"ZERO_CONTROL": kl_kd_z, "STEP500": kl_kd_500, "STEP1000": kl_kd_1000},
            **real_fp32_kl,
        },
        "ratios_vs_iter1_unguarded_s101": {
            "chat50_kl_ratio": round(c50_kl / ref1_kl, 4),
            "kd_fresh_kl_ratio": round(kd_kl / ref1_kd, 4),
        },
        "script_sha256": old_s2.sha256_file(Path(__file__)),
    }

    txt = json.dumps(report, indent=2, allow_nan=False)
    kv14_mod._assert_no_privacy_leak(txt, "m7_codemathret_report_json")
    report_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_p = report_path.with_suffix(report_path.suffix + ".tmp")
    tmp_p.write_text(txt + "\n", encoding="utf-8")
    os.replace(tmp_p, report_path)
    rep_sha = old_s2.sha256_file(report_path)

    w8 = float(ev_1000["pri_aggregates"]["WEAK8_top1"])
    v7 = float(ev_1000["pri_aggregates"]["V_ALL_7_top1"])
    vs3 = float(ev_1000["key_cells_pri"]["V:S3_scope_return"])
    g_rat = real_fp32_kl["gsm8k_200_all_resp"]["ratios"]["codemathret_over_unguarded"]
    h_rat = real_fp32_kl["humaneval_164_all_resp"]["ratios"]["codemathret_over_unguarded"]
    print(
        f"[M7-CodeMathRet DONE in {time.time()-t0:.1f}s] WEAK8={w8:.4f} V7={v7:.4f} S3={vs3:.4f} | "
        f"missed_c2={stayout_1000['n_missed']} | chat50={c50_kl:.3e} ({c50_kl/ref1_kl:.3f}x) | "
        f"GSM8K_KL={g_rat:.3f}x HE_KL={h_rat:.3f}x | report={report_path.name} (sha={rep_sha[:12]})",
        flush=True,
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("self_test", "run"), required=True)
    ap.add_argument("--mu-ret", type=float, default=DEFAULT_MU_RET)
    ap.add_argument("--mu-gsm", type=float, default=DEFAULT_MU_GSM)
    ap.add_argument("--lr", type=float, default=DEFAULT_LR)
    ap.add_argument("--seed", type=int, choices=list(opt_a.SEEDS), default=101)
    ap.add_argument(
        "--skip-edited-real-eval",
        action="store_true",
        help="Skip calibration gate & STEP1000 HumanEval/GSM8K accuracy scoring (still generates untouched traces for Phase B fp32 KL).",
    )
    ap.add_argument("--report-path", type=str, default="")
    args = ap.parse_args()
    rp = Path(args.report_path) if args.report_path else default_report_path(args.mu_ret, args.mu_gsm, args.lr, args.seed)
    if args.mode == "self_test":
        run_self_test(args.mu_ret, args.mu_gsm, args.lr, args.seed, rp)
    else:
        run_all(args.mu_ret, args.mu_gsm, args.lr, args.seed, args.skip_edited_real_eval, rp)


if __name__ == "__main__":
    main()
