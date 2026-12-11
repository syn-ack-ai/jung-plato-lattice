#!/usr/bin/env python3
"""AUTHOR'S NOTE 2026-12-09 10:02 PT — Item W3:
Penalty with a larger chat pool (training, 3 seeds; exploratory, open-book, zero paper/ diffs).

One-factor ablation against Item W2 (9689cf03 / dadfd689):
  - Identical recipe: UNION6 heads ((24,7),(24,3),(15,1),(29,1),(27,7),(29,5)),
    W's varied mix (w_mix_ids 3ce2ef4c), 1,000 steps, mu=2000 summed across heads,
    LR=3e-4, warmup=30, cosine to 0.1x over the full 1,000-step run, seeds s101..s103,
    non-thinking (empty think block), Q-row-only asserted, TF32 off.
  - ONE change: K-FAC chat component rebuilt on a larger chat pool >= 8x the original 64 prompts
    (1,024 diverse human-written prompts = 16x of 64, stratified 128 x 8 categories from
    argilla/databricks-dolly-15k-curated-en@4dcd1dedbe148307a833c931b21ca456a1fc4281 — the
    Author-approved corrected/curated Dolly-15k using `new-instruction` + `new-context`; strictly
    disjoint from chat50, KD's 100-prompt fresh OASST2 pool, R0 96-prompt cal_local pool, WT2 eval
    & Fisher & holdback, X_struct, eval, Item V, BROAD_9600, and VARIED_9600), keeping 93e324f1's
    exact component weights (WT2 1024/3168, chat 1024/3168, X_struct 1120/3168), and scale-matched
    symmetrically (sqrt(s) on A and G) to 93e324f1 on a fixed deterministic step-0 probe delta
    (scale factor logged).

Monitor (report-only curve):
  - True IEEE fp32 KL on Item KD's exact 100-prompt fresh OASST2 chat pool (3,169 positions,
    full_seqs_sha256 = 3f9ae2f8...) every 100 steps (steps 100, 200, ..., 1,000) across all 3 seeds,
    cross-checked live against committed Item KD R4 on saved W2@500 and W2@1000 deltas.

Evaluation (step 500 AND step 1,000 saved and evaluated):
  - Full UNION6_BROAD eval (primary/raw/q_near/free WEAK-8, tables, scope_V1, alias_chain A/B
    + 7-class, fab A/B, WT2 raw/BOS NLL, cost bars w/ entity_in_box:B caveat, fp32 chat50 KL + id48)
  - All Item V cells (primary AND raw; full-vocab top-1 primary + digit-restricted companion),
    paired vs W2 (matching step), vs W, vs UNION6_BROAD, and vs UNTOUCHED.

Official Labels (10:02 PT, 3-seed means, primary scorer, > 1e-12 CI rule):
  - W3_PASS: at step 1,000, primary WEAK-8 >= 0.94 AND T1+T2 >= 0.578333 AND 0 missed cost bars
    AND fp32 chat50 KL <= 1.25x UNION6_BROAD (4.3932e-5, ratio computed unrounded).
  - W3_LEAK_CLOSED: monitor KL at step 1,000 <= 1.25x its value at step 500 (report W2's own ratio
    for direct comparison).

Blind Referee Predictions (verbatim from AUTHOR'S NOTE 2026-12-09 10:02 PT):
  - W3-P1 (low confidence): W3_LEAK_CLOSED.
  - W3-P2 (low confidence): W3_PASS.

Store no text. 300 W cap, 2 s watchdog, TF32 off. Zero paper/ diffs. Results stay exploratory.
"""
from __future__ import annotations

import argparse
import copy
import gc
import hashlib
import json
import math
import os
import platform
import re
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import run_exploratory_gap_census_and_teacher_aim_cuda as gc_mod  # noqa: E402
import run_exploratory_gemma4_e2b_it_audit_b_and_item_v_cuda as abv_mod  # noqa: E402
import run_exploratory_gemma4_e2b_it_chat50_fp32_cuda as c50_mod  # noqa: E402
import run_exploratory_gemma4_e2b_it_g1_find_cuda as g1_mod  # noqa: E402
import run_exploratory_gemma4_e2b_it_g2_step0_loop_cuda as s0_mod  # noqa: E402
import run_exploratory_gemma4_e2b_it_g2_step1_stack_cuda as g2s1_mod  # noqa: E402
import run_exploratory_gemma4_e2b_it_g2_step2_train_cuda as old_s2  # noqa: E402
import run_exploratory_gemma4_e2b_it_g2_step2_v0935_cuda as v0935  # noqa: E402
import run_exploratory_gemma4_e2b_it_item_kd_drift_leak_cuda as kd_mod  # noqa: E402
import run_exploratory_gemma4_e2b_it_item_m_swap3_spec4_cuda as itm_mod  # noqa: E402
import run_exploratory_gemma4_e2b_it_item_w2_1000steps_cuda as w2_mod  # noqa: E402
import run_exploratory_gemma4_e2b_it_item_w_varied_surface_cuda as iw_mod  # noqa: E402
import run_exploratory_gemma4_e2b_it_shead_d0_curvature_cuda as sd0_mod  # noqa: E402
import run_exploratory_gemma4_e2b_it_shead_followups_cuda as fu_mod  # noqa: E402
import run_exploratory_gemma4_e2b_it_step0b_and_m2b_qnear_cuda as s0b_mod  # noqa: E402
import run_exploratory_gemma4_e2b_it_step4_m4_testa_cuda as s4_mod  # noqa: E402
import run_exploratory_gemma4_e2b_it_testb_replay_fisher_cuda as tb_mod  # noqa: E402
import run_exploratory_gemma4_e2b_it_testd_d0_curvature_cuda as d0_mod  # noqa: E402
import run_exploratory_gemma4_e2b_repair_pilot_cuda as gp_mod  # noqa: E402

REV_E2B_IT = g1_mod.REV_E2B_IT
EXPECTED_REV_E2B_IT = "4adf15748de9e1a0097b6274cee9c15836c41c37"
BOS_ID = int(g1_mod.BOS_ID)
PAD_ID = int(g1_mod.PAD_ID)
START_LAYER = 15

EVAL_SCHEMA_VERSION = "gemma4_e2b_it_item_w3_bigchat_kfac_v1_1002pt"
GROUP_NAME = "UNION6_VARIED_W3"
SEEDS_3: tuple[int, int, int] = (101, 102, 103)
UNION6: tuple[tuple[int, int], ...] = iw_mod.UNION6
UNION6_LAYERS: tuple[int, ...] = (15, 24, 27, 29)
EXPECTED_HEAD_DIMS_U6: dict[int, int] = {15: 256, 24: 512, 27: 256, 29: 512}
EXPECTED_U6B_PARAMS = 3_932_160
N_Q_HEADS = int(tb_mod.N_Q_HEADS)

# Exact W2 training recipe constants
FROZEN_MU = 2000.0
W3_TOTAL_STEPS = 1000
W3_EARLY_STEP = 500
MONITOR_STEPS: tuple[int, ...] = (100, 200, 300, 400, 500, 600, 700, 800, 900, 1000)
FROZEN_LR = 3e-4
FROZEN_WARMUP_STEPS = 30
FROZEN_COSINE_MIN_MULT = 0.1

# Big chat pool spec: 1,024 prompts (16x of 93e324f1's 64, strictly >= 8x / >= 512), 128 x 8 Dolly-15k categories
DOLLY_CATEGORIES_8: tuple[str, ...] = (
    "brainstorming",
    "classification",
    "closed_qa",
    "creative_writing",
    "general_qa",
    "information_extraction",
    "open_qa",
    "summarization",
)
N_CHAT_PER_CAT = 128
N_CHAT_W3 = N_CHAT_PER_CAT * len(DOLLY_CATEGORIES_8)  # 1,024
CHAT_STREAM_CHUNK_N = 64
CHAT_W3_MAX_NEW = 48
CHAT_W3_POS_PER = int(tb_mod.CHAT_FISHER_POS_PER)  # 16
W3_MC_SAMPLES = 2  # identical M=2 true Fisher draws as 93e324f1
EXPECTED_DOLLY_REPO = "argilla/databricks-dolly-15k-curated-en"
EXPECTED_DOLLY_REV = "4dcd1dedbe148307a833c931b21ca456a1fc4281"
EXPECTED_DOLLY_SHA = "ca8647e565c9351fba5d71b4676729ead9328c46caef306e4bcd2afb51519ad7"

# Exact 93e324f1 mixture component weights (WT2 1024, chat 1024, X_struct 1120 -> total 3168)
R0_WEIGHTS: dict[str, float] = {
    "wt2": 1024.0 / 3168.0,
    "chat": 1024.0 / 3168.0,
    "xstruct": 1120.0 / 3168.0,
}

# Label thresholds (10:02 PT)
PASS_WEAK8_MIN = 0.94
PASS_T12_MIN_NOTE = 0.578333
PASS_T12_MIN_EXACT = (584.0 / 960.0) - 0.03  # 0.5783333333333333
PASS_CHAT50_MULT = 1.25
LEAK_CLOSED_MAX_RATIO = 1.25
EXPECTED_U6B_CHAT50_KL_UNROUNDED = float(w2_mod.EXPECTED_U6B_CHAT50_KL_UNROUNDED)  # 4.393202116666667e-05
EXPECTED_U6B_CHAT50_KL_NOTE = 4.3932e-5
EXPECTED_W_CHAT50_KL_UNROUNDED = float(w2_mod.EXPECTED_W_CHAT50_KL_UNROUNDED)
EXPECTED_W2_CHAT50_S500_UNROUNDED = 4.55182481e-05
EXPECTED_W2_CHAT50_S1000_UNROUNDED = 7.763947303333334e-05
EXPECTED_W2_CHAT50_S1000_SEEDS: tuple[float, float, float] = (8.19215239e-05, 7.7294618e-05, 7.37022772e-05)

# Committed Item KD fresh-chat pool & R4 parity anchors
EXPECTED_KD_REPORT_SHA = "20bf170a0f2c4bce21d58b557c62f217dd280f1b8ea492495e5bc49787374422"
EXPECTED_KD_FRESH_FILE_SHA = "a69ca201b5b5dfedd9356843911f186dcf0324dfa777b00ceded2aa712b1b96e"
EXPECTED_KD_FRESH_PROMPT_IDS_SHA = "a131916fd178499db08142e55a4b8e446b4e983f7dcd91c62e13d0bdeb48f56d"
EXPECTED_KD_FRESH_FULL_SEQS_SHA = "3f9ae2f83a3b554808f63b8b52bdeafa4b03dbff47c448f27562eff6b2317b05"
EXPECTED_KD_FRESH_N_POS = 3169
EXPECTED_KD_R4_W2_500_SEEDS: tuple[float, float, float] = (
    6.791923489593194e-05,
    6.0015442100153206e-05,
    7.20626882878829e-05,
)
EXPECTED_KD_R4_W2_1000_SEEDS: tuple[float, float, float] = (
    1.3143657398493057e-04,
    1.297792787612411e-04,
    1.1559220889165037e-04,
)
EXPECTED_KD_R4_W2_500_MEAN = float(np.mean(EXPECTED_KD_R4_W2_500_SEEDS))
EXPECTED_KD_R4_W2_1000_MEAN = float(np.mean(EXPECTED_KD_R4_W2_1000_SEEDS))
EXPECTED_KD_R4_W2_RATIO_1000_OVER_500 = EXPECTED_KD_R4_W2_1000_MEAN / EXPECTED_KD_R4_W2_500_MEAN  # 1.884065x

# Committed Item W2 artifact SHAs
EXPECTED_W2_REPORT_SHA = "dadfd689dc323cfe52b45eae8f12e51dd8a4fb959904e3a2ee6d93bd58426680"
EXPECTED_W2_DELTA_SHAS_500: dict[int, str] = {
    101: "fd51cf6e51c8b30aab4e521d20f7af7c3b78d52b7c8ae6ea9a1c1299ef08e2c0",
    102: "22d0ca1bdc1299284ab400804c1b3e7903eb441bbdff58bd797672a46052089c",
    103: "ece014551b48c4bf71cb2dde2e61968026f012bbea80278f593a31a008b4b732",
}
EXPECTED_W2_DELTA_SHAS_1000: dict[int, str] = {
    101: "226a97dcc7295d35ac7a69edc481eaf7345b888c7fc0d52e0a5f9c7e54908b04",
    102: "28200d1208d61649281c757decf1c452ff0ca913e7ca82ad9cd49abe7a212572",
    103: "3905134196db162fd2e3bb1064d1585b800f07c9fe677761e093086aa79263b0",
}
EXPECTED_W2_PREDS_PRI_SHAS_500: dict[int, str] = {
    101: "ce57f08bde8c15ed4e038446a577ad5a6b434419947ae6d21cc17dff4049ec34",
    102: "113662930dfd4b16df76810d491c1810dda4af04345fc19a5d115e88b720ad97",
    103: "1cc196a6303b839ad5cb3de6c69700570e7b7c7b4d4bf967422d810cd9719806",
}
EXPECTED_W2_PREDS_PRI_SHAS_1000: dict[int, str] = {
    101: "93beec1419213166dee529753b305959929e20cb760e3655bbf6e52aed31f3f3",
    102: "d9a0ac3235def64ded5ff61bc02e7fa6bcae1df4d8c7103deaf864409b1c9836",
    103: "af79f1b843159fccdbdd5e723a8e34e35b8ee664b0e93b78b99bee3fb473431b",
}

# Frozen 2016e50 run artifacts (pinned for zero-retraining --mode complete_frozen after L1893 AttributeError)
FROZEN_2016E50_COMMIT = "2016e50bf8be887cc68aa0b4c3a71339dc569de2"
FROZEN_2016E50_SCRIPT_SHA = "b8b77924149d8e26ea1c8a68dbe8d4b9a96e90f33db8a5a57b1e439b9d0afcc9"
FROZEN_2016E50_KFAC_SHA = "ed05fb96c8a5b394909229240d77b4a54c8b795260269a4e0779f140288384e2"
FROZEN_2016E50_LOG_SHA = "c2f2c46111f716aaa1faedd102ae9843177850aa7c8cf170e2e25475b54f9646"
FROZEN_2016E50_DELTA_SHAS_500: dict[int, str] = {
    101: "9c8518c88d560f671e8b448d4cd431e836a0ddd400db34b8948d0c2d57dea89f",
    102: "ace397ef95db415627a94c4d8ab15a514b44bf2cc42caf7ab55228bf68afdf54",
    103: "bb45b3e2baa0d30298ce371317ee8fa2c3fa84f1f1ac8bb7663999c2af21e029",
}
FROZEN_2016E50_DELTA_SHAS_1000: dict[int, str] = {
    101: "5993b6d9018f53fc028818e63700221a9c9c69cf820ff4aa7e49e58035860101",
    102: "a1093084533fd99ba99b23a54e78cefd4d87a5008580c1948a10ac40ece00195",
    103: "1feff48eb48f65495a0c1b92b95a05271f53be542a96cd3bd69eefc332dbdd25",
}
FROZEN_2016E50_PREDS_SHAS_500: dict[int, str] = {
    101: "8e512e914c26c6921b9d61567de87ebe96d4720a571768a789bf757bfa416075",
    102: "25e0f8c8ebab22077d0dabb773e4f948daf0aeaa18874a07fc1e8bd97ca13feb",
    103: "8056a490184b55c72a72dfc3dc7f6b653251f6b47cc9ddc6d8f6ba1c7da0a49b",
}
FROZEN_2016E50_PREDS_SHAS_1000: dict[int, str] = {
    101: "9cdd2d190d6234d6b80fae5925c53471597f452d5cca1833a5d1c1db3a4eb723",
    102: "007ee7f9e64dcdbf27b5c4cb71758eb8a6fe949827910c5962b26c0e516d2cf0",
    103: "00c08a46155329540eb94f2d745cd7ae4bc5993d4f84a81aebfad4210511229d",
}
FROZEN_2016E50_EVAL_SHAS_500: dict[int, str] = {
    101: "6ae13e0269a369f0d4d5171bb31cfbd458a0d58d5b9325b730a6f14e77a31d75",
    102: "335c88f401f6bea5d471ff126d035126a066d94163f5ed03d69d4889190ceff2",
    103: "f824a50f3a015e2cfccb5f6e8e980f238a2147ccd04b7dd3257587ca811bb947",
}
FROZEN_2016E50_EVAL_SHAS_1000: dict[int, str] = {
    101: "1d03cec1b5fe7f9b7621ebd0691a75d04795479fefa43fee83cf9877bd01e508",
    102: "3eca798ce1a7a81c9cd74f0e4cee183f326deff32dd8eb25587fc81a54045691",
    103: "e8c7b549e55454d35c51de16a8c765c7ce5c76f5544f33644edda3fbf9e6003d",
}

TABLE_2_CELLS: tuple[str, str] = iw_mod.TABLE_2_CELLS
N_BOOT = 10_000
CI_ZERO_TOL = 1e-12

# Fresh unused seeds from Disjoint Seed Registry (prior max KD=20262901)
SEED_W3_DOLLY_PICK = 20262902
SEED_W3_PROBE = 20262903
SEED_W3_KFAC_MC = 20262904
SEED_W3_BOOT_SYNTH = 20262905
SEED_W3_BOOT_V_POOL = 20262906
SEED_W3_BOOT_V_CLUST = 20262907
SEED_W3_UNIT = 20262908

REFEREE_PREDICTIONS_VERBATIM: dict[str, dict[str, str]] = {
    "W3-P1": {"verbatim": "W3-P1 (low confidence): W3_LEAK_CLOSED.", "confidence": "low"},
    "W3-P2": {"verbatim": "W3-P2 (low confidence): W3_PASS.", "confidence": "low"},
}


def default_report_path() -> Path:
    return SCRIPT_DIR.parent / "v4_reasoning_unlock" / "exploratory_gemma4_e2b_it_item_w3_bigchat_kfac_report.json"


def default_out_dir() -> Path:
    return Path.home() / "systemone" / "saved_livesync_ckpts" / "gemma4_e2b_it_item_w3_bigchat"


def default_dolly_path() -> Path:
    return Path.home() / "systemone" / "saved_livesync_ckpts" / "item_w3_data" / "argilla_databricks-dolly-15k-curated-en.parquet"


def _w2_dir() -> Path:
    return Path.home() / "systemone" / "saved_livesync_ckpts" / "gemma4_e2b_it_item_w2_1000steps"


def _norm_ws(s: str) -> str:
    return re.sub(r"\s+", " ", s.strip().lower())


def _grams12(s: str) -> set[tuple[str, ...]]:
    ws = re.findall(r"[a-z0-9]+", s.lower())
    if len(ws) < 12:
        return set()
    return {tuple(ws[i : i + 12]) for i in range(len(ws) - 11)}


def _sha256_json(obj: Any) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()


def parse_frozen_2016e50_run_log(log_text: str) -> dict[str, Any]:
    """Parse parity, pretrain diagnostic, and 10-step monitor lines from the SHA-pinned 2016e50 run log."""
    m_par = re.search(r"\[93e324f1 PARITY OK\] max_rel_diff=([0-9eE.+-]+)", log_text)
    assert m_par is not None, "Missing [93e324f1 PARITY OK] line in 2016e50 run log"
    r0_parity_max_rel_diff = float(m_par.group(1))

    m_kf = re.search(
        r"\[W3 K-FAC READY\] sha=([0-9a-f]+).*?93e324f1=([0-9.]+)x, W3_full=([0-9.]+)x, W3_bigchat_only=([0-9.]+)x",
        log_text,
    )
    assert m_kf is not None, "Missing [W3 K-FAC READY] line in 2016e50 run log"
    kfac_sha_prefix = m_kf.group(1)
    pretrain_93_ratio = float(m_kf.group(2))
    pretrain_w3_full_ratio = float(m_kf.group(3))
    pretrain_w3_bigchat_only_ratio = float(m_kf.group(4))

    mon_re = re.compile(
        r"\[MON step\s+(\d+)\] fresh_fp32_KL=([0-9eE.+-]+) \(seeds=\[([0-9.,\s]+)\]e-5\) \| \|\|dW\|\|=([0-9.]+) \| w3_kfac=([0-9eE.+-]+)"
    )
    mon_steps: dict[int, dict[str, Any]] = {}
    for m in mon_re.finditer(log_text):
        st = int(m.group(1))
        m_kl = float(m.group(2))
        s_kls = [float(tok.strip()) * 1e-5 for tok in m.group(3).split(",")]
        assert len(s_kls) == len(SEEDS_3), (st, s_kls)
        mon_steps[st] = {
            "step": st,
            "mean_kl": float(f"{m_kl:.8e}"),
            "mean_kl_unrounded": m_kl,
            "kl_seeds": [float(f"{x:.8e}") for x in s_kls],
            "delta_l2_mean": float(m.group(4)),
            "w3_kfac_pen_mean": float(f"{float(m.group(5)):.6e}"),
        }
    assert tuple(sorted(mon_steps.keys())) == MONITOR_STEPS, sorted(mon_steps.keys())
    return {
        "r0_parity_max_rel_diff": r0_parity_max_rel_diff,
        "kfac_sha_prefix": kfac_sha_prefix,
        "pretrain_93_ratio": pretrain_93_ratio,
        "pretrain_w3_full_ratio": pretrain_w3_full_ratio,
        "pretrain_w3_bigchat_only_ratio": pretrain_w3_bigchat_only_ratio,
        "monitor_steps": mon_steps,
    }


def build_fixed_step0_probe_delta(seed: int = SEED_W3_PROBE) -> dict[tuple[int, int], Any]:
    """Deterministic zero-leakage step-0 probe delta over UNION6 (fp64, each head Frob norm 1/sqrt(6), total L2 = 1.0)."""
    import torch

    g = torch.Generator().manual_seed(int(seed))
    out: dict[tuple[int, int], Any] = {}
    head_target = 1.0 / math.sqrt(float(len(UNION6)))
    D = 1536
    for l, h in UNION6:
        hd = EXPECTED_HEAD_DIMS_U6[l]
        z = torch.randn((hd, D), generator=g, dtype=torch.float64)
        z = z * (head_target / float(z.norm().item()))
        out[(l, h)] = z
    tot = math.sqrt(sum(float((v * v).sum().item()) for v in out.values()))
    assert abs(tot - 1.0) <= 1e-12, tot
    return out


def scale_match_kfac_to_reference(
    A_raw: dict[int, Any],
    G_raw: dict[tuple[int, int], Any],
    A_ref: dict[int, Any],
    G_ref: dict[tuple[int, int], Any],
    probe_dq: dict[tuple[int, int], Any],
) -> tuple[dict[int, Any], dict[tuple[int, int], Any], dict[str, Any]]:
    """Scale-match (A_raw, G_raw) symmetrically by sqrt(s) so penalty(probe_dq) == ref_penalty(probe_dq)."""
    p_ref, ph_ref = kd_mod.eval_kfac_quad_union6(probe_dq, A_ref, G_ref)
    p_raw, ph_raw = kd_mod.eval_kfac_quad_union6(probe_dq, A_raw, G_raw)
    assert p_ref > 0.0 and p_raw > 0.0 and math.isfinite(p_ref) and math.isfinite(p_raw), (p_ref, p_raw)
    s_match = p_ref / p_raw
    sqrt_s = math.sqrt(s_match)
    A_sc = {li: (0.5 * (A_raw[li] + A_raw[li].t())) * sqrt_s for li in UNION6_LAYERS}
    G_sc = {lh: (0.5 * (G_raw[lh] + G_raw[lh].t())) * sqrt_s for lh in UNION6}
    p_after, ph_after = kd_mod.eval_kfac_quad_union6(probe_dq, A_sc, G_sc)
    rel_err = abs(p_after - p_ref) / max(abs(p_ref), 1e-15)
    assert rel_err <= 1e-12, (p_ref, p_after, rel_err)
    meta = {
        "probe_seed": SEED_W3_PROBE,
        "probe_total_l2": 1.0,
        "probe_per_head_l2": round(1.0 / math.sqrt(float(len(UNION6))), 8),
        "p_ref_93e324f1_probe": float(f"{p_ref:.8e}"),
        "p_w3_raw_probe": float(f"{p_raw:.8e}"),
        "p_w3_matched_probe": float(f"{p_after:.8e}"),
        "scale_factor": s_match,
        "scale_factor_rounded": round(s_match, 8),
        "sqrt_scale_factor_applied_to_A_and_G": sqrt_s,
        "post_match_rel_err": float(f"{rel_err:.3e}"),
        "per_head_ref_probe": {k: float(f"{v:.6e}") for k, v in ph_ref.items()},
        "per_head_raw_probe": {k: float(f"{v:.6e}") for k, v in ph_raw.items()},
        "per_head_matched_probe": {k: float(f"{v:.6e}") for k, v in ph_after.items()},
    }
    return A_sc, G_sc, meta


def _extract_argilla_curated_text(field_dict: Any, fallback: Any) -> str:
    """Extract submitted curated text from argilla/databricks-dolly-15k-curated-en annotation dict."""
    if isinstance(field_dict, dict):
        vals = field_dict.get("value", [])
        sts = field_dict.get("status", [])
        if isinstance(vals, list) and isinstance(sts, list):
            for v, s in zip(vals, sts):
                if str(s).strip() == "submitted":
                    return str(v or "").strip()
    return str(fallback or "").strip()


def build_dolly_w3_chat_pool_and_audit(
    gtok: Any,
    dolly_path: Path,
    forbid_sets: dict[str, list[str]],
    forbid_id_lists: dict[str, list[list[int]]],
    n_per_cat: int = N_CHAT_PER_CAT,
    seed: int = SEED_W3_DOLLY_PICK,
) -> tuple[list[list[int]], dict[str, Any]]:
    """Build 1,024-prompt stratified curated Dolly-15k chat pool strictly disjoint from all eval/monitor/penalty sets."""
    import pyarrow.parquet as pq

    assert dolly_path.is_file(), f"Missing pinned curated Dolly-15k parquet: {dolly_path.name}"
    dsha = old_s2.sha256_file(dolly_path)
    assert dsha == EXPECTED_DOLLY_SHA, (dsha, EXPECTED_DOLLY_SHA)

    forbid_exact: dict[str, set[str]] = {k: {_norm_ws(x) for x in vs if str(x).strip()} for k, vs in forbid_sets.items()}
    forbid_g12: dict[str, set[tuple[str, ...]]] = {}
    for k, vs in forbid_sets.items():
        gs: set[tuple[str, ...]] = set()
        for x in vs:
            gs |= _grams12(str(x))
        forbid_g12[k] = gs
    all_forbid_exact = set().union(*forbid_exact.values()) if forbid_exact else set()
    all_forbid_g12 = set().union(*forbid_g12.values()) if forbid_g12 else set()
    forbid_id_tuples = {k: {tuple(ids) for ids in ls} for k, ls in forbid_id_lists.items()}
    all_forbid_ids = set().union(*forbid_id_tuples.values()) if forbid_id_tuples else set()

    tbl = pq.read_table(dolly_path)
    n_rows = int(tbl.num_rows)
    cols = tbl.to_pydict()
    cats_col = cols["category"]
    orig_i_col = cols["original-instruction"]
    orig_c_col = cols["original-context"]
    new_i_col = cols["new-instruction"]
    new_c_col = cols["new-context"]

    by_cat: dict[str, list[tuple[int, str, list[int]]]] = {c: [] for c in DOLLY_CATEGORIES_8}
    seen_norm: set[str] = set()
    n_excluded_overlap = 0
    n_with_ctx_eligible = 0
    n_curated_modified_eligible = 0
    for idx in range(n_rows):
        cat = str(cats_col[idx] or "").strip()
        if cat not in by_cat:
            continue
        inst = _extract_argilla_curated_text(new_i_col[idx], orig_i_col[idx])
        ctx = _extract_argilla_curated_text(new_c_col[idx], orig_c_col[idx])
        req = inst if not ctx else f"{inst}\n\n{ctx}"
        if not (15 <= len(req) <= 600):
            continue
        nr = _norm_ws(req)
        if nr in seen_norm:
            continue
        if (nr in all_forbid_exact) or bool(_grams12(req) & all_forbid_g12):
            n_excluded_overlap += 1
            continue
        u_txt = str(
            gtok.apply_chat_template(
                [{"role": "user", "content": req}],
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
        )
        ids = [int(t) for t in gtok.encode(u_txt, add_special_tokens=False)]
        if not (12 <= len(ids) <= 160 and ids[0] == BOS_ID and ids[1] != BOS_ID):
            continue
        if tuple(ids) in all_forbid_ids:
            n_excluded_overlap += 1
            continue
        seen_norm.add(nr)
        if ctx:
            n_with_ctx_eligible += 1
        if inst != str(orig_i_col[idx] or "").strip() or ctx != str(orig_c_col[idx] or "").strip():
            n_curated_modified_eligible += 1
        by_cat[cat].append((idx, req, ids))

    rng = np.random.default_rng(int(seed))
    picked_meta: list[tuple[int, str, str, list[int]]] = []
    for cat in DOLLY_CATEGORIES_8:
        cands = by_cat[cat]
        assert len(cands) >= n_per_cat, (cat, len(cands), n_per_cat)
        order = rng.permutation(len(cands))[:n_per_cat].tolist()
        for oi in order:
            r_idx, req, ids = cands[oi]
            picked_meta.append((r_idx, cat, req, ids))

    # Deterministic shuffle of final 1,024 prompts across streaming chunks (so chunks are category-balanced)
    final_order = rng.permutation(len(picked_meta)).tolist()
    picked_meta = [picked_meta[i] for i in final_order]

    selected_reqs = [x[2] for x in picked_meta]
    selected_ids = [x[3] for x in picked_meta]
    selected_row_idxs = [int(x[0]) for x in picked_meta]
    selected_cats = Counter(x[1] for x in picked_meta)

    # Independent post-selection audit against EVERY forbid set
    exact_ov = {k: sum(1 for r in selected_reqs if _norm_ws(r) in forbid_exact[k]) for k in forbid_sets}
    ng12_ov = {k: sum(1 for r in selected_reqs if bool(_grams12(r) & forbid_g12[k])) for k in forbid_sets}
    tok_ov = {k: sum(1 for ids in selected_ids if tuple(ids) in forbid_id_tuples[k]) for k in forbid_id_lists}
    assert all(v == 0 for v in exact_ov.values()), exact_ov
    assert all(v == 0 for v in ng12_ov.values()), ng12_ov
    assert all(v == 0 for v in tok_ov.values()), tok_ov
    assert len(selected_ids) == n_per_cat * len(DOLLY_CATEGORIES_8) >= 512

    lens = [len(x) for x in selected_ids]
    audit = {
        "source_name": f"{EXPECTED_DOLLY_REPO}@{EXPECTED_DOLLY_REV} (Author-approved curated/corrected Dolly-15k; CC-BY-SA-3.0; fields=new-instruction+new-context)",
        "source_file_sha256": dsha,
        "total_source_rows": n_rows,
        "eligible_pool_by_category": {c: len(by_cat[c]) for c in DOLLY_CATEGORIES_8},
        "eligible_pool_total": sum(len(by_cat[c]) for c in DOLLY_CATEGORIES_8),
        "eligible_with_context_count": n_with_ctx_eligible,
        "eligible_curated_modified_count": n_curated_modified_eligible,
        "excluded_by_overlap_guard": n_excluded_overlap,
        "pick_seed": int(seed),
        "n_prompts": len(selected_ids),
        "multiplier_vs_r0_64": round(len(selected_ids) / 64.0, 2),
        "selected_by_category": {c: int(selected_cats[c]) for c in DOLLY_CATEGORIES_8},
        "selected_row_indices_sha256": _sha256_json(selected_row_idxs),
        "prompt_ids_sha256": v0935.sha256_id_lists(selected_ids),
        "prompt_tok_len_min": int(min(lens)),
        "prompt_tok_len_median": int(sorted(lens)[len(lens) // 2]),
        "prompt_tok_len_max": int(max(lens)),
        "exact_overlap_counts": exact_ov,
        "ngram12_overlap_counts": ng12_ov,
        "token_id_overlap_counts": tok_ov,
    }
    return selected_ids, audit


def accumulate_chat_kfac_streaming(
    lm: Any,
    W_lm: Any,
    softcap: float,
    start_layer: int,
    full_seqs: list[list[int]],
    prompt_lens: list[int],
    mc_samples: int,
    seed: int,
    dev: Any,
    chunk_size: int = CHAT_STREAM_CHUNK_N,
) -> dict[str, Any]:
    """Memory-safe streaming true-Fisher K-FAC accumulation over large chat pools (exact same math as KD/93e324f1)."""
    import torch
    import torch.nn.functional as F

    assert len(full_seqs) == len(prompt_lens) and len(full_seqs) >= 512
    D = int(lm.config.hidden_size)
    A_acc = {li: torch.zeros((D, D), dtype=torch.float64) for li in UNION6_LAYERS}
    G_acc = {(l, h): torch.zeros((EXPECTED_HEAD_DIMS_U6[l], EXPECTED_HEAD_DIMS_U6[l]), dtype=torch.float64) for l, h in UNION6}
    pos_cnt = 0
    draw_cnt = 0
    gen = torch.Generator(device=dev).manual_seed(int(seed))

    def _run_block(blk: dict[str, Any], plens_blk: list[int]) -> None:
        nonlocal pos_cnt, draw_cnt
        sb, sp = [], []
        for j, lj in enumerate(blk["lens"]):
            pl = plens_blk[j]
            lo, hi_p = max(1, pl - 1), lj - 2
            if hi_p >= lo:
                k_take = min(CHAT_W3_POS_PER, hi_p - lo + 1)
                pts = sorted(set(np.linspace(lo, hi_p, k_take, dtype=int).tolist()))
                for pt in pts:
                    sb.append(j)
                    sp.append(int(pt))
        M = len(sb)
        if M == 0:
            return
        sb_t = torch.tensor(sb, dtype=torch.long, device=dev)
        sp_t = torch.tensor(sp, dtype=torch.long, device=dev)
        dq_leaves: dict[int, Any] = {}
        x_caps: dict[int, Any] = {}
        hooks = []
        for li in UNION6_LAYERS:
            def _mk(layer_i: int) -> Any:
                def _post(_mod: Any, args: Any, out: Any) -> Any:
                    x_caps[layer_i] = args[0][sb_t, sp_t, :].detach().to(torch.float64)
                    dl = torch.zeros((M, out.shape[2]), dtype=torch.float32, device=out.device, requires_grad=True)
                    dq_leaves[layer_i] = dl
                    o2 = out.clone()
                    o2[sb_t, sp_t, :] = o2[sb_t, sp_t, :] + dl.to(out.dtype)
                    return o2
                return _post
            hooks.append(lm.layers[li].self_attn.q_proj.register_forward_hook(_mk(li)))

        try:
            for mc in range(mc_samples):
                dq_leaves.clear()
                x_caps.clear()
                h_seq = tb_mod.replay_full_seq_batch(lm, blk, start_layer, dev)
                hr = h_seq[sb_t, sp_t, :]
                lg = gp_mod.apply_softcap(F.linear(hr.to(W_lm.dtype), W_lm).float(), softcap)
                with torch.no_grad():
                    p0 = F.softmax(lg, dim=-1)
                    y_samp = torch.multinomial(p0, num_samples=1, generator=gen).squeeze(-1)
                loss = F.cross_entropy(lg, y_samp, reduction="sum")
                loss.backward()
                if mc == 0:
                    for li in UNION6_LAYERS:
                        xc = x_caps[li]
                        A_acc[li] += (xc.t() @ xc).cpu()
                    pos_cnt += M
                for li in UNION6_LAYERS:
                    hd = EXPECTED_HEAD_DIMS_U6[li]
                    g = dq_leaves[li].grad.detach().view(M, N_Q_HEADS, hd).to(torch.float64)
                    for l2, h2 in UNION6:
                        if l2 != li:
                            continue
                        gh = g[:, h2, :]
                        G_acc[(li, h2)] += (gh.t() @ gh).cpu()
                draw_cnt += M
                del h_seq, hr, lg, p0, y_samp, loss
        finally:
            for hk in hooks:
                hk.remove()
            dq_leaves.clear()
            x_caps.clear()

    n_tot = len(full_seqs)
    for st in range(0, n_tot, chunk_size):
        ed = min(n_tot, st + chunk_size)
        blks = tb_mod.cache_full_seq_prefix(lm, full_seqs[st:ed], start_layer, dev, batch_size=8)
        off = 0
        for blk in blks:
            nb = len(blk["lens"])
            _run_block(blk, prompt_lens[st + off : st + off + nb])
            off += nb
        del blks
        gc.collect()
        torch.cuda.empty_cache()

    assert pos_cnt >= 8192 and draw_cnt == pos_cnt * mc_samples, (pos_cnt, draw_cnt, mc_samples)
    A_norm = {li: 0.5 * (A_acc[li] + A_acc[li].t()) / float(pos_cnt) for li in UNION6_LAYERS}
    G_norm = {lh: 0.5 * (G_acc[lh] + G_acc[lh].t()) / float(draw_cnt) for lh in UNION6}
    return {
        "n_prompts": n_tot,
        "pos_count": pos_cnt,
        "draw_count": draw_cnt,
        "mc_samples": mc_samples,
        "seed": int(seed),
        "A_chat": A_norm,
        "G_chat": G_norm,
    }


def train_one_kfac_delta_w3_monitored(
    arm_name: str,
    group_name: str,
    seed: int,
    heads: tuple[tuple[int, int], ...],
    expected_n_params: int,
    tr_ids: list[list[int]],
    tr_ans: list[int],
    A_map_cpu: dict[int, Any],
    G_map_cpu: dict[tuple[int, int], Any],
    mu: float,
    steps: int,
    early_step: int,
    monitor_steps: tuple[int, ...],
    lm: Any,
    W_lm: Any,
    softcap: float,
    orig_snap: dict[str, Any],
    delta_early_path: Path,
    delta_final_path: Path,
    rng_seed: int,
    dev: Any,
    fisher_set_tag: str,
    kfac_mc_seed: int,
) -> tuple[dict[str, Any], dict[str, Any], dict[int, dict[tuple[int, int], Any]], dict[int, dict[str, float]]]:
    """Exact replica of fu_mod.train_one_kfac_delta_general with zero-overhead detached CPU snapshots at monitor_steps."""
    import torch
    import torch.nn.functional as F

    assert mu >= 0.0 and 1 <= early_step < steps and steps in monitor_steps and early_step in monitor_steps
    assert len(tr_ids) == len(tr_ans)
    old_s2.restore_q_weights_any_hd(lm, orig_snap)
    torch.manual_seed(rng_seed)
    rng = np.random.default_rng(rng_seed)
    n_tr = len(tr_ids)
    lk_perm = rng.permutation(n_tr)
    lk_ptr = 0

    touched_ls = sorted({li for li, _ in heads})
    A_gpu = {li: (0.5 * (A_map_cpu[li] + A_map_cpu[li].t())).to(device=dev, dtype=torch.float32) for li in touched_ls}
    G_gpu = {lh: (0.5 * (G_map_cpu[lh] + G_map_cpu[lh].t())).to(device=dev, dtype=torch.float32) for lh in heads}

    ta = time.time()
    torch.cuda.reset_peak_memory_stats(dev)
    peak_vram_gb = 0.0
    early_meta: dict[str, Any] = {}
    mon_dqs: dict[int, dict[tuple[int, int], Any]] = {}
    mon_train_stats: dict[int, dict[str, float]] = {}

    def _snapshot_dq_to_disk(cur_step: int, sp_obj: dict[str, Any], path_out: Path, hist_so_far: list[dict[str, Any]]) -> dict[str, Any]:
        dq_out: dict[str, Any] = {}
        sq_sum = 0.0
        fpen_post = 0.0
        per_head_l2: dict[str, float] = {}
        per_head_fpen: dict[str, float] = {}
        with torch.no_grad():
            for (li, hi), prm in sorted(sp_obj["dq"].items()):
                dt_g = prm.detach().to(dtype=torch.float32)
                hp = float(tb_mod.fisher_quad_penalty(dt_g, G_gpu[(li, hi)], A_gpu[li]).item())
                fpen_post += hp
                per_head_fpen[f"L{li}H{hi}"] = float(f"{hp:.6e}")
                dt = dt_g.cpu().clone()
                hs = float((dt * dt).sum().item())
                sq_sum += hs
                per_head_l2[f"L{li}H{hi}"] = round(math.sqrt(hs), 6)
                dq_out[f"{li}:{hi}"] = dt
        dl2 = math.sqrt(sq_sum)
        pv = max(peak_vram_gb, torch.cuda.max_memory_allocated(dev) / (1024.0 ** 3))
        tm = {
            "schema_version": EVAL_SCHEMA_VERSION,
            "arm_name": f"{arm_name}_step{cur_step}" if cur_step != steps else arm_name,
            "group_name": group_name,
            "seed": seed,
            "rng_seed": rng_seed,
            "checkpoint_step": cur_step,
            "total_schedule_steps": steps,
            "objective": "ce_hard_plus_true_fisher_kfac" if mu > 0.0 else "ce_hard_only_mu0_kl0",
            "penalty_aggregation": "sum_over_heads",
            "frozen_config_name": "kfac_pen_mu2000_s1000_bigchat1024",
            "used_answer_key": True,
            "heads": [[li, hi] for li, hi in heads],
            "n_trainable": sum(int(p.numel()) for p in sp_obj["params"]),
            "mu": mu,
            "lambda_kl": 0.0,
            "fisher_set": fisher_set_tag,
            "kfac_mc_seed": kfac_mc_seed,
            "custom_grad_hooks": False,
            "n_pool": n_tr,
            "eff_bs": gp_mod.GRAD_ACCUM * gp_mod.LOOKUP_MB,
            "delta_l2": round(dl2, 6),
            "per_head_l2": per_head_l2,
            "per_head_fpen": per_head_fpen,
            "final_fisher_pen_all": float(f"{fpen_post:.6e}"),
            "peak_vram_gb": round(pv, 2),
            "elapsed_train_sec": round(time.time() - ta, 2),
            "history": list(hist_so_far),
        }
        old_s2.atomic_torch_save(
            path_out,
            {"dq": dq_out, "heads": [[li, hi] for li, hi in heads], "q_heads": [[li, hi] for li, hi in heads], "meta_json": json.dumps(tm)},
        )
        return tm

    with old_s2.sparse_gemma_patch_any_hd(lm, list(heads), dev) as sp:
        n_trainable = sum(int(p.numel()) for p in sp["params"])
        assert n_trainable == v0935.head_param_count_gemma(heads) == expected_n_params, (n_trainable, expected_n_params, heads)

        # Step-0 zero-delta invariance check
        with torch.inference_mode():
            tb, tab = gp_mod.make_padded_batch(tr_ids[:2], PAD_ID, dev)
            sp["enabled"] = False
            h0 = lm(input_ids=tb, attention_mask=tab, use_cache=False).last_hidden_state
            sp["enabled"] = True
            h1 = lm(input_ids=tb, attention_mask=tab, use_cache=False).last_hidden_state
            assert float((h1 - h0).abs().max().item()) == 0.0
            del tb, tab, h0, h1

        opt = torch.optim.AdamW(sp["params"], lr=gp_mod.LR, weight_decay=gp_mod.WEIGHT_DECAY)
        hist: list[dict[str, Any]] = []

        for step in range(1, steps + 1):
            cur_lr = w2_mod.cosine_lr_at_step(step, steps)
            for pg in opt.param_groups:
                pg["lr"] = cur_lr

            opt.zero_grad(set_to_none=True)
            s_ce = 0.0
            for _ga in range(gp_mod.GRAD_ACCUM):
                if lk_ptr + gp_mod.LOOKUP_MB > n_tr:
                    lk_perm = rng.permutation(n_tr)
                    lk_ptr = 0
                bi_idx = lk_perm[lk_ptr : lk_ptr + gp_mod.LOOKUP_MB].tolist()
                lk_ptr += gp_mod.LOOKUP_MB
                seqs_l = [tr_ids[g] for g in bi_idx]
                inp_l, att_l = gp_mod.make_padded_batch(seqs_l, PAD_ID, dev)
                lp_l = torch.tensor([len(s) - 1 for s in seqs_l], dtype=torch.long, device=dev)
                ans_t = torch.tensor([tr_ans[g] for g in bi_idx], dtype=torch.long, device=dev)

                sp["enabled"] = True
                hs_l = lm(input_ids=inp_l, attention_mask=att_l, use_cache=False).last_hidden_state
                h_r = hs_l[torch.arange(gp_mod.LOOKUP_MB, device=dev), lp_l, :]
                lg_r = gp_mod.apply_softcap(F.linear(h_r.to(W_lm.dtype), W_lm).float(), softcap)
                l_ce = F.cross_entropy(lg_r, ans_t)
                s_ce += float(l_ce.item()) / float(gp_mod.GRAD_ACCUM)
                (l_ce / float(gp_mod.GRAD_ACCUM)).backward()
                del inp_l, att_l, lp_l, ans_t, hs_l, h_r, lg_r, l_ce

            # Strict SUM over all heads (never averaged per head!)
            fpen = torch.zeros((), dtype=torch.float32, device=dev)
            for lh in heads:
                fpen = fpen + tb_mod.fisher_quad_penalty(sp["dq"][lh], G_gpu[lh], A_gpu[lh[0]])
            fpen_val = float(fpen.item())
            if mu > 0.0:
                (mu * fpen).backward()
            del fpen

            gnorm = float(torch.nn.utils.clip_grad_norm_(sp["params"], gp_mod.GRAD_CLIP).item())
            assert math.isfinite(s_ce) and math.isfinite(fpen_val) and math.isfinite(gnorm)
            opt.step()

            if step in monitor_steps:
                with torch.no_grad():
                    snap_cpu = {lh: sp["dq"][lh].detach().to(dtype=torch.float32).cpu().clone() for lh in heads}
                    cur_l2 = math.sqrt(sum(float((v * v).sum().item()) for v in snap_cpu.values()))
                    post_fp = sum(
                        float(tb_mod.fisher_quad_penalty(sp["dq"][lh].detach().to(dtype=torch.float32), G_gpu[lh], A_gpu[lh[0]]).item())
                        for lh in heads
                    )
                mon_dqs[step] = snap_cpu
                mon_train_stats[step] = {
                    "lr": round(cur_lr, 8),
                    "loss_ce": round(s_ce, 5),
                    "delta_l2": round(cur_l2, 6),
                    "w3_kfac_pen_post": float(f"{post_fp:.6e}"),
                }

            if step in (1, 100, 250, 400, early_step, 700, 900, steps):
                with torch.no_grad():
                    cur_l2 = math.sqrt(sum(float((p * p).sum().item()) for p in sp["params"]))
                peak_vram_gb = max(peak_vram_gb, torch.cuda.max_memory_allocated(dev) / (1024.0 ** 3))
                hist.append({
                    "step": step,
                    "lr": round(cur_lr, 7),
                    "loss_ce": round(s_ce, 5),
                    "fisher_pen_all": float(f"{fpen_val:.6e}"),
                    "mu_times_fpen": round(mu * fpen_val, 5),
                    "grad_norm": round(gnorm, 4),
                    "delta_l2": round(cur_l2, 5),
                })
                print(
                    f"    [step {step:4d}/{steps}] lr={cur_lr:.2e} ce={s_ce:.4f} fpen={fpen_val:.3e} "
                    f"mu*fp={mu * fpen_val:.4f} gnorm={gnorm:.3f} ||dW||={cur_l2:.4f}",
                    flush=True,
                )
            if step == early_step:
                early_meta = _snapshot_dq_to_disk(early_step, sp, delta_early_path, hist)

        final_meta = _snapshot_dq_to_disk(steps, sp, delta_final_path, hist)

    del A_gpu, G_gpu
    old_s2.restore_q_weights_any_hd(lm, orig_snap)
    assert old_s2.verify_untargeted_rows_exact_any_hd(lm, orig_snap, [])["untargeted_q_o_and_donor_k_exact_match"] is True
    gc.collect()
    torch.cuda.empty_cache()
    return early_meta, final_meta, mon_dqs, mon_train_stats


def classify_item_w3_and_score_referee(
    w3_weak8_hits_1000: int,
    w3_weak8_n_1000: int,
    w3_n_missed_cost_bars_1000: int,
    w3_t12_hits_1000: int,
    w3_t12_n_1000: int,
    w3_chat50_kl_1000_unrounded: float,
    mon_kl_500_unrounded: float,
    mon_kl_1000_unrounded: float,
    mon_kl_500_seeds: list[float],
    mon_kl_1000_seeds: list[float],
    w2_mon_ratio_1000_over_500: float,
    u6b_chat50_kl_unrounded: float = EXPECTED_U6B_CHAT50_KL_UNROUNDED,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Compute official 10:02 PT Item W3 labels + verbatim blind referee scorecard."""
    assert w3_weak8_n_1000 == 3840 and w3_t12_n_1000 == 960
    assert mon_kl_500_unrounded > 0.0 and u6b_chat50_kl_unrounded > 0.0

    w3_w8 = w3_weak8_hits_1000 / float(w3_weak8_n_1000)
    w3_t12 = w3_t12_hits_1000 / float(w3_t12_n_1000)
    c50_ratio_unrounded = w3_chat50_kl_1000_unrounded / u6b_chat50_kl_unrounded
    c50_ratio_vs_note = w3_chat50_kl_1000_unrounded / EXPECTED_U6B_CHAT50_KL_NOTE

    bar_w8 = bool(w3_weak8_hits_1000 * 100 >= 94 * w3_weak8_n_1000)
    bar_t12_note = bool(w3_t12 >= PASS_T12_MIN_NOTE)
    bar_t12_exact = bool(w3_t12_hits_1000 >= math.ceil(PASS_T12_MIN_EXACT * w3_t12_n_1000))
    bar_cost = bool(int(w3_n_missed_cost_bars_1000) == 0)
    bar_chat_unrounded = bool(c50_ratio_unrounded <= PASS_CHAT50_MULT)
    bar_chat_note = bool(c50_ratio_vs_note <= PASS_CHAT50_MULT)

    w3_pass = bool(bar_w8 and bar_t12_note and bar_cost and bar_chat_unrounded)
    w3_pass_strict_exact = bool(bar_w8 and bar_t12_exact and bar_cost and bar_chat_unrounded)

    mon_ratio_unrounded = mon_kl_1000_unrounded / mon_kl_500_unrounded
    seed_ratios = [b / a for a, b in zip(mon_kl_500_seeds, mon_kl_1000_seeds)]
    mon_mean_of_seed_ratios = float(np.mean(seed_ratios))
    w3_leak_closed = bool(mon_ratio_unrounded <= LEAK_CLOSED_MAX_RATIO)

    labels = {
        "W3_PASS": w3_pass,
        "W3_PASS_components": {
            "weak8_ge_0p94": bar_w8,
            "t12_ge_0p578333": bar_t12_note,
            "t12_ge_exact_w_minus_0p03": bar_t12_exact,
            "zero_missed_cost_bars": bar_cost,
            "chat50_kl_le_1p25x_u6b_unrounded": bar_chat_unrounded,
            "chat50_kl_le_1p25x_u6b_vs_note_4p3932e5": bar_chat_note,
        },
        "w3_pass_note_vs_exact_agree": bool(w3_pass == w3_pass_strict_exact),
        "chat50_unrounded_vs_note_agree": bool(bar_chat_unrounded == bar_chat_note),
        "W3_LEAK_CLOSED": w3_leak_closed,
        "inputs": {
            "w3_weak8_pri_hits_of_3840": int(w3_weak8_hits_1000),
            "w3_weak8_pri_unrounded": w3_w8,
            "w3_weak8_pri": round(w3_w8, 6),
            "n_missed_cost_bars": int(w3_n_missed_cost_bars_1000),
            "w3_t12_pri_hits_of_960": int(w3_t12_hits_1000),
            "w3_t12_pri_unrounded": w3_t12,
            "w3_t12_pri": round(w3_t12, 6),
            "t12_bar_note": PASS_T12_MIN_NOTE,
            "t12_bar_exact": PASS_T12_MIN_EXACT,
            "w3_chat50_kl_unrounded": w3_chat50_kl_1000_unrounded,
            "u6b_chat50_kl_unrounded": u6b_chat50_kl_unrounded,
            "chat50_kl_ratio_unrounded": c50_ratio_unrounded,
            "chat50_kl_ratio_vs_note_unrounded": c50_ratio_vs_note,
            "chat50_kl_ratio": round(c50_ratio_unrounded, 6),
            "monitor_kl_step500_unrounded": mon_kl_500_unrounded,
            "monitor_kl_step1000_unrounded": mon_kl_1000_unrounded,
            "monitor_ratio_1000_over_500_unrounded": mon_ratio_unrounded,
            "monitor_ratio_1000_over_500": round(mon_ratio_unrounded, 6),
            "monitor_ratio_seeds": [round(r, 6) for r in seed_ratios],
            "monitor_mean_of_seed_ratios": round(mon_mean_of_seed_ratios, 6),
            "w2_own_monitor_ratio_1000_over_500_comparison": round(w2_mon_ratio_1000_over_500, 6),
            "w2_own_monitor_ratio_1000_over_500_unrounded": w2_mon_ratio_1000_over_500,
        },
    }

    checks = {
        "W3-P1": {
            **REFEREE_PREDICTIONS_VERBATIM["W3-P1"],
            "predicted": True,
            "observed": w3_leak_closed,
            "match": bool(w3_leak_closed),
            "status": "HIT" if w3_leak_closed else "MISS",
        },
        "W3-P2": {
            **REFEREE_PREDICTIONS_VERBATIM["W3-P2"],
            "predicted": True,
            "observed": w3_pass,
            "match": bool(w3_pass),
            "status": "HIT" if w3_pass else "MISS",
        },
    }
    hits = sum(1 for c in checks.values() if c["match"])
    referee = {
        "status": "BLIND_BEFORE_PREREG_AND_RUN",
        "authority": "AUTHOR'S NOTE 2026-12-09 10:02 PT Item W3",
        "hits": hits,
        "scored": 2,
        "score_str": f"{hits}/2",
        "checks": checks,
    }
    return labels, referee


def _unit_test_item_w3() -> None:
    import torch

    # 1. Fixed step-0 probe delta + exact symmetric scale-matching + PSD preservation
    probe = build_fixed_step0_probe_delta(SEED_W3_PROBE)
    probe2 = build_fixed_step0_probe_delta(SEED_W3_PROBE)
    for lh in UNION6:
        assert torch.equal(probe[lh], probe2[lh])
    gen = torch.Generator().manual_seed(SEED_W3_UNIT)
    A_ref, A_raw = {}, {}
    for li in UNION6_LAYERS:
        m1 = torch.randn((1536, 16), generator=gen, dtype=torch.float64)
        m2 = torch.randn((1536, 16), generator=gen, dtype=torch.float64)
        A_ref[li] = m1 @ m1.t() + 0.1 * torch.eye(1536, dtype=torch.float64)
        A_raw[li] = 2.5 * (m2 @ m2.t()) + 0.3 * torch.eye(1536, dtype=torch.float64)
    G_ref, G_raw = {}, {}
    for lh in UNION6:
        hd = EXPECTED_HEAD_DIMS_U6[lh[0]]
        g1 = torch.randn((hd, 8), generator=gen, dtype=torch.float64)
        g2 = torch.randn((hd, 8), generator=gen, dtype=torch.float64)
        G_ref[lh] = g1 @ g1.t() + 0.05 * torch.eye(hd, dtype=torch.float64)
        G_raw[lh] = 0.7 * (g2 @ g2.t()) + 0.02 * torch.eye(hd, dtype=torch.float64)
    A_sc, G_sc, sm = scale_match_kfac_to_reference(A_raw, G_raw, A_ref, G_ref, probe)
    assert sm["scale_factor"] > 0.0 and sm["post_match_rel_err"] <= 1e-12
    p_ref, _ = kd_mod.eval_kfac_quad_union6(probe, A_ref, G_ref)
    p_sc, _ = kd_mod.eval_kfac_quad_union6(probe, A_sc, G_sc)
    assert abs(p_sc - p_ref) / p_ref <= 1e-12
    for lh in UNION6:
        ev = torch.linalg.eigvalsh(G_sc[lh])
        assert float(ev.min().item()) > 0.0

    # 2. Schedule parity with W2 + Argilla curated text extractor unit test
    assert abs(w2_mod.cosine_lr_at_step(1, 1000) - 1e-5) < 1e-12
    assert abs(w2_mod.cosine_lr_at_step(30, 1000) - 3e-4) < 1e-12
    assert abs(w2_mod.cosine_lr_at_step(1000, 1000) - 3e-5) < 1e-12
    assert _extract_argilla_curated_text({"value": ["  fixed  "], "status": ["submitted"]}, "old") == "fixed"
    assert _extract_argilla_curated_text({"value": ["draft"], "status": ["discarded"]}, "old") == "old"
    assert _extract_argilla_curated_text({"value": [""], "status": ["submitted"]}, "old_ctx") == ""

    # 3. Labels & referee boundary tests
    lb, rf = classify_item_w3_and_score_referee(
        3610, 3840, 0, 556, 960,
        EXPECTED_U6B_CHAT50_KL_UNROUNDED * 1.249,
        6.0e-5, 7.2e-5, [6.0e-5] * 3, [7.2e-5] * 3,
        EXPECTED_KD_R4_W2_RATIO_1000_OVER_500,
    )
    assert lb["W3_PASS"] is True and lb["W3_LEAK_CLOSED"] is True and rf["score_str"] == "2/2"
    lb_c, rf_c = classify_item_w3_and_score_referee(
        3635, 3840, 1, 600, 960,
        EXPECTED_U6B_CHAT50_KL_UNROUNDED * 1.10,
        6.0e-5, 7.6e-5, [6.0e-5] * 3, [7.6e-5] * 3,
        EXPECTED_KD_R4_W2_RATIO_1000_OVER_500,
    )
    assert lb_c["W3_PASS"] is False and lb_c["W3_LEAK_CLOSED"] is False and rf_c["score_str"] == "0/2"
    lb_d, rf_d = classify_item_w3_and_score_referee(
        3650, 3840, 0, 600, 960,
        EXPECTED_U6B_CHAT50_KL_UNROUNDED * 1.251,
        6.0e-5, 7.5e-5, [6.0e-5] * 3, [7.5e-5] * 3,
        EXPECTED_KD_R4_W2_RATIO_1000_OVER_500,
    )
    assert lb_d["W3_PASS"] is False and lb_d["W3_LEAK_CLOSED"] is True and rf_d["score_str"] == "1/2"
    lb_e, _ = classify_item_w3_and_score_referee(
        3609, 3840, 0, 600, 960,
        EXPECTED_U6B_CHAT50_KL_UNROUNDED * 1.0,
        6.0e-5, 6.0e-5, [6.0e-5] * 3, [6.0e-5] * 3,
        EXPECTED_KD_R4_W2_RATIO_1000_OVER_500,
    )
    assert lb_e["W3_PASS"] is False and lb_e["W3_PASS_components"]["weak8_ge_0p94"] is False
    lb_f, _ = classify_item_w3_and_score_referee(
        3650, 3840, 0, 555, 960,
        EXPECTED_U6B_CHAT50_KL_UNROUNDED * 1.0,
        6.0e-5, 6.0e-5, [6.0e-5] * 3, [6.0e-5] * 3,
        EXPECTED_KD_R4_W2_RATIO_1000_OVER_500,
    )
    assert lb_f["W3_PASS"] is False and lb_f["W3_PASS_components"]["t12_ge_0p578333"] is False

    # 4. Component weight sum == 1.0 + privacy firewall check + frozen 2016e50 log parser + no broken MODEL_ID attr
    assert abs(sum(R0_WEIGHTS.values()) - 1.0) <= 1e-15
    iw_mod._assert_no_privacy_leak(json.dumps({"ok": True, "labels": lb, "ref": rf}, allow_nan=False), "unit_ok")
    src_txt = Path(__file__).read_text(encoding="utf-8")
    assert ("MODEL_ID_" + "E2B_IT") not in src_txt, "Broken g1_mod attribute reference found!"
    fake_log_lines = [
        "  [93e324f1 PARITY OK] max_rel_diff=2.688e-08 | weights={'wt2': 0.323}",
        "  [W3 K-FAC READY] sha=ed05fb96c8a5 | pretrain diag W2@1000/W@500: 93e324f1=0.997x, W3_full=1.153x, W3_bigchat_only=1.721x",
    ]
    for idx, st in enumerate(MONITOR_STEPS, start=1):
        fake_log_lines.append(
            f"  [MON step {st:4d}] fresh_fp32_KL={idx * 1e-5:.4e} (seeds=[{idx:.1f}, {idx + 0.1:.2f}, {idx - 0.1:.2f}]e-5) | "
            f"||dW||={1.0 + 0.5 * idx:.3f} | w3_kfac={2.0e-4 / idx:.3e}"
        )
    pl = parse_frozen_2016e50_run_log("\n".join(fake_log_lines))
    assert abs(pl["r0_parity_max_rel_diff"] - 2.688e-8) <= 1e-15
    assert pl["kfac_sha_prefix"] == "ed05fb96c8a5" and pl["pretrain_w3_bigchat_only_ratio"] == 1.721
    assert abs(pl["monitor_steps"][500]["mean_kl_unrounded"] - 5e-5) <= 1e-12
    assert abs(pl["monitor_steps"][1000]["kl_seeds"][0] - 10e-5) <= 1e-12


def _load_and_verify_w2_kd_dolly(ans_arr: np.ndarray) -> dict[str, Any]:
    """Verify committed Item W2, Item KD, Dolly-15k, and KD fresh chat artifacts BEFORE GPU load."""
    v4 = SCRIPT_DIR.parent / "v4_reasoning_unlock"
    w2_rep_p = v4 / "exploratory_gemma4_e2b_it_item_w2_1000steps_report.json"
    kd_rep_p = v4 / "exploratory_gemma4_e2b_it_item_kd_drift_leak_report.json"
    assert old_s2.sha256_file(w2_rep_p) == EXPECTED_W2_REPORT_SHA
    assert old_s2.sha256_file(kd_rep_p) == EXPECTED_KD_REPORT_SHA

    w2_d = _w2_dir()
    w2_dp_500 = {s: w2_d / f"delta_UNION6_VARIED_W2_s{s}_step500.pt" for s in SEEDS_3}
    w2_dp_1000 = {s: w2_d / f"delta_UNION6_VARIED_W2_s{s}.pt" for s in SEEDS_3}
    w2_pr_500: dict[int, np.ndarray] = {}
    w2_pr_1000: dict[int, np.ndarray] = {}
    for s in SEEDS_3:
        assert old_s2.sha256_file(w2_dp_500[s]) == EXPECTED_W2_DELTA_SHAS_500[s]
        assert old_s2.sha256_file(w2_dp_1000[s]) == EXPECTED_W2_DELTA_SHAS_1000[s]
        itm_mod.assert_q_row_only(w2_dp_500[s], UNION6, EXPECTED_U6B_PARAMS)
        itm_mod.assert_q_row_only(w2_dp_1000[s], UNION6, EXPECTED_U6B_PARAMS)
        p5 = w2_d / f"preds_UNION6_VARIED_W2_s{s}_step500_pri.npy"
        p10 = w2_d / f"preds_UNION6_VARIED_W2_s{s}_pri.npy"
        assert old_s2.sha256_file(p5) == EXPECTED_W2_PREDS_PRI_SHAS_500[s]
        assert old_s2.sha256_file(p10) == EXPECTED_W2_PREDS_PRI_SHAS_1000[s]
        a5 = np.load(p5).astype(np.int64)
        a10 = np.load(p10).astype(np.int64)
        assert a5.shape == ans_arr.shape and a10.shape == ans_arr.shape
        w2_pr_500[s] = a5
        w2_pr_1000[s] = a10

    dolly_p = default_dolly_path()
    assert dolly_p.is_file() and old_s2.sha256_file(dolly_p) == EXPECTED_DOLLY_SHA
    kd_fresh_p = kd_mod.default_chat_held_prompts_path()
    assert kd_fresh_p.is_file() and old_s2.sha256_file(kd_fresh_p) == EXPECTED_KD_FRESH_FILE_SHA

    w2_rep = json.loads(w2_rep_p.read_text(encoding="utf-8"))
    kd_rep = json.loads(kd_rep_p.read_text(encoding="utf-8"))
    assert abs(float(kd_rep["rungs"]["R4_true_fp32_kl_fresh_chat"]["builds"]["W2@500"]["mean_unrounded"]) - EXPECTED_KD_R4_W2_500_MEAN) <= 1e-12
    assert abs(float(kd_rep["rungs"]["R4_true_fp32_kl_fresh_chat"]["builds"]["W2@1000"]["mean_unrounded"]) - EXPECTED_KD_R4_W2_1000_MEAN) <= 1e-12
    assert abs(float(w2_rep["step_1000_eval"]["chat50_fp32"]["mean_kl_unrounded"]) - EXPECTED_W2_CHAT50_S1000_UNROUNDED) <= 1e-12
    return {
        "w2_rep": w2_rep,
        "kd_rep": kd_rep,
        "w2_delta_paths_500": w2_dp_500,
        "w2_delta_paths_1000": w2_dp_1000,
        "w2_preds_pri_500": w2_pr_500,
        "w2_preds_pri_1000": w2_pr_1000,
        "dolly_path": dolly_p,
        "kd_fresh_path": kd_fresh_p,
    }


def _build_all_cpu_inputs(gtok: Any, qtok: Any) -> dict[str, Any]:
    """Shared deterministic CPU input builder & verifier for both self_test and run."""
    iw_mod.verify_w_pool_disjointness()
    v_items = abv_mod.generate_item_v_dataset(abv_mod.SEED_V_GEN, abv_mod.N_PER_CELL)
    v_p_sha = hashlib.sha256("\x00".join(x["raw_prompt"] for x in v_items).encode("utf-8")).hexdigest()
    v_a_sha = hashlib.sha256("".join(x["ans_str"] for x in v_items).encode("utf-8")).hexdigest()
    assert v_p_sha == iw_mod.EXPECTED_V_PROMPTS_SHA and v_a_sha == iw_mod.EXPECTED_V_ANSWERS_SHA
    cix, v_ref_keys, skeys = iw_mod._build_v_slice_idxs(v_items)

    assert g1_mod.format_spec_hashes() == g2s1_mod.EXPECTED_SPEC_HASHES
    records, slice_indices, all_cls, _ = g2s1_mod.build_g1_eval_records(gtok)
    raw_prompts = [gtok.decode(r["ids_raw"][1:], skip_special_tokens=False) for r in records]
    ans_arr = np.asarray([int(r["ans_tid"]) for r in records], dtype=np.int64)
    cmp_arr = np.asarray([int(r["comp_tid"]) for r in records], dtype=np.int64)
    mid_arr = np.asarray([int(r["mid_tid"]) if r["mid_tid"] is not None else -1 for r in records], dtype=np.int64)

    up_iw = iw_mod.validate_upstream_schemas(ans_arr, slice_indices, check_ext_psd=True)
    up_w = w2_mod._load_and_verify_w_artifacts(ans_arr, slice_indices, v_items)
    up_w3 = _load_and_verify_w2_kd_dolly(ans_arr)

    mix = v0935.build_training_mixes(qtok, gtok, raw_prompts)
    assert v0935.sha256_id_lists(mix["broad_ids"]) == iw_mod.EXPECTED_BROAD_MIX_SHA
    d10_tids = [int(x) for x in mix["d10_tids"]]
    abv_mod._verify_d10_tids(gtok, d10_tids)
    broad_raw = [gtok.decode(x[1:], skip_special_tokens=False) for x in mix["broad_ids"]]

    xs_ids, xs_tags, _ = tb_mod.build_fresh_xstruct_nontest(gtok, set(raw_prompts))
    assert len(set(xs_tags)) == 14 and len(xs_ids) == 1120 and v0935.sha256_id_lists(xs_ids) == iw_mod.EXPECTED_XSTRUCT_FULL_SHA
    xs_raw = [gtok.decode(x[1:], skip_special_tokens=False) for x in xs_ids]

    tr_ids, tr_ans, _w_raw_unused, w_mix_audit = iw_mod.build_item_w_training_mix(
        mix["broad_items"], mix["broad_ids"], [int(x) for x in mix["broad_ans"]],
        d10_tids, gtok, raw_prompts, xs_raw, v_items, w2_mod.SEED_W_GEN_REUSED,
    )
    assert w_mix_audit["w_ids_sha256"] == w2_mod.EXPECTED_W_MIX_IDS_SHA
    assert w_mix_audit["w_raw_prompts_sha256"] == w2_mod.EXPECTED_W_RAW_PROMPTS_SHA
    varied_raw = [gtok.decode(x[1:], skip_special_tokens=False) for x in tr_ids]

    chat50_ids, chat50_sha = c50_mod.build_chat50_prompt_ids(gtok)
    chat50_reqs = list(json.loads(v0935.default_chat50_path().read_text(encoding="utf-8"))["requests"])
    wt_fish, wt_hold, cf_prompts, ch_prompts, r0_pool_hashes = tb_mod.build_disjoint_wt2_and_chat_prompts(qtok, gtok, chat50_reqs)
    wt2_eval_raw, _ = w2_mod._build_wt2_chunks(gtok)

    kd_prompt_ids, kd_fresh_audit = kd_mod.build_fresh_chat_prompts_and_audit(
        up_w3["kd_fresh_path"], gtok, chat50_reqs, cf_prompts + ch_prompts, wt_fish, xs_ids, raw_prompts, v_items, broad_raw, varied_raw,
    )
    assert kd_fresh_audit["prompt_ids_sha256"] == EXPECTED_KD_FRESH_PROMPT_IDS_SHA
    kd_raw_txt = [str(json.loads(l)["user"]).strip() for l in up_w3["kd_fresh_path"].read_text(encoding="utf-8").splitlines() if l.strip()]

    r0_chat_txt = [gtok.decode(x, skip_special_tokens=True) for x in (cf_prompts + ch_prompts)]
    r0_wt2_txt = [gtok.decode(x, skip_special_tokens=True) for x in wt_fish]
    wt2_hold_txt = [gtok.decode(x, skip_special_tokens=True) for x in wt_hold]
    wt2_eval_txt = [gtok.decode(x, skip_special_tokens=True) for x in wt2_eval_raw]
    v_raw_txt = [str(it["raw_prompt"]) for it in v_items]
    forbid_for_dolly = {
        "chat50": chat50_reqs,
        "kd_fresh_100": kd_raw_txt,
        "r0_chat_pool": r0_chat_txt,
        "r0_wt2_pool": r0_wt2_txt,
        "wt2_holdback": wt2_hold_txt,
        "wt2_eval": wt2_eval_txt,
        "xstruct_14cell": xs_raw,
        "eval_synthetic": raw_prompts,
        "item_v": v_raw_txt,
        "broad_9600": broad_raw,
        "varied_w_9600": varied_raw,
    }
    forbid_ids_for_dolly = {"chat50": chat50_ids, "r0_chat_96": cf_prompts + ch_prompts, "kd_fresh_100": kd_prompt_ids}
    dolly_prompt_ids, dolly_audit = build_dolly_w3_chat_pool_and_audit(
        gtok, up_w3["dolly_path"], forbid_for_dolly, forbid_ids_for_dolly, N_CHAT_PER_CAT, SEED_W3_DOLLY_PICK,
    )
    assert len(dolly_prompt_ids) == N_CHAT_W3 == 1024

    return {
        "v_items": v_items,
        "cix": cix,
        "v_ref_keys": v_ref_keys,
        "skeys": skeys,
        "records": records,
        "slice_indices": slice_indices,
        "all_cls": all_cls,
        "raw_prompts": raw_prompts,
        "ans_arr": ans_arr,
        "cmp_arr": cmp_arr,
        "mid_arr": mid_arr,
        "d10_tids": d10_tids,
        "up_iw": up_iw,
        "up_w": up_w,
        "up_w3": up_w3,
        "xs_ids": xs_ids,
        "tr_ids": tr_ids,
        "tr_ans": tr_ans,
        "chat50_ids": chat50_ids,
        "chat50_sha": chat50_sha,
        "chat50_reqs": chat50_reqs,
        "wt_fish": wt_fish,
        "cf_prompts": cf_prompts,
        "r0_pool_hashes": r0_pool_hashes,
        "kd_prompt_ids": kd_prompt_ids,
        "kd_fresh_audit": kd_fresh_audit,
        "dolly_prompt_ids": dolly_prompt_ids,
        "dolly_audit": dolly_audit,
    }


def mode_self_test() -> None:
    from transformers import AutoTokenizer

    _unit_test_item_w3()
    snap_it = Path.home() / ".cache/huggingface/hub/models--google--gemma-4-E2B-it/snapshots" / REV_E2B_IT
    gtok = AutoTokenizer.from_pretrained(str(snap_it), local_files_only=True)
    qtok = AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B-Base", local_files_only=True)
    assert int(gtok.bos_token_id) == BOS_ID and int(gtok.pad_token_id) == PAD_ID

    inp = _build_all_cpu_inputs(gtok, qtok)
    si_keys = set(inp["slice_indices"].keys())
    for req_k in (
        *v0935.WEAK_8_CELLS,
        *TABLE_2_CELLS,
        "scope_V1:py_nocmt",
        "c2:alias_chain:A",
        "c2:alias_chain:B",
        "c2:func_arg_binding:A",
        "c2:func_arg_binding:B",
    ):
        assert req_k in si_keys, f"Missing required slice_indices key: {req_k}"
    A93, G93 = w2_mod._load_ext_kfac_maps(inp["up_iw"]["ext_kp"])
    assert set(A93.keys()) == set(UNION6_LAYERS) and set(G93.keys()) == set(UNION6)
    da = inp["dolly_audit"]
    print(
        f"SELF_TEST_OK: Item W3 unit tests, 15/15 upstream deltas & 9/9 .npy verified, "
        f"W mix 3ce2ef4c, KD fresh a131916f, Dolly-15k {da['n_prompts']} prompts "
        f"(8x128, sha={da['prompt_ids_sha256'][:12]}, 0 exact/12g/tok overlap), 93e324f1 PSD OK."
    )


def mode_run(args: argparse.Namespace) -> None:
    import torch
    from transformers import AutoTokenizer

    t0 = time.time()
    assert platform.system() == "Linux", "HARD_BLOCK: runs on Linux CUDA host!"
    assert torch.cuda.is_available()
    assert REV_E2B_IT == EXPECTED_REV_E2B_IT
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")

    rep_path = Path(args.report_path) if args.report_path else default_report_path()
    assert "paper" not in rep_path.resolve().parts, "HARD_BLOCK: zero paper/ writes allowed!"
    rep_path.parent.mkdir(parents=True, exist_ok=True)
    out_dir = default_out_dir()
    out_dir.mkdir(parents=True, exist_ok=True)

    _unit_test_item_w3()
    snap_it = Path.home() / ".cache/huggingface/hub/models--google--gemma-4-E2B-it/snapshots" / REV_E2B_IT
    gtok = AutoTokenizer.from_pretrained(str(snap_it), local_files_only=True)
    qtok = AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B-Base", local_files_only=True)
    assert int(gtok.bos_token_id) == BOS_ID and int(gtok.pad_token_id) == PAD_ID

    # ==== PHASE 0: CPU datasets, disjointness audits & frozen baselines ====
    print("[PHASE 0] Building W mix (3ce2ef4c), R0 pools, KD fresh pool (100), Dolly-15k pool (1,024), & eval sets...", flush=True)
    inp = _build_all_cpu_inputs(gtok, qtok)
    v_items = inp["v_items"]
    cix = inp["cix"]
    v_ref_keys = inp["v_ref_keys"]
    skeys = inp["skeys"]
    records = inp["records"]
    slice_indices = inp["slice_indices"]
    all_cls = inp["all_cls"]
    raw_prompts = inp["raw_prompts"]
    ans_arr = inp["ans_arr"]
    cmp_arr = inp["cmp_arr"]
    mid_arr = inp["mid_arr"]
    d10_tids = inp["d10_tids"]
    d10_set = set(d10_tids)
    tid_to_digit = {tid: str(d) for d, tid in enumerate(d10_tids)}
    up_iw = inp["up_iw"]
    up_w = inp["up_w"]
    up_w3 = inp["up_w3"]
    xs_ids = inp["xs_ids"]
    tr_ids = inp["tr_ids"]
    tr_ans = inp["tr_ans"]
    chat50_ids = inp["chat50_ids"]
    chat50_sha = inp["chat50_sha"]
    chat50_reqs = inp["chat50_reqs"]
    wt_fish = inp["wt_fish"]
    cf_prompts = inp["cf_prompts"]
    r0_pool_hashes = inp["r0_pool_hashes"]
    kd_prompt_ids = inp["kd_prompt_ids"]
    kd_fresh_audit = inp["kd_fresh_audit"]
    dolly_prompt_ids = inp["dolly_prompt_ids"]
    dolly_audit = inp["dolly_audit"]
    del inp

    pri_ids = [r["ids_pri"] for r in records]
    raw_ids = [r["ids_raw"] for r in records]
    free_ids = [r["ids_fre"] for r in records]
    qn_ids = [s0b_mod.encode_q_near(gtok, rp) for rp in raw_prompts]

    chat_rec = up_iw["chat_rec"]
    v_rep = up_iw["v_rep"]
    unt_pri = chat_rec["forms"]["primary"]
    u_wt2_bos = float(chat_rec["wt2_bos_nll"])
    u_wt2_raw = float(chat_rec["wt2_raw_nll"])
    t1_p0 = up_iw["t1_p0"]
    u6b_delta_paths = up_iw["u6b_delta_paths"]
    m2_delta_paths = up_iw["m2_delta_paths"]
    u6b_preds_pri = up_iw["u6b_preds_pri"]
    ext_kp = up_iw["ext_kp"]
    w_rep = up_w["w_rep"]
    w_delta_paths = up_w["w_delta_paths"]
    w_preds_pri = up_w["w_preds_pri"]
    w2_delta_paths_500 = up_w3["w2_delta_paths_500"]
    w2_delta_paths_1000 = up_w3["w2_delta_paths_1000"]
    w2_preds_pri_500 = up_w3["w2_preds_pri_500"]
    w2_preds_pri_1000 = up_w3["w2_preds_pri_1000"]
    del up_iw, up_w, up_w3

    aux = v0935.build_g1h_metas_and_e2_tables(gtok, records, slice_indices, raw_prompts)
    _, base_cls_map = v0935.summarize_g1h_for_preds(t1_p0, slice_indices, aux["g1h_metas"], gtok, None)

    v_pri = [g1_mod.encode_primary(gtok, it["raw_prompt"]) for it in v_items]
    v_raw = [g1_mod.encode_raw(gtok, it["raw_prompt"]) for it in v_items]
    v_ans = np.asarray([d10_tids[int(it["ans_str"])] for it in v_items], dtype=np.int64)
    v_cmp = np.asarray([d10_tids[int(it["comp_str"])] for it in v_items], dtype=np.int64)

    dd = gp_mod.default_data_dir()
    _, kl_dv_raw, kl_dv_tpl, _ = old_s2.build_mixed_kl_pool(
        dd / "live_sync_frames_pack.npz", qtok, gtok,
        gp_mod.KL_POOL_TRAIN_N, gp_mod.KL_DEV_N, gp_mod.KL_MAX_LEN,
        gp_mod.SEED_KL_SAMPLE, v0935.SEED_KL_SPLIT, chat50_reqs,
    )
    del qtok
    wt2_raw, wt2_bos = w2_mod._build_wt2_chunks(gtok)

    A93_cpu, G93_cpu = w2_mod._load_ext_kfac_maps(ext_kp)
    A93_f64 = {li: A93_cpu[li].to(torch.float64) for li in UNION6_LAYERS}
    G93_f64 = {lh: G93_cpu[lh].to(torch.float64) for lh in UNION6}
    del A93_cpu, G93_cpu

    # Preload saved reference deltas for pre-training W3 K-FAC diagnostic & KD R4 monitor parity
    ref_deltas: dict[str, dict[int, dict[tuple[int, int], Any]]] = {}
    for bnm, dmap in (
        ("U6B@500", u6b_delta_paths),
        ("W@500", w_delta_paths),
        ("W2@500", w2_delta_paths_500),
        ("W2@1000", w2_delta_paths_1000),
    ):
        ref_deltas[bnm] = {}
        for s in SEEDS_3:
            dq_s, _, _ = d0_mod.load_delta_dq(dmap[s])
            ref_deltas[bnm][s] = dq_s

    is_complete_frozen = (args.mode == "complete_frozen")
    w3_kfac_p = out_dir / "kfac_w3_bigchat_1024_union6.pt"
    log_2016e50_p = out_dir / "item_w3_run_2016e50.log"
    parsed_log_2016e50: dict[str, Any] | None = None

    recs_500: list[dict[str, Any]] = []
    recs_1000: list[dict[str, Any]] = []
    dp_500: dict[int, Path] = {}
    dp_1000: dict[int, Path] = {}
    sha_500: dict[str, str] = {}
    sha_1000: dict[str, str] = {}
    preds_500: dict[int, np.ndarray] = {}
    preds_1000: dict[int, np.ndarray] = {}
    monitor_dqs: dict[int, dict[int, dict[tuple[int, int], Any]]] = {}
    monitor_train_stats: dict[int, dict[int, dict[str, float]]] = {}

    if is_complete_frozen:
        # ==== ZERO-RETRAINING COMPLETION: verify ALL 20 frozen 2016e50 artifacts before loading GPU ====
        print("[COMPLETE_FROZEN] Verifying all 20 frozen 2016e50 artifacts by SHA-256 (0 retraining)...", flush=True)
        assert w3_kfac_p.is_file() and old_s2.sha256_file(w3_kfac_p) == FROZEN_2016E50_KFAC_SHA
        assert log_2016e50_p.is_file() and old_s2.sha256_file(log_2016e50_p) == FROZEN_2016E50_LOG_SHA
        parsed_log_2016e50 = parse_frozen_2016e50_run_log(log_2016e50_p.read_text(encoding="utf-8"))
        assert FROZEN_2016E50_KFAC_SHA.startswith(parsed_log_2016e50["kfac_sha_prefix"])
        w3_kfac_sha = FROZEN_2016E50_KFAC_SHA
        max_rel_93 = float(parsed_log_2016e50["r0_parity_max_rel_diff"])

        kf_obj = torch.load(w3_kfac_p, map_location="cpu", weights_only=True)
        A_w3_f64 = {li: kf_obj["A_all"][str(li)].to(torch.float64) for li in UNION6_LAYERS}
        G_w3_f64 = {(l, h): kf_obj["G_all"][f"{l}:{h}"].to(torch.float64) for l, h in UNION6}
        kf_meta = json.loads(kf_obj["meta_json"])
        scale_meta = dict(kf_meta["scale_match"])
        dolly_audit_saved = dict(kf_meta["dolly_audit"])
        assert dolly_audit_saved["prompt_ids_sha256"] == dolly_audit["prompt_ids_sha256"]
        assert dolly_audit_saved["selected_row_indices_sha256"] == dolly_audit["selected_row_indices_sha256"]
        dolly_audit = dolly_audit_saved
        del kf_obj, kf_meta

        # Verify loaded W3 K-FAC matches 93e324f1 on the fixed step-0 probe delta (within float32 save precision)
        probe_dq = build_fixed_step0_probe_delta(SEED_W3_PROBE)
        p_ref_chk, _ = kd_mod.eval_kfac_quad_union6(probe_dq, A93_f64, G93_f64)
        p_w3_chk, _ = kd_mod.eval_kfac_quad_union6(probe_dq, A_w3_f64, G_w3_f64)
        assert abs(p_w3_chk - p_ref_chk) / max(abs(p_ref_chk), 1e-15) <= 1e-6, (p_ref_chk, p_w3_chk)
        del probe_dq

        kfac_psd_w3 = {"A": {}, "G": {}}
        for li in UNION6_LAYERS:
            kfac_psd_w3["A"][f"L{li}"] = iw_mod.psd_audit_matrix(A_w3_f64[li])
        for l, h in UNION6:
            kfac_psd_w3["G"][f"L{l}H{h}"] = iw_mod.psd_audit_matrix(G_w3_f64[(l, h)])

        pretrain_diag = {"w3_full_kfac": {}, "r0_93e324f1_ref": {}}
        for bnm in ("U6B@500", "W@500", "W2@500", "W2@1000"):
            v_w3 = [kd_mod.eval_kfac_quad_union6(ref_deltas[bnm][s], A_w3_f64, G_w3_f64)[0] for s in SEEDS_3]
            v_93 = [kd_mod.eval_kfac_quad_union6(ref_deltas[bnm][s], A93_f64, G93_f64)[0] for s in SEEDS_3]
            pretrain_diag["w3_full_kfac"][bnm] = {"mean": float(f"{np.mean(v_w3):.8e}"), "mean_unrounded": float(np.mean(v_w3)), "seeds": v_w3}
            pretrain_diag["r0_93e324f1_ref"][bnm] = {"mean": float(f"{np.mean(v_93):.8e}"), "mean_unrounded": float(np.mean(v_93)), "seeds": v_93}
        for k in ("w3_full_kfac", "r0_93e324f1_ref"):
            pretrain_diag[k]["ratio_W2_1000_over_W_500"] = round(
                pretrain_diag[k]["W2@1000"]["mean_unrounded"] / pretrain_diag[k]["W@500"]["mean_unrounded"], 6
            )
            pretrain_diag[k]["ratio_W2_1000_over_W2_500"] = round(
                pretrain_diag[k]["W2@1000"]["mean_unrounded"] / pretrain_diag[k]["W2@500"]["mean_unrounded"], 6
            )
        assert abs(round(pretrain_diag["r0_93e324f1_ref"]["ratio_W2_1000_over_W_500"], 3) - parsed_log_2016e50["pretrain_93_ratio"]) <= 1e-3
        assert abs(round(pretrain_diag["w3_full_kfac"]["ratio_W2_1000_over_W_500"], 3) - parsed_log_2016e50["pretrain_w3_full_ratio"]) <= 1e-3
        pretrain_diag["w3_bigchat_part_only"] = {
            "ratio_W2_1000_over_W_500": parsed_log_2016e50["pretrain_w3_bigchat_only_ratio"],
            "source": "parsed_from_sha_pinned_2016e50_run_log",
        }

        w8_ix_chk = np.concatenate([np.asarray(slice_indices[c], dtype=np.int64) for c in v0935.WEAK_8_CELLS])
        for s in SEEDS_3:
            an = f"{GROUP_NAME}_s{s}"
            p5 = out_dir / f"delta_{an}_step500.pt"
            p10 = out_dir / f"delta_{an}.pt"
            pr5_p = out_dir / f"preds_{an}_step500_pri.npy"
            pr10_p = out_dir / f"preds_{an}_pri.npy"
            ev5_p = out_dir / f"eval_{an}_step500.json"
            ev10_p = out_dir / f"eval_{an}.json"
            assert old_s2.sha256_file(p5) == FROZEN_2016E50_DELTA_SHAS_500[s]
            assert old_s2.sha256_file(p10) == FROZEN_2016E50_DELTA_SHAS_1000[s]
            assert old_s2.sha256_file(pr5_p) == FROZEN_2016E50_PREDS_SHAS_500[s]
            assert old_s2.sha256_file(pr10_p) == FROZEN_2016E50_PREDS_SHAS_1000[s]
            assert old_s2.sha256_file(ev5_p) == FROZEN_2016E50_EVAL_SHAS_500[s]
            assert old_s2.sha256_file(ev10_p) == FROZEN_2016E50_EVAL_SHAS_1000[s]
            itm_mod.assert_q_row_only(p5, UNION6, EXPECTED_U6B_PARAMS)
            itm_mod.assert_q_row_only(p10, UNION6, EXPECTED_U6B_PARAMS)

            dp_500[s], dp_1000[s] = p5, p10
            sha_500[f"s{s}"] = FROZEN_2016E50_DELTA_SHAS_500[s]
            sha_1000[f"s{s}"] = FROZEN_2016E50_DELTA_SHAS_1000[s]
            pr5 = np.load(pr5_p).astype(np.int64)
            pr10 = np.load(pr10_p).astype(np.int64)
            assert pr5.shape == ans_arr.shape and pr10.shape == ans_arr.shape
            r5 = json.loads(ev5_p.read_text(encoding="utf-8"))
            r10 = json.loads(ev10_p.read_text(encoding="utf-8"))
            assert r5["delta_sha256"] == FROZEN_2016E50_DELTA_SHAS_500[s]
            assert r10["delta_sha256"] == FROZEN_2016E50_DELTA_SHAS_1000[s]
            assert abs(float((pr5[w8_ix_chk] == ans_arr[w8_ix_chk]).mean()) - float(v0935.compute_aggregates(r5["forms"]["primary"])["WEAK_8"])) <= 1e-5
            assert abs(float((pr10[w8_ix_chk] == ans_arr[w8_ix_chk]).mean()) - float(v0935.compute_aggregates(r10["forms"]["primary"])["WEAK_8"])) <= 1e-5

            dq5, _, _ = d0_mod.load_delta_dq(p5)
            dq10, _, _ = d0_mod.load_delta_dq(p10)
            fp5_live, _ = kd_mod.eval_kfac_quad_union6(dq5, A_w3_f64, G_w3_f64)
            fp10_live, _ = kd_mod.eval_kfac_quad_union6(dq10, A_w3_f64, G_w3_f64)
            assert abs(fp5_live - float(r5["train_meta"]["final_fisher_pen_all"])) / max(fp5_live, 1e-12) <= 1e-4
            assert abs(fp10_live - float(r10["train_meta"]["final_fisher_pen_all"])) / max(fp10_live, 1e-12) <= 1e-4

            monitor_dqs[s] = {500: dq5, 1000: dq10}
            hist_by_step = {int(h["step"]): h for h in r10["train_meta"]["history"]}
            mstat_s: dict[int, dict[str, float]] = {}
            for hst in (100, 400, 500, 700, 900, 1000):
                if hst in hist_by_step:
                    hb = hist_by_step[hst]
                    mstat_s[hst] = {
                        "lr": float(hb["lr"]),
                        "loss_ce": float(hb["loss_ce"]),
                        "delta_l2": float(r5["train_meta"]["delta_l2"]) if hst == 500 else (float(r10["train_meta"]["delta_l2"]) if hst == 1000 else float(hb["delta_l2"])),
                        "w3_kfac_pen_post": float(r5["train_meta"]["final_fisher_pen_all"]) if hst == 500 else (float(r10["train_meta"]["final_fisher_pen_all"]) if hst == 1000 else float(hb["fisher_pen_all"])),
                    }
            monitor_train_stats[s] = mstat_s
            recs_500.append(r5)
            recs_1000.append(r10)
            preds_500[s] = pr5
            preds_1000[s] = pr10
        del A_w3_f64, G_w3_f64, A93_f64, G93_f64, w8_ix_chk
        print("  [COMPLETE_FROZEN OK] All 20 frozen 2016e50 SHAs, Q-row-only, K-FAC scale-match, & synth parity verified.", flush=True)

        # Load Gemma-4-E2B-it ONLY for Item V, fp32 chat50 KL+id48, and live fp32 KD fresh monitor (W2 & frozen W3@500/1000)
        print(f"[PHASE 1 (COMPLETE_FROZEN)] Loading google/gemma-4-E2B-it@{REV_E2B_IT[:12]} (bf16, TF32=False)...", flush=True)
        model, lm, _layers, _norm, lm_head, softcap = gc_mod.load_base_model(snap_it, "gemma4")
        for p in model.parameters():
            p.requires_grad_(False)
        del p
        model.eval()
        gp_mod.set_gemma_attn_impl(model, "sdpa")
        assert torch.backends.cuda.matmul.allow_tf32 is False and torch.backends.cudnn.allow_tf32 is False
        dev = lm_head.weight.device
        W_lm = lm_head.weight.detach()
        W_f32_cpu_saved = W_lm.detach().cpu().to(torch.float32).clone()
        sc_val = float(softcap)
        assert abs(sc_val - 30.0) < 1e-6
        orig_snap = old_s2.snapshot_q_weights_any_hd(lm, UNION6_LAYERS)

        fr_tks, _, fr_cuts = s0_mod.batch_greedy_with_cutoff(model, gtok, kd_prompt_ids, CHAT_W3_MAX_NEW, 32, dev)
        fr_full = [p + r for p, r in zip(kd_prompt_ids, fr_tks)]
        fr_plens = [len(p) for p in kd_prompt_ids]
        fr_full_sha = v0935.sha256_id_lists(fr_full)
        assert fr_full_sha == EXPECTED_KD_FRESH_FULL_SEQS_SHA, (fr_full_sha, EXPECTED_KD_FRESH_FULL_SEQS_SHA)
        kd_fresh_audit["full_seqs_sha256"] = fr_full_sha
        kd_fresh_audit["n_hit_max_new_48"] = int(sum(1 for x in fr_cuts if x))
        kd_fresh_audit["reply_len_mean"] = round(float(np.mean([len(r) for r in fr_tks])), 2)
        del fr_tks, fr_cuts

        gp_mod.set_gemma_attn_impl(model, "eager")
        b15_f = tb_mod.cache_full_seq_prefix(lm, fr_full, START_LAYER, dev, batch_size=10)
        pos_fresh, n_pos_f = kd_mod._select_pos_lists_for_blocks(b15_f, "fresh_chat", fr_plens)
        assert n_pos_f == EXPECTED_KD_FRESH_N_POS, (n_pos_f, EXPECTED_KD_FRESH_N_POS)
        kd_fresh_audit["n_positions"] = int(n_pos_f)
        del xs_ids, wt_fish, cf_prompts, kd_prompt_ids, fr_full, fr_plens, dolly_prompt_ids
        del tr_ids, tr_ans, wt2_bos, wt2_raw, pri_ids, raw_ids, free_ids, qn_ids, kl_dv_raw, kl_dv_tpl

        gp_mod.set_gemma_attn_impl(model, "sdpa")
        cc_0, ref_chat_cache = g2s1_mod.eval_chat_cost_50(model, lm, W_lm, softcap, gtok, chat50_ids, dev, None)
        assert cc_0["replies_sha256"] == chat_rec["chat_cost_50"]["replies_sha256"]
        gc.collect()
        torch.cuda.empty_cache()
    else:
        # ==== PHASE 1: Load Gemma-4-E2B-it, generate replies, rebuild W3 big-chat K-FAC & scale-match ====
        print(f"[PHASE 1] Loading google/gemma-4-E2B-it@{REV_E2B_IT[:12]} (bf16, TF32=False), generating replies & building W3 K-FAC (1,024 Dolly prompts)...", flush=True)
        model, lm, _layers, _norm, lm_head, softcap = gc_mod.load_base_model(snap_it, "gemma4")
        for p in model.parameters():
            p.requires_grad_(False)
        del p
        model.eval()
        gp_mod.set_gemma_attn_impl(model, "sdpa")
        assert torch.backends.cuda.matmul.allow_tf32 is False and torch.backends.cudnn.allow_tf32 is False
        dev = lm_head.weight.device
        W_lm = lm_head.weight.detach()
        W_f32_cpu_saved = W_lm.detach().cpu().to(torch.float32).clone()
        sc_val = float(softcap)
        assert abs(sc_val - 30.0) < 1e-6
        orig_snap = old_s2.snapshot_q_weights_any_hd(lm, UNION6_LAYERS)

        # 1a. Greedy 48-token replies for R0 chat (64), KD fresh pool (100), and Dolly-15k W3 pool (1,024)
        cf_tks, _, _ = s0_mod.batch_greedy_with_cutoff(model, gtok, cf_prompts, int(tb_mod.CHAT_FISHER_MAX_NEW), 32, dev)
        cf_full = [p + r for p, r in zip(cf_prompts, cf_tks)]
        cf_plens = [len(p) for p in cf_prompts]
        del cf_tks

        fr_tks, _, fr_cuts = s0_mod.batch_greedy_with_cutoff(model, gtok, kd_prompt_ids, CHAT_W3_MAX_NEW, 32, dev)
        fr_full = [p + r for p, r in zip(kd_prompt_ids, fr_tks)]
        fr_plens = [len(p) for p in kd_prompt_ids]
        fr_full_sha = v0935.sha256_id_lists(fr_full)
        assert fr_full_sha == EXPECTED_KD_FRESH_FULL_SEQS_SHA, (fr_full_sha, EXPECTED_KD_FRESH_FULL_SEQS_SHA)
        kd_fresh_audit["full_seqs_sha256"] = fr_full_sha
        kd_fresh_audit["n_hit_max_new_48"] = int(sum(1 for x in fr_cuts if x))
        kd_fresh_audit["reply_len_mean"] = round(float(np.mean([len(r) for r in fr_tks])), 2)
        del fr_tks, fr_cuts

        t_gen_d = time.time()
        dolly_tks, _, dolly_cuts = s0_mod.batch_greedy_with_cutoff(model, gtok, dolly_prompt_ids, CHAT_W3_MAX_NEW, 32, dev)
        dolly_full = [p + r for p, r in zip(dolly_prompt_ids, dolly_tks)]
        dolly_plens = [len(p) for p in dolly_prompt_ids]
        dolly_audit["full_seqs_sha256"] = v0935.sha256_id_lists(dolly_full)
        dolly_audit["n_hit_max_new_48"] = int(sum(1 for x in dolly_cuts if x))
        dolly_audit["reply_len_min"] = int(min(len(r) for r in dolly_tks))
        dolly_audit["reply_len_mean"] = round(float(np.mean([len(r) for r in dolly_tks])), 2)
        dolly_audit["reply_len_max"] = int(max(len(r) for r in dolly_tks))
        dolly_audit["greedy_gen_sec"] = round(time.time() - t_gen_d, 2)
        del dolly_tks, dolly_cuts
        print(
            f"  [GEN OK] KD fresh full_seqs_sha={fr_full_sha[:12]} (exact match) | "
            f"Dolly-15k {len(dolly_full)} replies (mean_len={dolly_audit['reply_len_mean']}, "
            f"hit48={dolly_audit['n_hit_max_new_48']}) in {dolly_audit['greedy_gen_sec']:.1f}s",
            flush=True,
        )

        # 1b. Switch to eager attention (matching 93e324f1 & KD!), cache L0..14 prefixes, rebuild R0 parts + verify 93e324f1 parity
        gp_mod.set_gemma_attn_impl(model, "eager")
        c15_x = tb_mod.cache_single_token_prefix(lm, xs_ids, START_LAYER, dev, batch_size=64)
        b15_w = tb_mod.cache_full_seq_prefix(lm, wt_fish, START_LAYER, dev, batch_size=8)
        b15_c = tb_mod.cache_full_seq_prefix(lm, cf_full, START_LAYER, dev, batch_size=8)
        b15_f = tb_mod.cache_full_seq_prefix(lm, fr_full, START_LAYER, dev, batch_size=10)
        pos_fresh, n_pos_f = kd_mod._select_pos_lists_for_blocks(b15_f, "fresh_chat", fr_plens)
        assert n_pos_f == EXPECTED_KD_FRESH_N_POS, (n_pos_f, EXPECTED_KD_FRESH_N_POS)
        kd_fresh_audit["n_positions"] = int(n_pos_f)
        del xs_ids, wt_fish, cf_prompts, cf_full, kd_prompt_ids, fr_full, fr_plens

        r0_rebuilt = kd_mod.accumulate_kfac_and_ekfac_by_part(
            lm, W_lm, sc_val, START_LAYER, b15_w, b15_c, cf_plens, c15_x, None, None, W3_MC_SAMPLES, int(kd_mod.SEED_R0_KFAC_MC), dev,
        )
        rel_a_93 = {f"L{li}": float((r0_rebuilt["A_mix"][li] - A93_f64[li]).norm() / A93_f64[li].norm()) for li in UNION6_LAYERS}
        rel_g_93 = {f"L{l}H{h}": float((r0_rebuilt["G_mix"][(l, h)] - G93_f64[(l, h)]).norm() / G93_f64[(l, h)].norm()) for l, h in UNION6}
        max_rel_93 = max(list(rel_a_93.values()) + list(rel_g_93.values()))
        assert max_rel_93 <= 1e-5, (rel_a_93, rel_g_93)
        print(f"  [93e324f1 PARITY OK] max_rel_diff={max_rel_93:.3e} | weights={r0_rebuilt['weights']}", flush=True)
        del c15_x, b15_w, b15_c, cf_plens
        gc.collect()
        torch.cuda.empty_cache()

        # 1c. Stream W3 big-chat K-FAC over all 1,024 Dolly-15k sequences (chunked 64 at a time -> low RAM)
        t_kf_big = time.time()
        big_chat = accumulate_chat_kfac_streaming(
            lm, W_lm, sc_val, START_LAYER, dolly_full, dolly_plens, W3_MC_SAMPLES, SEED_W3_KFAC_MC, dev, CHAT_STREAM_CHUNK_N,
        )
        dolly_audit["kfac_pos_count"] = int(big_chat["pos_count"])
        dolly_audit["kfac_draw_count"] = int(big_chat["draw_count"])
        dolly_audit["kfac_pos_multiplier_vs_r0_1024"] = round(big_chat["pos_count"] / 1024.0, 3)
        dolly_audit["kfac_accum_sec"] = round(time.time() - t_kf_big, 2)
        del dolly_prompt_ids, dolly_full, dolly_plens
        gc.collect()
        torch.cuda.empty_cache()

        # Combine with 93e324f1's EXACT component weights, then scale-match symmetrically to 93e324f1 on fixed step-0 probe
        A_w3_raw = {}
        for li in UNION6_LAYERS:
            m = (
                R0_WEIGHTS["wt2"] * r0_rebuilt["A_part"]["wt2"][li]
                + R0_WEIGHTS["chat"] * big_chat["A_chat"][li]
                + R0_WEIGHTS["xstruct"] * r0_rebuilt["A_part"]["xstruct"][li]
            )
            A_w3_raw[li] = 0.5 * (m + m.t())
        G_w3_raw = {}
        for lh in UNION6:
            m = (
                R0_WEIGHTS["wt2"] * r0_rebuilt["G_part"]["wt2"][lh]
                + R0_WEIGHTS["chat"] * big_chat["G_chat"][lh]
                + R0_WEIGHTS["xstruct"] * r0_rebuilt["G_part"]["xstruct"][lh]
            )
            G_w3_raw[lh] = 0.5 * (m + m.t())

        probe_dq = build_fixed_step0_probe_delta(SEED_W3_PROBE)
        A_w3_f64, G_w3_f64, scale_meta = scale_match_kfac_to_reference(A_w3_raw, G_w3_raw, A93_f64, G93_f64, probe_dq)

        # PSD audit on final scaled W3 K-FAC
        kfac_psd_w3: dict[str, Any] = {"A": {}, "G": {}}
        for li in UNION6_LAYERS:
            kfac_psd_w3["A"][f"L{li}"] = iw_mod.psd_audit_matrix(A_w3_f64[li])
        for l, h in UNION6:
            kfac_psd_w3["G"][f"L{l}H{h}"] = iw_mod.psd_audit_matrix(G_w3_f64[(l, h)])

        # Pre-training diagnostic: evaluate W3 K-FAC (full & big-chat part alone) on saved U6B/W/W2 deltas!
        pretrain_diag: dict[str, Any] = {"w3_full_kfac": {}, "w3_bigchat_part_only": {}, "r0_93e324f1_ref": {}}
        for bnm in ("U6B@500", "W@500", "W2@500", "W2@1000"):
            v_w3 = [kd_mod.eval_kfac_quad_union6(ref_deltas[bnm][s], A_w3_f64, G_w3_f64)[0] for s in SEEDS_3]
            v_bc = [kd_mod.eval_kfac_quad_union6(ref_deltas[bnm][s], big_chat["A_chat"], big_chat["G_chat"])[0] for s in SEEDS_3]
            v_93 = [kd_mod.eval_kfac_quad_union6(ref_deltas[bnm][s], A93_f64, G93_f64)[0] for s in SEEDS_3]
            pretrain_diag["w3_full_kfac"][bnm] = {"mean": float(f"{np.mean(v_w3):.8e}"), "mean_unrounded": float(np.mean(v_w3)), "seeds": v_w3}
            pretrain_diag["w3_bigchat_part_only"][bnm] = {"mean": float(f"{np.mean(v_bc):.8e}"), "mean_unrounded": float(np.mean(v_bc)), "seeds": v_bc}
            pretrain_diag["r0_93e324f1_ref"][bnm] = {"mean": float(f"{np.mean(v_93):.8e}"), "mean_unrounded": float(np.mean(v_93)), "seeds": v_93}
        for k in ("w3_full_kfac", "w3_bigchat_part_only", "r0_93e324f1_ref"):
            pretrain_diag[k]["ratio_W2_1000_over_W_500"] = round(
                pretrain_diag[k]["W2@1000"]["mean_unrounded"] / pretrain_diag[k]["W@500"]["mean_unrounded"], 6
            )
            pretrain_diag[k]["ratio_W2_1000_over_W2_500"] = round(
                pretrain_diag[k]["W2@1000"]["mean_unrounded"] / pretrain_diag[k]["W2@500"]["mean_unrounded"], 6
            )

        # Save W3 K-FAC file to out_dir
        A_w3_f32 = {li: A_w3_f64[li].to(torch.float32).cpu() for li in UNION6_LAYERS}
        G_w3_f32 = {lh: G_w3_f64[lh].to(torch.float32).cpu() for lh in UNION6}
        kfac_meta_str = json.dumps(
            {"schema": EVAL_SCHEMA_VERSION, "weights": R0_WEIGHTS, "scale_match": scale_meta, "dolly_audit": dolly_audit},
            allow_nan=False,
        )
        iw_mod._assert_no_privacy_leak(kfac_meta_str, "kfac_w3_meta")
        old_s2.atomic_torch_save(
            w3_kfac_p,
            {
                "A_all": {str(li): A_w3_f32[li] for li in UNION6_LAYERS},
                "G_all": {f"{l}:{h}": G_w3_f32[(l, h)] for l, h in UNION6},
                "meta_json": kfac_meta_str,
            },
        )
        w3_kfac_sha = old_s2.sha256_file(w3_kfac_p)
        print(
            f"  [W3 K-FAC READY] sha={w3_kfac_sha[:12]} | chat_pos={big_chat['pos_count']} ({dolly_audit['kfac_pos_multiplier_vs_r0_1024']}x R0) | "
            f"scale_factor={scale_meta['scale_factor']:.6f} | pretrain diag W2@1000/W@500: "
            f"93e324f1={pretrain_diag['r0_93e324f1_ref']['ratio_W2_1000_over_W_500']:.3f}x, "
            f"W3_full={pretrain_diag['w3_full_kfac']['ratio_W2_1000_over_W_500']:.3f}x, "
            f"W3_bigchat_only={pretrain_diag['w3_bigchat_part_only']['ratio_W2_1000_over_W_500']:.3f}x",
            flush=True,
        )
        del r0_rebuilt, big_chat, A_w3_raw, G_w3_raw, A_w3_f64, G_w3_f64, A93_f64, G93_f64, probe_dq
        gc.collect()
        torch.cuda.empty_cache()

        # ==== PHASE 2: Train W3 (1,000 steps x 3 seeds) + Full Synthetic Eval (step 500 & 1,000) + Item V Eval ====
        gp_mod.set_gemma_attn_impl(model, "sdpa")
        dev_ref_raw = old_s2.build_local_dev_ref_cache(lm, W_lm, softcap, kl_dv_raw, PAD_ID, dev, batch_size=4)
        dev_ref_tpl = old_s2.build_local_dev_ref_cache(lm, W_lm, softcap, kl_dv_tpl, PAD_ID, dev, batch_size=4)
        cc_0, ref_chat_cache = g2s1_mod.eval_chat_cost_50(model, lm, W_lm, softcap, gtok, chat50_ids, dev, None)
        assert cc_0["replies_sha256"] == chat_rec["chat_cost_50"]["replies_sha256"]

        def _sum_st(t1: np.ndarray) -> dict[str, Any]:
            return w2_mod._summarize_synthetic_top1(t1, records, slice_indices, ans_arr, cmp_arr, mid_arr, d10_set)

        def _sum_free(replies: list[str]) -> tuple[dict[str, Any], str]:
            return w2_mod._summarize_synthetic_free(replies, records, slice_indices)

        def _full_synth_eval(arm_tag: str, seed: int, step_n: int, dp: Path, dsha: str, tm: dict[str, Any]) -> tuple[dict[str, Any], np.ndarray]:
            ai = old_s2.apply_gemma_delta_any_hd(lm, orig_snap, dp)
            iv = old_s2.verify_untargeted_rows_exact_any_hd(lm, orig_snap, list(UNION6))
            assert iv["untargeted_q_o_and_donor_k_exact_match"] is True
            t1_p, _ = gp_mod.eval_fp32_readout_batched(lm, W_lm, softcap, pri_ids, PAD_ID, all_cls, batch_size=32)
            t1_r, _ = gp_mod.eval_fp32_readout_batched(lm, W_lm, softcap, raw_ids, PAD_ID, all_cls, batch_size=32)
            t1_q, _ = gp_mod.eval_fp32_readout_batched(lm, W_lm, softcap, qn_ids, PAD_ID, all_cls, batch_size=32)
            sc_p, sc_r, sc_q = _sum_st(t1_p), _sum_st(t1_r), _sum_st(t1_q)
            rep_f = g1_mod.batch_greedy_generate_gemma(model, gtok, free_ids, max_new_tokens=16, batch_size=64, device=dev)
            sc_f, fre_sha = _sum_free(rep_f)
            del rep_f
            e2_r: dict[str, Any] = {}
            for ek, ed in aux["e2_cells"].items():
                at = np.asarray(ed["ans_tids"], dtype=np.int64)
                ct = np.asarray(ed["comp_tids"], dtype=np.int64)
                e2_r[ek] = {}
                for fm, ik in (("primary", "ids_pri"), ("raw", "ids_raw"), ("q_near", "ids_q_near")):
                    t1, _ = gp_mod.eval_fp32_readout_batched(lm, W_lm, softcap, ed[ik], PAD_ID, d10_tids, batch_size=32)
                    e2_r[ek][fm] = {
                        "acc": round(float((t1 == at).mean()), 5),
                        "said_comp": round(float((t1 == ct).mean()), 5),
                        "non_digit": round(float(np.mean([int(x) not in d10_set for x in t1])), 5),
                    }
            w_raw = float(gp_mod.eval_wt2_nll_gemma(lm, W_lm, softcap, wt2_raw, 64))
            w_bos = float(gp_mod.eval_wt2_nll_gemma(lm, W_lm, softcap, wt2_bos, 64))
            dk_r = old_s2.eval_dev_kl_gemma(lm, W_lm, softcap, dev_ref_raw, dev)
            dk_t = old_s2.eval_dev_kl_gemma(lm, W_lm, softcap, dev_ref_tpl, dev)
            cc_r_leg, _ = g2s1_mod.eval_chat_cost_50(model, lm, W_lm, softcap, gtok, chat50_ids, dev, ref_chat_cache)
            g1h_r, _ = v0935.summarize_g1h_for_preds(t1_p, slice_indices, aux["g1h_metas"], gtok, base_cls_map)
            old_s2.restore_q_weights_any_hd(lm, orig_snap)

            np_p = out_dir / f"preds_{arm_tag}_pri.npy"
            np.save(out_dir / f"preds_{arm_tag}_pri.tmp.npy", t1_p.astype(np.uint32))
            os.replace(out_dir / f"preds_{arm_tag}_pri.tmp.npy", np_p)
            rec = {
                "schema_version": EVAL_SCHEMA_VERSION, "arm": arm_tag, "group": GROUP_NAME,
                "seed": seed, "step": step_n, "total_schedule_steps": W3_TOTAL_STEPS,
                "heads": [f"L{l}H{h}" for l, h in UNION6], "delta_l2": tm["delta_l2"], "delta_sha256": dsha,
                "train_meta": tm, "apply_info": ai, "invariance": iv,
                "wt2_bos_nll": round(w_bos, 6), "d_wt2_bos_nll": round(w_bos - u_wt2_bos, 6),
                "wt2_raw_nll": round(w_raw, 6), "d_wt2_raw_nll": round(w_raw - u_wt2_raw, 6),
                "dev_kl_raw_bos": round(dk_r, 6), "dev_kl_template": round(dk_t, 6),
                "chat_cost_50": cc_r_leg, "free_replies_sha256": fre_sha,
                "e2_tables": e2_r, "g1h_primary": g1h_r,
                "forms": {"primary": sc_p, "raw": sc_r, "free": sc_f, "q_near": sc_q},
            }
            iw_mod._assert_no_privacy_leak(json.dumps(rec, allow_nan=False), f"eval_{arm_tag}")
            old_s2.atomic_write_json(out_dir / f"eval_{arm_tag}.json", rec)
            ag = v0935.compute_aggregates(sc_p)
            print(
                f"  [EVAL{step_n:4d} {arm_tag}] W8={ag['WEAK_8']:.4f} rawW8={v0935.compute_aggregates(sc_r)['WEAK_8']:.4f} "
                f"tbl2={0.5*(sc_p[TABLE_2_CELLS[0]]['acc']+sc_p[TABLE_2_CELLS[1]]['acc']):.4f} "
                f"sV1={sc_p['scope_V1:py_nocmt']['acc']:.4f} acA={sc_p['c2:alias_chain:A']['acc']:.4f} "
                f"acB={sc_p['c2:alias_chain:B']['acc']:.4f} dWTb={w_bos - u_wt2_bos:+.6f} dWTr={w_raw - u_wt2_raw:+.6f}",
                flush=True,
            )
            return rec, t1_p.astype(np.int64)

        for s in SEEDS_3:
            an = f"{GROUP_NAME}_s{s}"
            rng_seed = int(v0935.SEED_TRAIN_BASE_BROAD + s)
            p5 = out_dir / f"delta_{an}_step500.pt"
            p10 = out_dir / f"delta_{an}.pt"
            dp_500[s] = p5
            dp_1000[s] = p10

            print(f"\n=== [TRAIN {an}] VARIED_9600 1,000 steps rng={rng_seed} mu={FROZEN_MU} (W3 Big-Chat 1,024 K-FAC) ===", flush=True)
            tm5, tm10, mdq_s, mstat_s = train_one_kfac_delta_w3_monitored(
                an, GROUP_NAME, s, UNION6, EXPECTED_U6B_PARAMS, tr_ids, tr_ans,
                A_w3_f32, G_w3_f32, FROZEN_MU, W3_TOTAL_STEPS, W3_EARLY_STEP, MONITOR_STEPS,
                lm, W_lm, sc_val, orig_snap, p5, p10, rng_seed, dev,
                "wt2_1024_dolly1024_xstruct1120_w3_scalematched", SEED_W3_KFAC_MC,
            )
            assert int(tm5["checkpoint_step"]) == 500 and int(tm10["checkpoint_step"]) == 1000
            itm_mod.assert_q_row_only(p5, UNION6, EXPECTED_U6B_PARAMS)
            itm_mod.assert_q_row_only(p10, UNION6, EXPECTED_U6B_PARAMS)
            assert torch.backends.cuda.matmul.allow_tf32 is False and torch.backends.cudnn.allow_tf32 is False
            sha_500[f"s{s}"] = old_s2.sha256_file(p5)
            sha_1000[f"s{s}"] = old_s2.sha256_file(p10)
            assert sha_500[f"s{s}"] != sha_1000[f"s{s}"]
            monitor_dqs[s] = mdq_s
            monitor_train_stats[s] = mstat_s

            r5, pr5 = _full_synth_eval(f"{an}_step500", s, 500, p5, sha_500[f"s{s}"], tm5)
            r10, pr10 = _full_synth_eval(an, s, 1000, p10, sha_1000[f"s{s}"], tm10)
            recs_500.append(r5)
            preds_500[s] = pr5
            recs_1000.append(r10)
            preds_1000[s] = pr10

        del dev_ref_raw, dev_ref_tpl, A_w3_f32, G_w3_f32, tr_ids, tr_ans, wt2_bos, wt2_raw, pri_ids, raw_ids, free_ids, qn_ids

    # ==== PHASE 2b: Item V eval (primary & raw) across UNTOUCHED, U6B, W, W2@500, W2@1000, W3@500, W3@1000 ====
    print("\n[PHASE 2b] Evaluating all Item V cells (primary & raw) across UNTOUCHED, U6B, W, W2@500/1000, W3@500/1000...", flush=True)
    def _eval_v(tag: str) -> dict[str, dict[str, np.ndarray]]:
        rp = abv_mod.eval_fp32_next_token_full(lm, W_lm, sc_val, v_pri, PAD_ID, d10_tids, batch_size=32)
        rr = abv_mod.eval_fp32_next_token_full(lm, W_lm, sc_val, v_raw, PAD_ID, d10_tids, batch_size=32)
        print(
            f"  [ITEM V {tag:28s}] pri_top1={(rp['top1']==v_ans).mean():.4f} (d10={(rp['d10_top1']==v_ans).mean():.4f}) | "
            f"raw_top1={(rr['top1']==v_ans).mean():.4f} (d10={(rr['d10_top1']==v_ans).mean():.4f})",
            flush=True,
        )
        return {"primary": rp, "raw": rr}

    old_s2.restore_q_weights_any_hd(lm, orig_snap)
    assert old_s2.verify_untargeted_rows_exact_any_hd(lm, orig_snap, [])["untargeted_q_o_and_donor_k_exact_match"] is True
    unt_v = _eval_v("UNTOUCHED")
    b0_idxs = sorted(range(len(v_pri)), key=lambda i: len(v_pri[i]))[:32]
    b0_ids = [v_pri[i] for i in b0_idxs]
    z_pre = abv_mod.eval_fp32_next_token_full(lm, W_lm, sc_val, b0_ids, PAD_ID, d10_tids, batch_size=32)
    assert np.array_equal(z_pre["top1"], unt_v["primary"]["top1"][b0_idxs])
    assert float(np.max(np.abs(z_pre["d10_probs"] - unt_v["primary"]["d10_probs"][b0_idxs]))) == 0.0

    arms_v: dict[str, dict[int, dict[str, dict[str, np.ndarray]]]] = {
        "UNION6_BROAD": {}, "UNION6_VARIED_W": {}, "W2_STEP500": {}, "W2_STEP1000": {}, "W3_STEP500": {}, "W3_STEP1000": {},
    }
    for nm, pmap in (
        ("UNION6_BROAD", u6b_delta_paths),
        ("UNION6_VARIED_W", w_delta_paths),
        ("W2_STEP500", w2_delta_paths_500),
        ("W2_STEP1000", w2_delta_paths_1000),
        ("W3_STEP500", dp_500),
        ("W3_STEP1000", dp_1000),
    ):
        for s in SEEDS_3:
            old_s2.apply_gemma_delta_any_hd(lm, orig_snap, pmap[s])
            assert old_s2.verify_untargeted_rows_exact_any_hd(lm, orig_snap, list(UNION6))["untargeted_q_o_and_donor_k_exact_match"] is True
            arms_v[nm][s] = _eval_v(f"{nm}_s{s}")
            old_s2.restore_q_weights_any_hd(lm, orig_snap)

    assert old_s2.verify_untargeted_rows_exact_any_hd(lm, orig_snap, [])["untargeted_q_o_and_donor_k_exact_match"] is True
    z_post = abv_mod.eval_fp32_next_token_full(lm, W_lm, sc_val, b0_ids, PAD_ID, d10_tids, batch_size=32)
    assert np.array_equal(z_post["top1"], unt_v["primary"]["top1"][b0_idxs])
    z_post_diff = float(np.max(np.abs(z_post["d10_probs"] - unt_v["primary"]["d10_probs"][b0_idxs])))
    assert z_post_diff == 0.0

    # Exact parity vs committed Item V (d38dfb45: UNTOUCHED, U6B), Item W (6b63e9d1), and Item W2 (dadfd689)
    v_ref_iv = v_rep["item_v_oot_weak8"]
    for fm in ("primary", "raw"):
        for sk in v_ref_keys:
            ix = cix[sk]
            assert abs(float((unt_v[fm]["top1"][ix] == v_ans[ix]).mean()) - float(v_ref_iv["untouched"][fm][sk]["acc_top1"])) <= 1e-6
            obs_u6 = float(np.mean([float((arms_v["UNION6_BROAD"][s][fm]["top1"][ix] == v_ans[ix]).mean()) for s in SEEDS_3]))
            assert abs(obs_u6 - float(v_ref_iv["edited_arms"]["UNION6_BROAD"][fm][sk]["top1_boot_pooled"]["edit_mean_unrounded"])) <= 1e-6
        for sk in skeys:
            ix = cix[sk]
            obs_w = float(np.mean([float((arms_v["UNION6_VARIED_W"][s][fm]["top1"][ix] == v_ans[ix]).mean()) for s in SEEDS_3]))
            ref_w = float(w_rep["item_v_paired_results"][fm][sk]["top1_w_vs_untouched"]["edit_mean_unrounded"])
            assert abs(obs_w - ref_w) <= 1e-6, (fm, sk, obs_w, ref_w)
    t12_ix = cix["V:T1_T2_pooled"]
    w_t12_hits = sum(int((arms_v["UNION6_VARIED_W"][s]["primary"]["top1"][t12_ix] == v_ans[t12_ix]).sum()) for s in SEEDS_3)
    w2_t12_hits_500 = sum(int((arms_v["W2_STEP500"][s]["primary"]["top1"][t12_ix] == v_ans[t12_ix]).sum()) for s in SEEDS_3)
    w2_t12_hits_1000 = sum(int((arms_v["W2_STEP1000"][s]["primary"]["top1"][t12_ix] == v_ans[t12_ix]).sum()) for s in SEEDS_3)
    assert w_t12_hits == 584, w_t12_hits
    assert w2_t12_hits_500 == 582, w2_t12_hits_500
    assert w2_t12_hits_1000 == 600, w2_t12_hits_1000
    del v_pri, v_raw, b0_ids, z_pre, z_post

    # ==== PHASE 3a: IEEE fp32 chat50 KL + id48 (89851fa protocol, L15 tail) ====
    print("\n[PHASE 3a] Running IEEE fp32 L15-tail chat50 KL & id48 (89851fa protocol)...", flush=True)
    fp32_ctx = c50_mod.build_chat50_fp32_context(
        model, lm, W_lm, sc_val, gtok, chat50_ids, ref_chat_cache, UNION6_LAYERS, START_LAYER, dev, batch_size=10,
    )
    fp32_meta = dict(fp32_ctx["meta"])
    zc = c50_mod.eval_chat50_fp32_cached(fp32_ctx, lm, {}, dev, scale=0.0)
    assert zc["mean_kl_first32_full_vocab"] == 0.0 and zc["frac_identical_tok_seq_48"] == 1.0

    u6_c50_diff = abs(float(c50_mod.eval_chat50_fp32_cached(fp32_ctx, lm, ref_deltas["U6B@500"][101], dev, scale=1.0)["mean_kl_first32_full_vocab"]) - w2_mod.EXPECTED_U6B_CHAT50_S101_KL)
    w_s101_exp = float(w_rep["chat50_fp32_l15_tail_primary"]["step_500_kl_seeds"][0])
    w_c50_diff = abs(float(c50_mod.eval_chat50_fp32_cached(fp32_ctx, lm, ref_deltas["W@500"][101], dev, scale=1.0)["mean_kl_first32_full_vocab"]) - w_s101_exp)
    w2_c50_diff = abs(float(c50_mod.eval_chat50_fp32_cached(fp32_ctx, lm, ref_deltas["W2@1000"][101], dev, scale=1.0)["mean_kl_first32_full_vocab"]) - EXPECTED_W2_CHAT50_S1000_SEEDS[0])
    assert u6_c50_diff <= 1e-11 and w_c50_diff <= 1e-11 and w2_c50_diff <= 1e-11, (u6_c50_diff, w_c50_diff, w2_c50_diff)

    fp32_500: dict[str, Any] = {}
    fp32_1000: dict[str, Any] = {}
    for s in SEEDS_3:
        d5, _, _ = d0_mod.load_delta_dq(dp_500[s])
        fp32_500[f"s{s}"] = c50_mod.eval_chat50_fp32_cached(fp32_ctx, lm, d5, dev, scale=1.0)
        del d5
        d10, _, _ = d0_mod.load_delta_dq(dp_1000[s])
        fp32_1000[f"s{s}"] = c50_mod.eval_chat50_fp32_cached(fp32_ctx, lm, d10, dev, scale=1.0)
        del d10
    c50_mod.release_chat50_fp32_context(fp32_ctx)
    del fp32_ctx, ref_chat_cache, chat50_ids, W_lm, orig_snap, lm_head, _norm, _layers
    gc.collect()
    torch.cuda.empty_cache()
    assert torch.backends.cuda.matmul.allow_tf32 is False and torch.backends.cudnn.allow_tf32 is False

    # ==== PHASE 3b: IEEE fp32 KD fresh-chat monitor curve (steps 100..1000, 3 seeds + W2@500/1000 live parity) ====
    print(f"\n[PHASE 3b] Evaluating IEEE fp32 true KL monitor on KD fresh pool ({n_pos_f} pos) every 100 steps...", flush=True)
    gp_mod.set_gemma_attn_impl(model, "eager")
    n_layers = int(lm.config.num_hidden_layers)
    # c50_mod already offloaded model to CPU; move rotary_emb to dev & build fp32 L15..34 tail on dev
    lm.rotary_emb.to(dev)
    f32_list = [copy.deepcopy(lm.layers[li]).to(dtype=torch.float32, device=dev) for li in range(START_LAYER, n_layers)]
    layers_f32 = torch.nn.ModuleList(f32_list)
    del f32_list
    norm_f32 = copy.deepcopy(lm.norm).to(dtype=torch.float32, device=dev)
    for p in layers_f32.parameters():
        p.requires_grad_(False)
    for p in norm_f32.parameters():
        p.requires_grad_(False)
    del p
    layers_f32.eval()
    norm_f32.eval()
    orig_q_f32 = {li: layers_f32[li - START_LAYER].self_attn.q_proj.weight.detach().cpu().clone() for li in UNION6_LAYERS}
    W_f32 = W_f32_cpu_saved.to(dev)
    del W_f32_cpu_saved, model
    gc.collect()
    torch.cuda.empty_cache()

    def _extract_fresh_h() -> Any:
        ps = []
        for blk, pl in zip(b15_f, pos_fresh):
            hp, _ = kd_mod.replay_selected_pos_fp32_tail(layers_f32, norm_f32, lm, blk, pl, START_LAYER, dev, None)
            ps.append(hp)
        return torch.cat(ps, dim=0)

    def _eval_fresh_true_kl(dq: dict[tuple[int, int], Any]) -> dict[str, float]:
        sd0_mod.apply_scaled_delta_fp32_tail(layers_f32, orig_q_f32, START_LAYER, dq, 1.0, dev)
        assert sd0_mod.verify_fp32_untargeted_exact(layers_f32, orig_q_f32, START_LAYER, UNION6) is True
        ht = _extract_fresh_h()
        sd0_mod.apply_scaled_delta_fp32_tail(layers_f32, orig_q_f32, START_LAYER, {}, 0.0, dev)
        assert sd0_mod.verify_fp32_untargeted_exact(layers_f32, orig_q_f32, START_LAYER, ()) is True
        rk = kd_mod.fp32_true_kl_from_hidden(h0_fr, ht, W_f32, sc_val, temps=(1.0,))
        del ht
        return {"kl": float(rk["kl_by_temp"][1.0]), "argmax_match": round(float(rk["tok_argmax_match_rate"]), 6)}

    h0_fr = _extract_fresh_h()
    z_fr = kd_mod.fp32_true_kl_from_hidden(h0_fr, h0_fr, W_f32, sc_val, temps=(1.0,))
    assert float(z_fr["kl_by_temp"][1.0]) == 0.0 and float(z_fr["tok_argmax_match_rate"]) == 1.0

    # Live parity check against committed Item KD R4 on W2@500 and W2@1000!
    w2_mon_500 = [_eval_fresh_true_kl(ref_deltas["W2@500"][s])["kl"] for s in SEEDS_3]
    w2_mon_1000 = [_eval_fresh_true_kl(ref_deltas["W2@1000"][s])["kl"] for s in SEEDS_3]
    w2_mon_rel_500 = max(abs(a - b) / b for a, b in zip(w2_mon_500, EXPECTED_KD_R4_W2_500_SEEDS))
    w2_mon_rel_1000 = max(abs(a - b) / b for a, b in zip(w2_mon_1000, EXPECTED_KD_R4_W2_1000_SEEDS))
    assert w2_mon_rel_500 <= 1e-8 and w2_mon_rel_1000 <= 1e-8, (w2_mon_rel_500, w2_mon_rel_1000)
    w2_mon_ratio = float(np.mean(w2_mon_1000)) / float(np.mean(w2_mon_500))
    print(
        f"  [KD FRESH MONITOR PARITY OK] W2@500={np.mean(w2_mon_500):.4e} (rel={w2_mon_rel_500:.2e}) | "
        f"W2@1000={np.mean(w2_mon_1000):.4e} (rel={w2_mon_rel_1000:.2e}) | W2 ratio={w2_mon_ratio:.4f}x",
        flush=True,
    )

    # Score W3 every 100 steps (in complete_frozen: live fp32 on frozen step 500 & 1,000 deltas + parsed SHA-pinned log for intermediate steps)
    monitor_curve: dict[str, Any] = {}
    for st in MONITOR_STEPS:
        if is_complete_frozen and st not in (W3_EARLY_STEP, W3_TOTAL_STEPS):
            assert parsed_log_2016e50 is not None
            ps = dict(parsed_log_2016e50["monitor_steps"][st])
            ps["argmax_match_mean"] = None
            ps["argmax_match_seeds"] = None
            ps["source"] = "parsed_from_sha_pinned_2016e50_run_log"
            monitor_curve[f"step_{st}"] = ps
            print(
                f"  [MON step {st:4d}] (from pinned 2016e50 log) fresh_fp32_KL={ps['mean_kl_unrounded']:.4e} | "
                f"||dW||={ps['delta_l2_mean']:.3f} | w3_kfac={ps['w3_kfac_pen_mean']:.3e}",
                flush=True,
            )
            continue

        st_kls: list[float] = []
        st_args: list[float] = []
        st_l2s: list[float] = []
        st_fpens: list[float] = []
        for s in SEEDS_3:
            res_st = _eval_fresh_true_kl(monitor_dqs[s][st])
            st_kls.append(res_st["kl"])
            st_args.append(res_st["argmax_match"])
            st_l2s.append(float(monitor_train_stats[s][st]["delta_l2"]))
            st_fpens.append(float(monitor_train_stats[s][st]["w3_kfac_pen_post"]))
        m_kl = float(np.mean(st_kls))
        if is_complete_frozen:
            assert parsed_log_2016e50 is not None
            log_kl = float(parsed_log_2016e50["monitor_steps"][st]["mean_kl_unrounded"])
            rel_log = abs(m_kl - log_kl) / max(m_kl, 1e-15)
            assert rel_log <= 2e-4, (st, m_kl, log_kl, rel_log)
        monitor_curve[f"step_{st}"] = {
            "step": int(st),
            "mean_kl": float(f"{m_kl:.8e}"),
            "mean_kl_unrounded": m_kl,
            "kl_seeds": st_kls,
            "argmax_match_mean": round(float(np.mean(st_args)), 6),
            "argmax_match_seeds": st_args,
            "delta_l2_mean": round(float(np.mean(st_l2s)), 6),
            "w3_kfac_pen_mean": float(f"{float(np.mean(st_fpens)):.6e}"),
            "source": "recomputed_live_fp32_from_frozen_2016e50_deltas" if is_complete_frozen else "live_fp32",
        }
        print(
            f"  [MON step {st:4d}] fresh_fp32_KL={m_kl:.4e} (seeds={[round(x*1e5, 2) for x in st_kls]}e-5) | "
            f"||dW||={np.mean(st_l2s):.3f} | w3_kfac={np.mean(st_fpens):.3e}",
            flush=True,
        )

    del monitor_dqs, b15_f, pos_fresh, h0_fr, orig_q_f32, W_f32, layers_f32, norm_f32, lm, ref_deltas, softcap
    gc.collect()
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    resid_mb = round(torch.cuda.memory_allocated(dev) / (1024.0 * 1024.0), 2)
    assert resid_mb < 128.0, f"Residual VRAM {resid_mb} MB >= 128 MB"

    # Assert all 15 upstream saved deltas (and in complete_frozen, all 6 frozen 2016e50 deltas + K-FAC) untouched post-run
    for s in SEEDS_3:
        assert old_s2.sha256_file(u6b_delta_paths[s]) == iw_mod.EXPECTED_U6B_DELTA_SHAS[s]
        assert old_s2.sha256_file(m2_delta_paths[s]) == iw_mod.EXPECTED_M2_DELTA_SHAS[s]
        assert old_s2.sha256_file(w_delta_paths[s]) == w2_mod.EXPECTED_W_DELTA_SHAS[s]
        assert old_s2.sha256_file(w2_delta_paths_500[s]) == EXPECTED_W2_DELTA_SHAS_500[s]
        assert old_s2.sha256_file(w2_delta_paths_1000[s]) == EXPECTED_W2_DELTA_SHAS_1000[s]
        if is_complete_frozen:
            assert old_s2.sha256_file(dp_500[s]) == FROZEN_2016E50_DELTA_SHAS_500[s]
            assert old_s2.sha256_file(dp_1000[s]) == FROZEN_2016E50_DELTA_SHAS_1000[s]
    if is_complete_frozen:
        assert old_s2.sha256_file(w3_kfac_p) == FROZEN_2016E50_KFAC_SHA

    # ==== PHASE 4: Summaries, paired bootstraps (vs W2, W, U6B, UNTOUCHED), official labels & referee ====
    unt_aggs = {fm: v0935.compute_aggregates(chat_rec["forms"][fm]) for fm in ("primary", "q_near", "raw", "free")}
    w8_ix = np.concatenate([np.asarray(slice_indices[c], dtype=np.int64) for c in v0935.WEAK_8_CELLS])
    assert w8_ix.size == 1280
    synth_slices = (
        ("WEAK_8_pooled_1280", w8_ix),
        ("table_rows_2_pooled_320", np.concatenate([np.asarray(slice_indices[c], dtype=np.int64) for c in TABLE_2_CELLS])),
        ("scope_V1:py_nocmt", np.asarray(slice_indices["scope_V1:py_nocmt"], dtype=np.int64)),
        ("c2:alias_chain:A", np.asarray(slice_indices["c2:alias_chain:A"], dtype=np.int64)),
        ("c2:alias_chain:B", np.asarray(slice_indices["c2:alias_chain:B"], dtype=np.int64)),
        ("c2:func_arg_binding:A", np.asarray(slice_indices["c2:func_arg_binding:A"], dtype=np.int64)),
        ("c2:func_arg_binding:B", np.asarray(slice_indices["c2:func_arg_binding:B"], dtype=np.int64)),
    )

    rsy_p, rsy_c = [np.random.default_rng(c) for c in np.random.SeedSequence(SEED_W3_BOOT_SYNTH).spawn(2)]
    rv_p = np.random.default_rng(SEED_W3_BOOT_V_POOL)
    rv_c = np.random.default_rng(SEED_W3_BOOT_V_CLUST)

    def _summarize_ckpt(
        step_n: int,
        recs: list[dict[str, Any]],
        pr_map: dict[int, np.ndarray],
        arm_v_key: str,
        w2_v_key: str,
        w2_pr_map: dict[int, np.ndarray],
        w2_dp_map: dict[int, Path],
        fp32_map: dict[str, Any],
        dp_map: dict[int, Path],
    ) -> dict[str, Any]:
        gs = fu_mod.summarize_group_any_n(f"{GROUP_NAME}_step{step_n}", UNION6, recs, unt_aggs, u_wt2_bos, u_wt2_raw)
        gs["frozen_config"] = {
            "name": "kfac_pen_mu2000_s1000_bigchat1024",
            "mu": FROZEN_MU,
            "steps": W3_TOTAL_STEPS,
            "lambda_kl": 0.0,
        }
        gs["mix"] = "VARIED_9600_ITEM_W"
        gs["checkpoint_step"] = step_n
        gs["total_schedule_steps"] = W3_TOTAL_STEPS
        gs["lr_at_checkpoint"] = round(w2_mod.cosine_lr_at_step(step_n, W3_TOTAL_STEPS), 8)
        gs["chat_cost_50_legacy_bf16_note"] = "Legacy bf16 chat_cost_50_mean is RETIRED below 1e-3 (89851fa); use chat50_fp32."
        cb = v0935.evaluate_cost_bars(
            unt_pri, [r["forms"]["primary"] for r in recs], [float(r["d_wt2_bos_nll"]) for r in recs], u_wt2_bos,
        )
        cb["entity_in_box_B_caveat_1624pt"] = "c2:entity_in_box:B (untouched 0.03125) cannot detect damage."
        w8_hits = sum(int((pr_map[s][w8_ix] == ans_arr[w8_ix]).sum()) for s in SEEDS_3)

        sy_vs_unt, sy_vs_u6b, sy_vs_w, sy_vs_w2 = {}, {}, {}, {}
        for lbl, ix in synth_slices:
            u_ok = {s: (t1_p0[ix] == ans_arr[ix]).astype(np.int64) for s in SEEDS_3}
            u6_ok = {s: (u6b_preds_pri[s][ix] == ans_arr[ix]).astype(np.int64) for s in SEEDS_3}
            w_ok = {s: (w_preds_pri[s][ix] == ans_arr[ix]).astype(np.int64) for s in SEEDS_3}
            w2_ok = {s: (w2_pr_map[s][ix] == ans_arr[ix]).astype(np.int64) for s in SEEDS_3}
            e_ok = {s: (pr_map[s][ix] == ans_arr[ix]).astype(np.int64) for s in SEEDS_3}
            sy_vs_unt[lbl] = iw_mod.paired_binary_boot_both(u_ok, e_ok, rsy_p, rsy_c)
            sy_vs_u6b[lbl] = iw_mod.paired_binary_boot_both(u6_ok, e_ok, rsy_p, rsy_c)
            sy_vs_w[lbl] = iw_mod.paired_binary_boot_both(w_ok, e_ok, rsy_p, rsy_c)
            sy_vs_w2[lbl] = iw_mod.paired_binary_boot_both(w2_ok, e_ok, rsy_p, rsy_c)

        ac7: dict[str, Any] = {}
        for fm in ("A", "B"):
            cn = f"c2:alias_chain:{fm}"
            ix = np.asarray(slice_indices[cn], dtype=np.int64)
            pm = [s4_mod.parse_alias_chain(raw_prompts[i], fm, str(records[i]["ans_str"]), str(records[i]["comp_str"])) for i in ix]
            ac7[cn] = {
                "note_1624pt": "alias_chain:A carries a hint comment." if fm == "A" else "alias_chain:B is the cleanest held-out cell (no hint line, 0.000 8-gram overlap).",
                "pooled": s4_mod.classify_alias_chain_7class(np.concatenate([pr_map[s][ix] for s in SEEDS_3]), pm * 3, tid_to_digit),
            }

        iv_p: dict[str, dict[str, Any]] = {"primary": {}, "raw": {}}
        for fm in ("primary", "raw"):
            for sk in skeys:
                ix = cix[sk]
                a_s = v_ans[ix]
                c_s = v_cmp[ix]
                u_t1 = {s: (unt_v[fm]["top1"][ix] == a_s).astype(np.int64) for s in SEEDS_3}
                u6_t1 = {s: (arms_v["UNION6_BROAD"][s][fm]["top1"][ix] == a_s).astype(np.int64) for s in SEEDS_3}
                w_t1 = {s: (arms_v["UNION6_VARIED_W"][s][fm]["top1"][ix] == a_s).astype(np.int64) for s in SEEDS_3}
                w2_t1 = {s: (arms_v[w2_v_key][s][fm]["top1"][ix] == a_s).astype(np.int64) for s in SEEDS_3}
                e_t1 = {s: (arms_v[arm_v_key][s][fm]["top1"][ix] == a_s).astype(np.int64) for s in SEEDS_3}
                e_d10 = {s: (arms_v[arm_v_key][s][fm]["d10_top1"][ix] == a_s).astype(np.int64) for s in SEEDS_3}
                w2_d10 = {s: (arms_v[w2_v_key][s][fm]["d10_top1"][ix] == a_s).astype(np.int64) for s in SEEDS_3}
                nd_s = [float(np.mean([int(x) not in d10_set for x in arms_v[arm_v_key][s][fm]["top1"][ix]])) for s in SEEDS_3]
                ms_s = [float(arms_v[arm_v_key][s][fm]["d10_mass"][ix].mean()) for s in SEEDS_3]
                cp_s = [float((arms_v[arm_v_key][s][fm]["top1"][ix] == c_s).mean()) for s in SEEDS_3]
                eh = sum(int(e_t1[s].sum()) for s in SEEDS_3)
                iv_p[fm][sk] = {
                    "n": int(ix.size),
                    "hits_of_3n": eh,
                    "w3_non_digit_rate_mean": round(float(np.mean(nd_s)), 6),
                    "w3_d10_mass_mean": round(float(np.mean(ms_s)), 6),
                    "w3_said_comp_top1_mean": round(float(np.mean(cp_s)), 6),
                    "top1_vs_untouched": iw_mod.paired_binary_boot_both(u_t1, e_t1, rv_p, rv_c),
                    "top1_vs_item_w2": iw_mod.paired_binary_boot_both(w2_t1, e_t1, rv_p, rv_c),
                    "top1_vs_item_w": iw_mod.paired_binary_boot_both(w_t1, e_t1, rv_p, rv_c),
                    "top1_vs_union6_broad": iw_mod.paired_binary_boot_both(u6_t1, e_t1, rv_p, rv_c),
                    "d10_companion_vs_item_w2": iw_mod.paired_binary_boot_both(w2_d10, e_d10, rv_p, rv_c),
                }

        kls = [float(fp32_map[f"s{s}"]["mean_kl_first32_full_vocab"]) for s in SEEDS_3]
        kls_r = [float(fp32_map[f"s{s}"]["mean_kl_first32_fp32ref_full_vocab"]) for s in SEEDS_3]
        id48s = [float(fp32_map[f"s{s}"]["frac_identical_tok_seq_48"]) for s in SEEDS_3]
        c50_m = float(np.mean(kls))
        w2_ref_c50 = EXPECTED_W2_CHAT50_S500_UNROUNDED if step_n == 500 else EXPECTED_W2_CHAT50_S1000_UNROUNDED
        return {
            "step": step_n,
            "group_summary": gs,
            "weak8_primary_hits_of_3840": w8_hits,
            "weak8_primary_unrounded": w8_hits / 3840.0,
            "cost_bars": cb,
            "alias_chain_7class_primary": ac7,
            "paired_synth_vs_untouched": sy_vs_unt,
            "paired_synth_vs_item_w2": sy_vs_w2,
            "paired_synth_vs_item_w": sy_vs_w,
            "paired_synth_vs_union6_broad": sy_vs_u6b,
            "item_v_paired": iv_p,
            "cosines_vs_item_w2_f64": w2_mod._compute_cosines(dp_map, w2_dp_map),
            "cosines_vs_item_w_f64": w2_mod._compute_cosines(dp_map, w_delta_paths),
            "cosines_vs_union6_broad_f64": w2_mod._compute_cosines(dp_map, u6b_delta_paths),
            "chat50_fp32": {
                "mean_kl_first32_full_vocab": float(f"{c50_m:.8e}"),
                "mean_kl_unrounded": c50_m,
                "ratio_vs_union6_broad": round(c50_m / EXPECTED_U6B_CHAT50_KL_UNROUNDED, 6),
                "ratio_vs_union6_broad_unrounded": c50_m / EXPECTED_U6B_CHAT50_KL_UNROUNDED,
                "ratio_vs_item_w2_matching_step": round(c50_m / w2_ref_c50, 6),
                "ratio_vs_item_w": round(c50_m / EXPECTED_W_CHAT50_KL_UNROUNDED, 6),
                "kl_seeds": kls,
                "mean_kl_fp32ref_full_vocab": float(f"{float(np.mean(kls_r)):.8e}"),
                "mean_id48_teacher_forced": round(float(np.mean(id48s)), 5),
                "id48_seeds": id48s,
                "per_seed_full": fp32_map,
            },
        }

    sum_500 = _summarize_ckpt(500, recs_500, preds_500, "W3_STEP500", "W2_STEP500", w2_preds_pri_500, w2_delta_paths_500, fp32_500, dp_500)
    sum_1000 = _summarize_ckpt(1000, recs_1000, preds_1000, "W3_STEP1000", "W2_STEP1000", w2_preds_pri_1000, w2_delta_paths_1000, fp32_1000, dp_1000)

    w3_t12_hits_1000 = int(sum_1000["item_v_paired"]["primary"]["V:T1_T2_pooled"]["hits_of_3n"])
    labels, referee = classify_item_w3_and_score_referee(
        int(sum_1000["weak8_primary_hits_of_3840"]),
        3840,
        int(sum_1000["cost_bars"]["n_missed_cost_bars"]),
        w3_t12_hits_1000,
        960,
        float(sum_1000["chat50_fp32"]["mean_kl_unrounded"]),
        float(monitor_curve["step_500"]["mean_kl_unrounded"]),
        float(monitor_curve["step_1000"]["mean_kl_unrounded"]),
        list(monitor_curve["step_500"]["kl_seeds"]),
        list(monitor_curve["step_1000"]["kl_seeds"]),
        w2_mon_ratio,
        EXPECTED_U6B_CHAT50_KL_UNROUNDED,
    )

    report = {
        "status": "OK",
        "schema_version": EVAL_SCHEMA_VERSION,
        "experiment": "item_w3_bigchat_kfac_1000steps",
        "group_name": GROUP_NAME,
        "authority_ref": "AUTHOR'S NOTE 2026-12-09 10:02 PT (Item W3)",
        "model_chat": f"google/gemma-4-E2B-it@{REV_E2B_IT}",
        "completion_provenance": {
            "mode": args.mode,
            "retraining_performed": (not is_complete_frozen),
            **(
                {
                    "training_commit": FROZEN_2016E50_COMMIT,
                    "training_script_sha256": FROZEN_2016E50_SCRIPT_SHA,
                    "training_run_log_sha256": FROZEN_2016E50_LOG_SHA,
                    "reason": (
                        "Run 2016e50 completed 100% of W3 K-FAC construction, 3-seed 1,000-step training, "
                        "full synthetic eval, Item V, fp32 chat50 KL, and 10-step KD fresh monitor, then "
                        "raised AttributeError on report-assembly line 1893. Zero-retraining complete_frozen "
                        "pins all 20 frozen 2016e50 artifacts by SHA-256 and recomputes Item V, fp32 chat50 "
                        "KL+id48, live fp32 KD fresh monitor at steps 500 & 1,000 (plus W2@500/1000 parity), "
                        "and all Phase 4 paired bootstraps & labels."
                    ),
                    "frozen_2016e50_kfac_sha256": FROZEN_2016E50_KFAC_SHA,
                    "frozen_2016e50_delta_shas_step500": {f"s{s}": FROZEN_2016E50_DELTA_SHAS_500[s] for s in SEEDS_3},
                    "frozen_2016e50_delta_shas_step1000": {f"s{s}": FROZEN_2016E50_DELTA_SHAS_1000[s] for s in SEEDS_3},
                    "frozen_2016e50_preds_shas_step500": {f"s{s}": FROZEN_2016E50_PREDS_SHAS_500[s] for s in SEEDS_3},
                    "frozen_2016e50_preds_shas_step1000": {f"s{s}": FROZEN_2016E50_PREDS_SHAS_1000[s] for s in SEEDS_3},
                    "frozen_2016e50_eval_shas_step500": {f"s{s}": FROZEN_2016E50_EVAL_SHAS_500[s] for s in SEEDS_3},
                    "frozen_2016e50_eval_shas_step1000": {f"s{s}": FROZEN_2016E50_EVAL_SHAS_1000[s] for s in SEEDS_3},
                }
                if is_complete_frozen
                else {}
            ),
        },
        "open_book_disclaimer": (
            "Exploratory open-book chat-model result on google/gemma-4-E2B-it. Zero paper/ edits. "
            "Penalty values are reliable only on their own pool; held-out chat50 KL and KD fresh-pool KL are reported."
        ),
        "zero_text_stored": True,
        "q_row_only_deltas_asserted": True,
        "allow_tf32": False,
        "ci_zero_eps_standing_rule": CI_ZERO_TOL,
        "one_factor_ablation_note": (
            "Identical to Item W2 (UNION6, VARIED_9600 w_mix_ids 3ce2ef4c, mu=2000 summed, 1,000 steps, LR=3e-4, "
            "warmup=30, cosine to 0.1x, seeds s101..s103) with ONE change: K-FAC chat component rebuilt on "
            "1,024 diverse human-curated prompts from argilla/databricks-dolly-15k-curated-en@4dcd1ded "
            "(16x of 93e324f1's 64, stratified 128 x 8 categories, strictly disjoint from chat50, KD fresh "
            "OASST2 pool, WT2 eval/Fisher/holdback, X_struct, eval, Item V, BROAD_9600, and VARIED_9600), "
            "keeping 93e324f1's exact component weights and scale-matched symmetrically on a fixed step-0 probe delta."
        ),
        "heads": [f"L{l}H{h}" for l, h in UNION6],
        "n_params": EXPECTED_U6B_PARAMS,
        "training_recipe": {
            "mix": "VARIED_9600_ITEM_W",
            "mix_n": 9600,
            "w_mix_ids_sha256": w2_mod.EXPECTED_W_MIX_IDS_SHA,
            "w_raw_prompts_sha256": w2_mod.EXPECTED_W_RAW_PROMPTS_SHA,
            "mode": "non_thinking_empty_think_block",
            "mu_summed": FROZEN_MU,
            "steps": W3_TOTAL_STEPS,
            "early_step": W3_EARLY_STEP,
            "monitor_steps": list(MONITOR_STEPS),
            "lr": FROZEN_LR,
            "warmup_steps": FROZEN_WARMUP_STEPS,
            "cosine_min_mult": FROZEN_COSINE_MIN_MULT,
            "seeds": list(SEEDS_3),
            "rng_seeds": [int(v0935.SEED_TRAIN_BASE_BROAD + s) for s in SEEDS_3],
        },
        "kfac_w3_bigchat_spec": {
            "saved_kfac_sha256": w3_kfac_sha,
            "component_weights_preserved_from_93e324f1": R0_WEIGHTS,
            "r0_93e324f1_rebuild_max_rel_diff": float(f"{max_rel_93:.3e}"),
            "r0_pool_hashes": r0_pool_hashes,
            "dolly_chat_pool_audit": dolly_audit,
            "scale_match_to_93e324f1": scale_meta,
            "kfac_psd_audit_w3": kfac_psd_w3,
            "pretraining_diagnostic_on_saved_deltas": pretrain_diag,
        },
        "kd_fresh_pool_monitor_every_100_steps": {
            "pool_audit": kd_fresh_audit,
            "zero_control_kl": 0.0,
            "zero_control_argmax_match": 1.0,
            "w2_live_parity_rel_diff_step500": float(f"{w2_mon_rel_500:.3e}"),
            "w2_live_parity_rel_diff_step1000": float(f"{w2_mon_rel_1000:.3e}"),
            "w2_reference_step500_kl_mean": float(f"{float(np.mean(w2_mon_500)):.8e}"),
            "w2_reference_step1000_kl_mean": float(f"{float(np.mean(w2_mon_1000)):.8e}"),
            "w2_reference_ratio_1000_over_500": round(w2_mon_ratio, 6),
            "w2_reference_ratio_1000_over_500_unrounded": w2_mon_ratio,
            "w3_curve": monitor_curve,
            "w3_ratio_1000_over_500": round(float(monitor_curve["step_1000"]["mean_kl_unrounded"]) / float(monitor_curve["step_500"]["mean_kl_unrounded"]), 6),
            "w3_ratio_1000_over_500_unrounded": float(monitor_curve["step_1000"]["mean_kl_unrounded"]) / float(monitor_curve["step_500"]["mean_kl_unrounded"]),
            "w3_train_stats_by_seed": {
                f"s{s}": {f"step_{st}": monitor_train_stats[s][st] for st in sorted(monitor_train_stats[s].keys())}
                for s in SEEDS_3
            },
        },
        "seeds": {
            "w_mix_gen_reused": w2_mod.SEED_W_GEN_REUSED,
            "r0_kfac_mc_reused": int(kd_mod.SEED_R0_KFAC_MC),
            "w3_dolly_pick": SEED_W3_DOLLY_PICK,
            "w3_probe": SEED_W3_PROBE,
            "w3_kfac_mc": SEED_W3_KFAC_MC,
            "w3_boot_synth_seedseq_spawn2": SEED_W3_BOOT_SYNTH,
            "w3_boot_v_pooled": SEED_W3_BOOT_V_POOL,
            "w3_boot_v_clustered": SEED_W3_BOOT_V_CLUST,
            "w3_unit": SEED_W3_UNIT,
            "n_boot": N_BOOT,
        },
        "upstream_hashes": {
            "item_w_report": w2_mod.EXPECTED_ITEM_W_REP_SHA,
            "item_w2_report": EXPECTED_W2_REPORT_SHA,
            "item_kd_report": EXPECTED_KD_REPORT_SHA,
            "ext_kfac_93e324f1": iw_mod.EXPECTED_EXT_KFAC_SHA,
            "argilla_dolly_15k_curated_en_parquet": EXPECTED_DOLLY_SHA,
            "kd_fresh_chat_jsonl": EXPECTED_KD_FRESH_FILE_SHA,
            "chat50_prompt_ids": chat50_sha,
            "w_mix_ids_sha256": w2_mod.EXPECTED_W_MIX_IDS_SHA,
        },
        "saved_deltas_sha256": {"step500": sha_500, "step1000": sha_1000},
        "parity_and_controls": {
            "item_v_exact_parity_vs_W_and_W2": True,
            "item_v_zero_control_post_diff": z_post_diff,
            "chat50_zero_control_kl": 0.0,
            "chat50_zero_control_id48": 1.0,
            "chat50_u6b_s101_abs_diff": float(f"{u6_c50_diff:.3e}"),
            "chat50_w_s101_abs_diff": float(f"{w_c50_diff:.3e}"),
            "chat50_w2_s101_abs_diff": float(f"{w2_c50_diff:.3e}"),
            "chat50_reference_meta": fp32_meta,
            "all_15_upstream_deltas_untouched_post_run": True,
        },
        "wt2_baselines": {"with_bos": u_wt2_bos, "without_bos": u_wt2_raw},
        "labels_1002pt": labels,
        "referee_scorecard_1002pt": referee,
        "step_500_eval": sum_500,
        "step_1000_eval": sum_1000,
        "env": {"python": platform.python_version()},
        "post_unload_vram_mb": resid_mb,
        "elapsed_sec": round(time.time() - t0, 2),
        "script_sha256": old_s2.sha256_file(Path(__file__)),
    }

    rep_str = json.dumps(report, allow_nan=False)
    iw_mod._assert_no_privacy_leak(rep_str, "item_w3_report")
    old_s2.atomic_write_json(rep_path, report)
    rsha = old_s2.sha256_file(rep_path)
    p10_v = sum_1000["item_v_paired"]["primary"]
    r10_v = sum_1000["item_v_paired"]["raw"]
    print(
        f"\n[DONE ITEM W3] {rep_path.name} ({rep_path.stat().st_size} B, SHA={rsha}) in {report['elapsed_sec']:.1f}s | "
        f"s500 W8={sum_500['weak8_primary_unrounded']:.4f} T12={sum_500['item_v_paired']['primary']['V:T1_T2_pooled']['hits_of_3n']/960:.4f} "
        f"c50={sum_500['chat50_fp32']['mean_kl_unrounded']:.4e} mon={monitor_curve['step_500']['mean_kl_unrounded']:.4e} | "
        f"s1000 W8={sum_1000['weak8_primary_unrounded']:.4f} miss={sum_1000['cost_bars']['n_missed_cost_bars']} "
        f"T12={w3_t12_hits_1000/960:.4f} S3 pri={p10_v['V:S3_scope_return']['hits_of_3n']/(3*p10_v['V:S3_scope_return']['n']):.4f} "
        f"raw={r10_v['V:S3_scope_return']['hits_of_3n']/(3*r10_v['V:S3_scope_return']['n']):.4f} "
        f"c50={sum_1000['chat50_fp32']['mean_kl_unrounded']:.4e} ({sum_1000['chat50_fp32']['ratio_vs_union6_broad']:.3f}x U6B) "
        f"mon={monitor_curve['step_1000']['mean_kl_unrounded']:.4e} ({labels['inputs']['monitor_ratio_1000_over_500']:.3f}x vs W2 {w2_mon_ratio:.3f}x) | "
        f"W3_PASS={labels['W3_PASS']} W3_LEAK_CLOSED={labels['W3_LEAK_CLOSED']} ref={referee['score_str']} | post_vram={resid_mb:.2f} MB",
        flush=True,
    )


def main() -> None:
    ap = argparse.ArgumentParser(description="Item W3: UNION6 VARIED_9600 1,000 steps with 1,024-prompt Dolly-15k chat K-FAC (3 seeds).")
    ap.add_argument("--mode", choices=("self_test", "run", "complete_frozen"), required=True)
    ap.add_argument("--report-path", default=None)
    args = ap.parse_args()
    if args.mode == "self_test":
        mode_self_test()
    else:
        mode_run(args)


if __name__ == "__main__":
    main()
