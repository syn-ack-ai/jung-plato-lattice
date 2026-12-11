#!/usr/bin/env python3
"""AUTHOR'S NOTE 2026-12-09 11:58 PT — Item W3S:
Same source, small pool (training, 3 seeds; exploratory, open-book, zero paper/ diffs).

Separates chat pool SIZE vs chat pool SOURCE between Item W2 (64 cal_local prompts) and
Item W3 (1,024 curated Dolly-15k prompts):
  - Identical recipe to Item W3 (UNION6 heads, W's varied mix w_mix_ids 3ce2ef4c, 1,000 steps,
    mu=2000 summed across heads, LR=3e-4, warmup=30, cosine to 0.1x over 1,000 steps, seeds
    s101..s103 paired, non-thinking empty think block, Q-row-only asserted, TF32 off), inheriting
    the 9eea4e6/24c9998 report path (fixed model_chat; 10-step monitor written straight to JSON).
  - ONE change: K-FAC chat component is built on 64 prompts drawn from W3's exact 1,024-prompt
    curated Dolly pool (argilla/databricks-dolly-15k-curated-en@4dcd1ded, stratified 8 x 8
    categories, SEED_W3S_PICK = 20262909), keeping 93e324f1's exact component weights
    (WT2 1024/3168, chat 1024/3168, X_struct 1120/3168) and the exact same fixed step-0 probe
    scale-match (SEED_W3_PROBE = 20262903; sqrt(s) & post_match_rel_err logged).

Monitor (report-only curve, written straight to JSON):
  - True IEEE fp32 KL on Item KD's frozen 100-prompt fresh OASST2 pool (3,169 positions,
    full_seqs_sha256 = 3f9ae2f8...) every 100 steps (steps 100..1,000, 3 seeds), plus W3S
    1,000/500 ratio alongside W3 (1.444340x) and W2 (1.884065x).

Eval at steps 500 and 1,000:
  - Full UNION6_BROAD synthetic eval, Item V cells (primary and raw), IEEE fp32 chat50 KL + id48.
  - Paired vs W3 and W2: 95% prompt-resampled bootstrap CIs (prompts resampled, seeds paired,
    10,000 reps, > 1e-12 CI exclusion rule) on chat50 KL and KD fresh KL.

Zero-training companions (in the W3S report):
  1) In-pool fp32 KL on the 64 W3S prompts vs KD fresh-pool KL, at steps 500 and 1,000, for BOTH
     W3S and W3 (the 64 are strictly inside W3's 1,024-prompt pool too), reporting both first-32
     reply positions (matching KD fresh protocol) and K-FAC-16 guarded positions, with in-pool/fresh gap.
  2) Per-pool step-0 penalty values on frozen deltas (descriptive; informs W3b, cannot decide it):
     each build's deltas under its own unmixed factors (X_struct only, WT2 only, chat only), plus
     the 2 x 2 chat cross-scoring table: W3@500/1000 and W3S@500/1000 deltas under chat_1024
     (W3's) AND under chat_64 (W3S's).

Official Labels (11:58 PT, 3-seed means, chat50 fp32 KL at step 1,000):
  - SIZE_DRIVES: W3S >= 2.0x W3 (5.6164e-5) AND all 3 W3S seeds > W3's highest seed (2.98626e-5).
  - SOURCE_DRIVES: W3S <= 1.25x W3 (3.5102e-5).
  - Otherwise MIXED. Step-500 and KD fresh ratios reported alongside.

Blind Referee Prediction (verbatim from AUTHOR'S NOTE 2026-12-09 11:58 PT):
  - W3S-P1 (moderate confidence): SIZE_DRIVES.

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
import subprocess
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
import run_exploratory_gemma4_e2b_it_item_w3_bigchat_kfac_cuda as w3_mod  # noqa: E402
import run_exploratory_gemma4_e2b_it_item_w_varied_surface_cuda as iw_mod  # noqa: E402
import run_exploratory_gemma4_e2b_it_shead_d0_curvature_cuda as sd0_mod  # noqa: E402
import run_exploratory_gemma4_e2b_it_shead_followups_cuda as fu_mod  # noqa: E402
import run_exploratory_gemma4_e2b_it_step0b_and_m2b_qnear_cuda as s0b_mod  # noqa: E402
import run_exploratory_gemma4_e2b_it_step4_m4_testa_cuda as s4_mod  # noqa: E402
import run_exploratory_gemma4_e2b_it_testb_replay_fisher_cuda as tb_mod  # noqa: E402
import run_exploratory_gemma4_e2b_it_testd_d0_curvature_cuda as d0_mod  # noqa: E402
import run_exploratory_gemma4_e2b_repair_pilot_cuda as gp_mod  # noqa: E402

REV_E2B_IT = g1_mod.REV_E2B_IT
EXPECTED_REV_E2B_IT = w3_mod.EXPECTED_REV_E2B_IT
BOS_ID = int(g1_mod.BOS_ID)
PAD_ID = int(g1_mod.PAD_ID)
START_LAYER = 15

EVAL_SCHEMA_VERSION = "gemma4_e2b_it_item_w3s_small_dolly64_kfac_v1_1158pt"
GROUP_NAME = "UNION6_VARIED_W3S"
SEEDS_3: tuple[int, int, int] = w3_mod.SEEDS_3
UNION6: tuple[tuple[int, int], ...] = w3_mod.UNION6
UNION6_LAYERS: tuple[int, ...] = w3_mod.UNION6_LAYERS
EXPECTED_U6B_PARAMS = w3_mod.EXPECTED_U6B_PARAMS

FROZEN_MU = w3_mod.FROZEN_MU
W3S_TOTAL_STEPS = w3_mod.W3_TOTAL_STEPS
W3S_EARLY_STEP = w3_mod.W3_EARLY_STEP
MONITOR_STEPS: tuple[int, ...] = w3_mod.MONITOR_STEPS
FROZEN_LR = w3_mod.FROZEN_LR
FROZEN_WARMUP_STEPS = w3_mod.FROZEN_WARMUP_STEPS
FROZEN_COSINE_MIN_MULT = w3_mod.FROZEN_COSINE_MIN_MULT
R0_WEIGHTS: dict[str, float] = dict(w3_mod.R0_WEIGHTS)
DOLLY_CATEGORIES_8: tuple[str, ...] = w3_mod.DOLLY_CATEGORIES_8
TABLE_2_CELLS: tuple[str, str] = iw_mod.TABLE_2_CELLS

# Small curated Dolly pool spec: 64 prompts drawn from W3's exact 1,024-prompt pool (8 x 8 categories)
N_W3S_PER_CAT = 8
N_W3S_TOTAL = N_W3S_PER_CAT * len(DOLLY_CATEGORIES_8)  # 64
CHAT_W3S_MAX_NEW = w3_mod.CHAT_W3_MAX_NEW  # 48
W3S_MC_SAMPLES = w3_mod.W3_MC_SAMPLES  # 2

# Pinned committed Item W3 (24c9998 / 25d71405) reference SHAs and anchors
EXPECTED_W3_REPORT_SHA = "25d7140551de58a8e050c4ce5c042a8cfd987185cb317439d57dbd6c15e62e27"
EXPECTED_W3_KFAC_SHA = w3_mod.FROZEN_2016E50_KFAC_SHA
EXPECTED_W3_DELTA_SHAS_500 = dict(w3_mod.FROZEN_2016E50_DELTA_SHAS_500)
EXPECTED_W3_DELTA_SHAS_1000 = dict(w3_mod.FROZEN_2016E50_DELTA_SHAS_1000)
EXPECTED_W3_PREDS_SHAS_500 = dict(w3_mod.FROZEN_2016E50_PREDS_SHAS_500)
EXPECTED_W3_PREDS_SHAS_1000 = dict(w3_mod.FROZEN_2016E50_PREDS_SHAS_1000)
EXPECTED_W3_DOLLY_PROMPT_IDS_SHA = "54951f77ecdac24ffd3d72b08c8677881a5aba6320209619ecaea8457637f724"
EXPECTED_W3_DOLLY_ROW_IDXS_SHA = "c06bb69675ff50aa87ab61996822c101272af094796c5e7ce6084472a76c9c2b"
EXPECTED_W3_DOLLY_FULL_SEQS_SHA = "7182fc35113961ce7cd5837e19153fa5d0c8b57c01ecd75a93f65b4604f752fd"
EXPECTED_W3_CHAT_POS_COUNT = 16082
EXPECTED_R0_CHAT_POS_COUNT = 1024

# Exact committed W3 & W2 KL anchors (for live parity assertions & 11:58 PT labels)
EXPECTED_W3_CHAT50_S500_UNROUNDED = 2.3086326866666667e-05
EXPECTED_W3_CHAT50_S500_SEEDS: tuple[float, float, float] = (2.61812866e-05, 2.00411863e-05, 2.30365077e-05)
EXPECTED_W3_CHAT50_S1000_UNROUNDED = 2.8081867999999995e-05
EXPECTED_W3_CHAT50_S1000_SEEDS: tuple[float, float, float] = (2.73497945e-05, 2.9862605e-05, 2.70332045e-05)
EXPECTED_W3_CHAT50_S1000_MAX_SEED = max(EXPECTED_W3_CHAT50_S1000_SEEDS)  # 2.9862605e-05
EXPECTED_W3_MON_S500_UNROUNDED = 3.4200114346432596e-05
EXPECTED_W3_MON_S500_SEEDS: tuple[float, float, float] = (
    3.560839692891896e-05,
    3.228679783877475e-05,
    3.4705148271604075e-05,
)
EXPECTED_W3_MON_S1000_UNROUNDED = 4.93965766687247e-05
EXPECTED_W3_MON_S1000_SEEDS: tuple[float, float, float] = (
    4.9702493500547406e-05,
    5.7072854008366844e-05,
    4.141438249725984e-05,
)
EXPECTED_W2_CHAT50_S500_UNROUNDED = w3_mod.EXPECTED_W2_CHAT50_S500_UNROUNDED
EXPECTED_W2_CHAT50_S1000_UNROUNDED = w3_mod.EXPECTED_W2_CHAT50_S1000_UNROUNDED

# Official 11:58 PT label thresholds (both exact unrounded & note literals checked)
LABEL_SIZE_RATIO_MIN = 2.0
LABEL_SOURCE_RATIO_MAX = 1.25
LABEL_NOTE_SIZE_THRESH = 5.6164e-5
LABEL_NOTE_W3_MAX_SEED = 2.98626e-5
LABEL_NOTE_SOURCE_THRESH = 3.5102e-5

N_BOOT = 10_000
CI_ZERO_TOL = 1e-12

# Disjoint Seed Registry (prior max W3 = 20262908; SEED_W3S_PICK = 20262909 specified by Author)
SEED_W3S_PICK = 20262909
SEED_W3S_KFAC_MC = 20262910
SEED_W3S_BOOT_SYNTH = 20262911
SEED_W3S_BOOT_V_POOL = 20262912
SEED_W3S_BOOT_V_CLUST = 20262913
SEED_W3S_BOOT_KL = 20262914
SEED_W3S_UNIT = 20262915

REFEREE_PREDICTION_VERBATIM: dict[str, dict[str, str]] = {
    "W3S-P1": {"verbatim": "W3S-P1 (moderate confidence): SIZE_DRIVES.", "confidence": "moderate"},
}


def default_report_path() -> Path:
    return SCRIPT_DIR.parent / "v4_reasoning_unlock" / "exploratory_gemma4_e2b_it_item_w3s_small_dolly64_kfac_report.json"


def default_out_dir() -> Path:
    return Path.home() / "systemone" / "saved_livesync_ckpts" / "gemma4_e2b_it_item_w3s_small_dolly64"


def assert_gpu_power_cap_le_300w(max_w: float = 300.01) -> float:
    """Refuse GPU work if nvidia-smi reports power.limit > 300 W (11:58 PT hardware rule)."""
    out = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=power.limit", "--format=csv,noheader,nounits"],
        text=True,
    )
    vals = [float(line.strip()) for line in out.splitlines() if line.strip()]
    assert vals, "HARD_BLOCK: nvidia-smi returned no GPU power.limit values!"
    mx = max(vals)
    assert mx <= max_w, f"HARD_BLOCK: GPU power.limit {mx:.2f} W exceeds 300 W cap!"
    return mx


def accumulate_chat_kfac_streaming_any_n(
    lm: Any,
    W_lm: Any,
    softcap: float,
    start_layer: int,
    full_seqs: list[list[int]],
    prompt_lens: list[int],
    mc_samples: int,
    seed: int,
    dev: Any,
    chunk_size: int = w3_mod.CHAT_STREAM_CHUNK_N,
    min_prompts: int = 1,
    min_pos: int = 1,
) -> dict[str, Any]:
    """Streaming true-Fisher K-FAC accumulation over any chat pool size (identical math to w3_mod/KD/93e324f1)."""
    import torch
    import torch.nn.functional as F

    assert len(full_seqs) == len(prompt_lens) and len(full_seqs) >= min_prompts
    D = int(lm.config.hidden_size)
    A_acc = {li: torch.zeros((D, D), dtype=torch.float64) for li in UNION6_LAYERS}
    G_acc = {(l, h): torch.zeros((w3_mod.EXPECTED_HEAD_DIMS_U6[l], w3_mod.EXPECTED_HEAD_DIMS_U6[l]), dtype=torch.float64) for l, h in UNION6}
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
                k_take = min(w3_mod.CHAT_W3_POS_PER, hi_p - lo + 1)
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
                    hd = w3_mod.EXPECTED_HEAD_DIMS_U6[li]
                    g = dq_leaves[li].grad.detach().view(M, w3_mod.N_Q_HEADS, hd).to(torch.float64)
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

    assert pos_cnt >= min_pos and draw_cnt == pos_cnt * mc_samples, (pos_cnt, draw_cnt, mc_samples, min_pos)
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


def build_w3s_64_subset_from_w3_1024(
    gtok: Any,
    dolly_path: Path,
    forbid_sets: dict[str, list[str]],
    forbid_id_lists: dict[str, list[list[int]]],
    expected_w3_prompt_ids: list[list[int]],
    n_per_cat: int = N_W3S_PER_CAT,
    seed: int = SEED_W3S_PICK,
) -> tuple[list[list[int]], list[int], dict[str, Any]]:
    """Deterministically draw 64 prompts (8 x 8 categories) strictly inside W3's exact 1,024-prompt curated Dolly pool."""
    import pyarrow.parquet as pq

    assert dolly_path.is_file() and old_s2.sha256_file(dolly_path) == w3_mod.EXPECTED_DOLLY_SHA
    forbid_exact = {k: {w3_mod._norm_ws(x) for x in vs if str(x).strip()} for k, vs in forbid_sets.items()}
    forbid_g12: dict[str, set[tuple[str, ...]]] = {}
    for k, vs in forbid_sets.items():
        gs: set[tuple[str, ...]] = set()
        for x in vs:
            gs |= w3_mod._grams12(str(x))
        forbid_g12[k] = gs
    all_forbid_exact = set().union(*forbid_exact.values()) if forbid_exact else set()
    all_forbid_g12 = set().union(*forbid_g12.values()) if forbid_g12 else set()
    forbid_id_tuples = {k: {tuple(ids) for ids in ls} for k, ls in forbid_id_lists.items()}
    all_forbid_ids = set().union(*forbid_id_tuples.values()) if forbid_id_tuples else set()

    tbl = pq.read_table(dolly_path)
    cols = tbl.to_pydict()
    cats_col = cols["category"]
    orig_i_col = cols["original-instruction"]
    orig_c_col = cols["original-context"]
    new_i_col = cols["new-instruction"]
    new_c_col = cols["new-context"]

    by_cat: dict[str, list[tuple[int, str, list[int]]]] = {c: [] for c in DOLLY_CATEGORIES_8}
    seen_norm: set[str] = set()
    for idx in range(int(tbl.num_rows)):
        cat = str(cats_col[idx] or "").strip()
        if cat not in by_cat:
            continue
        inst = w3_mod._extract_argilla_curated_text(new_i_col[idx], orig_i_col[idx])
        ctx = w3_mod._extract_argilla_curated_text(new_c_col[idx], orig_c_col[idx])
        req = inst if not ctx else f"{inst}\n\n{ctx}"
        if not (15 <= len(req) <= 600):
            continue
        nr = w3_mod._norm_ws(req)
        if nr in seen_norm:
            continue
        if (nr in all_forbid_exact) or bool(w3_mod._grams12(req) & all_forbid_g12):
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
            continue
        seen_norm.add(nr)
        by_cat[cat].append((idx, req, ids))

    # Reproduce W3's exact 1,024 selection & verify element-for-element equality
    rng_w3 = np.random.default_rng(int(w3_mod.SEED_W3_DOLLY_PICK))
    w3_picked: list[tuple[int, str, str, list[int]]] = []
    for cat in DOLLY_CATEGORIES_8:
        cands = by_cat[cat]
        assert len(cands) >= w3_mod.N_CHAT_PER_CAT
        order = rng_w3.permutation(len(cands))[: w3_mod.N_CHAT_PER_CAT].tolist()
        for oi in order:
            r_idx, req, ids = cands[oi]
            w3_picked.append((r_idx, cat, req, ids))
    w3_order = rng_w3.permutation(len(w3_picked)).tolist()
    w3_picked = [w3_picked[i] for i in w3_order]

    w3_ids = [x[3] for x in w3_picked]
    w3_row_idxs = [int(x[0]) for x in w3_picked]
    assert w3_ids == expected_w3_prompt_ids, "W3 1,024-prompt reconstruction mismatch!"
    assert v0935.sha256_id_lists(w3_ids) == EXPECTED_W3_DOLLY_PROMPT_IDS_SHA
    assert w3_mod._sha256_json(w3_row_idxs) == EXPECTED_W3_DOLLY_ROW_IDXS_SHA

    # Group W3's 1,024 items by category (preserving W3 order), then draw 8 x 8 with SEED_W3S_PICK
    w3_by_cat: dict[str, list[tuple[int, int, str, str, list[int]]]] = {c: [] for c in DOLLY_CATEGORIES_8}
    for w3_pos, (r_idx, cat, req, ids) in enumerate(w3_picked):
        w3_by_cat[cat].append((w3_pos, r_idx, cat, req, ids))
    assert all(len(w3_by_cat[c]) == w3_mod.N_CHAT_PER_CAT for c in DOLLY_CATEGORIES_8)

    rng_s = np.random.default_rng(int(seed))
    sub_meta: list[tuple[int, int, str, str, list[int]]] = []
    for cat in DOLLY_CATEGORIES_8:
        pool_c = w3_by_cat[cat]
        pick_c = rng_s.permutation(len(pool_c))[:n_per_cat].tolist()
        for pi in pick_c:
            sub_meta.append(pool_c[pi])
    sub_order = rng_s.permutation(len(sub_meta)).tolist()
    sub_meta = [sub_meta[i] for i in sub_order]

    w3s_indices_in_w3 = [int(x[0]) for x in sub_meta]
    w3s_row_idxs = [int(x[1]) for x in sub_meta]
    w3s_cats = Counter(x[2] for x in sub_meta)
    w3s_reqs = [x[3] for x in sub_meta]
    w3s_ids = [x[4] for x in sub_meta]

    assert len(w3s_ids) == n_per_cat * len(DOLLY_CATEGORIES_8) == N_W3S_TOTAL
    assert len(set(w3s_indices_in_w3)) == N_W3S_TOTAL
    assert all(w3s_cats[c] == n_per_cat for c in DOLLY_CATEGORIES_8)
    assert all(w3s_ids[j] == expected_w3_prompt_ids[w3s_indices_in_w3[j]] for j in range(N_W3S_TOTAL))

    exact_ov = {k: sum(1 for r in w3s_reqs if w3_mod._norm_ws(r) in forbid_exact[k]) for k in forbid_sets}
    ng12_ov = {k: sum(1 for r in w3s_reqs if bool(w3_mod._grams12(r) & forbid_g12[k])) for k in forbid_sets}
    tok_ov = {k: sum(1 for ids in w3s_ids if tuple(ids) in forbid_id_tuples[k]) for k in forbid_id_lists}
    assert all(v == 0 for v in exact_ov.values()), exact_ov
    assert all(v == 0 for v in ng12_ov.values()), ng12_ov
    assert all(v == 0 for v in tok_ov.values()), tok_ov

    lens = [len(x) for x in w3s_ids]
    audit = {
        "parent_pool": "Item W3 exact 1,024-prompt curated Dolly pool (54951f77ecda...)",
        "parent_w3_prompt_ids_sha256": EXPECTED_W3_DOLLY_PROMPT_IDS_SHA,
        "parent_w3_row_indices_sha256": EXPECTED_W3_DOLLY_ROW_IDXS_SHA,
        "pick_seed": int(seed),
        "n_prompts": len(w3s_ids),
        "strict_subset_of_w3_1024_verified": True,
        "selected_by_category": {c: int(w3s_cats[c]) for c in DOLLY_CATEGORIES_8},
        "w3_indices_sha256": w3_mod._sha256_json(w3s_indices_in_w3),
        "source_row_indices_sha256": w3_mod._sha256_json(w3s_row_idxs),
        "prompt_ids_sha256": v0935.sha256_id_lists(w3s_ids),
        "prompt_tok_len_min": int(min(lens)),
        "prompt_tok_len_median": int(np.median(lens)),
        "prompt_tok_len_max": int(max(lens)),
        "exact_overlap_counts": exact_ov,
        "ngram12_overlap_counts": ng12_ov,
        "token_id_overlap_counts": tok_ov,
    }
    return w3s_ids, w3s_indices_in_w3, audit


def fp32_per_token_kl_and_argmax(
    h0_f32: Any,
    ht_f32: Any,
    W_f32: Any,
    softcap: float,
    chunk: int = 32,
) -> dict[str, Any]:
    """Exact fp32 matmul + fp32 softcap + fp64 full-vocab & top-32 KL(p_0 || p_t) per token + argmax ids."""
    import torch
    import torch.nn.functional as F

    assert h0_f32.shape == ht_f32.shape and int(h0_f32.shape[0]) > 0
    n = int(h0_f32.shape[0])
    kl_full_arr = np.empty((n,), dtype=np.float64)
    kl_top32_sum = 0.0
    arg0_list: list[int] = []
    argt_list: list[int] = []
    dev = W_f32.device
    sc = float(softcap)
    with torch.inference_mode():
        for st in range(0, n, chunk):
            en = min(st + chunk, n)
            x0 = h0_f32[st:en].to(dev, dtype=torch.float32)
            xt = ht_f32[st:en].to(dev, dtype=torch.float32)
            l0 = gp_mod.apply_softcap(F.linear(x0, W_f32), sc).to(torch.float64)
            lt = gp_mod.apply_softcap(F.linear(xt, W_f32), sc).to(torch.float64)
            lp0 = F.log_softmax(l0, dim=-1)
            lpt = F.log_softmax(lt, dim=-1)
            p0 = lp0.exp()
            kl_tok = (p0 * (lp0 - lpt)).sum(dim=-1).clamp_min(0.0)
            kl_full_arr[st:en] = kl_tok.cpu().numpy()
            tidx = torch.topk(l0, k=32, dim=-1).indices
            lp0_k = F.log_softmax(torch.gather(l0, -1, tidx), dim=-1)
            lpt_k = F.log_softmax(torch.gather(lt, -1, tidx), dim=-1)
            kl_k = (lp0_k.exp() * (lp0_k - lpt_k)).sum(dim=-1).clamp_min(0.0)
            kl_top32_sum += float(kl_k.sum().item())
            arg0_list.extend(l0.argmax(dim=-1).cpu().tolist())
            argt_list.extend(lt.argmax(dim=-1).cpu().tolist())
            del x0, xt, l0, lt, lp0, lpt, p0, kl_tok, tidx, lp0_k, lpt_k, kl_k
    return {
        "n_toks": n,
        "kl_per_tok": kl_full_arr,
        "mean_kl_full_vocab": float(kl_full_arr.sum() / float(n)),
        "mean_kl_top32": kl_top32_sum / float(n),
        "arg0": arg0_list,
        "argt": argt_list,
    }


def aggregate_per_prompt_kl(kl_per_tok: np.ndarray, prompt_lens: list[int]) -> tuple[np.ndarray, np.ndarray]:
    """Slice flat per-token fp64 KL vector into exact per-prompt (kl_sum, n_tok) arrays."""
    lens_arr = np.asarray(prompt_lens, dtype=np.int64)
    assert int(lens_arr.sum()) == int(kl_per_tok.size), (int(lens_arr.sum()), int(kl_per_tok.size))
    sums = np.empty((len(prompt_lens),), dtype=np.float64)
    off = 0
    for i, ln in enumerate(prompt_lens):
        sums[i] = float(kl_per_tok[off : off + ln].sum()) if ln > 0 else 0.0
        off += ln
    assert off == int(kl_per_tok.size)
    return sums, lens_arr


def eval_chat50_fp32_with_per_prompt(
    ctx: dict[str, Any],
    lm_ref: Any,
    dq: dict[tuple[int, int], Any],
    dev: Any,
    scale: float = 1.0,
) -> tuple[dict[str, Any], np.ndarray, np.ndarray]:
    """Exact 89851fa fp32 chat50 evaluation returning BOTH full scalar dict AND exact 50-prompt (kl_sum, n_tok)."""
    sl = ctx["start_layer"]
    layers_f32 = ctx["layers_f32"]
    norm_f32 = ctx["norm_f32"]
    W_f32 = ctx["W_f32"]
    orig_q_f32 = ctx["orig_q_f32"]
    sc_val = ctx["softcap"]

    active_hds = tuple(dq.keys()) if scale != 0.0 else ()
    sd0_mod.apply_scaled_delta_fp32_tail(layers_f32, orig_q_f32, sl, dq, scale, dev)
    assert sd0_mod.verify_fp32_untargeted_exact(layers_f32, orig_q_f32, sl, active_hds) is True

    ht_b = c50_mod.extract_ranges_fp32(layers_f32, norm_f32, lm_ref, ctx["blks_bf16_ref"], ctx["tf_ranges_bf16"], sl, dev)
    kb = fp32_per_token_kl_and_argmax(ctx["h0_bf16ref"], ht_b, W_f32, sc_val)
    mb = c50_mod.compute_exact_greedy_match_from_argmax(kb["arg0"], kb["argt"], ctx["tf_lens_bf16"], cap_toks=g2s1_mod.CHAT_COST_KL_TOKS)
    p_sums, p_lens = aggregate_per_prompt_kl(kb["kl_per_tok"], list(ctx["tf_lens_bf16"]))
    assert len(p_sums) == 50 and abs(float(p_sums.sum() / p_lens.sum()) - kb["mean_kl_full_vocab"]) <= 1e-15

    ht_f = c50_mod.extract_ranges_fp32(layers_f32, norm_f32, lm_ref, ctx["blks_fp32_full"], ctx["full_ranges_fp32"], sl, dev)
    kf = c50_mod.fp32_kl_and_argmax_from_hidden(ctx["h0_fp32full"], ht_f, W_f32, sc_val)
    mf48_h0 = c50_mod.compute_exact_greedy_match_from_argmax(kf["arg0"], kf["argt"], ctx["full_lens_fp32"], cap_toks=g2s1_mod.CHAT_COST_MAX_NEW)
    mf32_h0 = c50_mod.compute_exact_greedy_match_from_argmax(kf["arg0"], kf["argt"], ctx["full_lens_fp32"], cap_toks=g2s1_mod.CHAT_COST_KL_TOKS)
    mf48_gen = c50_mod.compute_exact_greedy_match_from_argmax(ctx["target_flat_fp32"], kf["argt"], ctx["full_lens_fp32"], cap_toks=g2s1_mod.CHAT_COST_MAX_NEW)
    idx32 = ctx["idx_fp32_32_t"]
    kf32 = c50_mod.fp32_kl_and_argmax_from_hidden(ctx["h0_fp32full"][idx32], ht_f[idx32], W_f32, sc_val)

    sd0_mod.apply_scaled_delta_fp32_tail(layers_f32, orig_q_f32, sl, {}, 0.0, dev)
    del ht_b, ht_f

    res = {
        "mean_kl_first32_full_vocab": float(f"{kb['mean_kl_full_vocab']:.8e}"),
        "mean_kl_first32_full_vocab_unrounded": float(kb["mean_kl_full_vocab"]),
        "mean_kl_first32_top32": float(f"{kb['mean_kl_top32']:.8e}"),
        "mean_kl_first32_fp32ref_full_vocab": float(f"{kf32['mean_kl_full_vocab']:.8e}"),
        "mean_kl_full48_fp32ref_full_vocab": float(f"{kf['mean_kl_full_vocab']:.8e}"),
        "frac_identical_tok_seq_48": mf48_h0["frac_identical"],
        "n_identical_tok_seq_48": mf48_h0["n_identical"],
        "mean_first_div_48": mf48_h0["mean_first_div"],
        "tok_match_rate_48": mf48_h0["tok_match_rate"],
        "frac_identical_tok_seq_32": mf32_h0["frac_identical"],
        "frac_identical_vs_fp32_gen_48": mf48_gen["frac_identical"],
        "tf_seq_match_on_bf16_ref32": mb["frac_identical"],
        "tf_tok_match_on_bf16_ref32": mb["tok_match_rate"],
    }
    return res, p_sums, p_lens


def paired_prompt_kl_bootstrap(
    base_sums_by_seed: dict[int, np.ndarray],
    edit_sums_by_seed: dict[int, np.ndarray],
    n_tok_per_prompt: np.ndarray,
    rng: np.random.Generator,
    n_boot: int = N_BOOT,
) -> dict[str, Any]:
    """Paired prompt-resampled 95% bootstrap (prompts resampled, seeds paired) for token-weighted mean KL."""
    assert set(base_sums_by_seed.keys()) == set(SEEDS_3) and set(edit_sums_by_seed.keys()) == set(SEEDS_3)
    n_p = int(n_tok_per_prompt.size)
    assert n_p > 0 and int(n_tok_per_prompt.sum()) > 0
    for s in SEEDS_3:
        assert base_sums_by_seed[s].shape == (n_p,) and edit_sums_by_seed[s].shape == (n_p,)
    tot_tok = float(n_tok_per_prompt.sum())

    base_seeds = [float(base_sums_by_seed[s].sum() / tot_tok) for s in SEEDS_3]
    edit_seeds = [float(edit_sums_by_seed[s].sum() / tot_tok) for s in SEEDS_3]
    base_bar = np.mean([base_sums_by_seed[s] for s in SEEDS_3], axis=0)
    edit_bar = np.mean([edit_sums_by_seed[s] for s in SEEDS_3], axis=0)
    base_mean = float(base_bar.sum() / tot_tok)
    edit_mean = float(edit_bar.sum() / tot_tok)
    diff_mean = edit_mean - base_mean
    ratio_mean = edit_mean / base_mean if base_mean > 0.0 else float("nan")

    idx = rng.integers(0, n_p, size=(int(n_boot), n_p))
    tok_b = n_tok_per_prompt[idx].sum(axis=1).astype(np.float64)
    assert float(tok_b.min()) > 0.0, "Zero-token bootstrap replicate encountered!"
    mu_b_base = base_bar[idx].sum(axis=1) / tok_b
    mu_b_edit = edit_bar[idx].sum(axis=1) / tok_b
    diff_b = mu_b_edit - mu_b_base
    lo_d, hi_d = [float(x) for x in np.quantile(diff_b, [0.025, 0.975])]
    ex0 = bool((lo_d > CI_ZERO_TOL) or (hi_d < -CI_ZERO_TOL))

    if base_mean > 0.0 and float(mu_b_base.min()) > 0.0:
        rat_b = mu_b_edit / mu_b_base
        lo_r, hi_r = [float(x) for x in np.quantile(rat_b, [0.025, 0.975])]
    else:
        lo_r, hi_r = float("nan"), float("nan")

    seed_diffs = [edit_seeds[i] - base_seeds[i] for i in range(len(SEEDS_3))]
    seed_ratios = [edit_seeds[i] / base_seeds[i] if base_seeds[i] > 0.0 else float("nan") for i in range(len(SEEDS_3))]
    return {
        "n_prompts": n_p,
        "n_positions": int(tot_tok),
        "n_boot": int(n_boot),
        "base_mean": float(f"{base_mean:.8e}"),
        "base_mean_unrounded": base_mean,
        "base_seeds": base_seeds,
        "edit_mean": float(f"{edit_mean:.8e}"),
        "edit_mean_unrounded": edit_mean,
        "edit_seeds": edit_seeds,
        "diff_mean": float(f"{diff_mean:.8e}"),
        "diff_mean_unrounded": diff_mean,
        "diff_ci95_lo": float(f"{lo_d:.8e}"),
        "diff_ci95_hi": float(f"{hi_d:.8e}"),
        "diff_ci95_lo_unrounded": lo_d,
        "diff_ci95_hi_unrounded": hi_d,
        "diff_excludes_zero_gt_1e12": ex0,
        "ratio_edit_over_base": round(ratio_mean, 6) if math.isfinite(ratio_mean) else None,
        "ratio_edit_over_base_unrounded": ratio_mean if math.isfinite(ratio_mean) else None,
        "ratio_ci95_lo": round(lo_r, 6) if math.isfinite(lo_r) else None,
        "ratio_ci95_hi": round(hi_r, 6) if math.isfinite(hi_r) else None,
        "per_seed_diffs": seed_diffs,
        "per_seed_ratios": [round(x, 6) if math.isfinite(x) else None for x in seed_ratios],
        "all_3_seeds_edit_gt_base": all(d > 0.0 for d in seed_diffs),
        "all_3_seeds_edit_lt_base": all(d < 0.0 for d in seed_diffs),
    }


def single_arm_prompt_kl_ci(
    sums_by_seed: dict[int, np.ndarray],
    n_tok_per_prompt: np.ndarray,
    rng: np.random.Generator,
    n_boot: int = N_BOOT,
) -> dict[str, Any]:
    """Prompt-resampled 95% CI for a single build's token-weighted mean KL (3-seed mean)."""
    assert set(sums_by_seed.keys()) == set(SEEDS_3)
    n_p = int(n_tok_per_prompt.size)
    assert n_p > 0 and int(n_tok_per_prompt.sum()) > 0
    for s in SEEDS_3:
        assert sums_by_seed[s].shape == (n_p,)
    tot_tok = float(n_tok_per_prompt.sum())
    bar = np.mean([sums_by_seed[s] for s in SEEDS_3], axis=0)
    mean_v = float(bar.sum() / tot_tok)
    idx = rng.integers(0, n_p, size=(int(n_boot), n_p))
    tok_b = n_tok_per_prompt[idx].sum(axis=1).astype(np.float64)
    assert float(tok_b.min()) > 0.0, "Zero-token bootstrap replicate encountered!"
    mu_b = bar[idx].sum(axis=1) / tok_b
    lo, hi = [float(x) for x in np.quantile(mu_b, [0.025, 0.975])]
    return {
        "n_prompts": n_p,
        "n_positions": int(tot_tok),
        "mean": float(f"{mean_v:.8e}"),
        "mean_unrounded": mean_v,
        "seeds": [float(sums_by_seed[s].sum() / tot_tok) for s in SEEDS_3],
        "ci95_lo": float(f"{lo:.8e}"),
        "ci95_hi": float(f"{hi:.8e}"),
    }


def train_one_kfac_delta_w3s_monitored(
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
    """Identical to W3's 1,000-step training loop with W3S metadata tags; saves step 500 & 1,000 + monitor snaps."""
    import torch
    import torch.nn.functional as F

    assert mu >= 0.0 and len(tr_ids) == len(tr_ans)
    assert 1 <= early_step < steps and early_step in monitor_steps and steps in monitor_steps
    old_s2.restore_q_weights_any_hd(lm, orig_snap)
    assert old_s2.verify_untargeted_rows_exact_any_hd(lm, orig_snap, [])["untargeted_q_o_and_donor_k_exact_match"] is True

    rng = np.random.default_rng(int(rng_seed))
    torch.manual_seed(int(rng_seed))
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
            "frozen_config_name": "kfac_pen_mu2000_s1000_smalldolly64",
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
                    "w3s_kfac_pen_post": float(f"{post_fp:.6e}"),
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


def classify_item_w3s_and_score_referee(
    w3s_c50_1000_seeds: list[float],
    w3_c50_1000_seeds: list[float],
    w3s_c50_500_mean: float,
    w3_c50_500_mean: float,
    w3s_kd_500_mean: float,
    w3_kd_500_mean: float,
    w3s_kd_1000_mean: float,
    w3_kd_1000_mean: float,
    w2_kd_1000_over_500: float,
    w3_kd_1000_over_500: float,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Official 11:58 PT labels (SIZE_DRIVES / SOURCE_DRIVES / MIXED) & blind referee W3S-P1."""
    assert len(w3s_c50_1000_seeds) == 3 and len(w3_c50_1000_seeds) == 3
    w3s_1000 = float(np.mean(w3s_c50_1000_seeds))
    w3_1000 = float(np.mean(w3_c50_1000_seeds))
    w3_max_seed = float(max(w3_c50_1000_seeds))
    ratio_1000 = w3s_1000 / w3_1000

    size_ratio_exact = bool(ratio_1000 >= LABEL_SIZE_RATIO_MIN)
    size_ratio_note = bool(w3s_1000 >= LABEL_NOTE_SIZE_THRESH)
    size_seeds_exact = bool(all(float(s) > w3_max_seed for s in w3s_c50_1000_seeds))
    size_seeds_note = bool(all(float(s) > LABEL_NOTE_W3_MAX_SEED for s in w3s_c50_1000_seeds))
    source_ratio_exact = bool(ratio_1000 <= LABEL_SOURCE_RATIO_MAX)
    source_ratio_note = bool(w3s_1000 <= LABEL_NOTE_SOURCE_THRESH)

    if size_ratio_exact and size_seeds_exact:
        label_exact = "SIZE_DRIVES"
    elif source_ratio_exact:
        label_exact = "SOURCE_DRIVES"
    else:
        label_exact = "MIXED"

    if size_ratio_note and size_seeds_note:
        label_note = "SIZE_DRIVES"
    elif source_ratio_note:
        label_note = "SOURCE_DRIVES"
    else:
        label_note = "MIXED"

    w3s_mon_ratio = w3s_kd_1000_mean / w3s_kd_500_mean
    labels = {
        "primary_label": label_exact,
        "label_note_literal": label_note,
        "exact_vs_note_literal_agree": bool(label_exact == label_note),
        "components_step1000_chat50": {
            "w3s_ge_2p0x_w3_exact": size_ratio_exact,
            "w3s_ge_5p6164e5_note": size_ratio_note,
            "all_3_w3s_seeds_gt_w3_max_seed_exact": size_seeds_exact,
            "all_3_w3s_seeds_gt_2p98626e5_note": size_seeds_note,
            "w3s_le_1p25x_w3_exact": source_ratio_exact,
            "w3s_le_3p5102e5_note": source_ratio_note,
        },
        "inputs": {
            "w3s_chat50_step1000_mean": float(f"{w3s_1000:.8e}"),
            "w3s_chat50_step1000_mean_unrounded": w3s_1000,
            "w3s_chat50_step1000_seeds": [float(x) for x in w3s_c50_1000_seeds],
            "w3_chat50_step1000_mean": float(f"{w3_1000:.8e}"),
            "w3_chat50_step1000_mean_unrounded": w3_1000,
            "w3_chat50_step1000_seeds": [float(x) for x in w3_c50_1000_seeds],
            "w3_chat50_step1000_max_seed": w3_max_seed,
            "ratio_chat50_step1000_w3s_over_w3": round(ratio_1000, 6),
            "ratio_chat50_step1000_w3s_over_w3_unrounded": ratio_1000,
            "ratio_chat50_step500_w3s_over_w3": round(w3s_c50_500_mean / w3_c50_500_mean, 6),
            "ratio_chat50_step500_w3s_over_w3_unrounded": w3s_c50_500_mean / w3_c50_500_mean,
            "ratio_kd_fresh_step500_w3s_over_w3": round(w3s_kd_500_mean / w3_kd_500_mean, 6),
            "ratio_kd_fresh_step500_w3s_over_w3_unrounded": w3s_kd_500_mean / w3_kd_500_mean,
            "ratio_kd_fresh_step1000_w3s_over_w3": round(w3s_kd_1000_mean / w3_kd_1000_mean, 6),
            "ratio_kd_fresh_step1000_w3s_over_w3_unrounded": w3s_kd_1000_mean / w3_kd_1000_mean,
            "w3s_monitor_ratio_1000_over_500": round(w3s_mon_ratio, 6),
            "w3s_monitor_ratio_1000_over_500_unrounded": w3s_mon_ratio,
            "w3_monitor_ratio_1000_over_500": round(w3_kd_1000_over_500, 6),
            "w2_monitor_ratio_1000_over_500": round(w2_kd_1000_over_500, 6),
        },
    }
    hit_p1 = bool(label_exact == "SIZE_DRIVES")
    referee = {
        "status": "BLIND_BEFORE_PREREG_AND_RUN",
        "authority": "AUTHOR'S NOTE 2026-12-09 11:58 PT Item W3S",
        "hits": int(hit_p1),
        "scored": 1,
        "score_str": f"{int(hit_p1)}/1",
        "checks": {
            "W3S-P1": {
                **REFEREE_PREDICTION_VERBATIM["W3S-P1"],
                "predicted": "SIZE_DRIVES",
                "observed": label_exact,
                "match": hit_p1,
                "status": "HIT" if hit_p1 else "MISS",
            },
        },
    }
    return labels, referee


def _unit_test_item_w3s() -> None:
    """Zero-GPU unit tests for Item W3S bootstrap, label boundaries, per-prompt aggregation & static guard."""
    src_txt = Path(__file__).read_text(encoding="utf-8")
    assert ("MODEL_ID_" + "E2B_IT") not in src_txt, "Broken g1_mod attribute reference found!"

    # 1. Per-prompt KL aggregation & prompt-resampled bootstrap exactness
    kl_tok = np.asarray([1.0, 2.0, 3.0, 10.0, 20.0], dtype=np.float64)
    p_s, p_l = aggregate_per_prompt_kl(kl_tok, [3, 2])
    assert p_s.tolist() == [6.0, 30.0] and p_l.tolist() == [3, 2]

    rng = np.random.default_rng(SEED_W3S_UNIT)
    # Heterogeneous prompt token lengths exercise token-weighted denominator resampling
    n_tok = rng.integers(4, 33, size=50, dtype=np.int64)
    base_s = {s: n_tok.astype(np.float64) * (3.0e-5 + rng.uniform(0, 1e-6, size=50)) for s in SEEDS_3}
    edit_hi = {s: base_s[s] * 2.5 for s in SEEDS_3}
    b_hi = paired_prompt_kl_bootstrap(base_s, edit_hi, n_tok, rng, n_boot=2000)
    assert b_hi["diff_excludes_zero_gt_1e12"] is True and b_hi["all_3_seeds_edit_gt_base"] is True
    assert abs(b_hi["ratio_edit_over_base_unrounded"] - 2.5) <= 1e-12
    b_eq = paired_prompt_kl_bootstrap(base_s, base_s, n_tok, rng, n_boot=500)
    assert b_eq["diff_excludes_zero_gt_1e12"] is False and b_eq["diff_mean_unrounded"] == 0.0
    s_ci = single_arm_prompt_kl_ci(base_s, n_tok, rng, n_boot=1000)
    assert s_ci["ci95_lo"] <= s_ci["mean_unrounded"] <= s_ci["ci95_hi"] and s_ci["n_positions"] == int(n_tok.sum())

    # Companion 2 synthetic unit test + allow_nan=False JSON check
    import torch
    g_u = torch.Generator().manual_seed(SEED_W3S_UNIT)
    fake_A = {li: torch.eye(1536, dtype=torch.float64) for li in UNION6_LAYERS}
    fake_G = {(l, h): torch.eye(w3_mod.EXPECTED_HEAD_DIMS_U6[l], dtype=torch.float64) for l, h in UNION6}
    fake_A2 = {li: 2.0 * torch.eye(1536, dtype=torch.float64) for li in UNION6_LAYERS}
    fake_facs = {
        "xstruct_only": (fake_A, fake_G), "wt2_only": (fake_A, fake_G), "chat_r0_64": (fake_A, fake_G),
        "chat_1024": (fake_A2, fake_G), "chat_64": (fake_A, fake_G),
        "w3_full_scaled": (fake_A, fake_G), "w3s_full_scaled": (fake_A, fake_G), "r0_93e324f1": (fake_A, fake_G),
    }
    dq_u = w3_mod.build_fixed_step0_probe_delta(SEED_W3S_UNIT)
    fake_d = {
        b: {s: dq_u for s in SEEDS_3}
        for b in ("W2@500", "W2@1000", "W3@500", "W3@1000", "W3S@500", "W3S@1000")
    }
    c2_u = _eval_unmixed_companion2(fake_d, fake_facs, 1.0, 1.0)
    assert abs(c2_u["chat_2x2_cross_table"]["step_1000"]["W3"]["ratio_chat_1024_over_chat_64"] - 2.0) <= 1e-6
    del g_u, fake_A, fake_G, fake_A2, fake_facs, dq_u, fake_d

    # 2. Label & referee boundary tests (SIZE_DRIVES / SOURCE_DRIVES / MIXED)
    w3_s = list(EXPECTED_W3_CHAT50_S1000_SEEDS)
    # 2a. Clear SIZE_DRIVES (>= 2.0x and all 3 seeds > 2.9862605e-5)
    lb1, rf1 = classify_item_w3s_and_score_referee(
        [6.0e-5, 5.8e-5, 6.2e-5], w3_s, 4.5e-5, 2.3e-5, 6.0e-5, 3.4e-5, 1.1e-4, 4.9e-5, 1.884, 1.444,
    )
    assert lb1["primary_label"] == "SIZE_DRIVES" and lb1["exact_vs_note_literal_agree"] is True and rf1["score_str"] == "1/1"
    # 2b. Mean >= 2.0x BUT one seed <= W3 max seed -> MUST be MIXED!
    lb2, rf2 = classify_item_w3s_and_score_referee(
        [2.9e-5, 7.5e-5, 7.5e-5], w3_s, 4.5e-5, 2.3e-5, 6.0e-5, 3.4e-5, 1.1e-4, 4.9e-5, 1.884, 1.444,
    )
    assert lb2["primary_label"] == "MIXED" and rf2["score_str"] == "0/1"
    # 2c. Clear SOURCE_DRIVES (<= 1.25x)
    lb3, rf3 = classify_item_w3s_and_score_referee(
        [3.1e-5, 3.2e-5, 3.0e-5], w3_s, 2.5e-5, 2.3e-5, 3.5e-5, 3.4e-5, 5.1e-5, 4.9e-5, 1.884, 1.444,
    )
    assert lb3["primary_label"] == "SOURCE_DRIVES" and lb3["exact_vs_note_literal_agree"] is True and rf3["score_str"] == "0/1"
    # 2d. Middle range (1.25x < ratio < 2.0x) -> MIXED
    lb4, rf4 = classify_item_w3s_and_score_referee(
        [4.5e-5, 4.6e-5, 4.4e-5], w3_s, 3.5e-5, 2.3e-5, 4.8e-5, 3.4e-5, 7.5e-5, 4.9e-5, 1.884, 1.444,
    )
    assert lb4["primary_label"] == "MIXED" and rf4["score_str"] == "0/1"

    iw_mod._assert_no_privacy_leak(json.dumps({"ok": True, "lb1": lb1, "rf1": rf1, "c2": c2_u}, allow_nan=False), "w3s_unit_ok")


def _load_and_verify_w3_artifacts(ans_arr: np.ndarray) -> dict[str, Any]:
    """Verify committed Item W3 report, K-FAC, 6 deltas (Q-row-only), and 6 preds .npy BEFORE GPU load."""
    v4 = SCRIPT_DIR.parent / "v4_reasoning_unlock"
    w3_rep_p = v4 / "exploratory_gemma4_e2b_it_item_w3_bigchat_kfac_report.json"
    assert old_s2.sha256_file(w3_rep_p) == EXPECTED_W3_REPORT_SHA

    w3_d = w3_mod.default_out_dir()
    w3_kfac_p = w3_d / "kfac_w3_bigchat_1024_union6.pt"
    assert w3_kfac_p.is_file() and old_s2.sha256_file(w3_kfac_p) == EXPECTED_W3_KFAC_SHA

    w3_dp_500 = {s: w3_d / f"delta_UNION6_VARIED_W3_s{s}_step500.pt" for s in SEEDS_3}
    w3_dp_1000 = {s: w3_d / f"delta_UNION6_VARIED_W3_s{s}.pt" for s in SEEDS_3}
    w3_pr_500: dict[int, np.ndarray] = {}
    w3_pr_1000: dict[int, np.ndarray] = {}
    for s in SEEDS_3:
        assert old_s2.sha256_file(w3_dp_500[s]) == EXPECTED_W3_DELTA_SHAS_500[s]
        assert old_s2.sha256_file(w3_dp_1000[s]) == EXPECTED_W3_DELTA_SHAS_1000[s]
        itm_mod.assert_q_row_only(w3_dp_500[s], UNION6, EXPECTED_U6B_PARAMS)
        itm_mod.assert_q_row_only(w3_dp_1000[s], UNION6, EXPECTED_U6B_PARAMS)
        p5 = w3_d / f"preds_UNION6_VARIED_W3_s{s}_step500_pri.npy"
        p10 = w3_d / f"preds_UNION6_VARIED_W3_s{s}_pri.npy"
        assert old_s2.sha256_file(p5) == EXPECTED_W3_PREDS_SHAS_500[s]
        assert old_s2.sha256_file(p10) == EXPECTED_W3_PREDS_SHAS_1000[s]
        a5 = np.load(p5).astype(np.int64)
        a10 = np.load(p10).astype(np.int64)
        assert a5.shape == ans_arr.shape and a10.shape == ans_arr.shape
        w3_pr_500[s] = a5
        w3_pr_1000[s] = a10

    w3_rep = json.loads(w3_rep_p.read_text(encoding="utf-8"))
    assert abs(float(w3_rep["step_500_eval"]["chat50_fp32"]["mean_kl_unrounded"]) - EXPECTED_W3_CHAT50_S500_UNROUNDED) <= 1e-12
    assert abs(float(w3_rep["step_1000_eval"]["chat50_fp32"]["mean_kl_unrounded"]) - EXPECTED_W3_CHAT50_S1000_UNROUNDED) <= 1e-12
    assert abs(float(w3_rep["kd_fresh_pool_monitor_every_100_steps"]["w3_curve"]["step_500"]["mean_kl_unrounded"]) - EXPECTED_W3_MON_S500_UNROUNDED) <= 1e-12
    assert abs(float(w3_rep["kd_fresh_pool_monitor_every_100_steps"]["w3_curve"]["step_1000"]["mean_kl_unrounded"]) - EXPECTED_W3_MON_S1000_UNROUNDED) <= 1e-12
    return {
        "w3_rep": w3_rep,
        "w3_kfac_path": w3_kfac_p,
        "w3_delta_paths_500": w3_dp_500,
        "w3_delta_paths_1000": w3_dp_1000,
        "w3_preds_pri_500": w3_pr_500,
        "w3_preds_pri_1000": w3_pr_1000,
    }


def _build_w3s_cpu_inputs(gtok: Any, qtok: Any) -> dict[str, Any]:
    """Reuse W3's exact verified CPU input builder, then verify W3 artifacts and extract W3S 64-prompt subset."""
    inp = w3_mod._build_all_cpu_inputs(gtok, qtok)
    up_w3_saved = _load_and_verify_w3_artifacts(inp["ans_arr"])

    # Rebuild exact forbid_sets used in W3 so W3S's 64-prompt draw is guaranteed identical & strictly inside W3's 1,024
    raw_prompts = inp["raw_prompts"]
    v_items = inp["v_items"]
    xs_raw = [gtok.decode(x[1:], skip_special_tokens=False) for x in inp["xs_ids"]]
    varied_raw = [gtok.decode(x[1:], skip_special_tokens=False) for x in inp["tr_ids"]]
    mix = v0935.build_training_mixes(qtok, gtok, raw_prompts)
    broad_raw = [gtok.decode(x[1:], skip_special_tokens=False) for x in mix["broad_ids"]]
    chat50_reqs = inp["chat50_reqs"]
    wt_fish, wt_hold, cf_prompts, ch_prompts, _ = tb_mod.build_disjoint_wt2_and_chat_prompts(qtok, gtok, chat50_reqs)
    wt2_eval_raw, _ = w2_mod._build_wt2_chunks(gtok)
    kd_raw_txt = [
        str(json.loads(l)["user"]).strip()
        for l in inp["up_w3"]["kd_fresh_path"].read_text(encoding="utf-8").splitlines()
        if l.strip()
    ]
    forbid_for_dolly = {
        "chat50": chat50_reqs,
        "kd_fresh_100": kd_raw_txt,
        "r0_chat_pool": [gtok.decode(x, skip_special_tokens=True) for x in (cf_prompts + ch_prompts)],
        "r0_wt2_pool": [gtok.decode(x, skip_special_tokens=True) for x in wt_fish],
        "wt2_holdback": [gtok.decode(x, skip_special_tokens=True) for x in wt_hold],
        "wt2_eval": [gtok.decode(x, skip_special_tokens=True) for x in wt2_eval_raw],
        "xstruct_14cell": xs_raw,
        "eval_synthetic": raw_prompts,
        "item_v": [str(it["raw_prompt"]) for it in v_items],
        "broad_9600": broad_raw,
        "varied_w_9600": varied_raw,
    }
    forbid_ids_for_dolly = {
        "chat50": inp["chat50_ids"],
        "r0_chat_96": cf_prompts + ch_prompts,
        "kd_fresh_100": inp["kd_prompt_ids"],
    }
    w3s_prompt_ids, w3s_indices_in_w3, w3s_pool_audit = build_w3s_64_subset_from_w3_1024(
        gtok,
        inp["up_w3"]["dolly_path"],
        forbid_for_dolly,
        forbid_ids_for_dolly,
        inp["dolly_prompt_ids"],
        N_W3S_PER_CAT,
        SEED_W3S_PICK,
    )
    inp["up_w3_saved"] = up_w3_saved
    inp["w3s_prompt_ids"] = w3s_prompt_ids
    inp["w3s_indices_in_w3"] = w3s_indices_in_w3
    inp["w3s_pool_audit"] = w3s_pool_audit
    return inp


def mode_self_test() -> None:
    from transformers import AutoTokenizer

    _unit_test_item_w3s()
    snap_it = Path.home() / ".cache/huggingface/hub/models--google--gemma-4-E2B-it/snapshots" / REV_E2B_IT
    gtok = AutoTokenizer.from_pretrained(str(snap_it), local_files_only=True)
    qtok = AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B-Base", local_files_only=True)
    assert int(gtok.bos_token_id) == BOS_ID and int(gtok.pad_token_id) == PAD_ID

    inp = _build_w3s_cpu_inputs(gtok, qtok)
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
    pa = inp["w3s_pool_audit"]
    print(
        f"SELF_TEST_OK: Item W3S unit tests, 21/21 upstream deltas (incl. W3@500/1000) & 18/18 .npy verified, "
        f"W3S 64 prompts (8x8 strict subset of W3 1,024, sha={pa['prompt_ids_sha256'][:12]}, "
        f"w3_idx_sha={pa['w3_indices_sha256'][:12]}, 0 exact/12g/tok overlap)."
    )


def _eval_unmixed_companion2(
    deltas_by_build: dict[str, dict[int, dict[tuple[int, int], Any]]],
    factors: dict[str, tuple[dict[int, Any], dict[tuple[int, int], Any]]],
    w3_scale_factor: float,
    w3s_scale_factor: float,
) -> dict[str, Any]:
    """Zero-Training Companion 2: descriptive per-pool step-0 penalties + 2x2 chat cross-scoring table."""
    def _score_build_on_factor(bnm: str, fnm: str) -> dict[str, Any]:
        A_f, G_f = factors[fnm]
        vals = [kd_mod.eval_kfac_quad_union6(deltas_by_build[bnm][s], A_f, G_f)[0] for s in SEEDS_3]
        mv = float(np.mean(vals))
        return {"mean": float(f"{mv:.8e}"), "mean_unrounded": mv, "seeds": vals}

    own_unmixed: dict[str, Any] = {}
    for fam, chat_key, full_key, sc_fac in (
        ("W3", "chat_1024", "w3_full_scaled", w3_scale_factor),
        ("W3S", "chat_64", "w3s_full_scaled", w3s_scale_factor),
        ("W2_ref_r0", "chat_r0_64", "r0_93e324f1", 1.0),
    ):
        b500 = f"{fam.split('_')[0]}@500"
        b1000 = f"{fam.split('_')[0]}@1000"
        entry: dict[str, Any] = {"own_chat_factor": chat_key, "scale_factor": sc_fac}
        for st_lbl, bnm in (("step_500", b500), ("step_1000", b1000)):
            xs_r = _score_build_on_factor(bnm, "xstruct_only")
            wt_r = _score_build_on_factor(bnm, "wt2_only")
            ch_r = _score_build_on_factor(bnm, chat_key)
            fl_r = _score_build_on_factor(bnm, full_key)
            w_sum_unscaled = (
                R0_WEIGHTS["xstruct"] * xs_r["mean_unrounded"]
                + R0_WEIGHTS["wt2"] * wt_r["mean_unrounded"]
                + R0_WEIGHTS["chat"] * ch_r["mean_unrounded"]
            )
            w_sum_scaled = sc_fac * w_sum_unscaled
            entry[st_lbl] = {
                "xstruct_only": xs_r,
                "wt2_only": wt_r,
                "chat_only": ch_r,
                "full_mixed_training_penalty": fl_r,
                "weighted_sum_unmixed_unscaled": float(f"{w_sum_unscaled:.8e}"),
                "weighted_sum_unmixed_scaled": float(f"{w_sum_scaled:.8e}"),
                "ratio_full_mixed_over_weighted_sum_scaled": round(fl_r["mean_unrounded"] / max(w_sum_scaled, 1e-30), 6),
                "weighted_pool_shares_of_unmixed_sum": {
                    "xstruct": round((R0_WEIGHTS["xstruct"] * xs_r["mean_unrounded"]) / max(w_sum_unscaled, 1e-30), 5),
                    "wt2": round((R0_WEIGHTS["wt2"] * wt_r["mean_unrounded"]) / max(w_sum_unscaled, 1e-30), 5),
                    "chat": round((R0_WEIGHTS["chat"] * ch_r["mean_unrounded"]) / max(w_sum_unscaled, 1e-30), 5),
                },
            }
        entry["ratio_step1000_over_step500"] = {
            k: round(entry["step_1000"][k]["mean_unrounded"] / max(entry["step_500"][k]["mean_unrounded"], 1e-30), 6)
            for k in ("xstruct_only", "wt2_only", "chat_only", "full_mixed_training_penalty")
        }
        own_unmixed[fam] = entry

    # Exact 2 x 2 chat cross-scoring table: {W3, W3S} deltas x {chat_1024, chat_64} factors, per step
    chat_2x2: dict[str, Any] = {}
    for st_lbl, st_num in (("step_500", "500"), ("step_1000", "1000")):
        tbl_s: dict[str, Any] = {}
        for d_fam in ("W3", "W3S"):
            bnm = f"{d_fam}@{st_num}"
            c1024 = _score_build_on_factor(bnm, "chat_1024")
            c64 = _score_build_on_factor(bnm, "chat_64")
            tbl_s[d_fam] = {
                "under_chat_1024": c1024,
                "under_chat_64": c64,
                "ratio_chat_1024_over_chat_64": round(c1024["mean_unrounded"] / max(c64["mean_unrounded"], 1e-30), 6),
                "ratio_chat_64_over_chat_1024": round(c64["mean_unrounded"] / max(c1024["mean_unrounded"], 1e-30), 6),
            }
        chat_2x2[st_lbl] = tbl_s
    chat_2x2["ratio_step1000_over_step500"] = {
        d_fam: {
            fk: round(
                chat_2x2["step_1000"][d_fam][fk]["mean_unrounded"] / max(chat_2x2["step_500"][d_fam][fk]["mean_unrounded"], 1e-30),
                6,
            )
            for fk in ("under_chat_1024", "under_chat_64")
        }
        for d_fam in ("W3", "W3S")
    }
    return {
        "scale_convention": "0.5 * sum_{h in UNION6} Tr(dW_h^T G_h dW_h A_l) in fp64 (KL quadratic / training penalty scale; unmixed factors unscaled unless marked).",
        "descriptive_disclaimer": "Descriptive step-0 curvature decomposition on frozen deltas (informs Draft W3b, cannot decide it).",
        "own_unmixed_factors": own_unmixed,
        "chat_2x2_cross_table": chat_2x2,
    }


def mode_run(args: argparse.Namespace) -> None:
    import torch
    from transformers import AutoTokenizer

    t0 = time.time()
    assert platform.system() == "Linux", "HARD_BLOCK: runs on Linux CUDA host!"
    assert torch.cuda.is_available()
    assert_gpu_power_cap_le_300w(300.01)
    assert REV_E2B_IT == EXPECTED_REV_E2B_IT
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")

    rep_path = Path(args.report_path) if args.report_path else default_report_path()
    assert "paper" not in rep_path.resolve().parts, "HARD_BLOCK: zero paper/ writes allowed!"
    rep_path.parent.mkdir(parents=True, exist_ok=True)
    out_dir = default_out_dir()
    out_dir.mkdir(parents=True, exist_ok=True)

    _unit_test_item_w3s()
    snap_it = Path.home() / ".cache/huggingface/hub/models--google--gemma-4-E2B-it/snapshots" / REV_E2B_IT
    gtok = AutoTokenizer.from_pretrained(str(snap_it), local_files_only=True)
    qtok = AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B-Base", local_files_only=True)
    assert int(gtok.bos_token_id) == BOS_ID and int(gtok.pad_token_id) == PAD_ID

    # ==== PHASE 0: CPU datasets, W3S 64-prompt subset & frozen baselines ====
    print("[PHASE 0] Building W mix (3ce2ef4c), R0 pools, KD fresh (100), W3 Dolly (1,024), W3S subset (64, 8x8), & eval sets...", flush=True)
    inp = _build_w3s_cpu_inputs(gtok, qtok)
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
    up_w3_saved = inp["up_w3_saved"]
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
    dolly1024_prompt_ids = inp["dolly_prompt_ids"]
    w3s_indices_in_w3 = inp["w3s_indices_in_w3"]
    w3s_pool_audit = inp["w3s_pool_audit"]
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
    w3_kfac_path = up_w3_saved["w3_kfac_path"]
    w3_delta_paths_500 = up_w3_saved["w3_delta_paths_500"]
    w3_delta_paths_1000 = up_w3_saved["w3_delta_paths_1000"]
    w3_preds_pri_500 = up_w3_saved["w3_preds_pri_500"]
    w3_preds_pri_1000 = up_w3_saved["w3_preds_pri_1000"]
    del up_iw, up_w, up_w3, up_w3_saved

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

    kf_w3_saved = torch.load(w3_kfac_path, map_location="cpu", weights_only=True)
    A_w3_saved_f64 = {li: kf_w3_saved["A_all"][str(li)].to(torch.float64) for li in UNION6_LAYERS}
    G_w3_saved_f64 = {(l, h): kf_w3_saved["G_all"][f"{l}:{h}"].to(torch.float64) for l, h in UNION6}
    w3_scale_factor_saved = float(json.loads(kf_w3_saved["meta_json"])["scale_match"]["scale_factor"])
    del kf_w3_saved

    ref_deltas: dict[str, dict[int, dict[tuple[int, int], Any]]] = {}
    for bnm, dmap in (
        ("U6B@500", u6b_delta_paths),
        ("W@500", w_delta_paths),
        ("W2@500", w2_delta_paths_500),
        ("W2@1000", w2_delta_paths_1000),
        ("W3@500", w3_delta_paths_500),
        ("W3@1000", w3_delta_paths_1000),
    ):
        ref_deltas[bnm] = {}
        for s in SEEDS_3:
            dq_s, _, _ = d0_mod.load_delta_dq(dmap[s])
            ref_deltas[bnm][s] = dq_s

    # ==== PHASE 1: Load model, generate replies, rebuild R0 + W3 chat_1024 + W3S chat_64 & scale-match ====
    print(f"[PHASE 1] Loading google/gemma-4-E2B-it@{REV_E2B_IT[:12]} (bf16, TF32=False), generating replies & building W3S K-FAC (64 curated Dolly prompts)...", flush=True)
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

    # 1a. Greedy replies for R0 chat (64), KD fresh (100), and W3's exact 1,024 Dolly pool (then slice exact 64 W3S subset)
    cf_tks, _, _ = s0_mod.batch_greedy_with_cutoff(model, gtok, cf_prompts, int(tb_mod.CHAT_FISHER_MAX_NEW), 32, dev)
    cf_full = [p + r for p, r in zip(cf_prompts, cf_tks)]
    cf_plens = [len(p) for p in cf_prompts]
    del cf_tks

    fr_tks, _, fr_cuts = s0_mod.batch_greedy_with_cutoff(model, gtok, kd_prompt_ids, CHAT_W3S_MAX_NEW, 32, dev)
    fr_full = [p + r for p, r in zip(kd_prompt_ids, fr_tks)]
    fr_plens = [len(p) for p in kd_prompt_ids]
    fr_full_sha = v0935.sha256_id_lists(fr_full)
    assert fr_full_sha == w3_mod.EXPECTED_KD_FRESH_FULL_SEQS_SHA, (fr_full_sha, w3_mod.EXPECTED_KD_FRESH_FULL_SEQS_SHA)
    kd_fresh_audit["full_seqs_sha256"] = fr_full_sha
    kd_fresh_audit["n_hit_max_new_48"] = int(sum(1 for x in fr_cuts if x))
    kd_fresh_audit["reply_len_mean"] = round(float(np.mean([len(r) for r in fr_tks])), 2)
    del fr_tks, fr_cuts

    dolly_tks, _, dolly_cuts = s0_mod.batch_greedy_with_cutoff(model, gtok, dolly1024_prompt_ids, CHAT_W3S_MAX_NEW, 32, dev)
    dolly1024_full = [p + r for p, r in zip(dolly1024_prompt_ids, dolly_tks)]
    dolly1024_plens = [len(p) for p in dolly1024_prompt_ids]
    dolly1024_sha = v0935.sha256_id_lists(dolly1024_full)
    assert dolly1024_sha == EXPECTED_W3_DOLLY_FULL_SEQS_SHA, (dolly1024_sha, EXPECTED_W3_DOLLY_FULL_SEQS_SHA)

    w3s64_full = [dolly1024_full[i] for i in w3s_indices_in_w3]
    w3s64_plens = [dolly1024_plens[i] for i in w3s_indices_in_w3]
    w3s64_rlens = [len(dolly_tks[i]) for i in w3s_indices_in_w3]
    w3s_pool_audit["full_seqs_sha256"] = v0935.sha256_id_lists(w3s64_full)
    w3s_pool_audit["n_hit_max_new_48"] = int(sum(1 for i in w3s_indices_in_w3 if dolly_cuts[i]))
    w3s_pool_audit["reply_len_min"] = int(min(w3s64_rlens))
    w3s_pool_audit["reply_len_mean"] = round(float(np.mean(w3s64_rlens)), 2)
    w3s_pool_audit["reply_len_max"] = int(max(w3s64_rlens))
    del dolly_tks, dolly_cuts, w3s64_rlens
    print(
        f"  [GEN OK] KD fresh={fr_full_sha[:12]} | W3 Dolly-1024={dolly1024_sha[:12]} (exact match) | "
        f"W3S-64 subset={w3s_pool_audit['full_seqs_sha256'][:12]} (mean_len={w3s_pool_audit['reply_len_mean']}, hit48={w3s_pool_audit['n_hit_max_new_48']})",
        flush=True,
    )

    # 1b. Switch to eager attention: cache L0..14 prefixes (R0, KD fresh, W3S-64 in-pool), rebuild R0 + verify 93e324f1
    gp_mod.set_gemma_attn_impl(model, "eager")
    c15_x = tb_mod.cache_single_token_prefix(lm, xs_ids, START_LAYER, dev, batch_size=64)
    b15_w = tb_mod.cache_full_seq_prefix(lm, wt_fish, START_LAYER, dev, batch_size=8)
    b15_c = tb_mod.cache_full_seq_prefix(lm, cf_full, START_LAYER, dev, batch_size=8)
    b15_f = tb_mod.cache_full_seq_prefix(lm, fr_full, START_LAYER, dev, batch_size=10)
    pos_fresh, n_pos_f = kd_mod._select_pos_lists_for_blocks(b15_f, "fresh_chat", fr_plens)
    assert n_pos_f == w3_mod.EXPECTED_KD_FRESH_N_POS, (n_pos_f, w3_mod.EXPECTED_KD_FRESH_N_POS)
    fresh_prompt_n_pos = [len(pts) for blk_pts in pos_fresh for pts in blk_pts]
    assert len(fresh_prompt_n_pos) == 100 and sum(fresh_prompt_n_pos) == n_pos_f
    kd_fresh_audit["n_positions"] = int(n_pos_f)

    b15_w3s64 = tb_mod.cache_full_seq_prefix(lm, w3s64_full, START_LAYER, dev, batch_size=8)
    pos_w3s64_f32, n_pos_w3s64_f32 = kd_mod._select_pos_lists_for_blocks(b15_w3s64, "fresh_chat", w3s64_plens)
    pos_w3s64_k16, n_pos_w3s64_k16 = kd_mod._select_pos_lists_for_blocks(b15_w3s64, "r0_chat", w3s64_plens)
    w3s64_f32_prompt_n_pos = [len(pts) for blk_pts in pos_w3s64_f32 for pts in blk_pts]
    w3s64_k16_prompt_n_pos = [len(pts) for blk_pts in pos_w3s64_k16 for pts in blk_pts]
    assert len(w3s64_f32_prompt_n_pos) == N_W3S_TOTAL and len(w3s64_k16_prompt_n_pos) == N_W3S_TOTAL
    assert min(w3s64_f32_prompt_n_pos) > 0 and min(w3s64_k16_prompt_n_pos) > 0
    del xs_ids, wt_fish, cf_prompts, cf_full, kd_prompt_ids, fr_full, fr_plens

    r0_rebuilt = kd_mod.accumulate_kfac_and_ekfac_by_part(
        lm, W_lm, sc_val, START_LAYER, b15_w, b15_c, cf_plens, c15_x, None, None, W3S_MC_SAMPLES, int(kd_mod.SEED_R0_KFAC_MC), dev,
    )
    rel_a_93 = {f"L{li}": float((r0_rebuilt["A_mix"][li] - A93_f64[li]).norm() / A93_f64[li].norm()) for li in UNION6_LAYERS}
    rel_g_93 = {f"L{l}H{h}": float((r0_rebuilt["G_mix"][(l, h)] - G93_f64[(l, h)]).norm() / G93_f64[(l, h)].norm()) for l, h in UNION6}
    max_rel_93 = max(list(rel_a_93.values()) + list(rel_g_93.values()))
    assert max_rel_93 <= 1e-5, (rel_a_93, rel_g_93)
    print(f"  [93e324f1 PARITY OK] max_rel_diff={max_rel_93:.3e}", flush=True)
    del c15_x, b15_w, b15_c, cf_plens
    gc.collect()
    torch.cuda.empty_cache()

    # 1c. Rebuild exact W3 chat_1024 (for Companion 2 + live parity vs saved ed05fb96) AND build W3S chat_64
    big_chat_1024 = accumulate_chat_kfac_streaming_any_n(
        lm, W_lm, sc_val, START_LAYER, dolly1024_full, dolly1024_plens, W3S_MC_SAMPLES, w3_mod.SEED_W3_KFAC_MC,
        dev, w3_mod.CHAT_STREAM_CHUNK_N, min_prompts=1024, min_pos=8192,
    )
    assert int(big_chat_1024["pos_count"]) == EXPECTED_W3_CHAT_POS_COUNT
    probe_dq = w3_mod.build_fixed_step0_probe_delta(w3_mod.SEED_W3_PROBE)
    A_w3_chk_raw = {
        li: 0.5 * (
            (R0_WEIGHTS["wt2"] * r0_rebuilt["A_part"]["wt2"][li] + R0_WEIGHTS["chat"] * big_chat_1024["A_chat"][li] + R0_WEIGHTS["xstruct"] * r0_rebuilt["A_part"]["xstruct"][li])
            + (R0_WEIGHTS["wt2"] * r0_rebuilt["A_part"]["wt2"][li] + R0_WEIGHTS["chat"] * big_chat_1024["A_chat"][li] + R0_WEIGHTS["xstruct"] * r0_rebuilt["A_part"]["xstruct"][li]).t()
        )
        for li in UNION6_LAYERS
    }
    G_w3_chk_raw = {
        lh: 0.5 * (
            (R0_WEIGHTS["wt2"] * r0_rebuilt["G_part"]["wt2"][lh] + R0_WEIGHTS["chat"] * big_chat_1024["G_chat"][lh] + R0_WEIGHTS["xstruct"] * r0_rebuilt["G_part"]["xstruct"][lh])
            + (R0_WEIGHTS["wt2"] * r0_rebuilt["G_part"]["wt2"][lh] + R0_WEIGHTS["chat"] * big_chat_1024["G_chat"][lh] + R0_WEIGHTS["xstruct"] * r0_rebuilt["G_part"]["xstruct"][lh]).t()
        )
        for lh in UNION6
    }
    A_w3_chk, G_w3_chk, _ = w3_mod.scale_match_kfac_to_reference(A_w3_chk_raw, G_w3_chk_raw, A93_f64, G93_f64, probe_dq)
    rel_w3_a = max(float((A_w3_chk[li] - A_w3_saved_f64[li]).norm() / A_w3_saved_f64[li].norm()) for li in UNION6_LAYERS)
    rel_w3_g = max(float((G_w3_chk[lh] - G_w3_saved_f64[lh]).norm() / G_w3_saved_f64[lh].norm()) for lh in UNION6)
    max_rel_w3_kf = max(rel_w3_a, rel_w3_g)
    assert max_rel_w3_kf <= 1e-5, (rel_w3_a, rel_w3_g)
    print(f"  [W3 chat_1024 PARITY OK] max_rel_diff vs saved ed05fb96 = {max_rel_w3_kf:.3e}", flush=True)
    del dolly1024_prompt_ids, dolly1024_full, dolly1024_plens, A_w3_chk_raw, G_w3_chk_raw, A_w3_chk, G_w3_chk

    t_kf_s = time.time()
    small_chat_64 = accumulate_chat_kfac_streaming_any_n(
        lm, W_lm, sc_val, START_LAYER, w3s64_full, w3s64_plens, W3S_MC_SAMPLES, SEED_W3S_KFAC_MC,
        dev, w3_mod.CHAT_STREAM_CHUNK_N, min_prompts=N_W3S_TOTAL, min_pos=N_W3S_TOTAL,
    )
    assert int(small_chat_64["pos_count"]) == n_pos_w3s64_k16, (small_chat_64["pos_count"], n_pos_w3s64_k16)
    w3s_pool_audit["kfac_pos_count"] = int(small_chat_64["pos_count"])
    w3s_pool_audit["kfac_draw_count"] = int(small_chat_64["draw_count"])
    w3s_pool_audit["in_pool_first32_pos_count"] = int(n_pos_w3s64_f32)
    w3s_pool_audit["n_chat_positions_comparison"] = {
        "R0_cal_local_64": EXPECTED_R0_CHAT_POS_COUNT,
        "W3S_curated_dolly_64": int(small_chat_64["pos_count"]),
        "W3_curated_dolly_1024": EXPECTED_W3_CHAT_POS_COUNT,
        "ratio_W3S_over_R0": round(float(small_chat_64["pos_count"]) / float(EXPECTED_R0_CHAT_POS_COUNT), 4),
        "ratio_W3_over_W3S": round(float(EXPECTED_W3_CHAT_POS_COUNT) / float(small_chat_64["pos_count"]), 4),
    }
    w3s_pool_audit["kfac_accum_sec"] = round(time.time() - t_kf_s, 2)
    del w3s64_full, w3s64_plens
    gc.collect()
    torch.cuda.empty_cache()

    # Combine with 93e324f1's exact component weights & exact same scale-match (SEED_W3_PROBE = 20262903)
    A_w3s_raw: dict[int, Any] = {}
    for li in UNION6_LAYERS:
        m = (
            R0_WEIGHTS["wt2"] * r0_rebuilt["A_part"]["wt2"][li]
            + R0_WEIGHTS["chat"] * small_chat_64["A_chat"][li]
            + R0_WEIGHTS["xstruct"] * r0_rebuilt["A_part"]["xstruct"][li]
        )
        A_w3s_raw[li] = 0.5 * (m + m.t())
    G_w3s_raw: dict[tuple[int, int], Any] = {}
    for lh in UNION6:
        m = (
            R0_WEIGHTS["wt2"] * r0_rebuilt["G_part"]["wt2"][lh]
            + R0_WEIGHTS["chat"] * small_chat_64["G_chat"][lh]
            + R0_WEIGHTS["xstruct"] * r0_rebuilt["G_part"]["xstruct"][lh]
        )
        G_w3s_raw[lh] = 0.5 * (m + m.t())

    A_w3s_f64, G_w3s_f64, _sm_raw = w3_mod.scale_match_kfac_to_reference(A_w3s_raw, G_w3s_raw, A93_f64, G93_f64, probe_dq)
    scale_meta = {
        ("p_w3s_raw_probe" if k == "p_w3_raw_probe" else ("p_w3s_matched_probe" if k == "p_w3_matched_probe" else k)): v
        for k, v in _sm_raw.items()
    }
    del _sm_raw
    kfac_psd_w3s: dict[str, Any] = {"A": {}, "G": {}}
    for li in UNION6_LAYERS:
        kfac_psd_w3s["A"][f"L{li}"] = iw_mod.psd_audit_matrix(A_w3s_f64[li])
    for l, h in UNION6:
        kfac_psd_w3s["G"][f"L{l}H{h}"] = iw_mod.psd_audit_matrix(G_w3s_f64[(l, h)])

    w3s_kfac_p = out_dir / "kfac_w3s_smallchat_64_union6.pt"
    A_w3s_f32 = {li: A_w3s_f64[li].to(torch.float32).cpu() for li in UNION6_LAYERS}
    G_w3s_f32 = {lh: G_w3s_f64[lh].to(torch.float32).cpu() for lh in UNION6}
    kfac_meta_str = json.dumps(
        {"schema": EVAL_SCHEMA_VERSION, "weights": R0_WEIGHTS, "scale_match": scale_meta, "w3s_pool_audit": w3s_pool_audit},
        allow_nan=False,
    )
    iw_mod._assert_no_privacy_leak(kfac_meta_str, "kfac_w3s_meta")
    old_s2.atomic_torch_save(
        w3s_kfac_p,
        {
            "A_all": {str(li): A_w3s_f32[li] for li in UNION6_LAYERS},
            "G_all": {f"{l}:{h}": G_w3s_f32[(l, h)] for l, h in UNION6},
            "meta_json": kfac_meta_str,
        },
    )
    w3s_kfac_sha = old_s2.sha256_file(w3s_kfac_p)
    print(
        f"  [W3S K-FAC READY] sha={w3s_kfac_sha[:12]} | chat_pos={small_chat_64['pos_count']} "
        f"(R0=1024, W3=16082) | scale_factor={scale_meta['scale_factor']:.6f} "
        f"sqrt_s={scale_meta['sqrt_scale_factor_applied_to_A_and_G']:.6f} rel_err={scale_meta['post_match_rel_err']}",
        flush=True,
    )

    # Keep unmixed CPU fp64 factors for Zero-Training Companion 2 after training completes
    comp2_factors = {
        "xstruct_only": (r0_rebuilt["A_part"]["xstruct"], r0_rebuilt["G_part"]["xstruct"]),
        "wt2_only": (r0_rebuilt["A_part"]["wt2"], r0_rebuilt["G_part"]["wt2"]),
        "chat_r0_64": (r0_rebuilt["A_part"]["chat"], r0_rebuilt["G_part"]["chat"]),
        "chat_1024": (big_chat_1024["A_chat"], big_chat_1024["G_chat"]),
        "chat_64": (small_chat_64["A_chat"], small_chat_64["G_chat"]),
        "w3_full_scaled": (A_w3_saved_f64, G_w3_saved_f64),
        "w3s_full_scaled": (A_w3s_f64, G_w3s_f64),
        "r0_93e324f1": (A93_f64, G93_f64),
    }
    del r0_rebuilt, big_chat_1024, small_chat_64, A_w3s_raw, G_w3s_raw, probe_dq
    gc.collect()
    torch.cuda.empty_cache()

    # ==== PHASE 2: Train W3S (1,000 steps x 3 seeds) + Full Synthetic Eval (step 500 & 1,000) ====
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
            "seed": seed, "step": step_n, "total_schedule_steps": W3S_TOTAL_STEPS,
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
    ref_deltas["W3S@500"] = {}
    ref_deltas["W3S@1000"] = {}

    for s in SEEDS_3:
        an = f"{GROUP_NAME}_s{s}"
        rng_seed = int(v0935.SEED_TRAIN_BASE_BROAD + s)
        p5 = out_dir / f"delta_{an}_step500.pt"
        p10 = out_dir / f"delta_{an}.pt"
        dp_500[s] = p5
        dp_1000[s] = p10

        print(f"\n=== [TRAIN {an}] VARIED_9600 1,000 steps rng={rng_seed} mu={FROZEN_MU} (W3S Curated-Dolly-64 K-FAC) ===", flush=True)
        tm5, tm10, mdq_s, mstat_s = train_one_kfac_delta_w3s_monitored(
            an, GROUP_NAME, s, UNION6, EXPECTED_U6B_PARAMS, tr_ids, tr_ans,
            A_w3s_f32, G_w3s_f32, FROZEN_MU, W3S_TOTAL_STEPS, W3S_EARLY_STEP, MONITOR_STEPS,
            lm, W_lm, sc_val, orig_snap, p5, p10, rng_seed, dev,
            "wt2_1024_dolly64_xstruct1120_w3s_scalematched", SEED_W3S_KFAC_MC,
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
        dq5_load, _, _ = d0_mod.load_delta_dq(p5)
        dq10_load, _, _ = d0_mod.load_delta_dq(p10)
        ref_deltas["W3S@500"][s] = dq5_load
        ref_deltas["W3S@1000"][s] = dq10_load

        r5, pr5 = _full_synth_eval(f"{an}_step500", s, 500, p5, sha_500[f"s{s}"], tm5)
        r10, pr10 = _full_synth_eval(an, s, 1000, p10, sha_1000[f"s{s}"], tm10)
        recs_500.append(r5)
        preds_500[s] = pr5
        recs_1000.append(r10)
        preds_1000[s] = pr10

    del dev_ref_raw, dev_ref_tpl, A_w3s_f32, G_w3s_f32, tr_ids, tr_ans, wt2_bos, wt2_raw, pri_ids, raw_ids, free_ids, qn_ids

    # Zero-Training Companion 2 (CPU fp64 exact quadratic evaluation on frozen deltas)
    print("\n[COMPANION 2] Computing per-pool step-0 penalties & 2x2 chat cross-scoring table...", flush=True)
    comp2_report = _eval_unmixed_companion2(
        ref_deltas, comp2_factors, w3_scale_factor_saved, float(scale_meta["scale_factor"]),
    )
    del comp2_factors, A_w3_saved_f64, G_w3_saved_f64, A_w3s_f64, G_w3s_f64, A93_f64, G93_f64

    # ==== PHASE 2b: Item V eval (primary & raw) across UNTOUCHED, U6B, W, W2@500/1000, W3@500/1000, W3S@500/1000 ====
    print("\n[PHASE 2b] Evaluating all Item V cells (primary & raw) across UNTOUCHED, U6B, W, W2, W3, W3S...", flush=True)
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
        "UNION6_BROAD": {}, "UNION6_VARIED_W": {},
        "W2_STEP500": {}, "W2_STEP1000": {},
        "W3_STEP500": {}, "W3_STEP1000": {},
        "W3S_STEP500": {}, "W3S_STEP1000": {},
    }
    for nm, pmap in (
        ("UNION6_BROAD", u6b_delta_paths),
        ("UNION6_VARIED_W", w_delta_paths),
        ("W2_STEP500", w2_delta_paths_500),
        ("W2_STEP1000", w2_delta_paths_1000),
        ("W3_STEP500", w3_delta_paths_500),
        ("W3_STEP1000", w3_delta_paths_1000),
        ("W3S_STEP500", dp_500),
        ("W3S_STEP1000", dp_1000),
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

    # Exact parity vs committed Item V, W, W2, and W3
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
            assert abs(obs_w - float(w_rep["item_v_paired_results"][fm][sk]["top1_w_vs_untouched"]["edit_mean_unrounded"])) <= 1e-6
    t12_ix = cix["V:T1_T2_pooled"]
    assert sum(int((arms_v["W2_STEP1000"][s]["primary"]["top1"][t12_ix] == v_ans[t12_ix]).sum()) for s in SEEDS_3) == 600
    assert sum(int((arms_v["W3_STEP1000"][s]["primary"]["top1"][t12_ix] == v_ans[t12_ix]).sum()) for s in SEEDS_3) == 589
    del v_pri, v_raw, b0_ids, z_pre, z_post

    # ==== PHASE 3a: IEEE fp32 chat50 KL + id48 + exact per-prompt KL for paired prompt bootstraps ====
    print("\n[PHASE 3a] Running IEEE fp32 L15-tail chat50 KL & per-prompt extraction (W2, W3, W3S @500 & 1,000)...", flush=True)
    fp32_ctx = c50_mod.build_chat50_fp32_context(
        model, lm, W_lm, sc_val, gtok, chat50_ids, ref_chat_cache, UNION6_LAYERS, START_LAYER, dev, batch_size=10,
    )
    fp32_meta = dict(fp32_ctx["meta"])
    zc_ref = c50_mod.eval_chat50_fp32_cached(fp32_ctx, lm, {}, dev, scale=0.0)
    zc_pp, zc_sums, c50_n_tok = eval_chat50_fp32_with_per_prompt(fp32_ctx, lm, {}, dev, scale=0.0)
    assert zc_ref["mean_kl_first32_full_vocab"] == 0.0 and zc_pp["mean_kl_first32_full_vocab"] == 0.0
    assert zc_pp["frac_identical_tok_seq_48"] == 1.0 and float(zc_sums.sum()) == 0.0

    # Cross-check per-prompt helper against c50_mod.eval_chat50_fp32_cached on U6B@500 s101
    u6_ref_c50 = c50_mod.eval_chat50_fp32_cached(fp32_ctx, lm, ref_deltas["U6B@500"][101], dev, scale=1.0)
    u6_pp_c50, _, _ = eval_chat50_fp32_with_per_prompt(fp32_ctx, lm, ref_deltas["U6B@500"][101], dev, scale=1.0)
    assert abs(u6_pp_c50["mean_kl_first32_full_vocab"] - u6_ref_c50["mean_kl_first32_full_vocab"]) <= 1e-12
    u6_c50_diff = abs(float(u6_pp_c50["mean_kl_first32_full_vocab"]) - w2_mod.EXPECTED_U6B_CHAT50_S101_KL)
    assert u6_c50_diff <= 1e-11, u6_c50_diff

    c50_full_res: dict[str, dict[str, Any]] = {}
    c50_prompt_sums: dict[str, dict[int, np.ndarray]] = {}
    for bnm in ("W2@500", "W2@1000", "W3@500", "W3@1000", "W3S@500", "W3S@1000"):
        c50_full_res[bnm] = {}
        c50_prompt_sums[bnm] = {}
        for s in SEEDS_3:
            r_s, ps_s, pl_s = eval_chat50_fp32_with_per_prompt(fp32_ctx, lm, ref_deltas[bnm][s], dev, scale=1.0)
            assert np.array_equal(pl_s, c50_n_tok)
            c50_full_res[bnm][f"s{s}"] = r_s
            c50_prompt_sums[bnm][s] = ps_s

    # Exact parity vs committed Item W2 (dadfd689) and Item W3 (25d71405)
    w2_500_live = float(np.mean([c50_full_res["W2@500"][f"s{s}"]["mean_kl_first32_full_vocab"] for s in SEEDS_3]))
    w2_1000_live = [float(c50_full_res["W2@1000"][f"s{s}"]["mean_kl_first32_full_vocab"]) for s in SEEDS_3]
    w3_500_live = [float(c50_full_res["W3@500"][f"s{s}"]["mean_kl_first32_full_vocab"]) for s in SEEDS_3]
    w3_1000_live = [float(c50_full_res["W3@1000"][f"s{s}"]["mean_kl_first32_full_vocab"]) for s in SEEDS_3]
    w2_c50_max_diff = max(abs(w2_500_live - EXPECTED_W2_CHAT50_S500_UNROUNDED), *[abs(a - b) for a, b in zip(w2_1000_live, w3_mod.EXPECTED_W2_CHAT50_S1000_SEEDS)])
    w3_c50_max_diff = max(*[abs(a - b) for a, b in zip(w3_500_live, EXPECTED_W3_CHAT50_S500_SEEDS)], *[abs(a - b) for a, b in zip(w3_1000_live, EXPECTED_W3_CHAT50_S1000_SEEDS)])
    assert w2_c50_max_diff <= 1e-11 and w3_c50_max_diff <= 1e-11, (w2_c50_max_diff, w3_c50_max_diff)
    print(
        f"  [CHAT50 PARITY OK] W2 max_diff={w2_c50_max_diff:.2e}, W3 max_diff={w3_c50_max_diff:.2e} | "
        f"W3S@500={np.mean([c50_full_res['W3S@500'][f's{s}']['mean_kl_first32_full_vocab_unrounded'] for s in SEEDS_3]):.4e} | "
        f"W3S@1000={np.mean([c50_full_res['W3S@1000'][f's{s}']['mean_kl_first32_full_vocab_unrounded'] for s in SEEDS_3]):.4e}",
        flush=True,
    )

    c50_mod.release_chat50_fp32_context(fp32_ctx)
    del fp32_ctx, ref_chat_cache, chat50_ids, W_lm, orig_snap, lm_head, _norm, _layers
    gc.collect()
    torch.cuda.empty_cache()
    assert torch.backends.cuda.matmul.allow_tf32 is False and torch.backends.cudnn.allow_tf32 is False

    # ==== PHASE 3b: IEEE fp32 KD fresh monitor (steps 100..1,000) + Zero-Training Companion 1 (W3S-64 in-pool KL) ====
    print(f"\n[PHASE 3b] Running IEEE fp32 KD fresh monitor ({n_pos_f} pos) + Companion 1 (W3S-64 in-pool: {n_pos_w3s64_f32} first-32 / {n_pos_w3s64_k16} kfac16)...", flush=True)
    gp_mod.set_gemma_attn_impl(model, "eager")
    n_layers = int(lm.config.num_hidden_layers)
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

    def _extract_h_for(blks: list[dict[str, Any]], pos_lists: list[list[list[int]]]) -> Any:
        ps = []
        for blk, pl in zip(blks, pos_lists):
            hp, _ = kd_mod.replay_selected_pos_fp32_tail(layers_f32, norm_f32, lm, blk, pl, START_LAYER, dev, None)
            ps.append(hp)
        return torch.cat(ps, dim=0)

    def _eval_pool_per_prompt_kl(
        dq: dict[tuple[int, int], Any],
        blks: list[dict[str, Any]],
        pos_lists: list[list[list[int]]],
        h0_ref: Any,
        prompt_n_pos: list[int],
    ) -> dict[str, Any]:
        sd0_mod.apply_scaled_delta_fp32_tail(layers_f32, orig_q_f32, START_LAYER, dq, 1.0, dev)
        assert sd0_mod.verify_fp32_untargeted_exact(layers_f32, orig_q_f32, START_LAYER, UNION6) is True
        ht = _extract_h_for(blks, pos_lists)
        sd0_mod.apply_scaled_delta_fp32_tail(layers_f32, orig_q_f32, START_LAYER, {}, 0.0, dev)
        assert sd0_mod.verify_fp32_untargeted_exact(layers_f32, orig_q_f32, START_LAYER, ()) is True
        res = fp32_per_token_kl_and_argmax(h0_ref, ht, W_f32, sc_val, chunk=64)
        del ht
        p_sums, p_lens = aggregate_per_prompt_kl(res["kl_per_tok"], prompt_n_pos)
        arg_m = float(np.mean([a == b for a, b in zip(res["arg0"], res["argt"])]))
        return {
            "kl": float(res["mean_kl_full_vocab"]),
            "argmax_match": round(arg_m, 6),
            "p_sums": p_sums,
            "p_lens": p_lens,
        }

    h0_fr = _extract_h_for(b15_f, pos_fresh)
    h0_w3s64_f32 = _extract_h_for(b15_w3s64, pos_w3s64_f32)
    h0_w3s64_k16 = _extract_h_for(b15_w3s64, pos_w3s64_k16)
    z_fr = fp32_per_token_kl_and_argmax(h0_fr, h0_fr, W_f32, sc_val, chunk=64)
    z_ip = fp32_per_token_kl_and_argmax(h0_w3s64_f32, h0_w3s64_f32, W_f32, sc_val, chunk=64)
    assert z_fr["mean_kl_full_vocab"] == 0.0 and z_ip["mean_kl_full_vocab"] == 0.0

    # Live parity on W2@500/1000 and W3@500/1000 on KD fresh pool (+ extract exact per-prompt arrays for bootstrap!)
    kd_prompt_sums: dict[str, dict[int, np.ndarray]] = {}
    kd_n_tok = np.asarray(fresh_prompt_n_pos, dtype=np.int64)
    for bnm in ("W2@500", "W2@1000", "W3@500", "W3@1000"):
        kd_prompt_sums[bnm] = {}
        for s in SEEDS_3:
            r_k = _eval_pool_per_prompt_kl(ref_deltas[bnm][s], b15_f, pos_fresh, h0_fr, fresh_prompt_n_pos)
            kd_prompt_sums[bnm][s] = r_k["p_sums"]

    w2_mon_500 = [float(kd_prompt_sums["W2@500"][s].sum() / kd_n_tok.sum()) for s in SEEDS_3]
    w2_mon_1000 = [float(kd_prompt_sums["W2@1000"][s].sum() / kd_n_tok.sum()) for s in SEEDS_3]
    w3_mon_500 = [float(kd_prompt_sums["W3@500"][s].sum() / kd_n_tok.sum()) for s in SEEDS_3]
    w3_mon_1000 = [float(kd_prompt_sums["W3@1000"][s].sum() / kd_n_tok.sum()) for s in SEEDS_3]
    w2_mon_rel = max(
        max(abs(a - b) / b for a, b in zip(w2_mon_500, w3_mod.EXPECTED_KD_R4_W2_500_SEEDS)),
        max(abs(a - b) / b for a, b in zip(w2_mon_1000, w3_mod.EXPECTED_KD_R4_W2_1000_SEEDS)),
    )
    w3_mon_rel = max(
        max(abs(a - b) / b for a, b in zip(w3_mon_500, EXPECTED_W3_MON_S500_SEEDS)),
        max(abs(a - b) / b for a, b in zip(w3_mon_1000, EXPECTED_W3_MON_S1000_SEEDS)),
    )
    assert w2_mon_rel <= 1e-8 and w3_mon_rel <= 1e-8, (w2_mon_rel, w3_mon_rel)
    w2_mon_ratio = float(np.mean(w2_mon_1000)) / float(np.mean(w2_mon_500))
    w3_mon_ratio = float(np.mean(w3_mon_1000)) / float(np.mean(w3_mon_500))
    print(f"  [KD MONITOR PARITY OK] W2 rel={w2_mon_rel:.2e} ({w2_mon_ratio:.4f}x) | W3 rel={w3_mon_rel:.2e} ({w3_mon_ratio:.4f}x)", flush=True)

    # W3S 10-step KD fresh monitor curve (steps 100..1,000 x 3 seeds, written straight to JSON!)
    monitor_curve: dict[str, Any] = {}
    kd_prompt_sums["W3S@500"] = {}
    kd_prompt_sums["W3S@1000"] = {}
    for st in MONITOR_STEPS:
        st_kls: list[float] = []
        st_args: list[float] = []
        st_l2s: list[float] = []
        st_fpens: list[float] = []
        for s in SEEDS_3:
            res_st = _eval_pool_per_prompt_kl(monitor_dqs[s][st], b15_f, pos_fresh, h0_fr, fresh_prompt_n_pos)
            st_kls.append(res_st["kl"])
            st_args.append(res_st["argmax_match"])
            st_l2s.append(float(monitor_train_stats[s][st]["delta_l2"]))
            st_fpens.append(float(monitor_train_stats[s][st]["w3s_kfac_pen_post"]))
            if st == 500:
                kd_prompt_sums["W3S@500"][s] = res_st["p_sums"]
            elif st == 1000:
                kd_prompt_sums["W3S@1000"][s] = res_st["p_sums"]
        m_kl = float(np.mean(st_kls))
        monitor_curve[f"step_{st}"] = {
            "step": int(st),
            "mean_kl": float(f"{m_kl:.8e}"),
            "mean_kl_unrounded": m_kl,
            "kl_seeds": st_kls,
            "argmax_match_mean": round(float(np.mean(st_args)), 6),
            "argmax_match_seeds": st_args,
            "delta_l2_mean": round(float(np.mean(st_l2s)), 6),
            "w3s_kfac_pen_mean": float(f"{float(np.mean(st_fpens)):.6e}"),
            "source": "live_fp32",
        }
        print(
            f"  [MON step {st:4d}] fresh_fp32_KL={m_kl:.4e} (seeds={[round(x*1e5, 2) for x in st_kls]}e-5) | "
            f"||dW||={np.mean(st_l2s):.3f} | w3s_kfac={np.mean(st_fpens):.3e}",
            flush=True,
        )

    # Zero-Training Companion 1: In-pool fp32 KL on the 64 W3S prompts for BOTH W3S and W3 @500 & 1,000
    inpool_f32_sums: dict[str, dict[int, np.ndarray]] = {}
    inpool_k16_sums: dict[str, dict[int, np.ndarray]] = {}
    inpool_f32_ntok = np.asarray(w3s64_f32_prompt_n_pos, dtype=np.int64)
    inpool_k16_ntok = np.asarray(w3s64_k16_prompt_n_pos, dtype=np.int64)
    for bnm in ("W3@500", "W3@1000", "W3S@500", "W3S@1000"):
        inpool_f32_sums[bnm] = {}
        inpool_k16_sums[bnm] = {}
        for s in SEEDS_3:
            r_f32 = _eval_pool_per_prompt_kl(ref_deltas[bnm][s], b15_w3s64, pos_w3s64_f32, h0_w3s64_f32, w3s64_f32_prompt_n_pos)
            r_k16 = _eval_pool_per_prompt_kl(ref_deltas[bnm][s], b15_w3s64, pos_w3s64_k16, h0_w3s64_k16, w3s64_k16_prompt_n_pos)
            inpool_f32_sums[bnm][s] = r_f32["p_sums"]
            inpool_k16_sums[bnm][s] = r_k16["p_sums"]

    del monitor_dqs, b15_f, b15_w3s64, pos_fresh, pos_w3s64_f32, pos_w3s64_k16, h0_fr, h0_w3s64_f32, h0_w3s64_k16
    del orig_q_f32, W_f32, layers_f32, norm_f32, lm, ref_deltas, softcap
    gc.collect()
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    resid_mb = round(torch.cuda.memory_allocated(dev) / (1024.0 * 1024.0), 2)
    assert resid_mb < 128.0, f"Residual VRAM {resid_mb} MB >= 128 MB"

    # Assert ALL 21 upstream saved deltas + saved W3 K-FAC untouched post-run
    for s in SEEDS_3:
        assert old_s2.sha256_file(u6b_delta_paths[s]) == iw_mod.EXPECTED_U6B_DELTA_SHAS[s]
        assert old_s2.sha256_file(m2_delta_paths[s]) == iw_mod.EXPECTED_M2_DELTA_SHAS[s]
        assert old_s2.sha256_file(w_delta_paths[s]) == w2_mod.EXPECTED_W_DELTA_SHAS[s]
        assert old_s2.sha256_file(w2_delta_paths_500[s]) == w3_mod.EXPECTED_W2_DELTA_SHAS_500[s]
        assert old_s2.sha256_file(w2_delta_paths_1000[s]) == w3_mod.EXPECTED_W2_DELTA_SHAS_1000[s]
        assert old_s2.sha256_file(w3_delta_paths_500[s]) == EXPECTED_W3_DELTA_SHAS_500[s]
        assert old_s2.sha256_file(w3_delta_paths_1000[s]) == EXPECTED_W3_DELTA_SHAS_1000[s]
    assert old_s2.sha256_file(w3_kfac_path) == EXPECTED_W3_KFAC_SHA

    # ==== PHASE 4: Paired prompt KL bootstraps, Companion 1, Synth/Item V summaries, Labels & Referee ====
    r_kl = np.random.default_rng(SEED_W3S_BOOT_KL)

    kl_paired_boot: dict[str, Any] = {"chat50_fp32": {}, "kd_fresh_fp32": {}}
    for st_lbl, st_num in (("step_500", "500"), ("step_1000", "1000")):
        kl_paired_boot["chat50_fp32"][st_lbl] = {
            "W3S_vs_W3": paired_prompt_kl_bootstrap(c50_prompt_sums[f"W3@{st_num}"], c50_prompt_sums[f"W3S@{st_num}"], c50_n_tok, r_kl),
            "W3S_vs_W2": paired_prompt_kl_bootstrap(c50_prompt_sums[f"W2@{st_num}"], c50_prompt_sums[f"W3S@{st_num}"], c50_n_tok, r_kl),
            "W3_vs_W2": paired_prompt_kl_bootstrap(c50_prompt_sums[f"W2@{st_num}"], c50_prompt_sums[f"W3@{st_num}"], c50_n_tok, r_kl),
        }
        kl_paired_boot["kd_fresh_fp32"][st_lbl] = {
            "W3S_vs_W3": paired_prompt_kl_bootstrap(kd_prompt_sums[f"W3@{st_num}"], kd_prompt_sums[f"W3S@{st_num}"], kd_n_tok, r_kl),
            "W3S_vs_W2": paired_prompt_kl_bootstrap(kd_prompt_sums[f"W2@{st_num}"], kd_prompt_sums[f"W3S@{st_num}"], kd_n_tok, r_kl),
            "W3_vs_W2": paired_prompt_kl_bootstrap(kd_prompt_sums[f"W2@{st_num}"], kd_prompt_sums[f"W3@{st_num}"], kd_n_tok, r_kl),
        }
    kl_paired_boot["kd_fresh_fp32"]["step_growth_1000_vs_500"] = {
        "W3S": paired_prompt_kl_bootstrap(kd_prompt_sums["W3S@500"], kd_prompt_sums["W3S@1000"], kd_n_tok, r_kl),
        "W3": paired_prompt_kl_bootstrap(kd_prompt_sums["W3@500"], kd_prompt_sums["W3@1000"], kd_n_tok, r_kl),
        "W2": paired_prompt_kl_bootstrap(kd_prompt_sums["W2@500"], kd_prompt_sums["W2@1000"], kd_n_tok, r_kl),
    }
    kl_paired_boot["chat50_fp32"]["step_growth_1000_vs_500"] = {
        "W3S": paired_prompt_kl_bootstrap(c50_prompt_sums["W3S@500"], c50_prompt_sums["W3S@1000"], c50_n_tok, r_kl),
        "W3": paired_prompt_kl_bootstrap(c50_prompt_sums["W3@500"], c50_prompt_sums["W3@1000"], c50_n_tok, r_kl),
        "W2": paired_prompt_kl_bootstrap(c50_prompt_sums["W2@500"], c50_prompt_sums["W2@1000"], c50_n_tok, r_kl),
    }

    # Assemble Companion 1 report (in-pool 64 W3S prompts vs KD fresh 100 prompts for BOTH W3S and W3 @500 & 1,000)
    def _build_comp1_variant(ip_sums: dict[str, dict[int, np.ndarray]], ip_ntok: np.ndarray, pos_desc: str) -> dict[str, Any]:
        out_v: dict[str, Any] = {"position_rule": pos_desc, "n_prompts_in_pool": N_W3S_TOTAL, "n_positions_in_pool": int(ip_ntok.sum())}
        for fam in ("W3S", "W3"):
            fe: dict[str, Any] = {}
            for st_lbl, st_num in (("step_500", "500"), ("step_1000", "1000")):
                bnm = f"{fam}@{st_num}"
                ip_ci = single_arm_prompt_kl_ci(ip_sums[bnm], ip_ntok, r_kl)
                fr_ci = single_arm_prompt_kl_ci(kd_prompt_sums[bnm], kd_n_tok, r_kl)
                ip_m = ip_ci["mean_unrounded"]
                fr_m = fr_ci["mean_unrounded"]
                fe[st_lbl] = {
                    "in_pool_64_kl": ip_ci,
                    "kd_fresh_100_kl": fr_ci,
                    "ratio_in_pool_over_fresh": round(ip_m / max(fr_m, 1e-30), 6),
                    "ratio_fresh_over_in_pool": round(fr_m / max(ip_m, 1e-30), 6),
                    "gap_fresh_minus_in_pool": float(f"{(fr_m - ip_m):.8e}"),
                    "gap_in_pool_minus_fresh": float(f"{(ip_m - fr_m):.8e}"),
                    "per_seed_ratio_in_pool_over_fresh": [
                        round(ip_ci["seeds"][i] / max(fr_ci["seeds"][i], 1e-30), 6) for i in range(len(SEEDS_3))
                    ],
                }
            fe["in_pool_ratio_1000_over_500"] = round(
                fe["step_1000"]["in_pool_64_kl"]["mean_unrounded"] / max(fe["step_500"]["in_pool_64_kl"]["mean_unrounded"], 1e-30), 6
            )
            fe["kd_fresh_ratio_1000_over_500"] = round(
                fe["step_1000"]["kd_fresh_100_kl"]["mean_unrounded"] / max(fe["step_500"]["kd_fresh_100_kl"]["mean_unrounded"], 1e-30), 6
            )
            out_v[fam] = fe
        out_v["paired_W3S_vs_W3_on_same_64_in_pool_prompts"] = {
            "step_500": paired_prompt_kl_bootstrap(ip_sums["W3@500"], ip_sums["W3S@500"], ip_ntok, r_kl),
            "step_1000": paired_prompt_kl_bootstrap(ip_sums["W3@1000"], ip_sums["W3S@1000"], ip_ntok, r_kl),
        }
        return out_v

    comp1_report = {
        "primary_first32_reply_positions_matching_kd_fresh": _build_comp1_variant(
            inpool_f32_sums, inpool_f32_ntok, "First-32 reply tokens (up to 32) per prompt, identical to KD fresh_chat protocol."
        ),
        "companion_kfac16_guarded_positions": _build_comp1_variant(
            inpool_k16_sums, inpool_k16_ntok, "Exact <= 16 linspace reply positions per prompt guarded by K-FAC (r0_chat rule)."
        ),
    }

    # Synthetic & Item V summaries (paired vs W3, W2, W, U6B, UNTOUCHED)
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

    rsy_p, rsy_c = [np.random.default_rng(c) for c in np.random.SeedSequence(SEED_W3S_BOOT_SYNTH).spawn(2)]
    rv_p = np.random.default_rng(SEED_W3S_BOOT_V_POOL)
    rv_c = np.random.default_rng(SEED_W3S_BOOT_V_CLUST)

    def _summarize_ckpt(
        step_n: int,
        recs: list[dict[str, Any]],
        pr_map: dict[int, np.ndarray],
        arm_v_key: str,
        w3_v_key: str,
        w2_v_key: str,
        w3_pr_map: dict[int, np.ndarray],
        w2_pr_map: dict[int, np.ndarray],
        w3_dp_map: dict[int, Path],
        w2_dp_map: dict[int, Path],
        dp_map: dict[int, Path],
    ) -> dict[str, Any]:
        gs = fu_mod.summarize_group_any_n(f"{GROUP_NAME}_step{step_n}", UNION6, recs, unt_aggs, u_wt2_bos, u_wt2_raw)
        gs["frozen_config"] = {
            "name": "kfac_pen_mu2000_s1000_smalldolly64",
            "mu": FROZEN_MU,
            "steps": W3S_TOTAL_STEPS,
            "lambda_kl": 0.0,
        }
        gs["mix"] = "VARIED_9600_ITEM_W"
        gs["checkpoint_step"] = step_n
        gs["total_schedule_steps"] = W3S_TOTAL_STEPS
        gs["lr_at_checkpoint"] = round(w2_mod.cosine_lr_at_step(step_n, W3S_TOTAL_STEPS), 8)
        gs["chat_cost_50_legacy_bf16_note"] = "Legacy bf16 chat_cost_50_mean is RETIRED below 1e-3 (89851fa); use chat50_fp32."
        cb = v0935.evaluate_cost_bars(
            unt_pri, [r["forms"]["primary"] for r in recs], [float(r["d_wt2_bos_nll"]) for r in recs], u_wt2_bos,
        )
        cb["entity_in_box_B_caveat_1624pt"] = "c2:entity_in_box:B (untouched 0.03125) cannot detect damage."
        w8_hits = sum(int((pr_map[s][w8_ix] == ans_arr[w8_ix]).sum()) for s in SEEDS_3)

        sy_vs_unt, sy_vs_u6b, sy_vs_w, sy_vs_w2, sy_vs_w3 = {}, {}, {}, {}, {}
        for lbl, ix in synth_slices:
            u_ok = {s: (t1_p0[ix] == ans_arr[ix]).astype(np.int64) for s in SEEDS_3}
            u6_ok = {s: (u6b_preds_pri[s][ix] == ans_arr[ix]).astype(np.int64) for s in SEEDS_3}
            w_ok = {s: (w_preds_pri[s][ix] == ans_arr[ix]).astype(np.int64) for s in SEEDS_3}
            w2_ok = {s: (w2_pr_map[s][ix] == ans_arr[ix]).astype(np.int64) for s in SEEDS_3}
            w3_ok = {s: (w3_pr_map[s][ix] == ans_arr[ix]).astype(np.int64) for s in SEEDS_3}
            e_ok = {s: (pr_map[s][ix] == ans_arr[ix]).astype(np.int64) for s in SEEDS_3}
            sy_vs_unt[lbl] = iw_mod.paired_binary_boot_both(u_ok, e_ok, rsy_p, rsy_c)
            sy_vs_u6b[lbl] = iw_mod.paired_binary_boot_both(u6_ok, e_ok, rsy_p, rsy_c)
            sy_vs_w[lbl] = iw_mod.paired_binary_boot_both(w_ok, e_ok, rsy_p, rsy_c)
            sy_vs_w2[lbl] = iw_mod.paired_binary_boot_both(w2_ok, e_ok, rsy_p, rsy_c)
            sy_vs_w3[lbl] = iw_mod.paired_binary_boot_both(w3_ok, e_ok, rsy_p, rsy_c)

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
                w3_t1 = {s: (arms_v[w3_v_key][s][fm]["top1"][ix] == a_s).astype(np.int64) for s in SEEDS_3}
                e_t1 = {s: (arms_v[arm_v_key][s][fm]["top1"][ix] == a_s).astype(np.int64) for s in SEEDS_3}
                e_d10 = {s: (arms_v[arm_v_key][s][fm]["d10_top1"][ix] == a_s).astype(np.int64) for s in SEEDS_3}
                w3_d10 = {s: (arms_v[w3_v_key][s][fm]["d10_top1"][ix] == a_s).astype(np.int64) for s in SEEDS_3}
                nd_s = [float(np.mean([int(x) not in d10_set for x in arms_v[arm_v_key][s][fm]["top1"][ix]])) for s in SEEDS_3]
                ms_s = [float(arms_v[arm_v_key][s][fm]["d10_mass"][ix].mean()) for s in SEEDS_3]
                cp_s = [float((arms_v[arm_v_key][s][fm]["top1"][ix] == c_s).mean()) for s in SEEDS_3]
                eh = sum(int(e_t1[s].sum()) for s in SEEDS_3)
                iv_p[fm][sk] = {
                    "n": int(ix.size),
                    "hits_of_3n": eh,
                    "w3s_non_digit_rate_mean": round(float(np.mean(nd_s)), 6),
                    "w3s_d10_mass_mean": round(float(np.mean(ms_s)), 6),
                    "w3s_said_comp_top1_mean": round(float(np.mean(cp_s)), 6),
                    "top1_vs_untouched": iw_mod.paired_binary_boot_both(u_t1, e_t1, rv_p, rv_c),
                    "top1_vs_item_w3": iw_mod.paired_binary_boot_both(w3_t1, e_t1, rv_p, rv_c),
                    "top1_vs_item_w2": iw_mod.paired_binary_boot_both(w2_t1, e_t1, rv_p, rv_c),
                    "top1_vs_item_w": iw_mod.paired_binary_boot_both(w_t1, e_t1, rv_p, rv_c),
                    "top1_vs_union6_broad": iw_mod.paired_binary_boot_both(u6_t1, e_t1, rv_p, rv_c),
                    "d10_companion_vs_item_w3": iw_mod.paired_binary_boot_both(w3_d10, e_d10, rv_p, rv_c),
                }

        bnm_c50 = f"W3S@{step_n}"
        fp32_map = c50_full_res[bnm_c50]
        kls = [float(fp32_map[f"s{s}"]["mean_kl_first32_full_vocab_unrounded"]) for s in SEEDS_3]
        kls_r = [float(fp32_map[f"s{s}"]["mean_kl_first32_fp32ref_full_vocab"]) for s in SEEDS_3]
        id48s = [float(fp32_map[f"s{s}"]["frac_identical_tok_seq_48"]) for s in SEEDS_3]
        c50_m = float(np.mean(kls))
        w3_ref_c50 = EXPECTED_W3_CHAT50_S500_UNROUNDED if step_n == 500 else EXPECTED_W3_CHAT50_S1000_UNROUNDED
        w2_ref_c50 = EXPECTED_W2_CHAT50_S500_UNROUNDED if step_n == 500 else EXPECTED_W2_CHAT50_S1000_UNROUNDED
        return {
            "step": step_n,
            "group_summary": gs,
            "weak8_primary_hits_of_3840": w8_hits,
            "weak8_primary_unrounded": w8_hits / 3840.0,
            "cost_bars": cb,
            "alias_chain_7class_primary": ac7,
            "paired_synth_vs_untouched": sy_vs_unt,
            "paired_synth_vs_item_w3": sy_vs_w3,
            "paired_synth_vs_item_w2": sy_vs_w2,
            "paired_synth_vs_item_w": sy_vs_w,
            "paired_synth_vs_union6_broad": sy_vs_u6b,
            "item_v_paired": iv_p,
            "cosines_vs_item_w3_f64": w2_mod._compute_cosines(dp_map, w3_dp_map),
            "cosines_vs_item_w2_f64": w2_mod._compute_cosines(dp_map, w2_dp_map),
            "cosines_vs_item_w_f64": w2_mod._compute_cosines(dp_map, w_delta_paths),
            "cosines_vs_union6_broad_f64": w2_mod._compute_cosines(dp_map, u6b_delta_paths),
            "chat50_fp32": {
                "mean_kl_first32_full_vocab": float(f"{c50_m:.8e}"),
                "mean_kl_unrounded": c50_m,
                "ratio_vs_item_w3_matching_step": round(c50_m / w3_ref_c50, 6),
                "ratio_vs_item_w3_matching_step_unrounded": c50_m / w3_ref_c50,
                "ratio_vs_item_w2_matching_step": round(c50_m / w2_ref_c50, 6),
                "ratio_vs_item_w2_matching_step_unrounded": c50_m / w2_ref_c50,
                "ratio_vs_union6_broad": round(c50_m / w3_mod.EXPECTED_U6B_CHAT50_KL_UNROUNDED, 6),
                "ratio_vs_union6_broad_unrounded": c50_m / w3_mod.EXPECTED_U6B_CHAT50_KL_UNROUNDED,
                "kl_seeds": kls,
                "mean_kl_fp32ref_full_vocab": float(f"{float(np.mean(kls_r)):.8e}"),
                "mean_id48_teacher_forced": round(float(np.mean(id48s)), 5),
                "id48_seeds": id48s,
                "per_seed_full": fp32_map,
            },
        }

    sum_500 = _summarize_ckpt(500, recs_500, preds_500, "W3S_STEP500", "W3_STEP500", "W2_STEP500", w3_preds_pri_500, w2_preds_pri_500, w3_delta_paths_500, w2_delta_paths_500, dp_500)
    sum_1000 = _summarize_ckpt(1000, recs_1000, preds_1000, "W3S_STEP1000", "W3_STEP1000", "W2_STEP1000", w3_preds_pri_1000, w2_preds_pri_1000, w3_delta_paths_1000, w2_delta_paths_1000, dp_1000)

    labels, referee = classify_item_w3s_and_score_referee(
        list(sum_1000["chat50_fp32"]["kl_seeds"]),
        list(EXPECTED_W3_CHAT50_S1000_SEEDS),
        float(sum_500["chat50_fp32"]["mean_kl_unrounded"]),
        EXPECTED_W3_CHAT50_S500_UNROUNDED,
        float(monitor_curve["step_500"]["mean_kl_unrounded"]),
        float(np.mean(w3_mon_500)),
        float(monitor_curve["step_1000"]["mean_kl_unrounded"]),
        float(np.mean(w3_mon_1000)),
        w2_mon_ratio,
        w3_mon_ratio,
    )

    w3s_mon_ratio = float(monitor_curve["step_1000"]["mean_kl_unrounded"]) / float(monitor_curve["step_500"]["mean_kl_unrounded"])
    report = {
        "status": "OK",
        "schema_version": EVAL_SCHEMA_VERSION,
        "experiment": "item_w3s_small_curated_dolly64_kfac_1000steps",
        "group_name": GROUP_NAME,
        "authority_ref": "AUTHOR'S NOTE 2026-12-09 11:58 PT (Item W3S)",
        "model_chat": f"google/gemma-4-E2B-it@{REV_E2B_IT}",
        "open_book_disclaimer": (
            "Exploratory open-book chat-model result on google/gemma-4-E2B-it. Zero paper/ edits. "
            "Penalty values are reliable only on their own pool; held-out chat50 KL and KD fresh-pool KL are reported."
        ),
        "zero_text_stored": True,
        "q_row_only_deltas_asserted": True,
        "allow_tf32": False,
        "ci_zero_eps_standing_rule": CI_ZERO_TOL,
        "one_factor_ablation_note": (
            "Identical to Item W3 (UNION6, VARIED_9600 w_mix_ids 3ce2ef4c, mu=2000 summed, 1,000 steps, LR=3e-4, "
            "warmup=30, cosine to 0.1x, seeds s101..s103 paired) with ONE change: K-FAC chat component rebuilt on "
            "64 prompts drawn strictly inside W3's 1,024-prompt curated Dolly pool (stratified 8 x 8 categories, "
            "SEED_W3S_PICK = 20262909), keeping 93e324f1's exact component weights and the exact same step-0 probe "
            "scale-match (SEED_W3_PROBE = 20262903). Separates chat pool SIZE (64 vs 1,024) from SOURCE (cal_local vs curated Dolly)."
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
            "steps": W3S_TOTAL_STEPS,
            "early_step": W3S_EARLY_STEP,
            "monitor_steps": list(MONITOR_STEPS),
            "lr": FROZEN_LR,
            "warmup_steps": FROZEN_WARMUP_STEPS,
            "cosine_min_mult": FROZEN_COSINE_MIN_MULT,
            "seeds": list(SEEDS_3),
            "rng_seeds": [int(v0935.SEED_TRAIN_BASE_BROAD + s) for s in SEEDS_3],
        },
        "kfac_w3s_smallchat64_spec": {
            "saved_kfac_sha256": w3s_kfac_sha,
            "component_weights_preserved_from_93e324f1": R0_WEIGHTS,
            "r0_93e324f1_rebuild_max_rel_diff": float(f"{max_rel_93:.3e}"),
            "w3_ed05fb96_rebuild_max_rel_diff": float(f"{max_rel_w3_kf:.3e}"),
            "r0_pool_hashes": r0_pool_hashes,
            "w3s_chat64_pool_audit": w3s_pool_audit,
            "scale_match_to_93e324f1": scale_meta,
            "kfac_psd_audit_w3s": kfac_psd_w3s,
        },
        "kd_fresh_pool_monitor_every_100_steps": {
            "pool_audit": kd_fresh_audit,
            "zero_control_kl": 0.0,
            "w2_live_parity_max_rel_diff": float(f"{w2_mon_rel:.3e}"),
            "w3_live_parity_max_rel_diff": float(f"{w3_mon_rel:.3e}"),
            "w2_reference_ratio_1000_over_500": round(w2_mon_ratio, 6),
            "w3_reference_ratio_1000_over_500": round(w3_mon_ratio, 6),
            "w3s_curve": monitor_curve,
            "w3s_ratio_1000_over_500": round(w3s_mon_ratio, 6),
            "w3s_ratio_1000_over_500_unrounded": w3s_mon_ratio,
            "w3s_train_stats_by_seed": {
                f"s{s}": {f"step_{st}": monitor_train_stats[s][st] for st in MONITOR_STEPS} for s in SEEDS_3
            },
        },
        "paired_prompt_kl_bootstraps_1158pt": kl_paired_boot,
        "companion_1_inpool64_vs_kdfresh": comp1_report,
        "companion_2_per_pool_penalties_and_2x2_chat": comp2_report,
        "seeds": {
            "w_mix_gen_reused": w2_mod.SEED_W_GEN_REUSED,
            "r0_kfac_mc_reused": int(kd_mod.SEED_R0_KFAC_MC),
            "w3_dolly_pick_reused": w3_mod.SEED_W3_DOLLY_PICK,
            "w3_probe_reused": w3_mod.SEED_W3_PROBE,
            "w3_kfac_mc_reused_for_comp2": w3_mod.SEED_W3_KFAC_MC,
            "w3s_pick": SEED_W3S_PICK,
            "w3s_kfac_mc": SEED_W3S_KFAC_MC,
            "w3s_boot_synth_seedseq_spawn2": SEED_W3S_BOOT_SYNTH,
            "w3s_boot_v_pooled": SEED_W3S_BOOT_V_POOL,
            "w3s_boot_v_clustered": SEED_W3S_BOOT_V_CLUST,
            "w3s_boot_kl_prompt_paired": SEED_W3S_BOOT_KL,
            "w3s_unit": SEED_W3S_UNIT,
            "n_boot": N_BOOT,
        },
        "upstream_hashes": {
            "item_w_report": w2_mod.EXPECTED_ITEM_W_REP_SHA,
            "item_w2_report": w3_mod.EXPECTED_W2_REPORT_SHA,
            "item_w3_report": EXPECTED_W3_REPORT_SHA,
            "item_kd_report": w3_mod.EXPECTED_KD_REPORT_SHA,
            "ext_kfac_93e324f1": iw_mod.EXPECTED_EXT_KFAC_SHA,
            "w3_kfac_ed05fb96": EXPECTED_W3_KFAC_SHA,
            "argilla_dolly_15k_curated_en_parquet": w3_mod.EXPECTED_DOLLY_SHA,
            "kd_fresh_chat_jsonl": w3_mod.EXPECTED_KD_FRESH_FILE_SHA,
            "chat50_prompt_ids": chat50_sha,
            "w_mix_ids_sha256": w2_mod.EXPECTED_W_MIX_IDS_SHA,
        },
        "saved_deltas_sha256": {"step500": sha_500, "step1000": sha_1000},
        "parity_and_controls": {
            "item_v_exact_parity_vs_W_W2_W3": True,
            "item_v_zero_control_post_diff": z_post_diff,
            "chat50_zero_control_kl": 0.0,
            "chat50_zero_control_id48": 1.0,
            "chat50_u6b_s101_abs_diff": float(f"{u6_c50_diff:.3e}"),
            "chat50_w2_max_abs_diff": float(f"{w2_c50_max_diff:.3e}"),
            "chat50_w3_max_abs_diff": float(f"{w3_c50_max_diff:.3e}"),
            "chat50_reference_meta": fp32_meta,
            "all_21_upstream_deltas_and_w3_kfac_untouched_post_run": True,
        },
        "wt2_baselines": {"with_bos": u_wt2_bos, "without_bos": u_wt2_raw},
        "labels_1158pt": labels,
        "referee_scorecard_1158pt": referee,
        "step_500_eval": sum_500,
        "step_1000_eval": sum_1000,
        "env": {"python": platform.python_version()},
        "post_unload_vram_mb": resid_mb,
        "elapsed_sec": round(time.time() - t0, 2),
        "script_sha256": old_s2.sha256_file(Path(__file__)),
    }

    rep_str = json.dumps(report, allow_nan=False)
    iw_mod._assert_no_privacy_leak(rep_str, "item_w3s_report")
    old_s2.atomic_write_json(rep_path, report)
    rsha = old_s2.sha256_file(rep_path)
    print(
        f"\n[DONE ITEM W3S] {rep_path.name} ({rep_path.stat().st_size} B, SHA={rsha}) in {report['elapsed_sec']:.1f}s | "
        f"s500 W8={sum_500['weak8_primary_unrounded']:.4f} c50={sum_500['chat50_fp32']['mean_kl_unrounded']:.4e} "
        f"({sum_500['chat50_fp32']['ratio_vs_item_w3_matching_step']:.3f}x W3) mon={monitor_curve['step_500']['mean_kl_unrounded']:.4e} | "
        f"s1000 W8={sum_1000['weak8_primary_unrounded']:.4f} miss={sum_1000['cost_bars']['n_missed_cost_bars']} "
        f"T12={sum_1000['item_v_paired']['primary']['V:T1_T2_pooled']['hits_of_3n']/960:.4f} "
        f"c50={sum_1000['chat50_fp32']['mean_kl_unrounded']:.4e} ({sum_1000['chat50_fp32']['ratio_vs_item_w3_matching_step']:.3f}x W3, "
        f"{sum_1000['chat50_fp32']['ratio_vs_item_w2_matching_step']:.3f}x W2) "
        f"mon={monitor_curve['step_1000']['mean_kl_unrounded']:.4e} ({w3s_mon_ratio:.3f}x vs W3 {w3_mon_ratio:.3f}x / W2 {w2_mon_ratio:.3f}x) | "
        f"LABEL={labels['primary_label']} ref={referee['score_str']} | post_vram={resid_mb:.2f} MB",
        flush=True,
    )


def main() -> None:
    ap = argparse.ArgumentParser(description="Item W3S: UNION6 VARIED_9600 1,000 steps with 64-prompt curated Dolly K-FAC (3 seeds).")
    ap.add_argument("--mode", choices=("self_test", "run"), required=True)
    ap.add_argument("--report-path", default=None)
    args = ap.parse_args()
    if args.mode == "self_test":
        mode_self_test()
    else:
        mode_run(args)


if __name__ == "__main__":
    main()
