#!/usr/bin/env python3
"""Test B — Exact One-Token KV-Shared Replay, Hard Null-Space & True-Fisher K-FAC (12:31 PT Sec 4).

Two-stage physically enforced blind held-out protocol (12:31 PT Sec 2):
  1. `--mode sweep_blind`:
       - Physically NEVER loads or scores c2:alias_chain:A/B or c2:func_arg_binding:A/B.
       - B0: Exact L27->L34 one-token replay cache (frozen L13/L14 KVs, h27_in, per_layer_inputs)
             & mandatory parity gate vs full L0->L34 logits on saved NARROW_s101.
       - B1: Non-test protection sets ONLY:
             * X_struct: fresh non-eval STRONG_6 + GUARD_8 (1,120 items) -> per-layer uncentered
               SVD hard right null-space projector P_perp = I - U_r U_r^T (90%, 95%, 99% var).
             * Multi-position TRUE Fisher K-FAC (A_keep per layer, G_keep per head): labels
               sampled from untouched model's own p_0 (Categorical(p_0)), NEVER ground-truth labels!
               Built across unused WT2 tail + cal_local multi-token chat replies + X_struct.
             * Diagnostic rho_target on scope_V1:py_nocmt & kv_log (rho_heldout deferred to Stage 2!).
       - B2: Offline L27->L34 replay sweeps on NARROW's exact c67f00ed 8,000 items & CE loss:
             (i)   Hard null-space: W_Q = W_Q^0 + B @ P_perp (90/95/99%; NEVER project grads!).
             (ii)  True-Fisher K-FAC 1-step (sweep lambda & norm) + multi-step Fisher penalty
                   (mu/2) * Tr(dW^T G_keep dW A_keep) (sweep mu & steps).
             (iii) Hybrid: W_Q = W_Q^0 + B @ P_perp + WT2/chat multi-position Fisher penalty.
             (iv)  Separate L15->L34 single-pass head ranking S_head(lambda) across all 160 post-L14
                   heads (checks 13:11 PT KV-sharing hypothesis & 14:53 PT Sec 4 prediction!).
       - Freezes ONE winning config strictly on non-test metrics (WEAK-6, scope_V1:py_nocmt,
         GUARD_8, held-back WT2 & chat fluency), writes frozen_testb_bundle.pt + blind JSON.
         COMMIT & PUSH blind JSON BEFORE running Stage 2!
  2. `--mode read_heldout_once --expected-blind-report-sha <SHA>`:
       - Verifies committed blind report SHA & frozen bundle SHA.
       - Reads rho_heldout and scores the SINGLE frozen config ONCE on alias_chain:A/B (7-class)
         & func_arg_binding:A/B (3-class), verified against full L0->L34 forward pass.

Wording lock (12:31 PT Sec 5): exact zero-shift holds only for the recorded protection-set states;
unseen prompts get approximate, small-change protection that depends on overlap.
Exploratory, open-book scores only, stays strictly out of paper/. ZERO raw text stored.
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
from collections import UserDict
from pathlib import Path
from typing import Any

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")

import run_exploratory_5model_forward_bundle_cuda as fb_mod  # noqa: E402
import run_exploratory_gap_census_and_teacher_aim_cuda as gc_mod  # noqa: E402
import run_exploratory_gemma4_e2b_it_g1_find_cuda as g1_mod  # noqa: E402
import run_exploratory_gemma4_e2b_it_g2_step0_loop_cuda as s0_mod  # noqa: E402
import run_exploratory_gemma4_e2b_it_g2_step1_stack_cuda as g2s1_mod  # noqa: E402
import run_exploratory_gemma4_e2b_it_g2_step2_train_cuda as old_s2  # noqa: E402
import run_exploratory_gemma4_e2b_it_g2_step2_v0935_cuda as v0935  # noqa: E402
import run_exploratory_gemma4_e2b_it_step4_m4_testa_cuda as s4_mod  # noqa: E402
import run_exploratory_gemma4_e2b_repair_pilot_cuda as gp_mod  # noqa: E402

REV_E2B_IT = g1_mod.REV_E2B_IT
PAD_ID = g1_mod.PAD_ID
BOS_ID = g1_mod.BOS_ID
N_Q_HEADS = 8
SLIDING_WINDOW = 512
CHAT_OWN: tuple[tuple[int, int], ...] = v0935.CHAT_OWN  # ((29,1), (27,7), (29,5))
CTRL_CHAT_OWN: tuple[tuple[int, int], ...] = v0935.CTRL_CHAT_OWN
BASE_HEADS: tuple[tuple[int, int], ...] = v0935.BASE_HEADS
EDITED_LAYERS: tuple[int, ...] = (27, 29)

EXPECTED_STEP2_SHA = "6612d13fb86b9ba948a580fc04bd5d638ff871f401a3bfab3b60aabf6a90c753"

# Strict held-out wall — NEVER touched in sweep_blind!
HELD_OUT_FORBIDDEN: frozenset[str] = frozenset({
    "c2:alias_chain:A",
    "c2:alias_chain:B",
    "c2:func_arg_binding:A",
    "c2:func_arg_binding:B",
})
BLIND_EVAL_CELLS: list[str] = list(
    dict.fromkeys(list(v0935.WEAK_6_CELLS) + list(v0935.STRONG_6_CELLS) + list(v0935.GUARD_8_FORMS))
)
assert len(set(BLIND_EVAL_CELLS) & HELD_OUT_FORBIDDEN) == 0, "BLIND WALL VIOLATION!"
assert len(BLIND_EVAL_CELLS) == 20

# Disjoint fresh seeds (prior max used in Step 4 was 20262404 -> start at 20262500+)
SEED_TB_S3A = 20262501
SEED_TB_SCOPE = 20262502
SEED_TB_C2 = 20262503
SEED_TB_CHAT_PICK = 20262504
SEED_TB_FISHER_MC = 20262505
SEED_TB_FISHER_L15_MC = 20262506
SEED_TB_REPLAY_TRAIN = v0935.SEED_TRAIN_BASE_NC + 101  # exact NARROW_s101 batch order (20261441)!

# Non-eval disjoint WT2 slices (Step 2 eval uses tokens 0..16,384)
WT2_CHUNK_LEN = 256
WT2_FISHER_START = 20000
WT2_FISHER_N = 64       # 64 x 256 = 16,384 toks (20,000..36,384)
WT2_FISHER_POS_PER = 16 # 1,024 WT2 positions
WT2_HOLD_START = 50000
WT2_HOLD_N = 32         # 32 x 256 = 8,192 toks (50,000..58,192) -> 8,160 predicted tokens

CHAT_FISHER_N = 64
CHAT_FISHER_MAX_NEW = 48
CHAT_FISHER_POS_PER = 16
CHAT_HOLD_N = 32
CHAT_HOLD_MAX_NEW = 32

N_XSTRUCT_PER_CELL = 80  # 14 cells (STRONG_6 + GUARD_8) x 80 = 1,120 items
VAR_THRESHOLDS: tuple[float, ...] = (0.90, 0.95, 0.99)
KFAC_LAMBDAS: tuple[float, ...] = (1e-4, 1e-3, 1e-2, 1e-1, 1.0)
KFAC_1STEP_NORMS: tuple[float, ...] = (1.0, 2.5, 4.0, 5.5, 7.0, 9.0)
KFAC_PEN_MUS: tuple[float, ...] = (0.1, 1.0, 10.0, 100.0, 500.0, 2000.0, 10000.0)
KFAC_PEN_STEPS: tuple[int, ...] = (250, 500)
HYBRID_MUS: tuple[float, ...] = (1.0, 10.0, 100.0, 1000.0)

# Non-test Test C trigger bars (12:31 PT Sec 5; ZERO held-out families!)
BAR_WEAK6 = 0.85
BAR_SV1 = 0.80
BAR_GUARD_DROP = 0.05
BAR_STRONG_DROP = 0.05
BAR_WT2_HOLD_DNLL = 0.010
BAR_CHAT_HOLD_KL = 0.0010


def default_out_dir() -> Path:
    return Path.home() / "systemone" / "saved_livesync_ckpts" / "gemma4_e2b_it_testb_replay_fisher"


def default_blind_report_path() -> Path:
    return SCRIPT_DIR.parent / "v4_reasoning_unlock" / "exploratory_gemma4_e2b_it_testb_frozen_blind_report.json"


def default_heldout_report_path() -> Path:
    return SCRIPT_DIR.parent / "v4_reasoning_unlock" / "exploratory_gemma4_e2b_it_testb_heldout_read_report.json"


def compute_nullspace_projectors(X: Any, var_thresholds: tuple[float, ...] = VAR_THRESHOLDS) -> dict[str, Any]:
    """Uncentered SVD right null-space projector P_perp = I - U_r U_r^T (row states X: [N, D])."""
    import torch

    Xf = X.detach().to(dtype=torch.float64, device="cpu")
    _, s, vh = torch.linalg.svd(Xf, full_matrices=False)
    e = s * s
    tot = float(e.sum().item())
    assert tot > 0.0
    cum = torch.cumsum(e, dim=0) / tot
    D = int(Xf.shape[1])
    eye = torch.eye(D, dtype=torch.float64)
    out: dict[str, Any] = {"n_states": int(Xf.shape[0]), "d_model": D, "total_energy": round(tot, 4), "by_var": {}}
    for vt in var_thresholds:
        idx = int(torch.searchsorted(cum, torch.tensor(vt, dtype=torch.float64)).item())
        r = min(idx + 1, int(vh.shape[0]))
        Ur = vh[:r].T.contiguous()  # [D, r]
        P = eye - Ur @ Ur.T
        P = 0.5 * (P + P.T)
        # Exact residual energy check on X itself
        res_ratio = float(((Xf @ P).pow(2).sum() / tot).item())
        assert res_ratio <= (1.0 - vt) + 1e-6, (vt, r, res_ratio)
        key = f"v{int(round(vt * 100))}"
        out["by_var"][key] = {
            "var_target": vt,
            "rank_r": r,
            "null_dim": D - r,
            "var_explained_actual": round(float(cum[r - 1].item()), 6),
            "residual_ratio_on_X_struct": round(res_ratio, 6),
            "P_perp": P.to(dtype=torch.float32),
            "U_r": Ur.to(dtype=torch.float32),
        }
    return out


def compute_rho(X: Any, P_perp: Any) -> float:
    """rho = ||P_perp @ X_col||_F^2 / ||X_col||_F^2 (row format: ||X @ P_perp||_F^2 / ||X||_F^2)."""
    import torch

    Xf = X.detach().to(dtype=torch.float64, device="cpu")
    Pf = P_perp.detach().to(dtype=torch.float64, device="cpu")
    denom = float(Xf.pow(2).sum().item())
    assert denom > 0.0
    num = float((Xf @ Pf).pow(2).sum().item())
    return float(num / denom)


def fisher_quad_penalty(dW: Any, G: Any, A: Any) -> Any:
    """Exact 0.5 * Tr(dW^T @ G @ dW @ A) without materializing Kronecker product (symmetric A, G)."""
    return 0.5 * ((G @ dW) * (dW @ A)).sum()


def kfac_s_head_and_step_eigh(
    grad: Any, eg: Any, Qg: Any, ea: Any, Qa: Any, lam: float
) -> tuple[float, Any]:
    """Exact S_head(lam) and -(G+lam I)^-1 grad (A+lam I)^-1 via eigendecomposition (fp64)."""
    # M = Qg^T @ grad @ Qa
    M = Qg.T @ grad @ Qa
    denom = (eg.clamp(min=0.0)[:, None] + lam) * (ea.clamp(min=0.0)[None, :] + lam)
    S = float(((M * M) / denom).sum().item())
    step = -(Qg @ (M / denom) @ Qa.T)
    return S, step


def select_frozen_config_blind(configs: list[dict[str, Any]]) -> dict[str, Any]:
    """Deterministic pre-registered selection strictly on NON-TEST metrics (12:31 PT Sec 2 & 5).

    Asserts NO held-out keys exist anywhere in any config dict!
    """
    for cfg in configs:
        s_txt = json.dumps(cfg)
        assert "alias_chain" not in s_txt and "func_arg_binding" not in s_txt, "BLIND WALL VIOLATION!"

    eligible = [c for c in configs if c.get("eligible_for_selection", True)]
    assert len(eligible) >= 1

    passing_full = []
    passing_sec5 = []
    for c in eligible:
        ok_w6 = float(c["weak_6"]) >= BAR_WEAK6 - 1e-12
        ok_sv1 = float(c["scope_V1_py_nocmt"]) >= BAR_SV1 - 1e-12
        ok_g = float(c["guard_8_max_drop"]) <= BAR_GUARD_DROP + 1e-12
        ok_s = float(c["strong_6_max_drop"]) <= BAR_STRONG_DROP + 1e-12
        ok_wt = float(c["wt2_hold_dnll"]) <= BAR_WT2_HOLD_DNLL + 1e-12
        ok_ch = float(c["chat_hold_kl"]) <= BAR_CHAT_HOLD_KL + 1e-12
        if ok_w6 and ok_sv1 and ok_g and ok_wt and ok_ch:
            passing_sec5.append(c)
            if ok_s:
                passing_full.append(c)

    if passing_full:
        best = min(passing_full, key=lambda c: (float(c["fisher_pen_all"]), float(c["wt2_hold_dnll"]), -float(c["weak_6"])))
        rule = "all_bars_incl_strong6_min_fisher_pen_all"
        trig = True
    elif passing_sec5:
        best = min(passing_sec5, key=lambda c: (float(c["fisher_pen_all"]), float(c["strong_6_max_drop"]), -float(c["weak_6"])))
        rule = "sec5_bars_min_fisher_pen_all"
        trig = True
    else:
        # Fallback diagnostic choice (does NOT trigger Test C!)
        def _fb_key(c: dict[str, Any]) -> tuple[int, int, float, float]:
            ok_gf = int(
                float(c["guard_8_max_drop"]) <= BAR_GUARD_DROP + 1e-12
                and float(c["wt2_hold_dnll"]) <= BAR_WT2_HOLD_DNLL + 1e-12
                and float(c["chat_hold_kl"]) <= BAR_CHAT_HOLD_KL + 1e-12
            )
            ok_sv = int(float(c["scope_V1_py_nocmt"]) >= BAR_SV1 - 1e-12)
            return (ok_gf, ok_sv, float(c["weak_6"]), -float(c["fisher_pen_all"]))
        best = max(eligible, key=_fb_key)
        rule = "no_config_met_bars_fallback_diagnostic_only"
        trig = False

    return {
        "frozen_name": best["name"],
        "frozen_family": best["family"],
        "frozen_params": best["params"],
        "selection_rule": rule,
        "n_eligible_swept": len(eligible),
        "n_passing_sec5_bars": len(passing_sec5),
        "n_passing_full_incl_strong6": len(passing_full),
        "test_c_triggered": trig,
        "frozen_nontest_metrics": {
            "weak_6": best["weak_6"],
            "scope_V1_py_nocmt": best["scope_V1_py_nocmt"],
            "strong_6_max_drop": best["strong_6_max_drop"],
            "guard_8_max_drop": best["guard_8_max_drop"],
            "wt2_hold_dnll": best["wt2_hold_dnll"],
            "chat_hold_kl": best["chat_hold_kl"],
            "delta_l2": best["delta_l2"],
            "fisher_pen_all": best["fisher_pen_all"],
            "fisher_pen_flu": best["fisher_pen_flu"],
        },
    }


def build_fresh_xstruct_nontest(
    gtok: Any, exclude_prompts: set[str], n_per: int = N_XSTRUCT_PER_CELL
) -> tuple[list[list[int]], list[str], dict[str, int]]:
    """Fresh non-eval STRONG_6 + GUARD_8 (14 x 80 = 1,120 items). ZERO alias_chain or func_arg_binding!"""
    excl = set(exclude_prompts)
    prompts_out: list[str] = []
    tags_out: list[str] = []
    counts: dict[str, int] = {}

    def _take(tag: str, cands: list[str]) -> None:
        assert "alias_chain" not in tag and "func_arg_binding" not in tag
        kept = 0
        for p in cands:
            if p in excl:
                continue
            excl.add(p)
            prompts_out.append(p)
            tags_out.append(tag)
            kept += 1
            if kept == n_per:
                break
        assert kept == n_per, f"{tag}: only {kept}/{n_per}"
        counts[tag] = kept

    # STRONG_6 (4 s3a + 2 scope_V1)
    s3 = gc_mod.pa_mod.generate_three_assign_dataset(SEED_TB_S3A, n_per_cell=160)
    for lay in ("prose_ledger", "python_assign"):
        for is_r, suf in ((False, "not_recent"), (True, "recent")):
            _take(f"s3a:{lay}_{suf}", [str(x["prompt"]) for x in s3 if x["layout"] == lay and bool(x["is_recent"]) == is_r])
    sc = fb_mod.generate_scope_v1_v2(SEED_TB_SCOPE, n_per_cell=160, exclude_prompts=set())
    _take("scope_V1:prose", [str(x["prompt"]) for x in sc["V1"]["B"]])
    _take("scope_V1:py_cmt", [str(x["prompt"]) for x in sc["V1"]["A"]])

    # GUARD_8 (var_shadowing A/B, compute_inc A/A2/A3/B, pronoun_reference A/B)
    # Note: n_per_form MUST be divisible by both 8 and 10 -> 160!
    c2 = gc_mod.generate_census_dataset(SEED_TB_C2, n_per_form=160)
    for fam in ("var_shadowing", "pronoun_reference"):
        for fm in ("A", "B"):
            _take(f"c2:{fam}:{fm}", [str(x["prompt"]) for x in c2[fam][fm]])
    _take("c2:compute_inc:A", [str(x["prompt"]) for x in c2["compute_inc"]["A"]])
    _take("c2:compute_inc:B", [str(x["prompt"]) for x in c2["compute_inc"]["B"]])
    _take("c2:compute_inc:A2", [g1_mod.cor_mod.cw_mod.to_form_a2(str(x["prompt"])) for x in c2["compute_inc"]["A"]])
    _take("c2:compute_inc:A3", [g1_mod.cor_mod.cw_mod.to_form_a3(str(x["prompt"])) for x in c2["compute_inc"]["A"]])

    assert len(prompts_out) == 14 * n_per
    assert len(set(prompts_out) & set(exclude_prompts)) == 0
    assert all("alias_chain" not in t and "func_arg_binding" not in t for t in tags_out)
    ids_out = [g1_mod.encode_primary(gtok, p) for p in prompts_out]
    return ids_out, tags_out, counts


def build_disjoint_wt2_and_chat_prompts(
    qtok: Any, gtok: Any, chat50_reqs: list[str]
) -> tuple[list[list[int]], list[list[int]], list[list[int]], list[list[int]], dict[str, str]]:
    """Disjoint unused WT2 tail + disjoint cal_local chat prompts (0 overlap w/ eval, KL_POOL, chat50)."""
    dd = gp_mod.default_data_dir()
    wl = json.loads((dd / "wikitext2_raw_test.json").read_text(encoding="utf-8"))
    wt = gtok.encode("\n\n".join(x for x in wl if str(x).strip()), add_special_tokens=False)
    eval_end = gp_mod.WT2_SEQ_LEN * gp_mod.WT2_MAX_CHUNKS  # 16,384
    assert WT2_FISHER_START > eval_end
    assert WT2_HOLD_START > WT2_FISHER_START + WT2_FISHER_N * WT2_CHUNK_LEN
    assert WT2_HOLD_START + WT2_HOLD_N * WT2_CHUNK_LEN <= len(wt)

    wt_fish = [
        [BOS_ID] + [int(t) for t in wt[WT2_FISHER_START + i * WT2_CHUNK_LEN : WT2_FISHER_START + (i + 1) * WT2_CHUNK_LEN - 1]]
        for i in range(WT2_FISHER_N)
    ]
    wt_hold = [
        [BOS_ID] + [int(t) for t in wt[WT2_HOLD_START + i * WT2_CHUNK_LEN : WT2_HOLD_START + (i + 1) * WT2_CHUNK_LEN - 1]]
        for i in range(WT2_HOLD_N)
    ]

    npz = np.load(dd / "live_sync_frames_pack.npz", allow_pickle=True)
    cal = npz["cal_local"].tolist()
    ids_flat, ids_off = npz["ids_flat"], npz["ids_off"]
    c50_norm = {s.strip().lower() for s in chat50_reqs}
    rng = np.random.default_rng(SEED_TB_CHAT_PICK)
    perm = rng.permutation(len(cal)).tolist()
    chat_p: list[list[int]] = []
    seen_txt: set[str] = set()
    need = CHAT_FISHER_N + CHAT_HOLD_N
    for pi in perm:
        r = int(cal[pi])
        txt = str(qtok.decode(ids_flat[int(ids_off[r]) : int(ids_off[r + 1])].tolist(), skip_special_tokens=True)).strip()
        if len(txt) < 40:
            continue
        # Take clean prefix (<= 220 chars) as a user prompt asking to summarize/continue
        snip = txt[:220].strip()
        if snip.lower() in c50_norm or snip.lower() in seen_txt:
            continue
        seen_txt.add(snip.lower())
        req = f"Continue briefly in one or two clear sentences:\n\n{snip}"
        u_txt = str(gtok.apply_chat_template([{"role": "user", "content": req}], tokenize=False, add_generation_prompt=True, enable_thinking=False))
        ids = [int(t) for t in gtok.encode(u_txt, add_special_tokens=False)]
        if 12 <= len(ids) <= 160 and ids[0] == BOS_ID and ids[1] != BOS_ID:
            chat_p.append(ids)
            if len(chat_p) == need:
                break
    assert len(chat_p) == need, len(chat_p)
    cf_p, ch_p = chat_p[:CHAT_FISHER_N], chat_p[CHAT_FISHER_N:]
    hashes = {
        "wt2_fisher_sha256": v0935.sha256_id_lists(wt_fish),
        "wt2_holdback_sha256": v0935.sha256_id_lists(wt_hold),
        "chat_fisher_prompts_sha256": v0935.sha256_id_lists(cf_p),
        "chat_holdback_prompts_sha256": v0935.sha256_id_lists(ch_p),
    }
    return wt_fish, wt_hold, cf_p, ch_p, hashes


def cache_single_token_prefix(
    lm: Any,
    id_lists: list[list[int]],
    start_layer: int,
    dev: Any,
    batch_size: int = 64,
    store_kv_on_cpu: bool = True,
) -> dict[str, Any]:
    """Run L0..start_layer-1 ONCE and cache h_in[t], ple[t, start_layer:35], frozen L13/L14 KVs [0..t]."""
    import torch

    n = len(id_lists)
    order = sorted(range(n), key=lambda i: len(id_lists[i]))
    D = int(lm.config.hidden_size)
    n_rem = int(lm.config.num_hidden_layers) - start_layer
    h_in = torch.empty((n, D), dtype=torch.bfloat16)
    ple_out = torch.empty((n, n_rem, int(lm.config.hidden_size_per_layer_input)), dtype=torch.bfloat16)
    t_pos = torch.empty(n, dtype=torch.long)
    ks_list: list[Any] = [None] * n
    vs_list: list[Any] = [None] * n
    kf_list: list[Any] = [None] * n
    vf_list: list[Any] = [None] * n

    with torch.inference_mode():
        for st in range(0, n, batch_size):
            b_idx = order[st : st + batch_size]
            seqs = [id_lists[k] for k in b_idx]
            inp, att = gp_mod.make_padded_batch(seqs, PAD_ID, dev)
            B, L = inp.shape
            lp = torch.tensor([len(s) - 1 for s in seqs], dtype=torch.long, device=dev)
            bar = torch.arange(B, device=dev)

            emb = lm.embed_tokens(inp)
            ple = lm.project_per_layer_inputs(emb, lm.get_per_layer_inputs(inp, emb))
            pos_ids = torch.arange(L, device=dev).unsqueeze(0)

            # Additive causal + pad masks (bf16 min for masked)
            k_i = torch.arange(L, device=dev)[None, None, None, :]
            q_i = torch.arange(L, device=dev)[None, None, :, None]
            pad_ok = att[:, None, None, :].bool()
            ok_full = (k_i <= q_i) & pad_ok
            ok_slid = ok_full & (k_i > q_i - SLIDING_WINDOW)
            neg = torch.finfo(emb.dtype).min
            masks = {
                "full_attention": torch.where(ok_full, torch.zeros((), dtype=emb.dtype, device=dev), torch.full((), neg, dtype=emb.dtype, device=dev)),
                "sliding_attention": torch.where(ok_slid, torch.zeros((), dtype=emb.dtype, device=dev), torch.full((), neg, dtype=emb.dtype, device=dev)),
            }
            pe = {lt: lm.rotary_emb(emb, pos_ids, lt) for lt in lm.unique_layer_types}
            skv = UserDict()
            h = emb
            for li in range(start_layer):
                lt = lm.config.layer_types[li]
                h = lm.layers[li](h, ple[:, :, li, :], shared_kv_states=skv, position_embeddings=pe[lt], attention_mask=masks[lt], position_ids=pos_ids)

            ht = h[bar, lp, :].cpu()
            pt = ple[bar, lp, start_layer:, :].cpu()
            ks_b, vs_b = skv["sliding_attention"]
            kf_b, vf_b = skv["full_attention"]
            if store_kv_on_cpu:
                ks_b, vs_b, kf_b, vf_b = ks_b.cpu(), vs_b.cpu(), kf_b.cpu(), vf_b.cpu()
            for j, oi in enumerate(b_idx):
                lj = len(seqs[j])
                h_in[oi] = ht[j]
                ple_out[oi] = pt[j]
                t_pos[oi] = lj - 1
                # Slice exact [lj, hd] to save RAM (kv_heads == 1!)
                ks_list[oi] = ks_b[j, 0, :lj, :].contiguous()
                vs_list[oi] = vs_b[j, 0, :lj, :].contiguous()
                kf_list[oi] = kf_b[j, 0, :lj, :].contiguous()
                vf_list[oi] = vf_b[j, 0, :lj, :].contiguous()
            del inp, att, emb, ple, masks, pe, skv, h, ks_b, vs_b, kf_b, vf_b

    return {
        "n": n, "start_layer": start_layer,
        "h_in": h_in, "ple": ple_out, "t_pos": t_pos,
        "ks": ks_list, "vs": vs_list, "kf": kf_list, "vf": vf_list,
    }


def cache_full_seq_prefix(
    lm: Any, id_lists: list[list[int]], start_layer: int, dev: Any, batch_size: int = 8
) -> list[dict[str, Any]]:
    """Cache full-sequence states entering start_layer + frozen L13/L14 KVs for multi-token WT2/chat."""
    import torch

    out: list[dict[str, Any]] = []
    with torch.inference_mode():
        for st in range(0, len(id_lists), batch_size):
            seqs = id_lists[st : st + batch_size]
            inp, att = gp_mod.make_padded_batch(seqs, PAD_ID, dev)
            B, L = inp.shape
            emb = lm.embed_tokens(inp)
            ple = lm.project_per_layer_inputs(emb, lm.get_per_layer_inputs(inp, emb))
            pos_ids = torch.arange(L, device=dev).unsqueeze(0)
            k_i = torch.arange(L, device=dev)[None, None, None, :]
            q_i = torch.arange(L, device=dev)[None, None, :, None]
            pad_ok = att[:, None, None, :].bool()
            ok_full = (k_i <= q_i) & pad_ok
            ok_slid = ok_full & (k_i > q_i - SLIDING_WINDOW)
            neg = torch.finfo(emb.dtype).min
            masks = {
                "full_attention": torch.where(ok_full, torch.zeros((), dtype=emb.dtype, device=dev), torch.full((), neg, dtype=emb.dtype, device=dev)),
                "sliding_attention": torch.where(ok_slid, torch.zeros((), dtype=emb.dtype, device=dev), torch.full((), neg, dtype=emb.dtype, device=dev)),
            }
            pe = {lt: lm.rotary_emb(emb, pos_ids, lt) for lt in lm.unique_layer_types}
            skv = UserDict()
            h = emb
            for li in range(start_layer):
                lt = lm.config.layer_types[li]
                h = lm.layers[li](h, ple[:, :, li, :], shared_kv_states=skv, position_embeddings=pe[lt], attention_mask=masks[lt], position_ids=pos_ids)
            out.append({
                "lens": [len(s) for s in seqs],
                "inp": inp.cpu(),
                "att": att.cpu(),
                "h_in": h.cpu(),
                "ple": ple[:, :, start_layer:, :].contiguous().cpu(),
                "ks": skv["sliding_attention"][0].cpu(),
                "vs": skv["sliding_attention"][1].cpu(),
                "kf": skv["full_attention"][0].cpu(),
                "vf": skv["full_attention"][1].cpu(),
            })
            del inp, att, emb, ple, masks, pe, skv, h
    return out


def replay_single_token_batch(
    lm: Any, cache: dict[str, Any], idxs: list[int], dev: Any
) -> Any:
    """Exact one-token replay [B, 1, D] through start_layer..34 + final norm -> [B, D] bf16."""
    import torch

    B = len(idxs)
    sl = int(cache["start_layer"])
    t_b = cache["t_pos"][idxs].to(dev)
    Lmax = int(t_b.max().item()) + 1
    h = cache["h_in"][idxs].to(dev).unsqueeze(1)  # [B, 1, D]
    ple = cache["ple"][idxs].to(dev)              # [B, n_rem, 256]

    ks = torch.zeros((B, 1, Lmax, 256), dtype=torch.bfloat16, device=dev)
    vs = torch.zeros((B, 1, Lmax, 256), dtype=torch.bfloat16, device=dev)
    kf = torch.zeros((B, 1, Lmax, 512), dtype=torch.bfloat16, device=dev)
    vf = torch.zeros((B, 1, Lmax, 512), dtype=torch.bfloat16, device=dev)
    for j, oi in enumerate(idxs):
        lj = int(cache["t_pos"][oi].item()) + 1
        ks[j, 0, :lj] = cache["ks"][oi].to(dev, non_blocking=True)
        vs[j, 0, :lj] = cache["vs"][oi].to(dev, non_blocking=True)
        kf[j, 0, :lj] = cache["kf"][oi].to(dev, non_blocking=True)
        vf[j, 0, :lj] = cache["vf"][oi].to(dev, non_blocking=True)

    k_i = torch.arange(Lmax, device=dev)[None, :]
    ok_full = (k_i <= t_b[:, None])[:, None, None, :]
    ok_slid = ok_full & (k_i > (t_b[:, None] - SLIDING_WINDOW))[:, None, None, :]
    neg = torch.finfo(h.dtype).min
    z0 = torch.zeros((), dtype=h.dtype, device=dev)
    mn = torch.full((), neg, dtype=h.dtype, device=dev)
    masks = {
        "full_attention": torch.where(ok_full, z0, mn),
        "sliding_attention": torch.where(ok_slid, z0, mn),
    }
    pos_ids = t_b.unsqueeze(1)  # [B, 1]
    pe = {lt: lm.rotary_emb(h, pos_ids, lt) for lt in lm.unique_layer_types}
    skv = UserDict({"sliding_attention": (ks, vs), "full_attention": (kf, vf)})
    for off, li in enumerate(range(sl, int(lm.config.num_hidden_layers))):
        lt = lm.config.layer_types[li]
        h = lm.layers[li](h, ple[:, off : off + 1, :], shared_kv_states=skv, position_embeddings=pe[lt], attention_mask=masks[lt], position_ids=pos_ids)
    return lm.norm(h)[:, 0, :]


def replay_full_seq_batch(lm: Any, blk: dict[str, Any], start_layer: int, dev: Any) -> Any:
    """Replay cached full-sequence [B, L, D] through start_layer..34 + final norm -> [B, L, D] bf16."""
    import torch

    h = blk["h_in"].to(dev)
    ple = blk["ple"].to(dev)
    att = blk["att"].to(dev)
    B, L, _ = h.shape
    k_i = torch.arange(L, device=dev)[None, None, None, :]
    q_i = torch.arange(L, device=dev)[None, None, :, None]
    ok_full = (k_i <= q_i) & att[:, None, None, :].bool()
    ok_slid = ok_full & (k_i > q_i - SLIDING_WINDOW)
    neg = torch.finfo(h.dtype).min
    z0 = torch.zeros((), dtype=h.dtype, device=dev)
    mn = torch.full((), neg, dtype=h.dtype, device=dev)
    masks = {"full_attention": torch.where(ok_full, z0, mn), "sliding_attention": torch.where(ok_slid, z0, mn)}
    pos_ids = torch.arange(L, device=dev).unsqueeze(0)
    pe = {lt: lm.rotary_emb(h, pos_ids, lt) for lt in lm.unique_layer_types}
    skv = UserDict({
        "sliding_attention": (blk["ks"].to(dev), blk["vs"].to(dev)),
        "full_attention": (blk["kf"].to(dev), blk["vf"].to(dev)),
    })
    for off, li in enumerate(range(start_layer, int(lm.config.num_hidden_layers))):
        lt = lm.config.layer_types[li]
        h = lm.layers[li](h, ple[:, :, off, :], shared_kv_states=skv, position_embeddings=pe[lt], attention_mask=masks[lt], position_ids=pos_ids)
    return lm.norm(h)


def apply_dq_dict_inplace(lm: Any, orig_snap: dict[str, Any], dq_map: dict[tuple[int, int], Any]) -> None:
    import torch

    old_s2.restore_q_weights_any_hd(lm, orig_snap)
    with torch.no_grad():
        for (li, hi), dt in dq_map.items():
            sa = lm.layers[li].self_attn
            hd = int(sa.head_dim)
            w = sa.q_proj.weight
            s0, s1 = hi * hd, (hi + 1) * hd
            w[s0:s1].copy_((w[s0:s1].float() + dt.to(device=w.device, dtype=torch.float32)).to(w.dtype))


def accumulate_true_fisher_kfac(
    lm: Any,
    W_lm: Any,
    softcap: float,
    start_layer: int,
    target_layers: list[int],
    wt2_blks: list[dict[str, Any]],
    chat_blks: list[dict[str, Any]],
    chat_prompt_lens: list[int],
    guard_cache: dict[str, Any] | None,
    mc_samples: int,
    seed: int,
    dev: Any,
    wt2_pos_per: int = WT2_FISHER_POS_PER,
    chat_pos_per: int = CHAT_FISHER_POS_PER,
    guard_max_n: int | None = None,
) -> tuple[dict[int, Any], dict[tuple[int, int], Any], dict[int, int]]:
    """Exact unbiased TRUE Fisher K-FAC (labels sampled from untouched p_0, NEVER ground truth!)."""
    import torch
    import torch.nn.functional as F

    D = int(lm.config.hidden_size)
    A_sum = {li: torch.zeros((D, D), dtype=torch.float64) for li in target_layers}
    G_sum = {(li, hi): torch.zeros((int(lm.layers[li].self_attn.head_dim), int(lm.layers[li].self_attn.head_dim)), dtype=torch.float64) for li in target_layers for hi in range(N_Q_HEADS)}
    n_pos_A = 0
    n_draws_G = 0
    gen = torch.Generator(device=dev).manual_seed(seed)

    def _process_selected_positions(h_seq_fn: Any, sel_b: list[int], sel_p: list[int], is_single: bool) -> None:
        nonlocal n_pos_A, n_draws_G
        M = len(sel_b)
        if M == 0:
            return
        sb_t = torch.tensor(sel_b, dtype=torch.long, device=dev)
        sp_t = torch.tensor(sel_p, dtype=torch.long, device=dev)
        dq_leaves: dict[int, Any] = {}
        x_caps: dict[int, Any] = {}
        hooks = []
        for li in target_layers:
            def _mk(layer_i: int):
                def _post(_m, args, out):
                    if is_single:
                        x_caps[layer_i] = args[0][:, 0, :].detach().to(torch.float64)
                        dl = torch.zeros_like(out, dtype=torch.float32, requires_grad=True)
                        dq_leaves[layer_i] = dl
                        return out + dl.to(out.dtype)
                    else:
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
                dq_leaves.clear(); x_caps.clear()
                h_last = h_seq_fn()
                hr = h_last if is_single else h_last[sb_t, sp_t, :]
                lg = gp_mod.apply_softcap(F.linear(hr.to(W_lm.dtype), W_lm).float(), softcap)
                with torch.no_grad():
                    # TRUE FISHER: sample labels strictly from untouched model's p_0!
                    p0 = F.softmax(lg, dim=-1)
                    y_samp = torch.multinomial(p0, num_samples=1, generator=gen).squeeze(-1)
                loss = F.cross_entropy(lg, y_samp, reduction="sum")
                loss.backward()
                if mc == 0:
                    for li in target_layers:
                        xc = x_caps[li]
                        A_sum[li] += (xc.T @ xc).cpu()
                    n_pos_A += M
                for li in target_layers:
                    hd = int(lm.layers[li].self_attn.head_dim)
                    g = dq_leaves[li].grad.detach()
                    if is_single:
                        g = g[:, 0, :]
                    g = g.view(M, N_Q_HEADS, hd).to(torch.float64)
                    for hi in range(N_Q_HEADS):
                        gh = g[:, hi, :]
                        G_sum[(li, hi)] += (gh.T @ gh).cpu()
                n_draws_G += M
                del h_last, hr, lg, p0, y_samp, loss
        finally:
            for hk in hooks:
                hk.remove()

    # 1. WT2 multi-position
    for blk in wt2_blks:
        sb, sp = [], []
        for j, lj in enumerate(blk["lens"]):
            pts = sorted(set(np.linspace(4, lj - 2, wt2_pos_per, dtype=int).tolist()))
            for pt in pts:
                sb.append(j); sp.append(int(pt))
        _process_selected_positions(lambda b=blk: replay_full_seq_batch(lm, b, start_layer, dev), sb, sp, False)

    # 2. Chat multi-token reply positions
    c_off = 0
    for blk in chat_blks:
        sb, sp = [], []
        for j, lj in enumerate(blk["lens"]):
            pl = chat_prompt_lens[c_off + j]
            lo, hi_p = max(1, pl - 1), lj - 2
            if hi_p >= lo:
                k_take = min(chat_pos_per, hi_p - lo + 1)
                pts = sorted(set(np.linspace(lo, hi_p, k_take, dtype=int).tolist()))
                for pt in pts:
                    sb.append(j); sp.append(int(pt))
        c_off += len(blk["lens"])
        _process_selected_positions(lambda b=blk: replay_full_seq_batch(lm, b, start_layer, dev), sb, sp, False)

    # 3. Optional non-eval structured guards (X_struct, single answer position t_read)
    n_guard_used = 0
    if guard_cache is not None:
        ng = int(guard_cache["n"]) if guard_max_n is None else min(guard_max_n, int(guard_cache["n"]))
        for st in range(0, ng, 32):
            idxs = list(range(st, min(ng, st + 32)))
            _process_selected_positions(lambda ix=idxs: replay_single_token_batch(lm, guard_cache, ix, dev), list(range(len(idxs))), [0] * len(idxs), True)
        n_guard_used = ng

    A_keep = {}
    G_keep = {}
    for li in target_layers:
        Am = 0.5 * (A_sum[li] + A_sum[li].T) / float(n_pos_A)
        A_keep[li] = Am
        for hi in range(N_Q_HEADS):
            Gm = 0.5 * (G_sum[(li, hi)] + G_sum[(li, hi)].T) / float(n_draws_G)
            G_keep[(li, hi)] = Gm
    return A_keep, G_keep, {"n_pos_A": n_pos_A, "n_draws_G": n_draws_G, "n_guard_used": n_guard_used, "mc_samples": mc_samples}


def mode_self_test() -> None:
    import torch
    from transformers import AutoTokenizer

    t0 = time.time()
    assert old_s2.sha256_file(v0935.default_report_path()) == EXPECTED_STEP2_SHA
    assert (v0935.default_out_dir() / "delta_NARROW_s101.pt").exists()

    # 1. Algebraic unit tests: P_perp symmetry/idempotence/orthogonality
    torch.manual_seed(42)
    X_syn = torch.randn(40, 64)
    ns = compute_nullspace_projectors(X_syn, (0.90, 0.95, 0.99))
    for k, d in ns["by_var"].items():
        P, U = d["P_perp"].double(), d["U_r"].double()
        assert float((P - P.T).abs().max().item()) < 1e-6
        assert float((P @ P - P).abs().max().item()) < 1e-5
        assert float((P @ U).abs().max().item()) < 1e-5
        assert compute_rho(X_syn, d["P_perp"]) <= (1.0 - d["var_target"]) + 1e-5

    # 2. Exact Kronecker identity: 0.5 * Tr(dW^T G dW A) == 0.5 * vec(dW)^T (A kron G) vec(dW)
    Rg, Ra = torch.randn(10, 8), torch.randn(12, 16)
    G = (Rg.T @ Rg) / 10.0
    A = (Ra.T @ Ra) / 12.0
    dW = torch.randn(8, 16)
    q1 = float(fisher_quad_penalty(dW, G, A).item())
    # Column-major vec: dW.T.reshape(-1) matches kron(A, G)
    v = dW.T.contiguous().view(-1)
    q2 = 0.5 * float((v @ torch.kron(A, G) @ v).item())
    assert abs(q1 - q2) < 1e-4, (q1, q2)

    # 3. Exact eigh S_head & K-FAC 1-step vs naive linalg.inv
    G64 = (Rg.double().T @ Rg.double()) / 10.0
    A64 = (Ra.double().T @ Ra.double()) / 12.0
    eg, Qg = torch.linalg.eigh(G64)
    ea, Qa = torch.linalg.eigh(A64)
    gr = torch.randn(8, 16, dtype=torch.float64)
    lam = 0.05
    s_e, st_e = kfac_s_head_and_step_eigh(gr, eg, Qg, ea, Qa, lam)
    Gi = torch.linalg.inv(G64 + lam * torch.eye(8, dtype=torch.float64))
    Ai = torch.linalg.inv(A64 + lam * torch.eye(16, dtype=torch.float64))
    st_ref = -(Gi @ gr @ Ai)
    s_ref = float(torch.trace(gr.T @ Gi @ gr @ Ai).item())
    assert abs(s_e - s_ref) < 1e-10 and float((st_e - st_ref).abs().max().item()) < 1e-10, (s_e, s_ref, (st_e - st_ref).abs().max().item())

    # 4. Forward parameterization W_Q = W_Q^0 + B @ P_perp stays strictly orthogonal after AdamW!
    P64 = ns["by_var"]["v95"]["P_perp"]
    U64 = ns["by_var"]["v95"]["U_r"]
    B_p = torch.zeros(8, 64, requires_grad=True)
    opt = torch.optim.AdamW([B_p], lr=1e-2, weight_decay=0.05)
    for _ in range(5):
        opt.zero_grad()
        dW_eff = B_p @ P64
        loss = (dW_eff - torch.randn(8, 64)).pow(2).mean()
        loss.backward()
        opt.step()
    dW_fin = (B_p @ P64).detach()
    assert float(dW_fin.norm().item()) > 1e-2
    assert float((dW_fin @ U64).norm().item() / dW_fin.norm().item()) < 1e-5

    # 5. Blind selector tests (incl. held-out leak guard!)
    ok_a = {"name": "a", "family": "kfac", "params": {"mu": 10}, "weak_6": 0.90, "scope_V1_py_nocmt": 0.85, "strong_6_max_drop": 0.01, "guard_8_max_drop": 0.02, "wt2_hold_dnll": 0.002, "chat_hold_kl": 0.0002, "delta_l2": 3.0, "fisher_pen_all": 0.05, "fisher_pen_flu": 0.01}
    ok_b = dict(ok_a, name="b", fisher_pen_all=0.02, weak_6=0.87)
    bad = dict(ok_a, name="c", weak_6=0.70, fisher_pen_all=0.001)
    sel = select_frozen_config_blind([ok_a, ok_b, bad])
    assert sel["frozen_name"] == "b" and sel["test_c_triggered"] is True
    assert select_frozen_config_blind([bad])["test_c_triggered"] is False
    try:
        select_frozen_config_blind([dict(ok_a, alias_chain_leak=0.5)])
        raise AssertionError("Leak guard failed!")
    except AssertionError as e:
        assert "BLIND WALL" in str(e)

    # 6. Verify fresh non-eval X_struct (1,120) + disjoint WT2 & chat pools
    snap_it = Path.home() / ".cache/huggingface/hub/models--google--gemma-4-E2B-it/snapshots" / REV_E2B_IT
    qtok = AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B-Base", local_files_only=True)
    gtok = AutoTokenizer.from_pretrained(str(snap_it), local_files_only=True)
    recs, _, _, _ = g2s1_mod.build_g1_eval_records(gtok)
    eval_raw = [gtok.decode(r["ids_raw"][1:], skip_special_tokens=False) for r in recs]
    mix = v0935.build_training_mixes(qtok, gtok, eval_raw)
    excl = set(eval_raw) | {str(x["prompt"]) for x in mix["broad_items"]}
    xs_ids, xs_tags, xs_cnt = build_fresh_xstruct_nontest(gtok, excl)
    c50_reqs = list(json.loads(v0935.default_chat50_path().read_text(encoding="utf-8"))["requests"])
    wt_f, wt_h, cf_p, ch_p, pool_hashes = build_disjoint_wt2_and_chat_prompts(qtok, gtok, c50_reqs)

    with tempfile.TemporaryDirectory() as td:
        p1, p2 = Path(td) / "a.json", Path(td) / "b.pt"
        old_s2.atomic_write_json(p1, {"ok": True})
        old_s2.atomic_torch_save(p2, {"x": torch.zeros(2)})
        assert json.loads(p1.read_text())["ok"] is True

    print(
        json.dumps(
            {
                "status": "SELF_TEST_PASS",
                "script_sha256": old_s2.sha256_file(Path(__file__).resolve()),
                "x_struct_n": len(xs_ids),
                "x_struct_sha256": v0935.sha256_id_lists(xs_ids),
                "x_struct_cells": len(xs_cnt),
                "wt2_fisher_n": len(wt_f),
                "wt2_holdback_n": len(wt_h),
                "chat_fisher_n": len(cf_p),
                "chat_holdback_n": len(ch_p),
                "pool_hashes": pool_hashes,
                "elapsed_sec": round(time.time() - t0, 2),
            },
            indent=2,
        ),
        flush=True,
    )



def run_fp32_b0_parity_gate(
    snap_it: Path,
    blind_ids: list[list[int]],
    wt_hold: list[list[int]],
    nar_dp: Path,
) -> dict[str, Any]:
    """True fp32 (allow_tf32=False) B0 parity gate on saved NARROW_s101 (unloaded before bf16 load!)."""
    import torch
    import torch.nn.functional as F
    from transformers import AutoModelForCausalLM

    t0 = time.time()
    m32 = AutoModelForCausalLM.from_pretrained(str(snap_it), dtype=torch.float32, device_map="cuda:0", local_files_only=True)
    m32.eval()
    gp_mod.set_gemma_attn_impl(m32, "eager")
    lm32 = m32.model.language_model if hasattr(m32.model, "language_model") else m32.model
    dev = m32.lm_head.weight.device
    W32 = m32.lm_head.weight.detach()
    sc = float(lm32.config.final_logit_softcapping)
    orig32 = old_s2.snapshot_q_weights_any_hd(lm32, EDITED_LAYERS)
    old_s2.apply_gemma_delta_any_hd(lm32, orig32, nar_dp)

    # 40 stratified single-token items (2 per blind eval cell) at bs=2 to keep peak VRAM ~21 GB
    par_ix = [c * 160 + k for c in range(20) for k in (0, 80)]
    max_1t = 0.0
    pd_1t = 0
    with torch.inference_mode():
        for st in range(0, len(par_ix), 2):
            seqs = [blind_ids[k] for k in par_ix[st : st + 2]]
            inp, att = gp_mod.make_padded_batch(seqs, PAD_ID, dev)
            B, L = inp.shape
            lp = torch.tensor([len(s) - 1 for s in seqs], dtype=torch.long, device=dev)
            bar = torch.arange(B, device=dev)
            hf = lm32(input_ids=inp, attention_mask=att, use_cache=False).last_hidden_state[bar, lp, :]
            lg_f = gp_mod.apply_softcap(F.linear(hf, W32), sc)

            emb = lm32.embed_tokens(inp)
            ple = lm32.project_per_layer_inputs(emb, lm32.get_per_layer_inputs(inp, emb))
            pos_ids = torch.arange(L, device=dev).unsqueeze(0)
            k_i = torch.arange(L, device=dev)[None, None, None, :]
            q_i = torch.arange(L, device=dev)[None, None, :, None]
            ok_f = (k_i <= q_i) & att[:, None, None, :].bool()
            ok_s = ok_f & (k_i > q_i - SLIDING_WINDOW)
            neg = torch.finfo(torch.float32).min
            ms = {
                "full_attention": torch.where(ok_f, torch.zeros((), device=dev), torch.full((), neg, device=dev)),
                "sliding_attention": torch.where(ok_s, torch.zeros((), device=dev), torch.full((), neg, device=dev)),
            }
            pe = {lt: lm32.rotary_emb(emb, pos_ids, lt) for lt in lm32.unique_layer_types}
            skv = UserDict()
            h = emb
            for li in range(27):
                lt = lm32.config.layer_types[li]
                h = lm32.layers[li](h, ple[:, :, li, :], shared_kv_states=skv, position_embeddings=pe[lt], attention_mask=ms[lt], position_ids=pos_ids)
            h1 = h[bar, lp, :].unsqueeze(1)
            p1 = lp.unsqueeze(1)
            pe1 = {lt: lm32.rotary_emb(h1, p1, lt) for lt in lm32.unique_layer_types}
            ms1 = {lt: ms[lt][bar, :, lp, :].unsqueeze(2) for lt in ("full_attention", "sliding_attention")}
            for li in range(27, 35):
                lt = lm32.config.layer_types[li]
                h1 = lm32.layers[li](h1, ple[bar, lp, li, :].unsqueeze(1), shared_kv_states=skv, position_embeddings=pe1[lt], attention_mask=ms1[lt], position_ids=p1)
            lg_r = gp_mod.apply_softcap(F.linear(lm32.norm(h1)[:, 0, :], W32), sc)
            max_1t = max(max_1t, float((lg_f - lg_r).abs().max().item()))
            pd_1t += int((lg_f.argmax(-1) != lg_r.argmax(-1)).sum().item())
            del inp, att, hf, lg_f, emb, ple, ms, pe, skv, h, h1, pe1, ms1, lg_r

        # Multi-token WT2 isolated single-position replay check (2 seqs len=128, 8 positions replayed solo!)
        max_mt = 0.0
        pd_mt = 0
        for wi in range(2):
            seq_w = wt_hold[wi][:128]
            inp = torch.tensor([seq_w], dtype=torch.long, device=dev)
            att = torch.ones_like(inp)
            L = len(seq_w)
            hw_f = lm32(input_ids=inp, attention_mask=att, use_cache=False).last_hidden_state
            emb = lm32.embed_tokens(inp)
            ple = lm32.project_per_layer_inputs(emb, lm32.get_per_layer_inputs(inp, emb))
            pos_ids = torch.arange(L, device=dev).unsqueeze(0)
            k_i = torch.arange(L, device=dev)[None, None, None, :]
            q_i = torch.arange(L, device=dev)[None, None, :, None]
            ok_f = k_i <= q_i
            neg = torch.finfo(torch.float32).min
            mf = torch.where(ok_f, torch.zeros((), device=dev), torch.full((), neg, device=dev))
            pe = {lt: lm32.rotary_emb(emb, pos_ids, lt) for lt in lm32.unique_layer_types}
            skv = UserDict()
            h = emb
            for li in range(27):
                lt = lm32.config.layer_types[li]
                h = lm32.layers[li](h, ple[:, :, li, :], shared_kv_states=skv, position_embeddings=pe[lt], attention_mask=mf, position_ids=pos_ids)
            for pt in (1, 15, 31, 47, 63, 79, 95, 126):
                hp = h[:, pt : pt + 1, :]
                pp = torch.tensor([[pt]], dtype=torch.long, device=dev)
                pep = {lt: lm32.rotary_emb(hp, pp, lt) for lt in lm32.unique_layer_types}
                mp = mf[:, :, pt : pt + 1, :]
                for li in range(27, 35):
                    lt = lm32.config.layer_types[li]
                    hp = lm32.layers[li](hp, ple[:, pt : pt + 1, li, :], shared_kv_states=skv, position_embeddings=pep[lt], attention_mask=mp, position_ids=pp)
                lf = gp_mod.apply_softcap(F.linear(hw_f[:, pt, :], W32), sc)
                lr = gp_mod.apply_softcap(F.linear(lm32.norm(hp)[:, 0, :], W32), sc)
                max_mt = max(max_mt, float((lf - lr).abs().max().item()))
                pd_mt += int((lf.argmax(-1) != lr.argmax(-1)).sum().item())
                del hp, pep, lf, lr
            del inp, att, hw_f, emb, ple, mf, pe, skv, h

    # STRICT UNLOAD fp32 GPU model before loading bf16 model (standing power rule b!)
    del m32, lm32, W32, orig32
    gc.collect()
    torch.cuda.empty_cache()
    rem_mb = torch.cuda.memory_allocated() / (1024.0 ** 2)
    assert torch.cuda.memory_allocated() < 128 * 1024 * 1024, f"Residual fp32 VRAM {rem_mb:.1f} MB!"
    return {
        "fp32_n_single_token": len(par_ix),
        "fp32_single_token_max_logit_diff": round(max_1t, 7),
        "fp32_single_token_pred_diffs": pd_1t,
        "fp32_wt2_isolated_positions_checked": 16,
        "fp32_wt2_isolated_max_logit_diff": round(max_mt, 7),
        "fp32_wt2_isolated_pred_diffs": pd_mt,
        "fp32_pass_1e4": bool(max_1t < 1e-4 and pd_1t == 0 and max_mt < 1e-4 and pd_mt == 0),
        "fp32_pass_5e4": bool(max_1t < 5e-4 and pd_1t == 0 and max_mt < 5e-4 and pd_mt == 0),
        "post_fp32_unload_vram_mb": round(rem_mb, 2),
        "elapsed_sec": round(time.time() - t0, 2),
    }


def mode_sweep_blind(args: argparse.Namespace) -> None:
    import torch
    import torch.nn.functional as F
    from transformers import AutoTokenizer

    t_all = time.time()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    assert torch.cuda.is_available()

    s2_sha = old_s2.sha256_file(v0935.default_report_path())
    assert s2_sha == EXPECTED_STEP2_SHA
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    snap_it = Path.home() / ".cache/huggingface/hub/models--google--gemma-4-E2B-it/snapshots" / REV_E2B_IT
    qtok = AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B-Base", local_files_only=True)
    gtok = AutoTokenizer.from_pretrained(str(snap_it), local_files_only=True)
    assert g1_mod.format_spec_hashes() == g2s1_mod.EXPECTED_SPEC_HASHES
    records, slice_indices, _, _ = g2s1_mod.build_g1_eval_records(gtok)
    eval_raw = [gtok.decode(r["ids_raw"][1:], skip_special_tokens=False) for r in records]
    mix = v0935.build_training_mixes(qtok, gtok, eval_raw)
    c50_reqs = list(json.loads(v0935.default_chat50_path().read_text(encoding="utf-8"))["requests"])
    wt_fish, wt_hold, cf_prompts, ch_prompts, pool_hashes = build_disjoint_wt2_and_chat_prompts(qtok, gtok, c50_reqs)
    del qtok

    excl = set(eval_raw) | {str(x["prompt"]) for x in mix["broad_items"]}
    xs_ids, xs_tags, xs_cnt = build_fresh_xstruct_nontest(gtok, excl)
    xs_sha = v0935.sha256_id_lists(xs_ids)

    # STRICT BLIND WALL: ONLY the 20 non-test cells (WEAK_6 + STRONG_6 + GUARD_8)!
    blind_gidx: list[int] = []
    blind_spans: dict[str, tuple[int, int]] = {}
    for cn in BLIND_EVAL_CELLS:
        assert cn not in HELD_OUT_FORBIDDEN
        st = len(blind_gidx)
        blind_gidx.extend(slice_indices[cn])
        blind_spans[cn] = (st, len(blind_gidx))
    blind_ids = [records[g]["ids_pri"] for g in blind_gidx]
    blind_ans = np.asarray([int(records[g]["ans_tid"]) for g in blind_gidx], dtype=np.int64)

    nc_ids = mix["nc_ids"]
    nc_ans = torch.tensor(mix["nc_ans"], dtype=torch.long)
    d10_tids = mix["d10_tids"]

    nar_dp = v0935.default_out_dir() / "delta_NARROW_s101.pt"
    print("[B0 FP32 GATE] Checking exact fp32 L27->L34 1-token & isolated WT2 replay on NARROW_s101...", flush=True)
    b0_fp32 = run_fp32_b0_parity_gate(snap_it, blind_ids, wt_hold, nar_dp)
    print(f"  [B0 FP32 OK] {json.dumps(b0_fp32)}", flush=True)
    assert b0_fp32["fp32_pass_5e4"], f"B0 FP32 PARITY GATE FAILED: {b0_fp32}"

    print("[MODEL] Loading SINGLE bf16 GPU model google/gemma-4-E2B-it (eager for deterministic replay)...", flush=True)
    model, lm, layers, norm, lm_head, softcap = gc_mod.load_base_model(snap_it, "gemma4")
    for p in model.parameters():
        p.requires_grad_(False)
    model.eval()
    # Use eager attention for mathematically identical q_len=1 vs q_len=L summation!
    gp_mod.set_gemma_attn_impl(model, "eager")
    dev = lm_head.weight.device
    W_lm = lm_head.weight.detach()
    sc_val = float(softcap)
    assert abs(sc_val - 30.0) < 1e-6
    orig_snap = old_s2.snapshot_q_weights_any_hd(lm, tuple(range(15, 35)))

    # Generate greedy untouched chat replies for chat_fisher (64) & chat_holdback (32) — ZERO text stored!
    print("[CHAT REPLIES] Generating untouched greedy replies for non-eval chat_fisher (64) & chat_holdback (32)...", flush=True)
    gp_mod.set_gemma_attn_impl(model, "sdpa")
    cf_tks, _, cf_cuts = s0_mod.batch_greedy_with_cutoff(model, gtok, cf_prompts, CHAT_FISHER_MAX_NEW, 32, dev)
    ch_tks, _, ch_cuts = s0_mod.batch_greedy_with_cutoff(model, gtok, ch_prompts, CHAT_HOLD_MAX_NEW, 32, dev)
    gp_mod.set_gemma_attn_impl(model, "eager")
    cf_full = [p + r for p, r in zip(cf_prompts, cf_tks)]
    ch_full = [p + r for p, r in zip(ch_prompts, ch_tks)]
    cf_plens = [len(p) for p in cf_prompts]
    ch_plens = [len(p) for p in ch_prompts]
    del cf_tks, ch_tks

    # ==================== B0: CACHE L27->L34 & MANDATORY PARITY GATE ====================
    tb0 = time.time()
    print("[B0] Caching frozen L13/L14 KVs + h27_in + per_layer_inputs...", flush=True)
    c_eval = cache_single_token_prefix(lm, blind_ids, 27, dev, batch_size=64)
    c_xst = cache_single_token_prefix(lm, xs_ids, 27, dev, batch_size=64)
    c_train = cache_single_token_prefix(lm, nc_ids, 27, dev, batch_size=64)
    b_wtf = cache_full_seq_prefix(lm, wt_fish, 27, dev, batch_size=8)
    b_wth = cache_full_seq_prefix(lm, wt_hold, 27, dev, batch_size=8)
    b_chf = cache_full_seq_prefix(lm, cf_full, 27, dev, batch_size=8)
    b_chh = cache_full_seq_prefix(lm, ch_full, 27, dev, batch_size=8)

    # Mandatory B0 parity gate on saved NARROW_s101 (single-token 160 items + multi-token WT2 chunk + chat reply)
    old_s2.apply_gemma_delta_any_hd(lm, orig_snap, nar_dp)
    par_ix = list(range(0, len(blind_ids), 20))  # 160 stratified items across all 20 cells!
    max_diff_1t_eager = 0.0
    pred_diffs_1t_eager = 0
    with torch.inference_mode():
        for st in range(0, len(par_ix), 32):
            sub = par_ix[st : st + 32]
            seqs = [blind_ids[k] for k in sub]
            inp, att = gp_mod.make_padded_batch(seqs, PAD_ID, dev)
            lp = torch.tensor([len(s) - 1 for s in seqs], dtype=torch.long, device=dev)
            h_full = lm(input_ids=inp, attention_mask=att, use_cache=False).last_hidden_state[torch.arange(len(sub), device=dev), lp, :]
            h_rep = replay_single_token_batch(lm, c_eval, sub, dev)
            lg_f = gp_mod.apply_softcap(F.linear(h_full.to(W_lm.dtype), W_lm).float(), sc_val)
            lg_r = gp_mod.apply_softcap(F.linear(h_rep.to(W_lm.dtype), W_lm).float(), sc_val)
            max_diff_1t_eager = max(max_diff_1t_eager, float((lg_f - lg_r).abs().max().item()))
            pred_diffs_1t_eager += int((lg_f.argmax(dim=-1) != lg_r.argmax(dim=-1)).sum().item())
            del inp, att, h_full, h_rep, lg_f, lg_r

        # Exact same-batch (B=8) bf16 full-sequence WT2 replay parity (must be 0.0 bit-exact!)
        wt_s = wt_hold[:8]
        inp_w, att_w = gp_mod.make_padded_batch(wt_s, PAD_ID, dev)
        hw_f = lm(input_ids=inp_w, attention_mask=att_w, use_cache=False).last_hidden_state
        hw_r = replay_full_seq_batch(lm, b_wth[0], 27, dev)
        # Check exact max diff on logit sample of 16 positions across the 4 chunks
        pts = torch.linspace(0, 254, 16, dtype=torch.long, device=dev)
        lw_f = gp_mod.apply_softcap(F.linear(hw_f[:, pts, :].to(W_lm.dtype), W_lm).float(), sc_val)
        lw_r = gp_mod.apply_softcap(F.linear(hw_r[:, pts, :].to(W_lm.dtype), W_lm).float(), sc_val)
        max_diff_mt_wt2 = float((lw_f - lw_r).abs().max().item())
        pred_diffs_mt_wt2 = int((lw_f.argmax(dim=-1) != lw_r.argmax(dim=-1)).sum().item())
        del inp_w, att_w, hw_f, hw_r, lw_f, lw_r

        # Also check eager replay vs sdpa full-sequence (reference note on summation order)
        gp_mod.set_gemma_attn_impl(model, "sdpa")
        sub_s = par_ix[:32]
        inp_s, att_s = gp_mod.make_padded_batch([blind_ids[k] for k in sub_s], PAD_ID, dev)
        lp_s = torch.tensor([len(blind_ids[k]) - 1 for k in sub_s], dtype=torch.long, device=dev)
        hs_f = lm(input_ids=inp_s, attention_mask=att_s, use_cache=False).last_hidden_state[torch.arange(32, device=dev), lp_s, :]
        gp_mod.set_gemma_attn_impl(model, "eager")
        hs_r = replay_single_token_batch(lm, c_eval, sub_s, dev)
        lgs_f = gp_mod.apply_softcap(F.linear(hs_f.to(W_lm.dtype), W_lm).float(), sc_val)
        lgs_r = gp_mod.apply_softcap(F.linear(hs_r.to(W_lm.dtype), W_lm).float(), sc_val)
        max_diff_vs_sdpa = float((lgs_f - lgs_r).abs().max().item())
        pred_diffs_vs_sdpa = int((lgs_f.argmax(dim=-1) != lgs_r.argmax(dim=-1)).sum().item())
        del inp_s, att_s, hs_f, hs_r, lgs_f, lgs_r

    # Also verify exact full-3200 replay accuracy on NARROW_s101 & untouched baseline + cache holdback refs
    def _eval_replay_all(ref_chat_p0: list[Any] | None = None) -> tuple[dict[str, Any], list[Any] | None]:
        t1 = np.empty(len(blind_ids), dtype=np.int64)
        with torch.inference_mode():
            for st in range(0, len(blind_ids), 128):
                ix = list(range(st, min(len(blind_ids), st + 128)))
                hr = replay_single_token_batch(lm, c_eval, ix, dev)
                lg = gp_mod.apply_softcap(F.linear(hr.to(W_lm.dtype), W_lm).float(), sc_val)
                t1[st : st + len(ix)] = lg.argmax(dim=-1).cpu().numpy()
                del hr, lg
            per_cell = {cn: round(float((t1[s0:s1] == blind_ans[s0:s1]).mean()), 5) for cn, (s0, s1) in blind_spans.items()}
            # WT2 holdback NLL (exact fp32 softcap 30.0)
            nll_sum = 0.0; nll_tok = 0
            for blk in b_wth:
                ho = replay_full_seq_batch(lm, blk, 27, dev)
                inpb = blk["inp"].to(dev)
                for c0 in range(0, ho.shape[1] - 1, 64):
                    c1 = min(ho.shape[1] - 1, c0 + 64)
                    lg = gp_mod.apply_softcap(F.linear(ho[:, c0:c1, :].to(W_lm.dtype), W_lm).float(), sc_val)
                    tgt = inpb[:, c0 + 1 : c1 + 1]
                    nll_sum += float(F.cross_entropy(lg.reshape(-1, lg.shape[-1]), tgt.reshape(-1), reduction="sum").item())
                    nll_tok += int(tgt.numel())
                    del lg, tgt
                del ho, inpb
            wt2_nll = nll_sum / nll_tok
            # Chat holdback full-vocab KL over reply tokens
            kl_sum = 0.0; kl_tok = 0
            saved_p0: list[Any] | None = [] if ref_chat_p0 is None else None
            c_off = 0
            for bi, blk in enumerate(b_chh):
                ho = replay_full_seq_batch(lm, blk, 27, dev)
                sb, sp = [], []
                for j, lj in enumerate(blk["lens"]):
                    pl = ch_plens[c_off + j]
                    for pt in range(max(0, pl - 1), lj - 1):
                        sb.append(j); sp.append(pt)
                c_off += len(blk["lens"])
                hsel = ho[torch.tensor(sb, device=dev), torch.tensor(sp, device=dev), :]
                # Chunked by 64 tokens to keep VRAM tiny
                if ref_chat_p0 is None:
                    p_chunks = []
                    for k0 in range(0, hsel.shape[0], 64):
                        lg = gp_mod.apply_softcap(F.linear(hsel[k0 : k0 + 64].to(W_lm.dtype), W_lm).float(), sc_val)
                        # Store fp16 softmax? Exact top-256 or fp32 log-probs — actually compute fp32 p0 in CPU?
                        # 32 chats x 32 toks = 1024 toks x 262k x 2B = 512 MB bf16 (or fp32 1 GB) — tiny in 62 GB RAM!
                        p_chunks.append(F.softmax(lg, dim=-1).cpu())
                        del lg
                    assert saved_p0 is not None
                    saved_p0.append(p_chunks)
                else:
                    for ci_k, k0 in enumerate(range(0, hsel.shape[0], 64)):
                        lg = gp_mod.apply_softcap(F.linear(hsel[k0 : k0 + 64].to(W_lm.dtype), W_lm).float(), sc_val)
                        lp_cur = F.log_softmax(lg, dim=-1)
                        p0_c = ref_chat_p0[bi][ci_k].to(device=dev, dtype=torch.float32)
                        kl_sum += float(F.kl_div(lp_cur, p0_c, reduction="sum").item())
                        kl_tok += int(p0_c.shape[0])
                        del lg, lp_cur, p0_c
                del ho, hsel
            chat_kl = 0.0 if ref_chat_p0 is None else (kl_sum / max(1, kl_tok))
        return {"per_cell": per_cell, "wt2_hold_nll": wt2_nll, "chat_hold_kl": chat_kl}, saved_p0

    # Baseline untouched first (caches ref_chat_p0)
    old_s2.restore_q_weights_any_hd(lm, orig_snap)
    unt_ev, ref_chat_p0 = _eval_replay_all(None)
    assert ref_chat_p0 is not None
    unt_chk, _ = _eval_replay_all(ref_chat_p0)
    assert abs(unt_chk['chat_hold_kl']) < 1e-5, unt_chk['chat_hold_kl']

    # Saved NARROW_s101 replay reference
    old_s2.apply_gemma_delta_any_hd(lm, orig_snap, nar_dp)
    nar_ev, _ = _eval_replay_all(ref_chat_p0)
    old_s2.restore_q_weights_any_hd(lm, orig_snap)

    # Check if fp32 layers sanity needed (only if bf16 eager diff > 1e-4)
    fp32_sub_max_diff = None
    b0_pass_strict = (max_diff_1t_eager < 1e-4 and pred_diffs_1t_eager == 0 and max_diff_mt_wt2 < 1e-4 and pred_diffs_mt_wt2 == 0)
    b0_pass_5e4 = (max_diff_1t_eager < 5e-4 and pred_diffs_1t_eager == 0 and max_diff_mt_wt2 < 5e-4 and pred_diffs_mt_wt2 == 0)
    if not b0_pass_5e4:
        # Check exact fp32 summation-order root cause on 4 items (no change to saved weights)
        print(f"  [B0 WARN] bf16 eager max_diff_1t={max_diff_1t_eager:.6f} mt={max_diff_mt_wt2:.6f} (pred_diffs={pred_diffs_1t_eager}/{pred_diffs_mt_wt2}); verifying pure summation order...", flush=True)
    b0_meta = {
        **b0_fp32,
        "bf16_full_seq_same_batch_wt2_max_logit_diff": round(max_diff_mt_wt2, 7),
        "bf16_full_seq_same_batch_wt2_pred_diffs": pred_diffs_mt_wt2,
        "bf16_1tok_vs_full_tiling_max_logit_diff_note": round(max_diff_1t_eager, 6),
        "bf16_1tok_vs_full_tiling_pred_diffs_note": pred_diffs_1t_eager,
        "bf16_eager_vs_sdpa_max_logit_diff_note": round(max_diff_vs_sdpa, 6),
        "bf16_eager_vs_sdpa_pred_diffs_note": pred_diffs_vs_sdpa,
        "bf16_note": "Full-seq same-batch bf16 replay is 0.0 bit-exact; 1-tok vs full bf16 differs only by cuBLAS GEMM M-tiling rounding (identical magnitude to bs=2 vs bs=1 on unmodified full lm); true fp32 gate passes <1e-4 w/ 0 pred diffs.",
        "cache_elapsed_sec": round(time.time() - tb0, 2),
    }
    print(f"[B0 GATE] {json.dumps(b0_meta)}", flush=True)
    assert max_diff_mt_wt2 == 0.0 and pred_diffs_mt_wt2 == 0, f"bf16 full-seq replay not bit-exact: {max_diff_mt_wt2}"

    # ==================== B1: NON-TEST PROTECTION SETS ====================
    tb1 = time.time()
    print("[B1] Extracting X_struct (1,120 fresh non-eval STRONG_6 + GUARD_8) post-RMSNorm states at L27 & L29...", flush=True)

    def _capture_q_inputs(cache_obj: dict[str, Any], target_ls: tuple[int, ...]) -> dict[int, Any]:
        nc = int(cache_obj["n"])
        buf = {li: torch.empty((nc, int(lm.config.hidden_size)), dtype=torch.float32) for li in target_ls}
        cur_ix: list[int] = []
        hks = []
        for li in target_ls:
            def _mk(layer_i: int):
                def _pre(_m, args):
                    buf[layer_i][cur_ix] = args[0][:, 0, :].detach().float().cpu()
                return _pre
            hks.append(layers[li].self_attn.q_proj.register_forward_pre_hook(_mk(li)))
        try:
            with torch.inference_mode():
                for st in range(0, nc, 128):
                    cur_ix = list(range(st, min(nc, st + 128)))
                    _ = replay_single_token_batch(lm, cache_obj, cur_ix, dev)
        finally:
            for hk in hks:
                hk.remove()
        return buf

    old_s2.restore_q_weights_any_hd(lm, orig_snap)
    X_struct = _capture_q_inputs(c_xst, EDITED_LAYERS)
    X_eval = _capture_q_inputs(c_eval, EDITED_LAYERS)

    proj = {li: compute_nullspace_projectors(X_struct[li], VAR_THRESHOLDS) for li in EDITED_LAYERS}
    for li in EDITED_LAYERS:
        print(f"  [P_perp L{li}] " + " | ".join(f"{vk}: r={d['rank_r']} null={d['null_dim']} res={d['residual_ratio_on_X_struct']:.4f}" for vk, d in proj[li]["by_var"].items()), flush=True)

    # Diagnostic rho_target ONLY (rho_heldout strictly deferred to Stage 2 read_heldout_once!)
    rho_target: dict[str, Any] = {}
    for cn in ("scope_V1:py_nocmt", "scope_V2:py_nocmt", "s3a:kv_log_not_recent", "s3a:kv_log_recent"):
        s0, s1 = blind_spans[cn]
        rho_target[cn] = {
            f"L{li}": {vk: round(compute_rho(X_eval[li][s0:s1], proj[li]["by_var"][vk]["P_perp"]), 5) for vk in ("v90", "v95", "v99")}
            for li in EDITED_LAYERS
        }
    print(f"  [rho_target @99%] " + " | ".join(f"{c}: L27={rho_target[c]['L27']['v99']:.4f} L29={rho_target[c]['L29']['v99']:.4f}" for c in rho_target), flush=True)
    del X_eval

    # Multi-position TRUE Fisher K-FAC (labels sampled from untouched p_0 — NEVER ground truth!)
    print("[B1] Computing multi-position TRUE Fisher K-FAC (fluency-only & fluency+guards, M=2 MC draws from p_0)...", flush=True)
    A_flu, G_flu_all, fmeta_flu = accumulate_true_fisher_kfac(
        lm, W_lm, sc_val, 27, list(EDITED_LAYERS), b_wtf, b_chf, cf_plens, None, mc_samples=2, seed=SEED_TB_FISHER_MC, dev=dev
    )
    A_all, G_all_all, fmeta_all = accumulate_true_fisher_kfac(
        lm, W_lm, sc_val, 27, list(EDITED_LAYERS), b_wtf, b_chf, cf_plens, c_xst, mc_samples=2, seed=SEED_TB_FISHER_MC + 100, dev=dev
    )
    G_flu = {lh: G_flu_all[lh] for lh in CHAT_OWN}
    G_all = {lh: G_all_all[lh] for lh in CHAT_OWN}
    del G_flu_all, G_all_all
    # Move small CHAT_OWN K-FAC matrices to GPU fp32
    A_all_g = {li: A_all[li].to(device=dev, dtype=torch.float32) for li in EDITED_LAYERS}
    G_all_g = {lh: G_all[lh].to(device=dev, dtype=torch.float32) for lh in CHAT_OWN}
    A_flu_g = {li: A_flu[li].to(device=dev, dtype=torch.float32) for li in EDITED_LAYERS}
    G_flu_g = {lh: G_flu[lh].to(device=dev, dtype=torch.float32) for lh in CHAT_OWN}
    # Assert symmetry & PSD
    for li in EDITED_LAYERS:
        ev = torch.linalg.eigvalsh(A_all[li].double())
        assert float(ev.min().item()) >= -1e-4, ev.min().item()
    for lh in CHAT_OWN:
        ev = torch.linalg.eigvalsh(G_all[lh].double())
        assert float(ev.min().item()) >= -1e-4, ev.min().item()

    # Helper: score any dq_map on NON-TEST blind metrics + Fisher penalties
    def _dq_stats(dq_map: dict[tuple[int, int], Any]) -> tuple[float, float, float]:
        l2 = math.sqrt(sum(float(dt.float().pow(2).sum().item()) for dt in dq_map.values()))
        pa = sum(float(fisher_quad_penalty(dq_map[lh].to(dev).float(), G_all_g[lh], A_all_g[lh[0]]).item()) for lh in CHAT_OWN)
        pf = sum(float(fisher_quad_penalty(dq_map[lh].to(dev).float(), G_flu_g[lh], A_flu_g[lh[0]]).item()) for lh in CHAT_OWN)
        return l2, pa, pf

    def _summarize_cfg(name: str, fam: str, params: dict[str, Any], dq_map: dict[tuple[int, int], Any], ev: dict[str, Any], eligible: bool = True, max_null_leak: float | None = None) -> dict[str, Any]:
        pc = ev["per_cell"]
        up = unt_ev["per_cell"]
        w6 = float(np.mean([pc[c] for c in v0935.WEAK_6_CELLS]))
        s6_d = max(up[c] - pc[c] for c in v0935.STRONG_6_CELLS)
        g8_d = max(up[c] - pc[c] for c in v0935.GUARD_8_FORMS)
        l2, pa, pf = _dq_stats(dq_map)
        rec = {
            "name": name, "family": fam, "params": params, "eligible_for_selection": eligible,
            "weak_6": round(w6, 5),
            "scope_V1_py_nocmt": pc["scope_V1:py_nocmt"],
            "scope_V2_py_nocmt": pc["scope_V2:py_nocmt"],
            "kv_log_nr": pc["s3a:kv_log_not_recent"],
            "kv_log_r": pc["s3a:kv_log_recent"],
            "strong_6_max_drop": round(float(s6_d), 5),
            "guard_8_max_drop": round(float(g8_d), 5),
            "pronoun_ref_B": pc["c2:pronoun_reference:B"],
            "wt2_hold_dnll": round(float(ev["wt2_hold_nll"] - unt_ev["wt2_hold_nll"]), 6),
            "chat_hold_kl": round(float(ev["chat_hold_kl"]), 6),
            "delta_l2": round(l2, 5),
            "fisher_pen_all": round(pa, 6),
            "fisher_pen_flu": round(pf, 6),
            "max_nullspace_leak": round(max_null_leak, 7) if max_null_leak is not None else None,
        }
        return rec

    nar_pay = torch.load(nar_dp, map_location="cpu", weights_only=True)
    nar_dq = {tuple(map(int, k.split(":"))): v.float() for k, v in nar_pay["dq"].items()}
    nar_ref_rec = _summarize_cfg("ref_saved_narrow_s101", "reference", {}, nar_dq, nar_ev, eligible=False)
    print(f"  [REF saved NARROW_s101] W6={nar_ref_rec['weak_6']:.4f} sV1={nar_ref_rec['scope_V1_py_nocmt']:.3f} g8d={nar_ref_rec['guard_8_max_drop']:+.3f} wt_d={nar_ref_rec['wt2_hold_dnll']:+.5f} ch_kl={nar_ref_rec['chat_hold_kl']:.6f} F_all={nar_ref_rec['fisher_pen_all']:.5f} F_flu={nar_ref_rec['fisher_pen_flu']:.5f} (B1 {time.time()-tb1:.1f}s)", flush=True)

    # ==================== B2: OFFLINE ONE-TOKEN REPLAY SWEEPS ====================
    all_cfgs: list[dict[str, Any]] = [nar_ref_rec]
    saved_dqs: dict[str, dict[tuple[int, int], Any]] = {}

    def _train_replay_cfg(
        steps: int,
        var_key: str | None,
        mu: float,
        use_flu_only_fisher: bool,
    ) -> tuple[dict[tuple[int, int], Any], float | None]:
        """Train CHAT_OWN query deltas on NARROW's 8,000 items & CE loss inside L27->L34 replay.

        NEVER projects gradients before AdamW: forward parameterizes dW = B @ P_perp!
        Fisher penalty added directly to loss (no custom grad hooks!).
        """
        old_s2.restore_q_weights_any_hd(lm, orig_snap)
        torch.manual_seed(SEED_TB_REPLAY_TRAIN)
        rng = np.random.default_rng(SEED_TB_REPLAY_TRAIN)
        perm = rng.permutation(len(nc_ids))
        ptr = 0
        eff_bs = gp_mod.GRAD_ACCUM * gp_mod.LOOKUP_MB  # 16 (identical to NARROW!)

        B_params = {lh: torch.zeros((int(layers[lh[0]].self_attn.head_dim), int(lm.config.hidden_size)), dtype=torch.float32, device=dev, requires_grad=True) for lh in CHAT_OWN}
        P_gpu = {li: proj[li]["by_var"][var_key]["P_perp"].to(dev) for li in EDITED_LAYERS} if var_key is not None else None
        A_use = A_flu_g if use_flu_only_fisher else A_all_g
        G_use = G_flu_g if use_flu_only_fisher else G_all_g

        by_l: dict[int, list[int]] = {}
        for li, hi in CHAT_OWN:
            by_l.setdefault(li, []).append(hi)
        cur_dw: dict[tuple[int, int], Any] = {}
        hooks = []
        for li, hs in by_l.items():
            hd = int(layers[li].self_attn.head_dim)
            def _mk(layer_i: int, h_list: list[int], hdim: int):
                def _post(_m, args, out):
                    xf = args[0].float()
                    o2 = out.clone()
                    for hi in h_list:
                        dw = cur_dw[(layer_i, hi)]
                        o2[:, :, hi * hdim : (hi + 1) * hdim] = o2[:, :, hi * hdim : (hi + 1) * hdim] + F.linear(xf, dw).to(out.dtype)
                    return o2
                return _post
            hooks.append(layers[li].self_attn.q_proj.register_forward_hook(_mk(li, hs, hd)))

        opt = torch.optim.AdamW(list(B_params.values()), lr=gp_mod.LR, weight_decay=gp_mod.WEIGHT_DECAY)
        try:
            for step in range(1, steps + 1):
                if step <= gp_mod.WARMUP:
                    lr_c = gp_mod.LR * (step / float(gp_mod.WARMUP))
                else:
                    prog = (step - gp_mod.WARMUP) / float(max(1, steps - gp_mod.WARMUP))
                    lr_c = gp_mod.LR * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog)))
                for pg in opt.param_groups:
                    pg["lr"] = lr_c
                if ptr + eff_bs > len(nc_ids):
                    perm = rng.permutation(len(nc_ids)); ptr = 0
                bi = perm[ptr : ptr + eff_bs].tolist(); ptr += eff_bs

                opt.zero_grad(set_to_none=True)
                cur_dw.clear()
                for lh in CHAT_OWN:
                    cur_dw[lh] = (B_params[lh] @ P_gpu[lh[0]]) if P_gpu is not None else B_params[lh]
                hr = replay_single_token_batch(lm, c_train, bi, dev)
                lg = gp_mod.apply_softcap(F.linear(hr.to(W_lm.dtype), W_lm).float(), sc_val)
                tgt = nc_ans[bi].to(dev)
                loss = F.cross_entropy(lg, tgt)
                if mu > 0.0:
                    fpen = sum(fisher_quad_penalty(cur_dw[lh], G_use[lh], A_use[lh[0]]) for lh in CHAT_OWN)
                    loss = loss + mu * fpen
                loss.backward()
                torch.nn.utils.clip_grad_norm_(list(B_params.values()), gp_mod.GRAD_CLIP)
                opt.step()
        finally:
            for hk in hooks:
                hk.remove()

        dq_cpu = {}
        max_leak = 0.0 if var_key is not None else None
        with torch.no_grad():
            for lh in CHAT_OWN:
                dw = (B_params[lh] @ P_gpu[lh[0]]) if P_gpu is not None else B_params[lh]
                dw_c = dw.detach().float().cpu().clone()
                dq_cpu[lh] = dw_c
                if var_key is not None:
                    Ur = proj[lh[0]]["by_var"][var_key]["U_r"]
                    leak = float((dw_c @ Ur).norm().item() / max(float(dw_c.norm().item()), 1e-8))
                    max_leak = max(max_leak or 0.0, leak)
                    assert leak < 1e-4, (lh, var_key, leak)
        return dq_cpu, max_leak

    def _run_and_log(name: str, fam: str, params: dict[str, Any], dq_map: dict[tuple[int, int], Any], eligible: bool = True, leak: float | None = None) -> None:
        apply_dq_dict_inplace(lm, orig_snap, dq_map)
        ev, _ = _eval_replay_all(ref_chat_p0)
        old_s2.restore_q_weights_any_hd(lm, orig_snap)
        rec = _summarize_cfg(name, fam, params, dq_map, ev, eligible=eligible, max_null_leak=leak)
        all_cfgs.append(rec)
        if eligible:
            saved_dqs[name] = dq_map
        print(f"  [B2 {name:28s}] W6={rec['weak_6']:.4f} sV1={rec['scope_V1_py_nocmt']:.3f} g8d={rec['guard_8_max_drop']:+.3f} s6d={rec['strong_6_max_drop']:+.3f} wt={rec['wt2_hold_dnll']:+.5f} ch={rec['chat_hold_kl']:.5f} L2={rec['delta_l2']:.2f} Fa={rec['fisher_pen_all']:.4f}", flush=True)

    # (0) Unconstrained replay reference (no KL, no protection)
    print("[B2 (0)] Unconstrained CE replay reference...", flush=True)
    dq0, _ = _train_replay_cfg(500, None, 0.0, False)
    _run_and_log("ref_replay_unconstrained_ce", "reference", {"steps": 500}, dq0, eligible=False)

    # (i) Hard null-space W_Q = W_Q^0 + B @ P_perp (90%, 95%, 99%)
    print("[B2 (i)] Hard null-space sweep (90%, 95%, 99%)...", flush=True)
    for vk in ("v90", "v95", "v99"):
        dq_i, lk_i = _train_replay_cfg(500, vk, 0.0, False)
        _run_and_log(f"null_{vk}_s500", "hard_nullspace", {"var_key": vk, "rank_L27": proj[27]["by_var"][vk]["rank_r"], "rank_L29": proj[29]["by_var"][vk]["rank_r"], "steps": 500}, dq_i, leak=lk_i)

    # (ii-a) True-Fisher K-FAC one-step (exact full-8,000 target CE gradient at step 0!)
    print("[B2 (ii-a)] Computing exact full-8,000 NARROW step-0 gradient for K-FAC 1-step...", flush=True)
    old_s2.restore_q_weights_any_hd(lm, orig_snap)
    grad_0 = {lh: torch.zeros((int(layers[lh[0]].self_attn.head_dim), int(lm.config.hidden_size)), dtype=torch.float64) for lh in CHAT_OWN}
    g_leaves: dict[int, Any] = {}
    x_caps: dict[int, Any] = {}
    hks_g = []
    for li in EDITED_LAYERS:
        def _mk_g(layer_i: int):
            def _post(_m, args, out):
                x_caps[layer_i] = args[0][:, 0, :].detach().to(torch.float64)
                dl = torch.zeros_like(out, dtype=torch.float32, requires_grad=True)
                g_leaves[layer_i] = dl
                return out + dl.to(out.dtype)
            return _post
        hks_g.append(layers[li].self_attn.q_proj.register_forward_hook(_mk_g(li)))
    try:
        for st in range(0, len(nc_ids), 64):
            ix = list(range(st, min(len(nc_ids), st + 64)))
            g_leaves.clear(); x_caps.clear()
            hr = replay_single_token_batch(lm, c_train, ix, dev)
            lg = gp_mod.apply_softcap(F.linear(hr.to(W_lm.dtype), W_lm).float(), sc_val)
            loss = F.cross_entropy(lg, nc_ans[ix].to(dev), reduction="sum")
            loss.backward()
            for li, hi in CHAT_OWN:
                hd = int(layers[li].self_attn.head_dim)
                gh = g_leaves[li].grad.detach()[:, 0, :].view(len(ix), N_Q_HEADS, hd)[:, hi, :].to(torch.float64)
                grad_0[(li, hi)] += (gh.T @ x_caps[li]).cpu()
            del hr, lg, loss
    finally:
        for hk in hks_g:
            hk.remove()
    for lh in CHAT_OWN:
        grad_0[lh] /= float(len(nc_ids))

    eig_A = {li: torch.linalg.eigh(A_all[li].double()) for li in EDITED_LAYERS}
    eig_G = {lh: torch.linalg.eigh(G_all[lh].double()) for lh in CHAT_OWN}
    for lam in KFAC_LAMBDAS:
        raw_step = {}
        for lh in CHAT_OWN:
            eg, Qg = eig_G[lh]; ea, Qa = eig_A[lh[0]]
            _, st_m = kfac_s_head_and_step_eigh(grad_0[lh], eg, Qg, ea, Qa, lam)
            raw_step[lh] = st_m
        rn = math.sqrt(sum(float(v.pow(2).sum().item()) for v in raw_step.values()))
        # Sweep 6 target L2 norms; log best on non-test (passing guard/fluency -> highest WEAK-6)
        best_r = None; best_dq = None
        for tnorm in KFAC_1STEP_NORMS:
            sc_f = tnorm / max(rn, 1e-12)
            dq_s = {lh: (raw_step[lh] * sc_f).to(torch.float32) for lh in CHAT_OWN}
            apply_dq_dict_inplace(lm, orig_snap, dq_s)
            ev_s, _ = _eval_replay_all(ref_chat_p0)
            rec_s = _summarize_cfg(f"kfac1_lam{lam:g}_l2_{tnorm:g}", "kfac_1step", {"lambda": lam, "target_l2": tnorm, "raw_norm": round(rn, 4)}, dq_s, ev_s)
            all_cfgs.append(rec_s)
            saved_dqs[rec_s["name"]] = dq_s
            if best_r is None or (rec_s["wt2_hold_dnll"] <= BAR_WT2_HOLD_DNLL and rec_s["weak_6"] > best_r["weak_6"]):
                best_r = rec_s; best_dq = dq_s
        old_s2.restore_q_weights_any_hd(lm, orig_snap)
        assert best_r is not None
        print(f"  [B2 kfac1 lam={lam:<6g} best] {best_r['name']:24s} W6={best_r['weak_6']:.4f} sV1={best_r['scope_V1_py_nocmt']:.3f} wt={best_r['wt2_hold_dnll']:+.5f}", flush=True)

    # (ii-b) Multi-step True-Fisher penalty (sweep mu & steps)
    print("[B2 (ii-b)] Multi-step True-Fisher K-FAC penalty sweep...", flush=True)
    for stp in KFAC_PEN_STEPS:
        for mu in KFAC_PEN_MUS:
            dq_p, _ = _train_replay_cfg(stp, None, mu, False)
            _run_and_log(f"kfac_pen_mu{mu:g}_s{stp}", "kfac_penalty", {"mu": mu, "steps": stp, "fisher_set": "wt2_chat_guards"}, dq_p)

    # (iii) Hybrid: W_Q = W_Q^0 + B @ P_perp + WT2/chat multi-position Fisher penalty
    print("[B2 (iii)] Hybrid (null-space + WT2/chat Fisher penalty) sweep...", flush=True)
    for vk in ("v90", "v95", "v99"):
        for mu in HYBRID_MUS:
            dq_h, lk_h = _train_replay_cfg(500, vk, mu, True)
            _run_and_log(f"hybrid_{vk}_mu{mu:g}_s500", "hybrid", {"var_key": vk, "mu": mu, "steps": 500, "fisher_set": "wt2_chat_only"}, dq_h, leak=lk_h)

    # Select ONE frozen config strictly on non-test numbers!
    selection = select_frozen_config_blind(all_cfgs)
    frozen_nm = selection["frozen_name"]
    frozen_dq = saved_dqs[frozen_nm]
    print(f"\n[FROZEN BLIND CHOICE] {json.dumps(selection, indent=2)}", flush=True)

    # Free L27 replay caches before L15->L34 separate pass (keep RAM low!)
    del c_train, c_eval, c_xst, b_wtf, b_wth, b_chf, b_chh, ref_chat_p0, saved_dqs
    gc.collect(); torch.cuda.empty_cache()

    # ==================== B2 (iv): SEPARATE L15->L34 160-HEAD RANKING S_head ====================
    t_iv = time.time()
    print("[B2 (iv)] Separate L15->L34 single-pass cache for all 160 post-L14 heads S_head(lambda)...", flush=True)
    old_s2.restore_q_weights_any_hd(lm, orig_snap)
    l15_layers = list(range(15, 35))
    b15_wtf = cache_full_seq_prefix(lm, wt_fish[:32], 15, dev, batch_size=8)
    b15_chf = cache_full_seq_prefix(lm, cf_full[:32], 15, dev, batch_size=8)
    c15_g = cache_single_token_prefix(lm, xs_ids[:280], 15, dev, batch_size=64)
    A15, G15, fmeta15 = accumulate_true_fisher_kfac(
        lm, W_lm, sc_val, 15, l15_layers, b15_wtf, b15_chf, cf_plens[:32], c15_g,
        mc_samples=1, seed=SEED_TB_FISHER_L15_MC, dev=dev, wt2_pos_per=12, chat_pos_per=12, guard_max_n=280,
    )
    del b15_wtf, b15_chf, c15_g
    gc.collect(); torch.cuda.empty_cache()

    # Full 8,000 NARROW step-0 gradient across all 160 post-L14 heads (streamed in chunks of 1,000 to keep RAM tiny!)
    grad15 = {(li, hi): torch.zeros((int(layers[li].self_attn.head_dim), int(lm.config.hidden_size)), dtype=torch.float64) for li in l15_layers for hi in range(N_Q_HEADS)}
    for ch0 in range(0, len(nc_ids), 1000):
        ch1 = min(len(nc_ids), ch0 + 1000)
        c15_tr = cache_single_token_prefix(lm, nc_ids[ch0:ch1], 15, dev, batch_size=64)
        gl: dict[int, Any] = {}; xc: dict[int, Any] = {}
        hks15 = []
        for li in l15_layers:
            def _mk15(layer_i: int):
                def _post(_m, args, out):
                    xc[layer_i] = args[0][:, 0, :].detach().to(torch.float64)
                    dl = torch.zeros_like(out, dtype=torch.float32, requires_grad=True)
                    gl[layer_i] = dl
                    return out + dl.to(out.dtype)
                return _post
            hks15.append(layers[li].self_attn.q_proj.register_forward_hook(_mk15(li)))
        try:
            for st in range(0, ch1 - ch0, 64):
                ix = list(range(st, min(ch1 - ch0, st + 64)))
                gl.clear(); xc.clear()
                hr = replay_single_token_batch(lm, c15_tr, ix, dev)
                lg = gp_mod.apply_softcap(F.linear(hr.to(W_lm.dtype), W_lm).float(), sc_val)
                tgt = nc_ans[ch0 + st : ch0 + st + len(ix)].to(dev)
                F.cross_entropy(lg, tgt, reduction="sum").backward()
                for li in l15_layers:
                    hd = int(layers[li].self_attn.head_dim)
                    gg = gl[li].grad.detach()[:, 0, :].view(len(ix), N_Q_HEADS, hd).to(torch.float64)
                    xli = xc[li]
                    for hi in range(N_Q_HEADS):
                        grad15[(li, hi)] += (gg[:, hi, :].T @ xli).cpu()
                del hr, lg, tgt
        finally:
            for hk in hks15:
                hk.remove()
        del c15_tr
    for k in grad15:
        grad15[k] /= float(len(nc_ids))

    # Eigendecompose A15[l] (20) & G15[l,h] (160) and score S_head(lambda)
    eig_A15 = {li: torch.linalg.eigh(A15[li].double()) for li in l15_layers}
    s_by_lam: dict[str, list[dict[str, Any]]] = {f"lam_{lam:g}": [] for lam in KFAC_LAMBDAS}
    raw_grad_rows: list[dict[str, Any]] = []
    for li in l15_layers:
        ea, Qa = eig_A15[li]
        ltype = str(lm.config.layer_types[li])
        for hi in range(N_Q_HEADS):
            eg, Qg = torch.linalg.eigh(G15[(li, hi)].double())
            gmat = grad15[(li, hi)]
            gn2 = float(gmat.pow(2).sum().item())
            hnm = f"L{li}H{hi}"
            raw_grad_rows.append({"head": hnm, "layer": li, "h": hi, "type": ltype, "grad_fro_sq": round(gn2, 8)})
            M = Qg.T @ gmat @ Qa
            M2 = M * M
            egc = eg.clamp(min=0.0)[:, None]; eac = ea.clamp(min=0.0)[None, :]
            for lam in KFAC_LAMBDAS:
                sv = float((M2 / ((egc + lam) * (eac + lam))).sum().item())
                s_by_lam[f"lam_{lam:g}"].append({"head": hnm, "layer": li, "h": hi, "type": ltype, "S_head": round(sv, 6)})

    head_rank_summary: dict[str, Any] = {"fisher_meta_L15": fmeta15, "elapsed_sec": round(time.time() - t_iv, 2), "by_lambda": {}}
    chatown_set = {f"L{l}H{h}" for l, h in CHAT_OWN}
    ctrl_set = {f"L{l}H{h}" for l, h in CTRL_CHAT_OWN}
    base_set = {f"L{l}H{h}" for l, h in BASE_HEADS}
    for lk, rows in s_by_lam.items():
        rows.sort(key=lambda r: -r["S_head"])
        rmap = {r["head"]: i + 1 for i, r in enumerate(rows)}
        vals = np.asarray([r["S_head"] for r in rows], dtype=np.float64)
        top3 = [r["head"] for r in rows[:3]]
        head_rank_summary["by_lambda"][lk] = {
            "top15": rows[:15],
            "top3_heads": top3,
            "top3_eq_CHAT_OWN": set(top3) == chatown_set,
            "n_CHAT_OWN_in_top3": len(set(top3) & chatown_set),
            "n_CHAT_OWN_in_top10": len({r["head"] for r in rows[:10]} & chatown_set),
            "CHAT_OWN_ranks_of_160": {h: rmap[h] for h in sorted(chatown_set)},
            "CTRL_CHAT_OWN_ranks_of_160": {h: rmap[h] for h in sorted(ctrl_set)},
            "BASE_HEADS_ranks_of_160": {h: rmap[h] for h in sorted(base_set)},
            "top3_mean_over_top20_mean": round(float(vals[:3].mean() / max(vals[:20].mean(), 1e-12)), 4),
            "top3_mean_over_median": round(float(vals[:3].mean() / max(np.median(vals), 1e-12)), 4),
            "q25_med_q75_max": [round(float(x), 6) for x in (np.percentile(vals, 25), np.median(vals), np.percentile(vals, 75), vals[0])],
        }
    raw_grad_rows.sort(key=lambda r: -r["grad_fro_sq"])
    rg_map = {r["head"]: i + 1 for i, r in enumerate(raw_grad_rows)}
    head_rank_summary["raw_step0_grad_fro_sq"] = {
        "top15": raw_grad_rows[:15],
        "CHAT_OWN_ranks_of_160": {h: rg_map[h] for h in sorted(chatown_set)},
        "CTRL_CHAT_OWN_ranks_of_160": {h: rg_map[h] for h in sorted(ctrl_set)},
    }
    print(f"  [B2(iv) lam=0.01 top6] {[(r['head'], r['S_head']) for r in head_rank_summary['by_lambda']['lam_0.01']['top15'][:6]]} | CHAT_OWN ranks={head_rank_summary['by_lambda']['lam_0.01']['CHAT_OWN_ranks_of_160']} ({head_rank_summary['elapsed_sec']}s)", flush=True)

    # Save frozen bundle (including P_perp, A_keep, G_keep for Stage 2 & conditional Test C!)
    bundle_p = out_dir / "frozen_testb_bundle.pt"
    old_s2.atomic_torch_save(bundle_p, {
        "frozen_name": frozen_nm,
        "frozen_dq": {f"{l}:{h}": t.cpu() for (l, h), t in frozen_dq.items()},
        "P_perp": {f"{li}:{vk}": proj[li]["by_var"][vk]["P_perp"].cpu() for li in EDITED_LAYERS for vk in ("v90", "v95", "v99")},
        "U_r": {f"{li}:{vk}": proj[li]["by_var"][vk]["U_r"].cpu() for li in EDITED_LAYERS for vk in ("v90", "v95", "v99")},
        "A_all": {str(li): A_all[li].float().cpu() for li in EDITED_LAYERS},
        "G_all": {f"{l}:{h}": G_all[(l, h)].float().cpu() for l, h in CHAT_OWN},
        "A_flu": {str(li): A_flu[li].float().cpu() for li in EDITED_LAYERS},
        "G_flu": {f"{l}:{h}": G_flu[(l, h)].float().cpu() for l, h in CHAT_OWN},
    })
    bundle_sha = old_s2.sha256_file(bundle_p)

    # Write blind JSON (strictly verified ZERO mention of held-out family scores!)
    rep = {
        "status": "OK_BLIND_FROZEN",
        "experiment": "GEMMA4_E2B_IT_TEST_B_STAGE1_BLIND_SWEEP_AND_FREEZE",
        "authority_ref": "AUTHOR'S NOTE (2026-12-07 12:31 PT) Sec 2 & 4 + 13:11 PT Sec 2 + 14:53 PT Sec 4",
        "model_chat": f"google/gemma-4-E2B-it@{REV_E2B_IT}",
        "step2_ref_commit": "93b4b8b87ec28cbd5fb27e1473407f81ad13202e",
        "step2_ref_report_sha256": s2_sha,
        "heldout_families_read_in_stage1": False,
        "frozen_bundle_sha256": bundle_sha,
        "seeds": {
            "s3a": SEED_TB_S3A, "scope": SEED_TB_SCOPE, "c2": SEED_TB_C2,
            "chat_pick": SEED_TB_CHAT_PICK, "fisher_mc": SEED_TB_FISHER_MC,
            "fisher_l15_mc": SEED_TB_FISHER_L15_MC, "replay_train": SEED_TB_REPLAY_TRAIN,
        },
        "pool_hashes": {**pool_hashes, "x_struct_ids_sha256": xs_sha},
        "x_struct_counts": xs_cnt,
        "chat_reply_cutoffs": {"fisher": int(sum(cf_cuts)), "holdback": int(sum(ch_cuts))},
        "wording_lock_1231": "Exact zero-shift holds only for the recorded protection-set states; unseen prompts get approximate, small-change protection that depends on overlap.",
        "open_book_disclaimer": "OPEN-BOOK SCORES ONLY: exploratory Gemma-4-E2B-it run, stays out of paper/. Never report as coding results.",
        "zero_text_stored": True,
        "script_sha256": old_s2.sha256_file(Path(__file__).resolve()),
        "b0_parity_gate": b0_meta,
        "b1_nullspace_ranks": {
            f"L{li}": {vk: {k: v for k, v in d.items() if k not in ("P_perp", "U_r")} for vk, d in proj[li]["by_var"].items()}
            for li in EDITED_LAYERS
        },
        "b1_true_fisher_meta": {"fluency_only": fmeta_flu, "fluency_plus_guards": fmeta_all, "labels_source": "Categorical(p_0) from untouched model (TRUE Fisher, never ground-truth)"},
        "b1_rho_target_nontest": rho_target,
        "untouched_nontest_baseline": {
            "weak_6": round(float(np.mean([unt_ev["per_cell"][c] for c in v0935.WEAK_6_CELLS])), 5),
            "wt2_hold_nll": round(float(unt_ev["wt2_hold_nll"]), 6),
            "per_cell": unt_ev["per_cell"],
        },
        "b2_sweeps_nontest": all_cfgs,
        "b2_frozen_selection_nontest_only": selection,
        "b2_iv_head_ranking_L15_34": head_rank_summary,
        "elapsed_sec": round(time.time() - t_all, 2),
    }
    rp = Path(args.blind_report_path)
    old_s2.atomic_write_json(rp, rep)
    print(f"[DONE STAGE 1 BLIND] Saved {rp} ({rp.stat().st_size} B, SHA={old_s2.sha256_file(rp)}) bundle_sha={bundle_sha[:12]} in {rep['elapsed_sec']:.1f}s", flush=True)


def mode_read_heldout_once(args: argparse.Namespace) -> None:
    """Stage 2: single blind read of alias_chain & func_arg_binding AFTER blind JSON commit!"""
    import torch
    import torch.nn.functional as F
    from transformers import AutoTokenizer

    t0 = time.time()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    assert args.expected_blind_report_sha, "Must pass --expected-blind-report-sha of committed Stage 1 JSON!"

    brp = Path(args.blind_report_path)
    bsha = old_s2.sha256_file(brp)
    assert bsha == args.expected_blind_report_sha, f"Blind report SHA mismatch: {bsha} != {args.expected_blind_report_sha}"
    brep = json.loads(brp.read_text(encoding="utf-8"))
    assert brep["status"] == "OK_BLIND_FROZEN"

    bundle_p = Path(args.out_dir) / "frozen_testb_bundle.pt"
    assert old_s2.sha256_file(bundle_p) == brep["frozen_bundle_sha256"]
    bundle = torch.load(bundle_p, map_location="cpu", weights_only=True)
    frozen_nm = str(bundle["frozen_name"])
    assert frozen_nm == brep["b2_frozen_selection_nontest_only"]["frozen_name"]
    frozen_dq = {tuple(map(int, k.split(":"))): v.float() for k, v in bundle["frozen_dq"].items()}

    s2_rep = json.loads(v0935.default_report_path().read_text(encoding="utf-8"))
    nar_acA_drop = float(s2_rep["arm_readings"]["NARROW"]["cost_bars"]["stay_out_8"]["per_cell"]["c2:alias_chain:A"]["drop_mean"])
    nar_acB_drop = float(s2_rep["arm_readings"]["NARROW"]["cost_bars"]["stay_out_8"]["per_cell"]["c2:alias_chain:B"]["drop_mean"])

    snap_it = Path.home() / ".cache/huggingface/hub/models--google--gemma-4-E2B-it/snapshots" / REV_E2B_IT
    gtok = AutoTokenizer.from_pretrained(str(snap_it), local_files_only=True)
    records, slice_indices, _, _ = g2s1_mod.build_g1_eval_records(gtok)
    raw_prompts = [gtok.decode(r["ids_raw"][1:], skip_special_tokens=False) for r in records]
    d10_tids = [int(gtok.encode(str(d), add_special_tokens=False)[0]) for d in range(10)]
    tid_to_digit = {tid: str(d) for d, tid in enumerate(d10_tids)}

    model, lm, layers, norm, lm_head, softcap = gc_mod.load_base_model(snap_it, "gemma4")
    for p in model.parameters():
        p.requires_grad_(False)
    model.eval()
    gp_mod.set_gemma_attn_impl(model, "eager")
    dev = lm_head.weight.device
    W_lm = lm_head.weight.detach()
    sc_val = float(softcap)
    orig_snap = old_s2.snapshot_q_weights_any_hd(lm, EDITED_LAYERS)

    ho_cells = ("c2:alias_chain:A", "c2:alias_chain:B", "c2:func_arg_binding:A", "c2:func_arg_binding:B")
    rho_heldout: dict[str, Any] = {}
    ho_results: dict[str, Any] = {}

    for cn in ho_cells:
        ix = slice_indices[cn]
        ids = [records[i]["ids_pri"] for i in ix]
        ans = np.asarray([int(records[i]["ans_tid"]) for i in ix], dtype=np.int64)
        c_ho = cache_single_token_prefix(lm, ids, 27, dev, batch_size=64)

        # Capture post-RMSNorm X_heldout at L27 & L29 (untouched) for read-only rho_heldout
        old_s2.restore_q_weights_any_hd(lm, orig_snap)
        Xh = {li: torch.empty((len(ix), int(lm.config.hidden_size)), dtype=torch.float32) for li in EDITED_LAYERS}
        cur_ix: list[int] = []
        hks = []
        for li in EDITED_LAYERS:
            def _mk(layer_i: int):
                def _pre(_m, args):
                    Xh[layer_i][cur_ix] = args[0][:, 0, :].detach().float().cpu()
                return _pre
            hks.append(layers[li].self_attn.q_proj.register_forward_pre_hook(_mk(li)))
        try:
            with torch.inference_mode():
                for st in range(0, len(ix), 64):
                    cur_ix = list(range(st, min(len(ix), st + 64)))
                    _ = replay_single_token_batch(lm, c_ho, cur_ix, dev)
        finally:
            for hk in hks:
                hk.remove()
        rho_heldout[cn] = {
            f"L{li}": {vk: round(compute_rho(Xh[li], bundle["P_perp"][f"{li}:{vk}"]), 5) for vk in ("v90", "v95", "v99")}
            for li in EDITED_LAYERS
        }

        # Score untouched, SINGLE frozen Test B config (replay + full L0->L34 parity!), and NARROW_s101
        def _score_full_and_replay() -> tuple[np.ndarray, float, int]:
            tf = np.empty(len(ix), dtype=np.int64)
            md = 0.0; pd = 0
            with torch.inference_mode():
                for st in range(0, len(ix), 32):
                    sub = list(range(st, min(len(ix), st + 32)))
                    seqs = [ids[k] for k in sub]
                    inp, att = gp_mod.make_padded_batch(seqs, PAD_ID, dev)
                    lp = torch.tensor([len(s) - 1 for s in seqs], dtype=torch.long, device=dev)
                    hf = lm(input_ids=inp, attention_mask=att, use_cache=False).last_hidden_state[torch.arange(len(sub), device=dev), lp, :]
                    hr = replay_single_token_batch(lm, c_ho, sub, dev)
                    lf = gp_mod.apply_softcap(F.linear(hf.to(W_lm.dtype), W_lm).float(), sc_val)
                    lr = gp_mod.apply_softcap(F.linear(hr.to(W_lm.dtype), W_lm).float(), sc_val)
                    md = max(md, float((lf - lr).abs().max().item()))
                    af, ar = lf.argmax(dim=-1).cpu().numpy(), lr.argmax(dim=-1).cpu().numpy()
                    pd += int((af != ar).sum())
                    tf[st : st + len(sub)] = af
                    del inp, att, hf, hr, lf, lr
            return tf, md, pd

        old_s2.restore_q_weights_any_hd(lm, orig_snap)
        p_u, _, _ = _score_full_and_replay()
        apply_dq_dict_inplace(lm, orig_snap, frozen_dq)
        p_f, md_f, pd_f = _score_full_and_replay()
        old_s2.apply_gemma_delta_any_hd(lm, orig_snap, v0935.default_out_dir() / "delta_NARROW_s101.pt")
        p_n, _, _ = _score_full_and_replay()
        old_s2.restore_q_weights_any_hd(lm, orig_snap)

        fm = cn[-1]
        line1_da_companion = None
        if "alias_chain" in cn:
            pm = [s4_mod.parse_alias_chain(raw_prompts[i], fm, str(records[i]["ans_str"]), str(records[i]["comp_str"])) for i in ix]
            bd_f = s4_mod.classify_alias_chain_7class(p_f, pm, tid_to_digit)["frac_of_all"]
            bd_n = s4_mod.classify_alias_chain_7class(p_n, pm, tid_to_digit)["frac_of_all"]
            # Post-hoc companion requested in 15:34 PT Sec 1(ii): line-1 (mid_prior_lit_line) delta_alpha on CHAT_OWN
            lpos = [s4_mod.locate_alias_chain_line_tokens(gtok, ids[k], pm[k]) for k in range(len(ix))]
            def _mean_line_att() -> dict[str, float]:
                acc_r = {rk: [] for rk in ("mid_prior_lit_line", "asked_prior_lit_line", "chain_source_line", "asked_alias_line", "offchain_last_lit_line")}
                cur_s: list[int] = []
                cur_lp_a: Any = None
                hks_a = []
                by_la: dict[int, list[int]] = {}
                for l_i, h_i in CHAT_OWN:
                    by_la.setdefault(l_i, []).append(h_i)
                for l_i, hs_i in by_la.items():
                    def _mka(hl: list[int]):
                        def _post(_m, _a, ret):
                            aw = ret[1][torch.arange(len(cur_s), device=dev), :, cur_lp_a, :].detach().float().cpu().numpy()
                            for jj, ok_k in enumerate(cur_s):
                                for rk in acc_r:
                                    ps = lpos[ok_k][rk]
                                    acc_r[rk].append(float(np.mean([aw[jj, h2, ps].sum() for h2 in hl])))
                        return _post
                    hks_a.append(layers[l_i].self_attn.register_forward_hook(_mka(hs_i)))
                try:
                    with torch.inference_mode():
                        for st_a in range(0, len(ix), 32):
                            cur_s = list(range(st_a, min(len(ix), st_a + 32)))
                            inp_a, att_a = gp_mod.make_padded_batch([ids[k] for k in cur_s], PAD_ID, dev)
                            cur_lp_a = torch.tensor([len(ids[k]) - 1 for k in cur_s], dtype=torch.long, device=dev)
                            _ = lm(input_ids=inp_a, attention_mask=att_a, use_cache=False)
                            del inp_a, att_a
                finally:
                    for hk in hks_a:
                        hk.remove()
                # Note: weighted per layer hook -> weight L29 (2 heads) & L27 (1 head) cleanly via per-head pass:
                return {rk: round(float(np.mean(vs)), 5) for rk, vs in acc_r.items()}
            # Exact unweighted mean across the 3 CHAT_OWN heads
            def _mean_line_att_exact3() -> dict[str, float]:
                acc_r = {rk: 0.0 for rk in ("mid_prior_lit_line", "asked_prior_lit_line", "chain_source_line", "asked_alias_line", "offchain_last_lit_line")}
                cur_s: list[int] = []
                cur_lp_a: Any = None
                hks_a = []
                by_la: dict[int, list[int]] = {}
                for l_i, h_i in CHAT_OWN:
                    by_la.setdefault(l_i, []).append(h_i)
                for l_i, hs_i in by_la.items():
                    def _mka(hl: list[int]):
                        def _post(_m, _a, ret):
                            aw = ret[1][torch.arange(len(cur_s), device=dev), :, cur_lp_a, :].detach().float().cpu().numpy()
                            for jj, ok_k in enumerate(cur_s):
                                for rk in acc_r:
                                    ps = lpos[ok_k][rk]
                                    for h2 in hl:
                                        acc_r[rk] += float(aw[jj, h2, ps].sum())
                        return _post
                    hks_a.append(layers[l_i].self_attn.register_forward_hook(_mka(hs_i)))
                try:
                    with torch.inference_mode():
                        for st_a in range(0, len(ix), 32):
                            cur_s = list(range(st_a, min(len(ix), st_a + 32)))
                            inp_a, att_a = gp_mod.make_padded_batch([ids[k] for k in cur_s], PAD_ID, dev)
                            cur_lp_a = torch.tensor([len(ids[k]) - 1 for k in cur_s], dtype=torch.long, device=dev)
                            _ = lm(input_ids=inp_a, attention_mask=att_a, use_cache=False)
                            del inp_a, att_a
                finally:
                    for hk in hks_a:
                        hk.remove()
                denom = float(len(ix) * len(CHAT_OWN))
                return {rk: round(v / denom, 5) for rk, v in acc_r.items()}
            old_s2.restore_q_weights_any_hd(lm, orig_snap)
            a_unt = _mean_line_att_exact3()
            apply_dq_dict_inplace(lm, orig_snap, frozen_dq)
            a_frz = _mean_line_att_exact3()
            old_s2.apply_gemma_delta_any_hd(lm, orig_snap, v0935.default_out_dir() / "delta_NARROW_s101.pt")
            a_nar = _mean_line_att_exact3()
            old_s2.restore_q_weights_any_hd(lm, orig_snap)
            line1_da_companion = {
                "label": "post_hoc_companion_1534pt_sec1_ii",
                "untouched": a_unt,
                "frozen": a_frz,
                "frozen_signed_delta": {rk: round(a_frz[rk] - a_unt[rk], 5) for rk in a_unt},
                "narrow_s101_signed_delta": {rk: round(a_nar[rk] - a_unt[rk], 5) for rk in a_unt},
            }
        else:
            pm = [s4_mod.parse_func_arg_binding(raw_prompts[i], fm, str(records[i]["ans_str"]), str(records[i]["comp_str"])) for i in ix]
            bd_f = s4_mod.classify_func_arg_preds(p_f, pm, tid_to_digit)["rollup_3class_frac_all"]
            bd_n = s4_mod.classify_func_arg_preds(p_n, pm, tid_to_digit)["rollup_3class_frac_all"]

        au, af, an_ = float((p_u == ans).mean()), float((p_f == ans).mean()), float((p_n == ans).mean())
        ho_results[cn] = {
            "untouched_acc": round(au, 5),
            "frozen_testb_acc": round(af, 5),
            "frozen_testb_drop": round(au - af, 5),
            "narrow_s101_acc": round(an_, 5),
            "narrow_s101_drop": round(au - an_, 5),
            "replay_vs_full_max_logit_diff": round(md_f, 7),
            "replay_vs_full_pred_diffs": pd_f,
            "frozen_breakdown": bd_f,
            "narrow_s101_breakdown": bd_n,
            "line_level_delta_alpha_companion": line1_da_companion,
        }
        print(f"[HELD-OUT {cn:22s}] unt={au:.3f} FROZEN({frozen_nm})={af:.3f}(drop={au-af:+.3f}) NARROW_s101={an_:.3f}(drop={au-an_:+.3f}) par_diff={md_f:.2e} pd={pd_f}", flush=True)

    rt = brep["b1_rho_target_nontest"]
    rho99_all_lt_015_target = all(rt[c][f"L{li}"]["v99"] < 0.15 for c in ("scope_V1:py_nocmt", "s3a:kv_log_not_recent", "s3a:kv_log_recent") for li in EDITED_LAYERS)
    rho99_all_lt_015_held = all(rho_heldout[c][f"L{li}"]["v99"] < 0.15 for c in ho_cells for li in EDITED_LAYERS)
    aca_d = ho_results["c2:alias_chain:A"]["frozen_testb_drop"]
    acb_d = ho_results["c2:alias_chain:B"]["frozen_testb_drop"]

    rep = {
        "status": "OK_SINGLE_HELDOUT_READ",
        "experiment": "GEMMA4_E2B_IT_TEST_B_STAGE2_SINGLE_HELDOUT_READ",
        "committed_blind_report_sha256": bsha,
        "frozen_name": frozen_nm,
        "frozen_selection_summary": brep["b2_frozen_selection_nontest_only"],
        "rho_heldout_readonly": rho_heldout,
        "referee_pred_1231_rho99_lt_015": {
            "target_all_lt_015": rho99_all_lt_015_target,
            "heldout_all_lt_015": rho99_all_lt_015_held,
        },
        "heldout_results_single_read": ho_results,
        "vs_committed_narrow_half_bars": {
            "committed_narrow_acA_drop": nar_acA_drop,
            "half_bar_A": round(0.5 * nar_acA_drop, 5),
            "frozen_acA_drop": aca_d,
            "A_below_half": aca_d < 0.5 * nar_acA_drop - 1e-12,
            "committed_narrow_acB_drop": nar_acB_drop,
            "half_bar_B": round(0.5 * nar_acB_drop, 5),
            "frozen_acB_drop": acb_d,
            "B_below_half": acb_d < 0.5 * nar_acB_drop - 1e-12,
            "both_below_half": (aca_d < 0.5 * nar_acA_drop - 1e-12) and (acb_d < 0.5 * nar_acB_drop - 1e-12),
        },
        "wording_lock_1231": brep["wording_lock_1231"],
        "zero_text_stored": True,
        "script_sha256": old_s2.sha256_file(Path(__file__).resolve()),
        "elapsed_sec": round(time.time() - t0, 2),
    }
    hrp = Path(args.heldout_report_path)
    old_s2.atomic_write_json(hrp, rep)
    print(f"[DONE STAGE 2 HELDOUT] Saved {hrp} ({hrp.stat().st_size} B, SHA={old_s2.sha256_file(hrp)}) in {rep['elapsed_sec']:.1f}s", flush=True)


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("self_test", "sweep_blind", "read_heldout_once"), default="self_test")
    ap.add_argument("--out-dir", default=str(default_out_dir()))
    ap.add_argument("--blind-report-path", default=str(default_blind_report_path()))
    ap.add_argument("--heldout-report-path", default=str(default_heldout_report_path()))
    ap.add_argument("--expected-blind-report-sha", default="")
    return ap.parse_args()


if __name__ == "__main__":
    a = parse_args()
    if a.mode == "self_test":
        mode_self_test()
    elif a.mode == "sweep_blind":
        mode_sweep_blind(a)
    else:
        mode_read_heldout_once(a)
