#!/usr/bin/env python3
"""AUTHOR'S NOTE 2026-12-09 06:55 PT — Item KD:
Where does the W2 drift leak come from? (forward-only, zero training, 6 UNION6 heads).

Exploratory open-book chat-model curvature diagnostic on
google/gemma-4-E2B-it@4adf15748de9e1a0097b6274cee9c15836c41c37
(TF32 disabled, IEEE fp32 post-softcap logits, zero paper/ diffs, zero raw text stored).

Motivation:
  From W@500 to W2@1000 the stored K-FAC penalty stayed flat (4.4288e-5 -> 4.4158e-5, 0.997x)
  while delta_l2 grew (4.55 -> 6.18) and fp32 chat50 KL doubled (3.8793e-5 -> 7.7639e-5, 2.001x).

Scale convention:
  Stored K-FAC penalty `final_fisher_pen_all` (`tb_mod.fisher_quad_penalty`) equals
    sum_{h in UNION6} 0.5 * Tr(dW_h^T G_h dW_h A_l),
  which ALREADY carries the 0.5 factor on the KL quadratic scale 0.5 * Delta^T F Delta.
  Every rung R0..R5 is reported on this exact 0.5 * Delta^T F Delta / KL scale so that
  rung / true_chat50_KL ~ 1.0 when exact. No rung reads chat50 items.

Saved deltas scored (3 seeds each, Q-row-only asserted, UNION6 = 3,932,160 params):
  - U6B@500  (UNION6_BROAD@500,  s101..s103)
  - W@500    (UNION6_VARIED_W@500, s101..s103)
  - W2@500   (W2_1000STEPS@500,  s101..s103)
  - W2@1000  (W2_1000STEPS@1000, s101..s103)

Ladder (same 6 UNION6 heads; no rung reads chat50 items):
  - R0: stored K-FAC 93e324f1 on its exact mixture (WT2 1,024 + chat 1,024 + X_struct 1,120 = 3,168 pos),
        plus separate WT2, chat, and X_struct parts (and their weighted sum).
  - R1: EK-FAC in the step-0 eigenbasis (from 93e324f1) on the exact R0 mixture and parts
        (+ M=8 variance-check companion).
  - R2: exact Fisher quadratic at theta_0 on the exact R0 mixture and parts (IEEE fp32, post-softcap=30.0):
        R2a = sum of the 6 single-head exact quadratics;
        R2b = joint 6-head exact quadratic.
        Method: exact forward-mode AD JVP (`torch.autograd.forward_ad`), cross-checked live against
        reverse-mode VJP and fp32 centered finite differences (e = 1e-3, 5e-4).
  - R3: exact joint Fisher quadratic at theta_0 (R2b JVP method, 0.5 scale) on a FRESH chat-style pool
        (100 OASST2 prompts from chat_held_prompts.jsonl, >= 2,048 reply positions, strictly disjoint from
        chat50, R0 penalty pool, X_struct, eval items, BROAD_9600, VARIED_9600, and Item V).
  - R4: true fp32 KL(p_0 || p_edit) with the full delta applied on that exact same fresh chat pool.
  - R5 (report-only oracle ceiling): K-FAC rebuilt at theta_{W@500} (s101..s103) on the R0 mixture,
        applied to the full delta from theta_0; reports both F(theta_{W@500}) and path average
        0.5 F_0 + 0.5 F(theta_{W@500}).
  - Report-only extras: temperature-cushion proxies (T = 1.5, 2.0 on R2b/R3/R4) and lookahead/secant
        curvature proxy on Delta_secant = Delta(W2@1000) - Delta(W2@500).

Official label (unrounded 3-seed means on full R0 mixture):
  - KD_STEP0_FIX_EXISTS: any step-0 rung (R1, R2a, or R2b) reaches W2@1000 / W@500 >= 1.50x.

Blind referee predictions (verbatim from AUTHOR'S NOTE 2026-12-09 06:55 PT):
  - KD-P1 (low confidence): KD_STEP0_FIX_EXISTS, via R2 (exact Fisher, same mixture).
  - KD-P2 (low confidence): R1 (EK-FAC) alone stays below 1.50x.
"""
from __future__ import annotations

import argparse
from collections import UserDict
import copy
import gc
import json
import math
import os
import platform
import re
import sys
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
import run_exploratory_gemma4_e2b_it_audit_b_and_item_v_cuda as abv_mod  # noqa: E402
import run_exploratory_gemma4_e2b_it_g1_find_cuda as g1_mod  # noqa: E402
import run_exploratory_gemma4_e2b_it_g2_step0_loop_cuda as s0_mod  # noqa: E402
import run_exploratory_gemma4_e2b_it_g2_step1_stack_cuda as g2s1_mod  # noqa: E402
import run_exploratory_gemma4_e2b_it_g2_step2_train_cuda as old_s2  # noqa: E402
import run_exploratory_gemma4_e2b_it_g2_step2_v0935_cuda as v0935  # noqa: E402
import run_exploratory_gemma4_e2b_it_item_m_swap3_spec4_cuda as itm_mod  # noqa: E402
import run_exploratory_gemma4_e2b_it_item_w_varied_surface_cuda as iw_mod  # noqa: E402
import run_exploratory_gemma4_e2b_it_shead_d0_curvature_cuda as sd0_mod  # noqa: E402
import run_exploratory_gemma4_e2b_it_shead_followups_cuda as fu_mod  # noqa: E402
import run_exploratory_gemma4_e2b_it_testb_replay_fisher_cuda as tb_mod  # noqa: E402
import run_exploratory_gemma4_e2b_it_testd_d0_curvature_cuda as d0_mod  # noqa: E402
import run_exploratory_gemma4_e2b_repair_pilot_cuda as gp_mod  # noqa: E402

REV_E2B_IT = g1_mod.REV_E2B_IT
EXPECTED_REV_E2B_IT = "4adf15748de9e1a0097b6274cee9c15836c41c37"
BOS_ID = int(g1_mod.BOS_ID)
PAD_ID = int(g1_mod.PAD_ID)
START_LAYER = 15
EVAL_SCHEMA_VERSION = "gemma4_e2b_it_item_kd_drift_leak_v1_0655pt"

SEEDS_3: tuple[int, int, int] = (101, 102, 103)
UNION6: tuple[tuple[int, int], ...] = iw_mod.UNION6  # ((24,7),(24,3),(15,1),(29,1),(27,7),(29,5))
UNION6_LAYERS: tuple[int, ...] = (15, 24, 27, 29)
EXPECTED_HEAD_DIMS_U6: dict[int, int] = {15: 256, 24: 512, 27: 256, 29: 512}
EXPECTED_U6B_PARAMS = 3_932_160
N_Q_HEADS = int(tb_mod.N_Q_HEADS)
BUILDS_4: tuple[str, ...] = ("U6B@500", "W@500", "W2@500", "W2@1000")
R0_PARTS: tuple[str, ...] = ("wt2", "chat", "xstruct")
EXPECTED_R0_POS_COUNTS: dict[str, int] = {"wt2": 1024, "chat": 1024, "xstruct": 1120}
EXPECTED_R0_TOTAL_POS = 3168

# Reused exact R0 MC seed (20262641) + fresh unused KD seeds (Y=20262891..93, BR reserved 20262894..99)
SEED_R0_KFAC_MC = int(fu_mod.SEED_SH_KFAC_MC)  # 20262641
R0_MC_SAMPLES = int(fu_mod.MC_SAMPLES)         # 2
SEED_KD_R1_M8 = 20262900
KD_R1_M8_SAMPLES = 8
SEED_KD_VJP_CHECK = 20262901

FRESH_CHAT_MIN_POS = 2048
FRESH_CHAT_MAX_NEW = int(g2s1_mod.CHAT_COST_MAX_NEW)  # 48 (matches chat50 gen horizon)
FRESH_CHAT_KL_TOKS = int(g2s1_mod.CHAT_COST_KL_TOKS)  # 32 (matches chat50 KL horizon)
FD_EPS_PAIR: tuple[float, float] = (1e-3, 5e-4)
FD_REL_TOL = 1e-3
TEMPS_PROXY: tuple[float, ...] = (1.0, 1.5, 2.0)
LABEL_RATIO_BAR = 1.50

# Pinned immutable upstream SHAs
EXPECTED_EXT_KFAC_SHA = iw_mod.EXPECTED_EXT_KFAC_SHA
EXPECTED_CHAT_HELD_PROMPTS_SHA = "a69ca201b5b5dfedd9356843911f186dcf0324dfa777b00ceded2aa712b1b96e"
EXPECTED_U6B_REP_SHA = "0ad7ba2824814cd2f7ead46f66c2fa03ebb67687527959117f06d00b95527fba"
EXPECTED_W_REP_SHA = "6b63e9d16bae59236e7346b9801d6d9a184a64408bdeba0aaa813e718d48430a"
EXPECTED_W2_REP_SHA = "dadfd689dc323cfe52b45eae8f12e51dd8a4fb959904e3a2ee6d93bd58426680"

EXPECTED_DELTA_SHAS: dict[str, dict[int, str]] = {
    "U6B@500": {
        101: "ed64a240656e27cbe6263c73d8105cad037a202b476a9323f29c586f461084dd",
        102: "5f18ca2da55b63255b03e5d78ebb117b21e2cfbe0be290ac887bc48fa63d3d3a",
        103: "9ff79b161f6ac43277146bdc9bb41447ce85193cc30678c164496cd4a1776edc",
    },
    "W@500": {
        101: "ae74e3f6f823f10b0bb69cacbcde086119e089241b5081057e81dc265e577272",
        102: "0ad066021c0027686c14d5873ead2f6dcda29ac7cff36ad8c28afe43f7e14a12",
        103: "1800d1fbb01865fed5c6bafd81af8f50aaf34cb7da0e4896b91c4529d3bb84b9",
    },
    "W2@500": {
        101: "fd51cf6e51c8b30aab4e521d20f7af7c3b78d52b7c8ae6ea9a1c1299ef08e2c0",
        102: "22d0ca1bdc1299284ab400804c1b3e7903eb441bbdff58bd797672a46052089c",
        103: "ece014551b48c4bf71cb2dde2e61968026f012bbea80278f593a31a008b4b732",
    },
    "W2@1000": {
        101: "226a97dcc7295d35ac7a69edc481eaf7345b888c7fc0d52e0a5f9c7e54908b04",
        102: "28200d1208d61649281c757decf1c452ff0ca913e7ca82ad9cd49abe7a212572",
        103: "3905134196db162fd2e3bb1064d1585b800f07c9fe677761e093086aa79263b0",
    },
}


def default_report_path() -> Path:
    return SCRIPT_DIR.parent / "v4_reasoning_unlock" / "exploratory_gemma4_e2b_it_item_kd_drift_leak_report.json"


def default_chat_held_prompts_path() -> Path:
    # bench/archetypes/fluent/mid/chat_held_prompts.jsonl
    return SCRIPT_DIR.parents[2] / "fluent" / "mid" / "chat_held_prompts.jsonl"


def _ck_root() -> Path:
    return Path.home() / "systemone" / "saved_livesync_ckpts"


def _delta_paths_all() -> dict[str, dict[int, Path]]:
    ck = _ck_root()
    return {
        "U6B@500": {s: ck / f"gemma4_e2b_it_union6_broad/delta_UNION6_BROAD_s{s}.pt" for s in SEEDS_3},
        "W@500": {s: ck / f"gemma4_e2b_it_item_w_varied_surface/delta_UNION6_VARIED_W_s{s}.pt" for s in SEEDS_3},
        "W2@500": {s: ck / f"gemma4_e2b_it_item_w2_1000steps/delta_UNION6_VARIED_W2_s{s}_step500.pt" for s in SEEDS_3},
        "W2@1000": {s: ck / f"gemma4_e2b_it_item_w2_1000steps/delta_UNION6_VARIED_W2_s{s}.pt" for s in SEEDS_3},
    }


def _words_norm(text: str) -> list[str]:
    return re.findall(r"[a-z0-9']+", text.lower().replace("\u2019", "'"))


def _ngrams_k(text: str, k: int = 12) -> set[tuple[str, ...]]:
    ws = _words_norm(text)
    if len(ws) < k:
        return set()
    return {tuple(ws[i : i + k]) for i in range(len(ws) - k + 1)}


def _load_and_verify_kd_inputs() -> dict[str, Any]:
    import torch

    v4 = SCRIPT_DIR.parent / "v4_reasoning_unlock"
    u6_p = v4 / "exploratory_gemma4_e2b_it_union6_broad_report.json"
    w_p = v4 / "exploratory_gemma4_e2b_it_item_w_varied_surface_report.json"
    w2_p = v4 / "exploratory_gemma4_e2b_it_item_w2_1000steps_report.json"
    assert old_s2.sha256_file(u6_p) == EXPECTED_U6B_REP_SHA
    assert old_s2.sha256_file(w_p) == EXPECTED_W_REP_SHA
    assert old_s2.sha256_file(w2_p) == EXPECTED_W2_REP_SHA
    u6_rep = json.loads(u6_p.read_text(encoding="utf-8"))
    w_rep = json.loads(w_p.read_text(encoding="utf-8"))
    w2_rep = json.loads(w2_p.read_text(encoding="utf-8"))

    ext_kp = fu_mod.default_ext_kfac_path()
    assert ext_kp.is_file() and old_s2.sha256_file(ext_kp) == EXPECTED_EXT_KFAC_SHA
    ck = torch.load(ext_kp, map_location="cpu", weights_only=True)
    kfac_meta = json.loads(str(ck["meta_json"]))
    assert int(kfac_meta["n_pos_A"]) == EXPECTED_R0_TOTAL_POS
    assert int(kfac_meta["n_guard_used"]) == EXPECTED_R0_POS_COUNTS["xstruct"]
    assert int(kfac_meta["seed"]) == SEED_R0_KFAC_MC and int(kfac_meta["mc_samples"]) == R0_MC_SAMPLES

    A0_f64 = {li: 0.5 * (ck["A_all"][str(li)].double() + ck["A_all"][str(li)].double().t()) for li in UNION6_LAYERS}
    G0_f64 = {
        (l, h): 0.5 * (ck["G_all"][f"{l}:{h}"].double() + ck["G_all"][f"{l}:{h}"].double().t())
        for l, h in UNION6
    }
    del ck

    # Eigendecompose step-0 K-FAC factors in fp64 (PSD check + exact step-0 eigenbasis for R1 EK-FAC)
    Q_A: dict[int, Any] = {}
    lam_A: dict[int, Any] = {}
    Q_G: dict[tuple[int, int], Any] = {}
    lam_G: dict[tuple[int, int], Any] = {}
    psd_audit: dict[str, Any] = {"A": {}, "G": {}}
    for li, a in A0_f64.items():
        assert tuple(a.shape) == (1536, 1536) and torch.isfinite(a).all().item()
        ev, q = torch.linalg.eigh(a)
        emin, emax = float(ev[0].item()), float(ev[-1].item())
        assert emax > 0.0 and emin >= -1e-6 * emax, (li, emin, emax)
        Q_A[li] = q
        lam_A[li] = ev
        psd_audit["A"][f"L{li}"] = {"min_eig": float(f"{emin:.4e}"), "max_eig": float(f"{emax:.4e}"), "trace": round(float(ev.sum().item()), 6)}
    for (l, h), g in G0_f64.items():
        hd = EXPECTED_HEAD_DIMS_U6[l]
        assert tuple(g.shape) == (hd, hd) and torch.isfinite(g).all().item()
        ev, q = torch.linalg.eigh(g)
        emin, emax = float(ev[0].item()), float(ev[-1].item())
        assert emax > 0.0 and emin >= -1e-6 * emax, ((l, h), emin, emax)
        Q_G[(l, h)] = q
        lam_G[(l, h)] = ev
        psd_audit["G"][f"L{l}H{h}"] = {"min_eig": float(f"{emin:.4e}"), "max_eig": float(f"{emax:.4e}"), "trace": round(float(ev.sum().item()), 6)}

    # Load and Q-row-verify all 12 saved deltas
    dpaths = _delta_paths_all()
    deltas: dict[str, dict[int, dict[tuple[int, int], Any]]] = {b: {} for b in BUILDS_4}
    delta_l2s: dict[str, dict[int, float]] = {b: {} for b in BUILDS_4}
    for b in BUILDS_4:
        for s in SEEDS_3:
            dp = dpaths[b][s]
            assert dp.is_file() and old_s2.sha256_file(dp) == EXPECTED_DELTA_SHAS[b][s], (b, s, dp)
            itm_mod.assert_q_row_only(dp, UNION6, EXPECTED_U6B_PARAMS)
            dq, _, _ = d0_mod.load_delta_dq(dp)
            assert set(dq.keys()) == set(UNION6)
            dq_f64 = {lh: dq[lh].detach().to(torch.float64).cpu().clone() for lh in UNION6}
            deltas[b][s] = dq_f64
            delta_l2s[b][s] = float(math.sqrt(sum(float(v.pow(2).sum().item()) for v in dq_f64.values())))

    # Committed true fp32 chat50 KL & committed stored fpen per build/seed (NO chat50 GPU reads!)
    chat50_true: dict[str, list[float]] = {
        "U6B@500": [float(x) for x in u6_rep["chat50_fp32_l15_tail_primary"]["step_500_kl_seeds"]],
        "W@500": [float(x) for x in w_rep["chat50_fp32_l15_tail_primary"]["step_500_kl_seeds"]],
        "W2@500": [float(x) for x in w2_rep["step_500_eval"]["chat50_fp32"]["kl_seeds"]],
        "W2@1000": [float(x) for x in w2_rep["step_1000_eval"]["chat50_fp32"]["kl_seeds"]],
    }
    committed_fpen: dict[str, list[float]] = {
        "U6B@500": [float(x) for x in u6_rep["step_500_group_summary"]["fisher_pen_all_seeds"]],
        "W@500": [float(x) for x in w_rep["step_500_group_summary"]["fisher_pen_all_seeds"]],
        "W2@500": [float(x) for x in w2_rep["step_500_eval"]["group_summary"]["fisher_pen_all_seeds"]],
        "W2@1000": [float(x) for x in w2_rep["step_1000_eval"]["group_summary"]["fisher_pen_all_seeds"]],
    }
    for b in BUILDS_4:
        assert len(chat50_true[b]) == 3 and all(math.isfinite(x) and x > 0.0 for x in chat50_true[b])
        assert len(committed_fpen[b]) == 3 and all(math.isfinite(x) and x > 0.0 for x in committed_fpen[b])

    chp_p = default_chat_held_prompts_path()
    assert chp_p.is_file() and old_s2.sha256_file(chp_p) == EXPECTED_CHAT_HELD_PROMPTS_SHA

    return {
        "ext_kp": ext_kp,
        "kfac_meta": kfac_meta,
        "A0_f64": A0_f64,
        "G0_f64": G0_f64,
        "Q_A": Q_A,
        "lam_A": lam_A,
        "Q_G": Q_G,
        "lam_G": lam_G,
        "psd_audit": psd_audit,
        "dpaths": dpaths,
        "deltas": deltas,
        "delta_l2s": delta_l2s,
        "chat50_true": chat50_true,
        "committed_fpen": committed_fpen,
        "chp_path": chp_p,
    }


def eval_kfac_quad_union6(
    dq: dict[tuple[int, int], Any],
    A_map: dict[int, Any],
    G_map: dict[tuple[int, int], Any],
) -> tuple[float, dict[str, float]]:
    """Exact 0.5 * sum_{h in UNION6} Tr(dW_h^T G_h dW_h A_l) in fp64 (KL quadratic scale)."""
    import torch

    tot = 0.0
    per_h: dict[str, float] = {}
    for l, h in UNION6:
        dw = dq[(l, h)].to(torch.float64)
        a = A_map[l].to(torch.float64)
        g = G_map[(l, h)].to(torch.float64)
        v = float((0.5 * ((g @ dw) * (dw @ a)).sum()).item())
        assert math.isfinite(v) and v >= -1e-15, ((l, h), v)
        v = max(0.0, v)
        per_h[f"L{l}H{h}"] = v
        tot += v
    return tot, per_h


def eval_ekfac_quad_union6(
    dq: dict[tuple[int, int], Any],
    Q_A: dict[int, Any],
    Q_G: dict[tuple[int, int], Any],
    S_map: dict[tuple[int, int], Any],
) -> tuple[float, dict[str, float]]:
    """Exact EK-FAC 0.5 * sum_{h in UNION6} sum_{a,b} S_{h,ab} * (Q_G^T dW_h Q_A)_{ab}^2 in fp64."""
    import torch

    tot = 0.0
    per_h: dict[str, float] = {}
    for l, h in UNION6:
        dw = dq[(l, h)].to(torch.float64)
        dw_rot = Q_G[(l, h)].t() @ dw @ Q_A[l]
        v = float((0.5 * (dw_rot.square() * S_map[(l, h)].to(torch.float64)).sum()).item())
        assert math.isfinite(v) and v >= -1e-15, ((l, h), v)
        v = max(0.0, v)
        per_h[f"L{l}H{h}"] = v
        tot += v
    return tot, per_h


def build_fresh_chat_prompts_and_audit(
    chp_path: Path,
    gtok: Any,
    chat50_reqs: list[str],
    r0_chat_ids: list[list[int]],
    r0_wt2_ids: list[list[int]],
    xs_ids: list[list[int]],
    eval_raw: list[str],
    v_items: list[dict[str, Any]],
    broad_raw: list[str],
    varied_raw: list[str],
) -> tuple[list[list[int]], dict[str, Any]]:
    """Load 100 OASST2 chat_held_prompts, format w/ chat template (enable_thinking=False), assert strict disjointness."""
    rows = [json.loads(ln) for ln in chp_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(rows) == 100, len(rows)

    forbid_exact: dict[str, set[str]] = {
        "chat50": {s.strip().lower() for s in chat50_reqs},
        "r0_chat_pool": {gtok.decode(x[1:], skip_special_tokens=False).strip().lower() for x in r0_chat_ids},
        "r0_wt2_pool": {gtok.decode(x[1:], skip_special_tokens=False).strip().lower() for x in r0_wt2_ids},
        "xstruct_14cell": {gtok.decode(x[1:], skip_special_tokens=False).strip().lower() for x in xs_ids},
        "eval_synthetic": {s.strip().lower() for s in eval_raw},
        "item_v": {str(it["raw_prompt"]).strip().lower() for it in v_items},
        "broad_9600": {s.strip().lower() for s in broad_raw},
        "varied_w_9600": {s.strip().lower() for s in varied_raw},
    }
    r0_id_tuples = {tuple(int(t) for t in x) for x in (r0_chat_ids + r0_wt2_ids + xs_ids)}
    forbid_12g: dict[str, set[tuple[str, ...]]] = {}
    for nm, sset in forbid_exact.items():
        gset: set[tuple[str, ...]] = set()
        for txt in sset:
            gset.update(_ngrams_k(txt, 12))
        forbid_12g[nm] = gset

    prompt_ids: list[list[int]] = []
    seen_u: set[str] = set()
    exact_ov = {k: 0 for k in forbid_exact}
    ng12_ov = {k: 0 for k in forbid_exact}
    tok_id_ov = 0
    for r in rows:
        u = str(r["user"]).strip()
        ul = u.lower()
        assert ul not in seen_u and len(u) >= 8
        seen_u.add(ul)
        ut = str(gtok.apply_chat_template([{"role": "user", "content": u}], tokenize=False, add_generation_prompt=True, enable_thinking=False))
        ids = [int(t) for t in gtok.encode(ut, add_special_tokens=False)]
        assert len(ids) >= 8 and ids[0] == BOS_ID and ids[1] != BOS_ID
        if tuple(ids) in r0_id_tuples:
            tok_id_ov += 1
        tpl_norm = gtok.decode(ids[1:], skip_special_tokens=False).strip().lower()
        ug = _ngrams_k(u, 12)
        for nm in forbid_exact:
            if ul in forbid_exact[nm] or tpl_norm in forbid_exact[nm]:
                exact_ov[nm] += 1
            if ug and (ug & forbid_12g[nm]):
                ng12_ov[nm] += 1
        prompt_ids.append(ids)

    assert tok_id_ov == 0, f"Fresh chat token-ID overlap with R0 pool: {tok_id_ov}"
    assert all(v == 0 for v in exact_ov.values()), f"Fresh chat exact overlap: {exact_ov}"
    assert all(v == 0 for v in ng12_ov.values()), f"Fresh chat 12-gram overlap: {ng12_ov}"

    lens = [len(x) for x in prompt_ids]
    audit = {
        "source_file": "bench/archetypes/fluent/mid/chat_held_prompts.jsonl",
        "source_file_sha256": old_s2.sha256_file(chp_path),
        "n_prompts": len(prompt_ids),
        "prompt_ids_sha256": v0935.sha256_id_lists(prompt_ids),
        "prompt_tok_len_min": int(min(lens)),
        "prompt_tok_len_median": int(sorted(lens)[len(lens) // 2]),
        "prompt_tok_len_max": int(max(lens)),
        "token_id_overlap_with_r0": tok_id_ov,
        "exact_overlap_counts": exact_ov,
        "ngram12_overlap_counts": ng12_ov,
    }
    return prompt_ids, audit


def _summarize_rung(
    vals_by_build: dict[str, list[float]],
    chat50_true: dict[str, list[float]],
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Standard per-rung readout: per-build seeds/mean, rung/true_chat50_KL, W2@1000/W@500 ratio."""
    out_builds: dict[str, Any] = {}
    means: dict[str, float] = {}
    for b in BUILDS_4:
        vs = [float(x) for x in vals_by_build[b]]
        assert len(vs) == 3 and all(math.isfinite(x) and x >= 0.0 for x in vs), (b, vs)
        m = float(np.mean(vs))
        c50_m = float(np.mean(chat50_true[b]))
        r_vs_c50_seeds = [vs[i] / chat50_true[b][i] for i in range(3)]
        means[b] = m
        out_builds[b] = {
            "seeds": [float(f"{x:.8e}") for x in vs],
            "seeds_unrounded": vs,
            "mean": float(f"{m:.8e}"),
            "mean_unrounded": m,
            "ratio_to_true_chat50_kl": round(m / c50_m, 6),
            "ratio_to_true_chat50_kl_unrounded": m / c50_m,
            "ratio_to_true_chat50_kl_seeds": [round(x, 6) for x in r_vs_c50_seeds],
        }
    w500_m = means["W@500"]
    w2_1000_m = means["W2@1000"]
    assert w500_m > 0.0, ("W@500 mean must be > 0", w500_m)
    ratio_means = w2_1000_m / w500_m
    seed_ratios = [vals_by_build["W2@1000"][i] / vals_by_build["W@500"][i] for i in range(3)]
    true_ratio = float(np.mean(chat50_true["W2@1000"])) / float(np.mean(chat50_true["W@500"]))
    mean_seed_rat = float(np.mean(seed_ratios))
    res: dict[str, Any] = {
        "ratio_w2_1000_over_w_500": round(ratio_means, 6),
        "ratio_w2_1000_over_w_500_unrounded": ratio_means,
        "ratio_w2_1000_over_w_500_seeds": [round(x, 6) for x in seed_ratios],
        "mean_of_seed_ratios": round(mean_seed_rat, 6),
        "mean_of_seed_ratios_unrounded": mean_seed_rat,
        "true_chat50_ratio_w2_1000_over_w_500": round(true_ratio, 6),
        "fraction_of_true_ratio": round(ratio_means / true_ratio, 6),
        "builds": out_builds,
    }
    if extra:
        res.update(extra)
    return res


def classify_item_kd_and_score_referee(
    *,
    ratio_r1: float,
    ratio_r2a: float,
    ratio_r2b: float,
    r1_mean_seed_ratio: float | None = None,
    r2a_mean_seed_ratio: float | None = None,
    r2b_mean_seed_ratio: float | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Exact 2026-12-09 06:55 PT Item KD label & verbatim blind referee scorecard (KD-P1, KD-P2)."""
    for nm, val in (("R1", ratio_r1), ("R2a", ratio_r2a), ("R2b", ratio_r2b)):
        assert math.isfinite(float(val)) and float(val) >= 0.0, (nm, val)

    r1_ge = bool(float(ratio_r1) >= LABEL_RATIO_BAR)
    r2a_ge = bool(float(ratio_r2a) >= LABEL_RATIO_BAR)
    r2b_ge = bool(float(ratio_r2b) >= LABEL_RATIO_BAR)
    step0_fix = bool(r1_ge or r2a_ge or r2b_ge)
    r2_ge = bool(r2a_ge or r2b_ge)

    passing_rungs = [k for k, ok in (("R1", r1_ge), ("R2a", r2a_ge), ("R2b", r2b_ge)) if ok]
    agree_seed_mean = True
    if r1_mean_seed_ratio is not None and r2a_mean_seed_ratio is not None and r2b_mean_seed_ratio is not None:
        agree_seed_mean = (
            (bool(r1_mean_seed_ratio >= LABEL_RATIO_BAR) == r1_ge)
            and (bool(r2a_mean_seed_ratio >= LABEL_RATIO_BAR) == r2a_ge)
            and (bool(r2b_mean_seed_ratio >= LABEL_RATIO_BAR) == r2b_ge)
        )

    labels = {
        "KD_STEP0_FIX_EXISTS": step0_fix,
        "bar": LABEL_RATIO_BAR,
        "step0_rungs_full_r0_mixture": {
            "R1_ekfac_ratio": round(float(ratio_r1), 6),
            "R1_ekfac_ratio_unrounded": float(ratio_r1),
            "R1_ekfac_ge_1p50": r1_ge,
            "R2a_single_head_exact_ratio": round(float(ratio_r2a), 6),
            "R2a_single_head_exact_ratio_unrounded": float(ratio_r2a),
            "R2a_single_head_exact_ge_1p50": r2a_ge,
            "R2b_joint_exact_ratio": round(float(ratio_r2b), 6),
            "R2b_joint_exact_ratio_unrounded": float(ratio_r2b),
            "R2b_joint_exact_ge_1p50": r2b_ge,
        },
        "passing_step0_rungs": passing_rungs,
        "ratio_of_means_vs_mean_of_seed_ratios_agree": agree_seed_mean,
    }

    p1_hit = bool(step0_fix and r2_ge)
    p2_hit = bool(not r1_ge)
    hits = int(p1_hit) + int(p2_hit)
    referee = {
        "status": "BLIND_BEFORE_PREREG_AND_RUN",
        "authority": "AUTHOR'S NOTE 2026-12-09 06:55 PT Item KD",
        "hits": hits,
        "scored": 2,
        "score_str": f"{hits}/2",
        "checks": {
            "KD-P1": {
                "verbatim": "KD-P1 (low confidence): KD_STEP0_FIX_EXISTS, via R2 (exact Fisher, same mixture).",
                "confidence": "low",
                "match": p1_hit,
                "status": "HIT" if p1_hit else "MISS",
            },
            "KD-P2": {
                "verbatim": "KD-P2 (low confidence): R1 (EK-FAC) alone stays below 1.50x.",
                "confidence": "low",
                "match": p2_hit,
                "status": "HIT" if p2_hit else "MISS",
            },
        },
    }
    return labels, referee


def accumulate_kfac_and_ekfac_by_part(
    lm: Any,
    W_lm: Any,
    softcap: float,
    start_layer: int,
    wt2_blks: list[dict[str, Any]],
    chat_blks: list[dict[str, Any]],
    chat_prompt_lens: list[int],
    guard_cache: dict[str, Any],
    Q_A: dict[int, Any] | None,
    Q_G: dict[tuple[int, int], Any] | None,
    mc_samples: int,
    seed: int,
    dev: Any,
) -> dict[str, Any]:
    """Exact tb_mod.accumulate_true_fisher_kfac draw sequence + per-part (wt2, chat, xstruct) K-FAC & EK-FAC."""
    import torch
    import torch.nn.functional as F

    D = int(lm.config.hidden_size)
    A_part = {p: {li: torch.zeros((D, D), dtype=torch.float64) for li in UNION6_LAYERS} for p in R0_PARTS}
    G_part = {
        p: {(l, h): torch.zeros((EXPECTED_HEAD_DIMS_U6[l], EXPECTED_HEAD_DIMS_U6[l]), dtype=torch.float64) for l, h in UNION6}
        for p in R0_PARTS
    }
    do_ekfac = (Q_A is not None) and (Q_G is not None)
    S_part = (
        {
            p: {(l, h): torch.zeros((EXPECTED_HEAD_DIMS_U6[l], D), dtype=torch.float64) for l, h in UNION6}
            for p in R0_PARTS
        }
        if do_ekfac
        else None
    )
    QA_gpu = {li: Q_A[li].to(device=dev, dtype=torch.float64) for li in UNION6_LAYERS} if do_ekfac else None
    QG_gpu = {lh: Q_G[lh].to(device=dev, dtype=torch.float64) for lh in UNION6} if do_ekfac else None

    pos_cnt = {p: 0 for p in R0_PARTS}
    draw_cnt = {p: 0 for p in R0_PARTS}
    gen = torch.Generator(device=dev).manual_seed(int(seed))

    def _run_sel(part: str, h_seq_fn: Any, sel_b: list[int], sel_p: list[int], is_single: bool) -> None:
        M = len(sel_b)
        if M == 0:
            return
        sb_t = torch.tensor(sel_b, dtype=torch.long, device=dev)
        sp_t = torch.tensor(sel_p, dtype=torch.long, device=dev)
        dq_leaves: dict[int, Any] = {}
        x_caps: dict[int, Any] = {}
        hooks = []
        for li in UNION6_LAYERS:
            def _mk(layer_i: int) -> Any:
                def _post(_mod: Any, args: Any, out: Any) -> Any:
                    if is_single:
                        x_caps[layer_i] = args[0][:, 0, :].detach().to(torch.float64)
                        dl = torch.zeros_like(out, dtype=torch.float32, requires_grad=True)
                        dq_leaves[layer_i] = dl
                        return out + dl.to(out.dtype)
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
                h_last = h_seq_fn()
                hr = h_last if is_single else h_last[sb_t, sp_t, :]
                lg = gp_mod.apply_softcap(F.linear(hr.to(W_lm.dtype), W_lm).float(), softcap)
                with torch.no_grad():
                    p0 = F.softmax(lg, dim=-1)
                    y_samp = torch.multinomial(p0, num_samples=1, generator=gen).squeeze(-1)
                loss = F.cross_entropy(lg, y_samp, reduction="sum")
                loss.backward()
                if mc == 0:
                    for li in UNION6_LAYERS:
                        xc = x_caps[li]
                        A_part[part][li] += (xc.t() @ xc).cpu()
                    pos_cnt[part] += M
                x_proj_sq = (
                    {li: (x_caps[li] @ QA_gpu[li]).square() for li in UNION6_LAYERS}
                    if do_ekfac
                    else None
                )
                for li in UNION6_LAYERS:
                    hd = EXPECTED_HEAD_DIMS_U6[li]
                    g = dq_leaves[li].grad.detach()
                    if is_single:
                        g = g[:, 0, :]
                    g = g.view(M, N_Q_HEADS, hd).to(torch.float64)
                    for l2, h2 in UNION6:
                        if l2 != li:
                            continue
                        gh = g[:, h2, :]
                        G_part[part][(li, h2)] += (gh.t() @ gh).cpu()
                        if do_ekfac:
                            g_proj_sq = (gh @ QG_gpu[(li, h2)]).square()  # [M, hd]
                            S_part[part][(li, h2)] += (g_proj_sq.t() @ x_proj_sq[li]).cpu()
                draw_cnt[part] += M
                del h_last, hr, lg, p0, y_samp, loss, x_proj_sq
        finally:
            for hk in hooks:
                hk.remove()

    # Exact draw order identical to tb_mod.accumulate_true_fisher_kfac: 1. WT2, 2. chat, 3. X_struct
    for blk in wt2_blks:
        sb, sp = [], []
        for j, lj in enumerate(blk["lens"]):
            pts = sorted(set(np.linspace(4, lj - 2, tb_mod.WT2_FISHER_POS_PER, dtype=int).tolist()))
            for pt in pts:
                sb.append(j)
                sp.append(int(pt))
        _run_sel("wt2", lambda b=blk: tb_mod.replay_full_seq_batch(lm, b, start_layer, dev), sb, sp, False)

    c_off = 0
    for blk in chat_blks:
        sb, sp = [], []
        for j, lj in enumerate(blk["lens"]):
            pl = chat_prompt_lens[c_off + j]
            lo, hi_p = max(1, pl - 1), lj - 2
            if hi_p >= lo:
                k_take = min(tb_mod.CHAT_FISHER_POS_PER, hi_p - lo + 1)
                pts = sorted(set(np.linspace(lo, hi_p, k_take, dtype=int).tolist()))
                for pt in pts:
                    sb.append(j)
                    sp.append(int(pt))
        c_off += len(blk["lens"])
        _run_sel("chat", lambda b=blk: tb_mod.replay_full_seq_batch(lm, b, start_layer, dev), sb, sp, False)

    ng = int(guard_cache["n"])
    for st in range(0, ng, 32):
        idxs = list(range(st, min(ng, st + 32)))
        _run_sel("xstruct", lambda ix=idxs: tb_mod.replay_single_token_batch(lm, guard_cache, ix, dev), list(range(len(idxs))), [0] * len(idxs), True)

    assert pos_cnt == EXPECTED_R0_POS_COUNTS, (pos_cnt, EXPECTED_R0_POS_COUNTS)
    tot_pos = sum(pos_cnt.values())
    tot_draws = sum(draw_cnt.values())
    assert tot_pos == EXPECTED_R0_TOTAL_POS and tot_draws == tot_pos * mc_samples

    A_norm: dict[str, dict[int, Any]] = {}
    G_norm: dict[str, dict[tuple[int, int], Any]] = {}
    S_norm: dict[str, dict[tuple[int, int], Any]] | None = {} if do_ekfac else None
    for p in R0_PARTS:
        A_norm[p] = {li: 0.5 * (A_part[p][li] + A_part[p][li].t()) / float(pos_cnt[p]) for li in UNION6_LAYERS}
        G_norm[p] = {lh: 0.5 * (G_part[p][lh] + G_part[p][lh].t()) / float(draw_cnt[p]) for lh in UNION6}
        if do_ekfac:
            S_norm[p] = {lh: S_part[p][lh] / float(draw_cnt[p]) for lh in UNION6}

    A_mix = {
        li: 0.5 * (sum(A_part[p][li] for p in R0_PARTS) + sum(A_part[p][li] for p in R0_PARTS).t()) / float(tot_pos)
        for li in UNION6_LAYERS
    }
    G_mix = {
        lh: 0.5 * (sum(G_part[p][lh] for p in R0_PARTS) + sum(G_part[p][lh] for p in R0_PARTS).t()) / float(tot_draws)
        for lh in UNION6
    }
    S_mix = {lh: sum(S_part[p][lh] for p in R0_PARTS) / float(tot_draws) for lh in UNION6} if do_ekfac else None

    del QA_gpu, QG_gpu
    return {
        "pos_counts": pos_cnt,
        "draw_counts": draw_cnt,
        "weights": {p: pos_cnt[p] / float(tot_pos) for p in R0_PARTS},
        "A_part": A_norm,
        "G_part": G_norm,
        "S_part": S_norm,
        "A_mix": A_mix,
        "G_mix": G_mix,
        "S_mix": S_mix,
    }


def _build_full_layer_tangent_map(dq: dict[tuple[int, int], Any], dev: Any) -> dict[int, Any]:
    """Assemble full q_proj tangent [N_Q_HEADS * hd, D] in fp32 for each layer present in dq."""
    import torch

    by_layer: dict[int, Any] = {}
    for (li, hi), dw in sorted(dq.items()):
        hd = EXPECTED_HEAD_DIMS_U6[li]
        D = int(dw.shape[1])
        if li not in by_layer:
            by_layer[li] = torch.zeros((N_Q_HEADS * hd, D), dtype=torch.float32, device=dev)
        r0, r1 = hi * hd, (hi + 1) * hd
        by_layer[li][r0:r1].copy_(dw.detach().to(device=dev, dtype=torch.float32))
    return by_layer


def _register_jvp_hooks(layers_f32: Any, start_layer: int, dw_by_layer: dict[int, Any]) -> list[Any]:
    import torch.nn.functional as F
    from torch.autograd import forward_ad

    hooks = []
    for li, dw_full in dw_by_layer.items():
        def _mk(dw_t: Any) -> Any:
            def _hk(_mod: Any, args: Any, out: Any) -> Any:
                xp, _ = forward_ad.unpack_dual(args[0])
                op, ot = forward_ad.unpack_dual(out)
                add_t = F.linear(xp, dw_t)
                return forward_ad.make_dual(op, add_t if ot is None else (ot + add_t))
            return _hk
        hooks.append(layers_f32[li - start_layer].self_attn.q_proj.register_forward_hook(_mk(dw_full)))
    return hooks


def _select_pos_lists_for_blocks(
    blks: list[dict[str, Any]],
    mode: str,
    prompt_lens: list[int] | None = None,
) -> tuple[list[list[list[int]]], int]:
    """Build exact per-block, per-sequence selected query positions matching R0 or fresh-chat protocol."""
    out: list[list[list[int]]] = []
    tot = 0
    off = 0
    for blk in blks:
        b_pts: list[list[int]] = []
        for j, lj in enumerate(blk["lens"]):
            if mode == "wt2":
                pts = sorted(set(np.linspace(4, lj - 2, tb_mod.WT2_FISHER_POS_PER, dtype=int).tolist()))
            elif mode == "r0_chat":
                assert prompt_lens is not None
                pl = prompt_lens[off + j]
                lo, hi_p = max(1, pl - 1), lj - 2
                if hi_p >= lo:
                    k_take = min(tb_mod.CHAT_FISHER_POS_PER, hi_p - lo + 1)
                    pts = sorted(set(np.linspace(lo, hi_p, k_take, dtype=int).tolist()))
                else:
                    pts = []
            elif mode == "fresh_chat":
                assert prompt_lens is not None
                pl = prompt_lens[off + j]
                lo = max(1, pl - 1)
                n_rep = max(0, min(FRESH_CHAT_KL_TOKS, lj - pl))
                pts = list(range(lo, lo + n_rep))
            else:
                raise ValueError(mode)
            b_pts.append([int(x) for x in pts])
            tot += len(pts)
        off += len(blk["lens"])
        out.append(b_pts)
    return out, tot


def replay_selected_pos_fp32_tail(
    layers_f32: Any,
    norm_f32: Any,
    lm_ref: Any,
    blk: dict[str, Any],
    pos_lists: list[list[int]],
    start_layer: int,
    dev: Any,
    dw_by_layer: dict[int, Any] | None = None,
    enable_grad: bool = False,
) -> tuple[Any, Any | None]:
    """IEEE fp32 replay of ONLY selected query positions against full cached donor K/V (optional exact JVP or grad)."""
    import torch
    from torch.autograd import forward_ad

    B = len(blk["lens"])
    L = int(blk["h_in"].shape[1])
    lens_q = [len(p) for p in pos_lists]
    Qmax = max(lens_q) if lens_q else 0
    if Qmax == 0:
        D = int(blk["h_in"].shape[2])
        z = torch.empty((0, D), dtype=torch.float32)
        return z, (torch.empty_like(z) if dw_by_layer is not None else None)

    pos_mat = torch.zeros((B, Qmax), dtype=torch.long)
    for j, pts in enumerate(pos_lists):
        if pts:
            pos_mat[j, : len(pts)] = torch.tensor(pts, dtype=torch.long)

    h_cpu = blk["h_in"]
    ple_cpu = blk["ple"]
    bar_cpu = torch.arange(B, dtype=torch.long)[:, None]
    h_sel = h_cpu[bar_cpu, pos_mat, :].to(dev, dtype=torch.float32)
    ple_sel = ple_cpu[bar_cpu, pos_mat, :, :].to(dev, dtype=torch.float32)
    pos_dev = pos_mat.to(dev)
    att = blk["att"].to(dev)

    k_i = torch.arange(L, device=dev)[None, None, None, :]
    q_i = pos_dev[:, None, :, None]
    ok_full = (k_i <= q_i) & att[:, None, None, :].bool()
    ok_slid = ok_full & (k_i > q_i - tb_mod.SLIDING_WINDOW)
    neg = torch.finfo(torch.float32).min
    z0 = torch.zeros((), dtype=torch.float32, device=dev)
    mn = torch.full((), neg, dtype=torch.float32, device=dev)
    masks = {"full_attention": torch.where(ok_full, z0, mn), "sliding_attention": torch.where(ok_slid, z0, mn)}

    pe = {}
    for lt in lm_ref.unique_layer_types:
        cs, sn = lm_ref.rotary_emb(h_sel, pos_dev, lt)
        pe[lt] = (cs.float(), sn.float())

    skv = UserDict({
        "sliding_attention": (blk["ks"].to(dev, dtype=torch.float32), blk["vs"].to(dev, dtype=torch.float32)),
        "full_attention": (blk["kf"].to(dev, dtype=torch.float32), blk["vf"].to(dev, dtype=torch.float32)),
    })

    n_rem = int(lm_ref.config.num_hidden_layers) - start_layer
    if dw_by_layer is None:
        if enable_grad:
            h = h_sel
            for off in range(n_rem):
                li = start_layer + off
                lt = lm_ref.config.layer_types[li]
                h = layers_f32[off](h, ple_sel[:, :, off, :], shared_kv_states=skv, position_embeddings=pe[lt], attention_mask=masks[lt], position_ids=pos_dev)
            h_out = norm_f32(h)
            parts = [h_out[j, : lens_q[j], :] for j in range(B) if lens_q[j] > 0]
            return torch.cat(parts, dim=0), None
        with torch.inference_mode():
            h = h_sel
            for off in range(n_rem):
                li = start_layer + off
                lt = lm_ref.config.layer_types[li]
                h = layers_f32[off](h, ple_sel[:, :, off, :], shared_kv_states=skv, position_embeddings=pe[lt], attention_mask=masks[lt], position_ids=pos_dev)
            h_out = norm_f32(h).detach().cpu()
        parts = [h_out[j, : lens_q[j], :].clone() for j in range(B) if lens_q[j] > 0]
        return torch.cat(parts, dim=0), None

    with torch.no_grad(), forward_ad.dual_level():
        hooks = _register_jvp_hooks(layers_f32, start_layer, dw_by_layer)
        try:
            h = h_sel
            for off in range(n_rem):
                li = start_layer + off
                lt = lm_ref.config.layer_types[li]
                h = layers_f32[off](h, ple_sel[:, :, off, :], shared_kv_states=skv, position_embeddings=pe[lt], attention_mask=masks[lt], position_ids=pos_dev)
            h_dual = norm_f32(h)
            hp, ht = forward_ad.unpack_dual(h_dual)
            hp_c = hp.detach().cpu()
            ht_c = torch.zeros_like(hp_c) if ht is None else ht.detach().cpu()
        finally:
            for hk in hooks:
                hk.remove()
    parts_p = [hp_c[j, : lens_q[j], :].clone() for j in range(B) if lens_q[j] > 0]
    parts_t = [ht_c[j, : lens_q[j], :].clone() for j in range(B) if lens_q[j] > 0]
    return torch.cat(parts_p, dim=0), torch.cat(parts_t, dim=0)


def replay_single_token_fp32_tail(
    layers_f32: Any,
    norm_f32: Any,
    lm_ref: Any,
    cache: dict[str, Any],
    idxs: list[int],
    start_layer: int,
    dev: Any,
    dw_by_layer: dict[int, Any] | None = None,
    enable_grad: bool = False,
) -> tuple[Any, Any | None]:
    """Exact IEEE fp32 one-token replay for X_struct guard cache (optional exact JVP or grad)."""
    import torch
    from torch.autograd import forward_ad

    B = len(idxs)
    t_b = cache["t_pos"][idxs].to(dev)
    Lmax = int(t_b.max().item()) + 1
    h_in = cache["h_in"][idxs].to(dev, dtype=torch.float32).unsqueeze(1)
    ple = cache["ple"][idxs].to(dev, dtype=torch.float32)

    ks = torch.zeros((B, 1, Lmax, 256), dtype=torch.float32, device=dev)
    vs = torch.zeros((B, 1, Lmax, 256), dtype=torch.float32, device=dev)
    kf = torch.zeros((B, 1, Lmax, 512), dtype=torch.float32, device=dev)
    vf = torch.zeros((B, 1, Lmax, 512), dtype=torch.float32, device=dev)
    for j, oi in enumerate(idxs):
        lj = int(cache["t_pos"][oi].item()) + 1
        ks[j, 0, :lj] = cache["ks"][oi].to(dev, dtype=torch.float32, non_blocking=True)
        vs[j, 0, :lj] = cache["vs"][oi].to(dev, dtype=torch.float32, non_blocking=True)
        kf[j, 0, :lj] = cache["kf"][oi].to(dev, dtype=torch.float32, non_blocking=True)
        vf[j, 0, :lj] = cache["vf"][oi].to(dev, dtype=torch.float32, non_blocking=True)

    k_i = torch.arange(Lmax, device=dev)[None, :]
    ok_full = (k_i <= t_b[:, None])[:, None, None, :]
    ok_slid = ok_full & (k_i > (t_b[:, None] - tb_mod.SLIDING_WINDOW))[:, None, None, :]
    neg = torch.finfo(torch.float32).min
    z0 = torch.zeros((), dtype=torch.float32, device=dev)
    mn = torch.full((), neg, dtype=torch.float32, device=dev)
    masks = {"full_attention": torch.where(ok_full, z0, mn), "sliding_attention": torch.where(ok_slid, z0, mn)}
    pos_ids = t_b.unsqueeze(1)
    pe = {}
    for lt in lm_ref.unique_layer_types:
        cs, sn = lm_ref.rotary_emb(h_in, pos_ids, lt)
        pe[lt] = (cs.float(), sn.float())
    skv = UserDict({"sliding_attention": (ks, vs), "full_attention": (kf, vf)})
    n_rem = int(lm_ref.config.num_hidden_layers) - start_layer

    if dw_by_layer is None:
        if enable_grad:
            h = h_in
            for off in range(n_rem):
                li = start_layer + off
                lt = lm_ref.config.layer_types[li]
                h = layers_f32[off](h, ple[:, off : off + 1, :], shared_kv_states=skv, position_embeddings=pe[lt], attention_mask=masks[lt], position_ids=pos_ids)
            return norm_f32(h)[:, 0, :], None
        with torch.inference_mode():
            h = h_in
            for off in range(n_rem):
                li = start_layer + off
                lt = lm_ref.config.layer_types[li]
                h = layers_f32[off](h, ple[:, off : off + 1, :], shared_kv_states=skv, position_embeddings=pe[lt], attention_mask=masks[lt], position_ids=pos_ids)
            return norm_f32(h)[:, 0, :].detach().cpu().clone(), None

    with torch.no_grad(), forward_ad.dual_level():
        hooks = _register_jvp_hooks(layers_f32, start_layer, dw_by_layer)
        try:
            h = h_in
            for off in range(n_rem):
                li = start_layer + off
                lt = lm_ref.config.layer_types[li]
                h = layers_f32[off](h, ple[:, off : off + 1, :], shared_kv_states=skv, position_embeddings=pe[lt], attention_mask=masks[lt], position_ids=pos_ids)
            h_dual = norm_f32(h)[:, 0, :]
            hp, ht = forward_ad.unpack_dual(h_dual)
            hp_c = hp.detach().cpu().clone()
            ht_c = torch.zeros_like(hp_c) if ht is None else ht.detach().cpu().clone()
        finally:
            for hk in hooks:
                hk.remove()
    return hp_c, ht_c


def fp32_jvp_kl_quad_from_hidden(
    h0_f32: Any,
    dh_f32: Any,
    W_f32: Any,
    softcap: float,
    temps: tuple[float, ...] = TEMPS_PROXY,
    chunk: int = 64,
) -> dict[float, float]:
    """Exact 0.5 * E_x[Var_{p_T}(dz / T)] on post-softcap logits in fp64 from fp32 (h0, dh)."""
    import torch
    import torch.nn.functional as F

    assert h0_f32.shape == dh_f32.shape and int(h0_f32.shape[0]) > 0
    n = int(h0_f32.shape[0])
    sums = {float(T): 0.0 for T in temps}
    dev = W_f32.device
    sc = float(softcap)
    with torch.inference_mode():
        for st in range(0, n, chunk):
            x0 = h0_f32[st : st + chunk].to(dev, dtype=torch.float32)
            dx = dh_f32[st : st + chunk].to(dev, dtype=torch.float32)
            u0 = F.linear(x0, W_f32).to(torch.float64)
            du = F.linear(dx, W_f32).to(torch.float64)
            th = torch.tanh(u0 / sc)
            z0 = sc * th
            dz = (1.0 - th.square()) * du
            for T in temps:
                Tf = float(T)
                pT = F.softmax(z0 / Tf, dim=-1)
                dzT = dz / Tf
                mu = (pT * dzT).sum(dim=-1, keepdim=True)
                var_p = (pT * (dzT - mu).square()).sum(dim=-1)
                sums[Tf] += float((0.5 * var_p).sum().item())
            del x0, dx, u0, du, th, z0, dz
    return {Tf: s / float(n) for Tf, s in sums.items()}


def fp32_fd_kl_quad_from_hidden(
    h0_f32: Any,
    hp_f32: Any,
    hm_f32: Any,
    W_f32: Any,
    softcap: float,
    eps: float,
    chunk: int = 64,
) -> float:
    """Centered finite-difference 0.5 * E_x[Var_{p0}((z_+ - z_-)/(2*eps))] on post-softcap logits."""
    import torch
    import torch.nn.functional as F

    assert h0_f32.shape == hp_f32.shape == hm_f32.shape and int(h0_f32.shape[0]) > 0
    n = int(h0_f32.shape[0])
    tot = 0.0
    dev = W_f32.device
    sc = float(softcap)
    inv_2e = 1.0 / (2.0 * float(eps))
    with torch.inference_mode():
        for st in range(0, n, chunk):
            x0 = h0_f32[st : st + chunk].to(dev, dtype=torch.float32)
            xp = hp_f32[st : st + chunk].to(dev, dtype=torch.float32)
            xm = hm_f32[st : st + chunk].to(dev, dtype=torch.float32)
            z0 = sc * torch.tanh(F.linear(x0, W_f32).to(torch.float64) / sc)
            zp = sc * torch.tanh(F.linear(xp, W_f32).to(torch.float64) / sc)
            zm = sc * torch.tanh(F.linear(xm, W_f32).to(torch.float64) / sc)
            p0 = F.softmax(z0, dim=-1)
            dz = (zp - zm) * inv_2e
            mu = (p0 * dz).sum(dim=-1, keepdim=True)
            var_p = (p0 * (dz - mu).square()).sum(dim=-1)
            tot += float((0.5 * var_p).sum().item())
            del x0, xp, xm, z0, zp, zm, p0, dz, mu, var_p
    return tot / float(n)


def fp32_true_kl_from_hidden(
    h0_f32: Any,
    ht_f32: Any,
    W_f32: Any,
    softcap: float,
    temps: tuple[float, ...] = TEMPS_PROXY,
    chunk: int = 64,
) -> dict[str, Any]:
    """Exact fp32 matmul + fp64 KL(p_T(0) || p_T(edit)) across temperatures + argmax agreement."""
    import torch
    import torch.nn.functional as F

    assert h0_f32.shape == ht_f32.shape and int(h0_f32.shape[0]) > 0
    n = int(h0_f32.shape[0])
    kl_sums = {float(T): 0.0 for T in temps}
    same_arg = 0
    dev = W_f32.device
    sc = float(softcap)
    with torch.inference_mode():
        for st in range(0, n, chunk):
            x0 = h0_f32[st : st + chunk].to(dev, dtype=torch.float32)
            xt = ht_f32[st : st + chunk].to(dev, dtype=torch.float32)
            z0 = gp_mod.apply_softcap(F.linear(x0, W_f32), sc).to(torch.float64)
            zt = gp_mod.apply_softcap(F.linear(xt, W_f32), sc).to(torch.float64)
            same_arg += int((z0.argmax(dim=-1) == zt.argmax(dim=-1)).sum().item())
            for T in temps:
                Tf = float(T)
                lp0 = F.log_softmax(z0 / Tf, dim=-1)
                lpt = F.log_softmax(zt / Tf, dim=-1)
                kl_t = (lp0.exp() * (lp0 - lpt)).sum(dim=-1).clamp_min(0.0)
                kl_sums[Tf] += float(kl_t.sum().item())
            del x0, xt, z0, zt
    return {
        "n_pos": n,
        "kl_by_temp": {Tf: s / float(n) for Tf, s in kl_sums.items()},
        "tok_argmax_match_rate": same_arg / float(n),
    }


def _unit_test_item_kd() -> None:
    import torch
    from torch.autograd import forward_ad

    assert REV_E2B_IT == EXPECTED_REV_E2B_IT
    assert tuple(UNION6) == ((24, 7), (24, 3), (15, 1), (29, 1), (27, 7), (29, 5))
    assert tuple(sorted({l for l, _ in UNION6})) == UNION6_LAYERS
    assert v0935.head_param_count_gemma(UNION6) == EXPECTED_U6B_PARAMS
    assert sum(EXPECTED_R0_POS_COUNTS.values()) == EXPECTED_R0_TOTAL_POS
    assert EXPECTED_EXT_KFAC_SHA.startswith("93e324f1")

    # 1. Exact label & referee unit tests (all combinations of R1, R2a, R2b vs 1.50x bar)
    lb0, rf0 = classify_item_kd_and_score_referee(ratio_r1=1.10, ratio_r2a=1.20, ratio_r2b=1.4999)
    assert lb0["KD_STEP0_FIX_EXISTS"] is False and rf0["score_str"] == "1/2"
    assert rf0["checks"]["KD-P1"]["status"] == "MISS" and rf0["checks"]["KD-P2"]["status"] == "HIT"

    lb1, rf1 = classify_item_kd_and_score_referee(ratio_r1=1.50, ratio_r2a=1.40, ratio_r2b=1.45)
    assert lb1["KD_STEP0_FIX_EXISTS"] is True and rf1["score_str"] == "0/2"
    assert rf1["checks"]["KD-P1"]["status"] == "MISS" and rf1["checks"]["KD-P2"]["status"] == "MISS"

    lb2, rf2 = classify_item_kd_and_score_referee(ratio_r1=1.49, ratio_r2a=1.50, ratio_r2b=1.40)
    assert lb2["KD_STEP0_FIX_EXISTS"] is True and rf2["score_str"] == "2/2"
    assert rf2["checks"]["KD-P1"]["status"] == "HIT" and rf2["checks"]["KD-P2"]["status"] == "HIT"

    lb3, rf3 = classify_item_kd_and_score_referee(ratio_r1=1.20, ratio_r2a=1.30, ratio_r2b=1.80)
    assert lb3["KD_STEP0_FIX_EXISTS"] is True and rf3["score_str"] == "2/2"
    assert lb3["passing_step0_rungs"] == ["R2b"]

    # 2. Exact algebraic K-FAC & EK-FAC identities on synthetic random matrices
    gen = torch.Generator().manual_seed(12345)
    d_in, d_out, N = 16, 8, 5
    X = torch.randn(N, d_in, generator=gen, dtype=torch.float64)
    G_samp = torch.randn(N, d_out, generator=gen, dtype=torch.float64)
    dW = torch.randn(d_out, d_in, generator=gen, dtype=torch.float64)
    A = (X.t() @ X) / N
    G = (G_samp.t() @ G_samp) / N
    lam_A, Q_A = torch.linalg.eigh(A)
    lam_G, Q_G = torch.linalg.eigh(G)
    kfac_tr = float((0.5 * ((G @ dW) * (dW @ A)).sum()).item())
    dw_rot = Q_G.t() @ dW @ Q_A
    kfac_eig = float((0.5 * (dw_rot.square() * (lam_G[:, None] * lam_A[None, :])).sum()).item())
    assert abs(kfac_tr - kfac_eig) / max(abs(kfac_tr), 1e-12) < 1e-12

    # Rank-1 N=1 EK-FAC in its own eigenbasis equals exact quadratic 0.5 * (g^T dW x)^2
    x1 = X[0:1]
    g1 = G_samp[0:1]
    _, Q_A1 = torch.linalg.eigh(x1.t() @ x1)
    _, Q_G1 = torch.linalg.eigh(g1.t() @ g1)
    dw_rot1 = Q_G1.t() @ dW @ Q_A1
    S1 = (g1 @ Q_G1).square().t() @ (x1 @ Q_A1).square()
    ek1 = float((0.5 * (dw_rot1.square() * S1).sum()).item())
    exact1 = float((0.5 * (g1 @ dW @ x1.t()).square().sum()).item())
    assert abs(ek1 - exact1) / max(abs(exact1), 1e-12) < 1e-12

    # General N=5 EK-FAC: exact diagonal entries & trace conservation
    S_N = ((G_samp @ Q_G).square().t() @ (X @ Q_A).square()) / N
    tr_expected = float(((G_samp.square().sum(dim=-1) * X.square().sum(dim=-1)).mean()).item())
    assert abs(float(S_N.sum().item()) - tr_expected) / max(abs(tr_expected), 1e-12) < 1e-12
    for ii, jj in ((0, 0), (d_out - 1, d_in - 1), (3, 7)):
        dw_ij = Q_G[:, ii : ii + 1] @ Q_A[:, jj : jj + 1].t()
        ex_ij = float((0.5 * ((G_samp @ dw_ij * X).sum(dim=-1).square().mean())).item())
        ek_ij = float((0.5 * S_N[ii, jj]).item())
        assert abs(ek_ij - ex_ij) / max(abs(ex_ij), 1e-12) < 1e-12

    # 2b. Toy 2-layer CPU forward_ad hook check (_register_jvp_hooks vs reverse-mode VJP)
    class _ToyAttn(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.q_proj = torch.nn.Linear(6, 6, bias=False)

    class _ToyLayer(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.self_attn = _ToyAttn()
            self.mlp = torch.nn.Linear(6, 6, bias=False)

        def forward(self, x: Any) -> Any:
            return x + self.mlp(torch.nn.functional.gelu(self.self_attn.q_proj(x)))

    gen_toy = torch.Generator().manual_seed(67890)
    toy_layers = torch.nn.ModuleList([_ToyLayer(), _ToyLayer()])
    with torch.no_grad():
        for tp in toy_layers.parameters():
            tp.copy_(torch.randn(tp.shape, generator=gen_toy, dtype=tp.dtype))
    x_toy = torch.randn(3, 6, generator=gen_toy, dtype=torch.float32)
    v_toy = torch.randn(3, 6, generator=gen_toy, dtype=torch.float32)
    dw_toy = {
        START_LAYER: torch.randn(6, 6, generator=gen_toy, dtype=torch.float32),
        START_LAYER + 1: torch.randn(6, 6, generator=gen_toy, dtype=torch.float32),
    }
    with torch.no_grad(), forward_ad.dual_level():
        hks = _register_jvp_hooks(toy_layers, START_LAYER, dw_toy)
        try:
            y_d = toy_layers[1](toy_layers[0](x_toy))
            _, dy_jvp = forward_ad.unpack_dual(y_d)
        finally:
            for hk in hks:
                hk.remove()
    dot_toy_jvp = float((v_toy.double() * dy_jvp.double()).sum().item())
    y_rev = toy_layers[1](toy_layers[0](x_toy))
    (v_toy * y_rev).sum().backward()
    dot_toy_vjp = sum(
        float((toy_layers[li - START_LAYER].self_attn.q_proj.weight.grad.double() * dw_toy[li].double()).sum().item())
        for li in dw_toy
    )
    assert abs(dot_toy_jvp - dot_toy_vjp) / max(abs(dot_toy_vjp), 1e-12) < 1e-5, (dot_toy_jvp, dot_toy_vjp)

    # 3. Exact JVP softcap Var_p(dz) vs centered-FD & true KL limit
    W_toy = torch.randn(32, 12, generator=gen, dtype=torch.float32)
    h0_toy = torch.randn(6, 12, generator=gen, dtype=torch.float32)
    dh_toy = torch.randn(6, 12, generator=gen, dtype=torch.float32) * 0.1
    q_jvp = fp32_jvp_kl_quad_from_hidden(h0_toy, dh_toy, W_toy, 30.0, temps=(1.0, 2.0), chunk=4)
    eps = 1e-3
    q_fd = fp32_fd_kl_quad_from_hidden(h0_toy, h0_toy + eps * dh_toy, h0_toy - eps * dh_toy, W_toy, 30.0, eps, chunk=4)
    assert abs(q_jvp[1.0] - q_fd) / max(abs(q_jvp[1.0]), 1e-12) < FD_REL_TOL, (q_jvp[1.0], q_fd)
    kl_small = fp32_true_kl_from_hidden(h0_toy, h0_toy + eps * dh_toy, W_toy, 30.0, temps=(1.0, 2.0), chunk=4)
    assert abs(kl_small["kl_by_temp"][1.0] / (eps * eps) - q_jvp[1.0]) / q_jvp[1.0] < 1e-2
    assert abs(kl_small["kl_by_temp"][2.0] / (eps * eps) - q_jvp[2.0]) / q_jvp[2.0] < 1e-2

    # 4. Privacy leak scanner clean + negative checks (zero literal forbidden paths in source)
    iw_mod._assert_no_privacy_leak(json.dumps({"ok": True, "n": 42}), "unit_clean")
    for bad_tok in ("/".join(("", "home", "userx")), "/".join(("", "Users", "userx")), str(Path.home())):
        failed = False
        try:
            iw_mod._assert_no_privacy_leak(json.dumps({"p": bad_tok}), "unit_bad")
        except AssertionError:
            failed = True
        assert failed, f"Privacy scanner failed to catch {bad_tok!r}"


def mode_self_test() -> None:
    from transformers import AutoTokenizer

    _unit_test_item_kd()
    inp = _load_and_verify_kd_inputs()

    # Exact R0 stored K-FAC parity against all 12 committed fisher_pen_all_seeds on CPU!
    r0_vals: dict[str, list[float]] = {b: [] for b in BUILDS_4}
    max_rel_fpen = 0.0
    for b in BUILDS_4:
        for si, s in enumerate(SEEDS_3):
            v, _ = eval_kfac_quad_union6(inp["deltas"][b][s], inp["A0_f64"], inp["G0_f64"])
            r0_vals[b].append(v)
            exp_v = inp["committed_fpen"][b][si]
            rel = abs(v - exp_v) / max(abs(exp_v), 1e-12)
            max_rel_fpen = max(max_rel_fpen, rel)
            assert rel <= 2e-3, (b, s, v, exp_v, rel)
    r0_sum = _summarize_rung(r0_vals, inp["chat50_true"])
    assert abs(r0_sum["ratio_w2_1000_over_w_500"] - 0.997) < 0.01, r0_sum["ratio_w2_1000_over_w_500"]

    # Verify R0 pool hashes + strict fresh-chat disjointness on CPU
    snap_it = Path.home() / ".cache/huggingface/hub/models--google--gemma-4-E2B-it/snapshots" / REV_E2B_IT
    gtok = AutoTokenizer.from_pretrained(str(snap_it), local_files_only=True)
    qtok = AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B-Base", local_files_only=True)
    c50_reqs = list(json.loads(v0935.default_chat50_path().read_text(encoding="utf-8"))["requests"])
    wt_fish, _, cf_p, ch_p, pool_hashes = tb_mod.build_disjoint_wt2_and_chat_prompts(qtok, gtok, c50_reqs)
    assert pool_hashes == inp["kfac_meta"]["pool_hashes"], (pool_hashes, inp["kfac_meta"]["pool_hashes"])

    records, _, _, _ = g2s1_mod.build_g1_eval_records(gtok)
    eval_raw = [gtok.decode(r["ids_raw"][1:], skip_special_tokens=False) for r in records]
    xs_ids, xs_tags, _ = tb_mod.build_fresh_xstruct_nontest(gtok, set(eval_raw))
    assert len(set(xs_tags)) == 14 and len(xs_ids) == 1120 and v0935.sha256_id_lists(xs_ids) == iw_mod.EXPECTED_XSTRUCT_FULL_SHA
    xs_raw = [gtok.decode(x[1:], skip_special_tokens=False) for x in xs_ids]

    v_items = abv_mod.generate_item_v_dataset(abv_mod.SEED_V_GEN, abv_mod.N_PER_CELL)
    mix = v0935.build_training_mixes(qtok, gtok, eval_raw)
    assert v0935.sha256_id_lists(mix["broad_ids"]) == iw_mod.EXPECTED_BROAD_MIX_SHA
    broad_raw = [gtok.decode(x[1:], skip_special_tokens=False) for x in mix["broad_ids"]]
    d10_tids = [int(x) for x in mix["d10_tids"]]
    w_ids, _, _, w_audit = iw_mod.build_item_w_training_mix(
        mix["broad_items"], mix["broad_ids"], [int(x) for x in mix["broad_ans"]],
        d10_tids, gtok, eval_raw, xs_raw, v_items, iw_mod.SEED_W_GEN,
    )
    assert w_audit["w_ids_sha256"] == "3ce2ef4c953ee21701f923ed1a115db209fd62c06d384c2c4b065cc13b62ecf3"
    varied_raw = [gtok.decode(x[1:], skip_special_tokens=False) for x in w_ids]
    _, fresh_audit = build_fresh_chat_prompts_and_audit(
        inp["chp_path"], gtok, c50_reqs, cf_p + ch_p, wt_fish, xs_ids, eval_raw, v_items, broad_raw, varied_raw,
    )
    assert fresh_audit["n_prompts"] == 100 and len(wt_fish) == 64 and len(cf_p) == 64

    print(
        f"SELF_TEST_OK: Item KD (06:55 PT, UNION6 12 deltas) | R0_stored max_rel_vs_committed={max_rel_fpen:.2e} | "
        f"R0 ratio W2@1000/W@500={r0_sum['ratio_w2_1000_over_w_500']:.4f}x (true chat50={r0_sum['true_chat50_ratio_w2_1000_over_w_500']:.4f}x) | "
        f"R0 pool hashes exact | fresh_chat n=100 0/8 exact & 12-gram & 0 R0 tok-ID overlap | K-FAC/EK-FAC/JVP/FD/label/privacy unit tests OK."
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

    _unit_test_item_kd()
    inp = _load_and_verify_kd_inputs()
    A0_f64, G0_f64 = inp["A0_f64"], inp["G0_f64"]
    Q_A, Q_G = inp["Q_A"], inp["Q_G"]
    deltas = inp["deltas"]
    dpaths = inp["dpaths"]
    chat50_true = inp["chat50_true"]

    # Secant deltas Delta(W2@1000) - Delta(W2@500) for report-only lookahead proxy
    secant_deltas: dict[int, dict[tuple[int, int], Any]] = {}
    secant_l2: dict[str, float] = {}
    cos_w500_w2_1000: dict[str, float] = {}
    cos_w2_500_w2_1000: dict[str, float] = {}
    for s in SEEDS_3:
        secant_deltas[s] = {lh: deltas["W2@1000"][s][lh] - deltas["W2@500"][s][lh] for lh in UNION6}
        secant_l2[f"s{s}"] = round(math.sqrt(sum(float(v.pow(2).sum().item()) for v in secant_deltas[s].values())), 5)
        v_w = torch.cat([deltas["W@500"][s][lh].reshape(-1) for lh in UNION6])
        v_w25 = torch.cat([deltas["W2@500"][s][lh].reshape(-1) for lh in UNION6])
        v_w21 = torch.cat([deltas["W2@1000"][s][lh].reshape(-1) for lh in UNION6])
        cos_w500_w2_1000[f"s{s}"] = round(float(torch.dot(v_w, v_w21).item() / (v_w.norm().item() * v_w21.norm().item())), 6)
        cos_w2_500_w2_1000[f"s{s}"] = round(float(torch.dot(v_w25, v_w21).item() / (v_w25.norm().item() * v_w21.norm().item())), 6)

    # Exact R0_stored (from frozen 93e324f1) + parity vs committed fpen
    r0_stored_vals: dict[str, list[float]] = {b: [] for b in BUILDS_4}
    r0_stored_per_head: dict[str, dict[str, list[float]]] = {b: {f"L{l}H{h}": [] for l, h in UNION6} for b in BUILDS_4}
    max_rel_fpen = 0.0
    for b in BUILDS_4:
        for si, s in enumerate(SEEDS_3):
            v, ph = eval_kfac_quad_union6(deltas[b][s], A0_f64, G0_f64)
            r0_stored_vals[b].append(v)
            for hk, hv in ph.items():
                r0_stored_per_head[b][hk].append(hv)
            rel = abs(v - inp["committed_fpen"][b][si]) / max(abs(inp["committed_fpen"][b][si]), 1e-12)
            max_rel_fpen = max(max_rel_fpen, rel)
            assert rel <= 2e-3, (b, s, v, inp["committed_fpen"][b][si], rel)
    r0_secant_vals = [eval_kfac_quad_union6(secant_deltas[s], A0_f64, G0_f64)[0] for s in SEEDS_3]

    # Build exact R0 pools + strictly disjoint fresh chat pool (CPU)
    snap_it = Path.home() / ".cache/huggingface/hub/models--google--gemma-4-E2B-it/snapshots" / REV_E2B_IT
    gtok = AutoTokenizer.from_pretrained(str(snap_it), local_files_only=True)
    qtok = AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B-Base", local_files_only=True)
    c50_reqs = list(json.loads(v0935.default_chat50_path().read_text(encoding="utf-8"))["requests"])
    wt_fish, _, cf_prompts, ch_prompts, pool_hashes = tb_mod.build_disjoint_wt2_and_chat_prompts(qtok, gtok, c50_reqs)
    assert pool_hashes == inp["kfac_meta"]["pool_hashes"]

    records, _, _, _ = g2s1_mod.build_g1_eval_records(gtok)
    eval_raw = [gtok.decode(r["ids_raw"][1:], skip_special_tokens=False) for r in records]
    xs_ids, xs_tags, _ = tb_mod.build_fresh_xstruct_nontest(gtok, set(eval_raw))
    assert len(set(xs_tags)) == 14 and len(xs_ids) == 1120 and v0935.sha256_id_lists(xs_ids) == iw_mod.EXPECTED_XSTRUCT_FULL_SHA
    xs_raw = [gtok.decode(x[1:], skip_special_tokens=False) for x in xs_ids]

    v_items = abv_mod.generate_item_v_dataset(abv_mod.SEED_V_GEN, abv_mod.N_PER_CELL)
    mix = v0935.build_training_mixes(qtok, gtok, eval_raw)
    assert v0935.sha256_id_lists(mix["broad_ids"]) == iw_mod.EXPECTED_BROAD_MIX_SHA
    broad_raw = [gtok.decode(x[1:], skip_special_tokens=False) for x in mix["broad_ids"]]
    d10_tids = [int(x) for x in mix["d10_tids"]]
    w_ids, _, _, w_audit = iw_mod.build_item_w_training_mix(
        mix["broad_items"], mix["broad_ids"], [int(x) for x in mix["broad_ans"]],
        d10_tids, gtok, eval_raw, xs_raw, v_items, iw_mod.SEED_W_GEN,
    )
    assert w_audit["w_ids_sha256"] == "3ce2ef4c953ee21701f923ed1a115db209fd62c06d384c2c4b065cc13b62ecf3"
    varied_raw = [gtok.decode(x[1:], skip_special_tokens=False) for x in w_ids]
    fresh_prompts, fresh_audit = build_fresh_chat_prompts_and_audit(
        inp["chp_path"], gtok, c50_reqs, cf_prompts + ch_prompts, wt_fish, xs_ids, eval_raw, v_items, broad_raw, varied_raw,
    )
    del qtok, records, eval_raw, xs_raw, v_items, mix, broad_raw, varied_raw, w_ids, w_audit, ch_prompts, c50_reqs

    # ==== PHASE 1: Load single GPU model, build prefixes, R0 parts, R1 EK-FAC (+M=8), & R5 midpoint ====
    print(f"[MODEL] Loading google/gemma-4-E2B-it@{REV_E2B_IT[:12]} (TF32=False)...", flush=True)
    model, lm, _layers, _norm, lm_head, softcap = gc_mod.load_base_model(snap_it, "gemma4")
    for p in model.parameters():
        p.requires_grad_(False)
    del p
    model.eval()
    gp_mod.set_gemma_attn_impl(model, "sdpa")
    assert torch.backends.cuda.matmul.allow_tf32 is False and torch.backends.cudnn.allow_tf32 is False
    dev = lm_head.weight.device
    W_lm = lm_head.weight.detach()
    sc_val = float(softcap)
    assert abs(sc_val - 30.0) < 1e-6
    orig_snap = old_s2.snapshot_q_weights_any_hd(lm, UNION6_LAYERS)

    # Generate untouched greedy replies for R0 chat (exact parity check vs 93e324f1 chat_cuts!) & R3/R4 fresh chat
    print("[PHASE 1a] Generating untouched replies for R0 chat (64) & fresh chat pool (100)...", flush=True)
    cf_tks, _, cf_cuts = s0_mod.batch_greedy_with_cutoff(model, gtok, cf_prompts, tb_mod.CHAT_FISHER_MAX_NEW, 32, dev)
    assert cf_cuts == inp["kfac_meta"]["chat_cuts"], "R0 chat_cuts mismatch vs 93e324f1!"
    cf_full = [p + r for p, r in zip(cf_prompts, cf_tks)]
    cf_plens = [len(p) for p in cf_prompts]
    del cf_tks

    fr_tks, _, fr_cuts = s0_mod.batch_greedy_with_cutoff(model, gtok, fresh_prompts, FRESH_CHAT_MAX_NEW, 32, dev)
    fr_full = [p + r for p, r in zip(fresh_prompts, fr_tks)]
    fr_plens = [len(p) for p in fresh_prompts]
    fresh_audit["full_seqs_sha256"] = v0935.sha256_id_lists(fr_full)
    fresh_audit["n_hit_max_new_48"] = int(sum(1 for x in fr_cuts if x))
    fresh_audit["reply_len_min"] = int(min(len(r) for r in fr_tks))
    fresh_audit["reply_len_mean"] = round(float(np.mean([len(r) for r in fr_tks])), 2)
    fresh_audit["reply_len_max"] = int(max(len(r) for r in fr_tks))
    del fr_tks, fr_cuts

    # Cache L0..14 prefixes (eager attn matching 93e324f1 & fp32 L15-tail!)
    gp_mod.set_gemma_attn_impl(model, "eager")
    c15_x = tb_mod.cache_single_token_prefix(lm, xs_ids, START_LAYER, dev, batch_size=64)
    b15_w = tb_mod.cache_full_seq_prefix(lm, wt_fish, START_LAYER, dev, batch_size=8)
    b15_c = tb_mod.cache_full_seq_prefix(lm, cf_full, START_LAYER, dev, batch_size=8)
    b15_f = tb_mod.cache_full_seq_prefix(lm, fr_full, START_LAYER, dev, batch_size=10)
    del xs_ids, wt_fish, cf_prompts, cf_full, fresh_prompts, fr_full

    pos_wt2, n_pos_w = _select_pos_lists_for_blocks(b15_w, "wt2")
    pos_chat, n_pos_c = _select_pos_lists_for_blocks(b15_c, "r0_chat", cf_plens)
    pos_fresh, n_pos_f = _select_pos_lists_for_blocks(b15_f, "fresh_chat", fr_plens)
    assert n_pos_w == EXPECTED_R0_POS_COUNTS["wt2"] and n_pos_c == EXPECTED_R0_POS_COUNTS["chat"]
    assert n_pos_f >= FRESH_CHAT_MIN_POS, (n_pos_f, FRESH_CHAT_MIN_POS)
    fresh_audit["n_positions"] = int(n_pos_f)
    print(f"  [POOLS READY] R0=(wt2:{n_pos_w}, chat:{n_pos_c}, xstruct:{c15_x['n']}) | fresh_chat={n_pos_f} pos (>=2048 OK)", flush=True)

    # Step 1b: R0 per-part K-FAC + exact 93e324f1 parity + R1 EK-FAC (M=2 exact draws + M=8 check)
    print("[PHASE 1b] Accumulating R0 per-part K-FAC + R1 EK-FAC (M=2 exact seed=20262641 + M=8 check)...", flush=True)
    r01_m2 = accumulate_kfac_and_ekfac_by_part(
        lm, W_lm, sc_val, START_LAYER, b15_w, b15_c, cf_plens, c15_x, Q_A, Q_G, R0_MC_SAMPLES, SEED_R0_KFAC_MC, dev,
    )
    rel_a_93 = {f"L{li}": float((r01_m2["A_mix"][li] - A0_f64[li]).norm() / A0_f64[li].norm()) for li in UNION6_LAYERS}
    rel_g_93 = {f"L{l}H{h}": float((r01_m2["G_mix"][(l, h)] - G0_f64[(l, h)]).norm() / G0_f64[(l, h)].norm()) for l, h in UNION6}
    max_rel_93 = max(list(rel_a_93.values()) + list(rel_g_93.values()))
    assert max_rel_93 <= 1e-5, (rel_a_93, rel_g_93)
    print(f"  [R0 PARITY OK] max_rel_diff vs frozen 93e324f1 = {max_rel_93:.3e}", flush=True)

    r01_m8 = accumulate_kfac_and_ekfac_by_part(
        lm, W_lm, sc_val, START_LAYER, b15_w, b15_c, cf_plens, c15_x, Q_A, Q_G, KD_R1_M8_SAMPLES, SEED_KD_R1_M8, dev,
    )

    w_parts = r01_m2["weights"]
    r0_part_vals: dict[str, dict[str, list[float]]] = {p: {b: [] for b in BUILDS_4} for p in R0_PARTS}
    r0_wsum_vals: dict[str, list[float]] = {b: [] for b in BUILDS_4}
    r1_mix_vals: dict[str, list[float]] = {b: [] for b in BUILDS_4}
    r1_per_head: dict[str, dict[str, list[float]]] = {b: {f"L{l}H{h}": [] for l, h in UNION6} for b in BUILDS_4}
    r1_part_vals: dict[str, dict[str, list[float]]] = {p: {b: [] for b in BUILDS_4} for p in R0_PARTS}
    r1_m8_vals: dict[str, list[float]] = {b: [] for b in BUILDS_4}
    for b in BUILDS_4:
        for s in SEEDS_3:
            dq = deltas[b][s]
            ws = 0.0
            for p in R0_PARTS:
                vp, _ = eval_kfac_quad_union6(dq, r01_m2["A_part"][p], r01_m2["G_part"][p])
                r0_part_vals[p][b].append(vp)
                ws += w_parts[p] * vp
                ep, _ = eval_ekfac_quad_union6(dq, Q_A, Q_G, r01_m2["S_part"][p])
                r1_part_vals[p][b].append(ep)
            r0_wsum_vals[b].append(ws)
            em, ph_em = eval_ekfac_quad_union6(dq, Q_A, Q_G, r01_m2["S_mix"])
            for hk, hv in ph_em.items():
                r1_per_head[b][hk].append(hv)
            # Exact linearity identity check for R1 in shared step-0 eigenbasis
            em_from_parts = sum(w_parts[p] * r1_part_vals[p][b][-1] for p in R0_PARTS)
            assert abs(em - em_from_parts) / max(abs(em), 1e-15) <= 1e-12
            r1_mix_vals[b].append(em)
            em8, _ = eval_ekfac_quad_union6(dq, Q_A, Q_G, r01_m8["S_mix"])
            r1_m8_vals[b].append(em8)
    r1_secant_vals = [eval_ekfac_quad_union6(secant_deltas[s], Q_A, Q_G, r01_m2["S_mix"])[0] for s in SEEDS_3]
    del r01_m2, r01_m8

    # Step 1c: R5 oracle midpoint K-FAC rebuilt at theta_{W@500} (s101..s103) on exact R0 mixture
    print("[PHASE 1c] Building R5 oracle midpoint K-FAC at theta_{W@500} (s101..s103)...", flush=True)
    r5_mid_vals: dict[str, list[float]] = {b: [] for b in BUILDS_4}
    r5_path_vals: dict[str, list[float]] = {b: [] for b in BUILDS_4}
    r5_part_vals: dict[str, dict[str, list[float]]] = {p: {b: [] for b in BUILDS_4} for p in R0_PARTS}
    r5_secant_vals: list[float] = []
    for si, s in enumerate(SEEDS_3):
        old_s2.apply_gemma_delta_any_hd(lm, orig_snap, dpaths["W@500"][s])
        assert old_s2.verify_untargeted_rows_exact_any_hd(lm, orig_snap, list(UNION6))["untargeted_q_o_and_donor_k_exact_match"] is True
        r5_s = accumulate_kfac_and_ekfac_by_part(
            lm, W_lm, sc_val, START_LAYER, b15_w, b15_c, cf_plens, c15_x, None, None, R0_MC_SAMPLES, SEED_R0_KFAC_MC, dev,
        )
        old_s2.restore_q_weights_any_hd(lm, orig_snap)
        assert old_s2.verify_untargeted_rows_exact_any_hd(lm, orig_snap, [])["untargeted_q_o_and_donor_k_exact_match"] is True
        for b in BUILDS_4:
            vm, _ = eval_kfac_quad_union6(deltas[b][s], r5_s["A_mix"], r5_s["G_mix"])
            r5_mid_vals[b].append(vm)
            r5_path_vals[b].append(0.5 * r0_stored_vals[b][si] + 0.5 * vm)
            for p in R0_PARTS:
                vp, _ = eval_kfac_quad_union6(deltas[b][s], r5_s["A_part"][p], r5_s["G_part"][p])
                r5_part_vals[p][b].append(vp)
        r5_secant_vals.append(eval_kfac_quad_union6(secant_deltas[s], r5_s["A_mix"], r5_s["G_mix"])[0])
        del r5_s

    # ==== PHASE 2: Build IEEE fp32 L15-tail (offload bf16 model modules to CPU first), run R2a, R2b, R3, R4 ====
    print("[PHASE 2] Building IEEE fp32 L15-tail (allow_tf32=False) and running R2a, R2b, R3, R4...", flush=True)
    W_f32_cpu = W_lm.detach().float().cpu().clone()
    n_layers = int(lm.config.num_hidden_layers)
    for li in range(START_LAYER):
        lm.layers[li].to("cpu")
    lm.embed_tokens.to("cpu")
    if hasattr(lm, "embed_tokens_per_layer"):
        lm.embed_tokens_per_layer.to("cpu")
    if hasattr(lm, "per_layer_model_projection"):
        lm.per_layer_model_projection.to("cpu")
    if hasattr(lm, "per_layer_projection_norm"):
        lm.per_layer_projection_norm.to("cpu")
    del orig_snap, W_lm, lm_head, _layers, _norm, model
    gc.collect()
    torch.cuda.empty_cache()

    f32_list = []
    for li in range(START_LAYER, n_layers):
        f32_list.append(copy.deepcopy(lm.layers[li]).to(dtype=torch.float32, device=dev))
        lm.layers[li].to("cpu")
    layers_f32 = torch.nn.ModuleList(f32_list)
    del f32_list
    norm_f32 = copy.deepcopy(lm.norm).to(dtype=torch.float32, device=dev)
    lm.norm.to("cpu")
    for p in layers_f32.parameters():
        p.requires_grad_(False)
    for p in norm_f32.parameters():
        p.requires_grad_(False)
    del p
    layers_f32.eval()
    norm_f32.eval()
    orig_q_f32 = {li: layers_f32[li - START_LAYER].self_attn.q_proj.weight.detach().cpu().clone() for li in UNION6_LAYERS}
    gc.collect()
    torch.cuda.empty_cache()
    W_f32 = W_f32_cpu.to(dev)
    del W_f32_cpu
    assert torch.backends.cuda.matmul.allow_tf32 is False and torch.backends.cudnn.allow_tf32 is False

    # Live parity gate 1: verify replay_selected_pos_fp32_tail == full-seq d0_mod.replay_full_seq_fp32_tail
    def _check_sliced_vs_full(blk: dict[str, Any], plists: list[list[int]], dq_opt: dict[tuple[int, int], Any] | None) -> tuple[float, float, float]:
        if dq_opt:
            sd0_mod.apply_scaled_delta_fp32_tail(layers_f32, orig_q_f32, START_LAYER, dq_opt, 1.0, dev)
        h_full = d0_mod.replay_full_seq_fp32_tail(layers_f32, norm_f32, lm, blk, START_LAYER, dev).detach().cpu()
        gathered = torch.cat([h_full[j, plists[j], :] for j in range(len(plists)) if plists[j]], dim=0)
        h_sel, _ = replay_selected_pos_fp32_tail(layers_f32, norm_f32, lm, blk, plists, START_LAYER, dev, None)
        if dq_opt:
            sd0_mod.apply_scaled_delta_fp32_tail(layers_f32, orig_q_f32, START_LAYER, {}, 0.0, dev)
            assert sd0_mod.verify_fp32_untargeted_exact(layers_f32, orig_q_f32, START_LAYER, ()) is True
        diff = (gathered - h_sel).abs()
        max_abs = float(diff.max().item())
        rel_l2 = float((diff.double().norm() / gathered.double().norm().clamp_min(1e-12)).item())
        kl_err = float(fp32_true_kl_from_hidden(gathered, h_sel, W_f32, sc_val, temps=(1.0,))["kl_by_temp"][1.0])
        return rel_l2, max_abs, kl_err

    sl_checks = [
        _check_sliced_vs_full(b15_w[0], pos_wt2[0], None),
        _check_sliced_vs_full(b15_c[0], pos_chat[0], None),
        _check_sliced_vs_full(b15_f[0], pos_fresh[0], None),
        _check_sliced_vs_full(b15_w[0], pos_wt2[0], deltas["W@500"][101]),
        _check_sliced_vs_full(b15_c[0], pos_chat[0], deltas["W@500"][101]),
        _check_sliced_vs_full(b15_f[0], pos_fresh[0], deltas["W@500"][101]),
    ]
    max_sliced_rel_l2 = max(x[0] for x in sl_checks)
    max_sliced_diff = max(x[1] for x in sl_checks)
    max_sliced_kl_err = max(x[2] for x in sl_checks)
    assert max_sliced_rel_l2 <= 1e-5 and max_sliced_kl_err <= 1e-10 and max_sliced_diff <= 1e-3, sl_checks
    print(
        f"  [SLICED-Q PARITY OK] rel_l2={max_sliced_rel_l2:.3e} | max_abs={max_sliced_diff:.3e} | kl_err={max_sliced_kl_err:.3e}",
        flush=True,
    )

    # Live parity gate 2: verify exact forward_ad JVP vs reverse-mode VJP (<v, dz>) on both multi-pos & single-token paths
    dw_chk = _build_full_layer_tangent_map(deltas["W@500"][101], dev)
    h0_b0, dh_b0 = replay_selected_pos_fp32_tail(layers_f32, norm_f32, lm, b15_w[0], pos_wt2[0], START_LAYER, dev, dw_chk)
    v_gen = torch.Generator().manual_seed(SEED_KD_VJP_CHECK)
    v_h = torch.randn(h0_b0.shape, generator=v_gen, dtype=torch.float32)
    dot_jvp = float((v_h.double() * dh_b0.double()).sum().item())
    dot_vjp = 0.0
    try:
        for li in UNION6_LAYERS:
            layers_f32[li - START_LAYER].self_attn.q_proj.weight.requires_grad_(True)
        with torch.enable_grad():
            h_rev, _ = replay_selected_pos_fp32_tail(
                layers_f32, norm_f32, lm, b15_w[0], pos_wt2[0], START_LAYER, dev, None, enable_grad=True,
            )
            (v_h.to(dev) * h_rev).sum().backward()
        for li, dw_full in dw_chk.items():
            gr = layers_f32[li - START_LAYER].self_attn.q_proj.weight.grad
            dot_vjp += float((gr.detach().double() * dw_full.double()).sum().item())
            del gr
    finally:
        for li in UNION6_LAYERS:
            layers_f32[li - START_LAYER].self_attn.q_proj.weight.grad = None
            layers_f32[li - START_LAYER].self_attn.q_proj.weight.requires_grad_(False)
    jvp_vs_vjp_rel = abs(dot_jvp - dot_vjp) / max(abs(dot_vjp), 1e-12)
    assert jvp_vs_vjp_rel <= 1e-5, (dot_jvp, dot_vjp, jvp_vs_vjp_rel)

    xs_chk_idxs = list(range(8))
    h0_x0, dh_x0 = replay_single_token_fp32_tail(layers_f32, norm_f32, lm, c15_x, xs_chk_idxs, START_LAYER, dev, dw_chk)
    v_x = torch.randn(h0_x0.shape, generator=v_gen, dtype=torch.float32)
    dot_jvp_xs = float((v_x.double() * dh_x0.double()).sum().item())
    dot_vjp_xs = 0.0
    try:
        for li in UNION6_LAYERS:
            layers_f32[li - START_LAYER].self_attn.q_proj.weight.requires_grad_(True)
        with torch.enable_grad():
            h_rev_x, _ = replay_single_token_fp32_tail(
                layers_f32, norm_f32, lm, c15_x, xs_chk_idxs, START_LAYER, dev, None, enable_grad=True,
            )
            (v_x.to(dev) * h_rev_x).sum().backward()
        for li, dw_full in dw_chk.items():
            gr = layers_f32[li - START_LAYER].self_attn.q_proj.weight.grad
            dot_vjp_xs += float((gr.detach().double() * dw_full.double()).sum().item())
            del gr
    finally:
        for li in UNION6_LAYERS:
            layers_f32[li - START_LAYER].self_attn.q_proj.weight.grad = None
            layers_f32[li - START_LAYER].self_attn.q_proj.weight.requires_grad_(False)
    jvp_vs_vjp_xs_rel = abs(dot_jvp_xs - dot_vjp_xs) / max(abs(dot_vjp_xs), 1e-12)
    assert jvp_vs_vjp_xs_rel <= 1e-5, (dot_jvp_xs, dot_vjp_xs, jvp_vs_vjp_xs_rel)
    print(f"  [JVP vs VJP PARITY OK] multi_pos_rel={jvp_vs_vjp_rel:.3e} | xstruct_rel={jvp_vs_vjp_xs_rel:.3e}", flush=True)
    del dw_chk, dw_full, h0_b0, dh_b0, v_h, h_rev, h0_x0, dh_x0, v_x, h_rev_x

    # Helper: extract all h0 (or (h0, dh) via JVP) over R0 (wt2, chat, xstruct) or fresh_chat
    def _extract_r0(dw_map: dict[int, Any] | None) -> tuple[dict[str, Any], dict[str, Any] | None]:
        hp_d: dict[str, Any] = {}
        ht_d: dict[str, Any] | None = {} if dw_map is not None else None
        for nm, blks, plists in (("wt2", b15_w, pos_wt2), ("chat", b15_c, pos_chat)):
            ps, ts = [], []
            for blk, pl in zip(blks, plists):
                hp, ht = replay_selected_pos_fp32_tail(layers_f32, norm_f32, lm, blk, pl, START_LAYER, dev, dw_map)
                ps.append(hp)
                if dw_map is not None:
                    ts.append(ht)
            hp_d[nm] = torch.cat(ps, dim=0)
            if dw_map is not None:
                ht_d[nm] = torch.cat(ts, dim=0)
        ps_x, ts_x = [], []
        ng = int(c15_x["n"])
        for st in range(0, ng, 32):
            ix = list(range(st, min(ng, st + 32)))
            hp, ht = replay_single_token_fp32_tail(layers_f32, norm_f32, lm, c15_x, ix, START_LAYER, dev, dw_map)
            ps_x.append(hp)
            if dw_map is not None:
                ts_x.append(ht)
        hp_d["xstruct"] = torch.cat(ps_x, dim=0)
        if dw_map is not None:
            ht_d["xstruct"] = torch.cat(ts_x, dim=0)
        return hp_d, ht_d

    def _extract_fresh(dw_map: dict[int, Any] | None) -> tuple[Any, Any | None]:
        ps, ts = [], []
        for blk, pl in zip(b15_f, pos_fresh):
            hp, ht = replay_selected_pos_fp32_tail(layers_f32, norm_f32, lm, blk, pl, START_LAYER, dev, dw_map)
            ps.append(hp)
            if dw_map is not None:
                ts.append(ht)
        return torch.cat(ps, dim=0), (torch.cat(ts, dim=0) if dw_map is not None else None)

    # Precompute exact untouched h0 for R0 and fresh_chat + assert zero controls!
    h0_r0, _ = _extract_r0(None)
    h0_fr, _ = _extract_fresh(None)
    assert all(int(h0_r0[p].shape[0]) == EXPECTED_R0_POS_COUNTS[p] for p in R0_PARTS)
    assert int(h0_fr.shape[0]) == n_pos_f

    # Zero-control checks (R2b, R3, R4 with empty delta == 0.0)
    _, dh0_r0 = _extract_r0({})
    _, dh0_fr = _extract_fresh({})
    zc_r2 = sum(w_parts[p] * fp32_jvp_kl_quad_from_hidden(h0_r0[p], dh0_r0[p], W_f32, sc_val, temps=(1.0,))[1.0] for p in R0_PARTS)
    zc_r3 = fp32_jvp_kl_quad_from_hidden(h0_fr, dh0_fr, W_f32, sc_val, temps=(1.0,))[1.0]
    zc_r4 = fp32_true_kl_from_hidden(h0_fr, h0_fr, W_f32, sc_val, temps=(1.0,))["kl_by_temp"][1.0]
    assert zc_r2 == 0.0 and zc_r3 == 0.0 and zc_r4 == 0.0, (zc_r2, zc_r3, zc_r4)
    del dh0_r0, dh0_fr

    # Centered FD cross-check audit on W@500 s101 & W2@1000 s101 (R2b full R0 mixture, e=1e-3 & 5e-4)
    fd_crosscheck: dict[str, Any] = {}
    for b_chk in ("W@500", "W2@1000"):
        dq_c = deltas[b_chk][101]
        dw_c = _build_full_layer_tangent_map(dq_c, dev)
        _, dh_c = _extract_r0(dw_c)
        jvp_v = sum(w_parts[p] * fp32_jvp_kl_quad_from_hidden(h0_r0[p], dh_c[p], W_f32, sc_val, temps=(1.0,))[1.0] for p in R0_PARTS)
        del dw_c, dh_c
        fd_e: dict[str, float] = {}
        for eps in FD_EPS_PAIR:
            sd0_mod.apply_scaled_delta_fp32_tail(layers_f32, orig_q_f32, START_LAYER, dq_c, +eps, dev)
            hp_c, _ = _extract_r0(None)
            sd0_mod.apply_scaled_delta_fp32_tail(layers_f32, orig_q_f32, START_LAYER, dq_c, -eps, dev)
            hm_c, _ = _extract_r0(None)
            sd0_mod.apply_scaled_delta_fp32_tail(layers_f32, orig_q_f32, START_LAYER, {}, 0.0, dev)
            assert sd0_mod.verify_fp32_untargeted_exact(layers_f32, orig_q_f32, START_LAYER, ()) is True
            fd_e[f"e_{eps:.0e}"] = sum(w_parts[p] * fp32_fd_kl_quad_from_hidden(h0_r0[p], hp_c[p], hm_c[p], W_f32, sc_val, eps) for p in R0_PARTS)
            del hp_c, hm_c
        v1, v2 = fd_e["e_1e-03"], fd_e["e_5e-04"]
        rel_pair = abs(v1 - v2) / max(abs(v2), 1e-30)
        fd_crosscheck[f"{b_chk}_s101"] = {
            "jvp": float(f"{jvp_v:.8e}"),
            "fd_1e-3": float(f"{v1:.8e}"),
            "fd_5e-4": float(f"{v2:.8e}"),
            "rel_diff_1e3_vs_5e4": float(f"{rel_pair:.3e}"),
            "fd_pair_within_1e3": bool(rel_pair <= FD_REL_TOL),
            "rel_diff_fd1e3_vs_jvp": float(f"{abs(v1 - jvp_v) / max(abs(jvp_v), 1e-30):.3e}"),
            "rel_diff_fd5e4_vs_jvp": float(f"{abs(v2 - jvp_v) / max(abs(jvp_v), 1e-30):.3e}"),
        }
    print(f"  [FD CROSS-CHECK] W@500={fd_crosscheck['W@500_s101']} | W2@1000={fd_crosscheck['W2@1000_s101']}", flush=True)

    # Step 2a: R2a (sum of 6 single-head exact quadratics) & R2b (joint 6-head exact quadratic) on exact R0 mixture & parts
    print("[PHASE 2a] Running R2a (6 single-head JVPs) & R2b (joint JVP) across all 12 deltas on R0...", flush=True)
    r2a_mix_vals: dict[str, list[float]] = {b: [] for b in BUILDS_4}
    r2a_part_vals: dict[str, dict[str, list[float]]] = {p: {b: [] for b in BUILDS_4} for p in R0_PARTS}
    r2a_per_head: dict[str, dict[str, list[float]]] = {b: {f"L{l}H{h}": [] for l, h in UNION6} for b in BUILDS_4}
    r2b_mix_vals: dict[str, list[float]] = {b: [] for b in BUILDS_4}
    r2b_part_vals: dict[str, dict[str, list[float]]] = {p: {b: [] for b in BUILDS_4} for p in R0_PARTS}
    r2b_temp_mix: dict[str, dict[str, list[float]]] = {f"T{T}": {b: [] for b in BUILDS_4} for T in TEMPS_PROXY}

    for b in BUILDS_4:
        for s in SEEDS_3:
            dq = deltas[b][s]
            # R2a: 6 single-head exact JVPs
            part_sum_h = {p: 0.0 for p in R0_PARTS}
            for lh in UNION6:
                dw_1 = _build_full_layer_tangent_map({lh: dq[lh]}, dev)
                _, dh_1 = _extract_r0(dw_1)
                hmix = 0.0
                for p in R0_PARTS:
                    qv = fp32_jvp_kl_quad_from_hidden(h0_r0[p], dh_1[p], W_f32, sc_val, temps=(1.0,))[1.0]
                    part_sum_h[p] += qv
                    hmix += w_parts[p] * qv
                r2a_per_head[b][f"L{lh[0]}H{lh[1]}"].append(hmix)
                del dw_1, dh_1
            for p in R0_PARTS:
                r2a_part_vals[p][b].append(part_sum_h[p])
            r2a_mix_vals[b].append(sum(w_parts[p] * part_sum_h[p] for p in R0_PARTS))

            # R2b: joint 6-head exact JVP (+ temperature-cushion proxies T=1.5, 2.0)
            dw_j = _build_full_layer_tangent_map(dq, dev)
            _, dh_j = _extract_r0(dw_j)
            mix_by_t = {float(T): 0.0 for T in TEMPS_PROXY}
            for p in R0_PARTS:
                qt = fp32_jvp_kl_quad_from_hidden(h0_r0[p], dh_j[p], W_f32, sc_val, temps=TEMPS_PROXY)
                r2b_part_vals[p][b].append(qt[1.0])
                for T in TEMPS_PROXY:
                    mix_by_t[float(T)] += w_parts[p] * qt[float(T)]
            r2b_mix_vals[b].append(mix_by_t[1.0])
            for T in TEMPS_PROXY:
                r2b_temp_mix[f"T{T}"][b].append(mix_by_t[float(T)])
            del dw_j, dh_j
        print(
            f"  [R2 {b:7s}] R2a={np.mean(r2a_mix_vals[b]):.4e} R2b={np.mean(r2b_mix_vals[b]):.4e} "
            f"(wt2={np.mean(r2b_part_vals['wt2'][b]):.4e} chat={np.mean(r2b_part_vals['chat'][b]):.4e} xs={np.mean(r2b_part_vals['xstruct'][b]):.4e})",
            flush=True,
        )

    # R2b on secant deltas (report-only lookahead proxy)
    r2b_secant_vals: list[float] = []
    for s in SEEDS_3:
        dw_sc = _build_full_layer_tangent_map(secant_deltas[s], dev)
        _, dh_sc = _extract_r0(dw_sc)
        r2b_secant_vals.append(sum(w_parts[p] * fp32_jvp_kl_quad_from_hidden(h0_r0[p], dh_sc[p], W_f32, sc_val, temps=(1.0,))[1.0] for p in R0_PARTS))
        del dw_sc, dh_sc

    # Step 2b: R3 (exact joint JVP on fresh chat pool) & R4 (true fp32 KL on exact same fresh chat pool)
    print(f"[PHASE 2b] Running R3 (exact JVP) & R4 (true fp32 KL) on fresh chat pool ({n_pos_f} pos)...", flush=True)
    r3_vals: dict[str, list[float]] = {b: [] for b in BUILDS_4}
    r3_temp: dict[str, dict[str, list[float]]] = {f"T{T}": {b: [] for b in BUILDS_4} for T in TEMPS_PROXY}
    r4_vals: dict[str, list[float]] = {b: [] for b in BUILDS_4}
    r4_temp: dict[str, dict[str, list[float]]] = {f"T{T}": {b: [] for b in BUILDS_4} for T in TEMPS_PROXY}
    r4_arg_match: dict[str, list[float]] = {b: [] for b in BUILDS_4}

    for b in BUILDS_4:
        for s in SEEDS_3:
            dq = deltas[b][s]
            # R3: exact joint JVP at theta_0
            dw_j = _build_full_layer_tangent_map(dq, dev)
            _, dh_f = _extract_fresh(dw_j)
            qt_f = fp32_jvp_kl_quad_from_hidden(h0_fr, dh_f, W_f32, sc_val, temps=TEMPS_PROXY)
            r3_vals[b].append(qt_f[1.0])
            for T in TEMPS_PROXY:
                r3_temp[f"T{T}"][b].append(qt_f[float(T)])
            del dw_j, dh_f

            # R4: true fp32 KL (apply full delta scale=1.0, assert untargeted exact, restore)
            sd0_mod.apply_scaled_delta_fp32_tail(layers_f32, orig_q_f32, START_LAYER, dq, 1.0, dev)
            assert sd0_mod.verify_fp32_untargeted_exact(layers_f32, orig_q_f32, START_LAYER, UNION6) is True
            ht_f, _ = _extract_fresh(None)
            sd0_mod.apply_scaled_delta_fp32_tail(layers_f32, orig_q_f32, START_LAYER, {}, 0.0, dev)
            assert sd0_mod.verify_fp32_untargeted_exact(layers_f32, orig_q_f32, START_LAYER, ()) is True
            rk = fp32_true_kl_from_hidden(h0_fr, ht_f, W_f32, sc_val, temps=TEMPS_PROXY)
            r4_vals[b].append(rk["kl_by_temp"][1.0])
            for T in TEMPS_PROXY:
                r4_temp[f"T{T}"][b].append(rk["kl_by_temp"][float(T)])
            r4_arg_match[b].append(round(float(rk["tok_argmax_match_rate"]), 6))
            del ht_f
        print(
            f"  [R3/R4 {b:7s}] R3={np.mean(r3_vals[b]):.4e} R4={np.mean(r4_vals[b]):.4e} "
            f"(R4/R3={np.mean(r4_vals[b])/np.mean(r3_vals[b]):.3f}x, chat50={np.mean(chat50_true[b]):.4e})",
            flush=True,
        )

    # Clean GPU unload + verify all 12 saved deltas untouched post-run
    del _check_sliced_vs_full, _extract_r0, _extract_fresh
    del layers_f32, norm_f32, W_f32, orig_q_f32, h0_r0, h0_fr, c15_x, b15_w, b15_c, b15_f, lm, softcap
    gc.collect()
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    resid_mb = round(torch.cuda.memory_allocated(dev) / (1024.0 * 1024.0), 2)
    assert resid_mb < 128.0, f"Residual VRAM {resid_mb} MB >= 128 MB"

    for b in BUILDS_4:
        for s in SEEDS_3:
            assert old_s2.sha256_file(dpaths[b][s]) == EXPECTED_DELTA_SHAS[b][s]

    # ==== PHASE 3: Summarize rungs, attribution chain, official label & blind referee ====
    rungs: dict[str, Any] = {
        "R0_stored_93e324f1": _summarize_rung(r0_stored_vals, chat50_true, {"per_head_seeds": r0_stored_per_head}),
        "R0_parts_weighted_sum": _summarize_rung(r0_wsum_vals, chat50_true, {"note": "sum_p w_p * R0_p (exposes cross-part Kronecker mixing vs R0_stored)"}),
        "R0_part_wt2": _summarize_rung(r0_part_vals["wt2"], chat50_true),
        "R0_part_chat": _summarize_rung(r0_part_vals["chat"], chat50_true),
        "R0_part_xstruct": _summarize_rung(r0_part_vals["xstruct"], chat50_true),
        "R1_ekfac_mix": _summarize_rung(r1_mix_vals, chat50_true, {"mc_samples": R0_MC_SAMPLES, "seed": SEED_R0_KFAC_MC, "per_head_seeds": r1_per_head}),
        "R1_ekfac_part_wt2": _summarize_rung(r1_part_vals["wt2"], chat50_true),
        "R1_ekfac_part_chat": _summarize_rung(r1_part_vals["chat"], chat50_true),
        "R1_ekfac_part_xstruct": _summarize_rung(r1_part_vals["xstruct"], chat50_true),
        "R1_ekfac_M8_variance_check": _summarize_rung(r1_m8_vals, chat50_true, {"mc_samples": KD_R1_M8_SAMPLES, "seed": SEED_KD_R1_M8}),
        "R2a_exact_single_head_sum_mix": _summarize_rung(r2a_mix_vals, chat50_true, {"method": "exact_fp32_forward_ad_jvp", "per_head_seeds": r2a_per_head}),
        "R2a_exact_part_wt2": _summarize_rung(r2a_part_vals["wt2"], chat50_true),
        "R2a_exact_part_chat": _summarize_rung(r2a_part_vals["chat"], chat50_true),
        "R2a_exact_part_xstruct": _summarize_rung(r2a_part_vals["xstruct"], chat50_true),
        "R2b_exact_joint_mix": _summarize_rung(r2b_mix_vals, chat50_true, {"method": "exact_fp32_forward_ad_jvp"}),
        "R2b_exact_part_wt2": _summarize_rung(r2b_part_vals["wt2"], chat50_true),
        "R2b_exact_part_chat": _summarize_rung(r2b_part_vals["chat"], chat50_true),
        "R2b_exact_part_xstruct": _summarize_rung(r2b_part_vals["xstruct"], chat50_true),
        "R3_exact_joint_fresh_chat": _summarize_rung(r3_vals, chat50_true, {"method": "exact_fp32_forward_ad_jvp", "n_positions": n_pos_f}),
        "R4_true_fp32_kl_fresh_chat": _summarize_rung(r4_vals, chat50_true, {"n_positions": n_pos_f, "tok_argmax_match_rate": r4_arg_match}),
        "R5_oracle_midpoint_kfac_W500": _summarize_rung(r5_mid_vals, chat50_true, {"report_only_ceiling": True}),
        "R5_oracle_path_avg_0p5F0_0p5FW500": _summarize_rung(r5_path_vals, chat50_true, {"report_only_ceiling": True}),
        "R5_oracle_midpoint_part_wt2": _summarize_rung(r5_part_vals["wt2"], chat50_true),
        "R5_oracle_midpoint_part_chat": _summarize_rung(r5_part_vals["chat"], chat50_true),
        "R5_oracle_midpoint_part_xstruct": _summarize_rung(r5_part_vals["xstruct"], chat50_true),
    }

    def _rat(rk: str) -> float:
        return float(rungs[rk]["ratio_w2_1000_over_w_500_unrounded"])

    true_c50_rat = float(np.mean(chat50_true["W2@1000"])) / float(np.mean(chat50_true["W@500"]))
    attribution = {
        "true_chat50_ratio_w2_1000_over_w_500": round(true_c50_rat, 6),
        "rung_ratios_summary": {
            "R0_stored": round(_rat("R0_stored_93e324f1"), 6),
            "R0_parts_weighted_sum": round(_rat("R0_parts_weighted_sum"), 6),
            "R1_ekfac_mix": round(_rat("R1_ekfac_mix"), 6),
            "R2a_exact_single_head_mix": round(_rat("R2a_exact_single_head_sum_mix"), 6),
            "R2b_exact_joint_mix": round(_rat("R2b_exact_joint_mix"), 6),
            "R2b_exact_chat_part": round(_rat("R2b_exact_part_chat"), 6),
            "R3_exact_joint_fresh_chat": round(_rat("R3_exact_joint_fresh_chat"), 6),
            "R4_true_fp32_kl_fresh_chat": round(_rat("R4_true_fp32_kl_fresh_chat"), 6),
            "R5_oracle_midpoint": round(_rat("R5_oracle_midpoint_kfac_W500"), 6),
            "R5_oracle_path_avg": round(_rat("R5_oracle_path_avg_0p5F0_0p5FW500"), 6),
        },
        "descriptive_gaps": {
            "kronecker_error_within_heads_R0_to_R1": {"delta_ratio": round(_rat("R1_ekfac_mix") - _rat("R0_stored_93e324f1"), 6), "mult": round(_rat("R1_ekfac_mix") / _rat("R0_stored_93e324f1"), 6)},
            "kronecker_error_within_heads_R1_to_R2a": {"delta_ratio": round(_rat("R2a_exact_single_head_sum_mix") - _rat("R1_ekfac_mix"), 6), "mult": round(_rat("R2a_exact_single_head_sum_mix") / _rat("R1_ekfac_mix"), 6)},
            "kronecker_error_within_heads_total_R0_to_R2a": {"delta_ratio": round(_rat("R2a_exact_single_head_sum_mix") - _rat("R0_stored_93e324f1"), 6), "mult": round(_rat("R2a_exact_single_head_sum_mix") / _rat("R0_stored_93e324f1"), 6)},
            "cross_head_terms_R2a_to_R2b": {"delta_ratio": round(_rat("R2b_exact_joint_mix") - _rat("R2a_exact_single_head_sum_mix"), 6), "mult": round(_rat("R2b_exact_joint_mix") / _rat("R2a_exact_single_head_sum_mix"), 6)},
            "mixture_dilution_R2b_mix_to_R2b_chat": {"delta_ratio": round(_rat("R2b_exact_part_chat") - _rat("R2b_exact_joint_mix"), 6), "mult": round(_rat("R2b_exact_part_chat") / _rat("R2b_exact_joint_mix"), 6)},
            "chat_pool_mismatch_R2b_chat_to_R3": {"delta_ratio": round(_rat("R3_exact_joint_fresh_chat") - _rat("R2b_exact_part_chat"), 6), "mult": round(_rat("R3_exact_joint_fresh_chat") / _rat("R2b_exact_part_chat"), 6)},
            "beyond_quadratic_R3_to_R4": {"delta_ratio": round(_rat("R4_true_fp32_kl_fresh_chat") - _rat("R3_exact_joint_fresh_chat"), 6), "mult": round(_rat("R4_true_fp32_kl_fresh_chat") / _rat("R3_exact_joint_fresh_chat"), 6)},
            "pool_to_chat50_R4_to_chat50": {"delta_ratio": round(true_c50_rat - _rat("R4_true_fp32_kl_fresh_chat"), 6), "mult": round(true_c50_rat / _rat("R4_true_fp32_kl_fresh_chat"), 6)},
            "oracle_midpoint_R0_to_R5_mid": {"delta_ratio": round(_rat("R5_oracle_midpoint_kfac_W500") - _rat("R0_stored_93e324f1"), 6), "mult": round(_rat("R5_oracle_midpoint_kfac_W500") / _rat("R0_stored_93e324f1"), 6)},
        },
    }

    labels, referee = classify_item_kd_and_score_referee(
        ratio_r1=_rat("R1_ekfac_mix"),
        ratio_r2a=_rat("R2a_exact_single_head_sum_mix"),
        ratio_r2b=_rat("R2b_exact_joint_mix"),
        r1_mean_seed_ratio=float(rungs["R1_ekfac_mix"]["mean_of_seed_ratios_unrounded"]),
        r2a_mean_seed_ratio=float(rungs["R2a_exact_single_head_sum_mix"]["mean_of_seed_ratios_unrounded"]),
        r2b_mean_seed_ratio=float(rungs["R2b_exact_joint_mix"]["mean_of_seed_ratios_unrounded"]),
    )

    report = {
        "status": "OK",
        "schema_version": EVAL_SCHEMA_VERSION,
        "experiment": "item_kd_w2_drift_leak_attribution",
        "authority_ref": "AUTHOR'S NOTE 2026-12-09 06:55 PT Item KD",
        "model_chat": f"google/gemma-4-E2B-it@{REV_E2B_IT}",
        "open_book_disclaimer": (
            "Exploratory forward-only chat-model curvature diagnostic (0 training, 0 paper/ diffs, zero raw text stored). "
            "No rung reads chat50 items; chat50 reference KL values are loaded strictly from committed reports 0ad7ba28, 6b63e9d1, and dadfd689."
        ),
        "zero_text_stored": True,
        "q_row_only_deltas_asserted": True,
        "allow_tf32": False,
        "scale_convention": (
            "Stored K-FAC penalty `final_fisher_pen_all` (`tb_mod.fisher_quad_penalty`) equals "
            "`sum_{h in UNION6} 0.5 * Tr(dW_h^T G_h dW_h A_l)`, which already includes the 0.5 factor on the KL "
            "quadratic scale `0.5 * Delta^T F Delta`. Every rung R0..R5 is evaluated on this exact 0.5 * Delta^T F Delta / KL "
            "scale so that `rung / true_chat50_KL ~ 1.0` when exact. R2a, R2b, R3, and R4 run in IEEE fp32 (`allow_tf32=False`) "
            "on post-softcap (`30.0`) logits using exact forward-mode AD JVP (`torch.autograd.forward_ad`)."
        ),
        "heads": [f"L{l}H{h}" for l, h in UNION6],
        "n_params": EXPECTED_U6B_PARAMS,
        "builds_scored": list(BUILDS_4),
        "seeds": {
            "eval_seeds": list(SEEDS_3),
            "r0_r1_r5_kfac_mc_seed_reused": SEED_R0_KFAC_MC,
            "r0_r1_r5_mc_samples": R0_MC_SAMPLES,
            "r1_m8_variance_check_seed": SEED_KD_R1_M8,
            "r1_m8_mc_samples": KD_R1_M8_SAMPLES,
            "vjp_parity_probe_seed": SEED_KD_VJP_CHECK,
        },
        "r0_mixture_spec": {
            "pos_counts": EXPECTED_R0_POS_COUNTS,
            "total_pos": EXPECTED_R0_TOTAL_POS,
            "weights": {p: round(w_parts[p], 6) for p in R0_PARTS},
            "pool_hashes": pool_hashes,
        },
        "fresh_chat_pool_audit_R3_R4": fresh_audit,
        "upstream_hashes": {
            "ext_kfac_93e324f1": EXPECTED_EXT_KFAC_SHA,
            "u6b_report": EXPECTED_U6B_REP_SHA,
            "w_report": EXPECTED_W_REP_SHA,
            "w2_report": EXPECTED_W2_REP_SHA,
            "chat_held_prompts_jsonl": EXPECTED_CHAT_HELD_PROMPTS_SHA,
            "deltas_12": {b: {f"s{s}": EXPECTED_DELTA_SHAS[b][s] for s in SEEDS_3} for b in BUILDS_4},
        },
        "delta_l2_norms": {
            b: {
                "mean": round(float(np.mean([inp["delta_l2s"][b][s] for s in SEEDS_3])), 5),
                "seeds": [round(inp["delta_l2s"][b][s], 5) for s in SEEDS_3],
            }
            for b in BUILDS_4
        },
        "committed_true_chat50_kl": {
            b: {
                "mean": float(f"{float(np.mean(chat50_true[b])):.8e}"),
                "seeds": chat50_true[b],
            }
            for b in BUILDS_4
        },
        "kfac_psd_audit_union6_93e324f1": inp["psd_audit"],
        "parity_and_controls": {
            "r0_stored_max_rel_diff_vs_12_committed_fpens": float(f"{max_rel_fpen:.3e}"),
            "r0_rebuilt_max_rel_diff_vs_93e324f1": float(f"{max_rel_93:.3e}"),
            "r0_rebuilt_rel_diff_A": {k: float(f"{v:.3e}") for k, v in rel_a_93.items()},
            "r0_rebuilt_rel_diff_G": {k: float(f"{v:.3e}") for k, v in rel_g_93.items()},
            "sliced_q_vs_full_seq_fp32_max_rel_l2": float(f"{max_sliced_rel_l2:.3e}"),
            "sliced_q_vs_full_seq_fp32_max_abs_diff": float(f"{max_sliced_diff:.3e}"),
            "sliced_q_vs_full_seq_fp32_max_kl_err": float(f"{max_sliced_kl_err:.3e}"),
            "jvp_vs_reverse_vjp_rel_err": float(f"{jvp_vs_vjp_rel:.3e}"),
            "jvp_vs_reverse_vjp_xstruct_rel_err": float(f"{jvp_vs_vjp_xs_rel:.3e}"),
            "zero_controls_r2_r3_r4": {"R2": zc_r2, "R3": zc_r3, "R4": zc_r4},
            "centered_fd_crosscheck_s101": fd_crosscheck,
            "all_12_saved_deltas_untouched_post_run": True,
        },
        "labels_0655pt": labels,
        "referee_scorecard_0655pt": referee,
        "attribution_0655pt": attribution,
        "rungs": rungs,
        "report_only_extras": {
            "temperature_cushion_proxies": {
                "R2b_mix_by_temp": {tk: _summarize_rung(tv, chat50_true) for tk, tv in r2b_temp_mix.items()},
                "R3_fresh_chat_by_temp": {tk: _summarize_rung(tv, chat50_true) for tk, tv in r3_temp.items()},
                "R4_true_kl_fresh_chat_by_temp": {tk: _summarize_rung(tv, chat50_true) for tk, tv in r4_temp.items()},
            },
            "lookahead_secant_proxy": {
                "note": "Delta_secant = Delta(W2@1000) - Delta(W2@500), scored under R0, R1, R2b, and R5_midpoint (no label).",
                "secant_delta_l2": secant_l2,
                "cos_W500_vs_W2_1000": cos_w500_w2_1000,
                "cos_W2_500_vs_W2_1000": cos_w2_500_w2_1000,
                "R0_on_secant_seeds": [float(f"{x:.8e}") for x in r0_secant_vals],
                "R0_on_secant_mean": float(f"{float(np.mean(r0_secant_vals)):.8e}"),
                "R1_on_secant_seeds": [float(f"{x:.8e}") for x in r1_secant_vals],
                "R1_on_secant_mean": float(f"{float(np.mean(r1_secant_vals)):.8e}"),
                "R2b_on_secant_seeds": [float(f"{x:.8e}") for x in r2b_secant_vals],
                "R2b_on_secant_mean": float(f"{float(np.mean(r2b_secant_vals)):.8e}"),
                "R5_mid_on_secant_seeds": [float(f"{x:.8e}") for x in r5_secant_vals],
                "R5_mid_on_secant_mean": float(f"{float(np.mean(r5_secant_vals)):.8e}"),
                "R5_mid_over_R0_on_secant": round(float(np.mean(r5_secant_vals)) / max(float(np.mean(r0_secant_vals)), 1e-30), 6),
            },
        },
        "env": {"python": platform.python_version()},
        "post_unload_vram_mb": resid_mb,
        "elapsed_sec": round(time.time() - t0, 2),
        "script_sha256": old_s2.sha256_file(Path(__file__)),
    }

    rep_str = json.dumps(report, allow_nan=False)
    iw_mod._assert_no_privacy_leak(rep_str, "item_kd_report")
    old_s2.atomic_write_json(rep_path, report)
    rsha = old_s2.sha256_file(rep_path)
    print(
        f"\n[DONE ITEM KD] {rep_path.name} ({rep_path.stat().st_size} B, SHA={rsha}) in {report['elapsed_sec']:.1f}s | "
        f"KD_STEP0_FIX_EXISTS={labels['KD_STEP0_FIX_EXISTS']} | "
        f"R0={_rat('R0_stored_93e324f1'):.3f}x R1={_rat('R1_ekfac_mix'):.3f}x R2a={_rat('R2a_exact_single_head_sum_mix'):.3f}x "
        f"R2b={_rat('R2b_exact_joint_mix'):.3f}x R2b_chat={_rat('R2b_exact_part_chat'):.3f}x "
        f"R3={_rat('R3_exact_joint_fresh_chat'):.3f}x R4={_rat('R4_true_fp32_kl_fresh_chat'):.3f}x "
        f"R5m={_rat('R5_oracle_midpoint_kfac_W500'):.3f}x (true chat50={true_c50_rat:.3f}x) | "
        f"ref={referee['score_str']} | post_vram={resid_mb:.2f} MB",
        flush=True,
    )


def main() -> None:
    ap = argparse.ArgumentParser(description="Item KD: W2 drift-leak curvature ladder (forward-only, zero training).")
    ap.add_argument("--mode", choices=("self_test", "run"), required=True)
    ap.add_argument("--report-path", default=None)
    args = ap.parse_args()
    if args.mode == "self_test":
        mode_self_test()
    else:
        mode_run(args)


if __name__ == "__main__":
    main()
