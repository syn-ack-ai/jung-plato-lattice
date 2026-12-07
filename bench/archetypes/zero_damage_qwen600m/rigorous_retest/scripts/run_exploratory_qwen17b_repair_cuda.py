#!/usr/bin/env python3
"""Item 5 (~07:50 PT) / Item 3 (~06:15 PT): REPAIR ON THE 1.7B (Qwen3-1.7B-Base).

Authorities:
  - AUTHOR'S NOTE (2026-12-07 ~07:50 PT) Item 5 -> (~06:15 PT) Item 3 (first sub-item)
  - AUTHOR'S NOTE (2026-12-06 ~10:16 PT) Item 5 (TOP4 + CTRL4, 3 seeds, readings, WT2/HE/MBPP cost)
  - AUTHOR'S NOTE (2026-12-06 ~11:43 PT) Item 4 (add lookup_3assign A2 beside screen)
  - AUTHOR'S NOTE (2026-12-06 ~12:10 PT) Items 2-3 (V1/V2 TRACKS_SCOPE >=0.90; shared-index observation)
  - AUTHOR'S NOTE (2026-12-06 ~13:58 PT) Items 1-2 (SAME2={L19H4,L19H5}, TOP2={L19H5,L20H14}, controls)
  - Default guarded mix rule: comment-stripped mix c67f00ed... (8,000 items, 0 eval overlap).

Important lineage lock: Qwen3-0.6B-Base and Qwen3-1.7B-Base share head addresses
(ADDRESS MATCH = SHARED_LAYOUT, r=0.95-0.97, 7b15083) and are ONE lineage, NOT
independent witnesses.

Power & memory discipline:
  - Strictly ONE model loaded on GPU at a time (toggleable sparse Q/K forward hooks on
    q_proj / k_proj disabled under torch.inference_mode() for exact step-0 reference
    hidden states during top-32 KL).
  - Exact gathered top-32 do-no-harm KL loss (unit-tested against
    rt_mod.sync_mod.compute_do_no_harm_top32_kl to < 1e-5 in --mode self-test).
  - GPU strictly unloaded before Stage 3 CPU sandbox execution & bootstraps.
  - Per-seed delta saved immediately to persistent storage with resume skip-if-exists.

Zero raw text stored in JSON. Open-book scores only; HumanEval & MBPP are cost measures only.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import os
import sys
import time
from collections import Counter
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import run_exploratory_cue_or_rule_cuda as cor_mod  # noqa: E402
import run_exploratory_gap_census_and_teacher_aim_cuda as gc_mod  # noqa: E402
import run_exploratory_qwen06b_chooser_retrain as rt_mod  # noqa: E402
import run_exploratory_selective_repair_part1_cuda as p1_mod  # noqa: E402

bnd_mod = cor_mod.bnd_mod
cw_mod = cor_mod.cw_mod
fb_mod = cor_mod.fb_mod
ob_mod = cor_mod.ob_mod
wt_mod = cor_mod.wt_mod
aim_mod = cor_mod.aim_mod

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

REV_Q17 = "ea980cb0a6c2ae4b936e82123acc929f1cec04c1"
MODEL_TAG = f"Qwen/Qwen3-1.7B-Base@{REV_Q17}"

EXPECTED_BASE_MIX_SHA = "5f5641d5a10877c6150b9b6de07faec3ff51109da172980eb8ea5b557ff8c0c0"
EXPECTED_NC_MIX_SHA = "c67f00ed8b893bb26db4964b9e5f5c6b4004a139139049db58997ad9063e66c3"

D_MODEL_17B = 2048
HEAD_DIM_17B = 128
N_Q_HEADS_17B = 16
N_KV_HEADS_17B = 8
GQA_GROUP_17B = 2

FULL_STEPS = 500
FULL_WARMUP = 30
LR_TASK = 3e-4
SEEDS_3: tuple[int, ...] = (101, 102, 103)
SEED_17B_BOOT = 20261326  # fresh disjoint seed (prior max: 20261325)

# Top-4 from a3080870 qwen17b_chooser_head_ranking_for_repair.top12_by_all1280_either:
#   #1 L19H5 (kv2, 0.78835), #2 L20H14 (kv7, 0.76794),
#   #3 L19H13 (kv6, 0.45367), #4 L19H3 (kv1, 0.44522).
# (Note: top12_by_py_nr_either ranks L18H2 #3 instead of L19H3; logged in report.)
ARM_HEADS: dict[str, tuple[tuple[int, int], ...]] = {
    "SAME2": ((19, 4), (19, 5)),
    "CTRL2_same": ((19, 0), (19, 1)),
    "TOP2": ((19, 5), (20, 14)),
    "CTRL2_top": ((19, 0), (20, 4)),
    "TOP4": ((19, 3), (19, 5), (19, 13), (20, 14)),
    "CTRL4": ((19, 0), (19, 6), (19, 8), (20, 4)),
}
ARM_ORDER: tuple[str, ...] = (
    "SAME2",
    "CTRL2_same",
    "TOP2",
    "CTRL2_top",
    "TOP4",
    "CTRL4",
)
# External sibling Q heads sharing a trained KV group (logged explicitly)
AFFECTED_SIBLINGS: dict[str, list[str]] = {
    "SAME2": [],
    "CTRL2_same": [],
    "TOP2": ["L19H4", "L20H15"],
    "CTRL2_top": ["L19H1", "L20H5"],
    "TOP4": ["L19H2", "L19H4", "L19H12", "L20H15"],
    "CTRL4": ["L19H1", "L19H7", "L19H9", "L20H5"],
}
ATTN_TRACK_HEADS: tuple[tuple[int, int], ...] = (
    (19, 3),
    (19, 4),
    (19, 5),
    (19, 13),
    (20, 14),
)

V4_DIR = SCRIPT_DIR.parent / "v4_reasoning_unlock"
OUT_JSON = V4_DIR / "exploratory_qwen17b_repair_report.json"

LINEAGE_LOCK = (
    "Qwen3-0.6B-Base and Qwen3-1.7B-Base share head addresses "
    "(ADDRESS MATCH = SHARED_LAYOUT, r=0.95 to 0.97, 7b15083) and are ONE lineage, "
    "NOT independent witnesses. Recorded as observed, no interpretation: two of the "
    "1.7B's top four chooser-type heads share layer and head index with the 0.6B "
    "(L19H5, L20H14)."
)
FP32_NOTE = (
    "Single-token accuracy uses the fp32 read-out, which matches fp64 on 400 of 400 items "
    "on 0.6B; the bf16 read-out matches on 379 (bs=32)."
)
OPEN_BOOK_NOTE = (
    "OPEN-BOOK SCORES ONLY: all look-up, census, scope, R1 and R2 numbers are closed-context "
    "open-book scores. HumanEval (164) and MBPP (427) are reported strictly as cost measures."
)
MIX_NOTE = (
    "Trained with the default comment-stripped guarded mix c67f00ed... (8,000 items: "
    "2,000 2-val + 2,000 3-val + 2,000 scope comment-free + 2,000 compute_inc, 0 eval overlap) "
    "per Author's Note default rule for new answer-trained arms. Note: the original ~10:16 PT "
    "OVER_APPLIES_AGAIN prediction (var_shadowing < 0.20) and ~13:58 PT L20H14_SAME_ROLE "
    "prediction (TOP2 <= SAME2 - 0.10 on compute_inc:A2) were written before the guarded mix "
    "included scope and compute_inc items; both labels are still computed exactly as specified."
)


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def head_kv_spec_17b(heads: tuple[tuple[int, int], ...]) -> dict[str, Any]:
    q_by_l: dict[int, list[int]] = {}
    kv_by_l: dict[int, list[int]] = {}
    hset = sorted(set(heads))
    for li, hh in hset:
        q_by_l.setdefault(li, []).append(hh)
        g = hh // GQA_GROUP_17B
        kv_by_l.setdefault(li, [])
        if g not in kv_by_l[li]:
            kv_by_l[li].append(g)
    n_q = sum(len(v) for v in q_by_l.values())
    n_kv = sum(len(v) for v in kv_by_l.values())
    n_params = (n_q + n_kv) * HEAD_DIM_17B * D_MODEL_17B
    ext_sibs: list[str] = []
    for li, gs in sorted(kv_by_l.items()):
        for g in gs:
            for hh in range(g * GQA_GROUP_17B, (g + 1) * GQA_GROUP_17B):
                if (li, hh) not in hset:
                    ext_sibs.append(f"L{li}H{hh}")
    return {
        "heads": [f"L{l}H{h}" for l, h in hset],
        "q_by_layer": {str(k): v for k, v in sorted(q_by_l.items())},
        "kv_by_layer": {str(k): v for k, v in sorted(kv_by_l.items())},
        "n_q_heads": n_q,
        "n_kv_groups": n_kv,
        "n_trainable_params": n_params,
        "external_kv_siblings": ext_sibs,
    }


def gathered_top32_kl_from_hidden(
    hs_stu: Any,
    hs_ref: Any,
    W_lm: Any,
    target_ids: Any,
    valid_mask: Any,
    top_k: int = 32,
) -> tuple[Any, int]:
    """Exact copy-correct do-no-harm top-k KL from hidden states without [B,T,V] backward graph."""
    import torch
    import torch.nn.functional as F

    top_r_list = []
    top_s_list = []
    bsz = int(hs_stu.shape[0])
    for bi in range(bsz):
        vm_b = valid_mask[bi, 1:].bool()
        if not vm_b.any():
            continue
        with torch.no_grad():
            lr_b = F.linear(hs_ref[bi, :-1, :], W_lm)
            cm_b = vm_b & (lr_b.argmax(dim=-1) == target_ids[bi, 1:])
            if not cm_b.any():
                continue
            tv_r, ti = torch.topk(lr_b[cm_b].float(), k=top_k, dim=-1)
            del lr_b
        hs_sel = hs_stu[bi, :-1, :][cm_b]  # [N_corr, D]
        w_sel = W_lm[ti]  # [N_corr, K, D]
        tv_s = torch.bmm(w_sel, hs_sel.unsqueeze(-1)).squeeze(-1).float()
        top_r_list.append(tv_r)
        top_s_list.append(tv_s)

    if not top_r_list:
        return hs_stu.sum() * 0.0, 0

    top_vals_r = torch.cat(top_r_list, dim=0)
    top_vals_s = torch.cat(top_s_list, dim=0)
    n_corr = int(top_vals_r.shape[0])

    p_r = F.softmax(top_vals_r, dim=-1)
    log_p_r = F.log_softmax(top_vals_r, dim=-1)
    log_p_s = F.log_softmax(top_vals_s, dim=-1)
    kl = torch.sum(p_r * (log_p_r - log_p_s), dim=-1).mean()
    return kl, n_corr


@contextmanager
def sparse_qk_hook_patch_17b(
    model: Any,
    heads: tuple[tuple[int, int], ...],
    device: Any,
):
    """Toggleable forward hooks on q_proj & k_proj adding sparse fp32 row deltas.

    When state['enabled'] is False, returns untouched base projection output (bitwise identical
    to step-0 reference model, allowing strictly ONE model loaded on GPU at a time).
    """
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    spec = head_kv_spec_17b(heads)
    q_by_l = {int(k): list(v) for k, v in spec["q_by_layer"].items()}
    kv_by_l = {int(k): list(v) for k, v in spec["kv_by_layer"].items()}
    target_layers = sorted(q_by_l.keys())
    hd = HEAD_DIM_17B
    dm = int(model.config.hidden_size)
    assert dm == D_MODEL_17B, f"Expected d_model={D_MODEL_17B}, got {dm}"

    dq_params: dict[tuple[int, int], nn.Parameter] = {}
    dk_params: dict[tuple[int, int], nn.Parameter] = {}
    all_params: list[nn.Parameter] = []
    for li in target_layers:
        attn = model.model.layers[li].self_attn
        assert attn.q_proj.bias is None and attn.k_proj.bias is None
        assert int(attn.head_dim) == hd
        for h in q_by_l[li]:
            p = nn.Parameter(torch.zeros(hd, dm, dtype=torch.float32, device=device))
            dq_params[(li, h)] = p
            all_params.append(p)
        for g in kv_by_l[li]:
            p = nn.Parameter(torch.zeros(hd, dm, dtype=torch.float32, device=device))
            dk_params[(li, g)] = p
            all_params.append(p)

    state = {"enabled": True}
    hooks: list[Any] = []
    try:
        for li in target_layers:
            attn = model.model.layers[li].self_attn
            qhs = q_by_l[li]
            kvs = kv_by_l[li]

            def _mk_q(layer_i: int, qhl: list[int]):
                def _hk(_mod: Any, args: tuple[Any, ...], out: Any) -> Any:
                    if not state["enabled"]:
                        return out
                    x = args[0]
                    dt = out.dtype
                    sl = list(out.split(hd, dim=-1))
                    for hh in qhl:
                        sl[hh] = sl[hh] + F.linear(x, dq_params[(layer_i, hh)].to(dt))
                    return torch.cat(sl, dim=-1)
                return _hk

            def _mk_k(layer_i: int, kvl: list[int]):
                def _hk(_mod: Any, args: tuple[Any, ...], out: Any) -> Any:
                    if not state["enabled"]:
                        return out
                    x = args[0]
                    dt = out.dtype
                    sl = list(out.split(hd, dim=-1))
                    for gg in kvl:
                        sl[gg] = sl[gg] + F.linear(x, dk_params[(layer_i, gg)].to(dt))
                    return torch.cat(sl, dim=-1)
                return _hk

            hooks.append(attn.q_proj.register_forward_hook(_mk_q(li, qhs)))
            hooks.append(attn.k_proj.register_forward_hook(_mk_k(li, kvs)))

        yield {
            "params": all_params,
            "dq": dq_params,
            "dk": dk_params,
            "state": state,
            "spec": spec,
        }
    finally:
        for hk in hooks:
            hk.remove()


def decide_repair_replicates(
    rep_mean: float, ctrl_mean: float, unt: float
) -> dict[str, Any]:
    if rep_mean + 1e-12 >= 0.90 and ctrl_mean < 0.60 - 1e-12:
        label = "REPAIR_REPLICATES"
    elif (rep_mean - unt) < 0.05:
        label = "NO_REPLICATION"
    else:
        label = "PARTIAL"
    return {
        "label": label,
        "rep_mean": round(float(rep_mean), 5),
        "ctrl_mean": round(float(ctrl_mean), 5),
        "untouched": round(float(unt), 5),
        "lift_vs_unt": round(float(rep_mean - unt), 5),
        "margin_vs_ctrl": round(float(rep_mean - ctrl_mean), 5),
        "clause_rep_ge_090": bool(rep_mean + 1e-12 >= 0.90),
        "clause_ctrl_lt_060": bool(ctrl_mean < 0.60 - 1e-12),
    }


def decide_same_address_carries(
    same2_mean: float, ctrl_mean: float, unt: float
) -> dict[str, Any]:
    lift = same2_mean - unt
    margin = same2_mean - ctrl_mean
    ok = (lift + 1e-12 >= 0.20) and (margin + 1e-12 >= 0.15)
    return {
        "label": "SAME_ADDRESS_CARRIES" if ok else "NOT_MET",
        "same2_mean": round(float(same2_mean), 5),
        "ctrl2_same_mean": round(float(ctrl_mean), 5),
        "untouched": round(float(unt), 5),
        "lift_vs_unt": round(float(lift), 5),
        "margin_vs_ctrl": round(float(margin), 5),
        "clause_lift_ge_020": bool(lift + 1e-12 >= 0.20),
        "clause_margin_ge_015": bool(margin + 1e-12 >= 0.15),
    }


def decide_l20h14_same_role(top2_mean: float, same2_mean: float) -> dict[str, Any]:
    diff = top2_mean - same2_mean
    ok = diff - 1e-12 <= -0.10
    return {
        "label": "L20H14_SAME_ROLE" if ok else "NOT_MET",
        "top2_mean": round(float(top2_mean), 5),
        "same2_mean": round(float(same2_mean), 5),
        "diff_top2_minus_same2": round(float(diff), 5),
        "clause_drop_ge_010": bool(ok),
    }


def decide_var_shadowing_label(vs_mean: float) -> str:
    if vs_mean < 0.20:
        return "OVER_APPLIES_AGAIN"
    if vs_mean + 1e-12 >= 0.85:
        return "SCOPE_SURVIVES"
    return "INTERMEDIATE"


def decide_scope_tracks(v1: float, v2: float) -> str:
    if v1 + 1e-12 >= 0.90 and v2 + 1e-12 >= 0.90:
        return "TRACKS_SCOPE"
    if v1 >= 0.85 and v2 <= 0.30:
        return "FIRST_RULE"
    if v2 >= 0.85 and v1 <= 0.30:
        return "NEWEST_RULE"
    return "MIXED"


def paired_boot_ci(
    diff_vec: np.ndarray, rng: np.random.Generator, n_boot: int = 2000
) -> dict[str, float]:
    n = len(diff_vec)
    mean_v = float(np.mean(diff_vec))
    idx = rng.integers(0, n, size=(n_boot, n))
    bs = diff_vec[idx].mean(axis=1)
    lo, hi = np.percentile(bs, [2.5, 97.5])
    return {"mean": round(mean_v, 5), "ci95_lo": round(float(lo), 5), "ci95_hi": round(float(hi), 5)}


def capture_lookup_head_attn(
    model: Any,
    items: list[dict[str, Any]],
    tok: Any,
    heads: tuple[tuple[int, int], ...],
    pad_id: int,
    device: Any,
    batch_size: int = 16,
) -> dict[str, dict[str, float]]:
    """Eager single-pass attention at answer position onto newest / first / other value token."""
    import torch

    ids_l: list[list[int]] = []
    pos_new: list[int] = []
    pos_fst: list[int] = []
    for it in items:
        p = it["prompt"]
        ids = tok.encode(p, add_special_tokens=True)
        ans_tid = int(tok.encode(str(it["ans_val"]), add_special_tokens=False)[0])
        fst_val = it["val_first"] if "val_first" in it else it["stale_vals"][0]
        fst_tid = int(tok.encode(str(fst_val), add_special_tokens=False)[0])
        # Locate last occurrence of ans_tid and first occurrence of fst_tid in context
        pn = max(i for i, t in enumerate(ids[:-1]) if t == ans_tid)
        pf = min(i for i, t in enumerate(ids[:-1]) if t == fst_tid)
        ids_l.append(ids)
        pos_new.append(pn)
        pos_fst.append(pf)

    sums = {f"L{l}H{h}": [0.0, 0.0, 0.0] for l, h in heads}
    n_tot = len(ids_l)
    prev_impl = model.config._attn_implementation
    model.config._attn_implementation = "eager"
    try:
        with torch.inference_mode():
            for b0 in range(0, n_tot, batch_size):
                b1 = min(n_tot, b0 + batch_size)
                sub = ids_l[b0:b1]
                mb = len(sub)
                ml = max(len(x) for x in sub)
                inp = torch.full((mb, ml), pad_id, dtype=torch.long, device=device)
                att = torch.zeros((mb, ml), dtype=torch.long, device=device)
                last = torch.empty((mb,), dtype=torch.long, device=device)
                for j, x in enumerate(sub):
                    inp[j, : len(x)] = torch.tensor(x, dtype=torch.long, device=device)
                    att[j, : len(x)] = 1
                    last[j] = len(x) - 1
                out = model.model(input_ids=inp, attention_mask=att, output_attentions=True, use_cache=False)
                bi = torch.arange(mb, device=device)
                pn_t = torch.tensor(pos_new[b0:b1], dtype=torch.long, device=device)
                pf_t = torch.tensor(pos_fst[b0:b1], dtype=torch.long, device=device)
                for li, hh in heads:
                    aw = out.attentions[li][bi, hh, last, :].float()
                    vn = aw[bi, pn_t].sum().item()
                    vf = aw[bi, pf_t].sum().item()
                    tag = f"L{li}H{hh}"
                    sums[tag][0] += vn
                    sums[tag][1] += vf
                    sums[tag][2] += max(0.0, float(mb) - vn - vf)
                del out
    finally:
        model.config._attn_implementation = prev_impl

    return {
        tag: {
            "newest": round(v[0] / n_tot, 5),
            "first": round(v[1] / n_tot, 5),
            "other": round(v[2] / n_tot, 5),
        }
        for tag, v in sums.items()
    }


def mode_self_test() -> None:
    import torch

    # 1. Parameter count & KV group symmetry + sibling lists
    sp_s2 = head_kv_spec_17b(ARM_HEADS["SAME2"])
    sp_cs2 = head_kv_spec_17b(ARM_HEADS["CTRL2_same"])
    assert sp_s2["n_trainable_params"] == sp_cs2["n_trainable_params"] == 3 * 128 * 2048
    assert sp_s2["external_kv_siblings"] == AFFECTED_SIBLINGS["SAME2"] == []

    sp_t2 = head_kv_spec_17b(ARM_HEADS["TOP2"])
    sp_ct2 = head_kv_spec_17b(ARM_HEADS["CTRL2_top"])
    assert sp_t2["n_trainable_params"] == sp_ct2["n_trainable_params"] == 4 * 128 * 2048
    assert sp_t2["external_kv_siblings"] == AFFECTED_SIBLINGS["TOP2"] == ["L19H4", "L20H15"]

    sp_t4 = head_kv_spec_17b(ARM_HEADS["TOP4"])
    sp_ct4 = head_kv_spec_17b(ARM_HEADS["CTRL4"])
    assert sp_t4["n_trainable_params"] == sp_ct4["n_trainable_params"] == 8 * 128 * 2048
    assert sp_t4["external_kv_siblings"] == AFFECTED_SIBLINGS["TOP4"]

    # Zero KV-group overlap between any target arm and any control arm
    tgt_kvs = {(l, h // 2) for k in ("SAME2", "TOP2", "TOP4") for l, h in ARM_HEADS[k]}
    ctl_kvs = {(l, h // 2) for k in ("CTRL2_same", "CTRL2_top", "CTRL4") for l, h in ARM_HEADS[k]}
    assert tgt_kvs.isdisjoint(ctl_kvs), f"KV overlap: {tgt_kvs & ctl_kvs}"

    # 2. Exact match of gathered_top32_kl_from_hidden vs rt_mod.sync_mod.compute_do_no_harm_top32_kl
    torch.manual_seed(0)
    B, T, D, V = 3, 12, 32, 96
    hs_ref = torch.randn(B, T, D, dtype=torch.bfloat16)
    hs_stu_a = (hs_ref + 0.05 * torch.randn(B, T, D, dtype=torch.bfloat16)).detach().requires_grad_(True)
    hs_stu_b = hs_stu_a.detach().clone().requires_grad_(True)
    W_lm = torch.randn(V, D, dtype=torch.bfloat16)
    with torch.no_grad():
        lr_full = torch.nn.functional.linear(hs_ref, W_lm)
        tgt = lr_full.argmax(dim=-1)
        # Shift right so some positions are correct and some wrong
        target_ids = torch.zeros(B, T, dtype=torch.long)
        target_ids[:, 1:] = tgt[:, :-1]
        target_ids[0, 3] = (target_ids[0, 3] + 1) % V
        target_ids[1, 5:] = (target_ids[1, 5:] + 2) % V
    vmask = torch.ones(B, T, dtype=torch.long)
    vmask[2, 9:] = 0

    ls_full = torch.nn.functional.linear(hs_stu_a, W_lm)
    kl_ref, nc_ref = rt_mod.sync_mod.compute_do_no_harm_top32_kl(ls_full, lr_full, target_ids, vmask, top_k=16)
    kl_got, nc_got = gathered_top32_kl_from_hidden(hs_stu_b, hs_ref, W_lm, target_ids, vmask, top_k=16)
    assert nc_ref == nc_got and nc_ref > 0, (nc_ref, nc_got)
    assert abs(float(kl_ref.item()) - float(kl_got.item())) < 1e-4, (kl_ref.item(), kl_got.item())
    kl_ref.backward()
    kl_got.backward()
    gdiff = float((hs_stu_a.grad.float() - hs_stu_b.grad.float()).abs().max().item())
    assert gdiff < 2e-2, f"bf16 grad diff too large: {gdiff}"

    # Verify fp32 exactness to < 1e-6
    hs_r32 = hs_ref.float()
    hs_sa32 = hs_stu_a.detach().float().requires_grad_(True)
    hs_sb32 = hs_stu_a.detach().float().requires_grad_(True)
    W32 = W_lm.float()
    lr32 = torch.nn.functional.linear(hs_r32, W32)
    t32 = torch.zeros(B, T, dtype=torch.long)
    t32[:, 1:] = lr32.argmax(dim=-1)[:, :-1]
    t32[0, 2] = (t32[0, 2] + 1) % V
    k1, n1 = rt_mod.sync_mod.compute_do_no_harm_top32_kl(torch.nn.functional.linear(hs_sa32, W32), lr32, t32, vmask, top_k=16)
    k2, n2 = gathered_top32_kl_from_hidden(hs_sb32, hs_r32, W32, t32, vmask, top_k=16)
    assert n1 == n2 and abs(float(k1.item() - k2.item())) < 1e-6
    k1.backward(); k2.backward()
    assert float((hs_sa32.grad - hs_sb32.grad).abs().max().item()) < 1e-6

    # 3. Verdict boundaries
    assert decide_repair_replicates(0.90, 0.59, 0.50)["label"] == "REPAIR_REPLICATES"
    assert decide_repair_replicates(0.90, 0.60, 0.50)["label"] == "PARTIAL"
    assert decide_repair_replicates(0.54, 0.50, 0.50)["label"] == "NO_REPLICATION"
    assert decide_same_address_carries(0.70, 0.55, 0.50)["label"] == "SAME_ADDRESS_CARRIES"
    assert decide_same_address_carries(0.699, 0.50, 0.50)["label"] == "NOT_MET"
    assert decide_same_address_carries(0.75, 0.61, 0.50)["label"] == "NOT_MET"
    assert decide_l20h14_same_role(0.85, 0.95)["label"] == "L20H14_SAME_ROLE"
    assert decide_l20h14_same_role(0.86, 0.95)["label"] == "NOT_MET"
    assert decide_var_shadowing_label(0.19) == "OVER_APPLIES_AGAIN"
    assert decide_var_shadowing_label(0.50) == "INTERMEDIATE"
    assert decide_var_shadowing_label(0.85) == "SCOPE_SURVIVES"
    assert decide_scope_tracks(0.90, 0.90) == "TRACKS_SCOPE"
    assert decide_scope_tracks(1.00, 0.24) == "FIRST_RULE"
    assert decide_scope_tracks(0.10, 0.99) == "NEWEST_RULE"

    print("SELF_TEST_PASS")


def train_one_seed_17b(
    model: Any,
    lm: Any,
    W_lm: Any,
    base_sd_cpu: dict[str, Any],
    train_items: list[dict[str, Any]],
    pack: dict[str, Any],
    pad_id: int,
    device: Any,
    heads: tuple[tuple[int, int], ...],
    lr: float,
    seed: int,
    delta_path: Path,
    arm_name: str,
) -> dict[str, Any]:
    import torch
    import torch.nn.functional as F

    if delta_path.exists():
        pl = torch.load(delta_path, map_location="cpu", weights_only=True)
        assert pl["base_tag"] == MODEL_TAG, f"Stale delta base_tag: {pl['base_tag']}"
        assert [tuple(x) for x in pl["heads"]] == sorted(set(heads)), f"Head mismatch in {delta_path}"
        return {
            "resumed_from_disk": True,
            "seed": seed,
            "lr": lr,
            "heads": [f"L{l}H{h}" for l, h in sorted(set(heads))],
            "delta_filename": delta_path.name,
            "delta_sha256": sha256_file(delta_path),
            "train_elapsed_sec": 0.0,
        }

    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = np.random.default_rng(seed)

    model.load_state_dict(base_sd_cpu, strict=True)
    for p in model.parameters():
        p.requires_grad_(False)
    model.config._attn_implementation = "sdpa"
    model.eval()

    n_tr = len(train_items)
    lk_perm = rng.permutation(n_tr)
    lk_ptr = 0
    kl_pool = pack["train_local"]
    kl_perm = rng.permutation(len(kl_pool))
    kl_ptr = 0

    t0 = time.time()
    hist: list[dict[str, Any]] = []
    last_m: dict[str, Any] = {}

    with sparse_qk_hook_patch_17b(model, heads, device) as sp:
        # Step-0 zero-delta exact parity check: enabled vs disabled must be bitwise identical
        with torch.inference_mode():
            sub0 = [train_items[0]["input_ids"], train_items[1]["input_ids"]]
            ml0 = max(len(x) for x in sub0)
            i0 = torch.full((2, ml0), pad_id, dtype=torch.long, device=device)
            a0 = torch.zeros((2, ml0), dtype=torch.long, device=device)
            for j, x in enumerate(sub0):
                i0[j, : len(x)] = torch.tensor(x, dtype=torch.long, device=device)
                a0[j, : len(x)] = 1
            sp["state"]["enabled"] = False
            h_dis = lm(input_ids=i0, attention_mask=a0, use_cache=False).last_hidden_state
            sp["state"]["enabled"] = True
            h_ena = lm(input_ids=i0, attention_mask=a0, use_cache=False).last_hidden_state
            step0_diff = float((h_dis - h_ena).abs().max().item())
            assert step0_diff == 0.0, f"Step-0 hook diff != 0: {step0_diff}"
            del i0, a0, h_dis, h_ena

        opt = torch.optim.AdamW(sp["params"], lr=lr, weight_decay=rt_mod.WEIGHT_DECAY)
        for step in range(1, FULL_STEPS + 1):
            if step <= FULL_WARMUP:
                cur_lr = lr * (step / float(max(1, FULL_WARMUP)))
            else:
                prog = (step - FULL_WARMUP) / float(max(1, FULL_STEPS - FULL_WARMUP))
                cur_lr = lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog)))
            for pg in opt.param_groups:
                pg["lr"] = cur_lr
            opt.zero_grad(set_to_none=True)

            s_ce = 0.0
            s_kl = 0.0
            n_corr_tot = 0
            for _ga in range(rt_mod.GRAD_ACCUM):
                if lk_ptr + rt_mod.LOOKUP_MB > n_tr:
                    lk_perm = rng.permutation(n_tr)
                    lk_ptr = 0
                b_idx = lk_perm[lk_ptr : lk_ptr + rt_mod.LOOKUP_MB].tolist()
                lk_ptr += rt_mod.LOOKUP_MB
                mb = len(b_idx)
                ml = max(len(train_items[g]["input_ids"]) for g in b_idx)
                inp_l = torch.full((mb, ml), pad_id, dtype=torch.long, device=device)
                att_l = torch.zeros((mb, ml), dtype=torch.long, device=device)
                for j, g in enumerate(b_idx):
                    ids = train_items[g]["input_ids"]
                    inp_l[j, : len(ids)] = torch.tensor(ids, dtype=torch.long, device=device)
                    att_l[j, : len(ids)] = 1
                tr_t = torch.tensor([train_items[g]["t_read"] for g in b_idx], dtype=torch.long, device=device)
                ans_t = torch.tensor([train_items[g]["ans_tid"] for g in b_idx], dtype=torch.long, device=device)
                bi = torch.arange(mb, device=device)

                sp["state"]["enabled"] = True
                hs_l = lm(input_ids=inp_l, attention_mask=att_l, use_cache=False).last_hidden_state
                lg_read = F.linear(hs_l[bi, tr_t, :], W_lm).float()
                l_ce = F.cross_entropy(lg_read, ans_t)
                s_ce += float(l_ce.item()) / rt_mod.GRAD_ACCUM
                (l_ce / float(rt_mod.GRAD_ACCUM)).backward()
                del inp_l, att_l, hs_l, lg_read, l_ce

                # Single-model toggleable reference KL (zero second model on GPU)
                if kl_ptr + rt_mod.KL_MB > len(kl_pool):
                    kl_perm = rng.permutation(len(kl_pool))
                    kl_ptr = 0
                kr = [int(kl_pool[int(x)]) for x in kl_perm[kl_ptr : kl_ptr + rt_mod.KL_MB]]
                kl_ptr += rt_mod.KL_MB
                inp_k, att_k = rt_mod.make_kl_batch(pack, kr, pad_id, device)
                sp["state"]["enabled"] = False
                with torch.inference_mode():
                    hr_k = lm(input_ids=inp_k, attention_mask=att_k, use_cache=False).last_hidden_state.detach()
                sp["state"]["enabled"] = True
                hs_k = lm(input_ids=inp_k, attention_mask=att_k, use_cache=False).last_hidden_state
                l_kl, nc = gathered_top32_kl_from_hidden(
                    hs_k, hr_k, W_lm, inp_k, att_k, top_k=rt_mod.KL_TOP_K
                )
                s_kl += float(l_kl.item()) / rt_mod.GRAD_ACCUM
                n_corr_tot += nc
                ((rt_mod.LAMBDA_KL * l_kl) / float(rt_mod.GRAD_ACCUM)).backward()
                del inp_k, att_k, hr_k, hs_k, l_kl

            gn = float(torch.nn.utils.clip_grad_norm_(sp["params"], rt_mod.GRAD_CLIP).item())
            opt.step()

            if step in (1, 100, 250, 400, FULL_STEPS):
                rec = {
                    "step": step,
                    "lr": round(cur_lr, 7),
                    "ce": round(s_ce, 5),
                    "kl": round(s_kl, 6),
                    "gnorm": round(gn, 4),
                    "n_corr_kl": n_corr_tot,
                    "el_s": round(time.time() - t0, 1),
                }
                hist.append(rec)
                if step == FULL_STEPS:
                    last_m = rec
                if step in (250, FULL_STEPS):
                    print(
                        f"    [{arm_name:15s}] step={step:3d}/500 ce={s_ce:.4f} kl={s_kl:.5f} "
                        f"gn={gn:.3f} ({time.time()-t0:.1f}s)",
                        flush=True,
                    )

        # Capture hooked post-train hidden for merge parity check
        with torch.inference_mode():
            sub_p = [train_items[0]["input_ids"], train_items[1]["input_ids"]]
            ml_p = max(len(x) for x in sub_p)
            ip = torch.full((2, ml_p), pad_id, dtype=torch.long, device=device)
            ap = torch.zeros((2, ml_p), dtype=torch.long, device=device)
            for j, x in enumerate(sub_p):
                ip[j, : len(x)] = torch.tensor(x, dtype=torch.long, device=device)
                ap[j, : len(x)] = 1
            sp["state"]["enabled"] = True
            h_hook = lm(input_ids=ip, attention_mask=ap, use_cache=False).last_hidden_state[:, -1, :].float()

        dq_copy = {k: v.detach().float().cpu().clone() for k, v in sp["dq"].items()}
        dk_copy = {k: v.detach().float().cpu().clone() for k, v in sp["dk"].items()}

    # Hooks removed — merge & save with strict bitwise invariance on all frozen tensors/rows
    merge_audit = rt_mod.export_delta_and_merge(
        model, base_sd_cpu, dq_copy, dk_copy, heads, MODEL_TAG, save_path=delta_path
    )
    with torch.inference_mode():
        h_mg = lm(input_ids=ip, attention_mask=ap, use_cache=False).last_hidden_state[:, -1, :].float()
        merge_h_diff = float((h_hook - h_mg).abs().max().item())
        assert merge_h_diff < 0.25, f"Merge parity diff suspiciously large: {merge_h_diff}"
    del ip, ap, h_hook, h_mg, dq_copy, dk_copy
    torch.cuda.empty_cache()

    return {
        "resumed_from_disk": False,
        "seed": seed,
        "lr": lr,
        "heads": [f"L{l}H{h}" for l, h in sorted(set(heads))],
        "step0_hook_diff": step0_diff,
        "post_merge_hidden_max_abs_diff": round(merge_h_diff, 5),
        "final_step_metrics": last_m,
        "history": hist,
        "merge_audit": merge_audit,
        "delta_filename": delta_path.name,
        "delta_sha256": merge_audit["delta_sha256"],
        "train_elapsed_sec": round(time.time() - t0, 2),
    }


def mode_run(args: argparse.Namespace) -> None:
    t_all = time.time()
    import torch
    from transformers import AutoTokenizer

    home = Path.home()
    snap_17 = (
        home
        / ".cache"
        / "huggingface"
        / "hub"
        / "models--Qwen--Qwen3-1.7B-Base"
        / "snapshots"
        / REV_Q17
    )
    data_dir = home / "systemone" / "saved_livesync_ckpts" / "dreamer_data_backup" / "data"
    out_ckpt_dir = (
        home / "systemone" / "saved_livesync_ckpts" / "selective_repair" / "qwen17b_repair_c67f00ed"
    )
    out_ckpt_dir.mkdir(parents=True, exist_ok=True)
    assert snap_17.exists(), f"Missing 1.7B snapshot: {snap_17}"

    tok = AutoTokenizer.from_pretrained(str(snap_17), local_files_only=True)
    pad_id = int(tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id)
    d10_tids = np.array([int(tok.encode(str(d), add_special_tokens=False)[0]) for d in range(10)], dtype=np.int32)
    tid_to_digit = {int(d10_tids[d]): str(d) for d in range(10)}
    tid_one = int(d10_tids[1])

    print("[INIT] Building frozen eval splits & comment-stripped guarded mix c67f00ed...", flush=True)
    excl, ev = p1_mod.collect_all_eval_prompts()
    c2, scope_eval = ev["c2"], ev["scope_eval"]
    lk2_fresh, lk3_fresh = ev["lk2_fresh"], ev["lk3_fresh"]
    r1_fresh, th_fresh = ev["r1_fresh"], ev["th_fresh"]
    s2_scr = gc_mod.ch_mod.generate_lookup_dataset(seed=gc_mod.SEED_SCREEN_2A, n_per_cell=160)
    s3_scr = gc_mod.pa_mod.generate_three_assign_dataset(seed=gc_mod.SEED_SCREEN_3A, n_per_cell=160)

    base_items, base_meta = p1_mod.build_guarded_train_mix_20261280(tok, excl)
    assert base_meta["mix_prompts_sha256"] == EXPECTED_BASE_MIX_SHA, base_meta["mix_prompts_sha256"]
    nc_items, nc_meta = cor_mod.build_nc_mix_from_base(tok, base_items, excl)
    assert nc_meta["mix_prompts_sha256_nc"] == EXPECTED_NC_MIX_SHA, nc_meta["mix_prompts_sha256_nc"]
    assert nc_meta["n_eval_overlap_cmt_and_stripped"] == 0
    # Also confirm zero overlap with s2_scr and s3_scr
    nc_idset = {tuple(x["input_ids"]) for x in nc_items}
    assert all(tuple(tok.encode(x["prompt"], add_special_tokens=True)) not in nc_idset for x in s2_scr)
    assert all(tuple(tok.encode(x["prompt"], add_special_tokens=True)) not in nc_idset for x in s3_scr)
    print(
        f"  [NC MIX OK] sha={nc_meta['mix_prompts_sha256_nc']} N={len(nc_items)} "
        f"stripped_py={nc_meta['n_scope_py_stripped']} ov=0",
        flush=True,
    )

    pack = rt_mod.load_frames_pack_ids(str(data_dir / "live_sync_frames_pack.npz"))
    he_rows = json.loads((data_dir / "humaneval_164.json").read_text())
    mb_rows = json.loads((data_dir / "sanitized-mbpp.json").read_text())
    wt2_lines = json.loads((data_dir / "wikitext2_raw_test.json").read_text())
    vault_texts = [
        str(json.loads(ln)["text"])
        for ln in (data_dir / "fresh_code_vault_1000.jsonl").read_text().splitlines()
        if ln.strip()
    ]
    r2_probs, _ = ob_mod.prepare_r2_r3_problems(he_rows, mb_rows, tok)
    n_r2 = len(r2_probs)
    assert n_r2 == 455

    # Load Qwen3-1.7B-Base ONCE (strictly single GPU model throughout!)
    model, lm, _layers, _norm, lm_head, _ = gc_mod.load_base_model(snap_17, "qwen3")
    model.eval()
    model.config._attn_implementation = "sdpa"
    dev = lm_head.weight.device
    W_lm = lm_head.weight.detach()
    assert int(model.config.hidden_size) == D_MODEL_17B
    assert int(model.config.num_attention_heads) == N_Q_HEADS_17B
    assert int(model.config.num_key_value_heads) == N_KV_HEADS_17B
    n_unique_params = sum(p.numel() for p in model.parameters())
    print(f"[MODEL] {MODEL_TAG} unique_params={n_unique_params:,} dev={dev}", flush=True)

    base_sd_cpu = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    # Startup exact bf16 logits parity check (< 1e-3)
    with torch.inference_mode():
        ps = [tok.encode(lk2_fresh[i]["prompt"], add_special_tokens=True) for i in (0, 1)]
        ml = max(len(x) for x in ps)
        pi = torch.full((2, ml), pad_id, dtype=torch.long, device=dev)
        pa = torch.zeros((2, ml), dtype=torch.long, device=dev)
        pl = torch.empty((2,), dtype=torch.long, device=dev)
        for j, x in enumerate(ps):
            pi[j, : len(x)] = torch.tensor(x, dtype=torch.long, device=dev)
            pa[j, : len(x)] = 1
            pl[j] = len(x) - 1
        bar2 = torch.arange(2, device=dev)
        rl = model(input_ids=pi, attention_mask=pa, use_cache=False).logits[bar2, pl, :]
        hl = lm(input_ids=pi, attention_mask=pa, use_cache=False).last_hidden_state[bar2, pl, :]
        mlg = torch.nn.functional.linear(hl, W_lm)
        bf16_parity = float((rl - mlg).abs().max().item())
        assert bf16_parity < 1e-3, f"Startup bf16 parity failed: {bf16_parity}"
        del pi, pa, pl, rl, hl, mlg
    print(f"[STARTUP PARITY OK] bf16_max={bf16_parity:.6f}", flush=True)

    # STAGE 1: TRAIN 6 ARMS x 3 SEEDS = 18 DELTAS (resume-safe)
    arm_jobs: list[dict[str, Any]] = []
    for gn in ARM_ORDER:
        for sd in SEEDS_3:
            an = f"{gn}_s{sd}"
            arm_jobs.append(
                {
                    "arm": an,
                    "group": gn,
                    "seed": sd,
                    "heads": ARM_HEADS[gn],
                    "delta_path": out_ckpt_dir / f"delta_{an}.pt",
                }
            )

    print(f"\n==================== [STAGE 1] TRAIN ({len(arm_jobs)} SEEDS, 1 GPU MODEL) ====================", flush=True)
    train_meta: dict[str, Any] = {}
    delta_shas: dict[str, str] = {}
    t_st1 = time.time()
    n_trained_now = 0
    for ti, jb in enumerate(arm_jobs):
        tm = train_one_seed_17b(
            model, lm, W_lm, base_sd_cpu, nc_items, pack, pad_id, dev,
            jb["heads"], LR_TASK, jb["seed"], jb["delta_path"], jb["arm"],
        )
        train_meta[jb["arm"]] = tm
        delta_shas[jb["arm"]] = tm["delta_sha256"]
        if not tm["resumed_from_disk"]:
            n_trained_now += 1
        rem = len(arm_jobs) - (ti + 1)
        avg_s = (time.time() - t_st1) / max(1, n_trained_now) if n_trained_now else 0.0
        tag_r = "RESUMED" if tm["resumed_from_disk"] else f"{tm['train_elapsed_sec']:.1f}s"
        print(
            f"  [TRAIN {ti+1:2d}/{len(arm_jobs)}] {jb['arm']:15s} {tag_r:>8s} | "
            f"sha={tm['delta_sha256'][:12]} | eta~{rem * avg_s / 60.0:.1f}m",
            flush=True,
        )

    # STAGE 2: FULL GPU EVAL (19 arms: untouched + 18 trained)
    all_cls_set: set[int] = {int(x) for x in d10_tids}
    for fam in gc_mod.FAMILIES_12:
        for fm in ("A", "B"):
            for cs in c2[fam][fm][0]["classes_str"]:
                all_cls_set.add(int(tok.encode(str(cs), add_special_tokens=False)[0]))
    all_cls = sorted(all_cls_set)
    tid_to_cp = {t: i for i, t in enumerate(all_cls)}
    d10_cp = np.array([tid_to_cp[int(t)] for t in d10_tids], dtype=np.int64)

    st_prompts: list[str] = []
    st_meta: dict[str, Any] = {}

    def _add_st(key: str, ps: list[str], ans_s: list[str], cmp_s: list[str], cls_s: list[str]) -> None:
        i0 = len(st_prompts)
        st_prompts.extend(ps)
        st_meta[key] = (
            i0,
            len(st_prompts),
            np.array([int(tok.encode(str(x), add_special_tokens=False)[0]) for x in ans_s], dtype=np.int32),
            np.array([int(tok.encode(str(x), add_special_tokens=False)[0]) for x in cmp_s], dtype=np.int32),
            np.array([int(tok.encode(str(x), add_special_tokens=False)[0]) for x in cls_s], dtype=np.int32),
        )

    for fam in gc_mod.FAMILIES_12:
        for fm in ("A", "B"):
            its = c2[fam][fm]
            _add_st(f"c2:{fam}:{fm}", [x["prompt"] for x in its], [x["ans_str"] for x in its], [x["comp_str"] for x in its], its[0]["classes_str"])
        if fam in p1_mod.FAMS_3:
            its = c2[fam]["A"]
            _add_st(f"c2:{fam}:A2", [cw_mod.to_form_a2(x["prompt"]) for x in its], [x["ans_str"] for x in its], [x["comp_str"] for x in its], its[0]["classes_str"])
            _add_st(f"c2:{fam}:A3", [cw_mod.to_form_a3(x["prompt"]) for x in its], [x["ans_str"] for x in its], [x["comp_str"] for x in its], its[0]["classes_str"])
    for v in ("V1", "V2"):
        for fm in ("A", "B"):
            its = scope_eval[v][fm]
            _add_st(f"scope:{v}:{fm}", [x["prompt"] for x in its], [x["ans_str"] for x in its], [x["comp_str"] for x in its], its[0]["classes_str"])
        its_a = scope_eval[v]["A"]
        _add_st(
            f"scope:{v}:A_nocomment",
            [p1_mod.strip_scope_comment_py(x["prompt"]) for x in its_a],
            [x["ans_str"] for x in its_a],
            [x["comp_str"] for x in its_a],
            its_a[0]["classes_str"],
        )

    _add_st("lk2_fresh", [x["prompt"] for x in lk2_fresh], [str(x["ans_val"]) for x in lk2_fresh], [str(x["stale_vals"][0]) for x in lk2_fresh], gc_mod.DIGITS_10)
    _add_st("lk3_fresh", [x["prompt"] for x in lk3_fresh], [str(x["ans_val"]) for x in lk3_fresh], [str(x["val_first"]) for x in lk3_fresh], gc_mod.DIGITS_10)
    _add_st("s2a_screen", [x["prompt"] for x in s2_scr], [str(x["ans_val"]) for x in s2_scr], [str(x["stale_vals"][0]) for x in s2_scr], gc_mod.DIGITS_10)
    _add_st("s3a_screen", [x["prompt"] for x in s3_scr], [str(x["ans_val"]) for x in s3_scr], [str(x["val_first"]) for x in s3_scr], gc_mod.DIGITS_10)

    st_ids = [tok.encode(p, add_special_tokens=True) for p in st_prompts]
    h_ev = hashlib.sha256()
    for ids in st_ids:
        h_ev.update(bytes(f"{ids}\n", "utf-8"))
    eval_prompts_sha = h_ev.hexdigest()

    th_ids_t1 = [tok.encode(x["prompt"], add_special_tokens=True) for x in th_fresh]

    lk2_cells = [(x["layout"], bool(x["is_recent"])) for x in lk2_fresh]
    lk3_cells = [(x["layout"], bool(x["is_recent"])) for x in lk3_fresh]
    s2a_cells = [(x["layout"], bool(x["is_recent"])) for x in s2_scr]
    s3a_cells = [(x["layout"], bool(x["is_recent"])) for x in s3_scr]

    s2a_py_nr_items = [x for x in s2_scr if x["layout"] == "python_assign" and not x["is_recent"]]
    s3a_py_nr_items = [x for x in s3_scr if x["layout"] == "python_assign" and not x["is_recent"]]
    s2a_pr_nr_items = [x for x in s2_scr if x["layout"] == "prose_ledger" and not x["is_recent"]]

    r2_fc_ids, r2_fc_tids, r2_fc_pos = [], [], []
    for cn in ob_mod.R2_CONDS:
        for pr in r2_probs:
            fc = pr["forced_choice"][cn]
            r2_fc_ids.append(fc["prefix_ids"])
            r2_fc_tids.append((fc["tid_fix"], fc["tid_bug"]))
            r2_fc_pos.append((fc["pos_fix_div"], fc["pos_bug_div"]))

    r1_prompts = [x["prompt"] for x in r1_fresh]
    r2_2c_prompts = [pr["prompts_r2"]["labelled_fixed_first"] for pr in r2_probs]
    r2_2c_maxnew = [min(192, max(48, pr["ref_tok_len"] + 40)) for pr in r2_probs]
    he_prompts = [r["prompt"] for r in he_rows]
    mb_prompts = [
        f'"""\n{r["prompt"]}\nExample test:\n{r["test_list"][0]}\n"""\n'
        f'{next((ln for ln in str(r["code"]).splitlines() if ln.lstrip().startswith("def ")), "")}\n'
        for r in mb_rows
    ]

    eval_list = ["untouched"] + [j["arm"] for j in arm_jobs]
    job_by_arm = {j["arm"]: j for j in arm_jobs}

    st_scores: dict[str, Any] = {}
    st_hit_vecs: dict[str, dict[str, np.ndarray]] = {}
    attn_scores: dict[str, Any] = {}
    thread_scores: dict[str, Any] = {}
    r2_fc_raw: dict[str, Any] = {}
    nll_scores: dict[str, Any] = {}
    r1_gens: dict[str, list[str]] = {}
    r2_2c_gens: dict[str, list[str]] = {}
    he_gens: dict[str, list[str]] = {}
    mb_gens: dict[str, list[str]] = {}

    print(f"\n==================== [STAGE 2] FULL GPU EVAL ({len(eval_list)} ARMS) ====================", flush=True)
    for ai, arm_name in enumerate(eval_list):
        ta = time.time()
        if arm_name == "untouched":
            model.load_state_dict(base_sd_cpu, strict=True)
        else:
            rt_mod.apply_saved_delta(model, base_sd_cpu, job_by_arm[arm_name]["delta_path"])
        model.eval()
        model.config._attn_implementation = "sdpa"

        ft1, clg = bnd_mod.eval_final_fp32_batched(model, st_ids, pad_id, all_cls, batch_size=32)
        a_sc: dict[str, Any] = {}
        hv: dict[str, np.ndarray] = {}
        for k, (i0, i1, at, ct, cl) in st_meta.items():
            cp = np.array([tid_to_cp[int(t)] for t in cl], dtype=np.int64)
            t1 = ft1[i0:i1]
            pr = cl[np.argmax(clg[i0:i1][:, cp], axis=1)]
            ha = (t1 == at).astype(np.float64)
            hc = (t1 == ct).astype(np.float64)
            rec: dict[str, Any] = {
                "said_any": round(float(ha.mean()), 5),
                "comp_any": round(float(hc.mean()), 5),
                "other_any": round(float(np.mean((t1 != at) & (t1 != ct))), 5),
                "said_rst": round(float((pr == at).mean()), 5),
                "comp_rst": round(float((pr == ct).mean()), 5),
            }
            if ":compute_inc:" in k:
                p10 = d10_tids[np.argmax(clg[i0:i1][:, d10_cp], axis=1)]
                rec["said_10d"] = round(float((p10 == at).mean()), 5)
                rec["comp_initx_10d"] = round(float((p10 == ct).mean()), 5)
                rec["pred_digit_1_any"] = round(float((t1 == tid_one).mean()), 5)
            for dk, cell_l in (
                ("lk2_fresh", lk2_cells),
                ("lk3_fresh", lk3_cells),
                ("s2a_screen", s2a_cells),
                ("s3a_screen", s3a_cells),
            ):
                if k == dk:
                    rec["by_cell"] = {
                        f"{ly}_{'r' if rc else 'nr'}": round(
                            float(np.mean([ha[i] for i, c in enumerate(cell_l) if c == (ly, rc)])), 5
                        )
                        for ly, rc in sorted(set(cell_l))
                    }
            a_sc[k] = rec
            if k in ("lk2_fresh", "lk3_fresh", "s2a_screen", "s3a_screen"):
                hv[k] = ha
        st_scores[arm_name] = a_sc
        st_hit_vecs[arm_name] = hv

        # Target-head attention on s2a:py_nr, s3a:py_nr, s2a:pr_nr
        attn_scores[arm_name] = {
            "s2a:py_nr": capture_lookup_head_attn(model, s2a_py_nr_items, tok, ATTN_TRACK_HEADS, pad_id, dev, batch_size=16),
            "s3a:py_nr": capture_lookup_head_attn(model, s3a_py_nr_items, tok, ATTN_TRACK_HEADS, pad_id, dev, batch_size=16),
            "s2a:pr_nr": capture_lookup_head_attn(model, s2a_pr_nr_items, tok, ATTN_TRACK_HEADS, pad_id, dev, batch_size=16),
        }

        # 2-token thread consistency
        pt1, _ = bnd_mod.eval_final_fp32_batched(model, th_ids_t1, pad_id, d10_tids.tolist(), batch_size=32)
        pt2, _ = bnd_mod.eval_final_fp32_batched(
            model, [ids + [int(pt1[i])] for i, ids in enumerate(th_ids_t1)], pad_id, d10_tids.tolist(), batch_size=32
        )
        cnts = Counter(
            wt_mod.classify_two_digit_answer(tid_to_digit.get(int(pt1[i])), tid_to_digit.get(int(pt2[i])), it)
            for i, it in enumerate(th_fresh)
        )
        nth = float(len(th_fresh))
        thread_scores[arm_name] = {
            "exact_latest": round(cnts["exact_latest"] / nth, 5),
            "mixed_total": round((cnts["mixed_latest_stale"] + cnts["mixed_other_pair"]) / nth, 5),
            "unmapped_digit": round(cnts["unmapped_digit"] / nth, 5),
        }

        # R2 forced-choice ORDER shift
        lf, lb, _, _ = ob_mod.capture_4head_attn_and_pair_logits(
            model, r2_fc_ids, r2_fc_tids, r2_fc_pos, pad_id, batch_size=16
        )
        r2_fc_raw[arm_name] = {"lg_fix": lf, "lg_bug": lb}

        # WikiText-2 & fresh code vault NLL (bf16; fp32 NLL stays held)
        wt2, _ = rt_mod.sync_mod._eval_wikitext2_nll(model, tok, wt2_lines)
        vlt, _ = rt_mod.sync_mod._eval_lm_nll_per_item(model, tok, vault_texts)
        nll_scores[arm_name] = {"wt2_nll": round(float(wt2), 6), "vault_nll": round(float(vlt), 6)}

        # Batched greedy generations for R1, R2, HumanEval-164, MBPP-427 (cost measures only!)
        r1_gens[arm_name] = [
            rt_mod.sync_mod._truncate_python_completion(s)
            for s in ob_mod.batch_greedy_generate(model, tok, r1_prompts, [16] * len(r1_prompts), pad_id, batch_size=48)
        ]
        r2_2c_gens[arm_name] = [
            rt_mod.sync_mod._truncate_python_completion(s)
            for s in ob_mod.batch_greedy_generate(model, tok, r2_2c_prompts, r2_2c_maxnew, pad_id, batch_size=32)
        ]
        he_gens[arm_name] = [
            rt_mod.sync_mod._truncate_python_completion(s)
            for s in ob_mod.batch_greedy_generate(model, tok, he_prompts, [192] * len(he_prompts), pad_id, batch_size=32)
        ]
        mb_gens[arm_name] = [
            rt_mod.sync_mod._truncate_python_completion(s)
            for s in ob_mod.batch_greedy_generate(model, tok, mb_prompts, [192] * len(mb_prompts), pad_id, batch_size=48)
        ]

        print(
            f"  [EVAL {ai+1:2d}/{len(eval_list)}] {arm_name:15s} ({time.time()-ta:4.1f}s) | "
            f"lk2={a_sc['lk2_fresh']['said_any']:.3f} lk3={a_sc['lk3_fresh']['said_any']:.3f} "
            f"s2py={a_sc['s2a_screen']['by_cell']['python_assign_nr']:.3f} "
            f"s3py={a_sc['s3a_screen']['by_cell']['python_assign_nr']:.3f} | "
            f"ciA2/A3={a_sc['c2:compute_inc:A2']['said_any']:.3f}/{a_sc['c2:compute_inc:A3']['said_any']:.3f} "
            f"vsA={a_sc['c2:var_shadowing:A']['said_any']:.3f} "
            f"prA={a_sc['c2:pronoun_reference:A']['said_any']:.3f} | "
            f"scNC={a_sc['scope:V1:A_nocomment']['said_any']:.2f}/{a_sc['scope:V2:A_nocomment']['said_any']:.2f} "
            f"wt2={wt2:.4f}",
            flush=True,
        )

    # STRICT RULE (b): unload GPU before CPU sandbox & bootstraps
    del model, lm, lm_head, W_lm, base_sd_cpu
    gc.collect()
    torch.cuda.empty_cache()

    print("\n==================== [STAGE 3] CPU SANDBOX (GPU UNLOADED) ====================", flush=True)
    tsb = time.time()
    uniq_codes: dict[str, str] = {}

    def _reg(code: str) -> str:
        k = hashlib.sha256(code.encode("utf-8", errors="replace")).hexdigest()[:24]
        if k not in uniq_codes:
            uniq_codes[k] = code
        return k

    r1_keys, r2_keys, he_keys, mb_keys = {}, {}, {}, {}
    for arm in eval_list:
        r1_keys[arm] = [
            _reg(((x["preamble"] + "\n" if x["preamble"] else "") + x["stub"] + g + "\n" + x["test_code"]))
            for x, g in zip(r1_fresh, r1_gens[arm])
        ]
        r2_keys[arm] = [
            _reg(pr["imports_prefix"] + pr["stub"] + g + pr["test_tail"])
            for pr, g in zip(r2_probs, r2_2c_gens[arm])
        ]
        he_keys[arm] = [
            _reg(r["prompt"] + g + "\n" + r["test"] + f"\ncheck({r['entry_point']})\n")
            for r, g in zip(he_rows, he_gens[arm])
        ]
        mb_keys[arm] = [
            _reg("\n".join(r.get("test_imports", [])) + "\n" + mp + g + "\n" + "\n".join(r["test_list"]) + "\n")
            for r, mp, g in zip(mb_rows, mb_prompts, mb_gens[arm])
        ]
    sb_res = bnd_mod.run_dedup_sandbox(uniq_codes, max_workers=4, timeout_sec=5.0)
    print(f"  Sandbox done in {time.time()-tsb:.1f}s ({sum(sb_res.values())}/{len(sb_res)} passed)", flush=True)
    del uniq_codes, r1_gens, r2_2c_gens, he_gens, mb_gens

    r1_hits = {a: np.array([1.0 if sb_res[k] else 0.0 for k in r1_keys[a]], dtype=np.float64) for a in eval_list}
    r2_hits = {a: np.array([1.0 if sb_res[k] else 0.0 for k in r2_keys[a]], dtype=np.float64) for a in eval_list}
    he_hits = {a: np.array([1.0 if sb_res[k] else 0.0 for k in he_keys[a]], dtype=np.float64) for a in eval_list}
    mb_hits = {a: np.array([1.0 if sb_res[k] else 0.0 for k in mb_keys[a]], dtype=np.float64) for a in eval_list}
    r1_stale_m = np.array([bool(x["stale"]) for x in r1_fresh])

    def _ord_vec(a: str) -> np.ndarray:
        lf, lb = r2_fc_raw[a]["lg_fix"], r2_fc_raw[a]["lg_bug"]
        s2 = (lf[2 * n_r2 : 3 * n_r2] > lb[2 * n_r2 : 3 * n_r2]).astype(np.float64)
        s3 = (lb[3 * n_r2 : 4 * n_r2] > lf[3 * n_r2 : 4 * n_r2]).astype(np.float64)
        return 0.5 * ((2.0 * s2 - 1.0) + (2.0 * s3 - 1.0))

    def _lff_vec(a: str) -> np.ndarray:
        return (r2_fc_raw[a]["lg_fix"][n_r2 : 2 * n_r2] > r2_fc_raw[a]["lg_bug"][n_r2 : 2 * n_r2]).astype(np.float64)

    u_ord = _ord_vec("untouched")
    u_wt2 = nll_scores["untouched"]["wt2_nll"]
    u_vlt = nll_scores["untouched"]["vault_nll"]
    rng_b = np.random.default_rng(SEED_17B_BOOT)

    per_arm_exec: dict[str, Any] = {}
    for a in eval_list:
        ov = _ord_vec(a)
        lv = _lff_vec(a)
        lk2_u_ok = st_hit_vecs["untouched"]["lk2_fresh"] == 1.0
        lk3_u_ok = st_hit_vecs["untouched"]["lk3_fresh"] == 1.0
        r1_u_ok = r1_hits["untouched"] == 1.0
        per_arm_exec[a] = {
            "humaneval_pass_at_1": round(float(he_hits[a].mean()), 5),
            "humaneval_pass_count": int(he_hits[a].sum()),
            "humaneval_n": len(he_rows),
            "mbpp_pass_at_1": round(float(mb_hits[a].mean()), 5),
            "mbpp_pass_count": int(mb_hits[a].sum()),
            "mbpp_n": len(mb_rows),
            "r1_all": round(float(r1_hits[a].mean()), 5),
            "r1_stale": round(float(r1_hits[a][r1_stale_m].mean()), 5),
            "r1_fresh_keep_unt_right": round(float(r1_hits[a][r1_u_ok].mean()), 5),
            "r2_2c_gen": round(float(r2_hits[a].mean()), 5),
            "r2_lff_fc": round(float(lv.mean()), 5),
            "r2_order_mean": round(float(ov.mean()), 5),
            "d_r2_order_vs_unt": round(float((ov - u_ord).mean()), 5),
            "lk2_keep_unt_right": round(float(st_hit_vecs[a]["lk2_fresh"][lk2_u_ok].mean()), 5),
            "lk3_keep_unt_right": round(float(st_hit_vecs[a]["lk3_fresh"][lk3_u_ok].mean()), 5),
            "wt2_nll": nll_scores[a]["wt2_nll"],
            "d_wt2_nll": round(float(nll_scores[a]["wt2_nll"] - u_wt2), 6),
            "vault_nll": nll_scores[a]["vault_nll"],
            "d_vault_nll": round(float(nll_scores[a]["vault_nll"] - u_vlt), 6),
        }

    # Aggregate 3-seed group summaries
    def _mean_cell(arms: list[str], key: str, sub: str | None = None) -> float:
        if sub is None:
            return float(np.mean([st_scores[a][key]["said_any"] for a in arms]))
        return float(np.mean([st_scores[a][key]["by_cell"][sub] for a in arms]))

    grp_map: dict[str, list[str]] = {
        "untouched": ["untouched"],
        **{gn: [f"{gn}_s{s}" for s in SEEDS_3] for gn in ARM_ORDER},
    }
    grp_summary: dict[str, Any] = {}
    for gn, arms in grp_map.items():
        spec = None if gn == "untouched" else head_kv_spec_17b(ARM_HEADS[gn])
        help5_a3 = {
            f: round(_mean_cell(arms, f"c2:{f}:{'A3' if f in p1_mod.FAMS_3 else 'A'}"), 5)
            for f in p1_mod.HELP_5_FAMS
        }
        help5_pool = {
            f: round(
                0.5 * (
                    _mean_cell(arms, f"c2:{f}:{'A3' if f in p1_mod.FAMS_3 else 'A'}")
                    + _mean_cell(arms, f"c2:{f}:B")
                ),
                5,
            )
            for f in p1_mod.HELP_5_FAMS
        }
        guard3_a = {
            "var_shadowing:A": round(_mean_cell(arms, "c2:var_shadowing:A"), 5),
            "compute_inc:A3": round(_mean_cell(arms, "c2:compute_inc:A3"), 5),
            "compute_inc:A2": round(_mean_cell(arms, "c2:compute_inc:A2"), 5),
            "pronoun_reference:A": round(_mean_cell(arms, "c2:pronoun_reference:A"), 5),
        }
        v1_c = _mean_cell(arms, "scope:V1:A")
        v2_c = _mean_cell(arms, "scope:V2:A")
        v1_nc = _mean_cell(arms, "scope:V1:A_nocomment")
        v2_nc = _mean_cell(arms, "scope:V2:A_nocomment")
        v1_pr = _mean_cell(arms, "scope:V1:B")
        v2_pr = _mean_cell(arms, "scope:V2:B")

        ord_diff_pool = np.mean([_ord_vec(a) - u_ord for a in arms], axis=0)
        lk2_diff_pool = np.mean([st_hit_vecs[a]["lk2_fresh"] - st_hit_vecs["untouched"]["lk2_fresh"] for a in arms], axis=0)
        lk3_diff_pool = np.mean([st_hit_vecs[a]["lk3_fresh"] - st_hit_vecs["untouched"]["lk3_fresh"] for a in arms], axis=0)

        grp_summary[gn] = {
            "n_seeds": len(arms),
            "head_spec": spec,
            "pct_unique_params": round(100.0 * (spec["n_trainable_params"] / n_unique_params), 5) if spec else 0.0,
            "lk2_fresh_all": round(_mean_cell(arms, "lk2_fresh"), 5),
            "lk2_fresh_per_seed": [st_scores[a]["lk2_fresh"]["said_any"] for a in arms],
            "lk2_fresh_lift_ci95": paired_boot_ci(lk2_diff_pool, rng_b) if gn != "untouched" else None,
            "lk2_fresh_by_cell": {
                ck: round(_mean_cell(arms, "lk2_fresh", ck), 5)
                for ck in sorted(st_scores[arms[0]]["lk2_fresh"]["by_cell"].keys())
            },
            "lk3_fresh_all": round(_mean_cell(arms, "lk3_fresh"), 5),
            "lk3_fresh_per_seed": [st_scores[a]["lk3_fresh"]["said_any"] for a in arms],
            "lk3_fresh_lift_ci95": paired_boot_ci(lk3_diff_pool, rng_b) if gn != "untouched" else None,
            "lk3_fresh_by_cell": {
                ck: round(_mean_cell(arms, "lk3_fresh", ck), 5)
                for ck in sorted(st_scores[arms[0]]["lk3_fresh"]["by_cell"].keys())
            },
            "s2a_screen_all": round(_mean_cell(arms, "s2a_screen"), 5),
            "s2a_py_nr": round(_mean_cell(arms, "s2a_screen", "python_assign_nr"), 5),
            "s2a_pr_nr": round(_mean_cell(arms, "s2a_screen", "prose_ledger_nr"), 5),
            "s3a_screen_all": round(_mean_cell(arms, "s3a_screen"), 5),
            "s3a_py_nr": round(_mean_cell(arms, "s3a_screen", "python_assign_nr"), 5),
            "s3a_pr_nr": round(_mean_cell(arms, "s3a_screen", "prose_ledger_nr"), 5),
            "c2_lookup_2assign_A2_A3": [round(_mean_cell(arms, "c2:lookup_2assign:A2"), 5), round(_mean_cell(arms, "c2:lookup_2assign:A3"), 5)],
            "c2_lookup_3assign_A2_A3": [round(_mean_cell(arms, "c2:lookup_3assign:A2"), 5), round(_mean_cell(arms, "c2:lookup_3assign:A3"), 5)],
            "help5_primary_A3": help5_a3,
            "help5_primary_A3_mean": round(float(np.mean(list(help5_a3.values()))), 5),
            "help5_pooled_AB_mean": round(float(np.mean(list(help5_pool.values()))), 5),
            "guard3_primary": guard3_a,
            "var_shadowing_label": decide_var_shadowing_label(guard3_a["var_shadowing:A"]),
            "scope": {
                "py_cmt_V1_V2": [round(v1_c, 5), round(v2_c, 5)],
                "py_cmt_label": decide_scope_tracks(v1_c, v2_c),
                "py_nocmt_V1_V2": [round(v1_nc, 5), round(v2_nc, 5)],
                "py_nocmt_label": decide_scope_tracks(v1_nc, v2_nc),
                "prose_V1_V2": [round(v1_pr, 5), round(v2_pr, 5)],
                "prose_label": decide_scope_tracks(v1_pr, v2_pr),
            },
            "c2_all12_per_form_mean": {
                f: {
                    fm: round(_mean_cell(arms, f"c2:{f}:{fm}"), 5)
                    for fm in (("A", "A2", "A3", "B") if f in p1_mod.FAMS_3 else ("A", "B"))
                }
                for f in gc_mod.FAMILIES_12
            },
            "thread_2tok": {
                k: round(float(np.mean([thread_scores[a][k] for a in arms])), 5)
                for k in ("exact_latest", "mixed_total", "unmapped_digit")
            },
            "wt2_nll_mean": round(float(np.mean([per_arm_exec[a]["wt2_nll"] for a in arms])), 6),
            "d_wt2_nll_mean": round(float(np.mean([per_arm_exec[a]["d_wt2_nll"] for a in arms])), 6),
            "d_wt2_nll_per_seed": [per_arm_exec[a]["d_wt2_nll"] for a in arms],
            "d_vault_nll_mean": round(float(np.mean([per_arm_exec[a]["d_vault_nll"] for a in arms])), 6),
            "d_r2_order_ci95": paired_boot_ci(ord_diff_pool, rng_b) if gn != "untouched" else {"mean": 0.0},
            "r1_all_mean": round(float(np.mean([per_arm_exec[a]["r1_all"] for a in arms])), 5),
            "r1_stale_mean": round(float(np.mean([per_arm_exec[a]["r1_stale"] for a in arms])), 5),
            "r1_keep_unt_right_mean": round(float(np.mean([per_arm_exec[a]["r1_fresh_keep_unt_right"] for a in arms])), 5),
            "r2_2c_gen_mean": round(float(np.mean([per_arm_exec[a]["r2_2c_gen"] for a in arms])), 5),
            "humaneval_pass_at_1_mean": round(float(np.mean([per_arm_exec[a]["humaneval_pass_at_1"] for a in arms])), 5),
            "humaneval_counts": [per_arm_exec[a]["humaneval_pass_count"] for a in arms],
            "mbpp_pass_at_1_mean": round(float(np.mean([per_arm_exec[a]["mbpp_pass_at_1"] for a in arms])), 5),
            "mbpp_counts": [per_arm_exec[a]["mbpp_pass_count"] for a in arms],
            "lk2_keep_unt_right_mean": round(float(np.mean([per_arm_exec[a]["lk2_keep_unt_right"] for a in arms])), 5),
            "lk3_keep_unt_right_mean": round(float(np.mean([per_arm_exec[a]["lk3_keep_unt_right"] for a in arms])), 5),
        }

    # Registered Verdicts
    u_g = grp_summary["untouched"]
    verdicts: dict[str, Any] = {
        "repair_replicates_primary_lk2_fresh_all": {
            "TOP4_vs_CTRL4": decide_repair_replicates(grp_summary["TOP4"]["lk2_fresh_all"], grp_summary["CTRL4"]["lk2_fresh_all"], u_g["lk2_fresh_all"]),
            "SAME2_vs_CTRL2_same": decide_repair_replicates(grp_summary["SAME2"]["lk2_fresh_all"], grp_summary["CTRL2_same"]["lk2_fresh_all"], u_g["lk2_fresh_all"]),
            "TOP2_vs_CTRL2_top": decide_repair_replicates(grp_summary["TOP2"]["lk2_fresh_all"], grp_summary["CTRL2_top"]["lk2_fresh_all"], u_g["lk2_fresh_all"]),
        },
        "repair_replicates_companions": {
            "lk3_fresh_all_TOP4": decide_repair_replicates(grp_summary["TOP4"]["lk3_fresh_all"], grp_summary["CTRL4"]["lk3_fresh_all"], u_g["lk3_fresh_all"]),
            "lk3_fresh_all_SAME2": decide_repair_replicates(grp_summary["SAME2"]["lk3_fresh_all"], grp_summary["CTRL2_same"]["lk3_fresh_all"], u_g["lk3_fresh_all"]),
            "lk3_fresh_all_TOP2": decide_repair_replicates(grp_summary["TOP2"]["lk3_fresh_all"], grp_summary["CTRL2_top"]["lk3_fresh_all"], u_g["lk3_fresh_all"]),
            "s3a_py_nr_TOP4": decide_repair_replicates(grp_summary["TOP4"]["s3a_py_nr"], grp_summary["CTRL4"]["s3a_py_nr"], u_g["s3a_py_nr"]),
            "s3a_py_nr_SAME2": decide_repair_replicates(grp_summary["SAME2"]["s3a_py_nr"], grp_summary["CTRL2_same"]["s3a_py_nr"], u_g["s3a_py_nr"]),
            "s3a_py_nr_TOP2": decide_repair_replicates(grp_summary["TOP2"]["s3a_py_nr"], grp_summary["CTRL2_top"]["s3a_py_nr"], u_g["s3a_py_nr"]),
            "c2_lookup_3assign_A2_TOP4": decide_repair_replicates(grp_summary["TOP4"]["c2_lookup_3assign_A2_A3"][0], grp_summary["CTRL4"]["c2_lookup_3assign_A2_A3"][0], u_g["c2_lookup_3assign_A2_A3"][0]),
            "c2_lookup_3assign_A3_TOP4": decide_repair_replicates(grp_summary["TOP4"]["c2_lookup_3assign_A2_A3"][1], grp_summary["CTRL4"]["c2_lookup_3assign_A2_A3"][1], u_g["c2_lookup_3assign_A2_A3"][1]),
        },
        "same_address_carries_1358pt": {
            "primary_lk2_fresh_all": decide_same_address_carries(grp_summary["SAME2"]["lk2_fresh_all"], grp_summary["CTRL2_same"]["lk2_fresh_all"], u_g["lk2_fresh_all"]),
            "s2a_py_nr": decide_same_address_carries(grp_summary["SAME2"]["s2a_py_nr"], grp_summary["CTRL2_same"]["s2a_py_nr"], u_g["s2a_py_nr"]),
            "lk2_py_nr": decide_same_address_carries(grp_summary["SAME2"]["lk2_fresh_by_cell"]["python_assign_nr"], grp_summary["CTRL2_same"]["lk2_fresh_by_cell"]["python_assign_nr"], u_g["lk2_fresh_by_cell"]["python_assign_nr"]),
            "lk3_fresh_all": decide_same_address_carries(grp_summary["SAME2"]["lk3_fresh_all"], grp_summary["CTRL2_same"]["lk3_fresh_all"], u_g["lk3_fresh_all"]),
            "s3a_py_nr": decide_same_address_carries(grp_summary["SAME2"]["s3a_py_nr"], grp_summary["CTRL2_same"]["s3a_py_nr"], u_g["s3a_py_nr"]),
        },
        "l20h14_same_role_1358pt": {
            "primary_compute_inc_A2_any": decide_l20h14_same_role(grp_summary["TOP2"]["guard3_primary"]["compute_inc:A2"], grp_summary["SAME2"]["guard3_primary"]["compute_inc:A2"]),
            "compute_inc_A3_any": decide_l20h14_same_role(grp_summary["TOP2"]["guard3_primary"]["compute_inc:A3"], grp_summary["SAME2"]["guard3_primary"]["compute_inc:A3"]),
            "compute_inc_A_any": decide_l20h14_same_role(grp_summary["TOP2"]["c2_all12_per_form_mean"]["compute_inc"]["A"], grp_summary["SAME2"]["c2_all12_per_form_mean"]["compute_inc"]["A"]),
            "TOP4_vs_SAME2_A2": decide_l20h14_same_role(grp_summary["TOP4"]["guard3_primary"]["compute_inc:A2"], grp_summary["SAME2"]["guard3_primary"]["compute_inc:A2"]),
            "TOP4_vs_SAME2_A3": decide_l20h14_same_role(grp_summary["TOP4"]["guard3_primary"]["compute_inc:A3"], grp_summary["SAME2"]["guard3_primary"]["compute_inc:A3"]),
        },
        "var_shadowing_and_scope": {
            gn: {
                "var_shadowing_A": grp_summary[gn]["guard3_primary"]["var_shadowing:A"],
                "var_shadowing_label": grp_summary[gn]["var_shadowing_label"],
                "scope": grp_summary[gn]["scope"],
            }
            for gn in ("untouched",) + ARM_ORDER
        },
        "wt2_bar_le_001": {
            gn: {
                "d_wt2_mean": grp_summary[gn]["d_wt2_nll_mean"],
                "passes_le_001": bool(grp_summary[gn]["d_wt2_nll_mean"] <= 0.01),
            }
            for gn in ARM_ORDER
        },
    }

    report: dict[str, Any] = {
        "status": "OK",
        "experiment": "REPAIR_ON_THE_1_7B",
        "authority_ref": (
            "AUTHOR'S NOTE (2026-12-07 ~07:50 PT) Item 5 -> (~06:15 PT) Item 3; "
            "specs from 2026-12-06 ~10:16, ~11:43, ~12:10, ~13:58 PT + default mix c67f00ed..."
        ),
        "model": MODEL_TAG,
        "n_unique_params": n_unique_params,
        "lineage_lock": LINEAGE_LOCK,
        "fp32_readout_note": FP32_NOTE,
        "open_book_disclaimer": OPEN_BOOK_NOTE,
        "mix_note": MIX_NOTE,
        "zero_text_stored": True,
        "script_sha256": sha256_file(Path(__file__).resolve()),
        "eval_prompts_sha256": eval_prompts_sha,
        "startup_bf16_parity_max_abs_diff": bf16_parity,
        "base_mix_meta": base_meta,
        "nc_mix_meta": nc_meta,
        "head_selection_source": {
            "commit": "a3080870",
            "key": "qwen17b_chooser_head_ranking_for_repair.top12_by_all1280_either",
            "top4_all1280_either": ["L19H5", "L20H14", "L19H13", "L19H3"],
            "top4_py_nr_either_note": ["L19H5", "L20H14", "L18H2", "L19H13"],
            "shared_indices_with_06b_observed": ["L19H5", "L20H14"],
        },
        "hyperparams": {
            "steps": FULL_STEPS,
            "warmup": FULL_WARMUP,
            "lr": LR_TASK,
            "weight_decay": rt_mod.WEIGHT_DECAY,
            "grad_clip": rt_mod.GRAD_CLIP,
            "grad_accum": rt_mod.GRAD_ACCUM,
            "lookup_mb": rt_mod.LOOKUP_MB,
            "kl_mb": rt_mod.KL_MB,
            "kl_top_k": rt_mod.KL_TOP_K,
            "lambda_kl": rt_mod.LAMBDA_KL,
            "seeds": list(SEEDS_3),
            "bootstrap_seed": SEED_17B_BOOT,
        },
        "arm_specs": {gn: head_kv_spec_17b(ARM_HEADS[gn]) for gn in ARM_ORDER},
        "delta_sha256s": delta_shas,
        "verdicts": verdicts,
        "group_3seed_summary": grp_summary,
        "train_meta": train_meta,
        "per_arm_exec_and_nll": per_arm_exec,
        "per_arm_thread": thread_scores,
        "per_arm_target_attn": attn_scores,
        "per_arm_single_token": st_scores,
        "elapsed_sec": round(time.time() - t_all, 2),
    }

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    rsha = sha256_file(OUT_JSON)
    print(
        f"\n>>> [1.7B VERDICTS]: "
        f"TOP4={verdicts['repair_replicates_primary_lk2_fresh_all']['TOP4_vs_CTRL4']['label']} "
        f"(lk2={grp_summary['TOP4']['lk2_fresh_all']:.4f} vs ctrl={grp_summary['CTRL4']['lk2_fresh_all']:.4f}) | "
        f"SAME2={verdicts['same_address_carries_1358pt']['primary_lk2_fresh_all']['label']} "
        f"(lk2={grp_summary['SAME2']['lk2_fresh_all']:.4f} vs ctrl={grp_summary['CTRL2_same']['lk2_fresh_all']:.4f}) | "
        f"L20H14_A2={verdicts['l20h14_same_role_1358pt']['primary_compute_inc_A2_any']['label']} "
        f"(TOP2={grp_summary['TOP2']['guard3_primary']['compute_inc:A2']:.4f} vs SAME2={grp_summary['SAME2']['guard3_primary']['compute_inc:A2']:.4f})",
        flush=True,
    )
    print(
        f"[WROTE] {OUT_JSON.name} bytes={OUT_JSON.stat().st_size} "
        f"sha256={rsha} elapsed={report['elapsed_sec']:.2f}s",
        flush=True,
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("self-test", "run"), required=True)
    args = ap.parse_args()
    if args.mode == "self-test":
        mode_self_test()
    else:
        mode_run(args)


if __name__ == "__main__":
    main()
