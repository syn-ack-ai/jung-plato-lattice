#!/usr/bin/env python3
"""
SELECTIVE REPAIR — Part 2 of 2 (R1, R1b, S2g_G1, 8B teacher-aimed R2 & S2g_R2, S2_AIM_SOFT,
matched controls CTRL_R1 & CTRL_R1b, + conditional R3).
Authority: ~09:45 Item 3, ~11:00 Item 7, ~12:10 Item 2, ~14:48 Item 1, ~15:10 Item 3.

Primary look-up form: A3 (clean ending 'assert {name} == ', NO comment). A2 & A reported alongside.
Reuses Part 1's EXACT 8,000-item guarded training mix (asserting exact SHA-256 =
5f5641d5a10877c6150b9b6de07faec3ff51109da172980eb8ea5b557ff8c0c0; 0 overlap with all eval splits).

Stage 0 (Qwen3-8B-Base, unloaded strictly before loading 0.6B):
  Capture exact t_read mean attention map across the 4 selective 8B heads
  {L23H4, L29H11, L24H23, L28H0} (from a3080870 TEACHER_AIM_SELECTIVE) on all 8,000 guarded
  items; keep ONLY items 8B answers correctly (fp32 read-out); report kept/removed counts per
  family and form. Zero answer labels enter R2 / S2g_R2 training.

Part 2 Arms (3 seeds 101..103, 500 steps, warmup=30, lambda_kl=1.0, kl_top_k=32 vs untouched ref):
  1. R1          : 4 choosers {L19H4, L19H5, L20H14, L21H8} (917,504), guarded TASK CE, lr=3e-4
  2. R1b         : 4 choosers + G1 {L17H1, L17H2, L18H1, L18H2} (1,966,080), guarded TASK CE, lr=3e-4
  3. S2g_G1      : S2 + G1 (1,441,792), guarded TASK CE, lr=3e-4
  4. R2          : 4 choosers (917,504), 8B-correct filtered, KL(p_teacher || p_student), lr=1e-4 (NO labels!)
  5. S2g_R2      : S2 (393,216), 8B-correct filtered, KL(p_teacher || p_student), lr=1e-4 (NO labels!)
  6. S2_AIM_SOFT : S2 (393,216), SEED_REPAIR_TRAIN 8k lookup mix, AIM masked to 0 once p_h(newest)>=0.65, lr=1e-4
  7. CTRL_R1     : CONTROL_4 {L19H0, L19H1, L20H4, L21H14} (917,504), guarded TASK CE, lr=3e-4
  8. CTRL_R1b    : CONTROL_4 + {L17H11, L17H12, L18H11, L18H12} (1,966,080), guarded TASK CE, lr=3e-4
  9. [Conditional] R3: 4 choosers, guarded CE + R2 teacher KL (8B-correct mix), lr=1e-4 — ONLY run if
     R1 and R2 EACH beat R0 (TASK_3s) on all 3 guards (var_shadowing, compute_inc, pronoun_reference).

Predictions logged before running:
  - ~11:00 Item 7: R1 trades look-up vs var_shadowing; R1b keeps both (AGAINST: R1 keeps both).
  - ~15:10 Item 3 (S2_AIM_SOFT): order shift <= +0.06, R1 fresh within 0.03 of untouched,
    lk2_fresh >= 0.85, cInc A3 any >= 0.60; reading AIM_LEVEL_SETS_ORDER_PULL if ORDER delta falls
    by >= half vs S2_AIM (+0.12088 -> <= +0.06044) with lk2_fresh within 0.05 of S2_AIM (>= 0.83776),
    else NOT_THE_LEVEL.
  - ~09:45 Item 3: SELECTIVE / STILL_OVER_APPLIES / LOST_THE_REPAIR / TEMPLATE_ONLY (both A3 & A2).
  - ~12:10 Item 2: TRACKS_SCOPE iff BOTH V1 >= 0.90 AND V2 >= 0.90 on same wording (Py & prose separate).

Single-token accuracy uses fp32 read-out (400/400 match fp64; bf16 matches 379/400 bs=32).
Zero text stored; 300 W cap + live watchdog; GPU unloaded strictly before CPU sandbox.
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
import types
from collections import Counter
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import numpy as np

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

SCRIPT_DIR = Path(__file__).resolve().parent
RIGOROUS_DIR = SCRIPT_DIR.parent
OUT_DIR_DEFAULT = RIGOROUS_DIR / "v4_reasoning_unlock"
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import run_exploratory_5model_forward_bundle_cuda as fb_mod  # noqa: E402
import run_exploratory_aim_two_heads_cuda as aim_mod  # noqa: E402
import run_exploratory_boundary_cuda as bnd_mod  # noqa: E402
import run_exploratory_clean_wording_and_hint_cuda as cw_mod  # noqa: E402
import run_exploratory_gap_census_and_teacher_aim_cuda as gc_mod  # noqa: E402
import run_exploratory_open_book_cuda as ob_mod  # noqa: E402
import run_exploratory_qwen06b_chooser_retrain as rt_mod  # noqa: E402
import run_exploratory_selective_repair_part1_cuda as p1_mod  # noqa: E402
import run_exploratory_who_overturns_and_thread_check_cuda as wt_mod  # noqa: E402

REV_Q06 = "da87bfb608c14b7cf20ba1ce41287e8de496c0cd"
REV_Q8B = "49e3418fbbbca6ecbdf9608b4d22e5a407081db4"
EXPECTED_MIX_SHA = "5f5641d5a10877c6150b9b6de07faec3ff51109da172980eb8ea5b557ff8c0c0"
TEACHER_8B_HEADS = ((23, 4), (29, 11), (24, 23), (28, 0))
AIM_SOFT_CAP = 0.65
S2_AIM_REF_ORD_DELTA = 0.12088  # committed b7675fe
S2_AIM_REF_LK2 = 0.88776        # committed b7675fe
SEEDS_3 = (101, 102, 103)
FULL_STEPS = 500
FULL_WARMUP = 30
LR_TASK = 3e-4
LR_AIM = 1e-4

G1_HEADS = ((17, 1), (17, 2), (18, 1), (18, 2))
CTRL_G1_HEADS = ((17, 11), (17, 12), (18, 11), (18, 12))
CHOOSER_4 = ((19, 4), (19, 5), (20, 14), (21, 8))
S2_HEADS = ((19, 4), (19, 5))
CTRL_4 = ((19, 0), (19, 1), (20, 4), (21, 14))

HEAD_GROUPS_P2: dict[str, tuple[tuple[int, int], ...]] = {
    "R1":          CHOOSER_4,
    "R1b":         CHOOSER_4 + G1_HEADS,
    "S2g_G1":      S2_HEADS + G1_HEADS,
    "R2":          CHOOSER_4,
    "S2g_R2":      S2_HEADS,
    "S2_AIM_SOFT": S2_HEADS,
    "CTRL_R1":     CTRL_4,
    "CTRL_R1b":    CTRL_4 + CTRL_G1_HEADS,
    "R3":          CHOOSER_4,
}

# (group_name, mode_kind, lr)
BASE_SPECS_P2: list[tuple[str, str, float]] = [
    ("R1",          "GUARD_CE",     LR_TASK),
    ("R1b",         "GUARD_CE",     LR_TASK),
    ("S2g_G1",      "GUARD_CE",     LR_TASK),
    ("R2",          "TEACHER_KL",   LR_AIM),
    ("S2g_R2",      "TEACHER_KL",   LR_AIM),
    ("S2_AIM_SOFT", "AIM_SOFT_065", LR_AIM),
    ("CTRL_R1",     "GUARD_CE",     LR_TASK),
    ("CTRL_R1b",    "GUARD_CE",     LR_TASK),
]


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


@contextmanager
def sparse_qk_patch_ext(model: Any, heads: tuple[tuple[int, int], ...], device: Any):
    """Exact rt_mod sparse Q/K patch extended for TEACHER_KL (soft target dist) & AIM_SOFT_065."""
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from transformers.models.qwen3.modeling_qwen3 import (
        ALL_ATTENTION_FUNCTIONS,
        apply_rotary_pos_emb,
        eager_attention_forward,
    )

    spec = rt_mod.head_kv_spec(heads)
    q_by_l = {int(k): list(v) for k, v in spec["q_by_layer"].items()}
    kv_by_l = {int(k): list(v) for k, v in spec["kv_by_layer"].items()}
    target_layers = sorted(q_by_l.keys())
    hd = rt_mod.HEAD_DIM
    dm = rt_mod.D_MODEL
    gqa = rt_mod.GQA_GROUP

    dq_params: dict[tuple[int, int], nn.Parameter] = {}
    dk_params: dict[tuple[int, int], nn.Parameter] = {}
    all_params: list[nn.Parameter] = []
    for li in target_layers:
        attn = model.model.layers[li].self_attn
        assert attn.q_proj.bias is None and attn.k_proj.bias is None
        for h in q_by_l[li]:
            p = nn.Parameter(torch.zeros(hd, dm, dtype=torch.float32, device=device))
            dq_params[(li, h)] = p; all_params.append(p)
        for g in kv_by_l[li]:
            p = nn.Parameter(torch.zeros(hd, dm, dtype=torch.float32, device=device))
            dk_params[(li, g)] = p; all_params.append(p)

    ctx: dict[str, Any] = {
        "mode": None,      # None | "TEACHER_KL" | "AIM_SOFT"
        "t_read": None,    # (bs,)
        "att_2d": None,    # (bs, L)
        "p_tgt": None,     # (bs, L) float32 teacher probs for TEACHER_KL
        "pos_prev": None,  # (bs,) long for AIM_SOFT
        "cap": AIM_SOFT_CAP,
        "loss_terms": [],
        "active_frac": [],
        "prob_vals": {},
        "check_bf16": False,
        "prob_vals_bf16": {},
    }
    saved = []
    try:
        for li in target_layers:
            attn = model.model.layers[li].self_attn
            saved.append((attn, attn.forward))
            qhs, kvs = q_by_l[li], kv_by_l[li]

            def _mk(layer_i: int, qhl: list[int], kvl: list[int]):
                def _fwd(self, hidden_states, position_embeddings, attention_mask, past_key_values=None, **kwargs):
                    inp_sh = hidden_states.shape[:-1]
                    hid_sh = (*inp_sh, -1, self.head_dim)
                    dt = hidden_states.dtype
                    q_sl = list(F.linear(hidden_states, self.q_proj.weight).split(self.head_dim, dim=-1))
                    for hh in qhl:
                        q_sl[hh] = q_sl[hh] + F.linear(hidden_states, dq_params[(layer_i, hh)].to(dt))
                    k_sl = list(F.linear(hidden_states, self.k_proj.weight).split(self.head_dim, dim=-1))
                    for gg in kvl:
                        k_sl[gg] = k_sl[gg] + F.linear(hidden_states, dk_params[(layer_i, gg)].to(dt))
                    q_st = self.q_norm(torch.cat(q_sl, dim=-1).view(hid_sh)).transpose(1, 2)
                    k_st = self.k_norm(torch.cat(k_sl, dim=-1).view(hid_sh)).transpose(1, 2)
                    v_st = self.v_proj(hidden_states).view(hid_sh).transpose(1, 2)
                    cos, sin = position_embeddings
                    q_st, k_st = apply_rotary_pos_emb(q_st, k_st, cos, sin)
                    if past_key_values is not None:
                        k_st, v_st = past_key_values.update(k_st, v_st, self.layer_idx)

                    md_k = ctx["mode"]
                    if md_k is not None:
                        tr, a2 = ctx["t_read"], ctx["att_2d"]
                        bs_c = tr.size(0)
                        bi = torch.arange(bs_c, device=q_st.device)
                        L_seq = k_st.size(2)
                        vk = (a2 == 1) & (torch.arange(L_seq, device=q_st.device).unsqueeze(0) <= tr.unsqueeze(1))
                        for hh in qhl:
                            gg = hh // gqa
                            sc = torch.bmm(q_st[bi, hh, tr, :].float().unsqueeze(1), k_st[:, gg, :, :].float().transpose(1, 2)).squeeze(1) * float(self.scaling)
                            sc = sc.masked_fill(~vk, -1e9)
                            lp = F.log_softmax(sc, dim=-1)
                            if md_k == "TEACHER_KL":
                                pt = ctx["p_tgt"]  # (bs, L), 0 outside valid_k
                                ce_h = -(pt * lp).sum(dim=-1)
                                h_t = -(pt * (pt.clamp_min(1e-12)).log()).sum(dim=-1)
                                ctx["loss_terms"].append((ce_h - h_t).clamp_min(0.0))
                                ctx["prob_vals"][f"L{layer_i}H{hh}"] = lp.detach().exp()
                                if ctx.get("check_bf16"):
                                    sc16 = (torch.bmm(q_st[bi, hh, tr, :].unsqueeze(1), k_st[:, gg, :, :].transpose(1, 2)).squeeze(1) * self.scaling).float()
                                    ctx["prob_vals_bf16"][f"L{layer_i}H{hh}"] = F.softmax(sc16.masked_fill(~vk, -1e9), dim=-1).to(dt).float().detach()
                            elif md_k == "AIM_SOFT":
                                pp = ctx["pos_prev"]
                                p_now = lp[bi, pp].detach().exp()
                                m_act = (p_now < float(ctx["cap"])).float()
                                ctx["loss_terms"].append((-lp[bi, pp]) * m_act)
                                ctx["active_frac"].append(float(m_act.mean().item()))
                                ctx["prob_vals"][f"L{layer_i}H{hh}"] = float(p_now.mean().item())

                    iface = ALL_ATTENTION_FUNCTIONS.get_interface(self.config._attn_implementation, eager_attention_forward)
                    ao, aw = iface(self, q_st, k_st, v_st, attention_mask, dropout=0.0 if self.training else self.attention_dropout, scaling=self.scaling, sliding_window=self.sliding_window, **kwargs)
                    return self.o_proj(ao.reshape(*inp_sh, -1).contiguous()), aw
                return _fwd
            attn.forward = types.MethodType(_mk(li, qhs, kvs), attn)
        yield {"params": all_params, "dq": dq_params, "dk": dk_params, "ctx": ctx, "spec": spec}
    finally:
        for attn, orig_f in saved:
            attn.forward = orig_f


def build_or_load_8b_teacher_cache(
    cache_path: Path,
    snap_8b: Path,
    train_items: list[dict[str, Any]],
    pad_id: int,
    device: Any,
    batch_size: int = 32,
) -> tuple[list[int], list[np.ndarray], dict[str, Any]]:
    """Run Qwen3-8B-Base once on 8,000 guarded items; filter to 8B-correct; save compact fp16 cache."""
    import torch
    from transformers import AutoModelForCausalLM
    from transformers.models.qwen3.modeling_qwen3 import apply_rotary_pos_emb

    if cache_path.exists():
        pl = torch.load(cache_path, map_location="cpu", weights_only=False)
        if pl.get("mix_sha256") == EXPECTED_MIX_SHA:
            print(f"  [8B CACHE HIT] {cache_path.name}: kept={len(pl['kept_indices'])}/{len(train_items)}", flush=True)
            return pl["kept_indices"], [x.numpy() for x in pl["probs_fp16"]], pl["filter_report"]

    t0 = time.time()
    print(f"\n==================== [STAGE 0] Qwen3-8B-Base TEACHER CACHE ({len(train_items)} items) ====================", flush=True)
    m8 = AutoModelForCausalLM.from_pretrained(str(snap_8b), dtype=torch.bfloat16, attn_implementation="sdpa", local_files_only=True).to(device)
    m8.eval()
    W_fp32 = m8.lm_head.weight.detach().float()

    by_l: dict[int, list[int]] = {}
    for l, h in TEACHER_8B_HEADS:
        by_l.setdefault(l, []).append(h)
    ctx_t: dict[str, Any] = {}
    saved_f = []
    N = len(train_items)
    n_h_t = float(len(TEACHER_8B_HEADS))

    kept_idx: list[int] = []
    kept_probs: list[Any] = []
    tot_by_grp: Counter[str] = Counter()
    ok_by_grp: Counter[str] = Counter()
    tot_by_fam: Counter[str] = Counter()
    ok_by_fam: Counter[str] = Counter()
    max_sum_err = 0.0

    try:
        for li in sorted(by_l.keys()):
            attn = m8.model.layers[li].self_attn
            orig_f = attn.forward
            saved_f.append((attn, orig_f))
            qhs = by_l[li]

            def _mk_t(layer_i: int, qhl: list[int], bf: Any):
                def _wrap(self, hidden_states, position_embeddings, attention_mask, past_key_values=None, **kwargs):
                    with torch.inference_mode():
                        inp_sh = hidden_states.shape[:-1]
                        hid_sh = (*inp_sh, -1, self.head_dim)
                        q = self.q_norm(self.q_proj(hidden_states).view(hid_sh)).transpose(1, 2)
                        k = self.k_norm(self.k_proj(hidden_states).view(hid_sh)).transpose(1, 2)
                        cos, sin = position_embeddings
                        q, k = apply_rotary_pos_emb(q, k, cos, sin)
                        tr, a2 = ctx_t["tr"], ctx_t["a2"]
                        bi = torch.arange(tr.size(0), device=q.device)
                        L_seq = k.size(2)
                        vk = (a2 == 1) & (torch.arange(L_seq, device=q.device).unsqueeze(0) <= tr.unsqueeze(1))
                        gqa = q.size(1) // k.size(1)
                        for hh in qhl:
                            gg = hh // gqa
                            sc = torch.bmm(q[bi, hh, tr, :].float().unsqueeze(1), k[:, gg, :, :].float().transpose(1, 2)).squeeze(1) * float(self.scaling)
                            sc = sc.masked_fill(~vk, -1e9)
                            ctx_t["sum_p"] += torch.softmax(sc, dim=-1)
                    return bf(hidden_states, position_embeddings, attention_mask, past_key_values=past_key_values, **kwargs)
                return _wrap
            attn.forward = types.MethodType(_mk_t(li, qhs, orig_f), attn)

        with torch.inference_mode():
            for s0 in range(0, N, batch_size):
                e0 = min(N, s0 + batch_size)
                sub = train_items[s0:e0]
                bs = len(sub)
                ml = max(len(x["input_ids"]) for x in sub)
                inp = torch.full((bs, ml), pad_id, dtype=torch.long, device=device)
                am = torch.zeros((bs, ml), dtype=torch.long, device=device)
                for j, x in enumerate(sub):
                    L_j = len(x["input_ids"])
                    inp[j, :L_j] = torch.tensor(x["input_ids"], dtype=torch.long, device=device)
                    am[j, :L_j] = 1
                tr = torch.tensor([x["t_read"] for x in sub], dtype=torch.long, device=device)
                ctx_t["tr"] = tr; ctx_t["a2"] = am
                ctx_t["sum_p"] = torch.zeros((bs, ml), dtype=torch.float32, device=device)
                hl = m8.model(input_ids=inp, attention_mask=am, use_cache=False).last_hidden_state[torch.arange(bs, device=device), tr].float()
                top1 = (hl @ W_fp32.T).argmax(dim=-1).cpu().numpy()
                mp = (ctx_t["sum_p"] / n_h_t).cpu()
                for j, x in enumerate(sub):
                    g = x["group_tag"]; fm = x["family_tag"]
                    tot_by_grp[g] += 1; tot_by_fam[fm] += 1
                    if int(top1[j]) == int(x["ans_tid"]):
                        ok_by_grp[g] += 1; ok_by_fam[fm] += 1
                        L_j = len(x["input_ids"])
                        pv = mp[j, :L_j]
                        err = abs(float(pv.sum().item()) - 1.0)
                        if err > max_sum_err:
                            max_sum_err = err
                        kept_idx.append(s0 + j)
                        kept_probs.append(pv.to(torch.float16).clone())
                if (s0 // batch_size) % 50 == 0:
                    print(f"    8B cache {e0:4d}/{N} ({time.time()-t0:5.1f}s) kept={len(kept_idx)}", flush=True)
    finally:
        for attn, orig_f in saved_f:
            attn.forward = orig_f
        del W_fp32, m8
        gc.collect()
        torch.cuda.empty_cache()

    assert max_sum_err < 1e-3, f"Teacher attention sum err: {max_sum_err}"
    filter_rep = {
        "teacher_model": f"Qwen/Qwen3-8B-Base@{REV_Q8B[:12]}",
        "teacher_heads": [f"L{l}H{h}" for l, h in TEACHER_8B_HEADS],
        "n_input": N,
        "n_kept": len(kept_idx),
        "n_removed": N - len(kept_idx),
        "kept_share": round(len(kept_idx) / float(N), 5),
        "max_prob_sum_err": round(max_sum_err, 7),
        "by_group": {
            g: {"total": tot_by_grp[g], "kept": ok_by_grp[g], "removed": tot_by_grp[g] - ok_by_grp[g], "acc": round(ok_by_grp[g] / float(tot_by_grp[g]), 5)}
            for g in sorted(tot_by_grp)
        },
        "by_family_cell": {
            fm: {"total": tot_by_fam[fm], "kept": ok_by_fam[fm], "removed": tot_by_fam[fm] - ok_by_fam[fm], "acc": round(ok_by_fam[fm] / float(tot_by_fam[fm]), 5)}
            for fm in sorted(tot_by_fam)
        },
        "elapsed_sec": round(time.time() - t0, 2),
    }
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"mix_sha256": EXPECTED_MIX_SHA, "kept_indices": kept_idx, "probs_fp16": kept_probs, "filter_report": filter_rep}, cache_path)
    print(f"  [8B CACHE DONE] kept={len(kept_idx)}/{N} ({filter_rep['kept_share']:.4f}) removed={N-len(kept_idx)} in {filter_rep['elapsed_sec']:.1f}s | by_group={ {k:v['kept'] for k,v in filter_rep['by_group'].items()} }", flush=True)
    return kept_idx, [x.numpy() for x in kept_probs], filter_rep


def train_p2_arm(
    stu: Any,
    ref: Any,
    base_sd_cpu: dict[str, Any],
    mode_kind: str,  # "GUARD_CE" | "TEACHER_KL" | "AIM_SOFT_065" | "R3_CE_PLUS_TKL"
    train_items: list[dict[str, Any]],
    t_probs_list: list[np.ndarray] | None,
    pack: dict[str, Any],
    pad_id: int,
    device: Any,
    heads: tuple[tuple[int, int], ...],
    lr: float,
    seed: int,
    save_delta_path: Path,
    verify_parity: bool = False,
) -> dict[str, Any]:
    import torch
    import torch.nn.functional as F

    torch.manual_seed(seed); np.random.seed(seed)
    rng = np.random.default_rng(seed)
    stu.load_state_dict(base_sd_cpu, strict=True)
    for p in stu.parameters():
        p.requires_grad_(False)
    stu.config._attn_implementation = "sdpa"
    stu.eval()

    n_tr = len(train_items)
    lk_perm = rng.permutation(n_tr); lk_ptr = 0
    kl_pool = pack["train_local"]; kl_perm = rng.permutation(len(kl_pool)); kl_ptr = 0
    par_err = None
    log_hist = []
    t0 = time.time()

    with sparse_qk_patch_ext(stu, heads, device) as sp:
        if verify_parity and mode_kind in ("TEACHER_KL", "AIM_SOFT_065"):
            sub_c = train_items[:4]; ml_c = max(len(x["input_ids"]) for x in sub_c)
            ic = torch.full((4, ml_c), pad_id, dtype=torch.long, device=device)
            ac = torch.zeros((4, ml_c), dtype=torch.long, device=device)
            for j, x in enumerate(sub_c):
                ic[j, : len(x["input_ids"])] = torch.tensor(x["input_ids"], dtype=torch.long, device=device)
                ac[j, : len(x["input_ids"])] = 1
            tr_c = torch.tensor([x["t_read"] for x in sub_c], dtype=torch.long, device=device)
            stu.config._attn_implementation = "eager"
            sp["ctx"]["t_read"] = tr_c; sp["ctx"]["att_2d"] = ac
            sp["ctx"]["loss_terms"] = []; sp["ctx"]["prob_vals"] = {}; sp["ctx"]["active_frac"] = []
            sp["ctx"]["check_bf16"] = (mode_kind == "TEACHER_KL"); sp["ctx"]["prob_vals_bf16"] = {}
            if mode_kind == "TEACHER_KL":
                pt_c = torch.zeros((4, ml_c), dtype=torch.float32, device=device)
                for j in range(4):
                    pv = t_probs_list[j].astype(np.float32)
                    assert len(pv) == len(sub_c[j]["input_ids"])
                    pt_c[j, : len(pv)] = torch.tensor(pv, device=device)
                sp["ctx"]["mode"] = "TEACHER_KL"; sp["ctx"]["p_tgt"] = pt_c
            else:
                pp_c = torch.tensor([x["pos_prev"] for x in sub_c], dtype=torch.long, device=device)
                sp["ctx"]["mode"] = "AIM_SOFT"; sp["ctx"]["pos_prev"] = pp_c
            with torch.inference_mode():
                oe = stu(input_ids=ic, attention_mask=ac, output_attentions=True, use_cache=False)
            md = 0.0; md_mean = 0.0; md_bf16 = 0.0
            bi = torch.arange(4, device=device)
            for li, hh in sorted(set(heads)):
                tag_h = f"L{li}H{hh}"
                if mode_kind == "TEACHER_KL":
                    ep = oe.attentions[li][bi, hh, tr_c, :].float()
                    diff32 = (ep - sp["ctx"]["prob_vals"][tag_h]).abs()
                    md = max(md, float(diff32.max().item()))
                    md_mean = max(md_mean, float(diff32.mean().item()))
                    md_bf16 = max(md_bf16, float((ep - sp["ctx"]["prob_vals_bf16"][tag_h]).abs().max().item()))
                else:
                    ep = float(oe.attentions[li][bi, hh, tr_c, pp_c].float().mean().item())
                    md = max(md, abs(ep - sp["ctx"]["prob_vals"][tag_h]))
            sp["ctx"]["mode"] = None; sp["ctx"]["check_bf16"] = False
            sp["ctx"]["loss_terms"] = []; sp["ctx"]["prob_vals"] = {}; sp["ctx"]["prob_vals_bf16"] = {}
            del oe
            stu.config._attn_implementation = "sdpa"
            if mode_kind == "TEACHER_KL":
                assert md_bf16 < 1e-4 and md_mean < 5e-3 and md < 5e-2, f"Parity failed ({mode_kind}): bf16={md_bf16} mean={md_mean} fp32_max={md}"
                par_err = {"fp32_max": round(md, 6), "fp32_mean": round(md_mean, 6), "bf16_exact_max": round(md_bf16, 6)}
            else:
                assert md < 1.5e-2, f"Parity failed ({mode_kind}): {md}"
                par_err = round(md, 6)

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
            s_aux = s_ce = s_kl = s_act = 0.0
            for _ga in range(rt_mod.GRAD_ACCUM):
                if lk_ptr + rt_mod.LOOKUP_MB > n_tr:
                    lk_perm = rng.permutation(n_tr); lk_ptr = 0
                b_idx = lk_perm[lk_ptr : lk_ptr + rt_mod.LOOKUP_MB].tolist(); lk_ptr += rt_mod.LOOKUP_MB
                ml = max(len(train_items[g]["input_ids"]) for g in b_idx)
                inp_l = torch.full((rt_mod.LOOKUP_MB, ml), pad_id, dtype=torch.long, device=device)
                att_l = torch.zeros((rt_mod.LOOKUP_MB, ml), dtype=torch.long, device=device)
                for j, g in enumerate(b_idx):
                    ids = train_items[g]["input_ids"]
                    inp_l[j, : len(ids)] = torch.tensor(ids, dtype=torch.long, device=device)
                    att_l[j, : len(ids)] = 1
                tr_t = torch.tensor([train_items[g]["t_read"] for g in b_idx], dtype=torch.long, device=device)

                if mode_kind == "GUARD_CE":
                    ans_t = torch.tensor([train_items[g]["ans_tid"] for g in b_idx], dtype=torch.long, device=device)
                    lg = stu(input_ids=inp_l, attention_mask=att_l, use_cache=False).logits
                    l_ce = F.cross_entropy(lg[torch.arange(rt_mod.LOOKUP_MB, device=device), tr_t, :].float(), ans_t)
                    s_ce += float(l_ce.item()) / rt_mod.GRAD_ACCUM
                    del lg
                    (l_ce / float(rt_mod.GRAD_ACCUM)).backward()
                    del l_ce
                elif mode_kind == "TEACHER_KL":
                    pt_b = torch.zeros((rt_mod.LOOKUP_MB, ml), dtype=torch.float32, device=device)
                    for j, g in enumerate(b_idx):
                        pv = t_probs_list[g].astype(np.float32)
                        pt_b[j, : len(pv)] = torch.tensor(pv, device=device)
                    sp["ctx"]["mode"] = "TEACHER_KL"; sp["ctx"]["t_read"] = tr_t; sp["ctx"]["att_2d"] = att_l
                    sp["ctx"]["p_tgt"] = pt_b; sp["ctx"]["loss_terms"] = []; sp["ctx"]["prob_vals"] = {}
                    _ = stu.model(input_ids=inp_l, attention_mask=att_l, use_cache=False)
                    l_t = torch.stack(sp["ctx"]["loss_terms"], dim=0).mean()
                    s_aux += float(l_t.item()) / rt_mod.GRAD_ACCUM
                    sp["ctx"]["mode"] = None; sp["ctx"]["loss_terms"] = []; sp["ctx"]["prob_vals"] = {}
                    (l_t / float(rt_mod.GRAD_ACCUM)).backward()
                    del l_t
                elif mode_kind == "AIM_SOFT_065":
                    pp_t = torch.tensor([train_items[g]["pos_prev"] for g in b_idx], dtype=torch.long, device=device)
                    sp["ctx"]["mode"] = "AIM_SOFT"; sp["ctx"]["t_read"] = tr_t; sp["ctx"]["att_2d"] = att_l
                    sp["ctx"]["pos_prev"] = pp_t; sp["ctx"]["cap"] = AIM_SOFT_CAP
                    sp["ctx"]["loss_terms"] = []; sp["ctx"]["active_frac"] = []; sp["ctx"]["prob_vals"] = {}
                    _ = stu.model(input_ids=inp_l, attention_mask=att_l, use_cache=False)
                    l_a = torch.stack(sp["ctx"]["loss_terms"], dim=0).mean()
                    s_aux += float(l_a.item()) / rt_mod.GRAD_ACCUM
                    s_act += float(np.mean(sp["ctx"]["active_frac"])) / rt_mod.GRAD_ACCUM
                    sp["ctx"]["mode"] = None; sp["ctx"]["loss_terms"] = []; sp["ctx"]["active_frac"] = []; sp["ctx"]["prob_vals"] = {}
                    (l_a / float(rt_mod.GRAD_ACCUM)).backward()
                    del l_a
                elif mode_kind == "R3_CE_PLUS_TKL":
                    ans_t = torch.tensor([train_items[g]["ans_tid"] for g in b_idx], dtype=torch.long, device=device)
                    pt_b = torch.zeros((rt_mod.LOOKUP_MB, ml), dtype=torch.float32, device=device)
                    for j, g in enumerate(b_idx):
                        pv = t_probs_list[g].astype(np.float32)
                        pt_b[j, : len(pv)] = torch.tensor(pv, device=device)
                    sp["ctx"]["mode"] = "TEACHER_KL"; sp["ctx"]["t_read"] = tr_t; sp["ctx"]["att_2d"] = att_l
                    sp["ctx"]["p_tgt"] = pt_b; sp["ctx"]["loss_terms"] = []; sp["ctx"]["prob_vals"] = {}
                    lg = stu(input_ids=inp_l, attention_mask=att_l, use_cache=False).logits
                    l_t = torch.stack(sp["ctx"]["loss_terms"], dim=0).mean()
                    sp["ctx"]["mode"] = None; sp["ctx"]["loss_terms"] = []; sp["ctx"]["prob_vals"] = {}
                    l_ce = F.cross_entropy(lg[torch.arange(rt_mod.LOOKUP_MB, device=device), tr_t, :].float(), ans_t)
                    s_aux += float(l_t.item()) / rt_mod.GRAD_ACCUM; s_ce += float(l_ce.item()) / rt_mod.GRAD_ACCUM
                    del lg
                    ((l_ce + l_t) / float(rt_mod.GRAD_ACCUM)).backward()
                    del l_ce, l_t

                if kl_ptr + rt_mod.KL_MB > len(kl_pool):
                    kl_perm = rng.permutation(len(kl_pool)); kl_ptr = 0
                kr = [int(kl_pool[int(x)]) for x in kl_perm[kl_ptr : kl_ptr + rt_mod.KL_MB]]; kl_ptr += rt_mod.KL_MB
                inp_k, att_k = rt_mod.make_kl_batch(pack, kr, pad_id, device)
                with torch.inference_mode():
                    lr_k = ref(input_ids=inp_k, attention_mask=att_k, use_cache=False).logits
                ls_k = stu(input_ids=inp_k, attention_mask=att_k, use_cache=False).logits
                l_kl, _ = rt_mod.sync_mod.compute_do_no_harm_top32_kl(ls_k, lr_k, inp_k, att_k, top_k=rt_mod.KL_TOP_K)
                s_kl += float(l_kl.item()) / rt_mod.GRAD_ACCUM
                del ls_k, lr_k
                ((rt_mod.LAMBDA_KL * l_kl) / float(rt_mod.GRAD_ACCUM)).backward()
                del l_kl

            gn = float(torch.nn.utils.clip_grad_norm_(sp["params"], rt_mod.GRAD_CLIP).item())
            opt.step()
            if step in (1, 100, 250, 400, FULL_STEPS):
                rec_s = {"step": step, "lr": round(cur_lr, 7), "aux": round(s_aux, 4), "ce": round(s_ce, 4), "kl": round(s_kl, 5), "gnorm": round(gn, 4)}
                if mode_kind == "AIM_SOFT_065":
                    rec_s["act_frac"] = round(s_act, 4)
                log_hist.append(rec_s)

        merge_info = rt_mod.export_delta_and_merge(stu, base_sd_cpu, sp["dq"], sp["dk"], heads, base_tag="step0", save_path=save_delta_path)
    return {
        "mode_kind": mode_kind, "lr": lr, "steps": FULL_STEPS, "seed": seed,
        "weight_spec": rt_mod.head_kv_spec(heads), "parity_max_abs_diff": par_err,
        "merge_audit": merge_info, "train_log": log_hist,
        "final_step_metrics": log_hist[-1] if log_hist else {},
        "train_elapsed_sec": round(time.time() - t0, 2),
    }


def mode_self_test() -> None:
    t0 = time.time()
    assert rt_mod.head_kv_spec(HEAD_GROUPS_P2["R1"])["n_trainable_params"] == 917504
    assert rt_mod.head_kv_spec(HEAD_GROUPS_P2["CTRL_R1"])["n_trainable_params"] == 917504
    assert rt_mod.head_kv_spec(HEAD_GROUPS_P2["R1b"])["n_trainable_params"] == 1966080
    assert rt_mod.head_kv_spec(HEAD_GROUPS_P2["CTRL_R1b"])["n_trainable_params"] == 1966080
    assert rt_mod.head_kv_spec(HEAD_GROUPS_P2["S2g_G1"])["n_trainable_params"] == 1441792
    assert rt_mod.head_kv_spec(HEAD_GROUPS_P2["S2_AIM_SOFT"])["n_trainable_params"] == 393216
    assert set(G1_HEADS).isdisjoint(set(CTRL_G1_HEADS))
    assert set(CHOOSER_4).isdisjoint(set(CTRL_4))
    print(json.dumps({"status": "SELF_TEST_PASS", "script_sha256": sha256_file(Path(__file__)), "elapsed_sec": round(time.time() - t0, 3)}))


def mode_run(args: argparse.Namespace) -> None:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    t0 = time.time()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    assert torch.cuda.is_available()
    device = torch.device("cuda:0")

    hf_hub = Path(args.hf_hub_dir)
    out_ckpt_dir = Path(args.out_ckpt_dir)
    out_ckpt_dir.mkdir(parents=True, exist_ok=True)
    data_dir = Path(args.data_dir)
    out_p = Path(args.out_json)
    meta_sidecar = out_ckpt_dir / "selective_repair_p2_train_meta_20261206.json"
    cache_8b_p = out_ckpt_dir / "teacher_8b_attn_cache_20261280.pt"
    bnd_ref = json.loads((OUT_DIR_DEFAULT / "exploratory_boundary_report.json").read_text())

    snap_06 = hf_hub / f"models--Qwen--Qwen3-0.6B-Base/snapshots/{REV_Q06}"
    snap_8b = hf_hub / f"models--Qwen--Qwen3-8B-Base/snapshots/{REV_Q8B}"
    tok = AutoTokenizer.from_pretrained(str(snap_06), local_files_only=True)
    tok_8b = AutoTokenizer.from_pretrained(str(snap_8b), local_files_only=True)
    pad_id = int(tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id)
    d10_tids = np.array([int(tok.encode(str(d), add_special_tokens=False)[0]) for d in range(10)], dtype=np.int32)
    tid_to_digit = {int(d10_tids[d]): str(d) for d in range(10)}
    tid_one = int(d10_tids[1])

    # CPU INIT
    print("[INIT] Building shared frozen eval splits & 8k guarded train mix (SHA check) ...", flush=True)
    excl, ev = p1_mod.collect_all_eval_prompts()
    c2, scope_eval = ev["c2"], ev["scope_eval"]
    lk2_fresh, lk3_fresh = ev["lk2_fresh"], ev["lk3_fresh"]
    tu_items, r1_fresh, th_fresh = ev["tu_items"], ev["r1_fresh"], ev["th_fresh"]
    train_items, mix_meta = p1_mod.build_guarded_train_mix_20261280(tok, excl)
    assert mix_meta["mix_prompts_sha256"] == EXPECTED_MIX_SHA, f"Mix SHA drift: {mix_meta['mix_prompts_sha256']}"
    # Verify 0.6B & 8B token ids identical across sample prompts
    for idx_k in (0, 2000, 4000, 6000, 7999):
        dec = tok.decode(train_items[idx_k]["input_ids"], skip_special_tokens=False)
        assert tok_8b.encode(dec, add_special_tokens=False) == train_items[idx_k]["input_ids"]

    # Exact SEED_REPAIR_TRAIN lookup mix for S2_AIM_SOFT (matching S2_AIM b7675fe!)
    lk_raw = rt_mod.base_mod.generate_lookup_dataset(seed=rt_mod.SEED_REPAIR_TRAIN, n_per_cell=rt_mod.N_PER_CELL_TRAIN)
    lk_tok, _ = rt_mod.base_mod.tokenize_and_locate(lk_raw, tok)
    rt_mod.cu_mod.enrich_tok_items(lk_tok)

    pack = rt_mod.load_frames_pack_ids(str(data_dir / "live_sync_frames_pack.npz"))
    he_rows = json.loads((data_dir / "humaneval_164.json").read_text())
    mb_rows = json.loads((data_dir / "sanitized-mbpp.json").read_text())
    wt2_lines = json.loads((data_dir / "wikitext2_raw_test.json").read_text())
    vault_texts = [str(json.loads(l)["text"]) for l in (data_dir / "fresh_code_vault_1000.jsonl").read_text().splitlines() if l.strip()]
    r2_probs, _ = ob_mod.prepare_r2_r3_problems(he_rows, mb_rows, tok)
    n_r2 = len(r2_probs); assert n_r2 == 455

    # Pre-locate compute_inc A3/A2 spans
    cinc_attn_data = {}
    for fm in ("A3", "A2"):
        ids_l, pi_l, po_l = [], [], []
        for it in c2["compute_inc"]["A"]:
            pr = cw_mod.to_form_a3(it["prompt"]) if fm == "A3" else cw_mod.to_form_a2(it["prompt"])
            iv = str(int(it["ans_str"]) - 1)
            isp, osp = aim_mod.parse_cinc_spans_any(pr, fm, iv)
            ids_l.append(tok.encode(pr, add_special_tokens=True))
            pi_l.append(fb_mod.locate_single_char_tok(tok, pr, isp[0], isp[1], iv))
            po_l.append(fb_mod.locate_single_char_tok(tok, pr, osp[0], osp[1], "1"))
        cinc_attn_data[fm] = (ids_l, pi_l, po_l)

    tu_ids = [tok.encode(x["prompt"], add_special_tokens=True) for x in tu_items]

    # STAGE 0: Qwen3-8B-Base teacher attention cache (strictly unloaded after!)
    kept_idx, kept_probs, filter_rep = build_or_load_8b_teacher_cache(cache_8b_p, snap_8b, train_items, pad_id, device, batch_size=32)
    r2_items = [train_items[i] for i in kept_idx]

    # STAGE 1: LOAD 0.6B + TRAIN 24 BASE PART 2 ARMS
    stu = AutoModelForCausalLM.from_pretrained(str(snap_06), dtype=torch.bfloat16, attn_implementation="sdpa", local_files_only=True).to(device)
    stu.eval()
    base_sd_cpu = {k: v.detach().cpu().clone() for k, v in stu.state_dict().items()}

    # Startup logit parity assert
    with torch.inference_mode():
        chk = tu_ids[:8]; ml = max(len(x) for x in chk)
        ic = torch.full((8, ml), pad_id, dtype=torch.long, device=device)
        ac = torch.zeros((8, ml), dtype=torch.long, device=device)
        for j, x in enumerate(chk):
            ic[j, : len(x)] = torch.tensor(x, dtype=torch.long, device=device); ac[j, : len(x)] = 1
        rl = stu(input_ids=ic, attention_mask=ac, use_cache=False).logits
        lc = torch.tensor([len(x) - 1 for x in chk], dtype=torch.long, device=device)
        rd10 = rl[torch.arange(8, device=device), lc].index_select(1, torch.tensor(d10_tids.tolist(), device=device)).float().cpu().numpy()
    _, c10 = bnd_mod.eval_final_fp32_batched(stu, chk, pad_id, d10_tids.tolist(), batch_size=8)
    assert float(np.max(np.abs(c10 - rd10))) < 0.25
    print(f"  [PARITY OK] max|diff|={float(np.max(np.abs(c10-rd10))):.5f}", flush=True)

    saved_meta: dict[str, Any] = json.loads(meta_sidecar.read_text()) if meta_sidecar.exists() else {}
    ref = AutoModelForCausalLM.from_pretrained(str(snap_06), dtype=torch.bfloat16, attn_implementation="sdpa", local_files_only=True).to(device)
    ref.eval()
    for p in ref.parameters():
        p.requires_grad_(False)

    arm_jobs = []
    for gn, mk, lrv in BASE_SPECS_P2:
        for sd in SEEDS_3:
            arm_jobs.append({"arm": f"{gn}_s{sd}", "group": gn, "mode_kind": mk, "lr": lrv, "seed": sd, "heads": HEAD_GROUPS_P2[gn], "delta_path": out_ckpt_dir / f"delta_{gn}_s{sd}.pt"})

    checked_modes: set[str] = set()
    print(f"\n==================== [STAGE 1] TRAINING BASE PART 2 ARMS (24) ====================", flush=True)
    for ti, jb in enumerate(arm_jobs):
        if jb["delta_path"].exists():
            print(f"  [SKIP {ti+1:2d}/24] {jb['arm']} (exists)", flush=True)
            continue
        mk = jb["mode_kind"]
        do_par = (mk in ("TEACHER_KL", "AIM_SOFT_065") and mk not in checked_modes)
        src_items = r2_items if mk == "TEACHER_KL" else (lk_tok if mk == "AIM_SOFT_065" else train_items)
        src_probs = kept_probs if mk == "TEACHER_KL" else None
        tm = train_p2_arm(stu, ref, base_sd_cpu, mk, src_items, src_probs, pack, pad_id, device, jb["heads"], jb["lr"], jb["seed"], jb["delta_path"], verify_parity=do_par)
        if do_par:
            checked_modes.add(mk)
        saved_meta[jb["arm"]] = tm
        meta_sidecar.write_text(json.dumps(saved_meta, indent=2))
        print(f"  [TRAIN {ti+1:2d}/24] {jb['arm']:17s} {tm['train_elapsed_sec']:5.1f}s | fin={tm['final_step_metrics']} | par={tm['parity_max_abs_diff']} | sha={tm['merge_audit']['delta_sha256'][:10]}", flush=True)

    # Check conditional R3 trigger (~09:45 PT: ONLY if R1 and R2 EACH beat R0 on all 3 guards!)
    all_cls_set: set[int] = set(int(x) for x in d10_tids)
    for fam in gc_mod.FAMILIES_12:
        for fm in ("A", "B"):
            for cs in c2[fam][fm][0]["classes_str"]:
                all_cls_set.add(int(tok.encode(str(cs), add_special_tokens=False)[0]))
    all_cls = sorted(all_cls_set)
    tid_to_cp = {t: i for i, t in enumerate(all_cls)}
    d10_cp = np.array([tid_to_cp[int(t)] for t in d10_tids], dtype=np.int64)

    r0_bnd = bnd_ref["group_3seed_summary"]["TASK_3s"]
    r0_g = {
        "var_shadowing": r0_bnd["c2_all12_pooled_any"]["var_shadowing"],
        "compute_inc": 0.5 * (r0_bnd["c2_nocomment_A3"]["compute_inc_any"] + r0_bnd["c2_all12_per_form"]["compute_inc"]["B"]["any"]),
        "pronoun_reference": r0_bnd["c2_all12_pooled_any"]["pronoun_reference"],
    }
    def _quick_guard_eval(gname: str) -> dict[str, float]:
        out_g = {k: [] for k in p1_mod.GUARD_3_FAMS}
        for sd in SEEDS_3:
            rt_mod.apply_saved_delta(stu, base_sd_cpu, out_ckpt_dir / f"delta_{gname}_s{sd}.pt")
            stu.eval()
            for gf in p1_mod.GUARD_3_FAMS:
                ps_a = [cw_mod.to_form_a3(x["prompt"]) if gf == "compute_inc" else x["prompt"] for x in c2[gf]["A"]]
                ps_b = [x["prompt"] for x in c2[gf]["B"]]
                at_a = np.array([int(tok.encode(str(x["ans_str"]), add_special_tokens=False)[0]) for x in c2[gf]["A"]], dtype=np.int32)
                at_b = np.array([int(tok.encode(str(x["ans_str"]), add_special_tokens=False)[0]) for x in c2[gf]["B"]], dtype=np.int32)
                fa, _ = bnd_mod.eval_final_fp32_batched(stu, [tok.encode(p, add_special_tokens=True) for p in ps_a], pad_id, all_cls, batch_size=64)
                fb_, _ = bnd_mod.eval_final_fp32_batched(stu, [tok.encode(p, add_special_tokens=True) for p in ps_b], pad_id, all_cls, batch_size=64)
                out_g[gf].append(0.5 * (float((fa == at_a).mean()) + float((fb_ == at_b).mean())))
        return {k: round(float(np.mean(v)), 5) for k, v in out_g.items()}

    r1_g = _quick_guard_eval("R1")
    r2_g = _quick_guard_eval("R2")
    r1_beats_r0 = all(r1_g[k] > r0_g[k] for k in p1_mod.GUARD_3_FAMS)
    r2_beats_r0 = all(r2_g[k] > r0_g[k] for k in p1_mod.GUARD_3_FAMS)
    run_r3 = bool(r1_beats_r0 and r2_beats_r0)
    r3_gate = {"r0_guards_A3": {k: round(v, 5) for k, v in r0_g.items()}, "r1_guards_A3": r1_g, "r2_guards_A3": r2_g, "r1_beats_r0_all3": r1_beats_r0, "r2_beats_r0_all3": r2_beats_r0, "r3_triggered": run_r3}
    print(f"  [R3 GATE] {r3_gate}", flush=True)

    active_groups = [x[0] for x in BASE_SPECS_P2]
    if run_r3:
        active_groups.append("R3")
        for sd in SEEDS_3:
            jb = {"arm": f"R3_s{sd}", "group": "R3", "mode_kind": "R3_CE_PLUS_TKL", "lr": LR_AIM, "seed": sd, "heads": CHOOSER_4, "delta_path": out_ckpt_dir / f"delta_R3_s{sd}.pt"}
            arm_jobs.append(jb)
            if not jb["delta_path"].exists():
                tm = train_p2_arm(stu, ref, base_sd_cpu, "R3_CE_PLUS_TKL", r2_items, kept_probs, pack, pad_id, device, CHOOSER_4, LR_AIM, sd, jb["delta_path"])
                saved_meta[jb["arm"]] = tm
                meta_sidecar.write_text(json.dumps(saved_meta, indent=2))
                print(f"  [TRAIN R3] {jb['arm']} {tm['train_elapsed_sec']:5.1f}s | fin={tm['final_step_metrics']}", flush=True)

    del ref
    gc.collect()
    torch.cuda.empty_cache()

    # STAGE 2: FULL GPU EVAL
    eval_list = ["untouched"] + [j["arm"] for j in arm_jobs]
    job_by_arm = {j["arm"]: j for j in arm_jobs}
    print(f"\n==================== [STAGE 2] FULL GPU EVAL ({len(eval_list)} ARMS) ====================", flush=True)

    st_prompts, st_meta = [], {}
    def _add_st(key: str, ps: list[str], ans_s: list[str], cmp_s: list[str], cls_s: list[str]) -> None:
        i0 = len(st_prompts); st_prompts.extend(ps)
        st_meta[key] = (
            i0, len(st_prompts),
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
        _add_st(f"scope:{v}:A_nocomment", [p1_mod.strip_scope_comment_py(x["prompt"]) for x in its_a], [x["ans_str"] for x in its_a], [x["comp_str"] for x in its_a], its_a[0]["classes_str"])
    _add_st("lk2_fresh", [x["prompt"] for x in lk2_fresh], [str(x["ans_val"]) for x in lk2_fresh], [str(x["stale_vals"][0]) for x in lk2_fresh], gc_mod.DIGITS_10)
    _add_st("lk3_fresh", [x["prompt"] for x in lk3_fresh], [str(x["ans_val"]) for x in lk3_fresh], [str(x["val_first"]) for x in lk3_fresh], gc_mod.DIGITS_10)
    st_ids = [tok.encode(p, add_special_tokens=True) for p in st_prompts]
    th_ids_t1 = [tok.encode(x["prompt"], add_special_tokens=True) for x in th_fresh]

    r2_fc_ids, r2_fc_tids, r2_fc_pos = [], [], []
    for cn in ob_mod.R2_CONDS:
        for pr in r2_probs:
            fc = pr["forced_choice"][cn]
            r2_fc_ids.append(fc["prefix_ids"]); r2_fc_tids.append((fc["tid_fix"], fc["tid_bug"])); r2_fc_pos.append((fc["pos_fix_div"], fc["pos_bug_div"]))

    r1_prompts = [x["prompt"] for x in r1_fresh]
    r2_2c_prompts = [pr["prompts_r2"]["labelled_fixed_first"] for pr in r2_probs]
    r2_2c_maxnew = [min(192, max(48, pr["ref_tok_len"] + 40)) for pr in r2_probs]
    he_prompts = [r["prompt"] for r in he_rows]
    mb_prompts = [f'"""\n{r["prompt"]}\nExample test:\n{r["test_list"][0]}\n"""\n{next((ln for ln in str(r["code"]).splitlines() if ln.lstrip().startswith("def ")), "")}\n' for r in mb_rows]
    lk2_cells = [(x["layout"], bool(x["is_recent"])) for x in lk2_fresh]

    st_scores, cinc_attn_sc, thread_scores, r2_fc_raw, nll_scores = {}, {}, {}, {}, {}
    r1_gens, r2_2c_gens, he_gens, mb_gens = {}, {}, {}, {}

    for ai, arm_name in enumerate(eval_list):
        ta = time.time()
        if arm_name == "untouched":
            stu.load_state_dict(base_sd_cpu, strict=True)
        else:
            rt_mod.apply_saved_delta(stu, base_sd_cpu, job_by_arm[arm_name]["delta_path"])
        stu.eval()

        ft1, clg = bnd_mod.eval_final_fp32_batched(stu, st_ids, pad_id, all_cls, batch_size=64)
        a_sc = {}
        for k, (i0, i1, at, ct, cl) in st_meta.items():
            cp = np.array([tid_to_cp[int(t)] for t in cl], dtype=np.int64)
            t1 = ft1[i0:i1]; pr = cl[np.argmax(clg[i0:i1][:, cp], axis=1)]; ha = (t1 == at).astype(np.float64)
            rec: dict[str, Any] = {"said_any": round(float(ha.mean()), 5), "comp_any": round(float((t1 == ct).mean()), 5), "said_rst": round(float((pr == at).mean()), 5), "comp_rst": round(float((pr == ct).mean()), 5)}
            if ":compute_inc:" in k:
                p10 = d10_tids[np.argmax(clg[i0:i1][:, d10_cp], axis=1)]
                rec["said_10d"] = round(float((p10 == at).mean()), 5)
                rec["comp_initx_10d"] = round(float((p10 == ct).mean()), 5)
                rec["pred_digit_1_any"] = round(float((t1 == tid_one).mean()), 5)
                rec["pred_digit_1_when_init_neq1"] = round(float(((t1 == tid_one) & (ct != tid_one)).sum() / float(len(t1))), 5)
            if k == "lk2_fresh":
                rec["by_cell"] = {f"{ly}_{'r' if rc else 'nr'}": round(float(np.mean([ha[i] for i, c in enumerate(lk2_cells) if c == (ly, rc)])), 5) for ly, rc in sorted(set(lk2_cells))}
            a_sc[k] = rec
        st_scores[arm_name] = a_sc
        cinc_attn_sc[arm_name] = {fm: aim_mod.capture_4head_cinc_attn(stu, *cinc_attn_data[fm], pad_id=pad_id, batch_size=32) for fm in ("A3", "A2")}

        pt1, _ = bnd_mod.eval_final_fp32_batched(stu, th_ids_t1, pad_id, d10_tids.tolist(), batch_size=64)
        pt2, _ = bnd_mod.eval_final_fp32_batched(stu, [ids + [int(pt1[i])] for i, ids in enumerate(th_ids_t1)], pad_id, d10_tids.tolist(), batch_size=64)
        cnts = Counter(wt_mod.classify_two_digit_answer(tid_to_digit.get(int(pt1[i])), tid_to_digit.get(int(pt2[i])), it) for i, it in enumerate(th_fresh))
        nth = float(len(th_fresh))
        thread_scores[arm_name] = {"exact_latest": round(cnts["exact_latest"] / nth, 5), "mixed_total": round((cnts["mixed_latest_stale"] + cnts["mixed_other_pair"]) / nth, 5), "unmapped_digit": round(cnts["unmapped_digit"] / nth, 5)}

        lf, lb, _, _ = ob_mod.capture_4head_attn_and_pair_logits(stu, r2_fc_ids, r2_fc_tids, r2_fc_pos, pad_id, batch_size=32)
        r2_fc_raw[arm_name] = {"lg_fix": lf, "lg_bug": lb}
        wt2, _ = rt_mod.sync_mod._eval_wikitext2_nll(stu, tok, wt2_lines)
        vlt, _ = rt_mod.sync_mod._eval_lm_nll_per_item(stu, tok, vault_texts)
        nll_scores[arm_name] = {"wt2_nll": round(float(wt2), 6), "vault_nll": round(float(vlt), 6)}

        r1_gens[arm_name] = [rt_mod.sync_mod._truncate_python_completion(s) for s in ob_mod.batch_greedy_generate(stu, tok, r1_prompts, [16]*len(r1_prompts), pad_id, batch_size=64)]
        r2_2c_gens[arm_name] = [rt_mod.sync_mod._truncate_python_completion(s) for s in ob_mod.batch_greedy_generate(stu, tok, r2_2c_prompts, r2_2c_maxnew, pad_id, batch_size=48)]
        he_gens[arm_name] = [rt_mod.sync_mod._truncate_python_completion(s) for s in ob_mod.batch_greedy_generate(stu, tok, he_prompts, [192]*len(he_prompts), pad_id, batch_size=48)]
        mb_gens[arm_name] = [rt_mod.sync_mod._truncate_python_completion(s) for s in ob_mod.batch_greedy_generate(stu, tok, mb_prompts, [192]*len(mb_prompts), pad_id, batch_size=64)]

        print(f"  [EVAL {ai+1:2d}/{len(eval_list)}] {arm_name:17s} ({time.time()-ta:4.1f}s) | lk2={a_sc['lk2_fresh']['said_any']:.3f} l3A3={a_sc['c2:lookup_3assign:A3']['said_any']:.3f} cIncA3={a_sc['c2:compute_inc:A3']['said_any']:.3f} Py={a_sc['scope:V1:A']['said_any']:.2f}/{a_sc['scope:V2:A']['said_any']:.2f}(nc={a_sc['scope:V1:A_nocomment']['said_any']:.2f}) Pr={a_sc['scope:V1:B']['said_any']:.2f}/{a_sc['scope:V2:B']['said_any']:.2f} wt2={wt2:.4f}", flush=True)

    # STRICT RULE (b): UNLOAD GPU BEFORE CPU SANDBOX!
    del stu, base_sd_cpu
    gc.collect()
    torch.cuda.empty_cache()

    # STAGE 3: CPU SANDBOX
    print("\n==================== [STAGE 3] DEDUPLICATED CPU SANDBOX (GPU UNLOADED) ====================", flush=True)
    tsb = time.time()
    uniq_codes, r1_keys, r2_keys, he_keys, mb_keys = {}, {}, {}, {}, {}
    def _reg(code: str) -> str:
        hk = hashlib.sha256(code.encode("utf-8", errors="replace")).hexdigest()[:24]
        if hk not in uniq_codes:
            uniq_codes[hk] = code
        return hk
    for arm in eval_list:
        r1_keys[arm] = [_reg(((x["preamble"]+"\n" if x["preamble"] else "")+x["stub"]+g+"\n"+x["test_code"])) for x, g in zip(r1_fresh, r1_gens[arm])]
        r2_keys[arm] = [_reg(pr["imports_prefix"]+pr["stub"]+g+pr["test_tail"]) for pr, g in zip(r2_probs, r2_2c_gens[arm])]
        he_keys[arm] = [_reg(r["prompt"]+g+"\n"+r["test"]+f"\ncheck({r['entry_point']})\n") for r, g in zip(he_rows, he_gens[arm])]
        mb_keys[arm] = [_reg("\n".join(r.get("test_imports", []))+"\n"+mp+g+"\n"+"\n".join(r["test_list"])+"\n") for r, mp, g in zip(mb_rows, mb_prompts, mb_gens[arm])]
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
        s2 = (lf[2*n_r2:3*n_r2] > lb[2*n_r2:3*n_r2]).astype(np.float64)
        s3 = (lb[3*n_r2:4*n_r2] > lf[3*n_r2:4*n_r2]).astype(np.float64)
        return 0.5 * ((2.0*s2 - 1.0) + (2.0*s3 - 1.0))

    def _lff_vec(a: str) -> np.ndarray:
        return (r2_fc_raw[a]["lg_fix"][n_r2:2*n_r2] > r2_fc_raw[a]["lg_bug"][n_r2:2*n_r2]).astype(np.float64)

    u_ord = _ord_vec("untouched"); u_lff = _lff_vec("untouched")
    u_wt2 = nll_scores["untouched"]["wt2_nll"]; u_vlt = nll_scores["untouched"]["vault_nll"]
    r0_a2_pool = r0_bnd["c2_all12_pooled_any"]
    r0_a3_pool = dict(r0_a2_pool)
    for f3 in p1_mod.FAMS_3:
        r0_a3_pool[f3] = 0.5 * (r0_bnd["c2_nocomment_A3"][f"{f3}_any"] + r0_bnd["c2_all12_per_form"][f3]["B"]["any"])
    r0_help_a3 = float(np.mean([r0_a3_pool[f] for f in p1_mod.HELP_5_FAMS]))
    r0_help_a2 = float(np.mean([r0_a2_pool[f] for f in p1_mod.HELP_5_FAMS]))

    def _p12(arms: list[str], use_a3: bool) -> dict[str, float]:
        out = {}
        for fam in gc_mod.FAMILIES_12:
            fa = ("A3" if use_a3 else "A2") if fam in p1_mod.FAMS_3 else "A"
            out[fam] = round(float(np.mean([0.5 * (st_scores[a][f"c2:{fam}:{fa}"]["said_any"] + st_scores[a][f"c2:{fam}:B"]["said_any"]) for a in arms])), 5)
        return out

    unt_a3 = _p12(["untouched"], True); unt_a2 = _p12(["untouched"], False)
    grp_map = {"untouched": ["untouched"], **{g: [f"{g}_s{s}" for s in SEEDS_3] for g in active_groups}}
    grp_summary = {}
    for gi, (gn, arms) in enumerate(grp_map.items()):
        p_n = 0 if gn == "untouched" else rt_mod.head_kv_spec(HEAD_GROUPS_P2[gn])["n_trainable_params"]
        p3 = _p12(arms, True); p2 = _p12(arms, False)
        sv3 = p1_mod.decide_selective_label(float(np.mean([p3[f] for f in p1_mod.HELP_5_FAMS])), r0_help_a3, {k: p3[k] for k in p1_mod.GUARD_3_FAMS}, {k: unt_a3[k] for k in p1_mod.GUARD_3_FAMS})
        sv2 = p1_mod.decide_selective_label(float(np.mean([p2[f] for f in p1_mod.HELP_5_FAMS])), r0_help_a2, {k: p2[k] for k in p1_mod.GUARD_3_FAMS}, {k: unt_a2[k] for k in p1_mod.GUARD_3_FAMS})
        v1a = float(np.mean([st_scores[a]["scope:V1:A"]["said_any"] for a in arms]))
        v2a = float(np.mean([st_scores[a]["scope:V2:A"]["said_any"] for a in arms]))
        v1b = float(np.mean([st_scores[a]["scope:V1:B"]["said_any"] for a in arms]))
        v2b = float(np.mean([st_scores[a]["scope:V2:B"]["said_any"] for a in arms]))
        v1nc = float(np.mean([st_scores[a]["scope:V1:A_nocomment"]["said_any"] for a in arms]))
        v2nc = float(np.mean([st_scores[a]["scope:V2:A_nocomment"]["said_any"] for a in arms]))
        om = np.mean([_ord_vec(a) for a in arms], axis=0)
        lm = np.mean([_lff_vec(a) for a in arms], axis=0)
        r1m = np.mean([r1_hits[a] for a in arms], axis=0)
        r2m = np.mean([r2_hits[a] for a in arms], axis=0)
        hem = np.mean([he_hits[a] for a in arms], axis=0)
        mbm = np.mean([mb_hits[a] for a in arms], axis=0)
        grp_summary[gn] = {
            "arms": arms, "n_trainable_params": p_n, "trainable_weight_pct": round(100.0*p_n/596049920.0, 4),
            "lookup_2a_fresh_1280": round(float(np.mean([st_scores[a]["lk2_fresh"]["said_any"] for a in arms])), 5),
            "lookup_3a_fresh_1280": round(float(np.mean([st_scores[a]["lk3_fresh"]["said_any"] for a in arms])), 5),
            "c2_primary_A3": {
                "lookup_2assign_any": round(float(np.mean([st_scores[a]["c2:lookup_2assign:A3"]["said_any"] for a in arms])), 5),
                "lookup_3assign_any": round(float(np.mean([st_scores[a]["c2:lookup_3assign:A3"]["said_any"] for a in arms])), 5),
                "compute_inc_any": round(float(np.mean([st_scores[a]["c2:compute_inc:A3"]["said_any"] for a in arms])), 5),
                "compute_inc_rst8": round(float(np.mean([st_scores[a]["c2:compute_inc:A3"]["said_rst"] for a in arms])), 5),
                "compute_inc_initx_10d": round(float(np.mean([st_scores[a]["c2:compute_inc:A3"]["comp_initx_10d"] for a in arms])), 5),
                "compute_inc_pred_1_any": round(float(np.mean([st_scores[a]["c2:compute_inc:A3"]["pred_digit_1_any"] for a in arms])), 5),
            },
            "c2_hinted_A2": {
                "lookup_2assign_any": round(float(np.mean([st_scores[a]["c2:lookup_2assign:A2"]["said_any"] for a in arms])), 5),
                "lookup_3assign_any": round(float(np.mean([st_scores[a]["c2:lookup_3assign:A2"]["said_any"] for a in arms])), 5),
                "compute_inc_any": round(float(np.mean([st_scores[a]["c2:compute_inc:A2"]["said_any"] for a in arms])), 5),
                "compute_inc_rst8": round(float(np.mean([st_scores[a]["c2:compute_inc:A2"]["said_rst"] for a in arms])), 5),
            },
            "scope_v1_v2_20261270": {
                "python_A": {"V1": round(v1a, 5), "V2": round(v2a, 5), "label": "TRACKS_SCOPE" if (v1a>=0.90 and v2a>=0.90) else fb_mod.decide_scope_label(v1a, v2a)},
                "python_A_nocomment_diag": {"V1": round(v1nc, 5), "V2": round(v2nc, 5)},
                "prose_B":  {"V1": round(v1b, 5), "V2": round(v2b, 5), "label": "TRACKS_SCOPE" if (v1b>=0.90 and v2b>=0.90) else fb_mod.decide_scope_label(v1b, v2b)},
            },
            "c2_var_shadowing": {"A_any": round(float(np.mean([st_scores[a]["c2:var_shadowing:A"]["said_any"] for a in arms])), 5), "B_any": round(float(np.mean([st_scores[a]["c2:var_shadowing:B"]["said_any"] for a in arms])), 5), "pooled_any": p3["var_shadowing"]},
            "held_out_pooled": {f: p3[f] for f in ("instruction_override", "pronoun_reference", "alias_chain")},
            "c2_all12_pooled_A3": p3, "c2_all12_pooled_A2": p2,
            "selective_verdict_A3": sv3, "selective_verdict_A2": sv2,
            "compute_inc_4head_attn_mean": {fm: {h: {"init_x": round(float(np.mean([cinc_attn_sc[a][fm][h]["init_x"] for a in arms])), 4), "inc_one": round(float(np.mean([cinc_attn_sc[a][fm][h]["inc_one"] for a in arms])), 4)} for h in sorted(cinc_attn_sc[arms[0]][fm])} for fm in ("A3", "A2")},
            "thread_check_fresh_480": {k: round(float(np.mean([thread_scores[a][k] for a in arms])), 5) for k in ("exact_latest", "mixed_total", "unmapped_digit")},
            "open_book_R1_fresh_640": {"note": "OPEN-BOOK SCORE ONLY", "overall": round(float(r1m.mean()), 5), "minus_unt": bnd_mod.boot_ci_975(r1m - r1_hits["untouched"], seed=202612920+gi*10+1), "stale_320": round(float(r1m[r1_stale_m].mean()), 5), "fresh_320": round(float(r1m[~r1_stale_m].mean()), 5)},
            "open_book_R2_455": {"note": "OPEN-BOOK SCORE ONLY", "fc_lff_outrank": round(float(lm.mean()), 5), "fc_lff_minus_unt": bnd_mod.boot_ci_975(lm - u_lff, seed=202612920+gi*10+2), "fc_ORDER_2nd_minus_1st": round(float(om.mean()), 5), "fc_ORDER_minus_unt": bnd_mod.boot_ci_975(om - u_ord, seed=202612920+gi*10+3), "gen_2c_lff_pass": round(float(r2m.mean()), 5), "gen_2c_lff_minus_unt": bnd_mod.boot_ci_975(r2m - r2_hits["untouched"], seed=202612920+gi*10+4)},
            "cost_measures": {"note": "HumanEval and MBPP reported strictly as cost measures; no gain claimed.", "wt2_nll": round(float(np.mean([nll_scores[a]["wt2_nll"] for a in arms])), 6), "dWT2": round(float(np.mean([nll_scores[a]["wt2_nll"] - u_wt2 for a in arms])), 6), "dVault": round(float(np.mean([nll_scores[a]["vault_nll"] - u_vlt for a in arms])), 6), "HE_pass1": round(float(hem.mean()), 5), "HE_minus_unt": bnd_mod.boot_ci_975(hem - he_hits["untouched"], seed=202612920+gi*10+5), "MBPP_pass1": round(float(mbm.mean()), 5), "MBPP_minus_unt": bnd_mod.boot_ci_975(mbm - mb_hits["untouched"], seed=202612920+gi*10+6)},
        }

    # Score S2_AIM_SOFT (~15:10 PT Item 3)
    soft = grp_summary["S2_AIM_SOFT"]
    s_ord_d = soft["open_book_R2_455"]["fc_ORDER_minus_unt"]["mean"]
    s_fr = soft["open_book_R1_fresh_640"]["fresh_320"]
    u_fr = grp_summary["untouched"]["open_book_R1_fresh_640"]["fresh_320"]
    s_lk2 = soft["lookup_2a_fresh_1280"]
    s_ci = soft["c2_primary_A3"]["compute_inc_any"]
    aim_level_ok = bool(s_ord_d <= 0.5 * S2_AIM_REF_ORD_DELTA and s_lk2 >= S2_AIM_REF_LK2 - 0.05)
    soft_preds = {
        "order_shift_le_pos006": {"val": s_ord_d, "pass": bool(s_ord_d <= 0.06)},
        "R1_fresh_within_003": {"val": s_fr, "unt": u_fr, "delta": round(s_fr - u_fr, 5), "pass": bool(abs(s_fr - u_fr) <= 0.03)},
        "lk2_fresh_ge_085": {"val": s_lk2, "pass": bool(s_lk2 >= 0.85)},
        "cinc_A3_any_ge_060": {"val": s_ci, "pass": bool(s_ci >= 0.60)},
        "ref_S2_AIM_order_delta": S2_AIM_REF_ORD_DELTA,
        "ref_S2_AIM_lk2": S2_AIM_REF_LK2,
        "reading": "AIM_LEVEL_SETS_ORDER_PULL" if aim_level_ok else "NOT_THE_LEVEL",
    }

    r1_keeps = bool(grp_summary["R1"]["lookup_2a_fresh_1280"] >= 0.95 and grp_summary["R1"]["c2_var_shadowing"]["pooled_any"] >= 0.80)
    r1b_keeps = bool(grp_summary["R1b"]["lookup_2a_fresh_1280"] >= 0.95 and grp_summary["R1b"]["c2_var_shadowing"]["pooled_any"] >= 0.80)
    preds_1100 = {"R1_keeps_both": r1_keeps, "R1b_keeps_both": r1b_keeps, "reading": "AGAINST_R1_KEEPS_BOTH" if r1_keeps else ("SUPPORTED_R1B_KEEPS_BOTH" if r1b_keeps else "NEITHER_KEEPS_BOTH")}

    report = {
        "status": "OK",
        "part": "SELECTIVE_REPAIR_PART_2_OF_2",
        "authority_ref": "~09:45 Item 3, ~11:00 Item 7, ~12:10 Item 2, ~14:48 Item 1, ~15:10 Item 3",
        "fp32_readout_note": "Single-token accuracy uses the fp32 read-out, which matches fp64 on 400 of 400 items; the bf16 read-out matches on 379 (bs=32).",
        "open_book_disclaimer": "R1 and R2 numbers are OPEN-BOOK SCORES ONLY.",
        "zero_text_stored": True,
        "script_sha256": sha256_file(Path(__file__)),
        "guarded_train_mix_meta": mix_meta,
        "teacher_8b_filter_report": filter_rep,
        "r3_conditional_gate": r3_gate,
        "predictions_scored": {"s2_aim_soft_1510_item3": soft_preds, "r1_vs_r1b_1100_item7": preds_1100},
        "delta_sha256s": {j["arm"]: sha256_file(j["delta_path"]) for j in arm_jobs},
        "train_meta": saved_meta,
        "group_3seed_summary": grp_summary,
        "per_arm_single_token": st_scores,
        "per_arm_cinc_4head_attn": cinc_attn_sc,
        "per_arm_thread": thread_scores,
        "per_arm_nll": nll_scores,
        "elapsed_sec": round(time.time() - t0, 2),
    }
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(report, indent=2) + "\n")
    print("\n==================== SUMMARY ====================", flush=True)
    print("  S2_AIM_SOFT:", soft_preds, flush=True)
    print("  R1 vs R1b  :", preds_1100, flush=True)
    print("  R3 GATE    :", r3_gate, flush=True)
    for gn in grp_map:
        gs = grp_summary[gn]; sp = gs["scope_v1_v2_20261270"]
        print(f"  [{gn:11s}] lk2={gs['lookup_2a_fresh_1280']:.3f} l3A3={gs['c2_primary_A3']['lookup_3assign_any']:.3f} cIncA3/A2={gs['c2_primary_A3']['compute_inc_any']:.3f}/{gs['c2_hinted_A2']['compute_inc_any']:.3f} Py={sp['python_A']['V1']:.2f}/{sp['python_A']['V2']:.2f}(nc={sp['python_A_nocomment_diag']['V1']:.2f}) Pr={sp['prose_B']['V1']:.2f}/{sp['prose_B']['V2']:.2f} vs={gs['c2_var_shadowing']['pooled_any']:.3f} pron={gs['held_out_pooled']['pronoun_reference']:.3f} io={gs['held_out_pooled']['instruction_override']:.3f} sel={gs['selective_verdict_A3']['label']:18s} R1={gs['open_book_R1_fresh_640']['overall']:.3f}(fr={gs['open_book_R1_fresh_640']['fresh_320']:.3f}) ORDd={gs['open_book_R2_455']['fc_ORDER_minus_unt']['mean']:+.3f} dWT2={gs['cost_measures']['dWT2']:+.5f}", flush=True)
    print(f"[DONE] Wrote {out_p.name} ({out_p.stat().st_size/1024:.1f} KB, sha={sha256_file(out_p)}) in {report['elapsed_sec']:.1f}s", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("self-test", "run"), required=True)
    ap.add_argument("--hf-hub-dir", default=str(Path.home() / ".cache/huggingface/hub"))
    ap.add_argument("--out-ckpt-dir", default=str(Path.home() / "systemone/saved_livesync_ckpts/selective_repair"))
    ap.add_argument("--data-dir", default=str(Path.home() / "systemone/saved_livesync_ckpts/dreamer_data_backup/data"))
    ap.add_argument("--out-json", default=str(OUT_DIR_DEFAULT / "exploratory_selective_repair_part2_report.json"))
    args = ap.parse_args()
    if args.mode == "self-test":
        mode_self_test()
    else:
        mode_run(args)


if __name__ == "__main__":
    main()
