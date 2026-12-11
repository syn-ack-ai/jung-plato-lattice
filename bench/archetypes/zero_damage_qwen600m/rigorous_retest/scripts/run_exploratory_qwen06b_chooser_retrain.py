#!/usr/bin/env python3
"""
3(b) CHOOSER RETRAIN (4 heads), 3(a) All-Position Switch-Off Side Arm, & CODING CHECK (Pre-Registered).
Authority:
  - Author's Reply (2026-12-06 ~01:50 PT): FIX QWEN 0.6B FIRST (Items 4 & 5)
  - Author's Reply (2026-12-06 ~01:55 PT): Item 2 (use Step B trainer's own bf16 WT2/vault eval path)
  - Author's Reply (2026-12-06 ~02:15 PT): Repair decision = 3(b) on four heads [L19H5, L20H14, L21H8, L19H4]
    (+ L19H3 sensitivity; + best arm once on b_prime s101 descriptive; + a2_ko_suppressors_all400 side arm).

Zero edits to all prior pre-registered scripts (locks `c68e467c...` and `7f858559...`).
Zero downloads (--local-files-only). Zero Mac files. Zero paper/ edits. Zero text stored.
All WT2/vault/HumanEval/MBPP evaluations reuse `run_exploratory_live_shape_sync_qwen06b_cuda.py` (`c68e467c...`)
verbatim (bf16, TF32 OFF, bs=1 zero-pad NLL, greedy isolated sandbox).

Datasets (22 disjoint datasets verified: 20261205..20261226, 0 internal dup, 0 pairwise prompt overlap):
  - `SEED_REPAIR_TRAIN     = 20261223`: n_per_cell=1000 -> N=8,000 (all 4 layouts x both conditions)
  - `SEED_REPAIR_TUNE      = 20261224`: n_per_cell=50   -> N=400   (LR screen ONLY)
  - `SEED_REPAIR_CONFIRM   = 20261225`: n_per_cell=160  -> N=1,280 (scored ONCE for CHOOSER RETRAIN)
  - `SEED_SWITCHOFF_ALLPOS = 20261226`: n_per_cell=160  -> N=1,280 (fresh unseen set for 3(a) a2 all-pos check)

Trainable weight sets (exact row deltas in fp32 master params, merged into bf16; ALL other params & rows
asserted bit-identical to base `torch.equal == True`; q_norm/k_norm/v_proj/o_proj/mlp frozen):
  - PRIMARY 4 heads:  [(19,4), (19,5), (20,14), (21,8)] -> KV groups {(19,2), (20,7), (21,4)}
                      = (4 Q + 3 KV) x 128 x 1024 = 917,504 params (0.1539% of 596M)
  - CONTROL 4 heads:  [(19,0), (19,1), (20,4), (21,14)] -> KV groups {(19,0), (20,2), (21,7)}
                      = (4 Q + 3 KV) x 128 x 1024 = 917,504 params (exact topology & count match; all NON_40, |DLA|<=0.0014)
  - SENS +L19H3 (5h): [(19,3), (19,4), (19,5), (20,14), (21,8)] -> KV groups {(19,1), (19,2), (20,7), (21,4)}
                      = (5 Q + 4 KV) x 128 x 1024 = 1,179,648 params (0.1979% of 596M)
  - 3(a) SIDE ARM:    a2_ko_suppressors_all400 = [(17,1),(17,2),(18,1),(18,2),(19,4),(21,10),(22,7),(22,8)] (8 heads)
                      + 3 deterministic layer-matched random 8-head controls (RNG 202612260..2).

Locked Readings:
  - CHOOSER RETRAIN (`python_assign_not_recent`, arm - untouched, 97.5% CI, n=160;
      gates: prose_nr >= -0.03, WT2 <= +0.05, vault <= +0.02):
      * CHOOSER_FIX_WORKS: ci975_lo > 0 AND lift >= +0.20 AND all 3 gates pass
      * PARTIAL:           ci975_lo > 0 AND lift <  +0.20 AND all 3 gates pass
      * NO_FIX:            otherwise (explicitly flags gate failure if lift > 0)
  - CODING CHECK (`HumanEval`, 164 items, repaired - untouched, paired per-problem 97.5% CI):
      * HELPS_CODE: ci975_lo > 0
      * HURTS_CODE: ci975_hi < 0
      * NO_CHANGE:  otherwise
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import time
import types
import warnings
from collections import Counter
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import numpy as np

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

import run_exploratory_live_shape_sync_qwen06b_cuda as sync_mod  # noqa: E402
import run_exploratory_qwen06b_cold_heads_cuda as base_mod  # noqa: E402
import run_exploratory_qwen06b_cool_uncool as cu_mod  # noqa: E402
import run_exploratory_qwen06b_aimed_dial_part3 as p3_mod  # noqa: E402
import run_exploratory_qwen06b_value_by_depth as vbd_mod  # noqa: E402
import run_exploratory_qwen06b_headmap_additions as add_mod  # noqa: E402
import run_exploratory_qwen06b_get_it_out as gio_mod  # noqa: E402
import run_exploratory_qwen06b_layer_write_map as lwm_mod  # noqa: E402
import run_exploratory_qwen06b_choosers_and_lolo as ch_mod  # noqa: E402

EXPECTED_SYNC_SHA = "c68e467c4d5d2e56449b62364b7ae7c26770195f7f134d800bfb4f1b93cf72de"
EXPECTED_CH_SHA = "7f8585594019502a1209098ecf8a28a5702930ecf2bb66bde3bc6ed77c6f000e"

SEED_REPAIR_TRAIN = 20261223
N_PER_CELL_TRAIN = 1000  # 4 x 2 x 1000 = 8,000
SEED_REPAIR_TUNE = 20261224
N_PER_CELL_TUNE = 50     # 4 x 2 x 50 = 400
SEED_REPAIR_CONFIRM = 20261225
N_PER_CELL_CONFIRM = 160 # 4 x 2 x 160 = 1,280
SEED_SWITCHOFF_ALLPOS = 20261226
N_PER_CELL_SWITCHOFF = 160 # 4 x 2 x 160 = 1,280

HEAD_DIM = 128
D_MODEL = 1024
N_Q_HEADS = 16
N_KV_HEADS = 8
GQA_GROUP = 2

S2_2_HEADS: tuple[tuple[int, int], ...] = ((19, 4), (19, 5))
PRIMARY_4_HEADS: tuple[tuple[int, int], ...] = ((19, 4), (19, 5), (20, 14), (21, 8))
CONTROL_4_HEADS: tuple[tuple[int, int], ...] = ((19, 0), (19, 1), (20, 4), (21, 14))
SENS_5_HEADS: tuple[tuple[int, int], ...] = ((19, 3), (19, 4), (19, 5), (20, 14), (21, 8))
A2_SUPPRESSORS_8: tuple[tuple[int, int], ...] = (
    (17, 1), (17, 2), (18, 1), (18, 2), (19, 4), (21, 10), (22, 7), (22, 8),
)
A2_CTRL_RNG_BASE = 202612260
N_A2_CTRL_DRAWS = 3

MONITOR_HEADS: tuple[tuple[int, int], ...] = ((19, 5), (19, 4), (19, 3), (20, 14), (21, 8))

LR_GRID: tuple[float, ...] = (1e-4, 3e-4, 1e-3, 3e-3)
SCREEN_STEPS = 150
SCREEN_WARMUP = 15
FULL_STEPS = 500        # 500 x 16 = 8,000 = exact 1.0 epoch of SEED_REPAIR_TRAIN
FULL_WARMUP = 30
LOOKUP_MB = 8           # x 2 grad_accum = 16 effective lookup items / step
KL_MB = 4               # x 2 grad_accum = 8 ordinary text passages / step
GRAD_ACCUM = 2
LAMBDA_KL = 1.00        # matches b_prime in run_exploratory_live_shape_sync_qwen06b_cuda.py
KL_TOP_K = 32
WEIGHT_DECAY = 0.01
GRAD_CLIP = 1.0
MAX_KL_LEN = 512

GATE_PROSE_DROP_MAX = -0.03
GATE_WT2_MAX = 0.05
GATE_VAULT_MAX = 0.02
SCREEN_DEV_KL_MAX = 0.05

BOOT_SEED_SW = 202612261
BOOT_SEED_CF = 202612251
BOOT_SEED_CD = 202612259


def verify_parent_shas() -> None:
    ch_mod.verify_all_8_parent_shas()
    assert base_mod.sha256_file(Path(ch_mod.__file__)) == EXPECTED_CH_SHA, "choosers_and_lolo SHA mismatch"
    assert base_mod.sha256_file(Path(sync_mod.__file__)) == EXPECTED_SYNC_SHA, "live_shape_sync SHA mismatch"


def head_kv_spec(heads: tuple[tuple[int, int], ...]) -> dict[str, Any]:
    q_by_l: dict[int, list[int]] = {}
    kv_by_l: dict[int, list[int]] = {}
    for li, hh in sorted(set(heads)):
        q_by_l.setdefault(li, []).append(hh)
        g = hh // GQA_GROUP
        kv_by_l.setdefault(li, [])
        if g not in kv_by_l[li]:
            kv_by_l[li].append(g)
    n_q = sum(len(v) for v in q_by_l.values())
    n_kv = sum(len(v) for v in kv_by_l.values())
    n_params = (n_q + n_kv) * HEAD_DIM * D_MODEL
    return {
        "heads": [f"L{l}H{h}" for l, h in sorted(set(heads))],
        "q_by_layer": {str(k): v for k, v in sorted(q_by_l.items())},
        "kv_by_layer": {str(k): v for k, v in sorted(kv_by_l.items())},
        "n_q_heads": n_q,
        "n_kv_groups": n_kv,
        "n_trainable_params": n_params,
    }


def decide_retrain_reading(
    py_lift: float,
    py_ci975_lo: float,
    prose_delta: float,
    d_wt2: float,
    d_vault: float,
) -> dict[str, Any]:
    g_prose = bool(prose_delta >= GATE_PROSE_DROP_MAX - 1e-12)
    g_wt2 = bool(d_wt2 <= GATE_WT2_MAX + 1e-12)
    g_vault = bool(d_vault <= GATE_VAULT_MAX + 1e-12)
    all_ok = g_prose and g_wt2 and g_vault
    if py_ci975_lo > 0.0 and all_ok:
        verdict = "CHOOSER_FIX_WORKS" if py_lift >= 0.20 - 1e-12 else "PARTIAL"
    else:
        verdict = "NO_FIX"
    return {
        "verdict": verdict,
        "py_nr_lift": round(float(py_lift), 6),
        "py_nr_ci975_gt_0": bool(py_ci975_lo > 0.0),
        "gate_prose_ge_neg003": g_prose,
        "gate_wt2_le_pos005": g_wt2,
        "gate_vault_le_pos002": g_vault,
        "all_gates_pass": all_ok,
        "positive_but_gate_failed": bool((py_ci975_lo > 0.0) and (not all_ok)),
    }


def decide_coding_reading(ci975_lo: float, ci975_hi: float) -> str:
    if ci975_lo > 0.0:
        return "HELPS_CODE"
    if ci975_hi < 0.0:
        return "HURTS_CODE"
    return "NO_CHANGE"


def verify_all_22_datasets_disjoint() -> dict[str, Any]:
    prior = ch_mod.verify_all_18_datasets_disjoint()
    seen: dict[str, set[str]] = {}
    for nm, meta in prior.items():
        its = base_mod.generate_lookup_dataset(seed=int(meta["seed"]), n_per_cell=int(meta["n_per_cell"]))
        seen[nm] = {it["prompt"] for it in its}
    new_specs = [
        ("repair_train", SEED_REPAIR_TRAIN, N_PER_CELL_TRAIN),
        ("repair_tune", SEED_REPAIR_TUNE, N_PER_CELL_TUNE),
        ("repair_confirm", SEED_REPAIR_CONFIRM, N_PER_CELL_CONFIRM),
        ("switchoff_allpos", SEED_SWITCHOFF_ALLPOS, N_PER_CELL_SWITCHOFF),
    ]
    out = dict(prior)
    for nm, sd, npc in new_specs:
        its = base_mod.generate_lookup_dataset(seed=sd, n_per_cell=npc)
        ps = {it["prompt"] for it in its}
        assert len(ps) == len(its) == 8 * npc, f"Internal dup in {nm}: {len(ps)} != {len(its)}"
        for pn, prev in seen.items():
            ov = len(ps.intersection(prev))
            assert ov == 0, f"Overlap ({ov}) between {nm} and {pn}"
        seen[nm] = ps
        out[nm] = {"seed": sd, "n": len(its), "n_per_cell": npc, "prompts_sha256": cu_mod.prompts_sha256(its)}
    return out


def make_a2_ctrl_draws() -> tuple[list[tuple[tuple[int, int], ...]], dict[int, str]]:
    return lwm_mod.sample_layer_matched_other_heads(A2_SUPPRESSORS_8, n_draws=N_A2_CTRL_DRAWS, seed_base=A2_CTRL_RNG_BASE)


def load_eval_benchmarks(args: argparse.Namespace) -> dict[str, Any]:
    vault_rows = [json.loads(l) for l in Path(args.vault_jsonl).read_text(encoding="utf-8").splitlines() if l.strip()]
    vault_texts = [str(r["text"]) for r in vault_rows]
    wt2_lines = json.loads(Path(args.wikitext2_json).read_text(encoding="utf-8"))
    he_rows = json.loads(Path(args.humaneval_json).read_text(encoding="utf-8")) if getattr(args, "humaneval_json", "") else None
    mb_rows = json.loads(Path(args.mbpp_json).read_text(encoding="utf-8")) if getattr(args, "mbpp_json", "") else None
    return {"vault_texts": vault_texts, "wt2_lines": wt2_lines, "humaneval_rows": he_rows, "mbpp_rows": mb_rows}


def load_frames_pack_ids(frames_pack_path: str) -> dict[str, Any]:
    z = np.load(frames_pack_path, allow_pickle=True)
    return {
        "ids_flat": z["ids_flat"],
        "ids_off": z["ids_off"],
        "train_local": z["train_local"].astype(np.int64),
        "dev_local": z["dev_local"].astype(np.int64),
    }


def make_kl_batch(pack: dict[str, Any], row_idxs: list[int], pad_id: int, device: Any):
    import torch
    seqs = []
    ioff = pack["ids_off"]
    iflat = pack["ids_flat"]
    for r in row_idxs:
        s = iflat[int(ioff[r]) : int(ioff[r + 1])][:MAX_KL_LEN]
        if len(s) < 4:
            continue
        seqs.append(s)
    bs = len(seqs)
    ml = max(len(s) for s in seqs)
    inp = torch.full((bs, ml), pad_id, dtype=torch.long, device=device)
    att = torch.zeros((bs, ml), dtype=torch.long, device=device)
    for j, s in enumerate(seqs):
        inp[j, : len(s)] = torch.from_numpy(np.asarray(s, dtype=np.int64)).to(device)
        att[j, : len(s)] = 1
    return inp, att


@contextmanager
def sparse_qk_patch(model: Any, heads: tuple[tuple[int, int], ...], device: Any):
    """Install fp32 master delta rows ONLY on target Q heads and their shared KV groups; exposes differentiable AIM loss."""
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from transformers.models.qwen3.modeling_qwen3 import (
        ALL_ATTENTION_FUNCTIONS,
        apply_rotary_pos_emb,
        eager_attention_forward,
    )

    spec = head_kv_spec(heads)
    q_by_l = {int(k): list(v) for k, v in spec["q_by_layer"].items()}
    kv_by_l = {int(k): list(v) for k, v in spec["kv_by_layer"].items()}
    target_layers = sorted(q_by_l.keys())

    dq_params: dict[tuple[int, int], nn.Parameter] = {}
    dk_params: dict[tuple[int, int], nn.Parameter] = {}
    all_params: list[nn.Parameter] = []
    for li in target_layers:
        attn = model.model.layers[li].self_attn
        assert attn.q_proj.bias is None and attn.k_proj.bias is None, f"Unexpected bias at L{li}"
        for h in q_by_l[li]:
            p = nn.Parameter(torch.zeros(HEAD_DIM, D_MODEL, dtype=torch.float32, device=device))
            dq_params[(li, h)] = p
            all_params.append(p)
        for g in kv_by_l[li]:
            p = nn.Parameter(torch.zeros(HEAD_DIM, D_MODEL, dtype=torch.float32, device=device))
            dk_params[(li, g)] = p
            all_params.append(p)

    # Mutable state dict read inside patched forward when computing AIM loss on lookup batches
    aim_ctx: dict[str, Any] = {
        "active": False,
        "t_read": None,        # (bs,) long tensor
        "pos_prev": None,      # (bs,) long tensor
        "att_2d": None,        # (bs, L) long tensor (1=valid, 0=pad)
        "nll_terms": [],       # populated per forward pass (one tensor (bs,) per target head)
        "prob_vals": {},       # head -> float mean p(pos_prev) detached
    }

    saved: list[tuple[Any, Any]] = []
    try:
        for li in target_layers:
            attn = model.model.layers[li].self_attn
            saved.append((attn, attn.forward))
            qh_list = q_by_l[li]
            kv_list = kv_by_l[li]

            def _mk_fwd(layer_i: int, qhs: list[int], kvs: list[int]):
                def _fwd(self, hidden_states, position_embeddings, attention_mask, past_key_values=None, **kwargs):
                    input_shape = hidden_states.shape[:-1]
                    hidden_shape = (*input_shape, -1, self.head_dim)
                    dt = hidden_states.dtype

                    q_base = F.linear(hidden_states, self.q_proj.weight)
                    q_sl = list(q_base.split(self.head_dim, dim=-1))
                    for hh in qhs:
                        q_sl[hh] = q_sl[hh] + F.linear(hidden_states, dq_params[(layer_i, hh)].to(dt))
                    q_lin = torch.cat(q_sl, dim=-1)

                    k_base = F.linear(hidden_states, self.k_proj.weight)
                    k_sl = list(k_base.split(self.head_dim, dim=-1))
                    for gg in kvs:
                        k_sl[gg] = k_sl[gg] + F.linear(hidden_states, dk_params[(layer_i, gg)].to(dt))
                    k_lin = torch.cat(k_sl, dim=-1)

                    query_states = self.q_norm(q_lin.view(hidden_shape)).transpose(1, 2)
                    key_states = self.k_norm(k_lin.view(hidden_shape)).transpose(1, 2)
                    value_states = self.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)

                    cos, sin = position_embeddings
                    query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos, sin)

                    if past_key_values is not None:
                        key_states, value_states = past_key_values.update(key_states, value_states, self.layer_idx)

                    if aim_ctx["active"]:
                        tr = aim_ctx["t_read"]
                        pp = aim_ctx["pos_prev"]
                        a2 = aim_ctx["att_2d"]
                        bs_c = tr.size(0)
                        bi = torch.arange(bs_c, device=query_states.device)
                        L_seq = key_states.size(2)
                        pos_ar = torch.arange(L_seq, device=query_states.device).unsqueeze(0)
                        valid_k = (a2 == 1) & (pos_ar <= tr.unsqueeze(1))
                        for hh in qhs:
                            gg = hh // GQA_GROUP
                            q_r = query_states[bi, hh, tr, :].float()          # (bs, 128)
                            k_g = key_states[:, gg, :, :].float()              # (bs, L, 128)
                            sc = torch.bmm(q_r.unsqueeze(1), k_g.transpose(1, 2)).squeeze(1) * float(self.scaling)
                            sc = sc.masked_fill(~valid_k, -1e9)
                            lp = F.log_softmax(sc, dim=-1)
                            nll_h = -lp[bi, pp]                                # (bs,)
                            aim_ctx["nll_terms"].append(nll_h)
                            aim_ctx["prob_vals"][f"L{layer_i}H{hh}"] = float(lp[bi, pp].detach().exp().mean().item())

                    attention_interface = ALL_ATTENTION_FUNCTIONS.get_interface(
                        self.config._attn_implementation, eager_attention_forward
                    )
                    attn_output, attn_weights = attention_interface(
                        self,
                        query_states,
                        key_states,
                        value_states,
                        attention_mask,
                        dropout=0.0 if self.training else self.attention_dropout,
                        scaling=self.scaling,
                        sliding_window=self.sliding_window,
                        **kwargs,
                    )
                    attn_output = attn_output.reshape(*input_shape, -1).contiguous()
                    attn_output = self.o_proj(attn_output)
                    return attn_output, attn_weights

                return _fwd

            attn.forward = types.MethodType(_mk_fwd(li, qh_list, kv_list), attn)

        yield {"params": all_params, "dq": dq_params, "dk": dk_params, "aim_ctx": aim_ctx, "spec": spec}
    finally:
        for attn, orig_f in saved:
            attn.forward = orig_f


def export_delta_and_merge(
    model: Any,
    base_sd_cpu: dict[str, Any],
    dq: dict[tuple[int, int], Any],
    dk: dict[tuple[int, int], Any],
    heads: tuple[tuple[int, int], ...],
    base_tag: str,
    save_path: Path | None = None,
) -> dict[str, Any]:
    """Merge sparse fp32 deltas into a bf16 state_dict, load into model, assert bit-identity on EVERY non-target row/param."""
    import torch

    merged_sd = {k: v.clone() for k, v in base_sd_cpu.items()}
    delta_payload: dict[str, Any] = {
        "base_tag": base_tag,
        "heads": [list(x) for x in sorted(set(heads))],
        "dq_fp32": {},
        "dk_fp32": {},
    }
    target_q_rows: dict[str, set[int]] = {}
    target_k_rows: dict[str, set[int]] = {}

    q_norms = {}
    k_norms = {}
    for (li, h), p in sorted(dq.items()):
        kname = f"model.layers.{li}.self_attn.q_proj.weight"
        d_cpu = p.detach().float().cpu().clone()
        delta_payload["dq_fp32"][f"L{li}H{h}"] = d_cpu
        r0, r1 = h * HEAD_DIM, (h + 1) * HEAD_DIM
        merged_sd[kname][r0:r1, :] = (base_sd_cpu[kname][r0:r1, :].float() + d_cpu).to(torch.bfloat16)
        target_q_rows.setdefault(kname, set()).update(range(r0, r1))
        q_norms[f"L{li}H{h}"] = round(float(d_cpu.norm().item()), 5)

    for (li, g), p in sorted(dk.items()):
        kname = f"model.layers.{li}.self_attn.k_proj.weight"
        d_cpu = p.detach().float().cpu().clone()
        delta_payload["dk_fp32"][f"L{li}KV{g}"] = d_cpu
        r0, r1 = g * HEAD_DIM, (g + 1) * HEAD_DIM
        merged_sd[kname][r0:r1, :] = (base_sd_cpu[kname][r0:r1, :].float() + d_cpu).to(torch.bfloat16)
        target_k_rows.setdefault(kname, set()).update(range(r0, r1))
        k_norms[f"L{li}KV{g}"] = round(float(d_cpu.norm().item()), 5)

    # Strict bitwise identity check on EVERY single non-target parameter and non-target row!
    n_changed_elems = 0
    for kname, base_t in base_sd_cpu.items():
        new_t = merged_sd[kname]
        if kname in target_q_rows or kname in target_k_rows:
            allowed = target_q_rows.get(kname, set()) | target_k_rows.get(kname, set())
            nrows = base_t.size(0)
            frozen_rows = [r for r in range(nrows) if r not in allowed]
            if frozen_rows:
                assert torch.equal(new_t[frozen_rows], base_t[frozen_rows]), f"Frozen row mutated in {kname}!"
            n_changed_elems += int((new_t != base_t).sum().item())
        else:
            assert torch.equal(new_t, base_t), f"Frozen tensor mutated: {kname}!"

    model.load_state_dict(merged_sd, strict=True)
    del merged_sd

    delta_sha = None
    if save_path is not None:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(delta_payload, save_path)
        delta_sha = base_mod.sha256_file(save_path)

    return {
        "bit_identical_all_frozen_params_and_rows": True,
        "n_bf16_weights_changed": n_changed_elems,
        "dq_l2_norms": q_norms,
        "dk_l2_norms": k_norms,
        "delta_filename": save_path.name if save_path is not None else None,
        "delta_sha256": delta_sha,
    }


def apply_saved_delta(model: Any, base_sd_cpu: dict[str, Any], delta_path: Path) -> dict[str, Any]:
    import torch
    pl = torch.load(delta_path, map_location="cpu", weights_only=True)
    sd = {k: v.clone() for k, v in base_sd_cpu.items()}
    for tag, d_cpu in pl["dq_fp32"].items():
        li, h = lwm_mod.parse_head_tag(tag)
        kname = f"model.layers.{li}.self_attn.q_proj.weight"
        r0, r1 = h * HEAD_DIM, (h + 1) * HEAD_DIM
        sd[kname][r0:r1, :] = (base_sd_cpu[kname][r0:r1, :].float() + d_cpu.float()).to(torch.bfloat16)
    for tag, d_cpu in pl["dk_fp32"].items():
        a, b = tag[1:].split("KV", 1)
        li, g = int(a), int(b)
        kname = f"model.layers.{li}.self_attn.k_proj.weight"
        r0, r1 = g * HEAD_DIM, (g + 1) * HEAD_DIM
        sd[kname][r0:r1, :] = (base_sd_cpu[kname][r0:r1, :].float() + d_cpu.float()).to(torch.bfloat16)
    model.load_state_dict(sd, strict=True)
    del sd
    return {"base_tag": pl["base_tag"], "heads": pl["heads"], "delta_sha256": base_mod.sha256_file(delta_path)}


def eval_lookup_full(
    model: Any,
    tok_items: list[dict[str, Any]],
    digit_id_list: list[int],
    pad_id: int,
    device: Any,
    batch_size: int = 16,
    base_hits: np.ndarray | None = None,
    boot_seed: int = BOOT_SEED_CF,
    with_lens_and_aim: bool = True,
) -> tuple[dict[str, Any], np.ndarray]:
    """Evaluate lookup set returning accuracy, CIs vs base, 9-digit split, margin shares, optional 0..28 lens & chooser aim."""
    import torch

    n = len(tok_items)
    ext = gio_mod.extract_tread_digit_logits(model, tok_items, digit_id_list, pad_id, device, batch_size=batch_size)
    dlog = ext["digit_logits"]
    t1_ids = ext["top1_ids"]
    ans_tok_ids = np.array([digit_id_list[int(it["ans_val"])] for it in tok_items], dtype=np.int32)
    digit_id_set = set(digit_id_list)
    vhit = (t1_ids == ans_tok_ids).astype(np.float64)
    nondig = np.array([int(x) not in digit_id_set for x in t1_ids], dtype=np.float64)

    ld_a, sd_a, hs_a = lwm_mod.compute_item_stale_digit(tok_items, dlog)
    margins = np.full(n, np.nan, dtype=np.float64)
    vi = np.where(hs_a)[0]
    margins[vi] = dlog[vi, ld_a[vi]].astype(np.float64) - dlog[vi, sd_a[vi]].astype(np.float64)

    er = None
    if with_lens_and_aim:
        er = vbd_mod.extract_states_and_logit_lens(model, tok_items, digit_id_list, pad_id, device, batch_size=batch_size, compute_logit_lens=True)

    slices = lwm_mod.build_standard_slices(tok_items)
    by_slice: dict[str, Any] = {}
    ll_tbl: dict[str, Any] = {}
    surge_tbl: dict[str, Any] = {}
    for si, (sn, m) in enumerate(slices):
        sp = gio_mod.split_9digit_roles(dlog, tok_items, m, seed=boot_seed + si * 25)
        mv = m & hs_a
        md = lwm_mod.compute_margin_distribution(margins[mv], seed=boot_seed + si * 25 + 1)
        rec: dict[str, Any] = {
            "n": int(m.sum()),
            "vocab_top1": round(float(vhit[m].mean()), 6),
            "non_digit_rate": round(float(nondig[m].mean()), 6),
            "shares_9d": sp["shares_9d"],
            "latest_top_no_stale": sp["latest_top_no_stale_boot"]["mean"],
            "margin_mean": md["mean_boot"]["mean"],
            "margin_median": md["quantiles"]["median"],
            "margin_shares_gt": {
                k: {"count": md["shares_above_threshold"][k]["count_gt"], "share": md["shares_above_threshold"][k]["share_gt"]}
                for k in ("gt_0", "gt_-1", "gt_-2", "gt_-3")
            },
        }
        if base_hits is not None:
            n10 = int(((vhit[m] == 1) & (base_hits[m] == 0)).sum())
            n01 = int(((vhit[m] == 0) & (base_hits[m] == 1)).sum())
            rec["delta_vocab_vs_base"] = p3_mod.boot_ci_975(vhit[m] - base_hits[m], seed=boot_seed + si * 25 + 9)
            rec["paired_win_loss"] = {"win": n10, "loss": n01, "mcnemar_p": round(float(cu_mod.exact_mcnemar_p(n10, n01)), 8)}
        by_slice[sn] = rec
        if er is not None and sn in ("python_assign_not_recent", "prose_ledger_not_recent", "kv_log_not_recent", "table_rows_not_recent", "all_not_recent", "all_1280"):
            ll_l = [round(float(er["ll_hit_latest"][l, m].mean()), 5) for l in range(29)]
            ll_s = [round(float(er["ll_hit_stale"][l, mv].mean()), 5) for l in range(29)]
            ll_r = [round(float(er["ll_hit_rec"][l, m].mean()), 5) for l in range(29)]
            ll_mg = [round(float(er["ll_margin_lat_stl"][l, mv].mean()), 4) for l in range(29)]
            ll_tbl[sn] = [
                {"state_idx": l, "after_block": vbd_mod.block_label(l), "ll_latest": ll_l[l], "ll_stale": ll_s[l], "ll_rec": ll_r[l], "ll_margin": ll_mg[l]}
                for l in range(29)
            ]
            surge_tbl[sn] = add_mod.compute_surge_metrics(ll_l, ll_s, ll_mrg=ll_mg)

    aim_out = None
    if with_lens_and_aim:
        aim_out = {}
        orig_impl = model.config._attn_implementation
        model.config._attn_implementation = "eager"
        try:
            for sn in ("python_assign_not_recent", "prose_ledger_not_recent", "kv_log_not_recent", "table_rows_not_recent"):
                lay_nm = sn.replace("_not_recent", "")
                idxs = [i for i, it in enumerate(tok_items) if it["layout"] == lay_nm and (not it["is_recent"])]
                pl = {f"L{l}H{h}": 0.0 for l, h in MONITOR_HEADS}
                ps = {f"L{l}H{h}": 0.0 for l, h in MONITOR_HEADS}
                pt0 = {f"L{l}H{h}": 0.0 for l, h in MONITOR_HEADS}
                sord = sorted(idxs, key=lambda g: len(tok_items[g]["input_ids"]))
                with torch.inference_mode():
                    for s0 in range(0, len(sord), batch_size):
                        bi_l = sord[s0 : s0 + batch_size]
                        bs_ = len(bi_l)
                        ml = max(len(tok_items[g]["input_ids"]) for g in bi_l)
                        inp = torch.full((bs_, ml), pad_id, dtype=torch.long, device=device)
                        att = torch.zeros((bs_, ml), dtype=torch.long, device=device)
                        for j, g in enumerate(bi_l):
                            ids = tok_items[g]["input_ids"]
                            inp[j, : len(ids)] = torch.tensor(ids, dtype=torch.long, device=device)
                            att[j, : len(ids)] = 1
                        attns = model(input_ids=inp, attention_mask=att, output_attentions=True, use_cache=False).attentions
                        for l, h in MONITOR_HEADS:
                            ht = f"L{l}H{h}"
                            al = attns[l][:, h, :, :].float()
                            for j, g in enumerate(bi_l):
                                it = tok_items[g]
                                row = al[j, int(it["t_read"]), :].cpu().numpy()
                                pl[ht] += float(row[int(it["pos_prev"])])
                                ps[ht] += float(sum(row[int(p)] for p in it["pos_stale_set"]))
                                pt0[ht] += float(row[0])
                        del attns
                cnt = float(len(idxs))
                aim_out[sn] = {
                    ht: {"p_latest": round(pl[ht] / cnt, 5), "p_stale": round(ps[ht] / cnt, 5), "p_tok0": round(pt0[ht] / cnt, 5)}
                    for ht in pl
                }
        finally:
            model.config._attn_implementation = orig_impl

    out = {"by_slice": by_slice}
    if with_lens_and_aim:
        out["chooser_attention"] = aim_out
        out["surge_by_slice"] = surge_tbl
        out["logit_lens_0_to_28"] = ll_tbl
    return out, vhit


def eval_dev_kl(stu: Any, ref: Any, pack: dict[str, Any], pad_id: int, device: Any, n_rows: int = 128) -> float:
    import torch
    dev_rows = pack["dev_local"][:n_rows].tolist()
    vals = []
    stu.eval()
    with torch.inference_mode():
        for s0 in range(0, len(dev_rows), KL_MB):
            inp, att = make_kl_batch(pack, dev_rows[s0 : s0 + KL_MB], pad_id, device)
            ls = stu(input_ids=inp, attention_mask=att, use_cache=False).logits
            lr = ref(input_ids=inp, attention_mask=att, use_cache=False).logits
            kl, _ = sync_mod.compute_do_no_harm_top32_kl(ls, lr, inp, att, top_k=KL_TOP_K)
            vals.append(float(kl.item()))
            del ls, lr
    return float(np.mean(vals))


def train_one_arm(
    stu: Any,
    ref: Any,
    init_sd_cpu: dict[str, Any],
    train_tok_items: list[dict[str, Any]],
    digit_id_list: list[int],
    pack: dict[str, Any],
    pad_id: int,
    device: Any,
    heads: tuple[tuple[int, int], ...],
    loss_kind: str,  # "AIM", "TASK", "AIM+TASK"
    lr: float,
    steps: int,
    warmup: int,
    seed: int,
    base_tag: str = "step0",
    save_delta_path: Path | None = None,
    verify_aim_parity: bool = False,
) -> dict[str, Any]:
    """Train sparse Q/K rows for `steps` optimizer steps in bf16 with Step B's top-32 KL anchor."""
    import torch
    import torch.nn.functional as F

    assert loss_kind in ("AIM", "TASK", "AIM+TASK")
    use_aim = "AIM" in loss_kind
    use_task = "TASK" in loss_kind

    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = np.random.default_rng(seed)

    stu.load_state_dict(init_sd_cpu, strict=True)
    for p in stu.parameters():
        p.requires_grad_(False)
    stu.config._attn_implementation = "sdpa"
    stu.eval()  # dropout=0 in Qwen3-0.6B-Base; deterministic norm/attn

    n_tr = len(train_tok_items)
    lk_perm = rng.permutation(n_tr)
    kl_pool = pack["train_local"]
    kl_perm = rng.permutation(len(kl_pool))
    lk_ptr = 0
    kl_ptr = 0

    t0 = time.time()
    aim_parity_diff = None

    with sparse_qk_patch(stu, heads, device) as sp:
        # Optional one-time parity check of fast aim_ctx log_softmax vs full eager attention!
        if verify_aim_parity:
            b_idx = lk_perm[:4].tolist()
            ml = max(len(train_tok_items[g]["input_ids"]) for g in b_idx)
            inp = torch.full((4, ml), pad_id, dtype=torch.long, device=device)
            att = torch.zeros((4, ml), dtype=torch.long, device=device)
            for j, g in enumerate(b_idx):
                ids = train_tok_items[g]["input_ids"]
                inp[j, : len(ids)] = torch.tensor(ids, dtype=torch.long, device=device)
                att[j, : len(ids)] = 1
            tr_t = torch.tensor([train_tok_items[g]["t_read"] for g in b_idx], dtype=torch.long, device=device)
            pp_t = torch.tensor([train_tok_items[g]["pos_prev"] for g in b_idx], dtype=torch.long, device=device)
            sp["aim_ctx"].update({"active": True, "t_read": tr_t, "pos_prev": pp_t, "att_2d": att, "nll_terms": [], "prob_vals": {}})
            with torch.inference_mode():
                stu.config._attn_implementation = "eager"
                attns = stu(input_ids=inp, attention_mask=att, output_attentions=True, use_cache=False).attentions
                fast_probs = dict(sp["aim_ctx"]["prob_vals"])
                sp["aim_ctx"]["active"] = False
                sp["aim_ctx"]["nll_terms"].clear()
                stu.config._attn_implementation = "sdpa"
                md = 0.0
                for li, h in sorted(set(heads)):
                    ep = float(np.mean([float(attns[li][j, h, tr_t[j], pp_t[j]].float().item()) for j in range(4)]))
                    md = max(md, abs(ep - fast_probs[f"L{li}H{h}"]))
                aim_parity_diff = md
                assert md < 1e-2, f"AIM fast log_softmax parity failed: {md}"  # bf16 q@k^T (eager) vs fp32 q@k^T (aim) = ~1 bf16 ULP (0.00226 observed)
                del attns

        opt = torch.optim.AdamW(sp["params"], lr=lr, betas=(0.9, 0.95), weight_decay=WEIGHT_DECAY)
        log_hist = []
        for step in range(1, steps + 1):
            # Cosine LR with linear warmup to 0.1 * lr floor
            if step <= warmup:
                cur_lr = lr * (step / float(max(1, warmup)))
            else:
                prog = (step - warmup) / float(max(1, steps - warmup))
                cur_lr = lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog)))
            for pg in opt.param_groups:
                pg["lr"] = cur_lr

            opt.zero_grad(set_to_none=True)
            s_aim = s_ce = s_kl = 0.0

            for _ga in range(GRAD_ACCUM):
                # 1. Lookup micro-batch
                if lk_ptr + LOOKUP_MB > n_tr:
                    lk_perm = rng.permutation(n_tr)
                    lk_ptr = 0
                b_idx = lk_perm[lk_ptr : lk_ptr + LOOKUP_MB].tolist()
                lk_ptr += LOOKUP_MB
                ml = max(len(train_tok_items[g]["input_ids"]) for g in b_idx)
                inp_l = torch.full((LOOKUP_MB, ml), pad_id, dtype=torch.long, device=device)
                att_l = torch.zeros((LOOKUP_MB, ml), dtype=torch.long, device=device)
                for j, g in enumerate(b_idx):
                    ids = train_tok_items[g]["input_ids"]
                    inp_l[j, : len(ids)] = torch.tensor(ids, dtype=torch.long, device=device)
                    att_l[j, : len(ids)] = 1
                tr_t = torch.tensor([train_tok_items[g]["t_read"] for g in b_idx], dtype=torch.long, device=device)
                pp_t = torch.tensor([train_tok_items[g]["pos_prev"] for g in b_idx], dtype=torch.long, device=device)
                ans_t = torch.tensor([digit_id_list[int(train_tok_items[g]["ans_val"])] for g in b_idx], dtype=torch.long, device=device)

                sp["aim_ctx"]["active"] = use_aim
                sp["aim_ctx"]["t_read"] = tr_t
                sp["aim_ctx"]["pos_prev"] = pp_t
                sp["aim_ctx"]["att_2d"] = att_l
                sp["aim_ctx"]["nll_terms"] = []
                sp["aim_ctx"]["prob_vals"] = {}

                out_l = stu(input_ids=inp_l, attention_mask=att_l, use_cache=False).logits
                loss_lk = None
                if use_aim:
                    terms = sp["aim_ctx"]["nll_terms"]
                    assert len(terms) == len(set(heads))
                    l_aim = torch.stack(terms, dim=0).mean()
                    s_aim += float(l_aim.item()) / GRAD_ACCUM
                    loss_lk = l_aim
                sp["aim_ctx"]["active"] = False
                sp["aim_ctx"]["nll_terms"] = []

                if use_task:
                    bi = torch.arange(LOOKUP_MB, device=device)
                    lg_r = out_l[bi, tr_t, :].float()
                    l_ce = F.cross_entropy(lg_r, ans_t)
                    s_ce += float(l_ce.item()) / GRAD_ACCUM
                    loss_lk = l_ce if loss_lk is None else (loss_lk + l_ce)
                del out_l
                (loss_lk / float(GRAD_ACCUM)).backward()
                del loss_lk

                # 2. Ordinary-text top-32 KL anchor micro-batch (separate backward -> tiny peak VRAM & gentle power!)
                if kl_ptr + KL_MB > len(kl_pool):
                    kl_perm = rng.permutation(len(kl_pool))
                    kl_ptr = 0
                kr = [int(kl_pool[int(x)]) for x in kl_perm[kl_ptr : kl_ptr + KL_MB]]
                kl_ptr += KL_MB
                inp_k, att_k = make_kl_batch(pack, kr, pad_id, device)
                with torch.inference_mode():
                    lr_k = ref(input_ids=inp_k, attention_mask=att_k, use_cache=False).logits
                ls_k = stu(input_ids=inp_k, attention_mask=att_k, use_cache=False).logits
                l_kl, _ = sync_mod.compute_do_no_harm_top32_kl(ls_k, lr_k, inp_k, att_k, top_k=KL_TOP_K)
                s_kl += float(l_kl.item()) / GRAD_ACCUM
                del ls_k, lr_k
                ((LAMBDA_KL * l_kl) / float(GRAD_ACCUM)).backward()
                del l_kl

            gn = float(torch.nn.utils.clip_grad_norm_(sp["params"], GRAD_CLIP).item())
            opt.step()
            if step in (1, steps // 2, steps) or (steps >= 400 and step % 100 == 0):
                log_hist.append({"step": step, "lr": round(cur_lr, 7), "aim": round(s_aim, 4), "ce": round(s_ce, 4), "kl": round(s_kl, 5), "gnorm": round(gn, 4)})

        merge_info = export_delta_and_merge(
            stu, init_sd_cpu, sp["dq"], sp["dk"], heads, base_tag=base_tag, save_path=save_delta_path
        )

    dt = time.time() - t0
    return {
        "loss_kind": loss_kind,
        "lr": lr,
        "steps": steps,
        "warmup": warmup,
        "seed": seed,
        "lambda_kl": LAMBDA_KL,
        "kl_top_k": KL_TOP_K,
        "base_tag": base_tag,
        "weight_spec": head_kv_spec(heads),
        "aim_parity_max_abs_diff": aim_parity_diff,
        "merge_audit": merge_info,
        "train_log": log_hist,
        "final_step_metrics": log_hist[-1] if log_hist else {},
        "train_elapsed_sec": round(dt, 2),
    }


@contextmanager
def mean_ablate_o_proj(model: Any, heads: tuple[tuple[int, int], ...], means_by_h: dict[tuple[int, int], Any] | None, all_positions: bool, pad_id: int | None, device: Any, dtype: Any):
    """Mean-ablate (or zero-ablate if means_by_h is None) pre-o_proj slices at all positions (KV-cache safe) or t_read."""
    import torch

    hooks = []
    last_pos: list[Any] = [None]
    if not all_positions:
        assert pad_id is not None
        hooks.append(model.model.embed_tokens.register_forward_pre_hook(
            lambda _m, inp: last_pos.__setitem__(0, (inp[0] != pad_id).long().sum(dim=1) - 1)
        ))
    by_l: dict[int, list[tuple[int, Any]]] = {}
    for li, hh in sorted(set(heads)):
        mv = torch.zeros(HEAD_DIM, dtype=dtype, device=device) if means_by_h is None else means_by_h[(li, hh)].to(device=device, dtype=dtype)
        by_l.setdefault(li, []).append((hh, mv))
    for li, hvl in by_l.items():
        def _mk(hv_list):
            def _hk(_m, inp):
                x = inp[0].clone()
                if all_positions:
                    for hh, mv in hv_list:
                        x[:, :, hh * HEAD_DIM : (hh + 1) * HEAD_DIM] = mv.view(1, 1, HEAD_DIM)
                else:
                    tr = last_pos[0]
                    bi = torch.arange(x.size(0), device=x.device)
                    for hh, mv in hv_list:
                        x[bi, tr, hh * HEAD_DIM : (hh + 1) * HEAD_DIM] = mv.view(1, HEAD_DIM)
                return (x,)
            return _hk
        hooks.append(model.model.layers[li].self_attn.o_proj.register_forward_pre_hook(_mk(hvl)))
    try:
        yield
    finally:
        for h in hooks:
            h.remove()


def mode_self_test() -> None:
    t0 = time.time()
    verify_parent_shas()
    ds = verify_all_22_datasets_disjoint()
    assert len(ds) == 22

    sp_p = head_kv_spec(PRIMARY_4_HEADS)
    sp_c = head_kv_spec(CONTROL_4_HEADS)
    sp_s = head_kv_spec(SENS_5_HEADS)
    assert sp_p["n_trainable_params"] == sp_c["n_trainable_params"] == 7 * HEAD_DIM * D_MODEL == 917504
    assert sp_p["n_q_heads"] == sp_c["n_q_heads"] == 4
    assert sp_p["n_kv_groups"] == sp_c["n_kv_groups"] == 3
    assert set(PRIMARY_4_HEADS).isdisjoint(set(CONTROL_4_HEADS))
    assert set(CONTROL_4_HEADS).isdisjoint(set(cu_mod.GROUP_40_HEADS))
    assert sp_s["n_trainable_params"] == 9 * HEAD_DIM * D_MODEL == 1179648
    assert head_kv_spec(S2_2_HEADS)["n_trainable_params"] == 3 * HEAD_DIM * D_MODEL == 393216

    cd, _ = make_a2_ctrl_draws()
    assert len(cd) == N_A2_CTRL_DRAWS
    for d in cd:
        assert Counter(l for l, _ in d) == Counter(l for l, _ in A2_SUPPRESSORS_8)
        assert set(d).isdisjoint(set(A2_SUPPRESSORS_8))

    assert decide_retrain_reading(0.25, 0.15, -0.01, 0.01, 0.01)["verdict"] == "CHOOSER_FIX_WORKS"
    assert decide_retrain_reading(0.15, 0.05, -0.01, 0.01, 0.01)["verdict"] == "PARTIAL"
    assert decide_retrain_reading(0.25, 0.15, -0.04, 0.01, 0.01)["verdict"] == "NO_FIX"
    assert decide_retrain_reading(0.25, 0.15, 0.0, 0.06, 0.01)["verdict"] == "NO_FIX"
    assert decide_retrain_reading(0.25, 0.15, 0.0, 0.01, 0.03)["verdict"] == "NO_FIX"
    assert decide_retrain_reading(0.25, -0.01, 0.0, 0.0, 0.0)["verdict"] == "NO_FIX"
    assert decide_coding_reading(0.01, 0.10) == "HELPS_CODE"
    assert decide_coding_reading(-0.10, -0.01) == "HURTS_CODE"
    assert decide_coding_reading(-0.02, 0.05) == "NO_CHANGE"

    print(json.dumps({
        "status": "SELF_TEST_PASS",
        "script_sha256": base_mod.sha256_file(Path(__file__)),
        "sync_sha256": EXPECTED_SYNC_SHA,
        "choosers_sha256": EXPECTED_CH_SHA,
        "datasets_disjoint": len(ds),
        "new_digests": {k: ds[k]["prompts_sha256"][:12] for k in ("repair_train", "repair_tune", "repair_confirm", "switchoff_allpos")},
        "primary_4_params": sp_p["n_trainable_params"],
        "control_4_params": sp_c["n_trainable_params"],
        "sens_5_params": sp_s["n_trainable_params"],
        "a2_ctrl_draws": [[f"L{l}H{h}" for l, h in d] for d in cd],
        "elapsed_sec": round(time.time() - t0, 3),
    }), flush=True)


def mode_switchoff_allpos(args: argparse.Namespace) -> None:
    """Item 4 (~02:15 PT): Score a2_ko_suppressors_all400 (8h) ALL-POSITION on fresh unseen seed=20261226."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    verify_parent_shas()
    script_sha = base_mod.sha256_file(Path(__file__))
    device, dtype, env = cu_mod.setup_device_dtype("cuda:0", "bf16", args.cpu_threads)
    t0 = time.time()

    tok = AutoTokenizer.from_pretrained(base_mod.MODEL_ID, local_files_only=args.local_files_only)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    items = base_mod.generate_lookup_dataset(seed=SEED_SWITCHOFF_ALLPOS, n_per_cell=N_PER_CELL_SWITCHOFF)
    dig = cu_mod.prompts_sha256(items)
    tok_items, digit_id_list = base_mod.tokenize_and_locate(items, tok)
    cu_mod.enrich_tok_items(tok_items)
    n = len(tok_items)
    assert all(pad_id not in it["input_ids"] for it in tok_items)

    bench = load_eval_benchmarks(args)
    pack = load_frames_pack_ids(args.frames_pack)

    model = AutoModelForCausalLM.from_pretrained(
        base_mod.MODEL_ID, dtype=dtype, attn_implementation="sdpa", local_files_only=args.local_files_only
    ).to(device)
    model.eval()

    ctrl_draws, ctrl_pol = make_a2_ctrl_draws()
    all_h = sorted(set(A2_SUPPRESSORS_8) | {lh for d in ctrl_draws for lh in d})
    all_l = sorted({l for l, _ in all_h})

    # 1. Capture unsupervised set-mean over (a) lookup all-positions & t_read, AND (b) 256 ordinary-text train_local passages
    def _cap_means_lookup():
        s_tr = {lh: np.zeros(HEAD_DIM, dtype=np.float64) for lh in all_h}
        s_all = {lh: np.zeros(HEAD_DIM, dtype=np.float64) for lh in all_h}
        cnt_all = 0
        cur_lens: list[int] = []
        hks = []
        for li in all_l:
            hl = [h for ll, h in all_h if ll == li]
            def _mk(layer_i, hlist):
                def _hk(_m, inp):
                    x = inp[0].view(inp[0].size(0), inp[0].size(1), N_Q_HEADS, HEAD_DIM).float()
                    for j, L in enumerate(cur_lens):
                        for hh in hlist:
                            s_tr[(layer_i, hh)] += x[j, L - 1, hh].cpu().numpy().astype(np.float64)
                            s_all[(layer_i, hh)] += x[j, :L, hh].sum(dim=0).cpu().numpy().astype(np.float64)
                return _hk
            hks.append(model.model.layers[li].self_attn.o_proj.register_forward_pre_hook(_mk(li, hl)))
        order = sorted(range(n), key=lambda i: len(tok_items[i]["input_ids"]))
        try:
            with torch.inference_mode():
                for s0 in range(0, n, args.batch_size):
                    ix = order[s0 : s0 + args.batch_size]
                    cur_lens = [len(tok_items[g]["input_ids"]) for g in ix]
                    cnt_all += sum(cur_lens)
                    ml = max(cur_lens)
                    inp = torch.full((len(ix), ml), pad_id, dtype=torch.long, device=device)
                    att = torch.zeros((len(ix), ml), dtype=torch.long, device=device)
                    for j, g in enumerate(ix):
                        ids = tok_items[g]["input_ids"]
                        inp[j, : len(ids)] = torch.tensor(ids, dtype=torch.long, device=device)
                        att[j, : len(ids)] = 1
                    _ = model(input_ids=inp, attention_mask=att, use_cache=False)
        finally:
            for h in hks:
                h.remove()
        return (
            {lh: torch.from_numpy((s_tr[lh] / n).astype(np.float32)) for lh in all_h},
            {lh: torch.from_numpy((s_all[lh] / cnt_all).astype(np.float32)) for lh in all_h},
            cnt_all,
        )

    def _cap_means_ordtext(n_passages: int = 256):
        s_all = {lh: np.zeros(HEAD_DIM, dtype=np.float64) for lh in all_h}
        cnt_all = 0
        cur_lens: list[int] = []
        hks = []
        for li in all_l:
            hl = [h for ll, h in all_h if ll == li]
            def _mk(layer_i, hlist):
                def _hk(_m, inp):
                    x = inp[0].view(inp[0].size(0), inp[0].size(1), N_Q_HEADS, HEAD_DIM).float()
                    for j, L in enumerate(cur_lens):
                        for hh in hlist:
                            s_all[(layer_i, hh)] += x[j, :L, hh].sum(dim=0).cpu().numpy().astype(np.float64)
                return _hk
            hks.append(model.model.layers[li].self_attn.o_proj.register_forward_pre_hook(_mk(li, hl)))
        rng_m = np.random.default_rng(SEED_SWITCHOFF_ALLPOS + 7)
        picks = [int(pack["train_local"][int(i)]) for i in rng_m.choice(len(pack["train_local"]), size=n_passages, replace=False)]
        try:
            with torch.inference_mode():
                for s0 in range(0, len(picks), 8):
                    inp, att = make_kl_batch(pack, picks[s0 : s0 + 8], pad_id, device)
                    cur_lens = [int(x) for x in att.sum(dim=1).tolist()]
                    cnt_all += sum(cur_lens)
                    _ = model(input_ids=inp, attention_mask=att, use_cache=False)
        finally:
            for h in hks:
                h.remove()
        return {lh: torch.from_numpy((s_all[lh] / cnt_all).astype(np.float32)) for lh in all_h}, cnt_all

    m_lk_tr, m_lk_all, lk_toks = _cap_means_lookup()
    m_ord_all, ord_toks = _cap_means_ordtext(256)

    means_path = Path(args.ckpt_dir) / "a2_switchoff_means.pt"
    means_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"ord_text_allpos_means_fp32": m_ord_all, "lookup_allpos_means_fp32": m_lk_all, "ord_toks": ord_toks, "lk_toks": lk_toks}, means_path)
    means_sha = base_mod.sha256_file(means_path)

    # Sanity-check KV-cache parity for all-position hook!
    test_ids = torch.tensor([tok_items[0]["input_ids"][:24]], dtype=torch.long, device=device)
    with mean_ablate_o_proj(model, A2_SUPPRESSORS_8, m_ord_all, True, pad_id, device, dtype):
        with torch.inference_mode():
            lg_full = model(input_ids=test_ids, use_cache=False).logits[0, -1, :].float()
            out_pre = model(input_ids=test_ids[:, :-1], use_cache=True)
            lg_step = model(input_ids=test_ids[:, -1:], past_key_values=out_pre.past_key_values, use_cache=True).logits[0, -1, :].float()
            kv_diff = float((lg_full - lg_step).abs().max().item())
            assert kv_diff <= 0.50 and int(lg_full.argmax().item()) == int(lg_step.argmax().item()), f"KV-cache parity failed: {kv_diff}"
    print(f"[SWITCHOFF KV-CACHE PARITY PASS] max_abs_diff={kv_diff:.4f} (bf16) | ord_toks={ord_toks} lk_toks={lk_toks}", flush=True)

    arm_specs = [
        ("as_is", (), None, False, False, "untouched Qwen3-0.6B-Base (bf16)"),
        ("a2_tread_lkmean", A2_SUPPRESSORS_8, m_lk_tr, False, False, "a2 (8h) t_read lookup-mean (reference parity vs 20261220)"),
        ("a2_allpos_lkmean", A2_SUPPRESSORS_8, m_lk_all, True, True, "a2 (8h) ALL-POS lookup-mean (no answer position)"),
        ("a2_allpos_ordmean", A2_SUPPRESSORS_8, m_ord_all, True, True, "a2 (8h) ALL-POS ordinary-text mean (used in CODING CHECK)"),
        ("a2_allpos_zero", A2_SUPPRESSORS_8, None, True, True, "a2 (8h) ALL-POS zero-ablation"),
    ]
    for di, dh in enumerate(ctrl_draws):
        arm_specs.append((f"ctrl_allpos_ordmean_d{di}", dh, m_ord_all, True, True, f"Layer-matched 8h control draw {di}, ALL-POS ordinary-text mean"))

    base_wt2, _ = sync_mod._eval_wikitext2_nll(model, tok, bench["wt2_lines"])
    base_vlt, _ = sync_mod._eval_lm_nll_per_item(model, tok, bench["vault_texts"])
    print(f"  [BASE bf16 NLL] wt2={base_wt2:.5f} vault={base_vlt:.5f}", flush=True)

    arms_out = {}
    base_hits = None
    for ai, (anm, hds, mdict, allp, do_nll, desc) in enumerate(arm_specs):
        ts = time.time()
        if not hds:
            ev, vhit = eval_lookup_full(model, tok_items, digit_id_list, pad_id, device, batch_size=args.batch_size, base_hits=None, boot_seed=BOOT_SEED_SW, with_lens_and_aim=True)
            base_hits = vhit
            wt2, vlt = base_wt2, base_vlt
        else:
            with mean_ablate_o_proj(model, hds, mdict, allp, pad_id, device, dtype):
                ev, _ = eval_lookup_full(model, tok_items, digit_id_list, pad_id, device, batch_size=args.batch_size, base_hits=base_hits, boot_seed=BOOT_SEED_SW + ai * 200, with_lens_and_aim=(anm.startswith("a2_")))
                if do_nll:
                    wt2, vlt = sync_mod._eval_wikitext2_nll(model, tok, bench["wt2_lines"])[0], sync_mod._eval_lm_nll_per_item(model, tok, bench["vault_texts"])[0]
                else:
                    wt2 = vlt = None
        arms_out[anm] = {
            "description": desc,
            "heads": [f"L{l}H{h}" for l, h in hds],
            "all_positions": allp,
            "wt2_nll_bf16": round(wt2, 6) if wt2 is not None else None,
            "vault_nll_bf16": round(vlt, 6) if vlt is not None else None,
            "delta_wt2": round(wt2 - base_wt2, 6) if wt2 is not None else None,
            "delta_vault": round(vlt - base_vlt, 6) if vlt is not None else None,
            **ev,
            "elapsed_sec": round(time.time() - ts, 2),
        }
        py = ev["by_slice"]["python_assign_not_recent"]
        pr = ev["by_slice"]["prose_ledger_not_recent"]
        al = ev["by_slice"]["all_1280"]
        dstr = f" (d={py['delta_vocab_vs_base']['mean']:+.4f} {py['delta_vocab_vs_base']['ci975_bonf']})" if "delta_vocab_vs_base" in py else ""
        nstr = f" dWT2={wt2-base_wt2:+.4f} dVlt={vlt-base_vlt:+.4f}" if wt2 is not None and hds else ""
        print(f"  [SW {anm:<25}] all={al['vocab_top1']:.4f} py_nr={py['vocab_top1']:.4f}{dstr} prose={pr['vocab_top1']:.4f}{nstr} ({arms_out[anm]['elapsed_sec']:.1f}s)", flush=True)

    rep = {
        "status": "OK",
        "authority_ref": "Author Reply 2026-12-06 ~02:15 PT, Item 4 (a2_ko_suppressors_all400 ALL-POSITION check on fresh unseen seed=20261226)",
        "zero_text_stored": True,
        "script_sha256": script_sha,
        "dataset": {"name": "switchoff_allpos", "seed": SEED_SWITCHOFF_ALLPOS, "n": n, "prompts_sha256": dig},
        "means_file": {"filename": means_path.name, "sha256": means_sha, "ord_toks": ord_toks, "lk_toks": lk_toks},
        "kv_cache_parity_max_abs_diff_bf16": round(kv_diff, 5),
        "ctrl_pool_policy": {str(k): v for k, v in ctrl_pol.items()},
        "runtime_env": env,
        "arms": arms_out,
        "elapsed_sec": round(time.time() - t0, 2),
    }
    sha = cu_mod.check_privacy_and_write(rep, Path(args.out_json))
    print(f"[SWITCHOFF_ALLPOS DONE] elapsed={rep['elapsed_sec']:.1f}s | sha={sha[:12]}", flush=True)


def mode_lr_screen(args: argparse.Namespace) -> None:
    """Small LR screen strictly on TUNE seed=20261224 (N=400) + 128 dev_local KL passages; locks LRs before CONFIRM."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    verify_parent_shas()
    script_sha = base_mod.sha256_file(Path(__file__))
    device, dtype, env = cu_mod.setup_device_dtype("cuda:0", "bf16", args.cpu_threads)
    t0 = time.time()

    tok = AutoTokenizer.from_pretrained(base_mod.MODEL_ID, local_files_only=args.local_files_only)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    tr_items = base_mod.generate_lookup_dataset(seed=SEED_REPAIR_TRAIN, n_per_cell=N_PER_CELL_TRAIN)
    tu_items = base_mod.generate_lookup_dataset(seed=SEED_REPAIR_TUNE, n_per_cell=N_PER_CELL_TUNE)
    tr_tok, digit_id_list = base_mod.tokenize_and_locate(tr_items, tok)
    tu_tok, d2 = base_mod.tokenize_and_locate(tu_items, tok)
    assert d2 == digit_id_list
    cu_mod.enrich_tok_items(tr_tok)
    cu_mod.enrich_tok_items(tu_tok)
    pack = load_frames_pack_ids(args.frames_pack)

    ref = AutoModelForCausalLM.from_pretrained(base_mod.MODEL_ID, dtype=dtype, attn_implementation="sdpa", local_files_only=args.local_files_only).to(device)
    ref.eval()
    for p in ref.parameters():
        p.requires_grad_(False)
    base_sd_cpu = {k: v.detach().cpu().clone() for k, v in ref.state_dict().items()}

    stu = AutoModelForCausalLM.from_pretrained(base_mod.MODEL_ID, dtype=dtype, attn_implementation="sdpa", local_files_only=args.local_files_only).to(device)
    stu.eval()

    base_ev, _ = eval_lookup_full(stu, tu_tok, digit_id_list, pad_id, device, batch_size=args.batch_size, with_lens_and_aim=False)
    b_py = base_ev["by_slice"]["python_assign_not_recent"]["vocab_top1"]
    b_pr = base_ev["by_slice"]["prose_ledger_not_recent"]["vocab_top1"]
    b_al = base_ev["by_slice"]["all_1280"]["vocab_top1"]
    print(f"[TUNE BASE seed={SEED_REPAIR_TUNE} N=400] all={b_al:.4f} py_nr={b_py:.4f} prose_nr={b_pr:.4f}", flush=True)

    grid_out: dict[str, list[dict[str, Any]]] = {}
    locked_lr: dict[str, float] = {}
    first_parity = True
    for lk in ("AIM", "TASK", "AIM+TASK"):
        rows = []
        for lr in LR_GRID:
            tr_info = train_one_arm(
                stu, ref, base_sd_cpu, tr_tok, digit_id_list, pack, pad_id, device,
                heads=PRIMARY_4_HEADS, loss_kind=lk, lr=lr, steps=SCREEN_STEPS, warmup=SCREEN_WARMUP,
                seed=101, base_tag="step0", save_delta_path=None, verify_aim_parity=(first_parity and "AIM" in lk),
            )
            if "AIM" in lk:
                first_parity = False
            ev, _ = eval_lookup_full(stu, tu_tok, digit_id_list, pad_id, device, batch_size=args.batch_size, with_lens_and_aim=False)
            dkl = eval_dev_kl(stu, ref, pack, pad_id, device, n_rows=128)
            py_a = ev["by_slice"]["python_assign_not_recent"]["vocab_top1"]
            pr_a = ev["by_slice"]["prose_ledger_not_recent"]["vocab_top1"]
            kv_a = ev["by_slice"]["kv_log_not_recent"]["vocab_top1"]
            tb_a = ev["by_slice"]["table_rows_not_recent"]["vocab_top1"]
            al_a = ev["by_slice"]["all_1280"]["vocab_top1"]
            pass_gate = bool((dkl <= SCREEN_DEV_KL_MAX) and (pr_a >= b_pr + GATE_PROSE_DROP_MAX - 1e-12))
            row = {
                "loss_kind": lk, "lr": lr, "steps": SCREEN_STEPS,
                "tune_all400": al_a, "tune_py_nr": py_a, "tune_prose_nr": pr_a, "tune_kv_nr": kv_a, "tune_tbl_nr": tb_a,
                "dev_kl_128": round(dkl, 6), "pass_screen_gate": pass_gate,
                "final_step_metrics": tr_info["final_step_metrics"],
                "aim_parity_max_abs_diff": tr_info["aim_parity_max_abs_diff"],
                "train_elapsed_sec": tr_info["train_elapsed_sec"],
            }
            rows.append(row)
            print(f"  [SCREEN {lk:<8} lr={lr:.0e}] all={al_a:.4f} py={py_a:.4f} pr={pr_a:.4f} kv={kv_a:.4f} tbl={tb_a:.4f} dev_kl={dkl:.5f} ok={pass_gate} ({tr_info['train_elapsed_sec']:.1f}s)", flush=True)
        grid_out[lk] = rows
        ok_rows = [r for r in rows if r["pass_screen_gate"]]
        if ok_rows:
            pick = max(ok_rows, key=lambda r: (r["tune_py_nr"], r["tune_all400"], -r["dev_kl_128"]))
        else:
            pr_ok = [r for r in rows if r["tune_prose_nr"] >= b_pr + GATE_PROSE_DROP_MAX - 1e-12]
            pick = min(pr_ok if pr_ok else rows, key=lambda r: r["dev_kl_128"])
        locked_lr[lk] = float(pick["lr"])
        print(f"  -> LOCKED {lk}: lr={pick['lr']:.0e} (py={pick['tune_py_nr']:.4f} all={pick['tune_all400']:.4f} dev_kl={pick['dev_kl_128']:.5f})", flush=True)

    locked_lr["CONTROL"] = locked_lr["TASK"]
    rep = {
        "status": "OK",
        "authority_ref": "Author Reply 2026-12-06 ~01:50 PT & ~02:15 PT (LR screen strictly on TUNE 20261224; CONFIRM 20261225 untouched)",
        "zero_text_stored": True,
        "script_sha256": script_sha,
        "tune_dataset": {"seed": SEED_REPAIR_TUNE, "n": len(tu_tok), "prompts_sha256": cu_mod.prompts_sha256(tu_items)},
        "train_dataset": {"seed": SEED_REPAIR_TRAIN, "n": len(tr_tok), "prompts_sha256": cu_mod.prompts_sha256(tr_items)},
        "base_tune": {"all400": b_al, "py_nr": b_py, "prose_nr": b_pr},
        "selection_rule": f"Among dev_kl_128 <= {SCREEN_DEV_KL_MAX} & prose_nr >= base - 0.03, maximize tune_py_nr (tie: tune_all400, -dev_kl).",
        "locked_lr": locked_lr,
        "grid_results": grid_out,
        "runtime_env": env,
        "elapsed_sec": round(time.time() - t0, 2),
    }
    sha = cu_mod.check_privacy_and_write(rep, Path(args.out_json))
    print(f"[LR_SCREEN DONE] locked={locked_lr} | elapsed={rep['elapsed_sec']:.1f}s | sha={sha[:12]}", flush=True)


def mode_train_confirm_1seed(args: argparse.Namespace) -> None:
    """Train 4 primary arms (AIM, TASK, AIM+TASK, CONTROL) s101 + sens (+L19H3) + desc (b_prime s101); confirm ONCE on 20261225."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    verify_parent_shas()
    script_sha = base_mod.sha256_file(Path(__file__))
    lr_p = Path(args.locked_lr_json)
    lr_j = json.load(lr_p.open("r", encoding="utf-8"))
    lr_sha = base_mod.sha256_file(lr_p)
    locked_lr = lr_j["locked_lr"]

    device, dtype, env = cu_mod.setup_device_dtype("cuda:0", "bf16", args.cpu_threads)
    t0 = time.time()
    ckpt_dir = Path(args.ckpt_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    tok = AutoTokenizer.from_pretrained(base_mod.MODEL_ID, local_files_only=args.local_files_only)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    tr_items = base_mod.generate_lookup_dataset(seed=SEED_REPAIR_TRAIN, n_per_cell=N_PER_CELL_TRAIN)
    cf_items = base_mod.generate_lookup_dataset(seed=SEED_REPAIR_CONFIRM, n_per_cell=N_PER_CELL_CONFIRM)
    tr_tok, digit_id_list = base_mod.tokenize_and_locate(tr_items, tok)
    cf_tok, d2 = base_mod.tokenize_and_locate(cf_items, tok)
    assert d2 == digit_id_list
    cu_mod.enrich_tok_items(tr_tok)
    cu_mod.enrich_tok_items(cf_tok)
    pack = load_frames_pack_ids(args.frames_pack)
    bench = load_eval_benchmarks(args)

    ref = AutoModelForCausalLM.from_pretrained(base_mod.MODEL_ID, dtype=dtype, attn_implementation="sdpa", local_files_only=args.local_files_only).to(device)
    ref.eval()
    for p in ref.parameters():
        p.requires_grad_(False)
    base_sd_cpu = {k: v.detach().cpu().clone() for k, v in ref.state_dict().items()}

    stu = AutoModelForCausalLM.from_pretrained(base_mod.MODEL_ID, dtype=dtype, attn_implementation="sdpa", local_files_only=args.local_files_only).to(device)
    stu.eval()

    # Untouched step-0 baseline on CONFIRM 20261225 + Step B bf16 WT2 & vault
    base_ev, base_hits = eval_lookup_full(stu, cf_tok, digit_id_list, pad_id, device, batch_size=args.batch_size, with_lens_and_aim=True, boot_seed=BOOT_SEED_CF)
    base_wt2, _ = sync_mod._eval_wikitext2_nll(stu, tok, bench["wt2_lines"])
    base_vlt, _ = sync_mod._eval_lm_nll_per_item(stu, tok, bench["vault_texts"])
    b_pr = base_ev["by_slice"]["prose_ledger_not_recent"]["vocab_top1"]
    b_py = base_ev["by_slice"]["python_assign_not_recent"]["vocab_top1"]
    b_al = base_ev["by_slice"]["all_1280"]["vocab_top1"]
    print(f"[CONFIRM BASE seed={SEED_REPAIR_CONFIRM} N=1280] all={b_al:.4f} py_nr={b_py:.4f} prose={b_pr:.4f} | wt2={base_wt2:.5f} vault={base_vlt:.5f}", flush=True)

    arms_out: dict[str, Any] = {
        "untouched_step0": {
            "wt2_nll_bf16": round(base_wt2, 6),
            "vault_nll_bf16": round(base_vlt, 6),
            **base_ev,
        }
    }

    def _run_and_eval(anm: str, hds: tuple[tuple[int, int], ...], lk: str, lr_v: float, init_sd: dict[str, Any], btag: str, cmp_wt2: float, cmp_vlt: float, cmp_hits: np.ndarray, cmp_pr: float, seed_off: int):
        dp = ckpt_dir / f"delta_{anm}.pt"
        tr_meta = train_one_arm(
            stu, ref, init_sd, tr_tok, digit_id_list, pack, pad_id, device,
            heads=hds, loss_kind=lk, lr=lr_v, steps=FULL_STEPS, warmup=FULL_WARMUP,
            seed=101, base_tag=btag, save_delta_path=dp, verify_aim_parity=False,
        )
        ev, _ = eval_lookup_full(stu, cf_tok, digit_id_list, pad_id, device, batch_size=args.batch_size, base_hits=cmp_hits, boot_seed=BOOT_SEED_CF + seed_off, with_lens_and_aim=True)
        wt2, _ = sync_mod._eval_wikitext2_nll(stu, tok, bench["wt2_lines"])
        vlt, _ = sync_mod._eval_lm_nll_per_item(stu, tok, bench["vault_texts"])
        py_r = ev["by_slice"]["python_assign_not_recent"]
        pr_r = ev["by_slice"]["prose_ledger_not_recent"]
        al_r = ev["by_slice"]["all_1280"]
        kv_r = ev["by_slice"]["kv_log_not_recent"]
        tb_r = ev["by_slice"]["table_rows_not_recent"]
        rd = decide_retrain_reading(
            py_lift=py_r["delta_vocab_vs_base"]["mean"],
            py_ci975_lo=py_r["delta_vocab_vs_base"]["ci975_bonf"][0],
            prose_delta=pr_r["vocab_top1"] - cmp_pr,
            d_wt2=wt2 - cmp_wt2,
            d_vault=vlt - cmp_vlt,
        )
        rec = {
            "train_meta": tr_meta,
            "wt2_nll_bf16": round(wt2, 6),
            "vault_nll_bf16": round(vlt, 6),
            "delta_wt2_vs_step0": round(wt2 - base_wt2, 6),
            "delta_vault_vs_step0": round(vlt - base_vlt, 6),
            "delta_wt2_vs_init": round(wt2 - cmp_wt2, 6),
            "delta_vault_vs_init": round(vlt - cmp_vlt, 6),
            "preregistered_reading": rd,
            **ev,
        }
        arms_out[anm] = rec
        aim_py = ev["chooser_attention"]["python_assign_not_recent"]
        print(
            f"  [ARM {anm:<22}] {rd['verdict']:<17} | all={al_r['vocab_top1']:.4f} py={py_r['vocab_top1']:.4f} "
            f"(d={py_r['delta_vocab_vs_base']['mean']:+.4f} {py_r['delta_vocab_vs_base']['ci975_bonf']}) "
            f"kv={kv_r['vocab_top1']:.4f} tbl={tb_r['vocab_top1']:.4f} pr={pr_r['vocab_top1']:.4f} | "
            f"dWT2={wt2-cmp_wt2:+.5f} dVlt={vlt-cmp_vlt:+.5f} | "
            f"aim(L) H5={aim_py['L19H5']['p_latest']:.2f} H4={aim_py['L19H4']['p_latest']:.2f} H14={aim_py['L20H14']['p_latest']:.2f} H8={aim_py['L21H8']['p_latest']:.2f} ({tr_meta['train_elapsed_sec']:.1f}s)",
            flush=True,
        )
        return rec

    primary_specs = [
        ("AIM_s101", PRIMARY_4_HEADS, "AIM", float(locked_lr["AIM"])),
        ("TASK_s101", PRIMARY_4_HEADS, "TASK", float(locked_lr["TASK"])),
        ("AIM_TASK_s101", PRIMARY_4_HEADS, "AIM+TASK", float(locked_lr["AIM+TASK"])),
        ("CONTROL_s101", CONTROL_4_HEADS, "TASK", float(locked_lr["CONTROL"])),
    ]
    for idx_a, (anm, hds, lk, lrv) in enumerate(primary_specs, start=1):
        _run_and_eval(anm, hds, lk, lrv, base_sd_cpu, "step0", base_wt2, base_vlt, base_hits, b_pr, idx_a * 300)

    # Deterministically select best arm among {AIM, TASK, AIM+TASK}
    cand_names = [("AIM_s101", "AIM"), ("TASK_s101", "TASK"), ("AIM_TASK_s101", "AIM+TASK")]
    gate_ok = [(nm, lk) for nm, lk in cand_names if arms_out[nm]["preregistered_reading"]["all_gates_pass"]]
    pool = gate_ok if gate_ok else cand_names
    best_nm, best_lk = max(
        pool,
        key=lambda x: (
            arms_out[x[0]]["by_slice"]["python_assign_not_recent"]["delta_vocab_vs_base"]["mean"],
            arms_out[x[0]]["by_slice"]["all_1280"]["delta_vocab_vs_base"]["mean"],
        ),
    )
    best_lr = float(locked_lr[best_lk])
    print(f"[BEST 1-SEED ARM] {best_nm} (loss={best_lk}, lr={best_lr:.0e}, verdict={arms_out[best_nm]['preregistered_reading']['verdict']})", flush=True)

    # Item 3 (~02:25 PT): S2 = L19 KV2 alone (393,216 weights) with best arm's loss & locked LR
    _run_and_eval("S2_L19_KV2_s101", S2_2_HEADS, best_lk, best_lr, base_sd_cpu, "step0", base_wt2, base_vlt, base_hits, b_pr, 1350)

    # Item 3 sensitivity arm: S4 + L19H3 (5 heads, 1,179,648 weights) with best arm's loss & locked LR
    _run_and_eval("SENS_plus_L19H3_s101", SENS_5_HEADS, best_lk, best_lr, base_sd_cpu, "step0", base_wt2, base_vlt, base_hits, b_pr, 1500)

    # Item 3 descriptive add-on: best arm once on b_prime_s101
    if args.bprime_s101_ckpt:
        bp_p = Path(args.bprime_s101_ckpt)
        bp_sd = torch.load(bp_p, map_location="cpu", weights_only=True)
        stu.load_state_dict(bp_sd, strict=True)
        bp_ev, bp_hits = eval_lookup_full(stu, cf_tok, digit_id_list, pad_id, device, batch_size=args.batch_size, base_hits=base_hits, boot_seed=BOOT_SEED_CF + 1800, with_lens_and_aim=True)
        bp_wt2, _ = sync_mod._eval_wikitext2_nll(stu, tok, bench["wt2_lines"])
        bp_vlt, _ = sync_mod._eval_lm_nll_per_item(stu, tok, bench["vault_texts"])
        bp_pr = bp_ev["by_slice"]["prose_ledger_not_recent"]["vocab_top1"]
        arms_out["b_prime_s101_init_desc"] = {
            "ckpt_sha256": base_mod.sha256_file(bp_p),
            "wt2_nll_bf16": round(bp_wt2, 6),
            "vault_nll_bf16": round(bp_vlt, 6),
            "delta_wt2_vs_step0": round(bp_wt2 - base_wt2, 6),
            "delta_vault_vs_step0": round(bp_vlt - base_vlt, 6),
            **bp_ev,
        }
        print(f"  [INIT b_prime_s101        ] all={bp_ev['by_slice']['all_1280']['vocab_top1']:.4f} py={bp_ev['by_slice']['python_assign_not_recent']['vocab_top1']:.4f} pr={bp_pr:.4f} | wt2={bp_wt2:.5f} vault={bp_vlt:.5f}", flush=True)
        _run_and_eval("DESC_best_on_bprime_s101", PRIMARY_4_HEADS, best_lk, best_lr, bp_sd, "b_prime_s101", bp_wt2, bp_vlt, bp_hits, bp_pr, 2100)
        del bp_sd

    rep = {
        "status": "OK",
        "authority_ref": "Author Reply 2026-12-06 ~01:50 PT Item 4 & ~02:15 PT Item 3 (1-seed 4-arm CHOOSER RETRAIN + L19H3 sens + b_prime s101 add-on)",
        "zero_text_stored": True,
        "script_sha256": script_sha,
        "locked_lr_json_sha256": lr_sha,
        "locked_lr": locked_lr,
        "best_arm_1seed": {"arm_key": best_nm, "loss_kind": best_lk, "lr": best_lr, "reading": arms_out[best_nm]["preregistered_reading"]},
        "datasets": {
            "train": {"seed": SEED_REPAIR_TRAIN, "n": len(tr_tok), "prompts_sha256": cu_mod.prompts_sha256(tr_items)},
            "confirm": {"seed": SEED_REPAIR_CONFIRM, "n": len(cf_tok), "prompts_sha256": cu_mod.prompts_sha256(cf_items)},
        },
        "hyperparams": {"steps": FULL_STEPS, "warmup": FULL_WARMUP, "lookup_eff_bs": LOOKUP_MB * GRAD_ACCUM, "kl_eff_bs": KL_MB * GRAD_ACCUM, "lambda_kl": LAMBDA_KL, "kl_top_k": KL_TOP_K, "weight_decay": WEIGHT_DECAY, "grad_clip": GRAD_CLIP},
        "runtime_env": env,
        "arms": arms_out,
        "elapsed_sec": round(time.time() - t0, 2),
    }
    sha = cu_mod.check_privacy_and_write(rep, Path(args.out_json))
    print(f"[TRAIN_CONFIRM_1SEED DONE] best={best_nm} ({arms_out[best_nm]['preregistered_reading']['verdict']}) | elapsed={rep['elapsed_sec']:.1f}s | sha={sha[:12]}", flush=True)


def mode_train_confirm_3seed(args: argparse.Namespace) -> None:
    """Train s102 & s103 for best arm (and CONTROL s102, s103) and compute 3-seed clustered 97.5% CIs on 20261225."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    verify_parent_shas()
    script_sha = base_mod.sha256_file(Path(__file__))
    r1_p = Path(args.confirm1_json)
    r1 = json.load(r1_p.open("r", encoding="utf-8"))
    best_lk = r1["best_arm_1seed"]["loss_kind"]
    best_lr = float(r1["best_arm_1seed"]["lr"])
    best_prefix = r1["best_arm_1seed"]["arm_key"].replace("_s101", "")
    ctrl_lr = float(r1["locked_lr"]["CONTROL"])

    device, dtype, env = cu_mod.setup_device_dtype("cuda:0", "bf16", args.cpu_threads)
    t0 = time.time()
    ckpt_dir = Path(args.ckpt_dir)

    tok = AutoTokenizer.from_pretrained(base_mod.MODEL_ID, local_files_only=args.local_files_only)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    tr_items = base_mod.generate_lookup_dataset(seed=SEED_REPAIR_TRAIN, n_per_cell=N_PER_CELL_TRAIN)
    cf_items = base_mod.generate_lookup_dataset(seed=SEED_REPAIR_CONFIRM, n_per_cell=N_PER_CELL_CONFIRM)
    tr_tok, digit_id_list = base_mod.tokenize_and_locate(tr_items, tok)
    cf_tok, _ = base_mod.tokenize_and_locate(cf_items, tok)
    cu_mod.enrich_tok_items(tr_tok)
    cu_mod.enrich_tok_items(cf_tok)
    pack = load_frames_pack_ids(args.frames_pack)
    bench = load_eval_benchmarks(args)

    ref = AutoModelForCausalLM.from_pretrained(base_mod.MODEL_ID, dtype=dtype, attn_implementation="sdpa", local_files_only=args.local_files_only).to(device)
    ref.eval()
    for p in ref.parameters():
        p.requires_grad_(False)
    base_sd_cpu = {k: v.detach().cpu().clone() for k, v in ref.state_dict().items()}
    stu = AutoModelForCausalLM.from_pretrained(base_mod.MODEL_ID, dtype=dtype, attn_implementation="sdpa", local_files_only=args.local_files_only).to(device)
    stu.eval()

    _, base_hits = eval_lookup_full(stu, cf_tok, digit_id_list, pad_id, device, batch_size=args.batch_size, with_lens_and_aim=False)
    base_wt2, _ = sync_mod._eval_wikitext2_nll(stu, tok, bench["wt2_lines"])
    base_vlt, _ = sync_mod._eval_lm_nll_per_item(stu, tok, bench["vault_texts"])

    per_seed: dict[str, Any] = {}
    hits_map: dict[tuple[str, int], np.ndarray] = {}
    wt2_map: dict[tuple[str, int], float] = {}
    vlt_map: dict[tuple[str, int], float] = {}

    for grp, hds, lk, lrv, pref in [
        ("best", PRIMARY_4_HEADS, best_lk, best_lr, best_prefix),
        ("control", CONTROL_4_HEADS, "TASK", ctrl_lr, "CONTROL"),
    ]:
        for sd in (101, 102, 103):
            anm = f"{pref}_s{sd}"
            dp = ckpt_dir / f"delta_{anm}.pt"
            if sd == 101 and dp.exists():
                apply_saved_delta(stu, base_sd_cpu, dp)
                tr_m = r1["arms"][anm]["train_meta"]
            else:
                tr_m = train_one_arm(
                    stu, ref, base_sd_cpu, tr_tok, digit_id_list, pack, pad_id, device,
                    heads=hds, loss_kind=lk, lr=lrv, steps=FULL_STEPS, warmup=FULL_WARMUP,
                    seed=sd, base_tag="step0", save_delta_path=dp,
                )
            ev, vh = eval_lookup_full(stu, cf_tok, digit_id_list, pad_id, device, batch_size=args.batch_size, base_hits=base_hits, boot_seed=BOOT_SEED_CF + sd * 10 + (0 if grp == "best" else 5000), with_lens_and_aim=(grp == "best"))
            wt2, _ = sync_mod._eval_wikitext2_nll(stu, tok, bench["wt2_lines"])
            vlt, _ = sync_mod._eval_lm_nll_per_item(stu, tok, bench["vault_texts"])
            hits_map[(grp, sd)] = vh
            wt2_map[(grp, sd)] = wt2
            vlt_map[(grp, sd)] = vlt
            per_seed[anm] = {"train_meta": tr_m, "wt2_nll_bf16": round(wt2, 6), "vault_nll_bf16": round(vlt, 6), "delta_wt2": round(wt2 - base_wt2, 6), "delta_vault": round(vlt - base_vlt, 6), **ev}
            print(f"  [3SEED {anm:<18}] all={ev['by_slice']['all_1280']['vocab_top1']:.4f} py={ev['by_slice']['python_assign_not_recent']['vocab_top1']:.4f} pr={ev['by_slice']['prose_ledger_not_recent']['vocab_top1']:.4f} dWT2={wt2-base_wt2:+.5f} dVlt={vlt-base_vlt:+.5f}", flush=True)

    slices = lwm_mod.build_standard_slices(cf_tok)
    pooled = {}
    for sn, m in slices:
        bh = base_hits[m]
        mb = np.mean([hits_map[("best", s)][m] for s in (101, 102, 103)], axis=0)
        mc = np.mean([hits_map[("control", s)][m] for s in (101, 102, 103)], axis=0)
        per_s_b = [round(float((hits_map[("best", s)][m] - bh).mean()), 6) for s in (101, 102, 103)]
        per_s_c = [round(float((hits_map[("control", s)][m] - bh).mean()), 6) for s in (101, 102, 103)]
        pooled[sn] = {
            "n": int(m.sum()),
            "base": round(float(bh.mean()), 6),
            "best_3seed_mean": round(float(mb.mean()), 6),
            "control_3seed_mean": round(float(mc.mean()), 6),
            "best_minus_base_clustered": p3_mod.boot_ci_975(mb - bh, seed=BOOT_SEED_CF + 9001),
            "control_minus_base_clustered": p3_mod.boot_ci_975(mc - bh, seed=BOOT_SEED_CF + 9002),
            "best_minus_control_clustered": p3_mod.boot_ci_975(mb - mc, seed=BOOT_SEED_CF + 9003),
            "per_seed_best_delta": per_s_b,
            "per_seed_control_delta": per_s_c,
        }

    mean_d_wt2 = float(np.mean([wt2_map[("best", s)] - base_wt2 for s in (101, 102, 103)]))
    mean_d_vlt = float(np.mean([vlt_map[("best", s)] - base_vlt for s in (101, 102, 103)]))
    rd3 = decide_retrain_reading(
        py_lift=pooled["python_assign_not_recent"]["best_minus_base_clustered"]["mean"],
        py_ci975_lo=pooled["python_assign_not_recent"]["best_minus_base_clustered"]["ci975_bonf"][0],
        prose_delta=pooled["prose_ledger_not_recent"]["best_minus_base_clustered"]["mean"],
        d_wt2=mean_d_wt2,
        d_vault=mean_d_vlt,
    )
    rep = {
        "status": "OK",
        "authority_ref": "Author Reply 2026-12-06 ~01:50 PT Item 4 & ~02:15 PT Item 3 (3-seed pooled confirmation of best arm + control)",
        "zero_text_stored": True,
        "script_sha256": script_sha,
        "source_1seed_sha256": base_mod.sha256_file(r1_p),
        "best_arm": {"prefix": best_prefix, "loss_kind": best_lk, "lr": best_lr},
        "base_nll_bf16": {"wt2": round(base_wt2, 6), "vault": round(base_vlt, 6)},
        "best_3seed_mean_delta_nll": {"wt2": round(mean_d_wt2, 6), "vault": round(mean_d_vlt, 6)},
        "control_3seed_mean_delta_nll": {
            "wt2": round(float(np.mean([wt2_map[("control", s)] - base_wt2 for s in (101, 102, 103)])), 6),
            "vault": round(float(np.mean([vlt_map[("control", s)] - base_vlt for s in (101, 102, 103)])), 6),
        },
        "preregistered_3seed_reading": rd3,
        "pooled_3seed_by_slice": pooled,
        "per_seed_arms": per_seed,
        "runtime_env": env,
        "elapsed_sec": round(time.time() - t0, 2),
    }
    sha = cu_mod.check_privacy_and_write(rep, Path(args.out_json))
    pyp = pooled["python_assign_not_recent"]["best_minus_base_clustered"]
    print(f"[3SEED DONE] verdict={rd3['verdict']} | py_nr={pyp['mean']:+.4f} {pyp['ci975_bonf']} | prose={pooled['prose_ledger_not_recent']['best_minus_base_clustered']['mean']:+.4f} | dWT2={mean_d_wt2:+.5f} dVlt={mean_d_vlt:+.5f} | sha={sha[:12]}", flush=True)


def mode_coding_check(args: argparse.Namespace) -> None:
    """Item 5 (~01:50 PT) & Item 4 (~02:15 PT): HumanEval (164) & MBPP (427) greedy + WT2 & vault NLL."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    verify_parent_shas()
    script_sha = base_mod.sha256_file(Path(__file__))
    device, dtype, env = cu_mod.setup_device_dtype("cuda:0", "bf16", args.cpu_threads)
    t0 = time.time()
    ckpt_dir = Path(args.ckpt_dir)

    r1 = json.load(Path(args.confirm1_json).open("r", encoding="utf-8"))
    best_prefix = r1["best_arm_1seed"]["arm_key"].replace("_s101", "")
    bench = load_eval_benchmarks(args)
    assert bench["humaneval_rows"] and bench["mbpp_rows"], "Must pass --humaneval-json and --mbpp-json"

    tok = AutoTokenizer.from_pretrained(base_mod.MODEL_ID, local_files_only=args.local_files_only)
    model = AutoModelForCausalLM.from_pretrained(
        base_mod.MODEL_ID, dtype=dtype, attn_implementation="sdpa", local_files_only=args.local_files_only
    ).to(device)
    model.eval()
    base_sd_cpu = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    means_p = ckpt_dir / "a2_switchoff_means.pt"
    ord_means = torch.load(means_p, map_location="cpu", weights_only=True)["ord_text_allpos_means_fp32"] if means_p.exists() else None
    a2_ctrls, _ = make_a2_ctrl_draws()

    def _score_current(label: str):
        ts = time.time()
        cr = sync_mod._eval_humaneval_mbpp(model, tok, bench["humaneval_rows"], bench["mbpp_rows"], batch_size=args.gen_batch_size)
        wt2, _ = sync_mod._eval_wikitext2_nll(model, tok, bench["wt2_lines"])
        vlt, _ = sync_mod._eval_lm_nll_per_item(model, tok, bench["vault_texts"])
        he_h = cr["humaneval"].pop("_hits").astype(np.float64)
        mb_h = cr["mbpp_sanitized"].pop("_hits").astype(np.float64)
        dt = time.time() - ts
        print(f"  [CODE {label:<28}] HE={he_h.mean():.5f} ({int(he_h.sum())}/{len(he_h)}) | MBPP={mb_h.mean():.5f} ({int(mb_h.sum())}/{len(mb_h)}) | wt2={wt2:.5f} vault={vlt:.5f} ({dt:.1f}s)", flush=True)
        return {"he_hits": he_h, "mb_hits": mb_h, "wt2": wt2, "vault": vlt, "elapsed_sec": round(dt, 2)}

    def _pair(h_arm: np.ndarray, h_ref: np.ndarray, seed: int) -> dict[str, Any]:
        n10 = int(((h_arm == 1) & (h_ref == 0)).sum())
        n01 = int(((h_arm == 0) & (h_ref == 1)).sum())
        bc = p3_mod.boot_ci_975(h_arm - h_ref, seed=seed)
        return {
            "arm_rate": round(float(h_arm.mean()), 6),
            "ref_rate": round(float(h_ref.mean()), 6),
            "arm_pass": int(h_arm.sum()),
            "ref_pass": int(h_ref.sum()),
            "n": int(len(h_arm)),
            "win": n10,
            "loss": n01,
            "mcnemar_p": round(float(cu_mod.exact_mcnemar_p(n10, n01)), 8),
            "delta_boot": bc,
        }

    raw: dict[str, dict[str, Any]] = {}
    meta_a: dict[str, Any] = {}
    raw["untouched_step0"] = _score_current("untouched_step0")
    b_he, b_mb, b_w, b_v = raw["untouched_step0"]["he_hits"], raw["untouched_step0"]["mb_hits"], raw["untouched_step0"]["wt2"], raw["untouched_step0"]["vault"]

    # Score best arm seeds (all present delta files s101..s103) + control seeds
    best_seeds_done = []
    ctrl_seeds_done = []
    for sd in (101, 102, 103):
        dp = ckpt_dir / f"delta_{best_prefix}_s{sd}.pt"
        if dp.exists():
            nm = f"{best_prefix}_s{sd}"
            meta_a[nm] = apply_saved_delta(model, base_sd_cpu, dp)
            raw[nm] = _score_current(nm)
            best_seeds_done.append(sd)
        dc = ckpt_dir / f"delta_CONTROL_s{sd}.pt"
        if dc.exists():
            nm = f"CONTROL_s{sd}"
            meta_a[nm] = apply_saved_delta(model, base_sd_cpu, dc)
            raw[nm] = _score_current(nm)
            ctrl_seeds_done.append(sd)

    if args.include_addons:
        ds2 = ckpt_dir / "delta_S2_L19_KV2_s101.pt"
        if ds2.exists():
            meta_a["S2_L19_KV2_s101"] = apply_saved_delta(model, base_sd_cpu, ds2)
            raw["S2_L19_KV2_s101"] = _score_current("S2_L19_KV2_s101")
        ds5 = ckpt_dir / "delta_SENS_plus_L19H3_s101.pt"
        if ds5.exists():
            meta_a["SENS_plus_L19H3_s101"] = apply_saved_delta(model, base_sd_cpu, ds5)
            raw["SENS_plus_L19H3_s101"] = _score_current("SENS_plus_L19H3_s101")
        if args.bprime_s101_ckpt and (ckpt_dir / "delta_DESC_best_on_bprime_s101.pt").exists():
            bp_sd = torch.load(Path(args.bprime_s101_ckpt), map_location="cpu", weights_only=True)
            model.load_state_dict(bp_sd, strict=True)
            raw["b_prime_s101_init"] = _score_current("b_prime_s101_init")
            meta_a["DESC_best_on_bprime_s101"] = apply_saved_delta(model, bp_sd, ckpt_dir / "delta_DESC_best_on_bprime_s101.pt")
            raw["DESC_best_on_bprime_s101"] = _score_current("DESC_best_on_bprime_s101")
            del bp_sd

    # Restore step0 & score 3(a) side arm: a2_ko_suppressors_all400 (8h) + 3 layer-matched random 8h controls!
    model.load_state_dict(base_sd_cpu, strict=True)
    if ord_means is not None:
        with mean_ablate_o_proj(model, A2_SUPPRESSORS_8, ord_means, True, None, device, dtype):
            raw["side_a2_8h_allpos"] = _score_current("side_a2_8h_allpos")
            meta_a["side_a2_8h_allpos"] = {"heads": [f"L{l}H{h}" for l, h in A2_SUPPRESSORS_8], "means_sha256": base_mod.sha256_file(means_p)}
        for di, dh in enumerate(a2_ctrls):
            with mean_ablate_o_proj(model, dh, ord_means, True, None, device, dtype):
                nm = f"side_a2_ctrl_d{di}"
                raw[nm] = _score_current(nm)
                meta_a[nm] = {"heads": [f"L{l}H{h}" for l, h in dh]}

    arms_tbl = {}
    for ai, (nm, rv) in enumerate(raw.items()):
        e = {
            "meta": meta_a.get(nm, {}),
            "humaneval_pass_at_1": round(float(rv["he_hits"].mean()), 6),
            "humaneval_pass_count": int(rv["he_hits"].sum()),
            "mbpp_pass_at_1": round(float(rv["mb_hits"].mean()), 6),
            "mbpp_pass_count": int(rv["mb_hits"].sum()),
            "wt2_nll_bf16": round(float(rv["wt2"]), 6),
            "vault_nll_bf16": round(float(rv["vault"]), 6),
            "delta_wt2_vs_untouched": round(float(rv["wt2"] - b_w), 6),
            "delta_vault_vs_untouched": round(float(rv["vault"] - b_v), 6),
            "gate_wt2_le_pos005": bool(rv["wt2"] - b_w <= GATE_WT2_MAX + 1e-12),
            "gate_vault_le_pos002": bool(rv["vault"] - b_v <= GATE_VAULT_MAX + 1e-12),
            "elapsed_sec": rv["elapsed_sec"],
        }
        if nm != "untouched_step0":
            e["humaneval_vs_untouched"] = _pair(rv["he_hits"], b_he, BOOT_SEED_CD + ai * 20)
            e["mbpp_vs_untouched"] = _pair(rv["mb_hits"], b_mb, BOOT_SEED_CD + ai * 20 + 5)
            ci_he = e["humaneval_vs_untouched"]["delta_boot"]["ci975_bonf"]
            e["coding_reading"] = decide_coding_reading(ci_he[0], ci_he[1])
        arms_tbl[nm] = e

    # Pooled clustered contrasts if multiple seeds available
    pooled_code: dict[str, Any] = {}
    if best_seeds_done:
        he_b_m = np.mean([raw[f"{best_prefix}_s{s}"]["he_hits"] for s in best_seeds_done], axis=0)
        mb_b_m = np.mean([raw[f"{best_prefix}_s{s}"]["mb_hits"] for s in best_seeds_done], axis=0)
        he_ci = p3_mod.boot_ci_975(he_b_m - b_he, seed=BOOT_SEED_CD + 7001)
        mb_ci = p3_mod.boot_ci_975(mb_b_m - b_mb, seed=BOOT_SEED_CD + 7002)
        pooled_code["repaired_best_vs_untouched"] = {
            "seeds": best_seeds_done,
            "humaneval_mean": round(float(he_b_m.mean()), 6),
            "humaneval_delta_clustered": he_ci,
            "humaneval_reading": decide_coding_reading(he_ci["ci975_bonf"][0], he_ci["ci975_bonf"][1]),
            "mbpp_mean": round(float(mb_b_m.mean()), 6),
            "mbpp_delta_clustered": mb_ci,
            "mean_d_wt2": round(float(np.mean([raw[f"{best_prefix}_s{s}"]["wt2"] - b_w for s in best_seeds_done])), 6),
            "mean_d_vault": round(float(np.mean([raw[f"{best_prefix}_s{s}"]["vault"] - b_v for s in best_seeds_done])), 6),
        }
    if ctrl_seeds_done:
        he_c_m = np.mean([raw[f"CONTROL_s{s}"]["he_hits"] for s in ctrl_seeds_done], axis=0)
        mb_c_m = np.mean([raw[f"CONTROL_s{s}"]["mb_hits"] for s in ctrl_seeds_done], axis=0)
        pooled_code["control_vs_untouched"] = {
            "seeds": ctrl_seeds_done,
            "humaneval_mean": round(float(he_c_m.mean()), 6),
            "humaneval_delta_clustered": p3_mod.boot_ci_975(he_c_m - b_he, seed=BOOT_SEED_CD + 7003),
            "mbpp_mean": round(float(mb_c_m.mean()), 6),
            "mbpp_delta_clustered": p3_mod.boot_ci_975(mb_c_m - b_mb, seed=BOOT_SEED_CD + 7004),
        }
        if best_seeds_done == ctrl_seeds_done:
            pooled_code["repaired_best_minus_control"] = {
                "humaneval_delta_clustered": p3_mod.boot_ci_975(he_b_m - he_c_m, seed=BOOT_SEED_CD + 7005),
                "mbpp_delta_clustered": p3_mod.boot_ci_975(mb_b_m - mb_c_m, seed=BOOT_SEED_CD + 7006),
            }
    if "side_a2_8h_allpos" in raw and all(f"side_a2_ctrl_d{i}" in raw for i in range(N_A2_CTRL_DRAWS)):
        he_sc = np.mean([raw[f"side_a2_ctrl_d{i}"]["he_hits"] for i in range(N_A2_CTRL_DRAWS)], axis=0)
        mb_sc = np.mean([raw[f"side_a2_ctrl_d{i}"]["mb_hits"] for i in range(N_A2_CTRL_DRAWS)], axis=0)
        pooled_code["side_a2_vs_ctrl_3draws"] = {
            "a2_he": round(float(raw["side_a2_8h_allpos"]["he_hits"].mean()), 6),
            "ctrl_he_mean": round(float(he_sc.mean()), 6),
            "he_a2_minus_ctrl": p3_mod.boot_ci_975(raw["side_a2_8h_allpos"]["he_hits"] - he_sc, seed=BOOT_SEED_CD + 7010),
            "a2_mbpp": round(float(raw["side_a2_8h_allpos"]["mb_hits"].mean()), 6),
            "ctrl_mbpp_mean": round(float(mb_sc.mean()), 6),
            "mbpp_a2_minus_ctrl": p3_mod.boot_ci_975(raw["side_a2_8h_allpos"]["mb_hits"] - mb_sc, seed=BOOT_SEED_CD + 7011),
        }

    rep = {
        "status": "OK",
        "authority_ref": "Author Reply 2026-12-06 ~01:50 PT Item 5 & ~02:15 PT Item 4 (CODING CHECK: HumanEval 164 + MBPP 427 greedy + bf16 WT2/vault)",
        "zero_text_stored": True,
        "script_sha256": script_sha,
        "best_prefix": best_prefix,
        "runtime_env": env,
        "pooled_contrasts": pooled_code,
        "arms": arms_tbl,
        "elapsed_sec": round(time.time() - t0, 2),
    }
    sha = cu_mod.check_privacy_and_write(rep, Path(args.out_json))
    rb = pooled_code.get("repaired_best_vs_untouched", {})
    print(f"[CODING_CHECK DONE] best_reading={rb.get('humaneval_reading')} HE_d={rb.get('humaneval_delta_clustered',{}).get('mean')} {rb.get('humaneval_delta_clustered',{}).get('ci975_bonf')} | elapsed={rep['elapsed_sec']:.1f}s | sha={sha[:12]}", flush=True)


def main() -> None:
    warnings.filterwarnings("ignore", message=".*copying from a non-meta parameter.*")
    ap = argparse.ArgumentParser(description="3(b) 4-head CHOOSER RETRAIN, 3(a) all-pos switch-off, & CODING CHECK")
    ap.add_argument("--mode", choices=("self_test", "switchoff_allpos", "lr_screen", "train_confirm_1seed", "train_confirm_3seed", "coding_check"), required=True)
    ap.add_argument("--cpu-threads", type=int, default=4)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--gen-batch-size", type=int, default=16)
    ap.add_argument("--frames-pack", type=str, default="/tmp/livesync_dreamer/data/live_sync_frames_pack.npz")
    ap.add_argument("--wikitext2-json", type=str, default="/tmp/livesync_dreamer/data/wikitext2_raw_test.json")
    ap.add_argument("--vault-jsonl", type=str, default="/tmp/livesync_dreamer/data/fresh_code_vault_1000.jsonl")
    ap.add_argument("--humaneval-json", type=str, default="/tmp/livesync_dreamer/data/humaneval_164.json")
    ap.add_argument("--mbpp-json", type=str, default="/tmp/livesync_dreamer/data/sanitized-mbpp.json")
    ap.add_argument("--bprime-s101-ckpt", type=str, default="")
    ap.add_argument("--ckpt-dir", type=str, default="")
    ap.add_argument("--locked-lr-json", type=str, default="")
    ap.add_argument("--confirm1-json", type=str, default="")
    ap.add_argument("--include-addons", action="store_true")
    ap.add_argument("--out-json", type=str, default="")
    ap.add_argument("--local-files-only", action="store_true")
    args = ap.parse_args()

    if args.mode == "self_test":
        mode_self_test()
    elif args.mode == "switchoff_allpos":
        mode_switchoff_allpos(args)
    elif args.mode == "lr_screen":
        mode_lr_screen(args)
    elif args.mode == "train_confirm_1seed":
        mode_train_confirm_1seed(args)
    elif args.mode == "train_confirm_3seed":
        mode_train_confirm_3seed(args)
    elif args.mode == "coding_check":
        mode_coding_check(args)


if __name__ == "__main__":
    main()
