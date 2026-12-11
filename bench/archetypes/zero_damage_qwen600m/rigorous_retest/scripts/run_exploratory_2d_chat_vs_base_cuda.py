#!/usr/bin/env python3
"""Item 2D — DID CHAT TRAINING DO OUR REPAIR (Qwen3-0.6B chat vs -Base).

Authority: AUTHOR'S NOTE (2026-12-07 ~06:15 PT) Item 2D (no training; cached offline models).
- Cached models (one loaded on GPU at a time; CPU state-dict comparison first):
    -Base: Qwen/Qwen3-0.6B-Base @ da87bfb608c14b7cf20ba1ce41287e8de496c0cd
    Chat : Qwen/Qwen3-0.6B      @ c1899de289a04d12100db370d81485cdf75e47ca
- Gate: confirm the two are one network at two training stages via overall relative L2 weight
  distance ||W_chat - W_base||_F / ||W_base||_F and global cosine; if not (rel_l2 >= 0.25 or
  cos <= 0.95), stop immediately and report STOPPED_DIFFERENT_NETWORKS.
- (i) Relative weight change across all 448 head addresses (28 x 16): Q rows [128,1024],
  O columns [1024,128], shared K rows [128,1024], shared V rows [128,1024] (GQA kv = h // 2;
  both 448-head and unique 224-KV-head ranks reported). Ranks & percentiles of:
    - 4 choosers: {L19H4, L19H5, L20H14, L21H8}
    - Damper pair D: {L22H7, L22H8} (L21H10 retired per lock 1e)
    - Early group: {L17H1, L17H2, L18H1, L18H2}
    - (Plus WCI top-4 extras {L16H0, L18H7, L17H9} and S2g_NC control {L19H0, L19H1}.)
- (ii) Exact float64 cosine between (chat - base) and (S2g_NC - base) on the exact rows
  S2g_NC trained (L19H4 Q, L19H5 Q, L19KV2 K; 393,216 floats), per seed (s101..103),
  against the same cosine for size-matched control CTRL_S2g_NC (L19H0 Q, L19H1 Q, L19KV0 K;
  s101..103), plus per-tensor cosines, bf16-rounded delta cross-check, and 224-KV-pair null.
- (iii) On raw zero-shot s2a Python not_recent (n=160; plus companions s2a py_r, s2a pr_nr,
  s3a py_nr), direct linear logit attribution c10(right) - c10(wrong) at t_read for all 448
  heads in chat vs -Base, reporting top-10 heads (right-minus-wrong, |diff|, and chat-base
  shift), plus the 4 choosers and damper pair D.

Exploratory, zero paper/ edits, zero raw text stored in JSON.
Single-token accuracy uses the fp32 read-out, which matches fp64 on 400 of 400 items on 0.6B;
the bf16 read-out matches on 379 (bs=32).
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
from pathlib import Path
from typing import Any

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import run_exploratory_gap_census_and_teacher_aim_cuda as gc_mod  # noqa: E402

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

REV_BASE = "da87bfb608c14b7cf20ba1ce41287e8de496c0cd"
REV_CHAT = "c1899de289a04d12100db370d81485cdf75e47ca"
SEEDS_3 = (101, 102, 103)
N_LAYERS = 28
N_Q_HEADS = 16
N_KV_HEADS = 8
HEAD_DIM = 128
D_MODEL = 1024
BATCH_SIZE = 32

LINEAGE_MAX_REL_L2 = 0.25
LINEAGE_MIN_COS = 0.95

CHOOSERS = ((19, 4), (19, 5), (20, 14), (21, 8))
DAMPERS = ((22, 7), (22, 8))
EARLY_GROUP = ((17, 1), (17, 2), (18, 1), (18, 2))
WCI_EXTRAS = ((16, 0), (18, 7), (17, 9))
CTRL_PAIR = ((19, 0), (19, 1))

V4_DIR = SCRIPT_DIR.parent / "v4_reasoning_unlock"
OUT_JSON = V4_DIR / "exploratory_2d_chat_vs_base_report.json"

FP32_NOTE = (
    "Single-token accuracy uses the fp32 read-out, which matches fp64 on 400 of 400 items; "
    "the bf16 read-out matches on 379 (bs=32)."
)
OPEN_BOOK_NOTE = (
    "OPEN-BOOK SCORES ONLY: raw zero-shot closed-context single-token accuracy (no chat template)."
)
REFEREE_PRED = (
    "the weight cosine is no higher than control, and the Python answers in chat come mostly "
    "from heads outside the four choosers."
)


def default_hf_hub() -> Path:
    return Path.home() / ".cache" / "huggingface" / "hub"


def default_ckpt_dir() -> Path:
    return Path.home() / "systemone" / "saved_livesync_ckpts" / "selective_repair"


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def fmt_h(li: int, hi: int) -> str:
    return f"L{li}H{hi}"


def cosine_f64(a: np.ndarray, b: np.ndarray) -> float:
    af = np.asarray(a, dtype=np.float64).ravel()
    bf = np.asarray(b, dtype=np.float64).ravel()
    na = float(np.linalg.norm(af))
    nb = float(np.linalg.norm(bf))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return float(np.dot(af, bf) / (na * nb))


def rank_desc(vals: dict[str, float]) -> dict[str, int]:
    """1 = largest value; deterministic tie-break by key."""
    ordered = sorted(vals.keys(), key=lambda k: (-vals[k], k))
    return {k: i + 1 for i, k in enumerate(ordered)}


def pct_from_rank(rank_1based: int, total: int) -> float:
    """100.0 = #1 largest change; lower = smaller change."""
    return round(100.0 * (total - rank_1based + 1) / float(total), 2)


def load_safetensors_state_dict_cpu(snap: Path) -> dict[str, Any]:
    from safetensors.torch import load_file

    idx_p = snap / "model.safetensors.index.json"
    single_p = snap / "model.safetensors"
    sd: dict[str, Any] = {}
    if single_p.exists():
        sd.update(load_file(str(single_p), device="cpu"))
    elif idx_p.exists():
        idx = json.loads(idx_p.read_text())
        for fn in sorted(set(idx["weight_map"].values())):
            sd.update(load_file(str(snap / fn), device="cpu"))
    else:
        raise FileNotFoundError(f"No safetensors found in {snap}")
    return sd


def mode_self_test() -> None:
    a = np.array([1.0, 2.0, 3.0], dtype=np.float64)
    assert abs(cosine_f64(a, a) - 1.0) < 1e-12
    assert abs(cosine_f64(a, -a) + 1.0) < 1e-12
    assert abs(cosine_f64(np.array([1.0, 0.0]), np.array([0.0, 1.0]))) < 1e-12
    rk = rank_desc({"a": 0.1, "b": 0.5, "c": 0.2})
    assert rk == {"b": 1, "c": 2, "a": 3}
    assert pct_from_rank(1, 448) == 100.0
    print("SELF_TEST_PASS")


def make_right_padded(seqs: list[list[int]], pad_id: int, device: Any) -> tuple[Any, Any, Any]:
    import torch

    B = len(seqs)
    L = max(len(s) for s in seqs)
    inp = torch.full((B, L), pad_id, dtype=torch.long, device=device)
    am = torch.zeros((B, L), dtype=torch.long, device=device)
    last = torch.empty((B,), dtype=torch.long, device=device)
    for i, s in enumerate(seqs):
        n = len(s)
        inp[i, :n] = torch.tensor(s, dtype=torch.long, device=device)
        am[i, :n] = 1
        last[i] = n - 1
    return inp, am, last


def eval_dla_single_model(
    snap: Path,
    model_tag: str,
    cell_data: dict[str, dict[str, Any]],
    pad_id: int,
    d10_tids: list[int],
) -> dict[str, Any]:
    """Load ONE Qwen3-0.6B model on GPU, run exact fp32 readout & 448-head DLA, then unload."""
    import torch

    model, lm, layers, norm, lm_head, _ = gc_mod.load_base_model(snap, "qwen3")
    model.eval()
    model.config._attn_implementation = "sdpa"
    lm.config._attn_implementation = "sdpa"
    dev = lm_head.weight.device
    W_lm = lm_head.weight.detach()
    W_lm_f = W_lm.float()
    d10_t = torch.tensor(d10_tids, dtype=torch.long, device=dev)
    d10_set = set(d10_tids)
    W_d10_f = W_lm_f.index_select(0, d10_t)  # [10, 1024]
    fn_w = norm.weight.detach().float()  # [1024]
    fn_eps = float(getattr(norm, "eps", getattr(norm, "variance_epsilon", 1e-6)))
    W_eff = W_d10_f * fn_w.view(1, -1)  # [10, 1024]

    # Precompute per-head projection matrix M[li, hi] = W_eff @ W_O[li, :, hi*128:(hi+1)*128] -> [10, 128]
    # Because c10 is linear and o_proj.bias is None, d10_head = (z_h @ M^T) * inv_rms!
    M_proj = torch.empty((N_LAYERS, N_Q_HEADS, 10, HEAD_DIM), dtype=torch.float32, device=dev)
    for li in range(N_LAYERS):
        op = layers[li].self_attn.o_proj
        assert op.bias is None, f"Unexpected bias at L{li}"
        Wo = op.weight.detach().float().view(D_MODEL, N_Q_HEADS, HEAD_DIM)  # [1024, 16, 128]
        # [10, 1024] x [1024, 16, 128] -> [16, 10, 128]
        M_proj[li] = torch.einsum("dk,khe->hde", W_eff, Wo)

    # Startup exact bf16 parity check
    sample_seqs = cell_data["s2a:py_nr"]["ids"][:4]
    with torch.inference_mode():
        pi, pa, pl = make_right_padded(sample_seqs, pad_id, dev)
        bar = torch.arange(len(sample_seqs), device=dev)
        rl = model(input_ids=pi, attention_mask=pa, use_cache=False).logits[bar, pl, :]
        hl = lm(input_ids=pi, attention_mask=pa, use_cache=False).last_hidden_state[bar, pl, :]
        ml = hl @ W_lm.T
        bf16_max = float((rl - ml).abs().max().item())
        assert bf16_max < 1e-3, f"Startup parity fail ({model_tag}): {bf16_max}"
        del pi, pa, pl, rl, hl, ml
    print(f"  [{model_tag}] startup bf16_max={bf16_max:.6f}", flush=True)

    cell_out: dict[str, Any] = {}
    for cname, cd in cell_data.items():
        seqs = cd["ids"]
        vn = np.asarray(cd["vn"], dtype=np.int64)
        vf = np.asarray(cd["vf"], dtype=np.int64)
        N = len(seqs)
        preds = np.empty((N,), dtype=np.int64)
        margins = np.empty((N,), dtype=np.float64)
        # Sum over items in float64: c10_right, c10_wrong, rw_diff
        sum_r = np.zeros((N_LAYERS, N_Q_HEADS), dtype=np.float64)
        sum_w = np.zeros((N_LAYERS, N_Q_HEADS), dtype=np.float64)
        sum_rw = np.zeros((N_LAYERS, N_Q_HEADS), dtype=np.float64)
        sum_rw2 = np.zeros((N_LAYERS, N_Q_HEADS), dtype=np.float64)

        cur_last: Any = None
        cur_z: list[Any] = [None] * N_LAYERS
        cur_ir: list[Any] = [None]
        hks = []
        for li in range(N_LAYERS):
            def _mk_z(lidx: int):
                def _pre(_m: Any, args: tuple[Any, ...]) -> None:
                    z = args[0]
                    bar = torch.arange(z.shape[0], device=z.device)
                    cur_z[lidx] = z[bar, cur_last, :].view(z.shape[0], N_Q_HEADS, HEAD_DIM).float()
                return _pre
            hks.append(layers[li].self_attn.o_proj.register_forward_pre_hook(_mk_z(li)))

        def _fn_hk(_m: Any, args: tuple[Any, ...], _out: Any) -> None:
            x = args[0]
            bar = torch.arange(x.shape[0], device=x.device)
            xt = x[bar, cur_last, :].float()
            cur_ir[0] = torch.rsqrt(xt.pow(2).mean(dim=-1) + fn_eps)  # [B]

        hks.append(norm.register_forward_hook(_fn_hk))

        try:
            with torch.inference_mode():
                for b0 in range(0, N, BATCH_SIZE):
                    b1 = min(b0 + BATCH_SIZE, N)
                    B = b1 - b0
                    inp, am, cur_last = make_right_padded(seqs[b0:b1], pad_id, dev)
                    hout = lm(input_ids=inp, attention_mask=am, use_cache=False).last_hidden_state
                    bar = torch.arange(B, device=dev)
                    hr = hout[bar, cur_last, :].float()
                    lg_full = hr @ W_lm_f.T
                    preds[b0:b1] = lg_full.argmax(dim=-1).cpu().numpy()
                    lg10 = (hr @ W_d10_f.T).cpu().numpy()
                    ar_np = np.arange(B)
                    margins[b0:b1] = lg10[ar_np, vn[b0:b1]] - lg10[ar_np, vf[b0:b1]]

                    ir_b = cur_ir[0]  # [B]
                    vn_t = torch.tensor(vn[b0:b1], dtype=torch.long, device=dev)
                    vf_t = torch.tensor(vf[b0:b1], dtype=torch.long, device=dev)
                    for li in range(N_LAYERS):
                        zh = cur_z[li]  # [B, 16, 128]
                        # d10: [B, 16, 10]
                        d10_h = torch.einsum("bhe,hde->bhd", zh, M_proj[li]) * ir_b.view(B, 1, 1)
                        c10_h = d10_h - d10_h.mean(dim=-1, keepdim=True)
                        cr = c10_h[bar, :, vn_t]  # [B, 16]
                        cw = c10_h[bar, :, vf_t]  # [B, 16]
                        drw = (cr - cw).double()
                        sum_r[li] += cr.double().sum(dim=0).cpu().numpy()
                        sum_w[li] += cw.double().sum(dim=0).cpu().numpy()
                        sum_rw[li] += drw.sum(dim=0).cpu().numpy()
                        sum_rw2[li] += (drw * drw).sum(dim=0).cpu().numpy()
                        cur_z[li] = None
        finally:
            for hk in hks:
                hk.remove()

        vn_tids = np.array([d10_tids[v] for v in vn], dtype=np.int64)
        vf_tids = np.array([d10_tids[v] for v in vf], dtype=np.int64)
        is_n = (preds == vn_tids)
        is_f = (preds == vf_tids)
        is_dig = np.array([int(p) in d10_set for p in preds], dtype=bool)
        mr = sum_r / N
        mw = sum_w / N
        mrw = sum_rw / N
        srw = np.sqrt(np.maximum(0.0, sum_rw2 / N - mrw * mrw))

        all_448: dict[str, dict[str, float]] = {}
        for li in range(N_LAYERS):
            for hi in range(N_Q_HEADS):
                all_448[fmt_h(li, hi)] = {
                    "c10_right": round(float(mr[li, hi]), 5),
                    "c10_wrong": round(float(mw[li, hi]), 5),
                    "rw_diff": round(float(mrw[li, hi]), 5),
                    "rw_std": round(float(srw[li, hi]), 5),
                }

        pos_total = float(np.maximum(0.0, mrw).sum())
        net_total = float(mrw.sum())
        ch_sum = float(sum(mrw[li, hi] for li, hi in CHOOSERS))
        ch_pos = float(sum(max(0.0, mrw[li, hi]) for li, hi in CHOOSERS))
        dmp_sum = float(sum(mrw[li, hi] for li, hi in DAMPERS))

        top10_pos = sorted(all_448.items(), key=lambda kv: -kv[1]["rw_diff"])[:10]
        top10_neg = sorted(all_448.items(), key=lambda kv: kv[1]["rw_diff"])[:10]
        top10_abs = sorted(all_448.items(), key=lambda kv: -abs(kv[1]["rw_diff"]))[:10]

        cell_out[cname] = {
            "n": N,
            "said_newest": round(float(is_n.mean()), 5),
            "said_first": round(float(is_f.mean()), 5),
            "said_other": round(float((is_dig & (~is_n) & (~is_f)).mean()), 5),
            "non_digit": round(float((~is_dig).mean()), 5),
            "margin_new_minus_first": round(float(margins.mean()), 5),
            "sum_all_448_rw": round(net_total, 5),
            "sum_pos_448_rw": round(pos_total, 5),
            "choosers_4_rw_sum": round(ch_sum, 5),
            "choosers_4_share_of_pos_448": round(ch_pos / pos_total, 5) if pos_total > 1e-9 else None,
            "dampers_2_rw_sum": round(dmp_sum, 5),
            "top_10_right_minus_wrong": [{"rank": i + 1, "head": k, **v} for i, (k, v) in enumerate(top10_pos)],
            "top_10_most_negative_rw": [{"rank": i + 1, "head": k, **v} for i, (k, v) in enumerate(top10_neg)],
            "top_10_abs_rw": [{"rank": i + 1, "head": k, **v} for i, (k, v) in enumerate(top10_abs)],
            "spotlight_choosers": {fmt_h(l, h): all_448[fmt_h(l, h)] for l, h in CHOOSERS},
            "spotlight_dampers": {fmt_h(l, h): all_448[fmt_h(l, h)] for l, h in DAMPERS},
            "spotlight_early": {fmt_h(l, h): all_448[fmt_h(l, h)] for l, h in EARLY_GROUP},
            "all_448_heads": all_448,
        }
        print(
            f"  [{model_tag} | {cname:10s}] sn={cell_out[cname]['said_newest']:.4f} "
            f"sf={cell_out[cname]['said_first']:.4f} mg={cell_out[cname]['margin_new_minus_first']:+.3f} "
            f"sum_pos={pos_total:.2f} ch4={ch_sum:+.3f} ({(ch_pos/pos_total*100 if pos_total>0 else 0):.1f}%) "
            f"top3={[(k, v['rw_diff']) for k, v in top10_pos[:3]]}",
            flush=True,
        )

    del model, lm, layers, norm, lm_head, W_lm, W_lm_f, W_d10_f, fn_w, W_eff, M_proj
    gc.collect()
    torch.cuda.empty_cache()
    return {"startup_bf16_parity_max_abs_diff": bf16_max, "cells": cell_out}


def mode_run(args: argparse.Namespace) -> None:
    t0 = time.time()
    import torch
    from transformers import AutoTokenizer

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    script_sha = sha256_file(Path(__file__).resolve())
    hf_hub = Path(args.hf_hub)
    ckpt_dir = Path(args.ckpt_dir)
    snap_base = hf_hub / "models--Qwen--Qwen3-0.6B-Base" / "snapshots" / REV_BASE
    snap_chat = hf_hub / "models--Qwen--Qwen3-0.6B" / "snapshots" / REV_CHAT
    assert snap_base.exists() and snap_chat.exists()

    # =========================================================================
    # GATE: CPU STATE-DICT WEIGHT DISTANCE (confirm same network, 2 stages)
    # =========================================================================
    print("[STAGE 0] Loading -Base and Chat safetensors on CPU (zero GPU)...", flush=True)
    sd_base = load_safetensors_state_dict_cpu(snap_base)
    sd_chat = load_safetensors_state_dict_cpu(snap_chat)
    # Deduplicate redundant tied lm_head.weight copy when bitwise identical to embed_tokens
    tied_lm_head_dedup = {}
    for tag_m, sd_m in (("base", sd_base), ("chat", sd_chat)):
        if "lm_head.weight" in sd_m and "model.embed_tokens.weight" in sd_m:
            is_eq = bool((sd_m["lm_head.weight"] == sd_m["model.embed_tokens.weight"]).all().item())
            tied_lm_head_dedup[tag_m] = {"had_lm_head": True, "bitwise_eq_embed": is_eq}
            if is_eq:
                del sd_m["lm_head.weight"]
        else:
            tied_lm_head_dedup[tag_m] = {"had_lm_head": False, "bitwise_eq_embed": None}
    keys_b = sorted(sd_base.keys())
    keys_c = sorted(sd_chat.keys())
    keys_match = (keys_b == keys_c)
    shape_match = keys_match and all(sd_base[k].shape == sd_chat[k].shape for k in keys_b)
    if not shape_match:
        rep = {
            "status": "STOPPED_DIFFERENT_NETWORKS",
            "reason": "state_dict keys or shapes differ",
            "keys_match": keys_match,
            "n_keys_base": len(keys_b),
            "n_keys_chat": len(keys_c),
        }
        Path(args.out_json).write_text(json.dumps(rep, indent=2) + "\n")
        print("[STOPPED] Different network keys/shapes!", flush=True)
        return

    tot_diff2 = 0.0
    tot_base2 = 0.0
    tot_chat2 = 0.0
    tot_dot = 0.0
    tot_params = 0
    by_group: dict[str, list[float]] = {}
    per_layer_dist: dict[str, dict[str, float]] = {}

    for k in keys_b:
        wb = sd_base[k].float().numpy().astype(np.float64, copy=False)
        wc = sd_chat[k].float().numpy().astype(np.float64, copy=False)
        dw = wc - wb
        d2 = float(np.sum(dw * dw))
        b2 = float(np.sum(wb * wb))
        c2 = float(np.sum(wc * wc))
        dt = float(np.sum(wb * wc))
        tot_diff2 += d2
        tot_base2 += b2
        tot_chat2 += c2
        tot_dot += dt
        tot_params += wb.size

        if "embed_tokens" in k:
            grp = "embed_tokens"
        elif "lm_head" in k:
            grp = "lm_head"
        elif ".self_attn.q_proj" in k:
            grp = "attn_q"
        elif ".self_attn.k_proj" in k:
            grp = "attn_k"
        elif ".self_attn.v_proj" in k:
            grp = "attn_v"
        elif ".self_attn.o_proj" in k:
            grp = "attn_o"
        elif ".self_attn.q_norm" in k or ".self_attn.k_norm" in k:
            grp = "attn_qk_norm"
        elif ".mlp." in k:
            grp = "mlp"
        else:
            grp = "layernorm_other"
        acc = by_group.setdefault(grp, [0.0, 0.0, 0.0, 0.0])
        acc[0] += d2; acc[1] += b2; acc[2] += c2; acc[3] += dt

    for li in range(N_LAYERS):
        pref = f"model.layers.{li}."
        ld2 = lb2 = 0.0
        for k in keys_b:
            if k.startswith(pref):
                wb = sd_base[k].float().numpy().astype(np.float64, copy=False)
                wc = sd_chat[k].float().numpy().astype(np.float64, copy=False)
                ld2 += float(np.sum((wc - wb) ** 2))
                lb2 += float(np.sum(wb * wb))
        per_layer_dist[f"L{li}"] = {
            "rel_l2": round(math.sqrt(ld2 / lb2), 6),
            "diff_l2": round(math.sqrt(ld2), 4),
            "base_l2": round(math.sqrt(lb2), 4),
        }

    overall_rel_l2 = math.sqrt(tot_diff2 / tot_base2)
    overall_cos = tot_dot / (math.sqrt(tot_base2) * math.sqrt(tot_chat2))
    same_lineage = (overall_rel_l2 < LINEAGE_MAX_REL_L2) and (overall_cos > LINEAGE_MIN_COS)

    group_summary = {
        g: {
            "rel_l2": round(math.sqrt(v[0] / v[1]), 6),
            "cos": round(v[3] / (math.sqrt(v[1]) * math.sqrt(v[2])), 6),
            "diff_l2": round(math.sqrt(v[0]), 4),
        }
        for g, v in sorted(by_group.items())
    }
    lineage_gate = {
        "same_network_two_stages": bool(same_lineage),
        "n_tensors": len(keys_b),
        "tied_lm_head_dedup": tied_lm_head_dedup,
        "total_unique_params": int(tot_params),
        "overall_rel_l2": round(overall_rel_l2, 6),
        "overall_diff_l2": round(math.sqrt(tot_diff2), 4),
        "overall_base_l2": round(math.sqrt(tot_base2), 4),
        "overall_cosine": round(overall_cos, 6),
        "gate_thresholds": {"max_rel_l2": LINEAGE_MAX_REL_L2, "min_cos": LINEAGE_MIN_COS},
        "by_module_group": group_summary,
        "per_layer": per_layer_dist,
    }
    print(
        f"[LINEAGE GATE] same_network={same_lineage} rel_l2={overall_rel_l2:.6f} "
        f"cos={overall_cos:.6f} params={tot_params:,}",
        flush=True,
    )
    if not same_lineage:
        rep = {
            "status": "STOPPED_DIFFERENT_NETWORKS",
            "experiment": "ITEM_2D_CHAT_VS_BASE",
            "authority_ref": "AUTHOR'S NOTE (2026-12-07 ~06:15 PT) Item 2D",
            "lineage_gate": lineage_gate,
            "elapsed_sec": round(time.time() - t0, 2),
        }
        Path(args.out_json).write_text(json.dumps(rep, indent=2) + "\n")
        print("[STOPPED] Lineage gate failed — reporting and exiting.", flush=True)
        return

    # =========================================================================
    # (i) PER-HEAD RELATIVE WEIGHT CHANGE ACROSS ALL 448 HEAD ADDRESSES
    # =========================================================================
    print("[PART (i)] Computing relative weight changes for all 448 head addresses...", flush=True)
    head_rel_Q: dict[str, float] = {}
    head_rel_O: dict[str, float] = {}
    head_rel_K: dict[str, float] = {}
    head_rel_V: dict[str, float] = {}
    head_rel_KV: dict[str, float] = {}
    head_rel_QOKV: dict[str, float] = {}
    kv_rel_K: dict[str, float] = {}
    kv_rel_V: dict[str, float] = {}
    kv_rel_KV: dict[str, float] = {}
    all_448_w: dict[str, dict[str, float]] = {}

    for li in range(N_LAYERS):
        qb = sd_base[f"model.layers.{li}.self_attn.q_proj.weight"].float().numpy().astype(np.float64)
        qc = sd_chat[f"model.layers.{li}.self_attn.q_proj.weight"].float().numpy().astype(np.float64)
        kb = sd_base[f"model.layers.{li}.self_attn.k_proj.weight"].float().numpy().astype(np.float64)
        kc = sd_chat[f"model.layers.{li}.self_attn.k_proj.weight"].float().numpy().astype(np.float64)
        vb = sd_base[f"model.layers.{li}.self_attn.v_proj.weight"].float().numpy().astype(np.float64)
        vc = sd_chat[f"model.layers.{li}.self_attn.v_proj.weight"].float().numpy().astype(np.float64)
        ob = sd_base[f"model.layers.{li}.self_attn.o_proj.weight"].float().numpy().astype(np.float64)
        oc = sd_chat[f"model.layers.{li}.self_attn.o_proj.weight"].float().numpy().astype(np.float64)

        for kv in range(N_KV_HEADS):
            sl = slice(kv * HEAD_DIM, (kv + 1) * HEAD_DIM)
            dk = kc[sl] - kb[sl]; dv = vc[sl] - vb[sl]
            nk_b = float(np.linalg.norm(kb[sl])); nk_d = float(np.linalg.norm(dk))
            nv_b = float(np.linalg.norm(vb[sl])); nv_d = float(np.linalg.norm(dv))
            kkey = f"L{li}KV{kv}"
            kv_rel_K[kkey] = nk_d / nk_b
            kv_rel_V[kkey] = nv_d / nv_b
            kv_rel_KV[kkey] = math.sqrt(nk_d**2 + nv_d**2) / math.sqrt(nk_b**2 + nv_b**2)

        for hi in range(N_Q_HEADS):
            kv = hi // 2
            slq = slice(hi * HEAD_DIM, (hi + 1) * HEAD_DIM)
            slk = slice(kv * HEAD_DIM, (kv + 1) * HEAD_DIM)
            dq = qc[slq] - qb[slq]
            do = oc[:, slq] - ob[:, slq]
            dk = kc[slk] - kb[slk]
            dv = vc[slk] - vb[slk]
            nq_b, nq_d = float(np.linalg.norm(qb[slq])), float(np.linalg.norm(dq))
            no_b, no_d = float(np.linalg.norm(ob[:, slq])), float(np.linalg.norm(do))
            nk_b, nk_d = float(np.linalg.norm(kb[slk])), float(np.linalg.norm(dk))
            nv_b, nv_d = float(np.linalg.norm(vb[slk])), float(np.linalg.norm(dv))
            hk = fmt_h(li, hi)
            rq = nq_d / nq_b
            ro = no_d / no_b
            rk = nk_d / nk_b
            rv = nv_d / nv_b
            rkv = math.sqrt(nk_d**2 + nv_d**2) / math.sqrt(nk_b**2 + nv_b**2)
            rall = math.sqrt(nq_d**2 + no_d**2 + nk_d**2 + nv_d**2) / math.sqrt(nq_b**2 + no_b**2 + nk_b**2 + nv_b**2)
            head_rel_Q[hk] = rq
            head_rel_O[hk] = ro
            head_rel_K[hk] = rk
            head_rel_V[hk] = rv
            head_rel_KV[hk] = rkv
            head_rel_QOKV[hk] = rall
            all_448_w[hk] = {
                "kv_idx": kv,
                "rel_Q": round(rq, 6), "diff_Q": round(nq_d, 5),
                "rel_O": round(ro, 6), "diff_O": round(no_d, 5),
                "rel_K": round(rk, 6), "diff_K": round(nk_d, 5),
                "rel_V": round(rv, 6), "diff_V": round(nv_d, 5),
                "rel_KV": round(rkv, 6),
                "rel_QOKV": round(rall, 6),
            }

    rQ = rank_desc(head_rel_Q)
    rO = rank_desc(head_rel_O)
    rK_448 = rank_desc(head_rel_K)
    rV_448 = rank_desc(head_rel_V)
    rKV_448 = rank_desc(head_rel_KV)
    rALL = rank_desc(head_rel_QOKV)
    rK_224 = rank_desc(kv_rel_K)
    rV_224 = rank_desc(kv_rel_V)
    rKV_224 = rank_desc(kv_rel_KV)

    for hk, rec in all_448_w.items():
        li_s, hi_s = hk[1:].split("H")
        kkey = f"L{li_s}KV{int(hi_s)//2}"
        rec.update({
            "rank_Q_448": rQ[hk], "pct_Q": pct_from_rank(rQ[hk], 448),
            "rank_O_448": rO[hk], "pct_O": pct_from_rank(rO[hk], 448),
            "rank_K_448": rK_448[hk], "rank_K_224": rK_224[kkey], "pct_K_224": pct_from_rank(rK_224[kkey], 224),
            "rank_V_448": rV_448[hk], "rank_V_224": rV_224[kkey], "pct_V_224": pct_from_rank(rV_224[kkey], 224),
            "rank_KV_224": rKV_224[kkey], "pct_KV_224": pct_from_rank(rKV_224[kkey], 224),
            "rank_QOKV_448": rALL[hk], "pct_QOKV": pct_from_rank(rALL[hk], 448),
        })

    def _dist_stats(dvals: dict[str, float]) -> dict[str, float]:
        arr = np.array(list(dvals.values()), dtype=np.float64)
        return {
            "min": round(float(arr.min()), 6),
            "p25": round(float(np.percentile(arr, 25)), 6),
            "median": round(float(np.median(arr)), 6),
            "mean": round(float(arr.mean()), 6),
            "p75": round(float(np.percentile(arr, 75)), 6),
            "max": round(float(arr.max()), 6),
        }

    def _spot(hs: tuple[tuple[int, int], ...]) -> dict[str, Any]:
        return {fmt_h(l, h): all_448_w[fmt_h(l, h)] for l, h in hs}

    part_i = {
        "gqa_note": "Qwen3-0.6B uses GQA (16 Q heads, 8 KV heads; kv = h // 2). Both 448-head and unique 224-KV-head ranks are reported (1 = largest relative change).",
        "summary_distributions": {
            "rel_Q_448": _dist_stats(head_rel_Q),
            "rel_O_448": _dist_stats(head_rel_O),
            "rel_K_224": _dist_stats(kv_rel_K),
            "rel_V_224": _dist_stats(kv_rel_V),
            "rel_KV_224": _dist_stats(kv_rel_KV),
            "rel_QOKV_448": _dist_stats(head_rel_QOKV),
        },
        "groups": {
            "choosers_4": _spot(CHOOSERS),
            "damper_pair_D": _spot(DAMPERS),
            "early_group_4": _spot(EARLY_GROUP),
            "wci_top4_extras": _spot(WCI_EXTRAS),
            "s2g_ctrl_pair": _spot(CTRL_PAIR),
        },
        "top_10_rel_Q": [{"rank": i + 1, "head": k, **all_448_w[k]} for i, k in enumerate(sorted(head_rel_Q, key=lambda x: -head_rel_Q[x])[:10])],
        "top_10_rel_O": [{"rank": i + 1, "head": k, **all_448_w[k]} for i, k in enumerate(sorted(head_rel_O, key=lambda x: -head_rel_O[x])[:10])],
        "top_10_rel_K_unique224": [{"rank": i + 1, "kv_head": k, "rel_K": round(kv_rel_K[k], 6)} for i, k in enumerate(sorted(kv_rel_K, key=lambda x: -kv_rel_K[x])[:10])],
        "top_10_rel_V_unique224": [{"rank": i + 1, "kv_head": k, "rel_V": round(kv_rel_V[k], 6)} for i, k in enumerate(sorted(kv_rel_V, key=lambda x: -kv_rel_V[x])[:10])],
        "all_448_heads": all_448_w,
    }

    # =========================================================================
    # (ii) COSINE BETWEEN (chat - base) AND (S2g_NC - base) vs CTRL_S2g_NC
    # =========================================================================
    print("[PART (ii)] Computing weight-update cosines for S2g_NC vs CTRL_S2g_NC (3 seeds)...", flush=True)
    # Build chat-base on L19 exact rows
    q19_b = sd_base["model.layers.19.self_attn.q_proj.weight"]
    q19_c = sd_chat["model.layers.19.self_attn.q_proj.weight"]
    k19_b = sd_base["model.layers.19.self_attn.k_proj.weight"]
    k19_c = sd_chat["model.layers.19.self_attn.k_proj.weight"]

    dq19_cb = (q19_c.float() - q19_b.float()).numpy().astype(np.float64)
    dk19_cb = (k19_c.float() - k19_b.float()).numpy().astype(np.float64)

    def _eval_arm_cos(prefix: str, q_hs: tuple[int, int], kv_h: int) -> dict[str, Any]:
        h0, h1 = q_hs
        cb_q0 = dq19_cb[h0 * HEAD_DIM : (h0 + 1) * HEAD_DIM]
        cb_q1 = dq19_cb[h1 * HEAD_DIM : (h1 + 1) * HEAD_DIM]
        cb_kv = dk19_cb[kv_h * HEAD_DIM : (kv_h + 1) * HEAD_DIM]
        cb_joint = np.concatenate([cb_q0.ravel(), cb_q1.ravel(), cb_kv.ravel()])

        bq0 = q19_b[h0 * HEAD_DIM : (h0 + 1) * HEAD_DIM]
        bq1 = q19_b[h1 * HEAD_DIM : (h1 + 1) * HEAD_DIM]
        bkv = k19_b[kv_h * HEAD_DIM : (kv_h + 1) * HEAD_DIM]

        per_seed = {}
        j_list = []
        j_bf_list = []
        for s in SEEDS_3:
            dp = ckpt_dir / f"delta_{prefix}_s{s}.pt"
            assert dp.exists(), f"Missing {dp}"
            obj = torch.load(dp, map_location="cpu", weights_only=False)
            assert obj["heads"] == [[19, h0], [19, h1]], obj["heads"]
            sq0_t = obj["dq_fp32"][f"L19H{h0}"].float()
            sq1_t = obj["dq_fp32"][f"L19H{h1}"].float()
            skv_t = obj["dk_fp32"][f"L19KV{kv_h}"].float()
            sq0 = sq0_t.numpy().astype(np.float64)
            sq1 = sq1_t.numpy().astype(np.float64)
            skv = skv_t.numpy().astype(np.float64)
            s_joint = np.concatenate([sq0.ravel(), sq1.ravel(), skv.ravel()])

            # bf16-rounded merge cross-check (W_base + delta cast to bf16 minus W_base)
            sq0_bf = ((bq0.float() + sq0_t).to(torch.bfloat16).float() - bq0.float()).numpy().astype(np.float64)
            sq1_bf = ((bq1.float() + sq1_t).to(torch.bfloat16).float() - bq1.float()).numpy().astype(np.float64)
            skv_bf = ((bkv.float() + skv_t).to(torch.bfloat16).float() - bkv.float()).numpy().astype(np.float64)
            s_joint_bf = np.concatenate([sq0_bf.ravel(), sq1_bf.ravel(), skv_bf.ravel()])

            cj = cosine_f64(cb_joint, s_joint)
            cj_bf = cosine_f64(cb_joint, s_joint_bf)
            j_list.append(cj)
            j_bf_list.append(cj_bf)
            per_seed[f"s{s}"] = {
                "delta_sha256": sha256_file(dp),
                "n_dims": int(s_joint.size),
                "cos_joint_fp32": round(cj, 6),
                "cos_joint_bf16_merged": round(cj_bf, 6),
                f"cos_Q_L19H{h0}": round(cosine_f64(cb_q0, sq0), 6),
                f"cos_Q_L19H{h1}": round(cosine_f64(cb_q1, sq1), 6),
                f"cos_K_L19KV{kv_h}": round(cosine_f64(cb_kv, skv), 6),
                "l2_chat_minus_base_joint": round(float(np.linalg.norm(cb_joint)), 5),
                "l2_repair_delta_joint": round(float(np.linalg.norm(s_joint)), 5),
                "ratio_chat_to_repair_l2": round(float(np.linalg.norm(cb_joint) / np.linalg.norm(s_joint)), 5),
            }
        return {
            "rows": [f"L19H{h0}_Q", f"L19H{h1}_Q", f"L19KV{kv_h}_K"],
            "n_dims": int(cb_joint.size),
            "isotropic_null_se": round(1.0 / math.sqrt(cb_joint.size), 6),
            "mean_cos_joint_fp32": round(float(np.mean(j_list)), 6),
            "mean_cos_joint_bf16_merged": round(float(np.mean(j_bf_list)), 6),
            "per_seed": per_seed,
        }

    cos_s2g = _eval_arm_cos("S2g_NC", (4, 5), 2)
    cos_ctrl = _eval_arm_cos("CTRL_S2g_NC", (0, 1), 0)

    # Also compute mean S2g_NC vector cosine vs all 224 (2Q+1K) GQA bundles of (chat - base)
    s2g_vecs = []
    for s in SEEDS_3:
        obj = torch.load(ckpt_dir / f"delta_S2g_NC_s{s}.pt", map_location="cpu", weights_only=False)
        s2g_vecs.append(np.concatenate([
            obj["dq_fp32"]["L19H4"].float().numpy().astype(np.float64).ravel(),
            obj["dq_fp32"]["L19H5"].float().numpy().astype(np.float64).ravel(),
            obj["dk_fp32"]["L19KV2"].float().numpy().astype(np.float64).ravel(),
        ]))
    s2g_mean_v = np.mean(s2g_vecs, axis=0)
    null_224 = []
    for li in range(N_LAYERS):
        dq_l = (sd_chat[f"model.layers.{li}.self_attn.q_proj.weight"].float() - sd_base[f"model.layers.{li}.self_attn.q_proj.weight"].float()).numpy().astype(np.float64)
        dk_l = (sd_chat[f"model.layers.{li}.self_attn.k_proj.weight"].float() - sd_base[f"model.layers.{li}.self_attn.k_proj.weight"].float()).numpy().astype(np.float64)
        for kv in range(N_KV_HEADS):
            if li == 19 and kv == 2:
                continue
            bv = np.concatenate([
                dq_l[(2 * kv) * HEAD_DIM : (2 * kv + 2) * HEAD_DIM].ravel(),
                dk_l[kv * HEAD_DIM : (kv + 1) * HEAD_DIM].ravel(),
            ])
            null_224.append(cosine_f64(bv, s2g_mean_v))
    null_arr = np.array(null_224, dtype=np.float64)
    cos_s2g_mean_own = cosine_f64(
        np.concatenate([
            dq19_cb[4 * HEAD_DIM : 6 * HEAD_DIM].ravel(),
            dk19_cb[2 * HEAD_DIM : 3 * HEAD_DIM].ravel(),
        ]),
        s2g_mean_v,
    )
    part_ii = {
        "S2g_NC": cos_s2g,
        "CTRL_S2g_NC": cos_ctrl,
        "diff_mean_cos_s2g_minus_ctrl": round(cos_s2g["mean_cos_joint_fp32"] - cos_ctrl["mean_cos_joint_fp32"], 6),
        "s2g_mean_delta_own_cos": round(cos_s2g_mean_own, 6),
        "cross_address_null_223_gqa_bundles": {
            "mean": round(float(null_arr.mean()), 6),
            "std": round(float(null_arr.std()), 6),
            "min": round(float(null_arr.min()), 6),
            "max": round(float(null_arr.max()), 6),
            "frac_ge_own": round(float((null_arr >= cos_s2g_mean_own).mean()), 5),
            "frac_abs_ge_own": round(float((np.abs(null_arr) >= abs(cos_s2g_mean_own)).mean()), 5),
        },
        "s2g_inter_seed_cosines": {
            "s101_s102": round(cosine_f64(s2g_vecs[0], s2g_vecs[1]), 6),
            "s101_s103": round(cosine_f64(s2g_vecs[0], s2g_vecs[2]), 6),
            "s102_s103": round(cosine_f64(s2g_vecs[1], s2g_vecs[2]), 6),
        },
    }
    print(
        f"[PART (ii)] S2g_NC mean_cos={cos_s2g['mean_cos_joint_fp32']:+.6f} "
        f"vs CTRL mean_cos={cos_ctrl['mean_cos_joint_fp32']:+.6f} "
        f"(diff={part_ii['diff_mean_cos_s2g_minus_ctrl']:+.6f}; null_std={null_arr.std():.6f})",
        flush=True,
    )

    # Free CPU state dicts BEFORE GPU loads!
    del sd_base, sd_chat, dq19_cb, dk19_cb, s2g_vecs, s2g_mean_v
    gc.collect()

    # =========================================================================
    # (iii) RAW ZERO-SHOT s2a PYTHON DIRECT EFFECT (448 HEADS), BASE THEN CHAT
    # =========================================================================
    print("[PART (iii)] Building raw zero-shot s2a / s3a cells & verifying tokenizer parity...", flush=True)
    tok_b = AutoTokenizer.from_pretrained(str(snap_base), local_files_only=True)
    tok_c = AutoTokenizer.from_pretrained(str(snap_chat), local_files_only=True)
    pad_id = int(tok_b.pad_token_id if tok_b.pad_token_id is not None else tok_b.eos_token_id)
    d10_b = [int(tok_b.encode(str(d), add_special_tokens=False)[0]) for d in range(10)]
    d10_c = [int(tok_c.encode(str(d), add_special_tokens=False)[0]) for d in range(10)]
    assert d10_b == d10_c, (d10_b, d10_c)

    s2a = gc_mod.ch_mod.generate_lookup_dataset(seed=gc_mod.SEED_SCREEN_2A, n_per_cell=160)
    s3a = gc_mod.pa_mod.generate_three_assign_dataset(seed=gc_mod.SEED_SCREEN_3A, n_per_cell=160)

    def _pack(rows: list[dict[str, Any]], is_3a: bool = False) -> dict[str, Any]:
        ids_l, vn_l, vf_l = [], [], []
        for x in rows:
            ib = tok_b.encode(x["prompt"], add_special_tokens=True)
            ic = tok_c.encode(x["prompt"], add_special_tokens=True)
            assert ib == ic, "Tokenizer mismatch between -Base and Chat!"
            ids_l.append(ib)
            vn_l.append(int(x["ans_val"]))
            vf_l.append(int(x["val_first"] if is_3a else x["stale_vals"][0]))
        return {"ids": ids_l, "vn": vn_l, "vf": vf_l}

    cell_data = {
        "s2a:py_nr": _pack([x for x in s2a if x["layout"] == "python_assign" and not x["is_recent"]]),
        "s2a:py_r": _pack([x for x in s2a if x["layout"] == "python_assign" and x["is_recent"]]),
        "s2a:pr_nr": _pack([x for x in s2a if x["layout"] == "prose_ledger" and not x["is_recent"]]),
        "s3a:py_nr": _pack([x for x in s3a if x["layout"] == "python_assign" and not x["is_recent"]], is_3a=True),
    }
    ph = hashlib.sha256()
    for cn in sorted(cell_data):
        for s, r, w in zip(cell_data[cn]["ids"], cell_data[cn]["vn"], cell_data[cn]["vf"]):
            ph.update(f"{cn}|{s}|{r}|{w}\n".encode("utf-8"))
    prompts_sha = ph.hexdigest()

    dla_base = eval_dla_single_model(snap_base, "base", cell_data, pad_id, d10_b)
    dla_chat = eval_dla_single_model(snap_chat, "chat", cell_data, pad_id, d10_b)

    # Top-10 shifts (chat - base) on each cell
    shifts: dict[str, Any] = {}
    for cn in cell_data:
        bh = dla_base["cells"][cn]["all_448_heads"]
        ch = dla_chat["cells"][cn]["all_448_heads"]
        ds_list = []
        for hk in bh:
            drw = round(ch[hk]["rw_diff"] - bh[hk]["rw_diff"], 5)
            ds_list.append({
                "head": hk,
                "base_rw": bh[hk]["rw_diff"],
                "chat_rw": ch[hk]["rw_diff"],
                "delta_chat_minus_base_rw": drw,
            })
        top_up = sorted(ds_list, key=lambda r: -r["delta_chat_minus_base_rw"])[:10]
        top_dn = sorted(ds_list, key=lambda r: r["delta_chat_minus_base_rw"])[:10]
        ch4_delta = round(sum(ch[fmt_h(l, h)]["rw_diff"] - bh[fmt_h(l, h)]["rw_diff"] for l, h in CHOOSERS), 5)
        dmp_delta = round(sum(ch[fmt_h(l, h)]["rw_diff"] - bh[fmt_h(l, h)]["rw_diff"] for l, h in DAMPERS), 5)
        shifts[cn] = {
            "acc_base": dla_base["cells"][cn]["said_newest"],
            "acc_chat": dla_chat["cells"][cn]["said_newest"],
            "d_acc": round(dla_chat["cells"][cn]["said_newest"] - dla_base["cells"][cn]["said_newest"], 5),
            "choosers_4_delta_rw_sum": ch4_delta,
            "dampers_2_delta_rw_sum": dmp_delta,
            "top_10_gainers_chat_minus_base": top_up,
            "top_10_losers_chat_minus_base": top_dn,
        }

    # Check referee predictions cleanly (descriptive; no causal claim about hand-off per lock 1j)
    chat_py = dla_chat["cells"]["s2a:py_nr"]
    ch_names = {fmt_h(l, h) for l, h in CHOOSERS}
    n_choosers_in_chat_top10 = sum(1 for r in chat_py["top_10_right_minus_wrong"] if r["head"] in ch_names)
    pred_checks = {
        "referee_prediction": REFEREE_PRED,
        "s2g_mean_cos_le_ctrl": bool(cos_s2g["mean_cos_joint_fp32"] <= cos_ctrl["mean_cos_joint_fp32"]),
        "s2g_mean_cos": cos_s2g["mean_cos_joint_fp32"],
        "ctrl_mean_cos": cos_ctrl["mean_cos_joint_fp32"],
        "chat_s2a_py_nr_choosers_share_of_pos_448": chat_py["choosers_4_share_of_pos_448"],
        "chat_s2a_py_nr_choosers_in_top10": n_choosers_in_chat_top10,
        "chat_mostly_outside_4_choosers": bool((chat_py["choosers_4_share_of_pos_448"] or 0.0) < 0.50),
    }

    report = {
        "status": "OK",
        "experiment": "ITEM_2D_DID_CHAT_TRAINING_DO_OUR_REPAIR",
        "authority_ref": "AUTHOR'S NOTE (2026-12-07 ~06:15 PT) Item 2D",
        "models": {
            "base": f"Qwen/Qwen3-0.6B-Base@{REV_BASE}",
            "chat": f"Qwen/Qwen3-0.6B@{REV_CHAT}",
        },
        "lock_1j_note": "Raw zero-shot numbers and weight/DLA comparisons only; do not write that chat training fixes the hand-off.",
        "fp32_readout_note": FP32_NOTE,
        "open_book_disclaimer": OPEN_BOOK_NOTE,
        "zero_text_stored": True,
        "script_sha256": script_sha,
        "prompts_sha256": prompts_sha,
        "tokenizer_exact_id_parity_verified": True,
        "referee_prediction_summary": pred_checks,
        "lineage_gate": lineage_gate,
        "part_i_head_weight_changes": part_i,
        "part_ii_repair_weight_cosines": part_ii,
        "part_iii_direct_logit_effect": {
            "base": dla_base,
            "chat": dla_chat,
            "chat_minus_base_shifts": shifts,
        },
        "elapsed_sec": round(time.time() - t0, 2),
    }

    out_p = Path(args.out_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(report, indent=2) + "\n")
    osha = sha256_file(out_p)
    print(f"[WROTE] {out_p.name} bytes={out_p.stat().st_size} sha256={osha} elapsed={report['elapsed_sec']}s", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description="Item 2D: DID CHAT TRAINING DO OUR REPAIR")
    ap.add_argument("--mode", choices=("self-test", "run"), required=True)
    ap.add_argument("--hf-hub", default=str(default_hf_hub()))
    ap.add_argument("--ckpt-dir", default=str(default_ckpt_dir()))
    ap.add_argument("--out-json", default=str(OUT_JSON))
    args = ap.parse_args()
    if args.mode == "self-test":
        mode_self_test()
    else:
        mode_run(args)


if __name__ == "__main__":
    main()
